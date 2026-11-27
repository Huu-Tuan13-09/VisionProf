"""Single-config TN8 execution engine (Pass A Clean -> Pass C Energy -> Pass D Validation)."""

from __future__ import annotations

import copy
import logging
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from src.core.paths import build_result_path
from src.model.benchmark import ModelBenchmark
from src.model.device import UnsupportedConfigError, resolve_runtime_device
from src.model.energy import measure_energy
from src.model.env import collect_env_metadata
from src.model.resources import ResourceSampler
from src.model.run_manifest import (
    atomic_write_json,
    compute_config_hash,
    compute_env_fingerprint,
    should_skip_run,
)
from src.model.tn8_schema import (
    REQUIRED_COMPLETE_ARTIFACTS,
    SCHEMA_VERSION,
    ManifestRecord,
    TN8Config,
    TN8Summary,
)
from src.model.trace_idle import evaluate_trace_idle
from src.model.validation import validate_variant_outputs
from src.model.variants import prepare_variant
from src.zoo import get_model_adapter
from src.zoo.datasets import (
    DatasetBundle,
    build_benchmark_batch,
    load_coco128,
    load_imagenette_val,
    load_sst2_validation,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _load_real_bundle(cfg: TN8Config) -> DatasetBundle:
    model_key = cfg.model.lower()
    if model_key == "resnet50":
        return load_imagenette_val()
    if model_key == "yolov8n":
        return load_coco128()
    if model_key == "bert_base":
        return load_sst2_validation(
            checkpoint_id=cfg.checkpoint_id or "textattack/bert-base-uncased-SST-2",
            revision=cfg.checkpoint_revision,
            seq_len=cfg.seq_len or 128,
        )
    raise UnsupportedConfigError(f"No TN8 real dataset configured for '{cfg.model}'.")


def _write_unsupported(
    run_dir: Path, cfg_hash: str, env_fp: str, session_id: str, reason: str
) -> None:
    ts = datetime.now(timezone.utc).isoformat()
    manifest = ManifestRecord(
        schema_version=SCHEMA_VERSION,
        status="unsupported",
        config_hash=cfg_hash,
        env_fingerprint=env_fp,
        session_id=session_id,
        timestamp_utc=ts,
        reason=reason,
        artifacts=["config.json", "env.json", "manifest.json", "complete.json"],
    )
    atomic_write_json(run_dir / "manifest.json", manifest.to_dict())
    atomic_write_json(
        run_dir / "complete.json",
        {"schema_version": SCHEMA_VERSION, "status": "unsupported", "timestamp_utc": ts},
    )


def _sync_to_drive(run_dir: Path, drive_sync_dir: Optional[Path], results_dir: Path) -> None:
    if drive_sync_dir is None:
        return
    dest = drive_sync_dir / run_dir.relative_to(results_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(run_dir, dest, dirs_exist_ok=True)


def run_single_tn8(
    cfg: TN8Config,
    results_dir: Path = Path("results"),
    skip_existing: bool = False,
    drive_sync_dir: Optional[Path] = None,
    allow_cpu_fallback: bool = False,
    dataset_bundle: Optional[DatasetBundle] = None,
) -> Dict[str, Any]:
    """Execute one TN8 configuration end-to-end and return status dictionary."""
    session_id = uuid.uuid4().hex[:12]
    run_dir = build_result_path(
        results_dir,
        cfg.device,
        cfg.model,
        cfg.experiment,
        cfg.batch_size,
        cfg.precision,
        seq_len=cfg.seq_len,
        variant=cfg.variant,
    )
    cfg_dict = cfg.to_dict()
    cfg_hash = compute_config_hash(cfg_dict)
    env_meta = collect_env_metadata(target_device=cfg.device, session_id=session_id)
    env_fp = compute_env_fingerprint(env_meta)

    if skip_existing:
        ok, reason = should_skip_run(
            run_dir,
            expected_config_hash=cfg_hash,
            expected_env_fingerprint=None,
            min_measure_iters=cfg.measure_iters,
        )
        if ok:
            logger.info("Skipping %s (%s)", run_dir, reason)
            return {"status": "skipped", "reason": reason, "run_dir": str(run_dir)}

    atomic_write_json(run_dir / "config.json", cfg_dict)
    atomic_write_json(run_dir / "env.json", env_meta)

    try:
        runtime_dev = resolve_runtime_device(
            cfg.device, cfg.precision, allow_cpu_fallback=allow_cpu_fallback
        )
        adapter = get_model_adapter(cfg.model)
        bundle = dataset_bundle or _load_real_bundle(cfg)
        raw_batch = build_benchmark_batch(bundle, cfg.batch_size)

        load_kwargs: Dict[str, Any] = {"weights_mode": cfg.weights_mode}
        if cfg.model.lower() == "bert_base" and cfg.checkpoint_id:
            load_kwargs["checkpoint_id"] = cfg.checkpoint_id
            load_kwargs["revision"] = cfg.checkpoint_revision

        target_model = adapter.load(runtime_dev, precision=cfg.precision, **load_kwargs)
        fp32_cpu_clone = copy.deepcopy(target_model).cpu() if cfg.precision == "fp32" else None
        cache_dir = PROJECT_ROOT / ".torch_inductor_cache" / f"{cfg.model}_{cfg.variant}"
        ctx = prepare_variant(
            model=target_model,
            sample_inputs=raw_batch,
            variant=cfg.variant,
            device=runtime_dev,
            model_name=cfg.model,
            precision=cfg.precision,
            warmup_iters=cfg.warmup_iters,
            cache_dir=cache_dir,
        )
    except (UnsupportedConfigError, RuntimeError) as exc:
        logger.warning("Unsupported config %s: %s", run_dir.name, exc)
        _write_unsupported(run_dir, cfg_hash, env_fp, session_id, str(exc))
        _sync_to_drive(run_dir, drive_sync_dir, results_dir)
        return {"status": "unsupported", "reason": str(exc), "run_dir": str(run_dir)}

    sampler = ResourceSampler(interval_s=0.1)
    bench = ModelBenchmark(warmup_iters=cfg.warmup_iters, measure_iters=cfg.measure_iters)
    sampler.start()
    try:
        bench.run_warmup(
            adapter, ctx.model, batch_size=cfg.batch_size, device=runtime_dev,
            precision=cfg.precision, prepared_inputs=ctx.prepared_inputs, forward_fn=ctx.forward_fn,
        )
        bench.measure(
            adapter, ctx.model, batch_size=cfg.batch_size, device=runtime_dev,
            precision=cfg.precision, prepared_inputs=ctx.prepared_inputs, forward_fn=ctx.forward_fn,
        )
    finally:
        sampler.stop()

    sampler.save(run_dir / "resources.csv")
    res_summary = sampler.summarize()
    legacy_sum = bench.summarize(
        batch_size=cfg.batch_size,
        peak_vram_mb=res_summary.get("peak_vram_mb") or 0.0,
        rss_mb=res_summary.get("peak_rss_mb") or 0.0,
    )
    bench.save(run_dir, legacy_sum)

    energy_res = measure_energy(
        forward_fn=ctx.forward_fn, device=runtime_dev,
        batch_size=cfg.batch_size, min_duration_s=cfg.energy_min_duration_s,
    )
    atomic_write_json(run_dir / "energy.json", energy_res.to_dict())

    # Pass D: Load original eager FP32 baseline only after Pass A/C so peak VRAM stays pure
    baseline_fp32 = (
        fp32_cpu_clone.to(runtime_dev)
        if fp32_cpu_clone is not None
        else adapter.load(runtime_dev, precision="fp32", **load_kwargs)
    )
    val_fn = (
        (lambda x: ctx.graph_runner.replay(x))
        if ctx.graph_runner is not None
        else (lambda x: ctx.model(**x) if isinstance(x, dict) else ctx.model(x))
    )
    val_res = validate_variant_outputs(
        baseline_fp32=baseline_fp32, variant_fn=val_fn, bundle=bundle,
        batch_size=cfg.batch_size, device=runtime_dev, precision=cfg.precision,
        channels_last=("channels_last" in cfg.variant),
    )
    del baseline_fp32
    atomic_write_json(run_dir / "validation.json", val_res.to_dict())

    idle_info = (
        evaluate_trace_idle(ctx.forward_fn, legacy_sum.p50_ms, runtime_device=runtime_dev)
        if cfg.with_trace
        else {"gpu_busy_ms": None, "gpu_idle_pct": None, "gpu_idle_reason": "trace_not_requested"}
    )
    raw_latencies = [m.latency_ms for m in getattr(bench, "_metrics", [])]
    min_ms = round(min(raw_latencies), 4) if raw_latencies else legacy_sum.p50_ms
    max_ms = round(max(raw_latencies), 4) if raw_latencies else legacy_sum.p99_ms

    p50_fps = round((cfg.batch_size * 1000.0) / max(legacy_sum.p50_ms, 1e-9), 2)
    summary = TN8Summary(
        schema_version=SCHEMA_VERSION, model=cfg.model, device=cfg.device, experiment=cfg.experiment,
        batch_size=cfg.batch_size, precision=cfg.precision, precision_mode=cfg.precision_mode,
        variant=cfg.variant, weights_mode=cfg.weights_mode, seq_len=cfg.seq_len,
        p50_ms=legacy_sum.p50_ms, p90_ms=legacy_sum.p90_ms, p95_ms=legacy_sum.p95_ms,
        p99_ms=legacy_sum.p99_ms, mean_ms=legacy_sum.mean_ms, std_ms=legacy_sum.std_ms,
        min_ms=min_ms, max_ms=max_ms, tail_ratio=legacy_sum.tail_ratio,
        throughput_fps=legacy_sum.throughput_fps, throughput_p50_fps=p50_fps,
        peak_vram_mb=res_summary.get("peak_vram_mb"), peak_rss_mb=res_summary.get("peak_rss_mb"),
        compile_s=ctx.compile_s, capture_s=ctx.capture_s, recompile_count=ctx.recompile_count,
        gpu_busy_ms=idle_info["gpu_busy_ms"], gpu_idle_pct=idle_info["gpu_idle_pct"],
        gpu_idle_reason=idle_info["gpu_idle_reason"], energy_j=energy_res.energy_j,
        energy_j_per_sample=energy_res.energy_j_per_sample, avg_power_w=energy_res.avg_power_w,
        fps_per_watt=energy_res.fps_per_watt, energy_method=energy_res.method,
        throttled=res_summary.get("throttled"), throttle_reasons=res_summary.get("throttle_reasons", []),
        validation_passed=val_res.passed, agreement_pct=val_res.agreement_pct,
        score_drop=val_res.score_drop, config_hash=cfg_hash, env_fingerprint=env_fp, session_id=session_id,
    )
    atomic_write_json(run_dir / "summary.json", summary.to_dict())

    ts = datetime.now(timezone.utc).isoformat()
    manifest = ManifestRecord(
        schema_version=SCHEMA_VERSION, status="complete", config_hash=cfg_hash,
        env_fingerprint=env_fp, session_id=session_id, timestamp_utc=ts,
        artifacts=list(REQUIRED_COMPLETE_ARTIFACTS),
    )
    atomic_write_json(run_dir / "manifest.json", manifest.to_dict())
    atomic_write_json(run_dir / "complete.json", {"schema_version": SCHEMA_VERSION, "status": "complete", "timestamp_utc": ts})
    _sync_to_drive(run_dir, drive_sync_dir, results_dir)
    return {"status": "complete", "run_dir": str(run_dir)}

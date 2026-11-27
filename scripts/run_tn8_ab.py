#!/usr/bin/env python3
"""Confirmatory A-B-A-B round runner for VisionProf TN8."""

from __future__ import annotations

import argparse
import csv
import gc
import logging
import sys
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.benchmark import ModelBenchmark
from src.model.device import resolve_runtime_device
from src.model.env import collect_env_metadata
from src.model.resources import ResourceSampler
from src.model.run_manifest import atomic_write_csv, compute_env_fingerprint
from src.model.tn8_runner import _load_real_bundle
from src.model.tn8_schema import RoundRecord, TN8Config
from src.model.variants import prepare_variant
from src.zoo import get_model_adapter
from src.zoo.datasets import DatasetBundle, build_benchmark_batch

logger = logging.getLogger("visionprof.run_tn8_ab")

DEFAULT_AB_PAIRS: List[Dict[str, Any]] = [
    {
        "comparison_id": "resnet50_bs1_fp16_eager_vs_cg_cl",
        "model": "resnet50",
        "batch_size": 1,
        "precision": "fp16",
        "baseline_variant": "eager",
        "treatment_variant": "cuda_graph+channels_last",
    },
    {
        "comparison_id": "yolov8n_bs1_fp16_eager_vs_cg_cl",
        "model": "yolov8n",
        "batch_size": 1,
        "precision": "fp16",
        "baseline_variant": "eager",
        "treatment_variant": "cuda_graph+channels_last",
    },
    {
        "comparison_id": "bert_base_bs1_fp16_eager_vs_compile",
        "model": "bert_base",
        "batch_size": 1,
        "seq_len": 128,
        "precision": "fp16",
        "baseline_variant": "eager",
        "treatment_variant": "compile",
    },
]

ROUND_CSV_FIELDS = [
    "comparison_id",
    "model",
    "device",
    "baseline_variant",
    "treatment_variant",
    "round_index",
    "sequence_position",
    "baseline_median_ms",
    "treatment_median_ms",
    "baseline_p99_ms",
    "treatment_p99_ms",
    "baseline_fps",
    "treatment_fps",
    "throttled",
    "session_id",
    "env_fingerprint",
]


def _measure_one_round(
    adapter: Any,
    model_name: str,
    runtime_dev: str,
    batch_size: int,
    precision: str,
    variant: str,
    weights_mode: str,
    warmup_iters: int,
    measure_iters: int,
    raw_batch: Any,
) -> Tuple[float, float, float, bool]:
    model = adapter.load(runtime_dev, precision=precision, weights_mode=weights_mode)
    ctx = prepare_variant(
        model=model,
        sample_inputs=raw_batch,
        variant=variant,
        device=runtime_dev,
        model_name=model_name,
        precision=precision,
        warmup_iters=warmup_iters,
    )
    sampler = ResourceSampler(interval_s=0.1)
    bench = ModelBenchmark(warmup_iters=warmup_iters, measure_iters=measure_iters)
    sampler.start()
    try:
        bench.run_warmup(
            adapter,
            ctx.model,
            batch_size=batch_size,
            device=runtime_dev,
            precision=precision,
            prepared_inputs=ctx.prepared_inputs,
            forward_fn=ctx.forward_fn,
        )
        bench.measure(
            adapter,
            ctx.model,
            batch_size=batch_size,
            device=runtime_dev,
            precision=precision,
            prepared_inputs=ctx.prepared_inputs,
            forward_fn=ctx.forward_fn,
        )
    finally:
        sampler.stop()
    s = bench.summarize(batch_size=batch_size)
    res_sum = sampler.summarize()
    p50_fps = round((batch_size * 1000.0) / max(s.p50_ms, 1e-9), 2)
    del ctx, model
    gc.collect()
    if runtime_dev.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return s.p50_ms, s.p99_ms, p50_fps, bool(res_sum.get("throttled") or False)


def run_ab_pair(
    pair: Dict[str, Any],
    device: str,
    cycles: int = 3,
    weights_mode: str = "pretrained",
    warmup_iters: int = 10,
    measure_iters: int = 30,
    allow_cpu_fallback: bool = False,
    dataset_bundle: Optional[DatasetBundle] = None,
) -> List[RoundRecord]:
    """Execute A-B-B-A alternating cycles (2 paired rounds/cycle) and return RoundRecords."""
    session_id = uuid.uuid4().hex[:12]
    env_fp = compute_env_fingerprint(collect_env_metadata(target_device=device, session_id=session_id))
    runtime_dev = resolve_runtime_device(
        device, pair["precision"], allow_cpu_fallback=allow_cpu_fallback
    )
    adapter = get_model_adapter(pair["model"])
    bundle = dataset_bundle or _load_real_bundle(
        TN8Config(
            model=pair["model"],
            device=device,
            batch_size=pair["batch_size"],
            precision=pair["precision"],
            seq_len=pair.get("seq_len"),
        )
    )
    raw_batch = build_benchmark_batch(bundle, pair["batch_size"])
    records: List[RoundRecord] = []

    round_num = 0
    for _cycle_idx in range(cycles):
        for seq_pos, order in ((0, ("A", "B")), (1, ("B", "A"))):
            round_num += 1
            if order[0] == "A":
                a_res = _measure_one_round(
                    adapter, pair["model"], runtime_dev, pair["batch_size"],
                    pair["precision"], pair["baseline_variant"], weights_mode,
                    warmup_iters, measure_iters, raw_batch,
                )
                b_res = _measure_one_round(
                    adapter, pair["model"], runtime_dev, pair["batch_size"],
                    pair["precision"], pair["treatment_variant"], weights_mode,
                    warmup_iters, measure_iters, raw_batch,
                )
            else:
                b_res = _measure_one_round(
                    adapter, pair["model"], runtime_dev, pair["batch_size"],
                    pair["precision"], pair["treatment_variant"], weights_mode,
                    warmup_iters, measure_iters, raw_batch,
                )
                a_res = _measure_one_round(
                    adapter, pair["model"], runtime_dev, pair["batch_size"],
                    pair["precision"], pair["baseline_variant"], weights_mode,
                    warmup_iters, measure_iters, raw_batch,
                )

            records.append(
                RoundRecord(
                    comparison_id=pair["comparison_id"],
                    model=pair["model"],
                    device=device,
                    baseline_variant=pair["baseline_variant"],
                    treatment_variant=pair["treatment_variant"],
                    round_index=round_num,
                    sequence_position=seq_pos,
                    baseline_median_ms=a_res[0],
                    treatment_median_ms=b_res[0],
                    baseline_p99_ms=a_res[1],
                    treatment_p99_ms=b_res[1],
                    baseline_fps=a_res[2],
                    treatment_fps=b_res[2],
                    throttled=bool(a_res[3] or b_res[3]),
                    session_id=session_id,
                    env_fingerprint=env_fp,
                )
            )
    return records


def save_ab_rounds_csv(path: Path, records: List[RoundRecord]) -> Path:
    """Append or write RoundRecord rows atomically to ab_rounds.csv."""
    existing: List[Dict[str, Any]] = []
    if path.exists() and path.stat().st_size > 0:
        with open(path, "r", newline="", encoding="utf-8") as handle:
            existing = list(csv.DictReader(handle))
    rows = existing + [r.to_dict() for r in records]
    atomic_write_csv(path, ROUND_CSV_FIELDS, rows)
    return path


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for confirmatory A-B-A-B runner."""
    parser = argparse.ArgumentParser(description="VisionProf TN8 Confirmatory A-B-A-B Runner")
    parser.add_argument("--device", default="colab_t4")
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--weights-mode", default="pretrained", choices=["pretrained", "random"])
    parser.add_argument("--warmup-iters", type=int, default=10)
    parser.add_argument("--measure-iters", type=int, default=30)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--drive-sync-dir", type=Path, default=None)
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    all_records: List[RoundRecord] = []
    for pair in DEFAULT_AB_PAIRS:
        logger.info("Running A-B-A-B for %s (%d cycles)", pair["comparison_id"], args.cycles)
        all_records.extend(
            run_ab_pair(
                pair,
                device=args.device,
                cycles=args.cycles,
                weights_mode=args.weights_mode,
                warmup_iters=args.warmup_iters,
                measure_iters=args.measure_iters,
                allow_cpu_fallback=args.allow_cpu_fallback,
            )
        )

    out_csv = args.results_dir / args.device / "TN8" / "ab_rounds.csv"
    save_ab_rounds_csv(out_csv, all_records)
    if args.drive_sync_dir is not None:
        import shutil
        dest = args.drive_sync_dir / args.device / "TN8" / "ab_rounds.csv"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_csv, dest)
    logger.info("Saved %d paired rounds to %s", len(all_records), out_csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())

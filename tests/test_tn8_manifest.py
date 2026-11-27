"""Unit tests for TN8 schema, paths with variant, and 6-condition atomic resume."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from src.core.constants import DeviceType, VariantType
from src.core.paths import build_result_path
from src.model.run_manifest import (
    atomic_write_csv,
    atomic_write_json,
    compute_config_hash,
    compute_env_fingerprint,
    should_skip_run,
)
from src.model.tn8_schema import REQUIRED_COMPLETE_ARTIFACTS


def test_build_result_path_backward_compat_and_variant() -> None:
    """build_result_path preserves TN1-TN7 when variant=None and appends variant for TN8."""
    with tempfile.TemporaryDirectory() as tmp:
        p_old = build_result_path(tmp, "colab_t4", "resnet50", "TN5", 1, "fp16")
        assert p_old.as_posix().endswith("colab_t4/resnet50/TN5/bs1_fp16")

        p_new = build_result_path(
            tmp,
            DeviceType.RTX_4060_LAPTOP.value,
            "resnet50",
            "TN8",
            1,
            "fp16",
            variant=VariantType.CUDA_GRAPH_CHANNELS_LAST.value,
        )
        assert p_new.as_posix().endswith(
            "rtx4060_laptop/resnet50/TN8/bs1_fp16_cuda_graph+channels_last"
        )


def test_should_skip_run_checks_all_six_conditions() -> None:
    """should_skip_run must reject incomplete bundles and accept valid complete bundles."""
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        cfg = {"model": "resnet50", "batch_size": 1, "variant": "eager"}
        cfg_hash = compute_config_hash(cfg)
        env_fp = compute_env_fingerprint({"torch_version": "2.4.0", "gpu_name": "T4"})

        skip, reason = should_skip_run(run_dir, cfg_hash, env_fp, min_measure_iters=5)
        assert not skip and "complete_json" in reason

        for art in REQUIRED_COMPLETE_ARTIFACTS:
            if art.endswith(".json"):
                atomic_write_json(run_dir / art, {"ok": True})
        atomic_write_json(
            run_dir / "manifest.json",
            {"status": "complete", "config_hash": cfg_hash, "env_fingerprint": env_fp},
        )
        atomic_write_csv(
            run_dir / "resources.csv",
            ["timestamp", "cpu_pct", "rss_mb"],
            [{"timestamp": 1.0, "cpu_pct": 10.0, "rss_mb": 100.0}],
        )
        atomic_write_csv(
            run_dir / "benchmark.csv",
            ["iteration", "latency_ms"],
            [{"iteration": i, "latency_ms": 1.0} for i in range(5)],
        )

        skip_ok, _ = should_skip_run(run_dir, cfg_hash, env_fp, min_measure_iters=5)
        assert skip_ok

        # Corrupt / delete validation.json -> must not skip
        (run_dir / "validation.json").unlink()
        skip_missing, reason_missing = should_skip_run(run_dir, cfg_hash, env_fp, min_measure_iters=5)
        assert not skip_missing and "validation.json" in reason_missing

        # Restore validation.json, break benchmark row count -> must not skip
        atomic_write_json(run_dir / "validation.json", {"passed": True})
        atomic_write_csv(
            run_dir / "benchmark.csv",
            ["iteration", "latency_ms"],
            [{"iteration": 0, "latency_ms": 1.0}],
        )
        skip_rows, reason_rows = should_skip_run(run_dir, cfg_hash, env_fp, min_measure_iters=5)
        assert not skip_rows and "incomplete_benchmark_csv" in reason_rows

        # Unsupported manifest skips if config_hash matches
        atomic_write_json(
            run_dir / "manifest.json",
            {"status": "unsupported", "config_hash": cfg_hash, "env_fingerprint": env_fp},
        )
        skip_unsup, reason_unsup = should_skip_run(run_dir, cfg_hash, env_fp, min_measure_iters=5)
        assert skip_unsup and reason_unsup == "already_marked_unsupported"

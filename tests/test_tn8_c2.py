"""Unit tests for C2 recommendation builder and filtering."""

from __future__ import annotations

import tempfile
from pathlib import Path

from src.model.recommendations import build_c2_recommendations, compute_break_even_calls
from src.model.run_manifest import atomic_write_json


def test_compute_break_even_calls() -> None:
    """break_even_calls handles positive speedup and non-improving variants."""
    assert compute_break_even_calls(10.0, 5.0, compile_s=2.0, capture_s=0.5) == 500
    assert compute_break_even_calls(5.0, 6.0, compile_s=1.0) is None


def test_build_c2_recommendations_filters_invalid_and_throttled() -> None:
    """Invalid, throttled, or validation-failed runs are excluded from C2."""
    with tempfile.TemporaryDirectory() as tmp:
        res_dir = Path(tmp)
        base_dir = res_dir / "colab_t4" / "resnet50" / "TN8" / "bs1_fp32_eager"
        fast_dir = res_dir / "colab_t4" / "resnet50" / "TN8" / "bs1_fp16_cuda_graph"
        bad_dir = res_dir / "colab_t4" / "resnet50" / "TN8" / "bs1_fp16_throttled"

        for d, p50, fps_w, thr, val_ok in (
            (base_dir, 6.0, 4.0, False, True),
            (fast_dir, 2.0, 12.0, False, True),
            (bad_dir, 1.0, 20.0, True, True),
        ):
            atomic_write_json(
                d / "manifest.json",
                {"status": "complete", "config_hash": "abc", "env_fingerprint": "def"},
            )
            atomic_write_json(d / "validation.json", {"passed": val_ok})
            atomic_write_json(
                d / "summary.json",
                {
                    "device": "colab_t4",
                    "model": "resnet50",
                    "batch_size": 1,
                    "precision": "fp16" if p50 < 5 else "fp32",
                    "variant": "cuda_graph" if p50 < 5 else "eager",
                    "p50_ms": p50,
                    "p99_ms": p50 + 0.2,
                    "capture_s": 0.4,
                    "fps_per_watt": fps_w,
                    "energy_j_per_sample": 0.1,
                    "validation_passed": val_ok,
                    "throttled": thr,
                },
            )

        recs = build_c2_recommendations(res_dir)
        assert len(recs) == 1
        assert recs[0]["recommended_variant"] == "fp16_cuda_graph"
        assert recs[0]["speedup_vs_fp32_eager"] == 3.0
        assert recs[0]["break_even_calls"] == 100

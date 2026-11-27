"""Unit tests for T1.4 gpu_busy_ms -> gpu_idle_pct integration."""

from __future__ import annotations

from src.model.trace_idle import compute_gpu_idle_pct, evaluate_trace_idle


def test_compute_gpu_idle_pct_valid_and_no_clamp() -> None:
    """Valid busy <= p50 computes idle%; busy > p50 returns None without silent clamping."""
    ok = compute_gpu_idle_pct(gpu_busy_ms_val=3.5, clean_p50_ms=7.0)
    assert ok["gpu_idle_pct"] == 50.0
    assert ok["gpu_idle_reason"] is None

    over = compute_gpu_idle_pct(gpu_busy_ms_val=8.0, clean_p50_ms=7.0)
    assert over["gpu_idle_pct"] is None
    assert over["gpu_idle_reason"] == "gpu_busy_ms_exceeds_clean_p50_ms"

    unavail = compute_gpu_idle_pct(gpu_busy_ms_val=None, clean_p50_ms=7.0)
    assert unavail["gpu_idle_pct"] is None
    assert unavail["gpu_idle_reason"] == "t1_4_gpu_busy_ms_unavailable"


def test_evaluate_trace_idle_runs_with_t14_chrome_trace() -> None:
    """evaluate_trace_idle exports chrome trace and invokes T1.4 gpu_busy without error."""
    import torch

    lin = torch.nn.Linear(8, 4)
    x = torch.randn(2, 8)
    out = evaluate_trace_idle(lambda: lin(x), clean_p50_ms=5.0, runtime_device="cpu", trace_iters=2)
    assert out["gpu_busy_ms"] is not None
    assert out["gpu_idle_reason"] is None

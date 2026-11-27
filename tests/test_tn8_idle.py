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


def test_evaluate_trace_idle_reads_busy_per_step_on_gpu() -> None:
    """Busy time is per iteration (one ProfilerStep per call), so it stays below the per-call P50."""
    import pytest
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    pytest.importorskip("src.layer.gpu_busy")  # T1.4 (Quân), merged separately
    from src.model.trace_idle import evaluate_trace_idle

    lin = torch.nn.Sequential(*[torch.nn.Linear(64, 64) for _ in range(20)]).cuda().eval()
    x = torch.randn(1, 64, device="cuda")
    res = evaluate_trace_idle(lambda: lin(x), clean_p50_ms=50.0, runtime_device="cuda", trace_iters=3)
    assert res["gpu_idle_reason"] is None, res
    assert 0.0 < res["gpu_busy_ms"] < 50.0 and 0.0 < res["gpu_idle_pct"] < 100.0
def test_evaluate_trace_idle_runs_with_t14_chrome_trace() -> None:
    """evaluate_trace_idle exports chrome trace and invokes T1.4 gpu_busy without error.

    On CPU there are no GPU kernels: busy stays None with a reason instead of 0 ms (= 100% idle),
    so RH-01 does not read a CPU run as a GPU waiting on launches.
    """
    import torch

    lin = torch.nn.Linear(8, 4)
    x = torch.randn(2, 8)
    out = evaluate_trace_idle(lambda: lin(x), clean_p50_ms=5.0, runtime_device="cpu", trace_iters=2)
    assert out["gpu_busy_ms"] is None
    assert out["gpu_idle_reason"] == "t1_4_no_profiler_steps"

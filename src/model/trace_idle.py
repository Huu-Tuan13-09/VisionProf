"""GPU idle percentage integration helper (T1.4 gpu_busy_ms contract)."""

from __future__ import annotations

import logging
import statistics
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _resolve_t14_gpu_busy_fn() -> Optional[Any]:
    """Locate Quân's T1.4 gpu_busy_per_step() (busy ms per ProfilerStep of a Chrome trace)."""
    try:
        from src.layer.gpu_busy import gpu_busy_per_step
    except Exception:
        return None
    return gpu_busy_per_step


def compute_gpu_idle_pct(
    gpu_busy_ms_val: Optional[float],
    clean_p50_ms: float,
) -> Dict[str, Any]:
    """Compute gpu_idle_pct = 100 * (1 - gpu_busy_ms / clean_p50_ms) without clamping.

    Returns gpu_idle_pct=None with an explicit reason if T1.4 is unavailable or
    gpu_busy_ms exceeds clean_p50_ms.
    """
    if gpu_busy_ms_val is None:
        return {
            "gpu_busy_ms": None,
            "gpu_idle_pct": None,
            "gpu_idle_reason": "t1_4_gpu_busy_ms_unavailable",
        }
    if clean_p50_ms <= 0:
        return {
            "gpu_busy_ms": gpu_busy_ms_val,
            "gpu_idle_pct": None,
            "gpu_idle_reason": "invalid_clean_p50_ms",
        }
    if gpu_busy_ms_val > clean_p50_ms:
        return {
            "gpu_busy_ms": round(gpu_busy_ms_val, 4),
            "gpu_idle_pct": None,
            "gpu_idle_reason": "gpu_busy_ms_exceeds_clean_p50_ms",
        }
    idle_pct = 100.0 * (1.0 - (gpu_busy_ms_val / clean_p50_ms))
    return {
        "gpu_busy_ms": round(gpu_busy_ms_val, 4),
        "gpu_idle_pct": round(idle_pct, 4),
        "gpu_idle_reason": None,
    }


def evaluate_trace_idle(
    forward_fn: Any,
    clean_p50_ms: float,
    runtime_device: str = "cuda",
    trace_iters: int = 5,
) -> Dict[str, Any]:
    """Run a dedicated profiler pass (when T1.4 is available) and compute gpu_idle_pct."""
    fn = _resolve_t14_gpu_busy_fn()
    if fn is None:
        return compute_gpu_idle_pct(None, clean_p50_ms)
    if forward_fn is None:
        return compute_gpu_idle_pct(None, clean_p50_ms)
    try:
        import torch

        activities = [torch.profiler.ProfilerActivity.CPU]
        if runtime_device.startswith("cuda") and torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        # One ProfilerStep per call, so busy time is read per iteration and compared with
        # the per-iteration clean P50 (the trace of all calls summed would be trace_iters times too big).
        schedule = torch.profiler.schedule(wait=0, warmup=1, active=trace_iters)
        with tempfile.TemporaryDirectory() as tmp:
            trace_path = Path(tmp) / "trace_idle.json"
            # Events are cleared when the scheduled cycle ends: write the trace in on_trace_ready.
            with torch.profiler.profile(
                activities=activities, schedule=schedule,
                on_trace_ready=lambda p: p.export_chrome_trace(str(trace_path)),
            ) as prof:
                with torch.inference_mode():
                    for _ in range(trace_iters + 1):
                        forward_fn()
                        if runtime_device.startswith("cuda") and torch.cuda.is_available():
                            torch.cuda.synchronize()
                        prof.step()
            per_step = fn(trace_path)
        if not per_step:
            return {"gpu_busy_ms": None, "gpu_idle_pct": None, "gpu_idle_reason": "t1_4_no_profiler_steps"}
        busy = float(statistics.median(per_step.values()))
        return compute_gpu_idle_pct(busy, clean_p50_ms)
    except Exception as exc:
        logger.warning("Failed to compute T1.4 gpu_busy_ms: %s", exc)
        return {
            "gpu_busy_ms": None,
            "gpu_idle_pct": None,
            "gpu_idle_reason": f"t1_4_error: {exc}",
        }

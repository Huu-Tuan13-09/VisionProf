"""GPU idle percentage integration helper (T1.4 gpu_busy_ms contract)."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def _resolve_t14_gpu_busy_fn() -> Optional[Any]:
    """Locate Quân's T1.4 gpu_busy_ms() function if implemented in src.layer."""
    for mod_name in ("src.layer.gpu_busy", "src.layer.events", "src.layer.plugin"):
        try:
            mod = __import__(mod_name, fromlist=["gpu_busy_ms"])
            fn = getattr(mod, "gpu_busy_ms", None)
            if callable(fn):
                return fn
        except Exception:
            continue
    return None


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
    """Run a dedicated profiler pass (using T1.4 gpu_busy_ms) and compute gpu_idle_pct."""
    fn = _resolve_t14_gpu_busy_fn()
    if fn is None or forward_fn is None:
        return compute_gpu_idle_pct(None, clean_p50_ms)
    try:
        import torch
        from src.layer.gpu_busy import gpu_busy_per_step

        activities = [torch.profiler.ProfilerActivity.CPU]
        if runtime_device.startswith("cuda") and torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities) as prof:
            with torch.inference_mode():
                for _ in range(trace_iters):
                    forward_fn()
                    prof.step()
            if runtime_device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()

        with tempfile.TemporaryDirectory() as tmp_dir:
            trace_path = Path(tmp_dir) / "trace.json"
            prof.export_chrome_trace(str(trace_path))
            per_step = gpu_busy_per_step(trace_path)
            if per_step:
                vals = sorted(per_step.values())
                busy = float(vals[len(vals) // 2])
            else:
                busy = float(fn(trace_path)) / max(1, trace_iters)
        return compute_gpu_idle_pct(busy, clean_p50_ms)
    except Exception as exc:
        logger.warning("Failed to compute T1.4 gpu_busy_ms: %s", exc)
        return {
            "gpu_busy_ms": None,
            "gpu_idle_pct": None,
            "gpu_idle_reason": f"t1_4_error: {exc}",
        }

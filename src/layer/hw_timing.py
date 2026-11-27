"""
GPU/CPU timing primitives for hw_calibrate and the timer floor (smallest meaningful duration).

GPU: CUDA Events, with the GPU kept busy by torch.cuda._sleep while the CPU enqueues the timed
work, so the events time GPU execution, not the GPU waiting for the CPU. CPU: perf_counter_ns.
"""

import statistics
import time
from functools import lru_cache
from typing import Any, Callable, Dict, List

import numpy as np
import torch

WARMUP, ITERS = 15, 50
PREFILL_MS = 5.0       # GPU busy time before each timed interval (CPU enqueues meanwhile)
FLOOR_PREFILL_MS = 20.0
FLOOR_CHUNK = 50  # 50 empty pairs + 50 kernel pairs = 250 queued commands per chunk
FLOOR_SAMPLES = 500
LATE_INTERVALS = {"late": 0, "total": 0}  # timed intervals whose enqueue outlasted the prefill (GPU may have idled)


def p50(values: List[float]) -> float:
    return float(statistics.median(values))


def _gap_ns() -> int:
    t0 = time.perf_counter_ns()
    return time.perf_counter_ns() - t0


@lru_cache(maxsize=None)
def _cycles_per_ms() -> float:
    """GPU cycles that torch.cuda._sleep spends per ms (measured once, after the clocks are up)."""
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda._sleep(1_000)
    start.record()
    torch.cuda._sleep(20_000_000)
    stop.record()
    torch.cuda.synchronize()
    return 20_000_000 / max(start.elapsed_time(stop), 1e-3)


def _busy(ms: float) -> None:
    torch.cuda._sleep(int(ms * _cycles_per_ms()))


def time_ms(fn: Callable[[], None], device: str, warmup: int = WARMUP, iters: int = ITERS) -> List[float]:
    """Per-iteration time of fn in ms: CUDA Events on GPU, perf_counter_ns on CPU."""
    for _ in range(warmup):
        fn()
    out: List[float] = []
    if not device.startswith("cuda"):
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            fn()
            out.append((time.perf_counter_ns() - t0) / 1e6)
        return out
    torch.cuda.synchronize()
    for _ in range(iters):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        _busy(PREFILL_MS)
        t0 = time.perf_counter_ns()
        start.record()
        fn()
        stop.record()
        LATE_INTERVALS["late"] += (time.perf_counter_ns() - t0) / 1e6 > PREFILL_MS
        LATE_INTERVALS["total"] += 1
        torch.cuda.synchronize()
        out.append(float(start.elapsed_time(stop)))
    return out


def _gpu_floor_chunk(x: torch.Tensor, n: int) -> Dict[str, Any]:
    """n empty event pairs, then n 1-element kernels, all enqueued while the GPU is still busy."""
    def ev() -> Any:
        return torch.cuda.Event(enable_timing=True)
    pairs_e, pairs_t = [(ev(), ev()) for _ in range(n)], [(ev(), ev()) for _ in range(n)]
    sleep_s, sleep_e = ev(), ev()
    torch.cuda.synchronize()
    sleep_s.record()
    _busy(FLOOR_PREFILL_MS)
    sleep_e.record()
    t0 = time.perf_counter_ns()
    for s, e in pairs_e:
        s.record()
        e.record()
    for s, e in pairs_t:
        s.record()
        x.add_(1.0)
        e.record()
    enqueue_ms = (time.perf_counter_ns() - t0) / 1e6
    torch.cuda.synchronize()
    return {"empty": [s.elapsed_time(e) * 1e3 for s, e in pairs_e],
            "tiny": [s.elapsed_time(e) * 1e3 for s, e in pairs_t],
            "prefill_ok": enqueue_ms < sleep_s.elapsed_time(sleep_e)}


def _gpu_floor_samples(x: torch.Tensor, n: int) -> Dict[str, Any]:
    """
    Samples in small chunks: the CUDA launch queue holds ~1000 commands, a longer burst makes the
    CPU block until the prefill drains and the GPU then waits for the CPU (measured on WSL2).
    """
    chunks = [_gpu_floor_chunk(x, FLOOR_CHUNK) for _ in range(max(1, n // FLOOR_CHUNK))]
    return {"empty": [v for c in chunks for v in c["empty"]], "tiny": [v for c in chunks for v in c["tiny"]],
            "prefill_ok": all(c["prefill_ok"] for c in chunks)}


def measure_event_floor(device: str, n: int = FLOOR_SAMPLES) -> Dict[str, Any]:
    """Smallest meaningful duration: empty timed intervals and a 1-element kernel (us)."""
    x = torch.zeros(1, device=device)
    for _ in range(WARMUP):
        x.add_(1.0)
    if device.startswith("cuda"):
        s = _gpu_floor_samples(x, n)
    else:
        s = {"empty": [_gap_ns() / 1e3 for _ in range(n)], "prefill_ok": None,
             "tiny": [t * 1e3 for t in time_ms(lambda: x.add_(1.0), device, 0, n)]}
    empty, tiny = s["empty"], s["tiny"]
    nonzero = sorted({round(v, 4) for v in empty + tiny if v > 0})
    floor = {
        "empty_us_p50": p50(empty), "empty_us_p90": float(np.percentile(empty, 90)),
        "empty_us_p99": float(np.percentile(empty, 99)),
        "tiny_kernel_us_p50": p50(tiny), "tiny_kernel_us_p99": float(np.percentile(tiny, 99)),
        "resolution_us": nonzero[0] if nonzero else None, "prefill_ok": s["prefill_ok"],
    }
    # error of an interval ~ empty-interval noise: >= 10x its P90 keeps it under ~10%; nothing real is
    # shorter than the cheapest kernel, so also >= 2x the 1-element kernel time
    floor["min_meaningful_us"] = max(10.0 * floor["empty_us_p90"], 2.0 * floor["tiny_kernel_us_p50"])
    return floor

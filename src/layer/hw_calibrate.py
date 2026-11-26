"""
Measure the real ceilings of a device for the Roofline (T1.2) and build hw_calibration.json.

- Compute ceiling: large square GEMM in FP32 (TF32 off), TF32 (Ampere+ GPU) and FP16 (Tensor Core), GFLOP/s.
  TF32 is the roof of "FP32" convolutions on Ampere/Ada, where cuDNN allows TF32 by default (T1.5).
- Bandwidth: dst.copy_(src) with growing sizes (shows the L2 -> DRAM step), GB/s = 2 x size / t.
- Event floor: empty CUDA event pairs and a 1-element kernel, timed GPU-side.
GPU timing uses CUDA Events, CPU timing time.perf_counter_ns ("timer" in the JSON); see hw_timing.
CLI: python -m src.layer.hw_calibrate --device cuda --hw-id rtx4060_laptop (see hw_calibrate_cli).
"""

import logging
import math
import sys
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List

import torch

from src.layer.hw_calibration_io import SCHEMA_VERSION, summarize_bandwidth, summarize_compute, summarize_floor
from src.layer.hw_env import collect_env, nvml_state, wait_cool
from src.layer.hw_timing import ITERS, PREFILL_MS, WARMUP, LATE_INTERVALS, p50, measure_event_floor, time_ms

logger = logging.getLogger(__name__)

REPEATS, TOLERANCE_PCT = 3, 5.0
PREWARM_S = 3.0
SHARED_UTIL_PCT = 5  # GPU busier than this while we idle = another process shares it
COOL_MARGIN_C = 5  # each repeat starts within 5 C of the idle temperature (if --cooldown-s)
GRAPH_NODES = 128      # copies captured per CUDA graph (removes CPU launch cost for small sizes)


def measure_gemm(n: int, dtype: torch.dtype, device: str, warmup: int = WARMUP, iters: int = ITERS) -> float:
    """GFLOP/s (from the P50 time) of one n x n x n matmul: 2 n^3 FLOP."""
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    c = torch.empty(n, n, device=device, dtype=dtype)
    ms = p50(time_ms(lambda: torch.mm(a, b, out=c), device, warmup, iters))
    del a, b, c
    return 2.0 * n**3 / (ms / 1e3) / 1e9


def _copy_fn(src: torch.Tensor, dst: torch.Tensor, copies: int, is_cuda: bool) -> Callable[[], None]:
    """Callable doing `copies` back-to-back dst.copy_(src); on GPU replayed from a CUDA graph."""
    if not is_cuda:
        def run_cpu() -> None:
            for _ in range(copies):
                dst.copy_(src)
        run_cpu.copies = copies  # type: ignore[attr-defined]
        return run_cpu
    nodes = min(GRAPH_NODES, copies)
    replays = math.ceil(copies / nodes)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dst.copy_(src)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        for _ in range(nodes):
            dst.copy_(src)

    def run_gpu() -> None:
        for _ in range(replays):
            graph.replay()
    run_gpu.graph = graph  # type: ignore[attr-defined]  # keep the graph alive with the closure
    run_gpu.copies = nodes * replays  # type: ignore[attr-defined]
    return run_gpu


def measure_copy_sweep(sizes: List[int], device: str, target_bytes: int,
                       warmup: int = WARMUP, iters: int = ITERS) -> List[Dict[str, float]]:
    """GB/s of dst.copy_(src) per size; enough copies per interval to move ~target_bytes."""
    is_cuda = device.startswith("cuda")
    points = []
    for size in sizes:
        src = torch.ones(size // 4, device=device, dtype=torch.float32)
        dst = torch.empty_like(src)
        fn = _copy_fn(src, dst, max(1, math.ceil(target_bytes / (2 * size))), is_cuda)
        ms = p50(time_ms(fn, device, warmup, iters))
        copies = fn.copies  # type: ignore[attr-defined]
        points.append({"size_bytes": size, "working_set_bytes": 2 * size, "copies_per_interval": copies,
                       "gbs": 2.0 * size * copies / (ms / 1e3) / 1e9})
        del fn, src, dst
        if is_cuda:
            torch.cuda.empty_cache()
    return points


def default_sizes(max_bytes: int, min_bytes: int = 256 * 1024) -> List[int]:
    """Copy sizes growing by sqrt(2) from min_bytes to max_bytes, rounded to 4 KiB."""
    sizes, k = [], 0
    while (size := int(round(min_bytes * 2 ** (k / 2.0) / 4096.0)) * 4096) <= max_bytes:
        sizes.append(size)
        k += 1
    return sizes


def _fp32_gemm(n: int, device: str, warmup: int, iters: int, tf32: bool = False) -> float:
    """FP32-input GEMM with TF32 forced off (real FP32 ceiling) or on (TF32 Tensor Core ceiling)."""
    old, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, tf32
    try:
        return measure_gemm(n, torch.float32, device, warmup, iters)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def _prewarm(n: int, device: str, seconds: float) -> None:
    a = torch.randn(n, n, device=device, dtype=torch.float16)
    t_end = time.perf_counter() + seconds  # wall clock only bounds the untimed warm-up loop
    while time.perf_counter() < t_end:
        torch.mm(a, a)
        torch.cuda.synchronize()
    del a


def calibrate(device: str = "cuda", hw_id: str = "unknown", repeats: int = REPEATS, quick: bool = False,
              cooldown_s: float = 0.0) -> Dict[str, Any]:
    """Run the full protocol `repeats` times and return the hw_calibration dict."""
    is_cuda = device.startswith("cuda")
    if is_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    warmup, iters = (3, 5) if quick else (WARMUP, ITERS)
    n = (1024 if quick else 4096) if is_cuda else (256 if quick else 2048)  # 4096: saturates, heats less
    max_copy = ((16 if quick else 1024) if is_cuda else (4 if quick else 256)) * 2**20
    target = ((64 if quick else 2048) if is_cuda else (8 if quick else 128)) * 2**20
    sizes = default_sizes(max_copy)
    env = collect_env(device)
    env["allow_tf32"] = False  # forced off for the FP32 GEMM, on for the TF32 one (restored afterwards)
    has_tf32 = is_cuda and torch.cuda.get_device_capability(0) >= (8, 0)
    LATE_INTERVALS.update(late=0, total=0)
    cool_to_c = (nvml_state()["temp_c"] or 0) + COOL_MARGIN_C if is_cuda else None
    if is_cuda:  # bring the clocks up before anything is timed (laptop GPUs idle at ~300 MHz)
        _prewarm(n, device, 0.5 if quick else PREWARM_S)
    fp32, tf32, fp16, sweeps, floors, states = [], [], [], [], [], []
    for r in range(repeats):
        waited = wait_cool(cool_to_c, cooldown_s) if is_cuda else 0.0
        if is_cuda:
            time.sleep(1.0)  # 1 s with nothing of ours on the GPU: util_pct below then shows OTHER users
        before = nvml_state() if is_cuda else {}
        fp32.append(_fp32_gemm(n, device, warmup, iters))
        if has_tf32:
            tf32.append(_fp32_gemm(n, device, warmup, iters, tf32=True))
        if is_cuda:
            fp16.append(measure_gemm(n, torch.float16, device, warmup, iters))
        after_gemm = nvml_state() if is_cuda else {}
        sweeps.append(measure_copy_sweep(sizes, device, target, warmup, iters))
        floors.append(measure_event_floor(device))
        states.append({"repeat": r, "cooldown_waited_s": waited, "before": before, "after_gemm": after_gemm,
                       "after_copy": nvml_state() if is_cuda else {}})
        logger.info("repeat %d/%d: fp32 %.0f GFLOP/s%s%s", r + 1, repeats, fp32[-1],
                    f", tf32 {tf32[-1]:.0f}" if tf32 else "", f", fp16 {fp16[-1]:.0f} GFLOP/s" if fp16 else "")
    bandwidth = summarize_bandwidth(sweeps, env.get("l2_cache_bytes"))
    compute = {"fp32": summarize_compute(n, 2.0 * n**3, fp32),
               "tf32": summarize_compute(n, 2.0 * n**3, tf32) if tf32 else None,
               "fp16": summarize_compute(n, 2.0 * n**3, fp16) if fp16 else None}
    headline = [compute["fp32"]["spread_pct"], bandwidth["l2_gbs_spread_pct"], bandwidth["dram_gbs_spread_pct"]]
    headline += [compute[k]["spread_pct"] for k in ("tf32", "fp16") if compute[k]]
    flags = [s[k] for s in states for k in ("before", "after_gemm", "after_copy")]
    return {
        "schema_version": SCHEMA_VERSION, "hw_id": hw_id,
        "device_name": torch.cuda.get_device_name(0) if is_cuda else f"CPU {env['cpu']}",
        "device_type": "cuda" if is_cuda else "cpu", "timer": "cuda_event" if is_cuda else "perf_counter",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {"warmup": warmup, "iters": iters, "repeats": repeats, "stat": "p50",
                     "tolerance_pct": TOLERANCE_PCT, "quick": quick, "cooldown_s": cooldown_s,
                     "cool_to_c": cool_to_c,
                     "prefill_ms": PREFILL_MS if is_cuda else None, "prefill_late_intervals": dict(LATE_INTERVALS)},
        "env": env, "compute": compute, "bandwidth": bandwidth, "event_floor": summarize_floor(floors),
        "gpu_state": states, "max_spread_pct": max(headline), "stable": max(headline) < TOLERANCE_PCT,
        "throttled": any(f.get("throttled") for f in flags),
        "power_capped": any(f.get("power_capped") for f in flags),
        "gpu_shared": any((s["before"].get("util_pct") or 0) > SHARED_UTIL_PCT for s in states),
    }


if __name__ == "__main__":
    from src.layer.hw_calibrate_cli import main
    sys.exit(main())

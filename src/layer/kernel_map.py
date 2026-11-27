"""Profile which GPU kernels each layer launches, in the ``eager`` variant (T1.3).

The hooks open a ``record_function("layer::<name>#<call>")`` range around every target layer
(same targets as LayerProfilerPlugin), torch.profiler records the kernels, and kernel_trace maps
each kernel back to its range. Run this pass separately from the CUDA Event pass: profiler and
event hooks on the same forward would time each other's overhead.
"""

import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from src.layer.flops import run_model, select_targets
from src.layer.kernel_trace import kernels_from_trace, layer_kernel_time, range_name

try:
    import torch
    from torch.profiler import ProfilerActivity, profile, record_function, schedule
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

MATCH_TOLERANCE = 0.10


class LayerRangeHooks:
    """Wrap every target layer's forward in a named profiler range; reused modules get #call."""

    def __init__(self, model: Any, exclude_types: Optional[Tuple[type, ...]] = None) -> None:
        self.model, self.exclude_types = model, exclude_types
        self._handles: List[Any] = []
        self._open: Dict[str, List[Any]] = {}
        self._calls: Dict[str, int] = {}

    def _pre(self, name: str) -> Callable:
        def hook(module: Any, inputs: Any) -> None:
            idx = self._calls.get(name, 0)
            self._calls[name] = idx + 1
            rf = record_function(range_name(name, idx))
            rf.__enter__()
            self._open.setdefault(name, []).append(rf)
        return hook

    def _post(self, name: str) -> Callable:
        def hook(module: Any, inputs: Any, output: Any) -> None:
            stack = self._open.get(name)
            if stack:
                stack.pop().__exit__(None, None, None)
        return hook

    def new_iteration(self) -> None:
        self._calls.clear()

    def attach(self) -> "LayerRangeHooks":
        for name, module in select_targets(self.model, self.exclude_types):
            self._handles.append(module.register_forward_pre_hook(self._pre(name)))
            self._handles.append(module.register_forward_hook(self._post(name)))
        return self

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def profile_step_kernels(step: Callable[[], Any], trace_path: Path, n_active: int = 5) -> pd.DataFrame:
    """Record ``n_active`` calls of ``step`` under torch.profiler, return the kernels table.

    Each call is followed by a synchronize, so the kernels of one step never spill into the
    next ``ProfilerStep`` range. The caller warms up first.
    """
    if not HAS_TORCH or not torch.cuda.is_available():
        raise RuntimeError("profiling kernels needs a CUDA device")
    trace_path = Path(trace_path)
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize()
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        schedule=schedule(wait=0, warmup=1, active=n_active, repeat=1),
        on_trace_ready=lambda p: p.export_chrome_trace(str(trace_path)),
    ) as prof:
        for _ in range(n_active + 1):
            step()
            torch.cuda.synchronize()
            prof.step()
    return kernels_from_trace(trace_path)


def profile_kernels(
    model: Any, inputs: Any, trace_path: Path, n_warmup: int = 10, n_active: int = 5,
) -> pd.DataFrame:
    """Warm up, record ``n_active`` forwards with layer ranges, return the kernels table."""
    if not HAS_TORCH or not torch.cuda.is_available():
        raise RuntimeError("profile_kernels needs a CUDA device")
    hooks = LayerRangeHooks(model).attach()

    def step() -> None:
        hooks.new_iteration()
        run_model(model, inputs)

    try:
        with torch.no_grad():
            for _ in range(n_warmup):
                step()
            return profile_step_kernels(step, trace_path, n_active)
    finally:
        hooks.detach()


def cpu_gpu_clock_ratio(seconds: float = 1.0, n: int = 1024) -> float:
    """CPU clock time / CUDA Event time over a burst of GEMMs (should be ~1.00).

    torch.profiler puts kernel timestamps on the CPU clock, CUDA Events use the GPU timer. On WSL2
    the VM clock can drift (measured 26/11 on the RTX 4060 laptop: CPU clock 9 % fast against both
    the Windows host clock and the GPU timer); then every kernel duration in the trace is inflated
    by this ratio while Event times are not. Record it next to every kernel-vs-event comparison.
    """
    a = torch.randn(n, n, device="cuda")
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    start.record()
    while time.perf_counter() - t0 < seconds:
        for _ in range(8):
            a @ a
    stop.record()
    torch.cuda.synchronize()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    return wall_ms / max(start.elapsed_time(stop), 1e-6)


def compare_with_events(
    kernels: pd.DataFrame, layers: pd.DataFrame, tolerance: float = MATCH_TOLERANCE,
) -> pd.DataFrame:
    """Kernel time of each layer call vs. its CUDA Event median from LayerProfilerPlugin.

    ``layers`` is the plugin's per-iteration table (layer_name, call_index, time_ms). Returns one
    row per (layer, call) with ``ratio`` = kernel_ms / event_ms and ``match`` = |ratio - 1| <= tol.
    """
    events = layers.groupby(["layer_name", "call_index"], as_index=False)["time_ms"].median()
    events = events.rename(columns={"time_ms": "event_ms"})
    out = events.merge(layer_kernel_time(kernels), on=["layer_name", "call_index"], how="outer")
    out[["event_ms", "kernel_ms"]] = out[["event_ms", "kernel_ms"]].fillna(0.0)
    out["ratio"] = out["kernel_ms"] / out["event_ms"].where(out["event_ms"] > 0)
    out["match"] = (out["ratio"] - 1.0).abs() <= tolerance
    return out


def match_stats(cmp: pd.DataFrame, min_event_ms: float = 0.0) -> Dict[str, Optional[float]]:
    """Share of layer calls within tolerance, and share of event time they cover.

    ``min_event_ms`` drops calls shorter than the CUDA Event floor, where the event time is mostly
    timer overhead rather than kernel time. No call left: the shares are None, not 0.
    """
    c = cmp[cmp["event_ms"] >= min_event_ms]
    total = c["event_ms"].sum()
    if c.empty or total <= 0:
        return {"n_calls": int(len(c)), "match_pct": None, "match_time_pct": None,
                "kernel_over_event": None, "ratio_p50": None, "ratio_p10": None, "ratio_p90": None}
    return {
        "n_calls": int(len(c)),
        "match_pct": float(100.0 * c["match"].mean()),
        "match_time_pct": float(100.0 * c.loc[c["match"], "event_ms"].sum() / total),
        "kernel_over_event": float(c["kernel_ms"].sum() / total),
        "ratio_p50": float(c["ratio"].median()),
        "ratio_p10": float(c["ratio"].quantile(0.10)),
        "ratio_p90": float(c["ratio"].quantile(0.90)),
    }

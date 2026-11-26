"""GPU busy time from a torch.profiler Chrome trace: union of kernel intervals (T1.4).

Kernels on different streams can overlap, so summing their durations over-counts. The union of
[ts, ts + dur) intervals is the time at least one kernel was running. GPU idle share of one
iteration is then 1 - busy / P50, with P50 taken from the clean run without profiler (plan §6.4).
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

TraceLike = Union[str, Path, Dict[str, Any], Sequence[Dict[str, Any]]]
Interval = Tuple[float, float]

KERNEL_CATS: Tuple[str, ...] = ("kernel",)
_STEP_RE = re.compile(r"^ProfilerStep#(\d+)$")


def load_events(trace: TraceLike) -> List[Dict[str, Any]]:
    """Accept a trace file path, a loaded trace dict, or a list of events."""
    if isinstance(trace, (str, Path)):
        trace = json.loads(Path(trace).read_text(encoding="utf-8"))
    if isinstance(trace, dict):
        return list(trace.get("traceEvents", []))
    return list(trace)


def kernel_intervals(
    events: Iterable[Dict[str, Any]],
    start_us: Optional[float] = None,
    end_us: Optional[float] = None,
    cats: Tuple[str, ...] = KERNEL_CATS,
) -> List[Interval]:
    """[start, end) in microseconds of every kernel, clipped to the optional window."""
    out: List[Interval] = []
    for e in events:
        if e.get("cat") not in cats or "ts" not in e:
            continue
        a, b = float(e["ts"]), float(e["ts"]) + float(e.get("dur", 0.0))
        if start_us is not None:
            a = max(a, start_us)
        if end_us is not None:
            b = min(b, end_us)
        if b > a:
            out.append((a, b))
    return out


def union_us(intervals: Iterable[Interval]) -> float:
    """Total length covered by at least one interval (overlaps counted once)."""
    total, cur_a, cur_b = 0.0, None, None
    for a, b in sorted(intervals):
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                total += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        total += cur_b - cur_a
    return total


def gpu_busy_ms(trace: TraceLike, start_us: Optional[float] = None, end_us: Optional[float] = None) -> float:
    """Milliseconds at least one kernel ran, over the whole trace or inside [start_us, end_us)."""
    return union_us(kernel_intervals(load_events(trace), start_us, end_us)) / 1000.0


def gpu_busy_per_step(trace: TraceLike) -> Dict[int, float]:
    """Busy ms per ProfilerStep, using the GPU-side step windows the profiler writes
    (`gpu_user_annotation`), since kernels run later than the CPU step that launched them."""
    events = load_events(trace)
    out: Dict[int, float] = {}
    for e in events:
        m = _STEP_RE.match(str(e.get("name", "")))
        if e.get("cat") != "gpu_user_annotation" or m is None:
            continue
        a = float(e["ts"])
        out[int(m.group(1))] = union_us(kernel_intervals(events, a, a + float(e.get("dur", 0.0)))) / 1000.0
    return dict(sorted(out.items()))


def gpu_idle_pct(busy_ms: float, p50_ms: float) -> Optional[float]:
    """GPU idle share (%) of one iteration; None when the clean P50 is missing."""
    if p50_ms <= 0:
        return None
    return max(0.0, 1.0 - busy_ms / p50_ms) * 100.0

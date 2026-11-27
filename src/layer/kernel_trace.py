"""Read a torch.profiler Chrome trace into one row per GPU kernel, with its parent layer (T1.3).

How a kernel finds its layer: every kernel carries a ``correlation`` id shared with the CPU call
that launched it (``cudaLaunchKernel``, ``cuLaunchKernel``...). That launch happened on the CPU
inside the ``layer::<name>#<call>`` range opened by the layer hook, and inside one
``ProfilerStep#N`` range. The innermost layer range containing the launch timestamp, on the same
thread, is the parent. Kernels launched outside every layer (functional ops such as the residual
``x + identity``) get an empty ``layer_name``.
"""

import bisect
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd

from src.layer.kernel_groups import classify_kernel, group_share

LAYER_PREFIX = "layer::"
STEP_PREFIX = "ProfilerStep#"
KERNEL_COLUMNS = [
    "step", "layer_name", "call_index", "kernel_name", "group", "start_us", "dur_us", "stream",
]
_LAUNCH_CATS = ("cuda_runtime", "cuda_driver")

TraceLike = Union[str, Path, Dict[str, Any], Sequence[Dict[str, Any]]]
_Range = Tuple[float, float, str]


def range_name(layer_name: str, call_index: int) -> str:
    """Label the hook gives each layer call; parse_range_name reverses it."""
    return f"{LAYER_PREFIX}{layer_name}#{call_index}"


def parse_range_name(label: str) -> Tuple[str, int]:
    body = label[len(LAYER_PREFIX):]
    name, _, idx = body.rpartition("#")
    return (name, int(idx)) if name and idx.isdigit() else (body, 0)


# Kineto writes a negative span as "-2614466.-165" when the WSL clock steps back (seen 26/11 on the
# "PyTorch Profiler" span, never on kernels): invalid JSON, repaired to -2614466.165 before parsing.
_BROKEN_NEGATIVE = re.compile(r"(-?\d+)\.-(\d+)")


def _parse(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return json.loads(_BROKEN_NEGATIVE.sub(r"\1.\2", text))


def _load(trace: TraceLike) -> List[Dict[str, Any]]:
    if isinstance(trace, (str, Path)):
        trace = _parse(Path(trace).read_text(encoding="utf-8"))
    return list(trace.get("traceEvents", [])) if isinstance(trace, dict) else list(trace)


def _ranges_by_tid(events: List[Dict[str, Any]], prefix: str) -> Dict[Any, List[_Range]]:
    out: Dict[Any, List[_Range]] = {}
    for e in events:
        if e.get("cat") == "user_annotation" and str(e.get("name", "")).startswith(prefix):
            ts = float(e["ts"])
            out.setdefault(e.get("tid"), []).append((ts, ts + float(e.get("dur", 0.0)), e["name"]))
    for rs in out.values():
        rs.sort()
    return out


def _innermost(ranges: List[_Range], starts: List[float], t: float) -> Optional[str]:
    """Latest-starting range that still contains t (ranges nest, so that one is innermost)."""
    i = bisect.bisect_right(starts, t) - 1
    while i >= 0:
        a, b, name = ranges[i]
        if a <= t <= b:
            return name
        i -= 1
    return None


class _Index:
    def __init__(self, by_tid: Dict[Any, List[_Range]]) -> None:
        self.by_tid = by_tid
        self.starts = {tid: [r[0] for r in rs] for tid, rs in by_tid.items()}

    def find(self, tid: Any, t: float) -> Optional[str]:
        rs = self.by_tid.get(tid)
        return _innermost(rs, self.starts[tid], t) if rs else None


def kernels_from_trace(trace: TraceLike) -> pd.DataFrame:
    """One row per kernel inside a ProfilerStep; ``start_us`` is relative to the step's first kernel."""
    events = _load(trace)
    launches = {
        e["args"]["correlation"]: e for e in events
        if e.get("cat") in _LAUNCH_CATS and "correlation" in e.get("args", {})
    }
    layers, steps = _Index(_ranges_by_tid(events, LAYER_PREFIX)), _Index(_ranges_by_tid(events, STEP_PREFIX))
    rows: List[Dict[str, Any]] = []
    for k in events:
        if k.get("cat") != "kernel":
            continue
        launch = launches.get(k.get("args", {}).get("correlation"))
        if launch is None:
            continue
        t, tid = float(launch["ts"]), launch.get("tid")
        step = steps.find(tid, t)
        if step is None:
            continue
        layer = layers.find(tid, t)
        name, call = parse_range_name(layer) if layer else ("", -1)
        rows.append({
            "step": int(step[len(STEP_PREFIX):]), "layer_name": name, "call_index": call,
            "kernel_name": k["name"], "group": classify_kernel(k["name"]),
            "start_us": float(k["ts"]), "dur_us": float(k.get("dur", 0.0)),
            "stream": k.get("args", {}).get("stream"),
        })
    df = pd.DataFrame(rows, columns=KERNEL_COLUMNS)
    if not df.empty:
        df["start_us"] -= df.groupby("step")["start_us"].transform("min")
        df = df.sort_values(["step", "start_us"]).reset_index(drop=True)
    return df


def layer_kernel_time(kernels: pd.DataFrame) -> pd.DataFrame:
    """Kernel time of each (layer, call) per step, then the median over steps, in ms."""
    k = kernels[kernels["layer_name"] != ""]
    per_step = k.groupby(["layer_name", "call_index", "step"], as_index=False).agg(
        kernel_ms=("dur_us", lambda s: s.sum() / 1000.0), n_kernels=("dur_us", "size"),
    )
    return per_step.groupby(["layer_name", "call_index"], as_index=False).agg(
        kernel_ms=("kernel_ms", "median"), n_kernels=("n_kernels", "median"),
    )


def kernel_summary(kernels: pd.DataFrame) -> Dict[str, Any]:
    """Per-step totals and group shares for layer_meta.json."""
    if kernels.empty:
        return {"n_steps": 0}
    n_steps = kernels["step"].nunique()
    share = group_share(kernels["group"], kernels["dur_us"])
    outside = kernels.loc[kernels["layer_name"] == "", "dur_us"].sum()
    return {
        "n_steps": int(n_steps),
        "kernels_per_step": float(len(kernels) / n_steps),
        "kernel_ms_per_step": float(kernels["dur_us"].sum() / 1000.0 / n_steps),
        "tensor_core_pct": share["tensor_core"],
        "layout_pct": share["layout"],
        "group_pct": share,
        "outside_layer_pct": float(100.0 * outside / kernels["dur_us"].sum()),
    }

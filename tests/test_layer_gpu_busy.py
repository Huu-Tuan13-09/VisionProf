"""T1.4: GPU busy time as the union of kernel intervals in a profiler trace."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.layer.gpu_busy import gpu_busy_ms, gpu_busy_per_step, gpu_idle_pct, union_us


def _k(ts: float, dur: float, name: str = "k") -> dict:
    return {"cat": "kernel", "name": name, "ts": ts, "dur": dur, "ph": "X"}


def _step(n: int, ts: float, dur: float) -> dict:
    return {"cat": "gpu_user_annotation", "name": f"ProfilerStep#{n}", "ts": ts, "dur": dur, "ph": "X"}


def test_union_counts_overlap_once() -> None:
    # two streams: [0,100) and [50,150) overlap 50 us; [200,210) is separate; [20,30) nested
    assert union_us([(0, 100), (50, 150), (200, 210), (20, 30)]) == 160


def test_busy_ignores_non_kernel_events() -> None:
    events = [_k(0, 100), _k(50, 100), {"cat": "cuda_runtime", "ts": 0, "dur": 999},
              {"cat": "cpu_op", "ts": 0, "dur": 999}]
    assert gpu_busy_ms(events) == 0.15


def test_busy_clips_to_window() -> None:
    events = [_k(0, 100), _k(150, 100)]
    assert gpu_busy_ms(events, start_us=50, end_us=200) == 0.1


def test_busy_per_step_uses_gpu_windows() -> None:
    events = [
        {"cat": "user_annotation", "name": "ProfilerStep#1", "ts": 0, "dur": 20},  # CPU side: ignored
        _step(1, 10, 100), _k(10, 60), _k(40, 70),       # overlap -> 100 us busy
        _step(2, 200, 100), _k(200, 30), _k(260, 40),    # gap -> 70 us busy
    ]
    assert gpu_busy_per_step({"traceEvents": events}) == {1: 0.1, 2: 0.07}


def test_reads_trace_file(tmp_path: Any = None) -> None:
    if tmp_path is None: return
    f = Path(tmp_path) / "trace.json"
    f.write_text(json.dumps({"traceEvents": [_k(0, 500), _k(100, 100)]}), encoding="utf-8")
    assert gpu_busy_ms(f) == 0.5 and gpu_busy_ms(str(f)) == 0.5


def test_empty_trace_and_idle_share() -> None:
    assert gpu_busy_ms([]) == 0.0 and gpu_busy_per_step([]) == {}
    assert gpu_idle_pct(3.35, 6.88) == 100 * (1 - 3.35 / 6.88)
    assert gpu_idle_pct(7.0, 6.0) == 0.0
    assert gpu_idle_pct(1.0, 0.0) is None

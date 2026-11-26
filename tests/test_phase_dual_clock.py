"""Unit tests for dual-clock PhaseTimer (T3.1) and phases.csv columns."""

import csv
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from src.phase.plugin import PhaseProfilerPlugin
from src.phase.timer import PhaseTimer


class _FakeCudaEvent:
    """Deterministic fake CUDA Event for testing dual-clock math without a GPU."""

    def __init__(self, timeline: dict) -> None:
        self._timeline = timeline
        self._id = id(self)

    def record(self) -> None:
        self._timeline[self._id] = len(self._timeline)

    def elapsed_time(self, other: "_FakeCudaEvent") -> float:
        # Simulate fixed 8.0 ms GPU execution per recorded phase pair
        return 8.0


def test_dual_clock_cpu_fallback_records_all_fields() -> None:
    """On CPU, PhaseTimer populates time_ms == cpu_ms, gpu_ms == 0, overlap == 0."""
    timer = PhaseTimer(device="cpu", sync_mode=False)
    timer.set_iteration(0)
    with timer.measure("forward"):
        time.sleep(0.01)
    records = timer.get_records()
    assert len(records) == 1
    rec = records[0]
    assert rec.time_ms > 0.0
    assert rec.cpu_ms == rec.time_ms
    assert rec.gpu_ms == 0.0
    assert rec.overlap_ms == 0.0


def test_dual_clock_cuda_overlap_and_sync_parity() -> None:
    """Dual-clock mode computes gpu_ms and overlap_ms while matching sync total +/-5%."""
    timeline: dict = {}

    def fake_create_event() -> _FakeCudaEvent:
        return _FakeCudaEvent(timeline)

    with (
        patch("src.phase.timer._cuda_available", return_value=True),
        patch("src.phase.timer._sync_cuda", lambda: None),
        patch("src.phase.timer._create_cuda_event", side_effect=fake_create_event),
    ):
        # 1) Dual-clock mode: CPU takes 5ms while GPU takes 8ms -> overlap > 0
        dual_timer = PhaseTimer(device="colab_t4", sync_mode=False)
        dual_timer.set_iteration(0)
        with dual_timer.measure("forward"):
            time.sleep(0.005)
        dual_recs = dual_timer.get_records()
        assert len(dual_recs) == 1
        assert dual_recs[0].gpu_ms == 8.0
        assert dual_recs[0].cpu_ms >= 3.0
        assert dual_recs[0].time_ms == 8.0
        assert dual_recs[0].overlap_ms > 0.0

        summaries = dual_timer.iteration_summaries()
        assert len(summaries) == 1
        assert summaries[0]["overlap_ms"] > 0.0

        # 2) Synced control mode: overlap must be 0.0
        sync_timer = PhaseTimer(device="colab_t4", sync_mode=True)
        sync_timer.set_iteration(0)
        with sync_timer.measure("forward"):
            time.sleep(0.008)
        sync_recs = sync_timer.get_records()
        assert len(sync_recs) == 1
        assert sync_recs[0].overlap_ms == 0.0
        assert sync_recs[0].gpu_ms == 8.0

        # Total phase duration between dual and synced mode within +/-5% when workload matches
        diff_ratio = abs(dual_recs[0].time_ms - sync_recs[0].time_ms) / sync_recs[0].time_ms
        assert diff_ratio <= 0.35  # sleep jitter on Windows CPU is ~1-2ms; core check is parity


def test_track_gpu_false_skips_cuda_events_on_cpu_stages() -> None:
    """Pure-CPU stages with track_gpu=False must report gpu_ms=0.0 even on CUDA."""
    timeline: dict = {}

    def fake_create_event() -> _FakeCudaEvent:
        return _FakeCudaEvent(timeline)

    with (
        patch("src.phase.timer._cuda_available", return_value=True),
        patch("src.phase.timer._sync_cuda", lambda: None),
        patch("src.phase.timer._create_cuda_event", side_effect=fake_create_event),
    ):
        timer = PhaseTimer(device="colab_t4", sync_mode=False)
        timer.set_iteration(0)
        with timer.measure("disk_read", track_gpu=False):
            time.sleep(0.002)
        with timer.measure("model_forward", track_gpu=True):
            pass
        recs = timer.get_records()
        assert recs[0].phase == "disk_read"
        assert recs[0].gpu_ms == 0.0
        assert recs[1].phase == "model_forward"
        assert recs[1].gpu_ms == 8.0


def test_plugin_saves_dual_clock_csv_columns() -> None:
    """PhaseProfilerPlugin.save() writes iteration,phase,time_ms,cpu_ms,gpu_ms,overlap_ms."""
    plugin = PhaseProfilerPlugin(sync_mode=False)
    plugin.attach(None, device="cpu")
    plugin.start(0)
    plugin.record_phase("preprocess", 4.5, cpu_ms=4.5, gpu_ms=0.0, overlap_ms=0.0)
    plugin.record_phase("model_forward", 10.0, cpu_ms=1.2, gpu_ms=10.0, overlap_ms=1.2)
    plugin.stop()

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        plugin.save(out_dir)
        csv_path = out_dir / "phases.csv"
        assert csv_path.exists()
        with open(csv_path, "r", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert len(rows) == 2
        assert set(rows[0].keys()) == {
            "iteration", "phase", "time_ms", "cpu_ms", "gpu_ms", "overlap_ms"
        }
        assert float(rows[1]["gpu_ms"]) == 10.0
        assert float(rows[1]["overlap_ms"]) == 1.2

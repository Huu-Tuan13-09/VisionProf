"""PhaseProfilerPlugin implementing stage/phase level profiling to phases.csv.

Implements the ProfilerPlugin interface (Mục 8.1). The plugin wraps PhaseTimer
and coordinates with the run loop:

    plugin.attach(model, device)
    for i in range(n_iters):
        plugin.start(i)
        with plugin.timer.measure("forward"):
            ...
        plugin.stop()
    plugin.save(out_dir)
"""

import csv
import logging
import time
from pathlib import Path
from typing import Any, Optional

from src.core.interfaces import ProfilerPlugin
from src.core.types import PhaseRecord
from src.phase.timer import PhaseTimer

logger = logging.getLogger(__name__)


class PhaseProfilerPlugin(ProfilerPlugin):
    """Profiler plugin capturing CPU, GPU, and overlap stage durations."""

    name: str = "phase"

    def __init__(self, sync_mode: bool = False) -> None:
        self.sync_mode: bool = sync_mode
        self.timer = PhaseTimer(device="cpu", sync_mode=sync_mode)
        self.device: str = "cpu"
        self._current_iter: int = 0
        self._iter_start_time: float = 0.0
        self._recorded_in_current_iter: bool = False

    def attach(self, model: Any, device: str) -> None:
        """Initialize plugin state with target model and device."""
        self.device = device
        self.timer = PhaseTimer(device=device, sync_mode=self.sync_mode)
        logger.info("Attached PhaseProfilerPlugin on %s (sync_mode=%s)", device, self.sync_mode)

    def start(self, iteration: int) -> None:
        """Signal start of iteration."""
        self._current_iter = iteration
        self.timer.set_iteration(iteration)
        self._iter_start_time = time.perf_counter()
        self._recorded_in_current_iter = False

    def stop(self) -> None:
        """Flush deferred GPU events and record default forward phase if needed."""
        self.timer.flush()
        has_iter_records = any(
            r.iteration == self._current_iter for r in self.timer._records
        )
        if not self._recorded_in_current_iter and not has_iter_records and self._iter_start_time > 0.0:
            elapsed_ms = (time.perf_counter() - self._iter_start_time) * 1000.0
            self.record_phase("forward", elapsed_ms)

    def record_phase(
        self,
        phase_name: str,
        duration_ms: float,
        cpu_ms: Optional[float] = None,
        gpu_ms: float = 0.0,
        overlap_ms: float = 0.0,
    ) -> None:
        """Directly append an explicit phase record."""
        self._recorded_in_current_iter = True
        resolved_cpu = round(duration_ms if cpu_ms is None else cpu_ms, 4)
        self.timer.add_record(
            PhaseRecord(
                iteration=self._current_iter,
                phase=phase_name,
                time_ms=round(duration_ms, 4),
                cpu_ms=resolved_cpu,
                gpu_ms=round(gpu_ms, 4),
                overlap_ms=round(overlap_ms, 4),
            )
        )

    def get_summary(self) -> dict:
        """Return mean duration per phase across all recorded iterations."""
        return self.timer.summary()

    def save(self, out_dir: Path) -> None:
        """Write collected phase records (including dual-clock fields) to phases.csv."""
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_file = out_dir / "phases.csv"
        records = self.timer.get_records()

        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["iteration", "phase", "time_ms", "cpu_ms", "gpu_ms", "overlap_ms"])
            for r in records:
                writer.writerow([
                    r.iteration,
                    r.phase,
                    r.time_ms,
                    r.cpu_ms,
                    r.gpu_ms,
                    r.overlap_ms,
                ])

        logger.info("Saved %d phase records to %s", len(records), csv_file)

"""Dual-clock context manager for pipeline and training execution phases.

Supports two timing modes:
- ``sync_mode=False`` (default): Dual-clock mode measuring non-blocking CPU
  busy time (``cpu_ms``) and deferred CUDA Events GPU time (``gpu_ms``), plus
  CPU-GPU parallel execution overlap (``overlap_ms``) synchronized once per
  iteration at ``flush()``.
- ``sync_mode=True``: Legacy control mode calling ``torch.cuda.synchronize()``
  around every phase so total iteration time can be cross-checked (+/-5%).
"""

import logging
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Optional

from src.core.types import PhaseRecord

logger = logging.getLogger(__name__)


def _is_cuda_device(device: str) -> bool:
    """Return True if target device identifier refers to a CUDA GPU."""
    lower = device.lower()
    return "cuda" in lower or "t4" in lower or "rtx" in lower


def _cuda_available() -> bool:
    """Check whether PyTorch CUDA runtime is available."""
    try:
        import torch
        return bool(torch.cuda.is_available())
    except ImportError:
        return False


def _sync_cuda() -> None:
    """Synchronize CUDA stream when PyTorch CUDA is available."""
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except ImportError:
        pass


def _create_cuda_event() -> Optional[Any]:
    """Create a timing-enabled CUDA event when CUDA is active."""
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.Event(enable_timing=True)
    except ImportError:
        pass
    return None


@dataclass
class _PendingPhase:
    """Deferred phase entry awaiting single end-of-iteration CUDA flush."""
    iteration: int
    phase: str
    cpu_ms: float
    iter_t0: float
    start_evt: Optional[Any]
    end_evt: Optional[Any]


class PhaseTimer:
    """Dual-clock multi-phase timer for CPU, GPU, and CPU-GPU overlap."""

    def __init__(self, device: str = "cpu", sync_mode: bool = False) -> None:
        self._records: List[PhaseRecord] = []
        self._pending: List[_PendingPhase] = []
        self._iter_walls: Dict[int, float] = {}
        self._current_iter: int = 0
        self._iter_t0: Optional[float] = None
        self.device: str = device
        self.sync_mode: bool = sync_mode

    def set_iteration(self, iteration: int) -> None:
        """Set active iteration index, flushing any prior pending GPU events."""
        if self._pending and iteration != self._current_iter:
            self.flush()
        self._current_iter = iteration
        self._iter_t0 = None

    def set_device(self, device: str) -> None:
        """Update target device and flush any pending measurements."""
        if self._pending:
            self.flush()
        self.device = device

    @contextmanager
    def measure(
        self, phase_name: str, track_gpu: bool = True
    ) -> Generator[None, None, None]:
        """Context manager measuring CPU and GPU duration of a phase."""
        use_cuda = track_gpu and _is_cuda_device(self.device) and _cuda_available()
        if self.sync_mode or not use_cuda:
            yield from self._measure_synced(phase_name, use_cuda)
            return

        start_evt = _create_cuda_event()
        end_evt = _create_cuda_event()
        t0 = time.perf_counter()
        if self._iter_t0 is None:
            self._iter_t0 = t0
        if start_evt is not None:
            start_evt.record()
        try:
            yield
        finally:
            t1 = time.perf_counter()
            if end_evt is not None:
                end_evt.record()
            cpu_ms = max(0.0, (t1 - t0) * 1000.0)
            self._pending.append(
                _PendingPhase(
                    iteration=self._current_iter,
                    phase=phase_name,
                    cpu_ms=cpu_ms,
                    iter_t0=self._iter_t0,
                    start_evt=start_evt,
                    end_evt=end_evt,
                )
            )

    def _measure_synced(
        self, phase_name: str, use_cuda: bool
    ) -> Generator[None, None, None]:
        """Legacy synchronized measurement mode (or CPU-only mode)."""
        if use_cuda:
            _sync_cuda()
        start_evt = _create_cuda_event() if use_cuda else None
        end_evt = _create_cuda_event() if use_cuda else None
        t0 = time.perf_counter()
        if start_evt is not None:
            start_evt.record()
        try:
            yield
        finally:
            if end_evt is not None:
                end_evt.record()
            if use_cuda:
                _sync_cuda()
            t1 = time.perf_counter()
            wall_ms = max(0.0, (t1 - t0) * 1000.0)
            gpu_ms = (
                max(0.0, float(start_evt.elapsed_time(end_evt)))
                if start_evt is not None and end_evt is not None
                else 0.0
            )
            self._records.append(
                PhaseRecord(
                    iteration=self._current_iter,
                    phase=phase_name,
                    time_ms=round(wall_ms, 4),
                    cpu_ms=round(wall_ms, 4),
                    gpu_ms=round(gpu_ms, 4),
                    overlap_ms=0.0,
                )
            )
            logger.debug(
                "Synced phase '%s' iter=%d: wall=%.4f ms gpu=%.4f ms",
                phase_name, self._current_iter, wall_ms, gpu_ms,
            )

    def flush(self) -> None:
        """Synchronize CUDA once and resolve pending dual-clock phase timings."""
        if not self._pending:
            return
        if _is_cuda_device(self.device):
            _sync_cuda()
        flush_t1 = time.perf_counter()

        by_iter: Dict[int, List[_PendingPhase]] = defaultdict(list)
        for item in self._pending:
            by_iter[item.iteration].append(item)
        self._pending.clear()
        self._iter_t0 = None

        for it, items in sorted(by_iter.items()):
            self._resolve_iteration(it, items, flush_t1)

    def _resolve_iteration(
        self, iteration: int, items: List[_PendingPhase], flush_t1: float
    ) -> None:
        """Compute gpu_ms and CPU-GPU overlap_ms for one flushed iteration."""
        iter_wall_ms = max(0.0, (flush_t1 - items[0].iter_t0) * 1000.0)
        self._iter_walls[iteration] = round(iter_wall_ms, 4)

        resolved: List[tuple[str, float, float, float]] = []
        sum_cpu = 0.0
        sum_gpu = 0.0
        sum_effective = 0.0
        for item in items:
            gpu_ms = (
                max(0.0, float(item.start_evt.elapsed_time(item.end_evt)))
                if item.start_evt is not None and item.end_evt is not None
                else 0.0
            )
            eff_ms = max(item.cpu_ms, gpu_ms)
            sum_cpu += item.cpu_ms
            sum_gpu += gpu_ms
            sum_effective += eff_ms
            resolved.append((item.phase, eff_ms, item.cpu_ms, gpu_ms))

        iter_overlap = max(0.0, sum_cpu + sum_gpu - iter_wall_ms)
        for phase_name, eff_ms, cpu_ms, gpu_ms in resolved:
            share = (
                iter_overlap * (eff_ms / sum_effective)
                if sum_effective > 0.0 and iter_overlap > 0.0
                else 0.0
            )
            self._records.append(
                PhaseRecord(
                    iteration=iteration,
                    phase=phase_name,
                    time_ms=round(eff_ms, 4),
                    cpu_ms=round(cpu_ms, 4),
                    gpu_ms=round(gpu_ms, 4),
                    overlap_ms=round(share, 4),
                )
            )
            logger.debug(
                "Dual phase '%s' iter=%d: time=%.4f cpu=%.4f gpu=%.4f overlap=%.4f ms",
                phase_name, iteration, eff_ms, cpu_ms, gpu_ms, share,
            )

    def add_record(self, record: PhaseRecord) -> None:
        """Directly append a PhaseRecord."""
        self._records.append(record)

    def get_records(self) -> List[PhaseRecord]:
        """Flush pending events and return all recorded phase durations."""
        self.flush()
        return list(self._records)

    def summary(self) -> Dict[str, float]:
        """Return mean time_ms for each phase name across all iterations."""
        self.flush()
        totals: Dict[str, float] = defaultdict(float)
        counts: Dict[str, int] = defaultdict(int)
        for r in self._records:
            totals[r.phase] += r.time_ms
            counts[r.phase] += 1
        return {phase: round(totals[phase] / counts[phase], 4) for phase in totals}

    def iteration_summaries(self) -> List[Dict[str, float]]:
        """Return per-iteration CPU, GPU, wall, and overlap totals."""
        self.flush()
        by_iter: Dict[int, List[PhaseRecord]] = defaultdict(list)
        for r in self._records:
            by_iter[r.iteration].append(r)

        rows: List[Dict[str, float]] = []
        for it in sorted(by_iter):
            recs = by_iter[it]
            cpu_sum = sum(r.cpu_ms for r in recs)
            gpu_sum = sum(r.gpu_ms for r in recs)
            ovl_sum = sum(r.overlap_ms for r in recs)
            time_sum = sum(r.time_ms for r in recs)
            wall_ms = self._iter_walls.get(it, time_sum)
            rows.append({
                "iteration": float(it),
                "wall_ms": round(wall_ms, 4),
                "phase_sum_ms": round(time_sum, 4),
                "cpu_ms": round(cpu_sum, 4),
                "gpu_ms": round(gpu_sum, 4),
                "overlap_ms": round(ovl_sum, 4),
            })
        return rows

    def clear(self) -> None:
        """Reset all recorded and pending phase entries."""
        self._records.clear()
        self._pending.clear()
        self._iter_walls.clear()
        self._iter_t0 = None

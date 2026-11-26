"""Energy measurement module for VisionProf TN8 (NVML counter + power integration)."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, List, Optional

from src.model.resources import ResourceSampler
from src.model.tn8_schema import EnergyResult

logger = logging.getLogger(__name__)


def _sync_cuda(device: str) -> None:
    if device.startswith("cuda"):
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:
            pass


def _read_nvml_total_energy_mj(device_index: int = 0) -> Optional[float]:
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        energy_mj = float(pynvml.nvmlDeviceGetTotalEnergyConsumption(handle))
        pynvml.nvmlShutdown()
        return energy_mj
    except Exception:
        return None


def integrate_power_trapezoidal(timestamps: List[float], powers_w: List[float]) -> Optional[float]:
    """Integrate power (Watts) over timestamps (seconds) into Joules."""
    if len(timestamps) < 2 or len(timestamps) != len(powers_w):
        return None
    total_j = 0.0
    for idx in range(1, len(timestamps)):
        dt = timestamps[idx] - timestamps[idx - 1]
        if dt > 0:
            total_j += 0.5 * (powers_w[idx] + powers_w[idx - 1]) * dt
    return total_j


def measure_energy(
    forward_fn: Callable[[], Any],
    device: str,
    batch_size: int,
    min_duration_s: float = 10.0,
    min_iters: int = 10,
    sampler_interval_s: float = 0.1,
    device_index: int = 0,
) -> EnergyResult:
    """Measure energy consumption in a dedicated window (>= min_duration_s).

    Prefers NVML accumulated energy counter; falls back to 100ms power integration.
    Returns method='unsupported' and nulls if neither is available.
    """
    _sync_cuda(device)
    e_start_mj = _read_nvml_total_energy_mj(device_index) if device.startswith("cuda") else None

    sampler = ResourceSampler(interval_s=sampler_interval_s, device_index=device_index)
    sampler.start()
    t_start = time.perf_counter()
    iters = 0

    try:
        while True:
            forward_fn()
            iters += 1
            if iters >= min_iters and (time.perf_counter() - t_start) >= min_duration_s:
                break
        _sync_cuda(device)
    finally:
        t_end = time.perf_counter()
        records = sampler.stop()

    duration_s = max(t_end - t_start, 1e-9)
    total_samples = iters * batch_size
    throughput_fps = total_samples / duration_s

    e_end_mj = _read_nvml_total_energy_mj(device_index) if e_start_mj is not None else None
    power_points = [(r.timestamp, r.power_w) for r in records if r.power_w is not None]

    if e_start_mj is not None and e_end_mj is not None and e_end_mj >= e_start_mj:
        energy_j = (e_end_mj - e_start_mj) / 1000.0
        avg_power_w = energy_j / duration_s
        fps_per_watt = (throughput_fps / avg_power_w) if avg_power_w > 0 else None
        return EnergyResult(
            method="nvml_total_energy",
            duration_s=duration_s,
            total_samples=total_samples,
            iters_executed=iters,
            energy_j=energy_j,
            avg_power_w=avg_power_w,
            energy_j_per_sample=energy_j / max(total_samples, 1),
            fps_per_watt=fps_per_watt,
            power_samples_count=len(power_points),
        )

    if len(power_points) >= 2:
        ts = [p[0] for p in power_points]
        pw = [p[1] for p in power_points]
        energy_j = integrate_power_trapezoidal(ts, pw)
        if energy_j is not None:
            avg_power_w = sum(pw) / len(pw)
            fps_per_watt = (throughput_fps / avg_power_w) if avg_power_w > 0 else None
            return EnergyResult(
                method="power_integration",
                duration_s=duration_s,
                total_samples=total_samples,
                iters_executed=iters,
                energy_j=energy_j,
                avg_power_w=avg_power_w,
                energy_j_per_sample=energy_j / max(total_samples, 1),
                fps_per_watt=fps_per_watt,
                power_samples_count=len(power_points),
            )

    return EnergyResult(
        method="unsupported",
        duration_s=duration_s,
        total_samples=total_samples,
        iters_executed=iters,
        power_samples_count=len(power_points),
        reason="nvml_energy_and_power_unavailable",
    )

"""Unit tests for nullable telemetry and TN8 energy measurement."""

from __future__ import annotations

import time
from unittest.mock import patch

from src.core.types import ResourceRecord
from src.model.energy import integrate_power_trapezoidal, measure_energy
from src.model.resources import ResourceSampler


def test_resource_record_defaults_to_none() -> None:
    """Extended GPU telemetry fields default to None instead of fake 0.0."""
    rec = ResourceRecord(timestamp=1.0, cpu_pct=12.0, rss_mb=256.0)
    assert rec.gpu_util_pct is None
    assert rec.vram_mb is None
    assert rec.power_w is None
    assert rec.sm_clock_mhz is None
    assert rec.throttle_reasons is None


def test_resource_sampler_cpu_records_null_gpu_fields() -> None:
    """ResourceSampler on CPU leaves GPU telemetry as None."""
    sampler = ResourceSampler(interval_s=0.05)
    with patch("src.model.resources.HAS_NVML", False):
        sampler.start()
        time.sleep(0.12)
        records = sampler.stop()
    assert len(records) >= 1
    assert records[0].power_w is None
    summary = sampler.summarize()
    assert summary["mean_power_w"] is None
    assert summary["throttled"] is None


def test_resource_sampler_ignores_idle_and_app_clock_bits() -> None:
    """NVML bits 0x1 (GpuIdle) and 0x2 (AppClocks) must not flag throttled=True."""
    sampler = ResourceSampler()
    sampler.records = [
        ResourceRecord(timestamp=1.0, cpu_pct=10.0, rss_mb=100.0, throttle_reasons=0x2),
        ResourceRecord(timestamp=1.1, cpu_pct=10.0, rss_mb=100.0, throttle_reasons=0x1),
    ]
    assert sampler.summarize()["throttled"] is False

    sampler.records.append(
        ResourceRecord(timestamp=1.2, cpu_pct=10.0, rss_mb=100.0, throttle_reasons=0x40)
    )
    assert sampler.summarize()["throttled"] is True


def test_integrate_power_trapezoidal() -> None:
    """Trapezoidal integration computes exact Joules for constant/linear power."""
    joules = integrate_power_trapezoidal([0.0, 1.0, 2.0], [50.0, 50.0, 50.0])
    assert joules is not None and abs(joules - 100.0) < 1e-6


def test_measure_energy_unsupported_on_cpu() -> None:
    """When NVML energy & power are unavailable, measure_energy returns unsupported + null."""
    with patch("src.model.resources.HAS_NVML", False):
        res = measure_energy(
            forward_fn=lambda: time.sleep(0.01),
            device="cpu",
            batch_size=2,
            min_duration_s=0.05,
            min_iters=2,
            sampler_interval_s=0.02,
        )
    assert res.method == "unsupported"
    assert res.energy_j is None
    assert res.fps_per_watt is None
    assert res.iters_executed >= 2

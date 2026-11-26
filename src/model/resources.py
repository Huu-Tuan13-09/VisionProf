"""System and GPU resource sampler with nullable NVML telemetry."""

from __future__ import annotations

import csv
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.core.types import ResourceRecord

logger = logging.getLogger(__name__)

try:
    import psutil

    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    import pynvml  # type: ignore

    HAS_NVML = True
except ImportError:
    HAS_NVML = False


def _safe_nvml_call(fn: Any, *args: Any) -> Optional[Any]:
    """Invoke an NVML function and return None on any error/unsupported call."""
    try:
        return fn(*args)
    except Exception:
        return None


class ResourceSampler:
    """Background 100ms sampler for CPU, RSS, and nullable GPU telemetry."""

    def __init__(self, interval_s: float = 0.1, device_index: int = 0) -> None:
        self.interval_s = interval_s
        self.device_index = device_index
        self.records: List[ResourceRecord] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._nvml_handle: Any = None
        self._nvml_initialized = False
        self._process = psutil.Process(os.getpid()) if HAS_PSUTIL else None

    def _init_nvml(self) -> None:
        if not HAS_NVML:
            return
        try:
            pynvml.nvmlInit()
            self._nvml_handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            self._nvml_initialized = True
        except Exception as exc:
            logger.debug("NVML unavailable in ResourceSampler: %s", exc)
            self._nvml_handle = None
            self._nvml_initialized = False

    def _shutdown_nvml(self) -> None:
        if self._nvml_initialized and HAS_NVML:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass
            self._nvml_initialized = False
            self._nvml_handle = None

    def _sample_once(self) -> ResourceRecord:
        cpu_pct = 0.0
        rss_mb = 0.0
        if self._process is not None:
            try:
                cpu_pct = float(self._process.cpu_percent(interval=None))
                rss_mb = float(self._process.memory_info().rss) / (1024.0 * 1024.0)
            except Exception:
                pass

        gpu_util_pct: Optional[float] = None
        gpu_mem_util_pct: Optional[float] = None
        vram_mb: Optional[float] = None
        power_w: Optional[float] = None
        sm_clock_mhz: Optional[float] = None
        mem_clock_mhz: Optional[float] = None
        temp_c: Optional[float] = None
        throttle_reasons: Optional[int] = None

        if self._nvml_handle is not None and HAS_NVML:
            util = _safe_nvml_call(pynvml.nvmlDeviceGetUtilizationRates, self._nvml_handle)
            if util is not None:
                gpu_util_pct = float(util.gpu)
                gpu_mem_util_pct = float(util.memory)

            mem_info = _safe_nvml_call(pynvml.nvmlDeviceGetMemoryInfo, self._nvml_handle)
            if mem_info is not None:
                vram_mb = float(mem_info.used) / (1024.0 * 1024.0)

            power_mw = _safe_nvml_call(pynvml.nvmlDeviceGetPowerUsage, self._nvml_handle)
            if power_mw is not None:
                power_w = float(power_mw) / 1000.0

            sm_clk = _safe_nvml_call(
                pynvml.nvmlDeviceGetClockInfo, self._nvml_handle, pynvml.NVML_CLOCK_SM
            )
            if sm_clk is not None:
                sm_clock_mhz = float(sm_clk)

            mem_clk = _safe_nvml_call(
                pynvml.nvmlDeviceGetClockInfo, self._nvml_handle, pynvml.NVML_CLOCK_MEM
            )
            if mem_clk is not None:
                mem_clock_mhz = float(mem_clk)

            temp = _safe_nvml_call(
                pynvml.nvmlDeviceGetTemperature,
                self._nvml_handle,
                pynvml.NVML_TEMPERATURE_GPU,
            )
            if temp is not None:
                temp_c = float(temp)

            thr = _safe_nvml_call(
                pynvml.nvmlDeviceGetCurrentClocksThrottleReasons, self._nvml_handle
            )
            if thr is not None:
                throttle_reasons = int(thr)

        return ResourceRecord(
            timestamp=time.time(),
            cpu_pct=cpu_pct,
            rss_mb=rss_mb,
            gpu_util_pct=gpu_util_pct,
            gpu_mem_util_pct=gpu_mem_util_pct,
            vram_mb=vram_mb,
            power_w=power_w,
            sm_clock_mhz=sm_clock_mhz,
            mem_clock_mhz=mem_clock_mhz,
            temp_c=temp_c,
            throttle_reasons=throttle_reasons,
        )

    def _run(self) -> None:
        while not self._stop_event.is_set():
            self.records.append(self._sample_once())
            self._stop_event.wait(self.interval_s)

    def start(self) -> None:
        """Start background sampling thread."""
        self.records.clear()
        self._stop_event.clear()
        self._init_nvml()
        if self._process is not None:
            try:
                self._process.cpu_percent(interval=None)
            except Exception:
                pass
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> List[ResourceRecord]:
        """Stop background sampling thread and return collected records."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._shutdown_nvml()
        return self.records

    def save(self, output_path: Union[str, Path]) -> Path:
        """Save sampled records to CSV (atomic via .tmp)."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        fields = [
            "timestamp",
            "cpu_pct",
            "rss_mb",
            "gpu_util_pct",
            "gpu_mem_util_pct",
            "vram_mb",
            "power_w",
            "sm_clock_mhz",
            "mem_clock_mhz",
            "temp_c",
            "throttle_reasons",
        ]
        with open(tmp_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for rec in self.records:
                writer.writerow(rec.to_dict())
        os.replace(tmp_path, path)
        return path

    def summarize(self) -> Dict[str, Any]:
        """Compute summary statistics while preserving None for unsupported telemetry."""
        if not self.records:
            return {
                "peak_rss_mb": None,
                "peak_vram_mb": None,
                "mean_gpu_util_pct": None,
                "mean_power_w": None,
                "throttled": None,
                "throttle_reasons": [],
            }

        rss_vals = [r.rss_mb for r in self.records]
        vram_vals = [r.vram_mb for r in self.records if r.vram_mb is not None]
        gpu_vals = [r.gpu_util_pct for r in self.records if r.gpu_util_pct is not None]
        power_vals = [r.power_w for r in self.records if r.power_w is not None]
        thr_vals = sorted(
            {r.throttle_reasons for r in self.records if r.throttle_reasons is not None}
        )
        throttled: Optional[bool] = None
        if thr_vals:
            # NVML slowdown bits: SwPowerCap(0x4) | HwSlowdown(0x8) | SwThermal(0x20) | HwThermal(0x40) | HwPowerBrake(0x80)
            slowdown_mask = 0x4 | 0x8 | 0x20 | 0x40 | 0x80
            throttled = any((val & slowdown_mask) != 0 for val in thr_vals)

        return {
            "peak_rss_mb": max(rss_vals) if rss_vals else None,
            "peak_vram_mb": max(vram_vals) if vram_vals else None,
            "mean_gpu_util_pct": sum(gpu_vals) / len(gpu_vals) if gpu_vals else None,
            "mean_power_w": sum(power_vals) / len(power_vals) if power_vals else None,
            "throttled": throttled,
            "throttle_reasons": thr_vals,
        }

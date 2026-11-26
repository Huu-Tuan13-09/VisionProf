"""Environment snapshot for hw_calibrate: versions, precision flags, device properties, NVML clocks."""

import logging
import platform
import time
from typing import Any, Dict, Optional

import torch

logger = logging.getLogger(__name__)

POWER_CAP_MASK = 0x4  # SW power cap (normal on laptop GPUs under load)
THROTTLE_MASK = 0x8 | 0x20 | 0x40 | 0x80  # HW slowdown, SW/HW thermal slowdown, power brake


def nvml_state(gpu_idx: int = 0) -> Dict[str, Any]:
    """SM clock, temperature and clock-throttle reasons from NVML; None fields when unavailable."""
    state: Dict[str, Any] = {"sm_clock_mhz": None, "mem_clock_mhz": None, "temp_c": None, "util_pct": None,
                             "throttle_mask": None, "throttled": None, "power_capped": None}
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(gpu_idx)
        state["sm_clock_mhz"] = int(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM))
        state["mem_clock_mhz"] = int(pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_MEM))
        state["temp_c"] = int(pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU))
        state["util_pct"] = int(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
        mask = int(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(h))
        state["throttle_mask"] = mask
        state["throttled"] = bool(mask & THROTTLE_MASK)
        state["power_capped"] = bool(mask & POWER_CAP_MASK)
    except Exception as exc:  # NVML missing or partially supported (WSL, VMs)
        logger.debug("NVML state unavailable: %s", exc)
    return state


def wait_cool(target_c: Optional[int], max_s: float) -> float:
    """Sleep until the GPU is at most target_c (or max_s elapsed); returns seconds waited."""
    if not max_s or target_c is None:
        return 0.0
    t0 = time.perf_counter()  # wall clock only paces the wait, nothing is timed with it
    while time.perf_counter() - t0 < max_s:
        temp = nvml_state().get("temp_c")
        if temp is None or temp <= target_c:
            break
        time.sleep(1.0)
    return round(time.perf_counter() - t0, 1)


def collect_env(device: str) -> Dict[str, Any]:
    """Software versions, matmul precision flags and device properties."""
    env: Dict[str, Any] = {
        "torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(), "driver": None,
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "allow_fp16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        "cpu": platform.processor() or platform.machine(), "cpu_threads": torch.get_num_threads(),
    }
    if device.startswith("cuda"):
        p = torch.cuda.get_device_properties(0)
        mem_khz = getattr(p, "memory_clock_rate", None)
        bus = getattr(p, "memory_bus_width", None)
        env.update({
            "compute_capability": f"{p.major}.{p.minor}", "sm_count": p.multi_processor_count,
            "total_memory_bytes": p.total_memory, "l2_cache_bytes": getattr(p, "L2_cache_size", None),
            "sm_clock_mhz": getattr(p, "clock_rate", 0) / 1e3 or None,
            "mem_clock_mhz": mem_khz / 1e3 if mem_khz else None, "mem_bus_width_bits": bus,
            "bw_theory_gbs": 2.0 * mem_khz * 1e3 * bus / 8 / 1e9 if mem_khz and bus else None,
        })
        try:
            import pynvml
            pynvml.nvmlInit()
            env["driver"] = pynvml.nvmlSystemGetDriverVersion()
        except Exception:
            pass
    return env


def default_hw_id(device: str) -> str:
    """rtx4060_laptop / colab_t4 / cpu_laptop, else a slug of the GPU name."""
    if not device.startswith("cuda"):
        return "cpu_laptop"
    name = torch.cuda.get_device_name(0)
    if "T4" in name:
        return "colab_t4"
    if "4060" in name:
        return "rtx4060_laptop" if "Laptop" in name else "rtx4060"
    return "".join(c if c.isalnum() else "_" for c in name.lower()).strip("_")

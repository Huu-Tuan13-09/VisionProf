"""Hardware specification definitions and detection for Roofline calculations."""

import logging
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

logger = logging.getLogger(__name__)


@dataclass
class HardwareSpec:
    """Theoretical peak computing capacity and bandwidth limits for a hardware target."""

    hw_id: str
    name: str
    peak_gflops_fp32: float
    peak_gflops_fp16: float
    bandwidth_gbs: float
    source: str = "datasheet"
    peak_gflops_tf32: Optional[float] = None  # TF32 Tensor Core (Ampere and newer), None when not measured
    l2_bandwidth_gbs: Optional[float] = None
    l2_bytes: Optional[int] = None  # L2 size the device reports (CPU: last-level cache from the copy knee)
    compute_capability: Optional[str] = None
    event_floor_us: Optional[float] = None  # shortest time a CUDA Event pair measures meaningfully
    fp32_theory_gflops: Optional[float] = None  # SMs x FP32 lanes x 2 x SM clock seen under load
    dram_theory_gbs: Optional[float] = None  # bus width x memory clock seen under load (copy_ stays below it)

    def peak_gflops(self, precision: str = "fp32") -> float:
        """Peak GFLOP/s of a compute roof: "fp32", "tf32" or "fp16" (NaN for TF32 when not measured)."""
        p = precision.lower()
        if p == "fp16":
            return self.peak_gflops_fp16
        if p == "tf32":
            return float(self.peak_gflops_tf32) if self.peak_gflops_tf32 else math.nan
        return self.peak_gflops_fp32

    def supports_tf32(self) -> bool:
        """TF32 Tensor Cores exist from compute capability 8.0 (Ampere) on."""
        try:
            return float(self.compute_capability or 0) >= 8.0
        except ValueError:
            return False

    def ridge_point(self, precision: str = "fp32") -> float:
        """Arithmetic intensity (FLOP/byte) threshold where workload transitions to compute-bound."""
        return self.peak_gflops(precision) / self.bandwidth_gbs if self.bandwidth_gbs > 0 else 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Convert specification into a JSON-serializable dictionary."""
        return asdict(self)


KNOWN_GPUS: Dict[str, HardwareSpec] = {
    "T4": HardwareSpec(
        hw_id="colab_t4",
        name="NVIDIA Tesla T4",
        peak_gflops_fp32=8_100.0,
        peak_gflops_fp16=65_000.0,
        bandwidth_gbs=320.0,
        source="datasheet",
        l2_bytes=4 * 2**20,
        compute_capability="7.5",
    ),
}


def calibration_path(hw_id: str) -> Path:
    """results/<hw_id>/hw_calibration.json, or under $VISIONPROF_RESULTS (Colab: a Drive folder)."""
    return Path(os.environ.get("VISIONPROF_RESULTS", "results")) / hw_id / "hw_calibration.json"


def load_measured_spec(hw_id: str) -> Optional[HardwareSpec]:
    """HardwareSpec from this machine's hw_calibration.json (T1.2), or None when it was never measured."""
    path = calibration_path(hw_id)
    if not path.exists():
        return None
    from src.layer.hw_calibration_io import spec_from_calibration  # late import: that module imports this one
    try:
        return spec_from_calibration(path)
    except (ValueError, KeyError, OSError) as e:
        logger.warning("Cannot read %s (%s); falling back to datasheet numbers", path, e)
        return None


def _unknown_gpu(gpu_name: str) -> HardwareSpec:
    """GPU with neither calibration nor datasheet entry: ceilings unknown (NaN), never another GPU's."""
    from src.layer.hw_env import default_hw_id
    props = torch.cuda.get_device_properties(0)
    logger.warning("No ceilings for %s: run `python -m src.layer.hw_calibrate --device cuda`; "
                   "Roofline efficiency stays empty until then", gpu_name)
    return HardwareSpec(hw_id=default_hw_id("cuda"), name=gpu_name, peak_gflops_fp32=math.nan,
                        peak_gflops_fp16=math.nan, bandwidth_gbs=math.nan, source="unknown",
                        compute_capability=f"{props.major}.{props.minor}")


def estimate_cpu_spec(
    flops_per_cycle_per_core: int = 32,
    bandwidth_gbs: float = 51.2,
    max_freq_ghz: Optional[float] = None,
    n_cores: Optional[int] = None,
) -> HardwareSpec:
    """Estimate peak theoretical capacity for local host CPU."""
    cores = n_cores or (psutil.cpu_count(logical=False) if HAS_PSUTIL else 4) or 4
    freq = max_freq_ghz
    if freq is None and HAS_PSUTIL:
        try:
            f = psutil.cpu_freq()
        except Exception:
            f = None
        freq = (f.max or f.current) / 1000.0 if f else 2.5
    freq = freq or 2.5
    peak = cores * freq * flops_per_cycle_per_core
    return HardwareSpec(
        hw_id="cpu_laptop",
        name=f"CPU {cores} cores @ {freq:.2f} GHz",
        peak_gflops_fp32=peak,
        peak_gflops_fp16=peak,
        bandwidth_gbs=bandwidth_gbs,
        source="estimate",
    )


def detect_hardware(device: str = "cpu", **cpu_overrides: Any) -> HardwareSpec:
    """
    Ceilings for a device: measured hw_calibration.json first (T1.2), then datasheet, else NaN.

    A GPU missing from both gets NaN ceilings and a warning, not the T4 numbers it used to borrow.
    """
    dev_lower = device.strip().lower()

    if "t4" in dev_lower:
        return load_measured_spec("colab_t4") or KNOWN_GPUS["T4"]

    if dev_lower == "colab_cpu":
        return load_measured_spec("colab_cpu") or HardwareSpec(
            hw_id="colab_cpu",
            name="Intel Xeon CPU @ 2.20GHz (Colab)",
            peak_gflops_fp32=140.0,
            peak_gflops_fp16=140.0,
            bandwidth_gbs=35.0,
            source="datasheet",
        )

    if dev_lower.startswith("cuda") and HAS_TORCH and torch.cuda.is_available():
        from src.layer.hw_env import default_hw_id
        measured = load_measured_spec(default_hw_id("cuda"))
        if measured is not None:
            return measured
        gpu_name = torch.cuda.get_device_name(0)
        for key, spec in KNOWN_GPUS.items():
            if key in gpu_name:
                return spec
        return _unknown_gpu(gpu_name)

    measured_cpu = None if cpu_overrides else load_measured_spec("cpu_laptop")
    return measured_cpu or estimate_cpu_spec(**cpu_overrides)


def get_hardware_specs(device: str) -> Dict[str, float]:
    """Backward-compatible helper returning dictionary of peaks."""
    spec = detect_hardware(device)
    return {
        "peak_fp32_tflops": spec.peak_gflops_fp32 / 1000.0,
        "peak_fp16_tflops": spec.peak_gflops_fp16 / 1000.0,
        "memory_bandwidth_gb_s": spec.bandwidth_gbs,
        "vram_gb": 16.0 if "t4" in spec.hw_id else 12.0,
    }


def calculate_roofline_efficiency(
    gflops: float,
    time_ms: float,
    device: str,
    precision: str = "fp32",
) -> float:
    """Calculate percentage efficiency relative to theoretical hardware compute ceiling."""
    if time_ms <= 0.0 or gflops <= 0.0:
        return 0.0
    specs = get_hardware_specs(device)
    peak_tflops = specs.get(f"peak_{precision.lower()}_tflops", specs.get("peak_fp32_tflops", 1.0))
    achieved_tflops = gflops / time_ms
    pct = (achieved_tflops / peak_tflops) * 100.0 if peak_tflops > 0 else 0.0
    return round(min(100.0, pct), 2)


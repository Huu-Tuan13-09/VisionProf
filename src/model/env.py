"""Environment provenance collection for VisionProf."""

from __future__ import annotations

import json
import logging
import os
import platform
import subprocess
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


def _run_git_cmd(args: List[str]) -> Optional[str]:
    """Run a short git command and return stripped stdout or None."""
    try:
        out = subprocess.check_output(
            ["git", *args],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        return out.strip()
    except Exception:
        return None


def _collect_cpu_details() -> Dict[str, Any]:
    """Collect CPU brand, ISA flags, and cache sizes when available."""
    details: Dict[str, Any] = {
        "cpu_brand": platform.processor() or platform.machine(),
        "cpu_isa_flags": [],
        "cpu_cache_l1_kb": None,
        "cpu_cache_l2_kb": None,
        "cpu_cache_l3_kb": None,
    }
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.exists():
        try:
            text = cpuinfo_path.read_text(encoding="utf-8", errors="ignore")
            for line in text.splitlines():
                if line.startswith("model name") and ":" in line:
                    details["cpu_brand"] = line.split(":", 1)[1].strip()
                elif line.startswith("flags") and ":" in line:
                    flags = set(line.split(":", 1)[1].strip().split())
                    wanted = [f for f in ("avx2", "avx512f", "fma", "vnni") if f in flags]
                    details["cpu_isa_flags"] = wanted
                    break
        except Exception:
            pass
    elif platform.machine().lower() in ("arm64", "aarch64"):
        details["cpu_isa_flags"] = ["neon"]

    try:
        out = subprocess.check_output(
            ["lscpu"], stderr=subprocess.DEVNULL, text=True, timeout=2
        )
        for line in out.splitlines():
            low = line.lower()
            if "l1d cache:" in low:
                details["cpu_cache_l1_kb"] = line.split(":", 1)[1].strip()
            elif "l2 cache:" in low:
                details["cpu_cache_l2_kb"] = line.split(":", 1)[1].strip()
            elif "l3 cache:" in low:
                details["cpu_cache_l3_kb"] = line.split(":", 1)[1].strip()
    except Exception:
        pass
    return details


def _collect_nvml_details() -> Dict[str, Any]:
    """Collect GPU driver version and UUID via NVML if available."""
    info: Dict[str, Any] = {"driver_version": None, "gpu_uuid": None}
    try:
        import pynvml  # type: ignore

        pynvml.nvmlInit()
        drv = pynvml.nvmlSystemGetDriverVersion()
        info["driver_version"] = drv.decode("utf-8") if isinstance(drv, bytes) else str(drv)
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        uid = pynvml.nvmlDeviceGetUUID(handle)
        info["gpu_uuid"] = uid.decode("utf-8") if isinstance(uid, bytes) else str(uid)
        pynvml.nvmlShutdown()
    except Exception:
        pass
    return info


def collect_env_metadata(
    device: Optional[str] = None,
    session_id: Optional[str] = None,
    target_device: Optional[str] = None,
) -> Dict[str, Any]:
    """Collect hardware, software, BLAS/TF32, and git provenance metadata."""
    resolved_target = target_device or device
    cpu_details = _collect_cpu_details()
    meta: Dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu": cpu_details.get("cpu_brand"),
        "cpu_count": os.cpu_count() or 1,
        "target_device": resolved_target,
        "session_id": session_id or uuid.uuid4().hex[:12],
        "torch_version": None,
        "cuda_available": False,
        "cuda_version": None,
        "cudnn_version": None,
        "gpu_name": None,
        "compute_capability": None,
        "mkldnn_enabled": None,
        "tf32_matmul": None,
        "tf32_cudnn": None,
        "git_commit": _run_git_cmd(["rev-parse", "--short", "HEAD"]),
        "git_dirty": bool(_run_git_cmd(["status", "--porcelain"])),
    }
    meta.update(cpu_details)
    meta.update(_collect_nvml_details())

    try:
        import torch

        meta["torch_version"] = torch.__version__
        meta["cuda_available"] = torch.cuda.is_available()
        meta["cuda_version"] = torch.version.cuda
        meta["cudnn_version"] = (
            torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
        )
        meta["mkldnn_enabled"] = bool(torch.backends.mkldnn.is_available())
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            meta["tf32_matmul"] = bool(torch.backends.cuda.matmul.allow_tf32)
        if hasattr(torch.backends, "cudnn"):
            meta["tf32_cudnn"] = bool(torch.backends.cudnn.allow_tf32)

        if torch.cuda.is_available():
            meta["gpu_name"] = torch.cuda.get_device_name(0)
            cc = torch.cuda.get_device_capability(0)
            meta["compute_capability"] = f"{cc[0]}.{cc[1]}"
    except Exception as exc:
        logger.debug("PyTorch metadata collection partial failure: %s", exc)

    return meta


def save_env_metadata(
    output_dir: Union[str, Path],
    device: Optional[str] = None,
    session_id: Optional[str] = None,
    target_device: Optional[str] = None,
) -> Path:
    """Save environment metadata JSON to output_dir/env.json (or exact .json path)."""
    target = Path(output_dir)
    out_path = target if target.suffix == ".json" else target / "env.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = collect_env_metadata(
        device=device, session_id=session_id, target_device=target_device
    )
    out_path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out_path

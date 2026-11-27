"""Runtime device resolution and precision validation for TN8."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


class UnsupportedConfigError(RuntimeError):
    """Raised when a device/precision/variant combination is invalid or unsupported."""


_CUDA_TARGETS = {"colab_t4", "rtx4060_laptop", "cuda", "gpu"}
_CPU_TARGETS = {"colab_cpu", "cpu_laptop", "cpu"}


def resolve_runtime_device(
    device: str,
    precision: str = "fp32",
    allow_cpu_fallback: bool = False,
) -> str:
    """Resolve logical VisionProf device name to PyTorch runtime device ('cuda' or 'cpu').

    Raises UnsupportedConfigError instead of silently downgrading FP16 to FP32 on CPU
    or falling back from GPU target to CPU unless explicitly allowed.
    """
    dev_norm = device.strip().lower()
    prec_norm = precision.strip().lower()

    if dev_norm in _CPU_TARGETS:
        if prec_norm == "fp16":
            raise UnsupportedConfigError(
                f"FP16 (model_half) is not supported on CPU target '{device}'."
            )
        return "cpu"

    if dev_norm in _CUDA_TARGETS:
        try:
            import torch

            cuda_ok = torch.cuda.is_available()
        except Exception:
            cuda_ok = False

        if not cuda_ok:
            if allow_cpu_fallback:
                if prec_norm == "fp16":
                    raise UnsupportedConfigError(
                        "FP16 cannot fall back to CPU because model_half requires CUDA."
                    )
                logger.warning(
                    "CUDA unavailable for '%s'; falling back to CPU (allow_cpu_fallback=True).",
                    device,
                )
                return "cpu"
            raise UnsupportedConfigError(
                f"CUDA runtime unavailable for target device '{device}'."
            )
        return "cuda"

    raise UnsupportedConfigError(f"Unknown device target '{device}'.")

"""Roofline modeling and computational efficiency evaluation per layer.

Each layer call is placed under the compute roof its kernels actually run on (T1.5):
- ``fp16``: FP16 Tensor Core, for every layer of an FP16 run;
- ``tf32``: FP32 inputs on TF32 Tensor Cores (Ampere and newer) for convolutions when
  ``torch.backends.cudnn.allow_tf32`` (PyTorch default True) and for Linear / attention when
  ``torch.backends.cuda.matmul.allow_tf32`` (default False);
- ``fp32``: everything else.
FLOPs are nominal (the textbook formula, e.g. direct convolution), see ``flops_basis``.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.layer.hw_specs import HardwareSpec

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

CONV_PREFIXES = ("Conv", "LazyConv")
MATMUL_TYPES = ("Linear", "LazyLinear", "Bilinear", "MultiheadAttention")
ATTENTION_HINT = "Attention"  # BertSelfAttention, SdpaSelfAttention, ...


def current_tf32_flags() -> Dict[str, bool]:
    """TF32 switches of this process: {"conv": cudnn.allow_tf32, "matmul": cuda.matmul.allow_tf32}."""
    if not HAS_TORCH:
        return {"conv": False, "matmul": False}
    return {"conv": bool(torch.backends.cudnn.allow_tf32), "matmul": bool(torch.backends.cuda.matmul.allow_tf32)}


def layer_roof(layer_type: str, precision: str, spec: HardwareSpec, tf32: Dict[str, bool]) -> str:
    """Name of the compute roof ("fp32", "tf32", "fp16") a layer of this type runs under."""
    if precision.lower() == "fp16":
        return "fp16"
    if not spec.supports_tf32():
        return "fp32"
    t = str(layer_type)
    if t.startswith(CONV_PREFIXES):
        return "tf32" if tf32.get("conv") else "fp32"
    if t in MATMUL_TYPES or ATTENTION_HINT in t:
        return "tf32" if tf32.get("matmul") else "fp32"
    return "fp32"


def add_efficiency(
    layer_times: pd.DataFrame,
    analysis: pd.DataFrame,
    spec: HardwareSpec,
    precision: str = "fp32",
    time_col: str = "forward_time_ms",
    tf32: Optional[Dict[str, bool]] = None,
) -> pd.DataFrame:
    """
    Merge measured layer times with FLOPs / bytes and place every call under its roof.

    ``tf32`` = {"conv": bool, "matmul": bool} as set during the measured run; default: this process's flags.
    Unknown ceilings (NaN in ``spec``) leave ``efficiency_pct`` empty instead of guessing.
    """
    if layer_times.empty:
        return pd.DataFrame()
    tf32 = current_tf32_flags() if tf32 is None else tf32

    per_call = (
        layer_times.groupby(["layer_name", "layer_type", "call_index"], as_index=False)[time_col]
        .median()
        .rename(columns={time_col: "time_ms"})
    )

    if analysis.empty:
        df = per_call.copy()
        df["flops"] = 0.0
        df["flops_source"] = "none"
        df["bytes_total"] = 0.0
        df["arithmetic_intensity"] = 0.0
    else:
        keys = ["layer_name", "call_index"] if "call_index" in analysis.columns else ["layer_name"]
        extra = [c for c in ("bytes_in",) if c in analysis.columns]
        cols = keys + ["flops", "flops_source", "bytes_total", "arithmetic_intensity"] + extra
        df = per_call.merge(analysis[cols], on=keys, how="left")

    df["roof"] = [layer_roof(t, precision, spec, tf32) for t in df["layer_type"]]
    df["peak_gflops"] = df["roof"].map(lambda r: spec.peak_gflops(r)).astype(float)
    bw = spec.bandwidth_gbs if spec.bandwidth_gbs and spec.bandwidth_gbs > 0 else np.nan
    df["ridge_ai"] = df["peak_gflops"] / bw
    seconds = df["time_ms"] / 1000.0
    valid = seconds > 0

    df["gflops"] = df["flops"] / 1e9
    df["achieved_gflops"] = np.where(valid, df["gflops"] / seconds.where(valid, 1), np.nan)
    df["achieved_gbs"] = np.where(valid, df["bytes_total"] / 1e9 / seconds.where(valid, 1), np.nan)
    df["attainable_gflops"] = np.minimum(df["peak_gflops"], bw * df["arithmetic_intensity"])
    has_flops = df["flops"] > 0
    attainable_safe = df["attainable_gflops"].where(df["attainable_gflops"] > 0)
    df["efficiency_pct"] = np.where(
        has_flops,
        df["achieved_gflops"] / attainable_safe * 100.0,
        df["achieved_gbs"] / bw * 100.0,
    )
    df["bound"] = np.where(df["ridge_ai"].isna(), "unknown",
                           np.where(df["arithmetic_intensity"] >= df["ridge_ai"], "compute", "memory"))
    df["flops_basis"] = np.where(has_flops, "nominal", "none")
    df["over_roof"] = df["efficiency_pct"] > 100.0
    df["hw_id"] = spec.hw_id
    df["precision"] = precision
    return df

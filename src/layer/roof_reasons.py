"""Why a layer call sits above its Roofline ceiling (T1.5), from evidence instead of guesses.

Evidence: the kernels each layer call launched (T1.3, ``kernels.csv.gz``) and the measured L2 /
event floor of the device (T1.2, ``hw_calibration.json``). Reasons, first match wins:

Compute side (arithmetic intensity at or past the ridge):
- ``winograd``: Winograd / FFT kernels do fewer multiplies than the nominal Conv FLOPs we count.
- ``tensor_core_tf32``: Tensor Core kernels ran but the layer was put under the FP32 roof.
- ``flops_estimated``: FLOPs come from a fallback formula, not the FLOP counter.
- ``above_gemm_roof``: FP32 roof only; faster than the large calibration GEMM (held back by the
  laptop power cap over seconds) but within the physical peak SMs x lanes x 2 x loaded clock.
Memory side (never faster than the measured L2 bandwidth):
- ``l2_resident``: the call's whole working set fits in L2, so it is served above DRAM speed.
- ``l2_input_resident``: the input fits in L2; the layer before just wrote it there.
- ``above_copy_roof``: faster than the ``copy_`` DRAM roof but within the theoretical DRAM bandwidth
  at the memory clock seen under load (a read-heavy kernel streams better than copy's read + write).
- ``l2_input_partial``: the input is larger than L2 but its last L2-sized part, just written by the
  layer before, is still there; only the rest comes from DRAM. Measured on RTX 4060 (ResNet-50 bs32
  BN, 49 MB input): 199 GB/s right after the conv, 168 GB/s (= the copy roof) once L2 is flushed
  (``experiments/tv1_l2_partial_check.py``).
Both:
- ``below_event_floor``: the call is shorter than the shortest time a CUDA Event pair measures
  meaningfully on this machine; its percentage is not trustworthy.
- ``unexplained``: none of the above; reported, never hidden.
``roof_not_measured`` marks calls whose ceiling is unknown (efficiency left empty).
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.layer.hw_specs import HardwareSpec

L2_TOLERANCE = 1.10  # achieved GB/s may exceed measured L2 GB/s by timing noise up to 10%
KEYS = ["layer_name", "call_index"]
EVIDENCE_GROUPS = ("tensor_core", "winograd", "layout")


def kernel_mix(kernels: pd.DataFrame) -> pd.DataFrame:
    """Per (layer, call): % of kernel time in tensor_core / winograd / layout, and kernels per step."""
    k = kernels.dropna(subset=["layer_name"])
    k = k[k["layer_name"].astype(str) != ""]
    if k.empty:
        return pd.DataFrame(columns=KEYS + [f"{g}_pct" for g in EVIDENCE_GROUPS] + ["kernels_per_call"])
    by_group = k.pivot_table(index=KEYS, columns="group", values="dur_us", aggfunc="sum", fill_value=0.0)
    total = by_group.sum(axis=1)
    out = pd.DataFrame(index=by_group.index)
    for g in EVIDENCE_GROUPS:
        out[f"{g}_pct"] = (by_group[g] / total * 100.0) if g in by_group.columns else 0.0
    steps = max(int(k["step"].nunique()), 1) if "step" in k.columns else 1
    out["kernels_per_call"] = k.groupby(KEYS).size() / steps
    return out.reset_index()


def _mb(n: float) -> str:
    return f"{n / 2**20:.1f} MB"


def _reason(row: Any, spec: HardwareSpec, floor_ms: Optional[float]) -> Tuple[str, str]:
    eff = row["efficiency_pct"]
    if pd.isna(eff):
        return ("roof_not_measured", f"no measured {row['roof']} / DRAM ceiling for {spec.hw_id}") \
            if row["flops"] > 0 or row["bytes_total"] > 0 else ("", "")
    if eff <= 100.0:
        return "", ""
    pct = lambda g: float(row.get(f"{g}_pct", 0.0) or 0.0)  # noqa: E731
    if row["bound"] == "compute":
        if pct("winograd") > 0:
            return "winograd", f"{pct('winograd'):.0f}% of kernel time in Winograd/FFT: fewer real FLOPs than nominal"
        if row["roof"] == "fp32" and pct("tensor_core") > 0:
            return "tensor_core_tf32", f"{pct('tensor_core'):.0f}% of kernel time on Tensor Cores, judged on the FP32 roof"
        if row.get("flops_source") not in ("counter", None):
            return "flops_estimated", f"FLOPs from {row.get('flops_source')}, not the counter"
        theory = spec.fp32_theory_gflops
        if row["roof"] == "fp32" and theory and row["achieved_gflops"] <= theory:
            return "above_gemm_roof", (f"{row['achieved_gflops']:.0f} GFLOP/s vs GEMM {row['peak_gflops']:.0f}, "
                                       f"within physical FP32 peak {theory:.0f}")
    else:
        gbs, l2 = row["achieved_gbs"], spec.l2_bytes or 0
        under_l2 = not spec.l2_bandwidth_gbs or gbs <= spec.l2_bandwidth_gbs * L2_TOLERANCE
        speed = f"{gbs:.0f} GB/s vs DRAM {spec.bandwidth_gbs:.0f}"
        b_in = row.get("bytes_in")
        if under_l2 and 0 < row["bytes_total"] <= l2:
            return "l2_resident", f"{_mb(row['bytes_total'])} fits L2 {_mb(l2)}: {speed}"
        if under_l2 and b_in is not None and pd.notna(b_in) and 0 < b_in <= l2:
            return "l2_input_resident", f"input {_mb(b_in)} fits L2 {_mb(l2)} (written by the layer before): {speed}"
        if spec.dram_theory_gbs and gbs <= spec.dram_theory_gbs:
            return "above_copy_roof", f"{speed} (copy_), within theoretical {spec.dram_theory_gbs:.0f} at the loaded memory clock"
        if under_l2 and b_in is not None and pd.notna(b_in) and b_in > l2 > 0 and spec.bandwidth_gbs:
            cap = spec.bandwidth_gbs * row["bytes_total"] / (row["bytes_total"] - l2)  # L2 part taken as free
            if gbs <= cap:
                return "l2_input_partial", (f"input {_mb(b_in)} > L2 {_mb(l2)}, its last {_mb(l2)} still in L2; "
                                            f"DRAM for the rest allows {cap:.0f}: {speed}")
    if floor_ms and row["time_ms"] < floor_ms:
        return "below_event_floor", f"{row['time_ms'] * 1e3:.0f} us < event floor {floor_ms * 1e3:.0f} us"
    return "unexplained", f"{eff:.0f}% of the {row['roof']} roof with no kernel or cache evidence"


def explain_over_roof(eff: pd.DataFrame, spec: HardwareSpec, kernels: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Add kernel evidence columns and ``over_roof_reason`` / ``reason_detail`` to add_efficiency output."""
    if eff.empty:
        return eff
    df = eff.copy()
    if kernels is not None and not kernels.empty:
        df = df.merge(kernel_mix(kernels), on=KEYS, how="left")
    for g in EVIDENCE_GROUPS:
        if f"{g}_pct" not in df.columns:
            df[f"{g}_pct"] = np.nan
    floor_ms = spec.event_floor_us / 1e3 if spec.event_floor_us else None
    reasons = [_reason(r, spec, floor_ms) for _, r in df.iterrows()]
    df["over_roof_reason"] = [r for r, _ in reasons]
    df["reason_detail"] = [d for _, d in reasons]
    return df


def roofline_summary(df: pd.DataFrame, spec: HardwareSpec) -> Dict[str, Any]:
    """Ceilings used and counts per reason, for layer_meta.json["roofline"]."""
    over = df[~df["over_roof_reason"].isin(["", "roof_not_measured"])]
    roofs: Dict[str, Optional[float]] = {r: spec.peak_gflops(r) for r in ("fp32", "tf32", "fp16")}
    clean = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)  # noqa: E731
    unexplained: List[str] = over.loc[over["over_roof_reason"] == "unexplained", "layer_name"].tolist()
    return {
        "spec_source": spec.source,
        "roofs_gflops": {k: clean(v) for k, v in roofs.items()},
        "dram_gbs": clean(spec.bandwidth_gbs), "dram_theory_gbs": clean(spec.dram_theory_gbs),
        "fp32_theory_gflops": clean(spec.fp32_theory_gflops), "l2_gbs": clean(spec.l2_bandwidth_gbs), "l2_bytes": spec.l2_bytes,
        "event_floor_us": clean(spec.event_floor_us),
        "roof_used": df["roof"].value_counts().to_dict(),
        "flops_basis": "nominal",
        "n_calls": int(len(df)),
        "n_over_roof": int(len(over)),
        "over_roof_reasons": over["over_roof_reason"].value_counts().to_dict(),
        "n_roof_not_measured": int((df["over_roof_reason"] == "roof_not_measured").sum()),
        "unexplained_layers": unexplained,
    }

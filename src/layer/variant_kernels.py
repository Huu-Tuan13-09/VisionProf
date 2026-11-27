"""Kernel mix before -> after an optimisation (T1.6): channels_last, torch.compile, CUDA Graphs.

Layer hooks do not run inside a CUDA Graph replay, and torch.compile fuses several layers into one
kernel, so optimised variants are grouped **by kernel only**, per forward step, with no parent
layer. The eager row of the same (model, batch, precision) is the "before".

Columns of the before -> after table (one row per variant):
- ``kernels_per_step``: kernels launched per forward (fewer launches = less CPU dispatch work);
- ``kernel_ms_per_step``: summed kernel time per forward (GPU work, not latency: idle gaps excluded);
- ``<group>_pct``: share of kernel time per group of kernel_groups.GROUPS;
- ``d_*``: change against eager (counts and ms as ratios, percentages in points).
"""

from typing import Any, Dict, List

import pandas as pd

from src.layer.kernel_groups import GROUPS, group_share

CONFIG_KEYS = ["model", "batch_size", "precision"]
BASE_VARIANT = "eager"


def variant_summary(kernels: pd.DataFrame) -> Dict[str, Any]:
    """Per-step kernel count, kernel time and group shares of one variant's kernels table."""
    if kernels.empty:
        return {"n_steps": 0, "kernels_per_step": 0.0, "kernel_ms_per_step": 0.0,
                **{f"{g}_pct": 0.0 for g in GROUPS}}
    n_steps = int(kernels["step"].nunique())
    share = group_share(kernels["group"], kernels["dur_us"])
    per_step = kernels.groupby("step")["dur_us"].agg(["size", "sum"])
    return {
        "n_steps": n_steps,
        "kernels_per_step": float(per_step["size"].median()),
        "kernel_ms_per_step": float(per_step["sum"].median() / 1000.0),
        **{f"{g}_pct": round(share[g], 3) for g in GROUPS},
    }


def top_kernels(kernels: pd.DataFrame, n: int = 10) -> List[Dict[str, Any]]:
    """The n kernels with most time per step, to read what a variant actually launched."""
    if kernels.empty:
        return []
    n_steps = max(int(kernels["step"].nunique()), 1)
    agg = kernels.groupby(["kernel_name", "group"], as_index=False).agg(
        total_us=("dur_us", "sum"), calls=("dur_us", "size"))
    agg = agg.sort_values("total_us", ascending=False).head(n)
    return [{"kernel_name": r.kernel_name[:160], "group": r.group, "ms_per_step": r.total_us / 1000.0 / n_steps,
             "calls_per_step": r.calls / n_steps} for r in agg.itertuples()]


def before_after(rows: pd.DataFrame) -> pd.DataFrame:
    """Add ``d_*`` columns comparing each variant with the eager row of the same config.

    Ratios for kernel count and time (0.25 = a quarter of eager), points for group shares.
    Configs without an eager row keep NaN in the ``d_*`` columns.
    """
    df = rows.copy()
    pct_cols = [f"{g}_pct" for g in GROUPS]
    base = df[df["variant"] == BASE_VARIANT].set_index(CONFIG_KEYS)
    keys = pd.MultiIndex.from_frame(df[CONFIG_KEYS])
    for col in ("kernels_per_step", "kernel_ms_per_step"):
        ref = base[col].reindex(keys).to_numpy()
        df[f"d_{col}_ratio"] = df[col].to_numpy() / ref
    for col in pct_cols:
        df[f"d_{col}_pts"] = df[col].to_numpy() - base[col].reindex(keys).to_numpy()
    return df

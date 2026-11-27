"""Artifact readers bridging TV1 (kernels/roofline) and TV2 (TN8 summary) into RH rules."""

import csv
import gzip
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def read_json_safe(path: Path) -> Dict[str, Any]:
    """Read a JSON dict safely, returning empty dict when missing or invalid."""
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def infer_precision_and_variant(
    run_dir: Path, summary_data: Dict[str, Any], config_data: Dict[str, Any], vk_data: Dict[str, Any]
) -> Tuple[str, str]:
    """Infer precision and optimization variant from metadata or directory name."""
    precision = str(
        config_data.get("precision")
        or summary_data.get("precision")
        or vk_data.get("precision")
        or ("fp16" if "fp16" in run_dir.name.lower() else "fp32")
    )
    variant = str(
        summary_data.get("variant")
        or config_data.get("variant")
        or vk_data.get("variant")
        or "eager"
    )
    return precision, variant


def load_kernel_group_pcts(run_dir: Path) -> Tuple[Optional[float], Optional[float]]:
    """Extract (tensor_core_pct, layout_pct) from layer_meta, variant_kernels, or kernels.csv(.gz)."""
    for fname in ("layer_meta.json", "variant_kernels.json"):
        meta = read_json_safe(run_dir / fname)
        if meta.get("tensor_core_pct") is not None:
            return float(meta["tensor_core_pct"]), (
                float(meta["layout_pct"]) if meta.get("layout_pct") is not None else 0.0
            )

    for kname in ("kernels.csv", "kernels.csv.gz", "variant_kernels.csv.gz"):
        kpath = run_dir / kname
        if kpath.exists() and kpath.stat().st_size > 0:
            return _aggregate_kernels_csv(kpath)
    return None, None


def _aggregate_kernels_csv(kernels_path: Path) -> Tuple[Optional[float], Optional[float]]:
    """Aggregate tensor_core_pct and layout_pct from raw or gzipped kernel CSV."""
    total = 0.0
    tc = 0.0
    layout = 0.0
    opener = gzip.open if kernels_path.suffix == ".gz" else open
    try:
        with opener(kernels_path, "rt", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                dur = float(row.get("duration_ms") or row.get("dur_ms") or row.get("dur_us") or 0.0)
                grp = str(row.get("group") or "").lower()
                total += dur
                if grp == "tensor_core":
                    tc += dur
                elif grp == "layout":
                    layout += dur
    except (OSError, ValueError):
        return None, None
    if total <= 0.0:
        return None, None
    return round(100.0 * tc / total, 2), round(100.0 * layout / total, 2)


def load_over_roof_layers(run_dir: Path) -> Optional[List[Tuple[str, float, str]]]:
    """Load layers >100% nominal Roofline from TV1 roofline.csv or layers_summary.csv."""
    for fname in ("roofline.csv", "layers_summary.csv"):
        path = run_dir / fname
        if not path.exists() or path.stat().st_size == 0:
            continue
        outliers: List[Tuple[str, float, str]] = []
        with open(path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                eff = float(row.get("efficiency_pct") or 0.0)
                is_over = str(row.get("over_roof", "")).lower() == "true" or eff > 100.0
                if is_over:
                    reason = (
                        row.get("reason_detail")
                        or row.get("over_roof_reason")
                        or row.get("reason")
                        or ""
                    ).strip()
                    outliers.append((row.get("layer_name", ""), eff, reason))
        return outliers
    return None


def load_sm_clock_p50(
    run_dir: Path, summary_data: Dict[str, Any], vk_data: Dict[str, Any]
) -> Optional[float]:
    """Resolve median SM clock MHz from summary.json, variant_kernels.json, or resources.csv."""
    for val in (summary_data.get("sm_clock_mhz_p50"), vk_data.get("sm_clock_mhz")):
        if val is not None:
            return float(val)
    res_path = run_dir / "resources.csv"
    if not res_path.exists() or res_path.stat().st_size == 0:
        return None
    clocks: List[float] = []
    with open(res_path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            raw = row.get("sm_clock_mhz")
            if raw not in (None, "", "None"):
                try:
                    clocks.append(float(raw))
                except ValueError:
                    pass
    if not clocks:
        return None
    clocks.sort()
    return clocks[len(clocks) // 2]

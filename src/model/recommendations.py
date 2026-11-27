"""C2 operational recommendation builder for VisionProf TN8."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


def compute_break_even_calls(
    baseline_p50_ms: float,
    treatment_p50_ms: float,
    compile_s: Optional[float] = None,
    capture_s: Optional[float] = None,
) -> Optional[int]:
    """Compute break-even inference calls; returns None when delta_ms <= 0."""
    delta_ms = baseline_p50_ms - treatment_p50_ms
    if delta_ms <= 0:
        return None
    one_time_ms = ((compile_s or 0.0) + (capture_s or 0.0)) * 1000.0
    if one_time_ms <= 0:
        return 1
    return int(math.ceil(one_time_ms / delta_ms))


def _load_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def collect_valid_tn8_runs(results_dir: Path) -> List[Dict[str, Any]]:
    """Collect verified, non-throttled, validation-passing TN8 runs across devices."""
    rows: List[Dict[str, Any]] = []
    for summary_path in sorted(results_dir.glob("*/*/TN8/*/summary.json")):
        run_dir = summary_path.parent
        summary = _load_json(summary_path)
        manifest = _load_json(run_dir / "manifest.json")
        validation = _load_json(run_dir / "validation.json")
        if not summary or not manifest or not validation:
            continue
        if manifest.get("status") != "complete":
            continue
        if not manifest.get("config_hash") or not manifest.get("env_fingerprint"):
            continue
        if not validation.get("passed", False):
            continue
        if summary.get("throttled") is True:
            continue
        rows.append(summary)
    return rows


def build_c2_recommendations(results_dir: Path) -> List[Dict[str, Any]]:
    """Build C2 operational recommendation rows grouped by (device, model, batch_size)."""
    runs = collect_valid_tn8_runs(results_dir)
    baselines: Dict[tuple[str, str, int], Dict[str, Any]] = {}
    grouped: Dict[tuple[str, str, int], List[Dict[str, Any]]] = {}

    for r in runs:
        key = (str(r["device"]), str(r["model"]), int(r["batch_size"]))
        grouped.setdefault(key, []).append(r)
        if r.get("precision") == "fp32" and r.get("variant") == "eager":
            baselines[key] = r

    recs: List[Dict[str, Any]] = []
    for key, candidates in sorted(grouped.items()):
        device, model, batch_size = key
        base = baselines.get(key) or min(candidates, key=lambda x: float(x["p50_ms"]))
        best_latency = min(candidates, key=lambda x: float(x["p50_ms"]))
        energy_candidates = [c for c in candidates if c.get("fps_per_watt") is not None]
        best_green = (
            max(energy_candidates, key=lambda x: float(x["fps_per_watt"]))
            if energy_candidates
            else None
        )

        be_calls = compute_break_even_calls(
            float(base["p50_ms"]),
            float(best_latency["p50_ms"]),
            compile_s=best_latency.get("compile_s"),
            capture_s=best_latency.get("capture_s"),
        )
        speedup = float(base["p50_ms"]) / max(float(best_latency["p50_ms"]), 1e-9)

        recs.append(
            {
                "device": device,
                "model": model,
                "batch_size": batch_size,
                "baseline_config": f"{base['precision']}_{base['variant']}",
                "baseline_p50_ms": base["p50_ms"],
                "recommended_variant": f"{best_latency['precision']}_{best_latency['variant']}",
                "recommended_p50_ms": best_latency["p50_ms"],
                "recommended_p99_ms": best_latency["p99_ms"],
                "speedup_vs_fp32_eager": round(speedup, 3),
                "break_even_calls": be_calls if be_calls is not None else "không hòa vốn",
                "best_green_variant": (
                    f"{best_green['precision']}_{best_green['variant']}" if best_green else None
                ),
                "best_fps_per_watt": best_green.get("fps_per_watt") if best_green else None,
                "energy_j_per_sample": best_latency.get("energy_j_per_sample"),
                "validation_passed": best_latency.get("validation_passed"),
                "gpu_idle_pct": best_latency.get("gpu_idle_pct"),
            }
        )
    return recs

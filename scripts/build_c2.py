#!/usr/bin/env python3
"""Generate C2 operational recommendation table (.csv and .md) from TN8 runs."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.recommendations import build_c2_recommendations
from src.model.run_manifest import atomic_write_csv

logger = logging.getLogger("visionprof.build_c2")

C2_FIELDS = [
    "device",
    "model",
    "batch_size",
    "baseline_config",
    "baseline_p50_ms",
    "recommended_variant",
    "recommended_p50_ms",
    "recommended_p99_ms",
    "speedup_vs_fp32_eager",
    "break_even_calls",
    "best_green_variant",
    "best_fps_per_watt",
    "energy_j_per_sample",
    "validation_passed",
    "gpu_idle_pct",
]


def render_c2_markdown(rows: List[Dict[str, Any]]) -> str:
    """Render C2 recommendation rows as a GitHub-flavored Markdown table."""
    lines = [
        "# Bảng Khuyến Nghị Vận Hành C2 (VisionProf TN8)",
        "",
        "| Device | Model | BS | Baseline | Recommended | P50 (ms) | Speedup | Break-even Calls | Best Green | FPS/Watt |",
        "| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | :--- | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['device']} | {r['model']} | {r['batch_size']} | {r['baseline_config']} | "
            f"{r['recommended_variant']} | {r['recommended_p50_ms']} | {r['speedup_vs_fp32_eager']}x | "
            f"{r['break_even_calls']} | {r['best_green_variant'] or '-'} | {r['best_fps_per_watt'] or '-'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for building C2 recommendations."""
    parser = argparse.ArgumentParser(description="Build VisionProf C2 Recommendation Table")
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--out-csv", type=Path, default=PROJECT_ROOT / "results" / "c2_recommendations.csv")
    parser.add_argument("--out-md", type=Path, default=PROJECT_ROOT / "results" / "c2_recommendations.md")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    rows = build_c2_recommendations(args.results_dir)
    atomic_write_csv(args.out_csv, C2_FIELDS, rows)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(render_c2_markdown(rows), encoding="utf-8")
    logger.info("Generated %d C2 recommendations -> %s, %s", len(rows), args.out_csv, args.out_md)
    return 0


if __name__ == "__main__":
    sys.exit(main())

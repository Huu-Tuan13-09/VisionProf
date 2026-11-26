"""CLI for hw_calibrate: python -m src.layer.hw_calibrate --device cuda|cpu [--hw-id ID] [--out PATH]."""

import argparse
import logging
import os
import sys
from pathlib import Path
from typing import List, Optional

import torch

from src.layer.hw_calibrate import REPEATS, calibrate
from src.layer.hw_calibration_io import describe, save_calibration
from src.layer.hw_env import default_hw_id

logger = logging.getLogger(__name__)


def main(argv: Optional[List[str]] = None) -> int:
    """Measure and write results/<hw_id>/hw_calibration.json (skips if it exists, unless --force)."""
    ap = argparse.ArgumentParser(description="Measure GEMM / copy-bandwidth / event-floor ceilings (T1.2)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hw-id", default=None, help="default: rtx4060_laptop / colab_t4 / cpu_laptop")
    ap.add_argument("--out", default=None, help="default: $VISIONPROF_RESULTS or results/, then <hw_id>/hw_calibration.json")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--cooldown-s", type=float, default=60.0,
                    help="GPU: max wait before each repeat until it cools to idle temp + 5 C (0 = no wait)")
    ap.add_argument("--quick", action="store_true", help="tiny sizes, few iterations (smoke test only)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing result")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    hw_id = args.hw_id or default_hw_id(args.device)
    results = Path(os.environ.get("VISIONPROF_RESULTS", "results"))  # Colab: a Google Drive folder
    out = Path(args.out or results / hw_id / "hw_calibration.json")
    if out.exists() and not args.force:
        logger.info("%s exists, skipping (use --force to re-measure)", out)
        return 0
    data = calibrate(args.device, hw_id, args.repeats, args.quick, args.cooldown_s)
    save_calibration(data, out)
    logger.info("saved %s | %s", out, describe(data))
    if not data["stable"]:
        logger.warning("spread %.2f%% >= %.1f%%: re-run (plugged in, --cooldown-s 10) before using these numbers",
                       data["max_spread_pct"], data["protocol"]["tolerance_pct"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

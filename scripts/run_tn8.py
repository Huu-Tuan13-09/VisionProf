#!/usr/bin/env python3
"""CLI entrypoint for single-config TN8 execution."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model.tn8_runner import run_single_tn8
from src.model.tn8_schema import TN8Config

logger = logging.getLogger("visionprof.run_tn8")


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for single-config TN8 execution."""
    parser = argparse.ArgumentParser(description="VisionProf TN8 Single-Config Runner")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="colab_t4")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--precision", default="fp16", choices=["fp32", "fp16"])
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--variant", default="eager")
    parser.add_argument("--weights-mode", default="pretrained", choices=["pretrained", "random"])
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--with-trace", action="store_true")
    parser.add_argument("--drive-sync-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--warmup-iters", type=int, default=15)
    parser.add_argument("--measure-iters", type=int, default=50)
    parser.add_argument("--energy-min-duration-s", type=float, default=10.0)
    parser.add_argument("--checkpoint-id", default=None)
    parser.add_argument("--checkpoint-revision", default=None)
    parser.add_argument("--allow-cpu-fallback", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    cfg = TN8Config(
        model=args.model,
        device=args.device,
        batch_size=args.batch_size,
        precision=args.precision,
        variant=args.variant,
        seq_len=args.seq_len,
        weights_mode=args.weights_mode,
        warmup_iters=args.warmup_iters,
        measure_iters=args.measure_iters,
        energy_min_duration_s=args.energy_min_duration_s,
        with_trace=args.with_trace,
        checkpoint_id=args.checkpoint_id,
        checkpoint_revision=args.checkpoint_revision,
    )
    res = run_single_tn8(
        cfg,
        results_dir=args.results_dir,
        skip_existing=args.skip_existing,
        drive_sync_dir=args.drive_sync_dir,
        allow_cpu_fallback=args.allow_cpu_fallback,
    )
    logger.info("TN8 finished: %s", res)
    return 0


if __name__ == "__main__":
    sys.exit(main())

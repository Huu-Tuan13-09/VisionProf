#!/usr/bin/env python3
"""Block-wise TN8 screening matrix runner with resume and Drive sync."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_tn8 import run_single_tn8
from src.model.tn8_runner import _load_real_bundle
from src.model.tn8_schema import TN8Config

logger = logging.getLogger("visionprof.run_tn8_matrix")


def load_matrix_configs(
    matrix_path: Path,
    block: Optional[int] = None,
    device: str = "colab_t4",
    with_trace: bool = False,
) -> List[TN8Config]:
    """Parse configs/tn8_matrix.yaml into ordered TN8Config objects."""
    raw: Dict[str, Any] = yaml.safe_load(matrix_path.read_text(encoding="utf-8"))
    blocks: Dict[Any, Any] = raw.get("blocks", {})
    ckpt_id = raw.get("bert_checkpoint_id")
    ckpt_rev = raw.get("bert_checkpoint_revision")

    selected_keys = [block] if block is not None else sorted(int(k) for k in blocks.keys())
    configs: List[TN8Config] = []
    for key in selected_keys:
        blk = blocks.get(key) or blocks.get(str(key))
        if not blk:
            raise ValueError(f"Block {key} not found in {matrix_path}")
        for item in blk.get("configs", []):
            configs.append(
                TN8Config(
                    model=item["model"],
                    device=device,
                    batch_size=int(item["batch_size"]),
                    precision=item["precision"],
                    variant=item["variant"],
                    seq_len=item.get("seq_len"),
                    with_trace=with_trace,
                    checkpoint_id=ckpt_id if item["model"] == "bert_base" else None,
                    checkpoint_revision=ckpt_rev if item["model"] == "bert_base" else None,
                )
            )
    return configs


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint for block-wise TN8 matrix execution."""
    parser = argparse.ArgumentParser(description="VisionProf TN8 Matrix Runner")
    parser.add_argument("--matrix", type=Path, default=PROJECT_ROOT / "configs" / "tn8_matrix.yaml")
    parser.add_argument("--block", type=int, choices=[1, 2, 3, 4], default=None)
    parser.add_argument("--device", default="colab_t4")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--with-trace", action="store_true")
    parser.add_argument("--drive-sync-dir", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    configs = load_matrix_configs(
        args.matrix, block=args.block, device=args.device, with_trace=args.with_trace
    )
    logger.info("Loaded %d TN8 configs (block=%s)", len(configs), args.block or "all")
    if args.dry_run:
        for idx, c in enumerate(configs, start=1):
            logger.info("[%d/%d] %s bs=%d %s %s", idx, len(configs), c.model, c.batch_size, c.precision, c.variant)
        return 0

    bundle_cache: Dict[tuple[str, Optional[int]], Any] = {}
    for idx, cfg in enumerate(configs, start=1):
        logger.info("[%d/%d] Running %s bs=%d %s %s", idx, len(configs), cfg.model, cfg.batch_size, cfg.precision, cfg.variant)
        cache_key = (cfg.model.lower(), cfg.seq_len)
        if cache_key not in bundle_cache:
            try:
                bundle_cache[cache_key] = _load_real_bundle(cfg)
            except Exception as exc:
                logger.warning("Dataset preload failed for %s (%s); will retry inside runner.", cfg.model, exc)
        run_single_tn8(
            cfg,
            results_dir=args.results_dir,
            skip_existing=args.skip_existing,
            drive_sync_dir=args.drive_sync_dir,
            dataset_bundle=bundle_cache.get(cache_key),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

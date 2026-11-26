"""Case B (YOLOv8n on real coco128) data-path profiler and A/B optimizer (T3.2).

Measures the 6-stage pipeline:
  disk_read -> decode -> preprocess -> h2d_transfer -> model_forward -> nms_postprocess
across 3 variants (cpu_baseline, pinned_async, gpu_pipeline) using:
  1. Clean unhooked interleaved A-B-A-B rounds for statistical comparison (CI 95%).
  2. Dual-clock PhaseTimer breakdown (cpu_ms, gpu_ms, overlap_ms) saved to phases.csv.
  3. Detection output parity check against cpu_baseline.
"""

import argparse
import gc
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.analyzer.ab_testing import ABComparisonEngine
from src.core.paths import sanitize_name
from src.model.env import save_env_metadata
from src.phase.plugin import PhaseProfilerPlugin
from src.phase.yolo_stages import (
    compare_detections,
    ensure_coco128_images,
    load_pretrained_yolov8n,
    resolve_torch_device,
    stage_decode_image,
    stage_disk_read,
    stage_h2d_transfer,
    stage_nms_postprocess,
    stage_preprocess_cpu,
    stage_preprocess_gpu,
)

logger = logging.getLogger(__name__)
VARIANTS: Tuple[str, ...] = ("cpu_baseline", "pinned_async", "gpu_pipeline")


def _sync_if_cuda(torch_dev: str) -> None:
    if torch_dev == "cuda":
        import torch
        torch.cuda.synchronize()


def _run_one_sample(
    model: Any,
    img_path: Path,
    torch_dev: str,
    precision: str,
    variant: str,
    timer: Optional[Any] = None,
) -> List[Dict[str, Any]]:
    """Execute the 6-stage pipeline on one image, optionally recording dual-clock phases."""
    import torch

    pin = variant in ("pinned_async", "gpu_pipeline")
    non_blocking = variant in ("pinned_async", "gpu_pipeline")
    gpu_pre_nms = variant == "gpu_pipeline" and torch_dev == "cuda"

    def _step(name: str, track_gpu: bool, fn: Any, *args: Any) -> Any:
        if timer is None:
            return fn(*args)
        with timer.measure(name, track_gpu=track_gpu):
            return fn(*args)

    raw = _step("disk_read", False, stage_disk_read, img_path)
    chw = _step("decode", False, stage_decode_image, raw)

    if gpu_pre_nms:
        gpu_u8 = _step("h2d_transfer", True, stage_h2d_transfer, chw, torch_dev, pin, non_blocking)
        inp = _step("preprocess", True, stage_preprocess_gpu, gpu_u8, precision)
    else:
        cpu_inp = _step("preprocess", False, stage_preprocess_cpu, chw, precision)
        inp = _step("h2d_transfer", True, stage_h2d_transfer, cpu_inp, torch_dev, pin, non_blocking)

    with torch.inference_mode():
        out = _step("model_forward", True, model, inp)

    return _step("nms_postprocess", gpu_pre_nms, stage_nms_postprocess, out, gpu_pre_nms)


def _copy_to_drive(local_dir: Path, drive_root: Optional[Path], results_base: Path) -> None:
    """Persist completed run directory immediately to Google Drive if configured."""
    if drive_root is None:
        return
    rel = local_dir.relative_to(results_base)
    dest = drive_root / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(local_dir, dest, dirs_exist_ok=True)
    logger.info("Synced %s -> %s", local_dir, dest)


def _measure_clean_round(
    model: Any,
    images: List[Path],
    torch_dev: str,
    precision: str,
    variant: str,
    n_iters: int,
) -> Tuple[List[float], List[List[Dict[str, Any]]]]:
    """Run one clean (no profiler hook) latency round and capture detections."""
    latencies: List[float] = []
    detections: List[List[Dict[str, Any]]] = []
    for i in range(n_iters):
        img = images[i % len(images)]
        _sync_if_cuda(torch_dev)
        t0 = time.perf_counter()
        dets = _run_one_sample(model, img, torch_dev, precision, variant, timer=None)
        _sync_if_cuda(torch_dev)
        latencies.append(round((time.perf_counter() - t0) * 1000.0, 4))
        detections.append(dets)
    return latencies, detections


def _profile_stage_breakdown(
    model: Any,
    images: List[Path],
    device: str,
    torch_dev: str,
    precision: str,
    variant: str,
    n_iters: int,
    out_dir: Path,
) -> Dict[str, float]:
    """Run dual-clock PhaseProfilerPlugin breakdown and save phases.csv."""
    plugin = PhaseProfilerPlugin(sync_mode=False)
    plugin.attach(model, device=device)
    for i in range(n_iters):
        plugin.start(i)
        _run_one_sample(model, images[i % len(images)], torch_dev, precision, variant, timer=plugin.timer)
        plugin.stop()
    plugin.save(out_dir)

    summary = plugin.get_summary()
    total = sum(summary.values())
    pct = {k: round(100.0 * v / total, 2) if total > 0 else 0.0 for k, v in summary.items()}
    with open(out_dir / "stage_summary.json", "w", encoding="utf-8") as fh:
        json.dump({"mean_ms": summary, "pct": pct, "total_ms": round(total, 4)}, fh, indent=2)
    return summary


def run_datapath_experiment(
    device: str = "cpu_laptop",
    precision: str = "fp32",
    warmup: int = 15,
    measure: int = 50,
    rounds: int = 3,
    data_dir: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    drive_dir: Optional[Path] = None,
    max_images: int = 128,
    skip_existing: bool = True,
) -> Dict[str, Any]:
    """Execute complete T3.2 data-path profiling and interleaved A/B suite."""
    results_base = Path(results_dir) if results_dir else Path("results")
    dev_tok = sanitize_name(device)
    prec_tok = sanitize_name(precision)
    suite_dir = results_base / dev_tok / "yolov8n" / "TN7" / f"bs1_{prec_tok}_datapath"
    report_path = suite_dir / "datapath_report.json"
    if skip_existing and report_path.exists():
        logger.info("Skipping %s %s — datapath_report.json already exists.", device, precision)
        return json.loads(report_path.read_text(encoding="utf-8"))
    suite_dir.mkdir(parents=True, exist_ok=True)
    save_env_metadata(suite_dir / "env.json", target_device=device)

    images = ensure_coco128_images(data_dir=data_dir, max_images=max_images)
    torch_dev = resolve_torch_device(device)
    model = load_pretrained_yolov8n(device=device, precision=precision)

    # Warmup across variants before interleaved A-B-A-B timing
    for variant in VARIANTS:
        for wi in range(warmup):
            _run_one_sample(model, images[wi % len(images)], torch_dev, precision, variant)
    _sync_if_cuda(torch_dev)

    round_latencies: Dict[str, List[List[float]]] = {v: [] for v in VARIANTS}
    ref_dets: Optional[List[List[Dict[str, Any]]]] = None
    detections_by_variant: Dict[str, List[List[Dict[str, Any]]]] = {}

    # Interleaved A-B-C rounds to eliminate thermal/VM drift
    for r_idx in range(rounds):
        for variant in VARIANTS:
            lats, dets = _measure_clean_round(model, images, torch_dev, precision, variant, measure)
            round_latencies[variant].append(lats)
            if r_idx == 0:
                detections_by_variant[variant] = dets
                if variant == "cpu_baseline":
                    ref_dets = dets
            logger.info("Round %d/%d [%s] median=%.3f ms", r_idx + 1, rounds, variant, sorted(lats)[len(lats) // 2])

    # Stage breakdown + immediate Drive backup per variant
    stage_summaries: Dict[str, Dict[str, float]] = {}
    for variant in VARIANTS:
        var_dir = suite_dir / variant
        if skip_existing and (var_dir / "phases.csv").exists():
            logger.info("Skipping %s phases.csv (already exists)", variant)
            continue
        stage_summaries[variant] = _profile_stage_breakdown(
            model, images, device, torch_dev, precision, variant, measure, var_dir
        )
        _copy_to_drive(var_dir, drive_dir, results_base)

    # Interleaved A/B bootstrap comparisons and detection parity check
    ab_pinned = ABComparisonEngine.compare_interleaved(
        round_latencies["cpu_baseline"], round_latencies["pinned_async"]
    )
    ab_gpu_pipe = ABComparisonEngine.compare_interleaved(
        round_latencies["cpu_baseline"], round_latencies["gpu_pipeline"]
    )
    det_parity = {
        v: compare_detections(ref_dets or [], detections_by_variant.get(v, []))
        for v in VARIANTS if v != "cpu_baseline"
    }

    report = {
        "device": device,
        "precision": precision,
        "num_images": len(images),
        "rounds": rounds,
        "measure_per_round": measure,
        "ab_pinned_vs_baseline": ab_pinned,
        "ab_gpu_pipeline_vs_baseline": ab_gpu_pipe,
        "detection_parity": det_parity,
        "stage_summaries_ms": stage_summaries,
    }
    with open(suite_dir / "datapath_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    _copy_to_drive(suite_dir, drive_dir, results_base)

    del model
    gc.collect()
    return report


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Case B YOLOv8n data-path profiling."""
    p = argparse.ArgumentParser(description="T3.2: YOLOv8n real coco128 data-path profiling")
    p.add_argument("--device", default="colab_t4", help="Device label (colab_t4, rtx4060_laptop, cpu_laptop)")
    p.add_argument("--precision", default="fp32", choices=["fp32", "fp16"])
    p.add_argument("--warmup", type=int, default=15)
    p.add_argument("--measure", type=int, default=50)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--max-images", type=int, default=128)
    p.add_argument("--data-dir", type=Path, default=None)
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--drive-dir", type=Path, default=None, help="Optional Google Drive backup root")
    p.add_argument("--no-skip", action="store_true", help="Re-run even if phases.csv exists")
    return p.parse_args()


def main() -> int:
    """CLI entrypoint."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = parse_args()
    run_datapath_experiment(
        device=args.device,
        precision=args.precision,
        warmup=args.warmup,
        measure=args.measure,
        rounds=args.rounds,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        drive_dir=args.drive_dir,
        max_images=args.max_images,
        skip_existing=not args.no_skip,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

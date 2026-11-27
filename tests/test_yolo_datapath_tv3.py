"""Unit tests for Case B YOLOv8n 6-stage data-path profiler (T3.2)."""

import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from src.phase.datapath import run_datapath_experiment
from src.phase.yolo_stages import (
    compare_detections,
    ensure_coco128_images,
    stage_decode_image,
    stage_disk_read,
    stage_nms_postprocess,
    stage_preprocess_cpu,
)


class _DummyYolo(nn.Module):
    """Lightweight YOLO-shaped stub outputting (B, 84, 20) detections."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _ = self.conv(x)
        preds = torch.zeros((x.shape[0], 84, 20), device=x.device, dtype=torch.float32)
        # Put two clear boxes at high confidence
        preds[:, 0, 0], preds[:, 1, 0], preds[:, 2, 0], preds[:, 3, 0] = 100.0, 120.0, 50.0, 60.0
        preds[:, 4, 0] = 0.90
        preds[:, 0, 1], preds[:, 1, 1], preds[:, 2, 1], preds[:, 3, 1] = 300.0, 280.0, 80.0, 90.0
        preds[:, 5, 1] = 0.85
        return preds


def test_yolo_6stages_and_nms_decode() -> None:
    """Verify disk_read -> decode -> preprocess -> model -> nms produces valid boxes."""
    with tempfile.TemporaryDirectory() as tmp:
        img_path = Path(tmp) / "sample.jpg"
        Image.fromarray(np.full((480, 640, 3), 128, dtype=np.uint8)).save(img_path)

        raw = stage_disk_read(img_path)
        chw = stage_decode_image(raw)
        assert tuple(chw.shape) == (3, 480, 640)

        inp = stage_preprocess_cpu(chw, precision="fp32", size=640)
        assert tuple(inp.shape) == (1, 3, 640, 640)

        out = _DummyYolo()(inp)
        dets = stage_nms_postprocess(out, use_gpu_nms=False)
        assert len(dets) == 2
        assert dets[0]["class_id"] in (0, 1)


def test_compare_detections_parity() -> None:
    """Identical detections yield box_match_rate == 1.0 and 0 score diff."""
    ref = [[{"box": [75.0, 90.0, 125.0, 150.0], "score": 0.9, "class_id": 0}]]
    cand = [[{"box": [75.0, 90.0, 125.0, 150.0], "score": 0.899, "class_id": 0}]]
    parity = compare_detections(ref, cand)
    assert parity["box_match_rate"] == 1.0
    assert parity["mean_score_diff"] < 0.01


def test_run_datapath_experiment_offline_end_to_end() -> None:
    """End-to-end dry run with synthetic images writes phases.csv and datapath_report.json."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data_dir = root / "coco_imgs"
        data_dir.mkdir()
        for idx in range(3):
            arr = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
            Image.fromarray(arr).save(data_dir / f"img_{idx}.jpg")

        imgs = ensure_coco128_images(data_dir=data_dir, max_images=3)
        assert len(imgs) == 3

        results_dir = root / "results"
        with patch("src.phase.datapath.load_pretrained_yolov8n", return_value=_DummyYolo().eval()):
            report = run_datapath_experiment(
                device="cpu_laptop",
                precision="fp32",
                warmup=1,
                measure=2,
                rounds=3,
                data_dir=data_dir,
                results_dir=results_dir,
                max_images=3,
            )

        assert report["rounds"] == 3
        suite_dir = results_dir / "cpu_laptop" / "yolov8n" / "TN7" / "bs1_fp32_datapath"
        assert (suite_dir / "datapath_report.json").exists()
        for variant in ("cpu_baseline", "pinned_async", "gpu_pipeline"):
            phases_csv = suite_dir / variant / "phases.csv"
            assert phases_csv.exists()
            with open(phases_csv, "r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            phases_seen = {r["phase"] for r in rows}
            assert {
                "disk_read", "decode", "preprocess", "h2d_transfer", "model_forward", "nms_postprocess"
            }.issubset(phases_seen)

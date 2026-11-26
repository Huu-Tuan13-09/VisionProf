"""CPU smoke and resume tests for scripts/run_tn8.py."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

from src.model.tn8_runner import run_single_tn8
from src.model.tn8_schema import REQUIRED_COMPLETE_ARTIFACTS, TN8Config
from src.zoo.base import BaseTorchAdapter
from src.zoo.datasets import DatasetBundle


class _TinyAdapter(BaseTorchAdapter):
    name = "tiny_cls"
    family = "cv"

    def load(self, device: str, precision: str = "fp32", **kwargs: object) -> nn.Module:
        mod = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(4, 3))
        mod.eval()
        return mod.to(device)

    def make_input(self, batch_size: int, device: str = "cpu", precision: str = "fp32", **kwargs: object) -> torch.Tensor:
        return torch.randn(batch_size, 3, 16, 16, device=device)


def test_run_tn8_smoke_complete_and_resume_recovery() -> None:
    """run_single_tn8 creates all 9 artifacts, skips when complete, and reruns if an artifact is deleted."""
    torch.manual_seed(0)
    bundle = DatasetBundle(
        dataset_name="tiny_ds",
        task_type="classification",
        inputs=[torch.randn(3, 16, 16) for _ in range(4)],
        targets=[0, 1, 2, 0],
        sample_ids=["0", "1", "2", "3"],
        sample_list_hash="tinyhash",
        dataset_hash="tinyhash",
    )
    cfg = TN8Config(
        model="tiny_cls",
        device="cpu_laptop",
        batch_size=1,
        precision="fp32",
        variant="channels_last",
        weights_mode="random",
        warmup_iters=1,
        measure_iters=3,
        energy_min_duration_s=0.05,
    )

    with tempfile.TemporaryDirectory() as tmp:
        res_dir = Path(tmp)
        with patch("src.model.tn8_runner.get_model_adapter", return_value=_TinyAdapter()):
            out1 = run_single_tn8(cfg, results_dir=res_dir, skip_existing=True, dataset_bundle=bundle)
            assert out1["status"] == "complete"

            run_path = Path(out1["run_dir"])
            for art in REQUIRED_COMPLETE_ARTIFACTS:
                assert (run_path / art).exists(), f"Missing {art}"

            summary = json.loads((run_path / "summary.json").read_text(encoding="utf-8"))
            assert summary["schema_version"] == "tn8-v1"
            assert summary["validation_passed"] is True

            # Skip when complete
            out2 = run_single_tn8(cfg, results_dir=res_dir, skip_existing=True, dataset_bundle=bundle)
            assert out2["status"] == "skipped"

            # Delete validation.json -> must rerun
            (run_path / "validation.json").unlink()
            out3 = run_single_tn8(cfg, results_dir=res_dir, skip_existing=True, dataset_bundle=bundle)
            assert out3["status"] == "complete"
            assert (run_path / "validation.json").exists()

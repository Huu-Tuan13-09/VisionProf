"""Unit tests for confirmatory A-B-A-B runner schema and pairing."""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn as nn

from scripts.run_tn8_ab import ROUND_CSV_FIELDS, run_ab_pair, save_ab_rounds_csv
from src.zoo.base import BaseTorchAdapter
from src.zoo.datasets import DatasetBundle


class _TinyABAdapter(BaseTorchAdapter):
    name = "tiny_ab"
    family = "cv"

    def load(self, device: str, precision: str = "fp32", **kwargs: object) -> nn.Module:
        m = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1), nn.Flatten())
        m.eval()
        return m.to(device)

    def make_input(self, batch_size: int, device: str = "cpu", precision: str = "fp32", **kwargs: object) -> torch.Tensor:
        return torch.randn(batch_size, 3, 8, 8, device=device)


def test_ab_runner_alternating_rounds_and_csv_schema() -> None:
    """run_ab_pair writes alternating rounds with all 16 required CSV columns."""
    pair = {
        "comparison_id": "tiny_eager_vs_cl",
        "model": "tiny_ab",
        "batch_size": 1,
        "precision": "fp32",
        "baseline_variant": "eager",
        "treatment_variant": "channels_last",
    }
    bundle = DatasetBundle(
        dataset_name="tiny_ab_ds",
        task_type="classification",
        inputs=[torch.randn(3, 8, 8)],
        targets=[0],
        sample_ids=["0"],
        sample_list_hash="abhash",
        dataset_hash="abhash",
    )
    with patch("scripts.run_tn8_ab.get_model_adapter", return_value=_TinyABAdapter()):
        records = run_ab_pair(
            pair,
            device="cpu_laptop",
            cycles=2,
            weights_mode="random",
            warmup_iters=1,
            measure_iters=3,
            dataset_bundle=bundle,
        )
    assert len(records) == 4
    assert [r.sequence_position for r in records] == [0, 1, 0, 1]

    with tempfile.TemporaryDirectory() as tmp:
        csv_path = save_ab_rounds_csv(Path(tmp) / "ab_rounds.csv", records)
        with open(csv_path, "r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == ROUND_CSV_FIELDS
            rows = list(reader)
            assert len(rows) == 4

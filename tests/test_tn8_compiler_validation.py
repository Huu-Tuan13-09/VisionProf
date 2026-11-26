"""Unit tests for TN8 compiler wrapper and output validation."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.model.validation import validate_variant_outputs
from src.zoo.datasets import DatasetBundle


def test_validate_classification_identical_and_drifted_models() -> None:
    """Validation passes when variant matches eager FP32 and fails when outputs drift."""
    torch.manual_seed(0)
    base_model = nn.Sequential(nn.Flatten(), nn.Linear(16, 4))
    base_model.eval()

    inputs = [torch.randn(16) for _ in range(10)]
    with torch.inference_mode():
        targets = [int(torch.argmax(base_model(x.unsqueeze(0)), dim=-1).item()) for x in inputs]

    bundle = DatasetBundle(
        dataset_name="synthetic_cls",
        task_type="classification",
        inputs=inputs,
        targets=targets,
        sample_ids=[f"s{i}" for i in range(10)],
        sample_list_hash="hash123",
        dataset_hash="hash123",
    )

    ok_res = validate_variant_outputs(
        baseline_fp32=base_model,
        variant_fn=lambda x: base_model(x),
        bundle=bundle,
        batch_size=4,
        device="cpu",
        precision="fp32",
    )
    assert ok_res.passed
    assert ok_res.agreement_pct == 100.0
    assert ok_res.score_drop == 0.0

    # Broken model predicting inverted logits must fail agreement & drop
    broken = nn.Sequential(nn.Flatten(), nn.Linear(16, 4))
    with torch.no_grad():
        broken[1].weight.copy_(-base_model[1].weight)
        broken[1].bias.copy_(-base_model[1].bias)
    fail_res = validate_variant_outputs(
        baseline_fp32=base_model,
        variant_fn=lambda x: broken(x),
        bundle=bundle,
        device="cpu",
        precision="fp32",
    )
    assert not fail_res.passed
    assert fail_res.agreement_pct is not None and fail_res.agreement_pct < 99.0

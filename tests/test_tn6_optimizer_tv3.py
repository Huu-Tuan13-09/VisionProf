"""Unit tests for TN6 v2 optimizer & autocast experiment (T3.3)."""

import tempfile
from pathlib import Path

from src.phase.tn6_optimizer import build_variant_specs, create_adamw, run_tn6_v2_experiment


def test_build_variant_specs_for_cpu_and_cuda() -> None:
    """CUDA builds 6 variants (3 AdamW x 2 AMP), CPU builds 2 safe variants."""
    cuda_specs = build_variant_specs("cuda")
    assert len(cuda_specs) == 6
    assert any(opt == "fused" and amp for _, opt, amp in cuda_specs)

    cpu_specs = build_variant_specs("cpu")
    assert len(cpu_specs) == 2
    assert all(not amp for _, _, amp in cpu_specs)


def test_run_tn6_v2_experiment_cpu_mlp() -> None:
    """End-to-end TN6 v2 run on lightweight MLP writes report and phases.csv."""
    import torch.nn as nn

    opt = create_adamw(nn.Linear(4, 2).parameters(), opt_mode="default")
    assert opt.defaults["foreach"] is False

    with tempfile.TemporaryDirectory() as tmp:
        res_dir = Path(tmp) / "results"
        report = run_tn6_v2_experiment(
            model_name="mlp",
            device="cpu_laptop",
            batch_size=8,
            warmup=1,
            measure=3,
            rounds=3,
            results_dir=res_dir,
        )
        assert report["baseline"] == "adamw_default_fp32"
        assert "adamw_foreach_fp32" in report["comparisons"]
        suite = res_dir / "cpu_laptop" / "mlp" / "TN6" / "bs8_tn6_v2"
        assert (suite / "tn6_v2_report.json").exists()
        assert (suite / "adamw_default_fp32" / "phases.csv").exists()

"""Unit tests for configs/tn8_matrix.yaml and scripts/run_tn8_matrix.py."""

from __future__ import annotations

from pathlib import Path

from scripts.run_tn8_matrix import load_matrix_configs


def test_tn8_matrix_has_exact_52_configs_across_4_blocks() -> None:
    """tn8_matrix.yaml must contain 52 configs: 17 + 17 + 12 + 6."""
    matrix_path = Path(__file__).resolve().parent.parent / "configs" / "tn8_matrix.yaml"
    all_cfgs = load_matrix_configs(matrix_path)
    assert len(all_cfgs) == 52

    b1 = load_matrix_configs(matrix_path, block=1)
    b2 = load_matrix_configs(matrix_path, block=2)
    b3 = load_matrix_configs(matrix_path, block=3)
    b4 = load_matrix_configs(matrix_path, block=4)
    assert len(b1) == 17
    assert len(b2) == 17
    assert len(b3) == 12
    assert len(b4) == 6
    assert all(c.batch_size == 8 and c.variant == "eager" for c in b4)

"""Unit tests for TN8 device resolution and environment provenance."""

from __future__ import annotations

import tempfile
from pathlib import Path

from src.model.device import UnsupportedConfigError, resolve_runtime_device
from src.model.env import collect_env_metadata, save_env_metadata


def test_resolve_runtime_device_blocks_cpu_fp16() -> None:
    """CPU target with FP16 must raise UnsupportedConfigError instead of silent FP32."""
    assert resolve_runtime_device("colab_cpu", "fp32") == "cpu"
    assert resolve_runtime_device("cpu_laptop", "fp32") == "cpu"
    raised = False
    try:
        resolve_runtime_device("colab_cpu", "fp16")
    except UnsupportedConfigError:
        raised = True
    assert raised


def test_collect_and_save_env_metadata() -> None:
    """Environment metadata contains provenance fields and saves cleanly."""
    meta = collect_env_metadata(device="cpu_laptop", session_id="sess123")
    for key in (
        "os",
        "python_version",
        "torch_version",
        "cpu_brand",
        "cpu_isa_flags",
        "git_commit",
        "session_id",
        "driver_version",
    ):
        assert key in meta
    assert meta["session_id"] == "sess123"

    with tempfile.TemporaryDirectory() as tmp:
        out = save_env_metadata(Path(tmp), device="cpu_laptop", session_id="sess123")
        assert out.exists()

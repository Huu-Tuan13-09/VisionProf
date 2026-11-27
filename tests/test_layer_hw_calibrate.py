"""Tests for T1.2 hardware calibration (src/layer/hw_calibrate*.py, hw_calibration_io.py, hw_timing.py)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

torch = pytest.importorskip("torch")

from src.layer.hw_calibrate import calibrate, default_sizes  # noqa: E402
from src.layer.hw_calibrate_cli import main  # noqa: E402
from src.layer.hw_calibration_io import (  # noqa: E402
    compare_calibrations, find_l2_knee, load_calibration, save_calibration, spec_from_calibration,
    spread_pct, summarize_bandwidth,
)
from src.layer.hw_specs import HardwareSpec  # noqa: E402

HAS_CUDA = torch.cuda.is_available()
MB = 2**20


def _curve(l2_gbs: float = 1000.0, dram_gbs: float = 200.0, knee_ws: int = 32 * MB) -> list:
    """Synthetic copy sweep: flat L2 plateau, then DRAM after the knee (working set = 2 x size)."""
    pts = []
    for size in default_sizes(512 * MB):
        ws = 2 * size
        pts.append({"size_bytes": size, "working_set_bytes": ws, "copies_per_interval": 1,
                    "gbs": l2_gbs if ws < knee_ws else dram_gbs})
    return pts


def test_spread_pct() -> None:
    assert spread_pct([100.0, 102.0, 98.0]) == pytest.approx(4.0)
    assert spread_pct([5.0]) == 0.0
    assert spread_pct([]) == 0.0


def test_default_sizes_grow_by_sqrt2_and_are_page_aligned() -> None:
    sizes = default_sizes(16 * MB)
    assert sizes[0] == 256 * 1024 and sizes[-1] == 16 * MB
    assert all(s % 4096 == 0 for s in sizes)
    assert all(1.3 < b / a < 1.5 for a, b in zip(sizes, sizes[1:]))


def test_knee_found_at_first_dram_point() -> None:
    pts = _curve(knee_ws=24 * MB)
    knee = find_l2_knee(pts)
    assert knee is not None and 24 * MB <= knee < 34 * MB


def test_no_knee_on_flat_curve() -> None:
    pts = _curve(l2_gbs=300.0, dram_gbs=300.0)
    assert find_l2_knee(pts) is None


def test_summarize_bandwidth_uses_measured_knee_then_reported_l2() -> None:
    runs = [_curve(), _curve(l2_gbs=1020.0, dram_gbs=204.0), _curve(l2_gbs=990.0, dram_gbs=198.0)]
    bw = summarize_bandwidth(runs, l2_reported=32 * MB)
    assert bw["boundary_source"] == "measured_knee"
    assert bw["l2_cache_bytes_reported"] == 32 * MB
    assert bw["l2_gbs"] == pytest.approx(1000.0)
    assert bw["dram_gbs"] == pytest.approx(200.0)
    assert bw["l2_gbs_spread_pct"] < 5.0 and bw["dram_gbs_spread_pct"] < 5.0
    flat = [_curve(300.0, 300.0)] * 3
    assert summarize_bandwidth(flat, l2_reported=4 * MB)["boundary_source"] == "reported_l2"


def test_cpu_quick_calibration_schema_and_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data = calibrate("cpu", hw_id="cpu_test", repeats=2, quick=True)
        assert data["timer"] == "perf_counter" and data["device_type"] == "cpu"
        assert data["compute"]["fp32"]["gflops"] > 0 and data["compute"]["fp16"] is None
        assert len(data["compute"]["fp32"]["repeats"]) == 2
        assert all(p["gbs"] > 0 for p in data["bandwidth"]["points"])
        assert data["event_floor"]["min_meaningful_us"] > 0
        for key in ("allow_tf32", "allow_fp16_reduced_precision_reduction", "torch"):
            assert key in data["env"]
        path = save_calibration(data, tmp_path / "hw_calibration.json")
        loaded = load_calibration(path)
        assert loaded["hw_id"] == "cpu_test"
        spec = spec_from_calibration(path)
        assert isinstance(spec, HardwareSpec) and spec.source == "measured"
        assert spec.peak_gflops_fp32 == pytest.approx(data["compute"]["fp32"]["gflops"])
        assert spec.peak_gflops_fp16 == spec.peak_gflops_fp32  # no FP16 on CPU -> falls back to FP32
        assert spec.bandwidth_gbs > 0
        diff = compare_calibrations(loaded, loaded)
        assert diff["fp32_gflops_pct"] == 0.0


def test_load_rejects_unknown_schema() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        path = tmp_path / "bad.json"
        path.write_text(json.dumps({"schema_version": 99}))
        with pytest.raises(ValueError):
            load_calibration(path)


def test_cli_skips_existing_result() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        out = tmp_path / "hw_calibration.json"
        out.write_text("{}")
        assert main(["--device", "cpu", "--quick", "--out", str(out)]) == 0
        assert out.read_text() == "{}"


@pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA GPU")
def test_gpu_quick_calibration() -> None:
    data = calibrate("cuda", hw_id="gpu_test", repeats=1, quick=True, cooldown_s=0.0)
    assert data["timer"] == "cuda_event"
    assert data["compute"]["fp16"]["gflops"] > data["compute"]["fp32"]["gflops"] > 0
    assert data["env"]["allow_tf32"] is False
    assert torch.backends.cuda.matmul.allow_tf32 is False  # global flag restored to PyTorch default
    floor = data["event_floor"]
    assert 0 < floor["empty_us_p50"] <= floor["empty_us_p99"]
    assert data["bandwidth"]["l2_gbs"] > 0

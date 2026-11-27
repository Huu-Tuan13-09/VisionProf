"""Tests for T1.5: right roof per layer, measured ceilings, and a reason for every call above its roof."""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pd = pytest.importorskip("pandas")

from src.layer import hw_specs  # noqa: E402
from src.layer.hw_calibration_io import spec_from_calibration  # noqa: E402
from src.layer.hw_specs import HardwareSpec, detect_hardware, load_measured_spec  # noqa: E402
from src.layer.roof_reasons import explain_over_roof, kernel_mix, roofline_summary  # noqa: E402
from src.layer.roofline import add_efficiency, layer_roof  # noqa: E402

MB = 2**20
ADA = HardwareSpec("ada", "Ada", peak_gflops_fp32=7000.0, peak_gflops_fp16=30000.0, bandwidth_gbs=170.0,
                   source="test", peak_gflops_tf32=14000.0, l2_bandwidth_gbs=1300.0, l2_bytes=32 * MB,
                   compute_capability="8.9", event_floor_us=250.0)
TURING = HardwareSpec("turing", "T4", peak_gflops_fp32=8100.0, peak_gflops_fp16=65000.0, bandwidth_gbs=320.0,
                      source="test", l2_bytes=4 * MB, compute_capability="7.5")
TF32_DEFAULT = {"conv": True, "matmul": False}  # PyTorch defaults


def test_roof_follows_precision_layer_type_and_tf32_flags() -> None:
    assert layer_roof("Conv2d", "fp16", ADA, TF32_DEFAULT) == "fp16"
    assert layer_roof("Conv2d", "fp32", ADA, TF32_DEFAULT) == "tf32"
    assert layer_roof("Linear", "fp32", ADA, TF32_DEFAULT) == "fp32"
    assert layer_roof("Linear", "fp32", ADA, {"conv": True, "matmul": True}) == "tf32"
    assert layer_roof("BertSdpaSelfAttention", "fp32", ADA, TF32_DEFAULT) == "fp32"
    assert layer_roof("Conv2d", "fp32", TURING, TF32_DEFAULT) == "fp32"  # T4 has no TF32
    assert layer_roof("ReLU", "fp32", ADA, TF32_DEFAULT) == "fp32"


def _times(rows: list) -> "pd.DataFrame":
    return pd.DataFrame([{"layer_name": n, "layer_type": t, "call_index": 0, "time_ms": ms} for n, t, ms, *_ in rows])


def _analysis(rows: list) -> "pd.DataFrame":
    return pd.DataFrame([{"layer_name": n, "call_index": 0, "flops": f, "flops_source": "counter",
                          "bytes_total": b, "arithmetic_intensity": f / b if b else 0.0}
                         for n, _, _, f, b in rows])


def test_conv_fp32_on_ada_is_judged_on_tf32_roof() -> None:
    # 20 GFLOP in 2 ms = 10 TFLOP/s: over the FP32 roof (7), under TF32 (14)
    rows = [("conv", "Conv2d", 2.0, 20e9, 50 * MB)]
    eff = add_efficiency(_times(rows), _analysis(rows), ADA, "fp32", time_col="time_ms", tf32=TF32_DEFAULT)
    r = eff.iloc[0]
    assert r["roof"] == "tf32" and r["peak_gflops"] == 14000.0 and r["bound"] == "compute"
    assert r["efficiency_pct"] == pytest.approx(10000 / 14000 * 100) and not r["over_roof"]
    assert r["flops_basis"] == "nominal"


def test_missing_tf32_roof_leaves_efficiency_empty_with_reason() -> None:
    spec = HardwareSpec("ada", "Ada", 7000.0, 30000.0, 170.0, compute_capability="8.9")
    rows = [("conv", "Conv2d", 2.0, 20e9, 50 * MB)]
    eff = explain_over_roof(add_efficiency(_times(rows), _analysis(rows), spec, "fp32", "time_ms", TF32_DEFAULT), spec)
    assert math.isnan(eff.iloc[0]["efficiency_pct"]) and eff.iloc[0]["over_roof_reason"] == "roof_not_measured"


def test_reasons_from_kernels_and_l2() -> None:
    rows = [
        ("wino", "Conv2d", 1.0, 20e9, 40 * MB),    # 20 TFLOP/s > TF32 roof 14
        ("lin", "Linear", 1.0, 10e9, 40 * MB),     # 10 TFLOP/s > FP32 roof 7, kernel on Tensor Cores
        ("relu", "ReLU", 0.01, 0.0, 8 * MB),        # 839 GB/s: over DRAM 170, under L2 1300, fits 32 MB
        ("big", "ReLU", 0.5, 0.0, 200 * MB),        # 419 GB/s, too big for L2
    ]
    times = _times(rows)
    eff = add_efficiency(times, _analysis(rows), ADA, "fp32", time_col="time_ms", tf32=TF32_DEFAULT)
    kernels = pd.DataFrame([
        {"step": 0, "layer_name": "wino", "call_index": 0, "group": "winograd", "dur_us": 600.0},
        {"step": 0, "layer_name": "wino", "call_index": 0, "group": "layout", "dur_us": 400.0},
        {"step": 0, "layer_name": "lin", "call_index": 0, "group": "tensor_core", "dur_us": 1000.0},
        {"step": 0, "layer_name": None, "call_index": 0, "group": "elementwise", "dur_us": 50.0},
    ])
    res = explain_over_roof(eff, ADA, kernels).set_index("layer_name")
    assert res.loc["wino", "over_roof_reason"] == "winograd" and res.loc["wino", "winograd_pct"] == 60.0
    assert res.loc["lin", "over_roof_reason"] == "tensor_core_tf32"
    assert res.loc["relu", "over_roof_reason"] == "l2_resident"
    assert res.loc["big", "over_roof_reason"] == "unexplained"
    s = roofline_summary(res.reset_index(), ADA)
    assert s["n_over_roof"] == 4 and s["unexplained_layers"] == ["big"] and s["roofs_gflops"]["tf32"] == 14000.0


def test_kernel_mix_averages_kernels_per_step() -> None:
    k = pd.DataFrame([{"step": s, "layer_name": "c", "call_index": 0, "group": g, "dur_us": 1.0}
                      for s in (0, 1) for g in ("tensor_core", "layout")])
    m = kernel_mix(k).iloc[0]
    assert m["tensor_core_pct"] == 50.0 and m["layout_pct"] == 50.0 and m["kernels_per_call"] == 2.0


def _calibration(tf32: bool) -> dict:
    return {
        "schema_version": 1, "hw_id": "rtx4060_laptop", "device_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
        "env": {"compute_capability": "8.9"},
        "compute": {"fp32": {"gflops": 6600.0}, "fp16": {"gflops": 30000.0},
                    **({"tf32": {"gflops": 13000.0}} if tf32 else {})},
        "bandwidth": {"dram_gbs": 169.0, "l2_gbs": 1300.0, "l2_cache_bytes_reported": 32 * MB,
                      "l2_knee_bytes": 32 * MB, "points": [{"gbs": 169.0}]},
        "event_floor": {"min_meaningful_us": 256.0},
    }


def test_spec_from_calibration_reads_tf32_l2_and_floor() -> None:
    spec = spec_from_calibration(_calibration(tf32=True))
    assert spec.peak_gflops("tf32") == 13000.0 and spec.l2_bytes == 32 * MB and spec.l2_bandwidth_gbs == 1300.0
    assert spec.event_floor_us == 256.0 and spec.supports_tf32()
    assert math.isnan(spec_from_calibration(_calibration(tf32=False)).peak_gflops("tf32"))


def test_measured_file_wins_over_datasheet() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        with mock.patch.dict(os.environ, {"VISIONPROF_RESULTS": str(tmp_path)}):
            _measured_file_wins(tmp_path)


def _measured_file_wins(tmp_path: Path) -> None:
    assert load_measured_spec("colab_t4") is None
    assert detect_hardware("colab_t4").source == "datasheet"
    (tmp_path / "colab_t4").mkdir()
    data = {**_calibration(tf32=False), "hw_id": "colab_t4", "device_name": "Tesla T4"}
    (tmp_path / "colab_t4" / "hw_calibration.json").write_text(json.dumps(data))
    spec = detect_hardware("colab_t4")
    assert spec.source == "measured" and spec.bandwidth_gbs == 169.0


def test_unknown_gpu_gets_no_borrowed_t4_numbers() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        torch = pytest.importorskip("torch")
        props = type("P", (), {"major": 9, "minor": 0})()
        with mock.patch.dict(os.environ, {"VISIONPROF_RESULTS": str(tmp_path)}), \
                mock.patch.object(torch.cuda, "is_available", lambda: True), \
                mock.patch.object(torch.cuda, "get_device_name", lambda *_: "NVIDIA Imaginary 9999"), \
                mock.patch.object(torch.cuda, "get_device_properties", lambda *_: props):
            spec = detect_hardware("cuda")
        assert spec.source == "unknown" and spec.hw_id == "nvidia_imaginary_9999"
        assert math.isnan(spec.peak_gflops_fp32) and spec.peak_gflops_fp32 != hw_specs.KNOWN_GPUS["T4"].peak_gflops_fp32


def test_reasons_for_copy_roof_l2_input_and_gemm_roof() -> None:
    spec = HardwareSpec("ada", "Ada", 7000.0, 30000.0, 170.0, source="test", peak_gflops_tf32=14000.0,
                        l2_bandwidth_gbs=1300.0, l2_bytes=32 * MB, compute_capability="8.9",
                        dram_theory_gbs=192.0, fp32_theory_gflops=15000.0)
    rows = [("bn_in_l2", "BatchNorm2d", 0.25, 0.0, 50 * MB),   # 210 GB/s, input 25 MB in L2
            ("gelu", "GELU", 0.55, 0.0, 100 * MB),             # 191 GB/s > copy 170, <= theory 192
            ("lin", "Linear", 1.0, 8e9, 70 * MB),              # 8 TFLOP/s > GEMM 7, < physical 15
            ("fast", "GELU", 0.4, 0.0, 100 * MB),              # 262 GB/s > partial cap 250: no evidence
            ("bn_part", "BatchNorm2d", 0.5, 0.0, 100 * MB)]    # 210 GB/s, input 50 MB > L2: cap 250
    a = _analysis(rows)
    a["bytes_in"] = [25 * MB, 50 * MB, 3 * MB, 50 * MB, 50 * MB]
    eff = add_efficiency(_times(rows), a, spec, "fp32", time_col="time_ms", tf32=TF32_DEFAULT)
    res = explain_over_roof(eff, spec).set_index("layer_name")["over_roof_reason"]
    assert res.to_dict() == {"bn_in_l2": "l2_input_resident", "gelu": "above_copy_roof",
                             "lin": "above_gemm_roof", "fast": "unexplained", "bn_part": "l2_input_partial"}


def test_theoretical_ceilings_from_calibration() -> None:
    data = _calibration(tf32=True)
    data["env"].update(bw_theory_gbs=256.0, mem_clock_mhz=8000.0, sm_count=24)
    data["gpu_state"] = [{"after_copy": {"mem_clock_mhz": 6000}, "after_gemm": {"sm_clock_mhz": 2500}}]
    spec = spec_from_calibration(data)
    assert spec.dram_theory_gbs == pytest.approx(192.0) and spec.fp32_theory_gflops == pytest.approx(15360.0)

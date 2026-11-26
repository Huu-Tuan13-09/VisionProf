"""Unit tests for T3.5 Dashboard Roofline ceiling resolution and Case Study tab."""

from src.dashboard.layer_charts import _resolve_roofline_ceilings, make_roofline_chart
from src.dashboard.tabs.tab_case_study import CASE_STUDIES


def test_roofline_uses_precision_and_calibration() -> None:
    """_resolve_roofline_ceilings and make_roofline_chart select FP16 vs FP32 correctly."""
    hw = {"name": "Tesla T4", "peak_gflops_fp32": 8100.0, "bandwidth_gbs": 320.0}
    cal = {"peak_gflops_fp32": 6950.0, "peak_gflops_fp16": 44200.0, "bandwidth_gbs": 265.0}

    p32, bw32, lbl32 = _resolve_roofline_ceilings(hw, precision="fp32", hw_calibration=cal)
    assert p32 == 6950.0
    assert bw32 == 265.0
    assert "FP32" in lbl32

    p16, bw16, lbl16 = _resolve_roofline_ceilings(hw, precision="fp16", hw_calibration=cal)
    assert p16 == 44200.0
    assert bw16 == 265.0
    assert "FP16" in lbl16

    try:
        import pandas as pd
    except ImportError:
        return

    df = pd.DataFrame([{
        "layer_name": "conv1",
        "layer_type": "Conv2d",
        "flops_source": "counter",
        "time_ms": 0.5,
        "arithmetic_intensity": 50.0,
        "achieved_gflops": 12000.0,
        "efficiency_pct": 27.1,
        "bound": "memory",
        "over_roof_reason": "",
    }])
    fig = make_roofline_chart(df, hw, precision="fp16", hw_calibration=cal)
    if fig is not None:
        assert "44.2 TFLOP/s" in fig.layout.title.text


def test_case_studies_cover_three_core_models() -> None:
    """Case Study page defines all 3 core shared models (A, B, C)."""
    models = {info["model"] for info in CASE_STUDIES.values()}
    assert models == {"resnet50", "yolov8n", "bert_base"}

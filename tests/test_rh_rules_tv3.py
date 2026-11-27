"""Unit tests for hardware diagnostic rules RH-01 to RH-05 (T3.4)."""

import csv
import json
import tempfile
from pathlib import Path

from src.analyzer.engine import DiagnosticEngine
from src.analyzer.rules.hardware import (
    check_rh01_launch_bound,
    check_rh02_tensor_core_usage,
    check_rh03_thermal_throttle,
    check_rh04_energy_efficiency,
    check_rh05_nominal_roof_outlier,
)
from src.core.constants import RuleStatus


def test_rh01_launch_bound_triggers_and_passes() -> None:
    """RH-01 triggers FAIL when gpu_idle_pct>=40 in eager and PASS when low idle."""
    trig = check_rh01_launch_bound(51.3, variant="eager")
    assert trig.status == RuleStatus.FAIL
    assert "TN8" in trig.metrics["ab_experiment"]

    ok = check_rh01_launch_bound(12.0, variant="cuda_graph")
    assert ok.status == RuleStatus.PASS


def test_rh02_tensor_core_triggers_and_passes() -> None:
    """RH-02 triggers FAIL/WARN on low FP16 Tensor Core share and PASS when healthy."""
    trig = check_rh02_tensor_core_usage(tensor_core_pct=18.0, layout_pct=25.0, precision="fp16")
    assert trig.status == RuleStatus.FAIL
    assert "channels_last" in trig.recommendation

    ok = check_rh02_tensor_core_usage(tensor_core_pct=78.0, layout_pct=3.0, precision="fp16")
    assert ok.status == RuleStatus.PASS


def test_rh03_thermal_throttle_triggers_and_passes() -> None:
    """RH-03 triggers FAIL when throttled=True and PASS when throttled=False."""
    trig = check_rh03_thermal_throttle(throttled=True, sm_clock_mhz_p50=945.0)
    assert trig.status == RuleStatus.FAIL
    assert "A-B-A-B" in trig.recommendation

    ok = check_rh03_thermal_throttle(throttled=False, sm_clock_mhz_p50=1590.0)
    assert ok.status == RuleStatus.PASS


def test_rh04_energy_efficiency_triggers_and_passes() -> None:
    """RH-04 triggers WARN when energy regresses vs baseline and PASS when improved."""
    trig = check_rh04_energy_efficiency(
        energy_j_per_sample=0.45, fps_per_watt=2.2, baseline_energy_j=0.35
    )
    assert trig.status == RuleStatus.WARN
    assert "TN8" in trig.metrics["ab_experiment"]

    ok = check_rh04_energy_efficiency(
        energy_j_per_sample=0.18, fps_per_watt=5.5, baseline_energy_j=0.35
    )
    assert ok.status == RuleStatus.PASS


def test_rh05_over_roof_outlier_triggers_and_passes() -> None:
    """RH-05 warns on unexplained >100% layer and passes when kernel reason is attached."""
    trig = check_rh05_nominal_roof_outlier([("layer2.1.conv2", 114.0, "")])
    assert trig.status == RuleStatus.WARN
    assert "kernels.csv" in trig.recommendation

    explained = check_rh05_nominal_roof_outlier(
        [("layer2.1.conv2", 114.0, "Winograd F(2x2,3x3) nominal FLOP overcount")]
    )
    assert explained.status == RuleStatus.PASS


def test_engine_evaluates_rh_rules_from_mock_tn8_dir() -> None:
    """DiagnosticEngine loads summary.json, kernels.csv, layers_summary.csv for RH-01..05."""
    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp)
        (run_dir / "config.json").write_text(json.dumps({"precision": "fp16", "batch_size": 1}))
        (run_dir / "summary.json").write_text(json.dumps({
            "p50_ms": 6.88,
            "p99_ms": 8.10,
            "throughput_fps": 145.0,
            "variant": "eager",
            "gpu_idle_pct": 51.3,
            "throttled": False,
            "sm_clock_mhz_p50": 1590.0,
            "energy_j_per_sample": 0.48,
            "fps_per_watt": 2.08,
            "baseline_energy_j": 0.36,
        }))
        with open(run_dir / "kernels.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["layer", "kernel_name", "group", "duration_ms"])
            w.writerow(["conv1", "winograd_conv", "tensor_core", 1.0])
            w.writerow(["conv1", "nchwToNhwc", "layout", 3.0])
        with open(run_dir / "layers_summary.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["layer_name", "efficiency_pct", "over_roof_reason"])
            w.writerow(["layer2.1.conv2", 114.0, ""])

        results = {r.rule_id: r for r in DiagnosticEngine().evaluate_directory(run_dir)}
        assert results["RH-01"].status == RuleStatus.FAIL
        assert results["RH-02"].status == RuleStatus.FAIL
        assert results["RH-03"].status == RuleStatus.PASS
        assert results["RH-04"].status == RuleStatus.WARN
        assert results["RH-05"].status == RuleStatus.WARN


def test_engine_verifies_real_rtx4060_tv1_case_studies() -> None:
    """RH-02 and RH-05 match real TV1 RTX 4060 findings on Case A and Case C."""
    base = Path("results/rtx4060_laptop")
    if not base.exists():
        return
    eng = DiagnosticEngine()

    res_a_eager = {r.rule_id: r for r in eng.evaluate_directory(base / "resnet50/TN8/bs1_fp16_eager")}
    assert res_a_eager["RH-02"].status == RuleStatus.FAIL
    assert res_a_eager["RH-05"].status == RuleStatus.PASS  # explained by TV1 reason_detail

    res_a_cl = {r.rule_id: r for r in eng.evaluate_directory(base / "resnet50/TN8/bs1_fp16_channels_last")}
    assert res_a_cl["RH-02"].status == RuleStatus.PASS

    res_c_eager = {r.rule_id: r for r in eng.evaluate_directory(base / "bert_base/TN8/bs1_fp16_eager")}
    assert res_c_eager["RH-02"].status == RuleStatus.PASS


def test_engine_verifies_real_colab_t4_tn8_case_studies() -> None:
    """RH-01..RH-05 match real Colab T4 TN8 findings across Case A, Case B, and Case C."""
    base = Path("results/colab_t4")
    if not (base / "resnet50/TN8/bs1_fp16_eager/summary.json").exists():
        return
    eng = DiagnosticEngine()

    res_a = {r.rule_id: r for r in eng.evaluate_directory(base / "resnet50/TN8/bs1_fp16_eager")}
    assert res_a["RH-01"].status == RuleStatus.FAIL
    assert res_a["RH-02"].status == RuleStatus.FAIL
    assert res_a["RH-05"].status == RuleStatus.PASS

    res_a_opt = {
        r.rule_id: r for r in eng.evaluate_directory(base / "resnet50/TN8/bs1_fp16_cuda_graph+channels_last")
    }
    assert res_a_opt["RH-02"].status == RuleStatus.PASS

    res_b = {r.rule_id: r for r in eng.evaluate_directory(base / "yolov8n/TN8/bs1_fp16_eager")}
    assert res_b["RH-01"].status == RuleStatus.FAIL
    assert res_b["RH-02"].status == RuleStatus.WARN

    res_c = {r.rule_id: r for r in eng.evaluate_directory(base / "bert_base/TN8/bs1_fp16_eager")}
    assert res_c["RH-01"].status == RuleStatus.FAIL
    assert res_c["RH-02"].status == RuleStatus.PASS

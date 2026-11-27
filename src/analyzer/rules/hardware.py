"""Hardware diagnostic rules (RH-01 to RH-05) for VisionProf (T3.4)."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.analyzer.rules.hw_artifacts import (
    infer_precision_and_variant,
    load_kernel_group_pcts,
    load_over_roof_layers,
    load_sm_clock_p50,
    read_json_safe,
)
from src.core.constants import RuleStatus
from src.core.types import RuleResult


def check_rh01_launch_bound(
    gpu_idle_pct: Optional[float], variant: str = "eager"
) -> RuleResult:
    """RH-01: Detect CPU kernel-launch overhead causing high GPU idle percentage."""
    if gpu_idle_pct is None:
        return RuleResult(
            "RH-01", RuleStatus.SKIPPED, "CPU Launch Overhead",
            "Requires gpu_idle_pct in summary.json (TN8).",
        )
    ab_ref = "TN8: eager vs cuda_graph / compile"
    rec = (
        "Áp dụng CUDA Graphs hoặc torch.compile để giảm thời gian GPU ngồi chờ CPU gửi lệnh "
        f"(thực nghiệm chứng minh: {ab_ref})."
    )
    metrics = {"gpu_idle_pct": round(gpu_idle_pct, 2), "variant": variant, "ab_experiment": ab_ref}
    if gpu_idle_pct >= 40.0 and variant == "eager":
        return RuleResult(
            "RH-01", RuleStatus.FAIL, "Severe Launch Overhead",
            f"GPU sits idle {gpu_idle_pct:.1f}% of iteration waiting for CPU kernel dispatch.",
            recommendation=rec, metrics=metrics,
        )
    if gpu_idle_pct >= 25.0:
        return RuleResult(
            "RH-01", RuleStatus.WARN, "Moderate Launch Overhead",
            f"GPU sits idle {gpu_idle_pct:.1f}% of iteration.",
            recommendation=rec, metrics=metrics,
        )
    return RuleResult(
        "RH-01", RuleStatus.PASS, "Low GPU Idle Time",
        f"GPU idle time is low ({gpu_idle_pct:.1f}%).", metrics=metrics,
    )


def check_rh02_tensor_core_usage(
    tensor_core_pct: Optional[float],
    layout_pct: Optional[float] = None,
    precision: str = "fp32",
) -> RuleResult:
    """RH-02: Flag low Tensor Core utilization or high layout-conversion overhead in FP16."""
    if tensor_core_pct is None:
        return RuleResult(
            "RH-02", RuleStatus.SKIPPED, "Tensor Core Utilization",
            "Requires tensor_core_pct in layer_meta.json / kernels.csv.",
        )
    ab_ref = "TN8: fp16 eager vs fp16 channels_last"
    layout_val = float(layout_pct or 0.0)
    metrics = {
        "tensor_core_pct": round(tensor_core_pct, 2),
        "layout_pct": round(layout_val, 2),
        "precision": precision,
        "ab_experiment": ab_ref,
    }
    if precision.lower() != "fp16":
        return RuleResult(
            "RH-02", RuleStatus.PASS, "FP32 Non-Tensor-Core Mode",
            f"Running in {precision}; Tensor Core pct is {tensor_core_pct:.1f}%.",
            metrics=metrics,
        )
    rec = (
        "Chuyển tensor sang memory_format=torch.channels_last (NHWC) và dùng kích thước chia hết cho 8 "
        f"để tăng % Tensor Core và bỏ kernel chuyển layout (thực nghiệm chứng minh: {ab_ref})."
    )
    if tensor_core_pct < 30.0 or layout_val > 20.0:
        return RuleResult(
            "RH-02", RuleStatus.FAIL, "Low Tensor Core Usage",
            f"FP16 uses Tensor Core only {tensor_core_pct:.1f}% (layout conversion {layout_val:.1f}%).",
            recommendation=rec, metrics=metrics,
        )
    if tensor_core_pct < 50.0 or layout_val > 10.0:
        return RuleResult(
            "RH-02", RuleStatus.WARN, "Suboptimal Tensor Core Usage",
            f"FP16 Tensor Core share is {tensor_core_pct:.1f}% (layout {layout_val:.1f}%).",
            recommendation=rec, metrics=metrics,
        )
    return RuleResult(
        "RH-02", RuleStatus.PASS, "Healthy Tensor Core Usage",
        f"FP16 achieves {tensor_core_pct:.1f}% Tensor Core kernel share.", metrics=metrics,
    )


def check_rh03_thermal_throttle(
    throttled: Optional[bool], sm_clock_mhz_p50: Optional[float] = None
) -> RuleResult:
    """RH-03: Detect GPU thermal/power throttling during measurement runs."""
    if throttled is None and sm_clock_mhz_p50 is None:
        return RuleResult(
            "RH-03", RuleStatus.SKIPPED, "GPU Clock & Throttling",
            "Requires throttled / sm_clock_mhz_p50 in summary.json.",
        )
    ab_ref = "TN8: A-B-A-B interleaved rerun without throttling"
    metrics = {"throttled": throttled, "sm_clock_mhz_p50": sm_clock_mhz_p50, "ab_experiment": ab_ref}
    if throttled:
        rec = (
            "GPU bị hạ xung khi đo; cắm sạc/giải nhiệt và chạy lại xen kẽ A-B-A-B "
            f"(đối chiếu: {ab_ref})."
        )
        return RuleResult(
            "RH-03", RuleStatus.FAIL, "GPU Thermal/Power Throttling",
            f"GPU throttling detected (SM clock P50: {sm_clock_mhz_p50} MHz).",
            recommendation=rec, metrics=metrics,
        )
    return RuleResult(
        "RH-03", RuleStatus.PASS, "Stable GPU Clocks",
        f"No throttling observed (SM clock P50: {sm_clock_mhz_p50} MHz).", metrics=metrics,
    )


def check_rh04_energy_efficiency(
    energy_j_per_sample: Optional[float],
    fps_per_watt: Optional[float] = None,
    baseline_energy_j: Optional[float] = None,
) -> RuleResult:
    """RH-04: Flag poor energy efficiency (high J/sample or regression vs baseline)."""
    if energy_j_per_sample is None and fps_per_watt is None:
        return RuleResult(
            "RH-04", RuleStatus.SKIPPED, "Energy Efficiency",
            "Requires energy_j_per_sample or fps_per_watt in summary.json.",
        )
    ab_ref = "TN8: baseline vs optimized (energy_j_per_sample, fps_per_watt)"
    metrics = {
        "energy_j_per_sample": energy_j_per_sample,
        "fps_per_watt": fps_per_watt,
        "baseline_energy_j": baseline_energy_j,
        "ab_experiment": ab_ref,
    }
    rec = (
        "Áp dụng biến thể FP16 + CUDA Graphs/channels_last hoặc tăng batch size để giảm Jun/ảnh "
        f"(chứng minh qua {ab_ref})."
    )
    regressed = (
        baseline_energy_j is not None
        and energy_j_per_sample is not None
        and baseline_energy_j > 0.0
        and energy_j_per_sample > baseline_energy_j * 1.10
    )
    low_eff = fps_per_watt is not None and fps_per_watt < 1.0
    if regressed or low_eff:
        return RuleResult(
            "RH-04", RuleStatus.WARN, "Poor Energy Efficiency",
            f"Energy {energy_j_per_sample} J/sample, {fps_per_watt} FPS/W.",
            recommendation=rec, metrics=metrics,
        )
    return RuleResult(
        "RH-04", RuleStatus.PASS, "Good Energy Efficiency",
        f"Energy {energy_j_per_sample} J/sample, {fps_per_watt} FPS/W.", metrics=metrics,
    )


def check_rh05_nominal_roof_outlier(
    over_roof_layers: Optional[List[Tuple[str, float, str]]],
) -> RuleResult:
    """RH-05: Flag layers exceeding 100% nominal Roofline without kernel explanation."""
    if over_roof_layers is None:
        return RuleResult(
            "RH-05", RuleStatus.SKIPPED, "Nominal Roofline Outliers",
            "Requires roofline.csv or layers_summary.csv with efficiency_pct.",
        )
    ab_ref = "TN8: eager vs channels_last/compile (T1.3 & T1.5 kernel attribution)"
    if not over_roof_layers:
        return RuleResult(
            "RH-05", RuleStatus.PASS, "Within Roofline Ceiling",
            "No layers exceed 100% of measured hardware ceiling.",
            metrics={"over_roof_count": 0},
        )
    unexplained = [item for item in over_roof_layers if not str(item[2]).strip()]
    names = ", ".join(f"{n} ({eff:.1f}%)" for n, eff, _ in over_roof_layers[:3])
    metrics = {
        "over_roof_count": len(over_roof_layers),
        "unexplained_count": len(unexplained),
        "layers": [{"name": n, "efficiency_pct": e, "reason": r} for n, e, r in over_roof_layers],
        "ab_experiment": ab_ref,
    }
    if unexplained:
        rec = (
            "Kiểm tra tên kernel thật trong kernels.csv (Winograd, L2 residency, FLOP danh nghĩa) "
            f"và đối chiếu hiệu năng thực tế qua {ab_ref}."
        )
        return RuleResult(
            "RH-05", RuleStatus.WARN, "Unexplained Over-Roof Layers",
            f"Layers exceed 100% nominal ceiling without reason: {names}.",
            recommendation=rec, metrics=metrics,
        )
    reasons = "; ".join(f"{n}: {r}" for n, _, r in over_roof_layers[:2])
    return RuleResult(
        "RH-05", RuleStatus.PASS, "Explained Over-Roof Layers",
        f"Over-100% nominal layers explained by kernel/cache behavior ({reasons}).",
        metrics=metrics,
    )


def evaluate_hardware_rules(
    run_dir: Path, summary_data: Dict[str, Any], config_data: Dict[str, Any]
) -> List[RuleResult]:
    """Load TV1/TV2 artifacts in run_dir and evaluate RH-01 to RH-05."""
    vk_data = read_json_safe(run_dir / "variant_kernels.json")
    precision, variant = infer_precision_and_variant(run_dir, summary_data, config_data, vk_data)
    gpu_idle = summary_data.get("gpu_idle_pct")
    tc_pct, layout_pct = load_kernel_group_pcts(run_dir)
    sm_clock = load_sm_clock_p50(run_dir, summary_data, vk_data)
    over_roof = load_over_roof_layers(run_dir)

    return [
        check_rh01_launch_bound(float(gpu_idle) if gpu_idle is not None else None, variant),
        check_rh02_tensor_core_usage(tc_pct, layout_pct, precision),
        check_rh03_thermal_throttle(summary_data.get("throttled"), sm_clock),
        check_rh04_energy_efficiency(
            float(summary_data["energy_j_per_sample"])
            if summary_data.get("energy_j_per_sample") is not None else None,
            float(summary_data["fps_per_watt"])
            if summary_data.get("fps_per_watt") is not None else None,
            float(summary_data["baseline_energy_j"])
            if summary_data.get("baseline_energy_j") is not None else None,
        ),
        check_rh05_nominal_roof_outlier(over_roof),
    ]

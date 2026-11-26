"""Hardware diagnostic rules (RH-01 to RH-05) for VisionProf (T3.4)."""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
            "Requires layers_summary.csv with efficiency_pct.",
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


def _read_json_safe(path: Path) -> Dict[str, Any]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def evaluate_hardware_rules(
    run_dir: Path, summary_data: Dict[str, Any], config_data: Dict[str, Any]
) -> List[RuleResult]:
    """Load TN8/T1 artifacts in run_dir and evaluate RH-01 to RH-05."""
    layer_meta = _read_json_safe(run_dir / "layer_meta.json")
    gpu_idle = summary_data.get("gpu_idle_pct")
    variant = str(summary_data.get("variant", "eager"))
    precision = str(config_data.get("precision", summary_data.get("precision", "fp32")))

    tc_pct = layer_meta.get("tensor_core_pct")
    layout_pct = layer_meta.get("layout_pct")
    if tc_pct is None and (run_dir / "kernels.csv").exists():
        tc_pct, layout_pct = _aggregate_kernels_csv(run_dir / "kernels.csv")

    over_roof: Optional[List[Tuple[str, float, str]]] = None
    ls_path = run_dir / "layers_summary.csv"
    if ls_path.exists() and ls_path.stat().st_size > 0:
        over_roof = []
        with open(ls_path, "r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                eff = float(row.get("efficiency_pct") or 0.0)
                if eff > 100.0:
                    reason = row.get("over_roof_reason") or row.get("reason") or ""
                    over_roof.append((row.get("layer_name", ""), eff, reason))

    return [
        check_rh01_launch_bound(float(gpu_idle) if gpu_idle is not None else None, variant),
        check_rh02_tensor_core_usage(
            float(tc_pct) if tc_pct is not None else None,
            float(layout_pct) if layout_pct is not None else None,
            precision,
        ),
        check_rh03_thermal_throttle(
            summary_data.get("throttled"),
            float(summary_data["sm_clock_mhz_p50"])
            if summary_data.get("sm_clock_mhz_p50") is not None else None,
        ),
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


def _aggregate_kernels_csv(kernels_path: Path) -> Tuple[Optional[float], Optional[float]]:
    """Fallback compute tensor_core_pct and layout_pct directly from kernels.csv."""
    total = 0.0
    tc = 0.0
    layout = 0.0
    with open(kernels_path, "r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            dur = float(row.get("duration_ms") or row.get("dur_ms") or 0.0)
            grp = str(row.get("group") or "").lower()
            total += dur
            if grp == "tensor_core":
                tc += dur
            elif grp == "layout":
                layout += dur
    if total <= 0.0:
        return None, None
    return round(100.0 * tc / total, 2), round(100.0 * layout / total, 2)

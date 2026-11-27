"""Số liệu cho slide cuối kỳ: đọc thẳng từ results/, không chép tay.

Mỗi hàm trả dict thuần (ghi được ra JSON) để C3 soát chéo: `python experiments/slide_cuoi_ky/so_lieu.py`
ghi docs/slide_cuoi_ky/so_lieu.json. Thiếu file thì trả None cho mục đó, slide ghi "chưa có số".
"""

from __future__ import annotations

import csv
import glob
import gzip
import json
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
RTX, T4 = "rtx4060_laptop", "colab_t4"

# Số giữa kỳ (Colab T4, 18/10) đã kiểm trong results/ khi viết kế hoạch (docs/KE_HOACH_CUOI_KY.md mục 3).
GIUA_KY = {"resnet_bs1_fp32_ms": 5.96, "resnet_bs1_fp16_ms": 6.88, "resnet_bs1_fp16_gpu_ms": 3.35,
           "resnet_bs1_fp32_gpu_ms": 5.68, "conv_over_roof_pct": 114, "yolo_outside_model_pct": 41}
# T1.1 trên số thời gian T4 đã ghi (commit ce280e5, docs/tv1/README_TV1.md): số layer vượt 100% trước → sau.
T11_OVER_100 = [("ResNet-50 bs32", 39, 15), ("YOLOv8n bs8", 29, 8), ("BERT-base bs8", 1, 0)]


def _json(p: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def tn8(dev: str = RTX) -> Dict[str, Dict[str, Any]]:
    """{'resnet50/bs1_fp16_eager': summary} cho mọi cấu hình TN8 đã xong (có complete.json)."""
    out = {}
    for f in glob.glob(str(RES / dev / "*" / "TN8" / "*" / "summary.json")):
        d = Path(f).parent
        s = _json(Path(f))
        if s and (d / "complete.json").exists() and s.get("p50_ms") is not None:
            out[f"{d.parent.parent.name}/{d.name}"] = {k: s.get(k) for k in (
                "model", "batch_size", "precision", "variant", "p50_ms", "p99_ms", "throughput_fps",
                "gpu_busy_ms", "gpu_idle_pct", "compile_s", "energy_j_per_sample", "fps_per_watt",
                "avg_power_w", "energy_method", "throttled", "throttle_reasons", "validation_passed",
                "agreement_pct", "score_drop")}
    return dict(sorted(out.items()))


def hw(dev: str = RTX) -> Optional[Dict[str, Any]]:
    h = _json(RES / dev / "hw_calibration.json")
    if not h:
        return None
    bw = h["bandwidth"]
    return {"fp32_tflops": h["compute"]["fp32"]["gflops"] / 1e3, "tf32_tflops": (h["compute"].get("tf32") or {}).get("gflops", 0) / 1e3,
            "fp16_tflops": h["compute"]["fp16"]["gflops"] / 1e3, "dram_gbs": bw["dram_gbs"], "l2_gbs": bw["l2_gbs"],
            "l2_mb": bw["l2_knee_bytes"] / 2**20, "event_floor_us": h["event_floor"]["min_meaningful_us"],
            "curve": [round(p["gbs"]) for p in bw["points"]], "curve_mb": [round(p["size_bytes"] / 2**20, 2) for p in bw["points"]],
            # Lý thuyết: hw_specs tính ở xung đo lúc chạy tải (SM 2505 MHz, bộ nhớ 6001 MHz); quảng cáo 256 GB/s ở 8001 MHz.
            "fp32_theory_tflops": 15.39, "dram_theory_gbs": 192.0, "dram_datasheet_gbs": 256.0,
            "power_capped": h.get("power_capped"), "stable": h.get("stable")}


def l2_check() -> Optional[Dict[str, Any]]:
    d = _json(RES / RTX / "l2_partial_check.json")
    if not d:
        return None
    hot = statistics.median(r["l2_hot_gbs"] for r in d["runs"])
    cold = statistics.median(r["l2_flushed_gbs"] for r in d["runs"])
    return {"case": d["case"], "hot_gbs": hot, "flushed_gbs": cold, "copy_roof_gbs": d["dram_copy_gbs"],
            "input_mb": d["bytes_in"] / 2**20, "l2_mb": d["l2_bytes"] / 2**20, "flush_mb": d["flush_bytes"] / 2**20}


def kernel_mix(dev: str = RTX) -> Dict[str, Dict[str, Any]]:
    """% thời gian kernel theo nhóm ở eager (T1.3, layer_meta.json)."""
    out = {}
    for f in glob.glob(str(RES / dev / "*" / "TN8" / "*_eager" / "layer_meta.json")):
        m = _json(Path(f))
        if m and m.get("group_pct"):
            d = Path(f).parent
            out[f"{d.parent.parent.name}/{d.name}"] = {"group_pct": m["group_pct"], "kernels_per_step": m.get("kernels_per_step"),
                                                        "kernel_ms_per_step": m.get("kernel_ms_per_step")}
    return dict(sorted(out.items()))


def winograd_check(dev: str = RTX) -> Dict[str, Any]:
    """Kernel thật của conv 3×3 trong ResNet-50 bs32 FP32 (layer giữa kỳ 'vượt trần' 114% trên T4)."""
    p = RES / dev / "resnet50" / "TN8" / "bs32_fp32_eager" / "kernels.csv.gz"
    if not p.exists():
        return {}
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("layer_name") == "layer2.1.conv2"]
    names = sorted({r["kernel_name"][:90] for r in rows})
    return {"layer": "layer2.1.conv2", "kernels": names, "groups": sorted({r["group"] for r in rows}),
            "winograd_kernels": sum("winograd" in r["kernel_name"].lower() for r in rows)}


def roofline(dev: str = RTX) -> Dict[str, Any]:
    """T1.5: số lần gọi layer, số lần vượt mái, lý do."""
    calls, over, unexplained, reasons = 0, 0, 0, {}
    for f in glob.glob(str(RES / dev / "*" / "TN8" / "*_eager" / "roofline.csv")):
        for r in csv.DictReader(open(f, encoding="utf-8")):
            calls += 1
            if r.get("over_roof") in ("True", "true", "1"):
                over += 1
                why = r.get("over_roof_reason") or "unexplained"
                reasons[why] = reasons.get(why, 0) + 1
                unexplained += why == "unexplained"
    return {"calls": calls, "over_roof": over, "unexplained": unexplained, "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1]))}


def variant_kernels(dev: str = RTX) -> List[Dict[str, Any]]:
    p = RES / dev / "tv1_variant_kernels.csv"
    return list(csv.DictReader(open(p, encoding="utf-8"))) if p.exists() else []


def ab(dev: str = RTX) -> Dict[str, Any]:
    """A/B xen kẽ TN8: trung vị mỗi bên + khoảng tin cậy 95% bootstrap của chênh lệch trung vị (ab_testing của TV3)."""
    p = RES / dev / "TN8" / "ab_rounds.csv"
    if not p.exists():
        return {}
    from src.analyzer.ab_testing import ABComparisonEngine  # noqa: E402  (TV3, T3.1)
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    out = {}
    for cid in sorted({r["comparison_id"] for r in rows}):
        rr = [r for r in rows if r["comparison_id"] == cid]
        a = [float(r["baseline_median_ms"]) for r in rr]
        b = [float(r["treatment_median_ms"]) for r in rr]
        boot = ABComparisonEngine.compute_bootstrap_median_ci(a, b)
        out[cid] = {"rounds": len(rr), "baseline": rr[0]["baseline_variant"], "treatment": rr[0]["treatment_variant"],
                    "baseline_ms": statistics.median(a), "treatment_ms": statistics.median(b),
                    "diff_ms": boot["median_diff_ms"], "ci95_ms": [boot["ci_low_ms"], boot["ci_high_ms"]],
                    "faster": boot["statistically_faster"],
                    "throttled_rounds": sum(r["throttled"] in ("True", "true", "1") for r in rr)}
    return out


def tn7(dev: str) -> Dict[str, Any]:
    out = {}
    for prec in ("fp32", "fp16"):
        d = _json(RES / dev / "yolov8n" / "TN7" / f"bs1_{prec}_datapath" / "datapath_report.json")
        if d:
            out[prec] = {"stages": d["stage_summaries_ms"], "gpu": d["ab_gpu_pipeline_vs_baseline"],
                         "pinned": d["ab_pinned_vs_baseline"], "parity": d["detection_parity"]}
    return out


def tn6(dev: str) -> Dict[str, Any]:
    d = _json(RES / dev / "resnet50" / "TN6" / "bs32_tn6_v2" / "tn6_v2_report.json")
    if not d:
        return {}
    return {k: {"step_ms": v["step"]["median_b_ms"], "opt_ms": v["optimizer"]["median_b_ms"],
                "step_ci": [v["step"]["ci_low_ms"], v["step"]["ci_high_ms"]], "opt_faster": v["optimizer"]["statistically_faster"],
                "step_faster": v["step"]["statistically_faster"], "vram_mb": v.get("peak_vram_mb")}
            for k, v in d["comparisons"].items()}


def c2() -> List[Dict[str, Any]]:
    """Bảng C2 bằng đúng build_c2_recommendations của Trí, chỉ khác bộ lọc hạ xung: cờ NVML 1 (GPU rảnh) và 4 (trần công
    suất phần mềm, GPU laptop luôn bật, xung vẫn 2520 MHz) không phải hạ xung nên vẫn tính; có bit nhiệt hay phần cứng
    (8, 32, 64) thì loại như bản gốc."""
    import src.model.recommendations as rec  # noqa: E402  (TV2, C2)
    orig = rec.collect_valid_tn8_runs

    def laptop_ok(results_dir: Path) -> List[Dict[str, Any]]:
        rows = []
        for sp in sorted(results_dir.glob("*/*/TN8/*/summary.json")):
            s, m, v = _json(sp), _json(sp.parent / "manifest.json"), _json(sp.parent / "validation.json")
            if not (s and m and v) or m.get("status") != "complete" or not m.get("config_hash") \
                    or not m.get("env_fingerprint") or not v.get("passed", False):
                continue
            if s.get("throttled") is True and not set(s.get("throttle_reasons") or []) <= {1, 4}:
                continue
            rows.append(s)
        return rows

    rec.collect_valid_tn8_runs = laptop_ok
    try:
        return [{k: ("" if v is None else str(v)) for k, v in r.items()} for r in rec.build_c2_recommendations(RES)]
    finally:
        rec.collect_valid_tn8_runs = orig


def rules(dev: str = RTX) -> Dict[str, Dict[str, str]]:
    """Bộ luật RH-01..05 của TV3 chạy trên từng cấu hình TN8: {cấu hình: {luật: trạng thái}}."""
    from src.analyzer.rules.hardware import (  # noqa: E402  (TV3, T3.4)
        check_rh02_tensor_core_usage, check_rh05_nominal_roof_outlier, evaluate_hardware_rules)
    out = {}
    for f in sorted(glob.glob(str(RES / dev / "*" / "TN8" / "*" / "summary.json"))):
        d = Path(f).parent
        summ, cfg = _json(Path(f)) or {}, _json(d / "config.json") or {}
        if not (d / "complete.json").exists():
            continue
        res = {r.rule_id: r.status.value for r in evaluate_hardware_rules(d, summ, cfg)}
        fed = []
        vk = _json(d / "variant_kernels.json")  # T1.6: % Tensor Core, % layout của đúng biến thể
        if res.get("RH-02") == "SKIPPED" and vk:
            res["RH-02"] = check_rh02_tensor_core_usage(vk["tensor_core_pct"], vk["layout_pct"], summ.get("precision", "fp32")).status.value
            fed.append("RH-02 đọc variant_kernels.json (T1.6)")
        if res.get("RH-05") == "SKIPPED" and (d / "roofline.csv").exists():  # T1.5 ghi roofline.csv, luật tìm layers_summary.csv
            rows = [(r["layer_name"], float(r["efficiency_pct"] or 0), r.get("over_roof_reason") or "")
                    for r in csv.DictReader(open(d / "roofline.csv", encoding="utf-8")) if r.get("over_roof") in ("True", "true", "1")]
            res["RH-05"] = check_rh05_nominal_roof_outlier(rows).status.value
            fed.append("RH-05 đọc roofline.csv (T1.5)")
        out[f"{d.parent.parent.name}/{d.name}"] = {**res, "fed": fed}
    return out


def all_data() -> Dict[str, Any]:
    return {"giua_ky": GIUA_KY, "t11_over_100": T11_OVER_100, "hw": hw(), "l2": l2_check(),
            "kernel_mix": kernel_mix(), "winograd": winograd_check(), "roofline": roofline(),
            "variant_kernels": variant_kernels(), "tn8": tn8(), "ab": ab(), "tn7_t4": tn7(T4), "tn7_rtx": tn7(RTX),
            "tn6_t4": tn6(T4), "tn6_rtx": tn6(RTX), "c2": c2(), "rules": rules()}


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    out = ROOT / "docs" / "slide_cuoi_ky" / "so_lieu.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_data(), indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"→ {out}")

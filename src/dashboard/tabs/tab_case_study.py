"""Trang Ca nghiên cứu: đi trọn vòng ① -> ⑥ trên 3 mô hình nòng cốt (T3.5)."""

import json
from pathlib import Path
from typing import Any, Dict

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None  # type: ignore[assignment]

try:
    import plotly.express as px
except ImportError:  # pragma: no cover
    px = None  # type: ignore[assignment]

try:
    import streamlit as st
except ImportError:  # pragma: no cover
    st = None  # type: ignore[assignment]

from src.analyzer.engine import DiagnosticEngine
from src.dashboard.layer_charts import make_roofline_chart
from src.dashboard.tabs.diagnostic_text import RULE_LABELS, STATUS_LABELS, translate_message
from src.dashboard.utils import load_all_run_summaries, page_header, show_chart

CASE_STUDIES: Dict[str, Dict[str, str]] = {
    "Ca A · ResNet-50": {
        "model": "resnet50",
        "question": "FP16 lẽ ra nhanh hơn, vì sao ở batch 1 lại chậm hơn FP32? Tensor Core có chạy không và layer 114% do đâu?",
    },
    "Ca B · YOLOv8n": {
        "model": "yolov8n",
        "question": "Pipeline thật từ đĩa tới NMS phí ở đâu? Đưa tiền xử lý và NMS lên GPU lấy lại được bao nhiêu?",
    },
    "Ca C · BERT-base": {
        "model": "bert_base",
        "question": "Ca đối chứng: mô hình Linear chiếm ~95% đã dùng tốt phần cứng thì CUDA Graphs / compile còn giúp gì không?",
    },
}


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _render_stage_1_model(results_dir: Path, model_id: str, device: str) -> None:
    st.subheader("① Mức Model (TN3 / TN8)")
    rows = [
        s for s in load_all_run_summaries(results_dir)
        if s.get("model") == model_id and s.get("device") == device
    ]
    if not rows:
        st.info("Chưa có `summary.json` TN8/TN3 cho mô hình này trên thiết bị đã chọn.")
        return
    cols = [
        c for c in (
            "experiment", "config", "variant", "p50_ms", "p99_ms", "throughput_fps",
            "gpu_idle_pct", "energy_j_per_sample", "validation_passed", "output_match",
        )
        if any(c in r for r in rows)
    ]
    st.dataframe(pd.DataFrame(rows)[cols], width="stretch", hide_index=True)


def _render_stage_2_layer(results_dir: Path, model_id: str, device: str) -> None:
    st.subheader("② Mức Layer & Kernel (Roofline · T1.3 / T1.5 / T1.6)")
    cal = _load_json(results_dir / device / "hw_calibration.json") or None
    roof_files = sorted((results_dir / device / model_id).glob("*/*/roofline.csv"))
    sum_files = sorted((results_dir / device / model_id).glob("*/*/layers_summary.csv"))
    files = roof_files or sum_files
    if files:
        chosen = st.selectbox(
            "Cấu hình layer / Roofline", files,
            format_func=lambda p: f"{p.parent.relative_to(results_dir)} ({p.name})",
            key=f"cs_layer_{model_id}_{device}",
        )
        df = pd.read_csv(chosen)
        prec = str(df["precision"].iloc[0]) if "precision" in df.columns else (
            "fp16" if "fp16" in str(chosen).lower() else "fp32"
        )
        hw = _load_json(chosen.with_name("layer_meta.json")).get("hardware") or {
            "name": cal.get("device_name", device) if cal else device
        }
        fig = make_roofline_chart(df, hw, precision=prec, hw_calibration=cal)
        if fig is not None:
            show_chart(fig, key=f"cs_roof_{model_id}_{device}")
    else:
        st.info("Chưa có `roofline.csv` hoặc `layers_summary.csv` trên thiết bị này.")

    vk_csv = results_dir / device / "tv1_variant_kernels.csv"
    if vk_csv.exists():
        vk_df = pd.read_csv(vk_csv)
        sub = vk_df[vk_df["model"] == model_id]
        if not sub.empty:
            st.caption("T1.6 · Phân nhóm kernel trước → sau tối ưu")
            cols = [
                c for c in (
                    "batch_size", "precision", "variant", "kernels_per_step",
                    "tensor_core_pct", "layout_pct", "elementwise_pct", "sm_clock_mhz",
                )
                if c in sub.columns
            ]
            st.dataframe(sub[cols], width="stretch", hide_index=True)


def _render_stage_3_5_6_phase_and_ab(results_dir: Path, model_id: str, device: str) -> None:
    st.subheader("③ Đường đi dữ liệu / Giai đoạn & ⑤–⑥ Trước → Sau (A/B)")
    dp_reports = sorted((results_dir / device / model_id / "TN7").glob("*_datapath/datapath_report.json"))
    if dp_reports:
        rep_path = st.selectbox(
            "Lượt đo đường đi dữ liệu (T3.2)", dp_reports,
            format_func=lambda p: p.parent.name, key=f"cs_dp_{model_id}_{device}",
        )
        rep = _load_json(rep_path)
        stages = rep.get("stage_summaries_ms", {})
        if stages and px is not None:
            rows = [
                {"Biến thể": var, "Chặng": stg, "Thời gian (ms)": val}
                for var, stg_map in stages.items() for stg, val in stg_map.items()
            ]
            fig = px.bar(
                pd.DataFrame(rows), x="Biến thể", y="Thời gian (ms)", color="Chặng",
                title=f"Phân rã 6 chặng · {rep_path.parent.name}", barmode="stack",
            )
            show_chart(fig, key=f"cs_dp_bar_{model_id}_{device}")
        ab_rows = []
        for name, key in (("pinned_async vs baseline", "ab_pinned_vs_baseline"),
                          ("gpu_pipeline vs baseline", "ab_gpu_pipeline_vs_baseline")):
            ab = rep.get(key, {})
            if ab:
                ab_rows.append({
                    "So sánh": name, "Speedup": f"{ab.get('speedup', 1.0):.2f}x",
                    "Chênh lệch P50 (ms)": ab.get("median_diff_ms"),
                    "CI 95% (ms)": f"[{ab.get('ci_low_ms')}, {ab.get('ci_high_ms')}]",
                    "Nhanh hơn có ý nghĩa": "✅" if ab.get("statistically_faster") else "❌",
                })
        if ab_rows:
            st.dataframe(pd.DataFrame(ab_rows), width="stretch", hide_index=True)

    tn6_reports = sorted((results_dir / device / model_id / "TN6").glob("*_tn6_v2/tn6_v2_report.json"))
    if tn6_reports:
        rep = _load_json(tn6_reports[0])
        comps = rep.get("comparisons", {})
        if comps:
            t_rows = [
                {
                    "Biến thể": lbl,
                    "Optimizer (ms)": c["optimizer"].get("median_b_ms"),
                    "Optimizer Speedup": f"{c['optimizer'].get('speedup', 1.0):.2f}x",
                    "Cả bước (ms)": c["step"].get("median_b_ms"),
                    "Step CI 95% (ms)": f"[{c['step'].get('ci_low_ms')}, {c['step'].get('ci_high_ms')}]",
                    "Peak VRAM (MB)": c.get("peak_vram_mb"),
                }
                for lbl, c in comps.items()
            ]
            st.caption("TN6 bản 2 · Optimizer & Mixed Precision (T3.3)")
            st.dataframe(pd.DataFrame(t_rows), width="stretch", hide_index=True)

    if not dp_reports and not tn6_reports:
        st.info("Chưa có báo cáo A/B đường đi dữ liệu hoặc TN6 bản 2 cho ca này.")


def _render_stage_4_diagnostics(results_dir: Path, model_id: str, device: str) -> None:
    st.subheader("④ Chẩn đoán tự động (24 luật · gồm RH-01…RH-05)")
    run_dirs = sorted(p for p in (results_dir / device / model_id).glob("*/*") if p.is_dir())
    if not run_dirs:
        st.info("Chưa có lượt đo để chẩn đoán.")
        return
    chosen = st.selectbox(
        "Lượt đo chẩn đoán", run_dirs,
        format_func=lambda p: str(p.relative_to(results_dir)),
        key=f"cs_diag_{model_id}_{device}",
    )
    res = DiagnosticEngine().evaluate_directory(chosen)
    hits = [r for r in res if r.status.value in ("WARN", "FAIL") or r.rule_id.startswith("RH-")]
    shown = [r for r in hits if r.status.value != "SKIPPED"]
    if not shown:
        st.success("Không có cảnh báo/lỗi trên lượt đo này.")
        return
    for r in shown:
        msg = f"**{r.rule_id} · {RULE_LABELS.get(r.rule_id, r.title)} ({STATUS_LABELS[r.status.value]})**: {translate_message(r.message)}"
        if r.status.value == "PASS":
            st.success(msg)
        else:
            st.warning(f"{msg}\n\n*Đề xuất:* {r.recommendation}")


def render(results_dir: Path) -> None:
    """Hiển thị trang Ca nghiên cứu kết nối trọn vòng ① -> ⑥."""
    if st is None or pd is None:
        return
    page_header("Ca nghiên cứu", "phase")
    st.caption("Đi trọn vòng khép kín Model → Layer/Kernel → Giai đoạn → Chẩn đoán → Tối ưu → Trước/Sau.")

    col1, col2 = st.columns(2)
    case_name = col1.selectbox("Chọn ca nghiên cứu", list(CASE_STUDIES.keys()))
    devices = (
        sorted(p.name for p in results_dir.iterdir() if p.is_dir() and p.name != "analysis")
        if results_dir.exists() else ["colab_t4"]
    )
    default_dev = devices.index("rtx4060_laptop") if "rtx4060_laptop" in devices else (
        devices.index("colab_t4") if "colab_t4" in devices else 0
    )
    device = col2.selectbox("Thiết bị", devices or ["colab_t4"], index=default_dev)

    case_info = CASE_STUDIES[case_name]
    st.info(f"**Câu hỏi của ca:** {case_info['question']}")
    model_id = case_info["model"]

    _render_stage_1_model(results_dir, model_id, device)
    _render_stage_2_layer(results_dir, model_id, device)
    _render_stage_3_5_6_phase_and_ab(results_dir, model_id, device)
    _render_stage_4_diagnostics(results_dir, model_id, device)

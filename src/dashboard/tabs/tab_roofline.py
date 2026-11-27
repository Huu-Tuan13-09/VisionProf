"""Tab 4: Roofline model efficiency analysis (supports TV1 roofline.csv & layers.csv)."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.dashboard.layer_charts import make_roofline_chart
from src.dashboard.utils import page_header, show_chart

try:
    import pandas as pd
    import streamlit as st
    from src.layer.hw_specs import calculate_roofline_efficiency
except ImportError:
    pass


def _detect_device(path_str: str) -> str:
    for dev in ("rtx4060_laptop", "colab_t4", "cpu_laptop", "colab_cpu"):
        if dev in path_str:
            return dev
    return "colab_cpu"


def _load_calibration(run_dir: Path, results_dir: Path, device: str) -> Optional[Dict[str, Any]]:
    for cal_cand in (run_dir / "hw_calibration.json", results_dir / device / "hw_calibration.json"):
        if cal_cand.exists():
            try:
                return json.loads(cal_cand.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
    return None


def render(results_dir: Path) -> None:
    """Render Tab 4: Roofline hardware efficiency evaluation."""
    page_header("Roofline", "layer")
    st.caption("Hiệu suất tính toán so với đỉnh phần cứng đo thật.")

    candidates = sorted(
        list(results_dir.glob("**/roofline.csv")) + list(results_dir.glob("**/layers.csv"))
    )
    if not candidates:
        st.info("Cần dữ liệu `roofline.csv` hoặc `layers.csv` để tính toán Roofline.")
        return

    preferred = results_dir / "rtx4060_laptop/resnet50/TN8/bs1_fp16_eager/roofline.csv"
    default_index = candidates.index(preferred) if preferred in candidates else 0
    selected_file = st.selectbox(
        "Chọn lượt đo", candidates, index=default_index,
        format_func=lambda p: f"{p.parent.relative_to(results_dir)} ({p.name})",
    )
    if not selected_file or selected_file.stat().st_size == 0:
        st.warning("File dữ liệu Roofline rỗng.")
        return

    df = pd.read_csv(selected_file)
    if df.empty or "time_ms" not in df.columns:
        st.warning("Dữ liệu layer rỗng hoặc không có cột time_ms.")
        return

    device = _detect_device(str(selected_file))
    cal_data = _load_calibration(selected_file.parent, results_dir, device)

    if selected_file.name == "roofline.csv":
        precision = str(df["precision"].iloc[0]) if "precision" in df.columns else "fp32"
        hw_info = {"name": cal_data.get("device_name", device) if cal_data else device}
        avg_flops = float(df["flops"].sum()) / 1e9 if "flops" in df.columns else 0.0
        avg_time_ms = float(df["time_ms"].sum())
        max_eff = float(df["efficiency_pct"].max()) if "efficiency_pct" in df.columns else 0.0
        col1, col2, col3 = st.columns(3)
        col1.metric("GFLOPs danh nghĩa", f"{avg_flops:.2f} GFLOPs")
        col2.metric("Tổng thời gian layer", f"{avg_time_ms:.2f} ms")
        col3.metric("Đỉnh hiệu suất layer", f"{max_eff:.1f}%")
        fig = make_roofline_chart(df, hw_info, precision=precision, hw_calibration=cal_data)
        if fig is not None:
            show_chart(fig, key="roofline_detail")
        return

    num_iters = max(1, int(df["iteration"].nunique())) if "iteration" in df.columns else 1
    avg_flops = (df["flops"].sum() / num_iters) / 1e9 if "flops" in df.columns else 0.0
    avg_time_ms = df["time_ms"].sum() / num_iters
    eff_pct = calculate_roofline_efficiency(avg_flops, avg_time_ms, device)

    col1, col2, col3 = st.columns(3)
    col1.metric("GFLOPs / iteration", f"{avg_flops:.2f} GFLOPs")
    col2.metric("Thời gian layer / pass", f"{avg_time_ms:.2f} ms")
    col3.metric("Hiệu suất so với đỉnh", f"{eff_pct:.2f}%")

    summary_path = selected_file.with_name("layers_summary.csv")
    meta_path = selected_file.with_name("layer_meta.json")
    if summary_path.exists() and meta_path.exists():
        summary = pd.read_csv(summary_path)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("hardware"):
            precision = meta.get("precision", "fp16" if "fp16" in str(selected_file).lower() else "fp32")
            fig = make_roofline_chart(summary, meta["hardware"], precision=precision, hw_calibration=cal_data)
            if fig is not None:
                show_chart(fig, key="roofline_detail")
    else:
        st.info("Lượt đo này chưa có layers_summary.csv hoặc layer_meta.json để vẽ đường Roofline.")

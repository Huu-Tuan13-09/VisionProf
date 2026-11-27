"""
tv1_roofline.py — T1.5: Roofline đúng mái, mỗi layer vượt trần phải có lý do
=============================================================================
Mỗi cấu hình (mô hình × batch × precision, biến thể eager):
  1. Trần đo thật của máy từ results/{máy}/hw_calibration.json (T1.2): mái FP32, TF32, FP16, DRAM, L2;
  2. LayerPlugin đo thời gian từng layer bằng CUDA Event; analyze_layers đếm FLOP danh nghĩa và byte;
  3. Mỗi layer đặt dưới đúng mái nó chạy (conv FP32 trên Ampere/Ada: TF32), rồi lấy lý do vượt trần
     từ kernel thật (kernels.csv.gz của T1.3, cùng thư mục) và cỡ L2.

Ghi vào results/{máy}/{model}/TN8/bs{B}_{prec}_eager/:
  roofline.csv      1 dòng / (layer, lần gọi): AI, GFLOP/s, mái dùng, % hiệu suất, lý do vượt trần
  layer_meta.json   thêm khối "roofline": trần đã dùng, số lần gọi vượt trần theo lý do

Chạy:  python experiments/tv1_roofline.py              (3 ca × bs 1, 32 × FP32, FP16; ~3 phút trên RTX 4060)
       Colab T4: !python experiments/tv1_roofline.py   (sau hw_calibrate và tv1_kernel_map)
"""

from __future__ import annotations

import argparse
import gc
import json

import pandas as pd
import torch

from tv1_common import RESULTS_DIR, load_model
from tv1_kernel_map import CASE_MODELS, event_pass, warm_up

from src.layer.flops import analyze_layers
from src.layer.hw_calibration_io import spec_from_calibration
from src.layer.hw_env import default_hw_id
from src.layer.roof_reasons import explain_over_roof, roofline_summary
from src.layer.roofline import add_efficiency, current_tf32_flags

COLUMNS = [
    "layer_name", "call_index", "layer_type", "time_ms", "flops", "flops_basis", "bytes_in", "bytes_total",
    "arithmetic_intensity", "achieved_gflops", "achieved_gbs", "roof", "peak_gflops", "ridge_ai",
    "attainable_gflops", "efficiency_pct", "bound", "over_roof", "over_roof_reason", "reason_detail",
    "tensor_core_pct", "winograd_pct", "layout_pct", "kernels_per_call", "precision", "hw_id",
]


def run_one(name: str, bs: int, prec: str, hw: str, spec, args) -> dict:
    out = RESULTS_DIR / hw / name / "TN8" / f"bs{bs}_{prec}_eager"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "layer_meta.json"
    if not args.force and meta_path.exists() and (out / "roofline.csv").exists():  # Colab ngắt: chạy lại đúng lệnh, làm tiếp
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "roofline" in meta:
            return meta["roofline"]
    model, inputs = load_model(name, "cuda", bs, prec)
    warm_up(model, inputs, args.warmup, args.warmup_s)
    layers = event_pass(model, inputs, args.iters)
    analysis = analyze_layers(model, inputs)
    tf32 = current_tf32_flags()
    eff = add_efficiency(layers, analysis, spec, precision=prec, time_col="time_ms", tf32=tf32)
    kpath = out / "kernels.csv.gz"
    kernels = pd.read_csv(kpath) if kpath.exists() else None
    res = explain_over_roof(eff, spec, kernels)
    res[[c for c in COLUMNS if c in res.columns]].to_csv(out / "roofline.csv", index=False)

    summary = roofline_summary(res, spec)
    summary.update(tf32_flags=tf32, kernel_evidence=kpath.name if kernels is not None else None)
    meta_path = out / "layer_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta["roofline"] = summary
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    del model, inputs
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=CASE_MODELS)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32])
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16"])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--warmup-s", type=float, default=3.0, help="khởi động tối thiểu (giây)")
    ap.add_argument("--iters", type=int, default=30, help="số vòng đo CUDA Event")
    ap.add_argument("--force", action="store_true", help="đo lại cả cấu hình đã có kết quả")
    ap.add_argument("--hw-id", default=None, help="tên thư mục máy; mặc định đoán từ tên GPU")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("T1.5 cần GPU CUDA")
    hw = args.hw_id or default_hw_id("cuda")
    calib = RESULTS_DIR / hw / "hw_calibration.json"
    if not calib.exists():
        raise SystemExit(f"Chưa có {calib}: chạy trước `python -m src.layer.hw_calibrate --device cuda`")
    spec = spec_from_calibration(calib)
    if spec.supports_tf32() and spec.peak_gflops_tf32 is None:
        print(f"! {calib.name} chưa có mái TF32: đo lại với --force; conv FP32 sẽ để trống % hiệu suất")
    for name in args.models:
        for prec in args.precisions:
            for bs in args.batch_sizes:
                s = run_one(name, bs, prec, hw, spec, args)
                reasons = ", ".join(f"{k} {v}" for k, v in s["over_roof_reasons"].items()) or "—"
                print(f"{name:10s} bs{bs:<3d} {prec}  {s['n_calls']:4d} lần gọi, vượt trần {s['n_over_roof']:3d} "
                      f"({reasons}); chưa đo mái {s['n_roof_not_measured']}", flush=True)


if __name__ == "__main__":
    main()

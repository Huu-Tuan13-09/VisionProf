"""
tv1_kernel_map.py — T1.3: ánh xạ layer → kernel GPU ở biến thể eager
====================================================================
Mỗi cấu hình (mô hình × batch × precision) chạy 2 lượt riêng:
  1. LayerPlugin đo thời gian từng layer bằng CUDA Event (như TN1);
  2. torch.profiler ghi kernel, hook gắn record_function để biết kernel thuộc layer nào.
Rồi so tổng thời gian kernel của mỗi layer với thời gian CUDA Event của chính layer đó.

Ghi vào results/{máy}/{model}/TN8/bs{B}_{prec}_eager/:
  kernels.csv.gz       1 dòng / kernel / vòng (layer cha, tên, nhóm, bắt đầu, thời lượng)
  kernel_vs_event.csv  1 dòng / (layer, lần gọi): kernel_ms, event_ms, ratio, match
  layer_meta.json      thêm tensor_core_pct, layout_pct, group_pct, kernel_event_match, env
  trace_kernels.json   trace gốc để soát tay (không đưa lên git)

Chạy:  python experiments/tv1_kernel_map.py                       (3 ca × bs 1, 32 × FP32, FP16)
       python experiments/tv1_kernel_map.py --models resnet50 --batch-sizes 32 --precisions fp32
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import time

import pandas as pd
import torch

from tv1_common import RESULTS_DIR, load_model, run_model, sync

from src.layer.kernel_groups import unknown_names
from src.layer.kernel_map import compare_with_events, cpu_gpu_clock_ratio, match_stats, profile_kernels
from src.layer.kernel_trace import kernel_summary
from src.layer.plugin import LayerProfilerPlugin

CASE_MODELS = ["resnet50", "yolov8n", "bert_base"]


def gpu_hw_id() -> str:
    """Tên máy theo GPU thật (detect_hardware còn trả số T4 cho GPU lạ, xem T1.5)."""
    name = torch.cuda.get_device_name(0)
    if "T4" in name:
        return "colab_t4"
    if "4060" in name:
        return "rtx4060_laptop"
    return name.lower().replace(" ", "_")


def env_info() -> dict:
    return {
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    }


def other_gpu_processes() -> list:
    """PID tiến trình khác đang dùng GPU (chạy chung làm thời gian kernel dao động)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [int(x) for x in out.split() if x.isdigit() and int(x) != os.getpid()]


def warm_up(model, inputs, n_warmup: int, min_s: float) -> None:
    """Ít nhất n_warmup vòng và ít nhất min_s giây, để GPU lên xung nhịp ổn định."""
    t0, i = time.perf_counter(), 0
    with torch.no_grad():
        while i < n_warmup or time.perf_counter() - t0 < min_s:
            run_model(model, inputs)
            sync("cuda")
            i += 1


def event_pass(model, inputs, n_iter: int):
    with torch.no_grad():
        plugin = LayerProfilerPlugin()
        plugin.attach(model, "cuda")
        for i in range(n_iter):
            plugin.start(i)
            run_model(model, inputs)
            plugin.stop()
        df = plugin.to_dataframe()
        plugin.detach()
    return df


def run_one(name: str, bs: int, prec: str, hw: str, args) -> dict:
    out = RESULTS_DIR / hw / name / "TN8" / f"bs{bs}_{prec}_eager"
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "layer_meta.json"
    if not args.force and meta_path.exists() and (out / "kernels.csv.gz").exists():  # Colab ngắt: chạy lại đúng lệnh, làm tiếp
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "kernel_event_match" in meta:
            return meta
    model, inputs = load_model(name, "cuda", bs, prec)
    # Event đo trước và sau lượt ghi kernel: xung nhịp trôi trong lúc chạy thì median vẫn kẹp lượt kernel.
    warm_up(model, inputs, args.warmup, args.warmup_s)
    before = event_pass(model, inputs, args.iters // 2)
    kernels = profile_kernels(model, inputs, out / "trace_kernels.json", 0, args.active)
    after = event_pass(model, inputs, args.iters - args.iters // 2)
    layers = pd.concat([before, after], ignore_index=True)
    kernels.to_csv(out / "kernels.csv.gz", index=False)  # nhỏ hơn ~15 lần; pd.read_csv đọc thẳng
    cmp = compare_with_events(kernels, layers)
    cmp.to_csv(out / "kernel_vs_event.csv", index=False)

    meta_path = out / "layer_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta.update(kernel_summary(kernels))
    # Trace dùng đồng hồ CPU, Event dùng đồng hồ GPU: đồng hồ WSL lệch thì chia lại cho tỉ lệ đo được.
    clk = cpu_gpu_clock_ratio()
    fixed = compare_with_events(kernels.assign(dur_us=kernels["dur_us"] / clk), layers)
    meta["kernel_event_match"] = {
        "tolerance_pct": 10, "min_event_ms": args.min_event_ms, "cpu_gpu_clock_ratio": clk,
        "all_calls": match_stats(cmp), "calls_ge_min": match_stats(cmp, args.min_event_ms),
        "clock_corrected_ge_min": match_stats(fixed, args.min_event_ms),
    }
    meta["unclassified_kernels"] = unknown_names(kernels["kernel_name"])
    meta["env"] = env_info()
    meta["other_gpu_processes"] = other_gpu_processes()
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    del model, inputs
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=CASE_MODELS)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32])
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16"])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--warmup-s", type=float, default=3.0, help="khởi động tối thiểu (giây)")
    ap.add_argument("--iters", type=int, default=30, help="số vòng đo CUDA Event")
    ap.add_argument("--active", type=int, default=10, help="số vòng ghi kernel")
    ap.add_argument("--min-event-ms", type=float, default=0.25,
                    help="ngưỡng sàn CUDA Event; layer ngắn hơn được báo riêng (WSL ~0,25 ms)")
    ap.add_argument("--force", action="store_true", help="đo lại cả cấu hình đã có kết quả")
    ap.add_argument("--hw-id", default=None, help="tên thư mục máy; mặc định đoán từ tên GPU")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("T1.3 cần GPU CUDA")
    hw = args.hw_id or gpu_hw_id()
    for name in args.models:
        for prec in args.precisions:
            for bs in args.batch_sizes:
                m = run_one(name, bs, prec, hw, args)
                ge, fx = m["kernel_event_match"]["calls_ge_min"], m["kernel_event_match"]["clock_corrected_ge_min"]
                pct = lambda v: "—" if v is None else f"{v:5.1f}%"
                print(f"{name:10s} bs{bs:<3d} {prec}  tensor_core {m['tensor_core_pct']:5.1f}%  "
                      f"layout {m['layout_pct']:4.1f}%  khớp ±10% (≥ ngưỡng, {ge['n_calls']} lần gọi): "
                      f"{pct(ge['match_time_pct'])} thời gian, sau chỉnh đồng hồ {pct(fx['match_time_pct'])}", flush=True)


if __name__ == "__main__":
    main()

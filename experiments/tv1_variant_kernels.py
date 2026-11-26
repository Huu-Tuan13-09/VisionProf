"""
tv1_variant_kernels.py — T1.6: kernel trước → sau tối ưu (vòng ⑥), phân nhóm theo kernel
========================================================================================
Mỗi cấu hình (mô hình × batch × precision) chạy từng biến thể, ghi kernel bằng torch.profiler và chỉ
phân nhóm **theo kernel** (CUDA Graph không chạy hook, compile gộp nhiều layer thành một kernel).
Ma trận theo TN8 rút gọn (kế hoạch mục 8): ResNet-50, YOLOv8n: eager, channels_last, cuda_graph, compile,
thêm cuda_graph+channels_last ở FP16 bs1; BERT-base: eager, cuda_graph, compile.

Biến thể dựng ngay trong file này (`build_step`) vì T2.2 (benchmark.py của Trí) chưa có. Khi T2.2 merge,
chạy lại với cách dựng của T2.2 để số kernel khớp đúng biến thể Trí đo thời gian.

Ghi vào results/{máy}/{model}/TN8/bs{B}_{prec}_{variant}/:
  variant_kernels.csv.gz 1 dòng / kernel / vòng (layer_name để trống: không gán về layer)
  variant_kernels.json   số kernel mỗi vòng, thời gian kernel, % theo nhóm, top-10 kernel, xung nhịp, env
  variant_trace.json     chỉ khi --keep-trace (không đưa lên git)
và bảng gộp results/{máy}/tv1_variant_kernels.csv (1 dòng / cấu hình × biến thể, cột d_* so với eager).
Tên file khác T1.3 (kernels.csv.gz, layer_meta.json) vì biến thể eager dùng chung thư mục bs{B}_{prec}_eager.
Cấu hình đã có variant_kernels.json thì bỏ qua (Colab ngắt: chạy lại đúng lệnh); --force để đo lại.

Chạy:  python experiments/tv1_variant_kernels.py                       (46 cấu hình trên RTX 4060)
       python experiments/tv1_variant_kernels.py --models resnet50 --batch-sizes 1 --precisions fp16
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time

import pandas as pd
import torch

from tv1_common import RESULTS_DIR, load_model, run_model
from tv1_kernel_map import CASE_MODELS, env_info, gpu_hw_id, other_gpu_processes

from src.layer.kernel_groups import GROUPS, unknown_names
from src.layer.kernel_map import profile_step_kernels
from src.layer.variant_kernels import before_after, top_kernels, variant_summary

CONV_VARIANTS = ["eager", "channels_last", "cuda_graph", "compile"]
NLP_VARIANTS = ["eager", "cuda_graph", "compile"]
ROW_KEYS = ["n_steps", "kernels_per_step", "kernel_ms_per_step", *[f"{g}_pct" for g in GROUPS], "sm_clock_mhz"]
EXTRA = {("fp16", 1): ["cuda_graph+channels_last"]}  # ca A, ca B (kế hoạch mục 8, ma trận TN8)


def variants_for(name: str, prec: str, bs: int) -> list:
    if name == "bert_base":
        return NLP_VARIANTS
    return CONV_VARIANTS + EXTRA.get((prec, bs), [])


def _channels_last(model, inputs):
    model = model.to(memory_format=torch.channels_last)
    if isinstance(inputs, torch.Tensor) and inputs.dim() == 4:
        inputs = inputs.contiguous(memory_format=torch.channels_last)
    return model, inputs


def _graph_step(model, inputs, n_warmup: int):
    """Capture one forward into a CUDA Graph (static input buffers); the step is a replay."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(max(3, n_warmup)):
            run_model(model, inputs)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_model(model, inputs)
    return graph.replay


def gpu_state() -> dict:
    """SM / memory clock, temperature, utilisation from nvidia-smi (outside every timed region)."""
    q = "clocks.sm,clocks.mem,temperature.gpu,utilization.gpu,power.draw"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout.strip().splitlines()[0]
        vals = [float(v) if v.strip().replace(".", "", 1).isdigit() else None for v in out.split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        return {}
    return dict(zip(["sm_clock_mhz", "mem_clock_mhz", "temp_c", "util_pct", "power_w"], vals))


def build_step(name: str, bs: int, prec: str, variant: str, n_warmup: int, warmup_s: float):
    """(step callable, seconds spent building it: compile / capture), warmed up for n_warmup steps and
    at least warmup_s seconds so the GPU clocks are up (15 steps of bs1 last ~50 ms: clocks still low)."""
    model, inputs = load_model(name, "cuda", bs, prec)
    if "channels_last" in variant:
        model, inputs = _channels_last(model, inputs)
    t0 = time.perf_counter()
    if variant == "compile":
        compiled = torch.compile(model)
        step = lambda: run_model(compiled, inputs)  # noqa: E731
        step()  # first call compiles
        torch.cuda.synchronize()
    elif variant.startswith("cuda_graph"):
        step = _graph_step(model, inputs, n_warmup)
    else:
        step = lambda: run_model(model, inputs)  # noqa: E731
    build_s = time.perf_counter() - t0
    t0, i = time.perf_counter(), 0
    while i < n_warmup or time.perf_counter() - t0 < warmup_s:
        step()
        torch.cuda.synchronize()
        i += 1
    return step, build_s, (model, inputs)


def run_one(name: str, bs: int, prec: str, variant: str, hw: str, args) -> dict:
    out = RESULTS_DIR / hw / name / "TN8" / f"bs{bs}_{prec}_{variant}"
    done = out / "variant_kernels.json"
    if done.exists() and not args.force:  # Colab ngắt giữa chừng: chạy lại đúng lệnh, làm tiếp phần thiếu
        meta = json.loads(done.read_text(encoding="utf-8"))
        return {k: meta.get(k) for k in ["model", "batch_size", "precision", "variant", *ROW_KEYS]}
    with torch.no_grad():
        step, build_s, keep = build_step(name, bs, prec, variant, args.warmup, args.warmup_s)
        before = gpu_state()
        trace = out / "variant_trace.json"
        for attempt in range(3):  # đồng hồ WSL nhảy lùi làm lệch mốc trace: lượt thiếu vòng thì đo lại
            kernels = profile_step_kernels(step, trace, args.active)
            if kernels["step"].nunique() == args.active:
                break
            print(f"! {out.name}: trace có {kernels['step'].nunique()}/{args.active} vòng, đo lại", flush=True)
        else:
            raise RuntimeError(f"{out.name}: 3 lần ghi trace đều thiếu vòng")
        after = gpu_state()
    kernels.to_csv(out / "variant_kernels.csv.gz", index=False)
    if not args.keep_trace:
        trace.unlink(missing_ok=True)
    row = {"model": name, "batch_size": bs, "precision": prec, "variant": variant, **variant_summary(kernels),
           "sm_clock_mhz": after.get("sm_clock_mhz")}
    meta = {**row, "build_s": round(build_s, 3), "gpu_before": before, "gpu_after": after,
            "top_kernels": top_kernels(kernels),
            "unclassified_kernels": unknown_names(kernels["kernel_name"]),
            "env": env_info(), "other_gpu_processes": other_gpu_processes()}
    (out / "variant_kernels.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    del step, keep
    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=CASE_MODELS)
    ap.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 32])
    ap.add_argument("--precisions", nargs="+", default=["fp32", "fp16"])
    ap.add_argument("--variants", nargs="+", default=None, help="mặc định theo ma trận TN8 rút gọn")
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--warmup-s", type=float, default=3.0, help="khởi động tối thiểu (giây), như T1.3")
    ap.add_argument("--force", action="store_true", help="đo lại cả cấu hình đã có variant_kernels.json")
    ap.add_argument("--keep-trace", action="store_true", help="giữ variant_trace.json để soát tay")
    ap.add_argument("--active", type=int, default=10, help="số vòng ghi kernel")
    ap.add_argument("--hw-id", default=None, help="tên thư mục máy; mặc định đoán từ tên GPU")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("T1.6 cần GPU CUDA")
    hw = args.hw_id or gpu_hw_id()
    rows = []
    for name in args.models:
        for prec in args.precisions:
            for bs in args.batch_sizes:
                for variant in args.variants or variants_for(name, prec, bs):
                    r = run_one(name, bs, prec, variant, hw, args)
                    rows.append(r)
                    print(f"{name:10s} bs{bs:<3d} {prec} {variant:25s} {r['kernels_per_step']:6.0f} kernel/vòng  "
                          f"{r['kernel_ms_per_step']:7.3f} ms  tensor_core {r['tensor_core_pct']:5.1f}%  "
                          f"layout {r['layout_pct']:4.1f}%  SM {r['sm_clock_mhz']} MHz", flush=True)
    new = pd.DataFrame(rows)
    path = RESULTS_DIR / hw / "tv1_variant_kernels.csv"
    if path.exists():  # chạy một phần ma trận: giữ các dòng cũ không chạy lại
        keys = ["model", "batch_size", "precision", "variant"]
        old = pd.read_csv(path)[list(new.columns)]
        old = old[~old.set_index(keys).index.isin(new.set_index(keys).index)]
        new = pd.concat([old, new], ignore_index=True)
    table = before_after(new)
    table.sort_values(["model", "precision", "batch_size", "variant"]).to_csv(path, index=False)
    print(f"→ {path}")


if __name__ == "__main__":
    main()

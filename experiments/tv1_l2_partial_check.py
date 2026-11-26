"""
tv1_l2_partial_check.py — T1.5: kiểm lý do `l2_input_partial` bằng thí nghiệm
==============================================================================
Ca chưa rõ ở T1.5: BN `layer2.0.downsample.1` của ResNet-50 bs32 FP32 đạt ~199 GB/s, vượt trần DRAM lý
thuyết, dù đầu vào 49 MB lớn hơn L2. Giả thuyết: conv ngay trước vừa ghi đầu vào, phần cuối (cỡ L2) còn
nằm trong L2, BN chỉ phải đọc phần còn lại từ DRAM.

Cách kiểm: cùng cặp conv 1x1 stride 2 → BN (đúng hình dạng của layer đó), đo BN bằng CUDA Event ở hai chế
độ, mỗi chế độ 15 vòng khởi động + 50 vòng đo, lặp 3 lần:
  - `l2_hot`:     BN chạy ngay sau conv (như trong mô hình);
  - `l2_flushed`: giữa conv và BN ghi một bộ đệm 4 × L2 để đẩy hết dữ liệu cũ khỏi L2.
Giả thuyết đúng khi bản `l2_flushed` rơi về mái DRAM đo bằng `copy_` (T1.2) còn bản `l2_hot` thì không.

Ghi results/{máy}/l2_partial_check.json.
Chạy:  python experiments/tv1_l2_partial_check.py     (~10 giây trên RTX 4060)
"""

from __future__ import annotations

import json
import statistics

import torch

from tv1_common import RESULTS_DIR

from src.layer.hw_env import default_hw_id

WARMUP, ITERS, REPEATS, BATCH = 15, 50, 3, 32


def _bn_ms(conv: torch.nn.Module, bn: torch.nn.Module, x: torch.Tensor, flush: torch.Tensor | None) -> float:
    """P50 of BN time (ms) right after the conv; with `flush`, L2 is overwritten in between."""
    times = []
    with torch.no_grad():
        for i in range(WARMUP + ITERS):
            y = conv(x)
            if flush is not None:
                flush.fill_(0.0)
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()  # GPU still busy with conv / flush: no launch gap inside the interval
            bn(y)
            stop.record()
            torch.cuda.synchronize()
            if i >= WARMUP:
                times.append(start.elapsed_time(stop))
    return float(statistics.median(times))


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("cần GPU CUDA")
    torch.backends.cudnn.benchmark = False
    l2 = int(getattr(torch.cuda.get_device_properties(0), "L2_cache_size", 0) or 32 * 2**20)
    conv = torch.nn.Conv2d(256, 512, 1, stride=2, bias=False).cuda().eval()  # ResNet-50 layer2.0.downsample.0
    bn = torch.nn.BatchNorm2d(512).cuda().eval()                              # layer2.0.downsample.1
    x = torch.randn(BATCH, 256, 56, 56, device="cuda")
    flush = torch.empty(4 * l2 // 4, device="cuda")
    bytes_in = BATCH * 512 * 28 * 28 * 4
    bytes_total = 2 * bytes_in + 4 * 512 * 4  # read input, write output, 4 BN vectors

    runs = []
    for _ in range(REPEATS):
        hot, flushed = _bn_ms(conv, bn, x, None), _bn_ms(conv, bn, x, flush)
        runs.append({"l2_hot_ms": hot, "l2_flushed_ms": flushed,
                     "l2_hot_gbs": bytes_total / hot / 1e6, "l2_flushed_gbs": bytes_total / flushed / 1e6})
    hw_id = default_hw_id("cuda")
    calib = RESULTS_DIR / hw_id / "hw_calibration.json"
    copy_gbs = json.loads(calib.read_text())["bandwidth"]["dram_gbs"] if calib.exists() else None
    out = {
        "hw_id": hw_id, "device_name": torch.cuda.get_device_name(0), "torch": torch.__version__,
        "case": "resnet50 bs32 fp32 layer2.0.downsample.1 (BatchNorm2d after 1x1 stride-2 conv)",
        "bytes_in": bytes_in, "bytes_total": bytes_total, "l2_bytes": l2, "flush_bytes": flush.numel() * 4,
        "warmup": WARMUP, "iters": ITERS, "dram_copy_gbs": copy_gbs, "runs": runs,
        "l2_hot_gbs_p50": statistics.median(r["l2_hot_gbs"] for r in runs),
        "l2_flushed_gbs_p50": statistics.median(r["l2_flushed_gbs"] for r in runs),
    }
    path = RESULTS_DIR / hw_id / "l2_partial_check.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"L2 nóng {out['l2_hot_gbs_p50']:.0f} GB/s | L2 đã xóa {out['l2_flushed_gbs_p50']:.0f} GB/s | "
          f"mái copy_ {copy_gbs} GB/s → {path}")


if __name__ == "__main__":
    main()

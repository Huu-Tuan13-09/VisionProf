"""Trang 20–22 · Trí: ca C BERT đối chứng, hòa vốn biên dịch và năng lượng, bảng khuyến nghị vận hành (C2).
Phụ lục A1–A4 cho phần hỏi đáp."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from bieu_do import diverging_bars, fmt
from tra import MISSING, hot, num, t8

LAB = {"eager": "Chạy thường", "channels_last": "channels_last", "cuda_graph": "CUDA Graph", "compile": "torch.compile",
       "cuda_graph+channels_last": "Graph + channels_last"}
MIN_GAIN = 0.03  # compile nhanh hơn dưới 3% thì coi là trong nhiễu đo giữa các phiên
CACHE_S = 0.5  # thời gian dựng dưới 0,5 s là trúng bộ đệm compile của lượt trước, không phải dựng nguội
NAME = {"resnet50": "ResNet-50", "yolov8n": "YOLOv8n", "bert_base": "BERT-base"}


def breakeven(D: Dict[str, Any], m: str, bs: int, prec: str) -> Optional[float]:
    """Số lần gọi để compile hoàn vốn = thời gian biên dịch ÷ (ms eager − ms compile)."""
    e, c, s = (t8(D, m, bs, prec, "eager", "p50_ms"), t8(D, m, bs, prec, "compile", "p50_ms"), t8(D, m, bs, prec, "compile", "compile_s"))
    if not (e and c and s) or c > e * (1 - MIN_GAIN):
        return None
    return s * 1000 / (e - c)


def mj(D: Dict[str, Any], m: str, bs: int, prec: str, v: str) -> str:
    """mJ/ảnh; compile gấp > 3 lần chạy thường là đo lẫn lúc biên dịch lại (lỗi đã báo Trí): ghi rõ thay vì in số sai."""
    j, e = t8(D, m, bs, prec, v, "energy_j_per_sample"), t8(D, m, bs, prec, "eager", "energy_j_per_sample")
    bad = j is not None and (j > 5 or (v == "compile" and e and j > 3 * e))
    return MISSING if j is None else ('<span class="no">lỗi đo†</span>' if bad else fmt(j * 1000, 0))


def _ms(D: Dict[str, Any], m: str, bs: int, prec: str, v: str) -> str:
    """P50 kèm ‡ khi lượt đó bị hạ xung thật vì nhiệt."""
    p = t8(D, m, bs, prec, v, "p50_ms")
    return "–" if p is None else fmt(p, 2) + ("‡" if hot(D, m, bs, prec, v) else "")


def _bert(D: Dict[str, Any], S: Callable[..., str]) -> str:
    trs = ""
    for prec in ("fp32", "fp16"):
        for bs in (1, 16):
            cells = "".join(f'<td class="n">{_ms(D, "bert_base", bs, prec, v)}</td>' for v in ("eager", "cuda_graph", "compile"))
            trs += (f'<tr><td>{prec.upper()} · batch {bs}</td>{cells}'
                    f'<td class="n">{fmt(t8(D, "bert_base", bs, prec, "eager", "gpu_idle_pct") or 0, 0) + "%" if t8(D, "bert_base", bs, prec, "eager", "gpu_idle_pct") is not None else "–"}</td></tr>')
    tc = (D["kernel_mix"].get("bert_base/bs1_fp16_eager") or {}).get("group_pct", {}).get("tensor_core")
    e1, g1 = t8(D, "bert_base", 1, "fp16", "eager", "p50_ms"), t8(D, "bert_base", 1, "fp16", "cuda_graph", "p50_ms")
    e16, c16 = t8(D, "bert_base", 16, "fp16", "eager", "p50_ms"), t8(D, "bert_base", 16, "fp16", "compile", "p50_ms")
    e32 = t8(D, "bert_base", 1, "fp32", "eager", "p50_ms")
    title = (f"Ca C đối chứng: BERT đã dùng {fmt(tc, 0)}% Tensor Core, chỉ còn phí ở batch 1 và CUDA Graph lấy lại {fmt(e1 / g1, 1)} lần"
             if tc and e1 and g1 else "Ca C đối chứng: BERT đã dùng tốt Tensor Core")
    pts = (f'<li><b>Batch 1:</b> FP16 chạy thường {num(e1, 2)} ms, chậm hơn FP32 ({num(e32, 2)} ms), giống nghịch lý ca A: GPU chờ '
           f'{num(t8(D, "bert_base", 1, "fp16", "eager", "gpu_idle_pct"), 0, "%")}</li>'
           f'<li><b>CUDA Graph</b> gửi cả vòng một lần: {num(e1, 2)} → {num(g1, 2)} ms</li>'
           f'<li><b>Batch 16:</b> GPU đã bận, compile {num(c16, 2)} ms so với {num(e16, 2)} ms chạy thường: hết chỗ để lấy lại</li>')
    return S("tri", title, step=5, ca="Ca C", kick="Ca C · BERT-base · SST-2, độ dài 128",
             body='<div class="grid2 wide"><table class="t"><tr><th>Cấu hình</th><th class="n">Thường (ms)</th><th class="n">CUDA Graph</th>'
                  f'<th class="n">compile</th><th class="n">GPU chờ</th></tr>{trs}</table><ul class="pts">{pts}</ul></div>',
             src="TN8 trên RTX 4060; dự đoán trùng 100% bản FP32 trên 872 câu SST-2. ‡ Lượt bị hạ xung vì nhiệt (cờ NVML 32/64), "
                 "số chỉ để tham khảo.")


def _compile(D: Dict[str, Any], S: Callable[..., str]) -> str:
    rows, cold, good = [], [], []
    for m in ("resnet50", "yolov8n", "bert_base"):
        for bs in ((1, 32) if m != "bert_base" else (1, 16)):
            for prec in ("fp32", "fp16"):
                cs = t8(D, m, bs, prec, "compile", "compile_s")
                e, c = t8(D, m, bs, prec, "eager", "p50_ms"), t8(D, m, bs, prec, "compile", "p50_ms")
                if cs is None or not (e and c) or hot(D, m, bs, prec, "eager") or hot(D, m, bs, prec, "compile"):
                    continue
                gain, be = (e - c) / e * 100, breakeven(D, m, bs, prec)
                lab = f"{NAME[m].split('-')[0]} bs{bs} {prec.upper()}"
                note = (f"hòa vốn sau {fmt(be, 0)} lần gọi" if be else f"dựng {fmt(cs, 1)} s" if cs >= CACHE_S else "trúng bộ đệm*")
                rows.append((lab, gain, note))
                cold.append(cs if cs >= CACHE_S else 0)
                if be:
                    good.append(lab)
    title = (f"torch.compile dựng mất tới {fmt(max(cold), 0)} giây và chỉ có lợi ở {len(good)}/{len(rows)} cấu hình"
             if cold else "torch.compile: thời gian dựng và điểm hòa vốn")
    return S("tri", title, step=5, kick="Vận hành · T2.6 điểm hòa vốn biên dịch",
             body=f'<div class="fig">{diverging_bars(rows, unit="%", w=1180, row_h=28, label_w=240)}</div>',
             src="Thanh: P50 compile nhanh hơn chạy thường bao nhiêu %. Hòa vốn = thời gian dựng ÷ (P50 thường − P50 compile). "
                 "Dưới 3% coi là nhiễu (ms giữa các phiên lệch tới 40%). * Dùng lại bộ đệm compile của lượt trước. Bỏ lượt hạ xung vì nhiệt.")


def _c2(D: Dict[str, Any], S: Callable[..., str]) -> str:
    def var(x: str) -> str:
        prec, _, v = (x or "").partition("_")
        return f'{LAB.get(v, v)} · {prec.upper()}' if v else "–"
    trs = ""
    for r in (r for r in D["c2"] if r.get("device") == "rtx4060_laptop"):
        fp32 = r["baseline_config"] == "fp32_eager"
        sp = f'{fmt(float(r["speedup_vs_fp32_eager"]), 1)}×' if fp32 else '<span class="mut">–‡</span>'
        be = r["break_even_calls"]
        trs += (f'<tr><td>{NAME.get(r["model"], r["model"])}</td><td class="n">{r["batch_size"]}</td><td>{var(r["recommended_variant"])}</td>'
                f'<td class="n">{fmt(float(r["recommended_p50_ms"]), 2)}</td><td class="n">{sp}</td>'
                f'<td class="n">{be if be.isdigit() else "–"}</td></tr>')
    return S("tri", "Bảng khuyến nghị: batch 1 chọn CUDA Graph, batch lớn chỉ cần FP16 (thêm channels_last ở batch 32)", step=6,
             kick="C2 · tổng hợp TN8 trên RTX 4060",
             body=('<table class="t"><tr><th>Mô hình</th><th class="n">Batch</th><th>Nhanh nhất</th><th class="n">P50 (ms)</th>'
                   f'<th class="n">So với FP32 thường</th><th class="n">Hòa vốn (lần gọi)</th></tr>{trs}</table>') if trs else MISSING,
             src="scripts/build_c2.py của Trí; cấu hình nhanh nhất cũng là cấu hình ít điện nhất ở cả 9 dòng, và giữ nguyên dự đoán so với FP32. Lượt chỉ có cờ NVML 1 (GPU rảnh) "
                 "hay 4 (trần công suất laptop) vẫn tính. ‡ FP32 của BERT batch 8, 16 bị hạ xung vì nhiệt nên chưa so. "
                 "Colab T4 (Tuân chạy, tính lại khớp): batch 1 cũng chọn Graph + channels_last FP16, ResNet-50 2,2×, YOLOv8n 2,0×; "
                 "batch lớn trên T4 chạm trần 70 W, xung tụt 735–1545 MHz nên bị loại, chưa có khuyến nghị.")


def build(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    return [_bert(D, S), _compile(D, S), _c2(D, S)]


def build_appendix(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    h = D["hw"]
    out = [S("quan", "Phụ lục A1 · Đo trần: cách đo và vì sao tin được", kick="Hỏi đáp",
             body='<ul class="pts"><li>GEMM vuông 4096, FP32 tắt TF32; GFLOP/s = 2n³ ÷ P50. TF32 và FP16 đo riêng</li>'
                  '<li>Băng thông: <code>dst.copy_(src)</code> 256 KB → 1 GB, bước ×√2; byte = đọc + ghi; cỡ nhỏ chạy trong CUDA Graph để CPU không làm GPU chờ</li>'
                  f'<li>DRAM {fmt(h["dram_gbs"], 0)} GB/s = 88% lý thuyết ở 6001 MHz; độ lệch giữa 3 lượt 0,09%</li>'
                  '<li>Mỗi lượt ghi xung SM, xung bộ nhớ, nhiệt, cờ hạ xung (NVML) và GPU có bị chương trình khác dùng chung không</li></ul>')]
    out.append(S("quan", "Phụ lục A2 · Hạn chế của phép đo, đã biết và đã xử lý", kick="Hỏi đáp",
                 body='<table class="t"><tr><th>Hạn chế</th><th>Ảnh hưởng</th><th>Cách xử lý</th></tr>'
                      '<tr><td>Hook layer không chạy trong CUDA Graph; compile gộp layer</td><td>Không phân rã theo layer ở biến thể tối ưu</td><td>Phân nhóm theo kernel (T1.6)</td></tr>'
                      '<tr><td>Đồng hồ WSL2 nhanh 9% so với GPU</td><td>Mốc của torch.profiler dài thêm</td><td>Thời gian lấy bằng CUDA Event; ghi tỉ lệ đồng hồ</td></tr>'
                      '<tr><td>GPU laptop chạm trần công suất, xung 1350–2520 MHz</td><td>ms giữa các phiên lệch tới 40%</td><td>A/B xen kẽ trong cùng phiên, ghi xung mỗi lượt</td></tr>'
                      '<tr><td>Sàn CUDA Event ~225 µs trên WSL2</td><td>Layer ngắn hơn sàn không tin được</td><td>Chỉ so kernel với Event ở layer dài hơn sàn</td></tr>'
                      '<tr><td>Trace Kineto đôi khi hỏng khi đồng hồ nhảy lùi</td><td>Mất vòng trong trace</td><td>Tự sửa khi đọc, đo lại vòng thiếu</td></tr></table>'))
    for k, m in enumerate(("resnet50", "yolov8n", "bert_base")):
        cols = []
        for prec in ("fp32", "fp16"):
            trs = ""
            for bs in ((1, 32) if m != "bert_base" else (1, 16)):
                for v in LAB:
                    p = t8(D, m, bs, prec, v, "p50_ms")
                    if p:
                        trs += (f'<tr><td>bs{bs} · {LAB[v]}</td><td class="n">{fmt(p, 2)}</td>'
                                f'<td class="n">{num(t8(D, m, bs, prec, v, "gpu_idle_pct"), 0, "%")}</td>'
                                f'<td class="n">{mj(D, m, bs, prec, v)}</td></tr>')
            cols.append(f'<table class="t"><tr><th>{prec.upper()}</th><th class="n">P50 ms</th><th class="n">GPU chờ</th>'
                        f'<th class="n">mJ/ảnh</th></tr>{trs}</table>')
        out.append(S("tri", f"Phụ lục A{3 + k} · TN8 {NAME[m]} trên RTX 4060", kick="Hỏi đáp",
                     body=f'<div class="grid2 even">{"".join(cols)}</div>',
                     src="Lượt đo sạch 50 vòng; GPU chờ từ trace riêng; năng lượng từ bộ đếm NVML tích lũy, đo ≥ 10 giây. "
                         "† compile biên dịch lại trong khung đo năng lượng, số J không dùng được."))
    return out

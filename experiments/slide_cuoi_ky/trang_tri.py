"""Trang 7–9 · Trí: ca C BERT đối chứng (thẻ số), hòa vốn biên dịch, bảng khuyến nghị vận hành (C2).
Phụ lục (đánh số ở dung.py): đo trần, hạn chế, bảng TN8 ba mô hình."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from bieu_do import cell_bar, diverging_bars, fmt
from tra import MISSING, hot, num, speed, t8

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


def _bert(D: Dict[str, Any], S: Callable[..., str]) -> str:
    tc = (D["kernel_mix"].get("bert_base/bs1_fp16_eager") or {}).get("group_pct", {}).get("tensor_core")
    e1, g1 = t8(D, "bert_base", 1, "fp16", "eager", "p50_ms"), t8(D, "bert_base", 1, "fp16", "cuda_graph", "p50_ms")
    e16, c16 = t8(D, "bert_base", 16, "fp16", "eager", "p50_ms"), t8(D, "bert_base", 16, "fp16", "compile", "p50_ms")
    e32 = t8(D, "bert_base", 1, "fp32", "eager", "p50_ms")
    idle = t8(D, "bert_base", 1, "fp16", "eager", "gpu_idle_pct")
    cg_ab, p_ab = D["ab"].get("bert_base_bs1_fp16_eager_vs_cg"), D["ab"].get("bert_base_bs1_eager_fp32_vs_fp16")
    cg_src = "FP16, TN8"
    if cg_ab:  # A/B xen kẽ cùng phiên: TN8 đo riêng từng cấu hình ra 10,59 → 2,15 ms (4,9×), lượt chạy thường chậm bất thường
        e1, g1, cg_src = cg_ab["baseline_ms"], cg_ab["treatment_ms"], f"A/B xen kẽ, nhanh {speed(cg_ab['baseline_ms'], cg_ab['treatment_ms'])}"
    paradox = (f'Batch 1 FP16 không nhanh hơn FP32 ({num(p_ab["treatment_ms"], 2)} so với {num(p_ab["baseline_ms"], 2)} ms, '
               'khoảng tin cậy A/B chứa 0), giống ca A' if p_ab and not p_ab["faster"] else
               f'Batch 1 FP16 chậm hơn FP32 ({num(e1, 2)} so với {num(e32, 2)} ms), giống nghịch lý ở ca A')
    title = (f"BERT đã dùng {fmt(tc, 0)}% Tensor Core, chỉ còn phí ở batch 1"
             if tc and e1 and g1 else "Ca C đối chứng: BERT đã dùng tốt Tensor Core")
    kpis = ('<div class="kpis">'
            f'<div class="kpi"><span>Thời gian kernel trên Tensor Core</span><strong>{num(tc, 0, "%")}</strong><em></em></div>'
            f'<div class="kpi"><span>Batch 1: GPU chờ CPU</span><strong>{num(idle, 0, "%")}</strong><em></em></div>'
            f'<div class="kpi"><span>CUDA Graph, batch 1</span><strong>{num(e1, 2)} → {num(g1, 2)} ms</strong><em>{cg_src}</em></div>'
            f'<div class="kpi"><span>Batch 16: compile so với thường</span><strong>{num(c16, 1)} / {num(e16, 1)} ms</strong><em>hết chỗ lấy lại</em></div></div>')
    return S("tri", title, ca="Ca C", kick="Ca C · BERT-base · SST-2, độ dài 128",
             body=kpis + '<ul class="pts" style="margin-top:2cqw">'
                  f'<li>{paradox}</li>'
                  '</ul>',
             src="Đo trên RTX 4060; dự đoán trùng 100% bản FP32 trên 872 câu SST-2. Số batch 1 lấy từ A/B xen kẽ cùng phiên; "
                 "bảng TN8 ở phụ lục đo riêng từng cấu hình nên ms khác (chạy thường 10,59 ms).")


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
    title = (f"torch.compile dựng rất lâu nhưng chỉ có lợi ở {len(good)}/{len(rows)} cấu hình"
             if cold else "torch.compile: thời gian dựng và điểm hòa vốn")
    return S("tri", title, kick="Vận hành · điểm hòa vốn của biên dịch",
             body=f'<div class="fig">{diverging_bars(rows, unit="%", w=1180, row_h=22, label_w=240)}</div>',
             src="Thanh: P50 của torch.compile nhanh hơn chạy thường bao nhiêu %. Hòa vốn = thời gian dựng ÷ (P50 thường − P50 compile). "
                 "Dưới 3% là nhiễu. * Dùng lại bộ đệm compile của lượt trước.")


def _c2(D: Dict[str, Any], S: Callable[..., str]) -> str:
    rows = [r for r in D["c2"] if r.get("device") == "rtx4060_laptop"]
    one_prec = len({(r.get("recommended_variant") or "").partition("_")[0] for r in rows}) == 1  # cùng FP16 thì ghi một lần ở tiêu đề cột

    def var(x: str) -> str:
        prec, _, v = (x or "").partition("_")
        return (LAB.get(v, v) if one_prec else f'{LAB.get(v, v)} · {prec.upper()}') if v else "–"
    sps = [float(r["speedup_vs_fp32_eager"]) for r in rows if r["baseline_config"] == "fp32_eager"]
    trs, seen = "", set()
    for r in rows:
        span = sum(x["model"] == r["model"] for x in rows)  # tên mô hình ghi một lần cho cả nhóm dòng
        name = "" if r["model"] in seen else f'<td rowspan="{span}">{NAME.get(r["model"], r["model"])}</td>'
        seen.add(r["model"])
        fp32 = r["baseline_config"] == "fp32_eager"
        x = float(r["speedup_vs_fp32_eager"]) if fp32 else 0.0
        sp = f'{fmt(x, 1)}×{cell_bar(x, max(sps))}' if fp32 else '<span class="mut">–‡</span>'
        be = r["break_even_calls"]
        trs += (f'<tr>{name}<td class="n">{r["batch_size"]}</td><td>{var(r["recommended_variant"])}</td>'
                f'<td class="n">{fmt(float(r["recommended_p50_ms"]), 2)}</td><td class="n">{sp}</td>'
                f'<td class="n">{be if be.isdigit() else "–"}</td></tr>')
    prec = (rows[0]["recommended_variant"].partition("_")[0].upper() + " ") if rows and one_prec else ""
    return S("tri", "Batch 1 nên dùng CUDA Graph, còn batch lớn chỉ cần FP16",
             kick="Kết quả mức Model · RTX 4060",
             body=(f'<table class="t dense"><tr><th>Mô hình</th><th class="n">Batch</th><th>Nhanh nhất {prec}</th><th class="n">P50 (ms)</th>'
                   f'<th class="n">So với FP32 thường</th><th class="n">Hòa vốn (lần gọi)</th></tr>{trs}</table>') if trs else MISSING,
             src="Nhanh nhất cũng ít điện nhất ở cả 9 dòng, dự đoán giữ nguyên. ‡ BERT FP32 batch 8, 16 hạ xung vì nhiệt. "
                 "Colab T4 batch 1 cũng chọn Graph + channels_last FP16.")


def build(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    return [_bert(D, S), _compile(D, S), _c2(D, S)]


def build_appendix(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    h = D["hw"]
    out = [S("quan", "Đo trần: cách đo và vì sao tin được", kick="Hỏi đáp",
             body='<ul class="pts"><li>GEMM vuông 4096, FP32 tắt TF32; GFLOP/s = 2n³ ÷ P50. TF32 và FP16 đo riêng</li>'
                  '<li>Băng thông: <code>dst.copy_(src)</code> 256 KB → 1 GB, bước ×√2; byte = đọc + ghi; cỡ nhỏ chạy trong CUDA Graph để CPU không làm GPU chờ</li>'
                  f'<li>DRAM {fmt(h["dram_gbs"], 0)} GB/s = 88% lý thuyết ở 6001 MHz; độ lệch giữa 3 lượt 0,09%</li>'
                  '<li>Mỗi lượt ghi xung SM, xung bộ nhớ, nhiệt, cờ hạ xung (NVML) và GPU có bị chương trình khác dùng chung không</li></ul>')]
    out.append(S("quan", "Hạn chế của phép đo, đã biết và đã xử lý", kick="Hỏi đáp",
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
                        hot = any(r & 0x60 for r in t8(D, m, bs, prec, v, "throttle_reasons") or [])  # NVML: hạ xung vì nhiệt (SW 0x20, HW 0x40)
                        trs += (f'<tr><td>bs{bs} · {LAB[v]}</td><td class="n">{fmt(p, 2)}{"‡" if hot else ""}</td>'
                                f'<td class="n">{num(t8(D, m, bs, prec, v, "gpu_idle_pct"), 0, "%")}</td>'
                                f'<td class="n">{mj(D, m, bs, prec, v)}</td></tr>')
            cols.append(f'<table class="t"><tr><th>{prec.upper()}</th><th class="n">P50 ms</th><th class="n">GPU chờ</th>'
                        f'<th class="n">mJ/ảnh</th></tr>{trs}</table>')
        out.append(S("tri", f"TN8 {NAME[m]} trên RTX 4060", kick="Hỏi đáp",
                     body=f'<div class="grid2 even">{"".join(cols)}</div>',
                     src="Lượt đo sạch 50 vòng; GPU chờ từ trace riêng; năng lượng từ bộ đếm NVML tích lũy, đo ≥ 10 giây. "
                         "† compile biên dịch lại trong khung đo năng lượng, số J không dùng được. ‡ GPU hạ xung vì nhiệt trong lượt đo."))
    return out

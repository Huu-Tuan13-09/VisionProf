"""Trang 10–16 · Quân: thước đo thật (trần, Roofline), ca A ResNet-50 từ kernel tới dòng thời gian GPU và trước → sau.
Phụ lục: thí nghiệm xóa L2 (BatchNorm nhanh hơn DRAM)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import hinh
from bieu_do import bandwidth_curve, busy_idle, cell_bar, fmt, hbars, stacked_mix
from tra import MISSING, num, speed, t8, vk


def build(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    out, h, rf = [], D["hw"], D["roofline"]
    tbl = ('<table class="t"><tr><th>Đại lượng</th><th class="n">Trên giấy</th><th class="n">Đo thật</th></tr>'
           f'<tr><td>FP32 (TF32 tắt)</td><td class="n">{fmt(h["fp32_theory_tflops"], 1)} TFLOP/s</td><td class="n"><b>{fmt(h["fp32_tflops"], 2)} TFLOP/s</b></td></tr>'
           f'<tr><td>FP16 Tensor Core</td><td class="n">–</td><td class="n"><b>{fmt(h["fp16_tflops"], 2)} TFLOP/s</b></td></tr>'
           f'<tr><td>DRAM</td><td class="n">{fmt(h["dram_datasheet_gbs"], 0)} GB/s</td><td class="n"><b>{fmt(h["dram_gbs"], 0)} GB/s</b></td></tr>'
           f'<tr><td>L2 (32 MB)</td><td class="n">–</td><td class="n"><b>{fmt(h["l2_gbs"] / 1000, 2)} TB/s</b></td></tr></table>')
    out.append(S("quan", "Trước khi nói GPU bị phí, cần đo trần thật, vì thông số trên giấy cao hơn thực tế 1,5–⁠2 lần",
                 kick="Thước đo · đo trần phần cứng RTX 4060",
                 body=f'<div class="grid2"><div class="fig">{bandwidth_curve(h["curve_mb"], h["curve"], h["l2_mb"], h["dram_gbs"])}</div>'
                      f'<div>{tbl}<p class="src" style="margin-top:.8cqw">Bộ nhớ chỉ chạy 6001 MHz khi có tải CUDA nên trần DRAM là 192 GB/s, không phải 256.</p></div></div>',
                 src=f"Đo bằng GEMM vuông 4096 và chép dst.copy_(src) 256 KB → 1 GB, mỗi phép 3 lần. Mái L2 là trung vị các điểm "
                     f"{fmt(h['l2_mb'] / 8, 0)}–{fmt(h['l2_mb'] / 2, 0)} MB nên thấp hơn đỉnh của đường đo."))
    reasons = rf["reasons"]
    l2n = reasons.get("l2_resident", 0) + reasons.get("l2_input_resident", 0)
    rest = sum(reasons.values()) - l2n - reasons.get("above_copy_roof", 0)
    fig = hinh.roofline_scatter("bs32_fp16_eager", h["dram_gbs"], h["l2_gbs"]) or MISSING
    out.append(S("quan", "Khi đặt mỗi layer dưới đúng mái Roofline, không còn layer nào vượt trần mà không có lý do",
                 kick="Thước đo · Roofline theo từng lần gọi layer",
                 body=f'<div class="grid2"><figure class="media plain">{fig}<figcaption>ResNet-50 batch 32 FP16, mỗi điểm một lần gọi layer. '
                      'Điểm cam vượt mái DRAM nhưng vẫn nằm dưới mái L2.</figcaption></figure>'
                      f'<div><div class="big"><strong>{rf["unexplained"]} / {rf["calls"]}</strong><span>lần gọi vượt mái mà không có lý do '
                      '(3 ca, batch 1 và 32, FP32 và FP16)</span></div><ul class="pts">'
                      f'<li><b>{l2n}</b> lần có dữ liệu nằm gọn trong L2 32 MB</li>'
                      f'<li><b>{reasons.get("above_copy_roof", 0)}</b> lần nhanh hơn mái copy_ nhưng vẫn dưới trần lý thuyết DRAM</li>'
                      f'<li><b>{rest}</b> lần còn lại được chứng minh bằng thí nghiệm riêng (phụ lục)</li></ul></div></div>',
                 src="Mái chọn theo phép tính (FP16 Tensor Core, TF32 cho conv FP32, FP32 cho Linear); byte đếm theo từng lần gọi."))
    km = D["kernel_mix"]
    mix = [(f"{p.upper()} · batch {bs}", km[f"resnet50/bs{bs}_{p}_eager"]["group_pct"]) for p in ("fp32", "fp16") for bs in (1, 32)
           if f"resnet50/bs{bs}_{p}_eager" in km]
    w = D["winograd"]
    kinds = ["TF32 trên Tensor Core" if "tf32" in k.lower() else "đổi layout nchwToNhwc" if "nchwtonhwc" in k.lower() else k[:24]
             for k in w.get("kernels", [])]
    lay16 = km.get("resnet50/bs1_fp16_eager", {}).get("group_pct", {}).get("layout")
    out.append(S("quan", f"Ở ca A, conv FP32 thật ra chạy TF32 trên Tensor Core, còn {num(lay16, 0, '%')} thời gian FP16 tốn vào việc đổi layout", ca="Ca A",
                 kick="Ca A · ResNet-50 · thời gian kernel theo loại",
                 body=f'<div class="grid2 wide"><div class="fig">{stacked_mix(mix)}</div><ul class="pts">'
                      f'<li>Layer từng báo “vượt trần 114%” thực chất chạy {len(kinds)} kernel là {" và ".join(kinds)}</li>'
                      '<li><b>Không có kernel Winograd nào</b>, tức giả thuyết giữa kỳ sai và trần FP32 là nhầm mái</li>'
                      '<li>Ở FP16 batch 1, phần cam là chi phí đổi layout trước mỗi conv</li></ul></div>',
                 src="torch.profiler, record_function theo từng lần gọi layer; nhóm theo tên kernel (kernels.csv.gz)."))
    r32 = (t8(D, "resnet50", 1, "fp32", "eager", "gpu_busy_ms"), t8(D, "resnet50", 1, "fp32", "eager", "p50_ms"))
    r16 = (t8(D, "resnet50", 1, "fp16", "eager", "gpu_busy_ms"), t8(D, "resnet50", 1, "fp16", "eager", "p50_ms"))
    km16 = km.get("resnet50/bs1_fp16_eager", {}).get("kernels_per_step")
    km32 = km.get("resnet50/bs1_fp32_eager", {}).get("kernels_per_step")
    fig = busy_idle([("FP32 · chạy thường", *r32), ("FP16 · chạy thường", *r16)]) if all(r32 + r16) else MISSING
    out.append(S("quan", "Ở ca A, FP16 tính nhanh hơn, nhưng thời gian tiết kiệm được lại rơi vào lúc chờ CPU", ca="Ca A",
                 kick="Ca A · vì sao FP16 batch 1 không nhanh hơn FP32",
                 body=f'<div class="grid2 wide"><div class="fig">{fig}</div><ul class="pts">'
                      f'<li>GPU tính FP16 mất <b>{num(r16[0], 2, "ms")}</b> so với <b>{num(r32[0], 2, "ms")}</b> ở FP32, nhanh hơn {speed(r32[0], r16[0])}</li>'
                      f'<li>Nhưng FP16 có <b>{num(km16, 0)}</b> kernel mỗi vòng so với {num(km32, 0)} ở FP32, nên CPU gửi lệnh không kịp</li>'
                      '<li>Hiện tượng này có cả trên T4 ở giữa kỳ lẫn GPU đời mới</li></ul></div>',
                 src="GPU bận là hợp các khoảng kernel trong một vòng, còn P50 lấy từ lượt đo sạch. So sánh chính ở trang A/B."))
    out.extend(_timeline(D, S))
    out.extend(_ab_slide(D, S))
    vrows, vs = [], [(v, lab, vk(D, "resnet50", 1, "fp16", v)) for v, lab in [
        ("eager", "Chạy thường"), ("channels_last", "channels_last"), ("cuda_graph", "CUDA Graph"),
        ("compile", "torch.compile"), ("cuda_graph+channels_last", "Graph + channels_last")]]
    kmax = max((r["kernels_per_step"] for _, _, r in vs if r), default=1)
    for v, lab, r in vs:
        if r:  # thanh cùng thang trong mỗi cột: số kernel (xám), Tensor Core (cobalt), đổi layout (cam, 0–100%)
            vrows.append(f'<tr class="{"hl" if "+" in v else ""}"><td>{lab}</td>'
                         f'<td class="n">{fmt(r["kernels_per_step"], 0)}{cell_bar(r["kernels_per_step"], kmax, "k-before")}</td>'
                         f'<td class="n">{fmt(r["tensor_core_pct"], 0)}%{cell_bar(r["tensor_core_pct"], 100)}</td>'
                         f'<td class="n">{fmt(r["layout_pct"], 0)}%{cell_bar(r["layout_pct"], 100, "k-waste")}</td></tr>')
    out.append(S("quan", "Mỗi cách tối ưu đổi gì ở tầng kernel", ca="Ca A",
                 kick="Ca A · kernel trước → sau, FP16 batch 1",
                 body='<div class="grid2"><table class="t"><tr><th>Biến thể</th><th class="n">Kernel/vòng</th><th class="n">Tensor Core</th>'
                      f'<th class="n">Đổi layout</th></tr>{"".join(vrows)}</table><ul class="pts">'
                      '<li><b>CUDA Graph</b> giữ nguyên các kernel nhưng bỏ khoảng chờ giữa chúng</li>'
                      '<li><b>channels_last</b> làm kernel đổi layout biến mất</li>'
                      '<li><b>torch.compile</b> gộp nhiều phép tính thành ít kernel hơn</li></ul></div>',
                 src="Phân nhóm theo kernel vì hook layer không chạy trong CUDA Graph. Lưu ý: channels_last ở FP32 lại thêm kernel đổi FP32 → TF32."))
    return out


def _timeline(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    rows = []
    for run, lab in (("eager", "Chạy thường"), ("cuda_graph+channels_last", "Graph + channels_last")):
        p50, busy = t8(D, "resnet50", 1, "fp16", run, "p50_ms"), t8(D, "resnet50", 1, "fp16", run, "gpu_busy_ms")
        k = hinh.step_kernels("resnet50", f"bs1_fp16_{run}", p50, busy) if p50 and busy else None
        if k:
            rows.append((lab, k, p50, busy))
    if len(rows) < 2:
        return []
    (_, _, sp0, b0), (_, _, sp1, _) = rows
    return [S("quan", f"Ở mức kernel, một vòng mất {fmt(sp0, 1)} ms nhưng GPU chỉ bận {fmt(b0, 1)} ms; sửa xong vòng chỉ còn {fmt(sp1, 1)} ms", ca="Ca A",
              kick="Ca A · dòng thời gian GPU thật, ResNet-50 FP16 batch 1",
              body=f'<div class="fig">{hinh.gpu_timeline(rows)}</div><ul class="pts row">'
                   '<li>Khoảng trống là lúc GPU chờ CPU gửi lệnh tiếp theo</li>'
                   '<li>CUDA Graph gửi cả vòng một lần; channels_last bỏ kernel đổi layout</li></ul>',
              src="Kernel thật lấy từ torch.profiler. Mỗi hàng dài đúng P50 đo sạch, số GPU bận lấy từ bảng TN8 (phụ lục); hình là vòng trong trace có GPU bận gần số đó nhất.")]


def _ab_slide(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    ab = D["ab"].get("resnet50_bs1_fp16_eager_vs_cg_cl")
    e16, g16 = t8(D, "resnet50", 1, "fp16", "eager", "p50_ms"), t8(D, "resnet50", 1, "fp16", "cuda_graph+channels_last", "p50_ms")
    j16 = [(t8(D, "resnet50", 1, "fp16", v, "energy_j_per_sample") or 0) * 1000 for v in ("eager", "cuda_graph+channels_last")]
    lab = "Độ trễ P50 (TN8)"
    if ab:  # cùng phiên, xen kẽ: tin hơn hai lượt TN8 đo riêng (ms giữa các phiên lệch tới 40%)
        e16, g16, lab = ab["baseline_ms"], ab["treatment_ms"], "Độ trễ trung vị, A/B xen kẽ"
    agree = t8(D, "resnet50", 1, "fp16", "cuda_graph+channels_last", "agreement_pct")
    kpis = ('<div class="kpis">'
            f'<div class="kpi"><span>{lab}</span><strong>{num(e16, 2)} → {num(g16, 2)} ms</strong><em>nhanh hơn {speed(e16, g16)}</em></div>'
            f'<div class="kpi"><span>Năng lượng mỗi ảnh</span><strong>{num(j16[0], 0)} → {num(j16[1], 0)} mJ</strong><em>TN8</em></div>'
            f'<div class="kpi"><span>Dự đoán trùng bản FP32</span><strong>{num(agree, 1, "%")}</strong><em>500 ảnh Imagenette</em></div></div>')
    if ab:
        ci = ab["ci95_ms"]
        verdict = (f'Đo A/B {ab["rounds"]} vòng nhanh hơn <b>{fmt(ab["diff_ms"], 2)} ms</b>, khoảng tin cậy 95% {fmt(ci[0], 2)} → {fmt(ci[1], 2)} ms, '
                   + ('<span class="ok">không chứa 0</span>' if ab["faster"] else '<span class="no">chứa 0</span>'))
    else:
        verdict = f"A/B xen kẽ: {MISSING}"
    yo = D["ab"].get("yolov8n_bs1_fp16_eager_vs_cg_cl")
    yolo = (f'<li>Cùng cách sửa trên YOLOv8n giảm từ {fmt(yo["baseline_ms"], 2)} xuống {fmt(yo["treatment_ms"], 2)} ms ({speed(yo["baseline_ms"], yo["treatment_ms"])})</li>'
            if yo else "")
    return [S("quan", "Sau tối ưu, FP16 batch 1 ở ca A đi từ chậm nhất thành nhanh nhất", ca="Ca A",
              kick="Ca A · trước → sau trên cùng máy",
              body=f'{kpis}<ul class="pts" style="margin-top:2cqw"><li>{verdict}</li>{yolo}</ul>',
              src="Đo A-B-B-A xen kẽ trong cùng phiên nên hai bên chịu cùng mức hạ xung; số ms khác bảng TN8 (đo riêng từng cấu hình, phiên khác). Năng lượng lấy từ TN8.")]


def appendix(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    l2 = D["l2"]
    if not l2:
        return []
    fig = hbars([("L2 còn nóng (ngay sau conv)", l2["hot_gbs"], "g-layout"), (f"Sau khi xóa L2 ({fmt(l2['flush_mb'], 0)} MB rác)", l2["flushed_gbs"], "k-after"),
                 ("Mái copy_ đo thật", l2["copy_roof_gbs"], "k-before")], "GB/s", label_w=250, nd=0)
    return [S("quan", "Một BatchNorm chạy nhanh hơn cả DRAM. Xóa L2 đi thì nó rơi đúng về mái", kick="Hỏi đáp · thí nghiệm chứng minh",
              body=f'<div class="grid2"><div class="fig">{fig}</div><ul class="pts">'
                   f'<li><code>layer2.0.downsample.1</code>, ResNet-50 batch 32 FP32: đầu vào {fmt(l2["input_mb"], 0)} MB, lớn hơn L2 {fmt(l2["l2_mb"], 0)} MB</li>'
                   '<li>Conv ngay trước vừa ghi ra, phần cuối dữ liệu còn trong L2, nên đọc nhanh hơn DRAM</li>'
                   f'<li>Ghi {fmt(l2["flush_mb"], 0)} MB rác để đẩy L2 ra: còn <b>{fmt(l2["flushed_gbs"], 0)} GB/s</b>, khớp mái {fmt(l2["copy_roof_gbs"], 0)}</li></ul></div>',
              src="experiments/tv1_l2_partial_check.py, 3 lượt, mỗi lượt 50 vòng (l2_partial_check.json).")]

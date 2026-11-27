"""Trang 7–13 · Quân: thước đo thật (trần, byte, L2), rồi ca A ResNet-50 từ kernel tới trước → sau."""

from __future__ import annotations

from html import escape
from typing import Any, Callable, Dict, List

from bieu_do import bandwidth_curve, before_after, busy_idle, fmt, hbars, stacked_mix
from tra import MISSING, num, speed, t8, vk


def build(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    out, h, l2, rf = [], D["hw"], D["l2"], D["roofline"]
    tbl = ('<table class="t"><tr><th>Đại lượng</th><th class="n">Trên giấy</th><th class="n">Đo thật</th></tr>'
           f'<tr><td>FP32 (TF32 tắt)</td><td class="n">{fmt(h["fp32_theory_tflops"], 1)} TFLOP/s</td><td class="n"><b>{fmt(h["fp32_tflops"], 2)} TFLOP/s</b></td></tr>'
           f'<tr><td>TF32 Tensor Core</td><td class="n">–</td><td class="n"><b>{fmt(h["tf32_tflops"], 2)} TFLOP/s</b></td></tr>'
           f'<tr><td>FP16 Tensor Core</td><td class="n">–</td><td class="n"><b>{fmt(h["fp16_tflops"], 2)} TFLOP/s</b></td></tr>'
           f'<tr><td>DRAM</td><td class="n">{fmt(h["dram_datasheet_gbs"], 0)} GB/s</td><td class="n"><b>{fmt(h["dram_gbs"], 0)} GB/s</b></td></tr>'
           f'<tr><td>L2 (dùng được)</td><td class="n">32 MB</td><td class="n"><b>{fmt(h["l2_gbs"] / 1000, 2)} TB/s</b></td></tr>'
           f'<tr><td>Sàn CUDA Event (WSL2)</td><td class="n">–</td><td class="n"><b>{fmt(h["event_floor_us"], 0)} µs</b></td></tr></table>')
    out.append(S("quan", "Trước khi nói “phí”, phải biết trần thật: số trên giấy cao hơn đo thật 1,5–⁠2 lần", step=2,
                 kick="Thước đo · T1.2 đo trần phần cứng",
                 body=f'<div class="grid2"><div class="fig">{bandwidth_curve(h["curve_mb"], h["curve"], h["l2_mb"], h["dram_gbs"])}</div>'
                      f'<div>{tbl}<p class="src" style="margin-top:.8cqw">Bộ nhớ chỉ chạy 6001 MHz khi có tải CUDA (trần lý thuyết 192 GB/s, '
                      'không phải 256). Trên giấy: thông số NVIDIA; – là không công bố.</p></div></div>',
                 src="GEMM vuông 4096, chép dst.copy_(src) 256 KB → 1 GB, mỗi phép đo 3 lần (hw_calibration.json). FP32 dao động 6–11% giữa các lượt do chạm trần công suất."))
    rows = [(lab, float(a), float(b)) for lab, a, b in D["t11_over_100"]]
    reasons = {"l2_resident": "cả layer nằm trong L2", "l2_input_resident": "đầu vào nằm trong L2",
               "above_copy_roof": "nhanh hơn mái copy_ nhưng dưới lý thuyết DRAM", "above_gemm_roof": "GEMM trên mái đo, dưới đỉnh vật lý",
               "l2_input_partial": "một phần đầu vào còn trong L2 (xóa L2 để chứng minh)"}
    rs = "".join(f"<li><b>{n}</b> lần: {escape(reasons.get(k, k))}</li>" for k, n in rf["reasons"].items())
    out.append(S("quan", "Đếm byte đúng và đặt mỗi layer dưới đúng mái: không còn layer nào vượt trần mà không có lý do", step=2,
                 kick="Thước đo · T1.1 đếm byte, T1.5 Roofline",
                 body=f'<div class="grid2"><div class="fig">{before_after(rows, "layer", nd=0, before="Đếm byte trung bình (giữa kỳ)", after="Đếm theo từng lần gọi")}'
                      '<p class="src">Số layer vượt 100% trên số đo T4. Embedding từng báo 4792% vì đếm cả bảng từ vựng.</p></div>'
                      f'<div><div class="big"><strong>{rf["unexplained"]} / {rf["calls"]}</strong><span>lần gọi layer vượt mái mà không có lý do '
                      f'(RTX 4060, 3 ca × batch 1, 32 × FP32, FP16)</span></div><ul class="pts" style="margin-top:1.2cqw">{rs}</ul></div></div>',
                 src="Mái theo đúng phép tính: FP16 Tensor Core; TF32 cho conv FP32 (mặc định cuDNN); FP32 cho Linear. FLOPs là danh nghĩa."))
    if l2:
        fig = hbars([("L2 còn nóng (ngay sau conv)", l2["hot_gbs"], "g-layout"), (f"Sau khi xóa L2 ({fmt(l2['flush_mb'], 0)} MB rác)", l2["flushed_gbs"], "k-after"),
                     ("Mái copy_ đo ở T1.2", l2["copy_roof_gbs"], "k-before")], "GB/s", label_w=250, nd=0)
        out.append(S("quan", "Một BatchNorm chạy nhanh hơn cả DRAM. Xóa L2 đi thì nó rơi đúng về mái", step=2,
                     kick="Thước đo · thí nghiệm chứng minh",
                     body=f'<div class="grid2"><div class="fig">{fig}</div><ul class="pts">'
                          f'<li><code>layer2.0.downsample.1</code>, ResNet-50 batch 32 FP32: đầu vào {fmt(l2["input_mb"], 0)} MB, lớn hơn L2 {fmt(l2["l2_mb"], 0)} MB</li>'
                          '<li>Conv ngay trước vừa ghi ra, phần cuối dữ liệu còn nằm trong L2, nên đọc nhanh hơn DRAM</li>'
                          f'<li>Ghi {fmt(l2["flush_mb"], 0)} MB rác để đẩy L2 ra: còn <b>{fmt(l2["flushed_gbs"], 0)} GB/s</b>, khớp mái {fmt(l2["copy_roof_gbs"], 0)}</li>'
                          '<li>Từ đó có lý do <code>l2_input_partial</code>: trần = mái copy × byte ÷ (byte − L2)</li></ul></div>',
                     src="experiments/tv1_l2_partial_check.py, 3 lượt, mỗi lượt 50 vòng (l2_partial_check.json)."))
    km = D["kernel_mix"]
    mix = [(f"{p.upper()} · batch {bs}", km[f"resnet50/bs{bs}_{p}_eager"]["group_pct"]) for p in ("fp32", "fp16") for bs in (1, 32)
           if f"resnet50/bs{bs}_{p}_eager" in km]
    w = D["winograd"]
    kn = "".join(f"<li><code>{escape(k[:46])}…</code></li>" for k in w.get("kernels", []))
    lay16 = km.get("resnet50/bs1_fp16_eager", {}).get("group_pct", {}).get("layout")
    out.append(S("quan", f"Ca A: conv FP32 thật ra chạy TF32 trên Tensor Core, và {num(lay16, 0, '%')} thời gian FP16 đi vào việc đổi layout", step=2, ca="Ca A",
                 kick="Ca A · ResNet-50 · T1.3 ánh xạ layer → kernel",
                 body=f'<div class="grid2 wide"><div class="fig">{stacked_mix(mix)}</div>'
                      f'<div><p class="lead" style="margin:0 0 .8cqw">Layer giữa kỳ "vượt trần 114%" (<code>{escape(w.get("layer", ""))}</code>) chạy đúng hai kernel:</p>'
                      f'<ul class="pts">{kn}</ul><p class="lead"><b>0 kernel Winograd.</b> Lý do thật: trần FP32 là sai mái, conv chạy TF32. '
                      'Kernel <code>nchwToNhwc</code> là phí đổi layout trước mỗi conv.</p></div></div>',
                 src="torch.profiler, record_function theo từng lần gọi layer; nhóm theo tên kernel (kernels.csv.gz)."))
    r32 = (t8(D, "resnet50", 1, "fp32", "eager", "gpu_busy_ms"), t8(D, "resnet50", 1, "fp32", "eager", "p50_ms"))
    r16 = (t8(D, "resnet50", 1, "fp16", "eager", "gpu_busy_ms"), t8(D, "resnet50", 1, "fp16", "eager", "p50_ms"))
    km16 = D["kernel_mix"].get("resnet50/bs1_fp16_eager", {}).get("kernels_per_step")
    km32 = D["kernel_mix"].get("resnet50/bs1_fp32_eager", {}).get("kernels_per_step")
    fig = busy_idle([("FP32 · chạy thường", *r32), ("FP16 · chạy thường", *r16)]) if all(r32 + r16) else MISSING
    out.append(S("quan", "Ca A: FP16 tính nhanh hơn, nhưng thời gian tiết kiệm được rơi vào chỗ chờ CPU", step=2, ca="Ca A",
                 kick="Ca A · vì sao FP16 batch 1 không nhanh hơn FP32",
                 body=f'<div class="grid2 wide"><div class="fig">{fig}</div><ul class="pts">'
                      f'<li>GPU tính FP16 chỉ <b>{num(r16[0], 2, "ms")}</b>, FP32 <b>{num(r32[0], 2, "ms")}</b>: nhanh hơn {speed(r32[0], r16[0])}</li>'
                      f'<li>Nhưng FP16 có <b>{num(km16, 0)}</b> kernel mỗi vòng, FP32 chỉ <b>{num(km32, 0)}</b>: phần thêm là kernel đổi layout. '
                      'CPU gửi lệnh không kịp, GPU ngồi chờ</li>'
                      f'<li>Giữa kỳ trên T4: GPU tính {fmt(D["giua_ky"]["resnet_bs1_fp16_gpu_ms"], 2)} ms trong vòng {fmt(D["giua_ky"]["resnet_bs1_fp16_ms"], 2)} ms. '
                      '<b>Cùng hiện tượng, trên cả GPU đời mới</b></li>'
                      '<li>Hướng sửa: gửi cả vòng một lần (CUDA Graph), bỏ đổi layout (channels_last)</li></ul></div>',
                 src="GPU bận = hợp các khoảng kernel trong một vòng (T1.4); P50 từ lượt đo sạch TN8. Các lượt khác phiên lệch tới 40%: so sánh chính ở trang A/B."))
    out.extend(_ab_slide(D, S))
    vrows = []
    for v, lab in [("eager", "Chạy thường"), ("channels_last", "channels_last"), ("cuda_graph", "CUDA Graph"),
                   ("compile", "torch.compile"), ("cuda_graph+channels_last", "Graph + channels_last")]:
        r = vk(D, "resnet50", 1, "fp16", v)
        if r:
            vrows.append(f'<tr><td>{lab}</td><td class="n">{fmt(r["kernels_per_step"], 0)}</td><td class="n">{fmt(r["tensor_core_pct"], 0)}%</td>'
                         f'<td class="n">{fmt(r["layout_pct"], 0)}%</td><td class="n">{fmt(r["kernel_ms_per_step"], 2)}</td></tr>')
    cl32 = vk(D, "resnet50", 32, "fp32", "channels_last") or {}
    out.append(S("quan", "Mỗi cách tối ưu đổi gì ở tầng kernel", step=6, ca="Ca A",
                 kick="Ca A · T1.6 kernel trước → sau (FP16, batch 1)",
                 body='<div class="grid2"><table class="t"><tr><th>Biến thể</th><th class="n">Kernel/vòng</th><th class="n">Tensor Core</th>'
                      f'<th class="n">Đổi layout</th><th class="n">ms kernel</th></tr>{"".join(vrows)}</table><ul class="pts">'
                      '<li><b>CUDA Graph</b>: cùng số kernel, cùng loại kernel. Nó không làm GPU tính nhanh hơn, chỉ bỏ khoảng chờ giữa các kernel</li>'
                      '<li><b>channels_last</b> ở FP16: kernel đổi layout biến mất</li>'
                      '<li><b>torch.compile</b> gộp nhiều phép thành ít kernel hơn</li>'
                      f'<li>Bẫy: channels_last ở <b>FP32</b> thêm kernel <code>convertTensor</code> (đổi FP32 → TF32); batch 32 còn {num(cl32.get("layout_pct"), 0, "%")} đổi layout</li></ul></div>',
                 src="Phân nhóm theo kernel, không theo layer: hook không chạy trong lần phát lại CUDA Graph, compile gộp layer. ms kernel dao động ±20% theo xung nhịp."))
    return out


def _ab_slide(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    ab = D["ab"].get("resnet50_bs1_fp16_eager_vs_cg_cl")
    e16, g16 = t8(D, "resnet50", 1, "fp16", "eager", "p50_ms"), t8(D, "resnet50", 1, "fp16", "cuda_graph+channels_last", "p50_ms")
    j16 = [(t8(D, "resnet50", 1, "fp16", v, "energy_j_per_sample") or 0) * 1000 for v in ("eager", "cuda_graph+channels_last")]
    lab = "Độ trễ P50, FP16 batch 1 (TN8)"
    if ab:  # cùng phiên, xen kẽ: tin hơn hai lượt TN8 đo riêng (ms giữa các phiên lệch tới 40%)
        e16, g16, lab = ab["baseline_ms"], ab["treatment_ms"], "Độ trễ trung vị, A/B xen kẽ"
    tiles = ('<div class="tiles">'
             f'<div class="tile"><span>{lab}</span><strong>{num(e16, 2)} → {num(g16, 2)} ms</strong></div>'
             f'<div class="tile"><span>Năng lượng mỗi ảnh (TN8)</span><strong>{num(j16[0], 0)} → {num(j16[1], 0)} mJ</strong></div>'
             f'<div class="tile"><span>Nhanh hơn, cùng máy, cùng phiên</span><strong>{speed(e16, g16)}</strong></div></div>')
    if ab:
        ci = ab["ci95_ms"]
        verdict = (f'A/B xen kẽ {ab["rounds"]} vòng: nhanh hơn <b>{fmt(ab["diff_ms"], 2)} ms</b> (khoảng tin cậy 95%: {fmt(ci[0], 2)} → {fmt(ci[1], 2)} ms), '
                   + ('<span class="ok">không chứa 0</span>' if ab["faster"] else '<span class="no">chứa 0</span>'))
        yo = D["ab"].get("yolov8n_bs1_fp16_eager_vs_cg_cl")
        if yo:
            verdict += f'. Cùng cách sửa trên YOLOv8n: {fmt(yo["baseline_ms"], 2)} → {fmt(yo["treatment_ms"], 2)} ms ({speed(yo["baseline_ms"], yo["treatment_ms"])})'
    else:
        verdict = f"A/B xen kẽ: {MISSING}"
    agree = t8(D, "resnet50", 1, "fp16", "cuda_graph+channels_last", "agreement_pct")
    return [S("quan", "Ca A khép vòng: FP16 batch 1 từ chậm nhất thành nhanh nhất", step=5, ca="Ca A",
              kick="Ca A · trước → sau trên cùng máy (TN8 của Trí)",
              body=f'<div>{tiles}<ul class="pts" style="margin-top:2cqw"><li>{verdict}</li>'
                   f'<li>Kết quả đầu ra: trùng <b>{num(agree, 1, "%")}</b> dự đoán với bản FP32 trên 500 ảnh Imagenette</li>'
                   '<li>Mô hình đã nhanh. Bước 6: đo lại ở tầng kernel xem đã đổi gì</li></ul></div>',
              src="A/B: thứ tự A-B-B-A, bootstrap trên ab_rounds.csv (ab_testing của TV3); cờ hạ xung bật ở mọi vòng (trần công suất của laptop), "
                  "hai bên xen kẽ nên chịu như nhau. Năng lượng từ lượt đo TN8.")]

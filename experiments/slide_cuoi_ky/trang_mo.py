"""Trang 1–6 · Trí mở bài: nhận xét giữa kỳ, câu hỏi trung tâm, vòng khép kín, 3 ca, giao thức, bản đồ triệu chứng."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from bieu_do import hbars
from tra import num, t8

MODELS = [("resnet50", "ResNet-50"), ("yolov8n", "YOLOv8n"), ("bert_base", "BERT-base")]


def build(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    out = []
    out.append(S("tri", "VisionProf: phần cứng GPU đang bị phí ở đâu, và lấy lại được bao nhiêu?", cls="title-slide",
                 kick="Đồ án cuối kỳ · Phân tích hiệu năng học sâu trên GPU",
                 lead="Một công cụ đo cho PyTorch ở 3 mức (Model, Layer → Kernel, Giai đoạn), dùng để tìm chỗ phí phần cứng, "
                      "sửa, rồi chứng minh bằng số đo trước → sau trên 2 GPU thật.",
                 body='<div class="team">'
                      '<div style="--c:var(--tri)"><b>Trương Công Trí</b>TV2 · mức Model, biến thể tối ưu, năng lượng</div>'
                      '<div style="--c:var(--quan)"><b>Võ Trần Anh Quân</b>TV1 · mức Layer → Kernel, trần đo thật, Roofline</div>'
                      '<div style="--c:var(--tuan)"><b>Phạm Hữu Tuân</b>TV3 · giai đoạn, đường đi dữ liệu, luật chẩn đoán</div></div>'))
    out.append(S("tri", "Giữa kỳ thầy chỉ ra hai điểm yếu. Cuối kỳ cả bài được dựng lại quanh hai điểm đó",
                 kick="Từ nhận xét giữa kỳ",
                 body='<div class="grid2 even vs"><div><p class="colh">Giữa kỳ · “rời rạc”, “chưa tới phần cứng”</p><ul class="pts">'
                      '<li>Mỗi người một mức đo, 6 câu hỏi đứng riêng</li>'
                      '<li>8 mô hình rải đều, không mô hình nào đi hết các mức</li>'
                      '<li>Dừng ở “layer nào chậm”, chưa nói phần cứng phí ở đâu</li></ul></div>'
                      '<div><p class="colh on">Cuối kỳ · một vòng, ba ca</p><ul class="pts">'
                      '<li><b>Một câu hỏi, một vòng 6 bước</b>, mỗi bước một người phụ trách</li>'
                      '<li><b>3 mô hình dùng chung</b>: mỗi ca có phần của cả 3 người</li>'
                      '<li>Xuống tới <b>kernel và bộ nhớ</b>, so với trần đo thật; chứng minh bằng ms, ảnh/s, J/ảnh có kiểm định</li></ul></div></div>'))
    flow = "".join(f'<div style="--c:var(--{c})"><em>{i} · {w}</em><b>{t}</b>{d}</div>' for i, (w, c, t, d) in enumerate([
        ("TV2", "tri", "Đo sạch mức Model", "ms, ảnh/s, J/ảnh; lượt đo không gắn hook"),
        ("TV1", "quan", "Layer → Kernel", "kernel nào chạy, % trần đo thật (Roofline)"),
        ("TV3", "tuan", "Giai đoạn", "đĩa → RAM → PCIe → VRAM, phần ngoài mô hình"),
        ("TV3", "tuan", "Luật chẩn đoán", "tự chỉ ra nghẽn, gợi ý cách sửa"),
        ("TV2 · TV3", "tri", "Tối ưu, A/B", "xen kẽ, khoảng tin cậy 95%, kiểm đầu ra"),
        ("Cả nhóm", "quan", "Đo lại 3 mức", "nghẽn mới lộ ra thì quay lại bước 2")], start=1))
    out.append(S("tri", "Một câu hỏi, một vòng đo khép kín",
                 kick="Câu hỏi trung tâm",
                 lead="<b>Khi chạy suy luận trên GPU, phần cứng đang bị phí ở đâu, vì sao, và mỗi cách tối ưu lấy lại được bao nhiêu?</b>",
                 body=f'<div class="flow">{flow}</div>'))
    out.append(S("tri", "Ba mô hình dùng chung, mỗi mô hình là một ca nghiên cứu",
                 kick="3 ca · trọng số đã train, dữ liệu thật",
                 body='<table class="t"><tr><th>Ca</th><th>Mô hình · dữ liệu kiểm</th><th>Điểm lạ giữa kỳ (Colab T4)</th><th>Câu hỏi của ca</th></tr>'
                      f'<tr><td><b>A</b></td><td><b>ResNet-50</b><br><span class="mut">Imagenette, 500 ảnh</span></td>'
                      f'<td>FP16 batch 1 <b>chậm hơn</b> FP32: {num(D["giua_ky"]["resnet_bs1_fp16_ms"], 2)} so với {num(D["giua_ky"]["resnet_bs1_fp32_ms"], 2)} ms</td>'
                      '<td>Vì sao FP16 chậm? Tensor Core có chạy không?</td></tr>'
                      f'<tr><td><b>B</b></td><td><b>YOLOv8n</b><br><span class="mut">coco128</span></td>'
                      f'<td><b>{D["giua_ky"]["yolo_outside_model_pct"]}%</b> thời gian nằm ngoài mô hình</td><td>Từ đọc ảnh tới ra khung, phí ở chặng nào?</td></tr>'
                      '<tr><td><b>C</b></td><td><b>BERT-base</b><br><span class="mut">SST-2</span></td><td>Linear chiếm 95%, FP16 tăng tốc tốt</td>'
                      '<td>Đối chứng: mô hình đã dùng tốt phần cứng thì tối ưu còn giúp gì?</td></tr></table>'))
    out.append(S("tri", "Giao thức đo chung, để số của 3 người ghép được vào một bảng",
                 kick="Phương pháp",
                 body='<div class="grid2 even"><ul class="pts">'
                      '<li><b>Tách lượt đo:</b> ms, ảnh/s chỉ lấy từ lượt không gắn hook, không profiler; lượt có profiler chỉ để phân rã</li>'
                      '<li><b>Warmup 15, đo 50 vòng</b>, báo P50, P99; compile và CUDA Graph ghi riêng thời gian dựng</li>'
                      '<li><b>A/B xen kẽ</b> A-B-B-A ≥ 3 vòng trong cùng phiên, khoảng tin cậy 95% bootstrap; chỉ nói "nhanh hơn" khi khoảng không chứa 0</li></ul>'
                      '<ul class="pts"><li><b>Kiểm đầu ra</b> mọi biến thể so với FP32 eager trên dữ liệu thật</li>'
                      '<li><b>Năng lượng</b> từ bộ đếm NVML tích lũy; ghi xung SM, nhiệt, cờ hạ xung mỗi lượt</li>'
                      '<li><b>2 GPU:</b> Colab T4 (Turing, L2 4 MB) và RTX 4060 Laptop (Ada, L2 32 MB); ghi phiên bản PyTorch, CUDA, driver</li></ul></div>'))
    rows = []
    for m, lab in MODELS:
        for bs in (1, 32 if m != "bert_base" else 16):
            v = t8(D, m, bs, "fp16", "eager", "gpu_idle_pct")
            if v is not None:
                rows.append((f"{lab} · batch {bs}", v, "k-busy"))
    fig = hbars(rows, "%", vmax=100, nd=0, note="FP16, chạy thường (eager), RTX 4060. Chờ = 1 − GPU bận ÷ P50 đo sạch.") if rows else ""
    a32 = t8(D, "resnet50", 1, "fp32", "eager", "gpu_idle_pct")
    a16 = t8(D, "resnet50", 1, "fp16", "eager", "gpu_idle_pct")
    out.append(S("tri", "Bản đồ triệu chứng: ở batch 1, GPU ngồi chờ CPU phần lớn thời gian", step=1,
                 kick="Bước 1 · Đo sạch mức Model (TN8)",
                 body=f'<div class="grid2 wide"><div class="fig">{fig}</div><ul class="pts">'
                      f'<li>ResNet-50 batch 1: GPU chờ <b>{num(a16, 0, "%")}</b> ở FP16, <b>{num(a32, 0, "%")}</b> ở FP32</li>'
                      '<li>FP16 làm phần tính ngắn lại, nên phần chờ chiếm tỷ lệ lớn hơn</li>'
                      '<li>Batch lớn thì GPU có việc liên tục, phần chờ gần như biến mất</li>'
                      '<li>Ba trang tới: ở mức Model, mỗi ca <b>nên chạy cấu hình nào</b>. Vì sao thì phải xuống mức dưới</li></ul></div>',
                 src="Đo trên RTX 4060 Laptop, PyTorch 2.14, gpu_busy_ms (T1.4) từ trace riêng, P50 từ lượt sạch."))
    return out

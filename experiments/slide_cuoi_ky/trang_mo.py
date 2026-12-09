"""Trang 1–6 · Trí mở bài: bìa, giữa kỳ → một vòng khép kín, kiến trúc, 3 ca có dữ liệu thật, giao thức, bản đồ triệu chứng."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import hinh
from bieu_do import hbars
from tra import num, t8

MODELS = [("resnet50", "ResNet-50"), ("yolov8n", "YOLOv8n"), ("bert_base", "BERT-base")]
SST2 = ("it 's a charming and often affecting journey .", "tích cực")  # câu đầu tập validation glue/sst2


def _hero(D: Dict[str, Any]) -> str:
    """Dải kernel thật của hai vòng ResNet-50 FP16 batch 1 (trước → sau) làm nền bìa."""
    rows = []
    for run in ("eager", "cuda_graph+channels_last"):
        p50, busy = t8(D, "resnet50", 1, "fp16", run, "p50_ms"), t8(D, "resnet50", 1, "fp16", run, "gpu_busy_ms")
        k = hinh.step_kernels("resnet50", f"bs1_fp16_{run}", p50, busy) if p50 and busy else None
        if k:
            rows.append((run, k, p50, busy))
    return f'<div class="hero">{hinh.gpu_timeline(rows, hero=True)}</div>' if len(rows) == 2 else ""


def build(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    g = D["giua_ky"]
    out = [S("tri", "VisionProf: phần cứng GPU đang bị phí ở đâu, và lấy lại được bao nhiêu?", cls="title-slide cover dark",
             kick="Đồ án cuối kỳ · Phân tích hiệu năng học sâu trên GPU",
             lead="Đo PyTorch ở 3 mức Model, Layer → Kernel, Giai đoạn; sửa đúng chỗ phí và chứng minh bằng số đo trước → sau trên 2 GPU thật.",
             body='<div class="team">'
                  '<div style="--c:var(--tri)"><b>Trương Công Trí</b>Mức Model, tối ưu, năng lượng</div>'
                  '<div style="--c:var(--quan)"><b>Võ Trần Anh Quân</b>Mức Layer → Kernel, Roofline</div>'
                  '<div style="--c:var(--tuan)"><b>Phạm Hữu Tuân</b>Mức Giai đoạn, luật chẩn đoán</div></div>' + _hero(D))]
    flow = "".join(f'<div style="--c:var(--{c})"><em>{i} · {w}</em><b>{t}</b>{d}</div>' for i, (w, c, t, d) in enumerate([
        ("Trí", "tri", "Đo sạch mức Model", ""),
        ("Quân", "quan", "Layer → Kernel", ""),
        ("Tuân", "tuan", "Giai đoạn", ""),
        ("Tuân", "tuan", "Luật chẩn đoán", ""),
        ("Trí · Tuân", "tri", "Tối ưu, A/B", ""),
        ("Cả nhóm", "quan", "Đo lại 3 mức", "")], start=1))
    out.append(S("tri", "Cuối kỳ gom về một câu hỏi và một vòng đo khép kín",
                 kick="Từ nhận xét giữa kỳ",
                 lead="<b>Khi suy luận trên GPU, phần cứng phí ở đâu, vì sao, và tối ưu lấy lại được bao nhiêu?</b>",
                 body='<div class="grid2 even vs"><div><p class="colh">Giữa kỳ</p><p class="line">Mỗi người một mức trên 8 mô hình, mới tìm ra layer chậm</p></div>'
                      '<div><p class="colh on">Cuối kỳ</p><p class="line">Cả nhóm đo 3 mô hình chung tới kernel, so với trần thật</p></div></div>'
                      f'<div class="flow">{flow}</div>'))
    out.append(S("tri", "VisionProf là một công cụ: ba khối đo ghi chung một định dạng, phần phân tích và dashboard đọc lại",
                 kick="Kiến trúc",
                 body=f'<div class="fig">{hinh.kien_truc()}</div>',
                 src="Mỗi lượt đo ghi manifest, hash cấu hình và môi trường (GPU, driver, PyTorch, CUDA) để chạy lại được trên máy khác."))
    coco = hinh.coco_boxes("000000000136", w=200) or ""
    inet = hinh.ANH / "imagenette_xe_rac.jpg"
    img_a = f'<img alt="Ảnh Imagenette lớp garbage truck" style="object-position:50% 85%" src="{hinh.data_uri(inet)}">' if inet.exists() else ""
    out.append(S("tri", "Ba mô hình chung là ba ca nghiên cứu trên dữ liệu thật",
                 kick="3 ca · trọng số đã train",
                 body='<div class="samples">'
                      f'<div><figure class="media">{img_a}</figure><b>Ca A · ResNet-50</b><span>Imagenette, 500 ảnh</span>'
                      f'<p>Vì sao giữa kỳ FP16 batch 1 lại <b>chậm hơn</b> FP32 ({num(g["resnet_bs1_fp16_ms"], 2)} so với {num(g["resnet_bs1_fp32_ms"], 2)} ms)?</p></div>'
                      f'<div><figure class="media">{coco}</figure><b>Ca B · YOLOv8n</b><span>coco128, khung do mô hình vẽ</span>'
                      f'<p>Giữa kỳ có <b>{g["yolo_outside_model_pct"]}%</b> thời gian ở ngoài mô hình, phí ở chặng nào?</p></div>'
                      f'<div><figure class="media"><div class="quote">“{SST2[0]}”<em>nhãn: {SST2[1]}</em></div></figure><b>Ca C · BERT-base</b><span>SST-2, 872 câu</span>'
                      '<p>Ca đối chứng đã dùng tốt Tensor Core thì tối ưu còn được gì?</p></div></div>'))
    out.append(S("tri", "Giao thức đo chung giúp ghép số liệu của cả 3 người vào một bảng",
                 kick="Phương pháp",
                 body=f'<div class="grid2 even"><figure class="media plain">{hinh.ab_order()}<figcaption>Đo A/B xen kẽ trong cùng phiên, tính khoảng tin cậy 95% bằng bootstrap '
                      'và chỉ kết luận nhanh hơn khi khoảng không chứa 0.</figcaption></figure><ul class="pts">'
                      '<li>Lượt đo tốc độ <b>không gắn hook, không profiler</b>; lượt có profiler chỉ để phân rã</li>'
                      '<li>Warmup 15 vòng, đo 50 vòng và lấy P50, P99</li>'
                      '<li>Kiểm đầu ra mọi biến thể so với FP32 và đo năng lượng từ bộ đếm NVML</li>'
                      '<li>Đo trên 2 GPU là Colab T4 (L2 4 MB) và RTX 4060 Laptop (L2 32 MB)</li></ul></div>'))
    rows = []
    for m, lab in MODELS:
        for bs in (1, 32 if m != "bert_base" else 16):
            v = t8(D, m, bs, "fp16", "eager", "gpu_idle_pct")
            if v is not None:
                rows.append((f"{lab} · batch {bs}", v, "k-waste"))
    fig = hbars(rows, "%", w=760, vmax=100, nd=0, row_h=30, label_w=250) if rows else ""
    a32 = t8(D, "resnet50", 1, "fp32", "eager", "gpu_idle_pct")
    a16 = t8(D, "resnet50", 1, "fp16", "eager", "gpu_idle_pct")
    out.append(S("tri", "Ở batch 1, GPU phải ngồi chờ CPU phần lớn thời gian",
                 kick="Đo sạch mức Model · % thời gian GPU chờ",
                 body=f'<div class="grid2 wide"><div class="fig">{fig}</div><ul class="pts">'
                      f'<li>Với ResNet-50 batch 1, GPU chờ <b>{num(a16, 0, "%")}</b> ở FP16 và <b>{num(a32, 0, "%")}</b> ở FP32</li>'
                      '<li>Ở batch lớn, GPU có việc liên tục nên phần chờ gần như hết</li>'
                      '<li>Ba trang tới chỉ ra mỗi ca <b>nên chạy cấu hình nào</b></li></ul></div>',
                 src="FP16, chạy thường, RTX 4060 Laptop, PyTorch 2.14. Chờ = 1 − GPU bận ÷ P50 đo sạch; GPU bận từ trace riêng."))
    return out

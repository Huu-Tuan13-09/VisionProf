"""Trang 14–19 · Tuân: ca B YOLOv8n (đường đi dữ liệu, tối ưu), train TN6, luật RH chạy trên TN8, dashboard.
Trang 23–24 · Tuân đóng bài: CH10 so 2 GPU, kết luận."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

from bieu_do import before_after, fmt, hbars
from tra import MISSING, num, speed, t8

STAGES = [("disk_read", "Đọc đĩa"), ("decode", "Giải mã ảnh"), ("preprocess", "Tiền xử lý"),
          ("h2d_transfer", "Chép sang GPU"), ("model_forward", "Mô hình"), ("nms_postprocess", "NMS")]


def build(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    out = []
    t7 = D["tn7_t4"].get("fp32")
    if t7:
        base = t7["stages"]["cpu_baseline"]
        tot = sum(base.values())
        fig = hbars([(lab, base[k], "g-layout" if k == "preprocess" else "k-before" if k != "model_forward" else "k-busy")
                     for k, lab in STAGES], "ms", nd=1, note="Colab T4, FP32, batch 1, 128 ảnh coco128, 3 vòng × 50 lần.")
        out.append(S("tuan", "Ca B: trong một khung hình, mô hình chỉ chiếm một phần tư thời gian", step=3, ca="Ca B",
                     kick="Ca B · YOLOv8n · T3.2 đường đi dữ liệu 6 chặng",
                     body=f'<div class="grid2 wide"><div class="fig">{fig}</div><ul class="pts">'
                          f'<li>Tổng {fmt(tot, 1)} ms; <b>tiền xử lý {fmt(base["preprocess"], 1)} ms</b> trên CPU, lâu gấp đôi mô hình ({fmt(base["model_forward"], 1)} ms)</li>'
                          f'<li>Chép sang GPU chỉ {fmt(base["h2d_transfer"], 1)} ms: PCIe không phải chỗ nghẽn</li>'
                          '<li>Mỗi chặng đo bằng 2 đồng hồ (CPU bận, GPU CUDA Event) để thấy phần chạy chồng</li></ul></div>',
                     src="T3.1 PhaseTimer hai đồng hồ; đối chứng với chế độ synchronize() cũ."))
        out.append(_rules_slide(D, S))
        g = t7["gpu"]
        rows = [(lab, base[k], t7["stages"]["gpu_pipeline"][k]) for k, lab in STAGES if k in ("decode", "preprocess", "model_forward", "nms_postprocess")]
        par = t7["parity"]["gpu_pipeline"]
        out.append(S("tuan", f"Đưa tiền xử lý và NMS lên GPU: nhanh gấp {fmt(g['speedup'], 1)} lần, khung phát hiện giữ nguyên", step=5, ca="Ca B",
                     kick="Ca B · tối ưu ngoài mô hình, A/B có kiểm định",
                     body=f'<div class="grid2"><div class="fig">{before_after(rows, "ms", before="Tiền xử lý, NMS trên CPU", after="Tiền xử lý, NMS trên GPU")}</div><ul class="pts">'
                          f'<li>Cả khung: <b>{fmt(g["median_a_ms"], 1)} → {fmt(g["median_b_ms"], 1)} ms</b> ({fmt(g["speedup"], 2)}×), khoảng tin cậy 95% '
                          f'{fmt(g["ci_low_ms"], 1)}–{fmt(g["ci_high_ms"], 1)} ms, cả 3 vòng đều nhanh hơn</li>'
                          f'<li>Khung khớp bản CPU: <b>{par["matched_boxes"]}/{par["ref_total_boxes"]}</b> (IoU ≥ 0,9)</li>'
                          f'<li><code>pin_memory</code> + <code>non_blocking</code>: khoảng tin cậy chứa 0 (p = {fmt(t7["pinned"]["p_value"], 2)}). Chặng chép quá nhỏ để đáng sửa</li>'
                          '<li>Chặng mô hình dài thêm vì GPU giờ gánh cả tiền xử lý: tối ưu đúng chỗ nghẽn lớn nhất trước</li></ul></div>',
                     src="Mann-Whitney U và bootstrap 95% (ab_testing của TV3) trên 150 mẫu mỗi bên."))
    vr = [(lab, t8(D, "yolov8n", 1, "fp16", v, "p50_ms"), t8(D, "yolov8n", 1, "fp16", v, "gpu_idle_pct"))
          for v, lab in [("eager", "Chạy thường"), ("channels_last", "channels_last"), ("cuda_graph", "CUDA Graph"),
                         ("compile", "torch.compile"), ("cuda_graph+channels_last", "Graph + channels_last")]]
    vr = [r for r in vr if r[1]]
    fig = hbars([(lab, ms, "k-after" if "Graph" in lab else "k-before") for lab, ms, _ in vr], "ms", nd=2) if vr else MISSING
    e, best = (vr[0][1], min(r[1] for r in vr)) if vr else (None, None)
    out.append(S("tuan", "Ca B trong mô hình: cùng bệnh với ca A, cùng cách chữa", step=5, ca="Ca B",
                 kick="Ca B · YOLOv8n FP16 batch 1 · TN8 trên RTX 4060",
                 body=f'<div class="grid2 wide"><div class="fig">{fig}</div><ul class="pts">'
                      f'<li>Chạy thường: GPU chờ <b>{num(vr[0][2] if vr else None, 0, "%")}</b> mỗi vòng</li>'
                      f'<li>Cấu hình nhanh nhất nhanh gấp <b>{speed(e, best)}</b> chạy thường</li>'
                      '<li>Phần mô hình nhanh lên thì phần ngoài mô hình (trang trước) càng chiếm tỷ lệ lớn</li></ul></div>',
                 src="P50 từ lượt đo sạch TN8; GPU chờ từ trace riêng (T1.4)."))
    t6 = D["tn6_t4"]
    if t6:
        lab = {"adamw_default": "AdamW mặc định", "adamw_foreach": "AdamW foreach", "adamw_fused": "AdamW fused"}
        trs = "".join(f'<tr class="{"hl" if k == "adamw_fused_autocast" else ""}"><td>{lab[k.rsplit("_", 1)[0]]}</td><td>{"autocast FP16" if k.endswith("autocast") else "FP32"}</td>'
                      f'<td class="n">{fmt(v["opt_ms"], 1)}</td><td class="n">{fmt(v["step_ms"], 0)}</td><td class="n">{fmt(v["vram_mb"] / 1024, 2)} GB</td></tr>'
                      for k, v in t6.items())
        b, f = t6["adamw_default_fp32"], t6["adamw_fused_autocast"]
        out.append(S("tuan", "Huấn luyện cũng vậy: optimizer gộp kernel và autocast rút một bước train còn 40%",
                     kick="Mở rộng · T3.3 TN6 bản 2 · ResNet-50 train batch 32 · Colab T4",
                     body=f'<div class="grid2"><table class="t"><tr><th>Optimizer</th><th>Độ chính xác</th><th class="n">Optimizer (ms)</th>'
                          f'<th class="n">Cả bước (ms)</th><th class="n">VRAM</th></tr>{trs}</table><ul class="pts">'
                          f'<li><code>foreach</code>, <code>fused</code> gộp cập nhật của mọi tham số vào ít kernel: optimizer {fmt(b["opt_ms"], 1)} → {fmt(f["opt_ms"], 1)} ms</li>'
                          f'<li>Cả bước {fmt(b["step_ms"], 0)} → <b>{fmt(f["step_ms"], 0)} ms</b> ({speed(b["step_ms"], f["step_ms"])}), VRAM giảm theo</li>'
                          '<li>Mọi so sánh có khoảng tin cậy không chứa 0, 3 vòng xen kẽ</li></ul></div>',
                     src="tn6_v2_report.json; thời gian optimizer đo riêng bằng PhaseTimer."))
    out.append(S("tuan", "Dashboard: chọn một lượt đo là thấy luật nào bật, vì sao, và nên sửa bằng gì",
                 kick="Sản phẩm · T3.5 trang Chẩn đoán",
                 body='<div class="grid2 wide"><div class="fig" id="dash-shot">__DASH__</div><ul class="pts">'
                      '<li>Ảnh thật: ResNet-50 FP16 batch 1 trên RTX 4060. RH-01 báo GPU chờ 78,9% và gợi ý CUDA Graph, đúng cách đã sửa ở ca A</li>'
                      '<li>Trang “Ca nghiên cứu” nối đủ vòng: số mức Model, Roofline, giai đoạn, luật, trước → sau</li>'
                      '<li>Mở trực tiếp khi hỏi đáp: <code>streamlit run src/dashboard/app.py</code></li></ul></div>',
                 src="Chụp từ dashboard chạy ở máy, dữ liệu results/rtx4060_laptop/resnet50/TN8/bs1_fp16_eager."))
    return out


def _rules_slide(D: Dict[str, Any], S: Callable[..., str]) -> str:
    R = D["rules"]

    def count(rule: str, st: str) -> int:
        return sum(v.get(rule) == st for v in R.values())

    n = len(R)

    def hits(rule: str) -> str:
        f, w, sk = count(rule, "FAIL"), count(rule, "WARN"), count(rule, "SKIPPED")
        parts = [f"{f} lỗi"] + ([f"{w} cảnh báo"] if w else []) + ([f"{sk} thiếu số"] if sk else [])
        return " · ".join(parts)

    rh01 = [k for k, v in R.items() if v.get("RH-01") == "FAIL"]
    rh04 = [k for k, v in R.items() if v.get("RH-04") in ("WARN", "FAIL")]
    rh04_compile = all(k.endswith("_compile") for k in rh04)
    rows = [("RH-01 Nghẽn do gửi lệnh", hits("RH-01"), "CUDA Graph / compile",
             (f"Lỗi đúng ở {len(rh01)} cấu hình batch 1 chạy thường; các biến thể batch 1 còn lại hạ xuống cảnh báo. A/B ca A, B xác nhận nhanh hơn"
              if rh01 and all("bs1_" in k and k.endswith("_eager") for k in rh01) else f"Lỗi ở {len(rh01)} cấu hình"), "ok"),
            ("RH-02 Tensor Core dùng ít", hits("RH-02"), "channels_last",
             "Lỗi ở ResNet FP16 batch 1 chạy thường và CUDA Graph (đổi layout 22–25%); ResNet có channels_last thì luật tắt", "ok"),
            ("RH-03 Hạ xung", hits("RH-03"), "làm mát, khóa xung",
             "Bật ở mọi cấu hình: GPU laptop luôn chạm trần công suất mà xung vẫn 2520 MHz. <b>Báo nhầm</b>, cần sửa ngưỡng", "no"),
            ("RH-04 Năng lượng kém", hits("RH-04"), "biến thể J/ảnh thấp hơn",
             (f"Cả {len(rh04)} là torch.compile: số J đo lẫn lúc biên dịch lại. <b>Lỗi đo</b>, không phải phí thật" if rh04 and rh04_compile
              else f"{len(rh04)} cấu hình vượt ngưỡng"), "no" if rh04 else "mut"),
            ("RH-05 Vượt trần chưa giải thích", hits("RH-05"), "xem lý do T1.5",
             f"0 lần trên {n - count('RH-05', 'SKIPPED')} cấu hình có Roofline; biến thể tối ưu không phân rã được theo layer", "ok")]
    trs = "".join(f'<tr><td><b>{a}</b></td><td class="n">{b}</td><td>{c}</td><td class="{cls}">{d}</td></tr>' for a, b, c, d, cls in rows)
    return S("tuan", f"Bộ luật chạy trên {n} cấu hình TN8: 3 luật bật đúng chỗ, 2 luật lộ lỗi của chính phép đo", step=4,
             kick="Bước 4 · T3.4 luật phần cứng RH-01…05",
             body=f'<table class="t"><tr><th>Luật</th><th class="n">Kết quả</th><th>Gợi ý</th><th>Đối chiếu với số đo</th></tr>{trs}</table>',
             src=f"{n} cấu hình TN8 trên RTX 4060. RH-02 đọc thêm variant_kernels.json (T1.6), RH-05 đọc roofline.csv (T1.5).")


def build_end(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    g = D["giua_ky"]
    e32, e16 = t8(D, "resnet50", 1, "fp32", "eager", "p50_ms"), t8(D, "resnet50", 1, "fp16", "eager", "p50_ms")
    r7 = D["tn7_rtx"].get("fp32", {}).get("gpu")
    t7 = D["tn7_t4"].get("fp32", {}).get("gpu")
    pre = lambda d: d.get("fp32", {}).get("stages", {}).get("cpu_baseline", {}).get("preprocess")
    p_t4, p_rtx = pre(D["tn7_t4"]), pre(D["tn7_rtx"])
    ch7 = (f"Đổi: tiền xử lý trên CPU laptop chỉ {fmt(p_rtx, 1)} ms (Colab {fmt(p_t4, 1)} ms), hết chỗ để lấy lại"
           if r7 and p_rtx and p_t4 and r7["speedup"] < 1.5 else ("Giữ" if r7 else "—"))
    p16 = D["ab"].get("resnet50_bs1_eager_fp32_vs_fp16")  # A/B xen kẽ cùng phiên: tin hơn hai lượt TN8 đo riêng
    if p16:
        e32, e16 = p16["baseline_ms"], p16["treatment_ms"]
    v16 = ("Giữ: FP16 không nhanh hơn (A/B, khoảng tin cậy chứa 0)" if p16 and not p16["faster"] and e16 >= e32 * 0.97
           else "Giữ" if not p16 else "Đổi: FP16 nhanh hơn có ý nghĩa")
    rows = [("FP16 batch 1 không nhanh hơn FP32 (ResNet-50)", f'{fmt(g["resnet_bs1_fp16_ms"], 2)} vs {fmt(g["resnet_bs1_fp32_ms"], 2)} ms',
             f'{num(e16, 2)} vs {num(e32, 2)} ms', v16),
            ("Tiền xử lý + NMS lên GPU (YOLOv8n)", f'{fmt(t7["speedup"], 2)}×' if t7 else MISSING, f'{fmt(r7["speedup"], 2)}×' if r7 else MISSING, ch7),
            ("L2 cache", "4 MB", "32 MB", "Đổi: nhiều layer nằm gọn trong L2 hơn"),
            ("Winograd cho conv 3×3", "chưa kiểm tên kernel", "0 kernel", "Bác giả thuyết giữa kỳ")]
    trs = "".join(f"<tr><td>{a}</td><td class='n'>{b}</td><td class='n'>{c}</td><td>{d}</td></tr>" for a, b, c, d in rows)
    abA = D["ab"].get("resnet50_bs1_fp16_eager_vs_cg_cl")
    xa = abA["baseline_ms"] / abA["treatment_ms"] if abA else None
    xb = D["tn7_t4"].get("fp32", {}).get("gpu", {}).get("speedup")
    xs = sorted(x for x in (xa, xb) if x)
    gain = (f"{fmt(xs[0], 1)}–{fmt(xs[-1], 1)} lần" if len(xs) == 2 else f"{fmt(xs[0], 1)} lần") if xs else "nhiều lần"
    how = (f"ca A nhanh {fmt(xa, 1)} lần (A/B trên RTX 4060), ca B nhanh {fmt(xb, 1)} lần (Colab T4)" if xa and xb
           else "ca A, ca B nhanh hơn rõ")
    return [S("tuan", "CH10 · Kết luận nào còn đúng trên GPU thế hệ khác", step=6,
              kick="So 2 GPU · Colab T4 (Turing) và RTX 4060 Laptop (Ada)",
              body=f'<table class="t"><tr><th>Kết luận</th><th class="n">Colab T4</th><th class="n">RTX 4060</th><th>Giữ hay đổi</th></tr>{trs}</table>',
              src="T4: số giữa kỳ và TN7 của Tuân. RTX 4060: TN8, TN7, T1.3 chạy lại bằng đúng script đó (T1.7)."),
            S("tuan", f"Phần cứng phí ở chỗ chờ, chỗ đổi layout và ngoài mô hình. Sửa đúng chỗ lấy lại {gain}",
              kick="Kết luận",
              body='<div class="grid2 even"><ul class="pts">'
                   '<li><b>Phí ở đâu:</b> batch nhỏ thì GPU chờ CPU gửi lệnh; FP16 thêm kernel đổi layout; ứng dụng thật phí nhiều nhất ở tiền xử lý</li>'
                   '<li><b>Vì sao:</b> đo bằng trần thật của máy và tên kernel thật, không bằng số trên giấy</li>'
                   f'<li><b>Lấy lại bao nhiêu:</b> {how}, kết quả đầu ra giữ nguyên, có khoảng tin cậy</li>'
                   '<li><b>Phụ thuộc máy:</b> cùng một cách sửa lợi nhiều hay ít tùy chỗ nghẽn của từng máy: phải đo lại, không chép kết luận</li></ul>'
                   '<ul class="pts"><li><b>Hạn chế:</b> hook không chạy trong CUDA Graph; compile gộp layer; đồng hồ WSL nhanh 9%; GPU laptop chạm trần công suất; '
                   'TN8 trên T4 chưa chạy</li>'
                   '<li><b>Hướng tiếp:</b> mái L2 bằng Nsight Compute; INT8 trên T4; tự chọn cấu hình theo bảng khuyến nghị</li></ul></div>')]

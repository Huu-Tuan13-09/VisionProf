"""Trang 18–24 · Tuân: ca B YOLOv8n (đường đi dữ liệu, tối ưu có ảnh khung thật), luật RH dạng thẻ, dashboard, tổng hợp 3 ca.
build_end: so 2 GPU (Quân nói), kết luận, cảm ơn. Phụ lục: huấn luyện TN6."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import hinh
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
        out.append(S("tuan", "Ở ca B, mô hình chỉ chiếm một phần tư thời gian xử lý một khung hình", ca="Ca B",
                     kick="Ca B · YOLOv8n · đường đi dữ liệu 6 chặng",
                     body=f'<div class="grid2 wide"><div class="fig">{fig}</div><ul class="pts">'
                          f'<li>Tổng {fmt(tot, 1)} ms, trong đó <b>tiền xử lý trên CPU mất {fmt(base["preprocess"], 1)} ms</b>, lâu gấp đôi mô hình ({fmt(base["model_forward"], 1)} ms)</li>'
                          f'<li>Chép sang GPU chỉ mất {fmt(base["h2d_transfer"], 1)} ms nên PCIe không phải chỗ nghẽn</li></ul></div>',
                     src="PhaseTimer hai đồng hồ (CPU bận, GPU CUDA Event) để thấy phần chạy chồng; đối chứng với chế độ synchronize() cũ."))
        out.append(_rules_slide(D, S))
        g = t7["gpu"]
        rows = [(lab, base[k], t7["stages"]["gpu_pipeline"][k]) for k, lab in STAGES if k in ("decode", "preprocess", "model_forward", "nms_postprocess")]
        par = t7["parity"]["gpu_pipeline"]
        coco = hinh.coco_boxes("000000000074", w=400) or ""
        out.append(S("tuan", f"Đưa tiền xử lý và NMS lên GPU giúp nhanh gấp {fmt(g['speedup'], 1)} lần mà khung phát hiện vẫn giữ nguyên", ca="Ca B",
                     kick="Ca B · tối ưu ngoài mô hình, A/B có kiểm định",
                     body=f'<div class="grid2 even"><div class="fig">{before_after(rows, "ms", before="Trên CPU", after="Trên GPU")}'
                          f'<p class="lead" style="margin-top:1cqw">Cả khung <b>{fmt(g["median_a_ms"], 1)} → {fmt(g["median_b_ms"], 1)} ms</b>, '
                          f'mức giảm {fmt(g["ci_low_ms"], 1)}–{fmt(g["ci_high_ms"], 1)} ms (khoảng tin cậy 95%)</p></div>'
                          f'<figure class="media photo">{coco}<figcaption>Khung của bản GPU trên ảnh coco128 thật. Khớp bản CPU '
                          f'<b>{par["matched_boxes"]}/{par["ref_total_boxes"]}</b> khung (IoU ≥ 0,9, 50 ảnh).</figcaption></figure></div>',
                     src="Mann-Whitney U, bootstrap 95%, 150 mẫu mỗi bên, Colab T4. Số ms là trung vị (mỗi chặng lấy riêng nên cộng lại không bằng cả khung); "
                         f"hệ số {fmt(g['speedup'], 1)}× là tỉ số trung bình như báo cáo TN7."))
    vr = [(lab, t8(D, "yolov8n", 1, "fp16", v, "p50_ms"), t8(D, "yolov8n", 1, "fp16", v, "gpu_idle_pct"))
          for v, lab in [("eager", "Chạy thường"), ("channels_last", "channels_last"), ("cuda_graph", "CUDA Graph"),
                         ("compile", "torch.compile"), ("cuda_graph+channels_last", "Graph + channels_last")]]
    vr = [r for r in vr if r[1]]
    fig = hbars([(lab, ms, "k-after" if "Graph" in lab else "k-before") for lab, ms, _ in vr], "ms", w=760, nd=2, row_h=30, label_w=250) if vr else MISSING
    e, best = (vr[0][1], min(r[1] for r in vr)) if vr else (None, None)
    out.append(S("tuan", "Phần trong mô hình của ca B có cùng nguyên nhân nghẽn và cách sửa như ca A", ca="Ca B",
                 kick="Ca B · YOLOv8n FP16 batch 1 trên RTX 4060",
                 body=f'<div class="grid2 wide"><div class="fig">{fig}</div><ul class="pts">'
                      f'<li>Khi chạy thường, GPU chờ <b>{num(vr[0][2] if vr else None, 0, "%")}</b> mỗi vòng</li>'
                      f'<li>Cấu hình nhanh nhất nhanh gấp <b>{speed(e, best)}</b> chạy thường</li>'
                      '<li>Mô hình nhanh lên thì phần ngoài mô hình càng đáng sửa</li></ul></div>',
                 src="P50 lấy từ lượt đo sạch, còn GPU chờ từ trace riêng."))
    out.append(S("tuan", "Dashboard: chọn một lượt đo là thấy luật nào bật, vì sao, và nên sửa bằng gì",
                 kick="Sản phẩm · trang Chẩn đoán",
                 body='<figure class="media"><div class="crop" id="dash-crop" style="aspect-ratio:1550/340">__DASH__</div>'
                      '<figcaption>Ảnh thật lượt ResNet-50 FP16 batch 1 trên RTX 4060: luật nghẽn gửi lệnh RH-01 báo GPU chờ 78,9% và gợi ý CUDA Graph, '
                      'đúng cách đã sửa ở ca A. Mở trực tiếp khi hỏi đáp.</figcaption></figure>',
                 src="streamlit run src/dashboard/app.py · dữ liệu results/rtx4060_laptop/resnet50/TN8/bs1_fp16_eager."))
    out.extend(_tong_hop(D, S))
    return out


def _tong_hop(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    """Ba ca cạnh nhau, chỉ dùng số A/B có khoảng tin cậy (cùng phiên, xen kẽ)."""
    ab, t7 = D["ab"], D["tn7_t4"].get("fp32", {}).get("gpu")
    a, c = ab.get("resnet50_bs1_fp16_eager_vs_cg_cl"), ab.get("bert_base_bs1_fp16_eager_vs_compile")
    cards, xs = [], []
    for case, r, fix, src, waste in [
            ("Ca A · ResNet-50 FP16 batch 1", a, "CUDA Graph + channels_last", "RTX 4060", "GPU chờ CPU gửi lệnh và FP16 thêm kernel đổi layout"),
            ("Ca B · YOLOv8n FP32 cả khung", t7 and {"baseline_ms": t7["median_a_ms"], "treatment_ms": t7["median_b_ms"], "x": t7["speedup"]},
             "tiền xử lý, NMS lên GPU", "Colab T4", "Tiền xử lý trên CPU lâu gấp đôi mô hình"),
            ("Ca C · BERT-base FP16 batch 1", c, "torch.compile", "RTX 4060", "Tensor Core đã dùng tốt, chỉ còn chờ ở batch 1")]:
        if not r:
            continue
        x = r.get("x") or r["baseline_ms"] / r["treatment_ms"]  # ca B: hệ số trong báo cáo TN7, khớp tiêu đề trang 22
        xs.append(x)
        cards.append(f'<div class="kpi"><span>{case}</span><strong>{fmt(r["baseline_ms"], 1)} → {fmt(r["treatment_ms"], 1)} ms</strong>'
                     f'<em>{fix} · {fmt(x, 1)}× · {src}</em><p>{waste}</p></div>')
    if not cards:
        return []
    rng = f"{fmt(min(xs), 1)}\u2060–\u2060{fmt(max(xs), 1)} lần" if len(xs) > 1 else f"{fmt(xs[0], 1)} lần"  # nối chữ: không ngắt dòng giữa khoảng
    return [S("tuan", f"Sửa đúng chỗ phí giúp nhanh {rng} mà đầu ra giữ nguyên",
              kick="Tổng hợp ba ca · trước → sau",
              body=f'<div class="kpis cases">{"".join(cards)}</div>',
              src="Chỉ dùng số A/B xen kẽ cùng phiên, khoảng tin cậy 95% không chứa 0, nên ms khác bảng TN8 đo riêng. Ca C còn nhanh 4,9× với CUDA Graph theo TN8, chưa kiểm bằng A/B.")]


def appendix(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    t6 = D["tn6_t4"]
    if t6:
        lab = {"adamw_default": "AdamW mặc định", "adamw_foreach": "AdamW foreach", "adamw_fused": "AdamW fused"}
        trs = "".join(f'<tr class="{"hl" if k == "adamw_fused_autocast" else ""}"><td>{lab[k.rsplit("_", 1)[0]]}</td><td>{"autocast FP16" if k.endswith("autocast") else "FP32"}</td>'
                      f'<td class="n">{fmt(v["opt_ms"], 1)}</td><td class="n">{fmt(v["step_ms"], 0)}</td><td class="n">{fmt(v["vram_mb"] / 1024, 2)} GB</td></tr>'
                      for k, v in t6.items())
        b, f = t6["adamw_default_fp32"], t6["adamw_fused_autocast"]
        return [S("tuan", "Huấn luyện cũng vậy: optimizer gộp kernel và autocast rút một bước train còn 40%",
                     kick="Hỏi đáp · mở rộng sang huấn luyện, ResNet-50 batch 32, Colab T4",
                     body=f'<div class="grid2"><table class="t"><tr><th>Optimizer</th><th>Độ chính xác</th><th class="n">Optimizer (ms)</th>'
                          f'<th class="n">Cả bước (ms)</th><th class="n">VRAM</th></tr>{trs}</table><ul class="pts">'
                          f'<li><code>foreach</code>, <code>fused</code> gộp cập nhật của mọi tham số vào ít kernel: optimizer {fmt(b["opt_ms"], 1)} → {fmt(f["opt_ms"], 1)} ms</li>'
                          f'<li>Cả bước {fmt(b["step_ms"], 0)} → <b>{fmt(f["step_ms"], 0)} ms</b> ({speed(b["step_ms"], f["step_ms"])}), VRAM giảm theo</li>'
                          '<li>Mọi so sánh có khoảng tin cậy không chứa 0, 3 vòng xen kẽ</li></ul></div>',
                     src="tn6_v2_report.json; thời gian optimizer đo riêng bằng PhaseTimer.")]
    return []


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
    lay = [float(r["layout_pct"]) for r in D["variant_kernels"] if f'{r["model"]}/bs{r["batch_size"]}_{r["precision"]}_{r["variant"]}' in
           {k for k, v in R.items() if v.get("RH-02") == "FAIL"}]  # % đổi layout thật của các cấu hình RH-02 bắt
    lay_rng = f"{fmt(min(lay), 0)}–{fmt(max(lay), 0)}%" if lay else "trên 20%"
    rows = [("RH-01 Nghẽn do gửi lệnh", hits("RH-01"), "CUDA Graph / compile",
             (f"Lỗi đúng ở {len(rh01)} cấu hình batch 1 chạy thường; các biến thể batch 1 còn lại hạ xuống cảnh báo. A/B ca A, B xác nhận nhanh hơn"
              if rh01 and all("bs1_" in k and k.endswith("_eager") for k in rh01) else f"Lỗi ở {len(rh01)} cấu hình"), "ok"),
            ("RH-02 Tensor Core dùng ít", hits("RH-02"), "channels_last",
             f"Lỗi ở ResNet FP16 batch 1 chạy thường và CUDA Graph (đổi layout {lay_rng}); ResNet có channels_last thì luật tắt", "ok"),
            ("RH-03 Hạ xung", hits("RH-03"), "làm mát, khóa xung",
             "Bật ở mọi cấu hình: GPU laptop luôn chạm trần công suất mà xung vẫn 2520 MHz. <b>Báo nhầm</b>, cần sửa ngưỡng", "no"),
            ("RH-04 Năng lượng kém", hits("RH-04"), "biến thể J/ảnh thấp hơn",
             (f"Cả {len(rh04)} là torch.compile: số J đo lẫn lúc biên dịch lại. <b>Lỗi đo</b>, không phải phí thật" if rh04 and rh04_compile
              else f"{len(rh04)} cấu hình vượt ngưỡng"), "no" if rh04 else "mut"),
            ("RH-05 Vượt trần chưa giải thích", hits("RH-05"), "xem lý do T1.5",
             f"0 lần trên {n - count('RH-05', 'SKIPPED')} cấu hình có Roofline; biến thể tối ưu không phân rã được theo layer", "ok")]
    short = {"RH-01": (f"Bắt đúng {len(rh01)} cấu hình batch 1 chạy thường, A/B xác nhận sửa được", "đúng chỗ"),
             "RH-02": (f"ResNet FP16 đổi layout {lay_rng}, tắt khi có channels_last", "đúng chỗ"),
             "RH-05": (f"Không bật lần nào trên {n - count('RH-05', 'SKIPPED')} cấu hình có Roofline", "đúng"),
             "RH-03": ("Xung vẫn 2520 MHz khi chạm trần công suất, cần sửa ngưỡng", "báo nhầm"),
             "RH-04": (f"Cả {len(rh04)} đều là torch.compile, bị đo lẫn năng lượng lúc biên dịch" if rh04 and rh04_compile
                       else f"{len(rh04)} cấu hình vượt ngưỡng", "lỗi đo")}
    names = {r[0][:5]: r[0][6:] for r in rows}

    def card(k: str) -> str:
        txt, verdict = short[k]
        cls = "ok" if verdict.startswith("đúng") else "no"
        pill = f'<span class="pill {cls}">{verdict}</span>' if cls == "no" else ""  # nhóm "Bật đúng chỗ" đã nói chữ "đúng"
        return (f'<div class="card {cls}"><b>{k} · {names[k]}</b>{pill}'
                f'<em>{" · ".join(hits(k).split(" · ")[:2]) if count(k, "WARN") else hits(k).split(" · ")[0]}</em><p>{txt}</p></div>')  # có cảnh báo thì hiện cả cảnh báo
    body = ('<p class="colh on">Bật đúng chỗ</p><div class="cards">' + "".join(card(k) for k in ("RH-01", "RH-02", "RH-05")) + '</div>'
            '<p class="colh">Lộ lỗi của chính phép đo</p><div class="cards">' + "".join(card(k) for k in ("RH-03", "RH-04")) + '</div>')
    return S("tuan", f"Trên {n} cấu hình đo, 3 luật bật đúng chỗ và 2 luật lộ lỗi của chính phép đo",
             kick="Luật chẩn đoán phần cứng", body=body,
             src=f"{n} cấu hình đo trên RTX 4060; luật RH-02 dùng thêm bảng kernel theo biến thể, RH-05 dùng Roofline.")


def build_end(D: Dict[str, Any], S: Callable[..., str]) -> List[str]:
    g = D["giua_ky"]
    e32, e16 = t8(D, "resnet50", 1, "fp32", "eager", "p50_ms"), t8(D, "resnet50", 1, "fp16", "eager", "p50_ms")
    r7 = D["tn7_rtx"].get("fp32", {}).get("gpu")
    t7 = D["tn7_t4"].get("fp32", {}).get("gpu")
    pre = lambda d: d.get("fp32", {}).get("stages", {}).get("cpu_baseline", {}).get("preprocess")
    p_t4, p_rtx = pre(D["tn7_t4"]), pre(D["tn7_rtx"])
    ch7 = (("Đổi", f"CPU laptop tiền xử lý chỉ {fmt(p_rtx, 1)} ms (Colab {fmt(p_t4, 1)} ms)")
           if r7 and p_rtx and p_t4 and r7["speedup"] < 1.5 else ("Giữ", "") if r7 else ("—", ""))
    p16 = D["ab"].get("resnet50_bs1_eager_fp32_vs_fp16")  # A/B xen kẽ cùng phiên: tin hơn hai lượt TN8 đo riêng
    if p16:
        e32, e16 = p16["baseline_ms"], p16["treatment_ms"]
    v16 = (("Giữ", "khoảng tin cậy A/B chứa 0") if p16 and not p16["faster"] and e16 >= e32 * 0.97
           else ("Giữ", "") if not p16 else ("Đổi", "FP16 nhanh hơn có ý nghĩa"))
    rows = [("FP16 batch 1 không nhanh hơn FP32 (ResNet-50)", f'{fmt(g["resnet_bs1_fp16_ms"], 2)} vs {fmt(g["resnet_bs1_fp32_ms"], 2)} ms',
             f'{num(e16, 2)} vs {num(e32, 2)} ms', v16),
            ("Tiền xử lý + NMS lên GPU (YOLOv8n)", f'{fmt(t7["speedup"], 2)}×' if t7 else MISSING, f'{fmt(r7["speedup"], 2)}×' if r7 else MISSING, ch7),
            ("L2 cache", "4 MB", "32 MB", ("Đổi", "nhiều layer nằm gọn trong L2 hơn")),
            ("Winograd cho conv 3×3", "chưa kiểm tên kernel", "0 kernel", ("Bác", "giả thuyết giữa kỳ"))]
    pill = {"Giữ": "ok", "Đổi": "warn", "Bác": "no"}
    trs = "".join(f"<tr><td>{a}</td><td class='n'>{b}</td><td class='n'>{c}</td>"
                  f"<td><span class='{pill.get(v, '')}'>{v}</span> {why}</td></tr>" for a, b, c, (v, why) in rows)
    fig = (hbars([("Colab T4", p_t4, "k-waste"), ("RTX 4060 Laptop", p_rtx, "k-before")], "ms", w=420, row_h=44, label_w=150)
           if p_t4 and p_rtx else "")
    fig = (f'<figure class="media plain">{fig}<figcaption>Tiền xử lý YOLOv8n trên CPU, ms mỗi ảnh: '
           'CPU laptop nhanh nên dời lên GPU không còn lợi</figcaption></figure>') if fig else ""
    return [S("quan", "Kết luận nào còn đúng trên GPU thế hệ khác?",
              kick="So 2 GPU · Colab T4 (Turing) và RTX 4060 Laptop (Ada)",
              body=f'<div class="grid2 wide"><table class="t"><tr><th>Kết luận</th><th class="n">Colab T4</th><th class="n">RTX 4060</th>'
                   f'<th>Giữ hay đổi</th></tr>{trs}</table>{fig}</div>',
              src="Số T4 lấy từ giữa kỳ và bài đo đường đi dữ liệu của Tuân; RTX 4060 chạy lại đúng các script đó."),
            S("tuan", "Sửa đúng chỗ chờ, chỗ đổi layout và phần ngoài mô hình giúp chạy nhanh hơn mà đầu ra giữ nguyên",
              kick="Kết luận",
              body='<div class="cards big">'
                   '<div class="card"><b>Bài học</b><p>Phải dựa vào trần đo thật và tên kernel thật.</p>'
                   '<p>Sang máy khác cần đo lại, không chép kết luận cũ.</p></div>'
                   '<div class="card no"><b>Hạn chế</b><p>GPU laptop dễ chạm trần công suất.</p><p>Luật RH-03 và RH-04 còn báo nhầm.</p></div>'
                   '<div class="card next"><b>Hướng tiếp theo</b><p>Nhóm sẽ đo mái L2 bằng Nsight Compute và thử INT8 trên T4.</p>'
                   '<p>Sửa ngưỡng hai luật RH-03, RH-04.</p></div></div>'),
            S("tuan", "Cảm ơn thầy cô đã lắng nghe", cls="thanks dark", kick="Hỏi đáp",
              lead="Mời hội đồng đặt câu hỏi. Các trang phụ lục phía sau có cách đo trần, hạn chế của phép đo, thí nghiệm L2, "
                   "phần huấn luyện và bảng TN8 đầy đủ; dashboard mở trực tiếp được.",
              body='<div class="team">'
                   '<div style="--c:var(--tri)"><b>Trương Công Trí</b>Mức Model</div>'
                   '<div style="--c:var(--quan)"><b>Võ Trần Anh Quân</b>Mức Layer → Kernel</div>'
                   '<div style="--c:var(--tuan)"><b>Phạm Hữu Tuân</b>Mức Giai đoạn</div></div>')]


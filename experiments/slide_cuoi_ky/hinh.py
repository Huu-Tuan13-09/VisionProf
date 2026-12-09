"""Hình thật cho slide, vẽ thẳng từ dữ liệu đo (SVG nội tuyến, ảnh nhúng base64): không ảnh minh họa bịa.

- gpu_timeline: kernel thật của một vòng (variant_kernels.csv.gz, T1.6), thấy khe GPU rảnh trước → sau.
- coco_boxes: ảnh coco128 + khung YOLOv8n thật (anh/coco_khung.json do anh_that.py ghi).
- roofline_scatter: mỗi lần gọi layer là một điểm, dưới mái DRAM và mái L2 đo thật.
- kien_truc: sơ đồ các khối mã của VisionProf (src/).
"""

from __future__ import annotations

import base64
import csv
import gzip
import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
ANH = ROOT / "docs" / "slide_cuoi_ky" / "anh"
TN8 = ROOT / "results" / "rtx4060_laptop"
DIMS = {"000000000074": (640, 426), "000000000136": (480, 360)}  # ffprobe ảnh trong anh/
GROUP = {"tensor_core": "g-tc", "layout": "g-layout", "elementwise": "g-elem", "cuda_core_gemm": "g-other"}


def data_uri(path: Path) -> str:
    mime = "image/jpeg" if path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def _f(x: float, nd: int = 1) -> str:
    return f"{x:,.{nd}f}".replace(",", " ").replace(".", ",")


def step_kernels(model: str, run: str, target_ms: Optional[float] = None,
                 busy_ms: Optional[float] = None) -> Optional[List[Tuple[float, float, str]]]:
    """(bắt đầu µs, dài µs, nhóm) của một vòng trong trace T1.6. Có busy_ms (GPU bận theo bảng TN8): trong các vòng
    không dài hơn P50 đo sạch, lấy vòng có GPU bận gần busy_ms nhất, để hình khớp số trong bảng. Chỉ có target_ms:
    vòng dài gần P50 nhất; không có gì: vòng trung vị. Trace có profiler nên từng vòng dao động."""
    p = TN8 / model / "TN8" / run / "variant_kernels.csv.gz"
    if not p.exists():
        return None
    steps: Dict[str, list] = defaultdict(list)
    with gzip.open(p, "rt") as fh:
        for r in csv.DictReader(fh):
            steps[r["step"]].append((float(r["start_us"]), float(r["dur_us"]), r["group"]))
    norm = []
    for k in steps.values():
        t0 = min(s for s, _, _ in k)
        norm.append([(s - t0, d, g) for s, d, g in k])
    norm.sort(key=lambda k: timeline_stats(k)[0])
    if target_ms is None:
        return norm[(len(norm) - 1) // 2]
    if busy_ms is not None:
        fit = [k for k in norm if timeline_stats(k)[0] <= target_ms * 1.02] or norm
        return min(fit, key=lambda k: abs(timeline_stats(k)[1] - busy_ms))
    return min(norm, key=lambda k: abs(timeline_stats(k)[0] - target_ms))


def timeline_stats(kernels: List[Tuple[float, float, str]]) -> Tuple[float, float]:
    """(độ dài vòng ms, GPU bận ms = hợp các khoảng kernel)."""
    span = max(s + d for s, d, _ in kernels) / 1000
    busy, end = 0.0, -1.0
    for s, d, _ in sorted(kernels):
        if s + d > end:
            busy += s + d - max(s, end)
            end = s + d
    return span, busy / 1000


def gpu_timeline(rows: List[tuple], w: int = 1180, hero: bool = False) -> str:
    """Mỗi hàng (nhãn, kernel[, P50 ms, GPU bận ms]) là một vòng suy luận trên cùng thang ms; nền nhạt là lúc GPU rảnh,
    vạch màu là kernel. Có P50 thì hàng dài đúng P50 đo sạch (phần sau kernel cuối là lúc GPU chờ) và số lấy từ bảng."""
    rows = [(r[0], r[1], *(r[2:] if len(r) > 2 else timeline_stats(r[1]))) for r in rows]
    rows = [(lab, k, max(tot, timeline_stats(k)[0]), busy) for lab, k, tot, busy in rows]
    lab_w, right_w, row_h, gap, top = (0, 0, 26, 10, 0) if hero else (300, 250, 46, 30, 8)
    span = max(tot for _, _, tot, _ in rows)
    sx = (w - lab_w - right_w) / (span * 1000)
    h = top + len(rows) * (row_h + gap) + (0 if hero else 64)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Dòng thời gian kernel GPU trong một vòng suy luận">']
    for i, (lab, k, sp, busy) in enumerate(rows):
        y = top + i * (row_h + gap)
        out.append(f'<rect class="k-idle-bg" x="{lab_w}" y="{y}" width="{sp * 1000 * sx:.1f}" height="{row_h}" rx="3"/>')
        for s, d, g in k:
            out.append(f'<rect class="{GROUP.get(g, "g-other")}" x="{lab_w + s * sx:.2f}" y="{y}" width="{max(d * sx, .9):.2f}" height="{row_h}"/>')
        if not hero:
            out.append(f'<text class="t-1" x="{lab_w - 16}" y="{y + row_h / 2 + 7}" text-anchor="end" font-size="20" font-weight="600">{escape(lab)}</text>')
            out.append(f'<text class="t-1" x="{lab_w + sp * 1000 * sx + 14}" y="{y + row_h / 2 - 3}" font-size="20" font-weight="700">{_f(sp)} ms</text>')
            out.append(f'<text class="t-2" x="{lab_w + sp * 1000 * sx + 14}" y="{y + row_h / 2 + 20}" font-size="16">GPU bận {_f(busy)} ms ({busy / sp * 100:.0f}%)</text>')
    if not hero:
        ya = top + len(rows) * (row_h + gap) - gap + 8
        for t in range(0, int(span) + 1, 2):
            x = lab_w + t * 1000 * sx
            out.append(f'<line class="k-axis" x1="{x:.1f}" x2="{x:.1f}" y1="{ya - 4}" y2="{ya + 2}"/>'
                       f'<text class="t-3" x="{x:.1f}" y="{ya + 22}" text-anchor="middle" font-size="16">{t} ms</text>')
        lx, ly = lab_w, ya + 50
        for cls, name in [("g-tc", "Tensor Core"), ("g-layout", "Đổi layout"), ("g-elem", "Phép từng phần tử"), ("k-idle-bg", "GPU rảnh, chờ CPU")]:
            out.append(f'<rect class="{cls}" x="{lx}" y="{ly - 14}" width="18" height="18" rx="2"/>'
                       f'<text class="t-2" x="{lx + 26}" y="{ly}" font-size="17">{name}</text>')
            lx += 60 + len(name) * 9
    return "".join(out) + "</svg>"


def coco_boxes(stem: str, run: str = "gpu_pipeline", w: int = 640, min_score: float = 0.4) -> Optional[str]:
    """Ảnh coco128 và khung YOLOv8n thật (tọa độ trên ảnh 640×640 kéo giãn → về ảnh gốc).
    w = bề rộng ảnh khi hiện trên slide 1280 px, để nhãn khung ra đúng ~15 px."""
    meta_p, img_p = ANH / "coco_khung.json", ANH / f"coco_{stem}.jpg"
    if not (meta_p.exists() and img_p.exists()):
        return None
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    names, dets = meta["names"], meta["images"][stem][run]
    iw, ih = DIMS[stem]  # cỡ ảnh nhúng (đã thu nhỏ, giữ tỉ lệ ảnh gốc)
    sx, sy, s = iw / 640, ih / 640, w / iw * 1.07
    out = [f'<svg viewBox="0 0 {iw} {ih}" role="img" aria-label="Ảnh coco128 với khung phát hiện YOLOv8n">',
           f'<image href="{data_uri(img_p)}" width="{iw}" height="{ih}"/>']
    for d in dets:
        if d["score"] < min_score:
            continue
        x1, y1, x2, y2 = d["box"]
        x, y, bw, bh = x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy
        lab = f'{names.get(str(d["class_id"]), d["class_id"])} {d["score"]:.2f}'
        out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="none" stroke="#FFD23F" stroke-width="{3 / s:.1f}"/>'
                   f'<rect x="{x:.1f}" y="{max(y - 24 / s, 0):.1f}" width="{(len(lab) * 8.6 + 10) / s:.1f}" height="{24 / s:.1f}" fill="#FFD23F"/>'
                   f'<text x="{x + 5 / s:.1f}" y="{max(y - 24 / s, 0) + 17 / s:.1f}" font-size="{15 / s:.1f}" font-weight="600" fill="#14161B">{escape(lab)}</text>')
    return "".join(out) + "</svg>"


def coco_parity() -> Optional[Dict[str, int]]:
    p = ANH / "coco_khung.json"
    if not p.exists():
        return None
    im = json.loads(p.read_text(encoding="utf-8"))["images"]
    return {"images": len(im), "matched": sum(v["parity"]["matched_boxes"] for v in im.values()),
            "total": sum(v["parity"]["ref_total_boxes"] for v in im.values())}


def roofline_scatter(run: str, dram_gbs: float, l2_gbs: float, w: int = 640, h: int = 320) -> Optional[str]:
    """Log–log: cường độ số học (FLOP/byte) × GFLOP/s đạt được; mái DRAM, mái L2 và đỉnh Tensor Core đo thật."""
    p = TN8 / "resnet50" / "TN8" / run / "roofline.csv"
    if not p.exists():
        return None
    rows = [r for r in csv.DictReader(p.open()) if float(r["flops"] or 0) > 0]
    peak = float(rows[0]["peak_gflops"])
    x0, x1, y0, y1 = -1.2, 3.2, 0.5, 4.9  # log10; trên đỉnh chừa chỗ cho nhãn
    L, R, T, B = 74, 18, 14, 58
    X = lambda ai: L + (math.log10(ai) - x0) / (x1 - x0) * (w - L - R)
    Y = lambda g: T + (y1 - math.log10(g)) / (y1 - y0) * (h - T - B)
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Roofline ResNet-50 trên RTX 4060">']
    for e in range(-1, 4):
        out.append(f'<line class="k-grid" x1="{X(10 ** e):.1f}" x2="{X(10 ** e):.1f}" y1="{T}" y2="{h - B}"/>'
                   f'<text class="t-3" x="{X(10 ** e):.1f}" y="{h - B + 22}" text-anchor="middle" font-size="15">{10 ** e:g}</text>')
    for e in range(1, 5):
        out.append(f'<line class="k-grid" x1="{L}" x2="{w - R}" y1="{Y(10 ** e):.1f}" y2="{Y(10 ** e):.1f}"/>'
                   f'<text class="t-3" x="{L - 8}" y="{Y(10 ** e) + 5:.1f}" text-anchor="end" font-size="15">{10 ** e:,}</text>'.replace(",", " "))
    for bw, name in ((dram_gbs, f"mái DRAM {dram_gbs:.0f} GB/s"), (l2_gbs, f"mái L2 {l2_gbs / 1000:.1f} TB/s".replace(".", ","))):
        ridge = peak / bw
        a = 10 ** x0
        out.append(f'<polyline class="k-roof" fill="none" points="{X(a):.1f},{Y(max(a * bw, 10 ** y0)):.1f} {X(ridge):.1f},{Y(peak):.1f} {X(10 ** x1):.1f},{Y(peak):.1f}"/>')
        # nhãn nằm trên đoạn dốc ở vùng 1–10 FLOP/byte (không có điểm nào), nghiêng đúng góc của mái
        xa, ang = (1.2 if bw == dram_gbs else 0.9), math.degrees(math.atan((h - T - B) / (y1 - y0) / ((w - L - R) / (x1 - x0))))
        out.append(f'<text class="t-2" x="{X(xa):.1f}" y="{Y(xa * bw) - 8:.1f}" font-size="15" transform="rotate(-{ang:.1f} {X(xa):.1f} {Y(xa * bw) - 8:.1f})">{name}</text>')
    tf = f"{peak / 1000:.1f}".replace(".", ",")  # phẩy thập phân chỉ trong chữ, không đụng tọa độ SVG
    out.append(f'<text class="t-2" x="{w - R - 4}" y="{Y(peak) - 8:.1f}" text-anchor="end" font-size="15">đỉnh FP16 Tensor Core {tf} TFLOP/s</text>')
    for r in rows:
        ai, g = float(r["arithmetic_intensity"]), float(r["achieved_gflops"])
        cls = "g-layout" if r["over_roof"] == "True" else "k-after"
        out.append(f'<circle class="{cls}" cx="{X(max(ai, 10 ** x0)):.1f}" cy="{Y(max(g, 10 ** y0)):.1f}" r="5" fill-opacity=".8"/>')
    out.append(f'<text class="t-3" x="{(L + w - R) / 2}" y="{h - 8}" text-anchor="middle" font-size="15">FLOP mỗi byte (log)</text>'
               f'<text class="t-3" x="16" y="{(T + h - B) / 2}" text-anchor="middle" font-size="15" transform="rotate(-90 16 {(T + h - B) / 2})">GFLOP/s (log)</text>')
    return "".join(out) + "</svg>"


def kien_truc(w: int = 1180, h: int = 400) -> str:
    """Bốn tầng mã của VisionProf: đo → lưu → phân tích → hiển thị; ai phụ trách khối nào."""
    cols = [("Chạy, đo", [("src/model · zoo", "TN8: 3 mô hình × 5 biến thể, ms, J/ảnh", "tri"),
                          ("src/layer", "hook layer, kernel, trần đo, Roofline", "quan"),
                          ("src/phase", "6 chặng dữ liệu, PhaseTimer 2 đồng hồ", "tuan")]),
            ("Lưu", [("results/…/TN*", "manifest, hash, env: mỗi lượt đo kiểm lại được", "all")]),
            ("Phân tích", [("src/analyzer/rules", "luật RH-01…05 đọc số của cả 3 mức", "tuan"),
                           ("src/analyzer/ab_testing", "A/B xen kẽ, khoảng tin cậy 95%", "tuan"),
                           ("scripts/build_c2", "bảng khuyến nghị cấu hình", "tri")]),
            ("Hiển thị", [("src/dashboard", "Streamlit: Chẩn đoán, Ca nghiên cứu", "tuan")])]
    cw, gx = (w - 3 * 46) / 4, 46
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Kiến trúc VisionProf">']
    for i, (head, boxes) in enumerate(cols):
        x = i * (cw + gx)
        out.append(f'<text class="t-3" x="{x}" y="20" font-size="16" font-weight="600" letter-spacing=".04em">{escape(head.upper())}</text>')
        bh = (h - 44 - 12 * (len(boxes) - 1)) / len(boxes)
        for j, (name, desc, who) in enumerate(boxes):
            y = 36 + j * (bh + 12)
            out.append(f'<rect class="k-idle-bg" x="{x}" y="{y:.1f}" width="{cw:.1f}" height="{bh:.1f}" rx="6"/>'
                       f'<rect class="who-{who}" x="{x}" y="{y:.1f}" width="5" height="{bh:.1f}" rx="2"/>'
                       f'<text class="t-1" x="{x + 18}" y="{y + 30:.1f}" font-size="21" font-weight="600">{escape(name)}</text>')
            words, line, ly = desc.split(), "", y + 60
            for wd in words:  # xuống dòng tay theo bề rộng ô
                if len(line) + len(wd) > cw / 10.4:
                    out.append(f'<text class="t-2" x="{x + 18}" y="{ly:.1f}" font-size="18">{escape(line)}</text>')
                    line, ly = wd, ly + 25
                else:
                    line = f"{line} {wd}".strip()
            out.append(f'<text class="t-2" x="{x + 18}" y="{ly:.1f}" font-size="18">{escape(line)}</text>')
        if i < 3:
            ax = x + cw + 8
            out.append(f'<path class="k-arrow" d="M{ax} {h / 2 + 10} h{gx - 16} m-8 -7 l8 7 l-8 7" fill="none" stroke-width="2.4"/>')
    return "".join(out) + "</svg>"


def ab_order(rounds: int = 3, w: int = 560, h: int = 150) -> str:
    """Thứ tự đo A/B xen kẽ A-B-B-A trong cùng phiên: nhiệt, xung nhịp trôi thì hai bên chịu như nhau."""
    cell, gap, top = (w - 20) / (rounds * 4), 6, 40
    out = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Thứ tự đo A-B-B-A">',
           '<text class="t-3" x="0" y="20" font-size="16">thời gian trong một phiên đo →</text>']
    for r in range(rounds):
        for j, ab in enumerate("ABBA"):
            x = (r * 4 + j) * cell + (r * 6)
            cls = "k-before" if ab == "A" else "k-after"
            out.append(f'<rect class="{cls}" x="{x:.1f}" y="{top}" width="{cell - gap:.1f}" height="54" rx="4"/>'
                       f'<text x="{x + (cell - gap) / 2:.1f}" y="{top + 36}" text-anchor="middle" font-size="22" font-weight="700" fill="#fff">{ab}</text>')
        out.append(f'<text class="t-3" x="{(r * 4 + 2) * cell + r * 6 - gap / 2:.1f}" y="{top + 84}" text-anchor="middle" font-size="16">vòng {r + 1}</text>')
    return "".join(out) + "</svg>"

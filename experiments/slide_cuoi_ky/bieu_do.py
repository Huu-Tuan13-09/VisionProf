"""SVG cho bài nói kỹ thuật: chữ Be Vietnam Pro, nét nhẹ, màu dữ liệu theo token.

Giữ API biểu đồ và lớp g-*, k-*, t-*; baseline xám, tối ưu cobalt.
"""

from __future__ import annotations

import math
import textwrap
from html import escape
from typing import List, Optional, Sequence, Tuple

GROUP_CLASS = {"tensor_core": "g-tc", "layout": "g-layout", "elementwise": "g-elem",
               "cuda_core_gemm": "g-cuda", "other": "g-other"}
GROUP_LABEL = {"tensor_core": "Tensor Core", "layout": "Đổi layout", "elementwise": "Từng phần tử",
               "cuda_core_gemm": "CUDA core GEMM", "other": "Khác"}
GROUP_ORDER = ["tensor_core", "cuda_core_gemm", "layout", "elementwise", "other"]
TEXT_SIZE, SMALL_SIZE = 18.5, 16.0


def fmt(v: float, nd: int = 1) -> str:
    """Số kiểu Việt: phẩy thập phân."""
    return f"{v:,.{nd}f}".replace(",", " ").replace(".", ",")


def withunit(v: float, nd: int, unit: str) -> str:
    """Ghép số và đơn vị, không thêm khoảng trắng trước %."""
    return fmt(v, nd) + ("" if unit in ("", "%") else " ") + unit


def _t(x: float, y: float, s: str, cls: str = "t-2", anchor: str = "start", size: float = TEXT_SIZE, weight: int = 400) -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" class="{cls}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" dominant-baseline="middle">{escape(s)}</text>')


def _svg(w: int, h: float, body: str, label: str) -> str:
    return (f'<svg viewBox="0 0 {w} {math.ceil(h)}" role="img" aria-label="{escape(label)}" '
            f'preserveAspectRatio="xMidYMid meet" font-family="Be Vietnam Pro, sans-serif">{body}</svg>')


def _bar(x: float, y: float, w: float, h: float, cls: str, r: float = 3) -> str:
    return f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" rx="{min(r, 3)}"/>'


def _lines(s: str, width: float, size: float = TEXT_SIZE) -> List[str]:
    return textwrap.wrap(s, max(1, int(width / (.61 * size))), break_long_words=True, break_on_hyphens=False) or [""]


def _label_width(labels: Sequence[str], minimum: float, w: float) -> float:
    needed = max((len(s) * TEXT_SIZE * .61 + 18 for s in labels), default=minimum)
    return max(minimum, min(w * .43, needed))


def _label(x: float, y: float, lines: Sequence[str], size: float = TEXT_SIZE, anchor: str = "end") -> str:
    return "".join(_t(x, y + (i - (len(lines) - 1) / 2) * size * 1.2, s, "t-1", anchor, size) for i, s in enumerate(lines))


def _scale(value: float) -> Tuple[float, float]:
    rough = max(value, 1) / 4
    power = 10 ** math.floor(math.log10(rough))
    step = next(n * power for n in (1, 2, 2.5, 5, 10) if n * power >= rough)
    return max(step, math.ceil(value / step) * step), step


def _axis(x: float, y: float, plot: float, bottom: float, vmax: float, step: float) -> str:
    out = []
    digits = max(0, -math.floor(math.log10(step)))
    if not math.isclose(step * 10 ** digits, round(step * 10 ** digits)):
        digits += 1
    for i in range(round(vmax / step) + 1):
        xx = x + plot * i * step / vmax
        out.append(f'<line class="{"k-axis" if i == 0 else "k-grid"}" x1="{xx:.1f}" x2="{xx:.1f}" y1="{y:.1f}" y2="{bottom:.1f}"/>')
        out.append(_t(xx, bottom + 15, fmt(i * step, digits), "t-3 num", "middle", SMALL_SIZE))
    return "".join(out)


def _legend(items: Sequence[Tuple[str, str]], w: float, y: float, size: float = SMALL_SIZE) -> Tuple[str, float]:
    """Ước lượng bề rộng bảo thủ; xếp dòng trước khi chạm mép SVG."""
    out, x, bottom = [], 0.0, y
    for cls, label in items:
        width = 22 + len(label) * size * .61
        if x and x + width > w - 2:
            x, y = 0, y + size * 1.75
        lines = _lines(label, w - 24, size)
        out.append(_bar(x, y - 6, 12, 12, cls))
        out.extend(_t(x + 20, y + i * size * 1.25, line, "t-2", size=size) for i, line in enumerate(lines))
        bottom = y + (len(lines) - 1) * size * 1.25 + size
        x += width + 24
        if len(lines) > 1:
            x, y = 0, bottom + size
    return "".join(out), bottom


def hbars(rows: Sequence[Tuple[str, float, str]], unit: str, w: int = 560, row_h: int = 34,
          label_w: int = 190, vmax: Optional[float] = None, nd: int = 1, note: str = "") -> str:
    """Thanh dày 66% bước dòng; gốc 0, lưới mốc tròn và số ở đầu thanh."""
    label_w = _label_width([lab for lab, _, _ in rows], label_w, w)
    values = [withunit(v, nd, unit) for _, v, _ in rows]
    maximum, step = _scale(max(vmax or 0, max((v for _, v, _ in rows), default=1)))
    right = max((len(s) * TEXT_SIZE * .61 for s in values), default=50) + 16
    plot = w - label_w - right
    labels = [_lines(lab, label_w - 18) for lab, _, _ in rows]
    rh = max(row_h, max((len(ls) for ls in labels), default=1) * TEXT_SIZE * 1.2 + 12)
    bottom = 6 + len(rows) * rh
    body = [_axis(label_w, 6, plot, bottom, maximum, step)]
    for i, ((_, v, cls), lines, value) in enumerate(zip(rows, labels, values)):
        cy, bw = 6 + (i + .5) * rh, plot * v / maximum
        body.extend((_label(label_w - 12, cy, lines), _bar(label_w, cy - rh * .33, bw, rh * .66, cls),
                     _t(label_w + bw + 8, cy, value, "t-1 num", weight=600)))
    y = bottom + 34
    for line in _lines(note, w - 8, SMALL_SIZE) if note else []:
        body.append(_t(2, y, line, "t-3", size=SMALL_SIZE))
        y += SMALL_SIZE * 1.35
    return _svg(w, y + 6, "".join(body), f"Biểu đồ thanh ({unit})")


def cell_bar(v: float, vmax: float, cls: str = "k-after", w: int = 100, h: int = 14) -> str:
    """Thanh nhỏ trong ô bảng (cùng thang 0 → vmax cả cột) để mắt so được mà không phải đọc số."""
    bw = w * max(0.0, min(v / vmax, 1.0)) if vmax else 0
    return (f'<svg class="cb" viewBox="0 0 {w} {h}" aria-hidden="true">'
            f'<rect class="k-track" x="0" y="0" width="{w}" height="{h}" rx="3"/>{_bar(0, 0, bw, h, cls)}</svg>')


def stacked_mix(rows: Sequence[Tuple[str, dict]], w: int = 560, row_h: int = 40, label_w: int = 150,
                min_label_pct: float = 7.0) -> str:
    """Thanh chồng 100%; chỉ ghi % khi đoạn đủ rộng, chú giải tự xuống dòng."""
    label_w = _label_width([lab for lab, _ in rows], label_w, w)
    plot = w - label_w - 18
    labels = [_lines(lab, label_w - 16) for lab, _ in rows]
    rh = max(row_h, max((len(ls) for ls in labels), default=1) * TEXT_SIZE * 1.2 + 10)
    bottom = 6 + len(rows) * rh
    body = [_axis(label_w, 6, plot, bottom, 100, 25)]
    for i, ((_, pct), lines) in enumerate(zip(rows, labels)):
        cy, x = 6 + (i + .5) * rh, label_w
        body.append(_label(label_w - 12, cy, lines))
        for g in GROUP_ORDER:
            v = float(pct.get(g) or 0)
            seg = plot * v / 100
            if v <= 0:
                continue
            body.append(_bar(x, cy - rh * .34, max(seg - 1, .5), rh * .68, GROUP_CLASS[g]))
            label = f"{fmt(v, 0)}%"
            if v >= min_label_pct and seg > len(label) * SMALL_SIZE * .61 + 10:
                body.append(_t(x + seg / 2, cy, label, "t-on num", "middle", SMALL_SIZE, 600))
            x += seg
    legend, end = _legend([(GROUP_CLASS[g], GROUP_LABEL[g]) for g in GROUP_ORDER], w, bottom + 43)
    return _svg(w, end + 4, "".join(body) + legend, "Cơ cấu thời gian kernel theo nhóm (%)")


def busy_idle(rows: Sequence[Tuple[str, float, float]], w: int = 560, row_h: int = 42, label_w: int = 200) -> str:
    """Hai làn GPU tính/chờ mỗi cấu hình, cùng trục ms; không suy diễn thứ tự kernel trong trace."""
    maximum, step = _scale(max((p for _, _, p in rows), default=1))
    plot, rh = w - label_w - 110, max(row_h, 104)
    bottom = 8 + len(rows) * rh
    body = ['<defs><pattern id="hatch" width="7" height="7" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
            '<rect width="7" height="7" class="k-idle-bg"/><line x1="0" y1="0" x2="0" y2="7" class="k-idle-line"/></pattern></defs>',
            _axis(label_w, 35, plot, bottom, maximum, step)]
    for i, (lab, busy, p50) in enumerate(rows):
        y = 8 + i * rh
        busy, idle = min(max(busy, 0), p50), max(p50 - busy, 0)
        body.extend((_t(0, y + 12, lab, "t-1", weight=600),
                     _t(w - 2, y + 12, f"P50 {fmt(p50, 2)} ms", "t-1 num", "end", SMALL_SIZE, 600)))
        for j, (value, offset, caption) in enumerate(((busy, 0, "GPU tính"), (idle, busy, "GPU chờ"))):
            cy = y + 44 + j * 30
            x, bw = label_w + plot * offset / maximum, plot * value / maximum
            body.append(_t(label_w - 12, cy, caption, "t-2", "end"))
            body.append(_bar(x, cy - 10, bw, 20, "k-busy" if j == 0 else "k-idle"))
            if j:
                body[-1] = body[-1].replace('class="k-idle"', 'class="k-idle" fill="url(#hatch)"')
            body.append(_t(x + bw + 8, cy, f"{fmt(value, 2)} ms", "t-1 num", size=SMALL_SIZE, weight=600))
    body.append(_t(0, bottom + 45, "Tổng thời gian tính / chờ; không phải thứ tự kernel.", "t-3", size=SMALL_SIZE))
    return _svg(w, bottom + 60, "".join(body), "Hai làn thời gian GPU tính và chờ CPU (ms)")


def before_after(rows: Sequence[Tuple[str, float, float]], unit: str, w: int = 560, row_h: int = 50,
                 label_w: int = 190, nd: int = 1, before: str = "Trước", after: str = "Sau") -> str:
    """Hai thanh trước/sau mỗi dòng; màu dữ liệu độc lập với màu người nói."""
    maximum, step = _scale(max((max(a, b) for _, a, b in rows), default=1))
    right = max((len(withunit(v, nd, unit)) * TEXT_SIZE * .61 for _, a, b in rows for v in (a, b)), default=50) + 16
    plot, rh = w - label_w - right, max(row_h, 64)
    bottom = 6 + len(rows) * rh
    body = [_axis(label_w, 6, plot, bottom, maximum, step)]
    for i, (lab, a, b) in enumerate(rows):
        y = 6 + i * rh
        body.append(_label(label_w - 12, y + rh / 2, _lines(lab, label_w - 18)))
        for j, (v, cls) in enumerate(((a, "k-before"), (b, "k-after"))):
            cy, bw = y + rh * (.28 + j * .44), plot * v / maximum
            body.extend((_bar(label_w, cy - rh * .15, bw, rh * .3, cls),
                         _t(label_w + bw + 8, cy, withunit(v, nd, unit), "t-1 num", weight=600 if j else 400)))
    legend, end = _legend([("k-before", before), ("k-after", after)], w, bottom + 43)
    return _svg(w, end + 4, "".join(body) + legend, f"So sánh trước và sau ({unit})")


def bandwidth_curve(mb: List[float], gbs: List[float], l2_mb: float, dram: float, w: int = 620, h: int = 300) -> str:
    """Đường băng thông theo cỡ dữ liệu log2, hai mốc L2 và mái DRAM nét đứt."""
    L, R, T, B = 64, 32, 48, 50
    xs = [math.log2(max(m, .2)) for m in mb]
    x0, x1 = min(xs), max(xs)
    ymax, step = _scale(max(max(gbs), dram) * 1.06)

    def px(v: float) -> float:
        return L + (math.log2(max(v, .2)) - x0) / max(x1 - x0, 1e-9) * (w - L - R)

    def py(v: float) -> float:
        return T + (1 - v / ymax) * (h - T - B)

    body = [_t(L, 15, f"Đỉnh {fmt(max(gbs) / 1000, 2)} TB/s", "t-1 num", size=SMALL_SIZE, weight=600),
            _t(4, T - 16, "GB/s", "t-3", size=SMALL_SIZE)]
    for i in range(round(ymax / step) + 1):
        g = i * step
        body.append(f'<line class="k-grid" x1="{L}" x2="{w - R}" y1="{py(g):.1f}" y2="{py(g):.1f}"/>')
        body.append(_t(L - 10, py(g), fmt(g, 0), "t-3 num", "end", SMALL_SIZE))
    for m in (1, 4, 16, 64, 256, 1024):
        if min(mb) <= m <= max(mb):
            body.append(_t(px(m), h - B + 20, f"{m}" if m < 1024 else "1 GB", "t-3 num", "middle", SMALL_SIZE))
    body.append(_t(L, h - 10, "Cỡ dữ liệu (MB, log₂)", "t-3", size=SMALL_SIZE))
    xl = px(l2_mb)
    body.append(f'<line class="k-mark" x1="{xl:.1f}" x2="{xl:.1f}" y1="{T}" y2="{h - B}"/>')
    body.append(_t(xl + 8, T - 16, f"L2 {fmt(l2_mb, 0)} MB", "t-2", size=SMALL_SIZE, weight=600))
    pts = " ".join(f"{px(m):.1f},{py(g):.1f}" for m, g in zip(mb, gbs))
    body.append(f'<polyline class="k-line" points="{pts}"/>')
    body.append(f'<line class="k-roof" x1="{L}" x2="{w - R}" y1="{py(dram):.1f}" y2="{py(dram):.1f}"/>')
    body.append(_t(w - R, py(dram) - 15, f"DRAM {fmt(dram, 0)} GB/s", "t-1 num", "end", SMALL_SIZE, 600))
    return _svg(w, h, "".join(body), "Băng thông chép theo cỡ dữ liệu")


def diverging_bars(rows: Sequence[Tuple[str, float, str]], unit: str = "%", w: int = 620,
                   row_h: int = 40, label_w: int = 200) -> str:
    """Thanh có dấu, thang đối xứng; |v| < 3 là nhiễu, ghi chú cạnh giá trị.

    Args:
        rows: Các bộ (nhãn, giá trị có dấu, ghi chú có thể rỗng).
        unit: Đơn vị; mặc định phần trăm, dải nhiễu luôn là ±3 đơn vị.
        w: Bề rộng SVG; phải đủ chỗ cho nhãn, hai nửa trục và giá trị.
        row_h: Chiều cao dòng tối thiểu, tự tăng khi nhãn hoặc ghi chú dài.
        label_w: Bề rộng vùng nhãn ở bên trái vùng vẽ.
    """
    if any(not math.isfinite(v) for _, v, _ in rows):
        raise ValueError("Giá trị thanh phải hữu hạn")
    if row_h <= 0 or label_w < 0 or w - label_w < 240:
        raise ValueError("Cần row_h > 0 và vùng biểu đồ rộng ít nhất 240 px")
    maximum, step = _scale(max(3, max((abs(v) for _, v, _ in rows), default=3)))
    values = [("+" if v > 0 else "−" if v < 0 else "") + withunit(abs(v), 0 if v == int(v) else 1, unit)
              for _, v, _ in rows]
    half = (w - label_w) / 2
    value_width = max((len(v) * TEXT_SIZE * .61 for v in values), default=40)
    combined = max((len(value) * TEXT_SIZE * .61 + len(note) * SMALL_SIZE * .61 + 10
                    for value, (_, _, note) in zip(values, rows)), default=value_width)
    reserve = max(value_width + 12, min(combined + 12, half * .5))
    radius, zero, top = half - reserve - 8, label_w + half, 36
    if radius <= 12:
        raise ValueError("SVG quá hẹp cho đơn vị và giá trị; tăng w hoặc giảm label_w")
    body, aria, y = [], [], float(top)
    for (lab, v, note), value in zip(rows, values):
        note = note.strip()
        end = zero + v / maximum * radius
        side = 1 if v >= 0 else -1
        tx = end + side * 8
        available = w - 4 - tx if side > 0 else tx - label_w
        label_lines = _lines(lab, max(label_w - 18, 1))
        # Ghi chú nối sau giá trị bằng tspan, các dòng tiếp theo giữ cỡ chữ nhỏ.
        first_width = available - len(value) * TEXT_SIZE * .61 - 8
        note_lines = _lines(note, max(available, SMALL_SIZE), SMALL_SIZE) if note else []
        first_note = ""
        if note and first_width >= SMALL_SIZE * .61 * len(note.split()[0]):
            chunks = _lines(note, first_width, SMALL_SIZE)
            first_note = chunks[0]
            note_lines = _lines(note[len(first_note):].strip(), available, SMALL_SIZE) if len(chunks) > 1 else []
        note_height = len(note_lines) * SMALL_SIZE * 1.25
        rh = max(row_h, len(label_lines) * TEXT_SIZE * 1.2 + (2 if row_h < 30 else 12), 24) + note_height  # row_h < 30: bảng dày, dòng sát hơn
        cy = y + (rh - note_height) / 2
        cls = "k-before" if abs(v) < 3 else "k-after" if v > 0 else "k-waste"
        body.extend((_label(label_w - 12, cy, label_lines), _bar(min(zero, end), cy - 10, abs(end - zero), 20, cls)))
        annotation = _t(tx, cy, value, "t-1 num", "start" if side > 0 else "end", weight=600)
        if first_note:
            annotation = annotation.replace("</text>", f'<tspan class="t-3" font-size="{SMALL_SIZE}" font-weight="400"> {escape(first_note)}</tspan></text>')
        body.append(annotation)
        body.extend(_t(tx, cy + (j + 1) * SMALL_SIZE * 1.25, line, "t-3", "start" if side > 0 else "end", SMALL_SIZE)
                    for j, line in enumerate(note_lines))
        aria.append(f"{lab}: {value}" + (f", {note}" if note else "") + (", trong nhiễu" if abs(v) < 3 else ""))
        y += rh
    noise = radius * 3 / maximum
    grid = [_bar(zero - noise, top - 8, noise * 2, y - top + 8, "k-noise", 0)]
    for i in range(-round(maximum / step), round(maximum / step) + 1):
        x = zero + i * step / maximum * radius
        grid.append(f'<line class="{"k-zero" if i == 0 else "k-grid"}" x1="{x:.1f}" x2="{x:.1f}" y1="{top - 8}" y2="{y:.1f}"/>')
    for v in (-maximum, 0, maximum):
        grid.append(_t(zero + v / maximum * radius, y + 18, withunit(v, 0 if step >= 1 else 1, unit), "t-3", "middle", SMALL_SIZE))
    noise_label = "nhiễu ±3" + ("%" if unit == "%" else f" {unit}" if unit else "")
    body.append(_t(zero, 12, noise_label, "t-3", "middle", SMALL_SIZE))
    return _svg(w, y + 36, "".join(grid + body), "Thay đổi có dấu; " + noise_label + "; " + "; ".join(aria))

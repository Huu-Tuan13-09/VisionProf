"""Ráp bộ slide cuối kỳ: python experiments/slide_cuoi_ky/dung.py

Đọc số từ results/ (so_lieu.py), lời nói từ docs/slide_cuoi_ky/loi_noi.md (mục "## sNN · Người · giây"),
ảnh dashboard docs/slide_cuoi_ky/dashboard.png nếu có; ghi docs/slide_cuoi_ky/index.html (một file, tự chứa)
và so_lieu.json để soát chéo. Xuất PDF và ảnh soát: experiments/slide_cuoi_ky/chup.py.
"""

from __future__ import annotations

import base64
import json
import re
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT)]

import khung  # noqa: E402
import so_lieu  # noqa: E402
import trang_mo  # noqa: E402
import trang_quan  # noqa: E402
import trang_tri  # noqa: E402
import trang_tuan  # noqa: E402

OUT = ROOT / "docs" / "slide_cuoi_ky"


def load_notes(path: Path) -> dict:
    """{số trang: (người, giây, html)} từ loi_noi.md."""
    if not path.exists():
        return {}
    notes, cur = {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## s(\d+)\s*·\s*(.+?)\s*·\s*(\d+)\s*giây", line)
        if m:
            cur = int(m.group(1))
            notes[cur] = [m.group(2), int(m.group(3)), []]
        elif cur and line.strip() and not line.startswith("#"):
            notes[cur][2].append(f"<p>{escape(line.strip())}</p>")
    return {k: (w, s, "".join(p)) for k, (w, s, p) in notes.items()}


DIVIDER = {"quan": ("Phần 2/3", "Mức Layer → Kernel: GPU phí ở kernel nào, và so với trần thật thì bao nhiêu?",
                    "Đo trần phần cứng, dựng Roofline, rồi phân tích ca A ResNet-50 từ kernel tới trước → sau và so sánh 2 GPU."),
           "tuan": ("Phần 3/3", "Mức Giai đoạn: ngoài mô hình phí ở đâu, và công cụ có tự chỉ ra được không?",
                    "Phân tích ca B YOLOv8n từ đọc ảnh tới ra khung, giới thiệu bộ luật chẩn đoán, dashboard và tổng hợp 3 ca.")}


def _divider(S, who: str) -> None:
    """Trang chuyển người nói: nền tối, tên người, câu hỏi của phần."""
    _, title, lead = DIVIDER[who]
    name, role = khung.WHO[who]
    S(who, title, cls="divider dark", lead=lead,
      body=f'<div class="team"><div style="--c:var(--{who})"><b>{escape(name)}</b>{escape(role)}</div></div>')


def main() -> None:
    D = so_lieu.all_data()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "so_lieu.json").write_text(json.dumps(D, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    notes = load_notes(OUT / "loi_noi.md")
    specs = []  # (who, args, kwargs) gom trước để biết tổng số trang

    def S(who, title, body, **kw):
        specs.append((who, title, body, kw))
        return ""

    # Mỗi người nói một mạch, từ trên xuống theo 3 mức: Trí (Model) → Quân (Layer → Kernel) → Tuân (Giai đoạn, kết luận).
    # Trang so 2 GPU (T1.7) là việc của Quân nên về cuối phần Quân. Trang nội dung: Trí 9, Quân 8, Tuân 7;
    # thêm trang chuyển người (nền tối) trước phần Quân, phần Tuân và trang cảm ơn cuối.
    end = []
    trang_tuan.build_end(D, lambda who, title, body, **kw: end.append((who, title, body, kw)) or "")
    trang_mo.build(D, S)
    trang_tri.build(D, S)
    _divider(S, "quan")
    trang_quan.build(D, S)
    specs.append(end[0])
    _divider(S, "tuan")
    trang_tuan.build(D, S)
    specs.extend(end[1:])
    main_n = len(specs)
    app = []
    trang_tri.build_appendix(D, lambda who, title, body, **kw: app.append((who, title, body, kw)) or "")
    trang_quan.appendix(D, lambda who, title, body, **kw: app.append((who, title, body, kw)) or "")
    trang_tuan.appendix(D, lambda who, title, body, **kw: app.append((who, title, body, kw)) or "")
    order = app[:2] + app[5:] + app[2:5]  # đo trần, hạn chế, L2, huấn luyện, rồi 3 bảng TN8
    specs.extend((who, f"Phụ lục A{k} · {title}", body, kw) for k, (who, title, body, kw) in enumerate(order, start=1))
    total = len(specs)
    shot = OUT / "dashboard.png"
    dash = (f'<img alt="Trang Chẩn đoán của dashboard" src="data:image/png;base64,{base64.b64encode(shot.read_bytes()).decode()}" '
            'style="width:100%;border:1px solid var(--rule);border-radius:4px">' if shot.exists() else khung.escape("(ảnh dashboard chưa chụp)"))
    html, timing = [], {}
    for n, (who, title, body, kw) in enumerate(specs, start=1):
        w, sec, note = notes.get(n, ("", 0, ""))
        if n <= main_n:
            timing[who] = timing.get(who, 0) + sec
        if note:
            note = f"<p><b>~{sec} giây.</b></p>{note}"
        html.append(khung.slide(n, total, who, title, body.replace("__DASH__", dash), notes=note, **kw))
    (OUT / "index.html").write_text(khung.page("".join(html)), encoding="utf-8")
    mins = {k: f"{v // 60}:{v % 60:02d}" for k, v in timing.items()}
    print(f"→ {OUT / 'index.html'}: {total} trang ({main_n} chính + {total - main_n} phụ lục); thời lượng {mins}")


if __name__ == "__main__":
    main()

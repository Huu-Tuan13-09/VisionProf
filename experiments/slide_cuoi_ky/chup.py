"""Chụp từng trang slide (soát bằng mắt) và xuất PDF, trình duyệt chạy ẩn (headless).

uv run --with playwright==1.58.0 python experiments/slide_cuoi_ky/chup.py [--dark] [--pdf] [--out <thư mục ảnh>]
Báo trang nào có chữ tràn khỏi khung (phần tử con vượt đáy hoặc mép phải của slide).
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[2]
DECK = ROOT / "docs" / "slide_cuoi_ky" / "index.html"
# Dùng trình duyệt Playwright đã có sẵn trên máy (không tải thêm); không có thì để Playwright tự tìm.
SHELLS = sorted(Path.home().glob(".cache/ms-playwright/chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"))

OVERFLOW_JS = """() => [...document.querySelectorAll('.slide')].map((s, i) => {
  const r = s.getBoundingClientRect(); const bad = [];
  s.querySelectorAll('.body *').forEach(e => { const b = e.getBoundingClientRect();
    if (b.width && (b.bottom > r.bottom - r.height * 0.06 + 1 || b.right > r.right + 1)) bad.push(e.tagName + '.' + e.className); });
  return [i + 1, bad.length, bad.slice(0, 3).join(' ')]; }).filter(x => x[1] > 0)"""


# Mức đạt (KE_HOACH_LAM_DEP.md): trang chính ≤ 90 chữ trên màn, chữ ≥ 16 px (chú thích nguồn, chân trang ≥ 14 px),
# mỗi trang chính có hình (svg, ảnh, thẻ số, thẻ luật). Cỡ chữ SVG đo theo khung hiển thị thật. Bỏ qua trang tối và phụ lục.
CHECK_JS = """() => [...document.querySelectorAll('.slide')].map((s, i) => {
  const W = s.getBoundingClientRect().width, k = 1280 / W;
  if (s.classList.contains('dark') || s.querySelector('h2')?.textContent.startsWith('Phụ lục')) return null;
  let words = 0, small = [];
  const tw = document.createTreeWalker(s, NodeFilter.SHOW_TEXT); let n;
  while ((n = tw.nextNode())) {
    const t = n.textContent.trim(), el = n.parentElement; if (!t) continue;
    const foot = el.closest('.foot,.src,figcaption,.speaker,.journey'), svg = el.closest('svg');
    if (!foot && !svg) words += t.split(/\\s+/).filter(x => /[\\p{L}\\p{N}]/u.test(x)).length;
    const z = +(el.closest('.fit')?.style.zoom || 1);
    const px = svg ? el.getBoundingClientRect().height * 0.8 * k : parseFloat(getComputedStyle(el).fontSize) * z * k;
    if (px < (foot ? 13.5 : svg ? 14.5 : 15.5)) small.push(Math.round(px) + 'px:' + t.slice(0, 18));
  }
  const fig = !!s.querySelector('.content svg, .content img, .kpis, .cards, .flow');
  return [i + 1, words, fig, small.length, small.slice(0, 2).join(' | ')];
}).filter(r => r && (r[1] > 90 || !r[2] || r[3]))"""


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dark", action="store_true")
    ap.add_argument("--pdf", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only", type=int, nargs="*", default=None)
    a = ap.parse_args()
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path=str(SHELLS[-1]) if SHELLS else None)
        pg = await b.new_page(viewport={"width": 1280, "height": 900}, device_scale_factor=1,
                              color_scheme="dark" if a.dark else "light")
        await pg.goto(DECK.as_uri(), wait_until="domcontentloaded")  # Google Fonts chậm thì không treo cả lượt chụp
        await pg.evaluate("Promise.race([document.fonts.ready, new Promise(r => setTimeout(r, 15000))])")
        await pg.wait_for_timeout(1200)
        await pg.add_style_tag(content=".deck{max-width:1280px!important;padding:0!important;gap:0!important} .slide{border:0;border-radius:0} .notes{display:none}")
        await pg.evaluate("window.vpFit && vpFit()")
        print("phóng:", await pg.evaluate("[...document.querySelectorAll('.fit')].map(c => +(+c.style.zoom || 1).toFixed(2))"))
        print("tràn khung:", await pg.evaluate(OVERFLOW_JS) or "không trang nào")
        print("chưa đạt [trang, số chữ, có hình, số chữ nhỏ, ví dụ]:")
        for r in await pg.evaluate(CHECK_JS) or [["không trang nào"]]:
            print("  ", r)
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            for i, el in enumerate(await pg.query_selector_all(".slide"), start=1):
                if a.only and i not in a.only:
                    continue
                await el.screenshot(path=str(a.out / f"s{i:02d}.png"))
        if a.pdf:
            pdf = DECK.with_suffix(".pdf")
            await pg.emulate_media(media="print", color_scheme="light")
            await pg.evaluate("window.vpFit && vpFit()")
            await pg.pdf(path=str(pdf), width="1280px", height="720px", print_background=True,
                         margin={"top": "0", "right": "0", "bottom": "0", "left": "0"})
            print("PDF:", pdf)
        await b.close()


if __name__ == "__main__":
    asyncio.run(main())

"""Khung bộ slide: token màu, chữ, bố cục 16:9 co theo bề rộng (đơn vị cqw), chế độ đọc / trình chiếu / in."""

from __future__ import annotations

from html import escape
import re

WHO = {"tri": ("Trương Công Trí", "TV2 · Mức Model"), "quan": ("Võ Trần Anh Quân", "TV1 · Mức Layer → Kernel"),
       "tuan": ("Phạm Hữu Tuân", "TV3 · Mức Giai đoạn, chẩn đoán")}
STEPS = ["Đo sạch mức Model", "Layer → Kernel, Roofline", "Giai đoạn, đường đi dữ liệu",
         "Luật chẩn đoán", "Tối ưu, A/B", "Đo lại cả 3 mức"]

CSS = r"""
/* Bài nói kỹ thuật tối giản; cqw giữ hình học 16:9 ở mọi chế độ. */
:root{
  color-scheme:light; --paper:#F6F5F1; --sheet:#FFFFFF; --ink:#14161B; --ink-2:#4B5160; --ink-3:#8A8F9C; --rule:#E4E2DC;
  --accent:#2346D8; --tri:#2346D8; --quan:#D9622B; --tuan:#0F7A5C;
  --head-bg:#F3F2EE; --hl:#EEF1FD; --before:#A7ACB8; --after:var(--accent); --busy:var(--accent);
  --idle-bg:#F3F2EE; --idle-line:#A7ACB8; --good:#0F7A5C; --warn:#94651D; --bad:#C8402B;
  --good-bg:#E8F4EF; --warn-bg:#FBF2DF; --bad-bg:#FBECE8;
  --g-tc:#6682B5; --g-layout:#C29877; --g-elem:#79A491; --g-cuda:#B6A568; --g-other:#B399B1;
  --f-body:"Be Vietnam Pro","Segoe UI",Arial,sans-serif; --f-mono:"JetBrains Mono",Consolas,monospace;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  color-scheme:dark; --paper:#17181C; --sheet:#202227; --ink:#F3F2EE; --ink-2:#C1C5CF; --ink-3:#9EA4B2; --rule:#3B3E46;
  --accent:#91A6FF; --tri:#91A6FF; --quan:#F1A17B; --tuan:#76C5AC; --head-bg:#2A2C32; --hl:#2D3654;
  --before:#818896; --idle-bg:#2A2C32; --idle-line:#818896; --good:#76C5AC; --warn:#E8C788; --bad:#F08C7A;
  --good-bg:#233E35; --warn-bg:#433C2B; --bad-bg:#472E2B;
  --g-tc:#91A9CF; --g-layout:#CFAD90; --g-elem:#92B8A6; --g-cuda:#C9BA87; --g-other:#C3A9C0;
}}
:root[data-theme="dark"]{
  color-scheme:dark; --paper:#17181C; --sheet:#202227; --ink:#F3F2EE; --ink-2:#C1C5CF; --ink-3:#9EA4B2; --rule:#3B3E46;
  --accent:#91A6FF; --tri:#91A6FF; --quan:#F1A17B; --tuan:#76C5AC; --head-bg:#2A2C32; --hl:#2D3654;
  --before:#818896; --idle-bg:#2A2C32; --idle-line:#818896; --good:#76C5AC; --warn:#E8C788; --bad:#F08C7A;
  --good-bg:#233E35; --warn-bg:#433C2B; --bad-bg:#472E2B;
  --g-tc:#91A9CF; --g-layout:#CFAD90; --g-elem:#92B8A6; --g-cuda:#C9BA87; --g-other:#C3A9C0;
}
*{box-sizing:border-box}
html{scrollbar-gutter:stable}
body{background:var(--paper);color:var(--ink);font:400 16px var(--f-body);margin:0}
b,strong{font-weight:600}
.top{position:sticky;top:env(safe-area-inset-top,0px);z-index:5;background:var(--paper);border-bottom:1px solid var(--rule);
  padding:10px max(16px,env(safe-area-inset-right,0px)) 10px max(16px,env(safe-area-inset-left,0px))}
.top-in{max-width:1180px;margin:0 auto;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:12px;align-items:center}
.top h1{font-size:15px;margin:0;font-weight:600} .top p{margin:3px 0 0;color:var(--ink-2);font-size:13px}
.btn{font:600 14px var(--f-body);padding:9px 16px;border-radius:6px;border:0;background:var(--ink);color:var(--sheet);cursor:pointer}
.btn:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.deck{max-width:1212px;margin:0 auto;display:grid;gap:28px;padding:24px max(16px,env(safe-area-inset-right,0px)) 64px max(16px,env(safe-area-inset-left,0px))}
.unit{display:grid;gap:8px;min-width:0}
.slide{container-type:inline-size;aspect-ratio:16/9;width:100%;background:var(--sheet);border:1px solid var(--rule);
  box-shadow:0 6px 24px #14161B08;border-radius:4px;overflow:hidden;position:relative;display:grid;grid-template-rows:auto minmax(0,1fr) auto}
.slide[data-who="tri"]{--who:var(--tri)} .slide[data-who="quan"]{--who:var(--quan)} .slide[data-who="tuan"]{--who:var(--tuan)}
.slide-head{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2cqw;padding:2cqw 3.5cqw 0;min-height:6cqw;align-items:start}
.journey{font-size:1.1cqw;line-height:1.5;color:var(--ink-2)}
.band{display:flex;gap:.5cqw;margin-top:.65cqw} .band span{display:block;width:2.8cqw;height:3px;background:var(--rule);border-radius:2px}
.band .done{background:var(--ink-2)} .band .on{background:var(--accent)}
.speaker{display:grid;grid-template-columns:auto minmax(0,1fr);gap:.28cqw .6cqw;align-items:center}
.speaker::before{content:"";width:.65cqw;height:.65cqw;border-radius:50%;background:var(--who)}
.speaker b{font-size:1.2cqw;line-height:1.4;font-weight:600} .speaker span{grid-column:2;font-size:1cqw;line-height:1.4;color:var(--ink-3)}
.body{padding:1.4cqw 3.5cqw 1.5cqw;display:grid;grid-template-rows:auto minmax(0,1fr);gap:2.5cqw;min-height:0}
.body>*{min-width:0} .content{min-height:0;display:grid;align-items:start} .fit{min-width:0;align-self:start}
.kick{font-size:1.25cqw;line-height:1.4;font-weight:500;color:var(--accent);margin:0 0 .65cqw}
.slide h2{font-size:3.1cqw;line-height:1.24;margin:0;font-weight:700;letter-spacing:-.035em;text-wrap:balance}
.lead{font-size:1.6cqw;line-height:1.5;color:var(--ink-2);margin:1cqw 0 0;max-width:89cqw;text-wrap:pretty}
.vs>div{border-top:2px solid var(--rule);padding-top:1.2cqw}.vs>div:last-child{border-top-color:var(--accent)}
.colh{font-size:1.3cqw;font-weight:600;color:var(--ink-3);margin:0 0 1cqw}.colh.on{color:var(--accent)}
.grid2{display:grid;grid-template-columns:minmax(0,62fr) minmax(0,38fr);gap:2.4cqw;align-items:start;min-height:0}
.grid2.even{grid-template-columns:repeat(2,minmax(0,1fr))} .grid2.wide{grid-template-columns:minmax(0,62fr) minmax(0,38fr)}
.grid2>*{min-width:0} .fig{min-width:0} .fig svg{width:100%;height:auto;display:block}
.fig img{max-width:100%;border-radius:4px!important}
.pts{margin:0;padding:0;list-style:none;display:grid;gap:1.2cqw;align-content:start}
.pts li{position:relative;font-size:1.65cqw;line-height:1.5;color:var(--ink-2);padding-left:1.35cqw;overflow-wrap:anywhere}
.pts li::before{content:"";position:absolute;left:0;top:.67em;width:.5cqw;height:.18cqw;background:var(--accent);border-radius:1px}
.pts b,.lead b{color:var(--ink);font-weight:600}
.big{display:grid;gap:.8cqw;margin-bottom:1.3cqw} .big strong{font-size:4.6cqw;line-height:1.15;font-weight:700;letter-spacing:-.045em;font-variant-numeric:tabular-nums}
.big span{font-size:1.5cqw;line-height:1.5;color:var(--ink-2)}
.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.6cqw}
.tile{background:var(--head-bg);border:0;border-top:3px solid var(--accent);border-radius:3px;padding:1.3cqw;display:grid;gap:1cqw;align-content:start}
.tile strong{color:var(--accent);font-size:3.6cqw;line-height:1.3;font-weight:700;letter-spacing:-.045em;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.tile span{font-size:1.15cqw;color:var(--ink-3);line-height:1.5} .tile .arrow{font:inherit;color:var(--ink-3)}
.tile .baseline{font:inherit;color:var(--before)} .tile .optimized{font:inherit;color:var(--accent)}
table.t{border-collapse:collapse;width:100%;align-self:start;font-size:1.45cqw;line-height:1.45;font-variant-numeric:tabular-nums}
.t th{background:none;font-weight:600;color:var(--ink-3);text-align:left;font-size:1.15cqw;
  padding:.6cqw .8cqw .8cqw;border-bottom:1.5px solid var(--ink);vertical-align:bottom}
.t td{padding:.8cqw;border-bottom:1px solid var(--rule);vertical-align:top;overflow-wrap:break-word}
.t td:first-child,.t th:first-child{padding-left:0} .t td:last-child,.t th:last-child{padding-right:0}
.n,.t td.n,.t th.n{text-align:right;font-variant-numeric:tabular-nums} .t tr.hl td{background:var(--hl);font-weight:600}
code{font-family:var(--f-mono);font-size:.92em;overflow-wrap:anywhere} .mono{font-family:var(--f-body)}
.pill{display:inline-block;font-size:1.1cqw;font-weight:600;padding:.2cqw .65cqw;border-radius:999px;background:var(--head-bg)}
.ok{color:var(--good)} .no{color:var(--bad)} .warn{color:var(--warn)} .mut{color:var(--ink-3)}
.t :is(.ok,.no,.warn){display:inline-block;border-radius:999px;padding:.18cqw .6cqw;font-size:.9em;line-height:1.4;font-weight:600}
.t .ok{background:var(--good-bg)} .t .no{background:var(--bad-bg)} .t .warn{background:var(--warn-bg)}
.src{font-size:1.05cqw;line-height:1.45;color:var(--ink-3);margin:.7cqw 0 0;overflow-wrap:anywhere}
.foot{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2cqw;align-items:center;min-height:4.5cqw;
  border-top:1px solid var(--rule);margin:0 3.5cqw;padding:.7cqw 0;color:var(--ink-3)}
.foot .src{font-size:1.05cqw;line-height:1.4;margin:0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.foot .num{font-size:1.1cqw;font-weight:500;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
.notes{font-size:14px;line-height:1.6;color:var(--ink-2);background:var(--sheet);border:1px solid var(--rule);border-radius:4px;padding:10px 14px;overflow-wrap:anywhere}
.notes summary{cursor:pointer;font-weight:600;color:var(--ink)} .notes p{margin:.5em 0 0;max-width:75ch}
.cover .body{padding-top:2cqw} .cover h2{font-size:4.4cqw;line-height:1.19;letter-spacing:-.04em;max-width:92cqw}
.cover .lead{font-size:1.6cqw;max-width:88cqw;margin-top:1.5cqw} .cover .fit{align-self:end}
.team{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.6cqw}
.team div{border:0;border-top:1px solid var(--rule);padding:1.3cqw 0 0;font-size:1.3cqw;line-height:1.55;color:var(--ink-2)}
.team b{display:block;color:var(--ink);font-size:1.5cqw;margin-bottom:.7cqw;font-weight:600}
.team b::before{content:"";display:inline-block;width:.7cqw;height:.7cqw;border-radius:50%;background:var(--c);margin-right:.65cqw}
.flow{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:.9cqw;align-items:start}
.flow div{border:0;border-top:2px solid var(--rule);padding:1cqw .5cqw 0;font-size:1.4cqw;line-height:1.5;display:grid;gap:.9cqw;color:var(--ink-2)}
.flow div b{font-size:1.5cqw;color:var(--ink)} .flow div em{font-style:normal;font-size:1.05cqw;font-weight:500;color:var(--ink-3)}
svg text{font-family:var(--f-body);font-variant-numeric:tabular-nums} svg text.t-1{fill:var(--ink)} svg text.t-2{fill:var(--ink-2)} svg .t-3{fill:var(--ink-3)}
svg text.t-on{fill:#14161B} .g-tc{fill:var(--g-tc)} .g-layout{fill:var(--g-layout)} .g-elem{fill:var(--g-elem)} .g-cuda{fill:var(--g-cuda)} .g-other{fill:var(--g-other)}
.k-before{fill:var(--before)} .k-after{fill:var(--after)} .k-bad{fill:var(--bad)} .k-busy{fill:var(--busy)} .k-idle-bg{fill:var(--idle-bg)}
.k-idle-line{stroke:var(--idle-line);stroke-width:1} .k-idle{stroke:var(--idle-line);stroke-width:.5}
.k-grid{stroke:var(--rule);stroke-width:1;stroke-opacity:.55} .k-axis{stroke:var(--rule);stroke-width:1}
.k-zero{stroke:var(--ink-3);stroke-width:1} .k-noise{fill:var(--before);fill-opacity:.12}
.k-mark{stroke:var(--ink-3);stroke-dasharray:5 4;stroke-width:1}
.k-line{fill:none;stroke:var(--accent);stroke-width:2.4;stroke-linejoin:round} .k-roof{stroke:var(--ink-3);stroke-width:1;stroke-dasharray:6 4}
body.present{overflow:hidden;background:#000} body.present .top,body.present .notes{display:none}
body.present .deck{max-width:none;padding:0;height:100vh;display:grid;place-items:center}
body.present .unit{display:none} body.present .unit.on{display:block;width:min(100%,177.777778vh)}
body.present .slide{border:0;border-radius:0;box-shadow:none}
@media(max-width:640px){.top-in{grid-template-columns:minmax(0,1fr)} .btn{justify-self:start}}
@page{size:1280px 720px;margin:0}
@media print{
  html{scrollbar-gutter:auto} body{background:var(--sheet);print-color-adjust:exact;-webkit-print-color-adjust:exact}
  .top,.notes{display:none!important} .deck,body.present .deck{display:block;padding:0;max-width:none;height:auto}
  .unit,body.present .unit{display:block;width:1280px;break-after:page;page-break-after:always}
  .slide{width:1280px;height:720px;border:0;border-radius:0;box-shadow:none} .unit:last-child{break-after:auto;page-break-after:auto}}
"""

JS = r"""
(() => {
  const units = [...document.querySelectorAll('.unit')];
  let i = 0;
  const show = n => { i = Math.max(0, Math.min(units.length - 1, n)); units.forEach((u, k) => u.classList.toggle('on', k === i)); window.vpFit && vpFit(); };
  const start = () => { document.body.classList.add('present'); show(i);
    const el = document.documentElement; if (el.requestFullscreen) el.requestFullscreen().catch(() => {}); };
  const stop = () => { document.body.classList.remove('present'); units[i].scrollIntoView({block: 'start'});
    if (document.fullscreenElement) document.exitFullscreen().catch(() => {}); };
  document.getElementById('present').addEventListener('click', () => { i = 0; start(); });
  units.forEach((u, k) => u.querySelector('.slide').addEventListener('dblclick', () => { i = k; start(); }));
  document.addEventListener('keydown', e => {
    if (!document.body.classList.contains('present')) { if (e.key === 'p' || e.key === 'P') { i = 0; start(); } return; }
    if (['ArrowRight', 'PageDown', ' ', 'Enter'].includes(e.key)) { e.preventDefault(); show(i + 1); }
    else if (['ArrowLeft', 'PageUp', 'Backspace'].includes(e.key)) { e.preventDefault(); show(i - 1); }
    else if (e.key === 'Home') show(0); else if (e.key === 'End') show(units.length - 1);
    else if (e.key === 'Escape') stop();
  });
  // Đo toàn bộ ô thân, chọn zoom 0,75–1,3; phần dư phía trên không vượt 1,5cqw.
  const fit = () => document.querySelectorAll('.slide').forEach(sl => {
    const c = sl.querySelector('.fit'), slot = sl.querySelector('.content');
    if (!c || !slot || !slot.offsetParent) return;
    slot.style.paddingTop = '0px'; c.style.zoom = 1;
    const avail = slot.clientHeight;
    for (let tick = 52; tick >= 30; tick--) {
      c.style.zoom = tick / 40;
      if (c.getBoundingClientRect().height <= avail && c.scrollWidth <= c.clientWidth + 2 && c.getBoundingClientRect().width <= slot.clientWidth + 2) break;
    }
    const spare = Math.max(0, avail - c.getBoundingClientRect().height);
    if (!sl.classList.contains('cover')) slot.style.paddingTop = Math.min(spare / 2, sl.clientWidth * .015) + 'px';
  });
  window.vpFit = fit;
  let t; window.addEventListener('resize', () => { clearTimeout(t); t = setTimeout(fit, 120); });
  window.addEventListener('beforeprint', fit);
  (document.fonts ? document.fonts.ready : Promise.resolve()).then(fit);
  document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement && document.body.classList.contains('present')) stop(); });
  document.addEventListener('click', e => { if (document.body.classList.contains('present') && !e.target.closest('.btn')) show(i + 1); });
})();
"""


def slide(n: int, total: int, who: str, title: str, body: str, step: int = 0, ca: str = "", kick: str = "",
          lead: str = "", notes: str = "", cls: str = "", src: str = "") -> str:
    """Một trang 16:9: tiến độ mảnh, tên người nói, thân co giãn và nguồn hai dòng."""
    if "title-slide" in cls.split() and "cover" not in cls.split():
        cls += " cover"
    band = "".join(f'<span class="{"on" if k == step else "done" if k < step else ""}"></span>' for k in range(1, 7))
    progress = f"Bước {step}/6 · {STEPS[step - 1]}" if 1 <= step <= 6 else "VisionProf · bảo vệ cuối kỳ"  # kicker đã nằm trên tiêu đề
    journey = f'<div class="journey">{escape(progress)}'
    journey += f'<nav class="band" aria-label="Bước {step} trên 6">{band}</nav>' if step else ""
    name, role = WHO[who]
    kick = re.sub(r"^Bước \d+ · ", "", kick)  # đầu trang đã ghi bước
    head = (f'<p class="kick">{escape(kick)}</p>' if kick else "") + f"<h2>{title}</h2>" + (f'<p class="lead">{lead}</p>' if lead else "")
    # Tô đúng vai trò trước/sau và mũi tên ở ô số, giữ nguyên nội dung trang gọi.
    body = re.sub(r'(<div class="tile">.*?<strong>)([^<]*)(</strong>)', _tile_value, body, flags=re.S)
    src_html = f'<p class="src">{src}</p>' if src else "<span></span>"
    note_html = (f'<details class="notes"><summary>Lời nói · {escape(name.split()[-1])}</summary>{notes}</details>' if notes else "")
    return (f'<div class="unit" id="s{n:02d}"><section class="slide {cls}" data-who="{who}" aria-label="Trang {n}">'
            f'<div class="slide-head">{journey}</div><div class="speaker"><b>{escape(name)}</b><span>{escape(role)}</span></div></div>'
            f'<div class="body"><div>{head}</div><div class="content"><div class="fit">{body}</div></div></div>'
            f'<div class="foot">{src_html}<span class="num">{n} / {total}</span></div></section>{note_html}</div>')


def _tile_value(match: re.Match[str]) -> str:
    """Chỉ thêm span vào số trước → sau; không thay chữ hay đơn vị."""
    value = match[2]
    if "→" in value:
        before, after = value.split("→", 1)
        value = f'<span class="baseline">{before}</span><span class="arrow">→</span><span class="optimized">{after}</span>'
    return match[1] + value + match[3]


def page(slides_html: str, title: str = "VisionProf cuối kỳ") -> str:
    return ('<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{escape(title)}</title><meta name="claude:viewport-fit-sides" content="cover">'
            '<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap">'
            f"<style>{CSS}</style>"
            '<header class="top"><div class="top-in"><div><h1>VisionProf · Bảo vệ cuối kỳ</h1>'
            '<p>Đọc: cuộn xuống, mở "Lời nói" dưới mỗi trang. Trình chiếu: bấm nút hoặc phím P; ← → chuyển trang, Esc thoát.</p></div>'
            '<button class="btn" id="present" type="button">Trình chiếu</button></div></header>'
            f'<main class="deck">{slides_html}</main><script>{JS}</script></html>')

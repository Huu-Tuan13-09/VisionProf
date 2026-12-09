"""Khung bộ slide: token màu, chữ, bố cục 16:9 co theo bề rộng (đơn vị cqw), chế độ đọc / trình chiếu / in."""

from __future__ import annotations

from html import escape
import re

WHO = {"tri": ("Trương Công Trí", "TV2 · Mức Model"), "quan": ("Võ Trần Anh Quân", "TV1 · Mức Layer → Kernel"),
       "tuan": ("Phạm Hữu Tuân", "TV3 · Mức Giai đoạn")}
SECTION = {"tri": "Phần 1/3 · Mức Model", "quan": "Phần 2/3 · Mức Layer → Kernel", "tuan": "Phần 3/3 · Mức Giai đoạn"}

CSS = r"""
/* Bài nói kỹ thuật tối giản; cqw giữ hình học 16:9 ở mọi chế độ. */
:root{
  color-scheme:light; --paper:#F1F3F7; --sheet:#FFFFFF; --ink:#172033; --ink-2:#46536A; --ink-3:#67748A; --rule:#D9DFE9;
  --accent:#2457D6; --tri:#3157C8; --quan:#087E8B; --tuan:#5262A8;
  --head-bg:#F1F4F9; --hl:#EAF0FF; --before:#8993A4; --after:#2457D6; --busy:#2457D6; --waste:#C66A3D;
  --idle-bg:#F3F2EE; --idle-line:#A7ACB8; --good:#0F7A5C; --warn:#94651D; --bad:#C8402B;
  --good-bg:#E8F4EF; --warn-bg:#FBF2DF; --bad-bg:#FBECE8;
  --g-tc:#2457D6; --g-layout:var(--waste); --g-elem:#7894CF; --g-cuda:#5C6D89; --g-other:#AAB3C1;
  --f-body:"Be Vietnam Pro","Segoe UI",Arial,sans-serif; --f-mono:"JetBrains Mono",Consolas,monospace;
}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){
  color-scheme:dark; --paper:#111827; --sheet:#19243A; --ink:#F4F7FC; --ink-2:#CFD7E7; --ink-3:#AAB6CC; --rule:#33415B;
  --accent:#8EACFF; --tri:#9BB3FF; --quan:#63C5CF; --tuan:#A7B3FF; --head-bg:#222F49; --hl:#26395F;
  --before:#8996AA; --after:#8EACFF; --busy:#8EACFF; --waste:#E59A70; --idle-bg:#302D35; --idle-line:#E59A70; --good:#76C5AC; --warn:#E8C788; --bad:#F08C7A;
  --good-bg:#233E35; --warn-bg:#433C2B; --bad-bg:#472E2B;
  --g-tc:#8EACFF; --g-layout:var(--waste); --g-elem:#7396DA; --g-cuda:#8797B1; --g-other:#B0BDCF;
}}
:root[data-theme="dark"]{
  color-scheme:dark; --paper:#111827; --sheet:#19243A; --ink:#F4F7FC; --ink-2:#CFD7E7; --ink-3:#AAB6CC; --rule:#33415B;
  --accent:#8EACFF; --tri:#9BB3FF; --quan:#63C5CF; --tuan:#A7B3FF; --head-bg:#222F49; --hl:#26395F;
  --before:#8996AA; --after:#8EACFF; --busy:#8EACFF; --waste:#E59A70; --idle-bg:#302D35; --idle-line:#E59A70; --good:#76C5AC; --warn:#E8C788; --bad:#F08C7A;
  --good-bg:#233E35; --warn-bg:#433C2B; --bad-bg:#472E2B;
  --g-tc:#8EACFF; --g-layout:var(--waste); --g-elem:#7396DA; --g-cuda:#8797B1; --g-other:#B0BDCF;
}
*{box-sizing:border-box}
html{scrollbar-gutter:stable}
body{background:var(--paper);color:var(--ink);font:400 16px var(--f-body);margin:0}
b,strong{font-weight:600}
.top{position:sticky;top:env(safe-area-inset-top,0px);z-index:5;background:var(--paper);border-bottom:1px solid var(--rule);
  padding:10px max(16px,env(safe-area-inset-right,0px)) 10px max(16px,env(safe-area-inset-left,0px))}
.top-in{max-width:1180px;margin:0 auto;display:grid;grid-template-columns:minmax(0,1fr) auto;gap:12px;align-items:center}
.top h1{font-size:16px;margin:0;font-weight:600} .top p{margin:3px 0 0;color:var(--ink-2);font-size:16px}
.btn{font:600 16px var(--f-body);padding:9px 16px;border-radius:6px;border:0;background:var(--ink);color:var(--sheet);cursor:pointer}
.btn:focus-visible{outline:2px solid var(--accent);outline-offset:3px}
.deck{max-width:1212px;margin:0 auto;display:grid;gap:28px;padding:24px max(16px,env(safe-area-inset-right,0px)) 64px max(16px,env(safe-area-inset-left,0px))}
.unit{display:grid;gap:8px;min-width:0}
.slide{container-type:inline-size;aspect-ratio:16/9;width:100%;background:var(--sheet);border:1px solid var(--rule);
  box-shadow:0 6px 24px #14161B08;border-radius:4px;overflow:hidden;position:relative;display:grid;grid-template-rows:auto minmax(0,1fr) auto}
.slide[data-who="tri"]{--who:var(--tri)} .slide[data-who="quan"]{--who:var(--quan)} .slide[data-who="tuan"]{--who:var(--tuan)}
.slide-head{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2cqw;padding:2cqw 3.5cqw 0;min-height:6cqw;align-items:start}
.journey{font-size:1.25cqw;line-height:1.5;color:var(--ink-2)}
.band{display:flex;gap:.55cqw;margin-top:.55cqw} .band span{display:block;width:3.1cqw;height:.18cqw;min-height:2px;background:var(--rule);border-radius:2px}
.band .on{background:var(--who)}
.speaker{display:grid;grid-template-columns:auto minmax(0,1fr);gap:.28cqw .6cqw;align-items:center}
.speaker::before{content:"";width:.65cqw;height:.65cqw;border-radius:50%;background:var(--who)}
.speaker b{font-size:1.3cqw;line-height:1.4;font-weight:600} .speaker span{grid-column:2;font-size:1.1cqw;line-height:1.4;color:var(--ink-3)}
.body{padding:1.4cqw 3.5cqw 1.5cqw;display:grid;grid-template-rows:auto minmax(0,1fr);gap:2.5cqw;min-height:0}
.body>*{min-width:0} .content{min-height:0;display:grid;align-items:start} .fit{min-width:0;align-self:start}
.kick{font-size:1.35cqw;line-height:1.4;font-weight:600;color:var(--accent);margin:0 0 .65cqw;letter-spacing:.02em}
.slide h2{font-size:3.35cqw;line-height:1.2;margin:0;font-weight:700;letter-spacing:-.035em;text-wrap:balance}
.slide h2 .seg{display:inline-block}
.lead{font-size:1.8cqw;line-height:1.48;color:var(--ink-2);margin:1cqw 0 0;max-width:89cqw;text-wrap:pretty}
.vs>div{border-top:2px solid var(--rule);padding-top:1.2cqw}.vs>div:last-child{border-top-color:var(--accent)}
.colh{font-size:1.35cqw;font-weight:600;color:var(--ink-3);margin:0 0 1cqw}.colh.on{color:var(--accent)}
.grid2{display:grid;grid-template-columns:minmax(0,62fr) minmax(0,38fr);gap:2.4cqw;align-items:start;min-height:0}
.grid2.even{grid-template-columns:repeat(2,minmax(0,1fr))} .grid2.wide{grid-template-columns:minmax(0,62fr) minmax(0,38fr)}
.grid2>*{min-width:0} .fig{min-width:0} .fig svg{width:100%;height:auto;display:block}
.fig img{max-width:100%;border-radius:4px!important}
.pts{margin:0;padding:0;list-style:none;display:grid;gap:1.2cqw;align-content:start}
.pts li{position:relative;font-size:1.8cqw;line-height:1.48;color:var(--ink-2);padding-left:1.4cqw;overflow-wrap:anywhere}
.pts li::before{content:"";position:absolute;left:0;top:.67em;width:.5cqw;height:.18cqw;background:var(--accent);border-radius:1px}
.pts b,.lead b{color:var(--ink);font-weight:600}
.big{display:grid;gap:.8cqw;margin-bottom:1.3cqw} .big strong{font-size:4.6cqw;line-height:1.15;font-weight:700;letter-spacing:-.045em;font-variant-numeric:tabular-nums}
.big span{font-size:1.5cqw;line-height:1.5;color:var(--ink-2)}
.tiles{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.6cqw}
.tile{background:var(--head-bg);border:0;border-top:3px solid var(--accent);border-radius:3px;padding:1.3cqw;display:grid;gap:1cqw;align-content:start}
.tile strong{color:var(--accent);font-size:3.6cqw;line-height:1.3;font-weight:700;letter-spacing:-.045em;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
.tile span{font-size:1.25cqw;color:var(--ink-3);line-height:1.5} .tile .arrow{font:inherit;color:var(--ink-3)}
.tile .baseline{font:inherit;color:var(--before)} .tile .optimized{font:inherit;color:var(--accent)}
table.t{border-collapse:collapse;width:100%;align-self:start;font-size:1.55cqw;line-height:1.4;font-variant-numeric:tabular-nums}
.t th{background:none;font-weight:600;color:var(--ink-3);text-align:left;font-size:1.3cqw;
  padding:.6cqw .8cqw .8cqw;border-bottom:1.5px solid var(--ink);vertical-align:bottom}
.t td{padding:.8cqw;border-bottom:1px solid var(--rule);vertical-align:top;overflow-wrap:break-word}
.t td:first-child,.t th:first-child{padding-left:0} .t td:last-child,.t th:last-child{padding-right:0}
.n,.t td.n,.t th.n{text-align:right;font-variant-numeric:tabular-nums} .t tr.hl td{background:var(--hl);font-weight:600}
.t tr.hl td:first-child{box-shadow:inset .28cqw 0 var(--accent);padding-left:1cqw}
code{font-family:var(--f-mono);font-size:.92em;overflow-wrap:anywhere} .mono{font-family:var(--f-body)}
.pill{display:inline-block;font-size:1.25cqw;font-weight:600;padding:.2cqw .65cqw;border-radius:999px;background:var(--head-bg)}
.ok{color:var(--good)} .no{color:var(--bad)} .warn{color:var(--warn)} .mut{color:var(--ink-3)}
.t :is(.ok,.no,.warn){display:inline-block;border-radius:999px;padding:.18cqw .6cqw;font-size:.9em;line-height:1.4;font-weight:600}
.t .ok{background:var(--good-bg)} .t .no{background:var(--bad-bg)} .t .warn{background:var(--warn-bg)}
.src{font-size:1.1cqw;line-height:1.4;color:var(--ink-3);margin:.7cqw 0 0;overflow-wrap:anywhere}
.foot{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2cqw;align-items:center;min-height:4.5cqw;
  border-top:1px solid var(--rule);margin:0 3.5cqw;padding:.7cqw 0;color:var(--ink-3)}
.foot .src{font-size:1.1cqw;line-height:1.4;margin:0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}
.foot .num{font-size:1.25cqw;font-weight:500;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}
.notes{font-size:16px;line-height:1.6;color:var(--ink-2);background:var(--sheet);border:1px solid var(--rule);border-radius:4px;padding:10px 14px;overflow-wrap:anywhere}
.notes summary{cursor:pointer;font-weight:600;color:var(--ink)} .notes p{margin:.5em 0 0;max-width:75ch}
.cover .body{padding-top:2cqw} .cover h2{font-size:4.65cqw;line-height:1.12;letter-spacing:-.04em;max-width:82cqw}
.cover .lead{font-size:1.8cqw;max-width:76cqw;margin-top:1.5cqw} .cover .fit{align-self:end}
.slide::before{content:"";position:absolute;z-index:2;inset:0 auto 0 0;width:.5cqw;background:var(--who)}
.dark{--sheet:#0E1630;--ink:#F5F7FF;--ink-2:#D4DDF1;--ink-3:#A8B6D2;--rule:#34415E;--head-bg:#182545;--hl:#1D3158;
  --accent:#8EACFF;--before:#8996AA;--after:#8EACFF;--busy:#8EACFF;--waste:#E59A70;--good:#78D3B7;--warn:#F0CA7B;--bad:#F39180;
  background:linear-gradient(128deg,#0E1630 0%,#142344 64%,#101A35 100%);color:var(--ink);border-color:#34415E}
.dark::after{content:"";position:absolute;inset:auto 0 0 0;height:.55cqw;background:linear-gradient(90deg,#2457D6,transparent 68%);opacity:.8}
.dark .journey,.dark .band{display:none}.dark .speaker span{color:#B9C7E0}.dark .kick{color:#9BB6FF}
.dark .slide h2{max-width:88cqw}.cover .hero{position:absolute;z-index:0;inset:28% 4% 8% 24%;opacity:.2;pointer-events:none}
.cover .hero svg,.cover .hero img{width:100%;height:100%;object-fit:contain;filter:saturate(.75)}
.cover .body,.cover .slide-head,.cover .speaker,.cover .foot,.divider .body,.divider .slide-head,.divider .speaker,.divider .foot{position:relative;z-index:1}
.divider .body{grid-template-rows:auto minmax(0,1fr)}.divider .body>div:first-child::before{content:attr(data-section);display:block;color:#9BB6FF;font-size:2cqw;font-weight:600;margin:0 0 1.2cqw}
.divider .speaker{transform:scale(1.08);transform-origin:right top}.divider .speaker b{font-size:1.8cqw}.divider .speaker span{font-size:1.3cqw}
.divider .lead{max-width:72cqw}.divider .body{padding-top:1.8cqw}
.thanks .body{align-content:center}.thanks h2{font-size:5cqw}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(20cqw,1fr));gap:1.5cqw;align-items:stretch}
.kpi{background:var(--head-bg);border:1px solid var(--rule);border-radius:.55cqw;padding:1.4cqw;display:grid;gap:.55cqw;align-content:start}
.kpi span{font-size:1.25cqw;color:var(--ink-2);font-weight:600}.kpi strong{font-size:4cqw;line-height:1.08;color:var(--accent);font-variant-numeric:tabular-nums;letter-spacing:-.04em}.kpi em{font-size:1.25cqw;line-height:1.4;color:var(--ink-3);font-style:normal}
.media{margin:0;min-width:0;border:1px solid var(--rule);border-radius:.55cqw;padding:.5cqw;background:var(--sheet);overflow:hidden}
.media>img,.media>svg{display:block;width:100%;max-height:100%;object-fit:contain;border-radius:.35cqw}.media figcaption{font-size:1.1cqw;color:var(--ink-3);line-height:1.4;margin:.5cqw .5cqw .2cqw}
.samples{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.25cqw}.samples>div{min-width:0;border:1px solid var(--rule);border-radius:.55cqw;background:var(--sheet);overflow:hidden;padding-bottom:.5cqw}
.samples>div>figure:first-child{height:10cqw;display:grid;place-items:center;overflow:hidden;background:var(--head-bg);padding:0;border:0;border-radius:0}.samples img,.samples svg{width:100%;height:100%;object-fit:cover}
.samples h3,.samples>div>b{display:block;font-size:1.5cqw;margin:1cqw 1cqw .35cqw}.samples>div>span,.samples p{display:block;font-size:1.25cqw;line-height:1.4;color:var(--ink-2);margin:.3cqw 1cqw 1cqw}
.samples .quote em{display:block;font-style:normal;font-size:1.25cqw;margin-top:.5cqw;color:var(--ink-2)}
.quote{background:#EAF0FF;border-left:.35cqw solid var(--accent);border-radius:.35cqw;padding:1.5cqw 1.8cqw;color:#243454;font-size:1.65cqw;line-height:1.5;font-style:italic}
.dark .quote{background:#1A2B4D;color:#E6EDFF;border-color:#8EACFF}.crop{overflow:hidden;border-radius:.55cqw;border:1px solid var(--rule)}.crop img,.crop svg{display:block;width:100%;height:100%;object-fit:cover}
.team{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.6cqw}
.team div{border:0;border-top:1px solid var(--rule);padding:1.3cqw 0 0;font-size:1.3cqw;line-height:1.55;color:var(--ink-2)}
.team b{display:block;color:var(--ink);font-size:1.5cqw;margin-bottom:.7cqw;font-weight:600}
.team b::before{content:"";display:inline-block;width:.7cqw;height:.7cqw;border-radius:50%;background:var(--accent);margin-right:.65cqw}
.flow{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:.9cqw;align-items:start}
.flow div{border:0;border-top:4px solid var(--c);padding:1cqw .5cqw 0;font-size:1.4cqw;line-height:1.5;display:grid;gap:.6cqw;color:var(--ink-2)}
.flow div i{font-style:normal;font-size:3.4cqw;line-height:1;font-weight:700;color:var(--c);letter-spacing:-.04em}
.flow-back{height:2.6cqw;margin:.8cqw 8.3% 0;border:2px solid var(--rule);border-top:0;border-radius:0 0 .9cqw .9cqw;position:relative}
.flow-back::before{content:"";position:absolute;left:-.8cqw;top:-1.3cqw;border:.7cqw solid transparent;border-bottom:1.1cqw solid var(--ink-3)}
.pair{display:grid;gap:.45cqw;margin:.2cqw 0}.pair i{display:block;height:1.3cqw;border-radius:0 .3cqw .3cqw 0;background:var(--before)}.pair i.on{background:var(--after)}
.flow div b{font-size:1.5cqw;color:var(--ink)} .flow div em{font-style:normal;font-size:1.25cqw;font-weight:500;color:var(--ink-3)}
svg text{font-family:var(--f-body);font-variant-numeric:tabular-nums} svg text.t-1{fill:var(--ink)} svg text.t-2{fill:var(--ink-2)} svg .t-3{fill:var(--ink-3)}
svg text.t-on{fill:#172033} .g-tc{fill:var(--g-tc)} .g-layout{fill:var(--g-layout)} .g-elem{fill:var(--g-elem)} .g-cuda{fill:var(--g-cuda)} .g-other{fill:var(--g-other)}
.k-before{fill:var(--before)} .k-after{fill:var(--after)} .k-bad{fill:var(--waste)} .k-busy{fill:var(--busy)} .k-waste{fill:var(--waste)} .k-idle-bg{fill:var(--idle-bg)}
.dark svg text.t-on{fill:#101A30}.k-idle-line{stroke:var(--waste);stroke-width:1} .k-idle{stroke:var(--waste);stroke-width:.5}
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
/* Lớp bổ sung cho trang (dung.py): trang tối giữ tên người nói bên phải; thẻ luật; thẻ số vừa một hàng; ảnh cắt cận. */
.dark .speaker{grid-column:2}.divider .speaker{visibility:hidden;transform:none}
.cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1.2cqw;margin-bottom:1.4cqw}
.card{border:1px solid var(--rule);border-top:3px solid var(--good);border-radius:.55cqw;padding:1cqw 1.2cqw;display:grid;gap:.45cqw;align-content:start}
.card.no{border-top-color:var(--waste)} .card b{font-size:1.6cqw;line-height:1.35} .card em{font-style:normal;font-size:1.35cqw;color:var(--ink-3)}
.card p{margin:0;font-size:1.5cqw;line-height:1.45;color:var(--ink-2)} .card .pill{justify-self:start;font-size:1.4cqw}
.kpi strong{font-size:3cqw} .kpis:has(>.kpi:nth-child(4)) .kpi strong{font-size:2.5cqw}
.kpis.cases .kpi p{margin:.4cqw 0 0;font-size:1.35cqw;line-height:1.45;color:var(--ink-2)}
.vs .line{margin:0;font-size:1.5cqw;line-height:1.45;color:var(--ink-2)}
.pts.row{grid-template-columns:repeat(2,minmax(0,1fr));gap:2.4cqw;margin-top:1.6cqw}
.media.plain{border:0;padding:0;background:none} .media figcaption{font-size:1.25cqw!important}
.t.dense td{padding:.42cqw .8cqw}.t.dense td:first-child{padding-left:0}.t.dense{font-size:1.4cqw}.media.photo svg{max-height:25cqw;width:auto;margin:0 auto}
.cards.big{gap:2cqw;margin-top:1cqw}.cards.big .card{padding:2cqw;gap:1.1cqw;border-top-width:5px}.cards.big .card b{font-size:2.2cqw}.cards.big .card p{font-size:1.95cqw}.card.next{border-top-color:var(--accent)}
.samples>div>figure:first-child{position:relative}.samples>div>figure:first-child>img{position:absolute;inset:0}
.t svg.cb{display:inline-block;width:5.2cqw;height:1.1cqw;vertical-align:-.1cqw;margin-left:.7cqw} svg .k-track{fill:var(--rule);fill-opacity:.45}
svg .k-roof{fill:none} svg .k-arrow{stroke:var(--ink-3)} svg .who-tri{fill:var(--tri)} svg .who-quan{fill:var(--quan)}
svg .who-tuan{fill:var(--tuan)} svg .who-all{fill:var(--ink-3)}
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
  // Đo toàn bộ ô thân, chọn zoom 0,9–1,15; phần dư phía trên không vượt 1,5cqw.
  const fit = () => document.querySelectorAll('.slide').forEach(sl => {
    const c = sl.querySelector('.fit'), slot = sl.querySelector('.content');
    if (!c || !slot || !slot.offsetParent) return;
    slot.style.paddingTop = '0px'; c.style.zoom = 1;
    const avail = slot.clientHeight;
    for (let tick = 46; tick >= 36; tick--) {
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
    """Một trang 16:9: nhãn phần, tên người nói, thân co giãn và nguồn."""
    del step  # Tương thích với nơi gọi cũ; tiến độ nay theo người nói.
    appendix = title.startswith("Phụ lục")
    if "title-slide" in cls.split() and "cover" not in cls.split():
        cls += " cover"
    classes = set(cls.split())
    if classes & {"cover", "divider", "thanks"}:  # trang nào nền tối do dung.py chỉ định rõ, không tự đoán
        classes.add("dark")
    if title.lower().startswith(("cảm ơn", "xin cảm ơn")):
        classes.update(("thanks", "dark"))
    cls = " ".join(classes)
    band = "".join(f'<span class="{"on" if k == who else ""}"></span>' for k in ("tri", "quan", "tuan"))
    progress = "Phụ lục · Hỏi đáp" if appendix else SECTION[who]
    journey = f'<div class="journey">{escape(progress)}<nav class="band" aria-label="Tiến độ 3 phần">{band}</nav></div>'
    name, role = WHO[who]
    kick = re.sub(r"^Bước \d+ · ", "", kick)
    if "|" in title:  # điểm ngắt dòng do người viết chọn: mỗi đoạn một khối, không ngắt giữa từ ghép tiếng Việt
        title = " ".join(f'<span class="seg">{p.strip()}</span>' for p in title.split("|"))
    head = (f'<p class="kick">{escape(kick)}</p>' if kick else "") + f"<h2>{title}</h2>" + (f'<p class="lead">{lead}</p>' if lead else "")
    # Tô đúng vai trò trước/sau và mũi tên ở ô số, giữ nguyên nội dung trang gọi.
    body = re.sub(r'(<div class="tile">.*?<strong>)([^<]*)(</strong>)', _tile_value, body, flags=re.S)
    src_html = f'<p class="src">{src}</p>' if src else "<span></span>"
    note_html = (f'<details class="notes"><summary>Lời nói · {escape(name.split()[-1])}</summary>{notes}</details>' if notes else "")
    section_label = "" if appendix else SECTION[who]
    return (f'<div class="unit" id="s{n:02d}"><section class="slide {cls}" data-who="{who}" aria-label="Trang {n}">'
            f'<div class="slide-head">{journey}<div class="speaker"><b>{escape(name)}</b><span>{escape(role)}</span></div></div>'
            f'<div class="body"><div data-section="{escape(section_label)}">{head}</div><div class="content"><div class="fit">{body}</div></div></div>'
            f'<div class="foot">{src_html}<span class="num">{n} / {total}</span></div></section>{note_html}</div>')


def pair_bar(before: float, after: float) -> str:
    """Hai thanh trong thẻ số: trước (xám, dài đủ) và sau (xanh, dài theo tỉ lệ sau ÷ trước); không thêm chữ."""
    if not (before and after):
        return ""
    pct = max(2.0, min(100.0, after / before * 100))
    return (f'<div class="pair" role="img" aria-label="sau còn {pct:.0f}% so với trước">'
            f'<i></i><i class="on" style="width:{pct:.1f}%"></i></div>')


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

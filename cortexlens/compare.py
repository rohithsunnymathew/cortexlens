"""Compare two exported runs (viewer → "Export run") and write an HTML report.

    cortexlens compare original.json edited.json --plan edit_plan.json -o report.html

Answers: which experts did model B route to more or less than model A, per layer
and per loop pass, and (with --plan) how much routing weight went to the experts
you deliberately biased.
"""

from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path
from typing import Optional


def load_run(path: str) -> dict:
    data = json.loads(Path(path).read_text())
    if data.get("format") != "cortexlens-run/1":
        raise ValueError(f"{path} is not a cortexlens run export")
    return data


def load_plan(path: Optional[str]) -> dict[int, set[int]]:
    """Biased experts per layer. Accepts the router-edit plan ({"layers": [{"layer", "experts"}]})
    or a plain {"<layer>": [experts]} mapping."""
    if not path:
        return {}
    data = json.loads(Path(path).read_text())
    if isinstance(data, dict) and "layers" in data:
        return {int(L["layer"]): set(map(int, L["experts"])) for L in data["layers"]}
    return {int(k): set(map(int, v)) for k, v in data.items()}


def _segments(runs: list[dict]) -> tuple[set[int], list[str]]:
    core = {r["layer"] for run in runs for s in run["steps"] for r in s["records"] if r["loop"] > 0}
    loops = 1 + max((r["loop"] for run in runs for s in run["steps"] for r in s["records"]), default=0)
    if not core:
        return core, ["all layers"]
    return core, ["prelude"] + [f"loop pass {i + 1}" for i in range(loops)] + ["coda"]


def _segment(rec: dict, core: set[int]) -> str:
    if not core:
        return "all layers"
    if rec["layer"] in core:
        return f"loop pass {rec['loop'] + 1}"
    return "prelude" if rec["layer"] < min(core) else "coda"


def analyse(run: dict, n_tokens: int, core: set[int], segs: list[str], plan: dict[int, set[int]]) -> dict:
    L = run["model"]["n_layers"]
    E = run["model"].get("n_experts") or 0
    sel = {s: [[0] * E for _ in range(L)] for s in segs + ["all"]}
    passes = {s: [0] * L for s in segs + ["all"]}
    bw, tw = defaultdict(float), defaultdict(float)
    for step in run["steps"][:n_tokens]:
        for r in step["records"]:
            seg = _segment(r, core)
            for key in (seg, "all"):
                passes[key][r["layer"]] += 1
            for e, w in r.get("experts") or []:
                if e >= E:
                    continue
                for key in (seg, "all"):
                    sel[key][r["layer"]][e] += 1
                    tw[key] += w
                    if e in plan.get(r["layer"], ()):
                        bw[key] += w
    freq = {
        k: [[round(c / passes[k][l], 4) if passes[k][l] else None for c in row] for l, row in enumerate(m)]
        for k, m in sel.items()
    }
    share = {k: (bw[k] / tw[k] if tw[k] else None) for k in segs + ["all"]}
    return {"freq": freq, "share": share}


def build_report(a_path: str, b_path: str, plan_path: Optional[str] = None, labels=("A", "B"),
                 max_tokens: Optional[int] = None) -> tuple[str, dict]:
    A, B = load_run(a_path), load_run(b_path)
    for k in ("n_layers", "n_experts"):
        if A["model"].get(k) != B["model"].get(k):
            raise ValueError(f"runs disagree on {k}: {A['model'].get(k)} vs {B['model'].get(k)}")
    if not A["model"].get("n_experts"):
        raise ValueError("compare needs a mixture-of-experts model (no routing in these runs)")
    plan = load_plan(plan_path)
    n = min(len(A["steps"]), len(B["steps"]), max_tokens or 10**9)
    same = 0
    while same < n and A["steps"][same]["token_id"] == B["steps"][same]["token_id"]:
        same += 1
    core, segs = _segments([A, B])
    ra, rb = analyse(A, n, core, segs, plan), analyse(B, n, core, segs, plan)
    E = A["model"]["n_experts"]
    K = A["model"].get("experts_per_token") or 0

    # top changes across all passes
    changes = []
    for l, (row_a, row_b) in enumerate(zip(ra["freq"]["all"], rb["freq"]["all"])):
        for e, (fa, fb) in enumerate(zip(row_a, row_b)):
            if fa is None or fb is None:
                continue
            if fa or fb:
                changes.append({"layer": l, "expert": e, "a": fa, "b": fb, "d": round(fb - fa, 4),
                                "biased": e in plan.get(l, ())})
    changes.sort(key=lambda c: -abs(c["d"]))

    summary = {
        "labels": list(labels),
        "tokens": n,
        "same_prefix": same,
        "segments": segs,
        "share_a": ra["share"],
        "share_b": rb["share"],
        "uniform_share": (len(next(iter(plan.values()))) / E) if plan else None,
        "has_plan": bool(plan),
        "n_layers": A["model"]["n_layers"],
        "n_experts": E,
        "k": K,
        "model": A["model"].get("name"),
        "prompts": [A.get("prompt"), B.get("prompt")],
        "temps": [A.get("temperature"), B.get("temperature")],
    }
    data = {
        "summary": summary,
        "freq_a": ra["freq"],
        "freq_b": rb["freq"],
        "plan": {str(l): sorted(v) for l, v in plan.items()},
        "top": changes[:20],
        "tokens_a": [s["text"] for s in A["steps"][:n]],
        "tokens_b": [s["text"] for s in B["steps"][:n]],
    }
    return _render(data), summary


def _fmt_pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _finding(s: dict) -> str:
    la, lb = s["labels"]
    if s["has_plan"] and s["share_a"]["all"] is not None and s["share_b"]["all"] is not None:
        d = 100 * (s["share_b"]["all"] - s["share_a"]["all"])
        verb = "more" if d >= 0 else "less"
        return (f"{lb} sent {abs(d):.1f} points {verb} routing weight to the biased experts "
                f"({_fmt_pct(s['share_b']['all'])} vs {_fmt_pct(s['share_a']['all'])})")
    return f"Routing differences between {la} and {lb}, layer by layer"


def _render(data: dict) -> str:
    s = data["summary"]
    la, lb = (html.escape(x) for x in s["labels"])
    finding = html.escape(_finding(s))
    sub = (f"{html.escape(str(s['model']))} · {s['tokens']} tokens compared · "
           f"identical token path for the first {s['same_prefix']}")
    if s["same_prefix"] < s["tokens"]:
        sub += " (after that, differences also reflect different text)"
    if any(t not in (0, 0.0) for t in s["temps"]):
        sub += " · note: sampled at temperature > 0, so token paths diverge sooner"
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return (TEMPLATE
            .replace("%%TITLE%%", f"cortexlens · {la} vs {lb}")
            .replace("%%FINDING%%", finding)
            .replace("%%SUB%%", sub)
            .replace("%%DATA%%", payload))


def write_report(a_path, b_path, out, plan_path=None, labels=("A", "B"), max_tokens=None) -> dict:
    page, summary = build_report(a_path, b_path, plan_path, labels, max_tokens)
    Path(out).write_text(page)
    return summary


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>%%TITLE%%</title>
<style>
/* VOICE: lab notebook, calm and exact. IDEA: a routing ledger, model A vs B.
   PICTURE: layer × expert difference map. COLOUR: blue = A, orange = B; diverging blue↔red, grey midpoint.
   TYPE: system sans, tabular numbers. LAYOUT: finding, figures, pass bars, map, table, tokens. */
:root{color-scheme:light dark;--bg:#fff;--surface:#fff;--ink:#191919;--ink2:#666;--rule:#e4e4e4;--a:#257de0;--b:#f47230;
  --neg:#2370cd;--mid:#efefef;--pos:#d93b3c;--outline:#191919}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])){--bg:#121212;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--rule:#2e2e2e;--a:#338ced;--b:#e76624;--neg:#338ced;--mid:#383838;--pos:#eb6263;--outline:#efefef}}
:root[data-theme=dark]{--bg:#121212;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--rule:#2e2e2e;--a:#338ced;--b:#e76624;--neg:#338ced;--mid:#383838;--pos:#eb6263;--outline:#efefef}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 -apple-system,"SF Pro Text",Inter,"Segoe UI",system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1180px;margin:0 auto;padding:clamp(24px,4vw,56px) max(4vw,16px)}
h1{font-size:clamp(26px,3.4vw,40px);line-height:1.1;margin:0 0 10px;text-wrap:balance;font-weight:650;letter-spacing:-.01em}
h2{font-size:20px;margin:0 0 4px}
.sub{color:var(--ink2);margin:0 0 28px}
.prompts{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:12px;margin:0 0 28px}
.prompts div{border-left:3px solid var(--a);padding:2px 0 2px 12px;color:var(--ink2);font-size:14px}
.prompts div+div{border-color:var(--b)}
.prompts b{color:var(--ink);display:block;font-size:13px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));border-top:1px solid var(--rule);border-bottom:1px solid var(--rule);margin-bottom:40px}
.kpi{padding:16px 16px 16px 0}
.kpi+.kpi{padding-left:16px;border-left:1px solid var(--rule)}
.kpi .v{font-size:32px;font-weight:650;line-height:1.1}
.kpi .l{color:var(--ink2);font-size:13px}
section{margin:0 0 48px}
.note{color:var(--ink2);font-size:14px;margin:0 0 16px;max-width:70ch}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin:0 0 12px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.bars{display:grid;gap:14px}
.seg{display:grid;grid-template-columns:110px 1fr;gap:12px;align-items:center}
.seg .name{font-size:14px;color:var(--ink2)}
.pair{display:grid;gap:2px}
.bar{display:flex;align-items:center;gap:8px;height:18px}
.bar span{display:block;height:100%;border-radius:0 4px 4px 0;min-width:2px}
.bar em{font-style:normal;font-size:13px;color:var(--ink)}
.uni{font-size:12px;color:var(--ink2);margin-top:8px}
.filters{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 12px}
.filters button{font:inherit;font-size:13px;padding:8px 12px;min-height:36px;border-radius:8px;border:1px solid var(--rule);background:var(--surface);color:var(--ink);cursor:pointer}
.filters button[aria-pressed=true]{border-color:var(--ink);font-weight:600}
.filters button:focus-visible{outline:2px solid var(--a);outline-offset:2px}
.mapwrap{position:relative}
canvas#map{width:100%;display:block;border-radius:6px;background:var(--surface)}
.axis{display:flex;justify-content:space-between;color:var(--ink2);font-size:12px;margin-top:6px}
.scale{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--ink2);margin-top:10px}
.scale .g{height:10px;width:220px;border-radius:5px;background:linear-gradient(90deg,var(--neg),var(--mid),var(--pos))}
#tip{position:absolute;pointer-events:none;background:var(--surface);color:var(--ink);border:1px solid var(--rule);border-radius:8px;padding:8px 10px;font-size:13px;box-shadow:0 4px 16px rgba(0,0,0,.15);display:none;white-space:nowrap;z-index:2}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:right;padding:8px 10px;border-bottom:1px solid var(--rule)}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
th{color:var(--ink2);font-weight:500;font-size:13px}
td.up{color:var(--pos)}td.down{color:var(--neg)}
.tokens{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.tokens div{font:13px/1.7 ui-monospace,Menlo,monospace;white-space:pre-wrap;border:1px solid var(--rule);border-radius:8px;padding:12px;max-height:260px;overflow:auto}
.tokens mark{background:none;color:var(--pos);text-decoration:underline}
footer{color:var(--ink2);font-size:13px;border-top:1px solid var(--rule);padding-top:16px}
@media(max-width:600px){.seg{grid-template-columns:1fr}.kpi+.kpi{border-left:0;padding-left:0}th:nth-child(3),td:nth-child(3),th:nth-child(4),td:nth-child(4){display:none}}
</style></head><body><main>
<h1>%%FINDING%%</h1>
<p class="sub">%%SUB%%</p>
<div class="prompts" id="prompts"></div>
<div class="kpis" id="kpis"></div>

<section id="sec-bars">
  <h2>Weight on the biased experts, by stage</h2>
  <p class="note">Share of total routing weight that went to the experts in the edit plan, for each stage of the forward pass. Looped layers run once per pass, so each pass is shown separately.</p>
  <div class="legend" id="legend-ab"></div>
  <div class="bars" id="bars"></div>
  <div class="uni" id="uni"></div>
</section>

<section>
  <h2>Where routing changed</h2>
  <p class="note">Each cell is one expert in one layer: how much more often <b id="lb2"></b> selected it than <b id="la2"></b> (selection rate per layer pass). Outlined cells are the biased experts. Hover for values.</p>
  <div class="filters" id="filters" role="group" aria-label="Stage"></div>
  <div class="mapwrap"><canvas id="map" role="img" aria-label="Layer by expert difference map"></canvas><div id="tip"></div></div>
  <div class="axis"><span>expert 0 · bottom row = layer 0, top row = last layer</span><span id="axr"></span></div>
  <div class="scale"><span id="sl"></span><span class="g"></span><span id="sr"></span></div>
</section>

<section>
  <h2>Biggest changes</h2>
  <p class="note">Experts whose selection rate moved most, across all passes.</p>
  <div style="overflow-x:auto"><table id="top"><thead><tr><th>Layer</th><th>Expert</th><th></th><th></th><th>Change</th><th>Biased</th></tr></thead><tbody></tbody></table></div>
</section>

<section>
  <h2>What each model wrote</h2>
  <p class="note" id="tok-note"></p>
  <div class="tokens" id="tokens"></div>
</section>
<footer>Generated by cortexlens compare. Selection rate = share of passes through a layer in which the expert was in the top-k. Interpretation caution: correlation with prompt content is not proof of function.</footer>
</main>
<script>{
const D = %%DATA%%;
const S = D.summary, [LA, LB] = S.labels;
const $ = (id) => document.getElementById(id);
const esc = (x) => String(x ?? '').replace(/[&<>"']/g, (c) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct = (x) => x == null ? 'n/a' : (100 * x).toFixed(1) + '%';
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

$('prompts').innerHTML = [0, 1].map((i) => `<div><b>${esc(S.labels[i])} · temp ${esc(S.temps[i])}</b>${esc(S.prompts[i])}</div>`).join('');
$('la2').textContent = LA; $('lb2').textContent = LB;

const kp = [];
if (S.has_plan) {
  const d = S.share_b.all - S.share_a.all;
  kp.push([pct(S.share_a.all), `biased-expert weight · ${LA}`], [pct(S.share_b.all), `biased-expert weight · ${LB}`],
          [(d >= 0 ? '+' : '') + (100 * d).toFixed(1) + ' pts', 'change']);
}
kp.push([S.same_prefix + ' / ' + S.tokens, 'tokens with identical path']);
$('kpis').innerHTML = kp.map(([v, l]) => `<div class="kpi"><div class="v">${esc(v)}</div><div class="l">${esc(l)}</div></div>`).join('');

if (!S.has_plan) { $('sec-bars').style.display = 'none'; }
else {
  $('legend-ab').innerHTML = `<span><i style="background:var(--a)"></i>${esc(LA)}</span><span><i style="background:var(--b)"></i>${esc(LB)}</span>`;
  const segs = S.segments.filter((g) => S.share_a[g] != null || S.share_b[g] != null);
  const max = Math.max(...segs.flatMap((g) => [S.share_a[g] || 0, S.share_b[g] || 0]), S.uniform_share || 0) || 1;
  $('bars').innerHTML = segs.map((g) => `<div class="seg"><div class="name">${esc(g)}</div><div class="pair">
    <div class="bar" title="${esc(LA)}: ${pct(S.share_a[g])}"><span style="width:${(100 * (S.share_a[g] || 0) / max) * 0.85}%;background:var(--a)"></span><em>${pct(S.share_a[g])}</em></div>
    <div class="bar" title="${esc(LB)}: ${pct(S.share_b[g])}"><span style="width:${(100 * (S.share_b[g] || 0) / max) * 0.85}%;background:var(--b)"></span><em>${pct(S.share_b[g])}</em></div>
  </div></div>`).join('');
  if (S.uniform_share) $('uni').textContent = `For scale: if routing ignored the biased set, it would get about ${pct(S.uniform_share)} of the weight.`;
}

// ---- difference map
const L = S.n_layers, E = S.n_experts, plan = D.plan;
const stages = ['all', ...S.segments];
let stage = 'all';
$('filters').innerHTML = stages.map((g) => `<button type="button" data-g="${esc(g)}" aria-pressed="${g === 'all'}">${g === 'all' ? 'All passes' : esc(g[0].toUpperCase() + g.slice(1))}</button>`).join('');
$('filters').onclick = (e) => { const b = e.target.closest('button'); if (!b) return; stage = b.dataset.g;
  for (const x of $('filters').children) x.setAttribute('aria-pressed', x === b); draw(); };
$('axr').textContent = `expert ${E - 1}`;
$('sl').textContent = `more in ${LA}`; $('sr').textContent = `more in ${LB}`;
const cv = $('map'), ctx = cv.getContext('2d');
function mix(c1, c2, t) { const p = (c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)); const a = p(c1), b = p(c2);
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(',')})`; }
let geo = null;
function draw() {
  const W = cv.clientWidth, cw = W / E, ch = Math.max(8, Math.min(18, cw * 2.2)), H = ch * L;
  const dpr = window.devicePixelRatio || 1; cv.width = W * dpr; cv.height = H * dpr; cv.style.height = H + 'px';
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H);
  const fa = D.freq_a[stage], fb = D.freq_b[stage];
  let m = 0;
  for (let l = 0; l < L; l++) for (let e = 0; e < E; e++) if (fa[l][e] != null && fb[l][e] != null) m = Math.max(m, Math.abs(fb[l][e] - fa[l][e]));
  m = m || 1;
  const neg = css('--neg'), mid = css('--mid'), pos = css('--pos');
  for (let l = 0; l < L; l++) {
    const y = H - (l + 1) * ch;
    for (let e = 0; e < E; e++) {
      const a = fa[l][e], b = fb[l][e];
      if (a == null || b == null) { ctx.fillStyle = css('--surface'); }
      else { const d = (b - a) / m; ctx.fillStyle = d >= 0 ? mix(mid, pos, Math.min(1, d)) : mix(mid, neg, Math.min(1, -d)); }
      ctx.fillRect(e * cw + 0.5, y + 0.5, Math.max(1, cw - 1), ch - 1);
    }
    for (const e of plan[l] || []) { ctx.strokeStyle = css('--outline'); ctx.lineWidth = 1.5; ctx.strokeRect(e * cw + 0.75, y + 0.75, Math.max(1, cw - 1.5), ch - 1.5); }
  }
  geo = { cw, ch, H, m };
  $('sl').textContent = `${LA} +${(100 * m).toFixed(0)} pts`; $('sr').textContent = `${LB} +${(100 * m).toFixed(0)} pts`;
}
cv.addEventListener('mousemove', (ev) => {
  if (!geo) return; const r = cv.getBoundingClientRect(), x = ev.clientX - r.left, y = ev.clientY - r.top;
  const e = Math.floor(x / geo.cw), l = Math.floor((geo.H - y) / geo.ch);
  if (e < 0 || e >= E || l < 0 || l >= L) return ($('tip').style.display = 'none');
  const a = D.freq_a[stage][l][e], b = D.freq_b[stage][l][e], t = $('tip');
  t.innerHTML = `<b>Layer ${l} · expert ${e}</b>${(plan[l] || []).includes(e) ? ' · biased' : ''}<br>${esc(LA)}: ${pct(a)} · ${esc(LB)}: ${pct(b)}`;
  t.style.display = 'block'; t.style.left = Math.min(x + 14, r.width - t.offsetWidth - 4) + 'px'; t.style.top = (y + 14) + 'px';
});
cv.addEventListener('mouseleave', () => ($('tip').style.display = 'none'));
const ro = new ResizeObserver(draw); ro.observe(cv);

// ---- table
$('top').querySelector('thead').innerHTML = `<tr><th>Layer</th><th>Expert</th><th>${esc(LA)}</th><th>${esc(LB)}</th><th>Change</th><th>Biased</th></tr>`;
$('top').querySelector('tbody').innerHTML = D.top.map((c) => `<tr><td>${c.layer}</td><td>${c.expert}</td><td>${pct(c.a)}</td><td>${pct(c.b)}</td>
  <td class="${c.d > 0 ? 'up' : 'down'}">${c.d > 0 ? '+' : ''}${(100 * c.d).toFixed(1)} pts</td><td>${c.biased ? 'yes' : ''}</td></tr>`).join('');

// ---- tokens
const tok = (arr) => arr.map((t, i) => i === S.same_prefix ? `<mark>${esc(t)}</mark>` : esc(t)).join('');
$('tokens').innerHTML = `<div><b>${esc(LA)}</b>\n${tok(D.tokens_a)}</div><div><b>${esc(LB)}</b>\n${tok(D.tokens_b)}</div>`;
$('tok-note').textContent = S.same_prefix < S.tokens ? `The texts split at token ${S.same_prefix} (underlined).` : 'Both models produced the same tokens.';
}</script></body></html>
"""

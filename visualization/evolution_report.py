"""Human-readable record of what the architect did and what came of it.

Writes, into <workdir>/report/:
  evolution_report.html   interactive page (hover tooltips, light/dark), charts + tables
  architect_actions.md    the same story as Markdown, embedding the SVG charts
  charts/*.svg            static charts (render on GitHub)

Charts follow the bundled data-viz method: one axis per chart, the first three
categorical slots only (validated all-pairs in light and dark), thin marks, direct
labels plus a table view (two light-mode slots sit below 3:1 contrast).
"""
from __future__ import annotations

import html
import json
import time
from pathlib import Path
from typing import Optional

from evolution.archive import Archive, Candidate
from evolution.mutation import describe_op
from model.architecture_spec import ArchitectureSpec

# reference palette, slots 1-3 (light, dark) - validated with scripts/validate_palette.js --pairs all
S1, S2, S3 = ("#257de0", "#338ced"), ("#f47230", "#e76624"), ("#00b894", "#00a888")
TEXT, TEXT2, GRID, SURF, BAND = ("#191919", "#efefef"), ("#666666", "#9c9c9c"), ("#e6e6e6", "#2e2e2e"), \
    ("#ffffff", "#191919"), ("#efefef", "#383838")


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def f4(x) -> str:
    return "—" if x is None else f"{x:+.4f}"


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def spec_diff(parent: ArchitectureSpec, child: ArchitectureSpec) -> list[str]:
    """Exact structural differences between a candidate and its parent."""
    out = []
    pn = {n.id: n for n in parent.nodes}
    cn = {n.id: n for n in child.nodes}
    for nid in cn:
        if nid not in pn:
            n = cn[nid]
            out.append(f"added block {nid}: {n.type}, hidden {n.hidden_dim}"
                       + (f", MLP {n.intermediate_dim}" if n.intermediate_dim else "")
                       + (f", heads {n.num_heads}/{n.num_kv_heads}" if n.num_heads else ""))
    for nid in pn:
        if nid not in cn:
            out.append(f"removed block {nid}")
    for nid in cn:
        if nid in pn:
            a, b = pn[nid].model_dump(), cn[nid].model_dump()
            ch = [f"{k} {a[k]} -> {b[k]}" for k in a if a[k] != b[k]]
            if ch:
                out.append(f"{nid}: " + ", ".join(ch))
    pc = {c.to: c for c in parent.connections}
    for c in child.connections:
        old = pc.get(c.to)
        new_txt = "+".join(c.from_) + (f" ({c.merge})" if len(c.from_) > 1 else "")
        if old is None:
            if c.to in pn:
                out.append(f"inputs of {c.to}: {new_txt}")
            continue
        if old.from_ != c.from_ or old.merge != c.merge or old.projection != c.projection:
            out.append(f"inputs of {c.to}: {'+'.join(old.from_)} -> {new_txt}"
                       + (" with projection" if c.projection and not old.projection else ""))
    pl = {tuple(r.blocks): r for r in parent.recurrence}
    for r in child.recurrence:
        o = pl.get(tuple(r.blocks))
        if o is None:
            out.append(f"new loop over {' -> '.join(r.blocks)} x{r.iterations} "
                       f"({'shared' if r.share_weights else 'separate'} weights"
                       f"{', input re-injected' if r.reinject_input else ''})")
        elif o.iterations != r.iterations:
            out.append(f"loop over {' -> '.join(r.blocks)}: {o.iterations} -> {r.iterations} iterations")
    for blocks in pl:
        if blocks not in {tuple(r.blocks) for r in child.recurrence}:
            out.append(f"loop over {' -> '.join(blocks)} removed")
    if parent.output.tie_embeddings != child.output.tie_embeddings:
        out.append("input/output embeddings untied")
    return out or ["no structural change"]


def latest_gap(c: Candidate) -> tuple[Optional[float], Optional[str]]:
    for p in ("C", "B"):
        if c.points[p].gap is not None:
            return c.points[p].gap, p
    return None, None


def load_architect_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        try:
            txt = e["response"]
            a, b = txt.find("{"), txt.rfind("}")
            e["parsed"] = json.loads(txt[a:b + 1]) if a >= 0 else {}
        except Exception:  # noqa: BLE001
            e["parsed"] = {}
        out.append(e)
    return out


def match_candidate(archive: Archive, parent: str, prop: dict) -> Optional[Candidate]:
    ops = prop.get("ops") or []
    for c in archive.all():
        if not c.parent_ids or c.parent_ids[0] != parent or not c.proposal:
            continue
        p = {k: v for k, v in c.proposal.items() if not k.startswith("_")}
        if p.get("expected_benefit") == prop.get("expected_benefit") and \
                [o.get("op") for o in (p.get("ops") or [])] == [o.get("op") for o in ops]:
            return c
    return None


# ---------------------------------------------------------------------------
# charts (inline SVG; the CSS variables switch light/dark in the HTML page,
# the static files use the light values)
# ---------------------------------------------------------------------------

def _svg_open(w, h, title, static):
    style = "" if not static else (
        f"<style>.ax{{stroke:{GRID[0]}}}.t{{fill:{TEXT[0]};font:12px system-ui,sans-serif}}"
        f".t2{{fill:{TEXT2[0]};font:11px system-ui,sans-serif}}.s1{{fill:{S1[0]};stroke:{S1[0]}}}"
        f".s2{{fill:{S2[0]};stroke:{S2[0]}}}.s3{{fill:{S3[0]};stroke:{S3[0]}}}.band{{fill:{BAND[0]}}}"
        f".surf{{fill:{SURF[0]}}}.ring{{stroke:{SURF[0]}}}.track{{fill:{GRID[0]}}}</style>"
        f"<rect class='surf' width='{w}' height='{h}'/>")
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {w} {h}' width='{w}' height='{h}' "
            f"role='img' aria-label='{esc(title)}'>{style}")


def chart_efficiency(rows: list[dict], thr: float, static=False) -> str:
    """x: FLOPs/token vs parent (%), y: gap vs token-matched control (negative = better)."""
    W, H, L, R, T, B = 680, 380, 70, 80, 40, 50
    pts = [r for r in rows if r["gap"] is not None]
    if not pts:
        return ""
    xs = [r["flops_pct"] for r in pts] + [100.0]
    ys = [r["gap"] for r in pts] + [thr, -thr, 0.0]
    x0, x1 = min(xs) - 1, max(xs) + 1
    yr = max(abs(min(ys)), abs(max(ys))) * 1.15
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - R)  # noqa: E731
    Y = lambda v: T + (yr - v) / (2 * yr) * (H - T - B)  # noqa: E731
    s = [_svg_open(W, H, "Gap to control versus compute", static)]
    s.append(f"<rect class='band' x='{L}' y='{Y(thr):.1f}' width='{W - L - R}' height='{Y(-thr) - Y(thr):.1f}'/>")
    s.append(f"<text class='t2' x='{W - R - 4}' y='{Y(thr) - 4:.1f}' text-anchor='end'>within noise (±{thr:.4f})</text>")
    for v in (-yr * 0.8, -yr * 0.4, 0, yr * 0.4, yr * 0.8):
        s.append(f"<line class='ax' x1='{L}' x2='{W - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke-width='1'/>")
        s.append(f"<text class='t2' x='{L - 6}' y='{Y(v) + 4:.1f}' text-anchor='end'>{v:+.3f}</text>")
    s.append(f"<line class='ax' x1='{X(100):.1f}' x2='{X(100):.1f}' y1='{T}' y2='{H - B}' stroke-width='1' stroke-dasharray='3 3'/>")
    for k in range(5):
        v = x0 + k * (x1 - x0) / 4
        s.append(f"<text class='t2' x='{X(v):.1f}' y='{H - B + 16}' text-anchor='middle'>{v:.0f}%</text>")
    s.append(f"<text class='t' x='{(L + W - R) / 2}' y='{H - 8}' text-anchor='middle'>inference FLOPs per token, relative to the parent</text>")
    s.append(f"<text class='t' transform='translate(14 {(T + H - B) / 2}) rotate(-90)' text-anchor='middle'>gap to control (lower is better)</text>")
    s.append(f"<text class='t2' x='{L + 6}' y='{H - B - 6}'>cheaper and better ↙</text>")
    for r in pts:
        cls = "s1" if r["status"] in ("promoted", "selected") else "s2"
        filled = r["status"] in ("promoted", "selected")
        tip = (f"{r['id']}: {r['changes']} | FLOPs {r['flops_pct']:.1f}% of parent | gap {r['gap']:+.4f} "
               f"({r['point']}) | {r['status']}")
        # filled marks get a 2px surface ring; hollow (rejected) marks keep their colored outline
        look = "class='{} ring' stroke-width='2'".format(cls) if filled else \
            "class='{}' fill-opacity='0' stroke-width='2'".format(cls)
        s.append(f"<circle {look} data-tip='{esc(tip)}' cx='{X(r['flops_pct']):.1f}' cy='{Y(r['gap']):.1f}' "
                 f"r='5'><title>{esc(tip)}</title></circle>")
    # direct labels only where they carry news (promoted, or outside the noise band, or cheaper);
    # every point is still identified in the hover tooltip and in the table below the chart
    placed: list[tuple[float, float]] = []
    for r in sorted(pts, key=lambda r: r["gap"]):
        notable = r["status"] in ("promoted", "selected") or abs(r["gap"]) > thr or r["flops_pct"] < 99.5
        x, y = X(r["flops_pct"]), Y(r["gap"])
        if not notable or any(abs(x - px) < 60 and abs(y - py) < 13 for px, py in placed):
            continue
        placed.append((x, y))
        s.append(f"<text class='t2' x='{x + 8:.1f}' y='{y - 6:.1f}'>{esc(r['id'])}</text>")
    s.append(f"<circle class='s1' cx='{L + 8}' cy='{T - 22}' r='5'/><text class='t2' x='{L + 18}' y='{T - 18}'>promoted</text>")
    s.append(f"<circle class='s2' cx='{L + 98}' cy='{T - 22}' r='5' fill-opacity='0' stroke-width='2'/>"
             f"<text class='t2' x='{L + 108}' y='{T - 18}'>rejected</text>")
    s.append("</svg>")
    return "".join(s)


def chart_gaps(rows: list[dict], thr: float, static=False) -> str:
    """Gap to the token-matched control after healing (B) and extended training (C)."""
    pts = [r for r in rows if r["gap_B"] is not None]
    if not pts:
        return ""
    W, L, R, T, B = 640, 70, 20, 30, 70
    H = 320
    vals = [r["gap_B"] for r in pts] + [r["gap_C"] for r in pts if r["gap_C"] is not None] + [thr, -thr]
    yr = max(abs(v) for v in vals) * 1.15
    Y = lambda v: T + (yr - v) / (2 * yr) * (H - T - B)  # noqa: E731
    slot = (W - L - R) / len(pts)
    bw = min(16, slot / 3)
    s = [_svg_open(W, H, "Gap to control per candidate", static)]
    for v in (-yr * 0.8, -yr * 0.4, 0, yr * 0.4, yr * 0.8):
        s.append(f"<line class='ax' x1='{L}' x2='{W - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke-width='1'/>")
        s.append(f"<text class='t2' x='{L - 6}' y='{Y(v) + 4:.1f}' text-anchor='end'>{v:+.3f}</text>")
    for v in (thr, -thr):
        s.append(f"<line class='ax' x1='{L}' x2='{W - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke-width='1.5' stroke-dasharray='5 4'/>")
    s.append(f"<text class='t2' x='{W - R - 4}' y='{Y(-thr) + 14:.1f}' text-anchor='end'>threshold −{thr:.4f}: better than control</text>")
    for i, r in enumerate(pts):
        cx = L + slot * (i + 0.5)
        for j, (key, cls, lab) in enumerate((("gap_B", "s1", "B"), ("gap_C", "s2", "C"))):
            v = r[key]
            if v is None:
                continue
            x = cx + (j - 1) * (bw + 2) + 1
            y0, y1 = sorted((Y(0), Y(v)))
            tip = f"{r['id']} gap at {lab}: {v:+.4f}"
            s.append(f"<rect class='{cls}' data-tip='{esc(tip)}' x='{x:.1f}' y='{y0:.1f}' width='{bw:.1f}' "
                     f"height='{max(y1 - y0, 1):.1f}' rx='2'><title>{esc(tip)}</title></rect>")
        s.append(f"<text class='t2' x='{cx:.1f}' y='{H - B + 16}' text-anchor='middle'>{esc(r['id'])}</text>")
    s.append(f"<text class='t' transform='translate(14 {(T + H - B) / 2}) rotate(-90)' text-anchor='middle'>gap to control</text>")
    s.append(f"<rect class='s1' x='{L}' y='{H - 30}' width='10' height='10' rx='2'/><text class='t2' x='{L + 14}' y='{H - 21}'>B: after short healing</text>")
    s.append(f"<rect class='s2' x='{L + 170}' y='{H - 30}' width='10' height='10' rx='2'/><text class='t2' x='{L + 184}' y='{H - 21}'>C: after extended training</text>")
    s.append("</svg>")
    return "".join(s)


def chart_budget(pots: dict, static=False) -> str:
    names = [k for k in pots if pots[k]["allocated"] > 0]
    W, L, R, T = 680, 120, 170, 10
    rowh = 26
    H = T + rowh * len(names) + 10
    mx = max(pots[k]["allocated"] for k in names)
    Xw = lambda v: v / mx * (W - L - R)  # noqa: E731
    s = [_svg_open(W, H, "Budget by pot", static)]
    for i, k in enumerate(names):
        p = pots[k]
        y = T + i * rowh
        tip = f"{k}: ${p['spent']:.2f} spent of ${p['allocated']:.2f}"
        s.append(f"<text class='t2' x='{L - 8}' y='{y + 15}' text-anchor='end'>{esc(k)}</text>")
        s.append(f"<rect class='track' x='{L}' y='{y + 4}' width='{Xw(p['allocated']):.1f}' height='14' rx='2'/>")
        s.append(f"<rect class='s1' data-tip='{esc(tip)}' x='{L}' y='{y + 4}' width='{max(Xw(p['spent']), 1):.1f}' "
                 f"height='14' rx='2'><title>{esc(tip)}</title></rect>")
        s.append(f"<text class='t2' x='{L + Xw(p['allocated']) + 6:.1f}' y='{y + 15}'>${p['spent']:.2f} / ${p['allocated']:.0f}"
                 f"{' (protected)' if p.get('protected') else ''}</text>")
    s.append("</svg>")
    return "".join(s)


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

def collect(archive: Archive) -> list[dict]:
    rows = []
    for c in archive.all():
        if not c.parent_ids or c.status == "control":
            continue
        parent = archive.get(c.parent_ids[0])
        eff = c.evaluations.get("efficiency") or {}
        fv = eff.get("flops_vs_parent")
        if fv is None and c.inference_flops_per_token and parent.inference_flops_per_token:
            fv = c.inference_flops_per_token / parent.inference_flops_per_token
        gap, point = latest_gap(c)
        rows.append({"id": c.id, "status": c.status, "gap": gap, "point": point,
                     "gap_B": c.points["B"].gap, "gap_C": c.points["C"].gap,
                     "flops_pct": 100 * fv if fv else 100.0,
                     "changes": "; ".join(describe_op(m) for m in c.modifications)})
    return rows


def candidate_card(archive: Archive, c: Candidate, md: bool = False) -> str:
    parent = archive.get(c.parent_ids[0])
    diff = spec_diff(ArchitectureSpec.from_dict(parent.spec), ArchitectureSpec.from_dict(c.spec))
    ev = c.evaluations
    cm = ev.get("compute_matched") or {}
    vr = ev.get("vs_root") or {}
    eff = ev.get("efficiency") or {}

    def pt(p, side):
        m = getattr(c.points[p], side)
        return None if m is None else m.val_loss

    rows = [("Parent", parent.id), ("Status", f"{c.status} — {c.status_reason or ''}"),
            ("Weight migration", c.migration_label),
            ("Parameters", f"{c.params:,}" + (f" ({100 * (eff.get('params_vs_root', 1) - 1):+.1f}% vs original)" if eff else "")),
            ("Inference FLOPs/token", f"{(c.inference_flops_per_token or 0) / 1e9:.3f} G"
             + (f" ({100 * (eff['flops_vs_parent'] - 1):+.1f}% vs parent)" if eff.get("flops_vs_parent") else "")),
            ("Training tokens", f"{c.tokens_trained:,}"),
            ("Throughput", f"{ev.get('throughput_tokens_per_s') or 0:,.0f} tokens/s"),
            ("Cost", f"${c.cost:.3f}")]
    loss_rows = []
    for p, name in (("A", "A: right after the change"), ("B", "B: after short healing"),
                    ("C", "C: after extended training")):
        cand, ctl = pt(p, "candidate"), pt(p, "control")
        cmg = (cm.get(p) or {}).get("gap_val_loss")
        vro = (vr.get(p) or {}).get("val_loss")
        loss_rows.append((name, cand, ctl, c.points[p].gap, cmg, vro, c.points[p].status))
    if md:
        out = [f"#### {c.id}", "", "**Changes the architect made:**", ""]
        out += [f"- {describe_op(m)}" for m in c.modifications]
        out += ["", "**Exact structural difference from the parent:**", ""] + [f"- {d}" for d in diff]
        out += ["", "| | |", "|---|---|"] + [f"| {a} | {esc(b)} |" for a, b in rows]
        out += ["", "| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |",
                "|---|---|---|---|---|---|"]
        for name, cand, ctl, g, cmg, vro, st in loss_rows:
            if st != "measured":
                out.append(f"| {name} | not reached | | | | |")
            else:
                out.append(f"| {name} | {cand:.4f} | {ctl:.4f} | {f4(g)} | {f4(cmg)} | {f4(vro)} |")
        if ev.get("seed_gaps_C"):
            out.append(f"\nSeed gaps at C: {', '.join(f4(g) for g in ev['seed_gaps_C'])} — "
                       f"{'validated' if ev.get('validated') else 'not validated'}")
        return "\n".join(out) + "\n"
    h = [f"<div class='card' id='{esc(c.id)}'><h3>{esc(c.id)} <span class='muted'>{esc(c.status)}</span></h3>",
         "<p><b>Changes the architect made</b></p><ul>"]
    h += [f"<li>{esc(describe_op(m))}</li>" for m in c.modifications]
    h += ["</ul><p><b>Exact structural difference from the parent</b></p><ul>"]
    h += [f"<li><code>{esc(d)}</code></li>" for d in diff]
    h += ["</ul><table class='kv'>"] + [f"<tr><th>{esc(a)}</th><td>{esc(b)}</td></tr>" for a, b in rows]
    h += ["</table><table><tr><th>Point</th><th>Candidate</th><th>Control</th><th>Gap (tokens)</th>"
          "<th>Gap (compute)</th><th>vs original</th></tr>"]
    for name, cand, ctl, g, cmg, vro, st in loss_rows:
        if st != "measured":
            h.append(f"<tr><td>{esc(name)}</td><td colspan='5' class='muted'>not reached</td></tr>")
        else:
            h.append(f"<tr><td>{esc(name)}</td><td>{cand:.4f}</td><td>{ctl:.4f}</td><td>{f4(g)}</td>"
                     f"<td>{f4(cmg)}</td><td>{f4(vro)}</td></tr>")
    h.append("</table></div>")
    return "".join(h)


def actions(archive: Archive, log: list[dict]) -> list[dict]:
    """One entry per architect call: what it saw, what it proposed, what happened."""
    out = []
    for i, e in enumerate(log, 1):
        parsed = e.get("parsed") or {}
        props = []
        for p in parsed.get("proposals", []):
            c = match_candidate(archive, e["parent"], p)
            props.append({"proposal": p, "candidate": c})
        out.append({"n": i, "time": e.get("time"), "parent": e["parent"], "cost": e.get("cost", 0.0),
                    "seconds": e.get("seconds"), "observations": parsed.get("observations"), "proposals": props})
    return out


def outcome_text(c: Optional[Candidate]) -> str:
    if c is None:
        return "not recorded (no matching candidate)"
    if c.status == "rejected_t0":
        return f"{c.id}: rejected by the free pre-check — {c.status_reason}"
    g, p = latest_gap(c)
    tail = f"; latest gap {g:+.4f} at {p}" if g is not None else ""
    return f"{c.id}: {c.status}{tail} — {c.status_reason or ''}"


def render_report(workdir: str | Path, archive: Archive, state: dict, budget: dict) -> dict:
    wd = Path(workdir)
    out = wd / "report"
    (out / "charts").mkdir(parents=True, exist_ok=True)
    thr = state.get("threshold") or 0.0
    rows = collect(archive)
    log = load_architect_log(wd / "architect_log.jsonl")
    acts = actions(archive, log)
    charts = {"efficiency": chart_efficiency(rows, thr, True), "gaps": chart_gaps(rows, thr, True),
              "budget": chart_budget(budget["pots"], True)}
    for k, v in charts.items():
        if v:
            (out / "charts" / f"{k}.svg").write_text(v)
    trained = [c for c in archive.all() if c.parent_ids and c.status not in ("control", "rejected_t0", "proposed")]

    # ---------------- markdown
    md = [f"# What the architect did", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} from the experiment archive. "
          f"Screening threshold {thr:.4f}; gap = candidate loss − control loss (negative is better).", "",
          f"Spent ${budget['spent']:.2f} of ${budget['total_budget']:.0f}.", ""]
    for k, title in (("efficiency", "Quality versus compute"), ("gaps", "Gap to the control, per candidate"),
                     ("budget", "Budget by pot")):
        if charts[k]:
            md += [f"## {title}", "", f"![{title}](charts/{k}.svg)", ""]
    md += ["## Candidates", "", "| Candidate | Changes | FLOPs vs parent | Gap B | Gap C | Status |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['id']} | {esc(r['changes'])} | {r['flops_pct']:.1f}% | {f4(r['gap_B'])} | "
                  f"{f4(r['gap_C'])} | {r['status']} |")
    md += ["", "## Architect calls", ""]
    if not acts:
        md.append("No architect calls yet.")
    for a in acts:
        md += [f"### Call {a['n']} — parent {a['parent']} (${a['cost']:.3f}, {a['seconds'] or 0:.0f} s)", ""]
        if a["observations"]:
            md += [f"**Observations:** {esc(a['observations'])}", ""]
        for j, pr in enumerate(a["proposals"], 1):
            p = pr["proposal"]
            md.append(f"**Proposal {j}** ({p.get('kind')})")
            md += [f"- {describe_op(o)}" for o in (p.get("ops") or [])]
            for key, label in (("reasoning", "Reasoning"), ("expected_benefit", "Expected benefit"),
                               ("risks", "Risks"), ("estimated_compute", "Estimated compute")):
                if p.get(key):
                    md.append(f"- *{label}:* {esc(p[key])}")
            if p.get("predicted_val_loss_delta") is not None:
                md.append(f"- *Predicted gap at B:* {p['predicted_val_loss_delta']:+.4f}")
            md += [f"- **Outcome:** {esc(outcome_text(pr['candidate']))}", ""]
    md += ["## Candidate details", ""] + [candidate_card(archive, c, md=True) for c in trained]
    (out / "architect_actions.md").write_text("\n".join(md))

    # ---------------- html
    css_vars = lambda i: (f"--s1:{S1[i]};--s2:{S2[i]};--s3:{S3[i]};--text:{TEXT[i]};--text2:{TEXT2[i]};"  # noqa: E731
                          f"--grid:{GRID[i]};--surf:{SURF[i]};--band:{BAND[i]};")
    live = {"efficiency": chart_efficiency(rows, thr), "gaps": chart_gaps(rows, thr),
            "budget": chart_budget(budget["pots"])}
    cards = "".join(candidate_card(archive, c) for c in trained)
    act_html = []
    for a in acts:
        ps = []
        for j, pr in enumerate(a["proposals"], 1):
            p = pr["proposal"]
            ops = "".join(f"<li>{esc(describe_op(o))}</li>" for o in (p.get("ops") or []))
            meta = "".join(f"<p><i>{lab}:</i> {esc(p[k])}</p>" for k, lab in
                           (("reasoning", "Reasoning"), ("expected_benefit", "Expected benefit"), ("risks", "Risks"),
                            ("estimated_compute", "Estimated compute")) if p.get(k))
            ps.append(f"<div class='prop'><b>Proposal {j}</b> ({esc(p.get('kind'))})<ul>{ops}</ul>{meta}"
                      f"<p><b>Outcome:</b> {esc(outcome_text(pr['candidate']))}</p></div>")
        obs = f"<p><b>Observations:</b> {esc(a['observations'])}</p>" if a["observations"] else ""
        act_html.append(f"<div class='card'><h3>Call {a['n']} — parent {esc(a['parent'])} "
                        f"<span class='muted'>${a['cost']:.3f}, {a['seconds'] or 0:.0f} s</span></h3>{obs}{''.join(ps)}</div>")
    table = "".join(f"<tr><td><a href='#{esc(r['id'])}'>{esc(r['id'])}</a></td><td>{esc(r['changes'])}</td>"
                    f"<td>{r['flops_pct']:.1f}%</td><td>{f4(r['gap_B'])}</td><td>{f4(r['gap_C'])}</td>"
                    f"<td>{esc(r['status'])}</td></tr>" for r in rows)
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>What the architect did</title><style>
.viz-root{{color-scheme:light;{css_vars(0)}}}
@media (prefers-color-scheme: dark){{:root:where(:not([data-theme="light"])) .viz-root{{color-scheme:dark;{css_vars(1)}}}}}
:root[data-theme="dark"] .viz-root{{color-scheme:dark;{css_vars(1)}}}
body{{margin:0}} .viz-root{{background:var(--surf);color:var(--text);font:14px/1.45 system-ui,sans-serif;padding:24px;min-height:100vh}}
h1{{font-size:22px}} h2{{font-size:17px;margin-top:28px}} h3{{font-size:15px;margin:0 0 6px}}
.muted{{color:var(--text2);font-weight:400}} code{{font-size:12.5px}}
.ax{{stroke:var(--grid)}} .t{{fill:var(--text);font:12px system-ui,sans-serif}} .t2{{fill:var(--text2);font:11px system-ui,sans-serif}}
.s1{{fill:var(--s1);stroke:var(--s1)}} .s2{{fill:var(--s2);stroke:var(--s2)}} .s3{{fill:var(--s3);stroke:var(--s3)}}
.band{{fill:var(--band)}} .ring{{stroke:var(--surf)}} .track{{fill:var(--grid)}}
circle.s2[fill-opacity='0'],circle.s1[fill-opacity='0']{{stroke-width:2}}
table{{border-collapse:collapse;margin:8px 0;font-size:13px}} td,th{{border-bottom:1px solid var(--grid);padding:4px 8px;text-align:left;vertical-align:top}}
.kv th{{color:var(--text2);font-weight:500}} a{{color:var(--s1)}} .card{{border:1px solid var(--grid);border-radius:8px;padding:12px 14px;margin:10px 0}}
.prop{{border-left:3px solid var(--grid);padding-left:10px;margin:8px 0}}
#tip{{position:fixed;pointer-events:none;background:var(--surf);color:var(--text);border:1px solid var(--grid);
border-radius:6px;padding:6px 8px;font-size:12px;max-width:360px;display:none;box-shadow:0 2px 8px rgba(0,0,0,.15)}}
svg [data-tip]{{cursor:default}} svg{{max-width:100%;height:auto}}
</style></head><body><div class='viz-root'>
<h1>What the architect did</h1>
<p class='muted'>Generated {time.strftime('%Y-%m-%d %H:%M')}. Screening threshold {thr:.4f}; gap = candidate loss − control loss
(negative is better). Spent ${budget['spent']:.2f} of ${budget['total_budget']:.0f}.</p>
<h2>Quality versus compute</h2>{live['efficiency'] or '<p class=muted>No trained candidates yet.</p>'}
<h2>Gap to the control, per candidate</h2>{live['gaps'] or ''}
<h2>Candidates</h2><table><tr><th>Candidate</th><th>Changes</th><th>FLOPs vs parent</th><th>Gap B</th><th>Gap C</th><th>Status</th></tr>{table}</table>
<h2>Budget by pot</h2>{live['budget']}
<h2>Architect calls</h2>{''.join(act_html) or '<p class=muted>No architect calls yet.</p>'}
<h2>Candidate details</h2>{cards}
</div><div id='tip'></div><script>
const tip=document.getElementById('tip');
document.querySelectorAll('[data-tip]').forEach(el=>{{
 el.addEventListener('mousemove',e=>{{tip.textContent=el.dataset.tip;tip.style.display='block';
  tip.style.left=Math.min(e.clientX+14,innerWidth-380)+'px';tip.style.top=(e.clientY+14)+'px';}});
 el.addEventListener('mouseleave',()=>tip.style.display='none');}});
</script></body></html>"""
    (out / "evolution_report.html").write_text(page)
    return {"html": str(out / "evolution_report.html"), "markdown": str(out / "architect_actions.md"),
            "charts": sorted(str(p) for p in (out / "charts").glob("*.svg")), "architect_calls": len(acts),
            "candidates": len(rows)}

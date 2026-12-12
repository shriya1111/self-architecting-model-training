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


def mdc(x) -> str:
    """Markdown table cell: plain text, pipes escaped (GitHub renders Markdown, not HTML entities)."""
    return ("" if x is None else str(x)).replace("|", "\\|").replace("\n", " ")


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
    pf = {f.node: f for f in parent.feedback}
    for f in child.feedback:
        o = pf.get(f.node)
        if o is None:
            out.append(f"self-feedback on {f.node} via {f.via}, {f.iterations} passes")
        elif o.iterations != f.iterations:
            out.append(f"self-feedback on {f.node}: {o.iterations} -> {f.iterations} passes")
    for nid in pf:
        if child.feedback_of(nid) is None:
            out.append(f"self-feedback on {nid} removed")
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


def chart_novelty(archive: Archive, pareto: list[str], thr: float, static=False) -> str:
    """x: novelty vs the original (higher = more unconventional), y: gap to control (lower = better)."""
    pts = []
    for c in archive.all():
        if not c.parent_ids or c.status in ("control", "rejected_t0", "proposed", "training"):
            continue
        g, _ = latest_gap(c)
        nov = (c.evaluations.get("novelty") or {}).get("novelty_vs_root")
        if g is None or nov is None:
            continue
        pts.append((c, nov, g))
    if not pts:
        return ""
    W, H, L, R, T, B = 680, 380, 70, 80, 40, 50
    x1 = max(max(n for _, n, _ in pts) * 1.15, 0.2)
    yr = max(max(abs(g) for _, _, g in pts), thr) * 1.2
    X = lambda v: L + v / x1 * (W - L - R)  # noqa: E731
    Y = lambda v: T + (yr - v) / (2 * yr) * (H - T - B)  # noqa: E731
    s = [_svg_open(W, H, "Novelty versus performance", static)]
    s.append(f"<rect class='band' x='{L}' y='{Y(thr):.1f}' width='{W - L - R}' height='{Y(-thr) - Y(thr):.1f}'/>")
    s.append(f"<text class='t2' x='{W - R - 4}' y='{Y(thr) - 4:.1f}' text-anchor='end'>within noise</text>")
    for v in (-yr * 0.8, -yr * 0.4, 0, yr * 0.4, yr * 0.8):
        s.append(f"<line class='ax' x1='{L}' x2='{W - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke-width='1'/>")
        s.append(f"<text class='t2' x='{L - 6}' y='{Y(v) + 4:.1f}' text-anchor='end'>{v:+.3f}</text>")
    for k in range(5):
        v = k * x1 / 4
        s.append(f"<text class='t2' x='{X(v):.1f}' y='{H - B + 16}' text-anchor='middle'>{v:.2f}</text>")
    s.append(f"<text class='t' x='{(L + W - R) / 2}' y='{H - 8}' text-anchor='middle'>structural novelty vs the original (0 = same graph)</text>")
    s.append(f"<text class='t' transform='translate(14 {(T + H - B) / 2}) rotate(-90)' text-anchor='middle'>gap to control (lower is better)</text>")
    s.append(f"<text class='t2' x='{W - R - 4}' y='{H - B - 6}' text-anchor='end'>novel and better ↘</text>")
    role_cls = {"validated_winner": "s1", "winner_candidate": "s1", "exploratory_parent": "s3"}
    for c, nov, g in pts:
        role = c.evaluations.get("role", "rejected")
        cls = role_cls.get(role, "s2")
        filled = role in role_cls
        look = f"class='{cls} ring' stroke-width='2'" if filled else f"class='{cls}' fill-opacity='0' stroke-width='2'"
        r = 7 if c.id in pareto else 5
        tip = (f"{c.id}: novelty {nov:.2f}, gap {g:+.4f}, {role}"
               + (" (Pareto frontier)" if c.id in pareto else "")
               + f" | {', '.join((c.evaluations.get('novelty') or {}).get('mechanisms', [])) or 'no new mechanisms'}")
        s.append(f"<circle {look} data-tip='{esc(tip)}' cx='{X(nov):.1f}' cy='{Y(g):.1f}' r='{r}'><title>{esc(tip)}</title></circle>")
        if c.id in pareto:
            s.append(f"<text class='t2' x='{X(nov) + 9:.1f}' y='{Y(g) - 7:.1f}'>{esc(c.id)}</text>")
    lx = L + 8
    for cls, lab, filled in (("s1", "winner", True), ("s3", "exploratory parent", True), ("s2", "rejected", False)):
        look = f"class='{cls}'" if filled else f"class='{cls}' fill-opacity='0' stroke-width='2'"
        s.append(f"<circle {look} cx='{lx}' cy='{T - 22}' r='5'/><text class='t2' x='{lx + 10}' y='{T - 18}'>{lab}</text>")
        lx += 30 + 7 * len(lab)
    s.append(f"<text class='t2' x='{lx + 10}' y='{T - 18}'>larger dot = Pareto frontier</text>")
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


def arch_diagram(spec: ArchitectureSpec, parent: Optional[ArchitectureSpec], title: str, static=False) -> str:
    """Every block in execution order; bar height = MLP neurons (one axis).

    gray = unchanged, blue = changed, orange = new; aqua arcs above = loops (xN), aqua arcs
    below = extra inputs (skips / branches), dotted line = shared weights. Attention-only blocks
    are short hatched stubs (no MLP); a small dot on top marks blocks that have attention.
    """
    from model.graph_validator import topo_order
    order = topo_order(spec)
    pn = {n.id: n for n in parent.nodes} if parent else {}
    n = len(order)
    W = max(680, 60 + n * 22)
    L, R, T, B = 60, 20, 60, 70
    H = 330
    pos = {nid: L + (i + 0.5) * (W - L - R) / n for i, nid in enumerate(order)}
    colw = min(16, (W - L - R) / n - 4)
    mlps = [spec.node(x).intermediate_dim or 0 for x in order] + \
        [m.intermediate_dim or 0 for m in pn.values()]
    mx = max(mlps + [1]) * 1.1
    base = H - B
    Y = lambda v: base - v / mx * (base - T)  # noqa: E731
    s = [_svg_open(W, H, title, static)]
    for frac in (0.25, 0.5, 0.75, 1.0):
        v = mx / 1.1 * frac
        s.append(f"<line class='ax' x1='{L}' x2='{W - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke-width='1'/>")
        s.append(f"<text class='t2' x='{L - 6}' y='{Y(v) + 4:.1f}' text-anchor='end'>{v:,.0f}</text>")
    s.append(f"<text class='t' transform='translate(14 {(T + base) / 2}) rotate(-90)' text-anchor='middle'>MLP neurons</text>")
    for nid in order:
        node = spec.node(nid)
        x = pos[nid] - colw / 2
        new = parent is not None and nid not in pn
        changed = (not new and parent is not None and
                   node.model_dump(exclude={"id"}) != pn[nid].model_dump(exclude={"id"}))
        cls = "s2" if new else ("s1" if changed else "track")
        m = node.intermediate_dim or 0
        tip = (f"{nid}: {node.type}, hidden {node.hidden_dim}" + (f", MLP {m}" if m else ", no MLP")
               + (f", heads {node.num_heads}/{node.num_kv_heads}" if node.num_heads else "")
               + (" (new)" if new else "") + (f" (changed: was MLP {pn[nid].intermediate_dim}, hidden "
                                               f"{pn[nid].hidden_dim})" if changed else ""))
        hgt = max(base - Y(m), 3) if m else 6
        s.append(f"<rect class='{cls}' data-tip='{esc(tip)}' x='{x:.1f}' y='{base - hgt:.1f}' width='{colw:.1f}' "
                 f"height='{hgt:.1f}' rx='2'><title>{esc(tip)}</title></rect>")
        if node.has_attention:
            s.append(f"<circle class='{cls if cls != 'track' else 's1'}' cx='{pos[nid]:.1f}' cy='{base - hgt - 6:.1f}' "
                     f"r='2.5' fill-opacity='{1 if cls != 'track' else 0.35}'/>")
        if new or changed:
            lab = nid.replace("block_", "b") + (f" h{node.hidden_dim}" if node.hidden_dim != spec.embedding.dim else "")
            s.append(f"<text class='t2' x='{pos[nid]:.1f}' y='{base - hgt - 12:.1f}' text-anchor='middle'>{esc(lab)}</text>")
    for k, nid in enumerate(order):
        if k % max(1, n // 10) == 0 or k == n - 1:
            s.append(f"<text class='t2' x='{pos[nid]:.1f}' y='{base + 14}' text-anchor='middle'>{k}</text>")
    s.append(f"<text class='t2' x='{(L + W - R) / 2}' y='{base + 28}' text-anchor='middle'>block position (execution order)</text>")
    for r in spec.recurrence:
        x0, x1 = pos[r.blocks[0]] - colw / 2, pos[r.blocks[-1]] + colw / 2
        s.append(f"<path class='s3' style='fill:none' stroke-width='2' d='M{x0:.1f},{T - 6} Q{(x0 + x1) / 2:.1f},{T - 34} {x1:.1f},{T - 6}'/>")
        s.append(f"<text class='t2' x='{(x0 + x1) / 2:.1f}' y='{T - 24}' text-anchor='middle'>loop x{r.iterations}"
                 f"{'' if r.share_weights else ' (separate weights)'}</text>")
    for f in spec.feedback:   # self-feedback: a small arc from g back into its block
        if f.node in pos and f.via in pos:
            x0, x1 = pos[f.via], pos[f.node]
            s.append(f"<path class='s1' style='fill:none' stroke-width='2' "
                     f"d='M{x0:.1f},{T - 6} Q{(x0 + x1) / 2:.1f},{T - 26} {x1:.1f},{T - 6}'>"
                     f"<title>self-feedback: {esc(f.via)} feeds {esc(f.node)}'s input, {f.iterations} passes</title></path>")
            s.append(f"<text class='t2' x='{(x0 + x1) / 2:.1f}' y='{T - 28}' text-anchor='middle'>feedback x{f.iterations}</text>")
    for c in spec.connections:
        for src in c.from_[1:]:
            if src == "embedding" or src not in pos:
                continue
            x0, x1 = pos[src], pos[c.to]
            s.append(f"<path class='s3' style='fill:none' stroke-width='1.5' stroke-dasharray='4 3' "
                     f"d='M{x0:.1f},{base + 34} Q{(x0 + x1) / 2:.1f},{base + 58} {x1:.1f},{base + 34}'>"
                     f"<title>{esc(src)} also feeds {esc(c.to)} ({c.merge} merge)</title></path>")
    for node in spec.nodes:
        if node.share_with and node.share_with in pos:
            s.append(f"<line class='s3' x1='{pos[node.id]:.1f}' x2='{pos[node.share_with]:.1f}' y1='{base + 40}' "
                     f"y2='{base + 40}' stroke-width='1.5' stroke-dasharray='1 3'><title>{esc(node.id)} shares weights "
                     f"with {esc(node.share_with)}</title></line>")
    lx = L
    for cls, lab in (("track", "unchanged"), ("s1", "changed"), ("s2", "new")):
        s.append(f"<rect class='{cls}' x='{lx}' y='{H - 16}' width='10' height='10' rx='2'/>"
                 f"<text class='t2' x='{lx + 14}' y='{H - 7}'>{lab}</text>")
        lx += 90
    s.append(f"<path class='s3' style='fill:none' stroke-width='2' d='M{lx},{H - 8} q8,-8 16,0'/>"
             f"<text class='t2' x='{lx + 20}' y='{H - 7}'>loop / extra input</text>")
    s.append("</svg>")
    return "".join(s)


def chart_structure_timeline(archive: Archive, metric: str, label: str, static=False) -> str:
    """One dot per candidate (creation order): blocks, MLP neurons or parameters vs the original."""
    root = archive.get("root")
    rs = ArchitectureSpec.from_dict(root.spec)
    pts = []
    for c in archive.all():
        if not c.parent_ids or c.status == "control":
            continue
        sp = ArchitectureSpec.from_dict(c.spec)
        if metric == "blocks":
            v, base_v = len(sp.nodes), len(rs.nodes)
        elif metric == "neurons":
            v, base_v = sum(n.intermediate_dim or 0 for n in sp.nodes), sum(n.intermediate_dim or 0 for n in rs.nodes)
        else:
            v, base_v = (c.params or 0) / 1e6, (root.params or 0) / 1e6
        pts.append((c, v, base_v))
    if not pts:
        return ""
    W, H, L, R, T, B = 680, 220, 80, 20, 20, 46
    vals = [v for _, v, _ in pts] + [pts[0][2]]
    lo, hi = min(vals), max(vals)
    pad = (hi - lo) * 0.2 or max(abs(hi) * 0.02, 1)
    lo, hi = lo - pad, hi + pad
    X = lambda i: L + (i + 0.5) * (W - L - R) / len(pts)  # noqa: E731
    Y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)  # noqa: E731
    base_v = pts[0][2]
    s = [_svg_open(W, H, label, static)]
    for k in range(4):
        v = lo + (k + 0.5) * (hi - lo) / 4
        s.append(f"<line class='ax' x1='{L}' x2='{W - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke-width='1'/>")
        s.append(f"<text class='t2' x='{L - 6}' y='{Y(v) + 4:.1f}' text-anchor='end'>{v:,.1f}</text>")
    s.append(f"<line class='ax' x1='{L}' x2='{W - R}' y1='{Y(base_v):.1f}' y2='{Y(base_v):.1f}' stroke-width='1.5' stroke-dasharray='5 4'/>")
    s.append(f"<text class='t2' x='{W - R - 4}' y='{Y(base_v) - 5:.1f}' text-anchor='end'>original {base_v:,.1f}</text>")
    for i, (c, v, _) in enumerate(pts):
        trained = c.status not in ("rejected_t0", "proposed")
        look = "class='s1 ring' stroke-width='2'" if trained else "class='s2' fill-opacity='0' stroke-width='2'"
        tip = f"{c.id}: {label} {v:,.1f} ({v - base_v:+,.1f} vs original) - {c.status}"
        s.append(f"<circle {look} data-tip='{esc(tip)}' cx='{X(i):.1f}' cy='{Y(v):.1f}' r='5'><title>{esc(tip)}</title></circle>")
        if len(pts) <= 16 or i % 2 == 0:
            s.append(f"<text class='t2' x='{X(i):.1f}' y='{H - B + 16}' text-anchor='middle'>{esc(c.id.replace('cand_', ''))}</text>")
    s.append(f"<text class='t' transform='translate(14 {(T + H - B) / 2}) rotate(-90)' text-anchor='middle'>{esc(label)}</text>")
    s.append(f"<circle class='s1' cx='{L + 6}' cy='{H - 12}' r='5'/><text class='t2' x='{L + 16}' y='{H - 8}'>trained</text>")
    s.append(f"<circle class='s2' cx='{L + 86}' cy='{H - 12}' r='5' fill-opacity='0' stroke-width='2'/>"
             f"<text class='t2' x='{L + 96}' y='{H - 8}'>rejected before training</text>")
    s.append(f"<text class='t2' x='{W - R}' y='{H - 8}' text-anchor='end'>candidate number (creation order)</text>")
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
        nv = c.evaluations.get("novelty") or {}
        cu = c.evaluations.get("cumulative") or {}
        cu_last = cu.get("C") or cu.get("B") or {}
        rows.append({"id": c.id, "status": c.status, "gap": gap, "point": point,
                     "cum_vs_original": cu_last.get("vs_original"),
                     "cum_rel_compute": cu_last.get("relative_loss_change_matched_compute"),
                     "targets": ", ".join(t for t, k in (("loss -5%", "meets_loss_target"),
                                                         ("compute -20%", "meets_compute_target"))
                                          if cu_last.get(k)) or "—",
                     "role": c.evaluations.get("role", "—"), "novelty": nv.get("novelty_vs_root"),
                     "mechanisms": ", ".join(nv.get("mechanisms", [])),
                     "depth": (c.evaluations.get("depth") or {}).get("generations"),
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
    rows += hypothesis_lines(c.proposal or {}, c)
    diag = ev.get("diagnosis") or {}
    if diag:
        rows.append(("Why", f"{diag.get('category')} ({diag.get('stage')}): {diag.get('explanation')}"))
    me = ev.get("measured_efficiency")
    if me:
        rows.append(("Measured on GPU", f"inference x{me['inference_speedup']:.3f} speed, "
                                        f"x{me['peak_mem_ratio']:.3f} peak memory vs parent"))
    elif ev.get("bench"):
        b = ev["bench"]
        mem = f"{b['peak_mem_gb']:.1f} GB peak" if b.get("peak_mem_gb") else "peak memory n/a (CPU run)"
        rows.append(("Measured on GPU", f"{b['tokens_per_s']:,.0f} inference tokens/s, {mem}"))
    if ev.get("healing_check"):
        rows.append(("Healing check", ev["healing_check"]))
    nvd = ev.get("novelty") or {}
    if nvd:
        rows.append(("Novelty", f"{nvd.get('novelty_vs_root', 0):.3f} vs original (mechanisms {nvd.get('feature_distance')}, "
                                f"topology {nvd.get('topology_distance')}; "
                                f"{'active mechanisms only' if nvd.get('activity_aware') else 'structural, before training'})"))
    dep = ev.get("depth") or {}
    if dep:
        rows.append(("Lineage depth", f"{dep.get('generations')} generations, {dep.get('accumulated_changes')} accumulated changes"))
    cu = (ev.get("cumulative") or {})
    cul = cu.get("C") or cu.get("B")
    if cul:
        rows.append(("Cumulative", f"vs original {cul['vs_original']:+.4f}; vs unchanged model on the lineage's compute "
                                   f"{cul['vs_cumulative_baseline_matched_compute']:+.4f} "
                                   f"({100 * cul['relative_loss_change_matched_compute']:+.2f}%); inference FLOPs "
                                   f"{100 * (cul['inference_flops_vs_original'] - 1):+.1f}% vs original"))
    act = ev.get("activity") or {}
    if act:
        live = [f"{k}={v:.2f}" for k, v in act.items() if not k.startswith("block:")]
        if live:
            rows.append(("Mechanism activity", ", ".join(live)))
    if md:
        out = [f"#### {c.id}", "", f"![architecture of {c.id}](charts/arch_{c.id}.svg)", "",
               "**Changes the architect made:**", ""]
        out += [f"- {describe_op(m)}" for m in c.modifications]
        out += ["", "**Exact structural difference from the parent:**", ""] + [f"- {d}" for d in diff]
        out += ["", "| | |", "|---|---|"] + [f"| {a} | {mdc(b)} |" for a, b in rows]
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
    diagram = arch_diagram(ArchitectureSpec.from_dict(c.spec), ArchitectureSpec.from_dict(parent.spec),
                           f"Architecture of {c.id}")
    h = [f"<div class='card' id='{esc(c.id)}'><h3>{esc(c.id)} <span class='muted'>{esc(c.status)}</span></h3>",
         diagram, "<p><b>Changes the architect made</b></p><ul>"]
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


def hypothesis_lines(p: dict, c: Optional[Candidate]) -> list[tuple[str, str]]:
    """Observed evidence (checked), why, how, prediction and verdict, as (label, text) rows."""
    h = (c.evaluations.get("hypothesis") if c is not None else None) or {}
    rows = []
    ev = h.get("observed") or [dict(e, check="unchecked") for e in (p.get("evidence") or []) if isinstance(e, dict)]
    if ev:
        def one(e):
            act = e.get("actual")
            chk = e.get("check", "unchecked")
            extra = f" (true value {act:.4g})" if chk == "mismatch" and isinstance(act, (int, float)) else ""
            note = f" — {e['note']}" if e.get("note") else ""
            return f"{e.get('node')} {e.get('metric')} = {e.get('value')} [{chk}{extra}]{note}"
        rows.append(("Observed", "; ".join(one(e) for e in ev)))
    if p.get("hypothesis"):
        rows.append(("Why it should help", p["hypothesis"]))
    if p.get("mechanism"):
        rows.append(("How the operation implements it", p["mechanism"]))
    pr = p.get("prediction")
    if isinstance(pr, dict) and pr.get("metric"):
        rows.append(("Prediction", f"{pr['metric']} {pr.get('comparison', '<')} {pr.get('threshold')}; "
                                   f"validates if: {pr.get('validates_if', '')}; "
                                   f"invalidates if: {pr.get('invalidates_if', '')}"))
    if h:
        rows.append(("Do the results support the reasoning?", f"{h.get('reasoning_supported', 'untested')} — "
                                                              f"{h.get('summary', '')}"))
    return rows


def outcome_text(c: Optional[Candidate]) -> str:
    if c is None:
        return "not recorded (no matching candidate)"
    d = c.evaluations.get("diagnosis")
    if d and c.status not in ("training", "trained", "proposed"):
        g, p = latest_gap(c)
        tail = f"; latest gap {g:+.4f} at {p}" if g is not None else ""
        return f"{c.id}: {c.status}{tail} — {d['category']} ({d.get('stage')}): {d['explanation']}"
    if c.status == "rejected_t0":
        cls = (c.evaluations.get("t0_analysis") or {}).get("class")
        return f"{c.id}: rejected by the free pre-check{f' ({cls})' if cls else ''} — {c.status_reason}"
    g, p = latest_gap(c)
    tail = f"; latest gap {g:+.4f} at {p}" if g is not None else ""
    return f"{c.id}: {c.status}{tail} — {c.status_reason or ''}"


def t0_rows(archive: Archive) -> list[dict]:
    """Every proposal rejected before training, or repaired to pass: what kind of failure it was."""
    from evolution.t0_analysis import classify
    rows = []
    for c in archive.all():
        a = c.evaluations.get("t0_analysis")
        if c.status != "rejected_t0" and not (a and a.get("repaired")):
            continue
        a = a or {**classify(c.status_reason or ""), "engine_version": 1, "legacy": True}
        rep = a.get("repairs") or []
        rv = c.evaluations.get("revisit") or {}
        retest = [o.id for o in archive.all() if (o.proposal or {}).get("revisit_of") == c.id]
        rows.append({
            "id": c.id, "parent": c.parent_ids[0] if c.parent_ids else "",
            "changes": "; ".join(describe_op(o) for o in ((c.proposal or {}).get("original_ops")
                                                          or (c.proposal or {}).get("ops") or [])),
            "class": a.get("class"), "error": a.get("error") or c.status_reason or "",
            "explanation": a.get("explanation", ""), "extension": a.get("required_extension") or "",
            "repair": (" / ".join("; ".join(x["notes"]) + f" -> {x['result']}" for x in rep)) or "",
            "repaired": bool(a.get("repaired")),
            "formulation": (c.proposal or {}).get("formulation", ""),
            "reasoning": (c.proposal or {}).get("hypothesis") or (c.proposal or {}).get("reasoning", ""),
            "revisit": (f"re-tested as {', '.join(retest)}" if retest else
                        (f"re-checked with engine v{rv['engine_version']}: {rv['result']}" if rv else "")),
        })
    return rows


def render_report(workdir: str | Path, archive: Archive, state: dict, budget: dict) -> dict:
    wd = Path(workdir)
    out = wd / "report"
    (out / "charts").mkdir(parents=True, exist_ok=True)
    thr = state.get("threshold") or 0.0
    rows = collect(archive)
    log = load_architect_log(wd / "architect_log.jsonl")
    acts = actions(archive, log)
    charts = {"efficiency": chart_efficiency(rows, thr, True), "gaps": chart_gaps(rows, thr, True),
              "blocks": chart_structure_timeline(archive, "blocks", "number of blocks (layers)", True),
              "neurons": chart_structure_timeline(archive, "neurons", "total MLP neurons", True),
              "params": chart_structure_timeline(archive, "params", "parameters (millions)", True),
              "novelty": chart_novelty(archive, state.get("pareto", []), thr, True),
              "budget": chart_budget(budget["pots"], True)}
    root = archive.get("root")
    charts["arch_root"] = arch_diagram(ArchitectureSpec.from_dict(root.spec), None, "Original Qwen3-0.6B", True)
    for c in archive.all():
        if c.parent_ids and c.status not in ("control", "rejected_t0", "proposed"):
            charts[f"arch_{c.id}"] = arch_diagram(ArchitectureSpec.from_dict(c.spec),
                                                  ArchitectureSpec.from_dict(archive.get(c.parent_ids[0]).spec),
                                                  f"Architecture of {c.id}", True)
    for k, v in charts.items():
        if v:
            (out / "charts" / f"{k}.svg").write_text(v)
    trained = [c for c in archive.all() if c.parent_ids and c.status not in ("control", "rejected_t0", "proposed")]

    # ---------------- markdown
    md = [f"# What the architect did", "",
          f"Generated {time.strftime('%Y-%m-%d %H:%M')} from the experiment archive. "
          f"Screening threshold {thr:.4f}; gap = candidate loss − control loss (negative is better).", "",
          f"Spent ${budget['spent']:.2f} of ${budget['total_budget']:.0f}.", ""]
    for k, title in (("novelty", "Novelty versus performance (Pareto frontier marked)"),
                     ("efficiency", "Quality versus compute"), ("gaps", "Gap to the control, per candidate"),
                     ("blocks", "Number of blocks (layers) per candidate"),
                     ("neurons", "Total MLP neurons per candidate"), ("params", "Parameters per candidate"),
                     ("arch_root", "The original architecture (bar height = MLP neurons per block)"),
                     ("budget", "Budget by pot")):
        if charts[k]:
            md += [f"## {title}", "", f"![{title}](charts/{k}.svg)", ""]
    groups = {"validated_winner": "Validated winners", "winner_candidate": "Winner candidates (not yet validated)",
              "exploratory_parent": "Exploratory parents (unconventional, still viable)"}
    md += ["## Winners and exploratory parents", ""]
    for role, title in groups.items():
        ids = [r["id"] for r in rows if r["role"] == role]
        md.append(f"- **{title}:** {', '.join(ids) if ids else 'none yet'}")
    md += [f"- **Pareto frontier** (gap, FLOPs, novelty): {', '.join(state.get('pareto', [])) or 'not computed yet'}", ""]
    md += ["## Candidates", "",
           "Gap = vs its own control; *cumulative* = vs the original Qwen3 and vs the unchanged model trained on the "
           "lineage's whole compute. Targets: ≥5% lower loss at matched compute, or ≥20% less inference compute at "
           "comparable quality (research targets, not acceptance thresholds).", "",
           "| Candidate | Changes | Mechanisms (active) | Novelty | Depth | FLOPs vs parent | Gap B | Gap C | "
           "Cumulative vs original | Cumulative vs baseline (matched compute) | Targets met | Role |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        nov = "—" if r["novelty"] is None else f"{r['novelty']:.2f}"
        rel = "—" if r["cum_rel_compute"] is None else f"{100 * r['cum_rel_compute']:+.2f}%"
        md.append(f"| {r['id']} | {mdc(r['changes'])} | {mdc(r['mechanisms']) or '—'} | {nov} | "
                  f"{r['depth'] if r['depth'] is not None else '—'} | {r['flops_pct']:.1f}% | {f4(r['gap_B'])} | "
                  f"{f4(r['gap_C'])} | {f4(r['cum_vs_original'])} | {rel} | {r['targets']} | {r['role']} |")
    md += ["", "## Architect calls", ""]
    if not acts:
        md.append("No architect calls yet.")
    for a in acts:
        md += [f"### Call {a['n']} — parent {a['parent']} (${a['cost']:.3f}, {a['seconds'] or 0:.0f} s)", ""]
        if a["observations"]:
            md += [f"**Observations:** {a['observations']}", ""]
        for j, pr in enumerate(a["proposals"], 1):
            p = pr["proposal"]
            md.append(f"**Proposal {j}** ({p.get('kind')})")
            md += [f"- {describe_op(o)}" for o in (p.get("ops") or [])]
            for key, label in (("reasoning", "Reasoning"), ("expected_benefit", "Expected benefit"),
                               ("risks", "Risks"), ("estimated_compute", "Estimated compute")):
                if p.get(key):
                    md.append(f"- *{label}:* {p[key]}")
            if p.get("predicted_val_loss_delta") is not None:
                md.append(f"- *Predicted gap at B:* {p['predicted_val_loss_delta']:+.4f}")
            md += [f"- *{lab}:* {txt}" for lab, txt in hypothesis_lines(p, pr["candidate"])]
            md += [f"- **Outcome:** {outcome_text(pr['candidate'])}", ""]
    t0r = t0_rows(archive)
    md += ["## Rejected or repaired before training", "",
           "Only *mathematically invalid* counts against the architecture. Duplicates, formatting errors, "
           "misspecified operations, resource limits and engine limitations do not count toward a branch's "
           "rejection limit; misspecified proposals are repaired without changing their mechanism, the error "
           "goes back to the architect to reformulate, and they are re-tested when the engine gains the "
           "capability they need.", ""]
    if t0r:
        md += ["| Candidate | Parent | Proposed | Class | Error | Repair | Engine extension needed | Revisit |",
               "|---|---|---|---|---|---|---|---|"]
        md += [f"| {r['id']} | {r['parent']} | {mdc(r['changes'])} | {r['class']}{' (repaired)' if r['repaired'] else ''} "
               f"| {mdc(r['error'])} | {mdc(r['repair'])} | {mdc(r['extension'])} | {mdc(r['revisit'])} |" for r in t0r]
    else:
        md.append("None yet.")
    unsup = state.get("unsupported_proposals") or []
    if unsup:
        md += ["", "### Valid but not yet supported (kept for future engine work)", ""]
        for u in unsup:
            md += [f"- **from {u['parent']} (cycle {u['cycle']})** — needs: {mdc(u.get('required_extension') or '?')}",
                   f"  - formulation: {mdc(u.get('formulation') or '—')}",
                   f"  - reasoning: {mdc(u.get('hypothesis') or u.get('reasoning') or '—')}"]
    md += [""]
    md += ["## Candidate details", ""] + [candidate_card(archive, c, md=True) for c in trained]
    (out / "architect_actions.md").write_text("\n".join(md))

    # ---------------- html
    css_vars = lambda i: (f"--s1:{S1[i]};--s2:{S2[i]};--s3:{S3[i]};--text:{TEXT[i]};--text2:{TEXT2[i]};"  # noqa: E731
                          f"--grid:{GRID[i]};--surf:{SURF[i]};--band:{BAND[i]};")
    live = {"novelty": chart_novelty(archive, state.get("pareto", []), thr),
            "efficiency": chart_efficiency(rows, thr), "gaps": chart_gaps(rows, thr),
            "blocks": chart_structure_timeline(archive, "blocks", "number of blocks (layers)"),
            "neurons": chart_structure_timeline(archive, "neurons", "total MLP neurons"),
            "params": chart_structure_timeline(archive, "params", "parameters (millions)"),
            "arch_root": arch_diagram(ArchitectureSpec.from_dict(root.spec), None, "Original Qwen3-0.6B"),
            "budget": chart_budget(budget["pots"])}
    cards = "".join(candidate_card(archive, c) for c in trained)
    _t0 = t0_rows(archive)
    t0_html = ("<p class=muted>Only <i>mathematically invalid</i> counts against the architecture; the other classes "
               "are repaired, sent back to the architect, or re-tested when the engine supports them.</p>"
               "<table><tr><th>Candidate</th><th>Parent</th><th>Proposed</th><th>Class</th><th>Error</th>"
               "<th>Repair</th><th>Engine extension needed</th><th>Revisit</th></tr>" +
               "".join(f"<tr><td>{esc(r['id'])}</td><td>{esc(r['parent'])}</td><td>{esc(r['changes'])}</td>"
                       f"<td>{esc(r['class'])}{' (repaired)' if r['repaired'] else ''}</td><td>{esc(r['error'])}</td>"
                       f"<td>{esc(r['repair'])}</td><td>{esc(r['extension'])}</td><td>{esc(r['revisit'])}</td></tr>"
                       for r in _t0) + "</table>") if _t0 else "<p class=muted>None yet.</p>"
    for u in state.get("unsupported_proposals") or []:
        t0_html += (f"<div class='card'><b>Valid but not yet supported</b> (from {esc(u['parent'])}): needs "
                    f"{esc(u.get('required_extension') or '?')}<br><i>Formulation:</i> {esc(u.get('formulation') or '—')}"
                    f"<br><i>Reasoning:</i> {esc(u.get('hypothesis') or u.get('reasoning') or '—')}</div>")
    act_html = []
    for a in acts:
        ps = []
        for j, pr in enumerate(a["proposals"], 1):
            p = pr["proposal"]
            ops = "".join(f"<li>{esc(describe_op(o))}</li>" for o in (p.get("ops") or []))
            meta = "".join(f"<p><i>{lab}:</i> {esc(p[k])}</p>" for k, lab in
                           (("reasoning", "Reasoning"), ("expected_benefit", "Expected benefit"), ("risks", "Risks"),
                            ("estimated_compute", "Estimated compute")) if p.get(k))
            meta += "".join(f"<p><i>{esc(lab)}:</i> {esc(txt)}</p>" for lab, txt in hypothesis_lines(p, pr["candidate"]))
            ps.append(f"<div class='prop'><b>Proposal {j}</b> ({esc(p.get('kind'))})<ul>{ops}</ul>{meta}"
                      f"<p><b>Outcome:</b> {esc(outcome_text(pr['candidate']))}</p></div>")
        obs = f"<p><b>Observations:</b> {esc(a['observations'])}</p>" if a["observations"] else ""
        act_html.append(f"<div class='card'><h3>Call {a['n']} — parent {esc(a['parent'])} "
                        f"<span class='muted'>${a['cost']:.3f}, {a['seconds'] or 0:.0f} s</span></h3>{obs}{''.join(ps)}</div>")
    table = "".join(f"<tr><td><a href='#{esc(r['id'])}'>{esc(r['id'])}</a></td><td>{esc(r['changes'])}</td>"
                    f"<td>{esc(r['mechanisms'] or '—')}</td>"
                    f"<td>{'—' if r['novelty'] is None else format(r['novelty'], '.2f')}</td>"
                    f"<td>{'—' if r['depth'] is None else r['depth']}</td>"
                    f"<td>{r['flops_pct']:.1f}%</td><td>{f4(r['gap_B'])}</td><td>{f4(r['gap_C'])}</td>"
                    f"<td>{f4(r['cum_vs_original'])}</td>"
                    f"<td>{'—' if r['cum_rel_compute'] is None else format(100 * r['cum_rel_compute'], '+.2f') + '%'}</td>"
                    f"<td>{esc(r['targets'])}</td><td>{esc(r['role'])}</td></tr>" for r in rows)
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
<h2>Novelty versus performance</h2>
<p class='muted'>Winners: {esc(', '.join(r['id'] for r in rows if r['role'] in ('validated_winner', 'winner_candidate')) or 'none yet')}.
Exploratory parents: {esc(', '.join(r['id'] for r in rows if r['role'] == 'exploratory_parent') or 'none yet')}.
Pareto frontier: {esc(', '.join(state.get('pareto', [])) or 'not computed yet')}.</p>
{live['novelty'] or '<p class=muted>No trained candidates with novelty scores yet.</p>'}
<h2>Quality versus compute</h2>{live['efficiency'] or '<p class=muted>No trained candidates yet.</p>'}
<h2>Gap to the control, per candidate</h2>{live['gaps'] or ''}
<h2>How the structure changed</h2>
<p class='muted'>One dot per candidate, in creation order; dashed line = the original model.</p>
{live['blocks'] or ''}{live['neurons'] or ''}{live['params'] or ''}
<h2>The original architecture</h2>
<p class='muted'>Bar height = MLP neurons per block; dot = the block has attention. Each candidate card below shows
its own diagram with changed blocks in blue and new blocks in orange.</p>{live['arch_root']}
<h2>Candidates</h2><p class='muted'>Targets (research goals, not acceptance thresholds): ≥5% lower loss at matched compute, or ≥20% less inference compute at comparable quality, against the unchanged model trained on the lineage's whole compute.</p><table><tr><th>Candidate</th><th>Changes</th><th>Mechanisms (active)</th><th>Novelty</th><th>Depth</th><th>FLOPs vs parent</th><th>Gap B</th><th>Gap C</th><th>Cumulative vs original</th><th>vs baseline (compute)</th><th>Targets</th><th>Role</th></tr>{table}</table>
<h2>Budget by pot</h2>{live['budget']}
<h2>Architect calls</h2>{''.join(act_html) or '<p class=muted>No architect calls yet.</p>'}
<h2>Rejected or repaired before training</h2>{t0_html}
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

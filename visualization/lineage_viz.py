"""Static lineage visualisation (one self-contained HTML file, no external assets).

Tree: nodes are candidates, edges are mutations (solid) or crossover (dashed).
Cards: architectural changes, widths, loops, parents, cost, metrics, decision,
and an A -> B -> C learning-curve chart of candidate vs unchanged control.
Charts built from mock data carry the stamp
"Hypothetical learning curves, not experimental results."
"""
from __future__ import annotations

import html
from pathlib import Path

from evolution.archive import Archive, Candidate
from model.architecture_spec import ArchitectureSpec

STAMP = "Hypothetical learning curves, not experimental results"
STATUS_COLOR = {"root": "#3b6fd8", "promoted": "#2e9e5b", "selected": "#d4a017", "rejected": "#e08a3c",
                "failed": "#c43c3c", "rejected_t0": "#b9b9b9", "trained": "#7d8fb3", "training": "#7d8fb3",
                "proposed": "#cfcfcf"}


def _esc(x) -> str:
    return html.escape(str(x))


def _arch_summary(spec: ArchitectureSpec) -> dict:
    hd = sorted({n.hidden_dim for n in spec.nodes})
    mlp = [n.intermediate_dim for n in spec.nodes if n.intermediate_dim]
    loops = [f"{'+'.join(r.blocks)} x{r.iterations}{'' if r.share_weights else ' (unshared)'}"
             for r in spec.recurrence]
    shared = [f"{n.id}->{n.share_with}" for n in spec.nodes if n.share_with]
    multi = [f"{','.join(c.from_)}->{c.to} ({c.merge})" for c in spec.connections if len(c.from_) > 1]
    types = {}
    for n in spec.nodes:
        types[n.type] = types.get(n.type, 0) + 1
    return {"blocks": len(spec.nodes), "types": types, "hidden_dims": hd,
            "mlp_widths": f"{min(mlp)}-{max(mlp)}" if mlp else "-", "loops": loops, "shared": shared,
            "merges": multi}


def _chart(c: Candidate, w: int = 260, h: int = 120) -> str:
    pts = {"cand": [], "ctl": []}
    mock = False
    runs = []
    for i, p in enumerate(("A", "B", "C")):
        pp = c.points[p]
        if pp.status != "measured":
            continue
        if pp.candidate and pp.candidate.val_loss is not None:
            pts["cand"].append((i, pp.candidate.val_loss))
            mock |= pp.candidate.source == "mock"
            if pp.candidate.run_id:
                runs.append(pp.candidate.run_id)
        if pp.control and pp.control.val_loss is not None:
            pts["ctl"].append((i, pp.control.val_loss))
            mock |= pp.control.source == "mock"
    ys = [y for s in pts.values() for _, y in s]
    if not ys:
        return "<div class='nochart'>no measurements (" + _esc(c.status_reason or c.status) + ")</div>"
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.15 or 0.01
    lo, hi = lo - pad, hi + pad
    X = lambda i: 30 + i * (w - 50) / 2  # noqa: E731
    Y = lambda v: 10 + (hi - v) / (hi - lo) * (h - 40)  # noqa: E731
    svg = [f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}'>"]
    for i, p in enumerate(("A", "B", "C")):
        svg.append(f"<line x1='{X(i)}' y1='10' x2='{X(i)}' y2='{h - 30}' stroke='#eee'/>")
        st = c.points[p].status
        label = p if st == "measured" else f"{p} (not reached)"
        svg.append(f"<text x='{X(i)}' y='{h - 16}' font-size='10' text-anchor='middle' fill='#555'>{_esc(label)}</text>")
    for key, color, dash in (("ctl", "#888", "4 3"), ("cand", "#1f5fbf", "")):
        s = pts[key]
        if len(s) > 1:
            d = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in s)
            svg.append(f"<polyline points='{d}' fill='none' stroke='{color}' stroke-width='2' stroke-dasharray='{dash}'/>")
        for i, v in s:
            svg.append(f"<circle cx='{X(i):.1f}' cy='{Y(v):.1f}' r='3' fill='{color}'><title>{key} {v:.4f}</title></circle>")
    svg.append(f"<text x='4' y='12' font-size='9' fill='#777'>{hi:.3f}</text>")
    svg.append(f"<text x='4' y='{h - 30}' font-size='9' fill='#777'>{lo:.3f}</text>")
    if mock:
        svg.append(f"<text x='{w / 2}' y='{h / 2}' font-size='10.5' text-anchor='middle' fill='#c43c3c' "
                   f"opacity='0.85' transform='rotate(-12 {w / 2} {h / 2})'>{STAMP}</text>")
    svg.append("</svg>")
    gaps = " · ".join(f"{p}: {c.points[p].gap:+.4f}" for p in ("A", "B", "C") if c.points[p].gap is not None)
    foot = f"<div class='gaps'>gap (candidate − control) {gaps or '-'}</div>"
    foot += f"<div class='stamp'>{STAMP}</div>" if mock else f"<div class='runs'>runs: {_esc(', '.join(runs))}</div>"
    legend = "<div class='legend'><span style='color:#1f5fbf'>━ candidate</span> <span style='color:#888'>┅ unchanged control</span></div>"
    return "".join(svg) + legend + foot


def _layout(archive: Archive):
    nodes = [c for c in archive.all() if c.status != "control"]
    depth = {}
    for c in nodes:
        depth[c.id] = 0 if not c.parent_ids else max(depth.get(p, 0) for p in c.parent_ids if p in depth) + 1 \
            if any(p in depth for p in c.parent_ids) else 1
    cols: dict[int, list[Candidate]] = {}
    for c in nodes:
        cols.setdefault(depth[c.id], []).append(c)
    pos = {}
    for d in sorted(cols):
        cs = cols[d]
        # order each generation by its parents' vertical position to avoid crossing edges
        cs.sort(key=lambda c: (min((pos[p][1] for p in c.parent_ids if p in pos), default=0), c.id))
        for k, c in enumerate(cs):
            pos[c.id] = (60 + d * 170, 40 + k * 56)
    height = 80 + max((len(v) for v in cols.values()), default=1) * 56
    width = 120 + (max(cols) if cols else 0) * 170 + 60
    return nodes, pos, width, height


def render(archive: Archive, out_path: str | Path, title: str = "Architecture lineage",
           budget: dict | None = None, winner: str | None = None) -> Path:
    nodes, pos, W, H = _layout(archive)
    any_mock = any(pp.candidate and pp.candidate.source == "mock" for c in nodes for pp in c.points.values())
    svg = [f"<svg width='{W}' height='{H}' class='tree'>"]
    for c in nodes:
        for i, p in enumerate(c.parent_ids):
            if p in pos:
                (x1, y1), (x2, y2) = pos[p], pos[c.id]
                dash = "" if i == 0 and len(c.parent_ids) == 1 else "6 4"
                svg.append(f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='#999' stroke-dasharray='{dash}'/>")
    for c in nodes:
        x, y = pos[c.id]
        col = STATUS_COLOR.get(c.status, "#ccc")
        ring = "stroke='#000' stroke-width='3'" if c.id == winner else "stroke='#fff' stroke-width='1'"
        gap = c.points["C"].gap if c.points["C"].gap is not None else c.points["B"].gap
        tip = f"{c.id} [{c.status}]" + (f" gap {gap:+.4f}" if gap is not None else "")
        svg.append(f"<a href='#{_esc(c.id)}'><circle cx='{x}' cy='{y}' r='13' fill='{col}' {ring}>"
                   f"<title>{_esc(tip)}</title></circle></a>")
        svg.append(f"<text x='{x}' y='{y + 26}' font-size='10' text-anchor='middle'>{_esc(c.id)}</text>")
    svg.append("</svg>")

    cards = []
    for c in nodes:
        spec = ArchitectureSpec.from_dict(c.spec)
        a = _arch_summary(spec)
        ops = "<br>".join(_esc(", ".join(f"{k}={v}" for k, v in m.items())) for m in c.modifications) or "—"
        prop = c.proposal or {}
        cards.append(f"""
<div class='card' id='{_esc(c.id)}' style='border-top:5px solid {STATUS_COLOR.get(c.status, "#ccc")}'>
 <h3>{_esc(c.id)} <span class='status'>{_esc(c.status)}{' · FINAL' if c.id == winner else ''}</span></h3>
 <div class='meta'>parents: {_esc(', '.join(c.parent_ids) or '—')} · branch {_esc(c.branch or '—')} · gen {c.generation}
  · migration: {_esc(c.migration_label or '—')}</div>
 <div class='ops'><b>changes</b><br>{ops}</div>
 <div class='arch'><b>architecture</b>: {a['blocks']} blocks {_esc(a['types'])}; hidden {_esc(a['hidden_dims'])};
  MLP {_esc(a['mlp_widths'])}; loops: {_esc('; '.join(a['loops']) or 'none')}
  {('; shared: ' + _esc(', '.join(a['shared']))) if a['shared'] else ''}
  {('; merges: ' + _esc('; '.join(a['merges']))) if a['merges'] else ''}</div>
 <div class='nums'>params {c.params or 0:,} · inference FLOPs/token {c.inference_flops_per_token or 0:.3g}
  · trained tokens {c.tokens_trained:,} · cost ${c.cost:.2f}</div>
 {_chart(c)}
 <div class='why'><b>decision</b>: {_esc(c.status_reason or '—')}</div>
 {f"<div class='pred'><b>architect expected</b>: {_esc(prop.get('expected_benefit', ''))}{f" <i>(predicted gap B {prop.get('predicted_val_loss_delta'):+.4f})</i>" if prop.get('predicted_val_loss_delta') is not None else ''}</div>" if prop else ''}
</div>""")
    legend = " ".join(f"<span class='chip' style='background:{v}'>{k}</span>" for k, v in STATUS_COLOR.items())
    budget_html = ""
    if budget:
        rows = "".join(f"<tr><td>{_esc(k)}</td><td>${v['allocated']:.2f}</td><td>${v['spent']:.2f}</td>"
                       f"<td>${v['available']:.2f}</td><td>{'protected' if v['protected'] else ''}</td></tr>"
                       for k, v in budget["pots"].items())
        budget_html = (f"<h2>Budget (${budget['spent']:.2f} of ${budget['total_budget']:.0f} spent)</h2>"
                       f"<table><tr><th>pot</th><th>allocated</th><th>spent</th><th>available</th><th></th></tr>{rows}</table>")
    banner = f"<div class='banner'>{STAMP}: this page was generated from mock / smoke-test data.</div>" if any_mock else ""
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_esc(title)}</title><style>
body{{font-family:system-ui,-apple-system,Segoe UI,sans-serif;margin:24px;color:#222;background:#fafafa}}
.banner{{background:#fdecea;color:#a12a2a;padding:10px 14px;border-radius:6px;margin-bottom:14px;font-weight:600}}
.tree{{background:#fff;border:1px solid #e3e3e3;border-radius:8px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:14px;margin-top:18px}}
.card{{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:10px 12px;font-size:12.5px}}
.card h3{{margin:2px 0 6px;font-size:15px}} .status{{font-weight:400;color:#666;font-size:12px}}
.meta,.nums,.gaps,.runs,.legend{{color:#555;margin:3px 0}} .ops,.arch,.why,.pred{{margin:5px 0}}
.stamp{{color:#c43c3c;font-weight:600;margin-top:3px}} .chip{{color:#fff;padding:2px 7px;border-radius:9px;font-size:11px}}
table{{border-collapse:collapse;font-size:13px}} td,th{{border:1px solid #ddd;padding:4px 8px;text-align:right}}
.nochart{{color:#999;font-style:italic;margin:6px 0}}
</style></head><body>
<h1>{_esc(title)}</h1>{banner}
<div>{legend} · solid edge = mutation, dashed = crossover · black ring = final architecture</div>
{''.join(svg)}
{budget_html}
<h2>Candidates</h2><div class='cards'>{''.join(cards)}</div>
</body></html>"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page)
    return out

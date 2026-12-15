"""Lineage tree queries, branch bookkeeping and architectural novelty."""
from __future__ import annotations

from model.architecture_spec import ArchitectureSpec
from .archive import Archive, Candidate

TRAINED = ("trained", "promoted", "selected", "root")


def ancestors(archive: Archive, cid: str) -> list[Candidate]:
    """Primary-parent chain from the root to `cid` (inclusive)."""
    chain = []
    cur = archive.get(cid)
    while True:
        chain.append(cur)
        if not cur.parent_ids:
            break
        cur = archive.get(cur.parent_ids[0])
    return list(reversed(chain))


def lineage_totals(archive: Archive, cid: str) -> dict:
    """Training consumed along the winning lineage (used for the matched baseline).

    For crossover children, every parent's lineage is counted once.
    """
    seen, stack = set(), [cid]
    tokens = flops = cost = 0.0
    while stack:
        x = stack.pop()
        if x in seen:
            continue
        seen.add(x)
        c = archive.get(x)
        tokens += c.tokens_trained
        flops += c.flops_trained
        cost += c.cost
        stack.extend(c.parent_ids)
    return {"tokens": tokens, "flops": flops, "cost": cost, "candidates": sorted(seen)}


def search_overhead(archive: Archive, winner: str) -> dict:
    """Compute spent on everything NOT on the winner's lineage (reported separately)."""
    lin = set(lineage_totals(archive, winner)["candidates"])
    tok = fl = cost = 0.0
    for c in archive.all():
        if c.id not in lin:
            tok += c.tokens_trained
            fl += c.flops_trained
            cost += c.cost
    return {"tokens": tok, "flops": fl, "cost": cost}


def to_networkx(archive: Archive):
    import networkx as nx
    g = nx.DiGraph()
    for c in archive.all():
        g.add_node(c.id, status=c.status, branch=c.branch)
        for i, p in enumerate(c.parent_ids):
            g.add_edge(p, c.id, kind="mutation" if i == 0 and len(c.parent_ids) == 1 else "crossover")
    return g


# ---------------------------------------------------------------------------
# novelty
# ---------------------------------------------------------------------------

def structure_tokens(spec: ArchitectureSpec) -> set[str]:
    toks = set()
    for i, n in enumerate(spec.nodes):
        toks.add(f"node:{i}:{n.type}:{n.hidden_dim}:{n.intermediate_dim}:{n.num_heads}:{n.num_kv_heads}")
        if n.share_with:
            toks.add(f"share:{n.id}:{n.share_with}")
    for c in spec.connections:
        toks.add(f"conn:{','.join(c.from_)}->{c.to}:{c.merge}:{int(c.projection)}")
    for r in spec.recurrence:
        mode = "delta" if r.delta_gate else "adaptive" if r.adaptive else "fixed"
        toks.add(f"loop:{','.join(r.blocks)}:{r.iterations}:{int(r.share_weights)}:{int(r.reinject_input)}:{mode}")
    toks.add(f"out:{spec.output.source}:{int(spec.output.tie_embeddings)}")
    return toks


def structural_distance(a: ArchitectureSpec, b: ArchitectureSpec) -> float:
    ta, tb = structure_tokens(a), structure_tokens(b)
    return 1.0 - len(ta & tb) / max(len(ta | tb), 1)


def novelty(spec: ArchitectureSpec, archive: Archive) -> tuple[float, str | None]:
    """Distance to the nearest archived architecture (0 = duplicate)."""
    best, who = 1.0, None
    for c in archive.all():
        if c.status == "control":
            continue
        d = structural_distance(spec, ArchitectureSpec.from_dict(c.spec))
        if d < best:
            best, who = d, c.id
    return best, who

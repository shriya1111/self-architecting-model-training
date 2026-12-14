"""T0: structured-proposal schema and free CPU validation.

Checks: schema, allowed operations, graph validity (shapes, bounds, dead
compute), dynamic causality on a randomly initialised copy, resource limits,
and novelty against the archive. Real weights are migrated later, inside the
GPU job, with exactly the same code path.
"""
from __future__ import annotations

from typing import Literal, Optional

import torch
from pydantic import BaseModel, Field

from evolution.archive import Archive
from evolution.crossover import CrossoverError, crossover
from evolution.lineage import novelty
from evolution.mutation import OpError, apply_new_graph, apply_ops, check_op, normalize_op
from migration.weight_transfer import MigrationResult, fresh_state
from model.architecture_spec import ArchitectureSpec
from model.graph_model import GraphModel
from model.graph_validator import ResourceLimits, SpecError, validate


class Proposal(BaseModel):
    kind: Literal["modify", "new_graph", "crossover", "no_change"]
    parent: str
    ops: list[dict] = Field(default_factory=list)
    new_spec: Optional[dict] = None
    crossover_with: Optional[str] = None
    take_from_b: list[str] = Field(default_factory=list)
    expected_benefit: str = ""
    risks: str = ""
    estimated_compute: str = ""
    migration_strategy: str = ""
    predicted_val_loss_delta: Optional[float] = None  # vs control at point B (negative = better)
    reasoning: str = ""                                # the architect's own explanation
    evidence: list[dict] = Field(default_factory=list)  # observed numbers: node, metric, value, note
    hypothesis: str = ""                               # why the change should help
    mechanism: str = ""                                # how the operations implement it
    prediction: Optional[dict] = None                  # metric, comparison, threshold, validates/invalidates_if
    formulation: str = ""                              # the computation in equations
    required_extension: str = ""                       # engine capability needed, if not expressible yet
    revisit_of: Optional[str] = None                   # re-test of an earlier proposal rejected before training
    normalization_notes: list[str] = Field(default_factory=list)  # aliases mapped before validation


class T0Result(BaseModel):
    ok: bool
    reason: Optional[str] = None
    spec: Optional[dict] = None
    migration_label: Optional[str] = None
    migration_notes: list[str] = Field(default_factory=list)
    params: Optional[int] = None
    flops_per_token: Optional[float] = None
    novelty: Optional[float] = None
    nearest: Optional[str] = None


def check_causality(model: GraphModel, vocab: int, seq: int = 12, seed: int = 0) -> bool:
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (1, seq), generator=g)
    ids2 = ids.clone()
    ids2[:, seq // 2:] = (ids2[:, seq // 2:] + 1) % vocab
    model.eval()
    with torch.no_grad():
        a, b = model(ids), model(ids2)
    return bool(torch.allclose(a[:, : seq // 2], b[:, : seq // 2], atol=1e-4))


PRUNING_OPS = ("set_mlp_width", "redistribute_mlp")


def needs_importance(proposal: Proposal) -> bool:
    return proposal.kind == "modify" and any(op.get("op") in PRUNING_OPS for op in proposal.ops)


NODE_ALIASES = {"hidden": "hidden_dim", "mlp": "intermediate_dim", "mlp_dim": "intermediate_dim",
                "intermediate": "intermediate_dim", "heads": "num_heads", "kv_heads": "num_kv_heads"}


def expand_compact_spec(new_spec: dict, parent_spec: ArchitectureSpec) -> ArchitectureSpec:
    """Accept a compact graph from the architect and fill the rest from the parent.

    - a node only needs "id" (and "type" if new); missing fields come from the parent's node
      with the same id, else from the parent node named in "like", else the first parent node
    - "connections" may be omitted for a plain chain in node order (embedding -> ... -> output)
    - "embedding" and "output" default to the parent's; output.source defaults to the last node
    """
    d = dict(new_spec.get("architecture", new_spec))
    base = parent_spec.to_dict()
    by_id = {n["id"]: n for n in base["nodes"]}
    nodes = []
    node_inputs: dict[str, list] = {}
    for n in d.get("nodes") or []:
        n = dict(n)
        # the block-table spelling the architect is shown (hidden=, mlp=, heads=, inputs=)
        for alias, key in NODE_ALIASES.items():
            if alias in n:
                v = n.pop(alias)
                n.setdefault(key, v)
        ins = n.pop("inputs", None)
        if ins is not None:
            node_inputs[n["id"]] = [ins] if isinstance(ins, str) else list(ins)
        tmpl = by_id.get(n.get("like")) or by_id.get(n.get("id")) or base["nodes"][0]
        n.pop("like", None)
        full = {k: v for k, v in tmpl.items() if k not in ("id", "share_with")}
        if n.get("type") and n.get("type") != tmpl.get("type"):
            full["type"] = n["type"]
        full.update(n)
        nodes.append(full)
    d["nodes"] = nodes
    d.setdefault("name", base.get("name", "unnamed") + "-new")
    d.setdefault("embedding", base["embedding"])
    # connections may be given as {"src","dst"} pairs or as per-node "inputs"; several sources into
    # one node become a weighted merge that starts with only the first source (no double stream)
    pairs: dict[str, list] = {}
    for c in d.get("connections") or []:
        c = dict(c)
        src = c.get("from", c.get("src", c.get("from_")))
        dst = c.get("to", c.get("dst"))
        if dst is None or src is None:
            continue
        for x in ([src] if isinstance(src, str) else list(src)):
            pairs.setdefault(dst, [])
            if x not in pairs[dst]:
                pairs[dst].append(x)
    for dst, srcs in node_inputs.items():
        for x in srcs:
            pairs.setdefault(dst, [])
            if x not in pairs[dst]:
                pairs[dst].append(x)
    if pairs:
        # nodes given no input follow the previous node in the list (the implied chain)
        prev = "embedding"
        for n in nodes:
            if n["id"] not in pairs:
                pairs[n["id"]] = [prev]
            prev = n["id"]
        pairs = {n["id"]: pairs[n["id"]] for n in nodes if n["id"] in pairs} | \
                {k: v for k, v in pairs.items() if k not in {n["id"] for n in nodes}}
        given = {c.get("to", c.get("dst")): c for c in (d.get("connections") or []) if isinstance(c, dict)}
        conns = []
        for dst, srcs in pairs.items():
            g = given.get(dst) or {}
            merge = g.get("merge", "weighted" if len(srcs) > 1 else "add")
            c = {"from": srcs, "to": dst, "merge": merge}
            if merge == "weighted" and not g.get("init_weights"):
                c["init_weights"] = [1.0] + [0.0] * (len(srcs) - 1)
            for k in ("projection", "init_weights"):
                if k in g:
                    c[k] = g[k]
            conns.append(c)
        d["connections"] = conns
    if not d.get("connections"):
        prev, conns = "embedding", []
        for n in nodes:
            conns.append({"from": [prev], "to": n["id"]})
            prev = n["id"]
        d["connections"] = conns
    out = dict(base["output"])
    out.update(d.get("output") or {})
    if not (d.get("output") or {}).get("source") and nodes:
        out["source"] = nodes[-1]["id"]
    d["output"] = out
    return ArchitectureSpec.from_dict(d)


def migrate(proposal: Proposal, parent_spec: ArchitectureSpec, parent_sd: dict,
            other: Optional[tuple[ArchitectureSpec, dict]] = None, seed: int = 0,
            importance: Optional[dict] = None) -> MigrationResult:
    if proposal.kind == "modify":
        return apply_ops(parent_spec, parent_sd, proposal.ops, seed=seed, importance=importance)
    if proposal.kind == "new_graph":
        return apply_new_graph(parent_spec, parent_sd, expand_compact_spec(proposal.new_spec, parent_spec), seed=seed)
    if proposal.kind == "crossover":
        if other is None:
            raise CrossoverError("crossover needs the second parent")
        return crossover(parent_spec, parent_sd, other[0], other[1], proposal.take_from_b, seed=seed)
    raise ValueError("no_change proposals are not migrated")


def validate_proposal(proposal: Proposal, archive: Archive, limits: ResourceLimits,
                      min_novelty: float = 0.01, check_dynamic: bool = True) -> T0Result:
    if proposal.kind == "no_change":
        return T0Result(ok=True, reason="no_change")
    if proposal.kind == "modify" and proposal.ops:
        normalized, notes = [], []
        for op in proposal.ops:
            o, n = normalize_op(op)
            normalized.append(o)
            notes += n
        if notes:
            proposal.ops = normalized
            proposal.normalization_notes = notes
    if proposal.parent not in archive:
        return T0Result(ok=False, reason=f"unknown parent {proposal.parent}")
    parent_spec = ArchitectureSpec.from_dict(archive.get(proposal.parent).spec)
    try:
        if proposal.kind == "modify":
            if not proposal.ops:
                return T0Result(ok=False, reason="modify proposal without ops")
            for op in proposal.ops:
                check_op(op)
        if proposal.kind == "new_graph":
            if not proposal.new_spec:
                return T0Result(ok=False, reason="new_graph proposal without new_spec")
            expand_compact_spec(proposal.new_spec, parent_spec)
        other = None
        if proposal.kind == "crossover":
            if proposal.crossover_with not in archive:
                return T0Result(ok=False, reason=f"unknown crossover parent {proposal.crossover_with}")
            ospec = ArchitectureSpec.from_dict(archive.get(proposal.crossover_with).spec)
            other = (ospec, fresh_state(ospec))
        # shape-level dry run on randomly initialised weights (CPU, free)
        res = migrate(proposal, parent_spec, fresh_state(parent_spec), other)
        est = validate(res.spec, limits)
    except (OpError, SpecError, CrossoverError, ValueError, KeyError) as e:
        return T0Result(ok=False, reason=f"{type(e).__name__}: {e}")
    nov, who = novelty(res.spec, archive)
    if nov < min_novelty:
        return T0Result(ok=False, reason=f"not novel: duplicates {who}", novelty=nov, nearest=who)
    if check_dynamic:
        m = GraphModel(res.spec, limits)
        m.load_state_dict(res.state_dict)
        if not check_causality(m, res.spec.embedding.vocab_size):
            return T0Result(ok=False, reason="causality violated")
    return T0Result(ok=True, spec=res.spec.to_dict(), migration_label=res.label, migration_notes=res.notes,
                    params=est.params, flops_per_token=est.flops_per_token_fwd, novelty=nov, nearest=who)

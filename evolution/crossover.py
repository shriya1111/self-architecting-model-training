"""Optional crossover: graft compatible subgraphs from parent B into parent A.

Compatibility: grafted nodes must exist (by id) in both parents, which holds for
any blocks inherited from the shared Qwen ancestor. The child keeps A's wiring;
B's node definitions (widths, block type, sharing) and weights replace A's for
the grafted ids, and B's loops are carried over when all their blocks are
grafted. Matching dimensions do not make independently trained representations
compatible, so crossover children are always labelled approximate and healed.
"""
from __future__ import annotations

from migration.weight_transfer import MigrationResult, generic_transfer
from model.architecture_spec import ArchitectureSpec
from model.graph_validator import ResourceLimits, SpecError, validate


class CrossoverError(ValueError):
    pass


def compatible_nodes(a: ArchitectureSpec, b: ArchitectureSpec) -> list[str]:
    ids_a = set(a.node_ids())
    return [n for n in b.node_ids() if n in ids_a]


def crossover(spec_a: ArchitectureSpec, sd_a: dict, spec_b: ArchitectureSpec, sd_b: dict,
              take_from_b: list[str], seed: int = 0,
              limits: ResourceLimits | None = None) -> MigrationResult:
    shared = set(compatible_nodes(spec_a, spec_b))
    bad = [n for n in take_from_b if n not in shared]
    if bad:
        raise CrossoverError(f"nodes not present in both parents: {bad}")
    child = spec_a.copy_spec()
    take = set(take_from_b)
    for i, n in enumerate(child.nodes):
        if n.id in take:
            nb = spec_b.node(n.id).model_copy()
            if nb.share_with and nb.share_with not in take:
                nb.share_with = None  # weights are copied below instead of shared
            child.nodes[i] = nb
    for r in spec_b.recurrence:
        if set(r.blocks) <= take and not any(set(r.blocks) & set(x.blocks) for x in child.recurrence):
            child.recurrence.append(r.model_copy())
    # A's loops that lost their chain property are dropped by the validator check below
    child.name = f"{spec_a.name}x{spec_b.name}"
    try:
        validate(child, limits or ResourceLimits(max_iterations=8, dim_multiple=1))
    except SpecError as e:
        raise CrossoverError(f"incompatible graft: {e}") from e
    donors = {}
    for nid in take:
        donors[nid] = {k: v for k, v in sd_b.items()}
        owner = spec_b.node(nid).share_with
        if owner and owner not in take:  # materialise B's shared weights under this node's own name
            for k, v in sd_b.items():
                if k.startswith(f"blocks.{owner}."):
                    donors[nid][f"blocks.{nid}." + k[len(f'blocks.{owner}.'):]] = v
    res = generic_transfer(spec_a, sd_a, child, seed=seed, donors=donors)
    res.label = "approximate" if res.label == "exact" else res.label
    res.notes.append(f"crossover: grafted {sorted(take)} from B into A")
    return res

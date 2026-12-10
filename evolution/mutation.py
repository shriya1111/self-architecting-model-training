"""Apply architect-proposed modifications (a small operation language) to a model.

Every operation maps to a validated migration; a list of operations is applied
in order and the migration labels / index maps are composed.
"""
from __future__ import annotations

from typing import Any, Optional

from migration import layer_migration as L
from migration import width_migration as W
from migration.weight_transfer import MigrationResult, clone_sd, generic_transfer
from model.architecture_spec import ArchitectureSpec

# op name -> (required fields, optional fields, description shown to the architect)
OPS: dict[str, tuple[tuple, tuple, str]] = {
    "set_mlp_width": (("node", "width"), ("method",), "change one MLP's intermediate width (grow: method duplicate|zero, shrink: importance pruning)"),
    "redistribute_mlp": (("widths",), (), "set several MLP widths at once, e.g. move capacity between layers"),
    "insert_block": (("after", "id"), ("type", "intermediate_dim", "num_heads", "num_kv_heads"), "insert an identity-initialised block (type transformer|attention|mlp) after a node"),
    "remove_block": (("node",), (), "remove a block (its single input is wired to its consumers)"),
    "duplicate_block": (("node", "id"), (), "insert a copy of a block right after it"),
    "swap_blocks": (("a", "b"), (), "reorder a sequential pair a->b into b->a"),
    "set_hidden_dim": (("nodes", "dim"), ("keep_idx",), "give a set of nodes (same current width) a new residual width; projections are added at the boundaries"),
    "add_loop": (("blocks", "iterations"), ("share_weights", "reinject_input"), "run a chain of blocks repeatedly (bounded, fixed count)"),
    "set_loop_iterations": (("first_block", "iterations"), (), "change a loop's iteration count"),
    "remove_loop": (("first_block",), (), "remove a loop"),
    "share_weights": (("node", "target"), (), "make a node reuse another node's weights (same shape)"),
    "unshare_weights": (("node",), (), "give a sharing node its own copy of the weights"),
    "add_skip": (("src", "dst"), (), "add a skip connection (zero initial weight)"),
    "remove_input": (("dst", "src"), (), "remove one input of a multi-input node"),
    "add_parallel_branch": (("src", "dst", "id"), ("type", "hidden_dim", "intermediate_dim", "num_heads", "num_kv_heads"), "new block fed by src and merged into dst with zero initial weight"),
    "untie_embeddings": ((), (), "give the output layer its own copy of the embedding matrix"),
}


class OpError(ValueError):
    pass


def check_op(op: dict) -> None:
    name = op.get("op")
    if name not in OPS:
        raise OpError(f"unknown operation {name!r}; allowed: {sorted(OPS)}")
    req, opt, _ = OPS[name]
    missing = [f for f in req if f not in op]
    extra = [f for f in op if f not in req + opt + ("op",)]
    if missing:
        raise OpError(f"{name}: missing fields {missing}")
    if extra:
        raise OpError(f"{name}: unexpected fields {extra}")


def _dims(op, *keys):
    return {k: op[k] for k in keys if k in op and op[k] is not None}


def apply_op(spec: ArchitectureSpec, sd: dict, op: dict[str, Any], seed: int = 0,
             importance: Optional[dict] = None) -> MigrationResult:
    """`importance` maps MLP-owning node ids to data-driven neuron scores (optional)."""
    check_op(op)
    n = op["op"]
    if n == "set_mlp_width":
        imp = (importance or {}).get(W.mlp_owner(spec, op["node"]))
        return W.set_mlp_width(spec, sd, op["node"], int(op["width"]), method=op.get("method", "duplicate"),
                               seed=seed, importance=imp)
    if n == "redistribute_mlp":
        return W.redistribute_mlp(spec, sd, {k: int(v) for k, v in op["widths"].items()}, importance=importance,
                                  seed=seed)
    if n == "insert_block":
        return L.insert_block(spec, sd, op["after"], op["id"], op.get("type", "transformer"), seed=seed,
                              **_dims(op, "intermediate_dim", "num_heads", "num_kv_heads"))
    if n == "remove_block":
        return L.remove_block(spec, sd, op["node"], seed=seed)
    if n == "duplicate_block":
        return L.duplicate_block(spec, sd, op["node"], op["id"], seed=seed)
    if n == "swap_blocks":
        return L.swap_adjacent(spec, sd, op["a"], op["b"], seed=seed)
    if n == "set_hidden_dim":
        return W.change_hidden_dim(spec, sd, op["nodes"], int(op["dim"]), keep_idx=op.get("keep_idx"))
    if n == "add_loop":
        return L.add_loop(spec, sd, op["blocks"], int(op["iterations"]), bool(op.get("share_weights", True)),
                          bool(op.get("reinject_input", False)), seed=seed)
    if n == "set_loop_iterations":
        return L.set_loop_iterations(spec, sd, op["first_block"], int(op["iterations"]), seed=seed)
    if n == "remove_loop":
        return L.remove_loop(spec, sd, op["first_block"], seed=seed)
    if n == "share_weights":
        return L.share_weights(spec, sd, op["node"], op["target"], seed=seed)
    if n == "unshare_weights":
        return L.unshare_weights(spec, sd, op["node"], seed=seed)
    if n == "add_skip":
        return L.add_skip(spec, sd, op["src"], op["dst"], seed=seed)
    if n == "remove_input":
        return L.remove_input(spec, sd, op["dst"], op["src"], seed=seed)
    if n == "add_parallel_branch":
        return L.add_parallel_branch(spec, sd, op["src"], op["dst"], op["id"], op.get("type", "mlp"),
                                     hidden_dim=op.get("hidden_dim"), seed=seed,
                                     **_dims(op, "intermediate_dim", "num_heads", "num_kv_heads"))
    if n == "untie_embeddings":
        return L.untie_embeddings(spec, sd, seed=seed)
    raise OpError(n)


def apply_ops(spec: ArchitectureSpec, sd: dict, ops: list[dict], seed: int = 0,
              importance: Optional[dict] = None) -> MigrationResult:
    res = MigrationResult(spec.copy_spec(), clone_sd(sd), "exact", [])
    for i, op in enumerate(ops):
        try:
            # importance scores describe the parent; only valid while widths are unchanged
            imp = importance if i == 0 or op.get("op") in ("set_mlp_width", "redistribute_mlp") else None
            res = res.then(apply_op(res.spec, res.state_dict, op, seed=seed + i, importance=imp))
        except OpError:
            raise
        except (ValueError, KeyError) as e:
            raise OpError(f"operation {i} ({op.get('op')}) failed: {e}") from e
    return res


def apply_new_graph(spec: ArchitectureSpec, sd: dict, new_spec: ArchitectureSpec, seed: int = 0) -> MigrationResult:
    """Radical redesign: partial transfer by name/shape; new blocks start as identity."""
    return generic_transfer(spec, sd, new_spec, seed=seed)

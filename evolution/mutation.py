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
    "add_loop": (("blocks", "iterations"), ("share_weights", "reinject_input", "adaptive", "delta_gate"), "run a contiguous chain of blocks repeatedly (iterations = maximum; adaptive=true lets each token learn how many passes to use); blocks inside may also take side inputs computed before the loop"),
    "make_loop_adaptive": (("first_block",), ("iterations", "halt_threshold", "ponder_cost"), "turn an existing loop into an adaptive one: per-token learned halting, input-dependent number of passes (iterations = maximum)"),
    "set_loop_iterations": (("first_block", "iterations"), (), "change a loop's iteration count"),
    "remove_loop": (("first_block",), (), "remove a loop"),
    "share_weights": (("node", "target"), (), "make a node reuse another node's weights (same shape); chains resolve to one owner, so 12->13, 13->14, 14->15 makes 12, 13, 14 all reuse block_15"),
    "unshare_weights": (("node",), (), "give a sharing node its own copy of the weights"),
    "add_skip": (("src", "dst"), (), "add a skip connection (zero initial weight)"),
    "remove_input": (("dst", "src"), (), "remove one input of a multi-input node"),
    "add_parallel_branch": (("src", "dst", "id"), ("type", "hidden_dim", "intermediate_dim", "num_heads", "num_kv_heads"), "new block fed by src and merged into dst with zero initial weight"),
    "untie_embeddings": ((), (), "give the output layer its own copy of the embedding matrix"),
    "add_feedback": (("node", "id"), ("type", "iterations", "intermediate_dim", "num_heads", "num_kv_heads"),
                     "self-feedback y = f(x + g(y)): new block g (type mlp|attention|transformer) reads the "
                     "node's output and feeds its change back into the node's input, unrolled for `iterations` "
                     "passes (default 2; g starts at zero); works inside loops too"),
    "set_feedback_iterations": (("node", "iterations"), (), "change the number of feedback passes"),
    "remove_feedback": (("node",), (), "remove a node's self-feedback"),
}


class OpError(ValueError):
    pass


TYPE_ALIASES = {"mlp-only": "mlp", "mlp_only": "mlp", "mlponly": "mlp", "ffn": "mlp", "feedforward": "mlp",
                "attention-only": "attention", "attention_only": "attention", "attn": "attention",
                "attn-only": "attention", "block": "transformer", "full": "transformer"}
METHOD_ALIASES = {"grow": "duplicate", "widen": "duplicate", "expand": "duplicate", "copy": "duplicate",
                  "split": "duplicate", "zeros": "zero", "zero_init": "zero", "zero-init": "zero"}


def normalize_op(op: dict) -> tuple[dict, list[str]]:
    """Map harmless spelling variants onto the canonical operation language.

    Returns (normalized op, notes). Only aliases with one obvious meaning are mapped;
    anything else is left for check_op to reject with a clear message.
    """
    op = dict(op)
    notes = []
    name = op.get("op")
    if isinstance(name, str) and name.lower().replace("-", "_") in OPS and name not in OPS:
        notes.append(f"op {name!r} -> {name.lower().replace('-', '_')!r}")
        op["op"] = name = name.lower().replace("-", "_")
    t = op.get("type")
    if isinstance(t, str) and t.lower() in TYPE_ALIASES:
        notes.append(f"type {t!r} -> {TYPE_ALIASES[t.lower()]!r}")
        op["type"] = TYPE_ALIASES[t.lower()]
    m = op.get("method")
    if isinstance(m, str) and m.lower() in METHOD_ALIASES:
        notes.append(f"method {m!r} -> {METHOD_ALIASES[m.lower()]!r}")
        op["method"] = METHOD_ALIASES[m.lower()]
    if name == "set_hidden_dim" and "keep_idx" in op:
        k = op["keep_idx"]
        if not isinstance(k, list) or len(k) != int(op.get("dim", -1)):
            notes.append("dropped keep_idx (its length did not match dim; dimensions are chosen by importance)")
            op.pop("keep_idx")
    if name in OPS:
        req, opt, _ = OPS[name]
        for extra in [f for f in op if f not in req + opt + ("op",)]:
            notes.append(f"ignored unknown field {extra!r}")
            op.pop(extra)
    return op, notes


def describe_op(op: dict) -> str:
    """Plain-English description of one operation (for reports)."""
    n = op.get("op")
    g = op.get
    if n == "set_mlp_width":
        return f"set the MLP of {g('node')} to {g('width')} neurons"
    if n == "redistribute_mlp":
        return "set MLP widths: " + ", ".join(f"{k} -> {v}" for k, v in (g("widths") or {}).items())
    if n == "insert_block":
        return f"insert a new {g('type', 'transformer')} block {g('id')} after {g('after')} (starts as identity)"
    if n == "remove_block":
        return f"remove block {g('node')}"
    if n == "duplicate_block":
        return f"insert {g('id')}, a copy of {g('node')}, right after it"
    if n == "swap_blocks":
        return f"swap the order of {g('a')} and {g('b')}"
    if n == "set_hidden_dim":
        return f"change the residual width of {', '.join(g('nodes') or [])} to {g('dim')}"
    if n == "add_loop":
        sh = "shared weights" if g("share_weights", True) else "separate weights per pass"
        ri = ", re-injecting the loop input" if g("reinject_input") else ""
        ad = ", adaptive halting" if g("adaptive") else ""
        if g("delta_gate"):
            ad += ", gated second residual"
        return f"run {' -> '.join(g('blocks') or [])} up to {g('iterations')} times ({sh}{ri}{ad})"
    if n == "make_loop_adaptive":
        mx = f" (up to {g('iterations')} passes)" if g("iterations") else ""
        return f"make the loop starting at {g('first_block')} adaptive: each token learns how many passes to use{mx}"
    if n == "set_loop_iterations":
        return f"change the loop starting at {g('first_block')} to {g('iterations')} iterations"
    if n == "remove_loop":
        return f"remove the loop starting at {g('first_block')}"
    if n == "share_weights":
        return f"make {g('node')} reuse the weights of {g('target')}"
    if n == "unshare_weights":
        return f"give {g('node')} its own copy of the shared weights"
    if n == "add_skip":
        return f"add a skip connection {g('src')} -> {g('dst')} (starts with zero weight)"
    if n == "remove_input":
        return f"remove the input {g('src')} from {g('dst')}"
    if n == "add_parallel_branch":
        w = f", width {g('hidden_dim')}" if g("hidden_dim") else ""
        mw = f", MLP {g('intermediate_dim')}" if g("intermediate_dim") else ""
        return (f"add a parallel {g('type', 'mlp')} branch {g('id')} from {g('src')} into {g('dst')}"
                f"{w}{mw} (starts with zero weight)")
    if n == "add_feedback":
        mw = f", MLP {g('intermediate_dim')}" if g("intermediate_dim") else ""
        return (f"self-feedback on {g('node')}: new {g('type', 'mlp')} block {g('id')}{mw} reads its output and feeds "
                f"the change back into its input, {g('iterations', 2)} passes (starts at zero)")
    if n == "set_feedback_iterations":
        return f"run the self-feedback on {g('node')} for {g('iterations')} passes"
    if n == "remove_feedback":
        return f"remove the self-feedback on {g('node')}"
    if n == "untie_embeddings":
        return "give the output layer its own copy of the embedding matrix"
    if n == "new_graph":
        return "replace the whole graph with a new architecture"
    if n == "crossover":
        return f"graft {', '.join(g('take') or [])} from {g('with')}"
    return str(op)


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
                          bool(op.get("reinject_input", False)), seed=seed, adaptive=bool(op.get("adaptive", False)),
                          delta_gate=bool(op.get("delta_gate", False)))
    if n == "make_loop_adaptive":
        return L.make_loop_adaptive(spec, sd, op["first_block"], op.get("iterations"),
                                    float(op.get("halt_threshold", 0.99)), float(op.get("ponder_cost", 0.001)),
                                    seed=seed)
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
    if n == "add_feedback":
        return L.add_feedback(spec, sd, op["node"], op["id"], op.get("type", "mlp"), int(op.get("iterations", 2)),
                              seed=seed, **_dims(op, "intermediate_dim", "num_heads", "num_kv_heads"))
    if n == "set_feedback_iterations":
        return L.set_feedback_iterations(spec, sd, op["node"], int(op["iterations"]), seed=seed)
    if n == "remove_feedback":
        return L.remove_feedback(spec, sd, op["node"], seed=seed)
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
        except (ValueError, KeyError, AttributeError, TypeError, IndexError) as e:
            # any malformed operation is an invalid proposal, never a crash of the search
            raise OpError(f"operation {i} ({op.get('op')}) failed: {type(e).__name__}: {e}") from e
    return res


def apply_new_graph(spec: ArchitectureSpec, sd: dict, new_spec: ArchitectureSpec, seed: int = 0) -> MigrationResult:
    """Radical redesign: partial transfer by name/shape; new blocks start as identity."""
    return generic_transfer(spec, sd, new_spec, seed=seed)

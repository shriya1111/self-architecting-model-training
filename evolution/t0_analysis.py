"""Why a proposal failed before training, and whether it can be repaired.

Classes (only the first counts as a failure of the architecture itself):
  mathematically_invalid  the computation is not well defined (dead computation, self-connection,
                          causality, heads not divisible by key/value heads, odd RoPE head size)
  duplicate               the same structure was already tried
  incorrectly_specified   the idea is valid but the operations do not say it correctly
                          (unknown/removed node ids, wrong fields, shape mismatches, no-ops)
  unsupported             mathematically valid, but the graph engine cannot represent it yet
  resource_limit          valid, but beyond the configured parameter / FLOP / iteration limits
  formatting_error        the proposal could not be parsed

Repairs never change the intended computational mechanism; each one is recorded with a note.
"""
from __future__ import annotations

import copy
import re
from typing import Optional

from model.architecture_spec import ArchitectureSpec

# bump whenever the graph engine gains a capability: rejected proposals are re-checked
ENGINE_VERSION = 4
ENGINE_CHANGES = {
    2: "chained weight sharing resolves to one owner; self-feedback blocks (y = f(x + g(y)))",
    3: "looped blocks may take side inputs computed before the loop (e.g. a parallel branch into a loop)",
    4: "new graphs may use the block-table spelling (hidden, mlp, heads, inputs, src/dst connections)",
}

NOT_ARCHITECTURAL = {"duplicate", "incorrectly_specified", "unsupported", "resource_limit", "formatting_error"}

_RULES = [
    # (class, pattern, explanation, required engine extension or None)
    ("duplicate", r"not novel", "the same structure was already tried", None),
    ("formatting_error", r"unparseable proposal|modify proposal without ops|new_graph proposal without new_spec|"
                         r"unknown operation|missing fields|unexpected fields|validation error",
     "the proposal was not written in the operation language", None),
    ("resource_limit", r"exceeds limit|> limit|too many nodes|max_param",
     "within the mathematics, but beyond the configured resource limits", None),
    ("mathematically_invalid", r"do not contribute to the output|self-connection|causality violated|"
                               r"num_heads must be a multiple|head_dim must be even",
     "the computation is not well defined as specified", None),
    ("unsupported", r"contains a cycle",
     "a cyclic (feedback) computation: well defined as a recurrence, but not as a plain graph edge",
     "feedback edges across several blocks (single-block self-feedback is supported by add_feedback)"),
    ("unsupported", r"loop chain broken",
     "a loop over blocks that also take side inputs: the engine only loops over a simple chain",
     "loops over arbitrary subgraphs (side inputs produced inside the loop)"),
    ("unsupported", r"in more than one loop",
     "nested or overlapping loops", "nested recurrence"),
    ("unsupported", r"must currently share one hidden_dim",
     "one width change over blocks of different current widths", None),
    ("unsupported", r"share_with target must own its weights|already shares",
     "chained weight sharing", None),
    ("unsupported", r"cannot be in a loop|more than one feedback|is itself a feedback block",
     "feedback in a position the engine does not handle", "nested feedback"),
    ("incorrectly_specified", r".*", "the operations do not express the idea correctly "
                                     "(unknown or removed node ids, wrong shapes, no-ops)", None),
]


def classify(reason: str) -> dict:
    reason = reason or ""
    err = reason if len(reason) <= 1500 else reason[:1500] + f"... [{len(reason) - 1500} more characters]"
    for cls, pat, expl, ext in _RULES:
        if re.search(pat, reason):
            return {"class": cls, "error": err, "explanation": expl, "required_extension": ext,
                    "architectural": cls not in NOT_ARCHITECTURAL, "engine_version": ENGINE_VERSION}
    return {"class": "incorrectly_specified", "error": reason, "explanation": "", "required_extension": None,
            "architectural": False, "engine_version": ENGINE_VERSION}


# --------------------------------------------------------------------------- repairs

def _successor(spec: ArchitectureSpec, nid: str) -> Optional[str]:
    cons = [c.to for c in spec.connections if nid in c.from_]
    return cons[0] if len(cons) == 1 else None


def _predecessor(spec: ArchitectureSpec, nid: str) -> Optional[str]:
    c = spec.inputs_of(nid)
    return c.from_[0] if c is not None else None


def repair(ops: list[dict], parent: ArchitectureSpec, reason: str) -> Optional[tuple[list[dict], list[str]]]:
    """Rewrite misspecified operations into ones the engine accepts, keeping the mechanism."""
    ops = copy.deepcopy(ops)
    notes: list[str] = []
    order = [n.id for n in parent.nodes]
    pos = {n: i for i, n in enumerate(order)}

    # R1: a branch from a block into itself is self-feedback y = f(x + g(y))
    for i, o in enumerate(ops):
        if o.get("op") in ("add_parallel_branch", "add_skip") and o.get("src") == o.get("dst") and o.get("src"):
            if o["op"] == "add_skip":
                continue
            new = {"op": "add_feedback", "node": o["src"], "id": o.get("id", f"{o['src']}_fb"),
                   "type": o.get("type", "mlp"), "iterations": 2}
            for k in ("intermediate_dim", "num_heads", "num_kv_heads"):
                if o.get(k) is not None:
                    new[k] = o[k]
            ops[i] = new
            notes.append(f"operation {i}: a branch from {o['src']} back into its own input is self-feedback "
                         f"y = f(x + g(y)); expressed as add_feedback (2 unrolled passes, g starts at zero)")

    # R2: references to a block removed earlier in the same proposal
    removed: dict[str, tuple] = {}
    for i, o in enumerate(ops):
        for k in ("dst", "node", "target", "b"):
            v = o.get(k)
            if isinstance(v, str) and v in removed and not (k == "node" and o.get("op") == "remove_block"):
                succ = removed[v][1]
                if succ:
                    o[k] = succ
                    notes.append(f"operation {i}: {v} was removed by operation {removed[v][0]}; its successor "
                                 f"{succ} now takes that role")
        for k in ("src", "after"):
            v = o.get(k)
            if isinstance(v, str) and v in removed:
                pred = removed[v][2]
                if pred:
                    o[k] = pred
                    notes.append(f"operation {i}: {v} was removed by operation {removed[v][0]}; its "
                                 f"predecessor {pred} now takes that role")
        if o.get("op") == "remove_block" and o.get("node") in pos:
            removed[o["node"]] = (i, _successor(parent, o["node"]), _predecessor(parent, o["node"]))

    # R3: one width change over blocks of different current widths -> one change per uniform run
    if "must currently share one hidden_dim" in reason:
        out = []
        for i, o in enumerate(ops):
            if o.get("op") == "set_hidden_dim" and o.get("nodes"):
                nodes = sorted([n for n in o["nodes"] if n in pos], key=pos.get)
                runs, cur = [], []
                for n in nodes:
                    if cur and (parent.node(n).hidden_dim != parent.node(cur[-1]).hidden_dim
                                or pos[n] != pos[cur[-1]] + 1):
                        runs.append(cur)
                        cur = []
                    cur.append(n)
                if cur:
                    runs.append(cur)
                runs = [r for r in runs if parent.node(r[0]).hidden_dim != o["dim"]]
                if len(runs) != 1 or runs[0] != nodes:
                    for r in runs:
                        out.append({"op": "set_hidden_dim", "nodes": r, "dim": o["dim"]})
                    notes.append(f"operation {i}: the blocks had different current widths; split into "
                                 f"{len(runs)} width change(s) to {o['dim']} (blocks already at {o['dim']} left as is)")
                    continue
            out.append(o)
        ops = out

    # R4: loop blocks listed out of execution order
    if "loop chain broken" in reason:
        for i, o in enumerate(ops):
            if o.get("op") == "add_loop" and o.get("blocks") and all(b in pos for b in o["blocks"]):
                srt = sorted(o["blocks"], key=pos.get)
                full = order[pos[srt[0]]:pos[srt[-1]] + 1]
                chain_ok = all((parent.inputs_of(b) is not None and parent.inputs_of(b).from_ == [a])
                               for a, b in zip(full, full[1:]))
                if chain_ok and full != o["blocks"]:
                    missing = [b for b in full if b not in o["blocks"]]
                    o["blocks"] = full
                    notes.append(f"operation {i}: loop over the contiguous region {full[0]}..{full[-1]}"
                                 + (f" (including {', '.join(missing)}, which sits between the named blocks)"
                                    if missing else " (blocks put in execution order)"))

    # R5: iterations beyond the configured limit are clipped (resource limit, same mechanism)
    m = re.search(r"iterations > limit (\d+)|passes > limit (\d+)", reason)
    if m:
        lim = int(m.group(1) or m.group(2))
        for i, o in enumerate(ops):
            if isinstance(o.get("iterations"), int) and o["iterations"] > lim:
                notes.append(f"operation {i}: {o['iterations']} passes clipped to the limit of {lim}")
                o["iterations"] = lim

    return (ops, notes) if notes else None

"""External architect: a fixed open-weight LLM served with vLLM on a Modal GPU.

No third-party LLM API is used. Each call runs on Modal and is billed to the
ledger's `architect_api` pot as wall-clock time (including cold start) x the
configured GPU rate.

The architect only receives read-only summaries and returns structured JSON
proposals. It has no access to evaluation data, acceptance criteria, budgets,
execution permissions or the experiment archive itself.
"""
from __future__ import annotations

import json
import time
from typing import Callable, Optional, Protocol

import yaml

from evolution.archive import Archive, Candidate
from evolution.mutation import OPS
from experiments.budget import BudgetError, Ledger
from model.architecture_spec import ArchitectureSpec
from .proposal_validator import Proposal

DEFAULT_MODEL = "Qwen/Qwen3-14B"   # fits one 48 GB GPU in bf16; set in the config

SYSTEM_PROMPT = """You are the architecture designer in a budget-limited research project.
A pretrained Qwen3-0.6B-Base language model is represented as a graph of residual blocks.
You propose structural changes; an independent evaluator migrates weights, heals the model
with short continued pretraining, and compares it against an unchanged control.

Rules:
- Activation functions never change (SwiGLU / SiLU). Tokenizer, vocabulary and objective are fixed.
- You are NOT limited to conventional transformer stacks. Within the supported primitives you may:
  give different blocks different hidden widths and MLP widths (heterogeneous dimensions); add,
  remove, duplicate or reorder blocks; use attention-only or MLP-only blocks; create parallel
  branches merged by add / weighted / gated / concat; add skip connections across any distance;
  share weights between blocks; make blocks or groups of blocks recurrent (fixed-count loops,
  optionally re-injecting the loop input); or propose an entirely new graph (kind "new_graph")
  that differs substantially from a transformer. Bold structural hypotheses are welcome.
- Primitives available: transformer / attention-only / mlp-only residual blocks, learned
  projections between widths, merges (add, weighted, gated, concat), parameter sharing,
  bounded fixed-count recurrence. No new primitives and no activation changes.
- Weight migration keeps pretrained knowledge where it can (exact or approximate). A redesign that
  discards most pretrained weights is allowed, but it will start far behind and short healing
  may not recover it: say so in "risks" and justify it.
- Candidates are judged on held-out validation loss against an unchanged control trained on the
  same tokens, and also against a control given the same training compute, and against the
  original model; knowledge retention must not regress. Bigger or more compute is not
  automatically better. NO_CHANGE is a valid answer.
- add_loop with delta_gate=true uses ONE shared block, iterations=2, no adaptive halting or
  reinjection. For y=F(x) it returns y + g * (F(y)-y), with a zero-initialized vector g.
  Both passes cost compute. Predict a measurable gain over the unchanged model.
- Dynamic computation is available: add_loop(adaptive=true) or make_loop_adaptive lets each token
  learn how many passes to take (learned halting with a small ponder cost).
- Research targets (goals, not hard thresholds), measured cumulatively against the unchanged model
  trained on the same total compute: at least 5% lower loss at matched compute, or at least 20% less
  inference compute at comparable quality.
- Resource limits only: widths multiples of 64; loops at most {max_iter} passes; total parameters at
  most {max_growth:.0%} above the original model. Nothing else restricts the structure.
- Novelty only counts structure that is actually used after training: an extra input whose merge
  weight stays near zero, or a loop whose extra passes change nothing, earns no novelty.
- The research goal is the MOST UNCONVENTIONAL architecture that still beats the control: you are
  optimising for both structural novelty and performance. Follow "objective" for the branch you are
  working on (performance or exploratory). A proposal may combine several interacting operations.
- Learn from the archive: failed experiments are as informative as successful ones. Explain your
  reasoning in "expected_benefit" and "risks"; it is recorded for later analysis.

Point A = immediately after the change (before training), B = after short healing,
C = after extended training. "gap" = candidate loss minus control loss (negative is better).

Exact values: block "type" is one of "transformer", "attention", "mlp" (MLP-only = "mlp").
set_mlp_width "method" is "duplicate" or "zero" (only used when growing). Check the
"blocks" table for current widths: setting a width to its current value is a no-op.

Return ONLY a JSON object:
{{"observations": "<what you notice in the measurements and archive, 2-4 sentences>",
  "proposals": [ ... ]}} where each proposal is
{{"kind": "modify"|"new_graph"|"crossover"|"no_change",
  "parent": "<candidate id>",
  "reasoning": "<why this change, given the observations, 2-4 sentences>",
  "ops": [{{"op": "...", ...}}],            # for modify
  "new_spec": {{...}},                      # for new_graph: compact form, see below
  "crossover_with": "<id>", "take_from_b": ["node ids"],   # for crossover
  "expected_benefit": "...", "risks": "...",
  "estimated_compute": "e.g. +4% params, +9% inference FLOPs",
  "migration_strategy": "...",
  "predicted_val_loss_delta": <float, predicted point-B gap vs control>}}

{hypothesis_rules}

new_spec is written compactly, never as a full dump of the parent:
  {{"nodes": [{{"id": "block_0"}}, {{"id": "x1", "type": "mlp", "like": "block_3", "intermediate_dim": 2048}}, ...],
    "connections": [...only if the graph is not a plain chain in node order...],
    "recurrence": [...optional...]}}
A node with an existing id keeps that node's settings and weights; "like" copies the settings of
another node; give only the fields that change. Write the JSON without indentation.
"""


def ops_reference() -> str:
    lines = []
    for name, (req, opt, desc) in OPS.items():
        args = ", ".join(list(req) + [f"{o}?" for o in opt])
        lines.append(f"- {name}({args}): {desc}")
    return "\n".join(lines)


def block_table(spec: ArchitectureSpec) -> list[str]:
    """One line per block: id, type, widths, heads, inputs, loop and sharing."""
    rows = []
    for n in spec.nodes:
        c = spec.inputs_of(n.id)
        loop = spec.loop_of(n.id)
        bits = [n.id, n.type, f"hidden={n.hidden_dim}"]
        if n.intermediate_dim:
            bits.append(f"mlp={n.intermediate_dim}")
        if n.num_heads:
            bits.append(f"heads={n.num_heads}/{n.num_kv_heads}")
        if c is not None:
            bits.append("inputs=" + "+".join(c.from_) + (f" ({c.merge})" if len(c.from_) > 1 else ""))
        fb = spec.feedback_of(n.id)
        if fb:
            bits.append(f"self-feedback via {fb.via} x{fb.iterations} passes")
        if n.id in spec.feedback_vias():
            bits.append("feedback block (reads its target's output, feeds its input)")
        if loop:
            bits.append(f"loop x{loop.iterations} over {'+'.join(loop.blocks)}")
        if n.share_with:
            bits.append(f"shares {n.share_with}")
        rows.append(" | ".join(bits))
    return rows


def graph_extras(spec: ArchitectureSpec) -> dict:
    """What the block table does not show: loops, feedback and the output (the full spec is not sent)."""
    return {"loops": [{"blocks": r.blocks, "iterations": r.iterations, "share_weights": r.share_weights,
                       "reinject_input": r.reinject_input, "adaptive": r.adaptive, "delta_gate": r.delta_gate} for r in spec.recurrence],
            "feedback": [f.model_dump() for f in spec.feedback],
            "output": spec.output.model_dump(), "embedding_dim": spec.embedding.dim}


def compact_spec(spec: ArchitectureSpec) -> str:
    return yaml.safe_dump(spec.to_dict(), sort_keys=False, width=120)


def clip(text, n: int = 300):
    """Keep prompt entries short: error messages can embed whole specs."""
    if text is None:
        return None
    text = str(text)
    return text if len(text) <= n else text[:n] + f"... [{len(text) - n} more characters]"


def archive_summary(archive: Archive, limit: int = 30) -> list[dict]:
    """Read-only view: what was tried, what it cost, what happened (wins and failures)."""
    out = []
    for c in archive.all()[-limit:]:
        if c.status == "control":
            continue
        out.append({
            "id": c.id, "parents": c.parent_ids, "branch": c.branch, "status": c.status,
            "reason": clip(c.status_reason), "changes": clip(json.dumps(c.modifications, default=str), 600),
            "migration": c.migration_label,
            "gap_A": c.points["A"].gap, "gap_B": c.points["B"].gap, "gap_C": c.points["C"].gap,
            "retention_B": c.points["B"].candidate.retention if c.points["B"].candidate else None,
            "params": c.params, "inference_flops_per_token": c.inference_flops_per_token,
            "predicted_gap_B": (c.proposal or {}).get("predicted_val_loss_delta"),
            "hypothesis_verdict": clip((c.evaluations.get("hypothesis") or {}).get("summary")),
            "vs_original_model": c.evaluations.get("vs_root"),
            "compute_matched_gap": {p: v.get("gap_val_loss")
                                    for p, v in (c.evaluations.get("compute_matched") or {}).items()},
            "validated_across_seeds": c.evaluations.get("validated"),
            "seed_gaps_C": c.evaluations.get("seed_gaps_C"),
        })
    return out


class Architect(Protocol):
    def propose(self, parent: Candidate, archive: Archive, telemetry: dict, context: dict,
                n: int) -> list[Proposal]: ...


class ModalArchitect:
    """Architect served on Modal (modal_app.ArchitectLLM).

    `backend(messages, temperature, max_tokens) -> str` can be injected for tests;
    by default the Modal class is called.
    """

    def __init__(self, ledger: Optional[Ledger] = None, model: str = DEFAULT_MODEL, gpu: str = "L40S",
                 gpu_per_hour: float = 1.95, max_cost_per_call: float = 0.30, temperature: float = 0.7,
                 max_tokens: int = 4096, backend: Optional[Callable] = None, idle_billing_s: float = 10.0,
                 log_path: Optional[str] = None, structured: bool = True):
        self.ledger, self.model, self.gpu = ledger, model, gpu
        self.gpu_per_hour, self.max_cost_per_call = gpu_per_hour, max_cost_per_call
        self.temperature, self.max_tokens = temperature, max_tokens
        self.backend = backend
        # the container stays warm after a call (scaledown window) and that idle time is billed
        self.idle_billing_s = idle_billing_s if backend is None else 0.0
        self.log_path = log_path
        self.structured = structured   # schema-constrained decoding of proposals
        self.log: list[dict] = []

    def build_messages(self, parent: Candidate, archive: Archive, telemetry: dict, context: dict, n: int):
        from evolution.hypothesis import prompt_text
        sys_prompt = SYSTEM_PROMPT.format(hypothesis_rules=prompt_text(), max_iter=context.get("max_iterations", 4),
                                          max_growth=context.get("max_param_growth", 0.25))
        user = {
            "task": context.get("task") or f"Propose {n} candidate(s) for parent {parent.id} (branch {parent.branch}).",
            "objective": context.get("objective"),
            "operations": ops_reference(),
            "blocks": block_table(ArchitectureSpec.from_dict(parent.spec)),
            "graph_extras": graph_extras(ArchitectureSpec.from_dict(parent.spec)),
            "parent_measurements": {"params": parent.params,
                                    "inference_flops_per_token": parent.inference_flops_per_token,
                                    "points": {p: {"gap": pp.gap, "status": pp.status}
                                               for p, pp in parent.points.items()}},
            "telemetry": telemetry,
            "experiment_archive": archive_summary(archive, limit=20),
            "lessons_so_far": context.get("lessons", []),
            "other_active_branches": context.get("branches", []),
            "remaining_resources": context.get("remaining", {}),
        }
        if context.get("rejected_before_training"):
            user["rejected_before_training"] = context["rejected_before_training"]
        # keep the prompt well inside the context window (about 3.5 characters per token):
        # drop the oldest archive rows and lessons first
        while len(json.dumps(user, default=str)) > 70_000 and (user["experiment_archive"] or user["lessons_so_far"]):
            if user["lessons_so_far"]:
                user["lessons_so_far"] = user["lessons_so_far"][1:]
            if user["experiment_archive"]:
                user["experiment_archive"] = user["experiment_archive"][1:]
        return [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(user, default=str, indent=1)}]

    @property
    def max_runtime_s(self) -> int:
        """Hard runtime cap of one call (Modal timeout), derived from its reservation."""
        return int(0.95 * self.max_cost_per_call / self.gpu_per_hour * 3600)

    def _cost(self, elapsed: float) -> float:
        # billed: wall time (cold start + inference) capped at the runtime limit, plus idle shutdown
        return (min(elapsed, self.max_runtime_s + 60) + self.idle_billing_s) / 3600 * self.gpu_per_hour

    def start(self, parent: Candidate, archive: Archive, telemetry: dict, context: dict, n: int,
              job_id: str) -> dict:
        """Reserve the call's maximum cost and launch it detached. Returns a JSON-able handle."""
        res = None
        if self.ledger is not None:
            res = self.ledger.reserve("architect_api", job_id, self.max_cost_per_call, self.gpu_per_hour)
        handle = {"job_id": job_id, "parent": parent.id, "reservation": res.id if res else None,
                  "started": time.time(), "context": context}
        messages = self.build_messages(parent, archive, telemetry, context, n)
        schema = None
        if self.structured:
            from .schema import proposal_schema
            others = [b for b in context.get("branch_bests", []) if b != parent.id]
            schema = proposal_schema(ArchitectureSpec.from_dict(parent.spec), parent.id, n, others,
                                     context.get("max_iterations", 4))
        handle["structured"] = schema is not None
        try:
            if self.backend is not None:
                handle["text"] = self.backend(messages, self.temperature, self.max_tokens)
            else:
                from modal_app import architect_spawn
                handle["call_id"] = architect_spawn(messages, model=self.model, gpu=self.gpu,
                                                    temperature=self.temperature, max_tokens=self.max_tokens,
                                                    timeout=self.max_runtime_s, job_id=job_id, json_schema=schema)
        except Exception:
            if res is not None:
                c = self._cost(time.time() - handle["started"])
                self.ledger.settle(res.id, c, {"gpu": c}, failed=True)
            raise
        return handle

    def finish(self, handle: dict, timeout: float = 30.0) -> Optional[list[Proposal]]:
        """Proposals if the call has finished, None while it is still running."""
        text = handle.get("text")
        if text is None:
            from modal_app import architect_poll
            try:
                text = architect_poll(handle["call_id"], timeout, handle.get("job_id", ""))
            except Exception:
                if handle.get("reservation") and self.ledger is not None:
                    c = self._cost(time.time() - handle["started"])
                    self.ledger.settle(handle["reservation"], c, {"gpu": c}, failed=True)
                raise
            if text is None:
                return None
        cost = self._cost(time.time() - handle["started"])
        if handle.get("reservation") and self.ledger is not None:
            self.ledger.settle(handle["reservation"], cost, {"gpu": cost})
        entry = {"time": time.time(), "parent": handle["parent"], "model": self.model, "cost": cost,
                 "seconds": time.time() - handle["started"], "context": handle.get("context"), "response": text}
        self.log.append(entry)
        if self.log_path:  # the architect's full reasoning is kept for later analysis
            with open(self.log_path, "a") as f:
                f.write(json.dumps(entry, default=str) + "\n")
        return parse_proposals(text, handle["parent"])

    def propose(self, parent: Candidate, archive: Archive, telemetry: dict, context: dict,
                n: int = 2) -> list[Proposal]:
        """Blocking convenience wrapper around start/finish."""
        h = self.start(parent, archive, telemetry, context, n, f"architect/{parent.id}/{time.time():.0f}")
        while True:
            out = self.finish(h, 30.0)
            if out is not None:
                return out


def salvage_proposals(text: str) -> dict:
    """Complete proposal objects from a truncated response (the cut-off one is dropped)."""
    dec = json.JSONDecoder()
    k = text.find('"proposals"')
    out = []
    if k >= 0:
        i = text.find("[", k) + 1
        while 0 < i < len(text):
            while i < len(text) and text[i] in " \t\r\n,":
                i += 1
            if i >= len(text) or text[i] != "{":
                break
            try:
                obj, i = dec.raw_decode(text, i)
            except json.JSONDecodeError:
                break
            out.append(obj)
    return {"proposals": out, "truncated": True}


def parse_proposals(text: str, default_parent: str) -> list[Proposal]:
    import re
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # open models may emit reasoning
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if starts:  # tolerate code fences or prose around the JSON
        a = min(starts)
        b = max(text.rfind("}"), text.rfind("]"))
        text = text[a:b + 1] if b > a else text[a:]
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = salvage_proposals(text)   # a response cut off mid-way keeps its complete proposals
        if not data["proposals"]:
            raise
    if isinstance(data, list):
        items = data
    else:
        items = data.get("proposals", [data])
    out = []
    for it in items:
        it.setdefault("parent", default_parent)
        if isinstance(it.get("estimated_compute"), (dict, list)):
            it["estimated_compute"] = json.dumps(it["estimated_compute"])
        try:
            out.append(Proposal.model_validate(it))
        except Exception as e:  # malformed proposals are recorded as T0 failures upstream
            out.append(Proposal(kind="modify", parent=it.get("parent", default_parent), ops=[],
                                risks=f"unparseable proposal: {e}"))
    return out


class ScriptedArchitect:
    """Deterministic stand-in for tests and the CPU smoke run."""

    def __init__(self, script: list[list[dict]]):
        self.script = list(script)
        self.calls = 0

    def propose(self, parent, archive, telemetry, context, n=2) -> list[Proposal]:
        batch = self.script[self.calls % len(self.script)] if self.script else []
        self.calls += 1
        out = []
        for p in batch[:n]:
            p = dict(p)
            p.setdefault("parent", parent.id)
            out.append(Proposal.model_validate(p))
        return out


class BudgetExhausted(BudgetError):
    pass

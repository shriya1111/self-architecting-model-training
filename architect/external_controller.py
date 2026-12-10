"""External architect: a fixed, inexpensive LLM reached through OpenRouter.

The architect only receives read-only summaries and returns structured JSON
proposals. It has no access to evaluation data, acceptance criteria, budgets,
execution permissions or the experiment archive itself.
"""
from __future__ import annotations

import json
import os
from typing import Optional, Protocol

import requests
import yaml

from evolution.archive import Archive, Candidate
from evolution.mutation import OPS
from experiments.budget import BudgetError, Ledger
from model.architecture_spec import ArchitectureSpec
from .proposal_validator import Proposal

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "deepseek/deepseek-v3.2"

SYSTEM_PROMPT = """You are the architecture designer in a budget-limited research project.
A pretrained Qwen3-0.6B-Base language model is represented as a graph of residual blocks.
You propose structural changes; an independent evaluator migrates weights, heals the model
with short continued pretraining, and compares it against an unchanged control.

Rules:
- Activation functions never change (SwiGLU / SiLU). Tokenizer, vocabulary and objective are fixed.
- Use only the listed operations, or a complete new graph spec built from the same primitives
  (transformer / attention-only / mlp-only blocks, projections, add/weighted/gated/concat merges,
  parameter sharing, bounded fixed-count loops). No new primitives.
- Prefer changes that keep pretrained knowledge (exact or approximate migrations). Radical
  redesigns that discard most weights are high-risk: the budget may not recover them.
- Bigger is not automatically better: candidates are judged on validation loss, knowledge
  retention, and inference compute together. NO_CHANGE is a valid answer.
- Widths must be multiples of 64; loops at most {max_iter} iterations; parameter growth at most {max_growth:.0%}.
- Learn from the archive: failed experiments are as informative as successful ones.

Point A = immediately after the change (before training), B = after short healing,
C = after extended training. "gap" = candidate loss minus control loss (negative is better).

Return ONLY a JSON object: {{"proposals": [ ... ]}} where each proposal is
{{"kind": "modify"|"new_graph"|"crossover"|"no_change",
  "parent": "<candidate id>",
  "ops": [{{"op": "...", ...}}],            # for modify
  "new_spec": {{...}},                      # for new_graph (same schema as the parent spec)
  "crossover_with": "<id>", "take_from_b": ["node ids"],   # for crossover
  "expected_benefit": "...", "risks": "...",
  "estimated_compute": "e.g. +4% params, +9% inference FLOPs",
  "migration_strategy": "...",
  "predicted_val_loss_delta": <float, predicted point-B gap vs control>}}
"""


def ops_reference() -> str:
    lines = []
    for name, (req, opt, desc) in OPS.items():
        args = ", ".join(list(req) + [f"{o}?" for o in opt])
        lines.append(f"- {name}({args}): {desc}")
    return "\n".join(lines)


def compact_spec(spec: ArchitectureSpec) -> str:
    return yaml.safe_dump(spec.to_dict(), sort_keys=False, width=120)


def archive_summary(archive: Archive, limit: int = 30) -> list[dict]:
    """Read-only view: what was tried, what it cost, what happened (wins and failures)."""
    out = []
    for c in archive.all()[-limit:]:
        if c.status == "control":
            continue
        out.append({
            "id": c.id, "parents": c.parent_ids, "branch": c.branch, "status": c.status,
            "reason": c.status_reason, "changes": c.modifications, "migration": c.migration_label,
            "gap_A": c.points["A"].gap, "gap_B": c.points["B"].gap, "gap_C": c.points["C"].gap,
            "retention_B": c.points["B"].candidate.retention if c.points["B"].candidate else None,
            "params": c.params, "inference_flops_per_token": c.inference_flops_per_token,
            "predicted_gap_B": (c.proposal or {}).get("predicted_val_loss_delta"),
        })
    return out


class Architect(Protocol):
    def propose(self, parent: Candidate, archive: Archive, telemetry: dict, context: dict,
                n: int) -> list[Proposal]: ...


class ExternalArchitect:
    def __init__(self, ledger: Optional[Ledger] = None, model: str = DEFAULT_MODEL,
                 max_cost_per_call: float = 0.05, temperature: float = 0.7, timeout: int = 180):
        self.ledger, self.model = ledger, model
        self.max_cost_per_call, self.temperature, self.timeout = max_cost_per_call, temperature, timeout
        self.log: list[dict] = []

    def build_messages(self, parent: Candidate, archive: Archive, telemetry: dict, context: dict, n: int):
        sys_prompt = SYSTEM_PROMPT.format(max_iter=context.get("max_iterations", 4),
                                          max_growth=context.get("max_param_growth", 0.25))
        user = {
            "task": f"Propose {n} candidate(s) for parent {parent.id} (branch {parent.branch}).",
            "operations": ops_reference(),
            "parent_spec_yaml": compact_spec(ArchitectureSpec.from_dict(parent.spec)),
            "parent_measurements": {"params": parent.params,
                                    "inference_flops_per_token": parent.inference_flops_per_token,
                                    "points": {p: {"gap": pp.gap, "status": pp.status}
                                               for p, pp in parent.points.items()}},
            "telemetry": telemetry,
            "experiment_archive": archive_summary(archive),
            "lessons_so_far": context.get("lessons", []),
            "other_active_branches": context.get("branches", []),
            "remaining_resources": context.get("remaining", {}),
        }
        return [{"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(user, default=str, indent=1)}]

    def _call(self, messages) -> tuple[str, float]:
        headers = {"Content-Type": "application/json"}
        key = os.environ.get("OPENROUTER_API_KEY")
        if key:
            headers["Authorization"] = f"Bearer {key}"  # otherwise injected by the environment proxy
        body = {"model": self.model, "messages": messages, "temperature": self.temperature,
                "response_format": {"type": "json_object"}, "usage": {"include": True}}
        r = requests.post(OPENROUTER_URL, headers=headers, json=body, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        cost = float((data.get("usage") or {}).get("cost") or 0.0)
        return data["choices"][0]["message"]["content"], cost

    def propose(self, parent: Candidate, archive: Archive, telemetry: dict, context: dict,
                n: int = 2) -> list[Proposal]:
        res = None
        if self.ledger is not None:
            res = self.ledger.reserve("architect_api", f"architect/{parent.id}", self.max_cost_per_call)
        try:
            text, cost = self._call(self.build_messages(parent, archive, telemetry, context, n))
        except Exception:
            if res is not None:
                self.ledger.settle(res.id, 0.0, {"api": 0.0}, failed=True)
            raise
        if res is not None:
            self.ledger.settle(res.id, cost, {"api": cost})
        self.log.append({"parent": parent.id, "cost": cost, "response": text})
        return parse_proposals(text, parent.id)


def parse_proposals(text: str, default_parent: str) -> list[Proposal]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    data = json.loads(text)
    items = data.get("proposals", data if isinstance(data, list) else [data])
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

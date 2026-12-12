"""The architect's hypothesis for each candidate, and whether the experiment supports it.

Every proposal states:
  evidence    what it observed, as exact numbers (block telemetry or archive results)
  hypothesis  why it believes the change would help
  mechanism   how the operation implements the hypothesis
  prediction  a measurable outcome: metric, comparison, threshold
              (+ plain-language conditions that would validate / invalidate it)

After the candidate is evaluated, `judge` checks
  - every cited number against the telemetry and archive the architect was shown
    (verified / mismatch with the true value / not found)
  - the prediction against the measured outcome (supported / refuted / not tested)
  - the predicted point-B gap against the measured one
and writes one plain sentence on whether the results support the reasoning.
"""
from __future__ import annotations

from typing import Any, Optional

# telemetry labels the architect sees in its block table -> keys of the telemetry report
TELEMETRY_METRICS = {
    "attn": "attn_contribution",
    "mlp": "mlp_contribution",
    "util": "neuron_utilisation",
    "top20%": "importance_top20_share",
    "dead": "near_dead_frac",
    "grad": "grad_norm",
    "loopchg": "iteration_change",
}
ARCHIVE_METRICS = ("gap_A", "gap_B", "gap_C")
EVIDENCE_METRICS = list(TELEMETRY_METRICS) + list(ARCHIVE_METRICS) + ["params", "flops_per_token_fwd"]

PREDICTION_METRICS = {
    "gap_B": "validation-loss gap to the control after healing (T1); negative = better",
    "gap_C": "validation-loss gap to the control after extended training (T2); negative = better",
    "compute_matched_gap": "gap to the control at matched training compute, last point reached",
    "flops_vs_parent": "inference FLOPs per token relative to the parent (1.0 = same)",
    "retention_gap_B": "knowledge-retention loss gap to the control at B",
    "new_mechanism_activity": "activity of the mechanisms this proposal adds (merge weight, loop change, "
                              "block contribution); 0 = unused",
    "mean_passes_per_token": "mean loop passes per token in an adaptive loop",
}


def evidence_schema() -> dict:
    return {"type": "array", "minItems": 1, "maxItems": 8, "items": {
        "type": "object",
        "properties": {
            "node": {"type": "string", "description": "block id, candidate id, or 'model'"},
            "metric": {"type": "string", "enum": EVIDENCE_METRICS},
            "value": {"type": "number"},
            "note": {"type": "string"}},
        "required": ["node", "metric", "value"], "additionalProperties": False}}


def prediction_schema() -> dict:
    return {"type": "object", "properties": {
        "metric": {"type": "string", "enum": list(PREDICTION_METRICS)},
        "comparison": {"type": "string", "enum": ["<", ">"]},
        "threshold": {"type": "number"},
        "validates_if": {"type": "string"},
        "invalidates_if": {"type": "string"}},
        "required": ["metric", "comparison", "threshold", "validates_if", "invalidates_if"],
        "additionalProperties": False}


def prompt_text() -> str:
    metrics = "\n".join(f"  {k}: {v}" for k, v in PREDICTION_METRICS.items())
    return f"""Every proposal is a testable hypothesis and must include:
  "evidence": the observations it rests on, each with the EXACT number you were shown:
      [{{"node": "block_12", "metric": "util", "value": 0.41, "note": "..."}}, ...]
      metric is one of {', '.join(EVIDENCE_METRICS)} (block-table labels, or a candidate's gap_A/B/C)
  "hypothesis": why this change should help, given that evidence
  "mechanism": how the operation(s) implement the hypothesis, step by step
  "prediction": {{"metric": ..., "comparison": "<" or ">", "threshold": <number>,
                 "validates_if": "...", "invalidates_if": "..."}} with metric one of
{metrics}
  "formulation": the computation in equations (e.g. "h' = f(h + g(f(h)))", "y_l = W_15 x for l = 12..15")
Every cited number is checked against the telemetry afterwards, and the prediction against the result.
If our engine cannot express an idea, do not distort it: give its formulation and "required_extension".
A prediction must be falsifiable by THIS experiment: if you expect an improvement, the threshold must be
an improvement (e.g. gap_B < -0.004), not merely "no worse than the screening threshold"."""


# --------------------------------------------------------------------------- judging

def _close(a: float, b: float) -> bool:
    return abs(a - b) <= max(1e-3, 0.05 * abs(b), 0.005 * max(abs(a), abs(b)))


def _lookup(item: dict, telemetry: dict, archive, parent_id: str) -> Optional[float]:
    metric, node = item.get("metric"), item.get("node")
    if metric in TELEMETRY_METRICS:
        b = (telemetry.get("blocks") or {}).get(node) or {}
        v = b.get(TELEMETRY_METRICS[metric])
        if v is None and metric == "loopchg":
            for lp in telemetry.get("loops") or []:
                if node in (lp.get("blocks") or []):
                    v = lp.get("mean_relative_change_per_iteration")
        return v
    if metric in ARCHIVE_METRICS:
        cid = node if node not in ("model", None) else parent_id
        try:
            c = archive.get(cid)
        except Exception:
            return None
        return c.points[metric[-1]].gap
    if metric in ("params", "flops_per_token_fwd"):
        return telemetry.get(metric)
    return None


def check_evidence(evidence: list, telemetry: dict, archive, parent_id: str) -> list[dict]:
    out = []
    for it in evidence or []:
        if not isinstance(it, dict):
            continue
        actual = _lookup(it, telemetry or {}, archive, parent_id)
        cited = it.get("value")
        if actual is None or cited is None:
            status = "not found"
        elif _close(float(cited), float(actual)):
            status = "verified"
        else:
            status = "mismatch"
        out.append({**it, "actual": actual, "check": status})
    return out


def measured(metric: str, c) -> Optional[float]:
    ev = c.evaluations
    if metric == "gap_B":
        return c.points["B"].gap
    if metric == "gap_C":
        return c.points["C"].gap
    if metric == "compute_matched_gap":
        cm = ev.get("compute_matched") or {}
        for p in ("C", "B"):
            if p in cm and cm[p].get("gap_val_loss") is not None:
                return cm[p]["gap_val_loss"]
        return None
    if metric == "flops_vs_parent":
        return (ev.get("efficiency") or {}).get("flops_vs_parent")
    if metric == "retention_gap_B":
        pp = c.points["B"]
        if pp.candidate and pp.control and pp.candidate.retention is not None and pp.control.retention is not None:
            return pp.candidate.retention - pp.control.retention
        return None
    if metric == "new_mechanism_activity":
        act = ev.get("activity") or {}
        new_ids = set()
        for o in (c.proposal or {}).get("ops") or []:
            for k in ("id", "node", "src", "first_block"):
                if isinstance(o.get(k), str):
                    new_ids.add(o[k])
            for k in ("blocks", "nodes"):
                new_ids.update(x for x in o.get(k) or [] if isinstance(x, str))
        vals = [v for k, v in act.items() if any(i in k.split(":")[1:] for i in new_ids)]
        return max(vals) if vals else None
    if metric == "mean_passes_per_token":
        tel = ev.get("telemetry") or {}
        vals = [lp.get("mean_passes_per_token") for lp in tel.get("loops") or []
                if lp.get("mean_passes_per_token") is not None]
        return sum(vals) / len(vals) if vals else None
    return None


def judge(c, archive, parent_telemetry: dict) -> dict:
    p = c.proposal or {}
    parent_id = c.parent_ids[0] if c.parent_ids else "root"
    rec: dict[str, Any] = {
        "observed": check_evidence(p.get("evidence"), parent_telemetry, archive, parent_id),
        "why": p.get("hypothesis") or p.get("expected_benefit") or "",
        "how": p.get("mechanism") or p.get("migration_strategy") or "",
        "prediction": p.get("prediction"),
    }
    n_ok = sum(1 for e in rec["observed"] if e["check"] == "verified")
    n_bad = sum(1 for e in rec["observed"] if e["check"] == "mismatch")
    n_nf = sum(1 for e in rec["observed"] if e["check"] == "not found")
    parts = []
    if rec["observed"]:
        parts.append(f"evidence: {n_ok} of {len(rec['observed'])} cited numbers verified"
                     + (f", {n_bad} misquoted" if n_bad else "") + (f", {n_nf} not found" if n_nf else ""))
    else:
        parts.append("no numerical evidence was cited")
    pred = p.get("prediction") if isinstance(p.get("prediction"), dict) else None
    verdict = None
    if c.status in ("rejected_t0",):
        rec["outcome"] = "not tested (rejected before training)"
    elif pred and pred.get("metric") in PREDICTION_METRICS:
        m = measured(pred["metric"], c)
        rec["measured"] = m
        if m is None:
            rec["outcome"] = f"not tested: {pred['metric']} was not measured (candidate stopped earlier)"
        else:
            thr = float(pred.get("threshold", 0.0))
            verdict = m < thr if pred.get("comparison", "<") == "<" else m > thr
            rec["outcome"] = (f"{'supported' if verdict else 'refuted'}: {pred['metric']} = {m:+.4f} "
                              f"(predicted {pred.get('comparison', '<')} {thr:+.4f})")
    else:
        rec["outcome"] = "no testable prediction was given"
    rec["supported"] = verdict
    parts.append(rec["outcome"])
    pb, gb = p.get("predicted_val_loss_delta"), c.points["B"].gap
    if pb is not None and gb is not None:
        rec["predicted_gap_B"], rec["measured_gap_B"] = pb, gb
        rec["gap_B_error"] = gb - pb
        parts.append(f"predicted gap at B {pb:+.4f}, measured {gb:+.4f}")
    weak = (verdict is True and pb is not None and gb is not None and pb < 0 and gb > pb / 2)
    if weak:   # the stated threshold was met, but the improvement the architect expected did not appear
        rec["reasoning_supported"] = (f"partly (threshold met, but the predicted improvement {pb:+.4f} at B "
                                      f"did not appear: measured {gb:+.4f})")
    elif verdict is True and n_bad == 0:
        rec["reasoning_supported"] = "yes"
    elif verdict is False:
        rec["reasoning_supported"] = "no"
    elif verdict is True:
        rec["reasoning_supported"] = "partly (outcome as predicted, but some evidence was misquoted)"
    else:
        rec["reasoning_supported"] = "untested"
    rec["summary"] = "; ".join(parts)
    return rec

"""JSON schema for architect proposals, built per parent.

Used for schema-constrained decoding (vLLM structured outputs): every operation has its
own sub-schema with exact field names and types, block-type and method enums, and every
field that names an existing block restricted to the parent's block ids. Fields that
name a NEW block ("id") are free strings matching the id pattern.
"""
from __future__ import annotations

from model.architecture_spec import ArchitectureSpec
from evolution.mutation import OPS

ID_PATTERN = "^[A-Za-z][A-Za-z0-9_]*$"
INT_FIELDS = {"width", "dim", "iterations", "intermediate_dim", "num_heads", "num_kv_heads", "hidden_dim"}
BOOL_FIELDS = {"share_weights", "reinject_input", "adaptive"}


def _existing(spec: ArchitectureSpec, with_embedding: bool) -> dict:
    ids = spec.node_ids() + (["embedding"] if with_embedding else [])
    return {"type": "string", "enum": ids}


def op_schema(name: str, spec: ArchitectureSpec, max_iterations: int = 4) -> dict:
    req, opt, desc = OPS[name]
    props: dict = {"op": {"const": name}}
    for f in req + opt:
        if f in ("node", "target", "first_block", "a", "b", "dst"):
            props[f] = _existing(spec, with_embedding=False)
        elif f in ("src", "after"):
            props[f] = _existing(spec, with_embedding=True)
        elif f == "id":
            props[f] = {"type": "string", "pattern": ID_PATTERN}
        elif f in ("nodes", "blocks"):
            props[f] = {"type": "array", "items": _existing(spec, with_embedding=False), "minItems": 1}
        elif f == "type":
            props[f] = {"type": "string", "enum": ["transformer", "attention", "mlp"]}
        elif f == "method":
            props[f] = {"type": "string", "enum": ["duplicate", "zero"]}
        elif f == "widths":
            props[f] = {"type": "object", "additionalProperties": {"type": "integer", "minimum": 64}}
        elif f == "iterations":
            props[f] = {"type": "integer", "minimum": 1, "maximum": max_iterations}
        elif f in INT_FIELDS:
            props[f] = {"type": "integer", "minimum": 64 if f in ("width", "dim", "hidden_dim",
                                                                  "intermediate_dim") else 1}
        elif f in BOOL_FIELDS:
            props[f] = {"type": "boolean"}
        elif f == "halt_threshold":
            props[f] = {"type": "number", "minimum": 0.6, "maximum": 0.999}
        elif f == "ponder_cost":
            props[f] = {"type": "number", "minimum": 0.0, "maximum": 0.05}
        elif f == "keep_idx":
            props[f] = {"type": "array", "items": {"type": "integer", "minimum": 0}}
        else:
            props[f] = {"type": "string"}
    return {"type": "object", "description": desc, "properties": props,
            "required": ["op", *req], "additionalProperties": False}


from evolution.hypothesis import evidence_schema, prediction_schema  # noqa: E402


def proposal_schema(spec: ArchitectureSpec, parent_id: str, n: int, crossover_ids: list[str],
                    max_iterations: int = 4) -> dict:
    ops = {"anyOf": [op_schema(name, spec, max_iterations) for name in OPS]}
    proposal = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "enum": ["modify", "new_graph", "crossover", "no_change"]},
            "parent": {"const": parent_id},
            "reasoning": {"type": "string"},
            "ops": {"type": "array", "items": ops, "maxItems": 8},
            "new_spec": {"type": "object"},
            "crossover_with": {"type": "string", "enum": crossover_ids or [parent_id]},
            "take_from_b": {"type": "array", "items": {"type": "string"}},
            "expected_benefit": {"type": "string"},
            "risks": {"type": "string"},
            "estimated_compute": {"type": "string"},
            "migration_strategy": {"type": "string"},
            "predicted_val_loss_delta": {"type": "number"},
            "evidence": evidence_schema(),
            "hypothesis": {"type": "string"},
            "mechanism": {"type": "string"},
            "prediction": prediction_schema(),
            "formulation": {"type": "string"},
            "required_extension": {"type": "string"},
        },
        "required": ["kind", "parent", "evidence", "hypothesis", "mechanism", "prediction", "formulation", "reasoning",
                     "expected_benefit", "risks", "estimated_compute", "predicted_val_loss_delta"],
        "additionalProperties": False,
    }
    return {"type": "object",
            "properties": {"observations": {"type": "string"},
                           "proposals": {"type": "array", "items": proposal, "minItems": 1, "maxItems": max(1, n)}},
            "required": ["observations", "proposals"], "additionalProperties": False}

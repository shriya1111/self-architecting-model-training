"""Serializable architecture specification.

An architecture is a graph of *residual blocks*. Every node owns a residual
stream of width ``hidden_dim``: it receives the (merged, projected) streams of
its inputs and returns ``x + f(x)``. Connections between nodes whose widths
differ carry a learned projection (a "residual boundary").

Bounded recurrence is declared separately: a chain of nodes that is executed
``iterations`` times, either with the same weights each time or with
per-iteration copies.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_ITERATIONS_HARD_CAP = 8  # absolute ceiling; configs may set a lower one

BlockType = Literal["transformer", "attention", "mlp"]
MergeType = Literal["add", "weighted", "gated", "concat"]


class EmbeddingSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    vocab_size: int = Field(gt=0)
    dim: int = Field(gt=0)


class NodeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    type: BlockType = "transformer"
    hidden_dim: int = Field(gt=0)
    intermediate_dim: Optional[int] = Field(default=None, gt=0)
    num_heads: Optional[int] = Field(default=None, gt=0)
    num_kv_heads: Optional[int] = Field(default=None, gt=0)
    head_dim: int = Field(default=128, gt=0)
    rope_theta: float = 1_000_000.0
    norm_eps: float = 1e-6
    # Parameter sharing: reuse the weights of another node of identical shape.
    share_with: Optional[str] = None

    @property
    def has_attention(self) -> bool:
        return self.type in ("transformer", "attention")

    @property
    def has_mlp(self) -> bool:
        return self.type in ("transformer", "mlp")


class ConnectionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    from_: list[str] = Field(alias="from", min_length=1)
    to: str
    merge: MergeType = "add"
    # Initial merge weights for "weighted" (one per input). Default [1, 0, 0...]
    init_weights: Optional[list[float]] = None
    # Learned projection on every input, even when widths already match.
    projection: bool = False

    @field_validator("from_", mode="before")
    @classmethod
    def _listify(cls, v):
        return [v] if isinstance(v, str) else v


class RecurrenceSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    blocks: list[str] = Field(min_length=1)  # a chain, in execution order
    iterations: int = Field(ge=1, le=MAX_ITERATIONS_HARD_CAP)
    share_weights: bool = True
    reinject_input: bool = False
    delta_gate: bool = False
    # Adaptive recurrence (learned halting, Graves-style ACT): per token, a halting unit after
    # each pass decides how much weight that pass's output gets; `iterations` is the maximum.
    adaptive: bool = False
    halt_threshold: float = Field(default=0.99, gt=0.5, lt=1.0)
    ponder_cost: float = Field(default=0.001, ge=0.0)   # loss weight on expected passes per token


class FeedbackSpec(BaseModel):
    """Self-feedback around one block: y = f(x + g(y)), unrolled for a fixed number of passes.

    y_0 = f(x);  y_k = f(x + (g(y_{k-1}) - y_{k-1}))  for k = 1 .. iterations-1
    `via` is the residual block g (a node with no graph connections of its own); its output
    change g(y) - y is fed back into f's input. g starts with zero output, so the first
    insertion is exact. `node` may itself sit inside a loop (the feedback runs on every pass).
    """
    model_config = ConfigDict(extra="forbid")
    node: str
    via: str
    iterations: int = Field(default=2, ge=2, le=MAX_ITERATIONS_HARD_CAP)


class OutputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    norm_eps: float = 1e-6
    tie_embeddings: bool = True


class ArchitectureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "unnamed"
    embedding: EmbeddingSpec
    nodes: list[NodeSpec]
    connections: list[ConnectionSpec]
    recurrence: list[RecurrenceSpec] = Field(default_factory=list)
    feedback: list[FeedbackSpec] = Field(default_factory=list)
    output: OutputSpec

    # ---- convenience -------------------------------------------------------
    def node(self, node_id: str) -> NodeSpec:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def node_ids(self) -> list[str]:
        return [n.id for n in self.nodes]

    def inputs_of(self, node_id: str) -> Optional[ConnectionSpec]:
        for c in self.connections:
            if c.to == node_id:
                return c
        return None

    def feedback_of(self, node_id: str) -> Optional[FeedbackSpec]:
        for f in self.feedback:
            if f.node == node_id:
                return f
        return None

    def feedback_vias(self) -> set:
        return {f.via for f in self.feedback}

    def consumers_of(self, node_id: str) -> list[ConnectionSpec]:

        return [c for c in self.connections if node_id in c.from_]

    def stream_dim(self, node_id: str) -> int:
        if node_id == "embedding":
            return self.embedding.dim
        return self.node(node_id).hidden_dim

    def loop_of(self, node_id: str) -> Optional[RecurrenceSpec]:
        for r in self.recurrence:
            if node_id in r.blocks:
                return r
        return None

    # ---- serialization -----------------------------------------------------
    def to_dict(self) -> dict:
        d = self.model_dump(by_alias=True, exclude_none=True)
        for c in d["connections"]:  # keep specs short: omit defaults
            if not c.get("projection"):
                c.pop("projection", None)
            if c.get("merge") == "add":
                c.pop("merge", None)
        for loop in d.get("recurrence", []):
            if not loop.get("delta_gate"):
                loop.pop("delta_gate", None)  # preserve archived fingerprints
        if not d.get("feedback"):   # keeps specs (and fingerprints) of feedback-free graphs unchanged
            d.pop("feedback", None)
        return d

    def to_yaml(self) -> str:
        return yaml.safe_dump({"architecture": self.to_dict()}, sort_keys=False)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_yaml())

    @classmethod
    def from_dict(cls, d: dict) -> "ArchitectureSpec":
        if "architecture" in d:
            d = d["architecture"]
        return cls.model_validate(d)

    @classmethod
    def from_yaml(cls, text: str) -> "ArchitectureSpec":
        return cls.from_dict(yaml.safe_load(text))

    @classmethod
    def load(cls, path: str | Path) -> "ArchitectureSpec":
        text = Path(path).read_text()
        if str(path).endswith(".json"):
            return cls.from_dict(json.loads(text))
        return cls.from_yaml(text)

    def copy_spec(self) -> "ArchitectureSpec":
        return ArchitectureSpec.from_dict(json.loads(json.dumps(self.to_dict())))

    def fingerprint(self) -> str:
        """Stable hash of the structure (ignores the name)."""
        d = self.to_dict()
        d.pop("name", None)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def sequential_spec(
    *,
    name: str,
    vocab_size: int,
    hidden_dim: int,
    intermediate_dim: int,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rope_theta: float = 1_000_000.0,
    norm_eps: float = 1e-6,
    tie_embeddings: bool = True,
) -> ArchitectureSpec:
    """A standard decoder-only stack expressed as a graph (block_0 ... block_{L-1})."""
    nodes, conns = [], []
    prev = "embedding"
    for i in range(num_layers):
        nid = f"block_{i}"
        nodes.append(
            NodeSpec(
                id=nid,
                type="transformer",
                hidden_dim=hidden_dim,
                intermediate_dim=intermediate_dim,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rope_theta=rope_theta,
                norm_eps=norm_eps,
            )
        )
        conns.append(ConnectionSpec(**{"from": [prev], "to": nid}))
        prev = nid
    return ArchitectureSpec(
        name=name,
        embedding=EmbeddingSpec(vocab_size=vocab_size, dim=hidden_dim),
        nodes=nodes,
        connections=conns,
        output=OutputSpec(source=prev, norm_eps=norm_eps, tie_embeddings=tie_embeddings),
    )

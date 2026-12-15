"""Executable neural network compiled from an ArchitectureSpec."""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.utils.checkpoint

from .architecture_spec import ArchitectureSpec, NodeSpec
from .graph_validator import ResourceLimits, topo_order, validate
from .primitives.core import Attention, KVCache, Merge, Projection, RMSNorm, SwiGLU


class Block(nn.Module):
    """Residual block: x + attn(norm(x)) then + mlp(norm(x)), parts optional."""

    def __init__(self, n: NodeSpec):
        super().__init__()
        self.has_attn, self.has_mlp = n.has_attention, n.has_mlp
        if self.has_attn:
            self.attn_norm = RMSNorm(n.hidden_dim, n.norm_eps)
            self.attn = Attention(n.hidden_dim, n.num_heads, n.num_kv_heads, n.head_dim, n.rope_theta, n.norm_eps)
        if self.has_mlp:
            self.mlp_norm = RMSNorm(n.hidden_dim, n.norm_eps)
            self.mlp = SwiGLU(n.hidden_dim, n.intermediate_dim)

    def forward(self, x, positions, cache=None, cache_key=None, probe=None):
        if self.has_attn:
            a = self.attn(self.attn_norm(x), positions, cache, cache_key)
            if probe is not None:
                probe("attn_out", a)
            x = x + a
        if self.has_mlp:
            hn = self.mlp_norm(x)
            if probe is not None:
                hid = self.mlp.hidden(hn)
                probe("mlp_hidden", hid)
                m = self.mlp.down_proj(hid)
                probe("mlp_out", m)
            else:
                m = self.mlp(hn)
            x = x + m
        return x


def init_block_(block: Block, std: float = 0.02, zero_output: bool = True) -> Block:
    """Fresh initialisation; zero output projections make the block an identity."""
    for name, p in block.named_parameters():
        if name.endswith("norm.weight"):
            nn.init.ones_(p)
        elif p.dim() == 2:
            nn.init.normal_(p, std=std)
    if zero_output:
        if block.has_attn:
            nn.init.zeros_(block.attn.o_proj.weight)
        if block.has_mlp:
            nn.init.zeros_(block.mlp.down_proj.weight)
    return block


def loop_key(loop) -> str:
    return f"loop_{loop.blocks[0]}"


def edge_key(src: str, dst: str) -> str:
    return f"{src}__to__{dst}"


class GraphModel(nn.Module):
    def __init__(self, spec: ArchitectureSpec, limits: Optional[ResourceLimits] = None,
                 init_std: float = 0.02):
        super().__init__()
        self.estimate = validate(spec, limits or ResourceLimits(max_iterations=8, dim_multiple=1))
        self.spec = spec
        self.order = topo_order(spec)
        self.grad_checkpointing = False
        V, E = spec.embedding.vocab_size, spec.embedding.dim
        self.embed = nn.Embedding(V, E)
        nn.init.normal_(self.embed.weight, std=init_std)

        self.blocks = nn.ModuleDict()
        for n in spec.nodes:
            if n.share_with is not None:
                continue
            self.blocks[n.id] = init_block_(Block(n), init_std, zero_output=False)
            loop = spec.loop_of(n.id)
            if loop is not None and not loop.share_weights:
                for it in range(1, loop.iterations):
                    blk = Block(n)
                    blk.load_state_dict(self.blocks[n.id].state_dict())
                    self.blocks[f"{n.id}__it{it}"] = blk

        self.edges = nn.ModuleDict()
        self.merges = nn.ModuleDict()
        for c in spec.connections:
            dst = spec.stream_dim(c.to)
            for s in c.from_:
                if spec.stream_dim(s) != dst or c.projection:
                    self.edges[edge_key(s, c.to)] = Projection(spec.stream_dim(s), dst)
            self.merges[c.to] = Merge(c.merge, len(c.from_), dst, c.init_weights)

        self.delta_gates = nn.ParameterDict()
        self.reinject = nn.ParameterDict()
        self.halting = nn.ModuleDict()
        for r in spec.recurrence:
            if r.delta_gate:
                d = spec.node(r.blocks[0]).hidden_dim
                self.delta_gates[loop_key(r)] = nn.Parameter(torch.zeros(d))
            if r.reinject_input:
                self.reinject[loop_key(r)] = nn.Parameter(torch.zeros(1))
            if r.adaptive:
                d = spec.node(r.blocks[-1]).hidden_dim
                unit = nn.Linear(d, 1)
                nn.init.zeros_(unit.weight)
                nn.init.constant_(unit.bias, -10.0)   # ~never halts early: starts as the fixed loop
                self.halting[loop_key(r)] = unit
        self.aux_loss = None          # ponder cost of adaptive loops (added to the training loss)
        self.last_ponder: dict = {}   # mean passes per token, per adaptive loop (telemetry)
        self.last_feedback: dict = {}  # |g(y) - y| / |x| on the first feedback pass, per block (telemetry)

        src_dim = spec.stream_dim(spec.output.source)
        out_dim = src_dim
        self.out_proj = None
        if spec.output.tie_embeddings and src_dim != E:
            self.out_proj = Projection(src_dim, E)
            out_dim = E
        self.norm = RMSNorm(out_dim, spec.output.norm_eps)
        self.lm_head = None
        if not spec.output.tie_embeddings:
            self.lm_head = nn.Linear(out_dim, V, bias=False)
            nn.init.normal_(self.lm_head.weight, std=init_std)

    # ------------------------------------------------------------------
    def block_for(self, node_id: str, iteration: int) -> Block:
        n = self.spec.node(node_id)
        owner = n.share_with or node_id
        loop = self.spec.loop_of(node_id)
        if loop is not None and not loop.share_weights and iteration > 0:
            return self.blocks[f"{owner}__it{iteration}"]
        return self.blocks[owner]

    def _node_input(self, nid: str, vals: dict) -> torch.Tensor:
        c = self.spec.inputs_of(nid)
        xs = []
        for s in c.from_:
            x = vals[s]
            k = edge_key(s, nid)
            if k in self.edges:
                x = self.edges[k](x)
            xs.append(x)
        return self.merges[nid](xs)

    def forward(self, input_ids: torch.Tensor, cache: Optional[KVCache] = None,
                probe: Optional[Callable] = None, return_hidden: bool = False):
        """probe(node_id, iteration, kind, tensor) receives internal activations."""
        B, T = input_ids.shape
        self.aux_loss = None
        past = cache.seen_tokens if cache is not None else 0
        positions = torch.arange(past, past + T, device=input_ids.device)
        vals = {"embedding": self.embed(input_ids)}

        def run_block(nid, it, x, tag, with_probe):
            p = None
            if with_probe:
                p = lambda kind, t, _n=nid, _i=it: probe(_n, _i, kind, t)  # noqa: E731
                probe(nid, it, "block_in", x)
            blk = self.block_for(nid, it)
            if self.training and self.grad_checkpointing and cache is None and probe is None:
                y = torch.utils.checkpoint.checkpoint(blk, x, positions, use_reentrant=False)
            else:
                y = blk(x, positions, cache, tag, p)
            if with_probe:
                probe(nid, it, "block_out", y)
            return y

        def run(nid, it, x):
            fb = self.spec.feedback_of(nid)
            if fb is None:
                return run_block(nid, it, x, (nid, it), probe is not None)
            # self-feedback: y_k = f(x + (g(y_{k-1}) - y_{k-1})); each pass has its own KV-cache slot
            y = run_block(nid, it, x, (nid, it), False)
            for k in range(1, fb.iterations):
                g = run_block(fb.via, it, y, (fb.via, f"{it}.fb{k}"), False)
                d = g - y
                if probe is not None and k == 1:
                    self.last_feedback[nid] = float((d.float().norm(dim=-1) /
                                                     x.float().norm(dim=-1).clamp_min(1e-6)).mean())
                # the final pass carries the telemetry probes
                y = run_block(nid, it, x + d, (nid, f"{it}.fb{k}"), probe is not None and k == fb.iterations - 1)
            return y

        done = set(self.spec.feedback_vias())   # feedback blocks run inside their target's step
        for nid in self.order:
            if nid in done:
                continue
            loop = self.spec.loop_of(nid)
            if loop is None:
                vals[nid] = run(nid, 0, self._node_input(nid, vals))
                done.add(nid)
                continue
            x_in = self._node_input(loop.blocks[0], vals)
            h = x_in
            key = loop_key(loop)
            adaptive = loop.adaptive and key in self.halting
            if adaptive:
                Bsz, Tlen = x_in.shape[0], x_in.shape[1]
                cum = x_in.new_zeros(Bsz, Tlen, dtype=torch.float32)        # accumulated halting mass
                running = torch.ones(Bsz, Tlen, dtype=torch.bool, device=x_in.device)
                acc = None
                ponder = x_in.new_zeros(Bsz, Tlen, dtype=torch.float32)    # N(t): passes taken
                rem_total = x_in.new_zeros(Bsz, Tlen, dtype=torch.float32)  # R(t): remainder at halt
            for it in range(loop.iterations):
                if it > 0:
                    h = vals[loop.blocks[-1]]
                    if key in self.reinject:
                        h = h + self.reinject[key].to(h.dtype) * x_in
                for j, b in enumerate(loop.blocks):
                    inp = h if j == 0 else self._node_input(b, vals)
                    vals[b] = run(b, it, inp)
                if it == 1 and loop.delta_gate:
                    last_id = loop.blocks[-1]
                    # h is the first pass. Blend only the second residual update.
                    gate = self.delta_gates[key].to(h.dtype)
                    vals[last_id] = h + gate * (vals[last_id] - h)
                if probe is not None:
                    probe(loop.blocks[-1], it, "loop_iter_out", vals[loop.blocks[-1]])
                if adaptive:
                    out_it = vals[loop.blocks[-1]]
                    p = torch.sigmoid(self.halting[key](out_it.float()).squeeze(-1))
                    last = it == loop.iterations - 1
                    halt_now = running & ((cum + p > loop.halt_threshold) | last)
                    w = torch.where(halt_now, 1.0 - cum, p) * running.float()   # remainder on halting
                    ponder = ponder + running.float()
                    acc = w.unsqueeze(-1) * out_it.float() if acc is None else acc + w.unsqueeze(-1) * out_it.float()
                    cum = cum + w
                    rem_total = rem_total + torch.where(halt_now, w, torch.zeros_like(w))
                    running = running & ~halt_now
            if adaptive:
                vals[loop.blocks[-1]] = acc.to(x_in.dtype)
                cost = (ponder + rem_total).mean()      # ACT ponder cost: N(t) + R(t)
                self.aux_loss = cost * loop.ponder_cost if self.aux_loss is None else \
                    self.aux_loss + cost * loop.ponder_cost
                self.last_ponder[key] = float(ponder.mean().detach())
            done.update(loop.blocks)

        h = vals[self.spec.output.source]
        if self.out_proj is not None:
            h = self.out_proj(h)
        h = self.norm(h)
        if cache is not None:
            cache.seen_tokens += T
        if return_hidden:
            return h
        if self.lm_head is not None:
            return self.lm_head(h)
        return h @ self.embed.weight.T

    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int, use_cache: bool = True,
                 eos_token_id: Optional[int] = None) -> torch.Tensor:
        ids = input_ids
        cache = KVCache() if use_cache else None
        logits = self(ids, cache)
        for _ in range(max_new_tokens):
            nxt = logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, nxt], dim=1)
            if eos_token_id is not None and bool((nxt == eos_token_id).all()):
                break
            logits = self(nxt, cache) if use_cache else self(ids)
        return ids

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_model(spec: ArchitectureSpec, state_dict: Optional[dict] = None, strict: bool = True,
                limits: Optional[ResourceLimits] = None) -> GraphModel:
    m = GraphModel(spec, limits)
    if state_dict is not None:
        m.load_state_dict(state_dict, strict=strict)
    return m

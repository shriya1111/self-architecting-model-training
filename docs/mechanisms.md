# Computational mechanisms: supported today vs. needing extensions

What the architect can actually build is set by the graph engine (`model/`), the weight migration code (`migration/`) and the operation language (`evolution/mutation.py`). Anything not marked "supported" here can't be built yet, and the architect is told so.

## Supported (built, tested, weight-preserving where noted)

| Mechanism | How it's expressed | Weight migration | Tests |
|---|---|---|---|
| Heterogeneous MLP widths (neuron counts per block) | `set_mlp_width`, `redistribute_mlp` | growing is exact (neurons duplicated, or new neurons with zero output); shrinking keeps the most active neurons, measured on training data (approximate) | `test_migration.py` |
| Heterogeneous residual widths per block | `set_hidden_dim` (a learned projection at each width boundary) | growing is exact (zero padding plus RMSNorm rescaling); shrinking selects dimensions (approximate) | `test_migration.py` |
| Adding, removing, duplicating and reordering blocks | `insert_block`, `remove_block`, `duplicate_block`, `swap_blocks` | insert is exact (starts as identity); the others are approximate | `test_migration.py` |
| Attention-only and MLP-only blocks | block `type` = `attention` / `mlp` | new blocks start as identity | `test_migration.py` |
| **Adaptive recurrence (dynamic computation)** | `add_loop(adaptive=true)`, `make_loop_adaptive`: per-token learned halting (Graves-style ACT), up to `iterations` passes, a ponder cost in the loss | near-exact at insertion (the halting unit starts biased against halting) | `test_graph_engine.py` (equivalence at insertion, causality, KV cache, halting gradients) |
| Fixed-count recurrence (loops over one or more blocks) | `add_loop`, `set_loop_iterations`, `remove_loop`; shared or separate weights per pass; optional re-injection of the loop input | reuses pretrained weights (approximate when there's more than 1 iteration) | `test_graph_engine.py` (forward/backward, KV cache, gradient = sum over iterations) |
| Weight sharing between blocks | `share_weights`, `unshare_weights` | approximate / exact | `test_graph_engine.py` |
| Branching (parallel blocks) | `add_parallel_branch` | exact (zero-weight merge) | `test_migration.py` |
| Skip connections across any distance | `add_skip`, `remove_input` | exact (zero-weight merge) | `test_migration.py` |
| Merging several streams | `add`, `weighted` (learned scalars), `gated` (learned per-channel gates), `concat` + projection | exact at insertion | `test_migration.py` |
| Explicit projections between equal widths | `projection: true` on a connection | — | `test_migration.py` |
| Untied output embedding | `untie_embeddings` | exact | `test_migration.py` |
| Whole new graphs built from the primitives above | proposal kind `new_graph` | partial transfer by name and shape; new blocks start as identity | `test_migration.py` |
| Crossover between compatible branches | proposal kind `crossover` | transfer only where shapes are compatible, then healing | `test_evolution.py` |

Causality is checked on every candidate before any training, and the KV cache is kept separately for each loop iteration, so generation stays correct inside loops.

## Not supported yet (would need implementation extensions)

| Mechanism | What's missing | Effort |
|---|---|---|
| Mixture-of-experts / per-token routing | a router primitive, load-balancing loss, expert-parallel weight migration (split one MLP into experts) | medium–large |
| Conditional execution (skip a block per token) | gating with straight-through estimators; the FLOP and throughput accounting must become data-dependent | medium |
| Alternative attention (sliding window, linear/kernel attention, grouped-query changes on the fly) | new attention primitives; weight migration from full attention | medium |
| State-space / recurrent-in-time layers (Mamba-like) | a new primitive and a kernel; no pretrained weights to transfer | large |
| Cross-layer KV sharing / memory tokens | attention that reads another block's cache; learned memory slots | medium |
| New activation functions | out of scope by your design (activations are fixed) | — |
| Primitives invented by the architect | the doc requires independent review and testing before use; deferred | — |

**Note on adaptive recurrence:** halting is per token, but the batched implementation still computes every pass for every token, weighting each pass's output. So it changes *what* is computed and the *expected* number of passes (reported as passes per token), not the measured GPU time. Real compute savings would need per-token early exit in the kernel, which is a further extension. Efficiency claims stay tied to measured throughput, as before.

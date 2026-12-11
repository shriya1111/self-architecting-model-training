# What the architect did

Generated 2026-12-10 17:06 from the experiment archive. Screening threshold 0.0038; gap = candidate loss − control loss (negative is better).

Spent $3.50 of $150.

## Quality versus compute

![Quality versus compute](charts/efficiency.svg)

## Gap to the control, per candidate

![Gap to the control, per candidate](charts/gaps.svg)

## Budget by pot

![Budget by pot](charts/budget.svg)

## Candidates

| Candidate | Changes | FLOPs vs parent | Gap B | Gap C | Status |
|---|---|---|---|---|---|
| cand_000 | set MLP widths: block_0 -> 2560, block_1 -> 2560, block_10 -> 3584, block_11 -> 3584, block_12 -> 3584, block_13 -> 3584, block_14 -> 3584, block_15 -> 3584, block_16 -> 3584, block_17 -> 3584, block_2 -> 2560, block_24 -> 2560, block_25 -> 2560, block_26 -> 2560, block_27 -> 2560, block_3 -> 2560 | 100.0% | +0.0931 | — | rejected |
| cand_001 | insert a new transformer block block_13b after block_13 (starts as identity) | 102.7% | +0.0002 | +0.0001 | rejected |
| cand_002 | run block_12 -> block_13 -> block_14 -> block_15 2 times (shared weights, re-injecting the loop input) | 110.9% | +0.0376 | — | rejected |
| cand_003 | change the residual width of block_10, block_11, block_12, block_13, block_14, block_15, block_16, block_17 to 1280 | 105.2% | +0.0002 | +0.0003 | rejected |
| cand_004 | remove block block_13b; add a parallel mlp-only branch block_13a from block_13 into block_14, MLP 1536 (starts with zero weight) | 100.0% | — | — | rejected_t0 |
| cand_005 | set the MLP of block_13 to 3072 neurons; set the MLP of block_14 to 3072 neurons | 100.0% | — | — | rejected_t0 |
| cand_006 | add a parallel mlp-only branch block_17a from block_17 into block_18, MLP 1536 (starts with zero weight); add a parallel mlp-only branch block_18a from block_18 into block_19, MLP 1536 (starts with zero weight) | 100.0% | — | — | rejected_t0 |
| cand_007 | change the residual width of block_17, block_18, block_19 to 1280 | 100.0% | — | — | rejected_t0 |
| cand_008 | remove block block_15; add a parallel mlp-only branch block_15a from block_14 into block_15, MLP 1536 (starts with zero weight) | 100.0% | — | — | rejected_t0 |
| cand_009 | set the MLP of block_12 to 2560 neurons; set the MLP of block_13 to 2560 neurons | 99.1% | — | — | training |

## Architect calls

### Call 1 — parent cand_001 ($0.142, 190 s)

**Proposal 1** (modify)
- remove block block_13b
- add a parallel mlp-only branch block_13a from block_13 into block_14, MLP 1536 (starts with zero weight)
- *Expected benefit:* Introducing an MLP-only block in parallel with the attention block after block_13 may improve the model's capacity to handle complex patterns without increasing parameter count excessively. This could help balance the contributions of attention and MLP components, potentially improving performance.
- *Risks:* The addition of a new block might disrupt the flow of information or create redundant computations, especially if the model is already near parameter limits. There is also a risk of underutilization of the new block.
- *Estimated compute:* +0% params, +1% inference FLOPs
- *Predicted gap at B:* -0.0001
- **Outcome:** cand_004: rejected by the free pre-check — OpError: operation 1 (add_parallel_branch) failed: 1 validation error for NodeSpec
type
  Input should be 'transformer', 'attention' or 'mlp' [type=literal_error, input_value='mlp-only', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/literal_error

**Proposal 2** (modify)
- set the MLP of block_13 to 3072 neurons
- set the MLP of block_14 to 3072 neurons
- *Expected benefit:* Increasing the MLP widths of blocks_13 and 14 could improve their capacity to process complex transformations, especially if these blocks are underutilized or have low neuron utilization. This may lead to better performance on the validation set.
- *Risks:* Growing the MLP widths may increase parameter count, and if the model is already near the 25% parameter limit, this could cause overflow. Additionally, increasing width may not result in significant improvements if the blocks are already operating near their capacity.
- *Estimated compute:* +1% params, +2% inference FLOPs
- *Predicted gap at B:* -0.0000
- **Outcome:** cand_005: rejected by the free pre-check — not novel: duplicates cand_001

### Call 2 — parent cand_003 ($0.078, 100 s)

**Proposal 1** (modify)
- add a parallel mlp-only branch block_17a from block_17 into block_18, MLP 1536 (starts with zero weight)
- add a parallel mlp-only branch block_18a from block_18 into block_19, MLP 1536 (starts with zero weight)
- *Expected benefit:* Adding parallel MLP-only branches to blocks in the latter half of the network may allow for more efficient computation and better gradient flow, especially given the high neuron utilisation and stream norms observed in these blocks. This could potentially improve knowledge retention without increasing the parameter count significantly.
- *Risks:* The addition of new blocks may destabilise the training dynamics, especially given the high stream norms in the later layers. This could lead to increased loss or poor convergence during healing.
- *Estimated compute:* +0.5% params, +1.2% inference FLOPs
- *Predicted gap at B:* -0.0001
- **Outcome:** cand_006: rejected by the free pre-check — OpError: operation 0 (add_parallel_branch) failed: 1 validation error for NodeSpec
type
  Input should be 'transformer', 'attention' or 'mlp' [type=literal_error, input_value='mlp-only', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/literal_error

**Proposal 2** (modify)
- change the residual width of block_17, block_18, block_19 to 1280
- *Expected benefit:* Reducing the hidden dimensions in the latter half of the network may help regularise the model and reduce overfitting, especially in blocks with high stream norms. This could improve generalisation and reduce loss during healing.
- *Risks:* Reducing dimensionality may lead to a loss of information, particularly in blocks with high neuron utilisation, which could negatively impact performance.
- *Estimated compute:* -1.0% params, -0.8% inference FLOPs
- *Predicted gap at B:* -0.0000
- **Outcome:** cand_007: rejected by the free pre-check — OpError: operation 0 (set_hidden_dim) failed: all nodes in a region must currently share one hidden_dim

### Call 3 — parent cand_002 ($0.078, 99 s)

**Proposal 1** (modify)
- remove block block_15
- add a parallel mlp-only branch block_15a from block_14 into block_15, MLP 1536 (starts with zero weight)
- *Expected benefit:* Introducing an MLP-only branch in parallel to the removed block may help reduce computational load while preserving functional depth. The mlp-only branch can focus on specific patterns, potentially improving efficiency.
- *Risks:* Removing a block may disrupt the flow of information, and the parallel mlp-only branch might not match the original block's functionality. This could lead to reduced performance or instability during training.
- *Estimated compute:* +1.5% params, +2.3% inference FLOPs
- *Predicted gap at B:* +0.0350
- **Outcome:** cand_008: rejected by the free pre-check — OpError: operation 1 (add_parallel_branch) failed: 1 validation error for NodeSpec
type
  Input should be 'transformer', 'attention' or 'mlp' [type=literal_error, input_value='mlp-only', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/literal_error

**Proposal 2** (modify)
- set the MLP of block_12 to 2560 neurons
- set the MLP of block_13 to 2560 neurons
- *Expected benefit:* Growing the MLP widths in the looped blocks may allow them to process more complex patterns, potentially improving performance without disrupting the loop structure.
- *Risks:* Increased width may lead to higher computational costs and overfitting if not properly regularized. The change might also cause instability in the looped blocks.
- *Estimated compute:* +2.8% params, +4.1% inference FLOPs
- *Predicted gap at B:* +0.0420
- **Outcome:** cand_009: training — 

## Candidate details

#### cand_000

**Changes the architect made:**

- set MLP widths: block_0 -> 2560, block_1 -> 2560, block_10 -> 3584, block_11 -> 3584, block_12 -> 3584, block_13 -> 3584, block_14 -> 3584, block_15 -> 3584, block_16 -> 3584, block_17 -> 3584, block_2 -> 2560, block_24 -> 2560, block_25 -> 2560, block_26 -> 2560, block_27 -> 2560, block_3 -> 2560

**Exact structural difference from the parent:**

- block_0: intermediate_dim 3072 -> 2560
- block_1: intermediate_dim 3072 -> 2560
- block_2: intermediate_dim 3072 -> 2560
- block_3: intermediate_dim 3072 -> 2560
- block_10: intermediate_dim 3072 -> 3584
- block_11: intermediate_dim 3072 -> 3584
- block_12: intermediate_dim 3072 -> 3584
- block_13: intermediate_dim 3072 -> 3584
- block_14: intermediate_dim 3072 -> 3584
- block_15: intermediate_dim 3072 -> 3584
- block_16: intermediate_dim 3072 -> 3584
- block_17: intermediate_dim 3072 -> 3584
- block_24: intermediate_dim 3072 -> 2560
- block_25: intermediate_dim 3072 -> 2560
- block_26: intermediate_dim 3072 -> 2560
- block_27: intermediate_dim 3072 -> 2560

| | |
|---|---|
| Parent | root |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 596,049,920 |
| Inference FLOPs/token | 1.309 G |
| Training tokens | 1,015,808 |
| Throughput | 27,963 tokens/s |
| Cost | $0.129 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5370 | 2.3989 | +0.1381 | — | — |
| B: after short healing | 2.4795 | 2.3864 | +0.0931 | +0.0931 | +0.0806 |
| C: after extended training | not reached | | | | |

#### cand_001

**Changes the architect made:**

- insert a new transformer block block_13b after block_13 (starts as identity)

**Exact structural difference from the parent:**

- added block block_13b: transformer, hidden 1024, MLP 3072, heads 16/8
- inputs of block_14: block_13 -> block_13b

| | |
|---|---|
| Parent | root |
| Status | rejected — gap at C +0.0001 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 611,780,864 |
| Inference FLOPs/token | 1.345 G |
| Training tokens | 6,029,312 |
| Throughput | 27,325 tokens/s |
| Cost | $0.457 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3989 | 2.3989 | +0.0000 | — | — |
| B: after short healing | 2.3866 | 2.3864 | +0.0002 | +0.0002 | -0.0124 |
| C: after extended training | 2.3753 | 2.3752 | +0.0001 | +0.0002 | -0.0237 |

#### cand_002

**Changes the architect made:**

- run block_12 -> block_13 -> block_14 -> block_15 2 times (shared weights, re-injecting the loop input)

**Exact structural difference from the parent:**

- new loop over block_12 -> block_13 -> block_14 -> block_15 x2 (shared weights, input re-injected)

| | |
|---|---|
| Parent | root |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 596,049,921 |
| Inference FLOPs/token | 1.452 G |
| Training tokens | 1,015,808 |
| Throughput | 25,000 tokens/s |
| Cost | $0.162 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4831 | 2.3989 | +0.0842 | — | — |
| B: after short healing | 2.4240 | 2.3864 | +0.0376 | +0.0379 | +0.0251 |
| C: after extended training | not reached | | | | |

#### cand_003

**Changes the architect made:**

- change the residual width of block_10, block_11, block_12, block_13, block_14, block_15, block_16, block_17 to 1280

**Exact structural difference from the parent:**

- block_10: hidden_dim 1024 -> 1280
- block_11: hidden_dim 1024 -> 1280
- block_12: hidden_dim 1024 -> 1280
- block_13: hidden_dim 1024 -> 1280
- block_14: hidden_dim 1024 -> 1280
- block_15: hidden_dim 1024 -> 1280
- block_16: hidden_dim 1024 -> 1280
- block_17: hidden_dim 1024 -> 1280

| | |
|---|---|
| Parent | root |
| Status | rejected — gap at C +0.0003 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 630,132,736 |
| Inference FLOPs/token | 1.378 G |
| Training tokens | 6,029,312 |
| Throughput | 27,220 tokens/s |
| Cost | $0.427 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3992 | 2.3989 | +0.0002 | — | — |
| B: after short healing | 2.3866 | 2.3864 | +0.0002 | +0.0003 | -0.0123 |
| C: after extended training | 2.3755 | 2.3752 | +0.0003 | +0.0005 | -0.0234 |

#### cand_009

**Changes the architect made:**

- set the MLP of block_12 to 2560 neurons
- set the MLP of block_13 to 2560 neurons

**Exact structural difference from the parent:**

- block_12: intermediate_dim 3072 -> 2560
- block_13: intermediate_dim 3072 -> 2560

| | |
|---|---|
| Parent | cand_002 |
| Status | training —  |
| Weight migration | approximate |
| Parameters | 592,904,193 |
| Inference FLOPs/token | 1.439 G |
| Training tokens | 0 |
| Throughput | 0 tokens/s |
| Cost | $0.000 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | not reached | | | | |
| B: after short healing | not reached | | | | |
| C: after extended training | not reached | | | | |

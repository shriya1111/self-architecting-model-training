# What the architect did

Generated 2026-12-11 09:24 from the experiment archive. Screening threshold 0.0038; gap = candidate loss − control loss (negative is better).

Spent $6.61 of $150.

## Novelty versus performance (Pareto frontier marked)

![Novelty versus performance (Pareto frontier marked)](charts/novelty.svg)

## Quality versus compute

![Quality versus compute](charts/efficiency.svg)

## Gap to the control, per candidate

![Gap to the control, per candidate](charts/gaps.svg)

## Number of blocks (layers) per candidate

![Number of blocks (layers) per candidate](charts/blocks.svg)

## Total MLP neurons per candidate

![Total MLP neurons per candidate](charts/neurons.svg)

## Parameters per candidate

![Parameters per candidate](charts/params.svg)

## The original architecture (bar height = MLP neurons per block)

![The original architecture (bar height = MLP neurons per block)](charts/arch_root.svg)

## Budget by pot

![Budget by pot](charts/budget.svg)

## Winners and exploratory parents

- **Validated winners:** none yet
- **Winner candidates (not yet validated):** none yet
- **Exploratory parents (unconventional, still viable):** none yet
- **Pareto frontier** (gap, FLOPs, novelty): cand_000, cand_001, cand_002, cand_014

## Candidates

Gap = vs its own control; *cumulative* = vs the original Qwen3 and vs the unchanged model trained on the lineage's whole compute. Targets: ≥5% lower loss at matched compute, or ≥20% less inference compute at comparable quality (research targets, not acceptance thresholds).

| Candidate | Changes | Mechanisms (active) | Novelty | Depth | FLOPs vs parent | Gap B | Gap C | Cumulative vs original | Cumulative vs baseline (matched compute) | Targets met | Role |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cand_000 | set MLP widths: block_0 -> 2560, block_1 -> 2560, block_10 -> 3584, block_11 -> 3584, block_12 -> 3584, block_13 -> 3584, block_14 -> 3584, block_15 -> 3584, block_16 -> 3584, block_17 -> 3584, block_2 -> 2560, block_24 -> 2560, block_25 -> 2560, block_26 -> 2560, block_27 -> 2560, block_3 -> 2560 | — | 0.41 | 1 | 100.0% | +0.0931 | — | — | — | — | — |
| cand_001 | insert a new transformer block block_13b after block_13 (starts as identity) | — | — | — | 102.7% | +0.0002 | +0.0001 | — | — | — | — |
| cand_002 | run block_12 -> block_13 -> block_14 -> block_15 up to 2 times (shared weights, re-injecting the loop input) | recurrence | 0.24 | 1 | 110.9% | +0.0376 | — | — | — | — | — |
| cand_003 | change the residual width of block_10, block_11, block_12, block_13, block_14, block_15, block_16, block_17 to 1280 | — | — | — | 105.2% | +0.0002 | +0.0003 | — | — | — | — |
| cand_004 | remove block block_13b; add a parallel mlp-only branch block_13a from block_13 into block_14, MLP 1536 (starts with zero weight) | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_005 | set the MLP of block_13 to 3072 neurons; set the MLP of block_14 to 3072 neurons | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_006 | add a parallel mlp-only branch block_17a from block_17 into block_18, MLP 1536 (starts with zero weight); add a parallel mlp-only branch block_18a from block_18 into block_19, MLP 1536 (starts with zero weight) | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_007 | change the residual width of block_17, block_18, block_19 to 1280 | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_008 | remove block block_15; add a parallel mlp-only branch block_15a from block_14 into block_15, MLP 1536 (starts with zero weight) | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_009 | set the MLP of block_12 to 2560 neurons; set the MLP of block_13 to 2560 neurons | — | — | — | 99.1% | +0.0102 | — | +0.0259 | +1.73% | — | rejected |
| cand_010 | set MLP widths: block_0 -> 2560, block_1 -> 2560, block_10 -> 3584, block_11 -> 3584, block_12 -> 3584, block_13 -> 3584, block_14 -> 3584, block_15 -> 3584, block_16 -> 3584, block_17 -> 3584, block_2 -> 2560, block_24 -> 2560, block_25 -> 2560, block_26 -> 2560, block_27 -> 2560, block_3 -> 2560 | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_011 | insert a new transformer block block_13b after block_13 (starts as identity) | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_012 | run block_12 -> block_13 -> block_14 -> block_15 up to 2 times (shared weights, re-injecting the loop input) | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_013 | change the residual width of block_10, block_11, block_12, block_13, block_14, block_15, block_16, block_17 to 1280 | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_014 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes) | recurrence, adaptive halting | 0.30 | 2 | 109.8% | +0.0565 | — | +0.0721 | +3.68% | — | rejected |
| cand_015 | run block_20 -> block_21 up to 3 times (shared weights, re-injecting the loop input, adaptive halting) | recurrence, adaptive halting | 0.25 | 1 | 110.9% | +0.1653 | — | +0.1527 | +6.94% | — | — |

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
- **Outcome:** cand_009: rejected; latest gap +0.0102 at B — architecture_worse (architecture): started level (+0.0136) but fell behind (+0.0102)

### Call 4 — parent cand_000 ($0.147, 197 s)

## Candidate details

#### cand_000

![architecture of cand_000](charts/arch_cand_000.svg)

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
| Novelty | 0.413 vs original (mechanisms 0.0175, topology 0.8085; structural, before training) |
| Lineage depth | 1 generations, 1 accumulated changes |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5370 | 2.3989 | +0.1381 | — | — |
| B: after short healing | 2.4795 | 2.3864 | +0.0931 | +0.0931 | +0.0806 |
| C: after extended training | not reached | | | | |

#### cand_001

![architecture of cand_001](charts/arch_cand_001.svg)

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

![architecture of cand_002](charts/arch_cand_002.svg)

**Changes the architect made:**

- run block_12 -> block_13 -> block_14 -> block_15 up to 2 times (shared weights, re-injecting the loop input)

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
| Novelty | 0.237 vs original (mechanisms 0.1458, topology 0.3284; structural, before training) |
| Lineage depth | 1 generations, 1 accumulated changes |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4831 | 2.3989 | +0.0842 | — | — |
| B: after short healing | 2.4240 | 2.3864 | +0.0376 | +0.0379 | +0.0251 |
| C: after extended training | not reached | | | | |

#### cand_003

![architecture of cand_003](charts/arch_cand_003.svg)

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

![architecture of cand_009](charts/arch_cand_009.svg)

**Changes the architect made:**

- set the MLP of block_12 to 2560 neurons
- set the MLP of block_13 to 2560 neurons

**Exact structural difference from the parent:**

- block_12: intermediate_dim 3072 -> 2560
- block_13: intermediate_dim 3072 -> 2560

| | |
|---|---|
| Parent | cand_002 |
| Status | rejected — gap at B +0.0102 (threshold 0.0038) |
| Weight migration | approximate |
| Parameters | 592,904,193 (-0.5% vs original) |
| Inference FLOPs/token | 1.439 G (-0.9% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 25,573 tokens/s |
| Cost | $0.342 |
| Why | architecture_worse (architecture): started level (+0.0136) but fell behind (+0.0102) |
| Cumulative | vs original +0.0259; vs unchanged model on the lineage's compute +0.0412 (+1.73%); inference FLOPs +9.9% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4376 | 2.4240 | +0.0136 | — | — |
| B: after short healing | 2.4248 | 2.4146 | +0.0102 | +0.0101 | +0.0259 |
| C: after extended training | not reached | | | | |

#### cand_014

![architecture of cand_014](charts/arch_cand_014.svg)

**Changes the architect made:**

- make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes)

**Exact structural difference from the parent:**

- loop over block_12 -> block_13 -> block_14 -> block_15: 2 -> 3 iterations

| | |
|---|---|
| Parent | cand_002 |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 596,050,946 (+0.0% vs original) |
| Inference FLOPs/token | 1.595 G (+9.8% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 26,609 tokens/s |
| Cost | $0.153 |
| Why | architecture_worse (architecture): started +0.0994 behind and stopped catching up (+0.0565): the structure (or its transplant) is not recovering |
| Measured on GPU | 123,014 inference tokens/s, 4.6 GB peak |
| Novelty | 0.300 vs original (mechanisms 0.2708, topology 0.3284; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original +0.0721; vs unchanged model on the lineage's compute +0.0877 (+3.68%); inference FLOPs +21.8% vs original |
| Mechanism activity | loop:block_12=1.00, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5234 | 2.4240 | +0.0994 | — | — |
| B: after short healing | 2.4711 | 2.4146 | +0.0565 | +0.0565 | +0.0721 |
| C: after extended training | not reached | | | | |

#### cand_015

![architecture of cand_015](charts/arch_cand_015.svg)

**Changes the architect made:**

- run block_20 -> block_21 up to 3 times (shared weights, re-injecting the loop input, adaptive halting)

**Exact structural difference from the parent:**

- new loop over block_20 -> block_21 x3 (shared weights, input re-injected)

| | |
|---|---|
| Parent | root |
| Status | failed — T2 job failed: job cand_015/T2 failed: job exceeded its runtime allowance: Task's current input in-01M9J5NC6XA8TCBPNMJ0BN9VBY:1796979994865-0 hit its timeout of 939s |
| Weight migration | approximate |
| Parameters | 596,050,946 (+0.0% vs original) |
| Inference FLOPs/token | 1.452 G (+10.9% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 28,882 tokens/s |
| Cost | $0.120 |
| Measured on GPU | 137,627 inference tokens/s, 4.6 GB peak |
| Healing check | transplant cost +0.4000 at A, recovered to +0.1653 at B: extended to C before judging the architecture |
| Novelty | 0.246 vs original (mechanisms 0.2708, topology 0.2222; active mechanisms only) |
| Lineage depth | 1 generations, 1 accumulated changes |
| Cumulative | vs original +0.1527; vs unchanged model on the lineage's compute +0.1655 (+6.94%); inference FLOPs +10.9% vs original |
| Mechanism activity | loop:block_20=1.00, reinject:block_20=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.7989 | 2.3989 | +0.4000 | — | — |
| B: after short healing | 2.5517 | 2.3864 | +0.1653 | +0.1655 | +0.1527 |
| C: after extended training | not reached | | | | |

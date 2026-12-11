# What the architect did

Generated 2026-12-11 10:54 from the experiment archive. Screening threshold 0.0038; gap = candidate loss − control loss (negative is better).

Spent $12.08 of $150.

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
- **Exploratory parents (unconventional, still viable):** cand_016, cand_018
- **Pareto frontier** (gap, FLOPs, novelty): cand_024, cand_025, cand_026, cand_027

## Candidates

Gap = vs its own control; *cumulative* = vs the original Qwen3 and vs the unchanged model trained on the lineage's whole compute. Targets: ≥5% lower loss at matched compute, or ≥20% less inference compute at comparable quality (research targets, not acceptance thresholds).

| Candidate | Changes | Mechanisms (active) | Novelty | Depth | FLOPs vs parent | Gap B | Gap C | Cumulative vs original | Cumulative vs baseline (matched compute) | Targets met | Role |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cand_000 | set MLP widths: block_0 -> 2560, block_1 -> 2560, block_10 -> 3584, block_11 -> 3584, block_12 -> 3584, block_13 -> 3584, block_14 -> 3584, block_15 -> 3584, block_16 -> 3584, block_17 -> 3584, block_2 -> 2560, block_24 -> 2560, block_25 -> 2560, block_26 -> 2560, block_27 -> 2560, block_3 -> 2560 | — | 0.41 | 1 | 100.0% | +0.0931 | — | — | — | — | — |
| cand_001 | insert a new transformer block block_13b after block_13 (starts as identity) | — | — | — | 102.7% | +0.0002 | +0.0001 | — | — | — | — |
| cand_002 | run block_12 -> block_13 -> block_14 -> block_15 up to 2 times (shared weights, re-injecting the loop input) | recurrence | 0.24 | 1 | 110.9% | +0.0376 | — | — | — | — | — |
| cand_003 | change the residual width of block_10, block_11, block_12, block_13, block_14, block_15, block_16, block_17 to 1280 | heterogeneous widths | 0.28 | 1 | 105.2% | +0.0002 | +0.0003 | — | — | — | — |
| cand_004 | remove block block_13b; add a parallel mlp-only branch block_13a from block_13 into block_14, MLP 1536 (starts with zero weight) | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_005 | set the MLP of block_13 to 3072 neurons; set the MLP of block_14 to 3072 neurons | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_006 | add a parallel mlp-only branch block_17a from block_17 into block_18, MLP 1536 (starts with zero weight); add a parallel mlp-only branch block_18a from block_18 into block_19, MLP 1536 (starts with zero weight) | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_007 | change the residual width of block_17, block_18, block_19 to 1280 | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_008 | remove block block_15; add a parallel mlp-only branch block_15a from block_14 into block_15, MLP 1536 (starts with zero weight) | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_009 | set the MLP of block_12 to 2560 neurons; set the MLP of block_13 to 2560 neurons | recurrence | 0.24 | 2 | 99.1% | +0.0102 | — | +0.0259 | +1.73% | — | rejected |
| cand_010 | set MLP widths: block_0 -> 2560, block_1 -> 2560, block_10 -> 3584, block_11 -> 3584, block_12 -> 3584, block_13 -> 3584, block_14 -> 3584, block_15 -> 3584, block_16 -> 3584, block_17 -> 3584, block_2 -> 2560, block_24 -> 2560, block_25 -> 2560, block_26 -> 2560, block_27 -> 2560, block_3 -> 2560 | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_011 | insert a new transformer block block_13b after block_13 (starts as identity) | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_012 | run block_12 -> block_13 -> block_14 -> block_15 up to 2 times (shared weights, re-injecting the loop input) | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_013 | change the residual width of block_10, block_11, block_12, block_13, block_14, block_15, block_16, block_17 to 1280 | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_014 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes) | recurrence, adaptive halting | 0.30 | 2 | 109.8% | +0.0565 | — | +0.0721 | +3.68% | — | rejected |
| cand_015 | run block_20 -> block_21 up to 3 times (shared weights, re-injecting the loop input, adaptive halting) | recurrence, adaptive halting | 0.25 | 1 | 110.9% | +0.1653 | — | +0.1527 | +6.94% | — | — |
| cand_016 | change the residual width of block_2, block_27 to 1280 | heterogeneous widths | 0.36 | 2 | 101.9% | +0.0006 | — | -0.0206 | +0.13% | — | exploratory_parent |
| cand_017 | add a parallel mlp branch block_2a from block_2 into block_3, MLP 1536 (starts with zero weight) | heterogeneous widths | 0.29 | 2 | 100.7% | +0.0001 | — | -0.0211 | +0.11% | — | rejected |
| cand_018 | run block_27 up to 2 times (shared weights, adaptive halting) | recurrence, adaptive halting, heterogeneous widths | 0.41 | 2 | 102.6% | +1.4669 | +0.0386 | +0.0138 | +1.63% | — | exploratory_parent |
| cand_019 | make block_2 reuse the weights of block_27 | weight sharing, heterogeneous widths | 0.35 | 2 | 100.0% | +4.8428 | +1.9714 | +1.9467 | +83.05% | — | rejected |
| cand_020 | make block_12 reuse the weights of block_13; make block_13 reuse the weights of block_14; make block_14 reuse the weights of block_15 | recurrence | 0.24 | 2 | 100.0% | — | — | — | — | — | — |
| cand_021 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes) | recurrence | 0.24 | 2 | 100.0% | — | — | — | — | — | — |
| cand_022 | set MLP widths: block_12 -> 2560, block_13 -> 2560, block_14 -> 2560, block_15 -> 4096 | recurrence | 0.24 | 2 | 99.6% | +0.0144 | — | +0.0300 | +1.90% | — | rejected |
| cand_023 | add a parallel mlp branch block_15a from block_15 into block_15, MLP 1536 (starts with zero weight) | recurrence | 0.24 | 2 | 100.0% | — | — | — | — | — | — |
| cand_024 | replace the whole graph with a new architecture | recurrence, adaptive halting, MLP-only blocks | 0.63 | 2 | 85.3% | +0.5774 | +0.3990 | +0.4467 | +19.82% | — | rejected |
| cand_025 | add a parallel mlp branch block_4a from block_4 into block_5, MLP 2048 (starts with zero weight); add a parallel mlp branch block_10a from block_10 into block_11, MLP 2048 (starts with zero weight); add a parallel mlp branch block_17a from block_17 into block_18, MLP 2048 (starts with zero weight) | — | 0.42 | 2 | 102.9% | -0.0000 | +0.0002 | +0.0480 | +3.00% | — | rejected |
| cand_026 | set the MLP of block_10 to 2560 neurons; set the MLP of block_11 to 2560 neurons; set the MLP of block_12 to 2560 neurons; set the MLP of block_13 to 2560 neurons; set the MLP of block_14 to 2560 neurons; set the MLP of block_15 to 2560 neurons; set the MLP of block_16 to 2560 neurons; set the MLP of block_17 to 2560 neurons | — | 0.41 | 2 | 96.2% | +0.0798 | — | +0.1513 | +6.97% | — | rejected |
| cand_027 | add a skip connection block_4 -> block_6 (starts with zero weight); add a skip connection block_10 -> block_12 (starts with zero weight); add a skip connection block_17 -> block_19 (starts with zero weight) | — | 0.41 | 2 | 100.0% | +0.0000 | +0.0000 | +0.0478 | +2.98% | — | rejected |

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

### Call 5 — parent cand_001 ($0.084, 108 s)

### Call 6 — parent cand_003 ($0.042, 49 s)

**Observations:** The parent candidate cand_003 has a hidden dimension adjustment in certain blocks, but it did not improve performance and even slightly regressed at point C. The telemetry shows that some blocks have low utilization and high gradient norms, suggesting redundancy or inefficiency. Previous attempts to modify MLP widths or introduce loops have either failed to improve performance or caused instability.

**Proposal 1** (modify)
- change the residual width of block_2, block_27 to 1280
- *Reasoning:* Blocks like block_10 to block_17 have higher hidden dimensions but low utilization, suggesting inefficiency. Redistributing hidden dimensions to focus on blocks with higher gradient norms (like block_2, block_27) may improve efficiency and performance.
- *Expected benefit:* Improved parameter efficiency by focusing on high-impact blocks, potentially reducing redundant computation.
- *Risks:* Redistributing hidden dimensions may disrupt existing patterns learned by the model, requiring more training to stabilize.
- *Estimated compute:* +0% params, +1% inference FLOPs
- *Predicted gap at B:* -0.0001
- **Outcome:** cand_016: rejected; latest gap +0.0006 at B — no_effect (architecture): started level (-0.0001) and stayed level (+0.0006): the new structure was not used enough to matter in this many tokens

**Proposal 2** (modify)
- add a parallel mlp branch block_2a from block_2 into block_3, MLP 1536 (starts with zero weight)
- *Reasoning:* Block_2 has high gradient norms and high MLP contribution, suggesting it is a critical layer. Introducing a parallel branch with an MLP-only block here might enhance its contribution without increasing the overall model size.
- *Expected benefit:* Enhanced expressiveness of high-impact blocks with minimal overhead, potentially reducing loss.
- *Risks:* Introducing parallel branches may complicate the training dynamics or cause instability if not properly initialized.
- *Estimated compute:* +0% params, +3% inference FLOPs
- *Predicted gap at B:* -0.0000
- **Outcome:** cand_017: rejected; latest gap +0.0001 at B — no_effect (architecture): started level (+0.0001) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens

**Proposal 3** (modify)
- run block_27 up to 2 times (shared weights, adaptive halting)
- *Reasoning:* Block_27 has a high gradient norm but low utilization, suggesting it may be underutilized. Introducing a loop with adaptive iterations here could refine processing with dynamic computation, potentially improving model efficiency.
- *Expected benefit:* Dynamic computation could improve efficiency and reduce loss by allowing per-token processing optimization.
- *Risks:* Adaptive loops can increase training complexity and may not converge quickly if the halting mechanism is not well-tuned.
- *Estimated compute:* +0% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0001
- **Outcome:** cand_018: rejected; latest gap +0.0386 at C — healing_incomplete (healing): weight transplant cost +10.8970; 100% recovered and still closing (+0.0386 at the last point) - inconclusive, needs longer healing

**Proposal 4** (modify)
- make block_2 reuse the weights of block_27
- *Reasoning:* Block_2 has high gradient norms but low utilization. Sharing weights with another high-impact block (like block_27) could improve parameter efficiency and potentially reduce loss.
- *Expected benefit:* Parameter sharing could reduce redundancy and improve efficiency without increasing model size.
- *Risks:* Weight sharing may constrain the model's ability to learn diverse patterns, possibly leading to underfitting.
- *Estimated compute:* -5% params, -3% inference FLOPs
- *Predicted gap at B:* -0.0000
- **Outcome:** cand_019: rejected; latest gap +1.9714 at C — healing_incomplete (healing): weight transplant cost +16.2753; 88% recovered and still closing (+1.9714 at the last point) - inconclusive, needs longer healing

### Call 7 — parent cand_002 ($0.090, 117 s)

**Observations:** Parent cand_002 added a loop over blocks 12-15, which improved loss at point B but still showed knowledge retention issues. Other candidates attempted similar structural changes but either failed due to constraints or had no effect. The loop structure may be a promising direction, but it requires more careful parameter allocation and healing.

**Proposal 1** (modify)
- make block_12 reuse the weights of block_13
- make block_13 reuse the weights of block_14
- make block_14 reuse the weights of block_15
- *Reasoning:* The loop over blocks 12-15 may benefit from parameter sharing to reduce redundancy and improve training efficiency. Sharing weights between blocks could help stabilize learning and reduce the parameter count, which might improve knowledge retention.
- *Expected benefit:* Parameter sharing could improve training efficiency and reduce overfitting, potentially improving knowledge retention and loss at point B.
- *Risks:* If the blocks in the loop are not functionally similar, parameter sharing may hinder performance by forcing them to learn the same features.
- *Estimated compute:* +0% params, -5% inference FLOPs
- *Predicted gap at B:* +0.0300
- **Outcome:** cand_020: rejected_t0 — invalid_spec (pre-check): OpError: operation 1 (share_weights) failed: ValueError: block_12 already shares block_13's weights

**Proposal 2** (modify)
- make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes)
- *Reasoning:* The current loop may be too rigid with fixed iterations. Making it adaptive could allow the model to dynamically adjust the number of passes based on input complexity, potentially improving efficiency without sacrificing accuracy.
- *Expected benefit:* Adaptive loops could improve efficiency by reducing redundant passes for simpler inputs while allowing more passes for complex ones.
- *Risks:* Adaptive loops may increase training complexity and require additional compute to learn halting decisions effectively.
- *Estimated compute:* +10% params, +15% inference FLOPs
- *Predicted gap at B:* +0.0400
- **Outcome:** cand_021: rejected_t0 — not_novel (pre-check): not novel: duplicates cand_014

**Proposal 3** (modify)
- set MLP widths: block_12 -> 2560, block_13 -> 2560, block_14 -> 2560, block_15 -> 4096
- *Reasoning:* The loop blocks 12-15 have uniform hidden and MLP dimensions. Redistributing MLP widths to focus more capacity on blocks with higher gradient norms (like block_15) might improve training stability and performance.
- *Expected benefit:* Focusing more capacity on blocks with higher gradient norms (like block_15) may improve training stability and reduce loss at point B.
- *Risks:* Redistributing capacity may destabilize the loop if the higher-capacity block introduces too much variance.
- *Estimated compute:* +2% params, +3% inference FLOPs
- *Predicted gap at B:* +0.0350
- **Outcome:** cand_022: rejected; latest gap +0.0144 at B — architecture_worse (architecture): started +0.0197 behind and stopped catching up (+0.0144): the structure (or its transplant) is not recovering

**Proposal 4** (modify)
- add a parallel mlp branch block_15a from block_15 into block_15, MLP 1536 (starts with zero weight)
- *Reasoning:* Adding a parallel mlp-only branch to one of the loop blocks could allow the model to learn alternative representations of the input, potentially improving accuracy and reducing the overall computational load.
- *Expected benefit:* The mlp-only branch may help the model learn more efficient representations of the input, improving accuracy while reducing the overall computational load.
- *Risks:* If the mlp-only branch does not contribute meaningfully, it may add unnecessary complexity and degrade performance.
- *Estimated compute:* +4% params, +7% inference FLOPs
- *Predicted gap at B:* +0.0320
- **Outcome:** cand_023: rejected_t0 — invalid_spec (pre-check): OpError: operation 0 (add_parallel_branch) failed: SpecError: connection graph contains a cycle (use `recurrence` for loops)

### Call 8 — parent cand_000 ($0.166, 223 s)

**Observations:** The current experiments suggest that redistributing MLP widths or adding loops without significant structural changes has not yielded substantial improvements. Candidates like cand_000 and cand_002 showed initial promise but failed to recover knowledge effectively during healing. Inserting blocks or changing hidden dimensions had minimal impact, indicating that structural changes must be more unconventional and impactful to achieve meaningful gains.

**Proposal 1** (new_graph)
- *Reasoning:* The current architecture is too linear and lacks diversity in block types. Introducing a more unconventional structure with parallel branches and dynamic computation could promote better knowledge retention and performance. This design incorporates adaptive loops and heterogeneous block types to explore new computation patterns.
- *Expected benefit:* This new structure introduces dynamic computation with adaptive loops and heterogeneous block types (transformer, mlp). This design could improve knowledge retention and reduce inference compute by allowing the model to selectively employ more efficient operations based on input.
- *Risks:* This new design may not converge well during healing or may require more training to stabilize. The adaptive loops could lead to instability if not carefully tuned.
- *Estimated compute:* +5% params, +15% inference FLOPs
- *Predicted gap at B:* -0.0500
- **Outcome:** cand_024: rejected; latest gap +0.3990 at C — healing_incomplete (healing): weight transplant cost +1.7170; 77% recovered and still closing (+0.3990 at the last point) - inconclusive, needs longer healing

**Proposal 2** (modify)
- add a parallel mlp branch block_4a from block_4 into block_5, MLP 2048 (starts with zero weight)
- add a parallel mlp branch block_10a from block_10 into block_11, MLP 2048 (starts with zero weight)
- add a parallel mlp branch block_17a from block_17 into block_18, MLP 2048 (starts with zero weight)
- *Reasoning:* Introducing a parallel mlp branch after key transformer blocks may allow the model to learn more specialized representations, potentially improving performance by enabling parallel processing of different aspects of the input.
- *Expected benefit:* Adding parallel mlp branches could allow the model to process different aspects of the input concurrently, potentially improving performance by leveraging the parallelism of MLPs for specific tasks.
- *Risks:* If the new branches are not utilized effectively, they may not contribute to performance and could lead to overfitting or increased training time.
- *Estimated compute:* +3% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0300
- **Outcome:** cand_025: rejected; latest gap +0.0002 at C — no_effect (architecture): started level (-0.0000) and stayed level (+0.0002): the new structure was not used enough to matter in this many tokens

**Proposal 3** (modify)
- set the MLP of block_10 to 2560 neurons
- set the MLP of block_11 to 2560 neurons
- set the MLP of block_12 to 2560 neurons
- set the MLP of block_13 to 2560 neurons
- set the MLP of block_14 to 2560 neurons
- set the MLP of block_15 to 2560 neurons
- set the MLP of block_16 to 2560 neurons
- set the MLP of block_17 to 2560 neurons
- *Reasoning:* Reducing the number of heads in later transformer blocks could simplify the attention mechanism and reduce compute, while still maintaining sufficient capacity for the model to perform well.
- *Expected benefit:* Reducing the MLP widths in later blocks could reduce the overall compute load while maintaining sufficient capacity for the model to retain performance. This change might help in reducing inference compute without significant loss in quality.
- *Risks:* If the MLP widths are reduced too much, the model may lose capacity to process complex patterns, leading to a degradation in performance.
- *Estimated compute:* -5% params, -10% inference FLOPs
- *Predicted gap at B:* -0.0200
- **Outcome:** cand_026: rejected; latest gap +0.0798 at B — architecture_worse (architecture): started +0.1143 behind and stopped catching up (+0.0798): the structure (or its transplant) is not recovering

**Proposal 4** (modify)
- add a skip connection block_4 -> block_6 (starts with zero weight)
- add a skip connection block_10 -> block_12 (starts with zero weight)
- add a skip connection block_17 -> block_19 (starts with zero weight)
- *Reasoning:* Introducing skip connections across multiple blocks can enhance gradient flow and help the model learn more effectively, especially in deeper architectures.
- *Expected benefit:* Adding skip connections can improve gradient flow through the network, potentially leading to faster convergence and better performance by allowing the model to learn more effectively from earlier layers.
- *Risks:* If the skip connections are not designed properly, they may lead to instability or overfitting. The model may also become more complex to train and tune.
- *Estimated compute:* 0% params, +5% inference FLOPs
- *Predicted gap at B:* -0.0100
- **Outcome:** cand_027: rejected; latest gap +0.0000 at C — no_effect (architecture): started level (-0.0000) and stayed level (+0.0000): the new structure was not used enough to matter in this many tokens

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
| Novelty | 0.283 vs original (mechanisms 0.059, topology 0.5067; structural, before training) |
| Lineage depth | 1 generations, 1 accumulated changes |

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
| Novelty | 0.240 vs original (mechanisms 0.1519, topology 0.3284; structural, before training) |
| Lineage depth | 2 generations, 3 accumulated changes |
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

#### cand_016

![architecture of cand_016](charts/arch_cand_016.svg)

**Changes the architect made:**

- change the residual width of block_2, block_27 to 1280

**Exact structural difference from the parent:**

- block_2: hidden_dim 1024 -> 1280
- block_27: hidden_dim 1024 -> 1280

| | |
|---|---|
| Parent | cand_003 |
| Status | rejected — gap at B +0.0006 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 643,240,960 (+7.9% vs original) |
| Inference FLOPs/token | 1.404 G (+1.9% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 27,247 tokens/s |
| Cost | $0.138 |
| Why | no_effect (architecture): started level (-0.0001) and stayed level (+0.0006): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 135,227 inference tokens/s, 4.5 GB peak |
| Novelty | 0.362 vs original (mechanisms 0.0903, topology 0.6341; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original -0.0206; vs unchanged model on the lineage's compute +0.0031 (+0.13%); inference FLOPs +7.2% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3755 | 2.3755 | -0.0001 | — | — |
| B: after short healing | 2.3784 | 2.3778 | +0.0006 | +0.0006 | -0.0206 |
| C: after extended training | not reached | | | | |

#### cand_017

![architecture of cand_017](charts/arch_cand_017.svg)

**Changes the architect made:**

- add a parallel mlp branch block_2a from block_2 into block_3, MLP 1536 (starts with zero weight)

**Exact structural difference from the parent:**

- added block block_2a: mlp, hidden 1024, MLP 1536
- inputs of block_3: block_2 -> block_2+block_2a (weighted)

| | |
|---|---|
| Parent | cand_003 |
| Status | rejected — gap at B +0.0001 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 634,852,354 (+6.5% vs original) |
| Inference FLOPs/token | 1.387 G (+0.7% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 27,177 tokens/s |
| Cost | $0.145 |
| Why | no_effect (architecture): started level (+0.0001) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 136,756 inference tokens/s, 4.6 GB peak |
| Novelty | 0.289 vs original (mechanisms 0.0719, topology 0.5067; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original -0.0211; vs unchanged model on the lineage's compute +0.0025 (+0.11%); inference FLOPs +5.9% vs original |
| Mechanism activity | merge:block_3:block_2a=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3756 | 2.3755 | +0.0001 | — | — |
| B: after short healing | 2.3778 | 2.3778 | +0.0001 | +0.0001 | -0.0211 |
| C: after extended training | not reached | | | | |

#### cand_018

![architecture of cand_018](charts/arch_cand_018.svg)

**Changes the architect made:**

- run block_27 up to 2 times (shared weights, adaptive halting)

**Exact structural difference from the parent:**

- new loop over block_27 x2 (shared weights)

| | |
|---|---|
| Parent | cand_003 |
| Status | rejected — gap at C +0.0386 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 630,133,761 (+5.7% vs original) |
| Inference FLOPs/token | 1.413 G (+2.6% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 26,012 tokens/s |
| Cost | $0.608 |
| Why | healing_incomplete (healing): weight transplant cost +10.8970; 100% recovered and still closing (+0.0386 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 128,601 inference tokens/s, 4.6 GB peak |
| Healing check | transplant cost +10.8970 at A, recovered to +1.4669 at B: extended to C before judging the architecture |
| Novelty | 0.406 vs original (mechanisms 0.2674, topology 0.5455; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original +0.0138; vs unchanged model on the lineage's compute +0.0386 (+1.63%); inference FLOPs +7.9% vs original |
| Mechanism activity | loop:block_27=1.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 13.2725 | 2.3755 | +10.8970 | — | — |
| B: after short healing | 3.8446 | 2.3778 | +1.4669 | +1.4669 | +1.4457 |
| C: after extended training | 2.4127 | 2.3742 | +0.0386 | +0.0386 | +0.0138 |

#### cand_019

![architecture of cand_019](charts/arch_cand_019.svg)

**Changes the architect made:**

- make block_2 reuse the weights of block_27

**Exact structural difference from the parent:**

- block_2: share_with None -> block_27

| | |
|---|---|
| Parent | cand_003 |
| Status | rejected — gap at C +1.9714 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 614,401,792 (+3.1% vs original) |
| Inference FLOPs/token | 1.378 G (+0.0% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 27,316 tokens/s |
| Cost | $0.502 |
| Why | healing_incomplete (healing): weight transplant cost +16.2753; 88% recovered and still closing (+1.9714 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 137,229 inference tokens/s, 4.5 GB peak |
| Healing check | transplant cost +16.2753 at A, recovered to +4.8428 at B: extended to C before judging the architecture |
| Novelty | 0.347 vs original (mechanisms 0.0938, topology 0.6; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original +1.9467; vs unchanged model on the lineage's compute +1.9716 (+83.05%); inference FLOPs +5.2% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 18.6509 | 2.3755 | +16.2753 | — | — |
| B: after short healing | 7.2205 | 2.3778 | +4.8428 | +4.8428 | +4.8216 |
| C: after extended training | 4.3456 | 2.3742 | +1.9714 | +1.9714 | +1.9467 |

#### cand_022

![architecture of cand_022](charts/arch_cand_022.svg)

**Changes the architect made:**

- set MLP widths: block_12 -> 2560, block_13 -> 2560, block_14 -> 2560, block_15 -> 4096

**Exact structural difference from the parent:**

- block_12: intermediate_dim 3072 -> 2560
- block_13: intermediate_dim 3072 -> 2560
- block_14: intermediate_dim 3072 -> 2560
- block_15: intermediate_dim 3072 -> 4096

| | |
|---|---|
| Parent | cand_002 |
| Status | rejected — gap at B +0.0144 (threshold 0.0038) |
| Weight migration | approximate |
| Parameters | 594,477,057 (-0.3% vs original) |
| Inference FLOPs/token | 1.446 G (-0.4% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 25,562 tokens/s |
| Cost | $0.135 |
| Why | architecture_worse (architecture): started +0.0197 behind and stopped catching up (+0.0144): the structure (or its transplant) is not recovering |
| Measured on GPU | 125,312 inference tokens/s, 4.6 GB peak |
| Novelty | 0.243 vs original (mechanisms 0.1574, topology 0.3284; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original +0.0300; vs unchanged model on the lineage's compute +0.0454 (+1.90%); inference FLOPs +10.4% vs original |
| Mechanism activity | loop:block_12=0.31, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4437 | 2.4240 | +0.0197 | — | — |
| B: after short healing | 2.4290 | 2.4146 | +0.0144 | +0.0144 | +0.0300 |
| C: after extended training | not reached | | | | |

#### cand_024

![architecture of cand_024](charts/arch_cand_024.svg)

**Changes the architect made:**

- replace the whole graph with a new architecture

**Exact structural difference from the parent:**

- block_2: type transformer -> mlp, intermediate_dim 2560 -> 2048
- block_5: type transformer -> mlp, intermediate_dim 3072 -> 2048
- block_9: type transformer -> mlp, intermediate_dim 3072 -> 2048
- block_12: type transformer -> mlp, intermediate_dim 3584 -> 2048
- block_15: type transformer -> mlp, intermediate_dim 3584 -> 2048
- block_18: type transformer -> mlp, intermediate_dim 3072 -> 2048
- block_21: type transformer -> mlp, intermediate_dim 3072 -> 2048
- block_24: type transformer -> mlp, intermediate_dim 2560 -> 2048
- block_27: type transformer -> mlp, intermediate_dim 2560 -> 2048
- new loop over block_12 x2 (shared weights, input re-injected)

| | |
|---|---|
| Parent | cand_000 |
| Status | rejected — gap at C +0.3990 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 512,677,634 (-14.0% vs original) |
| Inference FLOPs/token | 1.118 G (-14.7% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 34,868 tokens/s |
| Cost | $0.434 |
| Why | healing_incomplete (healing): weight transplant cost +1.7170; 77% recovered and still closing (+0.3990 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 189,124 inference tokens/s, 4.1 GB peak |
| Healing check | transplant cost +1.7170 at A, recovered to +0.5774 at B: extended to C before judging the architecture |
| Novelty | 0.630 vs original (mechanisms 0.3211, topology 0.9384; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original +0.4467; vs unchanged model on the lineage's compute +0.4706 (+19.82%); inference FLOPs -14.7% vs original |
| Mechanism activity | loop:block_12=1.00, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 4.1965 | 2.4795 | +1.7170 | — | — |
| B: after short healing | 3.0479 | 2.4705 | +0.5774 | +0.5760 | +0.6489 |
| C: after extended training | 2.8457 | 2.4467 | +0.3990 | +0.3948 | +0.4467 |

#### cand_025

![architecture of cand_025](charts/arch_cand_025.svg)

**Changes the architect made:**

- add a parallel mlp branch block_4a from block_4 into block_5, MLP 2048 (starts with zero weight)
- add a parallel mlp branch block_10a from block_10 into block_11, MLP 2048 (starts with zero weight)
- add a parallel mlp branch block_17a from block_17 into block_18, MLP 2048 (starts with zero weight)

**Exact structural difference from the parent:**

- added block block_4a: mlp, hidden 1024, MLP 2048
- added block block_10a: mlp, hidden 1024, MLP 2048
- added block block_17a: mlp, hidden 1024, MLP 2048
- inputs of block_5: block_4 -> block_4+block_4a (weighted)
- inputs of block_11: block_10 -> block_10+block_10a (weighted)
- inputs of block_18: block_17 -> block_17+block_17a (weighted)

| | |
|---|---|
| Parent | cand_000 |
| Status | rejected — gap at C +0.0002 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 614,927,366 (+3.2% vs original) |
| Inference FLOPs/token | 1.347 G (+2.9% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 27,283 tokens/s |
| Cost | $0.515 |
| Why | no_effect (architecture): started level (-0.0000) and stayed level (+0.0002): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 133,239 inference tokens/s, 4.8 GB peak |
| Novelty | 0.415 vs original (mechanisms 0.0223, topology 0.8085; active mechanisms only) |
| Lineage depth | 2 generations, 4 accumulated changes |
| Cumulative | vs original +0.0480; vs unchanged model on the lineage's compute +0.0713 (+3.00%); inference FLOPs +2.9% vs original |
| Mechanism activity | merge:block_11:block_10a=0.00, merge:block_18:block_17a=0.00, merge:block_5:block_4a=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4795 | 2.4795 | -0.0000 | — | — |
| B: after short healing | 2.4705 | 2.4705 | -0.0000 | +0.0001 | +0.0716 |
| C: after extended training | 2.4469 | 2.4467 | +0.0002 | +0.0003 | +0.0480 |

#### cand_026

![architecture of cand_026](charts/arch_cand_026.svg)

**Changes the architect made:**

- set the MLP of block_10 to 2560 neurons
- set the MLP of block_11 to 2560 neurons
- set the MLP of block_12 to 2560 neurons
- set the MLP of block_13 to 2560 neurons
- set the MLP of block_14 to 2560 neurons
- set the MLP of block_15 to 2560 neurons
- set the MLP of block_16 to 2560 neurons
- set the MLP of block_17 to 2560 neurons

**Exact structural difference from the parent:**

- block_10: intermediate_dim 3584 -> 2560
- block_11: intermediate_dim 3584 -> 2560
- block_12: intermediate_dim 3584 -> 2560
- block_13: intermediate_dim 3584 -> 2560
- block_14: intermediate_dim 3584 -> 2560
- block_15: intermediate_dim 3584 -> 2560
- block_16: intermediate_dim 3584 -> 2560
- block_17: intermediate_dim 3584 -> 2560

| | |
|---|---|
| Parent | cand_000 |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 570,884,096 (-4.2% vs original) |
| Inference FLOPs/token | 1.259 G (-3.8% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 28,546 tokens/s |
| Cost | $0.157 |
| Why | architecture_worse (architecture): started +0.1143 behind and stopped catching up (+0.0798): the structure (or its transplant) is not recovering |
| Measured on GPU | 144,109 inference tokens/s, 4.4 GB peak |
| Novelty | 0.411 vs original (mechanisms 0.0127, topology 0.8085; active mechanisms only) |
| Lineage depth | 2 generations, 9 accumulated changes |
| Cumulative | vs original +0.1513; vs unchanged model on the lineage's compute +0.1661 (+6.97%); inference FLOPs -3.8% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5938 | 2.4795 | +0.1143 | — | — |
| B: after short healing | 2.5503 | 2.4705 | +0.0798 | +0.0794 | +0.1513 |
| C: after extended training | not reached | | | | |

#### cand_027

![architecture of cand_027](charts/arch_cand_027.svg)

**Changes the architect made:**

- add a skip connection block_4 -> block_6 (starts with zero weight)
- add a skip connection block_10 -> block_12 (starts with zero weight)
- add a skip connection block_17 -> block_19 (starts with zero weight)

**Exact structural difference from the parent:**

- inputs of block_6: block_5 -> block_5+block_4 (weighted)
- inputs of block_12: block_11 -> block_11+block_10 (weighted)
- inputs of block_19: block_18 -> block_18+block_17 (weighted)

| | |
|---|---|
| Parent | cand_000 |
| Status | rejected — gap at C +0.0000 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 596,049,926 (+0.0% vs original) |
| Inference FLOPs/token | 1.309 G (+0.0% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 28,073 tokens/s |
| Cost | $0.536 |
| Why | no_effect (architecture): started level (-0.0000) and stayed level (+0.0000): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 141,127 inference tokens/s, 4.6 GB peak |
| Novelty | 0.413 vs original (mechanisms 0.0175, topology 0.8085; active mechanisms only) |
| Lineage depth | 2 generations, 4 accumulated changes |
| Cumulative | vs original +0.0478; vs unchanged model on the lineage's compute +0.0709 (+2.98%); inference FLOPs +0.0% vs original |
| Mechanism activity | merge:block_6:block_4=0.00, merge:block_12:block_10=0.00, merge:block_19:block_17=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4795 | 2.4795 | -0.0000 | — | — |
| B: after short healing | 2.4705 | 2.4705 | +0.0000 | +0.0000 | +0.0716 |
| C: after extended training | 2.4467 | 2.4467 | +0.0000 | +0.0000 | +0.0478 |

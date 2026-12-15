# What the architect did

Generated 2026-12-14 20:11 from the experiment archive. Screening threshold 0.0038; gap = candidate loss − control loss (negative is better).

Spent $53.44 of $150.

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

- **Validated winners:** cand_061, cand_078
- **Winner candidates (not yet validated):** cand_037
- **Exploratory parents (unconventional, still viable):** cand_016, cand_018, cand_029, cand_034, cand_044, cand_047, cand_054, cand_056, cand_057, cand_070, cand_071, cand_072, cand_073, cand_082, cand_083, cand_085
- **Pareto frontier** (gap, FLOPs, novelty): cand_037, cand_040, cand_041, cand_043, cand_053, cand_061, cand_078

## Candidates

Gap = vs its own control; *cumulative* = vs the original Qwen3 and vs the unchanged model trained on the lineage's whole compute. Targets: ≥5% lower loss at matched compute, or ≥20% less inference compute at comparable quality (research targets, not acceptance thresholds).

| Candidate | Changes | Mechanisms (active) | Novelty | Depth | FLOPs vs parent | Gap B | Gap C | Cumulative vs original | Cumulative vs baseline (matched compute) | Targets met | Role |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cand_000 | set MLP widths: block_0 -> 2560, block_1 -> 2560, block_10 -> 3584, block_11 -> 3584, block_12 -> 3584, block_13 -> 3584, block_14 -> 3584, block_15 -> 3584, block_16 -> 3584, block_17 -> 3584, block_2 -> 2560, block_24 -> 2560, block_25 -> 2560, block_26 -> 2560, block_27 -> 2560, block_3 -> 2560 | — | 0.41 | 1 | 100.0% | +0.0931 | — | — | — | — | — |
| cand_001 | insert a new transformer block block_13b after block_13 (starts as identity) | — | 0.02 | 1 | 102.7% | +0.0002 | +0.0001 | — | — | — | — |
| cand_002 | run block_12 -> block_13 -> block_14 -> block_15 up to 2 times (shared weights, re-injecting the loop input) | recurrence | 0.24 | 1 | 110.9% | +0.0376 | — | — | — | — | — |
| cand_003 | change the residual width of block_10, block_11, block_12, block_13, block_14, block_15, block_16, block_17 to 1280 | heterogeneous widths | 0.28 | 1 | 105.2% | +0.0002 | +0.0003 | — | — | — | — |
| cand_004 | remove block block_13b; add a parallel mlp-only branch block_13a from block_13 into block_14, MLP 1536 (starts with zero weight) | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_005 | set the MLP of block_13 to 3072 neurons; set the MLP of block_14 to 3072 neurons | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_006 | add a parallel mlp-only branch block_17a from block_17 into block_18, MLP 1536 (starts with zero weight); add a parallel mlp-only branch block_18a from block_18 into block_19, MLP 1536 (starts with zero weight) | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_007 | change the residual width of block_17, block_18, block_19 to 1280 | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_008 | remove block block_15; add a parallel mlp-only branch block_15a from block_14 into block_15, MLP 1536 (starts with zero weight) | — | — | — | 100.0% | — | — | — | — | — | — |
| cand_009 | set the MLP of block_12 to 2560 neurons; set the MLP of block_13 to 2560 neurons | recurrence | 0.23 | 2 | 99.1% | +0.0102 | — | +0.0259 | +1.73% | — | rejected |
| cand_010 | set MLP widths: block_0 -> 2560, block_1 -> 2560, block_10 -> 3584, block_11 -> 3584, block_12 -> 3584, block_13 -> 3584, block_14 -> 3584, block_15 -> 3584, block_16 -> 3584, block_17 -> 3584, block_2 -> 2560, block_24 -> 2560, block_25 -> 2560, block_26 -> 2560, block_27 -> 2560, block_3 -> 2560 | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_011 | insert a new transformer block block_13b after block_13 (starts as identity) | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_012 | run block_12 -> block_13 -> block_14 -> block_15 up to 2 times (shared weights, re-injecting the loop input) | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_013 | change the residual width of block_10, block_11, block_12, block_13, block_14, block_15, block_16, block_17 to 1280 | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_014 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes) | recurrence, adaptive halting | 0.28 | 2 | 109.8% | +0.0565 | — | +0.0721 | +3.68% | — | rejected |
| cand_015 | run block_20 -> block_21 up to 3 times (shared weights, re-injecting the loop input, adaptive halting) | recurrence, adaptive halting | 0.25 | 1 | 110.9% | +0.1653 | — | +0.1527 | +6.94% | — | — |
| cand_016 | change the residual width of block_2, block_27 to 1280 | heterogeneous widths | 0.36 | 2 | 101.9% | +0.0006 | — | -0.0206 | +0.13% | — | exploratory_parent |
| cand_017 | add a parallel mlp branch block_2a from block_2 into block_3, MLP 1536 (starts with zero weight) | heterogeneous widths | 0.29 | 2 | 100.7% | +0.0001 | — | -0.0211 | +0.11% | — | rejected |
| cand_018 | run block_27 up to 2 times (shared weights, adaptive halting) | recurrence, adaptive halting, heterogeneous widths | 0.39 | 2 | 102.6% | +1.4669 | +0.0386 | +0.0138 | +1.63% | — | exploratory_parent |
| cand_019 | make block_2 reuse the weights of block_27 | weight sharing, heterogeneous widths | 0.34 | 2 | 100.0% | +4.8428 | +1.9714 | +1.9467 | +83.05% | — | rejected |
| cand_020 | make block_12 reuse the weights of block_13; make block_13 reuse the weights of block_14; make block_14 reuse the weights of block_15 | recurrence | 0.24 | 2 | 100.0% | — | — | — | — | — | — |
| cand_021 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes) | recurrence | 0.24 | 2 | 100.0% | — | — | — | — | — | — |
| cand_022 | set MLP widths: block_12 -> 2560, block_13 -> 2560, block_14 -> 2560, block_15 -> 4096 | recurrence | 0.23 | 2 | 99.6% | +0.0144 | — | +0.0300 | +1.90% | — | rejected |
| cand_023 | add a parallel mlp branch block_15a from block_15 into block_15, MLP 1536 (starts with zero weight) | recurrence | 0.24 | 2 | 100.0% | — | — | — | — | — | — |
| cand_024 | replace the whole graph with a new architecture | recurrence, adaptive halting, MLP-only blocks | 0.61 | 2 | 85.3% | +0.5774 | +0.3990 | +0.4467 | +19.82% | — | rejected |
| cand_025 | add a parallel mlp branch block_4a from block_4 into block_5, MLP 2048 (starts with zero weight); add a parallel mlp branch block_10a from block_10 into block_11, MLP 2048 (starts with zero weight); add a parallel mlp branch block_17a from block_17 into block_18, MLP 2048 (starts with zero weight) | — | 0.41 | 2 | 102.9% | -0.0000 | +0.0002 | +0.0480 | +3.00% | — | rejected |
| cand_026 | set the MLP of block_10 to 2560 neurons; set the MLP of block_11 to 2560 neurons; set the MLP of block_12 to 2560 neurons; set the MLP of block_13 to 2560 neurons; set the MLP of block_14 to 2560 neurons; set the MLP of block_15 to 2560 neurons; set the MLP of block_16 to 2560 neurons; set the MLP of block_17 to 2560 neurons | — | 0.41 | 2 | 96.2% | +0.0798 | — | +0.1513 | +6.97% | — | rejected |
| cand_027 | add a skip connection block_4 -> block_6 (starts with zero weight); add a skip connection block_10 -> block_12 (starts with zero weight); add a skip connection block_17 -> block_19 (starts with zero weight) | — | 0.41 | 2 | 100.0% | +0.0000 | +0.0000 | +0.0478 | +2.98% | — | rejected |
| cand_028 | make block_13b reuse the weights of block_13 | weight sharing | 0.08 | 2 | 100.0% | +0.0205 | +0.0026 | -0.0148 | +0.43% | — | rejected |
| cand_029 | insert a new mlp block block_13a after block_13 (starts as identity) | — | 0.30 | 2 | 100.7% | +0.0004 | — | -0.0212 | +0.09% | — | exploratory_parent |
| cand_030 | run block_13 -> block_14 up to 2 times (shared weights, re-injecting the loop input, adaptive halting) | — | 0.02 | 2 | 100.0% | — | — | — | — | — | — |
| cand_031 | replace the whole graph with a new architecture | recurrence, adaptive halting | 0.42 | 2 | 104.8% | +0.1153 | — | +0.0937 | +4.93% | — | rejected |
| cand_032 | replace the whole graph with a new architecture | branching/skips, learned merges, MLP-only blocks, heterogeneous widths | 0.37 | 3 | 100.0% | — | — | — | — | — | — |
| cand_033 | add a parallel mlp branch block_2b from block_2 into block_3, MLP 1536 (starts with zero weight); add a parallel mlp branch block_2c from block_2 into block_3, MLP 1536 (starts with zero weight) | heterogeneous widths | 0.29 | 3 | 101.4% | -0.0002 | — | -0.0209 | +0.13% | — | rejected |
| cand_034 | run block_10 -> block_11 -> block_12 up to 3 times (shared weights, re-injecting the loop input) | recurrence, heterogeneous widths | 0.35 | 3 | 118.8% | +0.1042 | +0.0480 | +0.0232 | +2.03% | — | exploratory_parent |
| cand_035 | graft block_10, block_11, block_12 from cand_003 | branching/skips, learned merges, MLP-only blocks, heterogeneous widths | 0.37 | 3 | 100.0% | — | — | — | — | — | — |
| cand_036 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes) | recurrence, adaptive halting | 0.29 | 3 | 109.5% | +0.0507 | — | +0.0703 | +3.71% | — | rejected |
| cand_037 | remove block block_13b; add a parallel mlp branch block_13a from block_13 into block_14, MLP 1536 (starts with zero weight) | — | 0.01 | 2 | 98.1% | +0.0000 | -0.0076 | -0.0250 | +0.00% | — | winner_candidate |
| cand_038 | insert block_12a, a copy of block_12, right after it; set the MLP of block_12 to 1536 neurons | recurrence | 0.25 | 3 | 103.6% | +0.0360 | +0.0128 | +0.0134 | +1.59% | — | rejected |
| cand_039 | add a skip connection block_10 -> block_12 (starts with zero weight) | recurrence | 0.23 | 3 | 100.0% | -0.0001 | -0.0006 | -0.0000 | +1.02% | — | rejected |
| cand_040 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes) | recurrence, adaptive halting, MLP-only blocks | 0.62 | 3 | 101.1% | +0.0147 | — | +0.4542 | +20.09% | — | rejected |
| cand_041 | set the MLP of block_12 to 2048 neurons; remove block block_12; insert a new attention block block_12a after block_11 (starts as identity) | attention-only blocks, MLP-only blocks | 0.53 | 3 | 99.2% | +0.0232 | — | +0.4628 | +20.45% | — | rejected |
| cand_042 | set MLP widths: block_15 -> 2048, block_18 -> 2048, block_2 -> 2048, block_21 -> 2048, block_24 -> 2048, block_27 -> 2048, block_5 -> 2048, block_9 -> 2048 | recurrence, adaptive halting, MLP-only blocks | 0.61 | 3 | 100.0% | — | — | — | — | — | — |
| cand_043 | add a skip connection block_10 -> block_12 (starts with zero weight) | recurrence, adaptive halting, MLP-only blocks | 0.61 | 3 | 100.0% | -0.0000 | -0.0003 | +0.3897 | +17.47% | — | rejected |
| cand_044 | change the residual width of block_18, block_19 to 1280 | heterogeneous widths | 0.32 | 2 | 101.4% | +0.0015 | +0.0016 | -0.0232 | +0.07% | — | exploratory_parent |
| cand_045 | make block_12 reuse the weights of block_13; make block_13 reuse the weights of block_14; make block_14 reuse the weights of block_15 | recurrence, weight sharing | 0.28 | 2 | 100.0% | +0.5544 | +0.1958 | +0.1896 | +8.99% | — | rejected |
| cand_046 | self-feedback on block_15: new mlp block block_15a, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero) | recurrence | 0.23 | 2 | 106.2% | +0.0000 | -0.0002 | -0.0064 | +0.74% | — | rejected |
| cand_047 | run block_13 -> block_13b -> block_14 up to 2 times (shared weights, re-injecting the loop input, adaptive halting) | recurrence, adaptive halting | 0.24 | 2 | 108.0% | +0.0260 | +0.0046 | -0.0128 | +0.51% | — | exploratory_parent |
| cand_048 | add a parallel mlp branch block_17a from block_17 into block_18, MLP 1536 (starts with zero weight); add a parallel mlp branch block_18a from block_18 into block_19, MLP 1536 (starts with zero weight) | heterogeneous widths | 0.29 | 2 | 101.7% | +0.0001 | +0.0001 | -0.0246 | +0.01% | — | rejected |
| cand_049 | remove block block_15; add a parallel mlp branch block_15a from block_14 into block_16, MLP 1536 (starts with zero weight) | recurrence | 0.22 | 2 | 95.7% | +0.0583 | — | +0.0740 | +3.74% | — | rejected |
| cand_050 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes) | recurrence, adaptive halting | 0.30 | 4 | 110.9% | +0.0350 | — | +0.0503 | +3.16% | — | rejected |
| cand_051 | self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero) | recurrence | 0.25 | 4 | 104.8% | -0.0007 | +0.0013 | +0.0047 | +1.22% | — | rejected |
| cand_052 | add a parallel mlp branch block_13a from block_13 into block_14, MLP 1536 (starts with zero weight) | attention-only blocks, MLP-only blocks | 0.53 | 4 | 100.9% | -0.0001 | +0.0000 | +0.4004 | +17.93% | — | rejected |
| cand_053 | self-feedback on block_15: new mlp block block_15a, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero) | attention-only blocks, MLP-only blocks | 0.53 | 4 | 102.0% | -0.0001 | -0.0007 | +0.3997 | +17.89% | — | rejected |
| cand_054 | run block_13 -> block_14 up to 2 times (shared weights, re-injecting the loop input) | recurrence, attention-only blocks, MLP-only blocks | 0.58 | 4 | 107.0% | +0.0149 | +0.0041 | +0.4045 | +18.09% | — | exploratory_parent |
| cand_055 | change the residual width of block_12, block_13, block_14 to 1280; set the MLP of block_12 to 1536 neurons; set the MLP of block_13 to 2048 neurons; set the MLP of block_14 to 1536 neurons; change the residual width of block_15, block_16, block_17 to 1280; set the MLP of block_15 to 1536 neurons; set the MLP of block_16 to 2048 neurons; set the MLP of block_17 to 1536 neurons | heterogeneous widths | 0.26 | 1 | 99.4% | +0.1089 | — | +0.0964 | +4.56% | — | rejected |
| cand_056 | run block_12 up to 2 times (shared weights, adaptive halting) | recurrence, adaptive halting | 0.17 | 1 | 102.7% | +0.0239 | +0.0118 | -0.0119 | +0.50% | — | exploratory_parent |
| cand_057 | self-feedback on block_15: new mlp block block_15_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero) | MLP-only blocks, heterogeneous widths | 0.34 | 2 | 103.3% | -0.0003 | — | +0.0853 | +4.20% | — | exploratory_parent |
| cand_058 | add a skip connection block_10 -> block_12 (starts with zero weight) | heterogeneous widths | 0.26 | 2 | 100.2% | -0.0002 | — | +0.0853 | +4.20% | — | rejected |
| cand_059 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 2 passes) | heterogeneous widths | 0.26 | 2 | 100.0% | — | — | — | — | — | — |
| cand_060 | replace the whole graph with a new architecture | heterogeneous widths | 0.26 | 2 | 100.0% | — | — | — | — | — | — |
| cand_061 | remove the loop starting at block_12; add a skip connection block_10 -> block_12 (starts with zero weight) | — | 0.00 | 2 | 97.3% | -0.0059 | -0.0071 | -0.0239 | +0.05% | — | validated_winner |
| cand_062 | set the MLP of block_12 to 4096 neurons | recurrence, adaptive halting | 0.18 | 2 | 100.9% | +0.0001 | — | -0.0106 | +0.54% | — | rejected |
| cand_063 | replace the whole graph with a new architecture | recurrence, adaptive halting | 0.17 | 2 | 100.0% | — | — | — | — | — | — |
| cand_064 | change the residual width of block_12, block_13, block_14 to 1024 | recurrence, adaptive halting | 0.17 | 2 | 100.0% | — | — | — | — | — | — |
| cand_065 | add a skip connection block_10 -> block_12 (starts with zero weight); add a skip connection block_14 -> block_16 (starts with zero weight); add a skip connection block_18 -> block_20 (starts with zero weight); remove block block_24; remove block block_26; remove block block_27 | — | 0.06 | 1 | 91.8% | +0.5621 | +0.3875 | +0.3638 | +16.27% | — | rejected |
| cand_066 | add a skip connection block_8 -> block_10 (starts with zero weight); add a skip connection block_12 -> block_14 (starts with zero weight); add a skip connection block_16 -> block_18 (starts with zero weight) | — | 0.00 | 1 | 100.0% | +0.0000 | — | -0.0125 | +0.00% | — | rejected |
| cand_067 | replace the whole graph with a new architecture | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_068 | graft block_0, block_1, block_2, block_3, block_4, block_5, block_6, block_7, block_8, block_9, block_10, block_11, block_12, block_13, block_14, block_15, block_16, block_17, block_18, block_19, block_20, block_21, block_22, block_23, block_24, block_25, block_26, block_27 from cand_061 | — | 0.00 | 1 | 100.0% | — | — | — | — | — | — |
| cand_069 | self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero) | — | 0.01 | 1 | 103.4% | +0.0000 | — | -0.0125 | +0.00% | — | rejected |
| cand_070 | insert a new mlp block block_10a after block_10 (starts as identity) | — | 0.25 | 1 | 100.7% | -0.0001 | — | -0.0126 | -0.00% | — | exploratory_parent |
| cand_071 | run block_14 up to 2 times (shared weights, adaptive halting) | recurrence, adaptive halting | 0.17 | 1 | 102.7% | +0.0209 | +0.0104 | -0.0133 | +0.45% | — | exploratory_parent |
| cand_072 | set the MLP of block_12 to 4096 neurons; set the MLP of block_13 to 2048 neurons; insert a new attention block block_12a after block_12 (starts as identity) | attention-only blocks, heterogeneous widths | 0.28 | 3 | 103.0% | +0.0007 | — | +0.0802 | +4.09% | — | exploratory_parent |
| cand_073 | run block_16 up to 2 times (shared weights, re-injecting the loop input) | recurrence, heterogeneous widths | 0.29 | 3 | 102.7% | +0.0245 | +0.0094 | +0.0678 | +3.87% | — | exploratory_parent |
| cand_074 | self-feedback on block_15: new mlp block block_15_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero) | heterogeneous widths | 0.26 | 3 | 103.3% | +0.0001 | — | +0.0795 | +4.06% | — | rejected |
| cand_075 | replace the whole graph with a new architecture | branching/skips, learned merges, heterogeneous widths | 0.29 | 3 | 100.0% | — | — | — | — | — | — |
| cand_076 | self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero) | heterogeneous widths | 0.26 | 3 | 103.3% | +0.0001 | — | +0.0795 | +4.06% | — | rejected |
| cand_077 | add a parallel mlp branch block_10a from block_10 into block_12, width 1024, MLP 1536 (starts with zero weight) | heterogeneous widths | 0.26 | 3 | 100.9% | +0.0001 | — | +0.0795 | +4.06% | — | rejected |
| cand_078 | remove the loop starting at block_14; self-feedback on block_14: new mlp block block_14_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero) | MLP-only blocks | 0.14 | 2 | 100.7% | -0.0063 | +0.0012 | -0.0242 | +0.03% | — | validated_winner |
| cand_079 | add a parallel mlp branch block_12a from block_12 into block_13, width 1024, MLP 1536 (starts with zero weight) | recurrence, adaptive halting | 0.18 | 2 | 100.7% | -0.0001 | — | -0.0119 | +0.48% | — | rejected |
| cand_080 | set the MLP of block_27 to 2048 neurons; change the residual width of block_12 to 1536 | recurrence, adaptive halting, heterogeneous widths | 0.28 | 2 | 101.2% | +0.0282 | — | +0.0164 | +1.67% | — | rejected |
| cand_081 | replace the whole graph with a new architecture | MLP-only blocks, heterogeneous widths | 0.41 | 2 | 111.0% | +0.2030 | — | +0.1912 | +9.04% | — | rejected |
| cand_082 | self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero) | MLP-only blocks, heterogeneous widths | 0.34 | 4 | 103.3% | -0.0000 | — | +0.0746 | +3.95% | — | exploratory_parent |
| cand_083 | run block_12 up to 2 times (shared weights, adaptive halting) | recurrence, adaptive halting, heterogeneous widths | 0.35 | 4 | 102.4% | +0.0163 | — | +0.0910 | +4.64% | — | exploratory_parent |
| cand_084 | make block_13 reuse the weights of block_12 | branching/skips, learned merges, MLP-only blocks, heterogeneous widths | 0.32 | 4 | 100.0% | — | — | — | — | — | — |
| cand_085 | self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero); run block_12 up to 2 times (shared weights, adaptive halting) | recurrence, adaptive halting, MLP-only blocks, heterogeneous widths | 0.43 | 4 | 109.0% | +0.0148 | — | +0.0895 | +4.58% | — | exploratory_parent |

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

### Call 9 — parent cand_001 ($0.183, 247 s)

**Observations:** The parent cand_001, which inserted a transformer block after block_13, showed minimal improvement (gap_B +0.0002) but failed to meet the threshold. Many other candidates attempted structural changes like loops, hidden dimension adjustments, and parallel branches but either failed due to invalid specifications, did not improve performance, or suffered from poor knowledge retention. The most promising direction seems to explore unconventional structures with parameter sharing and dynamic computation while ensuring compatibility with the existing architecture.

**Proposal 1** (modify)
- make block_13b reuse the weights of block_13
- *Reasoning:* To reduce redundancy and improve efficiency, we can share weights between block_13 and block_13b, which were inserted sequentially. This could allow the model to leverage the existing knowledge more effectively and reduce parameter count, potentially improving performance.
- *Expected benefit:* Sharing weights between block_13 and block_13b may help reduce parameter redundancy and improve efficiency while preserving the knowledge from the original model.
- *Risks:* If the weights are not compatible due to differences in input-output dimensions, this could disrupt the training process and degrade performance.
- *Estimated compute:* +0% params, +0% inference FLOPs
- *Predicted gap at B:* -0.0001
- **Outcome:** cand_028: rejected; latest gap +0.0026 at C — transplant_damage (weight migration): weight transplant cost +0.0460 at A but healing closed it (+0.0026); the architecture itself is not worse at this scale

**Proposal 2** (modify)
- insert a new mlp block block_13a after block_13 (starts as identity)
- *Reasoning:* Inserting an MLP-only block after block_13 could add a non-attention-based processing step, potentially increasing the model's flexibility. This could help in scenarios where attention is not the optimal mechanism for certain features.
- *Expected benefit:* Adding an MLP-only block may provide an alternative pathway for information processing, increasing the model's flexibility and potentially improving performance.
- *Risks:* If the MLP block does not contribute meaningfully, it could increase parameter count without improvement, possibly leading to overfitting.
- *Estimated compute:* +1.7% params, +2.3% inference FLOPs
- *Predicted gap at B:* -0.0002
- **Outcome:** cand_029: rejected; latest gap +0.0004 at B — no_effect (architecture): started level (+0.0000) and stayed level (+0.0004): the new structure was not used enough to matter in this many tokens

**Proposal 3** (modify)
- run block_13 -> block_14 up to 2 times (shared weights, re-injecting the loop input, adaptive halting)
- *Reasoning:* Adding a loop around a subset of blocks, such as block_13 to block_15, could allow for iterative processing of information. This structure might be useful in scenarios where repeated refinement of intermediate representations is beneficial.
- *Expected benefit:* The loop could enable dynamic and iterative refinement of representations, potentially improving performance on complex tasks with structured dependencies.
- *Risks:* If the loop is not adapted properly or if the parameters are not initialized effectively, it may lead to instability or divergence in training.
- *Estimated compute:* +4% params, +9% inference FLOPs
- *Predicted gap at B:* -0.0003
- **Outcome:** cand_030: rejected_t0 — invalid_spec (pre-check): OpError: operation 0 (add_loop) failed: SpecError: loop chain broken: block_14 must take exactly [block_13] as input

**Proposal 4** (new_graph)
- *Reasoning:* Creating a new graph that incorporates parallel branches and loops, while maintaining the transformer structure, may provide a more efficient and unconventional architecture. This could explore non-standard computation paths that may outperform sequential transformers.
- *Expected benefit:* This new graph introduces a loop with adaptive iterations and an MLP branch, potentially allowing for more flexible and dynamic computation paths. This could lead to better performance on complex tasks with structured dependencies.
- *Risks:* The new graph may require extensive training to adapt and could suffer from instability due to the loop and parallel branches.
- *Estimated compute:* +10% params, +15% inference FLOPs
- *Predicted gap at B:* -0.0004
- **Outcome:** cand_031: rejected; latest gap +0.1153 at B — architecture_worse (architecture): started +0.1910 behind and stopped catching up (+0.1153): the structure (or its transplant) is not recovering

### Call 10 — parent cand_017 ($0.153, 205 s)

**Observations:** The parent candidate cand_017 has a minimal gap at point B, indicating some potential for improvement. However, the overall architecture has not shown significant gains or novel structures that justify further exploration. The failed experiments suggest that structural changes with loops and parallel branches often lead to instability or lack of novelty. The most promising direction is to explore unconventional structures that maintain the integrity of the original model while introducing novel configurations.

**Proposal 1** (new_graph)
- *Reasoning:* Introducing a novel architecture can potentially enhance performance by exploring new configurations. This approach aims to create a structure that is distinct from the standard transformer stack, possibly integrating parallel branches and adaptive loops with careful parameter sharing.
- *Expected benefit:* A novel architecture may offer higher performance by leveraging different configurations and parallelism.
- *Risks:* The new structure may not be effective and could lead to a performance drop if not properly tuned.
- *Estimated compute:* +4% params, +9% inference FLOPs
- *Predicted gap at B:* -0.0100
- *Do the results support the reasoning?:* untested — no numerical evidence was cited; not tested (rejected before training)
- **Outcome:** cand_032: rejected_t0 — not_novel (pre-check): not novel: duplicates cand_017

**Proposal 2** (modify)
- add a parallel mlp branch block_2b from block_2 into block_3, MLP 1536 (starts with zero weight)
- add a parallel mlp branch block_2c from block_2 into block_3, MLP 1536 (starts with zero weight)
- *Reasoning:* Introducing additional parallel branches can enhance the model's capacity to process information in parallel, potentially improving performance without significant changes to the overall structure.
- *Expected benefit:* Adding parallel branches could improve the model's ability to process information in parallel, leading to better performance.
- *Risks:* The additional branches might not be effectively utilized, leading to no improvement or even a degradation in performance.
- *Estimated compute:* +10% params, +15% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Do the results support the reasoning?:* untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B -0.0050, measured -0.0002
- **Outcome:** cand_033: rejected; latest gap -0.0002 at B — no_effect (architecture): started level (-0.0000) and stayed level (-0.0002): the new structure was not used enough to matter in this many tokens

**Proposal 3** (modify)
- run block_10 -> block_11 -> block_12 up to 3 times (shared weights, re-injecting the loop input)
- *Reasoning:* Introducing an adaptive loop at a strategic point can allow the model to process information dynamically, potentially improving efficiency and performance.
- *Expected benefit:* Adaptive loops can enhance the model's ability to handle variable-length sequences and complex tasks more efficiently.
- *Risks:* The loop might not converge or could lead to instability in the model's training process.
- *Estimated compute:* +5% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Do the results support the reasoning?:* untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B -0.0050, measured +0.1042
- **Outcome:** cand_034: rejected; latest gap +0.0480 at C — healing_incomplete (healing): weight transplant cost +0.2312; 79% recovered and still closing (+0.0480 at the last point) - inconclusive, needs longer healing

**Proposal 4** (crossover)
- *Reasoning:* Combining the strengths of different branches can lead to a more robust and effective model by integrating proven components and novel configurations.
- *Expected benefit:* Crossover can integrate successful components from different branches, potentially leading to improved performance and robustness.
- *Risks:* The crossover might result in an unstable or ineffective model if the components do not work well together.
- *Estimated compute:* +5% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Do the results support the reasoning?:* untested — no numerical evidence was cited; not tested (rejected before training)
- **Outcome:** cand_035: rejected_t0 — not_novel (pre-check): not novel: duplicates cand_017

### Call 11 — parent cand_009 ($0.143, 191 s)

**Observations:** The parent model (cand_009) has a loop over blocks 12-15 with fixed iterations, but the loop's relative change per iteration is relatively low (0.31). The blocks within the loop have high gradient norms, suggesting they are actively learning, but their MLP utilization is near 100%, which may indicate saturation. The loop is not adaptive, and the model's parameters and inference FLOPs are already near the upper limit. The recent failed experiments suggest that adding more loops or parallel branches without careful design leads to no improvement or worse performance.

**Proposal 1** (modify)
- make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes)
- *Reasoning:* Given the loop's modest relative change per iteration, increasing its iteration count might allow the model to refine its computations further, especially if the loop is made adaptive. This could allow the model to spend more passes on challenging tokens while keeping the overall computation aligned with the original model.
- *Expected benefit:* Adaptive loops could reduce redundant computation and allow the model to focus more on complex tokens, improving performance without increasing the total parameter count.
- *Risks:* Introducing adaptive loops may increase the training complexity and require additional healing time to recover performance. If the model fails to learn the halting mechanism, the loop could become inefficient.
- *Estimated compute:* +2% params, +10% inference FLOPs
- *Predicted gap at B:* +0.0050
- *Observed:* block_15 loopchg = 0.31 [verified] — Loop change per iteration is relatively low, suggesting potential for refinement; block_12 grad = 2.36 [verified] — High gradient norm indicates active learning in this block; block_12 params = 592904193 [verified] — Total parameters are near the upper limit, so any new mechanism must be efficient
- *Why it should help:* Increasing the number of loop iterations and making the loop adaptive could allow the model to refine its computation for more complex tokens, improving performance.
- *How the operation implements it:* The loop over blocks 12-15 is currently fixed with 2 iterations. Making this loop adaptive allows the model to dynamically decide how many passes are needed per token, which could improve efficiency and performance.
- *Prediction:* gap_B < 0.0038; validates if: The adaptive loop reduces the validation loss gap to the control after healing.; invalidates if: The adaptive loop does not improve the validation loss gap.
- *Do the results support the reasoning?:* no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0507 (predicted < +0.0038); predicted gap at B +0.0050, measured +0.0507
- **Outcome:** cand_036: rejected; latest gap +0.0507 at B — architecture_worse (architecture): started +0.0876 behind and stopped catching up (+0.0507): the structure (or its transplant) is not recovering

**Proposal 2** (modify)
- insert block_12a, a copy of block_12, right after it
- set the MLP of block_12 to 1536 neurons
- *Reasoning:* The loop over blocks 12-15 has near-full MLP utilization (util=1) but low attention contribution, which may indicate that the MLP is overworking. Duplicating the block with a smaller MLP width could allow the model to learn complementary features while reducing redundancy.
- *Expected benefit:* Duplicating the block and reducing the MLP width may allow the model to explore alternative representations, improving overall capacity without overly increasing computation.
- *Risks:* Reducing the MLP width might cause information loss, especially if the new block does not contribute meaningfully. This could degrade performance if the model does not learn to use the duplicated block effectively.
- *Estimated compute:* +2% params, +3% inference FLOPs
- *Predicted gap at B:* +0.0080
- *Observed:* block_12 util = 1 [verified] — MLP utilization is near 100%, indicating potential for optimization; block_12 attn = 0.0949 [verified] — Attention contribution is low, suggesting the block is heavily dependent on MLP; block_12 params = 592904193 [verified] — Total parameters are near the upper limit, so new mechanisms must be efficient
- *Why it should help:* Reducing the MLP width in the block and duplicating it may allow the model to learn complementary features, improving performance without excessive computation.
- *How the operation implements it:* Duplicating the block and reducing the MLP width may allow the model to explore alternative representations, reducing redundant computation and improving overall efficiency.
- *Prediction:* gap_B < 0.0038; validates if: The duplicated block with reduced MLP width improves the validation loss gap to the control after healing.; invalidates if: The duplicated block does not improve the validation loss gap.
- *Do the results support the reasoning?:* no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0360 (predicted < +0.0038); predicted gap at B +0.0080, measured +0.0360
- **Outcome:** cand_038: rejected; latest gap +0.0128 at C — healing_incomplete (healing): weight transplant cost +0.1068; 88% recovered and still closing (+0.0128 at the last point) - inconclusive, needs longer healing

**Proposal 3** (modify)
- add a skip connection block_10 -> block_12 (starts with zero weight)
- *Reasoning:* The model has high gradient norms in blocks 12-15, indicating active learning. Adding a residual connection to an earlier block may allow the model to reuse information more efficiently, reducing redundant computation and improving performance.
- *Expected benefit:* Adding a residual connection may allow the model to reuse information more efficiently, reducing redundant computation and improving performance.
- *Risks:* Adding a residual connection may cause the model to become less effective if the connection is not properly utilized. This could lead to performance degradation if the model fails to learn the new connection.
- *Estimated compute:* +1% params, +2% inference FLOPs
- *Predicted gap at B:* +0.0040
- *Observed:* block_12 grad = 2.36 [verified] — High gradient norm indicates active learning in this block; block_10 util = 0.438 [verified] — Block 10 has lower utilization, suggesting potential for information reuse; block_12 params = 592904193 [verified] — Total parameters are near the upper limit, so new mechanisms must be efficient
- *Why it should help:* Adding a residual connection from block 10 to block 12 may allow the model to reuse information more efficiently, improving performance.
- *How the operation implements it:* Adding a residual connection from block 10 to block 12 may allow the model to reuse information more efficiently, reducing redundant computation and improving overall performance.
- *Prediction:* gap_B < 0.0038; validates if: The residual connection from block 10 to block 12 improves the validation loss gap to the control after healing.; invalidates if: The residual connection does not improve the validation loss gap.
- *Do the results support the reasoning?:* yes — evidence: 3 of 3 cited numbers verified; supported: gap_B = -0.0001 (predicted < +0.0038); predicted gap at B +0.0040, measured -0.0001
- **Outcome:** cand_039: rejected; latest gap -0.0006 at C — no_effect (architecture): started level (+0.0002) and stayed level (-0.0006): the new structure was not used enough to matter in this many tokens

**Proposal 4** (modify)
- make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes)
- *Reasoning:* The loop over blocks 12-15 is currently fixed with 2 iterations. Making this loop adaptive could allow the model to dynamically adjust the number of passes per token, improving efficiency and performance. However, this must be done carefully to avoid increasing compute complexity.
- *Expected benefit:* Making the loop adaptive could improve efficiency by allowing the model to dynamically adjust the number of passes per token, leading to better performance without increasing the total parameter count.
- *Risks:* Making the loop adaptive may increase the training complexity and require additional healing time to recover performance. If the model fails to learn the halting mechanism, the loop could become inefficient.
- *Estimated compute:* +2% params, +10% inference FLOPs
- *Predicted gap at B:* +0.0050
- *Observed:* block_15 loopchg = 0.31 [unchecked] — Loop change per iteration is relatively low, suggesting potential for refinement; block_12 grad = 2.36 [unchecked] — High gradient norm indicates active learning in this block; block_12 params = 592904193 [unchecked] — Total parameters are near the upper limit, so any new mechanism must be efficient
- *Why it should help:* Making the loop adaptive could improve efficiency by allowing the model to dynamically adjust the number of passes per token, leading to better performance.
- *How the operation implements it:* The loop over blocks 12-15 is currently fixed with 2 iterations. Making this loop adaptive allows the model to dynamically decide how many passes are needed per token, which could improve efficiency and performance.
- *Prediction:* gap_B < 0.0038; validates if: The adaptive loop reduces the validation loss gap to the control after healing.; invalidates if: The adaptive loop does not improve the validation loss gap.
- **Outcome:** not recorded (no matching candidate)

### Call 12 — parent cand_024 ($0.136, 181 s)

**Observations:** The parent model (cand_024) has a validation loss gap of +0.3990 at point C, indicating it is not performing well compared to the control. The lessons from previous experiments suggest that adding loops, parallel branches, or modifying hidden dimensions often leads to no effect or worse performance. However, some structures like adaptive loops and shared weights show potential but require longer healing. The telemetry indicates that block_12 has a loopchg of 0.104, suggesting that the loop in block_12 might be impactful if optimized further.

**Proposal 1** (modify)
- make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes)
- *Reasoning:* The loop in block_12 has a relative change of 0.104 per iteration, indicating it may be beneficial to adjust how the loop is handled. By making the loop adaptive, we allow the model to dynamically decide how many passes to take per token, which may reduce redundant computation and improve efficiency.
- *Expected benefit:* Making the loop in block_12 adaptive may improve inference efficiency and reduce the validation loss gap by allowing the model to dynamically determine the optimal number of loop passes per token.
- *Risks:* The change may destabilize the model if the adaptive loop introduces too much variance in token processing, or if the additional complexity prevents the model from converging effectively.
- *Estimated compute:* +10% params, +15% inference FLOPs
- *Predicted gap at B:* +0.3000
- *Observed:* block_12 loopchg = 0.104 [verified] — Indicates the loop in block_12 has a significant impact per iteration.; block_12 gap_C = 0.399 [not found] — High validation loss gap at point C suggests the loop in block_12 may be suboptimal.
- *Why it should help:* The loop in block_12 contributes to the validation loss gap due to fixed iteration counts. Making it adaptive allows the model to dynamically optimize loop passes, potentially improving performance.
- *How the operation implements it:* Implementing adaptive looping on block_12 allows the model to learn the optimal number of passes per token, reducing unnecessary computation and potentially improving convergence.
- *Prediction:* gap_B < 0.0038; validates if: The adaptive loop reduces the validation loss gap after healing.; invalidates if: The validation loss gap increases or remains the same after healing.
- *Do the results support the reasoning?:* no — evidence: 1 of 2 cited numbers verified, 1 not found; refuted: gap_B = +0.0147 (predicted < +0.0038); predicted gap at B +0.3000, measured +0.0147
- **Outcome:** cand_040: rejected; latest gap +0.0147 at B — architecture_worse (architecture): started +0.0269 behind and stopped catching up (+0.0147): the structure (or its transplant) is not recovering

**Proposal 2** (modify)
- set the MLP of block_12 to 2048 neurons
- remove block block_12
- insert a new attention block block_12a after block_11 (starts as identity)
- *Reasoning:* Block_12 has high utilization (util=0.999) and is the only block with a loop, suggesting it is computationally significant. Replacing it with an attention-only block could reduce complexity while maintaining its role in the model's processing.
- *Expected benefit:* Replacing the MLP-only loop block with an attention-only block might reduce computational overhead while maintaining the block's role in the model, potentially improving the validation loss gap.
- *Risks:* The attention-only block may not perform as well as the original MLP block in processing the input, leading to a worse validation loss gap or suboptimal convergence.
- *Estimated compute:* -15% params, -10% inference FLOPs
- *Predicted gap at B:* +0.3500
- *Observed:* block_12 util = 0.999 [verified] — Indicates block_12 is heavily utilized and may be computationally expensive.; block_12 gap_C = 0.399 [not found] — High validation loss gap at point C suggests the block may be suboptimal.
- *Why it should help:* Replacing block_12 with an attention-only block may reduce computational overhead and improve the validation loss gap by leveraging attention mechanisms effectively.
- *How the operation implements it:* Replacing the MLP-only loop block with an attention-only block reduces the computational complexity and allows the model to process information more efficiently.
- *Prediction:* gap_B < 0.0038; validates if: The validation loss gap decreases after healing.; invalidates if: The validation loss gap increases or remains the same after healing.
- *Do the results support the reasoning?:* no — evidence: 1 of 2 cited numbers verified, 1 not found; refuted: gap_B = +0.0232 (predicted < +0.0038); predicted gap at B +0.3500, measured +0.0232
- **Outcome:** cand_041: rejected; latest gap +0.0232 at B — architecture_worse (architecture): started +0.0394 behind and stopped catching up (+0.0232): the structure (or its transplant) is not recovering

**Proposal 3** (modify)
- set MLP widths: block_2 -> 2048, block_5 -> 2048, block_9 -> 2048, block_15 -> 2048, block_18 -> 2048, block_21 -> 2048, block_24 -> 2048, block_27 -> 2048
- *Reasoning:* The MLP widths in several blocks are inconsistent. Redistributing these widths to make them more uniform may improve the model's stability and performance by ensuring each block processes information more efficiently.
- *Expected benefit:* Uniform MLP widths across relevant blocks may improve model stability and reduce the validation loss gap by ensuring consistent processing across the architecture.
- *Risks:* Changing the MLP widths may disrupt the model's learned representations, leading to a worse validation loss gap or suboptimal convergence.
- *Estimated compute:* +5% params, +5% inference FLOPs
- *Predicted gap at B:* +0.3000
- *Observed:* block_2 mlp = 1.71 [verified] — Block_2 has a high mlp value, indicating it processes significant information.; block_5 mlp = 0.172 [verified] — Block_5 has a low mlp value, suggesting it may be underutilized.; block_27 mlp = 0.551 [verified] — Block_27 has a moderate mlp value, suggesting it is important but not overutilized.
- *Why it should help:* Redistributing MLP widths to make them more uniform across relevant blocks may improve model stability and reduce the validation loss gap by ensuring consistent processing.
- *How the operation implements it:* Making MLP widths more uniform across relevant blocks ensures that each block processes information more effectively, potentially improving the model's overall performance.
- *Prediction:* gap_B < 0.0038; validates if: The validation loss gap decreases after healing.; invalidates if: The validation loss gap increases or remains the same after healing.
- *Do the results support the reasoning?:* untested — evidence: 3 of 3 cited numbers verified; not tested (rejected before training)
- **Outcome:** cand_042: rejected_t0 — not_novel (pre-check): not novel: duplicates cand_024

**Proposal 4** (modify)
- add a skip connection block_10 -> block_12 (starts with zero weight)
- *Reasoning:* Block_12 is the only block with a loop, and its loopchg is 0.104. Adding a skip connection from block_10 to block_12 may provide additional context to the loop, potentially improving its effectiveness and reducing the validation loss gap.
- *Expected benefit:* Adding a skip connection from block_10 to block_12 may provide additional context to the loop in block_12, improving its effectiveness and reducing the validation loss gap.
- *Risks:* The additional skip connection may destabilize the model or introduce unnecessary complexity, leading to suboptimal performance.
- *Estimated compute:* 0% params, +5% inference FLOPs
- *Predicted gap at B:* +0.3000
- *Observed:* block_12 loopchg = 0.104 [verified] — Indicates the loop in block_12 may benefit from additional context.; block_12 gap_C = 0.399 [not found] — High validation loss gap at point C suggests the loop in block_12 may be suboptimal.; block_10 attn = 0.245 [verified] — Block_10 has a moderate attention contribution, suggesting it may provide useful context to block_12.
- *Why it should help:* Adding a skip connection from block_10 to block_12 may provide additional context to the loop in block_12, improving its effectiveness and reducing the validation loss gap.
- *How the operation implements it:* Adding a skip connection from block_10 to block_12 allows the loop in block_12 to access additional context from block_10, potentially improving its effectiveness.
- *Prediction:* gap_B < 0.0038; validates if: The validation loss gap decreases after healing.; invalidates if: The validation loss gap increases or remains the same after healing.
- *Do the results support the reasoning?:* yes — evidence: 2 of 3 cited numbers verified, 1 not found; supported: gap_B = -0.0000 (predicted < +0.0038); predicted gap at B +0.3000, measured -0.0000
- **Outcome:** cand_043: rejected; latest gap -0.0003 at C — no_effect (architecture): started level (+0.0001) and stayed level (-0.0003): the new structure was not used enough to matter in this many tokens

### Call 13 — parent cand_038 ($0.111, 146 s)

### Call 14 — parent cand_041 ($0.298, 408 s)

### Call 15 — parent root ($0.130, 172 s)

### Call 16 — parent root ($0.075, 95 s)

### Call 17 — parent root ($0.092, 120 s)

### Call 18 — parent cand_055 ($0.036, 41 s)

### Call 19 — parent root ($0.045, 53 s)

### Call 20 — parent cand_055 ($0.187, 253 s)

**Observations:** The parent candidate (cand_055) has a high validation loss gap at B (+0.1089) and failed to recover knowledge retention. The structural changes involved setting hidden dimensions and MLP widths for several blocks, but these changes did not lead to performance improvements. Most of the previous attempts to modify the architecture either failed to improve performance or had no significant effect. The only promising approach was the addition of skip connections (e.g., cand_043), which slightly reduced the validation loss gap at B. This suggests that introducing new connectivity patterns and using dynamic computation (e.g., adaptive loops or feedback) might be more effective than simple dimension changes.

**Proposal 1** (modify)
- self-feedback on block_15: new mlp block block_15_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)
- *Reasoning:* The parent candidate (cand_055) has a high validation loss gap at B and failed to improve knowledge retention. Introducing a feedback mechanism in a critical block might help retain knowledge and improve the model's performance. The block_15 has a high gradient norm and is a good candidate for feedback.
- *Expected benefit:* Adding a feedback mechanism to block_15 might improve knowledge retention and reduce the validation loss gap at B by allowing the model to refine its outputs iteratively.
- *Risks:* The feedback mechanism might increase the computational cost and could potentially lead to overfitting if not properly regularized.
- *Estimated compute:* +5% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0100
- *Observed:* block_15 grad = 1.93 [verified]; block_15 util = 0.992 [verified]
- *Why it should help:* Adding a feedback mechanism to block_15 will improve knowledge retention and reduce the validation loss gap at B by allowing the model to refine its outputs iteratively.
- *How the operation implements it:* Adding a feedback mechanism to block_15 will allow the model to refine its outputs iteratively, which can improve knowledge retention and reduce the validation loss gap at B.
- *Prediction:* gap_B < -0.005; validates if: gap_B < -0.005; invalidates if: gap_B >= -0.005
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = -0.0003 (predicted < -0.0050); predicted gap at B -0.0100, measured -0.0003
- **Outcome:** cand_057: rejected; latest gap -0.0003 at B — no_effect (architecture): started level (-0.0001) and stayed level (-0.0003): the new structure was not used enough to matter in this many tokens

**Proposal 2** (modify)
- add a skip connection block_10 -> block_12 (starts with zero weight)
- *Reasoning:* The parent candidate (cand_055) has a high validation loss gap at B. Introducing a skip connection from block_10 to block_12 might help the model retain knowledge and improve performance by allowing gradients to flow more effectively.
- *Expected benefit:* Adding a skip connection from block_10 to block_12 might improve knowledge retention and reduce the validation loss gap at B by allowing gradients to flow more effectively.
- *Risks:* The skip connection might not have a significant impact on performance if the information from block_10 is not useful for block_12.
- *Estimated compute:* +1% params, +2% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Observed:* block_10 grad = 1.88 [verified]; block_12 grad = 1.49 [verified]
- *Why it should help:* Adding a skip connection from block_10 to block_12 will improve knowledge retention and reduce the validation loss gap at B by allowing gradients to flow more effectively.
- *How the operation implements it:* Adding a skip connection from block_10 to block_12 will allow gradients to flow more effectively, which can improve knowledge retention and reduce the validation loss gap at B.
- *Prediction:* gap_B < -0.005; validates if: gap_B < -0.005; invalidates if: gap_B >= -0.005
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = -0.0002 (predicted < -0.0050); predicted gap at B -0.0050, measured -0.0002
- **Outcome:** cand_058: rejected; latest gap -0.0002 at B — no_effect (architecture): started level (-0.0001) and stayed level (-0.0002): the new structure was not used enough to matter in this many tokens

**Proposal 3** (modify)
- make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 2 passes)
- *Reasoning:* The parent candidate (cand_055) has a high validation loss gap at B. Introducing an adaptive loop around block_12 might help the model retain knowledge and improve performance by allowing it to dynamically adjust the number of passes based on the input.
- *Expected benefit:* Introducing an adaptive loop around block_12 might improve knowledge retention and reduce the validation loss gap at B by allowing the model to dynamically adjust the number of passes based on the input.
- *Risks:* The adaptive loop might increase the computational cost and could potentially lead to overfitting if not properly regularized.
- *Estimated compute:* +5% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0100
- *Observed:* block_12 grad = 1.49 [verified]; block_12 util = 1 [verified]
- *Why it should help:* Introducing an adaptive loop around block_12 will improve knowledge retention and reduce the validation loss gap at B by allowing the model to dynamically adjust the number of passes based on the input.
- *How the operation implements it:* Introducing an adaptive loop around block_12 will allow the model to dynamically adjust the number of passes based on the input, which can improve knowledge retention and reduce the validation loss gap at B.
- *Prediction:* gap_B < -0.005; validates if: gap_B < -0.005; invalidates if: gap_B >= -0.005
- *Do the results support the reasoning?:* untested — evidence: 2 of 2 cited numbers verified; not tested (rejected before training)
- **Outcome:** cand_059: rejected_t0 — invalid_spec (pre-check): OpError: operation 0 (make_loop_adaptive) failed: ValueError: no loop starts at block_12

**Proposal 4** (new_graph)
- *Reasoning:* The parent candidate (cand_055) has a high validation loss gap at B. Introducing a new graph with a more unconventional structure might help the model retain knowledge and improve performance. This new graph will include a feedback mechanism, an adaptive loop, and a skip connection to create a more complex and dynamic computation flow.
- *Expected benefit:* Introducing a new graph with a feedback mechanism, an adaptive loop, and a skip connection will create a more complex and dynamic computation flow, which might improve knowledge retention and reduce the validation loss gap at B.
- *Risks:* The new graph might be too complex and could lead to overfitting if not properly regularized. It might also increase the computational cost significantly.
- *Estimated compute:* +10% params, +20% inference FLOPs
- *Predicted gap at B:* -0.0200
- *Observed:* block_12 grad = 1.49 [verified]; block_15 grad = 1.93 [verified]; block_10 grad = 1.88 [verified]
- *Why it should help:* Introducing a new graph with a feedback mechanism, an adaptive loop, and a skip connection will create a more complex and dynamic computation flow, which might improve knowledge retention and reduce the validation loss gap at B.
- *How the operation implements it:* Introducing a new graph with a feedback mechanism, an adaptive loop, and a skip connection will create a more complex and dynamic computation flow, which might improve knowledge retention and reduce the validation loss gap at B.
- *Prediction:* gap_B < -0.005; validates if: gap_B < -0.005; invalidates if: gap_B >= -0.005
- *Do the results support the reasoning?:* untested — evidence: 3 of 3 cited numbers verified; not tested (rejected before training)
- **Outcome:** cand_060: rejected_t0 — invalid_spec (pre-check): ValidationError: 160 validation errors for ArchitectureSpec
nodes.0.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.0.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.0.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.0.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.0.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='embedding', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_0', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.2.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.2.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.2.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.2.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.2.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_1', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.3.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.3.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.3.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.3.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.3.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_2', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.4.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.4.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.4.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.4.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.4.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_3', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.5.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.5.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.5.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.5.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.5.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_4', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.6.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.6.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.6.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.6.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.6.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_5', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.7.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.7.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.7.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.7.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.7.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_6', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.8.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.8.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.8.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.8.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.8.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_7', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.9.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.9.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.9.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.9.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.9.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_8', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.10.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.10.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.10.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.10.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.10.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_9', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.11.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.11.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.11.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.11.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.11.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_10', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.12.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1280, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.12.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=1536, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.12.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.12.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.12.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_11', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.13.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1536, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.13.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_12', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.14.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1280, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.14.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=2048, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.14.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.14.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.14.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_12', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.15.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1280, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.15.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=1536, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.15.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.15.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.15.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_13', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.16.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1280, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.16.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=1536, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.16.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.16.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.16.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_14', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.17.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1536, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.17.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_15', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.18.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1280, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.18.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=2048, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.18.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.18.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.18.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_15', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.19.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.19.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.19.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.19.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.19.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_16', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.20.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.20.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.20.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.20.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.20.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_17', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.21.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.21.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.21.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.21.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.21.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_18', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.22.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.22.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.22.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.22.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.22.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_19', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.23.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.23.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.23.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.23.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.23.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_20', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.24.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.24.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.24.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.24.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.24.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_21', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.25.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.25.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.25.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.25.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.25.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_22', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.26.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.26.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.26.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.26.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.26.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_23', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.27.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.27.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.27.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.27.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.27.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_24', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.28.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.28.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.28.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.28.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.28.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_25', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.29.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.29.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.29.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.29.kv_heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.29.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_26', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
connections.0.from
  Field required [type=missing, input_value={'src': 'block_12', 'dst': 'block_12_feedback'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
connections.0.to
  Field required [type=missing, input_value={'src': 'block_12', 'dst': 'block_12_feedback'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
connections.0.src
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_12', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
connections.0.dst
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_12_feedback', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
connections.1.from
  Field required [type=missing, input_value={'src': 'block_12_feedback', 'dst': 'block_13'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
connections.1.to
  Field required [type=missing, input_value={'src': 'block_12_feedback', 'dst': 'block_13'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
connections.1.src
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_12_feedback', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
connections.1.dst
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_13', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
connections.2.from
  Field required [type=missing, input_value={'src': 'block_15', 'dst': 'block_15_feedback'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
connections.2.to
  Field required [type=missing, input_value={'src': 'block_15', 'dst': 'block_15_feedback'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
connections.2.src
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_15', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
connections.2.dst
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_15_feedback', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
connections.3.from
  Field required [type=missing, input_value={'src': 'block_10', 'dst': 'block_12'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
connections.3.to
  Field required [type=missing, input_value={'src': 'block_10', 'dst': 'block_12'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.14/v/missing
connections.3.src
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_10', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
connections.3.dst
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_12', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden

### Call 21 — parent cand_056 ($0.313, 430 s)

**Observations:** The parent cand_056 has a loop over block_12 with adaptive iterations, but its validation loss gap remains above the threshold. The telemetry shows block_12 has high gradient norm and some utility, but its loopchg is 0.146, suggesting that the loop may not be fully utilized. The overall model has high parameter count and inference FLOPs, which could be optimized. The recent experiments show that structural changes involving loops, feedback, and parallel branches often fail to improve performance, suggesting the need for more novel and efficient designs.

**Proposal 1** (modify)
- remove the loop starting at block_12
- add a skip connection block_10 -> block_12 (starts with zero weight)
- *Reasoning:* The loop over block_12 is not fully effective, as its loopchg is low, and the performance gap is still above the threshold. Replacing the loop with a fixed-count recurrence and adding a skip connection from block_10 to block_12 could improve gradient flow and reduce redundant computation.
- *Expected benefit:* Improving gradient flow and reducing redundant computation should lower the validation loss gap and reduce FLOPs.
- *Risks:* The skip connection may not significantly improve performance if block_10 is not relevant to block_12's output.
- *Estimated compute:* -5% params, -10% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Observed:* block_12 loopchg = 0.146 [verified] — low loop change suggests underutilized loop; block_12 grad = 2.62 [verified] — high gradient norm in block_12 suggests potential for optimization; block_10 util = 0.436 [verified] — moderate utility in block_10, may contribute to block_12
- *Why it should help:* Replacing the adaptive loop with a fixed-count recurrence and adding a skip connection from block_10 to block_12 will improve gradient flow and reduce redundant computation, leading to a lower validation loss gap and reduced FLOPs.
- *How the operation implements it:* 1. Remove the adaptive loop over block_12 to avoid overhead. 2. Add a skip connection from block_10 to block_12 to allow gradients to flow directly, potentially improving learning efficiency.
- *Prediction:* gap_B < -0.005; validates if: gap_B < -0.005; invalidates if: gap_B >= -0.005
- *Do the results support the reasoning?:* yes — evidence: 3 of 3 cited numbers verified; supported: gap_B = -0.0059 (predicted < -0.0050); predicted gap at B -0.0050, measured -0.0059
- **Outcome:** cand_061: promoted; latest gap -0.0071 at C — improved (decision): validated across seeds

**Proposal 2** (modify)
- set the MLP of block_12 to 4096 neurons
- *Reasoning:* Block_12 has high gradient norm and some utility, but its mlp width is not optimized. Increasing its mlp width could improve its capacity to process information and reduce the validation loss gap.
- *Expected benefit:* Increasing the mlp width of block_12 may improve its capacity to process information, leading to a lower validation loss gap.
- *Risks:* Increasing the mlp width may increase parameters and FLOPs, potentially leading to overfitting or higher computational costs.
- *Estimated compute:* +20% params, +25% inference FLOPs
- *Predicted gap at B:* -0.0030
- *Observed:* block_12 grad = 2.62 [verified] — high gradient norm in block_12 suggests potential for optimization; block_12 mlp = 0.117 [verified] — low mlp contribution, may benefit from increased width; block_12 util = 0.996 [verified] — high utility in block_12, may benefit from increased capacity
- *Why it should help:* Increasing the mlp width of block_12 will improve its capacity to process information, leading to a lower validation loss gap.
- *How the operation implements it:* 1. Increase the mlp width of block_12 from 3072 to 4096 to improve its capacity to process information.
- *Prediction:* gap_B < -0.003; validates if: gap_B < -0.003; invalidates if: gap_B >= -0.003
- *Do the results support the reasoning?:* no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0001 (predicted < -0.0030); predicted gap at B -0.0030, measured +0.0001
- **Outcome:** cand_062: rejected; latest gap +0.0001 at B — no_effect (architecture): started level (-0.0001) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens

**Proposal 3** (new_graph)
- *Reasoning:* A new graph with a mixture of transformer and mlp blocks, with heterogeneous widths and parallel branches, could offer a more efficient and novel architecture. This could potentially reduce the validation loss gap and improve performance.
- *Expected benefit:* A new graph with a mixture of transformer and mlp blocks, with heterogeneous widths and parallel branches, could offer a more efficient and novel architecture. This could potentially reduce the validation loss gap and improve performance.
- *Risks:* The new graph may be too complex and not fit within the parameter limits, leading to overfitting or higher computational costs.
- *Estimated compute:* +50% params, +50% inference FLOPs
- *Predicted gap at B:* -0.0100
- *Observed:* block_12 grad = 2.62 [verified] — high gradient norm in block_12 suggests potential for optimization; block_12 mlp = 0.117 [verified] — low mlp contribution, may benefit from increased width; block_12 util = 0.996 [verified] — high utility in block_12, may benefit from increased capacity
- *Why it should help:* A new graph with a mixture of transformer and mlp blocks, with heterogeneous widths and parallel branches, will offer a more efficient and novel architecture, leading to a lower validation loss gap and improved performance.
- *How the operation implements it:* 1. Replace the existing sequence of transformer and mlp blocks with a new graph that alternates between transformer and mlp blocks with increased mlp widths. 2. Ensure the new graph fits within the parameter limits and computational constraints.
- *Prediction:* gap_B < -0.01; validates if: gap_B < -0.01; invalidates if: gap_B >= -0.01
- *Do the results support the reasoning?:* untested — evidence: 3 of 3 cited numbers verified; not tested (rejected before training)
- **Outcome:** cand_063: rejected_t0 — invalid_spec (pre-check): ValidationError: 351 validation errors for ArchitectureSpec
nodes.0.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.0.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.0.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.0.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='embedding', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_0', input_type=str]
    F... [65702 more characters]

**Proposal 4** (modify)
- change the residual width of block_12, block_13, block_14 to 1024
- *Reasoning:* The model has high parameter count and inference FLOPs, which could be optimized by pruning dead neurons and reducing redundant computation. Pruning dead neurons in high-utility blocks could reduce parameter count and FLOPs without significantly affecting performance.
- *Expected benefit:* Pruning dead neurons in high-utility blocks could reduce parameter count and FLOPs without significantly affecting performance.
- *Risks:* Pruning dead neurons may reduce the model's capacity to process information, leading to higher validation loss.
- *Estimated compute:* -30% params, -35% inference FLOPs
- *Predicted gap at B:* -0.0020
- *Observed:* block_12 dead = 0 [verified] — no dead neurons in block_12; block_13 dead = 0 [verified] — no dead neurons in block_13; block_14 dead = 0 [verified] — no dead neurons in block_14
- *Why it should help:* Pruning dead neurons in high-utility blocks will reduce parameter count and FLOPs without significantly affecting performance.
- *How the operation implements it:* 1. Prune dead neurons in high-utility blocks to reduce parameter count and FLOPs. 2. Ensure that the pruning does not significantly affect the model's capacity to process information.
- *Prediction:* gap_B < -0.002; validates if: gap_B < -0.002; invalidates if: gap_B >= -0.002
- *Do the results support the reasoning?:* untested — evidence: 3 of 3 cited numbers verified; not tested (rejected before training)
- **Outcome:** cand_064: rejected_t0 — not_novel (pre-check): not novel: duplicates cand_056

### Call 22 — parent root ($0.193, 261 s)

**Observations:** The most successful candidate, cand_061, achieved a validation loss improvement of -0.0071 at point C by removing a loop and adding a skip connection, while maintaining the original parameter count and inference FLOPs. This suggests that structural modifications that reduce redundancy (like loops) and reuse existing pathways (like skip connections) can be effective. Additionally, several attempts to introduce novel components such as adaptive loops, feedback mechanisms, and new graphs either failed due to validation errors or did not provide sufficient improvements, indicating the need for more controlled and impactful structural changes.

**Proposal 1** (modify)
- add a skip connection block_10 -> block_12 (starts with zero weight)
- add a skip connection block_14 -> block_16 (starts with zero weight)
- add a skip connection block_18 -> block_20 (starts with zero weight)
- remove block block_24
- remove block block_26
- remove block block_27
- *Reasoning:* Based on the success of cand_061, we hypothesize that introducing skip connections and removing redundant components can improve performance. We will test this by adding multiple skip connections and removing several redundant transformer blocks.
- *Expected benefit:* By removing redundant blocks and reusing earlier computations via skip connections, we expect to reduce computational overhead without sacrificing performance.
- *Risks:* Removing blocks may reduce model capacity, potentially leading to worse performance if not carefully balanced with reusing earlier computations.
- *Estimated compute:* +1% params, -5% inference FLOPs
- *Predicted gap at B:* -0.0060
- *Observed:* block_12 util = 0.997 [verified] — High utilization suggests redundancy; block_24 grad = 1.31 [verified] — Low gradient norm indicates weak contribution; block_27 attn = 0.119 [verified] — Low attention contribution
- *Why it should help:* Removing redundant transformer blocks and reusing earlier computations via skip connections should reduce computational overhead while maintaining performance.
- *How the operation implements it:* 1. Remove blocks with low contribution (block_24, block_26, block_27) to reduce redundancy.
2. Add skip connections from earlier blocks (block_10, block_14, block_18) to later blocks (block_12, block_16, block_20) to reuse computations.
3. This should reduce redundant computation and improve efficiency.
- *Prediction:* gap_B < -0.005; validates if: gap_B < -0.005; invalidates if: gap_B >= -0.005
- *Do the results support the reasoning?:* no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.5621 (predicted < -0.0050); predicted gap at B -0.0060, measured +0.5621
- **Outcome:** cand_065: rejected; latest gap +0.3875 at C — healing_incomplete (healing): weight transplant cost +1.4732; 74% recovered and still closing (+0.3875 at the last point) - inconclusive, needs longer healing

**Proposal 2** (modify)
- add a skip connection block_8 -> block_10 (starts with zero weight)
- add a skip connection block_12 -> block_14 (starts with zero weight)
- add a skip connection block_16 -> block_18 (starts with zero weight)
- *Reasoning:* The success of cand_061 demonstrates that adding skip connections can be effective. We will test this by strategically adding additional skip connections to further reuse earlier computations.
- *Expected benefit:* By adding additional skip connections, we expect to further reduce computational overhead and improve efficiency while maintaining performance.
- *Risks:* Adding too many skip connections may cause information to be reused inappropriately, potentially leading to performance degradation.
- *Estimated compute:* +0% params, -3% inference FLOPs
- *Predicted gap at B:* -0.0040
- *Observed:* block_8 util = 0.996 [verified] — High utilization suggests redundancy; block_10 grad = 1.99 [verified] — High gradient norm indicates strong contribution; block_12 mlp = 0.154 [verified] — Low MLP contribution
- *Why it should help:* Adding skip connections from earlier blocks to later blocks will allow for more efficient computation and potentially improve performance.
- *How the operation implements it:* 1. Add skip connections from block_8 to block_10, block_12 to block_14, and block_16 to block_18.
2. This will allow the model to reuse earlier computations, reducing redundant processing and improving efficiency.
- *Prediction:* gap_B < -0.004; validates if: gap_B < -0.004; invalidates if: gap_B >= -0.004
- *Do the results support the reasoning?:* no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0000 (predicted < -0.0040); predicted gap at B -0.0040, measured +0.0000
- **Outcome:** cand_066: rejected; latest gap +0.0000 at B — no_effect (architecture): started level (+0.0000) and stayed level (+0.0000): the new structure was not used enough to matter in this many tokens

**Proposal 3** (new_graph)
- *Reasoning:* We propose a novel architecture that reuses earlier computations more aggressively and introduces a new graph structure. This will test the impact of structural changes beyond simple modifications.
- *Expected benefit:* This new graph reuses earlier computations and introduces a more efficient structure, potentially leading to improved performance.
- *Risks:* The new structure may not be compatible with the existing weight migration process, potentially leading to performance degradation.
- *Estimated compute:* +5% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0100
- *Observed:* block_12 util = 0.997 [verified] — High utilization suggests redundancy; block_14 grad = 1.9 [verified] — High gradient norm indicates strong contribution; block_16 mlp = 0.304 [verified] — High MLP contribution
- *Why it should help:* A novel graph structure that reuses earlier computations and introduces new pathways may lead to improved performance.
- *How the operation implements it:* 1. Reuse earlier computations via new connections and pathways.
2. Introduce a more efficient structure to reduce redundant processing.
3. This should improve performance and efficiency.
- *Prediction:* gap_B < -0.01; validates if: gap_B < -0.01; invalidates if: gap_B >= -0.01
- *Do the results support the reasoning?:* untested — evidence: 3 of 3 cited numbers verified; not tested (rejected before training)
- **Outcome:** cand_067: rejected_t0 — invalid_spec (pre-check): ValidationError: 220 validation errors for ArchitectureSpec
nodes.0.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.0.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.0.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.0.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='embedding', input_type=str]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.hidden
  Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.mlp
  Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.heads
  Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]
    For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden
nodes.1.inputs
  Extra inputs are not permitted [type=extra_forbidden, input_value='block_0', input_type=str]
    F... [41243 more characters]

**Proposal 4** (crossover)
- *Reasoning:* We will test a crossover between the successful cand_061 and a new graph to see if combining structural changes and novel pathways can lead to even better results.
- *Expected benefit:* Combining the successful structural changes of cand_061 with a new graph may lead to even better performance.
- *Risks:* Combining changes may lead to incompatibilities or performance degradation.
- *Estimated compute:* +3% params, +5% inference FLOPs
- *Predicted gap at B:* -0.0120
- *Observed:* block_12 util = 0.997 [verified] — High utilization suggests redundancy; block_14 grad = 1.9 [verified] — High gradient norm indicates strong contribution; block_16 mlp = 0.304 [verified] — High MLP contribution
- *Why it should help:* Combining the successful structural changes of cand_061 with a new graph may lead to even better performance.
- *How the operation implements it:* 1. Take the structural changes from cand_061 (removing redundant blocks and adding skip connections).
2. Introduce a new graph structure to further optimize computation.
3. This combination should lead to improved performance.
- *Prediction:* gap_B < -0.012; validates if: gap_B < -0.012; invalidates if: gap_B >= -0.012
- *Do the results support the reasoning?:* untested — evidence: 3 of 3 cited numbers verified; not tested (rejected before training)
- **Outcome:** cand_068: rejected_t0 — not_novel (pre-check): not novel: duplicates root

### Call 23 — parent root ($0.102, 134 s)

**Observations:** The latest successful candidate (cand_061) removed a loop and added a skip connection, improving validation loss by -0.0071 at point C. Many prior proposals involving loops, feedback, or parallel branches were rejected due to either performance issues or invalid specifications. The key challenges include maintaining knowledge retention while introducing structural changes and ensuring compatibility with the predefined architecture format.

**Proposal 1** (modify)
- self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)
- *Reasoning:* Introducing a novel self-feedback mechanism with adaptive iterations can enhance model expressiveness and may allow the model to better refine its outputs. Feedback mechanisms have been previously rejected, but this proposal uses the correct operation format and avoids prior pitfalls.
- *Expected benefit:* The feedback loop can refine the output of block_12, potentially improving its contribution to downstream blocks and optimizing knowledge retention.
- *Risks:* Feedback mechanisms may cause instability or fail to converge if not properly initialized. The model might not learn to utilize the feedback effectively.
- *Estimated compute:* +3% params, +5% inference FLOPs
- *Predicted gap at B:* -0.0040
- *Observed:* block_12 util = 0.997 [verified] — High activation utilization suggests feedback could be effective here.; block_12 grad = 1.8 [verified] — Moderate gradient norm indicates room for improvement.
- *Why it should help:* The feedback mechanism can enhance the information flow from block_12, leading to better performance and lower validation loss.
- *How the operation implements it:* The self-feedback loop will read the output of block_12, apply an MLP transformation, and inject the result back into the input of block_12. This allows the model to iteratively refine its output, potentially improving its representation quality.
- *Prediction:* gap_B < -0.004; validates if: The feedback mechanism improves knowledge retention and validation loss.; invalidates if: The feedback mechanism introduces instability or fails to converge.
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0000 (predicted < -0.0040); predicted gap at B -0.0040, measured +0.0000
- **Outcome:** cand_069: rejected; latest gap +0.0000 at B — no_effect (architecture): started level (+0.0000) and stayed level (+0.0000): the new structure was not used enough to matter in this many tokens

**Proposal 2** (modify)
- insert a new mlp block block_10a after block_10 (starts as identity)
- *Reasoning:* Introducing a new heterogeneous block with a different hidden and MLP width could allow the model to explore more diverse representations while maintaining compatibility with the existing architecture. This is a bold structural change that aligns with the exploratory objective.
- *Expected benefit:* The new MLP-only block can increase the model's capacity in a specific region, potentially allowing it to learn more complex patterns.
- *Risks:* The new block may not be utilized effectively, or it could disrupt the existing knowledge flow if not properly initialized.
- *Estimated compute:* +2% params, +3% inference FLOPs
- *Predicted gap at B:* -0.0030
- *Observed:* block_10 util = 0.488 [verified] — Low utilization suggests room for improvement.; block_10 grad = 1.99 [verified] — Moderate gradient norm indicates potential for further optimization.
- *Why it should help:* Introducing an MLP-only block after block_10 can improve the model's performance by allowing it to explore more diverse representations in that region.
- *How the operation implements it:* A new MLP-only block with a different width is inserted after block_10. This block can potentially refine the output of block_10 and improve its contribution to the overall model.
- *Prediction:* gap_B < -0.003; validates if: The new block improves knowledge retention and validation loss.; invalidates if: The new block fails to converge or disrupts the existing knowledge flow.
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = -0.0001 (predicted < -0.0030); predicted gap at B -0.0030, measured -0.0001
- **Outcome:** cand_070: rejected; latest gap -0.0001 at B — no_effect (architecture): started level (+0.0000) and stayed level (-0.0001): the new structure was not used enough to matter in this many tokens

**Proposal 3** (modify)
- run block_14 up to 2 times (shared weights, adaptive halting)
- *Reasoning:* Adding a loop with adaptive iterations can allow the model to dynamically adjust its computation based on the input. This is a novel approach that aligns with the exploratory objective and has not been successfully tested yet.
- *Expected benefit:* The adaptive loop can allow the model to dynamically adjust its computation for different tokens, potentially improving efficiency and performance.
- *Risks:* The loop may not converge or may cause instability if not properly initialized.
- *Estimated compute:* +3% params, +6% inference FLOPs
- *Predicted gap at B:* -0.0040
- *Observed:* block_14 util = 0.98 [verified] — High activation utilization suggests the loop could be effective here.; block_14 grad = 1.9 [verified] — Moderate gradient norm indicates room for improvement.
- *Why it should help:* An adaptive loop can improve the model's efficiency and performance by allowing it to dynamically adjust its computation for different inputs.
- *How the operation implements it:* A loop is added around block_14, with adaptive iterations that allow the model to learn how many passes to take for each token. This can potentially improve the model's efficiency and performance.
- *Prediction:* gap_B < -0.004; validates if: The adaptive loop improves knowledge retention and validation loss.; invalidates if: The loop fails to converge or causes instability.
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0209 (predicted < -0.0040); predicted gap at B -0.0040, measured +0.0209
- **Outcome:** cand_071: rejected; latest gap +0.0104 at C — healing_incomplete (healing): weight transplant cost +0.0461; 77% recovered and still closing (+0.0104 at the last point) - inconclusive, needs longer healing

### Call 24 — parent cand_058 ($0.202, 273 s)

**Observations:** The parent cand_058 has a minor improvement (gap_B = -0.0002) over the control but is not sufficiently impactful. Previous attempts with loops, feedback, and skips have shown limited success, often resulting in no significant gain or even degradation. The architecture has a relatively uniform structure with similar hidden and MLP dimensions across blocks, suggesting potential for heterogeneity and novel configurations.

**Proposal 1** (modify)
- set the MLP of block_12 to 4096 neurons
- set the MLP of block_13 to 2048 neurons
- insert a new attention block block_12a after block_12 (starts as identity)
- *Reasoning:* Introducing a heterogeneous block configuration could enhance performance by allowing different regions of the network to focus on distinct aspects of the input. Block_12 and block_13 currently have a high MLP contribution but low attention contribution, suggesting they might benefit from specialized MLP-only or attention-only blocks.
- *Expected benefit:* This design introduces variability in the MLP and attention contributions, potentially allowing for better specialization and improved performance. Block_12a could extract more global features while block_12 and block_13 handle more localized computations.
- *Risks:* Increasing the MLP width may cause parameter growth beyond the limit. The attention-only block could fail to integrate well with the existing structure, leading to suboptimal performance.
- *Estimated compute:* +12% params, +15% inference FLOPs
- *Predicted gap at B:* -0.0030
- *Observed:* block_12 mlp = 0.131 [verified] — High MLP contribution indicates potential for growth; block_13 mlp = 0.135 [verified] — High MLP contribution indicates potential for growth; block_12 attn = 0.119 [verified] — Low attention contribution suggests potential for improvement
- *Why it should help:* By increasing the MLP width for block_12 and block_13 and introducing an attention-only block after block_12, we can enhance the network's ability to process complex patterns and improve validation performance.
- *How the operation implements it:* 1. Increase the MLP width of block_12 and block_13 to allow more complex non-linear transformations. 2. Insert an attention-only block after block_12 to extract global features, which can then be used by subsequent blocks.
- *Prediction:* gap_B < -0.003; validates if: Block_12a contributes significantly to the output and improves overall performance.; invalidates if: Block_12a does not contribute meaningfully, and the model performs worse than the control.
- *Do the results support the reasoning?:* no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0007 (predicted < -0.0030); predicted gap at B -0.0030, measured +0.0007
- **Outcome:** cand_072: rejected; latest gap +0.0007 at B — no_effect (architecture): started level (+0.0000) and stayed level (+0.0007): the new structure was not used enough to matter in this many tokens

**Proposal 2** (modify)
- run block_16 up to 2 times (shared weights, re-injecting the loop input)
- *Reasoning:* Introducing a loop mechanism in regions with high gradient activity could potentially improve learning efficiency. Block_16 exhibits high gradient activity and MLP contribution, making it a good candidate for a loop that could refine its output through multiple passes.
- *Expected benefit:* The loop could refine the output of block_16 through multiple iterations, allowing it to better capture complex patterns and improve overall performance.
- *Risks:* The loop may not converge well, leading to instability or increased training time. The additional passes could cause the model to overfit on the training data.
- *Estimated compute:* +5% params, +8% inference FLOPs
- *Predicted gap at B:* -0.0020
- *Observed:* block_16 grad = 2.14 [verified] — High gradient activity indicates potential for improvement; block_16 mlp = 0.279 [verified] — High MLP contribution suggests potential for refinement
- *Why it should help:* Introducing a loop on block_16 could allow the model to refine its output through multiple passes, improving its ability to capture complex patterns in the data.
- *How the operation implements it:* 1. Add a loop over block_16 with 2 iterations, allowing the block's output to be refined. 2. Reinject the input into the loop to allow for iterative refinement.
- *Prediction:* gap_B < -0.002; validates if: The loop significantly improves the performance of block_16 and the overall model.; invalidates if: The loop does not contribute meaningfully and the model performs worse than the control.
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0245 (predicted < -0.0020); predicted gap at B -0.0020, measured +0.0245
- **Outcome:** cand_073: rejected; latest gap +0.0094 at C — healing_incomplete (healing): weight transplant cost +0.0606; 85% recovered and still closing (+0.0094 at the last point) - inconclusive, needs longer healing

**Proposal 3** (modify)
- self-feedback on block_15: new mlp block block_15_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)
- *Reasoning:* Adding a self-feedback mechanism to block_15 could allow the model to iteratively refine its output based on the changes it makes. Block_15 has a relatively high gradient activity and MLP contribution, making it a good candidate for this type of feedback.
- *Expected benefit:* The feedback mechanism could allow the model to iteratively refine its output, improving its ability to capture complex patterns and improve overall performance.
- *Risks:* The feedback mechanism may not converge well, leading to instability or increased training time. The additional feedback passes could cause the model to overfit on the training data.
- *Estimated compute:* +8% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0015
- *Observed:* block_15 grad = 1.91 [verified] — High gradient activity indicates potential for improvement; block_15 mlp = 0.153 [verified] — High MLP contribution suggests potential for refinement
- *Why it should help:* Adding a self-feedback mechanism to block_15 could allow the model to iteratively refine its output, improving its ability to capture complex patterns and improve overall performance.
- *How the operation implements it:* 1. Add a self-feedback mechanism to block_15, allowing it to read its output and feed it back into its input. 2. Unroll the feedback for a fixed number of passes to refine the output.
- *Prediction:* gap_B < -0.0015; validates if: The feedback mechanism significantly improves the performance of block_15 and the overall model.; invalidates if: The feedback mechanism does not contribute meaningfully and the model performs worse than the control.
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0001 (predicted < -0.0015); predicted gap at B -0.0015, measured +0.0001
- **Outcome:** cand_074: rejected; latest gap +0.0001 at B — no_effect (architecture): started level (+0.0000) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens

**Proposal 4** (new_graph)
- *Reasoning:* Creating a new graph with a different structure could introduce novel mechanisms that improve performance. A graph with heterogeneous block dimensions, loops, and feedback mechanisms could potentially outperform the current structure.
- *Expected benefit:* This new graph introduces a more diverse set of block types and a loop mechanism, which could improve the model's ability to process complex patterns and improve overall performance.
- *Risks:* The new graph may require significant retraining and could be difficult to optimize. The loop mechanism may not converge well, leading to instability or increased training time.
- *Estimated compute:* +20% params, +25% inference FLOPs
- *Predicted gap at B:* -0.0040
- *Observed:* block_12 mlp = 0.131 [verified] — High MLP contribution indicates potential for growth; block_16 grad = 2.14 [verified] — High gradient activity indicates potential for improvement
- *Why it should help:* The new graph introduces a more diverse set of block types and a loop mechanism, which could improve the model's ability to process complex patterns and improve overall performance.
- *How the operation implements it:* 1. Introduce a new graph with heterogeneous block dimensions and types. 2. Add a loop mechanism to refine the output of block_16 through multiple passes.
- *Prediction:* gap_B < -0.004; validates if: The new graph significantly improves the performance of the model.; invalidates if: The new graph does not contribute meaningfully and the model performs worse than the control.
- *Do the results support the reasoning?:* untested — evidence: 2 of 2 cited numbers verified; not tested (rejected before training)
- **Outcome:** cand_075: rejected_t0 — invalid_spec (pre-check): SpecError: node block_0 has no input

### Call 25 — parent cand_058 ($0.086, 111 s)

**Observations:** The most successful proposal so far is cand_061, which removed a loop and added a skip connection, improving validation loss. Other proposals either failed due to invalid specifications or did not show sufficient improvement. The key challenges are ensuring structural novelty while maintaining performance and avoiding invalid architecture specifications.

**Proposal 1** (modify)
- self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)
- *Reasoning:* The skip connection in cand_058 showed some potential, but it did not improve performance enough. Adding a feedback mechanism to block_12 may allow the model to refine its output iteratively, potentially improving performance further.
- *Expected benefit:* Feedback mechanisms can help the model iteratively refine its outputs, improving accuracy and reducing loss.
- *Risks:* If the feedback loop is not properly initialized or trained, it may lead to instability or no improvement.
- *Estimated compute:* +4% params, +9% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Observed:* block_12 util = 1.0 [verified] — Block_12 has full utilization, suggesting it can benefit from feedback.; block_12 grad = 1.48 [verified] — Block_12 has a moderate gradient norm, indicating potential for improvement.
- *Why it should help:* Adding a feedback mechanism to block_12 will allow it to refine its output iteratively, improving performance.
- *How the operation implements it:* The feedback mechanism will take the output of block_12 and feed it back into its input, allowing it to refine its outputs iteratively.
- *Prediction:* gap_B < -0.005; validates if: The validation loss gap to the control after healing is less than -0.005.; invalidates if: The validation loss gap to the control after healing is greater than or equal to -0.005.
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0001 (predicted < -0.0050); predicted gap at B -0.0050, measured +0.0001
- **Outcome:** cand_076: rejected; latest gap +0.0001 at B — no_effect (architecture): started level (+0.0000) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens

**Proposal 2** (modify)
- add a parallel mlp branch block_10a from block_10 into block_12, width 1024, MLP 1536 (starts with zero weight)
- *Reasoning:* The skip connection in cand_058 connected block_10 to block_12. Adding a parallel branch with a different block type (e.g., an MLP-only block) could provide additional capacity and diversity in processing.
- *Expected benefit:* Adding a parallel branch may provide additional processing capacity and improve model performance by introducing diversity in processing paths.
- *Risks:* The additional branch may not be utilized effectively and could increase training complexity.
- *Estimated compute:* +4% params, +9% inference FLOPs
- *Predicted gap at B:* -0.0040
- *Observed:* block_10 util = 0.552 [verified] — Block_10 has moderate utilization, suggesting it can benefit from an additional branch.; block_12 top20% = 0.337 [verified] — Block_12 has a moderate top 20% neuron importance, suggesting potential for improvement.
- *Why it should help:* Adding a parallel branch with an MLP-only block to block_12 will provide additional processing diversity and improve performance.
- *How the operation implements it:* A new MLP-only block will be added as a parallel branch to block_10, feeding into block_12 with zero initial weight.
- *Prediction:* gap_B < -0.004; validates if: The validation loss gap to the control after healing is less than -0.004.; invalidates if: The validation loss gap to the control after healing is greater than or equal to -0.004.
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0001 (predicted < -0.0040); predicted gap at B -0.0040, measured +0.0001
- **Outcome:** cand_077: rejected; latest gap +0.0001 at B — no_effect (architecture): started level (+0.0000) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens

### Call 26 — parent cand_071 ($0.176, 237 s)

**Observations:** The parent cand_071 has a loop over block_14 with adaptive iterations, but it shows a gap_B of +0.0209 and gap_C of +0.0104, indicating performance degradation. Telemetry shows block_14 has high utilization and gradient norms, suggesting it's a critical area. Past experiments with similar loops and skips have had mixed results, but cand_061 (removing the loop and adding a skip) improved performance.

**Proposal 1** (modify)
- remove the loop starting at block_14
- self-feedback on block_14: new mlp block block_14_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)
- *Reasoning:* To explore structural novelty, I propose replacing the loop over block_14 with a self-feedback mechanism. This would allow the model to iteratively refine its output using a separate block, potentially improving information retention and processing efficiency.
- *Expected benefit:* Introducing self-feedback could enable the model to refine its outputs iteratively, potentially improving learning efficiency and performance.
- *Risks:* The new feedback mechanism may not be utilized effectively, leading to no improvement or even degradation in performance.
- *Estimated compute:* +5% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Observed:* block_14 loopchg = 0.155 [verified] — High relative change per iteration suggests potential for refinement.; block_14 grad = 2.62 [verified] — High gradient norm indicates sensitivity to changes.; block_14 util = 0.999 [verified] — High utilization suggests block is critical.
- *Why it should help:* Replacing the loop with a self-feedback mechanism will improve performance by enabling iterative refinement of outputs.
- *How the operation implements it:* 1. Remove the loop over block_14. 2. Add a self-feedback block (block_14_feedback) that reads the output of block_14 and feeds it back into its input, allowing iterative refinement.
- *Prediction:* gap_B < -0.005; validates if: The feedback mechanism improves performance and reduces validation loss.; invalidates if: The feedback mechanism does not improve performance or degrades it further.
- *Do the results support the reasoning?:* yes — evidence: 3 of 3 cited numbers verified; supported: gap_B = -0.0063 (predicted < -0.0050); predicted gap at B -0.0050, measured -0.0063
- **Outcome:** cand_078: selected; latest gap +0.0012 at C — improved (decision): validated across seeds

**Proposal 2** (modify)
- add a parallel mlp branch block_12a from block_12 into block_13, width 1024, MLP 1536 (starts with zero weight)
- *Reasoning:* Introducing a parallel branch after block_12 to provide alternative information paths may enhance model capacity and structural diversity. This could allow the model to process information in parallel, improving efficiency.
- *Expected benefit:* Adding a parallel branch could improve model capacity by allowing multiple processing paths, potentially leading to better performance and structural diversity.
- *Risks:* The new branch may not be used effectively, leading to no improvement or even degradation in performance.
- *Estimated compute:* +5% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0040
- *Observed:* block_12 util = 0.995 [verified] — High utilization suggests block is critical.; block_12 grad = 1.6 [verified] — Moderate gradient norm indicates potential for improvement.
- *Why it should help:* Adding a parallel branch after block_12 will improve performance by providing alternative information paths.
- *How the operation implements it:* 1. Add a new MLP block (block_12a) after block_12. 2. Merge the output of block_12a into block_13 using a zero-initialized weight.
- *Prediction:* gap_B < -0.004; validates if: The parallel branch improves performance and reduces validation loss.; invalidates if: The parallel branch does not improve performance or degrades it further.
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = -0.0001 (predicted < -0.0040); predicted gap at B -0.0040, measured -0.0001
- **Outcome:** cand_079: rejected; latest gap -0.0001 at B — no_effect (architecture): started level (-0.0000) and stayed level (-0.0001): the new structure was not used enough to matter in this many tokens

**Proposal 3** (modify)
- set the MLP of block_27 to 2048 neurons
- change the residual width of block_12 to 1536
- *Reasoning:* Reducing the MLP width of block_27 and increasing the hidden dimension of block_12 can introduce heterogeneity and potentially improve efficiency. This change would test how the model handles varying dimensions.
- *Expected benefit:* Introducing heterogeneity in MLP widths and hidden dimensions may lead to better performance by allowing the model to adapt more efficiently to different tasks.
- *Risks:* The change in dimensions may disrupt the flow of information, leading to performance degradation.
- *Estimated compute:* +3% params, +5% inference FLOPs
- *Predicted gap at B:* -0.0030
- *Observed:* block_27 util = 0.00846 [verified] — Low utilization suggests potential for optimization.; block_12 util = 0.995 [verified] — High utilization suggests block is critical.
- *Why it should help:* Reducing the MLP width of block_27 and increasing the hidden dimension of block_12 will improve performance by introducing heterogeneity and potentially improving efficiency.
- *How the operation implements it:* 1. Reduce the MLP width of block_27 to 2048 using the zero method. 2. Increase the hidden dimension of block_12 to 1536.
- *Prediction:* gap_B < -0.003; validates if: The changes in dimensions improve performance and reduce validation loss.; invalidates if: The changes in dimensions do not improve performance or degrade it further.
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0282 (predicted < -0.0030); predicted gap at B -0.0030, measured +0.0282
- **Outcome:** cand_080: rejected; latest gap +0.0282 at B — architecture_worse (architecture): started +0.0540 behind and stopped catching up (+0.0282): the structure (or its transplant) is not recovering

**Proposal 4** (new_graph)
- *Reasoning:* Proposing a new graph structure with a completely different arrangement of blocks and connections to test structural novelty. This could involve reordering blocks, adding new connections, and introducing novel mechanisms.
- *Expected benefit:* A completely new graph structure with heterogeneity in block types and dimensions may lead to better performance and structural novelty.
- *Risks:* The new structure may not be effective, leading to performance degradation.
- *Estimated compute:* +20% params, +30% inference FLOPs
- *Predicted gap at B:* -0.0100
- *Observed:* block_14 util = 0.999 [verified] — High utilization suggests block is critical.; block_27 util = 0.00846 [verified] — Low utilization suggests potential for optimization.
- *Why it should help:* A completely new graph structure with heterogeneity in block types and dimensions will improve performance and introduce structural novelty.
- *How the operation implements it:* 1. Reorder and modify blocks to introduce heterogeneity. 2. Change some blocks to MLP-only types and adjust their dimensions.
- *Prediction:* gap_B < -0.01; validates if: The new graph improves performance and reduces validation loss.; invalidates if: The new graph does not improve performance or degrades it further.
- *Do the results support the reasoning?:* no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.2030 (predicted < -0.0100); predicted gap at B -0.0100, measured +0.2030
- **Outcome:** cand_081: rejected; latest gap +0.2030 at B — healing_incomplete (healing): weight transplant cost +0.6061; 67% recovered and still closing (+0.2030 at the last point) - inconclusive, needs longer healing

### Call 27 — parent cand_077 ($0.133, 177 s)

**Observations:** The parent candidate (cand_077) shows minimal improvement at point B, but it's still above the threshold of 0.0038. The parent's structure includes a parallel branch added to block_12, but it hasn't had a significant impact. Most previous candidates either failed due to invalid specifications or showed no improvement. The most successful candidate, cand_078, involved removing a loop and adding a feedback mechanism, achieving a gap of -0.0063 at point C. This suggests that feedback mechanisms and loop removal might be promising directions to explore further.

**Proposal 1** (modify)
- self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)
- *Reasoning:* The parent candidate (cand_077) has a parallel branch added to block_12, but it hasn't improved performance significantly. Introducing a feedback mechanism on block_12 could help improve knowledge retention and performance by allowing the model to refine its outputs iteratively, which was successful in cand_078. This would add structural novelty while building on the parent's architecture.
- *Expected benefit:* The feedback mechanism may improve knowledge retention and performance by refining the output iteratively, similar to the successful cand_078. This would add structural novelty by introducing a self-feedback loop.
- *Risks:* Introducing a feedback mechanism may not improve performance if the model does not effectively utilize it. It could also increase training complexity and require more resources to converge.
- *Estimated compute:* +1.5% params, +6% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Observed:* block_12 gap_B = 8.499622344970703e-05 [not found] — Parent's gap_B is slightly above the threshold.; block_12 grad = 1.51 [verified] — Block_12 has a moderate gradient norm, suggesting it could benefit from feedback.
- *Why it should help:* Adding a feedback mechanism to block_12 will improve knowledge retention and performance by allowing the model to refine its output iteratively.
- *How the operation implements it:* The feedback mechanism will allow block_12 to refine its output by reading its own output and feeding it back into the input, unrolling for a few passes. This should improve the model's ability to retain and use knowledge effectively.
- *Prediction:* gap_B < -0.005; validates if: The feedback mechanism improves knowledge retention and performance.; invalidates if: The feedback mechanism does not improve performance and may even degrade it.
- *Do the results support the reasoning?:* no — evidence: 1 of 2 cited numbers verified, 1 not found; refuted: gap_B = -0.0000 (predicted < -0.0050); predicted gap at B -0.0050, measured -0.0000
- **Outcome:** cand_082: rejected; latest gap -0.0000 at B — no_effect (architecture): started level (+0.0002) and stayed level (-0.0000): the new structure was not used enough to matter in this many tokens

**Proposal 2** (modify)
- run block_12 up to 2 times (shared weights, adaptive halting)
- *Reasoning:* The parent's architecture has a parallel branch, but it hasn't had a significant impact on performance. Introducing a loop around block_12 with adaptive iterations could help the model dynamically adjust its processing based on the input, which could improve performance and add structural novelty.
- *Expected benefit:* Introducing an adaptive loop around block_12 could help the model dynamically adjust its processing based on the input, improving performance and adding structural novelty.
- *Risks:* The adaptive loop may not improve performance if the model does not effectively utilize it. It could also increase training complexity and require more resources to converge.
- *Estimated compute:* +2% params, +8% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Observed:* block_12 gap_B = 8.499622344970703e-05 [not found] — Parent's gap_B is slightly above the threshold.; block_12 grad = 1.51 [verified] — Block_12 has a moderate gradient norm, suggesting it could benefit from adaptive processing.
- *Why it should help:* Introducing an adaptive loop around block_12 will improve performance by allowing the model to dynamically adjust its processing based on the input.
- *How the operation implements it:* The adaptive loop will allow block_12 to process the input multiple times, with the number of iterations determined dynamically based on the input. This should improve the model's ability to adapt to different inputs and improve performance.
- *Prediction:* gap_B < -0.005; validates if: The adaptive loop improves performance and adds structural novelty.; invalidates if: The adaptive loop does not improve performance and may even degrade it.
- *Do the results support the reasoning?:* no — evidence: 1 of 2 cited numbers verified, 1 not found; refuted: gap_B = +0.0163 (predicted < -0.0050); predicted gap at B -0.0050, measured +0.0163
- **Outcome:** cand_083: rejected; latest gap +0.0163 at B — healing_incomplete (healing): weight transplant cost +0.0337; 51% recovered and still closing (+0.0163 at the last point) - inconclusive, needs longer healing

**Proposal 3** (modify)
- make block_13 reuse the weights of block_12
- *Reasoning:* The parent's architecture has a parallel branch, but it hasn't had a significant impact on performance. Introducing a shared weight mechanism between block_12 and block_13 could help reduce redundancy and improve performance by sharing parameters between these blocks, which could add structural novelty.
- *Expected benefit:* Sharing weights between block_12 and block_13 could help reduce redundancy and improve performance by sharing parameters between these blocks, which could add structural novelty.
- *Risks:* Sharing weights may not improve performance if the blocks are not functionally similar. It could also reduce the model's ability to adapt to different inputs.
- *Estimated compute:* -1.5% params, -5% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Observed:* block_12 gap_B = 8.499622344970703e-05 [not found] — Parent's gap_B is slightly above the threshold.; block_13 grad = 1.56 [verified] — Block_13 has a moderate gradient norm, suggesting it could benefit from shared weights.
- *Why it should help:* Sharing weights between block_12 and block_13 will improve performance by reducing redundancy and improving parameter utilization.
- *How the operation implements it:* Sharing weights between block_12 and block_13 will allow the model to reuse parameters between these blocks, reducing redundancy and improving parameter utilization.
- *Prediction:* gap_B < -0.005; validates if: The shared weights improve performance and reduce redundancy.; invalidates if: The shared weights do not improve performance and may even degrade it.
- *Do the results support the reasoning?:* untested — evidence: 1 of 2 cited numbers verified, 1 not found; not tested (rejected before training)
- **Outcome:** cand_084: rejected_t0 — invalid_spec (pre-check): OpError: operation 0 (share_weights) failed: SpecError: block_13: share_with target block_12 has a different shape

**Proposal 4** (modify)
- self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)
- run block_12 up to 2 times (shared weights, adaptive halting)
- *Reasoning:* The parent's architecture has a parallel branch, but it hasn't had a significant impact on performance. Introducing a new_graph that incorporates feedback mechanisms and loops could help improve performance and add structural novelty, similar to the successful cand_078.
- *Expected benefit:* Introducing both a feedback mechanism and an adaptive loop around block_12 could improve performance by allowing the model to dynamically adjust its processing based on the input and refine its outputs iteratively, which could add structural novelty.
- *Risks:* Introducing both a feedback mechanism and an adaptive loop may not improve performance if the model does not effectively utilize them. It could also increase training complexity and require more resources to converge.
- *Estimated compute:* +3% params, +10% inference FLOPs
- *Predicted gap at B:* -0.0050
- *Observed:* block_12 gap_B = 8.499622344970703e-05 [not found] — Parent's gap_B is slightly above the threshold.; block_12 grad = 1.51 [verified] — Block_12 has a moderate gradient norm, suggesting it could benefit from both feedback and adaptive processing.
- *Why it should help:* Introducing both a feedback mechanism and an adaptive loop around block_12 will improve performance by allowing the model to dynamically adjust its processing based on the input and refine its outputs iteratively.
- *How the operation implements it:* The feedback mechanism will allow block_12 to refine its output by reading its own output and feeding it back into the input, unrolling for a few passes. The adaptive loop will allow block_12 to process the input multiple times, with the number of iterations determined dynamically based on the input. This should improve the model's ability to adapt to different inputs and refine its outputs iteratively.
- *Prediction:* gap_B < -0.005; validates if: The feedback mechanism and adaptive loop improve performance and add structural novelty.; invalidates if: The feedback mechanism and adaptive loop do not improve performance and may even degrade it.
- *Do the results support the reasoning?:* no — evidence: 1 of 2 cited numbers verified, 1 not found; refuted: gap_B = +0.0148 (predicted < -0.0050); predicted gap at B -0.0050, measured +0.0148
- **Outcome:** cand_085: rejected; latest gap +0.0148 at B — healing_incomplete (healing): weight transplant cost +0.0337; 56% recovered and still closing (+0.0148 at the last point) - inconclusive, needs longer healing

## Rejected or repaired before training

Only *mathematically invalid* counts against the architecture. Duplicates, formatting errors, misspecified operations, resource limits and engine limitations do not count toward a branch's rejection limit; misspecified proposals are repaired without changing their mechanism, the error goes back to the architect to reformulate, and they are re-tested when the engine gains the capability they need.

| Candidate | Parent | Proposed | Class | Error | Repair | Engine extension needed | Revisit |
|---|---|---|---|---|---|---|---|
| cand_004 | cand_001 | remove block block_13b; add a parallel mlp-only branch block_13a from block_13 into block_14, MLP 1536 (starts with zero weight) | formatting_error | OpError: operation 1 (add_parallel_branch) failed: 1 validation error for NodeSpec type   Input should be 'transformer', 'attention' or 'mlp' [type=literal_error, input_value='mlp-only', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/literal_error |  |  | re-tested as cand_037 |
| cand_005 | cand_001 | set the MLP of block_13 to 3072 neurons; set the MLP of block_14 to 3072 neurons | duplicate | not novel: duplicates cand_001 |  |  |  |
| cand_006 | cand_003 | add a parallel mlp-only branch block_17a from block_17 into block_18, MLP 1536 (starts with zero weight); add a parallel mlp-only branch block_18a from block_18 into block_19, MLP 1536 (starts with zero weight) | formatting_error | OpError: operation 0 (add_parallel_branch) failed: 1 validation error for NodeSpec type   Input should be 'transformer', 'attention' or 'mlp' [type=literal_error, input_value='mlp-only', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/literal_error |  |  | re-tested as cand_048 |
| cand_007 | cand_003 | change the residual width of block_17, block_18, block_19 to 1280 | unsupported | OpError: operation 0 (set_hidden_dim) failed: all nodes in a region must currently share one hidden_dim |  |  | re-tested as cand_044 |
| cand_008 | cand_002 | remove block block_15; add a parallel mlp-only branch block_15a from block_14 into block_15, MLP 1536 (starts with zero weight) | formatting_error | OpError: operation 1 (add_parallel_branch) failed: 1 validation error for NodeSpec type   Input should be 'transformer', 'attention' or 'mlp' [type=literal_error, input_value='mlp-only', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/literal_error |  |  | re-tested as cand_049 |
| cand_010 | root | set MLP widths: block_0 -> 2560, block_1 -> 2560, block_10 -> 3584, block_11 -> 3584, block_12 -> 3584, block_13 -> 3584, block_14 -> 3584, block_15 -> 3584, block_16 -> 3584, block_17 -> 3584, block_2 -> 2560, block_24 -> 2560, block_25 -> 2560, block_26 -> 2560, block_27 -> 2560, block_3 -> 2560 | duplicate | not novel: duplicates cand_000 |  |  |  |
| cand_011 | root | insert a new transformer block block_13b after block_13 (starts as identity) | duplicate | not novel: duplicates cand_001 |  |  |  |
| cand_012 | root | run block_12 -> block_13 -> block_14 -> block_15 up to 2 times (shared weights, re-injecting the loop input) | duplicate | not novel: duplicates cand_002 |  |  |  |
| cand_013 | root | change the residual width of block_10, block_11, block_12, block_13, block_14, block_15, block_16, block_17 to 1280 | duplicate | not novel: duplicates cand_003 |  |  |  |
| cand_020 | cand_002 | make block_12 reuse the weights of block_13; make block_13 reuse the weights of block_14; make block_14 reuse the weights of block_15 | unsupported | OpError: operation 1 (share_weights) failed: ValueError: block_12 already shares block_13's weights |  |  | re-tested as cand_045 |
| cand_021 | cand_002 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes) | duplicate | not novel: duplicates cand_014 |  |  |  |
| cand_023 | cand_002 | add a parallel mlp branch block_15a from block_15 into block_15, MLP 1536 (starts with zero weight) | unsupported | OpError: operation 0 (add_parallel_branch) failed: SpecError: connection graph contains a cycle (use `recurrence` for loops) |  | feedback edges across several blocks (single-block self-feedback is supported by add_feedback) | re-tested as cand_046 |
| cand_030 | cand_001 | run block_13 -> block_14 up to 2 times (shared weights, re-injecting the loop input, adaptive halting) | unsupported | OpError: operation 0 (add_loop) failed: SpecError: loop chain broken: block_14 must take exactly [block_13] as input |  | loops over arbitrary subgraphs (side inputs produced inside the loop) | re-tested as cand_047 |
| cand_032 | cand_017 |  | duplicate | not novel: duplicates cand_017 |  |  |  |
| cand_035 | cand_017 |  | duplicate | not novel: duplicates cand_017 |  |  |  |
| cand_042 | cand_024 | set MLP widths: block_15 -> 2048, block_18 -> 2048, block_2 -> 2048, block_21 -> 2048, block_24 -> 2048, block_27 -> 2048, block_5 -> 2048, block_9 -> 2048 | duplicate | not novel: duplicates cand_024 |  |  |  |
| cand_044 | cand_003 | change the residual width of block_17, block_18, block_19 to 1280 | unsupported (repaired) | OpError: operation 0 (set_hidden_dim) failed: ValueError: all nodes in a region must currently share one hidden_dim | operation 0: the blocks had different current widths; split into 1 width change(s) to 1280 (blocks already at 1280 left as is) -> valid |  |  |
| cand_046 | cand_002 | add a parallel mlp branch block_15a from block_15 into block_15, MLP 1536 (starts with zero weight) | unsupported (repaired) | OpError: operation 0 (add_parallel_branch) failed: SpecError: connection graph contains a cycle (use `recurrence` for loops) | operation 0: a branch from block_15 back into its own input is self-feedback y = f(x + g(y)); expressed as add_feedback (2 unrolled passes, g starts at zero) -> valid | feedback edges across several blocks (single-block self-feedback is supported by add_feedback) |  |
| cand_047 | cand_001 | run block_13 -> block_14 up to 2 times (shared weights, re-injecting the loop input, adaptive halting) | unsupported (repaired) | OpError: operation 0 (add_loop) failed: SpecError: loop chain broken: block_14 must take block_13 as its main input | operation 0: loop over the contiguous region block_13..block_14 (including block_13b, which sits between the named blocks) -> valid | loops over arbitrary subgraphs (side inputs produced inside the loop) |  |
| cand_049 | cand_002 | remove block block_15; add a parallel mlp branch block_15a from block_14 into block_15, MLP 1536 (starts with zero weight) | incorrectly_specified (repaired) | OpError: operation 1 (add_parallel_branch) failed: ValueError: 'block_15' is not a node with inputs in this graph (nodes: block_0, block_1, block_2, block_3, block_4, block_5, block_6, block_7, block_8, block_9, block_10, block_11, block_12, block_13, block_14, block_15a, block_16, block_17, block_18, block_19, block_20, block_21, block_22, block_23, block_24, block_25, block_26, block_27) | operation 1: block_15 was removed by operation 0; its successor block_16 now takes that role -> valid |  |  |
| cand_059 | cand_055 | make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 2 passes) | incorrectly_specified | OpError: operation 0 (make_loop_adaptive) failed: ValueError: no loop starts at block_12 |  |  | re-checked with engine v4: OpError: operation 0 (make_loop_adaptive) failed: ValueError: no loop starts at block_12 |
| cand_060 | cand_055 |  | formatting_error | ValidationError: 160 validation errors for ArchitectureSpec nodes.0.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.0.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.0.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.0.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.0.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='embedding', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_0', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.2.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.2.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.2.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.2.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.2.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_1', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.3.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.3.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.3.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.3.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.3.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_2', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.4.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.4.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.4.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.4.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.4.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_3', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.5.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.5.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.5.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.5.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.5.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_4', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.6.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.6.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.6.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.6.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.6.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_5', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.7.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.7.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.7.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.7.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.7.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_6', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.8.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.8.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.8.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.8.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.8.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_7', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.9.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.9.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.9.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.9.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.9.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_8', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.10.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.10.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.10.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.10.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.10.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_9', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.11.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.11.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.11.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.11.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.11.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_10', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.12.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1280, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.12.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=1536, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.12.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.12.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.12.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_11', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.13.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1536, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.13.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_12', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.14.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1280, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.14.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=2048, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.14.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.14.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.14.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_12', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.15.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1280, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.15.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=1536, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.15.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.15.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.15.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_13', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.16.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1280, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.16.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=1536, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.16.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.16.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.16.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_14', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.17.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1536, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.17.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_15', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.18.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1280, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.18.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=2048, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.18.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.18.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.18.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_15', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.19.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.19.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.19.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.19.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.19.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_16', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.20.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.20.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.20.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.20.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.20.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_17', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.21.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.21.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.21.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.21.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.21.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_18', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.22.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.22.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.22.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.22.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.22.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_19', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.23.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.23.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.23.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.23.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.23.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_20', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.24.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.24.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.24.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.24.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.24.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_21', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.25.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.25.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.25.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.25.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.25.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_22', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.26.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.26.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.26.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.26.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.26.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_23', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.27.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.27.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.27.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.27.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.27.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_24', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.28.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.28.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.28.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.28.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.28.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_25', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.29.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.29.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.29.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.29.kv_heads   Extra inputs are not permitted [type=extra_forbidden, input_value=8, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.29.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_26', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden connections.0.from   Field required [type=missing, input_value={'src': 'block_12', 'dst': 'block_12_feedback'}, input_type=dict]     For further information visit https://errors.pydantic.dev/2.14/v/missing connections.0.to   Field required [type=missing, input_value={'src': 'block_12', 'dst': 'block_12_feedback'}, input_type=dict]     For further information visit https://errors.pydantic.dev/2.14/v/missing connections.0.src   Extra inputs are not permitted [type=extra_forbidden, input_value='block_12', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden connections.0.dst   Extra inputs are not permitted [type=extra_forbidden, input_value='block_12_feedback', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden connections.1.from   Field required [type=missing, input_value={'src': 'block_12_feedback', 'dst': 'block_13'}, input_type=dict]     For further information visit https://errors.pydantic.dev/2.14/v/missing connections.1.to   Field required [type=missing, input_value={'src': 'block_12_feedback', 'dst': 'block_13'}, input_type=dict]     For further information visit https://errors.pydantic.dev/2.14/v/missing connections.1.src   Extra inputs are not permitted [type=extra_forbidden, input_value='block_12_feedback', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden connections.1.dst   Extra inputs are not permitted [type=extra_forbidden, input_value='block_13', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden connections.2.from   Field required [type=missing, input_value={'src': 'block_15', 'dst': 'block_15_feedback'}, input_type=dict]     For further information visit https://errors.pydantic.dev/2.14/v/missing connections.2.to   Field required [type=missing, input_value={'src': 'block_15', 'dst': 'block_15_feedback'}, input_type=dict]     For further information visit https://errors.pydantic.dev/2.14/v/missing connections.2.src   Extra inputs are not permitted [type=extra_forbidden, input_value='block_15', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden connections.2.dst   Extra inputs are not permitted [type=extra_forbidden, input_value='block_15_feedback', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden connections.3.from   Field required [type=missing, input_value={'src': 'block_10', 'dst': 'block_12'}, input_type=dict]     For further information visit https://errors.pydantic.dev/2.14/v/missing connections.3.to   Field required [type=missing, input_value={'src': 'block_10', 'dst': 'block_12'}, input_type=dict]     For further information visit https://errors.pydantic.dev/2.14/v/missing connections.3.src   Extra inputs are not permitted [type=extra_forbidden, input_value='block_10', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden connections.3.dst   Extra inputs are not permitted [type=extra_forbidden, input_value='block_12', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden |  |  | re-checked with engine v4: SpecError: nodes do not contribute to the output: ['block_15_feedback'] |
| cand_063 | cand_056 |  | formatting_error | ValidationError: 351 validation errors for ArchitectureSpec nodes.0.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.0.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.0.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.0.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='embedding', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_0', input_type=str]     F... [65702 more characters] |  |  | re-checked with engine v4: SpecError: too many nodes (100 > 64) |
| cand_064 | cand_056 | change the residual width of block_12, block_13, block_14 to 1024 | duplicate | not novel: duplicates cand_056 |  |  |  |
| cand_067 | root |  | formatting_error | ValidationError: 220 validation errors for ArchitectureSpec nodes.0.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.0.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.0.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.0.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='embedding', input_type=str]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.hidden   Extra inputs are not permitted [type=extra_forbidden, input_value=1024, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.mlp   Extra inputs are not permitted [type=extra_forbidden, input_value=3072, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.heads   Extra inputs are not permitted [type=extra_forbidden, input_value=16, input_type=int]     For further information visit https://errors.pydantic.dev/2.14/v/extra_forbidden nodes.1.inputs   Extra inputs are not permitted [type=extra_forbidden, input_value='block_0', input_type=str]     F... [41243 more characters] |  |  | re-checked with engine v4: not novel: duplicates root |
| cand_068 | root |  | duplicate | not novel: duplicates root |  |  |  |
| cand_075 | cand_058 |  | incorrectly_specified | SpecError: node block_0 has no input |  |  |  |
| cand_084 | cand_077 | make block_13 reuse the weights of block_12 | incorrectly_specified | OpError: operation 0 (share_weights) failed: SpecError: block_13: share_with target block_12 has a different shape |  |  |  |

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
| Novelty | 0.019 vs original (mechanisms 0.0035, topology 0.0345; structural, before training) |
| Lineage depth | 1 generations, 1 accumulated changes |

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
| Novelty | 0.232 vs original (mechanisms 0.135, topology 0.3284; structural, before training) |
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
| Novelty | 0.284 vs original (mechanisms 0.2407, topology 0.3284; active mechanisms only) |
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
| Novelty | 0.357 vs original (mechanisms 0.0802, topology 0.6341; active mechanisms only) |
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
| Novelty | 0.285 vs original (mechanisms 0.0639, topology 0.5067; active mechanisms only) |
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
| Novelty | 0.392 vs original (mechanisms 0.2377, topology 0.5455; active mechanisms only) |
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
| Novelty | 0.342 vs original (mechanisms 0.0833, topology 0.6; active mechanisms only) |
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
| Novelty | 0.234 vs original (mechanisms 0.14, topology 0.3284; active mechanisms only) |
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
| Novelty | 0.612 vs original (mechanisms 0.2855, topology 0.9384; active mechanisms only) |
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
| Novelty | 0.414 vs original (mechanisms 0.0198, topology 0.8085; active mechanisms only) |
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
| Novelty | 0.410 vs original (mechanisms 0.0113, topology 0.8085; active mechanisms only) |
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
| Novelty | 0.412 vs original (mechanisms 0.0156, topology 0.8085; active mechanisms only) |
| Lineage depth | 2 generations, 4 accumulated changes |
| Cumulative | vs original +0.0478; vs unchanged model on the lineage's compute +0.0709 (+2.98%); inference FLOPs +0.0% vs original |
| Mechanism activity | merge:block_12:block_10=0.00, merge:block_19:block_17=0.00, merge:block_6:block_4=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4795 | 2.4795 | -0.0000 | — | — |
| B: after short healing | 2.4705 | 2.4705 | +0.0000 | +0.0000 | +0.0716 |
| C: after extended training | 2.4467 | 2.4467 | +0.0000 | +0.0000 | +0.0478 |

#### cand_028

![architecture of cand_028](charts/arch_cand_028.svg)

**Changes the architect made:**

- make block_13b reuse the weights of block_13

**Exact structural difference from the parent:**

- block_13b: share_with None -> block_13

| | |
|---|---|
| Parent | cand_001 |
| Status | rejected — gap at C +0.0026 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 596,049,920 (+0.0% vs original) |
| Inference FLOPs/token | 1.345 G (+0.0% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 27,462 tokens/s |
| Cost | $0.490 |
| Why | transplant_damage (weight migration): weight transplant cost +0.0460 at A but healing closed it (+0.0026); the architecture itself is not worse at this scale |
| Measured on GPU | 137,255 inference tokens/s, 4.6 GB peak |
| Healing check | transplant cost +0.0460 at A, recovered to +0.0205 at B: extended to C before judging the architecture |
| Novelty | 0.083 vs original (mechanisms 0.034, topology 0.1311; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original -0.0148; vs unchanged model on the lineage's compute +0.0103 (+0.43%); inference FLOPs +2.7% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4213 | 2.3753 | +0.0460 | — | — |
| B: after short healing | 2.3979 | 2.3773 | +0.0205 | +0.0205 | -0.0011 |
| C: after extended training | 2.3842 | 2.3815 | +0.0026 | +0.0026 | -0.0148 |

#### cand_029

![architecture of cand_029](charts/arch_cand_029.svg)

**Changes the architect made:**

- insert a new mlp block block_13a after block_13 (starts as identity)

**Exact structural difference from the parent:**

- added block block_13a: mlp, hidden 1024, MLP 1536
- inputs of block_13b: block_13 -> block_13a

| | |
|---|---|
| Parent | cand_001 |
| Status | rejected — gap at B +0.0004 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 616,500,480 (+3.4% vs original) |
| Inference FLOPs/token | 1.354 G (+0.7% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 26,744 tokens/s |
| Cost | $0.132 |
| Why | no_effect (architecture): started level (+0.0000) and stayed level (+0.0004): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 136,008 inference tokens/s, 4.8 GB peak |
| Novelty | 0.303 vs original (mechanisms 0.0298, topology 0.5763; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original -0.0212; vs unchanged model on the lineage's compute +0.0022 (+0.09%); inference FLOPs +3.4% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3753 | 2.3753 | +0.0000 | — | — |
| B: after short healing | 2.3777 | 2.3773 | +0.0004 | +0.0004 | -0.0212 |
| C: after extended training | not reached | | | | |

#### cand_031

![architecture of cand_031](charts/arch_cand_031.svg)

**Changes the architect made:**

- replace the whole graph with a new architecture

**Exact structural difference from the parent:**

- added block block_13a: mlp, hidden 1024, MLP 1536, heads 16/8
- block_4: type transformer -> mlp, intermediate_dim 3072 -> 1536
- inputs of block_13b: block_13 -> block_13a
- new loop over block_13 -> block_13a -> block_13b x2 (shared weights, input re-injected)

| | |
|---|---|
| Parent | cand_001 |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 605,490,178 (+1.6% vs original) |
| Inference FLOPs/token | 1.409 G (+4.8% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 26,258 tokens/s |
| Cost | $0.149 |
| Why | architecture_worse (architecture): started +0.1910 behind and stopped catching up (+0.1153): the structure (or its transplant) is not recovering |
| Measured on GPU | 129,877 inference tokens/s, 4.8 GB peak |
| Novelty | 0.416 vs original (mechanisms 0.2567, topology 0.5763; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original +0.0937; vs unchanged model on the lineage's compute +0.1171 (+4.93%); inference FLOPs +7.6% vs original |
| Mechanism activity | loop:block_13=1.00, reinject:block_13=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5663 | 2.3753 | +0.1910 | — | — |
| B: after short healing | 2.4926 | 2.3773 | +0.1153 | +0.1152 | +0.0937 |
| C: after extended training | not reached | | | | |

#### cand_033

![architecture of cand_033](charts/arch_cand_033.svg)

**Changes the architect made:**

- add a parallel mlp branch block_2b from block_2 into block_3, MLP 1536 (starts with zero weight)
- add a parallel mlp branch block_2c from block_2 into block_3, MLP 1536 (starts with zero weight)

**Exact structural difference from the parent:**

- added block block_2c: mlp, hidden 1024, MLP 1536
- added block block_2b: mlp, hidden 1024, MLP 1536
- inputs of block_3: block_2+block_2a -> block_2+block_2a+block_2b+block_2c (weighted)

| | |
|---|---|
| Parent | cand_017 |
| Status | rejected — gap at B -0.0002 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 644,291,588 (+8.1% vs original) |
| Inference FLOPs/token | 1.406 G (+1.4% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 27,311 tokens/s |
| Cost | $0.149 |
| Do the results support the reasoning? | untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B -0.0050, measured -0.0002 |
| Why | no_effect (architecture): started level (-0.0000) and stayed level (-0.0002): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 135,082 inference tokens/s, 4.7 GB peak |
| Novelty | 0.289 vs original (mechanisms 0.0716, topology 0.5067; active mechanisms only) |
| Lineage depth | 3 generations, 4 accumulated changes |
| Cumulative | vs original -0.0209; vs unchanged model on the lineage's compute +0.0032 (+0.13%); inference FLOPs +7.4% vs original |
| Mechanism activity | merge:block_3:block_2a=0.00, merge:block_3:block_2b=0.00, merge:block_3:block_2c=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3778 | 2.3778 | -0.0000 | — | — |
| B: after short healing | 2.3780 | 2.3782 | -0.0002 | -0.0002 | -0.0209 |
| C: after extended training | not reached | | | | |

#### cand_034

![architecture of cand_034](charts/arch_cand_034.svg)

**Changes the architect made:**

- run block_10 -> block_11 -> block_12 up to 3 times (shared weights, re-injecting the loop input)

**Exact structural difference from the parent:**

- new loop over block_10 -> block_11 -> block_12 x3 (shared weights, input re-injected)

| | |
|---|---|
| Parent | cand_017 |
| Status | rejected — gap at C +0.0480 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 634,852,355 (+6.5% vs original) |
| Inference FLOPs/token | 1.648 G (+18.8% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 23,064 tokens/s |
| Cost | $0.577 |
| Do the results support the reasoning? | untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B -0.0050, measured +0.1042 |
| Why | healing_incomplete (healing): weight transplant cost +0.2312; 79% recovered and still closing (+0.0480 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 110,384 inference tokens/s, 4.7 GB peak |
| Healing check | transplant cost +0.2312 at A, recovered to +0.1042 at B: extended to C before judging the architecture |
| Novelty | 0.350 vs original (mechanisms 0.1936, topology 0.5067; active mechanisms only) |
| Lineage depth | 3 generations, 3 accumulated changes |
| Cumulative | vs original +0.0232; vs unchanged model on the lineage's compute +0.0483 (+2.03%); inference FLOPs +25.9% vs original |
| Mechanism activity | loop:block_10=0.24, merge:block_3:block_2a=0.00, reinject:block_10=0.02 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.6090 | 2.3778 | +0.2312 | — | — |
| B: after short healing | 2.4824 | 2.3782 | +0.1042 | +0.1053 | +0.0835 |
| C: after extended training | 2.4222 | 2.3742 | +0.0480 | +0.0468 | +0.0232 |

#### cand_036

![architecture of cand_036](charts/arch_cand_036.svg)

**Changes the architect made:**

- make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes)

**Exact structural difference from the parent:**

- loop over block_12 -> block_13 -> block_14 -> block_15: 2 -> 3 iterations

| | |
|---|---|
| Parent | cand_009 |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 592,905,218 (-0.5% vs original) |
| Inference FLOPs/token | 1.576 G (+9.5% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 22,899 tokens/s |
| Cost | $0.154 |
| Observed | block_15 loopchg = 0.31 [verified] — Loop change per iteration is relatively low, suggesting potential for refinement; block_12 grad = 2.36 [verified] — High gradient norm indicates active learning in this block; block_12 params = 592904193 [verified] — Total parameters are near the upper limit, so any new mechanism must be efficient |
| Why it should help | Increasing the number of loop iterations and making the loop adaptive could allow the model to refine its computation for more complex tokens, improving performance. |
| How the operation implements it | The loop over blocks 12-15 is currently fixed with 2 iterations. Making this loop adaptive allows the model to dynamically decide how many passes are needed per token, which could improve efficiency and performance. |
| Prediction | gap_B < 0.0038; validates if: The adaptive loop reduces the validation loss gap to the control after healing.; invalidates if: The adaptive loop does not improve the validation loss gap. |
| Do the results support the reasoning? | no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0507 (predicted < +0.0038); predicted gap at B +0.0050, measured +0.0507 |
| Why | architecture_worse (architecture): started +0.0876 behind and stopped catching up (+0.0507): the structure (or its transplant) is not recovering |
| Measured on GPU | 109,243 inference tokens/s, 4.6 GB peak |
| Novelty | 0.287 vs original (mechanisms 0.2461, topology 0.3284; active mechanisms only) |
| Lineage depth | 3 generations, 4 accumulated changes |
| Cumulative | vs original +0.0703; vs unchanged model on the lineage's compute +0.0883 (+3.71%); inference FLOPs +20.3% vs original |
| Mechanism activity | loop:block_12=1.00, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5124 | 2.4248 | +0.0876 | — | — |
| B: after short healing | 2.4692 | 2.4185 | +0.0507 | +0.0508 | +0.0703 |
| C: after extended training | not reached | | | | |

#### cand_037

![architecture of cand_037](charts/arch_cand_037.svg)

**Changes the architect made:**

- remove block block_13b
- add a parallel mlp branch block_13a from block_13 into block_14, MLP 1536 (starts with zero weight)

**Exact structural difference from the parent:**

- added block block_13a: mlp, hidden 1024, MLP 1536
- removed block block_13b
- inputs of block_14: block_13b -> block_13+block_13a (weighted)

| | |
|---|---|
| Parent | cand_001 |
| Status | promoted — beats control by 0.0076 at C (threshold 0.0038); NOT validated across seeds (gaps -0.0076, -0.0001, -0.0002) |
| Weight migration | approximate |
| Parameters | 600,769,538 (+0.8% vs original) |
| Inference FLOPs/token | 1.319 G (-1.9% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 27,866 tokens/s |
| Cost | $1.360 |
| Do the results support the reasoning? | untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B -0.0001, measured +0.0000 |
| Why | improved (decision): not validated across seeds |
| Measured on GPU | 141,200 inference tokens/s, 4.6 GB peak |
| Novelty | 0.006 vs original (mechanisms 0.0115, topology 0.0; active mechanisms only) |
| Lineage depth | 2 generations, 3 accumulated changes |
| Cumulative | vs original -0.0250; vs unchanged model on the lineage's compute +0.0001 (+0.00%); inference FLOPs +0.7% vs original |
| Mechanism activity | merge:block_14:block_13a=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3752 | 2.3753 | -0.0000 | — | — |
| B: after short healing | 2.3774 | 2.3773 | +0.0000 | +0.0001 | -0.0216 |
| C: after extended training | 2.3739 | 2.3815 | -0.0076 | -0.0075 | -0.0250 |

Seed gaps at C: -0.0076, -0.0001, -0.0002 — not validated

#### cand_038

![architecture of cand_038](charts/arch_cand_038.svg)

**Changes the architect made:**

- insert block_12a, a copy of block_12, right after it
- set the MLP of block_12 to 1536 neurons

**Exact structural difference from the parent:**

- added block block_12a: transformer, hidden 1024, MLP 2560, heads 16/8
- block_12: intermediate_dim 2560 -> 1536
- inputs of block_13: block_12 -> block_12a
- new loop over block_12 -> block_12a -> block_13 -> block_14 -> block_15 x2 (shared weights, input re-injected)
- loop over block_12 -> block_13 -> block_14 -> block_15 removed

| | |
|---|---|
| Parent | cand_009 |
| Status | rejected — gap at C +0.0128 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 603,916,545 (+1.3% vs original) |
| Inference FLOPs/token | 1.492 G (+3.6% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 24,285 tokens/s |
| Cost | $0.579 |
| Observed | block_12 util = 1 [verified] — MLP utilization is near 100%, indicating potential for optimization; block_12 attn = 0.0949 [verified] — Attention contribution is low, suggesting the block is heavily dependent on MLP; block_12 params = 592904193 [verified] — Total parameters are near the upper limit, so new mechanisms must be efficient |
| Why it should help | Reducing the MLP width in the block and duplicating it may allow the model to learn complementary features, improving performance without excessive computation. |
| How the operation implements it | Duplicating the block and reducing the MLP width may allow the model to explore alternative representations, reducing redundant computation and improving overall efficiency. |
| Prediction | gap_B < 0.0038; validates if: The duplicated block with reduced MLP width improves the validation loss gap to the control after healing.; invalidates if: The duplicated block does not improve the validation loss gap. |
| Do the results support the reasoning? | no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0360 (predicted < +0.0038); predicted gap at B +0.0080, measured +0.0360 |
| Why | healing_incomplete (healing): weight transplant cost +0.1068; 88% recovered and still closing (+0.0128 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 118,254 inference tokens/s, 4.7 GB peak |
| Healing check | transplant cost +0.1068 at A, recovered to +0.0360 at B: extended to C before judging the architecture |
| Novelty | 0.246 vs original (mechanisms 0.1452, topology 0.3478; active mechanisms only) |
| Lineage depth | 3 generations, 5 accumulated changes |
| Cumulative | vs original +0.0134; vs unchanged model on the lineage's compute +0.0377 (+1.59%); inference FLOPs +13.9% vs original |
| Mechanism activity | loop:block_12=0.24, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5316 | 2.4248 | +0.1068 | — | — |
| B: after short healing | 2.4545 | 2.4185 | +0.0360 | +0.0361 | +0.0555 |
| C: after extended training | 2.4124 | 2.3995 | +0.0128 | +0.0128 | +0.0134 |

#### cand_039

![architecture of cand_039](charts/arch_cand_039.svg)

**Changes the architect made:**

- add a skip connection block_10 -> block_12 (starts with zero weight)

**Exact structural difference from the parent:**

- inputs of block_12: block_11 -> block_11+block_10 (weighted)

| | |
|---|---|
| Parent | cand_009 |
| Status | rejected — gap at C -0.0006 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 592,904,195 (-0.5% vs original) |
| Inference FLOPs/token | 1.439 G (+0.0% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 25,403 tokens/s |
| Cost | $0.526 |
| Observed | block_12 grad = 2.36 [verified] — High gradient norm indicates active learning in this block; block_10 util = 0.438 [verified] — Block 10 has lower utilization, suggesting potential for information reuse; block_12 params = 592904193 [verified] — Total parameters are near the upper limit, so new mechanisms must be efficient |
| Why it should help | Adding a residual connection from block 10 to block 12 may allow the model to reuse information more efficiently, improving performance. |
| How the operation implements it | Adding a residual connection from block 10 to block 12 may allow the model to reuse information more efficiently, reducing redundant computation and improving overall performance. |
| Prediction | gap_B < 0.0038; validates if: The residual connection from block 10 to block 12 improves the validation loss gap to the control after healing.; invalidates if: The residual connection does not improve the validation loss gap. |
| Do the results support the reasoning? | yes — evidence: 3 of 3 cited numbers verified; supported: gap_B = -0.0001 (predicted < +0.0038); predicted gap at B +0.0040, measured -0.0001 |
| Why | no_effect (architecture): started level (+0.0002) and stayed level (-0.0006): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 124,993 inference tokens/s, 4.6 GB peak |
| Novelty | 0.232 vs original (mechanisms 0.135, topology 0.3284; active mechanisms only) |
| Lineage depth | 3 generations, 4 accumulated changes |
| Cumulative | vs original -0.0000; vs unchanged model on the lineage's compute +0.0242 (+1.02%); inference FLOPs +9.9% vs original |
| Mechanism activity | loop:block_12=0.27, merge:block_12:block_10=0.01, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4250 | 2.4248 | +0.0002 | — | — |
| B: after short healing | 2.4183 | 2.4185 | -0.0001 | -0.0001 | +0.0194 |
| C: after extended training | 2.3989 | 2.3995 | -0.0006 | -0.0006 | -0.0000 |

#### cand_040

![architecture of cand_040](charts/arch_cand_040.svg)

**Changes the architect made:**

- make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes)

**Exact structural difference from the parent:**

- loop over block_12: 2 -> 3 iterations

| | |
|---|---|
| Parent | cand_024 |
| Status | rejected — gap at B +0.0147 (threshold 0.0038) |
| Weight migration | approximate |
| Parameters | 512,677,634 (-14.0% vs original) |
| Inference FLOPs/token | 1.130 G (+1.1% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 34,563 tokens/s |
| Cost | $0.119 |
| Observed | block_12 loopchg = 0.104 [verified] — Indicates the loop in block_12 has a significant impact per iteration.; block_12 gap_C = 0.399 [not found] — High validation loss gap at point C suggests the loop in block_12 may be suboptimal. |
| Why it should help | The loop in block_12 contributes to the validation loss gap due to fixed iteration counts. Making it adaptive allows the model to dynamically optimize loop passes, potentially improving performance. |
| How the operation implements it | Implementing adaptive looping on block_12 allows the model to learn the optimal number of passes per token, reducing unnecessary computation and potentially improving convergence. |
| Prediction | gap_B < 0.0038; validates if: The adaptive loop reduces the validation loss gap after healing.; invalidates if: The validation loss gap increases or remains the same after healing. |
| Do the results support the reasoning? | no — evidence: 1 of 2 cited numbers verified, 1 not found; refuted: gap_B = +0.0147 (predicted < +0.0038); predicted gap at B +0.3000, measured +0.0147 |
| Why | architecture_worse (architecture): started +0.0269 behind and stopped catching up (+0.0147): the structure (or its transplant) is not recovering |
| Measured on GPU | 185,685 inference tokens/s, 4.1 GB peak |
| Novelty | 0.621 vs original (mechanisms 0.304, topology 0.9384; active mechanisms only) |
| Lineage depth | 3 generations, 3 accumulated changes |
| Cumulative | vs original +0.4542; vs unchanged model on the lineage's compute +0.4773 (+20.09%); inference FLOPs -13.7% vs original |
| Mechanism activity | loop:block_12=1.00, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.8726 | 2.8457 | +0.0269 | — | — |
| B: after short healing | 2.8532 | 2.8385 | +0.0147 | +0.0147 | +0.4542 |
| C: after extended training | not reached | | | | |

#### cand_041

![architecture of cand_041](charts/arch_cand_041.svg)

**Changes the architect made:**

- set the MLP of block_12 to 2048 neurons
- remove block block_12
- insert a new attention block block_12a after block_11 (starts as identity)

**Exact structural difference from the parent:**

- added block block_12a: attention, hidden 1024, heads 16/8
- removed block block_12
- inputs of block_13: block_12 -> block_12a
- loop over block_12 removed

| | |
|---|---|
| Parent | cand_024 |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 512,676,864 (-14.0% vs original) |
| Inference FLOPs/token | 1.109 G (-0.8% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 35,174 tokens/s |
| Cost | $0.118 |
| Observed | block_12 util = 0.999 [verified] — Indicates block_12 is heavily utilized and may be computationally expensive.; block_12 gap_C = 0.399 [not found] — High validation loss gap at point C suggests the block may be suboptimal. |
| Why it should help | Replacing block_12 with an attention-only block may reduce computational overhead and improve the validation loss gap by leveraging attention mechanisms effectively. |
| How the operation implements it | Replacing the MLP-only loop block with an attention-only block reduces the computational complexity and allows the model to process information more efficiently. |
| Prediction | gap_B < 0.0038; validates if: The validation loss gap decreases after healing.; invalidates if: The validation loss gap increases or remains the same after healing. |
| Do the results support the reasoning? | no — evidence: 1 of 2 cited numbers verified, 1 not found; refuted: gap_B = +0.0232 (predicted < +0.0038); predicted gap at B +0.3500, measured +0.0232 |
| Why | architecture_worse (architecture): started +0.0394 behind and stopped catching up (+0.0232): the structure (or its transplant) is not recovering |
| Measured on GPU | 187,903 inference tokens/s, 4.0 GB peak |
| Novelty | 0.531 vs original (mechanisms 0.1245, topology 0.9384; active mechanisms only) |
| Lineage depth | 3 generations, 5 accumulated changes |
| Cumulative | vs original +0.4628; vs unchanged model on the lineage's compute +0.4859 (+20.45%); inference FLOPs -15.3% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.8851 | 2.8457 | +0.0394 | — | — |
| B: after short healing | 2.8617 | 2.8385 | +0.0232 | +0.0232 | +0.4628 |
| C: after extended training | not reached | | | | |

#### cand_043

![architecture of cand_043](charts/arch_cand_043.svg)

**Changes the architect made:**

- add a skip connection block_10 -> block_12 (starts with zero weight)

**Exact structural difference from the parent:**

- inputs of block_12: block_11 -> block_11+block_10 (weighted)

| | |
|---|---|
| Parent | cand_024 |
| Status | rejected — gap at C -0.0003 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 512,677,636 (-14.0% vs original) |
| Inference FLOPs/token | 1.118 G (+0.0% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 34,488 tokens/s |
| Cost | $0.438 |
| Observed | block_12 loopchg = 0.104 [verified] — Indicates the loop in block_12 may benefit from additional context.; block_12 gap_C = 0.399 [not found] — High validation loss gap at point C suggests the loop in block_12 may be suboptimal.; block_10 attn = 0.245 [verified] — Block_10 has a moderate attention contribution, suggesting it may provide useful context to block_12. |
| Why it should help | Adding a skip connection from block_10 to block_12 may provide additional context to the loop in block_12, improving its effectiveness and reducing the validation loss gap. |
| How the operation implements it | Adding a skip connection from block_10 to block_12 allows the loop in block_12 to access additional context from block_10, potentially improving its effectiveness. |
| Prediction | gap_B < 0.0038; validates if: The validation loss gap decreases after healing.; invalidates if: The validation loss gap increases or remains the same after healing. |
| Do the results support the reasoning? | yes — evidence: 2 of 3 cited numbers verified, 1 not found; supported: gap_B = -0.0000 (predicted < +0.0038); predicted gap at B +0.3000, measured -0.0000 |
| Why | no_effect (architecture): started level (+0.0001) and stayed level (-0.0003): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 180,981 inference tokens/s, 4.1 GB peak |
| Novelty | 0.612 vs original (mechanisms 0.2855, topology 0.9384; active mechanisms only) |
| Lineage depth | 3 generations, 3 accumulated changes |
| Cumulative | vs original +0.3897; vs unchanged model on the lineage's compute +0.4147 (+17.47%); inference FLOPs -14.7% vs original |
| Mechanism activity | loop:block_12=1.00, merge:block_12:block_10=0.01, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.8458 | 2.8457 | +0.0001 | — | — |
| B: after short healing | 2.8385 | 2.8385 | -0.0000 | -0.0000 | +0.4395 |
| C: after extended training | 2.7887 | 2.7890 | -0.0003 | -0.0003 | +0.3897 |

#### cand_044

![architecture of cand_044](charts/arch_cand_044.svg)

**Changes the architect made:**

- change the residual width of block_18, block_19 to 1280

**Exact structural difference from the parent:**

- block_18: hidden_dim 1024 -> 1280
- block_19: hidden_dim 1024 -> 1280
- inputs of block_18: block_17 -> block_17 with projection

| | |
|---|---|
| Parent | cand_003 |
| Status | rejected — gap at C +0.0016 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 639,636,480 (+7.3% vs original) |
| Inference FLOPs/token | 1.397 G (+1.4% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 27,196 tokens/s |
| Cost | $0.726 |
| Do the results support the reasoning? | untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B -0.0000, measured +0.0015 |
| Why | no_effect (architecture): started level (-0.0001) and stayed level (+0.0016): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 135,920 inference tokens/s, 4.6 GB peak |
| Novelty | 0.324 vs original (mechanisms 0.0664, topology 0.5823; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original -0.0232; vs unchanged model on the lineage's compute +0.0017 (+0.07%); inference FLOPs +6.7% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3755 | 2.3755 | -0.0001 | — | — |
| B: after short healing | 2.3792 | 2.3778 | +0.0015 | +0.0015 | -0.0197 |
| C: after extended training | 2.3758 | 2.3742 | +0.0016 | +0.0016 | -0.0232 |

#### cand_045

![architecture of cand_045](charts/arch_cand_045.svg)

**Changes the architect made:**

- make block_12 reuse the weights of block_13
- make block_13 reuse the weights of block_14
- make block_14 reuse the weights of block_15

**Exact structural difference from the parent:**

- block_12: share_with None -> block_15
- block_13: share_with None -> block_15
- block_14: share_with None -> block_15

| | |
|---|---|
| Parent | cand_002 |
| Status | rejected — gap at C +0.1958 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 548,857,089 (-7.9% vs original) |
| Inference FLOPs/token | 1.452 G (+0.0% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 25,642 tokens/s |
| Cost | $0.736 |
| Do the results support the reasoning? | untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B +0.0300, measured +0.5544 |
| Why | healing_incomplete (healing): weight transplant cost +4.4526; 96% recovered and still closing (+0.1958 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 125,813 inference tokens/s, 4.3 GB peak |
| Healing check | transplant cost +4.4526 at A, recovered to +0.5544 at B: extended to C before judging the architecture |
| Novelty | 0.275 vs original (mechanisms 0.2222, topology 0.3284; active mechanisms only) |
| Lineage depth | 2 generations, 4 accumulated changes |
| Cumulative | vs original +0.1896; vs unchanged model on the lineage's compute +0.2135 (+8.99%); inference FLOPs +10.9% vs original |
| Mechanism activity | loop:block_12=0.19, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 6.8766 | 2.4240 | +4.4526 | — | — |
| B: after short healing | 2.9690 | 2.4146 | +0.5544 | +0.5544 | +0.5700 |
| C: after extended training | 2.5885 | 2.3928 | +0.1958 | +0.1958 | +0.1896 |

#### cand_046

![architecture of cand_046](charts/arch_cand_046.svg)

**Changes the architect made:**

- self-feedback on block_15: new mlp block block_15a, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)

**Exact structural difference from the parent:**

- added block block_15a: mlp, hidden 1024, MLP 1536
- self-feedback on block_15 via block_15a, 2 passes

| | |
|---|---|
| Parent | cand_002 |
| Status | rejected — gap at C -0.0002 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 600,769,537 (+0.8% vs original) |
| Inference FLOPs/token | 1.542 G (+6.2% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 24,009 tokens/s |
| Cost | $0.766 |
| Do the results support the reasoning? | untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B +0.0320, measured +0.0000 |
| Why | no_effect (architecture): started level (-0.0000) and stayed level (-0.0002): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 110,204 inference tokens/s, 4.6 GB peak |
| Novelty | 0.235 vs original (mechanisms 0.1411, topology 0.3284; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original -0.0064; vs unchanged model on the lineage's compute +0.0177 (+0.74%); inference FLOPs +17.8% vs original |
| Mechanism activity | feedback:block_15=0.00, loop:block_12=0.28, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4240 | 2.4240 | -0.0000 | — | — |
| B: after short healing | 2.4146 | 2.4146 | +0.0000 | +0.0000 | +0.0157 |
| C: after extended training | 2.3926 | 2.3928 | -0.0002 | -0.0008 | -0.0064 |

#### cand_047

![architecture of cand_047](charts/arch_cand_047.svg)

**Changes the architect made:**

- run block_13 -> block_13b -> block_14 up to 2 times (shared weights, re-injecting the loop input, adaptive halting)

**Exact structural difference from the parent:**

- new loop over block_13 -> block_13b -> block_14 x2 (shared weights, input re-injected)

| | |
|---|---|
| Parent | cand_001 |
| Status | rejected — gap at C +0.0046 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 611,781,890 (+2.6% vs original) |
| Inference FLOPs/token | 1.452 G (+8.0% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 25,585 tokens/s |
| Cost | $0.728 |
| Do the results support the reasoning? | untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B -0.0003, measured +0.0260 |
| Why | healing_incomplete (healing): weight transplant cost +0.0592; 92% recovered and still closing (+0.0046 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 124,030 inference tokens/s, 4.8 GB peak |
| Healing check | transplant cost +0.0592 at A, recovered to +0.0260 at B: extended to C before judging the architecture |
| Novelty | 0.236 vs original (mechanisms 0.2253, topology 0.2462; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original -0.0128; vs unchanged model on the lineage's compute +0.0121 (+0.51%); inference FLOPs +10.9% vs original |
| Mechanism activity | loop:block_13=1.00, reinject:block_13=0.02 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4345 | 2.3753 | +0.0592 | — | — |
| B: after short healing | 2.4033 | 2.3773 | +0.0260 | +0.0259 | +0.0044 |
| C: after extended training | 2.3862 | 2.3815 | +0.0046 | +0.0051 | -0.0128 |

#### cand_048

![architecture of cand_048](charts/arch_cand_048.svg)

**Changes the architect made:**

- add a parallel mlp branch block_17a from block_17 into block_18, MLP 1536 (starts with zero weight)
- add a parallel mlp branch block_18a from block_18 into block_19, MLP 1536 (starts with zero weight)

**Exact structural difference from the parent:**

- added block block_17a: mlp, hidden 1280, MLP 1536
- added block block_18a: mlp, hidden 1024, MLP 1536
- inputs of block_18: block_17 -> block_17+block_17a (weighted)
- inputs of block_19: block_18 -> block_18+block_18a (weighted)

| | |
|---|---|
| Parent | cand_003 |
| Status | rejected — gap at C +0.0001 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 642,062,596 (+7.7% vs original) |
| Inference FLOPs/token | 1.401 G (+1.7% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 26,942 tokens/s |
| Cost | $0.729 |
| Do the results support the reasoning? | untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B -0.0001, measured +0.0001 |
| Why | no_effect (architecture): started level (+0.0001) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 134,901 inference tokens/s, 4.7 GB peak |
| Novelty | 0.287 vs original (mechanisms 0.0684, topology 0.5067; active mechanisms only) |
| Lineage depth | 2 generations, 3 accumulated changes |
| Cumulative | vs original -0.0246; vs unchanged model on the lineage's compute +0.0002 (+0.01%); inference FLOPs +7.0% vs original |
| Mechanism activity | merge:block_18:block_17a=0.00, merge:block_19:block_18a=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3756 | 2.3755 | +0.0001 | — | — |
| B: after short healing | 2.3779 | 2.3778 | +0.0001 | +0.0001 | -0.0211 |
| C: after extended training | 2.3743 | 2.3742 | +0.0001 | +0.0001 | -0.0246 |

#### cand_049

![architecture of cand_049](charts/arch_cand_049.svg)

**Changes the architect made:**

- remove block block_15
- add a parallel mlp branch block_15a from block_14 into block_16, MLP 1536 (starts with zero weight)

**Exact structural difference from the parent:**

- added block block_15a: mlp, hidden 1024, MLP 1536
- removed block block_15
- inputs of block_16: block_15 -> block_14+block_15a (weighted)
- new loop over block_12 -> block_13 -> block_14 x2 (shared weights, input re-injected)
- loop over block_12 -> block_13 -> block_14 -> block_15 removed

| | |
|---|---|
| Parent | cand_002 |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 585,038,595 (-1.8% vs original) |
| Inference FLOPs/token | 1.390 G (-4.3% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 30,600 tokens/s |
| Cost | $0.141 |
| Do the results support the reasoning? | untested — no numerical evidence was cited; no testable prediction was given; predicted gap at B +0.0350, measured +0.0583 |
| Why | architecture_worse (architecture): started +0.1029 behind and stopped catching up (+0.0583): the structure (or its transplant) is not recovering |
| Measured on GPU | 146,517 inference tokens/s, 4.5 GB peak |
| Novelty | 0.217 vs original (mechanisms 0.1259, topology 0.3077; active mechanisms only) |
| Lineage depth | 2 generations, 3 accumulated changes |
| Cumulative | vs original +0.0740; vs unchanged model on the lineage's compute +0.0892 (+3.74%); inference FLOPs +6.2% vs original |
| Mechanism activity | loop:block_12=0.26, merge:block_16:block_15a=0.00, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5269 | 2.4240 | +0.1029 | — | — |
| B: after short healing | 2.4729 | 2.4146 | +0.0583 | +0.0579 | +0.0740 |
| C: after extended training | not reached | | | | |

#### cand_050

![architecture of cand_050](charts/arch_cand_050.svg)

**Changes the architect made:**

- make the loop starting at block_12 adaptive: each token learns how many passes to use (up to 3 passes)

**Exact structural difference from the parent:**

- loop over block_12 -> block_12a -> block_13 -> block_14 -> block_15: 2 -> 3 iterations

| | |
|---|---|
| Parent | cand_038 |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 603,917,570 (+1.3% vs original) |
| Inference FLOPs/token | 1.654 G (+10.9% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 21,972 tokens/s |
| Cost | $0.359 |
| Observed | block_12 loopchg = 0.24 [verified] — loopchg is relatively small, suggesting that the loop's contribution is limited and could benefit from dynamic adjustment.; block_12 util = 0.999 [verified] — block_12 has high utilization, but the loop is fixed. Adaptive halting might help reduce unnecessary passes. |
| Why it should help | By allowing the model to dynamically adjust the number of loop iterations, it can reduce redundant computation and improve inference efficiency. |
| How the operation implements it | Replace the fixed loop with an adaptive loop that allows each token to determine how many passes to take based on a learned halting mechanism. |
| Prediction | gap_B < 0.0038; validates if: adaptive loops reduce redundant computation; invalidates if: adaptive loops add unnecessary overhead or instability |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0350 (predicted < +0.0038); predicted gap at B +0.0030, measured +0.0350 |
| Why | architecture_worse (architecture): started +0.0628 behind and stopped catching up (+0.0350): the structure (or its transplant) is not recovering |
| Measured on GPU | 103,303 inference tokens/s, 4.7 GB peak |
| Novelty | 0.302 vs original (mechanisms 0.2564, topology 0.3478; active mechanisms only) |
| Lineage depth | 4 generations, 6 accumulated changes |
| Cumulative | vs original +0.0503; vs unchanged model on the lineage's compute +0.0750 (+3.16%); inference FLOPs +26.3% vs original |
| Mechanism activity | loop:block_12=1.00, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4751 | 2.4124 | +0.0628 | — | — |
| B: after short healing | 2.4492 | 2.4142 | +0.0350 | +0.0355 | +0.0503 |
| C: after extended training | not reached | | | | |

#### cand_051

![architecture of cand_051](charts/arch_cand_051.svg)

**Changes the architect made:**

- self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)

**Exact structural difference from the parent:**

- added block block_12_feedback: mlp, hidden 1024, MLP 1536
- self-feedback on block_12 via block_12_feedback, 2 passes

| | |
|---|---|
| Parent | cand_038 |
| Status | rejected — gap at C +0.0013 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 608,636,161 (+2.1% vs original) |
| Inference FLOPs/token | 1.563 G (+4.8% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 23,150 tokens/s |
| Cost | $0.885 |
| Observed | block_12 util = 0.999 [verified] — block_12 has high utilization, but the feedback mechanism could further refine its processing.; block_12 loopchg = 0.24 [verified] — There is room for improvement in the loop's contribution, and feedback could help enhance it. |
| Why it should help | By introducing a self-feedback mechanism, the model can iteratively refine its output, leading to improved performance and potentially reducing the need for redundant loop iterations. |
| How the operation implements it | Add a self-feedback loop that allows block_12 to iteratively refine its output based on its own previous outputs. |
| Prediction | gap_B < 0.0038; validates if: self-feedback improves the model's processing of complex inputs; invalidates if: self-feedback introduces instability or unnecessary overhead |
| Do the results support the reasoning? | yes — evidence: 2 of 2 cited numbers verified; supported: gap_B = -0.0007 (predicted < +0.0038); predicted gap at B +0.0050, measured -0.0007 |
| Why | no_effect (architecture): started level (-0.0001) and stayed level (+0.0013): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 110,692 inference tokens/s, 4.7 GB peak |
| Novelty | 0.249 vs original (mechanisms 0.1493, topology 0.3478; active mechanisms only) |
| Lineage depth | 4 generations, 6 accumulated changes |
| Cumulative | vs original +0.0047; vs unchanged model on the lineage's compute +0.0289 (+1.22%); inference FLOPs +19.4% vs original |
| Mechanism activity | feedback:block_12=0.00, loop:block_12=0.23, reinject:block_12=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4123 | 2.4124 | -0.0001 | — | — |
| B: after short healing | 2.4135 | 2.4142 | -0.0007 | -0.0005 | +0.0145 |
| C: after extended training | 2.4037 | 2.4024 | +0.0013 | -0.0007 | +0.0047 |

#### cand_052

![architecture of cand_052](charts/arch_cand_052.svg)

**Changes the architect made:**

- add a parallel mlp branch block_13a from block_13 into block_14, MLP 1536 (starts with zero weight)

**Exact structural difference from the parent:**

- added block block_13a: mlp, hidden 1024, MLP 1536
- inputs of block_14: block_13 -> block_13+block_13a (weighted)

| | |
|---|---|
| Parent | cand_041 |
| Status | rejected — gap at C +0.0000 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 517,396,482 (-13.2% vs original) |
| Inference FLOPs/token | 1.119 G (+0.9% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 34,351 tokens/s |
| Cost | $0.453 |
| Observed | block_13 util = 1.0 [verified] — block_13 has full utilization, suggesting it may benefit from a parallel computation.; block_14 mlp = 0.175 [verified] — block_14 has low MLP contribution, indicating the need for additional computation. |
| Why it should help | Adding a parallel MLP-only block after block_13 may improve the model's ability to capture additional patterns by introducing alternative transformations. |
| How the operation implements it | The new MLP-only block will be trained in parallel with the existing block_13, allowing the model to explore different computation paths and potentially enhance its representation capabilities. |
| Prediction | gap_B < 0.0038; validates if: The new block contributes meaningfully to the model's learning.; invalidates if: The new block does not improve performance and remains unused. |
| Do the results support the reasoning? | yes — evidence: 2 of 2 cited numbers verified; supported: gap_B = -0.0001 (predicted < +0.0038); predicted gap at B -0.0050, measured -0.0001 |
| Why | no_effect (architecture): started level (+0.0001) and stayed level (+0.0000): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 185,422 inference tokens/s, 4.1 GB peak |
| Novelty | 0.532 vs original (mechanisms 0.1265, topology 0.9384; active mechanisms only) |
| Lineage depth | 4 generations, 6 accumulated changes |
| Cumulative | vs original +0.4004; vs unchanged model on the lineage's compute +0.4256 (+17.93%); inference FLOPs -14.6% vs original |
| Mechanism activity | merge:block_14:block_13a=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.8618 | 2.8617 | +0.0001 | — | — |
| B: after short healing | 2.8515 | 2.8516 | -0.0001 | -0.0001 | +0.4525 |
| C: after extended training | 2.7994 | 2.7993 | +0.0000 | +0.0001 | +0.4004 |

#### cand_053

![architecture of cand_053](charts/arch_cand_053.svg)

**Changes the architect made:**

- self-feedback on block_15: new mlp block block_15a, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)

**Exact structural difference from the parent:**

- added block block_15a: mlp, hidden 1024, MLP 1536
- self-feedback on block_15 via block_15a, 2 passes

| | |
|---|---|
| Parent | cand_041 |
| Status | rejected — gap at C -0.0007 not beyond threshold 0.0038 |
| Weight migration | exact |
| Parameters | 517,396,480 (-13.2% vs original) |
| Inference FLOPs/token | 1.131 G (+2.0% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 34,363 tokens/s |
| Cost | $0.411 |
| Observed | block_15 mlp = 0.137 [verified] — block_15 has low MLP contribution, suggesting the need for additional processing.; block_15 grad = 1.03 [verified] — block_15 has moderate gradient norm, indicating potential for improvement. |
| Why it should help | Adding a feedback loop to block_15 will allow the model to refine its outputs iteratively, potentially leading to better performance. |
| How the operation implements it | The feedback loop will take the output of block_15 and process it through a new MLP-only block (block_15a), feeding the result back into block_15 for refinement. |
| Prediction | gap_B < 0.0038; validates if: The feedback loop contributes meaningfully to the model's learning.; invalidates if: The feedback loop does not improve performance and remains unused. |
| Do the results support the reasoning? | yes — evidence: 2 of 2 cited numbers verified; supported: gap_B = -0.0001 (predicted < +0.0038); predicted gap at B -0.0050, measured -0.0001 |
| Why | no_effect (architecture): started level (+0.0001) and stayed level (-0.0007): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 183,522 inference tokens/s, 4.1 GB peak |
| Novelty | 0.532 vs original (mechanisms 0.1265, topology 0.9384; active mechanisms only) |
| Lineage depth | 4 generations, 6 accumulated changes |
| Cumulative | vs original +0.3997; vs unchanged model on the lineage's compute +0.4248 (+17.89%); inference FLOPs -13.6% vs original |
| Mechanism activity | feedback:block_15=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.8618 | 2.8617 | +0.0001 | — | — |
| B: after short healing | 2.8516 | 2.8516 | -0.0001 | +0.0002 | +0.4526 |
| C: after extended training | 2.7986 | 2.7993 | -0.0007 | -0.0007 | +0.3997 |

#### cand_054

![architecture of cand_054](charts/arch_cand_054.svg)

**Changes the architect made:**

- run block_13 -> block_14 up to 2 times (shared weights, re-injecting the loop input)

**Exact structural difference from the parent:**

- new loop over block_13 -> block_14 x2 (shared weights, input re-injected)

| | |
|---|---|
| Parent | cand_041 |
| Status | rejected — gap at C +0.0041 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 512,676,865 (-14.0% vs original) |
| Inference FLOPs/token | 1.187 G (+7.0% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 32,446 tokens/s |
| Cost | $0.433 |
| Observed | block_13 util = 1.0 [verified] — block_13 has full utilization, suggesting it may benefit from a looped computation.; block_14 mlp = 0.175 [verified] — block_14 has low MLP contribution, indicating the need for additional computation. |
| Why it should help | Introducing a loop that reuses block_13 and block_14 may improve the model's ability to capture complex patterns by allowing it to process information iteratively. |
| How the operation implements it | The loop will be formed by blocks_13 and block_14, with the input being reinjected after each iteration. This allows the model to refine its outputs over multiple passes. |
| Prediction | gap_B < 0.0038; validates if: The loop contributes meaningfully to the model's learning.; invalidates if: The loop does not improve performance and remains unused. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0149 (predicted < +0.0038); predicted gap at B -0.0050, measured +0.0149 |
| Why | healing_incomplete (healing): weight transplant cost +0.0511; 92% recovered and still closing (+0.0041 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 170,853 inference tokens/s, 4.1 GB peak |
| Healing check | transplant cost +0.0511 at A, recovered to +0.0149 at B: extended to C before judging the architecture |
| Novelty | 0.578 vs original (mechanisms 0.2171, topology 0.9384; active mechanisms only) |
| Lineage depth | 4 generations, 6 accumulated changes |
| Cumulative | vs original +0.4045; vs unchanged model on the lineage's compute +0.4295 (+18.09%); inference FLOPs -9.4% vs original |
| Mechanism activity | loop:block_13=0.20, reinject:block_13=0.02 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.9128 | 2.8617 | +0.0511 | — | — |
| B: after short healing | 2.8665 | 2.8516 | +0.0149 | +0.0156 | +0.4676 |
| C: after extended training | 2.8034 | 2.7993 | +0.0041 | +0.0043 | +0.4045 |

#### cand_055

![architecture of cand_055](charts/arch_cand_055.svg)

**Changes the architect made:**

- change the residual width of block_12, block_13, block_14 to 1280
- set the MLP of block_12 to 1536 neurons
- set the MLP of block_13 to 2048 neurons
- set the MLP of block_14 to 1536 neurons
- change the residual width of block_15, block_16, block_17 to 1280
- set the MLP of block_15 to 1536 neurons
- set the MLP of block_16 to 2048 neurons
- set the MLP of block_17 to 1536 neurons

**Exact structural difference from the parent:**

- block_12: hidden_dim 1024 -> 1280, intermediate_dim 3072 -> 1536
- block_13: hidden_dim 1024 -> 1280, intermediate_dim 3072 -> 2048
- block_14: hidden_dim 1024 -> 1280, intermediate_dim 3072 -> 1536
- block_15: hidden_dim 1024 -> 1280, intermediate_dim 3072 -> 1536
- block_16: hidden_dim 1024 -> 1280, intermediate_dim 3072 -> 2048
- block_17: hidden_dim 1024 -> 1280, intermediate_dim 3072 -> 1536
- inputs of block_15: block_14 -> block_14 with projection

| | |
|---|---|
| Parent | root |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 592,448,512 (-0.6% vs original) |
| Inference FLOPs/token | 1.302 G (-0.6% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 27,890 tokens/s |
| Cost | $0.129 |
| Observed | block_12 util = 0.997 [verified] — block_12 has high neuron utilization; block_13 util = 1.0 [verified] — block_13 has full neuron utilization; block_14 util = 0.98 [verified] — block_14 has high neuron utilization; block_15 util = 0.918 [verified] — block_15 has high neuron utilization; block_16 util = 0.986 [verified] — block_16 has high neuron utilization; block_17 util = 0.782 [verified] — block_17 has moderate neuron utilization |
| Why it should help | Alternating attention and MLP blocks with different hidden dimensions may lead to better gradient flow and utilization of the network. |
| How the operation implements it | By varying the hidden dimensions and alternating between attention and MLP blocks, we encourage diverse feature transformations and prevent over-reliance on a single type of block. This promotes better gradient flow and improves utilization of all parts of the network. |
| Prediction | gap_B < -0.0015; validates if: the new structure improves validation loss after healing; invalidates if: the new structure does not improve validation loss after healing |
| Do the results support the reasoning? | no — evidence: 6 of 6 cited numbers verified; refuted: gap_B = +0.1089 (predicted < -0.0015); predicted gap at B -0.0015, measured +0.1089 |
| Why | architecture_worse (architecture): started +0.2072 behind and stopped catching up (+0.1089): the structure (or its transplant) is not recovering |
| Measured on GPU | 139,578 inference tokens/s, 4.3 GB peak |
| Novelty | 0.257 vs original (mechanisms 0.0917, topology 0.4225; active mechanisms only) |
| Lineage depth | 1 generations, 8 accumulated changes |
| Cumulative | vs original +0.0964; vs unchanged model on the lineage's compute +0.1089 (+4.56%); inference FLOPs -0.6% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.6062 | 2.3989 | +0.2072 | — | — |
| B: after short healing | 2.4953 | 2.3864 | +0.1089 | +0.1089 | +0.0964 |
| C: after extended training | not reached | | | | |

#### cand_056

![architecture of cand_056](charts/arch_cand_056.svg)

**Changes the architect made:**

- run block_12 up to 2 times (shared weights, adaptive halting)

**Exact structural difference from the parent:**

- new loop over block_12 x2 (shared weights)

| | |
|---|---|
| Parent | root |
| Status | rejected — gap at C +0.0118 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 596,050,945 (+0.0% vs original) |
| Inference FLOPs/token | 1.345 G (+2.7% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 27,241 tokens/s |
| Cost | $0.564 |
| Observed | block_12 util = 0.997 [verified] — block_12 has high neuron utilization; block_12 grad = 1.8 [verified] — block_12 has moderate gradient norm; block_12 mlp = 0.154 [verified] — block_12 has low MLP residual contribution |
| Why it should help | An adaptive loop with a small number of passes may allow the network to dynamically adjust computation per token, improving efficiency and performance. |
| How the operation implements it | By introducing an adaptive loop, the network can learn to use fewer passes for simpler tokens and more for complex ones, reducing redundant computation and improving efficiency. |
| Prediction | gap_B < -0.001; validates if: the adaptive loop improves validation loss after healing; invalidates if: the adaptive loop does not improve validation loss after healing |
| Do the results support the reasoning? | no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0239 (predicted < -0.0010); predicted gap at B -0.0010, measured +0.0239 |
| Why | healing_incomplete (healing): weight transplant cost +0.0490; 76% recovered and still closing (+0.0118 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 136,660 inference tokens/s, 4.6 GB peak |
| Healing check | transplant cost +0.0490 at A, recovered to +0.0239 at B: extended to C before judging the architecture |
| Novelty | 0.175 vs original (mechanisms 0.1852, topology 0.1639; active mechanisms only) |
| Lineage depth | 1 generations, 1 accumulated changes |
| Cumulative | vs original -0.0119; vs unchanged model on the lineage's compute +0.0120 (+0.50%); inference FLOPs +2.7% vs original |
| Mechanism activity | loop:block_12=1.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4480 | 2.3989 | +0.0490 | — | — |
| B: after short healing | 2.4103 | 2.3864 | +0.0239 | +0.0239 | +0.0113 |
| C: after extended training | 2.3870 | 2.3752 | +0.0118 | +0.0120 | -0.0119 |

#### cand_057

![architecture of cand_057](charts/arch_cand_057.svg)

**Changes the architect made:**

- self-feedback on block_15: new mlp block block_15_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)

**Exact structural difference from the parent:**

- added block block_15_feedback: mlp, hidden 1280, MLP 1536
- self-feedback on block_15 via block_15_feedback, 2 passes

| | |
|---|---|
| Parent | cand_055 |
| Status | rejected — gap at B -0.0003 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 598,348,032 (+0.4% vs original) |
| Inference FLOPs/token | 1.346 G (+3.3% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 26,979 tokens/s |
| Cost | $0.161 |
| Observed | block_15 grad = 1.93 [verified]; block_15 util = 0.992 [verified] |
| Why it should help | Adding a feedback mechanism to block_15 will improve knowledge retention and reduce the validation loss gap at B by allowing the model to refine its outputs iteratively. |
| How the operation implements it | Adding a feedback mechanism to block_15 will allow the model to refine its outputs iteratively, which can improve knowledge retention and reduce the validation loss gap at B. |
| Prediction | gap_B < -0.005; validates if: gap_B < -0.005; invalidates if: gap_B >= -0.005 |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = -0.0003 (predicted < -0.0050); predicted gap at B -0.0100, measured -0.0003 |
| Why | no_effect (architecture): started level (-0.0001) and stayed level (-0.0003): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 134,670 inference tokens/s, 4.4 GB peak |
| Novelty | 0.336 vs original (mechanisms 0.2326, topology 0.4384; active mechanisms only) |
| Lineage depth | 2 generations, 9 accumulated changes |
| Cumulative | vs original +0.0853; vs unchanged model on the lineage's compute +0.1001 (+4.20%); inference FLOPs +2.8% vs original |
| Mechanism activity | feedback:block_15=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4952 | 2.4953 | -0.0001 | — | — |
| B: after short healing | 2.4842 | 2.4845 | -0.0003 | -0.0003 | +0.0853 |
| C: after extended training | not reached | | | | |

#### cand_058

![architecture of cand_058](charts/arch_cand_058.svg)

**Changes the architect made:**

- add a skip connection block_10 -> block_12 (starts with zero weight)

**Exact structural difference from the parent:**

- inputs of block_12: block_11 -> block_11+block_10 (weighted)

| | |
|---|---|
| Parent | cand_055 |
| Status | rejected — gap at B -0.0002 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 593,759,234 (-0.4% vs original) |
| Inference FLOPs/token | 1.305 G (+0.2% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 27,924 tokens/s |
| Cost | $0.127 |
| Observed | block_10 grad = 1.88 [verified]; block_12 grad = 1.49 [verified] |
| Why it should help | Adding a skip connection from block_10 to block_12 will improve knowledge retention and reduce the validation loss gap at B by allowing gradients to flow more effectively. |
| How the operation implements it | Adding a skip connection from block_10 to block_12 will allow gradients to flow more effectively, which can improve knowledge retention and reduce the validation loss gap at B. |
| Prediction | gap_B < -0.005; validates if: gap_B < -0.005; invalidates if: gap_B >= -0.005 |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = -0.0002 (predicted < -0.0050); predicted gap at B -0.0050, measured -0.0002 |
| Why | no_effect (architecture): started level (-0.0001) and stayed level (-0.0002): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 139,941 inference tokens/s, 4.3 GB peak |
| Novelty | 0.257 vs original (mechanisms 0.0917, topology 0.4225; active mechanisms only) |
| Lineage depth | 2 generations, 9 accumulated changes |
| Cumulative | vs original +0.0853; vs unchanged model on the lineage's compute +0.1002 (+4.20%); inference FLOPs -0.4% vs original |
| Mechanism activity | merge:block_12:block_10=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4952 | 2.4953 | -0.0001 | — | — |
| B: after short healing | 2.4843 | 2.4845 | -0.0002 | -0.0002 | +0.0853 |
| C: after extended training | not reached | | | | |

#### cand_061

![architecture of cand_061](charts/arch_cand_061.svg)

**Changes the architect made:**

- remove the loop starting at block_12
- add a skip connection block_10 -> block_12 (starts with zero weight)

**Exact structural difference from the parent:**

- inputs of block_12: block_11 -> block_11+block_10 (weighted)
- loop over block_12 removed

| | |
|---|---|
| Parent | cand_056 |
| Status | promoted — beats control by 0.0071 at C (threshold 0.0038); validated across 3 seeds |
| Weight migration | approximate |
| Parameters | 596,049,922 (+0.0% vs original) |
| Inference FLOPs/token | 1.309 G (-2.7% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 28,244 tokens/s |
| Cost | $1.247 |
| Observed | block_12 loopchg = 0.146 [verified] — low loop change suggests underutilized loop; block_12 grad = 2.62 [verified] — high gradient norm in block_12 suggests potential for optimization; block_10 util = 0.436 [verified] — moderate utility in block_10, may contribute to block_12 |
| Why it should help | Replacing the adaptive loop with a fixed-count recurrence and adding a skip connection from block_10 to block_12 will improve gradient flow and reduce redundant computation, leading to a lower validation loss gap and reduced FLOPs. |
| How the operation implements it | 1. Remove the adaptive loop over block_12 to avoid overhead. 2. Add a skip connection from block_10 to block_12 to allow gradients to flow directly, potentially improving learning efficiency. |
| Prediction | gap_B < -0.005; validates if: gap_B < -0.005; invalidates if: gap_B >= -0.005 |
| Do the results support the reasoning? | yes — evidence: 3 of 3 cited numbers verified; supported: gap_B = -0.0059 (predicted < -0.0050); predicted gap at B -0.0050, measured -0.0059 |
| Why | improved (decision): validated across seeds |
| Measured on GPU | 141,938 inference tokens/s, 4.6 GB peak |
| Novelty | 0.000 vs original (mechanisms 0.0, topology 0.0; active mechanisms only) |
| Lineage depth | 2 generations, 3 accumulated changes |
| Cumulative | vs original -0.0239; vs unchanged model on the lineage's compute +0.0012 (+0.05%); inference FLOPs +0.0% vs original |
| Mechanism activity | merge:block_12:block_10=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3876 | 2.3870 | +0.0005 | — | — |
| B: after short healing | 2.3823 | 2.3882 | -0.0059 | -0.0059 | -0.0166 |
| C: after extended training | 2.3750 | 2.3821 | -0.0071 | -0.0073 | -0.0239 |

Seed gaps at C: -0.0071, -0.0075, -0.0072 — validated

#### cand_062

![architecture of cand_062](charts/arch_cand_062.svg)

**Changes the architect made:**

- set the MLP of block_12 to 4096 neurons

**Exact structural difference from the parent:**

- block_12: intermediate_dim 3072 -> 4096

| | |
|---|---|
| Parent | cand_056 |
| Status | rejected — gap at B +0.0001 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 599,196,673 (+0.5% vs original) |
| Inference FLOPs/token | 1.358 G (+0.9% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 26,979 tokens/s |
| Cost | $0.128 |
| Observed | block_12 grad = 2.62 [verified] — high gradient norm in block_12 suggests potential for optimization; block_12 mlp = 0.117 [verified] — low mlp contribution, may benefit from increased width; block_12 util = 0.996 [verified] — high utility in block_12, may benefit from increased capacity |
| Why it should help | Increasing the mlp width of block_12 will improve its capacity to process information, leading to a lower validation loss gap. |
| How the operation implements it | 1. Increase the mlp width of block_12 from 3072 to 4096 to improve its capacity to process information. |
| Prediction | gap_B < -0.003; validates if: gap_B < -0.003; invalidates if: gap_B >= -0.003 |
| Do the results support the reasoning? | no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0001 (predicted < -0.0030); predicted gap at B -0.0030, measured +0.0001 |
| Why | no_effect (architecture): started level (-0.0001) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 136,151 inference tokens/s, 4.6 GB peak |
| Novelty | 0.178 vs original (mechanisms 0.1927, topology 0.1639; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original -0.0106; vs unchanged model on the lineage's compute +0.0127 (+0.54%); inference FLOPs +3.7% vs original |
| Mechanism activity | loop:block_12=1.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3870 | 2.3870 | -0.0001 | — | — |
| B: after short healing | 2.3883 | 2.3882 | +0.0001 | +0.0001 | -0.0106 |
| C: after extended training | not reached | | | | |

#### cand_065

![architecture of cand_065](charts/arch_cand_065.svg)

**Changes the architect made:**

- add a skip connection block_10 -> block_12 (starts with zero weight)
- add a skip connection block_14 -> block_16 (starts with zero weight)
- add a skip connection block_18 -> block_20 (starts with zero weight)
- remove block block_24
- remove block block_26
- remove block block_27

**Exact structural difference from the parent:**

- removed block block_24
- removed block block_26
- removed block block_27
- inputs of block_12: block_11 -> block_11+block_10 (weighted)
- inputs of block_16: block_15 -> block_15+block_14 (weighted)
- inputs of block_20: block_19 -> block_19+block_18 (weighted)
- inputs of block_25: block_24 -> block_23

| | |
|---|---|
| Parent | root |
| Status | rejected — gap at C +0.3875 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 548,857,094 (-7.9% vs original) |
| Inference FLOPs/token | 1.202 G (-8.2% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 30,524 tokens/s |
| Cost | $0.464 |
| Observed | block_12 util = 0.997 [verified] — High utilization suggests redundancy; block_24 grad = 1.31 [verified] — Low gradient norm indicates weak contribution; block_27 attn = 0.119 [verified] — Low attention contribution |
| Why it should help | Removing redundant transformer blocks and reusing earlier computations via skip connections should reduce computational overhead while maintaining performance. |
| How the operation implements it | 1. Remove blocks with low contribution (block_24, block_26, block_27) to reduce redundancy. 2. Add skip connections from earlier blocks (block_10, block_14, block_18) to later blocks (block_12, block_16, block_20) to reuse computations. 3. This should reduce redundant computation and improve efficiency. |
| Prediction | gap_B < -0.005; validates if: gap_B < -0.005; invalidates if: gap_B >= -0.005 |
| Do the results support the reasoning? | no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.5621 (predicted < -0.0050); predicted gap at B -0.0060, measured +0.5621 |
| Why | healing_incomplete (healing): weight transplant cost +1.4732; 74% recovered and still closing (+0.3875 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 157,324 inference tokens/s, 4.2 GB peak |
| Healing check | transplant cost +1.4732 at A, recovered to +0.5621 at B: extended to C before judging the architecture |
| Novelty | 0.058 vs original (mechanisms 0.0093, topology 0.1071; active mechanisms only) |
| Lineage depth | 1 generations, 6 accumulated changes |
| Cumulative | vs original +0.3638; vs unchanged model on the lineage's compute +0.3865 (+16.27%); inference FLOPs -8.2% vs original |
| Mechanism activity | merge:block_12:block_10=0.01, merge:block_16:block_14=0.02, merge:block_20:block_18=0.02 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 3.8722 | 2.3989 | +1.4732 | — | — |
| B: after short healing | 2.9485 | 2.3864 | +0.5621 | +0.5611 | +0.5496 |
| C: after extended training | 2.7628 | 2.3752 | +0.3875 | +0.3864 | +0.3638 |

#### cand_066

![architecture of cand_066](charts/arch_cand_066.svg)

**Changes the architect made:**

- add a skip connection block_8 -> block_10 (starts with zero weight)
- add a skip connection block_12 -> block_14 (starts with zero weight)
- add a skip connection block_16 -> block_18 (starts with zero weight)

**Exact structural difference from the parent:**

- inputs of block_10: block_9 -> block_9+block_8 (weighted)
- inputs of block_14: block_13 -> block_13+block_12 (weighted)
- inputs of block_18: block_17 -> block_17+block_16 (weighted)

| | |
|---|---|
| Parent | root |
| Status | rejected — gap at B +0.0000 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 596,049,926 (+0.0% vs original) |
| Inference FLOPs/token | 1.309 G (+0.0% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 28,348 tokens/s |
| Cost | $0.135 |
| Observed | block_8 util = 0.996 [verified] — High utilization suggests redundancy; block_10 grad = 1.99 [verified] — High gradient norm indicates strong contribution; block_12 mlp = 0.154 [verified] — Low MLP contribution |
| Why it should help | Adding skip connections from earlier blocks to later blocks will allow for more efficient computation and potentially improve performance. |
| How the operation implements it | 1. Add skip connections from block_8 to block_10, block_12 to block_14, and block_16 to block_18. 2. This will allow the model to reuse earlier computations, reducing redundant processing and improving efficiency. |
| Prediction | gap_B < -0.004; validates if: gap_B < -0.004; invalidates if: gap_B >= -0.004 |
| Do the results support the reasoning? | no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0000 (predicted < -0.0040); predicted gap at B -0.0040, measured +0.0000 |
| Why | no_effect (architecture): started level (+0.0000) and stayed level (+0.0000): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 142,307 inference tokens/s, 4.6 GB peak |
| Novelty | 0.000 vs original (mechanisms 0.0, topology 0.0; active mechanisms only) |
| Lineage depth | 1 generations, 3 accumulated changes |
| Cumulative | vs original -0.0125; vs unchanged model on the lineage's compute +0.0000 (+0.00%); inference FLOPs +0.0% vs original |
| Mechanism activity | merge:block_10:block_8=0.00, merge:block_14:block_12=0.00, merge:block_18:block_16=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3989 | 2.3989 | +0.0000 | — | — |
| B: after short healing | 2.3864 | 2.3864 | +0.0000 | +0.0000 | -0.0125 |
| C: after extended training | not reached | | | | |

#### cand_069

![architecture of cand_069](charts/arch_cand_069.svg)

**Changes the architect made:**

- self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)

**Exact structural difference from the parent:**

- added block block_12_feedback: mlp, hidden 1024, MLP 1536
- self-feedback on block_12 via block_12_feedback, 2 passes

| | |
|---|---|
| Parent | root |
| Status | rejected — gap at B +0.0000 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 600,769,536 (+0.8% vs original) |
| Inference FLOPs/token | 1.354 G (+3.4% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 27,331 tokens/s |
| Cost | $0.125 |
| Observed | block_12 util = 0.997 [verified] — High activation utilization suggests feedback could be effective here.; block_12 grad = 1.8 [verified] — Moderate gradient norm indicates room for improvement. |
| Why it should help | The feedback mechanism can enhance the information flow from block_12, leading to better performance and lower validation loss. |
| How the operation implements it | The self-feedback loop will read the output of block_12, apply an MLP transformation, and inject the result back into the input of block_12. This allows the model to iteratively refine its output, potentially improving its representation quality. |
| Prediction | gap_B < -0.004; validates if: The feedback mechanism improves knowledge retention and validation loss.; invalidates if: The feedback mechanism introduces instability or fails to converge. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0000 (predicted < -0.0040); predicted gap at B -0.0040, measured +0.0000 |
| Why | no_effect (architecture): started level (+0.0000) and stayed level (+0.0000): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 136,613 inference tokens/s, 4.6 GB peak |
| Novelty | 0.006 vs original (mechanisms 0.0115, topology 0.0; active mechanisms only) |
| Lineage depth | 1 generations, 1 accumulated changes |
| Cumulative | vs original -0.0125; vs unchanged model on the lineage's compute +0.0001 (+0.00%); inference FLOPs +3.4% vs original |
| Mechanism activity | feedback:block_12=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3989 | 2.3989 | +0.0000 | — | — |
| B: after short healing | 2.3864 | 2.3864 | +0.0000 | +0.0001 | -0.0125 |
| C: after extended training | not reached | | | | |

#### cand_070

![architecture of cand_070](charts/arch_cand_070.svg)

**Changes the architect made:**

- insert a new mlp block block_10a after block_10 (starts as identity)

**Exact structural difference from the parent:**

- added block block_10a: mlp, hidden 1024, MLP 1536
- inputs of block_11: block_10 -> block_10a

| | |
|---|---|
| Parent | root |
| Status | rejected — gap at B -0.0001 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 600,769,536 (+0.8% vs original) |
| Inference FLOPs/token | 1.319 G (+0.7% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 27,631 tokens/s |
| Cost | $0.147 |
| Observed | block_10 util = 0.488 [verified] — Low utilization suggests room for improvement.; block_10 grad = 1.99 [verified] — Moderate gradient norm indicates potential for further optimization. |
| Why it should help | Introducing an MLP-only block after block_10 can improve the model's performance by allowing it to explore more diverse representations in that region. |
| How the operation implements it | A new MLP-only block with a different width is inserted after block_10. This block can potentially refine the output of block_10 and improve its contribution to the overall model. |
| Prediction | gap_B < -0.003; validates if: The new block improves knowledge retention and validation loss.; invalidates if: The new block fails to converge or disrupts the existing knowledge flow. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = -0.0001 (predicted < -0.0030); predicted gap at B -0.0030, measured -0.0001 |
| Why | no_effect (architecture): started level (+0.0000) and stayed level (-0.0001): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 140,640 inference tokens/s, 4.6 GB peak |
| Novelty | 0.252 vs original (mechanisms 0.03, topology 0.4746; active mechanisms only) |
| Lineage depth | 1 generations, 1 accumulated changes |
| Cumulative | vs original -0.0126; vs unchanged model on the lineage's compute -0.0000 (-0.00%); inference FLOPs +0.7% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3989 | 2.3989 | +0.0000 | — | — |
| B: after short healing | 2.3863 | 2.3864 | -0.0001 | -0.0001 | -0.0126 |
| C: after extended training | not reached | | | | |

#### cand_071

![architecture of cand_071](charts/arch_cand_071.svg)

**Changes the architect made:**

- run block_14 up to 2 times (shared weights, adaptive halting)

**Exact structural difference from the parent:**

- new loop over block_14 x2 (shared weights)

| | |
|---|---|
| Parent | root |
| Status | rejected — gap at C +0.0104 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 596,050,945 (+0.0% vs original) |
| Inference FLOPs/token | 1.345 G (+2.7% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 27,263 tokens/s |
| Cost | $0.573 |
| Observed | block_14 util = 0.98 [verified] — High activation utilization suggests the loop could be effective here.; block_14 grad = 1.9 [verified] — Moderate gradient norm indicates room for improvement. |
| Why it should help | An adaptive loop can improve the model's efficiency and performance by allowing it to dynamically adjust its computation for different inputs. |
| How the operation implements it | A loop is added around block_14, with adaptive iterations that allow the model to learn how many passes to take for each token. This can potentially improve the model's efficiency and performance. |
| Prediction | gap_B < -0.004; validates if: The adaptive loop improves knowledge retention and validation loss.; invalidates if: The loop fails to converge or causes instability. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0209 (predicted < -0.0040); predicted gap at B -0.0040, measured +0.0209 |
| Why | healing_incomplete (healing): weight transplant cost +0.0461; 77% recovered and still closing (+0.0104 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 137,357 inference tokens/s, 4.6 GB peak |
| Healing check | transplant cost +0.0461 at A, recovered to +0.0209 at B: extended to C before judging the architecture |
| Novelty | 0.175 vs original (mechanisms 0.1852, topology 0.1639; active mechanisms only) |
| Lineage depth | 1 generations, 1 accumulated changes |
| Cumulative | vs original -0.0133; vs unchanged model on the lineage's compute +0.0106 (+0.45%); inference FLOPs +2.7% vs original |
| Mechanism activity | loop:block_14=1.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4450 | 2.3989 | +0.0461 | — | — |
| B: after short healing | 2.4073 | 2.3864 | +0.0209 | +0.0209 | +0.0084 |
| C: after extended training | 2.3856 | 2.3752 | +0.0104 | +0.0106 | -0.0133 |

#### cand_072

![architecture of cand_072](charts/arch_cand_072.svg)

**Changes the architect made:**

- set the MLP of block_12 to 4096 neurons
- set the MLP of block_13 to 2048 neurons
- insert a new attention block block_12a after block_12 (starts as identity)

**Exact structural difference from the parent:**

- added block block_12a: attention, hidden 1280, heads 16/8
- block_12: intermediate_dim 1536 -> 4096
- inputs of block_13: block_12 -> block_12a

| | |
|---|---|
| Parent | cand_058 |
| Status | rejected — gap at B +0.0007 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 611,455,490 (+2.6% vs original) |
| Inference FLOPs/token | 1.344 G (+3.0% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 31,250 tokens/s |
| Cost | $0.136 |
| Observed | block_12 mlp = 0.131 [verified] — High MLP contribution indicates potential for growth; block_13 mlp = 0.135 [verified] — High MLP contribution indicates potential for growth; block_12 attn = 0.119 [verified] — Low attention contribution suggests potential for improvement |
| Why it should help | By increasing the MLP width for block_12 and block_13 and introducing an attention-only block after block_12, we can enhance the network's ability to process complex patterns and improve validation performance. |
| How the operation implements it | 1. Increase the MLP width of block_12 and block_13 to allow more complex non-linear transformations. 2. Insert an attention-only block after block_12 to extract global features, which can then be used by subsequent blocks. |
| Prediction | gap_B < -0.003; validates if: Block_12a contributes significantly to the output and improves overall performance.; invalidates if: Block_12a does not contribute meaningfully, and the model performs worse than the control. |
| Do the results support the reasoning? | no — evidence: 3 of 3 cited numbers verified; refuted: gap_B = +0.0007 (predicted < -0.0030); predicted gap at B -0.0030, measured +0.0007 |
| Why | no_effect (architecture): started level (+0.0000) and stayed level (+0.0007): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 152,000 inference tokens/s, 4.5 GB peak |
| Novelty | 0.279 vs original (mechanisms 0.1186, topology 0.4384; active mechanisms only) |
| Lineage depth | 3 generations, 12 accumulated changes |
| Cumulative | vs original +0.0802; vs unchanged model on the lineage's compute +0.0973 (+4.09%); inference FLOPs +2.7% vs original |
| Mechanism activity | merge:block_12:block_10=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4843 | 2.4843 | +0.0000 | — | — |
| B: after short healing | 2.4791 | 2.4783 | +0.0007 | +0.0007 | +0.0802 |
| C: after extended training | not reached | | | | |

#### cand_073

![architecture of cand_073](charts/arch_cand_073.svg)

**Changes the architect made:**

- run block_16 up to 2 times (shared weights, re-injecting the loop input)

**Exact structural difference from the parent:**

- new loop over block_16 x2 (shared weights, input re-injected)

| | |
|---|---|
| Parent | cand_058 |
| Status | rejected — gap at C +0.0094 not beyond threshold 0.0038 |
| Weight migration | approximate |
| Parameters | 593,759,235 (-0.4% vs original) |
| Inference FLOPs/token | 1.340 G (+2.7% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 26,818 tokens/s |
| Cost | $0.571 |
| Observed | block_16 grad = 2.14 [verified] — High gradient activity indicates potential for improvement; block_16 mlp = 0.279 [verified] — High MLP contribution suggests potential for refinement |
| Why it should help | Introducing a loop on block_16 could allow the model to refine its output through multiple passes, improving its ability to capture complex patterns in the data. |
| How the operation implements it | 1. Add a loop over block_16 with 2 iterations, allowing the block's output to be refined. 2. Reinject the input into the loop to allow for iterative refinement. |
| Prediction | gap_B < -0.002; validates if: The loop significantly improves the performance of block_16 and the overall model.; invalidates if: The loop does not contribute meaningfully and the model performs worse than the control. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0245 (predicted < -0.0020); predicted gap at B -0.0020, measured +0.0245 |
| Why | healing_incomplete (healing): weight transplant cost +0.0606; 85% recovered and still closing (+0.0094 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 134,033 inference tokens/s, 4.4 GB peak |
| Healing check | transplant cost +0.0606 at A, recovered to +0.0245 at B: extended to C before judging the architecture |
| Novelty | 0.294 vs original (mechanisms 0.1658, topology 0.4225; active mechanisms only) |
| Lineage depth | 3 generations, 10 accumulated changes |
| Cumulative | vs original +0.0678; vs unchanged model on the lineage's compute +0.0918 (+3.87%); inference FLOPs +2.4% vs original |
| Mechanism activity | loop:block_16=0.25, merge:block_12:block_10=0.01, reinject:block_16=0.02 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5449 | 2.4843 | +0.0606 | — | — |
| B: after short healing | 2.5029 | 2.4783 | +0.0245 | +0.0245 | +0.1039 |
| C: after extended training | 2.4667 | 2.4574 | +0.0094 | +0.0094 | +0.0678 |

#### cand_074

![architecture of cand_074](charts/arch_cand_074.svg)

**Changes the architect made:**

- self-feedback on block_15: new mlp block block_15_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)

**Exact structural difference from the parent:**

- added block block_15_feedback: mlp, hidden 1280, MLP 1536
- self-feedback on block_15 via block_15_feedback, 2 passes

| | |
|---|---|
| Parent | cand_058 |
| Status | rejected — gap at B +0.0001 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 599,658,754 (+0.6% vs original) |
| Inference FLOPs/token | 1.348 G (+3.3% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 26,626 tokens/s |
| Cost | $0.134 |
| Observed | block_15 grad = 1.91 [verified] — High gradient activity indicates potential for improvement; block_15 mlp = 0.153 [verified] — High MLP contribution suggests potential for refinement |
| Why it should help | Adding a self-feedback mechanism to block_15 could allow the model to iteratively refine its output, improving its ability to capture complex patterns and improve overall performance. |
| How the operation implements it | 1. Add a self-feedback mechanism to block_15, allowing it to read its output and feed it back into its input. 2. Unroll the feedback for a fixed number of passes to refine the output. |
| Prediction | gap_B < -0.0015; validates if: The feedback mechanism significantly improves the performance of block_15 and the overall model.; invalidates if: The feedback mechanism does not contribute meaningfully and the model performs worse than the control. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0001 (predicted < -0.0015); predicted gap at B -0.0015, measured +0.0001 |
| Why | no_effect (architecture): started level (+0.0000) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 133,772 inference tokens/s, 4.4 GB peak |
| Novelty | 0.258 vs original (mechanisms 0.0937, topology 0.4225; active mechanisms only) |
| Lineage depth | 3 generations, 10 accumulated changes |
| Cumulative | vs original +0.0795; vs unchanged model on the lineage's compute +0.0966 (+4.06%); inference FLOPs +3.0% vs original |
| Mechanism activity | feedback:block_15=0.01, merge:block_12:block_10=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4843 | 2.4843 | +0.0000 | — | — |
| B: after short healing | 2.4784 | 2.4783 | +0.0001 | +0.0001 | +0.0795 |
| C: after extended training | not reached | | | | |

#### cand_076

![architecture of cand_076](charts/arch_cand_076.svg)

**Changes the architect made:**

- self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)

**Exact structural difference from the parent:**

- added block block_12_feedback: mlp, hidden 1280, MLP 1536
- self-feedback on block_12 via block_12_feedback, 2 passes

| | |
|---|---|
| Parent | cand_058 |
| Status | rejected — gap at B +0.0001 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 599,658,754 (+0.6% vs original) |
| Inference FLOPs/token | 1.348 G (+3.3% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 26,324 tokens/s |
| Cost | $0.132 |
| Observed | block_12 util = 1.0 [verified] — Block_12 has full utilization, suggesting it can benefit from feedback.; block_12 grad = 1.48 [verified] — Block_12 has a moderate gradient norm, indicating potential for improvement. |
| Why it should help | Adding a feedback mechanism to block_12 will allow it to refine its output iteratively, improving performance. |
| How the operation implements it | The feedback mechanism will take the output of block_12 and feed it back into its input, allowing it to refine its outputs iteratively. |
| Prediction | gap_B < -0.005; validates if: The validation loss gap to the control after healing is less than -0.005.; invalidates if: The validation loss gap to the control after healing is greater than or equal to -0.005. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0001 (predicted < -0.0050); predicted gap at B -0.0050, measured +0.0001 |
| Why | no_effect (architecture): started level (+0.0000) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 132,891 inference tokens/s, 4.4 GB peak |
| Novelty | 0.258 vs original (mechanisms 0.0937, topology 0.4225; active mechanisms only) |
| Lineage depth | 3 generations, 10 accumulated changes |
| Cumulative | vs original +0.0795; vs unchanged model on the lineage's compute +0.0966 (+4.06%); inference FLOPs +3.0% vs original |
| Mechanism activity | feedback:block_12=0.01, merge:block_12:block_10=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4843 | 2.4843 | +0.0000 | — | — |
| B: after short healing | 2.4784 | 2.4783 | +0.0001 | +0.0001 | +0.0795 |
| C: after extended training | not reached | | | | |

#### cand_077

![architecture of cand_077](charts/arch_cand_077.svg)

**Changes the architect made:**

- add a parallel mlp branch block_10a from block_10 into block_12, width 1024, MLP 1536 (starts with zero weight)

**Exact structural difference from the parent:**

- added block block_10a: mlp, hidden 1024, MLP 1536
- inputs of block_12: block_11+block_10 -> block_11+block_10+block_10a (weighted)

| | |
|---|---|
| Parent | cand_058 |
| Status | rejected — gap at B +0.0001 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 599,789,571 (+0.6% vs original) |
| Inference FLOPs/token | 1.317 G (+0.9% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 26,252 tokens/s |
| Cost | $0.160 |
| Observed | block_10 util = 0.552 [verified] — Block_10 has moderate utilization, suggesting it can benefit from an additional branch.; block_12 top20% = 0.337 [verified] — Block_12 has a moderate top 20% neuron importance, suggesting potential for improvement. |
| Why it should help | Adding a parallel branch with an MLP-only block to block_12 will provide additional processing diversity and improve performance. |
| How the operation implements it | A new MLP-only block will be added as a parallel branch to block_10, feeding into block_12 with zero initial weight. |
| Prediction | gap_B < -0.004; validates if: The validation loss gap to the control after healing is less than -0.004.; invalidates if: The validation loss gap to the control after healing is greater than or equal to -0.004. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0001 (predicted < -0.0040); predicted gap at B -0.0040, measured +0.0001 |
| Why | no_effect (architecture): started level (+0.0000) and stayed level (+0.0001): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 138,143 inference tokens/s, 4.4 GB peak |
| Novelty | 0.258 vs original (mechanisms 0.0937, topology 0.4225; active mechanisms only) |
| Lineage depth | 3 generations, 10 accumulated changes |
| Cumulative | vs original +0.0795; vs unchanged model on the lineage's compute +0.0966 (+4.06%); inference FLOPs +0.6% vs original |
| Mechanism activity | merge:block_12:block_10=0.01, merge:block_12:block_10a=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4843 | 2.4843 | +0.0000 | — | — |
| B: after short healing | 2.4784 | 2.4783 | +0.0001 | +0.0001 | +0.0795 |
| C: after extended training | not reached | | | | |

#### cand_078

![architecture of cand_078](charts/arch_cand_078.svg)

**Changes the architect made:**

- remove the loop starting at block_14
- self-feedback on block_14: new mlp block block_14_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)

**Exact structural difference from the parent:**

- added block block_14_feedback: mlp, hidden 1024, MLP 1536
- loop over block_14 removed
- self-feedback on block_14 via block_14_feedback, 2 passes

| | |
|---|---|
| Parent | cand_071 |
| Status | selected — chosen for final training: most novel seed-validated architecture (self-feedback on block 14); on par with the original before final training |
| Weight migration | approximate |
| Parameters | 600,769,536 (+0.8% vs original) |
| Inference FLOPs/token | 1.354 G (+0.7% vs parent) |
| Training tokens | 6,029,312 |
| Throughput | 27,293 tokens/s |
| Cost | $1.307 |
| Observed | block_14 loopchg = 0.155 [verified] — High relative change per iteration suggests potential for refinement.; block_14 grad = 2.62 [verified] — High gradient norm indicates sensitivity to changes.; block_14 util = 0.999 [verified] — High utilization suggests block is critical. |
| Why it should help | Replacing the loop with a self-feedback mechanism will improve performance by enabling iterative refinement of outputs. |
| How the operation implements it | 1. Remove the loop over block_14. 2. Add a self-feedback block (block_14_feedback) that reads the output of block_14 and feeds it back into its input, allowing iterative refinement. |
| Prediction | gap_B < -0.005; validates if: The feedback mechanism improves performance and reduces validation loss.; invalidates if: The feedback mechanism does not improve performance or degrades it further. |
| Do the results support the reasoning? | yes — evidence: 3 of 3 cited numbers verified; supported: gap_B = -0.0063 (predicted < -0.0050); predicted gap at B -0.0050, measured -0.0063 |
| Why | improved (decision): validated across seeds |
| Measured on GPU | 136,733 inference tokens/s, 4.6 GB peak |
| Novelty | 0.141 vs original (mechanisms 0.1503, topology 0.1311; active mechanisms only) |
| Lineage depth | 2 generations, 3 accumulated changes |
| Cumulative | vs original -0.0242; vs unchanged model on the lineage's compute +0.0008 (+0.03%); inference FLOPs +3.4% vs original |
| Mechanism activity | feedback:block_14=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3864 | 2.3856 | +0.0007 | — | — |
| B: after short healing | 2.3809 | 2.3872 | -0.0063 | -0.0063 | -0.0180 |
| C: after extended training | 2.3645 | 2.3633 | +0.0012 | -0.0064 | -0.0242 |

Seed gaps at C: -0.0063, -0.0060, -0.0060 — validated

#### cand_079

![architecture of cand_079](charts/arch_cand_079.svg)

**Changes the architect made:**

- add a parallel mlp branch block_12a from block_12 into block_13, width 1024, MLP 1536 (starts with zero weight)

**Exact structural difference from the parent:**

- added block block_12a: mlp, hidden 1024, MLP 1536
- inputs of block_13: block_12 -> block_12+block_12a (weighted)

| | |
|---|---|
| Parent | cand_071 |
| Status | rejected — gap at B -0.0001 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 600,770,563 (+0.8% vs original) |
| Inference FLOPs/token | 1.355 G (+0.7% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 27,157 tokens/s |
| Cost | $0.143 |
| Observed | block_12 util = 0.995 [verified] — High utilization suggests block is critical.; block_12 grad = 1.6 [verified] — Moderate gradient norm indicates potential for improvement. |
| Why it should help | Adding a parallel branch after block_12 will improve performance by providing alternative information paths. |
| How the operation implements it | 1. Add a new MLP block (block_12a) after block_12. 2. Merge the output of block_12a into block_13 using a zero-initialized weight. |
| Prediction | gap_B < -0.004; validates if: The parallel branch improves performance and reduces validation loss.; invalidates if: The parallel branch does not improve performance or degrades it further. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = -0.0001 (predicted < -0.0040); predicted gap at B -0.0040, measured -0.0001 |
| Why | no_effect (architecture): started level (-0.0000) and stayed level (-0.0001): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 135,365 inference tokens/s, 4.7 GB peak |
| Novelty | 0.180 vs original (mechanisms 0.1966, topology 0.1639; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original -0.0119; vs unchanged model on the lineage's compute +0.0115 (+0.48%); inference FLOPs +3.4% vs original |
| Mechanism activity | loop:block_14=1.00, merge:block_13:block_12a=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.3856 | 2.3856 | -0.0000 | — | — |
| B: after short healing | 2.3871 | 2.3872 | -0.0001 | -0.0001 | -0.0119 |
| C: after extended training | not reached | | | | |

#### cand_080

![architecture of cand_080](charts/arch_cand_080.svg)

**Changes the architect made:**

- set the MLP of block_27 to 2048 neurons
- change the residual width of block_12 to 1536

**Exact structural difference from the parent:**

- block_12: hidden_dim 1024 -> 1536
- block_27: intermediate_dim 3072 -> 2048

| | |
|---|---|
| Parent | cand_071 |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 603,916,289 (+1.3% vs original) |
| Inference FLOPs/token | 1.361 G (+1.2% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 26,809 tokens/s |
| Cost | $0.135 |
| Observed | block_27 util = 0.00846 [verified] — Low utilization suggests potential for optimization.; block_12 util = 0.995 [verified] — High utilization suggests block is critical. |
| Why it should help | Reducing the MLP width of block_27 and increasing the hidden dimension of block_12 will improve performance by introducing heterogeneity and potentially improving efficiency. |
| How the operation implements it | 1. Reduce the MLP width of block_27 to 2048 using the zero method. 2. Increase the hidden dimension of block_12 to 1536. |
| Prediction | gap_B < -0.003; validates if: The changes in dimensions improve performance and reduce validation loss.; invalidates if: The changes in dimensions do not improve performance or degrade it further. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.0282 (predicted < -0.0030); predicted gap at B -0.0030, measured +0.0282 |
| Why | architecture_worse (architecture): started +0.0540 behind and stopped catching up (+0.0282): the structure (or its transplant) is not recovering |
| Measured on GPU | 133,605 inference tokens/s, 4.4 GB peak |
| Novelty | 0.281 vs original (mechanisms 0.2454, topology 0.3158; active mechanisms only) |
| Lineage depth | 2 generations, 3 accumulated changes |
| Cumulative | vs original +0.0164; vs unchanged model on the lineage's compute +0.0398 (+1.67%); inference FLOPs +3.9% vs original |
| Mechanism activity | loop:block_14=1.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4396 | 2.3856 | +0.0540 | — | — |
| B: after short healing | 2.4153 | 2.3872 | +0.0282 | +0.0282 | +0.0164 |
| C: after extended training | not reached | | | | |

#### cand_081

![architecture of cand_081](charts/arch_cand_081.svg)

**Changes the architect made:**

- replace the whole graph with a new architecture

**Exact structural difference from the parent:**

- block_12: hidden_dim 1024 -> 1536
- block_13: hidden_dim 1024 -> 1536
- block_14: type transformer -> mlp, hidden_dim 1024 -> 1536, intermediate_dim 3072 -> 2048
- block_15: hidden_dim 1024 -> 1536
- block_16: hidden_dim 1024 -> 1536
- block_17: hidden_dim 1024 -> 1536
- block_18: hidden_dim 1024 -> 1536
- block_19: hidden_dim 1024 -> 1536
- block_20: hidden_dim 1024 -> 1536
- block_21: hidden_dim 1024 -> 1536
- block_22: hidden_dim 1024 -> 1536
- block_23: hidden_dim 1024 -> 1536
- block_24: type transformer -> mlp, hidden_dim 1024 -> 1536, intermediate_dim 3072 -> 2048
- block_25: hidden_dim 1024 -> 1536
- block_26: hidden_dim 1024 -> 1536
- block_27: hidden_dim 1024 -> 1536, intermediate_dim 3072 -> 2048
- loop over block_14 removed

| | |
|---|---|
| Parent | cand_071 |
| Status | rejected — knowledge retention below tolerance at B |
| Weight migration | approximate |
| Parameters | 692,007,424 (+16.1% vs original) |
| Inference FLOPs/token | 1.493 G (+11.0% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 27,023 tokens/s |
| Cost | $0.151 |
| Observed | block_14 util = 0.999 [verified] — High utilization suggests block is critical.; block_27 util = 0.00846 [verified] — Low utilization suggests potential for optimization. |
| Why it should help | A completely new graph structure with heterogeneity in block types and dimensions will improve performance and introduce structural novelty. |
| How the operation implements it | 1. Reorder and modify blocks to introduce heterogeneity. 2. Change some blocks to MLP-only types and adjust their dimensions. |
| Prediction | gap_B < -0.01; validates if: The new graph improves performance and reduces validation loss.; invalidates if: The new graph does not improve performance or degrades it further. |
| Do the results support the reasoning? | no — evidence: 2 of 2 cited numbers verified; refuted: gap_B = +0.2030 (predicted < -0.0100); predicted gap at B -0.0100, measured +0.2030 |
| Why | healing_incomplete (healing): weight transplant cost +0.6061; 67% recovered and still closing (+0.2030 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 135,836 inference tokens/s, 5.1 GB peak |
| Novelty | 0.414 vs original (mechanisms 0.1012, topology 0.7273; active mechanisms only) |
| Lineage depth | 2 generations, 2 accumulated changes |
| Cumulative | vs original +0.1912; vs unchanged model on the lineage's compute +0.2147 (+9.04%); inference FLOPs +14.0% vs original |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.9918 | 2.3856 | +0.6061 | — | — |
| B: after short healing | 2.5901 | 2.3872 | +0.2030 | +0.2031 | +0.1912 |
| C: after extended training | not reached | | | | |

#### cand_082

![architecture of cand_082](charts/arch_cand_082.svg)

**Changes the architect made:**

- self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)

**Exact structural difference from the parent:**

- added block block_12_feedback: mlp, hidden 1280, MLP 1536
- self-feedback on block_12 via block_12_feedback, 2 passes

| | |
|---|---|
| Parent | cand_077 |
| Status | rejected — gap at B -0.0000 (threshold 0.0038) |
| Weight migration | exact |
| Parameters | 605,689,091 (+1.6% vs original) |
| Inference FLOPs/token | 1.360 G (+3.3% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 29,635 tokens/s |
| Cost | $0.152 |
| Observed | block_12 gap_B = 8.499622344970703e-05 [not found] — Parent's gap_B is slightly above the threshold.; block_12 grad = 1.51 [verified] — Block_12 has a moderate gradient norm, suggesting it could benefit from feedback. |
| Why it should help | Adding a feedback mechanism to block_12 will improve knowledge retention and performance by allowing the model to refine its output iteratively. |
| How the operation implements it | The feedback mechanism will allow block_12 to refine its output by reading its own output and feeding it back into the input, unrolling for a few passes. This should improve the model's ability to retain and use knowledge effectively. |
| Prediction | gap_B < -0.005; validates if: The feedback mechanism improves knowledge retention and performance.; invalidates if: The feedback mechanism does not improve performance and may even degrade it. |
| Do the results support the reasoning? | no — evidence: 1 of 2 cited numbers verified, 1 not found; refuted: gap_B = -0.0000 (predicted < -0.0050); predicted gap at B -0.0050, measured -0.0000 |
| Why | no_effect (architecture): started level (+0.0002) and stayed level (-0.0000): the new structure was not used enough to matter in this many tokens |
| Measured on GPU | 148,906 inference tokens/s, 4.4 GB peak |
| Novelty | 0.336 vs original (mechanisms 0.2342, topology 0.4384; active mechanisms only) |
| Lineage depth | 4 generations, 11 accumulated changes |
| Cumulative | vs original +0.0746; vs unchanged model on the lineage's compute +0.0941 (+3.95%); inference FLOPs +3.9% vs original |
| Mechanism activity | feedback:block_12=0.01, merge:block_12:block_10=0.01, merge:block_12:block_10a=0.00 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.4786 | 2.4784 | +0.0002 | — | — |
| B: after short healing | 2.4735 | 2.4736 | -0.0000 | -0.0001 | +0.0746 |
| C: after extended training | not reached | | | | |

#### cand_083

![architecture of cand_083](charts/arch_cand_083.svg)

**Changes the architect made:**

- run block_12 up to 2 times (shared weights, adaptive halting)

**Exact structural difference from the parent:**

- new loop over block_12 x2 (shared weights)

| | |
|---|---|
| Parent | cand_077 |
| Status | rejected — gap at B +0.0163 (threshold 0.0038) |
| Weight migration | approximate |
| Parameters | 599,790,852 (+0.6% vs original) |
| Inference FLOPs/token | 1.349 G (+2.4% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 26,528 tokens/s |
| Cost | $0.127 |
| Observed | block_12 gap_B = 8.499622344970703e-05 [not found] — Parent's gap_B is slightly above the threshold.; block_12 grad = 1.51 [verified] — Block_12 has a moderate gradient norm, suggesting it could benefit from adaptive processing. |
| Why it should help | Introducing an adaptive loop around block_12 will improve performance by allowing the model to dynamically adjust its processing based on the input. |
| How the operation implements it | The adaptive loop will allow block_12 to process the input multiple times, with the number of iterations determined dynamically based on the input. This should improve the model's ability to adapt to different inputs and improve performance. |
| Prediction | gap_B < -0.005; validates if: The adaptive loop improves performance and adds structural novelty.; invalidates if: The adaptive loop does not improve performance and may even degrade it. |
| Do the results support the reasoning? | no — evidence: 1 of 2 cited numbers verified, 1 not found; refuted: gap_B = +0.0163 (predicted < -0.0050); predicted gap at B -0.0050, measured +0.0163 |
| Why | healing_incomplete (healing): weight transplant cost +0.0337; 51% recovered and still closing (+0.0163 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 132,124 inference tokens/s, 4.5 GB peak |
| Novelty | 0.351 vs original (mechanisms 0.2789, topology 0.4225; active mechanisms only) |
| Lineage depth | 4 generations, 11 accumulated changes |
| Cumulative | vs original +0.0910; vs unchanged model on the lineage's compute +0.1104 (+4.64%); inference FLOPs +3.0% vs original |
| Mechanism activity | loop:block_12=1.00, merge:block_12:block_10=0.01, merge:block_12:block_10a=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5121 | 2.4784 | +0.0337 | — | — |
| B: after short healing | 2.4899 | 2.4736 | +0.0163 | +0.0163 | +0.0910 |
| C: after extended training | not reached | | | | |

#### cand_085

![architecture of cand_085](charts/arch_cand_085.svg)

**Changes the architect made:**

- self-feedback on block_12: new mlp block block_12_feedback, MLP 1536 reads its output and feeds the change back into its input, 2 passes (starts at zero)
- run block_12 up to 2 times (shared weights, adaptive halting)

**Exact structural difference from the parent:**

- added block block_12_feedback: mlp, hidden 1280, MLP 1536
- new loop over block_12 x2 (shared weights)
- self-feedback on block_12 via block_12_feedback, 2 passes

| | |
|---|---|
| Parent | cand_077 |
| Status | rejected — gap at B +0.0148 (threshold 0.0038) |
| Weight migration | approximate |
| Parameters | 605,690,372 (+1.6% vs original) |
| Inference FLOPs/token | 1.436 G (+9.0% vs parent) |
| Training tokens | 1,015,808 |
| Throughput | 25,106 tokens/s |
| Cost | $0.148 |
| Observed | block_12 gap_B = 8.499622344970703e-05 [not found] — Parent's gap_B is slightly above the threshold.; block_12 grad = 1.51 [verified] — Block_12 has a moderate gradient norm, suggesting it could benefit from both feedback and adaptive processing. |
| Why it should help | Introducing both a feedback mechanism and an adaptive loop around block_12 will improve performance by allowing the model to dynamically adjust its processing based on the input and refine its outputs iteratively. |
| How the operation implements it | The feedback mechanism will allow block_12 to refine its output by reading its own output and feeding it back into the input, unrolling for a few passes. The adaptive loop will allow block_12 to process the input multiple times, with the number of iterations determined dynamically based on the input. This should improve the model's ability to adapt to different inputs and refine its outputs iteratively. |
| Prediction | gap_B < -0.005; validates if: The feedback mechanism and adaptive loop improve performance and add structural novelty.; invalidates if: The feedback mechanism and adaptive loop do not improve performance and may even degrade it. |
| Do the results support the reasoning? | no — evidence: 1 of 2 cited numbers verified, 1 not found; refuted: gap_B = +0.0148 (predicted < -0.0050); predicted gap at B -0.0050, measured +0.0148 |
| Why | healing_incomplete (healing): weight transplant cost +0.0337; 56% recovered and still closing (+0.0148 at the last point) - inconclusive, needs longer healing |
| Measured on GPU | 122,208 inference tokens/s, 4.5 GB peak |
| Novelty | 0.429 vs original (mechanisms 0.4194, topology 0.4384; active mechanisms only) |
| Lineage depth | 4 generations, 12 accumulated changes |
| Cumulative | vs original +0.0895; vs unchanged model on the lineage's compute +0.1091 (+4.58%); inference FLOPs +9.6% vs original |
| Mechanism activity | feedback:block_12=0.04, loop:block_12=1.00, merge:block_12:block_10=0.01, merge:block_12:block_10a=0.01 |

| Point | Candidate loss | Control loss | Gap (matched tokens) | Gap (matched compute) | vs original |
|---|---|---|---|---|---|
| A: right after the change | 2.5121 | 2.4784 | +0.0337 | — | — |
| B: after short healing | 2.4884 | 2.4736 | +0.0148 | +0.0148 | +0.0895 |
| C: after extended training | not reached | | | | |

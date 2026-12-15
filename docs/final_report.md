# Final report: evolving the architecture of Qwen3-0.6B-Base on a $150 budget

Status: completed on 2026-12-15. cand_078 was frozen, given final training, compared with a
FLOP-matched unchanged Qwen3 and evaluated on the held-out test split.

## Answer

**Negative result.** The evolved architecture (cand_078: Qwen3 plus learned self-feedback on block 14)
matched, but did not beat, an unchanged Qwen3 trained with the same compute: held-out test loss
2.5188 vs 2.5178 (+0.0010, far inside the ±0.042 standard error), at 3.4% more inference compute.
Both beat the original checkpoint (2.5362) only because of the extra training.

No evolved architecture beat the original Qwen3-0.6B-Base under a fair comparison (the same
training compute and data, measured against the unchanged model). Two candidates were validated
against their parents on three seeds, but both only undid a harmful change in the parent and end
on par with the original. Neither research target (5% lower loss at matched compute, or 20% less
inference compute at comparable quality) was reached. Phase 2's new gated recurrence
mechanism also came out on par with the original, at 2.7% more inference FLOPs.

## What was built

| Part | What it does |
| --- | --- |
| Graph engine (`model/`) | Qwen3 as an editable graph, reproduced exactly. Per-block widths, inserted/removed blocks, fixed and adaptive loops, gated recurrence, weight sharing incl. chains, branches, skips, learned merges, self-feedback |
| Weight migration (`migration/`) | Carries pretrained weights into each new graph; most changes start exactly equivalent |
| Budget ledger (`experiments/budget.py`) | Reserves each job's maximum cost before it starts; protected pots; audited transfers |
| Search (`experiments/progressive_evaluation.py`) | Performance and exploratory branches, T0/T1/T2 tiers, seed replication, Pareto frontier, revisits |
| Fair comparisons | Each candidate vs an unchanged control on the same data, vs its parent, and cumulatively vs the original at matched compute |
| Architect (`architect/`) | Qwen3-14B on Modal; proposals carry cited telemetry, hypothesis, mechanism, equations and a testable prediction, all checked afterwards |
| Pre-training analysis (`evolution/t0_analysis.py`) | Classifies every rejection, repairs misspecified proposals, retests old ones when the engine improves |
| Reports (`report/`) | Architecture diagrams, lineage, telemetry, hypothesis verdicts, rejection analysis |

## Results of the evolutionary search

86 candidates; 62 trained, 24 stopped by the free pre-training check.

| Outcome (trained) | Count |
| --- | --- |
| No effect (level with the control) | 26 |
| Still closing the gap when training stopped | 15 |
| Architecture worse | 12 |
| Promoted (beat the control by the 0.0038 threshold) | 3 |
| Weight-transfer damage, then recovered | 1 |
| Failed or stopped for other reasons | 5 |

| Candidate | Change | Gap vs parent's control (3 seeds) | vs original at matched compute | Inference FLOPs |
| --- | --- | --- | --- | --- |
| cand_078 | Remove the parent's loop at block 14; self-feedback on block 14 | −0.0063, −0.0060, −0.0060 (validated) | +0.03% (on par) | +3.4% |
| cand_061 | Remove the parent's adaptive loop; skip block 10 → 12 | −0.0071, −0.0075, −0.0072 (validated) | +0.0012 loss (on par) | same |
| cand_037 | Parallel MLP branch instead of an inserted block | −0.0076, −0.0001, −0.0002 (not validated) | +0.0001 loss (on par) | +0.7% |

## What we learned

1. **Pretrained Qwen3 is a strong local optimum at this budget.** With 1–31M tokens of healing, almost
   every structural change either stayed unused or cost more than it recovered.
2. **Parent-relative wins mislead.** Both validated winners gained by reversing a damaging parent
   mutation. Cumulative comparison with the original is essential, and selection should not reward
   reversals.
3. **Short screening favours changes that act fast.** 15 candidates were still recovering when
   stopped; their long-run value is unknown. Zero-initialised structures barely move at a safe healing
   learning rate; new parameters need their own, larger rate.
4. **Adaptive halting did not adapt.** Halting units start biased against halting and cannot move far at
   the healing learning rate, so adaptive loops behaved like fixed two-pass loops.
5. **Many "failures" were implementation limits, not architecture.** Chained weight sharing, self-feedback
   and branches into loops were rejected until the engine supported them; classifying and retesting
   rejections recovered them.
6. **Hypothesis tracking works.** The architect usually quotes telemetry correctly; its predictions were
   mostly refuted (6 held, 11 refuted, 5 untested in the first round), which is itself useful signal.
7. **One seed is not enough.** cand_037 cleared the threshold on one window and vanished on two more.

## Final training and held-out test

**Choice.** Among the two seed-validated candidates, cand_078 was frozen because it carries a genuinely new
mechanism found by the search (self-feedback y = f(x + g(y)) on block 14, g starting at zero); cand_061 is the
original plus one zero-initialised skip. Both were on par with the original before final training, so neither
was a stronger performer; novelty decided.

**Protocol.** cand_078 (after its 12.1M-token lineage) was trained for 50M more tokens. The baseline, the
unchanged Qwen3 from the original checkpoint, was trained for 64.2M tokens so that its training FLOPs equal
the winner's lineage plus final training (2.52e17 each). All three models were then evaluated on the held-out
test split (never used for selection, 1M tokens) and on fixed 500-item subsets of ARC-Easy, HellaSwag and MMLU
(PIQA data was not available). Final training was capped at 50M tokens to finish within a day, rather than
the ~630M the protected pot would have paid for.

| Model | Test loss (± s.e.) | Validation loss | Retention loss | ARC-Easy | HellaSwag | MMLU | Params | Inference FLOPs/token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original Qwen3-0.6B-Base | 2.5362 ± 0.041 | 2.3989 | 2.7222 | 56.6% | 49.6% | 51.8% | 596.0M | 1.309e9 |
| Unchanged Qwen3, FLOP-matched training | 2.5178 ± 0.042 | 2.3633 | 2.7132 | 62.6% | 48.2% | 48.6% | 596.0M | 1.309e9 |
| Evolved cand_078, final training | 2.5188 ± 0.042 | 2.3644 | 2.7146 | 62.2% | 48.4% | 51.0% | 600.8M | 1.354e9 (+3.4%) |

Benchmark accuracies on 500 items carry about ±2.2 points of standard error, so none of the benchmark
differences between the two trained models is meaningful (MMLU 51.0% vs 48.6% is about one standard error of
the difference). Against the research targets: loss at matched compute is +0.04%, not −5%; inference compute is
+3.4%, not −20%.

Cost of these stages: final training $2.41, matched baseline $2.94, final evaluation $0.52.

## Phase 2: gated recurrence

A pretrained block F runs twice and the second pass is blended in per channel:
y = F(x), output = y + g ⊙ (F(y) − y), with g a learnable vector initialised to zero (so the model
starts exactly as the original). Every arm started fresh from the original checkpoint on the same data,
and the gated arms got fewer tokens so that training FLOPs matched the original's (within 0.01%). The gate
had its own learning rate (1e-3) so it could open within the run. The shortened run tested the original
and gates at blocks 14 and 12, at about 6.2M and 15.5M tokens; the adaptive-loop replays and the 31M
milestone were dropped to wrap up.

| Arm | Gap vs original at 6.2M | Gap vs original at 15.5M | Retention gap at 15.5M | Gate RMS | Loss rise with gate off | Inference FLOPs | Measured throughput | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original Qwen3 (loss 2.3752 → 2.3718) | 0 | 0 | 0 | — | — | 1.000 | 142,746 tok/s | $0.77 |
| Gate at block 14 | +0.00028 | −0.00005 | +0.00001 | 0.020 | +0.00011 | 1.027 | 137,278 tok/s (−3.8%) | $0.78 |
| Gate at block 12 | +0.00019 | +0.00011 | −0.00026 | 0.021 | +0.00002 | 1.027 | 136,954 tok/s (−4.1%) | $0.77 |

All gaps are far inside the seed noise (standard deviation 0.0026; screening threshold 0.0038), so neither
gate is a replication lead and no seed replication was run. The gates opened only slightly (RMS about
0.02) and switching them off changes the loss by at most 0.0001: the second pass is barely used.
Trajectory: both arms are level with the original and flat relative to it between milestones (not
recovering, not deteriorating). The mechanism is safe (it preserves the pretrained function and
retention) but at this training length it buys nothing for its 2.7% extra compute. Raw results:
`report/phase2_results.json`.

## Budget

Total spent (ledger): $53.44 of $150. Modal's own bill was $42.27 just before Phase 2 (ledger $45.23
then), so the ledger runs about $3 high. $96.56 is unspent.

| Pot | Allocated | Spent | Left |
| --- | --- | --- | --- |
| Exploration | $40 (incl. $5 from reserve) | $39.32 | $0.68 |
| Architect | $5 (incl. $1 from reserve) | $4.60 | $0.40 |
| Calibration | $5 | $1.12 | $3.88 |
| Storage | $3 | $0.20 | $2.80 |
| Confirmation | $15 | $2.33 (Phase 2) | $12.67 |
| Consolidation (protected) | $35 | $2.41 | $32.59 |
| Matched baseline (protected) | $35 | $2.94 | $32.06 |
| Final evaluation (protected) | $8 | $0.52 | $7.48 |
| Reserve | $4 | $0 | $4 |

## Recommended next direction

1. Longer, cheaper screening for structures that act slowly (e.g. 30M+ tokens at lower precision or on a
   smaller proxy model) before judging them.
2. Mechanisms that can save compute, not only add it: conditional execution, early exit per token,
   width routing; measure real throughput, not FLOPs alone.
3. An engine extension that accepts architect-written equations through an isolated, validated module
   interface (shape, causality, gradient, migration and resource checks before any GPU time).
4. Selection that tracks cumulative gain against the original from the start and never rewards reverting
   a parent's damage.

## Where to find everything

- `progress.md`: step-by-step log of all work and fixes
- `report/evolution_report.html`, `report/architect_actions.md`: per-candidate details
- `docs/mechanisms.md`: supported mechanisms and needed extensions
- `docs/phase2.md`, `report/phase2_results.json`: Phase 2 runner and raw results
- `report/final_results.json`: final training, baseline and held-out test results

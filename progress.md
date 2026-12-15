# Progress log

What has been done on the self-evolving architecture project, step by step, with the money spent at each step. Newest entries are at the bottom. Totals come from the shared $150 ledger (`runs/qwen3_150usd/ledger.sqlite` on the MacBook).

## Spend so far

| Item | Cost |
|---|---|
| Setup: root checkpoint (CPU container) | $0.0241 |
| Data preparation test at 0.2% scale (CPU container) | $0.0074 |
| Interrupted full data build (failed, settled) | $0.0296 |
| Full data build (CPU container, 10.3 min) | $0.1353 |
| Calibration: GPU benchmarks, root evaluation, 3 noise runs | $0.4745 |
| Diagnosis: learning-rate sweep and noise at the new rate | $0.6427 |
| Architect weights download (CPU, 27.5 GiB) | $0.0300 |
| Exploration: 4 starting experiments and their controls | $1.8290 |
| Interrupted architect call (reconciled with Modal's bill: was $0.40) | $0.0277 |
| Architect calls 1–3 (evolution cycle 1) | $0.2980 |
| **Total** | **$3.498 of $150** (Modal's own bill: $3.79 incl. cand_009 running) |

By cost type: GPU $0.419, CPU $0.104, RAM $0.119, failed runs $0.030. Storage on the volume: 5.0 GB of data. It is tracked but not charged, because the storage price isn't set.

---

## 1. Plan and design (no cost)

- Plan agreed from the doc "$150 budget Claude self-architecture", with eight fixes (FIX 1–8) and per-candidate checkpoints A/B/C against an unchanged control.
- Architect LLM moved from OpenRouter to an open-weight model (Qwen3-14B) served with vLLM on Modal.

## 2. Framework built and tested on CPU (no cost)

- Graph engine rebuilds Qwen3-0.6B-Base with identical logits (max difference 0.0).
- Weight migration, budget ledger, archive, parent selection, crossover, progressive evaluation, lineage visualisation, Modal runner.
- On the real 0.6B weights: an inserted block and a wider hidden size are exact. MLP redistribution loses little once pruning uses measured activations (held-out loss 2.71 → 2.80, instead of 4.88 with weight-size pruning).
- Code lives on the branch `self-evolving-architecture` of `shriya1111/self-architecting-model-training`.

## 3. Modal connected (no cost)

- The Modal client needs gRPC, which the cloud sandbox can't carry, so Modal stages run on the MacBook, attached through Remote Control.
- On the MacBook: uv and Python 3.12 installed; project environment in `.venv`; Modal logged in to the `shriyae3` workspace; volume `ena-vol` created.

## 4. Pricing and fairness rules (no cost)

- **GPU prices (confirmed by you):** L40S $1.9908/h and H100 $4.2912/h.
- **CPU and RAM:** billed on top at $0.04716 per core-hour and $0.007992 per GB-hour. These are my reading of Modal's prices and still need your confirmation.
- **Full cost per hour:** L40S about $2.44/h and H100 about $4.74/h.
- **GPU choice:** calibration benchmarks both GPUs and keeps the one with the most tokens trained per dollar.
- **Data:** general, math and science only (70.6 / 23.5 / 5.9%). Code is off and can be added later through the Modal secret `huggingface-secret`, but only before exploration starts.
- **Data fingerprint:** every job reports the fingerprint of the data it read. The project refuses a different dataset once exploration has started, so the baseline and the evolving architectures train on the same data.

## 5. Setup — $0.0241

- The Qwen3-0.6B-Base root checkpoint was written to the Modal volume (`/vol/checkpoints/root`) by a CPU container.

## 6. Data preparation test — $0.0074

- 0.2% scale: all three sources stream correctly.
- Benchmarks: ARC-Easy, HellaSwag, MMLU and GSM8K are ready. PIQA failed because its dataset still uses a loading script, which current `datasets` can't load. It's only needed for the final evaluation, and a replacement is still to be found.

## 7. First full data build interrupted — $0.0296

- Tokenizing ran at about 60k tokens/s, so 1.2B tokens would have taken about 5 hours: longer than the job's cap. The command was stopped, which also stopped the Modal job about 3 minutes in.
- Its $1.50 reservation was left open. With your approval it was settled as a failed run of 4 minutes ($0.0296).
- Fixes (commit `c3ba8ba`):
  - Modal jobs now run detached, and a job journal lets an interrupted stage resume without paying twice.
  - Tokenization is batched on an 8-core container, and the data job's cap is lowered to $1.20.
  - `--stage ledger` shows spend and open reservations.

## 8. Full data build — $0.1353

- Ran detached on an 8-core CPU container and finished in 10.3 minutes. The Mac reattached after a 9-minute pause, and nothing was paid twice.
- **Training data:** 1.2B tokens, made up of general (FineWeb-Edu) 847M, math (FineMath) 282M and science (arXiv) 71M. Code is excluded for now.
- **Held-out sets:** selection 8M tokens, final test 8M, retention 2M, plus a 1M-token set per domain.
- **Locked:** the data fingerprint is `8cf8bde3066518e8`. Every job from now on must report this fingerprint, the baseline included.
- **Benchmarks:** ARC-Easy, HellaSwag, MMLU and GSM8K subsets are ready. PIQA is still missing (it needs a loading script).

## 9. Calibration — $0.4745

**GPU benchmark** (same 2M-token training job on each):

| GPU | Tokens/s | Full rate (GPU + CPU + RAM) | Tokens per dollar |
|---|---|---|---|
| L40S | 8,563 | $2.435/h | 12.7M |
| **H100** | **27,823** | **$4.736/h** | **21.2M** |

- **The H100 is selected** for all training jobs. It's 3.2× faster for 1.9× the price, so training costs about **$0.047 per million tokens**.
- Peak GPU memory was 17.7 GB. A checkpoint with optimizer state is 6.0 GB.

**Root model** (original Qwen3-0.6B-Base, on the held-out selection set):

| Measure | Loss |
|---|---|
| Validation (selection set) | 2.399 |
| Retention (general text) | 2.722 |
| General domain | 2.759 |
| Math domain | 1.680 |
| Science domain | 2.033 |

**Noise:**
- Three runs of the unchanged model were each trained for 1M tokens on different data windows. Their validation losses were 2.4313, 2.4335 and 2.4360.
- Standard deviation: 0.0019.
- **Acceptance threshold: 0.0038.** A candidate must beat its control by more than this to count as better.
- These losses are slightly *higher* than the untrained root's 2.399. One short burst of continued training at this learning rate first nudges the model toward the new mix. Every candidate is compared with an unchanged control trained the same way, so this doesn't bias the comparison.

**Budget outlook at the measured H100 cost:**
- A T1 step (1M tokens of healing plus evaluation) costs roughly $0.10–0.15 per candidate, so the $35 exploration pot is not the limiting factor.
- The protected consolidation and baseline pots each buy roughly 600–700M tokens.

## 10. Rules for exploration (code only, no cost)

Your rules for exploration, and how each one is implemented (commit after `38038fb`):

1. **Strict budgets.**
   - Every job, every architect call and the one-time model download reserves its maximum cost in the ledger before it starts, and is refused if its pot can't cover it.
   - Architect calls are billed for cold start (model loading), inference and idle shutdown time, with failures charged too.
   - Exploration draws only on the $35 exploration pot; the architect draws only on the $4 architect pot.
2. **Architect GPU off when idle.**
   - The architect container shuts down 10 seconds after each call, and those 10 seconds are billed.
   - Its weights (Qwen3-14B) are downloaded once by a cheap CPU job, so GPU time is never spent downloading.
   - vLLM runs in eager mode to shorten each cold start.
3. **Several seeds.**
   - The 0.0038 threshold screens candidates. Every promoted candidate is then re-run with 2 more seeds on different data windows, each against its own control on the same window.
   - A candidate is marked *validated* only if all three seeds beat their controls.
4. **Two baselines for comparison.** Every candidate is compared with its unchanged control and with the original Qwen3 checkpoint (`vs_root`).
5. **The loss increase investigation.** New `diagnose` stage:
   - A run at learning rate 0 must reproduce the original model's loss. If it doesn't, the pipeline is wrong and the configuration is not changed.
   - A sweep over learning rates 5e-5, 2e-5, 1e-5 and 3e-6 then picks the one with the lowest held-out loss.
   - That learning rate is used for every candidate, control and the baseline, and the noise threshold is re-measured with it.
6. **Architect freedom.** Its instructions now explicitly invite heterogeneous widths, attention-only and MLP-only blocks, branches, skips, weight sharing, recurrence, and entirely new graphs. The only limits are resource limits.
7. **Per-candidate records:** parameters, inference and training FLOPs, tokens, throughput, validation and retention loss at A/B/C, and cost. All written to `candidates.csv`.
8. **Matched tokens and matched compute.**
   - Matched tokens means the control was trained on the same number of tokens.
   - Matched compute means the control was trained on as many tokens as the candidate's FLOPs would buy, trained further when needed and otherwise interpolated.
9. **Everything kept.**
   - The family tree, the architect's full responses (`architect_log.jsonl`) and rejected candidates are all kept.
   - Rejected candidates now keep their weights; only optimizer state is dropped.
   - Storage is tracked in GiB-hours and charged at $0.09/GiB-month only above the 1 TiB free allowance.
10. **Stop after exploration.** The `explore` stage ends by writing the report and stops. Confirmation, consolidation and the baseline are not started.

**Prices** are now all confirmed by you: CPU $0.0000131 per physical core-second, RAM $0.00000222 per GiB-second, storage $0.09 per GiB-month with 1 TiB free.

## 11. Diagnosis: why the loss went up — $0.6427

The cause was the **learning rate**, not a pipeline bug.

| Learning rate | Validation loss after 250k / 500k / 1M tokens |
|---|---|
| 0 (pipeline check) | 2.3989 / 2.3989 / 2.3989, identical to the original model |
| 5e-5 (old default) | 2.4256 / 2.4303 / 2.4290, worse |
| 2e-5 | 2.3963 / 2.3919 / 2.3908 |
| **1e-5 (selected)** | **2.3927 / 2.3887 / 2.3843, better than the original** |
| 3e-6 | 2.3970 / 2.3950 / 2.3909 |

- **Pipeline check:** at learning rate 0 the model reproduces the original loss to 4 decimal places. So data loading, the training step and evaluation are consistent.
- **Learning rate:** 5e-5 was too high for continued training of this pretrained model. **1e-5** is now used for every candidate, control and the baseline.
- **Noise at 1e-5:** three seeds gave 2.3847, 2.3833 and 2.3894. Standard deviation 0.0026, so 2σ = 0.0052.
- **Screening threshold:** set to **0.0038** as you instructed. That's below 2σ of the re-measured noise, so a promoted candidate also has to beat its own control on all 3 seeds before it counts as an improvement.

## 12. Exploration: the four starting experiments — $1.829

Gap = candidate loss minus its control's loss (negative is better). "vs original" = candidate loss minus the original Qwen3's loss. Matched compute means the control was trained on as many tokens as the candidate's FLOPs would buy.

| Candidate | Change | Params | FLOPs/token | Gap A | Gap B | Gap C | Gap B, matched compute | vs original at C | Cost | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| cand_000 | MLP width moved from outer to middle layers | 596.0M | 1.31 G | +0.138 | +0.093 | — | +0.093 | — | $0.13 | rejected at T1 |
| cand_001 | extra identity block after block 13 | 611.8M | 1.35 G | 0.000 | +0.0002 | +0.0001 | +0.0002 | −0.024 | $0.46 | rejected at C |
| cand_002 | 2× shared-weight loop over blocks 12–15 | 596.0M | 1.45 G | +0.084 | +0.038 | — | +0.038 | — | $0.16 | rejected at T1 |
| cand_003 | hidden width 1024→1280 in blocks 10–17 | 630.1M | 1.38 G | +0.0002 | +0.0002 | +0.0003 | +0.0003 | −0.023 | $0.43 | rejected at C |

- **What this shows:**
  - The two exact changes (cand_001 and cand_003) start identical to the original and stay level with their controls through 6M tokens. Their new parameters barely move at learning rate 1e-5.
  - The two approximate changes (cand_000 and cand_002) start well behind and only partly recover.
  - Both exact changes beat the *original* model by about 0.024, but so does the unchanged control trained on the same tokens. That gain comes from training, not from the architecture.
- **Throughput:** 25,000–28,000 tokens/s on the H100. Retention loss at B was 2.716–2.815 against 2.722 for the original.
- **Checkpoints:** all four candidates' weights are kept on the volume.
- **Branches:** cand_001, cand_002 and cand_003 stay active (the best three); cand_000 is closed.

## 13. Interrupted architect call — $0.40

- The first architect call ran inside a command that hit the MacBook's 10-minute limit, so the local process ended while the call's $0.40 reservation was open.
- The container stopped by itself 10 seconds after finishing. Its exact run time is unknown, so the call was settled at its full $0.40 cap, keeping the budget strict.
- **Fix** (commit `3f5d84e`): architect calls are now launched detached and journaled like training jobs. A paused stage reattaches to the same call, with one reservation and one charge.

## 14. Exact changes in cand_000 and cand_001

**cand_000: MLP capacity moved from the outer layers to the middle** (approximate migration).

- **Blocks 0–3 and 24–27:** MLP narrowed 3072 → 2560 neurons each. The neurons kept are the most active ones, measured on training data.
- **Blocks 10–17:** MLP widened 3072 → 3584 neurons each. 512 existing neurons per block were duplicated, which is exact.
- **Totals:** parameters unchanged at 596,049,920, and FLOPs per token unchanged at 1.309 G. Depth is still 28 blocks.

| | Candidate | Control (same tokens) | Gap |
|---|---|---|---|
| A: right after the change | 2.5370 | 2.3989 (original) | +0.138 |
| B: after 1M tokens | 2.4795 | 2.3864 | +0.093 |
| C | not reached (rejected at B) | | |

- **Matched compute:** gap +0.093, the same as matched tokens since the FLOPs are unchanged.
- **vs the original model at B:** +0.081.
- **Other measures:** retention loss 2.815 at B (original 2.722). Throughput 27,963 tokens/s, against 27,823 for the original. Cost $0.129.

**cand_001: one extra transformer block** (exact migration).

- **Added block `block_13b`:** a transformer block with hidden width 1024, MLP 3072 and 16/8 heads. It's inserted between block_13 and block_14 and starts as an identity, because its output projections are zero.
- **Rewiring:** block_14 now takes its input from block_13b instead of block_13.
- **Totals:** parameters 611,780,864 (+2.64%), FLOPs per token 1.345 G (+2.72%), depth 29.

| | Candidate | Control (same tokens) | Gap |
|---|---|---|---|
| A: right after the change | 2.3989 | 2.3989 (original) | 0.000 |
| B: after 1M tokens | 2.3865 | 2.3863 | +0.0002 |
| C: after 6M tokens | 2.3752 | 2.3751 | +0.0001 |

- **Matched compute:** gaps +0.0002 at B and +0.0002 at C.
- **vs the original model:** −0.012 at B and −0.024 at C. The control improves by the same amount, so the gain comes from training, not the new block.
- **Other measures:** retention loss 2.716 at B. Throughput 27,325 tokens/s (−1.8% vs the original). Cost $0.457.

## 15. What the architect did in evolution cycle 1 — $0.298

There were three calls on Qwen3-14B (190 s, 100 s and 100 s of wall time), each building on a different branch parent.

| Call | Parent | Proposal | Outcome |
|---|---|---|---|
| 1 | cand_001 | remove block_13b and add a parallel MLP-only branch from block_13 into block_14 | cand_004: rejected by the pre-check (`type "mlp-only"` not recognised) |
| 1 | cand_001 | "grow" the MLPs of blocks 13 and 14 to 3072 | cand_005: rejected, since 3072 is already their width (identical to cand_001) |
| 2 | cand_003 | parallel MLP-only branches at blocks 17 and 18 | cand_006: rejected by the pre-check (`"mlp-only"`) |
| 2 | cand_003 | hidden width 1280 for blocks 17–19 | cand_007: rejected by the pre-check (block 17 is 1280 wide but 18–19 are 1024, so the region isn't uniform) |
| 3 | cand_002 | remove block_15 from the loop and add a parallel MLP-only branch | cand_008: rejected by the pre-check (`"mlp-only"`) |
| 3 | cand_002 | MLPs of looped blocks 12 and 13 → 2560 neurons | cand_009: passed, and its T1 training is running on Modal |

**Fixes made in response** (in the code, not yet applied on the MacBook):
- **Tolerant inputs:** harmless spellings are now normalized and recorded, for example `mlp-only` → `mlp` and `grow` → `duplicate`. A `keep_idx` list that doesn't fit is dropped, and unknown fields are ignored.
- **Clearer instructions:** the architect now receives a one-line-per-block table of current widths, plus the exact allowed values.
- **Explanations:** it's now asked for top-level `observations` and a `reasoning` field on each proposal. Both are recorded.

## 16. Reconciling the $0.40 architect charge with Modal's bill

- **What the bill shows:** Modal's billing report gives cost per hour and per resource. Only the architect has used L40S time since calibration ended at 13:17. In the 14:00 hour Modal billed $0.1264 of L40S time, which is 229 GPU-seconds.
- **The other call in that hour:** architect call 1 started at about 14:57:33 and ran 190 s, of which about 147 s fell before 15:00.
- **Provisional estimate:** that leaves about 80 s for the interrupted call, roughly **$0.06** at the architect's full rate instead of the $0.40 charged.
- **Final step:** the new `--stage reconcile --apply` command applies the correction once Modal's 15:00-hour bill is final. The change is recorded in an audit table.

## 17. Changes for this round (code ready, 60 tests pass)

- **Architect proposals saved remotely:** the architect writes its full response to the Modal volume (`/vol/architect_responses/`) before its container can shut down. If a result has expired, it's read back from there.
- **Interrupted architect calls:** a resumed run reattaches to the same call, with one reservation, one charge and no duplicate candidates. Tested, and seen live: the call started just before the interruption was reattached and charged once.
- **Long-running work runs on Modal:** training jobs and architect calls are launched detached. The MacBook only coordinates, and the 10-minute command limit can only pause it.
- **Efficiency tracking:**
  - Every candidate records its FLOPs, parameters and throughput relative to its parent and to the original model.
  - A candidate with at least 2% fewer FLOPs per token than its parent, and no worse than its control beyond noise, is promoted as an *efficiency win*. It's then validated across seeds, where every seed must stay within noise.
- **Visual record of the architect's actions:** `report/evolution_report.html` (interactive, light and dark) and `report/architect_actions.md` (renders on GitHub) are regenerated at every pause. They contain:
  - a chart of quality against compute, and a chart of each candidate's gap to its control
  - the budget by pot
  - every architect call, with its observations, reasoning, exact changes, the pre-check verdict and the training outcome
  - a detail card per candidate, with its exact structural difference from its parent

## 18. Billing reconciled

- **Modal's bill:** $3.79 for this project so far, by resource H100 $2.80, L40S $0.36, CPU $0.27, RAM $0.34 and network $0.02. The ledger showed $3.87, so it was slightly conservative.
- **Correction:** the interrupted architect call used **39 L40S-seconds**. That's the 457.6 s Modal billed from 22:00 to 24:00 UTC, minus 418.6 s used by the three logged calls. Its charge was corrected from $0.40 to **$0.0277**, and the change is recorded in the ledger's audit table.
- **Bug found:** Modal reports billing hours without a timezone (they're UTC), and the first reconciliation attempt read them as local time. That's fixed.

## 19. Changes for the next round (code ready, 62 tests pass)

- **Schema-constrained proposals:**
  - The architect's output is generated against a JSON schema built for each parent (vLLM structured outputs).
  - Each operation has its exact fields and types, block types and methods are fixed enums, and every field that names an existing block only accepts that parent's real block ids.
  - If constrained decoding fails, the call falls back to unconstrained output and records that.
- **Failure feedback:** every candidate gets a diagnosis, which is shown to the architect and in the reports. The categories are:
  - **invalid specification:** never reached training
  - **transplant damage:** the weight migration cost loss at point A, but healing closed it
  - **healing incomplete:** still catching up when training ended, so inconclusive
  - **no effect:** started level and stayed level; new capacity unused at this scale
  - **architecture worse:** fell behind, or stopped catching up
- **Healing check:** a candidate badly hurt by its transplant (gap at A above 5× the threshold) that recovers at least half of it by B is extended to C before the architecture is judged.
- **Telemetry for the architect:** a compact per-block table with:
  - attention and MLP contribution to the residual stream
  - neuron utilisation, the share of neuron importance held by the top 20% of neurons, and near-dead neurons
  - gradient norms, and change per loop iteration
- **Efficiency wins are measured, not just counted:**
  - Each candidate's inference throughput and peak GPU memory are measured on the GPU and compared with its parent's.
  - A FLOP saving only counts if the measured speed-up is at least 1% and memory doesn't grow by more than 2%.
  - Being within the loss noise is reported as preliminary evidence, not proof.
- **Structural exploration:** the architect sees how often each kind of change has been tried (width, depth, recurrence, sharing, branching, connectivity, new graph) and with what result. It's asked to favour the least-tried structural ideas, with at least one per call.
- **Visualizations** (in both reports):
  - an architecture diagram for every candidate: blocks in order, bar height = MLP neurons, changed blocks blue, new blocks orange, with loops, extra inputs and shared weights marked
  - charts of block count, total MLP neurons and parameters per candidate against the original
  - a diagram of the original model
- **Reports published every cycle:** after each completed evolution cycle, and when exploration ends, `report/` is regenerated and pushed to this branch from the MacBook.

## 20. Broader search (your request)

| Limit | Before | Now |
|---|---|---|
| `max_trained_candidates` | 10 | **50**, an upper bound only |
| `max_cycles` | 12 | 20 |
| `proposals_per_cycle` | 2 | 4 |
| `patience` | 2 | 4 |
| architect `max_tokens` | 4096 | 6144, so 4 proposals with reasoning fit |

- **The money still decides:** the ledger stops exploration when the $35 exploration pot can't cover the next candidate and its control, or when the $4 architect pot can't cover the next call.
- **What that means in practice:** at the measured costs (about $0.13–0.20 for a short-trained candidate and control, $0.30 more for extended training, about $1 for seed replicates of a promoted candidate, about $0.08–0.15 per architect call), the architect pot will likely run out before 50 candidates. That's roughly 25–40 calls.
- **Protected:** the confirmation ($15), consolidation ($35), baseline ($35) and final-evaluation ($8) pots aren't touched by exploration.

## 21. Research objective: the most unconventional architecture that still wins

Your objective changed the search as follows (code ready, 64 tests pass):

- **Two goals at once:** every candidate gets a **structural-novelty** score.
  - It counts mechanisms rather than sizes: loops, extra loop passes, shared blocks, multi-input nodes, learned merges, width boundaries, attention-only and MLP-only blocks, mixed residual widths, spread of MLP widths, depth change, untied output.
  - `novelty_vs_root` measures distance from the original graph; `novelty_vs_archive` measures distance from the nearest other candidate.
  - Parent selection and the architect's instructions use novelty together with loss.
- **Diverse branches:** 2 **performance** branches, judged on loss against the control, and 2 **exploratory** branches, which select parents for novelty and recovery.
  - When an exploratory branch closes, a new one is opened from the original model for a radical idea.
- **Several interacting changes per proposal:** up to 8 operations each. The architect is told this explicitly.
- **Room to underperform temporarily:** an unconventional candidate (novelty ≥ 0.10) that is level, healing, or recovering from transplant damage stays an **exploratory parent** if its gap is within 0.05. It is selected at full weight, and changes keep building up along its lineage.
- **Separate categories:** *validated winners* (beat the control on every seed), *winner candidates* (not yet validated), *exploratory parents*, and rejected.
- **Branch closing:** performance branches close after **2** unsuccessful generations; exploratory branches after **4**, and only when they stop producing more novel viable candidates.
- **No arbitrary caps:** `max_trained_candidates` and `max_cycles` are removed. The search stops when the $35 exploration or $4 architect pot runs out, or after 4 cycles with no new winner or exploratory parent.
- **Tracked for every candidate:** novelty, mechanisms used, lineage depth (generations and accumulated changes), loss, retention, capabilities (ARC-Easy and HellaSwag subsets of 200 items at point C), parameters, FLOPs, measured throughput and memory, and cost.
- **Pareto frontier:** across gap to control, FLOPs relative to the original, and novelty. It's recomputed every cycle and shown in the reports.
- **Supported vs unsupported mechanisms:** documented in [`docs/mechanisms.md`](docs/mechanisms.md).
  - **Supported:** heterogeneous widths and neuron counts, blocks of all three types, fixed-count recurrence, weight sharing, branches, skips, learned merges, new graphs, crossover.
  - **Needs extensions:** dynamic computation (adaptive halting), mixture-of-experts routing, conditional execution, alternative attention, state-space layers, and cross-layer KV/memory.

**Expectation:** with about $33 of exploration left, a few million tokens per candidate and fair compute-matched comparisons, a *substantial* win over both the original model and the matched baseline is unlikely. Every result, positive or negative, will be reported as measured.

## 22. Adaptive recurrence, topology-aware novelty, cumulative targets (code ready, 68 tests pass)

- **Adaptive recurrence (dynamic computation) is implemented:** `add_loop(adaptive=true)` and `make_loop_adaptive`.
  - It uses Graves-style adaptive computation time: a learned halting unit after each pass decides, per token, how much weight that pass's output gets, up to a maximum number of passes.
  - A small ponder cost in the loss rewards using fewer passes.
  - Converting a fixed loop starts out matching it (within 1e-3). It stays causal, generation with the KV cache matches a full forward pass, and the halting unit trains.
  - Mean passes per token is recorded for every adaptive loop.
- **Initial validation, hard-capped at $3** of the exploration pot (enforced per job):
  - cand_002's loop made adaptive, up to 3 passes (novelty 0.30, max FLOPs +21.8%)
  - a new adaptive loop over blocks 20–21 of the original model, re-injecting its input (novelty 0.25, max FLOPs +10.9%)
- **Topology distance:** novelty is now half mechanism counts and half graph topology, a Weisfeiler–Lehman comparison of the labelled computational graph including loop back-edges, merges and sharing. Two graphs with equal feature counts but different wiring are now told apart.
- **No reward for inactive structure:** after training, every non-standard mechanism's activity is measured:
  - merge weight of each extra input
  - change of the stream per extra loop pass, or extra passes actually used for adaptive loops
  - each block's residual contribution
  - loop-input re-injection

  Inactive ones are removed before novelty is scored.
- **Cumulative tracking:** every candidate is compared with the original Qwen3, and with the unchanged model trained on the same token stream for the lineage's total tokens, and for the tokens its total training FLOPs would buy.
- **Research targets (flagged, not acceptance thresholds):** at least 5% lower loss than the cumulative baseline at matched compute, or at least 20% fewer inference FLOPs at comparable quality, with measured speed not lower.
- **Architect freedom:** the parameter cap is raised to +50% and loops to 6 passes; the only remaining limits are resource limits. The architect is told about adaptive loops, the targets, and that inactive structure earns no novelty.
- **Lineages keep their changes and weights:** every child starts from its parent's trained checkpoint, and rejected and exploratory candidates keep their weights. Branch rules are unchanged: performance branches close after 2 unsuccessful generations, exploratory branches after 4.

## 23. Exploration resumed: adaptive validation, cycles 1–2, fixes along the way

**Adaptive-recurrence validation: $2.63 of its $3 cap.**
- **cand_014** (cand_002's loop made adaptive, up to 3 passes): rejected.
  - Its first T1 run hit a runtime allowance that was too tight; it was retried once.
  - Result: +0.099 at A, +0.057 at B. Not recovering.
- **cand_015** (new adaptive loop over blocks 20–21, re-injecting its input): +0.40 at A, recovered to +0.165 at B.
  - Its T2 runs failed on a bug: MMLU, PIQA and GSM8K ran on their full test sets inside T2.
  - The remaining cap could not pay for another T2, so its result is inconclusive.

**Evolution so far:**
- **cand_009** (from cycle 1): rejected, +0.014 at A, +0.010 at B.
- **Cycle 2** tried:
  - extra hidden-size regions
  - parallel MLP branches
  - an adaptive loop over the last block (cand_018)
  - weight sharing between the first and last blocks
  - further loops
- **cand_018** started +10.9 behind after the transplant, then recovered to +0.039 at C and was still closing. It is kept as an exploratory parent.
- Several candidates showed **no effect**: their new zero-initialized parts barely moved at the low healing learning rate.

**Fixes made during the run** (each tested, pushed, then merged on the MacBook):
- **Job allowances:**
  - reservations allow for container start-up plus a 1.5× margin; billing still uses measured time
  - a job stopped by its own runtime allowance is retried once
  - failed runs count against sub-budget caps
- **T2:**
  - writes a separate checkpoint, so a retry restarts from intact T1 weights
  - a failure marks only that candidate
  - search-time capability checks run only the listed benchmarks, each capped
- **Resume:**
  - proposals are matched by what they do (parent, kind, normalized operations), not by the whole record, so old proposals are not re-run
  - the starting experiments are no longer re-proposed
- **Malformed architect operations** are rejected at T0 instead of stopping the search.
- **Architect output:**
  - full-graph proposals are written compactly; nodes inherit their parent's settings
  - complete proposals in a cut-off response are kept
  - output room is up to 10k tokens
- **Novelty:**
  - a branch that reaches the stream only through an unused merge counts as inactive
  - an exploratory parent must add at least 0.02 of its own active novelty over its parent
  - novelty and roles are re-scored at the start of each cycle
- **New structure learns faster:**
  - parameters a candidate creates (new blocks, merge and halting weights) train at 10× the healing learning rate
  - pretrained weights keep 1e-5
  - controls have no new parameters, so they are unaffected
  - this applies from cycle 3 on; earlier candidates trained without it

## 24. Every candidate is a recorded, checked hypothesis

From cycle 3 on, the architect must give four things with each proposal. The constrained output schema rejects any proposal without them.
1. **Evidence:** what it observed, each as an exact number from the block telemetry or the archive. For example: block_12 util = 0.41, cand_018 gap_C = +0.0386.
2. **Hypothesis:** why the change should help.
3. **Mechanism:** how the operations implement that hypothesis.
4. **Prediction:**
   - a metric, a comparison and a threshold
   - what would validate the hypothesis, and what would invalidate it
   - available metrics: gap at B or C, compute-matched gap, inference FLOPs, retention, activity of the new mechanisms, adaptive passes per token

After evaluation, each candidate records three checks:
- **Every cited number** against the telemetry and archive the architect was shown: verified, misquoted (with the true value), or not found.
- **The prediction** against the measured result: supported, refuted, or not tested (for example, when the candidate stopped before the predicted point).
- **The predicted gap at B** against the measured one.

From those, each candidate gets a verdict: do the results support the reasoning? The answer is yes, partly, no, or untested.

The verdict appears in three places:
- the candidate cards and architect-call sections of the reports
- the lessons fed back to the architect, so it sees which of its hypotheses held
- the archive summary it reads

Candidates proposed before this change show "untested".

**Also fixed:** when the MacBook slept, a lost connection while waiting on a Modal job was recorded as a job failure. It now pauses the stage, and the job is reattached. The one control job already marked failed this way gets a single retry. The loop now runs under `caffeinate -i`, so the Mac doesn't idle-sleep during exploration.

## 25. Separating architectural failures from limits of our implementation

**What I found in the cases you named:**
- **cand_020** (chained weight sharing: block 12 shares 13, 13 shares 14, 14 shares 15) is mathematically valid: one block's weights are used four times on every loop pass. It failed only because the engine refused sharing chains. Chains now resolve to one owner, so 12, 13 and 14 all reuse block_15.
- **cand_023** (a branch from block_15 into block_15) is self-feedback, y = f(x + g(y)). It is valid as a recurrence, but the engine treated it as a forbidden cycle. The engine now has native self-feedback (`add_feedback`):
  - g starts at zero, so insertion is exact
  - it runs for a fixed number of passes
  - each pass has its own KV-cache slot
  - it works on a block inside an existing loop, as in cand_023
  - its activity is measured and counted for novelty
- **cand_030** asked for a loop over blocks 13–14 of cand_001, where an inserted block 13b sits between them. The repair loops over the whole region 13 → 13b → 14.
- **cand_011-type proposals** (a branch into a looped block): looped blocks may now take side inputs computed before the loop.

**Every rejection before training is now classified:**
- mathematically invalid
- duplicate
- incorrectly specified
- unsupported by the engine
- resource limit
- formatting error

**Repairs** keep the intended mechanism, and each one is recorded:
- self-branch → self-feedback
- a removed block's successor or predecessor takes its role
- a width change over mixed widths is split per run of equal widths
- a loop's missing intermediate blocks are filled in
- passes over the configured limit are clipped

**Feedback to the architect:** the exact error and its class go back once per branch and cycle so the architect can reformulate. If an idea really can't be expressed, the architect returns its equations ("formulation") and the extension it needs; these are kept in the report under "Valid but not yet supported". Every proposal now also carries a formulation.

**Branch limits:** a generation in which nothing reached training only because of duplicates, formatting, misspecification, resource limits or engine limits doesn't count toward the 2-generation (performance) or 4-generation (exploratory) limit.

**Revisits:** every earlier rejection is re-checked for free on CPU whenever the engine version increases (now version 3). Up to 2 per cycle that now pass are trained as new candidates linked to the original; cand_020 and cand_023 should be among the first. This spending comes from the exploration pot, under the same limits.

**Reports:** a new section, "Rejected or repaired before training", lists class, exact error, repair, required extension and revisit status. Self-feedback appears in the diagrams and structural differences.

## 26. Results after the new pre-training analysis (cycle 4, revisits)

**Revisits of proposals that failed before training**, re-tested with engine version 3:
- **cand_045** (retest of cand_020, chained weight sharing):
  - making blocks 12–14 reuse block_15's weights cost +4.45 right after the change
  - after healing it was +0.55 at B and +0.196 at C
  - the mechanism is valid but loses most of what those blocks had learned; rejected as healing incomplete
- **cand_046** (retest of cand_023, self-feedback on block_15 inside the loop): level with its control (−0.0002 at C). The feedback stayed almost unused at this training length.
- **cand_044** (retest of cand_007, width change split by current width): +0.0016 at C, no effect.
- **cand_047** (retest of cand_030, loop over 13 → 13b → 14): +0.059 at A, recovered to +0.0046 at C and still closing.
- **cand_037** (retest of cand_004, "mlp-only" spelling): replace the inserted block 13b with a parallel MLP branch from block 13 into block 14.
  - −0.0076 at C, twice the screening threshold, so it was promoted
  - two more seeds on other data windows gave −0.0001 and −0.0002, so it was **not validated**
  - the first result was most likely noise in that single comparison; replication worked as intended

**Hypothesis records** (proposals made after section 24):
- cand_036 and cand_038: all three cited telemetry numbers verified; predictions refuted (+0.051 and +0.036 at B, predicted < +0.0038).
- cand_039: prediction supported, but only because the architect predicted "no worse than the threshold".
- cand_040 and cand_041: one of their two cited numbers could not be found in the telemetry; predictions refuted.

**Fixes in this round:**
- the per-cycle revisit queue is saved, so pauses can't skip or duplicate retests
- candidates interrupted mid-evaluation are finished on resume
- a promoted candidate's interrupted seed replication is finished on resume
- engine-limited proposals get priority among revisits
- valid revisits beyond the per-cycle limit stay queued for the next cycle

**Spending:** exploration $17.35 of $35, architect $1.50 of $4. No validated winner yet.

## 27. Exploration finished

**How it ended:** the search stopped because the architect's allowance ran out (each call reserves up to $0.40, and $0.29 was left). Confirmation, freezing, consolidation, the baseline and final evaluation were not started.

**Spending (ledger):**
- exploration: $32.41 of $35
- architect: $3.71 of $4
- the protected pots are untouched
- Modal's own bill was $29.88 when last checked, against a ledger total of $34.62 at that point; the ledger is conservative

**Totals:**
- 65 candidates proposed; 45 reached training
- 20 rejected before training, mostly repaired or re-tested later
- outcomes of the trained ones:
  - 17 no effect
  - 11 architecture worse
  - 9 healing incomplete (still closing the gap when stopped)
  - 1 transplant damage
  - 2 improved (promoted)
- 9 candidates were kept as exploratory parents

**Validated winner — cand_061** (branch x1, from cand_056): remove cand_056's adaptive loop and add a skip connection from block 10 to block 12.
- beats its parent's control at C on 3 seeds: −0.0071, −0.0075, −0.0072
- its hypothesis was confirmed: predicted gap at B below −0.005, measured −0.0059; all three cited numbers verified
- **cumulatively, it is not better than the original:** against the unchanged Qwen3 trained on the same total tokens it is +0.0012 at matched compute, with the same inference FLOPs
- the win is mostly undoing the parent's harmful loop; the remaining structure (original + one skip) performs on par with the original

**cand_037** (retest of cand_004): promoted on one seed (−0.0076), not validated on two more (−0.0001, −0.0002).

**Research targets:** neither was met by any candidate (−5% loss at matched compute, or −20% inference compute at comparable quality). The best cumulative results were:
- cand_037: +0.0001
- cand_048: +0.0002
- cand_061: +0.0012

All of these are within noise of the unchanged model.

**Hypothesis records** (proposals with cited evidence): 6 supported, 11 refuted, 5 untested.

**Failures of our own during this stage, all fixed:**
- about 55 empty cycles: one rejection message embedded a 31k-character spec and pushed the architect prompt past its 32k context
- architect replies cut off by an oversized prompt
- several resume gaps (revisits, interrupted replication)
- benchmark runs on full test sets
- runtime limits that were too tight

The empty cycles used about $1.30 of the architect ledger; the actual L40S charge was much lower. Nothing was spent outside the approved pots.

## 28. Extra exploration from the reserve

**Approved transfer:** $6 from the reserve, recorded in the ledger as audited transfers:
- $5 to exploration
- $1 to the architect

The reserve keeps $4.

**Result:** 21 more candidates (cand_065 to cand_085).
- 17 trained:
  - 9 no effect
  - 6 healing incomplete
  - 1 architecture worse
  - 1 promoted
- 4 rejected before training: 2 incorrectly specified, 1 formatting error, 1 duplicate

The round ended when the architect's allowance ran out; exploration had $0.68 left.

**Validated against its parent — cand_078** (branch x2, from cand_071): remove cand_071's loop at block 14 and add **self-feedback** on block 14 (the mechanism built for cand_023).
- beats its parent's control at C on 3 seeds: −0.0063, −0.0060, −0.0060
- its hypothesis was confirmed: predicted gap at B below −0.005, measured −0.0063; all cited numbers verified
- against the unchanged Qwen3 on the same tokens and compute it is +0.03%, on par, with 3.4% more inference FLOPs
- like cand_061, the win is mostly undoing a harmful change in the parent

**Fixes in this round:**
- full-graph proposals accept the block-table spelling (`hidden`, `mlp`, `heads`, `inputs`, `src`/`dst`); engine version 4
- blocks given no input follow the previous block
- an audited `--stage transfer` command for moving money between pots

**Overall after both rounds:**
- no architecture is better than the original under the cumulative matched-compute comparison
- the best results are all within ±0.0001 of the unchanged model
- neither research target was reached

**Spending (ledger):**
- exploration $39.32 of $40
- architect $4.60 of $5
- reserve $4
- confirmation $15 and the protected pots untouched

## 29. Phase 2 (gated recurrence) and wrap-up

**Review of the Phase 2 branch** (written by another agent):
- The gated-loop maths, the migration and the tests are correct.
- **Fixed:** the zero-initialised gate now has its own learning rate (1e-3). At the shared rate for new parameters, Adam could have moved it by only about 0.04 within the run.
- **Fixed:** every arm now records telemetry.
- **Added:** the runner can run a subset of arms and milestones.
- **Noted:** the adaptive replays' halting units can't move far from their starting bias at this learning rate, so they behave like fixed two-pass loops.

**Reconciliation:** before the run, Modal's bill was $42.27 against $45.23 in the ledger, so the ledger is conservative.

**Shortened run** (at your request, to wrap up today): the original model and gates at blocks 14 and 12, at about 6.2M and 15.5M tokens, compute-matched. Total cost $2.33.
- Both gates end within ±0.0003 of the original (block 14: −0.00005; block 12: +0.00011 at 15.5M).
- That is far inside the seed noise of 0.0026, so neither is a replication lead.
- The gates barely opened (RMS 0.02), and switching them off changes the loss by at most 0.0001.
- They need 2.7% more inference FLOPs and run about 4% slower on the GPU.

**Conclusion:** the mechanism is safe but unused at this scale. The full findings, budget and recommended direction are in `docs/final_report.md`.

No architecture was frozen. The protected stages and $78 are untouched, and $12.67 of confirmation and $4 of reserve remain. Total spent: $47.56 of $150.


## 30. Final training and held-out test (research complete)

**Freeze:** cand_078 was chosen and frozen: Qwen3 plus self-feedback on block 14, the most novel seed-validated architecture.

**New command options:**
- `--stage freeze --winner` records a winner chosen by the researcher, with a reason.
- Final training is capped at 50M tokens.
- Final benchmarks run fixed 500-item subsets.

**Final training:** 50.0M tokens, $2.41.

**Matched baseline:** the unchanged Qwen3 trained 64.2M tokens, so training FLOPs are equal at 2.52e17; $2.94.

**Held-out test loss:**

| Model | Test loss |
|---|---|
| Original | 2.5362 |
| Matched baseline | 2.5178 |
| Evolved cand_078 | 2.5188 (+0.0010 vs baseline; s.e. 0.042) |

ARC-Easy, HellaSwag and MMLU (500 items each) show no meaningful difference between the two trained models. Inference compute is +3.4%.

**Conclusion:** negative result. The evolved architecture is on par with a compute-matched fixed architecture, and neither research target was reached.

**Total spent:** $53.44 of $150. Details are in `docs/final_report.md`.

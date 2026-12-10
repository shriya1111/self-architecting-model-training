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
| **Total** | **$0.6710 of $150** |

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

## 11. Next: diagnose, then exploration

To run on Modal once the update is applied on the MacBook:
1. `--stage diagnose`, about $0.6–0.9 from the calibration pot
2. `--stage explore`

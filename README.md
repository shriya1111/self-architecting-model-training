# Self-Evolving Neural Architecture ($150 budget)

A pretrained **Qwen3-0.6B-Base** whose architecture changes through experiments. A branching evolutionary search, modelled on ShinkaEvolve, tries changes to dimensions, neurons, layers, loops, weight sharing and connectivity. Activation functions never change. An open-weight LLM (default Qwen3-14B, served with vLLM on Modal) proposes each change; no third-party LLM API is used. An independent evaluator then:

1. migrates the weights into the new architecture;
2. heals the model with short continued pretraining;
3. compares it with an unchanged control at three points:
   - **A**: right after the change
   - **B**: after healing
   - **C**: after extended training
4. promotes the change only if it beats that control by more than the measured noise.

The best architecture is frozen, consolidated, and compared against a fixed-architecture Qwen trained with the same FLOPs. Everything is paid from one **$150 ledger** whose protected pots can't be spent on exploration.

## Status

| Part | State |
|---|---|
| Graph engine (independent widths, block types, merges, projections, sharing, bounded loops, KV cache) | done; rebuilds Qwen3-0.6B with **identical logits** (max diff 0.0) |
| Weight migration (exact / approximate / retrain labels, optimizer-state transfer) | done |
| Budget ledger (atomic reservations, protected pots, runtime caps, [FIX 1] sizing) | done |
| Archive, lineage, parent selection, novelty, crossover, architect (vLLM on Modal) | done; not run (needs your Modal token) |
| Progressive evaluation T0–T4, cached controls, A/B/C records, lineage HTML | done |
| CPU smoke run of the whole pipeline | passes (results are mock: stamped *hypothetical*) |
| Data preparation | code done; the code-data source needs a decision (see below) |
| Modal GPU runner | written; not run (needs your Modal token) |
| Calibration and real experiments | **not started**: no money has been spent |

Checks on the real Qwen3-0.6B weights (CPU, free):

| Starting experiment | Migration | Change in output | Held-out loss |
|---|---|---|---|
| Inserted identity block | exact | 0.0 | unchanged |
| Hidden size 1024→1280 in blocks 10–17 | exact | 3.5e-5 | unchanged |
| 2× loop over blocks 12–15 | approximate | — | 2.80 → 2.97 on a 2-sentence probe (to be healed) |
| MLP redistribution | approximate | — | FineWeb-Edu 2.71 → **2.80** with activation-based pruning (4.88 with weight-size pruning) |

## Layout

```
model/          spec (YAML/JSON), graph validator + cost estimate, graph model, primitives, Qwen import
migration/      width (MLP + hidden), layer/loop/sharing/connectivity, generic transfer, optimizer state
telemetry/      lightweight per-block / per-loop statistics
architect/      architect controller (open-weight LLM on Modal), proposal schema + T0 validation
evolution/      append-only hash-chained archive, lineage, parent selection, mutation ops, crossover
experiments/    budget ledger, job runner (local / Modal), progressive evaluation (all stages)
training/       continued-pretraining loop (chunked CE, fixed data order, runtime cap, optional distillation)
evaluation/     held-out loss, retention, benchmarks (ARC-E, HellaSwag, PIQA, MMLU subset, GSM8K subset)
visualization/  static lineage HTML (tree + per-candidate A/B/C charts)
data_pipeline/  token storage + dataset preparation  (code lives here; `datasets/` only holds data,
                because a package named `datasets` would shadow the Hugging Face library)
configs/        qwen3_150usd.yaml (production), smoke.yaml (CPU), data.yaml (mixture)
modal_app.py    GPU execution on Modal
run_search.py   command-line entry point, stage by stage
```

## Running

```bash
pip install -r requirements.txt
```

```bash
python -m pytest -q tests/                     # 41 tests; RUN_QWEN=1 also checks the real 0.6B checkpoint
```

```bash
python run_search.py --config configs/smoke.yaml --stage all     # whole pipeline on CPU, mock data
```

Real run, one stage at a time (state is kept in `runs/qwen3_150usd/`):

```bash
python -m data_pipeline.prepare --config configs/data.yaml --out datasets/qwen3
```

```bash
modal token new && modal volume create ena-vol && modal volume put ena-vol datasets/qwen3 /data
```

```bash
python run_search.py --config configs/qwen3_150usd.yaml --stage setup
```

```bash
python run_search.py --config configs/qwen3_150usd.yaml --stage calibrate
```

After setup and calibration, run the remaining stages in this order, inspecting `lineage.html` and `budget_report.json` between them: `explore`, `confirm`, `freeze`, `consolidate`, `baseline`, `final`, `report`.

## Decisions still needed before paid runs

1. **Code data.** `bigcode/the-stack-smol` is gated: it needs a Hugging Face token with its terms accepted. The alternative is to choose another permissively licensed code source in `configs/data.yaml`.
2. **GPU and rates.** The hourly rates in `configs/qwen3_150usd.yaml` are placeholders. Set them from Modal's current pricing; calibration then measures throughput and resizes every token budget.
3. **Modal token.** Needed for the `setup` and `calibrate` stages, and for the architect.
4. **Architect model.** Default `Qwen/Qwen3-14B` on one L40S. Each call is billed to the $4 architect pot as wall-clock GPU time, including the cold start that loads the model, so roughly 10–25 calls fit. A larger model gives better proposals but costs more per call.

## Deviations from the plan

- Lineage visualisation uses self-contained SVG instead of pyvis, so the HTML works offline.
- Pruning uses data-driven importance, computed on a few training batches, after weight-size importance proved destructive on the real model.
- Connections can carry an explicit `projection: true` (as in the doc's spec example). This keeps exact function when a widened stream meets a non-identity boundary.

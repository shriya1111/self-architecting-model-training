# Phase 2 gated recurrence

## Run from the existing checkout

Use the Python environment that drove the original Modal runs. The checkout needs the original local ledger.sqlite, archive.jsonl and search_state.json under `runs/qwen3_150usd/`, and the same Modal workspace with the root checkpoint and dataset. Never upload that directory or credentials to GitHub. Stop other search processes first.

```bash
git fetch origin phase2-gated-recovery
git switch phase2-gated-recovery
python3 -m pytest -q tests/ && python3 phase2.py
```

The preview checks local state and prints the confirmation balance, the token milestones and maximum per-job reservations. It does not launch GPU jobs. Each reservation is settled before the next one. Actual cost depends on measured runtime. The runner refuses to reserve beyond $10 of confirmation across the experiment, including failures and retries. The ledger records actual overruns. A later job may not fit. No transfers or freezes are performed.

After a successful preview, run the following command to start paid work. It advances the ledger to confirmation, which prevents returning to the old exploration phase through the regular stage command. It deploys the updated Modal app. On a Mac, keep the driver awake with caffeinate.

```bash
caffeinate -i python3 phase2.py --execute
```

Use the same command to resume after a disconnect. Completed jobs are reused. Check the journal for failed jobs before attempting a retry. Keep the dataset, configuration and code revision fixed. Do not use the older standalone installer on this branch.

## Comparison

Every arm starts from Qwen3-0.6B-Base and the same training data offset. The shared control trains for approximately 6.2M, 15.5M and 31M cumulative tokens. The other arms use fewer tokens to match estimated training FLOPs to within 0.2%. All use the existing trainer, which restarts the learning rate schedule at each milestone while carrying optimizer state within a job.

- Replay the archived adaptive loops at block 14 (cand_071) and block 12 (cand_056).
- At each position also test a shared block F with y = F(x) and output y + g ⊙ (F(y) − y). Each channel has one learned coefficient initialized to zero. Both passes always run. This starts from the original function, and costs extra inference compute.
- In future searches the architect can request `{"op":"add_loop","blocks":["block_14"],"iterations":2,"delta_gate":true}`. Adaptive halting, reinjection, unshared weights and multiple blocks are incompatible with this option.

## Interpretation

Read `runs/qwen3_150usd/phase2.json`. A negative gap favors a variant over the measured unchanged control. A positive gate_off_minus_on means suppressing the trained gate increased validation loss with the other weights fixed. Gate RMS measures parameter movement. The ablation still executes both passes. The pretraining benchmark measures hidden-state forward throughput before training, not end-to-end decoding speed.

A replication lead must clear the calibrated loss threshold and retention check at the final milestone. This single-window comparison changes both the mixing rule and the adaptive objective. It cannot establish a general improvement. Repeat promising comparisons on independent paired windows before selecting a model. This experiment records separate checkpoints and results. It does not register a winner in the main archive. Do not use the default freeze stage to select these checkpoints. Held-out test data and protected stages remain untouched.

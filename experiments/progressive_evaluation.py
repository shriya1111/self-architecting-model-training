"""Branching evolutionary search with progressive evaluation (T0-T4).

Stages (doc section 9): calibration -> initial experiments -> healing ->
branching evolution -> confirmation -> freeze -> consolidation -> matched
baseline -> final evaluation. Every paid job goes through the shared ledger.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import pstdev
from typing import Optional

from architect.proposal_validator import Proposal, validate_proposal
from evolution.archive import Archive, Candidate, PointMetrics, PointPair
from evolution.diagnosis import diagnose, exploration_summary, lesson_line
from evolution.lineage import ancestors, lineage_totals, novelty, search_overhead
from telemetry.collect import compact as compact_telemetry
from evolution.parent_selection import SelectionWeights, score_parents, select_parent
from experiments.budget import BudgetError, CostModel, Ledger, consolidation_token_budget
from model.architecture_spec import ArchitectureSpec
from model.graph_validator import ResourceLimits, estimate


@dataclass
class SearchConfig:
    # progressive horizons (tokens); replaced by calibration-derived values
    t1_tokens: int = 1_000_000
    t2_tokens: int = 5_000_000
    t3_tokens: int = 10_000_000
    max_branches: int = 3
    proposals_per_cycle: int = 2
    max_cycles: Optional[int] = None       # None: budget and search progress decide
    patience: int = 2                      # generations without improvement before a branch closes
    max_trained_candidates: Optional[int] = None  # None: budget and search progress decide
    min_novelty: float = 0.01
    noise_multiplier: float = 2.0          # accept gaps beyond k x calibrated noise
    min_threshold: float = 0.002
    retention_tolerance: float = 0.02      # max allowed retention-loss excess over the control
    max_param_growth: float = 0.25
    max_iterations: int = 4
    dim_multiple: int = 64
    confirm_top: int = 2
    confirm_second_seed: bool = True
    consolidation_margin: float = 0.10
    distill: bool = False
    final_bench_limits: dict = field(default_factory=lambda: {"arc_easy": 500, "hellaswag": 500,
                                                                "piqa": 500, "mmlu": 500})
    max_consolidation_tokens: Optional[int] = None  # cap (smoke tests); None = use the whole protected pot
    flops_seq_len: int = 1024              # sequence length used for every FLOP estimate
    ckpt_root: Optional[str] = None        # e.g. /vol/checkpoints when jobs run on Modal
    noise_offset: int = 0                  # where in the training stream the calibration noise runs read
    replicate_seeds: int = 2               # extra seeds/data windows for every promoted candidate
    efficiency_margin: float = 0.02        # >= 2% fewer inference FLOPs than the parent = efficiency candidate
    healing_check: bool = True             # extend badly-transplanted but fast-recovering candidates to C
    performance_branches: int = 2          # branches selected and judged on loss vs control
    exploratory_branches: int = 2          # branches selected on novelty, allowed to lag while recovering
    performance_patience: int = 2          # close a performance branch after 2 unsuccessful generations
    exploratory_patience: int = 4          # exploratory branches get more room...
    exploratory_tolerance: float = 0.05    # ...as long as they stay within this gap of their control
    min_exploratory_novelty: float = 0.10  # an exploratory parent must differ from the original this much
    min_exploratory_gain: float = 0.02     # ...and add this much active novelty over its own parent
    reformulate: bool = True               # T0 errors go back to the architect once per branch and cycle
    revisit_per_cycle: int = 2             # earlier T0 rejections re-tested per cycle once the engine supports them
    stall_cycles: int = 4                  # stop after this many cycles with no new winner or exploratory parent
    capability_limits: dict = field(default_factory=lambda: {"arc_easy": 200, "hellaswag": 200})
    target_loss_reduction: float = 0.05    # research target: >= 5% lower loss at matched compute
    target_compute_reduction: float = 0.20  # or >= 20% less inference compute at comparable quality
    tag_caps: dict = field(default_factory=lambda: {"adaptive_validation": 3.0})
    bench: bool = True                     # measure inference throughput and peak memory on the GPU
    replicate_window: int = 100_000_000    # token distance between replicate data windows
    storage_free_gib: float = 1024.0       # Modal includes 1 TiB of volume storage per month
    diagnose_lrs: list = field(default_factory=lambda: [5e-5, 2e-5, 1e-5, 3e-6])
    seed: int = 0
    mock_results: bool = False             # True for CPU smoke runs: results are not experimental
    initial_experiments: list = field(default_factory=list)  # Stage 2 proposals (dicts)
    adaptive_validation: list = field(default_factory=list)  # proposals for the capped adaptive-loop check


class DataMismatchError(RuntimeError):
    """A job trained on a different dataset than the one locked for this project."""


class StagePaused(RuntimeError):
    """The CLI's time limit was reached while a remote job keeps running; re-run to resume."""


class JobError(RuntimeError):
    """A remote job failed (it has been charged)."""


class Search:
    def __init__(self, workdir: str | Path, ledger: Ledger, archive: Archive, executor, architect,
                 cost_models: dict[str, CostModel] | CostModel, cfg: SearchConfig, tokens_per_s: float,
                 eval_overhead_s: float = 60.0, gpu: Optional[str] = None,
                 cpu_cost_model: Optional[CostModel] = None, storage_per_gb_month: Optional[float] = None):
        self.dir = Path(workdir)
        self.ckpt_dir = Path(cfg.ckpt_root) if cfg.ckpt_root else self.dir / "checkpoints"
        if not cfg.ckpt_root:
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.ledger, self.archive, self.ex, self.architect = ledger, archive, executor, architect
        if isinstance(cost_models, CostModel):
            cost_models = {gpu or "default": cost_models}
        self.cost_models = dict(cost_models)          # one cost model (GPU + CPU + RAM) per GPU type
        self.cpu_cm = cpu_cost_model or CostModel(gpu_per_hour=0.0)
        self.storage_per_gb_month = storage_per_gb_month
        self.cfg = cfg
        self.gpu = gpu or next(iter(self.cost_models))
        self.tokens_per_s = tokens_per_s
        self.eval_overhead_s = eval_overhead_s
        self.deadline: Optional[float] = None   # wall-clock time at which the CLI pauses (jobs keep running)
        self.startup_allowance_s = 180.0
        self.startup_s = 90.0                     # container start + model load, in reservations          # billed container start-up when reattaching
        self.on_cycle_end = None                  # callback(cycle) - e.g. publish the reports
        self.spend_tag: Optional[str] = None      # sub-budget tag for jobs (see SearchConfig.tag_caps)
        self.rng = random.Random(cfg.seed)
        self.state_path = self.dir / "search_state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {
            "branches": {}, "threshold": None, "noise": None, "lessons": [], "cycle": 0,
            "root_flops_train": None, "root_flops_fwd": None, "winner": None, "log": []}
        # later stages run as separate processes: restore what calibration measured and chose
        cal = self.state.get("calibration") or {}
        if cal.get("selected_gpu") in self.cost_models:
            self.gpu = cal["selected_gpu"]
        if cal.get("tokens_per_s"):
            self.tokens_per_s = cal["tokens_per_s"]
        if cal.get("eval_overhead_s") is not None:
            self.eval_overhead_s = cal["eval_overhead_s"]
        if hasattr(self.ex, "gpu"):
            self.ex.gpu = self.gpu

    @property
    def cm(self) -> CostModel:
        """Cost model of the GPU type currently used for training jobs."""
        return self.cost_models[self.gpu]

    # ----------------------------------------------------------------- utils
    def _save_state(self):
        self.state_path.write_text(json.dumps(self.state, indent=1, default=str))

    def log(self, msg: str):
        self.state["log"].append(f"{time.strftime('%H:%M:%S')} {msg}")
        self._save_state()

    @property
    def source(self):
        return "mock" if self.cfg.mock_results else "measured"

    def limits(self) -> ResourceLimits:
        root = self.archive.get("root")
        return ResourceLimits(max_params=int(root.params * (1 + self.cfg.max_param_growth)),
                              max_iterations=self.cfg.max_iterations, dim_multiple=self.cfg.dim_multiple,
                              seq_len=self.cfg.flops_seq_len)

    @staticmethod
    def timeout_retryable(rec: dict) -> bool:
        err = rec.get("error") or ""
        # our own causes, never the architecture's: a runtime allowance that was too tight, or
        # code deployed before a config change ("unexpected keyword argument")
        return (rec.get("status") == "failed" and not rec.get("retried")
                and ("hit its timeout" in err or "runtime allowance" in err
                     or "unexpected keyword argument" in err
                     or "ConnectionError" in err or "nodename nor servname" in err))

    def est_cost(self, tokens: float, n_evals: int = 1, flops_ratio: float = 1.0) -> float:
        # a reservation is only a ceiling (billing uses measured time), so it is generous:
        # container start-up, slower-than-FLOPs mechanisms (loops, halting) and eval/save time
        secs = tokens * flops_ratio / self.tokens_per_s + n_evals * self.eval_overhead_s
        return (1.5 * secs + self.startup_s) / 3600 * self.cm.rate_per_hour + 0.001

    def run(self, pot: str, job: dict, max_cost: float, gpu: Optional[str] = None) -> dict:
        """Reserve -> launch detached -> wait -> settle with the measured cost.

        Every job is recorded in a journal (search_state.json) with its Modal call id and
        ledger reservation, so an interrupted stage resumes when re-run: finished jobs
        return their stored result and running jobs are reattached; nothing is paid twice.

        Billing is the job's run time (container start-up allowance and idle shutdown
        included, capped at the time actually elapsed) x (GPU + CPU + RAM) rate of the
        machine type it ran on. Failed jobs are charged too. gpu="cpu" is a CPU-only container.
        """
        jid = job["job_id"]
        if job.get("kind") in ("heal", "extend", "consolidate", "baseline", "calibrate"):
            # one training configuration for every candidate, control and the baseline
            job["train"] = {**self.state.get("train_override", {}), **(job.get("train") or {})}
        journal = self.state.setdefault("jobs", {})
        rec = journal.get(jid)
        if rec and rec["status"] == "done":
            return rec["out"]
        if rec and rec["status"] == "failed" and self.timeout_retryable(rec):
            # our own runtime estimate was too tight: one retry with twice the allowance
            journal[jid + "#timeout"] = rec
            del journal[jid]
            rec, max_cost = None, 2 * max_cost
            self.log(f"job {jid} failed for a reason of our own ({(journal[jid + '#timeout'].get('error') or '')[:60]}); "
                     f"retrying once with ${max_cost:.2f}")
            retried = True
        else:
            retried = False
        if rec and rec["status"] == "failed":
            raise JobError(f"job {jid} already failed: {rec.get('error')}")
        tag = self.spend_tag
        if rec is None:
            gpu = gpu or self.gpu
            cm = self.cpu_cm if gpu == "cpu" else self.cost_models[gpu]
            job["gpu"] = gpu
            if tag and tag in self.cfg.tag_caps:
                # from the journal, so failed and retried runs all count against the cap
                spent = sum(r.get("cost") or 0.0 for r in journal.values() if r.get("tag") == tag)
                self.state.setdefault("tag_spend", {})[tag] = spent
                if spent + max_cost > self.cfg.tag_caps[tag] + 1e-9:
                    raise BudgetError(f"{tag}: ${spent:.2f} spent of its ${self.cfg.tag_caps[tag]:.2f} cap; "
                                      f"job {jid} needs up to ${max_cost:.2f}")
            res = self.ledger.reserve(pot, jid, max_cost, cm.rate_per_hour)
            job["max_runtime_s"] = res.max_runtime_s
            try:
                call_id = self.ex.submit(job)
            except Exception as e:
                self.ledger.settle(res.id, 0.0, {"failed": 0.0}, failed=True)
                self.log(f"job {jid} could not be launched: {e}")
                raise
            rec = {"status": "running", "call_id": call_id, "reservation": res.id, "gpu": gpu, "pot": pot,
                   "started": time.time(), "max_runtime_s": res.max_runtime_s, "tag": tag,
                   "retried": retried or jid + "#timeout" in journal}
            journal[jid] = rec
            self._save_state()
        cm = self.cpu_cm if rec["gpu"] == "cpu" else self.cost_models[rec["gpu"]]
        idle = getattr(self.ex, "idle_billing_s", 0)
        while True:
            wait = 30.0
            if self.deadline is not None:
                left = self.deadline - time.time()
                if left <= 0:
                    raise StagePaused(jid)
                wait = max(1.0, min(wait, left))
            try:
                out = self.ex.poll(rec["call_id"], wait)
            except (ConnectionError, OSError, TimeoutError) as e:
                rec["conn_errors"] = rec.get("conn_errors", 0) + 1
                if not isinstance(e, (FileNotFoundError, PermissionError)) and rec["conn_errors"] <= 5:
                    # this machine lost its connection (sleep, Wi-Fi): the job itself is unaffected.
                    # (a job that itself raises a connection error fails after 5 such pauses)
                    self._save_state()
                    self.log(f"lost connection while waiting for {jid} ({type(e).__name__}); pausing")
                    raise StagePaused(jid) from e
                elapsed = min(time.time() - rec["started"], (rec["max_runtime_s"] or 0) + 300)
                cost = cm.cost(elapsed + idle)
                self.ledger.settle(rec["reservation"], sum(cost.values()), cost, failed=True)
                rec.update(status="failed", error=f"{type(e).__name__}: {e}", cost=sum(cost.values()),
                           retried=True)
                self._save_state()
                raise JobError(f"job {jid} failed: {e}") from e
            except Exception as e:
                elapsed = min(time.time() - rec["started"], (rec["max_runtime_s"] or 0) + 300)
                cost = cm.cost(elapsed + idle)
                self.ledger.settle(rec["reservation"], sum(cost.values()), cost, failed=True)
                rec.update(status="failed", error=f"{type(e).__name__}: {e}", cost=sum(cost.values()))
                if rec.get("tag"):   # failed runs count against a sub-budget cap too
                    ts = self.state.setdefault("tag_spend", {})
                    ts[rec["tag"]] = ts.get(rec["tag"], 0.0) + rec["cost"]
                self._save_state()
                self.log(f"job {jid} failed on {rec['gpu']}: {e}")
                self.account_storage()
                raise JobError(f"job {jid} failed: {e}") from e
            if out is not None:
                break
        elapsed = time.time() - rec["started"]
        if out.get("runtime_s") is not None:
            # if this machine was offline the job may have finished long ago: bill its own
            # run time plus a container start-up allowance, never more than the elapsed time
            elapsed = min(elapsed, out["runtime_s"] + self.startup_allowance_s)
        cost = cm.cost(elapsed + idle)
        self.ledger.settle(rec["reservation"], sum(cost.values()), cost)
        out["cost"] = sum(cost.values())
        if rec.get("tag") or tag:
            t = rec.get("tag") or tag
            ts = self.state.setdefault("tag_spend", {})
            ts[t] = ts.get(t, 0.0) + out["cost"]
        out["wall_s"] = elapsed
        rec.update(status="done", out=out, cost=out["cost"])
        if out.get("ckpt_bytes") and job.get("out_ckpt"):
            self.state.setdefault("storage", {}).setdefault("files", {})[job["out_ckpt"]] = out["ckpt_bytes"]
        self.account_storage()
        self.check_data(out, job)
        self._save_state()
        return out

    # ------------------------------------------------------------- data lock
    def check_data(self, out: dict, job: dict) -> None:
        """Every candidate, control and baseline must train on the same locked dataset."""
        fp = out.get("data_fingerprint")
        if not fp:
            return
        locked = self.state.get("data_fingerprint")
        if locked is None:
            self.state["data_fingerprint"] = fp
            self.log(f"training data locked: {fp}")
            self._save_state()
        elif fp != locked:
            if self.ledger.phase() in ("setup", "calibration"):
                # data may still change before exploration; calibration is then redone
                self.state["data_fingerprint"] = fp
                self.state.pop("calibration", None)
                self.log(f"training data changed before exploration ({locked} -> {fp}): calibration must be redone")
                self._save_state()
            else:
                raise DataMismatchError(
                    f"job {job['job_id']} saw dataset {fp}, but this project is locked to {locked}. "
                    "Changing data after exploration started would make the comparison with the baseline unfair; "
                    "start a new workdir instead.")

    # --------------------------------------------------------------- storage
    def account_storage(self) -> None:
        """Track volume storage (GiB-hours); charge only usage above the free allowance."""
        st = self.state.setdefault("storage", {})
        files = st.setdefault("files", {})
        now = time.time()
        last = st.get("last_accounted", now)
        st["last_accounted"] = now
        gib = sum(files.values()) / 2**30 + st.get("data_gb", 0.0) * 1e9 / 2**30
        st["current_gib"] = round(gib, 3)
        st["peak_gib"] = round(max(st.get("peak_gib", 0.0), gib), 3)
        st["gib_hours"] = st.get("gib_hours", 0.0) + gib * (now - last) / 3600
        billable = max(0.0, gib - self.cfg.storage_free_gib)
        st["billable_gib_hours"] = st.get("billable_gib_hours", 0.0) + billable * (now - last) / 3600
        if self.storage_per_gb_month is None:
            st["note"] = "storage price not set: usage is tracked but not charged"
        else:
            st["note"] = (f"{gib:.1f} GiB stored; first {self.cfg.storage_free_gib:.0f} GiB/month are free, "
                          f"then ${self.storage_per_gb_month}/GiB-month")
            owed = st["billable_gib_hours"] / 730.0 * self.storage_per_gb_month - st.get("charged", 0.0)
            if owed >= 0.01:
                self.ledger.record_expense("storage", "volume_storage", owed, "storage",
                                           note=f"{billable:.1f} GiB above the free allowance")
                st["charged"] = st.get("charged", 0.0) + owed
        self._save_state()

    def keep_weights_only(self, c: Candidate) -> None:
        """Rejected candidates keep their weights for later analysis; only optimizer state is dropped."""
        if c.checkpoint:
            self.ex.drop_optimizer_state(c.checkpoint)
            files = self.state.setdefault("storage", {}).setdefault("files", {})
            if c.checkpoint in files and c.params:
                files[c.checkpoint] = int(c.params * 2)  # bf16 weights
    def forget_file(self, path: Optional[str]) -> None:
        if path:
            self.state.setdefault("storage", {}).setdefault("files", {}).pop(path, None)

    def pm(self, m: dict, tokens: int = 0, flops: float = 0.0, cost: float = 0.0, run_id=None) -> PointMetrics:
        return PointMetrics(val_loss=m.get("val_loss"), retention=m.get("retention_loss"), tokens=tokens,
                            flops=flops, cost=cost, run_id=run_id, source=self.source,
                            benchmarks={k: v for k, v in m.items() if k.startswith("domain_")})

    def lineage_offset(self, cid: str) -> int:
        """Data cursor: tokens consumed along the primary-parent chain."""
        return int(sum(c.tokens_trained for c in ancestors(self.archive, cid)))

    def current_metrics(self, cid: str) -> dict:
        return self.archive.get(cid).evaluations.get("current", {})

    # ----------------------------------------------------- stage 0 / 1
    def register_root(self, root_ckpt: str, spec: ArchitectureSpec) -> Candidate:
        est = estimate(spec, self.cfg.flops_seq_len)
        root = Candidate(id="root", spec=spec.to_dict(), fingerprint=spec.fingerprint(), checkpoint=root_ckpt,
                         status="root", params=est.params, inference_flops_per_token=est.flops_per_token_fwd)
        self.archive.put(root, "register_root")
        self.state["root_flops_train"] = est.flops_per_token_train
        self.state["root_flops_fwd"] = est.flops_per_token_fwd
        self._save_state()
        return root

    def calibrate(self, n_seeds: int = 3, gpus: Optional[list[str]] = None) -> dict:
        """Stage 1.

        1. Benchmark every candidate GPU type on the same training job (same data, same
           settings) and keep the one with the most tokens trained per dollar, counting
           GPU + CPU + RAM.
        2. On the chosen GPU: evaluate the root, then measure T1-length noise across seeds,
           which sets the acceptance threshold.
        """
        self.ledger.advance_phase("calibration")
        root = self.archive.get("root")
        gpus = gpus or list(self.cost_models)
        bench_tokens = min(self.cfg.t1_tokens, 2_000_000)
        bench = {}
        for g in gpus:
            cm = self.cost_models[g]
            out = self.run("calibration", {"job_id": f"calibrate/throughput_{g}", "kind": "calibrate",
                                           "ckpt": root.checkpoint, "tokens": bench_tokens,
                                           "scratch_ckpt": str(self.ckpt_dir / f"_calib_{g}")},
                           1.5 * (bench_tokens / 5000 + 900) / 3600 * cm.rate_per_hour, gpu=g)
            tps = out["tokens_per_s"]
            bench[g] = {"tokens_per_s": tps, "rate_per_hour": cm.rate_per_hour,
                        "tokens_per_dollar": tps * 3600 / cm.rate_per_hour,
                        "eval_overhead_s": out["eval_seconds"] + out["load_seconds"] + out["save_seconds"],
                        "peak_mem_gb": out.get("peak_mem_gb"), "ckpt_bytes": out.get("ckpt_bytes"),
                        "job_cost": out["cost"]}
            root.cost += out["cost"]
            self.log(f"benchmark {g}: {tps:.0f} tok/s at ${cm.rate_per_hour:.4f}/h "
                     f"-> {bench[g]['tokens_per_dollar'] / 1e6:.2f}M tokens per dollar")
        best = max(bench, key=lambda g: bench[g]["tokens_per_dollar"])
        self.gpu = best
        if hasattr(self.ex, "gpu"):
            self.ex.gpu = best
        self.tokens_per_s = bench[best]["tokens_per_s"]
        self.eval_overhead_s = bench[best]["eval_overhead_s"]
        self.log(f"selected {best} for all training jobs")

        ev = self.run("calibration", {"job_id": "calibrate/root_eval", "kind": "evaluate", "ckpt": root.checkpoint,
                                      "telemetry": True}, self.est_cost(0, 1))
        root.evaluations["current"] = ev["metrics"]
        root.evaluations["telemetry"] = ev.get("telemetry", {})
        root.cost += ev["cost"]
        self.archive.put(root, "root_eval")
        self.measure_noise(n_seeds)
        self.state["calibration"] = {
            "selected_gpu": best, "benchmarks": bench,
            "tokens_per_s": self.tokens_per_s, "eval_overhead_s": self.eval_overhead_s,
            "peak_mem_gb": bench[best]["peak_mem_gb"], "ckpt_bytes": bench[best]["ckpt_bytes"],
            "cost_per_million_tokens": 1e6 / self.tokens_per_s / 3600 * self.cm.rate_per_hour}
        self.log(f"calibrated on {best}: {self.tokens_per_s:.0f} tok/s, noise std "
                 f"{self.state['noise']['val_loss_std']:.4f}, acceptance threshold {self.state['threshold']:.4f}")
        self._save_state()
        return self.state["calibration"]

    def measure_noise(self, n_seeds: int = 3) -> dict:
        """T1-length runs of the unchanged root on different data windows -> acceptance threshold."""
        root = self.archive.get("root")
        lr = self.state.get("train_override", {}).get("lr")
        tag = "" if lr is None else f"_lr{lr:g}"
        losses, rets = [], []
        for k in range(n_seeds):
            r = self.run("calibration", {"job_id": f"calibrate/noise_{k}{tag}", "kind": "extend",
                                         "parent_ckpt": root.checkpoint, "tokens": self.cfg.t1_tokens,
                                         "offset": self.cfg.noise_offset + 3 * self.cfg.t1_tokens * (k + 1)},
                         self.est_cost(self.cfg.t1_tokens, 1))
            e = r["evals"].get(str(self.cfg.t1_tokens)) or list(r["evals"].values())[-1]
            losses.append(e["val_loss"])
            rets.append(e["retention_loss"])
        noise = pstdev(losses) if len(losses) > 1 else 0.0
        self.state["noise"] = {"val_loss_std": noise, "retention_std": pstdev(rets) if len(rets) > 1 else 0.0,
                               "samples": losses, "retention_samples": rets, "lr": lr}
        self.state["threshold"] = max(self.cfg.noise_multiplier * noise, self.cfg.min_threshold)
        self._save_state()
        return self.state["noise"]

    def diagnose_training(self) -> dict:
        """Why does validation loss rise after short continued training?

        1. Sanity check: learning rate 0 must reproduce the root's loss exactly (same data,
           same code path); otherwise the training/eval pipeline itself is wrong.
        2. Learning-rate sweep on one data window, evaluated at 1/4, 1/2 and all of a T1.
        The learning rate with the lowest held-out loss becomes the project's training
        setting (for candidates, controls and the baseline alike) and the noise threshold
        is re-measured with it.
        """
        root = self.archive.get("root")
        t = self.cfg.t1_tokens
        horizons = [t // 4, t // 2, t]
        res = {"root": {k: self.current_metrics("root").get(k) for k in ("val_loss", "retention_loss")}}
        for lr in [0.0] + list(self.cfg.diagnose_lrs):
            out = self.run("calibration", {"job_id": f"diagnose/lr_{lr:g}", "kind": "extend",
                                           "parent_ckpt": root.checkpoint, "tokens": t,
                                           "offset": self.cfg.noise_offset + 3 * t, "train": {"lr": lr},
                                           "eval_at": horizons}, self.est_cost(t, 3))
            res[f"{lr:g}"] = {"evals": {h: {k: out["evals"][str(h)][k] for k in ("val_loss", "retention_loss")}
                                        for h in horizons if str(h) in out["evals"]},
                              "train_loss_curve": out["loss_curve"], "cost": out["cost"]}
            self.log(f"diagnose lr={lr:g}: val loss " + ", ".join(
                f"{h // 1000}k {v['val_loss']:.4f}" for h, v in res[f'{lr:g}']['evals'].items()))
        zero = res["0"]["evals"][t]["val_loss"]
        res["lr0_matches_root"] = abs(zero - res["root"]["val_loss"]) < 1e-3
        best = min(self.cfg.diagnose_lrs, key=lambda lr: res[f"{lr:g}"]["evals"][t]["val_loss"])
        res["selected_lr"] = best
        res["selected_beats_root"] = res[f"{best:g}"]["evals"][t]["val_loss"] < res["root"]["val_loss"]
        self.state["diagnosis"] = res
        if not res["lr0_matches_root"]:
            self.log(f"PIPELINE CHECK FAILED: lr=0 gives {zero:.4f}, root is {res['root']['val_loss']:.4f}")
            self._save_state()
            raise RuntimeError("training/evaluation pipeline mismatch at lr=0; not changing the configuration")
        self.state["train_override"] = {"lr": best}
        self.log(f"selected learning rate {best:g} for all training (candidates, controls, baseline)")
        self._save_state()
        self.measure_noise()
        self.log(f"noise re-measured at lr={best:g}: std {self.state['noise']['val_loss_std']:.4f}, "
                 f"threshold {self.state['threshold']:.4f}")
        return res

    # ------------------------------------------------------------- controls
    def control(self, parent_id: str, upto: int, extra: tuple = ()) -> Candidate:
        """FIX 2: one cached control per parent, extended lazily to the needed horizon.

        `extra` adds evaluation points (e.g. compute-matched token counts)."""
        cid = f"ctl_{parent_id}"
        parent = self.archive.get(parent_id)
        if cid in self.archive:
            ctl = self.archive.get(cid)
        else:
            ctl = Candidate(id=cid, parent_ids=[parent_id], spec=parent.spec, fingerprint=parent.fingerprint,
                            status="control", branch=parent.branch, generation=parent.generation)
        if ctl.tokens_trained >= upto:
            return ctl
        start = ctl.tokens_trained
        horizons = sorted({h for h in (self.cfg.t1_tokens, self.cfg.t1_tokens + self.cfg.t2_tokens,
                                       self.cfg.t1_tokens + self.cfg.t2_tokens + self.cfg.t3_tokens, *extra)
                           if start < h <= upto})
        src = ctl.checkpoint if ctl.checkpoint else parent.checkpoint
        out = self.run(self.pot(), {"job_id": f"{cid}/to_{upto}", "kind": "extend", "parent_ckpt": src,
                                    "tokens": upto - start, "offset": self.lineage_offset(parent_id) + start,
                                    "eval_at": [h - start for h in horizons],
                                    "out_ckpt": str(self.ckpt_dir / cid)},
                       self.est_cost(upto - start, len(horizons)))
        for h in horizons:
            ctl.evaluations[f"tokens_{h}"] = out["evals"][str(h - start)]
        ctl.tokens_trained = start + out["trained_tokens"]
        ctl.flops_trained += out["train_flops"]
        ctl.cost += out["cost"]
        ctl.checkpoint = str(self.ckpt_dir / cid)
        self.archive.put(ctl, "control")
        return ctl

    def pot(self) -> str:
        return {"exploration": "exploration", "confirmation": "confirmation"}.get(self.ledger.phase(), "exploration")

    # ----------------------------------------------------- candidate tiers
    @staticmethod
    def proposal_key(proposal: Proposal) -> str:
        d = proposal.model_dump()
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def analyse_and_repair(self, proposal: Proposal, r):
        """Classify a T0 failure; repair misspecified or unsupported-but-expressible proposals
        without changing their mechanism (up to 3 rounds). Returns (proposal, result, analysis, original_ops)."""
        from evolution.t0_analysis import classify, repair
        analysis = classify(r.reason)
        analysis["repairs"] = []
        original_ops = None
        cur = proposal
        for _ in range(3):
            if (not r.ok and analysis["class"] in ("incorrectly_specified", "unsupported", "resource_limit")
                    and cur.kind == "modify" and cur.parent in self.archive):
                parent_spec = ArchitectureSpec.from_dict(self.archive.get(cur.parent).spec)
                fixed = repair(cur.ops, parent_spec, r.reason)
                if not fixed:
                    break
                trial = cur.model_copy(deep=True)
                trial.ops = fixed[0]
                r2 = validate_proposal(trial, self.archive, self.limits(), self.cfg.min_novelty)
                analysis["repairs"].append({"notes": fixed[1], "ops": fixed[0],
                                            "result": "valid" if r2.ok else r2.reason})
                if fixed[0] == cur.ops:
                    break
                if original_ops is None:
                    original_ops = proposal.ops
                cur, r = trial, r2
                if r.ok:
                    break
                analysis["after_repair"] = classify(r.reason)
            else:
                break
        analysis["repaired"] = bool(r.ok and analysis["repairs"])
        if r.ok:
            self.log(f"T0 repair ({analysis['class']}): {'; '.join(analysis['repairs'][-1]['notes'])}")
            return cur, r, analysis, original_ops
        return proposal if original_ops is None else cur, r, analysis, original_ops

    @staticmethod
    def proposal_core(d: dict) -> str:
        """What a proposal does (parent, kind, normalized operations, graph), ignoring its prose
        and any fields added to the proposal format later, so resumes match old records."""
        from evolution.mutation import normalize_op
        ops = []
        for o in d.get("ops") or []:
            try:
                ops.append(normalize_op(o)[0])
            except Exception:
                ops.append(o)
        core = {"kind": d.get("kind", "modify"), "parent": d.get("parent"), "ops": ops,
                "new_spec": d.get("new_spec"), "crossover_with": d.get("crossover_with"),
                "take_from_b": d.get("take_from_b") or [], "revisit_of": d.get("revisit_of")}
        return json.dumps(core, sort_keys=True, default=str)

    def t0(self, proposal: Proposal, branch: Optional[str], generation: int) -> Optional[Candidate]:
        if proposal.kind == "no_change":
            self.log(f"architect chose NO_CHANGE for {proposal.parent}")
            return None
        key = self.proposal_key(proposal)
        core = self.proposal_core(proposal.model_dump())
        for existing in self.archive.all():  # resuming: the same proposal is the same candidate
            ep = existing.proposal or {}
            if ep.get("_key") == key or (ep and self.proposal_core(ep) == core):
                return None if existing.status == "rejected_t0" else existing
        r = validate_proposal(proposal, self.archive, self.limits(), self.cfg.min_novelty)
        analysis, original_ops = None, None
        if not r.ok:
            proposal, r, analysis, original_ops = self.analyse_and_repair(proposal, r)
        cid = self.archive.next_id("cand")
        parent = self.archive.get(proposal.parent)
        spec = r.spec or parent.spec
        c = Candidate(id=cid, parent_ids=[proposal.parent] + ([proposal.crossover_with] if proposal.crossover_with else []),
                      branch=branch or cid, generation=generation, spec=spec,
                      fingerprint=ArchitectureSpec.from_dict(spec).fingerprint(),
                      modifications=proposal.ops or ([{"op": "new_graph"}] if proposal.kind == "new_graph" else
                                                     [{"op": "crossover", "with": proposal.crossover_with,
                                                       "take": proposal.take_from_b}] if proposal.kind == "crossover" else []),
                      proposal={**proposal.model_dump(), "_key": key,
                                **({"original_ops": original_ops} if original_ops is not None else {})},
                      migration_label=r.migration_label,
                      migration_notes=r.migration_notes, params=r.params, inference_flops_per_token=r.flops_per_token,
                      status="proposed" if r.ok else "rejected_t0",
                      status_reason=(r.reason if not r.reason or len(r.reason) <= 1500
                                     else r.reason[:1500] + f"... [{len(r.reason) - 1500} more characters]"),
                      tier="T0")
        for p in ("A", "B", "C"):
            c.points[p] = PointPair(status="not_reached", reason="rejected at T0" if not r.ok else None)
        if analysis is not None:
            c.evaluations["t0_analysis"] = analysis
        self.record_novelty(c)
        self.archive.put(c, "t0")
        if not r.ok:
            c.evaluations["diagnosis"] = diagnose(c, self.state.get("threshold") or 0.0)
            self.record_hypothesis(c)
            self.archive.put(c, "t0_diagnosis")
            cls = (c.evaluations.get("t0_analysis") or {}).get("class", "")
            self.log(f"{cid} rejected at T0 ({cls}): {r.reason}")
            return None
        return c

    def t1(self, c: Candidate) -> Candidate:
        parent = self.archive.get(c.parent_ids[0])
        offset = self.lineage_offset(parent.id)
        job = {"job_id": f"{c.id}/T1", "kind": "heal", "parent_ckpt": parent.checkpoint, "proposal": c.proposal,
               "seed": self.cfg.seed, "eval_before": True, "tokens": self.cfg.t1_tokens, "offset": offset,
               "out_ckpt": str(self.ckpt_dir / c.id), "telemetry": True, "bench": self.cfg.bench}
        if c.proposal.get("kind") == "crossover":
            job["other_ckpt"] = self.archive.get(c.parent_ids[1]).checkpoint
        ratio = (c.inference_flops_per_token or 1) / max(parent.inference_flops_per_token or 1, 1)
        c.status, c.tier = "training", "T1"
        self.archive.put(c, "t1_start")
        try:
            out = self.run(self.pot(), job, self.est_cost(self.cfg.t1_tokens, 2, ratio))
        except (BudgetError, StagePaused):
            raise
        except Exception as e:
            c.status, c.status_reason = "failed", f"T1 job failed: {e}"
            self.record_hypothesis(c)
            self.archive.put(c, "t1_failed")
            return c
        ctl = self.control(parent.id, self.cfg.t1_tokens)
        c.checkpoint = job["out_ckpt"]
        c.migration_label = out.get("migration", {}).get("label", c.migration_label)
        c.migration_notes = out.get("migration", {}).get("notes", c.migration_notes)
        c.params, c.inference_flops_per_token = out["params"], out["inference_flops_per_token"]
        c.tokens_trained, c.flops_trained, c.cost = out["trained_tokens"], out["train_flops"], out["cost"]
        c.training_history.append({"tier": "T1", "loss_curve": out["loss_curve"], "tokens_per_s": out.get("tokens_per_s")})
        c.evaluations["telemetry"] = out.get("telemetry", {})
        b_eval = out["evals"].get(str(self.cfg.t1_tokens)) or list(out["evals"].values())[-1] if out["evals"] else None
        c.points["A"] = PointPair(candidate=self.pm(out["point_A"], run_id=job["job_id"]),
                                  control=self.pm(self.current_metrics(parent.id), run_id=f"{parent.id}/current"),
                                  control_id=parent.id, status="measured")
        if out.get("nonfinite") or b_eval is None:
            c.status, c.status_reason = "failed", "training diverged (non-finite loss)"
            c.points["B"] = PointPair(status="not_reached", reason="diverged in T1")
            c.points["C"] = PointPair(status="not_reached", reason="diverged in T1")
            self.record_hypothesis(c)
            self.archive.put(c, "t1_failed")
            self.keep_weights_only(c)
            return c
        ctl_b = ctl.evaluations[f"tokens_{self.cfg.t1_tokens}"]
        c.points["B"] = PointPair(candidate=self.pm(b_eval, c.tokens_trained, c.flops_trained, c.cost, job["job_id"]),
                                  control=self.pm(ctl_b, self.cfg.t1_tokens, run_id=ctl.id), control_id=ctl.id,
                                  status="measured")
        c.evaluations["current"] = b_eval
        c.evaluations["throughput_tokens_per_s"] = out.get("tokens_per_s")
        if out.get("bench"):
            c.evaluations["bench"] = out["bench"]
            c.evaluations["peak_train_mem_gb"] = out.get("peak_mem_gb")
        c.evaluations["train_flops_per_token"] = out.get("train_flops_per_token")
        self.record_comparisons(c, "B", b_eval, self.cfg.t1_tokens)
        if out.get("activity") is not None:
            c.evaluations["activity"] = out["activity"]
            self.record_novelty(c, out["activity"])
        self.record_cumulative(c, "B", b_eval)
        c.status = "trained"
        self.archive.put(c, "t1_done")
        self.log(f"{c.id} T1: gap A {c.points['A'].gap:+.4f}, gap B {c.points['B'].gap:+.4f}")
        return c

    def retention_ok(self, pp: PointPair) -> bool:
        if not (pp.candidate and pp.control and pp.candidate.retention is not None and pp.control.retention is not None):
            return True
        return pp.candidate.retention - pp.control.retention <= self.cfg.retention_tolerance

    def t2(self, c: Candidate) -> Candidate:
        parent = self.archive.get(c.parent_ids[0])
        upto = self.cfg.t1_tokens + self.cfg.t2_tokens
        ratio = (c.inference_flops_per_token or 1) / max(parent.inference_flops_per_token or 1, 1)
        job = {"job_id": f"{c.id}/T2", "kind": "extend", "parent_ckpt": c.checkpoint, "tokens": self.cfg.t2_tokens,
               "offset": self.lineage_offset(parent.id) + c.tokens_trained,
               # a separate output keeps the T1 checkpoint intact, so a retried T2 restarts from it
               "out_ckpt": c.checkpoint.rstrip("/") + ".T2",
               "telemetry": True, "benchmarks": bool(self.cfg.capability_limits),
               "bench_limits": self.cfg.capability_limits}
        c.tier = "T2"
        try:
            out = self.run(self.pot(), job, self.est_cost(self.cfg.t2_tokens,
                                                          3 if self.cfg.capability_limits else 1, ratio))
        except (BudgetError, StagePaused):
            raise
        except Exception as e:
            c.status, c.status_reason = "failed", f"T2 job failed: {e}"
            self.record_hypothesis(c)
            self.archive.put(c, "t2_failed")
            return c
        t1_ckpt, c.checkpoint = c.checkpoint, job["out_ckpt"]
        try:   # the T1 copy keeps its weights (the lineage record); its optimizer state is dropped
            self.ex.drop_optimizer_state(t1_ckpt)
            files = self.state.setdefault("storage", {}).setdefault("files", {})
            if t1_ckpt in files and c.params:
                files[t1_ckpt] = int(c.params * 2)
        except Exception as e:
            self.log(f"{c.id}: could not trim the T1 checkpoint: {e}")
        ctl = self.control(parent.id, upto)
        c.tokens_trained += out["trained_tokens"]
        c.flops_trained += out["train_flops"]
        c.cost += out["cost"]
        c.training_history.append({"tier": "T2", "loss_curve": out["loss_curve"]})
        c.evaluations["telemetry"] = out.get("telemetry", c.evaluations.get("telemetry", {}))
        e = list(out["evals"].values())[-1]
        c.evaluations["current"] = e
        c.evaluations["T2"] = e
        if out.get("capabilities"):
            c.evaluations["capabilities"] = out["capabilities"]
        c.points["C"] = PointPair(candidate=self.pm(e, c.tokens_trained, c.flops_trained, c.cost, job["job_id"]),
                                  control=self.pm(ctl.evaluations[f"tokens_{upto}"], upto, run_id=ctl.id),
                                  control_id=ctl.id, status="measured")
        self.record_comparisons(c, "C", e, upto)
        if out.get("activity") is not None:
            c.evaluations["activity"] = out["activity"]
            self.record_novelty(c, out["activity"])
        self.record_cumulative(c, "C", e)
        self.archive.put(c, "t2_done")
        self.log(f"{c.id} T2: gap C {c.points['C'].gap:+.4f}")
        return c

    def evaluate_candidate(self, c: Candidate, promote_best: bool) -> Candidate:
        """T1 -> (T2) with promotion rules; sets status and applies storage rules (FIX 4).

        Idempotent on resume: a candidate that already has a decision is returned as is,
        so its tokens and cost are never counted twice (they set every later data offset).
        """
        if c.status == "failed" and any(k.startswith(c.id + "/") and self.timeout_retryable(r)
                                        for k, r in self.state.get("jobs", {}).items()):
            c.status, c.status_reason = "proposed", None    # one retry after a runtime-allowance timeout
        if c.status in ("promoted", "rejected", "failed", "selected"):
            return c
        thr = self.state["threshold"]
        c = self.t1(c)
        if c.status == "failed":
            return c
        gb = c.points["B"].gap
        ga = c.points["A"].gap or 0.0
        eff = self.record_efficiency(c)
        cheaper = eff["flops_vs_parent"] <= 1 - self.cfg.efficiency_margin
        clear_win = gb < -thr and self.retention_ok(c.points["B"])
        efficient = cheaper and gb <= thr and self.retention_ok(c.points["B"])
        # level at A and at B (well inside the noise): extending such a candidate has never changed its
        # outcome, so exploratory T2 is spent only on candidates that moved
        no_effect = abs(ga) < thr / 4 and abs(gb) < thr / 4
        plausible = gb < thr and self.retention_ok(c.points["B"]) and promote_best and not no_effect
        # a bad weight transplant that heals fast deserves more tokens before judging the architecture
        healing = (self.cfg.healing_check and ga > 5 * thr and gb > thr and gb <= 0.5 * ga
                   and self.ledger.available(self.pot()) > 3 * self.est_cost(self.cfg.t2_tokens, 2))
        if healing:
            c.evaluations["healing_check"] = (f"transplant cost {ga:+.4f} at A, recovered to {gb:+.4f} at B: "
                                              f"extended to C before judging the architecture")
            self.log(f"{c.id}: healing check (A {ga:+.4f} -> B {gb:+.4f}), extending to C")
        if clear_win or efficient or plausible or healing:
            c = self.t2(c)
            if c.status == "failed":
                return c
            gc = c.points["C"].gap
            ret_ok = self.retention_ok(c.points["C"])
            if gc < -thr and ret_ok:
                c.evaluations["win_type"] = "loss"
                c.status, c.status_reason = "promoted", f"beats control by {-gc:.4f} at C (threshold {thr:.4f})"
            elif cheaper and gc <= thr and ret_ok:
                ok, why = self.check_measured_efficiency(c)
                c.evaluations["efficiency_check"] = why
                if ok:
                    c.evaluations["win_type"] = "efficiency"
                    c.status, c.status_reason = "promoted", (
                        f"efficiency (preliminary): {100 * (1 - eff['flops_vs_parent']):.1f}% fewer FLOPs/token, "
                        f"{why}; loss within noise of the control (gap {gc:+.4f}) - within-noise is preliminary "
                        f"evidence, not proof of equal quality")
            if c.status == "promoted":
                self.archive.put(c, "promoted")
                c = self.replicate(c)
            else:
                extra = f"; {c.evaluations['efficiency_check']}" if c.evaluations.get("efficiency_check") else ""
                c.status, c.status_reason = "rejected", f"gap at C {gc:+.4f} not beyond threshold {thr:.4f}{extra}"
                self.keep_weights_only(c)
        else:
            c.status = "rejected"
            c.status_reason = (f"gap at B {gb:+.4f} (threshold {thr:.4f})" if self.retention_ok(c.points["B"])
                               else "knowledge retention below tolerance at B")
            c.points["C"] = PointPair(status="not_reached", reason="rejected at T1")
            self.keep_weights_only(c)   # kept for analysis (weights only)
        c.evaluations["diagnosis"] = diagnose(c, thr)
        c.evaluations["role"] = self.role_of(c)
        self.record_hypothesis(c)
        self.archive.put(c, "decision")
        self.log(f"{c.id}: {c.status} - {c.evaluations['diagnosis']['category']}: "
                 f"{c.evaluations['diagnosis']['explanation']}")
        return c

    def record_novelty(self, c: Candidate, activity: Optional[dict] = None) -> None:
        """Structural novelty; once trained, only ACTIVE mechanisms count (activity-aware)."""
        from evolution.novelty import score as novelty_score
        root = ArchitectureSpec.from_dict(self.archive.get("root").spec)
        others = [ArchitectureSpec.from_dict(o.spec) for o in self.archive.all()
                  if o.id not in (c.id, "root") and o.parent_ids and o.status not in ("control", "rejected_t0")]
        activity = activity if activity is not None else c.evaluations.get("activity")
        nv = novelty_score(ArchitectureSpec.from_dict(c.spec), root, others, activity)
        if activity is not None and "novelty" in c.evaluations and not c.evaluations["novelty"].get("activity_aware"):
            nv["structural_novelty_before_training"] = c.evaluations["novelty"]["novelty_vs_root"]
        c.evaluations["novelty"] = nv
        chain = ancestors(self.archive, c.parent_ids[0]) if c.parent_ids else []
        c.evaluations["depth"] = {"generations": len(chain),
                                  "accumulated_changes": len(c.modifications) +
                                  sum(len(a.modifications) for a in chain)}

    def record_hypothesis(self, c: Candidate) -> None:
        """Check the architect's cited numbers and prediction against what was measured."""
        from evolution.hypothesis import judge
        if not (c.proposal or {}).get("_key") and not c.proposal:
            return
        try:
            parent = self.archive.get(c.parent_ids[0]) if c.parent_ids else None
            tel = (parent.evaluations.get("telemetry") if parent else None) or {}
            c.evaluations["hypothesis"] = judge(c, self.archive, tel)
            self.log(f"{c.id} hypothesis: {c.evaluations['hypothesis']['reasoning_supported']} — "
                     f"{c.evaluations['hypothesis']['summary']}")
        except Exception as e:   # a malformed hypothesis never stops the search
            c.evaluations["hypothesis"] = {"summary": f"could not be checked: {e}", "reasoning_supported": "untested"}

    def refresh_roles(self) -> None:
        """Re-score novelty (from each candidate's measured activity) and roles under the current rules."""
        for c in self.archive.all():
            if (not c.parent_ids or c.status in ("control", "rejected_t0", "proposed", "training")
                    or "diagnosis" not in c.evaluations):
                continue
            before = (c.evaluations.get("role"), (c.evaluations.get("novelty") or {}).get("novelty_vs_root"))
            self.record_novelty(c)
            c.evaluations["role"] = self.role_of(c)
            if (c.evaluations["role"], c.evaluations["novelty"]["novelty_vs_root"]) != before:
                self.archive.put(c, "rescored")

    def parent_novelty(self, c: Candidate) -> float:
        """Novelty of the parent (computed and stored if missing); the root's is 0."""
        if not c.parent_ids or c.parent_ids[0] == "root":
            return 0.0
        p = self.archive.get(c.parent_ids[0])
        if "novelty" not in p.evaluations:
            self.record_novelty(p)
            self.archive.put(p, "novelty")
        return p.evaluations["novelty"]["novelty_vs_root"]

    def role_of(self, c: Candidate) -> str:
        """validated_winner > winner_candidate > exploratory_parent > rejected.

        An exploratory parent must add ACTIVE novelty of its own: a child whose new
        structure went unused only inherits its parent's novelty and earns nothing."""
        if c.status in ("promoted", "selected"):
            return "validated_winner" if c.evaluations.get("validated") else "winner_candidate"
        d = c.evaluations.get("diagnosis") or {}
        nov = (c.evaluations.get("novelty") or {}).get("novelty_vs_root", 0.0)
        g = c.points["C"].gap if c.points["C"].gap is not None else c.points["B"].gap
        if (c.checkpoint and g is not None and g <= self.cfg.exploratory_tolerance
                and nov >= self.cfg.min_exploratory_novelty
                and nov - self.parent_novelty(c) >= self.cfg.min_exploratory_gain
                and d.get("category") in ("healing_incomplete", "transplant_damage", "no_effect",
                                          "improved_not_confirmed")):
            return "exploratory_parent"   # unconventional, still recovering or level: worth building on
        return "rejected"

    def pareto(self) -> list[str]:
        """Non-dominated set on (gap to control: lower, FLOPs vs original: lower, novelty: higher)."""
        root_f = self.archive.get("root").inference_flops_per_token or 1.0
        pts = {}
        for c in self.archive.all():
            if not c.parent_ids or c.status in ("control", "rejected_t0", "proposed", "training"):
                continue
            g = c.points["C"].gap if c.points["C"].gap is not None else c.points["B"].gap
            if g is None:
                continue
            nov = (c.evaluations.get("novelty") or {}).get("novelty_vs_root", 0.0)
            pts[c.id] = (g, (c.inference_flops_per_token or root_f) / root_f, -nov)
        front = [a for a, va in pts.items()
                 if not any(all(x <= y for x, y in zip(vb, va)) and vb != va for b, vb in pts.items() if b != a)]
        self.state["pareto"] = front
        return front

    def parent_bench(self, parent_id: str) -> Optional[dict]:
        """Measured throughput/memory of the parent on the same GPU type (cached)."""
        p = self.archive.get(parent_id)
        if p.evaluations.get("bench"):
            return p.evaluations["bench"]
        if not p.checkpoint:
            return None
        out = self.run(self.pot(), {"job_id": f"bench/{parent_id}", "kind": "bench", "ckpt": p.checkpoint},
                       self.est_cost(0, 1))
        p.evaluations["bench"] = out["bench"]
        self.archive.put(p, "bench")
        return out["bench"]

    def check_measured_efficiency(self, c: Candidate) -> tuple[bool, str]:
        """A FLOP saving only counts if the GPU actually runs faster and memory doesn't grow."""
        cb = c.evaluations.get("bench")
        pb = self.parent_bench(c.parent_ids[0])
        if not cb or not pb:
            return False, "no measured benchmark available"
        speed = cb["tokens_per_s"] / pb["tokens_per_s"]
        mem = (cb["peak_mem_gb"] / pb["peak_mem_gb"]) if cb.get("peak_mem_gb") and pb.get("peak_mem_gb") else 1.0
        c.evaluations["measured_efficiency"] = {"inference_speedup": speed, "peak_mem_ratio": mem,
                                                "candidate": cb, "parent": pb}
        need = 1 + self.cfg.efficiency_margin / 2
        if speed < need:
            return False, f"measured inference speed x{speed:.3f} (needs >= x{need:.3f}): FLOP saving not realised"
        if mem > 1.02:
            return False, f"peak memory x{mem:.3f} vs parent"
        return True, f"measured inference speed x{speed:.3f}, peak memory x{mem:.3f}"

    # ------------------------------------------------------- comparisons
    def record_efficiency(self, c: Candidate) -> dict:
        """Compute cost relative to the parent and to the original model (tracked for every candidate)."""
        parent = self.archive.get(c.parent_ids[0])
        root = self.archive.get("root")
        root_tps = (self.state.get("calibration") or {}).get("tokens_per_s")
        eff = {"flops_vs_parent": (c.inference_flops_per_token or 1) / max(parent.inference_flops_per_token or 1, 1),
               "flops_vs_root": (c.inference_flops_per_token or 1) / max(root.inference_flops_per_token or 1, 1),
               "params_vs_root": (c.params or 0) / max(root.params or 1, 1),
               "throughput_vs_root": (c.evaluations.get("throughput_tokens_per_s") or 0) / root_tps
               if root_tps else None}
        c.evaluations["efficiency"] = eff
        return eff

    def ctl_loss_at(self, parent_id: str, tokens: int) -> tuple[dict, bool]:
        """Control metrics at `tokens` (training more if needed). Returns (metrics, interpolated)."""
        ctl = self.archive.get(f"ctl_{parent_id}") if f"ctl_{parent_id}" in self.archive else None
        if ctl is None or tokens > ctl.tokens_trained:
            ctl = self.control(parent_id, tokens, extra=(tokens,))
        if f"tokens_{tokens}" in ctl.evaluations:
            return ctl.evaluations[f"tokens_{tokens}"], False
        pts = {0: self.current_metrics(parent_id)}
        for k, v in ctl.evaluations.items():
            if k.startswith("tokens_"):
                pts[int(k.split("_")[1])] = v
        xs = sorted(pts)
        lo = max(x for x in xs if x <= tokens)
        above = [x for x in xs if x >= tokens]
        # past the last evaluation point but within what the control trained (batch rounding):
        # the last point stands in, the difference being a fraction of a batch
        hi = min(above) if above else lo
        w = 0.0 if hi == lo else (tokens - lo) / (hi - lo)
        mix = {m: (1 - w) * pts[lo][m] + w * pts[hi][m] for m in ("val_loss", "retention_loss")
               if m in pts[lo] and m in pts[hi]}
        return mix, True

    def record_comparisons(self, c: Candidate, point: str, cand_eval: dict, tokens: int) -> None:
        """Gap vs the original Qwen3 checkpoint and vs the control at matched compute."""
        root = self.current_metrics("root")
        c.evaluations.setdefault("vs_root", {})[point] = {
            "val_loss": cand_eval["val_loss"] - root["val_loss"],
            "retention_loss": cand_eval["retention_loss"] - root["retention_loss"]}
        parent = self.archive.get(c.parent_ids[0])
        ratio = (c.inference_flops_per_token or 1.0) / max(parent.inference_flops_per_token or 1.0, 1.0)
        # same compute per token -> the token-matched control point is also the compute-matched one
        matched_tokens = tokens if abs(ratio - 1.0) < 0.005 else max(1, int(round(tokens * ratio)))
        ctl, interp = self.ctl_loss_at(parent.id, matched_tokens)
        c.evaluations.setdefault("compute_matched", {})[point] = {
            "flops_ratio": ratio, "control_tokens": matched_tokens, "interpolated": interp,
            "gap_val_loss": cand_eval["val_loss"] - ctl["val_loss"],
            "gap_retention_loss": cand_eval["retention_loss"] - ctl.get("retention_loss", float("nan"))}

    def record_cumulative(self, c: Candidate, point: str, cand_eval: dict) -> None:
        """Against the ORIGINAL model and an unchanged model trained on the whole lineage's budget.

        The cumulative baseline is the original Qwen3 trained (unchanged) on the same token
        stream for as many tokens as the lineage used (matched tokens), or for as many tokens as
        the lineage's training FLOPs would buy it (matched compute)."""
        root = self.archive.get("root")
        root_m = self.current_metrics("root")
        lineage = ancestors(self.archive, c.parent_ids[0])
        cum_tokens = int(sum(a.tokens_trained for a in lineage) + c.tokens_trained)
        cum_flops = sum(a.flops_trained for a in lineage) + c.flops_trained
        root_fpt = self.state.get("root_flops_train") or 1.0
        matched_compute_tokens = max(1, int(round(cum_flops / root_fpt)))
        base_tok, interp_t = self.ctl_loss_at("root", cum_tokens)
        base_cmp, interp_c = self.ctl_loss_at("root", matched_compute_tokens)
        v = cand_eval["val_loss"]
        rel_cmp = (v - base_cmp["val_loss"]) / base_cmp["val_loss"]
        flops_ratio = (c.inference_flops_per_token or 1.0) / (root.inference_flops_per_token or 1.0)
        measured = (c.evaluations.get("measured_efficiency") or {}).get("inference_speedup")
        thr = self.state.get("threshold") or 0.0
        entry = {
            "cumulative_tokens": cum_tokens, "cumulative_train_flops": cum_flops,
            "vs_original": v - root_m["val_loss"],
            "vs_cumulative_baseline_matched_tokens": v - base_tok["val_loss"],
            "vs_cumulative_baseline_matched_compute": v - base_cmp["val_loss"],
            "relative_loss_change_matched_compute": rel_cmp,
            "baseline_interpolated": interp_t or interp_c,
            "inference_flops_vs_original": flops_ratio,
            "meets_loss_target": rel_cmp <= -self.cfg.target_loss_reduction,
            "meets_compute_target": (flops_ratio <= 1 - self.cfg.target_compute_reduction
                                     and (v - base_cmp["val_loss"]) <= thr
                                     and (measured is None or measured >= 1.0)),
        }
        c.evaluations.setdefault("cumulative", {})[point] = entry
        if entry["meets_loss_target"] or entry["meets_compute_target"]:
            self.log(f"{c.id} meets a research target at {point}: "
                     f"{100 * rel_cmp:+.1f}% loss at matched compute, {100 * (flops_ratio - 1):+.1f}% inference FLOPs")

    def replicate(self, c: Candidate) -> Candidate:
        """Re-run a promoted change with other seeds on other data windows, each against its own
        control on the same window. A change counts as validated only if every seed beats its
        control at C by more than the threshold."""
        thr = self.state["threshold"]
        parent = self.archive.get(c.parent_ids[0])
        upto = self.cfg.t1_tokens + self.cfg.t2_tokens
        reps = c.evaluations.setdefault("replicates", [])
        done = {r["seed"] for r in reps}
        for k in range(1, self.cfg.replicate_seeds + 1):
            if k in done:
                continue
            window = self.lineage_offset(parent.id) + k * self.cfg.replicate_window
            ratio = (c.inference_flops_per_token or 1) / max(parent.inference_flops_per_token or 1, 1)
            need = self.est_cost(upto, 2, ratio) + self.est_cost(upto, 2)
            if self.ledger.available(self.pot()) < need:
                self.log(f"{c.id}: replicate seed {k} skipped, not enough left in the {self.pot()} pot")
                break
            cand = self.run(self.pot(), {"job_id": f"{c.id}/rep{k}", "kind": "heal", "parent_ckpt": parent.checkpoint,
                                         "proposal": c.proposal, "seed": self.cfg.seed + k, "tokens": upto,
                                         "offset": window, "eval_at": [self.cfg.t1_tokens, upto]},
                            self.est_cost(upto, 2, ratio))
            ctl = self.run(self.pot(), {"job_id": f"ctl_{parent.id}/w{k}", "kind": "extend",
                                        "parent_ckpt": parent.checkpoint, "tokens": upto, "offset": window,
                                        "eval_at": [self.cfg.t1_tokens, upto]},
                           self.est_cost(upto, 2))
            ce, ke = cand["evals"], ctl["evals"]
            rep = {"seed": k, "data_offset": window, "cost": cand["cost"] + ctl["cost"],
                   "gap_B": ce[str(self.cfg.t1_tokens)]["val_loss"] - ke[str(self.cfg.t1_tokens)]["val_loss"],
                   "gap_C": ce[str(upto)]["val_loss"] - ke[str(upto)]["val_loss"],
                   "candidate_C": ce[str(upto)]["val_loss"], "control_C": ke[str(upto)]["val_loss"]}
            reps.append(rep)
            c.cost += cand["cost"]
            self.archive.put(c, "replicate")
            self.log(f"{c.id} replicate seed {k}: gap C {rep['gap_C']:+.4f}")
        gaps = [c.points["C"].gap] + [r["gap_C"] for r in reps]
        c.evaluations["seed_gaps_C"] = gaps
        if c.evaluations.get("win_type") == "efficiency":   # cheaper and never worse beyond noise
            c.evaluations["validated"] = len(gaps) > 1 and all(g <= thr for g in gaps)
        else:                                                # better than the control on every seed
            c.evaluations["validated"] = len(gaps) > 1 and all(g < -thr for g in gaps)
        c.status_reason += (f"; validated across {len(gaps)} seeds" if c.evaluations["validated"]
                            else f"; NOT validated across seeds (gaps {', '.join(f'{g:+.4f}' for g in gaps)})")
        return c

    # --------------------------------------------------------- stages 2-4
    def trained_count(self) -> int:
        return sum(1 for c in self.archive.all() if c.status in ("trained", "promoted", "rejected", "selected")
                   and c.tier in ("T1", "T2", "T3"))

    def can_afford_t1(self) -> bool:
        need = self.est_cost(self.cfg.t1_tokens, 2) + self.est_cost(self.cfg.t1_tokens, 1)  # candidate + control
        return self.ledger.available(self.pot()) >= need

    def initial_experiments(self):
        """Stage 2: hand-designed seed candidates establish the first branches."""
        self.ledger.advance_phase("exploration")
        results = []
        for i, p in enumerate(self.cfg.initial_experiments):
            if not self.can_afford_t1():
                break
            prop = Proposal.model_validate({"parent": "root", **p})
            c = self.t0(prop, None, 1)
            if c is None:
                continue
            results.append(self.evaluate_candidate(c, promote_best=True))
        ranked = sorted([c for c in results if c.status != "failed"],
                        key=lambda c: (c.points["C"].gap if c.points["C"].gap is not None else 1e9,
                                       c.points["B"].gap if c.points["B"].gap is not None else 1e9))
        for k, c in enumerate(ranked):
            self.state["branches"][c.branch] = {"active": k < self.cfg.max_branches, "best": c.id, "stale": 0}
        self._save_state()
        return results

    def lessons(self) -> list[str]:
        thr = self.state.get("threshold") or 0.0
        out = [l for l in (lesson_line(c, thr) for c in self.archive.all()) if l]
        return out[-25:]

    def validate_adaptive(self, proposals: list[dict]) -> dict:
        """Initial validation of adaptive recurrence, capped at tag_caps['adaptive_validation'].

        Each proposal is a normal candidate (same T0/T1/T2, controls, diagnosis) in its own
        exploratory branch 'adaptive'; spending stops at the cap even mid-way."""
        st = self.state.setdefault("adaptive_validation", {"done": False, "candidates": []})
        if st["done"]:
            return st
        self.state["branches"].setdefault("adaptive", {"active": True, "best": "root", "stale": 0,
                                                       "kind": "exploratory", "seed_parent": "root"})
        self.spend_tag = "adaptive_validation"
        try:
            for p in proposals:
                prop = Proposal.model_validate(p)
                c = self.t0(prop, "adaptive", self.archive.get(prop.parent).generation + 1)
                if c is None:
                    continue
                if c.id not in st["candidates"]:
                    st["candidates"].append(c.id)
                    self._save_state()
                try:
                    c = self.evaluate_candidate(c, promote_best=True)
                except BudgetError as e:
                    self.log(f"adaptive validation stopped at its cap: {e}")
                    c = self.archive.get(c.id)
                    if c.status in ("proposed", "training", "trained"):
                        c.status = "rejected"
                        c.status_reason = (c.status_reason or "") + "; adaptive-validation $3 cap reached"
                        c.evaluations["diagnosis"] = diagnose(c, self.state.get("threshold") or 0.0)
                        self.archive.put(c, "cap")
                    break
                self.branch_improved("adaptive", c)
        finally:
            self.spend_tag = None
        st["done"] = True
        st["spent"] = self.state.get("tag_spend", {}).get("adaptive_validation", 0.0)
        self.log(f"adaptive validation finished: {st['candidates']} for ${st['spent']:.2f}")
        self._save_state()
        return st

    def assign_branch_kinds(self) -> None:
        """Performance branches are judged on loss; exploratory ones on novelty and recovery."""
        br = self.state["branches"]
        if all("kind" in v for v in br.values()):
            return
        def gap(b):
            c = self.archive.get(br[b]["best"])
            g = c.points["C"].gap if c.points["C"].gap is not None else c.points["B"].gap
            return 1e9 if g is None else g
        def nov(b):
            c = self.archive.get(br[b]["best"])
            if "novelty" not in c.evaluations:
                self.record_novelty(c)
                self.archive.put(c, "novelty")
            return c.evaluations["novelty"]["novelty_vs_root"]
        ranked = sorted(br, key=gap)
        perf = ranked[: self.cfg.performance_branches]
        rest = sorted([b for b in br if b not in perf], key=nov, reverse=True)
        expl = rest[: self.cfg.exploratory_branches]
        for b in br:
            br[b]["kind"] = "performance" if b in perf else "exploratory"
            br[b]["active"] = b in perf or b in expl
            br[b]["stale"] = 0
        self.log(f"branch kinds: performance {perf}, exploratory {expl}")
        self._save_state()

    def open_exploratory_branch(self) -> bool:
        """Start a fresh exploratory branch from the original model (a radical idea)."""
        n = sum(1 for b in self.state["branches"] if b.startswith("x"))
        b = f"x{n + 1}"
        self.state["branches"][b] = {"active": True, "best": "root", "stale": 0, "kind": "exploratory",
                                     "seed_parent": "root"}
        self.log(f"opened exploratory branch {b} from the original model")
        self._save_state()
        return True

    def patience(self, kind: str) -> int:
        return self.cfg.performance_patience if kind == "performance" else self.cfg.exploratory_patience

    def branch_improved(self, b: str, c: Candidate) -> bool:
        st = self.state["branches"][b]
        best = self.archive.get(st["best"])
        if st.get("kind", "performance") == "performance":
            if c.status == "promoted" and (best.points["C"].candidate is None or
                                           c.points["C"].candidate.val_loss < best.points["C"].candidate.val_loss):
                st["best"] = c.id
                return True
            return False
        # exploratory: more novel while still viable, or a winner
        role = c.evaluations.get("role")
        nov = (c.evaluations.get("novelty") or {}).get("novelty_vs_root", 0.0)
        best_nov = (best.evaluations.get("novelty") or {}).get("novelty_vs_root", 0.0)
        if role in ("validated_winner", "winner_candidate") or (role == "exploratory_parent" and nov > best_nov):
            st["best"] = c.id
            return True
        return False

    def evolve(self):
        """Stage 4: cycles over performance and exploratory branches until the budget or progress stops it."""
        self.assign_branch_kinds()
        while self.cfg.max_cycles is None or self.state["cycle"] < self.cfg.max_cycles:
            br = self.state["branches"]
            n_expl = sum(1 for v in br.values() if v["active"] and v.get("kind") == "exploratory")
            if n_expl < self.cfg.exploratory_branches and self.can_afford_t1() and \
                    self.ledger.available("architect_api") >= getattr(self.architect, "max_cost_per_call", 0):
                self.open_exploratory_branch()
                continue
            active = [b for b, v in br.items() if v["active"]]
            if not active:
                if not self.reopen_branch():
                    self.log("no active branches left")
                    break
                continue
            if (self.cfg.max_trained_candidates and self.trained_count() >= self.cfg.max_trained_candidates) \
                    or not self.can_afford_t1():
                self.log("exploration allocation exhausted (or candidate cap reached)")
                break
            self.state["stalled_cycles"] = self.count_stalled_cycles()
            if getattr(self, "arch_fail_streak", 0) >= 4:   # counted within this run
                self.log("the architect failed 4 times in a row: exploration stopped for a human to look "
                         "(these failures do not count as architectural results)")
                break
            if self.state.get("stalled_cycles", 0) >= self.cfg.stall_cycles:
                self.log(f"no new winner or exploratory parent in {self.cfg.stall_cycles} cycles: search stopped")
                break
            cycle = self.state["cycle"] + 1
            self.refresh_roles()
            self.finish_incomplete()
            rkey = f"revisits/{cycle}"
            rv = self.state.get(rkey)
            if self.cfg.revisit_per_cycle and not (rv is True or (isinstance(rv, dict) and rv.get("done"))):
                if not isinstance(rv, dict):   # choose once per cycle; a resumed run re-uses the choice
                    rv = self.state[rkey] = {"queued": [{"old": old.id, "proposal": prop.model_dump()} for old, prop
                                                        in self.revisit_rejected(self.cfg.revisit_per_cycle)],
                                             "done": False}
                    self._save_state()
                for q in rv["queued"]:
                    if not self.can_afford_t1():
                        break
                    old = self.archive.get(q["old"])
                    prop = Proposal.model_validate(q["proposal"])
                    ob = old.branch if old.branch in br else None
                    c = self.t0(prop, ob, self.archive.get(prop.parent).generation + 1)
                    if c is not None:
                        c = self.evaluate_candidate(c, promote_best=True)
                        if ob:
                            self.branch_improved(ob, c)
                rv["done"] = True
                self._save_state()
            plans = self.state.setdefault("cycle_plans", {})
            progress = False
            for b in active:
                plan_key = f"{cycle}/{b}"
                plan = plans.get(plan_key, {})
                if plan.get("done"):
                    progress = progress or plan.get("progress", False)
                    continue  # resumed: this branch already finished this cycle
                if not self.can_afford_t1():
                    break
                kind = br[b].get("kind", "performance")
                if "parent" in plan:
                    parent = self.archive.get(plan["parent"])
                else:
                    w = (SelectionWeights(performance=1.0, novelty=0.2) if kind == "performance"
                         else SelectionWeights(performance=0.4, novelty=1.5, trajectory=0.8))
                    pick = select_parent(self.archive, self.rng, active_branches=[b],
                                         root_flops=self.state["root_flops_fwd"], w=w)
                    if pick is None and br[b].get("seed_parent"):
                        parent = self.archive.get(br[b]["seed_parent"])
                    elif pick is None:
                        continue
                    else:
                        parent = self.archive.get(pick.id)
                    if parent.checkpoint is None:
                        continue
                    plan = plans[plan_key] = {"parent": parent.id}
                    self._save_state()
                objective = (
                    "PERFORMANCE branch: beat the control by more than the threshold at C. Combine several "
                    "interacting structural changes if they reinforce each other." if kind == "performance" else
                    "EXPLORATORY branch: maximise structural novelty (recurrence, weight sharing, branching, "
                    "learned merges, heterogeneous widths, attention-only / MLP-only blocks, new graphs) while "
                    "staying viable. Propose bold multi-change structures; temporary underperformance is "
                    "acceptable if healing can recover it.")
                context = {"lessons": self.lessons(), "branches": active, "branch_kind": kind,
                           "objective": objective,
                           "branch_bests": [br[x]["best"] for x in active],
                           "exploration_so_far": exploration_summary(self.archive.all()),
                           "parent_novelty": self.archive.get(parent.id).evaluations.get("novelty"),
                           "exploration_priority": (
                               "Optimise for BOTH novelty and performance. Most attempts so far changed MLP widths "
                               "or block counts. Prefer ideas tried least: recurrence, weight sharing, branching, "
                               "skip connectivity, learned merges, heterogeneous widths, or a new graph. Each "
                               "proposal may contain several interacting operations (up to 8)."),
                           "max_iterations": self.cfg.max_iterations, "max_param_growth": self.cfg.max_param_growth,
                           "remaining": {"exploration_dollars": round(self.ledger.available("exploration"), 2),
                                         "architect_dollars": round(self.ledger.available("architect_api"), 2),
                                         "approx_T1_cost": round(self.est_cost(self.cfg.t1_tokens, 2), 3)}}
                if "proposals" in plan:
                    proposals = [Proposal.model_validate(p) for p in plan["proposals"]]
                else:
                    proposals = self.ask_architect(plan, parent, context, f"architect/{plan_key}")
                    if proposals is None:   # architect budget exhausted
                        return
                improved, tested, invalid, failed_t0 = self.run_proposals(proposals, parent, b, kind, plan)
                plan["tested"] = tested or invalid
                # validation errors go back to the architect once per branch and cycle, to reformulate
                if (failed_t0 or "reformulation" in plan) and self.cfg.reformulate and self.can_afford_t1():
                    rplan = plan.setdefault("reformulation", {})
                    self._save_state()
                    rctx = dict(context, task=(
                        f"Some of your proposals for {parent.id} were rejected BEFORE training by our checks. "
                        f"For each, keep the computational mechanism you intended and express it correctly with "
                        f"the operations available (new: add_feedback for y = f(x + g(y)); chained share_weights). "
                        f"If our engine truly cannot express it, return kind 'no_change' with 'formulation' "
                        f"(the computation in equations) and 'required_extension' (what the engine would need)."),
                                rejected_before_training=failed_t0)
                    rprops = ([Proposal.model_validate(p) for p in rplan["proposals"]] if "proposals" in rplan
                              else self.ask_architect(rplan, parent, rctx, f"architect/{plan_key}/reformulate"))
                    if rprops:
                        if not rplan.get("unsupported_recorded"):
                            for rp in rprops:
                                if rp.kind == "no_change" and (rp.formulation or rp.required_extension):
                                    self.record_unsupported(rp, parent.id)
                            rplan["unsupported_recorded"] = True
                        i2, t2_, inv2, _ = self.run_proposals(rprops, parent, b, kind, plan)
                        improved, tested, invalid = improved or i2, tested or t2_, invalid or inv2
                        plan["tested"] = tested or invalid
                st = br[b]
                if improved:
                    st["stale"] = 0
                elif tested or invalid:
                    st["stale"] += 1
                else:   # only formatting errors, duplicates or engine limits: not a failed generation
                    self.log(f"branch {b}: no proposal reached training for reasons outside the architecture; "
                             f"this generation does not count toward the branch's rejection limit")
                plan["done"] = True
                if st["stale"] >= self.patience(kind):
                    st["active"] = False
                    self.log(f"{kind} branch {b} closed after {st['stale']} generations without improvement")
                self._save_state()
            self.state["cycle"] = cycle  # only a fully finished cycle counts
            self.state["stalled_cycles"] = self.count_stalled_cycles()
            self.pareto()
            self._save_state()
            if self.on_cycle_end:
                self.on_cycle_end(cycle)

    def run_proposals(self, proposals, parent: Candidate, b: str, kind: str, plan: dict):
        """T0 -> T1/T2 for a batch. Returns (improved, any trained, any architecturally invalid,
        T0 failures to feed back to the architect)."""
        improved = tested = invalid = False
        failed = []
        for prop in proposals:
            if prop.kind == "no_change":
                continue
            if prop.parent != parent.id and prop.parent not in self.archive:
                prop.parent = parent.id
            n_before = len(self.archive.all())
            c = self.t0(prop, b, parent.generation + 1)
            if c is None:
                newest = self.archive.all()[-1] if len(self.archive.all()) > n_before else None
                if newest is not None and newest.status == "rejected_t0":
                    a = newest.evaluations.get("t0_analysis") or {}
                    invalid = invalid or a.get("class") == "mathematically_invalid"
                    failed.append({"candidate": newest.id, "ops": prop.ops, "kind": prop.kind,
                                   "hypothesis": prop.hypothesis or prop.reasoning,
                                   "class": a.get("class"), "error": a.get("error"),
                                   "explanation": a.get("explanation"),
                                   "repair_tried": [x["notes"] for x in a.get("repairs", [])]})
                continue
            if not self.can_afford_t1():
                continue
            c = self.evaluate_candidate(c, promote_best=(kind == "exploratory"))
            tested = True
            improved = self.branch_improved(b, c) or improved
            if c.evaluations.get("role") in ("validated_winner", "winner_candidate", "exploratory_parent"):
                plan["progress"] = True
        return improved, tested, invalid, failed

    def count_stalled_cycles(self) -> int:
        """Finished cycles since the last one with a new winner or exploratory parent, counting only
        cycles in which something was actually tested: a cycle lost to architect formatting errors,
        duplicates or engine limits does not bring the search closer to stopping."""
        plans = self.state.get("cycle_plans", {})
        by_cycle: dict[int, list] = {}
        for k, p in plans.items():
            by_cycle.setdefault(int(k.split("/")[0]), []).append(p)
        stalled = 0
        for cyc in range(self.state.get("cycle", 0), 0, -1):
            ps = by_cycle.get(cyc, [])
            if any(p.get("progress") for p in ps):
                break
            tested = any(self.plan_tested(p) for p in ps)
            rv = self.state.get(f"revisits/{cyc}")
            tested = tested or (isinstance(rv, dict) and bool(rv.get("queued")))
            if tested:
                stalled += 1
        return stalled

    def plan_tested(self, plan: dict) -> bool:
        if "tested" in plan:
            return bool(plan["tested"])
        props = list(plan.get("proposals") or []) + list((plan.get("reformulation") or {}).get("proposals") or [])
        cores = {self.proposal_core(p) for p in props}
        return any(c.status not in ("rejected_t0", "proposed") and c.proposal and
                   self.proposal_core(c.proposal) in cores for c in self.archive.all())

    def finish_incomplete(self) -> None:
        """Candidates left mid-evaluation by an interrupted step (e.g. a revisit) are completed,
        including a promoted candidate whose seed replication was interrupted."""
        thr = self.state.get("threshold") or 0.0
        for c in self.archive.all():
            if c.status == "promoted" and "seed_gaps_C" not in c.evaluations and self.can_afford_t1():
                self.log(f"{c.id}: finishing its interrupted seed replication")
                c = self.replicate(c)
                c.evaluations["diagnosis"] = diagnose(c, thr)
                c.evaluations["role"] = self.role_of(c)
                self.record_hypothesis(c)
                self.archive.put(c, "decision")
                self.log(f"{c.id}: {c.status} - {c.status_reason}")
                if c.branch in self.state["branches"]:
                    self.branch_improved(c.branch, c)
        for c in self.archive.all():
            if (c.parent_ids and c.status in ("proposed", "training", "trained") and c.tier != "T0"
                    and not c.id.startswith("ctl_") and self.can_afford_t1()):
                self.log(f"{c.id}: finishing an evaluation that was interrupted")
                c = self.evaluate_candidate(c, promote_best=True)
                if c.branch in self.state["branches"]:
                    self.branch_improved(c.branch, c)

    def record_unsupported(self, prop: Proposal, parent_id: str) -> None:
        """Keep a valid-but-unsupported architecture: its reasoning, equations and the extension it needs."""
        reg = self.state.setdefault("unsupported_proposals", [])
        reg.append({"parent": parent_id, "cycle": self.state.get("cycle", 0) + 1, "reasoning": prop.reasoning,
                    "hypothesis": prop.hypothesis, "formulation": prop.formulation,
                    "required_extension": prop.required_extension, "ops": prop.ops})
        self.log(f"unsupported architecture kept for later (needs: {prop.required_extension or 'unspecified'})")
        self._save_state()

    def revisit_rejected(self, limit: int) -> list:
        """Re-check proposals rejected before training for reasons outside the architecture, once per
        engine version; those that now pass are queued as new candidates (linked by revisit_of)."""
        from evolution.t0_analysis import ENGINE_VERSION, classify
        queued = []
        rank = {"unsupported": 0, "incorrectly_specified": 1, "formatting_error": 2}
        def prio(c):
            a = c.evaluations.get("t0_analysis") or classify(c.status_reason or "")
            return rank.get(a.get("class"), 9)
        for c in sorted(self.archive.all(), key=prio):   # engine limitations first
            if c.status != "rejected_t0" or not c.proposal or c.proposal.get("revisit_of"):
                continue
            a = c.evaluations.get("t0_analysis") or {**classify(c.status_reason or ""), "engine_version": 1}
            if a.get("class") not in ("incorrectly_specified", "unsupported", "formatting_error"):
                continue
            rv = c.evaluations.get("revisit") or {}
            checked = rv.get("engine_version", a.get("engine_version", 1))
            if checked >= ENGINE_VERSION and rv.get("result") != "valid" and \
                    (rv or a.get("engine_version") == ENGINE_VERSION):
                continue   # already found still failing with this engine
            if any((o.proposal or {}).get("revisit_of") == c.id for o in self.archive.all()):
                continue
            d = {k: v for k, v in c.proposal.items() if k in Proposal.model_fields}
            d["ops"] = c.proposal.get("original_ops") or d.get("ops") or []
            d["revisit_of"] = c.id
            prop = Proposal.model_validate(d)
            r = validate_proposal(prop, self.archive, self.limits(), self.cfg.min_novelty)
            if not r.ok:
                prop2, r, _, _ = self.analyse_and_repair(prop, r)
            c.evaluations["revisit"] = {"engine_version": ENGINE_VERSION, "result": "valid" if r.ok else r.reason}
            self.archive.put(c, "revisit_check")   # valid ones not taken now stay queued for the next cycle
            if r.ok and len(queued) < limit:
                queued.append((c, prop))
                self.log(f"{c.id} (rejected before training: {a.get('class')}) now passes with engine "
                         f"version {ENGINE_VERSION}: re-tested")
        return queued

    def ask_architect(self, plan: dict, parent: Candidate, context: dict, job_id: str):
        """Journaled, detached architect call: survives pauses and never pays twice."""
        if not hasattr(self.architect, "start"):
            try:
                props = self.architect.propose(parent, self.archive, compact_telemetry(parent.evaluations.get("telemetry", {})),
                                               context, self.cfg.proposals_per_cycle)
            except BudgetError as e:
                self.log(f"architect budget exhausted: {e}")
                return None
        else:
            if "architect_call" not in plan:
                try:
                    plan["architect_call"] = self.architect.start(
                        parent, self.archive, compact_telemetry(parent.evaluations.get("telemetry", {})), context,
                        self.cfg.proposals_per_cycle, job_id)
                except BudgetError as e:
                    self.log(f"architect budget exhausted: {e}")
                    return None
                self._save_state()
            while True:
                wait = 30.0
                if self.deadline is not None:
                    left = self.deadline - time.time()
                    if left <= 0:
                        raise StagePaused(job_id)
                    wait = max(1.0, min(wait, left))
                try:
                    props = self.architect.finish(plan["architect_call"], wait)
                except Exception as e:
                    plan["architect_failed"] = str(e)[:2000]
                    plan["proposals"] = []
                    self.arch_fail_streak = getattr(self, "arch_fail_streak", 0) + 1
                    self.log(f"architect call {job_id} failed (charged): {e}")
                    self._save_state()
                    return []
                if props is not None:
                    break
        plan["proposals"] = [p.model_dump() for p in props]
        self.arch_fail_streak = 0
        self._save_state()
        return props

    def reopen_branch(self) -> bool:
        """Revisit the most promising closed branch (unsuccessful ideas stay in the archive)."""
        closed = [(b, s) for b, s in self.state["branches"].items() if not s["active"]]
        cands = [(b, self.archive.get(s["best"])) for b, s in closed if s.get("reopened", 0) < 1]
        cands = [(b, c) for b, c in cands if c.checkpoint]
        if not cands:
            return False
        b, c = min(cands, key=lambda bc: bc[1].points["C"].gap if bc[1].points["C"].gap is not None else 1e9)
        s = self.state["branches"][b]
        s.update(active=True, stale=0, reopened=s.get("reopened", 0) + 1)
        self.log(f"reopened branch {b}")
        return True

    # ----------------------------------------------------- stages 5 / 6
    def ranking(self) -> list[Candidate]:
        pool = [c for c in self.archive.all() if c.status == "promoted" and c.points["C"].gap is not None]
        return sorted(pool, key=lambda c: c.points["C"].gap)

    def pareto_front(self) -> list[str]:
        pool = [c for c in self.archive.all() if c.points["C"].candidate is not None or c.id == "root"]
        def vec(c):
            loss = c.points["C"].candidate.val_loss if c.points["C"].candidate else self.current_metrics(c.id).get("val_loss")
            return (loss, c.params or 0, c.inference_flops_per_token or 0)
        front = []
        for a in pool:
            va = vec(a)
            if va[0] is None:
                continue
            dominated = any(all(x <= y for x, y in zip(vec(b), va)) and vec(b) != va
                            for b in pool if b.id != a.id and vec(b)[0] is not None)
            if not dominated:
                front.append(a.id)
        return front

    def confirm(self) -> list[Candidate]:
        """Stage 5: longer training (T3) + a second seed where affordable."""
        self.ledger.advance_phase("confirmation")
        top = self.ranking()[: self.cfg.confirm_top]
        confirmed = []
        upto = self.cfg.t1_tokens + self.cfg.t2_tokens + self.cfg.t3_tokens
        for c in top:
            parent = self.archive.get(c.parent_ids[0])
            ratio = (c.inference_flops_per_token or 1) / max(parent.inference_flops_per_token or 1, 1)
            try:
                out = self.run("confirmation", {"job_id": f"{c.id}/T3", "kind": "extend", "parent_ckpt": c.checkpoint,
                                                "tokens": self.cfg.t3_tokens, "out_ckpt": c.checkpoint,
                                                "offset": self.lineage_offset(parent.id) + c.tokens_trained},
                               self.est_cost(self.cfg.t3_tokens, 1, ratio))
                ctl = self.control(parent.id, upto)
            except BudgetError as e:
                self.log(f"confirmation stopped: {e}")
                break
            c.tokens_trained += out["trained_tokens"]
            c.flops_trained += out["train_flops"]
            c.cost += out["cost"]
            e = list(out["evals"].values())[-1]
            c.evaluations["T3"] = e
            c.evaluations["current"] = e
            c.evaluations["T3_control"] = ctl.evaluations[f"tokens_{upto}"]
            c.tier = "T3"
            gap = e["val_loss"] - ctl.evaluations[f"tokens_{upto}"]["val_loss"]
            c.evaluations["T3_gap"] = gap
            self.archive.put(c, "t3_done")
            self.log(f"{c.id} T3 confirmation gap {gap:+.4f}")
            confirmed.append(c)
        if self.cfg.confirm_second_seed and confirmed:
            best = min(confirmed, key=lambda c: c.evaluations["T3_gap"])
            prop = dict(best.proposal)
            try:
                rid = f"{best.id}_seed2"
                parent = self.archive.get(best.parent_ids[0])
                out = self.run("confirmation", {"job_id": f"{rid}/T1+T2", "kind": "heal", "parent_ckpt": parent.checkpoint,
                                                "proposal": prop, "seed": self.cfg.seed + 1,
                                                "tokens": self.cfg.t1_tokens + self.cfg.t2_tokens,
                                                "offset": self.lineage_offset(parent.id) + 50_000_000},
                               self.est_cost(self.cfg.t1_tokens + self.cfg.t2_tokens, 1))
                ctl_gap = best.points["C"].gap
                rep = list(out["evals"].values())[-1]["val_loss"] - best.points["C"].control.val_loss
                best.evaluations["seed2"] = {"gap_C_seed1": ctl_gap, "gap_C_seed2_approx": rep,
                                             "note": "seed 2 uses a different migration seed and data window; "
                                                     "its control is approximated by seed 1's control"}
                self.archive.put(best, "seed2")
            except BudgetError as e:
                self.log(f"second seed skipped: {e}")
        return confirmed

    def freeze(self, winner: Optional[str] = None, reason: str = "") -> str:
        """Stage 6: pick the winner, or keep the original architecture (negative result).

        `winner` names a candidate chosen by the researcher (recorded with `reason`); it must be a
        candidate validated across seeds, or "root" for the original architecture."""
        thr = self.state["threshold"]
        if winner is not None:
            w = self.archive.get(winner)
            if winner != "root":
                if not (w.status == "promoted" and w.evaluations.get("validated")):
                    raise ValueError(f"{winner} is not a seed-validated candidate")
                w.status, w.status_reason = "selected", f"chosen for final training: {reason}"
                self.archive.put(w, "freeze")
            self.log(f"frozen: {winner} ({reason})")
            self.state["winner"] = winner
            self.state["winner_reason"] = reason
            self.ledger.advance_phase("frozen")
            self._save_state()
            return winner
        confirmed = [c for c in self.archive.all() if c.tier == "T3" and c.evaluations.get("T3_gap") is not None]
        if confirmed:
            # confirmation ran: only candidates whose advantage persisted are eligible
            cands = [c for c in confirmed if c.evaluations["T3_gap"] < -thr and self.retention_ok(c.points["C"])]
        else:
            # confirmation could not run (budget): fall back to promoted candidates at point C
            cands = [c for c in self.ranking() if self.retention_ok(c.points["C"])]
        if cands:
            w = min(cands, key=lambda c: c.evaluations.get("T3_gap", c.points["C"].gap))
            w.status, w.status_reason = "selected", "strongest supported architecture"
            self.archive.put(w, "freeze")
            winner = w.id
        else:
            winner = "root"
            self.log("no modified architecture showed a convincing advantage; keeping the original architecture")
        self.state["winner"] = winner
        self.ledger.advance_phase("frozen")
        self._save_state()
        # FIX 4: free storage held by everything else
        for c in self.archive.all():
            if c.id not in (winner, "root") and c.checkpoint:
                self.ex.drop_optimizer_state(c.checkpoint)
        return winner

    # ----------------------------------------------------- stages 7-9
    def consolidate(self) -> dict:
        winner = self.archive.get(self.state["winner"])
        lin = lineage_totals(self.archive, winner.id)
        root_fpt = self.state["root_flops_train"]
        cpt_root = self.cm.rate_per_hour / 3600 / self.tokens_per_s
        win_fpt = estimate(ArchitectureSpec.from_dict(winner.spec), self.cfg.flops_seq_len).flops_per_token_train
        cpt_win = cpt_root * win_fpt / root_fpt
        lineage_baseline_cost = lin["flops"] / root_fpt * cpt_root
        plan = consolidation_token_budget(self.ledger.available("baseline"), lineage_baseline_cost, cpt_win,
                                          self.ledger.available("consolidation") * 0.95, self.cfg.consolidation_margin)
        tokens = plan["consolidation_tokens"]
        if self.cfg.max_consolidation_tokens:
            tokens = min(tokens, self.cfg.max_consolidation_tokens)
        job = {"job_id": f"{winner.id}/consolidate", "kind": "consolidate", "parent_ckpt": winner.checkpoint,
               "tokens": tokens, "offset": self.lineage_offset(winner.id), "out_ckpt": str(self.ckpt_dir / "final"),
               "keep_optimizer": False}
        if self.cfg.distill:
            job["teacher_ckpt"] = self.archive.get("root").checkpoint
            job["train"] = {"distill_alpha": 0.5}
        out = self.run("consolidation", job, min(self.ledger.available("consolidation"),
                                                 self.est_cost(tokens, 1, win_fpt / root_fpt * (1.4 if self.cfg.distill else 1))))
        e = list(out["evals"].values())[-1]
        self.state["consolidation"] = {"tokens": out["trained_tokens"], "flops": out["train_flops"], "cost": out["cost"],
                                       "metrics": e, "plan": plan, "lineage": lin, "ckpt": job["out_ckpt"]}
        self.ledger.advance_phase("consolidated")
        self._save_state()
        return self.state["consolidation"]

    def baseline(self) -> dict:
        """Stage 8: unchanged Qwen, same data, FLOPs matched to lineage + consolidation."""
        winner = self.archive.get(self.state["winner"])
        lin = lineage_totals(self.archive, winner.id)
        cons = self.state["consolidation"]
        target_flops = lin["flops"] + cons["flops"]
        tokens = int(target_flops / self.state["root_flops_train"])
        out = self.run("baseline", {"job_id": "baseline/flop_matched", "kind": "baseline",
                                    "parent_ckpt": self.archive.get("root").checkpoint, "tokens": tokens,
                                    "offset": 0, "out_ckpt": str(self.ckpt_dir / "baseline"),
                                    "keep_optimizer": False},
                       min(self.ledger.available("baseline"), self.est_cost(tokens, 1)))
        e = list(out["evals"].values())[-1]
        self.state["baseline"] = {"tokens": out["trained_tokens"], "flops": out["train_flops"], "cost": out["cost"],
                                  "metrics": e, "target_flops": target_flops, "ckpt": str(self.ckpt_dir / "baseline"),
                                  "stopped_early": out.get("stopped_early", False)}
        # the winner's point C becomes: after consolidation vs the matched baseline
        if winner.id != "root":
            winner.evaluations["C_T2"] = winner.points["C"].model_dump()
            winner.points["C"] = PointPair(
                candidate=self.pm(cons["metrics"], winner.tokens_trained + cons["tokens"],
                                  lin["flops"] + cons["flops"], cons["cost"], f"{winner.id}/consolidate"),
                control=self.pm(e, out["trained_tokens"], out["train_flops"], out["cost"], "baseline/flop_matched"),
                control_id="baseline", status="measured", reason="after final consolidation vs FLOP-matched baseline")
            self.archive.put(winner, "consolidated")
        self._save_state()
        return self.state["baseline"]

    def final_evaluation(self, benchmarks: bool = False) -> dict:
        """Stage 9: independent test split (never used for selection)."""
        self.ledger.advance_phase("final") if self.ledger.phase() == "consolidated" else None
        models = {"original_qwen": self.archive.get("root").checkpoint,
                  "fixed_architecture_baseline": self.state["baseline"]["ckpt"],
                  "evolved_consolidated": self.state["consolidation"]["ckpt"]}
        res = {}
        for name, ck in models.items():
            job = {"job_id": f"final/{name}", "kind": "evaluate", "ckpt": ck, "test": True,
                   "benchmarks": benchmarks}
            if benchmarks and self.cfg.final_bench_limits:
                job["bench_limits"] = self.cfg.final_bench_limits   # a fixed subset of each benchmark
            out = self.run("final_eval", job, self.est_cost(0, 6 if benchmarks else 2))
            res[name] = {"test_loss": out["test"]["loss"], "test_stderr": out["test"]["stderr"],
                         "selection_metrics": out["metrics"], "benchmarks": out.get("benchmarks", {})}
        winner = self.archive.get(self.state["winner"])
        res["_meta"] = {"winner": winner.id, "winner_params": winner.params,
                        "winner_inference_flops_per_token": winner.inference_flops_per_token,
                        "root_inference_flops_per_token": self.state["root_flops_fwd"],
                        "winner_lineage": lineage_totals(self.archive, winner.id),
                        "search_overhead_not_on_lineage": search_overhead(self.archive, winner.id),
                        "pareto_front": self.pareto_front(), "source": self.source}
        self.state["final"] = res
        self._save_state()
        return res

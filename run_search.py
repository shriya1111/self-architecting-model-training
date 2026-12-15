"""Command-line entry point.

    python run_search.py --config configs/smoke.yaml --stage all
    python run_search.py --config configs/qwen3_150usd.yaml --stage setup
    python run_search.py --config configs/qwen3_150usd.yaml --stage data
    python run_search.py --config configs/qwen3_150usd.yaml --stage calibrate
    ... explore | confirm | freeze | consolidate | baseline | final | report

Stages can be run one at a time; state lives in the workdir (ledger, archive,
search_state.json, checkpoints), so a stage can be resumed after inspection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import torch
import yaml

from architect.external_controller import ModalArchitect, ScriptedArchitect
from evolution.archive import Archive
from experiments.budget import CostModel, Ledger
from experiments.candidate_runner import LocalExecutor, RunnerEnv, save_checkpoint
from experiments.progressive_evaluation import Search, SearchConfig, StagePaused
from visualization.lineage_viz import render


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


def make_root(cfg: dict, workdir: Path) -> str:
    out = workdir / "checkpoints" / "root"
    if (out / "model.pt").exists():
        return str(out)
    r = cfg["root"]
    if r["source"] == "qwen":
        from model.qwen_import import load_qwen
        spec, sd, _ = load_qwen(r["repo"])
    else:
        from model.architecture_spec import sequential_spec
        from model.graph_model import GraphModel
        torch.manual_seed(0)
        spec = sequential_spec(name="tiny_root", **{k: v for k, v in r.items() if k != "source"})
        sd = GraphModel(spec).state_dict()
    save_checkpoint(out, spec, sd)
    return str(out)


def default_script() -> list[list[dict]]:
    """Proposals used by the scripted (offline) architect in smoke runs."""
    return [
        [{"kind": "modify", "ops": [{"op": "set_mlp_width", "node": "block_2", "width": 192}],
          "expected_benefit": "more MLP capacity", "predicted_val_loss_delta": -0.01},
         {"kind": "modify", "ops": [{"op": "add_skip", "src": "block_0", "dst": "block_3"}],
          "expected_benefit": "skip connection", "predicted_val_loss_delta": -0.002}],
        [{"kind": "modify", "ops": [{"op": "add_parallel_branch", "src": "block_0", "dst": "block_2",
                                     "id": "branch_x", "type": "mlp"}],
          "expected_benefit": "parallel MLP branch", "predicted_val_loss_delta": -0.005},
         {"kind": "modify", "ops": [{"op": "add_parallel_branch", "src": "block_1", "dst": "block_1",
                                     "id": "self_fb", "type": "mlp"}],
          "evidence": [{"node": "block_1", "metric": "grad", "value": 0.5}],
          "hypothesis": "let block_1 refine its own output", "mechanism": "feed block_1's output back",
          "prediction": {"metric": "new_mechanism_activity", "comparison": ">", "threshold": 0.01,
                         "validates_if": "the feedback is used", "invalidates_if": "it stays at zero"},
          "expected_benefit": "self-feedback (written as a cycle: repaired at T0)", "predicted_val_loss_delta": -0.001},
         {"kind": "modify", "ops": [{"op": "share_weights", "node": "block_0", "target": "block_1"},
                                    {"op": "share_weights", "node": "block_1", "target": "block_2"}],
          "expected_benefit": "chained sharing", "predicted_val_loss_delta": 0.0}],
    ]


def build(cfg_path: str):
    cfg = load_config(cfg_path)
    wd = Path(cfg["workdir"])
    wd.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(wd / "ledger.sqlite", total=cfg.get("total_budget", 150.0))
    try:
        ledger.init_pots()
    except Exception:
        pass  # already initialised
    archive = Archive(wd / "archive.jsonl")
    c = cfg["compute"]
    gpus = c.get("gpus") or {c.get("gpu", "default"): c["gpu_per_hour"]}

    def cost_model(gpu_rate, cores, mem):
        return CostModel(gpu_per_hour=gpu_rate, cpu_core_per_hour=c.get("cpu_core_per_hour", 0),
                         mem_gb_per_hour=c.get("mem_gb_per_hour", 0), cpu_cores=cores, mem_gb=mem)

    # every GPU type is billed for its GPU plus the container's CPU cores and RAM
    cost_models = {g: cost_model(r, c.get("cpu_cores", 4), c.get("mem_gb", 32)) for g, r in gpus.items()}
    cpu_cm = cost_model(0.0, c.get("cpu_job_cores", 4), c.get("cpu_job_mem_gb", 32))
    env = RunnerEnv(**cfg["runner"])
    if c["executor"] == "local":
        ex = LocalExecutor(env)
    else:
        from modal_app import ModalExecutor
        ex = ModalExecutor(env, gpu=c.get("default_gpu") or next(iter(gpus)))
    a = cfg["architect"]
    if a["kind"] == "modal":
        arch_cm = cost_model(gpus.get(a.get("gpu", "L40S"), a.get("gpu_per_hour", 0)),
                             a.get("cpu_cores", 4), a.get("mem_gb", 48))
        architect = ModalArchitect(ledger, model=a["model"], gpu=a.get("gpu", "L40S"),
                                   gpu_per_hour=arch_cm.rate_per_hour,
                                   max_cost_per_call=a.get("max_cost_per_call", 0.40),
                                   temperature=a.get("temperature", 0.7), max_tokens=a.get("max_tokens", 4096),
                                   log_path=str(wd / "architect_log.jsonl"))
    else:
        architect = ScriptedArchitect(a.get("script") or default_script())
    scfg = SearchConfig(**{"flops_seq_len": cfg["runner"].get("train", {}).get("seq_len", 1024), **cfg["search"]})
    search = Search(wd, ledger, archive, ex, architect, cost_models, scfg, c.get("initial_tokens_per_s", 10000),
                    gpu=c.get("default_gpu"), cpu_cost_model=cpu_cm,
                    storage_per_gb_month=c.get("storage_per_gib_month", c.get("storage_per_gb_month")))
    return cfg, search


def publish_reports(cfg: dict, s: Search, label: str) -> dict:
    """Regenerate the reports, copy them into report/ and push them to the current branch.

    Runs on the machine that drives Modal (it has the repository's git credentials).
    Failures are logged, never fatal: the search continues and the next publish retries."""
    import shutil
    import subprocess
    out = report(s)
    if not cfg.get("publish_reports"):
        return out
    src, dst = s.dir / "report", Path("report")
    (dst / "charts").mkdir(parents=True, exist_ok=True)
    for f in ("evolution_report.html", "architect_actions.md"):
        shutil.copy(src / f, dst / f)
    for f in (src / "charts").glob("*.svg"):
        shutil.copy(f, dst / "charts" / f.name)
    msg = (f"Reports: {label}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n"
           "Claude-Session: https://claude.ai/code/session_0131zGtxn3pp95D4TRwK3622")
    try:
        subprocess.run(["git", "add", "report"], check=True, capture_output=True, text=True)
        if subprocess.run(["git", "diff", "--cached", "--quiet"]).returncode == 0:
            s.log(f"reports unchanged ({label}); nothing to push")
            return out
        subprocess.run(["git", "commit", "-q", "-m", msg], check=True, capture_output=True, text=True)
        branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], check=True,
                                capture_output=True, text=True).stdout.strip()
        r = subprocess.run(["git", "push", "origin", branch], capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            # the branch moved on GitHub: take those commits in only if they touch no code or
            # configuration (a running search must never pick up new code mid-run)
            subprocess.run(["git", "fetch", "-q", "--no-tags", "origin", branch], capture_output=True, timeout=120)
            changed = subprocess.run(["git", "diff", "--name-only", "HEAD...FETCH_HEAD"], capture_output=True,
                                     text=True).stdout.split()
            if changed and all(not f.endswith((".py", ".yaml", ".yml", ".txt", ".toml")) for f in changed):
                rb = subprocess.run(["git", "rebase", "-q", "FETCH_HEAD"], capture_output=True, text=True)
                if rb.returncode != 0:
                    subprocess.run(["git", "rebase", "--abort"], capture_output=True)
                else:
                    r = subprocess.run(["git", "push", "origin", branch], capture_output=True, text=True,
                                       timeout=120)
        s.log(f"reports pushed ({label})" if r.returncode == 0 else
              f"reports committed locally; not pushed yet ({label}): GitHub has newer commits with code "
              f"changes, which are merged between runs")
    except Exception as e:  # noqa: BLE001
        s.log(f"publishing reports failed ({label}): {e}")
    return out


def reconcile(cfg: dict, s: Search, apply: bool = False) -> dict:
    """Compare the ledger with Modal's bill; optionally correct unreconciled architect calls."""
    from experiments.reconcile import estimate_architect_call, fetch_billing, summarize
    from visualization.evolution_report import load_architect_log
    first = sqlite3.connect(s.ledger.path).execute("SELECT MIN(created) FROM reservations").fetchone()[0]
    start = time.strftime("%Y-%m-%d", time.gmtime(first or time.time()))
    rows = fetch_billing(start)
    bill = summarize(rows)
    rep = s.ledger.report()
    out = {"modal_bill": bill, "ledger_spent": rep["spent"],
           "difference_bill_minus_ledger": round(bill["total"] - rep["spent"], 4),
           "note": "the ledger also holds storage that Modal hasn't billed (free allowance) and its own "
                   "start-up allowances; Modal bills network egress, which the ledger doesn't model"}
    a = cfg["architect"]
    gpu_rate = cfg["compute"]["gpus"][a.get("gpu", "L40S")]
    full = s.architect.gpu_per_hour if hasattr(s.architect, "gpu_per_hour") else gpu_rate
    calls = [{"started": e["time"] - e["seconds"], "seconds": e["seconds"] + 10}
             for e in load_architect_log(s.dir / "architect_log.jsonl")]
    results = []
    for u in s.state.get("unreconciled_architect_calls", []):
        if u.get("reconciled"):
            results.append(u)
            continue
        others = [c for c in calls if c["started"] + c["seconds"] >= u["started"] - 3600]
        est = estimate_architect_call(rows, u["started"], others, gpu_rate, full)
        r = {**u, "estimate": est}
        if est is None:
            r["status"] = "waiting for Modal's final hourly bill"
        elif apply:
            old = s.ledger.adjust(u["reservation"], est["call_cost_full_rate"],
                                  f"reconciled against Modal billing: {est['call_gpu_seconds']} GPU-seconds")
            u.update(reconciled=True, old_charge=old, new_charge=est["call_cost_full_rate"])
            r.update(u, status="adjusted")
            s.log(f"architect call {u['reservation']} reconciled: ${old:.3f} -> ${est['call_cost_full_rate']:.3f}")
        else:
            r["status"] = "estimate ready (run with --apply to correct the ledger)"
        results.append(r)
    s._save_state()
    out["architect_calls"] = results
    return out


def ledger_status(s: Search) -> dict:
    """Read-only: spend so far and any reservation still open (e.g. an interrupted job)."""
    rep = s.ledger.report()
    con = sqlite3.connect(s.ledger.path)
    open_res = [dict(zip(("id", "pot", "job", "max_cost", "created"), r)) for r in
                con.execute("SELECT id, pot, job, max_cost, created FROM reservations WHERE status='reserved'")]
    journal = s.state.get("jobs", {})
    for r in open_res:
        r["in_job_journal"] = any(j.get("reservation") == r["id"] for j in journal.values())
    return {"spent": rep["spent"], "by_category": {k: v for k, v in rep["by_category"].items() if v},
            "pots": {k: {"spent": v["spent"], "reserved": v["reserved"], "available": v["available"]}
                     for k, v in rep["pots"].items()},
            "open_reservations": open_res}


def prepare_architect(cfg: dict, s: Search) -> None:
    """Download the architect model's weights to the volume once, billed to the architect pot."""
    a = cfg["architect"]
    if a.get("kind") != "modal" or s.state.get("architect_weights") == a["model"]:
        return
    out = s.run("architect_api", {"job_id": f"architect/download/{a['model']}", "kind": "download_model",
                                  "repo": a["model"]}, a.get("download_max_cost", 0.25), gpu="cpu")
    s.state["architect_weights"] = a["model"]
    s.state.setdefault("storage", {}).setdefault("files", {})["/vol/hf/hub/" + a["model"]] = out["bytes"]
    s.account_storage()
    s.log(f"architect weights {a['model']} on the volume ({out['bytes'] / 2**30:.1f} GiB, ${out['cost']:.3f})")


def prepare_data(cfg: dict, s: Search) -> dict:
    """Build the fixed training mixture on a Modal CPU container (billed to the storage pot)."""
    d = cfg["data"]
    data_cfg = load_config(d["config"])
    gated = any(src.get("enabled", True) and src.get("gated") for src in data_cfg["sources"].values())
    tag = hashlib.sha256(json.dumps([data_cfg, d.get("scale", 1.0), cfg["runner"]["data_dir"]],
                                    sort_keys=True).encode()).hexdigest()[:8]
    job = {"job_id": f"setup/prepare_data/{tag}", "kind": "prepare_data", "data_config": data_cfg,
           "out_dir": cfg["runner"]["data_dir"], "scale": d.get("scale", 1.0), "needs_hf_secret": gated}
    out = s.run("storage", job, d.get("max_cost", 1.5), gpu="cpu")
    m = out["manifest"]
    tokens = sum(v["train_tokens"] for v in m["mixture"].values())
    s.state.setdefault("storage", {})["data_gb"] = round(tokens * 4 * 1.05 / 1e9, 3)
    s.state["data_manifest"] = {k: m[k] for k in ("mixture", "excluded_sources", "fingerprint", "benchmarks")
                                if k in m}
    s.check_data(out, job)
    s._save_state()
    return s.state["data_manifest"]


def candidate_table(s: Search) -> list[dict]:
    """One row per candidate with everything needed to analyse the search (requirement 7)."""
    rows = []
    for c in s.archive.all():
        if c.status == "control":
            continue
        ev = c.evaluations
        def pt(p, side, attr):
            pp = c.points[p]
            m = getattr(pp, side)
            return getattr(m, attr) if m is not None else None
        cm = ev.get("compute_matched") or {}
        rows.append({
            "id": c.id, "parents": "+".join(c.parent_ids), "branch": c.branch, "status": c.status,
            "changes": "; ".join(m.get("op", "?") for m in c.modifications),
            "migration": c.migration_label, "params": c.params,
            "inference_flops_per_token": c.inference_flops_per_token,
            "train_flops_per_token": ev.get("train_flops_per_token"),
            "train_tokens": c.tokens_trained, "train_flops": c.flops_trained,
            "throughput_tokens_per_s": ev.get("throughput_tokens_per_s"),
            "val_A": pt("A", "candidate", "val_loss"), "val_B": pt("B", "candidate", "val_loss"),
            "val_C": pt("C", "candidate", "val_loss"),
            "retention_B": pt("B", "candidate", "retention"), "retention_C": pt("C", "candidate", "retention"),
            "gap_A": c.points["A"].gap, "gap_B_token_matched": c.points["B"].gap,
            "gap_C_token_matched": c.points["C"].gap,
            "gap_B_compute_matched": (cm.get("B") or {}).get("gap_val_loss"),
            "gap_C_compute_matched": (cm.get("C") or {}).get("gap_val_loss"),
            "vs_original_B": ((ev.get("vs_root") or {}).get("B") or {}).get("val_loss"),
            "vs_original_C": ((ev.get("vs_root") or {}).get("C") or {}).get("val_loss"),
            "seed_gaps_C": ev.get("seed_gaps_C"), "validated": ev.get("validated"),
            "cost": round(c.cost, 4), "reason": c.status_reason,
            "checkpoint": c.checkpoint,
        })
    return rows


def write_candidate_table(s: Search) -> str:
    import csv
    rows = candidate_table(s)
    path = s.dir / "candidates.csv"
    if rows:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return str(path)


def report(search: Search) -> dict:
    wd = search.dir
    rep = search.ledger.report()
    (wd / "budget_report.json").write_text(json.dumps(rep, indent=1))
    with (wd / "intervention_dataset.jsonl").open("w") as f:
        for r in search.archive.intervention_records():
            f.write(json.dumps(r, default=str) + "\n")
    html = render(search.archive, wd / "lineage.html", budget=rep, winner=search.state.get("winner"))
    write_candidate_table(search)
    from visualization.evolution_report import render_report
    rr = render_report(wd, search.archive, search.state, rep)
    return {"budget": str(wd / "budget_report.json"), "lineage": str(html), "candidates": str(wd / "candidates.csv"),
            "evolution_report": rr["html"], "architect_actions": rr["markdown"],
            "dataset": str(wd / "intervention_dataset.jsonl"), "archive_intact": search.archive.verify()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all",
                    choices=["ledger", "transfer", "reconcile", "setup", "data", "calibrate", "diagnose", "explore", "confirm", "freeze", "consolidate",
                             "baseline", "final", "report", "all"])
    ap.add_argument("--apply", action="store_true",
                    help="with --stage reconcile: correct unreconciled charges from Modal's bill")
    ap.add_argument("--winner", help="with --stage freeze: the candidate chosen for final training (or root)")
    ap.add_argument("--from-pot", help="with --stage transfer: pot to take money from")
    ap.add_argument("--to-pot", help="with --stage transfer: pot to give it to")
    ap.add_argument("--amount", type=float, help="with --stage transfer: dollars to move")
    ap.add_argument("--reason", default="", help="with --stage transfer: recorded in the ledger")
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="pause (exit code 3) after this many minutes; remote jobs keep running")
    args = ap.parse_args(argv)
    cfg, s = build(args.config)
    if args.max_minutes:
        s.deadline = time.time() + 60 * args.max_minutes
    try:
        _run_stages(args, cfg, s)
    except StagePaused as e:
        if args.stage == "explore":
            print(json.dumps(report(s), indent=1))   # keep the report current at every pause
        print(f"PAUSED: job {e} is still running on Modal. Run the same command again to resume; "
              "finished jobs are reused and running jobs are reattached (nothing is paid twice).")
        sys.exit(3)
    finally:
        if hasattr(s.ex, "close"):
            s.ex.close()


def _run_stages(args, cfg, s):
    stages = ["setup", "data", "calibrate", "explore", "confirm", "freeze", "consolidate", "baseline", "final",
              "report"]
    todo = stages if args.stage == "all" else [args.stage]
    for st in todo:
        if st == "setup":
            if cfg["runner"]["device"] == "cpu" and cfg["root"]["source"] == "tiny":
                from data_pipeline.token_data import synthetic_corpus
                if not (Path(cfg["runner"]["data_dir"]) / "train.bin").exists():
                    synthetic_corpus(cfg["runner"]["data_dir"], cfg["root"]["vocab_size"])
            if "root" not in s.archive:
                if cfg["compute"]["executor"] == "local":
                    path = make_root(cfg, s.dir)
                    from model.architecture_spec import ArchitectureSpec
                    spec = ArchitectureSpec.load(Path(path) / "spec.yaml")
                else:  # build the root checkpoint inside the remote volume (no local GPU needed)
                    path = str(s.ckpt_dir / "root")
                    out = s.run("storage", {"job_id": "setup/make_root", "kind": "make_root",
                                            "repo": cfg["root"]["repo"], "out_ckpt": path}, 0.3, gpu="cpu")
                    from model.architecture_spec import ArchitectureSpec
                    spec = ArchitectureSpec.from_dict(out["spec"])
                s.register_root(path, spec)
        elif st == "ledger":
            print(json.dumps(ledger_status(s), indent=1))
        elif st == "transfer":
            # an audited move between pots; protected pots refuse until the final phase
            if not (args.from_pot and args.to_pot and args.amount and args.amount > 0):
                raise SystemExit("--stage transfer needs --from-pot, --to-pot and a positive --amount")
            s.ledger.transfer(args.from_pot, args.to_pot, args.amount, args.reason or "transfer")
            s.log(f"budget: moved ${args.amount:.2f} from {args.from_pot} to {args.to_pot} ({args.reason})")
            s._save_state()
            print(json.dumps({k: v for k, v in ledger_status(s).items() if k == "pots"}, indent=1))
        elif st == "reconcile":
            print(json.dumps(reconcile(cfg, s, apply=args.apply), indent=1, default=str))
        elif st == "data":
            if cfg.get("data"):
                print(json.dumps(prepare_data(cfg, s), indent=1))
        elif st == "calibrate":
            print(json.dumps(s.calibrate(), indent=1))
        elif st == "diagnose":
            res = s.diagnose_training()
            print(json.dumps({k: v for k, v in res.items() if k not in ("0",) and not isinstance(v, dict)}
                             | {"noise": s.state["noise"], "threshold": s.state["threshold"]}, indent=1, default=str))
        elif st == "explore":
            prepare_architect(cfg, s)
            s.on_cycle_end = lambda cycle: publish_reports(cfg, s, f"after evolution cycle {cycle}")
            if not s.state.get("initial_published"):
                s.initial_experiments()
                publish_reports(cfg, s, "after the four starting experiments")
                s.state["initial_published"] = True
                s._save_state()
            if cfg["search"].get("adaptive_validation"):
                s.validate_adaptive(cfg["search"]["adaptive_validation"])
                if not s.state.get("adaptive_published"):
                    publish_reports(cfg, s, "after the adaptive-recurrence validation")
                    s.state["adaptive_published"] = True
                    s._save_state()
            s.evolve()
            s.log("exploration stage finished; stopping here as approved (confirmation not started)")
            print(json.dumps(publish_reports(cfg, s, "exploration finished"), indent=1))
        elif st == "confirm":
            s.confirm()
        elif st == "freeze":
            print("winner:", s.freeze(args.winner, args.reason) if args.winner else s.freeze())
        elif st == "consolidate":
            print(json.dumps(s.consolidate(), indent=1, default=str)[:2000])
        elif st == "baseline":
            print(json.dumps(s.baseline(), indent=1, default=str)[:2000])
        elif st == "final":
            print(json.dumps(s.final_evaluation(benchmarks=bool(cfg["runner"].get("bench_dir"))), indent=1, default=str))
        elif st == "report":
            print(json.dumps(report(s), indent=1))


if __name__ == "__main__":
    main()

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
         {"kind": "no_change", "expected_benefit": "nothing to change"}],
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
                                   max_cost_per_call=a.get("max_cost_per_call", 0.30),
                                   temperature=a.get("temperature", 0.7), max_tokens=a.get("max_tokens", 4096))
    else:
        architect = ScriptedArchitect(a.get("script") or default_script())
    scfg = SearchConfig(**{"flops_seq_len": cfg["runner"].get("train", {}).get("seq_len", 1024), **cfg["search"]})
    search = Search(wd, ledger, archive, ex, architect, cost_models, scfg, c.get("initial_tokens_per_s", 10000),
                    gpu=c.get("default_gpu"), cpu_cost_model=cpu_cm,
                    storage_per_gb_month=c.get("storage_per_gb_month"))
    return cfg, search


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


def report(search: Search) -> dict:
    wd = search.dir
    rep = search.ledger.report()
    (wd / "budget_report.json").write_text(json.dumps(rep, indent=1))
    with (wd / "intervention_dataset.jsonl").open("w") as f:
        for r in search.archive.intervention_records():
            f.write(json.dumps(r, default=str) + "\n")
    html = render(search.archive, wd / "lineage.html", budget=rep, winner=search.state.get("winner"))
    return {"budget": str(wd / "budget_report.json"), "lineage": str(html),
            "dataset": str(wd / "intervention_dataset.jsonl"), "archive_intact": search.archive.verify()}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", default="all",
                    choices=["ledger", "setup", "data", "calibrate", "explore", "confirm", "freeze", "consolidate",
                             "baseline", "final", "report", "all"])
    ap.add_argument("--max-minutes", type=float, default=None,
                    help="pause (exit code 3) after this many minutes; remote jobs keep running")
    args = ap.parse_args(argv)
    cfg, s = build(args.config)
    if args.max_minutes:
        s.deadline = time.time() + 60 * args.max_minutes
    try:
        _run_stages(args, cfg, s)
    except StagePaused as e:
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
        elif st == "data":
            if cfg.get("data"):
                print(json.dumps(prepare_data(cfg, s), indent=1))
        elif st == "calibrate":
            print(json.dumps(s.calibrate(), indent=1))
        elif st == "explore":
            s.initial_experiments()
            s.evolve()
        elif st == "confirm":
            s.confirm()
        elif st == "freeze":
            print("winner:", s.freeze())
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

"""Command-line entry point.

    python run_search.py --config configs/smoke.yaml --stage all
    python run_search.py --config configs/qwen3_150usd.yaml --stage setup
    python run_search.py --config configs/qwen3_150usd.yaml --stage calibrate
    ... explore | confirm | freeze | consolidate | baseline | final | report

Stages can be run one at a time; state lives in the workdir (ledger, archive,
search_state.json, checkpoints), so a stage can be resumed after inspection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from architect.external_controller import ModalArchitect, ScriptedArchitect
from evolution.archive import Archive
from experiments.budget import CostModel, Ledger
from experiments.candidate_runner import LocalExecutor, RunnerEnv, save_checkpoint
from experiments.progressive_evaluation import Search, SearchConfig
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
    cm = CostModel(gpu_per_hour=c["gpu_per_hour"], cpu_core_per_hour=c.get("cpu_core_per_hour", 0),
                   mem_gb_per_hour=c.get("mem_gb_per_hour", 0), cpu_cores=c.get("cpu_cores", 4),
                   mem_gb=c.get("mem_gb", 32))
    env = RunnerEnv(**cfg["runner"])
    if c["executor"] == "local":
        ex = LocalExecutor(env)
    else:
        from modal_app import ModalExecutor
        ex = ModalExecutor(env, gpu=c["gpu"])
    a = cfg["architect"]
    if a["kind"] == "modal":
        architect = ModalArchitect(ledger, model=a["model"], gpu=a.get("gpu", "L40S"),
                                   gpu_per_hour=a["gpu_per_hour"], max_cost_per_call=a.get("max_cost_per_call", 0.30),
                                   temperature=a.get("temperature", 0.7), max_tokens=a.get("max_tokens", 4096))
    else:
        architect = ScriptedArchitect(a.get("script") or default_script())
    scfg = SearchConfig(**{"flops_seq_len": cfg["runner"].get("train", {}).get("seq_len", 1024), **cfg["search"]})
    search = Search(wd, ledger, archive, ex, architect, cm, scfg, c.get("initial_tokens_per_s", 10000))
    return cfg, search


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
                    choices=["setup", "calibrate", "explore", "confirm", "freeze", "consolidate", "baseline",
                             "final", "report", "all"])
    args = ap.parse_args(argv)
    cfg, s = build(args.config)
    stages = ["setup", "calibrate", "explore", "confirm", "freeze", "consolidate", "baseline", "final", "report"]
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
                                            "repo": cfg["root"]["repo"], "out_ckpt": path}, 0.5)
                    from model.architecture_spec import ArchitectureSpec
                    spec = ArchitectureSpec.from_dict(out["spec"])
                s.register_root(path, spec)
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

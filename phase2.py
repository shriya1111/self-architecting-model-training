"""Replay two direct-root proposals and evaluate gated alternatives at matched compute."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from model.architecture_spec import ArchitectureSpec, RecurrenceSpec
from model.graph_validator import estimate, validate
from run_search import build, load_config

TAG = "phase2-v1"
CAP = 10.0
CONFIG = "configs/qwen3_150usd.yaml"


MILESTONES = (6_200_000, 15_500_000, 31_000_000)


def horizons(batch, ratio, milestones=MILESTONES):
    # Round to full optimizer steps. Each milestone gets its own measured root point.
    return [round(t / (batch * ratio)) * batch for t in milestones]


def plan(s, batch, milestones=MILESTONES):
    root = s.archive.get("root")
    base = ArchitectureSpec.from_dict(root.spec)
    fpt = estimate(base, s.cfg.flops_seq_len).flops_per_token_train
    if not root.checkpoint or fpt != s.state["root_flops_train"]:
        raise RuntimeError("Root or calibration mismatch")
    yield "root", None, horizons(batch, 1, milestones), 1, base.fingerprint()
    for cid, node in [("cand_071", "block_14"), ("cand_056", "block_12")]:
        c = s.archive.get(cid)
        if not c.proposal or c.proposal.get("parent") != "root":
            raise ValueError(f"Missing or mismatched proposal for {cid}")
        old = ArchitectureSpec.from_dict(c.spec)
        if c.parent_ids != ["root"] or len(old.recurrence) != 1:
            raise ValueError(cid)
        loop = old.recurrence[0]
        if loop.blocks != [node] or loop.iterations != 2 or not loop.adaptive:
            raise ValueError(cid)
        gated = base.copy_spec()
        gated.recurrence.append(RecurrenceSpec(blocks=[node], iterations=2, delta_gate=True))
        prop = dict(kind="modify", parent="root",
                    ops=[dict(op="add_loop", blocks=[node], iterations=2, delta_gate=True)])
        for name, proposal, spec in [(cid, c.proposal, old), ("gate-" + node, prop, gated)]:
            validate(spec)
            ratio = estimate(spec, s.cfg.flops_seq_len).flops_per_token_train / fpt
            yield name, proposal, horizons(batch, ratio, milestones), ratio, spec.fingerprint()


def checked(out, steps, fp, dataset):
    if (out.get("nonfinite") or out.get("stopped_early") or out.get("data_fingerprint") != dataset
            or out["trained_tokens"] != steps[-1]
            or ArchitectureSpec.from_dict(out["spec"]).fingerprint() != fp):
        raise RuntimeError("Incomplete run, wrong graph or data mismatch")
    for n in steps:
        e = out["evals"][str(n)]
        if e["tokens"] != n or not all(math.isfinite(e[k]) for k in ("val_loss", "retention_loss")):
            raise RuntimeError("Invalid milestone")


def compare(out, ref, steps, controls):
    rows = []
    for n, b in zip(steps, controls):
        a, r = out["evals"][str(n)], ref["evals"][str(b)]
        mismatch = n * out["train_flops_per_token"] / (b * ref["train_flops_per_token"]) - 1
        if abs(mismatch) > 0.002:
            raise RuntimeError("Compute mismatch")
        rows.append(dict(tokens=n, root_tokens=b, compute_error=mismatch,
                         loss=a["val_loss"], root_loss=r["val_loss"],
                         gap=a["val_loss"] - r["val_loss"],
                         retention_gap=a["retention_loss"] - r["retention_loss"]))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--arms", default="", help="comma-separated subset, e.g. root,gate-block_14 (root always runs)")
    parser.add_argument("--milestones", default="", help="comma-separated token milestones, e.g. 6200000,15500000")
    args = parser.parse_args()
    cfg = load_config(CONFIG)
    wd = Path(cfg["workdir"])
    for name in ("ledger.sqlite", "archive.jsonl", "search_state.json"):
        path = wd / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    train = cfg["runner"]["train"]
    batch = train["seq_len"] * train["batch_size"]
    _, s = build(CONFIG)
    try:
        dataset = s.state.get("data_fingerprint")
        if (not dataset or not s.archive.verify() or s.gpu != "H100"
                or not s.state.get("threshold") or s.state.get("winner")
                or s.state.get("train_override", {}).get("lr") != 1e-5
                or s.ledger.phase() not in ("exploration", "confirmation")):
            raise RuntimeError("Expected calibrated, unfrozen production state")
        if any(j["status"] == "running" and j.get("tag") != TAG
               for j in s.state.get("jobs", {}).values()):
            raise RuntimeError("Resolve unrelated running jobs before starting")
        ms = tuple(int(x) for x in args.milestones.split(",")) if args.milestones else MILESTONES
        arms = list(plan(s, batch, ms))
        if args.arms:
            keep = {"root", *args.arms.split(",")}
            arms = [a for a in arms if a[0] in keep]
        print("Ledger phase:", s.ledger.phase(), "confirmation available USD:",
              round(s.ledger.available("confirmation"), 4), "experiment reservation limit USD:", CAP)
        print("Already charged to this experiment USD:", round(s.ledger.job_cost(TAG + "/"), 4))
        for name, _, steps, ratio, _ in arms:
            count = 5 if name.startswith("gate-") else 4
            print(name, steps, "reservation USD", round(s.est_cost(steps[-1], count, ratio), 3))
        if not args.execute:
            return
        s.cfg.tag_caps[TAG] = CAP
        s.spend_tag = TAG
        s.ledger.advance_phase("confirmation")
        summary = {}
        for name, proposal, steps, ratio, fp in arms:
            key = [name, proposal, steps, fp, dataset, cfg["runner"], s.cfg.seed, s.state["train_override"]]
            digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:12]
            jid = f"{TAG}/{name}-{digest}"
            dest = str(s.ckpt_dir / jid)
            gated = name.startswith("gate-")
            job = dict(job_id=jid, expected_data=dataset, expected_graph=fp, ablate_gate=gated,
                       kind="heal", parent_ckpt=s.archive.get("root").checkpoint,
                       proposal=proposal, seed=s.cfg.seed, offset=0, tokens=steps[-1],
                       eval_before=True, eval_at=steps, out_ckpt=dest, keep_optimizer=False,
                       bench=True, flops_seq_len=s.cfg.flops_seq_len,
                       telemetry=True)   # mechanism activity: passes per token, gate size, block use
            out = s.run("confirmation", job, s.est_cost(steps[-1], 5 if gated else 4, ratio))
            checked(out, steps, fp, dataset)
            if name == "root":
                ref = out
            rows = compare(out, ref, steps, arms[0][2])
            summary[name] = dict(rows=rows, checkpoint=dest, cost=out["cost"],
                                 gate_rms=out.get("gate_rms"), initial_loss=out["point_A"]["val_loss"],
                                 pretrain_bench=out.get("bench"),
                                 inference_ratio=out["inference_flops_per_token"] /
                                                 ref["inference_flops_per_token"])
            if gated:
                off = out["gate_off"]["val_loss"]
                if not math.isfinite(off):
                    raise RuntimeError("Nonfinite gate ablation loss")
                summary[name]["gate_off_minus_on"] = off - rows[-1]["loss"]
            summary[name]["replication_lead"] = bool(
                name != "root" and rows[-1]["gap"] < -s.state["threshold"]
                and rows[-1]["retention_gap"] <= s.cfg.retention_tolerance)
            print(name, summary[name], flush=True)
            tmp = wd / "phase2.json.tmp"
            tmp.write_text(json.dumps(summary, indent=2))
            tmp.replace(wd / "phase2.json")
    finally:
        if hasattr(s.ex, "close"):
            s.ex.close()


if __name__ == "__main__":
    main()

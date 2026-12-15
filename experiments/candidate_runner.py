"""Self-contained job execution (runs locally on CPU or inside a GPU container).

A job is a JSON-serialisable dict; checkpoints live under a shared storage
root (a local directory, or a Modal Volume mounted at the same path).
"""
from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch

from architect.proposal_validator import Proposal, migrate, needs_importance
from data_pipeline.token_data import TokenStream
from evaluation.losses import evaluate_point, eval_loss
from migration.optimizer_transfer import transfer_optimizer_state
from migration.width_migration import activation_importance
from model.architecture_spec import ArchitectureSpec
from model.graph_model import GraphModel
from model.graph_validator import estimate
from telemetry.collect import collect
from training.trainer import TrainConfig, train_tokens


# ---------------------------------------------------------------------------
# checkpoints
# ---------------------------------------------------------------------------

def save_checkpoint(path: str | Path, spec: ArchitectureSpec, sd: dict, opt_state: Optional[dict] = None,
                    dtype: Optional[torch.dtype] = None) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    spec.save(tmp / "spec.yaml")
    torch.save({k: (v.to(dtype) if dtype is not None and v.is_floating_point() else v).cpu() for k, v in sd.items()},
               tmp / "model.pt")
    if opt_state is not None:
        torch.save(opt_state, tmp / "opt.pt")
    if path.exists():
        shutil.rmtree(path)
    tmp.rename(path)


def load_checkpoint(path: str | Path, with_opt: bool = True):
    path = Path(path)
    spec = ArchitectureSpec.load(path / "spec.yaml")
    sd = torch.load(path / "model.pt", map_location="cpu")
    sd = {k: v.float() if v.is_floating_point() else v for k, v in sd.items()}
    opt = None
    if with_opt and (path / "opt.pt").exists():
        opt = torch.load(path / "opt.pt", map_location="cpu")
    return spec, sd, opt


def drop_optimizer_state(path: str | Path) -> None:
    """FIX 4: archived candidates keep weights only."""
    p = Path(path) / "opt.pt"
    if p.exists():
        p.unlink()


def delete_checkpoint(path: str | Path) -> None:
    if path and Path(path).exists():
        shutil.rmtree(path)


def checkpoint_bytes(path: str | Path) -> int:
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) if Path(path).exists() else 0


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------

@dataclass
class RunnerEnv:
    data_dir: str
    device: str = "cpu"
    amp: Optional[str] = None          # "bf16" on GPU
    storage_dtype: Optional[str] = None  # "bf16" to halve checkpoint size
    train: dict = field(default_factory=dict)
    eval: dict = field(default_factory=lambda: {"select_tokens": 65536, "retention_tokens": 32768,
                                                "eval_batch": 8, "seq_len": 256})
    domains: list = field(default_factory=list)
    bench_dir: Optional[str] = None
    tokenizer: Optional[str] = None
    bench_limits: dict = field(default_factory=dict)

    @property
    def amp_dtype(self):
        return {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.amp or "", None)

    @property
    def store_dtype(self):
        return {"bf16": torch.bfloat16}.get(self.storage_dtype or "", None)

    def streams(self) -> dict[str, TokenStream]:
        d = Path(self.data_dir)
        return {s: TokenStream(d / f"{s}.bin") for s in ("train", "select", "test", "retention")
                if (d / f"{s}.bin").exists()}

    def domain_streams(self) -> dict[str, TokenStream]:
        d = Path(self.data_dir)
        return {n: TokenStream(d / f"domain_{n}.bin") for n in self.domains if (d / f"domain_{n}.bin").exists()}


def data_fingerprint(data_dir: str | Path) -> Optional[str]:
    """Identity of the prepared dataset (written by data_pipeline.prepare)."""
    p = Path(data_dir) / "data_fingerprint.txt"
    return p.read_text().strip() if p.exists() else None


@torch.no_grad()
def benchmark_inference(model, data, env, batch: int = 8, seq: Optional[int] = None, iters: int = 5) -> dict:
    """Measured forward throughput and peak memory on the job's own GPU (not theoretical FLOPs)."""
    seq = seq or env.eval.get("seq_len", 1024)
    model.eval()
    x, _ = data.batch(0, batch, seq, env.device)
    cuda = env.device.startswith("cuda")
    ctx = torch.autocast(device_type="cuda" if cuda else "cpu", dtype=env.amp_dtype or torch.bfloat16,
                         enabled=env.amp_dtype is not None)
    with ctx:
        model(x, return_hidden=True)          # warm-up
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    with ctx:
        for _ in range(iters):
            model(x, return_hidden=True)
    if cuda:
        torch.cuda.synchronize()
    dt = time.time() - t0
    return {"tokens_per_s": batch * seq * iters / dt, "ms_per_batch": 1000 * dt / iters,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if cuda else None,
            "batch": batch, "seq_len": seq, "device": env.device}


def _point(model, env, streams, extra: Optional[dict] = None) -> dict:
    t0 = time.time()
    m = evaluate_point(model, streams, env.eval, env.device, env.amp_dtype, env.domain_streams())
    m["eval_seconds"] = time.time() - t0
    if extra:
        m.update(extra)
    return m


def _build(spec, sd, device):
    m = GraphModel(spec)
    m.load_state_dict(sd)
    return m.to(device)


def _train_cfg(env: RunnerEnv, override: Optional[dict] = None) -> TrainConfig:
    d = dict(env.train)
    d.update(override or {})
    if "betas" in d:
        d["betas"] = tuple(d["betas"])
    return TrainConfig(**d)


# ---------------------------------------------------------------------------
# jobs
# ---------------------------------------------------------------------------

def run_job(job: dict, env: RunnerEnv) -> dict:
    t_start = time.time()
    kind = job["kind"]
    if kind == "download_model":
        # fetch the architect's weights onto the volume once (CPU container, cheap), so GPU
        # time is never spent downloading
        from huggingface_hub import snapshot_download
        path = snapshot_download(job["repo"], cache_dir=job.get("cache_dir", "/vol/hf/hub"),
                                 allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken"])
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
        return {"kind": kind, "job_id": job.get("job_id"), "path": path, "bytes": size,
                "runtime_s": time.time() - t_start}
    if kind == "prepare_data":
        from data_pipeline.prepare import prepare
        manifest = prepare(job["data_config"], job.get("out_dir") or env.data_dir, scale=job.get("scale", 1.0))
        return {"kind": kind, "job_id": job.get("job_id"), "manifest": manifest,
                "data_fingerprint": data_fingerprint(job.get("out_dir") or env.data_dir),
                "runtime_s": time.time() - t_start}
    streams = env.streams()
    out: dict = {"kind": kind, "job_id": job.get("job_id"), "data_fingerprint": data_fingerprint(env.data_dir)}

    if "expected_data" in job and out["data_fingerprint"] != job["expected_data"]:
        raise RuntimeError("Training data does not match the locked fingerprint")

    if kind == "evaluate":
        spec, sd, _ = load_checkpoint(job["ckpt"], with_opt=False)
        model = _build(spec, sd, env.device)
        out["metrics"] = _point(model, env, streams)
        if job.get("test"):
            out["test"] = eval_loss(model, streams["test"], env.eval.get("test_tokens", env.eval["select_tokens"]),
                                    env.eval["eval_batch"], env.eval["seq_len"], env.device, env.amp_dtype)
        if job.get("benchmarks") and env.bench_dir and env.tokenizer:
            from transformers import AutoTokenizer
            from evaluation.benchmarks import run_suite
            tok = AutoTokenizer.from_pretrained(env.tokenizer)
            out["benchmarks"] = run_suite(model, env.bench_dir, tok, env.device,
                                          job.get("bench_limits") or env.bench_limits,
                                          only_limited=bool(job.get("bench_limits")))
        if job.get("telemetry"):
            out["telemetry"] = collect(model, streams["select"], device=env.device,
                                       seq_len=min(256, env.eval["seq_len"]))

    elif kind in ("heal", "extend", "consolidate", "baseline"):
        spec, sd, opt = load_checkpoint(job["parent_ckpt"], with_opt=True)
        # parameters this candidate created train faster (see TrainConfig.new_param_lr_mult);
        # a T2 extension keeps the list of its own T1, a new change starts its own list
        fast_file = Path(job["parent_ckpt"]) / "fast_params.json"
        fast = json.loads(fast_file.read_text()) if kind == "extend" and fast_file.exists() else []
        if job.get("proposal"):
            prop = Proposal.model_validate(job["proposal"])
            other = None
            if prop.kind == "crossover":
                ospec, osd, _ = load_checkpoint(job["other_ckpt"], with_opt=False)
                other = (ospec, osd)
            importance = None
            if needs_importance(prop):
                # data-driven pruning scores from a few TRAINING batches (never selection/test data)
                pm = _build(spec, sd, env.device)
                seq = min(512, env.train.get("seq_len", 512))
                bs = [streams["train"].batch(job["offset"] + i * 2 * seq, 2, seq, env.device)[0] for i in range(8)]
                with torch.no_grad(), torch.autocast(device_type="cuda" if env.device.startswith("cuda") else "cpu",
                                                     dtype=env.amp_dtype or torch.bfloat16,
                                                     enabled=env.amp_dtype is not None):
                    importance = activation_importance(pm, bs)
                del pm
            res = migrate(prop, spec, sd, other, seed=job.get("seed", 0), importance=importance)
            out["migration"] = {"label": res.label, "notes": res.notes}
            if opt is not None:
                opt, rep = transfer_optimizer_state(opt, res.state_dict, res.index_maps, res.renamed)
                out["migration"]["optimizer"] = rep
            parent_keys = set(sd)
            spec, sd = res.spec, res.state_dict
            fast = sorted(k for k in sd if (k not in parent_keys and k not in res.renamed)
                          or k.startswith(("merges.", "halting.")))
            out["fast_params"] = len(fast)
        if "expected_graph" in job and spec.fingerprint() != job["expected_graph"]:
            raise RuntimeError("Migrated graph differs from the experiment plan")
        model = _build(spec, sd, env.device)
        est = estimate(spec, job.get("flops_seq_len") or env.train.get("seq_len", 1024))
        out["params"], out["inference_flops_per_token"] = est.params, est.flops_per_token_fwd
        out["train_flops_per_token"] = est.flops_per_token_train
        out["spec"] = spec.to_dict()
        if job.get("bench"):
            out["bench"] = benchmark_inference(model, streams["select"], env)
        if job.get("eval_before"):
            out["point_A"] = _point(model, env, streams)
        teacher = None
        if job.get("teacher_ckpt"):
            tspec, tsd, _ = load_checkpoint(job["teacher_ckpt"], with_opt=False)
            teacher = _build(tspec, tsd, env.device).eval()
        horizons = job.get("eval_at") or [job["tokens"]]   # cumulative token counts to evaluate at
        done, evals, curve = 0, {}, []
        tr_total = None
        for h in horizons:
            seg = h - done
            if seg <= 0:
                continue
            left = None
            if job.get("max_runtime_s"):
                # leave time for the evaluations and the checkpoint save that follow training
                left = (job["max_runtime_s"] - (time.time() - t_start)
                        - min(120.0, 0.25 * job["max_runtime_s"]))
                if left <= 0:
                    out["stopped_early"] = True
                    break
            tcfg = _train_cfg(env, job.get("train"))
            tcfg.fast_params = tuple(fast)
            tr, opt = train_tokens(model, streams["train"], seg, job["offset"] + done,
                                   tcfg, env.device, env.amp_dtype, opt, teacher, left)
            done += tr.tokens
            curve += [(done - tr.tokens + t, l) for t, l in tr.loss_curve]
            tr_total = tr
            if tr.nonfinite:
                out["nonfinite"] = True
                break
            evals[str(h)] = _point(model, env, streams, {"tokens": done})
            if tr.stopped_early:
                out["stopped_early"] = True
                break
        out["trained_tokens"] = done
        out["train_flops"] = done * est.flops_per_token_train
        out["loss_curve"] = curve
        out["evals"] = evals
        if tr_total is not None:
            out["tokens_per_s"] = tr_total.tokens_per_s
            out["peak_mem_gb"] = tr_total.peak_mem_gb
        if job.get("telemetry"):
            out["telemetry"] = collect(model, streams["select"], device=env.device,
                                       seq_len=min(256, env.eval["seq_len"]))
            from telemetry.collect import mechanism_activity
            out["activity"] = mechanism_activity(model, out["telemetry"])
        if job.get("benchmarks") and env.bench_dir and env.tokenizer and Path(env.bench_dir).exists():
            from transformers import AutoTokenizer
            from evaluation.benchmarks import run_suite
            tok = AutoTokenizer.from_pretrained(env.tokenizer)
            out["capabilities"] = run_suite(model, env.bench_dir, tok, env.device,
                                            job.get("bench_limits") or env.bench_limits,
                                            only_limited=bool(job.get("bench_limits")))
        if job.get("ablate_gate") and not out.get("nonfinite") and not out.get("stopped_early"):
            # Measure the trained checkpoint with just the second update silenced.
            # Restore before saving so the actual trained function survives the diagnostic.
            if len(model.delta_gates) != 1:
                raise ValueError("Expected exactly one delta gate for ablation")
            gate = next(iter(model.delta_gates.values()))
            with torch.no_grad():
                saved_gate = gate.clone()
                try:
                    gate.zero_()
                    out["gate_off"] = _point(model, env, streams)
                finally:
                    gate.copy_(saved_gate)
        if model.delta_gates:
            out["gate_rms"] = {k: float(v.detach().float().square().mean().sqrt())
                               for k, v in model.delta_gates.items()}
        if job.get("out_ckpt") and not out.get("nonfinite"):
            save_checkpoint(job["out_ckpt"], spec, model.state_dict(),
                            opt if job.get("keep_optimizer", True) else None, env.store_dtype)
            if fast:
                (Path(job["out_ckpt"]) / "fast_params.json").write_text(json.dumps(fast))
            out["ckpt_bytes"] = checkpoint_bytes(job["out_ckpt"])

    elif kind == "make_root":
        out_path = Path(job["out_ckpt"])
        if not (out_path / "model.pt").exists():
            from model.qwen_import import load_qwen
            spec, sd, _ = load_qwen(job["repo"])
            save_checkpoint(out_path, spec, sd, None, env.store_dtype)
        out["spec"] = ArchitectureSpec.load(out_path / "spec.yaml").to_dict()

    elif kind == "bench":
        spec, sd, _ = load_checkpoint(job["ckpt"], with_opt=False)
        out["bench"] = benchmark_inference(_build(spec, sd, env.device), streams["select"], env)

    elif kind == "telemetry":
        spec, sd, _ = load_checkpoint(job["ckpt"], with_opt=False)
        out["telemetry"] = collect(_build(spec, sd, env.device), streams["select"], device=env.device,
                                   seq_len=min(256, env.eval["seq_len"]))

    elif kind == "calibrate":
        spec, sd, opt = load_checkpoint(job["ckpt"], with_opt=True)
        t0 = time.time()
        model = _build(spec, sd, env.device)
        out["load_seconds"] = time.time() - t0
        tr, opt = train_tokens(model, streams["train"], job["tokens"], job.get("offset", 0),
                               _train_cfg(env, job.get("train")), env.device, env.amp_dtype, opt)
        out["tokens_per_s"], out["peak_mem_gb"] = tr.tokens_per_s, tr.peak_mem_gb
        t0 = time.time()
        out["metrics"] = _point(model, env, streams)
        out["eval_seconds"] = time.time() - t0
        t0 = time.time()
        tmp = Path(job["scratch_ckpt"])
        save_checkpoint(tmp, spec, model.state_dict(), opt, env.store_dtype)
        out["save_seconds"] = time.time() - t0
        out["ckpt_bytes"] = checkpoint_bytes(tmp)
        delete_checkpoint(tmp)

    else:
        raise ValueError(f"unknown job kind {kind}")

    out["runtime_s"] = time.time() - t_start
    return out


class LocalExecutor:
    """Runs jobs in this process. Billing uses wall-clock time x the configured rate."""

    def __init__(self, env: RunnerEnv):
        self.env = env
        self._results: dict = {}

    def run(self, job: dict) -> dict:
        return run_job(job, self.env)

    # same submit/poll interface as ModalExecutor (runs synchronously here)
    def submit(self, job: dict) -> str:
        import uuid
        cid = uuid.uuid4().hex
        try:
            self._results[cid] = ("ok", run_job(job, self.env))
        except Exception as e:  # noqa: BLE001
            self._results[cid] = ("err", e)
        return cid

    def poll(self, call_id: str, timeout: float = 30.0):
        kind, val = self._results.pop(call_id)
        if kind == "err":
            raise val
        return val

    def delete_checkpoint(self, path):
        delete_checkpoint(path)

    def drop_optimizer_state(self, path):
        drop_optimizer_state(path)


def env_from_dict(d: dict) -> RunnerEnv:
    return RunnerEnv(**d)


def env_to_dict(env: RunnerEnv) -> dict:
    return asdict(env)


if __name__ == "__main__":  # pragma: no cover
    import json
    import sys
    job = json.loads(Path(sys.argv[1]).read_text())
    env = RunnerEnv(**json.loads(Path(sys.argv[2]).read_text()))
    print(json.dumps(run_job(job, env), default=str))
    os._exit(0)

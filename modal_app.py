"""Run jobs on Modal GPUs, with checkpoints and data on a Modal Volume at /vol.

Setup (once, on your machine):
    pip install modal && modal token new
    modal volume create ena-vol
    modal volume put ena-vol datasets/qwen3 /data          # pre-tokenised data from data_pipeline.prepare

Every job is still reserved and settled through the local budget ledger by
the orchestrator; billing uses wall-clock time (including container start-up)
x the configured hourly rate. Set a spending limit in your Modal account too.
"""
from __future__ import annotations

from dataclasses import asdict

import modal

APP_NAME = "evolving-neural-architecture"
VOLUME = "ena-vol"
PACKAGES = ["model", "migration", "telemetry", "architect", "evolution", "experiments", "training",
            "evaluation", "data_pipeline"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "safetensors", "huggingface_hub", "pydantic", "pyyaml", "numpy",
                 "requests", "datasets")
    .add_local_python_source(*PACKAGES)
)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


@app.function(gpu="L40S", volumes={"/vol": vol}, timeout=6 * 3600)
def run_job_remote(job: dict, env: dict) -> dict:
    from experiments.candidate_runner import RunnerEnv, run_job
    vol.reload()
    out = run_job(job, RunnerEnv(**env))
    vol.commit()
    return out


@app.function(volumes={"/vol": vol}, timeout=600)
def storage_op(op: str, path: str) -> None:
    from experiments.candidate_runner import delete_checkpoint, drop_optimizer_state
    vol.reload()
    (delete_checkpoint if op == "delete" else drop_optimizer_state)(path)
    vol.commit()


class ModalExecutor:
    """Same interface as LocalExecutor; the GPU type is chosen per project config (FIX 5)."""

    def __init__(self, env, gpu: str = "L40S"):
        self.env = asdict(env)
        self.gpu = gpu
        self._ctx = None

    def _ensure(self):
        if self._ctx is None:
            self._ctx = app.run()
            self._ctx.__enter__()

    def run(self, job: dict) -> dict:
        self._ensure()
        timeout = int(min(max(job.get("max_runtime_s") or 3600, 300) + 300, 24 * 3600))
        fn = run_job_remote.with_options(gpu=self.gpu, timeout=timeout)
        return fn.remote(job, self.env)

    def delete_checkpoint(self, path):
        if path:
            self._ensure()
            storage_op.remote("delete", path)

    def drop_optimizer_state(self, path):
        if path:
            self._ensure()
            storage_op.remote("drop_opt", path)

    def close(self):
        if self._ctx is not None:
            self._ctx.__exit__(None, None, None)
            self._ctx = None

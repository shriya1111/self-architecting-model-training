"""Run jobs on Modal GPUs, with checkpoints and data on a Modal Volume at /vol.

Setup (once, on your machine):
    pip install modal && modal token new
    modal volume create ena-vol
    modal volume put ena-vol datasets/qwen3 /data          # pre-tokenised data from data_pipeline.prepare

Every job is still reserved and settled through the local budget ledger by
the orchestrator; billing uses wall-clock time (including container start-up)
x the configured hourly rate. Set a spending limit in your Modal account too.

The architect LLM also runs here (ArchitectLLM, an open-weight model served
with vLLM); no third-party LLM API is used. Its weights are cached on the
volume under /vol/hf so only the first call downloads them.
"""

from dataclasses import asdict

import time

import modal

APP_NAME = "evolving-neural-architecture"
VOLUME = "ena-vol"
PACKAGES = ["model", "migration", "telemetry", "architect", "evolution", "experiments", "training",
            "evaluation", "data_pipeline"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "transformers", "safetensors", "huggingface_hub", "pydantic", "pyyaml", "numpy",
                 "datasets")
    .add_local_python_source(*PACKAGES)
)
architect_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.35.0")
    .env({"HF_HOME": "/vol/hf"})
)
vol = modal.Volume.from_name(VOLUME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)

_ctx = None


def ensure_running():
    """One `app.run()` session shared by training jobs and architect calls."""
    global _ctx
    if _ctx is None:
        _ctx = app.run()
        _ctx.__enter__()


def stop():
    global _ctx
    if _ctx is not None:
        _ctx.__exit__(None, None, None)
        _ctx = None


# Container sizes are explicit so the ledger can bill them exactly (GPU + CPU + RAM).
# Keep these in sync with `compute.cpu_cores` / `compute.mem_gb` in the project config.
GPU_CPU_CORES, GPU_MEM_MB = 4.0, 32768
CPU_JOB_CORES, CPU_JOB_MEM_MB = 4.0, 32768
HF_SECRET = "huggingface-secret"   # holds HF_TOKEN; only attached when gated data is enabled


IDLE_S = 2  # containers shut down 2 s after a job; the ledger bills this idle time too


@app.function(gpu="L40S", cpu=GPU_CPU_CORES, memory=GPU_MEM_MB, volumes={"/vol": vol}, timeout=6 * 3600,
              scaledown_window=IDLE_S)
def run_job_remote(job: dict, env: dict) -> dict:
    from experiments.candidate_runner import RunnerEnv, run_job
    vol.reload()
    out = run_job(job, RunnerEnv(**env))
    vol.commit()
    return out


@app.function(cpu=CPU_JOB_CORES, memory=CPU_JOB_MEM_MB, volumes={"/vol": vol}, timeout=6 * 3600,
              scaledown_window=IDLE_S)
def run_job_cpu(job: dict, env: dict) -> dict:
    """CPU-only jobs: building the root checkpoint, preparing data."""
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


ARCHITECT_CPU_CORES, ARCHITECT_MEM_MB = 4.0, 49152


@app.cls(image=architect_image, gpu="L40S", cpu=ARCHITECT_CPU_CORES, memory=ARCHITECT_MEM_MB,
         volumes={"/vol": vol}, timeout=1800, scaledown_window=120)  # stays warm 2 min so the proposals of one cycle share a cold start
class ArchitectLLM:
    model: str = modal.parameter(default="Qwen/Qwen3-14B")

    @modal.enter()
    def load(self):
        from vllm import LLM
        self.llm = LLM(model=self.model, max_model_len=16384, gpu_memory_utilization=0.90)
        vol.commit()  # keep downloaded weights for the next cold start

    @modal.method()
    def generate(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 4096) -> dict:
        from vllm import SamplingParams
        t0 = time.time()
        out = self.llm.chat(messages, SamplingParams(temperature=temperature, max_tokens=max_tokens),
                            chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        o = out[0]
        return {"text": o.outputs[0].text, "seconds": time.time() - t0,
                "prompt_tokens": len(o.prompt_token_ids), "completion_tokens": len(o.outputs[0].token_ids)}


def architect_generate(messages: list[dict], model: str, gpu: str = "L40S", temperature: float = 0.7,
                       max_tokens: int = 4096, timeout: int = 900) -> str:
    ensure_running()
    cls = ArchitectLLM.with_options(gpu=gpu, timeout=max(300, timeout))
    return cls(model=model).generate.remote(messages, temperature, max_tokens)["text"]


class ModalExecutor:
    """Same interface as LocalExecutor; the GPU type is chosen per job (calibration picks it)."""

    idle_billing_s = IDLE_S

    def __init__(self, env, gpu: str = "L40S"):
        self.env = asdict(env)
        self.gpu = gpu

    def _ensure(self):
        ensure_running()

    def run(self, job: dict) -> dict:
        self._ensure()
        # Modal stops the container at the job's allowance (runtime cap from the ledger reservation)
        timeout = int(min(max(job.get("max_runtime_s") or 3600, 120), 24 * 3600))
        gpu = job.get("gpu") or self.gpu
        secrets = [modal.Secret.from_name(HF_SECRET)] if job.get("needs_hf_secret") else []
        if gpu == "cpu":
            fn = run_job_cpu.with_options(timeout=timeout, secrets=secrets)
        else:
            fn = run_job_remote.with_options(gpu=gpu, timeout=timeout, secrets=secrets)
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
        stop()

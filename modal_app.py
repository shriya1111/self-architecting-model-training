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
CPU_JOB_CORES, CPU_JOB_MEM_MB = 8.0, 49152   # batched tokenisation uses every core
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


@app.function(volumes={"/vol": vol}, timeout=120)
def read_architect_response(job_id: str):
    """Fallback when a call's result has expired: the copy the architect saved on the volume."""
    import json
    import os
    vol.reload()
    p = architect_response_path(job_id)
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f)


@app.function(volumes={"/vol": vol}, timeout=600)
def storage_op(op: str, path: str) -> None:
    from experiments.candidate_runner import delete_checkpoint, drop_optimizer_state
    vol.reload()
    (delete_checkpoint if op == "delete" else drop_optimizer_state)(path)
    vol.commit()


ARCHITECT_CPU_CORES, ARCHITECT_MEM_MB = 4.0, 49152


ARCHITECT_DIR = "/vol/architect_responses"


def architect_response_path(job_id: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in job_id)
    return f"{ARCHITECT_DIR}/{safe}.json"


ARCHITECT_IDLE_S = 10  # the architect GPU shuts down 10 s after a call (billed by the ledger)


ARCHITECT_CONTEXT = 32768   # Qwen3-14B's native context window


@app.cls(image=architect_image, gpu="L40S", cpu=ARCHITECT_CPU_CORES, memory=ARCHITECT_MEM_MB,
         volumes={"/vol": vol}, timeout=1800, scaledown_window=ARCHITECT_IDLE_S)
class ArchitectLLM:
    model: str = modal.parameter(default="Qwen/Qwen3-14B")

    @modal.enter()
    def load(self):
        from vllm import LLM
        # weights come from the volume (pre-downloaded by a CPU job); eager mode skips CUDA-graph
        # capture, which shortens every cold start since the GPU is shut down between calls
        self.llm = LLM(model=self.model, max_model_len=ARCHITECT_CONTEXT, gpu_memory_utilization=0.90,
                       enforce_eager=True, download_dir="/vol/hf/hub")

    @modal.method()
    def generate(self, messages: list[dict], temperature: float = 0.7, max_tokens: int = 4096,
                 job_id: str = "", json_schema: dict | None = None) -> dict:
        import json
        import os
        from vllm import SamplingParams
        t0 = time.time()
        constrained = False
        # the reply must fit beside the prompt: cap it to the room left in the context window
        tok = self.llm.get_tokenizer()
        n_prompt = len(tok.encode(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
                                  add_special_tokens=False))
        room = ARCHITECT_CONTEXT - n_prompt - 32
        if room < 2048:
            raise ValueError(f"prompt of {n_prompt} tokens leaves only {room} for the reply")
        max_tokens = min(max_tokens, room)
        params = SamplingParams(temperature=temperature, max_tokens=max_tokens)
        if json_schema:
            try:  # schema-constrained decoding: the output must match the proposal schema
                from vllm.sampling_params import StructuredOutputsParams
                params = SamplingParams(temperature=temperature, max_tokens=max_tokens,
                                        structured_outputs=StructuredOutputsParams(json=json_schema))
                constrained = True
            except Exception as e:  # noqa: BLE001
                print(f"structured outputs unavailable, generating unconstrained: {e}")
        try:
            out = self.llm.chat(messages, params, chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        except Exception as e:  # noqa: BLE001 - e.g. a schema feature the grammar backend rejects
            if not constrained:
                raise
            print(f"constrained generation failed ({e}); retrying unconstrained")
            constrained = False
            out = self.llm.chat(messages, SamplingParams(temperature=temperature, max_tokens=max_tokens),
                                chat_template_kwargs={"enable_thinking": False}, use_tqdm=False)
        o = out[0]
        result = {"job_id": job_id, "model": self.model, "text": o.outputs[0].text, "constrained": constrained,
                  "seconds": time.time() - t0, "finished": time.time(),
                  "prompt_tokens": len(o.prompt_token_ids), "completion_tokens": len(o.outputs[0].token_ids),
                  "max_tokens": max_tokens, "finish_reason": o.outputs[0].finish_reason}
        if job_id:
            # persist the proposals and reasoning on the volume before the container can shut down
            os.makedirs(ARCHITECT_DIR, exist_ok=True)
            with open(architect_response_path(job_id), "w") as f:
                json.dump(result, f)
            vol.commit()
        return result


def architect_spawn(messages: list[dict], model: str, gpu: str = "L40S", temperature: float = 0.7,
                    max_tokens: int = 4096, timeout: int = 450, job_id: str = "",
                    json_schema: dict | None = None) -> str:
    """Launch one architect call detached on the deployed app; returns its call id.

    The container stops at `timeout` (the call's budget cap) and 10 s after the call."""
    deploy()
    cls = modal.Cls.from_name(APP_NAME, "ArchitectLLM").with_options(gpu=gpu, timeout=max(120, timeout))
    return cls(model=model).generate.spawn(messages, temperature, max_tokens, job_id, json_schema).object_id


def architect_poll(call_id: str, timeout: float = 30.0, job_id: str = ""):
    """The architect's text if finished, None while running; raises if the call failed."""
    fc = modal.FunctionCall.from_id(call_id)
    try:
        return fc.get(timeout=timeout)["text"]
    except modal.exception.OutputExpiredError as e:
        saved = modal.Function.from_name(APP_NAME, "read_architect_response").remote(job_id) if job_id else None
        if saved:
            return saved["text"]
        raise JobFailed(f"architect result {call_id} expired and no saved copy was found: {e}") from e
    except modal.exception.FunctionTimeoutError as e:
        raise JobFailed(f"architect call exceeded its runtime allowance: {e}") from e
    except (modal.exception.TimeoutError, TimeoutError):
        return None
    except Exception as e:  # noqa: BLE001
        raise JobFailed(f"{type(e).__name__}: {e}") from e


_deployed = False


def deploy() -> None:
    """Deploy (or update) the app so jobs run detached from this machine."""
    global _deployed
    if not _deployed:
        with modal.enable_output():
            app.deploy(name=APP_NAME)
        _deployed = True


class JobFailed(RuntimeError):
    pass


class ModalExecutor:
    """Launches jobs on the deployed app and reattaches to them by call id.

    Jobs keep running if this machine sleeps, loses its network or the CLI is
    stopped; re-running the stage reattaches instead of paying twice.
    """

    idle_billing_s = IDLE_S

    def __init__(self, env, gpu: str = "L40S"):
        self.env = asdict(env)
        self.gpu = gpu

    def submit(self, job: dict) -> str:
        deploy()
        # Modal stops the container at the job's allowance (runtime cap from the ledger reservation)
        timeout = int(min(max(job.get("max_runtime_s") or 3600, 120), 24 * 3600))
        gpu = job.get("gpu") or self.gpu
        secrets = [modal.Secret.from_name(HF_SECRET)] if job.get("needs_hf_secret") else []
        if gpu == "cpu":
            fn = modal.Function.from_name(APP_NAME, "run_job_cpu").with_options(timeout=timeout, secrets=secrets)
        else:
            fn = modal.Function.from_name(APP_NAME, "run_job_remote").with_options(gpu=gpu, timeout=timeout,
                                                                                    secrets=secrets)
        return fn.spawn(job, self.env).object_id

    def poll(self, call_id: str, timeout: float = 30.0):
        """Result if finished, None if still running; raises JobFailed if the call failed."""
        fc = modal.FunctionCall.from_id(call_id)
        try:
            return fc.get(timeout=timeout)
        except modal.exception.OutputExpiredError as e:      # subclass of modal TimeoutError: check first
            raise JobFailed(f"result of {call_id} expired: {e}") from e
        except modal.exception.FunctionTimeoutError as e:    # the job hit its runtime cap
            raise JobFailed(f"job exceeded its runtime allowance: {e}") from e
        except (modal.exception.TimeoutError, TimeoutError):  # not finished yet
            return None
        except Exception as e:  # noqa: BLE001 - remote exception or container crash
            raise JobFailed(f"{type(e).__name__}: {e}") from e

    def cancel(self, call_id: str) -> None:
        modal.FunctionCall.from_id(call_id).cancel()

    def run(self, job: dict) -> dict:
        call_id = self.submit(job)
        while True:
            out = self.poll(call_id, 60)
            if out is not None:
                return out

    def delete_checkpoint(self, path):
        if path:
            deploy()
            modal.Function.from_name(APP_NAME, "storage_op").remote("delete", path)

    def drop_optimizer_state(self, path):
        if path:
            deploy()
            modal.Function.from_name(APP_NAME, "storage_op").remote("drop_opt", path)

    def close(self):
        stop()

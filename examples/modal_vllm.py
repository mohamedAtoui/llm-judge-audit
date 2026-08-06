"""Serve open weight judges on Modal, behind OpenAI compatible endpoints.

Six judges across four model families, so the jury and self preference
experiments have something to compare.

    modal deploy examples/modal_vllm.py

Each function gets its own URL, printed on deploy. Point judge-audit at one:

    export OPENAI_API_KEY=judge-audit
    export OPENAI_API_BASE=https://YOUR-WORKSPACE--judge-audit-vllm-phi4.modal.run/v1
    judge-audit run --dataset data/judgebench.jsonl --judge-model openai/microsoft/phi-4

Or audit all six in turn with examples/run_all_judges.sh.

Containers idle down after five minutes. Stop everything with:

    modal app stop judge-audit-vllm
"""

import subprocess

import modal

VLLM_PORT = 8000
API_KEY = "judge-audit"
MINUTES = 60

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "huggingface_hub[hf_transfer]==0.35.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_USE_V1": "1"})
)

# One shared volume, so a model is downloaded once and reused by every run.
hf_cache = modal.Volume.from_name("judge-audit-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("judge-audit-vllm-cache", create_if_missing=True)
volumes = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache}

app = modal.App("judge-audit-vllm")


def serve(model: str, gpu_count: int = 1) -> None:
    """Launch vLLM and return. Modal polls the port until it answers.

    Web server functions take no arguments, so each endpoint below is a plain
    function that calls this with its own model.
    """
    subprocess.Popen(
        [
            "vllm", "serve", model,
            "--host", "0.0.0.0",
            "--port", str(VLLM_PORT),
            "--api-key", API_KEY,
            "--tensor-parallel-size", str(gpu_count),
            "--max-model-len", "8192",
        ]
    )


@app.function(
    image=image, gpu="L40S", volumes=volumes, timeout=60 * MINUTES,
    scaledown_window=5 * MINUTES, max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=20 * MINUTES)
def qwen4b():
    """Qwen3 4B. The weak judge: heavy position bias, loses track of the task."""
    serve("Qwen/Qwen3-4B-Instruct-2507")


@app.function(
    image=image, gpu="H100", volumes=volumes, timeout=60 * MINUTES,
    scaledown_window=5 * MINUTES, max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=20 * MINUTES)
def qwen14b():
    """Qwen3 14B. Middle of the Qwen scaling axis."""
    serve("Qwen/Qwen3-14B")


@app.function(
    image=image, gpu="H100:2", volumes=volumes, timeout=60 * MINUTES,
    scaledown_window=5 * MINUTES, max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=30 * MINUTES)
def qwen32b():
    """Qwen3 32B. The strong judge in the same family."""
    serve("Qwen/Qwen3-32B", gpu_count=2)


@app.function(
    image=image, gpu="H100", volumes=volumes, timeout=60 * MINUTES,
    scaledown_window=5 * MINUTES, max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=20 * MINUTES)
def phi4():
    """Phi-4, 14B. Different family, same size as Qwen3-14B."""
    serve("microsoft/phi-4")


@app.function(
    image=image, gpu="L40S", volumes=volumes, timeout=60 * MINUTES,
    scaledown_window=5 * MINUTES, max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=20 * MINUTES)
def ministral8b():
    """Ministral 8B. Third family."""
    serve("mistralai/Ministral-8B-Instruct-2410")


@app.function(
    image=image, gpu="H100", volumes=volumes, timeout=60 * MINUTES,
    scaledown_window=5 * MINUTES, max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=20 * MINUTES)
def gptoss20b():
    """gpt-oss 20B. Fourth family, mixture of experts."""
    serve("openai/gpt-oss-20b")

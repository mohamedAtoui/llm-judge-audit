"""Serve an open weight judge on Modal, behind an OpenAI compatible endpoint.

Two judges of different sizes, so you can audit both and compare scorecards.
The published papers find that the small one flips far more verdicts under
answer order reversal than the large one, which is the demo.

    modal deploy examples/modal_vllm.py

The deploy prints a URL. Point judge-audit at it:

    export OPENAI_API_KEY=judge-audit
    export OPENAI_API_BASE=https://YOUR-URL.modal.run/v1
    judge-audit run --dataset data/example.jsonl \\
        --judge-model openai/Qwen/Qwen3-4B-Instruct-2507 \\
        --experiments baseline,position

Stop paying for idle GPUs when you are done:

    modal app stop judge-audit-vllm
"""

import modal

SMALL_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
LARGE_MODEL = "Qwen/Qwen3-32B"
VLLM_PORT = 8000
API_KEY = "judge-audit"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("vllm==0.11.0", "huggingface_hub[hf_transfer]==0.35.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "VLLM_USE_V1": "1"})
)

hf_cache = modal.Volume.from_name("judge-audit-hf-cache", create_if_missing=True)
app = modal.App("judge-audit-vllm")


def _serve(model: str, gpu_count: int):
    import subprocess

    subprocess.Popen(
        [
            "vllm",
            "serve",
            model,
            "--host",
            "0.0.0.0",
            "--port",
            str(VLLM_PORT),
            "--api-key",
            API_KEY,
            "--tensor-parallel-size",
            str(gpu_count),
            "--max-model-len",
            "8192",
        ]
    )


@app.function(
    image=image,
    gpu="L40S",
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=30 * 60,
    scaledown_window=5 * 60,
    max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=15 * 60)
def small():
    """Qwen3 4B. The judge the literature says is heavily position biased."""
    _serve(SMALL_MODEL, gpu_count=1)


@app.function(
    image=image,
    gpu="H100:2",
    volumes={"/root/.cache/huggingface": hf_cache},
    timeout=60 * 60,
    scaledown_window=5 * 60,
    max_containers=1,
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=VLLM_PORT, startup_timeout=30 * 60)
def large():
    """Qwen3 32B. The comparison point: better, but still not unbiased."""
    _serve(LARGE_MODEL, gpu_count=2)

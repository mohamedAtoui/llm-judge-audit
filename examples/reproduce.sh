#!/usr/bin/env bash
# Reproduce the example scorecard in the README.
#
# Audits Qwen3-4B-Instruct, served on your own GPU through Modal, against 150
# hard pairs from JudgeBench, running the full experiment set.
#
# For every judge at once, see run_all_judges.sh. Nothing here calls a paid
# API: the only cost is Modal GPU time, and the run stops the GPU at the end.
#
# Usage: examples/reproduce.sh

set -euo pipefail

MODEL="openai/Qwen/Qwen3-4B-Instruct-2507"
OUT="out/qwen4b-full"

echo "1. deploying the judge to Modal"
modal deploy examples/modal_vllm.py

WORKSPACE="$(modal profile current)"
export OPENAI_API_KEY=judge-audit
export OPENAI_API_BASE="https://${WORKSPACE}--judge-audit-vllm-qwen4b.modal.run/v1"

echo "2. waiting for the model to load, this takes a few minutes on a cold start"
curl -sL -m 900 -o /dev/null -H "Authorization: Bearer judge-audit" "${OPENAI_API_BASE}/models"

echo "3. building the dataset"
uv run python examples/judgebench_convert.py --split gpt --limit 350 --out data/judgebench.jsonl

echo "4. estimating the run"
uv run judge-audit run \
  --dataset data/judgebench.jsonl \
  --judge-model "${MODEL}" \
  --limit 150 \
  --experiments baseline,position,length,consistency \
  --dry-run

echo "5. running the audit"
uv run judge-audit run \
  --dataset data/judgebench.jsonl \
  --judge-model "${MODEL}" \
  --limit 150 \
  --experiments baseline,position,length,consistency \
  --temperature 0.7 \
  --consistency-runs 5 \
  --concurrency 16 \
  --output-dir "${OUT}"

echo "6. stopping the GPU"
modal app stop judge-audit-vllm

echo "done. see ${OUT}/scorecard.md and ${OUT}/chart.png"

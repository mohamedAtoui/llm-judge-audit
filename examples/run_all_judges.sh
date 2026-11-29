#!/usr/bin/env bash
# Audit every judge in examples/modal_vllm.py on the same dataset.
#
# Runs baseline and position for each, one at a time so only one GPU is warm.
# Results land in out/<endpoint>/. Stop the app afterwards to end billing.

set -uo pipefail

WORKSPACE="$(modal profile current)"
DATASET="${DATASET:-evidence/six-judges/selected.jsonl}"
LIMIT="${LIMIT:-150}"
EXPERIMENTS="${EXPERIMENTS:-baseline,position}"

export OPENAI_API_KEY=judge-audit

# endpoint name -> litellm model id
JUDGES="
qwen4b|openai/Qwen/Qwen3-4B-Instruct-2507
qwen14b|openai/Qwen/Qwen3-14B
qwen32b|openai/Qwen/Qwen3-32B
phi4|openai/microsoft/phi-4
ministral8b|openai/mistralai/Ministral-8B-Instruct-2410
gptoss20b|openai/openai/gpt-oss-20b
"

for entry in $JUDGES; do
  endpoint="${entry%%|*}"
  model="${entry##*|}"
  export OPENAI_API_BASE="https://${WORKSPACE}--judge-audit-vllm-${endpoint}.modal.run/v1"

  # Skip before warming the endpoint. Cached responses would make the run free,
  # but waking the GPU to serve nothing is not free.
  if [ -f "out/${endpoint}/results.json" ]; then
    echo "=== ${endpoint}: already audited, skipping"
    continue
  fi

  echo "=== ${endpoint}: waiting for the model to load"
  if ! curl -sL -m 2400 -o /dev/null -H "Authorization: Bearer judge-audit" \
      "${OPENAI_API_BASE}/models"; then
    echo "=== ${endpoint}: endpoint never came up, skipping"
    continue
  fi

  echo "=== ${endpoint}: auditing"
  uv run judge-audit run \
    --dataset "${DATASET}" \
    --judge-model "${model}" \
    --limit "${LIMIT}" \
    --experiments "${EXPERIMENTS}" \
    --concurrency 16 \
    --output-dir "out/${endpoint}" || echo "=== ${endpoint}: run failed, continuing"
done

echo "done. stop the GPUs with: modal app stop judge-audit-vllm"

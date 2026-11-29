# JudgeAudit

Measure a pairwise LLM judge's accuracy, answer-order sensitivity, length bias,
self-preference and repeatability on your own labelled comparisons.

## Start

Python 3.11+ is required. A dry run makes no model calls.

```bash
uv sync
uv run judge-audit run --dataset data/example.jsonl \
  --judge-model gpt-4o-mini --experiments baseline,position --dry-run
```

Configure your provider credentials, then remove `--dry-run` to evaluate. Use
`--max-cost` and a small dataset first. Unpriced/self-hosted models have no cost
estimate; hosting charges are separate. Cached responses avoid repeated requests,
but cache misses, retries and changed prompts can incur charges.

## Results you can inspect

[Six saved JudgeBench runs](evidence/six-judges/comparison.md) include raw responses,
full prompts/configurations, checksums and the exact 150 selected comparisons.
Historical model commits and the upstream dataset revision were not recorded;
the manifest states those gaps explicitly.

```bash
python examples/historical_report.py --check  # offline integrity + report check
```

Read **all-case accuracy** alongside **valid-verdict accuracy**. Invalid verdicts
count as failures in the first and are excluded from the second. The saved report
shows counts and denominators for both, including answer-order comparisons.
These runs do not establish why a model produced an invalid verdict.

## Your data

JSONL, one labelled comparison per line:

```json
{"id":"001","prompt":"Question","answer_a":"First answer","answer_b":"Second answer","better":"a","category":"factual"}
```

A custom prompt needs `{prompt}`, `{answer_a}` and `{answer_b}` placeholders.
`--model-revision` and `--dataset-revision` record known provenance; pin your
serving configuration separately. Results also preserve selected IDs, content
hashes and the prompt hash.

```python
from judge_audit import JudgeConfig, load_dataset, run_audit

records = load_dataset("data/example.jsonl")
result = run_audit(records, JudgeConfig(judge_model="gpt-4o-mini"),
                   experiments=["baseline", "position"])
result.save("out/my-judge")  # raw results, Markdown scorecard, chart
```

## Commands and interpretation

- `judge-audit run`: evaluate; use `--experiments`, `--limit`, `--seed` and `--prompt`.
- `judge-audit report --results FILE`: display saved results without model calls.
- `judge-audit init`: scaffold a dataset and prompt.
- [Prompt ablation](docs/reproduction.md): compare two prompts on identical records.
- [Methodology](docs/methodology.md): denominators, thresholds and limitations.

The probes follow published work, including
[MT-Bench/Chatbot Arena](https://arxiv.org/abs/2306.05685) and
[JudgeBench](https://arxiv.org/abs/2410.12784). Thresholds are screening heuristics,
not universal certification criteria. Label quality and dataset selection limit
what an audit can establish.

## Develop

```bash
uv sync --extra dev
uv run pytest -q
uv run ruff check .
```

`judge_audit/` is the library and CLI, `tests/` runs offline, `examples/` holds
runners, and `evidence/` holds published results. MIT licensed.

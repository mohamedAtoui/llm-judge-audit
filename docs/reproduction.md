# Reproduce results

## Saved historical comparison (free, offline)

```bash
python examples/historical_report.py --check
python examples/historical_report.py  # regenerate evidence/six-judges/comparison.md
```

The checked-in gzip files preserve full original prompts, verdict rows and response
trails. Only the machine-specific prompt path was normalized. The manifest gives
both original-file and published-file checksums. The selected JudgeBench snapshot
is MIT-licensed upstream; attribution is in the comparison report.

Exact model-serving commits and the historical upstream dataset commit cannot be
recovered from these files. Content hashes and frozen selected records let you
reproduce the analysis, but not claim an identical new inference run.

## Paired prompt ablation (plan first)

```bash
uv run python examples/prompt_ablation.py \
  --dataset evidence/six-judges/selected.jsonl --judge-model YOUR_MODEL \
  --prompt prompts/default_judge.txt --prompt prompts/terse_judge.txt
```

The default only prints the combined call and cost estimate. Add `--run` explicitly
to make requests. Both variants use the same records, seed, temperature, model and
experiments. Inspect invalid counts, all-case accuracy and answer-order sensitivity
together. Differences are exploratory and do not establish a cause of failure.
Use held-out data before choosing a production prompt from these comparisons.

For future hosted runs, pin model/tokenizer revisions and serving dependencies,
record hardware/configuration, and supply `--model-revision` and `--dataset-revision`.
These fields record provenance; they do not configure the remote serving revision.
`examples/modal_vllm.py` is an optional paid GPU-serving example, not part of tests.
Stop deployed services explicitly to end hosting charges.

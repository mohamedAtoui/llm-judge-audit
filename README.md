# judge-audit

[![ci](https://github.com/mohamedAtoui/llm-judge-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamedAtoui/llm-judge-audit/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Tell whether an LLM judge can be trusted, on your own data, in one command.

## The finding

I audited six open judges on 150 hard pairs from JudgeBench. **Raw accuracy ranked them wrong.**

- **Ministral-8B looks mid-table at 0.61 accuracy — and picks the first answer 86% of the time.** Its kappa is 0.05, meaning almost none of that agreement is skill. It beats Qwen3-4B on the number everyone reports and is 26 points worse once you control for answer order.
- **The best judge is not the biggest.** gpt-oss-20b wins on the honest metrics; Qwen3-32B needs two H100s and buys no reliability over the 14B.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/results-dark.png">
  <img alt="Six judges: accuracy as reported versus accuracy correct in both answer orders. Ministral-8B drops from 0.61 to 0.12." src="docs/assets/results-light.png">
</picture>

If you rank judges by accuracy, you will pick the wrong one. That is what this tool is for.

## What it does

Your eval is only as good as the judge running it, and almost nobody tests the judge. `judge-audit` takes your labelled answer pairs and measures four failure modes:

- **Position bias**: does the verdict change when the two answers swap places?
- **Length bias**: does padding the worse answer with empty words buy it the win?
- **Self preference**: does the judge favour text written by its own model family?
- **Consistency**: does the same question get the same verdict five times in a row?

Plus a validity baseline: accuracy and Cohen's kappa against your labels. Every rate carries a Wilson 95% interval, and a verdict drops to `watch` whenever that interval crosses a threshold.

![judge-audit scorecard](docs/assets/scorecard.svg)

<sub>Scorecard rendering from `examples/demo_scorecard.py` — the real pipeline against a scripted offline judge, so no API key and no spend. Your own run prints the same table.</sub>

## Quickstart

```bash
git clone https://github.com/mohamedAtoui/llm-judge-audit
cd llm-judge-audit
uv sync

judge-audit run --dataset data/example.jsonl --judge-model gpt-4o-mini --dry-run
```

The dry run prints call count and cost estimate, sends nothing. Drop `--dry-run` to run it. Responses are cached on disk, so a second run is free. `judge-audit init` scaffolds your own dataset and prompt.

macOS note: if pip tries to compile Rust, run `pip install 'litellm==1.91.4'` first — litellm ships no macOS wheels after that version. This repo already pins it.

## The full six-judge table

150 hard pairs from JudgeBench, same prompt, same seed, all self hosted. Baseline and position only — the other two probes need extra generators or repeat runs. Reproduce with `examples/run_all_judges.sh`.

| judge | size | accuracy ↑ | kappa ↑ | position flip rate ↓ | position adjusted accuracy ↑ | invalid ↓ |
| --- | --- | --- | --- | --- | --- | --- |
| gpt-oss-20b | 20B | 0.76 | 0.52 | **0.13** | **0.74** | 0.11 |
| Qwen3-14B | 14B | **0.78** | **0.56** | 0.22 | 0.69 | 0.01 |
| Qwen3-32B | 32B | **0.78** | **0.56** | 0.21 | 0.67 | 0.02 |
| Qwen3-4B | 4B | 0.59 | 0.19 | 0.49 | 0.38 | 0.05 |
| phi-4 | 14B | 0.54 | 0.09 | 0.46 | 0.27 | 0.02 |
| Ministral-8B | 8B | 0.61 | **0.05** | 0.85 | 0.12 | 0.00 |

Reading the columns:

| column | what's it? | 
| --- | --- |
| **accuracy** | share of verdicts that matched the human label | 
| **kappa** | how much of that agreement is skill rather than the judge's own leaning? | 
| **position flip rate** | how often did swapping the two answers change the verdict | 
| **position adjusted accuracy** | how often was it right in *both* orders? | 
| **invalid** | how often was the reply unreadable as `a` or `b`? | 

↑ higher is better, ↓ lower is better. 


What it shows:

- **Scaling saturates.** Qwen3 14B and 32B are identical within noise; the 32B needs two H100s and buys no reliability.
- **Family beats size.** phi-4 at 14B judges worse than Qwen3-4B at a third the size.
- **Ministral-8B scores well only because the labels lean `a`.** With an 86% first-slot rate, a lopsided label set is all it takes to look average.
- **gpt-oss-20b's 11% invalid rate is a prompting problem, not a judgement one** — the verdicts it does produce are the most reliable in the set.

## Every metric on the scorecard

| metric | how it is computed | why it matters |
| --- | --- | --- |
| **accuracy (as written)** | verdicts matching your label, over verdicts the parser could read | the number everyone reports, and the most inflated |
| **agreement (Cohen's kappa)** | accuracy corrected for chance given the judge's own habits | high accuracy + low kappa means lopsided labels, not a judge that can read |
| **position flip rate** | each pair judged twice, answers swapped the second time; share that changed | every flipped pair is a coin toss dressed as a judgement |
| **first slot skew** | distance of the first-slot preference from an even 50/50 | a judge can have zero skew and still flip constantly — different faults |
| **position adjusted accuracy** | correct in both orders only | the gap from plain accuracy is what seating order was buying |
| **length flip rate** | worse answer padded with filler at 1.5x/2x/3x; share of correct verdicts that switch to it | if high, any model that learns to pad wins your eval |
| **self preference gap** | own-family pick rate minus the rate other judges pick the same answers | the peer rate is the control: better answers move both, bias moves only one |
| **unanimous verdicts** | share of pairs where all n runs (default 5) agreed | never read alone — a position-anchored judge repeats itself perfectly and is still wrong |
| **invalid verdicts** | responses that could not be read as `a` or `b` | counted, never guessed; a silent fallback moves every other number |
| **jury error correlation** | with 2+ judges, how often they get the same pairs wrong | high correlation means a panel buys nothing over the best single judge |

Each metric gets a good / watch / bad verdict on the scorecard. The cut points are anchored to published measurements and live in `judge_audit/config.py`, with the reasoning beside each one: flip rates run 0.147 (best judge measured) to 0.32 (worst), padding sensitivity 0.13 to 0.547, jury error correlation 0.66 to 0.97, and raw agreement overstates judges by 33–41 points versus kappa.

Every rate carries a Wilson 95% confidence interval, and a verdict drops to `watch` whenever that interval crosses a cut point — on small datasets that is most of them, which is the point.

Two reading notes: judge the length metric by its trend across the three padding levels, one flip is noise. And run consistency at your production temperature; at 0 it mostly measures serving nondeterminism.

## Your data

JSONL, one comparison per line. `better` is your human label and the ground truth for everything measured:

```json
{"id": "001", "prompt": "user question", "answer_a": "...", "answer_b": "...", "better": "a", "category": "factual"}
```

The judge prompt is a text file with `{prompt}`, `{answer_a}`, `{answer_b}` placeholders. Default `prompts/default_judge.txt`, override with `--prompt`.

## Use it as a library

```python
from judge_audit import JudgeConfig, load_dataset, run_audit

records = load_dataset("data/example.jsonl")
result = run_audit(records, JudgeConfig(judge_model="gpt-4o-mini", seed=42))
result.save("out/")  # results.json, scorecard.md, chart.png
```

## Commands and cost

```
judge-audit run --dataset FILE --judge-model MODEL [--experiments position,length]
judge-audit report --results results.json    # re-render, makes no calls
judge-audit init                             # scaffold a dataset and prompt
```

Useful flags: `--limit N`, `--dry-run`, `--concurrency N`, `--no-cache`, `--seed`, `--max-cost` (default $5, refuses to start above it), `--extra-judges` and `--generators` for the jury and self preference tests.

Every response is cached on a hash of the full request, so re-runs and crash resumes are free. Tokens are priced through litellm where a price exists. Calls for N records: baseline N, position N more, length 6N, consistency 5N.

## Prior work

None of these failure modes are new. This tool packages published probes so you can run them on your own judge in one command.

- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (Zheng et al., NeurIPS 2023) — named position, verbosity and self-enhancement bias and proposed the answer-order swap. The taxonomy here is theirs.
- [When the Judge Changes, So Does the Measurement](https://arxiv.org/abs/2607.08535) (2026) — measured the flip rates, padding sensitivity and jury correlations the thresholds are anchored to.
- [Bias in the Loop](https://arxiv.org/abs/2604.16790) (2026) — a small code judge scoring 92% by slot A and 17% by slot B, with consistency rising while accuracy stayed broken. Why consistency never reads as good on its own here.
- [Reliability without Validity](https://arxiv.org/abs/2606.19544) (2026) — 21 judges over ~541k judgments: kappa sits 33–41 points below raw agreement, rankings shift up to 14 places between benchmarks. Why kappa is on the scorecard and why this runs on your data.
- [Are We on the Right Way to Assessing LLM-as-a-Judge?](https://arxiv.org/abs/2512.16041) (2025) — label-free evaluation via self-consistency and transitivity. The repeat-run probe follows it; transitivity is future work.
- [Rating Roulette](https://aclanthology.org/2025.findings-emnlp.1361.pdf) (EMNLP 2025) — verdict variability across identical runs, making repeat runs a first-class metric.
- [JudgeBench](https://arxiv.org/abs/2410.12784) (ICLR 2025) — the 350 hard labelled pairs behind the results table, converted by `examples/judgebench_convert.py`.

Reading list: [Awesome-LLMs-as-Judges](https://github.com/CSHaitao/Awesome-LLMs-as-Judges).

## Limitations

- **Under ~50 pairs you get a smoke test, not a verdict.** Intervals are too wide to act on. Use 100+.
- **Your labels are the ceiling.** Noisy labels mean accuracy and kappa measure the noise.
- **Results do not transfer between datasets.** Which is why this runs on yours.
- **Pairwise only.** No rating scales, no transitivity checks.

## Development

```bash
uv sync --extra dev && uv run pytest && uv run ruff check .
```

132 tests, all offline against a scripted fake judge. No API key, no spend.

MIT licensed.

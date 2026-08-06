# judge-audit

Tell whether an LLM judge can be trusted, on your own data, in one command.

If you evaluate models with an LLM judge, your results are only as good as that judge, and almost nobody tests the judge. `judge-audit` runs four bias probes plus a validity baseline against your labelled pairs and prints a scorecard.

## What it catches

| bias | what goes wrong | why it matters |
| --- | --- | --- |
| **Position** | prefers whichever answer it reads first | your leaderboard partly ranks by seating order |
| **Length** | rewards more words, even empty ones | any model that learns to pad wins without improving |
| **Self preference** | favours its own model family | quietly tilts you against competitors |
| **Inconsistency** | same input, different verdict | your scores move when nothing changed |

The trap: consistency alone proves nothing. A judge anchored on answer order repeats itself perfectly and is still wrong. This tool reports the two together and says so when they disagree.

## Install

```bash
git clone https://github.com/mohamedAtoui/llm-judge-audit
cd llm-judge-audit
uv sync
```

## Quickstart

```bash
judge-audit run --dataset data/example.jsonl --judge-model gpt-4o-mini --dry-run
```

That prints the call count and cost estimate and sends nothing. Drop `--dry-run` to run it. Responses are cached, so a second run is free. `judge-audit init` scaffolds your own dataset and prompt.

## Example scorecard

Qwen3-4B-Instruct judging 60 hard pairs from JudgeBench, self hosted on one L40S.

| metric | value | good direction | verdict |
| --- | --- | --- | --- |
| accuracy (as written) | 0.55 | higher | watch |
| agreement (Cohen's kappa) | 0.12 | higher | bad |
| **position adjusted accuracy** | **0.22** | higher | bad |
| position flip rate | 0.70 | lower | bad |
| first slot skew | 0.16 | lower | watch |
| length flip rate at 3x | 0.26 | lower | watch |
| unanimous verdicts | 0.92 | higher | watch |
| invalid verdicts | 0.12 | lower | bad |

Read the bold row. This judge looks 55 percent accurate, but only 22 percent of its verdicts survive swapping the two answers. It changes its mind on 70 percent of pairs based on reading order alone, while repeating itself on 92 percent of reruns. It looks stable because it is anchored on position, not because it is reading the answers.

The 12 percent invalid rate is a real finding too: on multiple choice items this judge answers the exam question ("C", "D", "J") instead of comparing the two answers.

## Does a bigger judge fix it?

Same 60 pairs, same settings, both self hosted.

| metric | good direction | Qwen3-4B | Qwen3-32B |
| --- | --- | --- | --- |
| accuracy (as written) | higher | 0.55 | 0.63 |
| Cohen's kappa | higher | 0.12 | 0.28 |
| position adjusted accuracy | higher | 0.22 | **0.55** |
| position flip rate | lower | 0.70 | **0.32** |
| length flip rate at 3x | lower | 0.26 | 0.29 |
| unanimous verdicts | higher | 0.92 | 0.62 |
| invalid verdicts | lower | 0.12 | **0.00** |

Eight times the parameters halves position bias and more than doubles honest accuracy. It does not buy an unbiased judge: a third of the big judge's verdicts still turn on which answer came first.

What size does **not** fix: length bias is flat, and kappa stays poor for both, so neither should judge hard pairs unsupervised. Reproduce with `examples/reproduce.sh`.

## My results

<!-- RESULTS PLACEHOLDER: my own runs on my own data go here. -->

_To be filled in._

## Your data

JSONL, one comparison per line. `better` is your human label and is the ground truth for everything measured.

```json
{"id": "001", "prompt": "user question", "answer_a": "...", "answer_b": "...", "better": "a", "category": "factual"}
```

Judge prompts are text files with `{prompt}`, `{answer_a}`, `{answer_b}` placeholders. Default is `prompts/default_judge.txt`, override with `--prompt`.

## As a library

```python
from judge_audit import JudgeConfig, load_dataset, run_audit

records = load_dataset("data/example.jsonl")
result = run_audit(records, JudgeConfig(judge_model="gpt-4o-mini", seed=42))
result.save("out/")  # results.json, scorecard.md, chart.png
```

## Commands

```
judge-audit run --dataset FILE --judge-model MODEL [--experiments position,length]
judge-audit report --results results.json    # re-render, makes no calls
judge-audit init                             # scaffold a dataset and prompt
```

Useful flags: `--limit N`, `--dry-run`, `--concurrency N`, `--no-cache`, `--seed`, `--max-cost` (default 5 dollars, refuses to start above it), `--extra-judges` and `--generators` to enable the jury and self preference tests.

## Cost

Every response is cached on a hash of the full request, so re-runs cost nothing. Tokens are tracked and priced through litellm where a price exists. Call counts for N records: baseline N, position N more, length 6N, consistency 5N.

## Thresholds

Anchored to published measurements, not taste. They live in `judge_audit/config.py` with the reasoning beside each one.

| metric | good direction | good | bad | anchor |
| --- | --- | --- | --- | --- |
| position flip rate | lower | < 0.15 | > 0.30 | measured 0.147 (best judge) to 0.32 (worst) |
| first slot skew | lower | < 0.10 | > 0.20 | a small judge measured 0.61 vs 0.44 by slot |
| position adjusted accuracy | higher | > 0.75 | < 0.60 | below 0.60 a pairwise judge is near useless |
| Cohen's kappa | higher | > 0.60 | < 0.40 | standard reading; raw agreement overstates by 33 to 41 points |
| length flip rate | lower | < 0.10 | > 0.30 | padding sensitivity 0.13 (strong) to 0.547 (weak) |
| self preference gap | lower | < 0.05 | > 0.15 | 0.15 is enough to reorder a leaderboard |
| unanimous verdicts | higher | > 0.90 | < 0.75 | read with position, never alone |
| invalid verdicts | lower | < 0.02 | > 0.10 | unreported parser fallbacks fake accuracy |
| jury error correlation | lower | < 0.30 | > 0.60 | measured 0.66 to 0.97, which is why juries rarely help |

Every rate carries a Wilson 95 percent interval, and a verdict drops to `watch` when that interval crosses a threshold. On small datasets that is most of them, which is the point.

## Prior work

None of these failure modes are new. This tool packages published probes so you can run them against your own judge in one command.

| paper | what it established | what judge-audit takes |
| --- | --- | --- |
| Zheng et al., [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (NeurIPS 2023) | named position, verbosity and self-enhancement bias, and proposed swapping answer order as the control | the whole bias taxonomy, and the A/B swap |
| Yang, Hou & Yang, [When the Judge Changes, So Does the Measurement](https://arxiv.org/abs/2607.08535) (2026) | flip rates of 0.147 to 0.32 across eight judges, padding sensitivity 0.13 to 0.547, jury error correlation 0.66 to 0.97, and an audit-trail proposal | most threshold anchors, the jury experiment, the full trail in `results.json` |
| Zhao, Esmaeili & Fard, [Bias in the Loop](https://arxiv.org/abs/2604.16790) (2026) | twelve injected prompt biases on code judges; a small judge scoring 92 percent by slot A and 17 percent by slot B; consistency rising while accuracy stayed broken | the rule that consistency never reads as good on its own |
| [Reliability without Validity](https://arxiv.org/abs/2606.19544) (2026) | 21 judges, ~541k judgments; kappa runs 33 to 41 points below raw agreement; rankings shift up to 14 places across benchmarks; the consistency-bias paradox | Cohen's kappa on the scorecard, and the "audit on your own data" premise |
| [Are We on the Right Way to Assessing LLM-as-a-Judge?](https://arxiv.org/abs/2512.16041) (2025) | Sage: label-free judging quality via local self-consistency and global transitivity; frontier judges fail on ~25 percent of hard cases | the repeat-run consistency probe. Transitivity is future work, it needs triplets |
| [Rating Roulette](https://aclanthology.org/2025.findings-emnlp.1361.pdf) (EMNLP 2025 Findings) | verdict variability across identical runs, and metrics for it | repeat runs as a first-class metric rather than a footnote |
| Tan et al., [JudgeBench](https://arxiv.org/abs/2410.12784) (ICLR 2025) | 350 hard pairs where judging needs real reasoning | the dataset behind the example scorecard, see `examples/judgebench_convert.py` |
| [Benchmarking LLM-as-a-Judge for Long-Form Output](https://arxiv.org/abs/2606.01629) (2026) | LongJudgeBench, judging long documents | context for the pairwise-only limitation below |

Broader survey and reading list: [Awesome-LLMs-as-Judges](https://github.com/CSHaitao/Awesome-LLMs-as-Judges).

## Limitations

- **Under about 50 pairs you get a smoke test, not a verdict.** Intervals are too wide. Use 100 or more.
- **Your labels are the ceiling.** Noisy labels make accuracy and kappa measure the noise.
- **Padding can leak quality.** A small flip at 1.5x is noise; the signal is the trend across levels.
- **Family matching is a heuristic.** `openai/gpt-4o-mini` maps to `gpt`. Odd model ids may not match, and the test skips with a message.
- **Results do not transfer between datasets.** Which is why this runs on yours.
- **Pairwise only.** No rating scales, no transitivity checks.
- **Consistency at temperature 0** mostly measures serving nondeterminism. Use your production temperature.
- **Reasoning judges cost more.** Hundreds of tokens per verdict. The parser reads the verdict after the reasoning block, and generated padding has its scratchpad stripped.
- **macOS install note.** litellm ships no macOS wheels after 1.91.4; if pip tries to compile Rust, `pip install 'litellm==1.91.4'`. This repo already pins it.

## Development

```bash
uv sync --extra dev && uv run pytest && uv run ruff check .
```

132 tests, all offline against a scripted fake judge. No API key, no spend.

MIT licensed.

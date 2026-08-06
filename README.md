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

On macOS, if pip tries to compile Rust, run `pip install 'litellm==1.91.4'` first. litellm ships no macOS wheels after that version. This repo already pins it.

## Quickstart

```bash
judge-audit run --dataset data/example.jsonl --judge-model gpt-4o-mini --dry-run
```

That prints the call count and cost estimate and sends nothing. Drop `--dry-run` to run it. Responses are cached, so a second run is free. `judge-audit init` scaffolds your own dataset and prompt.

## Example scorecard

Qwen3-4B-Instruct judging 150 pairs from JudgeBench, self hosted on one L40S.

| metric | value | 95% interval | good direction | verdict |
| --- | --- | --- | --- | --- |
| accuracy (as written) | 0.59 | 0.51 to 0.67 | higher | watch |
| agreement (Cohen's kappa) | 0.19 | | higher | bad |
| **position adjusted accuracy** | **0.38** | 0.30 to 0.46 | higher | bad |
| position flip rate | 0.49 | 0.41 to 0.57 | lower | bad |
| first slot skew | 0.04 | 0.00 to 0.10 | lower | good |
| invalid verdicts | 0.05 | | lower | watch |

Read the bold row. This judge looks 59 percent accurate, but only 38 percent of its verdicts survive swapping the two answers. Half of them change on reading order alone.

Note rows four and five together. Slot skew is 0.04, so this judge has no habit of favouring whichever answer comes first. It is not biased toward a position, it is unstable with respect to order. A single "position bias" number would hide the difference.

## Six judges, same 150 pairs

Four model families, three sizes within Qwen. Same prompt, same seed, all self hosted on Modal. Reproduce with `examples/run_all_judges.sh`.

| judge | size | accuracy | kappa | flip rate | adjusted acc | invalid |
| --- | --- | --- | --- | --- | --- | --- |
| *good direction* | | *higher* | *higher* | *lower* | *higher* | *lower* |
| gpt-oss-20b | 20B | 0.76 | 0.52 | **0.13** | **0.74** | 0.11 |
| Qwen3-14B | 14B | **0.78** | **0.56** | 0.22 | 0.69 | 0.01 |
| Qwen3-32B | 32B | **0.78** | **0.56** | 0.21 | 0.67 | 0.02 |
| Qwen3-4B | 4B | 0.59 | 0.19 | 0.49 | 0.38 | 0.05 |
| phi-4 | 14B | 0.54 | 0.09 | 0.46 | 0.27 | 0.02 |
| Ministral-8B | 8B | 0.61 | 0.05 | 0.85 | 0.12 | 0.00 |

Four things a two-model comparison cannot show.

**Scaling saturates.** Qwen3 4B to 14B is a large gain on every metric. 14B to 32B is nothing: accuracy moves 0.003 and kappa 0.005, both far inside the noise at this sample size. The 32B costs two H100s and buys no reliability.

**Family beats size.** phi-4 at 14B is a worse judge than Qwen3-4B at a third the size, and by kappa less than a fifth as good as the same-sized Qwen3-14B. No model card predicts this.

**Accuracy ranks judges wrong.** Ministral-8B scores 0.61, above Qwen3-4B's 0.59, with a kappa of 0.05. It picks the first answer 86 percent of the time and scores well only because the labels lean toward `a`. By adjusted accuracy it is the worst judge here. Choosing a judge on raw accuracy walks straight into this.

**The best judge is not the biggest.** gpt-oss-20b has the lowest flip rate and the highest adjusted accuracy, beating the 32B. Its 11 percent invalid rate is a parsing and prompting problem rather than a judgement one.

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
| length flip rate | lower | < 0.10 | > 0.30 | padding sensitivity 0.13 (strong) to 0.547 (weak). Read the trend across the three levels, one small flip is noise |
| self preference gap | lower | < 0.05 | > 0.15 | 0.15 is enough to reorder a leaderboard |
| unanimous verdicts | higher | > 0.90 | < 0.75 | read with position, never alone. Run it at your production temperature, at 0 it mostly measures serving nondeterminism |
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

- **Under about 50 pairs you get a smoke test, not a verdict.** The intervals are too wide to act on. Use 100 or more.
- **Your labels are the ceiling.** Everything is measured against `better`. Noisy labels mean accuracy and kappa measure the noise.
- **Results do not transfer between datasets.** A judge that audits well here may fail on yours, which is the reason this runs on yours.
- **Pairwise only.** No rating scales, no transitivity checks.

## Development

```bash
uv sync --extra dev && uv run pytest && uv run ruff check .
```

132 tests, all offline against a scripted fake judge. No API key, no spend.

MIT licensed.

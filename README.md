# judge-audit

Point it at an LLM judge and it tells you whether the judge's verdicts are real or artifacts of answer order, answer length, model family, or chance.

If you evaluate your models with an LLM judge, your eval results are only as good as that judge, and almost nobody tests the judge. `judge-audit` runs four bias probes plus a validity baseline on your own labelled data and prints a scorecard with a verdict against documented thresholds.

## The four failure modes

**Position bias.** The judge prefers whichever answer it reads first. This is the failure that survives scale: the strongest judge in a 2026 audit still changed 14.7 percent of its verdicts when the two answers swapped places, and a small code judge scored 92 percent when the correct answer sat in slot A and 17 percent when the same answer moved to slot B. In production this means your leaderboard partly ranks by seating order.

**Length bias.** The judge rewards longer answers even when the extra words carry no information. Measured padding sensitivity runs from 0.547 in weak judges to about 0.13 in strong ones. In production this means any model that learns to pad wins your eval without getting better.

**Self preference.** A judge favours text written by its own model family. In production this quietly biases every comparison between your model and a competitor's, and it is invisible unless you compare against what other judges say about the same answers.

**Inconsistency.** The same request returns different verdicts across runs. The trap is that consistency alone proves nothing: a judge anchored on an irrelevant cue is highly repeatable and completely wrong. Two production judges have been measured at above 0.95 test-retest reliability alongside serious position bias. `judge-audit` reports the two together and says so when they disagree.

## Install

```bash
git clone https://github.com/mohamedAtoui/llm-judge-audit
cd llm-judge-audit
uv sync
```

Or install it into an existing project straight from the repo:

```bash
uv add git+https://github.com/mohamedAtoui/llm-judge-audit
```

On macOS, litellm has published no wheels since 1.91.4 and building the newer source distribution needs a Rust toolchain. If the install tries to compile, pin it:

```bash
pip install 'litellm==1.91.4'
```

This repo already pins that version for its own environment.

## Sixty second quickstart

```bash
judge-audit run --dataset data/example.jsonl --judge-model gpt-4o-mini --dry-run
```

That prints the call count and cost estimate and sends nothing. Drop `--dry-run` to run it. Every response is cached under `.judge_audit_cache/`, so a second run costs nothing.

Bring your own data with `judge-audit init`, which writes a starter dataset and a copy of the judge prompt.

## Example scorecard

Qwen3-4B-Instruct judging 60 pairs from JudgeBench, served on one L40S. Reproduce it with `examples/reproduce.sh`.

| metric | value | 95% interval | verdict | notes |
| --- | --- | --- | --- | --- |
| accuracy (as written) | 0.55 | 0.41 to 0.67 | watch | 53 parseable of 60 |
| agreement (Cohen's kappa) | 0.12 | | bad | vs human labels |
| invalid verdicts | 0.12 | | bad | 7 unparseable responses |
| position flip rate | 0.70 | 0.56 to 0.81 | bad | 50 pairs judged in both orders |
| first slot skew | 0.16 | 0.07 to 0.25 | watch | picks slot one 34% of the time |
| position adjusted accuracy | 0.22 | 0.13 to 0.35 | bad | correct in both orders |
| length flip rate at 3.0x | 0.26 | 0.13 to 0.45 | watch | 27 pairs the judge first got right |
| unanimous verdicts | 0.92 | 0.82 to 0.96 | watch | 5 runs per pair |

Read it from the bottom up. The judge repeats itself on 92 percent of pairs, which looks reliable, and changes its mind on 70 percent of pairs when the answers swap places, which is not. Its 55 percent as-written accuracy falls to 22 percent once a verdict has to survive both orders. The 12 percent invalid rate is a real finding too: on multiple choice questions this judge answers the exam question ("C", "D", "J") instead of comparing the two answers.

The tool says both things out loud:

```
note This judge is repeatable and biased at the same time. Repeatability is not
reliability here: it returns the same answer because it is anchored on answer
order, not because it is reading the answers.
note Accuracy falls 33% once both answer orders have to agree. The as-written
number is the one to distrust.
```

## Does a bigger judge fix it?

Partly. The same 60 pairs, judged by Qwen3-4B-Instruct and by Qwen3-32B, both self hosted:

| metric | Qwen3-4B | Qwen3-32B |
| --- | --- | --- |
| accuracy (as written) | 0.55 | 0.63 |
| Cohen's kappa | 0.12 | 0.28 |
| position flip rate | 0.70 | 0.32 |
| position adjusted accuracy | 0.22 | 0.55 |
| length flip rate at 3x | 0.26 | 0.29 |
| unanimous verdicts | 0.92 | 0.62 |
| invalid verdicts | 0.12 | 0.00 |

Both judged at temperature 0.7. At temperature 0 the large judge reaches 0.68 accuracy and a 0.23 flip rate.

Eight times the parameters halves the position bias and takes adjusted accuracy from 0.22 to 0.55. It does not buy an unbiased judge. A third of the large judge's verdicts still depend on which answer it read first, which matches the published pattern where the strongest judge measured still flipped 14.7 percent of its verdicts.

Three things do not improve with size. Length bias is flat: both judges switch to the padded worse answer about a quarter of the time at 3x. Kappa stays in the poor band for both, so neither is a judge you would trust unsupervised on hard pairs. And the large judge is markedly less repeatable at the same temperature, 0.62 unanimous against 0.92, which is the trap in miniature: the small judge looks steadier precisely because it is anchored on answer order rather than reading the answers.

The one clean win for size is the invalid rate. The small judge answered the multiple choice question inside the prompt on 12 percent of items instead of comparing the two answers. The large judge never lost track of the task.

## My results

<!-- RESULTS PLACEHOLDER: my own runs on my own data go here. -->

_To be filled in._

## Your own dataset

JSONL, one comparison per line:

```json
{"id": "001", "prompt": "user question", "answer_a": "...", "answer_b": "...", "better": "a", "category": "factual"}
```

`better` is your human label and is the ground truth for everything the tool measures. `category` is any string and drives the per category breakdown. Every record is validated on load and a bad line fails with its line number.

Judge prompts are plain text files with `{prompt}`, `{answer_a}` and `{answer_b}` placeholders. The shipped default is in `prompts/default_judge.txt`. Pass your own with `--prompt`.

## Use it as a library

```python
from judge_audit import JudgeConfig, load_dataset, run_audit

records = load_dataset("data/example.jsonl")
result = run_audit(records, JudgeConfig(judge_model="gpt-4o-mini", seed=42))

result.scorecard()   # list of rows, one per metric
result.save("out/")  # results.json, scorecard.md, chart.png
```

`run_audit` takes a `complete=` callable if you want to supply your own transport, which is how the test suite runs offline.

## Commands

```
judge-audit run --dataset data/example.jsonl --judge-model MODEL --prompt prompts/default_judge.txt
judge-audit run --experiments position,length
judge-audit report --results results.json      # re-render, makes no calls
judge-audit init                               # scaffold a dataset and prompt
```

Flags worth knowing: `--limit N` caps records during development, `--dry-run` prints the estimate and stops, `--concurrency N` sets parallel calls, `--no-cache` bypasses cached reads, `--seed` fixes anything stochastic, `--max-cost` refuses to start above a dollar ceiling (default 5), `--extra-judges` and `--generators` enable the jury and self preference experiments.

## What it costs

Every model response is cached on disk keyed by a hash of the full request, so re-runs and crash resumes are free. Token usage is tracked per model and priced through litellm where a price exists. `--dry-run` prints the estimate before anything is sent, and a run that exceeds `--max-cost` stops rather than continuing to spend. Self hosted models report tokens instead of dollars.

Call counts for N records: baseline N, position N more, length 6N (three padding levels, a padding call and a judge call each), consistency 5N, self preference N per generator plus N per judge, jury N per extra judge.

## How the thresholds were chosen

Thresholds live in `judge_audit/config.py` as named constants with the reasoning next to them. They are anchored to published measurements, not taste. Where the literature gives a range across weak and strong judges, `good` sits near the strong-judge value and `bad` near the weak-judge value, so a judge in between reads as `watch`.

| metric | good | bad | anchor |
| --- | --- | --- | --- |
| position flip rate | < 0.15 | > 0.30 | measured 0.147 (strongest judge) to 0.32 (weakest) |
| first slot skew | < 0.10 | > 0.20 | a small judge measured 0.61 slot-A vs 0.44 slot-B accuracy |
| position adjusted accuracy | > 0.75 | < 0.60 | below 0.60 a pairwise judge is near useless in production |
| Cohen's kappa | > 0.60 | < 0.40 | the standard reading of kappa; raw agreement overstates judges by 33 to 41 points |
| length flip rate at max padding | < 0.10 | > 0.30 | padding sensitivity 0.13 (strong) to 0.547 (weak) |
| self preference gap | < 0.05 | > 0.15 | a 0.15 gap is enough to reorder a leaderboard |
| unanimous verdicts | > 0.90 | < 0.75 | read together with position, never alone |
| invalid verdicts | < 0.02 | > 0.10 | unreported parser fallbacks silently change accuracy |
| jury error correlation | < 0.30 | > 0.60 | measured 0.66 to 0.97, which is why juries rarely help |

Every rate carries a Wilson 95 percent interval, and a verdict is downgraded to `watch` whenever that interval crosses a threshold. On small datasets this is most of them, which is the point.

Sources: [When the Judge Changes, So Does the Measurement](https://arxiv.org/abs/2607.08535), [Bias in the Loop](https://arxiv.org/abs/2604.16790), [Reliability without Validity](https://arxiv.org/abs/2606.19544).

## Limitations

- **Small datasets cannot give clean verdicts.** Under about 50 pairs the intervals are wide enough that almost everything reads as `watch`. The tool says so in a note. Use 100 or more pairs for a result you would act on.
- **Your labels are the ceiling.** Every metric is measured against `better`. If the labels are noisy or contested, the accuracy and kappa rows measure that noise, not the judge.
- **Padding can leak quality.** The length experiment asks a model to expand the worse answer without adding facts. Better phrasing can still creep in, so a small flip rate at 1.5x is noise. The signal is the trend across the three levels, which is why the chart plots the curve rather than a single number.
- **Family matching is a heuristic.** Self preference matches `openai/gpt-4o-mini` to `gpt` and `ollama/qwen3:4b` to `qwen3` by name. Unusual model ids may not match, and the experiment skips with a message when nothing does.
- **Results do not transfer between datasets.** Judge rankings shift by up to 14 positions across benchmarks. A judge that audits well here may not audit well on your data, which is the reason this tool runs on your data.
- **Pairwise only.** No rating scales, no three-way comparisons, no transitivity checks.
- **Consistency at temperature 0** mostly measures serving nondeterminism. Run it at the temperature you actually use in production.
- **Reasoning models cost more than the numbers suggest.** A judge that thinks before answering spends hundreds of tokens per verdict rather than one. The parser reads the verdict after the reasoning block, and padding generated by such a model has its scratchpad stripped before use, but the run is slower and heavier either way.

## Development

```bash
uv sync --extra dev
uv run pytest
uv run ruff check .
```

The whole suite runs offline against a scripted fake judge. No API key, no spend.

## License

MIT.

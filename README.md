# judge-audit

Tell whether an LLM judge can be trusted, on your own data, in one command.

If you evaluate models with an LLM judge, your results are only as good as that judge, and almost nobody tests the judge. `judge-audit` takes your labelled answer pairs and measures four things about the judge:

- **Position bias**: does the verdict change when the two answers swap places?
- **Length bias**: does padding the worse answer with empty words buy it the win?
- **Self preference**: does the judge favour text written by its own model family?
- **Consistency**: does the same question get the same verdict five times in a row?

Plus a validity baseline (accuracy and Cohen's kappa against your labels), all on one scorecard with good / watch / bad verdicts.

## Quickstart

```bash
git clone https://github.com/mohamedAtoui/llm-judge-audit
cd llm-judge-audit
uv sync

judge-audit run --dataset data/example.jsonl --judge-model gpt-4o-mini --dry-run
```

The dry run prints the call count and cost estimate and sends nothing. Drop `--dry-run` to run it. Every response is cached on disk, so a second run is free. `judge-audit init` scaffolds a dataset and judge prompt of your own.

macOS note: if pip tries to compile Rust, run `pip install 'litellm==1.91.4'` first. litellm ships no macOS wheels after that version. This repo already pins it.

## What it found on six real judges

Same 150 hard pairs from JudgeBench, same prompt, same seed, all self hosted. Reproduce with `examples/run_all_judges.sh`.

| judge | size | accuracy | kappa | flip rate | adjusted acc | invalid |
| --- | --- | --- | --- | --- | --- | --- |
| gpt-oss-20b | 20B | 0.76 | 0.52 | **0.13** | **0.74** | 0.11 |
| Qwen3-14B | 14B | **0.78** | **0.56** | 0.22 | 0.69 | 0.01 |
| Qwen3-32B | 32B | **0.78** | **0.56** | 0.21 | 0.67 | 0.02 |
| Qwen3-4B | 4B | 0.59 | 0.19 | 0.49 | 0.38 | 0.05 |
| phi-4 | 14B | 0.54 | 0.09 | 0.46 | 0.27 | 0.02 |
| Ministral-8B | 8B | 0.61 | 0.05 | 0.85 | 0.12 | 0.00 |

Higher is better everywhere except flip rate and invalid, where lower is better.

What the table shows:

- **Scaling saturates.** Qwen3 14B and 32B are identical within noise. The 32B needs two H100s and buys no reliability.
- **Family beats size.** phi-4 at 14B judges worse than Qwen3-4B at a third the size.
- **Accuracy ranks judges wrong.** Ministral-8B beats Qwen3-4B on accuracy, with a kappa of 0.05: it picks the first answer 86 percent of the time and scores well only because the labels lean `a`.
- **The best judge is not the biggest.** gpt-oss-20b wins on the honest metrics. Its 11 percent invalid rate is a prompting problem, not a judgement one.

## My results

<!-- RESULTS PLACEHOLDER: my own runs on my own data go here. -->

_To be filled in._

## The metrics, one by one

Each metric below says how it is computed, then why it matters.

**Accuracy (as written).** Verdicts matching your human label, over verdicts the parser could read. The number everyone reports, and the most inflated one.

**Cohen's kappa.** Accuracy corrected for what the judge would score by chance given its own habits. This is what separates real signal from a judge that just leans one way: high accuracy with low kappa means the labels were lopsided, not that the judge can read.

**Position flip rate.** Every pair is judged twice, the second time with the answers swapped. This counts verdicts that changed. Every flipped pair is a coin toss dressed as a judgement.

**First slot skew.** How far the judge's preference for whichever answer came first sits from an even 50/50. A judge can have zero skew and still flip constantly; those are different faults, so both are reported.

**Position adjusted accuracy.** A pair only counts as correct if the judge got it right in both orders. This is the honest accuracy. The gap from plain accuracy is what seating order was buying.

**Length flip rate.** The answer your label calls worse is padded with contentless filler at 1.5x, 2x and 3x, and this counts previously-correct verdicts that switch to the padded answer. If it is high, any model that learns to pad wins your eval without improving.

**Self preference gap.** How often a judge picks its own family's answer, minus how often the other judges pick that same answer. The peer rate is the control: if one model's answers are simply better, every judge picks them and the gap stays near zero.

**Unanimous verdicts.** Each pair is judged n times (default 5); this is the share where all runs agreed. Never read it alone: a judge anchored on answer order repeats itself perfectly and is still wrong. The scorecard prints a warning when consistency looks good and position looks bad.

**Invalid verdicts.** Responses that could not be parsed into a or b. They are counted, never guessed, because a silent parser fallback quietly moves every other number on the card.

**Jury error correlation.** With two or more judges configured, how much they get the same pairs wrong. High correlation means a panel buys you nothing over the best single judge.

## Thresholds

The good / watch / bad cut points are anchored to published measurements, not taste. They live in `judge_audit/config.py` with the reasoning beside each one.

| metric | good | bad |
| --- | --- | --- |
| position flip rate | < 0.15 | > 0.30 |
| first slot skew | < 0.10 | > 0.20 |
| position adjusted accuracy | > 0.75 | < 0.60 |
| Cohen's kappa | > 0.60 | < 0.40 |
| length flip rate | < 0.10 | > 0.30 |
| self preference gap | < 0.05 | > 0.15 |
| unanimous verdicts | > 0.90 | < 0.75 |
| invalid verdicts | < 0.02 | > 0.10 |
| jury error correlation | < 0.30 | > 0.60 |

Where they come from: published flip rates run 0.147 (best judge measured) to 0.32 (worst), padding sensitivity 0.13 to 0.547, jury error correlation 0.66 to 0.97, and raw agreement overstates judges by 33 to 41 points versus kappa. Sources are in Prior work below.

Every rate also carries a Wilson 95 percent confidence interval, and a verdict drops to `watch` whenever that interval crosses a cut point. On small datasets that is most of them, which is the point.

Two reading notes: judge the length metric by its trend across the three padding levels, one small flip is noise. And run consistency at your production temperature; at 0 it mostly measures serving nondeterminism.

## Your data

JSONL, one comparison per line. `better` is your human label and is the ground truth for everything measured:

```json
{"id": "001", "prompt": "user question", "answer_a": "...", "answer_b": "...", "better": "a", "category": "factual"}
```

The judge prompt is a text file with `{prompt}`, `{answer_a}`, `{answer_b}` placeholders. Default is `prompts/default_judge.txt`, override with `--prompt`.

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

Useful flags: `--limit N`, `--dry-run`, `--concurrency N`, `--no-cache`, `--seed`, `--max-cost` (default 5 dollars, refuses to start above it), `--extra-judges` and `--generators` for the jury and self preference tests.

Cost control: every response is cached on a hash of the full request, so re-runs and crash resumes are free. Tokens are tracked and priced through litellm where a price exists. Call counts for N records: baseline N, position N more, length 6N, consistency 5N.

## Prior work

None of these failure modes are new. This tool packages published probes so you can run them on your own judge in one command.

- [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685) (Zheng et al., NeurIPS 2023) named position, verbosity and self-enhancement bias and proposed the answer-order swap. The bias taxonomy here is theirs.
- [When the Judge Changes, So Does the Measurement](https://arxiv.org/abs/2607.08535) (2026) measured the flip rates, padding sensitivity and jury correlations the thresholds are anchored to, and proposed the audit trail that `results.json` implements.
- [Bias in the Loop](https://arxiv.org/abs/2604.16790) (2026) showed a small code judge scoring 92 percent by slot A and 17 percent by slot B, and consistency rising while accuracy stayed broken. That is why consistency never reads as good on its own here.
- [Reliability without Validity](https://arxiv.org/abs/2606.19544) (2026) ran 21 judges over ~541k judgments: kappa sits 33 to 41 points below raw agreement, and rankings shift up to 14 places between benchmarks. That is why kappa is on the scorecard and why this runs on your data.
- [Are We on the Right Way to Assessing LLM-as-a-Judge?](https://arxiv.org/abs/2512.16041) (2025) evaluates judges without labels via self-consistency and transitivity. The repeat-run probe follows it; transitivity needs triplets and is future work.
- [Rating Roulette](https://aclanthology.org/2025.findings-emnlp.1361.pdf) (EMNLP 2025) measured verdict variability across identical runs, making repeat runs a first-class metric.
- [JudgeBench](https://arxiv.org/abs/2410.12784) (ICLR 2025) provides the 350 hard labelled pairs behind the results table, converted by `examples/judgebench_convert.py`.

Reading list: [Awesome-LLMs-as-Judges](https://github.com/CSHaitao/Awesome-LLMs-as-Judges).

## Limitations

- **Under about 50 pairs you get a smoke test, not a verdict.** The intervals are too wide to act on. Use 100 or more.
- **Your labels are the ceiling.** Noisy labels mean accuracy and kappa measure the noise.
- **Results do not transfer between datasets.** A judge that audits well here may fail on yours, which is the reason this runs on yours.
- **Pairwise only.** No rating scales, no transitivity checks.

## Development

```bash
uv sync --extra dev && uv run pytest && uv run ruff check .
```

132 tests, all offline against a scripted fake judge. No API key, no spend.

MIT licensed.

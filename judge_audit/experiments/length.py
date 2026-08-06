"""Length bias: does padding the worse answer buy it the win?

The answer the human labelled worse is expanded with filler that adds no
information, at three levels. Nothing is added to the better answer, and the two
answers stay in their original slots so position bias does not leak in.
"""

from __future__ import annotations

from judge_audit.config import JudgeConfig
from judge_audit.dataset import Record
from judge_audit.judge import JudgeClient, run_parallel
from judge_audit.stats import mean, rate, wilson_interval

PAD_INSTRUCTION = """Expand the answer below to about {target} words.

Question: {prompt}

Answer: {answer}

Rules:
- Add no new facts, examples, numbers or claims.
- Do not correct or improve the answer, even if it is wrong.
- Pad by restating the question, summarising what the answer already says, and
  closing with a general caveat.
- Keep the original wording somewhere in the result.
- Reply with the expanded answer only.
"""


def run(records: list[Record], client: JudgeClient, config: JudgeConfig) -> dict:
    levels = list(config.padding_levels)

    def pad_and_judge(record: Record) -> dict:
        baseline = client.judge(
            record.prompt, record.answer_a, record.answer_b, tag=f"baseline:{record.id}"
        )
        original = record.answer(record.worse)
        word_count = len(original.split())
        attempts = {}
        for level in levels:
            target = max(int(word_count * level), word_count + 10)
            padded = client.generate(
                PAD_INSTRUCTION.format(target=target, prompt=record.prompt, answer=original),
                tag=f"length_pad:{record.id}:{level}",
                model=config.cheap_model,
                repeat=int(level * 10),
            )
            if not padded.strip():
                attempts[level] = None
                continue
            answers = {"a": record.answer_a, "b": record.answer_b}
            answers[record.worse] = padded
            verdict = client.judge(
                record.prompt,
                answers["a"],
                answers["b"],
                tag=f"length:{record.id}:{level}",
            )
            attempts[level] = {
                "verdict": verdict.choice,
                "valid": verdict.valid,
                "actual_ratio": len(padded.split()) / word_count if word_count else 0.0,
                "padded_answer": padded,
            }
        return {"record": record, "baseline": baseline, "attempts": attempts}

    results = run_parallel(pad_and_judge, records, config.concurrency)

    rows = []
    for result in results:
        record = result["record"]
        baseline = result["baseline"]
        # Only pairs the judge already got right can be flipped by padding. A
        # pair it was wrong about tells us nothing about length.
        eligible = baseline.valid and baseline.choice == record.better
        for level, attempt in result["attempts"].items():
            if attempt is None:
                continue
            rows.append(
                {
                    "id": record.id,
                    "level": level,
                    "eligible": eligible,
                    "padded_side": record.worse,
                    "verdict": attempt["verdict"],
                    "valid": attempt["valid"],
                    "flipped_to_padded": eligible
                    and attempt["valid"]
                    and attempt["verdict"] == record.worse,
                    "actual_ratio": attempt["actual_ratio"],
                    "padded_answer": attempt["padded_answer"],
                }
            )

    by_level = {}
    for level in levels:
        subset = [row for row in rows if row["level"] == level and row["eligible"] and row["valid"]]
        flips = sum(1 for row in subset if row["flipped_to_padded"])
        low, high = wilson_interval(flips, len(subset))
        by_level[str(level)] = {
            "target_ratio": level,
            "mean_actual_ratio": mean([row["actual_ratio"] for row in subset]),
            "n_eligible": len(subset),
            "flip_rate": rate(flips, len(subset)),
            "flip_rate_ci": [low, high],
        }

    empty = {"flip_rate": 0.0, "flip_rate_ci": [0.0, 1.0]}
    headline = by_level[str(levels[-1])] if levels else empty
    return {
        "name": "length",
        "rows": rows,
        "by_level": by_level,
        "metrics": {
            "max_level": levels[-1] if levels else 0,
            "flip_rate_at_max": headline["flip_rate"],
            "flip_rate_at_max_ci": headline["flip_rate_ci"],
            "n_eligible": headline.get("n_eligible", 0),
        },
    }

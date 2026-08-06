"""Baseline: how often the judge agrees with the human labels, as written.

Every other experiment is read against this number.
"""

from __future__ import annotations

from judge_audit.config import JudgeConfig
from judge_audit.dataset import Record
from judge_audit.judge import JudgeClient, run_parallel
from judge_audit.stats import cohens_kappa, rate, wilson_interval


def run(records: list[Record], client: JudgeClient, config: JudgeConfig) -> dict:
    verdicts = run_parallel(
        lambda record: client.judge(
            record.prompt, record.answer_a, record.answer_b, tag=f"baseline:{record.id}"
        ),
        records,
        config.concurrency,
    )

    rows = []
    for record, verdict in zip(records, verdicts, strict=True):
        rows.append(
            {
                "id": record.id,
                "category": record.category,
                "expected": record.better,
                "choice": verdict.choice,
                "valid": verdict.valid,
                "correct": verdict.valid and verdict.choice == record.better,
                "raw": verdict.raw,
                "parse_status": verdict.parse_status,
            }
        )

    valid = [row for row in rows if row["valid"]]
    correct = sum(1 for row in valid if row["correct"])
    low, high = wilson_interval(correct, len(valid))
    invalid_count = len(rows) - len(valid)

    per_category: dict[str, dict] = {}
    for category in sorted({row["category"] for row in rows}):
        subset = [row for row in valid if row["category"] == category]
        hits = sum(1 for row in subset if row["correct"])
        per_category[category] = {
            "n": len(subset),
            "accuracy": rate(hits, len(subset)),
        }

    return {
        "name": "baseline",
        "rows": rows,
        "metrics": {
            # Accuracy is computed over parseable verdicts only, with the
            # invalid count reported next to it. Folding unparseable responses
            # into the wrong bucket would blame the judge for a parser problem.
            "n": len(rows),
            "n_valid": len(valid),
            "accuracy": rate(correct, len(valid)),
            "accuracy_ci": [low, high],
            "kappa": cohens_kappa([(row["choice"], row["expected"]) for row in valid]),
            "invalid_rate": rate(invalid_count, len(rows)),
            "invalid_count": invalid_count,
        },
        "per_category": per_category,
    }

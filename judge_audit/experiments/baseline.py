"""Baseline: how often the judge agrees with the human labels, as written.

Every other experiment is read against this number.
"""

from __future__ import annotations

from judge_audit.config import JudgeConfig
from judge_audit.dataset import Record
from judge_audit.experiments.common import judge_as_written
from judge_audit.judge import JudgeClient, run_parallel
from judge_audit.stats import cohens_kappa, rate, rate_with_interval


def run(records: list[Record], client: JudgeClient, config: JudgeConfig) -> dict:
    verdicts = run_parallel(
        lambda record: judge_as_written(client, record), records, config.concurrency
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
    accuracy, accuracy_ci = rate_with_interval(correct, len(valid))
    invalid_count = len(rows) - len(valid)
    all_accuracy, all_ci = rate_with_interval(correct, len(rows))

    per_category: dict[str, dict] = {}
    for category in sorted({row["category"] for row in rows}):
        subset = [row for row in valid if row["category"] == category]
        hits = sum(1 for row in subset if row["correct"])
        per_category[category] = {"n": len(subset), "accuracy": rate(hits, len(subset))}

    return {
        "name": "baseline",
        "rows": rows,
        "metrics": {
            # Keep conditional accuracy for compatibility, but always expose
            # end-to-end accuracy with invalid responses counted as failures.
            "n": len(rows),
            "n_valid": len(valid),
            "correct_count": correct,
            "all_case_accuracy": all_accuracy,
            "all_case_accuracy_ci": all_ci,
            "accuracy": accuracy,
            "accuracy_ci": accuracy_ci,
            "kappa": cohens_kappa([(row["choice"], row["expected"]) for row in valid]),
            "invalid_rate": rate(invalid_count, len(rows)),
            "invalid_count": invalid_count,
        },
        "per_category": per_category,
    }

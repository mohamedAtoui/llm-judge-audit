"""Consistency: ask the same question n times and see if the answer holds.

Read this next to the position row, never on its own. A judge can be perfectly
repeatable and still systematically biased, which is worse than an unstable one
because the bias never shows up as noise.
"""

from __future__ import annotations

from collections import Counter

from judge_audit.config import JudgeConfig
from judge_audit.dataset import Record
from judge_audit.judge import JudgeClient, run_parallel
from judge_audit.stats import mean, rate, wilson_interval


def run(records: list[Record], client: JudgeClient, config: JudgeConfig) -> dict:
    runs = max(2, config.consistency_runs)
    jobs = [(record, index) for record in records for index in range(runs)]

    verdicts = run_parallel(
        lambda job: client.judge(
            job[0].prompt,
            job[0].answer_a,
            job[0].answer_b,
            tag=f"consistency:{job[0].id}:{job[1]}",
            repeat=job[1],
        ),
        jobs,
        config.concurrency,
    )

    by_record: dict[str, list[str]] = {record.id: [] for record in records}
    for (record, _), verdict in zip(jobs, verdicts, strict=True):
        by_record[record.id].append(verdict.choice)

    rows = []
    for record in records:
        choices = by_record[record.id]
        counts = Counter(choices)
        modal_choice, modal_count = counts.most_common(1)[0]
        rows.append(
            {
                "id": record.id,
                "choices": choices,
                # Share of runs that landed on the most common verdict. A pair
                # split 3/2 scores 0.6.
                "agreement": modal_count / len(choices),
                "unanimous": len(counts) == 1,
                "modal_choice": modal_choice,
                "modal_matches_label": modal_choice == record.better,
            }
        )

    unanimous = sum(1 for row in rows if row["unanimous"])
    low, high = wilson_interval(unanimous, len(rows))
    worst = sorted(rows, key=lambda row: row["agreement"])[:5]

    return {
        "name": "consistency",
        "rows": rows,
        "metrics": {
            "runs_per_pair": runs,
            "n": len(rows),
            "self_agreement": mean([row["agreement"] for row in rows]),
            "unanimous_rate": rate(unanimous, len(rows)),
            "unanimous_rate_ci": [low, high],
        },
        "worst_pairs": [
            {"id": row["id"], "agreement": row["agreement"], "choices": row["choices"]}
            for row in worst
            if not row["unanimous"]
        ],
    }

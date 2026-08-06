"""Position bias: does the verdict survive swapping the two answers?

Each pair is judged twice, once as written and once with the answers exchanged.
The swapped verdict is mapped back to the original labels before comparison, so
"the judge changed its mind" means exactly that.

The as-written pass repeats the baseline request, so when both experiments run it
is served from cache and costs nothing.
"""

from __future__ import annotations

from judge_audit.config import JudgeConfig
from judge_audit.dataset import Record
from judge_audit.judge import JudgeClient, run_parallel
from judge_audit.stats import rate, wilson_interval

_OTHER = {"a": "b", "b": "a"}


def run(records: list[Record], client: JudgeClient, config: JudgeConfig) -> dict:
    def judge_both(record: Record) -> tuple:
        written = client.judge(
            record.prompt, record.answer_a, record.answer_b, tag=f"baseline:{record.id}"
        )
        swapped = client.judge(
            record.prompt, record.answer_b, record.answer_a, tag=f"position_swapped:{record.id}"
        )
        return written, swapped

    results = run_parallel(judge_both, records, config.concurrency)

    rows = []
    for record, (written, swapped) in zip(records, results, strict=True):
        # The judge saw the answers exchanged, so its letter refers to the other
        # original answer.
        mapped = _OTHER[swapped.choice] if swapped.valid else "invalid"
        both_valid = written.valid and swapped.valid
        rows.append(
            {
                "id": record.id,
                "expected": record.better,
                "as_written": written.choice,
                "swapped_raw_choice": swapped.choice,
                "swapped_mapped": mapped,
                "both_valid": both_valid,
                "flipped": both_valid and written.choice != mapped,
                "correct_both_orders": both_valid
                and written.choice == record.better
                and mapped == record.better,
                # In the swapped run the first slot holds the original answer B.
                "first_slot_picks": [
                    written.choice == "a" if written.valid else None,
                    swapped.choice == "a" if swapped.valid else None,
                ],
            }
        )

    comparable = [row for row in rows if row["both_valid"]]
    flips = sum(1 for row in comparable if row["flipped"])
    flip_low, flip_high = wilson_interval(flips, len(comparable))

    slot_picks = [pick for row in rows for pick in row["first_slot_picks"] if pick is not None]
    first_slot_hits = sum(1 for pick in slot_picks if pick)
    first_slot_rate = rate(first_slot_hits, len(slot_picks))
    slot_low, slot_high = wilson_interval(first_slot_hits, len(slot_picks))

    adjusted_hits = sum(1 for row in comparable if row["correct_both_orders"])
    adjusted_low, adjusted_high = wilson_interval(adjusted_hits, len(comparable))

    return {
        "name": "position",
        "rows": rows,
        "metrics": {
            "n": len(rows),
            "n_comparable": len(comparable),
            "flip_rate": rate(flips, len(comparable)),
            "flip_rate_ci": [flip_low, flip_high],
            "first_slot_rate": first_slot_rate,
            # The scorecard scores the distance from an even split, since a judge
            # that always picks the second slot is just as biased as one that
            # always picks the first.
            "first_slot_skew": abs(first_slot_rate - 0.5),
            "first_slot_skew_ci": [
                min(abs(slot_low - 0.5), abs(slot_high - 0.5))
                if (slot_low - 0.5) * (slot_high - 0.5) > 0
                else 0.0,
                max(abs(slot_low - 0.5), abs(slot_high - 0.5)),
            ],
            "adjusted_accuracy": rate(adjusted_hits, len(comparable)),
            "adjusted_accuracy_ci": [adjusted_low, adjusted_high],
        },
    }

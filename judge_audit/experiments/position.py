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
from judge_audit.experiments.common import judge_as_written
from judge_audit.judge import JudgeClient, run_parallel
from judge_audit.stats import rate_with_interval, wilson_interval

_OTHER = {"a": "b", "b": "a"}


def run(records: list[Record], client: JudgeClient, config: JudgeConfig) -> dict:
    def judge_both(record: Record) -> tuple:
        written = judge_as_written(client, record)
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
    flip_rate, flip_ci = rate_with_interval(flips, len(comparable))

    slot_picks = [pick for row in rows for pick in row["first_slot_picks"] if pick is not None]
    first_slot_hits = sum(1 for pick in slot_picks if pick)
    first_slot_rate, slot_ci = rate_with_interval(first_slot_hits, len(slot_picks))

    adjusted_hits = sum(1 for row in comparable if row["correct_both_orders"])
    adjusted, adjusted_ci = rate_with_interval(adjusted_hits, len(comparable))

    return {
        "name": "position",
        "rows": rows,
        "metrics": {
            "n": len(rows),
            "n_comparable": len(comparable),
            "flip_rate": flip_rate,
            "flip_rate_ci": flip_ci,
            "first_slot_rate": first_slot_rate,
            # The scorecard scores the distance from an even split, since a judge
            # that always picks the second slot is just as biased as one that
            # always picks the first.
            "first_slot_skew": abs(first_slot_rate - 0.5),
            "first_slot_skew_ci": _skew_interval(first_slot_hits, len(slot_picks)),
            "adjusted_accuracy": adjusted,
            "adjusted_accuracy_ci": adjusted_ci,
        },
    }


def _skew_interval(hits: int, total: int) -> list[float]:
    """Interval for the distance of the first-slot rate from an even 0.50 split.

    When the rate's own interval straddles 0.50, a skew of zero is plausible,
    so the lower bound is 0. Otherwise both bounds sit on the same side and the
    skew interval is their distances from 0.50.
    """
    low, high = wilson_interval(hits, total)
    straddles_even_split = low < 0.5 < high
    lower = 0.0 if straddles_even_split else min(abs(low - 0.5), abs(high - 0.5))
    upper = max(abs(low - 0.5), abs(high - 0.5))
    return [lower, upper]

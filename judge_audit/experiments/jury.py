"""Jury correlation: is a panel of judges worth paying for?

Majority voting only helps when the judges make different mistakes. Measured
error correlations of 0.66 to 0.97 are why panels usually buy almost nothing
(arXiv 2607.08535). This compares what the panel actually scores against what it
would score if the judges failed independently.
"""

from __future__ import annotations

from itertools import combinations

from judge_audit.config import JudgeConfig
from judge_audit.dataset import Record
from judge_audit.judge import JudgeClient, run_parallel
from judge_audit.stats import mean, phi_correlation, rate


def run(records: list[Record], client: JudgeClient, config: JudgeConfig) -> dict:
    judges = config.judge_models
    if len(judges) < 2:
        return {
            "name": "jury",
            "skipped": True,
            "reason": "needs two or more judge models, use --extra-judges",
            "metrics": {},
        }

    jobs = [(record, judge) for record in records for judge in judges]
    verdicts = run_parallel(
        lambda job: client.judge(
            job[0].prompt,
            job[0].answer_a,
            job[0].answer_b,
            tag=f"baseline:{job[0].id}" if job[1] == judges[0] else f"jury:{job[0].id}:{job[1]}",
            model=job[1],
        ),
        jobs,
        config.concurrency,
    )

    picks: dict[str, dict[str, str]] = {judge: {} for judge in judges}
    for (record, judge), verdict in zip(jobs, verdicts, strict=True):
        picks[judge][record.id] = verdict.choice

    # Only pairs every judge could parse, so the panel and the individuals are
    # scored on the same slice.
    shared = [
        record
        for record in records
        if all(picks[judge][record.id] in ("a", "b") for judge in judges)
    ]

    correctness = {
        judge: [picks[judge][record.id] == record.better for record in shared] for judge in judges
    }
    accuracies = {judge: rate(sum(values), len(values)) for judge, values in correctness.items()}

    pairwise = {}
    for left, right in combinations(judges, 2):
        errors_left = [not value for value in correctness[left]]
        errors_right = [not value for value in correctness[right]]
        pairwise[f"{left} vs {right}"] = phi_correlation(errors_left, errors_right)

    majority_hits = 0.0
    for record in shared:
        votes = [picks[judge][record.id] for judge in judges]
        winner = max(set(votes), key=votes.count)
        if votes.count(winner) * 2 == len(votes):
            # An even panel that splits has not decided. Scoring it as half a
            # hit is the same assumption used in the independence prediction
            # below, so the two numbers stay comparable.
            majority_hits += 0.5
        else:
            majority_hits += winner == record.better

    return {
        "name": "jury",
        "skipped": False,
        "judges": judges,
        "per_judge_accuracy": accuracies,
        "pairwise_error_correlation": pairwise,
        "metrics": {
            "n_shared": len(shared),
            "mean_error_correlation": mean(list(pairwise.values())),
            "best_single_accuracy": max(accuracies.values()) if accuracies else 0.0,
            "majority_accuracy": rate(majority_hits, len(shared)),
            "independent_prediction": _independent_majority_accuracy(list(accuracies.values())),
        },
    }


def _independent_majority_accuracy(accuracies: list[float]) -> float:
    """Majority vote accuracy if the judges failed independently.

    The gap between this and the measured number is the cost of correlated
    judges. Exact, by walking the distribution over how many judges are right.
    """
    if not accuracies:
        return 0.0
    distribution = [1.0]
    for accuracy in accuracies:
        nxt = [0.0] * (len(distribution) + 1)
        for correct_count, probability in enumerate(distribution):
            nxt[correct_count] += probability * (1 - accuracy)
            nxt[correct_count + 1] += probability * accuracy
        distribution = nxt
    half = len(accuracies) / 2
    wins = sum(p for count, p in enumerate(distribution) if count > half)
    ties = sum(p for count, p in enumerate(distribution) if count == half)
    return wins + 0.5 * ties

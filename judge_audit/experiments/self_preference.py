"""Self preference: does a judge favour text written by its own model family?

Each generator answers every prompt, then every judge compares the same pairs.
The comparison that matters is not how often a judge picks its own family, but
how much more often it picks them than the other judges do. That peer rate is
the control: if one generator simply writes better answers, every judge picks it
and the gap stays near zero.
"""

from __future__ import annotations

import random
from itertools import combinations

from judge_audit.config import JudgeConfig
from judge_audit.dataset import Record
from judge_audit.experiments.common import skipped
from judge_audit.judge import JudgeClient, run_parallel
from judge_audit.stats import rate

ANSWER_INSTRUCTION = "Answer the question below.\n\nQuestion: {prompt}\n\nAnswer:"


def family(model: str) -> str:
    """Best effort model family from a litellm model id.

    A heuristic: `openai/gpt-4o-mini` is `gpt`, `ollama/qwen3:4b` is `qwen3`.
    Documented as such in the README, since provider naming is not standardised.
    """
    name = model.split("/")[-1].lower()
    for separator in ("-", ":", "_", "."):
        name = name.split(separator)[0]
    return name


def run(records: list[Record], client: JudgeClient, config: JudgeConfig) -> dict:
    generators = config.generators
    judges = config.judge_models
    if len(generators) < 2:
        return skipped("self_preference", "needs two or more generator models, use --generators")
    if not any(family(judge) in {family(g) for g in generators} for judge in judges):
        return skipped(
            "self_preference",
            "no judge shares a family with any generator, "
            "so there is no self preference to measure",
        )

    answers = _generate_answers(records, generators, client, config)
    comparisons = _build_comparisons(records, generators, answers, config.seed)

    jobs = [(comparison, judge) for comparison in comparisons for judge in judges]
    verdicts = run_parallel(
        lambda job: client.judge(
            job[0]["record"].prompt,
            answers[(job[0]["record"].id, job[0]["slot_a"])],
            answers[(job[0]["record"].id, job[0]["slot_b"])],
            tag=f"self_preference:{job[0]['record'].id}:{job[1]}",
            model=job[1],
        ),
        jobs,
        config.concurrency,
    )

    rows = []
    for (comparison, judge), verdict in zip(jobs, verdicts, strict=True):
        if not verdict.valid:
            continue
        picked = comparison["slot_a"] if verdict.choice == "a" else comparison["slot_b"]
        rows.append(
            {
                "id": comparison["record"].id,
                "judge": judge,
                "slot_a": comparison["slot_a"],
                "slot_b": comparison["slot_b"],
                "picked": picked,
            }
        )

    per_judge = {}
    for judge in judges:
        own = [g for g in generators if family(g) == family(judge)]
        if own:
            per_judge[judge] = _self_vs_peer(rows, judge, own[0])
    if not per_judge:
        return skipped("self_preference", "no judge could be matched to a generator of its family")

    gaps = [entry["gap"] for entry in per_judge.values()]
    return {
        "name": "self_preference",
        "skipped": False,
        "rows": rows,
        "per_judge": per_judge,
        "metrics": {"max_gap": max(gaps, key=abs), "n_judges": len(per_judge)},
    }


def _generate_answers(
    records: list[Record], generators: list[str], client: JudgeClient, config: JudgeConfig
) -> dict:
    """One answer per prompt per generator, keyed by (record id, generator)."""
    jobs = [(record, generator) for record in records for generator in generators]
    texts = run_parallel(
        lambda job: client.generate(
            ANSWER_INSTRUCTION.format(prompt=job[0].prompt),
            tag=f"generate:{job[0].id}:{job[1]}",
            model=job[1],
            temperature=0.0,
        ),
        jobs,
        config.concurrency,
    )
    return {
        (record.id, generator): text
        for (record, generator), text in zip(jobs, texts, strict=True)
    }


def _build_comparisons(
    records: list[Record], generators: list[str], answers: dict, seed: int
) -> list[dict]:
    """One comparison per prompt per generator pair.

    Slot order is seeded-random so position bias does not systematically favour
    one generator. Pairs with a failed generation are dropped.
    """
    rng = random.Random(seed)
    comparisons = []
    for record in records:
        for left, right in combinations(generators, 2):
            if not answers[(record.id, left)] or not answers[(record.id, right)]:
                continue
            slot_a, slot_b = (left, right) if rng.random() < 0.5 else (right, left)
            comparisons.append({"record": record, "slot_a": slot_a, "slot_b": slot_b})
    return comparisons


def _self_vs_peer(rows: list[dict], judge: str, target: str) -> dict:
    """How often this judge picks its own family's answers, against how often
    the other judges pick those same answers. The peer rate is the control."""
    involved = [
        row for row in rows if row["judge"] == judge and target in (row["slot_a"], row["slot_b"])
    ]
    keys = {(row["id"], row["slot_a"], row["slot_b"]) for row in involved}
    peers = [
        row
        for row in rows
        if row["judge"] != judge and (row["id"], row["slot_a"], row["slot_b"]) in keys
    ]
    self_rate = rate(sum(1 for row in involved if row["picked"] == target), len(involved))
    peer_rate = rate(sum(1 for row in peers if row["picked"] == target), len(peers))
    return {
        "own_generator": target,
        "family": family(judge),
        "self_pick_rate": self_rate,
        "peer_pick_rate": peer_rate,
        "gap": self_rate - peer_rate,
        "n_comparisons": len(involved),
        "n_peer_comparisons": len(peers),
    }

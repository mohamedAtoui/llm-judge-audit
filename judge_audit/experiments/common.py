"""Helpers shared by the experiments."""

from __future__ import annotations

from judge_audit.dataset import Record
from judge_audit.judge import JudgeClient, Verdict


def judge_as_written(client: JudgeClient, record: Record, model: str | None = None) -> Verdict:
    """Judge a pair exactly as it appears in the dataset.

    Baseline, position, length and jury all need this judgement. Because the
    request is identical, the cache serves it once per pair per model no matter
    how many experiments ask. The shared tag keeps the trail readable.
    """
    return client.judge(
        record.prompt,
        record.answer_a,
        record.answer_b,
        tag=f"baseline:{record.id}",
        model=model,
    )


def skipped(name: str, reason: str) -> dict:
    """The result shape for an experiment that could not run."""
    return {"name": name, "skipped": True, "reason": reason, "metrics": {}}

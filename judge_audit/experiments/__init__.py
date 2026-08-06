"""The experiments. Each one is a function `run(records, client, config) -> dict`."""

from judge_audit.experiments import (
    baseline,
    consistency,
    jury,
    length,
    position,
    self_preference,
)

REGISTRY = {
    "baseline": baseline.run,
    "position": position.run,
    "length": length.run,
    "self_preference": self_preference.run,
    "consistency": consistency.run,
    "jury": jury.run,
}

__all__ = ["REGISTRY"]

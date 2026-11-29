"""Running an audit and holding its result.

This is the whole public surface of the library: `run_audit` takes records and a
config, returns an `AuditResult` that can print itself, save itself, or be read
as a plain dict.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from judge_audit.config import ALL_EXPERIMENTS, JudgeConfig
from judge_audit.dataset import Record, dataset_hash
from judge_audit.experiments import REGISTRY
from judge_audit.judge import JudgeClient

# Rough token counts for the dry run estimate. Judge replies are one letter by
# design; padding replies are the only long ones.
_CHARS_PER_TOKEN = 4
_JUDGE_REPLY_TOKENS = 4


@dataclass
class AuditResult:
    """Everything a run produced, ready to render or serialise."""

    config: dict[str, Any]
    dataset: dict[str, Any]
    experiments: dict[str, Any]
    usage: dict[str, Any]
    trail: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config,
            "dataset": self.dataset,
            "experiments": self.experiments,
            "usage": self.usage,
            "trail": self.trail,
        }

    def scorecard(self) -> list[dict[str, Any]]:
        from judge_audit.report import build_scorecard

        return build_scorecard(self.experiments)

    def save(self, directory: str | Path = ".") -> dict[str, Path]:
        """Write results.json, scorecard.md and chart.png."""
        from judge_audit.chart import write_chart
        from judge_audit.report import write_markdown

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        results_path = directory / "results.json"
        results_path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
        )
        markdown_path = write_markdown(self, directory / "scorecard.md")
        chart_path = write_chart(self.experiments, directory / "chart.png")
        paths = {"results": results_path, "scorecard": markdown_path}
        if chart_path is not None:
            paths["chart"] = chart_path
        return paths

    @classmethod
    def load(cls, path: str | Path) -> AuditResult:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            config=data.get("config", {}),
            dataset=data.get("dataset", {}),
            experiments=data.get("experiments", {}),
            usage=data.get("usage", {}),
            trail=data.get("trail", []),
        )


def run_audit(
    records: list[Record],
    config: JudgeConfig,
    experiments: list[str] | None = None,
    complete: Callable[..., dict] | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> AuditResult:
    """Run the named experiments and return the result.

    `complete` swaps the transport, which is how the test suite runs offline.
    """
    names = _resolve(experiments)
    client = JudgeClient(config, complete=complete)

    results: dict[str, Any] = {}
    for name in names:
        if on_progress:
            on_progress(name)
        results[name] = REGISTRY[name](records, client, config)

    return AuditResult(
        config=_config_summary(config, names),
        dataset={
            "n_records": len(records),
            "hash": dataset_hash(records),
            "revision": config.dataset_revision,
            "selected_ids": [record.id for record in records],
            "record_sha256": {
                record.id: hashlib.sha256(record.model_dump_json().encode()).hexdigest()
                for record in records
            },
        },
        experiments=results,
        usage=asdict(client.usage),
        trail=client.trail,
    )


def estimate(
    records: list[Record], config: JudgeConfig, experiments: list[str] | None = None
) -> dict[str, Any]:
    """Count the calls a run would make and guess what they cost.

    Deliberately an over-estimate on cost: it assumes nothing is cached.
    """
    from judge_audit.judge import price

    names = _resolve(experiments)
    per_experiment = _call_counts(names, config, len(records))
    calls = sum(per_experiment.values())

    prompt_chars = sum(
        len(config.prompt_template) + len(r.prompt) + len(r.answer_a) + len(r.answer_b)
        for r in records
    )
    average_prompt_tokens = (prompt_chars / len(records) / _CHARS_PER_TOKEN) if records else 0
    cost = price(
        config.judge_model,
        int(average_prompt_tokens * calls),
        int(_JUDGE_REPLY_TOKENS * calls),
    )
    return {
        "experiments": names,
        "calls_by_experiment": per_experiment,
        "total_calls": calls,
        "estimated_prompt_tokens": int(average_prompt_tokens * calls),
        "estimated_cost": cost,
        "priced": cost > 0,
    }


def _call_counts(names: list[str], config: JudgeConfig, n: int) -> dict[str, int]:
    """Model calls per experiment for n records.

    Mirrors the cache sharing in the experiment modules: the as-written pass is
    paid once, so position, length and jury cost less when baseline also runs.
    """
    generators = len(config.generators)
    judges = len(config.judge_models)
    with_baseline = "baseline" in names

    counts: dict[str, int] = {}
    if with_baseline:
        counts["baseline"] = n
    if "position" in names:
        counts["position"] = n * (1 if with_baseline else 2)
    if "length" in names:
        # One padding call and one judge call per record per level.
        counts["length"] = n * len(config.padding_levels) * 2 + (0 if with_baseline else n)
    if "consistency" in names:
        counts["consistency"] = n * max(2, config.consistency_runs)
    if "self_preference" in names and generators >= 2:
        pairs = generators * (generators - 1) // 2
        counts["self_preference"] = n * generators + n * pairs * judges
    if "jury" in names and judges >= 2:
        counts["jury"] = n * (judges - (1 if with_baseline else 0))
    return counts


def _resolve(experiments: list[str] | None) -> list[str]:
    if not experiments:
        return list(ALL_EXPERIMENTS)
    unknown = [name for name in experiments if name not in REGISTRY]
    if unknown:
        raise ValueError(
            f"unknown experiment(s): {', '.join(unknown)}. Available: {', '.join(ALL_EXPERIMENTS)}"
        )
    # Keep the canonical order so downstream reports are stable.
    return [name for name in ALL_EXPERIMENTS if name in experiments]


def _config_summary(config: JudgeConfig, names: list[str]) -> dict[str, Any]:
    return {
        "judge_model": config.judge_model,
        "model_revision": config.model_revision,
        "prompt_sha256": hashlib.sha256(config.prompt_template.encode()).hexdigest(),
        "extra_judges": config.extra_judges,
        "generators": config.generators,
        "padding_model": config.padding_model,
        "temperature": config.temperature,
        "seed": config.seed,
        "consistency_runs": config.consistency_runs,
        "padding_levels": list(config.padding_levels),
        "experiments": names,
        "prompt_path": config.prompt_path,
        "prompt_template": config.prompt_template,
    }

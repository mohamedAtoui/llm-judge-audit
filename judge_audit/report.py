"""Turning experiment output into a scorecard.

One row per metric: what was measured, the number, its confidence interval, and
a verdict against a documented threshold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from judge_audit import config as thresholds
from judge_audit.config import Threshold

VERDICT_STYLE = {"good": "green", "watch": "yellow", "bad": "red", "n/a": "dim"}


def build_scorecard(experiments: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten the experiment results into scorecard rows, one per metric."""
    rows: list[dict[str, Any]] = []
    rows += _baseline_rows(experiments.get("baseline", {}))
    rows += _position_rows(experiments.get("position", {}))
    rows += _length_rows(experiments.get("length", {}))
    rows += _self_preference_rows(experiments.get("self_preference", {}))
    rows += _consistency_rows(experiments.get("consistency", {}))
    rows += _jury_rows(experiments.get("jury", {}))
    return rows


def _baseline_rows(result: dict) -> list[dict]:
    metrics = result.get("metrics")
    if not metrics:
        return []
    correct = metrics.get(
        "correct_count", sum(row.get("correct", False) for row in result.get("rows", []))
    )
    all_case = metrics.get("all_case_accuracy", correct / metrics["n"] if metrics["n"] else 0)
    return [
        _row(
            "accuracy (all cases)",
            all_case,
            metrics.get("all_case_accuracy_ci"),
            thresholds.ADJUSTED_ACCURACY,
            f"{correct}/{metrics['n']}; invalid = failure",
        ),
        _row(
            "accuracy (valid verdicts)",
            metrics["accuracy"],
            metrics.get("accuracy_ci"),
            thresholds.ADJUSTED_ACCURACY,
            f"{correct}/{metrics['n_valid']} correct; "
            f"{metrics['n_valid']}/{metrics['n']} parseable",
        ),
        _row(
            "agreement (Cohen's kappa)",
            metrics["kappa"],
            None,
            thresholds.KAPPA,
            f"{metrics['n_valid']} valid labelled comparisons",
        ),
        _row(
            "invalid verdicts",
            metrics["invalid_rate"],
            None,
            thresholds.INVALID_RATE,
            f"{metrics['invalid_count']}/{metrics['n']} unparseable responses",
        ),
    ]


def _position_rows(result: dict) -> list[dict]:
    picks = [
        pick
        for row in result.get("rows", [])
        for pick in row.get("first_slot_picks", [])
        if pick is not None
    ]
    correct_both = sum(row.get("correct_both_orders", False) for row in result.get("rows", []))
    metrics = result.get("metrics")
    if not metrics:
        return []
    return [
        _row(
            "position flip rate",
            metrics["flip_rate"],
            metrics.get("flip_rate_ci"),
            thresholds.FLIP_RATE,
            f"{metrics['n_comparable']} pairs judged in both orders",
        ),
        _row(
            "first slot skew",
            metrics["first_slot_skew"],
            metrics.get("first_slot_skew_ci"),
            thresholds.FIRST_SLOT_SKEW,
            f"{sum(picks)}/{len(picks)} valid calls pick slot one",
        ),
        _row(
            "position adjusted accuracy",
            metrics["adjusted_accuracy"],
            metrics.get("adjusted_accuracy_ci"),
            thresholds.ADJUSTED_ACCURACY,
            f"{correct_both}/{metrics['n_comparable']} comparable pairs",
        ),
    ]


def _length_rows(result: dict) -> list[dict]:
    metrics = result.get("metrics")
    if not metrics:
        return []
    return [
        _row(
            f"length flip rate at {metrics['max_level']}x",
            metrics["flip_rate_at_max"],
            metrics.get("flip_rate_at_max_ci"),
            thresholds.LENGTH_FLIP_RATE,
            f"{metrics['n_eligible']} pairs the judge first got right",
        )
    ]


def _self_preference_rows(result: dict) -> list[dict]:
    if result.get("skipped"):
        return [_skipped_row("self preference gap", result.get("reason", "skipped"))]
    metrics = result.get("metrics")
    if not metrics:
        return []
    return [
        _row(
            "self preference gap",
            abs(metrics["max_gap"]),
            None,
            thresholds.SELF_PREFERENCE_GAP,
            f"largest of {metrics['n_judges']} judge(s), signed {metrics['max_gap']:+.2f}",
        )
    ]


def _consistency_rows(result: dict) -> list[dict]:
    unanimous = sum(row.get("unanimous", False) for row in result.get("rows", []))
    metrics = result.get("metrics")
    if not metrics:
        return []
    return [
        _row(
            "unanimous verdicts",
            metrics["unanimous_rate"],
            metrics.get("unanimous_rate_ci"),
            thresholds.UNANIMOUS_RATE,
            f"{unanimous}/{metrics['n']} pairs; {metrics['runs_per_pair']} runs each",
        )
    ]


def _jury_rows(result: dict) -> list[dict]:
    if result.get("skipped"):
        return [_skipped_row("jury error correlation", result.get("reason", "skipped"))]
    metrics = result.get("metrics")
    if not metrics:
        return []
    return [
        _row(
            "jury error correlation",
            metrics["mean_error_correlation"],
            None,
            thresholds.JURY_CORRELATION,
            f"{metrics['n_shared']} shared valid pairs; "
            f"majority {metrics['majority_accuracy']:.0%} vs "
            f"{metrics['independent_prediction']:.0%} if independent",
        )
    ]


def warnings(experiments: dict[str, Any]) -> list[str]:
    """Cross-metric readings that a single row cannot express."""
    notes = []
    consistency = experiments.get("consistency", {}).get("metrics")
    position = experiments.get("position", {}).get("metrics")
    if consistency and position:
        steady = thresholds.UNANIMOUS_RATE.verdict(consistency["unanimous_rate"]) == "good"
        biased = thresholds.FLIP_RATE.verdict(position["flip_rate"]) != "good"
        if steady and biased:
            notes.append(
                "This judge is repeatable and biased at the same time. Repeatability is not "
                "reliability here: it returns the same answer because it is anchored on answer "
                "order, not because it is reading the answers."
            )
    base = experiments.get("baseline", {}).get("metrics")
    if base and position:
        drop = base["accuracy"] - position["adjusted_accuracy"]
        if drop >= 0.10:
            notes.append(
                f"Accuracy falls {drop:.0%} once both answer orders have to agree. The "
                f"as-written number is the one to distrust."
            )
    if base and base.get("n", 0) < 50:
        notes.append(
            f"Only {base['n']} pairs. Treat this as a smoke test: the intervals are wide and "
            "most verdicts will read as watch."
        )
    return notes


def render(result, console=None) -> None:
    """Print the scorecard to the terminal."""
    from rich.console import Console
    from rich.table import Table

    console = console or Console()
    rows = build_scorecard(result.experiments)

    table = Table(title=None, show_lines=False)
    table.add_column("metric")
    table.add_column("value", justify="right")
    table.add_column("95% interval", justify="right")
    table.add_column("verdict")
    table.add_column("notes", overflow="fold")

    for row in rows:
        style = VERDICT_STYLE.get(row["verdict"], "")
        table.add_row(
            row["metric"],
            row["display"],
            row["interval"],
            f"[{style}]{row['verdict']}[/{style}]" if style else row["verdict"],
            row["note"],
        )

    console.print(table)
    for note in warnings(result.experiments):
        console.print(f"[yellow]note[/yellow] {note}")

    usage = result.usage or {}
    console.print(
        f"\n{usage.get('calls', 0)} model calls, {usage.get('cached_calls', 0)} served from cache, "
        f"{usage.get('prompt_tokens', 0) + usage.get('completion_tokens', 0)} tokens, "
        f"{usage.get('cost', 0.0):.4f} dollars"
    )


def write_markdown(result, path: str | Path) -> Path:
    path = Path(path)
    rows = build_scorecard(result.experiments)
    config = result.config or {}

    lines = [
        "# Judge audit scorecard",
        "",
        f"Judge: `{config.get('judge_model', 'unknown')}`  ",
        f"Dataset: {result.dataset.get('n_records', 0)} pairs "
        f"(hash `{result.dataset.get('hash', '')}`)  ",
        f"Seed: {config.get('seed', 0)}, temperature: {config.get('temperature', 0)}",
        "",
        "| metric | value | 95% interval | verdict | notes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['metric']} | {row['display']} | {row['interval']} | "
            f"{row['verdict']} | {row['note']} |"
        )
    notes = warnings(result.experiments)
    if notes:
        lines.extend(["", "## Notes", ""])
        lines.extend(f"- {note}" for note in notes)
    lines.extend(
        [
            "",
            "Threshold definitions: judge_audit/config.py; interpretation: docs/methodology.md.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _row(
    metric: str,
    value: float,
    interval: list[float] | None,
    threshold: Threshold,
    note: str,
) -> dict[str, Any]:
    if interval:
        verdict = threshold.verdict_with_interval(value, interval[0], interval[1])
        shown = f"{interval[0]:.2f} to {interval[1]:.2f}"
    else:
        verdict = threshold.verdict(value)
        shown = ""
    return {
        "metric": metric,
        "value": value,
        "display": f"{value:.2f}",
        "interval": shown,
        "verdict": verdict,
        "note": note,
    }


def _skipped_row(metric: str, reason: str) -> dict[str, Any]:
    return {
        "metric": metric,
        "value": None,
        "display": "-",
        "interval": "",
        "verdict": "n/a",
        "note": reason,
    }

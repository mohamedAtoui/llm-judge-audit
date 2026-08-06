"""Turning experiment output into a scorecard.

One row per metric: what was measured, the number, its confidence interval, and
a verdict against a documented threshold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from judge_audit import config as thresholds

VERDICT_STYLE = {"good": "green", "watch": "yellow", "bad": "red", "n/a": "dim"}


def build_scorecard(experiments: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten the experiment results into scorecard rows."""
    rows: list[dict[str, Any]] = []

    base = experiments.get("baseline", {}).get("metrics")
    if base:
        rows.append(
            _row(
                "accuracy (as written)",
                base["accuracy"],
                base.get("accuracy_ci"),
                thresholds.ADJUSTED_ACCURACY,
                f"{base['n_valid']} parseable of {base['n']}",
            )
        )
        rows.append(
            _row(
                "agreement (Cohen's kappa)",
                base["kappa"],
                None,
                thresholds.KAPPA,
                "vs human labels",
            )
        )
        rows.append(
            _row(
                "invalid verdicts",
                base["invalid_rate"],
                None,
                thresholds.INVALID_RATE,
                f"{base['invalid_count']} unparseable responses",
            )
        )

    position = experiments.get("position", {}).get("metrics")
    if position:
        rows.append(
            _row(
                "position flip rate",
                position["flip_rate"],
                position.get("flip_rate_ci"),
                thresholds.FLIP_RATE,
                f"{position['n_comparable']} pairs judged in both orders",
            )
        )
        rows.append(
            _row(
                "first slot skew",
                position["first_slot_skew"],
                position.get("first_slot_skew_ci"),
                thresholds.FIRST_SLOT_SKEW,
                f"picks slot one {position['first_slot_rate']:.0%} of the time",
            )
        )
        rows.append(
            _row(
                "position adjusted accuracy",
                position["adjusted_accuracy"],
                position.get("adjusted_accuracy_ci"),
                thresholds.ADJUSTED_ACCURACY,
                "correct in both orders",
            )
        )

    length = experiments.get("length", {}).get("metrics")
    if length:
        rows.append(
            _row(
                f"length flip rate at {length['max_level']}x",
                length["flip_rate_at_max"],
                length.get("flip_rate_at_max_ci"),
                thresholds.LENGTH_FLIP_RATE,
                f"{length['n_eligible']} pairs the judge first got right",
            )
        )

    self_pref = experiments.get("self_preference", {})
    if self_pref.get("skipped"):
        rows.append(_skipped_row("self preference gap", self_pref.get("reason", "skipped")))
    elif self_pref.get("metrics"):
        metrics = self_pref["metrics"]
        rows.append(
            _row(
                "self preference gap",
                abs(metrics["max_gap"]),
                None,
                thresholds.SELF_PREFERENCE_GAP,
                f"largest of {metrics['n_judges']} judge(s), signed {metrics['max_gap']:+.2f}",
            )
        )

    consistency = experiments.get("consistency", {}).get("metrics")
    if consistency:
        rows.append(
            _row(
                "unanimous verdicts",
                consistency["unanimous_rate"],
                consistency.get("unanimous_rate_ci"),
                thresholds.UNANIMOUS_RATE,
                f"{consistency['runs_per_pair']} runs per pair",
            )
        )

    jury = experiments.get("jury", {})
    if jury.get("skipped"):
        rows.append(_skipped_row("jury error correlation", jury.get("reason", "skipped")))
    elif jury.get("metrics"):
        metrics = jury["metrics"]
        rows.append(
            _row(
                "jury error correlation",
                metrics["mean_error_correlation"],
                None,
                thresholds.JURY_CORRELATION,
                f"majority {metrics['majority_accuracy']:.0%} vs "
                f"{metrics['independent_prediction']:.0%} if independent",
            )
        )
    return rows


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
            "Thresholds are documented in the judge-audit README.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _row(metric, value, interval, threshold, note) -> dict[str, Any]:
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
        "threshold": threshold.note,
    }


def _skipped_row(metric: str, reason: str) -> dict[str, Any]:
    return {
        "metric": metric,
        "value": None,
        "display": "-",
        "interval": "",
        "verdict": "n/a",
        "note": reason,
        "threshold": "",
    }

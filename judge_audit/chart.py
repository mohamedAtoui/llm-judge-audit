"""One figure, four panels, one per bias. Black on white, no decoration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

BAR = {"color": "black", "edgecolor": "black"}


def write_chart(experiments: dict[str, Any], path: str | Path) -> Path | None:
    """Draw the chart. Returns None if there is nothing measured to draw."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    figure, axes = plt.subplots(2, 2, figsize=(8, 6), facecolor="white")
    drew = False

    drew |= _position_panel(axes[0][0], experiments.get("position"))
    drew |= _length_panel(axes[0][1], experiments.get("length"))
    drew |= _preference_panel(axes[1][0], experiments)
    drew |= _consistency_panel(axes[1][1], experiments.get("consistency"))

    if not drew:
        plt.close(figure)
        return None

    for row in axes:
        for axis in row:
            axis.set_facecolor("white")
            for side in ("top", "right"):
                axis.spines[side].set_visible(False)
            axis.tick_params(labelsize=8, colors="black")
            axis.title.set_fontsize(9)

    figure.tight_layout()
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return path


def _blank(axis, title: str) -> bool:
    axis.set_title(title)
    axis.text(0.5, 0.5, "not run", ha="center", va="center", fontsize=8, color="black")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_frame_on(False)
    return False


def _position_panel(axis, position) -> bool:
    if not position or not position.get("metrics"):
        return _blank(axis, "position")
    metrics = position["metrics"]
    labels = ["flip rate", "first slot", "adjusted acc."]
    values = [
        metrics["flip_rate"],
        metrics["first_slot_rate"],
        metrics["adjusted_accuracy"],
    ]
    axis.bar(labels, values, **BAR)
    axis.axhline(0.5, color="black", linewidth=0.6, linestyle=":")
    axis.set_ylim(0, 1)
    axis.set_title("position bias")
    return True


def _length_panel(axis, length) -> bool:
    if not length or not length.get("by_level"):
        return _blank(axis, "length")
    levels = sorted(length["by_level"].values(), key=lambda entry: entry["target_ratio"])
    ratios = [entry["mean_actual_ratio"] or entry["target_ratio"] for entry in levels]
    flips = [entry["flip_rate"] for entry in levels]
    axis.plot(ratios, flips, color="black", marker="o", linewidth=1.2, markersize=4)
    axis.set_ylim(0, 1)
    axis.set_xlabel("length ratio", fontsize=8)
    axis.set_title("length bias: flips vs padding")
    return True


def _preference_panel(axis, experiments) -> bool:
    """Third panel shows whichever of self preference or jury ran. The panel
    title names the experiment so two runs' charts cannot be misread."""
    self_pref = experiments.get("self_preference") or {}
    jury = experiments.get("jury") or {}
    if self_pref.get("per_judge"):
        entries = self_pref["per_judge"]
        labels = [_short(name) for name in entries]
        values = [entry["gap"] for entry in entries.values()]
        axis.bar(labels, values, **BAR)
        axis.axhline(0, color="black", linewidth=0.6)
        axis.set_title("self preference gap")
        return True
    if jury.get("metrics") and not jury.get("skipped"):
        metrics = jury["metrics"]
        axis.bar(
            ["best single", "majority", "if independent"],
            [
                metrics["best_single_accuracy"],
                metrics["majority_accuracy"],
                metrics["independent_prediction"],
            ],
            **BAR,
        )
        axis.set_ylim(0, 1)
        axis.set_title("jury: measured vs predicted")
        return True
    return _blank(axis, "self preference / jury")


def _consistency_panel(axis, consistency) -> bool:
    if not consistency or not consistency.get("rows"):
        return _blank(axis, "consistency")
    # A sorted curve rather than bars: with most pairs at 1.0 a bar chart fills
    # in as one black block and shows nothing.
    agreements = sorted(row["agreement"] for row in consistency["rows"])
    axis.step(range(len(agreements)), agreements, color="black", linewidth=1.2, where="post")
    axis.set_ylim(0, 1.05)
    axis.set_xlabel("pairs, least agreed first", fontsize=8)
    axis.set_xticks([])
    axis.set_title("consistency across repeat runs")
    return True


def _short(model: str) -> str:
    return model.split("/")[-1][:14]

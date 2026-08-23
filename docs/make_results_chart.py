"""Render the six-judge results chart used in the README.

Numbers come from the results table in README.md: 150 JudgeBench pairs, same
prompt, same seed, all self hosted. Regenerate with:

    uv run python docs/make_results_chart.py
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# judge, accuracy, position-adjusted accuracy
JUDGES = [
    ("Qwen3-14B", 0.78, 0.69),
    ("Qwen3-32B", 0.78, 0.67),
    ("gpt-oss-20b", 0.76, 0.74),
    ("Ministral-8B", 0.61, 0.12),
    ("Qwen3-4B", 0.59, 0.38),
    ("phi-4", 0.54, 0.27),
]

THEMES = {
    "light": dict(surface="#fcfcfb", primary="#0b0b0b", secondary="#52514e",
                  grid="#e3e2df", raw="#2a78d6", adjusted="#eb6834"),
    "dark": dict(surface="#1a1a19", primary="#ffffff", secondary="#c3c2b7",
                 grid="#33322f", raw="#3987e5", adjusted="#d95926"),
}


def render(theme: str, path: str) -> None:
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(9.2, 4.9))
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])

    ys = range(len(JUDGES))
    for y, (_name, raw, adj) in zip(ys, JUDGES, strict=True):
        # The connector is the story: its length is what seating order bought.
        ax.plot([adj, raw], [y, y], color=t["grid"], lw=2, zorder=1,
                solid_capstyle="round")
        ax.scatter([raw], [y], s=110, color=t["raw"], zorder=3,
                   edgecolors=t["surface"], linewidths=2)
        ax.scatter([adj], [y], s=110, color=t["adjusted"], zorder=3,
                   edgecolors=t["surface"], linewidths=2)
        ax.annotate(f"{raw:.2f}", (raw, y), xytext=(9, 0), textcoords="offset points",
                    va="center", fontsize=9, color=t["secondary"])
        ax.annotate(f"{adj:.2f}", (adj, y), xytext=(-9, 0), textcoords="offset points",
                    va="center", ha="right", fontsize=9, color=t["secondary"])

    ax.set_yticks(list(ys))
    ax.set_yticklabels([n for n, _, _ in JUDGES], fontsize=10.5, color=t["primary"])
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 0.92)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.tick_params(axis="x", colors=t["secondary"], labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("accuracy on 150 JudgeBench pairs", fontsize=9.5, color=t["secondary"])

    ax.xaxis.grid(True, color=t["grid"], lw=1, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)

    # The inversion the chart exists to show.
    ax.axhspan(2.5, 4.5, color=t["adjusted"], alpha=0.06, zorder=0)
    ax.annotate(
        "Ministral-8B outranks Qwen3-4B on accuracy —\n"
        "and is 26 points worse once order is controlled",
        xy=(0.13, 3.06), xytext=(0.30, 3.52), fontsize=9, color=t["primary"],
        ha="left", va="center",
        arrowprops=dict(arrowstyle="-", color=t["secondary"], lw=1, alpha=0.6,
                        shrinkA=2, shrinkB=6),
    )

    ax.set_title("Raw accuracy ranks judges wrong", fontsize=13, color=t["primary"],
                 loc="left", pad=40, fontweight="bold")

    handles = [
        Line2D([], [], marker="o", ls="", markersize=9, color=t["raw"],
               label="accuracy as reported"),
        Line2D([], [], marker="o", ls="", markersize=9, color=t["adjusted"],
               label="correct in both answer orders"),
    ]
    leg = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.005), ncol=2,
                    frameon=False, fontsize=9.5, handletextpad=0.5,
                    columnspacing=2.2, borderaxespad=0)
    for text in leg.get_texts():
        text.set_color(t["secondary"])

    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=t["surface"])
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    render("light", "docs/assets/results-light.png")
    render("dark", "docs/assets/results-dark.png")

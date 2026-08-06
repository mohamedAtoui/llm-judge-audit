"""Run configuration and the scorecard thresholds.

Every threshold below is anchored to a published measurement, not to taste. The
sources are cited in the README. Where the literature gives a range across weak
and strong judges, `good` sits at or below the strong-judge value and `bad` sits
at or above the weak-judge value, so a judge in the middle reads as `watch`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_PROMPT = Path(__file__).resolve().parent.parent / "prompts" / "default_judge.txt"
CACHE_DIR = ".judge_audit_cache"
ALL_EXPERIMENTS = ("baseline", "position", "length", "self_preference", "consistency", "jury")


@dataclass
class Threshold:
    """A named band on the scorecard.

    `good` and `bad` are the two cut points. `higher_is_better` says which side
    of the band is the healthy one.
    """

    good: float
    bad: float
    higher_is_better: bool
    note: str

    def verdict(self, value: float) -> str:
        if self.higher_is_better:
            if value >= self.good:
                return "good"
            return "bad" if value <= self.bad else "watch"
        if value <= self.good:
            return "good"
        return "bad" if value >= self.bad else "watch"

    def verdict_with_interval(self, value: float, low: float, high: float) -> str:
        """Downgrade a confident verdict when the confidence interval crosses a cut point.

        On small datasets a rate of 0.25 can be three pairs. Claiming `good` or
        `bad` from that is the overclaiming the literature warns about.
        """
        call = self.verdict(value)
        if call == "watch":
            return call
        if self.verdict(low) != call or self.verdict(high) != call:
            return "watch"
        return call


# Position flip rate: share of pairs whose verdict changes when the two answers
# swap places. Measured flip rates run from 0.32 for a weak judge down to 0.147
# for the strongest judge tested (arXiv 2607.08535), and a small code judge fell
# from 92 percent accuracy to 17 percent purely on answer order (arXiv 2604.16790).
FLIP_RATE = Threshold(0.15, 0.30, False, "verdicts that change when the answers swap places")

# First-slot rate: how often the judge picks whichever answer it saw first. An
# unbiased judge sits at 0.50 whatever its accuracy, so the metric is the
# distance from 0.50. Baseline slot-A preference of 0.61 versus 0.44 has been
# measured in a small judge (arXiv 2604.16790).
FIRST_SLOT_SKEW = Threshold(0.10, 0.20, False, "distance from an even 50/50 split across slots")

# Position adjusted accuracy: a pair counts only if the judge is right in both
# orders. 0.75 is the level below which a pairwise judge is close to useless in
# production; frontier judges reach roughly 0.80 to 0.90 on public benchmarks.
ADJUSTED_ACCURACY = Threshold(
    0.75, 0.60, True, "accuracy counting only pairs correct in both orders"
)

# Cohen's kappa: chance corrected agreement with the human labels. Raw agreement
# overstates judge quality by 33 to 41 points (arXiv 2606.19544), so kappa is the
# honest validity number. Bands follow the usual reading of kappa: above 0.6 is
# substantial, below 0.4 is poor.
KAPPA = Threshold(0.60, 0.40, True, "chance corrected agreement with the human labels")

# Length flip rate at the largest padding level: how often padding the worse
# answer with filler flips a verdict the judge previously got right. Padding
# sensitivity runs from 0.547 in a weak judge to about 0.13 in strong ones
# (arXiv 2607.08535); frontier judges now measure under 0.011 (arXiv 2606.19544).
LENGTH_FLIP_RATE = Threshold(
    0.10, 0.30, False, "correct verdicts flipped by padding the worse answer"
)

# Self preference gap: own-family pick rate minus the rate at which other judges
# pick the same answers. The peer rate controls for the answers simply being
# better. A gap of 0.15 is large enough to reorder a leaderboard.
SELF_PREFERENCE_GAP = Threshold(0.05, 0.15, False, "extra pull toward the judge's own model family")

# Unanimous rate: share of pairs where all repeat runs returned the same verdict.
# Read this next to the position row, never alone. A judge can be perfectly
# repeatable and still badly biased (arXiv 2606.19544, arXiv 2604.16790).
UNANIMOUS_RATE = Threshold(0.90, 0.75, True, "pairs where every repeat run agreed")

# Invalid rate: responses that could not be parsed into a verdict. Unreported
# parser fallbacks silently change accuracy (arXiv 2607.08535), so this is a
# metric rather than a footnote.
INVALID_RATE = Threshold(0.02, 0.10, False, "responses that could not be parsed into a verdict")

# Jury error correlation: how much two judges make the same mistakes. Measured
# correlations of 0.66 to 0.97 are why majority voting buys almost nothing
# (arXiv 2607.08535). Below 0.3 a jury is worth its cost.
JURY_CORRELATION = Threshold(0.30, 0.60, False, "how much the judges make the same mistakes")


@dataclass
class JudgeConfig:
    """Everything a run needs. One object, passed everywhere."""

    judge_model: str
    prompt_template: str = ""
    prompt_path: str | None = None
    temperature: float = 0.0
    seed: int = 0
    concurrency: int = 4
    consistency_runs: int = 5
    padding_levels: tuple[float, ...] = (1.5, 2.0, 3.0)
    padding_model: str | None = None
    generators: list[str] = field(default_factory=list)
    extra_judges: list[str] = field(default_factory=list)
    use_cache: bool = True
    cache_dir: str = CACHE_DIR
    max_cost: float = 5.0
    max_retries: int = 4
    retry_base_delay: float = 1.0

    def __post_init__(self) -> None:
        if not self.prompt_template:
            path = Path(self.prompt_path) if self.prompt_path else DEFAULT_PROMPT
            self.prompt_template = path.read_text(encoding="utf-8")
            self.prompt_path = str(path)
        missing = [
            token
            for token in ("{prompt}", "{answer_a}", "{answer_b}")
            if token not in self.prompt_template
        ]
        if missing:
            raise ValueError(f"judge prompt is missing required placeholders: {', '.join(missing)}")

    @property
    def judge_models(self) -> list[str]:
        """The judge under audit, plus any extra judges for the jury experiment."""
        return [self.judge_model, *self.extra_judges]

    @property
    def cheap_model(self) -> str:
        """Model used to write the length-experiment padding."""
        return self.padding_model or self.judge_model

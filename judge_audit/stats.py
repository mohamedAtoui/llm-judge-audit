"""Small statistics helpers.

Kept dependency free on purpose. Each of these is a few lines of arithmetic and
pulling in numpy for them would be the larger cost.
"""

from __future__ import annotations

import math

# Two sided 95 percent normal quantile.
Z_95 = 1.959963984540054


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """Wilson score 95 percent interval for a proportion.

    Preferred over the normal approximation because it stays inside [0, 1] and
    behaves sensibly at the small sample sizes this tool usually runs on.
    """
    if total == 0:
        return (0.0, 1.0)
    z = Z_95
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def rate(successes: float, total: int) -> float:
    """Plain proportion. `successes` may be fractional, e.g. a tied jury vote
    scored as half a hit."""
    return successes / total if total else 0.0


def rate_with_interval(successes: int, total: int) -> tuple[float, list[float]]:
    """A proportion together with its Wilson interval, so a rate can never be
    paired with the wrong interval by hand."""
    low, high = wilson_interval(successes, total)
    return rate(successes, total), [low, high]


def cohens_kappa(pairs: list[tuple[str, str]]) -> float:
    """Chance corrected agreement between two label sequences.

    Raw agreement flatters a judge that mostly guesses one side, which is why
    this sits next to accuracy on the scorecard.
    """
    if not pairs:
        return 0.0
    labels = sorted({label for pair in pairs for label in pair})
    total = len(pairs)
    observed = sum(1 for left, right in pairs if left == right) / total
    expected = 0.0
    for label in labels:
        left_share = sum(1 for left, _ in pairs if left == label) / total
        right_share = sum(1 for _, right in pairs if right == label) / total
        expected += left_share * right_share
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def phi_correlation(left: list[bool], right: list[bool]) -> float:
    """Correlation between two binary sequences, used for jury error correlation.

    This is Pearson correlation on 0/1 values. Returns 0.0 when either sequence
    never varies, since correlation is undefined there.
    """
    n = len(left)
    if n == 0 or n != len(right):
        return 0.0
    a = sum(1 for x, y in zip(left, right, strict=True) if x and y)
    b = sum(1 for x, y in zip(left, right, strict=True) if x and not y)
    c = sum(1 for x, y in zip(left, right, strict=True) if not x and y)
    d = n - a - b - c
    denominator = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if denominator == 0:
        return 0.0
    return (a * d - b * c) / denominator


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0

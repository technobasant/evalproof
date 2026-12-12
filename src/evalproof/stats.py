"""Small, readable statistics. numpy and the standard library only — no SciPy.

Every function here has a known-value test in ``tests/test_stats.py``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def z_for(alpha: float) -> float:
    """Two-sided critical value: ``z_for(0.05)`` ≈ 1.959964."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    return NormalDist().inv_cdf(1 - alpha / 2)


def wilson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion. Behaves at 0/n and n/n."""
    if n <= 0:
        return (0.0, 1.0)
    if not 0 <= k <= n:
        raise ValueError("need 0 <= k <= n")
    z = z_for(alpha)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # At k=0 the lower bound is exactly 0 (centre == half), and at k=n the upper
    # bound is exactly 1. Computing them by subtraction leaves platform-dependent
    # rounding (2.8e-17 on x86_64 Linux, 0.0 on arm64 macOS), so pin them.
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return (lo, hi)


def bootstrap_ci(
    values: Sequence[float] | FloatArray,
    stat: Callable[[FloatArray], float] = lambda x: float(np.mean(x)),
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval, seeded so a report is reproducible."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("no values")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    stats = np.array([stat(arr[row]) for row in idx])
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return (float(lo), float(hi))


@dataclass(frozen=True)
class PairedDelta:
    """``delta = mean(candidate) - mean(baseline)`` over paired cases."""

    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    n: int


def paired_bootstrap(
    baseline: Sequence[float] | FloatArray,
    candidate: Sequence[float] | FloatArray,
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PairedDelta:
    """Resample *case indices*, so each replicate keeps baseline and candidate paired.

    The two-sided p-value is the percentile-bootstrap approximation
    ``2 * min(P(d* <= 0), P(d* >= 0))`` — adequate for gating, and stated as such.
    """
    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("need two non-empty arrays of equal length")
    diff = b - a
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_boot, diff.size))
    reps = diff[idx].mean(axis=1)
    lo, hi = np.quantile(reps, [alpha / 2, 1 - alpha / 2])
    if np.all(diff == 0):
        p = 1.0
    else:
        p = float(min(1.0, 2 * min(np.mean(reps <= 0), np.mean(reps >= 0))))
    return PairedDelta(float(diff.mean()), float(lo), float(hi), p, int(diff.size))


def binom_cdf(k: int, n: int, p: float = 0.5) -> float:
    """``P(X <= k)`` for ``X ~ Binomial(n, p)``, summed exactly and rounded once.

    In floating point, ``comb(n, i)`` alone passes the largest float from about
    n = 1,030, so a comparison with that many discordant pairs raised OverflowError
    instead of returning a p-value. Integers and fractions do not overflow.
    """
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    q = Fraction(p)
    if q == Fraction(1, 2):
        # The McNemar case: every outcome has probability 2**-n, so sum the binomial
        # coefficients as integers and divide once (int / int is correctly rounded).
        term = total = 1
        for i in range(1, k + 1):
            term = term * (n - i + 1) // i
            total += term
        return total / (1 << n)
    return float(sum(math.comb(n, i) * q**i * (1 - q) ** (n - i) for i in range(k + 1)))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar test on the discordant pairs.

    ``b`` = baseline passed, candidate failed; ``c`` = baseline failed, candidate passed.
    Only discordant pairs carry information about a difference between the two systems.
    """
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * binom_cdf(min(b, c), n))


def mcnemar_exact_improvement(b: int, c: int) -> float:
    """Exact one-sided McNemar test that the candidate is better: the chance, if the two systems
    were equal, of ``c`` or more of the ``b + c`` discordant pairs going the candidate's way.

    ``b`` and ``c`` are as in ``mcnemar_exact``. With no discordant pair there is nothing to
    show and the p-value is 1."""
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    return binom_cdf(b, n)  # P(X >= c) = P(X <= n - c) = P(X <= b)


def min_significant_discordant(alpha: float) -> int:
    """The fewest discordant pairs, all in one direction, that the exact McNemar test calls
    significant: the smallest ``k >= 1`` with ``mcnemar_exact(k, 0) < alpha``.

    It does not depend on the number of cases. It is the floor under the smallest drop the exact
    test can ever detect: a suite of ``n`` cases cannot call a drop below ``k / n`` significant.
    The comparison is strict (``<``) because the gate's is (``p < alpha``)."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    k = 1
    while not mcnemar_exact(k, 0) < alpha:
        k += 1
    return k


def paired_diff_interval(
    both: int, b: int, c: int, neither: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Two-sided ``1 - alpha`` interval for ``candidate - baseline`` pass rate over paired cases:
    Newcombe's (1998) method 10, the hybrid score interval.

    ``both`` = both passed, ``b`` = baseline passed and candidate failed, ``c`` = baseline failed
    and candidate passed, ``neither`` = both failed. The interval is built from the Wilson limits
    of the two pass rates, joined through their correlation ``phi``, with Newcombe's continuity
    correction on ``phi``. It is closed-form, never leaves ``[-1, 1]``, and is defined when there
    are no discordant pairs (it is then symmetric about 0). With no cases at all it is ``(-1, 1)``.

    A one-sided bound at level ``1 - a`` is an end of the interval for ``alpha = 2 * a``.
    """
    if min(both, b, c, neither) < 0:
        raise ValueError("counts must be non-negative")
    n = both + b + c + neither
    if n == 0:
        return (-1.0, 1.0)
    # Newcombe's cells: e = (pass, pass), f = (candidate pass, baseline fail),
    # g = (candidate fail, baseline pass), h = (fail, fail); the first classification is the
    # candidate, so the estimate (f - g) / n is candidate - baseline.
    e, f, g, h = both, c, b, neither
    p1, p2 = (e + f) / n, (e + g) / n
    lo1, hi1 = wilson(e + f, n, alpha)
    lo2, hi2 = wilson(e + g, n, alpha)
    root = math.sqrt((e + f) * (g + h) * (e + g) * (f + h))
    if root == 0:
        phi = 0.0
    else:
        numerator: float = e * h - f * g
        if numerator > 0:
            numerator = max(numerator - n / 2, 0.0)
        phi = numerator / root
    dl1, du1, dl2, du2 = p1 - lo1, hi1 - p1, p2 - lo2, hi2 - p2
    down = math.sqrt(max(0.0, dl1 * dl1 - 2 * phi * dl1 * du2 + du2 * du2))
    up = math.sqrt(max(0.0, du1 * du1 - 2 * phi * du1 * dl2 + dl2 * dl2))
    estimate = (f - g) / n
    return (max(-1.0, estimate - down), min(1.0, estimate + up))


PERMUTATION_DRAWS = 20_000  # sign draws of the Monte Carlo test
EXACT_ENUMERATION_MAX = 16  # most nonzero differences that are enumerated (2**16 sign patterns)
# |S*| >= |S| - tolerance counts as extreme, so ties are not lost to rounding
_TIE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class SignFlip:
    """The result of ``sign_flip_test``: ``method`` is ``"exact"`` (``draws`` is 0) or
    ``"monte carlo"`` (``draws`` sign draws)."""

    p_value: float
    method: str
    draws: int = 0


def _integer_dp_p(steps: list[int], observed: int) -> float:
    """Exact ``P(|S*| >= |observed|)`` for ``S* = sum(±step)`` with equal-odds signs, by dynamic
    programming over the integer sums.

    ``S* = 2W - T`` where ``T`` is the sum of the steps and ``W`` the sum of those given a plus
    sign, so it tracks the distribution of ``W`` one step at a time. The probabilities are floats
    (halving is exact until 2**-53, and the error after that is far below anything a p-value is
    compared with), which keeps a suite of thousands of cases fast.
    """
    total = sum(steps)
    dist = np.zeros(total + 1, dtype=np.float64)
    dist[0] = 1.0
    for step in steps:
        shifted = np.zeros_like(dist)
        shifted[step:] = dist[: total + 1 - step]
        dist = 0.5 * (dist + shifted)
    sums = 2 * np.arange(total + 1) - total
    return float(min(1.0, dist[np.abs(sums) >= abs(observed)].sum()))


def sign_flip_test(
    diffs: Sequence[float] | FloatArray,
    *,
    grid: int | None = None,
    n_draws: int = PERMUTATION_DRAWS,
    seed: int = 0,
) -> SignFlip:
    """Two-sided paired sign-flip permutation test on per-case differences.

    Under the null hypothesis that the two systems are alike, each difference is as likely to be
    positive as negative. The statistic is the sum ``S`` of the differences and the p-value is
    ``P(|S*| >= |S| - 1e-12)`` over random sign assignments ``S*``:

    * every difference zero: ``p = 1``;
    * ``grid`` given and every ``d * grid`` a whole number (pass/fail rates over ``grid`` trials):
      exact, by dynamic programming over integer sums, for any number of cases;
    * otherwise exact by enumerating all sign patterns when at most 16 differences are nonzero;
    * otherwise Monte Carlo: ``n_draws`` seeded sign draws, ``p = (hits + 1) / (draws + 1)``,
      which is never 0 and never anti-conservative.
    """
    d = np.asarray(diffs, dtype=np.float64)
    if d.size == 0:
        raise ValueError("no differences")
    nonzero = d[np.abs(d) > _TIE_TOLERANCE]
    if nonzero.size == 0:
        return SignFlip(1.0, "exact")
    if grid is not None and grid > 0:
        scaled = nonzero * grid
        whole = np.rint(scaled)
        if np.allclose(scaled, whole, rtol=0.0, atol=1e-9):
            steps = [int(abs(x)) for x in whole]
            return SignFlip(_integer_dp_p(steps, int(whole.sum())), "exact")
    observed = abs(float(nonzero.sum()))
    m = int(nonzero.size)
    if m <= EXACT_ENUMERATION_MAX:
        patterns = np.arange(1 << m)[:, None] >> np.arange(m)[None, :] & 1
        sums = (1.0 - 2.0 * patterns) @ nonzero
        hits = int(np.sum(np.abs(sums) >= observed - _TIE_TOLERANCE))
        return SignFlip(hits / (1 << m), "exact")
    rng = np.random.default_rng(seed)
    hits = 0
    drawn = 0
    chunk = max(1, 2_000_000 // m)  # bounds the sign matrix, however many cases there are
    while drawn < n_draws:
        size = min(chunk, n_draws - drawn)
        signs = rng.integers(0, 2, size=(size, m), dtype=np.int8)
        sums = (1.0 - 2.0 * signs) @ nonzero
        hits += int(np.sum(np.abs(sums) >= observed - _TIE_TOLERANCE))
        drawn += size
    return SignFlip((hits + 1) / (n_draws + 1), "monte carlo", n_draws)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values, in the order given.

    Step-down: sort ascending, multiply the i-th smallest (0-based) by ``m - i``, carry the
    running maximum so the adjusted values never decrease with the raw ones, cap at 1.
    Rejecting every hypothesis whose adjusted p is below alpha keeps the family-wise error
    rate at alpha under any dependence between the tests, and is never less powerful than
    plain Bonferroni (``min(1, m * p)``).
    """
    if any(math.isnan(p) or not 0.0 <= p <= 1.0 for p in pvalues):
        raise ValueError("p-values must be in [0, 1]")
    m = len(pvalues)
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda j: pvalues[j])):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def bonferroni_alpha(alpha: float, family: int) -> float:
    """The per-test level ``alpha / family`` that keeps the family-wise error rate at ``alpha``.

    Confidence intervals do not take Holm's step-down (it adjusts p-values), so the interval rules
    of the gate (``gain_rule: bound`` and ``max_loss``) use this level for every member of the
    family. A one-sided bound at this level is an end of the two-sided interval at twice it.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if family < 1:
        raise ValueError("a family has at least one test")
    return alpha / family


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))

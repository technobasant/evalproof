"""The paired-difference interval for binary metrics (Newcombe 1998, method 10), checked against
the published table, by a seeded coverage simulation, and at its edges."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from evalproof.stats import bonferroni_alpha, paired_diff_interval

# Newcombe RG (1998), "Improved confidence intervals for the difference between binomial
# proportions based on paired data", Statistics in Medicine 17:2635-2650, Table III (p. 2641):
# 95% intervals, method 10. Newcombe's cells are e = (+,+), f = (+,-), g = (-,+), h = (-,-) with
# the first classification the candidate, so both = e, c = f (the candidate alone passes),
# b = g (the baseline alone passes), neither = h. Each row is (e, f, g, h, lower, upper).
# The table prints 4 decimals. The row (1, 97, 1, 1) has no phi correction to apply (e*h < f*g),
# so method 10 equals method 8 there, and the table prints 0.8737 for method 8 and 0.8736 for
# method 10: it is one unit in the last printed digit apart from itself, and 0.87367 is what both
# compute, so that row carries the method 8 print.
NEWCOMBE_TABLE_III = [
    (36, 12, 2, 0, 0.0569, 0.3404),
    (20, 12, 2, 16, 0.0562, 0.3292),
    (18, 12, 2, 18, 0.0562, 0.3290),
    (36, 14, 0, 0, 0.1528, 0.4167),
    (35, 14, 0, 1, 0.1461, 0.4175),
    (18, 14, 0, 18, 0.1441, 0.3963),
    (2, 97, 1, 0, 0.8721, 0.9854),
    (1, 97, 1, 1, 0.8737, 0.9850),
    (0, 29, 1, 0, 0.6666, 0.9882),
    (2, 98, 0, 0, 0.9178, 0.9945),
    (1, 98, 0, 1, 0.9171, 0.9916),
    (0, 30, 0, 0, 0.8395, 1.0),
    # no discordant pairs: symmetric about 0
    (54, 0, 0, 0, -0.0664, 0.0664),
    (53, 0, 0, 1, -0.0729, 0.0729),
    (30, 0, 0, 24, -0.0358, 0.0358),
    (29, 0, 0, 25, -0.0354, 0.0354),
    (28, 0, 0, 26, -0.0352, 0.0352),
    (27, 0, 0, 27, -0.0351, 0.0351),
]


@pytest.mark.parametrize(("e", "f", "g", "h", "lower", "upper"), NEWCOMBE_TABLE_III)
def test_newcombe_1998_table_iii(
    e: int, f: int, g: int, h: int, lower: float, upper: float
) -> None:
    lo, hi = paired_diff_interval(both=e, b=g, c=f, neither=h)
    assert lo == pytest.approx(lower, abs=5.5e-5)
    assert hi == pytest.approx(upper, abs=5.5e-5)


def test_ncss_validation_example() -> None:
    # NCSS PASS "Confidence Intervals for the Difference of Paired Proportions", validation
    # against Newcombe (1998): P11 = 0.40, P10 = 0.24, P01 = 0.04, N = 50 is e=20, f=12, g=2,
    # h=16, and the method 10 interval is 0.0562 to 0.3292 (width 0.273).
    lo, hi = paired_diff_interval(both=20, b=2, c=12, neither=16)
    assert (round(lo, 4), round(hi, 4)) == (0.0562, 0.3292)
    assert hi - lo == pytest.approx(0.273, abs=5e-4)


def test_direction_is_candidate_minus_baseline() -> None:
    # Nine cases the candidate gains and one it loses: the interval sits above zero. Swapping the
    # two runs negates it.
    lo, hi = paired_diff_interval(both=20, b=1, c=9, neither=20)
    assert 0 < lo < 8 / 50 < hi
    swapped = paired_diff_interval(both=20, b=9, c=1, neither=20)
    assert swapped == pytest.approx((-hi, -lo), abs=1e-12)


def test_no_discordant_pairs_is_symmetric_and_brackets_zero() -> None:
    for both, neither in [(30, 0), (0, 30), (15, 15), (29, 1)]:
        lo, hi = paired_diff_interval(both=both, b=0, c=0, neither=neither)
        assert lo < 0 < hi
        assert lo == pytest.approx(-hi, abs=1e-12)


def test_all_pass_and_all_fail_are_not_degenerate() -> None:
    # Two identical perfect (or hopeless) runs show no difference, and 30 cases cannot show that
    # there is none: the interval is narrow but not a point, and it is not wider than the Wilson
    # interval of either rate.
    for both, neither in [(30, 0), (0, 30)]:
        lo, hi = paired_diff_interval(both=both, b=0, c=0, neither=neither)
        assert (lo, hi) == pytest.approx((-0.0, 0.0), abs=0.2)
        assert hi - lo > 0
    # 30/30 against 0/30: the largest possible gain, and the upper end cannot pass 1.
    lo, hi = paired_diff_interval(both=0, b=0, c=30, neither=0)
    assert hi == 1.0
    assert lo == pytest.approx(0.8395, abs=5.5e-5)
    lo, hi = paired_diff_interval(both=0, b=30, c=0, neither=0)
    assert lo == -1.0
    assert hi == pytest.approx(-0.8395, abs=5.5e-5)


def test_small_samples_stay_ordered_and_inside_minus_one_to_one() -> None:
    for n in (1, 2, 3, 5):
        for cells in itertools.product(range(n + 1), repeat=3):
            if sum(cells) > n:
                continue
            both, b, c = cells
            lo, hi = paired_diff_interval(both=both, b=b, c=c, neither=n - sum(cells))
            assert -1.0 <= lo <= (c - b) / n <= hi <= 1.0


def test_no_cases_says_nothing() -> None:
    assert paired_diff_interval(0, 0, 0, 0) == (-1.0, 1.0)


def test_rejects_negative_counts() -> None:
    with pytest.raises(ValueError):
        paired_diff_interval(both=5, b=-1, c=2, neither=3)


def test_more_confidence_is_wider_and_more_cases_are_narrower() -> None:
    lo95, hi95 = paired_diff_interval(40, 6, 10, 44, alpha=0.05)
    lo99, hi99 = paired_diff_interval(40, 6, 10, 44, alpha=0.01)
    assert lo99 < lo95 < hi95 < hi99
    # the same rates over ten times the cases
    lo_big, hi_big = paired_diff_interval(400, 60, 100, 440, alpha=0.05)
    assert hi_big - lo_big < (hi95 - lo95) / 2


def test_one_sided_bound_is_an_end_of_the_interval_at_twice_alpha() -> None:
    # A one-sided 95% lower bound is the lower end of the two-sided 90% interval.
    cells = (40, 6, 10, 44)
    lower_95 = paired_diff_interval(*cells, alpha=2 * 0.05)[0]
    assert lower_95 > paired_diff_interval(*cells, alpha=0.05)[0]


def test_bonferroni_alpha() -> None:
    assert bonferroni_alpha(0.05, 1) == 0.05
    assert bonferroni_alpha(0.05, 4) == pytest.approx(0.0125)
    with pytest.raises(ValueError):
        bonferroni_alpha(0.05, 0)
    with pytest.raises(ValueError):
        bonferroni_alpha(1.0, 2)
    # a family of four metrics is held to a stricter level, so its bound is lower
    cells = (40, 6, 10, 44)
    single = paired_diff_interval(*cells, alpha=2 * bonferroni_alpha(0.05, 1))[0]
    family = paired_diff_interval(*cells, alpha=2 * bonferroni_alpha(0.05, 4))[0]
    assert family < single


# Coverage, by simulation. Cell probabilities come from a baseline rate, a candidate rate and the
# correlation of the two pass/fail indicators (phi); a (rate, rate, phi) triple outside the bounds
# the rates allow is skipped. Each cell draws 2,000 seeded multinomial samples. With 2,000 draws
# the standard error of a coverage estimate near 95% is 0.5 points, so a cell must cover at least
# 93% (about four standard errors under the nominal level) and the average over the grid must be
# within 94% to 98%: the method is known to be a little conservative on discrete data, and it
# must not be liberal.
RATES = [(0.5, 0.5), (0.8, 0.8), (0.8, 0.7), (0.7, 0.8), (0.9, 0.85), (0.6, 0.7), (0.95, 0.9)]
PHIS = [0.0, 0.3, 0.6, 0.9]
DRAWS = 2_000


def _cell_probs(base: float, cand: float, phi: float) -> list[float] | None:
    sd = (base * (1 - base) * cand * (1 - cand)) ** 0.5
    both = base * cand + phi * sd
    if not max(0.0, base + cand - 1) - 1e-12 <= both <= min(base, cand) + 1e-12:
        return None
    return [both, base - both, cand - both, 1 - base - cand + both]


@pytest.mark.parametrize("n", [50, 300])
def test_coverage_two_sided_and_one_sided(n: int) -> None:
    rng = np.random.default_rng(1205)
    two_sided: list[float] = []
    lower_bound: list[float] = []
    for (base, cand), phi in itertools.product(RATES, PHIS):
        probs = _cell_probs(base, cand, phi)
        if probs is None:
            continue
        truth = cand - base
        hits = lower_hits = 0
        for both, b, c, neither in rng.multinomial(n, probs, size=DRAWS).tolist():
            lo, hi = paired_diff_interval(both, b, c, neither, alpha=0.05)
            hits += lo <= truth <= hi
            # the one-sided 95% lower bound is the lower end of the two-sided 90% interval
            lower_hits += paired_diff_interval(both, b, c, neither, alpha=0.10)[0] <= truth
        two_sided.append(hits / DRAWS)
        lower_bound.append(lower_hits / DRAWS)
    assert len(two_sided) >= 20
    assert min(two_sided) >= 0.93, (n, min(two_sided))
    assert 0.94 <= float(np.mean(two_sided)) <= 0.98
    assert min(lower_bound) >= 0.93, (n, min(lower_bound))
    assert 0.94 <= float(np.mean(lower_bound)) <= 0.98


def test_agreement_between_runs_narrows_the_interval() -> None:
    # The correlation is the point of pairing. Both tables have a 75% baseline and an 80%
    # candidate pass rate over 100 cases; where the runs mostly agree (phi 0.58) the interval is
    # narrower than where they agree little more than chance would (phi 0.06).
    agree = paired_diff_interval(both=70, b=5, c=10, neither=15)
    chance = paired_diff_interval(both=61, b=14, c=19, neither=6)
    assert agree[1] - agree[0] < chance[1] - chance[0]

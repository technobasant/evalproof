"""The numbers behind the release rules: a required gain (``min_gain``) and an allowed loss
(``max_loss``).

Both read the same paired comparison the drop check reads, but ask a different question of it. A
pass/fail metric gets Newcombe's hybrid score interval for the paired difference (``stats``); a
continuous metric, or a pass rate over trials, gets the paired bootstrap percentile interval, at
the gate's ``n_boot`` and the comparison's seed. A one-sided rule reads the two-sided interval at
twice its level.

The interval rules share the gate's alpha by Bonferroni (every gated metric, every candidate of a
matrix comparison), because an interval has no step-down. The p-value rule (``min_gain`` with
``gain_rule: estimate``) is Holm-corrected over the same family, in the gate."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

from evalproof.compare import MetricComparison
from evalproof.power import POWER
from evalproof.stats import mcnemar_exact_improvement, paired_bootstrap, paired_diff_interval

NEWCOMBE = "Newcombe interval"
BOOTSTRAP = "paired bootstrap interval"


@dataclass(frozen=True)
class Bound:
    """The lower confidence bound of one metric's delta (candidate minus baseline)."""

    lower: float
    level: float  # one-sided confidence level, ``1 - alpha'``
    method: str


def _counts(mc: MetricComparison) -> tuple[int, int, int, int]:
    """``(both passed, baseline only, candidate only, neither)`` of a pass/fail comparison."""
    b, c = len(mc.regressed), len(mc.improved)
    both = round(mc.baseline * mc.n_paired) - b
    return both, b, c, mc.n_paired - both - b - c


def _values(mc: MetricComparison) -> tuple[list[float], list[float]]:
    """``(baseline values, candidate values)`` of the paired cases."""
    if not mc.case_values:
        raise ValueError(
            f"the comparison of {mc.name!r} does not keep its paired values, which the interval "
            "of a continuous metric needs: build it with compare_runs"
        )
    return [b for _, b, _ in mc.case_values], [c for _, _, c in mc.case_values]


def lower_bound(mc: MetricComparison, alpha: float, *, n_boot: int, seed: int) -> Bound:
    """The lower bound of ``mc.delta`` at one-sided level ``1 - alpha``: an end of the two-sided
    interval at ``2 * alpha``."""
    two_sided = 2 * alpha
    if mc.kind == "binary":
        both, b, c, neither = _counts(mc)
        low, _ = paired_diff_interval(both, b, c, neither, two_sided)
        return Bound(low, 1 - alpha, NEWCOMBE)
    baseline, candidate = _values(mc)
    boot = paired_bootstrap(baseline, candidate, n_boot=n_boot, alpha=two_sided, seed=seed)
    return Bound(boot.ci_low, 1 - alpha, BOOTSTRAP)


def gain_p_value(mc: MetricComparison) -> float:
    """The one-sided p-value that the candidate is better: the exact one-sided McNemar test for a
    pass/fail metric, half the two-sided p-value the comparison already tested with (a paired
    bootstrap, or a sign-flip over trials) for the others when the candidate is ahead."""
    if mc.kind == "binary":
        return mcnemar_exact_improvement(len(mc.regressed), len(mc.improved))
    return mc.p_value / 2 if mc.delta > 0 else 1 - mc.p_value / 2


def _spread_at_zero(mc: MetricComparison) -> float | None:
    """The standard deviation of a per-case difference if the true delta were 0: the root mean
    square of the observed differences. When the runs agree on every case it is the spread two
    independent systems like the baseline would show (``sqrt(2 v)``, as ``power`` takes it), and
    None when the baseline is uniform too."""
    n = mc.n_paired
    if mc.kind == "binary":
        rms = math.sqrt((len(mc.regressed) + len(mc.improved)) / n) if n else 0.0
    elif mc.case_values:
        baseline, candidate = _values(mc)
        rms = math.sqrt(sum((y - x) ** 2 for x, y in zip(baseline, candidate, strict=True)) / n)
    else:
        rms = mc.diff_sd or 0.0
    if rms > 0:
        return rms
    if mc.baseline_var is not None and mc.baseline_var > 0:
        return math.sqrt(2 * mc.baseline_var)
    return None


def cases_for_non_inferiority(mc: MetricComparison, margin: float, alpha: float) -> int | None:
    """About how many paired cases it takes to show a loss under ``margin`` (the lower bound above
    ``-margin`` at one-sided level ``alpha``) with 80% power if the true delta were 0. A normal
    approximation, so an estimate; None when there is no margin or no spread to estimate it from."""
    spread = _spread_at_zero(mc)
    if margin <= 0 or spread is None:
        return None
    z = NormalDist().inv_cdf(1 - alpha) + NormalDist().inv_cdf(POWER)
    return math.ceil((z * spread / margin) ** 2)

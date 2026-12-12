"""Release rules of the gate: a required gain (``min_gain``, ``gain_rule``) and an allowed loss
(``max_loss``): config, the decision, the interval and p-value they read, the report, the JSON,
the JUnit file and the CLI."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from evalproof.cli import main
from evalproof.compare import compare_runs
from evalproof.config import ConfigError, GateConfig, load_config
from evalproof.gate import EXIT_CANNOT_GATE, EXIT_PASS, EXIT_REGRESSION, decide
from evalproof.models import Run
from evalproof.report import comparison_markdown, to_json
from evalproof.rules import (
    BOOTSTRAP,
    NEWCOMBE,
    cases_for_non_inferiority,
    gain_p_value,
    lower_bound,
)
from evalproof.runner import save_run
from evalproof.stats import (
    bonferroni_alpha,
    mcnemar_exact,
    mcnemar_exact_improvement,
    paired_bootstrap,
    paired_diff_interval,
)
from tests.conftest import make_run
from tests.test_repeated_compare import _k


def _pair(both: int, b: int, c: int, neither: int, metric: str = "m") -> tuple[Run, Run]:
    """Two runs over ``both + b + c + neither`` cases: ``b`` pass in the baseline only, ``c`` in
    the candidate only."""
    base: dict[str, dict[str, bool | float | None]] = {}
    cand: dict[str, dict[str, bool | float | None]] = {}
    cells = [(True, True)] * both + [(True, False)] * b + [(False, True)] * c
    cells += [(False, False)] * neither
    for i, (x, y) in enumerate(cells):
        base[f"c{i:03d}"] = {metric: x}
        cand[f"c{i:03d}"] = {metric: y}
    return make_run(base, system="base"), make_run(cand, system="cand")


def _decide(runs: tuple[Run, Run], **gate: object):
    cmp = compare_runs(*runs)
    return cmp, decide(cmp, GateConfig(metric="m", **gate), runs[1])  # type: ignore[arg-type]


def _check(decision, name: str):
    return next(c for c in decision.checks if c.name == name)


# --- config ------------------------------------------------------------------------------------


def test_the_rules_are_off_by_default() -> None:
    gate = GateConfig(metric="m")
    assert gate.min_gain is None and gate.max_loss is None and gate.gain_rule == "estimate"
    assert gate.min_gains == {} and gate.max_losses == {} and not gate.has_decision_rules


def test_a_number_applies_to_every_gated_metric_and_an_object_to_the_ones_it_names() -> None:
    assert GateConfig(metrics=["a", "b"], min_gain=0.1).min_gains == {"a": 0.1, "b": 0.1}
    assert GateConfig(metrics=["a", "b"], min_gain={"b": 0.05}).min_gains == {"b": 0.05}
    assert GateConfig(metrics=["a", "b"], max_loss={"a": 0.0}).max_losses == {"a": 0.0}


def test_min_gain_and_max_loss_on_the_same_metric_is_a_config_error() -> None:
    with pytest.raises(ValidationError, match="min_gain and max_loss are both set for 'a'"):
        GateConfig(metric="a", min_gain=0.1, max_loss=0.02)
    with pytest.raises(ValidationError, match="'b'"):
        GateConfig(metrics=["a", "b"], min_gain=0.1, max_loss={"b": 0.02})
    # on different metrics they are fine
    gate = GateConfig(metrics=["a", "b"], min_gain={"a": 0.1}, max_loss={"b": 0.02})
    assert gate.min_gains == {"a": 0.1} and gate.max_losses == {"b": 0.02}


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_a_margin_is_a_finite_fraction_of_zero_or_more(bad: float) -> None:
    with pytest.raises(ValidationError, match="fraction of 0 or more"):
        GateConfig(metric="m", min_gain=bad)
    with pytest.raises(ValidationError, match="fraction of 0 or more"):
        GateConfig(metric="m", max_loss=bad)
    assert GateConfig(metric="m", min_gain=0).min_gains == {"m": 0}  # superiority


def test_an_object_names_only_gated_metrics_and_the_rule_is_one_of_two() -> None:
    with pytest.raises(ValidationError, match="'z' is not a gated metric"):
        GateConfig(metric="m", min_gain={"z": 0.1})
    with pytest.raises(ValidationError, match="gain_rule"):
        GateConfig(metric="m", min_gain=0.1, gain_rule="median")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match=r"alpha must be between 0 and 0\.5"):
        GateConfig(metric="m", min_gain=0.1, alpha=0.5)
    GateConfig(metric="m", alpha=0.5)  # only a release rule reads the doubled level


def test_a_suite_reads_the_keys_and_a_clash_is_a_config_error(tmp_path: Path) -> None:
    head = "name: x\ndataset: d.jsonl\nsystem: {target: 'ollama:m'}\n"
    scorers = "scorers:\n  - {name: a, type: regex}\n  - {name: b, type: regex}\n"
    good = tmp_path / "good.yaml"
    good.write_text(
        head
        + scorers
        + "gate: {metrics: [a, b], min_gain: {a: 0.1}, max_loss: 0.02, gain_rule: bound}\n".replace(
            "max_loss: 0.02", "max_loss: {b: 0.02}"
        ),
        "utf-8",
    )
    gate = load_config(good).gate
    assert gate is not None
    assert gate.min_gains == {"a": 0.1} and gate.max_losses == {"b": 0.02}
    assert gate.gain_rule == "bound"
    bad = tmp_path / "bad.yaml"
    bad.write_text(head + scorers + "gate: {metric: a, min_gain: 0.1, max_loss: 0.1}\n", "utf-8")
    with pytest.raises(ConfigError, match="min_gain and max_loss are both set"):
        load_config(bad)


# --- unchanged output when the rules are off ---------------------------------------------------


def test_with_no_rule_set_the_decision_and_the_json_are_what_they_were() -> None:
    runs = _pair(40, 1, 5, 14)
    cmp, decision = _decide(runs)
    assert decision.rules == []
    assert [c.name for c in decision.checks] == ["max_drop: m"]
    payload = json.loads(to_json(decision))
    assert set(payload) == {
        "status",
        "exit_code",
        "reasons",
        "warnings",
        "adjusted_p",
        "power",
        "checks",
    }
    metric = json.loads(to_json(cmp))["metrics"]["m"]
    assert "case_values" not in metric
    assert "Release rules" not in comparison_markdown(cmp, decision, "m")
    assert "min_gain" not in comparison_markdown(cmp, decision, "m")


def test_the_comparison_keeps_the_paired_values_but_does_not_write_them() -> None:
    cmp = compare_runs(*_pair(2, 1, 1, 0))
    mc = cmp.metrics["m"]
    assert sorted(mc.case_values) == [
        ("c000", 1.0, 1.0),
        ("c001", 1.0, 1.0),
        ("c002", 1.0, 0.0),
        ("c003", 0.0, 1.0),
    ]
    assert "case_values" not in to_json(cmp)


# --- the statistics ----------------------------------------------------------------------------


def test_the_one_sided_exact_mcnemar_is_half_the_two_sided_one_for_the_leading_side() -> None:
    for b, c in [(0, 6), (2, 9), (5, 5), (1, 0), (0, 0)]:
        two_sided = mcnemar_exact(b, c)
        one_sided = mcnemar_exact_improvement(b, c)
        if c > b:
            assert one_sided == pytest.approx(two_sided / 2)
        elif b == c == 0:
            assert one_sided == 1.0
        else:
            assert one_sided >= 0.5  # nothing to show for an improvement
    assert mcnemar_exact_improvement(0, 4) == pytest.approx(1 / 16)
    assert mcnemar_exact_improvement(2, 14) == pytest.approx((1 + 16 + 120) / 2**16)
    with pytest.raises(ValueError, match="non-negative"):
        mcnemar_exact_improvement(-1, 2)


def test_a_binary_bound_is_the_lower_end_of_the_two_sided_interval_at_twice_the_level() -> None:
    mc = compare_runs(*_pair(40, 3, 12, 45)).metrics["m"]
    bound = lower_bound(mc, 0.05, n_boot=100, seed=0)
    assert bound.lower == pytest.approx(paired_diff_interval(40, 3, 12, 45, 0.10)[0])
    assert bound.level == pytest.approx(0.95) and bound.method == NEWCOMBE
    assert bound.lower < mc.delta  # a lower bound sits below the estimate


def test_a_continuous_bound_is_the_bootstrap_percentile_at_the_same_level_and_seed() -> None:
    rng = np.random.default_rng(3)
    base = {f"c{i:03d}": {"m": float(v)} for i, v in enumerate(rng.uniform(0.3, 0.9, 80))}
    cand = {
        f"c{i:03d}": {"m": float(min(1.0, base[f"c{i:03d}"]["m"] + 0.04 + rng.normal(0, 0.1)))}  # type: ignore[operator]
        for i in range(80)
    }
    runs = (make_run(base, system="b"), make_run(cand, system="c"))
    mc = compare_runs(*runs, seed=7).metrics["m"]
    assert mc.kind == "continuous"
    bound = lower_bound(mc, 0.05, n_boot=2000, seed=7)
    a = [x for _, x, _ in mc.case_values]
    c = [y for _, _, y in mc.case_values]
    assert bound.lower == paired_bootstrap(a, c, n_boot=2000, alpha=0.10, seed=7).ci_low
    assert bound.method == BOOTSTRAP
    again = lower_bound(mc, 0.05, n_boot=2000, seed=7)
    assert again == bound  # same seed, same bound


def test_a_hand_built_continuous_comparison_cannot_give_a_bound() -> None:
    mc = compare_runs(*_pair(1, 0, 0, 0)).metrics["m"]
    mc.kind, mc.case_values = "continuous", []
    with pytest.raises(ValueError, match="does not keep its paired values"):
        lower_bound(mc, 0.05, n_boot=100, seed=0)


def test_the_gain_p_value_of_a_score_is_half_the_two_sided_p_when_ahead() -> None:
    rng = np.random.default_rng(5)
    base = {f"c{i:03d}": {"m": float(rng.uniform(0.2, 0.8))} for i in range(60)}
    ahead = {k: {"m": v["m"] + 0.1} for k, v in base.items()}  # type: ignore[operator]
    behind = {k: {"m": v["m"] - 0.1} for k, v in base.items()}  # type: ignore[operator]
    b = make_run(base, system="b")
    up = compare_runs(b, make_run(ahead, system="u")).metrics["m"]
    down = compare_runs(b, make_run(behind, system="d")).metrics["m"]
    assert gain_p_value(up) == pytest.approx(up.p_value / 2) and gain_p_value(up) < 0.01
    assert gain_p_value(down) == pytest.approx(1 - down.p_value / 2)  # nothing to show


def test_the_cases_estimate_is_80_percent_power_at_zero_delta() -> None:
    """Simulate the rule at the estimated size: with the true delta 0 it should pass about 80% of
    the time (Newcombe's interval is a little conservative, so a little over is allowed)."""
    margin, alpha = 0.05, 0.05
    mc = compare_runs(*_pair(180, 20, 20, 180)).metrics["m"]  # 10% discordant
    needed = cases_for_non_inferiority(mc, margin, alpha)
    assert needed is not None
    rng = np.random.default_rng(1212)
    probs = [0.45, 0.05, 0.05, 0.45]  # both, baseline only, candidate only, neither
    passed = 0
    draws = 2000
    for both, b, c, neither in rng.multinomial(needed, probs, size=draws):
        low, _ = paired_diff_interval(int(both), int(b), int(c), int(neither), 2 * alpha)
        passed += low > -margin
    assert 0.74 <= passed / draws <= 0.92


def test_no_estimate_without_a_margin_or_a_spread() -> None:
    uniform = compare_runs(*_pair(30, 0, 0, 0)).metrics["m"]  # all pass in both runs
    assert cases_for_non_inferiority(uniform, 0.05, 0.05) is None
    varied = compare_runs(*_pair(15, 0, 0, 15)).metrics["m"]  # the runs agree; the baseline varies
    assert cases_for_non_inferiority(varied, 0.0, 0.05) is None
    assert (cases_for_non_inferiority(varied, 0.05, 0.05) or 0) > 100


# --- min_gain: estimate ------------------------------------------------------------------------


def test_estimate_passes_when_the_gain_is_large_enough_and_real() -> None:
    cmp, decision = _decide(_pair(40, 2, 24, 34), min_gain=0.10)
    mc = cmp.metrics["m"]
    assert mc.delta == pytest.approx(0.22)
    check = _check(decision, "min_gain: m")
    assert check.outcome == "pass" and decision.exit_code == EXIT_PASS
    assert "Δ +0.220" in check.message and "one-sided exact McNemar p=" in check.message
    assert "at least 0.100" in check.message
    (rule,) = decision.rules
    assert rule.passed and rule.rule == "min_gain" and rule.gain_rule == "estimate"
    assert rule.p_value == pytest.approx(mcnemar_exact_improvement(2, 24))
    assert rule.lower_bound is None and rule.adjusted_p is None


def test_estimate_fails_below_the_margin_and_the_reason_names_delta_p_and_margin() -> None:
    cmp, decision = _decide(_pair(60, 2, 8, 30), min_gain=0.10)
    assert cmp.metrics["m"].delta == pytest.approx(0.06)
    check = _check(decision, "min_gain: m")
    assert check.outcome == "fail" and decision.exit_code == EXIT_REGRESSION
    assert "Δ +0.060" in check.message and "p=" in check.message
    assert "below the required gain of 0.100" in check.message
    assert decision.reasons == [check.message] and decision.status == "fail"


def test_estimate_fails_when_the_gain_is_reached_but_not_significant() -> None:
    # 4 cases better, none worse: +13.3 points, but one-sided p = 1/16, over alpha
    cmp, decision = _decide(_pair(10, 0, 4, 16), min_gain=0.10)
    assert cmp.metrics["m"].delta == pytest.approx(4 / 30)
    check = _check(decision, "min_gain: m")
    assert check.outcome == "fail"
    assert "reaches the required gain of 0.100" in check.message
    assert "not significant at α=0.05" in check.message and "p=0.0625" in check.message


def test_min_gain_zero_is_plain_superiority() -> None:
    _, better = _decide(_pair(30, 0, 8, 12), min_gain=0)
    assert _check(better, "min_gain: m").outcome == "pass"
    _, same = _decide(_pair(30, 4, 4, 12), min_gain=0)
    assert _check(same, "min_gain: m").outcome == "fail"
    _, worse = _decide(_pair(30, 9, 1, 10), min_gain=0)
    assert _check(worse, "min_gain: m").outcome == "fail"


def test_the_drop_check_still_runs_beside_a_required_gain() -> None:
    _, decision = _decide(_pair(30, 9, 1, 10), min_gain=0.0)
    assert [c.name for c in decision.checks] == ["max_drop: m", "min_gain: m"]
    assert _check(decision, "max_drop: m").outcome == "fail"
    assert len(decision.reasons) == 2


def test_estimate_is_holm_corrected_over_the_gated_metrics() -> None:
    base = {f"c{i:02d}": {"a": True, "b": False} for i in range(40)}
    cand = {f"c{i:02d}": {"a": i >= 0, "b": i < 9} for i in range(40)}  # b: 9 better, 0 worse
    cmp = compare_runs(make_run(base, system="b"), make_run(cand, system="c"))
    decision = decide(cmp, GateConfig(metrics=["a", "b"], min_gain=0.0))
    by_metric = {r.metric: r for r in decision.rules}
    raw = mcnemar_exact_improvement(0, 9)
    assert by_metric["b"].p_value == pytest.approx(raw)
    assert by_metric["b"].adjusted_p == pytest.approx(min(1.0, 2 * raw))  # the smaller of two
    assert by_metric["a"].adjusted_p == pytest.approx(1.0)
    assert "Holm-adjusted p=" in _check(decision, "min_gain: b").message
    assert _check(decision, "min_gain: b").outcome == "pass"


def test_a_per_metric_margin_checks_only_that_metric() -> None:
    base = {f"c{i:02d}": {"a": i < 20, "b": i < 20} for i in range(40)}
    cand = {f"c{i:02d}": {"a": i < 30, "b": i < 30} for i in range(40)}
    cmp = compare_runs(make_run(base, system="b"), make_run(cand, system="c"))
    decision = decide(cmp, GateConfig(metrics=["a", "b"], min_gain={"b": 0.10}))
    assert [c.name for c in decision.checks] == ["max_drop: a", "max_drop: b", "min_gain: b"]


# --- min_gain: bound ---------------------------------------------------------------------------


def test_the_bound_rule_is_stricter_than_the_estimate_rule() -> None:
    runs = _pair(40, 2, 12, 6)  # n=60: +16.7 points, one-sided p about 0.006
    _, estimate = _decide(runs, min_gain=0.10)
    assert _check(estimate, "min_gain: m").outcome == "pass"
    cmp, bound = _decide(runs, min_gain=0.10, gain_rule="bound")
    low = paired_diff_interval(40, 2, 12, 6, 0.10)[0]
    assert low < 0.10  # the true gain is not shown to be at least the margin
    check = _check(bound, "min_gain: m")
    assert check.outcome == "fail" and bound.exit_code == EXIT_REGRESSION
    assert f"lower bound {low:+.3f}" in check.message
    assert "one-sided 95% Newcombe interval" in check.message
    assert "below the required gain of 0.100" in check.message
    assert f"Δ {cmp.metrics['m'].delta:+.3f}" in check.message
    (rule,) = bound.rules
    assert rule.gain_rule == "bound" and rule.lower_bound == pytest.approx(low)
    assert rule.confidence == pytest.approx(0.95) and rule.p_value is None


def test_the_bound_rule_passes_when_the_whole_interval_clears_the_margin() -> None:
    _, decision = _decide(_pair(200, 3, 80, 117), min_gain=0.10, gain_rule="bound")
    check = _check(decision, "min_gain: m")
    assert check.outcome == "pass" and "reaches the required gain of 0.100" in check.message


def test_the_bound_of_a_pass_rate_over_trials_is_a_bootstrap_interval() -> None:
    ids = [f"c{i:02d}" for i in range(40)]
    base = _k({cid: [True, True, False] for cid in ids}, system="b")
    cand = _k({cid: [True, True, True] for cid in ids}, system="c")
    cmp = compare_runs(base, cand)
    mc = cmp.metrics["m"]
    assert mc.kind == "rate" and mc.delta == pytest.approx(1 / 3)
    decision = decide(cmp, GateConfig(metric="m", min_gain=0.2, gain_rule="bound"))
    check = _check(decision, "min_gain: m")
    assert "paired bootstrap interval" in check.message and check.outcome == "pass"
    # the estimate rule reads the sign-flip test the comparison used
    estimate = decide(cmp, GateConfig(metric="m", min_gain=0.2))
    assert estimate.rules[0].p_value == pytest.approx(mc.p_value / 2)
    assert "one-sided sign-flip permutation" in _check(estimate, "min_gain: m").message


def test_all_and_any_trials_are_tested_as_pass_fail_cases() -> None:
    ids = [f"c{i:02d}" for i in range(40)]
    base = _k({cid: [False, True, True] for cid in ids}, system="b")
    cand = _k({cid: [True, True, True] for cid in ids}, system="c")
    cmp = compare_runs(base, cand, aggregate="all")
    mc = cmp.metrics["m"]
    assert mc.kind == "binary" and mc.delta == pytest.approx(1.0)
    decision = decide(cmp, GateConfig(metric="m", min_gain=0.5, gain_rule="bound"))
    assert "Newcombe" in _check(decision, "min_gain: m").message


def test_the_interval_is_shared_among_the_metrics_and_the_candidates_by_bonferroni() -> None:
    base = {f"c{i:03d}": {"a": i < 50, "b": i < 50} for i in range(100)}
    cand = {f"c{i:03d}": {"a": i < 80, "b": i < 80} for i in range(100)}
    cmp = compare_runs(make_run(base, system="b"), make_run(cand, system="c"))
    gate = GateConfig(metrics=["a", "b"], min_gain=0.05, gain_rule="bound")
    alone = decide(cmp, gate)
    assert alone.rules[0].confidence == pytest.approx(1 - bonferroni_alpha(0.05, 2))
    in_matrix = decide(cmp, gate, candidates=3, adjusted={"a": 0.5, "b": 0.5})
    assert in_matrix.rules[0].confidence == pytest.approx(1 - 0.05 / 6)
    assert in_matrix.rules[0].lower_bound < alone.rules[0].lower_bound  # type: ignore[operator]
    low = paired_diff_interval(50, 0, 30, 20, 2 * 0.05 / 6)[0]
    assert in_matrix.rules[0].lower_bound == pytest.approx(low)
    assert "one-sided 99.17%" in in_matrix.checks[-1].message


# --- max_loss ----------------------------------------------------------------------------------


def test_max_loss_passes_when_the_lower_bound_is_above_minus_the_margin() -> None:
    cmp, decision = _decide(_pair(180, 4, 4, 212), max_loss=0.05)
    low = paired_diff_interval(180, 4, 4, 212, 0.10)[0]
    assert -0.05 < low < 0
    check = _check(decision, "max_loss: m")
    assert check.outcome == "pass" and decision.exit_code == EXIT_PASS
    assert f"lower bound {low:+.3f}" in check.message and "above −0.050" in check.message
    (rule,) = decision.rules
    assert rule.rule == "max_loss" and rule.gain_rule is None and rule.passed
    assert rule.lower_bound == pytest.approx(low)
    assert rule.cases_needed is None  # only a failed max_loss carries it
    assert "paired cases" not in check.message
    assert json.loads(to_json(decision))["rules"][0]["cases_needed"] is None
    assert cmp.metrics["m"].delta == 0


def test_max_loss_fails_when_the_sample_is_too_small_to_show_it() -> None:
    cmp, decision = _decide(_pair(15, 0, 0, 15), max_loss=0.05)  # identical runs, 30 cases
    assert cmp.metrics["m"].delta == 0
    check = _check(decision, "max_loss: m")
    assert check.outcome == "fail" and decision.exit_code == EXIT_REGRESSION
    assert "the sample is too small to show it" in check.message
    assert "if the true delta were 0 (80% power, an estimate)" in check.message
    assert "this comparison has 30" in check.message
    (rule,) = decision.rules
    assert rule.cases_needed is not None and rule.cases_needed > 30
    assert f"about {rule.cases_needed} paired cases" in check.message
    # the drop check passes next to it: nothing dropped, only non-inferiority is not shown
    assert _check(decision, "max_drop: m").outcome == "pass"
    assert decision.reasons == [check.message]


def test_max_loss_fails_when_the_observed_loss_is_already_beyond_the_margin() -> None:
    _, decision = _decide(_pair(80, 12, 2, 6), max_loss=0.05)
    check = _check(decision, "max_loss: m")
    assert check.outcome == "fail"
    assert "the observed loss is already beyond the margin" in check.message
    assert "too small" not in check.message
    # more cases would not change that verdict: the text gives no estimate, nor does the JSON
    assert decision.rules[0].cases_needed is None
    assert json.loads(to_json(decision))["rules"][0]["cases_needed"] is None


def test_max_loss_zero_asks_for_a_lower_bound_above_zero() -> None:
    _, decision = _decide(_pair(100, 0, 30, 70), max_loss=0)
    assert _check(decision, "max_loss: m").outcome == "pass"


def test_max_loss_on_a_score_uses_the_bootstrap_interval() -> None:
    rng = np.random.default_rng(11)
    base = {f"c{i:03d}": {"m": float(v)} for i, v in enumerate(rng.uniform(0.4, 0.9, 120))}
    cand = {k: {"m": v["m"] - 0.002} for k, v in base.items()}  # type: ignore[operator]
    runs = (make_run(base, system="b"), make_run(cand, system="c"))
    cmp = compare_runs(*runs)
    decision = decide(cmp, GateConfig(metric="m", max_loss=0.02, n_boot=2000))
    check = _check(decision, "max_loss: m")
    assert check.outcome == "pass" and "paired bootstrap interval" in check.message
    assert decision.rules[0].method == BOOTSTRAP


def test_runs_that_agree_on_every_case_get_a_narrow_interval_that_a_small_margin_still_fails() -> (
    None
):
    """With no discordant pair the paired interval is the Wilson spread of the pass rate
    shrunk by the correlation (here 1), so at 30 cases it is about ±5 points at 50% and ±7.6
    points at 17%: a 5-point margin fails at the first, a 10-point margin passes at the second."""
    low_half, _ = paired_diff_interval(15, 0, 0, 15, 0.10)
    low_sixth, _ = paired_diff_interval(5, 0, 0, 25, 0.10)
    assert low_half == pytest.approx(-0.0525, abs=1e-4) and low_sixth == pytest.approx(
        -0.0762, abs=1e-4
    )
    _, half = _decide(_pair(15, 0, 0, 15), max_loss=0.05)
    assert _check(half, "max_loss: m").outcome == "fail"
    _, sixth = _decide(_pair(5, 0, 0, 25), max_loss=0.10)
    assert _check(sixth, "max_loss: m").outcome == "pass"


# --- report, json, junit -----------------------------------------------------------------------


def test_the_report_has_a_table_of_the_rules_and_the_json_the_numbers() -> None:
    cmp, decision = _decide(_pair(15, 0, 0, 15), max_loss=0.05)
    text = comparison_markdown(cmp, decision, "m")
    assert "| Rule | Metric | Required | Δ | Evidence | Verdict |" in text
    assert "| max_loss | m | loss < 5.0 pts | +0.0 pts | lower bound " in text
    assert "(one-sided 95%, Newcombe interval) | ❌ fail |" in text
    payload = json.loads(to_json(decision))
    (rule,) = payload["rules"]
    assert rule["check"] == "max_loss: m" and rule["passed"] is False
    assert rule["lower_bound"] < -0.05 and rule["cases_needed"] > 30
    assert rule["confidence"] == pytest.approx(0.95)


def test_the_report_table_for_a_required_gain() -> None:
    cmp, decision = _decide(_pair(40, 2, 24, 34), min_gain=0.10)
    text = comparison_markdown(cmp, decision, "m")
    assert (
        "| min_gain (estimate) | m | ≥ +10.0 pts | +22.0 pts | one-sided exact McNemar p=" in text
    )
    assert "| ✅ pass |" in text
    cmp, decision = _decide(_pair(40, 2, 12, 6), min_gain=0.10, gain_rule="bound")
    text = comparison_markdown(cmp, decision, "m")
    assert "| min_gain (bound) | m | ≥ +10.0 pts |" in text and "| ❌ fail |" in text


# --- the CLI -----------------------------------------------------------------------------------


def _save(tmp_path: Path, name: str, run: Run) -> str:
    path = tmp_path / f"{name}.json"
    save_run(run, path)
    return str(path)


def test_the_cli_flags_set_the_rules(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base, cand = _pair(40, 2, 24, 34)
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    out = tmp_path / "out.json"
    argv = ["compare", *paths, "--metric", "m", "--min-cases", "30", "--gate", "--json", str(out)]
    assert main(argv) == EXIT_PASS  # no rule: nothing to fail
    assert main([*argv, "--min-gain", "0.10"]) == EXIT_PASS
    checks = json.loads(out.read_text("utf-8"))["gate"]["checks"]
    assert [c["name"] for c in checks] == ["max_drop: m", "min_gain: m"]
    assert main([*argv, "--min-gain", "0.30"]) == EXIT_REGRESSION
    assert "below the required gain of 0.300" in capsys.readouterr().out
    # the lower bound of the +22-point gain is about +14 points: short of 18, clear of 10
    assert main([*argv, "--min-gain", "0.18", "--gain-rule", "bound"]) == EXIT_REGRESSION
    assert main([*argv, "--min-gain", "0.10", "--gain-rule", "bound"]) == EXIT_PASS
    assert main([*argv, "--max-loss", "0.05"]) == EXIT_PASS
    assert main([*argv, "--max-loss", "0"]) == EXIT_PASS


def test_a_gain_rule_without_a_min_gain_is_a_config_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, cand = _pair(40, 2, 24, 34)
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    argv = ["compare", *paths, "--metric", "m", "--min-cases", "30", "--gate"]
    assert main([*argv, "--gain-rule", "bound"]) == 2
    assert "gain_rule needs min_gain" in capsys.readouterr().err
    assert main([*argv, "--gain-rule", "bound", "--max-loss", "0.05"]) == 2  # a loss rule is not it
    capsys.readouterr()
    assert main([*argv, "--gain-rule", "bound", "--min-gain", "0.1"]) == EXIT_PASS
    suite = tmp_path / "suite.yaml"
    head = (
        "name: x\ndataset: d.jsonl\nsystem: {target: 'ollama:m'}\n"
        "scorers:\n  - {name: m, type: regex}\n"
    )
    suite.write_text(head + "gate: {metric: m, min_cases: 30, gain_rule: bound}\n", "utf-8")
    assert main(["compare", *paths, "--suite", str(suite), "--gate"]) == 2
    assert "gain_rule needs min_gain" in capsys.readouterr().err
    # a suite with min_gain and no gain_rule is fine, and a flag may then add the rule
    suite.write_text(head + "gate: {metric: m, min_cases: 30, min_gain: 0.1}\n", "utf-8")
    assert main(["compare", *paths, "--suite", str(suite), "--gate"]) == EXIT_PASS
    assert main(["compare", *paths, "--suite", str(suite), "--gate", "--gain-rule", "bound"]) == (
        EXIT_PASS
    )
    # a suite gate with no gain_rule, and a flag that sets no min_gain, stays valid
    suite.write_text(head + "gate: {metric: m, min_cases: 30}\n", "utf-8")
    assert main(["compare", *paths, "--suite", str(suite), "--gate", "--max-loss", "0.5"]) == (
        EXIT_PASS
    )


def test_the_gate_less_message_agrees_with_the_number_of_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, cand = _pair(40, 2, 24, 34)
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    assert main(["compare", *paths, "--min-gain", "0.1"]) == 2
    assert "--min-gain needs a gate: pass --suite" in capsys.readouterr().err
    assert main(["compare", *paths, "--min-gain", "0.1", "--max-loss", "0.2"]) == 2
    assert "--min-gain, --max-loss need a gate: pass --suite" in capsys.readouterr().err


def test_the_cli_refuses_both_rules_on_one_metric(tmp_path: Path) -> None:
    base, cand = _pair(40, 2, 24, 34)
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    argv = ["compare", *paths, "--metric", "m", "--gate", "--min-gain", "0.1", "--max-loss", "0.02"]
    assert main(argv) == 2


def test_the_cli_takes_the_rules_from_the_suite_and_a_flag_overrides_them(tmp_path: Path) -> None:
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "name: x\ndataset: d.jsonl\nsystem: {target: 'ollama:m'}\n"
        "scorers:\n  - {name: m, type: regex}\n"
        "gate: {metric: m, min_cases: 30, min_gain: 0.5}\n",
        "utf-8",
    )
    base, cand = _pair(40, 2, 24, 34)
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    argv = ["compare", *paths, "--suite", str(suite), "--gate"]
    assert main(argv) == EXIT_REGRESSION  # the suite asks for +50 points
    assert main([*argv, "--min-gain", "0.1"]) == EXIT_PASS


def test_a_matrix_corrects_the_gain_p_values_over_every_candidate(tmp_path: Path) -> None:
    base, strong = _pair(30, 0, 9, 21)
    _, weak = _pair(30, 0, 4, 26)  # 4 better, none worse: p = 1/16 alone
    paths = [_save(tmp_path, "b", base), _save(tmp_path, "s", strong), _save(tmp_path, "w", weak)]
    out = tmp_path / "out.json"
    argv = ["compare", *paths, "--metric", "m", "--min-cases", "30", "--gate", "--min-gain", "0"]
    assert main([*argv, "--json", str(out)]) == EXIT_REGRESSION  # the weak one is not significant
    entries = json.loads(out.read_text("utf-8"))["candidates"]
    strong, weak = (e["gate"]["rules"][0] for e in entries)
    p_strong = mcnemar_exact_improvement(0, 9)
    p_weak = mcnemar_exact_improvement(0, 4)
    assert strong["passed"] and not weak["passed"]
    # Holm over the two candidates: the smaller p times 2, the larger kept at its own value
    assert strong["adjusted_p"] == pytest.approx(2 * p_strong)
    assert weak["adjusted_p"] == pytest.approx(max(p_weak, 2 * p_strong))


def test_a_cannot_gate_run_decides_no_rule(tmp_path: Path) -> None:
    base, cand = _pair(5, 0, 3, 5)  # 13 cases, the gate wants 20
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    argv = ["compare", *paths, "--metric", "m", "--gate", "--max-loss", "0.05"]
    assert main(argv) == EXIT_CANNOT_GATE


def test_junit_has_a_testcase_per_rule_and_a_property_for_each_key_that_is_set(
    tmp_path: Path,
) -> None:
    base, cand = _pair(40, 2, 24, 34)
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    xml = tmp_path / "gate.xml"
    argv = ["compare", *paths, "--metric", "m", "--min-cases", "30", "--gate", "--junit", str(xml)]
    assert main([*argv, "--min-gain", "0.18", "--gain-rule", "bound"]) == EXIT_REGRESSION
    root = ET.parse(xml).getroot()
    names = [case.get("name") for case in root.iter("testcase")]
    assert names == ["max_drop: m", "min_gain: m"]
    failing = next(c for c in root.iter("testcase") if c.get("name") == "min_gain: m")
    assert failing.find("failure") is not None
    props = {p.get("name"): p.get("value") for p in root.iter("property")}
    assert props["gate.min_gain"] == "0.18" and props["gate.gain_rule"] == "bound"
    assert "gate.max_loss" not in props
    # unset: no property, no testcase
    assert main(argv) == EXIT_PASS
    root = ET.parse(xml).getroot()
    props = {p.get("name"): p.get("value") for p in root.iter("property")}
    assert not any(k in props for k in ("gate.min_gain", "gate.gain_rule", "gate.max_loss"))
    assert [c.get("name") for c in root.iter("testcase")] == ["max_drop: m"]


# --- n_boot reaches the comparison -------------------------------------------------------------


def _score_runs(tmp_path: Path) -> tuple[str, str]:
    rng = np.random.default_rng(5)
    base = {f"c{i:03d}": {"m": float(v)} for i, v in enumerate(rng.uniform(0.3, 0.9, 60))}
    cand = {k: {"m": float(v["m"] + rng.normal(0.01, 0.05))} for k, v in base.items()}  # type: ignore[operator]
    return (
        _save(tmp_path, "b", make_run(base, system="b")),
        _save(tmp_path, "c", make_run(cand, system="c")),
    )


def _suite_with(tmp_path: Path, gate: str) -> str:
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "name: x\ndataset: d.jsonl\nsystem: {target: 'ollama:m'}\n"
        f"scorers:\n  - {{name: m, type: regex}}\ngate: {{metric: m, {gate}}}\n",
        "utf-8",
    )
    return str(suite)


def _n_boot_seen(
    monkeypatch: pytest.MonkeyPatch, argv: list[str], *, runs: int = 1
) -> list[int | None]:
    """The ``n_boot`` the CLI hands to ``compare_runs`` (None: it left the default alone)."""
    import evalproof.cli as cli

    real = cli.compare_runs
    seen: list[int | None] = []

    def spy(*args: object, **kwargs: object):
        seen.append(kwargs.get("n_boot"))  # type: ignore[arg-type]
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(cli, "compare_runs", spy)
    assert main(argv) == EXIT_PASS
    assert len(seen) == runs
    return seen


def test_the_gate_n_boot_reaches_compare_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _score_runs(tmp_path)
    custom = _suite_with(tmp_path, "n_boot: 777, max_drop: 0.5")
    argv = ["compare", *paths, "--suite", custom, "--gate"]
    assert _n_boot_seen(monkeypatch, argv) == [777]
    # a matrix comparison passes it to every candidate
    matrix = ["compare", *paths, paths[1], "--suite", custom, "--gate"]
    assert _n_boot_seen(monkeypatch, matrix, runs=2) == [777, 777]


def test_the_default_n_boot_is_5000_with_a_gate_and_without_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _score_runs(tmp_path)
    suite = _suite_with(tmp_path, "max_drop: 0.5")
    assert _n_boot_seen(monkeypatch, ["compare", *paths, "--suite", suite, "--gate"]) == [5000]
    assert _n_boot_seen(monkeypatch, ["compare", *paths]) == [5000]


def test_n_boot_changes_the_bootstrap_numbers_and_the_default_keeps_them(tmp_path: Path) -> None:
    paths = _score_runs(tmp_path)
    out = {name: tmp_path / f"{name}.json" for name in ("default", "explicit", "small")}
    plain = _suite_with(tmp_path, "max_drop: 0.5")
    main(["compare", *paths, "--suite", plain, "--gate", "--json", str(out["default"])])
    explicit = _suite_with(tmp_path, "n_boot: 5000, max_drop: 0.5")
    main(["compare", *paths, "--suite", explicit, "--gate", "--json", str(out["explicit"])])
    small = _suite_with(tmp_path, "n_boot: 200, max_drop: 0.5")
    main(["compare", *paths, "--suite", small, "--gate", "--json", str(out["small"])])
    assert out["default"].read_bytes() == out["explicit"].read_bytes()  # 5000 is the default
    assert out["default"].read_bytes() != out["small"].read_bytes()  # 200 resamples differ


def test_a_matrix_with_a_bound_rule_shares_the_interval_level_and_gates_each_candidate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def outcomes(passing: int) -> dict[str, dict[str, bool | float | None]]:
        return {f"c{i:03d}": {"m": i < passing} for i in range(100)}

    base = _save(tmp_path, "base", make_run(outcomes(50), system="base"))
    big = _save(tmp_path, "big", make_run(outcomes(80), system="big"))
    small = _save(tmp_path, "small", make_run(outcomes(58), system="small"))
    out = tmp_path / "out.json"
    flags = ["--metric", "m", "--min-cases", "30", "--gate", "--min-gain", "0.10"]
    flags += ["--gain-rule", "bound", "--json", str(out)]
    # one metric and two candidates: a family of two, so each bound is one-sided at 1 - 0.05 / 2
    assert main(["compare", base, big, small, *flags]) == EXIT_REGRESSION
    capsys.readouterr()
    payload = json.loads(out.read_text("utf-8"))
    by_label = {c["label"]: c["gate"] for c in payload["candidates"]}
    expected = {
        "big": paired_diff_interval(50, 0, 30, 20, 2 * 0.05 / 2)[0],
        "small": paired_diff_interval(50, 0, 8, 42, 2 * 0.05 / 2)[0],
    }
    for label, gate in by_label.items():
        (rule,) = gate["rules"]
        assert rule["rule"] == "min_gain" and rule["gain_rule"] == "bound"
        assert rule["confidence"] == pytest.approx(1 - 0.05 / 2)
        assert rule["lower_bound"] == pytest.approx(expected[label])
    assert by_label["big"]["rules"][0]["passed"] is True
    assert by_label["small"]["rules"][0]["passed"] is False
    assert by_label["big"]["status"] == "pass" and by_label["small"]["status"] == "fail"
    # the same candidate alone is one-sided at 1 - 0.05, a looser bound than inside the matrix
    assert main(["compare", base, big, *flags]) == EXIT_PASS
    alone = json.loads(out.read_text("utf-8"))["gate"]["rules"][0]
    assert alone["confidence"] == pytest.approx(0.95)
    assert alone["lower_bound"] > by_label["big"]["rules"][0]["lower_bound"]

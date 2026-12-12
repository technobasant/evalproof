"""Per-group results: a case's group from its tags, the paired result inside each group, the group
limits (``max_group_drop``, ``max_group_drop_cases``, ``group_rule``, ``min_group_cases``), the
report, the JSON, the JUnit file and the CLI."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from pydantic import ValidationError

from evalproof.cli import main
from evalproof.compare import compare_runs
from evalproof.config import GateConfig
from evalproof.gate import EXIT_CANNOT_GATE, EXIT_PASS, EXIT_REGRESSION, decide
from evalproof.groups import NO_GROUP, GroupTagError, assign_groups, case_groups
from evalproof.models import Run
from evalproof.report import comparison_markdown, to_json
from evalproof.runner import save_run
from evalproof.stats import holm, mcnemar_exact
from tests.conftest import make_run
from tests.test_repeated_compare import _k

Cells = tuple[int, int, int, int]  # both pass, baseline only, candidate only, neither


def _runs(
    groups: dict[str | None, Cells], metric: str = "m", prefix: str = "segment:"
) -> tuple[Run, Run]:
    """Two runs over the cases of each group; a group of None carries no group tag."""
    base: dict[str, dict[str, bool | float | None]] = {}
    cand: dict[str, dict[str, bool | float | None]] = {}
    tags: dict[str, list[str]] = {}
    for group, (both, b, c, neither) in groups.items():
        cells = [(True, True)] * both + [(True, False)] * b + [(False, True)] * c
        cells += [(False, False)] * neither
        for i, (x, y) in enumerate(cells):
            cid = f"{group or 'none'}-{i:03d}"
            base[cid] = {metric: x}
            cand[cid] = {metric: y}
            tags[cid] = ["other"] + ([f"{prefix}{group}"] if group else [])
    return (
        make_run(base, system="base", tags=tags),
        make_run(cand, system="cand", tags=tags),
    )


def _decide(runs: tuple[Run, Run], **gate: object):
    cmp = compare_runs(*runs)
    return cmp, decide(cmp, GateConfig(metric="m", **gate), runs[1])  # type: ignore[arg-type]


def _check(decision, name: str):
    return next(c for c in decision.checks if c.name == name)


def _row(decision, group: str, metric: str = "m"):
    return next(r for r in decision.groups if r.group == group and r.metric == metric)


# The case the feature is for: the average hides a segment. Enterprise lost 10 of 30 cases
# while the larger segment gained a few, so the metric as a whole barely moves.
HIDDEN = {"consumer": (92, 0, 8, 0), "enterprise": (20, 10, 0, 0)}


# --- config ------------------------------------------------------------------------------------


def test_groups_are_off_by_default() -> None:
    gate = GateConfig(metric="m")
    assert gate.group_tag_prefix is None and not gate.has_group_limits
    assert gate.group_rule == "significant" and gate.min_group_cases == 10


def test_a_group_limit_needs_the_prefix_that_defines_the_groups() -> None:
    with pytest.raises(ValidationError, match="need group_tag_prefix"):
        GateConfig(metric="m", max_group_drop=0.05)
    with pytest.raises(ValidationError, match="need group_tag_prefix"):
        GateConfig(metric="m", max_group_drop_cases=2)
    ok = GateConfig(metric="m", group_tag_prefix="segment:", max_group_drop_cases=2)
    assert ok.has_group_limits


@pytest.mark.parametrize(
    ("bad", "message"),
    [
        ({"group_tag_prefix": ""}, "must not be empty"),
        ({"max_group_drop": -0.1}, "max_group_drop must be a fraction of 0 or more"),
        ({"max_group_drop": float("nan")}, "max_group_drop must be a fraction of 0 or more"),
        ({"max_group_drop_cases": -1}, "max_group_drop_cases must be >= 0"),
        ({"min_group_cases": 0}, "min_group_cases must be >= 1"),
        ({"group_rule": "maybe"}, "group_rule"),
    ],
)
def test_bad_group_settings_are_config_errors(bad: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        GateConfig(metric="m", **{"group_tag_prefix": "segment:", **bad})  # type: ignore[arg-type]


# --- the group of a case ----------------------------------------------------------------------


def test_a_groups_name_is_the_first_matching_tag_without_the_prefix() -> None:
    run = make_run(
        {"a": {"m": True}, "b": {"m": True}, "c": {"m": True}, "d": {"m": True}},
        tags={
            "a": ["x", "segment:enterprise"],
            "b": ["segment:", "x"],
            "c": ["x"],
            "d": ["segmentation:nope"],
        },
    )
    assert case_groups(run, "segment:") == {
        "a": "enterprise",
        "b": NO_GROUP,  # a prefix with nothing after it names no group
        "c": NO_GROUP,
        "d": NO_GROUP,
    }


def test_two_group_tags_on_one_case_are_a_data_error_that_names_the_case() -> None:
    run = make_run(
        {"c1": {"m": True}, "c2": {"m": True}},
        tags={"c1": ["segment:a"], "c2": ["segment:a", "segment:b"]},
    )
    with pytest.raises(GroupTagError, match="case 'c2' has 2 tags that start with 'segment:'"):
        case_groups(run, "segment:")


def test_the_groups_come_from_the_candidates_tags_and_a_moved_case_is_noted() -> None:
    base = make_run({"a": {"m": True}, "b": {"m": True}}, tags={"a": ["g:x"], "b": ["g:x"]})
    cand = make_run({"a": {"m": True}, "b": {"m": True}}, tags={"a": ["g:x"], "b": ["g:y"]})
    groups = assign_groups(base, cand, "g:")
    assert groups.of == {"a": "x", "b": "y"} and groups.moved == ["b"] and groups.tagged == 2
    assert assign_groups(None, cand, "g:").moved == []


# --- the numbers ------------------------------------------------------------------------------


def test_each_group_gets_its_own_paired_result() -> None:
    runs = _runs(HIDDEN)
    cmp, decision = _decide(runs, group_tag_prefix="segment:")
    consumer, enterprise = _row(decision, "consumer"), _row(decision, "enterprise")
    assert (consumer.n_paired, enterprise.n_paired) == (100, 30)
    assert consumer.baseline == pytest.approx(0.92) and consumer.candidate == pytest.approx(1.0)
    assert enterprise.baseline == pytest.approx(1.0) and enterprise.candidate == pytest.approx(
        2 / 3
    )
    assert enterprise.delta == pytest.approx(-1 / 3) and enterprise.net_cases == -10
    assert consumer.net_cases == 8
    assert enterprise.p_value == pytest.approx(mcnemar_exact(10, 0))
    assert consumer.p_value == pytest.approx(mcnemar_exact(0, 8))
    assert enterprise.test == cmp.metrics["m"].test
    # Holm over the two gated groups of the one gated metric
    expected = holm([consumer.p_value, enterprise.p_value])
    assert consumer.adjusted_p == pytest.approx(expected[0])
    assert enterprise.adjusted_p == pytest.approx(expected[1])


def test_rows_are_listed_per_metric_worst_delta_first() -> None:
    groups = {"a": (20, 0, 4, 6), "b": (20, 6, 0, 4), "c": (20, 2, 2, 6)}
    cmp, decision = _decide(_runs(groups), group_tag_prefix="segment:")
    assert [r.group for r in decision.groups] == ["b", "c", "a"]
    assert [r.delta for r in decision.groups] == sorted(r.delta for r in decision.groups)
    assert cmp.metrics["m"].n_paired == 90


def test_cases_with_no_group_tag_are_the_none_group() -> None:
    _, decision = _decide(
        _runs({"a": (15, 0, 0, 0), None: (15, 6, 0, 0)}), group_tag_prefix="segment:"
    )
    assert _row(decision, NO_GROUP).n_paired == 21
    assert _row(decision, NO_GROUP).net_cases == -6


def test_the_group_pass_rates_add_up_to_the_comparisons() -> None:
    runs = _runs({"a": (40, 3, 5, 12), "b": (25, 4, 1, 10), "c": (10, 0, 2, 3)})
    cmp, decision = _decide(runs, group_tag_prefix="segment:")
    mc = cmp.metrics["m"]
    total = sum(r.n_paired for r in decision.groups)
    assert total == mc.n_paired
    assert sum(r.baseline * r.n_paired for r in decision.groups) / total == pytest.approx(
        mc.baseline
    )
    assert sum(r.candidate * r.n_paired for r in decision.groups) / total == pytest.approx(
        mc.candidate
    )


# --- the gate ---------------------------------------------------------------------------------


def test_a_segment_the_average_hides_fails_the_gate() -> None:
    runs = _runs(HIDDEN)
    cmp, plain = _decide(runs)
    assert plain.exit_code == EXIT_PASS  # the metric as a whole has no significant drop
    assert cmp.metrics["m"].delta > -0.02
    _, decision = _decide(runs, group_tag_prefix="segment:", max_group_drop=0.05)
    assert decision.exit_code == EXIT_REGRESSION and decision.status == "fail"
    failed = _check(decision, "group: m / enterprise")
    assert failed.outcome == "fail"
    assert "group 'enterprise'" in failed.message and "-10 case(s)" in failed.message
    assert "a drop beyond 0.050 at α=0.05" in failed.message
    assert _check(decision, "group: m / consumer").outcome == "pass"
    assert any("enterprise" in reason for reason in decision.reasons)
    assert _row(decision, "enterprise").status == "fail"


def test_a_drop_over_the_limit_that_is_not_significant_passes_with_a_warning() -> None:
    # 4 of 12 cases lost: -33 points and over the limit, but p = 0.125 is no evidence at this size
    runs = _runs({"a": (60, 0, 0, 0), "small": (8, 4, 0, 0)})
    _, decision = _decide(runs, group_tag_prefix="segment:", max_group_drop=0.05)
    assert decision.exit_code == EXIT_PASS and decision.status == "warn"
    row = _row(decision, "small")
    assert row.over_limit and row.status == "pass"
    assert _check(decision, "group: m / small").outcome == "pass"
    warning = next(w for w in decision.warnings if "'small'" in w)
    assert "not distinguishable from noise at n=12" in warning


def test_the_estimate_rule_fails_on_the_size_of_the_drop_alone() -> None:
    runs = _runs({"a": (60, 0, 0, 0), "small": (8, 4, 0, 0)})
    _, decision = _decide(
        runs, group_tag_prefix="segment:", max_group_drop=0.05, group_rule="estimate"
    )
    assert decision.exit_code == EXIT_REGRESSION
    assert (
        "group_rule estimate: the drop alone decides"
        in _check(decision, "group: m / small").message
    )


def test_the_case_limit_counts_the_net_cases_a_group_lost() -> None:
    # enterprise loses 10 and gains 2: net -8
    runs = _runs({"consumer": (50, 0, 0, 0), "enterprise": (20, 10, 2, 0)})
    kwargs = {"group_tag_prefix": "segment:", "group_rule": "estimate", "max_drop": 0.9}
    _, ok = _decide(runs, max_group_drop_cases=8, **kwargs)
    assert ok.exit_code == EXIT_PASS and _row(ok, "enterprise").net_cases == -8
    _, over = _decide(runs, max_group_drop_cases=7, **kwargs)
    assert over.exit_code == EXIT_REGRESSION
    assert "a drop beyond 7 case(s)" in _check(over, "group: m / enterprise").message


def test_either_limit_being_over_is_enough() -> None:
    # -2 cases of 100 is -2 points: inside 5 points, outside 1 case
    runs = _runs({"big": (96, 2, 0, 2), "other": (30, 0, 0, 0)})
    kwargs = {"group_tag_prefix": "segment:", "group_rule": "estimate", "max_group_drop": 0.05}
    assert _decide(runs, **kwargs)[1].exit_code == EXIT_PASS
    _, both = _decide(runs, max_group_drop_cases=1, **kwargs)
    assert both.exit_code == EXIT_REGRESSION
    assert "a drop beyond 0.050 or 1 case(s)" in _check(both, "group: m / big").message


def test_groups_with_too_few_paired_cases_are_reported_and_not_gated() -> None:
    runs = _runs({"big": (40, 0, 0, 0), "tiny": (3, 6, 0, 0)})
    kwargs = {
        "group_tag_prefix": "segment:",
        "max_group_drop": 0.05,
        "group_rule": "estimate",
        "max_drop": 0.9,
    }
    _, decision = _decide(runs, **kwargs)
    tiny = _row(decision, "tiny")
    assert tiny.n_paired == 9 and tiny.status == "not gated" and tiny.adjusted_p is None
    assert tiny.note == "fewer than 10 paired cases"
    assert [c.name for c in decision.checks if c.name.startswith("group:")] == ["group: m / big"]
    assert decision.exit_code == EXIT_PASS
    # lowering the floor gates it
    _, gated = _decide(runs, min_group_cases=9, **kwargs)
    assert gated.exit_code == EXIT_REGRESSION


def test_a_group_too_small_to_gate_stays_out_of_the_correction() -> None:
    runs = _runs({"big": (40, 0, 12, 0), "tiny": (1, 3, 0, 0)})
    _, decision = _decide(runs, group_tag_prefix="segment:")
    big = _row(decision, "big")
    assert big.adjusted_p == pytest.approx(big.p_value)  # a family of one


def test_holm_runs_over_every_gated_group_and_every_gated_metric() -> None:
    base: dict[str, dict[str, bool | float | None]] = {}
    cand: dict[str, dict[str, bool | float | None]] = {}
    tags: dict[str, list[str]] = {}
    for g, (b, c) in {"a": (6, 0), "b": (2, 0)}.items():
        for i in range(30):
            cid = f"{g}{i}"
            lost_m, lost_n = i < b, i < c
            base[cid] = {"m": True, "n": True}
            cand[cid] = {"m": not lost_m, "n": not lost_n}
            tags[cid] = [f"segment:{g}"]
    runs = make_run(base, tags=tags), make_run(cand, tags=tags)
    cmp = compare_runs(*runs)
    decision = decide(cmp, GateConfig(metrics=["m", "n"], group_tag_prefix="segment:"), runs[1])
    rows = decision.groups
    assert len(rows) == 4
    raw = [r.p_value for r in rows]
    for r, p_adj in zip(rows, holm(raw), strict=True):
        assert r.adjusted_p == pytest.approx(p_adj)
    assert {(r.metric, r.group) for r in rows} == {(m, g) for m in ("m", "n") for g in ("a", "b")}


def test_the_group_rows_alone_change_no_verdict_without_a_limit() -> None:
    runs = _runs(HIDDEN)
    _, decision = _decide(runs, group_tag_prefix="segment:")
    assert decision.exit_code == EXIT_PASS and not decision.reasons
    assert [c.name for c in decision.checks] == ["max_drop: m"]
    assert len(decision.groups) == 2
    assert all(r.status == "reported" for r in decision.groups)


def test_nothing_tagged_is_said_so() -> None:
    runs = _runs({None: (40, 0, 0, 0)})
    _, decision = _decide(runs, group_tag_prefix="segment:")
    assert [r.group for r in decision.groups] == [NO_GROUP]
    assert any("no case carries a tag that starts with 'segment:'" in w for w in decision.warnings)


def test_a_case_that_changed_group_between_the_runs_is_a_warning() -> None:
    base, cand = _runs({"a": (30, 0, 0, 0)})
    moved = make_run(
        {r.case_id: {"m": True} for r in cand.results},
        tags={
            r.case_id: ["segment:b" if r.case_id.endswith("003") else "segment:a"]
            for r in cand.results
        },
        system="cand",
    )
    cmp = compare_runs(base, moved)
    decision = decide(
        cmp,
        GateConfig(metric="m", group_tag_prefix="segment:"),
        moved,
        groups=assign_groups(base, moved, "segment:"),
    )
    assert any("in another group in the baseline run" in w for w in decision.warnings)


def test_the_gate_cannot_decide_without_the_candidate_run() -> None:
    runs = _runs(HIDDEN)
    decision = decide(
        compare_runs(*runs), GateConfig(metric="m", group_tag_prefix="segment:"), None
    )
    assert decision.exit_code == EXIT_CANNOT_GATE
    assert "group_tag_prefix needs the candidate run" in decision.reasons[0]


def test_the_two_group_tag_error_surfaces_from_decide() -> None:
    base, cand = _runs({"a": (30, 0, 0, 0)})
    bad = make_run(
        {r.case_id: {"m": True} for r in cand.results},
        tags={r.case_id: ["segment:a", "segment:b"] for r in cand.results},
    )
    with pytest.raises(GroupTagError, match="more than one group"):
        decide(compare_runs(base, bad), GateConfig(metric="m", group_tag_prefix="segment:"), bad)


# --- continuous metrics and repeated trials ---------------------------------------------------


def _scores(groups: dict[str, tuple[list[float], list[float]]]) -> tuple[Run, Run]:
    base: dict[str, dict[str, bool | float | None]] = {}
    cand: dict[str, dict[str, bool | float | None]] = {}
    tags: dict[str, list[str]] = {}
    for g, (xs, ys) in groups.items():
        for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
            base[f"{g}{i}"], cand[f"{g}{i}"] = {"m": x}, {"m": y}
            tags[f"{g}{i}"] = [f"segment:{g}"]
    return make_run(base, tags=tags), make_run(cand, tags=tags)


def test_a_continuous_metric_uses_the_paired_bootstrap_in_each_group() -> None:
    xs = [0.8, 0.9, 0.7, 0.85, 0.9, 0.8, 0.75, 0.9, 0.95, 0.85, 0.8, 0.9]
    runs = _scores({"a": (xs, [x - 0.15 for x in xs]), "b": (xs, [x + 0.01 for x in xs])})
    _, decision = _decide(runs, group_tag_prefix="segment:", max_group_drop=0.05)
    a, b = _row(decision, "a"), _row(decision, "b")
    assert a.test == "paired bootstrap" and a.net_cases is None
    assert a.delta == pytest.approx(-0.15) and a.p_value < 0.01
    assert decision.exit_code == EXIT_REGRESSION
    assert _check(decision, "group: m / a").outcome == "fail"
    assert _check(decision, "group: m / b").outcome == "pass"
    assert b.status == "pass"


def test_the_case_limit_does_not_apply_to_a_continuous_metric() -> None:
    xs = [0.8] * 12
    runs = _scores({"a": (xs, [0.7] * 12)})
    _, decision = _decide(
        runs, group_tag_prefix="segment:", max_group_drop_cases=1, min_cases=10, max_drop=0.9
    )
    assert decision.exit_code == EXIT_PASS
    assert any("max_group_drop_cases counts pass/fail cases" in w for w in decision.warnings)


def test_trials_are_aggregated_before_the_groups_are_cut() -> None:
    cases = [f"g{i}" for i in range(72)]
    tags = {cid: ["segment:left" if i < 36 else "segment:right"] for i, cid in enumerate(cases)}
    base = _k({cid: [True, True, True] for cid in cases}, tags=tags, system="base")
    # right: a third of its cases fail every trial; left: every case passes
    cand = _k(
        {cid: [True] * 3 if i < 36 or i % 3 else [False] * 3 for i, cid in enumerate(cases)},
        tags=tags,
        system="cand",
    )
    cmp = compare_runs(base, cand, aggregate="mean")
    gate = GateConfig(metric="m", group_tag_prefix="segment:", max_group_drop=0.1)
    decision = decide(cmp, gate, cand)
    right = _row(decision, "right")
    assert right.n_paired == 36  # cases, not trials
    assert right.delta == pytest.approx(-1 / 3) and right.net_cases == pytest.approx(-12)
    assert right.test.startswith("sign-flip permutation")
    assert _check(decision, "group: m / right").outcome == "fail"
    assert _check(decision, "group: m / left").outcome == "pass"
    # all/any aggregation gives a pass/fail case and the exact McNemar test
    cmp_all = compare_runs(base, cand, aggregate="all")
    all_rows = decide(cmp_all, gate.model_copy(update={"aggregate": "all"}), cand).groups
    assert _row_of(all_rows, "right").p_value == pytest.approx(mcnemar_exact(12, 0))


def _row_of(rows, group: str):
    return next(r for r in rows if r.group == group)


# --- the report and the JSON ------------------------------------------------------------------


def test_the_report_shows_a_table_per_metric_worst_group_first() -> None:
    runs = _runs(HIDDEN)
    cmp, decision = _decide(runs, group_tag_prefix="segment:", max_group_drop=0.05)
    text = comparison_markdown(cmp, decision, ["m"], runs=runs, show=0)
    assert "Groups on **m**, worst first:" in text
    header = (
        "| Group | Paired cases | Baseline | Candidate | Δ | Cases | p | Holm-adjusted p | "
        "Verdict |"
    )
    assert header in text
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith("| enterprise |"))
    assert lines[first + 1].startswith("| consumer |")
    assert "| enterprise | 30 | 100.0% | 66.7% | -33.3 pts | -10 |" in text
    assert "| consumer | 100 | 92.0% | 100.0% | +8.0 pts | +8 |" in text
    assert lines[first].endswith("| ❌ fail |") and lines[first + 1].endswith("| ✅ pass |")


def test_the_report_lists_the_groups_it_did_not_gate() -> None:
    runs = _runs({"big": (40, 0, 0, 0), "tiny": (3, 6, 0, 0)})
    cmp, decision = _decide(runs, group_tag_prefix="segment:", max_group_drop=0.05)
    text = comparison_markdown(cmp, decision, ["m"], runs=runs, show=0)
    assert "Not gated (fewer than 10 paired cases): tiny" in text
    assert "| tiny | 9 |" in text and "| not gated |" in text


def test_the_report_shows_groups_with_no_limit_and_marks_no_verdict() -> None:
    runs = _runs(HIDDEN)
    cmp, decision = _decide(runs, group_tag_prefix="segment:")
    text = comparison_markdown(cmp, decision, ["m"], runs=runs, show=0)
    assert "Groups on **m**" in text and "| enterprise | 30 |" in text
    assert "❌" not in text.split("Groups on **m**")[1]


def test_the_report_marks_a_drop_that_is_over_the_limit_and_not_significant() -> None:
    runs = _runs({"a": (60, 0, 0, 0), "small": (8, 4, 0, 0)})
    cmp, decision = _decide(runs, group_tag_prefix="segment:", max_group_drop=0.05)
    text = comparison_markdown(cmp, decision, ["m"], runs=runs, show=0)
    assert "⚠️ over the limit, not significant" in text


def test_the_json_carries_the_rows_and_omits_them_when_groups_are_off() -> None:
    runs = _runs(HIDDEN)
    _, off = _decide(runs)
    assert "groups" not in json.loads(to_json(off))
    _, on = _decide(runs, group_tag_prefix="segment:", max_group_drop=0.05)
    rows = json.loads(to_json(on))["groups"]
    assert [r["group"] for r in rows] == ["enterprise", "consumer"]
    enterprise = rows[0]
    assert enterprise["metric"] == "m" and enterprise["n_paired"] == 30
    assert enterprise["net_cases"] == -10 and enterprise["status"] == "fail"
    assert enterprise["adjusted_p"] == pytest.approx(_row(on, "enterprise").adjusted_p)


# --- the CLI ----------------------------------------------------------------------------------


def _save(tmp_path: Path, name: str, run: Run) -> str:
    path = tmp_path / f"{name}.json"
    save_run(run, path)
    return str(path)


def test_the_cli_flags_set_the_groups(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base, cand = _runs(HIDDEN)
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    out = tmp_path / "out.json"
    argv = ["compare", *paths, "--metric", "m", "--min-cases", "30", "--gate", "--json", str(out)]
    assert main(argv) == EXIT_PASS
    assert main([*argv, "--group-tag-prefix", "segment:"]) == EXIT_PASS  # rows, no limit
    assert [r["group"] for r in json.loads(out.read_text("utf-8"))["gate"]["groups"]] == [
        "enterprise",
        "consumer",
    ]
    assert main([*argv, "--group-tag-prefix", "segment:", "--max-group-drop", "0.05"]) == (
        EXIT_REGRESSION
    )
    assert "group 'enterprise'" in capsys.readouterr().out
    assert main([*argv, "--group-tag-prefix", "segment:", "--max-group-drop-cases", "9"]) == (
        EXIT_REGRESSION
    )
    assert main([*argv, "--group-tag-prefix", "segment:", "--max-group-drop-cases", "10"]) == (
        EXIT_PASS
    )
    rule = ["--group-tag-prefix", "segment:", "--max-group-drop", "0.05", "--min-group-cases", "40"]
    assert main([*argv, *rule]) == EXIT_PASS  # enterprise has 30 cases: below the floor
    assert main([*argv, *rule[:4], "--group-rule", "estimate"]) == EXIT_REGRESSION


def test_the_cli_names_the_case_with_two_group_tags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, _ = _runs({"a": (30, 0, 0, 0)})
    bad = make_run(
        {r.case_id: {"m": True} for r in base.results},
        tags={r.case_id: ["segment:a", "segment:b"] for r in base.results},
    )
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", bad))
    argv = ["compare", *paths, "--metric", "m", "--gate", "--group-tag-prefix", "segment:"]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "case 'a-000' has 2 tags that start with 'segment:'" in err


def test_a_double_group_tag_in_the_baseline_exits_2_for_one_candidate_and_for_several(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, cand = _runs({"a": (30, 0, 0, 0)})
    bad = make_run(
        {r.case_id: {"m": True} for r in base.results},
        tags={r.case_id: ["segment:a", "segment:b"] for r in base.results},
        system="bad-base",
    )
    paths = (_save(tmp_path, "b", bad), _save(tmp_path, "c", cand), _save(tmp_path, "d", cand))
    gate = ["--metric", "m", "--gate", "--group-tag-prefix", "segment:"]
    for candidates in (paths[1:2], paths[1:]):
        assert main(["compare", paths[0], *candidates, *gate]) == 2
        err = capsys.readouterr().err
        assert "case 'a-000' has 2 tags that start with 'segment:'" in err


def test_a_case_that_moved_group_warns_the_same_for_one_candidate_and_for_several(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, cand = _runs({"a": (30, 0, 0, 0)})
    moved = make_run(
        {r.case_id: {"m": True} for r in cand.results},
        tags={
            r.case_id: ["segment:b" if r.case_id.endswith("003") else "segment:a"]
            for r in cand.results
        },
        system="cand",
    )
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", moved), _save(tmp_path, "d", moved))
    gate = ["--metric", "m", "--gate", "--min-cases", "30", "--group-tag-prefix", "segment:"]
    gate += ["--max-group-drop", "0.5"]
    warning = "1 paired case(s) are in another group in the baseline run"
    assert main(["compare", paths[0], paths[1], *gate]) == EXIT_PASS
    assert warning in capsys.readouterr().out
    assert main(["compare", paths[0], paths[1], paths[2], *gate]) == EXIT_PASS
    assert warning in capsys.readouterr().out


def test_a_group_flag_without_a_gate_is_a_usage_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    base, cand = _runs(HIDDEN)
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    assert main(["compare", *paths, "--group-tag-prefix", "segment:"]) == 2
    assert "--group-tag-prefix needs a gate" in capsys.readouterr().err
    assert main(["compare", *paths, "--metric", "m", "--max-group-drop", "0.1"]) == 2


def test_the_cli_takes_the_groups_from_the_suite_and_a_flag_overrides_them(
    tmp_path: Path,
) -> None:
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "name: x\ndataset: d.jsonl\nsystem: {target: 'ollama:m'}\n"
        "scorers:\n  - {name: m, type: regex}\n"
        "gate: {metric: m, min_cases: 30, group_tag_prefix: 'segment:', max_group_drop: 0.05}\n",
        "utf-8",
    )
    base, cand = _runs(HIDDEN)
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    argv = ["compare", *paths, "--suite", str(suite), "--gate"]
    assert main(argv) == EXIT_REGRESSION
    assert main([*argv, "--max-group-drop", "0.5"]) == EXIT_PASS


def test_a_matrix_corrects_the_groups_over_every_candidate(tmp_path: Path) -> None:
    base, strong = _runs({"a": (40, 0, 0, 0), "b": (20, 8, 0, 0)})
    _, weak = _runs({"a": (40, 0, 0, 0), "b": (25, 3, 0, 0)})
    paths = [_save(tmp_path, "b", base), _save(tmp_path, "s", strong), _save(tmp_path, "w", weak)]
    out = tmp_path / "out.json"
    argv = ["compare", *paths, "--metric", "m", "--min-cases", "30", "--gate", "--max-drop", "0.9"]
    argv += ["--group-tag-prefix", "segment:", "--max-group-drop", "0.05", "--json", str(out)]
    assert main(argv) == EXIT_REGRESSION
    gates = [e["gate"] for e in json.loads(out.read_text("utf-8"))["candidates"]]
    rows = [g["groups"] for g in gates]
    # the family is the two groups of each of the two candidates: four p-values, not two
    raw = [r["p_value"] for rs in rows for r in rs]
    assert len(raw) == 4
    assert [r["adjusted_p"] for rs in rows for r in rs] == pytest.approx(holm(raw))
    strong_b = next(r for r in rows[0] if r["group"] == "b")
    assert strong_b["adjusted_p"] == pytest.approx(4 * mcnemar_exact(8, 0))
    assert [g["exit_code"] for g in gates] == [EXIT_REGRESSION, EXIT_PASS]


def test_the_junit_file_has_a_testcase_per_gated_group_check(tmp_path: Path) -> None:
    base, cand = _runs(
        {"consumer": (40, 0, 0, 0), "enterprise": (20, 10, 0, 0), "tiny": (3, 1, 0, 0)}
    )
    paths = (_save(tmp_path, "b", base), _save(tmp_path, "c", cand))
    junit = tmp_path / "gate.xml"
    argv = [
        "compare",
        *paths,
        "--metric",
        "m",
        "--min-cases",
        "30",
        "--gate",
        "--junit",
        str(junit),
    ]
    argv += ["--group-tag-prefix", "segment:", "--max-group-drop", "0.05"]
    assert main(argv) == EXIT_REGRESSION
    suite = ET.parse(junit).getroot().find("testsuite")
    assert suite is not None
    cases = {c.get("name"): c for c in suite.findall("testcase")}
    assert set(cases) == {
        "max_drop: m",
        "group: m / consumer",
        "group: m / enterprise",
    }  # tiny is not gated
    assert cases["group: m / enterprise"].find("failure") is not None
    assert cases["group: m / consumer"].find("failure") is None
    props = {p.get("name"): p.get("value") for p in suite.iter("property")}
    assert props["gate.group_tag_prefix"] == "segment:"
    assert props["gate.max_group_drop"] == "0.05"
    assert props["gate.group_rule"] == "significant" and props["gate.min_group_cases"] == "10"

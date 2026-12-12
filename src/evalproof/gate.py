"""The CI gate: fail on a regression that is both large enough to matter and unlikely to be noise.

Exit codes are distinct so a pipeline can tell a quality regression from a budget breach
from a setup problem:

* ``0``  pass (possibly with warnings)
* ``1``  quality regression: drop >= ``max_drop`` and p < ``alpha`` (Holm-adjusted p when
  several metrics are gated); or more than ``max_new_failures`` cases newly failing; or an
  absolute check failed: a pass rate below ``min_pass_rate``, a ``must_pass`` case that did
  not pass (in every trial, when the runs repeat each case)
* ``3``  budget breach: candidate p95 latency or total cost over the limit
* ``4``  cannot gate: too few paired cases, metric missing, the dataset changed and a run predates
  per-case hashes, ``min_pass_rate`` on a metric with only continuous scores, ``aggregate`` all
  or any on a continuous metric, the runs were made with different tag filters (``--tags``,
  ``--exclude-tags``), the runs repeat each case a different number of times (refused
  before this module), or the judge's target, CLI, isolation or resolved model changed (unless
  the gate sets ``allow_judge_change``). A new judge CLI version only warns: it is advisory.
* ``2``  usage or configuration error (raised by the CLI, not here)

Cases added, removed or edited between the runs are left out of the comparison, with a warning;
the gate decides on the cases both runs share.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from evalproof.compare import Comparison, dataset_change_note
from evalproof.config import GateConfig
from evalproof.groups import (
    NO_GROUP,
    GroupRow,
    Groups,
    assign_groups,
    cases_text,
    group_rows,
)
from evalproof.models import Run
from evalproof.power import Power, estimate_power
from evalproof.rules import cases_for_non_inferiority, gain_p_value, lower_bound
from evalproof.stats import bonferroni_alpha, holm

EXIT_PASS = 0
EXIT_REGRESSION = 1
EXIT_USAGE = 2
EXIT_BUDGET = 3
EXIT_CANNOT_GATE = 4


@dataclass
class GateCheck:
    """One check the gate evaluated. ``name`` is stable and starts with the setting it applies
    (``max_drop: m``, ``min_pass_rate: m``, ``must_pass``), so a CI system can track it across
    runs. ``outcome`` is ``"pass"``, ``"fail"`` (a reason in ``decision.reasons``) or ``"error"``
    (the gate could not decide it). ``message`` is the reason text for a fail or an error, and
    what was measured for a pass."""

    name: str
    outcome: str  # "pass" | "fail" | "error"
    message: str


@dataclass
class RuleResult:
    """What one release rule (``min_gain`` or ``max_loss``) measured on one metric, for machines;
    the check of the same ``name`` has the sentence. ``lower_bound`` and ``confidence`` (the
    one-sided level of that bound) are set by ``max_loss`` and by ``min_gain`` with ``bound``;
    ``p_value`` (one-sided) and ``adjusted_p`` (Holm, when several are tested) by ``min_gain``
    with ``estimate``. ``cases_needed`` is ``max_loss``'s estimate of the paired cases that would
    show non-inferiority if the true delta were 0, at 80% power; only a failed ``max_loss``
    carries it, and not when the observed loss is already beyond the margin."""

    check: str
    metric: str
    rule: str  # "min_gain" | "max_loss"
    gain_rule: str | None  # "estimate" | "bound" for min_gain, None for max_loss
    margin: float
    delta: float
    passed: bool
    method: str
    lower_bound: float | None = None
    confidence: float | None = None
    p_value: float | None = None
    adjusted_p: float | None = None
    cases_needed: int | None = None


@dataclass
class GateDecision:
    status: str  # "pass" | "warn" | "fail"
    exit_code: int
    reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    # Holm-adjusted p-value per gated metric; empty when the gate checks one metric.
    adjusted_p: dict[str, float] = field(default_factory=dict)
    # How big a drop the suite can detect, per gated metric. Informational: it never changes the
    # status, the warnings or the exit code.
    power: dict[str, Power] = field(default_factory=dict)
    # Every check the gate evaluated, in order, passed or not. The failed ones are exactly
    # ``reasons``; a decision that could not be made (exit 4) holds one ``error`` check per reason.
    checks: list[GateCheck] = field(default_factory=list)
    # What each release rule measured; empty (and left out of the JSON) when the gate sets none.
    rules: list[RuleResult] = field(default_factory=list)
    # Each group's result on each gated metric, when the gate sets ``group_tag_prefix``; empty (and
    # left out of the JSON) otherwise.
    groups: list[GroupRow] = field(default_factory=list)


def refusal(message: str, name: str = "comparison") -> GateDecision:
    """A gate that cannot decide (exit 4) for one reason, as a decision."""
    return GateDecision(
        "fail", EXIT_CANNOT_GATE, [message], checks=[GateCheck(name, "error", message)]
    )


SHOW_IDS = 10


def _ids(ids: list[str]) -> str:
    shown = ", ".join(f"`{i}`" for i in ids[:SHOW_IDS])
    return shown + (f" and {len(ids) - SHOW_IDS} more" if len(ids) > SHOW_IDS else "")


def pass_counts(run: Run, name: str) -> tuple[int, int]:
    """``(passed, counted)`` for one scorer: every case with a decided binary score, and every
    errored case, which counts as a failure whatever the scorer made of its empty output."""
    passed = counted = 0
    for r in run.results:
        score = r.scores.get(name)
        if r.output.error:
            counted += 1
        elif score is not None and score.passed is not None:
            counted += 1
            passed += bool(score.passed)
    return passed, counted


def _only_continuous(run: Run, name: str) -> bool:
    scores = [r.scores[name] for r in run.results if name in r.scores]
    return any(s.value is not None for s in scores) and all(s.passed is None for s in scores)


def continuous_floor_problems(run: Run, gate: GateConfig) -> dict[str, str]:
    """``min_pass_rate`` metrics that cannot have a pass rate, by name: the run has scores for
    them, but only continuous ones (no pass/fail). A setup problem, not a regression."""
    return {
        name: (
            f"min_pass_rate needs a pass/fail metric, and {name!r} has only continuous "
            "scores: gate a pass/fail scorer (a retrieval scorer takes params.pass_threshold), "
            "or drop it from min_pass_rate"
        )
        for name in gate.pass_rate_floors
        if _only_continuous(run, name)
    }


def continuous_floors(run: Run, gate: GateConfig) -> list[str]:
    """The messages of ``continuous_floor_problems``."""
    return list(continuous_floor_problems(run, gate).values())


def absolute_check_results(run: Run, gate: GateConfig) -> tuple[list[GateCheck], list[str]]:
    """The checks that need no baseline, passed or failed, as ``(checks, warnings)``.

    ``min_pass_rate``: the run's pass rate on each metric it names. ``must_pass``: a case with
    one of the tags must pass every gated metric; erroring or being undecided is failing.
    Used by ``evalproof run --gate`` on its own run and by ``decide`` on the candidate. A
    metric ``continuous_floors`` names is skipped here; the callers refuse to gate on it."""
    checks: list[GateCheck] = []
    warnings: list[str] = []
    skip = set(continuous_floor_problems(run, gate))
    unit = "trials" if run.trials > 1 else "cases"
    for name, floor in gate.pass_rate_floors.items():
        if name in skip:
            continue
        label = f"min_pass_rate: {name}"
        passed, counted = pass_counts(run, name)
        if not counted:
            checks.append(
                GateCheck(
                    label,
                    "fail",
                    f"{name}: no case has a decided pass/fail score, so the pass rate is unknown",
                )
            )
            continue
        rate = passed / counted
        if rate < floor:
            text = (
                f"{name}: pass rate {rate:.3f} below the minimum {floor:.3f} "
                f"({passed}/{counted} {unit})"
            )
            checks.append(GateCheck(label, "fail", text))
        else:
            text = (
                f"{name}: pass rate {rate:.3f} meets the minimum {floor:.3f} "
                f"({passed}/{counted} {unit})"
            )
            checks.append(GateCheck(label, "pass", text))
    if gate.must_pass:
        wanted = set(gate.must_pass)
        carried = set().union(*(set(r.tags) for r in run.results))
        for tag in gate.must_pass:
            if tag not in carried:
                warnings.append(f"no case carries the must_pass tag {tag!r}")
        bad: list[str] = []
        checked: set[str] = set()
        binary_seen = False
        for r in run.results:
            if not wanted & set(r.tags):
                continue
            checked.add(r.case_id)
            verdicts = [r.scores.get(name) for name in gate.gated]
            binary_seen = binary_seen or any(
                s is not None and s.passed is not None for s in verdicts
            )
            # A failed pass/fail verdict, an undecided score or a missing one fails the case. A
            # continuous score with a value has no pass/fail of its own, so it neither passes nor
            # fails a must-pass case.
            # Every trial of a case is checked, so a case that fails one of its trials fails.
            if (
                r.output.error
                or any(s is None or s.value is None or s.passed is False for s in verdicts)
            ) and r.case_id not in bad:
                bad.append(r.case_id)
        if carried & wanted and not binary_seen:
            warnings.append(
                "must_pass needs a pass/fail gated metric; the gated metrics are continuous, "
                "so must_pass checked only for errors and undecided scores"
            )
        if bad:
            where = "in at least one trial " if run.trials > 1 else ""
            text = (
                f"{len(bad)} must-pass case(s) failed, errored or were undecided {where}on a "
                f"gated metric: {_ids(bad)}"
            )
            checks.append(GateCheck("must_pass", "fail", text))
        else:
            text = f"{len(checked)} must-pass case(s) checked, none failed, errored or undecided"
            checks.append(GateCheck("must_pass", "pass", text))
    return checks, warnings


def absolute_checks(run: Run, gate: GateConfig) -> tuple[list[str], list[str]]:
    """The absolute checks as ``(failures, warnings)``: the reasons of the checks that failed."""
    checks, warnings = absolute_check_results(run, gate)
    return [c.message for c in checks if c.outcome == "fail"], warnings


def _percent(level: float) -> str:
    return f"{100 * level:.4g}%"


def release_rules(
    cmp: Comparison,
    gate: GateConfig,
    *,
    candidates: int,
    adjusted_gain: dict[str, float] | None,
    seed: int,
) -> list[tuple[GateCheck, RuleResult]]:
    """The ``min_gain`` and ``max_loss`` checks, a pair for each metric that has one.

    The interval rules (``gain_rule: bound`` and ``max_loss``) read a one-sided bound at
    ``alpha`` divided by every gated metric and every candidate (Bonferroni: an interval has no
    step-down). ``gain_rule: estimate`` tests the one-sided p-value, Holm-corrected over the same
    metrics (``adjusted_gain`` carries a matrix comparison's adjustment over its candidates too)."""
    names = gate.gated
    alpha_one = bonferroni_alpha(gate.alpha, len(names) * candidates)
    gains, losses = gate.min_gains, gate.max_losses
    out: list[tuple[GateCheck, RuleResult]] = []

    adj_gain: dict[str, float] = {}
    many = len(names) > 1 or adjusted_gain is not None
    if gains and gate.gain_rule == "estimate":
        raw = [gain_p_value(cmp.metrics[n]) for n in names]
        adj = [adjusted_gain[n] for n in names] if adjusted_gain is not None else raw
        if adjusted_gain is None and many:
            adj = holm(raw)
        adj_gain = dict(zip(names, adj, strict=True))

    for name in names:
        mc = cmp.metrics[name]
        head = f"{name}: {mc.baseline:.3f} → {mc.candidate:.3f} (Δ {mc.delta:+.3f}"
        if name in gains:
            margin = gains[name]
            check = f"min_gain: {name}"
            if gate.gain_rule == "estimate":
                p, p_adj = gain_p_value(mc), adj_gain[name]
                p_text = f"one-sided {mc.test} p={p:.4f}"
                if many:
                    p_text += f", Holm-adjusted p={p_adj:.4f}"
                reached = mc.delta >= margin - 1e-9
                significant = p_adj < gate.alpha
                passed = reached and significant
                if passed:
                    text = (
                        f"{head}, {p_text}); a gain of at least {margin:.3f}, significant at "
                        f"α={gate.alpha}"
                    )
                elif not reached:
                    text = f"{head}, {p_text}) — below the required gain of {margin:.3f}"
                else:
                    text = (
                        f"{head}, {p_text}) — reaches the required gain of {margin:.3f}, but the "
                        f"improvement is not significant at α={gate.alpha}"
                    )
                result = RuleResult(
                    check,
                    name,
                    "min_gain",
                    "estimate",
                    margin,
                    mc.delta,
                    passed,
                    mc.test,
                    p_value=p,
                    adjusted_p=p_adj if many else None,
                )
            else:
                bound = lower_bound(mc, alpha_one, n_boot=gate.n_boot, seed=seed)
                passed = bound.lower >= margin - 1e-9
                how = (
                    f"{head}, lower bound {bound.lower:+.3f}, one-sided {_percent(bound.level)} "
                    f"{bound.method})"
                )
                text = (
                    f"{how}; the lower bound reaches the required gain of {margin:.3f}"
                    if passed
                    else f"{how} — the lower bound is below the required gain of {margin:.3f}"
                )
                result = RuleResult(
                    check,
                    name,
                    "min_gain",
                    "bound",
                    margin,
                    mc.delta,
                    passed,
                    bound.method,
                    lower_bound=bound.lower,
                    confidence=bound.level,
                )
        elif name in losses:
            margin = losses[name]
            check = f"max_loss: {name}"
            bound = lower_bound(mc, alpha_one, n_boot=gate.n_boot, seed=seed)
            passed = bound.lower > -margin
            needed = cases_for_non_inferiority(mc, margin, alpha_one)
            how = (
                f"{head}, lower bound {bound.lower:+.3f}, one-sided {_percent(bound.level)} "
                f"{bound.method})"
            )
            if passed:
                text = f"{how}; above −{margin:.3f}, so no loss of {margin:.3f} or more"
            else:
                text = (
                    f"{how} — not above −{margin:.3f}, so a loss of {margin:.3f} or more is not "
                    "ruled out"
                )
                if mc.delta <= -margin:
                    text += "; the observed loss is already beyond the margin"
                elif needed is not None and needed > mc.n_paired:
                    text += (
                        f"; the sample is too small to show it: about {needed} paired cases would "
                        "be needed if the true delta were 0 (80% power, an estimate), and this "
                        f"comparison has {mc.n_paired}"
                    )
                elif needed is not None:
                    text += (
                        f"; about {needed} paired cases would show it if the true delta were 0 "
                        f"(80% power, an estimate), and this comparison has {mc.n_paired}"
                    )
            result = RuleResult(
                check,
                name,
                "max_loss",
                None,
                margin,
                mc.delta,
                passed,
                bound.method,
                lower_bound=bound.lower,
                confidence=bound.level,
                # The text omits the estimate when the observed loss is already past the margin,
                # and the JSON agrees: more cases would not change that verdict.
                cases_needed=None if passed or mc.delta <= -margin else needed,
            )
        else:
            continue
        out.append((GateCheck(check, "pass" if passed else "fail", text), result))
    return out


def group_checks(
    cmp: Comparison,
    gate: GateConfig,
    groups: Groups,
    *,
    adjusted_group: dict[tuple[str, str], float] | None,
    seed: int,
) -> tuple[list[GateCheck], list[GroupRow], list[str]]:
    """The per-group results and, when the gate limits a group's drop, a check for each group of
    each gated metric that has enough paired cases: ``(checks, rows, warnings)``.

    A group is over the limit when its drop is beyond ``max_group_drop`` or its net cases lost are
    beyond ``max_group_drop_cases`` (either one). ``group_rule: significant`` fails it only when
    its Holm-adjusted p is below ``alpha``, the family being every gated group of every gated
    metric (``adjusted_group`` carries a matrix comparison's, which spans its candidates too);
    ``estimate`` fails it for the size of the drop alone. Groups with fewer than
    ``min_group_cases`` paired cases are rows with no verdict and no place in the family."""
    rows = group_rows(cmp.metrics, gate, groups, seed=seed)
    order = {name: i for i, name in enumerate(gate.gated)}
    rows.sort(key=lambda r: (order[r.metric], r.delta, r.group))
    checks: list[GateCheck] = []
    warnings: list[str] = []
    if groups.tagged == 0:
        warnings.append(
            f"no case carries a tag that starts with {gate.group_tag_prefix!r}, so every case is "
            f"in the group {NO_GROUP}"
        )
    if groups.moved:
        warnings.append(
            f"{len(groups.moved)} paired case(s) are in another group in the baseline run; the "
            f"candidate's tags are used: {_ids(groups.moved)}"
        )

    family = [r for r in rows if r.gated]
    if adjusted_group is not None:
        for r in family:
            r.adjusted_p = adjusted_group[(r.metric, r.group)]
    else:
        for r, p_adj in zip(family, holm([r.p_value for r in family]), strict=True):
            r.adjusted_p = p_adj
    many = len(family) > 1 or adjusted_group is not None
    if not gate.has_group_limits:
        return checks, rows, warnings

    drop, cases = gate.max_group_drop, gate.max_group_drop_cases
    limit = " or ".join(
        part
        for part in (
            f"{drop:.3f}" if drop is not None else "",
            f"{cases} case(s)" if cases is not None else "",
        )
        if part
    )
    if cases is not None:
        warnings.extend(
            f"max_group_drop_cases counts pass/fail cases, and {name!r} is continuous, so it was "
            "not checked on it"
            for name in gate.gated
            if name in cmp.metrics and cmp.metrics[name].kind == "continuous"
        )
    for r in rows:
        if not r.gated:
            r.status = "not gated"
            continue
        over = (drop is not None and -r.delta > drop + 1e-9) or (
            cases is not None and r.net_cases is not None and -r.net_cases > cases + 1e-9
        )
        r.over_limit = over
        adj = r.adjusted_p if r.adjusted_p is not None else r.p_value
        p_text = f"{r.test} p={r.p_value:.4f}"
        if many:
            p_text += f", Holm-adjusted p={adj:.4f}"
        net = f", {cases_text(r.net_cases)} case(s)" if r.net_cases is not None else ""
        head = (
            f"{r.metric} in group {r.group!r}: {r.baseline:.3f} → {r.candidate:.3f} "
            f"(Δ {r.delta:+.3f}{net}, n={r.n_paired}, {p_text})"
        )
        name = f"group: {r.metric} / {r.group}"
        if over and gate.group_rule == "estimate":
            r.status = "fail"
            text = f"{head} — a drop beyond {limit} (group_rule estimate: the drop alone decides)"
        elif over and adj < gate.alpha:
            r.status = "fail"
            text = f"{head} — a drop beyond {limit} at α={gate.alpha}"
        elif over:
            r.status = "pass"
            text = f"{head}; beyond {limit}, but not significant at α={gate.alpha}"
            warnings.append(
                f"{r.metric} in group {r.group!r} dropped {r.delta:+.3f}, beyond the {limit} "
                f"limit, but Holm-adjusted p={adj:.3f} ≥ α={gate.alpha}: not distinguishable from "
                f"noise at n={r.n_paired}. Add cases to the group before trusting either "
                "direction."
            )
        else:
            r.status = "pass"
            text = f"{head}; within the group limit of {limit}"
        checks.append(GateCheck(name, "fail" if r.status == "fail" else "pass", text))
    return checks, rows, warnings


def decide(
    cmp: Comparison,
    gate: GateConfig,
    candidate: Run | None = None,
    *,
    adjusted: dict[str, float] | None = None,
    adjusted_gain: dict[str, float] | None = None,
    candidates: int = 1,
    seed: int = 0,
    groups: Groups | None = None,
    adjusted_group: dict[tuple[str, str], float] | None = None,
) -> GateDecision:
    """Decide the gate. ``candidate`` is the candidate run; the absolute checks
    (``min_pass_rate``, ``must_pass``) need its scores, so a gate that sets one cannot be
    decided without it.

    A matrix comparison decides each candidate on its own but corrects the p-values for the whole
    set at once: it passes the Holm-adjusted p per gated metric as ``adjusted`` and the number of
    ``candidates``, which the power estimate divides alpha by as well. ``adjusted_gain`` is the
    same for the one-sided p-values of ``min_gain`` (``gain_rule: estimate``), and ``seed`` is the
    comparison's, for the bootstrap interval of a continuous metric under a release rule.

    A gate with ``group_tag_prefix`` also reads each case's group: ``groups`` is the assignment
    (made from the candidate's tags when left out), and ``adjusted_group`` the Holm-adjusted p per
    (metric, group) across a matrix comparison's candidates."""
    reasons: list[str] = []
    warnings: list[str] = []
    checks: list[GateCheck] = []

    def cannot(refused: list[GateCheck]) -> GateDecision:
        return GateDecision(
            "fail", EXIT_CANNOT_GATE, [c.message for c in refused], checks=list(refused)
        )

    refused: list[GateCheck] = []
    if not cmp.comparable:
        refused.append(
            GateCheck(
                "comparable",
                "error",
                "the dataset changed between the runs and one of them predates per-case hashes, "
                "so the cases that stayed the same cannot be told from the ones that changed: "
                "run `evalproof rehash BASELINE SUITE` (no model calls; it needs the cases the "
                "baseline scored unchanged), or re-run the baseline with evalproof 0.5 or newer",
            )
        )
    if not cmp.same_judge:
        changes = "; ".join(cmp.judge_changes) or "unrecorded"
        if gate.allow_judge_change:
            warnings.append(f"the judge changed between the runs (allowed): {changes}")
        else:
            refused.append(
                GateCheck(
                    "same_judge",
                    "error",
                    "the judge changed between the runs, so the scores are not comparable: "
                    f"{changes} (pass --allow-judge-change or set gate.allow_judge_change to "
                    "accept it)",
                )
            )
    if cmp.tag_filter_change:
        # A filter is invisible in the pull request's diff, unlike a dataset change, so a run
        # narrowed to some tags would otherwise be gated on that subset without anyone seeing it.
        refused.append(
            GateCheck(
                "same_tag_filter",
                "error",
                f"{cmp.tag_filter_change}, so the gate would decide on a subset of the cases: "
                "make both runs with the same --tags and --exclude-tags (or with neither)",
            )
        )
    if gate.has_absolute_checks and candidate is None:
        refused.append(
            GateCheck(
                "candidate_run",
                "error",
                "min_pass_rate and must_pass need the candidate run, which was not given",
            )
        )
    if gate.group_tag_prefix is not None and candidate is None and groups is None:
        refused.append(
            GateCheck(
                "candidate_run",
                "error",
                "group_tag_prefix needs the candidate run, which was not given: a case's group "
                "is read from its tags",
            )
        )
    if candidate is not None:
        refused.extend(
            GateCheck(f"min_pass_rate: {name}", "error", text)
            for name, text in continuous_floor_problems(candidate, gate).items()
        )
    refused.extend(
        GateCheck(
            f"aggregate: {name}",
            "error",
            f"aggregate {cmp.aggregate} needs a pass/fail metric, and {name!r} has only "
            "continuous scores: use aggregate mean for it (or gate a pass/fail scorer)",
        )
        for name in gate.gated
        if name in cmp.aggregate_ignored
    )
    if refused:
        return cannot(refused)
    warnings.extend(cmp.judge_warnings)
    if cmp.system_changes:
        warnings.append(f"the system under test changed: {'; '.join(cmp.system_changes)}")
    names = gate.gated
    if not names:  # a config built without validation must not pass by gating nothing
        return cannot([GateCheck("metrics", "error", "no metric to gate")])
    unusable: list[GateCheck] = []
    for name in names:
        found = cmp.metrics.get(name)
        if found is None:
            unusable.append(
                GateCheck(
                    f"paired scores: {name}", "error", f"metric {name!r} has no paired scores"
                )
            )
        elif found.n_paired < gate.min_cases:
            unusable.append(
                GateCheck(
                    f"min_cases: {name}",
                    "error",
                    f"only {found.n_paired} paired cases for {name!r}; the gate needs "
                    f"{gate.min_cases} (add cases to the dataset, or lower gate.min_cases)",
                )
            )
    if unusable:
        return cannot(unusable)

    exit_code = EXIT_PASS

    def record(check: GateCheck, code: int = EXIT_REGRESSION) -> None:
        """Every check goes through here, so a reason always has its check and the other way
        round. A regression outranks a budget breach in the exit code."""
        nonlocal exit_code
        checks.append(check)
        if check.outcome == "fail":
            reasons.append(check.message)
            exit_code = code if code == EXIT_REGRESSION else (exit_code or code)

    # One metric is gated on its own p-value, exactly as before. Several are corrected for
    # testing the whole set, so adding a metric to the gate cannot make a false failure likelier.
    many = len(names) > 1 or adjusted is not None
    if adjusted is not None:
        adjusted_ps = [adjusted[name] for name in names]
    else:
        raw = [cmp.metrics[name].p_value for name in names]
        adjusted_ps = holm(raw) if many else raw

    for name, p_adj in zip(names, adjusted_ps, strict=True):
        mc = cmp.metrics[name]
        if mc.undecided:
            warnings.append(f"{mc.undecided} paired case(s) had an undecided {name!r} verdict")

        drop_big = mc.delta <= -gate.max_drop
        significant = p_adj < gate.alpha
        drop_check = f"max_drop: {name}"
        if drop_big and significant:
            p_text = f"{mc.test} p={mc.p_value:.4f}"
            if many:
                p_text += f", Holm-adjusted p={p_adj:.4f}"
            record(
                GateCheck(
                    drop_check,
                    "fail",
                    f"{name}: {mc.baseline:.3f} → {mc.candidate:.3f} (Δ {mc.delta:+.3f}, "
                    f"95% CI [{mc.ci_low:+.3f}, {mc.ci_high:+.3f}], {p_text}) — "
                    f"a drop beyond {gate.max_drop:.3f} at α={gate.alpha}",
                )
            )
            continue
        p_text = f"{mc.test} p={mc.p_value:.4f}"
        if many:
            p_text += f", Holm-adjusted p={p_adj:.4f}"
        record(
            GateCheck(
                drop_check,
                "pass",
                f"{name}: {mc.baseline:.3f} → {mc.candidate:.3f} (Δ {mc.delta:+.3f}, "
                f"95% CI [{mc.ci_low:+.3f}, {mc.ci_high:+.3f}], {p_text}); no drop beyond "
                f"{gate.max_drop:.3f} that is significant at α={gate.alpha}",
            )
        )
        if drop_big:
            p_text = f"p={mc.p_value:.3f}"
            if many:
                p_text = f"Holm-adjusted p={p_adj:.3f} (raw p={mc.p_value:.3f})"
            warnings.append(
                f"{name} dropped {mc.delta:+.3f}, beyond the {gate.max_drop:.3f} threshold, but "
                f"{p_text} ≥ α={gate.alpha}: not distinguishable from noise "
                f"at n={mc.n_paired}. "
                "Add cases before trusting either direction."
            )
        elif mc.delta < 0 and significant:
            p_text = f"p={mc.p_value:.4f}"
            if many:
                p_text = f"Holm-adjusted p={p_adj:.4f}, raw p={mc.p_value:.4f}"
            warnings.append(
                f"{name} dropped {mc.delta:+.3f} (significant, {p_text}) but within "
                f"the {gate.max_drop:.3f} tolerance"
            )

    rules: list[RuleResult] = []
    if gate.has_decision_rules:
        for check, result in release_rules(
            cmp, gate, candidates=candidates, adjusted_gain=adjusted_gain, seed=seed
        ):
            record(check)
            rules.append(result)

    group_rows_out: list[GroupRow] = []
    if gate.group_tag_prefix is not None:
        if groups is None and candidate is not None:
            groups = assign_groups(None, candidate, gate.group_tag_prefix)
        if groups is not None:
            group_found, group_rows_out, group_notes = group_checks(
                cmp, gate, groups, adjusted_group=adjusted_group, seed=seed
            )
            for check in group_found:
                record(check)
            warnings.extend(group_notes)

    if gate.max_new_failures is not None:
        for name in names:
            mc = cmp.metrics[name]
            if mc.kind == "continuous":
                warnings.append(
                    f"max_new_failures counts pass/fail cases, and {name!r} is continuous, so "
                    "it was not checked on it"
                )
                continue
            # A metric averaged over trials has no single failure per case: it counts the
            # cases that passed by majority in the baseline and no longer do.
            how = " by majority of their trials" if mc.kind == "rate" else ""
            if len(mc.regressed) > gate.max_new_failures:
                text = (
                    f"{name}: {len(mc.regressed)} case(s) newly failing{how}, more than the "
                    f"{gate.max_new_failures} allowed: {_ids(mc.regressed)}"
                )
                outcome = "fail"
            else:
                text = (
                    f"{name}: {len(mc.regressed)} case(s) newly failing{how}, within the "
                    f"{gate.max_new_failures} allowed"
                )
                outcome = "pass"
            record(GateCheck(f"max_new_failures: {name}", outcome, text))
    if candidate is not None and gate.has_absolute_checks:
        absolute, notes = absolute_check_results(candidate, gate)
        for check in absolute:
            record(check)
        warnings.extend(notes)

    if gate.max_p95_latency_ms is not None:
        p95, limit = cmp.candidate.p95_latency_ms, gate.max_p95_latency_ms
        over = p95 > limit
        record(
            GateCheck(
                "max_p95_latency_ms",
                "fail" if over else "pass",
                f"p95 latency {p95:.0f} ms exceeds {limit:.0f} ms"
                if over
                else f"p95 latency {p95:.0f} ms is within {limit:.0f} ms",
            ),
            EXIT_BUDGET,
        )
    if gate.max_cost_usd is not None:
        cost, cap = cmp.candidate.cost_usd, gate.max_cost_usd
        over = cost > cap
        record(
            GateCheck(
                "max_cost_usd",
                "fail" if over else "pass",
                f"cost ${cost:.4f} exceeds ${cap:.4f}"
                if over
                else f"cost ${cost:.4f} is within ${cap:.4f}",
            ),
            EXIT_BUDGET,
        )

    if cmp.candidate.errors > cmp.baseline.errors:
        warnings.append(f"system errors rose from {cmp.baseline.errors} to {cmp.candidate.errors}")
    note = dataset_change_note(cmp)
    if note:
        warnings.append(note)

    # The estimate shares alpha among the gated metrics, and among the candidates of a matrix.
    # The exact floor uses the whole alpha: Holm can pass a metric at a raw p up to alpha itself.
    alpha_used = gate.alpha / (candidates * len(names))
    power = {
        name: estimate_power(cmp.metrics[name], gate.max_drop, alpha_used, floor_alpha=gate.alpha)
        for name in names
    }
    status = "fail" if exit_code else ("warn" if warnings else "pass")
    return GateDecision(
        status,
        exit_code,
        reasons,
        warnings,
        dict(zip(names, adjusted_ps, strict=True)) if many else {},
        power,
        checks,
        rules,
        group_rows_out,
    )

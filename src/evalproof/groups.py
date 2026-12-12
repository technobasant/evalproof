"""Per-group results: how the candidate did on each slice of the cases (a segment, a language, a
customer tier), read from the case tags.

A case's group is its tag that starts with ``group_tag_prefix``, with the prefix removed
(``segment:`` turns ``segment:enterprise`` into ``enterprise``). A case with no such tag is in
the group ``(none)``. A case with two such tags has no single group, which is a data error the
caller turns into a usage error that names the case.

The numbers come from the same paired values the comparison tested (``case_values``), so a
group's baseline and candidate rates are the comparison's own, cut by group. The test per group
is the one the comparison used for the whole metric: exact McNemar for a pass/fail metric, the
paired bootstrap for a continuous one, the sign-flip test over trials. Holm's correction over
every group and gated metric is applied by the gate (``gate.group_checks``)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from evalproof.compare import MetricComparison
from evalproof.config import GateConfig
from evalproof.models import Run
from evalproof.stats import mcnemar_exact, paired_bootstrap, sign_flip_test

NO_GROUP = "(none)"


def cases_text(net: float) -> str:
    """A net number of cases with its sign: whole for pass/fail, a tenth for a pass rate."""
    return f"{net:+.0f}" if abs(net - round(net)) < 1e-9 else f"{net:+.1f}"


class GroupTagError(ValueError):
    """A case carries two tags with the group prefix, so it has no single group."""


@dataclass
class Groups:
    """The groups of one comparison: ``of`` maps a case id to its group in the candidate run
    (the dataset as it is now). ``moved`` lists the paired cases whose group in the baseline run
    was another one; ``tagged`` counts the candidate's cases that carry a group tag."""

    prefix: str
    of: dict[str, str] = field(default_factory=dict)
    moved: list[str] = field(default_factory=list)
    tagged: int = 0


def case_groups(run: Run, prefix: str) -> dict[str, str]:
    """The group of every case of ``run``: the first tag that starts with ``prefix``, with the
    prefix removed, else ``(none)``. Raises ``GroupTagError`` for a case with two such tags."""
    out: dict[str, str] = {}
    for r in run.results:
        if r.case_id in out:
            continue  # the trials of a case carry the same tags
        matching = [t for t in r.tags if t.startswith(prefix)]
        if len(matching) > 1:
            raise GroupTagError(
                f"case {r.case_id!r} has {len(matching)} tags that start with {prefix!r} "
                f"({', '.join(matching)}), so it is in more than one group: give it one"
            )
        out[r.case_id] = (matching[0][len(prefix) :] or NO_GROUP) if matching else NO_GROUP
    return out


def assign_groups(baseline: Run | None, candidate: Run, prefix: str) -> Groups:
    """The groups of a comparison, from the candidate's tags; the baseline's are read too when
    given, to catch a case that moved between groups and a case with two group tags in either."""
    mine = case_groups(candidate, prefix)
    theirs = case_groups(baseline, prefix) if baseline is not None else {}
    tagged = sum(
        1 for r in candidate.results if r.trial == 0 and any(t.startswith(prefix) for t in r.tags)
    )
    moved = sorted(cid for cid, g in mine.items() if cid in theirs and theirs[cid] != g)
    return Groups(prefix, mine, moved, tagged)


@dataclass
class GroupRow:
    """One group's result on one gated metric. ``net_cases`` is the candidate's passes minus the
    baseline's (negative: cases lost), None for a continuous metric. ``adjusted_p`` is Holm's over
    the gated groups; ``status`` is ``pass``, ``fail``, ``not gated`` (fewer paired cases than
    ``min_group_cases``, said in ``note``) or ``reported`` (the gate sets no group limit).
    ``over_limit`` marks a drop beyond a limit, which under ``group_rule: significant`` fails only
    when significant."""

    metric: str
    group: str
    n_paired: int
    baseline: float
    candidate: float
    delta: float
    net_cases: float | None
    p_value: float
    test: str
    gated: bool
    adjusted_p: float | None = None
    status: str = "reported"
    over_limit: bool = False
    note: str = ""


def _p_value(
    mc: MetricComparison, a: list[float], c: list[float], gate: GateConfig, seed: int
) -> tuple[float, str]:
    """``(p, test name)`` of one group, by the test the comparison used for the whole metric."""
    if mc.kind == "binary":
        regressed = sum(1 for x, y in zip(a, c, strict=True) if x > y)
        improved = sum(1 for x, y in zip(a, c, strict=True) if y > x)
        return mcnemar_exact(regressed, improved), mc.test
    if mc.trials > 1:
        diffs = [y - x for x, y in zip(a, c, strict=True)]
        grid = mc.trials if mc.kind == "rate" else None
        flip = sign_flip_test(diffs, grid=grid, seed=seed)
        if flip.method == "exact":
            return flip.p_value, "sign-flip permutation (exact)"
        return flip.p_value, f"sign-flip permutation (Monte Carlo, {flip.draws})"
    boot = paired_bootstrap(a, c, n_boot=gate.n_boot, alpha=gate.alpha, seed=seed)
    return boot.p_value, "paired bootstrap"


def group_rows(
    cmp_metrics: dict[str, MetricComparison], gate: GateConfig, groups: Groups, *, seed: int
) -> list[GroupRow]:
    """A row per group per gated metric, unsorted and with no verdict yet."""
    rows: list[GroupRow] = []
    for name in gate.gated:
        mc = cmp_metrics.get(name)
        if mc is None:
            continue
        if not mc.case_values:
            raise ValueError(
                f"the comparison of {name!r} does not keep its paired values, which a per-group "
                "result needs: build it with compare_runs"
            )
        by_group: dict[str, list[tuple[float, float]]] = defaultdict(list)
        for cid, x, y in mc.case_values:
            by_group[groups.of.get(cid, NO_GROUP)].append((x, y))
        for group, pairs in by_group.items():
            a = [x for x, _ in pairs]
            c = [y for _, y in pairs]
            n = len(pairs)
            p, test = _p_value(mc, a, c, gate, seed)
            rows.append(
                GroupRow(
                    metric=name,
                    group=group,
                    n_paired=n,
                    baseline=sum(a) / n,
                    candidate=sum(c) / n,
                    delta=sum(c) / n - sum(a) / n,
                    net_cases=None if mc.kind == "continuous" else sum(c) - sum(a),
                    p_value=p,
                    test=test,
                    gated=n >= gate.min_group_cases,
                    note=(
                        ""
                        if n >= gate.min_group_cases
                        else f"fewer than {gate.min_group_cases} paired cases"
                    ),
                )
            )
    return rows

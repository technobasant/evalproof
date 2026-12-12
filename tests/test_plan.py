"""``evalproof plan freeze | show`` and ``compare --plan``: the rule fixed before the candidate."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from evalproof.cli import main
from evalproof.gate import EXIT_CANNOT_GATE, EXIT_PASS
from evalproof.importers._common import imported_case_hash
from evalproof.plan import Plan, PlanError, freeze_plan, load_plan, write_plan
from evalproof.runner import save_run
from tests.conftest import make_run

EARLIER = "2000-01-01T00:00:00+00:00"
LATER = "2999-01-01T00:00:00+00:00"
N = 30


def _suite(tmp_path: Path, gate: str = "gate: {metric: m, min_cases: 10}\n") -> Path:
    data = tmp_path / "data.jsonl"
    data.write_text(
        "".join(json.dumps({"id": f"c-{i:03d}", "input": f"q{i}"}) + "\n" for i in range(N)),
        encoding="utf-8",
    )
    suite = tmp_path / "suite.yaml"
    suite.write_text(
        "name: x\ndataset: data.jsonl\nsystem: {target: 'ollama:m'}\n"
        "scorers:\n  - {name: m, type: regex}\n" + gate,
        encoding="utf-8",
    )
    return suite


def _freeze(tmp_path: Path, *extra: str) -> Path:
    plan = tmp_path / "plans" / "p.json"
    assert main(["plan", "freeze", str(_suite(tmp_path)), "--out", str(plan), *extra]) == 0
    return plan


def _runs(
    tmp_path: Path,
    plan: Plan,
    *,
    started: str = LATER,
    drop: str | None = None,
    change: str | None = None,
    imported: bool = False,
) -> tuple[str, str]:
    ids = [c.id for c in plan.cases if c.id != drop]
    hashes = {c.id: (c.imported_hash if imported else c.content_hash) for c in plan.cases}
    if change:
        hashes[change] = "other"
    outcomes: dict[str, dict[str, bool | float | None]] = {i: {"m": True} for i in ids}
    base = make_run(outcomes, system="base")
    cand = make_run(outcomes, system="cand", content_hashes=hashes, case_hashes=hashes)
    cand.info.started_at = started
    if imported:
        cand.info.environment["imported_from"] = "other-tool"
    paths = (tmp_path / "b.json", tmp_path / "c.json")
    save_run(base, paths[0])
    save_run(cand, paths[1])
    return str(paths[0]), str(paths[1])


def test_freeze_records_the_rule_the_suite_and_the_cases(tmp_path: Path) -> None:
    plan_path = _freeze(tmp_path, "--note", "release 42")
    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    plan = load_plan(plan_path)
    assert raw["format_version"] == 1
    assert raw["created_at"].endswith("+00:00")
    assert raw["note"] == "release 42"
    assert plan.gate["metric"] == "m" and len(plan.gate_sha256) == 64
    assert len(plan.cases) == N and plan.cases[0].id == "c-000"
    assert plan.suite_hash and plan.dataset_hash and len(plan.sha256) == 64
    assert raw["seed"] == 0 and plan.seed == 0  # compare's own default


def test_freeze_outside_git_leaves_git_out(tmp_path: Path) -> None:
    if (
        subprocess.run(["git", "-C", str(tmp_path), "rev-parse"], capture_output=True)
    ).returncode == 0:
        pytest.skip("the temporary folder is inside a git repository")
    assert "git" not in json.loads(_freeze(tmp_path).read_text(encoding="utf-8"))


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_freeze_in_git_records_the_commit_and_dirty(tmp_path: Path) -> None:
    subprocess.run(["git", "-C", str(tmp_path), "init", "-q"], check=True)
    subprocess.run(
        ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t",
         "commit", "-q", "--allow-empty", "-m", "x"],
        check=True,
    )  # fmt: skip
    git = load_plan(_freeze(tmp_path)).git
    assert git is not None and len(git.commit) == 40 and git.dirty  # the suite is untracked


def test_freeze_refuses_to_overwrite_and_a_suite_without_a_gate(tmp_path: Path) -> None:
    plan = _freeze(tmp_path)
    with pytest.raises(PlanError, match="already exists"):
        write_plan(load_plan(plan), plan)
    assert main(["plan", "freeze", str(tmp_path / "suite.yaml"), "--out", str(plan)]) == 2
    bare = _suite(tmp_path / "nogate" if (tmp_path / "nogate").mkdir() is None else tmp_path, "")
    assert main(["plan", "freeze", str(bare), "--out", str(tmp_path / "x.json")]) == 2


def test_freeze_takes_other_cases_with_dataset(tmp_path: Path) -> None:
    other = tmp_path / "other.jsonl"
    other.write_text('{"id": "z-1", "input": "hi"}\n{"id": "z-2", "input": "yo"}\n', "utf-8")
    plan = load_plan(_freeze(tmp_path, "--dataset", str(other)))
    assert [c.id for c in plan.cases] == ["z-1", "z-2"]
    assert plan.cases[0].imported_hash == imported_case_hash("z-1", "hi")


def test_show_prints_the_plan_and_refuses_an_edited_one(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_path = _freeze(tmp_path, "--note", "release 42")
    capsys.readouterr()
    assert main(["plan", "show", str(plan_path)]) == 0
    out = capsys.readouterr().out
    assert "release 42" in out and f"{N} cases" in out and "matches the file" in out
    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    raw["gate"]["max_drop"] = 0.5
    plan_path.write_text(json.dumps(raw), encoding="utf-8")
    assert main(["plan", "show", str(plan_path)]) == 2
    assert "edited after it was frozen" in capsys.readouterr().err
    assert main(["plan", "show", str(tmp_path / "missing.json")]) == 2


def test_compare_with_the_plan_gates_and_names_the_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_path = _freeze(tmp_path, "--note", "release 42")
    plan = load_plan(plan_path)
    base, cand = _runs(tmp_path, plan)
    out = tmp_path / "out.json"
    capsys.readouterr()
    assert (
        main(["compare", base, cand, "--plan", str(plan_path), "--gate", "--json", str(out)]) == 0
    )
    text = capsys.readouterr().out
    assert f"sha256 `{plan.sha256}`" in text and "release 42" in text
    assert "Rule fixed before the candidate ran: yes" in text
    block = json.loads(out.read_text(encoding="utf-8"))["plan"]
    assert block["sha256"] == plan.sha256 and block["rule_fixed_before_candidate"] == "yes"
    assert "late_note" not in block


def test_the_gate_cannot_change_at_decision_time(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_path = _freeze(tmp_path)
    base, cand = _runs(tmp_path, load_plan(plan_path))
    argv = ["compare", base, cand, "--plan", str(plan_path)]
    assert main([*argv, "--gate", "--max-drop", "0.5"]) == 2
    assert "--max-drop cannot be used with --plan" in capsys.readouterr().err
    assert main([*argv, "--gate", "--min-gain", "0.1"]) == 2
    assert main([*argv]) == 2  # no --gate
    other = _suite(tmp_path, "gate: {metric: m, min_cases: 10, max_drop: 0.5}\n")
    assert main([*argv, "--gate", "--suite", str(other)]) == 2
    assert "differs from the one frozen" in capsys.readouterr().err
    same = _suite(tmp_path)
    assert main([*argv, "--gate", "--suite", str(same)]) == EXIT_PASS
    assert main(["compare", base, cand, "--metric", "m", "--allow-late-plan"]) == 2


def test_the_plan_is_for_one_candidate(tmp_path: Path) -> None:
    plan_path = _freeze(tmp_path)
    base, cand = _runs(tmp_path, load_plan(plan_path))
    assert main(["compare", base, cand, cand, "--plan", str(plan_path), "--gate"]) == 2


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"drop": "c-004"}, "1 not in the run (`c-004`)"),
        ({"change": "c-007"}, "1 with other content (`c-007`)"),
    ],
)
def test_other_cases_than_the_plan_cannot_be_gated(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kwargs: dict[str, str], message: str
) -> None:
    plan_path = _freeze(tmp_path)
    base, cand = _runs(tmp_path, load_plan(plan_path), **kwargs)
    assert main(["compare", base, cand, "--plan", str(plan_path), "--gate"]) == EXIT_CANNOT_GATE
    assert message in capsys.readouterr().out


def test_a_candidate_that_ran_before_the_plan_is_refused_unless_allowed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_path = _freeze(tmp_path)
    base, cand = _runs(tmp_path, load_plan(plan_path), started=EARLIER)
    argv = ["compare", base, cand, "--plan", str(plan_path), "--gate"]
    assert main(argv) == EXIT_CANNOT_GATE
    assert "plan frozen after the candidate run started" in capsys.readouterr().out
    out = tmp_path / "late.json"
    assert main([*argv, "--allow-late-plan", "--json", str(out)]) == EXIT_PASS
    text = capsys.readouterr().out
    assert "Rule fixed before the candidate ran: no (allowed late)" in text
    assert "plan frozen after the candidate run started" in text
    block = json.loads(out.read_text(encoding="utf-8"))["plan"]
    assert block["late_note"] == "plan frozen after the candidate run started"
    assert block["rule_fixed_before_candidate"] == "no (allowed late)"


def test_an_imported_run_is_not_verifiable_but_still_matched_on_its_cases(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_path = _freeze(tmp_path)
    plan = load_plan(plan_path)
    base, cand = _runs(tmp_path, plan, started=EARLIER, imported=True)
    argv = ["compare", base, cand, "--plan", str(plan_path), "--gate"]
    assert main(argv) == EXIT_PASS  # started "before" the plan, yet nothing to refuse
    text = capsys.readouterr().out
    assert "Rule fixed before the candidate ran: not verifiable" in text
    assert "run time of an imported run cannot be checked" in text
    base, cand = _runs(tmp_path, plan, imported=True, change="c-001")
    assert main(argv) == EXIT_CANNOT_GATE
    assert "with other content (`c-001`)" in capsys.readouterr().out


def test_the_plan_fixes_the_seed_and_covers_it_with_the_sha256(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_path = _freeze(tmp_path, "--seed", "7")
    capsys.readouterr()
    assert load_plan(plan_path).seed == 7
    assert main(["plan", "show", str(plan_path)]) == 0
    assert "seed          7" in capsys.readouterr().out
    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    raw["seed"] = 8  # the bootstrap draws are part of the decision
    plan_path.write_text(json.dumps(raw), encoding="utf-8")
    assert main(["plan", "show", str(plan_path)]) == 2
    assert "edited after it was frozen" in capsys.readouterr().err


def test_compare_with_a_plan_uses_the_plans_seed_and_refuses_the_flag(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_path = _freeze(tmp_path, "--seed", "7")
    plan = load_plan(plan_path)
    # a score, not a pass/fail, so the bootstrap draws show in the interval
    scores = {c.id: {"m": 0.3 + 0.017 * (i % 11) + 0.003 * i} for i, c in enumerate(plan.cases)}
    moved = {k: {"m": v["m"] + 0.002 * (i % 5)} for i, (k, v) in enumerate(scores.items())}
    hashes = {c.id: c.content_hash for c in plan.cases}
    base = make_run(scores, system="base")  # type: ignore[arg-type]
    cand = make_run(moved, system="cand", content_hashes=hashes, case_hashes=hashes)  # type: ignore[arg-type]
    cand.info.started_at = LATER
    paths = [tmp_path / "b.json", tmp_path / "c.json"]
    save_run(base, paths[0])
    save_run(cand, paths[1])
    b, c = str(paths[0]), str(paths[1])
    suite = str(tmp_path / "suite.yaml")

    def comparison(*argv: str) -> dict[str, object]:
        out = tmp_path / "out.json"
        assert main(["compare", b, c, "--gate", "--json", str(out), *argv]) == 0
        return json.loads(out.read_text(encoding="utf-8"))["comparison"]  # type: ignore[no-any-return]

    by_plan = comparison("--plan", str(plan_path))
    assert by_plan == comparison("--suite", suite, "--seed", "7")
    assert by_plan != comparison("--suite", suite)  # seed 0
    capsys.readouterr()
    assert main(["compare", b, c, "--plan", str(plan_path), "--gate", "--seed", "7"]) == 2
    err = capsys.readouterr().err
    assert "--seed cannot be used with --plan: the gate settings and the seed come from" in err


def test_a_plan_with_a_key_it_does_not_have_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_path = _freeze(tmp_path)
    base, cand = _runs(tmp_path, load_plan(plan_path))
    raw = json.loads(plan_path.read_text(encoding="utf-8"))
    raw["approved_by"] = "someone"  # the sha256 does not cover it, so it must not be accepted
    plan_path.write_text(json.dumps(raw), encoding="utf-8")
    capsys.readouterr()
    assert main(["plan", "show", str(plan_path)]) == 2
    assert "keys a plan does not have (approved_by)" in capsys.readouterr().err
    assert main(["compare", base, cand, "--plan", str(plan_path), "--gate"]) == 2
    assert "keys a plan does not have (approved_by)" in capsys.readouterr().err
    # inside a case, too
    raw = json.loads(_freeze_again(tmp_path).read_text(encoding="utf-8"))
    raw["cases"][0]["note"] = "x"
    nested = tmp_path / "nested.json"
    nested.write_text(json.dumps(raw), encoding="utf-8")
    assert main(["plan", "show", str(nested)]) == 2
    assert "cases.0.note" in capsys.readouterr().err


def _freeze_again(tmp_path: Path) -> Path:
    plan = tmp_path / "plans" / "again.json"
    assert main(["plan", "freeze", str(tmp_path / "suite.yaml"), "--out", str(plan)]) == 0
    return plan


def test_a_plan_without_min_gain_leaves_gain_rule_out_and_loads_back(tmp_path: Path) -> None:
    assert "gain_rule" not in load_plan(_freeze(tmp_path)).gate
    gated = _suite(tmp_path, "gate: {metric: m, min_cases: 10, min_gain: 0.1}\n")
    out = tmp_path / "gain.json"
    assert main(["plan", "freeze", str(gated), "--out", str(out)]) == 0
    assert load_plan(out).gate["gain_rule"] == "estimate"


def test_freeze_plan_is_deterministic_for_one_moment(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from evalproof.config import load_config

    suite = _suite(tmp_path)
    when = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
    one = freeze_plan(load_config(suite), suite, now=when)
    two = freeze_plan(load_config(suite), suite, now=when)
    assert one.created_at == "2026-01-02T03:04:05+00:00" and one.sha256 == two.sha256


def _table(
    path: Path, system: str, passing: int, *, changed: str | None = None, skip: str = ""
) -> str:
    """A results table in the generic long layout, one row per case, as another tool would
    export it. ``changed`` gives that case other input text and ``skip`` leaves a case out."""
    rows = [
        {
            "id": f"c-{i:03d}",
            "system": system,
            "metric": "m",
            "input": "edited" if f"c-{i:03d}" == changed else f"q{i}",
            "output": "x",
            "passed": i < passing,
        }
        for i in range(N)
        if f"c-{i:03d}" != skip
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def _import_table(tmp_path: Path, name: str, table: str, system: str) -> str:
    out = tmp_path / f"{name}.json"
    argv = ["import", "jsonl", table, "--system", system, "--out", str(out), "--quiet"]
    assert main(argv) == 0
    return str(out)


def test_a_run_imported_from_a_table_is_matched_on_the_plans_cases_and_its_time_is_not_verifiable(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_path = _freeze(tmp_path)
    base = _import_table(tmp_path, "base", _table(tmp_path / "a.jsonl", "a", 20), "a")
    cand = _import_table(tmp_path, "cand", _table(tmp_path / "b.jsonl", "b", 24), "b")
    out = tmp_path / "out.json"
    capsys.readouterr()
    argv = ["compare", base, cand, "--plan", str(plan_path), "--gate", "--json", str(out)]
    assert main(argv) == EXIT_PASS
    text = capsys.readouterr().out
    assert "Rule fixed before the candidate ran: not verifiable" in text
    assert "run time of an imported run cannot be checked" in text
    block = json.loads(out.read_text(encoding="utf-8"))["plan"]
    assert block["rule_fixed_before_candidate"] == "not verifiable"
    # The same table with one case's input edited is another case, found by its imported hash.
    edited = _table(tmp_path / "e.jsonl", "b", 24, changed="c-005")
    cand = _import_table(tmp_path, "edited", edited, "b")
    assert main(["compare", base, cand, "--plan", str(plan_path), "--gate"]) == EXIT_CANNOT_GATE
    assert "with other content (`c-005`)" in capsys.readouterr().out
    # And a case left out of the table is named too.
    short = _table(tmp_path / "s.jsonl", "b", 24, skip="c-029")
    cand = _import_table(tmp_path, "short", short, "b")
    assert main(["compare", base, cand, "--plan", str(plan_path), "--gate"]) == EXIT_CANNOT_GATE
    assert "1 not in the run (`c-029`)" in capsys.readouterr().out

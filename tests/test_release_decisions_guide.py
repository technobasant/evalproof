"""The release-decisions guide (docs/guides/release-decisions.md) and its example
(examples/release-decisions): every command the guide shows runs on the committed fixtures, with
the exit code the guide gives, and the lines the guide prints are the lines the commands print.

The runs are made in-process on a copy of the example. Nothing calls a model or the network."""

from __future__ import annotations

import importlib.util
import json
import re
import shlex
import shutil
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from evalproof import __version__
from evalproof.cli import main
from evalproof.gate import EXIT_CANNOT_GATE, EXIT_PASS, EXIT_REGRESSION, EXIT_USAGE

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "release-decisions"
GUIDE = (ROOT / "docs" / "guides" / "release-decisions.md").read_text(encoding="utf-8")
# the guide breaks long commands with a backslash at the end of a line
GUIDE_FLAT = re.sub(r"\\\n\s*", "", GUIDE)
JSON_PAGE = (ROOT / "docs" / "reference" / "compare-json.md").read_text(encoding="utf-8")

Step = Callable[..., tuple[int, str]]


@pytest.fixture
def work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A copy of the example to work in, as the guide says to."""
    dest = tmp_path / "release-decisions"
    shutil.copytree(EXAMPLE, dest, ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.chdir(dest)
    path = sys.path.copy()
    try:
        yield dest
    finally:
        sys.path[:] = path
        sys.modules.pop("replay", None)  # the suite imported it from its own directory


@pytest.fixture
def step(work: Path, capsys: pytest.CaptureFixture[str]) -> Step:
    """Run a command exactly as the guide prints it: ``(exit code, stdout and stderr)``."""

    def run(command: str, *extra: str) -> tuple[int, str]:
        assert command in GUIDE_FLAT, f"the guide does not show: {command}"
        argv = shlex.split(command)
        assert argv[0] == "evalproof"
        code = main([*argv[1:], *extra])
        captured = capsys.readouterr()
        return code, captured.out + captured.err

    return run


def listed(output: str, *lines: str) -> None:
    """Each line is in the command's output and in the guide."""
    for line in lines:
        assert line in output, f"the command does not print: {line}"
        assert line in GUIDE, f"the guide does not show: {line}"


def documented(block: dict[str, Any]) -> None:
    for key in block:
        assert f"| `{key}` |" in JSON_PAGE, f"compare-json.md has no row for {key!r}"


def _json(path: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


BASELINE = "evalproof run suite-prompt.yaml --out runs/prompt-v1.json --quiet --show 0"


def test_a_prompt_change_that_gains_enough_passes(step: Step) -> None:
    assert step(BASELINE)[0] == EXIT_PASS
    code, out = step(
        'evalproof plan freeze suite-prompt.yaml --out plans/prompt.json --note "release 42: '
        'prompt v2 should gain at least 10 points"'
    )
    assert code == EXIT_PASS
    listed(
        out,
        "froze the gate, 300 case(s) and the suite in plans/prompt.json",
        "  suite         suite-prompt.yaml",
        "  scoring hash  6f8e8d5c85f0090d (judge, scorers and seed)",
        "  dataset       cases.jsonl (hash 00267ba2cf764f80, 300 cases)",
        "  seed          0",
        "  gate sha256   f3fb702902d49b82f379c0f3676b8e52453d9b3b796e121881b8464aef3db309",
        "  note          release 42: prompt v2 should gain at least 10 points",
    )
    assert "min_gain=0.1, gain_rule=estimate" in out
    # the time and the plan's own sha256 change with every freeze: the version after the time
    # is the one this release is, and the guide shows that one
    created = re.search(r"^  created_at    \S+ \(evalproof (\S+)\)$", out, re.MULTILINE)
    assert created is not None and created.group(1) == __version__
    assert re.search(
        rf"^  created_at    \S+ \(evalproof {re.escape(__version__)}\)$", GUIDE, re.MULTILINE
    ), f"the guide shows another evalproof version than {__version__}"
    assert (
        step(
            "evalproof run suite-prompt.yaml --system python:replay:prompt_v2 "
            "--out runs/prompt-v2.json --quiet --show 0"
        )[0]
        == EXIT_PASS
    )
    code, out = step(
        "evalproof compare runs/prompt-v1.json runs/prompt-v2.json "
        "--plan plans/prompt.json --gate --show 0"
    )
    assert code == EXIT_PASS
    listed(
        out,
        "- Rule fixed before the candidate ran: yes",
        "- Judge, scorers and seed as when the plan was frozen: yes",
        "| **queue** | 75.0% | 86.3% | +11.3 pts [+7.0, +15.7] | exact McNemar | 0.0000 |",
        "| min_gain (estimate) | queue | ≥ +10.0 pts | +11.3 pts | "
        "one-sided exact McNemar p=0.0000 | ✅ pass |",
    )


def test_a_cheaper_model_on_a_small_set_fails_with_the_cases_it_would_take(
    step: Step, work: Path
) -> None:
    assert (
        step(
            "evalproof plan freeze suite-model-small.yaml --out plans/model-small.json "
            '--note "move to the small model, 5 points of loss allowed"'
        )[0]
        == EXIT_PASS
    )
    assert (
        step(
            "evalproof run suite-model-small.yaml --out runs/large-small-set.json --quiet --show 0"
        )[0]
        == EXIT_PASS
    )
    assert (
        step(
            "evalproof run suite-model-small.yaml --system python:replay:small "
            "--out runs/small-small-set.json --quiet --show 0"
        )[0]
        == EXIT_PASS
    )
    compare = (
        "evalproof compare runs/large-small-set.json runs/small-small-set.json "
        "--plan plans/model-small.json --gate --show 0"
    )
    code, out = step(compare)
    assert code == EXIT_REGRESSION
    assert "the sample is too small to show it" in out
    assert "about 186 paired cases would be needed" in out
    listed(
        out,
        "| **queue** | 87.5% | 85.0% | -2.5 pts [-10.0, +5.0] | exact McNemar | 1.0000 |",
        "| max_loss | queue | loss < 5.0 pts | -2.5 pts | "
        "lower bound -11.8 pts (one-sided 95%, Newcombe interval) | ❌ fail |",
    )

    # the rule's numbers, for machines
    code, _ = step(compare, "--json", "small.json")
    assert code == EXIT_REGRESSION
    data = _json("small.json")
    (rule,) = data["gate"]["rules"]
    assert rule["check"] == "max_loss: queue"
    assert rule["passed"] is False
    assert rule["cases_needed"] == 186
    assert rule["lower_bound"] == pytest.approx(-0.1184, abs=5e-5)
    assert data["plan"]["rule_fixed_before_candidate"] == "yes"
    documented(rule)
    documented(data["plan"])

    # the gate without the rule passes the same two runs, with a warning
    code, out = step(
        "evalproof compare runs/large-small-set.json runs/small-small-set.json "
        "--metric queue --max-drop 0.02 --gate --show 0"
    )
    assert code == EXIT_PASS
    assert "pass with warnings" in out


def test_the_cheaper_model_passes_on_the_full_set(step: Step) -> None:
    assert (
        step(
            "evalproof plan freeze suite-model.yaml --out plans/model.json "
            '--note "move to the small model, 5 points of loss allowed"'
        )[0]
        == EXIT_PASS
    )
    assert step("evalproof run suite-model.yaml --out runs/large.json --quiet --show 0")[0] == 0
    assert (
        step(
            "evalproof run suite-model.yaml --system python:replay:small "
            "--out runs/small.json --quiet --show 0"
        )[0]
        == EXIT_PASS
    )
    code, out = step(
        "evalproof compare runs/large.json runs/small.json --plan plans/model.json --gate --show 0"
    )
    assert code == EXIT_PASS
    assert "about" not in out.split("| Rule |", 1)[0]  # no case count when the rule held
    listed(
        out,
        "| max_loss | queue | loss < 5.0 pts | -1.3 pts | "
        "lower bound -4.1 pts (one-sided 95%, Newcombe interval) | ✅ pass |",
    )


def test_a_segment_that_gets_worse_fails_the_gate_the_average_passes(step: Step) -> None:
    assert step(BASELINE)[0] == EXIT_PASS
    assert (
        step(
            "evalproof plan freeze suite-segments.yaml --out plans/segments.json "
            '--note "release 43: prompt v3, no segment may lose more than 5 points"'
        )[0]
        == EXIT_PASS
    )
    assert (
        step(
            "evalproof run suite-segments.yaml --system python:replay:prompt_v3 "
            "--out runs/prompt-v3.json --quiet --show 0"
        )[0]
        == EXIT_PASS
    )
    compare = (
        "evalproof compare runs/prompt-v1.json runs/prompt-v3.json "
        "--plan plans/segments.json --gate --show 0"
    )
    code, out = step(compare)
    assert code == EXIT_REGRESSION
    listed(
        out,
        "| **queue** | 75.0% | 82.3% | +7.3 pts [+2.7, +12.0] | exact McNemar | 0.0038 |",
        "| free | 60 | 75.0% | 60.0% | -15.0 pts | -9 | 0.0117 | 0.0151 | ❌ fail |",
        "| team | 120 | 75.0% | 85.0% | +10.0 pts | +12 | 0.0075 | 0.0151 | ✅ pass |",
        "| enterprise | 120 | 75.0% | 90.8% | +15.8 pts | +19 | 0.0002 | 0.0005 | ✅ pass |",
    )
    _, _ = step(compare, "--json", "seg.json")
    groups = _json("seg.json")["gate"]["groups"]
    assert [g["group"] for g in groups] == ["free", "team", "enterprise"]
    assert [g["status"] for g in groups] == ["fail", "pass", "pass"]
    documented(groups[0])

    code, out = step(
        "evalproof compare runs/prompt-v1.json runs/prompt-v3.json "
        "--metric queue --max-drop 0.02 --gate --show 0"
    )
    assert code == EXIT_PASS
    assert "Groups on" not in out


def _quiet_run(capsys: pytest.CaptureFixture[str], system: str, out: str) -> None:
    """A candidate run the guide does not print as such (the guide's runs use other file names)."""
    argv = ["run", "suite-prompt.yaml", "--system", f"python:replay:{system}", "--out", out]
    assert main([*argv, "--quiet", "--show", "0"]) == EXIT_PASS
    capsys.readouterr()


def test_a_plan_cannot_be_overwritten_overridden_edited_or_used_for_a_matrix(
    step: Step, work: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert step(BASELINE)[0] == EXIT_PASS
    freeze = "evalproof plan freeze suite-prompt.yaml --out plans/prompt.json"
    assert step(freeze)[0] == EXIT_PASS
    _quiet_run(capsys, "prompt_v2", "runs/prompt-v2.json")
    _quiet_run(capsys, "prompt_v3", "runs/prompt-v3.json")

    code, out = step(freeze)
    assert code == EXIT_USAGE
    listed(
        out,
        "evalproof: error: plans/prompt.json already exists: "
        "a plan is frozen once; write a new file",
    )
    code, out = step(
        "evalproof compare runs/prompt-v1.json runs/prompt-v2.json "
        "--plan plans/prompt.json --min-gain 0.05 --gate --show 0"
    )
    assert code == EXIT_USAGE
    listed(
        out,
        "evalproof: error: --min-gain cannot be used with --plan: "
        "the gate settings come from the plan",
    )
    # a plan fixes the rule for one candidate
    matrix = [
        "compare",
        "runs/prompt-v1.json",
        "runs/prompt-v2.json",
        "runs/prompt-v3.json",
        "--plan",
        "plans/prompt.json",
        "--gate",
        "--show",
        "0",
    ]
    assert main(matrix) == EXIT_USAGE
    assert "--plan takes one candidate run" in capsys.readouterr().err
    assert "--plan takes one candidate run" in GUIDE
    # a plan that was edited after it was written is not read
    plan = _json("plans/prompt.json")
    plan["note"] = "a different note"
    Path("plans/prompt.json").write_text(json.dumps(plan), encoding="utf-8")
    code, _ = step(
        "evalproof compare runs/prompt-v1.json runs/prompt-v2.json "
        "--plan plans/prompt.json --gate --show 0"
    )
    assert code == EXIT_USAGE


def test_a_plan_frozen_after_the_run_is_refused_unless_allowed(step: Step) -> None:
    assert step(BASELINE)[0] == EXIT_PASS
    assert (
        step(
            "evalproof run suite-prompt.yaml --system python:replay:prompt_v3 "
            "--out runs/late.json --quiet --show 0"
        )[0]
        == EXIT_PASS
    )
    time.sleep(1.1)  # the run's start and the plan's time are both to the second
    assert (
        step(
            "evalproof plan freeze suite-prompt.yaml --out plans/late.json "
            '--note "frozen after the run"'
        )[0]
        == EXIT_PASS
    )
    code, out = step(
        "evalproof compare runs/prompt-v1.json runs/late.json --plan plans/late.json "
        "--gate --show 0"
    )
    assert code == EXIT_CANNOT_GATE
    assert "plan frozen after the candidate run started" in out
    assert "pass --allow-late-plan to gate anyway" in out
    allowed = (
        "evalproof compare runs/prompt-v1.json runs/late.json --plan plans/late.json "
        "--allow-late-plan --gate --show 0"
    )
    code, out = step(allowed)
    assert code == EXIT_REGRESSION
    listed(
        out,
        "- Rule fixed before the candidate ran: no (allowed late)",
        "- ⚠️ plan frozen after the candidate run started",
        "- queue: 0.750 → 0.823 (Δ +0.073, one-sided exact McNemar p=0.0019) — "
        "below the required gain of 0.100",
    )
    code, _ = step(allowed, "--json", "late-gate.json")
    assert code == EXIT_REGRESSION
    plan = _json("late-gate.json")["plan"]
    assert plan["rule_fixed_before_candidate"] == "no (allowed late)"
    assert "late_note" in plan
    documented(plan)


def test_the_data_files_are_what_generate_py_writes(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "release_decisions_generate", EXAMPLE / "generate.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.main(tmp_path)

    def rows(path: Path) -> list[dict[str, Any]]:
        lines = path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    for name in ("cases.jsonl", "cases-small.jsonl"):
        assert rows(tmp_path / name) == rows(EXAMPLE / name)
    assert json.loads((tmp_path / "answers.json").read_text(encoding="utf-8")) == json.loads(
        (EXAMPLE / "answers.json").read_text(encoding="utf-8")
    )


def test_the_fixtures_have_the_rates_the_guide_gives() -> None:
    cases = [
        json.loads(line)
        for line in (EXAMPLE / "cases.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    answers = json.loads((EXAMPLE / "answers.json").read_text(encoding="utf-8"))
    assert len(cases) == 300
    tags = [tag for case in cases for tag in case["tags"]]
    assert {t: tags.count(t) for t in set(tags)} == {
        "segment:enterprise": 120,
        "segment:team": 120,
        "segment:free": 60,
    }
    right = {
        system: sum(answers[c["id"]][system] == c["reference"] for c in cases)
        for system in ("prompt_v1", "prompt_v2", "prompt_v3", "large", "small")
    }
    assert right == {
        "prompt_v1": 225,
        "prompt_v2": 259,
        "prompt_v3": 247,
        "large": 255,
        "small": 251,
    }
    small = (EXAMPLE / "cases-small.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["id"] for line in small] == [c["id"] for c in cases[:40]]


def test_a_run_scored_under_another_seed_is_refused_by_the_plan(step: Step, work: Path) -> None:
    assert step(BASELINE)[0] == EXIT_PASS
    assert step("evalproof plan freeze suite-prompt.yaml --out plans/prompt.json")[0] == EXIT_PASS
    # the two shell lines the guide shows
    seeded = 'echo "seed: 7" >> suite-seed.yaml'
    assert "cp suite-prompt.yaml suite-seed.yaml" in GUIDE and seeded in GUIDE
    shutil.copy("suite-prompt.yaml", "suite-seed.yaml")
    with Path("suite-seed.yaml").open("a", encoding="utf-8") as handle:
        handle.write("seed: 7\n")
    run = (
        "evalproof run suite-seed.yaml --system python:replay:prompt_v2 "
        "--out runs/seed-7.json --quiet --show 0"
    )
    assert step(run)[0] == EXIT_PASS
    compare = (
        "evalproof compare runs/prompt-v1.json runs/seed-7.json --plan plans/prompt.json "
        "--gate --show 0"
    )
    code, out = step(compare)
    assert code == EXIT_CANNOT_GATE
    listed(
        out,
        "- the judge, scorers or seed changed after the plan was frozen: the candidate run "
        "`runs/seed-7.json` has scoring hash `3816f0a1797517d5`, the plan has `6f8e8d5c85f0090d`",
    )
    code, _ = step(compare, "--allow-late-plan")  # a late plan is not what is wrong
    assert code == EXIT_CANNOT_GATE

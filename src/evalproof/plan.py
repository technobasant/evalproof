"""A decision rule fixed before the candidate runs: ``evalproof plan freeze | show`` and
``compare --plan``.

``freeze`` writes the gate settings, the seed of the comparison, the scoring fingerprint (judge,
scorers and seed of the suite), the dataset fingerprint and the case list to a file that carries
its own sha256, so the rule cannot be edited unnoticed. ``compare --plan`` reads the gate and the
seed from that file, and refuses a candidate that ran before the plan existed or on other cases
than the plan froze, and a baseline or candidate that was scored with another judge, scorers or
seed. Nothing here makes a model call.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError

from evalproof._version import __version__
from evalproof.config import SuiteConfig, scoring_fingerprint
from evalproof.dataset import DatasetError, canonical_json, content_hash, load_dataset
from evalproof.dataset import dataset_hash as hash_dataset
from evalproof.importers import import_cases
from evalproof.importers._common import imported_case_hash
from evalproof.models import Case, Run

PLAN_FORMAT_VERSION = 1
# The seed ``compare`` uses when none is given: the plan records it so the bootstrap and the
# sign-flip draws of the comparison are the same whoever reruns it.
DEFAULT_SEED = 0

FIXED_YES = "yes"
FIXED_LATE = "no (allowed late)"
FIXED_UNKNOWN = "not verifiable"
SCORING_SAME = "yes"
SCORING_UNKNOWN = "not verifiable"
LATE_NOTE = "plan frozen after the candidate run started"

SHOW_IDS = 5


class PlanError(ValueError):
    """A plan that cannot be written or trusted: a usage error (exit 2)."""


class PlanCase(BaseModel):
    # A key the format does not have is refused (here and in the other plan models): a plan's
    # sha256 covers the fields below, so anything else in the file would ride along unchecked.
    model_config = ConfigDict(extra="forbid")

    id: str
    content_hash: str
    # The hash an importer gives the case (ids and inputs as recorded), which is what an
    # imported run carries; a run made by evalproof carries ``content_hash``.
    imported_hash: str


class GitState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    commit: str
    dirty: bool


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format_version: int = PLAN_FORMAT_VERSION
    created_at: str
    evalproof_version: str
    gate: dict[str, Any]
    gate_sha256: str
    seed: int
    suite: str
    # ``scoring_fingerprint`` of the suite: the judge, scorers and seed, which both runs of a
    # comparison must have been scored with. The system is not in it, so the candidate can differ.
    scoring_hash: str
    dataset_path: str
    dataset_hash: str
    cases: list[PlanCase]
    git: GitState | None = None
    note: str | None = None
    sha256: str = ""


def _sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()


def _digest(plan: Plan) -> str:
    """The sha256 over every field but ``sha256`` itself."""
    return _sha256(plan.model_dump(mode="json", exclude={"sha256"}, exclude_none=True))


def _git(directory: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(directory), *args],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    return done.stdout.strip()


def git_state(directory: Path) -> GitState | None:
    """The commit and whether the working tree has changes (untracked files count), or None
    outside git or without a git binary: a plan is never refused for that."""
    try:
        commit = _git(directory, "rev-parse", "HEAD")
        dirty = bool(_git(directory, "status", "--porcelain"))
    except (OSError, subprocess.SubprocessError):
        return None
    return GitState(commit=commit, dirty=dirty)


def _read_cases(path: Path, *, any_format: bool) -> list[Case]:
    try:
        return load_dataset(path)
    except DatasetError:
        if not any_format:
            raise
    return import_cases("auto", path).cases


def freeze_plan(
    cfg: SuiteConfig,
    suite_path: str | Path,
    *,
    dataset: str | Path | None = None,
    note: str | None = None,
    seed: int = DEFAULT_SEED,
    now: datetime | None = None,
) -> Plan:
    """The plan for ``cfg``: its gate, the comparison's ``seed``, fingerprints and cases as they
    are now."""
    if cfg.gate is None:
        raise PlanError(f"{suite_path} has no gate block: there is no rule to freeze")
    data_path = Path(dataset) if dataset else cfg.resolve(cfg.dataset)
    cases = sorted(_read_cases(data_path, any_format=dataset is not None), key=lambda c: c.id)
    gate = cfg.gate.model_dump(mode="json")
    if not cfg.gate.min_gains:
        # ``gain_rule`` only says how a required gain is shown, and a gate that is given one
        # without ``min_gain`` is refused: leave the default out so the plan loads back.
        gate.pop("gain_rule", None)
    plan = Plan(
        created_at=(now or datetime.now(UTC)).isoformat(timespec="seconds"),
        evalproof_version=__version__,
        gate=gate,
        gate_sha256=_sha256(gate),
        seed=seed,
        suite=str(suite_path),
        scoring_hash=scoring_fingerprint(cfg),
        dataset_path=str(data_path),
        dataset_hash=hash_dataset(cases),
        cases=[
            PlanCase(
                id=c.id,
                content_hash=content_hash(c),
                imported_hash=imported_case_hash(c.id, c.input),
            )
            for c in cases
        ],
        git=git_state(Path(cfg.base_dir)),
        note=note,
    )
    plan.sha256 = _digest(plan)
    return plan


def write_plan(plan: Plan, path: str | Path) -> None:
    """Write ``plan`` as JSON; an existing file is never overwritten, since a frozen rule that
    can be replaced in place is not frozen."""
    target = Path(path)
    if target.exists():
        raise PlanError(f"{target} already exists: a plan is frozen once; write a new file")
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(plan.model_dump(mode="json", exclude_none=True), indent=2)
    target.write_text(text + "\n", encoding="utf-8", newline="\n")


def load_plan(path: str | Path) -> Plan:
    """Read a plan and check its own sha256; a file edited since it was frozen is refused."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"plan not found: {target}")
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PlanError(f"{target} is not a plan file: {exc}") from exc
    version = data.get("format_version") if isinstance(data, dict) else None
    if version != PLAN_FORMAT_VERSION:
        raise PlanError(
            f"{target} has plan format_version {version!r}; this evalproof reads "
            f"{PLAN_FORMAT_VERSION}"
        )
    try:
        plan = Plan.model_validate(data)
    except ValidationError as exc:
        extra = [
            ".".join(str(part) for part in err["loc"])
            for err in exc.errors()
            if err["type"] == "extra_forbidden"
        ]
        if extra:
            raise PlanError(
                f"{target} has keys a plan does not have ({', '.join(extra)}): nothing outside "
                "the sha256 may be added to a plan"
            ) from exc
        raise PlanError(f"{target} is not a valid plan: {exc.error_count()} problem(s)") from exc
    if _sha256(plan.gate) != plan.gate_sha256 or _digest(plan) != plan.sha256:
        raise PlanError(f"{target} was edited after it was frozen: its sha256 does not match")
    return plan


@dataclass
class PlanCheck:
    """``problem`` is why the candidate cannot be gated by the plan (exit 4), or None.
    ``scoring`` says whether both runs were scored with the plan's judge, scorers and seed:
    ``yes``, or ``not verifiable`` when a run carries no scoring hash."""

    problem: str | None
    fixed_first: str
    late_note: str | None = None
    scoring: str = SCORING_UNKNOWN


def _some(ids: list[str]) -> str:
    shown = ", ".join(f"`{i}`" for i in ids[:SHOW_IDS])
    return shown + (f" and {len(ids) - SHOW_IDS} more" if len(ids) > SHOW_IDS else "")


def _parse_time(text: str) -> datetime | None:
    try:
        when = datetime.fromisoformat(text)
    except ValueError:
        return None
    return when if when.tzinfo else when.replace(tzinfo=UTC)


def _check_scoring(plan: Plan, runs: list[tuple[str, Run]]) -> tuple[str | None, str]:
    """Were the runs scored with the plan's judge, scorers and seed? Returns the problem (a run
    with another scoring hash) or None, and ``yes`` or ``not verifiable`` (a run with none)."""
    changed = [
        f"{name} has scoring hash `{run.info.scoring_hash}`"
        for name, run in runs
        if run.info.scoring_hash is not None and run.info.scoring_hash != plan.scoring_hash
    ]
    if changed:
        return (
            "the judge, scorers or seed changed after the plan was frozen: "
            f"{'; '.join(changed)}, the plan has `{plan.scoring_hash}`",
            SCORING_UNKNOWN,
        )
    unknown = any(run.info.scoring_hash is None for _, run in runs)
    return None, SCORING_UNKNOWN if unknown else SCORING_SAME


def check_candidate(
    plan: Plan,
    run: Run,
    *,
    baseline: Run,
    allow_late: bool = False,
    names: tuple[str, str] = ("the baseline run", "the candidate run"),
) -> PlanCheck:
    """Is ``run`` the plan's run: the same cases, started after the plan was frozen, and were
    ``baseline`` and ``run`` both scored with the plan's judge, scorers and seed? ``names`` are
    how the two runs are called in a refusal."""
    imported = "imported_from" in run.info.environment
    want = {c.id: (c.imported_hash if imported else c.content_hash) for c in plan.cases}
    got = {
        r.case_id: (r.case_hash if imported else (r.content_hash or r.case_hash))
        for r in run.by_id().values()
    }
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    changed = sorted(i for i in set(want) & set(got) if want[i] != got[i])
    if missing or extra or changed:
        parts = [
            f"{len(ids)} {what} ({_some(ids)})"
            for ids, what in (
                (missing, "not in the run"),
                (extra, "not in the plan"),
                (changed, "with other content"),
            )
            if ids
        ]
        return PlanCheck(
            f"the candidate's cases are not the plan's cases: {'; '.join(parts)}", FIXED_UNKNOWN
        )
    scoring_problem, scoring = _check_scoring(plan, [(names[0], baseline), (names[1], run)])
    if scoring_problem is not None:
        return PlanCheck(scoring_problem, FIXED_UNKNOWN, scoring=scoring)
    if imported:
        # An imported run carries the start time from its source, which evalproof cannot verify.
        return PlanCheck(None, FIXED_UNKNOWN, scoring=scoring)
    started, frozen = _parse_time(run.info.started_at), _parse_time(plan.created_at)
    if started is None or frozen is None:
        return PlanCheck(None, FIXED_UNKNOWN, scoring=scoring)
    if started >= frozen:
        return PlanCheck(None, FIXED_YES, scoring=scoring)
    if allow_late:
        return PlanCheck(None, FIXED_LATE, LATE_NOTE, scoring)
    return PlanCheck(
        f"{LATE_NOTE} (run {run.info.started_at}, plan {plan.created_at}): the rule was not fixed "
        "first; pass --allow-late-plan to gate anyway",
        FIXED_UNKNOWN,
        scoring=scoring,
    )


def plan_lines(path: str | Path, plan: Plan, check: PlanCheck, imported: bool) -> list[str]:
    """The report header for a comparison gated by ``plan``."""
    lines = [
        f"- Plan: `{path}` (sha256 `{plan.sha256}`), frozen {plan.created_at}",
    ]
    if plan.note:
        lines.append(f"- Plan note: {plan.note}")
    if plan.git is not None:
        lines.append(
            f"- Plan git commit: `{plan.git.commit}`"
            + (" (uncommitted changes)" if plan.git.dirty else "")
        )
    lines.append(f"- Rule fixed before the candidate ran: {check.fixed_first}")
    lines.append(f"- Judge, scorers and seed as when the plan was frozen: {check.scoring}")
    if imported:
        lines.append("- The run time of an imported run cannot be checked")
    if check.scoring == SCORING_UNKNOWN:
        lines.append(
            "- A run with no scoring hash (an imported run, or one made before evalproof 1.5) "
            "cannot be checked against the plan's judge, scorers and seed"
        )
    if check.late_note:
        lines.append(f"- ⚠️ {check.late_note}")
    return lines


def plan_json(path: str | Path, plan: Plan, check: PlanCheck) -> dict[str, Any]:
    out: dict[str, Any] = {
        "file": str(path),
        "sha256": plan.sha256,
        "created_at": plan.created_at,
        "seed": plan.seed,
        "scoring_hash": plan.scoring_hash,
        "note": plan.note,
        "git_commit": plan.git.commit if plan.git else None,
        "git_dirty": plan.git.dirty if plan.git else None,
        "rule_fixed_before_candidate": check.fixed_first,
        "scoring_as_frozen": check.scoring,
    }
    if check.late_note:
        out["late_note"] = check.late_note
    return out


def plan_text(path: str | Path, plan: Plan) -> str:
    """``evalproof plan show``: what the plan fixes, in a few lines."""
    gate = plan.gate
    rules = ", ".join(f"{k}={v}" for k, v in gate.items() if v not in (None, [], {}))
    lines = [
        f"plan {path}",
        f"  sha256        {plan.sha256} (matches the file)",
        f"  created_at    {plan.created_at} (evalproof {plan.evalproof_version})",
        f"  suite         {plan.suite}",
        f"  scoring hash  {plan.scoring_hash} (judge, scorers and seed)",
        f"  dataset       {plan.dataset_path} (hash {plan.dataset_hash}, {len(plan.cases)} cases)",
        f"  seed          {plan.seed}",
        f"  gate sha256   {plan.gate_sha256}",
        f"  gate          {rules}",
    ]
    if plan.git is not None:
        lines.append(
            f"  git           {plan.git.commit}"
            + (" (uncommitted changes)" if plan.git.dirty else "")
        )
    if plan.note:
        lines.append(f"  note          {plan.note}")
    return "\n".join(lines) + "\n"

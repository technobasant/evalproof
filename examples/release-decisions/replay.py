"""The systems of the release-decisions example: each one replays a column of recorded answers.

`answers.json` holds one recorded answer per case for each system, so the example needs no model
and no network and gives the same numbers every time. To gate a real change, point a suite's
`system.target` at your model or prompt instead.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from evalproof import RunContext


@cache
def _answers() -> dict[str, dict[str, str]]:
    path = Path(__file__).with_name("answers.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _replay(system: str, ctx: RunContext) -> str:
    return _answers()[ctx.case_id][system]


def prompt_v1(input: str, ctx: RunContext) -> str:
    return _replay("prompt_v1", ctx)


def prompt_v2(input: str, ctx: RunContext) -> str:
    return _replay("prompt_v2", ctx)


def prompt_v3(input: str, ctx: RunContext) -> str:
    return _replay("prompt_v3", ctx)


def large(input: str, ctx: RunContext) -> str:
    return _replay("large", ctx)


def small(input: str, ctx: RunContext) -> str:
    return _replay("small", ctx)

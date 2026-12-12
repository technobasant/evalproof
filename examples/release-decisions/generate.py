"""Writes cases.jsonl, cases-small.jsonl and answers.json for the release-decisions example.

Everything here is synthetic. The tickets are built from templates, and each "system" is a column
of recorded answers made up to show one release decision: how many cases it gets wrong, and which
ones, is set below. No model produced any of it. Run it to rebuild the three files:

    python examples/release-decisions/generate.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
QUEUES = ["billing", "account", "technical", "shipping", "other"]
N = 300
SMALL = 40  # the first 40 cases are the small golden set
SEGMENTS = {0: "enterprise", 1: "enterprise", 2: "team", 3: "team", 4: "free"}  # by index % 5

OPENERS = {
    "billing": [
        "I was charged twice for {thing}.",
        "Please refund {thing}, I cancelled it.",
        "Where do I find the invoice for {thing}?",
        "My card was declined but {thing} still shows as pending.",
        "Why did the price of {thing} go up?",
        "The receipt for {thing} has the wrong company name.",
        "Can you move {thing} to annual billing?",
        "I need a credit note for {thing}.",
    ],
    "account": [
        "I cannot log in to {thing}.",
        "Please reset the password for {thing}.",
        "How do I turn on two-factor sign-in for {thing}?",
        "I want to change the email address on {thing}.",
        "A colleague left, please remove their seat from {thing}.",
        "My username for {thing} was typed wrong when I signed up.",
        "I got a sign-in alert for {thing} that was not me.",
        "Can I merge two accounts of {thing}?",
    ],
    "technical": [
        "{thing} crashes when I open the settings page.",
        "The dashboard in {thing} is very slow today.",
        "I get an error when {thing} tries to sync.",
        "{thing} freezes after the last update.",
        "Exports from {thing} come out empty.",
        "The mobile app for {thing} is not loading my projects.",
        "There is a bug in how {thing} sorts the list.",
        "The API of {thing} returns a timeout.",
    ],
    "shipping": [
        "My package from {thing} has not arrived.",
        "The tracking page for {thing} has not changed in a week.",
        "The courier left {thing} at the wrong address.",
        "{thing} arrived damaged.",
        "Can I change the delivery date for {thing}?",
        "The parcel with {thing} was marked as delivered but I never got it.",
        "I need the tracking number for {thing}.",
        "Part of {thing} shipped, the rest is missing.",
    ],
    "other": [
        "Do you have a partner programme for {thing}?",
        "I would like to give feedback on {thing}.",
        "Is there a student discount for {thing}?",
        "Who can I talk to about a press mention of {thing}?",
        "Can you send me the privacy policy for {thing}?",
        "Do you plan to support more languages in {thing}?",
        "I would like to suggest a feature for {thing}.",
        "Do you have a status page for {thing}?",
    ],
}
THINGS = [
    "the Pro plan",
    "my March order",
    "the team workspace",
    "the starter bundle",
    "our annual licence",
    "the mobile app",
    "order 4417",
    "the analytics add-on",
    "the reporting module",
    "the desk kit",
]
TAILS = [
    "",
    " It started on Monday.",
    " This is the second time I write.",
    " Please answer today if you can.",
    " I am on a trip until Friday.",
    " My manager is asking about it.",
]


def make_cases(rng: random.Random) -> list[dict]:
    seen: set[str] = set()
    rows = []
    for i in range(N):
        queue = rng.choice(QUEUES)
        while True:
            text = rng.choice(OPENERS[queue]).format(thing=rng.choice(THINGS)) + rng.choice(TAILS)
            if text not in seen:
                seen.add(text)
                break
        rows.append(
            {
                "id": f"t{i + 1:03d}",
                "input": text,
                "reference": queue,
                "tags": [f"segment:{SEGMENTS[i % 5]}"],
            }
        )
    return rows


def wrong_answer(case: dict, rng: random.Random) -> str:
    return rng.choice([q for q in QUEUES if q != case["reference"]])


def main(out: Path = HERE) -> None:
    rng = random.Random(20261212)
    cases = make_cases(rng)
    ids = [c["id"] for c in cases]
    seg = {c["id"]: c["tags"][0].removeprefix("segment:") for c in cases}
    by_seg = {s: [i for i in ids if seg[i] == s] for s in ("enterprise", "team", "free")}

    # Prompt v1 gets 75 of 300 wrong: 30 enterprise, 30 team, 15 free. Per segment (enterprise /
    # team / free), v2 fixes 16 / 16 / 10 of those and breaks 3 / 3 / 2 that v1 had right: a gain of
    # 34 cases, 11 points. v3 fixes 22 / 15 / 1 and breaks 3 / 3 / 10: it gains 22 cases overall
    # and loses 9 net in the free segment.
    wrong_v1: set[str] = set()
    for s, n_wrong in (("enterprise", 30), ("team", 30), ("free", 15)):
        wrong_v1 |= set(rng.sample(by_seg[s], n_wrong))

    def flip(wrong: set[str], fix: dict[str, int], brk: dict[str, int]) -> set[str]:
        out = set(wrong)
        for s in by_seg:
            w = [i for i in by_seg[s] if i in wrong]
            r = [i for i in by_seg[s] if i not in wrong]
            out -= set(rng.sample(w, fix.get(s, 0)))
            out |= set(rng.sample(r, brk.get(s, 0)))
        return out

    wrong_v2 = flip(
        wrong_v1,
        {"enterprise": 16, "team": 16, "free": 10},
        {"enterprise": 3, "team": 3, "free": 2},
    )
    wrong_v3 = flip(
        wrong_v1,
        {"enterprise": 22, "team": 15, "free": 1},
        {"enterprise": 3, "team": 3, "free": 10},
    )

    # The large model gets 45 wrong, 5 of them in the first 40 cases. The small model loses 14
    # cases the large one had right (2 in the first 40) and gains 10 it had wrong (1 in the
    # first 40).
    small_ids = ids[:SMALL]
    large_wrong = set(rng.sample(ids[SMALL:], 40)) | set(rng.sample(small_ids, 5))
    large_right_small = [i for i in small_ids if i not in large_wrong]
    large_right_rest = [i for i in ids[SMALL:] if i not in large_wrong]
    loses = set(rng.sample(large_right_small, 2)) | set(rng.sample(large_right_rest, 12))
    gains = set(rng.sample(sorted(large_wrong & set(small_ids)), 1)) | set(
        rng.sample(sorted(large_wrong - set(small_ids)), 9)
    )
    wrong_small = (large_wrong - gains) | loses

    systems = {
        "prompt_v1": wrong_v1,
        "prompt_v2": wrong_v2,
        "prompt_v3": wrong_v3,
        "large": large_wrong,
        "small": wrong_small,
    }
    by_id = {c["id"]: c for c in cases}
    wrong_pick = {i: wrong_answer(by_id[i], rng) for i in ids}
    answers = {
        i: {
            name: (wrong_pick[i] if i in w else by_id[i]["reference"])
            for name, w in systems.items()
        }
        for i in ids
    }
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("cases.jsonl", cases), ("cases-small.jsonl", cases[:SMALL])):
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (out / name).write_text(text, encoding="utf-8", newline="\n")
    text = json.dumps(answers, indent=1) + "\n"
    (out / "answers.json").write_text(text, encoding="utf-8", newline="\n")
    for name, w in systems.items():
        print(f"{name}: {N - len(w)}/{N} right")


if __name__ == "__main__":
    main()

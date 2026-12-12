---
description: Gate a release on a required gain, an allowed loss or a limit per segment, with the rule frozen before the candidate runs, in three offline scenarios you can run with no model and no network.
---

# Release decisions

A gate that only asks "did it get worse?" answers one release question. The others are different. A prompt change that was meant to improve the pass rate should be gated on how much it gained. A cheaper model should be gated on how much it is allowed to lose. A release that raises the average can still hurt one segment of your users. This guide takes one scenario for each, and in each of them the rule is written down and frozen before the candidate runs, so the number cannot be chosen after seeing the result.

This page is for anyone who has run the [quickstart](../getting-started/quickstart.md) and has to decide whether to ship a change. Nothing here calls a model or the network: the systems are a Python module that replays stored answers, so every command below runs in a few seconds and gives the same numbers each time.

## The example

The files are in [`examples/release-decisions`](https://github.com/technobasant/evalproof/tree/main/examples/release-decisions). The data is generated: 300 support tickets, each with the queue it belongs in, and five systems that answer them (`prompt_v1`, `prompt_v2`, `prompt_v3`, `large`, `small`).

| File | What it is |
|---|---|
| `cases.jsonl` | 300 tickets, each tagged `segment:enterprise` (120), `segment:team` (120) or `segment:free` (60) |
| `cases-small.jsonl` | the first 40 of them |
| `answers.json` | each system's answer to each ticket |
| `replay.py` | the five systems, each returning the stored answer |
| `suite-prompt.yaml` | scenario 1: the gate has `min_gain` |
| `suite-model.yaml`, `suite-model-small.yaml` | scenario 2: the gate has `max_loss`, on 300 cases and on 40 |
| `suite-segments.yaml` | scenario 3: the gate has `group_tag_prefix` and `max_group_drop` |
| `generate.py` | writes the three data files from a seed |

Work in a copy, so the run files and plans you write stay out of the repository:

```bash title="Terminal"
cp -r examples/release-decisions ~/release-decisions
cd ~/release-decisions
```

Every scenario compares against the same baseline, `prompt_v1`, which answers 225 of the 300 tickets correctly:

```bash title="Terminal"
evalproof run suite-prompt.yaml --out runs/prompt-v1.json --quiet --show 0
```

```text title="Output"
wrote runs/prompt-v1.json
## release-prompt — `python:replay:prompt_v1`

300 cases · wall 0.0 s · dataset `00267ba2cf764f80`

| Scorer | Decided | Pass rate (95% CI) | Mean |
|---|---:|---:|---:|
| queue | 300/300 | 75.0% [69.8%, 79.6%] | 0.750 |

Latency p50 0 ms · p95 0 ms · errors 0 · cached 0
```

The hashes and times in the outputs below are the ones from one run of these commands. Yours differ, because a plan holds the time it was frozen. The counts, the rates and the verdicts are the same.

In the compare listings the power line and the latency and cost table are left out to save room. They do not change.

## 1. A prompt change that should gain

Release 42 replaces the prompt with a new one that is meant to improve queue accuracy. The team's rule: it has to gain at least 10 points. That is `min_gain: 0.10` in the suite's `gate`, next to the usual `max_drop`:

```yaml title="suite-prompt.yaml"
gate:
  metric: queue
  max_drop: 0.02
  min_gain: 0.10
```

`min_gain` and `max_loss` assume that a higher value of the metric is better, as it is for a pass rate or a score. Latency and cost are not read this way: they stay budgets, set with `max_p95_ms` and `max_cost`.

Freeze the rule first. `plan freeze` writes the gate, the seed of the comparison, the 300 case ids with their content hashes, the scoring hash, the dataset hash and the time into one file:

```bash title="Terminal"
evalproof plan freeze suite-prompt.yaml --out plans/prompt.json \
  --note "release 42: prompt v2 should gain at least 10 points"
```

```text title="Output"
froze the gate, 300 case(s) and the suite in plans/prompt.json
plan plans/prompt.json
  sha256        e119f054e0ebbd45092c77701303158bc7c669862a66f5a6c968f27d0bfdcb3f (matches the file)
  created_at    2026-12-12T03:15:11+00:00 (evalproof 1.4.0)
  suite         suite-prompt.yaml
  scoring hash  6f8e8d5c85f0090d (judge, scorers and seed)
  dataset       cases.jsonl (hash 00267ba2cf764f80, 300 cases)
  seed          0
  gate sha256   f3fb702902d49b82f379c0f3676b8e52453d9b3b796e121881b8464aef3db309
  gate          metric=queue, max_drop=0.02, alpha=0.05, min_cases=20, n_boot=5000, allow_judge_change=False, aggregate=mean, min_gain=0.1, gain_rule=estimate, group_rule=significant, min_group_cases=10
  note          release 42: prompt v2 should gain at least 10 points
```

Now run the candidate. The plan does not name the system, so the candidate comes from `--system`:

```bash title="Terminal"
evalproof run suite-prompt.yaml --system python:replay:prompt_v2 \
  --out runs/prompt-v2.json --quiet --show 0
evalproof compare runs/prompt-v1.json runs/prompt-v2.json \
  --plan plans/prompt.json --gate --show 0
```

The second command exits 0:

```text
## evalproof

- Plan: `plans/prompt.json` (sha256 `e119f054e0ebbd45092c77701303158bc7c669862a66f5a6c968f27d0bfdcb3f`), frozen 2026-12-12T03:15:11+00:00
- Plan note: release 42: prompt v2 should gain at least 10 points
- Rule fixed before the candidate ran: yes
- Judge, scorers and seed as when the plan was frozen: yes

**Gate: ✅ pass** (exit 0)

Baseline `python:replay:prompt_v1` vs candidate `python:replay:prompt_v2` on 300 paired cases.

| Metric | Baseline | Candidate | Δ (95% CI) | Test | p |
|---|---:|---:|---:|---|---:|
| **queue** | 75.0% | 86.3% | +11.3 pts [+7.0, +15.7] | exact McNemar | 0.0000 |

| Rule | Metric | Required | Δ | Evidence | Verdict |
|---|---|---:|---:|---|---|
| min_gain (estimate) | queue | ≥ +10.0 pts | +11.3 pts | one-sided exact McNemar p=0.0000 | ✅ pass |

Regressed on **queue** (8): `t013`, `t117`, `t118`, `t127`, `t161`, `t165`, `t195`, `t218`
Improved on **queue**: 42 case(s)
```

The header says the rule was fixed before the candidate ran. The rule table has the new row. With the default `gain_rule: estimate` the gate passes when the measured gain is at least the margin and a one-sided test says the gain is real at `alpha`. Here the gain is +11.3 points against a required +10.0, and the one-sided exact McNemar p-value is below 0.0001.

The estimate is the point estimate, so a gain of +10.4 would pass although the data are also consistent with +6. If you want the lower end of the interval to clear the margin, set `gain_rule: bound`: the gate then requires the one-sided 95% lower bound of the gain to be at least the margin. It is stricter and needs more cases.

The existing checks still apply. Eight cases went from right to wrong here, and the drop check on `max_drop` stays quiet because the net change is positive.

## 2. A cheaper model

The team wants to move from the `large` model to the `small` one, which costs less. Nobody expects it to be better. The question is whether it is worse by more than 5 points, so the rule is `max_loss: 0.05`:

```yaml title="suite-model-small.yaml"
gate:
  metric: queue
  max_loss: 0.05
```

`max_loss` puts the burden of proof on the candidate. It passes only when the one-sided 95% lower bound of the change is above minus 5 points, which means the data rule out a loss of 5 points or more. A candidate with too few cases to show that does not pass.

First try it on 40 cases, the small set. Freeze, run the baseline and the candidate, and compare:

```bash title="Terminal"
evalproof plan freeze suite-model-small.yaml --out plans/model-small.json \
  --note "move to the small model, 5 points of loss allowed"
evalproof run suite-model-small.yaml --out runs/large-small-set.json --quiet --show 0
evalproof run suite-model-small.yaml --system python:replay:small \
  --out runs/small-small-set.json --quiet --show 0
evalproof compare runs/large-small-set.json runs/small-small-set.json \
  --plan plans/model-small.json --gate --show 0
```

The compare exits 1:

```text
## evalproof

- Plan: `plans/model-small.json` (sha256 `28937bbc4a6911a662c144afa86b1f95acf252b7be2778ecda4ca2c0ca365bdb`), frozen 2026-12-12T03:15:13+00:00
- Plan note: move to the small model, 5 points of loss allowed
- Rule fixed before the candidate ran: yes
- Judge, scorers and seed as when the plan was frozen: yes

**Gate: ❌ fail** (exit 1)

- queue: 0.875 → 0.850 (Δ -0.025, lower bound -0.118, one-sided 95% Newcombe interval) — not above −0.050, so a loss of 0.050 or more is not ruled out; the sample is too small to show it: about 186 paired cases would be needed if the true delta were 0 (80% power, an estimate), and this comparison has 40
- ⚠️ queue dropped -0.025, beyond the 0.020 threshold, but p=1.000 ≥ α=0.05: not distinguishable from noise at n=40. Add cases before trusting either direction.

Baseline `python:replay:large` vs candidate `python:replay:small` on 40 paired cases.

| Metric | Baseline | Candidate | Δ (95% CI) | Test | p |
|---|---:|---:|---:|---|---:|
| **queue** | 87.5% | 85.0% | -2.5 pts [-10.0, +5.0] | exact McNemar | 1.0000 |

| Rule | Metric | Required | Δ | Evidence | Verdict |
|---|---|---:|---:|---|---|
| max_loss | queue | loss < 5.0 pts | -2.5 pts | lower bound -11.8 pts (one-sided 95%, Newcombe interval) | ❌ fail |

Regressed on **queue** (2): `t032`, `t038`
Improved on **queue**: 1 case(s)
```

The candidate is 2.5 points below the baseline, which is less than the 5 points allowed. The gate still fails, because 40 cases cannot show that the loss is under 5: the lower bound is -11.8 points. The message says what it would take: about 186 paired cases, if the true change were 0. That figure is in the JSON as `cases_needed`. It is an estimate at 80% power, and it is only set when a `max_loss` rule fails.

A gate that only checks for a significant drop does not notice any of this. The same two runs through a drop-only gate pass:

```bash title="Terminal"
evalproof compare runs/large-small-set.json runs/small-small-set.json \
  --metric queue --max-drop 0.02 --gate --show 0
```

```text
## evalproof

**Gate: ⚠️ pass with warnings** (exit 0)

- ⚠️ queue dropped -0.025, beyond the 0.020 threshold, but p=1.000 ≥ α=0.05: not distinguishable from noise at n=40. Add cases before trusting either direction.

Baseline `python:replay:large` vs candidate `python:replay:small` on 40 paired cases.

| Metric | Baseline | Candidate | Δ (95% CI) | Test | p |
|---|---:|---:|---:|---|---:|
| **queue** | 87.5% | 85.0% | -2.5 pts [-10.0, +5.0] | exact McNemar | 1.0000 |

Regressed on **queue** (2): `t032`, `t038`
Improved on **queue**: 1 case(s)
```

It exits 0, with a warning that 40 cases are too few to trust either direction. "Not significantly worse" and "no worse than 5 points" are different claims, and only the second one is what the team wants to ship on.

Two intervals appear in the failing listing and they differ. The `Δ (95% CI)` column is the paired bootstrap interval, [-10.0, +5.0], shown for every comparison. The rule reads the one-sided Newcombe bound, -11.8, because it is built for the difference of two paired pass rates and does not lean on a resampling of 40 cases. [ADR 0005](../adr/0005-gate-on-gain-or-loss-and-per-group-with-the-rule-fixed-first.md) says why.

With the 300 cases of `suite-model.yaml` the same two systems pass. Freeze again (a plan is frozen once, so this is a new file), run both and compare:

```bash title="Terminal"
evalproof plan freeze suite-model.yaml --out plans/model.json \
  --note "move to the small model, 5 points of loss allowed"
evalproof run suite-model.yaml --out runs/large.json --quiet --show 0
evalproof run suite-model.yaml --system python:replay:small \
  --out runs/small.json --quiet --show 0
evalproof compare runs/large.json runs/small.json --plan plans/model.json --gate --show 0
```

The compare exits 0:

```text
## evalproof

- Plan: `plans/model.json` (sha256 `fa0ac973dbe6b74fde7c234033d0b5dc63220f8f0a9e21a6f01d77a0f4a959f1`), frozen 2026-12-12T03:15:15+00:00
- Plan note: move to the small model, 5 points of loss allowed
- Rule fixed before the candidate ran: yes
- Judge, scorers and seed as when the plan was frozen: yes

**Gate: ✅ pass** (exit 0)

Baseline `python:replay:large` vs candidate `python:replay:small` on 300 paired cases.

| Metric | Baseline | Candidate | Δ (95% CI) | Test | p |
|---|---:|---:|---:|---|---:|
| **queue** | 85.0% | 83.7% | -1.3 pts [-4.3, +1.7] | exact McNemar | 0.5413 |

| Rule | Metric | Required | Δ | Evidence | Verdict |
|---|---|---:|---:|---|---|
| max_loss | queue | loss < 5.0 pts | -1.3 pts | lower bound -4.1 pts (one-sided 95%, Newcombe interval) | ✅ pass |

Regressed on **queue** (14): `t032`, `t038`, `t041`, `t056`, `t078`, `t090`, `t099`, `t102`, `t135`, `t140` and 4 more
Improved on **queue**: 10 case(s)
```

The loss is 1.3 points and the lower bound is -4.1, above -5.0. A passing `max_loss` shows no case count, because nothing is missing.

## 3. A segment that gets worse

Release 43 swaps in `prompt_v3`. On the whole it is better than `prompt_v1`. The team's rule: no segment may lose more than 5 points. The cases carry a `segment:` tag, and the gate reads it:

```yaml title="suite-segments.yaml"
gate:
  metric: queue
  max_drop: 0.02
  group_tag_prefix: "segment:"
  max_group_drop: 0.05
```

```bash title="Terminal"
evalproof plan freeze suite-segments.yaml --out plans/segments.json \
  --note "release 43: prompt v3, no segment may lose more than 5 points"
evalproof run suite-segments.yaml --system python:replay:prompt_v3 \
  --out runs/prompt-v3.json --quiet --show 0
evalproof compare runs/prompt-v1.json runs/prompt-v3.json \
  --plan plans/segments.json --gate --show 0
```

The compare exits 1:

```text
## evalproof

- Plan: `plans/segments.json` (sha256 `bb2f455975f4efcce2c0d2b6aa4d26c09532320309ed5b2cef2df7d867d62204`), frozen 2026-12-12T03:15:17+00:00
- Plan note: release 43: prompt v3, no segment may lose more than 5 points
- Rule fixed before the candidate ran: yes
- Judge, scorers and seed as when the plan was frozen: yes

**Gate: ❌ fail** (exit 1)

- queue in group 'free': 0.750 → 0.600 (Δ -0.150, -9 case(s), n=60, exact McNemar p=0.0117, Holm-adjusted p=0.0151) — a drop beyond 0.050 at α=0.05

Baseline `python:replay:prompt_v1` vs candidate `python:replay:prompt_v3` on 300 paired cases.

| Metric | Baseline | Candidate | Δ (95% CI) | Test | p |
|---|---:|---:|---:|---|---:|
| **queue** | 75.0% | 82.3% | +7.3 pts [+2.7, +12.0] | exact McNemar | 0.0038 |

Groups on **queue**, worst first:

| Group | Paired cases | Baseline | Candidate | Δ | Cases | p | Holm-adjusted p | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| free | 60 | 75.0% | 60.0% | -15.0 pts | -9 | 0.0117 | 0.0151 | ❌ fail |
| team | 120 | 75.0% | 85.0% | +10.0 pts | +12 | 0.0075 | 0.0151 | ✅ pass |
| enterprise | 120 | 75.0% | 90.8% | +15.8 pts | +19 | 0.0002 | 0.0005 | ✅ pass |

Regressed on **queue** (16): `t010`, `t037`, `t038`, `t041`, `t090`, `t160`, `t165`, `t173`, `t185`, `t188` and 6 more
Improved on **queue**: 38 case(s)
```

Overall the candidate gained 7.3 points. The `free` segment lost 15 points, nine cases net, and the gate fails it. The default `group_rule: significant` fails a group only when its drop is beyond the limit and its p-value is below `alpha` after Holm's correction over every group the gate checks, so a segment is not failed on noise and looking at more segments does not raise the chance of a false failure. The p-value of a group is two-sided: exact McNemar for a pass/fail metric, the paired bootstrap for a continuous one. The Holm family is every gated group, the ones that improved as well as the ones that dropped. A segment with fewer than `min_group_cases` paired cases (10 by default) is reported and never gated.

The gate you had before does not see this:

```bash title="Terminal"
evalproof compare runs/prompt-v1.json runs/prompt-v3.json \
  --metric queue --max-drop 0.02 --gate --show 0
```

```text
## evalproof

**Gate: ✅ pass** (exit 0)

Baseline `python:replay:prompt_v1` vs candidate `python:replay:prompt_v3` on 300 paired cases.

| Metric | Baseline | Candidate | Δ (95% CI) | Test | p |
|---|---:|---:|---:|---|---:|
| **queue** | 75.0% | 82.3% | +7.3 pts [+2.7, +12.0] | exact McNemar | 0.0038 |

Regressed on **queue** (16): `t010`, `t037`, `t038`, `t041`, `t090`, `t160`, `t165`, `t173`, `t185`, `t188` and 6 more
Improved on **queue**: 38 case(s)
```

It exits 0. The average went up, and the segment that went down is not in it.

Set `group_rule: estimate` when your rules are written down in advance and you want any group beyond the limit to fail on the size of its drop alone. It is stricter for small segments, which seldom reach significance, and it fails more releases for noise.

## What the plan guards

The plan is there so that the rule cannot move after the result is known. Five things hold it in place.

A plan is frozen once. Freezing to a file that exists is refused:

```bash title="Terminal"
evalproof plan freeze suite-prompt.yaml --out plans/prompt.json
```

```text
evalproof: error: plans/prompt.json already exists: a plan is frozen once; write a new file
```

It exits 2. A plan that was edited by hand after it was written is refused when it is loaded, and `evalproof plan show` prints the hash it checks.

With `--plan`, the gate settings and the seed come from the plan, so a gate flag cannot override them (nor can `--seed`; `plan freeze --seed` sets it, and the default is the `0` that `compare` uses):

```bash title="Terminal"
evalproof compare runs/prompt-v1.json runs/prompt-v2.json \
  --plan plans/prompt.json --min-gain 0.05 --gate --show 0
```

```text
evalproof: error: --min-gain cannot be used with --plan: the gate settings come from the plan
```

It exits 2. A plan fixes the rule for one candidate, so `--plan` with several candidate runs exits 2 as well, with `--plan takes one candidate run`.

A candidate has to have run on the plan's cases. The gate compares the case ids and their content hashes, and exits 4 if they differ.

Both runs have to have been scored the way the plan froze it. The plan records a scoring hash, a fingerprint of the judge, the scorers and the seed. It leaves the system out, which is why the candidate can come from `--system`. Change a scorer, the judge or the seed after the freeze and the plan refuses the run. Here a candidate is scored under another seed:

```bash title="Terminal"
cp suite-prompt.yaml suite-seed.yaml
echo "seed: 7" >> suite-seed.yaml
evalproof run suite-seed.yaml --system python:replay:prompt_v2 \
  --out runs/seed-7.json --quiet --show 0
evalproof compare runs/prompt-v1.json runs/seed-7.json \
  --plan plans/prompt.json --gate --show 0
```

The compare exits 4, and the gate gives no verdict:

```text
## evalproof

**Gate: ⚠️ cannot gate** (exit 4)

- the judge, scorers or seed changed after the plan was frozen: the candidate run `runs/seed-7.json` has scoring hash `3816f0a1797517d5`, the plan has `6f8e8d5c85f0090d`
```

`--allow-late-plan` does not lift this refusal. A run that has no scoring hash, an imported run or one made before evalproof 1.5, cannot be checked: the report says `not verifiable` and the gate still decides.

A candidate that ran before the plan was frozen cannot have had its rule fixed first. To see it, run the candidate, freeze afterwards, and compare:

```bash title="Terminal"
evalproof run suite-prompt.yaml --system python:replay:prompt_v3 \
  --out runs/late.json --quiet --show 0
evalproof plan freeze suite-prompt.yaml --out plans/late.json --note "frozen after the run"
evalproof compare runs/prompt-v1.json runs/late.json --plan plans/late.json --gate --show 0
```

The compare exits 4, and the gate gives no verdict:

```text
## evalproof

**Gate: ⚠️ cannot gate** (exit 4)

- plan frozen after the candidate run started (run 2026-12-12T03:15:20+00:00, plan 2026-12-12T03:15:22+00:00): the rule was not fixed first; pass --allow-late-plan to gate anyway
```

You can override it with `--allow-late-plan`. The gate then decides, and the report says in two places that the rule was not fixed first:

```bash title="Terminal"
evalproof compare runs/prompt-v1.json runs/late.json \
  --plan plans/late.json --allow-late-plan --gate --show 0
```

```text
## evalproof

- Plan: `plans/late.json` (sha256 `4cd331ee54c0402eca6c41db67b9ff42605c86c56645c970bb0e3bd7fcc53d6f`), frozen 2026-12-12T03:15:22+00:00
- Plan note: frozen after the run
- Rule fixed before the candidate ran: no (allowed late)
- Judge, scorers and seed as when the plan was frozen: yes
- ⚠️ plan frozen after the candidate run started

**Gate: ❌ fail** (exit 1)

- queue: 0.750 → 0.823 (Δ +0.073, one-sided exact McNemar p=0.0019) — below the required gain of 0.100

Baseline `python:replay:prompt_v1` vs candidate `python:replay:prompt_v3` on 300 paired cases.

| Metric | Baseline | Candidate | Δ (95% CI) | Test | p |
|---|---:|---:|---:|---|---:|
| **queue** | 75.0% | 82.3% | +7.3 pts [+2.7, +12.0] | exact McNemar | 0.0038 |

| Rule | Metric | Required | Δ | Evidence | Verdict |
|---|---|---:|---:|---|---|
| min_gain (estimate) | queue | ≥ +10.0 pts | +7.3 pts | one-sided exact McNemar p=0.0019 | ❌ fail |

Regressed on **queue** (16): `t010`, `t037`, `t038`, `t041`, `t090`, `t160`, `t165`, `t173`, `t185`, `t188` and 6 more
Improved on **queue**: 38 case(s)
```

This one exits 1: `prompt_v3` gained 7.3 points, below the 10 the plan asks for. In `--json`, the plan block has `"rule_fixed_before_candidate": "no (allowed late)"` and the late note.

A plan shows the order of events, not that nobody cheated. Its time is the clock of the machine that froze it, and the file can be regenerated. It is a commitment you can show a reviewer, and in a git repository it also records the commit and whether the tree was dirty.

## Next steps

* The keys and flags used here: [Configuration](../reference/configuration.md#gate) and [Commands](../reference/commands.md).
* The new `rules`, `groups` and `plan` blocks of `compare --json`: [Comparison JSON](../reference/compare-json.md).
* The checks as test cases in CI: [JUnit test reports](../reference/junit.md).
* Why the rules are built this way: [ADR 0005](../adr/0005-gate-on-gain-or-loss-and-per-group-with-the-rule-fixed-first.md).
* Gating in a pipeline: [Continuous integration](ci.md).

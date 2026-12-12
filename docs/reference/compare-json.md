---
description: The JSON that evalproof compare --json writes, the fields of the gate decision, its release rules and group rows, and the plan block.
---

# Comparison JSON

`evalproof compare --json PATH` writes the comparison and, with `--gate`, the gate's decision as JSON. This page is for anyone reading that file from a script or a dashboard. Fields are stable under the [versioning policy](../about/versioning.md): a field is not removed or renamed in a minor release, and new ones can appear.

## Shape

With one candidate the file is one object:

| Key | Meaning |
|---|---|
| `comparison` | the paired comparison of each metric: the delta, its interval, the test and the p-value |
| `gate` | the gate's decision, present with `--gate` ([below](#the-gate-decision)) |
| `plan` | the plan that fixed the rule, present with `--plan` ([below](#plan)) |

With several candidates the file holds `baseline` (its label) and `candidates`, a list with one object per candidate holding `label`, `path`, `comparison` and `gate`. A plan takes one candidate, so a matrix has no `plan` block.

## The gate decision

| Key | Type | Meaning |
|---|---|---|
| `status` | string | `pass`, `warn` (passed with warnings) or `fail` |
| `exit_code` | integer | what the command exits with ([Exit codes](exit-codes.md)) |
| `reasons` | list of strings | why the gate failed, one sentence per failed check |
| `warnings` | list of strings | what passed but deserves a look |
| `adjusted_p` | object | the Holm-adjusted p-value of each gated metric; empty with one gated metric |
| `power` | object | how large a drop the suite can detect, per gated metric; it never changes the verdict |
| `checks` | list | every check the gate evaluated, see [Checks](#checks) |
| `rules` | list | what each `min_gain` and `max_loss` rule measured, see [Rules](#rules); left out when the gate sets none |
| `groups` | list | each group's result, see [Groups](#groups); left out when the gate sets no `group_tag_prefix` |

### Checks

| Key | Type | Meaning |
|---|---|---|
| `name` | string | the check, starting with the setting it applies: `max_drop: queue`, `min_gain: queue`, `max_loss: queue`, `group: queue / free`, `min_pass_rate: queue`, `must_pass` |
| `outcome` | string | `pass`, `fail` or `error` (the gate could not decide it) |
| `message` | string | the reason for a failure or an error, and what was measured for a pass |

### Rules

One entry for each metric that has a `min_gain` or a `max_loss`. The check of the same `check` name carries the sentence.

| Key | Type | Meaning |
|---|---|---|
| `check` | string | the name of the check, such as `max_loss: queue` |
| `metric` | string | the metric the rule applies to |
| `rule` | string | `min_gain` or `max_loss` |
| `gain_rule` | string or null | `estimate` or `bound` for `min_gain`, null for `max_loss` |
| `margin` | number | the gain required or the loss allowed, as a fraction (0.05 is 5 points) |
| `delta` | number | the measured change, candidate minus baseline |
| `passed` | boolean | whether the rule held |
| `method` | string | how it was decided, such as `Newcombe interval` or `exact McNemar` |
| `lower_bound` | number or null | the one-sided lower bound of the change; set by `max_loss` and by `min_gain` with `bound` |
| `confidence` | number or null | the one-sided level of that bound, after the Bonferroni split over the gated metrics and candidates |
| `p_value` | number or null | the one-sided p-value; set by `min_gain` with `estimate` |
| `adjusted_p` | number or null | its Holm-adjusted value, when several are tested |
| `cases_needed` | integer or null | paired cases that would show non-inferiority if the true change were 0, at 80% power; set only when a `max_loss` rule failed |

### Groups

One entry for each group of each gated metric, worst first within a metric.

| Key | Type | Meaning |
|---|---|---|
| `metric` | string | the gated metric |
| `group` | string | the group, the rest of the case's tag after `group_tag_prefix`; `(none)` for cases without such a tag |
| `n_paired` | integer | paired cases in the group |
| `baseline` | number | the baseline's score in the group |
| `candidate` | number | the candidate's score in the group |
| `delta` | number | candidate minus baseline |
| `net_cases` | number or null | the candidate's passes minus the baseline's; null for a continuous metric |
| `p_value` | number | the two-sided p-value of the group's change |
| `test` | string | the test that gave it: exact McNemar for a pass/fail metric, the paired bootstrap for a continuous one |
| `gated` | boolean | whether the group is in the gate's family: it has at least `min_group_cases` paired cases |
| `adjusted_p` | number or null | the Holm-adjusted p-value over every gated group, those that improved included |
| `status` | string | `pass`, `fail`, `not gated` (too few cases, said in `note`) or `reported` (the gate sets no group limit) |
| `over_limit` | boolean | the drop is beyond `max_group_drop` or `max_group_drop_cases`; under `group_rule: significant` it fails only when significant |
| `note` | string | why a group is not gated, or empty |

## Plan

Present with `--plan`. It says which plan fixed the rule and whether it was fixed first.

| Key | Type | Meaning |
|---|---|---|
| `file` | string | the plan file as given |
| `sha256` | string | the plan's hash |
| `created_at` | string | when it was frozen, UTC, to the second |
| `seed` | integer | the seed of the bootstrap and sign-flip draws, fixed by the plan; `--seed` is refused with `--plan` |
| `scoring_hash` | string | the plan's fingerprint of the judge, scorers and seed, which the baseline and the candidate must both have been scored with |
| `note` | string or null | the note given to `plan freeze`, or null when none was given |
| `git_commit` | string or null | the commit when the plan was frozen in a git repository |
| `git_dirty` | boolean or null | whether the tree had uncommitted changes |
| `rule_fixed_before_candidate` | string | `yes`, `no (allowed late)` or `not verifiable` |
| `scoring_as_frozen` | string | `yes` when both runs carry the plan's scoring hash, `not verifiable` when a run carries none (an imported run, or one made before evalproof 1.5). A run with another hash is refused with exit 4, so it never reaches this block |
| `late_note` | string | a warning that the rule was not shown to be fixed first; present only then |

## Next steps

* The scenarios these blocks come from: [Release decisions](../guides/release-decisions.md).
* The gate's keys: [Configuration](configuration.md#gate).
* The same checks as test cases: [JUnit test reports](junit.md).

---
description: Records the decision to gate a release on a required gain or an allowed loss, per group when asked, with the rule fixed before the candidate runs.
---

# 5. Gate on a gain or a loss, per group, with the rule fixed first

Status: accepted · 2026-12

## Context

[ADR 0003](0003-gate-on-significance-not-delta.md) gates on one question: did the candidate get worse? Release decisions ask others.

* A change that was meant to improve a metric should be gated on how much it gained. "It did not get worse" passes a change that did nothing.
* A cheaper model is not expected to be better. The claim to ship on is "no worse than a stated loss", and that is not the same as "not significantly worse". With a small sample a real loss is not significant, so a drop gate passes a comparison that shows nothing.
* An average can hide a segment. A release that gains overall can lose a third of the users it matters most to.
* Whatever the rule is, a threshold chosen after the result is known can be chosen to pass.

## Decision

* **Rules for a gain and a loss.** `min_gain` requires a gain of at least a margin. `max_loss` allows a loss of less than a margin. Each is set per metric, and a metric cannot have both (exit 2). `gain_rule` is `estimate` (the default: the measured gain reaches the margin and a one-sided test is significant) or `bound` (the one-sided lower bound of the gain reaches the margin). `gain_rule` without `min_gain` is a config error (exit 2). Both rules assume that a higher value of the metric is better; latency and cost stay budgets.
* **The burden of proof is on the candidate for `max_loss`.** It passes only when the one-sided 95% lower bound of the paired difference is above minus the margin. A sample too small to show that fails, and the message carries `cases_needed`, the paired cases that would show it if the true difference were 0 (80% power, an estimate). It is set only when a `max_loss` rule fails and more cases could change the verdict: when the observed loss is already past the margin it is null. ADR 0003 puts the burden the other way: a drop fails only when it is large and significant, and a large but insignificant drop passes with a warning. Both are deliberate. A drop gate looks for a regression and says so when the data cannot tell; a loss rule is a claim that the candidate is no worse, and a claim has to be shown.
* **Rules per group.** With `group_tag_prefix` the gate reads each case's group from its tags (`segment:free` is the group `free`; a case with no such tag is in `(none)`, and a case with two such tags is a data error, exit 2, in either run) and limits each group's drop with `max_group_drop`, in points, or `max_group_drop_cases`, in cases. A group with fewer than `min_group_cases` paired cases (10 by default) is reported and not gated.
* **`group_rule` defaults to `significant`.** A group fails when its drop is over the limit and its p-value, Holm-corrected over every gated group of every gated metric, is below `alpha`. The p-value is two-sided (exact McNemar for a pass/fail metric, the paired bootstrap for a continuous one), and the Holm family includes the groups that improved. That is ADR 0003's reasoning applied to each group: a large drop in a small group is mostly noise, and a gate that fails on noise gets switched off. Putting every group in one family keeps the false-failure rate at `alpha` however many segments are cut. `estimate` fails any group over the limit on the size of the drop. It suits a team that wrote its rules down in advance and wants a stricter bar for small segments, and it fails more releases for noise.
* **Bonferroni for interval rules, Holm for p-value rules.** The interval rules (`max_loss`, and `min_gain` with `bound`) read a one-sided bound at `alpha` divided by the number of gated metrics times the number of candidates. An interval has no step-down form, so Holm does not apply to it. The p-value rules (`min_gain` with `estimate`, and the groups) use Holm, as ADR 0003 does.
* **The interval is Newcombe's.** For binary metrics the interval of the paired difference is Newcombe (1998) method 10: closed form, built from Wilson limits with a correction for the correlation of the two runs, defined when there are no discordant pairs, and always inside [-1, 1]. It was chosen over a bootstrap because it does not resample a few dozen cases. The tests reproduce 18 rows of Newcombe's Table III to four decimals. A seeded coverage simulation (2,000 draws, 23 combinations of rates and correlation, at n = 50 and n = 300) gives the two-sided 95% interval a minimum coverage of 0.941 and a mean of 0.963 at n = 50, and 0.944 and 0.953 at n = 300. The one-sided bound has a minimum of 0.945 and a mean of 0.961 at n = 50, and 0.938 and 0.952 at n = 300. The tests require every cell to reach 0.93 and the mean to stay within 0.94 to 0.98: the interval is a little conservative on discrete data and never liberal. Continuous metrics keep the paired bootstrap.
* **The rule is fixed first.** `evalproof plan freeze` writes the gate, the seed of the comparison, every case id with its content hash, the suite and dataset hashes, the time and the git state into a file, with the file's own hash. `compare --plan` takes the gate and the seed from the plan and refuses a gate flag or `--seed` (exit 2). It exits 4 when the candidate did not run on the plan's cases or started before the plan was frozen, unless `--allow-late-plan` is given, and then the report and the JSON say the rule was not fixed first. An imported run carries the start time from its source, which evalproof cannot verify, so the report says `not verifiable` for it. `freeze` refuses to overwrite a file, and a plan that was edited, or that has a key the format does not have, is refused when it is read.
* **A plan takes one candidate.** `compare --plan` with several candidates is a usage error (exit 2): a plan fixes one rule for one candidate.

## Consequences

* A `max_loss` rule on a small set fails often. That is the intended result, and the message says how many cases would settle it.
* A segment that is small, so that a real drop is not significant, passes under `significant`. The report still shows its drop, and `estimate` is there for the team that wants it failed.
* The plan shows the order of events, not that nobody changed their mind. Its time is the clock of the machine that froze it, and the file can be written again under another name. It is a commitment to show a reviewer. It does not bind the system target, so the candidate comes from `--system` or the suite.
* With none of the new keys set, the gate and its output are as in ADR 0003, except that `gate.n_boot` is now honoured: a suite that sets it gets that many resamples, where earlier releases always used 5000.

# Release decisions

Three release decisions gated with a required gain, an allowed loss and a limit per segment, each with the rule frozen first. The guide that walks through them is `docs/guides/release-decisions.md`.

Nothing here calls a model or the network. The systems in `replay.py` return stored answers from `answers.json`.

| File | What it is |
|---|---|
| `cases.jsonl` | 300 synthetic support tickets with the queue each belongs in, tagged `segment:enterprise`, `segment:team` or `segment:free` |
| `cases-small.jsonl` | the first 40 of them |
| `answers.json` | each system's answer to each ticket |
| `replay.py` | the systems `prompt_v1`, `prompt_v2`, `prompt_v3`, `large` and `small` |
| `suite-prompt.yaml` | `min_gain: 0.10` |
| `suite-model.yaml`, `suite-model-small.yaml` | `max_loss: 0.05`, on 300 and on 40 cases |
| `suite-segments.yaml` | `group_tag_prefix: "segment:"` with `max_group_drop: 0.05` |
| `generate.py` | writes the three data files from a fixed seed: `python generate.py` |

The data is synthetic. The pass rates (`prompt_v1` 75.0%, `prompt_v2` 86.3%, `prompt_v3` 82.3%, `large` 85.0%, `small` 83.7%) are set by the generator, so the example shows how the gate behaves, not how any real model performs.

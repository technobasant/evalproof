---
description: Reference for the commands, concepts and Python API of evalproof.
---

# Reference

Exact behaviour of the tool, for looking things up rather than learning.

| Page | What it covers |
|---|---|
| [Commands](commands.md) | every command and flag, with its type, default and exit codes |
| [Configuration](configuration.md) | every key of the suite file, with its default and rules |
| [Run file format](run-file.md) | every field of the JSON file a run writes |
| [Exit codes](exit-codes.md) | what 0, 1, 2, 3, 4 and 130 mean, and what produces each |
| [Comparison JSON](compare-json.md) | the gate decision, its release rules and group rows, and the plan block of `compare --json` |
| [JUnit test reports](junit.md) | the XML that `run --junit` and `compare --gate --junit` write, and how to read it in CI |
| [Concepts](concepts.md) | suites, runs, scorers, calibration, the gate and how cases are paired |
| [API reference](api.md) | the Python objects, generated from the docstrings |
| [Glossary](../glossary.md) | what each term the reports use means |

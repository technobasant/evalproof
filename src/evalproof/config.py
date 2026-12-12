"""Suite configuration: one YAML file describes the data, the system, the scorers and the gate."""

from __future__ import annotations

import difflib
import hashlib
import math
import re
import shlex
import warnings
from pathlib import Path
from typing import Any, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from evalproof.dataset import canonical_json

ScorerType = Literal[
    "exact_match",
    "contains",
    "regex",
    "json_schema",
    "numeric_tolerance",
    "facts",
    "recall_at_k",
    "mrr",
    "ndcg",
    "llm_judge",
    "checks",
    "python",
]


class ConfigError(ValueError):
    pass


MAX_TRIALS = 100  # the most trials per case a suite or ``--trials`` may ask for


class Pricing(BaseModel):
    """USD per million tokens. Local models default to zero."""

    model_config = ConfigDict(extra="forbid")

    input_per_mtok: float = 0.0
    output_per_mtok: float = 0.0

    def cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.input_per_mtok + tokens_out * self.output_per_mtok) / 1_000_000


class GenerationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = 0.0
    seed: int | None = 0
    max_tokens: int = 512
    think: bool | None = False  # reasoning models: off by default for speed and determinism
    extra: dict[str, Any] = Field(default_factory=dict)


def trial_params(params: GenerationParams, trial: int) -> GenerationParams:
    """The generation parameters of one trial: ``seed + trial`` when a seed is set, so a local
    model that honours seeds gives each trial its own sample. Trial 0, and a run with no seed,
    use ``params`` as they are.

    Which fields the suite set explicitly is kept as it was. A hosted provider sends ``seed`` (and
    ``temperature``) only when the suite set it, and ``model_copy(update=...)`` would otherwise
    mark ``seed`` as set and make it start sending one."""
    if trial == 0 or params.seed is None:
        return params
    shifted = params.model_copy(update={"seed": params.seed + trial})
    shifted.__pydantic_fields_set__.clear()
    shifted.__pydantic_fields_set__.update(params.model_fields_set)
    return shifted


COMMAND_PREFIX = "command:"


def command_argv(target: str) -> list[str]:
    """The program and arguments of a ``command:`` target, split with POSIX rules on every
    platform. ``ValueError`` when the command is empty or its quoting does not close."""
    text = target.removeprefix(COMMAND_PREFIX)
    try:
        argv = shlex.split(text, posix=True)
    except ValueError as exc:
        raise ValueError(f"command target {target!r} cannot be split into words: {exc}") from exc
    if not argv:
        raise ValueError("command target is empty: write the program after 'command:'")
    return argv


class TargetConfig(BaseModel):
    """A model or system to call. ``target`` is one of:

    * ``ollama:<model>`` or ``anthropic:<model>``, the two native adapters;
    * ``<profile>:<model>`` for an OpenAI-compatible service: ``openai``, ``azure``,
      ``gemini``, ``mistral``, ``groq``, ``together``, ``fireworks``, ``deepseek``, ``xai``,
      ``openrouter``, ``cerebras``, ``vllm``, ``lmstudio``, ``llamacpp``, or
      ``openai-compatible`` for any other server (it needs ``base_url``). The model name is
      everything after the first colon, so ``openrouter:anthropic/claude-sonnet-4.5`` works;
    * ``python:<module>:<function>``;
    * ``command:<program> [args...]``, any program in any language: it is run once per case (and
      per trial) with the suite's directory as its working directory, gets the case as JSON on
      stdin and prints the answer. The text after ``command:`` is split like a POSIX shell
      would split it (quotes and backslash escapes) on every platform, and no shell runs it, so
      use ``/`` in paths and quote an argument that holds a space;
    * an ``http(s)://`` endpoint.

    ``api_key_env`` names the environment variable that holds the key, replacing the
    provider's usual one. ``headers`` are extra HTTP headers for every provider call (for
    example an ``anthropic-version`` override or a gateway routing header). Keys belong in
    environment variables: ``headers`` never reaches a run file or the cache (and is not part
    of the cache key), but a suite file is usually committed, so a secret placed in it would be
    committed too.
    """

    model_config = ConfigDict(extra="forbid")

    target: str
    label: str | None = None  # how reports name this system, e.g. "qwen3:1.7b + grounded prompt"
    system_prompt: str | None = None
    prompt_template: str = "{input}"
    params: GenerationParams = Field(default_factory=GenerationParams)
    timeout_s: float = 120.0
    base_url: str | None = None
    api_key_env: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    pricing: Pricing = Field(default_factory=Pricing)

    @model_validator(mode="after")
    def _check_command(self) -> TargetConfig:
        if self.target.startswith(COMMAND_PREFIX):
            command_argv(self.target)  # raises ValueError for an empty or unparseable command
        return self

    @property
    def kind(self) -> str:
        if self.target.startswith(("http://", "https://")):
            return "http"
        return self.target.split(":", 1)[0]


class ScorerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    type: ScorerType
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_params(self) -> ScorerConfig:
        # The scorers with a fixed vocabulary are checked when the suite loads, not mid-run.
        if self.type in ("checks", "python", "llm_judge", "regex"):
            from evalproof.scorers import validate_scorer_params  # imports this module

            validate_scorer_params(self.type, self.params)
        return self


class CalibrationConfig(BaseModel):
    """How to calibrate a judge: against a labels file, or against another (trusted) scorer
    sampled down to ``gold_sample`` cases to mimic a small human-reviewed set."""

    model_config = ConfigDict(extra="forbid")

    judge_scorer: str
    labels: str | None = None
    gold_scorer: str | None = None
    gold_sample: int | None = None

    @model_validator(mode="after")
    def _one_source(self) -> CalibrationConfig:
        if (self.labels is None) == (self.gold_scorer is None):
            raise ValueError("calibration needs exactly one of 'labels' or 'gold_scorer'")
        return self


GAIN_RULES = ("estimate", "bound")
GROUP_RULES = ("significant", "estimate")


class GateConfig(BaseModel):
    """Fail only when a drop is both larger than ``max_drop`` and statistically significant.

    ``metric`` gates one scorer. Add ``metrics`` to gate several; their p-values are then
    Holm-corrected so the chance of a false failure across the set stays at ``alpha``.
    Either may be omitted as long as one scorer is named; ``gated`` is the full list.
    """

    model_config = ConfigDict(extra="forbid")

    metric: str | None = None
    metrics: list[str] = Field(default_factory=list)
    max_drop: float = 0.02
    alpha: float = 0.05
    min_cases: int = 20
    max_p95_latency_ms: float | None = None
    max_cost_usd: float | None = None
    n_boot: int = 5000
    # A changed judge (target, CLI, isolation or resolved model) makes two runs' scores
    # incomparable, so the gate refuses unless told to accept it. A new CLI version alone only
    # warns, so a pinned CLI version is advisory.
    allow_judge_change: bool = False
    # Absolute checks on the candidate alone (``evalproof run --gate`` applies just these).
    # ``min_pass_rate`` is the lowest candidate pass rate per gated metric (a float for all of
    # them, or a dict by scorer name); errored cases count as failures. ``must_pass`` lists
    # case tags: a case with one must pass every gated metric. ``max_new_failures`` is the most
    # cases that may go from pass to fail on a binary gated metric, whatever the p-value; 0
    # suits deterministic scorers.
    min_pass_rate: float | dict[str, float] | None = None
    must_pass: list[str] = Field(default_factory=list)
    max_new_failures: int | None = None
    # With repeated trials (``trials`` > 1), how a case's trials become one value on a pass/fail
    # metric: ``mean`` (its pass rate), ``all`` (passed every trial) or ``any`` (at least once).
    # Ignored at one trial per case.
    aggregate: Literal["mean", "all", "any"] = "mean"
    # Release decisions beyond "no significant drop". ``min_gain`` is the smallest improvement the
    # candidate must show on a gated metric, as a fraction (a float for every gated metric, or a
    # dict by metric); ``gain_rule`` says how it is shown: ``estimate`` (the observed delta reaches
    # it and the improvement is significant) or ``bound`` (the lower confidence bound reaches it).
    # ``max_loss`` is the largest loss the candidate may have (non-inferiority): the lower
    # confidence bound of the delta must be above minus it. Neither replaces ``max_drop``.
    min_gain: float | dict[str, float] | None = None
    gain_rule: Literal["estimate", "bound"] = "estimate"
    max_loss: float | dict[str, float] | None = None
    # Per-group results. A case's group is its tag that starts with ``group_tag_prefix``,
    # with the prefix removed (no such tag: the group ``(none)``; two such tags: an error).
    # ``max_group_drop`` (a fraction) and ``max_group_drop_cases`` (net cases lost) are the
    # largest drop a group may have;
    # ``group_rule`` says whether a drop over the limit also has to be significant (``significant``,
    # Holm over every group and gated metric) or is enough on its own (``estimate``). Groups with
    # fewer than ``min_group_cases`` paired cases are reported and not gated.
    group_tag_prefix: str | None = None
    max_group_drop: float | None = None
    max_group_drop_cases: int | None = None
    group_rule: Literal["significant", "estimate"] = "significant"
    min_group_cases: int = 10

    @model_validator(mode="after")
    def _check_absolute(self) -> GateConfig:
        floors = self.min_pass_rate
        for value in floors.values() if isinstance(floors, dict) else [floors]:
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"min_pass_rate must be between 0 and 1, got {value}")
        if self.max_new_failures is not None and self.max_new_failures < 0:
            raise ValueError("max_new_failures must be >= 0")
        return self

    @model_validator(mode="after")
    def _name_a_metric(self) -> GateConfig:
        names = self.gated
        if not names:
            raise ValueError("a gate needs 'metric' or 'metrics'")
        # Keep ``gate.metric`` set for code that gates a single scorer.
        self.metric, self.metrics = names[0], names[1:]
        return self

    @model_validator(mode="after")
    def _check_decision_rules(self) -> GateConfig:
        for key in ("min_gain", "max_loss"):
            margins = getattr(self, key)
            for name, value in margins.items() if isinstance(margins, dict) else [(None, margins)]:
                if value is not None and not (math.isfinite(value) and value >= 0.0):
                    raise ValueError(f"{key} must be a fraction of 0 or more, got {value}")
                if name is not None and name not in self.gated:
                    raise ValueError(f"{key} {name!r} is not a gated metric")
        both = [n for n in self.gated if n in self.min_gains and n in self.max_losses]
        if both:
            raise ValueError(
                f"min_gain and max_loss are both set for {', '.join(repr(n) for n in both)}: "
                "a metric is held to a required gain or to an allowed loss, not both"
            )
        if "gain_rule" in self.model_fields_set and not self.min_gains:
            raise ValueError(
                "gain_rule needs min_gain: it says how a required gain is shown, and none is set"
            )
        if self.has_decision_rules and not 0.0 < self.alpha < 0.5:
            # The one-sided rules read a two-sided interval at twice the level alpha gives.
            raise ValueError(
                f"alpha must be between 0 and 0.5 with min_gain or max_loss, got {self.alpha}"
            )
        return self

    @model_validator(mode="after")
    def _check_groups(self) -> GateConfig:
        if self.group_tag_prefix is not None and not self.group_tag_prefix:
            raise ValueError("group_tag_prefix must not be empty: it would match every tag")
        if self.max_group_drop is not None and not (
            math.isfinite(self.max_group_drop) and self.max_group_drop >= 0.0
        ):
            raise ValueError(
                f"max_group_drop must be a fraction of 0 or more, got {self.max_group_drop}"
            )
        if self.max_group_drop_cases is not None and self.max_group_drop_cases < 0:
            raise ValueError("max_group_drop_cases must be >= 0")
        if self.min_group_cases < 1:
            raise ValueError("min_group_cases must be >= 1")
        if self.has_group_limits and self.group_tag_prefix is None:
            raise ValueError(
                "max_group_drop and max_group_drop_cases need group_tag_prefix: "
                "a group is read from the tags that start with it"
            )
        return self

    @property
    def has_group_limits(self) -> bool:
        """True when the gate limits the drop of a group."""
        return self.max_group_drop is not None or self.max_group_drop_cases is not None

    @property
    def min_gains(self) -> dict[str, float]:
        """The required gain per gated metric that has one."""
        return self._margins(self.min_gain)

    @property
    def max_losses(self) -> dict[str, float]:
        """The allowed loss per gated metric that has one."""
        return self._margins(self.max_loss)

    def _margins(self, setting: float | dict[str, float] | None) -> dict[str, float]:
        if setting is None:
            return {}
        if isinstance(setting, dict):
            return {name: setting[name] for name in self.gated if name in setting}
        return {name: setting for name in self.gated}

    @property
    def has_decision_rules(self) -> bool:
        """True when the gate sets a required gain or an allowed loss."""
        return bool(self.min_gains or self.max_losses)

    @property
    def gated(self) -> list[str]:
        """The scorers to gate on, ``metric`` first, without repeats."""
        names = [self.metric] if self.metric else []
        return list(dict.fromkeys([*names, *self.metrics]))

    @property
    def pass_rate_floors(self) -> dict[str, float]:
        """The minimum pass rate per scorer: a float applies to every gated metric."""
        if self.min_pass_rate is None:
            return {}
        if isinstance(self.min_pass_rate, dict):
            return dict(self.min_pass_rate)
        return {name: self.min_pass_rate for name in self.gated}

    @property
    def has_absolute_checks(self) -> bool:
        """True when the gate sets a check that needs no baseline."""
        return self.min_pass_rate is not None or bool(self.must_pass)


VARIANT_NAME = re.compile(r"[a-z0-9._-]+")

# The parts of a system override that merge into the suite's own rather than replace it.
_MERGED_SYSTEM_KEYS = ("params", "pricing")


class VariantConfig(BaseModel):
    """One way to run the suite: the same cases, scorers and gate, with another model, prompt or
    flag. ``vars`` name what differs (they reach a python system through ``RunContext``, an http
    system in the request body, a command system on stdin, and a model prompt as template fields);
    ``system`` is an optional partial ``TargetConfig`` merged over the suite's ``system``."""

    model_config = ConfigDict(extra="forbid")

    name: str
    vars: dict[str, Any] = Field(default_factory=dict)
    system: dict[str, Any] | None = None

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not VARIANT_NAME.fullmatch(v):
            raise ValueError(f"variant name {v!r} must use only a-z, 0-9, '.', '_' and '-'")
        return v

    @field_validator("vars")
    @classmethod
    def _json_vars(cls, v: dict[str, Any]) -> dict[str, Any]:
        try:
            canonical_json(v)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"vars must be plain JSON values: {exc}") from exc
        return v


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """``override`` over ``base``; a dict meeting a dict is merged key by key, anything else is
    replaced."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def merge_system(base: TargetConfig, override: dict[str, Any]) -> TargetConfig:
    """The suite's ``system`` with a variant's partial override applied.

    ``params`` and ``pricing`` merge key by key (a variant that sets only ``temperature`` keeps the
    suite's ``max_tokens``); every other key, ``headers`` included, is replaced by the override's.
    Raises ``ValidationError`` when the result is not a valid target."""
    merged = base.model_dump()
    for key, value in override.items():
        if key in _MERGED_SYSTEM_KEYS and isinstance(value, dict):
            merged[key] = _merge(merged.get(key) or {}, value)
        else:
            merged[key] = value
    return TargetConfig.model_validate(merged)


class SuiteConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    dataset: str
    system: TargetConfig
    scorers: list[ScorerConfig]
    judge: TargetConfig | None = None
    calibration: CalibrationConfig | None = None
    gate: GateConfig | None = None
    variants: list[VariantConfig] = Field(default_factory=list)
    seed: int = 0
    cache_dir: str = ".evalproof/cache"
    concurrency: int = 1
    # How many times each case runs (1 to 100). Not part of ``suite_fingerprint``: ``evalproof run
    # --trials`` overrides it, and the run records the number it used in ``RunInfo.trials``.
    trials: int = Field(default=1, ge=1, le=MAX_TRIALS)
    base_dir: str = "."

    @model_validator(mode="after")
    def _check_variants(self) -> SuiteConfig:
        names = [v.name for v in self.variants]
        if len(set(names)) != len(names):
            raise ValueError(f"variant names must be unique, got {names}")
        for variant in self.variants:
            if variant.system is None:
                continue
            try:
                merge_system(self.system, variant.system)
            except ValidationError as exc:
                problems = format_validation_error(exc, f"variant {variant.name!r}", TargetConfig)
                raise ValueError(problems.replace("\n", "; ")) from exc
        return self

    @model_validator(mode="after")
    def _check(self) -> SuiteConfig:
        from evalproof.scorers import metric_names  # imports this module

        names = [s.name for s in self.scorers]
        if len(set(names)) != len(names):
            raise ValueError(f"scorer names must be unique, got {names}")
        # A rubric-set judge with ``per_rubric_metrics`` also writes ``<scorer>/<id>`` metrics, and
        # the gate and calibration may name those like any scorer.
        extras = [m for s in self.scorers for m in metric_names(s)[1:]]
        clash = sorted(set(extras) & set(names))
        if clash:
            raise ValueError(f"per-rubric metric names clash with scorer names: {clash}")
        metrics = [*names, *extras]
        if any(s.type == "llm_judge" for s in self.scorers) and self.judge is None:
            raise ValueError("an llm_judge scorer needs a 'judge' target")
        if self.gate:
            for i, name in enumerate(self.gate.gated):
                if name not in metrics:
                    where = "gate.metric" if i == 0 else "gate.metrics"
                    raise ValueError(f"{where} {name!r} is not a scorer name")
            if isinstance(self.gate.min_pass_rate, dict):
                for name in self.gate.min_pass_rate:
                    if name not in metrics:
                        raise ValueError(f"gate.min_pass_rate {name!r} is not a scorer name")
        if self.calibration:
            for field in ("judge_scorer", "gold_scorer"):
                ref = getattr(self.calibration, field)
                if ref is not None and ref not in metrics:
                    raise ValueError(f"calibration.{field} {ref!r} is not a scorer name")
        if self.concurrency < 1:
            raise ValueError("concurrency must be >= 1")
        self._warn_repeated_judge_samples()
        return self

    def _warn_repeated_judge_samples(self) -> None:
        """``num_samples`` above 1 at temperature 0 asks the same question n times."""
        if self.judge is None or self.judge.params.temperature != 0:
            return
        for s in self.scorers:
            samples = s.params.get("num_samples", 1) if s.type == "llm_judge" else 1
            if isinstance(samples, int) and samples > 1:
                warnings.warn(
                    f"scorer {s.name!r} asks the judge {samples} times, but the judge's "
                    "temperature is 0, so the samples will agree: set judge.params.temperature "
                    "above 0, or num_samples to 1",
                    UserWarning,
                    stacklevel=2,
                )

    def resolve(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else Path(self.base_dir) / p

    def variant(self, name: str) -> VariantConfig:
        """The variant called ``name``; a ``ConfigError`` listing the names when there is none."""
        for v in self.variants:
            if v.name == name:
                return v
        known = ", ".join(v.name for v in self.variants) or "none defined"
        raise ConfigError(f"unknown variant {name!r}; the suite's variants: {known}")

    def variant_system(self, name: str | None) -> TargetConfig:
        """The system a variant runs: the suite's with the variant's override merged over it.
        ``None`` is the suite as written."""
        if name is None:
            return self.system
        override = self.variant(name).system
        return self.system if override is None else merge_system(self.system, override)


def _target_identity(cfg: TargetConfig | None) -> dict[str, Any] | None:
    """What decides a target's answers. ``label``, ``timeout_s``, ``headers``, ``api_key_env``
    and ``pricing`` change how it is reported or reached, not what it says."""
    if cfg is None:
        return None
    return {
        "target": cfg.target,
        "system_prompt": cfg.system_prompt,
        "prompt_template": cfg.prompt_template,
        "params": cfg.params.model_dump(mode="json"),
        "base_url": cfg.base_url,
    }


def suite_fingerprint(
    cfg: SuiteConfig, system_cfg: TargetConfig | None = None, variant: str | None = None
) -> str:
    """A short hash of what makes a run's scores: the system under test, the judge, every
    scorer and the seed. ``system_cfg`` is the target that actually ran, overrides included;
    it defaults to the suite's own, with the variant's override merged in when ``variant`` names
    one. A variant adds its name and vars to the hash; a run without one hashes exactly as it did
    before variants existed.

    The dataset is not in it (``evalproof verify`` checks it case by case), nor is anything that
    only names or paces the run: the labels, timeouts, headers, key variable, pricing, gate,
    cache directory, concurrency and suite name.
    """
    material: dict[str, Any] = {
        "system": _target_identity(system_cfg or cfg.variant_system(variant)),
        **_scoring_material(cfg),
    }
    if variant is not None:
        material["variant"] = {"name": variant, "vars": cfg.variant(variant).vars}
    return hashlib.sha256(canonical_json(material).encode()).hexdigest()[:16]


def _scoring_material(cfg: SuiteConfig) -> dict[str, Any]:
    return {
        "judge": _target_identity(cfg.judge),
        "scorers": [s.model_dump(mode="json") for s in cfg.scorers],
        "seed": cfg.seed,
    }


def scoring_fingerprint(cfg: SuiteConfig) -> str:
    """A short hash of what turns outputs into scores: the judge, every scorer and the seed, and
    not the system under test. Two runs of the same suite with different ``--system`` or
    variants have the same one, so a plan (``evalproof plan freeze``) can check that the
    baseline and the candidate were scored the same way as when it was frozen, which
    ``suite_fingerprint`` cannot say: the candidate's system is meant to differ.

    A variant changes only the system (its ``system`` override and ``vars`` reach the system under
    test, never the judge or the scorers), so there is no variant argument. The inputs are the
    ones ``suite_fingerprint`` hashes for the judge, the scorers and the seed.
    """
    return hashlib.sha256(canonical_json(_scoring_material(cfg)).encode()).hexdigest()[:16]


def _model_in(annotation: Any) -> type[BaseModel] | None:
    """The pydantic model inside an annotation such as ``GateConfig | None`` or ``list[X]``."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in get_args(annotation):
        found = _model_in(arg)
        if found is not None:
            return found
    return None


def format_validation_error(
    exc: ValidationError, path: str | Path, model: type[BaseModel] | None = None
) -> str:
    """One readable line per problem, ``<path>: <where>: <what>``, with no pydantic URLs. An
    unknown key gets a suggestion when one is close, and the valid keys otherwise."""
    lines = []
    for err in exc.errors(include_url=False):
        loc = err["loc"]
        msg = err["msg"].removeprefix("Value error, ")
        if err["type"] == "extra_forbidden":
            current: type[BaseModel] | None = model or SuiteConfig
            for part in loc[:-1]:
                if isinstance(part, str) and current is not None:
                    field = current.model_fields.get(part)
                    current = _model_in(field.annotation) if field else None
            valid = list(current.model_fields) if current else []
            if current is TargetConfig:  # system and judge also take prompt text from a file
                valid += ["system_prompt_file", "prompt_template_file"]
            bad = str(loc[-1])
            close = difflib.get_close_matches(bad, valid, n=1)
            if close:
                msg = f"unknown key (did you mean {close[0]!r}?)"
            else:
                msg = f"unknown key (valid keys: {', '.join(valid)})" if valid else "unknown key"
        where = ".".join(str(part) for part in loc)
        lines.append(f"{path}: {where}: {msg}" if where else f"{path}: {msg}")
    return "\n".join(lines)


def load_config(path: str | Path) -> SuiteConfig:
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"suite file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    raw.setdefault("base_dir", str(path.parent))
    # Prompt and rubric text may live in files next to the suite.
    blocks = [raw.get("system"), raw.get("judge")]
    variants = raw.get("variants")
    if isinstance(variants, list):  # a variant's system override takes prompt files too
        blocks += [v.get("system") for v in variants if isinstance(v, dict)]
    for block in blocks:
        if isinstance(block, dict):
            for key in ("system_prompt", "prompt_template"):
                file_key = f"{key}_file"
                if file_key in block:
                    text_file = path.parent / block.pop(file_key)
                    block[key] = text_file.read_text(encoding="utf-8-sig")
    try:
        return SuiteConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(format_validation_error(exc, path)) from exc

# Copyright 2025
# License-Identifier: Apache-2.0
from __future__ import annotations

"""
Configuration validation utilities.

Public API:
- Dataclasses: Op, When, CrossRule, FieldSpec, ConfigSchema, ConfigError
- Functions:  build_model(schema) -> Type[BaseModel]
               validate_config(schema, data) -> tuple[BaseModel|None, list[ConfigError]]

Features:
- Declarative field specs (type, alias, defaults, regex, choices, normalizers)
- Dynamic Pydantic v2 model builder with per-field validators
- Secret-reference guard (prevents JSON plaintext in secret-ref fields)
- Cross-field rule engine (requires/implies/forbids/one_of/equals/custom)
- Uniform error model with severity


Validation Helpers
------------------

A tiny, typed layer on top of Pydantic v2 for declarative configuration
validation—built with Juju charms.

What this module gives?
--------------------------
- FieldSpec and ConfigSchema: declare fields once (type, alias as in
  `config.yaml`, defaults, regex, choices, normalizers).
- Dynamic Pydantic model: created from your schema at runtime.
- Cross-field rules: `requires`, `implies`, `forbids`, `one_of`,
  `mutually_exclusive`/`at_most_one`, `at_least_one`, `equals`, and `custom`
  (your callable).
- Uniform error model (ConfigError) can be used for status or logs.

Public API
-------------------
- Dataclasses:
  - FieldSpec
  - ConfigSchema
  - CrossRule
  - When
  - Op
  - ConfigError

- Functions:
  - build_model(schema) -> Type[pydantic.BaseModel] (internal)
  - validate_config(schema, data) -> tuple[BaseModel|None, list[ConfigError]] (public)

Key concepts
------------
- Aliases: Use the config.yaml key name (e.g. storage-class)
  as the alias in FieldSpec. Cross-field rules also operate on aliases
  dumps (`model_dump(by_alias=True)`), so write rule field names using the
  aliased keys.

- Normalizers: Set normalizers=("strip", "lower", "upper") per field
  as needed. They run before validation.

- Secret guard: Set secret_ref=True to reject JSON-looking or multiline
  strings where users should have provided a secret ID (e.g. `secret:abc`).

- "Set" semantics in rules: values count as set if:
  - True (for booleans),
  - a non-empty trimmed string,
  - a non-empty collection/dict,
  - or any non-None value. (False and "" are not set.)


Using in a charm
----------------
Typical pattern inside a charm:

    cfg = dict(self.config)
    model, errors = validate_config(schema, cfg)

    if errors:
        # Convert to a concise, detailed BlockedStatus
        msg = "; ".join(f"[{e.code}] {e.field or '<config>'}: {e.message}" for e in errors[:5])
        if len(errors) > 5:
            msg += f"; +{len(errors)-5} more"
        self.unit.status = BlockedStatus(msg or "configuration invalid")
        return

    # All good
    self.unit.status = ActiveStatus("config ok")

Design notes
------------
- Pydantic v2 is used under the hood for parsing and validation.
- Fields and validators are registered before the dynamic model class is
  created
- Cross-rules run on normalized values (model_dump(by_alias=True)), so rules
  see the same keys which is set in `config.yaml` 
- For closed sets, prefer `StrEnum` as the field `typ` instead of `choices=`.

Common pitfalls
---------------
- Rule doesn’t fire? If we mark a field required=True, Pydantic may fail
  before cross-rules run. Make it optional and enforce with a rule if the
  requirement is conditional (e.g., “if path is set, bucket is required”).
- Aliases in rules: Always use the alias (config key), not the Python
  attribute name (e.g. "bucket-region", not "bucket_region").
- Booleans: Only True counts as “set” in rules. False is treated as not set.
- Secret refs: Use both regex (e.g., secret:) and secret_ref=True
  to discourage pasting plaintext JSON.

"""

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Tuple,
    Type,
    cast,
)

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


# -------- Public API --------

class Op(StrEnum):
    """Primitive operators for cross-field conditions used by class When.

    Members:
        IS_SET:    Field is present and considered non-empty (True for bools).
        NOT_SET:   Negation of IS_SET.
        EQ:        Equality (==).
        NE:        Inequality (!=).
        IN:        Right-hand value contains left-hand value.
        NOT_IN:    Negation of IN.
        MATCHES:   Regex fullmatch on a string value.
        CONTAINS:  Sequence containment (value in field).
    """
    IS_SET = "is_set"
    NOT_SET = "not_set"
    EQ = "=="
    NE = "!="
    IN = "in"
    NOT_IN = "not_in"
    MATCHES = "matches"
    CONTAINS = "contains"


@dataclass(frozen=True)
class When:
    """A single condition over one field used to gate a cross-field rule.

    Attributes:
        field: Field name to inspect.
        op:    Operator applied to the field value.
        value: Optional right-hand side value (for EQ/NE/IN/NOT_IN/MATCHES/CONTAINS).
        ci:    If True and both sides are strings, compare case-insensitively (EQ/NE/IN).
    """
    field: str
    op: Op
    value: Any = None
    ci: bool = False


RuleKind = Literal[
    "requires",
    "implies",
    "forbids",
    "mutually_exclusive",
    "one_of",
    "at_least_one",
    "at_most_one",
    "equals",
    "custom",
]


@dataclass
class CrossRule:
    """Generic cross-field rule with optional preconditions.

    Args:
        kind:     Rule type.
        fields:   Subject fields for this rule (aliases preferred for consistency).
        when:     Predicates all must hold for the rule to apply.
        message:  Optional human-friendly error message; overrides default text.
        pairs:    For implies rules, explicit (A, B) pairs meaning A implies B.
        check:    For custom rules, a callable check(values) -> str | None.
                  Return a string (error message) to signal violation, or None if OK.
        code:     Short machine-readable code (e.g., "missing", "invalid", "conflict").
        severity: "error" (default) or "warning".
    """
    kind: RuleKind
    fields: Tuple[str, ...] = ()
    when: Tuple[When, ...] = ()
    message: Optional[str] = None
    pairs: Tuple[Tuple[str, str], ...] = ()
    check: Optional[Callable[[Dict[str, Any]], Optional[str]]] = None
    code: str = "invalid"
    severity: Literal["error", "warning"] = "error"


# --------------- Field / Schema ----------------

Normalizer = Literal["strip", "lower", "upper"]


@dataclass
class FieldSpec:
    """Specification for one configuration field.

    Attributes:
        name:         Internal attribute name on the generated Pydantic model.
        typ:          Python type (or Enum type) accepted by Pydantic.
        required:     If True and no default is provided, field is required.
        alias:        External key (e.g., "storage-class"); used for deserialization.
        default:      Default value (ignored when required=True and default is None).
        description:  Human-readable description stored in the schema.
        regex:        Optional regex string validated via fullmatch on strings.
        min_len:      Minimum string length (inclusive).
        max_len:      Maximum string length (inclusive).
        choices:      Allowed string values (pre-Pydantic check, unnecessary if typ is Enum).
        normalizers:  Normalizers applied before validation (subset of "strip"|"lower"|"upper").
        secret_ref:   If True, block JSON-looking or multi-line strings to avoid secret leaks.
    """
    name: str
    typ: Type[Any]
    required: bool = False
    alias: Optional[str] = None
    default: Any = None
    description: Optional[str] = None
    regex: Optional[str] = None
    min_len: Optional[int] = None
    max_len: Optional[int] = None
    choices: Optional[Iterable[str]] = None
    normalizers: Tuple[Normalizer, ...] = ()
    secret_ref: bool = False


@dataclass
class ConfigSchema:
    """Configuration schema: fields + cross-field rules + extra key handling.

    Attributes:
        fields: List of FieldSpec describing accepted keys.
        rules:  List of CrossRule for cross-field validation.
        extra:  Pydantic extra behavior: "ignore" (default) or "forbid".
    """
    fields: List[FieldSpec]
    rules: List[CrossRule] = field(default_factory=list)
    extra: Literal["ignore", "forbid"] = "ignore"


# -----  Error model -------

@dataclass
class ConfigError:
    """Uniform error object returned by validation routines.

    Attributes:
        field:    Offending field (alias) or None for global/cross errors.
        code:     Machine-readable code (e.g., "missing", "invalid", "conflict").
        message:  Human-readable message describing the violation.
        severity: "error" (default) or "warning".
    """
    field: Optional[str]
    code: str
    message: str
    severity: Literal["error", "warning"] = "error"


# --------- Model builder ----------

def _make_field(fs: FieldSpec) -> tuple[str, Type[Any], Any, Dict[str, Any]]:
    """Translate a FieldSpec into Pydantic class members.

    Returns:
        Tuple (name, annotation, default, kwargs) where:
          - name is the attribute name on the model
          - annotation is the field's type annotation
          - default is the default value
          - kwarg are passed into func pydantic.Field
    """
    kwargs: Dict[str, Any] = {}
    if fs.description:
        kwargs["description"] = fs.description
    if fs.alias:
        kwargs["alias"] = fs.alias
        kwargs["validation_alias"] = fs.alias
        kwargs["serialization_alias"] = fs.alias

    default: Any = ... if fs.required and fs.default is None else fs.default
    return fs.name, fs.typ, default, kwargs


def build_model(schema: ConfigSchema) -> Type[BaseModel]:
    """Create a Pydantic v2 model from a ConfigSchema.

    The generated model:
      - Adds all fields with proper type annotations and defaults.
      - Attaches per-field normalizers (mode="before") and field-level validators.
      - Exposes __apply_rules__(values: dict) -> list[ConfigError] as a @staticmethod
        for running cross-field rules after field-level validation.

    Args:
        schema: The configuration schema describing fields and cross rules.

    Returns:
        A concrete subclass of pydantic.BaseModel suitable for validation.
    """
    namespace: Dict[str, Any] = {
        "model_config": ConfigDict(populate_by_name=True, extra=schema.extra),
        "__annotations__": {},  # pydantic v2 requires explicit annotations
    }

    for fs in schema.fields:
        name, annotation, default, kwargs = _make_field(fs)
        cast(Dict[str, Any], namespace["__annotations__"])[name] = annotation
        namespace[name] = Field(default, **kwargs)

        if fs.normalizers:
            norms: Tuple[Normalizer, ...] = fs.normalizers

            @field_validator(name, mode="before")  # type: ignore[arg-type]
            def _normalize(v: Any, *, _norms: Tuple[Normalizer, ...] = norms) -> Any:
                """Apply configured string normalizers (strip/lower/upper) before validation."""
                if not isinstance(v, str):
                    return v
                s = v
                if "strip" in _norms:
                    s = s.strip()
                if "lower" in _norms:
                    s = s.lower()
                if "upper" in _norms:
                    s = s.upper()
                return s

            namespace[f"normalize__{name}"] = _normalize

        if any([fs.regex, fs.min_len, fs.max_len, fs.choices, fs.secret_ref]):
            rx: Optional[re.Pattern[str]] = re.compile(fs.regex) if fs.regex else None
            allowed: Optional[set[str]] = set(fs.choices) if fs.choices else None
            min_len: Optional[int] = fs.min_len
            max_len: Optional[int] = fs.max_len
            is_secret: bool = fs.secret_ref

            @field_validator(name)  # type: ignore[arg-type]
            def _field_level(
                v: Any,
                *,
                _rx: Optional[re.Pattern[str]] = rx,
                _allowed: Optional[set[str]] = allowed,
                _min: Optional[int] = min_len,
                _max: Optional[int] = max_len,
                _secret: bool = is_secret,
            ) -> Any:
                """Validate regex/length/choices and perform basic secret-ref guarding."""
                if v is None:
                    return v
                if isinstance(v, str):
                    if _rx and not _rx.fullmatch(v):
                        raise ValueError("does not match required pattern")
                    if _min is not None and len(v) < _min:
                        raise ValueError(f"length < {_min}")
                    if _max is not None and len(v) > _max:
                        raise ValueError(f"length > {_max}")
                    if _secret:
                        s = v.strip()
                        if (s.startswith("{") and s.endswith("}")) or "\n" in s:
                            raise ValueError("expects a secret reference id/label, not JSON content")
                if _allowed is not None and isinstance(v, str) and v not in _allowed:
                    raise ValueError(f"value must be one of: {', '.join(sorted(_allowed))}")
                return v

            namespace[f"validate__{name}"] = _field_level

    # build the model class with validators already present in the namespace.
    Model: Type[BaseModel] = cast(Type[BaseModel], type("GeneratedConfigModel", (BaseModel,), namespace))

    # ------------ apply cross-rules ------------

    def _apply_rules(values: Dict[str, Any]) -> List[ConfigError]:
        """Evaluate cross-field rules.

        Args:
            values: Dict of validated values as produced by model_dump(by_alias=True).

        Returns:
            A list of ConfigError describing all rule violations found.
        """
        errs: List[ConfigError] = []

        def is_set(v: Any) -> bool:
            """Return True if value is considered set for rule evaluation."""
            if v is None:
                return False
            if isinstance(v, bool):
                return v  # only True counts as set
            if isinstance(v, str):
                return v.strip() != ""
            if isinstance(v, (list, tuple, set, dict)):
                return len(v) > 0
            return True

        def get(n: str) -> Any:
            """Convenience accessor."""
            return values.get(n)

        def when_ok(conds: Tuple[When, ...]) -> bool:
            """Check whether all preconditions hold."""
            for w in conds:
                v = get(w.field)
                if w.op == Op.IS_SET:
                    if not is_set(v):
                        return False
                elif w.op == Op.NOT_SET:
                    if is_set(v):
                        return False
                elif w.op in (Op.EQ, Op.NE):
                    a, b = v, w.value
                    if w.ci and isinstance(a, str) and isinstance(b, str):
                        a, b = a.lower(), b.lower()
                    ok = (a == b)
                    if w.op == Op.NE:
                        ok = not ok
                    if not ok:
                        return False
                elif w.op in (Op.IN, Op.NOT_IN):
                    container = w.value if isinstance(w.value, (list, tuple, set)) else [w.value]
                    probe = v
                    if w.ci and isinstance(probe, str):
                        container = [str(x).lower() for x in container]
                        probe = probe.lower()
                    ok = probe in container
                    if w.op == Op.NOT_IN:
                        ok = not ok
                    if not ok:
                        return False
                elif w.op == Op.MATCHES:
                    if not isinstance(v, str) or not re.fullmatch(str(w.value), v or ""):
                        return False
                elif w.op == Op.CONTAINS:
                    try:
                        if w.value not in (v or []):
                            return False
                    except TypeError:
                        return False
                else:
                    return False
            return True

        def add(field: Optional[str], code: str, msg: str, severity: Literal["error", "warning"] = "error") -> None:
            """Append a ConfigError to the output list."""
            errs.append(ConfigError(field, code, msg, severity))

        for r in schema.rules:
            if not when_ok(r.when):
                continue

            f = r.fields
            set_fields = [n for n in f if is_set(get(n))]

            if r.kind == "requires":
                missing = [n for n in f if not is_set(get(n))]
                if missing:
                    add(missing[0], r.code, r.message or f"required: {', '.join(missing)}", r.severity)

            elif r.kind == "implies":
                if r.pairs:
                    for a, b in r.pairs:
                        if is_set(get(a)) and not is_set(get(b)):
                            add(b, r.code, r.message or f"{b} is required when {a} is set", r.severity)
                else:
                    missing = [n for n in f if not is_set(get(n))]
                    if missing:
                        add(missing[0], r.code, r.message or f"missing: {', '.join(missing)}", r.severity)

            elif r.kind == "forbids":
                if set_fields:
                    add(set_fields[0], r.code, r.message or f"forbidden: {', '.join(set_fields)}", r.severity)

            elif r.kind in ("mutually_exclusive", "at_most_one"):
                if len(set_fields) > 1:
                    add(None, r.code, r.message or f"mutually exclusive: {', '.join(set_fields)}", r.severity)

            elif r.kind == "one_of":
                if len(set_fields) != 1:
                    add(None, r.code, r.message or f"exactly one of {', '.join(f)} must be set", r.severity)

            elif r.kind == "at_least_one":
                if len(set_fields) < 1:
                    add(None, r.code, r.message or f"at least one of {', '.join(f)} must be set", r.severity)

            elif r.kind == "equals":
                vals = [get(n) for n in f if is_set(get(n))]
                if len(vals) >= 2 and any(x != vals[0] for x in vals[1:]):
                    add(None, r.code, r.message or f"fields must be equal: {', '.join(f)}", r.severity)

            elif r.kind == "custom":
                if r.check:
                    msg = r.check(values)
                    if msg:
                        add(None, r.code, r.message or msg, r.severity)

            else:
                add(None, "invalid_rule", f"unknown rule kind: {r.kind}", "warning")

        return errs

    setattr(Model, "__apply_rules__", staticmethod(_apply_rules))
    return Model


# ------------ Validation entrypoints ---------------

def validate_config(schema: ConfigSchema, data: Dict[str, Any]) -> Tuple[Optional[BaseModel], List[ConfigError]]:
    """Validate raw config data against schema.

    Steps:
      1. Build a Pydantic model from the schema.
      2. Validate field-level constraints (types, regex, choices, etc.).
      3. Run cross-field rules.
      4. On success, return the validated model (with normalized values) and [];
         on failure, return (None, errors).

    Args:
        schema: A ConfigSchema instance.
        data:   Raw configuration mapping.

    Returns:
        Tuple of (model_or_None, list_of_ConfigError).
    """
    Model: Type[BaseModel] = build_model(schema)
    try:
        model: BaseModel = Model.model_validate(data)
    except ValidationError as ex:
        return None, _map_pydantic_errors(ex)

    values: Dict[str, Any] = cast(Dict[str, Any], model.model_dump(by_alias=True))
    cross_errs: List[ConfigError] = cast(List[ConfigError], getattr(Model, "__apply_rules__")(values))
    if cross_errs:
        return None, cross_errs
    return model, []


def _map_pydantic_errors(ex: ValidationError) -> List[ConfigError]:
    """Convert pydantic.ValidationError into a list of ConfigError.

    Pydantic v2 error entries include loc, type, and msg. We map them as:
      - code = "missing" if type == "missing" else "invalid"
      - field is the first component of loc (if present)
      - message is Pydantic's msg

    Args:
        ex: Validation error raised by Pydantic.

    Returns:
        List of ConfigError ready to surface to callers.
    """
    out: List[ConfigError] = []
    for err in ex.errors():
        loc = err.get("loc") or ()
        field = str(loc[0]) if loc else None
        typ = err.get("type", "value_error")
        msg = err.get("msg", "invalid value")
        code = "missing" if typ == "missing" else "invalid"
        out.append(ConfigError(field, code, msg))
    return out

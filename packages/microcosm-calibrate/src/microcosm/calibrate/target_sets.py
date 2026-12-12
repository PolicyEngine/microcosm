"""Declared target sets: which compiled targets a product calibrates to.

A release tool calibrates to a subset of the targets its country compiles.
Each country declares that subset as data, for each product and mode: the
families, the levels and the rule. This module reads the declarations and
selects by them (microcosm#1728). It holds no country code: a country passes
the named predicates and rules its declarations use as callables.

A country ships its declarations as the typed ``target_sets`` resource of its
spec bundle (``<country>/spec/target_sets.yaml``, schema
``target_sets.schema.json`` of ``microcosm.build.spec_engine``). The spec
engine reads the file strictly, checks it against the schema, and keeps the
descriptions and rationales apart from the content that a selection reads.
:func:`load_target_set_declarations` takes the object the engine parsed. It
has this form::

    version: 1
    country: <country>
    level_rule:
      keys: [<metadata key>, ...]
      values: [<level>, ...]        # or "*"
      conflict: first               # or refuse
      rationale: <why>
    products:
    - id: <product>
      tool: <path of the tool>
      option: <the option that picks the mode>
      default_mode: <mode>
      modes:
      - id: <mode>
        description: <what the product calibrates to>
        compiled: [<clause>, ...]
        built: [<built rows>, ...]

The products, the modes, the clauses and the built rows are lists, so their
declared order is part of the declaration. The order of the fields of an
object is not, and neither is the order of the names in a list of families
or levels.

**Families and levels.** A target's family is ``spec.family``. Its level
comes from the country's ``level_rule``: the first truthy value of the rule's
``keys`` in the target's metadata. These are the labels the shared
target-loss rule reads (``microcosm.calibrate.target_loss_rules``,
microcosm#1729), so a target has one family and one level everywhere, and
each country states its reading in one form.

``values`` closes the set of levels: a target whose level is not one of them,
or that has no level, is refused. With ``"values": "*"`` any level is
accepted, and a target with no level has the level ``"unspecified"``. With
``"conflict": "refuse"``, a target whose keys hold two different levels is
refused; with ``"first"``, the first key that has a value gives the level.

A rule has two uses, and a country chooses where each one runs:

- :func:`require_declared_levels` is the check. It reads every target and
  refuses, in one error, all the targets that the rule does not accept. A
  country runs it where its targets are compiled, so that a build stops
  before it spends any compute.
- :meth:`LevelRule.read` is the reading with no check: the first key that has
  a value, else ``"unspecified"``. For a target that passed the check it is
  the level that :meth:`LevelRule.level_of` gives. A step that runs late in a
  build reads levels with it, so that step is never the first to refuse a
  target. :meth:`LevelRule.level_of` reads and checks one target.

With a closed rule, the loader also refuses a clause or a built entry that
names a level outside ``values``, so a misspelled level stops the load.

**Compiled clauses.** A clause keeps the compiled specs that pass all of its
tests, in compile order:

- ``families``: family names, or ``"*"`` for any family;
- ``levels``: level names, or ``"*"`` for any level;
- ``left_out_levels`` (optional, only with a list of ``levels``): the levels
  of the clause's families that the clause leaves out on purpose, as a list
  of ``{"level": ..., "rationale": ...}``;
- ``metadata`` (optional): one test for each named key, one of
  ``{"present": true}`` (the key is in the metadata), ``{"equals": v}``,
  ``{"not_equals": v}`` (a missing key is not equal), or
  ``{"not_prefix": "text"}`` (the key holds a nonempty string that does not
  start with ``text``);
- ``exclude`` (optional): names of country predicates; a spec that any of
  them accepts is dropped;
- ``rule`` (optional): the name of a country rule. It takes the clause's
  specs and returns the specs it keeps (for example a reconciliation) and a
  receipt.

Each clause has an ``id``. A tool can turn on only some clauses by id (for
example from a ``--families`` option). The selection is the output of each
clause in declaration order. A spec that two clauses keep is an error in the
declaration.

**Rows left out by level.** A clause that lists ``levels`` drops the targets
of its families at every other level. The selection counts them by family and
level (``left_out_by_level``), so a target that a product does not keep
because of its level leaves a record: a target is counted when an active
clause names its family and no active clause that names its family keeps its
level. A tool writes the counts in its receipt.

A level must be left out on purpose. The selection refuses a counted target
unless a clause of the mode that names its family keeps the level or lists it
in ``left_out_levels``. A clause that a run turned off still counts: the
declaration states the level, and the run chose not to keep it. So the
clauses of a mode state every level of their families: they keep the level,
or they leave it out with a reason. A new level in a feed stops the
selection, with the family and the level in the error, and the answer is a
reviewed edit of the declaration. A tool selects right after it compiles, so
this refusal also comes before the compute.

**Built rows.** A tool also makes rows that are not compiled (for example
population marginals from a ladder). A ``built`` entry names their family and
the level that each value of its option gives, so that the declaration states
the whole target set. The selector does not make these rows.

**Selection by level.** A mode with a closed level set and one clause for
each level (any family, no tests, its own level) can also be selected by a
set of levels that the caller gives at run time. :func:`select_by_levels`
keeps the targets of those levels (all of them by default) in compile order.
It returns them as a registry, with a receipt that lists every target, kept
or not (schema ``microcosm.calibrate.target-selection.v1``). It refuses a
requested level that no target has, and an empty selection. The UK full
build selects its solve surface this way (microcosm#1759).

**Rationale.** Each clause and built entry has a ``rationale``: why the
product keeps those rows. The UK membership files give a signed rationale for
each exclusion in the same way.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from .registry import TargetRegistry

__all__ = [
    "ANY",
    "DECLARATION_VERSION",
    "LEVEL_CONFLICTS",
    "SELECTION_RECEIPT_SCHEMA",
    "UNSPECIFIED_LEVEL",
    "BuiltRows",
    "LevelRule",
    "LevelSelection",
    "MetadataTest",
    "ProductDeclaration",
    "TargetSetClause",
    "TargetLevelError",
    "TargetSetDeclaration",
    "TargetSetDeclarationError",
    "TargetSetDeclarations",
    "TargetSetSelection",
    "clause_predicate",
    "load_target_set_declarations",
    "require_declared_levels",
    "select_by_levels",
    "select_target_set",
    "target_set_census",
    "undeclared_cells",
]

ANY = "*"
DECLARATION_VERSION = 1
UNSPECIFIED_LEVEL = "unspecified"
#: How a level rule treats a target whose keys hold different levels.
LEVEL_CONFLICTS = ("first", "refuse")
#: The receipt schema of :func:`select_by_levels`.
SELECTION_RECEIPT_SCHEMA = "microcosm.calibrate.target-selection.v1"

_TOP_KEYS = frozenset({"version", "country", "description", "level_rule", "products"})
_LEVEL_RULE_KEYS = frozenset({"keys", "values", "conflict", "rationale"})
_PRODUCT_KEYS = frozenset({"id", "tool", "option", "default_mode", "modes"})
_MODE_KEYS = frozenset({"id", "description", "compiled", "built"})
_CLAUSE_KEYS = frozenset(
    {
        "id",
        "families",
        "levels",
        "left_out_levels",
        "metadata",
        "exclude",
        "rule",
        "rationale",
    }
)
_LEFT_OUT_LEVEL_KEYS = frozenset({"level", "rationale"})
#: How many target names an error about levels gives for each group.
_LEVEL_ERROR_EXAMPLES = 3
_BUILT_KEYS = frozenset({"id", "family", "levels", "option", "source", "rationale"})
_TEST_KINDS = frozenset({"present", "equals", "not_equals", "not_prefix"})
#: The kinds that compare a metadata value with the declared value.
_COMPARING_KINDS = frozenset({"equals", "not_equals"})

Predicate = Callable[[Any], bool]
Rule = Callable[[tuple[Any, ...]], tuple[Sequence[Any], Any]]


class TargetSetDeclarationError(ValueError):
    """A declaration that does not have the declared form."""


class TargetLevelError(ValueError):
    """Targets at a geography level that the declarations do not accept.

    Either the country's level rule refuses the level
    (:func:`require_declared_levels`), or no clause of the selected mode
    keeps the level or declares it as left out (:func:`select_target_set`).
    """


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LevelRule:
    """How a target's level is read from its metadata (see the module docstring).

    The level is the first truthy value of ``keys``. With ``conflict`` set to
    ``"refuse"``, two keys that hold different truthy values are refused.
    With ``values`` (a closed set), a level outside it is refused, and so is a
    target with no level; without it (``None``), a target with no level is
    ``"unspecified"``.
    """

    keys: tuple[str, ...]
    values: frozenset[str] | None = None
    conflict: str = "first"
    rationale: str = ""

    def read(self, spec: Any) -> str:
        """The level that the keys give, with no check.

        The first truthy value of ``keys``, else ``"unspecified"``. For a
        target that the rule accepts, this is :meth:`level_of`.
        """

        for key in self.keys:
            value = spec.metadata.get(key)
            if value:
                return str(value)
        return UNSPECIFIED_LEVEL

    def problem(self, spec: Any) -> str | None:
        """Why the rule refuses ``spec``, or ``None`` when it accepts it."""

        present = [value for key in self.keys if (value := spec.metadata.get(key))]
        if self.conflict == "refuse" and any(
            value != present[0] for value in present[1:]
        ):
            different = sorted({str(value) for value in present})
            return f"its level keys disagree ({', '.join(different)})"
        if self.values is None:
            return None
        if not present:
            return "it has no level"
        if present[0] not in self.values:
            return f"the level {str(present[0])!r} is not a declared level"
        return None

    def level_of(self, spec: Any) -> str:
        held = [spec.metadata.get(key) for key in self.keys]
        if self.conflict == "refuse":
            present = [value for value in held if value]
            if any(value != present[0] for value in present[1:]):
                raise ValueError(
                    f"Target {spec.name!r} has contradictory geography levels."
                )
        # The first truthy value, else the last key's value, as ``a or b`` does.
        level = next((value for value in held if value), held[-1])
        if self.values is None:
            return str(level) if level else UNSPECIFIED_LEVEL
        if level not in self.values:
            raise ValueError(
                f"Target {spec.name!r} has unsupported geography level {level!r}."
            )
        return str(level)


@dataclass(frozen=True)
class MetadataTest:
    """One test on one metadata key."""

    key: str
    kind: str
    value: Any = None

    def accepts(self, metadata: Mapping[str, Any]) -> bool:
        if self.kind == "present":
            return (self.key in metadata) is bool(self.value)
        if self.kind == "equals":
            return metadata.get(self.key) == self.value
        if self.kind == "not_equals":
            return metadata.get(self.key) != self.value
        held = metadata.get(self.key)
        return isinstance(held, str) and bool(held) and not held.startswith(self.value)


@dataclass(frozen=True)
class TargetSetClause:
    """Compiled specs of some families and levels that pass every test."""

    clause_id: str
    families: frozenset[str] | None
    levels: frozenset[str] | None
    metadata: tuple[MetadataTest, ...]
    exclude: tuple[str, ...]
    rule: str | None
    rationale: str
    #: The levels of the clause's families that the clause leaves out on
    #: purpose, each with its reason.
    left_out_levels: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def accepts(
        self, spec: Any, level: str, predicates: Mapping[str, Predicate]
    ) -> bool:
        if self.families is not None and spec.family not in self.families:
            return False
        return self.accepts_level_and_metadata(spec, level, predicates)

    def accepts_level_and_metadata(
        self, spec: Any, level: str, predicates: Mapping[str, Predicate]
    ) -> bool:
        """Every test but the family one, for a caller that selected the family."""

        if self.levels is not None and level not in self.levels:
            return False
        metadata = spec.metadata
        if not all(test.accepts(metadata) for test in self.metadata):
            return False
        return not any(predicates[name](spec) for name in self.exclude)


@dataclass(frozen=True)
class BuiltRows:
    """Rows a tool makes outside the compile, and the level each option gives."""

    built_id: str
    family: str
    levels: Mapping[str, str]
    option: str | None
    source: str
    rationale: str


@dataclass(frozen=True)
class TargetSetDeclaration:
    """What one product calibrates to in one mode."""

    country: str
    product: str
    mode: str
    description: str
    #: The country's level rule, the same one for every product and mode.
    level_rule: LevelRule
    compiled: tuple[TargetSetClause, ...]
    built: tuple[BuiltRows, ...]

    @property
    def clause_ids(self) -> tuple[str, ...]:
        return tuple(clause.clause_id for clause in self.compiled)

    def clause(self, clause_id: str) -> TargetSetClause:
        for clause in self.compiled:
            if clause.clause_id == clause_id:
                return clause
        raise KeyError(
            f"{self.product}/{self.mode} declares no compiled clause {clause_id!r}; "
            f"it declares {list(self.clause_ids)}."
        )

    def built_rows(self, built_id: str) -> BuiltRows:
        for built in self.built:
            if built.built_id == built_id:
                return built
        raise KeyError(
            f"{self.product}/{self.mode} declares no built rows {built_id!r}."
        )

    def level_of(self, spec: Any) -> str:
        return self.level_rule.level_of(spec)


@dataclass(frozen=True)
class ProductDeclaration:
    """One product: the option that picks its mode, and each mode's target set."""

    product: str
    tool: str
    option: str
    default_mode: str
    modes: Mapping[str, TargetSetDeclaration]

    @property
    def mode_names(self) -> tuple[str, ...]:
        return tuple(self.modes)

    def mode(self, name: str) -> TargetSetDeclaration:
        try:
            return self.modes[name]
        except KeyError:
            raise KeyError(
                f"{self.product} declares no mode {name!r}; it declares "
                f"{list(self.modes)}."
            ) from None


@dataclass(frozen=True)
class TargetSetDeclarations:
    """Every product's declared target sets for one country."""

    country: str
    level_rule: LevelRule
    products: Mapping[str, ProductDeclaration]

    def product(self, name: str) -> ProductDeclaration:
        try:
            return self.products[name]
        except KeyError:
            raise KeyError(
                f"{self.country} declares no product {name!r}; it declares "
                f"{list(self.products)}."
            ) from None

    def declaration(self, product: str, mode: str) -> TargetSetDeclaration:
        return self.product(product).mode(mode)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _fail(where: str, message: str) -> TargetSetDeclarationError:
    return TargetSetDeclarationError(f"{where}: {message}")


def _require_keys(
    where: str,
    raw: object,
    allowed: frozenset[str],
    required: Iterable[str],
) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise _fail(where, "must be an object.")
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise _fail(where, f"unknown keys {unknown}.")
    missing = sorted(set(required) - set(raw))
    if missing:
        raise _fail(where, f"missing keys {missing}.")
    return raw


def _text(where: str, value: object) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise _fail(where, "must be a nonempty string without outer spaces.")
    return value


def _items(where: str, value: object, what: str) -> Sequence[Any]:
    """A nonempty list (a list or a tuple, as the spec engine gives it)."""

    if not isinstance(value, list | tuple) or not value:
        raise _fail(where, f"must be a nonempty list of {what}.")
    return value


def _names(where: str, value: object) -> frozenset[str] | None:
    if isinstance(value, str) and value == ANY:
        return None
    if not isinstance(value, list | tuple) or not value:
        raise _fail(where, f"must be {ANY!r} or a nonempty list of names.")
    names = [_text(where, item) for item in value]
    if len(set(names)) != len(names):
        raise _fail(where, "repeats a name.")
    if ANY in names:
        # A list holds literal names: ["*"] would match only a name "*".
        raise _fail(where, f"lists {ANY!r} as a name; give {ANY!r} alone, not a list.")
    return frozenset(names)


def _metadata_tests(where: str, raw: object) -> tuple[MetadataTest, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Mapping):
        raise _fail(where, "must be an object of key tests.")
    tests = []
    for key, test in raw.items():
        _text(f"{where}.{key}", key)
        if not isinstance(test, Mapping) or len(test) != 1:
            raise _fail(f"{where}.{key}", "must hold exactly one test.")
        ((kind, value),) = test.items()
        if kind not in _TEST_KINDS:
            raise _fail(
                f"{where}.{key}",
                f"unknown test {kind!r}; use one of {sorted(_TEST_KINDS)}.",
            )
        if kind == "present" and not isinstance(value, bool):
            raise _fail(f"{where}.{key}", "present takes true or false.")
        if kind == "not_prefix":
            _text(f"{where}.{key}", value)
        if kind in _COMPARING_KINDS and not (
            value is None or isinstance(value, str | int | float | bool)
        ):
            # A list or an object with no member is absent from the spec
            # engine's canonical projection, so no content hash would read
            # the test. The schema of the typed resource refuses it too.
            raise _fail(
                f"{where}.{key}",
                f"{kind} takes one scalar value, not a list or an object.",
            )
        tests.append(MetadataTest(key, kind, value))
    return tuple(tests)


def _clause(where: str, raw: object) -> TargetSetClause:
    clause = _require_keys(
        where, raw, _CLAUSE_KEYS, ("id", "families", "levels", "rationale")
    )
    exclude = clause.get("exclude", [])
    if not isinstance(exclude, list | tuple):
        raise _fail(f"{where}.exclude", "must be a list of predicate names.")
    rule = clause.get("rule")
    levels = _names(f"{where}.levels", clause["levels"])
    left_out = _left_out_levels(
        f"{where}.left_out_levels", clause.get("left_out_levels"), levels
    )
    return TargetSetClause(
        clause_id=_text(f"{where}.id", clause["id"]),
        families=_names(f"{where}.families", clause["families"]),
        levels=levels,
        metadata=_metadata_tests(f"{where}.metadata", clause.get("metadata")),
        exclude=tuple(_text(f"{where}.exclude", name) for name in exclude),
        rule=None if rule is None else _text(f"{where}.rule", rule),
        rationale=_text(f"{where}.rationale", clause["rationale"]),
        left_out_levels=left_out,
    )


def _left_out_levels(
    where: str, raw: object, levels: frozenset[str] | None
) -> Mapping[str, str]:
    """A clause's ``left_out_levels``: each level with its reason."""

    if raw is None:
        return MappingProxyType({})
    if not isinstance(raw, list | tuple) or not raw:
        raise _fail(where, "must be a nonempty list of levels with a rationale.")
    if levels is None:
        raise _fail(
            where,
            'needs a list of levels: with "*" the clause keeps every level, so '
            "it leaves none out.",
        )
    left_out: dict[str, str] = {}
    for index, raw_entry in enumerate(raw):
        at = f"{where}[{index}]"
        entry = _require_keys(at, raw_entry, _LEFT_OUT_LEVEL_KEYS, _LEFT_OUT_LEVEL_KEYS)
        level = _text(f"{at}.level", entry["level"])
        if level in left_out:
            raise _fail(where, f"repeats the level {level!r}.")
        left_out[level] = _text(f"{at}.rationale", entry["rationale"])
    both = sorted(set(left_out) & levels)
    if both:
        raise _fail(where, f"names {both}, which the clause also keeps in levels.")
    return MappingProxyType(left_out)


def _require_rule_levels(
    where: str, named: Iterable[str], level_rule: LevelRule
) -> None:
    """With a closed level rule, a named level must be one of its values."""

    if level_rule.values is None:
        return
    unknown = sorted(set(named) - level_rule.values)
    if unknown:
        raise _fail(
            where,
            f"names {unknown}, which the level rule does not declare; its "
            f"values are {sorted(level_rule.values)}.",
        )


def _level_rule(where: str, top: Mapping[str, Any]) -> LevelRule:
    """The country's level rule."""

    at = f"{where}.level_rule"
    rule = _require_keys(at, top["level_rule"], _LEVEL_RULE_KEYS, _LEVEL_RULE_KEYS)
    keys = tuple(
        _text(f"{at}.keys", key)
        for key in _items(f"{at}.keys", rule["keys"], "metadata keys")
    )
    if len(set(keys)) != len(keys):
        raise _fail(f"{at}.keys", "repeats a key.")
    if rule["conflict"] not in LEVEL_CONFLICTS:
        raise _fail(f"{at}.conflict", f"must be one of {list(LEVEL_CONFLICTS)}.")
    return LevelRule(
        keys=keys,
        values=_names(f"{at}.values", rule["values"]),
        conflict=rule["conflict"],
        rationale=_text(f"{at}.rationale", rule["rationale"]),
    )


def _built(where: str, raw: object) -> BuiltRows:
    built = _require_keys(
        where, raw, _BUILT_KEYS, ("id", "family", "levels", "source", "rationale")
    )
    levels = built["levels"]
    if not isinstance(levels, Mapping) or not levels:
        raise _fail(f"{where}.levels", "must map each option value to a level.")
    option = built.get("option")
    return BuiltRows(
        built_id=_text(f"{where}.id", built["id"]),
        family=_text(f"{where}.family", built["family"]),
        levels=MappingProxyType(
            {
                _text(f"{where}.levels", value): _text(f"{where}.levels", level)
                for value, level in levels.items()
            }
        ),
        option=None if option is None else _text(f"{where}.option", option),
        source=_text(f"{where}.source", built["source"]),
        rationale=_text(f"{where}.rationale", built["rationale"]),
    )


def _mode(
    where: str, raw: object, *, country: str, product: str, level_rule: LevelRule
) -> TargetSetDeclaration:
    mode = _require_keys(where, raw, _MODE_KEYS, ("id", "description", "compiled"))
    compiled = tuple(
        _clause(f"{where}.compiled[{index}]", clause)
        for index, clause in enumerate(
            _items(f"{where}.compiled", mode["compiled"], "clauses")
        )
    )
    built_raw = mode.get("built", [])
    if not isinstance(built_raw, list | tuple):
        raise _fail(f"{where}.built", "must be a list.")
    built = tuple(
        _built(f"{where}.built[{index}]", entry)
        for index, entry in enumerate(built_raw)
    )
    ids = [clause.clause_id for clause in compiled] + [b.built_id for b in built]
    if len(set(ids)) != len(ids):
        raise _fail(where, "repeats a clause or built id.")
    for index, clause in enumerate(compiled):
        at = f"{where}.compiled[{index}]"
        _require_rule_levels(f"{at}.levels", clause.levels or (), level_rule)
        _require_rule_levels(
            f"{at}.left_out_levels", clause.left_out_levels, level_rule
        )
    for index, entry in enumerate(built):
        _require_rule_levels(
            f"{where}.built[{index}].levels", entry.levels.values(), level_rule
        )
    return TargetSetDeclaration(
        country=country,
        product=product,
        mode=_text(f"{where}.id", mode["id"]),
        description=_text(f"{where}.description", mode["description"]),
        level_rule=level_rule,
        compiled=compiled,
        built=built,
    )


def load_target_set_declarations(source: Mapping[str, Any]) -> TargetSetDeclarations:
    """Check one country's declarations and give them as objects.

    ``source`` is the parsed ``target_sets`` resource of the country's spec
    bundle. The spec engine has already read the file strictly and checked
    its form against the schema. This function builds the objects a selection
    uses, and it refuses what the schema cannot state: a repeated product,
    mode, clause or built id, a default mode that is not declared, a level
    that a clause both keeps and leaves out, and, with a closed level rule, a
    clause or built entry that names a level outside the rule's values.
    """

    where = "target sets"
    top = _require_keys(
        where, source, _TOP_KEYS, ("version", "country", "level_rule", "products")
    )
    if type(top["version"]) is not int or top["version"] != DECLARATION_VERSION:
        raise _fail(where, f"version must be {DECLARATION_VERSION}.")
    country = _text(f"{where}.country", top["country"])
    level_rule = _level_rule(where, top)
    products: dict[str, ProductDeclaration] = {}
    for index, product_raw in enumerate(
        _items(f"{where}.products", top["products"], "products")
    ):
        at = f"{where}.products[{index}]"
        product = _require_keys(at, product_raw, _PRODUCT_KEYS, _PRODUCT_KEYS)
        product_id = _text(f"{at}.id", product["id"])
        if product_id in products:
            raise _fail(f"{where}.products", f"repeats the product {product_id!r}.")
        at = f"{where}.products.{product_id}"
        modes: dict[str, TargetSetDeclaration] = {}
        for mode_index, mode_raw in enumerate(
            _items(f"{at}.modes", product["modes"], "modes")
        ):
            mode = _mode(
                f"{at}.modes[{mode_index}]",
                mode_raw,
                country=country,
                product=product_id,
                level_rule=level_rule,
            )
            if mode.mode in modes:
                raise _fail(f"{at}.modes", f"repeats the mode {mode.mode!r}.")
            modes[mode.mode] = mode
        default_mode = _text(f"{at}.default_mode", product["default_mode"])
        if default_mode not in modes:
            raise _fail(
                f"{at}.default_mode", f"{default_mode!r} is not a declared mode."
            )
        products[product_id] = ProductDeclaration(
            product=product_id,
            tool=_text(f"{at}.tool", product["tool"]),
            option=_text(f"{at}.option", product["option"]),
            default_mode=default_mode,
            modes=MappingProxyType(modes),
        )
    return TargetSetDeclarations(
        country=country,
        level_rule=level_rule,
        products=MappingProxyType(products),
    )


# ---------------------------------------------------------------------------
# The level check
# ---------------------------------------------------------------------------


def _declares_level(declaration: TargetSetDeclaration, family: Any, level: str) -> bool:
    """Whether a clause that names ``family`` keeps ``level`` or leaves it out.

    Every clause of the mode counts, also one that a run turned off: the
    declaration states the level, and the run chose not to keep it.
    """

    for clause in declaration.compiled:
        if clause.families is not None and family not in clause.families:
            continue
        if (
            clause.levels is None
            or level in clause.levels
            or level in clause.left_out_levels
        ):
            return True
    return False


def _level_error_lines(groups: Mapping[tuple[str, str], Sequence[str]]) -> str:
    """One line for each (family, detail) group: its count and some names."""

    lines = []
    for (family, detail), names in sorted(groups.items()):
        examples = ", ".join(repr(name) for name in names[:_LEVEL_ERROR_EXAMPLES])
        more = "" if len(names) <= _LEVEL_ERROR_EXAMPLES else ", ..."
        lines.append(
            f"- family {family!r}, {detail}: {len(names)} target(s) ({examples}{more})"
        )
    return "\n".join(lines)


def require_declared_levels(
    level_rule: LevelRule, specs: Iterable[Any], *, what: str = "targets"
) -> None:
    """Refuse every target of ``specs`` whose level ``level_rule`` refuses.

    The check reads all of ``specs`` and raises one error that lists each
    family and problem, with a count and some target names. A country runs it
    at the step that compiles its targets, so that a target at an unknown
    level stops a build before the build spends any compute. An open rule
    (``"values": "*"`` and ``"conflict": "first"``) accepts every target.

    Raises:
        TargetLevelError: If the rule refuses one or more targets.
    """

    refused: dict[tuple[str, str], list[str]] = {}
    for spec in specs:
        problem = level_rule.problem(spec)
        if problem is not None:
            refused.setdefault((str(spec.family), problem), []).append(str(spec.name))
    if not refused:
        return
    declared = "any" if level_rule.values is None else sorted(level_rule.values)
    raise TargetLevelError(
        f"{sum(map(len, refused.values()))} of the {what} have a geography "
        f"level that the level rule does not accept (keys {list(level_rule.keys)}, "
        f"declared levels {declared}):\n"
        + _level_error_lines(refused)
        + "\nDeclare the level in the level rule and in the clauses that keep "
        "or leave out its targets, or correct the targets."
    )


# ---------------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetSetSelection:
    """The selected specs, in order, with each clause's count and rule receipt."""

    declaration: TargetSetDeclaration
    specs: tuple[Any, ...]
    clause_counts: Mapping[str, int]
    rule_receipts: Mapping[str, Any]
    #: The input specs that the active clauses name by family and that none
    #: of those clauses keeps because of its level, counted by (family,
    #: level) and sorted. Empty when no active clause lists levels.
    left_out_by_level: Mapping[tuple[str, str], int]


def select_target_set(
    declaration: TargetSetDeclaration,
    specs: Iterable[Any],
    *,
    clause_ids: Iterable[str] | None = None,
    predicates: Mapping[str, Predicate] | None = None,
    rules: Mapping[str, Rule] | None = None,
) -> TargetSetSelection:
    """Select the declared target set from compiled ``specs``.

    Each compiled clause (only those in ``clause_ids``, when given) keeps the
    specs it accepts, in compile order; a clause with a rule passes them to
    the rule. The selection is the clauses' outputs in declaration order. A
    spec's level is read only when an active clause tests levels, and it is
    read with no check (:meth:`LevelRule.read`):
    :func:`require_declared_levels` is the check of the level rule. The
    selection also counts the specs that the active clauses leave out because
    of their level (``left_out_by_level``), and it refuses a level that no
    clause leaves out on purpose.

    Raises:
        KeyError: If ``clause_ids`` names a clause the declaration lacks.
        TargetLevelError: If the selection leaves a spec out because of its
            level, and no clause of the mode that names the spec's family
            keeps the level or lists it in ``left_out_levels``. The error
            lists every such family and level.
        ValueError: If a clause names a predicate or rule not passed, or if
            two clauses keep the same spec.
    """

    specs = tuple(specs)
    predicates = dict(predicates or {})
    rules = dict(rules or {})
    if clause_ids is None:
        clauses = declaration.compiled
    else:
        wanted = set(clause_ids)
        for clause_id in sorted(wanted):
            declaration.clause(clause_id)
        clauses = tuple(c for c in declaration.compiled if c.clause_id in wanted)
    for clause in clauses:
        missing = [name for name in clause.exclude if name not in predicates]
        if missing:
            raise ValueError(
                f"{declaration.product}/{declaration.mode} clause "
                f"{clause.clause_id!r} excludes by {missing}, which the caller "
                "did not pass."
            )
        if clause.rule is not None and clause.rule not in rules:
            raise ValueError(
                f"{declaration.product}/{declaration.mode} clause "
                f"{clause.clause_id!r} names rule {clause.rule!r}, which the "
                "caller did not pass."
            )
    # A level is read only when a clause tests levels.
    left_out: Counter[tuple[str, str]] = Counter()
    not_on_purpose: dict[tuple[str, str], list[str]] = {}
    if any(clause.levels is not None for clause in clauses):
        # Read with no check: require_declared_levels is the check of the
        # level rule, and the refusal below covers every level of the
        # families that the clauses name.
        levels = [declaration.level_rule.read(spec) for spec in specs]
        for spec, level in zip(specs, levels, strict=True):
            naming = [
                clause
                for clause in clauses
                if clause.families is None or spec.family in clause.families
            ]
            if naming and all(
                clause.levels is not None and level not in clause.levels
                for clause in naming
            ):
                cell = (str(spec.family), level)
                left_out[cell] += 1
                if not _declares_level(declaration, spec.family, level):
                    not_on_purpose.setdefault(cell, []).append(str(spec.name))
    else:
        levels = [UNSPECIFIED_LEVEL] * len(specs)
    if not_on_purpose:
        raise TargetLevelError(
            f"{declaration.product}/{declaration.mode}: "
            f"{sum(map(len, not_on_purpose.values()))} target(s) are at a level "
            "that no clause keeps and no clause leaves out on purpose:\n"
            + _level_error_lines(
                {
                    (family, f"level {level!r}"): names
                    for (family, level), names in not_on_purpose.items()
                }
            )
            + "\nAdd the level to the levels of a clause, or to its "
            "left_out_levels with a rationale."
        )
    kept: list[Any] = []
    counts: dict[str, int] = {}
    receipts: dict[str, Any] = {}
    seen: dict[int, str] = {}
    for clause in clauses:
        picked: Sequence[Any] = [
            spec
            for spec, level in zip(specs, levels, strict=True)
            if clause.accepts(spec, level, predicates)
        ]
        if clause.rule is not None:
            picked, receipts[clause.clause_id] = rules[clause.rule](tuple(picked))
        for spec in picked:
            other = seen.setdefault(id(spec), clause.clause_id)
            if other != clause.clause_id:
                raise ValueError(
                    f"{declaration.product}/{declaration.mode}: clauses {other!r} "
                    f"and {clause.clause_id!r} both keep {spec.name!r}."
                )
        counts[clause.clause_id] = len(picked)
        kept.extend(picked)
    return TargetSetSelection(
        declaration=declaration,
        specs=tuple(kept),
        clause_counts=MappingProxyType(counts),
        rule_receipts=MappingProxyType(receipts),
        left_out_by_level=MappingProxyType(dict(sorted(left_out.items()))),
    )


@dataclass(frozen=True)
class LevelSelection:
    """Selected targets in compile order, and a receipt detached from them."""

    registry: TargetRegistry
    _receipt_json: str

    @property
    def receipt(self) -> dict[str, object]:
        """A fresh receipt; a caller that changes it cannot change its bytes."""
        return json.loads(self._receipt_json)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    def to_bytes(self) -> bytes:
        """The canonical receipt bytes."""
        return self._receipt_json.encode("utf-8")


def _require_level_mode(declaration: TargetSetDeclaration) -> None:
    """Refuse a mode that is not one clause for each level of a closed set."""

    at = f"{declaration.product}/{declaration.mode}"
    rule = declaration.level_rule
    if rule.values is None:
        raise TargetSetDeclarationError(
            f"{at}: selection by level needs a level_rule with a closed set of values."
        )
    for clause in declaration.compiled:
        if (
            clause.families is not None
            or clause.levels != frozenset({clause.clause_id})
            or clause.metadata
            or clause.exclude
            or clause.rule is not None
        ):
            raise TargetSetDeclarationError(
                f"{at}: clause {clause.clause_id!r} is not a level clause (any "
                "family, levels [its own id], and no test, exclusion or rule)."
            )
    if set(declaration.clause_ids) != rule.values:
        raise TargetSetDeclarationError(
            f"{at}: the clauses {sorted(declaration.clause_ids)} are not the "
            f"levels {sorted(rule.values)}."
        )


def select_by_levels(
    registry: TargetRegistry,
    declaration: TargetSetDeclaration,
    levels: Sequence[str] | None = None,
) -> LevelSelection:
    """Keep the targets of the requested levels (all by default), in compile order.

    ``declaration`` is a mode with a closed level set and one clause for each
    level (:func:`_require_level_mode`). Each target's level comes from the
    declared rule, which refuses a target it cannot place. The kept targets
    are the ones the requested clauses keep (:func:`select_target_set`), in
    the registry's order. The receipt lists every target with its level and
    whether it was kept.

    Raises:
        TypeError: If ``registry`` is not a :class:`TargetRegistry`.
        TargetSetDeclarationError: If ``declaration`` is not a level mode.
        ValueError: If ``levels`` is empty, repeats a level or names one with
            outer spaces; if a requested level has no target; if a target's
            level cannot be read; or if nothing is kept.
    """

    if not isinstance(registry, TargetRegistry):
        raise TypeError("Target selection requires TargetRegistry.")
    _require_level_mode(declaration)
    requested = None
    if levels is not None:
        if isinstance(levels, str | bytes):
            raise ValueError("geography_levels must be a nonempty sequence of levels.")
        requested = tuple(levels)
        if not requested or any(
            not isinstance(level, str) or not level or level != level.strip()
            for level in requested
        ):
            raise ValueError("geography_levels must contain nonempty literal names.")
        if len(set(requested)) != len(requested):
            raise ValueError("geography_levels must not repeat levels.")
        requested = tuple(sorted(requested))
    resolved = [declaration.level_of(spec) for spec in registry.specs]
    if requested is not None and (unknown := set(requested) - set(resolved)):
        raise ValueError(
            f"Target selector contains unknown geography levels {sorted(unknown)}."
        )
    kept = {
        id(spec)
        for spec in select_target_set(
            declaration, registry.specs, clause_ids=requested
        ).specs
    }
    selected = registry.select(predicate=lambda spec: id(spec) in kept)
    if not selected.specs:
        raise ValueError("Target selection requires a nonempty selected problem.")
    included, excluded = [], []
    for spec, level in zip(registry.specs, resolved, strict=True):
        row = {
            "name": spec.name,
            "period": spec.period,
            "geography_level": level,
            "family": spec.family,
            "source": spec.source,
        }
        if id(spec) in kept:
            reason = "all_geographies" if requested is None else "geography_selected"
            included.append({**row, "reason": reason})
        else:
            excluded.append({**row, "reason": "geography_not_selected"})
    receipt = {
        "schema": SELECTION_RECEIPT_SCHEMA,
        "source_registry_version": registry.version,
        "selected_registry_version": selected.version,
        "selector": {"geography_levels": requested, "explicit": requested is not None},
        "included": included,
        "excluded": excluded,
    }
    return LevelSelection(
        selected,
        json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False),
    )


def clause_predicate(
    declaration: TargetSetDeclaration,
    clause_id: str,
    *,
    predicates: Mapping[str, Predicate] | None = None,
    test_family: bool = True,
) -> Predicate:
    """One compiled clause as a spec predicate; its rule is not applied.

    With ``test_family=False`` the predicate skips the family test, for a
    caller that has already selected the family. The predicate reads a level
    with no check, so it answers for every spec: a spec with no level, or at
    a level that the clause does not list, is not accepted.
    """

    clause = declaration.clause(clause_id)
    predicates = dict(predicates or {})
    missing = [name for name in clause.exclude if name not in predicates]
    if missing:
        raise ValueError(
            f"{declaration.product}/{declaration.mode} clause {clause_id!r} "
            f"excludes by {missing}, which the caller did not pass."
        )

    def accepted(spec: Any) -> bool:
        level = declaration.level_rule.read(spec)
        if test_family:
            return clause.accepts(spec, level, predicates)
        return clause.accepts_level_and_metadata(spec, level, predicates)

    return accepted


def target_set_census(
    specs: Iterable[Any], level_rule: LevelRule
) -> dict[tuple[str, str], int]:
    """Spec counts by (family, level), sorted; the rule gives each level."""

    census = Counter((str(spec.family), level_rule.level_of(spec)) for spec in specs)
    return dict(sorted(census.items()))


def undeclared_cells(
    declaration: TargetSetDeclaration, specs: Iterable[Any]
) -> dict[tuple[str, str], int]:
    """(family, level) cells of ``specs`` that no clause or built entry declares.

    Metadata tests, exclusions and rules are not applied: a cell is declared
    when some compiled clause names its family and level (or any), or some
    built entry gives its family that level.
    """

    def declared(family: str, level: str) -> bool:
        for clause in declaration.compiled:
            if (clause.families is None or family in clause.families) and (
                clause.levels is None or level in clause.levels
            ):
                return True
        return any(
            built.family == family and level in built.levels.values()
            for built in declaration.built
        )

    census = target_set_census(specs, declaration.level_rule)
    return {cell: n for cell, n in census.items() if not declared(*cell)}

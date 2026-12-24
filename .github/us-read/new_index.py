"""Import-free PolicyEngine-US source inventory and static-value IR.

This private module owns the single AST inventory used by both metadata and
consumer queries.  It deliberately does not import :mod:`policyengine_us`:
ordinary variable classes and their static reference surfaces are read from
the installed wheel's source tree.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import sys
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from types import MappingProxyType

from microcosm.frame.adapters._policyengine_us_helper_reviews import (
    POLICYENGINE_US_HELPER_REVIEWS,
    HelperReview,
)
from microcosm.frame.schema import VariableMetadata

_ENTITY_KEY_BY_SOURCE_NAME: dict[str, str] = {
    "Person": "person",
    "Household": "household",
    "TaxUnit": "tax_unit",
    "SPMUnit": "spm_unit",
    "Family": "family",
    "MaritalUnit": "marital_unit",
}
_DTYPE_KIND_BY_SOURCE_NAME: dict[str, str] = {
    "float": "float",
    "int": "int",
    "bool": "bool",
    "str": "str",
}
_PERIOD_BY_SOURCE_NAME: dict[str, str] = {
    "YEAR": "year",
    "MONTH": "month",
    "ETERNITY": "point",
    "DAY": "point",
}
# Unit constants a variable class may name: ``policyengine_us.tools.general``
# defines both, and ``policyengine_us.model_api`` star-imports them. Any other
# unit must be a string literal.
_UNIT_BY_SOURCE_NAME: dict[str, str] = {
    "USD": "currency-USD",
    "PERCENT": "/1",
}


@dataclass(frozen=True, order=True)
class ConsumerReceipt:
    """One statically authenticated PolicyEngine-US variable reference site."""

    consumer: str
    path: str
    line: int
    kind: str
    # Exact entity object on which the variable is requested or aggregated.
    # Empty only when the static reference site exposes no resolvable entity
    # receiver; class-level ``adds`` use the owning variable's entity.
    receiver_entity: str = ""
    # Enclosing group aggregation when it differs from the direct receiver.
    # For ``spm_unit.any(person(...))``, for example, these fields are
    # ``person`` and ``spm_unit`` respectively.
    aggregation_entity: str = ""


def _keeps_hash(cls: type) -> type:
    """Compute each value's hash once.

    The index hashes whole environments at every statement, and a local
    function's value holds those of the functions it captures. Hashed afresh
    each time, one long formula took minutes. The kept hash is no field, so
    equality and ``replace`` ignore it. It holds for this process only, so
    these values must not be pickled.
    """

    compute = cls.__hash__

    def kept_hash(self) -> int:
        kept = self.__dict__
        value = kept.get("_kept_hash")
        if value is None:
            value = kept["_kept_hash"] = compute(self)
        return value

    cls.__hash__ = kept_hash
    return cls


@_keeps_hash
@dataclass(frozen=True)
class _StringValue:
    """One exact string, retaining how the string was obtained."""

    value: str
    parameter_backed: bool = False
    constructed: bool = False


@dataclass(frozen=True, order=True)
class _FunctionID:
    module_name: str
    function_name: str


@_keeps_hash
@dataclass(frozen=True)
class _SequenceValue:
    """An exact finite sequence (also used for finite set domains)."""

    items: tuple[_ExactValue, ...]
    set_like: bool = False
    #: True when this value represents some subset of ``items`` (from
    #: sound widening across conditional loop appends / flow joins).
    subset: bool = False


@_keeps_hash
@dataclass(frozen=True)
class _MapValue:
    """An exact finite string-keyed mapping."""

    items: tuple[tuple[str, _ExactValue], ...]


@_keeps_hash
@dataclass(frozen=True)
class _KeyedValue:
    """A ``Counter`` or ``defaultdict`` a function fills: the keys it may hold.

    ``by_key[(name, n)].add(month)`` followed by ``for (name, _), months in
    by_key.items()`` reads each name.  What is stored under a key stays opaque.
    """

    keys: tuple[_ExactValue, ...] = ()


@_keeps_hash
@dataclass(frozen=True)
class _ParameterPathValue:
    """A parameter path that is materialized only when its values are read."""

    parts: tuple[str, ...]


@_keeps_hash
@dataclass(frozen=True)
class _AlternativeValue:
    """Finite exact alternatives from an unresolved but bounded branch."""

    values: tuple[_ExactValue, ...]


@_keeps_hash
@dataclass(frozen=True)
class _BoolValue:
    value: bool


@_keeps_hash
@dataclass(frozen=True)
class _IntValue:
    value: int
    source: _SequenceValue | None = None


@_keeps_hash
@dataclass(frozen=True)
class _EntityValue:
    """A symbolic PolicyEngine population/entity object."""

    name: str


@_keeps_hash
@dataclass(frozen=True)
class _OpaqueValue:
    """A known non-string value whose internals are irrelevant to the index."""

    label: str = "opaque"


@_keeps_hash
@dataclass(frozen=True)
class _UnknownValue:
    """A monotone unknown: operations must preserve, never erase, its origin."""

    origins: tuple[str, ...]


@_keeps_hash
@dataclass(frozen=True)
class _VariableClassValue:
    """A variable class fetched by name from the tax-benefit system.

    ``simulation.tax_benefit_system.get_variable("name")`` or
    ``tax_unit.entity.get_variable("name")``: its static ``adds`` and
    ``subtracts`` lists are read from that class's body, so a formula that
    sums another variable's components names them exactly, and its
    ``entity`` is the class's declared entity.
    """

    name: str


@_keeps_hash
@dataclass(frozen=True)
class _VariableEntityValue:
    """The entity a variable class declares (``.entity.is_person``, ``.key``)."""

    key: str


@_keeps_hash
@dataclass(frozen=True)
class _LocalFunctionValue:
    """A function defined inside the function being interpreted.

    A call to it is interpreted in place, in the caller's scope (Python
    closures read enclosing names when called), so what it reads belongs to
    the enclosing consumer.  A local function passed to another function and
    called there still reads its own scope's names: ``closure`` keeps their
    values where it was defined, in the consumer ``defined_in``.
    """

    node: ast.FunctionDef | ast.AsyncFunctionDef
    closure: tuple[tuple[str, _ExactValue], ...] = ()
    defined_in: str = ""


@cache
def _local_function(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    closure: tuple[tuple[str, _ExactValue], ...] = (),
    defined_in: str = "",
) -> _LocalFunctionValue:
    """The one value of a local function with these captured values.

    Equal local functions are then the same object, so comparing two doesn't
    walk through every function they capture. Emptied as ``_names_read`` is.
    """

    return _LocalFunctionValue(node, closure=closure, defined_in=defined_in)


@cache
def _names_read(node: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[str, ...]:
    """The names ``node`` reads and does not take as parameters, sorted.

    The index asks for them at every call of a local function.
    ``_index_policyengine_us_sources`` empties this cache, which holds the
    parsed source, when it is done.
    """

    own = set(_bound_parameters(node))
    return tuple(
        sorted(
            {
                item.id
                for item in ast.walk(node)
                if isinstance(item, ast.Name)
                and isinstance(item.ctx, ast.Load)
                and item.id not in own
            }
        )
    )


def _closure_bindings(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    env: Mapping[str, _ExactValue],
) -> tuple[tuple[str, _ExactValue], ...]:
    """The defining scope's values of the names ``node`` reads and does not bind."""

    return tuple((name, env[name]) for name in _names_read(node) if name in env)


@_keeps_hash
@dataclass(frozen=True)
class _PackageHelperValue:
    """A PolicyEngine-US package helper imported inside a function."""

    identifier: _FunctionID


@_keeps_hash
@dataclass(frozen=True)
class _SourceFunctionValue:
    """A formula-module function imported inside a function."""

    identifier: _FunctionID


_ExactValue = (
    _StringValue
    | _SequenceValue
    | _MapValue
    | _KeyedValue
    | _ParameterPathValue
    | _AlternativeValue
    | _BoolValue
    | _IntValue
    | _EntityValue
    | _OpaqueValue
    | _UnknownValue
    | _LocalFunctionValue
    | _VariableClassValue
    | _VariableEntityValue
    | _PackageHelperValue
    | _SourceFunctionValue
)


def _unknown(*origins: str) -> _UnknownValue:
    return _UnknownValue(tuple(dict.fromkeys(origins)))


#: ``None`` as the evaluator spells a ``None`` constant. It is opaque, so it
#: still fails closed at a sink; ``is None`` tests and one-argument
#: ``dict.get`` misses resolve against it exactly.
_NONE_VALUE = _OpaqueValue("None")
#: Canonical opaque value for arrays, arithmetic results, and other runtime
#: values whose labels carry no static-index meaning.
_GENERIC_OPAQUE = _OpaqueValue("opaque")
_SPECIAL_OPAQUE_LABELS = frozenset(
    {
        "None",
        "get_holder",
        "variable-registry",
        "attribute:tax_benefit_system",
        "entity-attribute:entity",
        "period",
        "parameters",
    }
)


def _is_special_opaque(value: _ExactValue) -> bool:
    return isinstance(value, _OpaqueValue) and (
        value.label in _SPECIAL_OPAQUE_LABELS
        or value.label.startswith(("imported:", "imported-module:"))
    )


def _contains_unknown(value: _ExactValue) -> bool:
    """Return whether an exact value contains any unresolved component."""

    if isinstance(value, _UnknownValue):
        return True
    if isinstance(value, _SequenceValue):
        return any(_contains_unknown(item) for item in value.items)
    if isinstance(value, _MapValue):
        return any(_contains_unknown(item) for _key, item in value.items)
    if isinstance(value, _AlternativeValue):
        return any(_contains_unknown(item) for item in value.values)
    return False


@dataclass(frozen=True)
class _SourceVariableDefinition:
    metadata: VariableMetadata
    always_computed: bool
    formula_starts: tuple[tuple[int, int, int], ...]
    # The class body's static ``unit`` value, or None when it declares none.
    # The audited generated-variable snapshot records no unit, so its
    # definitions carry None as well.
    unit: str | None = None

    @property
    def formula_owned(self) -> bool:
        return self.always_computed or bool(self.formula_starts)

    def computed_at(self, period: int | str) -> bool:
        if self.always_computed:
            return True
        at = _period_start(period)
        return any(start <= at for start in self.formula_starts)


@dataclass(frozen=True)
class _PolicyEngineUSSourceIndex:
    definitions: Mapping[str, _SourceVariableDefinition]
    #: Each variable's reference sites. A read inside a module-level helper
    #: function in ``variables/`` is recorded under the helper's name, which
    #: no variable's dependency graph follows.
    consumers: Mapping[str, tuple[ConsumerReceipt, ...]]
    #: Qualified names of the package helpers the formulas call, each
    #: answered from its review.
    reviewed_helpers: tuple[str, ...] = ()
    #: The same helper reads, recorded again under each variable whose
    #: formula reaches the helper call, directly or through other helpers.
    helper_consumers: Mapping[str, tuple[ConsumerReceipt, ...]] = field(
        default_factory=lambda: MappingProxyType({})
    )


@dataclass(frozen=True)
class _ImportBinding:
    source_module: str
    source_name: str
    bound_name: str


@dataclass(frozen=True)
class _ModuleImportBinding:
    source_module: str
    bound_path: tuple[str, ...]


@dataclass(frozen=True)
class _ModuleIR:
    """One parsed source module and its module-scoped static surfaces."""

    source_path: Path
    display_path: str
    module_name: str
    is_package: bool
    tree: ast.Module
    module_imports: tuple[_ModuleImportBinding, ...]
    imports: tuple[_ImportBinding, ...]
    star_imports: tuple[str, ...]
    classes: tuple[ast.ClassDef, ...]
    functions: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]


class _ParameterListResolver:
    """Read all historical list-valued parameter instants without engine import."""

    def __init__(self, parameters_root: Path) -> None:
        self._root = parameters_root
        self._cache: dict[tuple[str, ...], _ExactValue] = {}

    def resolve(
        self,
        path: tuple[str, ...],
        *,
        source_path: Path,
        line: int,
        consumer: str,
    ) -> _ExactValue:
        cached = self._cache.get(path)
        if cached is not None:
            return cached
        parameter_path = self._root.joinpath(*path).with_suffix(".yaml")
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "PolicyEngine parameter-backed consumer indexing requires "
                "PyYAML from the PolicyEngine-US installation."
            ) from exc
        try:
            # BaseLoader preserves the valid PolicyEngine instant ``0000-01-01``
            # as text instead of trying to construct an invalid datetime.date.
            data = yaml.load(parameter_path.read_text(), Loader=yaml.BaseLoader)
        except (OSError, yaml.YAMLError) as exc:
            unresolved = _unknown(
                f"parameter:{'.'.join(path)}:{source_path}:{line}:{exc}"
            )
            self._cache[path] = unresolved
            return unresolved
        if not isinstance(data, Mapping):
            opaque = _OpaqueValue(f"parameter:{'.'.join(path)}")
            self._cache[path] = opaque
            return opaque
        history = data.get("values", data)
        if not isinstance(history, Mapping):
            opaque = _OpaqueValue(f"parameter:{'.'.join(path)}")
            self._cache[path] = opaque
            return opaque

        alternatives: list[_SequenceValue] = []
        for _instant, raw_value in history.items():
            if raw_value == "expected":
                continue
            value = raw_value
            if isinstance(value, Mapping):
                if value.get("expected"):
                    continue
                if "value" in value:
                    value = value["value"]
            if value is None:
                continue
            if not isinstance(value, list) or not all(
                isinstance(item, str) for item in value
            ):
                opaque = _OpaqueValue(f"parameter:{'.'.join(path)}")
                self._cache[path] = opaque
                return opaque
            alternatives.append(
                _SequenceValue(
                    tuple(_StringValue(item, parameter_backed=True) for item in value)
                )
            )
        unique = tuple(dict.fromkeys(alternatives))
        if not unique:
            resolved: _ExactValue = _SequenceValue(())
        elif len(unique) == 1:
            resolved = unique[0]
        else:
            resolved = _AlternativeValue(unique)
        self._cache[path] = resolved
        return resolved

    def children(self, path: tuple[str, ...]) -> _ExactValue:
        """Each child of the directory parameter node ``path``, as alternatives.

        ``getattr(node, name)`` with a name the index cannot read is one of
        the node's children. A node that is not a directory of parameter
        files stays unknown.
        """

        directory = self._root.joinpath(*path)
        if not directory.is_dir():
            return _unknown(f"parameter-children:{'.'.join(path)}")
        names = sorted(
            {child.stem for child in directory.glob("*.yaml") if child.stem != "index"}
            | {
                child.name
                for child in directory.iterdir()
                if child.is_dir() and not child.name.startswith(("_", "."))
            }
        )
        if not names:
            return _unknown(f"parameter-children:{'.'.join(path)}")
        return _make_alternative(
            tuple(_ParameterPathValue((*path, name)) for name in names)
        )

    def child_names(self, path: tuple[str, ...]) -> _SequenceValue | None:
        """The names a loop over the directory parameter node ``path`` visits.

        ``for group in p.sources: for name in p.sources[group]``. A path that
        names a parameter file, or no parameter directory, gives None.
        """

        if not path or self._root.joinpath(*path).with_suffix(".yaml").exists():
            return None
        children = _alternatives(self.children(path))
        names = tuple(
            _StringValue(child.parts[-1], parameter_backed=True)
            for child in children
            if isinstance(child, _ParameterPathValue)
        )
        return _SequenceValue(names) if len(names) == len(children) else None


def _source_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _attribute_path(node: ast.expr) -> tuple[str, ...] | None:
    if isinstance(node, ast.Name):
        return (node.id,)
    if isinstance(node, ast.Attribute):
        base = _attribute_path(node.value)
        if base is not None:
            return (*base, node.attr)
    return None


def _assigned_name(statement: ast.stmt) -> tuple[str, ast.expr] | None:
    if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
        target = statement.targets[0]
        if isinstance(target, ast.Name):
            return target.id, statement.value
    if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
        if statement.value is not None:
            return statement.target.id, statement.value
    return None


def _is_nonempty_source_value(node: ast.expr) -> bool:
    if isinstance(node, ast.Constant):
        return node.value is not None
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return bool(node.elts)
    if isinstance(node, ast.Dict):
        return bool(node.keys)
    return True


def _formula_start(name: str) -> tuple[int, int, int] | None:
    if not name.startswith("formula_"):
        return None
    parts = name.removeprefix("formula_").split("_")
    if not 1 <= len(parts) <= 3 or not all(part.isdigit() for part in parts):
        raise RuntimeError(f"Unsupported PolicyEngine formula name {name!r}.")
    year, *rest = (int(part) for part in parts)
    month = rest[0] if rest else 1
    day = rest[1] if len(rest) == 2 else 1
    if not (1 <= month <= 12 and 1 <= day <= 31):
        raise RuntimeError(f"Unsupported PolicyEngine formula date {name!r}.")
    return year, month, day


def _period_start(period: int | str) -> tuple[int, int, int]:
    parts = str(period).split("-", 2)
    if not parts[0].isdigit():
        raise ValueError(f"PolicyEngine period must begin with a year, got {period!r}.")
    year = int(parts[0])
    month = int(parts[1]) if len(parts) > 1 else 1
    day = int(parts[2]) if len(parts) > 2 else 1
    return year, month, day


def _variable_definition(
    node: ast.ClassDef,
    *,
    source_path: Path,
) -> _SourceVariableDefinition:
    assignments = dict(
        assigned
        for statement in node.body
        if (assigned := _assigned_name(statement)) is not None
    )
    required = ("entity", "value_type", "definition_period")
    missing = [name for name in required if name not in assignments]
    if missing:
        raise RuntimeError(
            f"PolicyEngine variable {node.name!r} in {source_path} has no static "
            f"assignment(s) for {missing}."
        )
    entity_name = _source_name(assignments["entity"])
    value_type_name = _source_name(assignments["value_type"])
    period_name = _source_name(assignments["definition_period"])
    if entity_name not in _ENTITY_KEY_BY_SOURCE_NAME:
        raise RuntimeError(
            f"PolicyEngine variable {node.name!r} in {source_path} has unsupported "
            f"entity metadata {entity_name!r}."
        )
    if value_type_name is None:
        raise RuntimeError(
            f"PolicyEngine variable {node.name!r} in {source_path} has dynamic "
            "value_type metadata."
        )
    if period_name not in _PERIOD_BY_SOURCE_NAME:
        raise RuntimeError(
            f"PolicyEngine variable {node.name!r} in {source_path} has unsupported "
            f"definition_period metadata {period_name!r}."
        )
    unit = None
    if "unit" in assignments:
        unit_value = assignments["unit"]
        if isinstance(unit_value, ast.Constant) and (
            unit_value.value is None or isinstance(unit_value.value, str)
        ):
            unit = unit_value.value
        elif isinstance(unit_value, ast.Name) and unit_value.id in _UNIT_BY_SOURCE_NAME:
            unit = _UNIT_BY_SOURCE_NAME[unit_value.id]
        else:
            raise RuntimeError(
                f"PolicyEngine variable {node.name!r} in {source_path} has "
                f"unsupported unit metadata {ast.unparse(unit_value)!r}."
            )

    always_computed = False
    formula_starts: list[tuple[int, int, int]] = []
    for statement in node.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if statement.name == "formula":
                always_computed = True
            elif statement.name.startswith("formula_"):
                start = _formula_start(statement.name)
                if start is not None:
                    formula_starts.append(start)
            continue
        assigned = _assigned_name(statement)
        if assigned is None:
            continue
        name, value = assigned
        if name in {"formula", "formulas", "adds", "subtracts"}:
            always_computed |= _is_nonempty_source_value(value)

    return _SourceVariableDefinition(
        metadata=VariableMetadata(
            name=node.name,
            entity=_ENTITY_KEY_BY_SOURCE_NAME[entity_name],
            dtype=_DTYPE_KIND_BY_SOURCE_NAME.get(value_type_name, "str"),
            period=_PERIOD_BY_SOURCE_NAME[period_name],
        ),
        always_computed=always_computed,
        formula_starts=tuple(sorted(formula_starts)),
        unit=unit,
    )


def _is_policyengine_variable(node: ast.ClassDef) -> bool:
    return any(_source_name(base) == "Variable" for base in node.bases)


def _resolve_import_module(
    module_name: str,
    statement: ast.ImportFrom,
    *,
    is_package: bool,
) -> str | None:
    if statement.level == 0:
        return statement.module
    package = module_name.split(".") if is_package else module_name.split(".")[:-1]
    keep = len(package) - statement.level + 1
    if keep < 0:
        return None
    prefix = package[:keep]
    if statement.module:
        prefix.extend(statement.module.split("."))
    return ".".join(prefix)


def _module_ir(
    source_path: Path,
    *,
    root: Path,
    package: str,
    display_prefix: str,
) -> _ModuleIR:
    """Parse one source module below ``root``, named inside ``package``."""

    try:
        tree = ast.parse(source_path.read_text(), filename=str(source_path))
    except (OSError, SyntaxError) as exc:
        raise RuntimeError(
            f"Could not index PolicyEngine-US source {source_path}."
        ) from exc
    relative_path = source_path.relative_to(root).as_posix()
    is_package = relative_path.endswith("/__init__.py") or relative_path == (
        "__init__.py"
    )
    relative_module = relative_path.removesuffix(".py")
    if relative_module == "__init__":
        relative_module = ""
    elif relative_module.endswith("/__init__"):
        relative_module = relative_module.removesuffix("/__init__")
    relative_module = relative_module.replace("/", ".")
    module_name = package
    if relative_module:
        module_name += f".{relative_module}"
    module_imports: list[_ModuleImportBinding] = []
    imports: list[_ImportBinding] = []
    star_imports: list[str] = []
    for statement in tree.body:
        if isinstance(statement, ast.Import):
            for alias in statement.names:
                bound_path = (
                    (alias.asname,)
                    if alias.asname is not None
                    else tuple(alias.name.split("."))
                )
                module_imports.append(
                    _ModuleImportBinding(
                        source_module=alias.name,
                        bound_path=bound_path,
                    )
                )
            continue
        if not isinstance(statement, ast.ImportFrom):
            continue
        source_module = _resolve_import_module(
            module_name,
            statement,
            is_package=is_package,
        )
        if source_module is None:
            continue
        for alias in statement.names:
            if alias.name == "*":
                star_imports.append(source_module)
            else:
                module_imports.append(
                    _ModuleImportBinding(
                        source_module=f"{source_module}.{alias.name}",
                        bound_path=(alias.asname or alias.name,),
                    )
                )
                imports.append(
                    _ImportBinding(
                        source_module=source_module,
                        source_name=alias.name,
                        bound_name=alias.asname or alias.name,
                    )
                )
    return _ModuleIR(
        source_path=source_path,
        display_path=f"{display_prefix}{relative_path}",
        module_name=module_name,
        is_package=is_package,
        tree=tree,
        module_imports=tuple(module_imports),
        imports=tuple(imports),
        star_imports=tuple(star_imports),
        classes=tuple(node for node in tree.body if isinstance(node, ast.ClassDef)),
        functions=tuple(
            node
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ),
    )


def _inventory_modules(variables_root: Path) -> dict[str, _ModuleIR]:
    modules: dict[str, _ModuleIR] = {}
    for source_path in sorted(variables_root.rglob("*.py")):
        module = _module_ir(
            source_path,
            root=variables_root,
            package="policyengine_us.variables",
            display_prefix="variables/",
        )
        modules[module.module_name] = module
    return modules


def _is_helper_module_name(name: str) -> bool:
    return (name == "policyengine_us" or name.startswith("policyengine_us.")) and not (
        name == "policyengine_us.variables"
        or name.startswith("policyengine_us.variables.")
    )


def _helper_module_path(package_root: Path, module_name: str) -> Path | None:
    parts = module_name.split(".")[1:]
    candidates = (
        (package_root.joinpath(*parts).with_suffix(".py"),) if parts else ()
    ) + (package_root.joinpath(*parts, "__init__.py"),)
    return next((path for path in candidates if path.is_file()), None)


def _function_imports(module: _ModuleIR) -> tuple[tuple[str, str], ...]:
    """``(module, name)`` pairs that imports inside the module's functions bind.

    A helper may import inside its body (to avoid an import cycle). The
    module's own top-level imports are in ``imports`` and ``module_imports``.
    """

    top_level = {id(statement) for statement in module.tree.body}
    found: list[tuple[str, str]] = []
    for node in ast.walk(module.tree):
        if id(node) in top_level:
            continue
        if isinstance(node, ast.ImportFrom):
            source_module = _resolve_import_module(
                module.module_name, node, is_package=module.is_package
            )
            if source_module is None:
                continue
            found.extend(
                (source_module, alias.name) for alias in node.names if alias.name != "*"
            )
        elif isinstance(node, ast.Import):
            found.extend((alias.name, "") for alias in node.names)
    return tuple(found)


def _imported_module_names(module: _ModuleIR) -> set[str]:
    names = set(module.star_imports)
    names.update(binding.source_module for binding in module.imports)
    # ``import a.b`` and ``from a import b`` may each name a submodule.
    names.update(binding.source_module for binding in module.module_imports)
    for source_module, name in _function_imports(module):
        names.add(source_module)
        if name:
            names.add(f"{source_module}.{name}")
    return names


def _inventory_helper_modules(
    package_root: Path,
    modules: Mapping[str, _ModuleIR],
) -> dict[str, _ModuleIR]:
    """Package modules outside ``variables/`` that formula modules import.

    Formulas reach PolicyEngine-US helpers (``model_api``, ``tools.general``,
    the HUD parameter loaders) through star and explicit imports, possibly
    through further package modules.  This follows those imports from every
    formula module, transitively.  The modules are inventoried to bind helper
    names and to digest helper code; their functions are never interpreted.
    """

    helper_modules: dict[str, _ModuleIR] = {}
    pending = sorted(
        {name for module in modules.values() for name in _imported_module_names(module)}
    )
    while pending:
        name = pending.pop()
        if (
            name in helper_modules
            or name in modules
            or not _is_helper_module_name(name)
        ):
            continue
        path = _helper_module_path(package_root, name)
        if path is None:
            continue
        module = _module_ir(
            path,
            root=package_root,
            package="policyengine_us",
            display_prefix="",
        )
        helper_modules[module.module_name] = module
        pending.extend(sorted(_imported_module_names(module)))
    return helper_modules


def _is_none(left: _ExactValue, right: _ExactValue) -> bool | None:
    """``left is right`` when one side is None and the other is decidable."""

    exact = (
        _StringValue,
        _SequenceValue,
        _MapValue,
        _BoolValue,
        _IntValue,
        _VariableClassValue,
    )
    for value, other in ((left, right), (right, left)):
        if value == _NONE_VALUE:
            if other == _NONE_VALUE:
                return True
            if isinstance(other, exact):
                return False
    return None


def _sequence_display(
    node: ast.List | ast.Tuple | ast.Set,
    evaluate: Callable[[ast.expr], _ExactValue],
    materialize: Callable[[_ExactValue], _ExactValue] | None = None,
) -> _ExactValue:
    """Evaluate a list, tuple or set display, splicing ``*name`` items.

    A starred item contributes its items only when it evaluates to exact
    sequences (policyengine-us 2.60 writes ``["adjusted_gross_income",
    *TAX_UNIT_ADDITIONS]`` and ``["ssi_earned_income", *ssi_sources.unearned]``);
    ``materialize`` resolves a parameter list first. A starred value with
    several exact alternatives gives one display per alternative; anything
    else leaves the display unknown.
    """
    displays: list[list[_ExactValue]] = [[]]
    subset = False
    for element in node.elts:
        if isinstance(element, ast.Starred):
            spliced = evaluate(element.value)
            if materialize is not None:
                spliced = materialize(spliced)
            alternatives = _alternatives(spliced)
            if _contains_unknown(spliced) or not all(
                isinstance(value, _SequenceValue) for value in alternatives
            ):
                return _unknown(f"starred:{node.lineno}")
            subset = subset or any(
                isinstance(value, _SequenceValue) and value.subset
                for value in alternatives
            )
            displays = [
                [*display, *value.items]
                for display in displays
                for value in alternatives
                if isinstance(value, _SequenceValue)
            ]
            if len(displays) > _STATE_CAP:
                return _unknown(f"starred-cap:{node.lineno}")
        else:
            item = evaluate(element)
            for display in displays:
                display.append(item)
    set_like = isinstance(node, ast.Set)
    return _make_alternative(
        tuple(
            _SequenceValue(tuple(display), set_like=set_like, subset=subset)
            for display in displays
        )
    )


def _eval_module_value(
    node: ast.expr,
    env: Mapping[str, _ExactValue],
) -> _ExactValue:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return _StringValue(node.value)
        if isinstance(node.value, bool):
            return _BoolValue(node.value)
        return _OpaqueValue(repr(node.value))
    if isinstance(node, ast.Name):
        return env.get(node.id, _unknown(f"name:{node.id}"))
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return _sequence_display(node, lambda item: _eval_module_value(item, env))
    if isinstance(node, ast.Dict):
        items: list[tuple[str, _ExactValue]] = []
        for key_node, value_node in zip(node.keys, node.values, strict=True):
            if key_node is None:
                return _unknown(f"dict-unpack:{node.lineno}")
            key = _eval_module_value(key_node, env)
            if not isinstance(key, _StringValue):
                return _unknown(f"dict-key:{node.lineno}")
            items.append((key.value, _eval_module_value(value_node, env)))
        return _MapValue(tuple(items))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_module_value(node.left, env)
        right = _eval_module_value(node.right, env)
        if _contains_unknown(left) or _contains_unknown(right):
            return _unknown(f"add:{node.lineno}")
        if isinstance(left, _StringValue) and isinstance(right, _StringValue):
            return _StringValue(
                left.value + right.value,
                parameter_backed=(left.parameter_backed or right.parameter_backed),
                constructed=True,
            )
        if isinstance(left, _SequenceValue) and isinstance(right, _SequenceValue):
            return _SequenceValue(left.items + right.items)
        return _unknown(f"add:{node.lineno}")
    if isinstance(node, ast.Call):
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "split"
            and not node.args
        ):
            base = _eval_module_value(node.func.value, env)
            if isinstance(base, _StringValue):
                return _SequenceValue(
                    tuple(_StringValue(part) for part in base.value.split())
                )
        return _unknown(f"call:{node.lineno}")
    return _unknown(f"{type(node).__name__}:{getattr(node, 'lineno', 0)}")


def _module_environments(
    modules: Mapping[str, _ModuleIR],
    resolver: _ParameterListResolver,
) -> dict[str, Mapping[str, _ExactValue]]:
    """Resolve explicit source imports without sharing bare names across modules."""

    environments: dict[str, Mapping[str, _ExactValue]] = {
        name: MappingProxyType({}) for name in modules
    }
    evaluator = _ExactEvaluator()
    for _ in range(len(modules) + 1):
        changed = False
        for module_name in sorted(modules):
            module = modules[module_name]
            env: dict[str, _ExactValue] = {}
            for source_module in module.star_imports:
                if source_module in modules:
                    source_env = environments[source_module]
                    exported = source_env.get("__all__")
                    if isinstance(exported, _SequenceValue) and all(
                        isinstance(item, _StringValue) for item in exported.items
                    ):
                        export_names = {
                            item.value
                            for item in exported.items
                            if isinstance(item, _StringValue)
                        }
                    else:
                        export_names = {
                            name for name in source_env if not name.startswith("_")
                        }
                    env.update(
                        (name, value)
                        for name, value in source_env.items()
                        if name in export_names
                    )
            for binding in module.imports:
                source_env = environments.get(binding.source_module)
                if source_env is None:
                    continue
                value = source_env.get(binding.source_name)
                if value is not None:
                    env[binding.bound_name] = value
            # Python assignments shadow imports and earlier assignments.  A
            # lexical pass is exact; the outer import fixed point handles files
            # whose imported constants live in later-sorted modules.
            for statement in module.tree.body:
                assigned = _assigned_name(statement)
                if assigned is None:
                    continue
                name, expression = assigned
                env[name] = evaluator.evaluate(
                    expression,
                    {},
                    _EvaluationFrame(
                        module=module,
                        module_env=env,
                        resolver=resolver,
                        consumer="<module>",
                    ),
                )
            frozen = MappingProxyType(env)
            if dict(environments[module_name]) != env:
                environments[module_name] = frozen
                changed = True
        if not changed:
            return environments
    raise RuntimeError("PolicyEngine-US static module imports did not converge.")


@dataclass(frozen=True)
class _EvaluationFrame:
    module: _ModuleIR
    module_env: Mapping[str, _ExactValue]
    resolver: _ParameterListResolver
    consumer: str
    defer_unresolved_sinks: bool = False
    enqueue_helpers: bool = True
    # Local functions the enclosing function calls directly by name; any
    # other local function is interpreted where it is defined.
    called_local_functions: frozenset[str] = frozenset()
    # The formula-module helper call this frame interprets from the queue;
    # None for a variable's own formula and for a helper's value-only pass.
    context: _FunctionContext | None = None
    helper_bindings: Mapping[str, _FunctionID] = field(
        default_factory=lambda: MappingProxyType({})
    )
    source_bindings: Mapping[str, _FunctionID] = field(
        default_factory=lambda: MappingProxyType({})
    )


def _is_callable_or_module_binding(value: _ExactValue) -> bool:
    return isinstance(
        value,
        (_PackageHelperValue, _SourceFunctionValue, _LocalFunctionValue),
    ) or (
        isinstance(value, _OpaqueValue) and value.label.startswith("imported-module:")
    )


def _make_alternative(values: tuple[_ExactValue, ...]) -> _ExactValue:
    flattened: list[_ExactValue] = []
    for value in values:
        if isinstance(value, _AlternativeValue):
            flattened.extend(value.values)
        else:
            flattened.append(value)
    unique = tuple(dict.fromkeys(flattened))
    if not unique:
        return _SequenceValue(())
    if len(unique) == 1:
        return unique[0]
    if any(_contains_unknown(value) for value in unique):
        if any(_is_callable_or_module_binding(value) for value in unique):
            # Preserve callable/module alternatives alongside unknown branches
            # so helper-review and callable-return dispatch never drop them;
            # _contains_unknown still returns True for _AlternativeValue.
            return _AlternativeValue(unique)
        origins = tuple(
            origin
            for value in unique
            if isinstance(value, _UnknownValue)
            for origin in value.origins
        )
        return _unknown(*(origins or ("alternative",)))
    return _AlternativeValue(unique)


def _alternatives(value: _ExactValue) -> tuple[_ExactValue, ...]:
    if isinstance(value, _AlternativeValue):
        return value.values
    return (value,)


def _is_every_alternative(value: _ExactValue, kind: type) -> bool:
    return all(isinstance(item, kind) for item in _alternatives(value))


def _exact_names(value: _ExactValue) -> tuple[str, ...] | None:
    """The distinct strings a collection holds, None when it may hold others."""

    if isinstance(value, _MapValue):
        return tuple(key for key, _item in value.items)
    if isinstance(value, _SequenceValue):
        names = [item.value for item in value.items if isinstance(item, _StringValue)]
        if len(names) == len(value.items):
            return tuple(dict.fromkeys(names))
    return None


def _count_keys(value: _ExactValue) -> tuple[_ExactValue, ...] | None:
    """The keys ``Counter(value)`` may hold, None when it may hold others."""

    keys: list[_ExactValue] = []
    for alternative in _alternatives(value):
        if isinstance(alternative, _KeyedValue):
            keys.extend(alternative.keys)
            continue
        names = _exact_names(alternative)
        if names is None:
            return None
        keys.extend(_StringValue(name) for name in names)
    return tuple(dict.fromkeys(keys))


def _materialize_value(
    value: _ExactValue,
    *,
    frame: _EvaluationFrame,
    line: int,
) -> _ExactValue:
    if isinstance(value, _ParameterPathValue):
        return frame.resolver.resolve(
            value.parts,
            source_path=frame.module.source_path,
            line=line,
            consumer=frame.consumer,
        )
    if isinstance(value, _SequenceValue):
        return _SequenceValue(
            tuple(
                _materialize_value(item, frame=frame, line=line) for item in value.items
            ),
            set_like=value.set_like,
            subset=value.subset,
        )
    if isinstance(value, _MapValue):
        return _MapValue(
            tuple(
                (key, _materialize_value(item, frame=frame, line=line))
                for key, item in value.items
            )
        )
    if isinstance(value, _AlternativeValue):
        return _make_alternative(
            tuple(
                _materialize_value(item, frame=frame, line=line)
                for item in value.values
            )
        )
    return value


def _constructed_string(value: _StringValue, text: str) -> _StringValue:
    return _StringValue(
        text,
        parameter_backed=value.parameter_backed,
        constructed=True,
    )


def _value_identity(value: _ExactValue) -> object:
    """Return Python-like identity while ignoring receipt provenance flags."""

    if isinstance(value, _StringValue):
        return ("str", value.value)
    if isinstance(value, _SequenceValue):
        return ("seq", tuple(_value_identity(item) for item in value.items))
    if isinstance(value, _MapValue):
        return (
            "map",
            tuple((key, _value_identity(item)) for key, item in value.items),
        )
    if isinstance(value, _BoolValue):
        return ("num", int(value.value))
    if isinstance(value, _IntValue):
        return ("num", value.value)
    return value


def _parameter_tainted(value: _ExactValue) -> _ExactValue:
    if isinstance(value, _StringValue):
        return _StringValue(
            value.value,
            parameter_backed=True,
            constructed=value.constructed,
        )
    if isinstance(value, _SequenceValue):
        return _SequenceValue(
            tuple(_parameter_tainted(item) for item in value.items),
            set_like=value.set_like,
            subset=value.subset,
        )
    if isinstance(value, _MapValue):
        return _MapValue(
            tuple((key, _parameter_tainted(item)) for key, item in value.items)
        )
    if isinstance(value, _AlternativeValue):
        return _make_alternative(
            tuple(_parameter_tainted(item) for item in value.values)
        )
    return value


def _combine_values(
    left: _ExactValue,
    right: _ExactValue,
    operation: str,
) -> _ExactValue:
    if _contains_unknown(left) or _contains_unknown(right):
        return _unknown(operation)
    results: list[_ExactValue] = []
    for left_value in _alternatives(left):
        for right_value in _alternatives(right):
            if operation == "add":
                if isinstance(left_value, _StringValue) and isinstance(
                    right_value, _StringValue
                ):
                    results.append(
                        _StringValue(
                            left_value.value + right_value.value,
                            parameter_backed=(
                                left_value.parameter_backed
                                or right_value.parameter_backed
                            ),
                            constructed=True,
                        )
                    )
                    continue
                if isinstance(left_value, _SequenceValue) and isinstance(
                    right_value, _SequenceValue
                ):
                    subset = left_value.subset or right_value.subset
                    combined_items = left_value.items + right_value.items
                    if subset:
                        combined_items = tuple(dict.fromkeys(combined_items))
                    results.append(
                        _SequenceValue(
                            combined_items,
                            set_like=left_value.set_like or right_value.set_like,
                            subset=subset,
                        )
                    )
                    continue
            elif (
                operation == "subtract"
                and isinstance(left_value, _SequenceValue)
                and isinstance(right_value, _SequenceValue)
            ):
                if right_value.subset:
                    results.append(
                        _SequenceValue(left_value.items, set_like=True, subset=True)
                    )
                    continue
                excluded = {_value_identity(item) for item in right_value.items}
                results.append(
                    _SequenceValue(
                        tuple(
                            item
                            for item in left_value.items
                            if _value_identity(item) not in excluded
                        ),
                        set_like=True,
                        subset=left_value.subset,
                    )
                )
                continue
            results.append(_unknown(operation))
    return _make_alternative(tuple(results))


def _is_exact_data(value: _ExactValue) -> bool:
    """Whether ``value`` is plain data whose equality the evaluator decides."""

    if isinstance(value, (_StringValue, _IntValue, _BoolValue)):
        return True
    if isinstance(value, _SequenceValue):
        return (not value.subset) and all(_is_exact_data(item) for item in value.items)
    if isinstance(value, _MapValue):
        return all(_is_exact_data(item) for _key, item in value.items)
    return value == _NONE_VALUE


def _truth(value: _ExactValue) -> bool | None:
    if isinstance(value, _BoolValue):
        return value.value
    if isinstance(value, _SequenceValue):
        if value.subset:
            return False if not value.items else None
        return bool(value.items)
    if isinstance(value, _StringValue):
        return bool(value.value)
    if value == _NONE_VALUE:
        return False
    return None


class _ExactEvaluator:
    """Syntax-directed evaluator for the pinned wheel's finite string shapes."""

    def __init__(
        self,
        variable_attribute: (
            Callable[[str, str, int, _ExactValue | None], _ExactValue] | None
        ) = None,
        known_variables: frozenset[str] = frozenset(),
        source_function_return: (
            Callable[
                [ast.Call, Mapping[str, _ExactValue], _EvaluationFrame],
                _ExactValue | None,
            ]
            | None
        ) = None,
    ) -> None:
        # Answers ``<variable class>.adds``/``.subtracts``/``.entity``/
        # ``.defined_for`` from the source inventory; without it they stay
        # unknown.
        self._variable_attribute = variable_attribute
        self._known_variables = known_variables
        # Interprets a formula-module function for the list it returns;
        # without it such a call stays opaque.
        self._source_function_return = source_function_return

    def _returned_list(
        self,
        node: ast.expr,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue | None:
        """What ``f(...)`` returns when ``f`` names a formula-module function.

        None for every other expression, which keeps its evaluated value.
        Only ``names + f(...)`` and ``f(...) if test else ()`` ask: every
        other call is followed where its result is assigned, looped over or
        read (:meth:`_ConsumerInterpreter._call_return_value`).
        """

        if (
            self._source_function_return is None
            or not isinstance(node, ast.Call)
            or not isinstance(node.func, ast.Name)
        ):
            return None
        name = node.func.id
        if name in local_env:
            if not _is_every_alternative(local_env[name], _SourceFunctionValue):
                return None
        elif name not in frame.source_bindings:
            return None
        return self._source_function_return(node, local_env, frame)

    def evaluate(
        self,
        node: ast.expr,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                return _StringValue(node.value)
            if isinstance(node.value, bool):
                return _BoolValue(node.value)
            if isinstance(node.value, int):
                return _IntValue(node.value)
            if node.value is None:
                return _NONE_VALUE
            return _GENERIC_OPAQUE
        if isinstance(node, ast.Name):
            if node.id in local_env:
                return local_env[node.id]
            if node.id in frame.module_env:
                return frame.module_env[node.id]
            if node.id in frame.source_bindings:
                return _SourceFunctionValue(frame.source_bindings[node.id])
            if node.id in frame.helper_bindings:
                return _PackageHelperValue(frame.helper_bindings[node.id])
            return _unknown(f"name:{node.id}")
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return _sequence_display(
                node,
                lambda item: self.evaluate(item, local_env, frame),
                lambda value: _materialize_value(value, frame=frame, line=node.lineno),
            )
        if isinstance(node, ast.Dict):
            items: list[tuple[str, _ExactValue]] = []
            for key_node, value_node in zip(node.keys, node.values, strict=True):
                if key_node is None:
                    return _unknown(f"dict-unpack:{node.lineno}")
                key = self.evaluate(key_node, local_env, frame)
                if not isinstance(key, _StringValue):
                    return _unknown(f"dict-key:{node.lineno}")
                items.append((key.value, self.evaluate(value_node, local_env, frame)))
            return _MapValue(tuple(items))
        if isinstance(node, ast.Attribute):
            base = self.evaluate(node.value, local_env, frame)
            if isinstance(base, _ParameterPathValue):
                return _ParameterPathValue((*base.parts, node.attr))
            if isinstance(base, _EntityValue):
                if node.attr == "members":
                    return _EntityValue("person")
                if node.attr in _ENTITY_CALL_NAMES:
                    return _EntityValue(node.attr)
                if node.attr == "entity":
                    return _OpaqueValue("entity-attribute:entity")
                return _GENERIC_OPAQUE
            if isinstance(base, _VariableClassValue):
                if node.attr in {"adds", "subtracts", "entity", "defined_for"}:
                    if self._variable_attribute is None:
                        return _unknown(f"variable-attribute:{node.lineno}")
                    return self._variable_attribute(
                        base.name, node.attr, node.lineno, None
                    )
                return _GENERIC_OPAQUE
            if isinstance(base, _VariableEntityValue):
                if node.attr == "is_person":
                    return _BoolValue(base.key == "person")
                if node.attr == "key":
                    return _StringValue(base.key)
                return _GENERIC_OPAQUE
            if node.attr == "tax_benefit_system":
                return _OpaqueValue("attribute:tax_benefit_system")
            if node.attr == "variables" and base in (
                _OpaqueValue("attribute:tax_benefit_system"),
                _OpaqueValue("imported:policyengine_us.system.system"),
            ):
                return _OpaqueValue("variable-registry")
            if node.attr == "parameters" and base in (
                _OpaqueValue("attribute:tax_benefit_system"),
                _OpaqueValue("imported:policyengine_us.system.system"),
            ):
                return _ParameterPathValue(())
            return _GENERIC_OPAQUE
        if isinstance(node, ast.Subscript):
            return self._subscript(node, local_env, frame)
        if isinstance(node, ast.BinOp):
            left = _materialize_value(
                self.evaluate(node.left, local_env, frame),
                frame=frame,
                line=node.lineno,
            )
            right = _materialize_value(
                self.evaluate(node.right, local_env, frame),
                frame=frame,
                line=node.lineno,
            )
            if isinstance(node.op, ast.Add):
                # policyengine-us 2.239's ``wy_ssp_eligible`` loops over
                # ``list(earned_sources) + ssi_gross_unearned_sources(...)``.
                if _is_every_alternative(left, _SequenceValue):
                    returned = self._returned_list(node.right, local_env, frame)
                    if returned is not None:
                        right = _materialize_value(
                            returned, frame=frame, line=node.lineno
                        )
                elif _is_every_alternative(right, _SequenceValue):
                    returned = self._returned_list(node.left, local_env, frame)
                    if returned is not None:
                        left = _materialize_value(
                            returned, frame=frame, line=node.lineno
                        )
                return _combine_values(left, right, "add")
            if isinstance(node.op, ast.Sub):
                return _combine_values(left, right, "subtract")
            return _GENERIC_OPAQUE
        if isinstance(node, ast.IfExp):
            truth = _truth(self.evaluate(node.test, local_env, frame))
            branches: list[_ExactValue] = []
            for branch, outcome in ((node.body, True), (node.orelse, False)):
                if truth is (not outcome):
                    continue
                # Each branch is read with what the test's outcome says about
                # the names it tests, as in an ``if`` statement.
                branch_env = (
                    local_env
                    if truth is not None
                    else _ConsumerInterpreter._narrow_test(
                        node.test, local_env, outcome
                    )
                )
                returned = self._returned_list(branch, branch_env, frame)
                branches.append(
                    self.evaluate(branch, branch_env, frame)
                    if returned is None
                    else returned
                )
            return _make_alternative(tuple(branches))
        if isinstance(node, ast.JoinedStr):
            return self._joined_string(node, local_env, frame)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            return self._comprehension(node, local_env, frame)
        if isinstance(node, ast.DictComp):
            return self._dict_comprehension(node, local_env, frame)
        if isinstance(node, ast.Compare):
            return self._compare(node, local_env, frame)
        if isinstance(node, ast.BoolOp):
            values = [self.evaluate(item, local_env, frame) for item in node.values]
            truths = [_truth(item) for item in values]
            if isinstance(node.op, ast.And):
                if any(item is False for item in truths):
                    return _BoolValue(False)
                if all(item is True for item in truths):
                    return _BoolValue(True)
            else:
                # ``variable.adds or []`` is its first true operand, else its
                # last: a list, mapping or string keeps its value once every
                # operand up to it is decided.
                chosen = next(
                    (
                        position
                        for position, item in enumerate(truths)
                        if item is not False
                    ),
                    len(values) - 1,
                )
                if truths[chosen] is not None and isinstance(
                    values[chosen], (_SequenceValue, _MapValue, _StringValue)
                ):
                    return values[chosen]
                if any(item is True for item in truths):
                    return _BoolValue(True)
                if all(item is False for item in truths):
                    return _BoolValue(False)
            return _unknown(f"bool:{node.lineno}")
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            value = _truth(self.evaluate(node.operand, local_env, frame))
            return (
                _BoolValue(not value)
                if value is not None
                else _unknown(f"not:{node.lineno}")
            )
        if isinstance(node, ast.Call):
            return self._call(node, local_env, frame)
        return _GENERIC_OPAQUE

    def _call(
        self,
        node: ast.Call,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue:
        if isinstance(node.func, ast.Name) and node.func.id == "parameters":
            return _ParameterPathValue(())
        function_name = _source_name(node.func)
        if function_name in {"list", "tuple", "set", "sorted"} and node.args:
            value = _materialize_value(
                self.evaluate(node.args[0], local_env, frame),
                frame=frame,
                line=node.lineno,
            )
            return self._convert_collection(function_name, value, node.lineno)
        if function_name == "dict":
            return self._dict_call(node, local_env, frame)
        if isinstance(node.func, ast.Name) and function_name == "zip" and node.args:
            rows = self._zip(node, local_env, frame)
            if rows is not None:
                return rows
        if isinstance(node.func, ast.Name) and function_name == "Counter":
            counted = self._counter(node, local_env, frame)
            if counted is not None:
                return counted
        if isinstance(node.func, ast.Name) and function_name == "defaultdict":
            return _KeyedValue()
        if function_name == "isinstance" and len(node.args) == 2 and not node.keywords:
            return self._isinstance_call(node, local_env, frame)
        if (
            function_name == "get_parameter"
            and len(node.args) == 2
            and not node.keywords
        ):
            base = self.evaluate(node.args[0], local_env, frame)
            path = self.evaluate(node.args[1], local_env, frame)
            if isinstance(base, _ParameterPathValue) and isinstance(path, _StringValue):
                return _ParameterPathValue((*base.parts, *path.value.split(".")))
        if (
            function_name == "getattr"
            and len(node.args) in {2, 3}
            and not node.keywords
        ):
            base = self.evaluate(node.args[0], local_env, frame)
            attr = self.evaluate(node.args[1], local_env, frame)
            default = (
                self.evaluate(node.args[2], local_env, frame)
                if len(node.args) == 3
                else None
            )
            if isinstance(base, _ParameterPathValue):
                names = _alternatives(attr)
                if all(isinstance(name, _StringValue) for name in names):
                    return _make_alternative(
                        tuple(
                            _ParameterPathValue((*base.parts, name.value))
                            for name in names
                            if isinstance(name, _StringValue)
                        )
                    )
                return frame.resolver.children(base.parts)
            base_alts = _alternatives(base)
            if any(isinstance(item, _VariableClassValue) for item in base_alts) and all(
                isinstance(item, _VariableClassValue) or item == _NONE_VALUE
                for item in base_alts
            ):
                attr_alts = _alternatives(attr)
                if all(
                    isinstance(name, _StringValue)
                    and name.value in {"adds", "subtracts", "entity", "defined_for"}
                    for name in attr_alts
                ):
                    if self._variable_attribute is None:
                        return _unknown(f"getattr:{node.lineno}")
                    results: list[_ExactValue] = []
                    for item in base_alts:
                        if item == _NONE_VALUE:
                            results.append(
                                default
                                if default is not None
                                else _unknown(f"getattr-none:{node.lineno}")
                            )
                            continue
                        assert isinstance(item, _VariableClassValue)
                        for name in attr_alts:
                            assert isinstance(name, _StringValue)
                            results.append(
                                self._variable_attribute(
                                    item.name, name.value, node.lineno, default
                                )
                            )
                    return _make_alternative(tuple(results))
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "fromkeys"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "dict"
            and len(node.args) in {1, 2}
            and not node.keywords
        ):
            items_val = _materialize_value(
                self.evaluate(node.args[0], local_env, frame),
                frame=frame,
                line=node.lineno,
            )
            alts = _alternatives(items_val)
            non_none = tuple(alt for alt in alts if alt != _NONE_VALUE)
            if non_none:
                alts = non_none
            results: list[_ExactValue] = []
            for alt in alts:
                if isinstance(alt, _SequenceValue):
                    results.append(
                        _SequenceValue(
                            tuple(dict.fromkeys(alt.items)),
                            set_like=alt.set_like,
                            subset=alt.subset,
                        )
                    )
                elif isinstance(alt, _MapValue):
                    results.append(
                        _SequenceValue(tuple(_StringValue(k) for k, _ in alt.items))
                    )
                else:
                    results.append(_unknown(f"fromkeys:{node.lineno}"))
            return _make_alternative(tuple(results))
        if isinstance(node.func, ast.Attribute):
            method = node.func.attr
            base = _materialize_value(
                self.evaluate(node.func.value, local_env, frame),
                frame=frame,
                line=node.lineno,
            )
            if method == "get_child" and len(node.args) == 1 and not node.keywords:
                if isinstance(base, _ParameterPathValue):
                    child = self.evaluate(node.args[0], local_env, frame)
                    if isinstance(child, _StringValue):
                        return _ParameterPathValue(
                            (*base.parts, *child.value.split("."))
                        )
            if method in {"keys", "values", "items"} and not node.args:
                return self._mapping_view(method, base, node.lineno)
            if method in {"lower", "upper"} and not node.args:
                return self._change_case(method, base, node.lineno)
            if method == "split" and not node.args:
                return self._split(base, node.lineno)
            if method == "split" and len(node.args) == 1 and not node.keywords:
                separator = self.evaluate(node.args[0], local_env, frame)
                if isinstance(separator, _StringValue) and _is_every_alternative(
                    base, _StringValue
                ):
                    return self._split(base, node.lineno, separator.value)
            if method == "replace" and len(node.args) == 2:
                old = self.evaluate(node.args[0], local_env, frame)
                new = self.evaluate(node.args[1], local_env, frame)
                return self._replace(base, old, new, node.lineno)
            if method == "index" and len(node.args) == 1:
                needle = self.evaluate(node.args[0], local_env, frame)
                return self._sequence_index(base, needle, node.lineno)
            if method == "get" and len(node.args) == 2 and not node.keywords:
                key = self.evaluate(node.args[0], local_env, frame)
                default = self.evaluate(node.args[1], local_env, frame)
                return self._mapping_get(base, key, default, node.lineno)
            if method == "get" and len(node.args) == 1 and not node.keywords:
                key = self.evaluate(node.args[0], local_env, frame)
                return self._mapping_get(base, key, _NONE_VALUE, node.lineno)
            if (
                method == "get_variable"
                and len(node.args) == 1
                and all(keyword.arg == "check_existence" for keyword in node.keywords)
                and base
                in (
                    _OpaqueValue("attribute:tax_benefit_system"),
                    _OpaqueValue("entity-attribute:entity"),
                )
            ):
                name = self.evaluate(node.args[0], local_env, frame)
                if isinstance(name, _StringValue):
                    return _VariableClassValue(name.value)
                return _unknown(f"get-variable:{node.lineno}")
            if method == "get_holder":
                return _OpaqueValue("get_holder")
        else:
            callee = self.evaluate(node.func, local_env, frame)
            if isinstance(callee, _ParameterPathValue):
                return callee
        # Engine reads and numerical/model-api calls do not themselves produce
        # a string domain; sink scanning authenticates their arguments.
        return _GENERIC_OPAQUE

    def _zip(
        self,
        node: ast.Call,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue | None:
        """The rows of ``zip(...)`` over exact sequences, None for anything else.

        policyengine-us 2.239's Georgia TANF allocation pairs each parent with
        a role: ``for parent, role in zip(parents, ("is_tax_unit_head", ...))``.
        """

        columns: list[tuple[_ExactValue, ...]] = []
        for argument in node.args:
            if isinstance(argument, ast.Starred):
                return None
            column = _materialize_value(
                self.evaluate(argument, local_env, frame),
                frame=frame,
                line=node.lineno,
            )
            if (
                not isinstance(column, _SequenceValue)
                or column.subset
                or column.set_like
            ):
                return None
            columns.append(column.items)
        # Python's own ``zip`` stops at the shortest column.
        return _SequenceValue(
            tuple(_SequenceValue(row) for row in zip(*columns, strict=False))
        )

    def _counter(
        self,
        node: ast.Call,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue | None:
        """``Counter(names)``: a count, kept opaque, under each name."""

        if len(node.args) > 1 or node.keywords:
            return None
        if not node.args:
            return _KeyedValue()
        keys = _count_keys(
            _materialize_value(
                self.evaluate(node.args[0], local_env, frame),
                frame=frame,
                line=node.lineno,
            )
        )
        return None if keys is None else _KeyedValue(keys)

    def _isinstance_call(
        self,
        node: ast.Call,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue:
        target = _materialize_value(
            self.evaluate(node.args[0], local_env, frame),
            frame=frame,
            line=node.lineno,
        )
        type_spec = node.args[1]
        if isinstance(type_spec, ast.Name):
            type_names: tuple[str, ...] | None = (type_spec.id,)
        elif isinstance(type_spec, ast.Tuple) and all(
            isinstance(elt, ast.Name) for elt in type_spec.elts
        ):
            type_names = tuple(
                elt.id for elt in type_spec.elts if isinstance(elt, ast.Name)
            )
        else:
            type_names = None
        if type_names is None or _contains_unknown(target):
            return _GENERIC_OPAQUE
        known_types = {"str", "list", "tuple", "set", "dict", "bool", "int"}
        if not set(type_names) <= known_types:
            return _GENERIC_OPAQUE
        results: list[_ExactValue] = []
        for item in _alternatives(target):
            if isinstance(item, _StringValue):
                results.append(_BoolValue("str" in type_names))
            elif isinstance(item, _SequenceValue):
                if item.set_like:
                    results.append(_BoolValue("set" in type_names))
                elif {"list", "tuple"} <= set(type_names):
                    results.append(_BoolValue(True))
                elif not (set(type_names) & {"list", "tuple"}):
                    results.append(_BoolValue(False))
                else:
                    # _SequenceValue erases list vs tuple, so a single-kind
                    # check must stay undecided rather than pruning branches.
                    return _GENERIC_OPAQUE
            elif isinstance(item, _MapValue):
                results.append(_BoolValue("dict" in type_names))
            elif isinstance(item, _BoolValue):
                # In Python, bool is a subclass of int.
                results.append(_BoolValue(bool(set(type_names) & {"bool", "int"})))
            elif isinstance(item, _IntValue):
                results.append(_BoolValue("int" in type_names))
            elif item == _NONE_VALUE:
                results.append(_BoolValue(False))
            else:
                return _GENERIC_OPAQUE
        return _make_alternative(tuple(results))

    def _sequence_index(
        self,
        base: _ExactValue,
        needle: _ExactValue,
        line: int,
    ) -> _ExactValue:
        if _contains_unknown(base) or _contains_unknown(needle):
            return _unknown(f"index:{line}")
        results: list[_ExactValue] = []
        for base_value in _alternatives(base):
            for needle_value in _alternatives(needle):
                if not isinstance(base_value, _SequenceValue):
                    results.append(_unknown(f"index:{line}"))
                    continue
                identity = _value_identity(needle_value)
                position = next(
                    (
                        index
                        for index, item in enumerate(base_value.items)
                        if _value_identity(item) == identity
                    ),
                    None,
                )
                results.append(
                    _IntValue(position, source=base_value)
                    if position is not None
                    else _unknown(f"index-missing:{line}")
                )
        return _make_alternative(tuple(results))

    def _convert_collection(
        self,
        function_name: str,
        value: _ExactValue,
        line: int,
    ) -> _ExactValue:
        if _contains_unknown(value):
            return _unknown(f"{function_name}:{line}")
        results: list[_ExactValue] = []
        for alternative in _alternatives(value):
            if not isinstance(alternative, _SequenceValue):
                results.append(_unknown(f"{function_name}:{line}"))
                continue
            items = alternative.items
            if function_name in {"set", "sorted"}:
                items = tuple(dict.fromkeys(items))
                if function_name == "sorted" and all(
                    isinstance(item, _StringValue) for item in items
                ):
                    items = tuple(
                        sorted(
                            items,
                            key=lambda item: (
                                item.value if isinstance(item, _StringValue) else ""
                            ),
                        )
                    )
            results.append(
                _SequenceValue(
                    items,
                    set_like=function_name == "set",
                    subset=alternative.subset,
                )
            )
        return _make_alternative(tuple(results))

    def _dict_call(
        self,
        node: ast.Call,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue:
        items: list[tuple[str, _ExactValue]] = []
        if node.args:
            base = self.evaluate(node.args[0], local_env, frame)
            if not isinstance(base, _MapValue):
                return _unknown(f"dict:{node.lineno}")
            items.extend(base.items)
        for keyword in node.keywords:
            if keyword.arg is None:
                return _unknown(f"dict-unpack:{node.lineno}")
            items.append((keyword.arg, self.evaluate(keyword.value, local_env, frame)))
        return _MapValue(tuple(items))

    def _mapping_view(
        self,
        method: str,
        value: _ExactValue,
        line: int,
    ) -> _ExactValue:
        if _contains_unknown(value):
            return _unknown(f"{method}:{line}")
        results: list[_ExactValue] = []
        for alternative in _alternatives(value):
            if isinstance(alternative, _KeyedValue) and method != "values":
                keys = alternative.keys
                results.append(
                    _SequenceValue(
                        keys
                        if method == "keys"
                        else tuple(
                            _SequenceValue((key, _GENERIC_OPAQUE)) for key in keys
                        ),
                        subset=True,
                    )
                )
                continue
            if not isinstance(alternative, _MapValue):
                results.append(_unknown(f"{method}:{line}"))
                continue
            if method == "keys":
                items: tuple[_ExactValue, ...] = tuple(
                    _StringValue(key) for key, _value in alternative.items
                )
            elif method == "values":
                items = tuple(item for _key, item in alternative.items)
            else:
                items = tuple(
                    _SequenceValue((_StringValue(key), item))
                    for key, item in alternative.items
                )
            results.append(_SequenceValue(items))
        return _make_alternative(tuple(results))

    def _mapping_get(
        self,
        base: _ExactValue,
        key: _ExactValue,
        default: _ExactValue,
        line: int,
    ) -> _ExactValue:
        """Resolve ``mapping.get(key, default)`` over an exact finite mapping.

        This is :meth:`_subscript`'s mapping arm with the missing-key case
        replaced by the caller's explicit default instead of an unknown, which
        is exactly what the two-argument form means.  The one-argument form
        passes :data:`_NONE_VALUE`, which stays opaque at a sink; an ``is
        None`` test on it is exact (policyengine-us 2.60's
        ``de_itemized_deductions_indv`` skips a deduction whose
        ``EXPENSE_SOURCES.get(deduction)`` is ``None``).

        PolicyEngine-US 2.2.1 reaches this through
        ``snap_individual_utility_allowance``, whose loop over the
        parameter-backed ``utility_types`` list maps each entry through a
        module-level override table before reading it as an SPM-unit variable
        (``EXPENSE_VARIABLE_OVERRIDES.get(expense, expense)``).  The loop is
        unrolled per entry, so every lookup is a single exact key and the
        recorded consumer set is exact, not an over-approximation.
        """

        if _contains_unknown(base) or _contains_unknown(key):
            return _unknown(f"get:{line}")
        results: list[_ExactValue] = []
        for base_value in _alternatives(base):
            for key_value in _alternatives(key):
                if base_value == _OpaqueValue("variable-registry") and isinstance(
                    key_value, _StringValue
                ):
                    results.append(
                        _VariableClassValue(key_value.value)
                        if key_value.value in self._known_variables
                        else default
                    )
                    continue
                if isinstance(base_value, _KeyedValue):
                    results.append(_make_alternative((_GENERIC_OPAQUE, default)))
                    continue
                if not (
                    isinstance(base_value, _MapValue)
                    and isinstance(key_value, _StringValue)
                ):
                    results.append(_unknown(f"get:{line}"))
                    continue
                mapping = dict(base_value.items)
                selected = mapping.get(key_value.value, default)
                results.append(
                    _parameter_tainted(selected)
                    if key_value.parameter_backed
                    else selected
                )
        return _make_alternative(tuple(results))

    def _change_case(
        self,
        method: str,
        value: _ExactValue,
        line: int,
    ) -> _ExactValue:
        if _contains_unknown(value):
            return _unknown(f"{method}:{line}")
        results: list[_ExactValue] = []
        for alternative in _alternatives(value):
            if not isinstance(alternative, _StringValue):
                results.append(_unknown(f"{method}:{line}"))
                continue
            transformed = (
                alternative.value.lower()
                if method == "lower"
                else alternative.value.upper()
            )
            results.append(_constructed_string(alternative, transformed))
        return _make_alternative(tuple(results))

    def _split(
        self, value: _ExactValue, line: int, separator: str | None = None
    ) -> _ExactValue:
        if _contains_unknown(value):
            return _unknown(f"split:{line}")
        results: list[_ExactValue] = []
        for alternative in _alternatives(value):
            if not isinstance(alternative, _StringValue):
                results.append(_unknown(f"split:{line}"))
                continue
            results.append(
                _SequenceValue(
                    tuple(
                        _constructed_string(alternative, part)
                        for part in alternative.value.split(separator)
                    )
                )
            )
        return _make_alternative(tuple(results))

    def _replace(
        self,
        base: _ExactValue,
        old: _ExactValue,
        new: _ExactValue,
        line: int,
    ) -> _ExactValue:
        if any(_contains_unknown(value) for value in (base, old, new)):
            return _unknown(f"replace:{line}")
        results: list[_ExactValue] = []
        for base_value in _alternatives(base):
            for old_value in _alternatives(old):
                for new_value in _alternatives(new):
                    if not all(
                        isinstance(value, _StringValue)
                        for value in (base_value, old_value, new_value)
                    ):
                        results.append(_unknown(f"replace:{line}"))
                        continue
                    assert isinstance(base_value, _StringValue)
                    assert isinstance(old_value, _StringValue)
                    assert isinstance(new_value, _StringValue)
                    results.append(
                        _StringValue(
                            base_value.value.replace(old_value.value, new_value.value),
                            parameter_backed=(
                                base_value.parameter_backed
                                or old_value.parameter_backed
                                or new_value.parameter_backed
                            ),
                            constructed=True,
                        )
                    )
        return _make_alternative(tuple(results))

    def _subscript(
        self,
        node: ast.Subscript,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue:
        base = self.evaluate(node.value, local_env, frame)
        if isinstance(base, _ParameterPathValue):
            key = self.evaluate(node.slice, local_env, frame)
            if isinstance(key, _StringValue):
                return _ParameterPathValue((*base.parts, key.value))
        base = _materialize_value(base, frame=frame, line=node.lineno)
        if isinstance(node.slice, ast.Slice):
            return self._slice(base, node.slice, local_env, frame, node.lineno)
        key = self.evaluate(node.slice, local_env, frame)
        if (
            _contains_unknown(key)
            and isinstance(base, _MapValue)
            and base.items
            and all(isinstance(value, _StringValue) for _key, value in base.items)
        ):
            # The key is decided at run time (policyengine-us 2.60's
            # ``CAPITAL_GAINS_RESPONSE_FORM_VARIABLES[form]``, where ``form``
            # depends on parameter values), but the result is one of the
            # map's values or a KeyError, so every value is a possible read.
            return _make_alternative(tuple(value for _key, value in base.items))
        if _contains_unknown(base) or _contains_unknown(key):
            return _unknown(f"subscript:{node.lineno}")
        results: list[_ExactValue] = []
        base_alts = _alternatives(base)
        if any(v == _OpaqueValue("variable-registry") for v in base_alts) and all(
            v == _OpaqueValue("variable-registry")
            or (isinstance(v, _MapValue) and not v.items)
            for v in base_alts
        ):
            base_alts = (_OpaqueValue("variable-registry"),)
        for base_value in base_alts:
            for key_value in _alternatives(key):
                if base_value == _OpaqueValue("variable-registry") and isinstance(
                    key_value, _StringValue
                ):
                    results.append(
                        _VariableClassValue(key_value.value)
                        if key_value.value in self._known_variables
                        else _unknown(f"missing-variable:{key_value.value}")
                    )
                elif isinstance(base_value, _MapValue) and isinstance(
                    key_value, _StringValue
                ):
                    mapping = dict(base_value.items)
                    selected = mapping.get(
                        key_value.value,
                        _unknown(f"missing-key:{key_value.value}"),
                    )
                    results.append(
                        _parameter_tainted(selected)
                        if key_value.parameter_backed
                        else selected
                    )
                elif isinstance(base_value, _SequenceValue) and isinstance(
                    key_value, _IntValue
                ):
                    if base_value.subset:
                        results.append(
                            _make_alternative(base_value.items)
                            if base_value.items
                            else _unknown(f"index:{node.lineno}")
                        )
                    else:
                        try:
                            results.append(base_value.items[key_value.value])
                        except IndexError:
                            results.append(_unknown(f"index:{node.lineno}"))
                elif isinstance(base_value, _StringValue) and isinstance(
                    key_value, _IntValue
                ):
                    try:
                        results.append(
                            _constructed_string(
                                base_value, base_value.value[key_value.value]
                            )
                        )
                    except IndexError:
                        results.append(_unknown(f"index:{node.lineno}"))
                else:
                    results.append(_unknown(f"subscript:{node.lineno}"))
        return _make_alternative(tuple(results))

    def _slice(
        self,
        base: _ExactValue,
        slice_node: ast.Slice,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        line: int,
    ) -> _ExactValue:
        bounds: list[tuple[_IntValue | None, _IntValue | None, _IntValue | None]] = [
            (None, None, None)
        ]
        for position, expression in enumerate(
            (slice_node.lower, slice_node.upper, slice_node.step)
        ):
            if expression is None:
                continue
            evaluated = self.evaluate(expression, local_env, frame)
            expanded: list[
                tuple[_IntValue | None, _IntValue | None, _IntValue | None]
            ] = []
            for alternative in _alternatives(evaluated):
                if not isinstance(alternative, _IntValue):
                    return _unknown(f"slice:{line}")
                for current in bounds:
                    parts = list(current)
                    parts[position] = alternative
                    expanded.append((parts[0], parts[1], parts[2]))
            bounds = expanded
        results: list[_ExactValue] = []
        for base_value in _alternatives(base):
            for lower, upper, step in bounds:
                correlated = (lower, upper, step)
                if isinstance(base_value, _SequenceValue) and any(
                    bound is not None
                    and bound.source is not None
                    and bound.source != base_value
                    for bound in correlated
                ):
                    continue
                selection = slice(
                    lower.value if lower is not None else None,
                    upper.value if upper is not None else None,
                    step.value if step is not None else None,
                )
                if isinstance(base_value, _SequenceValue):
                    if base_value.subset:
                        results.append(
                            _SequenceValue(
                                base_value.items,
                                set_like=base_value.set_like,
                                subset=True,
                            )
                        )
                    else:
                        results.append(
                            _SequenceValue(
                                base_value.items[selection],
                                set_like=base_value.set_like,
                            )
                        )
                elif isinstance(base_value, _StringValue):
                    results.append(
                        _constructed_string(base_value, base_value.value[selection])
                    )
                else:
                    results.append(_unknown(f"slice:{line}"))
        return _make_alternative(tuple(results))

    def _joined_string(
        self,
        node: ast.JoinedStr,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue:
        values: tuple[_ExactValue, ...] = (_StringValue(""),)
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                next_value: _ExactValue = _StringValue(part.value)
            elif (
                isinstance(part, ast.FormattedValue)
                and part.conversion == -1
                and part.format_spec is None
            ):
                next_value = self.evaluate(part.value, local_env, frame)
            else:
                return _unknown(f"f-string:{node.lineno}")
            combined: list[_ExactValue] = []
            for left in values:
                result = _combine_values(left, next_value, "add")
                combined.extend(_alternatives(result))
            values = tuple(combined)
        return _make_alternative(values)

    def _compare(
        self,
        node: ast.Compare,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue:
        if len(node.ops) != 1 or len(node.comparators) != 1:
            return _unknown(f"compare:{node.lineno}")
        left = _materialize_value(
            self.evaluate(node.left, local_env, frame),
            frame=frame,
            line=node.lineno,
        )
        right = _materialize_value(
            self.evaluate(node.comparators[0], local_env, frame),
            frame=frame,
            line=node.lineno,
        )
        if _contains_unknown(left) or _contains_unknown(right):
            return _unknown(f"compare:{node.lineno}")
        results: list[_ExactValue] = []
        for left_value in _alternatives(left):
            for right_value in _alternatives(right):
                if isinstance(node.ops[0], (ast.In, ast.NotIn)):
                    if right_value == _OpaqueValue("variable-registry") and isinstance(
                        left_value, _StringValue
                    ):
                        result = left_value.value in self._known_variables
                        if isinstance(node.ops[0], ast.NotIn):
                            result = not result
                        results.append(_BoolValue(result))
                        continue
                    if (
                        isinstance(right_value, _SequenceValue)
                        and right_value.subset
                        and _is_exact_data(left_value)
                    ):
                        if not all(_is_exact_data(item) for item in right_value.items):
                            results.append(_unknown(f"membership:{node.lineno}"))
                            continue
                        present = any(
                            _value_identity(left_value) == _value_identity(item)
                            for item in right_value.items
                        )
                        if not present:
                            results.append(
                                _BoolValue(isinstance(node.ops[0], ast.NotIn))
                            )
                        else:
                            results.append(_unknown(f"membership:{node.lineno}"))
                        continue
                if isinstance(
                    node.ops[0], (ast.In, ast.NotIn, ast.Eq, ast.NotEq)
                ) and not (_is_exact_data(left_value) and _is_exact_data(right_value)):
                    # An array, engine object or other opaque value compared
                    # with anything (``period.start.year != 2021``) is not
                    # decided here: both outcomes stay possible.
                    results.append(_unknown(f"compare:{node.lineno}"))
                    continue
                if isinstance(node.ops[0], (ast.In, ast.NotIn)):
                    if isinstance(right_value, _SequenceValue):
                        result = any(
                            _value_identity(left_value) == _value_identity(item)
                            for item in right_value.items
                        )
                    elif isinstance(right_value, _MapValue) and isinstance(
                        left_value, _StringValue
                    ):
                        result = left_value.value in dict(right_value.items)
                    elif isinstance(right_value, _StringValue) and isinstance(
                        left_value, _StringValue
                    ):
                        # ``"." in source`` tells a parameter path from a name.
                        result = left_value.value in right_value.value
                    else:
                        results.append(_unknown(f"membership:{node.lineno}"))
                        continue
                    if isinstance(node.ops[0], ast.NotIn):
                        result = not result
                    results.append(_BoolValue(result))
                elif isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
                    result = _value_identity(left_value) == _value_identity(right_value)
                    if isinstance(node.ops[0], ast.NotEq):
                        result = not result
                    results.append(_BoolValue(result))
                elif isinstance(node.ops[0], (ast.Is, ast.IsNot)):
                    # Only identity with None is decidable: None is the one
                    # opaque value this lattice names, and an exact string,
                    # number, Boolean or collection is never None.
                    result = _is_none(left_value, right_value)
                    if result is None:
                        results.append(_unknown(f"identity:{node.lineno}"))
                        continue
                    if isinstance(node.ops[0], ast.IsNot):
                        result = not result
                    results.append(_BoolValue(result))
                else:
                    results.append(_unknown(f"compare:{node.lineno}"))
        return _make_alternative(tuple(results))

    def _comprehension(
        self,
        node: ast.ListComp | ast.SetComp | ast.GeneratorExp,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue:
        states: list[dict[str, _ExactValue]] = [dict(local_env)]
        # An ``if`` the index can't decide keeps its item as one the result
        # may hold, so the result is some subset of the items kept.
        subset = False
        for generator in node.generators:
            expanded: list[dict[str, _ExactValue]] = []
            for state in states:
                iterable = _materialize_value(
                    self.evaluate(generator.iter, state, frame),
                    frame=frame,
                    line=generator.iter.lineno,
                )
                for sequence in _alternatives(iterable):
                    if not isinstance(sequence, _SequenceValue):
                        return _unknown(f"comprehension:{generator.iter.lineno}")
                    subset = subset or sequence.subset
                    for item in sequence.items:
                        bound = dict(state)
                        if not _bind_target(generator.target, item, bound):
                            return _unknown(
                                f"comprehension-bind:{generator.target.lineno}"
                            )
                        include = True
                        for condition in generator.ifs:
                            condition_value = self.evaluate(condition, bound, frame)
                            truth = _truth(condition_value)
                            if (
                                truth is None
                                and isinstance(condition_value, _AlternativeValue)
                                and all(
                                    isinstance(item, _BoolValue)
                                    for item in condition_value.values
                                )
                            ):
                                truth = any(
                                    item.value
                                    for item in condition_value.values
                                    if isinstance(item, _BoolValue)
                                )
                            if truth is None:
                                subset = True
                            elif not truth:
                                include = False
                                break
                        if include:
                            expanded.append(bound)
            states = expanded
        values = tuple(self.evaluate(node.elt, state, frame) for state in states)
        if any(_contains_unknown(value) for value in values):
            return _unknown(f"comprehension-result:{node.lineno}")
        return _SequenceValue(
            tuple(dict.fromkeys(values))
            if subset or isinstance(node, ast.SetComp)
            else values,
            set_like=isinstance(node, ast.SetComp),
            subset=subset,
        )

    def _dict_comprehension(
        self,
        node: ast.DictComp,
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue:
        states = self._comprehension_states(
            node.generators,
            local_env,
            frame,
        )
        if isinstance(states, _UnknownValue):
            return states
        items: list[tuple[str, _ExactValue]] = []
        for state in states:
            key = self.evaluate(node.key, state, frame)
            if not isinstance(key, _StringValue):
                return _unknown(f"dict-comprehension-key:{node.lineno}")
            items.append((key.value, self.evaluate(node.value, state, frame)))
        return _MapValue(tuple(items))

    def _comprehension_states(
        self,
        generators: list[ast.comprehension],
        local_env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> list[dict[str, _ExactValue]] | _UnknownValue:
        states: list[dict[str, _ExactValue]] = [dict(local_env)]
        for generator in generators:
            expanded: list[dict[str, _ExactValue]] = []
            for state in states:
                iterable = _materialize_value(
                    self.evaluate(generator.iter, state, frame),
                    frame=frame,
                    line=generator.iter.lineno,
                )
                for sequence in _alternatives(iterable):
                    if not isinstance(sequence, _SequenceValue):
                        return _unknown(f"comprehension:{generator.iter.lineno}")
                    for item in sequence.items:
                        bound = dict(state)
                        if not _bind_target(generator.target, item, bound):
                            return _unknown(
                                f"comprehension-bind:{generator.target.lineno}"
                            )
                        include = True
                        for condition in generator.ifs:
                            truth = _truth(self.evaluate(condition, bound, frame))
                            if truth is None:
                                return _unknown(
                                    f"comprehension-filter:{condition.lineno}"
                                )
                            if not truth:
                                include = False
                                break
                        if include:
                            expanded.append(bound)
            states = expanded
        return states


def _bind_target(
    target: ast.expr,
    value: _ExactValue,
    env: dict[str, _ExactValue],
) -> bool:
    if isinstance(target, ast.Name):
        env[target.id] = value
        return True
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, _SequenceValue):
        if len(target.elts) != len(value.items):
            return False
        return all(
            _bind_target(element, item, env)
            for element, item in zip(target.elts, value.items, strict=True)
        )
    if isinstance(target, (ast.Tuple, ast.List)) and isinstance(
        value, _AlternativeValue
    ):
        # Each position takes the alternatives of that position; this keeps
        # every possible value of each name, not which ones occur together.
        if not all(
            isinstance(item, _SequenceValue) and len(item.items) == len(target.elts)
            for item in value.values
        ):
            return False
        return all(
            _bind_target(
                element,
                _make_alternative(
                    tuple(
                        item.items[position]
                        for item in value.values
                        if isinstance(item, _SequenceValue)
                    )
                ),
                env,
            )
            for position, element in enumerate(target.elts)
        )
    return False


_ENTITY_CALL_NAMES = frozenset(
    {"person", "household", "tax_unit", "spm_unit", "family", "marital_unit"}
)
_ENTITY_AGGREGATION_METHODS = frozenset({"all", "any", "max", "min", "sum"})
_REFERENCE_HELPER_ARGUMENTS: dict[str, int] = {
    # PolicyEngine-Core logical aggregators share ``add``'s
    # ``(entity, period, variables)`` signature.  PolicyEngine-US's own
    # helpers are answered from POLICYENGINE_US_HELPER_REVIEWS instead.
    "and_": 2,
    "any_": 2,
    "for_each_variable": 2,
    "multiply": 2,
    "or_": 2,
}
#: Simulation and population methods that read a variable named by their
#: first argument: ``branch.calculate(name, period)``, ``get_holder(name)``,
#: and ``simulation.get_array(name, period)`` (a holder's own
#: ``get_array(period, branch)`` is skipped; its ``get_holder`` call names it).
_SIMULATION_READ_METHODS = frozenset({"calculate", "get_array", "get_holder"})
_STATE_CAP = 20_000
#: Once a statement's normal-execution frontier exceeds this many distinct
#: flows, pointwise-join them into one sound abstract flow so functions with
#: many sequential branches or conditional loop appends stay linear.
_FLOW_JOIN_THRESHOLD = 8


@dataclass(frozen=True)
class _FunctionIR:
    identifier: _FunctionID
    module: _ModuleIR
    node: ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class _FunctionContext:
    identifier: _FunctionID
    args: tuple[_ExactValue, ...]
    keywords: tuple[tuple[str, _ExactValue], ...]
    #: Whether a parameter the call omits takes its declared default. False
    #: when the call unpacks ``*args`` or ``**kwargs``, which may supply it.
    apply_defaults: bool = True


@dataclass
class _Flow:
    env: dict[str, _ExactValue]
    signal: str = "normal"
    # What a ``return`` flow returns; None on every other flow.
    value: _ExactValue | None = None


#: Equal for two flows exactly when their environments are equal.
_Bindings = frozenset[tuple[str, _ExactValue | None]] | None


def _distinct_bindings(flows: list[_Flow]) -> list[_Bindings]:
    """Each flow's environment as a key: what it binds unlike the first one.

    Flows that split at a branch share nearly every value, and keying whole
    environments at each statement took most of the index's time. None stands
    for the empty environment a ``return`` leaves, and a name bound to None
    for one the first environment binds and this one doesn't.
    """

    first = next((flow.env for flow in flows if flow.env), {})
    keys: list[_Bindings] = []
    for flow in flows:
        env = flow.env
        if not env:
            keys.append(None)
            continue
        unlike: list[tuple[str, _ExactValue | None]] = [
            (name, value)
            for name, value in env.items()
            if (other := first.get(name)) is not value and other != value
        ]
        unlike.extend((name, None) for name in first.keys() - env.keys())
        keys.append(frozenset(unlike))
    return keys


def _function_parameters(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[ast.arg, ...]:
    return tuple((*function.args.posonlyargs, *function.args.args))


def _is_local_name(call: ast.Call, env: Mapping[str, _ExactValue]) -> bool:
    """Whether a call's bare callee name is a local, not a module function."""

    return isinstance(call.func, ast.Name) and call.func.id in env


def _bound_parameters(
    function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
) -> tuple[str, ...]:
    arguments = function.args
    names = [
        argument.arg
        for argument in (
            *arguments.posonlyargs,
            *arguments.args,
            *arguments.kwonlyargs,
        )
    ]
    for argument in (arguments.vararg, arguments.kwarg):
        if argument is not None:
            names.append(argument.arg)
    return tuple(names)


def _only_calls_its_argument(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    call: ast.Call,
    argument: ast.expr,
) -> bool:
    """Whether ``function`` only ever calls what ``call`` passes as ``argument``."""

    if any(isinstance(item, ast.Starred) for item in call.args):
        return False
    if argument in call.args:
        position = call.args.index(argument)
        parameters = _function_parameters(function)
        if position >= len(parameters):
            return False
        name = parameters[position].arg
    else:
        name = next(item.arg or "" for item in call.keywords if item.value is argument)
        if name not in _bound_parameters(function):
            return False
    callees = {
        id(node.func) for node in ast.walk(function) if isinstance(node, ast.Call)
    }
    uses = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and node.id == name
    ]
    return bool(uses) and all(id(node) in callees for node in uses)


def _directly_called_local_functions(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
) -> frozenset[str]:
    """Functions defined inside ``function`` that it only ever calls by name.

    Those are interpreted at each call.  A local function that is also passed
    or returned as a value, or never called, is interpreted where it is
    defined instead, with unknown arguments.  Passing one to another local
    function that only calls it (policyengine-us 2.239's
    ``_eval_ce_chain64(leaf_name, path, year, _eval_int_leaf64)``) is a call
    by name too: it is interpreted at the call inside that function.
    """

    local: dict[str, list[ast.FunctionDef | ast.AsyncFunctionDef]] = {}
    for node in ast.walk(function):
        if (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node is not function
        ):
            local.setdefault(node.name, []).append(node)
    calls = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    callees = {id(call.func) for call in calls}
    handed_on = {
        id(argument)
        for call in calls
        if isinstance(call.func, ast.Name) and call.func.id in local
        for argument in (*call.args, *(keyword.value for keyword in call.keywords))
        if isinstance(argument, ast.Name)
        and argument.id in local
        and all(
            _only_calls_its_argument(receiver, call, argument)
            for receiver in local[call.func.id]
        )
    }
    loads = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id in local
    ]
    called = {node.id for node in loads if id(node) in callees}
    escaping = {
        node.id
        for node in loads
        if id(node) not in callees and id(node) not in handed_on
    }
    return frozenset(called - escaping)


def _plainly_assigned_names(module: _ModuleIR) -> frozenset[str]:
    """Names ``module``'s functions bind by plain assignment and in no other way.

    An assignment inside a ``try`` or ``match`` statement counts as another
    way: the interpreter can reach the code after it without that binding.
    """

    plain: set[str] = set()
    other: set[str] = set()

    def visit(node: ast.AST, guarded: bool) -> None:
        guarded = guarded or isinstance(node, (ast.Try, ast.TryStar, ast.Match))
        if isinstance(node, ast.Assign) and not guarded:
            names = {
                target.id for target in node.targets if isinstance(target, ast.Name)
            }
            plain.update(names)
            for target in node.targets:
                if not isinstance(target, ast.Name):
                    visit(target, guarded)
            visit(node.value, guarded)
            return
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            other.add(node.id)
        elif isinstance(node, ast.arg):
            other.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            other.update(node.names)
        elif isinstance(node, ast.alias):
            other.add((node.asname or node.name).split(".")[0])
        elif isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ) or (
            isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar))
            and node.name
        ):
            other.add(node.name or "")
        for child in ast.iter_child_nodes(node):
            visit(child, guarded)

    for definition in (*module.functions, *module.classes):
        visit(definition, False)
    return frozenset(plain - other)


#: Calls whose result a function fills in place and the interpreter follows.
_FILLED_COLLECTIONS = frozenset({"Counter", "defaultdict"})


def _followed_collections(module: _ModuleIR) -> frozenset[str]:
    """Names of ``Counter``/``defaultdict`` collections whose every use is followed.

    The interpreter sees a collection filled by the function that binds it:
    ``counts.subtract(...)``, ``by_key[key].add(...)``.  It does not carry
    back what a nested function, or a function handed the collection, puts in.
    A name used in any such way is left out, and its collection stays opaque.
    """

    assigned: set[str] = set()
    escaping: set[str] = set()

    def visit_function(function: ast.AST) -> None:
        bound = (
            set(_bound_parameters(function))
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
            else set()
        )
        loads: list[tuple[str, ast.AST]] = []

        def visit(node: ast.AST) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    visit_function(child)
                    continue
                if isinstance(child, ast.Name):
                    if isinstance(child.ctx, ast.Load):
                        loads.append((child.id, node))
                    else:
                        bound.add(child.id)
                visit(child)
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and _source_name(node.value.func) in _FILLED_COLLECTIONS
            ):
                assigned.update(
                    target.id for target in node.targets if isinstance(target, ast.Name)
                )

        visit(function)
        for name, parent in loads:
            if isinstance(parent, ast.Attribute):
                if parent.attr in {"get", "items", "keys", "values"}:
                    continue
                if parent.attr in {"subtract", "update"} and name in bound:
                    continue
            elif isinstance(parent, ast.Subscript):
                if name in bound:
                    continue
            elif isinstance(parent, (ast.BoolOp, ast.Compare, ast.If, ast.UnaryOp)):
                continue
            escaping.add(name)

    for definition in (*module.functions, *module.classes):
        visit_function(definition)
    return frozenset(assigned - escaping)


def _function_bindings(
    modules: Mapping[str, _ModuleIR],
    module_envs: Mapping[str, Mapping[str, _ExactValue]],
) -> tuple[
    dict[_FunctionID, _FunctionIR],
    dict[str, Mapping[str, _FunctionID]],
]:
    functions: dict[_FunctionID, _FunctionIR] = {}
    for module in modules.values():
        for node in module.functions:
            identifier = _FunctionID(module.module_name, node.name)
            functions[identifier] = _FunctionIR(identifier, module, node)

    bindings: dict[str, Mapping[str, _FunctionID]] = {
        module_name: MappingProxyType(
            {
                function.node.name: identifier
                for identifier, function in functions.items()
                if identifier.module_name == module_name
            }
        )
        for module_name in modules
    }
    for _ in range(len(modules) + 1):
        changed = False
        for module_name in sorted(modules):
            module = modules[module_name]
            current: dict[str, _FunctionID] = {}
            for source_module in module.star_imports:
                source_bindings = bindings.get(source_module, {})
                exported = module_envs.get(source_module, {}).get("__all__")
                if isinstance(exported, _SequenceValue) and all(
                    isinstance(item, _StringValue) for item in exported.items
                ):
                    export_names = {
                        item.value
                        for item in exported.items
                        if isinstance(item, _StringValue)
                    }
                else:
                    export_names = {
                        name for name in source_bindings if not name.startswith("_")
                    }
                current.update(
                    (name, identifier)
                    for name, identifier in source_bindings.items()
                    if name in export_names
                )
            for binding in module.imports:
                source_identifier = bindings.get(binding.source_module, {}).get(
                    binding.source_name
                )
                if source_identifier is not None:
                    current[binding.bound_name] = source_identifier
            for function in module.functions:
                current[function.name] = _FunctionID(module_name, function.name)
            if dict(bindings[module_name]) != current:
                bindings[module_name] = MappingProxyType(current)
                changed = True
        if not changed:
            return functions, bindings
    raise RuntimeError("PolicyEngine-US source function imports did not converge.")


def _code_dump(node: ast.AST) -> str:
    """``node``'s code without docstrings, which do not change what it reads."""

    stripped = copy.deepcopy(node)
    for item in ast.walk(stripped):
        if isinstance(
            item, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            body = item.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                item.body = body[1:] or [ast.Pass()]
    return ast.dump(stripped, include_attributes=False)


def _module_assignment(
    modules: Mapping[str, _ModuleIR],
    module_name: str,
    name: str,
    seen: set[tuple[str, str]],
) -> list[str]:
    """The top-level assignment of ``name`` that ``module_name`` sees."""

    if (module_name, name) in seen or module_name not in modules:
        return []
    seen.add((module_name, name))
    module = modules[module_name]
    found: list[str] = []
    for statement in module.tree.body:
        assigned = _assigned_name(statement)
        if assigned is not None and assigned[0] == name:
            found = [f"{module_name}.{name}\n{_code_dump(statement)}"]
    if found:
        return found
    for binding in module.imports:
        if binding.bound_name == name:
            return _module_assignment(
                modules, binding.source_module, binding.source_name, seen
            )
    for source_module in reversed(module.star_imports):
        found = _module_assignment(modules, source_module, name, seen)
        if found:
            return found
    return []


def _local_import_bindings(function: _FunctionIR) -> dict[str, tuple[str, str]]:
    """Names ``function`` binds with ``from ... import`` in its own body."""

    bound: dict[str, tuple[str, str]] = {}
    for node in ast.walk(function.node):
        if not isinstance(node, ast.ImportFrom):
            continue
        source_module = _resolve_import_module(
            function.module.module_name,
            node,
            is_package=function.module.is_package,
        )
        if source_module is None:
            continue
        for alias in node.names:
            if alias.name != "*":
                bound[alias.asname or alias.name] = (source_module, alias.name)
    return bound


def _helper_digest(
    identifier: _FunctionID,
    modules: Mapping[str, _ModuleIR],
    functions: Mapping[_FunctionID, _FunctionIR],
    bindings: Mapping[str, Mapping[str, _FunctionID]],
) -> str:
    """SHA-256 of a helper's code, the package functions it uses and their constants.

    Every function the helper names, directly or through another, and every
    module-level constant those functions read is included, so a helper whose
    reads could change gets a new digest. Names a function imports inside its
    own body count as well.
    """

    parts: set[str] = set()
    seen_constants: set[tuple[str, str]] = set()
    seen: set[_FunctionID] = set()
    pending = [identifier]
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        function = functions.get(current)
        if function is None:
            continue
        parts.add(
            f"{current.module_name}.{current.function_name}\n"
            f"{_code_dump(function.node)}"
        )
        names = bindings.get(current.module_name, {})
        local_imports = _local_import_bindings(function)
        for node in ast.walk(function.node):
            if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
                continue
            if node.id in local_imports:
                source_module, source_name = local_imports[node.id]
                callee = bindings.get(source_module, {}).get(source_name)
                if callee is not None:
                    pending.append(callee)
                else:
                    parts.update(
                        _module_assignment(
                            modules, source_module, source_name, seen_constants
                        )
                    )
                continue
            callee = names.get(node.id)
            if callee is not None:
                pending.append(callee)
                continue
            parts.update(
                _module_assignment(
                    modules, current.module_name, node.id, seen_constants
                )
            )
    return hashlib.sha256("\n\n".join(sorted(parts)).encode()).hexdigest()


class _ConsumerInterpreter:
    """Sequential exact-state interpreter for PolicyEngine consumer receipts."""

    def __init__(
        self,
        modules: Mapping[str, _ModuleIR],
        module_envs: Mapping[str, Mapping[str, _ExactValue]],
        resolver: _ParameterListResolver,
        definitions: Mapping[str, _SourceVariableDefinition],
        *,
        helper_modules: Mapping[str, _ModuleIR] | None = None,
        helper_reviews: Mapping[str, HelperReview] | None = None,
    ) -> None:
        self._modules = modules
        self._module_envs = module_envs
        self._resolver = resolver
        self._definitions = definitions
        self._variable_classes = {
            node.name: (module, node)
            for module in modules.values()
            for node in module.classes
            if _is_policyengine_variable(node)
        }
        self._evaluator = _ExactEvaluator(
            self._variable_class_attribute,
            known_variables=frozenset(definitions),
            source_function_return=lambda call, env, frame: self._call_return_value(
                call, env, frame, None
            ),
        )
        self._helper_modules = MappingProxyType(dict(helper_modules or {}))
        self._helper_reviews = (
            POLICYENGINE_US_HELPER_REVIEWS
            if helper_reviews is None
            else MappingProxyType(dict(helper_reviews))
        )
        functions, bindings = _function_bindings(
            {**modules, **self._helper_modules},
            module_envs,
        )
        # Formula-module functions are interpreted; package helpers outside
        # ``variables/`` are bound by name and answered from their reviews.
        self._functions = {
            identifier: function
            for identifier, function in functions.items()
            if identifier.module_name in modules
        }
        self._bindings = {
            module_name: MappingProxyType(
                {
                    name: identifier
                    for name, identifier in names.items()
                    if identifier.module_name in modules
                }
            )
            for module_name, names in bindings.items()
            if module_name in modules
        }
        self._all_functions = functions
        self._helper_bindings = {
            module_name: MappingProxyType(
                {
                    name: identifier
                    for name, identifier in names.items()
                    if identifier.module_name in self._helper_modules
                }
            )
            for module_name, names in bindings.items()
        }
        self._all_bindings = bindings
        self._checked_helpers: set[_FunctionID] = set()
        self.reviewed_helpers: set[str] = set()
        self._helper_digests: dict[_FunctionID, str] = {}
        self._local_calls: set[tuple[int, object]] = set()
        # The arguments of every active call to each local function, outermost
        # first, and per-module facts about the names its functions bind.
        self._local_call_arguments: dict[int, list[Mapping[str, _ExactValue]]] = {}
        self._plain_names: dict[str, frozenset[str]] = {}
        self._followed_names: dict[str, frozenset[str]] = {}
        self._local_call_cache: dict[tuple[object, ...], _ExactValue | None] = {}
        self._receipts: dict[str, set[ConsumerReceipt]] = {}
        self._helper_receipts: dict[str, set[ConsumerReceipt]] = {}
        # What reaches each queued helper context: a variable's formula (its
        # name) or another helper context, and what each context read.
        self._context_callers: dict[_FunctionContext, set[str | _FunctionContext]] = {}
        self._context_receipts: dict[
            _FunctionContext, set[tuple[str, ConsumerReceipt]]
        ] = {}
        self._queue: list[_FunctionContext] = []
        self._seen_contexts: set[_FunctionContext] = set()
        self._return_values: dict[_FunctionContext, _ExactValue] = {}
        self._returning: set[_FunctionContext] = set()

    def run(self) -> Mapping[str, tuple[ConsumerReceipt, ...]]:
        for module_name in sorted(self._modules):
            module = self._modules[module_name]
            for function in module.functions:
                args = tuple(
                    self._root_argument(argument.arg)
                    for argument in _function_parameters(function)
                )
                self._analyze_function(
                    module=module,
                    function=function,
                    consumer=function.name,
                    owner_name=None,
                    args=args,
                    keywords=(),
                    defer_unresolved_sinks=True,
                    enqueue_helpers=False,
                )
            for owner in module.classes:
                if not _is_policyengine_variable(owner):
                    continue
                self._scan_class_attributes(module, owner)
                for function in owner.body:
                    if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        args = tuple(
                            _StringValue(owner.name)
                            if function.name == "calculate_output"
                            and argument.arg == "variable_name"
                            else self._root_argument(argument.arg)
                            for argument in _function_parameters(function)
                        )
                        self._analyze_function(
                            module=module,
                            function=function,
                            consumer=owner.name,
                            owner_name=owner.name,
                            args=args,
                            keywords=(),
                        )

        queue_index = 0
        while queue_index < len(self._queue):
            context = self._queue[queue_index]
            queue_index += 1
            function = self._functions[context.identifier]
            self._analyze_function(
                module=function.module,
                function=function.node,
                consumer=function.node.name,
                owner_name=None,
                args=context.args,
                keywords=context.keywords,
                apply_defaults=context.apply_defaults,
                context=context,
            )
        self._attribute_helper_reads()
        return MappingProxyType(
            {target: tuple(sorted(items)) for target, items in self._receipts.items()}
        )

    @property
    def helper_consumers(self) -> Mapping[str, tuple[ConsumerReceipt, ...]]:
        """Helper reads under their calling variables (after :meth:`run`)."""

        return MappingProxyType(
            {
                target: tuple(sorted(items))
                for target, items in self._helper_receipts.items()
            }
        )

    def _attribute_helper_reads(self) -> None:
        """Record each formula-module helper's reads under its callers.

        The queue interprets a helper once per distinct call context, under
        the helper's own name, which no variable's dependency graph follows.
        Every variable whose formula reaches that context, directly or
        through other helpers' contexts, reads what the context reads, so
        each such receipt is recorded again under each such variable, at the
        same site, in ``helper_consumers``. A variable's read of itself is
        skipped, as in its own formula.
        """

        for context, items in self._context_receipts.items():
            variables: set[str] = set()
            seen = {context}
            pending = [context]
            while pending:
                for caller in self._context_callers.get(pending.pop(), ()):
                    if isinstance(caller, _FunctionContext):
                        if caller not in seen:
                            seen.add(caller)
                            pending.append(caller)
                    elif caller in self._definitions:
                        variables.add(caller)
            for variable in variables:
                for target, receipt in items:
                    if target != variable:
                        self._helper_receipts.setdefault(target, set()).add(
                            replace(receipt, consumer=variable)
                        )

    @staticmethod
    def _root_argument(name: str) -> _ExactValue:
        if name in _ENTITY_CALL_NAMES:
            return _EntityValue(name)
        if name in {"period", "parameters"}:
            return _OpaqueValue(name)
        return _unknown(f"root-argument:{name}")

    def _frame(self, module: _ModuleIR, consumer: str) -> _EvaluationFrame:
        return _EvaluationFrame(
            module=module,
            module_env=self._module_envs[module.module_name],
            resolver=self._resolver,
            consumer=consumer,
            helper_bindings=self._helper_bindings.get(module.module_name, {}),
            source_bindings=self._bindings.get(module.module_name, {}),
        )

    def _class_list_value(
        self,
        module: _ModuleIR,
        owner: ast.ClassDef,
        expression: ast.expr,
    ) -> _ExactValue:
        """A class body's ``adds``/``subtracts`` value: names or a parameter path."""

        if (
            isinstance(expression, ast.Constant)
            and isinstance(expression.value, str)
            and "." in expression.value
        ):
            return self._resolver.resolve(
                tuple(expression.value.split(".")),
                source_path=module.source_path,
                line=expression.lineno,
                consumer=owner.name,
            )
        return self._evaluator.evaluate(expression, {}, self._frame(module, owner.name))

    def _variable_class_attribute(
        self,
        name: str,
        attribute: str,
        line: int,
        default: _ExactValue | None = None,
    ) -> _ExactValue:
        """``get_variable(name).adds``/``.subtracts``/``.entity``/``.defined_for`` from source.

        A variable the inventory does not define stays unknown, so a read it
        names fails closed. For a defined variable class that omits ``adds`` /
        ``subtracts`` / ``defined_for``, 3-argument ``getattr(v, attr, default)``
        returns ``default``, and ``v.adds`` / ``v.subtracts`` /
        ``v.defined_for`` is ``None``, as Core's ``Variable`` sets it
        (policyengine-us 2.239's ``income_amount`` follows ``variable.adds``
        down to a variable that has none). A class that could get its lists
        some other way, from a second base or a statement other than a plain
        assignment, stays unknown.
        """

        located = self._variable_classes.get(name)
        if located is None:
            return _unknown(f"variable-class:{name}:{line}")
        if attribute == "entity":
            return _VariableEntityValue(self._definitions[name].metadata.entity)
        module, owner = located
        for statement in owner.body:
            assigned = _assigned_name(statement)
            if assigned is not None and assigned[0] == attribute:
                if attribute == "defined_for":
                    expr = assigned[1]
                    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
                        return _StringValue(expr.value)
                    if (
                        isinstance(expr, ast.Attribute)
                        and isinstance(expr.value, ast.Name)
                        and expr.value.id == "StateCode"
                    ):
                        return _StringValue(expr.attr)
                    return _GENERIC_OPAQUE
                return self._class_list_value(module, owner, assigned[1])
        if default is not None:
            return default
        if attribute == "defined_for" or not (
            len(owner.bases) > 1
            or any(
                isinstance(node, ast.Name) and node.id == attribute
                for statement in owner.body
                if not isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef))
                for node in ast.walk(statement)
            )
        ):
            return _NONE_VALUE
        return _unknown(f"variable-class-attribute:{name}.{attribute}:{line}")

    def _scan_class_attributes(
        self,
        module: _ModuleIR,
        owner: ast.ClassDef,
    ) -> None:
        frame = self._frame(module, owner.name)
        for statement in owner.body:
            assigned = _assigned_name(statement)
            if assigned is None:
                continue
            name, expression = assigned
            if name in {"adds", "subtracts"}:
                value = self._class_list_value(module, owner, expression)
                self._record_receipts(
                    value,
                    expression=expression,
                    base_kind=name,
                    module=module,
                    consumer=owner.name,
                    owner_name=owner.name,
                    frame=frame,
                    receiver_entity=self._definitions[owner.name].metadata.entity,
                    aggregation_entity=(self._definitions[owner.name].metadata.entity),
                )
            elif (
                name == "defined_for"
                and isinstance(expression, ast.Constant)
                and isinstance(expression.value, str)
            ):
                self._record_receipts(
                    _StringValue(expression.value),
                    expression=expression,
                    base_kind="defined_for",
                    module=module,
                    consumer=owner.name,
                    owner_name=owner.name,
                    frame=frame,
                )
            else:
                self._scan_class_attribute_calls(module, owner, expression, frame)

    def _scan_class_attribute_calls(
        self,
        module: _ModuleIR,
        owner: ast.ClassDef,
        expression: ast.expr,
        frame: _EvaluationFrame,
    ) -> None:
        """Record helper factories a class body calls (``formula = f(...)``).

        ``all_of_variables([...])`` and ``sum_among_non_dependents(name)``
        build the variable's formula from variable names.  A class-body call
        to a formula-module function would build one the index cannot see, so
        it fails closed.
        """

        for node in ast.walk(expression):
            if not isinstance(node, ast.Call):
                continue
            helpers = self._package_helpers(node, {}, frame)
            if helpers:
                for helper in helpers:
                    self._record_package_helper(
                        helper,
                        node,
                        {},
                        frame,
                        owner.name,
                        self._definitions[owner.name].metadata.entity,
                    )
            elif self._helper_identifiers(node, frame):
                self._raise_unresolved(node, frame)

    def _analyze_function(
        self,
        *,
        module: _ModuleIR,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        consumer: str,
        owner_name: str | None,
        args: tuple[_ExactValue, ...],
        keywords: tuple[tuple[str, _ExactValue], ...],
        defer_unresolved_sinks: bool = False,
        enqueue_helpers: bool = True,
        apply_defaults: bool = False,
        context: _FunctionContext | None = None,
    ) -> list[_Flow]:
        """Interpret ``function`` for one set of arguments.

        With ``apply_defaults`` (a call context that names its arguments
        exactly), a parameter the call omits takes its declared default,
        evaluated in the module's scope as Python does; otherwise it is an
        unknown root argument. ``context`` is the queued helper call being
        interpreted, whose reads its callers inherit.
        """

        frame = _EvaluationFrame(
            module=module,
            module_env=self._module_envs[module.module_name],
            resolver=self._resolver,
            consumer=consumer,
            defer_unresolved_sinks=defer_unresolved_sinks,
            enqueue_helpers=enqueue_helpers,
            called_local_functions=_directly_called_local_functions(function),
            context=context,
            helper_bindings=self._helper_bindings.get(module.module_name, {}),
            source_bindings=self._bindings.get(module.module_name, {}),
        )
        env: dict[str, _ExactValue] = {}
        parameters = _function_parameters(function)
        keyword_values = dict(keywords)
        defaults = function.args.defaults
        first_default = len(parameters) - len(defaults)
        for index, parameter in enumerate(parameters):
            if index < len(args):
                env[parameter.arg] = args[index]
            elif parameter.arg in keyword_values:
                env[parameter.arg] = keyword_values[parameter.arg]
            elif apply_defaults and index >= first_default:
                env[parameter.arg] = self._evaluator.evaluate(
                    defaults[index - first_default], {}, frame
                )
            else:
                env[parameter.arg] = self._root_argument(parameter.arg)
        for parameter, default in zip(
            function.args.kwonlyargs, function.args.kw_defaults, strict=True
        ):
            if parameter.arg in keyword_values:
                env[parameter.arg] = keyword_values[parameter.arg]
            elif apply_defaults and default is not None:
                env[parameter.arg] = self._evaluator.evaluate(default, {}, frame)
            else:
                env[parameter.arg] = self._root_argument(parameter.arg)
        return self._analyze_block(
            function.body,
            [_Flow(env)],
            frame=frame,
            owner_name=owner_name,
        )

    def _analyze_block(
        self,
        statements: list[ast.stmt],
        flows: list[_Flow],
        *,
        frame: _EvaluationFrame,
        owner_name: str | None,
    ) -> list[_Flow]:
        current = self._dedupe_flows(flows, frame)
        for statement in statements:
            normal = [flow for flow in current if flow.signal == "normal"]
            stopped = [flow for flow in current if flow.signal != "normal"]
            if not normal:
                break
            if isinstance(statement, ast.If):
                body_in: list[_Flow] = []
                orelse_in: list[_Flow] = []
                for flow in normal:
                    self._scan_expression(statement.test, flow.env, frame, owner_name)
                    truth = _truth(
                        self._evaluator.evaluate(statement.test, flow.env, frame)
                    )
                    if truth is True:
                        body_in.append(_Flow(dict(flow.env)))
                    elif truth is False:
                        orelse_in.append(_Flow(dict(flow.env)))
                    else:
                        body_in.append(
                            _Flow(self._narrow_positive_test(statement.test, flow.env))
                        )
                        orelse_in.append(
                            _Flow(self._narrow_negative_test(statement.test, flow.env))
                        )
                next_flows: list[_Flow] = list(stopped)
                if body_in:
                    next_flows.extend(
                        self._analyze_block(
                            statement.body,
                            body_in,
                            frame=frame,
                            owner_name=owner_name,
                        )
                    )
                if orelse_in:
                    next_flows.extend(
                        self._analyze_block(
                            statement.orelse,
                            orelse_in,
                            frame=frame,
                            owner_name=owner_name,
                        )
                    )
                current = self._dedupe_flows(next_flows, frame)
                continue
            if isinstance(statement, ast.Try):
                branches = [
                    self._analyze_block(
                        statement.body,
                        [_Flow(dict(flow.env)) for flow in normal],
                        frame=frame,
                        owner_name=owner_name,
                    )
                ]
                for handler in statement.handlers:
                    branches.append(
                        self._analyze_block(
                            handler.body,
                            [_Flow(dict(flow.env)) for flow in normal],
                            frame=frame,
                            owner_name=owner_name,
                        )
                    )
                merged = [flow for branch in branches for flow in branch]
                if statement.finalbody:
                    merged = self._analyze_block(
                        statement.finalbody,
                        merged,
                        frame=frame,
                        owner_name=owner_name,
                    )
                current = self._dedupe_flows([*stopped, *merged], frame)
                continue
            if isinstance(statement, (ast.With, ast.AsyncWith)):
                for flow in normal:
                    for item in statement.items:
                        self._scan_expression(
                            item.context_expr, flow.env, frame, owner_name
                        )
                body_out = self._analyze_block(
                    statement.body,
                    [_Flow(dict(flow.env)) for flow in normal],
                    frame=frame,
                    owner_name=owner_name,
                )
                current = self._dedupe_flows([*stopped, *body_out], frame)
                continue
            if isinstance(statement, ast.While):
                for flow in normal:
                    self._scan_expression(statement.test, flow.env, frame, owner_name)
                body_out = self._analyze_block(
                    statement.body,
                    [_Flow(dict(flow.env)) for flow in normal],
                    frame=frame,
                    owner_name=owner_name,
                )
                current = self._dedupe_flows([*stopped, *normal, *body_out], frame)
                continue
            next_flows = list(stopped)
            for flow in normal:
                next_flows.extend(
                    self._analyze_statement(
                        statement,
                        flow,
                        frame=frame,
                        owner_name=owner_name,
                    )
                )
            current = self._dedupe_flows(next_flows, frame)
        return current

    def _analyze_statement(
        self,
        statement: ast.stmt,
        flow: _Flow,
        *,
        frame: _EvaluationFrame,
        owner_name: str | None,
    ) -> list[_Flow]:
        env = flow.env
        if isinstance(statement, (ast.Assign, ast.AnnAssign)):
            expression = statement.value
            if expression is None:
                return [flow]
            self._scan_expression(expression, env, frame, owner_name)
            value = self._evaluator.evaluate(expression, env, frame)
            if isinstance(expression, ast.Call) and isinstance(value, _OpaqueValue):
                returned = self._call_return_value(expression, env, frame, owner_name)
                if returned is not None:
                    value = returned
            updated = dict(env)
            targets = (
                statement.targets
                if isinstance(statement, ast.Assign)
                else [statement.target]
            )
            if (
                isinstance(expression, ast.Call)
                and _source_name(expression.func) in _FILLED_COLLECTIONS
                and not all(
                    isinstance(target, ast.Name)
                    and target.id in self._followed_collections(frame.module)
                    for target in targets
                )
            ):
                value = _GENERIC_OPAQUE
            for target in targets:
                if not self._assign_value(target, value, updated, frame):
                    self._assign_unknown(target, updated, statement.lineno)
            return [_Flow(updated)]
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            updated = dict(env)
            updated[statement.name] = _local_function(
                statement,
                closure=_closure_bindings(statement, env),
                defined_in=f"{frame.module.module_name}.{frame.consumer}",
            )
            if statement.name not in frame.called_local_functions:
                self._analyze_local_function(
                    statement,
                    {
                        name: _unknown(f"local-argument:{name}")
                        for name in _bound_parameters(statement)
                    },
                    updated,
                    frame,
                    owner_name,
                )
            return [_Flow(updated)]
        if isinstance(statement, ast.AugAssign):
            self._scan_expression(statement.value, env, frame, owner_name)
            previous = self._evaluator.evaluate(statement.target, env, frame)
            value = self._evaluator.evaluate(statement.value, env, frame)
            if isinstance(statement.op, ast.Add):
                updated_value = _combine_values(previous, value, "add")
            elif isinstance(statement.op, ast.Sub):
                updated_value = _combine_values(previous, value, "subtract")
            else:
                updated_value = _GENERIC_OPAQUE
            updated = dict(env)
            if not self._assign_value(statement.target, updated_value, updated, frame):
                self._assign_unknown(statement.target, updated, statement.lineno)
            return [_Flow(updated)]
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            updated = dict(env)
            self._bind_local_import(statement, updated, frame)
            return [_Flow(updated)]
        if isinstance(statement, ast.Expr):
            self._scan_expression(statement.value, env, frame, owner_name)
            return [
                _Flow(
                    self._apply_mutation(statement.value, env, frame),
                )
            ]
        if isinstance(statement, ast.If):
            self._scan_expression(statement.test, env, frame, owner_name)
            truth = _truth(self._evaluator.evaluate(statement.test, env, frame))
            if truth is True:
                return self._analyze_block(
                    statement.body,
                    [_Flow(dict(env))],
                    frame=frame,
                    owner_name=owner_name,
                )
            if truth is False:
                return self._analyze_block(
                    statement.orelse,
                    [_Flow(dict(env))],
                    frame=frame,
                    owner_name=owner_name,
                )
            body_env = self._narrow_positive_test(statement.test, env)
            return [
                *self._analyze_block(
                    statement.body,
                    [_Flow(body_env)],
                    frame=frame,
                    owner_name=owner_name,
                ),
                *self._analyze_block(
                    statement.orelse,
                    [_Flow(dict(env))],
                    frame=frame,
                    owner_name=owner_name,
                ),
            ]
        if isinstance(statement, (ast.For, ast.AsyncFor)):
            return self._analyze_for(statement, flow, frame, owner_name)
        if isinstance(statement, ast.While):
            self._scan_expression(statement.test, env, frame, owner_name)
            return [
                _Flow(dict(env)),
                *self._analyze_block(
                    statement.body,
                    [_Flow(dict(env))],
                    frame=frame,
                    owner_name=owner_name,
                ),
            ]
        if isinstance(statement, (ast.Return, ast.Yield, ast.YieldFrom)):
            value = getattr(statement, "value", None)
            if value is not None:
                self._scan_expression(value, env, frame, owner_name)
            returned = (
                self._evaluator.evaluate(value, env, frame)
                if value is not None
                else _NONE_VALUE
            )
            if not isinstance(statement, ast.Return):
                returned = _unknown(f"yield:{statement.lineno}")
                return [_Flow(dict(env), "return", returned)]
            return [_Flow({}, "return", returned)]
        if isinstance(statement, ast.Break):
            return [_Flow(dict(env), "break")]
        if isinstance(statement, ast.Continue):
            return [_Flow(dict(env), "continue")]
        if isinstance(statement, (ast.With, ast.AsyncWith)):
            for item in statement.items:
                self._scan_expression(item.context_expr, env, frame, owner_name)
            return self._analyze_block(
                statement.body,
                [_Flow(dict(env))],
                frame=frame,
                owner_name=owner_name,
            )
        if isinstance(statement, ast.Try):
            branches = [
                self._analyze_block(
                    statement.body,
                    [_Flow(dict(env))],
                    frame=frame,
                    owner_name=owner_name,
                )
            ]
            branches.extend(
                self._analyze_block(
                    handler.body,
                    [_Flow(dict(env))],
                    frame=frame,
                    owner_name=owner_name,
                )
                for handler in statement.handlers
            )
            merged = [flow for branch in branches for flow in branch]
            if statement.finalbody:
                merged = self._analyze_block(
                    statement.finalbody,
                    merged,
                    frame=frame,
                    owner_name=owner_name,
                )
            return merged
        return [flow]

    def _followed_collections(self, module: _ModuleIR) -> frozenset[str]:
        if module.module_name not in self._followed_names:
            self._followed_names[module.module_name] = _followed_collections(module)
        return self._followed_names[module.module_name]

    def _is_never_bound(
        self,
        expression: ast.expr,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> bool:
        """Whether a loop's iterable is a local list this path never assigned.

        Python raises there, so the path ends.  Two tests that always agree at
        run time (``if not reformed: terms = []`` and, later, ``if not
        reformed: for term in terms:``) leave such a path when the index can't
        decide them.  It applies only to a name the module's functions bind by
        plain assignment and in no other way, so a binding the interpreter
        doesn't model still fails closed.

        policyengine-us 2.239's ``is_medicaid_ltss_income_eligible`` loops four
        times over ``_cross_ent_int_terms`` and two lists like it, which a
        nested function fills.  A nested function's appends are not carried
        back to the function around it, so the index records nothing at those
        four loops.  No read is lost: the nested function appends either a
        name from the interest and dividend lists the formula also reads
        directly, or a name it has just read itself.
        """

        if not isinstance(expression, ast.Name):
            return False
        name = expression.id
        if (
            name in env
            or name in frame.module_env
            or name in frame.source_bindings
            or name in frame.helper_bindings
        ):
            return False
        module = frame.module
        if module.module_name not in self._plain_names:
            self._plain_names[module.module_name] = _plainly_assigned_names(module)
        return name in self._plain_names[module.module_name]

    def _loop_iterable(
        self,
        expression: ast.expr,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        owner_name: str | None,
    ) -> _ExactValue:
        """What a ``for`` statement visits.

        A call to a local or formula-module function is followed for the list
        it returns (``for name in _expand(names):``), and a parameter folder
        visits its children's names.
        """

        value = self._evaluator.evaluate(expression, env, frame)
        if isinstance(expression, ast.Call) and isinstance(value, _OpaqueValue):
            returned = self._call_return_value(expression, env, frame, owner_name)
            if returned is not None:
                value = returned
        if isinstance(value, _ParameterPathValue):
            names = self._resolver.child_names(value.parts)
            if names is not None:
                return names
        return _materialize_value(value, frame=frame, line=expression.lineno)

    def _analyze_for(
        self,
        statement: ast.For | ast.AsyncFor,
        flow: _Flow,
        frame: _EvaluationFrame,
        owner_name: str | None,
    ) -> list[_Flow]:
        if self._is_never_bound(statement.iter, flow.env, frame):
            return []
        self._scan_expression(statement.iter, flow.env, frame, owner_name)
        iterable = self._loop_iterable(statement.iter, flow.env, frame, owner_name)
        results: list[_Flow] = []
        alternatives = _alternatives(iterable)
        non_none = tuple(value for value in alternatives if value != _NONE_VALUE)
        if non_none and all(isinstance(value, _SequenceValue) for value in non_none):
            alternatives = non_none
        elif any(not isinstance(value, _SequenceValue) for value in alternatives):
            alternatives = (_SequenceValue((_unknown(f"loop:{statement.lineno}"),)),)
        for alternative in alternatives:
            assert isinstance(alternative, _SequenceValue)
            active = [_Flow(dict(flow.env))]
            stopped: list[_Flow] = []
            for item in alternative.items:
                iteration: list[_Flow] = []
                for current in active:
                    if alternative.subset:
                        # A widened subset sequence's elements are optional: an
                        # earlier item may be absent at runtime, so a ``break``
                        # or ``return`` on one candidate must not prevent later
                        # candidates from executing.
                        iteration.append(_Flow(dict(current.env)))
                    bound = dict(current.env)
                    if not _bind_target(statement.target, item, bound):
                        self._assign_unknown(
                            statement.target, bound, statement.target.lineno
                        )
                    body_flows = self._analyze_block(
                        statement.body,
                        [_Flow(bound)],
                        frame=frame,
                        owner_name=owner_name,
                    )
                    for body_flow in body_flows:
                        if body_flow.signal == "break":
                            stopped.append(_Flow(body_flow.env))
                        elif body_flow.signal == "continue":
                            iteration.append(_Flow(body_flow.env))
                        elif body_flow.signal == "return":
                            stopped.append(body_flow)
                        else:
                            iteration.append(body_flow)
                active = self._dedupe_flows(iteration, frame)
            if statement.orelse:
                active = self._analyze_block(
                    statement.orelse,
                    active,
                    frame=frame,
                    owner_name=owner_name,
                )
            results.extend((*active, *stopped))
        return results

    def _scan_expression(
        self,
        expression: ast.expr,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        owner_name: str | None,
        aggregation_entity: str = "",
    ) -> None:
        if isinstance(
            expression, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)
        ):
            self._scan_comprehension(
                expression,
                env,
                frame,
                owner_name,
                aggregation_entity,
            )
            return
        if isinstance(expression, ast.Lambda):
            # Whatever the body reads is read by the enclosing consumer; the
            # parameters are unknown, so a read named by one fails closed.
            lambda_env = dict(env)
            for parameter in _bound_parameters(expression):
                lambda_env[parameter] = _unknown(f"lambda-argument:{parameter}")
            self._scan_expression(
                expression.body,
                lambda_env,
                frame,
                owner_name,
                aggregation_entity,
            )
            return
        if isinstance(expression, ast.IfExp):
            for part, part_env in (
                (expression.test, env),
                (expression.body, self._narrow_test(expression.test, env, True)),
                (expression.orelse, self._narrow_test(expression.test, env, False)),
            ):
                self._scan_expression(
                    part, part_env, frame, owner_name, aggregation_entity
                )
            return
        if isinstance(expression, ast.BoolOp):
            # Python runs a later operand only when every earlier one lets it:
            # true before ``and``, false before ``or``.  ``source not in names
            # and person(source, period)`` therefore reads no listed name.
            continues = isinstance(expression.op, ast.And)
            for operand in expression.values:
                self._scan_expression(
                    operand, env, frame, owner_name, aggregation_entity
                )
                if _truth(self._evaluator.evaluate(operand, env, frame)) is (
                    not continues
                ):
                    return
                env = self._narrow_test(operand, env, continues)
            return
        if isinstance(expression, ast.Call):
            function_name = _source_name(expression.func)
            callee = self._evaluator.evaluate(expression.func, env, frame)
            nested_aggregation_entity = aggregation_entity
            if (
                isinstance(expression.func, ast.Attribute)
                and expression.func.attr in _ENTITY_AGGREGATION_METHODS
            ):
                aggregation_receiver = self._evaluator.evaluate(
                    expression.func.value,
                    env,
                    frame,
                )
                if isinstance(aggregation_receiver, _EntityValue):
                    nested_aggregation_entity = aggregation_receiver.name
            if (
                function_name in _ENTITY_CALL_NAMES or isinstance(callee, _EntityValue)
            ) and expression.args:
                receiver_entity = (
                    callee.name
                    if isinstance(callee, _EntityValue)
                    else function_name or ""
                )
                self._record_expression(
                    expression.args[0],
                    env=env,
                    frame=frame,
                    owner_name=owner_name,
                    base_kind="entity_call",
                    receiver_entity=receiver_entity,
                    aggregation_entity=aggregation_entity,
                )
            elif isinstance(expression.func, ast.Name) and function_name in {
                "add",
                "subtract",
            }:
                variable_expression = (
                    expression.args[2]
                    if len(expression.args) >= 3
                    else next(
                        (
                            keyword.value
                            for keyword in expression.keywords
                            if keyword.arg == "variables"
                        ),
                        None,
                    )
                )
                if variable_expression is None:
                    self._raise_unresolved(expression, frame)
                receiver = (
                    self._evaluator.evaluate(expression.args[0], env, frame)
                    if expression.args
                    else _unknown(f"receiver:{expression.lineno}")
                )
                self._record_expression(
                    variable_expression,
                    env=env,
                    frame=frame,
                    owner_name=owner_name,
                    base_kind=function_name,
                    receiver_entity=(
                        receiver.name if isinstance(receiver, _EntityValue) else ""
                    ),
                    aggregation_entity=(
                        receiver.name if isinstance(receiver, _EntityValue) else ""
                    ),
                )
            elif package_helpers := self._package_helpers(expression, env, frame):
                for package_helper in package_helpers:
                    self._record_package_helper(
                        package_helper,
                        expression,
                        env,
                        frame,
                        owner_name,
                        aggregation_entity,
                    )
                for local_fn in _alternatives(callee):
                    if isinstance(local_fn, _LocalFunctionValue):
                        self._call_local_function(
                            local_fn, expression, env, frame, owner_name
                        )
            elif any(
                isinstance(alt, _LocalFunctionValue) for alt in _alternatives(callee)
            ):
                for local_fn in _alternatives(callee):
                    if isinstance(local_fn, _LocalFunctionValue):
                        self._call_local_function(
                            local_fn, expression, env, frame, owner_name
                        )
            elif (
                isinstance(expression.func, ast.Attribute)
                and expression.func.attr in _SIMULATION_READ_METHODS
            ):
                self._record_simulation_read(expression, env, frame, owner_name)
            else:
                helper_argument = _REFERENCE_HELPER_ARGUMENTS.get(function_name or "")
                if helper_argument is not None and len(expression.args) > (
                    helper_argument
                ):
                    self._record_expression(
                        expression.args[helper_argument],
                        env=env,
                        frame=frame,
                        owner_name=owner_name,
                        base_kind="helper_call",
                        aggregation_entity=aggregation_entity,
                    )
            self._enqueue_helper(expression, env, frame)
        else:
            nested_aggregation_entity = aggregation_entity
        for child in ast.iter_child_nodes(expression):
            if isinstance(child, ast.expr):
                self._scan_expression(
                    child,
                    env,
                    frame,
                    owner_name,
                    nested_aggregation_entity,
                )

    def _scan_comprehension(
        self,
        expression: ast.ListComp | ast.SetComp | ast.GeneratorExp | ast.DictComp,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        owner_name: str | None,
        aggregation_entity: str = "",
    ) -> None:
        states: list[dict[str, _ExactValue]] = [dict(env)]
        for generator in expression.generators:
            expanded: list[dict[str, _ExactValue]] = []
            for state in states:
                self._scan_expression(
                    generator.iter,
                    state,
                    frame,
                    owner_name,
                    aggregation_entity,
                )
                iterable = _materialize_value(
                    self._evaluator.evaluate(generator.iter, state, frame),
                    frame=frame,
                    line=generator.iter.lineno,
                )
                for sequence in _alternatives(iterable):
                    if not isinstance(sequence, _SequenceValue):
                        sequence = _SequenceValue(
                            (_unknown(f"comprehension:{generator.iter.lineno}"),)
                        )
                    for item in sequence.items:
                        bound = dict(state)
                        if not _bind_target(generator.target, item, bound):
                            self._assign_unknown(
                                generator.target,
                                bound,
                                generator.target.lineno,
                            )
                        include = True
                        for condition in generator.ifs:
                            self._scan_expression(
                                condition,
                                bound,
                                frame,
                                owner_name,
                                aggregation_entity,
                            )
                            truth = _truth(
                                self._evaluator.evaluate(condition, bound, frame)
                            )
                            if truth is False:
                                include = False
                                break
                        if include:
                            expanded.append(bound)
            states = expanded
        # A dict comprehension reads through its key and value as a list
        # comprehension does through its element.
        elements = (
            (expression.key, expression.value)
            if isinstance(expression, ast.DictComp)
            else (expression.elt,)
        )
        for state in states:
            for element in elements:
                self._scan_expression(
                    element,
                    state,
                    frame,
                    owner_name,
                    aggregation_entity,
                )

    def _call_local_function(
        self,
        function: _LocalFunctionValue,
        call: ast.Call,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        owner_name: str | None,
    ) -> _ExactValue | None:
        """Interpret a local function's body for one call, in the caller's scope."""

        node = function.node
        parameters = _bound_parameters(node)
        bound: dict[str, _ExactValue] = {
            name: _unknown(f"local-argument:{name}") for name in parameters
        }
        if any(isinstance(argument, ast.Starred) for argument in call.args) or any(
            keyword.arg is None for keyword in call.keywords
        ):
            self._raise_unresolved(call, frame)
        positional = (*node.args.posonlyargs, *node.args.args)
        for argument, value in zip(positional, call.args, strict=False):
            bound[argument.arg] = self._evaluator.evaluate(value, env, frame)
        if node.args.vararg is not None:
            # ``def supplied(*variables)`` takes the call's remaining arguments.
            bound[node.args.vararg.arg] = _SequenceValue(
                tuple(
                    self._evaluator.evaluate(value, env, frame)
                    for value in call.args[len(positional) :]
                )
            )
        for keyword in call.keywords:
            if keyword.arg in bound:
                bound[keyword.arg] = self._evaluator.evaluate(keyword.value, env, frame)
        # Called from another consumer (it was passed there as an argument),
        # the function reads its defining scope's names, not the caller's.
        scope = env
        if function.closure and function.defined_in != (
            f"{frame.module.module_name}.{frame.consumer}"
        ):
            scope = {**env, **dict(function.closure)}
        return self._analyze_local_function(node, bound, scope, frame, owner_name)

    def _local_return_value(
        self,
        function: _LocalFunctionValue,
        call: ast.Call,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        owner_name: str | None,
    ) -> _ExactValue | None:
        """What a local function returns for this call's exact arguments."""

        if any(isinstance(argument, ast.Starred) for argument in call.args) or any(
            keyword.arg is None for keyword in call.keywords
        ):
            return None
        return self._call_local_function(function, call, env, frame, owner_name)

    @classmethod
    def _local_call_value_key(cls, value: _ExactValue) -> object:
        """Cache key preserving exact sequence order while collapsing widened subsets."""

        if isinstance(value, _SequenceValue):
            if value.subset:
                return (
                    "seq-subset",
                    value.set_like,
                    frozenset(cls._local_call_value_key(item) for item in value.items),
                )
            return (
                "seq",
                value.set_like,
                tuple(cls._local_call_value_key(item) for item in value.items),
            )
        if isinstance(value, _MapValue):
            return (
                "map",
                tuple(
                    (key, cls._local_call_value_key(item)) for key, item in value.items
                ),
            )
        if isinstance(value, _AlternativeValue):
            return (
                "alt",
                frozenset(cls._local_call_value_key(item) for item in value.values),
            )
        if isinstance(value, _BoolValue):
            return ("bool", value.value)
        if isinstance(value, _IntValue):
            return ("int", value.value)
        return _value_identity(value)

    @staticmethod
    def _widen_recursive_argument(
        outer: _ExactValue | None,
        value: _ExactValue,
    ) -> _ExactValue:
        """Bound an argument a recursive local function extends at every call.

        ``_collect(adds, chain + (step,))`` passes a longer tuple each time, so
        no call would ever equal an active one.  A sequence that extends the
        active call's becomes some subset of both calls' distinct items, which
        stops growing once every item has been seen.
        """

        if outer is None or not (
            _is_every_alternative(outer, _SequenceValue)
            and _is_every_alternative(value, _SequenceValue)
        ):
            return value
        before = [v for v in _alternatives(outer) if isinstance(v, _SequenceValue)]
        after = [v for v in _alternatives(value) if isinstance(v, _SequenceValue)]
        if not any(
            len(new.items) > len(old.items) and set(old.items) <= set(new.items)
            for old in before
            for new in after
        ):
            return value
        return _SequenceValue(
            tuple(dict.fromkeys(item for v in (*before, *after) for item in v.items)),
            subset=True,
        )

    def _analyze_local_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        arguments: Mapping[str, _ExactValue],
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        owner_name: str | None,
    ) -> _ExactValue | None:
        active = self._local_call_arguments.setdefault(id(node), [])
        if active:
            arguments = {
                name: self._widen_recursive_argument(active[-1].get(name), value)
                for name, value in arguments.items()
            }
        arg_key = tuple(
            (name, self._local_call_value_key(value))
            for name, value in sorted(arguments.items())
        )
        active_key = (id(node), arg_key)
        if active_key in self._local_calls:
            # The same call is already being interpreted further up (a
            # recursive local function); its reads are recorded there.
            return None
        free_bindings = tuple(
            (name, self._local_call_value_key(value))
            for name, value in _closure_bindings(node, env)
        )
        cache_key = (
            frame.module.module_name,
            frame.consumer,
            frame.context,
            owner_name,
            frame.defer_unresolved_sinks,
            frame.enqueue_helpers,
            id(node),
            arg_key,
            free_bindings,
        )
        if cache_key in self._local_call_cache:
            return self._local_call_cache[cache_key]
        self._local_calls.add(active_key)
        active.append(arguments)
        try:
            scope = dict(env)
            scope[node.name] = _local_function(node)
            scope.update(arguments)
            flows = self._analyze_block(
                node.body,
                [_Flow(scope)],
                frame=frame,
                owner_name=owner_name,
            )
        finally:
            active.pop()
            self._local_calls.discard(active_key)
        values = [
            flow.value
            for flow in flows
            if flow.signal == "return" and flow.value is not None
        ]
        if any(flow.signal == "normal" for flow in flows):
            values.append(_NONE_VALUE)
        result = _make_alternative(tuple(values)) if values else None
        self._local_call_cache[cache_key] = result
        return result

    def _record_simulation_read(
        self,
        call: ast.Call,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        owner_name: str | None,
    ) -> None:
        """Record ``calculate``/``get_holder``/``get_array`` reads by name."""

        assert isinstance(call.func, ast.Attribute)
        if call.func.attr == "get_array":
            receiver = self._evaluator.evaluate(call.func.value, env, frame)
            alternatives = _alternatives(receiver)
            if any(
                isinstance(item, _OpaqueValue) and item.label == "get_holder"
                for item in alternatives
            ) and all(
                (isinstance(item, _OpaqueValue) and item.label == "get_holder")
                or item == _NONE_VALUE
                for item in alternatives
            ):
                return
        keyword_name = "variable_name" if call.func.attr == "calculate" else "variable"
        name = (
            call.args[0]
            if call.args and not isinstance(call.args[0], ast.Starred)
            else next(
                (
                    keyword.value
                    for keyword in call.keywords
                    if keyword.arg == keyword_name
                ),
                None,
            )
        )
        if name is None:
            self._raise_unresolved(call, frame)
        self._record_expression(
            name,
            env=env,
            frame=frame,
            owner_name=owner_name,
            base_kind="simulation_read",
        )

    def _bind_local_import(
        self,
        statement: ast.Import | ast.ImportFrom,
        env: dict[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> None:
        """Bind a function-local import into ``env`` so helpers stay checked."""

        if isinstance(statement, ast.ImportFrom):
            source_module = _resolve_import_module(
                frame.module.module_name,
                statement,
                is_package=frame.module.is_package,
            )
            if source_module is None:
                return
            if _is_helper_module_name(source_module):
                for alias in statement.names:
                    if alias.name == "*":
                        raise RuntimeError(
                            f"PolicyEngine-US formula module "
                            f"{frame.module.display_path} uses a star import from "
                            f"{source_module} inside a function."
                        )
                    bound = alias.asname or alias.name
                    helper_id = self._helper_bindings.get(source_module, {}).get(
                        alias.name
                    )
                    if helper_id is not None:
                        env[bound] = _PackageHelperValue(helper_id)
                        continue
                    submodule = f"{source_module}.{alias.name}"
                    if submodule in self._helper_modules:
                        env[bound] = _OpaqueValue(f"imported-module:{submodule}")
                        continue
                    if source_module not in self._helper_modules:
                        raise RuntimeError(
                            f"PolicyEngine-US formula module "
                            f"{frame.module.display_path} imports "
                            f"{source_module}.{alias.name} inside a function, "
                            "but that helper module was not inventoried."
                        )
                    constant = self._module_envs[source_module].get(alias.name)
                    if isinstance(
                        constant, (_MapValue, _SequenceValue, _StringValue)
                    ) and not _contains_unknown(constant):
                        # ``SPARSE_EXPLICIT_MARKER_MAP[component]`` names a
                        # variable through a helper module's exact table.
                        env[bound] = constant
                        continue
                    env[bound] = _OpaqueValue(f"imported:{source_module}.{alias.name}")
                return
            if source_module in self._modules:
                for alias in statement.names:
                    if alias.name == "*":
                        continue
                    bound = alias.asname or alias.name
                    fn_id = self._bindings.get(source_module, {}).get(alias.name)
                    if fn_id is not None:
                        env[bound] = _SourceFunctionValue(fn_id)
                    elif alias.name in self._module_envs.get(source_module, {}):
                        env[bound] = self._module_envs[source_module][alias.name]
                    else:
                        env[bound] = _unknown(f"import:{statement.lineno}:{bound}")
                return
            for alias in statement.names:
                if alias.name != "*":
                    env[alias.asname or alias.name] = _GENERIC_OPAQUE
            return
        for alias in statement.names:
            if alias.asname is not None:
                bound = alias.asname
                target_module = alias.name
            else:
                bound = alias.name.split(".")[0]
                target_module = bound
            if (
                _is_helper_module_name(alias.name)
                or alias.name in self._modules
                or alias.name == "policyengine_us"
                or alias.name.startswith("policyengine_us.")
            ):
                env[bound] = _OpaqueValue(f"imported-module:{target_module}")
            else:
                env[bound] = _GENERIC_OPAQUE

    def _package_helpers(
        self,
        call: ast.Call,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> tuple[_FunctionID, ...]:
        """All PolicyEngine-US helpers outside ``variables/`` a call may invoke."""

        module_name = frame.module.module_name
        if isinstance(call.func, ast.Name):
            name = call.func.id
            if name in env:
                found: list[_FunctionID] = []
                for alt in _alternatives(env[name]):
                    if isinstance(alt, _PackageHelperValue):
                        found.append(alt.identifier)
                return tuple(dict.fromkeys(found))
            if name in frame.module_env or name in self._bindings.get(module_name, {}):
                return ()
            helper = self._helper_bindings.get(module_name, {}).get(name)
            return (helper,) if helper is not None else ()
        if not isinstance(call.func, ast.Attribute):
            return ()
        base_path = _attribute_path(call.func.value)
        if base_path is None:
            return ()
        if base_path[0] in env:
            found = []
            for local_base in _alternatives(env[base_path[0]]):
                if isinstance(local_base, _OpaqueValue) and local_base.label.startswith(
                    "imported-module:"
                ):
                    root_module = local_base.label.removeprefix("imported-module:")
                    source_module = ".".join((root_module, *base_path[1:]))
                    if source_module in self._helper_modules:
                        helper = self._helper_bindings[source_module].get(
                            call.func.attr
                        )
                        if helper is not None:
                            found.append(helper)
                    elif _is_helper_module_name(source_module):
                        raise RuntimeError(
                            f"{frame.module.display_path} calls "
                            f"{source_module}.{call.func.attr} via a local import, "
                            "but that helper module was not inventoried."
                        )
            return tuple(dict.fromkeys(found))
        for binding in reversed(frame.module.module_imports):
            if base_path[: len(binding.bound_path)] != binding.bound_path:
                continue
            suffix = base_path[len(binding.bound_path) :]
            source_module = ".".join((binding.source_module, *suffix))
            if source_module not in self._helper_modules:
                return ()
            helper = self._helper_bindings[source_module].get(call.func.attr)
            return (helper,) if helper is not None else ()
        return ()

    def _helper_review(
        self,
        identifier: _FunctionID,
        call: ast.Call,
        frame: _EvaluationFrame,
    ) -> HelperReview:
        qualified_name = f"{identifier.module_name}.{identifier.function_name}"
        digest = self._helper_digests.get(identifier)
        if digest is None:
            digest = _helper_digest(
                identifier,
                {**self._modules, **self._helper_modules},
                self._all_functions,
                self._all_bindings,
            )
            self._helper_digests[identifier] = digest
        review = self._helper_reviews.get(qualified_name)
        location = (
            f"called by {frame.consumer!r} at {frame.module.display_path}:{call.lineno}"
        )
        if review is None:
            raise RuntimeError(
                f"Unreviewed PolicyEngine-US helper {qualified_name} (digest "
                f"{digest}) {location}. Review which variables it reads and "
                "add it to POLICYENGINE_US_HELPER_REVIEWS."
            )
        if review.digest != digest:
            raise RuntimeError(
                f"PolicyEngine-US helper {qualified_name} changed (digest "
                f"{digest}, reviewed {review.digest}) {location}. Review which "
                "variables it now reads and update POLICYENGINE_US_HELPER_REVIEWS."
            )
        if identifier not in self._checked_helpers:
            unknown = sorted(
                name
                for name in (
                    *review.reads,
                    *(
                        read
                        for _position, _keyword, names in review.reads_when_omitted
                        for read in names
                    ),
                    *(
                        read
                        for _position, _keyword, choices in review.reads_by_argument
                        for _value, names in choices
                        for read in names
                    ),
                )
                if name not in self._definitions
            )
            if unknown:
                raise RuntimeError(
                    f"PolicyEngine-US helper review {qualified_name} names reads "
                    f"that are not variables: {unknown}."
                )
            self._checked_helpers.add(identifier)
            self.reviewed_helpers.add(qualified_name)
        return review

    def _record_package_helper(
        self,
        identifier: _FunctionID,
        call: ast.Call,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        owner_name: str | None,
        aggregation_entity: str,
    ) -> None:
        """Record a reviewed helper's reads as the calling consumer's reads."""

        review = self._helper_review(identifier, call, frame)
        for position, keyword in review.arguments:
            if any(
                isinstance(argument, ast.Starred)
                for argument in call.args[: position + 1]
            ):
                self._raise_unresolved(call, frame)
            if position < len(call.args):
                argument = call.args[position]
            else:
                argument = next(
                    (item.value for item in call.keywords if item.arg == keyword),
                    None,
                )
                if argument is None and any(item.arg is None for item in call.keywords):
                    self._raise_unresolved(call, frame)
            if argument is None:
                continue
            self._record_expression(
                argument,
                env=env,
                frame=frame,
                owner_name=owner_name,
                base_kind="helper_call",
                aggregation_entity=aggregation_entity,
            )
        reads = list(review.reads)
        for position, keyword, choices in review.reads_by_argument:
            if any(
                isinstance(argument, ast.Starred)
                for argument in call.args[: position + 1]
            ):
                self._raise_unresolved(call, frame)
            argument = (
                call.args[position]
                if position < len(call.args)
                else next(
                    (item.value for item in call.keywords if item.arg == keyword),
                    None,
                )
            )
            if argument is None:
                self._raise_unresolved(call, frame)
            reads_for = dict(choices)
            for value in _alternatives(
                _materialize_value(
                    self._evaluator.evaluate(argument, env, frame),
                    frame=frame,
                    line=call.lineno,
                )
            ):
                if not isinstance(value, _StringValue) or value.value not in reads_for:
                    self._raise_unresolved(argument, frame)
                reads.extend(reads_for[value.value])
        for position, keyword, names in review.reads_when_omitted:
            if any(isinstance(arg, ast.Starred) for arg in call.args[: position + 1]):
                # Starred positional arguments can shift effective positions or
                # leave this parameter omitted/None at runtime.
                reads.extend(names)
                continue
            argument = (
                call.args[position]
                if position < len(call.args)
                else next(
                    (item.value for item in call.keywords if item.arg == keyword),
                    None,
                )
            )
            if argument is None:
                reads.extend(names)
                continue
            arg_value = self._evaluator.evaluate(argument, env, frame)
            if any(
                alt == _NONE_VALUE or isinstance(alt, (_OpaqueValue, _UnknownValue))
                for alt in _alternatives(arg_value)
            ):
                reads.extend(names)
        if reads:
            self._record_receipts(
                _SequenceValue(tuple(_StringValue(name) for name in reads)),
                expression=call,
                base_kind="helper_call",
                module=frame.module,
                consumer=frame.consumer,
                owner_name=owner_name,
                frame=frame,
                aggregation_entity=aggregation_entity,
            )

    def _enqueue_helper(
        self,
        call: ast.Call,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> None:
        if not frame.enqueue_helpers:
            return
        identifiers = self._helper_identifiers(call, frame, env)
        if not identifiers:
            return
        args = tuple(
            self._argument_value(argument, env, frame) for argument in call.args
        )
        keywords = tuple(
            sorted(
                (
                    keyword.arg,
                    self._argument_value(keyword.value, env, frame),
                )
                for keyword in call.keywords
                if keyword.arg is not None
            )
        )
        apply_defaults = not (
            any(isinstance(argument, ast.Starred) for argument in call.args)
            or any(keyword.arg is None for keyword in call.keywords)
        )
        caller = frame.context if frame.context is not None else frame.consumer
        for identifier in identifiers:
            context = _FunctionContext(
                identifier=identifier,
                args=args,
                keywords=keywords,
                apply_defaults=apply_defaults,
            )
            # A variable's formula, or another helper's context, reaches this one.
            self._context_callers.setdefault(context, set()).add(caller)
            if context not in self._seen_contexts:
                self._seen_contexts.add(context)
                self._queue.append(context)

    def _call_return_value(
        self,
        call: ast.Call,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        owner_name: str | None,
    ) -> _ExactValue | None:
        """Return value of a call across all branches of a possibly-joined callee."""

        callee = self._evaluator.evaluate(call.func, env, frame)
        callee_alts = _alternatives(callee)
        has_local_or_source = any(
            isinstance(alt, (_LocalFunctionValue, _SourceFunctionValue))
            for alt in callee_alts
        )
        if not has_local_or_source:
            return self._helper_return_value(call, env, frame)

        returns: list[_ExactValue] = []
        for alt in callee_alts:
            if isinstance(alt, _LocalFunctionValue):
                local_ret = self._local_return_value(alt, call, env, frame, owner_name)
                returns.append(
                    local_ret
                    if local_ret is not None
                    else _unknown(f"local-call:{call.lineno}")
                )
            elif isinstance(alt, _SourceFunctionValue):
                source_ret = self._helper_return_value_for(
                    alt.identifier, call, env, frame
                )
                returns.append(
                    source_ret
                    if source_ret is not None
                    else _unknown(f"helper-call:{call.lineno}")
                )
            else:
                returns.append(_unknown(f"joined-callee:{call.lineno}"))
        return _make_alternative(tuple(returns))

    def _helper_return_value_for(
        self,
        identifier: _FunctionID,
        call: ast.Call,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue | None:
        if identifier not in self._functions:
            return None
        if any(isinstance(argument, ast.Starred) for argument in call.args) or any(
            keyword.arg is None for keyword in call.keywords
        ):
            return _unknown(f"helper-unpack:{call.lineno}")
        context = _FunctionContext(
            identifier=identifier,
            args=tuple(
                self._argument_value(argument, env, frame) for argument in call.args
            ),
            keywords=tuple(
                sorted(
                    (keyword.arg, self._argument_value(keyword.value, env, frame))
                    for keyword in call.keywords
                    if keyword.arg is not None
                )
            ),
        )
        if context in self._return_values:
            return self._return_values[context]
        if context in self._returning:
            return _unknown(f"helper-recursion:{identifier.function_name}")
        self._returning.add(context)
        try:
            function = self._functions[identifier]
            flows = self._analyze_function(
                module=function.module,
                function=function.node,
                consumer=function.node.name,
                owner_name=None,
                args=context.args,
                keywords=context.keywords,
                defer_unresolved_sinks=True,
                enqueue_helpers=False,
                apply_defaults=context.apply_defaults,
            )
        finally:
            self._returning.discard(context)
        values = [
            flow.value
            for flow in flows
            if flow.signal == "return" and flow.value is not None
        ]
        if any(flow.signal == "normal" for flow in flows):
            values.append(_NONE_VALUE)
        result = (
            _make_alternative(tuple(values))
            if values
            else _unknown(f"helper-no-return:{identifier.function_name}")
        )
        self._return_values[context] = result
        return result

    def _helper_return_value(
        self,
        call: ast.Call,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue | None:
        """What a source helper returns for this call's exact arguments.

        policyengine-us 2.60 formulas unpack helper results before reading
        them (``income, deductions = dependent_income_and_deductions(...)``).
        The helper body is interpreted with the call's arguments, once per
        distinct context, and its ``return`` values (``None`` when it can
        fall off the end) become the assigned value's alternatives. A
        recursive context is unknown. Returns None for a call that names no
        source helper, which keeps the evaluator's opaque result.
        """

        identifiers = tuple(
            identifier
            for identifier in self._helper_identifiers(call, frame, env)
            if identifier in self._functions
        )
        if not identifiers:
            return None
        combined: list[_ExactValue] = []
        for identifier in identifiers:
            result = self._helper_return_value_for(identifier, call, env, frame)
            if result is not None:
                combined.append(result)
        return _make_alternative(tuple(combined)) if combined else None

    def _argument_value(
        self,
        expression: ast.expr,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> _ExactValue:
        """A call argument's value; a source helper call passes what it returns.

        ``create_perturbed_branch(..., earnings_increments(...))`` passes the
        mapping ``earnings_increments`` returns, as an assignment would bind it.
        """

        value = self._evaluator.evaluate(expression, env, frame)
        if isinstance(expression, ast.Call) and isinstance(value, _OpaqueValue):
            returned = self._helper_return_value(expression, env, frame)
            if returned is not None:
                return returned
        return value

    def _helper_identifiers(
        self,
        call: ast.Call,
        frame: _EvaluationFrame,
        env: Mapping[str, _ExactValue] | None = None,
    ) -> tuple[_FunctionID, ...]:
        if isinstance(call.func, ast.Name):
            if env is not None and call.func.id in env:
                found: list[_FunctionID] = []
                for alt in _alternatives(env[call.func.id]):
                    if isinstance(alt, _SourceFunctionValue):
                        found.append(alt.identifier)
                return tuple(dict.fromkeys(found))
            identifier = self._bindings[frame.module.module_name].get(call.func.id)
            return (identifier,) if identifier is not None else ()
        if not isinstance(call.func, ast.Attribute):
            return ()
        base_path = _attribute_path(call.func.value)
        if base_path is None:
            return ()
        if env is not None and base_path[0] in env:
            found = []
            for local_base in _alternatives(env[base_path[0]]):
                if isinstance(local_base, _OpaqueValue) and local_base.label.startswith(
                    "imported-module:"
                ):
                    root_module = local_base.label.removeprefix("imported-module:")
                    source_module = ".".join((root_module, *base_path[1:]))
                    if source_module in self._modules:
                        identifier = self._bindings[source_module].get(call.func.attr)
                        if identifier is None:
                            self._raise_unresolved(call, frame)
                        found.append(identifier)
            return tuple(dict.fromkeys(found))
        for binding in reversed(frame.module.module_imports):
            if base_path[: len(binding.bound_path)] != binding.bound_path:
                continue
            suffix = base_path[len(binding.bound_path) :]
            source_module = ".".join((binding.source_module, *suffix))
            if source_module not in self._modules:
                return ()
            identifier = self._bindings[source_module].get(call.func.attr)
            if identifier is None:
                self._raise_unresolved(call, frame)
            return (identifier,)
        return ()

    def _record_expression(
        self,
        expression: ast.expr,
        *,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
        owner_name: str | None,
        base_kind: str,
        receiver_entity: str = "",
        aggregation_entity: str = "",
    ) -> None:
        value = self._evaluator.evaluate(expression, env, frame)
        if isinstance(expression, ast.Call) and isinstance(value, _OpaqueValue):
            # ``add(tax_unit, period, ks_credit_order(period, parameters))``
            # reads the list the function returns.
            returned = self._call_return_value(expression, env, frame, owner_name)
            if returned is not None:
                value = returned
        self._record_receipts(
            value,
            expression=expression,
            base_kind=base_kind,
            module=frame.module,
            consumer=frame.consumer,
            owner_name=owner_name,
            frame=frame,
            receiver_entity=receiver_entity,
            aggregation_entity=aggregation_entity,
        )

    def _record_receipts(
        self,
        value: _ExactValue,
        *,
        expression: ast.expr,
        base_kind: str,
        module: _ModuleIR,
        consumer: str,
        owner_name: str | None,
        frame: _EvaluationFrame,
        receiver_entity: str = "",
        aggregation_entity: str = "",
    ) -> None:
        value = _materialize_value(
            value,
            frame=frame,
            line=expression.lineno,
        )
        if frame.defer_unresolved_sinks and not self._is_receipt_value(value):
            return
        strings = self._receipt_strings(value, expression, frame)
        for item in strings:
            if owner_name is not None and item.value == owner_name:
                continue
            if item.parameter_backed and item.constructed:
                kind = f"constructed_parameter_{base_kind}"
            elif item.parameter_backed:
                kind = f"parameter_{base_kind}"
            elif item.constructed:
                kind = f"constructed_{base_kind}"
            else:
                kind = base_kind
            receipt = ConsumerReceipt(
                consumer=consumer,
                path=module.display_path,
                line=expression.lineno,
                kind=kind,
                receiver_entity=receiver_entity,
                aggregation_entity=aggregation_entity,
            )
            self._receipts.setdefault(item.value, set()).add(receipt)
            if frame.context is not None:
                self._context_receipts.setdefault(frame.context, set()).add(
                    (item.value, receipt)
                )

    def _receipt_strings(
        self,
        value: _ExactValue,
        expression: ast.expr,
        frame: _EvaluationFrame,
    ) -> list[_StringValue]:
        if isinstance(value, _StringValue):
            return [value]
        if isinstance(value, _SequenceValue):
            result: list[_StringValue] = []
            for item in value.items:
                result.extend(self._receipt_strings(item, expression, frame))
            return result
        if isinstance(value, _AlternativeValue):
            result = []
            for item in value.values:
                result.extend(self._receipt_strings(item, expression, frame))
            return result
        self._raise_unresolved(expression, frame)

    @classmethod
    def _is_receipt_value(cls, value: _ExactValue) -> bool:
        if isinstance(value, _StringValue):
            return True
        if isinstance(value, _SequenceValue):
            return all(cls._is_receipt_value(item) for item in value.items)
        if isinstance(value, _AlternativeValue):
            return all(cls._is_receipt_value(item) for item in value.values)
        return False

    @staticmethod
    def _raise_unresolved(
        expression: ast.expr,
        frame: _EvaluationFrame,
    ) -> None:
        raise RuntimeError(
            "Unresolved dynamic PolicyEngine consumer aggregation for "
            f"{frame.consumer!r} at {frame.module.display_path}:"
            f"{expression.lineno}: {ast.unparse(expression)}."
        )

    def _add_collection_key(
        self,
        name: str,
        key_node: ast.expr,
        env: dict[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> None:
        """``by_key[(name, n)].add(x)`` on a followed ``defaultdict``: keep the key.

        A part of the key the index can't follow (here a running count) stays
        opaque, so the name beside it survives when paths join.
        """

        current = env.get(name)
        if current is None or not _is_every_alternative(current, _KeyedValue):
            return
        key = self._evaluator.evaluate(key_node, env, frame)
        if isinstance(key, _SequenceValue):
            key = replace(
                key,
                items=tuple(
                    _GENERIC_OPAQUE if _contains_unknown(item) else item
                    for item in key.items
                ),
            )
        elif _contains_unknown(key):
            key = _GENERIC_OPAQUE
        env[name] = self._with_keys(current, (key,))

    def _add_count_keys(
        self,
        name: str,
        argument: ast.expr,
        env: dict[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> None:
        """``counts.subtract(names)`` or ``.update(names)`` on a followed ``Counter``."""

        current = env.get(name)
        if current is None or not _is_every_alternative(current, _KeyedValue):
            return
        added = _count_keys(
            _materialize_value(
                self._evaluator.evaluate(argument, env, frame),
                frame=frame,
                line=argument.lineno,
            )
        )
        env[name] = (
            _unknown(f"mutation:{name}")
            if added is None
            else self._with_keys(current, added)
        )

    @staticmethod
    def _with_keys(
        current: _ExactValue,
        added: tuple[_ExactValue, ...],
    ) -> _KeyedValue:
        held = (
            key
            for value in _alternatives(current)
            if isinstance(value, _KeyedValue)
            for key in value.keys
        )
        return _KeyedValue(tuple(dict.fromkeys((*held, *added))))

    def _apply_mutation(
        self,
        expression: ast.expr,
        env: Mapping[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> dict[str, _ExactValue]:
        updated = dict(env)
        if not (
            isinstance(expression, ast.Call)
            and isinstance(expression.func, ast.Attribute)
            and expression.args
        ):
            return updated
        method = expression.func.attr
        changed = expression.func.value
        if (
            method in {"add", "append"}
            and isinstance(changed, ast.Subscript)
            and isinstance(changed.value, ast.Name)
        ):
            self._add_collection_key(changed.value.id, changed.slice, updated, frame)
            return updated
        if not isinstance(changed, ast.Name):
            return updated
        if method in {"subtract", "update"}:
            self._add_count_keys(changed.id, expression.args[0], updated, frame)
            return updated
        if method not in {"append", "extend"}:
            return updated
        name = changed.id
        previous = env.get(name, _unknown(f"mutation:{name}"))
        argument = self._evaluator.evaluate(expression.args[0], env, frame)
        if method == "append":
            extension: _ExactValue = _SequenceValue((argument,))
        else:
            extension = _materialize_value(
                argument,
                frame=frame,
                line=expression.lineno,
            )
        updated[name] = _combine_values(previous, extension, "add")
        return updated

    @staticmethod
    def _narrow_test(
        test: ast.expr,
        env: Mapping[str, _ExactValue],
        outcome: bool,
    ) -> dict[str, _ExactValue]:
        """What ``env`` holds once ``test`` came out true or false."""

        if outcome:
            return _ConsumerInterpreter._narrow_positive_test(test, env)
        return _ConsumerInterpreter._narrow_negative_test(test, env)

    @staticmethod
    def _narrow_to_members(
        name: str,
        container: _ExactValue | None,
        env: dict[str, _ExactValue],
    ) -> None:
        """After ``if name not in container: return``, name is one of its items."""

        if name not in env or container is None:
            return
        members: list[str] = []
        for value in _alternatives(container):
            names = _exact_names(value)
            if names is None:
                return
            members.extend(names)
        current = env[name]
        if _is_every_alternative(current, _StringValue):
            kept = tuple(
                value
                for value in _alternatives(current)
                if isinstance(value, _StringValue) and value.value in members
            )
        else:
            kept = tuple(_StringValue(member) for member in dict.fromkeys(members))
        if kept:
            env[name] = _make_alternative(kept)

    @staticmethod
    def _narrow_positive_test(
        test: ast.expr,
        env: Mapping[str, _ExactValue],
    ) -> dict[str, _ExactValue]:
        """Drop impossible ``None`` alternatives guarded by positive tests."""

        narrowed = dict(env)
        conjuncts: list[ast.expr] = [test]
        while conjuncts:
            clause = conjuncts.pop()
            if isinstance(clause, ast.BoolOp) and isinstance(clause.op, ast.And):
                conjuncts.extend(clause.values)
                continue
            if isinstance(clause, ast.UnaryOp) and isinstance(clause.op, ast.Not):
                narrowed = _ConsumerInterpreter._narrow_negative_test(
                    clause.operand, narrowed
                )
                continue
            name: str | None = None
            keep_type: type | tuple[type, ...] | None = None
            if isinstance(clause, ast.Name):
                name = clause.id
            elif (
                isinstance(clause, ast.Compare)
                and len(clause.ops) == 1
                and isinstance(clause.ops[0], ast.IsNot)
                and len(clause.comparators) == 1
                and isinstance(clause.left, ast.Name)
                and isinstance(clause.comparators[0], ast.Constant)
                and clause.comparators[0].value is None
            ):
                name = clause.left.id
            elif (
                isinstance(clause, ast.Compare)
                and len(clause.ops) == 1
                and isinstance(clause.ops[0], ast.In)
                and len(clause.comparators) == 1
                and isinstance(clause.comparators[0], ast.Name)
            ):
                container_name = clause.comparators[0].id
                current = narrowed.get(container_name)
                if isinstance(current, _AlternativeValue):
                    kept = tuple(
                        v
                        for v in current.values
                        if not (isinstance(v, _MapValue) and not v.items)
                        and not (isinstance(v, _SequenceValue) and not v.items)
                    )
                    if kept:
                        narrowed[container_name] = _make_alternative(kept)
                continue
            elif (
                isinstance(clause, ast.Call)
                and isinstance(clause.func, ast.Name)
                and clause.func.id == "isinstance"
                and len(clause.args) == 2
                and isinstance(clause.args[0], ast.Name)
            ):
                name = clause.args[0].id
                spec = clause.args[1]
                if isinstance(spec, ast.Name) and spec.id == "str":
                    keep_type = _StringValue
                elif isinstance(spec, ast.Tuple) and all(
                    isinstance(elt, ast.Name) and elt.id in {"list", "tuple"}
                    for elt in spec.elts
                ):
                    keep_type = _SequenceValue
            if name is None or name not in narrowed:
                continue
            current = narrowed[name]
            if not isinstance(current, _AlternativeValue):
                continue
            if keep_type is not None:
                kept = tuple(v for v in current.values if isinstance(v, keep_type))
            else:
                kept = tuple(v for v in current.values if v != _NONE_VALUE)
            if kept:
                narrowed[name] = _make_alternative(kept)
        return narrowed

    @staticmethod
    def _narrow_negative_test(
        test: ast.expr,
        env: Mapping[str, _ExactValue],
    ) -> dict[str, _ExactValue]:
        """What a false test leaves behind.

        ``x is not None`` leaves ``None``, ``x not in names`` leaves one of
        the names, ``not x`` leaves what a true ``x`` does, and ``a or b``
        leaves both operands false.
        """

        narrowed = dict(env)
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
            for clause in test.values:
                narrowed = _ConsumerInterpreter._narrow_negative_test(clause, narrowed)
            return narrowed
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            return _ConsumerInterpreter._narrow_positive_test(test.operand, narrowed)
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.NotIn)
            and len(test.comparators) == 1
            and isinstance(test.comparators[0], ast.Name)
        ):
            container_name = test.comparators[0].id
            current = narrowed.get(container_name)
            if isinstance(current, _AlternativeValue):
                kept = tuple(
                    v
                    for v in current.values
                    if not (isinstance(v, _MapValue) and not v.items)
                    and not (isinstance(v, _SequenceValue) and not v.items)
                )
                if kept:
                    narrowed[container_name] = _make_alternative(kept)
            if isinstance(test.left, ast.Name):
                _ConsumerInterpreter._narrow_to_members(
                    test.left.id, narrowed.get(container_name), narrowed
                )
            return narrowed
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and len(test.comparators) == 1
            and isinstance(test.left, ast.Name)
            and isinstance(test.comparators[0], ast.Constant)
            and test.comparators[0].value is None
        ):
            name = test.left.id
            if isinstance(test.ops[0], ast.IsNot):
                narrowed[name] = _NONE_VALUE
            elif isinstance(test.ops[0], ast.Is) and name in narrowed:
                current = narrowed[name]
                if isinstance(current, _AlternativeValue):
                    kept = tuple(v for v in current.values if v != _NONE_VALUE)
                    if kept:
                        narrowed[name] = _make_alternative(kept)
        return narrowed

    @staticmethod
    def _assign_unknown(
        target: ast.expr,
        env: dict[str, _ExactValue],
        line: int,
    ) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = _unknown(f"assignment:{line}:{target.id}")
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
            env[target.value.id] = _unknown(f"assignment:{line}:{target.value.id}")
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                _ConsumerInterpreter._assign_unknown(item, env, line)

    def _assign_value(
        self,
        target: ast.expr,
        value: _ExactValue,
        env: dict[str, _ExactValue],
        frame: _EvaluationFrame,
    ) -> bool:
        if _bind_target(target, value, env):
            return True
        if not (
            isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name)
        ):
            return False
        base = env.get(
            target.value.id,
            frame.module_env.get(target.value.id, _unknown(f"name:{target.value.id}")),
        )
        key = self._evaluator.evaluate(target.slice, env, frame)
        if not isinstance(base, _MapValue) or not isinstance(key, _StringValue):
            return False
        mapping = dict(base.items)
        mapping[key.value] = value
        env[target.value.id] = _MapValue(tuple(mapping.items()))
        return True

    @classmethod
    def _join_values(
        cls,
        values: list[_ExactValue],
        name: str,
    ) -> _ExactValue:
        """Sound pointwise join of alternative bindings for one variable."""

        unique = tuple(dict.fromkeys(values))
        if len(unique) == 1:
            return unique[0]
        if any(_contains_unknown(value) for value in unique):
            return _unknown(f"join:{name}")
        flat: list[_ExactValue] = []
        for value in unique:
            flat.extend(_alternatives(value))
        flat = list(dict.fromkeys(flat))
        if len(flat) == 1:
            return flat[0]
        if all(isinstance(value, _SequenceValue) for value in flat):
            seqs = [value for value in flat if isinstance(value, _SequenceValue)]
            if len(seqs) <= 4 and not any(seq.subset for seq in seqs):
                return _make_alternative(tuple(seqs))
            merged_items = tuple(
                dict.fromkeys(item for seq in seqs for item in seq.items)
            )
            return _SequenceValue(
                merged_items,
                set_like=any(seq.set_like for seq in seqs),
                subset=True,
            )
        if all(isinstance(value, _KeyedValue) for value in flat):
            return cls._with_keys(_make_alternative(tuple(flat)), ())
        if all(isinstance(value, _LocalFunctionValue) for value in flat):
            locals_ = [
                value for value in flat if isinstance(value, _LocalFunctionValue)
            ]
            if len({(fn.node, fn.defined_in) for fn in locals_}) == 1:
                first = locals_[0]
                closure_keys = sorted({k for fn in locals_ for k, _v in fn.closure})
                joined_closure = tuple(
                    (
                        ck,
                        cls._join_values(
                            [
                                dict(fn.closure)[ck]
                                for fn in locals_
                                if ck in dict(fn.closure)
                            ],
                            ck,
                        ),
                    )
                    for ck in closure_keys
                )
                return _local_function(
                    first.node,
                    closure=joined_closure,
                    defined_in=first.defined_in,
                )
        if all(
            isinstance(value, _OpaqueValue) and not _is_special_opaque(value)
            for value in flat
        ):
            return _GENERIC_OPAQUE
        if len(flat) > _STATE_CAP:
            return _unknown(f"join-cap:{name}")
        return _make_alternative(tuple(flat))

    @classmethod
    def _join_normal_flows(
        cls,
        flows: list[_Flow],
        frame: _EvaluationFrame,
    ) -> _Flow:
        """Collapse many normal flows into one sound abstract environment."""

        all_keys = sorted({key for flow in flows for key in flow.env})
        joined: dict[str, _ExactValue] = {}
        for key in all_keys:
            values: list[_ExactValue] = []
            absent = False
            for flow in flows:
                if key in flow.env:
                    values.append(flow.env[key])
                else:
                    absent = True
            if absent:
                if key in frame.module_env:
                    values.append(frame.module_env[key])
                elif key in frame.source_bindings:
                    values.append(_SourceFunctionValue(frame.source_bindings[key]))
                elif key in frame.helper_bindings:
                    values.append(_PackageHelperValue(frame.helper_bindings[key]))
            joined[key] = cls._join_values(values, key)
        return _Flow(joined)

    @classmethod
    def _dedupe_flows(
        cls,
        flows: list[_Flow],
        frame: _EvaluationFrame,
    ) -> list[_Flow]:
        if len(flows) < 2:  # nothing to compare it with
            return list(flows)
        unique_normal: dict[_Bindings, _Flow] = {}
        unique_other: dict[tuple[str, _Bindings, _ExactValue | None], _Flow] = {}
        for flow, bindings in zip(flows, _distinct_bindings(flows), strict=True):
            if flow.signal == "normal":
                unique_normal[bindings] = flow
            else:
                unique_other[flow.signal, bindings, flow.value] = flow
        normal_list = list(unique_normal.values())
        if len(normal_list) > _FLOW_JOIN_THRESHOLD:
            normal_list = [cls._join_normal_flows(normal_list, frame)]
        total = len(normal_list) + len(unique_other)
        if total > _STATE_CAP:
            raise RuntimeError(
                "PolicyEngine-US static consumer state cap exceeded for "
                f"{frame.consumer!r} in {frame.module.display_path}."
            )
        return [*normal_list, *unique_other.values()]


#: Python's limit while one index pass runs.  The interpreter recurses through
#: nested statements, expressions and followed calls, and policyengine-us
#: 2.239's long-term care formulas need more than the default of 1,000.  The
#: engine sets the same 3,000 when it is imported; this module must give the
#: same answer in a process that has not imported it.
_INDEX_RECURSION_LIMIT = 3_000


@contextmanager
def _index_recursion_limit() -> Iterator[None]:
    """Allow one index pass its depth, then restore the caller's limit."""

    before = sys.getrecursionlimit()
    sys.setrecursionlimit(max(before, _INDEX_RECURSION_LIMIT))
    try:
        yield
    finally:
        sys.setrecursionlimit(before)


def _index_policyengine_us_sources(
    variables_root: Path,
    *,
    parameters_root: Path | None = None,
    helper_reviews: Mapping[str, HelperReview] | None = None,
) -> _PolicyEngineUSSourceIndex:
    """Build the shared source index from one parsed module inventory.

    Consumer interpretation is layered on this exact IR; this checkpoint keeps
    the metadata surface live while the sequential consumer pass is added.
    """

    if not variables_root.is_dir():
        raise RuntimeError(
            "The installed PolicyEngine-US variable source tree is unavailable "
            f"at {variables_root}."
        )
    modules = _inventory_modules(variables_root)
    resolver = _ParameterListResolver(
        parameters_root
        if parameters_root is not None
        else variables_root.parent / "parameters"
    )
    helper_modules = _inventory_helper_modules(variables_root.parent, modules)
    module_envs = _module_environments({**modules, **helper_modules}, resolver)

    definitions: dict[str, _SourceVariableDefinition] = {}
    for module_name in sorted(modules):
        module = modules[module_name]
        for node in module.classes:
            if not _is_policyengine_variable(node):
                continue
            if node.name in definitions:
                raise RuntimeError(
                    f"Duplicate PolicyEngine variable class {node.name!r} in "
                    f"{module.source_path}."
                )
            definitions[node.name] = _variable_definition(
                node,
                source_path=module.source_path,
            )
    if not definitions:
        raise RuntimeError(
            f"No PolicyEngine variable classes found below {variables_root}."
        )
    interpreter = _ConsumerInterpreter(
        modules,
        module_envs,
        resolver,
        definitions,
        helper_modules=helper_modules,
        helper_reviews=helper_reviews,
    )
    try:
        with _index_recursion_limit():
            consumers = interpreter.run()
    finally:
        _names_read.cache_clear()
        _local_function.cache_clear()
    return _PolicyEngineUSSourceIndex(
        definitions=MappingProxyType(definitions),
        consumers=consumers,
        reviewed_helpers=tuple(sorted(interpreter.reviewed_helpers)),
        helper_consumers=interpreter.helper_consumers,
    )


def _index_policyengine_us_variable_sources(
    variables_root: Path,
) -> Mapping[str, _SourceVariableDefinition]:
    """Compatibility metadata view over the one combined source index."""

    return _index_policyengine_us_sources(variables_root).definitions


__all__ = [
    "ConsumerReceipt",
    "_PolicyEngineUSSourceIndex",
    "_SourceVariableDefinition",
    "_index_policyengine_us_sources",
    "_index_policyengine_us_variable_sources",
]

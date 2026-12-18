"""Find the functions in a country's build code that copy whole frame tables.

A deep ``.copy()`` of a frame's table, and the :class:`~microcosm.frame.Frame`
constructor, which deep-copies every table it is given, hold a second copy of
tables that can be many gigabytes. Under pandas copy-on-write neither is needed
to write to some columns and share the rest: ``copy_for_pandas_writes``,
``table_with_weights``, ``Frame.replace_tables``, ``Frame.with_columns`` and
``Frame.adopt`` do that.

:func:`scan_package` parses each module of a package directory and returns, in
two sets, the functions that call ``Frame(...)`` and those that hold one of:

- a deep ``.copy()``, which is any ``.copy`` call without ``deep=False``, of
  ``<frame>.table(...)``, ``<frame>.link(...)`` or ``<frame>.person``;
- a deep ``.copy()`` of a name bound, in the same function or one around it, to
  one of those three;
- a deep ``.copy()`` of a parameter annotated ``pd.DataFrame`` and named after
  an entity (:data:`ENTITY_TABLE_PARAMETERS`).

It reads names, not types, so it also finds a copy of a ``person`` attribute, or
of a ``table(...)`` result, of an object that isn't a ``Frame``. The UK's
``spi_income.impute_uk_spi_income_support`` copies one: the person table of the
table bundle the UK income-survey clones are built in, which is a whole table too.

It leaves out a ``.copy()`` of selected rows or columns, the shared copying
functions (``copy_table``, ``copy_for_pandas_writes``, ``engine_tables``),
``Frame.adopt``, and copies of donor or survey tables held under other names.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["ENTITY_TABLE_PARAMETERS", "CopyingFunctions", "scan_module", "scan_package"]

#: Parameter names that hold one entity's whole table, in either country.
ENTITY_TABLE_PARAMETERS = frozenset(
    {
        "person",
        "benunit",
        "household",
        "tax_unit",
        "spm_unit",
        "family",
        "marital_unit",
    }
)

_FUNCTION_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


@dataclass(frozen=True)
class CopyingFunctions:
    """The functions that copy whole tables, by how they copy.

    Each is named ``<module>.<function>``, with a dotted path for a method or a
    nested function (``graph_kernels.UKCreateKernel.run``). One that both calls
    the constructor and copies a table is in both sets.
    """

    calling_frame: set[str] = field(default_factory=set)
    copying_a_table: set[str] = field(default_factory=set)

    @property
    def all(self) -> set[str]:
        return self.calling_frame | self.copying_a_table


def scan_package(package_directory: Path) -> CopyingFunctions:
    """The copying functions of every module in ``package_directory``."""

    if not package_directory.is_dir():
        raise ValueError(f"No package directory at {package_directory}.")
    found = CopyingFunctions()
    for module_file in sorted(package_directory.rglob("*.py")):
        module_name = ".".join(
            module_file.relative_to(package_directory).with_suffix("").parts
        )
        tree = ast.parse(module_file.read_text(encoding="utf-8"))
        _visit(tree, (module_name,), frozenset(), found)
    return found


def scan_module(tree: ast.Module, module_name: str) -> CopyingFunctions:
    """The copying functions of one parsed module, named under ``module_name``."""

    found = CopyingFunctions()
    _visit(tree, (module_name,), frozenset(), found)
    return found


def _visit(
    scope: ast.AST,
    scope_names: tuple[str, ...],
    outer_table_names: frozenset[str],
    found: CopyingFunctions,
) -> None:
    """Add ``scope``'s own copies to ``found``, then visit the scopes inside it."""

    statements, inner_scopes = _own_nodes(scope)
    table_names = (outer_table_names - _parameter_names(scope)) | _table_names(
        scope, statements
    )
    name = ".".join(scope_names if len(scope_names) > 1 else (*scope_names, "<module>"))
    if any(_is_frame_construction(node) for node in statements):
        found.calling_frame.add(name)
    if any(_is_table_copy(node, table_names) for node in statements):
        found.copying_a_table.add(name)
    for inner in inner_scopes:
        inner_names = (
            scope_names if isinstance(inner, ast.Lambda) else (*scope_names, inner.name)
        )
        _visit(inner, inner_names, table_names, found)


def _own_nodes(scope: ast.AST) -> tuple[list[ast.AST], list[ast.AST]]:
    """The nodes in ``scope`` outside any function or class inside it, and those
    functions and classes."""

    own: list[ast.AST] = []
    inner_scopes: list[ast.AST] = []
    waiting = list(ast.iter_child_nodes(scope))
    while waiting:
        node = waiting.pop()
        if isinstance(node, (*_FUNCTION_TYPES, ast.ClassDef)):
            inner_scopes.append(node)
            continue
        own.append(node)
        waiting.extend(ast.iter_child_nodes(node))
    return own, inner_scopes


def _parameters(scope: ast.AST) -> list[ast.arg]:
    if not isinstance(scope, _FUNCTION_TYPES):
        return []
    arguments = scope.args
    return [
        parameter
        for parameter in (
            *arguments.posonlyargs,
            *arguments.args,
            arguments.vararg,
            *arguments.kwonlyargs,
            arguments.kwarg,
        )
        if parameter is not None
    ]


def _parameter_names(scope: ast.AST) -> frozenset[str]:
    return frozenset(parameter.arg for parameter in _parameters(scope))


def _table_names(scope: ast.AST, statements: list[ast.AST]) -> frozenset[str]:
    """Names that hold a frame's whole table inside ``scope``."""

    names = {
        parameter.arg
        for parameter in _parameters(scope)
        if parameter.arg in ENTITY_TABLE_PARAMETERS
        and parameter.annotation is not None
        and _names_data_frame(parameter.annotation)
    }
    for node in statements:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign | ast.NamedExpr) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        for target in targets:
            names |= _names_bound_to_tables(target, value)
    return frozenset(names)


def _names_bound_to_tables(target: ast.AST, value: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id} if _is_frame_table(value) else set()
    if (
        isinstance(target, ast.Tuple | ast.List)
        and isinstance(value, ast.Tuple | ast.List)
        and len(target.elts) == len(value.elts)
    ):
        names: set[str] = set()
        for element, element_value in zip(target.elts, value.elts, strict=True):
            names |= _names_bound_to_tables(element, element_value)
        return names
    return set()


def _names_data_frame(annotation: ast.AST) -> bool:
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        annotation = ast.parse(annotation.value, mode="eval").body
    return any(
        (isinstance(node, ast.Attribute) and node.attr == "DataFrame")
        or (isinstance(node, ast.Name) and node.id == "DataFrame")
        for node in ast.walk(annotation)
    )


def _is_frame_table(value: ast.AST) -> bool:
    """Whether ``value`` is ``<frame>.table(...)``, ``<frame>.link(...)`` or
    ``<frame>.person``."""

    if isinstance(value, ast.Call):
        return isinstance(value.func, ast.Attribute) and value.func.attr in {
            "table",
            "link",
        }
    return isinstance(value, ast.Attribute) and value.attr == "person"


def _is_table_copy(node: ast.AST, table_names: frozenset[str]) -> bool:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "copy"
    ):
        return False
    deep_arguments = [
        *node.args[:1],
        *(keyword.value for keyword in node.keywords if keyword.arg == "deep"),
    ]
    if any(
        isinstance(argument, ast.Constant) and argument.value is False
        for argument in deep_arguments
    ):
        return False
    copied = node.func.value
    return _is_frame_table(copied) or (
        isinstance(copied, ast.Name) and copied.id in table_names
    )


def _is_frame_construction(node: ast.AST) -> bool:
    if not isinstance(node, ast.Call):
        return False
    return (isinstance(node.func, ast.Name) and node.func.id == "Frame") or (
        isinstance(node.func, ast.Attribute) and node.func.attr == "Frame"
    )

"""Find the functions in a country's build code that copy whole frame tables.

A deep ``.copy()`` of a frame's table, and the :class:`~microcosm.frame.Frame`
constructor, which deep-copies every table it is given, hold a second copy of
tables that can be many gigabytes. Under pandas copy-on-write neither is needed
to write to some columns and share the rest: ``copy_for_pandas_writes``,
``table_with_weights``, ``Frame.replace_tables``, ``Frame.with_columns`` and
``Frame.adopt`` do that.

:func:`scan_package` parses each module of a package directory and returns, in
two sets, the functions that call ``Frame(...)`` and those that deep-copy a whole
table. A deep copy is any ``.copy`` call without ``deep=False``. These count as a
whole table:

- ``<frame>.table(...)``, ``<frame>.link(...)`` and an attribute named after an
  entity (:data:`ENTITY_TABLE_NAMES`), such as ``<frame>.person``;
- a parameter named after an entity and annotated ``pd.DataFrame``, and each
  parameter or local name the caller gives in ``table_names``;
- one entry of a mapping of tables, or the loop variable that holds each one. Such
  a mapping is what ``engine_tables(...)`` returns, an attribute named in
  :data:`TABLE_MAPPING_ATTRIBUTES`, a ``tables`` parameter annotated as a mapping,
  or a dictionary built or filled from whole tables;
- what a method or function that keeps the rows and columns returns for a whole
  table (:data:`WHOLE_TABLE_METHODS`, :data:`WHOLE_TABLE_FUNCTIONS`);
- a conditional expression with a whole table on either side;
- a name bound to one of these, in the same function or one around it.

A dictionary comprehension over ``<frame>.entities`` or ``<frame>.links`` counts
too when its values hold a deep copy of what another mapping or function gives for
that entity, such as ``ready[entity].copy()``.

It reads names, not types, and one function at a time. So it also finds a copy of
a ``person`` attribute, or of a ``table(...)`` result, of an object that isn't a
``Frame``: the UK's ``spi_income.impute_uk_spi_income_support`` copies the person
table of the table bundle that the UK income-survey clones are built in. It finds
a copy of a name that the function bound to a whole table and then to selected
rows. It doesn't find a copy of a table that another function returned, or of a
``pd.DataFrame`` parameter with any other name, which can hold a whole table or a
raw survey file: ``table_names`` gives those that hold a table. It doesn't follow
a mapping filled by ``update`` or built from pairs, or one kept on an object under
another name.

It leaves out a ``.copy()`` of selected rows or columns, the shared copying
functions (``copy_table``, ``copy_for_pandas_writes``, ``engine_tables``) and
``Frame.adopt``.
"""

from __future__ import annotations

import ast
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

__all__ = [
    "ENTITY_TABLE_NAMES",
    "TABLE_MAPPING_ATTRIBUTES",
    "WHOLE_TABLE_FUNCTIONS",
    "WHOLE_TABLE_METHODS",
    "CopyingFunctions",
    "scan_module",
    "scan_package",
]

#: Parameter and attribute names that hold one entity's whole table, in either
#: country.
ENTITY_TABLE_NAMES = frozenset(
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

#: Attributes that hold a mapping of an object's whole tables.
TABLE_MAPPING_ATTRIBUTES = frozenset({"tables", "link_tables"})

#: Pandas methods that return the table they are called on with every row and
#: column, or without the columns or rows they are told to drop.
WHOLE_TABLE_METHODS = frozenset(
    {
        "assign",
        "astype",
        "copy",
        "drop",
        "fillna",
        "rename",
        "rename_axis",
        "reset_index",
        "set_index",
        "sort_index",
        "sort_values",
    }
)

#: Functions that return a whole table: the one they are given, or a frame's.
WHOLE_TABLE_FUNCTIONS = frozenset(
    {"copy_for_pandas_writes", "copy_table", "table_with_weights"}
)

_FUNCTION_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


@dataclass(frozen=True)
class _Names:
    """The names that hold a whole table, and a mapping of them, in one scope."""

    tables: frozenset[str] = frozenset()
    mappings: frozenset[str] = frozenset()

    def without(self, hidden: frozenset[str]) -> _Names:
        return _Names(self.tables - hidden, self.mappings - hidden)

    def joined_with(self, other: _Names) -> _Names:
        return _Names(self.tables | other.tables, self.mappings | other.mappings)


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


def scan_package(
    package_directory: Path, *, table_names: Mapping[str, str] | None = None
) -> CopyingFunctions:
    """The copying functions of every module in ``package_directory``.

    Args:
        package_directory: The folder that holds the modules.
        table_names: For each function named here, as the result names it, the
            parameter or local name that holds a whole table where the scan's
            rules can't tell.

    Raises:
        ValueError: If there is no such folder, or if a function named in
            ``table_names`` isn't there or doesn't bind the name.
    """

    if not package_directory.is_dir():
        raise ValueError(f"No package directory at {package_directory}.")
    scan = _Scan(table_names or {})
    for module_file in sorted(package_directory.rglob("*.py")):
        module_name = ".".join(
            module_file.relative_to(package_directory).with_suffix("").parts
        )
        tree = ast.parse(module_file.read_text(encoding="utf-8"))
        scan.visit(tree, (module_name,), _Names())
    return scan.result()


def scan_module(
    tree: ast.Module,
    module_name: str,
    *,
    table_names: Mapping[str, str] | None = None,
) -> CopyingFunctions:
    """The copying functions of one parsed module, named under ``module_name``;
    ``table_names`` is as for :func:`scan_package`."""

    scan = _Scan(table_names or {})
    scan.visit(tree, (module_name,), _Names())
    return scan.result()


class _Scan:
    """The functions found so far, and the caller's table names not yet met."""

    def __init__(self, table_names: Mapping[str, str]) -> None:
        self._table_names = table_names
        self._not_met = dict(table_names)
        self._found = CopyingFunctions()

    def result(self) -> CopyingFunctions:
        if self._not_met:
            missing = ", ".join(
                f"{function}: {table_name}"
                for function, table_name in sorted(self._not_met.items())
            )
            raise ValueError(f"No function binds these table names: {missing}.")
        return self._found

    def visit(
        self, scope: ast.AST, scope_names: tuple[str, ...], outer_names: _Names
    ) -> None:
        """Add ``scope``'s own copies, then visit the scopes inside it."""

        statements, inner_scopes = _own_nodes(scope)
        name = ".".join(
            scope_names if len(scope_names) > 1 else (*scope_names, "<module>")
        )
        parameters = _parameters(scope)
        bound_here = _bound_names(parameters, statements)
        given = frozenset({self._table_names.get(name)}) & bound_here
        if given:
            self._not_met.pop(name, None)
        names = _names_in(
            statements,
            outer_names.without(bound_here)
            .joined_with(_names_of_parameters(parameters))
            .joined_with(_Names(tables=given)),
        )
        if any(_is_frame_construction(node) for node in statements):
            self._found.calling_frame.add(name)
        if any(_copies_a_table(node, names) for node in statements):
            self._found.copying_a_table.add(name)
        # A name bound in a class body isn't visible in the class's methods.
        names_inside = outer_names if isinstance(scope, ast.ClassDef) else names
        for inner in inner_scopes:
            inner_names = (
                scope_names
                if isinstance(inner, ast.Lambda)
                else (*scope_names, inner.name)
            )
            self.visit(inner, inner_names, names_inside)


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


def _bound_names(
    parameters: list[ast.arg], statements: list[ast.AST]
) -> frozenset[str]:
    """The names that belong to a scope: its parameters and what it assigns, but
    not the names it declares ``nonlocal`` or ``global``."""

    from_outside = {
        name
        for node in statements
        if isinstance(node, ast.Nonlocal | ast.Global)
        for name in node.names
    }
    assigned = {
        node.id
        for node in statements
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    return frozenset(
        ({parameter.arg for parameter in parameters} | assigned) - from_outside
    )


def _names_in(statements: list[ast.AST], names: _Names) -> _Names:
    """``names``, with those that ``statements`` bind to a whole table or to a
    mapping of them."""

    bindings = [binding for node in statements for binding in _bindings(node)]
    while True:
        # Repeated, because a name can be bound to another that comes later here.
        widened = names
        for target, value in bindings:
            widened = widened.joined_with(_names_bound(target, value, widened))
        if widened == names:
            return names
        names = widened


def _names_of_parameters(parameters: list[ast.arg]) -> _Names:
    annotated = [
        (parameter.arg, _annotation_names(parameter.annotation))
        for parameter in parameters
        if parameter.annotation is not None
    ]
    return _Names(
        tables=frozenset(
            name
            for name, types in annotated
            if name in ENTITY_TABLE_NAMES and "DataFrame" in types
        ),
        mappings=frozenset(
            name
            for name, types in annotated
            if name == "tables" and types & {"Mapping", "MutableMapping", "dict"}
        ),
    )


def _annotation_names(annotation: ast.AST) -> set[str]:
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        annotation = ast.parse(annotation.value, mode="eval").body
    return {
        node.attr if isinstance(node, ast.Attribute) else node.id
        for node in ast.walk(annotation)
        if isinstance(node, ast.Attribute | ast.Name)
    }


@dataclass(frozen=True)
class _EachOf:
    """What a loop variable holds: each value of the iterated expression."""

    iterated: ast.AST


def _bindings(node: ast.AST) -> list[tuple[ast.AST, ast.AST | _EachOf]]:
    """Each target that ``node`` binds, with what it binds it to."""

    if isinstance(node, ast.Assign):
        return [(target, node.value) for target in node.targets]
    if isinstance(node, ast.AnnAssign | ast.NamedExpr) and node.value is not None:
        return [(node.target, node.value)]
    if isinstance(node, ast.For | ast.AsyncFor | ast.comprehension):
        return [(node.target, _EachOf(node.iter))]
    return []


def _names_bound(target: ast.AST, value: ast.AST | _EachOf, names: _Names) -> _Names:
    """The names in ``target`` that hold a whole table, or a mapping of them."""

    if isinstance(value, _EachOf):
        table_target = _table_target_of_loop(target, value.iterated, names)
        return _Names(
            tables=frozenset(
                {table_target.id} if isinstance(table_target, ast.Name) else ()
            )
        )
    if isinstance(target, ast.Name):
        return _Names(
            tables=frozenset({target.id} if _is_table(value, names) else ()),
            mappings=frozenset({target.id} if _is_mapping(value, names) else ()),
        )
    if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
        # ``tables[entity] = <table>`` fills a dictionary with tables.
        return _Names(
            mappings=frozenset({target.value.id} if _is_table(value, names) else ())
        )
    bound = _Names()
    if (
        isinstance(target, ast.Tuple | ast.List)
        and isinstance(value, ast.Tuple | ast.List)
        and len(target.elts) == len(value.elts)
    ):
        for element, element_value in zip(target.elts, value.elts, strict=True):
            bound = bound.joined_with(_names_bound(element, element_value, names))
    return bound


def _table_target_of_loop(
    target: ast.AST, iterated: ast.AST, names: _Names
) -> ast.AST | None:
    """The part of a loop's target that holds each whole table, if any."""

    while isinstance(iterated, ast.Call) and _called_name(iterated) in {
        "list",
        "reversed",
        "sorted",
        "tuple",
    }:
        if not iterated.args:
            return None
        iterated = iterated.args[0]
    if isinstance(iterated, ast.Tuple | ast.List):
        holds_a_table = any(_is_table(element, names) for element in iterated.elts)
        return target if holds_a_table else None
    if not (
        isinstance(iterated, ast.Call)
        and isinstance(iterated.func, ast.Attribute)
        and _is_mapping(iterated.func.value, names)
    ):
        return None
    if iterated.func.attr == "values":
        return target
    if (
        iterated.func.attr == "items"
        and isinstance(target, ast.Tuple)
        and len(target.elts) == 2
    ):
        return target.elts[1]
    return None


def _is_table(value: ast.AST, names: _Names) -> bool:
    """Whether ``value`` is a whole table, by the rules in the module's docstring."""

    if isinstance(value, ast.Name):
        return value.id in names.tables
    if isinstance(value, ast.Attribute):
        return value.attr in ENTITY_TABLE_NAMES
    if isinstance(value, ast.Subscript):
        return _is_mapping(value.value, names)
    if isinstance(value, ast.IfExp):
        return _is_table(value.body, names) or _is_table(value.orelse, names)
    if not isinstance(value, ast.Call):
        return False
    if _called_name(value) in WHOLE_TABLE_FUNCTIONS:
        return True
    return isinstance(value.func, ast.Attribute) and (
        value.func.attr in {"table", "link"}
        or (
            value.func.attr in WHOLE_TABLE_METHODS
            and _is_table(value.func.value, names)
        )
        or (value.func.attr in {"get", "pop"} and _is_mapping(value.func.value, names))
    )


def _is_mapping(value: ast.AST, names: _Names) -> bool:
    """Whether ``value`` is a mapping of whole tables."""

    if isinstance(value, ast.Name):
        return value.id in names.mappings
    if isinstance(value, ast.Attribute):
        return value.attr in TABLE_MAPPING_ATTRIBUTES
    if isinstance(value, ast.DictComp):
        return _is_table(value.value, names)
    if isinstance(value, ast.Dict):
        return any(
            _is_mapping(entry, names) if key is None else _is_table(entry, names)
            for key, entry in zip(value.keys, value.values, strict=True)
        )
    return isinstance(value, ast.Call) and (
        _called_name(value) == "engine_tables"
        or (
            _called_name(value) == "dict"
            and any(_is_mapping(argument, names) for argument in value.args)
        )
    )


def _called_name(call: ast.Call) -> str | None:
    """The last part of the name ``call`` calls, such as ``Frame`` in ``x.Frame()``."""

    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return call.func.id if isinstance(call.func, ast.Name) else None


def _copies_a_table(node: ast.AST, names: _Names) -> bool:
    if isinstance(node, ast.DictComp):
        entity_names = frozenset(
            generator.target.id
            for generator in node.generators
            if isinstance(generator.iter, ast.Attribute)
            and generator.iter.attr in {"entities", "links"}
            and isinstance(generator.target, ast.Name)
        )
        return any(
            _is_deep_copy(part) and _is_of_one_entity(part.func.value, entity_names)
            for part in ast.walk(node.value)
        )
    return _is_deep_copy(node) and _is_table(node.func.value, names)


def _is_of_one_entity(value: ast.AST, entity_names: frozenset[str]) -> bool:
    """Whether ``value`` is looked up by, or computed from, the name of an entity,
    with the rows and columns it then has."""

    if isinstance(value, ast.IfExp):
        return _is_of_one_entity(value.body, entity_names) or _is_of_one_entity(
            value.orelse, entity_names
        )
    if isinstance(value, ast.Subscript):
        given = [value.slice]
    elif isinstance(value, ast.Call):
        if (
            isinstance(value.func, ast.Attribute)
            and value.func.attr in WHOLE_TABLE_METHODS
            and _is_of_one_entity(value.func.value, entity_names)
        ):
            return True
        given = [*value.args, *(keyword.value for keyword in value.keywords)]
    else:
        return False
    return any(isinstance(key, ast.Name) and key.id in entity_names for key in given)


def _is_deep_copy(node: ast.AST) -> bool:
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
    return not any(
        isinstance(argument, ast.Constant) and argument.value is False
        for argument in deep_arguments
    )


def _is_frame_construction(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _called_name(node) == "Frame"

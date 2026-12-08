"""Check a pin registry's entries for the pooled years without importing it.

``check_registry_pins.py REGISTRY ENTRY FIELD YEAR=SHA256...`` reads a module's
source bytes on stdin and finds its top-level assignment to ``REGISTRY``. It
reads the registry only in the shapes the pin modules use, each entry an
``ENTRY(...)`` call with keyword arguments and a literal ``income_year`` and
``FIELD``:

- a dict display keyed by literal years, ``{2025: ENTRY(...), ...}``;
- a comprehension keyed by each entry's own year,
  ``{e.income_year: e for e in (ENTRY(...), ...)}``, with no ``if`` clause;
- either one wrapped in ``MappingProxyType(...)``.

It prints one line per problem and exits 3 when a ``YEAR`` has no readable
entry, has more than one, or pins a digest other than ``SHA256``. It also exits
3 when the registry has another shape, an entry passes positional or unpacked
arguments or a non-literal year or digest, a key differs from its entry's
``income_year``, or another statement may rebind or change ``REGISTRY``:

- a module-level binding of the name: assignment, ``del``, ``for``, ``with``,
  ``def``, ``class``, ``except ... as``, a ``match`` capture or an import;
- a star import, or ``global`` or ``:=`` naming it anywhere (a ``:=`` in a
  module-level decorator, default or comprehension binds the module's name);
- an item or attribute store or ``del`` into an expression that names the
  registry anywhere, such as ``REGISTRY.get(2025).__dict__["sha256"] = ...``
  or ``(REGISTRY if x else {})[2025].__dict__["sha256"] = ...``, or into an
  attribute with the registry's name. The index of the item stored into is
  only read, so it may name the registry (``seen[REGISTRY[2025]] = 1``), but
  an index further in counts (``labels[REGISTRY[2025].year]["x"] = 1``),
  because an item can be the registry itself;
- a call whose callee names the registry anywhere, such as
  ``REGISTRY[2025]()`` or ``next(iter(REGISTRY.values())).__dict__.update()``,
  except ``get``, ``keys``, ``values``, ``items`` and ``copy`` called on the
  registry's bare name. Python calls a decorator with what it decorates and a
  class's ``metaclass=`` to build the class, so each of those that names the
  registry counts as a callee too (``@REGISTRY.update``).

An attribute with the registry's name names it, as in
``sys.modules[__name__].REGISTRY.clear()``. The checker does not work out
which expressions yield the registry or an entry. A view, an iterator, a
conditional, an operator, a container, a lambda or a call built from the
registry counts the same as the registry itself once it is written into or
called through.

It trusts an entry's class as it trusts ``ENTRY(...)``. Reading an entry's
item or attribute, iterating over it, comparing or formatting it, entering it
in a ``with`` statement or naming it as a class base runs methods its class
defines. The checker does not read that class, so it accepts these, although
a class whose ``__getitem__`` or ``__enter__`` changes the entry would move
its pin. The pin modules' entry classes are frozen dataclasses.

A name bound inside a function, a class body, a lambda or a comprehension is
local to it, ``nonlocal`` names a function's variable, and an annotation with
no value binds and stores nothing (``REGISTRY[2025].sha256: str``), so none
of these counts. Stores and calls, decorators included, count in every
scope, though: one naming the registry counts even where a function binds
that name for itself, and a
method call on anything reached through the registry counts even when it only
reads, such as ``REGISTRY[2025].sha256.upper()``, because the checker cannot
tell a read from a write. Each refused form could hide which entry a pooled
year resolves to.

It exits 4 when Python would not compile the source: a broken file, syntax
newer than the running Python, a NUL byte and an unknown encoding look the
same. It exits 2 on a usage error, including a repeated ``YEAR`` or one of
more than four digits. Any other non-zero exit is the checker failing. Problem lines escape every character
outside printable ASCII, so each problem prints as one line.

It decodes the source as Python would (a byte-order mark or a coding line
included) and reads that source, not the imported registry. It trusts that
``ENTRY(income_year=Y, FIELD=X)`` builds an entry whose ``income_year`` is
``Y`` and whose ``FIELD`` is ``X``, and that ``MappingProxyType`` is the
standard one. It does not follow the registry through an alias (a name bound
to it, an entry, a view or an iterator), the arguments of a call whose callee
does not name it (``object.__setattr__(entry, ...)``), a name or attribute
given as a string (``globals()``, ``getattr``, ``setattr``), ``exec`` or
another module. A change made that way still reaches
the base. The base compares each ASEC CLI digest with the
registry's entry for its year when there is one. It refuses an education-
archive year that the registry does not pin, and it checks the bytes it reads
against a digest. The checker runs under route_a.sh's ``PYTHON``, which may be
the system ``python3`` (3.9 on macOS), so it uses nothing newer.

``route_a.sh``'s build-commit check used to search each registry's text for
the digests, so a digest left in a comment, under another year or outside the
registry passed it, and the mismatch could reach the base. The base refuses
an education-archive year its registry does not pin, but compares an ASEC CLI
digest only with an entry the registry has. Parsing the registry closes that
gap (round-1 review of microcosm#1559, Subfleet job
20261109-141302-pr1559-review-r1).
"""

from __future__ import annotations

import ast
import sys
import warnings
from collections.abc import Iterator, Sequence

USAGE = "usage: check_registry_pins.py REGISTRY ENTRY FIELD YEAR=SHA256..."
#: Exit status for a registry that does not pin each pooled year.
PROBLEMS = 3
#: Exit status for a source the running Python would not compile.
UNPARSED = 4
#: Methods that only read a mapping; a call to any other method of the
#: registry may change it.
_READ_ONLY_METHODS = frozenset({"copy", "get", "items", "keys", "values"})
#: Most digits a ``YEAR`` argument may have.
_YEAR_DIGITS = 4
#: Nodes whose own names are local: a name bound inside one does not rebind
#: the module's.
_SCOPES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


class UnreadableRegistryError(Exception):
    """The registry's value has a shape whose entries cannot be read."""


class UnparsedSourceError(Exception):
    """Python would not compile the source."""


def _called_name(node: ast.expr) -> str | None:
    """The callee's name when it is a bare name, as the pin modules call it."""

    return node.id if isinstance(node, ast.Name) else None


def _mentions(node: ast.AST, registry: str) -> bool:
    """Whether ``registry``'s name appears anywhere in ``node``.

    Any expression can carry the registry or an entry to where it is written
    or called, as ``(registry if x else {})[2025]`` or
    ``next(iter(registry.values()))`` does, so the checker does not model
    which ones do: it refuses the name anywhere in a write's target or a call's
    callee. An attribute with the name counts, since a module object, such as
    ``sys.modules[__name__]``, holds the registry as one.
    """

    return any(
        (isinstance(child, ast.Name) and child.id == registry)
        or (isinstance(child, ast.Attribute) and child.attr == registry)
        for child in ast.walk(node)
    )


def _implicit_callees(node: ast.AST) -> list[ast.expr]:
    """What Python calls at a ``def`` or ``class`` with no call in the source.

    It calls each decorator with what it decorates, and a class's
    ``metaclass=`` to build the class.
    """

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return list(node.decorator_list)
    if isinstance(node, ast.ClassDef):
        return list(node.decorator_list) + [
            keyword.value for keyword in node.keywords if keyword.arg == "metaclass"
        ]
    return []


def _number(value: int) -> str:
    """``value`` in decimal, or in hexadecimal past Python's digit limit.

    From 3.11, Python refuses to write an integer of more than 4,300 decimal
    digits, which a hexadecimal literal key can have.
    """

    try:
        return str(value)
    except ValueError:
        return hex(value)


def _module_level(tree: ast.Module) -> Iterator[ast.AST]:
    """Each node whose name bindings bind at module level.

    A function, class or lambda node itself binds at the level it sits at;
    what it holds does not. The parts of those nodes that Python evaluates at
    module level (decorators, defaults, bases) can bind a name only with
    ``:=``, which :func:`_changes_anywhere` refuses wherever it is.
    """

    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPES):
            stack.extend(ast.iter_child_nodes(node))


def _binds_registry(node: ast.AST, registry: str, exempt: set[int]) -> bool:
    """Whether ``node``, at module level, binds ``registry``."""

    if isinstance(node, ast.Name):
        return (
            node.id == registry
            and not isinstance(node.ctx, ast.Load)
            and id(node) not in exempt
        )
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == registry
    if isinstance(node, ast.ExceptHandler):
        return node.name == registry
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return any(
            (alias.asname or alias.name.split(".")[0]) == registry
            for alias in node.names
        )
    # Match patterns arrived in 3.10; read them by name so 3.9 still runs.
    kind = type(node).__name__
    if kind in ("MatchAs", "MatchStar"):
        return getattr(node, "name", None) == registry
    if kind == "MatchMapping":
        return getattr(node, "rest", None) == registry
    return False


def _changes_anywhere(node: ast.AST, registry: str, unstored: set[int]) -> bool:
    """Whether ``node``, at any level, may rebind or change ``registry``.

    ``unstored`` holds the ids of the targets of annotations with no value,
    which Python reads but does not store into.
    """

    if isinstance(node, ast.Global):
        return registry in node.names
    if isinstance(node, ast.NamedExpr):
        # := in a comprehension binds in the enclosing scope, which may be
        # the module's.
        return isinstance(node.target, ast.Name) and node.target.id == registry
    if isinstance(node, ast.ImportFrom):
        return any(alias.name == "*" for alias in node.names)
    if isinstance(node, (ast.Subscript, ast.Attribute)):
        # A store or del into whatever an expression naming the registry
        # yields, or into an attribute with its name. The index of the item
        # stored into is only read, so it may name it; an index inside
        # node.value counts, since an item can be the registry itself.
        return (
            not isinstance(node.ctx, ast.Load)
            and id(node) not in unstored
            and (
                _mentions(node.value, registry)
                or (isinstance(node, ast.Attribute) and node.attr == registry)
            )
        )
    if isinstance(node, ast.Call):
        callee = node.func
        if (
            isinstance(callee, ast.Attribute)
            and isinstance(callee.value, ast.Name)
            and callee.value.id == registry
        ):
            return callee.attr not in _READ_ONLY_METHODS
        # The arguments are outside the callee, so a call that receives the
        # registry or an entry is not refused (see the module docstring).
        return _mentions(callee, registry)
    return False


def _registry_assignment(tree: ast.Module, registry: str) -> ast.stmt | None:
    """The module's last top-level statement that assigns ``registry`` a value."""

    found = None
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets = [statement.target]
        else:
            continue
        if any(
            isinstance(target, ast.Name) and target.id == registry for target in targets
        ):
            found = statement
    return found


def _other_writes(tree: ast.Module, registry: str, assignment: ast.stmt) -> list[str]:
    """One problem per line that may rebind or change ``registry``.

    ``assignment``'s own binding of the name is not one, but the expressions
    in it are checked like any others.
    """

    exempt = {
        id(target)
        for target in getattr(
            assignment, "targets", [getattr(assignment, "target", None)]
        )
    }
    # An annotation with no value binds nothing and stores nothing. Its
    # target's parts are still read, so they are still walked.
    unstored = {
        id(node.target)
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign) and node.value is None
    }
    exempt |= unstored
    lines = {
        node.lineno
        for node in _module_level(tree)
        if _binds_registry(node, registry, exempt)
    }
    for node in ast.walk(tree):
        if _changes_anywhere(node, registry, unstored):
            lines.add(node.lineno)
        # A decorator or metaclass naming the registry is a callee that
        # does, reported at its own line.
        lines.update(
            callee.lineno
            for callee in _implicit_callees(node)
            if _mentions(callee, registry)
        )
    return [
        f"{registry} may be rebound or changed at line {line}, so one "
        "statement does not show what it holds"
        for line in sorted(lines)
    ]


def _is_entry(node: ast.expr, entry: str) -> bool:
    return isinstance(node, ast.Call) and _called_name(node.func) == entry


def _entries(
    value: ast.expr, registry: str, entry: str
) -> list[tuple[ast.Call, ast.expr | None]]:
    """Each ``entry`` call in ``value`` with its literal key, if it has one.

    Raises :class:`UnreadableRegistryError` for any other shape.
    """

    if (
        isinstance(value, ast.Call)
        and _called_name(value.func) == "MappingProxyType"
        and len(value.args) == 1
        and not value.keywords
    ):
        value = value.args[0]
    if isinstance(value, ast.Dict):
        problems, entries, seen = [], [], set()
        for index, key in enumerate(value.keys):
            item = value.values[index]
            line = item.lineno
            if key is None:
                problems.append(f"{registry} unpacks another mapping at line {line}")
            elif not (isinstance(key, ast.Constant) and type(key.value) is int):
                problems.append(
                    f"{registry}'s key at line {line} is not a literal year"
                )
            elif key.value in seen:
                problems.append(
                    f"{registry} has key {_number(key.value)} twice (line {line})"
                )
            elif not _is_entry(item, entry):
                problems.append(
                    f"{registry}'s value at line {line} is not a {entry}(...) call"
                )
            else:
                seen.add(key.value)
                entries.append((item, key))
        if problems:
            raise UnreadableRegistryError(problems)
        return entries
    if isinstance(value, ast.DictComp):
        (generator, *more) = value.generators
        target = generator.target
        if not (
            not more
            and not generator.ifs
            and not generator.is_async
            and isinstance(target, ast.Name)
            and isinstance(value.value, ast.Name)
            and value.value.id == target.id
            and isinstance(value.key, ast.Attribute)
            and value.key.attr == "income_year"
            and isinstance(value.key.value, ast.Name)
            and value.key.value.id == target.id
            and isinstance(generator.iter, (ast.Tuple, ast.List))
            and all(_is_entry(item, entry) for item in generator.iter.elts)
        ):
            raise UnreadableRegistryError(
                [
                    f"{registry}'s comprehension at line {value.lineno} is not "
                    f"{{e.income_year: e for e in ({entry}(...), ...)}} with no "
                    "if clause, so its entries cannot be read from its source"
                ]
            )
        return [(item, None) for item in generator.iter.elts]
    raise UnreadableRegistryError(
        [
            f"{registry} at line {value.lineno} is not a dict display or "
            f"comprehension of {entry}(...) calls, so its entries cannot be read "
            "from its source"
        ]
    )


def _parse(source: str | bytes) -> ast.Module:
    """Parse ``source`` as Python would compile it.

    Raises :class:`UnparsedSourceError` when Python would not compile it.
    ``ast.parse`` alone accepts some source that ``compile`` refuses, such as
    a repeated keyword argument or a ``return`` outside a function.
    """

    try:
        with warnings.catch_warnings():
            # A SyntaxWarning in the module is not a registry problem.
            warnings.simplefilter("ignore")
            compile(source, "<registry>", "exec", dont_inherit=True)
            return ast.parse(source)
    # Python 3.9 raises ValueError for a NUL byte; later versions raise
    # SyntaxError.
    except (SyntaxError, ValueError, LookupError) as error:
        # An encoding error reports line 0 or none.
        if isinstance(error, SyntaxError) and error.lineno:
            raise UnparsedSourceError(f"{error.msg}, line {error.lineno}") from None
        raise UnparsedSourceError(str(error)) from None


def registry_pins(
    source: str | bytes, registry: str, entry: str, field: str
) -> tuple[dict[int, list[str]], list[str]]:
    """Return each income year's pinned ``field`` values and the problems.

    The first item maps an income year to the ``field`` of every ``entry``
    call in the registry with that ``income_year``. The second lists what
    could not be read. Raises :class:`UnparsedSourceError` when Python would
    not compile the source, ``LookupError`` when it assigns no ``registry``
    and :class:`UnreadableRegistryError` when the registry has another shape.
    """

    tree = _parse(source)
    assignment = _registry_assignment(tree, registry)
    if assignment is None:
        raise LookupError(f"defines no module-level {registry}")
    problems = _other_writes(tree, registry, assignment)
    try:
        entries = _entries(assignment.value, registry, entry)
    except UnreadableRegistryError as error:
        raise UnreadableRegistryError(problems + error.args[0]) from None
    pins: dict[int, list[str]] = {}
    for call, key in entries:
        where = f"{registry}'s {entry} at line {call.lineno}"
        if call.args or any(keyword.arg is None for keyword in call.keywords):
            problems.append(
                f"{where} passes positional or unpacked arguments; this check "
                "reads keywords only"
            )
            continue
        arguments = {keyword.arg: keyword.value for keyword in call.keywords}
        year = arguments.get("income_year")
        digest = arguments.get(field)
        if not (
            isinstance(year, ast.Constant)
            and type(year.value) is int
            and isinstance(digest, ast.Constant)
            and isinstance(digest.value, str)
        ):
            problems.append(f"{where} has no literal income_year and {field}")
            continue
        if key is not None and key.value != year.value:
            problems.append(
                f"{where} is keyed {_number(key.value)} but has income_year "
                f"{_number(year.value)}"
            )
        pins.setdefault(year.value, []).append(digest.value)
    return pins, problems


def pooled_year_problems(
    pins: dict[int, list[str]], registry: str, wanted: dict[int, str]
) -> list[str]:
    """One problem per pooled year whose entry is missing, repeated or wrong."""

    problems = []
    for year, digest in wanted.items():
        found = pins.get(year, [])
        if not found:
            problems.append(
                f"{registry} has no readable income_year {year} entry pinning {digest}"
            )
        elif len(found) > 1:
            problems.append(
                f"{registry} has {len(found)} income_year {year} entries "
                f"({', '.join(found)}), not one pinning {digest}"
            )
        elif found[0] != digest:
            problems.append(f"{registry}[{year}] pins {found[0]}, not {digest}")
    return problems


def _one_line(text: str) -> str:
    """``text`` with each character outside printable ASCII escaped."""

    return "".join(
        character
        if " " <= character <= "~"
        else character.encode("unicode_escape").decode("ascii")
        for character in text
    )


def main(argv: Sequence[str]) -> int:
    if len(argv) < 4:
        print(USAGE, file=sys.stderr)
        return 2
    registry, entry, field, *pairs = argv
    wanted: dict[int, str] = {}
    for pair in pairs:
        year, separator, digest = pair.partition("=")
        # Income years have four digits; a longer string is a usage error
        # before int() sees it, which refuses over 4,300 digits from 3.11.
        if not (
            separator
            and year.isascii()
            and year.isdigit()
            and len(year) <= _YEAR_DIGITS
            and digest
            and int(year) not in wanted
        ):
            print(USAGE, file=sys.stderr)
            return 2
        wanted[int(year)] = digest
    try:
        pins, problems = registry_pins(sys.stdin.buffer.read(), registry, entry, field)
    except UnparsedSourceError as error:
        version = ".".join(str(part) for part in sys.version_info[:3])
        print(
            _one_line(
                f"does not parse under Python {version} ({error.args[0]}): a "
                "broken file, or syntax newer than this Python"
            )
        )
        return UNPARSED
    except LookupError as error:
        problems = [error.args[0]]
    except UnreadableRegistryError as error:
        problems = error.args[0]
    else:
        problems += pooled_year_problems(pins, registry, wanted)
    for problem in problems:
        print(_one_line(problem))
    return PROBLEMS if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

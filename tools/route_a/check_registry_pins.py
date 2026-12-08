"""Check a pin registry's entries for the pooled years without importing it.

``check_registry_pins.py REGISTRY ENTRY FIELD YEAR=SHA256...`` reads a module's
source on stdin and finds its top-level assignment to ``REGISTRY``. It reads
the registry only in the shapes the pin modules use, each entry an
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
``income_year``, or another statement in the module rebinds ``REGISTRY`` (by
assignment, ``del``, ``def``, ``class``, ``except ... as``, a ``match``
capture, ``global``, an import or a star import) or changes it in place (an
item or attribute store through it or one of its entries, or a call of one of
its methods other than ``get``, ``keys``, ``values``, ``items`` and ``copy``).
Each could hide which entry a pooled year resolves to. It exits 4 when the
source does not parse under the running Python, because a broken file and
syntax newer than that Python look the same, and 2 on a usage error. Any other
non-zero exit is the checker failing.

It reads this module's source, not the imported registry, and trusts that
``ENTRY(FIELD=X)`` stores ``X`` and that ``MappingProxyType`` is the standard
one. It does not follow the registry through an alias, a call that receives
it or one of its entries, ``globals()``, ``setattr``, ``exec`` or another
module; the base's own pin check still refuses such an input when it runs. It
runs under route_a.sh's ``PYTHON``, which may be the system ``python3`` (3.9
on macOS), so it uses nothing newer.

``route_a.sh``'s build-commit check used to search each registry's text for
the digests, so a digest left in a comment, under another year or outside the
registry passed it, and the base refused the input later. Parsing the
registry closes that (round-1 review of microcosm#1559, Subfleet job
20261109-141302-pr1559-review-r1).
"""

from __future__ import annotations

import ast
import sys
import warnings
from collections.abc import Sequence

USAGE = "usage: check_registry_pins.py REGISTRY ENTRY FIELD YEAR=SHA256..."
#: Exit status for a registry that does not pin each pooled year.
PROBLEMS = 3
#: Exit status for a source the running Python cannot parse.
UNPARSED = 4
#: Methods that only read a mapping; a call to any other method of the
#: registry may change it.
_READ_ONLY_METHODS = frozenset({"copy", "get", "items", "keys", "values"})


class UnreadableRegistryError(Exception):
    """The registry's value has a shape whose entries cannot be read."""


def _called_name(node: ast.expr) -> str | None:
    """The callee's name when it is a bare name, as the pin modules call it."""

    return node.id if isinstance(node, ast.Name) else None


def _rooted_at(node: ast.expr, registry: str) -> bool:
    """Whether ``node`` is ``registry`` or an item or attribute chain from it."""

    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return isinstance(node, ast.Name) and node.id == registry


def _bound_names(node: ast.AST) -> list[str]:
    """Names a statement or pattern binds without an ``ast.Name`` node."""

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.ExceptHandler):
        return [node.name] if node.name else []
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return list(node.names)
    # Match patterns arrived in 3.10; read them by name so 3.9 still runs.
    kind = type(node).__name__
    if kind in ("MatchAs", "MatchStar"):
        return [node.name] if node.name else []
    if kind == "MatchMapping":
        return [node.rest] if node.rest else []
    return []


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
    """One problem per line, outside ``assignment``, that may change ``registry``."""

    own = {
        id(target)
        for target in getattr(
            assignment, "targets", [getattr(assignment, "target", None)]
        )
    }
    lines = set()
    for node in ast.walk(tree):
        if registry in _bound_names(node):
            lines.add(node.lineno)
        if isinstance(node, ast.Name) and node.id == registry:
            if not isinstance(node.ctx, ast.Load) and id(node) not in own:
                lines.add(node.lineno)
        elif isinstance(node, (ast.Subscript, ast.Attribute)):
            if not isinstance(node.ctx, ast.Load) and _rooted_at(node.value, registry):
                lines.add(node.lineno)
        elif isinstance(node, ast.Call):
            method = node.func
            if (
                isinstance(method, ast.Attribute)
                and isinstance(method.value, ast.Name)
                and method.value.id == registry
                and method.attr not in _READ_ONLY_METHODS
            ):
                lines.add(node.lineno)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound in (registry, "*"):
                    lines.add(node.lineno)
    return [
        f"{registry} is also assigned or changed at line {line}, so one "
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
                problems.append(f"{registry} has key {key.value} twice (line {line})")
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


def registry_pins(
    source: str, registry: str, entry: str, field: str
) -> tuple[dict[int, list[str]], list[str]]:
    """Return each income year's pinned ``field`` values and the problems.

    The first item maps an income year to the ``field`` of every ``entry``
    call in the registry with that ``income_year``. The second lists what
    could not be read. Raises ``SyntaxError`` when the source does not parse,
    ``LookupError`` when it assigns no ``registry`` and
    :class:`UnreadableRegistryError` when the registry has another shape.
    """

    with warnings.catch_warnings():
        # A SyntaxWarning in the module is not a registry problem.
        warnings.simplefilter("ignore")
        tree = ast.parse(source)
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
                f"{where} is keyed {key.value} but has income_year {year.value}"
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


def main(argv: Sequence[str]) -> int:
    if len(argv) < 4:
        print(USAGE, file=sys.stderr)
        return 2
    registry, entry, field, *pairs = argv
    wanted: dict[int, str] = {}
    for pair in pairs:
        year, separator, digest = pair.partition("=")
        if not (separator and year.isascii() and year.isdigit() and digest):
            print(USAGE, file=sys.stderr)
            return 2
        wanted[int(year)] = digest
    try:
        pins, problems = registry_pins(sys.stdin.read(), registry, entry, field)
    except SyntaxError as error:
        version = ".".join(str(part) for part in sys.version_info[:3])
        print(
            f"does not parse under Python {version} ({error.msg}, line "
            f"{error.lineno}): a broken file, or syntax newer than this Python"
        )
        return UNPARSED
    except LookupError as error:
        problems = [error.args[0]]
    except UnreadableRegistryError as error:
        problems = error.args[0]
    else:
        problems += pooled_year_problems(pins, registry, wanted)
    for problem in problems:
        print(problem)
    return PROBLEMS if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

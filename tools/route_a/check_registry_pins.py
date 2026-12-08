"""Check a pin registry's entries for the pooled years without importing it.

``check_registry_pins.py REGISTRY ENTRY FIELD YEAR=SHA256...`` reads a module's
source on stdin and finds its module-level assignment to ``REGISTRY``. It reads
every ``ENTRY(...)`` call inside that value: the entry's ``income_year`` and
its ``FIELD``, as keywords or as positional arguments in the order ``ENTRY``
declares its fields in the same source. It prints one line per problem and
exits 1 when a ``YEAR`` has no entry, has more than one, or pins a digest other
than ``SHA256``. It also refuses an entry whose ``income_year`` or ``FIELD`` is
not a literal, an entry whose dictionary key differs from its ``income_year``,
and a comprehension with an ``if`` clause, because each could hide which entry
a pooled year resolves to. It exits 2 on a usage error.

``route_a.sh``'s build-commit check used to search each registry's text for
the digests, so a digest left in a comment, under another year or outside the
registry passed it, and the base refused the input later. Parsing the
registry closes that (round-1 review of microcosm#1559, Subfleet job
20261109-141302-pr1559-review-r1). Entries added by later statements, such as
``REGISTRY[2026] = ...``, are not read, so a year pinned only that way is
reported missing.
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Sequence

USAGE = "usage: check_registry_pins.py REGISTRY ENTRY FIELD YEAR=SHA256..."


def _called_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _registry_value(tree: ast.Module, registry: str) -> ast.expr | None:
    """The value of the module's last top-level assignment to ``registry``."""

    value = None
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
            value = statement.value
    return value


def _declared_fields(tree: ast.Module, entry: str) -> list[str]:
    """``entry``'s annotated fields, in order, if the source defines it."""

    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == entry:
            return [
                statement.target.id
                for statement in node.body
                if isinstance(statement, ast.AnnAssign)
                and isinstance(statement.target, ast.Name)
            ]
    return []


def registry_pins(
    source: str, registry: str, entry: str, field: str
) -> tuple[dict[int, list[str]], list[str]]:
    """Return each income year's pinned ``field`` values and the problems.

    The first item maps an income year to the ``field`` of every ``entry``
    call in the registry's value with that ``income_year``. The second lists
    what could not be read. Raises ``SyntaxError`` when the source does not
    parse and ``LookupError`` when it assigns no ``registry``.
    """

    tree = ast.parse(source)
    value = _registry_value(tree, registry)
    if value is None:
        raise LookupError(f"defines no module-level {registry}")
    fields = _declared_fields(tree, entry)
    dictionary_keys: dict[int, ast.expr] = {}
    for node in ast.walk(value):
        if isinstance(node, ast.Dict):
            for key, item in zip(node.keys, node.values, strict=True):
                if key is not None:
                    dictionary_keys[id(item)] = key
    pins: dict[int, list[str]] = {}
    problems: list[str] = [
        f"{registry} filters its entries at line {node.ifs[0].lineno}, so the "
        "years it keeps cannot be read from its source"
        for node in ast.walk(value)
        if isinstance(node, ast.comprehension) and node.ifs
    ]
    for node in ast.walk(value):
        if not (isinstance(node, ast.Call) and _called_name(node.func) == entry):
            continue
        where = f"{registry}'s {entry} at line {node.lineno}"
        if len(node.args) > len(fields):
            problems.append(
                f"{where} passes {len(node.args)} positional arguments, and "
                f"this source declares {len(fields)} {entry} fields"
            )
            continue
        arguments = dict(zip(fields, node.args, strict=False))
        arguments.update(
            {keyword.arg: keyword.value for keyword in node.keywords if keyword.arg}
        )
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
        key = dictionary_keys.get(id(node))
        if key is not None and not (
            isinstance(key, ast.Constant) and key.value == year.value
        ):
            problems.append(
                f"{where} is keyed {ast.unparse(key)} but has income_year {year.value}"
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
                f"{registry} has no income_year {year} entry pinning {digest}"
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
        if not (separator and year.isdigit() and digest):
            print(USAGE, file=sys.stderr)
            return 2
        wanted[int(year)] = digest
    try:
        pins, problems = registry_pins(sys.stdin.read(), registry, entry, field)
    except SyntaxError as error:
        print(f"does not parse as Python ({error.msg}, line {error.lineno})")
        return 1
    except LookupError as error:
        print(error.args[0])
        return 1
    problems += pooled_year_problems(pins, registry, wanted)
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

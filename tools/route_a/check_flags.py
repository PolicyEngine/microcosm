"""Check CLI flags against add_argument declarations without importing an engine.

``check_flags.py FLAG...`` reads a tool's source on stdin and exits 1 naming
every flag none of its ``add_argument`` calls declares. ``--in-function NAME``
first narrows the source to the function ``NAME``, for a tool with two parsers:
the release tool's certification parser is ``_certify_parser``, and its build
parser declares flags of the same names (microcosm#1585 item 11). A source
without ``NAME`` exits 1 even when no flag is given, so a commit that cannot
certify is refused at the certified tier too (review of #1681).
"""

from __future__ import annotations

import ast
import sys
from collections.abc import Iterable


def option_constants(tree: ast.Module) -> dict[str, set[str]]:
    """The names the source assigns an option string to at its top level,
    such as host_resources' ``MAX_CORES_OPTION: Final = "--max-cores"``,
    each with every option it is assigned (a name two modules assign
    differently has both). A name a function or class assigns is not read:
    the same name can hold another option elsewhere."""
    constants: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        if not (
            isinstance(value, ast.Constant)
            and isinstance(value.value, str)
            and value.value.startswith("-")
        ):
            continue
        for target in targets:
            if isinstance(target, ast.Name):
                constants.setdefault(target.id, set()).add(value.value)
    return constants


def declared_flags(source: str, *, function: str | None = None) -> set[str]:
    """Read the option names the tool's argument parser declares: literal
    ones, and those an ``add_argument`` call names by a constant the source
    assigns an option string to.

    With ``function``, only the ``add_argument`` calls inside that function
    count; a source without it declares nothing.
    """
    tree = ast.parse(source)
    constants = option_constants(tree)
    if function is not None:
        scopes = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == function
        ]
    else:
        scopes = [tree]
    declared: set[str] = set()
    for scope in scopes:
        for node in ast.walk(scope):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
            ):
                continue
            for argument in node.args:
                if (
                    isinstance(argument, ast.Constant)
                    and isinstance(argument.value, str)
                    and argument.value.startswith("-")
                ):
                    declared.add(argument.value)
                elif isinstance(argument, ast.Name):
                    declared |= constants.get(argument.id, set())
    return declared


def defines_function(source: str, function: str) -> bool:
    """Whether ``source`` defines a function named ``function``."""
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == function
        for node in ast.walk(ast.parse(source))
    )


def missing_flags(
    source: str, flags: Iterable[str], *, function: str | None = None
) -> list[str]:
    """Return undeclared options, including options supplied as --flag=value."""
    return sorted(
        {flag.split("=", 1)[0] for flag in flags}
        - declared_flags(source, function=function)
    )


def main() -> int:
    flags = sys.argv[1:]
    function = None
    if flags[:1] == ["--in-function"]:
        if len(flags) < 2:
            print("usage: check_flags.py [--in-function NAME] FLAG...", file=sys.stderr)
            return 2
        function, flags = flags[1], flags[2:]
    source = sys.stdin.read()
    if function is not None and not defines_function(source, function):
        print(f"the source defines no function {function}", file=sys.stderr)
        return 1
    missing = missing_flags(source, flags, function=function)
    if missing:
        parser = function if function else "release parser"
        print(f"{parser} does not declare: " + " ".join(missing), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

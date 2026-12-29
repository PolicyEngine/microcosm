"""Shared helpers for the tests of the US tools' checks (microcosm#1585 item 11).

Each part of us/checks.json is evaluated by one build tool whose gate functions the
bindings call through the tool's own globals, so the tests load the tools
the way their own tests do: by path, without engines. Every part's tool
decides its checks through a check run (``check_run``): the base builder,
the multispine pool, Route A's release-check preflight, the national release
and the ACS local tool.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import ModuleType

from test_support.paths import paths_for

#: Each part of us/checks.json and the build tool that evaluates it. The
#: national tool also decides certification's ``national_release`` part; the
#: promotion parts have no tool, since their check reads stored builds.
US_GATE_PART_TOOLS = {
    "base": "build_us_puf_support_base",
    "pool": "build_us_multispine_pool",
    "release_check_preflight": "preflight_us_release_gates",
    "national": "build_us_fiscal_refresh_release",
    "national_release": "build_us_fiscal_refresh_release",
    "local": "build_us_acs_local_release",
}


def us_gate_tool_path(part: str) -> Path:
    return (
        paths_for("microcosm-build").repository
        / "tools"
        / f"{US_GATE_PART_TOOLS[part]}.py"
    )


def load_us_gate_tool(part: str) -> ModuleType:
    """The part's build tool, loaded once per process: two parts one tool
    evaluates get the same module."""

    return _load_tool(US_GATE_PART_TOOLS[part])


@cache
def _load_tool(tool_name: str) -> ModuleType:
    path = paths_for("microcosm-build").repository / "tools" / f"{tool_name}.py"
    name = f"us_tool_checks_{tool_name}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _literal_string(node: ast.AST) -> str | None:
    return (
        node.value
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        else None
    )


#: Package modules where a part runs a stage inside a runtime function
#: rather than in its tool.
US_GATE_PART_RUNTIME_SITES = {
    "release_check_preflight": ("microcosm.build.us_runtime.release_gate_preflight",),
}

#: The tools' helpers that run a stage at a place of their check run: the
#: first argument names the stage.
CHECK_PLACE_HELPERS = frozenset(
    {
        "_base_check",
        "_base_stage",
        "_national_check",
        "_national_stage",
        "_national_tail_survival",
        "_national_waiting_check",
        "_finalize_check",
        "_local_check",
        "_local_stage",
    }
)
#: Those of them whose stage a later stage's call decides.
_WAITING_PLACE_HELPERS = frozenset({"_national_waiting_check", "_finalize_check"})

_HELPERS = CHECK_PLACE_HELPERS | {"run_stage"}


def _module_path(module: str) -> Path:
    relative = module.removeprefix("microcosm.build.").replace(".", "/")
    return (
        paths_for("microcosm-build").repository
        / "packages/microcosm-build/src/microcosm/build"
        / f"{relative}.py"
    )


def _name_reader(tree: ast.Module) -> Callable[[ast.AST], str | None]:
    """Reads the string a place names its stage with: a literal, or one of
    the module's constants."""

    constants = {
        target.id: value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and (value := _literal_string(node.value)) is not None
        for target in node.targets
        if isinstance(target, ast.Name)
    }

    def named(node: ast.AST) -> str | None:
        if isinstance(node, ast.Name):
            return constants.get(node.id)
        return _literal_string(node)

    return named


@dataclass(frozen=True)
class StagePlace:
    """One place of a build tool that runs a stage: whether the stage waits
    there for a later stage's call to decide it, and whether a check that
    crashes there always stops the build (``degraded=False``)."""

    stage: str
    waits: bool
    stops_on_a_crash: bool = False


def stage_places_in_call_order(part: str, *starts: str) -> list[StagePlace]:
    """The places the part's tool runs its stages at, in the order its source
    reaches them from the functions ``starts``, one after another.

    Walks each function and, in place of each call, the tool function it
    calls, so it reads the tool itself and not a table of its places. Every
    branch counts, whatever its condition.
    """

    tree = ast.parse(us_gate_tool_path(part).read_text(encoding="utf-8"))
    named = _name_reader(tree)
    functions = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    places: list[StagePlace] = []

    def visit(node: ast.AST, calling: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            visit(child, calling)
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
            return
        name = node.func.id
        if name in CHECK_PLACE_HELPERS or name == "run_stage":
            stage = named(node.args[0]) if node.args else None
            if stage is not None:
                waits = name in _WAITING_PLACE_HELPERS or any(
                    keyword.arg == "decide_at" for keyword in node.keywords
                )
                stops_on_a_crash = any(
                    keyword.arg == "degraded"
                    and isinstance(keyword.value, ast.Constant)
                    and keyword.value.value is False
                    for keyword in node.keywords
                )
                places.append(StagePlace(stage, waits, stops_on_a_crash))
        elif name in functions and name not in calling:
            visit(functions[name], (*calling, name))

    for start in starts:
        visit(functions[start], (start,))
    return places


def _places(path: Path) -> list[tuple[str, str]]:
    """Each call in ``path`` that runs a stage: (stage, where)."""

    tree = ast.parse(path.read_text())
    named = _name_reader(tree)
    places = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name not in _HELPERS:
            continue
        stage = named(node.args[0])
        if stage is not None:
            places.append((stage, f"{path.name}:{node.lineno}"))
    return places


def entry_sites(part: str) -> list[tuple[str, str]]:
    """Every place a part runs its entries: (entry id, where).

    Reads the part's tool and the runtime modules it runs stages in: a call
    to ``run_stage`` or to one of the tools' check run helpers, whose first
    argument is a stage name, as a literal or a constant of the module,
    which stands for each entry of that stage. A stage that holds no entry,
    such as ``local.finalize``, whose call decides the stages before it,
    stands for none; a name that is neither a stage nor an entry stands for
    itself, so a test sees it. Where two parts share a tool (``national``
    and ``national_release``), a place that runs the other part's stage is
    that part's, not this one's.
    """

    from microcosm.build.us_runtime.battery_bindings import us_part_manifest

    manifest = us_part_manifest(part)
    stages: dict[str, list[str]] = {phase: [] for phase in manifest.phases}
    for entry in manifest.gates:
        stages.setdefault(entry.phase, []).append(entry.id)
    other_parts_stages = {
        phase
        for other, tool in US_GATE_PART_TOOLS.items()
        if other != part and tool == US_GATE_PART_TOOLS[part]
        for phase in us_part_manifest(other).phases
    } - set(stages)
    places = _places(us_gate_tool_path(part))
    for module in US_GATE_PART_RUNTIME_SITES.get(part, ()):
        places.extend(_places(_module_path(module)))
    return [
        (entry_id, where)
        for stage, where in places
        if stage not in other_parts_stages
        for entry_id in stages.get(stage, [stage])
    ]


# ---------------------------------------------------------------------------
# Stand-in gates: every gate a part's bindings call, answering a verdict
# ---------------------------------------------------------------------------


def gate_namespace(tool: ModuleType, reference: str) -> tuple[dict, str]:
    """The namespace a binding resolves ``reference`` in, and the name."""

    namespace, _, name = reference.partition(":")
    if namespace == "tool":
        return vars(tool), name
    return vars(importlib.import_module(namespace)), name


def part_check_specs(part: str) -> dict:
    """The spec of each check the part's entries name, by check name.

    ``us_weights_audit`` is left out: it calls the shared fit weight audit
    over the fits' real records, which no stand-in replaces.
    """

    from microcosm.build.us_runtime.battery_bindings import (
        US_CHECK_SPECS,
        us_part_manifest,
    )

    names = {entry.gate for entry in us_part_manifest(part).gates}
    return {
        name: US_CHECK_SPECS[name]
        for name in sorted(names)
        if name in US_CHECK_SPECS and name != "us_weights_audit"
    }


def require_part_checks(part: str, checks) -> None:
    """Refuse a check name that no entry of the part names, such as an old
    one: no stand-in would fail, and the test would not notice."""

    unknown = sorted(set(checks) - set(part_check_specs(part)))
    if unknown:
        raise ValueError(f"no {part} entry names the check(s) {unknown}.")


def stand_in_gates(monkeypatch, part: str, tool: ModuleType, *, failing=()) -> None:
    """Replace every gate the part's checks call with a stand-in verdict.

    A check in ``failing`` fails with one line; a refusal-style check
    raises its refusal instead. A name in ``failing`` that no entry of the
    part names is refused. A function that reads an argument from the frame
    (``frame_arguments``) gives nothing, because the frame may be a stand-in.
    """

    from microcosm.build.gates import GateResult

    specs = part_check_specs(part)
    require_part_checks(part, failing)
    for spec in specs.values():
        target, name = gate_namespace(tool, spec.gate)
        failed = spec.check in failing
        result = (
            GateResult(
                name=spec.legacy_name,
                passed=False,
                failures=(f"{spec.check}: stand-in.",),
            )
            if failed
            else GateResult(name=spec.legacy_name, passed=True)
        )
        lines = list(result.failures)
        if failed and spec.refusals:

            def gate(*args, _refusal=spec.refusals[0], _line=lines[0], **kwargs):
                raise _refusal(_line)

        else:
            value = {
                "result": result,
                "receipt": {"passed": True},
                "failures": lines,
                "failures_and_details": (lines, {}),
                "result_and_details": (result, {}),
                "failure_or_none": lines[0] if lines else None,
                "mapping": {"passed": not failed, "failures": lines},
            }[spec.returns]

            def gate(*args, _value=value, **kwargs):
                return _value

        monkeypatch.setitem(target, name, gate)
        for reference in spec.frame_arguments.values():
            reader, reader_name = gate_namespace(tool, reference)
            monkeypatch.setitem(reader, reader_name, lambda _frame: None)

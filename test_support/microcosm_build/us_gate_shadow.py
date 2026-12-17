"""Shared helpers for the US gate battery's tests (microcosm#1585 item 11).

Each US scope is evaluated by one build tool whose gate functions the
bindings call through the tool's own globals, so the tests load the tools
the way their own tests do: by path, without engines. The base builder's
gates are the battery's; the other tools still run it in shadow.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from functools import cache
from pathlib import Path
from types import ModuleType

import pytest

from microcosm.build.us_runtime.gate_shadow import US_GATE_SHADOW_SWITCH
from test_support.paths import paths_for


def arm_us_tool_gate_shadows(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the build tools arm their shadows in this test.

    ``packages/microcosm-build/tests/conftest.py`` turns them off for every
    test; a shadow test turns them back on before it drives a tool.
    """

    monkeypatch.delenv(US_GATE_SHADOW_SWITCH, raising=False)


#: Scope to the build tool that evaluates it.
US_GATE_SCOPE_TOOLS = {
    "us_base": "build_us_puf_support_base",
    "us_pool": "build_us_multispine_pool",
    "us_national": "build_us_fiscal_refresh_release",
    "us_local": "build_us_acs_local_release",
}


def us_gate_tool_path(scope: str) -> Path:
    return (
        paths_for("microcosm-build").repository
        / "tools"
        / f"{US_GATE_SCOPE_TOOLS[scope]}.py"
    )


@cache
def load_us_gate_tool(scope: str) -> ModuleType:
    """The scope's build tool, loaded once per process."""

    path = us_gate_tool_path(scope)
    name = f"us_gate_shadow_{US_GATE_SCOPE_TOOLS[scope]}"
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


def _lambda_call_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Lambda) and isinstance(node.body, ast.Call):
        func = node.body.func
        if isinstance(func, ast.Name):
            return func.id
    return None


#: Package modules where a scope observes a gate inside a runtime function
#: rather than in its tool.
US_GATE_SCOPE_RUNTIME_SITES = {
    "us_pool": ("microcosm.build.us_runtime.multispine_pool",),
}

_HELPERS = frozenset(
    {
        # The base builder's sites, where the battery decides.
        "_battery_gate",
        "_battery_gates",
        "_battery_frame_gate",
        # The shadow sites.
        "shadow_gate",
        "shadow_failures",
        "shadow_check",
        "shadow_not_run",
        "shadow_value",
        "_shadow_frame_gate",
        "_observe_frame_gate",
        "_shadow_tail_survival",
        "_shadow_local_frame_gate",
        "_shadow_local_refusal",
    }
)


def _module_path(module: str) -> Path:
    relative = module.removeprefix("microcosm.build.").replace(".", "/")
    return (
        paths_for("microcosm-build").repository
        / "packages/microcosm-build/src/microcosm/build"
        / f"{relative}.py"
    )


def _sites(path: Path, namespace: str) -> list[tuple[str, str | None, str]]:
    tree = ast.parse(path.read_text())
    sites = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name not in _HELPERS:
            continue
        first = node.args[0]
        # A site that evaluates several entries together names them in a
        # tuple of literals.
        entry_ids = (
            [_literal_string(element) for element in first.elts]
            if isinstance(first, (ast.Tuple, ast.List))
            else [_literal_string(first)]
        )
        if not entry_ids or None in entry_ids:
            continue
        gate = _lambda_call_name(node.args[1]) if len(node.args) > 1 else None
        reference = None if gate is None else f"{namespace}:{gate}"
        sites.extend(
            (entry_id, reference, f"{path.name}:{node.lineno}")
            for entry_id in entry_ids
        )
    return sites


def shadow_wiring(scope: str) -> list[tuple[str, str | None, str]]:
    """Every gate site of a scope: (entry id, gate reference, where).

    Reads the scope's tool and the runtime modules it observes gates in: a
    call to one of the shadow helpers, or to one of the base builder's
    battery helpers, whose first argument is an entry id literal or a tuple
    of them. The gate reference names the function today's lambda calls at
    a shadow site, as a binding names it (``tool:<name>`` in the tool,
    ``<module>:<name>`` in a runtime module), when the site has one; a
    battery site has none, since the battery's binding calls the gate.
    """

    sites = _sites(us_gate_tool_path(scope), "tool")
    for module in US_GATE_SCOPE_RUNTIME_SITES.get(scope, ()):
        sites.extend(_sites(_module_path(module), module))
    return sites


# ---------------------------------------------------------------------------
# Stand-in gates: every gate a scope's bindings call, answering a verdict
# ---------------------------------------------------------------------------


def _verdicts():
    from microcosm.build.us_runtime.gate_shadow import LegacyVerdict

    return {
        "result": LegacyVerdict.from_result,
        "receipt": lambda value: LegacyVerdict.from_failures(()),
        "failures": LegacyVerdict.from_failures,
        "failures_and_details": lambda value: LegacyVerdict.from_failures(value[0]),
        "result_and_details": lambda value: LegacyVerdict.from_result(value[0]),
        "failure_or_none": lambda value: LegacyVerdict.from_failures(
            [] if value is None else [value]
        ),
        "mapping": lambda value: LegacyVerdict.from_failures(
            () if value["passed"] else value["failures"]
        ),
    }


def gate_namespace(tool: ModuleType, reference: str) -> tuple[dict, str]:
    """The namespace a binding resolves ``reference`` in, and the name."""

    namespace, _, name = reference.partition(":")
    if namespace == "tool":
        return vars(tool), name
    return vars(importlib.import_module(namespace)), name


def scope_check_specs(scope: str) -> dict:
    """The spec of each check the scope's entries name, by check name.

    ``us_weights_audit`` is left out: it calls the shared fit weight audit
    over the fits' real records, which no stand-in replaces.
    """

    from microcosm.build.us_runtime.battery_bindings import US_CHECK_SPECS
    from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest

    names = {entry.gate for entry in us_scoped_gate_manifest(scope).gates}
    return {
        name: US_CHECK_SPECS[name]
        for name in sorted(names)
        if name in US_CHECK_SPECS and name != "us_weights_audit"
    }


def stand_in_gates(monkeypatch, scope: str, tool: ModuleType, *, failing=()) -> None:
    """Replace every gate the scope's checks call with a stand-in verdict.

    A check in ``failing`` fails with one line; a refusal-style check
    raises its refusal instead.
    """

    from microcosm.build.gates import GateResult

    for spec in scope_check_specs(scope).values():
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


def observe_entries(scope: str, tool: ModuleType, entry_ids, *, legacy=None) -> None:
    """Observe ``entry_ids`` as their sites do, calling the stand-in gates.

    ``legacy`` maps an entry id to today's own call, to make today's verdict
    differ from the battery's.
    """

    from microcosm.build.gate_battery import EvidenceContext
    from microcosm.build.us_runtime.battery_bindings import FRAME
    from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest
    from microcosm.build.us_runtime.gate_shadow import shadow_value

    specs = scope_check_specs(scope)
    entries = {entry.id: entry for entry in us_scoped_gate_manifest(scope).gates}
    verdicts = _verdicts()
    for entry_id in entry_ids:
        spec = specs[entries[entry_id].gate]
        target, name = gate_namespace(tool, spec.gate)
        evidence = EvidenceContext(
            frame=object() if spec.needs_frame else None,
            artifacts={key: object() for key in spec.artifact_keys},
        )

        def today(target=target, name=name, spec=spec, evidence=evidence):
            return target[name](
                *(
                    evidence.frame if source == FRAME else evidence.artifacts[source]
                    for source in spec.positional
                )
            )

        try:
            shadow_value(
                entry_id,
                (legacy or {}).get(entry_id) or today,
                evidence,
                verdict=verdicts[spec.returns],
                refusals=spec.refusals,
            )
        except spec.refusals:
            pass

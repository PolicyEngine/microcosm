"""Naming each US and UK check changes no entry's outcome.

Each US scope runs through the battery with its tool's gates replaced by
fixed stand-in verdicts, and the UK file runs with its real checks on nearly
empty evidence and no frame. Every entry's status, failure lines, details,
reason, evidence digest, and whether it blocks or is waived must equal the
record made with the registry before the checks took unique names
(``tests/fixtures/check_outcomes_before_unique_names.json``). Only the check
name each entry declares is left out of the comparison. An entry added since
has no record, because no older registry ran it; an entry that is removed or
deliberately changed takes its record with it.

This compares how each entry resolves, fails closed and blocks, not what its
check computes: the US stand-ins ignore the arguments they receive, and most
UK entries record missing or unreadable evidence. The checks' evidence and
thresholds are tested in ``test_us_battery_bindings``,
``test_uk_battery_bindings`` and ``test_uk_stage_health``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from microcosm.build.check_registry import check_bindings
from microcosm.build.country_spec import load_country_spec
from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest
from test_support.microcosm_build.check_outcomes import (
    comparison_outcomes,
    install_stand_in_gates,
    uk_comparison_context,
    us_comparison_context,
)
from test_support.microcosm_build.us_gate_shadow import (
    load_us_gate_tool,
    scope_check_specs,
)

_RECORDED = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "fixtures"
        / "check_outcomes_before_unique_names.json"
    ).read_text()
)["outcomes"]


def _assert_recorded_outcomes(outcomes: dict[str, dict], part: str) -> None:
    recorded = _RECORDED[part]
    assert {entry_id: outcomes.get(entry_id) for entry_id in recorded} == recorded


@pytest.mark.parametrize("scope", ["us_base", "us_pool", "us_national", "us_local"])
def test_each_us_scope_keeps_every_outcome(scope, monkeypatch) -> None:
    tool = load_us_gate_tool(scope)
    install_stand_in_gates(scope_check_specs(scope).values(), tool, monkeypatch.setitem)
    gates = us_scoped_gate_manifest(scope)
    registry = check_bindings(
        "us", checks={entry.gate for entry in gates.gates}, tool=tool
    )
    outcomes = comparison_outcomes(
        gates, registry, us_comparison_context(gates, registry)
    )
    _assert_recorded_outcomes(outcomes, scope)


def test_the_uk_file_keeps_every_outcome() -> None:
    gates = load_country_spec("uk").gates
    registry = check_bindings("uk")
    outcomes = comparison_outcomes(
        gates, registry, uk_comparison_context(gates, registry)
    )
    _assert_recorded_outcomes(outcomes, "uk")

"""The pool builder's stacked path runs the gate battery in shadow (#1585 item 11).

``tools/build_us_multispine_pool.py`` arms the ``pool`` part around the
stacked path and finishes it after every file the build writes, beside the
pool's own files. These tests drive that seam with stand-in gates; no pool is
built.
"""

from __future__ import annotations

import importlib
import json
from types import SimpleNamespace

import pytest

from microcosm.build import FitWeightRecord, GateResult
from microcosm.build.gate_battery import EvidenceContext
from microcosm.build.us_runtime.gate_shadow import (
    US_GATE_SHADOW_SWITCH,
    current_gate_shadow,
    shadow_file_paths,
    shadow_gate,
    shadow_not_run,
)
from test_support.microcosm_build.us_gate_shadow import (
    arm_us_tool_gate_shadows,
    load_us_gate_tool,
    part_check_specs,
    require_part_checks,
)

#: The pool runtime, whose source preparation calls the hours check under
#: its own name for the function.
_POOL_RUNTIME = "microcosm.build.us_runtime.multispine_pool"


@pytest.fixture(autouse=True)
def _tool_shadows_on(monkeypatch) -> None:
    arm_us_tool_gate_shadows(monkeypatch)


@pytest.fixture
def pool():
    return load_us_gate_tool("pool")


def _namespace(pool, reference: str):
    namespace, _, name = reference.partition(":")
    target = (
        vars(pool) if namespace == "tool" else vars(importlib.import_module(namespace))
    )
    return target, name


def _stand_in_gates(monkeypatch, pool, *, failing=()):
    """Replace each gate the part's checks call with a stand-in verdict.

    A check that calls a function on its own module gets the stand-in there,
    and so does each site's own name for that same function (the tool's
    global, or the pool runtime's), so today's call and the battery's call
    the same stand-in.
    """

    require_part_checks("pool", failing)
    runtime = vars(importlib.import_module(_POOL_RUNTIME))
    for spec in part_check_specs("pool").values():
        target, name = _namespace(pool, spec.gate)

        def gate(*args, _legacy=spec.legacy_name, _failed=spec.check in failing, **kw):
            if _failed:
                return GateResult(
                    name=_legacy, passed=False, failures=(f"{_legacy}: stand-in.",)
                )
            return GateResult(name=_legacy, passed=True)

        original = target[name]
        for site in (vars(pool), runtime):
            if site is not target and site.get(name) is original:
                monkeypatch.setitem(site, name, gate)
        monkeypatch.setitem(target, name, gate)


def _cold_legacy_rule_run(pool, *, legacy_terminal=None):
    """What a cold stacked build on the legacy location rule observes."""

    tool = vars(pool)
    household, weights, frame = object(), object(), object()
    shadow_gate(
        "us_pool_puma_ladder",
        lambda: tool["us_puma_ladder_gate"](household, weights, assign_tract=False),
        EvidenceContext(
            artifacts={"household": household, "household_weights": weights}
        ),
    )
    shadow_not_run("us_pool_block_location", "the legacy location rule draws no block")
    runtime = vars(importlib.import_module(_POOL_RUNTIME))
    shadow_gate(
        "us_pool_hours_worked",
        lambda: runtime["us_hours_worked_signal_gate"](frame),
        EvidenceContext(frame=frame),
    )
    records = [FitWeightRecord("us_puf_tax_detail_support", "design")]
    shadow_gate(
        "us_pool_weights_audit",
        lambda: tool["weights_audit_gate"](records),
        EvidenceContext(artifacts={"fit_weight_records": records}),
    )
    terminal = EvidenceContext(frame=frame, artifacts={"tail_manifest": {}})
    shadow_gate(
        "us_pool_stacked_completeness",
        lambda: tool["stacked_completeness_gate"](frame, tail_manifest={}),
        terminal,
    )
    shadow_gate(
        "us_pool_by_origin_battery",
        legacy_terminal or (lambda: tool["by_origin_battery"](frame, tail_manifest={})),
        terminal,
    )
    current = object()
    shadow_gate(
        "us_pool_immigration_composition",
        lambda: pool.us_immigration_composition_gate(
            current, time_period=pool.POOL_TIME_PERIOD
        ),
        EvidenceContext(
            frame=current, artifacts={"time_period": pool.POOL_TIME_PERIOD}
        ),
    )
    return 0


def test_the_stacked_path_finishes_its_shadow_beside_the_pool(
    tmp_path, monkeypatch, pool
) -> None:
    args = SimpleNamespace(out=tmp_path / "pools" / "stacked.h5")
    _stand_in_gates(monkeypatch, pool)
    observed = []

    def immigration(frame, *, time_period):
        observed.append((frame, time_period))
        return GateResult(name="immigration_composition", passed=True)

    monkeypatch.setattr(pool, "us_immigration_composition_gate", immigration)
    with pool._armed_pool_gate_shadow(args):
        assert _cold_legacy_rule_run(pool) == 0
    legacy, battery = observed
    assert legacy == battery
    assert legacy[1] == pool.POOL_TIME_PERIOD
    directory = tmp_path / "pools" / "stacked.gate_battery_shadow"
    assert pool._pool_gate_shadow_directory(args) == directory.resolve()
    report, comparison = shadow_file_paths(directory, "pool")
    payload = json.loads(comparison.read_text())
    assert payload["run_completed"] is True
    assert payload["verdict_difference"] is False
    assert payload["phases_recorded"] == [
        "pool.assembled",
        "pool.transferred",
        "pool.end",
    ]
    assert [row["id"] for row in payload["entries"] if row["phase"] == "pool.end"] == [
        "us_pool_stacked_completeness",
        "us_pool_by_origin_battery",
        "us_pool_immigration_composition",
    ]
    assert json.loads(report.read_text())["shippable"] is False


def test_with_the_switch_off_the_stacked_path_has_no_shadow(
    tmp_path, monkeypatch, pool
) -> None:
    monkeypatch.setenv(US_GATE_SHADOW_SWITCH, "off")
    args = SimpleNamespace(out=tmp_path / "stacked.h5")
    with pool._armed_pool_gate_shadow(args) as shadow:
        assert shadow is None
        assert current_gate_shadow() is None
    assert not pool._pool_gate_shadow_directory(args).exists()


def test_a_terminal_difference_is_recorded_without_failing_the_build(
    tmp_path, monkeypatch, pool, capsys
) -> None:
    args = SimpleNamespace(out=tmp_path / "stacked.h5")
    _stand_in_gates(monkeypatch, pool, failing={"us_by_origin_battery"})
    passing = GateResult(name="us_by_origin_battery", passed=True)
    # Today's gates still decide: the build returns today's exit.
    with pool._armed_pool_gate_shadow(args):
        assert _cold_legacy_rule_run(pool, legacy_terminal=lambda: passing) == 0
    _, comparison = shadow_file_paths(pool._pool_gate_shadow_directory(args), "pool")
    payload = json.loads(comparison.read_text())
    assert payload["verdict_difference"] is True
    assert [row["id"] for row in payload["differences"]] == [
        "us_pool_by_origin_battery"
    ]
    assert "part 'pool' disagrees with today's gates" in capsys.readouterr().err


@pytest.mark.parametrize("check", ["stacked_completeness", "immigration_composition"])
def test_a_marked_terminal_failure_is_a_match(
    tmp_path, monkeypatch, pool, check
) -> None:
    # A terminal failure marks the pool gate_failed and the tool returns 1.
    # The battery fails it too, which is the same verdict.
    args = SimpleNamespace(out=tmp_path / "stacked.h5")
    _stand_in_gates(monkeypatch, pool, failing={f"us_{check}"})
    with pool._armed_pool_gate_shadow(args):
        _cold_legacy_rule_run(pool)
    _, comparison = shadow_file_paths(pool._pool_gate_shadow_directory(args), "pool")
    payload = json.loads(comparison.read_text())
    assert payload["verdict_difference"] is False
    (failed,) = [row for row in payload["entries"] if row["id"] == f"us_pool_{check}"]
    assert failed["legacy"]["status"] == "failed"
    assert failed["battery"]["status"] == "failed"

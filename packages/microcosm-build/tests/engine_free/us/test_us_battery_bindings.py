"""US gate scopes and bindings over today's gates (microcosm#1585 item 11).

``us/gates.json`` declares every US gate the four build tools evaluate; the
battery decides the base builder's (PR 3b) and the ACS local release tool's
(PR 3c), and runs beside the other two tools' own gates in shadow (PR 2).
These tests hold the spec to today's code. Each scope is a closed-world share
of the spec with pinned digests; every declared threshold equals the
constant or keyword default today's gate uses, but for the ACS local
release's own thresholds, which only the spec holds; every declared entry is
wired at a site in its tool, a shadow site calling the gate its binding calls; and
a fault injected into a shadowed gate fails it identically in today's code
and in the battery, in the entry's own phase. The fault injection of the
tools whose gates the battery decides, where it blocks, is in
``test_us_puf_support_base_gate_battery.py`` and
``test_us_acs_local_gate_battery.py``.
"""

from __future__ import annotations

import importlib
import inspect
import json
from dataclasses import replace

import pytest

from microcosm.build import FitWeightRecord
from microcosm.build.country_spec import load_gates_manifest
from microcosm.build.gate_battery import (
    DEFAULT_REGISTRY,
    EvidenceContext,
    GateBatteryBlockedError,
    GateStatus,
)
from microcosm.build.gates import UNWEIGHTED_KIND, GateResult
from microcosm.build.us_runtime.battery_bindings import (
    FRAME,
    USCheckBinding,
    declared_value,
    resolve_reference,
    us_entry_thresholds,
    us_gate_registry,
    us_gate_specs,
)
from microcosm.build.us_runtime.gate_enforcement import USGateEnforcement
from microcosm.build.us_runtime.gate_scopes import (
    US_GATE_SCOPES,
    check_us_gate_scopes,
    us_gate_scope_digests,
    us_scope_entry_ids,
    us_scoped_gate_manifest,
)
from microcosm.build.us_runtime.gate_shadow import (
    GateBatteryShadow,
    LegacyVerdict,
    active_gate_shadow,
    shadow_file_paths,
    shadow_gate,
    shadow_value,
)
from microcosm.build.us_runtime.snap_take_up import (
    _TAKE_UP_SHARE_BAND as SNAP_TAKE_UP_SHARE_BAND,
)
from microcosm.build.us_runtime.snap_take_up import US_SNAP_TAKE_UP_OUTPUT_COLUMN
from microcosm.build.us_runtime.take_up import US_TAKE_UP_SHARE_BAND
from test_support.microcosm_build.us_gate_shadow import (
    load_us_gate_tool,
    shadow_wiring,
)

#: The scopes PR 2 has declared so far, each wired in its tool.
WIRED_SCOPES = ("us_base", "us_pool", "us_national", "us_local")
#: The scopes their tools still run in shadow; the battery decides us_base's
#: and us_local's.
SHADOW_SCOPES = ("us_pool", "us_national")

#: Each scope's pinned digests. They move only when the scope's entries,
#: parameters, phases or the manifest's policy line do. The policy line's
#: shadow sentence moved every scope's manifest digest and fingerprint
#: (review of #1635, round 3).
SCOPE_PINS: dict[str, dict[str, str]] = {
    "us_base": {
        # Moved by the child-support channel floor (0.002 to 0.001, #1676),
        # by the relationship gate's unmarried-partner share band (#38), and
        # by the two location entries' run conditions, waivability and notes
        # (#1585 item 11, PR 3b).
        # Moved by the policy text's rewrite (review of #2023).
        "gates_manifest_sha256": (
            "84e5b8f5f770e941c376aec211453106746c20804e1c75f49d78b949547e019a"
        ),
        "policy_sha256": (
            "c9163157cfdc2d466ef8b324b8431311191f7c71a2405936372e03e915b10351"
        ),
        "spec_fingerprint": (
            "8a3bd358f18fe0943843e693def335206ff316e3a8d81c7465c0faf815c8c2d0"
        ),
    },
    "us_pool": {
        # Moved by the policy text's rewrite (review of #2023).
        "gates_manifest_sha256": (
            "3e2f3a6fa5ec5e03a228ef4fa25dfd66a69c626b6dd2c52e20ea75672e18ccbb"
        ),
        "policy_sha256": (
            "98ff80d5bbe6f7a11f3ee3f63cae5f953fc6607559de22e2f552fe3e1f06d872"
        ),
        "spec_fingerprint": (
            "716d939ae74405570918b28d53d3f3d46ca63cdb750c6a9cb7e752e44aece903"
        ),
    },
    "us_national": {
        # Moved by the SSI take-up and release-gate entries that pin the
        # thresholds they compare against (review of #1635, round 2), and by
        # the QRF tail gate's notes, which now say it grades base weights, and
        # by the child-support channel floor (0.002 to 0.001, #1676), and by
        # the relationship gate's unmarried-partner share band (#38), and by
        # the CPS educational-attainment signal gate's entry (#1356).
        # Moved by the policy text's rewrite (review of #2023).
        "gates_manifest_sha256": (
            "ccce1a45adccd3a434fca45f084859e583056272a3211a93e357c0a46028a4d9"
        ),
        "policy_sha256": (
            "d4fcc85226bf7d21fe17ef908f1af9d7510a312a0a687ed616c3a69f86052b06"
        ),
        "spec_fingerprint": (
            "ba6620ee534f93019d0c4214c2d6b64da383ce6d0195227918dd1e719417a1a7"
        ),
    },
    "us_local": {
        # Moved by the entries that pin the thresholds they compare against
        # (review of #1635, rounds 1 and 2), then by the lane's two ESI
        # premium entries (microcosm#454, d2283 PR 0), then by the ACA
        # take-up stage's diagnostic entry (microcosm#1720), then by the block
        # location's run condition, the two ESI entries' waivability and the
        # notes of those three and the district ESS entry (#1585 item 11,
        # PR 3c).
        # Moved by the policy text's rewrite (review of #2023).
        # Moved by the ACS SPM-unit entry (microcosm#1023).
        "gates_manifest_sha256": (
            "838fd5c6eb9a7d8535270cb41a9d8b10a0a52f8adf92416c0795272020568097"
        ),
        "policy_sha256": (
            "6b32ded5b9cf600b01544eba4d3a13f172284b565e2b3058033f0b9280bdcf9a"
        ),
        "spec_fingerprint": (
            "d30cab60569570e5b7c7f143ebb8c4a565a995bb9014f18f6cc209ee694911cb"
        ),
    },
}

#: The ACS local release's own thresholds, by check: no other tool's code
#: reads them, so their gates take them as keywords without a default and the
#: check file is their only source (#1585 item 11, PR 3c). The thresholds the
#: local gates share with another tool's code stay pinned.
CHECK_FILE_ONLY_THRESHOLDS: dict[str, frozenset[str]] = {
    "take_up_signal": frozenset(
        {
            "discretionary_share_factors",
            "medicare_aged_share_floor",
            "head_start_share_factors",
        }
    ),
    "ssi_medicaid_take_up_signal": frozenset(
        {
            "residual_relative_tolerance",
            "saturated_relative_tolerance",
            "acs_local_ssi_band_relative_tolerance",
        }
    ),
    "aca_take_up_signal": frozenset(
        {
            "residual_relative_tolerance",
            "saturated_relative_tolerance",
            "acs_local_aca_returns_relative_tolerance",
        }
    ),
}

#: The arguments each tool's parser needs to report its defaults.
MINIMAL_ARGV = {
    "us_national": ["--ledger-facts", "facts.jsonl", "--out", "out"],
    "us_local": [
        "--staging-h5",
        "staging.h5",
        "--checkpoint-dir",
        "checkpoints",
        "--stage",
        "qa",
        "--out-h5",
        "out.h5",
    ],
}


def _entries(scope: str):
    return us_scoped_gate_manifest(scope).gates


def _registry(scope: str):
    return us_gate_registry(scope, tool=vars(load_us_gate_tool(scope)))


def _check_binding(scope: str) -> USCheckBinding:
    binding = _registry(scope)["stage_health"]
    assert isinstance(binding, USCheckBinding)
    return binding


def _check_entries(scope: str):
    return [entry for entry in _entries(scope) if entry.gate == "stage_health"]


def _same(left: object, right: object) -> bool:
    return json.dumps(declared_value(left), sort_keys=True) == json.dumps(
        declared_value(right), sort_keys=True
    )


# ---------------------------------------------------------------------------
# Scopes
# ---------------------------------------------------------------------------


def test_the_scopes_partition_the_spec() -> None:
    gates = load_gates_manifest("us")
    check_us_gate_scopes(gates)
    owned = [
        entry_id for scope in US_GATE_SCOPES for entry_id in us_scope_entry_ids(scope)
    ]
    assert sorted(owned) == sorted(entry.id for entry in gates.gates)
    assert len(owned) == len(set(owned))


def test_a_manifest_the_scopes_do_not_partition_is_refused() -> None:
    gates = load_gates_manifest("us")
    first = gates.gates[0]

    def with_entries(*entries):
        return replace(gates, gates=(*entries, *gates.gates[1:]))

    with pytest.raises(
        RuntimeError, match="owned by no scope \\['us_elsewhere_gate'\\]"
    ):
        check_us_gate_scopes(with_entries(replace(first, id="us_elsewhere_gate")))
    with pytest.raises(RuntimeError, match="does not evaluate"):
        check_us_gate_scopes(with_entries(replace(first, phase="simulated")))
    with pytest.raises(ValueError, match="unknown US gate scope"):
        us_scoped_gate_manifest("us_elsewhere")


@pytest.mark.parametrize("scope", WIRED_SCOPES)
def test_each_scope_has_its_own_pinned_digests(scope) -> None:
    digests = us_gate_scope_digests(scope, _registry(scope))
    assert digests == SCOPE_PINS[scope]
    others = {
        other: us_gate_scope_digests(other, _registry(other))
        for other in WIRED_SCOPES
        if other != scope
    }
    assert all(
        pins["gates_manifest_sha256"] != digests["gates_manifest_sha256"]
        for pins in others.values()
    )


# ---------------------------------------------------------------------------
# Thresholds: the spec carries today's values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scope", WIRED_SCOPES)
def test_every_pinned_threshold_equals_todays_constant(scope) -> None:
    binding = _check_binding(scope)
    for entry in _check_entries(scope):
        check = entry.parameters["check"]
        today = binding.pinned_values(check)
        declared = {key: entry.parameters[key] for key in today}
        assert _same(declared, today), (entry.id, declared, today)


@pytest.mark.parametrize("scope", WIRED_SCOPES)
def test_every_routed_threshold_equals_todays_default(scope) -> None:
    binding = _check_binding(scope)
    for entry in _check_entries(scope):
        spec = binding.checks[entry.parameters["check"]]
        if not spec.parameters:
            continue
        gate = resolve_reference(spec.gate, tool=binding.tool)
        defaults = inspect.signature(gate).parameters
        parsed = (
            binding.tool["_parse_args"](MINIMAL_ARGV[scope]) if spec.flags else None
        )
        for key in spec.parameters:
            if key in spec.flags:
                today = getattr(parsed, spec.flags[key])
            elif defaults[key].default is inspect.Parameter.empty:
                # No value in code: the check file is the only source.
                assert scope == "us_local", (entry.id, key)
                assert key in CHECK_FILE_ONLY_THRESHOLDS[spec.check], (entry.id, key)
                continue
            else:
                today = defaults[key].default
            assert _same(entry.parameters[key], today), (entry.id, key)


def test_the_local_releases_own_thresholds_have_no_value_in_code() -> None:
    binding = _check_binding("us_local")
    for check, keys in CHECK_FILE_ONLY_THRESHOLDS.items():
        spec = binding.checks[check]
        assert keys <= spec.parameters, check
        assert not keys & set(spec.pinned), check
        gate = resolve_reference(spec.gate, tool=binding.tool)
        parameters = inspect.signature(gate).parameters
        for key in keys:
            assert parameters[key].kind is inspect.Parameter.KEYWORD_ONLY, key
            assert parameters[key].default is inspect.Parameter.empty, key


def test_a_declared_local_threshold_is_the_one_its_gate_grades_with(
    tmp_path, monkeypatch
) -> None:
    # Where a pinned threshold off today's constant fails its entry closed
    # (below), the lane's own thresholds reach the gate as declared.
    tool = load_us_gate_tool("us_local")
    received: dict[str, object] = {}

    def gate(frame, **thresholds):
        received.update(thresholds)
        return GateResult(name="acs_local_take_up_signal", passed=True)

    monkeypatch.setattr(tool, "acs_local_take_up_signal_gate", gate)
    scoped = us_scoped_gate_manifest("us_local")
    altered = replace(
        scoped,
        gates=tuple(
            replace(
                entry,
                parameters={**entry.parameters, "medicare_aged_share_floor": 0.5},
            )
            if entry.id == "us_local_take_up"
            else entry
            for entry in scoped.gates
        ),
    )
    battery = USGateEnforcement(
        altered,
        scope="us_local",
        release_id="us_local-declared-threshold",
        report_path=tmp_path / "us_local.gate_battery_report.json",
        registry=us_gate_registry("us_local", tool=vars(tool)),
        release_candidate=True,
        conditions={"staging_location_rule_block_v1": False},
    )
    battery.gate(["us_local_take_up"], EvidenceContext(frame=object()))
    assert battery.outcome("us_local_take_up").status is GateStatus.PASSED
    declared = us_entry_thresholds(altered, "us_local_take_up")
    assert received == {
        key: declared[key] for key in CHECK_FILE_ONLY_THRESHOLDS["take_up_signal"]
    }
    assert received["medicare_aged_share_floor"] == 0.5


def test_the_local_take_up_share_bands_are_pinned_to_the_shared_bands() -> None:
    # The SNAP and TANF bands the local take-up gate grades are the shared
    # take-up bands other entries pin, so the entry's declared bands follow
    # them as theirs do (review of #2041).
    binding = _check_binding("us_local")
    spec = binding.checks["take_up_signal"]
    assert "share_bands" in spec.pinned
    assert "share_bands" not in spec.parameters
    shared = {US_SNAP_TAKE_UP_OUTPUT_COLUMN: SNAP_TAKE_UP_SHARE_BAND}
    shared.update(US_TAKE_UP_SHARE_BAND)
    bands = resolve_reference(spec.pinned["share_bands"], tool=None)
    assert bands
    for column, band in bands.items():
        assert band is shared[column], column


@pytest.mark.parametrize("scope", WIRED_SCOPES)
def test_entries_declare_exactly_their_gates_thresholds(scope) -> None:
    binding = _check_binding(scope)
    used = set()
    for entry in _check_entries(scope):
        check = entry.parameters["check"]
        assert check in binding.checks, entry.id
        used.add(check)
        declared = set(entry.parameters) - {"check"}
        assert declared == binding.checks[check].parameter_keys, entry.id
    # No spec is dead weight in its scope.
    assert used == set(binding.checks)


# ---------------------------------------------------------------------------
# Wiring: every entry has a site, calling the gate its binding calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scope", WIRED_SCOPES)
def test_every_entry_is_wired_at_a_site_calling_its_gate(scope) -> None:
    binding = _check_binding(scope)
    declared = {entry.id: entry for entry in _entries(scope)}
    sites = shadow_wiring(scope)
    unknown = sorted({entry_id for entry_id, _, _ in sites} - set(declared))
    assert not unknown, unknown
    assert {entry_id for entry_id, _, _ in sites} == set(declared)
    tool = binding.tool
    for entry_id, reference, where in sites:
        entry = declared[entry_id]
        if reference is None or entry.gate != "stage_health":
            continue
        spec = binding.checks[entry.parameters["check"]]
        name = reference.removeprefix("tool:")
        if reference.startswith("tool:") and name not in tool:
            # The site imports the gate inside its function, so the binding
            # names the gate's own module instead.
            assert spec.gate.endswith(f":{name}"), (entry_id, where, spec.gate)
            continue
        assert spec.gate == reference, (entry_id, where, reference, spec.gate)


# ---------------------------------------------------------------------------
# Fault injection: one failure per gate, identical in both, in its phase
# ---------------------------------------------------------------------------


def _shadow(tmp_path, scope: str) -> GateBatteryShadow:
    report, comparison = shadow_file_paths(tmp_path, scope)
    return GateBatteryShadow(
        us_scoped_gate_manifest(scope),
        scope=scope,
        release_id=f"{scope}-fault-injection",
        report_path=report,
        comparison_path=comparison,
        registry=_registry(scope),
    )


def _evidence(spec) -> EvidenceContext:
    """Evidence of the right shape; the injected gate ignores its values."""

    return EvidenceContext(
        frame=object() if spec.needs_frame else None,
        artifacts={key: object() for key in spec.artifact_keys},
    )


def _fault_cases(scope: str):
    return [
        pytest.param(scope, entry.id, id=entry.id) for entry in _check_entries(scope)
    ]


@pytest.mark.parametrize(
    ("scope", "entry_id"),
    [case for scope in SHADOW_SCOPES for case in _fault_cases(scope)],
)
@pytest.mark.parametrize("fault", ["fails", "crashes"])
def test_an_injected_fault_fails_both_verdicts_alike(
    tmp_path, monkeypatch, scope, entry_id, fault
) -> None:
    tool = vars(load_us_gate_tool(scope))
    shadow = _shadow(tmp_path, scope)
    entry = next(entry for entry in shadow.gates.gates if entry.id == entry_id)
    spec = {spec.check: spec for spec in us_gate_specs(scope)}[
        entry.parameters["check"]
    ]
    namespace, _, gate_name = spec.gate.partition(":")
    target = tool if namespace == "tool" else vars(importlib.import_module(namespace))
    lines = (f"{entry_id}: injected failure.",)

    failing = GateResult(name=spec.legacy_name, passed=False, failures=lines)

    def injected(*args, **kwargs):
        if fault == "crashes":
            raise KeyError(f"{entry_id}: injected crash")
        if spec.refusals:
            raise spec.refusals[0](lines[0])
        return {
            "result": failing,
            "failures": list(lines),
            "failures_and_details": (list(lines), {}),
            "result_and_details": (failing, {}),
            "failure_or_none": lines[0],
            "mapping": {"passed": False, "failures": list(lines)},
        }[spec.returns]

    monkeypatch.setitem(target, gate_name, injected)
    evidence = _evidence(spec)

    def today():
        return target[gate_name](
            *(
                evidence.frame if source == FRAME else evidence.artifacts[source]
                for source in spec.positional
            ),
        )

    # Today's verdict as each kind of site reads it.
    verdicts = {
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
    expected = (KeyError,) if fault == "crashes" else spec.refusals
    with active_gate_shadow(shadow):
        if expected:
            with pytest.raises(expected):
                shadow_value(
                    entry_id,
                    today,
                    evidence,
                    verdict=verdicts[spec.returns],
                    refusals=spec.refusals,
                )
        else:
            shadow_value(entry_id, today, evidence, verdict=verdicts[spec.returns])
    outcome = shadow.outcome(entry_id)
    assert outcome is not None and outcome.status is GateStatus.FAILED
    assert outcome.entry.phase == entry.phase
    if fault == "fails":
        assert outcome.result.failures == lines
    else:
        assert "evaluation_error" in outcome.result.details
    assert shadow.differences() == ()


@pytest.mark.parametrize("scope", ["us_pool"])
def test_the_shared_weights_audit_fails_both_verdicts_alike(tmp_path, scope) -> None:
    shadow = _shadow(tmp_path, scope)
    tool = vars(load_us_gate_tool(scope))
    records = [FitWeightRecord("us_puf_tax_detail_support", UNWEIGHTED_KIND)]
    with active_gate_shadow(shadow):
        result = shadow_gate(
            f"{scope}_weights_audit",
            lambda: tool["weights_audit_gate"](records),
            EvidenceContext(artifacts={"fit_weight_records": records}),
        )
    assert not result.passed
    outcome = shadow.outcome(f"{scope}_weights_audit")
    assert outcome.status is GateStatus.FAILED
    assert outcome.result.failures == result.failures
    assert shadow.differences() == ()


@pytest.mark.parametrize("scope", ["us_pool"])
def test_the_audit_site_calls_the_shared_bindings_own_gate(scope) -> None:
    # The one binding not looked up in the tool: PR 1's shared weights_audit
    # holds the gate function itself, so the tool must call that same object.
    # The base builder's audit site calls no gate: its battery does.
    tool = load_us_gate_tool(scope)
    assert tool.weights_audit_gate is DEFAULT_REGISTRY["weights_audit"].gate


def test_a_declared_threshold_off_todays_constant_fails_closed_and_blocks(
    tmp_path,
) -> None:
    # The pin is live: a spec edit that today's constant does not follow
    # fails the gate closed at its next evaluation, and the base builder's
    # battery, which decides, blocks there.
    scoped = us_scoped_gate_manifest("us_base")
    altered = replace(
        scoped,
        gates=tuple(
            replace(
                entry,
                parameters={**entry.parameters, "pregnant_share_band": [0.0, 1.0]},
            )
            if entry.id == "us_base_pregnancy"
            else entry
            for entry in scoped.gates
        ),
    )
    battery = USGateEnforcement(
        altered,
        scope="us_base",
        release_id="us-base-altered",
        report_path=tmp_path / "us_base.gate_battery_report.json",
        registry=_registry("us_base"),
        release_candidate=True,
        conditions={"block_ladder_artifact": True, "location_rule_block_v1": False},
    )
    with pytest.raises(GateBatteryBlockedError) as blocked:
        battery.gate(["us_base_pregnancy"], EvidenceContext(frame=object()))
    assert blocked.value.blocking_gate_ids == ("us_base_pregnancy",)
    outcome = battery.outcome("us_base_pregnancy")
    assert outcome.status is GateStatus.FAILED
    assert "evaluation_error" in outcome.result.details
    assert "differs from today's" in outcome.result.failures[0]


def _local_battery(tmp_path, *, release_candidate: bool = True) -> USGateEnforcement:
    return USGateEnforcement(
        us_scoped_gate_manifest("us_local"),
        scope="us_local",
        release_id="us_local-district-ess",
        report_path=tmp_path / "us_local.gate_battery_report.json",
        registry=_registry("us_local"),
        release_candidate=release_candidate,
        conditions={"staging_location_rule_block_v1": False},
    )


def test_a_blocking_district_collapse_fails_on_one_line_and_does_not_block(
    tmp_path,
) -> None:
    # The district ESS gate fails a blocking collapse on its counts, with no
    # failure line, and a result that fails must name why: the binding reads
    # the line district_ess_collapse_failures makes from the counts. The
    # entry is diagnostic, so the battery records the failure and does not
    # stop; under --district-ess-gate-blocking the tool's own code does.
    tool = vars(load_us_gate_tool("us_local"))
    battery = _local_battery(tmp_path)
    origin = {
        "design": {"effective_sample_size_by_district": {"0601": 100.0, "0602": 80.0}},
        "calibrated": {
            "effective_sample_size_by_district": {"0601": 20.0, "0602": 60.0}
        },
    }
    # The tool's own entry is written as before: failing, with its counts only.
    entry = tool["district_ess_collapse_gate"](
        origin, relative_floor=0.25, absolute_floor=15.0, blocking=True
    )
    assert (entry["passed"], entry["failures"], entry["n_collapsed"]) == (
        False,
        [],
        1,
    )
    (outcome,) = battery.gate(
        ["us_local_district_ess_collapse"],
        EvidenceContext(
            artifacts={"weight_origin": origin, "district_ess_blocking": True}
        ),
    )
    line = (
        "blocking district ESS gate: congressional districts with a calibrated "
        "Kish ESS 1 of 2 below 0.25 x their design-weight Kish ESS; 0 of 2 "
        "below 15"
    )
    assert outcome.status is GateStatus.FAILED
    assert outcome.result.failures == (line,)
    assert tool["district_ess_collapse_failures"](entry) == [line]
    assert battery.blocked_at_phase is None


@pytest.mark.parametrize(
    "origin",
    [
        pytest.param({}, id="no-per-district-ess"),
        pytest.param(
            {
                "design": {"effective_sample_size_by_district": {"0601": 100.0}},
                "calibrated": {"effective_sample_size_by_district": {"0602": 60.0}},
            },
            id="different-districts",
        ),
    ],
)
def test_a_report_only_district_entry_it_cannot_evaluate_passes(
    tmp_path, origin
) -> None:
    # Report-only, the district ESS gate passes an entry it cannot evaluate
    # and keeps the reason as a failure line. A result that passes must name
    # nothing, so the binding reads district_ess_collapse_failures, which
    # gives no line for a passing entry; before, the binding kept the entry's
    # line and GateResult refused it (review of #1635).
    tool = vars(load_us_gate_tool("us_local"))
    battery = _local_battery(tmp_path)
    # The tool's own entry is written as before: passing, with its reason.
    entry = tool["district_ess_collapse_gate"](
        origin, relative_floor=0.25, absolute_floor=15.0, blocking=False
    )
    assert entry["passed"] is True and entry["criteria_met"] is None
    assert len(entry["failures"]) == 1
    (outcome,) = battery.gate(
        ["us_local_district_ess_collapse"],
        EvidenceContext(
            artifacts={"weight_origin": origin, "district_ess_blocking": False}
        ),
    )
    assert outcome.status is GateStatus.PASSED
    assert outcome.result.failures == ()
    assert tool["district_ess_collapse_failures"](entry) == []


def test_only_a_mapping_gate_takes_a_failure_line_maker() -> None:
    (spec,) = [
        spec
        for spec in us_gate_specs("us_local")
        if spec.check == "district_ess_collapse"
    ]
    assert spec.failure_lines in spec.references
    with pytest.raises(ValueError, match="failure_lines reads a mapping"):
        replace(spec, returns="failures")

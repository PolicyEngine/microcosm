"""US gate scopes and bindings over today's gates (microcosm#1585 item 11).

``us/gates.json`` declares every US gate the four build tools evaluate; the
battery decides the base builder's (PR 3b) and runs beside the other three
tools' own gates in shadow (PR 2). These tests hold the spec to today's
code. Each scope is a closed-world share of the spec with pinned digests;
every declared threshold equals the constant or keyword default today's gate
uses; every declared entry is wired at a site in its tool, a shadow site
calling the gate its binding calls; and a fault injected into a shadowed gate
fails it identically in today's code and in the battery, in the entry's own
phase. The base builder's own fault injection, where the battery blocks, is
in ``test_us_puf_support_base_gate_battery.py``.
"""

from __future__ import annotations

import importlib
import inspect
import json
from dataclasses import replace

import pytest

from microcosm.build import FitWeightRecord
from microcosm.build.check_registry import check_bindings
from microcosm.build.country_spec import load_gates_manifest
from microcosm.build.gate_battery import (
    EvidenceContext,
    GateBatteryBlockedError,
    GateStatus,
)
from microcosm.build.gates import UNWEIGHTED_KIND, GateResult
from microcosm.build.us_runtime import battery_bindings
from microcosm.build.us_runtime.battery_bindings import (
    FRAME,
    US_CHECK_SPECS,
    declared_value,
    resolve_reference,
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
from test_support.microcosm_build.us_gate_shadow import (
    load_us_gate_tool,
    shadow_wiring,
)

#: The scopes PR 2 has declared so far, each wired in its tool.
WIRED_SCOPES = ("us_base", "us_pool", "us_national", "us_local")
#: The scopes their tools still run in shadow; the battery decides us_base's.
SHADOW_SCOPES = ("us_pool", "us_national", "us_local")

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
        # Moved by each entry naming its own check, with no check parameter.
        "gates_manifest_sha256": (
            "e4c14fd6f0178ebf87bfa60094b7b6624121b39aee54c8fc8c33fb8e55382574"
        ),
        "policy_sha256": (
            "3dcabc48fb18c6748baaff06f8ed0d0ad5f734ac2bbe2f52dfa9a087d293fa43"
        ),
        "spec_fingerprint": (
            "44b0564b94e0337dc1d8715c80862904d86f4526c1a77c25ddd21ec534fb0619"
        ),
    },
    "us_pool": {
        # Moved by the policy text's rewrite (review of #2023).
        # Moved by each entry naming its own check, with no check parameter.
        "gates_manifest_sha256": (
            "576b672ee28aa398ed134b3ecb592c7b1e40da5d4dcd4c6d32f83d93cedf904d"
        ),
        "policy_sha256": (
            "ea98281eda7389200b092b3f2f2a8741873ff61030371c84e420367bc1017bc0"
        ),
        "spec_fingerprint": (
            "5e5ef249667d330bfc7a8c21cd40985b8f93f4fcae808c716678b9695af9197d"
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
        # Moved by each entry naming its own check, with no check parameter.
        "gates_manifest_sha256": (
            "87ff68a8279740b5ed54c8c689c361e291e5118a46a024e88095a02736f7e404"
        ),
        "policy_sha256": (
            "a4913d1e7811dd71650962d59915e328898fd3801d39c601273773755cd4bff2"
        ),
        "spec_fingerprint": (
            "6322359daedca279972f48ed400921441d6633de14d4921f029a0ddcceb41309"
        ),
    },
    "us_local": {
        # Moved by the entries that pin the thresholds they compare against
        # (review of #1635, rounds 1 and 2), then by the lane's two ESI
        # premium entries (microcosm#454, d2283 PR 0), then by the ACA
        # take-up stage's diagnostic entry (microcosm#1720).
        # Moved by the policy text's rewrite (review of #2023).
        # Moved by the ACS SPM-unit entry (microcosm#1023).
        # Moved by each entry naming its own check, with no check parameter.
        "gates_manifest_sha256": (
            "fe475b7b018e8a85d7f1293cdf9113c402441d7bfff0e672099153d208f80b88"
        ),
        "policy_sha256": (
            "501486858a9bbc93b9cfdd02f56329ac9aa490f4281081cb01fcf2432d309f91"
        ),
        "spec_fingerprint": (
            "9704f095115b23246fa5a56b3af08ad31e670af3b3ced1b6e4a196d9b73f9caa"
        ),
    },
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


#: The check that calls the shared fit weight audit
#: (:func:`microcosm.build.gates.weights_audit_gate`) over the fits' weight
#: records; every other US check calls a gate written before the battery.
SHARED_AUDIT_CHECK = "us_weights_audit"


def _entries(scope: str):
    return us_scoped_gate_manifest(scope).gates


def _registry(scope: str):
    """The scope's bindings, made as its tool makes them."""

    return check_bindings(
        "us",
        checks={entry.gate for entry in _entries(scope)},
        tool=vars(load_us_gate_tool(scope)),
    )


def _check_entries(scope: str):
    """The scope's entries whose check calls a gate written before the battery."""

    return [entry for entry in _entries(scope) if entry.gate != SHARED_AUDIT_CHECK]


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
    registry = _registry(scope)
    for entry in _check_entries(scope):
        today = registry[entry.gate].pinned_values()
        declared = {key: entry.parameters[key] for key in today}
        assert _same(declared, today), (entry.id, declared, today)


@pytest.mark.parametrize("scope", WIRED_SCOPES)
def test_every_routed_threshold_equals_todays_default(scope) -> None:
    registry = _registry(scope)
    for entry in _check_entries(scope):
        binding = registry[entry.gate]
        spec = binding.spec
        if not spec.parameters:
            continue
        gate = resolve_reference(spec.gate, tool=binding.tool)
        defaults = inspect.signature(gate).parameters
        parsed = (
            binding.tool["_parse_args"](MINIMAL_ARGV[scope]) if spec.flags else None
        )
        for key in spec.parameters:
            today = (
                getattr(parsed, spec.flags[key])
                if key in spec.flags
                else defaults[key].default
            )
            assert _same(entry.parameters[key], today), (entry.id, key)


@pytest.mark.parametrize("scope", WIRED_SCOPES)
def test_entries_declare_exactly_their_gates_thresholds(scope) -> None:
    registry = _registry(scope)
    for entry in _check_entries(scope):
        assert entry.gate in US_CHECK_SPECS, entry.id
        assert registry[entry.gate].name == entry.gate, entry.id
        assert set(entry.parameters) == registry[entry.gate].parameter_keys, entry.id
    # No spec is dead weight in its scope: the checks declared with the
    # scope's tool are exactly the checks its entries name.
    declared = getattr(battery_bindings, f"_{scope}_specs")()
    assert {spec.check for spec in declared} == {
        entry.gate for entry in _entries(scope)
    }


def test_every_us_check_is_named_by_an_entry() -> None:
    # No spec is dead weight: each check some entry names, and every entry
    # names a check with a spec.
    named = {entry.gate for entry in load_gates_manifest("us").gates}
    assert named == set(US_CHECK_SPECS)
    assert all(name == spec.check for name, spec in US_CHECK_SPECS.items())


def test_one_check_name_has_one_spec(monkeypatch) -> None:
    # A check two tools run is one spec, declared with each tool's checks;
    # a second, different spec under the same name is refused.
    same = US_CHECK_SPECS["us_pregnancy_signal"]
    monkeypatch.setattr(battery_bindings, "_us_local_specs", lambda: (same,))
    assert battery_bindings._check_specs()["us_pregnancy_signal"] is same
    different = replace(same, legacy_name="us_other_signal")
    monkeypatch.setattr(battery_bindings, "_us_local_specs", lambda: (different,))
    with pytest.raises(
        ValueError, match="'us_pregnancy_signal' is declared with two different specs"
    ):
        battery_bindings._check_specs()


# ---------------------------------------------------------------------------
# Wiring: every entry has a site, calling the gate its binding calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scope", WIRED_SCOPES)
def test_every_entry_is_wired_at_a_site_calling_its_gate(scope) -> None:
    declared = {entry.id: entry for entry in _entries(scope)}
    sites = shadow_wiring(scope)
    unknown = sorted({entry_id for entry_id, _, _ in sites} - set(declared))
    assert not unknown, unknown
    assert {entry_id for entry_id, _, _ in sites} == set(declared)
    tool = vars(load_us_gate_tool(scope))
    for entry_id, reference, where in sites:
        entry = declared[entry_id]
        if reference is None or entry.gate == SHARED_AUDIT_CHECK:
            continue
        spec = US_CHECK_SPECS[entry.gate]
        name = reference.removeprefix("tool:")
        if reference.startswith("tool:") and name not in tool:
            # The site imports the gate inside its function, so the binding
            # names the gate's own module instead.
            assert spec.gate.endswith(f":{name}"), (entry_id, where, spec.gate)
            continue
        if spec.gate != reference:
            # The check calls the function on its own module, and the site
            # calls the same function object under the name its own module
            # imported it as.
            assert not spec.gate.startswith("tool:"), (entry_id, where, spec.gate)
            assert spec.gate.endswith(f":{name.rpartition(':')[2]}"), (
                entry_id,
                where,
                reference,
                spec.gate,
            )
            assert resolve_reference(reference, tool=tool) is resolve_reference(
                spec.gate, tool=None
            ), (entry_id, where, reference, spec.gate)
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
    spec = US_CHECK_SPECS[entry.gate]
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
    # The us_weights_audit check calls the shared fit weight audit on its
    # own module, never a tool global, so the tool must call that same
    # object. The base builder's audit site calls no gate: its battery does.
    tool = load_us_gate_tool(scope)
    reference = US_CHECK_SPECS[SHARED_AUDIT_CHECK].gate
    assert reference == "microcosm.build.gates:weights_audit_gate"
    assert tool.weights_audit_gate is resolve_reference(reference, tool=None)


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


def test_a_blocking_district_collapse_fails_both_verdicts_on_one_line(
    tmp_path,
) -> None:
    # The district ESS gate fails a blocking collapse on its counts, with no
    # failure line, and a result that fails must name why. Both verdicts read
    # the line district_ess_collapse_failures makes from the counts; before,
    # the battery recorded an evaluation error and today's verdict a pass.
    tool = vars(load_us_gate_tool("us_local"))
    shadow = _shadow(tmp_path, "us_local")
    origin = {
        "design": {"effective_sample_size_by_district": {"0601": 100.0, "0602": 80.0}},
        "calibrated": {
            "effective_sample_size_by_district": {"0601": 20.0, "0602": 60.0}
        },
    }
    with active_gate_shadow(shadow):
        entry = shadow_value(
            "us_local_district_ess_collapse",
            lambda: tool["district_ess_collapse_gate"](
                origin, relative_floor=0.25, absolute_floor=15.0, blocking=True
            ),
            EvidenceContext(
                artifacts={"weight_origin": origin, "district_ess_blocking": True}
            ),
            verdict=tool["_legacy_district_ess_verdict"],
        )
    # Today's entry is written as before: failing, with its counts only.
    assert (entry["passed"], entry["failures"], entry["n_collapsed"]) == (
        False,
        [],
        1,
    )
    line = (
        "blocking district ESS gate: congressional districts with a calibrated "
        "Kish ESS 1 of 2 below 0.25 x their design-weight Kish ESS; 0 of 2 "
        "below 15"
    )
    outcome = shadow.outcome("us_local_district_ess_collapse")
    assert outcome is not None and outcome.status is GateStatus.FAILED
    assert outcome.result.failures == (line,)
    assert tool["_legacy_district_ess_verdict"](entry).failures == (line,)
    assert shadow.differences() == ()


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
def test_a_report_only_district_entry_it_cannot_evaluate_passes_both_verdicts(
    tmp_path, origin
) -> None:
    # Report-only, the district ESS gate passes an entry it cannot evaluate
    # and keeps the reason as a failure line. A result that passes must name
    # nothing, so the binding reads district_ess_collapse_failures, which
    # gives no line for a passing entry, as today's verdict does; before,
    # the binding kept the entry's line and GateResult refused it, which the
    # shadow recorded as a difference (review of #1635).
    tool = vars(load_us_gate_tool("us_local"))
    shadow = _shadow(tmp_path, "us_local")
    with active_gate_shadow(shadow):
        entry = shadow_value(
            "us_local_district_ess_collapse",
            lambda: tool["district_ess_collapse_gate"](
                origin, relative_floor=0.25, absolute_floor=15.0, blocking=False
            ),
            EvidenceContext(
                artifacts={"weight_origin": origin, "district_ess_blocking": False}
            ),
            verdict=tool["_legacy_district_ess_verdict"],
        )
    # Today's entry is written as before: passing, with its reason.
    assert entry["passed"] is True and entry["criteria_met"] is None
    assert len(entry["failures"]) == 1
    outcome = shadow.outcome("us_local_district_ess_collapse")
    assert outcome is not None and outcome.status is GateStatus.PASSED
    assert outcome.result.failures == ()
    assert tool["_legacy_district_ess_verdict"](entry).failures == ()
    # Differences include the shadow's own errors, such as a refused result.
    assert shadow.differences() == ()


def test_only_a_mapping_gate_takes_a_failure_line_maker() -> None:
    spec = US_CHECK_SPECS["us_district_ess_collapse"]
    assert spec.failure_lines in spec.references
    with pytest.raises(ValueError, match="failure_lines reads a mapping"):
        replace(spec, returns="failures")

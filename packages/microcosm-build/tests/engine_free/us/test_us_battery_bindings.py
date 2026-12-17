"""US check-file parts and bindings over today's gates (microcosm#1585 item 11).

``us/checks.json`` declares every US gate the four build tools evaluate; the
battery decides the base builder's (PR 3b) and runs beside the other three
tools' own gates in shadow (PR 2). These tests hold the spec to today's
code. Each part (base, pool, national, local) holds the entries of its
stages, with pinned digests;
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
    us_gate_registry,
    us_gate_specs,
)
from microcosm.build.us_runtime.gate_enforcement import (
    USGateEnforcement,
    us_part_digests,
    us_part_manifest,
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

#: The parts of us/checks.json, each wired in its tool.
WIRED_PARTS = ("base", "pool", "national", "local")
#: The parts their tools still run in shadow; the battery decides base's.
SHADOW_PARTS = ("pool", "national", "local")

#: Each part's pinned digests. They move only when the part's entries,
#: parameters, stages or the manifest's policy line do. The policy line's
#: shadow sentence moved every part's manifest digest and fingerprint
#: (review of #1635, round 3). One check file per country (1.1 · 4) moved
#: them all: a part's stages are named part.step, its entries' keys are
#: check and stage, and its policy line names the part.
PART_PINS: dict[str, dict[str, str]] = {
    "base": {
        # Moved by the child-support channel floor (0.002 to 0.001, #1676),
        # by the relationship gate's unmarried-partner share band (#38), and
        # by the two location entries' run conditions, waivability and notes
        # (#1585 item 11, PR 3b).
        # Moved by the policy text's rewrite (review of #2023).
        "gates_manifest_sha256": (
            "3e7535c775fbbbf6d525c07db39d3c2a32d7859a0ac3875dccbd13c38d3cd6b8"
        ),
        "policy_sha256": (
            "8a356614098a3dd1e1f75eb281e3691bfffef1ec8f3d04b6bc3b9af2a84ec56a"
        ),
        "spec_fingerprint": (
            "898ae7429f91d265918de03641f53d2a331c6f34a183e597504c687ea056e927"
        ),
    },
    "pool": {
        # Moved by the policy text's rewrite (review of #2023).
        "gates_manifest_sha256": (
            "7f6a0fe61e95f9c69330939a737a8470c1c892acbe402c917005fc1d8bcd1d94"
        ),
        "policy_sha256": (
            "1f5ae120a39b09f221f39dfdaf0cec2ee0ca39c6f7646dd6c137881f41855c6c"
        ),
        "spec_fingerprint": (
            "c1357d096a297b2bae4eb6a23855e362a5bf2c22e73bbec403f2471a34cc83e3"
        ),
    },
    "national": {
        # Moved by the SSI take-up and release-gate entries that pin the
        # thresholds they compare against (review of #1635, round 2), and by
        # the QRF tail gate's notes, which now say it grades base weights, and
        # by the child-support channel floor (0.002 to 0.001, #1676), and by
        # the relationship gate's unmarried-partner share band (#38), and by
        # the CPS educational-attainment signal gate's entry (#1356).
        # Moved by the policy text's rewrite (review of #2023).
        "gates_manifest_sha256": (
            "0c4a03ecf726b99dd43412f35f69bbacc96e28c1b0bbeddcb93a04db62ed577f"
        ),
        "policy_sha256": (
            "b82f9b805978830d1acf4340cc70e5e50aef23fed6a96e7babf699758959f3bc"
        ),
        "spec_fingerprint": (
            "e61e97c150ded0ed89ec7c3a9345b2f510a26e13f25b6e5a885075f36e0c4941"
        ),
    },
    "local": {
        # Moved by the entries that pin the thresholds they compare against
        # (review of #1635, rounds 1 and 2), then by the lane's two ESI
        # premium entries (microcosm#454, d2283 PR 0), then by the ACA
        # take-up stage's diagnostic entry (microcosm#1720).
        # Moved by the policy text's rewrite (review of #2023).
        # Moved by the ACS SPM-unit entry (microcosm#1023).
        "gates_manifest_sha256": (
            "829468bc74506c35f2cba2b3f5a7b4f62704d265fe97bcf8ac969f81203e727f"
        ),
        "policy_sha256": (
            "3e8ef2d4c263b9a496657a2b7acbb97ebe18082f4c6e10a34f4cdd64fc83b7f3"
        ),
        "spec_fingerprint": (
            "09a67c2a3bdafe7068284869e704dd854dd491d92ec620438b3d707b85613935"
        ),
    },
}

#: The arguments each tool's parser needs to report its defaults.
MINIMAL_ARGV = {
    "national": ["--ledger-facts", "facts.jsonl", "--out", "out"],
    "local": [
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


def _entries(part: str):
    return us_part_manifest(part).gates


def _registry(part: str):
    return us_gate_registry(part, tool=vars(load_us_gate_tool(part)))


def _check_binding(part: str) -> USCheckBinding:
    binding = _registry(part)["stage_health"]
    assert isinstance(binding, USCheckBinding)
    return binding


def _check_entries(part: str):
    return [entry for entry in _entries(part) if entry.gate == "stage_health"]


def _same(left: object, right: object) -> bool:
    return json.dumps(declared_value(left), sort_keys=True) == json.dumps(
        declared_value(right), sort_keys=True
    )


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------


def test_the_parts_partition_the_spec() -> None:
    gates = load_gates_manifest("us")
    assert gates.parts == WIRED_PARTS
    owned = [entry.id for part in gates.parts for entry in us_part_manifest(part).gates]
    assert sorted(owned) == sorted(entry.id for entry in gates.gates)
    assert len(owned) == len(set(owned))


def test_an_undeclared_part_is_refused() -> None:
    with pytest.raises(ValueError, match="declares no part 'elsewhere'"):
        us_part_manifest("elsewhere")


@pytest.mark.parametrize("part", WIRED_PARTS)
def test_each_part_has_its_own_pinned_digests(part) -> None:
    digests = us_part_digests(part, _registry(part))
    assert digests == PART_PINS[part]
    others = {
        other: us_part_digests(other, _registry(other))
        for other in WIRED_PARTS
        if other != part
    }
    assert all(
        pins["gates_manifest_sha256"] != digests["gates_manifest_sha256"]
        for pins in others.values()
    )


# ---------------------------------------------------------------------------
# Thresholds: the spec carries today's values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("part", WIRED_PARTS)
def test_every_pinned_threshold_equals_todays_constant(part) -> None:
    binding = _check_binding(part)
    for entry in _check_entries(part):
        check = entry.parameters["check"]
        today = binding.pinned_values(check)
        declared = {key: entry.parameters[key] for key in today}
        assert _same(declared, today), (entry.id, declared, today)


@pytest.mark.parametrize("part", WIRED_PARTS)
def test_every_routed_threshold_equals_todays_default(part) -> None:
    binding = _check_binding(part)
    for entry in _check_entries(part):
        spec = binding.checks[entry.parameters["check"]]
        if not spec.parameters:
            continue
        gate = resolve_reference(spec.gate, tool=binding.tool)
        defaults = inspect.signature(gate).parameters
        parsed = binding.tool["_parse_args"](MINIMAL_ARGV[part]) if spec.flags else None
        for key in spec.parameters:
            today = (
                getattr(parsed, spec.flags[key])
                if key in spec.flags
                else defaults[key].default
            )
            assert _same(entry.parameters[key], today), (entry.id, key)


@pytest.mark.parametrize("part", WIRED_PARTS)
def test_entries_declare_exactly_their_gates_thresholds(part) -> None:
    binding = _check_binding(part)
    used = set()
    for entry in _check_entries(part):
        check = entry.parameters["check"]
        assert check in binding.checks, entry.id
        used.add(check)
        declared = set(entry.parameters) - {"check"}
        assert declared == binding.checks[check].parameter_keys, entry.id
    # No spec is dead weight in its part.
    assert used == set(binding.checks)


# ---------------------------------------------------------------------------
# Wiring: every entry has a site, calling the gate its binding calls
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("part", WIRED_PARTS)
def test_every_entry_is_wired_at_a_site_calling_its_gate(part) -> None:
    binding = _check_binding(part)
    declared = {entry.id: entry for entry in _entries(part)}
    sites = shadow_wiring(part)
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


def _shadow(tmp_path, part: str) -> GateBatteryShadow:
    report, comparison = shadow_file_paths(tmp_path, part)
    return GateBatteryShadow(
        us_part_manifest(part),
        part=part,
        release_id=f"{part}-fault-injection",
        report_path=report,
        comparison_path=comparison,
        registry=_registry(part),
    )


def _evidence(spec) -> EvidenceContext:
    """Evidence of the right shape; the injected gate ignores its values."""

    return EvidenceContext(
        frame=object() if spec.needs_frame else None,
        artifacts={key: object() for key in spec.artifact_keys},
    )


def _fault_cases(part: str):
    return [pytest.param(part, entry.id, id=entry.id) for entry in _check_entries(part)]


@pytest.mark.parametrize(
    ("part", "entry_id"),
    [case for part in SHADOW_PARTS for case in _fault_cases(part)],
)
@pytest.mark.parametrize("fault", ["fails", "crashes"])
def test_an_injected_fault_fails_both_verdicts_alike(
    tmp_path, monkeypatch, part, entry_id, fault
) -> None:
    tool = vars(load_us_gate_tool(part))
    shadow = _shadow(tmp_path, part)
    entry = next(entry for entry in shadow.gates.gates if entry.id == entry_id)
    spec = {spec.check: spec for spec in us_gate_specs(part)}[entry.parameters["check"]]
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


@pytest.mark.parametrize("part", ["pool"])
def test_the_shared_weights_audit_fails_both_verdicts_alike(tmp_path, part) -> None:
    shadow = _shadow(tmp_path, part)
    tool = vars(load_us_gate_tool(part))
    records = [FitWeightRecord("us_puf_tax_detail_support", UNWEIGHTED_KIND)]
    with active_gate_shadow(shadow):
        result = shadow_gate(
            f"us_{part}_weights_audit",
            lambda: tool["weights_audit_gate"](records),
            EvidenceContext(artifacts={"fit_weight_records": records}),
        )
    assert not result.passed
    outcome = shadow.outcome(f"us_{part}_weights_audit")
    assert outcome.status is GateStatus.FAILED
    assert outcome.result.failures == result.failures
    assert shadow.differences() == ()


@pytest.mark.parametrize("part", ["pool"])
def test_the_audit_site_calls_the_shared_bindings_own_gate(part) -> None:
    # The one binding not looked up in the tool: PR 1's shared weights_audit
    # holds the gate function itself, so the tool must call that same object.
    # The base builder's audit site calls no gate: its battery does.
    tool = load_us_gate_tool(part)
    assert tool.weights_audit_gate is DEFAULT_REGISTRY["weights_audit"].gate


def test_a_declared_threshold_off_todays_constant_fails_closed_and_blocks(
    tmp_path,
) -> None:
    # The pin is live: a spec edit that today's constant does not follow
    # fails the gate closed at its next evaluation, and the base builder's
    # battery, which decides, blocks there.
    base_part = us_part_manifest("base")
    altered = replace(
        base_part,
        gates=tuple(
            replace(
                entry,
                parameters={**entry.parameters, "pregnant_share_band": [0.0, 1.0]},
            )
            if entry.id == "us_base_pregnancy"
            else entry
            for entry in base_part.gates
        ),
    )
    battery = USGateEnforcement(
        altered,
        part="base",
        release_id="us-base-altered",
        report_path=tmp_path / "us_base.gate_battery_report.json",
        registry=_registry("base"),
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
    tool = vars(load_us_gate_tool("local"))
    shadow = _shadow(tmp_path, "local")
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
    tool = vars(load_us_gate_tool("local"))
    shadow = _shadow(tmp_path, "local")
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
    (spec,) = [
        spec for spec in us_gate_specs("local") if spec.check == "district_ess_collapse"
    ]
    assert spec.failure_lines in spec.references
    with pytest.raises(ValueError, match="failure_lines reads a mapping"):
        replace(spec, returns="failures")

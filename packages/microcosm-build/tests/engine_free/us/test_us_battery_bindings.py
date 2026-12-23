"""US check-file parts and bindings over today's gates (microcosm#1585 item 11).

``us/checks.json`` declares every US gate the four build tools evaluate; the
battery decides the base builder's (PR 3b), the national release's (PR 3d)
and the ACS local release tool's (PR 3c), and runs beside the pool tool's
own gates in shadow (PR 2). These tests hold the spec to today's code. Each
part (base, pool, national, local) holds the entries of its stages, with
pinned digests; every declared threshold equals the constant or keyword
default today's gate uses, but for the thresholds whose constant went once
their tool decided (PR 3c, PR 3d), which only the spec holds and the gate
takes from its entry; every declared entry is wired at a site in its tool, a
shadow site calling the gate its binding calls; and a fault injected into a
shadowed gate fails it identically in today's code and in the battery, in
the entry's own stage. The fault injection of the tools whose gates the
battery decides, where it blocks, is in
``test_us_puf_support_base_gate_battery.py``,
``test_us_fiscal_refresh_gate_battery.py`` and
``test_us_acs_local_gate_battery.py``.
"""

from __future__ import annotations

import importlib
import inspect
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.build import FitWeightRecord
from microcosm.build.check_registry import check_bindings
from microcosm.build.check_run import StageResult, open_check_run, run_stage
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
    us_declared_thresholds,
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
from microcosm.build.us_runtime.take_up import US_TAKE_UP_SHARE_BAND
from microcosm.calibrate.registry import TargetRegistry, TargetSpec
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_gate_shadow import (
    load_us_gate_tool,
    shadow_wiring,
)
from test_support.paths import paths_for

#: The parts of us/checks.json, each wired in its tool.
WIRED_PARTS = ("base", "pool", "national", "local")
#: The part its tool still runs in shadow; the battery decides base's,
#: national's and local's.
SHADOW_PARTS = ("pool",)

#: Each part's pinned digests. They move only when the part's entries,
#: parameters, stages or the manifest's policy line do. The policy line's
#: shadow sentence moved every part's manifest digest and fingerprint
#: (review of #1635, round 3). One check file per country (1.1 · 4) moved
#: them all: a part's stages are named part.step, its entries' keys are
#: check and stage, and its policy line names the part. The pool's
#: immigration check and the national and local parts' humanitarian bands
#: moved those three parts (#779).
PART_PINS: dict[str, dict[str, str]] = {
    "base": {
        # Moved by the child-support channel floor (0.002 to 0.001, #1676),
        # by the relationship gate's unmarried-partner share band (#38), and
        # by the two location entries' run conditions, waivability and notes
        # (#1585 item 11, PR 3b).
        # Moved by the policy text's rewrite (review of #2023).
        # Moved by each entry naming its own check, with no check parameter.
        # Moved by each entry running at its part's own stage (microcosm#2172).
        # Moved by the housing gate's two owner property tax bands
        # (microcosm#2242).
        # Moved by the tax-file copies' check (#2134) and the dependents' check
        # (#2105).
        # Moved by the copies keeping two retirement deductions of the tax file,
        # which leave the survey-against-copies comparison.
        "gates_manifest_sha256": (
            "d96cf5b95c2937140b91444cc9cba17fcc3cf3bc3ce5a955c8457b884005cc59"
        ),
        "policy_sha256": (
            "a6931fa1f267ebfd31cc00d7ea32987130cb2c28a96ab845ea6dc11ce78f3b1a"
        ),
        "spec_fingerprint": (
            "37f814524a1f2d69f88f18c801a65e8c7309c4c94189c10e9b840114081bfe15"
        ),
    },
    "pool": {
        # Moved by the policy text's rewrite (review of #2023).
        # Moved by each entry naming its own check, with no check parameter.
        "gates_manifest_sha256": (
            "cfe7c8431eda5c2cabd88e4e7c5e39c7f38df981954eedacab20be7b1c5442f7"
        ),
        "policy_sha256": (
            "58a0ac02fe9f3dce7243c222c9a122b4d04efef16a14b212f80fd8b5ad4289a3"
        ),
        "spec_fingerprint": (
            "a62760a0ed68d8afa79f41f3d42f2c0f3894ec73cd8855e14ea1459123007a31"
        ),
    },
    "national": {
        # Moved by the SSI take-up and release-gate entries that pin the
        # thresholds they compare against (review of #1635, round 2), and by
        # the QRF tail gate's notes, which now say it grades base weights, by
        # the child-support channel floor (0.002 to 0.001, #1676), by the
        # relationship gate's unmarried-partner share band (#38), by the CPS
        # educational-attainment signal gate's entry (#1356), by the
        # infant-support entry (#1888), which grades only the age-0 count, by
        # the removal of the base-versus-reference input-mass entry, and by the
        # six entries' run conditions, the waivable entries and their notes
        # and the release checks' sample record (#1585 item 11, PR 3d).
        # Moved by the policy text's rewrite (review of #2023).
        # Moved by the export input-mass entry, which now compares with the
        # national line's current build on the shared rule (microcosm#2088),
        # then by its values, structural columns and summed term (María's
        # ruling of 16 December 2026).
        # Moved by the humanitarian immigration target band on
        # us_national_immigration_composition and the delivered-weight
        # terminal entry us_national_immigration_composition_export
        # (microcosm#767).
        # Moved by 1.1 · 4's second part: the entries a sample build may fail
        # are declared size-dependent, and the release checks' three target
        # fits are entries of their own.
        # Moved by each entry naming its own check, with no check parameter.
        # Moved by each entry running at its part's own stage (microcosm#2172).
        # Moved by the housing gate's two owner property tax bands
        # (microcosm#2242).
        # Moved by the tax-file copies' check (#2134) and the dependents' check
        # (#2105).
        # Moved by the copies keeping two retirement deductions of the tax file,
        # which leave the survey-against-copies comparison.
        "gates_manifest_sha256": (
            "11800052307ba2ae60790f07d43f1de7da4e1feb9212f6a4b0ad69bcca1f7193"
        ),
        "policy_sha256": (
            "aea16f307af3081705007d37954caecabf88ae2c32b0d175e422cf95cb7a4b63"
        ),
        "spec_fingerprint": (
            "413594ce56e9ae4c59cfd8e9d8f33b962c35b9eec1e2d3091934f88e49199acc"
        ),
    },
    "local": {
        # Moved by the entries that pin the thresholds they compare against
        # (review of #1635, rounds 1 and 2), then by the lane's two ESI
        # premium entries (microcosm#454, d2283 PR 0), then by the ACA
        # take-up stage's diagnostic entry (microcosm#1720), then by the block
        # location's run condition, the two ESI entries' waivability and the
        # notes of those three and the district ESS entry (#1585 item 11,
        # PR 3c).
        # Moved by the policy text's rewrite (review of #2023), by the ACS
        # SPM-unit entry (microcosm#1023), by the SNAP take-up stage's
        # entry (microcosm#1712 part B), and by the take-up gate's ACS SNAP
        # share band leaving it (review of #2135).
        # Moved by each entry naming its own check, with no check parameter.
        # Moved by each entry running at its part's own stage (microcosm#2172).
        "gates_manifest_sha256": (
            "d424e0377e0814eb5d562bfdbfebbc3f8bb1187a183a39f35faf597af9d79ec4"
        ),
        "policy_sha256": (
            "2ed117a57155441a992567bc635c9fcdf081518f09804c1d66ed3d087b116d7e"
        ),
        "spec_fingerprint": (
            "3f8ca6a29173d056a358c800f6e1c4e8c1960aaa9941331211f8c94151a0a779"
        ),
    },
}

#: The ACS local release's own thresholds, by check: no other tool's code
#: reads them, so their gates take them as keywords without a default and the
#: check file is their only source (#1585 item 11, PR 3c). The thresholds the
#: local gates share with another tool's code stay pinned.
CHECK_FILE_ONLY_THRESHOLDS: dict[str, frozenset[str]] = {
    "us_local_take_up_signal": frozenset(
        {
            "discretionary_share_factors",
            "medicare_aged_share_floor",
            "head_start_share_factors",
        }
    ),
    "us_ssi_medicaid_take_up_signal": frozenset(
        {
            "residual_relative_tolerance",
            "saturated_relative_tolerance",
            "acs_local_ssi_band_relative_tolerance",
        }
    ),
    "us_aca_take_up_signal": frozenset(
        {
            "residual_relative_tolerance",
            "saturated_relative_tolerance",
            "acs_local_aca_returns_relative_tolerance",
        }
    ),
    "us_local_snap_take_up_signal": frozenset({"residual_relative_tolerance"}),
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


#: The check that calls the shared fit weight audit
#: (:func:`microcosm.build.gates.weights_audit_gate`) over the fits' weight
#: records; every other US check calls a gate written before the battery.
SHARED_AUDIT_CHECK = "us_weights_audit"


def _entries(part: str):
    return us_part_manifest(part).gates


def _registry(part: str):
    """The part's bindings, made as its tool makes them."""

    return check_bindings(
        "us",
        checks={entry.gate for entry in _entries(part)},
        tool=vars(load_us_gate_tool(part)),
    )


def _check_entries(part: str):
    """The part's entries whose check calls a gate written before the battery."""

    return [entry for entry in _entries(part) if entry.gate != SHARED_AUDIT_CHECK]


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


def test_the_contract_doc_counts_each_parts_entries() -> None:
    root = paths_for("microcosm-build").repository
    doc = (root / "docs" / "gate-battery-contract.md").read_text(encoding="utf-8")
    counts = {part: len(us_part_manifest(part).gates) for part in WIRED_PARTS}
    assert (
        f"declares {sum(counts.values())} entries in four parts, one for each US "
        f"build tool: `base` (Route A's base, {counts['base']}), `pool` (the "
        f"multispine pool's stacked path, {counts['pool']}), `national` (the "
        f"national release, {counts['national']}) and `local` (ACS local, "
        f"{counts['local']})."
    ) in " ".join(doc.split())


def test_both_holder_checks_use_one_binding_and_only_the_declared_limits() -> None:
    name = "us_dependent_drawn_income"
    for part in ("base", "national"):
        (entry,) = [entry for entry in _entries(part) if entry.gate == name]
        assert entry.id == f"us_{part}_dependent_drawn_income"
        assert entry.phase == f"{part}.dependent_drawn_income"
        assert entry.criticality == "release_blocking"
        binding = _registry(part)[name]
        assert binding.spec is US_CHECK_SPECS[name]
        assert not binding.pinned_values()
        gate = resolve_reference(binding.spec.gate, tool=binding.tool)
        parameters = inspect.signature(gate).parameters
        assert binding.spec.parameters == {"max_ratio", "min_tax_file_rows"}
        for key in binding.spec.parameters:
            assert parameters[key].kind is inspect.Parameter.KEYWORD_ONLY
            assert parameters[key].default is inspect.Parameter.empty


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
    registry = _registry(part)
    for entry in _check_entries(part):
        today = registry[entry.gate].pinned_values()
        declared = {key: entry.parameters[key] for key in today}
        assert _same(declared, today), (entry.id, declared, today)


@pytest.mark.parametrize("part", ("base", "national"))
def test_the_housing_binding_pins_every_band_its_gate_reads(part) -> None:
    # The test above compares only the bands the binding names, so a new band
    # that nobody pinned would block a build without any entry declaring it.
    module = importlib.import_module("microcosm.build.us_runtime.housing_inputs")
    bands = {
        name.lstrip("_").lower() for name in vars(module) if name.endswith("_BAND")
    }
    assert "owner_tax_mean_band" in bands
    binding = _registry(part)["us_housing_inputs_signal"]
    assert set(binding.pinned_values()) == bands


@pytest.mark.parametrize("part", WIRED_PARTS)
def test_every_routed_threshold_equals_todays_default(part) -> None:
    registry = _registry(part)
    for entry in _check_entries(part):
        binding = registry[entry.gate]
        spec = binding.spec
        if not spec.parameters:
            continue
        gate = resolve_reference(spec.gate, tool=binding.tool)
        defaults = inspect.signature(gate).parameters
        parsed = binding.tool["_parse_args"](MINIMAL_ARGV[part]) if spec.flags else None
        for key in spec.parameters:
            if key in spec.flags:
                today = getattr(parsed, spec.flags[key])
            elif defaults[key].default is inspect.Parameter.empty:
                # No value in code: the check file is the only source. ACS
                # local's are listed in CHECK_FILE_ONLY_THRESHOLDS; the
                # national release's went once it decided (PR 3d).
                local_only = CHECK_FILE_ONLY_THRESHOLDS.get(spec.check, frozenset())
                assert part != "local" or key in local_only, (entry.id, key)
                continue
            else:
                today = defaults[key].default
            assert _same(entry.parameters[key], today), (entry.id, key)


def test_the_local_releases_own_thresholds_have_no_value_in_code() -> None:
    registry = _registry("local")
    for check, keys in CHECK_FILE_ONLY_THRESHOLDS.items():
        binding = registry[check]
        spec = binding.spec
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
    tool = load_us_gate_tool("local")
    received: dict[str, object] = {}

    def gate(frame, **thresholds):
        received.update(thresholds)
        return GateResult(name="acs_local_take_up_signal", passed=True)

    monkeypatch.setattr(tool, "acs_local_take_up_signal_gate", gate)
    part_gates = us_part_manifest("local")
    altered = replace(
        part_gates,
        gates=tuple(
            replace(
                entry,
                parameters={**entry.parameters, "medicare_aged_share_floor": 0.5},
            )
            if entry.id == "us_local_take_up"
            else entry
            for entry in part_gates.gates
        ),
    )
    with open_check_run(
        altered,
        "local",
        release_id="us_local-declared-threshold",
        results_path=tmp_path / "check_results.json",
        registry=_registry("local"),
        release_candidate=True,
        conditions={"staging_location_rule_block_v1": False},
    ) as check_run:
        check_run.run_stage("local.take_up", EvidenceContext(frame=object()))
    assert check_run.outcome("us_local_take_up").status is GateStatus.PASSED
    # The gate takes the altered entry's values, in the form the threshold
    # reader gives the stage that records them.
    declared = us_declared_thresholds("us_local_take_up")
    assert set(declared) == CHECK_FILE_ONLY_THRESHOLDS["us_local_take_up_signal"]
    assert declared["medicare_aged_share_floor"] != 0.5
    assert received == {**declared, "medicare_aged_share_floor": 0.5}


def test_the_local_take_up_share_bands_are_pinned_to_the_shared_bands() -> None:
    # The bands the local take-up gate grades (TANF's; SNAP has none since
    # microcosm#1712 part B) are the shared take-up bands other entries pin,
    # so the entry's declared bands follow them as theirs do (review of
    # #2041).
    spec = US_CHECK_SPECS["us_local_take_up_signal"]
    assert "share_bands" in spec.pinned
    assert "share_bands" not in spec.parameters
    bands = resolve_reference(spec.pinned["share_bands"], tool=None)
    assert bands
    for column, band in bands.items():
        assert band is US_TAKE_UP_SHARE_BAND[column], column


@pytest.mark.parametrize("part", WIRED_PARTS)
def test_the_battery_gives_every_gate_each_keyword_it_requires(part) -> None:
    # A gate whose constant went takes the threshold as a keyword with no
    # default, so its binding must route it, and every entry declare it.
    tool = vars(load_us_gate_tool(part))
    for check in sorted({entry.gate for entry in _check_entries(part)}):
        spec = US_CHECK_SPECS[check]
        gate = resolve_reference(spec.gate, tool=tool)
        required = {
            name
            for name, parameter in inspect.signature(gate).parameters.items()
            if parameter.kind is inspect.Parameter.KEYWORD_ONLY
            and parameter.default is inspect.Parameter.empty
        }
        assert required <= set(spec.parameters) | set(spec.arguments), (
            check,
            sorted(required - set(spec.parameters) - set(spec.arguments)),
        )


@pytest.mark.parametrize("part", WIRED_PARTS)
def test_declared_thresholds_are_what_the_battery_routes(part) -> None:
    for entry in _entries(part):
        spec = US_CHECK_SPECS[entry.gate]
        declared = us_declared_thresholds(entry.id)
        # A pinned threshold is left out: the check reads its constant.
        assert set(declared) == set(spec.parameters) & set(entry.parameters)
        assert _same(declared, {key: entry.parameters[key] for key in declared})
        assert not any(isinstance(value, list) for value in declared.values())
    with pytest.raises(ValueError, match="declares no entry"):
        us_declared_thresholds(f"us_{part}_no_such_entry")


@pytest.mark.parametrize("part", WIRED_PARTS)
def test_entries_declare_exactly_their_gates_thresholds(part) -> None:
    registry = _registry(part)
    for entry in _check_entries(part):
        assert entry.gate in US_CHECK_SPECS, entry.id
        assert registry[entry.gate].name == entry.gate, entry.id
        assert set(entry.parameters) == registry[entry.gate].parameter_keys, entry.id
    # No spec is dead weight in its part: the checks declared with the
    # part's tool are exactly the checks its entries name.
    declared = getattr(battery_bindings, f"_us_{part}_specs")()
    assert {spec.check for spec in declared} == {entry.gate for entry in _entries(part)}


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


@pytest.mark.parametrize("part", WIRED_PARTS)
def test_every_entry_is_wired_at_a_site_calling_its_gate(part) -> None:
    declared = {entry.id: entry for entry in _entries(part)}
    sites = shadow_wiring(part)
    unknown = sorted({entry_id for entry_id, _, _ in sites} - set(declared))
    assert not unknown, unknown
    assert {entry_id for entry_id, _, _ in sites} == set(declared)
    tool = vars(load_us_gate_tool(part))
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
    # The us_weights_audit check calls the shared fit weight audit on its
    # own module, never a tool global, so the tool must call that same
    # object. The base builder's audit site calls no gate: its check run does.
    tool = load_us_gate_tool(part)
    reference = US_CHECK_SPECS[SHARED_AUDIT_CHECK].gate
    assert reference == "microcosm.build.gates:weights_audit_gate"
    assert tool.weights_audit_gate is resolve_reference(reference, tool=None)


def _altered_base_manifest(entry_id: str, **parameters):
    base_part = us_part_manifest("base")
    return replace(
        base_part,
        gates=tuple(
            replace(entry, parameters={**entry.parameters, **parameters})
            if entry.id == entry_id
            else entry
            for entry in base_part.gates
        ),
    )


def test_a_declared_threshold_off_todays_constant_fails_closed_and_blocks(
    tmp_path,
) -> None:
    # The pin is live where a constant stays (code outside the battery still
    # reads it): a spec edit that the constant does not follow fails the gate
    # closed at its next evaluation, and the base builder's check run, which
    # decides, blocks there. (Not a release candidate, on which the stages
    # this test leaves out would block too.)
    entry_id = "us_base_housing_inputs_pre_clone"
    altered = _altered_base_manifest(entry_id, rent_share_band=[0.0, 1.0])
    with open_check_run(
        altered,
        "base",
        release_id="us-base-altered",
        results_path=tmp_path / "check_results.json",
        registry=_registry("base"),
        release_candidate=False,
        conditions={"block_ladder_artifact": True, "location_rule_block_v1": False},
    ) as check_run:
        with pytest.raises(GateBatteryBlockedError) as blocked:
            check_run.run_stage(
                "base.housing_inputs_pre_clone", EvidenceContext(frame=object())
            )
        outcome = check_run.outcome(entry_id)
    assert blocked.value.blocking_gate_ids == (entry_id,)
    assert outcome.status is GateStatus.FAILED
    assert "evaluation_error" in outcome.result.details
    assert "differs from today's" in outcome.result.failures[0]


def test_a_routed_threshold_reaches_its_gate_from_the_entry(
    tmp_path, monkeypatch
) -> None:
    # Its constant went: the gate takes the entry's value, whatever it is.
    altered = _altered_base_manifest(
        "us_base_pregnancy", pregnant_share_band=[0.0, 1.0]
    )
    tool = vars(load_us_gate_tool("base"))
    seen = []

    def gate(frame, **thresholds):
        seen.append(thresholds)
        return GateResult(name="pregnancy_signal", passed=True)

    monkeypatch.setitem(tool, "us_pregnancy_signal_gate", gate)
    with open_check_run(
        altered,
        "base",
        release_id="us-base-altered",
        results_path=tmp_path / "check_results.json",
        registry=check_bindings("us", checks=("us_pregnancy_signal",), tool=tool),
        release_candidate=True,
        conditions={"block_ladder_artifact": True, "location_rule_block_v1": False},
    ) as check_run:
        check_run.run_stage("base.pregnancy", EvidenceContext(frame=object()))
    assert seen == [{"pregnant_share_band": (0.0, 1.0)}]
    assert check_run.outcome("us_base_pregnancy").status is GateStatus.PASSED


def _run_district_collapse_stage(tmp_path, origin, *, blocking: bool) -> StageResult:
    """The result of the district ESS stage on a full local build's check run."""

    with open_check_run(
        us_part_manifest("local"),
        "local",
        release_id="us_local-district-ess",
        results_path=tmp_path / "check_results.json",
        registry=_registry("local"),
        release_candidate=True,
        conditions={"staging_location_rule_block_v1": False},
    ):
        return run_stage(
            "local.district_ess_collapse",
            weight_origin=origin,
            district_ess_blocking=blocking,
        )


def test_a_blocking_district_collapse_fails_on_one_line_and_does_not_block(
    tmp_path,
) -> None:
    # The district ESS gate fails a blocking collapse on its counts, with no
    # failure line, and a result that fails must name why: the binding reads
    # the line district_ess_collapse_failures makes from the counts. The
    # entry is diagnostic, so the check run records the failure and does not
    # stop; under --district-ess-gate-blocking the tool's own code does.
    tool = vars(load_us_gate_tool("local"))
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
    result = _run_district_collapse_stage(tmp_path, origin, blocking=True)
    (outcome,) = result.outcomes.values()
    line = (
        "blocking district ESS gate: congressional districts with a calibrated "
        "Kish ESS 1 of 2 below 0.25 x their design-weight Kish ESS; 0 of 2 "
        "below 15"
    )
    assert outcome.status is GateStatus.FAILED
    assert outcome.result.failures == (line,)
    assert tool["district_ess_collapse_failures"](entry) == [line]
    assert result.blocking == ()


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
    tool = vars(load_us_gate_tool("local"))
    # The tool's own entry is written as before: passing, with its reason.
    entry = tool["district_ess_collapse_gate"](
        origin, relative_floor=0.25, absolute_floor=15.0, blocking=False
    )
    assert entry["passed"] is True and entry["criteria_met"] is None
    assert len(entry["failures"]) == 1
    result = _run_district_collapse_stage(tmp_path, origin, blocking=False)
    (outcome,) = result.outcomes.values()
    assert outcome.status is GateStatus.PASSED
    assert outcome.result.failures == ()
    assert tool["district_ess_collapse_failures"](entry) == []


def _infant_frame(household_weights: list[float], *, infants: int) -> Frame:
    """One adult per household, and one infant in each of the first ``infants``."""

    ids = np.arange(1, len(household_weights) + 1, dtype="int64")
    person = pd.concat(
        [
            pd.DataFrame({"person_household_id": ids, "age": 35.0}),
            pd.DataFrame({"person_household_id": ids[:infants], "age": 0.0}),
        ],
        ignore_index=True,
    )
    person["person_id"] = np.arange(1, len(person) + 1, dtype="int64")
    for offset, entity in enumerate(("tax_unit", "spm_unit", "family"), start=1):
        person[f"person_{entity}_id"] = person["person_household_id"] + offset * 100_000
    person["person_marital_unit_id"] = person["person_id"] + 400_000
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": ids}),
        "tax_unit": pd.DataFrame({"tax_unit_id": ids + 100_000}),
        "spm_unit": pd.DataFrame({"spm_unit_id": ids + 200_000}),
        "family": pd.DataFrame({"family_id": ids + 300_000}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": person["person_id"].to_numpy() + 400_000}
        ),
    }
    weights = Weights(
        values=np.asarray(household_weights, dtype=np.float64),
        kind=WeightKind.CALIBRATED,
    )
    return Frame(tables, US_SCHEMA, {"household": weights})


def _age_0_target(value: float, period: int) -> TargetSpec:
    name = f"census_pep.cy{period}.national_resident_population_age.age_0.population"
    return TargetSpec(
        name=name,
        entity="household",
        value=value,
        measure=name,
        period=period,
        source="Census PEP, synthetic",
        family="census_population",
        metadata={
            "materializer": "population_age",
            "target_role": "population_age",
            "geography_scope": "national",
            "age_lower_bound": "0",
            "age_upper_bound": "1",
        },
    )


@pytest.mark.parametrize("period", [2023, 2024])
def test_the_infant_support_binding_passes_every_argument(tmp_path, period) -> None:
    # The binding maps the registry, the base frame and the period onto the
    # gate. A mixed-year registry needs the period, and the starting ESS
    # comes from the base frame, so the run's verdict and details match a
    # direct call only when every argument arrives (review of #1892, round 2).
    tool = vars(load_us_gate_tool("national"))
    check_run = open_check_run(
        us_part_manifest("national"),
        "national",
        release_id="us-national-infant-support",
        results_path=tmp_path / "check_results.json",
        registry=check_bindings("us", checks=("us_infant_support_signal",), tool=tool),
        release_candidate=True,
        conditions={
            "frozen_support_selection": False,
            "exact_k_arm": False,
            "cps_educational_attainment": False,
            "scf_education_debt": False,
        },
    )
    registry = TargetRegistry(
        [_age_0_target(90.0, 2023), _age_0_target(100.0, 2024)], country="us"
    )
    export = _infant_frame([100.0], infants=1)
    base = _infant_frame([50.0, 50.0], infants=2)

    # As the build runs it: the stage waits, so its failure stops nothing here.
    evidence = EvidenceContext(
        frame=export,
        artifacts={"target_registry": registry, "base_frame": base, "period": period},
    )
    with check_run:
        result = run_stage(
            "national.infant_support", evidence, decide_at="national.end"
        )
    (outcome,) = result.outcomes.values()
    expected = tool["us_infant_support_signal_gate"](
        export,
        target_registry=registry,
        starting_frame=base,
        period=period,
        **us_declared_thresholds("us_national_infant_support"),
    )
    assert expected.passed is (period == 2024)
    assert outcome.status is (
        GateStatus.PASSED if period == 2024 else GateStatus.FAILED
    )
    assert outcome.result.failures == expected.failures
    assert outcome.result.details == expected.details
    assert outcome.result.details["age_0_target"]["value"] == (
        90.0 if period == 2023 else 100.0
    )
    assert outcome.result.details["starting_age_0_effective_sample_size"] == 2.0


def test_only_a_mapping_gate_takes_a_failure_line_maker() -> None:
    spec = US_CHECK_SPECS["us_district_ess_collapse"]
    assert spec.failure_lines in spec.references
    with pytest.raises(ValueError, match="failure_lines reads a mapping"):
        replace(spec, returns="failures")

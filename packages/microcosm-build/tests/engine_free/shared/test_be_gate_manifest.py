"""Belgium's checks.json against the transport gate registry.

Belgium's transport graph declares a terminal ``gates.battery@1`` node.
These tests run the battery's parameter validators on the packaged manifest.
NZ's twin is ``TestNewZealandManifest`` in
test_transport_gate_bindings.py.
"""

from __future__ import annotations

import json

import pytest

from microcosm.build.check_registry import shared_check_bindings
from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import (
    EvidenceContext,
    GateStatus,
    blocking_outcomes,
    evaluate_entries,
    validate_gate_parameters,
)
from microcosm.build.transport.gate_bindings import (
    validate_required_gate_parameters,
)
from test_support.paths import paths_for

#: The checks Belgium, New Zealand, Armenia and Canada share, by name.
SHARED_BINDINGS = shared_check_bindings()

BE_ROOT = paths_for("microcosm-build").package / "src/microcosm/build/be"


@pytest.fixture(scope="module")
def spec():
    return load_country_spec("be")


def _entry(spec, entry_id: str):
    (entry,) = (e for e in spec.gates.gates if e.id == entry_id)
    return entry


#: Applicable rows whose gate has no transport binding yet. Both validators
#: skip them, so they report a gap rather than a pass or a refusal.
UNBOUND_APPLICABLE = {"macro_realism_nbb"}


def test_parameters_are_routed_and_complete(spec) -> None:
    validate_gate_parameters(spec.gates, SHARED_BINDINGS)
    validate_required_gate_parameters(spec.gates, SHARED_BINDINGS)


def test_every_gate_is_bound_or_declared_not_applicable(spec) -> None:
    # The validators skip a row whose gate has no binding, so a shared change
    # that dropped a binding Belgium uses would leave the test above passing.
    unbound = {
        entry.id
        for entry in spec.gates.gates
        if entry.not_applicable is None and entry.gate not in SHARED_BINDINGS
    }
    assert unbound == UNBOUND_APPLICABLE


@pytest.mark.parametrize(
    ("entry_id", "gate"),
    [
        ("calibration_reference_inventory", "calibration_reference_coverage"),
        ("calibration_weights_audit", "weights_audit"),
        ("donor_support_bounds", "support"),
    ],
)
def test_skeleton_evidence_gates_are_release_blocking(spec, entry_id, gate) -> None:
    entry = _entry(spec, entry_id)
    assert entry.gate == gate
    assert entry.phase == "build.end"
    assert entry.criticality == "release_blocking"
    assert entry.not_applicable is None
    assert entry.evidence_absent_blocks
    if gate == "weights_audit":
        assert entry.parameters == {"maximum_relative_mass_change": 0.025}
    elif gate == "support":
        assert set(entry.parameters) == {"structural_columns"}
        assert {
            (column["entity"], column["column"])
            for column in entry.parameters["structural_columns"]
        } == {
            ("household", "be_atomic_area"),
            ("household", "be_area_system"),
            ("household", "be_area_basis"),
            ("household", "household_commune_nis"),
            ("household", "household_province_nis"),
            ("household", "household_region_nuts1"),
            ("household", "household_community_code"),
            ("person", "commune_nis"),
            ("person", "province_nis"),
            ("person", "region_nuts1"),
            ("person", "community_code"),
            ("family_benefit_unit", "family_benefit_unit_head_person_id"),
            ("household", "source_household_id"),
        }
    else:
        assert not entry.parameters


@pytest.mark.parametrize(
    ("entry_id", "gate", "threshold"),
    [
        (
            "weight_effective_sample_size",
            "weight_ess",
            {"minimum_effective_sample_size": 3000},
        ),
        (
            "weight_max_to_median_ratio",
            "weight_ratio",
            {"maximum_max_to_median_ratio": 5},
        ),
    ],
)
def test_be_mc6_weight_gates_use_ruled_thresholds(
    spec, entry_id, gate, threshold
) -> None:
    entry = _entry(spec, entry_id)
    assert entry.gate == gate
    assert entry.phase == "build.end"
    assert entry.criticality == "release_blocking"
    assert entry.not_applicable is None
    assert entry.evidence_absent_blocks
    assert entry.parameters == {
        "aggregation_column": "source_household_id",
        "required_weight_entity": "household",
        "required_weight_kind": "calibrated",
        **threshold,
    }


def test_be_mc6_cell_support_blocks_without_diagnostics(spec) -> None:
    entry = _entry(spec, "reported_cell_support")
    assert entry.gate == "cell_support"
    assert entry.phase == "build.end"
    assert entry.criticality == "release_blocking"
    assert entry.not_applicable is None
    assert entry.evidence_absent_blocks
    parameters = dict(entry.parameters)
    assert list(parameters.pop("required_scenarios")) == ["S0"]
    assert list(parameters.pop("required_cells")) == [
        f"region_by_income_decile/{region}/{decile}"
        for region in ("BE1", "BE2", "BE3")
        for decile in range(1, 11)
    ]
    assert parameters == {
        "aggregation_column": "source_household_id",
        "required_weight_entity": "household",
        "required_weight_kind": "calibrated",
        "minimum_cell_ess": 100,
        "maximum_contribution_cv": 2,
        "maximum_single_donor_dollar_share": 0.1,
        "target_minimum_cell_ess": 100,
        "target_maximum_single_donor_dollar_share": 0.1,
    }
    outcomes = evaluate_entries(
        spec.gates,
        (entry.id,),
        EvidenceContext(spec=spec),
        registry=SHARED_BINDINGS,
    )
    (outcome,) = outcomes
    assert outcome.status is GateStatus.EVIDENCE_ABSENT
    assert "cell_diagnostics" in outcome.reason
    assert blocking_outcomes(outcomes, release_candidate=False) == outcomes


def test_nonnegative_columns_are_the_source_manifest_list(spec) -> None:
    declared = list(
        dict.fromkeys(
            column
            for stage in spec.sources.stages
            for column in stage.nonnegative_outputs
        )
    )
    assert list(_entry(spec, "nonnegative_columns").parameters["columns"]) == declared


def test_formula_owned_columns_are_the_bound_rule_outputs(spec) -> None:
    # Until Belgium has an export contract; then pin formula_owned_excluded,
    # as NZ does.
    bindings = json.loads(
        (BE_ROOT / "axiom_rules_bindings.json").read_text(encoding="utf-8")
    )["bindings"]
    bound = sorted({column for row in bindings for column in row["variables"]})
    entry = _entry(spec, "formula_owned_export")
    assert list(entry.parameters["formula_owned_columns"]) == bound


def test_fit_tolerances_follow_the_be_mc6_ruling(spec) -> None:
    statuses = {
        reference.metadata["method_card_status"]
        for reference in spec.target_references
        if reference.metadata["method_card_row"] == "BE-MC6"
        and reference.metadata["activation_status"] == "active"
    }
    assert statuses == {"adopted_d3517"}
    fit = _entry(spec, "calibration_per_family_fit")
    assert fit.not_applicable is None
    assert fit.evidence_absent_blocks
    assert fit.parameters == {
        "within": 0.05,
        "min_family_share": 1,
        "hard_within": 0.05,
        "min_hard_family_share": 1,
        "min_family_size": 1,
    }
    for entry_id in ("demographics_vs_statbel", "national_and_nuts1_admin_aggregates"):
        assert _entry(spec, entry_id).not_applicable is None, entry_id
    demography_tolerances = {
        float(reference.metadata["fit_tolerance"])
        for reference in spec.target_references
        if reference.family == "demography"
    }
    demography = _entry(spec, "demographics_vs_statbel").parameters
    assert demography_tolerances == {demography["default_rtol"]} == {0.02}
    assert list(demography["families"]) == ["demography"]
    other_tolerances = {
        float(reference.metadata["fit_tolerance"])
        for reference in spec.target_references
        if reference.family != "demography"
    }
    national = _entry(spec, "national_and_nuts1_admin_aggregates").parameters
    assert other_tolerances == {national["default_rtol"]} == {0.05}


def test_commune_row_waits_for_commune_fiscal_income_references(spec) -> None:
    entry = _entry(spec, "commune_fiscal_income_fit")
    assert entry.criticality == "diagnostic"
    selected = {
        (reference.family, reference.ledger_selector.get("geography_level"))
        for reference in spec.target_references
    }
    # Activate the row (families, geography_levels, a ruled default_rtol)
    # once a commune fiscal income reference exists.
    has_reference = ("fiscal_income", "commune") in selected
    assert (entry.not_applicable is not None) is not has_reference

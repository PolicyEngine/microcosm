"""The diagnostics artifact: a calibration's evidence ships with it.

Behavioral contracts: the payload carries every per-target row, the whole
loss trajectory, and every skipped target with its reason; it round-trips
through strict JSON (no NaN/Infinity tokens); and the file writer produces
the artifact a release directory publishes.
"""

from __future__ import annotations

import gc
import json
import logging
import weakref
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from microcosm.calibrate import (
    CALIBRATION_DIAGNOSTICS_ASSEMBLY_SCHEMA_VERSION,
    TARGET_LOSS_ATTRIBUTION_WARNING_CODES,
    TARGET_LOSS_BASIS_HASH_ALGORITHM,
    CalibrationHierarchy,
    ConstraintMatrixDroppedError,
    DroppedConstraintMatrix,
    HierarchyCategory,
    HierarchyDimension,
    HierarchyGeography,
    HierarchyNode,
    Target,
    TargetDiagnostic,
    TargetRegistry,
    TargetSet,
    TargetSpec,
    calibrate,
    calibrate_l0_refit,
    diagnostics_payload,
    geography_constants,
    past_cap_census,
    score_targets,
    without_constraint_matrix,
    write_calibration_diagnostics,
)
from microcosm.calibrate._target_loss_attribution import target_loss_basis_hash
from microcosm.calibrate.artifacts import encode_problem
from microcosm.calibrate.diagnostics import target_surface_payload
from microcosm.calibrate.geography_constants import (
    UK_GEOGRAPHY_ID_TO_LABEL,
    UK_WIDE_GEOGRAPHY_IDS,
    US_STATE_FIPS_TO_POSTAL,
    US_STATE_NUMERIC_FIPS_TO_POSTAL,
    US_STATE_POSTAL_TO_NUMERIC_FIPS,
)
from microcosm.calibrate.solve import zero_target_loss_census
from microcosm.diagnostics import (
    CalibrationDiagnosticsV8,
    expand_calibration_diagnostics,
    parse_calibration_diagnostics,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-calibrate")

_ATTRIBUTION_ROW_FIELDS = {
    "target_loss_weight",
    "target_loss_weight_share",
    "target_loss_scale",
    "final_capped_scaled_error",
    "final_loss_contribution",
}
_ATTRIBUTION_FIXTURE_DIR = _TEST_PATHS.tests / "fixtures" / "target_loss_attribution"


def test_shared_geography_constant_views_are_consistent() -> None:
    assert dict(UK_GEOGRAPHY_ID_TO_LABEL) == {
        "K02000001": "United Kingdom",
        "K03000001": "Great Britain",
        "K04000001": "England and Wales",
        "E92000001": "England",
        "W92000004": "Wales",
        "S92000003": "Scotland",
        "N92000002": "Northern Ireland",
        "E12000001": "North East",
        "E12000002": "North West",
        "E12000003": "Yorkshire and The Humber",
        "E12000004": "East Midlands",
        "E12000005": "West Midlands",
        "E12000006": "East of England",
        "E12000007": "London",
        "E12000008": "South East",
        "E12000009": "South West",
    }
    assert UK_WIDE_GEOGRAPHY_IDS == {"K02000001", "K03000001", "K04000001"}
    assert UK_WIDE_GEOGRAPHY_IDS <= set(UK_GEOGRAPHY_ID_TO_LABEL)
    assert len(US_STATE_FIPS_TO_POSTAL) == 51
    assert US_STATE_FIPS_TO_POSTAL["01"] == "AL"
    assert US_STATE_FIPS_TO_POSTAL["11"] == "DC"
    assert US_STATE_FIPS_TO_POSTAL["56"] == "WY"
    assert dict(US_STATE_NUMERIC_FIPS_TO_POSTAL) == {
        int(fips): postal for fips, postal in US_STATE_FIPS_TO_POSTAL.items()
    }
    assert dict(US_STATE_POSTAL_TO_NUMERIC_FIPS) == {
        postal: int(fips) for fips, postal in US_STATE_FIPS_TO_POSTAL.items()
    }


def test_us_state_names_are_the_names_the_state_facts_carry() -> None:
    # Every state label the ledger targets of the US release
    # populace-us-2024-buildo-acs-local-766b7c7 carry, for the 50 states and
    # DC: the Census names Chronicle's state facts use (microcosm#1335).
    names = geography_constants.US_STATE_FIPS_TO_NAME
    assert list(names) == list(US_STATE_FIPS_TO_POSTAL)
    assert dict(names) == {
        "01": "Alabama",
        "02": "Alaska",
        "04": "Arizona",
        "05": "Arkansas",
        "06": "California",
        "08": "Colorado",
        "09": "Connecticut",
        "10": "Delaware",
        "11": "District of Columbia",
        "12": "Florida",
        "13": "Georgia",
        "15": "Hawaii",
        "16": "Idaho",
        "17": "Illinois",
        "18": "Indiana",
        "19": "Iowa",
        "20": "Kansas",
        "21": "Kentucky",
        "22": "Louisiana",
        "23": "Maine",
        "24": "Maryland",
        "25": "Massachusetts",
        "26": "Michigan",
        "27": "Minnesota",
        "28": "Mississippi",
        "29": "Missouri",
        "30": "Montana",
        "31": "Nebraska",
        "32": "Nevada",
        "33": "New Hampshire",
        "34": "New Jersey",
        "35": "New Mexico",
        "36": "New York",
        "37": "North Carolina",
        "38": "North Dakota",
        "39": "Ohio",
        "40": "Oklahoma",
        "41": "Oregon",
        "42": "Pennsylvania",
        "44": "Rhode Island",
        "45": "South Carolina",
        "46": "South Dakota",
        "47": "Tennessee",
        "48": "Texas",
        "49": "Utah",
        "50": "Vermont",
        "51": "Virginia",
        "53": "Washington",
        "54": "West Virginia",
        "55": "Wisconsin",
        "56": "Wyoming",
    }


def _hierarchy(
    name: str,
    *,
    provider_id: str,
    provider_label: str,
    category_id: str,
    category_label: str,
    geography_id: str,
    geography_label: str,
    geography_level: str,
    dimensions: tuple[HierarchyDimension, ...] = (),
    target_label: str | None = None,
) -> CalibrationHierarchy:
    return CalibrationHierarchy(
        provider=HierarchyNode(provider_id, provider_label),
        category=HierarchyCategory(category_id, category_label, provider_id),
        geography=HierarchyGeography(geography_id, geography_label, geography_level),
        dimensions=dimensions,
        target=HierarchyNode(name, target_label or name.capitalize()),
    )


def _result(feasible_frame, *, with_skip: bool = False, epochs: int = 120):
    frame, truths = feasible_frame()
    targets = [
        Target(
            name="population",
            entity="household",
            value=truths["population"] * 1.2,
            measure="household_count",
        ),
        Target(
            name="income",
            entity="household",
            value=truths["income"] * 1.2,
            measure="income",
            tolerance=truths["income"],
        ),
    ]
    if with_skip:
        targets.append(
            Target(
                name="ghost",
                entity="household",
                value=1.0,
                measure="no_such_column",
            )
        )
    return calibrate(frame, TargetSet(tuple(targets)), epochs=epochs, seed=0)


def test_payload_carries_full_evidence(feasible_frame) -> None:
    result = _result(feasible_frame, epochs=120)
    payload = diagnostics_payload(result)

    assert payload["schema_version"] == 6
    assert payload["weight_entity"] == "household"
    assert payload["target_surface"]["n_targets"] == len(result.diagnostics)
    assert len(payload["target_surface"]["sha256"]) == 64
    assert payload["target_surface"]["constraint_matrix"]["rows"] == len(
        result.diagnostics
    )
    assert len(payload["loss_trajectory"]) == 120
    assert len(payload["targets"]) == len(result.diagnostics)
    assert payload["n_records"] == result.weights.shape[0]
    assert payload["final_loss"] == result.final_loss
    assert payload["fraction_within_10pct"] == result.fraction_within_10pct
    assert payload["options"]["epochs"] == 120
    assert payload["options"]["seed"] == 0

    income = next(row for row in payload["targets"] if row["name"].startswith("income"))
    assert income["target_name"] == "income"
    assert income["entity"] == "household"
    assert income["measure"] == {"kind": "column", "name": "income"}
    assert income["metadata"] == {}
    assert income["initial_estimate"] is not None
    assert income["final_estimate"] is not None
    assert income["within_tolerance"] is True  # tolerance was a whole truth wide
    population = next(
        row for row in payload["targets"] if row["name"].startswith("population")
    )
    assert population["within_tolerance"] is None  # no tolerance declared


def test_payload_uses_compiled_target_hierarchy_without_registry(
    feasible_frame,
) -> None:
    frame, truths = feasible_frame()
    hierarchy = _hierarchy(
        "population",
        provider_id="census_pep",
        provider_label="Census Population Estimates Program",
        category_id="census_pep.population",
        category_label="Population",
        geography_id="0100000US",
        geography_label="United States",
        geography_level="country",
    )
    result = score_targets(
        frame,
        TargetSet(
            (
                Target(
                    name="population",
                    entity="household",
                    value=truths["population"],
                    measure="household_count",
                    source="Census PEP fixture",
                    hierarchy=hierarchy,
                ),
            )
        ),
    )

    payload = diagnostics_payload(result)

    # Producers assemble schema 8, labels on every row; the writer publishes
    # it as schema 9 with the labels in catalogs.
    assert payload["schema_version"] == CALIBRATION_DIAGNOSTICS_ASSEMBLY_SCHEMA_VERSION
    assert payload["targets"][0]["hierarchy"] == {
        "provider": {
            "id": "census_pep",
            "label": "Census Population Estimates Program",
        },
        "category": {
            "id": "census_pep.population",
            "label": "Population",
            "provider_id": "census_pep",
        },
        "geography": {
            "id": "0100000US",
            "label": "United States",
            "level": "country",
        },
        "dimensions": [],
        "target": {"id": "population", "label": "Population"},
    }


def test_payload_rejects_mixed_hierarchy_coverage(feasible_frame) -> None:
    frame, truths = feasible_frame()
    result = score_targets(
        frame,
        TargetSet(
            (
                Target(
                    name="population",
                    entity="household",
                    value=truths["population"],
                    measure="household_count",
                    hierarchy=_hierarchy(
                        "population",
                        provider_id="census_pep",
                        provider_label="Census Population Estimates Program",
                        category_id="census_pep.population",
                        category_label="Population",
                        geography_id="0100000US",
                        geography_label="United States",
                        geography_level="country",
                    ),
                ),
                Target(
                    name="income",
                    entity="household",
                    value=truths["income"],
                    measure="income",
                ),
            )
        ),
    )

    with pytest.raises(ValueError, match="cannot mix targets"):
        diagnostics_payload(result)


def test_payload_reports_complete_uniform_final_loss_attribution(
    feasible_frame,
) -> None:
    result = _result(feasible_frame, epochs=1)
    payload = diagnostics_payload(result)

    assert payload["schema_version"] == 6
    assert payload["diagnostic_warnings"] == []
    basis = payload["target_loss_basis"]
    assert basis["formula"] == (
        "weighted_mean(min(abs((estimate - target) / scale), cap))"
    )
    assert basis["cap"] == result.target_loss_cap
    assert basis["target_count"] == len(result.diagnostics)
    assert basis["total_target_weight"] == len(result.diagnostics)
    assert basis["weight_kind"] == "uniform"
    assert basis["scale_kind"] == "default_target"
    assert basis["hash_algorithm"] == TARGET_LOSS_BASIS_HASH_ALGORITHM
    assert len(basis["sha256"]) == 64

    assert all(_ATTRIBUTION_ROW_FIELDS <= row.keys() for row in payload["targets"])
    assert sum(row["target_loss_weight_share"] for row in payload["targets"]) == (
        pytest.approx(1.0)
    )
    assert sum(row["final_loss_contribution"] for row in payload["targets"]) == (
        pytest.approx(result.final_loss, rel=1e-12, abs=1e-12)
    )


def test_zero_weight_rows_have_their_own_fit_summary(feasible_frame):
    frame, truths = feasible_frame()
    targets = TargetSet(
        (
            Target(
                name="income",
                entity="household",
                value=truths["income"],
                measure="income",
            ),
            Target(name="miss", entity="household", value=0, measure="household_count"),
        )
    )
    result = score_targets(frame, targets, target_loss_weights=np.asarray([1.0, 0.0]))
    payload = diagnostics_payload(result)
    assert result.fraction_within_10pct == payload["fraction_within_10pct"] == 1
    assert payload["options"]["target_fit"] == {
        "training_target_count": 1,
        "zero_weight_target_count": 1,
        "zero_weight_fraction_within_10pct": 0,
    }


def test_payload_reports_unequal_weights_custom_scales_and_zero_target(
    feasible_frame,
) -> None:
    frame, truths = feasible_frame()
    targets = TargetSet(
        (
            Target(
                name="zero_population",
                entity="household",
                value=0.0,
                measure="household_count",
            ),
            Target(
                name="income",
                entity="household",
                value=truths["income"],
                measure="income",
            ),
        )
    )
    result = score_targets(
        frame,
        targets,
        target_loss_weights=np.asarray([2.0, 6.0]),
        target_loss_scales=np.asarray([1.0, 50.0]),
        target_loss_cap=0.75,
    )
    payload = diagnostics_payload(result)
    zero_row, income_row = payload["targets"]

    assert payload["target_loss_basis"]["weight_kind"] == "provided"
    assert payload["target_loss_basis"]["scale_kind"] == "provided"
    assert zero_row["target_loss_weight"] == 2.0
    assert zero_row["target_loss_weight_share"] == 0.25
    assert zero_row["target_loss_scale"] == 1.0
    assert zero_row["final_capped_scaled_error"] == 0.75
    assert income_row["target_loss_weight_share"] == 0.75
    assert sum(row["final_loss_contribution"] for row in payload["targets"]) == (
        pytest.approx(result.final_loss, rel=1e-12, abs=1e-12)
    )


def test_zero_targets_keep_a_positive_loss_weight_under_split_weighting(
    feasible_frame,
) -> None:
    """microcosm#104: a zero-valued target stays in the loss.

    Under the default scale ``max(abs(target), 1)`` a zero target is measured
    in one unit of its basis, and a weighting that splits the loss between
    amount and count rows (half each) still gives it a positive weight; the
    solve's options census the zero rows so a scheme that drops them shows.
    """

    frame, truths = feasible_frame()
    targets = TargetSet(
        (
            Target(
                name="zero_population",
                entity="household",
                value=0.0,
                measure="household_count",
            ),
            Target(
                name="income",
                entity="household",
                value=truths["income"],
                measure="income",
            ),
        )
    )
    # One count row and one amount row, each half of the loss.
    result = score_targets(frame, targets, target_loss_weights=np.asarray([0.5, 0.5]))
    census = result.options["target_loss_scales"]["zero_targets"]
    assert census == {
        "n": 1,
        "scale_min": 1.0,
        "scale_max": 1.0,
        "loss_weight_min": 0.5,
        "loss_weight_max": 0.5,
        "zero_weighted": 0,
    }
    zero_row, _ = diagnostics_payload(result)["targets"]
    assert zero_row["target_loss_scale"] == 1.0
    assert zero_row["target_loss_weight"] > 0.0
    # A positive estimate on the zero row is charged, not ignored.
    assert zero_row["final_loss_contribution"] > 0.0


def test_a_surface_without_zero_targets_reports_none() -> None:
    assert zero_target_loss_census(np.asarray([3.0, 4.0]), np.asarray([3.0, 4.0])) == {
        "n": 0
    }
    assert (
        zero_target_loss_census(
            np.asarray([0.0, 4.0]), np.asarray([1.0, 4.0]), np.asarray([0.0, 1.0])
        )["zero_weighted"]
        == 1
    )


def test_target_loss_basis_hash_is_stable_and_sensitive() -> None:
    names = ["population@2024", "income@2024"]
    weights = np.asarray([1.0, 2.0])
    scales = np.asarray([100.0, 200.0])
    expected = target_loss_basis_hash(names, weights, scales)

    assert target_loss_basis_hash(names, weights.copy(), scales.copy()) == expected
    assert target_loss_basis_hash(list(reversed(names)), weights, scales) != expected
    assert target_loss_basis_hash(names, np.asarray([1.0, 3.0]), scales) != expected
    assert target_loss_basis_hash(names, weights, np.asarray([100.0, 201.0])) != (
        expected
    )


@pytest.mark.parametrize(
    "fixture_name",
    [
        "valid_uniform.json",
        "valid_unequal_custom_scales.json",
        "unavailable_warning.json",
    ],
)
def test_schema_v6_target_loss_attribution_fixtures_are_valid(
    fixture_name: str,
) -> None:
    payload = json.loads((_ATTRIBUTION_FIXTURE_DIR / fixture_name).read_text())

    assert payload["schema_version"] == 6
    json.dumps(payload, allow_nan=False)
    if payload["diagnostic_warnings"]:
        assert "target_loss_basis" not in payload
        assert all(
            _ATTRIBUTION_ROW_FIELDS.isdisjoint(row.keys()) for row in payload["targets"]
        )
    else:
        assert payload["target_loss_basis"]["hash_algorithm"] == (
            TARGET_LOSS_BASIS_HASH_ALGORITHM
        )
        assert sum(
            row["final_loss_contribution"] for row in payload["targets"]
        ) == pytest.approx(payload["final_loss"], rel=1e-12, abs=1e-12)


def _assert_attribution_withheld(payload: dict, *, warning_code: str) -> None:
    assert "target_loss_basis" not in payload
    assert payload["diagnostic_warnings"] == [
        {
            "code": warning_code,
            "severity": "warning",
            "message": payload["diagnostic_warnings"][0]["message"],
        }
    ]
    assert all(
        _ATTRIBUTION_ROW_FIELDS.isdisjoint(row.keys()) for row in payload["targets"]
    )


def test_attribution_alignment_failure_warns_and_preserves_core_diagnostics(
    feasible_frame,
    caplog,
) -> None:
    result = _result(feasible_frame, epochs=1)
    invalid = replace(
        result,
        target_loss_weights=np.ones(len(result.diagnostics) + 1),
    )

    with caplog.at_level(logging.WARNING):
        payload = diagnostics_payload(invalid)

    code = TARGET_LOSS_ATTRIBUTION_WARNING_CODES["alignment"]
    _assert_attribution_withheld(payload, warning_code=code)
    assert code in caplog.text
    assert payload["final_loss"] == result.final_loss
    assert len(payload["targets"]) == len(result.diagnostics)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target_loss_weights", np.asarray([-1.0, 2.0])),
        ("target_loss_weights", np.asarray([0.0, 0.0])),
        ("target_loss_scales", np.asarray([1.0, np.nan])),
        ("target_loss_scales", np.asarray([1.0, 0.0])),
    ],
)
def test_invalid_attribution_values_warn_without_partial_rows(
    feasible_frame,
    field: str,
    value: np.ndarray,
) -> None:
    result = _result(feasible_frame, epochs=1)
    payload = diagnostics_payload(replace(result, **{field: value}))

    _assert_attribution_withheld(
        payload,
        warning_code=TARGET_LOSS_ATTRIBUTION_WARNING_CODES["invalid_basis"],
    )


def test_contribution_mismatch_warns_instead_of_failing_diagnostics(
    feasible_frame,
) -> None:
    result = _result(feasible_frame, epochs=1)
    invalid = replace(result, closing_loss=result.final_loss + 0.1)

    payload = diagnostics_payload(invalid)

    _assert_attribution_withheld(
        payload,
        warning_code=TARGET_LOSS_ATTRIBUTION_WARNING_CODES["contribution_mismatch"],
    )
    assert payload["final_loss"] == invalid.final_loss


def test_unexpected_attribution_assembly_failure_warns_and_preserves_core_payload(
    feasible_frame,
    monkeypatch,
) -> None:
    result = _result(feasible_frame, epochs=1)

    def fail_assembly(_result) -> None:
        raise RuntimeError("synthetic assembly failure")

    monkeypatch.setattr(
        "microcosm.calibrate.diagnostics.assemble_target_loss_attribution",
        fail_assembly,
    )
    payload = diagnostics_payload(result)

    _assert_attribution_withheld(
        payload,
        warning_code=TARGET_LOSS_ATTRIBUTION_WARNING_CODES["assembly_error"],
    )
    warning_message = payload["diagnostic_warnings"][0]["message"]
    assert "RuntimeError: synthetic assembly failure" in warning_message
    assert payload["final_loss"] == result.final_loss


def test_skipped_targets_ship_with_their_reason(feasible_frame) -> None:
    result = _result(feasible_frame, with_skip=True)
    payload = diagnostics_payload(result)
    assert len(payload["skipped"]) == 1
    skip = payload["skipped"][0]
    assert skip["name"] == "ghost"
    assert "no_such_column" in skip["reason"]
    # The skip never leaks into the compiled target rows.
    assert all(not row["name"].startswith("ghost") for row in payload["targets"])


def test_result_retains_materialized_aligned_final_loss_basis(feasible_frame) -> None:
    frame, truths = feasible_frame()
    targets = TargetSet(
        (
            Target(
                name="population",
                entity="household",
                value=truths["population"] * 1.2,
                measure="household_count",
            ),
            Target(
                name="ghost",
                entity="household",
                value=1.0,
                measure="no_such_column",
            ),
            Target(
                name="income",
                entity="household",
                value=truths["income"] * 1.2,
                measure="income",
            ),
        )
    )
    result = calibrate(
        frame,
        targets,
        epochs=1,
        seed=0,
        target_loss_weights=np.asarray([2.0, 99.0, 6.0]),
        target_loss_scales=np.asarray([10.0, 99.0, 50.0]),
        target_loss_cap=0.75,
    )

    assert [diagnostic.name for diagnostic in result.diagnostics] == [
        "population@0",
        "income@0",
    ]
    np.testing.assert_allclose(result.target_loss_weights, [2.0, 6.0])
    np.testing.assert_allclose(result.target_loss_scales, [10.0, 50.0])
    assert result.target_loss_cap == 0.75

    default_result = _result(feasible_frame, epochs=1)
    np.testing.assert_allclose(
        default_result.target_loss_weights,
        np.ones(len(default_result.diagnostics)),
    )
    np.testing.assert_allclose(
        default_result.target_loss_scales,
        np.maximum(
            np.abs([row.target for row in default_result.diagnostics]),
            1.0,
        ),
    )


def test_payload_is_strict_json(feasible_frame) -> None:
    result = _result(feasible_frame)
    payload = diagnostics_payload(result)
    encoded = json.dumps(payload, allow_nan=False)  # raises on NaN/inf
    assert json.loads(encoded) == payload


def test_current_writer_rejects_hierarchy_free_payload(
    feasible_frame,
    tmp_path: Path,
) -> None:
    result = _result(feasible_frame)
    path = tmp_path / "calibration_diagnostics.json"
    outcome = write_calibration_diagnostics(
        result, tmp_path / "calibration_diagnostics.json"
    )
    assert outcome.status == "failed"
    assert outcome.error_code == "validation_error"
    assert not path.exists()


def test_writer_reports_failure_without_aborting_the_build(
    feasible_frame,
    tmp_path: Path,
) -> None:
    result = _result(feasible_frame, epochs=1)

    outcome = write_calibration_diagnostics(
        result,
        tmp_path / "missing-parent" / "calibration_diagnostics.json",
    )
    assert outcome.status == "failed"


def test_payload_can_carry_target_registry_identity(
    feasible_frame,
    tmp_path: Path,
) -> None:
    frame, truths = feasible_frame()
    registry = TargetRegistry(
        (
            TargetSpec(
                name="population",
                entity="household",
                measure="household_count",
                value=truths["population"] * 1.2,
                period=2024,
                source="Census PEP 2024",
                family="census_population",
                hierarchy=_hierarchy(
                    "population",
                    provider_id="census_pep",
                    provider_label="Census Population Estimates Program",
                    category_id="census.population",
                    category_label="Population",
                    geography_id="0100000US",
                    geography_label="United States",
                    geography_level="country",
                ),
            ),
            TargetSpec(
                name="income",
                entity="household",
                measure="income",
                value=truths["income"] * 1.2,
                period=2024,
                source="IRS SOI 2024",
                family="irs_soi",
                metadata={
                    "ledger_selector_source_name": "irs_soi",
                    "ledger_measure_concept": "irs_soi.adjusted_gross_income",
                    "ledger_measure_unit": "usd",
                    "ledger_geography_level": "state",
                    "ledger_geography_id": "0400000US06",
                    "ledger_layout_groupby_dimension": "filing_status",
                    "ledger_layout_groupby_value_id": "single",
                    "ledger_layout_groupby_value_label": "Single return",
                    "ledger_filter_filing_status": "single",
                    "diagnostic_target_label": "California adjusted gross income",
                },
                hierarchy=_hierarchy(
                    "income",
                    provider_id="irs_soi",
                    provider_label="IRS Statistics of Income",
                    category_id="irs_soi.adjusted_gross_income",
                    category_label="Adjusted gross income",
                    geography_id="0400000US06",
                    geography_label="California",
                    geography_level="state",
                    dimensions=(
                        HierarchyDimension(
                            "filing_status",
                            "Filing status",
                            "single",
                            "Single return",
                        ),
                    ),
                    target_label="California adjusted gross income",
                ),
            ),
        ),
        country="us",
    )
    result = calibrate(frame, registry.to_target_set(), epochs=120, seed=0)
    payload = diagnostics_payload(result, target_registry=registry)

    assert payload["target_registry"] == {
        "country": "us",
        "version": registry.version,
        "n_specs": 2,
    }
    income = next(row for row in payload["targets"] if row["target_name"] == "income")
    assert income["period"] == 2024
    assert income["source"] == "IRS SOI 2024"
    assert income["hierarchy"] == {
        "provider": {"id": "irs_soi", "label": "IRS Statistics of Income"},
        "category": {
            "id": "irs_soi.adjusted_gross_income",
            "label": "Adjusted gross income",
            "provider_id": "irs_soi",
        },
        "geography": {
            "id": "0400000US06",
            "label": "California",
            "level": "state",
        },
        "dimensions": [
            {
                "id": "filing_status",
                "label": "Filing status",
                "value_id": "single",
                "value_label": "Single return",
            }
        ],
        "target": {"id": "income", "label": "California adjusted gross income"},
    }
    assert "dimensions" not in payload
    assert income["registry"]["family"] == "irs_soi"
    precomputed_target_surface = {
        **payload["target_surface"],
        "sha256": "f" * 64,
    }
    output = tmp_path / "calibration_diagnostics.json"
    outcome = write_calibration_diagnostics(
        result,
        output,
        target_registry=registry,
        target_surface=precomputed_target_surface,
    )
    assert outcome.status == "available"
    payload["target_surface"] = precomputed_target_surface
    written = json.loads(output.read_text())
    assert written["schema_version"] == 9
    assert expand_calibration_diagnostics(
        parse_calibration_diagnostics(written)
    ) == CalibrationDiagnosticsV8.model_validate(payload)


def test_registry_diagnostics_publish_uk_geography_and_all_ledger_dimensions(
    feasible_frame,
) -> None:
    frame, truths = feasible_frame()
    geographies = {
        "K02000001": "United Kingdom",
        "K03000001": "Great Britain",
        "E92000001": "England",
        "S92000003": "Scotland",
    }
    registry = TargetRegistry(
        tuple(
            TargetSpec(
                name=f"population_female_{geography_id}",
                entity="household",
                measure="household_count",
                value=truths["population"],
                period=2025,
                source="ons | Population table | https://example.test/ons",
                family="ons_population",
                metadata={
                    "ledger_selector_source_name": "ons",
                    "ledger_measure_concept": "ons.population",
                    "ledger_measure_unit": "count",
                    "ledger_geography_level": "country",
                    "ledger_geography_id": geography_id,
                    "ledger_layout_groupby_dimension": "age_band",
                    "ledger_layout_groupby_value_id": "18_64",
                    "ledger_layout_groupby_value_label": "Aged 18 to 64",
                    "ledger_filter_sex": "female",
                },
                hierarchy=_hierarchy(
                    f"population_female_{geography_id}",
                    provider_id="ons",
                    provider_label="Office for National Statistics",
                    category_id="ons.population",
                    category_label="Population",
                    geography_id=geography_id,
                    geography_label=geography_label,
                    geography_level="country",
                    dimensions=(
                        HierarchyDimension(
                            "age_band", "Age band", "18_64", "Aged 18 to 64"
                        ),
                        HierarchyDimension("sex", "Sex", "female", "Female"),
                    ),
                ),
            )
            for geography_id, geography_label in geographies.items()
        ),
        country="uk",
    )
    result = score_targets(frame, registry.to_target_set())

    payload = diagnostics_payload(result, target_registry=registry)

    hierarchy = payload["targets"][2]["hierarchy"]
    assert hierarchy["provider"] == {
        "id": "ons",
        "label": "Office for National Statistics",
    }
    assert hierarchy["category"]["id"] == "ons.population"
    assert hierarchy["geography"] == {
        "id": "E92000001",
        "label": "England",
        "level": "country",
    }
    assert [dimension["id"] for dimension in hierarchy["dimensions"]] == [
        "age_band",
        "sex",
    ]


def test_registry_diagnostics_separate_measure_from_variable_category(
    feasible_frame,
) -> None:
    frame, truths = feasible_frame()
    registry = TargetRegistry(
        (
            TargetSpec(
                name="employment_income_amount_band_100000",
                entity="household",
                measure="income",
                value=truths["income"],
                period=2025,
                source="HMRC SPI",
                family="hmrc",
                metadata={
                    "ledger_selector_source_name": "hmrc",
                    "ledger_measure_concept": "hmrc.spi_employment_income_amount",
                    "ledger_measure_unit": "gbp",
                    "ledger_filter_total_income_lower_bound": "100000",
                },
                hierarchy=_hierarchy(
                    "employment_income_amount_band_100000",
                    provider_id="hmrc",
                    provider_label="HM Revenue and Customs",
                    category_id="hmrc.survey_of_personal_incomes",
                    category_label="Survey of Personal Incomes",
                    geography_id="K02000001",
                    geography_label="United Kingdom",
                    geography_level="country",
                    dimensions=(
                        HierarchyDimension(
                            "total_income_lower_bound",
                            "Total income lower bound",
                            "100000",
                            "100000",
                        ),
                    ),
                ),
            ),
            TargetSpec(
                name="employment_income_count_band_100000",
                entity="household",
                measure="household_count",
                value=truths["population"],
                period=2025,
                source="HMRC SPI",
                family="hmrc",
                metadata={
                    "ledger_selector_source_name": "hmrc",
                    "ledger_measure_concept": "hmrc.spi_employment_income_count",
                    "ledger_measure_unit": "count",
                    "ledger_filter_total_income_lower_bound": "100000",
                },
                hierarchy=_hierarchy(
                    "employment_income_count_band_100000",
                    provider_id="hmrc",
                    provider_label="HM Revenue and Customs",
                    category_id="hmrc.survey_of_personal_incomes",
                    category_label="Survey of Personal Incomes",
                    geography_id="K02000001",
                    geography_label="United Kingdom",
                    geography_level="country",
                    dimensions=(
                        HierarchyDimension(
                            "total_income_lower_bound",
                            "Total income lower bound",
                            "100000",
                            "100000",
                        ),
                    ),
                ),
            ),
        ),
        country="uk",
    )
    result = score_targets(frame, registry.to_target_set())

    payload = diagnostics_payload(result, target_registry=registry)

    categories = [row["hierarchy"]["category"] for row in payload["targets"]]
    assert categories[0] == categories[1]
    assert categories[0]["id"] == "hmrc.survey_of_personal_incomes"
    assert all(
        row["hierarchy"]["dimensions"][0]["id"] == "total_income_lower_bound"
        for row in payload["targets"]
    )


def test_registry_diagnostics_reject_missing_compiled_target_identity(
    feasible_frame,
) -> None:
    result = _result(feasible_frame, epochs=1)
    registry = TargetRegistry(
        (
            TargetSpec(
                name="different",
                entity="household",
                measure="household_count",
                value=1.0,
                source="Fixture",
            ),
        ),
        country="us",
    )

    with pytest.raises(ValueError, match="does not contain compiled target row"):
        diagnostics_payload(result, target_registry=registry)


def test_registry_diagnostics_require_hierarchy_for_every_target(
    feasible_frame,
) -> None:
    frame, truths = feasible_frame()
    registry = TargetRegistry(
        (
            TargetSpec(
                name="population",
                entity="household",
                measure="household_count",
                value=truths["population"],
                source="Fixture",
            ),
        ),
        country="us",
    )
    result = score_targets(frame, registry.to_target_set())

    with pytest.raises(ValueError, match="hierarchy for every registry-backed"):
        diagnostics_payload(result, target_registry=registry)


def test_payload_reports_weight_concentration(feasible_frame) -> None:
    """The accuracy-vs-spread coordinates ship with every calibration."""
    result = _result(feasible_frame)
    payload = diagnostics_payload(result)

    assert payload["effective_sample_size"] == result.effective_sample_size
    assert payload["realized_max_weight_ratio"] == result.realized_max_weight_ratio
    assert payload["top_1pct_weight_share"] == result.top_1pct_weight_share
    assert payload["effective_sample_size"] > 0.0


def test_payload_accepts_l0_refit_result(feasible_frame) -> None:
    """The diagnostics writer accepts the builder's L0RefitResult.

    It reports ``fraction_within_10pct`` from the refit stage.
    """
    frame, truths = feasible_frame()
    targets = TargetSet(
        (
            Target(
                name="income",
                entity="household",
                value=truths["income"] * 1.2,
                measure="income",
            ),
            Target(
                name="population",
                entity="household",
                value=truths["population"],
                measure="household_count",
            ),
        )
    )
    result = calibrate_l0_refit(
        frame, targets, epochs=120, seed=0, l0_lambda=0.003, mass="conserve"
    )
    payload = diagnostics_payload(result)

    assert payload["options"]["post_l0_refit"] is True
    assert payload["fraction_within_10pct"] == result.refit.fraction_within_10pct
    assert payload["effective_sample_size"] == result.refit.effective_sample_size
    np.testing.assert_allclose(
        result.target_loss_weights,
        result.refit.target_loss_weights,
    )
    np.testing.assert_allclose(
        result.target_loss_scales,
        result.refit.target_loss_scales,
    )
    assert result.target_loss_cap == result.refit.target_loss_cap
    # The census reads the cap through the L0RefitResult's merged options.
    assert payload["past_cap_census"]["cap"] == 10.0
    json.dumps(payload, allow_nan=False)


def _census_stub(rows, options):
    """A duck-typed result for the census: (name, target, initial, final) rows."""
    diagnostics = tuple(
        TargetDiagnostic(
            name=name,
            target=target,
            initial_estimate=initial,
            final_estimate=final,
            relative_error=(final - target) / target if target else final - target,
            within_tolerance=None,
        )
        for name, target, initial, final in rows
    )
    return SimpleNamespace(diagnostics=diagnostics, options=options)


def test_past_cap_census_classifies_every_row_class() -> None:
    """Exact classification against the loss's own scale rule max(|t|, 1)."""
    result = _census_stub(
        [
            ("inside@2024", 100.0, 90.0, 100.0),  # never past
            ("escaped@2024", 100.0, 250.0, 105.0),  # 1.5 -> 0.05
            ("frozen@2024", 100.0, 350.0, 320.0),  # 2.5 -> 2.2
            ("pushed@2024", 100.0, 150.0, 240.0),  # 0.5 -> 1.4
            ("zero_target@2024", 0.0, 0.0, 1.2),  # scale 1: 0.0 -> 1.2
            # |target| < 1 uses scale 1, not the raw relative error (which
            # would be 0.8 -> 3.2 against the 0.5 target).
            ("small_target@2024", 0.5, 0.9, 2.1),  # 0.4 -> 1.6
            ("boundary@2024", 100.0, 100.0, 200.0),  # 0.0 -> exactly 1.0
        ],
        options={"target_loss_scales": {"cap": 1.0}},
    )
    census = past_cap_census(result)

    assert census["cap"] == 1.0
    assert census["n_targets"] == 7
    assert census["initial_past_cap"] == 2  # escaped, frozen
    assert census["final_past_cap"] == 4  # frozen + the three pushed out
    assert census["escaped"] == 1
    assert census["frozen"] == 1
    assert census["pushed_out"] == 3
    # Worst final miss first. The boundary row (exactly AT the cap) is NOT
    # past cap: torch.clamp keeps gradient at the boundary, so the row still
    # pulls — "past cap" means strictly greater (zero gradient).
    assert [row["name"] for row in census["pushed_out_rows"]] == [
        "small_target@2024",
        "pushed@2024",
        "zero_target@2024",
    ]
    pushed = census["pushed_out_rows"][1]
    assert pushed["init_rel"] == 0.5
    assert pushed["final_rel"] == 1.4
    # The identities every census must satisfy.
    assert census["initial_past_cap"] == census["escaped"] + census["frozen"]
    assert census["final_past_cap"] == census["frozen"] + census["pushed_out"]


def test_past_cap_census_without_a_recorded_cap_is_none() -> None:
    result = _census_stub([("row@2024", 100.0, 100.0, 100.0)], options={})
    assert past_cap_census(result) is None


def test_past_cap_census_reads_score_targets_options_shape(feasible_frame) -> None:
    """score_targets records a top-level target_loss_cap; a score has no motion."""
    frame, truths = feasible_frame()
    targets = TargetSet(
        (
            Target(
                name="income",
                entity="household",
                # The current weights overshoot this tiny target by far more
                # than the cap, so the row scores past-cap (frozen).
                value=truths["income"] * 0.001,
                measure="income",
            ),
            Target(
                name="population",
                entity="household",
                value=truths["population"],
                measure="household_count",
            ),
        )
    )
    result = score_targets(frame, targets, target_loss_cap=1.0)
    census = past_cap_census(result)

    assert census["cap"] == 1.0
    # Score-only results carry initial == final estimates: nothing moves.
    assert census["escaped"] == 0
    assert census["pushed_out"] == 0
    assert census["frozen"] == 1
    assert census["initial_past_cap"] == census["final_past_cap"] == 1
    payload = diagnostics_payload(result)
    assert payload["past_cap_census"] == census


def test_payload_census_from_a_real_solve(feasible_frame) -> None:
    """A hopeless row stays past the cap and the payload censuses it."""
    frame, truths = feasible_frame()
    targets = TargetSet(
        (
            Target(
                name="income",
                entity="household",
                # ~1000x below the starting estimate: past the cap at
                # initialization and unreachable in a short solve.
                value=truths["income"] * 0.001,
                measure="income",
            ),
            Target(
                name="population",
                entity="household",
                value=truths["population"] * 1.05,
                measure="household_count",
            ),
        )
    )
    result = calibrate(frame, targets, epochs=30, seed=0, target_loss_cap=1.0)
    payload = diagnostics_payload(result)
    census = payload["past_cap_census"]

    assert census["cap"] == 1.0
    assert census["n_targets"] == 2
    assert census["frozen"] >= 1
    assert census["initial_past_cap"] == census["escaped"] + census["frozen"]
    assert census["final_past_cap"] == census["frozen"] + census["pushed_out"]
    assert census == past_cap_census(result)
    json.dumps(payload, allow_nan=False)


def _sparse_targets(truths) -> TargetSet:
    """Income on every household and renters on about a third of them, so the
    constraint matrix stores fewer entries than it has cells."""
    return TargetSet(
        (
            Target(
                name="income",
                entity="household",
                value=truths["income"] * 1.2,
                measure="income",
            ),
            Target(
                name="renters",
                entity="household",
                value=truths["renters"] * 1.1,
                measure="is_renter",
            ),
        )
    )


def _sparse_result(feasible_frame):
    frame, truths = feasible_frame()
    return calibrate(frame, _sparse_targets(truths), epochs=20, seed=0)


def _l0_refit_result(feasible_frame):
    frame, truths = feasible_frame()
    return calibrate_l0_refit(
        frame,
        _sparse_targets(truths),
        epochs=40,
        seed=0,
        l0_lambda=0.003,
        mass="conserve",
    )


def _assert_sparse(matrix) -> None:
    rows, columns = matrix.shape
    assert 0 < matrix.nnz < rows * columns


def _matrix_references(problem) -> list[weakref.ref]:
    """Weak references to a constraint matrix and each array that stores it."""
    matrix = problem.matrix
    return [
        weakref.ref(matrix),
        weakref.ref(matrix.data),
        weakref.ref(matrix.indices),
        weakref.ref(matrix.indptr),
    ]


def test_dropping_the_constraint_matrix_keeps_its_shape_and_nonzero_count(
    feasible_frame,
) -> None:
    """The matrix is freed; the target surface and the payload are unchanged."""
    result = _sparse_result(feasible_frame)
    _assert_sparse(result.problem.matrix)
    shape = tuple(result.problem.matrix.shape)
    nonzero_count = int(result.problem.matrix.nnz)
    surface = target_surface_payload(result)
    payload = diagnostics_payload(result)
    references = _matrix_references(result.problem)

    dropped = without_constraint_matrix(result)
    del result
    gc.collect()

    assert [
        index for index, reference in enumerate(references) if reference() is not None
    ] == []
    assert isinstance(dropped.problem.matrix, DroppedConstraintMatrix)
    assert dropped.problem.matrix.shape == shape
    assert dropped.problem.matrix.nnz == nonzero_count
    assert (dropped.problem.n_targets, dropped.problem.n_weights) == shape
    assert target_surface_payload(dropped) == surface
    assert diagnostics_payload(dropped) == payload
    # Dropping twice keeps the recorded numbers.
    again = without_constraint_matrix(dropped)
    assert again.problem.matrix.shape == shape
    assert again.problem.matrix.nnz == nonzero_count


def test_dropping_an_l0_refit_result_drops_the_selection_matrix_too(
    feasible_frame,
) -> None:
    """Under L0 selection the selection's full-frame matrix is freed as well."""
    result = _l0_refit_result(feasible_frame)
    _assert_sparse(result.selection.problem.matrix)
    _assert_sparse(result.refit.problem.matrix)
    refit_shape = tuple(result.refit.problem.matrix.shape)
    refit_nonzero_count = int(result.refit.problem.matrix.nnz)
    selection_shape = tuple(result.selection.problem.matrix.shape)
    selection_nonzero_count = int(result.selection.problem.matrix.nnz)
    surface = target_surface_payload(result)
    payload = diagnostics_payload(result)
    references = [
        *_matrix_references(result.selection.problem),
        *_matrix_references(result.refit.problem),
    ]

    dropped = without_constraint_matrix(result)
    del result
    gc.collect()

    assert [
        index for index, reference in enumerate(references) if reference() is not None
    ] == []
    assert dropped.selection.problem.matrix.shape == selection_shape
    assert dropped.selection.problem.matrix.nnz == selection_nonzero_count
    assert dropped.refit.problem.matrix.shape == refit_shape
    assert dropped.refit.problem.matrix.nnz == refit_nonzero_count
    assert target_surface_payload(dropped) == surface
    assert diagnostics_payload(dropped) == payload


def test_a_dropped_constraint_matrix_refuses_every_use_that_needs_its_entries(
    feasible_frame,
) -> None:
    """A later call that needs the matrix raises; it never sees an empty one."""
    dropped = without_constraint_matrix(_result(feasible_frame, epochs=20))
    matrix = dropped.problem.matrix
    weights = np.asarray(dropped.weights, dtype=np.float64)

    with pytest.raises(ConstraintMatrixDroppedError, match="was dropped"):
        dropped.problem.estimates(weights)
    with pytest.raises(ConstraintMatrixDroppedError, match="was dropped"):
        matrix @ weights
    with pytest.raises(ConstraintMatrixDroppedError, match="was dropped"):
        weights @ matrix
    with pytest.raises(ConstraintMatrixDroppedError, match="was dropped"):
        matrix[0:1]
    with pytest.raises(ConstraintMatrixDroppedError, match="was dropped"):
        matrix.toarray()
    with pytest.raises(ConstraintMatrixDroppedError, match="was dropped"):
        _ = matrix.data
    with pytest.raises(ConstraintMatrixDroppedError, match="was dropped"):
        np.asarray(matrix)
    with pytest.raises(ConstraintMatrixDroppedError, match="was dropped"):
        len(matrix)
    # Encoding the problem for an artifact needs every entry. SciPy reports
    # the refusal as its own error raised from this one.
    with pytest.raises(
        (ConstraintMatrixDroppedError, TypeError, ValueError)
    ) as encoding_error:
        encode_problem(dropped.problem, entity_ids=list(range(len(weights))))
    assert isinstance(encoding_error.value, ConstraintMatrixDroppedError) or isinstance(
        encoding_error.value.__cause__, ConstraintMatrixDroppedError
    )


def test_a_dropped_matrix_keeps_the_stored_entry_count() -> None:
    """``nnz`` is the stored-entry count the target surface records, explicit
    zeros included, not the count of nonzero values or of cells."""
    matrix = sparse.csr_array(
        (np.array([1.0, 0.0, 2.0]), np.array([0, 2, 1]), np.array([0, 2, 3])),
        shape=(2, 4),
    )
    assert (matrix.nnz, matrix.count_nonzero()) == (3, 2)

    dropped = DroppedConstraintMatrix.of(matrix)

    assert (dropped.shape, dropped.nnz) == ((2, 4), 3)
    assert DroppedConstraintMatrix.of(dropped) is dropped


def test_dropping_the_constraint_matrix_returns_other_objects_unchanged() -> None:
    """A stand-in for a result holds no compiled matrix and passes through."""
    stand_in = SimpleNamespace(diagnostics=[], problem=SimpleNamespace(targets=[]))
    assert without_constraint_matrix(stand_in) is stand_in

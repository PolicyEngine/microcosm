"""Reviewed selector inventory and ERP bridge, including a pinned-feed audit."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
from collections import Counter
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from microcosm.build.check_registry import shared_check_bindings
from microcosm.build.country_spec import load_country_spec
from microcosm.build.gate_battery import EvidenceContext
from microcosm.build.ledger_artifact import (
    ChronicleFeedPinMismatchError,
    load_ledger_consumer_artifact,
)
from microcosm.build.ledger_targets import (
    compile_ledger_target_references,
    fact_matches_selector,
    reference_fact_selectors,
)
from microcosm.build.reference_profiles import (
    REFERENCE_DOCUMENT_KEYS,
    reference_document_sha256,
    resolve_reference_profiles,
    validate_reference_resolution,
)
from microcosm.build.transport import compose
from microcosm.build.transport.gate_bindings import (
    DIAGNOSTICS,
    SURFACE,
)
from microcosm.build.transport.target_kernels import parse_reference_document
from microcosm.calibrate import (
    CalibrationProblem,
    CalibrationResult,
    TargetDiagnostic,
    default_target_loss_scales,
    diagnostics_payload,
)
from microcosm.calibrate.hierarchy_labels import hierarchy_label_choices
from microcosm.diagnostics import (
    CalibrationDiagnosticsV8,
    catalog_calibration_diagnostics,
)
from microcosm.frame.weights import WeightKind, Weights
from test_support.paths import paths_for
from tools.generate_nz_target_references import build_reference_documents

#: The checks Belgium, New Zealand, Armenia and Canada share, by name.
SHARED_BINDINGS = shared_check_bindings()

_PATHS = paths_for("microcosm-build")
_SPEC = _PATHS.package / "src/microcosm/build/nz"
_RECEIPT_DOCUMENTS = ("target_references.json", "precal_references.json")
_NZ_SUPER_TA_RECORD_SET = "msd_nzs_vp.june2026.nzs_territorial_authority"
_MSD_PENSION_TOTAL_RECORD_SET = "msd_nzs_vp.june2026.recipient_total"
REGIONS = (
    "01",
    "02",
    "03",
    "04",
    "05",
    "06",
    "07",
    "08",
    "09",
    "12",
    "13",
    "14",
    "15",
    "16",
    "17",
    "18",
)
ERP = [
    ("01", 198500, 201100),
    ("02", 1755200, 1816000),
    ("03", 516800, 532100),
    ("04", 346500, 351500),
    ("05", 52300, 52700),
    ("06", 179000, 179700),
    ("07", 129400, 130300),
    ("08", 257800, 260700),
    ("09", 538000, 543400),
    ("12", 33900, 34700),
    ("13", 676600, 698200),
    ("14", 248500, 253900),
    ("15", 102700, 104800),
    ("16", 59100, 59900),
    ("17", 54300, 54300),
    ("18", 50800, 50800),
    ("NZ", 5200000, 5324700),
]
RESIDUALS = [
    ("01", 70476, 66261, 4215, 70470, 6),
    ("02", 539490, 521835, 17655, 539358, 132),
    ("03", 177543, 170253, 7290, 177447, 96),
    ("04", 118452, 113598, 4854, 118437, 15),
    ("05", 17124, 16236, 888, 17124, 0),
    ("06", 62964, 59523, 3441, 62910, 54),
    ("07", 48108, 46329, 1779, 48090, 18),
    ("08", 95187, 92073, 3114, 95175, 12),
    ("09", 194406, 188772, 5634, 194370, 36),
    ("12", 14205, 13347, 858, 14199, 6),
    ("13", 248550, 242292, 6258, 248520, 30),
    ("14", 91563, 89067, 2496, 91551, 12),
    ("15", 40185, 38892, 1293, 40182, 3),
    ("16", 21864, 21030, 834, 21864, 0),
    ("17", 20577, 20112, 465, 20571, 6),
    ("18", 19590, 18966, 624, 19587, 3),
    ("99", 240, 225, 15, 240, 0),
]


def _document(name):
    return json.loads((_SPEC / name).read_text())


def _rows(name="target_references.json"):
    return _document(name)["target_references"]


def _nz_super_rows():
    return [
        next(row for row in _rows(filename) if row["name"] == "msd_nz_super_recipients")
        for filename in _RECEIPT_DOCUMENTS
    ]


def _parsed(rows):
    return parse_reference_document(
        {"country": "nz", "target_references": rows}, country="nz"
    )


def _effective_rows(profile="mar"):
    document, _, _ = resolve_reference_profiles(
        _document("target_references.json"),
        _document("reference_profiles.json"),
        {"census_residual_allocation": profile, "aging_index": "central"},
        _document("reference_intervals.json"),
        factor_context=_document("reference_aging.json"),
    )
    return document["target_references"]


def _diagnostic_rows(rows):
    """Measure reviewed transformations without activating packaged fit rows."""
    rows = copy.deepcopy(rows)
    for row in rows:
        row["metadata"]["activation_status"] = "active"
    return rows


def test_inventory_has_exact_contract_counts_and_named_parking_reasons():
    counts = Counter(row["metadata"]["contract_target_id"] for row in _rows())
    assert counts == {
        "stats_nz_population_by_age_region": 64,
        "stats_nz_population_by_territorial_authority": 66,
        "stats_nz_census_households_by_size_region": 152,
        "stats_nz_census_households_by_size_national": 4,
        "stats_nz_census_families_by_type_region": 51,
        "stats_nz_census_households_by_tenure_region": 34,
        # R2C-4 + Wave 2: 24 coarse stand-in income + 12 income tax + 38 age×income + 28 wage/salary.
        "ird_taxable_income_standin_people_by_band": 12,
        "ird_taxable_income_standin_total_by_band": 12,
        "ird_tax_on_taxable_income_standin_by_band": 12,
        "ird_taxable_income_people_by_age_band": 38,
        "ird_wage_salary_standin_people_by_band": 14,
        "ird_wage_salary_standin_total_by_band": 14,
        "msd_main_benefit_recipients_by_program_age": 12,
        "msd_main_benefit_recipients_by_program_region": 48,
        "msd_main_benefit_recipients_by_region_sex": 32,
        "msd_main_benefit_recipients_by_region_age": 64,
        "msd_main_benefit_recipients_by_ta": 66,
        "msd_nz_super_recipients": 1,
        "msd_nz_super_recipients_by_ta": 66,
        "msd_nz_super_recipients_by_age": 4,
        "msd_nz_super_recipients_by_sex": 2,
        "msd_veterans_pension_recipients": 1,
        "msd_accommodation_supplement_recipients": 1,
        "treasury_accommodation_assistance_expenditure": 1,
        "treasury_benefit_expenditure": 5,
        "treasury_wff_expenditure": 4,
        "ird_wff_recipient_families": 5,
        "ird_wff_supported_children": 1,
        "ird_wff_recipient_families_by_child_count": 5,
        "ird_wff_recipient_families_by_family_income_band": 32,
    }
    assert len(_rows("precal_references.json")) == 451
    for filename, active in (
        ("target_references.json", 431),
        # G8-r2c E activates the 235 P1 wage rows and G8-x0 adds 133 rent rows.
        ("precal_references.json", 448),
    ):
        rows = _rows(filename)
        assert (
            sum(row["metadata"]["activation_status"] == "active" for row in rows)
            == active
        )
        assert len({row["name"] for row in rows}) == len(rows)
        assert all(row.get("tolerance") is None for row in rows)
        for row in rows:
            if row["metadata"]["activation_status"] != "active":
                assert row["metadata"]["parking_reason"].strip(), row["name"]
    exclusions = _document("reference_inventory.json")["exclusions"]
    assert {row["id"] for row in exclusions} >= {
        "other_main_benefits",
        "all_main_benefits",
        "combined_youth_and_young_parent",
        "ta_999_erp",
        "qes_prefu_and_b5_ageing",
        "wff_entitlement_dollars",
        "wff_income_unknown_and_total",
    }
    assert all(row["reason"].strip() for row in exclusions)


def test_every_parked_row_refuses_direct_compilation():
    for filename in ("target_references.json", "precal_references.json"):
        for reference in _parsed(_rows(filename)):
            if reference.metadata["activation_status"] != "active":
                with pytest.raises(ValueError, match="non-executable placeholder"):
                    compile_ledger_target_references([], [reference], country="nz")


def test_wff_uses_active_vote_revenue_dollars_and_parks_ty2024_counts():
    rows = [row for row in _rows() if row["family"] == "working_for_families"]
    assert len(rows) == 47
    assert Counter(row["metadata"]["activation_status"] for row in rows) == {
        "active": 3,
        "parked_tiny_hours_sensitive_credit": 1,
        "parked_policy_shift_or_takeup": 43,
    }
    active_wff = [
        row for row in rows if row["metadata"]["activation_status"] == "active"
    ]
    mftc_rows = [
        row
        for row in rows
        if row["metadata"]["activation_status"] == "parked_tiny_hours_sensitive_credit"
    ]
    parked_wff = [
        row
        for row in rows
        if row["metadata"]["activation_status"] == "parked_policy_shift_or_takeup"
    ]
    assert {(row["name"], row["entity"], row["measure"]) for row in active_wff} == {
        (
            "treasury_family_tax_credit_expenditure",
            "family",
            "family_tax_credit_paid",
        ),
        (
            "treasury_in_work_tax_credit_expenditure",
            "family",
            "in_work_tax_credit_paid",
        ),
        (
            "treasury_best_start_tax_credit_expenditure",
            "family",
            "best_start_tax_credit_paid",
        ),
    }
    assert len(mftc_rows) == 1
    assert mftc_rows[0]["name"] == "treasury_minimum_family_tax_credit_expenditure"
    assert mftc_rows[0]["measure"] == "minimum_family_tax_credit_paid"
    assert mftc_rows[0]["metadata"]["criticality"] == "diagnostic"
    for row in (*active_wff, *mftc_rows):
        assert row["assertion_policy"] == "allow_source_projection"
        assert row["period"] == 2026
        assert row["ledger_selector"]["source_name"] == "treasury"
        assert (
            row["ledger_selector"]["record_set_id"]
            == "treasury.estimates.revenue.benefits.fy2026"
        )
    assert {row["ledger_selector"]["period_value"] for row in parked_wff} == {2024}
    assert {
        (row["entity"], row["measure"]) for row in parked_wff if "filter" not in row
    } == {
        ("person", "wff_supported_child"),
        ("family", "receives_wff"),
        ("family", "receives_ftc"),
        ("family", "receives_iwtc"),
        ("family", "receives_bstc"),
        ("family", "receives_mftc"),
    }
    assert {row["filter"] for row in parked_wff if "filter" in row} == {
        *(f"wff_income_b{i:02d}_indicator" for i in range(1, 9)),
        *(f"wff_children_{n}_indicator" for n in (1, 2, 3, 4, "5_plus")),
    }
    for row in parked_wff:
        selector = row["ledger_selector"]
        assert "entitlement_nzd" not in str(selector["source_measure_id"])
        assert row["assertion_policy"] == "observed_only"
        assert selector["entity_name"] == row["entity"]
        if row.get("filter", "").startswith("wff_children_"):
            assert row["measure"] == "receives_wff"
    for credit in ("wff", "ftc", "iwtc", "bstc"):
        income = [
            row
            for row in parked_wff
            if row["measure"] == f"receives_{credit}"
            and row.get("filter", "").startswith("wff_income_")
        ]
        assert len(income) == 8
        labels = []
        cuts = [0, 30_000, 45_000, 60_000, 75_000, 90_000, 110_000, 140_000, None]
        for index, row in enumerate(income):
            selector = row["ledger_selector"]
            assert selector["source_measure_id"] == f"{credit}_recipient_families"
            members = selector["dimension_values"][
                "family_scheme_income_band_source_label"
            ]
            assert row["value_operation"] == "sum"
            assert row["expected_member_count"] == len(members)
            assert members[0] == cuts[index] + 5000
            assert members[-1] == (cuts[index + 1] or "180,000+")
            assert row["filter"] == f"wff_income_b{index + 1:02d}_indicator"
            labels.extend(members)
        assert labels == [*range(5000, 180001, 5000), "180,000+"]


@pytest.mark.parametrize("profile", ["low", "central", "high"])
def test_composed_fit_has_612_active_targets_and_parks_ty2024_wff_counts(profile):
    spec = compose.load_transport_spec("nz")
    document = compose.transport_resource(
        spec, "target_references", profile_selection={"aging_index": profile}
    )
    rows = document["target_references"]
    active = [row for row in rows if row["metadata"]["activation_status"] == "active"]
    assert len(active) == 612
    assert Counter(row["family"] for row in active) == {
        "accommodation_supplement": 1,
        "benefit_expenditure": 5,
        "demography": 130,
        "household_structure": 48,
        "housing_tenure": 32,
        "income": 24,
        "income_by_age": 37,
        "income_tax": 12,
        "main_benefits": 222,
        "superannuation": 70,
        "wages_and_salaries": 28,
        "working_for_families": 3,
    }
    # Wave 5 (v1): Accommodation Supplement statutory pre-calibration indicator
    # & annual dollars enter nz.targets.problem, while post-calibration scenario
    # columns stay downstream of calibration.
    problem_node = next(
        node
        for node in spec["resources"]["transport_graph"]["nodes"]
        if node["id"] == "nz.targets.problem"
    )
    problem_cols = [
        column for entry in problem_node["inputs"] for column in entry["columns"]
    ]
    assert "accommodation_supplement_entitled_precal_indicator" in problem_cols
    assert "accommodation_supplement_entitled_precal_annual" in problem_cols
    assert "accommodation_supplement_entitled_weekly_payment" not in problem_cols
    assert "accommodation_supplement_positive_payment_indicator" not in problem_cols
    assert "minimum_family_tax_credit_paid" not in problem_cols
    exempt = {
        row["name"]
        for row in spec["resources"]["reference_selection"]["resources"][
            "target_references"
        ]["exempt"]
    }
    assert exempt == {
        row["name"] for row in rows if row["metadata"]["activation_status"] != "active"
    }
    for row in rows:
        if row["family"] != "working_for_families":
            continue
        if row["name"] == "treasury_minimum_family_tax_credit_expenditure":
            assert row["name"] in exempt
            assert (
                row["metadata"]["activation_status"]
                == "parked_tiny_hours_sensitive_credit"
            )
            assert row["metadata"]["criticality"] == "diagnostic"
        elif row["metadata"]["contract_target_id"] == "treasury_wff_expenditure":
            assert row["name"] not in exempt
            assert row["metadata"]["activation_status"] == "active"
        else:
            assert row["name"] in exempt
            assert (
                row["metadata"]["activation_status"] == "parked_policy_shift_or_takeup"
            )
            assert row["metadata"]["criticality"] == "diagnostic"
            assert "Wave 4" in row["metadata"]["parking_reason"]


def test_wave4_wff_dollars_ta_population_and_subnational_main_benefits(artifact):
    document = compose.transport_resource(
        compose.load_transport_spec("nz"), "target_references"
    )
    active_rows = [
        row
        for row in document["target_references"]
        if row["metadata"]["activation_status"] == "active"
    ]
    registry = compile_ledger_target_references(
        artifact.facts, _parsed(active_rows), country="nz"
    )
    by_name = {spec.name: spec for spec in registry.specs}
    assert len(by_name) == 612
    assert by_name["msd_accommodation_supplement_recipients_national"].value == 363309
    assert (
        by_name["msd_accommodation_supplement_recipients_national"].family
        == "accommodation_supplement"
    )
    assert (
        by_name["msd_accommodation_supplement_recipients_national"].measure
        == "accommodation_supplement_entitled_precal_indicator"
    )
    assert by_name["treasury_accommodation_assistance_expenditure"].value == 2322160000
    assert (
        by_name["treasury_accommodation_assistance_expenditure"].family
        == "benefit_expenditure"
    )
    assert (
        by_name["treasury_accommodation_assistance_expenditure"].measure
        == "accommodation_supplement_entitled_precal_annual"
    )
    rows_by_name = {row["name"]: row for row in document["target_references"]}
    # Verify the 89 empirically parked diagnostic rows are absent from active targets.
    assert "ird_taxable_income_people_by_age_band__a15_19__i40k_60k" not in by_name
    assert (
        rows_by_name["ird_taxable_income_people_by_age_band__a15_19__i40k_60k"][
            "metadata"
        ]["activation_status"]
        == "parked_donor_support_ratio_exceeds_weight_cap"
    )
    assert (
        rows_by_name["ird_taxable_income_people_by_age_band__a15_19__i40k_60k"][
            "metadata"
        ]["criticality"]
        == "diagnostic"
    )
    assert "treasury_sole_parent_support_expenditure" not in by_name
    assert (
        rows_by_name["treasury_sole_parent_support_expenditure"]["metadata"][
            "activation_status"
        ]
        == "parked_fiscal_year_indexation_vs_snapshot_rate_ceiling"
    )
    assert (
        rows_by_name["treasury_sole_parent_support_expenditure"]["metadata"][
            "criticality"
        ]
        == "diagnostic"
    )
    for ta_code in ("055", "056", "057"):
        nzs_ta = f"msd_nz_super_recipients__ta{ta_code}"
        assert nzs_ta not in by_name
        assert (
            rows_by_name[nzs_ta]["metadata"]["activation_status"]
            == "parked_vintage_gap_nzs2026_exceeds_erp2025_65plus"
        )
        assert rows_by_name[nzs_ta]["metadata"]["criticality"] == "diagnostic"
    hh_size_parked = [
        row
        for row in document["target_references"]
        if row["metadata"]["activation_status"]
        == "parked_census_private_dwelling_vs_erp_scope_gap"
    ]
    assert len(hh_size_parked) == 84
    assert all(row["name"] not in by_name for row in hh_size_parked)
    assert all(row["metadata"]["criticality"] == "diagnostic" for row in hh_size_parked)

    # 1. 3 active WFF FY2026/27 Vote Revenue Main Estimates paid dollar targets,
    #    plus MFTC ($8.4M) verified parked/diagnostic.
    expected_wff = {
        "treasury_family_tax_credit_expenditure": (
            2_585_000_000,
            "family_tax_credit_paid",
        ),
        "treasury_in_work_tax_credit_expenditure": (
            844_000_000,
            "in_work_tax_credit_paid",
        ),
        "treasury_best_start_tax_credit_expenditure": (
            286_000_000,
            "best_start_tax_credit_paid",
        ),
    }
    for name, (expected_value, expected_measure) in expected_wff.items():
        spec = by_name[name]
        assert spec.entity == "family"
        assert spec.family == "working_for_families"
        assert spec.measure == expected_measure
        assert spec.value == expected_value
    assert "treasury_minimum_family_tax_credit_expenditure" not in by_name
    mftc_diag = [
        row
        for row in document["target_references"]
        if row["name"] == "treasury_minimum_family_tax_credit_expenditure"
    ]
    mftc_reg = compile_ledger_target_references(
        artifact.facts, _parsed(_diagnostic_rows(mftc_diag)), country="nz"
    )
    assert mftc_reg.specs[0].value == 8_400_000

    # 2. 66 mainland Territorial Authority population targets.
    ta_pop = [
        spec
        for spec in registry.specs
        if spec.name.startswith("stats_nz_population_by_territorial_authority__ta")
    ]
    assert len(ta_pop) == 66
    assert all(
        spec.name != "stats_nz_population_by_territorial_authority__ta067"
        for spec in ta_pop
    )
    assert math.fsum(spec.value for spec in ta_pop) == 5_323_810

    # 3. 48 Regional Council x Benefit Type reconciled to exact national working-age totals.
    expected_program_totals = {
        "jobseeker_support": 218_481,
        "sole_parent_support": 81_255,
        "supported_living_payment": 109_500,
    }
    reg_type_all = []
    for program, expected_total in expected_program_totals.items():
        sub = [
            spec
            for spec in registry.specs
            if spec.name.startswith(f"msd_{program}_recipients__r")
        ]
        assert len(sub) == 16
        assert math.fsum(spec.value for spec in sub) == pytest.approx(
            expected_total, rel=1e-12
        )
        reg_type_all.extend(sub)
    assert len(reg_type_all) == 48
    assert math.fsum(spec.value for spec in reg_type_all) == pytest.approx(
        409_236, rel=1e-12
    )

    # 4. 32 Regional Council x Gender and 64 Regional Council x Age close
    #    exactly per region to that region's modeled 3-benefit total (sum 405,351).
    reg_sex = [
        spec
        for spec in registry.specs
        if spec.name.startswith("msd_main_benefit_recipients__r")
        and "__sex_" in spec.name
    ]
    reg_age = [
        spec
        for spec in registry.specs
        if spec.name.startswith("msd_main_benefit_recipients__r")
        and "__age_" in spec.name
    ]
    assert len(reg_sex) == 32
    assert len(reg_age) == 64
    for region in REGIONS:
        sex_sum = math.fsum(
            by_name[f"msd_main_benefit_recipients__r{region}__sex_{sex}"].value
            for sex in ("female", "male")
        )
        age_sum = math.fsum(
            by_name[f"msd_main_benefit_recipients__r{region}__age_{code}"].value
            for code in ("18_24", "25_39", "40_54", "55_64")
        )
        assert sex_sum == pytest.approx(age_sum, rel=1e-12)
    assert math.fsum(spec.value for spec in reg_sex) == pytest.approx(
        405_351, rel=1e-12
    )
    assert math.fsum(spec.value for spec in reg_age) == pytest.approx(
        405_351, rel=1e-12
    )

    # 5. 66 mainland TA targets are exact per-TA sums of JS + SPS + SLP (406,557).
    ta_mb = [
        spec
        for spec in registry.specs
        if spec.name.startswith("msd_main_benefit_recipients__ta")
    ]
    assert len(ta_mb) == 66
    ta_raw = [
        row
        for row in active_rows
        if row["name"].startswith("msd_main_benefit_recipients__ta")
    ]
    assert all(
        row["value_operation"] == "sum" and row["expected_member_count"] == 3
        for row in ta_raw
    )
    for group in (reg_sex, reg_age, ta_mb):
        assert all(spec.measure == "receives_any_main_benefit" for spec in group)
    assert math.fsum(spec.value for spec in ta_mb) == 406_557


def test_nz_active_targets_pass_schema9_hierarchy_catalog_without_conflicts(artifact):
    """Schema-9 diagnostics cataloging refuses any family mixing providers or
    conflicting hierarchy labels across all 612 active NZ calibration targets.
    """
    document = compose.transport_resource(
        compose.load_transport_spec("nz"), "target_references"
    )
    active_rows = [
        row
        for row in document["target_references"]
        if row["metadata"]["activation_status"] == "active"
    ]
    registry = compile_ledger_target_references(
        artifact.facts, _parsed(active_rows), country="nz"
    )
    targets = tuple(spec.to_target() for spec in registry.specs)
    names = tuple(f"{spec.name}@{spec.period}" for spec in registry.specs)
    target_vector = np.array([spec.value for spec in registry.specs], dtype=float)
    weights = np.ones(1, dtype=float)
    problem = CalibrationProblem(
        matrix=sparse.csr_array(np.ones((len(targets), 1), dtype=float)),
        target_vector=target_vector,
        names=names,
        initial_weights=Weights(weights, WeightKind.DESIGN),
        weight_entity="household",
        targets=targets,
    )
    diagnostics = tuple(
        TargetDiagnostic(
            name=name,
            target=float(value),
            initial_estimate=float(value),
            final_estimate=float(value),
            relative_error=0.0,
            within_tolerance=True,
        )
        for name, value in zip(names, target_vector, strict=True)
    )
    result = CalibrationResult(
        frame=None,
        weight_entity="household",
        weights=weights,
        initial_weights=weights,
        diagnostics=diagnostics,
        loss_trajectory=np.array([0.0], dtype=float),
        skipped=(),
        problem=problem,
        l0_lambda=0.0,
        n_nonzero=1,
        closing_loss=0.0,
        target_loss_weights=np.ones(len(targets), dtype=float),
        target_loss_scales=default_target_loss_scales(target_vector),
        target_loss_cap=10.0,
        options={"method": "adam", "epochs": 1, "matrix_format": "sparse_csr"},
    )
    payload = diagnostics_payload(result, target_registry=registry)
    model = catalog_calibration_diagnostics(
        CalibrationDiagnosticsV8.model_validate(payload),
        label_choices=hierarchy_label_choices("nz"),
    )
    assert model.schema_version == 9
    assert len(model.targets) == 612
    categories = {cat.id: cat for cat in model.hierarchy_catalogs.categories}
    assert len(categories) == 12
    assert categories["accommodation_supplement"].provider_id == "msd"
    assert categories["benefit_expenditure"].provider_id == "treasury"


def test_wff_counts_and_winter_energy_payment_match_the_pinned_feed(artifact):
    # Resolve FTC aging and the family-income measurement before compiling.
    document = compose.transport_resource(
        compose.load_transport_spec("nz"), "target_references"
    )
    references = document["target_references"]
    rows = [row for row in references if row["family"] == "working_for_families"]
    (wep,) = [
        row
        for row in references
        if row["name"] == "treasury_winter_energy_payment_expenditure"
    ]
    assert wep["measure"] == "winter_energy_payment_amount_per_winter_period"
    assert wep["assertion_policy"] == "allow_source_projection"
    assert "Veteran's Pension" in wep["notes"]
    assert "1–2%" in wep["notes"]
    # Audit the parked claims against Chronicle without adding them to the fit.
    registry = compile_ledger_target_references(
        artifact.facts, _parsed([wep, *_diagnostic_rows(rows)]), country="nz"
    )
    values = {spec.name: spec.value for spec in registry.specs}
    assert values[wep["name"]] == 594_514_000
    assert values["ird_wff_supported_children"] == 656_500
    assert [
        values[f"ird_{credit}_recipient_families"]
        for credit in ("ftc", "iwtc", "bstc", "mftc", "wff")
    ] == [252_500, 150_500, 137_200, 2_600, 328_400]
    assert [
        values[f"ird_wff_recipient_families__children_{count}"]
        for count in ("1", "2", "3", "4", "5_plus")
    ] == [136_600, 107_800, 50_900, 20_700, 11_600]
    assert [
        values[f"ird_wff_recipient_families_by_family_income_band__b{i:02d}"]
        for i in range(1, 9)
    ] == [81_300, 58_490, 43_570, 38_970, 28_410, 25_120, 19_230, 29_970]
    assert [
        values[f"ird_ftc_recipient_families_by_family_income_band__b{i:02d}"]
        for i in range(1, 9)
    ] == [80_780, 58_020, 43_040, 33_210, 19_690, 10_090, 4_120, 1_020]


def test_b1_uses_64_regional_age_leaves_and_66_mainland_ta_totals():
    rows = [row for row in _rows() if row["family"] == "demography"]
    assert len(rows) == 130
    regional = [
        row
        for row in rows
        if row["metadata"]["contract_target_id"] == "stats_nz_population_by_age_region"
    ]
    ta_rows = [
        row
        for row in rows
        if row["metadata"]["contract_target_id"]
        == "stats_nz_population_by_territorial_authority"
    ]
    assert len(regional) == 64
    assert len(ta_rows) == 66
    pairs = set()
    for row in regional:
        selector = row["ledger_selector"]
        region = selector["geography_id"]
        band = selector["dimension_values"]["person.age_band"]
        pairs.add((region, band))
        assert selector["dimensions"] == ["person.age_band"]
        assert selector["period_value"] == 2025
        assert (
            selector["record_set_id"]
            == f"stats_nz.cy2025.subnational_population.age_{band}"
        )
        assert row["filter"] == f"population_region_{region}_age_{band}_indicator"
        assert "sex" not in row["name"] + row["filter"]
    assert pairs == {
        (region, band)
        for region in REGIONS
        for band in ("0_14", "15_39", "40_64", "65_plus")
    }
    for row in ta_rows:
        selector = row["ledger_selector"]
        ta_code = selector["geography_id"].removeprefix("nz-ta-")
        assert ta_code != "067"
        assert selector["geography_level"] == "local_authority"
        assert selector["geography_vintage"] == "ta_2025"
        assert selector["dimensions"] == []
        assert selector["period_value"] == 2025
        assert row["filter"] == f"ta_{ta_code}_indicator"


def test_residual_profiles_have_exact_recipient_rosters_and_preserve_other_targets():
    raw = _rows()
    assert len([row for row in raw if "households_by_size" in row["name"]]) == 156
    for profile in ("mar", "small_households"):
        effective = _effective_rows(profile)
        assert (
            sum(row["metadata"]["activation_status"] == "active" for row in effective)
            == 511
        )
        assert {
            row["ledger_selector"]["geography_id"]
            for row in effective
            if "households_by_size" in row["name"]
        } == {*REGIONS, "99", "NZ"}
        for before, after in zip(raw, effective, strict=True):
            if before["metadata"].get("required_measurement_binding"):
                assert (
                    after["metadata"]["activation_status"] == "requires_prerequisites"
                )
                continue
            if "families_by_type" in before["name"]:
                assert after["ledger_selector"] == before["ledger_selector"]
                assert after["value_operation"] == "allocated_residual_by_ratio"
                if before["ledger_selector"]["geography_id"] == "99":
                    assert (
                        after["metadata"]["activation_status"]
                        == "requires_region_99_release_evidence"
                    )
                    assert "G8-w4" in after["metadata"]["parking_reason"]
                else:
                    assert after["metadata"]["activation_status"] == "active"
                continue
            status = before["metadata"]["activation_status"]
            if status not in {
                "requires_reference_profile_resolution",
                "requires_household_structure_release_evidence",
                "requires_region_99_release_evidence",
                "parked_census_private_dwelling_vs_erp_scope_gap",
            }:
                assert before == after
                continue
            assert before["ledger_selector"] == after["ledger_selector"]
            assert after["metadata"]["activation_status"] == (
                "active"
                if status == "requires_reference_profile_resolution"
                else status
            )
            assert after["value_operation"] == "allocated_residual_by_ratio"
            operands = {operand["role"]: operand for operand in after["value_operands"]}
            partition = operands["partition"]
            size = "households_by_size" in after["name"]
            expected_codes = list(range(1, 9 if size else 4))
            member_selectors = partition["member_selectors"]
            dimension = (
                "nz_census_2023.household_size_source_label"
                if size
                else "nz_census_2023.household_tenure_source_label"
            )
            assert [
                selector["dimension_values"][dimension] for selector in member_selectors
            ] == expected_codes
            recipients = [
                selector["dimension_values"][dimension]
                for selector in member_selectors
                if selector["aggregate_fact_key"] in partition["allocation_member_keys"]
            ]
            assert recipients == (
                [1, 2] if size and profile == "small_households" else expected_codes
            )
            assert (
                operands["total"]["geography_id"]
                == after["ledger_selector"]["geography_id"]
            )
            assert operands["total"]["dimensions"] == []
            if after["ledger_selector"]["geography_id"] == "99":
                assert (
                    after["metadata"]["growth_geography_proxy"]
                    == "national-growth proxy"
                )
                assert "national-growth proxy" in after["hierarchy"]["target_label"]
            assert after["metadata"]["allocation_ruling"] == "d1886"
            assert after["metadata"]["census_residual_allocation"] == profile
            assert profile in after["hierarchy"]["target_label"]


@pytest.mark.parametrize("profile", ["mar", "small_households"])
def test_full_nz_resource_resolves_directly_to_the_strict_compiler_document(profile):
    raw = _document("target_references.json")
    assert {
        "reference_set",
        "description",
        "allowed_value_operations",
        "target_profile",
    } <= set(raw)
    effective, intervals, receipt = resolve_reference_profiles(
        raw,
        _document("reference_profiles.json"),
        {"census_residual_allocation": profile, "aging_index": "central"},
        _document("reference_intervals.json"),
        factor_context=_document("reference_aging.json"),
    )
    assert receipt["base_intervals_sha256"] == reference_document_sha256(
        _document("reference_intervals.json")
    )
    # Taxable income and wages scale. The three native tables stay unscaled.
    assert ["scaling" in table for table in intervals["tables"]] == [
        False,
        False,
        False,
        True,
        True,
    ]
    assert set(effective) == set(raw) & REFERENCE_DOCUMENT_KEYS
    references = parse_reference_document(effective, country="nz")
    assert len(references) == 823
    active = [
        row for row in references if row.metadata["activation_status"] == "active"
    ]
    parked = [
        row for row in references if row.metadata["activation_status"] != "active"
    ]
    assert len(active) == 511
    assert len(parked) == 312
    assert receipt["base_references_sha256"] == reference_document_sha256(raw)
    assert receipt["effective_references_sha256"] == reference_document_sha256(
        effective
    )
    assert receipt["base_references_sha256"] != receipt["effective_references_sha256"]
    assert (
        validate_reference_resolution(
            effective,
            receipt,
            references_sha256=reference_document_sha256(effective),
            interval_document=intervals,
        )
        == receipt
    )
    for reference in parked:
        with pytest.raises(ValueError, match="non-executable placeholder"):
            compile_ledger_target_references([], [reference], country="nz")


def test_raw_tenure_and_size_cannot_bypass_profile_resolution():
    references = _parsed(
        [
            row
            for row in _rows()
            if "households_by_size" in row["name"] or row["family"] == "housing_tenure"
        ]
    )
    assert len(references) == 190
    for reference in references:
        with pytest.raises(ValueError, match="non-executable placeholder"):
            compile_ledger_target_references([], [reference], country="nz")


def test_raw_tenure_refuses_even_when_all_real_operands_are_present(artifact):
    rows = [row for row in _rows() if row["family"] == "housing_tenure"]
    assert len(rows) == 34
    for reference in _parsed(rows):
        with pytest.raises(ValueError, match="non-executable placeholder"):
            compile_ledger_target_references(artifact.facts, [reference], country="nz")


def test_v4_changes_only_the_residual_knob_and_prior_variants_keep_their_meaning():
    document = _document("scenarios.json")
    assert document["central_knobs"]["census_residual_allocation"] == "mar"
    assert document["knob_domains"]["census_residual_allocation"] == [
        "mar",
        "small_households",
    ]
    rows = {row["id"]: row for row in document["scenarios"]}
    assert rows["V1"]["knobs"] == {"aging_index": "low"}
    assert rows["V2"]["knobs"] == {"aging_index": "high"}
    assert rows["V3"]["knobs"] == {"beneficiary_assignment": "variant"}
    assert rows["V4"]["knobs"] == {"census_residual_allocation": "small_households"}
    assert rows["V4"]["tier"] == "calibration"
    for scenario in rows.values():
        knobs = {**document["central_knobs"], **scenario["knobs"]}
        assert knobs["census_residual_allocation"] == (
            "small_households" if scenario["id"] == "V4" else "mar"
        )
        assert knobs["aging_index"] == {"V1": "low", "V2": "high"}.get(
            scenario["id"], "central"
        )


_BANDS = tuple(f"b{index:02d}" for index in range(1, 13))
_COARSE_COUNTS = [f"ird_taxable_income_standin_people_by_band__{b}" for b in _BANDS]
_COARSE_MONEY = [f"ird_taxable_income_standin_total_by_band__{b}" for b in _BANDS]
_COARSE_TAX = [f"ird_tax_on_taxable_income_standin_by_band__{b}" for b in _BANDS]


@pytest.mark.parametrize("profile", ["low", "central", "high"])
def test_ageing_profiles_scale_the_24_coarse_rows_and_keep_them_parked(profile):
    """F: the aging_index transforms name the 12 coarse income pairs, the coarse
    table, and the 12 coarse income tax rows.

    R2C-17: each summed count row keeps sum with no operands; each identity
    amount/tax row becomes one weighted operand over its pinned member list.
    """
    profiles = _document("reference_profiles.json")
    (
        transformation,
        tax_transformation,
        age_income_transformation,
        wage_transformation,
    ) = profiles["dimensions"]["aging_index"]["profiles"][profile]["transformations"]
    assert transformation["count_reference_names"] == _COARSE_COUNTS
    assert transformation["reference_names"] == _COARSE_MONEY
    assert transformation["interval_table_ids"] == ["ird_taxable_income_standin_ty2024"]
    assert transformation["factor_id"] == f"ird_ty2024_to_ty2027_{profile}"
    assert transformation["required_measurement_binding"] == (
        "ird_taxable_income_ty2027_v1"
    )
    assert tax_transformation["operation"] == "scale_money"
    assert tax_transformation["reference_names"] == _COARSE_TAX
    assert tax_transformation["factor_id"] == f"ird_ty2024_to_ty2027_{profile}"
    assert tax_transformation["required_measurement_binding"] == (
        "ird_taxable_income_ty2027_v1"
    )
    assert age_income_transformation["operation"] == "bind_measurement_counts"
    assert len(age_income_transformation["reference_names"]) == 37
    assert age_income_transformation["factor_id"] == f"ird_ty2024_to_ty2027_{profile}"
    assert age_income_transformation["required_measurement_binding"] == (
        "ird_taxable_income_ty2027_v1"
    )
    assert wage_transformation["operation"] == "scale_money_and_intervals"
    assert wage_transformation["interval_table_ids"] == [
        "ird_wage_salary_standin_ty2026"
    ]
    assert wage_transformation["factor_id"] == f"p1_ty2026_to_ty2027_{profile}"
    assert wage_transformation["required_measurement_binding"] == (
        "ird_wage_salary_ty2027_v1"
    )
    base = _document("target_references.json")
    effective, intervals, receipt = resolve_reference_profiles(
        base,
        profiles,
        {"census_residual_allocation": "mar", "aging_index": profile},
        _document("reference_intervals.json"),
        factor_context=_document("reference_aging.json"),
    )
    scaled_by_id = {
        table["id"]: table for table in intervals["tables"] if "scaling" in table
    }
    assert set(scaled_by_id) == {
        "ird_taxable_income_standin_ty2024",
        "ird_wage_salary_standin_ty2026",
    }
    assert (
        scaled_by_id["ird_taxable_income_standin_ty2024"]["scaling"]["factor_id"]
        == f"ird_ty2024_to_ty2027_{profile}"
    )
    assert (
        scaled_by_id["ird_wage_salary_standin_ty2026"]["scaling"]["factor_id"]
        == f"p1_ty2026_to_ty2027_{profile}"
    )
    before = {row["name"]: row for row in base["target_references"]}
    after = {row["name"]: row for row in effective["target_references"]}
    factor = {"low": 1.117460, "central": 1.118491, "high": 1.119519}[profile]
    for count_name, money_name, tax_name in zip(
        _COARSE_COUNTS, _COARSE_MONEY, _COARSE_TAX, strict=True
    ):
        assert after[tax_name]["measure"] == "individual_income_tax_after_ietc"
        for field in ("ledger_selector", "measure", "filter", "period"):
            assert after[count_name][field] == before[count_name][field]
        assert after[count_name]["value_operation"] == "sum"
        assert "value_operands" not in after[count_name]
        for scaled_name in (money_name, tax_name):
            assert after[scaled_name]["value_operation"] == "linear_combination"
            assert after[scaled_name]["value_operands"] == [
                {
                    "dimension_values": before[scaled_name]["ledger_selector"][
                        "dimension_values"
                    ],
                    "expected_member_count": before[scaled_name][
                        "expected_member_count"
                    ],
                    "weight": factor,
                }
            ]
        for name in (count_name, money_name, tax_name):
            metadata = after[name]["metadata"]
            assert metadata["activation_status"] == "requires_prerequisites"
            assert json.loads(metadata["reference_prerequisites_remaining"]) == [
                "measurement:ird_taxable_income_ty2027_v1"
            ]
    assert receipt["selection"]["aging_index"] == profile


def test_the_central_first_coarse_cut_is_4473964_cents():
    effective, intervals, _ = resolve_reference_profiles(
        _document("target_references.json"),
        _document("reference_profiles.json"),
        {"census_residual_allocation": "mar", "aging_index": "central"},
        _document("reference_intervals.json"),
        factor_context=_document("reference_aging.json"),
    )
    (scaled,) = [
        table
        for table in intervals["tables"]
        if table["id"] == "ird_taxable_income_standin_ty2024"
    ]
    assert scaled["first_lower_cut_cents"] == {
        "numerator": 4_473_964,
        "denominator": 1,
    }
    assert scaled["source_first_lower_cut_cents"] == 4_000_000


def test_coarse_amounts_equal_the_aged_sum_of_their_native_rows(artifact, facts_by_key):
    """Differential: each aged coarse row equals the sum of its native rows' aged values.

    The coarse rows compile through A's summed path; the native rows are the
    474 diagnostic selectors, aged one by one with the same central factor.
    """
    rows = [row for row in _effective_rows() if row["family"] == "income"]
    assert [row["name"] for row in rows] == [
        name
        for pair in zip(_COARSE_COUNTS, _COARSE_MONEY, strict=True)
        for name in pair
    ]
    # Activation is supplied to these copies only; the committed rows stay parked.
    executable = copy.deepcopy(rows)
    for row in executable:
        row["metadata"]["activation_status"] = "active"
    registry = compile_ledger_target_references(
        artifact.facts, _parsed(executable), country="nz"
    )
    assert len(registry.specs) == 24
    native = {
        row["name"]: row
        for row in _document("income_diagnostic_references.json")[
            "diagnostic_references"
        ]
    }
    for row, target in zip(rows, registry.specs, strict=True):
        members = row["metadata"]["native_rows"].split(",")
        prefix = (
            "ird_taxable_income_people_by_band"
            if row["metadata"]["reference_value_kind"] == "count"
            else "ird_taxable_income_total_by_band"
        )
        values = [
            facts_by_key[
                native[f"{prefix}__{member}"]["ledger_selector"]["aggregate_fact_key"]
            ]["value"]
            for member in members
        ]
        if row["metadata"]["reference_value_kind"] == "count":
            assert target.value == pytest.approx(math.fsum(values), rel=1e-15)
        else:
            aged = math.fsum(value * 1.118491 for value in values)
            assert target.value == pytest.approx(aged, rel=1e-12)


@pytest.mark.parametrize("profile", ["mar", "small_households"])
def test_inventory_asserts_exact_regional_residual_table(profile):
    receipts = [
        row
        for row in _document("reference_inventory.json")["regional_profile_allocations"]
        if row["profile"] == profile
    ]
    actual = {}
    for region in (*REGIONS, "99"):
        size = next(
            row
            for row in receipts
            if row["geography_id"] == region and row["table"] == "household_size"
        )
        tenure = next(
            row
            for row in receipts
            if row["geography_id"] == region and row["table"] == "tenure"
        )
        actual[region] = (
            region,
            size["published_total"],
            size["raw_leaf_sum"],
            size["computed_residual"],
            tenure["raw_leaf_sum"],
            tenure["computed_residual"],
        )
        assert size["published_total"] == tenure["published_total"]
        for receipt in (size, tenure):
            assert math.isclose(
                receipt["allocated_closure"],
                receipt["published_total"],
                rel_tol=1e-12,
                abs_tol=1e-7,
            )
            assert math.isclose(
                receipt["final_closure"],
                receipt["published_total"] * receipt["growth_ratio"],
                rel_tol=1e-12,
                abs_tol=1e-7,
            )
            assert receipt["growth_applications"] == 1
            assert receipt["total_selector"]["geography_id"] == region
    assert list(actual.values()) == RESIDUALS
    assert math.fsum(row[3] for row in actual.values()) == 61713
    assert math.fsum(row[5] for row in actual.values()) == 429


def test_sensitivity_removes_mar_additions_from_sizes_three_to_eight():
    receipts = _document("reference_inventory.json")["regional_profile_allocations"]
    for region in (*REGIONS, "99"):
        size_rows = {
            row["profile"]: row
            for row in receipts
            if row["geography_id"] == region and row["table"] == "household_size"
        }
        mar, small = size_rows["mar"], size_rows["small_households"]
        assert math.fsum(small["allocated_counts"]) == pytest.approx(
            math.fsum(mar["allocated_counts"]), rel=1e-12, abs=1e-7
        )
        for index in range(2, 8):
            stated = small["allocated_counts"][index]
            mar_increment = mar["computed_residual"] * stated / mar["raw_leaf_sum"]
            assert mar["allocated_counts"][index] - small["allocated_counts"][
                index
            ] == pytest.approx(mar_increment, rel=1e-12, abs=1e-7)
        tenure_rows = [
            row
            for row in receipts
            if row["geography_id"] == region and row["table"] == "tenure"
        ]
        assert tenure_rows[0]["allocated_counts"] == tenure_rows[1]["allocated_counts"]


@pytest.mark.parametrize("profile", ["mar", "small_households"])
def test_real_artifact_regional_closure_shares_and_sensitivity(
    artifact, facts_by_key, profile
):
    rows = [
        row
        for row in _effective_rows(profile)
        if "households_by_size" in row["name"] or row["family"] == "housing_tenure"
    ]
    registry = compile_ledger_target_references(
        artifact.facts, _parsed(_diagnostic_rows(rows)), country="nz"
    )
    actual = {}
    for row, target in zip(rows, registry.specs, strict=True):
        assert target.hierarchy.geography.id == row["ledger_selector"]["geography_id"]
        actual[row["name"]] = target.value
    for (
        region,
        total,
        size_sum,
        size_residual,
        tenure_sum,
        tenure_residual,
    ) in RESIDUALS:
        for table, expected_sum, residual in (
            ("household_size", size_sum, size_residual),
            ("tenure", tenure_sum, tenure_residual),
        ):
            selected = [
                row
                for row in rows
                if row["ledger_selector"]["geography_id"] == region
                and ("households_by_size" in row["name"]) == (table == "household_size")
                and not row["name"].endswith("__n5_plus")
            ]
            operands = {
                operand["role"]: operand for operand in selected[0]["value_operands"]
            }
            partition = operands["partition"]
            counts = [
                _matched(selector, facts_by_key)[0]["value"]
                for selector in partition["member_selectors"]
            ]
            source_total = _matched(
                {
                    key: value
                    for key, value in operands["total"].items()
                    if key != "role"
                },
                facts_by_key,
            )[0]["value"]
            assert source_total == total
            assert math.fsum(counts) == expected_sum
            assert source_total - math.fsum(counts) == residual
            num = _matched(
                {
                    key: value
                    for key, value in operands["numerator"].items()
                    if key != "role"
                },
                facts_by_key,
            )[0]["value"]
            den = _matched(
                {
                    key: value
                    for key, value in operands["denominator"].items()
                    if key != "role"
                },
                facts_by_key,
            )[0]["value"]
            ratio = num / den
            assert math.isclose(
                math.fsum(actual[row["name"]] for row in selected),
                total * ratio,
                rel_tol=1e-12,
                abs_tol=1e-7,
            )
            if table == "household_size":
                unbridged = [actual[row["name"]] / ratio for row in selected]
                for index, (stated, allocated) in enumerate(
                    zip(counts, unbridged, strict=True)
                ):
                    denominator = (
                        math.fsum(counts[:2])
                        if profile == "small_households"
                        else expected_sum
                    )
                    increment = (
                        residual * stated / denominator
                        if profile == "mar" or index < 2
                        else 0
                    )
                    assert allocated == pytest.approx(
                        stated + increment, rel=1e-12, abs=1e-7
                    )
                    if profile == "small_households" and index >= 2:
                        assert allocated == pytest.approx(stated, rel=1e-12, abs=1e-7)
                if profile == "mar":
                    for first in range(len(counts)):
                        for second in range(len(counts)):
                            assert unbridged[first] * counts[second] == pytest.approx(
                                unbridged[second] * counts[first], rel=1e-12, abs=1e-7
                            )
    assert math.fsum(
        value
        for name, value in actual.items()
        if "households_by_size_region" in name and not name.endswith("__n5_plus")
    ) == pytest.approx(1822217.4461861975, rel=1e-12, abs=1e-7)
    for region in REGIONS:
        assert actual[
            f"stats_nz_census_households_by_size_region__r{region}__n5_plus"
        ] == pytest.approx(
            math.fsum(
                actual[f"stats_nz_census_households_by_size_region__r{region}__n{k}"]
                for k in (5, 6, 7, 8)
            ),
            rel=1e-12,
            abs=1e-7,
        )


def test_grouped_tenure_family_multiplicities_and_parked_definitions():
    for row in _rows():
        selector = row["ledger_selector"]
        if row["family"] == "housing_tenure":
            code = selector["dimension_values"][
                "nz_census_2023.household_tenure_source_label"
            ]
            if row["name"].endswith("__owned"):
                assert code == [1, 3] and all(type(member) is int for member in code)
                assert row["value_operands"][0] == {
                    "role": "base",
                    "expected_member_count": 2,
                }
            else:
                assert type(code) is int and code == 2
            assert row["measure"] == "households"
            assert row["hierarchy"]["target_label"]
            assert row["value_operation"] == "rolled_forward_by_ratio"
            assert row["metadata"]["projection_from_june2025_to_model_period"] == "none"
        if "families_by_type" in row["name"]:
            assert row["entity"] == "household"
            assert row["measure"] in {
                "census_families_type_1",
                "census_families_type_2",
                "census_families_type_3",
            }
            assert row["filter"] == f"region_{selector['geography_id']}_indicator"
            assert row["metadata"]["activation_status"] == (
                "requires_region_99_release_evidence"
                if selector["geography_id"] == "99"
                else "requires_reference_profile_resolution"
            )
        if "households_by_size" in row["name"]:
            code = selector["dimension_values"][
                "nz_census_2023.household_size_source_label"
            ]
            geo = selector["geography_id"]
            if geo == "NZ" or (
                geo != "99"
                and (code == [5, 6, 7, 8] or (isinstance(code, int) and code <= 4))
            ):
                assert (
                    row["metadata"]["activation_status"]
                    == "parked_census_private_dwelling_vs_erp_scope_gap"
                )
                assert row["metadata"]["criticality"] == "diagnostic"
            else:
                assert "G8-w4" in row["metadata"]["parking_reason"]
                assert (
                    row["metadata"]["activation_status"]
                    == "requires_household_structure_release_evidence"
                )
        if row["family"] == "housing_tenure":
            assert row["metadata"]["activation_status"] == (
                "requires_region_99_release_evidence"
                if selector["geography_id"] == "99"
                else "requires_reference_profile_resolution"
            )
        if row["family"] == "income":
            assert row["metadata"]["activation_status"] == "requires_prerequisites"
            assert json.loads(row["metadata"]["reference_prerequisites"]) == [
                "reference_profile:aging_index",
                "measurement:ird_taxable_income_ty2027_v1",
            ]
            assert row["metadata"]["parking_reason"].startswith("G8-r2c:")


def test_receipt_snapshots_activate_thirteen_targets_and_keep_vp_unsupported():
    source_sets = []
    for filename in _RECEIPT_DOCUMENTS:
        rows = [
            row
            for row in _rows(filename)
            if row["ledger_selector"]["source_name"] == "msd"
        ]
        expected_count = 297 if filename == "target_references.json" else 14
        assert len(rows) == expected_count
        core_rows = [
            row
            for row in rows
            if row["metadata"]["contract_target_id"]
            in {
                "msd_main_benefit_recipients_by_program_age",
                "msd_nz_super_recipients",
                "msd_veterans_pension_recipients",
            }
        ]
        assert len(core_rows) == 14
        source_sets.append(
            {json.dumps(row["ledger_selector"], sort_keys=True) for row in core_rows}
        )
        pensions = [row for row in rows if row["family"] == "superannuation"]
        assert {row["measure"] for row in pensions} == {
            "receives_nz_super",
            "receives_veterans_pension",
        }
        assert {row["ledger_selector"]["source_measure_id"] for row in pensions} == {
            "nzs_recipients",
            "vp_recipients",
        }
        for row in rows:
            assert row["period"] == row["ledger_selector"]["period_value"] == "2026-06"
            assert "stock" in row["metadata"]["measurement_basis"]
            if row["family"] == "main_benefits":
                assert row["metadata"]["activation_status"] == "active"
                contract = row["metadata"]["contract_target_id"]
                if contract == "msd_main_benefit_recipients_by_program_age":
                    assert row["filter"].startswith("age_")
                    assert row["ledger_selector"]["dimension_values"][
                        "msd_main_benefit_type"
                    ] in {
                        "jobseeker_support",
                        "sole_parent_support",
                        "supported_living_payment",
                    }
                elif contract == "msd_main_benefit_recipients_by_program_region":
                    assert row["filter"].startswith("person_region_")
                    assert row["ledger_selector"]["dimension_values"][
                        "msd_main_benefit_type"
                    ] in {
                        "jobseeker_support",
                        "sole_parent_support",
                        "supported_living_payment",
                    }
                elif contract == "msd_main_benefit_recipients_by_ta":
                    assert row["measure"] == "receives_any_main_benefit"
                    assert row["value_operation"] == "sum"
                    assert row["expected_member_count"] == 3
                    assert row["ledger_selector"]["dimension_values"][
                        "msd_main_benefit_type"
                    ] == [
                        "jobseeker_support",
                        "sole_parent_support",
                        "supported_living_payment",
                    ]
                else:
                    assert row["measure"] == "receives_any_main_benefit"
                    assert (
                        row["ledger_selector"]["dimension_values"][
                            "msd_main_benefit_type"
                        ]
                        == "all_main_benefits"
                    )
            if row["measure"] == "receives_veterans_pension":
                assert (
                    row["metadata"]["activation_status"]
                    == "requires_unsupported_veterans_pension"
                )
                assert row.get("value_operation", "identity") == "identity"
                selector = row["ledger_selector"]
                assert selector["record_set_id"] == _MSD_PENSION_TOTAL_RECORD_SET
                assert selector["geography_level"] == "country"
                assert selector["geography_id"] == "NZ"
                assert selector["dimension_values"] == {
                    "msd_nzs_vp.benefit_type": "vp",
                    "msd_nzs_vp.recipient_total": "all",
                }
            elif row["name"] in {
                "msd_nz_super_recipients__ta055",
                "msd_nz_super_recipients__ta056",
                "msd_nz_super_recipients__ta057",
            }:
                assert (
                    row["metadata"]["activation_status"]
                    == "parked_vintage_gap_nzs2026_exceeds_erp2025_65plus"
                )
                assert row["metadata"]["criticality"] == "diagnostic"
            else:
                assert row["metadata"]["activation_status"] == "active"
    assert source_sets[0] == source_sets[1]
    wages = [
        row for row in _rows("precal_references.json") if row["family"] == "earnings"
    ]
    assert len(wages) == 235
    assert all(
        row["measure"] == "people"
        and row["entity"] == "person"
        and row.get("filter") is None
        for row in wages
    )
    # G8-r2c E activates P1 for transport.quantile_map@2 and drops its exemptions.
    assert all(row["metadata"]["activation_status"] == "active" for row in wages)
    assert all(
        row["metadata"]["quantile_producer"] == "transport.quantile_map@2"
        for row in wages
    )
    exempt = _document("reference_selection.json")["resources"]["precal_references"]
    assert not {row["name"] for row in exempt["exempt"]} & {
        row["name"] for row in wages
    }


def test_nz_super_references_declare_the_same_named_ta_proxy():
    calibration, precal = _nz_super_rows()
    assert calibration["ledger_selector"] == precal["ledger_selector"]
    selector = calibration["ledger_selector"]
    assert selector["record_set_id"] == _NZ_SUPER_TA_RECORD_SET
    assert selector["geography_level"] == "local_authority"
    assert selector["geography_vintage"] == "ta_2025"
    keys = selector["aggregate_fact_key"]
    geographies = selector["geography_id"]
    assert len(keys) == len(set(keys)) == 66
    assert len(geographies) == len(set(geographies)) == 66
    assert all(re.fullmatch(r"nz-ta-\d{3}", code) for code in geographies)
    assert "nz-ta-067" not in geographies
    for row in (calibration, precal):
        assert row["value_operation"] == "sum"
        assert row["expected_member_count"] == 66
        disclosure = row["notes"]
        assert row["metadata"]["measurement_basis"] == disclosure
        for detail in (
            "named-ta",
            "all-age proxy",
            "statistical_scope:nz-msd-ta-other-unknown",
            "72,081",
            "Chatham Islands, Area Outside Territorial Authorities, and Unknown Territorial Authority",
            "MSD's separate overseas note describes eligibility for NZ Super and "
            "Veteran's Pension and leaves Territorial Authority assignment unspecified",
            "974,001",
            "901,920",
            "901,923",
            "rounding",
            "Veteran's Pension remains parked",
        ):
            assert detail.lower() in disclosure.lower()


@pytest.fixture(scope="module")
def artifact():
    path = os.environ.get("NZ_CHRONICLE_ARTIFACT")
    if not path:
        pytest.skip("NZ_CHRONICLE_ARTIFACT is unset; public NZ feed audit unavailable")
    return load_ledger_consumer_artifact(
        Path(path), feed_pin=_document("chronicle_feed.json")
    )


@pytest.fixture(scope="module")
def facts_by_key(artifact):
    return {fact["aggregate_fact_key"]: fact for fact in artifact.facts}


def _matched(selector, facts_by_key):
    if (keys := selector.get("aggregate_fact_key")) is not None:
        if isinstance(keys, str):
            keys = (keys,)
        return [
            fact
            for key in keys
            if (fact := facts_by_key.get(key)) is not None
            and fact_matches_selector(fact, selector)
        ]
    return [
        fact
        for fact in facts_by_key.values()
        if fact.get("layout", {}).get("record_set_id") == selector.get("record_set_id")
        and fact_matches_selector(fact, selector)
    ]


def _synthetic_nz_super_ta_facts():
    calibration, _ = _nz_super_rows()
    selector = calibration["ledger_selector"]
    common = {
        "aggregation": {"method": "sum"},
        "dimensions": {"msd_nzs_vp.benefit_type": "nzs"},
        "dimension_labels": {"msd_nzs_vp.benefit_type": "Pension type"},
        "dimension_value_labels": {
            "msd_nzs_vp.benefit_type": {"nzs": "New Zealand Superannuation"}
        },
        "entity": {"name": "person"},
        "layout": {"record_set_id": _NZ_SUPER_TA_RECORD_SET},
        "observed_measure": {
            "source_name": "msd",
            "source_concept": "msd_nzs_vp.recipient_count",
            "source_measure_id": "nzs_recipients",
            "unit": "count",
        },
        "period": {"type": "month", "value": "2026-06"},
    }
    # Reuse the packaged pins with made-up counts totaling 901,923.
    named = [
        {
            **common,
            "aggregate_fact_key": key,
            "geography": {"level": "local_authority", "id": ta, "vintage": "ta_2025"},
            "label": f"Synthetic NZ Super recipients in {ta}",
            "value": 13_665,
        }
        for ta, key in zip(
            selector["geography_id"], selector["aggregate_fact_key"], strict=True
        )
    ]
    named[0]["value"] = 13_698
    return [
        *named,
        {
            **common,
            "aggregate_fact_key": "synthetic-other-unknown",
            "geography": {
                "level": "statistical_scope",
                "id": "nz-msd-ta-other-unknown",
                "vintage": "ta_2025",
            },
            "label": "Other/Unknown",
            "value": 72_081,
        },
    ]


@pytest.fixture(scope="module", params=["synthetic", "pinned_chronicle"])
def nz_super_ta_facts(request):
    if request.param == "synthetic":
        return _synthetic_nz_super_ta_facts()
    return [
        fact
        for fact in request.getfixturevalue("artifact").facts
        if fact.get("layout", {}).get("record_set_id") == _NZ_SUPER_TA_RECORD_SET
    ]


def test_nz_super_references_compile_the_same_exact_66_fact_sum(nz_super_ta_facts):
    named = [
        fact
        for fact in nz_super_ta_facts
        if fact["geography"]["level"] == "local_authority"
    ]
    (other_unknown,) = [
        fact
        for fact in nz_super_ta_facts
        if fact["geography"]["level"] == "statistical_scope"
    ]
    assert other_unknown["geography"]["id"] == "nz-msd-ta-other-unknown"
    assert other_unknown["value"] == 72_081
    assert len(named) == 66
    assert sum(fact["value"] for fact in named) == 901_923
    expected_keys = sorted(fact["aggregate_fact_key"] for fact in named)
    payload = json.dumps(expected_keys, separators=(",", ":"))
    expected_digest = hashlib.sha256(payload.encode()).hexdigest()
    for row in _nz_super_rows():
        assert not fact_matches_selector(other_unknown, row["ledger_selector"])
        (target,) = compile_ledger_target_references(
            nz_super_ta_facts, _parsed([row]), country="nz"
        ).specs
        assert target.value == 901_923
        assert target.hierarchy.geography.level == "country"
        assert target.hierarchy.geography.id == "NZ"
        assert target.hierarchy.geography.label == "New Zealand"
        assert target.metadata["ledger_member_fact_count"] == "66"
        assert json.loads(target.metadata["ledger_member_fact_keys"]) == expected_keys
        assert target.metadata["ledger_member_fact_digest"] == expected_digest


def test_nz_super_references_refuse_a_missing_member_or_wrong_count(nz_super_ta_facts):
    missing_one = [
        fact for fact in nz_super_ta_facts if fact["geography"]["id"] != "nz-ta-001"
    ]
    for row in _nz_super_rows():
        (reference,) = _parsed([row])
        with pytest.raises(ValueError, match="expected 66 members.*resolved 65"):
            compile_ledger_target_references(missing_one, [reference], country="nz")
        with pytest.raises(ValueError, match="expected 67 members.*resolved 66"):
            compile_ledger_target_references(
                nz_super_ta_facts,
                [replace(reference, expected_member_count=67)],
                country="nz",
            )


def test_nz_super_references_refuse_duplicate_tas_with_distinct_keys(nz_super_ta_facts):
    first, second, *_ = [
        fact
        for fact in nz_super_ta_facts
        if fact["geography"]["level"] == "local_authority"
    ]
    duplicate_ta = [
        {**fact, "geography": second["geography"]} if fact is first else fact
        for fact in nz_super_ta_facts
    ]
    for row in _nz_super_rows():
        (reference,) = _parsed([row])
        with pytest.raises(ValueError, match="Duplicate member geographies"):
            compile_ledger_target_references(duplicate_ta, [reference], country="nz")


def test_nz_super_proxy_is_selected_by_the_national_aggregate_gate(nz_super_ta_facts):
    calibration, _ = _nz_super_rows()
    registry = compile_ledger_target_references(
        nz_super_ta_facts, _parsed([calibration]), country="nz"
    )
    (target,) = registry.specs
    parameters = next(
        gate["parameters"]
        for gate in _document("checks.json")["checks"]
        if gate["id"] == "national_and_region_admin_aggregates"
    )
    assert "superannuation" in parameters["families"]
    assert "country" in parameters["geography_levels"]
    surface = SimpleNamespace(registry=registry, sha256="nz-super-surface")
    diagnostics = {
        "build": {"surface_sha256": surface.sha256},
        "targets": [
            {
                "target_name": target.name,
                "period": target.period,
                "final_estimate": 904_856,
            }
        ],
    }
    outcome = SHARED_BINDINGS["aggregate_admin"].evaluate(
        EvidenceContext(artifacts={SURFACE: surface, DIAGNOSTICS: diagnostics}),
        {
            **parameters,
            "families": ["superannuation"],
            "geography_levels": ["country"],
        },
    )
    assert outcome.passed
    assert outcome.details["anchors"] == [target.name]


def test_generation_reproduces_committed_resources_with_exact_feed_identity(artifact):
    generated = build_reference_documents(artifact)
    assert _document("reference_inventory.json")["feed_identity"] == _document(
        "chronicle_feed.json"
    )
    for filename, document in generated.items():
        assert document == _document(filename), filename
    assert artifact.fact_row_count == _document("chronicle_feed.json")["fact_row_count"]
    assert artifact.fact_schema_versions == ("chronicle.consumer_fact.v5",)


@pytest.mark.parametrize("existing_output", [False, True])
def test_reference_generation_uses_source_templates_independent_of_outputs(
    artifact, tmp_path, existing_output
):
    for filename in (
        "chronicle_feed.json",
        "family_reconciliation.json",
    ):
        (tmp_path / filename).write_text(json.dumps(_document(filename)))
    if existing_output:
        for filename in ("holdout_references.json", "precal_references.json"):
            (tmp_path / filename).write_text(
                json.dumps({"target_references": [{"name": "stale_output"}]})
            )
    generated = build_reference_documents(artifact, package_dir=tmp_path)
    for filename in ("holdout_references.json", "precal_references.json"):
        assert generated[filename] == _document(filename)


def test_h1_count_and_h2_historical_annual_dollars_pin_distinct_source_cells(artifact):
    assert _rows("holdout_references.json") == []
    rows = [
        row
        for row in _rows("entitlement_comparators.json")
        if row["metadata"]["activation_status"] == "active"
    ]
    assert [row["name"] for row in rows] == [
        "msd_accommodation_supplement_recipients_national",
        "msd_annual_report_accommodation_assistance_expenditure",
    ]
    h1, h2 = rows
    assert h1["measure"] == "accommodation_supplement_positive_payment_indicator"
    assert h1["metadata"]["indicator_input_column"] == (
        "accommodation_supplement_entitled_weekly_payment"
    )
    assert h1["metadata"]["indicator_operator"] == "positive"
    assert h1["metadata"]["indicator_threshold"] == "0"
    assert h1["metadata"]["annualisation_factor"] == "1"
    assert h1["ledger_selector"]["geography_level"] == "country"
    assert h1["ledger_selector"]["geography_id"] == "NZ"
    assert h1["period"] == "2026-06"
    assert h2["measure"] == "accommodation_supplement_entitled_weekly_payment"
    assert h2["metadata"]["annualisation_factor"] == "52"
    assert h2["ledger_selector"]["record_set_id"] == "msd.benefit_expenses.fy2024"
    assert h2["ledger_selector"]["dimension_values"] == {
        "benefit_expense_component": "Accommodation Assistance"
    }
    assert h2["period"] == 2024
    assert "Historical fiscal-year 2024/25" in h2["metadata"]["measurement_basis"]
    registry = compile_ledger_target_references(
        artifact.facts, _parsed(rows), country="nz"
    )
    assert [target.value for target in registry.specs] == [363309, 2232026000]


def test_create_mass_pins_one_unfiltered_national_june_2025_person_count(artifact):
    (row,) = _rows("mass_references.json")
    assert row["name"] == "stats_nz_national_erp_june_2025"
    assert row["entity"] == "person"
    assert row["measure"] == "people"
    assert "filter" not in row
    assert row["period"] == 2025
    assert row["ledger_selector"]["geography_id"] == "NZ"
    assert row["ledger_selector"]["record_set_id"] == (
        "stats_nz.cy2025.subnational_population.all_ages"
    )
    registry = compile_ledger_target_references(
        artifact.facts, _parsed([row]), country="nz"
    )
    assert [target.value for target in registry.specs] == [5324700]


def test_active_references_resolve_their_declared_member_counts(facts_by_key):
    for filename in ("target_references.json", "precal_references.json"):
        references = _parsed(
            [
                row
                for row in (
                    _effective_rows()
                    if filename == "target_references.json"
                    else _rows(filename)
                )
                if row["metadata"]["activation_status"] == "active"
            ]
        )
        needed = {}
        for ref in references:
            base = _matched(ref.ledger_selector, facts_by_key)
            if ref.value_operation == "sum":
                expected = ref.expected_member_count
            elif (
                ref.value_operands
                and ref.value_operands[0].get("role") == "base"
                and "expected_member_count" in ref.value_operands[0]
            ):
                expected = ref.value_operands[0]["expected_member_count"]
            else:
                expected = 1
            assert len(base) == expected, ref.name
            if ref.name.endswith("__owned"):
                codes = [
                    fact["dimensions"]["nz_census_2023.household_tenure_source_label"]
                    for fact in base
                ]
                assert sorted(codes) == [1, 3] and all(
                    type(code) is int for code in codes
                )
            members = list(base)
            for selector in reference_fact_selectors(ref):
                resolved = _matched(selector, facts_by_key)
                assert resolved, (ref.name, selector)
                members.extend(resolved)
            needed.update({fact["aggregate_fact_key"]: fact for fact in members})
        registry = compile_ledger_target_references(
            needed.values(), references, country="nz"
        )
        assert len(registry.specs) == len(references)
        for spec in registry.specs:
            assert spec.hierarchy.geography.id
            assert spec.hierarchy.target.label


@pytest.mark.parametrize(("region", "denominator", "numerator"), ERP)
def test_all_17_erp_ratios_match_the_reviewed_source_table(
    artifact, facts_by_key, region, denominator, numerator
):
    receipt = next(
        row
        for row in _document("reference_inventory.json")["erp_bridges"]
        if row["geography_id"] == region
    )
    assert receipt["denominator"] == denominator
    assert receipt["numerator"] == numerator
    assert receipt["ratio"] == numerator / denominator
    for role, year, value in (
        ("numerator", 2025, numerator),
        ("denominator", 2023, denominator),
    ):
        selector = receipt[f"{role}_selector"]
        assert selector["geography_id"] == region
        assert selector["period_value"] == year
        assert (
            selector["record_set_id"]
            == f"stats_nz.cy{year}.subnational_population.all_ages"
        )
        assert selector["dimensions"] == []
        (fact,) = _matched(selector, facts_by_key)
        assert fact["value"] == value


def test_scaled_tenure_values_are_fractional_exact_bridges_and_national_diagnostics_are_separate(
    artifact, facts_by_key
):
    rows = [row for row in _effective_rows() if row["family"] == "housing_tenure"]
    registry = compile_ledger_target_references(
        artifact.facts, _parsed(_diagnostic_rows(rows)), country="nz"
    )
    expected = []
    for row, spec in zip(rows, registry.specs, strict=True):
        base = math.fsum(
            fact["value"] for fact in _matched(row["ledger_selector"], facts_by_key)
        )
        operands = {operand["role"]: operand for operand in row["value_operands"]}
        num = _matched(
            {k: v for k, v in operands["numerator"].items() if k != "role"},
            facts_by_key,
        )[0]["value"]
        den = _matched(
            {k: v for k, v in operands["denominator"].items() if k != "role"},
            facts_by_key,
        )[0]["value"]
        total = _matched(
            {k: v for k, v in operands["total"].items() if k != "role"}, facts_by_key
        )[0]["value"]
        leaf_sum = math.fsum(
            _matched(selector, facts_by_key)[0]["value"]
            for selector in operands["partition"]["member_selectors"]
        )
        allocated = base + (total - leaf_sum) * base / leaf_sum
        assert spec.value == pytest.approx(allocated * (num / den), rel=1e-12, abs=1e-7)
        expected.append(allocated * (num / den))
    diagnostic = next(
        row
        for row in _document("reference_inventory.json")["national_bridge_diagnostics"]
        if row["table"] == "tenure"
    )
    assert math.fsum(spec.value for spec in registry.specs) == pytest.approx(
        math.fsum(expected), abs=1e-8
    )
    assert diagnostic["regional_published_total_sum_scaled"] == pytest.approx(
        math.fsum(expected), abs=1e-7
    )
    assert diagnostic["independently_scaled_published_national_total"] == 1780527 * (
        5324700 / 5200000
    )
    assert (
        diagnostic["regional_leaf_sum_scaled"]
        != diagnostic["independently_scaled_published_national_total"]
    )
    assert any(value != round(value) for value in expected)


def test_source_discrepancies_remain_unreconciled_and_no_totals_enter_the_fit(
    artifact, facts_by_key
):
    receipt = _document("reference_inventory.json")
    for row in receipt["source_discrepancies"]:
        (total,) = _matched(row["published_national_total_selector"], facts_by_key)
        leaves = [
            _matched(selector, facts_by_key)[0]
            for selector in row["national_leaf_selectors"]
        ]
        assert row["published_national_total"] == total["value"]
        assert row["published_national_leaf_sum"] == math.fsum(
            fact["value"] for fact in leaves
        )
        assert row["deficit"] == total["value"] - row["published_national_leaf_sum"]
    assert {
        row["table"]: row["deficit"] for row in receipt["source_discrepancies"]
    } == {"tenure": 426, "household_size": 61725, "family_type": 0}
    for row in _rows():
        assert "residual" not in row["name"].lower()
        if row["family"] in {"demography", "housing_tenure", "household_structure"}:
            if (
                row["metadata"]["contract_target_id"]
                == "stats_nz_population_by_territorial_authority"
            ):
                assert row["ledger_selector"]["geography_level"] == "local_authority"
            else:
                assert row["ledger_selector"]["dimensions"], row["name"]
    assert (
        _document("target_references.json")["target_profile"][
            "hierarchy_reconciliations"
        ]
        == []
    )


def test_published_regional_totals_and_national_totals_remain_independent_diagnostics(
    artifact, facts_by_key
):
    inventory = _document("reference_inventory.json")
    ratios = {row["geography_id"]: row["ratio"] for row in inventory["erp_bridges"]}
    for row in inventory["national_bridge_diagnostics"]:
        totals = [
            _matched(selector, facts_by_key)[0]
            for selector in row["regional_published_total_selectors"]
        ]
        assert len(totals) == 17
        scaled = [
            fact["value"]
            * ratios[
                "NZ" if fact["geography"]["id"] == "99" else fact["geography"]["id"]
            ]
            for fact in totals
        ]
        assert row["regional_published_total_sum_scaled"] == math.fsum(scaled)
        assert (
            row["regional_published_total_sum_scaled"]
            != row["independently_scaled_published_national_total"]
        )
        if row["table"] == "tenure":
            assert math.fsum(scaled) == pytest.approx(1822217.446186, abs=5e-7)
        elif row["table"] == "family_type":
            assert math.fsum(scaled) == pytest.approx(1325417.426784, abs=5e-7)


def test_region_99_is_a_separate_national_growth_proxy_and_ta_999_has_no_erp(artifact):
    rows = [
        row
        for row in _effective_rows()
        if row["family"] == "housing_tenure"
        and row["ledger_selector"]["geography_id"] == "99"
    ]
    assert len(rows) == 2
    registry = compile_ledger_target_references(
        artifact.facts, _parsed(_diagnostic_rows(rows)), country="nz"
    )
    for row, spec in zip(rows, registry.specs, strict=True):
        assert spec.hierarchy.geography.id == "99"
        assert row["metadata"]["bridge_status"] == "national-growth proxy"
        assert "national-growth proxy" in spec.hierarchy.target.label
        assert all(
            operand["geography_id"] == "NZ"
            for operand in row["value_operands"]
            if operand["role"] in {"numerator", "denominator"}
        )
    erp_facts = [
        fact
        for fact in artifact.facts
        if fact.get("observed_measure", {}).get("source_concept")
        == "stats_nz.estimated_resident_population"
    ]
    assert not any(fact["geography"]["id"] in {"99", "nz-ta-999"} for fact in erp_facts)
    support = [
        row
        for row in _rows("precal_references.json")
        if row["metadata"].get("precal_use") == "atomic_geography_support"
    ]
    assert len(support) == 67
    assert all(
        row["ledger_selector"]["geography_vintage"] == "ta_2025" for row in support
    )


@pytest.mark.parametrize(
    ("field", "altered"),
    [
        ("facts_sha256", "0" * 64),
        ("manifest_sha256", "0" * 64),
        ("fact_row_count", 12334),
        ("consumer_fact_schema_versions", ["wrong"]),
        ("consumer_fact_schema_sha256", "0" * 64),
        ("artifact_schema_version", "wrong"),
    ],
)
def test_changed_feed_identity_refuses_authoring_before_reference_compilation(
    artifact, field, altered, tmp_path
):
    pin = _document("chronicle_feed.json")
    pin[field] = altered
    (tmp_path / "chronicle_feed.json").write_text(json.dumps(pin))
    with pytest.raises(ChronicleFeedPinMismatchError):
        build_reference_documents(artifact, package_dir=tmp_path)


def test_wrong_source_pins_and_wrong_snapshot_refuse_even_with_matching_fact_key(
    artifact,
):
    spec = load_country_spec("nz")
    reference = spec.target_references[0]
    selector = {**reference.ledger_selector, "source_name": "wrong"}
    with pytest.raises(ValueError):
        compile_ledger_target_references(
            artifact.facts, [replace(reference, ledger_selector=selector)], country="nz"
        )
    receipt = next(row for row in _rows() if row["family"] == "main_benefits")
    receipt["ledger_selector"]["period_value"] = "2025-06"
    with pytest.raises(ValueError):
        compile_ledger_target_references(
            artifact.facts, _parsed([receipt]), country="nz"
        )


def test_wage_cuts_match_the_feed_labels_and_the_committed_table(artifact):
    """G8-r2c E: every wage cut is its pinned feed label's upper bound."""
    import re
    from decimal import Decimal

    from tools.generate_nz_target_references import WAGE_TABLE

    generated = build_reference_documents(artifact)["reference_intervals.json"]
    (table,) = [row for row in generated["tables"] if row["id"] == WAGE_TABLE]
    (committed,) = [
        row
        for row in _document("reference_intervals.json")["tables"]
        if row["id"] == WAGE_TABLE
    ]
    assert table == committed
    labels = {
        fact["layout"]["source_row_id"]: fact["dimensions"][
            "wage_salary_band_source_label"
        ]
        for fact in artifact.facts
        if fact.get("layout", {}).get("record_set_id")
        == "ird_wage_salary_distribution.ty2026.income_bands"
        and fact["layout"]["table_record_kind"] == "detail"
    }
    assert [band["id"] for band in table["bands"]] == [
        f"row_{row}" for row in range(7, 242)
    ]
    previous = 0
    for band in table["bands"]:
        label = " ".join(labels[band["id"]].split())
        assert band["source_label"] == labels[band["id"]]
        if band["upper_cent"] is None:
            assert label == "Over $1 million"
            assert previous == 100_000_000
            continue
        lower, upper = re.fullmatch(
            r"\$([\d,]+) - \$([\d,]+|1 million)", label
        ).groups()
        upper = 1_000_000 if upper == "1 million" else int(upper.replace(",", ""))
        assert band["upper_cent"] == upper * 100
        lower = Decimal(lower.replace(",", "")) * 100
        # Right closure: a label that repeats the previous upper endpoint
        # leaves that endpoint in the lower band; every other label starts $1 on.
        if band["id"] in {"row_27", "row_57", "row_87"}:
            assert lower == previous
        else:
            assert lower == previous + 100
        previous = band["upper_cent"]


def test_activated_wage_rows_compile_with_count_metadata_from_the_feed(artifact):
    """Each P1 row resolves to one unfiltered person count fact (the map's shares)."""
    wages = [
        row for row in _rows("precal_references.json") if row["family"] == "earnings"
    ]
    keys = {fact["aggregate_fact_key"]: fact for fact in artifact.facts}
    for row in wages:
        fact = keys[row["ledger_selector"]["aggregate_fact_key"]]
        assert fact["observed_measure"]["source_measure_id"] == "individuals"
        assert fact["value"] >= 0


_EXECUTABLE = (
    "target_references.json",
    "precal_references.json",
    "holdout_references.json",
    "entitlement_comparators.json",
    "mass_references.json",
)


def test_no_native_ird_taxable_row_sits_in_an_executable_document():
    """R2C-4: the 474 native rows live only in the non-executable diagnostic file."""
    native = {
        f"{contract}__row_{row}"
        for contract in (
            "ird_taxable_income_people_by_band",
            "ird_taxable_income_total_by_band",
        )
        for row in range(8, 245)
    }
    for filename in _EXECUTABLE:
        names = {row["name"] for row in _rows(filename)}
        assert not names & native, filename
        assert all(
            "ird_taxable_income_distribution.ty2024.income_bands"
            != row.get("ledger_selector", {}).get("record_set_id")
            or row["name"].startswith(
                (
                    "ird_taxable_income_standin_",
                    "ird_tax_on_taxable_income_standin_",
                )
            )
            for row in _rows(filename)
        ), filename
    diagnostic = _document("income_diagnostic_references.json")
    assert diagnostic["executable"] is False
    assert "target_references" not in diagnostic
    assert {row["name"] for row in diagnostic["diagnostic_references"]} == native
    selection = json.dumps(_document("reference_selection.json"))
    assert "ird_taxable_income_people_by_band__" not in selection
    assert "ird_taxable_income_total_by_band__" not in selection
    profiles = json.dumps(_document("reference_profiles.json"))
    assert "ird_taxable_income_people_by_band__" not in profiles


def test_the_24_coarse_rows_stay_parked_unexempt_without_a_producer():
    rows = [row for row in _rows() if row["family"] == "income"]
    assert len(rows) == 24
    exempt = {
        row["name"]
        for row in _document("reference_selection.json")["resources"][
            "target_references"
        ]["exempt"]
    }
    for row in rows:
        metadata = row["metadata"]
        assert metadata["activation_status"] == "requires_prerequisites"
        assert row["name"] not in exempt
        assert json.loads(metadata["reference_prerequisites"]) == [
            "reference_profile:aging_index",
            "measurement:ird_taxable_income_ty2027_v1",
        ]
        assert row["measure"] in {"people", "ird_taxable_income_proxy_nzd"}
        assert row["measure"] != "taxable_income_nzd"
        assert row["entity"] == "person"
        assert "aggregate_fact_key" not in row["ledger_selector"]
        (labels,) = row["ledger_selector"]["dimension_values"].values()
        assert row["expected_member_count"] == len(labels)
        if metadata["reference_value_kind"] == "count":
            assert row["value_operation"] == "sum"
            assert "value_operands" not in row
        else:
            assert "value_operation" not in row
    for reference in _parsed(rows):
        with pytest.raises(ValueError, match="non-executable placeholder"):
            compile_ledger_target_references([], [reference], country="nz")


def test_each_coarse_band_lists_exactly_its_native_rows_labels(artifact):
    """Feed audit (R2C-16): each coarse band's member labels are its native rows'."""
    labels = {
        (
            fact["observed_measure"]["source_measure_id"],
            fact["layout"]["source_row_id"],
        ): (fact["dimensions"]["taxable_income_band_source_label"])
        for fact in artifact.facts
        if fact.get("layout", {}).get("record_set_id")
        == "ird_taxable_income_distribution.ty2024.income_bands"
        and fact["layout"]["table_record_kind"] == "detail"
    }
    expected_rows = {
        "b01": (50, 59),
        "b02": (60, 69),
        "b03": (70, 79),
        "b04": (80, 89),
        "b05": (90, 109),
        "b06": (110, 134),
        "b07": (135, 159),
        "b08": (160, 209),
        "b09": (210, 229),
        "b10": (230, 233),
        "b11": (234, 243),
        "b12": (244, 244),
    }
    for row in (row for row in _rows() if row["family"] == "income"):
        band = row["name"].rsplit("__", 1)[1]
        low, high = expected_rows[band]
        members = [f"row_{n}" for n in range(low, high + 1)]
        assert row["metadata"]["native_rows"] == ",".join(members)
        measure = row["ledger_selector"]["source_measure_id"]
        assert row["ledger_selector"]["dimension_values"] == {
            "taxable_income_band_source_label": [
                labels[measure, member] for member in members
            ]
        }


# The native income rows whose label repeats the previous row's upper endpoint
# ($50,000, $80,000 and $300,000). Each opens a coarse band, and right closure
# leaves the shared endpoint in the band below.
_INCOME_SHARED_ENDPOINT_ROWS = {"row_60", "row_90", "row_230"}


def _label_cents(label):
    """The cents at each end of a "$a - $b" label."""
    lower, upper = re.fullmatch(
        r"\$([\d,]+) - \$([\d,]+)", " ".join(label.split())
    ).groups()
    return 100 * int(lower.replace(",", "")), 100 * int(upper.replace(",", ""))


def test_each_coarse_row_selects_its_native_rows_committed_labels():
    """R2C-16 without the feed: membership checked against committed rows.

    Each coarse row's label list equals, in order, the committed labels of the
    native rows its ``metadata.native_rows`` names, and its selector otherwise
    equals theirs. For each measure the 12 bands' native rows tile rows 50 to
    244 once, in order. The feed audit above checks the same labels against the
    feed, which CI doesn't load.

    Each finite band's first label starts $1 above the band's lower cut (at the
    cut, for the three pinned rows) and its last label ends at its
    ``upper_cent``, so no native row can move to a neighbouring band in both
    lists unnoticed. The open tail's one label is "Over $1,000,000".
    """
    native = {
        row["name"]: row
        for row in _document("income_diagnostic_references.json")[
            "diagnostic_references"
        ]
    }
    prefixes = {
        "count": "ird_taxable_income_people_by_band",
        "money": "ird_taxable_income_total_by_band",
    }
    tiled = {kind: [] for kind in prefixes}
    for row in (row for row in _rows() if row["family"] == "income"):
        kind = row["metadata"]["reference_value_kind"]
        members = row["metadata"]["native_rows"].split(",")
        tiled[kind] += members
        selector = dict(row["ledger_selector"])
        (labels,) = selector.pop("dimension_values").values()
        expected = []
        for member in members:
            member_selector = dict(
                native[f"{prefixes[kind]}__{member}"]["ledger_selector"]
            )
            del member_selector["aggregate_fact_key"]
            (label,) = member_selector.pop("dimension_values").values()
            assert selector == member_selector, (row["name"], member)
            expected.append(label)
        assert labels == expected, row["name"]
    for kind, members in tiled.items():
        assert members == [f"row_{n}" for n in range(50, 245)], kind
    (table,) = (
        table
        for table in _document("reference_intervals.json")["tables"]
        if table["id"] == "ird_taxable_income_standin_ty2024"
    )
    coarse = {row["name"]: row for row in _rows()}
    cut, shared = table["first_lower_cut_cents"], set()
    for band in table["bands"]:
        for name in (band["count_reference"], band["amount_reference"]):
            row = coarse[name]
            (labels,) = row["ledger_selector"]["dimension_values"].values()
            if band["upper_cent"] is None:
                assert [" ".join(label.split()) for label in labels] == [
                    "Over $1,000,000"
                ], name
                assert cut == 100_000_000, name
                continue
            lower, _ = _label_cents(labels[0])
            _, upper = _label_cents(labels[-1])
            if lower == cut:
                shared.add(row["metadata"]["native_rows"].split(",")[0])
            else:
                assert lower == cut + 100, name
            assert upper == band["upper_cent"], name
        cut = band["upper_cent"]
    assert shared == _INCOME_SHARED_ENDPOINT_ROWS

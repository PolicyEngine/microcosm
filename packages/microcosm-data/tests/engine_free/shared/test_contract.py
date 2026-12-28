"""The release contract: every published release looks the same, loudly.

These are behavioral tests against the failure modes already observed on the
Hub: a release with no build manifest at all (1abddeb), and two coexisting
release-manifest schemas (an unversioned early shape next to
``schema_version: 1``). A valid release passes silently; every broken release
fails with each violation named.
"""

import copy
import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from microcosm.data import (
    EVIDENCE_RELEASE_ID_SEGMENT,
    EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION,
    PUBLISHER_CLAIM_BASIS,
    RELEASE_MANIFEST_SCHEMA_VERSION,
    US_SOURCE_COVERAGE_DIAGNOSTICS_FILE,
    ReleaseContractError,
    contract,
    required_release_files,
    validate_evidence_release_dir,
    validate_release_dir,
)
from microcosm.data.contract import (
    US_FISCAL_STORED_INPUTS_STAGE,
    US_STORED_INPUTS_EVIDENCE_FILE,
    US_STORED_INPUTS_EVIDENCE_KEY,
    US_STORED_INPUTS_EVIDENCE_SCHEMA_VERSION,
    stored_input_evidence_manifest_block,
)
from microcosm.data.stored_inputs import register_sha256
from microcosm.diagnostics import (
    CalibrationDiagnosticsV8,
    catalog_calibration_diagnostics,
)
from test_support.microcosm_data.build_folders import (
    UK_NATIONAL_BUILD,
    to_build_folder_layout,
)
from test_support.microcosm_data.release_certification import (
    RELEASE_CERTIFICATION_KIND,
    US_EVIDENCE_FAILURE_OWNERS,
    write_release_certification,
    write_us_release_certification,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-data")

RELEASE_ID = "populace-us-2024-9f1260b-20260611"
UK_RELEASE_ID = "populace-uk-2023-dd68c73-4aa4b14-20260619T023711Z"
UK_EXACT_K_RELEASE_ID = "populace-uk-2023-frs-k535080"
UK_NATIONAL_RELEASE_ID = "microcosm-uk-2024-25-national"
#: The US repository's releases in the build-folder layout (microcosm#1570).
US_NATIONAL_RELEASE = "microcosm-us-2024-national"
US_LOCAL_RELEASE = "microcosm-us-2024-local"
US_RECEIPT_DONOR_RELEASE = "microcosm-us-2024-receipt-donor"
US_EVIDENCE_RELEASE = "microcosm-us-2024-evidence"
US_ANNUAL_RELEASE = "microcosm-us-2024-annual"
US_LOCAL_ANNUAL_RELEASE = "microcosm-us-2024-local-annual"
UK_RECORD_COUNT = 535_080
UK_TERMINAL_GATE_REPORT_FILE = "terminal_gates.json"
UK_INPUT_MASS_REFERENCE_BUILD = "uk-frs-calibration-attempt-20261107T020434Z-eeb6093e"
UK_INPUT_MASS_REFERENCE_LABEL = (
    f"microcosm-uk-2024-25-national@{UK_INPUT_MASS_REFERENCE_BUILD}"
)
UK_INPUT_MASS_REFERENCE_IDENTITY = {
    "filename": "microcosm_uk_2024_25.h5",
    "revision": UK_INPUT_MASS_REFERENCE_BUILD,
    "sha256": "9" * 64,
    "vintage": "2024_25",
}
UK_INPUT_MASS_ACTIVE_REFERENCE = "current_build"
UK_INPUT_MASS_REFERENCE_SCOPE_NOTE = (
    "The current build of the cut's own release line, as releases.json named "
    "it when the cut fetched its inputs (microcosm#1095): totals at each "
    "build's own solved weights, on the export surface."
)
# The committed per-reference register is empty since the enhanced-FRS
# reference retired (microcosm#1095).
UK_INPUT_MASS_REVIEWED_EXCLUSIONS: dict[str, dict[str, str]] = {}
GIT_COMMIT = "5fa48f07436a806ad75ff76fd22cfb8613bddbe0"
DATASET_SHA = "d" * 64
CALIBRATION_SHA = "a" * 64
DIAGNOSTICS_SHA = "c" * 64
SOURCE_COVERAGE_SHA = "9" * 64
#: The fixture's built-with policyengine-us, and the label the stored-input
#: verdict names it by.
US_MODEL_VERSION = "1.729.0"
US_ENGINE_LABEL = f"policyengine-us {US_MODEL_VERSION}"


def _stored_inputs_payload(
    *,
    engine: str = US_ENGINE_LABEL,
    refused: tuple[str, ...] = (),
    registered: tuple[str, ...] = ("person_source_id", "person_support_channel"),
    stored_columns: int = 377,
) -> dict:
    """``stored_inputs.json`` as the fiscal-refresh tool writes it: one failure
    line per refused column, each in the gate's words, ``passed`` exactly when
    there are none."""
    failures = [
        f"Stored model inputs failed ({US_FISCAL_STORED_INPUTS_STAGE}): stored "
        f"column '{column}' (person table) looks like a model input but is not "
        f"a variable in {engine}, so the engine ignores it."
        for column in refused
    ]
    return {
        "schema_version": US_STORED_INPUTS_EVIDENCE_SCHEMA_VERSION,
        "enforced": True,
        "checked_at_stage": US_FISCAL_STORED_INPUTS_STAGE,
        US_STORED_INPUTS_EVIDENCE_KEY: {
            "passed": not failures,
            "failures": failures,
            "details": {
                "evaluated": True,
                "engine": engine,
                "stored_columns": stored_columns,
                "registered_non_variables": list(registered),
                "refused": list(refused),
                "register_sha256": register_sha256(),
            },
        },
    }


def _stored_inputs_bytes(payload: dict) -> bytes:
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode()


STORED_INPUTS_PAYLOAD = _stored_inputs_payload()
STORED_INPUTS_SHA = hashlib.sha256(
    _stored_inputs_bytes(STORED_INPUTS_PAYLOAD)
).hexdigest()


def _stored_input_evidence_blocks(payload: dict = STORED_INPUTS_PAYLOAD) -> dict:
    """What the tool adds to ``build_manifest.json`` and to
    ``release_manifest.json``'s ``build`` for a bound stored-input verdict."""
    return {
        "gate_evidence": {US_STORED_INPUTS_EVIDENCE_KEY: "bound"},
        US_STORED_INPUTS_EVIDENCE_KEY: stored_input_evidence_manifest_block(
            payload, dataset_sha256=DATASET_SHA
        ),
    }


def _write_stored_inputs_evidence(
    directory: Path, payload: dict = STORED_INPUTS_PAYLOAD
) -> None:
    (directory / US_STORED_INPUTS_EVIDENCE_FILE).write_bytes(
        _stored_inputs_bytes(payload)
    )


TARGET_SURFACE_SHA = "e" * 64
REGISTRY_VERSION = "registryabc123"
TARGET_COUNT = 20
UK_JUNE_FIXTURE_DIR = _TEST_PATHS.tests / "fixtures" / "uk_june_2023" / UK_RELEASE_ID


# ---------------------------------------------------------------------------
# Schema-4 gate-battery mirrors. Local copies; the lockstep test below holds
# them equal to the contract module's pins, and the build-shard sync tests
# hold the contract module equal to the producer.
# ---------------------------------------------------------------------------
UK_GATE_BATTERY_PRODUCER = "microcosm.build.gate_battery"
#: The schema-5 report's attestation schema: no HMAC-SHA256 signature fields.
UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION = 7
UK_GATE_BATTERY_POLICY_SHA256 = (
    "59068e21c833fbc2d2ea90723275b1f8a8ed468cf89413a325169121af00c732"
)
UK_GATE_BATTERY_GATES_MANIFEST_SHA256 = (
    "08a95efaff3d4c732de905bbed9f8e36daee776341112aa6c8ef6db0d53af2de"
)
UK_GATE_BATTERY_SPEC_FINGERPRINT = (
    "bf0ab9077884245273aead6b06a75a68e133cedc7441483fcd4a5a878275702b"
)
#: The whole check file's pins, which a certification record's spec names
#: (2.1 · 1); the three above pin the stages an exact-record-count release's
#: one terminal_gates.json declares.
UK_CHECK_FILE_POLICY_SHA256 = (
    "aef4c8951d370aae4d255dbbde9a1cbabcffffc92cd6b9a0b647d92f7c6267aa"
)
UK_CHECK_FILE_GATES_MANIFEST_SHA256 = (
    "ed494e0fd85efbcc634051bbc900b9e1210a5c941bc9baa1d46f74d6fff773d8"
)
UK_CHECK_FILE_SPEC_FINGERPRINT = (
    "b3eaa7fc61aaa58abd1962d23b91c9321a3253cf6bf45ed51d79d07bfe97ad08"
)
UK_GATE_BATTERY_DEGENERATE_EVIDENCE_SHA256 = (
    "d0bd6ef71b9c74582d9c022d4bcb81ffbe51e7d6ed6ad9868cda0e771167ca31"
)
# The input-mass evidence digest covers the reference build's own totals, so
# it is not pinned (microcosm#1095); a fixture value stands in.
UK_GATE_BATTERY_INPUT_MASS_EVIDENCE_SHA256 = "7" * 64
#: Spec entry id -> (check name, phase, legacy detail-schema name).
#: microcosm#1240: the two report-only high-value homes gates.
UK_DIAGNOSTIC_ENTRY_IDS = frozenset(
    {
        "uk_high_value_homes_benchmarks",
        "uk_high_value_homes_support",
        # microcosm#1717: the report-only decile fit of the LCFS spending.
        "uk_stage_lcfs_consumption_decile_fit",
        # microcosm#1521: the report-only take-up check of the two main-home
        # purchase flags (María's ruling of 2026-12-21).
        "uk_stage_property_purchases_take_up_signal",
    }
)
#: The UK stages in declared order (``uk/checks.json``).
UK_STAGES = (
    "spine.assembled",
    "spine.transferred",
    "calibration.end",
    "national.preflight",
    "national.end",
    "local.end",
    "local_diagnostic.end",
)
UK_GATE_BATTERY_ENTRIES = {
    "uk_release_input_coverage_manifest_current": (
        "uk_release_input_coverage_manifest_current",
        "national.preflight",
        None,
    ),
    "uk_release_family_build_stages": (
        "uk_source_coverage",
        "national.preflight",
        None,
    ),
    "uk_ledger_compile_parity_incumbent_2025": (
        "uk_ledger_compile_parity",
        "national.preflight",
        None,
    ),
    "uk_stage_was_wealth_support": ("uk_stage_support_clip", "spine.transferred", None),
    "uk_stage_was_lisa_support": ("uk_stage_support_clip", "spine.transferred", None),
    "uk_stage_was_lisa_anchor": ("uk_stage_was_lisa_anchor", "spine.transferred", None),
    "uk_stage_property_components": (
        "uk_stage_property_components",
        "spine.transferred",
        None,
    ),
    "uk_stage_was_wealth_coherence": (
        "uk_stage_wealth_coherence",
        "spine.transferred",
        None,
    ),
    "uk_stage_uc_deduction_attributes": (
        "uk_stage_latent_attribute_realization",
        "spine.transferred",
        None,
    ),
    "uk_stage_lcfs_consumption_support": (
        "uk_stage_support_clip",
        "spine.transferred",
        None,
    ),
    "uk_stage_lcfs_consumption_energy_rake": (
        "uk_stage_energy_rake",
        "spine.transferred",
        None,
    ),
    "uk_stage_lcfs_consumption_bus_pricing": (
        "uk_stage_bus_pricing",
        "spine.transferred",
        None,
    ),
    "uk_stage_lcfs_consumption_road_fuel_incidence": (
        "uk_stage_road_fuel_incidence",
        "spine.transferred",
        None,
    ),
    "uk_stage_lcfs_consumption_road_fuel_level": (
        "uk_stage_road_fuel_level",
        "spine.transferred",
        None,
    ),
    "uk_stage_lcfs_consumption_recomposed_totals": (
        "uk_stage_recomposed_totals",
        "spine.transferred",
        None,
    ),
    "uk_stage_lcfs_consumption_excise_quantities": (
        "uk_stage_excise_quantities",
        "spine.transferred",
        None,
    ),
    "uk_stage_lcfs_consumption_gambling_participation": (
        "uk_stage_gambling_participation",
        "spine.transferred",
        None,
    ),
    "uk_stage_lcfs_consumption_basis": (
        "uk_stage_consumption_basis",
        "spine.transferred",
        None,
    ),
    "uk_stage_lcfs_consumption_decile_fit": (
        "uk_stage_decile_fit",
        "spine.transferred",
        None,
    ),
    "uk_stage_nts_bus_travel_support": (
        "uk_stage_support_clip",
        "spine.transferred",
        None,
    ),
    "uk_stage_nts_bus_travel_facts": (
        "uk_stage_bus_travel_facts",
        "spine.transferred",
        None,
    ),
    "uk_stage_etb_vat_support": ("uk_stage_support_clip", "spine.transferred", None),
    "uk_stage_etb_services_support": (
        "uk_stage_support_clip",
        "spine.transferred",
        None,
    ),
    "uk_stage_etb_services_support_pricing": (
        "uk_stage_bus_support_pricing",
        "spine.transferred",
        None,
    ),
    "uk_stage_frs_hmrc_spine_leaves_signal": (
        "uk_stage_source_signal",
        "spine.transferred",
        None,
    ),
    "uk_stage_frs_annual_income_spells": (
        "uk_stage_frs_annual_income_spells",
        "spine.transferred",
        None,
    ),
    "uk_stage_spi_support_channel_mass": (
        "uk_stage_spi_support_channel",
        "spine.transferred",
        None,
    ),
    "uk_stage_hmrc_spi_income_spine_identity": (
        "uk_stage_spi_income_spine",
        "spine.transferred",
        None,
    ),
    "uk_stage_hmrc_spi_income_spine_hourly_pay": (
        "uk_stage_spi_hourly_pay",
        "spine.transferred",
        None,
    ),
    "uk_stage_spi_benefit_coherence": (
        "uk_stage_spi_benefit_coherence",
        "spine.transferred",
        None,
    ),
    "uk_stage_uc_take_up": ("uk_stage_uc_take_up", "spine.transferred", None),
    "uk_stage_pension_credit_take_up": (
        "uk_stage_pension_credit_take_up",
        "spine.transferred",
        None,
    ),
    "uk_stage_child_benefit_take_up": (
        "uk_stage_child_benefit_take_up",
        "spine.transferred",
        None,
    ),
    "uk_stage_high_value_home_support_mass": (
        "uk_stage_high_value_home_support",
        "spine.transferred",
        None,
    ),
    "uk_stage_cgt_support_split_mass": (
        "uk_stage_cgt_support_split",
        "spine.transferred",
        None,
    ),
    "uk_stage_cgt_residential_split_mass": (
        "uk_stage_cgt_residential_split",
        "spine.transferred",
        None,
    ),
    "uk_stage_cgt_incidence_clone_mass": (
        "uk_stage_cgt_incidence_mass",
        "spine.transferred",
        None,
    ),
    "uk_stage_spi_income_band_donors_support": (
        "uk_stage_spi_income_band_donor_support",
        "spine.transferred",
        None,
    ),
    "uk_stage_hmrc_cgt_gains_spine_summary": (
        "uk_stage_cgt_imputation_summary",
        "spine.transferred",
        None,
    ),
    "uk_stage_salary_sacrifice_realization": (
        "uk_stage_realization_target",
        "spine.transferred",
        None,
    ),
    "uk_stage_student_loans_realization": (
        "uk_stage_student_loan_plans",
        "spine.transferred",
        None,
    ),
    "uk_stage_area_home_values_ranking": (
        "uk_stage_area_home_values",
        "spine.transferred",
        None,
    ),
    "uk_stage_property_purchases_fit": (
        "uk_stage_property_purchases",
        "spine.transferred",
        None,
    ),
    "uk_stage_uc_legacy_closure_take_up_contract": (
        "uk_stage_legacy_closure_take_up",
        "spine.transferred",
        None,
    ),
    "uk_stage_frs_person_draws_apprentices": (
        "uk_stage_apprentice_draw",
        "spine.transferred",
        None,
    ),
    "uk_stage_isa_subscriptions_invariants": (
        "uk_stage_isa_subscriptions_invariants",
        "spine.transferred",
        None,
    ),
    "uk_stage_isa_subscriptions": (
        "uk_stage_isa_subscriptions",
        "spine.transferred",
        None,
    ),
    "uk_stage_company_cars_invariants": (
        "uk_stage_company_cars",
        "spine.transferred",
        None,
    ),
    "uk_stage_spi_employment_shell_fit": (
        "uk_stage_occupation_redraw",
        "spine.transferred",
        None,
    ),
    "uk_stage_aps_occupation_fit": (
        "uk_stage_sub_major_draw",
        "spine.transferred",
        None,
    ),
    # The spine geography gates (microcosm#931).
    "uk_atomic_area_mapping_integrity": (
        "uk_stage_atomic_mapping_integrity",
        "spine.assembled",
        None,
    ),
    "uk_spi_copy_area_mapping_integrity": (
        "uk_stage_atomic_mapping_integrity",
        "spine.transferred",
        None,
    ),
    "uk_high_value_copy_area_mapping_integrity": (
        "uk_stage_atomic_mapping_integrity",
        "spine.transferred",
        None,
    ),
    "uk_copy_area_agreement": (
        "uk_stage_copy_area_agreement",
        "spine.transferred",
        None,
    ),
    "uk_council_tax_reduction_within_bill": (
        "uk_stage_council_tax_reduction_within_bill",
        "spine.transferred",
        None,
    ),
    "uk_stage_frs_take_up_signal": (
        "uk_stage_take_up_signal",
        "spine.assembled",
        None,
    ),
    "uk_stage_frs_person_draws_take_up_signal": (
        "uk_stage_take_up_signal",
        "spine.assembled",
        None,
    ),
    "uk_stage_property_purchases_take_up_signal": (
        "uk_stage_take_up_signal",
        "spine.transferred",
        None,
    ),
    "uk_stage_childcare_copy_take_up_signal": (
        "uk_stage_take_up_signal",
        "spine.transferred",
        None,
    ),
    "uk_stage_hmrc_cgt_asset_type_spine_summary": (
        "uk_stage_cgt_asset_type_summary",
        "spine.transferred",
        None,
    ),
    "uk_stage_cgt_incidence_anchor_composition": (
        "uk_stage_cgt_incidence_anchor",
        "spine.transferred",
        None,
    ),
    "uk_stage_age_tail_targets": ("uk_stage_age_tail_targets", "spine.assembled", None),
    "uk_stage_frs_relationships_composition": (
        "uk_stage_household_composition",
        "spine.assembled",
        None,
    ),
    "uk_ledger_compile_parity_local_incumbent_2025": (
        "uk_ledger_compile_parity",
        "national.preflight",
        None,
    ),
    "uk_target_surface_local_default_2025": (
        "uk_target_surface",
        "national.preflight",
        None,
    ),
    "uk_release_input_coverage": (
        "uk_release_input_coverage",
        "national.end",
        "uk_release_input_coverage",
    ),
    "uk_degenerate_release_surface": (
        "uk_degenerate_release_surface",
        "national.end",
        "degenerate_release_surface",
    ),
    "uk_zero_weight_strata": (
        "uk_zero_weight_strata",
        "calibration.end",
        "zero_weight_strata",
    ),
    "uk_weight_ess": ("uk_weight_ess", "calibration.end", "weight_ess"),
    "uk_weight_ratio": ("uk_weight_ratio", "calibration.end", "weight_ratio"),
    "uk_weights_audit": ("uk_weights_audit", "national.end", "weights_audit"),
    "uk_nonnegative_columns": (
        "uk_nonnegative_columns",
        "national.end",
        "nonnegative_columns",
    ),
    "uk_uc_capital_coherence": (
        "uk_column_implication",
        "national.end",
        "column_implication",
    ),
    "uk_support": ("uk_support", "national.end", "support"),
    "uk_aggregate_admin": ("uk_aggregate_admin", "national.end", "aggregate_vs_admin"),
    "uk_calibration_aggregate_admin": (
        "uk_aggregate_admin",
        "calibration.end",
        "aggregate_vs_admin",
    ),
    "uk_export_surface": ("uk_export_surface", "national.end", "export_surface"),
    "uk_take_up_signal": ("uk_take_up_signal", "national.end", "take_up_signal"),
    "uk_brma_enum_domain": ("uk_enum_domain", "spine.transferred", "enum_domain"),
    "uk_local_authority_enum_domain": (
        "uk_enum_domain",
        "spine.transferred",
        "enum_domain",
    ),
    "uk_geography_ladder": ("uk_spine_agreement", "spine.transferred", None),
    "uk_ons_household_type_enum_domain": (
        "uk_enum_domain",
        "spine.assembled",
        "enum_domain",
    ),
    "uk_capital_gains_asset_type_enum_domain": (
        "uk_enum_domain",
        "spine.transferred",
        "enum_domain",
    ),
    "uk_council_tax_band_domain": (
        "uk_enum_domain",
        "spine.transferred",
        "enum_domain",
    ),
    "uk_uc_deduction_combination_enum_domain": (
        "uk_enum_domain",
        "national.end",
        "enum_domain",
    ),
    "uk_student_loan_plan_enum_domain": (
        "uk_enum_domain",
        "national.end",
        "enum_domain",
    ),
    "uk_soc2020_major_group_enum_domain": (
        "uk_enum_domain",
        "national.end",
        "enum_domain",
    ),
    "uk_soc2020_sub_major_group_enum_domain": (
        "uk_enum_domain",
        "national.end",
        "enum_domain",
    ),
    "uk_council_tax_band_domain_terminal": (
        "uk_enum_domain",
        "national.end",
        "enum_domain",
    ),
    "uk_calibration_reference_coverage": (
        "uk_calibration_reference_coverage",
        "calibration.end",
        None,
    ),
    "uk_target_surface": ("uk_target_surface", "national.end", "target_surface"),
    "uk_target_fit": ("uk_target_fit", "calibration.end", "target_fit"),
    "uk_universal_credit_coverage": ("uk_named_target_fit", "calibration.end", None),
    "uk_cgt_projection_entrants": (
        "uk_cgt_projection_entrants",
        "calibration.end",
        None,
    ),
    "uk_input_mass_parity": (
        "uk_input_mass_parity",
        "national.end",
        "input_mass_parity",
    ),
    "uk_local_geography_ladder_post_calibration": (
        "uk_spine_agreement",
        "local.end",
        None,
    ),
    "uk_local_area_support": ("uk_area_support", "local.end", None),
    "uk_local_target_fit": ("uk_target_fit", "local.end", None),
    "uk_local_per_family_fit": ("uk_per_family_fit", "local.end", None),
    "uk_local_weight_ratio": ("uk_weight_ratio", "local.end", None),
    "uk_local_weight_ess": ("uk_weight_ess", "local.end", None),
    "uk_high_value_homes_benchmarks": (
        "uk_high_value_home_benchmarks",
        "local_diagnostic.end",
        None,
    ),
    "uk_high_value_homes_support": (
        "uk_high_value_home_support",
        "local_diagnostic.end",
        None,
    ),
}


DEDUCTION_CRITICAL_TARGETS = (
    (
        "irs_soi.ty2022.historic_table_2.us.all.itemized_deductions_amount@2024",
        "irs_soi.ty2022.historic_table_2.us.all.itemized_deductions_amount",
        1_000_000_000_000.0,
        1_020_000_000_000.0,
        "itemized_deduction_total",
    ),
    (
        "irs_soi.ty2022.historic_table_2.us.all.limited_state_local_taxes_amount@2024",
        "irs_soi.ty2022.historic_table_2.us.all.limited_state_local_taxes_amount",
        120_000_000_000.0,
        121_000_000_000.0,
        "salt_deduction_total",
    ),
    (
        "irs_soi.ty2022.historic_table_2.us.all.medical_dental_expense_amount@2024",
        "irs_soi.ty2022.historic_table_2.us.all.medical_dental_expense_amount",
        80_000_000_000.0,
        69_000_000_000.0,
        "medical_expense_deduction_total",
    ),
    # microcosm#511: the Table 2.1 mortgage amount row is name-registered (its
    # production target_role is the generic soi_fiscal_distribution).
    (
        "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
        "home_mortgage_interest_amount@2024",
        "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
        "home_mortgage_interest_amount",
        186_310_104_604.0,
        199_110_000_000.0,
        "soi_fiscal_distribution",
    ),
)


def _model_package(release_id: str) -> tuple[str, str]:
    if release_id.startswith("populace-uk-") or release_id == UK_NATIONAL_RELEASE_ID:
        return ("policyengine-uk", "2.89.0")
    return ("policyengine-us", US_MODEL_VERSION)


def _build_manifest(release_id: str = RELEASE_ID) -> dict:
    model_package, model_version = _model_package(release_id)
    manifest = {
        "build_id": release_id,
        "builder": "microcosm",
        "build_sha": GIT_COMMIT[:7],
        "code": {
            "repository": "PolicyEngine/microcosm",
            "git_commit": GIT_COMMIT,
            "git_dirty": False,
        },
        "runtime": {
            "python": "3.14.0",
            "policyengine-core": "3.19.0",
            model_package: model_version,
        },
        "dataset": {"filename": "populace_us_2024.h5", "sha256": DATASET_SHA},
        "calibration": {
            "filename": "populace_us_2024_calibration.npz",
            "sha256": CALIBRATION_SHA,
            "target_surface": {"sha256": TARGET_SURFACE_SHA, "n_targets": TARGET_COUNT},
            "target_registry": {"version": REGISTRY_VERSION, "n_specs": TARGET_COUNT},
        },
        "gates": {"exported_nonzero": {"passed": True}},
    }
    if "-k" in release_id and release_id.startswith("populace-uk-"):
        manifest.update(country="uk", year=2023, n_records=UK_RECORD_COUNT)
    if release_id.startswith("populace-us-"):
        manifest.update(_stored_input_evidence_blocks())
    return manifest


def _release_manifest(
    release_id: str = RELEASE_ID,
    *,
    diagnostics_sha: str = DIAGNOSTICS_SHA,
    source_coverage_sha: str = SOURCE_COVERAGE_SHA,
    terminal_gate_sha: str | None = None,
) -> dict:
    model_package, model_version = _model_package(release_id)
    manifest = {
        "schema_version": RELEASE_MANIFEST_SCHEMA_VERSION,
        "data_package": {"name": "microcosm-data", "version": "0.1.0"},
        "default_datasets": {"national": "populace_us_2024"},
        "build": {
            "build_id": release_id,
            "built_with_core_package": {
                "name": "policyengine-core",
                "version": "3.19.0",
            },
            "built_with_model_package": {
                "name": model_package,
                "version": model_version,
            },
        },
        "compatible_core_packages": [
            {"name": "policyengine-core", "specifier": "==3.19.0"}
        ],
        "compatible_model_packages": [
            {"name": model_package, "specifier": f"=={model_version}"}
        ],
        "artifacts": {
            "populace_us_2024": {
                "kind": "microdata",
                "path": "populace_us_2024.h5",
                "repo_id": "policyengine/populace-us",
                "revision": release_id,
                "sha256": DATASET_SHA,
            },
            "populace_us_2024_calibration": {
                "kind": "calibration",
                "path": "populace_us_2024_calibration.npz",
                "repo_id": "policyengine/populace-us",
                "revision": release_id,
                "sha256": CALIBRATION_SHA,
            },
            "calibration_diagnostics": {
                "kind": "diagnostics",
                "path": "calibration_diagnostics.json",
                "repo_id": "policyengine/populace-us",
                "revision": release_id,
                "sha256": diagnostics_sha,
            },
        },
    }
    if release_id.startswith("populace-us-"):
        manifest["artifacts"]["us_source_coverage"] = {
            "kind": "diagnostics",
            "path": US_SOURCE_COVERAGE_DIAGNOSTICS_FILE,
            "repo_id": "policyengine/populace-us",
            "revision": release_id,
            "sha256": source_coverage_sha,
        }
        manifest["artifacts"][US_STORED_INPUTS_EVIDENCE_KEY] = {
            "kind": "diagnostics",
            "path": US_STORED_INPUTS_EVIDENCE_FILE,
            "repo_id": "policyengine/populace-us",
            "revision": release_id,
            "sha256": STORED_INPUTS_SHA,
        }
        manifest["build"].update(_stored_input_evidence_blocks())
    if terminal_gate_sha is not None:
        manifest["artifacts"]["terminal_gates"] = {
            "kind": "diagnostics",
            "path": UK_TERMINAL_GATE_REPORT_FILE,
            "repo_id": "policyengine/populace-uk-private",
            "revision": release_id,
            "sha256": terminal_gate_sha,
        }
    return manifest


def _calibration_diagnostics() -> dict:
    return {
        "schema_version": 6,
        "weight_entity": "household",
        "options": {"epochs": 120},
        "target_surface": {
            "schema_version": 1,
            "weight_entity": "household",
            "n_targets": TARGET_COUNT,
            "n_records": 2,
            "constraint_matrix": {"rows": 1, "columns": 2, "nnz": 2},
            "sha256": TARGET_SURFACE_SHA,
            "names_sha256": "b" * 64,
            "values_sha256": "f" * 64,
        },
        "target_registry": {
            "country": "us",
            "version": REGISTRY_VERSION,
            "n_specs": TARGET_COUNT,
        },
        "loss_trajectory": [1.0, 0.5],
        "skipped": [],
        "targets": [
            _target_row(
                "population@2024",
                target_name="population",
                target=1.0,
                initial_estimate=0.8,
                final_estimate=1.0,
                relative_error=0.0,
                family="cbo",
            ),
            _target_row(
                "irs_soi.ty2022.historic_table_2.us.all."
                "income_tax_liability_amount@2024",
                target_name=(
                    "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount"
                ),
                target=2_105_345_646_000.0,
                initial_estimate=2_000_000_000_000.0,
                final_estimate=2_067_762_165_736.424,
                relative_error=-0.0178514536722185,
                family="irs_soi",
                target_role="federal_income_tax_total",
            ),
            _target_row(
                "irs_soi.ty2022.historic_table_2.us.all."
                "income_tax_liability_returns@2024",
                target_name=(
                    "irs_soi.ty2022.historic_table_2.us.all."
                    "income_tax_liability_returns"
                ),
                target=113_562_590.0,
                initial_estimate=105_421_734.40619682,
                final_estimate=105_437_267.69738781,
                relative_error=-0.07154928663226319,
                family="irs_soi",
            ),
            _target_row(
                "ssa_supplement.cy2024.oasdi_ssi_payments."
                "social_security_benefits.payment_amount@2024",
                target_name=(
                    "ssa_supplement.cy2024.oasdi_ssi_payments."
                    "social_security_benefits.payment_amount"
                ),
                target=1_471_195_000_000.0,
                initial_estimate=1_541_646_703_291.2527,
                final_estimate=1_541_540_768_722.367,
                relative_error=0.047815394099604024,
                family="ssa",
                target_role="social_security_total",
            ),
            _target_row(
                "irs_soi.ty2022.historic_table_2.us.all.ctc_amount@2024",
                target_name="irs_soi.ty2022.historic_table_2.us.all.ctc_amount",
                target=82_863_353_000.0,
                initial_estimate=132_000_000_000.0,
                final_estimate=90_000_000_000.0,
                relative_error=(90_000_000_000.0 - 82_863_353_000.0) / 82_863_353_000.0,
                family="irs_soi",
                target_role="ctc_total",
            ),
            *additional_critical_credit_rows(),
            *deduction_critical_target_rows(),
            # The SOI Table 1.4 national dollar blanket (microcosm#462) needs
            # at least one Table 1.4 dollar row on the surface, within its
            # 25% blocking tolerance (the live Build M wages row).
            _target_row(
                "irs_soi.ty2023.table_1_4.all.wages_salaries_amount@2024",
                target_name="irs_soi.ty2023.table_1_4.all.wages_salaries_amount",
                target=10_773_360_188_645.0,
                initial_estimate=10_500_000_000_000.0,
                final_estimate=10_774_383_029_502.0,
                relative_error=(10_774_383_029_502.0 - 10_773_360_188_645.0)
                / 10_773_360_188_645.0,
                family="irs_soi",
            ),
        ],
    }


def _schema_8_calibration_diagnostics() -> dict:
    diagnostics = _calibration_diagnostics()
    targets = diagnostics["targets"]
    diagnostics.update(
        schema_version=8,
        l0_lambda=0.0,
        n_nonzero=2,
        n_records=2,
        initial_loss=1.0,
        final_loss=0.5,
        fraction_within_10pct=1.0,
        effective_sample_size=2.0,
        realized_max_weight_ratio=1.0,
        top_1pct_weight_share=0.5,
        past_cap_census=None,
        diagnostic_warnings=[],
    )
    diagnostics["target_surface"]["n_targets"] = len(targets)
    diagnostics["target_surface"]["constraint_matrix"] = {
        "rows": len(targets),
        "columns": 2,
        "nnz": len(targets),
    }
    diagnostics["target_registry"]["n_specs"] = len(targets)
    for row in targets:
        row["registry"].update(se=None, signed=False, notes="")
        row["hierarchy"] = {
            "provider": {"id": "fixture", "label": "Fixture provider"},
            "category": {
                "id": "fixture.population",
                "label": "Population",
                "provider_id": "fixture",
            },
            "geography": {
                "id": "0100000US",
                "label": "United States",
                "level": "country",
            },
            "dimensions": [
                {
                    "id": "sex",
                    "label": "Sex",
                    "value_id": "female",
                    "value_label": "Female",
                }
            ],
            "target": {
                "id": row["target_name"],
                "label": "Fixture target",
            },
        }
    return diagnostics


def additional_critical_credit_rows() -> list[dict]:
    rows = [
        (
            "irs_soi.ty2022.historic_table_2.us.all.ctc_claims@2024",
            "irs_soi.ty2022.historic_table_2.us.all.ctc_claims",
            38_068_980.0,
            36_607_400.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.actc_amount@2024",
            "irs_soi.ty2022.historic_table_2.us.all.actc_amount",
            33_858_000_000.0,
            33_501_200_000.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.actc_claims@2024",
            "irs_soi.ty2022.historic_table_2.us.all.actc_claims",
            17_691_400.0,
            17_434_500.0,
        ),
        (
            "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
            "earned_income_credit.total_earned_income_credit_amount@2024",
            "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
            "earned_income_credit.total_earned_income_credit_amount",
            69_041_649_000.0,
            58_954_970_066.74941,
        ),
        (
            "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
            "earned_income_credit.total_earned_income_credit_returns@2024",
            "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
            "earned_income_credit.total_earned_income_credit_returns",
            23_837_149.0,
            23_349_300.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount@2024",
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount",
            53_910_190_000.0,
            56_821_000_000.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns@2024",
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns",
            7_841_370.0,
            8_385_450.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.taxable_social_security_amount@2024",
            "irs_soi.ty2022.historic_table_2.us.all.taxable_social_security_amount",
            455_904_900_000.0,
            454_551_000_000.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.taxable_social_security_returns@2024",
            "irs_soi.ty2022.historic_table_2.us.all.taxable_social_security_returns",
            24_475_100.0,
            24_472_900.0,
        ),
        # microcosm#511: paired count row for the registered Table 2.1
        # mortgage amount target (O-1 landed +2.45%).
        (
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "home_mortgage_interest_returns@2024",
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "home_mortgage_interest_returns",
            11_644_348.0,
            11_929_445.0,
        ),
    ]
    return [
        _target_row(
            name,
            target_name=target_name,
            target=target,
            initial_estimate=target,
            final_estimate=final,
            relative_error=(final - target) / target,
            family="irs_soi",
        )
        for name, target_name, target, final in rows
    ]


def deduction_critical_target_rows() -> list[dict]:
    return [
        _target_row(
            name,
            target_name=target_name,
            target=target,
            initial_estimate=target * 1.5,
            final_estimate=final,
            relative_error=(final - target) / target,
            family="irs_soi",
            target_role=target_role,
        )
        for name, target_name, target, final, target_role in DEDUCTION_CRITICAL_TARGETS
    ]


def _target_row(
    name: str,
    *,
    target_name: str,
    target: float,
    initial_estimate: float,
    final_estimate: float,
    relative_error: float,
    family: str,
    target_role: str | None = None,
) -> dict:
    metadata = {"target_role": target_role} if target_role else {}
    return {
        "name": name,
        "target_name": target_name,
        "period": 2024,
        "entity": "household",
        "measure": {"kind": "column", "name": "household_count"},
        "filter": None,
        "source": "Fixture admin target",
        "metadata": metadata,
        "target": target,
        "compiled_target": target,
        "initial_estimate": initial_estimate,
        "final_estimate": final_estimate,
        "relative_error": relative_error,
        "within_tolerance": None,
        "registry": {"family": family},
    }


def _source_coverage_diagnostics() -> dict:
    return {
        "schema_version": 1,
        "classification": "release_gate",
        "source_contract": {
            "name": "us_source_coverage",
            "ledger_commit": "5fa48f07436a806ad75ff76fd22cfb8613bddbe0",
        },
        "gate": {
            "name": "us_source_coverage",
            "passed": True,
            "failures": [],
        },
        "coverage_summary": {
            "hard_target": {
                "families": 9,
                "package_aliases": 38,
                "covered_package_aliases": 38,
                "missing_package_aliases": 0,
                "reviewed_excluded_package_aliases": 0,
            },
            "validation_only": {"families": 6, "activated_families": 0},
            "source_gap": {"families": 6, "missing_source_packages": 11},
        },
        "hard_target_families": {"population_age_sex": {}},
        "validation_only_families": {"census_cps_spm": {}},
        "source_gap_families": {"usda_wic": {}},
        "active_target_aliases": ["census-pep-2024-national-age-sex"],
        "active_target_families": [],
        "missing_hard_targets": [],
        "reviewed_exclusions": {},
        "validation_only_activated": [],
        "fiscal_target_sources": {
            "cbo": {
                "label": "Congressional Budget Office revenue projections",
                "target_count": 1,
                "sources": ["Census PEP 2024"],
                "reference_urls": ["https://example.test/source"],
            },
            "irs_soi": {
                "label": "IRS Statistics of Income",
                "target_count": 18,
                "sources": ["IRS SOI Historic Table 2"],
                "reference_urls": ["https://example.test/soi"],
            },
            "ssa": {
                "label": "Social Security Administration",
                "target_count": 1,
                "sources": ["SSA Annual Statistical Supplement"],
                "reference_urls": ["https://example.test/ssa"],
            },
        },
    }


@pytest.fixture
def release_dir(tmp_path: Path) -> Path:
    """A complete, contract-valid release directory."""
    return _write_release_dir(tmp_path)


def _write_release_dir(root: Path) -> Path:
    directory = root / "releases" / RELEASE_ID
    directory.mkdir(parents=True)
    _write_stored_inputs_evidence(directory)
    (directory / "build_manifest.json").write_text(json.dumps(_build_manifest()))
    (directory / "calibration_diagnostics.json").write_text(
        json.dumps(_calibration_diagnostics())
    )
    (directory / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).write_text(
        json.dumps(_source_coverage_diagnostics())
    )
    diagnostics_sha = _sha256(directory / "calibration_diagnostics.json")
    source_coverage_sha = _sha256(directory / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE)
    (directory / "release_manifest.json").write_text(
        json.dumps(
            _release_manifest(
                diagnostics_sha=diagnostics_sha,
                source_coverage_sha=source_coverage_sha,
            )
        )
    )
    return directory


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def _terminal_weight_summary() -> dict:
    return {
        "n_records": UK_RECORD_COUNT,
        "positive_weight_records": 335_080,
        "zero_weight_records": 200_000,
        "total_weight": 335_080.0,
        "effective_sample_size": 335_080.0,
        "ess_fraction": 335_080 / UK_RECORD_COUNT,
        "median_positive_weight": 1.0,
        "max_weight": 1.0,
        "max_to_median_positive_weight": 1.0,
        "top_1pct_weight_share": 0.01,
    }


def _terminal_gate_details(name: str) -> dict:
    if name == "uk_release_input_coverage":
        return {
            "required_columns": 1,
            "present_columns": 1,
            "missing": [],
            "degenerate_required": [],
            "reviewed_exclusions": {},
            "stale_exclusions": [],
            "dormant_exclusions": [],
        }
    if name == "degenerate_release_surface":
        return {
            "columns_checked": 1,
            "findings": {},
            "all_null_columns": [],
            "all_zero_columns": [],
            "constant_columns": [],
            "reviewed_exclusions": {},
            "stale_exclusions": [],
            "dormant_exclusions": [],
            "expired_exclusions": [],
            "premature_exclusions": [],
            "exclusions_evaluated_on": "2026-08-11",
        }
    if name == "zero_weight_strata":
        return {
            "household_rows": UK_RECORD_COUNT,
            "zero_weight_rows": 200_000,
            "declared_strata": [
                {
                    "name": "june_spi_synthetic_base",
                    "zero_weight_rows": 100_000,
                },
                {
                    "name": "june_spi_synthetic_capital_gains",
                    "zero_weight_rows": 100_000,
                },
            ],
            "unmatched_zero_weight_rows": 0,
            "unmatched_household_examples": [],
            "ambiguous_zero_weight_rows": 0,
            "ambiguous_household_examples": [],
        }
    if name == "weight_ess":
        return {**_terminal_weight_summary(), "minimum_ess_fraction": 0.01}
    if name == "weight_ratio":
        return {
            **_terminal_weight_summary(),
            "maximum_max_to_median_ratio": 1_151.2542195939373,
        }
    if name == "weights_audit":
        return {
            "fits_checked": 1,
            "resolved_weight_kinds": {"spi_qrf": "importance"},
            "unweighted_fits": [],
            "allowed_unweighted": {},
            "unused_allowed_unweighted": [],
        }
    if name == "nonnegative_columns":
        return {
            "columns_checked": 1,
            "negative_counts": {},
            "minima": {"employment_income": 1.0},
            "reviewed_exclusions": {},
            "unused_reviewed_exclusions": [],
            "atol": 0.0,
            "chunk_size": 1_000_000,
        }
    if name == "support":
        return {"columns_checked": 13}
    if name == "aggregate_vs_admin":
        return {"anchors_checked": 3}
    if name == "export_surface":
        return {
            "candidate_columns": 1,
            "reference_columns": 1,
            "missing_reference_columns": [],
            "unexpected_candidate_columns": [],
            "forbidden_candidate_columns": [],
        }
    if name == "target_surface":
        return {
            "candidate_targets": TARGET_COUNT,
            "reference_targets": TARGET_COUNT,
            "extra_candidate_targets": [],
            "missing_reference_targets": [],
        }
    if name == "target_fit":
        return {
            "targets_checked": TARGET_COUNT,
            "max_abs_relative_error": 0.25,
            "failing_targets": {},
            "reviewed_exclusions": {},
            "stale_exclusions": [],
            "dormant_exclusions": [],
            "expired_exclusions": [],
            "premature_exclusions": [],
            "exclusions_evaluated_on": "2026-08-30",
        }
    if name == "input_mass_parity":
        return {
            "candidate_name": "uk_release_candidate",
            "reference_name": UK_INPUT_MASS_REFERENCE_IDENTITY["filename"],
            "relative_tolerance": 5.9984285545209834,
            "minimum_reference_total": 0.0,
            "maximum_relative_drop": 0.9,
            "excess_drops": [],
            "columns_checked": 1,
            "columns_below_reference_floor": 0,
            "candidate_only_columns": [],
            "worst_drifts": {"employment_income": 0.0},
            "reviewed_exclusions": {},
            "unused_reviewed_exclusions": [],
            "stale_exclusions": [],
            "dormant_exclusions": [],
            "expired_exclusions": [],
            "premature_exclusions": [],
            "exclusions_evaluated_on": "2026-08-11",
            "reference": UK_INPUT_MASS_ACTIVE_REFERENCE,
            "reference_scope_note": UK_INPUT_MASS_REFERENCE_SCOPE_NOTE,
            "reference_identity": dict(UK_INPUT_MASS_REFERENCE_IDENTITY),
            "reference_label": UK_INPUT_MASS_REFERENCE_LABEL,
            "withheld_thin_columns": [],
        }
    if name == "take_up_signal":
        # Mirrors uk_take_up_signal_gate's per-column detail block.
        return {
            "benunit.would_claim_tfc": {
                "weighted_share": 0.55,
                "target": 0.55,
                "absolute_deviation": 0.0,
                "unique_count": 2,
            }
        }
    if name == "enum_domain":
        # Mirrors the UK enum_domain binding's detail block, which rebuilds the
        # shared gate's without its counts or examples of values outside the
        # domain (battery_bindings._count_free_enum_domain_result, C-32,
        # microcosm#931).
        return {
            "columns_checked": 1,
            "allowed_values": {"brma": ["CENTRAL_LONDON"]},
            "columns_outside_domain": [],
        }
    if name == "column_implication":
        # Mirrors _evaluate_column_implication's composite detail block.
        return {
            "numeric_column": (
                "person.universal_credit_reported aggregated to benunit"
            ),
            "boolean_column": "benunit.would_claim_uc",
            "threshold": 0.0,
            "rows_checked": 1,
            "implicated_rows": 1,
            "violation_count": 0,
            "nonfinite_count": 0,
            "capital_column": "benunit.uc_reported_capital",
            "carrier_column": "benunit.frs_benunit_capital",
            "sentinel": -1.0,
            "capital_domain_violation_count": 0,
            "carrier_domain_violation_count": 0,
            "sentinel_mismatch_count": 0,
            "same_source_mismatch_count": 0,
            "nonfinite_capital_count": 0,
        }
    raise AssertionError(f"No terminal fixture details for {name!r}")


def _write_json_and_refresh_manifest_hash(
    release_dir: Path,
    *,
    filename: str,
    artifact_key: str,
    payload: dict,
) -> None:
    (release_dir / filename).write_text(json.dumps(payload))
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"][artifact_key]["sha256"] = _sha256(release_dir / filename)
    manifest_path.write_text(json.dumps(manifest))


def _write_terminal_and_refresh_manifest_hashes(
    release_dir: Path,
    payload: dict,
) -> None:
    terminal_path = release_dir / UK_TERMINAL_GATE_REPORT_FILE
    terminal_path.write_text(json.dumps(payload))
    _refresh_terminal_manifest_hashes(release_dir)


def _refresh_terminal_manifest_hashes(release_dir: Path) -> None:
    terminal_path = release_dir / UK_TERMINAL_GATE_REPORT_FILE
    digest = _sha256(terminal_path)

    build_path = release_dir / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["gates"]["uk_terminal"]["sha256"] = digest
    build_path.write_text(json.dumps(build))

    release_path = release_dir / "release_manifest.json"
    release = json.loads(release_path.read_text())
    release["artifacts"]["terminal_gates"]["sha256"] = digest
    release_path.write_text(json.dumps(release))


#: The report-body fields the schema-5 attestation restates.
_GATE_BATTERY_ATTESTED_FIELDS = (
    "country",
    "release_id",
    "release_candidate",
    "synthetic_smoke",
    "spec_fingerprint",
    "gates_manifest_sha256",
    "policy_sha256",
    "phases",
    "phases_evaluated",
    "blocked_at_phase",
    "release_evidence",
    "evidence_sha256",
)
#: The run policy a body carries only when the run used it; the attestation
#: restates each one the body carries.
_GATE_BATTERY_RUN_POLICY_FIELDS = ("conditions", "waivers")


def _refresh_gate_battery_attestation(payload: dict) -> None:
    """Rebuild the schema-5 attestation from the body, as the producer does:
    a copy of the attested body fields, of the run policy the body carries,
    and the SHA-256 of the gate outcomes, with no signature fields."""

    payload["attestation"] = {
        "schema_version": UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION,
        "producer": UK_GATE_BATTERY_PRODUCER,
        **{
            field: copy.deepcopy(payload[field])
            for field in _GATE_BATTERY_ATTESTED_FIELDS
        },
        **{
            field: copy.deepcopy(payload[field])
            for field in _GATE_BATTERY_RUN_POLICY_FIELDS
            if field in payload
        },
        "gate_outcomes_sha256": _canonical_sha256(payload["gates"]),
    }


def _gate_battery_payload(
    *,
    release_id: str,
    calibration_diagnostics_sha256: str,
) -> tuple[dict, dict[str, str]]:
    """A fully-armed, all-passing schema-5 battery report."""

    stage_names = [
        "frs_spine",
        "frs_employment",
        "frs_council_tax",
        "frs_disability",
        "frs_education",
        "frs_legacy_proxies",
        "frs_education_grant_split",
        "frs_take_up",
        "frs_person_draws",
        "frs_household_draws",
        "frs_brma",
        "was_wealth",
        "regional_property_uprating",
        "lcfs_consumption",
        "etb_vat",
        "etb_services",
        "frs_hmrc_spine_leaves",
        "spi_support_channel",
        "hmrc_spi_income_spine",
        "spi_benefit_coherence",
        "uc_capital_coherence",
        "uc_take_up",
        "pension_credit_take_up",
        "child_benefit_take_up",
        "uc_deduction_attributes",
        "cgt_support_split",
        "cgt_incidence_clone",
        "hmrc_cgt_gains_spine",
        "cgt_residential_split",
        "salary_sacrifice",
        "student_loans",
        "age_tail",
    ]
    stage_health_stages = {
        "uk_stage_was_wealth_support": "was_wealth",
        "uk_stage_was_lisa_support": "was_lisa",
        "uk_stage_was_lisa_anchor": "was_lisa",
        "uk_stage_property_components": "property_components",
        "uk_stage_was_wealth_coherence": "was_wealth",
        "uk_stage_uc_deduction_attributes": "uc_deduction_attributes",
        "uk_stage_lcfs_consumption_support": "lcfs_consumption",
        "uk_stage_lcfs_consumption_energy_rake": "lcfs_consumption",
        "uk_stage_lcfs_consumption_bus_pricing": "lcfs_consumption",
        "uk_stage_lcfs_consumption_road_fuel_incidence": "lcfs_consumption",
        "uk_stage_lcfs_consumption_road_fuel_level": "lcfs_consumption",
        "uk_stage_lcfs_consumption_recomposed_totals": "lcfs_consumption",
        "uk_stage_lcfs_consumption_excise_quantities": "lcfs_consumption",
        "uk_stage_lcfs_consumption_gambling_participation": "lcfs_consumption",
        "uk_stage_lcfs_consumption_basis": "lcfs_consumption",
        "uk_stage_lcfs_consumption_decile_fit": "lcfs_consumption",
        "uk_stage_nts_bus_travel_support": "nts_bus_travel",
        "uk_stage_nts_bus_travel_facts": "nts_bus_travel",
        "uk_stage_etb_vat_support": "etb_vat",
        "uk_stage_etb_services_support": "etb_services",
        "uk_stage_etb_services_support_pricing": "etb_services",
        "uk_stage_frs_hmrc_spine_leaves_signal": "frs_hmrc_spine_leaves",
        "uk_stage_frs_annual_income_spells": "frs_annual_income_spells",
        "uk_stage_spi_support_channel_mass": "spi_support_channel",
        "uk_stage_hmrc_spi_income_spine_identity": "hmrc_spi_income_spine",
        "uk_stage_hmrc_spi_income_spine_hourly_pay": "hmrc_spi_income_spine",
        "uk_stage_spi_benefit_coherence": "spi_benefit_coherence",
        "uk_stage_uc_take_up": "uc_take_up",
        "uk_stage_pension_credit_take_up": "pension_credit_take_up",
        "uk_stage_child_benefit_take_up": "child_benefit_take_up",
        "uk_stage_high_value_home_support_mass": "high_value_home_support",
        "uk_stage_cgt_support_split_mass": "cgt_support_split",
        "uk_stage_cgt_residential_split_mass": "cgt_residential_split",
        "uk_stage_cgt_incidence_clone_mass": "cgt_incidence_clone",
        "uk_stage_spi_income_band_donors_support": "spi_income_band_donors",
        "uk_stage_hmrc_cgt_gains_spine_summary": "hmrc_cgt_gains_spine",
        "uk_stage_hmrc_cgt_asset_type_spine_summary": "hmrc_cgt_asset_type_spine",
        "uk_stage_cgt_incidence_anchor_composition": "cgt_incidence_anchor",
        "uk_stage_salary_sacrifice_realization": "salary_sacrifice",
        "uk_stage_student_loans_realization": "student_loans",
        "uk_stage_area_home_values_ranking": "was_wealth",
        "uk_stage_property_purchases_fit": "property_purchases",
        "uk_stage_uc_legacy_closure_take_up_contract": "uc_legacy_closure_take_up",
        "uk_stage_frs_person_draws_apprentices": "frs_person_draws",
        "uk_stage_isa_subscriptions_invariants": "isa_subscriptions",
        "uk_stage_isa_subscriptions": "isa_subscriptions",
        "uk_stage_company_cars_invariants": "company_cars",
        "uk_stage_spi_employment_shell_fit": "spi_employment_shell",
        "uk_stage_aps_occupation_fit": "aps_occupation",
        "uk_atomic_area_mapping_integrity": "atomic_area_assign",
        "uk_spi_copy_area_mapping_integrity": "spi_copy_areas",
        "uk_high_value_copy_area_mapping_integrity": "high_value_home_support",
        "uk_copy_area_agreement": "cgt_residential_split",
        "uk_council_tax_reduction_within_bill": "council_tax_localise",
        "uk_stage_frs_take_up_signal": "frs_take_up",
        "uk_stage_frs_person_draws_take_up_signal": "frs_person_draws",
        "uk_stage_property_purchases_take_up_signal": "property_purchases",
        "uk_stage_childcare_copy_take_up_signal": "childcare_copy_take_up",
        "uk_stage_age_tail_targets": "age_tail",
        "uk_stage_frs_relationships_composition": "frs_relationships",
    }
    gates: dict[str, dict] = {}
    for entry_id, (gate, phase, detail_name) in UK_GATE_BATTERY_ENTRIES.items():
        if entry_id == "uk_release_input_coverage_manifest_current":
            details: dict = {"check": "manifest_current"}
        elif entry_id == "uk_release_family_build_stages":
            details = {"stage_names": list(stage_names)}
        elif entry_id == "uk_ledger_compile_parity_incumbent_2025":
            details = {
                "fixture": "incumbent_2025",
                "expected_count": 636,
                "actual_count": 636,
                "signed_difference_count": 0,
            }
        elif entry_id == "uk_ledger_compile_parity_local_incumbent_2025":
            details = {
                "fixture": "incumbent_local_2025",
                "expected_count": 23_545,
                "actual_count": 17_077,
                "signed_difference_count": 23_837,
            }
        elif entry_id == "uk_target_surface_local_default_2025":
            details = {
                "candidate_name": "UK local compiled Ledger surface",
                "reference_name": "UK local default metric surface",
                "candidate_targets": 17_077,
                "reference_targets": 19_642,
                "extra_candidate_targets": [],
                "missing_reference_targets": [],
                "reviewed_exclusions": {},
                "unused_reviewed_exclusions": [],
            }
        elif entry_id == "uk_calibration_reference_coverage":
            details = {"activated": 388, "resolved": 388, "matrix": 388}
        elif entry_id == "uk_universal_credit_coverage":
            details = {
                "targets": ["dwp.uc.households", "obr.universal_credit"],
                "max_abs_relative_error": 0.1,
                "targets_checked": 2,
                "relative_errors": {
                    "dwp.uc.households@2025": 0.02,
                    "obr.universal_credit@2025": -0.03,
                },
                "failing_targets": {},
                "missing_targets": [],
            }
        elif entry_id == "uk_cgt_projection_entrants":
            details = {
                "max_entrants": 41_000.0,
                "worst_year": 2030,
                "bound": 73_000.0,
            }
        elif (
            entry_id in contract._UK_DENSE_GATE_ENTRY_IDS
            or entry_id in UK_DIAGNOSTIC_ENTRY_IDS
        ):
            # Local candidate gates are explicitly excluded from national
            # certification, and the microcosm#1240 high-value homes gates are
            # report-only; this full-report fixture needs only their
            # envelope, not candidate-only evidence details.
            # (uk_local_authority_enum_domain is a spine gate, not one of
            # them, whatever its prefix, microcosm#931.)
            details = {}
        elif gate == "uk_spine_agreement":
            # The spine's ladder gate (microcosm#931): the contract checks no
            # detail of it, so the fixture needs only its envelope.
            details = {}
        elif gate.startswith("uk_stage_"):
            details = {
                "stage": stage_health_stages[entry_id],
                "check": "fixture",
            }
        else:
            details = _terminal_gate_details(detail_name)
        gates[entry_id] = {
            "gate": gate,
            "phase": phase,
            # PR #870 review: every entry is release-blocking, the local fit and
            # weight gates included; the microcosm#1240 diagnostics and the
            # microcosm#1717 decile fit are the only report-only entries.
            "criticality": (
                "diagnostic"
                if entry_id in UK_DIAGNOSTIC_ENTRY_IDS
                else "release_blocking"
            ),
            "status": "passed",
            "failures": [],
            "details": details,
            "reason": None,
        }
    evidence = {
        "uk_release_family_build_stages": _canonical_sha256(
            {"stage_names": list(stage_names)}
        ),
        "uk_ledger_compile_parity_incumbent_2025": _canonical_sha256(
            {
                "fixture_resource": "registry_parity_fixture_2025.json",
                "registry_count": 636,
                "registry_version": "fixture",
                "signed_differences": [],
                "unsupported_references": [],
            }
        ),
        "uk_ledger_compile_parity_local_incumbent_2025": _canonical_sha256(
            {
                "fixture_resource": "local_registry_parity_fixture_2025.json",
                "registry_artifact": "uk_ledger_compiled_local_registries",
                "registry_count": 17_077,
                "registry_version": "fixture",
                "signed_differences": [],
                "target_period": 2025,
                "unsupported_references": [],
            }
        ),
        "uk_target_surface_local_default_2025": _canonical_sha256(
            {
                "candidate_targets": 17_077,
                "crosswalk_resource": "local_area_crosswalk.json",
                "expected": "local_default_surface",
                "membership_resource": "local_target_reference_membership.json",
                "reference_targets": 19_642,
                "registry_artifact": "uk_ledger_compiled_local_registries",
                "registry_count": 17_077,
                "reviewed_exclusions": 1_554,
                "target_period": 2025,
            }
        ),
        "uk_degenerate_release_surface": UK_GATE_BATTERY_DEGENERATE_EVIDENCE_SHA256,
        "uk_input_mass_parity": UK_GATE_BATTERY_INPUT_MASS_EVIDENCE_SHA256,
        "uk_cgt_projection_entrants": _canonical_sha256(
            {"cgt_projection": {"base_year": 2023, "horizon_year": 2030}}
        ),
    }
    for entry_id, stage in stage_health_stages.items():
        evidence[entry_id] = _canonical_sha256({stage: {"stage": stage}})
    payload = {
        "schema_version": 5,
        "country": "uk",
        "release_id": release_id,
        "release_candidate": True,
        "synthetic_smoke": False,
        "spec_fingerprint": UK_GATE_BATTERY_SPEC_FINGERPRINT,
        "gates_manifest_sha256": UK_GATE_BATTERY_GATES_MANIFEST_SHA256,
        "phases": list(UK_STAGES),
        "phases_evaluated": list(UK_STAGES),
        "blocked_at_phase": None,
        "shippable": True,
        "gates": gates,
        "policy_sha256": UK_GATE_BATTERY_POLICY_SHA256,
        "release_evidence": {
            "calibration_diagnostics_sha256": calibration_diagnostics_sha256
        },
        "evidence_sha256": evidence,
    }
    _refresh_gate_battery_attestation(payload)
    return payload, evidence


def _write_battery_release(tmp_path: Path) -> tuple[Path, dict]:
    """A green exact-k release and its schema-5 report, read back from the
    directory, so an edit to the body leaves the attestation as written."""

    directory = _write_uk_release_dir(tmp_path, UK_EXACT_K_RELEASE_ID, tier="frs")
    payload = json.loads((directory / UK_TERMINAL_GATE_REPORT_FILE).read_text())
    return directory, payload


def _rewrite_battery_report(directory: Path, payload: dict) -> None:
    """Write an edited report with its attestation rebuilt from the body."""

    _refresh_gate_battery_attestation(payload)
    _write_terminal_and_refresh_manifest_hashes(directory, payload)


def _battery_failures(directory: Path) -> str:
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(directory)
    return "\n".join(excinfo.value.failures)


def _write_uk_release_dir(
    tmp_path: Path,
    release_id: str,
    *,
    tier: str | None = None,
) -> Path:
    directory = tmp_path / "releases" / release_id
    directory.mkdir(parents=True)
    build_manifest = _build_manifest(release_id)
    diagnostics = _calibration_diagnostics()
    if "-k" in release_id:
        diagnostics["target_registry"]["country"] = "uk"
        diagnostics["target_surface"]["n_records"] = UK_RECORD_COUNT
        diagnostics["n_records"] = UK_RECORD_COUNT
        diagnostics["effective_sample_size"] = 335_080.0
        diagnostics["top_1pct_weight_share"] = 0.01
        diagnostics["uk_diagnostics"] = {
            "schema_version": 1,
            "weights": {
                "n_records": UK_RECORD_COUNT,
                "positive_weight_records": 335_080,
                "zero_weight_records": 200_000,
                "total_weight": 335_080.0,
                "effective_sample_size": 335_080.0,
                "ess_fraction": 335_080 / UK_RECORD_COUNT,
                "median_positive_weight": 1.0,
                "max_weight": 1.0,
                "max_to_median_positive_weight": 1.0,
                "top_1pct_weight_share": 0.01,
            },
            "zero_weight_rows_by_stratum": [
                {
                    "stratum": {"household_is_spi_synthetic": False},
                    "rows": 335_080,
                    "positive_weight_rows": 335_080,
                    "zero_weight_rows": 0,
                    "weight_sum": 335_080.0,
                },
                {
                    "stratum": {"household_is_spi_synthetic": True},
                    "rows": 200_000,
                    "positive_weight_rows": 0,
                    "zero_weight_rows": 200_000,
                    "weight_sum": 0.0,
                },
            ],
            "target_pass_rates_by_geography_level": [
                {
                    "geography_level": level,
                    "n_targets": TARGET_COUNT if level == "national" else 0,
                    "n_scored": TARGET_COUNT if level == "national" else 0,
                    "n_skipped": 0,
                    "n_within_10pct": TARGET_COUNT if level == "national" else 0,
                    "pass_rate": 1.0 if level == "national" else None,
                }
                for level in (
                    "national",
                    "region",
                    "country",
                    "local_authority",
                    "constituency",
                )
            ],
        }
    diagnostics_path = directory / "calibration_diagnostics.json"
    diagnostics_path.write_text(json.dumps(diagnostics))
    terminal_gate_sha: str | None = None
    if release_id.startswith("populace-uk-") and release_id.endswith(
        f"-k{UK_RECORD_COUNT}"
    ):
        terminal_payload, terminal_evidence = _gate_battery_payload(
            release_id=release_id,
            calibration_diagnostics_sha256=_sha256(diagnostics_path),
        )
        terminal_path = directory / UK_TERMINAL_GATE_REPORT_FILE
        terminal_path.write_text(json.dumps(terminal_payload))
        terminal_gate_sha = _sha256(terminal_path)
        build_manifest["terminal_gate_evidence"] = terminal_evidence
        build_manifest["gates"]["uk_terminal"] = {
            "passed": True,
            "path": UK_TERMINAL_GATE_REPORT_FILE,
            "sha256": terminal_gate_sha,
        }
    (directory / "build_manifest.json").write_text(json.dumps(build_manifest))
    manifest = _release_manifest(
        release_id,
        diagnostics_sha=_sha256(directory / "calibration_diagnostics.json"),
        terminal_gate_sha=terminal_gate_sha,
    )
    if "-k" in release_id:
        manifest.update(
            country="uk",
            year=2023,
            record_count=UK_RECORD_COUNT,
            n_records=UK_RECORD_COUNT,
        )
    if tier is not None:
        manifest["tier"] = tier
    (directory / "release_manifest.json").write_text(json.dumps(manifest))
    return directory


def _copy_real_uk_june_release(tmp_path: Path) -> Path:
    """Copy the semantic-real June JSONs sourced at df82567.

    The committed fixtures retain all 149 targets from
    ``policyengine-uk-data@df82567f598990b476cf0c26fe8f9bc7a06ddde1``.
    Only JSON whitespace is trimmed; the release manifest diagnostics digest
    is refreshed for those minified bytes. Original source hashes were
    build ``630b05bc...``, diagnostics ``80b98127...``, and release
    ``687c5c19...``.
    """

    directory = tmp_path / "releases" / UK_RELEASE_ID
    shutil.copytree(UK_JUNE_FIXTURE_DIR, directory)
    return directory


#: The evidence file of each certification part in a national release.
UK_CERTIFICATION_PART_FILES = {
    "spine": "spine_gates.json",
    "calibration_seam": UK_TERMINAL_GATE_REPORT_FILE,
    "release_cut": "release_cut_gates.json",
}
UK_CERTIFICATION_SCORE_RECEIPT_FILE = "score_vs_reference.json"
UK_CERTIFICATION_REFORM_VALIDATION_FILE = "reform_validation.json"
UK_RELEASE_CERTIFICATION_FILE = "release_certification.json"


def _uk_national_certification(
    directory: Path, *, score_receipt_sha256: str | None = None
) -> dict:
    """The green certification of a national fixture directory's files.

    It records each part report's, the score receipt's and the reform
    validation's SHA-256 from the local bytes, and names the release
    manifest's national dataset as the candidate.
    """

    release = json.loads((directory / "release_manifest.json").read_text())
    dataset = release["artifacts"][release["default_datasets"]["national"]]
    if score_receipt_sha256 is None:
        score_receipt_sha256 = _sha256(directory / UK_CERTIFICATION_SCORE_RECEIPT_FILE)
    return _green_uk_certification(
        release_id=UK_NATIONAL_RELEASE_ID,
        diagnostics_sha256=_sha256(directory / "calibration_diagnostics.json"),
        part_shas={
            part: _sha256(directory / filename)
            for part, filename in UK_CERTIFICATION_PART_FILES.items()
        },
        score_receipt_sha256=score_receipt_sha256,
        reform_validation_sha256=_sha256(
            directory / UK_CERTIFICATION_REFORM_VALIDATION_FILE
        ),
        candidate_filename=dataset["path"],
        candidate_sha256=dataset["sha256"],
    )


def _write_uk_national_certification(directory: Path, certification: dict) -> None:
    """Write ``release_certification.json`` and list it, and each file it
    certifies, in the release manifest with its SHA-256."""

    (directory / UK_RELEASE_CERTIFICATION_FILE).write_text(json.dumps(certification))
    release_path = directory / "release_manifest.json"
    release = json.loads(release_path.read_text())
    for filename in (
        UK_RELEASE_CERTIFICATION_FILE,
        *UK_CERTIFICATION_PART_FILES.values(),
        UK_CERTIFICATION_SCORE_RECEIPT_FILE,
        UK_CERTIFICATION_REFORM_VALIDATION_FILE,
    ):
        entry = release["artifacts"].setdefault(
            Path(filename).stem,
            {
                "kind": "diagnostics",
                "path": filename,
                "repo_id": "policyengine/populace-uk-private",
                "revision": UK_EXACT_K_RELEASE_ID,
            },
        )
        entry["sha256"] = _sha256(directory / filename)
    release_path.write_text(json.dumps(release))


def _write_uk_national_release_dir(tmp_path: Path) -> Path:
    """Build the national fixture from the green exact-k shape.

    The national release publishes each build into its own folder, so the
    fixture's manifests name the release and the build in that layout. The
    certification names the release manifest's national dataset, and the
    release manifest lists the certification and each file it certifies with
    its SHA-256.
    """

    directory = _write_uk_release_dir(tmp_path, UK_EXACT_K_RELEASE_ID, tier="frs")
    national = directory.with_name(UK_NATIONAL_RELEASE_ID)
    directory.replace(national)

    # The certification records the evidence copies' SHA-256 digests: the
    # seam report already sits in the directory (terminal_gates.json from the
    # exact-k shape); the other three are written here so every recorded
    # digest binds to a real local file.
    (national / "spine_gates.json").write_text(json.dumps({"fixture": "spine"}))
    (national / "release_cut_gates.json").write_text(
        json.dumps({"fixture": "release_cut"})
    )
    (national / UK_CERTIFICATION_SCORE_RECEIPT_FILE).write_text(
        json.dumps({"fixture": "score"})
    )
    (national / UK_CERTIFICATION_REFORM_VALIDATION_FILE).write_text(
        json.dumps({"fixture": "reform_validation"})
    )
    _write_uk_national_certification(national, _uk_national_certification(national))
    return to_build_folder_layout(national, build=UK_NATIONAL_BUILD)


def _rewrite_exact_k_fixture_to_two_records(directory: Path) -> None:
    """Reproduce Sol's internally consistent k535080/n_records=2 probe."""

    build_path = directory / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["n_records"] = 2
    build_path.write_text(json.dumps(build))

    diagnostics = json.loads((directory / "calibration_diagnostics.json").read_text())
    diagnostics["n_records"] = 2
    diagnostics["target_surface"]["n_records"] = 2
    diagnostics["effective_sample_size"] = 1.0
    diagnostics["top_1pct_weight_share"] = 1.0
    weights = diagnostics["uk_diagnostics"]["weights"]
    weights.update(
        n_records=2,
        positive_weight_records=1,
        zero_weight_records=1,
        total_weight=1.0,
        effective_sample_size=1.0,
        ess_fraction=0.5,
        top_1pct_weight_share=1.0,
    )
    positive, zero = diagnostics["uk_diagnostics"]["zero_weight_rows_by_stratum"]
    positive.update(rows=1, positive_weight_rows=1, zero_weight_rows=0, weight_sum=1.0)
    zero.update(rows=1, positive_weight_rows=0, zero_weight_rows=1, weight_sum=0.0)
    _write_json_and_refresh_manifest_hash(
        directory,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    release_path = directory / "release_manifest.json"
    release = json.loads(release_path.read_text())
    release["record_count"] = 2
    release["n_records"] = 2
    release_path.write_text(json.dumps(release))


def _split_microdata_artifact_entry(release_id: str, key: str) -> dict:
    return {
        "kind": (
            "state_microdata"
            if key.startswith("states/")
            else "congressional_district_microdata"
        ),
        "path": f"{key}.h5",
        "repo_id": "policyengine/populace-us",
        "revision": release_id,
        "sha256": "7" * 64,
    }


def test_a_complete_release_passes(release_dir: Path) -> None:
    validate_release_dir(release_dir)


def test_us_release_rejects_bad_critical_target_fit(release_dir: Path) -> None:
    diagnostics = _calibration_diagnostics()
    target = next(
        row
        for row in diagnostics["targets"]
        if row["name"] == "irs_soi.ty2022.historic_table_2.us.all."
        "income_tax_liability_amount@2024"
    )
    target["final_estimate"] = 735_173_331_468.564
    target["relative_error"] = -0.6508063496056629
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert (
        "federal income tax after nonrefundable credits (Form 1040 line 22)" in failures
    )
    assert "relative_error=-0.650806" in failures


def test_us_release_recomputes_critical_target_fit(release_dir: Path) -> None:
    diagnostics = _calibration_diagnostics()
    target = next(
        row
        for row in diagnostics["targets"]
        if row["name"] == "irs_soi.ty2022.historic_table_2.us.all."
        "income_tax_liability_amount@2024"
    )
    target["final_estimate"] = 735_173_331_468.564
    target["relative_error"] = 0.0
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "stale relative_error" in failures
    assert "relative_error=-0.650806" in failures


def test_us_release_rejects_bad_ctc_fit(release_dir: Path) -> None:
    diagnostics = _calibration_diagnostics()
    target = next(
        row
        for row in diagnostics["targets"]
        if row["name"] == "irs_soi.ty2022.historic_table_2.us.all.ctc_amount@2024"
    )
    ctc_target = 82_863_353_000.0
    ctc_final = 132_511_000_000.0
    target["final_estimate"] = ctc_final
    target["relative_error"] = (ctc_final - ctc_target) / ctc_target
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "Child Tax Credit amount" in failures
    assert "relative_error=0.599151" in failures


@pytest.mark.parametrize(
    "deduction",
    DEDUCTION_CRITICAL_TARGETS,
    ids=lambda row: row[4],
)
def test_us_release_rejects_bad_deduction_fit(
    release_dir: Path, deduction: tuple
) -> None:
    diagnostics = _calibration_diagnostics()
    deduction_name, _, deduction_target, _, target_role = deduction
    target = next(
        row for row in diagnostics["targets"] if row["name"] == deduction_name
    )
    bad_final = deduction_target * 1.5
    target["final_estimate"] = bad_final
    target["relative_error"] = (bad_final - deduction_target) / deduction_target
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert deduction_name in failures
    expected_cap = {
        "salt_deduction_total": 0.1,
        # 2026-07-22 adjudication: relaxed to the 0.25 broad-fit bound while
        # the #462 loss-contract alignment lands (see the register comment).
        "medical_expense_deduction_total": 0.25,
        # microcosm#511: interim 0.20 while the donor-side E19200 concept
        # carve (microcosm#515) lands (see the register comment).
        "soi_fiscal_distribution": 0.2,
    }.get(target_role, 0.15)
    assert f"exceeding {expected_cap}" in failures


def test_us_release_ignores_congressional_district_layout_critical_fit(
    release_dir: Path,
) -> None:
    diagnostics = _calibration_diagnostics()
    salt_target = next(
        row
        for row in diagnostics["targets"]
        if row["name"] == "irs_soi.ty2022.historic_table_2.us.all."
        "limited_state_local_taxes_amount@2024"
    )
    cd_layout_target = dict(salt_target)
    cd_layout_target["name"] = (
        "irs_soi.ty2023.congressional_district_2022.all_returns.us."
        "limited_state_local_taxes_amount@2024"
    )
    cd_layout_target["target_name"] = cd_layout_target["name"].removesuffix("@2024")
    cd_layout_target["target"] = 250_437_565_000.0
    cd_layout_target["compiled_target"] = 250_437_565_000.0
    cd_layout_target["final_estimate"] = 130_722_333_208.88704
    cd_layout_target["relative_error"] = (
        cd_layout_target["final_estimate"] - cd_layout_target["target"]
    ) / cd_layout_target["target"]
    cd_layout_target["metadata"] = {
        **salt_target["metadata"],
        "ledger_source_record_id": cd_layout_target["target_name"],
        "ledger_layout_groupby_dimension": "irs_soi.congressional_district",
        "ledger_layout_groupby_value_id": "us",
        "target_role": "salt_deduction_total",
    }
    diagnostics["targets"].append(cd_layout_target)
    diagnostics["target_surface"]["n_targets"] += 1
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )
    source_coverage = json.loads(
        (release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).read_text()
    )
    source_coverage["fiscal_target_sources"]["irs_soi"]["target_count"] += 1
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename=US_SOURCE_COVERAGE_DIAGNOSTICS_FILE,
        artifact_key="us_source_coverage",
        payload=source_coverage,
    )
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    build_manifest["calibration"]["target_surface"]["n_targets"] += 1
    (release_dir / "build_manifest.json").write_text(json.dumps(build_manifest))

    validate_release_dir(release_dir)


@pytest.mark.parametrize(
    "deduction",
    DEDUCTION_CRITICAL_TARGETS,
    ids=lambda row: row[4],
)
def test_us_release_rejects_deduction_improvement_past_absolute_gate(
    release_dir: Path, deduction: tuple
) -> None:
    diagnostics = _calibration_diagnostics()
    deduction_name, _, deduction_target, _, target_role = deduction
    target = next(
        row for row in diagnostics["targets"] if row["name"] == deduction_name
    )
    # Past each row's own absolute cap (medical sits at the adjudicated 0.25
    # bound, 2026-07-22; mortgage at the interim 0.20, microcosm#511): even
    # improving on the incumbent never passes it.
    overshoot = (
        1.30
        if target_role in {"medical_expense_deduction_total", "soi_fiscal_distribution"}
        else 1.20
    )
    current_final = deduction_target * overshoot
    target["final_estimate"] = current_final
    target["relative_error"] = (current_final - deduction_target) / deduction_target
    diagnostics["build"] = {
        "incumbent_diagnostics": {
            "path": "calibration_diagnostics.json",
            "sha256": "a" * 64,
            "critical_targets": {
                target["name"]: {
                    "target": deduction_target,
                    "final_estimate": deduction_target * 3.0,
                    "relative_error": 2.0,
                }
            },
        }
    }
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert deduction_name in failures
    expected_rel = (
        "relative_error=0.3"
        if target_role in {"medical_expense_deduction_total", "soi_fiscal_distribution"}
        else "relative_error=0.2"
    )
    assert expected_rel in failures


def test_us_release_allows_bad_ctc_fit_when_it_improves_incumbent(
    release_dir: Path,
) -> None:
    diagnostics = _calibration_diagnostics()
    target = next(
        row
        for row in diagnostics["targets"]
        if row["name"] == "irs_soi.ty2022.historic_table_2.us.all.ctc_amount@2024"
    )
    ctc_target = 82_863_353_000.0
    ctc_final = 99_282_300_000.0
    target["final_estimate"] = ctc_final
    target["relative_error"] = (ctc_final - ctc_target) / ctc_target
    diagnostics["build"] = {
        "incumbent_diagnostics": {
            "path": "calibration_diagnostics.json",
            "sha256": "a" * 64,
            "critical_targets": {
                target["name"]: {
                    "target": ctc_target,
                    "final_estimate": 134_904_000_000.0,
                    "relative_error": (134_904_000_000.0 - ctc_target) / ctc_target,
                }
            },
        }
    }
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    validate_release_dir(release_dir)


def test_us_release_without_incumbent_rows_refuses_a_miss_the_allowance_passes(
    release_dir: Path,
) -> None:
    """The CTC miss the test above passes on its incumbent rows: a build that
    records no incumbent diagnostics, as every build since 2.1 · 5 does, gets
    no allowance, so its 19.8% miss against the register's 0.15 is refused."""
    diagnostics = _calibration_diagnostics()
    target = next(
        row
        for row in diagnostics["targets"]
        if row["name"] == "irs_soi.ty2022.historic_table_2.us.all.ctc_amount@2024"
    )
    ctc_target = 82_863_353_000.0
    ctc_final = 99_282_300_000.0
    target["final_estimate"] = ctc_final
    target["relative_error"] = (ctc_final - ctc_target) / ctc_target
    assert "incumbent_diagnostics" not in diagnostics.get("build", {})
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert target["name"] in failures
    assert "exceeding 0.15" in failures


def test_us_release_rejects_incumbent_improvement_past_hard_stop(
    release_dir: Path,
) -> None:
    diagnostics = _calibration_diagnostics()
    target = next(
        row
        for row in diagnostics["targets"]
        if row["name"] == "irs_soi.ty2022.historic_table_2.us.all.ctc_amount@2024"
    )
    ctc_target = 82_863_353_000.0
    ctc_final = ctc_target * 1.26
    target["final_estimate"] = ctc_final
    target["relative_error"] = (ctc_final - ctc_target) / ctc_target
    diagnostics["build"] = {
        "incumbent_diagnostics": {
            "path": "calibration_diagnostics.json",
            "sha256": "a" * 64,
            "critical_targets": {
                target["name"]: {
                    "target": ctc_target,
                    "final_estimate": 134_904_000_000.0,
                    "relative_error": (134_904_000_000.0 - ctc_target) / ctc_target,
                }
            },
        }
    }
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "Child Tax Credit amount" in failures
    assert "relative_error=0.26" in failures
    assert "improvement_hard_stop=0.25" in failures


def test_us_release_rejects_mortgage_amount_improvement_inside_hard_stop(
    release_dir: Path,
) -> None:
    # microcosm#511: the interim 0.20 mortgage cap is unconditional. A miss in
    # the 0.20-0.25 band with an improving incumbent is exactly where the
    # incumbent-improvement escape would fire if the register entry ever
    # regressed to allow_incumbent_improvement=True, so pin that band.
    mortgage_name = (
        "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
        "home_mortgage_interest_amount@2024"
    )
    diagnostics = _calibration_diagnostics()
    target = next(row for row in diagnostics["targets"] if row["name"] == mortgage_name)
    mortgage_target = 186_310_104_604.0
    mortgage_final = mortgage_target * 1.225
    target["final_estimate"] = mortgage_final
    target["relative_error"] = (mortgage_final - mortgage_target) / mortgage_target
    diagnostics["build"] = {
        "incumbent_diagnostics": {
            "path": "calibration_diagnostics.json",
            "sha256": "a" * 64,
            "critical_targets": {
                target["name"]: {
                    "target": mortgage_target,
                    # The certified O-1 shipped state: worse than the new
                    # +22.5%, so this is a genuine improvement.
                    "final_estimate": 241_268_995_041.0,
                    "relative_error": (241_268_995_041.0 - mortgage_target)
                    / mortgage_target,
                }
            },
        }
    }
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert mortgage_name in failures
    assert "home mortgage interest deduction amount" in failures
    assert "relative_error=0.225" in failures
    assert "exceeding 0.2" in failures


def test_us_release_rejects_bad_mortgage_returns_fit(release_dir: Path) -> None:
    # microcosm#511: the paired returns row carries the standard 0.15 cap.
    returns_name = (
        "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
        "home_mortgage_interest_returns@2024"
    )
    diagnostics = _calibration_diagnostics()
    target = next(row for row in diagnostics["targets"] if row["name"] == returns_name)
    returns_target = 11_644_348.0
    returns_final = returns_target * 1.2
    target["final_estimate"] = returns_final
    target["relative_error"] = (returns_final - returns_target) / returns_target
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert returns_name in failures
    assert "home mortgage interest deduction returns" in failures
    assert "exceeding 0.15" in failures


def test_us_release_requires_mortgage_returns_row(release_dir: Path) -> None:
    # microcosm#511: the returns requirement is required-present on its own,
    # not just as a rider on the amount row.
    returns_name = (
        "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
        "home_mortgage_interest_returns@2024"
    )
    diagnostics = _calibration_diagnostics()
    diagnostics["targets"] = [
        row for row in diagnostics["targets"] if row["name"] != returns_name
    ]
    diagnostics["target_surface"]["n_targets"] = len(diagnostics["targets"])
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )
    build_manifest = _build_manifest()
    build_manifest["calibration"]["target_surface"]["n_targets"] = len(
        diagnostics["targets"]
    )
    build_manifest["calibration"]["target_registry"]["n_specs"] = len(
        diagnostics["targets"]
    )
    (release_dir / "build_manifest.json").write_text(json.dumps(build_manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "home_mortgage_interest_returns" in failures
    assert "home mortgage interest deduction returns" in failures


def test_us_release_rejects_incumbent_improvement_with_mismatched_target(
    release_dir: Path,
) -> None:
    diagnostics = _calibration_diagnostics()
    target = next(
        row
        for row in diagnostics["targets"]
        if row["name"] == "irs_soi.ty2022.historic_table_2.us.all.ctc_amount@2024"
    )
    ctc_target = 82_863_353_000.0
    ctc_final = 99_282_300_000.0
    target["final_estimate"] = ctc_final
    target["relative_error"] = (ctc_final - ctc_target) / ctc_target
    diagnostics["build"] = {
        "incumbent_diagnostics": {
            "path": "calibration_diagnostics.json",
            "sha256": "a" * 64,
            "critical_targets": {
                target["name"]: {
                    "target": ctc_target + 1_000_000_000.0,
                    "final_estimate": 134_904_000_000.0,
                    "relative_error": 0.0,
                }
            },
        }
    }
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "does not match current target" in failures
    assert "Child Tax Credit amount" in failures


def test_us_release_requires_critical_targets(release_dir: Path) -> None:
    diagnostics = _calibration_diagnostics()
    diagnostics["targets"] = [
        row
        for row in diagnostics["targets"]
        if row["name"] != "ssa_supplement.cy2024.oasdi_ssi_payments."
        "social_security_benefits.payment_amount@2024"
    ]
    diagnostics["target_surface"]["n_targets"] = len(diagnostics["targets"])
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )
    source_coverage = _source_coverage_diagnostics()
    source_coverage["fiscal_target_sources"].pop("ssa")
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename=US_SOURCE_COVERAGE_DIAGNOSTICS_FILE,
        artifact_key="us_source_coverage",
        payload=source_coverage,
    )
    build_manifest = _build_manifest()
    build_manifest["calibration"]["target_surface"]["n_targets"] = len(
        diagnostics["targets"]
    )
    (release_dir / "build_manifest.json").write_text(json.dumps(build_manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "social_security_benefits" in failures


@pytest.mark.parametrize(
    "deduction",
    DEDUCTION_CRITICAL_TARGETS,
    ids=lambda row: row[4],
)
def test_us_release_requires_direct_deduction_targets(
    release_dir: Path, deduction: tuple
) -> None:
    diagnostics = _calibration_diagnostics()
    deduction_name, _, _, _, target_role = deduction
    diagnostics["targets"] = [
        row for row in diagnostics["targets"] if row["name"] != deduction_name
    ]
    diagnostics["target_surface"]["n_targets"] = len(diagnostics["targets"])
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )
    build_manifest = _build_manifest()
    build_manifest["calibration"]["target_surface"]["n_targets"] = len(
        diagnostics["targets"]
    )
    build_manifest["calibration"]["target_registry"]["n_specs"] = len(
        diagnostics["targets"]
    )
    (release_dir / "build_manifest.json").write_text(json.dumps(build_manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    expected_requirement = {
        # microcosm#511: the mortgage row's production role is the generic
        # soi_fiscal_distribution; its requirement id is name-derived.
        "soi_fiscal_distribution": "home_mortgage_interest_amount",
    }.get(target_role, target_role.replace("_total", "_amount"))
    assert expected_requirement in failures


@pytest.mark.parametrize("filename", required_release_files(RELEASE_ID))
def test_each_required_file_is_named_when_missing(
    release_dir: Path, filename: str
) -> None:
    (release_dir / filename).unlink()
    with pytest.raises(ReleaseContractError, match=filename):
        validate_release_dir(release_dir)


def test_real_june_release_validates_with_legacy_schema_and_selector_shapes(
    tmp_path: Path,
) -> None:
    directory = _copy_real_uk_june_release(tmp_path)
    diagnostics = json.loads((directory / "calibration_diagnostics.json").read_text())

    validate_release_dir(directory)
    assert diagnostics["schema_version"] == 2
    assert len(diagnostics["targets"]) == 149
    assert all("aggregation" in row for row in diagnostics["targets"])
    assert all("measure" not in row for row in diagnostics["targets"])
    assert all("filter" not in row for row in diagnostics["targets"])
    assert US_SOURCE_COVERAGE_DIAGNOSTICS_FILE not in required_release_files(
        UK_RELEASE_ID
    )


def test_uk_national_release_dir_validates(tmp_path: Path) -> None:
    validate_release_dir(_write_uk_national_release_dir(tmp_path))


def test_uk_national_release_requires_uk_diagnostics(tmp_path: Path) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    diagnostics_path = directory / "calibration_diagnostics.json"
    diagnostics = json.loads(diagnostics_path.read_text())
    diagnostics.pop("uk_diagnostics")
    diagnostics_path.write_text(json.dumps(diagnostics))

    with pytest.raises(ReleaseContractError, match="require a 'uk_diagnostics'"):
        validate_release_dir(directory)


def test_uk_national_release_requires_policyengine_uk_runtime(
    tmp_path: Path,
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    build_path = directory / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["runtime"].pop("policyengine-uk")
    build_path.write_text(json.dumps(build))

    with pytest.raises(ReleaseContractError, match="runtime.policyengine-uk"):
        validate_release_dir(directory)


def test_uk_national_release_requires_policyengine_uk_model_pin(
    tmp_path: Path,
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    release_path = directory / "release_manifest.json"
    release = json.loads(release_path.read_text())
    release["built_with_model_package"]["name"] = "policyengine-us"
    release_path.write_text(json.dumps(release))

    with pytest.raises(
        ReleaseContractError,
        match="built_with_model_package.name.*policyengine-uk",
    ):
        validate_release_dir(directory)


@pytest.mark.parametrize(
    ("release_id", "publishes"),
    [
        (UK_NATIONAL_RELEASE_ID, True),
        ("microcosm-uk-2024-25-dense", True),
        # No registry entry names a UK local-area release (microcosm#1586).
        ("microcosm-uk-2024-25-local-k55000", False),
        (US_NATIONAL_RELEASE, True),
        (US_LOCAL_RELEASE, True),
        (US_RECEIPT_DONOR_RELEASE, True),
        (US_EVIDENCE_RELEASE, True),
        (US_ANNUAL_RELEASE, True),
        (US_LOCAL_ANNUAL_RELEASE, True),
        # A US build ID names a build, not a release; its tagged layout stays
        # for the builds that keep only their tag.
        (RELEASE_ID, False),
        ("populace-us-2024-buildo-acs-local-abc1234-20260723T000000Z", False),
        # Spec-engine build IDs share the release names' prefix.
        ("microcosm-us-2024-stacked-abc1234-20261101T000000Z", False),
        (UK_RELEASE_ID, False),
        (UK_EXACT_K_RELEASE_ID, False),
        ("microcosm-uk-2024-25-local-k0", False),
    ],
)
def test_publishes_to_build_folder_names_the_uk_and_us_releases(
    release_id: str, publishes: bool
) -> None:
    assert contract.publishes_to_build_folder(release_id) is publishes


def test_the_us_releases_have_their_roles_and_dataset_files() -> None:
    """The US repository's six releases, each with its role in
    ``releases.json`` and the dataset file its new builds declare: national
    builds of every kind in the default release, ACS builds in the local
    release, and receipt-qualified donors, evidence-tier builds, annual
    projections of a national build and annual projections of a local-area
    build in releases of their own, which are never the default."""
    assert contract.US_RELEASES == {
        US_NATIONAL_RELEASE: "national",
        US_LOCAL_RELEASE: "local_area",
        US_RECEIPT_DONOR_RELEASE: "national",
        US_EVIDENCE_RELEASE: "national",
        US_ANNUAL_RELEASE: "national",
        US_LOCAL_ANNUAL_RELEASE: "local_area",
    }
    assert contract.US_ANNUAL_RELEASE_ID == US_ANNUAL_RELEASE
    assert contract.US_LOCAL_ANNUAL_RELEASE_ID == US_LOCAL_ANNUAL_RELEASE
    assert contract.US_ANNUAL_BASE_RELEASES == {
        US_ANNUAL_RELEASE: US_NATIONAL_RELEASE,
        US_LOCAL_ANNUAL_RELEASE: US_LOCAL_RELEASE,
    }
    assert contract.US_RELEASE_DATASET_FILES == {
        US_NATIONAL_RELEASE: "microcosm_us_2024.h5",
        US_LOCAL_RELEASE: "microcosm_us_2024_acs_local.h5",
        US_RECEIPT_DONOR_RELEASE: "microcosm_us_2024_receipt_qualified.h5",
        US_EVIDENCE_RELEASE: "microcosm_us_2024.h5",
        US_ANNUAL_RELEASE: "microcosm_us_2024.h5",
        US_LOCAL_ANNUAL_RELEASE: "microcosm_us_2024_acs_local.h5",
    }
    # An annual build's base-year H5 keeps its base build's file name, which
    # is the old one for a build the switch moved.
    assert contract.US_ANNUAL_BASE_DATASET_FILES == (
        "microcosm_us_2024.h5",
        "populace_us_2024.h5",
    )
    assert contract.US_LOCAL_ANNUAL_BASE_DATASET_FILES == (
        "microcosm_us_2024_acs_local.h5",
        "populace_us_2024_acs_local.h5",
    )
    assert set(contract.US_RELEASES.values()) <= set(contract.RELEASE_ROLES.values())
    assert not hasattr(contract, "PROPOSED_US_RELEASES")


@pytest.mark.parametrize(
    ("release_id", "is_us"),
    [
        (US_NATIONAL_RELEASE, True),
        (US_LOCAL_RELEASE, True),
        (US_RECEIPT_DONOR_RELEASE, True),
        (US_EVIDENCE_RELEASE, True),
        (US_ANNUAL_RELEASE, True),
        (US_LOCAL_ANNUAL_RELEASE, True),
        (RELEASE_ID, True),
        ("populace-us-2024-buildo-acs-local-abc1234-20260723T000000Z", True),
        ("microcosm-us-2024-stacked-abc1234-20261101T000000Z", False),
        (UK_NATIONAL_RELEASE_ID, False),
        (UK_RELEASE_ID, False),
    ],
)
def test_is_us_release_names_the_us_releases_and_tagged_us_builds(
    release_id: str, is_us: bool
) -> None:
    assert contract.is_us_release(release_id) is is_us


def _as_us_build_folder_release(
    release_dir: Path, *, release: str = US_NATIONAL_RELEASE, build: str = RELEASE_ID
) -> Path:
    """Retarget the US fixture to a US release in the build-folder layout.

    The directory is named after the release and the build is ``build``, the
    fixture's ID by default. The dataset and calibration weights carry the
    new ``microcosm_`` file names and keys that new US builds declare.
    """
    moved = release_dir.with_name(release)
    release_dir.rename(moved)
    renamed = {
        "populace_us_2024": "microcosm_us_2024",
        "populace_us_2024_calibration": "microcosm_us_2024_calibration",
    }
    manifest_path = moved / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    artifacts = {}
    for key, entry in manifest["artifacts"].items():
        if key in renamed:
            entry = {**entry, "path": entry["path"].replace("populace_", "microcosm_")}
        artifacts[renamed.get(key, key)] = entry
    manifest["artifacts"] = artifacts
    manifest["default_datasets"] = {"national": "microcosm_us_2024"}
    manifest_path.write_text(json.dumps(manifest))
    build_path = moved / "build_manifest.json"
    build_manifest = json.loads(build_path.read_text())
    for section in ("dataset", "calibration"):
        if isinstance(build_manifest.get(section), dict):
            build_manifest[section]["filename"] = build_manifest[section][
                "filename"
            ].replace("populace_", "microcosm_")
    build_path.write_text(json.dumps(build_manifest))
    return to_build_folder_layout(moved, build=build)


def _rewrite_release_manifest(release_dir: Path, rewrite) -> None:
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    rewrite(manifest)
    manifest_path.write_text(json.dumps(manifest))


def test_a_us_national_build_folder_release_validates(release_dir: Path) -> None:
    national = _as_us_build_folder_release(release_dir)
    write_us_release_certification(national)

    assert _contract_failures(national) == []


# --- The shared certification record of a US build (tracker task 7b · 6) ---
#
# Certification writes release_certification.json into each US national and
# evidence build's folder, and the release manifest lists it. A build
# certified before the record existed carries a 'certification' block in
# both manifests instead, which the contract accepts until no such build
# remains.

OTHER_US_BUILD = "populace-us-2024-0000000-20260101"


def _add_old_certification_block(directory: Path, manifest: str) -> None:
    """Add the block the US builder wrote into each manifest before the
    shared record replaced it."""
    _rewrite_document(
        directory / manifest,
        lambda document: document.update(
            certification={
                "tier": "certified",
                "code": {
                    "repository": "PolicyEngine/microcosm",
                    "git_commit": GIT_COMMIT,
                    "git_dirty": False,
                },
                "build_commit": GIT_COMMIT,
                "changed_since_build": [],
                "build_record": {"build": RELEASE_ID, "sha256": "e" * 64},
            }
        ),
    )


def test_a_us_national_release_without_a_certification_is_refused(
    release_dir: Path,
) -> None:
    national = _as_us_build_folder_release(release_dir)

    failures = _contract_failures(national)

    assert any(
        failure.startswith("release_certification.json is missing")
        for failure in failures
    ), failures


def test_a_us_build_certified_before_the_record_carries_the_block_in_both_manifests(
    release_dir: Path,
) -> None:
    national = _as_us_build_folder_release(release_dir)

    _add_old_certification_block(national, "build_manifest.json")
    assert any(
        failure.startswith("release_certification.json is missing")
        for failure in _contract_failures(national)
    )
    _add_old_certification_block(national, "release_manifest.json")
    assert _contract_failures(national) == []


def _uk_part_of_a_record() -> dict:
    return {
        "candidate_name": "microcosm_uk_2024_25",
        "parent_spine": {"sha256": "8" * 64},
        "since_baseline": {},
        "parts": {},
        "spec": {},
        "doctrine": {},
        "diagnostics_sha256": "a" * 64,
        "score_evaluation": {},
        "exclusions_evaluated_on": "2026-12-07",
    }


def _certify_as_uk(record: dict) -> None:
    record["country"] = "uk"
    del record["us"]
    record["uk"] = _uk_part_of_a_record()


def _write_an_unlisted_check(directory: Path, record: dict) -> None:
    (directory / "unlisted_check.json").write_text("{}")
    record["checks"]["unlisted_check"] = {
        "filename": "unlisted_check.json",
        "sha256": _sha256(directory / "unlisted_check.json"),
    }


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            lambda directory, record: record.update(build=OTHER_US_BUILD),
            f"build {OTHER_US_BUILD!r} is not the build the manifests name",
        ),
        (
            lambda directory, record: record.update(release=US_ANNUAL_RELEASE),
            f"release {US_ANNUAL_RELEASE!r} is not the release under validation",
        ),
        (
            lambda directory, record: _certify_as_uk(record),
            "country 'uk' is not the release's country ('us')",
        ),
        (
            lambda directory, record: record.update(
                tier="evidence",
                us={
                    **record["us"],
                    "evidence_failure_owners": US_EVIDENCE_FAILURE_OWNERS,
                },
            ),
            f"tier 'evidence' is not the tier of {US_NATIONAL_RELEASE!r} ('certified')",
        ),
        (
            lambda directory, record: record["dataset"].update(sha256="0" * 64),
            "dataset.sha256 must equal the release manifest's national dataset",
        ),
        (
            lambda directory, record: record["checks"]["us_source_coverage"].update(
                sha256="0" * 64
            ),
            "does not match the certification's checks.us_source_coverage.sha256",
        ),
        (
            lambda directory, record: record["checks"]["us_source_coverage"].update(
                sha256="0" * 64
            ),
            "release_manifest.json lists 'us_source_coverage.json' with a sha256 "
            "digest other than the one release_certification.json records",
        ),
        (
            _write_an_unlisted_check,
            "release_manifest.json must list 'unlisted_check.json'",
        ),
        (
            lambda directory, record: record["checks"].update(
                absent={"filename": "absent.json", "sha256": "1" * 64}
            ),
            "records checks.absent but the release directory is missing 'absent.json'",
        ),
        (
            lambda directory, record: record["checks"].update(
                source_coverage=record["checks"].pop("us_source_coverage")
            ),
            "checks.source_coverage names 'us_source_coverage.json', which "
            "release_manifest.json lists under 'us_source_coverage'",
        ),
        (
            lambda directory, record: record.update(certified=False),
            "release_certification.json certified must be true",
        ),
        (
            lambda directory, record: record.pop("us"),
            "missing ['us']",
        ),
    ],
    ids=[
        "build",
        "release",
        "country",
        "tier",
        "dataset",
        "check_file_bytes",
        "check_listing",
        "unlisted_check",
        "missing_check_file",
        "check_key",
        "certified",
        "fields",
    ],
)
def test_a_us_record_must_describe_its_release(
    release_dir: Path, change, expected: str
) -> None:
    national = _as_us_build_folder_release(release_dir)
    write_us_release_certification(national, lambda record: change(national, record))

    failures = _contract_failures(national)

    assert any(expected in failure for failure in failures), failures


def test_the_build_checks_record_every_override_the_certification_record_lists(
    release_dir: Path,
) -> None:
    """Certification gives the build checks the overrides it records, and
    upload, which runs those checks for a build whose certification's checks
    refused it, records them with its own, so the build manifest's
    build_checks list every override the build was given. The build checks
    run the contract before they write their record, so a build manifest
    without one is not compared."""
    national = _as_us_build_folder_release(release_dir)
    write_us_release_certification(
        national, lambda record: record.update(overrides=["--allow-missing-staging"])
    )
    assert _contract_failures(national) == []

    def record_the_build_checks(overrides: list[str]):
        def update(manifest: dict) -> None:
            manifest["build_checks"] = {
                "schema_version": 1,
                "build": manifest["build"],
                "command": "microcosm-publish-release-build",
                "overrides": overrides,
            }

        return update

    _rewrite_document(national / "build_manifest.json", record_the_build_checks([]))
    failures = _contract_failures(national)
    assert len(failures) == 1, failures
    assert (
        "build_manifest.json build_checks.overrides lacks --allow-missing-staging, "
        "which release_certification.json lists"
    ) in failures[0]

    _rewrite_document(
        national / "build_manifest.json",
        record_the_build_checks(
            ["--allow-incomplete-reform-validation", "--allow-missing-staging"]
        ),
    )
    assert _contract_failures(national) == []


def test_a_us_record_must_name_each_check_report_the_release_lists(
    release_dir: Path,
) -> None:
    """The release manifest lists each check report of the US check set that
    the build wrote, and the record names every one, under the same artifact
    key with the same file name; the listing check holds it to the same
    SHA-256."""
    national = _as_us_build_folder_release(release_dir)
    write_us_release_certification(
        national, lambda record: record["checks"].pop("us_source_coverage")
    )

    assert _contract_failures(national) == [
        "release_certification.json checks must name 'us_source_coverage', the "
        "check report release_manifest.json lists as 'us_source_coverage.json': "
        "a US record names every check report of the US check set that the "
        "release ships."
    ]


def _list_a_reform_validation(directory: Path) -> None:
    """Ship reform validation, as a US build that ran it does: the file, and
    the release manifest's entry for it under its artifact key."""
    path = directory / "reform_validation.json"
    path.write_text("{}")

    def list_it(manifest: dict) -> None:
        entry = dict(manifest["artifacts"]["us_source_coverage"])
        entry.update(path=path.name, sha256=_sha256(path))
        if "role" in entry:
            entry["role"] = "reform_validation"
        manifest["artifacts"]["reform_validation"] = entry

    _rewrite_release_manifest(directory, list_it)


def test_a_us_record_must_name_the_reform_validation_the_release_lists(
    release_dir: Path,
) -> None:
    national = _as_us_build_folder_release(release_dir)
    _list_a_reform_validation(national)
    write_us_release_certification(
        national, lambda record: record.update(reform_validation=None)
    )

    assert _contract_failures(national) == [
        "release_certification.json reform_validation must name "
        "'reform_validation.json', which release_manifest.json lists; got None."
    ]


def _list_a_comparison_scorecard(directory: Path) -> None:
    """Ship the comparison's scorecard, as a US build that certification
    scored against a build of the national release does (microcosm#1889):
    the file, and the release manifest's entry for it under its artifact
    key."""
    path = directory / "us_certification_comparison.json"
    path.write_text("{}")

    def list_it(manifest: dict) -> None:
        entry = dict(manifest["artifacts"]["us_source_coverage"])
        entry.update(path=path.name, sha256=_sha256(path))
        if "role" in entry:
            entry["role"] = "us_certification_comparison"
        manifest["artifacts"]["us_certification_comparison"] = entry

    _rewrite_release_manifest(directory, list_it)


def test_a_us_record_names_the_comparison_scorecard_the_release_lists(
    release_dir: Path,
) -> None:
    """The record names the scorecard in its comparison, never in checks."""
    national = _as_us_build_folder_release(release_dir)
    _list_a_comparison_scorecard(national)
    record = write_us_release_certification(national)

    assert "us_certification_comparison" not in record["checks"]
    assert _contract_failures(national) == []


def test_a_us_record_must_name_the_comparison_scorecard_the_release_lists(
    release_dir: Path,
) -> None:
    national = _as_us_build_folder_release(release_dir)
    _list_a_comparison_scorecard(national)

    def drop_the_comparison(record: dict) -> None:
        record["checks"].pop("us_certification_comparison", None)
        record.update(comparison=None)
        record["us"].update(comparison_summary=None)

    write_us_release_certification(national, drop_the_comparison)

    assert _contract_failures(national) == [
        "release_certification.json comparison.report must name "
        "'us_certification_comparison.json', which release_manifest.json "
        "lists; got None."
    ]


def test_a_us_record_must_name_the_dataset_file_the_release_ships(
    release_dir: Path,
) -> None:
    """The record's dataset is the release manifest's national dataset: the
    same file name as well as the same SHA-256."""
    national = _as_us_build_folder_release(release_dir)
    manifest = json.loads((national / "release_manifest.json").read_text())
    dataset_key = manifest["default_datasets"]["national"]
    shipped = manifest["artifacts"][dataset_key]["path"]
    write_us_release_certification(
        national, lambda record: record["dataset"].update(filename="other.h5")
    )

    assert _contract_failures(national) == [
        f"release_certification.json dataset.filename must name {shipped!r}, the "
        f"release manifest's national dataset ({dataset_key!r}); got 'other.h5'."
    ]


def test_the_release_manifest_must_list_the_us_record(release_dir: Path) -> None:
    national = _as_us_build_folder_release(release_dir)
    write_us_release_certification(national)
    _rewrite_release_manifest(
        national, lambda manifest: manifest["artifacts"].pop("release_certification")
    )

    assert _contract_failures(national) == [
        "release_manifest.json must list 'release_certification.json' with its "
        "sha256 digest; the certification is bound to the release by those "
        "digests."
    ]


def test_the_contract_refuses_a_compatibility_recertification(
    release_dir: Path,
) -> None:
    """Microcosm no longer publishes US compatibility recertifications: the
    contract refuses one, with that one failure, and names policyengine.py's
    compatibility check, which replaces them."""
    national = _as_us_build_folder_release(release_dir)
    write_us_release_certification(national)
    _rewrite_release_manifest(
        national,
        lambda manifest: manifest.update(release_type="compatibility_recertification"),
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(national)

    assert len(excinfo.value.failures) == 1
    assert "scripts/bundle.py check-compatibility" in excinfo.value.failures[0]


def test_a_us_build_folder_release_must_declare_its_source_coverage(
    release_dir: Path,
) -> None:
    national = _as_us_build_folder_release(release_dir)
    _rewrite_release_manifest(
        national, lambda manifest: manifest["artifacts"].pop("us_source_coverage")
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(national)

    assert US_SOURCE_COVERAGE_DIAGNOSTICS_FILE in "\n".join(excinfo.value.failures)


def test_a_us_build_folder_release_refuses_split_microdata(release_dir: Path) -> None:
    national = _as_us_build_folder_release(release_dir)

    def add_a_state_file(manifest):
        entry = _split_microdata_artifact_entry(RELEASE_ID, "states/CA")
        entry.pop("revision", None)
        entry["role"] = "states/CA"
        manifest["artifacts"]["states/CA"] = entry

    _rewrite_release_manifest(national, add_a_state_file)

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(national)

    failures = "\n".join(excinfo.value.failures)
    assert "single national microdata artifact" in failures
    assert "states/CA" in failures


@pytest.mark.parametrize(
    "dataset_file",
    [
        # The name the builds before the switch used.
        "populace_us_2024.h5",
        # A receipt-qualified donor's dataset, which the national release
        # must never list.
        "microcosm_us_2024_receipt_qualified.h5",
    ],
)
def test_a_us_build_folder_release_must_declare_its_release_s_dataset_file(
    release_dir: Path, dataset_file: str
) -> None:
    national = _as_us_build_folder_release(release_dir)

    def rename_the_dataset(manifest):
        manifest["artifacts"]["microcosm_us_2024"]["path"] = dataset_file

    _rewrite_release_manifest(national, rename_the_dataset)

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(national)

    failures = "\n".join(excinfo.value.failures)
    assert "microcosm_us_2024.h5" in failures
    assert dataset_file in failures


def test_the_receipt_donor_release_takes_only_receipt_source_enrichments(
    release_dir: Path,
) -> None:
    """A calibrated national build that names its dataset after the donor's
    file is still not a receipt-qualified donor (review of #1571)."""
    donor = _as_us_build_folder_release(release_dir, release=US_RECEIPT_DONOR_RELEASE)

    def rename_the_dataset(manifest):
        manifest["artifacts"]["microcosm_us_2024"]["path"] = (
            "microcosm_us_2024_receipt_qualified.h5"
        )

    _rewrite_release_manifest(donor, rename_the_dataset)
    build_path = donor / "build_manifest.json"
    build_manifest = json.loads(build_path.read_text())
    build_manifest["dataset"]["filename"] = "microcosm_us_2024_receipt_qualified.h5"
    build_path.write_text(json.dumps(build_manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(donor)

    assert "receipt source enrichment" in "\n".join(excinfo.value.failures)


def test_release_roles_record_national_and_local_area() -> None:
    assert contract.RELEASE_ROLES == {
        "national_default": "national",
        "non_default_local_area": "local_area",
    }


@pytest.mark.parametrize(
    ("key", "kind", "role"),
    [
        ("microcosm_uk_2024_25", "microdata", "dataset"),
        ("microcosm_uk_2024_25_calibration", "calibration", "calibration_weights"),
        ("calibration_diagnostics", "diagnostics", "calibration_diagnostics"),
        ("release_certification", "diagnostics", "release_certification"),
    ],
)
def test_release_artifact_role_keeps_the_general_roles(
    key: str, kind: str, role: str
) -> None:
    assert contract.release_artifact_role(key, kind) == role


@pytest.mark.parametrize(
    ("key", "path", "role"),
    [
        ("orrery_schema", "graph.schema.json", "orrery_schema"),
        ("orrery_execution_overlay", "graph.execution.json", "execution_overlay"),
        (f"orrery_upstream_{'a' * 64}", f"upstream-{'a' * 64}.json", "orrery_upstream"),
    ],
)
def test_an_orrery_input_takes_the_emitter_s_role_for_its_file(
    key: str, path: str, role: str
) -> None:
    """Tracker task 3.1 · 6: a build's Orrery input takes the role a staged
    bundle gives its file, by the file's bare name, so that several upstream
    files can each be ``orrery_upstream``."""
    assert (
        contract.release_artifact_role(key, contract.ORRERY_INPUT_ARTIFACT_KIND, path)
        == role
    )


@pytest.mark.parametrize(
    "path", ["execution.evidence.json", "upstream-0123.json", "graph.schema.json.gz"]
)
def test_an_orrery_input_of_another_file_is_refused(tmp_path: Path, path: str) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    body = b"{}\n"
    (directory / path).write_bytes(body)
    release_manifest = directory / "release_manifest.json"

    def add_input(manifest: dict) -> None:
        manifest["artifacts"]["orrery_evidence"] = {
            "kind": contract.ORRERY_INPUT_ARTIFACT_KIND,
            "path": path,
            "repo_id": "policyengine/populace-uk-private",
            "sha256": hashlib.sha256(body).hexdigest(),
            "role": "orrery_schema",
        }

    _rewrite_document(release_manifest, add_input)

    assert (
        "release_manifest.json artifact 'orrery_evidence' is an Orrery input, but "
        f"its file {path!r} is not graph.schema.json, graph.execution.json or an "
        "upstream-<sha256>.json file."
    ) in _uk_national_failures(directory)


def _rewrite_document(path: Path, mutate) -> None:
    document = json.loads(path.read_text())
    mutate(document)
    path.write_text(json.dumps(document))


def _uk_national_failures(directory: Path) -> str:
    with pytest.raises(ReleaseContractError) as caught:
        validate_release_dir(directory)
    return "\n".join(caught.value.failures)


def test_uk_national_build_folder_manifests_name_the_release_and_the_build(
    tmp_path: Path,
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    release = json.loads((directory / "release_manifest.json").read_text())
    build = json.loads((directory / "build_manifest.json").read_text())

    assert (release["release"], release["build"]) == (
        UK_NATIONAL_RELEASE_ID,
        UK_NATIONAL_BUILD,
    )
    assert (build["release"], build["build"]) == (
        UK_NATIONAL_RELEASE_ID,
        UK_NATIONAL_BUILD,
    )
    validate_release_dir(directory)


def test_uk_national_build_folder_refuses_the_tagged_manifest_shape(
    tmp_path: Path,
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)

    def tagged(release: dict) -> None:
        release["build"] = {
            "build_id": UK_NATIONAL_RELEASE_ID,
            "cut_tag": f"{UK_NATIONAL_RELEASE_ID}-20260920T120000Z-deadbeef",
        }

    _rewrite_document(directory / "release_manifest.json", tagged)

    assert "'build' must be the build's name" in _uk_national_failures(directory)


@pytest.mark.parametrize("field", ["build_id", "attempt_id", "cut_tag"])
def test_uk_national_build_folder_refuses_the_retired_build_fields(
    tmp_path: Path, field: str
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    _rewrite_document(
        directory / "build_manifest.json",
        lambda build: build.update({field: UK_NATIONAL_RELEASE_ID}),
    )

    assert f"build_manifest.json carries {field!r}" in _uk_national_failures(directory)


@pytest.mark.parametrize("manifest", ["build_manifest.json", "release_manifest.json"])
def test_uk_national_build_folder_release_must_be_the_directory(
    tmp_path: Path, manifest: str
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    _rewrite_document(
        directory / manifest,
        lambda document: document.update(release="microcosm-uk-2024-25-dense"),
    )

    assert f"{manifest} 'release' is 'microcosm-uk-2024-25-dense'" in (
        _uk_national_failures(directory)
    )


@pytest.mark.parametrize("build", ["", "uk/attempt", "-attempt", 7, None])
def test_uk_national_build_folder_build_must_be_a_safe_name(
    tmp_path: Path, build: object
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    for manifest in ("build_manifest.json", "release_manifest.json"):
        _rewrite_document(
            directory / manifest, lambda document: document.update(build=build)
        )

    assert "'build' must be the build's name" in _uk_national_failures(directory)


def test_uk_national_build_folder_manifests_must_name_the_same_build(
    tmp_path: Path,
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    _rewrite_document(
        directory / "build_manifest.json",
        lambda build: build.update(
            build="uk-frs-calibration-attempt-20260101T000000Z-00000000"
        ),
    )

    assert "build_manifest.json and release_manifest.json name different builds" in (
        _uk_national_failures(directory)
    )


@pytest.mark.parametrize(
    "field", ["built_at", "built_with_core_package", "built_with_model_package"]
)
def test_uk_national_build_folder_records_build_details_at_the_top_level(
    tmp_path: Path, field: str
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    _rewrite_document(
        directory / "release_manifest.json", lambda release: release.pop(field)
    )

    assert field in _uk_national_failures(directory)


def test_uk_national_build_folder_refuses_an_artifact_revision(
    tmp_path: Path,
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)

    def pin(release: dict) -> None:
        release["artifacts"]["calibration_diagnostics"]["revision"] = "main"

    _rewrite_document(directory / "release_manifest.json", pin)

    assert "artifact 'calibration_diagnostics' pins revision 'main'" in (
        _uk_national_failures(directory)
    )


@pytest.mark.parametrize(
    ("role", "message"),
    [
        (None, "artifact 'calibration_diagnostics' is missing 'role'"),
        ("diagnostics", "artifact 'calibration_diagnostics' role is 'diagnostics'"),
    ],
)
def test_uk_national_build_folder_names_each_artifact_role(
    tmp_path: Path, role: str | None, message: str
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)

    def set_role(release: dict) -> None:
        artifact = release["artifacts"]["calibration_diagnostics"]
        if role is None:
            artifact.pop("role")
        else:
            artifact["role"] = role

    _rewrite_document(directory / "release_manifest.json", set_role)

    assert message in _uk_national_failures(directory)


@pytest.mark.parametrize(
    "path", ["releases/microcosm-uk-2024-25-national/x.json", "../x.json", "a\\b.json"]
)
def test_uk_national_build_folder_artifact_paths_are_bare_file_names(
    tmp_path: Path, path: str
) -> None:
    directory = _write_uk_national_release_dir(tmp_path)

    def move(release: dict) -> None:
        release["artifacts"]["release_certification"]["path"] = path

    _rewrite_document(directory / "release_manifest.json", move)

    assert "artifact 'release_certification' path" in _uk_national_failures(directory)


def test_uk_national_release_binds_recorded_evidence_bytes(tmp_path: Path) -> None:
    # Rewriting a copied part report must refuse: the certification records
    # the evidence bytes' digests, not just the digest fields' shapes.
    directory = _write_uk_national_release_dir(tmp_path)
    (directory / "release_cut_gates.json").write_text(
        json.dumps({"fixture": "tampered"})
    )

    with pytest.raises(
        ReleaseContractError,
        match=r"does not match the certification's parts\.release_cut\.sha256",
    ):
        validate_release_dir(directory)


def test_uk_national_release_requires_recorded_evidence_files(tmp_path: Path) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    (directory / "terminal_gates.json").unlink()

    with pytest.raises(ReleaseContractError, match="missing 'terminal_gates.json'"):
        validate_release_dir(directory)


def test_uk_national_release_requires_the_reform_validation(tmp_path: Path) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    (directory / "reform_validation.json").unlink()

    with pytest.raises(ReleaseContractError, match="missing 'reform_validation.json'"):
        validate_release_dir(directory)


def test_uk_national_release_binds_the_reform_validation_bytes(tmp_path: Path) -> None:
    directory = _write_uk_national_release_dir(tmp_path)
    (directory / "reform_validation.json").write_text(
        json.dumps({"fixture": "rescored"})
    )

    with pytest.raises(
        ReleaseContractError,
        match=r"does not match the certification's reform_validation\.sha256",
    ):
        validate_release_dir(directory)


def test_uk_release_certification_names_the_reform_validation() -> None:
    certification = _green_uk_certification()
    del certification["reform_validation"]
    assert any(
        "exactly the certification fields" in line
        for line in _certification_failures(certification)
    )
    for broken in (
        {"filename": "reforms.json"},
        {"reform_ids": []},
        {"reform_ids": ["uk_basic_rate_plus_1p", 7]},
        {"extra": True},
    ):
        certification = _green_uk_certification()
        certification["reform_validation"].update(broken)
        assert any(
            "reform_validation must name" in line
            for line in _certification_failures(certification)
        ), broken


def test_uk_national_release_refuses_unbindable_score_digest(
    tmp_path: Path,
) -> None:
    # score_receipt.sha256 is the one recorded digest outside the
    # shape-checked parts block: a malformed value must refuse the binding,
    # never skip it.
    directory = _write_uk_national_release_dir(tmp_path)
    _write_uk_national_certification(
        directory,
        _uk_national_certification(directory, score_receipt_sha256="not-a-digest"),
    )

    with pytest.raises(ReleaseContractError, match=r"score_receipt\.sha256 is not a"):
        validate_release_dir(directory)


def test_no_gate_signing_key_registry_ships() -> None:
    import importlib.util

    assert importlib.util.find_spec("microcosm.data.gate_signing_keys") is None


def test_uk_national_certification_needs_no_signature(
    tmp_path: Path, monkeypatch
) -> None:
    """Schema 3 drops the signature: the release key is read nowhere."""

    for variable in (
        "MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY",
        "POPULACE_UK_TERMINAL_GATE_SIGNING_KEY",
    ):
        monkeypatch.delenv(variable, raising=False)
    directory = _write_uk_national_release_dir(tmp_path)
    certification = json.loads((directory / "release_certification.json").read_text())
    certification.pop("attestation", None)
    certification["schema_version"] = 4
    failures: list[str] = []

    contract._check_uk_release_certification(
        certification,
        release_id=UK_NATIONAL_RELEASE_ID,
        calibration_diagnostics_sha256=None,
        failures=failures,
    )

    assert failures == []


def test_uk_national_certification_names_the_manifest_dataset(
    tmp_path: Path,
) -> None:
    """The certified file must be the dataset the release manifest lists."""

    directory = _write_uk_national_release_dir(tmp_path)
    release = json.loads((directory / "release_manifest.json").read_text())
    dataset = release["artifacts"][release["default_datasets"]["national"]]
    certification_path = directory / "release_certification.json"

    def certify_another_file(certification: dict) -> None:
        certification["candidate"]["filename"] = dataset["path"]
        certification["candidate"]["sha256"] = "e" * 64

    _rewrite_document(certification_path, certify_another_file)

    def refresh(release: dict) -> None:
        release["artifacts"]["release_certification"]["sha256"] = _sha256(
            certification_path
        )

    _rewrite_document(directory / "release_manifest.json", refresh)

    assert (
        "candidate.sha256 must equal the release manifest's national dataset"
        in _uk_national_failures(directory)
    )


@pytest.mark.parametrize(
    "filename",
    [
        "release_certification.json",
        "spine_gates.json",
        "terminal_gates.json",
        "release_cut_gates.json",
        "score_vs_reference.json",
        "reform_validation.json",
    ],
)
def test_uk_national_manifest_lists_each_certified_file(
    tmp_path: Path, filename: str
) -> None:
    """Each certified report's SHA-256 is in the release manifest."""

    directory = _write_uk_national_release_dir(tmp_path)

    def drop(release: dict) -> None:
        release["artifacts"] = {
            key: entry
            for key, entry in release["artifacts"].items()
            if entry.get("path") != filename
        }

    _rewrite_document(directory / "release_manifest.json", drop)

    assert f"release_manifest.json must list {filename!r}" in (
        _uk_national_failures(directory)
    )


def test_us_release_rejects_dash_suffixed_artifact_revision(
    release_dir: Path,
) -> None:
    release_path = release_dir / "release_manifest.json"
    release = json.loads(release_path.read_text())
    release["artifacts"]["populace_us_2024"]["revision"] = RELEASE_ID + "-cut"
    release_path.write_text(json.dumps(release))

    with pytest.raises(ReleaseContractError, match="revision"):
        validate_release_dir(release_dir)


@pytest.mark.parametrize(
    ("tier", "accepted"),
    [(None, True), ("frs", True), ("cps-transfer", False)],
)
def test_grandfathered_june_release_is_bound_to_its_frs_lineage(
    tmp_path: Path,
    tier: str | None,
    accepted: bool,
) -> None:
    directory = _copy_real_uk_june_release(tmp_path)
    manifest_path = directory / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if tier is not None:
        manifest["tier"] = tier
        manifest_path.write_text(json.dumps(manifest))

    if accepted:
        validate_release_dir(directory)
    else:
        with pytest.raises(ReleaseContractError, match="known FRS lineage"):
            validate_release_dir(directory)


def test_legacy_diagnostics_exemption_is_scoped_to_the_exact_june_id(
    tmp_path: Path,
) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    diagnostics_path = directory / "calibration_diagnostics.json"
    diagnostics = json.loads(diagnostics_path.read_text())
    diagnostics["schema_version"] = 2
    for row in diagnostics["targets"]:
        row["aggregation"] = "weighted_sum"
        row.pop("measure")
        row.pop("filter")
    _write_json_and_refresh_manifest_hash(
        directory,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError, match="publishes version 9"):
        validate_release_dir(directory)


def test_exact_k_uk_release_requires_and_accepts_ratified_tier(tmp_path: Path) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )

    validate_release_dir(directory)


def test_exact_k_uk_required_files_include_terminal_report() -> None:
    assert UK_TERMINAL_GATE_REPORT_FILE in required_release_files(UK_EXACT_K_RELEASE_ID)
    assert UK_TERMINAL_GATE_REPORT_FILE not in required_release_files(UK_RELEASE_ID)


def test_exact_k_uk_release_rejects_missing_terminal_report(tmp_path: Path) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    (directory / UK_TERMINAL_GATE_REPORT_FILE).unlink()

    with pytest.raises(
        ReleaseContractError, match="required file 'terminal_gates.json'"
    ):
        validate_release_dir(directory)


def test_exact_k_uk_release_rejects_sol_exported_nonzero_only_gates(
    tmp_path: Path,
) -> None:
    """Sol's ``gates={exported_nonzero}`` publication bypass must stay shut."""

    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    build_path = directory / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["gates"] = {"exported_nonzero": {"passed": True}}
    build_path.write_text(json.dumps(build))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(directory)

    assert "gates must include an 'uk_terminal' report pointer" in "\n".join(
        excinfo.value.failures
    )


def test_exact_k_uk_gate_battery_rejects_emptied_gate_details(
    tmp_path: Path,
) -> None:
    """Every declared entry id and a recomputed outcome digest are not
    evidence: each entry's details must keep its gate's detail schema."""

    directory, payload = _write_battery_release(tmp_path)
    for outcome in payload["gates"].values():
        outcome["details"] = {}
    _rewrite_battery_report(directory, payload)

    assert "honest aggregator detail schema" in _battery_failures(directory)


def test_exact_k_uk_release_rejects_unchanged_cross_id_report_bytes(
    tmp_path: Path,
) -> None:
    sibling_release_id = "populace-uk-2023-cps-transfer-k535080"
    source = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    sibling = _write_uk_release_dir(
        tmp_path,
        sibling_release_id,
        tier="cps-transfer",
    )
    validate_release_dir(source)
    validate_release_dir(sibling)
    source_report = source / UK_TERMINAL_GATE_REPORT_FILE
    sibling_report = sibling / UK_TERMINAL_GATE_REPORT_FILE
    authentic_bytes = source_report.read_bytes()
    authentic_sha256 = hashlib.sha256(authentic_bytes).hexdigest()

    sibling_report.write_bytes(authentic_bytes)
    _refresh_terminal_manifest_hashes(sibling)

    assert sibling_report.read_bytes() == authentic_bytes
    assert _sha256(sibling_report) == authentic_sha256
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(sibling)

    failures = "\n".join(excinfo.value.failures)
    assert (
        "terminal_gates.json release_id must match the release being validated"
        in failures
    )


def test_exact_k_uk_report_binds_exact_calibration_diagnostics_bytes(
    tmp_path: Path,
) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    diagnostics_path = directory / "calibration_diagnostics.json"
    diagnostics = json.loads(diagnostics_path.read_text())
    diagnostics["options"]["epochs"] += 1
    _write_json_and_refresh_manifest_hash(
        directory,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(
        ReleaseContractError,
        match="release_evidence.calibration_diagnostics_sha256 must match",
    ):
        validate_release_dir(directory)


def test_exact_k_uk_gate_battery_rejects_another_datasets_weight_details(
    tmp_path: Path,
) -> None:
    """Weight details measured on a four-row dataset cannot describe the
    k535080 fixture's diagnostics."""

    directory, payload = _write_battery_release(tmp_path)
    four_row_summary = {
        "n_records": 4,
        "positive_weight_records": 4,
        "zero_weight_records": 0,
        "total_weight": 4.0,
        "effective_sample_size": 4.0,
        "ess_fraction": 1.0,
        "median_positive_weight": 1.0,
        "max_weight": 1.0,
        "max_to_median_positive_weight": 1.0,
        "top_1pct_weight_share": 0.25,
    }
    for entry_id in ("uk_weight_ess", "uk_weight_ratio"):
        payload["gates"][entry_id]["details"].update(four_row_summary)
    payload["gates"]["uk_zero_weight_strata"]["details"].update(
        household_rows=4,
        zero_weight_rows=0,
        declared_strata=[
            {"name": "june_spi_synthetic_base", "zero_weight_rows": 0},
            {
                "name": "june_spi_synthetic_capital_gains",
                "zero_weight_rows": 0,
            },
        ],
    )
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "weight_ess'.details.n_records must match" in failures
    assert "weight_ratio'.details.n_records must match" in failures
    assert "zero_weight_strata.details.household_rows must match" in failures


def test_exact_k_uk_gate_battery_rejects_a_changed_total_weight_detail(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    for entry_id in ("uk_weight_ess", "uk_weight_ratio"):
        payload["gates"][entry_id]["details"]["total_weight"] = 1.0
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "weight_ess'.details.total_weight must match" in failures
    assert "weight_ratio'.details.total_weight must match" in failures


def test_exact_k_uk_gate_battery_rejects_unreviewed_input_mass_identity(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["gates"]["uk_input_mass_parity"]["details"]["reference_identity"] = {
        "filename": "caller-selected.h5",
        "revision": "caller-selected",
        "sha256": "b" * 64,
        "vintage": "caller-selected",
    }
    _rewrite_battery_report(directory, payload)

    assert "must name the reference build it compared with" in _battery_failures(
        directory
    )


def test_exact_k_uk_gate_battery_requires_the_reference_label(
    tmp_path: Path,
) -> None:
    """The report must say which build it compared with (microcosm#1095)."""

    directory, payload = _write_battery_release(tmp_path)
    payload["gates"]["uk_input_mass_parity"]["details"]["reference_label"] = (
        "microcosm-uk-2024-25-national@another-build"
    )
    _rewrite_battery_report(directory, payload)

    assert "must name the reference build it compared with" in _battery_failures(
        directory
    )


def test_exact_k_uk_gate_battery_rejects_another_producer(tmp_path: Path) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["attestation"]["producer"] = "sol.hand_composed_gate_report"
    _write_terminal_and_refresh_manifest_hashes(directory, payload)

    assert "attestation.producer must name the shared gate-battery executor" in (
        _battery_failures(directory)
    )


def test_exact_k_uk_gate_battery_requires_a_shippable_report(tmp_path: Path) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["shippable"] = False
    _rewrite_battery_report(directory, payload)

    assert "terminal_gates.json shippable must be true" in _battery_failures(directory)


def _assert_edit_under_stale_attestation_rejected(
    directory: Path,
    payload: dict,
    *,
    named_failures: tuple[str, ...],
) -> None:
    """Write a report whose body was edited but whose attestation was not
    rebuilt, and assert the contract refuses it for each named reason."""

    report_path = directory / UK_TERMINAL_GATE_REPORT_FILE
    written_attestation = json.loads(report_path.read_text(encoding="utf-8"))[
        "attestation"
    ]
    _write_terminal_and_refresh_manifest_hashes(directory, payload)
    persisted = json.loads(report_path.read_text(encoding="utf-8"))
    assert persisted["attestation"] == written_attestation

    failures = _battery_failures(directory)
    for named_failure in named_failures:
        assert named_failure in failures


def test_exact_k_uk_stale_attestation_refuses_an_altered_verdict(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["gates"]["uk_weight_ratio"].update(
        status="failed",
        failures=["reviewed ratio exceeded"],
    )

    _assert_edit_under_stale_attestation_rejected(
        directory,
        payload,
        named_failures=(
            "is release-blocking with status 'failed'",
            "attestation.gate_outcomes_sha256 does not match gates",
        ),
    )


def test_exact_k_uk_stale_attestation_refuses_a_removed_entry(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    del payload["gates"]["uk_weight_ratio"]

    _assert_edit_under_stale_attestation_rejected(
        directory,
        payload,
        named_failures=(
            "exactly the declared UK entry ids",
            "attestation.gate_outcomes_sha256 does not match gates",
        ),
    )


def test_exact_k_uk_stale_attestation_refuses_an_altered_policy(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["policy_sha256"] = "0" * 64

    _assert_edit_under_stale_attestation_rejected(
        directory,
        payload,
        named_failures=(
            "does not match the certified UK gate policy",
            "attestation.policy_sha256 must equal the report body's policy_sha256",
        ),
    )


def test_exact_k_uk_stale_attestation_refuses_substituted_evidence(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["evidence_sha256"]["uk_input_mass_parity"] = "0" * 64

    _assert_edit_under_stale_attestation_rejected(
        directory,
        payload,
        named_failures=(
            "must exactly match build_manifest.json terminal_gate_evidence",
            "attestation.evidence_sha256 must equal the report body's evidence_sha256",
        ),
    )


def test_exact_k_uk_terminal_evidence_digest_must_match_build_manifest(
    tmp_path: Path,
) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    build_path = directory / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["terminal_gate_evidence"]["uk_input_mass_parity"] = "0" * 64
    build_path.write_text(json.dumps(build))

    with pytest.raises(ReleaseContractError, match="must exactly match build_manifest"):
        validate_release_dir(directory)


def test_exact_k_uk_terminal_report_hashes_cross_link_both_manifests(
    tmp_path: Path,
) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    build_path = directory / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["gates"]["uk_terminal"]["sha256"] = "0" * 64
    build_path.write_text(json.dumps(build))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(directory)

    failures = "\n".join(excinfo.value.failures)
    assert "gates.uk_terminal.sha256 must match the local" in failures
    assert "terminal gate report sha256 values must match" in failures


def test_exact_k_uk_release_rejects_sol_k535080_n_records_two_probe(
    tmp_path: Path,
) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    _rewrite_exact_k_fixture_to_two_records(directory)

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(directory)

    failures = "\n".join(excinfo.value.failures)
    for expected in (
        "build_manifest.json canonical UK 'n_records'",
        "release_manifest.json canonical UK 'record_count'",
        "release_manifest.json canonical UK 'n_records'",
        "canonical UK top-level n_records",
        "canonical UK uk_diagnostics.weights.n_records",
        "canonical UK target_surface.n_records",
    ):
        assert expected in failures
    assert failures.count("release-id record count 535080") >= 6


def test_exact_k_uk_release_rejects_sol_identity_field_probe(tmp_path: Path) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    _rewrite_exact_k_fixture_to_two_records(directory)
    manifest_path = directory / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.update(country="xx", year=1900)
    manifest_path.write_text(json.dumps(manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(directory)

    failures = "\n".join(excinfo.value.failures)
    assert "canonical UK 'country' must be 'uk', got 'xx'" in failures
    assert "release-id year 2023, got 1900" in failures
    assert "release-id record count 535080" in failures


@pytest.mark.parametrize("tier", ["public", "true", "full"])
def test_exact_k_uk_release_rejects_unratified_tier(
    tmp_path: Path,
    tier: str,
) -> None:
    release_id = f"populace-uk-2023-{tier}-k535080"
    directory = _write_uk_release_dir(tmp_path, release_id, tier=tier)

    with pytest.raises(ReleaseContractError, match="unratified tier"):
        validate_release_dir(directory)


def test_exact_k_uk_release_rejects_missing_manifest_tier(tmp_path: Path) -> None:
    directory = _write_uk_release_dir(tmp_path, UK_EXACT_K_RELEASE_ID)

    with pytest.raises(ReleaseContractError, match="top-level 'tier'"):
        validate_release_dir(directory)


def test_exact_k_uk_release_rejects_tier_mismatch(tmp_path: Path) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="cps-transfer",
    )

    with pytest.raises(ReleaseContractError, match="release id names tier 'frs'"):
        validate_release_dir(directory)


@pytest.mark.parametrize(
    "release_id",
    [
        "populace-uk-2023-frs-k0",
        "populace-uk-2023-public-k535080-extra",
        "populace-uk-2023-frs",
        "populace-uk-2099-deadbee-20990101",
    ],
)
def test_malformed_uk_release_ids_are_not_grandfathered(
    tmp_path: Path,
    release_id: str,
) -> None:
    directory = _write_uk_release_dir(tmp_path, release_id, tier="frs")

    with pytest.raises(ReleaseContractError, match="neither canonical"):
        validate_release_dir(directory)


def test_exact_k_uk_release_requires_standard_diagnostics(tmp_path: Path) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    diagnostics = _calibration_diagnostics()
    diagnostics["target_registry"]["country"] = "uk"
    _write_json_and_refresh_manifest_hash(
        directory,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError, match="require a 'uk_diagnostics'"):
        validate_release_dir(directory)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        ("zero_reconciliation", "zero-weight stratum rows do not reconcile"),
        ("missing_geography", "missing level"),
    ],
)
def test_exact_k_uk_release_diagnostics_fail_closed(
    tmp_path: Path,
    mutation: str,
    match: str,
) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    path = directory / "calibration_diagnostics.json"
    diagnostics = json.loads(path.read_text())
    uk = diagnostics["uk_diagnostics"]
    if mutation == "zero_reconciliation":
        uk["weights"]["zero_weight_records"] = 0
    else:
        uk["target_pass_rates_by_geography_level"].pop()
    _write_json_and_refresh_manifest_hash(
        directory,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError, match=match):
        validate_release_dir(directory)


@pytest.mark.parametrize(
    "field",
    ["median_positive_weight", "max_to_median_positive_weight"],
)
def test_exact_k_uk_release_requires_weight_ratio_fields(
    tmp_path: Path,
    field: str,
) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    path = directory / "calibration_diagnostics.json"
    diagnostics = json.loads(path.read_text())
    diagnostics["uk_diagnostics"]["weights"].pop(field)
    _write_json_and_refresh_manifest_hash(
        directory,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError, match=field):
        validate_release_dir(directory)


def test_exact_k_uk_release_rejects_impossible_or_inconsistent_ess(
    tmp_path: Path,
) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    path = directory / "calibration_diagnostics.json"
    diagnostics = json.loads(path.read_text())
    diagnostics["uk_diagnostics"]["weights"]["effective_sample_size"] = 999.0
    diagnostics["uk_diagnostics"]["weights"]["ess_fraction"] = 0.25
    _write_json_and_refresh_manifest_hash(
        directory,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError, match="effective_sample_size"):
        validate_release_dir(directory)


def test_exact_k_uk_release_recomputes_max_to_positive_median_ratio(
    tmp_path: Path,
) -> None:
    directory = _write_uk_release_dir(
        tmp_path,
        UK_EXACT_K_RELEASE_ID,
        tier="frs",
    )
    path = directory / "calibration_diagnostics.json"
    diagnostics = json.loads(path.read_text())
    weights = diagnostics["uk_diagnostics"]["weights"]
    assert weights["max_weight"] == weights["median_positive_weight"] == 1.0
    weights["max_to_median_positive_weight"] = 999.0
    _write_json_and_refresh_manifest_hash(
        directory,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(
        ReleaseContractError,
        match="must equal max_weight/median_positive_weight",
    ):
        validate_release_dir(directory)


def test_the_1abddeb_shape_is_rejected(release_dir: Path) -> None:
    """The regression: a release with only an unversioned release manifest."""
    (release_dir / "build_manifest.json").unlink()
    (release_dir / "calibration_diagnostics.json").unlink()
    (release_dir / "release_manifest.json").write_text(
        json.dumps(
            {
                "release_id": RELEASE_ID,
                "country_id": "us",
                "artifacts": {},
                "validation": {},
            }
        )
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "build_manifest.json" in failures
    assert "schema_version" in failures


def test_schema_drift_is_rejected_by_version(release_dir: Path) -> None:
    manifest = _release_manifest()
    manifest["schema_version"] = RELEASE_MANIFEST_SCHEMA_VERSION + 1
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError, match="schema_version"):
        validate_release_dir(release_dir)


def test_build_id_mismatch_names_both_ids(release_dir: Path) -> None:
    (release_dir / "build_manifest.json").write_text(
        json.dumps(_build_manifest("populace-us-2024-other-20260101"))
    )
    with pytest.raises(ReleaseContractError, match="populace-us-2024-other"):
        validate_release_dir(release_dir)


def test_release_manifest_build_id_must_match_directory(
    release_dir: Path,
) -> None:
    manifest = _release_manifest("populace-us-2024-other-20260101")
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError, match="build.build_id"):
        validate_release_dir(release_dir)


def test_artifact_entries_must_carry_provenance(release_dir: Path) -> None:
    manifest = _release_manifest()
    manifest["artifacts"]["populace_us_2024"].pop("sha256")
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError, match="sha256"):
        validate_release_dir(release_dir)


def test_release_manifest_must_list_calibration_diagnostics(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    manifest["artifacts"].pop("calibration_diagnostics")
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError, match="calibration_diagnostics"):
        validate_release_dir(release_dir)


def test_release_manifest_must_list_us_source_coverage_for_us_release(
    release_dir: Path,
) -> None:
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    manifest["artifacts"].pop("us_source_coverage")
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert US_SOURCE_COVERAGE_DIAGNOSTICS_FILE in failures


def test_release_manifest_rejects_us_split_microdata_artifacts(
    release_dir: Path,
) -> None:
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    manifest["artifacts"]["states/CA"] = _split_microdata_artifact_entry(
        RELEASE_ID,
        "states/CA",
    )
    manifest["artifacts"]["districts/AK-01"] = _split_microdata_artifact_entry(
        RELEASE_ID,
        "districts/AK-01",
    )
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "single national microdata artifact" in failures
    assert "states/CA" in failures
    assert "districts/AK-01" in failures


def test_release_manifest_local_calibration_diagnostics_hash_must_match(
    release_dir: Path,
) -> None:
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    manifest["artifacts"]["calibration_diagnostics"]["sha256"] = "0" * 64
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "artifact 'calibration_diagnostics' declares sha256" in failures
    assert "calibration_diagnostics.json" in failures


def test_release_manifest_local_us_source_coverage_hash_must_match(
    release_dir: Path,
) -> None:
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    manifest["artifacts"]["us_source_coverage"]["sha256"] = "0" * 64
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "artifact 'us_source_coverage' declares sha256" in failures
    assert US_SOURCE_COVERAGE_DIAGNOSTICS_FILE in failures


#: The terminal gate verdicts the US release tool binds as release artifacts
#: (route A remediation PR-3), with the tool's key -> file name mapping.
US_GATE_EVIDENCE_FILES = {
    "input_coverage": "input_coverage.json",
    "input_mass_parity": "input_mass_parity.json",
    "qrf_tail_concentration": "qrf_tail_concentration.json",
    "reform_coverage_smoke": "reform_coverage_smoke.json",
    US_STORED_INPUTS_EVIDENCE_KEY: US_STORED_INPUTS_EVIDENCE_FILE,
}


def _gate_evidence_payloads() -> dict[str, dict]:
    """Minimal verdicts in the shapes the US release tool writes."""
    register = {"farm_income": "donor tail over the line before calibration"}
    return {
        "input_coverage": {
            "schema_version": 1,
            "enforced": True,
            "input_coverage": {"passed": True, "failures": [], "details": {}},
        },
        "input_mass_parity": {
            "schema_version": 1,
            "enforced": True,
            "base_frame_vs_reference": None,
            "export_vs_base_frame": {
                "passed": True,
                "failures": [],
                "details": {"reference_name": "populace_us_2024.h5"},
            },
        },
        "qrf_tail_concentration": {
            "schema_version": 1,
            "enforced": True,
            "surface": {
                "reviewed_exclusions_file": "/runtime/qrf_tail_exclusions.json",
                "reviewed_exclusions_sha256": _canonical_sha256(register),
                "reviewed_exclusions": register,
                "register_mismatch": {"stale": [], "unused": []},
            },
            "tail_concentration": {
                "passed": True,
                "failures": [],
                "details": {"reviewed_exclusions": register},
            },
        },
        "reform_coverage_smoke": {
            "schema_version": 1,
            "enforced": True,
            "reform_coverage_smoke": {"passed": True, "failures": [], "details": {}},
        },
        US_STORED_INPUTS_EVIDENCE_KEY: STORED_INPUTS_PAYLOAD,
    }


def _bind_gate_evidence(release_dir: Path) -> dict[str, str]:
    """Write the gate verdicts and bind them as the release tool does: one
    diagnostics artifact per file, plus the evidence blocks in both
    manifests. Returns the artifact key -> file name mapping."""
    payloads = _gate_evidence_payloads()
    release_path = release_dir / "release_manifest.json"
    release_manifest = json.loads(release_path.read_text())
    revision = release_manifest["artifacts"]["calibration_diagnostics"]["revision"]
    for key, filename in US_GATE_EVIDENCE_FILES.items():
        path = release_dir / filename
        path.write_text(json.dumps(payloads[key], indent=2, sort_keys=True) + "\n")
        release_manifest["artifacts"][key] = {
            "kind": "diagnostics",
            "path": filename,
            "repo_id": "policyengine/populace-us",
            "revision": revision,
            "sha256": _sha256(path),
        }
    surface = payloads["qrf_tail_concentration"]["surface"]
    blocks = {
        "qrf_tail_register": {
            "path": surface["reviewed_exclusions_file"],
            "sha256": surface["reviewed_exclusions_sha256"],
            "entries": surface["reviewed_exclusions"],
            "mismatch": surface["register_mismatch"],
            "enforced": True,
        },
        "export_input_mass_reference": {
            "path": "/runtime/forensics/populace_us_2024.h5",
            "sha256": "c" * 64,
            "reference_name": "populace_us_2024.h5",
        },
        "calibration_runtime": {
            "torch": "2.12.0",
            "torch_num_threads": 16,
            "omp_num_threads": "16",
        },
        "fiscal_target_exclusion_receipt": {
            "artifact": "us_source_coverage",
            "path": US_SOURCE_COVERAGE_DIAGNOSTICS_FILE,
            "sha256": _sha256(release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE),
            "key": "fiscal_target_exclusion_receipt",
            "present": False,
            "receipt_sha256": None,
        },
    }
    release_manifest["build"].update(blocks)
    release_path.write_text(json.dumps(release_manifest))
    build_path = release_dir / "build_manifest.json"
    build_manifest = json.loads(build_path.read_text())
    build_manifest.update(blocks)
    build_path.write_text(json.dumps(build_manifest))
    return dict(US_GATE_EVIDENCE_FILES)


def test_us_release_binding_gate_evidence_validates(release_dir: Path) -> None:
    """Route A remediation PR-3: a US release carrying its terminal gate
    verdicts as diagnostics artifacts, with the evidence blocks in both
    manifests, still passes the full release contract."""
    _bind_gate_evidence(release_dir)
    validate_release_dir(release_dir)


@pytest.mark.parametrize("artifact_key", sorted(US_GATE_EVIDENCE_FILES))
def test_us_release_gate_evidence_hash_must_match(
    release_dir: Path, artifact_key: str
) -> None:
    """The local artifact hash check covers every bound verdict: editing one
    after the manifest was written refuses the release by name."""
    filename = _bind_gate_evidence(release_dir)[artifact_key]
    path = release_dir / filename
    path.write_text(path.read_text().replace('"passed": true', '"passed": false'))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert f"artifact {artifact_key!r} declares sha256" in failures
    assert filename in failures
    assert len(excinfo.value.failures) == 1


def test_build_manifest_requires_clean_git_commit(release_dir: Path) -> None:
    manifest = _build_manifest()
    manifest["code"]["git_dirty"] = True
    (release_dir / "build_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "code.git_dirty" in failures


def test_target_surface_hash_must_match_between_manifest_and_diagnostics(
    release_dir: Path,
) -> None:
    manifest = _build_manifest()
    manifest["calibration"]["target_surface"]["sha256"] = "1" * 64
    (release_dir / "build_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "target_surface.sha256 must match" in failures


def test_target_registry_version_must_match_between_manifest_and_diagnostics(
    release_dir: Path,
) -> None:
    manifest = _build_manifest()
    manifest["calibration"]["target_registry"]["version"] = "other"
    (release_dir / "build_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "target_registry.version must match" in failures


def test_unparseable_manifest_is_a_named_failure(release_dir: Path) -> None:
    (release_dir / "build_manifest.json").write_text("{not json")
    with pytest.raises(ReleaseContractError, match="not valid JSON"):
        validate_release_dir(release_dir)


def test_malformed_calibration_diagnostics_is_rejected(
    release_dir: Path,
) -> None:
    (release_dir / "calibration_diagnostics.json").write_text(
        json.dumps({"schema_version": 1})
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "calibration_diagnostics.json" in failures
    assert "targets" in failures


def test_schema_7_structured_calibration_diagnostics_are_accepted(
    release_dir: Path,
) -> None:
    diagnostics = _calibration_diagnostics()
    diagnostics["schema_version"] = 7
    diagnostics["dimensions"] = {
        "geography_country": {
            "label": "Country",
            "role": "geography",
            "level": "country",
            "values": {"0100000US": "United States"},
            "order": ["0100000US"],
        }
    }
    for row in diagnostics["targets"]:
        row["label"] = "Fixture target"
        row["source"] = {
            "id": "fixture",
            "label": "Fixture provider",
            "citation": row["source"],
        }
        row["variable"] = {
            "id": row["target_name"],
            "label": "Fixture statistic",
        }
        row["dimensions"] = {"geography_country": "0100000US"}
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    validate_release_dir(release_dir)


def test_schema_8_calibration_hierarchy_is_accepted(release_dir: Path) -> None:
    diagnostics = _schema_8_calibration_diagnostics()
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    validate_release_dir(release_dir)


def _schema_9_calibration_diagnostics() -> dict:
    """What the writer publishes for the schema-8 fixture: labels in catalogs."""

    model = CalibrationDiagnosticsV8.model_validate(_schema_8_calibration_diagnostics())
    return json.loads(
        catalog_calibration_diagnostics(model).model_dump_json(exclude_defaults=True)
    )


def test_schema_9_calibration_catalogs_are_accepted(release_dir: Path) -> None:
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=_schema_9_calibration_diagnostics(),
    )

    validate_release_dir(release_dir)


def test_schema_9_always_uses_shared_validation(release_dir: Path) -> None:
    diagnostics = _schema_9_calibration_diagnostics()
    diagnostics["targets"][0]["hierarchy"]["geography_id"] = "0400000US06"
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "does not satisfy the shared schema" in failures
    assert "geography 0400000US06 is not in hierarchy_catalogs" in failures


@pytest.mark.parametrize("schema_version", [8, 9])
def test_available_diagnostics_declare_either_hierarchy_schema(
    release_dir: Path, schema_version: int
) -> None:
    # A release published before schema 9 declares 8; the writer now
    # publishes 9.
    if schema_version == 9:
        _write_json_and_refresh_manifest_hash(
            release_dir,
            filename="calibration_diagnostics.json",
            artifact_key="calibration_diagnostics",
            payload=_schema_9_calibration_diagnostics(),
        )
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["calibration_diagnostics"] = {
        "status": "available",
        "schema_version": schema_version,
        "sha256": manifest["artifacts"]["calibration_diagnostics"]["sha256"],
    }
    manifest_path.write_text(json.dumps(manifest, indent=1))

    validate_release_dir(release_dir)

    manifest["calibration_diagnostics"]["schema_version"] = 7
    manifest_path.write_text(json.dumps(manifest, indent=1))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    assert (
        "release_manifest.json available calibration diagnostics must declare "
        "schema_version 8 or 9."
    ) in excinfo.value.failures


def test_failed_diagnostics_may_expect_the_published_schema_9(
    release_dir: Path,
) -> None:
    (release_dir / "calibration_diagnostics.json").unlink()
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"].pop("calibration_diagnostics")
    manifest["calibration_diagnostics"] = {
        "status": "failed",
        "expected_schema_version": 9,
        "error_code": "label_conflict",
        "message": "Geography 0100000US has two labels.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=1))

    validate_release_dir(release_dir)


def test_explicit_diagnostics_failure_does_not_block_national_release(
    release_dir: Path,
) -> None:
    (release_dir / "calibration_diagnostics.json").unlink()
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["artifacts"].pop("calibration_diagnostics")
    manifest["calibration_diagnostics"] = {
        "status": "failed",
        "expected_schema_version": 8,
        "error_code": "validation_error",
        "message": "Target hierarchy is incomplete.",
    }
    manifest_path.write_text(json.dumps(manifest, indent=1))

    validate_release_dir(release_dir)


def test_schema_8_always_uses_shared_validation(release_dir: Path) -> None:
    diagnostics = _schema_8_calibration_diagnostics()
    for row in diagnostics["targets"]:
        row["hierarchy"]["category"]["label"] = " "
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "does not satisfy the shared schema" in failures
    assert "hierarchy.category.label" in failures
    assert "non-whitespace" in failures


def test_schema_7_rejects_an_empty_target_label(release_dir: Path) -> None:
    diagnostics = _calibration_diagnostics()
    diagnostics["schema_version"] = 7
    diagnostics["dimensions"] = {}
    for row in diagnostics["targets"]:
        row["label"] = " "
        row["source"] = {"id": "fixture"}
        row["variable"] = {"id": row["target_name"]}
        row["dimensions"] = {}
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "schema 7 requires a non-empty string 'label'" in failures


@pytest.mark.parametrize("field", ["source", "variable"])
def test_schema_7_rejects_an_empty_identity_label(
    release_dir: Path,
    field: str,
) -> None:
    diagnostics = _calibration_diagnostics()
    diagnostics["schema_version"] = 7
    diagnostics["dimensions"] = {}
    for row in diagnostics["targets"]:
        row["source"] = {"id": "fixture"}
        row["variable"] = {"id": row["target_name"]}
        row[field]["label"] = " "
        row["dimensions"] = {}
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert f"{field} 'label' must be a non-empty string" in failures


def test_schema_7_rejects_partial_identity_and_multiple_geographies(
    release_dir: Path,
) -> None:
    diagnostics = _calibration_diagnostics()
    diagnostics["schema_version"] = 7
    diagnostics["dimensions"] = {
        "geography_country": {
            "label": "Country",
            "role": "geography",
            "level": "country",
            "values": {"0100000US": "United States"},
        },
        "geography_state": {
            "label": "State",
            "role": "geography",
            "level": "state",
            "values": {"0400000US06": "CA"},
        },
    }
    for row in diagnostics["targets"]:
        row["source"] = {"id": "fixture"}
        row["variable"] = {"label": "Missing id"}
        row["dimensions"] = {
            "geography_country": "0100000US",
            "geography_state": "0400000US06",
        }
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "'variable' to be an object with a non-empty string 'id'" in failures
    assert "at most one geography-role dimension" in failures


def test_malformed_us_source_coverage_diagnostics_is_rejected(
    release_dir: Path,
) -> None:
    (release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).write_text(
        json.dumps({"schema_version": 1})
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert US_SOURCE_COVERAGE_DIAGNOSTICS_FILE in failures
    assert "coverage_summary" in failures


def test_us_source_coverage_rejects_legacy_commit_contract(
    release_dir: Path,
) -> None:
    payload = _source_coverage_diagnostics()
    payload["source_contract"].pop("ledger_commit")
    payload["source_contract"]["".join(("ar", "ch", "_commit"))] = GIT_COMMIT
    (release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).write_text(json.dumps(payload))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "source_contract.ledger_commit" in failures


def test_failed_us_source_coverage_diagnostics_is_rejected(
    release_dir: Path,
) -> None:
    payload = _source_coverage_diagnostics()
    payload["gate"] = {
        "name": "us_source_coverage",
        "passed": False,
        "failures": ["social_security_ssi/ssa-ssi-table-7b1-2024 missing"],
    }
    (release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).write_text(json.dumps(payload))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "gate.passed must be true" in failures
    assert "gate.failures must be empty" in failures


def test_us_source_coverage_reviewed_exclusions_need_reasons(
    release_dir: Path,
) -> None:
    payload = _source_coverage_diagnostics()
    payload["reviewed_exclusions"] = {"ssa-ssi-table-7b1-2024": ""}
    (release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).write_text(json.dumps(payload))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "reviewed_exclusions need non-empty string reasons" in failures


def test_us_source_coverage_requires_fiscal_target_sources(
    release_dir: Path,
) -> None:
    payload = _source_coverage_diagnostics()
    del payload["fiscal_target_sources"]
    (release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).write_text(json.dumps(payload))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "fiscal_target_sources" in failures


def test_us_source_coverage_must_cover_calibrated_families(
    release_dir: Path,
) -> None:
    payload = _source_coverage_diagnostics()
    payload["fiscal_target_sources"] = {}
    (release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).write_text(json.dumps(payload))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "fiscal_target_sources must cover every calibrated target family" in failures


def test_us_source_coverage_must_not_claim_uncalibrated_families(
    release_dir: Path,
) -> None:
    payload = _source_coverage_diagnostics()
    payload["fiscal_target_sources"]["jct"] = {
        "label": "Joint Committee on Taxation",
        "target_count": 1,
        "sources": ["JCT tax expenditures"],
        "reference_urls": ["https://example.test/jct"],
    }
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename=US_SOURCE_COVERAGE_DIAGNOSTICS_FILE,
        artifact_key="us_source_coverage",
        payload=payload,
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "unexpected ['jct']" in failures


def test_us_source_coverage_target_counts_match_calibration(
    release_dir: Path,
) -> None:
    payload = _source_coverage_diagnostics()
    payload["fiscal_target_sources"]["cbo"]["target_count"] = 2
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename=US_SOURCE_COVERAGE_DIAGNOSTICS_FILE,
        artifact_key="us_source_coverage",
        payload=payload,
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "fiscal_target_sources['cbo'].target_count is 2" in failures
    assert "has 1 calibrated target(s)" in failures


def test_build_manifest_requires_runtime_versions(release_dir: Path) -> None:
    manifest = _build_manifest()
    del manifest["runtime"]
    (release_dir / "build_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "runtime" in failures


def test_build_manifest_rejects_unknown_runtime_versions(release_dir: Path) -> None:
    manifest = _build_manifest()
    manifest["runtime"]["policyengine-us"] = "not-installed"
    (release_dir / "build_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "runtime.policyengine-us" in failures


def test_release_manifest_must_include_dataset_root_artifact(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    del manifest["artifacts"]["populace_us_2024"]
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "dataset root artifact" in failures


def test_release_manifest_requires_policyengine_certification_shape(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    del manifest["data_package"]
    del manifest["default_datasets"]
    del manifest["build"]["built_with_model_package"]
    del manifest["compatible_model_packages"]
    del manifest["artifacts"]["populace_us_2024"]["revision"]
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "data_package" in failures
    assert "default_datasets" in failures
    assert "build.built_with_model_package" in failures
    assert "compatible_model_packages" in failures
    assert "artifact 'populace_us_2024' is missing 'revision'" in failures


def test_release_manifest_rejects_unresolved_package_versions(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    manifest["data_package"]["version"] = "not-installed"
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "data_package.version" in failures
    assert "not-installed" in failures


def test_release_manifest_requires_compatible_core_package(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    del manifest["compatible_core_packages"]
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "compatible_core_packages" in failures


def test_release_manifest_compatible_specifier_must_be_valid(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    manifest["compatible_model_packages"][0]["specifier"] = "not a specifier"
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "valid PEP 440 specifier" in failures


def _declare_model_claim(release_dir: Path, entry: dict) -> None:
    manifest_path = release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["compatible_model_packages"] = [entry]
    manifest_path.write_text(json.dumps(manifest))


def test_release_manifest_accepts_a_declared_publisher_compatibility_range(
    release_dir: Path,
) -> None:
    _declare_model_claim(
        release_dir,
        {
            "name": "policyengine-us",
            "specifier": ">=1.729.0,<1.730",
            "basis": PUBLISHER_CLAIM_BASIS,
            "declared_by": "PolicyEngine data release owner",
        },
    )

    validate_release_dir(release_dir)


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (
            {"basis": "vibes", "declared_by": "someone"},
            "is not a recognised compatibility basis",
        ),
        ({"basis": PUBLISHER_CLAIM_BASIS}, "declared_by is required"),
        (
            {"basis": PUBLISHER_CLAIM_BASIS, "declared_by": "  "},
            "declared_by is required",
        ),
        ({"declared_by": "someone"}, "declared_by needs the matching"),
    ],
)
def test_release_manifest_rejects_an_unattributed_compatibility_claim(
    release_dir: Path, entry: dict, message: str
) -> None:
    _declare_model_claim(
        release_dir,
        {"name": "policyengine-us", "specifier": ">=1.729.0,<1.730", **entry},
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    assert message in "\n".join(excinfo.value.failures)


@pytest.mark.parametrize(
    ("declared_by", "message"),
    [
        ("x" * 201, "at most 200 characters"),
        ("two\nlines", "printable"),
        (" padded ", "whitespace"),
    ],
)
def test_release_manifest_rejects_a_declarer_the_producer_would_refuse(
    release_dir: Path, declared_by: str, message: str
) -> None:
    """Both layers apply one declarer rule, so neither can admit the other's junk.

    ``check_compatibility_claim_declarer`` refuses these at certification. A
    bundle carrying one reached this contract from somewhere other than the
    producer, and the contract is where publication reads it.
    """
    _declare_model_claim(
        release_dir,
        {
            "name": "policyengine-us",
            "specifier": ">=1.729.0,<1.730",
            "basis": PUBLISHER_CLAIM_BASIS,
            "declared_by": declared_by,
        },
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    assert message in "\n".join(excinfo.value.failures)


def test_release_manifest_compatible_model_package_must_cover_build_version(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    manifest["compatible_model_packages"] = [
        {"name": "policyengine-us", "specifier": "==1.728.0"}
    ]
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "built policyengine-us version '1.729.0'" in failures


def test_release_manifest_compatible_core_package_must_cover_build_version(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    manifest["compatible_core_packages"] = [
        {"name": "policyengine-core", "specifier": "==3.18.0"}
    ]
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "built policyengine-core version '3.19.0'" in failures


def test_release_manifest_default_dataset_must_name_artifact(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    manifest["default_datasets"]["national"] = "missing_dataset"
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "default_datasets.national" in failures
    assert "missing_dataset" in failures


def test_release_manifest_default_dataset_must_be_microdata_root_artifact(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    manifest["default_datasets"]["national"] = "calibration_diagnostics"
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "default_datasets.national" in failures
    assert "not 'microdata'" in failures
    assert "dataset root artifact" in failures


def test_release_manifest_default_dataset_hash_must_match_build_manifest(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    manifest["artifacts"]["populace_us_2024"]["sha256"] = "0" * 64
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "default dataset artifact" in failures
    assert "matching build_manifest.json" in failures


def test_release_manifest_artifact_revisions_must_pin_release_tag(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    manifest["artifacts"]["populace_us_2024"]["revision"] = "main"
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "artifact 'populace_us_2024' revision" in failures
    assert RELEASE_ID in failures


def test_release_manifest_root_artifact_hashes_match_build_manifest(
    release_dir: Path,
) -> None:
    manifest = _release_manifest()
    manifest["artifacts"]["populace_us_2024"]["sha256"] = "0" * 64
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "sha256 matching build_manifest.json" in failures


def test_all_failures_reported_at_once(release_dir: Path) -> None:
    """A publisher sees the full repair list, not one failure per run."""
    (release_dir / "calibration_diagnostics.json").unlink()
    manifest = _release_manifest()
    del manifest["schema_version"]
    manifest["artifacts"] = {}
    (release_dir / "release_manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)
    assert len(excinfo.value.failures) >= 3


def test_a_missing_directory_is_a_contract_error(tmp_path: Path) -> None:
    with pytest.raises(ReleaseContractError, match="is not a directory"):
        validate_release_dir(tmp_path / "releases" / "nope")


def test_us_release_rejects_table_1_4_national_dollar_breach(
    release_dir: Path,
) -> None:
    diagnostics = _calibration_diagnostics()
    target = next(
        row
        for row in diagnostics["targets"]
        if row["name"] == "irs_soi.ty2023.table_1_4.all.wages_salaries_amount@2024"
    )
    # Replay the live Build M defect (microcosm#462) onto the fixture's Table
    # 1.4 row: the capital-gain-distributions dollar row shipped at +634.8%
    # relative error, recorded in the release's own diagnostics.
    target["name"] = (
        "irs_soi.ty2023.table_1_4.all.capital_gain_distributions_amount@2024"
    )
    target["target_name"] = (
        "irs_soi.ty2023.table_1_4.all.capital_gain_distributions_amount"
    )
    target["target"] = 10_155_465_319.0
    target["compiled_target"] = 10_155_465_319.0
    target["initial_estimate"] = 10_155_465_319.0
    target["final_estimate"] = 74_617_447_202.0
    target["relative_error"] = (74_617_447_202.0 - 10_155_465_319.0) / 10_155_465_319.0
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "SOI Pub 1304 Table 1.4 national dollar rows" in failures
    assert "capital_gain_distributions_amount" in failures
    assert "relative_error=6.3475" in failures


def test_us_release_requires_table_1_4_national_dollar_rows(
    release_dir: Path,
) -> None:
    diagnostics = _calibration_diagnostics()
    target = next(
        row
        for row in diagnostics["targets"]
        if row["name"] == "irs_soi.ty2023.table_1_4.all.wages_salaries_amount@2024"
    )
    # Rename the only Table 1.4 dollar row out of the class (keeping the row
    # count intact): a diagnostics surface with no national Table 1.4 dollar
    # row must not certify — a dropped or renamed feed family gates nothing.
    target["name"] = "irs_soi.ty2023.table_1_9.all.wages_salaries_amount@2024"
    target["target_name"] = "irs_soi.ty2023.table_1_9.all.wages_salaries_amount"
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(release_dir)

    failures = "\n".join(excinfo.value.failures)
    assert "soi_table_1_4_national_dollar_rows" in failures


def test_us_release_table_1_4_returns_rows_are_outside_the_dollar_blanket(
    release_dir: Path,
) -> None:
    diagnostics = _calibration_diagnostics()
    target = next(
        row for row in diagnostics["targets"] if row["name"] == "population@2024"
    )
    # The live Build M estate-trust net-loss RETURNS row landed at +495.9%; a
    # count row is a distinct defect class the dollar blanket must not gate.
    target["name"] = "irs_soi.ty2023.table_1_4.all.estate_trust_net_loss_returns@2024"
    target["target_name"] = "irs_soi.ty2023.table_1_4.all.estate_trust_net_loss_returns"
    target["target"] = 36_592.0
    target["compiled_target"] = 36_592.0
    target["initial_estimate"] = 36_592.0
    target["final_estimate"] = 218_052.0
    target["relative_error"] = (218_052.0 - 36_592.0) / 36_592.0
    target["registry"] = {"family": "irs_soi"}
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )
    source_coverage = json.loads(
        (release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).read_text()
    )
    del source_coverage["fiscal_target_sources"]["cbo"]
    source_coverage["fiscal_target_sources"]["irs_soi"]["target_count"] += 1
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename=US_SOURCE_COVERAGE_DIAGNOSTICS_FILE,
        artifact_key="us_source_coverage",
        payload=source_coverage,
    )

    validate_release_dir(release_dir)


def test_exact_k_uk_gate_battery_requires_the_exclusion_receipt_fields(
    tmp_path: Path,
) -> None:
    """A report cannot simply omit expired_exclusions to dodge the
    empty-list expectation: the fields are part of the required detail
    schema (adversarial-review finding — the checks previously defaulted
    absent fields to empty)."""

    directory, payload = _write_battery_release(tmp_path)
    degenerate = payload["gates"]["uk_degenerate_release_surface"]["details"]
    del degenerate["expired_exclusions"]
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "honest aggregator detail schema" in failures
    assert "expired_exclusions" in failures


# ---------------------------------------------------------------------------
# Schema-4 gate-battery reports (the #611 executor).
# ---------------------------------------------------------------------------


def test_uk_gate_battery_pins_are_in_lockstep_with_the_contract() -> None:
    from microcosm.data import contract as contract_module

    assert contract_module._UK_GATE_BATTERY_PRODUCER == UK_GATE_BATTERY_PRODUCER
    assert (
        contract_module._UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION
        == UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION
    )
    assert (
        contract_module._UK_GATE_BATTERY_POLICY_SHA256 == UK_GATE_BATTERY_POLICY_SHA256
    )
    assert (
        contract_module._UK_GATE_BATTERY_GATES_MANIFEST_SHA256
        == UK_GATE_BATTERY_GATES_MANIFEST_SHA256
    )
    assert (
        contract_module._UK_GATE_BATTERY_SPEC_FINGERPRINT
        == UK_GATE_BATTERY_SPEC_FINGERPRINT
    )
    assert contract_module._UK_CHECK_FILE_POLICY_SHA256 == UK_CHECK_FILE_POLICY_SHA256
    assert (
        contract_module._UK_CHECK_FILE_GATES_MANIFEST_SHA256
        == UK_CHECK_FILE_GATES_MANIFEST_SHA256
    )
    assert (
        contract_module._UK_CHECK_FILE_SPEC_FINGERPRINT
        == UK_CHECK_FILE_SPEC_FINGERPRINT
    )
    assert contract_module._UK_GATE_BATTERY_ENTRY_IDS == frozenset(
        UK_GATE_BATTERY_ENTRIES
    )
    assert contract_module._UK_GATE_BATTERY_ENTRY_GATES == {
        entry_id: (gate, phase)
        for entry_id, (gate, phase, _detail) in UK_GATE_BATTERY_ENTRIES.items()
    }
    assert (
        contract_module._UK_GATE_BATTERY_DEGENERATE_EVIDENCE_SHA256
        == UK_GATE_BATTERY_DEGENERATE_EVIDENCE_SHA256
    )
    assert not hasattr(contract_module, "_UK_GATE_BATTERY_INPUT_MASS_EVIDENCE_SHA256")


def test_exact_k_uk_gate_battery_report_validates_end_to_end(tmp_path: Path) -> None:
    directory, _payload = _write_battery_release(tmp_path)

    validate_release_dir(directory)


def test_exact_k_uk_gate_battery_report_needs_no_signature(
    tmp_path: Path, monkeypatch
) -> None:
    """The report is tied to the build by the manifests' SHA-256 digests."""

    for variable in (
        "MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY",
        "POPULACE_UK_TERMINAL_GATE_SIGNING_KEY",
    ):
        monkeypatch.delenv(variable, raising=False)
    directory, payload = _write_battery_release(tmp_path)
    attestation = payload["attestation"]
    for field in ("signature_algorithm", "signing_key_sha256", "signature"):
        attestation.pop(field, None)
    attestation["schema_version"] = 7
    _write_terminal_and_refresh_manifest_hashes(directory, payload)

    try:
        validate_release_dir(directory)
    except ReleaseContractError as error:
        pytest.fail("\n".join(error.failures))


@pytest.mark.parametrize("schema_version", [3, 4, 6])
def test_exact_k_uk_gate_battery_rejects_unknown_report_schema(
    tmp_path: Path, schema_version: int
) -> None:
    # Schema 3, the legacy aggregator's report, has no path any more. Schema 4
    # named its stages by gates.json's phases.
    directory, payload = _write_battery_release(tmp_path)
    payload["schema_version"] = schema_version
    _rewrite_battery_report(directory, payload)

    assert (
        "terminal_gates.json schema_version must be 5 (gate battery), "
        f"got {schema_version}."
    ) in _battery_failures(directory)


def test_exact_k_uk_gate_battery_rejects_an_older_attestation_schema(
    tmp_path: Path,
) -> None:
    # Attestation schema 6 carried an HMAC signature; a report written by
    # that code is refused at upload.
    directory, payload = _write_battery_release(tmp_path)
    payload["attestation"]["schema_version"] = 6
    _write_terminal_and_refresh_manifest_hashes(directory, payload)

    assert "attestation.schema_version must be the integer 7" in _battery_failures(
        directory
    )


def test_exact_k_uk_gate_battery_rejects_a_non_candidate_report(
    tmp_path: Path,
) -> None:
    # A report produced off the candidate posture excused absent evidence;
    # promoting it into a release dir must fail even with an attestation
    # rebuilt from the body.
    directory, payload = _write_battery_release(tmp_path)
    payload["release_candidate"] = False
    _rewrite_battery_report(directory, payload)

    assert "release_candidate must be true" in _battery_failures(directory)


def test_exact_k_uk_gate_battery_rejects_a_synthetic_smoke_report(
    tmp_path: Path,
) -> None:
    # The executor writes synthetic_smoke into the body and the attestation of
    # every schema-5 report; a smoke build ran on a fixture and never ships.
    directory, payload = _write_battery_release(tmp_path)
    payload["synthetic_smoke"] = True
    _rewrite_battery_report(directory, payload)

    assert "synthetic_smoke must be false" in _battery_failures(directory)


def test_exact_k_uk_gate_battery_rejects_an_attestation_smoke_flag_off_the_body(
    tmp_path: Path,
) -> None:
    # Review of #1609: the attestation's own copy must restate the body's.
    # Only the attestation's copy differs, so only that check refuses it.
    directory, payload = _write_battery_release(tmp_path)
    payload["attestation"]["synthetic_smoke"] = True
    _write_terminal_and_refresh_manifest_hashes(directory, payload)

    failures = _battery_failures(directory)
    assert (
        "attestation.synthetic_smoke must equal the report body's synthetic_smoke"
        in failures
    )
    assert "synthetic_smoke must be false" not in failures


def test_exact_k_uk_gate_battery_rejects_loosened_input_mass_tolerance(
    tmp_path: Path,
) -> None:
    # The tolerance is committed spec, not report self-description: a report
    # claiming a looser fence still refuses with a rebuilt attestation.
    directory, payload = _write_battery_release(tmp_path)
    details = payload["gates"]["uk_input_mass_parity"]["details"]
    details["relative_tolerance"] = 50.0
    _rewrite_battery_report(directory, payload)

    assert "relative_tolerance must equal the committed spec value" in (
        _battery_failures(directory)
    )


def test_exact_k_uk_gate_battery_rejects_a_loosened_input_mass_drop_limit(
    tmp_path: Path,
) -> None:
    # The drop limit is committed spec too (microcosm#1095).
    directory, payload = _write_battery_release(tmp_path)
    details = payload["gates"]["uk_input_mass_parity"]["details"]
    details["maximum_relative_drop"] = 1.0
    _rewrite_battery_report(directory, payload)

    assert "maximum_relative_drop must equal the committed spec value" in (
        _battery_failures(directory)
    )


def test_exact_k_uk_gate_battery_rejects_a_passing_report_with_excess_drops(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    details = payload["gates"]["uk_input_mass_parity"]["details"]
    details["excess_drops"] = ["employment_income"]
    _rewrite_battery_report(directory, payload)

    assert "requires details.excess_drops to be an empty list" in (
        _battery_failures(directory)
    )


def test_exact_k_uk_gate_battery_rejects_a_blocked_report(tmp_path: Path) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["blocked_at_phase"] = "national.end"
    _rewrite_battery_report(directory, payload)

    assert "blocked_at_phase must be null" in _battery_failures(directory)


def test_exact_k_uk_gate_battery_recomputes_shippability(tmp_path: Path) -> None:
    # shippable: true is asserted but never trusted — a failed blocking
    # entry still refuses with an attestation rebuilt from the body.
    directory, payload = _write_battery_release(tmp_path)
    entry = payload["gates"]["uk_weight_ratio"]
    entry["status"] = "failed"
    entry["failures"] = ["seeded ratio failure"]
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "release-blocking with status 'failed'" in failures


def _fail_weight_ratio_as_measured(payload: dict, **details: object) -> None:
    """Fail ``uk_weight_ratio`` with failure text, keeping its details (plus
    ``details``), so only its status can refuse it."""

    entry = payload["gates"]["uk_weight_ratio"]
    entry["status"] = "failed"
    entry["failures"] = ["seeded ratio failure"]
    entry["details"].update(details)


def _assert_validates(directory: Path) -> None:
    try:
        validate_release_dir(directory)
    except ReleaseContractError as error:
        pytest.fail("\n".join(error.failures))


def test_exact_k_uk_gate_battery_accepts_the_run_conditions_and_waivers(
    tmp_path: Path,
) -> None:
    # A run records its conditions and waivers in the body and again in the
    # attestation, beside the fields of schemas 5 and 7.
    directory, payload = _write_battery_release(tmp_path)
    payload["conditions"] = {"exact_k": True}
    payload["waivers"] = {"uk_weight_ratio": ["--allow-weight-ratio"]}
    _rewrite_battery_report(directory, payload)

    written = json.loads((directory / UK_TERMINAL_GATE_REPORT_FILE).read_text())
    assert written["attestation"]["conditions"] == {"exact_k": True}
    assert written["attestation"]["waivers"] == {
        "uk_weight_ratio": ["--allow-weight-ratio"]
    }
    _assert_validates(directory)


def test_exact_k_uk_gate_battery_ships_a_waived_failure_its_gate_measured(
    tmp_path: Path,
) -> None:
    waived, payload = _write_battery_release(tmp_path / "waived")
    _fail_weight_ratio_as_measured(payload)
    payload["waivers"] = {"uk_weight_ratio": ["--allow-weight-ratio"]}
    _rewrite_battery_report(waived, payload)

    _assert_validates(waived)

    # The same failure without the waiver does not ship, as before; nor
    # does one whose waiver names another entry.
    for name, waivers in (
        ("unwaived", None),
        ("waives_another", {"uk_weight_ess": ["--allow-weight-ess"]}),
    ):
        directory, payload = _write_battery_release(tmp_path / name)
        _fail_weight_ratio_as_measured(payload)
        if waivers is not None:
            payload["waivers"] = waivers
        _rewrite_battery_report(directory, payload)

        failures = _battery_failures(directory)
        assert (
            "gates['uk_weight_ratio'] is release-blocking with status 'failed'; "
            "the release cannot ship it." in failures
        )


@pytest.mark.parametrize(
    "key", ["evaluation_error", "evidence_error", "returned_type", "returned_gate"]
)
def test_exact_k_uk_gate_battery_refuses_a_waived_failure_the_battery_failed_closed(
    tmp_path: Path, key: str
) -> None:
    # A waiver excuses a failure its gate measured, not a gate that could not
    # measure or whose evidence could not be attested.
    directory, payload = _write_battery_release(tmp_path)
    _fail_weight_ratio_as_measured(payload, **{key: {"type": "RuntimeError"}})
    payload["waivers"] = {"uk_weight_ratio": ["--allow-weight-ratio"]}
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "is release-blocking with status 'failed'" in failures
    assert f"the battery failed it closed (['{key}'])" in failures


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("conditions", ["exact_k"], "conditions must map non-empty condition"),
        ("conditions", {"exact_k": "yes"}, "conditions must map non-empty condition"),
        ("conditions", {"exact_k": 1}, "conditions must map non-empty condition"),
        ("conditions", {" ": True}, "conditions must map non-empty condition"),
        ("waivers", ["uk_weight_ratio"], "waivers must be an object keyed by entry"),
        (
            "waivers",
            {"uk_unknown": ["--allow-x"]},
            "waivers['uk_unknown'] names an entry the report's gates lack",
        ),
        ("waivers", {"uk_weight_ratio": []}, "must be a non-empty list of non-empty"),
        (
            "waivers",
            {"uk_weight_ratio": "--allow-x"},
            "must be a non-empty list of non-empty",
        ),
        (
            "waivers",
            {"uk_weight_ratio": ["--allow-x", " "]},
            "must be a non-empty list of non-empty",
        ),
    ],
)
def test_exact_k_uk_gate_battery_refuses_a_malformed_run_policy(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    # The attestation restates the same value, so only the shape refuses it.
    directory, payload = _write_battery_release(tmp_path)
    payload[field] = value
    _rewrite_battery_report(directory, payload)

    assert message in _battery_failures(directory)


def test_exact_k_uk_gate_battery_honours_only_a_well_formed_waiver(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    _fail_weight_ratio_as_measured(payload)
    payload["waivers"] = {"uk_weight_ratio": [" "]}
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "must be a non-empty list of non-empty flags or reasons" in failures
    assert "is release-blocking with status 'failed'" in failures


@pytest.mark.parametrize(
    ("body", "attestation", "field"),
    [
        ({"waivers": {"uk_weight_ratio": ["--allow-x"]}}, {}, "waivers"),
        (
            {"waivers": {"uk_weight_ratio": ["--allow-x"]}},
            {"waivers": {"uk_weight_ratio": ["--allow-y"]}},
            "waivers",
        ),
        ({}, {"conditions": {"exact_k": False}}, "conditions"),
        (
            {"conditions": {"exact_k": False}},
            {"conditions": {"exact_k": True}},
            "conditions",
        ),
    ],
)
def test_exact_k_uk_gate_battery_refuses_a_run_policy_the_attestation_does_not_restate(
    tmp_path: Path, body: dict, attestation: dict, field: str
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload.update(body)
    _refresh_gate_battery_attestation(payload)
    for key in _GATE_BATTERY_RUN_POLICY_FIELDS:
        payload["attestation"].pop(key, None)
    payload["attestation"].update(attestation)
    _write_terminal_and_refresh_manifest_hashes(directory, payload)

    assert f"attestation.{field} must equal the report body's {field}" in (
        _battery_failures(directory)
    )


@pytest.mark.parametrize("record", ["report", "attestation"])
def test_exact_k_uk_gate_battery_refuses_any_other_extra_field(
    tmp_path: Path, record: str
) -> None:
    # Only the run policy may ride beside the schema's fields.
    directory, payload = _write_battery_release(tmp_path)
    if record == "report":
        payload["notes"] = "hand-added"
        _rewrite_battery_report(directory, payload)
        expected = "terminal_gates.json (schema 5) must contain exactly"
    else:
        payload["attestation"]["notes"] = "hand-added"
        _write_terminal_and_refresh_manifest_hashes(directory, payload)
        expected = "terminal_gates.json attestation must contain exactly"

    assert expected in _battery_failures(directory)


def test_exact_k_uk_gate_battery_status_checks_cover_diagnostic_entries(
    tmp_path: Path,
) -> None:
    # The diagnostic label exempts an entry from the shippability recompute
    # and nothing else: a diagnostic gate that compared nothing, or that
    # carries a status outside the taxonomy, is still refused.
    for status, expected in (
        ("not_applicable", "claims not_applicable"),
        ("unreached", "is unreached"),
        ("error", "outside the taxonomy"),
    ):
        directory, payload = _write_battery_release(tmp_path / status)
        payload["gates"]["uk_local_target_fit"]["status"] = status
        _rewrite_battery_report(directory, payload)

        assert expected in _battery_failures(directory)


def test_exact_k_uk_gate_battery_rejects_relabelled_diagnostic_criticality(
    tmp_path: Path,
) -> None:
    # Criticality is pinned per entry, so a blocking gate cannot be relabelled
    # diagnostic to dodge the recompute, nor the reverse.
    directory, payload = _write_battery_release(tmp_path)
    payload["gates"]["uk_local_area_support"]["criticality"] = "diagnostic"
    _rewrite_battery_report(directory, payload)

    assert "criticality must be 'release_blocking'" in _battery_failures(directory)


def test_exact_k_uk_gate_battery_rejects_passed_entry_with_failures(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    entry = payload["gates"]["uk_weight_ratio"]
    entry["status"] = "failed"
    entry["failures"] = ["seeded ratio failure"]
    entry["status"] = "passed"
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "passed entries cannot carry failure text" in failures


def test_exact_k_uk_gate_battery_rejects_passed_entry_with_reason(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    entry = payload["gates"]["uk_weight_ratio"]
    entry["reason"] = "seeded caveat"
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "passed entries cannot carry a reason" in failures


def test_exact_k_uk_gate_battery_rejects_absent_evidence_without_reason(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    entry = payload["gates"]["uk_input_mass_parity"]
    entry["status"] = "evidence_absent"
    entry["details"] = {}
    entry["reason"] = None
    del payload["evidence_sha256"]["uk_input_mass_parity"]
    _rewrite_battery_report(directory, payload)
    build_path = directory / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["terminal_gate_evidence"] = dict(payload["evidence_sha256"])
    build_path.write_text(json.dumps(build))
    _refresh_terminal_manifest_hashes(directory)

    failures = _battery_failures(directory)
    assert "evidence_absent entries must carry a non-empty string reason" in failures


def test_exact_k_uk_gate_battery_rejects_failed_entry_without_failures(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    entry = payload["gates"]["uk_weight_ratio"]
    entry["status"] = "failed"
    entry["failures"] = []
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "failed entries must carry non-empty failure text" in failures


def test_exact_k_uk_gate_battery_reports_details_and_failures_type_errors(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    entry = payload["gates"]["uk_weight_ratio"]
    entry["details"] = []
    entry["failures"] = "seeded failure"
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert ".details must be an object" in failures
    assert ".failures must be a list" in failures


def test_exact_k_uk_gate_battery_rejects_excused_absent_evidence(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    entry = payload["gates"]["uk_input_mass_parity"]
    entry["status"] = "evidence_absent"
    entry["details"] = {}
    entry["reason"] = "missing evidence: input_mass_reference"
    del payload["evidence_sha256"]["uk_input_mass_parity"]
    _rewrite_battery_report(directory, payload)
    build_path = directory / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["terminal_gate_evidence"] = dict(payload["evidence_sha256"])
    build_path.write_text(json.dumps(build))
    _refresh_terminal_manifest_hashes(directory)

    failures = _battery_failures(directory)
    assert "release-blocking with status 'evidence_absent'" in failures


def test_exact_k_uk_gate_battery_rejects_a_missing_entry(tmp_path: Path) -> None:
    directory, payload = _write_battery_release(tmp_path)
    del payload["gates"]["uk_weight_ess"]
    _rewrite_battery_report(directory, payload)

    assert "exactly the declared UK entry ids" in _battery_failures(directory)


def test_exact_k_uk_gate_battery_rejects_an_uncertified_policy(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["policy_sha256"] = "b" * 64
    _rewrite_battery_report(directory, payload)

    assert "certified UK gate policy" in _battery_failures(directory)


def test_exact_k_uk_gate_battery_rejects_a_moved_manifest_digest(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["gates_manifest_sha256"] = "b" * 64
    _rewrite_battery_report(directory, payload)

    assert "committed uk/checks.json" in _battery_failures(directory)


def test_exact_k_uk_gate_battery_rejects_a_moved_spec_fingerprint(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["spec_fingerprint"] = "b" * 64
    _rewrite_battery_report(directory, payload)

    assert "spec_fingerprint does not match" in _battery_failures(directory)


def test_exact_k_uk_gate_battery_rejects_a_broken_diagnostics_link(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    payload["release_evidence"] = {"calibration_diagnostics_sha256": "b" * 64}
    _rewrite_battery_report(directory, payload)

    assert (
        "release_evidence.calibration_diagnostics_sha256 must match"
        in _battery_failures(directory)
    )


def test_exact_k_uk_gate_battery_rejects_a_mixed_exclusion_clock(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    details = payload["gates"]["uk_degenerate_release_surface"]["details"]
    details["exclusions_evaluated_on"] = "2026-01-01"
    _rewrite_battery_report(directory, payload)

    assert "exclusion-consuming gates must" in _battery_failures(directory)


def test_exact_k_uk_gate_battery_recomputes_the_outcome_digest(
    tmp_path: Path,
) -> None:
    # A detail edited after the attestation was built no longer matches its
    # recorded gate_outcomes_sha256.
    directory, payload = _write_battery_release(tmp_path)
    payload["gates"]["uk_weight_ratio"]["details"]["max_weight"] = 1.0e9
    _write_terminal_and_refresh_manifest_hashes(directory, payload)

    failures = _battery_failures(directory)
    assert "attestation.gate_outcomes_sha256 does not match" in failures


def test_exact_k_uk_gate_battery_accepts_any_reference_builds_evidence(
    tmp_path: Path,
) -> None:
    """The input-mass evidence digest covers the reference build's totals,
    which change with every cut, so no digest is pinned (microcosm#1095)."""

    directory, payload = _write_battery_release(tmp_path)
    payload["evidence_sha256"]["uk_input_mass_parity"] = "b" * 64
    _rewrite_battery_report(directory, payload)
    build_path = directory / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["terminal_gate_evidence"] = dict(payload["evidence_sha256"])
    build_path.write_text(json.dumps(build))
    _refresh_terminal_manifest_hashes(directory)

    validate_release_dir(directory)


def test_exact_k_uk_gate_battery_rejects_mixed_manifest_evidence_vocabulary(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    build_path = directory / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["terminal_gate_evidence"] = {
        "release_dataset": "a" * 64,
        **dict(payload["evidence_sha256"]),
    }
    build_path.write_text(json.dumps(build))

    failures = _battery_failures(directory)
    assert "mixes the legacy stage vocabulary" in failures


def test_exact_k_uk_gate_battery_rejects_a_diagnostic_relabel(tmp_path: Path) -> None:
    # Every entry in this vintage is release_blocking; a failed entry
    # relabeled diagnostic would dodge the shippability recompute.
    directory, payload = _write_battery_release(tmp_path)
    entry = payload["gates"]["uk_weight_ratio"]
    entry["status"] = "failed"
    entry["failures"] = ["seeded ratio failure"]
    entry["criticality"] = "diagnostic"
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "criticality must be 'release_blocking'" in failures


def test_exact_k_uk_gate_battery_rejects_a_not_applicable_excuse(
    tmp_path: Path,
) -> None:
    # No entry in this spec vintage declares an excuse, so not_applicable
    # cannot skip a gate's observables or drop its evidence requirement.
    directory, payload = _write_battery_release(tmp_path)
    entry = payload["gates"]["uk_input_mass_parity"]
    entry["status"] = "not_applicable"
    entry["details"] = {}
    entry["reason"] = "declared excused"
    _rewrite_battery_report(directory, payload)

    assert "no entry in this spec vintage declares an excuse" in _battery_failures(
        directory
    )


def test_exact_k_uk_gate_battery_pins_each_entrys_gate_and_phase(
    tmp_path: Path,
) -> None:
    directory, payload = _write_battery_release(tmp_path)
    entry = payload["gates"]["uk_weight_ratio"]
    entry["gate"] = "export_surface"
    entry["phase"] = "national.preflight"
    _rewrite_battery_report(directory, payload)

    failures = _battery_failures(directory)
    assert "gate must be 'uk_weight_ratio'" in failures
    assert "phase must be 'calibration.end'" in failures


def test_exact_k_uk_gate_battery_rejects_a_float_schema_version(
    tmp_path: Path,
) -> None:
    # 5.0 == 5 in Python; the dispatch and the checker must not let a
    # non-integer vintage route as one.
    directory, payload = _write_battery_release(tmp_path)
    payload["schema_version"] = 5.0
    _rewrite_battery_report(directory, payload)

    assert "schema_version must be 5 (gate battery), got None." in (
        _battery_failures(directory)
    )


def test_exact_k_uk_gate_battery_rejects_an_overridden_exclusion_register(
    tmp_path: Path,
) -> None:
    # The committed register is the policy of record: an overridden
    # register's evidence digest is never releasable, however honestly
    # the report self-describes it.
    directory, payload = _write_battery_release(tmp_path)
    payload["evidence_sha256"]["uk_degenerate_release_surface"] = "b" * 64
    _rewrite_battery_report(directory, payload)
    build_path = directory / "build_manifest.json"
    build = json.loads(build_path.read_text())
    build["terminal_gate_evidence"] = dict(payload["evidence_sha256"])
    build_path.write_text(json.dumps(build))
    _refresh_terminal_manifest_hashes(directory)

    assert "bind the committed exclusion register" in _battery_failures(directory)


# ---------------------------------------------------------------------------
# Evidence-tier release contract (microcosm#506)
# ---------------------------------------------------------------------------
#
# The evidence contract is a SIBLING of the certified one, not a relaxation:
# same required files, plus a mandatory non-empty known_failures block naming
# every recorded gate failure verbatim with an owner issue. The two tiers must
# never be confusable — an evidence manifest fails certified validation
# structurally (distinct schema marker), and a certified manifest fails
# evidence validation (no tier, no known_failures).

EVIDENCE_RELEASE_ID = "populace-us-2024-evidence-9f1260b-20260611"


def _known_failures() -> list[dict]:
    return [
        {
            "failure": (
                "SOI Table 1.4 national dollar fit failed: target "
                "'irs_soi.ty2023.table_1_4.all.capital_gain_distributions_amount"
                "@2024' has relative_error=-0.302, exceeding 0.25."
            ),
            "owner": "PolicyEngine/microcosm#487",
        },
        {
            "failure": (
                "QRF tail concentration failed: 7 sparse QRF-imputed columns "
                "concentrate past the top-k weighted-mass share bound."
            ),
            "owner": "PolicyEngine/microcosm#481",
        },
    ]


def _evidence_release_manifest(
    *,
    diagnostics_sha: str,
    source_coverage_sha: str,
    known_failures: list[dict] | None = None,
) -> dict:
    manifest = _release_manifest(
        EVIDENCE_RELEASE_ID,
        diagnostics_sha=diagnostics_sha,
        source_coverage_sha=source_coverage_sha,
    )
    manifest["schema_version"] = EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION
    manifest["tier"] = "evidence"
    manifest["known_failures"] = (
        _known_failures() if known_failures is None else known_failures
    )
    return manifest


def _evidence_build_manifest() -> dict:
    """The build manifest an --evidence-release run writes: the battery
    verdict records the same failure strings known_failures carries."""
    manifest = _build_manifest(EVIDENCE_RELEASE_ID)
    manifest["gates"]["calibration"] = {
        "passed": False,
        "failures": [entry["failure"] for entry in _known_failures()],
    }
    return manifest


def _evidence_calibration_diagnostics() -> dict:
    """Diagnostics as the evidence builder writes them: the merged terminal
    record rides in build.release_gates."""
    diagnostics = _calibration_diagnostics()
    diagnostics["build"] = {
        "release_gates": {
            "passed": False,
            "failures": [entry["failure"] for entry in _known_failures()],
        }
    }
    return diagnostics


@pytest.fixture
def evidence_release_dir(tmp_path: Path) -> Path:
    """A complete, evidence-contract-valid release directory."""
    return _write_evidence_release_dir(tmp_path)


def _write_evidence_release_dir(root: Path) -> Path:
    directory = root / "releases" / EVIDENCE_RELEASE_ID
    directory.mkdir(parents=True)
    _write_stored_inputs_evidence(directory)
    (directory / "build_manifest.json").write_text(
        json.dumps(_evidence_build_manifest())
    )
    (directory / "calibration_diagnostics.json").write_text(
        json.dumps(_evidence_calibration_diagnostics())
    )
    (directory / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).write_text(
        json.dumps(_source_coverage_diagnostics())
    )
    (directory / "release_manifest.json").write_text(
        json.dumps(
            _evidence_release_manifest(
                diagnostics_sha=_sha256(directory / "calibration_diagnostics.json"),
                source_coverage_sha=_sha256(
                    directory / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE
                ),
            )
        )
    )
    return directory


def _rewrite_evidence_manifest(evidence_release_dir: Path, mutate) -> None:
    manifest_path = evidence_release_dir / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    mutate(manifest)
    manifest_path.write_text(json.dumps(manifest))


def test_a_complete_evidence_release_passes(evidence_release_dir: Path) -> None:
    validate_evidence_release_dir(evidence_release_dir)


def test_evidence_release_binding_gate_evidence_validates(
    evidence_release_dir: Path,
) -> None:
    """An evidence-tier release is where a waived or failed verdict matters
    most: it binds the same gate evidence and still passes its contract, and
    the hash check covers each file there too."""
    filenames = _bind_gate_evidence(evidence_release_dir)
    validate_evidence_release_dir(evidence_release_dir)
    path = evidence_release_dir / filenames["qrf_tail_concentration"]
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    assert "artifact 'qrf_tail_concentration' declares sha256" in "\n".join(
        excinfo.value.failures
    )


def test_evidence_release_fails_the_certified_contract(
    evidence_release_dir: Path,
) -> None:
    """The structural guarantee: whatever gates failed, an evidence manifest
    can never certify — its schema marker alone refuses the certified tier."""
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert f"'schema_version' is {EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION!r}" in (
        failures
    )


def test_certified_release_fails_the_evidence_contract(release_dir: Path) -> None:
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "known_failures" in failures
    assert "tier" in failures
    assert EVIDENCE_RELEASE_ID_SEGMENT in failures


def test_evidence_release_requires_the_id_segment(tmp_path: Path) -> None:
    """An evidence-shaped manifest under a certified-shaped id is refused: the
    tier must be visible in the release id itself."""
    directory = tmp_path / "releases" / RELEASE_ID
    directory.mkdir(parents=True)
    _write_stored_inputs_evidence(directory)
    (directory / "build_manifest.json").write_text(json.dumps(_build_manifest()))
    (directory / "calibration_diagnostics.json").write_text(
        json.dumps(_calibration_diagnostics())
    )
    (directory / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE).write_text(
        json.dumps(_source_coverage_diagnostics())
    )
    manifest = _release_manifest(
        diagnostics_sha=_sha256(directory / "calibration_diagnostics.json"),
        source_coverage_sha=_sha256(directory / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE),
    )
    manifest["schema_version"] = EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION
    manifest["tier"] = "evidence"
    manifest["known_failures"] = _known_failures()
    (directory / "release_manifest.json").write_text(json.dumps(manifest))

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(directory)
    failures = "\n".join(excinfo.value.failures)
    assert EVIDENCE_RELEASE_ID_SEGMENT in failures


def test_evidence_release_refuses_uk_exact_k_ids(tmp_path: Path) -> None:
    """UK exact-k verdicts belong to the gate-battery lane (microcosm#611);
    the evidence tier is scoped to the US national artifact."""
    directory = tmp_path / "releases" / "populace-uk-2023-evidence-frs-k535080"
    directory.mkdir(parents=True)

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(directory)
    assert "no evidence-tier contract" in "\n".join(excinfo.value.failures)


def test_evidence_release_refuses_non_default_roles(
    evidence_release_dir: Path,
) -> None:
    """Local-area releases have their own contract (microcosm#398) and no
    adjudicated evidence-tier semantics."""
    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(dataset_role="non_default_local_area"),
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "evidence tier supports only" in failures


def test_evidence_release_rejects_empty_known_failures(
    evidence_release_dir: Path,
) -> None:
    """The tier exists to carry failures honestly; an empty block is invalid."""
    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(known_failures=[]),
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "non-empty 'known_failures'" in failures


def test_evidence_release_rejects_missing_known_failures(
    evidence_release_dir: Path,
) -> None:
    def _drop(manifest: dict) -> None:
        del manifest["known_failures"]

    _rewrite_evidence_manifest(evidence_release_dir, _drop)
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    assert "non-empty 'known_failures'" in "\n".join(excinfo.value.failures)


def test_evidence_known_failures_require_verbatim_failure_text(
    evidence_release_dir: Path,
) -> None:
    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(
            known_failures=[{"failure": "", "owner": "PolicyEngine/microcosm#487"}]
        ),
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "known_failures[0].failure" in failures


def test_evidence_known_failures_require_an_owner_issue_ref(
    evidence_release_dir: Path,
) -> None:
    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(
            known_failures=[
                {"failure": "QRF tail concentration failed: ...", "owner": "Max"}
            ]
        ),
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "known_failures[0].owner" in failures
    assert "issue reference" in failures


def test_evidence_known_failures_accept_issue_url_owners(
    evidence_release_dir: Path,
) -> None:
    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(
            known_failures=[
                {
                    "failure": entry["failure"],
                    "owner": "https://github.com/PolicyEngine/microcosm/issues/481",
                }
                for entry in _known_failures()
            ]
        ),
    )
    validate_evidence_release_dir(evidence_release_dir)


def test_evidence_release_requires_the_evidence_tier_field(
    evidence_release_dir: Path,
) -> None:
    def _drop(manifest: dict) -> None:
        del manifest["tier"]

    _rewrite_evidence_manifest(evidence_release_dir, _drop)
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    assert "'tier'" in "\n".join(excinfo.value.failures)


def test_evidence_release_rejects_certified_schema_version(
    evidence_release_dir: Path,
) -> None:
    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(
            schema_version=RELEASE_MANIFEST_SCHEMA_VERSION
        ),
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert f"{EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION!r}" in failures


BREACHED_CRITICAL_TARGET = (
    "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount@2024"
)


def _breach_critical_target(
    evidence_release_dir: Path, *, name: str = BREACHED_CRITICAL_TARGET
) -> None:
    """Push a critical row far past its blocking tolerance (the same breach
    the certified suite uses to prove a hard refusal), keeping the fixture's
    recorded build.release_gates block intact."""
    diagnostics = json.loads(
        (evidence_release_dir / "calibration_diagnostics.json").read_text()
    )
    target = next(row for row in diagnostics["targets"] if row["name"] == name)
    target["final_estimate"] = target["target"] * 0.35
    target["relative_error"] = -0.65
    _write_json_and_refresh_manifest_hash(
        evidence_release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )


def test_evidence_release_requires_breaches_to_be_acknowledged(
    evidence_release_dir: Path,
) -> None:
    """A critical breach the known_failures record does not name is refused:
    the tier records failures, it never hides them."""
    _breach_critical_target(evidence_release_dir)

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "must acknowledge the critical-target breach" in failures
    assert BREACHED_CRITICAL_TARGET in failures


def test_evidence_release_tolerates_acknowledged_critical_breaches(
    evidence_release_dir: Path,
) -> None:
    """The tier's point: the Build N-class breach ships as evidence once
    known_failures names it, instead of blocking the artifact — while the
    certified contract still refuses the same directory."""
    _breach_critical_target(evidence_release_dir)
    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(
            known_failures=[
                *manifest["known_failures"],
                {
                    "failure": (
                        "Fiscal critical target "
                        f"'{BREACHED_CRITICAL_TARGET}' breached its blocking "
                        "tolerance with relative_error=-0.6508."
                    ),
                    "owner": "PolicyEngine/microcosm#487",
                },
            ]
        ),
    )

    validate_evidence_release_dir(evidence_release_dir)

    with pytest.raises(ReleaseContractError):
        validate_release_dir(evidence_release_dir)


def test_evidence_release_requires_recorded_gate_failures_verbatim(
    evidence_release_dir: Path,
) -> None:
    """Every failure the build manifest records must ride into known_failures
    unmodified — a softened or dropped copy is refused."""
    recorded = (
        "SOI Table 1.4 national dollar fit failed: target "
        "'irs_soi.ty2023.table_1_4.all.capital_gain_distributions_amount@2024' "
        "has relative_error=-0.302, exceeding 0.25."
    )
    build_manifest = _build_manifest(EVIDENCE_RELEASE_ID)
    build_manifest["gates"]["calibration"] = {"passed": False, "failures": [recorded]}
    (evidence_release_dir / "build_manifest.json").write_text(
        json.dumps(build_manifest)
    )

    # The default fixture's first entry IS that verbatim string, so the
    # binding holds as-is.
    validate_evidence_release_dir(evidence_release_dir)

    # Softening one character of the recorded string breaks the binding.
    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(
            known_failures=[
                {
                    "failure": recorded.replace("-0.302", "-0.03"),
                    "owner": "PolicyEngine/microcosm#487",
                }
            ]
        ),
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "gates.calibration.failures entry verbatim" in failures


def test_evidence_release_scope_requires_the_us_prefix(tmp_path: Path) -> None:
    """A generic id with the segment must not buy a weaker contract by
    deactivating the US-specific requirements."""
    directory = tmp_path / "releases" / "acme-evidence-build"
    directory.mkdir(parents=True)

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(directory)
    assert "out of scope" in "\n".join(excinfo.value.failures)


def test_evidence_release_binds_failed_source_coverage_gate(
    evidence_release_dir: Path,
) -> None:
    """A failed coverage gate no longer blocks the evidence tier, but each of
    its recorded failures must ride into known_failures (the builder records
    them with a gate-family prefix) — unacknowledged, the release refuses."""
    payload = _source_coverage_diagnostics()
    payload["gate"] = {
        "name": "us_source_coverage",
        "passed": False,
        "failures": ["social_security_ssi/ssa-ssi-table-7b1-2024 missing"],
    }
    _write_json_and_refresh_manifest_hash(
        evidence_release_dir,
        filename=US_SOURCE_COVERAGE_DIAGNOSTICS_FILE,
        artifact_key="us_source_coverage",
        payload=payload,
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    assert "gate.failures entry within an entry" in "\n".join(excinfo.value.failures)

    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(
            known_failures=[
                *manifest["known_failures"],
                {
                    "failure": (
                        "Source coverage failed: "
                        "social_security_ssi/ssa-ssi-table-7b1-2024 missing"
                    ),
                    "owner": "PolicyEngine/microcosm#470",
                },
            ]
        ),
    )
    validate_evidence_release_dir(evidence_release_dir)


def test_evidence_release_requires_the_battery_record_to_exist(
    evidence_release_dir: Path,
) -> None:
    """Deleting a locally checkable record must fail CLOSED, not silently
    disable its binding (sol round-2 finding)."""
    build_manifest = _evidence_build_manifest()
    del build_manifest["gates"]["calibration"]
    (evidence_release_dir / "build_manifest.json").write_text(
        json.dumps(build_manifest)
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "gates.calibration.failures must be a list of strings" in failures


def test_evidence_release_requires_the_terminal_record_to_exist(
    evidence_release_dir: Path,
) -> None:
    diagnostics = _evidence_calibration_diagnostics()
    del diagnostics["build"]
    _write_json_and_refresh_manifest_hash(
        evidence_release_dir,
        filename="calibration_diagnostics.json",
        artifact_key="calibration_diagnostics",
        payload=diagnostics,
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "build.release_gates.failures must be a list of strings" in failures


def test_evidence_breach_acknowledgment_rejects_substring_collisions(
    evidence_release_dir: Path,
) -> None:
    """An entry naming actc_amount must not satisfy a ctc_amount breach: the
    acknowledgment match is name-delimited, not substring (sol round-2)."""
    ctc_name = "irs_soi.ty2022.historic_table_2.us.all.ctc_amount@2024"
    actc_name = "irs_soi.ty2022.historic_table_2.us.all.actc_amount@2024"
    _breach_critical_target(evidence_release_dir, name=ctc_name)
    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(
            known_failures=[
                *manifest["known_failures"],
                {
                    "failure": f"Fiscal critical target '{actc_name}' drifted.",
                    "owner": "PolicyEngine/microcosm#487",
                },
            ]
        ),
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "must acknowledge the critical-target breach" in failures

    _rewrite_evidence_manifest(
        evidence_release_dir,
        lambda manifest: manifest.update(
            known_failures=[
                *manifest["known_failures"],
                {
                    "failure": f"Fiscal critical target '{ctc_name}' breached.",
                    "owner": "PolicyEngine/microcosm#487",
                },
            ]
        ),
    )
    validate_evidence_release_dir(evidence_release_dir)


def test_evidence_release_still_enforces_required_files(
    evidence_release_dir: Path,
) -> None:
    (evidence_release_dir / "calibration_diagnostics.json").unlink()
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "required file 'calibration_diagnostics.json' is missing." in failures


def test_evidence_release_still_enforces_artifact_hashes(
    evidence_release_dir: Path,
) -> None:
    (evidence_release_dir / "calibration_diagnostics.json").write_text(
        json.dumps(_calibration_diagnostics() | {"options": {"epochs": 121}})
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    failures = "\n".join(excinfo.value.failures)
    assert "declares sha256" in failures


def test_evidence_release_still_enforces_build_id_match(
    evidence_release_dir: Path,
) -> None:
    build_manifest = _build_manifest(EVIDENCE_RELEASE_ID)
    build_manifest["build_id"] = "populace-us-2024-evidence-other-20260611"
    (evidence_release_dir / "build_manifest.json").write_text(
        json.dumps(build_manifest)
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    assert "the directory name IS the" in "\n".join(excinfo.value.failures)


def test_evidence_release_still_enforces_dirty_git_refusal(
    evidence_release_dir: Path,
) -> None:
    """Evidence tier relaxes gate verdicts, never provenance."""
    build_manifest = _build_manifest(EVIDENCE_RELEASE_ID)
    build_manifest["code"]["git_dirty"] = True
    (evidence_release_dir / "build_manifest.json").write_text(
        json.dumps(build_manifest)
    )
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(evidence_release_dir)
    assert "'code.git_dirty' must be false" in "\n".join(excinfo.value.failures)


# --- The evidence tier in the build-folder layout (microcosm#1570) ---------
#
# After the US switch an evidence-tier build is published into the evidence
# release, ``releases/microcosm-us-2024-evidence/<build>/``. The directory is
# named after the release, so the tier and the US scope are read from the
# build ID both manifests carry as ``build``.


def _evidence_failures(release_dir: Path) -> str:
    with pytest.raises(ReleaseContractError) as excinfo:
        validate_evidence_release_dir(release_dir)
    return "\n".join(excinfo.value.failures)


def test_a_build_folder_evidence_release_validates(
    evidence_release_dir: Path,
) -> None:
    evidence = _as_us_build_folder_release(
        evidence_release_dir, release=US_EVIDENCE_RELEASE, build=EVIDENCE_RELEASE_ID
    )
    write_us_release_certification(evidence)

    assert _contract_failures(evidence, evidence=True) == []


def test_an_evidence_release_without_a_certification_is_refused(
    evidence_release_dir: Path,
) -> None:
    evidence = _as_us_build_folder_release(
        evidence_release_dir, release=US_EVIDENCE_RELEASE, build=EVIDENCE_RELEASE_ID
    )

    failures = _contract_failures(evidence, evidence=True)

    assert any(
        failure.startswith("release_certification.json is missing")
        for failure in failures
    ), failures


def test_an_evidence_build_certified_before_the_record_carries_the_block_in_both_manifests(
    evidence_release_dir: Path,
) -> None:
    evidence = _as_us_build_folder_release(
        evidence_release_dir, release=US_EVIDENCE_RELEASE, build=EVIDENCE_RELEASE_ID
    )

    _add_old_certification_block(evidence, "release_manifest.json")
    assert any(
        failure.startswith("release_certification.json is missing")
        for failure in _contract_failures(evidence, evidence=True)
    )
    _add_old_certification_block(evidence, "build_manifest.json")
    assert _contract_failures(evidence, evidence=True) == []


def test_an_evidence_record_sits_at_the_evidence_tier(
    evidence_release_dir: Path,
) -> None:
    evidence = _as_us_build_folder_release(
        evidence_release_dir, release=US_EVIDENCE_RELEASE, build=EVIDENCE_RELEASE_ID
    )
    write_us_release_certification(
        evidence,
        lambda record: record.update(
            tier="certified", us={**record["us"], "evidence_failure_owners": None}
        ),
    )

    failures = _contract_failures(evidence, evidence=True)

    assert any(
        f"tier 'certified' is not the tier of {US_EVIDENCE_RELEASE!r} ('evidence')"
        in failure
        for failure in failures
    ), failures


def test_an_evidence_release_takes_only_the_shared_record(
    evidence_release_dir: Path,
) -> None:
    """A UK certification's kind is never an evidence build's record."""
    evidence = _as_us_build_folder_release(
        evidence_release_dir, release=US_EVIDENCE_RELEASE, build=EVIDENCE_RELEASE_ID
    )
    write_release_certification(evidence, {"kind": "uk_release_certification"})

    failures = _contract_failures(evidence, evidence=True)

    assert any(
        f"kind must be {RELEASE_CERTIFICATION_KIND!r}" in failure
        for failure in failures
    ), failures


def test_a_build_folder_evidence_build_cannot_declare_annual_years(
    evidence_release_dir: Path,
) -> None:
    """In the build-folder layout only builds of the annual release declare
    ``metadata.dataset_years``; an evidence build that does is refused."""
    evidence = _as_us_build_folder_release(
        evidence_release_dir, release=US_EVIDENCE_RELEASE, build=EVIDENCE_RELEASE_ID
    )

    def declare_annual_years(manifest):
        manifest.setdefault("metadata", {})["dataset_years"] = {
            "microcosm_us_2024": {"2024": "microcosm_us_2024"}
        }

    _rewrite_release_manifest(evidence, declare_annual_years)

    failures = _evidence_failures(evidence)

    assert "dataset_years" in failures
    assert US_ANNUAL_RELEASE in failures


def test_a_build_folder_evidence_release_fails_the_certified_contract(
    evidence_release_dir: Path,
) -> None:
    """The evidence schema marker still refuses the certified tier."""
    evidence = _as_us_build_folder_release(
        evidence_release_dir, release=US_EVIDENCE_RELEASE, build=EVIDENCE_RELEASE_ID
    )

    with pytest.raises(ReleaseContractError) as excinfo:
        validate_release_dir(evidence)

    failures = "\n".join(excinfo.value.failures)
    assert f"'schema_version' is {EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION!r}" in (
        failures
    )


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        # A certified build's ID does not name the tier.
        (RELEASE_ID, EVIDENCE_RELEASE_ID_SEGMENT),
        # A build ID that is not a US build's buys no weaker contract.
        ("acme-evidence-build", "out of scope"),
    ],
)
def test_a_build_folder_evidence_release_checks_the_build_id(
    evidence_release_dir: Path, build: str, expected: str
) -> None:
    """The segment and the US scope apply to the build ID, since the
    directory is named after the release."""
    evidence = _as_us_build_folder_release(
        evidence_release_dir, release=US_EVIDENCE_RELEASE, build=build
    )

    failures = _evidence_failures(evidence)

    assert expected in failures
    assert repr(build) in failures


def test_a_build_folder_evidence_release_names_its_build_in_both_manifests(
    evidence_release_dir: Path,
) -> None:
    evidence = _as_us_build_folder_release(
        evidence_release_dir, release=US_EVIDENCE_RELEASE, build=EVIDENCE_RELEASE_ID
    )
    other_build = "populace-us-2024-evidence-0000000-20260612"
    build_path = evidence / "build_manifest.json"
    build_manifest = json.loads(build_path.read_text())
    build_manifest["build"] = other_build
    build_path.write_text(json.dumps(build_manifest))

    failures = _evidence_failures(evidence)

    assert "name different builds" in failures
    assert other_build in failures


def test_an_evidence_build_is_refused_outside_the_evidence_release(
    evidence_release_dir: Path,
) -> None:
    """An evidence build in the national release (the repository's default)
    is refused, though both releases declare the same dataset file."""
    national = _as_us_build_folder_release(
        evidence_release_dir, release=US_NATIONAL_RELEASE, build=EVIDENCE_RELEASE_ID
    )

    failures = _evidence_failures(national)

    assert US_EVIDENCE_RELEASE in failures
    assert US_NATIONAL_RELEASE in failures


def test_a_build_folder_evidence_release_declares_its_dataset_file(
    evidence_release_dir: Path,
) -> None:
    evidence = _as_us_build_folder_release(
        evidence_release_dir, release=US_EVIDENCE_RELEASE, build=EVIDENCE_RELEASE_ID
    )

    def keep_the_old_name(manifest):
        manifest["artifacts"]["microcosm_us_2024"]["path"] = "populace_us_2024.h5"

    _rewrite_release_manifest(evidence, keep_the_old_name)

    failures = _evidence_failures(evidence)

    assert "microcosm_us_2024.h5" in failures
    assert "populace_us_2024.h5" in failures


def test_breach_acknowledgment_matching_is_name_delimited() -> None:
    from microcosm.data import contract as contract_module

    assert not contract_module._token_appears_delimited(
        "ctc_amount@2024", "an entry about actc_amount@2024 only"
    )
    assert contract_module._token_appears_delimited(
        "ctc_amount@2024", "the ctc_amount@2024 row breached"
    )
    # A dotted-name suffix is not the name.
    assert not contract_module._token_appears_delimited(
        "b.c@2024", "this names a.b.c@2024"
    )


# --- UK release certification (microcosm#757 B5) ---------------------------


def _green_uk_certification(
    *,
    release_id: str = "uk-757-first-certified-cut",
    diagnostics_sha256: str = "c" * 64,
    part_shas: dict[str, str] | None = None,
    score_receipt_sha256: str = "d" * 64,
    reform_validation_sha256: str = "e" * 64,
    candidate_filename: str = "microcosm_uk_2024.h5",
    candidate_sha256: str = "b" * 64,
) -> dict:
    """A schema-4 certification: no ``attestation`` block, no signature."""
    parts = {}
    for part_name, scope in contract._UK_CERTIFICATION_PART_SCOPES.items():
        parts[part_name] = {
            "path": f"{part_name}.json",
            "sha256": (part_shas or {}).get(part_name, "a" * 64),
            "release_id": release_id,
            "phases": list(contract._UK_CERTIFICATION_PART_PHASES[part_name]),
            "entry_ids": sorted(scope),
            "gates_manifest_sha256": contract._UK_CERTIFICATION_PART_DIGESTS[part_name][
                "gates_manifest_sha256"
            ],
            "policy_sha256": contract._UK_CERTIFICATION_PART_DIGESTS[part_name][
                "policy_sha256"
            ],
            "statuses": {"passed": len(scope)},
        }
    return {
        "schema_version": 4,
        "kind": "uk_release_certification",
        "country": "uk",
        "release_id": release_id,
        "candidate": {
            "name": "microcosm_uk_2024",
            "filename": candidate_filename,
            "sha256": candidate_sha256,
            "size_bytes": 1,
        },
        "parent_spine": {"sha256": "a" * 64},
        "reference": {
            "release": "microcosm-uk-2024-25-national",
            "build": "uk-frs-calibration-attempt-20261107T020434Z-eeb6093e",
            "filename": "microcosm_uk_2024_25.h5",
            "sha256": "9" * 64,
            "built_with_model_package": {
                "name": "policyengine-uk",
                "version": "2.174.1",
            },
            "selection": "current",
        },
        "since_baseline": {
            "baseline": (
                "microcosm-uk-2024-25-national@"
                "uk-frs-calibration-attempt-20261107T020434Z-eeb6093e"
            ),
            "restarted_from": None,
            "input_mass_ratios": {"employment_income": 1.02},
            "input_mass_left": {
                "gift_aid": {
                    "reason": "thin",
                    "last_ratio": 0.9,
                    "last_build": (
                        "microcosm-uk-2024-25-national@"
                        "uk-frs-calibration-attempt-20261107T020434Z-eeb6093e"
                    ),
                }
            },
            "baseline_inputs": ["employment_income", "gift_aid"],
            "inputs_dropped": ["gift_aid"],
        },
        "parts": parts,
        "spec": {
            "gates_manifest_sha256": UK_CHECK_FILE_GATES_MANIFEST_SHA256,
            "policy_sha256": UK_CHECK_FILE_POLICY_SHA256,
            "spec_fingerprint": UK_CHECK_FILE_SPEC_FINGERPRINT,
            "declared_entry_count": len(contract._UK_CHECK_FILE_ENTRY_IDS),
            "declared_phases": list(contract._UK_CHECK_FILE_STAGES),
            "certification_excluded_gate_ids": sorted(
                contract._UK_CERTIFICATION_EXCLUDED_GATE_IDS
            ),
        },
        "doctrine": {"payload": {"epochs": 1500}, "overrides": {}},
        "diagnostics_sha256": diagnostics_sha256,
        "score_receipt": {
            "filename": "score_vs_reference.json",
            "sha256": score_receipt_sha256,
        },
        "reform_validation": {
            "filename": "reform_validation.json",
            "sha256": reform_validation_sha256,
            "reform_ids": ["uk_basic_rate_plus_1p", "uk_vat_standard_rate_plus_1pp"],
        },
        "exclusions_evaluated_on": "2026-08-27",
        "shippable": True,
    }


def _certification_failures(certification: dict) -> list[str]:
    failures: list[str] = []
    contract._check_uk_release_certification(
        certification,
        release_id="uk-757-first-certified-cut",
        calibration_diagnostics_sha256="c" * 64,
        failures=failures,
    )
    return failures


def test_uk_release_certification_green() -> None:
    certification = _green_uk_certification()
    assert _certification_failures(certification) == []


def test_uk_release_certification_refusals() -> None:
    certification = _green_uk_certification()
    certification["shippable"] = False
    assert any(
        "does not certify a shippable candidate" in line
        for line in _certification_failures(certification)
    )

    certification = _green_uk_certification()
    certification["parts"]["release_cut"]["statuses"] = {"passed": 15, "failed": 1}
    failures = _certification_failures(certification)
    assert any("statuses" in line for line in failures)
    assert any("does not certify a shippable" in line for line in failures)

    certification = _green_uk_certification()
    certification["parts"]["spine"]["entry_ids"] = sorted(
        set(certification["parts"]["spine"]["entry_ids"]) - {"uk_brma_enum_domain"}
    )
    assert any("entry_ids" in line for line in _certification_failures(certification))

    certification = _green_uk_certification()
    certification["parts"]["calibration_seam"]["gates_manifest_sha256"] = "e" * 64
    assert any(
        "scoped manifest digest" in line
        for line in _certification_failures(certification)
    )

    certification = _green_uk_certification()
    certification["diagnostics_sha256"] = "f" * 64
    assert any(
        "diagnostics_sha256" in line for line in _certification_failures(certification)
    )

    # The parent spine the release cut measured is named by digest.
    certification = _green_uk_certification()
    certification["parent_spine"] = {"sha256": "not-a-digest"}
    assert any(
        "parent_spine.sha256" in line for line in _certification_failures(certification)
    )
    certification = _green_uk_certification()
    del certification["parent_spine"]
    assert any(
        "must carry exactly the certification fields" in line
        for line in _certification_failures(certification)
    )

    # Schema 3 carries no signature: schema 2's attestation block is no
    # longer a certification field.
    certification = _green_uk_certification()
    certification["attestation"] = {
        "producer": "microcosm.build.uk_runtime.release_certification",
        "signature_algorithm": "hmac-sha256",
        "signing_key_sha256": "a" * 64,
        "signature": "b" * 64,
    }
    assert any(
        "must carry exactly the certification fields" in line
        for line in _certification_failures(certification)
    )

    certification = _green_uk_certification()
    del certification["score_receipt"]
    assert any(
        "exactly the certification fields" in line
        for line in _certification_failures(certification)
    )

    # Schema 2 names the build the cut was compared with (microcosm#1095);
    # a schema-1 certification against the enhanced FRS no longer validates.
    certification = _green_uk_certification()
    del certification["reference"]
    assert any(
        "exactly the certification fields" in line
        for line in _certification_failures(certification)
    )
    for broken in (
        {"release": "microcosm-uk-2024-25-dense"},
        {"sha256": "not-a-digest"},
        {"built_with_model_package": {"name": "policyengine-us", "version": "1"}},
        # A pinned reference is recorded as such (the review of microcosm#1574).
        {"selection": "latest"},
    ):
        certification = _green_uk_certification()
        certification["reference"].update(broken)
        assert any(
            "reference must be a build of" in line
            for line in _certification_failures(certification)
        ), broken
    # The change since a fixed baseline (the review of microcosm#1574).
    left = _green_uk_certification()["since_baseline"]["input_mass_left"]["gift_aid"]
    for broken in (
        {"baseline": "microcosm-uk-2024-25-dense@x"},
        {"input_mass_ratios": {"employment_income": -1.0}},
        {"inputs_dropped": ["not_a_baseline_input"]},
        # Round 2 of the review: each column that left the chain says why,
        # with its last ratio and build, and is no longer in the ratios.
        {"input_mass_left": {"gift_aid": {**left, "reason": "vanished"}}},
        {"input_mass_left": {"gift_aid": {**left, "last_ratio": -0.5}}},
        {"input_mass_left": {"gift_aid": {**left, "last_build": "elsewhere"}}},
        {"input_mass_left": {"employment_income": left}},
        {"input_mass_left": ["gift_aid"]},
    ):
        certification = _green_uk_certification()
        certification["since_baseline"].update(broken)
        assert any(
            "since_baseline must name a national baseline" in line
            for line in _certification_failures(certification)
        ), broken
    certification = _green_uk_certification()
    del certification["since_baseline"]["inputs_dropped"]
    assert any(
        "since_baseline must record exactly" in line
        for line in _certification_failures(certification)
    )
    # A chain that starts anywhere but the national origin has restarted,
    # and says so; one that starts there has not.
    origin = contract._UK_NATIONAL_SINCE_BASELINE_ORIGIN
    for baseline, restarted_from, ok in (
        (origin, None, True),
        (origin, origin, False),
        ("microcosm-uk-2024-25-national@older", origin, True),
        ("microcosm-uk-2024-25-national@older", None, False),
    ):
        certification = _green_uk_certification()
        certification["since_baseline"].update(
            {"baseline": baseline, "restarted_from": restarted_from}
        )
        failures = _certification_failures(certification)
        assert ok != any("restarted_from" in line for line in failures), (
            baseline,
            restarted_from,
        )
    certification = _green_uk_certification()
    certification["schema_version"] = 3
    assert any(
        "schema_version must be the integer 4, got 3" in line
        for line in _certification_failures(certification)
    )


def test_a_uk_certification_declares_every_check_file_stage() -> None:
    """A UK certification declares the check file's eleven stages and counts
    its entries, the household-base and the certifier's own among them: a
    record that lists today's seven stages, or counts the entries without
    the ten 2.1 · 1 added, is refused, and the record leaves out the
    certifier's own entries, which are decided in their own part file, the
    candidate pre-flight's (``local_release``) and the national build's feed
    pin (``national_feed``, 2.1 · 4), decided in its part file too."""
    assert contract._UK_CHECK_FILE_STAGES == (
        "spine.assembled",
        "spine.transferred",
        "calibration.household_base",
        "calibration.end",
        "national_feed.pin",
        "national.preflight",
        "national.end",
        "national_release.final",
        "local.end",
        "local_diagnostic.end",
        "local_release.final",
        "national_promotion.provenance",
        "national_promotion.current_build",
        "local_promotion.provenance",
        "local_promotion.current_build",
    )
    added = {
        "uk_household_base_spine_checks_passed",
        "uk_household_base_roster",
        "uk_household_base_national_shape",
        "uk_household_base_isa_income_contract",
        "uk_national_area_basis_exclusion_signed",
        "uk_national_household_base_geography",
        "uk_national_household_base_package",
        "uk_national_reform_validation_complete",
        "uk_national_no_clone_index",
        "uk_national_score_receipt",
    }
    assert added <= contract._UK_CHECK_FILE_ENTRY_IDS
    assert not added & set(contract._UK_GATE_BATTERY_ENTRY_IDS)
    certification = _green_uk_certification()
    assert _certification_failures(certification) == []
    assert set(certification["spec"]["certification_excluded_gate_ids"]) >= {
        entry_id
        for entry_id in added
        if entry_id.startswith("uk_national_")
        and entry_id != "uk_national_area_basis_exclusion_signed"
    }
    assert certification["parts"]["calibration_seam"]["statuses"] == {"passed": 14}
    feed_pin = "uk_national_ledger_feed_pin"
    assert contract._UK_CHECK_FILE_ENTRY_GATES[feed_pin] == (
        "uk_ledger_feed_pin",
        "national_feed.pin",
    )
    assert feed_pin not in contract._UK_GATE_BATTERY_ENTRY_IDS
    assert feed_pin in certification["spec"]["certification_excluded_gate_ids"]

    for left_out in (
        ("calibration.household_base", "national_release.final"),
        ("national_feed.pin",),
    ):
        certification = _green_uk_certification()
        certification["spec"]["declared_phases"] = [
            stage for stage in contract._UK_CHECK_FILE_STAGES if stage not in left_out
        ]
        assert any(
            "declared_phases" in line for line in _certification_failures(certification)
        ), left_out
    certification = _green_uk_certification()
    certification["spec"]["declared_entry_count"] -= len(added)
    assert any(
        "declared_entry_count" in line
        for line in _certification_failures(certification)
    )


def test_a_uk_certification_counts_and_leaves_out_the_promotion_entries() -> None:
    """The check file's promotion entries (2.1 · 5, and 3.1 · 1's provenance
    entries) are counted among its entries and, since no national part
    evaluates them, left out of the certified union: a record that leaves
    them out of its excluded entries is refused."""
    promotion = {
        "uk_national_build_commit_on_main": (
            "uk_build_commit_on_main",
            "national_promotion.provenance",
        ),
        "uk_national_reference_is_current_build": (
            "uk_reference_is_current_build",
            "national_promotion.provenance",
        ),
        "uk_local_build_commit_on_main": (
            "uk_build_commit_on_main",
            "local_promotion.provenance",
        ),
        "uk_national_current_build_comparison": (
            "uk_current_build_comparison",
            "national_promotion.current_build",
        ),
        "uk_local_current_build_comparison": (
            "uk_current_build_comparison",
            "local_promotion.current_build",
        ),
    }
    for entry_id, (check, stage) in promotion.items():
        assert contract._UK_CHECK_FILE_ENTRY_GATES[entry_id] == (check, stage)
    assert set(promotion) <= contract._UK_CHECK_FILE_ENTRY_IDS
    assert set(promotion) <= contract._UK_CERTIFICATION_EXCLUDED_GATE_IDS
    certification = _green_uk_certification()
    assert _certification_failures(certification) == []
    certification["spec"]["certification_excluded_gate_ids"] = sorted(
        set(certification["spec"]["certification_excluded_gate_ids"]) - set(promotion)
    )
    assert any(
        "certification_excluded_gate_ids" in line
        for line in _certification_failures(certification)
    )


def test_a_schema_2_certification_is_refused_by_its_schema() -> None:
    """A certification composed before signatures were removed (schema 2,
    with its attestation block) is refused with a message that names the
    schema the contract needs, not only the extra field."""

    certification = _green_uk_certification()
    certification["schema_version"] = 2
    certification["attestation"] = {
        "producer": "microcosm.build.uk_runtime.release_certification",
        "signature_algorithm": "hmac-sha256",
        "signing_key_sha256": "a" * 64,
        "signature": "b" * 64,
    }
    assert any(
        "schema_version must be the integer 4, got 2" in line
        for line in _certification_failures(certification)
    )


def test_national_line_artifacts_require_the_certification(tmp_path) -> None:
    # A release that ships any national-line gate part without the composed
    # certification must refuse: the shippability verdict lives only in the
    # certification, so its omission cannot validate clean (green-by-absence).
    release_dir = tmp_path / "uk-757-first-certified-cut"
    release_dir.mkdir()
    (release_dir / "release_cut_gates.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ReleaseContractError) as caught:
        validate_release_dir(release_dir)
    assert any(
        "release_certification.json is missing while national-line" in line
        for line in caught.value.failures
    )

    # A calibration-seam-scoped terminal report is a national-line part too.
    seam_dir = tmp_path / "uk-757-seam-only"
    seam_dir.mkdir()
    (seam_dir / "terminal_gates.json").write_text(
        '{"posture": "calibration_seam"}', encoding="utf-8"
    )
    with pytest.raises(ReleaseContractError) as caught:
        validate_release_dir(seam_dir)
    assert any(
        "release_certification.json is missing while national-line" in line
        for line in caught.value.failures
    )

    # With the certification present the omission failure clears (the file's
    # own validation and the base required-files failures still apply).
    (release_dir / "release_certification.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ReleaseContractError) as caught:
        validate_release_dir(release_dir)
    assert not any(
        "is missing while national-line" in line for line in caught.value.failures
    )
    assert any(
        "must carry exactly the certification fields" in line
        for line in caught.value.failures
    )


def test_national_release_id_requires_the_certification() -> None:
    from microcosm.data.contract import required_release_files

    required = required_release_files("microcosm-uk-2024-25-national")
    assert "release_certification.json" in required
    assert "release_certification.json" not in required_release_files(
        "dev-757-rebind-proof"
    )


# --- The shared certification record of a UK build (tracker task 7b · 6) ---


def _uk_shared_record(directory: Path) -> dict:
    """The shared record of the UK national fixture: the content of the
    certification the fixture carries, in the shared record's fields."""

    old = json.loads((directory / UK_RELEASE_CERTIFICATION_FILE).read_text())
    release = json.loads((directory / "release_manifest.json").read_text())
    return {
        "schema_version": 1,
        "kind": RELEASE_CERTIFICATION_KIND,
        "country": "uk",
        "release": UK_NATIONAL_RELEASE_ID,
        "build": release["build"],
        "tier": "certified",
        "certified": True,
        "dataset": {
            "filename": old["candidate"]["filename"],
            "sha256": old["candidate"]["sha256"],
            "size_bytes": 1,
        },
        "code": {
            "repository": "PolicyEngine/microcosm",
            "git_commit": GIT_COMMIT,
            "git_dirty": False,
        },
        "build_commit": GIT_COMMIT,
        "changed_since_build": [],
        "build_record": {"sha256": "e" * 64},
        "checks": {
            part: {"filename": filename, "sha256": old["parts"][part]["sha256"]}
            for part, filename in UK_CERTIFICATION_PART_FILES.items()
        },
        "reform_validation": {
            "filename": UK_CERTIFICATION_REFORM_VALIDATION_FILE,
            "sha256": old["reform_validation"]["sha256"],
        },
        "comparison": {
            "reference": old["reference"],
            "report": {
                "filename": UK_CERTIFICATION_SCORE_RECEIPT_FILE,
                "sha256": old["score_receipt"]["sha256"],
            },
        },
        "overrides": [],
        "uk": {
            "candidate_name": old["candidate"]["name"],
            "parent_spine": old["parent_spine"],
            "since_baseline": old["since_baseline"],
            "parts": old["parts"],
            "spec": old["spec"],
            "doctrine": old["doctrine"],
            "diagnostics_sha256": old["diagnostics_sha256"],
            "score_evaluation": {"passed": True},
            "exclusions_evaluated_on": old["exclusions_evaluated_on"],
        },
    }


def _write_uk_shared_record(directory: Path, mutate=None) -> None:
    record = _uk_shared_record(directory)
    if mutate is not None:
        mutate(record)
    write_release_certification(directory, record)


def test_a_uk_national_release_with_the_shared_record_validates(
    tmp_path: Path,
) -> None:
    national = _write_uk_national_release_dir(tmp_path)
    _write_uk_shared_record(national)

    assert _contract_failures(national) == []


def _fail_one_release_cut_gate(record: dict) -> None:
    record["uk"]["parts"]["release_cut"]["statuses"] = {"passed": 15, "failed": 1}


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (_fail_one_release_cut_gate, "uk.parts.release_cut.statuses must be"),
        (
            _fail_one_release_cut_gate,
            "does not certify a shippable candidate: certified must be true and "
            "every part fully passed",
        ),
        (
            lambda record: record["uk"]["parts"]["spine"].update(entry_ids=[]),
            "uk.parts.spine.entry_ids must equal the declared spine scope",
        ),
        (
            lambda record: record["uk"]["parts"].pop("spine"),
            "uk.parts must be exactly",
        ),
        (
            lambda record: record["uk"]["spec"].update(policy_sha256="e" * 64),
            "uk.spec.policy_sha256 does not match the committed full-manifest pin",
        ),
        (
            lambda record: record["uk"].update(diagnostics_sha256="f" * 64),
            "uk.diagnostics_sha256 does not match the release's "
            "calibration_diagnostics.json bytes",
        ),
        (
            lambda record: record["uk"]["since_baseline"].update(
                inputs_dropped=["not_a_baseline_input"]
            ),
            "uk.since_baseline must name a national baseline",
        ),
        (
            lambda record: record["uk"]["parent_spine"].update(sha256="x"),
            "uk.parent_spine.sha256 must be the sha256 hex digest",
        ),
        (
            lambda record: record["comparison"]["reference"].update(selection="latest"),
            "comparison.reference must be a build of",
        ),
        (
            lambda record: record.update(comparison=None),
            "comparison must name the national build this build was compared "
            "with and its score receipt",
        ),
        (
            lambda record: record["comparison"]["report"].update(filename="score.json"),
            "comparison.report must name 'score_vs_reference.json'",
        ),
        (
            lambda record: record["checks"].pop("spine"),
            "checks must be exactly ['calibration_seam', 'release_cut', 'spine']",
        ),
        (
            lambda record: record["checks"]["release_cut"].update(
                filename="spine_gates.json"
            ),
            "checks.release_cut must name 'release_cut_gates.json'",
        ),
        (
            lambda record: record["checks"]["spine"].update(sha256="0" * 64),
            "checks.spine.sha256 must equal uk.parts.spine.sha256",
        ),
        (
            lambda record: record["dataset"].update(sha256="0" * 64),
            "dataset.sha256 must equal the release manifest's national dataset",
        ),
        (
            lambda record: record.update(tier="evidence"),
            "tier must be 'certified' for a UK build",
        ),
        (
            lambda record: record.update(reform_validation=None),
            "release_certification.json reform_validation must name "
            "'reform_validation.json', the reform validation a UK build is "
            "certified with; got None.",
        ),
        (
            lambda record: record["reform_validation"].update(sha256="0" * 64),
            "does not match the certification's reform_validation.sha256",
        ),
    ],
    ids=[
        "part_statuses",
        "verdict",
        "part_entry_ids",
        "parts",
        "spec",
        "diagnostics",
        "since_baseline",
        "parent_spine",
        "reference",
        "no_comparison",
        "score_receipt_name",
        "check_names",
        "check_file_name",
        "check_digest",
        "dataset",
        "tier",
        "no_reform_validation",
        "reform_validation_digest",
    ],
)
def test_a_uk_shared_record_gets_the_uk_content_checks(
    tmp_path: Path, mutate, expected: str
) -> None:
    national = _write_uk_national_release_dir(tmp_path)
    _write_uk_shared_record(national, mutate)

    failures = _contract_failures(national)

    assert any(expected in failure for failure in failures), failures


def test_a_release_built_from_a_denied_pool_cannot_be_published(monkeypatch) -> None:
    """The publisher never loads an H5, so it must consult the deny-list itself."""
    from microcosm.data import contract as contract_module
    from microcosm.data import denied_pools

    denied = denied_pools.DeniedPoolPublication(
        manifest_sha256="0" * 64,
        pool_h5_sha256="1" * 64,
        content_identity_sha256="2" * 64,
        release_id="fixture-release",
        reason="fixture pool is excluded",
        reference="microcosm#856; fixture-plan-gate",
    )
    monkeypatch.setattr(
        denied_pools, "DENIED_POOL_PUBLICATIONS", {"denied-run": denied}, raising=False
    )
    for identity in (
        {"publication_run_id": "denied-run"},
        {"publication_run_id": "other", "manifest_sha256": "0" * 64},
        {"publication_run_id": "other", "pool_h5_sha256": "1" * 64},
        {"publication_run_id": "other", "content_identity_sha256": "2" * 64},
    ):
        manifest = _build_manifest()
        manifest["base_pool"] = {"status": "gate_failed", **identity}
        failures: list[str] = []
        contract_module._check_build_manifest(manifest, RELEASE_ID, failures)
        assert any("denied publication 'denied-run'" in f for f in failures), identity
    manifest = _build_manifest()
    manifest["base_pool"] = {"status": "simulation_ready", "publication_run_id": "fine"}
    failures = []
    contract_module._check_build_manifest(manifest, RELEASE_ID, failures)
    assert not any("denied" in f for f in failures)


# ---------------------------------------------------------------------------
# The stored-input verdict as US release evidence (microcosm#1026, #1034)
#
# Examples, then Hypothesis properties. The wheels job installs no test
# extras, so the properties skip there.
# ---------------------------------------------------------------------------


def _contract_failures(directory: Path, *, evidence: bool = False) -> list[str]:
    """The failure lines a validator reports for ``directory``; empty if valid."""
    validate = validate_evidence_release_dir if evidence else validate_release_dir
    try:
        validate(directory)
    except ReleaseContractError as error:
        return list(error.failures)
    return []


def _stored_input_lines(failures: list[str]) -> list[str]:
    return [
        failure
        for failure in failures
        if US_STORED_INPUTS_EVIDENCE_KEY in failure
        or "gate_evidence" in failure
        or "built_with_model_package" in failure
        or "runtime policyengine-us" in failure
    ]


def _rewrite_json(directory: Path, name: str, mutate) -> None:
    path = directory / name
    payload = json.loads(path.read_text())
    mutate(payload)
    path.write_text(json.dumps(payload))


def _rebind_stored_inputs(directory: Path, payload: object) -> None:
    """Write ``payload`` as the verdict and bind it as the tool would: the
    artifact sha256 and, when the payload has the shape, both manifests'
    block. Everything else stays valid, so only the verdict is under test."""
    path = directory / US_STORED_INPUTS_EVIDENCE_FILE
    path.write_bytes((json.dumps(payload, indent=2, sort_keys=True) + "\n").encode())
    sha = _sha256(path)
    try:
        block = stored_input_evidence_manifest_block(
            payload, dataset_sha256=DATASET_SHA
        )
    except (KeyError, TypeError):
        block = None

    def release(manifest):
        manifest["artifacts"][US_STORED_INPUTS_EVIDENCE_KEY]["sha256"] = sha
        if block is not None:
            manifest["build"][US_STORED_INPUTS_EVIDENCE_KEY] = block

    def build(manifest):
        if block is not None:
            manifest[US_STORED_INPUTS_EVIDENCE_KEY] = block

    _rewrite_json(directory, "release_manifest.json", release)
    _rewrite_json(directory, "build_manifest.json", build)


def test_a_us_release_binds_its_stored_input_verdict(release_dir: Path) -> None:
    """The fixture is the fiscal-refresh tool's shape: the verdict file is a
    bound diagnostics artifact and both manifests carry its projection."""
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    block = stored_input_evidence_manifest_block(
        STORED_INPUTS_PAYLOAD, dataset_sha256=DATASET_SHA
    )

    assert release_manifest["artifacts"][US_STORED_INPUTS_EVIDENCE_KEY]["path"] == (
        US_STORED_INPUTS_EVIDENCE_FILE
    )
    assert release_manifest["build"][US_STORED_INPUTS_EVIDENCE_KEY] == block
    assert build_manifest[US_STORED_INPUTS_EVIDENCE_KEY] == block
    assert block["engine"] == US_ENGINE_LABEL
    assert block["dataset_sha256"] == DATASET_SHA
    validate_release_dir(release_dir)


def _drop_file(directory: Path) -> None:
    (directory / US_STORED_INPUTS_EVIDENCE_FILE).unlink()


def _release(mutate):
    return lambda directory: _rewrite_json(directory, "release_manifest.json", mutate)


def _build(mutate):
    return lambda directory: _rewrite_json(directory, "build_manifest.json", mutate)


#: One way to break each binding requirement, and a phrase its failure uses.
BINDING_MUTATIONS = {
    "file missing": (_drop_file, "stored_inputs.json is missing"),
    "artifact missing": (
        _release(lambda m: m["artifacts"].pop(US_STORED_INPUTS_EVIDENCE_KEY)),
        "must declare the 'stored_inputs' artifact",
    ),
    "artifact path": (
        _release(
            lambda m: m["artifacts"][US_STORED_INPUTS_EVIDENCE_KEY].update(
                path="gate_verdict.json"
            )
        ),
        "must declare the 'stored_inputs' artifact",
    ),
    "artifact kind": (
        _release(
            lambda m: m["artifacts"][US_STORED_INPUTS_EVIDENCE_KEY].update(
                kind="calibration"
            )
        ),
        "must declare the 'stored_inputs' artifact",
    ),
    "build status": (
        _build(lambda m: m["gate_evidence"].update(stored_inputs="not_evaluated")),
        "build_manifest.json gate_evidence must record 'stored_inputs'",
    ),
    "release status missing": (
        _release(lambda m: m["build"].pop("gate_evidence")),
        "release_manifest.json build gate_evidence must record 'stored_inputs'",
    ),
    "gate_evidence blocks differ": (
        _build(lambda m: m["gate_evidence"].update(input_coverage="bound")),
        "different gate_evidence blocks",
    ),
    "build block missing": (
        _build(lambda m: m.pop(US_STORED_INPUTS_EVIDENCE_KEY)),
        "build_manifest.json 'stored_inputs' block must equal",
    ),
    "release block altered": (
        _release(
            lambda m: m["build"][US_STORED_INPUTS_EVIDENCE_KEY].update(
                registered_non_variables=[]
            )
        ),
        "release_manifest.json build 'stored_inputs' block must equal",
    ),
    "block for other bytes": (
        _build(
            lambda m: m[US_STORED_INPUTS_EVIDENCE_KEY].update(dataset_sha256="e" * 64)
        ),
        "build_manifest.json 'stored_inputs' block must equal",
    ),
    "runtime engine": (
        _build(lambda m: m["runtime"].update({"policyengine-us": "2.2.1"})),
        "runtime policyengine-us '2.2.1' is not the built-with engine",
    ),
}


@pytest.mark.parametrize("mutation", sorted(BINDING_MUTATIONS))
def test_each_stored_input_binding_is_required(
    release_dir: Path, evidence_release_dir: Path, mutation: str
) -> None:
    """Every binding the publisher requires is checked on both tiers: breaking
    one refuses the release, naming it."""
    mutate, phrase = BINDING_MUTATIONS[mutation]
    for directory, evidence in ((release_dir, False), (evidence_release_dir, True)):
        mutate(directory)

        failures = _contract_failures(directory, evidence=evidence)

        assert any(phrase in failure for failure in failures), failures


def _payload_with(**changes) -> dict:
    payload = copy.deepcopy(STORED_INPUTS_PAYLOAD)
    gate = payload[US_STORED_INPUTS_EVIDENCE_KEY]
    for key, value in changes.items():
        if key in {"schema_version", "enforced", "checked_at_stage"}:
            payload[key] = value
        elif key in {"passed", "failures"}:
            gate[key] = value
        else:
            gate["details"][key] = value
    return payload


#: Verdicts neither tier accepts, and a phrase the refusal uses.
MALFORMED_VERDICTS = {
    "other engine": (
        _payload_with(engine="policyengine-us 2.2.1"),
        "not its built-with engine 'policyengine-us 1.729.0'",
    ),
    "register digest": (_payload_with(register_sha256="abc"), "'register_sha256'"),
    "registered unsorted": (
        _payload_with(registered_non_variables=["person_support_channel", "a_x"]),
        "'registered_non_variables'",
    ),
    "registered not model-named": (
        _payload_with(registered_non_variables=["A_AGE"]),
        "'registered_non_variables'",
    ),
    "refused unsorted": (
        _payload_with(refused=["z_x", "a_x"]),
        "'refused' must be a sorted list",
    ),
    "refused and registered": (
        _payload_with(
            refused=["person_source_id"],
            passed=False,
            failures=["stored column 'person_source_id' (person table) ..."],
        ),
        "as both refused and registered",
    ),
    "too few stored columns": (_payload_with(stored_columns=1), "'stored_columns'"),
    "stored columns a bool": (
        # No registered columns, so only the type check can refuse True (1).
        _payload_with(stored_columns=True, registered_non_variables=[]),
        "'stored_columns'",
    ),
    "a line per column": (
        _payload_with(refused=["would_claim_wic"], passed=True, failures=[]),
        "one failure line per refused column",
    ),
    "lines that quote no column": (
        _payload_with(
            refused=["would_claim_wic"],
            passed=False,
            failures=["Stored model inputs failed (export frame): something"],
        ),
        "one failure line per refused column",
    ),
    "passed disagrees": (_payload_with(passed=False), "'passed' must be true"),
    "schema": (_payload_with(schema_version=2), "schema_version must be 1"),
    "schema a string": (_payload_with(schema_version="1"), "schema_version must be 1"),
    "schema a bool": (_payload_with(schema_version=True), "schema_version must be 1"),
    "waived": (_payload_with(enforced=False), "enforced: true"),
    "enforced truthy": (_payload_with(enforced=1), "enforced: true"),
    "stage": (_payload_with(checked_at_stage="package"), "checked_at_stage"),
    "evaluated not a bool": (_payload_with(evaluated="yes"), "'evaluated'"),
    "evaluated one": (_payload_with(evaluated=1), "'evaluated'"),
}


@pytest.mark.parametrize("verdict", sorted(MALFORMED_VERDICTS))
def test_a_malformed_stored_input_verdict_is_refused_on_both_tiers(
    release_dir: Path, evidence_release_dir: Path, verdict: str
) -> None:
    payload, phrase = MALFORMED_VERDICTS[verdict]
    for directory, evidence in ((release_dir, False), (evidence_release_dir, True)):
        _rebind_stored_inputs(directory, payload)
        if evidence:
            # Acknowledge every line, so only the malformation can refuse.
            _rewrite_json(
                directory,
                "release_manifest.json",
                lambda manifest: manifest["known_failures"].extend(
                    {"failure": line, "owner": "PolicyEngine/microcosm#1026"}
                    for line in payload[US_STORED_INPUTS_EVIDENCE_KEY]["failures"]
                ),
            )

        failures = _contract_failures(directory, evidence=evidence)

        assert any(phrase in failure for failure in failures), failures


def _refusing_payload() -> dict:
    return _stored_inputs_payload(
        refused=("medicare_part_b_premiums", "would_claim_wic")
    )


def _not_evaluated_payload() -> dict:
    payload = copy.deepcopy(STORED_INPUTS_PAYLOAD)
    payload[US_STORED_INPUTS_EVIDENCE_KEY] = {
        "passed": False,
        "failures": [
            "Stored model inputs failed (export frame): the installed "
            "policyengine-us cannot be imported, so the export cannot be checked "
            "against the engine it is certified against: No module named x"
        ],
        "details": {"evaluated": False, "error": "No module named x"},
    }
    return payload


@pytest.mark.parametrize(
    ("payload", "phrase"),
    [
        (_refusing_payload(), "a certified release stores no model-named column"),
        (_not_evaluated_payload(), "never evaluated"),
    ],
    ids=["refused", "not-evaluated"],
)
def test_the_certified_tier_accepts_only_a_clean_verdict(
    release_dir: Path, payload: dict, phrase: str
) -> None:
    """A certified release refused nothing and was graded: the #1026 releases
    (would_claim_wic, medicare_part_b_premiums) cannot certify, and neither
    can a run whose gate never reached the engine."""
    _rebind_stored_inputs(release_dir, payload)

    failures = _contract_failures(release_dir)

    assert _stored_input_lines(failures) == failures
    assert any(phrase in failure for failure in failures), failures


@pytest.mark.parametrize(
    "payload",
    [_refusing_payload(), _not_evaluated_payload()],
    ids=["refused", "not-evaluated"],
)
def test_the_evidence_tier_ships_a_refusal_only_when_known_failures_carry_it(
    evidence_release_dir: Path, payload: dict
) -> None:
    """An evidence release may carry a refused or ungraded verdict, but each of
    its failure lines must ride verbatim in known_failures: dropping one from
    the manifest by hand refuses the release."""
    _rebind_stored_inputs(evidence_release_dir, payload)
    lines = payload[US_STORED_INPUTS_EVIDENCE_KEY]["failures"]

    failures = _contract_failures(evidence_release_dir, evidence=True)
    assert len(failures) == 1
    assert "stored_inputs.json stored_inputs.failures entry verbatim" in failures[0]

    _rewrite_json(
        evidence_release_dir,
        "release_manifest.json",
        lambda manifest: manifest["known_failures"].extend(
            {"failure": line, "owner": "PolicyEngine/microcosm#1026"} for line in lines
        ),
    )
    validate_evidence_release_dir(evidence_release_dir)


def test_a_tampered_verdict_file_is_one_hash_failure(release_dir: Path) -> None:
    """Editing the bound file after the manifests were written is named once,
    by the artifact hash check; the verdict is not also graded, so the repair
    list stays one line."""
    path = release_dir / US_STORED_INPUTS_EVIDENCE_FILE
    path.write_text(path.read_text().replace('"passed": true', '"passed": false'))

    failures = _contract_failures(release_dir)

    assert len(failures) == 1
    assert "artifact 'stored_inputs' declares sha256" in failures[0]


def test_uk_releases_never_reach_the_us_stored_input_check(
    tmp_path: Path, monkeypatch
) -> None:
    """The requirement is keyed to US ids: UK national, exact-k and the
    grandfathered June release validate without any stored-input evidence
    and never call the check."""

    def refuse(*args, **kwargs):
        raise AssertionError("a UK release reached the US stored-input check")

    monkeypatch.setattr(contract, "_check_us_stored_input_evidence", refuse)
    validate_release_dir(_write_uk_national_release_dir(tmp_path / "national"))
    validate_release_dir(_copy_real_uk_june_release(tmp_path / "june"))


def _hypothesis():
    pytest.importorskip("hypothesis")
    import hypothesis
    from hypothesis import strategies as st

    return hypothesis, st


_ORACLE_MODEL_NAMED = re.compile(r"[a-z][a-z0-9_]*")
_ORACLE_SHA256 = re.compile(r"[0-9a-f]{64}")
_OMIT = "<omitted>"
_COLUMN_POOL = (
    "person_source_id",
    "person_support_channel",
    "would_claim_wic",
    "medicare_part_b_premiums",
    "A_AGE",
    "_x",
)


def _oracle_sorted_model_named(value: object) -> bool:
    return (
        isinstance(value, list)
        and all(
            isinstance(column, str) and _ORACLE_MODEL_NAMED.fullmatch(column)
            for column in value
        )
        and value == sorted(set(value))
    )


def _oracle_verdict_ok(payload: object, *, evidence: bool, known: list[str]) -> bool:
    """The spec, restated independently of the contract's code."""
    if not isinstance(payload, dict):
        return False
    gate = payload.get(US_STORED_INPUTS_EVIDENCE_KEY)
    if not (
        type(payload.get("schema_version")) is int
        and payload["schema_version"] == 1
        and payload.get("enforced") is True
        and payload.get("checked_at_stage") == "export frame"
        and isinstance(gate, dict)
        and isinstance(gate.get("details"), dict)
        and isinstance(gate.get("failures"), list)
        and all(isinstance(line, str) and line for line in gate["failures"])
        and isinstance(gate.get("passed"), bool)
        and gate["passed"] == (gate["failures"] == [])
    ):
        return False
    details, lines = gate["details"], gate["failures"]
    if evidence and not all(line in known for line in lines):
        return False
    if details.get("evaluated") is False:
        error = details.get("error")
        return evidence and len(lines) == 1 and isinstance(error, str) and bool(error)
    if details.get("evaluated") is not True:
        return False
    refused = details.get("refused")
    registered = details.get("registered_non_variables")
    stored = details.get("stored_columns")
    return (
        details.get("engine") == US_ENGINE_LABEL
        and isinstance(details.get("register_sha256"), str)
        and _ORACLE_SHA256.fullmatch(details["register_sha256"]) is not None
        and _oracle_sorted_model_named(registered)
        and _oracle_sorted_model_named(refused)
        and not set(refused) & set(registered)
        and type(stored) is int
        and stored >= len(refused) + len(registered)
        and len(lines) == len(refused)
        and all(
            f"stored column '{column}'" in line
            for column, line in zip(refused, lines, strict=True)
        )
        and (evidence or refused == [])
    )


def _verdict_strategy(st):
    """Verdicts near the tool's: each part valid, wrong, or missing, with the
    failure lines usually (not always) one per refused column."""
    columns = st.sampled_from(_COLUMN_POOL)
    column_lists = st.one_of(
        st.lists(columns, max_size=3).map(lambda names: sorted(set(names))),
        st.lists(columns, max_size=3),
    )

    @st.composite
    def verdict(draw):
        refused = draw(
            st.one_of(st.just([]), st.just([]), column_lists), label="refused"
        )
        registered = draw(
            st.one_of(
                st.just(["person_source_id", "person_support_channel"]),
                column_lists,
            ),
            label="registered",
        )
        lines_mode = draw(
            st.sampled_from(["per-column", "per-column", "none", "extra"])
        )
        lines = {
            "per-column": [
                f"Stored model inputs failed (export frame): stored column "
                f"'{column}' (person table) looks like a model input"
                for column in (refused if isinstance(refused, list) else [])
                if isinstance(column, str)
            ],
            "none": [],
            "extra": ["Stored model inputs failed (export frame): something"],
        }[lines_mode]
        evaluated = draw(st.sampled_from([True, True, True, False, "yes"]))
        details = (
            {
                "evaluated": True if evaluated is True else evaluated,
                "engine": draw(
                    st.sampled_from(
                        [US_ENGINE_LABEL, US_ENGINE_LABEL, "policyengine-us 2.2.1"]
                    )
                ),
                "stored_columns": draw(st.sampled_from([377, 377, 0, True, "377"])),
                "registered_non_variables": registered,
                "refused": refused,
                "register_sha256": draw(
                    st.sampled_from([register_sha256(), "f" * 64, "F" * 64, "abc"])
                ),
            }
            if evaluated is not False
            else {"evaluated": False, "error": draw(st.sampled_from(["boom", ""]))}
        )
        passed = draw(
            st.sampled_from(["consistent", "consistent", "consistent", "flipped"])
        )
        gate = {
            "passed": (lines == []) if passed == "consistent" else (lines != []),
            "failures": lines,
            "details": details,
        }
        payload = {
            "schema_version": draw(st.sampled_from([1, 1, 1, 2, "1", True])),
            "enforced": draw(st.sampled_from([True, True, True, False])),
            "checked_at_stage": draw(
                st.sampled_from(["export frame", "export frame", "package"])
            ),
            US_STORED_INPUTS_EVIDENCE_KEY: draw(
                st.sampled_from(["gate", "gate", "gate", "gate", _OMIT])
            ),
        }
        if payload[US_STORED_INPUTS_EVIDENCE_KEY] == _OMIT:
            del payload[US_STORED_INPUTS_EVIDENCE_KEY]
        else:
            payload[US_STORED_INPUTS_EVIDENCE_KEY] = gate
        return payload

    return verdict()


def test_property_the_certified_tier_accepts_a_verdict_iff_it_is_clean(
    tmp_path_factory,
) -> None:
    """For all verdicts near the tool's, a certified US release bound to the
    verdict validates if and only if the verdict is well-formed (schema 1,
    enforced, from the export frame, passed exactly when it has no failure
    line), was evaluated against the built-with engine with a sha256
    register digest, refused nothing, and records sorted, distinct,
    model-named registered columns no more numerous than its stored columns
    (an independent oracle); and every refusal it adds is a stored-input
    line."""
    hypothesis, st = _hypothesis()

    @hypothesis.settings(max_examples=150, deadline=None)
    @hypothesis.given(payload=_verdict_strategy(st))
    def check(payload):
        directory = _write_release_dir(tmp_path_factory.mktemp("certified"))
        _rebind_stored_inputs(directory, payload)

        failures = _contract_failures(directory)

        assert (failures == []) == _oracle_verdict_ok(payload, evidence=False, known=[])
        assert _stored_input_lines(failures) == failures

    check()


def test_property_the_evidence_tier_accepts_a_verdict_iff_it_is_disclosed(
    tmp_path_factory,
) -> None:
    """For all verdicts near the tool's, and whether or not the manifest's
    known_failures carry its lines, an evidence-tier US release bound to the
    verdict validates if and only if the verdict is well-formed (refusals
    and an ungraded gate allowed, one line per refused column in order, or one
    line and a reason when ungraded) and every line it records rides verbatim
    in known_failures: the tier may carry a refusal, never hide one."""
    hypothesis, st = _hypothesis()

    @hypothesis.settings(max_examples=150, deadline=None)
    @hypothesis.given(payload=_verdict_strategy(st), disclose=st.booleans())
    def check(payload, disclose):
        directory = _write_evidence_release_dir(tmp_path_factory.mktemp("evidence"))
        _rebind_stored_inputs(directory, payload)
        gate = payload.get(US_STORED_INPUTS_EVIDENCE_KEY) or {}
        lines = [line for line in gate.get("failures", []) if isinstance(line, str)]
        if disclose:
            _rewrite_json(
                directory,
                "release_manifest.json",
                lambda manifest: manifest["known_failures"].extend(
                    {"failure": line, "owner": "PolicyEngine/microcosm#1026"}
                    for line in lines
                    if line
                ),
            )
        known = [entry["failure"] for entry in _known_failures()] + (
            lines if disclose else []
        )

        failures = _contract_failures(directory, evidence=True)

        assert (failures == []) == _oracle_verdict_ok(
            payload, evidence=True, known=known
        )

    check()


def test_property_breaking_any_bindings_is_refused(tmp_path_factory) -> None:
    """For all non-empty sets of binding mutations (file, artifact, statuses,
    manifest blocks, dataset sha256, runtime engine), a certified US release
    that was valid is refused, and the refusal includes a stored-input
    line."""
    hypothesis, st = _hypothesis()

    @hypothesis.settings(max_examples=80, deadline=None)
    @hypothesis.given(
        mutations=st.lists(
            st.sampled_from(sorted(BINDING_MUTATIONS)),
            min_size=1,
            max_size=4,
            unique=True,
        )
    )
    def check(mutations):
        directory = _write_release_dir(tmp_path_factory.mktemp("bound"))
        for name in mutations:
            try:
                BINDING_MUTATIONS[name][0](directory)
            except (FileNotFoundError, KeyError):
                pass  # an earlier mutation already removed what this one edits

        failures = _contract_failures(directory)

        assert failures
        assert _stored_input_lines(failures)

    check()


def test_property_the_requirement_only_adds_failures(tmp_path_factory) -> None:
    """For all verdicts and binding mutations, the failures the certified
    contract reports with the stored-input requirement are a superset of
    those it reports without it: the change tightens and relaxes nothing."""
    hypothesis, st = _hypothesis()

    @hypothesis.settings(max_examples=80, deadline=None)
    @hypothesis.given(
        payload=_verdict_strategy(st),
        mutations=st.lists(
            st.sampled_from(sorted(BINDING_MUTATIONS)), max_size=2, unique=True
        ),
    )
    def check(payload, mutations):
        directory = _write_release_dir(tmp_path_factory.mktemp("tighten"))
        _rebind_stored_inputs(directory, payload)
        for name in mutations:
            try:
                BINDING_MUTATIONS[name][0](directory)
            except (FileNotFoundError, KeyError):
                pass
        with_requirement = set(_contract_failures(directory))
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                contract, "_check_us_stored_input_evidence", lambda *a, **k: None
            )
            without_requirement = set(_contract_failures(directory))

        assert without_requirement <= with_requirement

    check()


def test_property_the_manifest_block_is_the_verdict_for_the_pinned_bytes() -> None:
    """For all gate details and dataset digests, the manifests' block is the
    details plus the evidence file, stage, verdict and dataset sha256, those
    four always the block's own (no detail can stand in for them), and the
    projection is deterministic."""
    hypothesis, st = _hypothesis()
    reserved = {"evidence", "checked_at_stage", "passed", "dataset_sha256"}
    values = st.one_of(st.integers(), st.text(max_size=5), st.booleans(), st.none())

    @hypothesis.settings(max_examples=200, deadline=None)
    @hypothesis.given(
        details=st.dictionaries(
            st.one_of(st.sampled_from(sorted(reserved)), st.text(max_size=8)),
            values,
            max_size=6,
        ),
        passed=st.booleans(),
        stage=st.text(max_size=12),
        dataset_sha256=st.text(max_size=64),
    )
    def check(details, passed, stage, dataset_sha256):
        payload = {
            "checked_at_stage": stage,
            US_STORED_INPUTS_EVIDENCE_KEY: {"passed": passed, "details": details},
        }

        block = stored_input_evidence_manifest_block(
            payload, dataset_sha256=dataset_sha256
        )

        assert block == stored_input_evidence_manifest_block(
            copy.deepcopy(payload), dataset_sha256=dataset_sha256
        )
        assert set(block) == set(details) | reserved
        assert {key: block[key] for key in set(details) - reserved} == {
            key: value for key, value in details.items() if key not in reserved
        }
        assert block["evidence"] == US_STORED_INPUTS_EVIDENCE_FILE
        assert block["checked_at_stage"] == stage
        assert block["passed"] is passed
        assert block["dataset_sha256"] == dataset_sha256

    check()


def test_upload_leaves_the_us_data_checks_to_the_build(release_dir: Path) -> None:
    """A build whose own checks ran when it finished (US certification, for
    a US national build) is uploaded on the contract's upload checks alone:
    the required files, manifests that agree and SHA-256 values that match.
    The critical-target set, source coverage and stored-input checks are the
    build's (``data_checks=False``)."""
    _breach_critical_target(release_dir)
    coverage = _source_coverage_diagnostics()
    coverage["gate"] = {
        "name": "us_source_coverage",
        "passed": False,
        "failures": ["a hard target family has no source"],
    }
    _write_json_and_refresh_manifest_hash(
        release_dir,
        filename=US_SOURCE_COVERAGE_DIAGNOSTICS_FILE,
        artifact_key="us_source_coverage",
        payload=coverage,
    )

    with pytest.raises(ReleaseContractError) as refused:
        validate_release_dir(release_dir)

    failures = "\n".join(refused.value.failures)
    assert "relative_error=-0.65" in failures
    assert "gate.passed must be true" in failures
    assert validate_release_dir(release_dir, data_checks=False) == []

    # The upload checks still run: a file whose bytes differ is refused.
    diagnostics_path = release_dir / "calibration_diagnostics.json"
    diagnostics_path.write_text(diagnostics_path.read_text() + "\n")
    with pytest.raises(ReleaseContractError) as refused:
        validate_release_dir(release_dir, data_checks=False)
    assert any(
        "calibration_diagnostics" in failure and "observed" in failure
        for failure in refused.value.failures
    )


def test_upload_leaves_the_evidence_tier_s_data_checks_to_the_build(
    evidence_release_dir: Path,
) -> None:
    """At the evidence tier the build's checks bind each critical-target
    breach into known_failures; upload checks only files and manifests."""
    _breach_critical_target(evidence_release_dir)

    with pytest.raises(ReleaseContractError):
        validate_evidence_release_dir(evidence_release_dir)

    validate_evidence_release_dir(evidence_release_dir, data_checks=False)


def test_us_critical_target_fit_accepts_and_enforces_cms_2024_aca_targets() -> None:
    """Decision d3800: US critical target fit accepts CMS 2024 OEP national
    annualized APTC outlays and APTC recipients as primary targets (while
    retaining TY2022 SOI fallbacks for historical releases) and rejects
    out-of-tolerance CMS 2024 ACA errors."""
    rows = _calibration_diagnostics()["targets"]
    cms_rows = []
    for row in rows:
        if row["name"].endswith("premium_tax_credit_amount@2024"):
            cms_rows.append(
                _target_row(
                    "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays@2024",
                    target_name="cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays",
                    target=127_040_686_092.0,
                    initial_estimate=127_040_686_092.0,
                    final_estimate=125_000_000_000.0,
                    relative_error=(125_000_000_000.0 - 127_040_686_092.0)
                    / 127_040_686_092.0,
                    family="cms_aca",
                    target_role="aca_spending",
                )
            )
        elif row["name"].endswith("premium_tax_credit_returns@2024"):
            cms_rows.append(
                _target_row(
                    "cms_aca.oep2024.state_marketplace.us.aptc_recipients@2024",
                    target_name="cms_aca.oep2024.state_marketplace.us.aptc_recipients",
                    target=19_743_689.0,
                    initial_estimate=19_743_689.0,
                    final_estimate=19_800_000.0,
                    relative_error=(19_800_000.0 - 19_743_689.0) / 19_743_689.0,
                    family="cms_aca",
                    target_role="aca_ptc_recipients",
                )
            )
        else:
            cms_rows.append(row)

    failures: list[str] = []
    contract._check_us_critical_target_fit({"targets": cms_rows}, failures)
    assert failures == []

    # Blowing CMS 2024 outlays beyond the 15% critical threshold must fail.
    bad_rows = copy.deepcopy(cms_rows)
    for row in bad_rows:
        if row["name"] == (
            "cms_aca.oep2024.state_marketplace.us.annualized_aptc_outlays@2024"
        ):
            row["final_estimate"] = 60_000_000_000.0
            row["relative_error"] = (60_000_000_000.0 - 127_040_686_092.0) / (
                127_040_686_092.0
            )
    bad_failures: list[str] = []
    contract._check_us_critical_target_fit({"targets": bad_rows}, bad_failures)
    assert len(bad_failures) == 1
    assert "annualized_aptc_outlays@2024" in bad_failures[0]


def test_us_table_1_4_dollar_rows_have_exactly_one_bound() -> None:
    """A Table 1.4 dollar row is held by the blanket or by one interim bound,
    never by both and never by neither, and an interim row is a blanket row."""
    from dataclasses import replace

    from microcosm.data.us_critical_targets import (
        US_CRITICAL_TARGET_FIT_REQUIREMENTS,
        US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS,
        US_SOI_TABLE_1_4_NATIONAL_DOLLAR_FIT_REQUIREMENT,
    )

    blanket = US_SOI_TABLE_1_4_NATIONAL_DOLLAR_FIT_REQUIREMENT
    interim_names = [
        name
        for requirement in US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS
        for name in requirement.names
    ]
    assert sorted(blanket.excluded_names) == sorted(interim_names)
    unexcluded = replace(blanket, excluded_names=())
    for name in (
        *interim_names,
        "irs_soi.ty2023.table_1_4.all.partnership_net_income_amount@2024",
        "irs_soi.ty2023.table_1_4.all.s_corporation_net_loss_amount@2024",
        "irs_soi.ty2022.table_1_4.all.partnership_net_loss_amount@2024",
    ):
        assert unexcluded.matches(name=name), name
        holders = [
            requirement.requirement_id
            for requirement in US_CRITICAL_TARGET_FIT_REQUIREMENTS
            if requirement.matches(name=name)
        ]
        assert len(holders) == 1, (name, holders)
    for requirement in US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS:
        assert not requirement.required
        assert not requirement.allow_incumbent_improvement
        assert requirement.max_abs_relative_error > blanket.max_abs_relative_error


def test_us_contract_holds_the_partnership_loss_row_to_its_interim_bound() -> None:
    """Ruling of 15 December 2026 (microcosm#2088). Fixed examples: the 5%
    sample of the build at d005d5cfe (-44.9%) passes, the current release's
    level (-65.8%) fails, and a release without the row passes."""
    from microcosm.data.us_critical_targets import (
        US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS,
    )

    (interim,) = US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS
    (name,) = interim.names
    target = 183_613_068_284.53

    def failures_for(rows: list[dict]) -> list[str]:
        failures: list[str] = []
        contract._check_us_critical_target_fit({"targets": rows}, failures)
        return [
            line for line in failures if name in line or interim.requirement_id in line
        ]

    def row(final_estimate: float) -> dict:
        return {
            "name": name,
            "target": target,
            "final_estimate": final_estimate,
            "relative_error": (final_estimate - target) / target,
        }

    assert failures_for([]) == []
    assert failures_for([row(101_178_918_007.92)]) == []
    (failure,) = failures_for([row(62_850_000_000.0)])
    assert "exceeding 0.6" in failure

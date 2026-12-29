from __future__ import annotations

import copy
import hashlib
from dataclasses import replace
from importlib.resources import files

import numpy as np
import pandas as pd
import pytest

from microcosm.build.source_manifest import load_source_manifest
from microcosm.build.spec_engine.canonical import canonical_json_bytes
from microcosm.build.spec_engine.seeds import (
    LEGACY_V1_1_PROTOCOL,
    LEGACY_V1_PROTOCOL,
    SeedProtocol,
    source_inventory_sha256,
    validate_seed_protocol_wire,
)
from microcosm.build.us_runtime import sipp_tips, ssi_disability_criteria
from microcosm.build.us_runtime.acs_transfer import (
    _family_seed,
    _pattern_name,
    _pattern_seed,
)
from microcosm.build.us_runtime.medicaid_take_up import US_MEDICAID_TAKE_UP_VARIABLE
from microcosm.build.us_runtime.multispine_pool import POOL_RANDOM_SEED
from microcosm.build.us_runtime.puf_source_agi import (
    PUF_AGGREGATE_DISAGGREGATION_SEED,
)
from microcosm.build.us_runtime.snap_take_up import US_SNAP_TAKE_UP_OUTPUT_COLUMN
from microcosm.build.us_runtime.ssi_take_up import US_SSI_TAKE_UP_OUTPUT_COLUMNS
from microcosm.build.us_runtime.take_up_contract import seeded_take_up_programs
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

EXPECTED_LEGACY_V1_SITES = {
    "acs_qrf_fit_draw",
    "acs_rent_archived_training_cap",
    "acs_transfer_family_seed",
    "acs_transfer_pattern_seed",
    "adult_care_weighted_prefix_assignment",
    "capital_gains_tail_random_rank",
    "child_support_training_cap",
    "childcare_training_cap",
    "disability_benefits_training_cap",
    "eitc_take_up_assignment",
    "energy_subsidy_training_cap",
    "exact_k_pcg64_selection",
    "housing_inputs_training_cap",
    "immigration_ead_students_assignment",
    "immigration_ead_workers_assignment",
    "legacy_congressional_district_assignment",
    "legacy_geography_ladder",
    "legacy_puma_ladder",
    "medicaid_take_up_assignment",
    "other_health_insurance_training_cap",
    "pregnancy_assignment",
    "primary_qrf_fit_draw",
    "prior_year_income_training_cap",
    "puf_archived_aggregate_disaggregation",
    "puf_clone_attachment",
    "puf_live_aggregate_disaggregation",
    "retirement_contributions_training_cap",
    "retirement_distributions_training_cap",
    "scf_household_source_selector",
    "scf_auto_loan_qrf_model",
    "scf_financial_asset_qrf_model",
    "scf_net_worth_qrf_model",
    "sipp_financial_asset_qrf_models",
    "sipp_financial_asset_training_cap",
    "sipp_tip_training_cap",
    "sipp_vehicle_qrf_model",
    "sipp_vehicle_training_cap",
    "snap_discretionary_exemption_assignment",
    "snap_state_take_up_assignment",
    "snap_take_up_assignment",
    "source_aca_assignment",
    "source_count_calibration",
    "source_joint_count_calibration",
    "ssi_archived_qrf_model",
    "ssi_take_up_assignment",
    "ssi_weighted_replacement_training",
    "survey_sample_acs",
    "survey_sample_asec",
    "tanf_take_up_assignment",
    "torch_calibration_reseed",
    "weeks_unemployed_training_cap",
    "wic_claim_assignment",
    "workers_compensation_training_cap",
}

EXPECTED_HUMANITARIAN_LABELS = (
    "paroled_one_year:afghanistan",
    "paroled_one_year:ukraine",
    "paroled_one_year:nicaragua",
    "paroled_one_year:venezuela",
    "refugee",
    "asylee",
    "deportation_withheld",
    "tps:venezuela",
    "tps:el_salvador",
    "tps:honduras",
    "tps:nicaragua",
    "tps:nepal",
    "tps:other_designated",
)
EXPECTED_LEGACY_V1_1_ADDITIONS = {
    "retirement_contributions_cps_joint_draw",
    "puf_rental_carriers",
    "puf_farm_rent_carriers",
    "puf_ordinary_gains_carriers",
    "survey_rental_line_26",
    "puf_se_health_deduction",
    "immigration_arrival_year_draw",
    *(
        f"immigration_humanitarian_{label.replace(':', '_')}_{phase}"
        for label in EXPECTED_HUMANITARIAN_LABELS
        for phase in ("assignment", "reconciliation")
    ),
}

# Independent audit oracle: each ledger id must retain a current source home.
# Paths are repository-relative, not copied from the protocol implementation.
AUDITED_SOURCE_BY_SITE = {
    **dict.fromkeys(
        ("survey_sample_asec", "survey_sample_acs"),
        "packages/microcosm-build/src/microcosm/build/frame_sampling.py",
    ),
    "puf_clone_attachment": "packages/microcosm-build/src/microcosm/build/us_runtime/puf_support.py",
    "puf_rental_carriers": "packages/microcosm-build/src/microcosm/build/us_runtime/puf_support.py",
    "puf_se_health_deduction": "packages/microcosm-build/src/microcosm/build/us_runtime/se_health_placement.py",
    "puf_farm_rent_carriers": "packages/microcosm-build/src/microcosm/build/us_runtime/puf_support.py",
    "puf_ordinary_gains_carriers": "packages/microcosm-build/src/microcosm/build/us_runtime/puf_capital_gains_tail.py",
    "survey_rental_line_26": "packages/microcosm-build/src/microcosm/build/us_runtime/puf_support.py",
    "puf_archived_aggregate_disaggregation": "packages/microcosm-build/src/microcosm/build/us_runtime/puf_source_agi.py",
    "puf_live_aggregate_disaggregation": "packages/microcosm-build/src/microcosm/build/us_runtime/puf_aggregate_records.py",
    **dict.fromkeys(
        ("ssi_weighted_replacement_training", "ssi_archived_qrf_model"),
        "packages/microcosm-build/src/microcosm/build/us_runtime/ssi_disability_criteria.py",
    ),
    **dict.fromkeys(
        ("sipp_vehicle_training_cap", "sipp_vehicle_qrf_model"),
        "packages/microcosm-build/src/microcosm/build/us_runtime/sipp_vehicles.py",
    ),
    **dict.fromkeys(
        (
            "sipp_financial_asset_training_cap",
            "sipp_financial_asset_qrf_models",
        ),
        "packages/microcosm-build/src/microcosm/build/us_runtime/sipp_financial_assets.py",
    ),
    "acs_rent_archived_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/housing_inputs.py",
    "sipp_tip_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/sipp_tips.py",
    **dict.fromkeys(
        (
            "scf_household_source_selector",
            "scf_financial_asset_qrf_model",
            "scf_net_worth_qrf_model",
        ),
        "packages/microcosm-build/src/microcosm/build/us_runtime/scf_wealth.py",
    ),
    "scf_auto_loan_qrf_model": "packages/microcosm-build/src/microcosm/build/us_runtime/scf_auto_loans.py",
    **dict.fromkeys(
        ("acs_transfer_family_seed", "acs_transfer_pattern_seed", "acs_qrf_fit_draw"),
        "packages/microcosm-build/src/microcosm/build/us_runtime/acs_transfer.py",
    ),
    "primary_qrf_fit_draw": "packages/microcosm-fit/src/microcosm/fit/qrf.py",
    **dict.fromkeys(
        (
            "source_aca_assignment",
            "source_count_calibration",
            "source_joint_count_calibration",
        ),
        "packages/microcosm-build/src/microcosm/build/us_runtime/source_runtime.py",
    ),
    "snap_take_up_assignment": "packages/microcosm-build/src/microcosm/build/us_runtime/snap_take_up.py",
    "pregnancy_assignment": "packages/microcosm-build/src/microcosm/build/us_runtime/pregnancy.py",
    "wic_claim_assignment": "packages/microcosm-build/src/microcosm/build/us_runtime/wic_claim.py",
    "snap_discretionary_exemption_assignment": "packages/microcosm-build/src/microcosm/build/us_runtime/snap_discretionary_exemption.py",
    **dict.fromkeys(
        (
            "immigration_ead_workers_assignment",
            "immigration_ead_students_assignment",
            *sorted(EXPECTED_LEGACY_V1_1_ADDITIONS),
        ),
        "packages/microcosm-build/src/microcosm/build/us_runtime/immigration.py",
    ),
    **dict.fromkeys(
        ("child_disability_donor_draw", "child_disability_tie_draw"),
        "packages/microcosm-build/src/microcosm/build/us_runtime/child_disability_donor.py",
    ),
    "ssi_take_up_assignment": "packages/microcosm-build/src/microcosm/build/us_runtime/ssi_take_up.py",
    "medicaid_take_up_assignment": "packages/microcosm-build/src/microcosm/build/us_runtime/medicaid_take_up.py",
    "snap_state_take_up_assignment": "packages/microcosm-build/src/microcosm/build/us_runtime/snap_state_take_up.py",
    **dict.fromkeys(
        ("tanf_take_up_assignment", "eitc_take_up_assignment"),
        "packages/microcosm-build/src/microcosm/build/us_runtime/take_up.py",
    ),
    "adult_care_weighted_prefix_assignment": "packages/microcosm-build/src/microcosm/build/us_runtime/adult_care.py",
    "capital_gains_tail_random_rank": "packages/microcosm-build/src/microcosm/build/us_runtime/puf_capital_gains_tail.py",
    "torch_calibration_reseed": "packages/microcosm-calibrate/src/microcosm/calibrate/solve.py",
    "exact_k_pcg64_selection": "packages/microcosm-calibrate/src/microcosm/calibrate/exact_k.py",
    "prior_year_income_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/prior_year_income.py",
    "childcare_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/childcare.py",
    "retirement_contributions_cps_joint_draw": "packages/microcosm-build/src/microcosm/build/us_runtime/joint_retirement.py",
    "retirement_contributions_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/retirement_contributions.py",
    "disability_benefits_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/disability_benefits.py",
    "housing_inputs_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/housing_inputs.py",
    "workers_compensation_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/workers_compensation.py",
    "retirement_distributions_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/retirement_distributions.py",
    "child_support_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/child_support.py",
    "energy_subsidy_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/energy_subsidy.py",
    "other_health_insurance_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/other_health_insurance.py",
    "weeks_unemployed_training_cap": "packages/microcosm-build/src/microcosm/build/us_runtime/weeks_unemployed.py",
    "legacy_geography_ladder": "packages/microcosm-build/src/microcosm/build/us_runtime/geography_ladder.py",
    "legacy_puma_ladder": "packages/microcosm-build/src/microcosm/build/us_runtime/puma_ladder.py",
    "legacy_congressional_district_assignment": "packages/microcosm-build/src/microcosm/build/us_runtime/congressional_district_geography.py",
}


def test_legacy_v1_draw_site_inventory_is_exhaustive_and_typed() -> None:
    assert {site.id for site in LEGACY_V1_PROTOCOL.sites} == EXPECTED_LEGACY_V1_SITES
    assert len(LEGACY_V1_PROTOCOL.streams) == 14

    for site in LEGACY_V1_PROTOCOL.sites:
        wire = site.to_wire()
        assert set(wire) == {
            "id",
            "stream",
            "value_source",
            "default",
            "rng_family",
            "rng_version",
            "kernel",
            "seed_material",
            "consumption_order",
            "reset_boundary",
            "draw_condition",
            "derivation",
        }
        assert wire["stream"].startswith("stream:")
        assert wire["seed_material"]
        assert wire["consumption_order"]
        assert wire["reset_boundary"]
        assert wire["derivation"]
        assert wire["rng_version"]
        assert wire["kernel"]


@pytest.mark.parametrize(
    ("site_id", "stage", "kind"),
    [
        (f"{name}_training_cap", stage, f"impute_{kind}_to_puf_support")
        for name, stage, kind in (
            ("prior_year_income", "prior_year_income", "prior_year_income"),
            ("childcare", "childcare_inputs", "childcare"),
            (
                "retirement_contributions",
                "retirement_contributions",
                "retirement_contributions",
            ),
            (
                "disability_benefits",
                "disability_benefits_input",
                "disability_benefits",
            ),
            ("housing_inputs", "acs_rent", "housing_assistance"),
            (
                "workers_compensation",
                "workers_compensation_input",
                "workers_compensation",
            ),
            (
                "retirement_distributions",
                "retirement_distributions",
                "retirement_distributions",
            ),
            ("child_support", "child_support_inputs", "child_support"),
            ("energy_subsidy", "energy_subsidy", "energy_subsidy"),
            (
                "other_health_insurance",
                "other_health_insurance_premiums",
                "other_health_insurance_premiums",
            ),
            ("weeks_unemployed", "weeks_unemployed_input", "weeks_unemployed"),
        )
    ],
)
def test_training_cap_sites_state_the_stage_files_cap(site_id, stage, kind) -> None:
    """The active record follows us/source_stages.json; v1's stays at 5,000."""

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    (operation,) = [
        operation
        for operation in manifest.stage_map()[stage].operations
        if operation.kind == kind
    ]
    for protocol, cap in (
        (LEGACY_V1_1_PROTOCOL, int(operation.parameters["max_train_samples"])),
        (LEGACY_V1_PROTOCOL, 5_000),
    ):
        site = protocol.site(site_id)
        assert site.draw_condition == f"donor_rows_above_{cap}"
        assert (
            site.derivation == f"pandas_sample(n={cap},random_state=build_model_seed)"
        )


def test_legacy_v1_literals_match_live_constants() -> None:
    assert (
        LEGACY_V1_PROTOCOL.site("survey_sample_asec").default
        == LEGACY_V1_PROTOCOL.site("survey_sample_acs").default
        == 578
    )
    assert LEGACY_V1_PROTOCOL.site("puf_clone_attachment").default == 578
    assert POOL_RANDOM_SEED == 0
    assert (
        LEGACY_V1_PROTOCOL.site("puf_live_aggregate_disaggregation").default
        == POOL_RANDOM_SEED
    )
    assert (
        LEGACY_V1_PROTOCOL.site("puf_archived_aggregate_disaggregation").default
        == PUF_AGGREGATE_DISAGGREGATION_SEED
        == 42
    )
    assert (
        LEGACY_V1_PROTOCOL.site("ssi_weighted_replacement_training").default
        == ssi_disability_criteria._TRAINING_SAMPLE_SEED
        == 8_386_123_572_872_638_692
    )
    assert (
        LEGACY_V1_PROTOCOL.site("ssi_archived_qrf_model").default
        == ssi_disability_criteria._ARCHIVED_MODEL_SEED
        == 42
    )
    assert (
        LEGACY_V1_PROTOCOL.site("sipp_tip_training_cap").default
        == sipp_tips._TIP_TRAINING_SAMPLE_SEED
        == 5_559_651_045_748_063_828
    )


def test_protocol_digest_covers_every_draw_site_field() -> None:
    first = LEGACY_V1_PROTOCOL.sites[0]
    changed_site = replace(first, reset_boundary="mutated_reset_boundary")
    changed = SeedProtocol(
        id=LEGACY_V1_PROTOCOL.id,
        implementation_id=LEGACY_V1_PROTOCOL.implementation_id,
        kernels=LEGACY_V1_PROTOCOL.kernels,
        sites=(changed_site, *LEGACY_V1_PROTOCOL.sites[1:]),
    )

    assert changed.implementation_sha256 != LEGACY_V1_PROTOCOL.implementation_sha256


def test_f0_legacy_protocol_contains_no_block_first_draw_site() -> None:
    assert "geography_block_draw" not in LEGACY_V1_PROTOCOL.streams
    assert all("block" not in site.id for site in LEGACY_V1_PROTOCOL.sites)


def test_health_receiver_draw_uses_the_tax_unit_key_only_in_the_current_protocol():
    site = LEGACY_V1_1_PROTOCOL.site("puf_se_health_deduction")
    assert site.seed_material == (
        "build_model_seed",
        "literal_salt=puf_se_health_deduction",
        "tax_unit_id",
    )
    assert site.id not in {draw.id for draw in LEGACY_V1_PROTOCOL.sites}
    for protocol in (LEGACY_V1_PROTOCOL, LEGACY_V1_1_PROTOCOL):
        kernel = next(k for k in protocol.kernels if k.id == site.kernel)
        assert (
            "microcosm.build.us_runtime.se_health_placement" in kernel.source_modules
        ) == (protocol is LEGACY_V1_1_PROTOCOL)


def test_audited_source_manifest_is_independent_and_total() -> None:
    assert set(AUDITED_SOURCE_BY_SITE) == (
        EXPECTED_LEGACY_V1_SITES
        | EXPECTED_LEGACY_V1_1_ADDITIONS
        | {"child_disability_donor_draw", "child_disability_tie_draw"}
    )
    assert set(AUDITED_SOURCE_BY_SITE) == {
        site.id
        for protocol in (LEGACY_V1_PROTOCOL, LEGACY_V1_1_PROTOCOL)
        for site in protocol.sites
    }
    root = _TEST_PATHS.repository
    stochastic_anchors = (
        "default_rng",
        "SeedSequence",
        "hashlib.",
        "QRF(",
        "random_state",
        "manual_seed",
        "PCG64",
        "_stable_unit_draws",
        "stable_identity_uniforms",
    )
    for site_id, relative in AUDITED_SOURCE_BY_SITE.items():
        source = (root / relative).read_text(encoding="utf-8")
        assert any(anchor in source for anchor in stochastic_anchors), site_id
        module = (
            relative.split("/src/", maxsplit=1)[1].removesuffix(".py").replace("/", ".")
        )
        protocol = (
            LEGACY_V1_PROTOCOL
            if site_id in EXPECTED_LEGACY_V1_SITES
            else LEGACY_V1_1_PROTOCOL
        )
        kernel_by_id = {kernel.id: kernel for kernel in protocol.kernels}
        site = protocol.site(site_id)
        source_modules = kernel_by_id[site.kernel].source_modules
        assert module in source_modules, site_id
        if "stable_identity_uniforms" in source:
            # The shared helper computes the site's draw, so the kernel
            # attests its source too (microcosm#1585).
            assert "microcosm.build.stochastic_assignment" in source_modules, site_id


def test_immigration_status_keys_and_arrival_clock_are_independent() -> None:
    status_sites = {
        site.id
        for site in LEGACY_V1_1_PROTOCOL.sites
        if site.id.startswith(("immigration_humanitarian_", "immigration_ead_"))
        and site.id.endswith("_assignment")
    }
    assert len(status_sites) == 13 + 2
    for site_id in status_sites:
        assert LEGACY_V1_1_PROTOCOL.site(site_id).seed_material[2:] == (
            "acs_2024_1yr:SERIALNO:SPORDER_if_explicit_acs_local_keys",
            "source_year:source_household_id:source_person_id_if_complete",
            "else_source_year:source_person_id_if_complete",
            "else_person_id",
        )
    pair_key = ("source_year:source_person_id_if_present", "else_person_id")
    clock = LEGACY_V1_1_PROTOCOL.site("immigration_arrival_year_draw")
    assert clock.seed_material == (
        "build_model_seed",
        "literal_salt=immigration:arrival_year",
        *pair_key,
    )
    for site_id in (
        "immigration_ead_workers_assignment",
        "immigration_ead_students_assignment",
    ):
        assert LEGACY_V1_PROTOCOL.site(site_id).seed_material[2:] == pair_key


def test_humanitarian_transfer_draws_use_lineage_and_positive_residuals() -> None:
    for label in EXPECTED_HUMANITARIAN_LABELS:
        prefix = f"immigration_humanitarian_{label.replace(':', '_')}"
        assignment = LEGACY_V1_1_PROTOCOL.site(f"{prefix}_assignment")
        assert assignment.seed_material[1] == f"literal_salt=immigration:{label}"
        assert assignment.draw_condition == "only_when_target_is_positive"

        transfer = LEGACY_V1_1_PROTOCOL.site(f"{prefix}_reconciliation")
        assert transfer.seed_material == (
            "build_model_seed",
            f"literal_salt=acs_transfer:immigration:{label}",
            "source_year:source_household_id:source_person_id_if_complete",
            "else_source_year:source_person_id_if_complete",
            "else_person_id",
        )
        assert transfer.consumption_order == (
            "all_person_rows_then_mutable_unselected_category_origin_window_pool_mask",
            "one_stateless_hash_per_row",
        )
        assert transfer.draw_condition == "select_only_when_residual_target_is_positive"


def test_exact_blake2b_salts_keys_candidates_and_absence_conditions() -> None:
    worker = LEGACY_V1_PROTOCOL.site("immigration_ead_workers_assignment")
    student = LEGACY_V1_PROTOCOL.site("immigration_ead_students_assignment")
    assert "literal_salt=immigration:ead_workers" in worker.seed_material
    assert "literal_salt=immigration:ead_students" in student.seed_material
    assert worker.consumption_order[0] == "all_person_rows_then_worker_candidate_mask"
    assert student.consumption_order[0] == "all_person_rows_then_student_candidate_mask"

    count = LEGACY_V1_PROTOCOL.site("source_count_calibration")
    joint = LEGACY_V1_PROTOCOL.site("source_joint_count_calibration")
    assert "literal_salt=calibrate:{variable}" in count.seed_material
    assert "literal_salt=joint-calibrate:{variable}" in joint.seed_material
    assert count.draw_condition == "only_when_declared_draw_column_is_absent"
    assert joint.draw_condition == "only_when_declared_draw_column_is_absent"

    wic = LEGACY_V1_PROTOCOL.site("wic_claim_assignment")
    assert wic.seed_material == (
        "build_model_seed",
        "literal_salt=would_claim_wic",
        "source:person_source_id_if_assembled_multispine",
        "source_year:source_household_id:source_person_id_if_complete",
        "else_support:person_support_source_id",
        "else_person:person_id",
    )

    vectors = (
        (0, "snap_take_up", "2024:10:2", 9_193_979_365_434_741_258),
        (0, "immigration:ead_workers", "2024:2", 3_846_788_339_087_460_008),
        (
            578,
            "aca:takes_up_aca_if_eligible",
            "99",
            6_849_034_126_297_294_090,
        ),
    )
    for seed, salt, key, expected in vectors:
        actual = int.from_bytes(
            hashlib.blake2b(
                f"{seed}:{salt}:{key}".encode(),
                digest_size=8,
            ).digest(),
            "big",
        )
        assert actual == expected


def test_take_up_ledger_salts_are_the_variables_the_draws_use() -> None:
    """Each take-up site's salt is the variable its draw is salted with; the
    TANF site recorded ``takes_up_tanf`` (microcosm#1585). The generic
    seeder's sites come from the take-up contract, one per seeded program."""
    sites = {
        program.variable.removeprefix("takes_up_").removesuffix("_if_eligible")
        + "_take_up_assignment": program.variable
        for program in seeded_take_up_programs()
    }
    sites |= {
        "medicaid_take_up_assignment": US_MEDICAID_TAKE_UP_VARIABLE,
        "snap_state_take_up_assignment": US_SNAP_TAKE_UP_OUTPUT_COLUMN,
        "ssi_take_up_assignment": US_SSI_TAKE_UP_OUTPUT_COLUMNS[0],
    }
    assert {"tanf_take_up_assignment", "eitc_take_up_assignment"} <= set(sites)
    for site_id, variable in sites.items():
        material = LEGACY_V1_PROTOCOL.site(site_id).seed_material
        assert f"literal_salt={variable}" in material, (site_id, variable)


def test_adult_tail_and_live_puf_orders_are_literal() -> None:
    adult = LEGACY_V1_PROTOCOL.site("adult_care_weighted_prefix_assignment")
    assert adult.seed_material == ("build_model_seed",)
    assert adult.consumption_order == (
        "eligible_unit_ids_stable_sorted",
        "one_permutation",
        "permuted_weight_prefix_through_usage_target",
    )
    tail = LEGACY_V1_PROTOCOL.site("capital_gains_tail_random_rank")
    assert tail.seed_material == ("build_model_seed",)
    assert tail.consumption_order[0].startswith("mergesort_recipient_household")
    live_puf = LEGACY_V1_PROTOCOL.site("puf_live_aggregate_disaggregation")
    assert live_puf.consumption_order == (
        "one_shared_generator",
        "aggregate_recids_in_runtime_declared_order",
        "per_bucket_assign_s006_choice_then_donor_choice",
    )


def test_acs_family_pattern_seed_and_label_golden_vectors() -> None:
    assert _family_seed(0, entity="person", family="family_a") == 2_974_888_678
    assert _family_seed(578, entity="tax_unit", family="transfers") == 2_219_304_948
    vectors = (
        ((), 2_696_554_395, "pattern_03_e3b0c442"),
        (("age",), 2_406_131_924, "pattern_03_013f5440"),
        (
            ("age", "employment_income"),
            3_012_383_218,
            "pattern_03_1e060688",
        ),
    )
    for observed, expected_seed, expected_name in vectors:
        assert (
            _pattern_seed(
                0,
                entity="person",
                family="benefits",
                observed_optional=observed,
            )
            == expected_seed
        )
        assert _pattern_name(3, observed) == expected_name
    derivation = LEGACY_V1_PROTOCOL.site("acs_transfer_pattern_seed").derivation
    assert "pattern_" in derivation
    assert "nul_joined_ordered_optional_predictors" in derivation


def test_kernel_attestations_are_recomputed_from_logical_source_inventory() -> None:
    for protocol in (LEGACY_V1_PROTOCOL, LEGACY_V1_1_PROTOCOL):
        for kernel in protocol.kernels:
            assert all("/" not in module for module in kernel.source_modules)
            assert (
                source_inventory_sha256(kernel.source_modules) == kernel.source_sha256
            )
        direct = next(k for k in protocol.kernels if k.id == "legacy_v1_direct_draws")
        assert (
            "microcosm.build.us_runtime.acs_local_immigration" in direct.source_modules
        ) == (protocol is LEGACY_V1_1_PROTOCOL)
    assert all(site.rng_version for site in LEGACY_V1_PROTOCOL.sites)
    qrf_sites = [
        site for site in LEGACY_V1_PROTOCOL.sites if site.kernel == "regime_gated_qrf"
    ]
    assert qrf_sites
    assert all("numpy==" in site.rng_version for site in qrf_sites)


def test_protocol_rejects_duplicate_sites_out_of_range_seeds_and_bad_wire_digest() -> (
    None
):
    first = LEGACY_V1_PROTOCOL.sites[0]
    with pytest.raises(ValueError, match="outside uint64"):
        replace(first, default=-1)
    with pytest.raises(ValueError, match="outside uint64"):
        replace(first, default=2**64)
    with pytest.raises(ValueError, match="not unique"):
        SeedProtocol(
            id="legacy-v1",
            implementation_id="duplicate-test",
            kernels=LEGACY_V1_PROTOCOL.kernels,
            sites=(first, first),
        )

    wire = copy.deepcopy(LEGACY_V1_PROTOCOL.to_wire())
    wire["sites"][0]["reset_boundary"] = "mutated"
    with pytest.raises(ValueError, match="implementation_sha256"):
        validate_seed_protocol_wire(wire)
    duplicate = copy.deepcopy(LEGACY_V1_PROTOCOL.to_wire())
    duplicate["sites"].append(copy.deepcopy(duplicate["sites"][0]))
    with pytest.raises(ValueError, match="not unique"):
        validate_seed_protocol_wire(duplicate)


def test_qrf_multi_regime_chain_has_golden_shared_draw_state() -> None:
    from microcosm.fit import RegimeGatedQRF

    row_count = 18
    x = np.linspace(-1.0, 1.0, row_count)
    donor = pd.DataFrame(
        {
            "x": x,
            "zero": np.zeros(row_count),
            "positive": np.arange(1, row_count + 1, dtype=float),
            "gated": np.where(
                np.arange(row_count) % 3 == 0,
                0.0,
                np.arange(1, row_count + 1, dtype=float),
            ),
        }
    )
    fitted = RegimeGatedQRF(n_estimators=3, seed=19, max_samples_leaf=4).fit(
        donor,
        predictors=["x"],
        targets=["zero", "positive", "gated"],
        weights="none",
    )
    assert fitted.regimes() == {
        "zero": "degenerate_zero",
        "positive": "positive_only",
        "gated": "zero_inflated_positive",
    }
    pre_state = hashlib.sha256(
        canonical_json_bytes(fitted._rng.bit_generator.state)
    ).hexdigest()
    assert (
        pre_state == "3d8eec7262f958ee65bb946f583cb6fb41b2ece24a8dbf37b4fe1ee926ef634e"
    )
    drawn = fitted.predict(donor.iloc[:6][["x"]])
    assert drawn["zero"].tolist() == [0.0] * 6
    assert drawn["positive"].to_numpy() == pytest.approx(
        [1.0, 1.4124880203324373, 3.0, 4.0, 4.405932801487469, 6.0]
    )
    assert drawn["gated"].to_numpy() == pytest.approx(
        [2.0, 3.910256579708736, 0.0, 3.235027586673718, 0.0, 0.0]
    )
    post_state = hashlib.sha256(
        canonical_json_bytes(fitted._rng.bit_generator.state)
    ).hexdigest()
    assert (
        post_state == "de1c423f97685d93be539e0d8748b61d13251bcb8b04f63ee01ca37072f7ab43"
    )


def test_legacy_v1_1_site_changes_leave_historical_v1_sites_immutable() -> None:
    from microcosm.build.spec_engine.seeds import F0_SEED_PROTOCOLS

    assert set(F0_SEED_PROTOCOLS) == {"legacy-v1", "legacy-v1.1"}
    assert len(LEGACY_V1_PROTOCOL.sites) == 53
    assert len(LEGACY_V1_1_PROTOCOL.sites) == 87
    child_draws = {"child_disability_donor_draw", "child_disability_tie_draw"}
    assert {site.id for site in LEGACY_V1_1_PROTOCOL.sites} - {
        site.id for site in LEGACY_V1_PROTOCOL.sites
    } == child_draws | EXPECTED_LEGACY_V1_1_ADDITIONS
    assert {
        LEGACY_V1_1_PROTOCOL.site(site).seed_material[1:] for site in child_draws
    } == {
        ("literal_salt=child_disability:donor", "person_source_id"),
        ("literal_salt=child_disability:tie", "person_source_id"),
    }
    assert {site.id for site in LEGACY_V1_PROTOCOL.sites} - {
        site.id for site in LEGACY_V1_1_PROTOCOL.sites
    } == {"source_joint_count_calibration"}
    # Any byte edit to a module the protocol attests moves this digest: last,
    # microcosm#2040's gate probability in microcosm.fit.qrf, the SNAP state
    # stage's supplied anchor, draw keys and rates for units outside the
    # domain (microcosm#1712 part B), and the PUF donor aging (microcosm#1248),
    # whose donor-level pin receipt gives no donor level since 17 Dec.
    # Taking the national gates' thresholds from us/checks.json alone
    # (microcosm#1585 item 11) moves it again: eight attested modules'
    # bytes change.
    # microcosm#2040's regularised sign gate in microcosm.fit.qrf, with the
    # shared classifier's settings in microcosm.fit.categorical, moves it
    # again.
    # microcosm#453's fixed-cutoff callback for the child SSI stage in
    # source_runtime and the under-18 band's exact capacity and reporter
    # floor in ssi_take_up move it again.
    # microcosm#1928's adult-band fence for the L0+refit arm, in ssi_take_up's
    # docstring, moves it again.
    # The capital-gains tail reading its input tables without copying them
    # moves it again: its bytes change, and no draw does.
    # One check file per country (microcosm#2174) moves it again: attested
    # modules name us/checks.json.
    # Caching the sparse constraint transpose in microcosm.calibrate.solve moves it
    # again through its attested bytes; no draw or solve changes.
    # microcosm#2239's lock move to scikit-learn 1.10.0 moves it again: each
    # QRF seed site's rng_version names the installed scikit-learn.
    # Multiplying the sparse constraint matrix by a vector in
    # microcosm.calibrate.solve moves it again through its attested bytes. No
    # draw changes. Calibrations on macOS arm64 keep their bytes. On Linux
    # x86_64, where torch multiplies through MKL, weights move in their last
    # bits and loss histories by at most 1e-5 of their largest value, which
    # Anthony accepted on 2026-12-22.
    # Giving US farm rent the tax file's share of holders by sign moves it again
    # through puf_support's attested bytes.
    # Counting the largest US capital gains once moves it again through
    # puf_capital_gains_tail's and puf_support's. Each fix's new site joins only
    # legacy-v1.1.
    # Splitting an untyped US benefit in quarters again moves it again through
    # puf_support's attested bytes.
    # Giving the US card type the value that a status allowing work needs moves
    # it again through immigration's.
    # microcosm#2285's removal of the relaxed SSI fences from ssi_take_up moves
    # it again: its bytes change, and no draw does.
    assert (
        LEGACY_V1_PROTOCOL.implementation_sha256
        == 'cd9094a9ac44cf035446ab39282eb8ff4e0d9d08e43f462c765e5a373ead2f4f'
    )
    assert (
        LEGACY_V1_1_PROTOCOL.implementation_sha256
        != LEGACY_V1_PROTOCOL.implementation_sha256
    )


def test_legacy_v1_1_seed_protocol_equals_the_pinned_inventory_digest() -> None:
    """Engine-free tripwire: a byte edit to any seed-kernel module (even a
    formatter pass) moves this digest; the engine lane's coverage check would
    otherwise be the first to notice."""

    from microcosm.build.spec_engine.inventory_coverage import EXPECTED_HASHES

    assert (
        LEGACY_V1_1_PROTOCOL.implementation_sha256 == EXPECTED_HASHES["seed_protocol"]
    )

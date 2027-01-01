from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build import FitWeightRecord, GateResult
from microcosm.build.stage_resource_use import (
    FIGURE_NAMES,
    MEMORY_MEASURE,
    READING_INTERVAL_SECONDS,
)
from microcosm.build.us_runtime.acs_local_dependent_income import (
    with_acs_local_dependent_income,
)
from microcosm.build.us_runtime.acs_local_farm_rent_holders import (
    farm_rent_returns,
    with_acs_local_farm_rent_holders,
)
from microcosm.build.us_runtime.acs_sources import (
    AcsSourceArtifact,
    AcsSourceManifest,
)
from microcosm.build.us_runtime.base_pool import spine_column
from microcosm.build.us_runtime.puf_support import support_channel_column
from microcosm.build.us_runtime.spm_role_source import NATIVE_SPM_ROLE
from microcosm.data.build_folder_manifests import (
    ReferencedBuild,
    referenced_build,
    rewrite_release_dir,
)
from microcosm.data.contract import (
    US_EVIDENCE_RELEASE_ID,
    US_NATIONAL_RELEASE_ID,
    US_RELEASE_DATASET_FILES,
    _check_local_area_donor_reference,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.frame_contents import (
    frame_constructor_calls,
    frame_contents_sha256,
    h5_datasets_sha256,
)
from test_support.microcosm_build.traced_memory import (
    traced_peak_bytes,
    with_unused_number_columns,
)
from test_support.microcosm_build.us_acs_staging_steps import (
    PERIOD,
    pooled_staging_frame,
    run_staging_steps,
    staging_steps,
    stub_ssi_disability_model,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _load_builder_module():
    root = _TEST_PATHS.repository
    path = root / "tools" / "_legacy" / "build_us_acs_multispine_base.py"
    spec = importlib.util.spec_from_file_location(
        "legacy_build_us_acs_multispine_base",
        path,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _frame(
    *,
    benefit_participation: bool = True,
    spm_role: bool = True,
    spines: tuple[str, str] | None = None,
) -> Frame:
    person = pd.DataFrame(
        {
            "person_id": [1, 2],
            "person_household_id": [1, 2],
            "person_tax_unit_id": [1, 2],
            "person_spm_unit_id": [1, 2],
            "person_family_id": [1, 2],
            "person_marital_unit_id": [1, 2],
            "age": [35, 67],
            "is_female": [False, True],
            "detailed_occupation_recode": [8, 53],
            "detailed_industry_recode": [13, 23],
            "major_industry_recode": [9, 15],
            "worked_last_year": [True, False],
        }
    )
    if benefit_participation:
        person["takes_up_snap_if_eligible"] = [True, False]
    if spm_role:
        person[NATIVE_SPM_ROLE] = np.asarray([True, True])
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": [1, 2], "state_fips": [6, 36]}),
        "tax_unit": pd.DataFrame({"tax_unit_id": [1, 2]}),
        "spm_unit": pd.DataFrame({"spm_unit_id": [1, 2]}),
        "family": pd.DataFrame({"family_id": [1, 2]}),
        "marital_unit": pd.DataFrame({"marital_unit_id": [1, 2]}),
    }
    if spines is not None:
        for entity, table in tables.items():
            table[spine_column(entity)] = list(spines)
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.asarray([40.0, 60.0]),
                WeightKind.CALIBRATED,
            )
        },
    )


def _spm_role_receipt(*, persons: int) -> dict[str, object]:
    return {
        "column": NATIVE_SPM_ROLE,
        "rule": "RELSHIPP rule",
        "partition": "household",
        "asec_rule": "ASEC rule",
        "persons": persons,
        "role_true_persons": persons,
        "independent_minor_persons": 0,
        "housing_units_classified_only_by_role": 0,
        "group_quarters_units_without_classified_adult": 0,
    }


def _manifest() -> AcsSourceManifest:
    source_directory = (
        "https://www2.census.gov/programs-surveys/acs/data/pums/2024/1-Year/"
    )
    return AcsSourceManifest(
        version=1,
        spine="acs_2024_1yr",
        vintage=2024,
        verified_on="2026-07-10",
        source_directory=source_directory,
        artifacts=(
            AcsSourceArtifact(
                role="household",
                filename="csv_hus.zip",
                url=f"{source_directory}csv_hus.zip",
                sha256="1" * 64,
                size_bytes=123,
            ),
            AcsSourceArtifact(
                role="person",
                filename="csv_pus.zip",
                url=f"{source_directory}csv_pus.zip",
                sha256="2" * 64,
                size_bytes=456,
            ),
        ),
    )


def test_parser_exposes_production_defaults_and_transfer_controls() -> None:
    builder = _load_builder_module()

    args = builder._parse_args(
        [
            "--base-h5",
            "dense.h5",
            "--out-h5",
            "combined.h5",
        ]
    )

    assert args.inputs_dir == builder.DEFAULT_INPUTS_DIR
    assert args.inputs_dir.is_absolute()
    assert args.inputs_dir.parts[-2:] == ("inputs", "acs_2024_1yr")
    assert args.puma_ladder == builder.DEFAULT_PUMA_LADDER
    assert args.puma_ladder.is_absolute()
    assert args.n_estimators == 32
    assert args.max_targets_per_fit == 8
    assert args.period == 2024
    assert args.acs_share == 0.5
    assert args.seed == 0
    assert args.geography_seed == 0
    assert args.donor_channel == builder.ACS_DONOR_CHANNEL_AUTO
    # microcosm#1022: the SIPP donor resolves through the canonical cache.
    assert args.sipp_donor is None
    # microcosm#454: a release build qualifies the ESI premium donor and
    # enforces both ESI gates; only a diagnostic build waives them.
    assert args.allow_esi_premium_gaps is False
    assert (
        builder._parse_args(
            ["--base-h5", "d.h5", "--out-h5", "c.h5", "--allow-esi-premium-gaps"]
        ).allow_esi_premium_gaps
        is True
    )

    custom = builder._parse_args(
        [
            "--base-h5",
            "dense.h5",
            "--out-h5",
            "combined.h5",
            "--chunksize",
            "1234",
            "--acs-share",
            "0.3",
            "--seed",
            "17",
            "--geography-seed",
            "23",
            "--puma-ladder",
            "ladder.npz",
            "--n-estimators",
            "9",
            "--max-targets-per-fit",
            "3",
            "--donor-channel",
            "benefit_support",
        ]
    )
    assert custom.chunksize == 1234
    assert custom.acs_share == 0.3
    assert custom.seed == 17
    assert custom.geography_seed == 23
    assert custom.puma_ladder == Path("ladder.npz")
    assert custom.n_estimators == 9
    assert custom.max_targets_per_fit == 3
    assert custom.donor_channel == "benefit_support"
    local = builder._parse_args(
        ["--base-h5", "d.h5", "--out-h5", "c.h5", "--sipp-donor", "pu2023.csv"]
    )
    assert local.sipp_donor == Path("pu2023.csv")
    # microcosm#1720: the OBBBA input donors resolve through their canonical
    # caches unless a local copy is given.
    obbba_flags = {
        "sipp_tip_donor": ("--sipp-tip-donor", "tips.csv.gz"),
        "org_wages_donor": ("--org-wages-donor", "org.csv.gz"),
        "scf_summary_extract": ("--scf-summary-extract", "rscfp2022.dta"),
        "scf_full_extract": ("--scf-full-extract", "p22i6.dta"),
    }
    for attribute in obbba_flags:
        assert getattr(args, attribute) is None
    given = builder._parse_args(
        [
            "--base-h5",
            "d.h5",
            "--out-h5",
            "c.h5",
            *(token for flag in obbba_flags.values() for token in flag),
        ]
    )
    for attribute, (_, path) in obbba_flags.items():
        assert getattr(given, attribute) == Path(path)


@pytest.mark.parametrize(
    ("staging_hours_pass", "esi_premiums"),
    [(True, "green"), (False, "green"), (True, "red"), (True, "waived")],
    ids=["green", "hours_red", "esi_red", "esi_waived"],
)
@pytest.mark.parametrize("allow_default", [False, True])
def test_main_wires_verified_sources_transfer_audit_export_and_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_telemetry_emitters,
    staging_hours_pass: bool,
    esi_premiums: str,
    allow_default: bool,
) -> None:
    """``esi_premiums``: ``"red"`` has a red ESI anchor gate stop the build
    before the H5 is written; ``"waived"`` is a diagnostic build
    (``--allow-esi-premium-gaps``) whose donor the ESI qualifier refuses, so
    the lane neither transfers nor owes the premium (microcosm#454)."""

    builder = _load_builder_module()
    waived = esi_premiums == "waived"
    waived_refusal = (
        "Local ESI premium donor was built without the meps_esi_premiums stage "
        "(invented)."
    )
    manifest = _manifest()
    base = _frame()
    combined = _frame(spines=("asec_puf", "acs_2024_1yr"))
    combined = combined.with_columns(
        "household",
        puma=["0100100", "0200100"],
        congressional_district_geoid=[101, 200],
        county_fips=["01001", "02020"],
        TYPEHUGQ=[1.0, 3.0],
    )
    # microcosm#1380: the ACS row carries its SEMP * ADJINC / 1e6 (2,042)
    # wholly on the SSTB leaf, as QBI reconciliation routes an SSTB owner's
    # SEMP; the ASEC row is outside the check.
    combined = combined.with_columns(
        "person",
        SEMP=[np.nan, 2_000.0],
        ADJINC=[np.nan, 1_021_000.0],
        self_employment_income_before_lsr=[5_000.0, 0.0],
        sstb_self_employment_income_before_lsr=[0.0, 2_042.0],
        farm_operations_income=[0.0, 0.0],
        partnership_self_employment_net_earnings=[0.0, 0.0],
    )
    # microcosm#1387: the ACS row reports SEMP, so its partnership income is
    # zero; its S-corp income and the ASEC row's partnership income stand.
    combined = combined.with_columns(
        "person",
        partnership_income=[3_000.0, 0.0],
        s_corp_income=[0.0, 1_500.0],
        passive_partnership_s_corp_income=[0.0, 0.0],
        person_tax_unit_id=[1, 2],
        tax_unit_role_input=["HEAD", "HEAD"],
    )
    # microcosm#454: the lane transferred the ESI employer premium onto the
    # ACS row, so the coverage check finds it complete there. A waived build
    # transferred nothing, so its ACS row carries no premium.
    combined = combined.with_columns(
        "person",
        employer_sponsored_insurance_premiums=[
            9_000.0,
            np.nan if waived else 0.0,
        ],
    )
    # What the ACS local immigration stage returns (microcosm#1020): the
    # null audit, hours gate and export must all see this frame, not the
    # unlabelled pool.
    labelled = Frame(
        {entity: combined.table(entity) for entity in combined.entities},
        combined.schema,
        {"household": combined.weights_for("household")},
    )
    immigration_receipt = {"issue": "microcosm#1020", "assigned_sha256": "b" * 64}
    # What build_optional_acs_multispine records for the native ACS
    # work/disability inputs (microcosm#1021).
    work_disability_receipt = {
        "issue": "microcosm#1021",
        "is_disabled": {"source": "acs_2024_1yr_native", "imputed_rows": 0},
        "is_blind": {"source": "acs_2024_1yr_native", "imputed_rows": 0},
    }
    # What build_optional_acs_multispine records for the separate ASEC-channel
    # income transfer pass (microcosm#1022).
    income_receipt = {"issue": "microcosm#1022", "donor_channel": "asec"}
    # What build_optional_acs_multispine records for the ACS adult-nonrelative
    # SPM-unit split (microcosm#1023).
    spm_receipt = {"issue": "microcosm#1023", "persons_moved": 0}
    # What build_optional_acs_multispine records for the shared transfer's
    # tax-scale predictors (microcosm#2022).
    tax_scale_receipt = {"issue": "microcosm#2022", "sources": ["invented"]}
    # What build_optional_acs_multispine records for the asset call that reads
    # household SNAP receipt (microcosm#1712).
    snap_asset_receipt = {"issue": "microcosm#1712", "fits": 1}
    dependent_receipt = {"dependents_15_plus": 0}
    farm_rent_receipt = {"people_cleared": 1}
    # What build_optional_acs_multispine records for the native FS receipt
    # anchor (microcosm#1022).
    anchor_receipt = {"issue": "microcosm#1022", "snap": {"units_anchored": 1}}
    # What build_optional_acs_multispine records for the ACS rows' native
    # marital, military and occupation status (microcosm#1720).
    status_receipt = {"issue": "microcosm#1720", "acs_persons": 1}
    se_health_receipt = {"issue": "microcosm#1720", "self_employed_rows": 0}
    weeks_deferrals_receipt = {"issue": "microcosm#1720", "acs_persons": 1}
    group_quarters_receipt = {"issue": "microcosm#975", "group_quarters_spm_units": 1}
    coverage_receipt = {"issue": "microcosm#1720", "acs_persons": 1}
    # What the ACS local SSI disability-criteria stage returns
    # (microcosm#1022): the null audit, hours gate and export must see it.
    ssi_filled = Frame(
        {entity: combined.table(entity) for entity in combined.entities},
        combined.schema,
        {"household": combined.weights_for("household")},
    )
    ssi_receipt = {
        "issue": "microcosm#1022",
        "column": "meets_ssi_disability_criteria",
    }
    sipp_path = tmp_path / "pu2023.csv"
    sipp_training = pd.DataFrame({"age": [40.0]})
    sipp_identity = {"path": str(sipp_path), "sha256": "5" * 64}
    # microcosm#1720: the voluntary-filing model reads the same file.
    filing_training = pd.DataFrame({"employment_income": [1.0]})
    filing_identity = {"path": str(sipp_path), "sha256": "5" * 64}
    filing_receipt = {"issue": "microcosm#1720", "filled_units": 1}
    # microcosm#1720: the tip, overtime and car-loan donors, loaded before
    # the ACS fetch and run inside the multispine build.
    obbba_donors = {
        keyword: builder.AcsLocalDonor(
            pd.DataFrame({"weight": [1.0]}), {"path": f"{keyword}.file"}
        )
        for keyword in ("tips_donor", "overtime_donor", "auto_loans_donor")
    }
    obbba_receipts = {
        key: {"issue": "microcosm#1720", "stage": key}
        for key in ("acs_local_tips", "acs_local_overtime", "acs_local_auto_loans")
    }
    base_h5 = tmp_path / "dense.h5"
    base_h5.write_bytes(b"dense-base")
    manifest_path = tmp_path / "acs_sources.json"
    manifest_path.write_text("{}", encoding="utf-8")
    puma_ladder_path = tmp_path / "us_puma_ladder_2020.npz"
    puma_ladder_path.write_bytes(b"puma-ladder")
    puma_ladder = builder.UsPumaLadder(
        puma=np.asarray([100_100], dtype=np.int64),
        puma_population=np.asarray([100.0]),
        cd_overlap_puma=np.asarray([100_100], dtype=np.int64),
        cd_overlap_cd=np.asarray([101], dtype=np.int64),
        cd_overlap_population=np.asarray([100.0]),
        county_overlap_puma=np.asarray([100_100], dtype=np.int64),
        county_overlap_county=np.asarray([1_001], dtype=np.int32),
        county_overlap_population=np.asarray([100.0]),
        tract_overlap_puma=np.asarray([100_100], dtype=np.int64),
        tract_overlap_tract=np.asarray([1_001_000_100], dtype=np.int64),
        tract_overlap_population=np.asarray([100.0]),
        metadata={
            "schema_version": 1,
            "kind": "us_puma_ladder",
            "puma_vintage": "2020_puma",
            "sampling_basis": "population",
            "layers": {
                "congressional_district": {"vintage": "119th_congress"},
                "county": {"vintage": "2020_census"},
                "tract": {"vintage": "2020_census"},
            },
        },
    )
    inputs_dir = tmp_path / "inputs"
    household_zip = inputs_dir / "csv_hus.zip"
    person_zip = inputs_dir / "csv_pus.zip"
    source = builder.AcsPumsSource(household_zip, person_zip)
    output_h5 = tmp_path / "combined.h5"
    summary_path = tmp_path / "combined.summary.json"
    captured: dict[str, object] = {}
    transfer_plan = {
        "person": {
            "benefit_participation": ("takes_up_snap_if_eligible",),
        }
    }

    def fake_load_manifest(path):
        captured["manifest_path"] = path
        return manifest

    def fake_fetch(cache_dir, *, manifest):
        captured["fetch"] = (cache_dir, manifest)
        order.append("acs_fetch")
        return source

    def fake_build(actual_base, actual_source, **kwargs):
        captured["build"] = (actual_base, actual_source, kwargs)
        return builder.AcsMultispineResult(
            frame=combined,
            fit_records=(FitWeightRecord("acs_transfer:person:benefits", "design"),),
            provenance={
                "enabled": True,
                "acs_group_quarters_children": {
                    "rule": "invented rule",
                    "authority": "invented authority",
                    "decision": "microcosm#1263 (d1484)",
                    "status": "interim",
                    "flip_condition": "invented flip condition",
                    "group_quarters_households": 1,
                    "households_dropped": 0,
                    "persons_dropped": 0,
                    "household_weight_share_dropped": 0.0,
                },
                "deferred_inputs": ["block_geoid", "tract_geoid"],
                "geography_ladder": {
                    "applied": True,
                    "household_rows": 2,
                    "ladder_pumas": 1,
                    "layer_vintages": puma_ladder.layer_vintages,
                    "sampling_basis": "population",
                    "seed": 19,
                    "resolved_model_inputs": [
                        "congressional_district_geoid",
                        "county_fips",
                    ],
                    "unresolved_sub_puma_inputs": [
                        "block_geoid",
                        "tract_geoid",
                    ],
                },
                "imputed_inputs": [
                    {
                        "column": "takes_up_snap_if_eligible",
                        "family": "benefit_participation",
                        "unmodeled_recipient_rows": 0,
                    },
                    # The lane owes the ACS spine the employer premium too,
                    # unless a diagnostic build waived its donor.
                    *(
                        []
                        if waived
                        else [
                            {
                                "column": "employer_sponsored_insurance_premiums",
                                "family": "source_operator_esi_premiums",
                                "unmodeled_recipient_rows": 0,
                            }
                        ]
                    ),
                ],
                "acs_local_work_disability": work_disability_receipt,
                "acs_local_income_transfer": income_receipt,
                "acs_local_spm_units": spm_receipt,
                "acs_local_tax_scale_predictors": tax_scale_receipt,
                "acs_local_snap_asset_predictors": snap_asset_receipt,
                "acs_local_dependent_income": dependent_receipt,
                "acs_local_farm_rent_holders": farm_rent_receipt,
                "acs_local_receipt_anchors": anchor_receipt,
                "acs_local_status_inputs": status_receipt,
                "acs_local_se_health_premiums": se_health_receipt,
                "acs_local_weeks_deferrals": weeks_deferrals_receipt,
                "acs_local_group_quarters_housing": group_quarters_receipt,
                "acs_local_coverage_anchors": coverage_receipt,
                **obbba_receipts,
                "spm_independence_role": _spm_role_receipt(persons=1),
            },
        )

    def fake_write(frame, path, *, period):
        captured["write"] = (frame, path, period)
        order.append("write")
        path.write_bytes(b"combined-output")

    def fake_load_puma_ladder(path):
        captured["puma_ladder_path"] = path
        return puma_ladder

    order: list[str] = []

    def fake_immigration(frame, *, seed, time_period):
        assert frame is combined
        captured["immigration"] = (seed, time_period)
        order.append("immigration")
        return labelled, immigration_receipt

    def fake_immigration_gate(frame, *, time_period):
        assert frame is labelled
        # The gate re-derives the cohort evidence at the stage's own period.
        assert time_period == captured["immigration"][1]
        return GateResult(
            name="acs_local_immigration_signal",
            passed=True,
            failures=(),
            details={"per_spine": {}},
        )

    def fake_income_gate(frame, *, receipt):
        assert frame is labelled
        assert receipt is income_receipt
        order.append("income_gate")
        return GateResult(
            name="acs_local_income_transfer_signal",
            passed=True,
            failures=(),
            details={"per_spine": {}},
        )

    def fake_tax_scale_gate(frame, *, receipt, target_families):
        assert frame is labelled
        assert receipt is tax_scale_receipt
        assert target_families is transfer_plan
        order.append("tax_scale_gate")
        return GateResult(
            name="acs_local_tax_scale_predictors_signal",
            passed=True,
            failures=(),
            details={"review_bar": 0.1},
        )

    def fake_snap_asset_donor(frame):
        assert frame is base
        order.append("snap_asset_donor")

    def fake_snap_asset_gate(frame, *, receipt, target_families):
        assert frame is labelled
        assert receipt is snap_asset_receipt
        assert target_families is transfer_plan
        order.append("snap_asset_gate")
        return GateResult(
            name="acs_local_snap_asset_predictors_signal",
            passed=True,
            failures=(),
            details={"threshold": 3000.0},
        )

    def fake_dependent_gate(frame, *, acs_rows, receipt):
        assert frame is ssi_filled
        assert receipt is dependent_receipt
        assert acs_rows.tolist() == [False, True]
        order.append("dependent_gate")
        return GateResult(
            name="acs_local_dependent_income_signal",
            passed=True,
            details={"dependents_15_plus": 0},
        )

    def fake_farm_rent_gate(frame, *, acs_rows, receipt):
        assert frame is ssi_filled
        assert receipt is farm_rent_receipt
        assert acs_rows.tolist() == [False, True]
        order.append("farm_rent_gate")
        return GateResult(
            name="acs_local_farm_rent_holders_signal",
            passed=True,
            details={"acs": {}},
        )

    def fake_sipp_load(path, *, time_period):
        captured["sipp_load"] = (path, time_period)
        order.append("sipp_load")
        return sipp_training, sipp_identity

    def fake_ssi_stage(frame, *, sipp_donor, donor_identity, seed):
        assert frame is labelled
        assert sipp_donor is sipp_training
        assert donor_identity is sipp_identity
        captured["ssi_seed"] = seed
        order.append("ssi_disability")
        return ssi_filled, ssi_receipt

    def fake_filing_load(path):
        captured["filing_load"] = path
        order.append("filing_load")
        return filing_training, filing_identity

    def fake_filing_stage(frame, *, sipp_donor, donor_identity, seed):
        assert frame is ssi_filled
        assert sipp_donor is filing_training
        assert donor_identity is filing_identity
        captured["filing_seed"] = seed
        order.append("voluntary_filing")
        return ssi_filled, filing_receipt

    def fake_ssi_gate(frame, *, receipt):
        assert frame is ssi_filled
        assert receipt is ssi_receipt
        order.append("ssi_disability_gate")
        return GateResult(
            name="acs_local_ssi_disability_signal",
            passed=True,
            failures=(),
            details={"per_spine": {}},
        )

    def fake_receipt_anchor_gate(frame, *, receipt):
        assert frame is combined
        assert receipt is anchor_receipt
        order.append("receipt_anchor_gate")
        return GateResult(
            name="acs_local_receipt_anchor_signal",
            passed=True,
            failures=(),
            details={"snap": {"units_anchored": 1}},
        )

    def fake_spm_unit_gate(frame, *, receipt):
        assert frame is combined
        assert receipt is spm_receipt
        order.append("spm_unit_gate")
        return GateResult(
            name="acs_local_spm_unit_signal",
            passed=True,
            failures=(),
            details={"adult_nonrelatives": 0},
        )

    def fake_work_disability_gate(frame, *, receipt):
        assert frame is labelled
        assert receipt is work_disability_receipt
        order.append("work_disability_gate")
        return GateResult(
            name="acs_local_work_disability_signal",
            passed=True,
            failures=(),
            details={"per_spine": {}},
        )

    def fake_null_audit(frame):
        assert frame is ssi_filled
        captured["audited"] = True
        order.append("null_audit")
        return [reviewed_null]

    def staging_hours_gate(frame, *, source_null_audit):
        assert frame is ssi_filled
        assert source_null_audit == [reviewed_null]
        captured["staging_hours_gate"] = True
        return GateResult(
            name="acs_local_hours_signal",
            passed=staging_hours_pass,
            failures=() if staging_hours_pass else ("asec_puf: usual hours missing",),
        )

    reviewed_null = {
        "entity": "person",
        "column": "pre_subsidy_rent",
        "dtype": "float",
        "missing_rows": 1,
        "rows": 2,
        "missing_rows_by_spine": {"acs_2024_1yr": 1},
    }

    monkeypatch.setattr(builder, "_load_base_frame", lambda path: base)
    # A block_v1 donor under the legacy rule: the summary records the rule its
    # base recorded, and the engine the staging ran on.
    base_location = {
        "location_rule": "block_v1",
        "recorded": True,
        "attributes": {"populace_location_rule": "block_v1"},
    }
    monkeypatch.setattr(builder, "_base_location_rule", lambda path: base_location)
    engine_versions = {"policyengine_us": "9.9.9", "policyengine_core": "8.8.8"}
    monkeypatch.setattr(builder, "_engine_versions", lambda: engine_versions)
    monkeypatch.setattr(
        builder,
        "prepare_acs_local_hours_donor",
        lambda frame, **kwargs: (frame, frame, {"source_agreement": True}),
    )

    def fake_dense_coverage(frame, **kwargs):
        captured["dense_coverage"] = kwargs
        return {
            column: {"entity": "person", "engine_default": 0, "reason": reason}
            for column, reason in kwargs.get("allowed_default_columns", {}).items()
        }

    monkeypatch.setattr(builder, "_require_dense_donor_coverage", fake_dense_coverage)
    monkeypatch.setattr(
        builder,
        "acs_local_transfer_target_families",
        lambda: transfer_plan,
    )
    monkeypatch.setattr(
        builder, "declared_acs_transfer_target_families", lambda: transfer_plan
    )
    monkeypatch.setattr(
        builder.acs_sources,
        "load_acs_source_manifest",
        fake_load_manifest,
    )
    monkeypatch.setattr(
        builder.acs_sources,
        "fetch_acs_pums_sources",
        fake_fetch,
    )
    monkeypatch.setattr(builder, "build_optional_acs_multispine", fake_build)
    # The engine-free lane has no policyengine-us to ask whether it scopes SPM
    # by universe; the decision itself is tested below.
    monkeypatch.setattr(builder, "_drop_acs_group_quarters_children", lambda: True)
    monkeypatch.setattr(
        builder,
        "load_us_puma_ladder",
        fake_load_puma_ladder,
    )
    monkeypatch.setattr(builder, "_engine_input_null_audit", fake_null_audit)
    monkeypatch.setattr(
        builder,
        "_preflight_staging_export",
        lambda frame: 123_456,
    )
    monkeypatch.setattr(builder, "_write_dataset", fake_write)
    monkeypatch.setattr(builder, "acs_local_hours_signal_gate", staging_hours_gate)
    monkeypatch.setattr(
        builder,
        "require_acs_local_immigration_donor",
        lambda frame, *, time_period: captured.setdefault(
            "immigration_donor", (frame, time_period)
        ),
    )
    monkeypatch.setattr(builder, "with_acs_local_immigration_inputs", fake_immigration)
    monkeypatch.setattr(
        builder, "acs_local_immigration_signal_gate", fake_immigration_gate
    )
    monkeypatch.setattr(
        builder, "acs_local_work_disability_signal_gate", fake_work_disability_gate
    )
    monkeypatch.setattr(builder, "acs_local_spm_unit_signal_gate", fake_spm_unit_gate)
    monkeypatch.setattr(
        builder, "acs_local_receipt_anchor_signal_gate", fake_receipt_anchor_gate
    )
    monkeypatch.setattr(
        builder,
        "require_acs_local_income_donor",
        lambda frame: captured.setdefault("income_donor", frame),
    )
    monkeypatch.setattr(
        builder, "acs_local_income_transfer_signal_gate", fake_income_gate
    )
    monkeypatch.setattr(
        builder, "acs_local_tax_scale_predictor_signal_gate", fake_tax_scale_gate
    )
    monkeypatch.setattr(builder, "require_acs_snap_asset_donor", fake_snap_asset_donor)
    monkeypatch.setattr(
        builder, "acs_local_snap_asset_predictor_signal_gate", fake_snap_asset_gate
    )
    monkeypatch.setattr(
        builder, "acs_local_dependent_income_signal_gate", fake_dependent_gate
    )
    monkeypatch.setattr(
        builder, "acs_local_farm_rent_holders_signal_gate", fake_farm_rent_gate
    )
    monkeypatch.setattr(
        builder,
        "require_acs_local_ssi_disability_donor",
        lambda frame: captured.setdefault("ssi_donor_base", frame),
    )
    monkeypatch.setattr(
        builder, "fetch_sipp_2023_ssi_disability_donor", lambda: sipp_path
    )
    monkeypatch.setattr(builder, "load_acs_local_ssi_disability_donor", fake_sipp_load)
    monkeypatch.setattr(
        builder, "with_acs_local_ssi_disability_criteria", fake_ssi_stage
    )
    monkeypatch.setattr(builder, "acs_local_ssi_disability_signal_gate", fake_ssi_gate)
    monkeypatch.setattr(
        builder, "load_acs_local_voluntary_filing_donor", fake_filing_load
    )
    monkeypatch.setattr(builder, "with_acs_local_voluntary_filing", fake_filing_stage)
    # microcosm#2022: the start receipts run on the frame the H5 is written
    # from, after the write. A receipt that raises is recorded in its place
    # and the build still finishes (here, on the default-allowance runs).
    real_start_receipts = builder.acs_local_start_receipts

    def start_receipts(**tables):
        pd.testing.assert_frame_equal(
            tables["person"], ssi_filled.table("person"), check_exact=True
        )
        order.append("start_receipts")
        if allow_default:
            raise RuntimeError("invented receipt failure")
        return real_start_receipts(**tables)

    monkeypatch.setattr(builder, "acs_local_start_receipts", start_receipts)

    def obbba_loader(keyword):
        def load(*paths):
            captured[f"{keyword}_load"] = paths
            order.append(f"{keyword}_load")
            return obbba_donors[keyword]

        return load

    monkeypatch.setattr(
        builder, "load_acs_local_tips_donor", obbba_loader("tips_donor")
    )
    monkeypatch.setattr(
        builder, "load_acs_local_overtime_donor", obbba_loader("overtime_donor")
    )
    monkeypatch.setattr(
        builder, "load_acs_local_auto_loans_donor", obbba_loader("auto_loans_donor")
    )

    # microcosm#454: the ESI employer premium's donor qualifier and gates.
    def qualify_esi_premium_donor(frame):
        captured.setdefault("esi_premium_donors", []).append(frame)
        order.append("esi_premium_donor")
        if waived:
            raise ValueError(waived_refusal)
        return frame, {"donor_channel": "asec"}

    signal_failures = ("invented: no ACS row carries the premium",) if waived else ()
    anchor_failures = (
        () if esi_premiums == "green" else ("invented: +20.0% from the anchor",)
    )

    def staging_esi_premium_gates(frame, *, time_period):
        captured["staging_esi_premium_gates"] = (frame, time_period)
        order.append("esi_premium_gates")
        return (
            GateResult(
                name="esi_premiums_signal",
                passed=not signal_failures,
                failures=signal_failures,
            ),
            GateResult(
                name="esi_premiums_anchor",
                passed=not anchor_failures,
                failures=anchor_failures,
                details={"relative_error": 0.0, "cross_check_ratio": float("nan")},
            ),
        )

    real_coverage = builder._require_default_transfer_coverage

    def recorded_coverage(result, donor, *, target_families=None):
        captured["coverage_plan"] = target_families
        return real_coverage(result, donor, target_families=target_families)

    monkeypatch.setattr(
        builder, "prepare_acs_local_esi_premium_donor", qualify_esi_premium_donor
    )
    monkeypatch.setattr(
        builder, "acs_local_esi_premium_gates", staging_esi_premium_gates
    )
    monkeypatch.setattr(
        builder, "_require_default_transfer_coverage", recorded_coverage
    )

    arguments = [
        "--base-h5",
        str(base_h5),
        "--out-h5",
        str(output_h5),
        "--summary",
        str(summary_path),
        "--source-manifest",
        str(manifest_path),
        "--inputs-dir",
        str(inputs_dir),
        "--puma-ladder",
        str(puma_ladder_path),
        "--max-households",
        "7",
        "--chunksize",
        "2000",
        "--acs-share",
        "0.4",
        "--seed",
        "11",
        "--geography-seed",
        "19",
    ]
    if waived:
        arguments.append("--allow-esi-premium-gaps")
    allowances = {
        "s_corp_income": "the donor holds S-corp income in partnership_income",
        "passive_partnership_s_corp_income": "the split is unknown",
    }
    if allow_default:
        for column, reason in allowances.items():
            arguments += ["--allow-default-donor-column", f"{column}={reason}"]
    if not staging_hours_pass:
        with pytest.raises(
            SystemExit, match="Local staging hours gate failed.*asec_puf"
        ):
            builder.main(arguments)
        assert captured["staging_hours_gate"] is True
        # The ESI gates grade the frame after the hours gate passes.
        assert "staging_esi_premium_gates" not in captured
        assert "write" not in captured
        assert not output_h5.exists()
        assert not summary_path.exists()
        return
    if esi_premiums == "red":
        # microcosm#454: a red ESI gate stops the build before the staging H5
        # (or its summary) is written.
        with pytest.raises(
            SystemExit,
            match=(
                "Local staging ESI employer premium gates failed: "
                "esi_premiums_anchor: invented: \\+20.0% from the anchor"
            ),
        ):
            builder.main(arguments)
        assert captured["staging_esi_premium_gates"][0] is ssi_filled
        assert order[-1] == "esi_premium_gates"
        assert "write" not in order
        assert "write" not in captured
        assert not output_h5.exists()
        assert not summary_path.exists()
        return
    exit_code = builder.main(arguments)

    assert exit_code == 0
    assert captured["manifest_path"] == manifest_path
    assert captured["puma_ladder_path"] == puma_ladder_path
    assert captured["fetch"] == (inputs_dir, manifest)
    actual_base, actual_source, build_options = captured["build"]
    assert actual_base is base
    assert actual_source.max_households == 7
    assert build_options.pop("puma_ladder") is puma_ladder
    assert callable(build_options.pop("hours_donor_factory"))
    assert build_options.pop("drop_group_quarters_children") is True
    # microcosm#454: the donor is qualified before the SIPP donor load and the
    # ACS fetch, and the same qualifier selects its rows when the transfer
    # runs. The gates grade the frame the H5 is written from: the one the SSI
    # disability stage returned, the last stage that replaces the frame. A
    # waived donor refusal leaves the transfer without the factory, and the
    # coverage check does not owe the premium.
    assert build_options.pop("esi_premium_donor_factory") is (
        None if waived else qualify_esi_premium_donor
    )
    coverage_families = {
        family for families in captured["coverage_plan"].values() for family in families
    }
    assert ("source_operator_esi_premiums" in coverage_families) is not waived
    assert "benefit_participation" in coverage_families
    assert len(captured["esi_premium_donors"]) == 1
    assert captured["esi_premium_donors"][0] is base
    gated_frame, gated_period = captured["staging_esi_premium_gates"]
    assert gated_frame is ssi_filled
    assert gated_period == 2024
    # microcosm#1720: each donor the builder loaded reaches the multispine
    # build as its own keyword; without a flag each loader reads its cache.
    for keyword, donor in obbba_donors.items():
        assert build_options.pop(keyword) is donor
    assert captured["tips_donor_load"] == (None,)
    assert captured["overtime_donor_load"] == (None,)
    assert captured["auto_loans_donor_load"] == (None, None)
    assert build_options == {
        "chunksize": 2000,
        "acs_share": 0.4,
        "target_families": transfer_plan,
        "hours_under15_policy": None,
        "work_disability_inputs": True,
        "status_inputs": True,
        "income_transfer": True,
        "split_adult_nonrelative_spm_units": True,
        "se_health_premiums": True,
        "weeks_deferrals": True,
        "group_quarters_housing": True,
        "coverage_anchors": True,
        "native_receipt_anchors": True,
        "wic_take_up": True,
        "semp_covers_partnership_income": True,
        "tax_scale_predictors": True,
        "snap_asset_predictors": True,
        "dependent_income": True,
        "own_investment": False,
        "farm_rent_holders": True,
        "donor_channel": builder.ACS_DONOR_CHANNEL_AUTO,
        "seed": 11,
        "n_estimators": 32,
        "max_targets_per_fit": 8,
        "geography_seed": 19,
    }
    assert captured["write"] == (ssi_filled, output_h5, 2024)
    assert captured["immigration_donor"] == (base, 2024)
    assert captured["immigration"] == (11, 2024)
    assert captured["audited"] is True
    # microcosm#1021: the work/disability gate sees the labelled frame, after
    # the immigration stage and before the input-null audit. microcosm#1022:
    # the SIPP donor is verified before the ACS fetch, and the SSI disability
    # stage runs after the income gate and before the input-null audit.
    # microcosm#1022: the native FS receipt anchor's gate grades the pooled
    # frame first, before any stage that replaces the frame. microcosm#454:
    # the ESI premium donor is qualified first, and its gates run last,
    # before the H5 is written. microcosm#1023: the SPM-unit gate grades the
    # pooled frame after the receipt anchor's gate and the SPM role's check.
    assert order == [
        "snap_asset_donor",
        "esi_premium_donor",
        "sipp_load",
        "filing_load",
        "tips_donor_load",
        "overtime_donor_load",
        "auto_loans_donor_load",
        "acs_fetch",
        "receipt_anchor_gate",
        "spm_unit_gate",
        "immigration",
        "work_disability_gate",
        "income_gate",
        "tax_scale_gate",
        "snap_asset_gate",
        "ssi_disability",
        "ssi_disability_gate",
        "voluntary_filing",
        "dependent_gate",
        "farm_rent_gate",
        "null_audit",
        "esi_premium_gates",
        "write",
        "start_receipts",
    ]

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["artifact_kind"] == "nullable_precalibration_staging_h5"
    assert summary["base"]["location"] == base_location
    assert summary["engine_versions"] == engine_versions
    assert summary["calibration_applied"] is False
    assert summary["simulation_ready"] is False
    assert summary["simulation_ready_except_calibration"] is True
    assert summary["simulation_readiness_blockers"] == ["calibration_not_applied"]
    assert [item["id"] for item in summary["reviewed_limitations"]] == [
        "acs_group_quarters_housing_universe",
        "native_acs_source_universe_blanks",
        "sub_puma_geographic_precision",
        "acs_spm_independence_role_household_partition",
        "acs_group_quarters_children_outside_spm_universe",
    ] + (["allowed_default_valued_donor_columns"] if allow_default else [])
    if allow_default:
        recorded = {
            column: {"entity": "person", "engine_default": 0, "reason": reason}
            for column, reason in allowances.items()
        }
        assert captured["dense_coverage"]["allowed_default_columns"] == allowances
        assert summary["orchestration"]["allow_default_donor_columns"] == allowances
        assert summary["allowed_default_donor_columns"] == recorded
        limitation = summary["reviewed_limitations"][-1]
        assert limitation["columns"] == recorded
        assert limitation["issue"] == "microcosm#922"
        assert limitation["calibration_blocker"] is False
    else:
        # Without the flag the gate call and the summary are unchanged.
        assert "allowed_default_columns" not in captured["dense_coverage"]
        assert "allow_default_donor_columns" not in summary["orchestration"]
        assert "allowed_default_donor_columns" not in summary
    assert summary["reviewed_limitations"][2]["unavailable_exact_geography"] == [
        "block_geoid",
        "tract_geoid",
    ]
    assert summary["reviewed_engine_input_nulls"] == [reviewed_null]
    assert summary["local_hours_gate"]["passed"] is True
    assert summary["acs_local_immigration"] == immigration_receipt
    assert summary["acs_local_immigration_gate"] == {
        "name": "acs_local_immigration_signal",
        "passed": True,
        "failures": [],
        "details": {"per_spine": {}},
    }
    assert captured["income_donor"] is base
    assert summary["acs_local_income_transfer"] == income_receipt
    assert summary["acs_local_income_transfer_gate"] == {
        "name": "acs_local_income_transfer_signal",
        "passed": True,
        "failures": [],
        "details": {"per_spine": {}},
    }
    # microcosm#2022: the tax-scale receipt and its gate, graded on the
    # declared plan the shared call fitted.
    assert summary["acs_local_tax_scale_predictors"] == tax_scale_receipt
    assert summary["acs_local_tax_scale_predictors_gate"] == {
        "name": "acs_local_tax_scale_predictors_signal",
        "passed": True,
        "failures": [],
        "details": {"review_bar": 0.1},
    }
    # microcosm#1712: the asset call's receipt and its structural gate, graded
    # on the declared plan whose shared family drew the three assets first.
    assert summary["acs_local_snap_asset_predictors"] == snap_asset_receipt
    assert summary["acs_local_snap_asset_predictors_gate"] == {
        "name": "acs_local_snap_asset_predictors_signal",
        "passed": True,
        "failures": [],
        "details": {"threshold": 3000.0},
    }
    assert summary["acs_local_dependent_income"] == dependent_receipt
    assert summary["acs_local_dependent_income_gate"] == {
        "name": "acs_local_dependent_income_signal",
        "passed": True,
        "failures": [],
        "details": dependent_receipt,
    }
    assert summary["acs_local_farm_rent_holders"] == farm_rent_receipt
    assert summary["acs_local_farm_rent_holders_gate"] == {
        "name": "acs_local_farm_rent_holders_signal",
        "passed": True,
        "failures": [],
        "details": {"acs": {}},
    }
    assert captured["ssi_donor_base"] is base
    assert captured["sipp_load"] == (sipp_path, 2024)
    assert captured["ssi_seed"] == 11
    assert summary["acs_local_ssi_disability"] == ssi_receipt
    # microcosm#1720: one SIPP path for both models; the build seed draws.
    assert captured["filing_load"] == Path(str(sipp_path))
    assert captured["filing_seed"] == 11
    assert summary["acs_local_voluntary_filing"] == filing_receipt
    assert summary["acs_local_ssi_disability_gate"] == {
        "name": "acs_local_ssi_disability_signal",
        "passed": True,
        "failures": [],
        "details": {"per_spine": {}},
    }
    assert summary["acs_local_receipt_anchors"] == anchor_receipt
    assert summary["acs_local_status_inputs"] == status_receipt
    assert summary["acs_local_se_health_premiums"] == se_health_receipt
    assert summary["acs_local_weeks_deferrals"] == weeks_deferrals_receipt
    assert summary["acs_local_group_quarters_housing"] == group_quarters_receipt
    assert summary["acs_local_coverage_anchors"] == coverage_receipt
    for key, receipt in obbba_receipts.items():
        assert summary[key] == receipt
    assert summary["acs_local_receipt_anchors_gate"] == {
        "name": "acs_local_receipt_anchor_signal",
        "passed": True,
        "failures": [],
        "details": {"snap": {"units_anchored": 1}},
    }
    assert summary["acs_local_spm_units"] == spm_receipt
    assert summary["acs_local_spm_units_gate"] == {
        "name": "acs_local_spm_unit_signal",
        "passed": True,
        "failures": [],
        "details": {"adult_nonrelatives": 0},
    }
    assert summary["acs_local_work_disability"] == work_disability_receipt
    assert summary["acs_local_work_disability_gate"] == {
        "name": "acs_local_work_disability_signal",
        "passed": True,
        "failures": [],
        "details": {"per_spine": {}},
    }
    self_employment = summary["acs_self_employment_identity_gate"]
    assert self_employment["name"] == "acs_self_employment_identity"
    assert self_employment["passed"] is True
    assert self_employment["failures"] == []
    assert self_employment["details"]["acs_person_rows"] == 1
    assert self_employment["details"]["semp_reported_rows"] == 1
    assert self_employment["details"]["mismatched_rows"] == 0
    assert self_employment["details"]["non_acs_component_rows"] == 0
    assert self_employment["details"]["base_and_sstb_rows"] == 0
    assert self_employment["details"]["partnership_on_semp_rows"] == 0
    assert self_employment["details"]["partnership_on_spouse_rows"] == 0
    assert self_employment["details"]["partnership_on_blank_semp_rows"] == 0
    assert self_employment["details"]["passive_without_line_32_rows"] == 0
    # A waived build records its red verdicts and the refusal it waived.
    assert summary["local_esi_premiums"] == {
        "enforced": not waived,
        "transferred": not waived,
        "donor_qualification_waived": waived_refusal if waived else None,
        "provenance": None,
        "signal_gate": {
            "name": "esi_premiums_signal",
            "passed": not waived,
            "failures": list(signal_failures),
            "details": {},
        },
        "anchor_gate": {
            "name": "esi_premiums_anchor",
            "passed": not waived,
            "failures": list(anchor_failures),
            # Strict JSON: a non-finite detail is written as null.
            "details": {"relative_error": 0.0, "cross_check_ratio": None},
        },
    }
    assert summary["orchestration"]["allow_esi_premium_gaps"] is waived
    start_receipts = summary["acs_local_start_receipts"]
    if allow_default:
        assert start_receipts == {
            "issue": "microcosm#2022",
            "status": "error",
            "graded": False,
            "required_by_release": False,
            "error": "RuntimeError: invented receipt failure",
        }
    else:
        assert start_receipts["status"] == "recorded"
        assert start_receipts["spines"] == ["acs_2024_1yr", "asec_puf"]
        assert start_receipts["states"] == ["06", "36"]
        assert start_receipts["person_rows"] == 2
        assert start_receipts["districts"]["lines"][0] == {
            "congressional_district_geoid": "0101",
            "spine": "asec_puf",
            "households": 1,
            "weight": 40.0,
            "kish_ess_rows": 1.0,
            "source_households": None,
            "kish_ess_source_households": None,
            "district_weight_share": 1.0,
        }
    assert "pending_engine_input_nulls" not in summary
    assert summary["staging_export_peak_estimate_bytes"] == 123_456
    assert summary["geography_ladder"] == {
        "path": str(puma_ladder_path.resolve()),
        "sha256": hashlib.sha256(b"puma-ladder").hexdigest(),
        "pumas": 1,
        "layer_vintages": {
            "congressional_district": "119th_congress",
            "county": "2020_census",
            "puma": "2020_puma",
            "tract": "2020_census",
        },
        "seed": 19,
        "assignment": summary["orchestration"]["provenance"]["geography_ladder"],
    }
    assert summary["acs_sources"]["manifest"] == str(manifest_path.resolve())
    assert (
        summary["acs_sources"]["manifest_sha256"] == hashlib.sha256(b"{}").hexdigest()
    )
    assert summary["acs_sources"]["artifacts"] == [
        {
            "role": "household",
            "filename": "csv_hus.zip",
            "url": manifest.artifacts[0].url,
            "sha256": "1" * 64,
            "size_bytes": 123,
            "local_path": str(household_zip.resolve()),
        },
        {
            "role": "person",
            "filename": "csv_pus.zip",
            "url": manifest.artifacts[1].url,
            "sha256": "2" * 64,
            "size_bytes": 456,
            "local_path": str(person_zip.resolve()),
        },
    ]
    assert summary["weights_audit"]["details"]["resolved_weight_kinds"] == {
        "acs_transfer:person:benefits": "design"
    }
    assert summary["rows"]["combined"] == {entity: 2 for entity in US_SCHEMA.entities}
    assert summary["household_weight_totals"] == {
        "base": 100.0,
        "combined": 100.0,
    }
    assert summary["spine_totals"] == {
        "acs_2024_1yr": {
            "rows": {entity: 1 for entity in US_SCHEMA.entities},
            "household_weight_total": 60.0,
        },
        "asec_puf": {
            "rows": {entity: 1 for entity in US_SCHEMA.entities},
            "household_weight_total": 40.0,
        },
    }
    assert summary["output"]["sha256"] == hashlib.sha256(b"combined-output").hexdigest()
    # Tracker task 3.1 · 1: the memory footprint and CPU time of each step
    # that ended before the summary was written, in the manifests' form.
    # ``export`` is still open then, so its figures are in telemetry only.
    assert "stage_resource_use" in summary
    resource_use = summary["stage_resource_use"]
    assert resource_use["memory_measure"] == MEMORY_MEASURE
    assert resource_use["reading_interval_seconds"] == READING_INTERVAL_SECONDS
    [emitter] = fake_telemetry_emitters
    assert [
        (entry["run_id"], entry["stage_id"], entry["status"])
        for entry in resource_use["stages"]
    ] == [
        (emitter.run.run_id, step, "completed")
        for step in (
            "load_donor",
            "fetch_acs_sources",
            "build_multispine",
            "local_inputs",
            "audit_inputs",
        )
    ]
    for entry in resource_use["stages"]:
        assert set(FIGURE_NAMES) <= set(entry), entry["stage_id"]


def test_esi_premium_donor_is_qualified_before_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """microcosm#454: a donor without the stage's premium stops the build
    before the SIPP donor load and the ACS fetch."""

    builder = _load_builder_module()
    monkeypatch.setattr(
        builder.acs_sources, "load_acs_source_manifest", lambda path: _manifest()
    )
    monkeypatch.setattr(builder, "_load_base_frame", lambda path: _frame())
    monkeypatch.setattr(builder, "_sha256", lambda path: "0" * 64)
    monkeypatch.setattr(
        builder, "_require_dense_donor_coverage", lambda frame, **kwargs: None
    )
    # microcosm#1020/#1022: this donor carries no immigration columns, ASEC
    # observation role or SSI disability criteria; this test checks the ESI
    # premium qualification only.
    monkeypatch.setattr(builder, "_require_immigration_donor", lambda *_a, **_k: None)
    monkeypatch.setattr(builder, "_require_income_donor", lambda *_a: None)
    monkeypatch.setattr(builder, "_require_snap_asset_donor", lambda *_a: None)
    monkeypatch.setattr(builder, "_require_ssi_disability_donor", lambda *_a: None)

    def must_not_load_sipp(*_args, **_kwargs):
        pytest.fail("the SIPP donor must not load for an unqualified ESI donor")

    def must_not_fetch(*_args, **_kwargs):
        pytest.fail("source fetch must not run for an unqualified ESI donor")

    monkeypatch.setattr(builder, "_load_ssi_disability_donor", must_not_load_sipp)
    monkeypatch.setattr(builder.acs_sources, "fetch_acs_pums_sources", must_not_fetch)

    with pytest.raises(SystemExit) as exc:
        builder.main(["--base-h5", "prestage.h5", "--out-h5", "combined.h5"])

    message = str(exc.value)
    assert "failed the ESI employer premium qualification" in message
    assert "employer_sponsored_insurance_premiums" in message
    assert "meps_esi_premiums stage" in message
    assert "--allow-esi-premium-gaps" in message


def test_esi_premium_donor_refusal_is_a_recorded_waiver_for_a_diagnostic_build() -> (
    None
):
    builder = _load_builder_module()

    waiver = builder._qualify_esi_premium_donor(_frame(), allow_gaps=True)

    assert waiver is not None
    assert "built without the meps_esi_premiums stage" in waiver


def test_local_coverage_plan_owes_the_premium_only_when_it_was_transferred() -> None:
    builder = _load_builder_module()
    hours_only = builder.acs_local_transfer_target_families()

    with_premium = builder._local_coverage_plan(esi_premiums=True)
    without_premium = builder._local_coverage_plan(esi_premiums=False)

    assert with_premium["person"]["source_operator_esi_premiums"] == (
        "employer_sponsored_insurance_premiums",
    )
    assert without_premium == hours_only
    assert {
        family: targets
        for family, targets in with_premium["person"].items()
        if family != "source_operator_esi_premiums"
    } == dict(hours_only["person"])
    # The composition copies: the shared plans are not edited in place.
    assert builder.acs_local_transfer_target_families() == hours_only
    assert (
        "source_operator_esi_premiums"
        not in (builder.declared_acs_transfer_target_families()["person"])
    )


def _esi_premium_gates(*, signal: tuple[str, ...] = (), anchor: tuple[str, ...] = ()):
    return lambda frame, *, time_period: (
        GateResult(name="esi_premiums_signal", passed=not signal, failures=signal),
        GateResult(name="esi_premiums_anchor", passed=not anchor, failures=anchor),
    )


def test_red_staging_esi_premium_gates_abort_before_export(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_builder_module()
    result = builder.AcsMultispineResult(frame=_frame(), provenance={})
    monkeypatch.setattr(
        builder,
        "acs_local_esi_premium_gates",
        _esi_premium_gates(anchor=("off the anchor",)),
    )

    with pytest.raises(SystemExit) as exc:
        builder._local_esi_premium_evidence(
            result, period=2024, waiver=None, allow_gaps=False
        )

    assert "Local staging ESI employer premium gates failed" in str(exc.value)
    assert "esi_premiums_anchor: off the anchor" in str(exc.value)


def test_waived_staging_esi_premium_gates_are_recorded_red(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_builder_module()
    result = builder.AcsMultispineResult(frame=_frame(), provenance={})
    missing = ("person column missing: employer_sponsored_insurance_premiums.",)
    monkeypatch.setattr(
        builder,
        "acs_local_esi_premium_gates",
        _esi_premium_gates(signal=missing, anchor=missing),
    )

    evidence = builder._local_esi_premium_evidence(
        result,
        period=2024,
        waiver="Local ESI premium donor lacks the column.",
        allow_gaps=True,
    )

    assert evidence["enforced"] is False
    assert evidence["transferred"] is False
    assert evidence["donor_qualification_waived"] == (
        "Local ESI premium donor lacks the column."
    )
    assert evidence["signal_gate"]["passed"] is False
    assert evidence["signal_gate"]["failures"] == list(missing)
    assert evidence["anchor_gate"]["failures"] == list(missing)
    json.dumps(evidence, allow_nan=False)


def test_staging_esi_premium_evidence_on_a_real_lane_is_strict_json() -> None:
    """The real gates on the real lane orchestration's result: green, and
    written to the strict-JSON staging summary as is, the transfer and anchor
    receipts included (the summary also records the whole provenance)."""

    from test_support.microcosm_build.us_acs_local_esi_premiums import (
        build_lane,
        dense_donor,
        raw_acs,
    )

    builder = _load_builder_module()
    result = build_lane(dense_donor(), raw_acs())

    evidence = builder._local_esi_premium_evidence(
        result, period=2024, waiver=None, allow_gaps=False
    )

    assert evidence["signal_gate"]["passed"] is True
    assert evidence["anchor_gate"]["passed"] is True
    assert evidence["provenance"] is result.provenance["local_esi_premiums"]
    assert set(evidence["provenance"]) == {"source", "anchor"}
    json.dumps(evidence, sort_keys=True, allow_nan=False)
    json.dumps(result.provenance, sort_keys=True, allow_nan=False)


def test_immigration_stage_failures_abort_staging(monkeypatch) -> None:
    """microcosm#1020: a failed stage or gate never reaches the null audit."""

    builder = _load_builder_module()
    result = builder.AcsMultispineResult(frame=_frame())

    def refusing_stage(frame, *, seed, time_period):
        raise ValueError("3 foreign-born ACS person(s) have a blank YOEP")

    monkeypatch.setattr(builder, "with_acs_local_immigration_inputs", refusing_stage)
    with pytest.raises(SystemExit, match=r"microcosm#1020\): 3 foreign-born"):
        builder._with_local_immigration(result, seed=0, period=2024)

    labelled = _frame()
    monkeypatch.setattr(
        builder,
        "with_acs_local_immigration_inputs",
        lambda frame, *, seed, time_period: (labelled, {"issue": "microcosm#1020"}),
    )
    monkeypatch.setattr(
        builder,
        "acs_local_immigration_signal_gate",
        lambda frame, *, time_period: GateResult(
            name="acs_local_immigration_signal",
            passed=False,
            failures=("acs_2024_1yr: ssn_card_type is constant 'CITIZEN'",),
        ),
    )
    with pytest.raises(
        SystemExit, match="Local staging immigration gate failed: acs_2024_1yr"
    ):
        builder._with_local_immigration(result, seed=0, period=2024)

    monkeypatch.setattr(
        builder,
        "acs_local_immigration_signal_gate",
        lambda frame, *, time_period: GateResult(
            name="acs_local_immigration_signal", passed=True, failures=()
        ),
    )
    updated, entries = builder._with_local_immigration(result, seed=0, period=2024)
    assert updated.frame is labelled
    assert entries["acs_local_immigration"] == {"issue": "microcosm#1020"}
    assert entries["acs_local_immigration_gate"]["passed"] is True


def test_immigration_donor_preflight_refuses_before_transfer(monkeypatch) -> None:
    builder = _load_builder_module()

    def refusing_donor(frame, *, time_period):
        raise ValueError("The donor lacks person column(s) ['PRCITSHP']")

    monkeypatch.setattr(builder, "require_acs_local_immigration_donor", refusing_donor)
    with pytest.raises(SystemExit, match=r"cannot seed .* \['PRCITSHP'\]"):
        builder._require_immigration_donor(_frame(), period=2024)


def test_work_disability_gate_failures_abort_staging(monkeypatch) -> None:
    """microcosm#1021: no receipt, or a failed gate, never reaches the audit."""

    builder = _load_builder_module()
    without = builder.AcsMultispineResult(frame=_frame(), provenance={})
    with pytest.raises(SystemExit, match=r"no native work/disability receipt"):
        builder._require_local_work_disability(without)

    receipt = {"issue": "microcosm#1021"}
    result = builder.AcsMultispineResult(
        frame=_frame(), provenance={"acs_local_work_disability": receipt}
    )
    monkeypatch.setattr(
        builder,
        "acs_local_work_disability_signal_gate",
        lambda frame, *, receipt: GateResult(
            name="acs_local_work_disability_signal",
            passed=False,
            failures=("acs_2024_1yr: is_disabled is constant False",),
        ),
    )
    with pytest.raises(
        SystemExit, match="Local staging work/disability gate failed: acs_2024_1yr"
    ):
        builder._require_local_work_disability(result)

    monkeypatch.setattr(
        builder,
        "acs_local_work_disability_signal_gate",
        lambda frame, *, receipt: GateResult(
            name="acs_local_work_disability_signal", passed=True, failures=()
        ),
    )
    entries = builder._require_local_work_disability(result)
    assert entries["acs_local_work_disability"] is receipt
    assert entries["acs_local_work_disability_gate"]["passed"] is True


def test_dependent_income_mismatch_aborts_staging() -> None:
    builder = _load_builder_module()
    acs = _frame(spines=("acs_2024_1yr", "acs_2024_1yr")).with_columns(
        "person",
        tax_unit_role_input=["HEAD", "DEPENDENT"],
        acs_interest_dividend_rental_income=[0.0, 300.0],
        acs_retirement_income=[0.0, 0.0],
        OIP=[0.0, 0.0],
        ADJINC=[1e6, 1e6],
        taxable_interest_income=[1.0, 100.0],
        taxable_private_pension_income=[2.0, 0.0],
        miscellaneous_income=[3.0, 0.0],
    )
    frame, receipt = with_acs_local_dependent_income(acs)
    result = SimpleNamespace(frame=frame, provenance={})
    with pytest.raises(SystemExit, match="no dependent income receipt"):
        builder._require_local_dependent_income(result)
    result.provenance["acs_local_dependent_income"] = receipt
    entries = builder._require_local_dependent_income(result)
    assert entries["acs_local_dependent_income_gate"]["passed"]
    result.frame = frame.with_columns("person", taxable_interest_income=[1.0, 299.99])
    with pytest.raises(SystemExit, match="dependent income gate failed.*investment"):
        builder._require_local_dependent_income(result)


def test_excess_farm_rent_aborts_staging() -> None:
    builder = _load_builder_module()
    spines = ("asec_puf", "acs_2024_1yr")
    drawn = _frame(spines=spines).with_columns(
        "person", tax_unit_role_input=["HEAD", "HEAD"], farm_rent_income=[0.0, 5.0]
    )
    returns = farm_rent_returns(drawn)
    donor = replace(returns, amounts=returns.amounts[:1], weights=returns.weights[:1])
    # The step sees the ACS rows alone. Here both rows go in, and only the ACS
    # row holds farm rent.
    frame, receipt = with_acs_local_farm_rent_holders(drawn, donor)
    result = SimpleNamespace(frame=frame, provenance={})
    with pytest.raises(SystemExit, match="no farm rent holder receipt"):
        builder._require_local_farm_rent_holders(result)
    result.provenance["acs_local_farm_rent_holders"] = receipt
    entries = builder._require_local_farm_rent_holders(result)
    assert entries["acs_local_farm_rent_holders"] is receipt
    assert entries["acs_local_farm_rent_holders_gate"]["passed"]
    result.frame = drawn
    with pytest.raises(SystemExit, match="holder gate failed.*positive"):
        builder._require_local_farm_rent_holders(result)


def test_tax_scale_predictor_gate_failures_abort_staging(monkeypatch) -> None:
    """microcosm#2022: no receipt, or a failed gate, never reaches the audit."""

    builder = _load_builder_module()
    plan = {"person": {"benefit_participation": ("takes_up_snap_if_eligible",)}}
    without = builder.AcsMultispineResult(frame=_frame(), provenance={})
    with pytest.raises(
        SystemExit, match=r"no tax-scale predictor receipt \(microcosm#2022\)"
    ):
        builder._require_local_tax_scale_predictors(without, plan=plan)

    receipt = {"issue": "microcosm#2022"}
    result = builder.AcsMultispineResult(
        frame=_frame(), provenance={"acs_local_tax_scale_predictors": receipt}
    )
    graded: list[object] = []

    def gate(passed):
        def grade(frame, *, receipt, target_families):
            graded.append(target_families)
            return GateResult(
                name="acs_local_tax_scale_predictors_signal",
                passed=passed,
                failures=() if passed else ("invented: reporters_lost is 2, not 0.",),
            )

        return grade

    monkeypatch.setattr(
        builder, "acs_local_tax_scale_predictor_signal_gate", gate(False)
    )
    with pytest.raises(
        SystemExit,
        match="Local staging tax-scale predictor gate failed: invented: reporters",
    ):
        builder._require_local_tax_scale_predictors(result, plan=plan)

    monkeypatch.setattr(
        builder, "acs_local_tax_scale_predictor_signal_gate", gate(True)
    )
    entries = builder._require_local_tax_scale_predictors(result, plan=plan)
    assert entries["acs_local_tax_scale_predictors"] is receipt
    assert entries["acs_local_tax_scale_predictors_gate"]["passed"] is True
    assert graded == [plan, plan]


def test_snap_asset_predictor_gate_failures_abort_staging(monkeypatch) -> None:
    """microcosm#1712: no receipt, or a failed gate, never reaches the audit."""

    builder = _load_builder_module()
    plan = {"person": {"model_required_numeric": ("bank_account_assets",)}}
    without = builder.AcsMultispineResult(frame=_frame(), provenance={})
    with pytest.raises(
        SystemExit, match=r"no SNAP asset predictor receipt \(microcosm#1712\)"
    ):
        builder._require_local_snap_asset_predictors(without, plan=plan)

    receipt = {"issue": "microcosm#1712"}
    result = builder.AcsMultispineResult(
        frame=_frame(), provenance={"acs_local_snap_asset_predictors": receipt}
    )
    graded: list[object] = []

    def gate(passed):
        def grade(frame, *, receipt, target_families):
            graded.append(target_families)
            return GateResult(
                name="acs_local_snap_asset_predictors_signal",
                passed=passed,
                failures=() if passed else ("invented: drawn again on 1 of 2.",),
            )

        return grade

    monkeypatch.setattr(
        builder, "acs_local_snap_asset_predictor_signal_gate", gate(False)
    )
    with pytest.raises(
        SystemExit,
        match="Local staging SNAP asset predictor gate failed: invented: drawn",
    ):
        builder._require_local_snap_asset_predictors(result, plan=plan)

    monkeypatch.setattr(
        builder, "acs_local_snap_asset_predictor_signal_gate", gate(True)
    )
    entries = builder._require_local_snap_asset_predictors(result, plan=plan)
    assert entries["acs_local_snap_asset_predictors"] is receipt
    assert entries["acs_local_snap_asset_predictors_gate"]["passed"] is True
    assert graded == [plan, plan]


def test_donor_without_snap_receipt_fails_before_fetch() -> None:
    """microcosm#1712: the asset call reads the donor's receives_snap; a donor
    without it stops R1 before any fetch or fit."""

    builder = _load_builder_module()
    with pytest.raises(
        SystemExit,
        match=r"SNAP receipt predictor \(microcosm#1712\): .*carry no 'receives_snap'",
    ):
        builder._require_snap_asset_donor(_frame())
    donor = _frame()
    spm = donor.table("spm_unit").assign(receives_snap=[True, False])
    builder._require_snap_asset_donor(donor.replace_tables(spm_unit=spm))


def test_dense_donor_coverage_grades_each_call_on_its_rows(monkeypatch) -> None:
    """microcosm#2022 (tax-only): the shared plan's tax families fit on every
    donor row and the rest on --donor-channel, so the coverage gate grades
    each call on the rows it fits, with one engine; a plan with one call is
    graded once, as before."""

    builder = _load_builder_module()
    base = object()
    engine = object()
    graded: list[tuple[object, ...]] = []

    def fake_gate(frame, **kwargs):
        graded.append((frame, kwargs))
        return {
            column: {"call": kwargs["donor_channel"]}
            for column in kwargs.get("allowed_default_columns", {})
        }

    monkeypatch.setattr(builder, "_require_dense_donor_coverage", fake_gate)
    monkeypatch.setitem(
        sys.modules,
        "microcosm.frame.adapters.policyengine_us",
        SimpleNamespace(PolicyEngineUSEngine=lambda: engine),
    )
    tax = {
        "person": {"puf_tax_itemization": ("taxable_interest_income",)},
        "tax_unit": {"puf_tax_itemization": ("first_home_mortgage_balance",)},
    }
    other = {"person": {"benefit_participation": ("takes_up_snap_if_eligible",)}}
    plan = {
        "person": {**tax["person"], **other["person"]},
        "tax_unit": tax["tax_unit"],
    }
    assert (
        builder._require_dense_donor_coverage_by_call(
            base, donor_channel="auto", target_families=plan
        )
        == {}
    )
    assert graded == [
        (base, {"engine": engine, "donor_channel": None, "target_families": tax}),
        (base, {"engine": engine, "donor_channel": "auto", "target_families": other}),
    ]

    # An allowance goes to each call that consumes its column; one that no
    # call consumes goes to the last call, which refuses it.
    def fake_requirements(selected, families):
        rows, channel = selected
        assert rows is base
        consumed = "taxable_interest_income" if channel is None else "receives_snap"
        return {"person": ["age", consumed]}

    monkeypatch.setattr(
        builder,
        "_coverage_donor_channel",
        lambda frame, channel: ((frame, channel), channel),
    )
    monkeypatch.setattr(builder, "acs_transfer_donor_requirements", fake_requirements)
    graded.clear()
    allowances = {
        "age": "a",
        "taxable_interest_income": "b",
        "receives_snap": "c",
        "unknown": "d",
    }
    allowed = builder._require_dense_donor_coverage_by_call(
        base,
        engine,
        donor_channel="auto",
        target_families=plan,
        allowed_default_columns=allowances,
    )
    assert [kwargs["allowed_default_columns"] for _, kwargs in graded] == [
        {"age": "a", "taxable_interest_income": "b"},
        {"age": "a", "receives_snap": "c", "unknown": "d"},
    ]
    assert allowed == {
        "age": {"call": "auto"},
        "taxable_interest_income": {"call": None},
        "receives_snap": {"call": "auto"},
        "unknown": {"call": "auto"},
    }

    # One call: graded once on that call's rows, with the plan and the
    # allowances as given and no engine of its own.
    for families, channel in ((other, "auto"), (tax, None), ((), "auto")):
        graded.clear()
        builder._require_dense_donor_coverage_by_call(
            base,
            donor_channel="auto",
            target_families=families,
            allowed_default_columns={"age": "a"},
        )
        assert graded == [
            (
                base,
                {
                    "donor_channel": channel,
                    "target_families": families,
                    "allowed_default_columns": {"age": "a"},
                },
            )
        ]
        assert graded[0][1]["target_families"] is families


def test_receipt_anchor_gate_failures_abort_staging(monkeypatch) -> None:
    """microcosm#1022: no receipt, or a failed gate, never reaches the audit."""

    builder = _load_builder_module()
    without = builder.AcsMultispineResult(frame=_frame(), provenance={})
    with pytest.raises(
        SystemExit, match=r"no receipt-anchor receipt \(microcosm#1022\)"
    ):
        builder._require_local_receipt_anchors(without)

    receipt = {"issue": "microcosm#1022"}
    result = builder.AcsMultispineResult(
        frame=_frame(), provenance={"acs_local_receipt_anchors": receipt}
    )
    monkeypatch.setattr(
        builder,
        "acs_local_receipt_anchor_signal_gate",
        lambda frame, *, receipt: GateResult(
            name="acs_local_receipt_anchor_signal",
            passed=False,
            failures=("acs_2024_1yr: 2 SPM unit(s) report SNAP receipt",),
        ),
    )
    with pytest.raises(
        SystemExit, match="Local staging receipt-anchor gate failed: acs_2024_1yr"
    ):
        builder._require_local_receipt_anchors(result)

    monkeypatch.setattr(
        builder,
        "acs_local_receipt_anchor_signal_gate",
        lambda frame, *, receipt: GateResult(
            name="acs_local_receipt_anchor_signal", passed=True, failures=()
        ),
    )
    entries = builder._require_local_receipt_anchors(result)
    assert entries["acs_local_receipt_anchors"] is receipt
    assert entries["acs_local_receipt_anchors_gate"]["passed"] is True


def test_spm_unit_gate_failures_abort_staging(monkeypatch) -> None:
    """microcosm#1023: no receipt, or a failed gate, never reaches the audit."""

    builder = _load_builder_module()
    without = builder.AcsMultispineResult(frame=_frame(), provenance={})
    with pytest.raises(SystemExit, match=r"no SPM-unit receipt \(microcosm#1023\)"):
        builder._require_local_spm_units(without)

    receipt = {"issue": "microcosm#1023"}
    result = builder.AcsMultispineResult(
        frame=_frame(), provenance={"acs_local_spm_units": receipt}
    )
    monkeypatch.setattr(
        builder,
        "acs_local_spm_unit_signal_gate",
        lambda frame, *, receipt: GateResult(
            name="acs_local_spm_unit_signal",
            passed=False,
            failures=("acs_2024_1yr: 2 adult roommate(s) share an SPM unit",),
        ),
    )
    with pytest.raises(
        SystemExit, match="Local staging SPM-unit gate failed: acs_2024_1yr"
    ):
        builder._require_local_spm_units(result)

    monkeypatch.setattr(
        builder,
        "acs_local_spm_unit_signal_gate",
        lambda frame, *, receipt: GateResult(
            name="acs_local_spm_unit_signal", passed=True, failures=()
        ),
    )
    entries = builder._require_local_spm_units(result)
    assert entries["acs_local_spm_units"] is receipt
    assert entries["acs_local_spm_units_gate"]["passed"] is True


def test_ssi_disability_stage_failures_abort_staging(monkeypatch) -> None:
    """microcosm#1022: a failed stage or gate never reaches the null audit."""

    builder = _load_builder_module()
    result = builder.AcsMultispineResult(frame=_frame())

    def refusing_stage(frame, *, sipp_donor, donor_identity, seed):
        raise ValueError("1 ACS person(s) have a blank transferred disability_benefits")

    monkeypatch.setattr(
        builder, "with_acs_local_ssi_disability_criteria", refusing_stage
    )
    with pytest.raises(SystemExit, match=r"microcosm#1022\): 1 ACS person"):
        builder._with_local_ssi_disability(
            result, sipp_donor=None, donor_identity={}, seed=0
        )

    filled = _frame()
    receipt = {"issue": "microcosm#1022"}
    monkeypatch.setattr(
        builder,
        "with_acs_local_ssi_disability_criteria",
        lambda frame, **kwargs: (filled, receipt),
    )
    monkeypatch.setattr(
        builder,
        "acs_local_ssi_disability_signal_gate",
        lambda frame, *, receipt: GateResult(
            name="acs_local_ssi_disability_signal",
            passed=False,
            failures=("acs_2024_1yr: meets_ssi_disability_criteria is constant",),
        ),
    )
    with pytest.raises(
        SystemExit,
        match="Local staging SSI disability-criteria gate failed: acs_2024_1yr",
    ):
        builder._with_local_ssi_disability(
            result, sipp_donor=None, donor_identity={}, seed=0
        )

    monkeypatch.setattr(
        builder,
        "acs_local_ssi_disability_signal_gate",
        lambda frame, *, receipt: GateResult(
            name="acs_local_ssi_disability_signal", passed=True, failures=()
        ),
    )
    updated, entries = builder._with_local_ssi_disability(
        result, sipp_donor=None, donor_identity={}, seed=0
    )
    assert updated.frame is filled
    assert entries["acs_local_ssi_disability"] is receipt
    assert entries["acs_local_ssi_disability_gate"]["passed"] is True


def test_ssi_disability_donor_preflight_refuses_before_transfer(monkeypatch) -> None:
    builder = _load_builder_module()

    def refusing_donor(frame):
        raise ValueError(
            "The donor release lacks person column 'meets_ssi_disability_criteria'"
        )

    monkeypatch.setattr(
        builder, "require_acs_local_ssi_disability_donor", refusing_donor
    )
    with pytest.raises(SystemExit, match=r"cannot anchor .* lacks person column"):
        builder._require_ssi_disability_donor(_frame())


def test_sipp_donor_uses_the_given_path_or_refuses_clearly(
    monkeypatch, tmp_path: Path
) -> None:
    """microcosm#1022: --sipp-donor skips the fetch; an unavailable or
    unverifiable donor stops staging with the option to pass."""

    builder = _load_builder_module()
    calls: list[tuple[Path, int]] = []

    def loader(path, *, time_period):
        calls.append((path, time_period))
        return "donor", {"path": str(path)}

    monkeypatch.setattr(
        builder,
        "fetch_sipp_2023_ssi_disability_donor",
        lambda: pytest.fail("an explicit --sipp-donor must not fetch"),
    )
    monkeypatch.setattr(builder, "load_acs_local_ssi_disability_donor", loader)
    local = tmp_path / "pu2023.csv"
    assert builder._load_ssi_disability_donor(local, period=2024) == (
        "donor",
        {"path": str(local)},
    )
    assert calls == [(local, 2024)]

    def offline():
        raise OSError("network is unreachable")

    monkeypatch.setattr(builder, "fetch_sipp_2023_ssi_disability_donor", offline)
    with pytest.raises(
        SystemExit,
        match=r"microcosm#1022\) is unavailable: network is unreachable Pass "
        r"--sipp-donor",
    ):
        builder._load_ssi_disability_donor(None, period=2024)

    def corrupt(path, *, time_period):
        raise ValueError("SIPP 2023 SSI disability donor failed sha-256 verification")

    monkeypatch.setattr(builder, "load_acs_local_ssi_disability_donor", corrupt)
    with pytest.raises(SystemExit, match="sha-256 verification"):
        builder._load_ssi_disability_donor(local, period=2024)


def test_obbba_input_donors_use_the_given_paths_or_refuse_clearly(
    monkeypatch, tmp_path: Path
) -> None:
    """microcosm#1720: each OBBBA input donor reads its flag's path (its
    cache without one) and an unavailable donor stops staging naming it."""

    builder = _load_builder_module()
    calls: dict[str, tuple] = {}

    def loader(keyword):
        def load(*paths):
            calls[keyword] = paths
            return builder.AcsLocalDonor(pd.DataFrame(), {"keyword": keyword})

        return load

    for name, keyword in (
        ("load_acs_local_tips_donor", "tips_donor"),
        ("load_acs_local_overtime_donor", "overtime_donor"),
        ("load_acs_local_auto_loans_donor", "auto_loans_donor"),
    ):
        monkeypatch.setattr(builder, name, loader(keyword))
    args = builder._parse_args(
        [
            "--base-h5",
            "d.h5",
            "--out-h5",
            "c.h5",
            "--sipp-tip-donor",
            str(tmp_path / "tips.csv.gz"),
            "--scf-full-extract",
            str(tmp_path / "p22i6.dta"),
        ]
    )
    donors = builder._load_obbba_input_donors(args)

    assert {keyword: donor.identity for keyword, donor in donors.items()} == {
        "tips_donor": {"keyword": "tips_donor"},
        "overtime_donor": {"keyword": "overtime_donor"},
        "auto_loans_donor": {"keyword": "auto_loans_donor"},
    }
    assert calls == {
        "tips_donor": (tmp_path / "tips.csv.gz",),
        "overtime_donor": (None,),
        "auto_loans_donor": (None, tmp_path / "p22i6.dta"),
    }

    def offline(path):
        raise OSError("network is unreachable")

    monkeypatch.setattr(builder, "load_acs_local_overtime_donor", offline)
    with pytest.raises(
        SystemExit,
        match=r"2024 CPS ORG wage donor \(--org-wages-donor\) for the ACS local "
        r"OBBBA inputs \(microcosm#1720\) is unavailable: network is unreachable",
    ):
        builder._load_obbba_input_donors(args)

    def corrupt(summary, full):
        raise ValueError("SCF 2022 full extract member sha256 mismatch")

    monkeypatch.setattr(builder, "load_acs_local_overtime_donor", loader("overtime"))
    monkeypatch.setattr(builder, "load_acs_local_auto_loans_donor", corrupt)
    with pytest.raises(SystemExit, match=r"--scf-full-extract\).*sha256 mismatch"):
        builder._load_obbba_input_donors(args)


def test_weights_audit_failure_aborts_before_export() -> None:
    builder = _load_builder_module()
    result = builder.AcsMultispineResult(
        frame=_frame(),
        fit_records=(FitWeightRecord("acs_transfer:person:benefits", "none"),),
    )

    with pytest.raises(SystemExit) as exc:
        builder._audit_fits(result)

    assert "Weights audit failed" in str(exc.value)
    assert "acs_transfer:person:benefits" in str(exc.value)
    assert "unweighted" in str(exc.value)


def test_default_transfer_fails_closed_before_fetch_without_benefit_participation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        builder.acs_sources,
        "load_acs_source_manifest",
        lambda path: _manifest(),
    )
    monkeypatch.setattr(
        builder,
        "_load_base_frame",
        lambda path: _frame(benefit_participation=False),
    )
    monkeypatch.setattr(builder, "_sha256", lambda path: "0" * 64)

    def must_not_fetch(*_args, **_kwargs):
        raise AssertionError("source fetch must not run for an incomplete donor")

    monkeypatch.setattr(
        builder.acs_sources,
        "fetch_acs_pums_sources",
        must_not_fetch,
    )

    with pytest.raises(SystemExit) as exc:
        builder.main(
            [
                "--base-h5",
                "incomplete.h5",
                "--out-h5",
                "combined.h5",
            ]
        )

    assert "no takes_up_*" in str(exc.value)
    assert "must run after the benefit input-family stages" in str(exc.value)


def test_empty_transfer_audit_is_not_treated_as_success() -> None:
    builder = _load_builder_module()

    with pytest.raises(SystemExit) as exc:
        builder._audit_fits(
            SimpleNamespace(
                fit_records=(),
            )
        )

    assert "produced no fit records" in str(exc.value)


class _DefaultsEngine:
    _defaults = {
        "age": 0,
        "alimony_income": 0.0,
        "employment_income_before_lsr": 0.0,
        "has_esi": False,
        "is_female": False,
        "state_fips": 0,
        "takes_up_snap_if_eligible": True,
        "weekly_hours_worked_before_lsr": 40.0,
    }

    def default_values(self, names):
        return {name: self._defaults[name] for name in names if name in self._defaults}


def test_dense_donor_ignores_default_runtime_column_not_consumed_by_transfer() -> None:
    builder = _load_builder_module()
    base = _frame()
    base = base.with_columns("person", weekly_hours_worked_before_lsr=[40.0, 40.0])

    builder._require_dense_donor_coverage(
        base,
        engine=_DefaultsEngine(),
        donor_channel=None,
        target_families={
            "person": {
                "benefit_participation": ("takes_up_snap_if_eligible",),
            }
        },
    )


def test_dense_donor_missing_transfer_consumed_column_fails_hard() -> None:
    builder = _load_builder_module()

    with pytest.raises(SystemExit) as exc:
        builder._require_dense_donor_coverage(
            _frame(),
            engine=_DefaultsEngine(),
            donor_channel=None,
            target_families={"person": {"health": ("has_esi",)}},
        )

    message = str(exc.value)
    assert "hard ACS transfer-consumption gate" in message
    assert "person.has_esi" in message
    assert "transfer-consumed column is absent" in message


def test_dense_donor_default_transfer_consumed_column_fails_hard() -> None:
    builder = _load_builder_module()
    base = _frame()
    base = base.with_columns("person", has_esi=[False, False])

    with pytest.raises(SystemExit) as exc:
        builder._require_dense_donor_coverage(
            base,
            engine=_DefaultsEngine(),
            donor_channel=None,
            target_families={"person": {"health": ("has_esi",)}},
        )

    message = str(exc.value)
    assert "hard ACS transfer-consumption gate" in message
    assert "person.has_esi" in message
    assert "every observed donor value equals the engine default" in message


def test_dense_donor_default_consumed_optional_feature_fails_hard() -> None:
    builder = _load_builder_module()
    base = _frame()
    base = base.with_columns("person", employment_income_before_lsr=[0.0, 0.0])

    with pytest.raises(SystemExit) as exc:
        builder._require_dense_donor_coverage(
            base,
            engine=_DefaultsEngine(),
            donor_channel=None,
            target_families={
                "person": {
                    "benefit_participation": ("takes_up_snap_if_eligible",),
                }
            },
        )

    message = str(exc.value)
    assert "person.employment_income_before_lsr" in message
    assert "every observed donor value equals the engine default" in message


class _LineThirtyTwoEngine(_DefaultsEngine):
    _defaults = {
        **_DefaultsEngine._defaults,
        "s_corp_income": 0.0,
        "passive_partnership_s_corp_income": 0.0,
    }


_LINE_32_PLAN = {
    "person": {
        "puf_tax_itemization": ("s_corp_income", "passive_partnership_s_corp_income")
    }
}
_LINE_32_ALLOWANCES = {
    "s_corp_income": "the donor holds S-corp income in partnership_income",
    "passive_partnership_s_corp_income": "the split is unknown",
}


def _line_32_frame(**columns: list[float]) -> Frame:
    base = _frame()
    base = base.with_columns(
        "person", s_corp_income=[0.0, 0.0], passive_partnership_s_corp_income=[0.0, 0.0]
    )
    for column, values in columns.items():
        base = base.with_columns("person", **{column: values})
    return base


def test_dense_donor_default_columns_still_fail_without_an_allowance() -> None:
    builder = _load_builder_module()

    with pytest.raises(SystemExit) as exc:
        builder._require_dense_donor_coverage(
            _line_32_frame(),
            engine=_LineThirtyTwoEngine(),
            donor_channel=None,
            target_families=_LINE_32_PLAN,
        )

    message = str(exc.value)
    for column in _LINE_32_ALLOWANCES:
        assert (
            f"person.{column}: every observed donor value equals the engine "
            "default (0.0)"
        ) in message
    assert "--allow-default-donor-column" not in message


def test_allowed_default_donor_columns_pass_and_are_returned() -> None:
    builder = _load_builder_module()

    allowed = builder._require_dense_donor_coverage(
        _line_32_frame(),
        engine=_LineThirtyTwoEngine(),
        donor_channel=None,
        target_families=_LINE_32_PLAN,
        allowed_default_columns=_LINE_32_ALLOWANCES,
    )

    assert allowed == {
        column: {"entity": "person", "engine_default": 0.0, "reason": reason}
        for column, reason in _LINE_32_ALLOWANCES.items()
    }
    # Without allowances a passing gate returns nothing to record.
    assert (
        builder._require_dense_donor_coverage(
            _line_32_frame(
                s_corp_income=[0.0, 10.0], passive_partnership_s_corp_income=[0.0, 5.0]
            ),
            engine=_LineThirtyTwoEngine(),
            donor_channel=None,
            target_families=_LINE_32_PLAN,
        )
        == {}
    )


def test_an_allowance_skips_only_its_own_default_failure() -> None:
    builder = _load_builder_module()
    base = _line_32_frame(employment_income_before_lsr=[0.0, 0.0])

    with pytest.raises(SystemExit) as exc:
        builder._require_dense_donor_coverage(
            base,
            engine=_LineThirtyTwoEngine(),
            donor_channel=None,
            target_families=_LINE_32_PLAN,
            allowed_default_columns=_LINE_32_ALLOWANCES,
        )

    message = str(exc.value)
    assert "person.employment_income_before_lsr: every observed donor value" in message
    assert "person.s_corp_income" not in message


@pytest.mark.parametrize(
    ("base_columns", "plan", "allowances", "expected"),
    [
        pytest.param(
            {},
            {"person": {"health": ("has_esi",)}},
            {"has_esi": "reason"},
            "person.has_esi: transfer-consumed column is absent",
            id="absent",
        ),
        pytest.param(
            {"has_esi": [np.nan, np.nan]},
            {"person": {"health": ("has_esi",)}},
            {"has_esi": "reason"},
            "person.has_esi: transfer-consumed column has no observed donor values",
            id="no-observed-values",
        ),
        pytest.param(
            {"mystery_input": [0.0, 0.0]},
            {"person": {"health": ("mystery_input",)}},
            {"mystery_input": "reason"},
            "--allow-default-donor-column mystery_input: the engine reports no default",
            id="unknown",
        ),
        pytest.param(
            {"alimony_income": [0.0, 0.0]},
            _LINE_32_PLAN,
            {**_LINE_32_ALLOWANCES, "alimony_income": "reason"},
            "--allow-default-donor-column alimony_income: not a transfer-consumed",
            id="not-transfer-consumed",
        ),
        pytest.param(
            {"s_corp_income": [0.0, 25.0]},
            _LINE_32_PLAN,
            _LINE_32_ALLOWANCES,
            "--allow-default-donor-column s_corp_income: the donor has values "
            "other than the engine default",
            id="stale",
        ),
    ],
)
def test_an_allowance_still_refuses_absent_unknown_and_unconsumed_columns(
    base_columns, plan, allowances, expected
) -> None:
    builder = _load_builder_module()
    base = _line_32_frame(**base_columns)

    with pytest.raises(SystemExit) as exc:
        builder._require_dense_donor_coverage(
            base,
            engine=_LineThirtyTwoEngine(),
            donor_channel=None,
            target_families=plan,
            allowed_default_columns=allowances,
        )

    assert expected in str(exc.value)


def test_allow_default_donor_column_arguments_parse_or_refuse() -> None:
    builder = _load_builder_module()
    args = builder._parse_args(
        [
            "--base-h5",
            "d.h5",
            "--out-h5",
            "c.h5",
            "--allow-default-donor-column",
            "s_corp_income=held in partnership_income",
            "--allow-default-donor-column",
            " passive_partnership_s_corp_income = split = unknown ",
        ]
    )
    assert builder._default_donor_column_allowances(
        args.allow_default_donor_column
    ) == {
        "s_corp_income": "held in partnership_income",
        "passive_partnership_s_corp_income": "split = unknown",
    }
    default = builder._parse_args(["--base-h5", "d.h5", "--out-h5", "c.h5"])
    assert default.allow_default_donor_column is None
    assert builder._default_donor_column_allowances(None) == {}
    for values, match in (
        (["s_corp_income"], "must be COLUMN=REASON"),
        (["=reason"], "must be COLUMN=REASON"),
        (["s_corp_income=  "], "must be COLUMN=REASON"),
        (["a=x", "a=y"], "more than once"),
    ):
        with pytest.raises(SystemExit, match=match):
            builder._default_donor_column_allowances(values)


def test_signal_bearing_release_exclusion_is_irrelevant_to_donor_gate(
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = _load_builder_module()
    base = _frame()
    base = base.with_columns("person", alimony_income=[0.0, 100.0])

    builder._require_dense_donor_coverage(
        base,
        engine=_DefaultsEngine(),
        donor_channel=None,
        target_families={
            "person": {
                "benefit_participation": ("takes_up_snap_if_eligible",),
            }
        },
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_dense_donor_coverage_is_checked_on_resolved_puf_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_builder_module()
    base = _frame()
    channel_column = support_channel_column("person")
    for entity in base.entities:
        base = base.with_columns(
            entity,
            **{
                support_channel_column(entity): [
                    "asec",
                    "puf_tax_detail",
                ]
            },
        )
    captured: dict[str, Frame] = {}

    def fake_requirements(frame, target_families):
        captured["frame"] = frame
        return {"person": ("age",)}

    monkeypatch.setattr(
        builder,
        "acs_transfer_donor_requirements",
        fake_requirements,
    )

    builder._require_dense_donor_coverage(
        base,
        engine=_DefaultsEngine(),
        target_families={"person": {"test": ("age",)}},
    )

    selected = captured["frame"]
    assert selected.n("person") == 1
    assert selected.person[channel_column].tolist() == ["puf_tax_detail"]


def test_partial_donor_channel_metadata_fails_before_coverage_gate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_builder_module()
    base = _frame()
    base = base.with_columns(
        "household",
        **{
            support_channel_column("household"): [
                "asec",
                "puf_tax_detail",
            ]
        },
    )
    called = False

    def fake_requirements(frame, target_families):
        nonlocal called
        called = True
        return {"person": ("age",)}

    monkeypatch.setattr(
        builder,
        "acs_transfer_donor_requirements",
        fake_requirements,
    )

    with pytest.raises(SystemExit, match="partial support metadata"):
        builder._require_dense_donor_coverage(
            base,
            engine=_DefaultsEngine(),
            target_families={"person": {"test": ("age",)}},
        )

    assert not called


def test_default_transfer_cannot_report_success_without_benefit_imputation() -> None:
    builder = _load_builder_module()
    result = builder.AcsMultispineResult(
        frame=_frame(),
        provenance={
            "imputed_inputs": [
                {
                    "column": "qualified_dividend_income",
                    "family": "puf_tax_itemization",
                }
            ]
        },
    )

    with pytest.raises(SystemExit) as exc:
        builder._require_benefit_participation_transfer(result)

    assert "no takes_up_* benefit-participation input" in str(exc.value)


def test_default_transfer_must_register_every_planned_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_builder_module()
    result = builder.AcsMultispineResult(
        frame=_frame(),
        provenance={
            "imputed_inputs": [
                {
                    "column": "takes_up_snap_if_eligible",
                    "family": "benefit_participation",
                }
            ]
        },
    )
    monkeypatch.setattr(
        builder,
        "default_acs_transfer_target_families",
        lambda donor: {
            "person": {
                "benefit_participation": ("takes_up_snap_if_eligible",),
                "model_required": ("has_esi",),
            }
        },
    )

    with pytest.raises(SystemExit) as exc:
        builder._require_default_transfer_coverage(result, _frame())

    assert "omitted donor-observed model input" in str(exc.value)
    assert "has_esi" in str(exc.value)


def test_staging_h5_round_trips_base_only_nullable_boolean(tmp_path: Path) -> None:
    pytest.importorskip("tables")  # pandas HDF backend
    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns(
        "person",
        is_snap_abawd_discretionary_exempt=pd.Series([True, np.nan], dtype=object),
    )
    output = tmp_path / "nullable-bool-staging.h5"

    builder._write_dataset(frame, output, period=2024)

    stored = pd.read_hdf(output, key="person")
    assert stored.loc[0, "is_snap_abawd_discretionary_exempt"] is True
    assert pd.isna(stored.loc[1, "is_snap_abawd_discretionary_exempt"])


def test_engine_input_null_audit_includes_float_bool_and_spine_counts() -> None:
    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns(
        "person",
        age=[35.0, np.nan],
        takes_up_snap_if_eligible=pd.Series([True, np.nan], dtype=object),
    )

    class FakeEngine:
        def variables(self):
            return ["age", "takes_up_snap_if_eligible"]

        def variable_metadata(self, name):
            return SimpleNamespace(
                dtype={
                    "age": "float",
                    "takes_up_snap_if_eligible": "bool",
                }[name]
            )

    audit = builder._engine_input_null_audit(frame, FakeEngine())

    assert audit == [
        {
            "entity": "person",
            "column": "age",
            "dtype": "float",
            "missing_rows": 1,
            "rows": 2,
            "missing_rows_by_spine": {"acs_2024_1yr": 1},
        },
        {
            "entity": "person",
            "column": "takes_up_snap_if_eligible",
            "dtype": "bool",
            "missing_rows": 1,
            "rows": 2,
            "missing_rows_by_spine": {"acs_2024_1yr": 1},
        },
    ]


def test_nullable_staging_writer_round_trips_group_quarters_blanks(
    tmp_path: Path,
) -> None:
    pytest.importorskip("tables")  # pandas HDF backend
    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns(
        "person",
        real_estate_taxes=[1_000.0, np.nan],
        pre_subsidy_rent=[1_200.0, np.nan],
    )
    frame = frame.with_columns(
        "household", TYPEHUGQ=[1.0, 3.0], tenure_type=["RENTED", np.nan]
    )
    frame = frame.with_columns("spm_unit", spm_unit_tenure_type=["RENTER", np.nan])
    output = tmp_path / "staging.h5"

    builder._write_dataset(frame, output, period=2024)

    with pd.HDFStore(output, mode="r") as store:
        assert store["person"]["real_estate_taxes"].isna().sum() == 1
        assert store["person"]["pre_subsidy_rent"].isna().sum() == 1
        assert store["household"]["tenure_type"].isna().sum() == 1
        assert store["spm_unit"]["spm_unit_tenure_type"].isna().sum() == 1
        assert store["household"]["household_weight"].tolist() == [40.0, 60.0]
        metadata = json.loads(store["_populace_staging_metadata"].iloc[0])
    assert metadata == {
        "artifact_kind": "nullable_precalibration_staging_h5",
        "entity_hdf_format": "fixed_nullable",
        "household_weight_kind": "calibrated",
    }


def test_staging_export_preflight_enforces_decimal_30gb_limit() -> None:
    builder = _load_builder_module()
    frame = _frame()

    estimate = builder._preflight_staging_export(frame)
    assert estimate < builder.DEFAULT_STAGING_EXPORT_PEAK_LIMIT_BYTES
    with pytest.raises(MemoryError, match="above the 0.00 GB limit"):
        builder._preflight_staging_export(frame, max_peak_bytes=1)


def test_registered_transfer_with_unmodeled_required_rows_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns(
        "person", has_esi=pd.Series([True, np.nan], dtype=object)
    )
    result = builder.AcsMultispineResult(
        frame=frame,
        provenance={
            "imputed_inputs": [
                {
                    "column": "has_esi",
                    "family": "model_required_boolean",
                    "unmodeled_recipient_rows": 1,
                }
            ]
        },
    )
    monkeypatch.setattr(
        builder,
        "default_acs_transfer_target_families",
        lambda donor: {"person": {"model_required_boolean": ("has_esi",)}},
    )

    with pytest.raises(SystemExit, match="left 1 unmodeled row"):
        builder._require_default_transfer_coverage(result, _frame())


def test_group_quarters_rent_gap_is_explicit_structural_pending(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns("person", pre_subsidy_rent=[1_000.0, np.nan])
    frame = frame.with_columns("household", TYPEHUGQ=[np.nan, 3.0])
    result = builder.AcsMultispineResult(
        frame=frame,
        provenance={
            "imputed_inputs": [
                {
                    "column": "pre_subsidy_rent",
                    "family": "housing",
                    "unmodeled_recipient_rows": 1,
                }
            ]
        },
    )
    monkeypatch.setattr(
        builder,
        "default_acs_transfer_target_families",
        lambda donor: {"person": {"housing": ("pre_subsidy_rent",)}},
    )

    coverage = builder._require_default_transfer_coverage(result, _frame())

    assert coverage["structural_pending"] == [
        {
            "column": "pre_subsidy_rent",
            "entity": "person",
            "rows": 1,
            "reason": (
                "ACS group-quarters rows are outside the housing-tenure universe"
            ),
        }
    ]


@pytest.mark.parametrize(
    "missing_rows,observed_rows,modeled_rows",
    [(0, 1, None), (1, 0, None), (0, 2, None), (1, 0, 1), (1, 0, 2)],
)
def test_native_complete_hours_satisfy_coverage_without_a_fabricated_fit(
    missing_rows, observed_rows, modeled_rows
):
    builder = _load_builder_module()
    before = _frame(spines=("asec_puf", "acs_2024_1yr"))
    tables = {entity: before.table(entity).copy() for entity in before.entities}
    column = "weekly_hours_worked_before_lsr"
    tables["person"][column] = [40.0, 0.0]
    if modeled_rows is not None:
        tables["person"].loc[1, "age"] = 12
    frame = Frame(
        tables,
        before.schema,
        {"household": before.weights_for("household")},
    )
    result = builder.AcsMultispineResult(
        frame=frame,
        provenance={
            "imputed_inputs": [],
            "native_inputs": {
                column: {
                    "entity": "person",
                    "provenance": "acs_2024_1yr_native",
                    "source_columns": ["WKHP", "AGEP", "WKL", "FWKHP"],
                    "missing_rows": missing_rows,
                    "observed_rows": observed_rows,
                }
            },
        },
    )
    if modeled_rows is not None:
        result.provenance["hours_modeled_completion"] = {
            "policy": builder.ACS_UNDER15_ZERO_POLICY,
            "version": 1,
            "provenance": "modeled_assumption",
            "column": column,
            "modeled_rows": modeled_rows,
        }
    plan = {"person": {"source_operator_hours_worked": (column,)}}
    if missing_rows != (modeled_rows or 0) or observed_rows + (modeled_rows or 0) != 1:
        with pytest.raises(SystemExit):
            builder._require_default_transfer_coverage(
                result, before, target_families=plan
            )
    else:
        coverage = builder._require_default_transfer_coverage(
            result, before, target_families=plan
        )
        assert coverage["native_registered_inputs"] == [column]
        assert coverage["registered_inputs"] == []
        if modeled_rows is not None:
            assert coverage["modeled_hours_rows"] == modeled_rows


_ACS_ITEMS = ["DDRS", "DEAR", "DEYE", "DOUT", "DPHY", "DREM"]


@pytest.mark.parametrize(
    "column, receipt_overrides, covered",
    [
        ("is_disabled", {}, True),
        ("is_blind", {}, True),
        ("is_disabled", {"missing_rows": 1}, False),
        ("is_disabled", {"provenance": "acs_transfer"}, False),
        ("is_disabled", {"source_columns": ["DEYE", "SSIP", "AGEP"]}, False),
        ("is_blind", {"entity": "household"}, False),
        ("is_blind", {"observed_rows": 2}, False),
    ],
    ids=[
        "disabled-native",
        "blind-native",
        "partial",
        "not-native",
        "missing-items",
        "wrong-entity",
        "wrong-coverage",
    ],
)
def test_native_complete_disability_satisfies_coverage_without_a_fit(
    column, receipt_overrides, covered
):
    """microcosm#1021: the local lane maps is_disabled/is_blind natively on
    every ACS row, so the null-only transfer never fits them."""

    builder = _load_builder_module()
    before = _frame(spines=("asec_puf", "acs_2024_1yr"))
    tables = {entity: before.table(entity).copy() for entity in before.entities}
    tables["person"][column] = [False, True]
    frame = Frame(
        tables,
        before.schema,
        {"household": before.weights_for("household")},
    )
    receipt = {
        "entity": "person",
        "provenance": "acs_2024_1yr_native",
        "source_columns": (
            [*_ACS_ITEMS, "SSIP", "AGEP"]
            if column == "is_disabled"
            else ["DEYE", "AGEP"]
        ),
        "missing_rows": 0,
        "observed_rows": 1,
        **receipt_overrides,
    }
    result = builder.AcsMultispineResult(
        frame=frame,
        provenance={"imputed_inputs": [], "native_inputs": {column: receipt}},
    )
    plan = {"person": {"model_required_boolean": (column,)}}
    if not covered:
        with pytest.raises(SystemExit, match=column):
            builder._require_default_transfer_coverage(
                result, before, target_families=plan
            )
        return
    coverage = builder._require_default_transfer_coverage(
        result, before, target_families=plan
    )
    assert coverage["native_registered_inputs"] == [column]
    assert coverage["registered_inputs"] == []


def test_native_disability_and_hours_share_the_coverage_exception() -> None:
    builder = _load_builder_module()
    before = _frame(spines=("asec_puf", "acs_2024_1yr"))
    tables = {entity: before.table(entity).copy() for entity in before.entities}
    tables["person"]["is_disabled"] = [False, True]
    tables["person"]["weekly_hours_worked_before_lsr"] = [40.0, 0.0]
    frame = Frame(tables, before.schema, {"household": before.weights_for("household")})
    native = {
        "entity": "person",
        "provenance": "acs_2024_1yr_native",
        "missing_rows": 0,
        "observed_rows": 1,
    }
    result = builder.AcsMultispineResult(
        frame=frame,
        provenance={
            "imputed_inputs": [],
            "native_inputs": {
                "is_disabled": {
                    **native,
                    "source_columns": [*_ACS_ITEMS, "SSIP", "AGEP"],
                },
                "weekly_hours_worked_before_lsr": {
                    **native,
                    "source_columns": ["WKHP", "AGEP", "WKL"],
                },
            },
        },
    )
    plan = {
        "person": {
            "model_required_boolean": ("is_disabled",),
            "source_operator_hours_worked": ("weekly_hours_worked_before_lsr",),
        }
    }
    coverage = builder._require_default_transfer_coverage(
        result, before, target_families=plan
    )
    assert coverage["native_registered_inputs"] == [
        "is_disabled",
        "weekly_hours_worked_before_lsr",
    ]


def test_reviewed_limitations_close_gq_and_sub_puma_gaps() -> None:
    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns("household", TYPEHUGQ=[np.nan, 3.0])
    result = builder.AcsMultispineResult(
        frame=frame,
        provenance={
            "geography_ladder": {
                "applied": True,
                "seed": 29,
                "layer_vintages": {
                    "puma": "2020_puma",
                    "congressional_district": "119th_congress",
                    "county": "2020_census",
                    "tract": "2020_census",
                },
                "unresolved_sub_puma_inputs": ["block_geoid", "tract_geoid"],
            }
        },
    )
    transfer_coverage = {
        "structural_pending": [
            {
                "column": "pre_subsidy_rent",
                "entity": "person",
                "rows": 1,
                "reason": (
                    "ACS group-quarters rows are outside the housing-tenure universe"
                ),
            }
        ]
    }
    input_null_audit = [
        {
            "entity": "person",
            "column": "pre_subsidy_rent",
            "missing_rows_by_spine": {"acs_2024_1yr": 1},
        },
        {
            "entity": "person",
            "column": "employment_income_before_lsr",
            "missing_rows_by_spine": {"acs_2024_1yr": 1},
        },
    ]

    limitations = builder._reviewed_limitations(
        result,
        transfer_coverage=transfer_coverage,
        input_null_audit=input_null_audit,
    )

    gq, native, geography = limitations
    assert gq["status"] == "reviewed_structural_absence"
    assert gq["affected_rows"] == {"household": 1, "person": 1, "spm_unit": 1}
    assert gq["engine_input_nulls"] == [input_null_audit[0]]
    assert gq["transfer_evidence"] == transfer_coverage["structural_pending"]
    assert native["engine_input_nulls_excluding_group_quarters_housing"] == [
        input_null_audit[1]
    ]
    assert geography["status"] == "reviewed_probabilistic_assignment"
    assert geography["unavailable_exact_geography"] == [
        "block_geoid",
        "tract_geoid",
    ]
    assert geography["assignment_seed"] == 29
    assert all(item["calibration_blocker"] is False for item in limitations)


@pytest.mark.parametrize(
    ("declares_universe", "drop"),
    [(False, True), (True, False)],
)
def test_group_quarters_children_drop_exactly_while_the_engine_does_not_scope(
    declares_universe, drop
) -> None:
    """d1484's flip condition, in code: the staging drops them under an engine
    that measures every SPM unit, and keeps them under one that scopes SPM by
    measurement universe."""

    builder = _load_builder_module()
    variables = {"age", "spm_unit_spm_threshold"}
    if declares_universe:
        variables.add("spm_unit_spm_universe_status")

    assert builder._drop_acs_group_quarters_children(variables) is drop


def test_the_drop_is_disclosed_as_a_reviewed_interim_limitation() -> None:
    builder = _load_builder_module()
    receipt = {
        "rule": "TYPEHUGQ in {2, 3} AND age < 15",
        "authority": "Census SEHSD-WP2020-09 pp. 6-7",
        "decision": "microcosm#1263 (d1484)",
        "status": "interim",
        "flip_condition": "keep them once the engine scopes",
        "group_quarters_households": 183_206,
        "households_dropped": 1_946,
        "persons_dropped": 1_946,
        "household_weight_share_dropped": 0.00005,
        "household_weight_dropped": 123.0,
    }

    limitation = builder._group_quarters_children_limitation(receipt)

    assert limitation["id"] == "acs_group_quarters_children_outside_spm_universe"
    assert limitation["status"] == "reviewed_interim_exclusion"
    assert limitation["affected_spine"] == "acs_2024_1yr"
    assert limitation["decision"] == "microcosm#1263 (d1484)"
    assert limitation["flip_condition"] == receipt["flip_condition"]
    assert limitation["counts"] == {
        "group_quarters_households": 183_206,
        "households_dropped": 1_946,
        "persons_dropped": 1_946,
        "household_weight_share_dropped": 0.00005,
    }
    assert "fiscal total" in limitation["treatment"]
    assert limitation["calibration_blocker"] is False
    json.dumps(limitation, allow_nan=False)


def test_donor_release_identity_verifies_sha_and_pins_provenance(
    tmp_path: Path,
) -> None:
    module = _load_builder_module()
    sha = "a" * 64
    manifest = tmp_path / "release_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset_role": "national_default",
                "is_default": True,
                "build": {"build_id": "populace-us-2024-buildo-sparse-x"},
                "artifacts": {
                    "populace_us_2024": {
                        "kind": "microdata",
                        "path": "populace_us_2024.h5",
                        "repo_id": "policyengine/populace-us",
                        "revision": "populace-us-2024-buildo-sparse-x",
                        "sha256": sha,
                    },
                    "calibration_diagnostics": {
                        "kind": "diagnostics",
                        "path": "calibration_diagnostics.json",
                        "sha256": "b" * 64,
                    },
                },
            }
        )
    )

    identity = module._donor_release_identity(manifest, sha)

    # A donor that keeps only its tag is named by its ID and revision.
    assert identity == {
        "manifest_path": str(manifest.resolve()),
        "artifact": "populace_us_2024",
        "release_id": "populace-us-2024-buildo-sparse-x",
        "revision": "populace-us-2024-buildo-sparse-x",
        "repo_id": "policyengine/populace-us",
        "sha256": sha,
        "dataset_role": "national_default",
        "is_default": True,
    }
    assert referenced_build(identity) == ReferencedBuild(
        repo_id="policyengine/populace-us",
        revision="populace-us-2024-buildo-sparse-x",
        folder="releases/populace-us-2024-buildo-sparse-x",
    )
    assert module._donor_release_identity(None, sha) is None


@pytest.mark.parametrize(
    ("release", "build"),
    [
        (US_NATIONAL_RELEASE_ID, "populace-us-2024-20261121T010000Z-d596fcb60"),
        (
            US_EVIDENCE_RELEASE_ID,
            "populace-us-2024-evidence-20261121T010000Z-d596fcb60",
        ),
    ],
    ids=["certified", "evidence"],
)
def test_a_certified_national_build_is_a_donor_staging_can_name(
    tmp_path: Path, release: str, build: str
) -> None:
    """Certification writes the national build's manifests in the tagged
    shape and rewrites them into its tier's build folder (microcosm#1570,
    #1585 item 11). The rewritten release manifest is one staging accepts as
    --donor-release-manifest, and the reference it records is one the
    local-area release contract accepts, at either tier."""

    module = _load_builder_module()
    sha = "a" * 64
    dataset = US_RELEASE_DATASET_FILES[release]
    release_dir = tmp_path / "releases" / release
    release_dir.mkdir(parents=True)

    def entry(path: str, digest: str, kind: str) -> dict[str, str]:
        # The national release tool's _artifact_entry.
        return {
            "kind": kind,
            "path": path,
            "repo_id": "policyengine/populace-us",
            "revision": build,
            "sha256": digest,
        }

    (release_dir / "release_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "dataset_role": "national_default",
                "is_default": False,
                "build": {"build_id": build, "built_at": "2026-11-21T01:00:00Z"},
                "artifacts": {
                    Path(dataset).stem: entry(dataset, sha, "microdata"),
                    "calibration": entry("calibration.npz", "b" * 64, "calibration"),
                    "us_source_coverage": entry(
                        "us_source_coverage.json", "c" * 64, "diagnostics"
                    ),
                },
            }
        )
    )
    rewrite_release_dir(release_dir, build=build)

    identity = module._donor_release_identity(
        release_dir / "release_manifest.json", sha
    )

    assert identity["release"] == release
    assert identity["build"] == build
    assert identity["artifact"] == Path(dataset).stem
    assert "revision" not in identity
    assert referenced_build(identity) == ReferencedBuild(
        repo_id="policyengine/populace-us",
        revision="main",
        folder=f"releases/{release}/{build}",
    )
    failures: list[str] = []
    _check_local_area_donor_reference(identity, failures)
    assert failures == []


def _build_folder_donor_manifest(sha: str) -> dict:
    """A donor's release manifest in the build-folder layout."""
    return {
        "schema_version": 1,
        "release": "microcosm-us-2024-receipt-donor",
        "build": "populace-us-2024-spm-receipts-20261201",
        "built_at": "2026-12-01T00:00:00+00:00",
        "dataset_role": "national_default",
        "is_default": False,
        "artifacts": {
            "microcosm_us_2024_receipt_qualified": {
                "kind": "microdata",
                "path": "microcosm_us_2024_receipt_qualified.h5",
                "repo_id": "policyengine/populace-us",
                "sha256": sha,
                "role": "dataset",
            },
            "calibration_diagnostics": {
                "kind": "diagnostics",
                "path": "calibration_diagnostics.json",
                "repo_id": "policyengine/populace-us",
                "sha256": "b" * 64,
                "role": "calibration_diagnostics",
            },
        },
    }


def test_donor_release_identity_names_a_build_folder_donor_by_release_and_build(
    tmp_path: Path,
) -> None:
    """A donor published into a build folder has no tag: staging names it by
    its release and build, read at main from its folder (microcosm#1570)."""
    module = _load_builder_module()
    sha = "a" * 64
    manifest = tmp_path / "release_manifest.json"
    manifest.write_text(json.dumps(_build_folder_donor_manifest(sha)))

    identity = module._donor_release_identity(manifest, sha)

    assert identity == {
        "manifest_path": str(manifest.resolve()),
        "artifact": "microcosm_us_2024_receipt_qualified",
        "repo_id": "policyengine/populace-us",
        "release": "microcosm-us-2024-receipt-donor",
        "build": "populace-us-2024-spm-receipts-20261201",
        "sha256": sha,
        "dataset_role": "national_default",
        "is_default": False,
    }
    assert referenced_build(identity) == ReferencedBuild(
        repo_id="policyengine/populace-us",
        revision="main",
        folder=(
            "releases/microcosm-us-2024-receipt-donor/"
            "populace-us-2024-spm-receipts-20261201"
        ),
    )


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (
            lambda manifest: manifest["artifacts"][
                "microcosm_us_2024_receipt_qualified"
            ].update(revision="populace-us-2024-spm-receipts-20261201"),
            "pins revision",
        ),
        (
            lambda manifest: manifest.update(release=""),
            "names its release and its build",
        ),
        (
            lambda manifest: manifest.pop("release"),
            "names its release and its build",
        ),
        (
            lambda manifest: manifest.update(
                build={"build_id": "populace-us-2024-spm-receipts-20261201"}
            ),
            "names its release and its build",
        ),
    ],
    ids=["revision", "empty-release", "no-release", "build-object"],
)
def test_donor_release_identity_refuses_a_manifest_in_neither_layout(
    tmp_path: Path, edit, message: str
) -> None:
    """A manifest that names a release or build as strings but is not fully in
    the build-folder layout says nowhere the donor can be read from."""
    module = _load_builder_module()
    sha = "a" * 64
    donor = _build_folder_donor_manifest(sha)
    edit(donor)
    manifest = tmp_path / "release_manifest.json"
    manifest.write_text(json.dumps(donor))

    with pytest.raises(SystemExit, match=message):
        module._donor_release_identity(manifest, sha)


def test_donor_release_identity_rejects_sha_mismatch(tmp_path: Path) -> None:
    module = _load_builder_module()
    manifest = tmp_path / "release_manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "artifacts": {
                    "populace_us_2024": {
                        "kind": "microdata",
                        "sha256": "a" * 64,
                    }
                }
            }
        )
    )

    with pytest.raises(SystemExit, match="does not match its release manifest"):
        module._donor_release_identity(manifest, "c" * 64)


def test_donor_release_identity_requires_one_microdata_artifact(
    tmp_path: Path,
) -> None:
    module = _load_builder_module()
    manifest = tmp_path / "release_manifest.json"
    manifest.write_text(json.dumps({"artifacts": {}}))

    with pytest.raises(SystemExit, match="exactly one microdata artifact"):
        module._donor_release_identity(manifest, "a" * 64)


@pytest.mark.parametrize(
    "column",
    [
        "detailed_occupation_recode",
        "detailed_industry_recode",
        "major_industry_recode",
        "worked_last_year",
    ],
)
def test_donor_without_work_experience_fails_before_fetch(
    monkeypatch: pytest.MonkeyPatch,
    column: str,
) -> None:
    builder = _load_builder_module()
    donor = _frame()
    donor = donor.replace_tables(person=donor.person.drop(columns=[column]))
    monkeypatch.setattr(
        builder.acs_sources, "load_acs_source_manifest", lambda path: _manifest()
    )
    monkeypatch.setattr(builder, "_load_base_frame", lambda path: donor)
    monkeypatch.setattr(builder, "_sha256", lambda path: "0" * 64)
    # microcosm#1020/#1022: this donor carries no immigration columns, ASEC
    # observation role or SSI disability criteria; this test checks the
    # work-experience preflight only.
    monkeypatch.setattr(builder, "_require_immigration_donor", lambda *_a, **_k: None)
    monkeypatch.setattr(builder, "_require_income_donor", lambda *_a: None)
    monkeypatch.setattr(builder, "_require_snap_asset_donor", lambda *_a: None)
    monkeypatch.setattr(builder, "_require_ssi_disability_donor", lambda *_a: None)

    def must_not_fetch(*_args, **_kwargs):
        pytest.fail("source fetch must not run for an incomplete work-experience donor")

    monkeypatch.setattr(builder.acs_sources, "fetch_acs_pums_sources", must_not_fetch)

    with pytest.raises(SystemExit, match=f"lacks canonical work-experience.*{column}"):
        builder.main(["--base-h5", "donor.h5", "--out-h5", "combined.h5"])


@pytest.mark.parametrize(
    "column",
    [
        "detailed_occupation_recode",
        "detailed_industry_recode",
        "major_industry_recode",
        "worked_last_year",
    ],
)
@pytest.mark.parametrize("invalid", [None, np.inf, "invalid"])
def test_donor_work_experience_rejects_null_or_nonfinite_values(
    column, invalid
) -> None:
    builder = _load_builder_module()
    donor = _frame()
    donor = donor.with_columns(
        "person",
        **{column: pd.Series([donor.person[column].iloc[0], invalid], dtype=object)},
    )

    with pytest.raises(SystemExit, match=f"missing or nonfinite.*{column}"):
        builder._require_donor_work_experience(donor)


def test_complete_donor_work_experience_passes_without_changing_rows() -> None:
    builder = _load_builder_module()
    donor = _frame()
    before = donor.person.copy(deep=True)

    builder._require_donor_work_experience(donor)

    pd.testing.assert_frame_equal(donor.person, before)


def test_donor_without_the_spm_role_fails_before_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        builder.acs_sources, "load_acs_source_manifest", lambda path: _manifest()
    )
    monkeypatch.setattr(
        builder, "_load_base_frame", lambda path: _frame(spm_role=False)
    )
    monkeypatch.setattr(builder, "_sha256", lambda path: "0" * 64)

    def must_not_fetch(*_args, **_kwargs):
        raise AssertionError("source fetch must not run for a role-free donor")

    monkeypatch.setattr(builder.acs_sources, "fetch_acs_pums_sources", must_not_fetch)

    with pytest.raises(SystemExit, match=f"carries no {NATIVE_SPM_ROLE}"):
        builder.main(["--base-h5", "donor.h5", "--out-h5", "combined.h5"])


@pytest.mark.parametrize(
    "values,match",
    [
        (pd.Series([True, None], dtype=object), "null on 1 person row"),
        (pd.Series([1, 0]), "must be Boolean"),
    ],
)
def test_donor_spm_role_must_be_complete_and_boolean(values, match) -> None:
    builder = _load_builder_module()
    donor = _frame()
    donor = donor.with_columns("person", **{NATIVE_SPM_ROLE: values})

    with pytest.raises(SystemExit, match=match):
        builder._require_donor_spm_independence_role(donor)


def _pooled_result(builder, *, role, receipt):
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    if role is None:
        frame = frame.replace_tables(
            person=frame.person.drop(columns=[NATIVE_SPM_ROLE])
        )
    else:
        frame = frame.with_columns("person", **{NATIVE_SPM_ROLE: role})
    provenance = {} if receipt is None else {"spm_independence_role": receipt}
    return builder.AcsMultispineResult(frame=frame, provenance=provenance)


def test_pooled_spm_role_passes_when_complete_boolean_and_receipted() -> None:
    builder = _load_builder_module()
    receipt = _spm_role_receipt(persons=1)

    result = _pooled_result(builder, role=np.asarray([True, False]), receipt=receipt)

    assert builder._require_pooled_spm_independence_role(result) is receipt


@pytest.mark.parametrize(
    "role,receipt,match",
    [
        (np.asarray([True, False]), None, "derived no SPM independence role"),
        (None, _spm_role_receipt(persons=1), "lost is_spm_independent_minor_role"),
        (
            pd.Series([True, None], dtype=object),
            _spm_role_receipt(persons=1),
            r"null on 1 person row\(s\) \(by spine \{'acs_2024_1yr': 1\}\)",
        ),
        (pd.Series([1, 0]), _spm_role_receipt(persons=1), "must be Boolean"),
        (
            np.asarray([True, False]),
            _spm_role_receipt(persons=2),
            "receipt covers 2 person",
        ),
    ],
)
def test_pooled_spm_role_refuses_an_incomplete_or_unreceipted_role(
    role, receipt, match
) -> None:
    builder = _load_builder_module()

    with pytest.raises(SystemExit, match=match):
        builder._require_pooled_spm_independence_role(
            _pooled_result(builder, role=role, receipt=receipt)
        )


def test_engine_input_null_audit_refuses_a_declared_source_input() -> None:
    """A null source role never enters the register, even via a stub engine."""

    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns(
        "person", **{NATIVE_SPM_ROLE: pd.Series([True, None], dtype=object)}
    )

    class FakeEngine:  # declares no source inputs of its own
        def variables(self):
            return ["age", NATIVE_SPM_ROLE]

        def variable_metadata(self, name):
            return SimpleNamespace(
                dtype={"age": "float", NATIVE_SPM_ROLE: "bool"}[name]
            )

    with pytest.raises(SystemExit) as exc:
        builder._engine_input_null_audit(frame, FakeEngine())

    assert f"person.{NATIVE_SPM_ROLE} (1 null rows" in str(exc.value)
    assert "{'acs_2024_1yr': 1}" in str(exc.value)
    assert "does not permit synthesizing a default" in str(exc.value)


def test_engine_input_null_audit_honors_the_engine_declaration() -> None:
    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns("person", future_source_input=[1.0, np.nan])

    class FakeEngine:
        def variables(self):
            return ["future_source_input", NATIVE_SPM_ROLE]

        def variable_metadata(self, name):
            return SimpleNamespace(dtype="float")

        def _dataset_source_inputs(self):
            return frozenset({NATIVE_SPM_ROLE, "future_source_input"})

    with pytest.raises(SystemExit, match="person.future_source_input"):
        builder._engine_input_null_audit(frame, FakeEngine())


def test_reviewed_limitations_document_the_acs_spm_role() -> None:
    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns("household", TYPEHUGQ=[np.nan, 1.0])
    receipt = {
        **_spm_role_receipt(persons=1),
        "group_quarters_units_without_classified_adult": 0,
        "housing_units_classified_only_by_role": 1,
    }
    result = builder.AcsMultispineResult(
        frame=frame,
        provenance={
            "geography_ladder": {"applied": True, "seed": 3},
            "spm_independence_role": receipt,
        },
    )

    limitation = builder._reviewed_limitations(
        result, transfer_coverage={}, input_null_audit=[]
    )[-1]

    assert limitation["id"] == "acs_spm_independence_role_household_partition"
    assert limitation["status"] == "reviewed_source_derivation"
    assert limitation["affected_columns"] == {"person": [NATIVE_SPM_ROLE]}
    assert limitation["rule"] == receipt["rule"]
    assert limitation["counts"]["housing_units_classified_only_by_role"] == 1
    assert limitation["validation"] == "experiments/acs-spm-role-asec-validation.md"
    assert limitation["calibration_blocker"] is False
    assert "split_validation" not in limitation


def test_reviewed_limitations_document_the_acs_spm_role_on_the_split() -> None:
    """microcosm#1061: a role derived on the split partition says so, with the
    split-off units and the 15-to-17-year-olds who head them."""

    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns("household", TYPEHUGQ=[np.nan, 1.0])
    receipt = {
        **_spm_role_receipt(persons=1),
        "partition": "household, with each split-off person alone",
        "split_off_spm_units": 4,
        "split_off_persons_aged_15_to_17": 1,
    }
    result = builder.AcsMultispineResult(
        frame=frame,
        provenance={
            "geography_ladder": {"applied": True, "seed": 3},
            "spm_independence_role": receipt,
        },
    )

    limitation = builder._reviewed_limitations(
        result, transfer_coverage={}, input_null_audit=[]
    )[-1]

    assert limitation["id"] == "acs_spm_independence_role_split_partition"
    assert limitation["partition"] == receipt["partition"]
    assert limitation["counts"]["split_off_spm_units"] == 4
    assert limitation["counts"]["split_off_persons_aged_15_to_17"] == 1
    assert "independent minor" in limitation["treatment"]
    assert "microcosm#1023" in limitation["reason"]
    assert limitation["split_validation"] == (
        "experiments/acs-spm-role-split-heads-receipt.json"
    )
    assert limitation["calibration_blocker"] is False


def test_reviewed_limitations_discloses_withheld_native_inputs() -> None:
    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns("household", TYPEHUGQ=[np.nan, 1.0])
    result = builder.AcsMultispineResult(
        frame=frame,
        provenance={
            "geography_ladder": {
                "applied": True,
                "seed": 0,
                "layer_vintages": {},
            },
            "withheld_native_inputs": {
                "is_unmarried_partner_of_household_head": (
                    "the base carries no such column"
                )
            },
        },
    )
    limitations = builder._reviewed_limitations(
        result,
        transfer_coverage={"structural_pending": []},
        input_null_audit=[],
    )
    by_id = {entry["id"]: entry for entry in limitations}
    withheld = by_id["acs_unmarried_partner_flag_withheld"]
    assert withheld["withheld_native_inputs"] == {
        "is_unmarried_partner_of_household_head": "the base carries no such column"
    }
    assert "spm_unit_head_spouse_earned_cap" in withheld["reason"]
    assert withheld["calibration_blocker"] is False


def test_staging_h5_round_trips_a_complete_boolean_spm_role(tmp_path: Path) -> None:
    pytest.importorskip("tables")  # pandas HDF backend
    builder = _load_builder_module()
    frame = _frame(spines=("asec_puf", "acs_2024_1yr"))
    frame = frame.with_columns("person", **{NATIVE_SPM_ROLE: np.asarray([True, False])})
    output = tmp_path / "role-staging.h5"

    builder._write_dataset(frame, output, period=2024)

    stored = pd.read_hdf(output, key="person")[NATIVE_SPM_ROLE]
    assert stored.dtype == np.dtype(bool)
    assert stored.tolist() == [True, False]


# ---------------------------------------------------------------------------
# Frames are built without copying every table (2.2 · 5).

#: Digests measured before the base H5 load stopped copying its tables:
#: ``frame_contents_sha256`` of the loaded frame, and ``h5_datasets_sha256``
#: of the staging H5 written from it. microcosm#1924 writes the staging H5 in
#: row ranges, in a layout that stores each column once, which moves the
#: second digest; main's code with the copying load gives the same value.
_LOADED_BASE_FRAME_SHA256 = (
    "c3dcb8157f663722553c275cbdff58ddd3bb66b3d53e4a20be8e261532af78d1"
)
_REWRITTEN_BASE_H5_SHA256 = (
    "540b84fe23c91a58aa93dd76f444538800feed3ea4e4fc951c7ad8d82a13b81a"
)


def _base_h5(builder, path: Path) -> Path:
    builder._write_dataset(
        _frame(spines=("asec_puf", "acs_2024_1yr")), path, period=2024
    )
    return path


def test_the_base_h5_loads_without_copying_its_tables(tmp_path, monkeypatch) -> None:
    pytest.importorskip("tables")  # pandas HDF backend
    builder = _load_builder_module()
    path = _base_h5(builder, tmp_path / "base.h5")
    calls = frame_constructor_calls(monkeypatch)

    builder._load_base_frame(path)

    assert calls == []


def test_the_loaded_base_frame_and_its_rewrite_are_unchanged(tmp_path) -> None:
    pytest.importorskip("tables")  # pandas HDF backend
    builder = _load_builder_module()
    loaded = builder._load_base_frame(_base_h5(builder, tmp_path / "base.h5"))
    rewritten = tmp_path / "rewritten.h5"
    builder._write_dataset(loaded, rewritten, period=2024)

    assert {
        "loaded": frame_contents_sha256(loaded),
        "rewritten": h5_datasets_sha256(rewritten),
    } == {"loaded": _LOADED_BASE_FRAME_SHA256, "rewritten": _REWRITTEN_BASE_H5_SHA256}


# ---------------------------------------------------------------------------
# The staging tables are held once, from the join to the export (3.1 · 3).

#: ``frame_contents_sha256`` of the pooled staging fixture and of the frame
#: its steps leave, and ``h5_datasets_sha256`` of the staging file written
#: from that frame, measured before the join built its tables one column at
#: a time and the steps stopped selecting whole rows. microcosm#2180 changes
#: the values the shared QRF imputes, which moves the last two through the
#: voluntary filing step; main's code, which copies whole rows, gives the
#: same values. microcosm#767 adds donor birth-country evidence (``PENATVTY``)
#: and humanitarian immigration reconciliation to the staging fixture and
#: immigration step, moving all three digests. Cards that follow the status move
#: all three again: the fixture's donor holds them and the immigration step
#: writes them. Without both, the digests before come back.
_POOLED_STAGING_FRAME_SHA256 = (
    "8974910c35c0f8846e6b35aac962ee07b4c67a53d8ebe04da13e5671329ab7be"
)
_STAGED_FRAME_SHA256 = (
    "c0f03516c21ac046e3edfc671e2e38858b12622c436cbf0c7515fc1068f14df4"
)
_STAGING_FILE_SHA256 = (
    "2b3c06f59521dd8c1ee12b5df908ab85f66d69cef3532b59f3f1db9cebe1cfc1"
)

#: A step may hold at most this share of the bytes of columns it never reads.
_UNREAD_COLUMN_SHARE_LIMIT = 0.1


def test_the_pooled_staging_frame_is_unchanged() -> None:
    assert frame_contents_sha256(pooled_staging_frame()) == (
        _POOLED_STAGING_FRAME_SHA256
    )


def test_the_staged_frame_and_its_staging_file_are_unchanged(tmp_path) -> None:
    pytest.importorskip("tables")  # pandas HDF backend
    builder = _load_builder_module()
    staged = run_staging_steps(pooled_staging_frame())
    path = tmp_path / "staging.h5"
    builder._write_dataset(staged, path, period=PERIOD)

    assert {
        "staged": frame_contents_sha256(staged),
        "file": h5_datasets_sha256(path),
    } == {"staged": _STAGED_FRAME_SHA256, "file": _STAGING_FILE_SHA256}


@pytest.fixture(scope="module")
def staging_step_peak_rises() -> dict[str, object]:
    """How much more memory each staging step holds when the person and
    tax-unit tables carry 200 number columns no step reads.

    Each step runs once untraced, so that its first-call imports and caches
    don't count, then traced on the pooled fixture without and with the
    unused columns. Each variant's steps run on the frame its own earlier
    steps left.
    """

    plain = pooled_staging_frame()
    wide, added_bytes = with_unused_number_columns(plain, 200, ("person", "tax_unit"))
    frames = {"plain": plain, "wide": wide}
    rises: dict[str, int] = {}
    with stub_ssi_disability_model():
        for step in staging_steps():
            step.run(frames["plain"])
            peaks: dict[str, int] = {}
            for variant in ("plain", "wide"):
                peaks[variant], result = traced_peak_bytes(step.run, frames[variant])
                if result is not None:
                    frames[variant] = result
            rises[step.name] = peaks["wide"] - peaks["plain"]
    return {"added_bytes": added_bytes, "rises": rises}


@pytest.mark.parametrize("step_name", [step.name for step in staging_steps()])
def test_a_staging_step_holds_no_copy_of_columns_it_does_not_read(
    step_name: str, staging_step_peak_rises: dict[str, object]
) -> None:
    """A step that copied whole rows of the pooled person or tax-unit table
    would also copy the unused columns, and its peak would rise by up to
    their size; a step that selects only the columns it reads holds about
    the same memory either way."""

    added_bytes = staging_step_peak_rises["added_bytes"]
    rise = staging_step_peak_rises["rises"][step_name]

    assert rise < _UNREAD_COLUMN_SHARE_LIMIT * added_bytes, (
        f"{step_name}: peak rose by {rise} bytes with {added_bytes} bytes of "
        "unread columns."
    )


def test_family_links_staging_flag_and_summary() -> None:
    builder = _load_builder_module()
    args = ["--base-h5", "dense.h5", "--out-h5", "combined.h5"]
    default = builder._parse_args(args)
    enabled = builder._parse_args([*args, "--acs-family-links"])
    result = builder.AcsMultispineResult(frame=_frame())
    assert builder._family_links_summary(default, result) == {"enabled": False}
    counts = {"couple": {"records": 1, "weighted": 10}}
    linked = builder.AcsMultispineResult(
        frame=result.frame, provenance={"loader": {"family_links": counts}}
    )
    assert builder._family_links_summary(enabled, linked) == {"enabled": True, **counts}


@pytest.mark.parametrize("student", [False, True])
@pytest.mark.parametrize("children", [False, True])
@pytest.mark.parametrize("links", [False, True])
def test_main_forwards_family_switches(tmp_path, monkeypatch, student, children, links):
    from unittest.mock import Mock

    builder = _load_builder_module()
    for name in (
        "_engine_versions",
        "_sha256",
        "_require_immigration_donor",
        "_require_income_donor",
        "_require_snap_asset_donor",
        "_require_ssi_disability_donor",
        "_require_donor_work_experience",
        "_require_dense_donor_coverage_by_call",
        "_qualify_esi_premium_donor",
        "load_us_puma_ladder",
        "_drop_acs_group_quarters_children",
    ):
        monkeypatch.setattr(builder, name, Mock(return_value=None))
    monkeypatch.setattr(builder, "_load_base_frame", Mock(return_value=_frame()))
    for name in ("_load_ssi_disability_donor", "_load_voluntary_filing_donor"):
        monkeypatch.setattr(builder, name, Mock(return_value=(None, {})))
    monkeypatch.setattr(builder, "_load_obbba_input_donors", Mock(return_value={}))
    monkeypatch.setattr(builder.acs_sources, "fetch_acs_pums_sources", Mock())

    class ReachedBuilderError(Exception):
        pass

    build = Mock(side_effect=ReachedBuilderError)
    monkeypatch.setattr(builder, "build_optional_acs_multispine", build)
    argv = ["--base-h5", "dense.h5", "--out-h5", str(tmp_path / "combined.h5")]
    switches = {
        "student_rule": ("--acs-student-rule", student),
        "own_children_from_relationship": ("--acs-own-children", children),
        "family_links": ("--acs-family-links", links),
    }
    argv.extend(flag for flag, enabled in switches.values() if enabled)
    with pytest.raises(ReachedBuilderError):
        builder.main(argv)
    build.assert_called_once()
    for key, (_, enabled) in switches.items():
        if enabled:
            assert build.call_args.kwargs[key] is True
        else:
            assert key not in build.call_args.kwargs

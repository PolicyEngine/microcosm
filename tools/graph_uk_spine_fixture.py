#!/usr/bin/env python3
"""Regenerate the hermetic charter-H2 UK spine parity fixture.

The oracle is the legacy :class:`microcosm.build.plan.StagePlan` over every
stage of the packaged UK spine (``UK_FIXTURE_STAGE_COUNT``), each the current
production transform class. The stages up to ``frs_annual_income_spells`` run
on the survey households; ``geographic_expand`` then gives every household K
geographic clones (K is ``geographic_clones`` in the fixture's config, one
here), ``geographic_identity`` keys each clone, and every later stage runs on
the clones (microcosm#931). The area stages draw each clone's area on three
toy conditioned atomic-area supports: test support's invented table
(``uk_conditioned_support_fixtures``), encoded through the canonical support
adapter and written as fixture inputs, one per system, as
``toy_<source id>.npz`` under the ids sources.yaml declares the conditioned
supports by (``graph_kernels.FIXTURE_SUPPORT_INPUTS``); the oracle and the
graph's registry read their bytes back as they read the donor tables. Private source
files are replaced only through their supported parsed-input seams.  The
bundle's ``fixture.json`` is deliberately data-only so the graph's unbound UK
registry can reconstruct the same transforms; no recorded stage deltas are
written or replayed.

The oracle's identity is machine-specific, so it is never pinned:
``legacy_oracle_identity`` recomputes it in the acceptance test's own process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.country_spec import country_stage_plan, load_country_spec
from microcosm.build.source_manifest import SourceManifest, SourceStageSpec
from microcosm.build.uk_runtime.age_tail import UKAgeTailStageTransform
from microcosm.build.uk_runtime.aps_occupation import UKAPSOccupationStageTransform
from microcosm.build.uk_runtime.carers_allowance_take_up import (
    UKCarersAllowanceTakeUpStageTransform,
)
from microcosm.build.uk_runtime.cgt_asset_type import (
    CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES,
    CGT_ASSET_TYPE_RESIDENTIAL,
    CGT_RESIDENTIAL_GAINS_COLUMN,
    HMRC_CGT_TABLE4_BAND_LOWER_BOUNDS,
    HMRCCGTAssetTypeFacts,
    HMRCCGTBADRBand,
    HMRCCGTTable7Type,
    UKCGTAssetTypeStageTransform,
    UKCGTBADRParameters,
    uk_cgt_badr_parameters,
)
from microcosm.build.uk_runtime.cgt_imputation import (
    UKCGTPolicyParameters,
    uk_cgt_policy_parameters,
    uk_cgt_spine_stage_transform,
)
from microcosm.build.uk_runtime.cgt_residential_split import (
    UKCGTResidentialSplitStageTransform,
    split_cgt_residential_households,
)
from microcosm.build.uk_runtime.cgt_structure import (
    UKCGTIncidenceAnchorStageTransform,
    UKCGTIncidenceCloneStageTransform,
)
from microcosm.build.uk_runtime.cgt_support import UKCGTSupportSplitStageTransform
from microcosm.build.uk_runtime.child_benefit_take_up import (
    UKChildBenefitTakeUpStageTransform,
)
from microcosm.build.uk_runtime.childcare_copy_take_up import (
    UKChildcareCopyTakeUpStageTransform,
)
from microcosm.build.uk_runtime.clone_strata import clone_strata
from microcosm.build.uk_runtime.company_cars import UKCompanyCarsStageTransform
from microcosm.build.uk_runtime.content_identity import uk_frame_content_identity
from microcosm.build.uk_runtime.etb_services import UKETBServicesStageTransform
from microcosm.build.uk_runtime.etb_vat import UKETBVATStageTransform
from microcosm.build.uk_runtime.frs_aging import UKFRSYearAgingStageTransform
from microcosm.build.uk_runtime.frs_annual_income import (
    UKFRSAnnualIncomeStageTransform,
)
from microcosm.build.uk_runtime.frs_council_tax import (
    UKFRSCouncilTaxStageTransform,
    UKScottishCouncilTaxLevelStageTransform,
)
from microcosm.build.uk_runtime.frs_disability import UKFRSDisabilityStageTransform
from microcosm.build.uk_runtime.frs_education import UKFRSEducationStageTransform
from microcosm.build.uk_runtime.frs_education_grants import (
    UKFRSEducationGrantSplitStageTransform,
)
from microcosm.build.uk_runtime.frs_employment import UKFRSEmploymentStageTransform
from microcosm.build.uk_runtime.frs_household_draws import (
    UKFRSHouseholdDrawsStageTransform,
)
from microcosm.build.uk_runtime.frs_legacy_proxies import (
    UKFRSLegacyProxiesStageTransform,
)
from microcosm.build.uk_runtime.frs_person_draws import UKFRSPersonDrawsStageTransform
from microcosm.build.uk_runtime.frs_relationships import (
    UKFRSRelationshipsStageTransform,
)
from microcosm.build.uk_runtime.frs_release import uk_frs_anchor_vintage
from microcosm.build.uk_runtime.frs_spine import (
    FRS_SPINE_TABLES,
    FRS_TABLE_ROLE,
    UKFRSSpineStageTransform,
    uk_frs_spine_seed_frame,
)
from microcosm.build.uk_runtime.frs_take_up import UKFRSTakeUpStageTransform
from microcosm.build.uk_runtime.geographic_expand import (
    UKGeographicExpandStageTransform,
)
from microcosm.build.uk_runtime.geographic_identity import (
    UKGeographicIdentityStageTransform,
)
from microcosm.build.uk_runtime.graph import uk_spine_graph
from microcosm.build.uk_runtime.graph_kernels import FIXTURE_SUPPORT_INPUTS
from microcosm.build.uk_runtime.high_value_home_support import (
    UKHighValueHomeSupportStageTransform,
)
from microcosm.build.uk_runtime.hmrc_capital_gains import (
    HMRC_CGT_GAIN_BAND_LOWER_BOUNDS,
    HMRC_CGT_INCOME_BAND_LOWER_BOUNDS,
    HMRCCapitalGainsBandTotal,
    HMRCCapitalGainsCell,
    HMRCCapitalGainsIncomeTotal,
    HMRCCapitalGainsJointDistribution,
    HMRCCapitalGainsSourceProvenance,
)
from microcosm.build.uk_runtime.hmrc_income import (
    HMRC_SPI_BUILD_PERIOD,
    HMRC_SPI_INCOME_BAND_LOWER_BOUNDS,
    HMRC_SPI_INCOME_COMPONENTS,
    HMRCIncomeBandTargetRecord,
    HMRCIncomeSourceProvenance,
    HMRCIncomeTargetSet,
)
from microcosm.build.uk_runtime.hmrc_property_rental import (
    HMRC_PROPERTY_RENTAL_EXPENSE_TYPES,
    HMRC_PROPERTY_RENTAL_RECEIPTS_BAND_LOWER_BOUNDS,
    HMRCPropertyRentalBand,
    HMRCPropertyRentalFacts,
)
from microcosm.build.uk_runtime.isa_subscriptions import (
    UKISASubscriptionsStageTransform,
)
from microcosm.build.uk_runtime.lcfs_consumption import (
    BUS_FARE_LCFS_CODES,
    UKLCFSConsumptionStageTransform,
)
from microcosm.build.uk_runtime.legacy_closure_take_up import (
    UKLegacyClosureTakeUpStageTransform,
)
from microcosm.build.uk_runtime.nts_bus_travel import UKNTSBusTravelStageTransform
from microcosm.build.uk_runtime.occupation_constants import (
    UK_SOC2020_SUB_MAJOR_GROUPS,
)
from microcosm.build.uk_runtime.pension_credit_take_up import (
    UKPensionCreditTakeUpStageTransform,
)
from microcosm.build.uk_runtime.pip_points import UKPIPPointsStageTransform
from microcosm.build.uk_runtime.private_school_attendance import (
    UKPrivateSchoolAttendanceStageTransform,
)
from microcosm.build.uk_runtime.property_components import (
    UKPropertyComponentsStageTransform,
)
from microcosm.build.uk_runtime.property_purchases import (
    PROPERTY_PURCHASE_BAND_IDS,
    PROPERTY_PURCHASE_KINDS,
    PURCHASE_MINIMUM_VALUE_SHARE,
    UKPropertyPurchasesStageTransform,
    UKPropertyPurchaseTarget,
    UKPropertyPurchaseTargets,
    property_purchase_uniforms,
    sdlt_region_mask,
    select_property_purchasers,
)
from microcosm.build.uk_runtime.regional_uprating import (
    UKRegionalPropertyUpratingStageTransform,
)
from microcosm.build.uk_runtime.salary_sacrifice import (
    UKSalarySacrificeStageTransform,
)
from microcosm.build.uk_runtime.spi_band_donors import (
    UKSPIIncomeBandDonorStageTransform,
)
from microcosm.build.uk_runtime.spi_benefit_coherence import (
    UKSPIBenefitCoherenceStageTransform,
)
from microcosm.build.uk_runtime.spi_employment_shell import (
    UKSPIEmploymentShellStageTransform,
)
from microcosm.build.uk_runtime.spi_housing_shell import (
    UKSPIHousingShellStageTransform,
)
from microcosm.build.uk_runtime.spi_income import SPI_DONOR_REQUIRED_COLUMNS
from microcosm.build.uk_runtime.spi_spine import (
    UKFRSHMRCSpineLeavesStageTransform,
    UKSPIIncomeSpineStageTransform,
    UKSPISupportChannelStageTransform,
)
from microcosm.build.uk_runtime.spine_council_tax import (
    UKCouncilTaxLocaliseStageTransform,
)
from microcosm.build.uk_runtime.spine_geography import (
    UKAreaBRMAStageTransform,
    UKAtomicAreaAssignStageTransform,
    UKLocalAuthorityStageTransform,
    UKRFDRStageTransform,
    UKSPICopyAreasStageTransform,
)
from microcosm.build.uk_runtime.spine_private_rent import UKPrivateRentStageTransform
from microcosm.build.uk_runtime.student_loans import UKStudentLoansStageTransform
from microcosm.build.uk_runtime.take_up_contract import load_uk_take_up_contract
from microcosm.build.uk_runtime.trading_allowance_receipts import (
    UKTradingAllowanceReceiptsStageTransform,
)
from microcosm.build.uk_runtime.tv_licence_holding import (
    UKTVLicenceHoldingStageTransform,
)
from microcosm.build.uk_runtime.uc_capital_coherence import (
    UKUCCapitalCoherenceStageTransform,
)
from microcosm.build.uk_runtime.uc_deduction_attributes import (
    UKUCDeductionAttributesStageTransform,
)
from microcosm.build.uk_runtime.uc_housing_costs_claim import (
    UKUCHousingCostsClaimStageTransform,
)
from microcosm.build.uk_runtime.uc_limited_capability import (
    UKUCLimitedCapabilityStageTransform,
)
from microcosm.build.uk_runtime.uc_new_claimant_draw import (
    UKUCNewClaimantDrawStageTransform,
)
from microcosm.build.uk_runtime.uc_reporter_redraw import (
    UKUCReporterRedrawStageTransform,
)
from microcosm.build.uk_runtime.uc_take_up import UKUCTakeUpStageTransform
from microcosm.build.uk_runtime.was_lisa import UKWASLISAStageTransform
from microcosm.build.uk_runtime.was_wealth import UKWASWealthStageTransform
from microcosm.frame import Frame
from microcosm.frame.adapters.policyengine_uk import PolicyEngineUKEngine
from microcosm.frame.table_copies import copy_series, copy_table
from microcosm.graph import graph_to_json

_REPOSITORY = Path(__file__).resolve().parents[1]
_DEFAULT_OUTPUT = (
    _REPOSITORY
    / "packages"
    / "microcosm-graph"
    / "tests"
    / "fixtures"
    / "parity"
    / "uk_spine"
)
_ROOT_HOUSEHOLDS = 135
_DONOR_ROWS = 64
_SPI_SAMPLE_FRACTION = _ROOT_HOUSEHOLDS / 10_000
_SPI_DONOR_SAMPLE_SIZE = 64
#: The packaged FRS spine roster the fixture exercises (manifest minus the
#: certified-pair exclusions); moves whenever a spine stage is added. Main's
#: uc_limited_capability and pip_points (microcosm#1095 Y1 and P1) made it
#: 56, and geographic_expand and geographic_identity 58. The area stages
#: (atomic_area_assign, local_authority, rfdr, area_brma in frs_brma's place,
#: spi_copy_areas) and private_rent made it 63, and regional_home_values'
#: retirement 62: the WAS chain localises the home values;
#: council_tax_localise, the council tax at each household's local authority
#: just before the WAS chain, makes it 63 again (microcosm#931). Main's
#: uc_new_claimant_draw (microcosm#1687) makes it 64, and its
#: uc_housing_costs_claim (B1 of microcosm#1710) 65. frs_year_aging, which
#: ages a pooled frame's older FRS years before the clones, makes it 66, and
#: scottish_council_tax_level, which levels Scotland's bills once after it,
#: 67 (microcosm#1765).
UK_FIXTURE_STAGE_COUNT = 68
_QRF_ESTIMATORS = 4
#: The fixture spine's geographic clone count K (microcosm#931). The config
#: records it, the oracle builds geographic_expand and its engine with it, as
#: the graph registry's fixture transforms do from the config, and the
#: committed graph carries it on geographic_expand's node.
_GEOGRAPHIC_CLONES = 1
#: The clone count the after-merge H2 suite (test_h2_clone_first) runs the
#: fixture's spine at beside its own one, and reads from here.
#: property_purchases fits each geographic clone on its own (microcosm#1815),
#: so the purchase targets are sized to every clone at both counts.
H2_SUITE_CLONES = 4

# These are the complete object-string surface observed in the unchanged
# legacy output.  Graph storage uses pandas StringDtype/python.
_NORMALIZED_STRING_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "person": (
        "gender",
        "marital_status",
        "employment_status",
        "employment_sector",
        # The SOC 2020 major group of the main or last job, and the sub-major
        # group drawn within it (microcosm#1490).
        "soc2020_major_group",
        "soc2020_sub_major_group",
        "aa_category",
        "dla_sc_category",
        "dla_m_category",
        "pip_m_category",
        "pip_dl_category",
        "current_education",
        "highest_education",
        "person_support_channel",
        "student_loan_plan",
        "relationship_to_head",
        "ons_family_role",
        "capital_gains_asset_type",
        "company_car_fuel_type",
        # The vehicle excise duty inputs' fuel and ISO registration date
        # (microcosm#1095 B3).
        "car_fuel_type",
        "car_first_registration_date",
        # policyengine-uk's trading allowance claim status (microcosm#1439).
        "trading_allowance_claim_status",
        # DWP's admin-linked UC limited capability status, the carrier the
        # uc_limited_capability stage reads (microcosm#1095, Y1).
        "frs_uc_lcw_status",
        # ADULT.CONDIT, the limiting condition carrier the same stage's
        # imputation cells read (PolicyEngine/microcosm#1663).
        "frs_condition_limits_activities",
        # DWP's admin-linked UC carer element, the carrier frs_disability
        # checks the carer link against (microcosm#1095, A3 (f)).
        "frs_uc_carer_element",
        # DWP's admin-linked UC housing element status, the carrier the
        # uc_housing_costs_claim stage reads (B1 of microcosm#1710).
        "frs_uc_housing_element_status",
    ),
    "benunit": ("benunit_support_channel", "uc_deduction_combination"),
    "household": (
        "region",
        "tenure_type",
        "accommodation_type",
        "council_tax_band",
        "brma",
        "household_support_channel",
        "source_household_key",
        "ons_household_type",
    ),
}


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_csv(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, lineterminator="\n", float_format="%.17g")


def _csv_codec_float(value: float) -> str:
    """Encode one float for exact decoding by the generic CSV codec.

    Pandas' default fast CSV float parser can move a correctly rounded
    decimal by one ULP.  An underscore between two mantissa digits keeps the
    token valid for Python/NumPy conversion while making CSV inference retain
    it as text; ``csv-tables`` then applies the declared ``float64`` dtype and
    gets the original binary value exactly.
    """

    mantissa, separator, exponent = format(value, ".17e").partition("e")
    if not separator:
        raise ValueError(f"Cannot encode non-finite fixture float {value!r}.")
    split = mantissa.index(".") + 2
    return f"{mantissa[:split]}_{mantissa[split:]}e{exponent}"


def _write_root_csv(
    path: Path,
    table: pd.DataFrame,
    dtypes: Mapping[str, str],
) -> None:
    """Write a root entity table and prove exact generic-codec float decode."""

    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(
        path,
        index=False,
        lineterminator="\n",
        float_format=_csv_codec_float,
    )
    decoded = pd.read_csv(path).astype(dict(dtypes))
    for column in table.select_dtypes(include=["floating"]).columns:
        expected = table[column].to_numpy(copy=False)
        actual = decoded[column].to_numpy(dtype=expected.dtype, copy=False)
        if expected.tobytes() != actual.tobytes():
            raise RuntimeError(
                f"Root CSV codec changed binary values in {path.name}:{column}."
            )


def _write_tab(path: Path, table: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, sep="\t", index=False, lineterminator="\n")


def _artifact(path: Path, *, table: str) -> dict[str, object]:
    return {
        "role": "frs_table",
        "table": table,
        "kind": "licensed_microdata",
        "format": "tab",
        "vintage": "synthetic-h2",
        "locator": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
        "runtime_sha256_required": True,
    }


def _stage_payload(stage: SourceStageSpec) -> dict[str, object]:
    return {
        "stage": stage.stage,
        "survey": stage.survey,
        "source": stage.source,
        "grain": stage.grain,
        "artifacts": [dict(value) for value in stage.artifacts],
        "operations": [
            {"kind": operation.kind, **dict(operation.parameters)}
            for operation in stage.operations
        ],
        "outputs": list(stage.outputs),
        "nonnegative_outputs": list(stage.nonnegative_outputs),
        "rewrites": list(stage.rewrites),
        "notes": stage.notes,
    }


def _replace_operation(
    stage: SourceStageSpec, kind: str, **overrides: object
) -> SourceStageSpec:
    operations: list[dict[str, object]] = []
    found = False
    for operation in stage.operations:
        payload = {"kind": operation.kind, **dict(operation.parameters)}
        if operation.kind == kind:
            payload.update(overrides)
            found = True
        operations.append(payload)
    if not found:
        raise ValueError(f"{stage.stage!r} has no operation {kind!r}.")
    return SourceStageSpec.from_mapping(
        {**_stage_payload(stage), "operations": operations}
    )


def _frs_tables() -> dict[str, pd.DataFrame]:
    """Build 15 tiny FRS-shaped tabs with deterministic linked identities."""

    households: list[dict[str, object]] = []
    adults: list[dict[str, object]] = []
    children: list[dict[str, object]] = []
    benunits: list[dict[str, object]] = []
    accounts: list[dict[str, object]] = []
    benefits: list[dict[str, object]] = []
    jobs: list[dict[str, object]] = []
    pensions: list[dict[str, object]] = []
    penprov: list[dict[str, object]] = []
    oddjobs: list[dict[str, object]] = []
    maint: list[dict[str, object]] = []
    childcare: list[dict[str, object]] = []
    care: list[dict[str, object]] = []
    extchild: list[dict[str, object]] = []
    mortgages: list[dict[str, object]] = []
    for household_id in range(1, _ROOT_HOUSEHOLDS + 1):
        scotland = household_id % 4 == 0
        # Keep household composition independent of the region cadence so the
        # region-stratified SPI prior allocation changes weighted person mass.
        has_child = household_id % 5 == 0
        region = (8, 11, 12, 1)[household_id % 4]
        # GVTREGNO 8 (London) and 1 (North East) are in England, 11 is Wales
        # and 12 Scotland; no fixture household is in Northern Ireland (IMDN).
        imd_variable = ("IMDE", "IMDW", "IMDS", "IMDE")[household_id % 4]
        households.append(
            {
                "SERNUM": household_id,
                "GROSS4": 1.0 + household_id / 100.0,
                "GVTREGNO": region,
                # The address's IMD decile on its own nation's index
                # (microcosm#931): deciles 1-10 in turn among each region's
                # households, and blank, no decile, on every seventeenth
                # household; the other nations' variables are blank.
                **{
                    variable: (
                        1 + (household_id // 4) % 10
                        if variable == imd_variable and household_id % 17
                        else ""
                    )
                    for variable in ("IMDE", "IMDW", "IMDS", "IMDN")
                },
                "PTENTYP2": 5 + household_id % 2,
                "TYPEACC": 1 + household_id % 4,
                "BEDROOM6": 1 + household_id % 4,
                # Household 12 pays council tax (CTPAID 1) and reports no
                # reduction, but its derived bill is zero, so it takes its
                # cell's mean (microcosm#1278).
                "CTANNUAL": 0.0 if household_id == 12 else 900.0 + household_id * 10.0,
                "CTPAID": 1,
                "CTBAND": 1 + household_id % 7,
                "CTDISC": 1 if household_id % 3 == 0 else 2,
                "CT25D50D": (
                    (2 if household_id % 9 == 0 else 1) if household_id % 3 == 0 else ""
                ),
                "CTREB": 1 if household_id % 3 or household_id % 7 == 0 else 2,
                "CTREBAMT": float(household_id % 3),
                "ADULTH": 1,
                "HRPNUM": 1,
                "CSEWAMT": "",
                "CWATAMTD": 0.0,
                "CWATAMT1": 4.0 if scotland else "",
                "CSEWAMT1": 5.0 if scotland else "",
                "WATSEWRT": 3.0,
                "NIRATLIA": 0.0,
                "RT2REBAM": 0.0,
                "HHRENT": 5.0,
                "SUBRENT": 0.0,
                "TENTYP2": 5,
                "MORTINT": 7.0,
                "STRUINS": 8.0,
                **{f"CHRGAMT{i}": float(i) for i in range(1, 10)},
                # Interviews from 15 October 2024 (SAS dates, days since
                # 1 January 1960).
                "INTDATE": float(23664 + household_id % 120),
                # Every eleventh household is shared (HHSTAT 2).
                "HHSTAT": 2 if household_id % 11 == 0 else 1,
            }
        )
        benunits.append(
            {
                "SERNUM": household_id,
                "BENUNIT": 1,
                "FAMTYPB2": 5,
                "DEPCHLDB": int(has_child),
                "TOTCAPB4": 100.0 + household_id,
                "HBOTHAMT": 0.0,
            }
        )
        # HOURTOT care bands: every fifth adult cares 35-49 hours a week (code
        # 5) and every seventh other 20-34 (code 4, below the Carer's Allowance
        # line). Pay (INEARNS) rises with the household, so the carers fall on
        # both sides of the earnings limit, in Scotland and outside it
        # (microcosm#1319).
        care_band = 5 if household_id % 5 == 1 else 4 if household_id % 7 == 0 else 0
        adult = {
            "SERNUM": household_id,
            "BENUNIT": 1,
            "PERSON": 1,
            "AGE80": 0,
            "AGE": 80 if household_id == 1 else 20 + household_id % 55,
            "SEX": 1 + household_id % 2,
            "TOTHOURS": 20 + household_id % 25,
            "HRPID": 1,
            "UPERSON": 1,
            # #791 household grid: the HRP carries a blank relhrp and, when a
            # child is present, the parent code toward person 2.
            "RELHRP": "",
            **{f"R{index:02d}": "" for index in range(1, 15)},
            **({"R02": 7} if has_child else {}),
            "MARITAL": 1 + household_id % 3,
            "EMPSTATI": 1 + household_id % 8,
            "SAMESIT": 2 if household_id % 2 else 1,
            "SRENTAMT": "",
            # CVPAY (below) is board and lodging on odd households, lodging alone
            # on even ones.
            "CONVBL": 1 if household_id % 2 else 2,
            **{
                f"SDEMP{month:02d}": 3 if household_id % 8 in (2, 3) else 1
                for month in range(1, 13)
            },
            # The annual income stage's adult columns: every adult works and
            # is paid; every ninth started the job 5 or 9 months before the
            # interview, and every thirteenth retired from a job in the last
            # 12 months. Nobody is out of work, so the last-job block is blank.
            "SELFDEMP": 3 if household_id % 8 in (2, 3) else 1,
            "WORKING": 1,
            "JOBAWAY": "",
            "NUMJOB2": "",
            "CURRJOBM": (
                4
                if household_id % 9 == 1
                else 8
                if household_id % 9 == 5
                else 12 + household_id % 100
            ),
            "PREVJOBM": "",
            "LSTWRK1": "",
            "LSTWRK2": "",
            "LSTYR": "",
            "RETIRE": 1 if household_id % 13 == 0 else 2,
            "RETIRE1": 1 + household_id % 12 if household_id % 13 == 0 else "",
            "MJOBSECT": 1 + household_id % 2,
            "SIC": 10 + household_id % 80,
            # SOC 2020 major groups 1-9 as the FRS codes them, 1000-9000.
            "SOC2020": 1000 * (1 + household_id % 9),
            "FTED": 2,
            "TYPEED2": 0,
            "EDUCQUAL": 1 + household_id % 18,
            "TRAINEE": 2,
            "EMAAMT": 0.0,
            "CHEMAAMT": 0.0,
            "INEARNS": 100.0 + household_id,
            "SEINCAM2": float(household_id % 5),
            "MNTUS1": 2,
            "MNTUSAM1": 1.0,
            "MNTAMT1": 2.0,
            "MNTAMT2": 1.0,
            "CVPAY": 1.0,
            "ROYYR1": 2.0,
            "ROYYR2": 3.0,
            "ROYYR3": 4.0,
            "ROYYR4": 5.0,
            "ALLPAY2": 6.0,
            "ALLPAY3": 7.0,
            "ALLPAY4": 8.0,
            "CHAMTERN": 9.0,
            "CHAMTTST": 10.0,
            "APAMT": 11.0,
            "APDAMT": 12.0,
            # Alimony for the adult's own keep, the usual amount differing
            # from the last (#1320).
            "ALIUS": 2,
            "ALUAMT": 3.0,
            "ALIAMT": 4.0,
            "PAREAMT": 13.0,
            "REDAMT": 20.0,
            "SLREPAMT": 2.0,
            # SLOS ("outstanding student loan?") follows a no to SLREPAY, so a
            # repayer answers no; EDUCLEFT dates each adult's course
            # (microcosm#868).
            "SLOS": 2,
            "EDUCLEFT": 16 + household_id % 8,
            "SSPADJ": 1.0,
            "SMPADJ": 0.5,
            "SPPADJ": 0.25,
            "TUBORR": 500.0,
            "ACCSSAMT": 1.0,
            "ACCSSPD": 52.0,
            # Registered blind (SPCREG1 1) on every seventh adult; the
            # partial-sight registration (SPCREG2) is never read.
            "SPCREG1": 1 if household_id % 7 == 0 else 2,
            "SPCREG2": 1 if household_id % 5 == 0 else 2,
            "GRTDIR1": 2.0,
            "GRTDIR2": 3.0,
            "HEARTVAL": 5.0,
            "HOURTOT": care_band,
            # ADULT.HEALTH1 and CONDIT, which frs_spine carries for the
            # uc_limited_capability imputation (PolicyEngine/microcosm#1663):
            # every third adult reports a long-standing illness, at each of
            # CONDIT's three codes in turn.
            "HEALTH1": 1 if household_id % 3 == 0 else 2,
            "CONDIT": 1 + (household_id // 3) % 3 if household_id % 3 == 0 else "",
        }
        adults.append(adult)
        if has_child:
            children.append(
                {
                    "SERNUM": household_id,
                    "BENUNIT": 1,
                    "PERSON": 2,
                    "AGE80": 0,
                    "AGE": 8 + household_id % 8,
                    "SEX": 1 + household_id % 2,
                    "TOTHOURS": np.nan,
                    "HRPID": 0,
                    "UPERSON": 0,
                    "RELHRP": 3,
                    **{f"R{index:02d}": "" for index in range(1, 15)},
                    "R01": 3,
                    "MARITAL": 2,
                    "FTED": 1,
                    "TYPEED2": 2,
                    "EDUCQUAL": 86,
                    "TRAINEE": 1,
                    "EMAAMT": 0.0,
                    "CHEMAAMT": 1.0,
                    "FSMVAL": 3.0,
                    "FSFVVAL": 1.0,
                    "FSBVAL": 2.0,
                    "HEARTVAL": 4.0,
                    "SPCREG1": 1 if household_id % 9 == 0 else 2,
                    # A dependent child's pay, CHILD.CHEARNS (PolicyEngine/
                    # microcosm#1663): a spare-time job in every fifth household.
                    "CHEARNS": 15.0 if household_id % 5 == 0 else 0.0,
                }
            )
        accounts.extend(
            (
                {
                    "SERNUM": household_id,
                    "BENUNIT": 1,
                    "PERSON": 1,
                    "ACCOUNT": 21,
                    "ACCINT": 1.0,
                    "ACCTAX": 0,
                    "INVTAX": 0,
                },
                {
                    "SERNUM": household_id,
                    "BENUNIT": 1,
                    "PERSON": 1,
                    "ACCOUNT": 1,
                    "ACCINT": 2.0,
                    "ACCTAX": 1,
                    "INVTAX": 0,
                },
            )
        )
        benefits.extend(
            {
                "SERNUM": household_id,
                "BENUNIT": 1,
                "PERSON": 1,
                "BENEFIT": benefit,
                "VAR2": variant,
                # ESAGROUP on the ESA rows: the support group on odd households,
                # the work-related activity group on even ones.
                "VAR3": (2 if household_id % 2 else 1) if benefit == 16 else 0,
                "BENAMT": amount,
                "UCSTART": "",
                "UCLCW": "",
                "UCCAREEL": "",
                "UCHOUSEL": "",
            }
            for benefit, variant, amount in (
                (14, 1, 2.0),
                (14, 2, 3.0),
                (16, 3, 4.0),
                (16, 4, 5.0),
                (5, 0, 1.0),
                (6, 0, 6.0),
                (3, 0, 7.0),
            )
        )
        if household_id % 15 == 1:
            # Carer's Allowance (BENEFIT 13) on every third 35-hour carer, at
            # the 2024-25 weekly rate (microcosm#1319).
            benefits.append(
                {
                    "SERNUM": household_id,
                    "BENUNIT": 1,
                    "PERSON": 1,
                    "BENEFIT": 13,
                    "VAR2": 0,
                    "VAR3": 0,
                    "BENAMT": 81.9,
                    "UCSTART": "",
                    "UCLCW": "",
                    "UCCAREEL": "",
                    "UCHOUSEL": "",
                }
            )
        if household_id % 3 == 0:
            # Universal Credit on every third household: a claim linked to a
            # recent start, one linked to an old start, and one unlinked.
            benefits.append(
                {
                    "SERNUM": household_id,
                    "BENUNIT": 1,
                    "PERSON": 1,
                    "BENEFIT": 95,
                    "VAR2": 0,
                    "VAR3": 0,
                    "BENAMT": 8.0,
                    "UCSTART": ("07/01/2024", "01/15/2022", "")[household_id % 9 // 3],
                    # DWP's limited capability status, blank where the claim is unlinked (Y1).
                    "UCLCW": (2, 0, "")[household_id % 9 // 3],
                    # DWP's carer element, blank where the claim is unlinked (A3 (f)).
                    "UCCAREEL": (1, 0, "")[household_id % 9 // 3],
                    "UCHOUSEL": 50.0 if household_id % 2 else "",
                }
            )
        jobs.append(
            {
                "SERNUM": household_id,
                "BENUNIT": 1,
                "PERSON": 1,
                "DEDUC1": 2.0,
                "SPNAMT": 3.0,
                "SALSAC": "1",
                "JOBSECT": 1 + household_id % 2,
                # Self-employed ("working for myself") where EMPSTATI is.
                "ETYPE": 4 if household_id % 8 in (2, 3) else 1,
                "JOBTYPE": 1,
                "SEEND": "",
                "SEJBLONG": float(household_id % 3)
                if household_id % 8 in (2, 3)
                else "",
                "JOBBUS": 2 if household_id % 2 else 1,
                # Every tenth adult directs a company they own more than half
                # of, as their first job (microcosm#1095).
                "DIRECTOR": 1 if household_id % 10 == 0 else 2,
                "NATURE": 4,
                "DIRPERC": 2 if household_id % 10 == 0 else -1,
                "DIVIDEND": 1000.0 if household_id % 10 == 0 else 0.0,
                # Two employee jobs come with a company car (EXPBEN01 1;
                # PolicyEngine/uk-autumn-budget-dashboard-2026#316): household
                # 7's a diesel (FUELTYP 2) listed at GBP 30,001 to 40,000
                # (CARVAL 8), with fuel for private use (EXPBEN03 1) and a
                # contribution to its cost (CARCON 1, CARAMT); household 17's
                # of unknown price band and fuel (CARVAL 10, FUELTYP 6, "Don't
                # know"). Other employee jobs answer no; self-employed jobs are
                # not asked.
                "EXPBEN01": (
                    ""
                    if household_id % 8 in (2, 3)
                    else 1
                    if household_id in (7, 17)
                    else 2
                ),
                "EXPBEN03": (
                    "" if household_id % 8 in (2, 3) else 1 if household_id == 7 else 2
                ),
                "CARVAL": {7: 8, 17: 10}.get(household_id, ""),
                "FUELTYP": {7: 2, 17: 6}.get(household_id, ""),
                "CARCON": {7: 1, 17: 2}.get(household_id, ""),
                "CARAMT": 1500.0 if household_id == 7 else "",
                # Every fifth job pays one bonus, given before or after tax by
                # turn (#1340).
                **{
                    f"BONAMT{index}": (
                        float(500 + 100 * (household_id % 7))
                        if index == 1 and household_id % 5 == 0
                        else ""
                    )
                    for index in range(1, 7)
                },
                **{
                    f"BONTAX{index}": (
                        1 + (household_id // 5) % 2
                        if index == 1 and household_id % 5 == 0
                        else ""
                    )
                    for index in range(1, 7)
                },
                **{
                    f"BONTXAM{index}": (
                        3.0
                        if index == 1
                        and household_id % 5 == 0
                        and (household_id // 5) % 2 == 1
                        else ""
                    )
                    for index in range(1, 7)
                },
                # The annual income stage's job columns: a job under a year old
                # follows paid employment (WRKPREV 1) on two households in
                # four; every employee job carries its DV pay (UGRSPAY) and
                # every third one a usual gross pay two per cent below it, so
                # the stage measures its usual-to-DV pay ratio; a business
                # under a year old (SEJBLONG 0) is five months old.
                "FTPT": 2 if household_id % 8 == 1 else 1,
                "WRKPREV": (
                    (1 if household_id % 4 in (0, 1) else 3)
                    if household_id % 9 in (1, 5)
                    else ""
                ),
                "UGROSS": (
                    round((100.0 + household_id) / 1.02, 2)
                    if household_id % 8 not in (2, 3) and household_id % 3 == 0
                    else ""
                ),
                "UGRSPAY": (
                    100.0 + household_id if household_id % 8 not in (2, 3) else ""
                ),
                "SEJBMTHS": (
                    5.0 if household_id % 8 in (2, 3) and household_id % 3 == 0 else ""
                ),
                "SELWKS": "",
                "SEINCAMT": "",
                "PROFIT1": "",
                "PROFIT2": "",
            }
        )
        pensions.append(
            {
                "SERNUM": household_id,
                "BENUNIT": 1,
                "PERSON": 1,
                # Every fifth household's payment is trust income (PENTYPE 5),
                # which stays private pension with its part stored as the
                # annuity and trust descriptor (microcosm#1428).
                "PENTYPE": 5 if household_id % 5 == 0 else 1,
                "PENPAY": 10.0,
                "PTAMT": 2.0,
                "PTINC": 2,
                "POAMT": 3.0,
                "POINC": 2,
                "PENOTH": 0,
            }
        )
        penprov.append(
            {
                "SERNUM": household_id,
                "BENUNIT": 1,
                "PERSON": 1,
                "STEMPPEN": 5,
                "PENAMT": 4.0,
            }
        )
        if household_id % 2 == 0:
            # An occupational scheme for the employer contribution draw
            # (microcosm#1069 c9); the FRS spine reads only personal pensions.
            penprov.append(
                {
                    "SERNUM": household_id,
                    "BENUNIT": 1,
                    "PERSON": 1,
                    "STEMPPEN": 2,
                    "PENAMT": 0.0,
                }
            )
        oddjobs.append(
            {
                "SERNUM": household_id,
                "BENUNIT": 1,
                "PERSON": 1,
                "OJAMT": 4.0,
                "OJNOW": 1,
            }
        )
        maint.append(
            {
                "SERNUM": household_id,
                "BENUNIT": 1,
                "PERSON": 1,
                "MRUS": 2,
                "MRUAMT": 2.0,
                "MRAMT": 9.0,
            }
        )
        # The care tab: the adult cares for the household's child at 35-49
        # hours a week, and in every seventh household for a parent outside
        # it at 50-99 hours, the largest band (frs_spine.frs_care_recipients).
        if has_child:
            care.append(
                {
                    "SERNUM": household_id,
                    "BENUNIT": 1,
                    "NEEDPER": 2,
                    "WHOLOO01": 1,
                    "HOUR01": 5,
                }
            )
        if household_id % 7 == 0:
            care.append(
                {
                    "SERNUM": household_id,
                    "BENUNIT": 1,
                    "NEEDPER": 15,
                    "WHOLOO01": 1,
                    "HOUR01": 6,
                }
            )
        childcare.append(
            {
                "SERNUM": household_id,
                "BENUNIT": 1,
                "PERSON": 1,
                "CHAMT": 5.0,
                "COST": 1,
                "REGISTRD": 1,
            }
        )
        extchild.append({"SERNUM": household_id, "BENUNIT": 1, "NHHAMT": 2.0})
        mortgages.append(
            {
                "SERNUM": household_id,
                "RMORT": 1,
                "RMAMT": 120.0,
                "BORRAMT": 240.0,
                "MORTEND": 12.0,
            }
        )
    return {
        "accounts": pd.DataFrame(accounts),
        "adult": pd.DataFrame(adults),
        "benefits": pd.DataFrame(benefits),
        "benunit": pd.DataFrame(benunits),
        "care": pd.DataFrame(care),
        "child": pd.DataFrame(children),
        "chldcare": pd.DataFrame(childcare),
        "extchild": pd.DataFrame(extchild),
        "househol": pd.DataFrame(households),
        "job": pd.DataFrame(jobs),
        "maint": pd.DataFrame(maint),
        "mortgage": pd.DataFrame(mortgages),
        "oddjob": pd.DataFrame(oddjobs),
        "penprov": pd.DataFrame(penprov),
        "pension": pd.DataFrame(pensions),
    }


def _write_frs_raw(root: Path) -> dict[str, dict[str, object]]:
    tables = _frs_tables()
    if set(tables) != set(FRS_SPINE_TABLES):
        raise RuntimeError("Synthetic FRS table roster drifted from production.")
    artifacts: dict[str, dict[str, object]] = {}
    for table in sorted(tables):
        path = root / f"{table}.tab"
        _write_tab(path, tables[table])
        artifacts[table] = _artifact(path, table=table)
    return artifacts


def _toy_conditioned_supports() -> dict[str, bytes]:
    """The three toy conditioned atomic-area supports' bytes, by system.

    Test support's invented table through the canonical support adapter
    (``uk_conditioned_support_fixtures.toy_conditioned_support_payloads``):
    public area codes that the committed names roster, BRMA layer, lists of
    rents and RFDR layer hold, with invented counts, deciles and band
    weights, each region of Great Britain and Northern Ireland given
    households. Every other output area the RFDR layer flags rides along as
    a household-free filler, since the fuel-relief stage refuses a layer
    that flags an area outside its system's support (microcosm#931).
    """

    # The table lives in the shared test_support package, which imports its
    # siblings by package name, so the repository root must be importable.
    if str(_REPOSITORY) not in sys.path:
        sys.path.insert(0, str(_REPOSITORY))
    from test_support.microcosm_build.uk_conditioned_support_fixtures import (
        toy_conditioned_support_payloads,
    )

    return toy_conditioned_support_payloads()


#: The prefix of the toy supports' file names. tools/build_uk_conditioned_area_supports.py
#: writes the real-derived conditioned supports as ``<source id>.npz``, which
#: the repository's licensed-output rule ignores; the toys are written as
#: ``toy_<source id>.npz``, the only names the rule's exception admits, so a
#: real support copied in beside them stays ignored (UKDS CD137 cl. 8).
_TOY_SUPPORT_PREFIX = "toy_"


def _write_supports(root: Path) -> dict[str, str]:
    """Write the toy supports beneath ``root``, one ``toy_<source id>.npz``
    each, and return the fixture inputs naming them, by source id: the
    inputs keep the ids sources.yaml declares the conditioned supports by
    (``graph_kernels.FIXTURE_SUPPORT_INPUTS``)."""

    payloads = _toy_conditioned_supports()
    if set(payloads) != set(FIXTURE_SUPPORT_INPUTS):
        raise RuntimeError(
            "The toy conditioned supports' systems drifted from the fixture inputs."
        )
    inputs: dict[str, str] = {}
    for system, source_id in FIXTURE_SUPPORT_INPUTS.items():
        name = f"{_TOY_SUPPORT_PREFIX}{source_id}.npz"
        (root / name).write_bytes(payloads[system])
        inputs[source_id] = name
    return inputs


def _was_person_donor() -> pd.DataFrame:
    """Synthetic WAS round-8 persons of the 64 synthetic WAS households.

    Mixed-case raw names as in the deposit. Adults and dependent children per
    household follow the household tab's NumAdultR8/NumChildR8; Lifetime ISA
    holders are younger adults with small values (below the households' gross
    financial wealth, which WAS counts them in), one banded value, one
    ONS-imputed holder, one ONS-imputed non-holder, one self-employment
    sentinel and one holder in an age band the product rules exclude (recoded
    by the stage's credibility rule). The household tab's cash and
    stocks-and-shares ISA totals are split across its adults in a few patterns
    (one holder, an even split, a lead holder), summing exactly to the
    aggregates, for the ISA subscriptions stage (microcosm#1415). Every third
    household's first adult has a company vehicle (COMPVEHR8 1): a car with
    its fuel and list price, prices on both sides of GBP 40,000, except a van
    in household 9 and a car without a price in household 15, for the
    company cars stage (PolicyEngine/uk-autumn-budget-dashboard-2026#316).
    The person tab carries its household's weight, as the deposit's does.
    """

    rows: list[dict[str, float]] = []
    for household in range(_DONOR_ROWS):
        adults = 1 + household % 3
        children = household % 3
        cash_total = 7.0 + household
        stocks_total = 5.0 + household
        cash_shares = {
            1: (1.0,),
            2: (0.5, 0.5) if household % 2 == 0 else (1.0, 0.0),
            3: (0.5, 0.25, 0.25) if household % 4 == 0 else (1.0, 0.0, 0.0),
        }[adults]
        stocks_shares = {
            1: (1.0,),
            2: (0.0, 1.0) if household % 2 == 0 else (0.5, 0.5),
            3: (0.25, 0.75, 0.0) if household % 4 == 0 else (0.0, 0.0, 1.0),
        }[adults]
        for person in range(adults + children):
            adult = person < adults
            band = (
                4 + (household * 3 + person * 5) % 14
                if adult
                else 1 + (household + person) % 3
            )
            holder = adult and person == 0 and household % 2 == 0 and 4 <= band <= 9
            impossible = adult and person == 0 and household == 5
            company_vehicle = adult and person == 0 and household % 3 == 0
            if impossible:
                band = 13
            value = float(5 + household % 20) if (holder or impossible) else 0.0
            banded = holder and household == 10
            rows.append(
                {
                    "CASER8": float(household + 1),
                    "PersonR8": float(person + 1),
                    "IsDepR8": 2.0 if adult else 1.0,
                    "DVAge17R8": float(band),
                    "SexR8": float(1 + (household + person) % 2),
                    # Household 3's first adult carries a sentinel earnings code,
                    # which the stage recodes to zero and receipts.
                    "DVGIEmpR8": (
                        (
                            -8.0
                            if household == 3 and person == 0
                            else 15_000.0 + 1_000.0 * ((household * 7 + person) % 40)
                        )
                        if adult
                        else -9.0
                    ),
                    "fisa_binary3r8_i": 1.0 if value > 0 else (0.0 if adult else -9.0),
                    "fisa_binary3r8_iflag": (
                        1.0 if (holder and household == 14) or household == 7 else 0.0
                    ),
                    "FLISAVR8": (-8.0 if banded else value) if value > 0 else -9.0,
                    "flisavr8_iflag": 1.0 if banded else 0.0,
                    "FLISABR8": 1.0 if banded else -9.0,
                    "flisabr8_iflag": 0.0,
                    "DVFLISAvR8": value,
                    "DVCISAvR8": cash_total * cash_shares[person] if adult else 0.0,
                    "DVIISAvR8": (
                        stocks_total * stocks_shares[person] if adult else 0.0
                    ),
                    "R8xshhwgt": 1.0 + household % 7 / 10.0,
                    "COMPVEHR8": (1.0 if company_vehicle else (2.0 if adult else -9.0)),
                    "CARVAN1R8": (
                        (2.0 if household == 9 else 1.0) if company_vehicle else -9.0
                    ),
                    "PETROL1R8": (
                        float(1 + household % 4) if company_vehicle else -9.0
                    ),
                    "LISTPR1R8": (
                        (
                            -8.0
                            if household == 15
                            else 18_000.0 + 4_000.0 * (household % 12)
                        )
                        if company_vehicle
                        else -9.0
                    ),
                    **{
                        f"{stem}{index}R8": -9.0
                        for stem in ("CARVAN", "PETROL", "LISTPR")
                        for index in (2, 3)
                    },
                }
            )
    return pd.DataFrame(rows)


def _was_donor() -> pd.DataFrame:
    rows = np.arange(_DONOR_ROWS, dtype=float)
    position = rows.astype(int)
    lisa_totals = (
        _was_person_donor()
        .groupby("CASER8")["DVFLISAvR8"]
        .sum()
        .reindex(rows + 1.0, fill_value=0.0)
        .to_numpy()
    )
    # Tenure in the round-8 codebook: 1 owns outright, 2 buys with a mortgage,
    # 3 part rent / part mortgage, 4 rents, 5 lives rent-free. DVPriRntR8 is 1
    # for a private renting household, 2 for a council or housing-association
    # tenant and -9 (not applicable) for owners.
    tenure = np.take([1, 2, 3, 4, 4, 5], position % 6)
    owner = np.isin(tenure, [1, 2, 3])
    mortgaged = np.isin(tenure, [2, 3])
    private_rent = np.where(owner, -9, np.where(position % 6 == 4, 2, 1))
    # The accounting identities of the real tab hold on every row: the
    # property total is the sum of the property values, gross financial
    # wealth covers the listed assets, and net is gross less the liabilities.
    main_residence = np.where(owner, 100_000.0 + rows * 2_000.0, 0.0)
    other_houses = np.where(position % 3 == 0, 1_000.0 + rows * 50.0, 0.0)
    buy_to_let = np.where(position % 6 == 1, 40_000.0 + rows * 500.0, 0.0)
    buildings = np.where(position % 4 == 0, 3_000.0 + rows * 60.0, 0.0)
    land = np.where(position % 5 == 0, 10.0 + rows, 0.0)
    other_property = np.where(position % 7 == 0, 500.0 + rows * 5.0, 0.0)
    employee_shares = 1.0 + rows
    uk_shares = 3.0 + rows
    stocks_isa = 5.0 + rows
    cash_isa = 7.0 + rows
    collectives = 9.0 + rows
    savings = 500.0 + rows * 20.0
    gross_financial = (
        savings
        + cash_isa
        + stocks_isa
        + employee_shares
        + uk_shares
        + collectives
        + 30.0
        + rows
    )
    consumer_debt = (position % 5) * 40.0
    student_loans = np.where(position % 3 == 1, 5_000.0 + rows * 5.0, 0.0)
    main_mortgage = np.where(mortgaged, 10_000.0 + rows * 100.0, 0.0)
    # A mortgage on other property, held off a mortgaged tenure by a few
    # owners outright and renters, as on the real tab.
    other_mortgage = np.where(
        ~mortgaged & (other_houses > 0.0) & (position % 2 == 0), 2_000.0 + rows, 0.0
    )
    # The debt secured on each class of other property, parts of the
    # mortgages on it and zero where its asset is zero, as on the real tab
    # (microcosm#1095).
    other_houses_debt = np.where(other_houses > 0.0, 0.6 * other_mortgage, 0.0)
    buy_to_let_debt = np.where(buy_to_let > 0.0, 0.1 * other_mortgage, 0.0)
    buildings_debt = np.where(buildings > 0.0, 0.3 * other_mortgage, 0.0)
    return pd.DataFrame(
        {
            "CASER8": rows + 1.0,
            "DVFLISAVR8_aggr": lisa_totals,
            "R8xshhwgt": 1.0 + rows % 7 / 10.0,
            "DVLUKValR8_sum": land,
            "DVPropertyR8": main_residence
            + other_houses
            + buy_to_let
            + buildings
            + land
            + other_property,
            "DVFESHARESR8_aggr": employee_shares,
            "DVFShUKVR8_aggr": uk_shares,
            "DVIISAVR8_aggR": stocks_isa,
            "DVCISAVR8_aggr": cash_isa,
            "DVFCollVR8_aggr": collectives,
            "totalpenr8_aggr": 100.0 + rows * 10.0,
            "dvvaldbt_scaper8_aggr": 40.0 + rows,
            "NumAdultR8": 1 + position % 3,
            "NumChildR8": position % 3,
            "DVGIPPENR8_AGGR": 11.0 + rows,
            "DVGISER8_AGGR": 13.0 + rows,
            "DVGIINVR8_aggr": 15.0 + rows,
            "DVGIEMPR8_AGGR": 17.0 + rows,
            "HBedRmR8": 1 + position % 5,
            "GORR8": np.take([8, 11, 12, 1], position % 4),
            "DVPriRntR8": private_rent,
            "DVCTaxAmtAnnualR8": 900.0 + rows * 10.0,
            # Net rent where the household lets property: buy-to-let, not every
            # other house. With rent on every other house too, no recipient
            # drew any other house, so the frame held no other residential
            # stock and the purchases stage could not run its scaled fit
            # (microcosm#1095).
            "DVNetRentAmtAnnualR8_aggr": np.where(
                buy_to_let > 0.0, 2_000.0 + rows * 40.0, 0.0
            ),
            "HFINWNTR8_Sum": gross_financial - consumer_debt - student_loans,
            "HFINWNTR8_exSLC_Sum": gross_financial - consumer_debt,
            "HMortGR8": main_mortgage + other_mortgage,
            "TotMortR8": main_mortgage,
            "OthMortR8_sum": other_mortgage,
            "Ten1R8": tenure,
            "HFINWR8_SUM": gross_financial,
            "DVhvalueR8": main_residence,
            "DVHseValR8_sum": other_houses,
            "DVBltValR8_sum": buy_to_let,
            "DVBlDValR8_sum": buildings,
            "DVHseDebtR8_sum": other_houses_debt,
            "DVBLtDebtR8_sum": buy_to_let_debt,
            "DVBldDebtR8_sum": buildings_debt,
            "DVTotinc_bhcR8": 20_000.0 + rows * 1_000.0,
            "DVSaValR8_aggr": savings,
            "vcarnr8": position % 4,
            "Tot_LosR8_aggr": 9_000.0 + rows * 10.0 + student_loans,
            "Tot_los_exc_SLCR8_aggr": 9_000.0 + rows * 10.0,
        }
    )


def _lcfs_donors() -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = np.arange(_DONOR_ROWS, dtype=float)
    household: dict[str, object] = {
        "case": np.arange(1, _DONOR_ROWS + 1),
        "g018": 1 + rows.astype(int) % 3,
        "g019": rows.astype(int) % 3,
        "gorx": 1 + rows.astype(int) % 12,
        "a124": rows.astype(int) % 4,
        "p389p": 100.0 + rows * 10.0,
        "p344p": 150.0 + rows * 10.0,
        "cal_weight_annual": 1.0 + rows % 7 / 10.0,
        "a122": 1 + rows.astype(int) % 8,
        "a121": 1 + rows.astype(int) % 8,
        "p537": 10.0 + rows,
    }
    # The labelled fuel, light and power parts (microcosm#1164): an electricity
    # account everywhere, a gas account on most diaries, combined bills on a
    # third (gas and electricity components), prepayment meters on a sixth,
    # and oil on a few.
    from microcosm.build.uk_runtime.lcfs_consumption import UK_LCFS_ENERGY_CODES

    for code in UK_LCFS_ENERGY_CODES:
        if code != "p537":
            household[code] = np.zeros(_DONOR_ROWS)
    combined = rows.astype(int) % 3 == 0
    prepay = rows.astype(int) % 6 == 1
    household["b175"] = np.where(combined | prepay, 0.0, 8.0 + rows % 5)
    household["b489"] = household["b175"]
    household["b170"] = np.where(combined | prepay, 0.0, 4.0 + rows % 4)
    household["b490"] = household["b170"]
    household["b231"] = np.where(combined, 10.0 + rows % 3, 0.0)
    household["b226"] = np.where(combined, 4.0, 0.0)
    household["b227"] = np.where(combined, 6.0 + rows % 3, 0.0)
    household["b1751"] = np.where(prepay, 5.0 + rows % 2, 0.0)
    household["b1701"] = np.where(prepay & (rows.astype(int) % 12 == 1), 3.0, 0.0)
    household["b017"] = np.where(rows.astype(int) % 10 == 7, 2.5, 0.0)
    # The licence fee paid (b181) on four diaries in five, which the TV licence
    # flag step reads (microcosm#2040).
    household["b181"] = np.where(rows.astype(int) % 5 == 3, 0.0, 3.26)
    for position, source in enumerate(
        (
            "p601",
            "p602",
            "p603",
            "p604",
            "p605",
            "p606",
            "p607",
            "p608",
            "p609",
            "p610",
            "p611",
            "p612",
            "c72211",
            "c72212",
            *BUS_FARE_LCFS_CODES,
        ),
        start=1,
    ):
        household[source] = position + rows / 10.0
    # A third of the diary households buy no bus fares, as the licensed diary
    # does: the stage clips the recipient's fares to the donor's realised
    # range with no allowance (María's Wales fence), so the synthetic donor
    # must reach zero or every non-user recipient would clip low.
    for source in BUS_FARE_LCFS_CODES:
        household[source] = np.where(rows.astype(int) % 3 == 0, 0.0, household[source])
    # Other motor fuels (c72213): the level_road_fuel step nets the donor's own
    # share of them from ONS 07.2.2 (microcosm#1113), so a few diaries buy some.
    household["c72213"] = np.where(rows.astype(int) % 5 == 0, 0.5, 0.0)
    # The alcohol and tobacco lines P602 sums, the drinks inside P611 and the
    # gambling stakes inside P609, which the excise shares read (microcosm#1359): P602 is its ten lines, with
    # tobacco on a quarter of the diaries (all of P602 on a twelfth), and a
    # third of the diaries buy drinks away from home.
    from microcosm.build.uk_runtime.lcfs_consumption import (
        UK_LCFS_GAMBLING_STAKE_CODES,
        UK_LCFS_OFF_TRADE_ALCOHOL_CODES,
        UK_LCFS_ON_TRADE_ALCOHOL_CODES,
        UK_LCFS_TOBACCO_CODES,
    )

    p602 = np.asarray(household["p602"], dtype=float)
    tobacco = np.where(
        rows.astype(int) % 12 == 0,
        p602,
        np.where(rows.astype(int) % 4 == 0, 0.3 * p602, 0.0),
    )
    for code, share in zip(UK_LCFS_TOBACCO_CODES, (0.7, 0.0, 0.3), strict=True):
        household[code] = share * tobacco
    for code in UK_LCFS_OFF_TRADE_ALCOHOL_CODES:
        household[code] = (p602 - tobacco) / len(UK_LCFS_OFF_TRADE_ALCOHOL_CODES)
    on_trade = np.where(
        rows.astype(int) % 3 == 1,
        0.25 * np.asarray(household["p611"], dtype=float),
        0.0,
    )
    for code in UK_LCFS_ON_TRADE_ALCOHOL_CODES:
        household[code] = on_trade / len(UK_LCFS_ON_TRADE_ALCOHOL_CODES)
    # Gambling stakes inside P609, on a fifth of the diaries.
    stakes = np.where(
        rows.astype(int) % 5 == 2,
        0.05 * np.asarray(household["p609"], dtype=float),
        0.0,
    )
    for code in UK_LCFS_GAMBLING_STAKE_CODES:
        household[code] = stakes / len(UK_LCFS_GAMBLING_STAKE_CODES)
    person = pd.DataFrame(
        {
            "case": np.arange(1, _DONOR_ROWS + 1),
            "p008p": 10.0 + rows,
            "p047p": 1.0 + rows / 5.0,
            "p037p": rows / 10.0,
            "p049p": 4.0 + rows / 4.0,
            # Each diary household's one member's age (a005p), 20 to 89, for
            # the licence step's oldest-member age band (microcosm#2040).
            "a005p": 20 + (rows.astype(int) * 7) % 70,
        }
    )
    # Pension Credit (p038) on every other member aged 75 or over, whose
    # households the licence step's fit leaves out (microcosm#2040).
    person["p038"] = np.where(
        (person["a005p"] >= 75) & (rows.astype(int) % 2 == 0), 40.0, 0.0
    )
    return pd.DataFrame(household), person


def _nts_donors() -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame
]:
    """Synthetic NTS Household, Individual and Trip tables (2022-2024).

    Column names and codes follow the stage's declared codebook (the SN 5340
    19th-edition lookup tables): nine English GOR codes, the three income
    bands, W2 household weights, the 21 Age_B01ID bands, the ten-code
    OrdBus2Freq_B01ID frequency question (1 = at least once a day ... 10 =
    never; -9 = not applicable, a declared non-user) and diary trips whose
    main mode is bus in London (7) or other local bus (8), each with the W5
    trip weight (which carries W2) and the short-walk multiplier.
    """

    households = _DONOR_ROWS
    rows = np.arange(households, dtype=int)
    household = pd.DataFrame(
        {
            "HouseholdID": 1000 + rows,
            # Every region in every survey year: the single-fare share reads
            # the cap years only, which must hold London donors too.
            "SurveyYear": 2022 + (rows // 9) % 3,
            "HHoldGOR_B02ID": 1 + rows % 9,
            "HHIncome2002_B02ID": 1 + rows % 3,
            "NumCarVan": rows % 4,
            "HHoldNumPeople": 1 + rows % 4,
            "W2": 1.0 + (rows % 7) / 10.0,
            # The interview weight and income fifth the zero-emission share
            # and the household-paid road-fuel mix read (microcosm#1095 B3).
            "W3": 1.0 + (rows % 5) / 10.0,
            "HHIncQISEngTS_B01ID": 1 + rows % 5,
        }
    )
    person_rows = []
    for household_id, size in zip(
        household["HouseholdID"], household["HHoldNumPeople"], strict=True
    ):
        for member in range(int(size)):
            index = int(household_id) * 10 + member
            person_rows.append(
                {
                    "IndividualID": index,
                    "HouseholdID": int(household_id),
                    "Age_B01ID": 1 + (index % 21),
                    "Sex_B01ID": 1 + (index % 2),
                    # Every frequency code populated, the not-applicable code
                    # (-9, a declared non-user) on one person in eleven.
                    "OrdBus2Freq_B01ID": (
                        -9
                        if index % 11 == 10
                        else 1 + (int(household_id) + member) % 10
                    ),
                }
            )
    individual = pd.DataFrame(person_rows)
    w2_by_household = dict(zip(household["HouseholdID"], household["W2"], strict=True))
    trip_rows = []
    stage_rows = []
    ticket_rows = []
    trip_id = 1
    stage_id = 1
    ticket_id = 1
    for _, person in individual.iterrows():
        code = int(person["OrdBus2Freq_B01ID"])
        # Odd-numbered households hold a ticket, alternately a concessionary
        # pass (code 7) and a season ticket (code 1); the rest pay at the point
        # of use.
        held_ticket = None
        pid = int(person["IndividualID"])
        hid = int(person["HouseholdID"])
        if hid % 2 == 1:
            held_ticket = ticket_id
            ticket_rows.append(
                {
                    "IndTicketID": ticket_id,
                    "IndividualID": pid,
                    "SpecialTicket_B01ID": 7 if (hid // 2) % 2 == 0 else 1,
                    "SurveyYear": 2024,
                }
            )
            ticket_id += 1
        # More trips for the frequent codes, none for the never / not-applicable
        # codes (the NTS0313 bands fold codes 1-3 and 9-10 together).
        trips = max(0, 9 - code) if 0 < code < 9 else 0
        london = (int(person["HouseholdID"]) - 1000) % 9 == 6
        w2 = float(w2_by_household[int(person["HouseholdID"])])
        for t in range(trips):
            trip_rows.append(
                {
                    "TripID": trip_id,
                    "IndividualID": int(person["IndividualID"]),
                    "HouseholdID": int(person["HouseholdID"]),
                    "MainMode_B04ID": 7 if london else 8,
                    "W5": w2 * (1.0 + (t % 3) / 10.0),
                    "JJXSC": 1.0,
                }
            )
            # One boarding per bus trip, paid at the point of use unless the
            # person holds a ticket; a free child boarding every ninth trip.
            paid_free = held_ticket is None and t % 5 == 4
            stage_rows.append(
                {
                    "StageID": stage_id,
                    "TripID": trip_id,
                    "IndividualID": pid,
                    "HouseholdID": int(person["HouseholdID"]),
                    "IndTicketID": held_ticket if held_ticket is not None else "",
                    "StageMode_B04ID": 7 if london else 8,
                    "NumBoardings": 1 + (t % 4 == 3),
                    "StageFareCost": (
                        0.0
                        if held_ticket is not None or paid_free
                        else 2.0 - (t % 3) * 0.25
                    ),
                    "SurveyYear": 2024,
                }
            )
            stage_id += 1
            trip_id += 1
        # One non-bus trip per person so the mode filter is exercised.
        trip_rows.append(
            {
                "TripID": trip_id,
                "IndividualID": int(person["IndividualID"]),
                "HouseholdID": int(person["HouseholdID"]),
                "MainMode_B04ID": 3,
                "W5": w2,
                "JJXSC": 1.0,
            }
        )
        trip_id += 1
    trip = pd.DataFrame(trip_rows)
    stage = pd.DataFrame(stage_rows)
    ticket = pd.DataFrame(ticket_rows)
    return household, individual, trip, stage, ticket


def _nts_vehicles(household: pd.DataFrame) -> pd.DataFrame:
    """Synthetic NTS Vehicle table for the households of ``_nts_donors``.

    Three cars a household (a four-by-four in every tenth), each fuel by its
    number (petrol, diesel, then another propulsion), and every eighth
    household a motorcycle the car filter drops. The third car is
    zero-emission (CO2 band 1), and so is the second in the top two income
    fifths, so every fifth holds enough zero-emission cars and the risks
    rise with income; every seventh household's first car has no linked
    band, and every fourth household's second car is a company car. A
    household nobody in which works (every fifth) has no commuting or
    business miles (-9); private miles are the rest of the year's.
    """

    rows = []
    for index, household_row in household.reset_index(drop=True).iterrows():
        fifth = int(household_row["HHIncQISEngTS_B01ID"])
        household_id = int(household_row["HouseholdID"])
        for car in range(4 if index % 8 == 0 else 3):
            motorcycle = car == 3
            zero_emission = car == 2 or (car == 1 and fifth >= 4)
            annual = 4000 + 1000 * (index % 9) + 500 * car
            works = index % 5 != 0
            commuting = 1000 * (index % 3) if works else -9
            business = 200 * (car + 1) if works else -9
            private = annual - max(commuting, 0) - max(business, 0)
            rows.append(
                {
                    "VehicleID": household_id * 10 + car,
                    "HouseholdID": household_id,
                    "VehType_B03ID": 2 if motorcycle else (3 if index % 10 == 3 else 1),
                    "CarOwn_B01ID": 2 if car == 1 and index % 4 == 0 else 1,
                    "VehPropTypeTS_B01ID": min(car, 2) + 1,
                    "VehCO2Bands_B01ID": (
                        1
                        if zero_emission
                        else (
                            -8
                            if car == 0 and index % 7 == 0
                            else 2 + (index + car) % 12
                        )
                    ),
                    "VehAnMileage": annual,
                    "VehComMile": commuting,
                    "VehBusMile": business,
                    "VehPriMile": private,
                    "SurveyYear": int(household_row["SurveyYear"]),
                    # The vehicle excise duty inputs' Table A-M band (A for a
                    # zero-emission car), engine size and age band.
                    "VehCO2Tax2008_B01ID": (
                        1
                        if zero_emission
                        else (
                            -8
                            if car == 0 and index % 7 == 0
                            else 1 + (index + car) % 13
                        )
                    ),
                    "EngineCap": 0 if zero_emission else 1200 + 100 * (index % 10),
                    "VehAge_B01ID": 1 + (index + 2 * car) % 14,
                }
            )
    return pd.DataFrame(rows)


def _etb_donor() -> pd.DataFrame:
    rows = np.arange(_DONOR_ROWS, dtype=float)
    return pd.DataFrame(
        {
            "year": np.where(rows % 2 == 0, 2023, 2024),
            "adults": 1 + rows.astype(int) % 3,
            "childs": rows.astype(int) % 3,
            "noretd": rows.astype(int) % 2,
            "disinc": 100.0 + rows * 10.0,
            "totvat": 10.0 + rows / 2.0,
            "expdis": 100.0 + rows * 2.0,
            "hhold_adj_weight": 1.0 + rows % 5 / 10.0,
            "educ": 10.0 + rows,
            "rail": 2.0 + rows / 5.0,
            "bussub": 1.0 + rows / 10.0,
            "primed": rows.astype(int) % 2,
            "secoed": (rows.astype(int) + 1) % 2,
            "furted": (rows.astype(int) // 2) % 2,
            "disliv": rows % 7,
            "pips": rows % 5,
        }
    )


def _aps_donor() -> pd.DataFrame:
    """APS person rows under the codebook's names: three per sub-major group.

    Each sub-major group has an employee with pay, a self-employed worker and a
    retired adult coded by the last job, so every major group has donors; an
    under-16 and an employee without pay are there for the cleaning to drop.
    """

    rows: list[dict[str, float]] = []
    for index, code in enumerate(UK_SOC2020_SUB_MAJOR_GROUPS):
        minor = code * 10 + 1
        for kind in range(3):
            row = 3 * index + kind
            employed = kind < 2
            rows.append(
                {
                    "AGE": 20 + row % 60,
                    "SEX": 1 + row % 2,
                    "GOVTOF": 1 + row % 13,
                    "ILODEFR": 1 if employed else 3,
                    "INECAC05": (1, 2, 16)[kind],
                    "SC20MMN": minor if employed else -9,
                    "SC20LMN": -9 if employed else minor,
                    "GRSSWK": 300.0 + 25.0 * row if kind == 0 else -9.0,
                    "PWTA22": 500.0 + row,
                    "PIWTA22": 900.0 + row if kind == 0 else -9.0,
                    "INDS07M": 1 + row % 20 if employed else -9,
                    "INDS07L": -9 if employed else 1 + row % 20,
                }
            )
    dropped = dict(rows[0])
    rows.append({**dropped, "AGE": 15, "INECAC05": 26})
    rows.append({**dropped, "GRSSWK": -8.0, "PIWTA22": -9.0})
    return pd.DataFrame(rows)


def _spi_donor() -> pd.DataFrame:
    rows: list[dict[str, float]] = []
    for index in range(_DONOR_ROWS):
        row = {column: 0.0 for column in SPI_DONOR_REQUIRED_COLUMNS}
        row.update(
            {
                "SEX": float(1 + index % 2),
                "FACT": 1.0 + index % 5 / 10.0,
                "GORCODE": float((7, 10, 11, 1)[index % 4]),
                "AGERANGE": float(1 + index % 7),
                "PAY": 10_000.0 + index * 1_000.0,
                "EPB": float(index % 4) * 100.0,
                "EXPS": float(index % 3) * 50.0,
                "TAXTERM": float(index % 5) * 20.0,
                "PROFITS": float(index % 7) * 500.0,
                "CAPALL": float(index % 3) * 25.0,
                "LOSSBF": float(index % 4) * 10.0,
                "SRP": float(index % 6) * 100.0,
                "INCBBS": 100.0 + index * 5.0,
                "DIVIDENDS": 10.0 + index,
                "PENSION": float(index % 8) * 100.0,
                "INCPROP": float(index % 5) * 150.0,
                "OTHERINV": 5.0 + index / 2.0,
                "GIFTAID": 1.0 + index % 5,
                "GIFTINV": 1.0 + index % 3,
            }
        )
        # Every third landlord carries restricted residential finance costs,
        # with the tape's 20% relief in TAX_CRED (microcosm#1106).
        if row["INCPROP"] > 0.0 and index % 3 == 0:
            row["LLIR_RESTRICT_AMT_TOT"] = row["INCPROP"] * 0.4
            row["TAX_CRED"] = 0.2 * row["LLIR_RESTRICT_AMT_TOT"]
        employment = (
            max(row["PAY"] + row["EPB"] - row["EXPS"], 0.0)
            + row["INCPBEN"]
            + row["OSSBEN"]
            + row["TAXTERM"]
            + row["UBISJA"]
            + row["MOTHINC"]
        )
        self_employment = max(row["PROFITS"] - row["CAPALL"] - row["LOSSBF"], 0.0)
        row["TEI"] = (
            employment + row["OTHERINC"] + row["SRP"] + row["PENSION"] + self_employment
        )
        row["TII"] = row["OTHERINV"] + row["DIVIDENDS"] + row["INCPROP"] + row["INCBBS"]
        row["TI"] = row["TEI"] + row["TII"]
        # Annex A bridge codes consistent with the leaves (microcosm#840): the
        # main source is the largest leaf, the trade pages follow PROFITS and
        # State Pension age follows the State Pension leaf, as the age draw
        # places every recipient at or over it.
        row.update(_bridge_codes(row))
        rows.append(row)
        # The reserved income bands (spi_income_band_donors) need a pool in every
    # band from GBP 200,000 for every region, sex and age cell the synthetic
    # frame can present as a carrier, so the band propensity is positive for
    # any adult candidate. The rows carry a tiny FACT so the stage-1 forest
    # bootstrap of the ordinary synthetic rows barely sees them; the band
    # pools are FACT-weighted within the band, where they are all that
    # exists. The top band adds composite records (AGERANGE -1) as the
    # published tape does. TI = TEI + TII holds by construction.
    band_pay = (250_000.0, 620_000.0, 1_300_000.0, 2_600_000.0)
    for band_index, pay in enumerate(band_pay):
        for region_code in range(1, 13):
            for sex in (1.0, 2.0):
                for age_code in range(1, 8):
                    row = {column: 0.0 for column in SPI_DONOR_REQUIRED_COLUMNS}
                    row.update(
                        {
                            "SEX": sex,
                            "FACT": 0.002,
                            "GORCODE": float(region_code),
                            "AGERANGE": float(age_code),
                            "PAY": pay + 1_000.0 * age_code,
                            "DIVIDENDS": pay * 0.05,
                            "INCBBS": 5_000.0 + 500.0 * band_index,
                        }
                    )
                    row["TEI"] = row["PAY"]
                    row["TII"] = row["DIVIDENDS"] + row["INCBBS"]
                    row["TI"] = row["TEI"] + row["TII"]
                    row.update(_bridge_codes(row))
                    rows.append(row)
    for offset in range(6):
        row = {column: 0.0 for column in SPI_DONOR_REQUIRED_COLUMNS}
        row.update(
            {
                "SEX": float(1 + offset % 2),
                "FACT": 0.002,
                "GORCODE": float((7, 11, 10, 1, 8, 12)[offset]),
                "AGERANGE": -1.0,
                "PAY": 4_000_000.0 + 250_000.0 * offset,
                "DIVIDENDS": 800_000.0,
                "INCBBS": 20_000.0,
            }
        )
        row["TEI"] = row["PAY"]
        row["TII"] = row["DIVIDENDS"] + row["INCBBS"]
        row["TI"] = row["TEI"] + row["TII"]
        # Composite records carry no bridge codes, as the published tape.
        row.update({"MAINSRCE": -1.0, "SEINC_NUM": -1.0, "SPA": -1.0})
        rows.append(row)
    return pd.DataFrame(rows)


def _bridge_codes(row: dict[str, float]) -> dict[str, float]:
    """The published bridge codes implied by a synthetic record's leaves."""

    employment_income = row["PAY"] + row["EPB"] + row["TAXTERM"]
    pension = row["PENSION"] + row["SRP"]
    trade = max(row["PROFITS"] - row["CAPALL"] - row["LOSSBF"], 0.0)
    largest = max(employment_income, pension, trade)
    if largest <= 0.0:
        main_source = 5.0
    elif largest == employment_income:
        main_source = 1.0
    elif largest == pension:
        main_source = 2.0
    else:
        main_source = 3.0
    return {
        "MAINSRCE": main_source,
        "SEINC_NUM": 1.0 if row["PROFITS"] > 0.0 else 0.0,
        "SPA": 1.0 if row["SRP"] > 0.0 else 0.0,
    }


def _hmrc_income_targets(path: Path) -> HMRCIncomeTargetSet:
    upper_bounds = (*HMRC_SPI_INCOME_BAND_LOWER_BOUNDS[1:], None)
    targets = tuple(
        HMRCIncomeBandTargetRecord(
            name=f"synthetic/{component}/{measure}/{lower_bound}",
            component=component,
            measure=measure,
            unit="people" if measure == "count" else "GBP",
            value=1_000.0 if measure == "count" else 1_000_000.0,
            period=HMRC_SPI_BUILD_PERIOD,
            total_income_lower_bound=lower_bound,
            total_income_upper_bound=upper_bound,
        )
        for lower_bound, upper_bound in zip(
            HMRC_SPI_INCOME_BAND_LOWER_BOUNDS, upper_bounds, strict=True
        )
        for component in HMRC_SPI_INCOME_COMPONENTS
        for measure in ("count", "amount")
    )
    return HMRCIncomeTargetSet(
        source=HMRCIncomeSourceProvenance(
            local_path=path,
            sha256="0" * 64,
            publication_url="https://example.test/hmrc",
            ods_url="https://example.test/hmrc.ods",
            source_vintage="2023-24 synthetic",
            source_tax_year="2023-24",
            source_tax_year_start=2023,
            build_period=HMRC_SPI_BUILD_PERIOD,
            table_names=("Table_3_6", "Table_3_7"),
            size_bytes=0,
            mime_type="application/vnd.oasis.opendocument.spreadsheet",
        ),
        targets=targets,
    )


def _hmrc_target_payload(targets: HMRCIncomeTargetSet) -> dict[str, object]:
    return {
        "source": {
            **targets.source.__dict__,
            "local_path": str(targets.source.local_path),
        },
        "targets": [record.__dict__ for record in targets.targets],
    }


def _cgt_distribution() -> HMRCCapitalGainsJointDistribution:
    gain_bounds = HMRC_CGT_GAIN_BAND_LOWER_BOUNDS
    gain_uppers = (*gain_bounds[1:], None)
    cells: list[HMRCCapitalGainsCell] = []
    band_totals: list[HMRCCapitalGainsBandTotal] = []
    income_people = dict.fromkeys(HMRC_CGT_INCOME_BAND_LOWER_BOUNDS, 0.0)
    income_gains = dict.fromkeys(HMRC_CGT_INCOME_BAND_LOWER_BOUNDS, 0.0)
    for lower, upper in zip(gain_bounds, gain_uppers, strict=True):
        mean = lower * 2.0 if upper is None else lower + (upper - lower) * 0.4
        people = 100.0
        band_people = 0.0
        band_gains = 0.0
        for income_lower in HMRC_CGT_INCOME_BAND_LOWER_BOUNDS:
            gains = people * mean
            cells.append(HMRCCapitalGainsCell(lower, income_lower, people, gains))
            band_people += people
            band_gains += gains
            income_people[income_lower] += people
            income_gains[income_lower] += gains
        band_totals.append(HMRCCapitalGainsBandTotal(lower, band_people, band_gains))
    income_totals = tuple(
        HMRCCapitalGainsIncomeTotal(
            income_lower, income_people[income_lower], income_gains[income_lower]
        )
        for income_lower in HMRC_CGT_INCOME_BAND_LOWER_BOUNDS
    )
    return HMRCCapitalGainsJointDistribution(
        cells=tuple(cells),
        band_totals=tuple(band_totals),
        income_totals=income_totals,
        source=HMRCCapitalGainsSourceProvenance(
            resource="synthetic-cgt.json",
            resource_sha256="synthetic",
            source_commit="synthetic",
            record_set_prefix="synthetic.",
            source_file="synthetic.ods",
            source_sha256="synthetic",
            source_vintage="2024-25",
            build_period="2024",
        ),
        total_individuals=sum(value.individuals or 0.0 for value in band_totals),
        total_gains=sum(value.gains for value in band_totals),
    )


#: Synthetic Table 7 shape for the fixture: medians spread like the published
#: mean gains per disposal, gains shares near the published ones.
_FIXTURE_TABLE7_ROWS: tuple[tuple[str, str, float, float], ...] = (
    ("listed_shares", "financial", 5_000.0, 6.0e9),
    ("unlisted_shares", "financial", 120_000.0, 33.0e9),
    ("other_financial_assets", "financial", 15_000.0, 16.0e9),
    (
        "agricultural_commercial_industrial_land_buildings",
        "non_financial",
        150_000.0,
        2.0e9,
    ),
    (CGT_ASSET_TYPE_RESIDENTIAL, "non_financial", 60_000.0, 10.0e9),
    ("other_non_financial_assets", "non_financial", 140_000.0, 3.0e9),
)


#: Share of each Table 4.1 band's non-residential pool the synthetic BADR
#: facts claim, at the pool's own mean gain so the band solve has zero slope.
_FIXTURE_BADR_POOL_SHARE = 0.25


def _cgt_asset_type_facts(
    frame: Frame,
    parameters: UKCGTPolicyParameters,
    badr_parameters: UKCGTBADRParameters,
) -> HMRCCGTAssetTypeFacts:
    """Synthetic Table 4.1/7/8 facts sized to the fixture frame after the anchor.

    The residential targets are a fixed share of the liable mass and of the
    liable gains, so their mean is the population mean and the logistic
    solve is always attainable on the tiny fixture; the data-only payload
    the graph side reads is then exactly these numbers. The Table 4.1 bands
    are sized in a second pass: the residential split runs once on these
    targets (it is deterministic, so its arms are the ones the real run
    makes), and each band then claims a fixed share of the non-residential
    arms' pool at the pool's own mean gain, the open top band the same share
    at the lifetime limit. A band with no pool carries zero and is skipped.
    """

    person = frame.table("person")
    household = frame.table("household")
    weights = pd.Series(
        frame.weights_for("household").values, index=household["household_id"]
    )
    person_weight = person["person_household_id"].map(weights).to_numpy(dtype=float)
    gains = pd.to_numeric(person["capital_gains"], errors="raise").to_numpy(dtype=float)
    liable = gains > parameters.annual_exempt_amount
    liable_mass = float(person_weight[liable].sum())
    liable_gains = float((person_weight[liable] * gains[liable]).sum())
    if liable_mass <= 0.0 or liable_gains <= 0.0:
        raise RuntimeError("The fixture frame has no liable gainers to classify.")
    count = 0.3 * liable_mass
    total_gains = 0.3 * liable_gains
    rows = tuple(
        HMRCCGTTable7Type(
            asset_type=asset_type,
            category=category,
            disposals=type_gains / median,
            proceeds=3.0 * type_gains,
            gains=type_gains,
        )
        for asset_type, category, median, type_gains in _FIXTURE_TABLE7_ROWS
    )
    assert {row.asset_type for row in rows} == {
        CGT_ASSET_TYPE_RESIDENTIAL,
        *CGT_ASSET_TYPE_NON_RESIDENTIAL_TYPES,
    }

    def facts_with(bands: tuple[HMRCCGTBADRBand, ...]) -> HMRCCGTAssetTypeFacts:
        return HMRCCGTAssetTypeFacts(
            table8a_taxpayers_total=count,
            table8a_gains_total=total_gains,
            table8a_disposals_total=1.1 * count,
            table8a_tax_total=0.2 * total_gains,
            table8b_individuals_taxpayers=count,
            table8b_individuals_gains=total_gains,
            table8b_all_taxpayers=count,
            table8b_all_gains=total_gains,
            table7_types=rows,
            table7_total_gains=sum(row.gains for row in rows),
            table7_total_disposals=sum(row.disposals for row in rows),
            table4_bands=bands,
            table4_individuals_taxpayers=sum(band.taxpayers for band in bands),
            table4_individuals_gains=sum(band.gains for band in bands),
            table4_individuals_tax=0.0,
            table4_trusts_gains=0.0,
            table4_trusts_tax=0.0,
            table4_all_taxpayers=sum(band.taxpayers for band in bands),
            table4_all_gains=sum(band.gains for band in bands),
            table4_all_tax=0.0,
            resource="synthetic-cgt-asset-type.json",
            resource_sha256="synthetic",
            source_commit="synthetic",
        )

    lowers = HMRC_CGT_TABLE4_BAND_LOWER_BOUNDS
    uppers = (*lowers[1:], None)
    empty = tuple(
        HMRCCGTBADRBand(
            lower_bound=lower, upper_bound=upper, taxpayers=0.0, gains=0.0, tax=None
        )
        for lower, upper in zip(lowers, uppers, strict=True)
    )
    split = split_cgt_residential_households(
        frame, facts=facts_with(empty), parameters=parameters
    ).frame
    split_person = split.table("person")
    split_household = split.table("household")
    split_weights = pd.Series(
        split.weights_for("household").values, index=split_household["household_id"]
    )
    person_weight = (
        split_person["person_household_id"].map(split_weights).to_numpy(dtype=float)
    )
    gains = pd.to_numeric(split_person["capital_gains"], errors="raise").to_numpy(
        dtype=float
    )
    residential = split_person[CGT_RESIDENTIAL_GAINS_COLUMN].to_numpy(dtype=float) > 0.0
    pool = (gains > parameters.annual_exempt_amount) & ~residential
    limit = float(badr_parameters.lifetime_limit)
    bands = []
    for lower, upper in zip(lowers, uppers, strict=True):
        in_band = (
            pool & (gains >= lower) & (gains < (np.inf if upper is None else upper))
        )
        mass = _FIXTURE_BADR_POOL_SHARE * float(person_weight[in_band].sum())
        band_gains = (
            mass * limit
            if upper is None
            else _FIXTURE_BADR_POOL_SHARE
            * float((person_weight[in_band] * gains[in_band]).sum())
        )
        bands.append(
            HMRCCGTBADRBand(
                lower_bound=lower,
                upper_bound=upper,
                taxpayers=mass,
                gains=band_gains,
                tax=None,
            )
        )
    return facts_with(tuple(bands))


#: PRIS 2024-25 Table 13 landlord counts (thousands, all tax entities) and
#: Table 8 expense amounts (GBP m): shares only, spread over the fixture.
_FIXTURE_PRIS_BAND_COUNTS = (1300, 860, 330, 150, 80, 50, 30, 20, 10, 10, 40)
_FIXTURE_PRIS_EXPENSE_AMOUNTS = (3810, 6410, 12820, 1330, 4160, 1640, 4580)
#: Receipts and allowable expenses (residential finance costs included) per
#: pound of the landlords' profit, near PRIS against the SPI's profit.
_FIXTURE_PRIS_RECEIPTS_PER_PROFIT = 1.6
_FIXTURE_PRIS_EXPENSES_PER_PROFIT = 1.0
_FIXTURE_PRIS_INDIVIDUALS_SHARE = 0.99


#: The fixture's purchase targets: a share of each kind's eligible
#: England-and-Northern-Ireland owner weight, priced from bands in multiples of
#: a floor scaled to the synthetic donor's small stocks (count, mean), so the
#: stage fits a real threshold and scale on the small frame. Production
#: targets carry HMRC's GBP 40,000 floor.
_FIXTURE_PURCHASE_RATE = 0.25
_FIXTURE_PURCHASE_MINIMUM = 1_000.0
_FIXTURE_PURCHASE_BANDS = (
    (60.0, 1.5),
    (30.0, 3.0),
    (14.0, 6.0),
    (3.0, 11.0),
    (2.0, 15.0),
    (1.0, 40.0),
)
#: The share of its non-residential value target carried by the stock of the
#: clone whose purchasers hold the least, over every clone at each clone count
#: the fixture's spine runs at: above the stage's 80% floor, so that clone runs
#: the stock-cap fit, as the national spine's non-residential purchases do, and
#: every other clone clears the floor.
_FIXTURE_STOCK_CAP_FIT = 0.9


def _clone_purchase_fits(
    frame: Frame, kind, transactions: float
) -> list[tuple[float, float]]:
    """The price floor and the stock of each geographic clone's purchasers.

    The purchasers are selected as ``property_purchases`` selects them: on
    the clone's own households, at the weights of a one-clone spine, with the
    stage's streams (microcosm#1815).
    """

    household = frame.table("household")
    weights = np.asarray(frame.weights_for("household").values, dtype=float)
    sdlt = sdlt_region_mask(household["region"])
    stock = pd.to_numeric(household[kind.stock], errors="raise").to_numpy(dtype=float)
    event_uniforms, _ = property_purchase_uniforms(
        household["household_id"].to_numpy(), kind
    )
    fits = []
    for stratum in clone_strata(
        {"household": household}, "household", stage="The fixture's purchase targets"
    ):
        rows = stratum.rows
        clone_weights = weights[rows] * stratum.weight_factor
        purchased, _ = select_property_purchasers(
            stock=stock[rows],
            weights=clone_weights,
            sdlt_mask=sdlt[rows],
            event_uniforms=event_uniforms[rows],
            transactions=transactions,
            minimum_price=_FIXTURE_PURCHASE_MINIMUM,
            property_type=kind.name,
        )
        fitted = clone_weights * (purchased & sdlt[rows])
        fits.append(
            (
                _FIXTURE_PURCHASE_MINIMUM * float(fitted.sum()),
                float(np.dot(stock[rows], fitted)),
            )
        )
    return fits


def _property_purchase_targets(frames: Sequence[Frame]) -> UKPropertyPurchaseTargets:
    """Synthetic purchase targets sized to the frames ``property_purchases`` reads.

    ``frames`` holds the frame before the purchases at each clone count the
    fixture's spine runs at, the fixture's own first. The count is a fixed
    share of each kind's eligible owner weight on that first frame. The stage
    fits each geographic clone on its own (microcosm#1815), so each value is
    set from every clone at every count, its purchasers found with the stage's
    own selection and streams. The non-residential value asks a ninth more
    than the stock of the clone whose purchasers hold the least, so that clone
    buys at its stock and every clone clears the stage's 80% floor. The
    additional-dwelling value lies midway between the price floor and the
    stock of the clone where that midpoint is lowest, so every clone scales
    its band draws. Where a clone would fail the stage's checks, this refuses
    here, before the after-merge suite runs the fixture.
    """

    household = frames[0].table("household")
    weights = np.asarray(frames[0].weights_for("household").values, dtype=float)
    sdlt = sdlt_region_mask(household["region"])
    targets = {}
    for kind in PROPERTY_PURCHASE_KINDS:
        stock = pd.to_numeric(household[kind.stock], errors="raise").to_numpy(
            dtype=float
        )
        eligible = (stock >= _FIXTURE_PURCHASE_MINIMUM) & (weights > 0) & sdlt
        if not eligible.any():
            # The synthetic frame holds no stock of this kind: not imputed.
            targets[kind.name] = None
            continue
        transactions = _FIXTURE_PURCHASE_RATE * float(weights[eligible].sum())
        fits = [
            fit
            for frame in frames
            for fit in _clone_purchase_fits(frame, kind, transactions)
        ]
        if not all(capacity > floor for floor, capacity in fits):
            raise RuntimeError(
                f"The fixture's {kind.name} purchasers in a clone hold no stock "
                "above the floor."
            )
        value = (
            min(capacity for _, capacity in fits) / _FIXTURE_STOCK_CAP_FIT
            if kind.name == "non_residential"
            else min((floor + capacity) / 2.0 for floor, capacity in fits)
        )
        if not all(
            capacity >= PURCHASE_MINIMUM_VALUE_SHARE * value and floor <= value
            for floor, capacity in fits
        ):
            raise RuntimeError(
                f"The fixture's {kind.name} value target fails a clone's "
                "property_purchases checks."
            )
        targets[kind.name] = UKPropertyPurchaseTarget(
            property_type=kind.name,
            transactions=transactions,
            value=value,
            band_ids=PROPERTY_PURCHASE_BAND_IDS,
            band_transactions=tuple(count for count, _ in _FIXTURE_PURCHASE_BANDS),
            band_values=tuple(
                count * mean * _FIXTURE_PURCHASE_MINIMUM
                for count, mean in _FIXTURE_PURCHASE_BANDS
            ),
            minimum_price=_FIXTURE_PURCHASE_MINIMUM,
        )
    return UKPropertyPurchaseTargets(
        additional_residential=targets["additional_residential"],
        non_residential=targets["non_residential"],
    )


def _property_rental_facts(frame: Frame) -> HMRCPropertyRentalFacts:
    """Synthetic PRIS facts sized to the frame ``property_components`` reads.

    Table 13's published band shares spread the fixture's landlord mass
    (individuals at a fixed share of all tax entities) and receipts are a
    fixed multiple of the landlords' profit, so the walk fills every band
    in proportion and the data-only payload the graph side reads is exactly
    these numbers.
    """

    person = frame.table("person")
    household = frame.table("household")
    weights = pd.Series(
        frame.weights_for("household").values, index=household["household_id"]
    )
    person_weight = person["person_household_id"].map(weights).to_numpy(dtype=float)
    profit = pd.to_numeric(person["property_income"], errors="raise").to_numpy(
        dtype=float
    )
    landlord = profit > 0.0
    mass = float(person_weight[landlord].sum())
    total_profit = float((person_weight[landlord] * profit[landlord]).sum())
    if mass <= 0.0 or total_profit <= 0.0:
        raise RuntimeError("The fixture frame has no landlords to give receipts.")
    share = _FIXTURE_PRIS_INDIVIDUALS_SHARE
    all_landlords = mass / share
    total_count = float(sum(_FIXTURE_PRIS_BAND_COUNTS))
    bounds = HMRC_PROPERTY_RENTAL_RECEIPTS_BAND_LOWER_BOUNDS
    bands = tuple(
        HMRCPropertyRentalBand(
            lower_bound=lower,
            upper_bound=bounds[index + 1] if index + 1 < len(bounds) else None,
            landlords=all_landlords * count / total_count,
        )
        for index, (lower, count) in enumerate(
            zip(bounds, _FIXTURE_PRIS_BAND_COUNTS, strict=True)
        )
    )
    receipts = _FIXTURE_PRIS_RECEIPTS_PER_PROFIT * total_profit
    expenses = _FIXTURE_PRIS_EXPENSES_PER_PROFIT * total_profit
    expense_total = float(sum(_FIXTURE_PRIS_EXPENSE_AMOUNTS))
    expenses_all = expenses / share
    return HMRCPropertyRentalFacts(
        tax_year=2024,
        landlords={
            "individual": mass,
            "partnership": all_landlords - mass,
            "all": all_landlords,
        },
        receipts={
            "individual": receipts,
            "partnership": receipts / share - receipts,
            "all": receipts / share,
        },
        expenses={
            "individual": expenses,
            "partnership": expenses_all - expenses,
            "all": expenses_all,
        },
        expenses_by_type={
            kind: expenses_all * amount / expense_total
            for kind, amount in zip(
                HMRC_PROPERTY_RENTAL_EXPENSE_TYPES,
                _FIXTURE_PRIS_EXPENSE_AMOUNTS,
                strict=True,
            )
        },
        expense_landlords_by_type={
            kind: all_landlords / 2.0 for kind in HMRC_PROPERTY_RENTAL_EXPENSE_TYPES
        },
        receipts_bands=bands,
        resource_sha256="synthetic-fixture",
    )


def _property_rental_facts_payload(facts: HMRCPropertyRentalFacts) -> dict[str, object]:
    return {
        **{
            key: (dict(value) if isinstance(value, Mapping) else value)
            for key, value in facts.__dict__.items()
            if key != "receipts_bands"
        },
        "receipts_bands": [dict(band.__dict__) for band in facts.receipts_bands],
    }


def _cgt_asset_type_facts_payload(facts: HMRCCGTAssetTypeFacts) -> dict[str, object]:
    return {
        **{
            key: value
            for key, value in facts.__dict__.items()
            if key not in ("table7_types", "table4_bands")
        },
        "table7_types": [dict(row.__dict__) for row in facts.table7_types],
        "table4_bands": [dict(band.__dict__) for band in facts.table4_bands],
    }


def _cgt_distribution_payload(
    distribution: HMRCCapitalGainsJointDistribution,
) -> dict[str, object]:
    return {
        "cells": [value.__dict__ for value in distribution.cells],
        "band_totals": [value.__dict__ for value in distribution.band_totals],
        "income_totals": [value.__dict__ for value in distribution.income_totals],
        "source": dict(distribution.source.__dict__),
        "total_individuals": distribution.total_individuals,
        "total_gains": distribution.total_gains,
    }


def _fixture_stages(
    frs_artifacts: Mapping[str, Mapping[str, object]],
) -> tuple[SourceStageSpec, ...]:
    spec = load_country_spec("uk")
    assert spec.sources is not None
    # The fixture is one FRS year: its synthetic tabs stand for the anchor
    # vintage's, and the other pinned vintages' tabs are left out
    # (microcosm#1765).
    anchor = uk_frs_anchor_vintage()
    stages: list[SourceStageSpec] = []
    for committed in spec.sources.stages:
        artifacts = [
            dict(frs_artifacts[str(artifact["table"])])
            if artifact.get("table") in frs_artifacts
            else dict(artifact)
            for artifact in committed.artifacts
            if artifact.get("role") != FRS_TABLE_ROLE
            or artifact.get("vintage") == anchor
        ]
        stage = SourceStageSpec.from_mapping(
            {**_stage_payload(committed), "artifacts": artifacts}
        )
        if stage.stage == "was_wealth":
            stage = _replace_operation(
                stage, "fit_weighted_qrf_chain", n_estimators=_QRF_ESTIMATORS
            )
        elif stage.stage == "was_lisa":
            stage = _replace_operation(
                stage, "impute_lifetime_isa_balance", n_estimators=_QRF_ESTIMATORS
            )
        elif stage.stage == "nts_bus_travel":
            stage = _replace_operation(
                stage, "impute_bus_use_band", n_estimators=_QRF_ESTIMATORS
            )
        elif stage.stage == "lcfs_consumption":
            stage = _replace_operation(
                stage, "draw_budget_and_mix", n_estimators=_QRF_ESTIMATORS
            )
        elif stage.stage == "hmrc_spi_income_spine":
            stage1 = next(
                operation
                for operation in stage.operations
                if operation.kind == "fit_weighted_qrf_stage1"
            )
            stage = _replace_operation(
                stage,
                "fit_weighted_qrf_stage1",
                sample_size=_SPI_DONOR_SAMPLE_SIZE,
                n_estimators=_QRF_ESTIMATORS,
                # The FRS reference forest (microcosm#840) grows the fixture's
                # estimator count too.
                reference_model={
                    **stage1.parameters["reference_model"],
                    "n_estimators": _QRF_ESTIMATORS,
                },
            )
            stage = _replace_operation(
                stage,
                "fit_weighted_qrf_stage2",
                n_estimators=_QRF_ESTIMATORS,
            )
        stages.append(stage)
    if len(stages) != UK_FIXTURE_STAGE_COUNT:
        raise RuntimeError(
            f"Expected {UK_FIXTURE_STAGE_COUNT} UK fixture stages, got {len(stages)}."
        )
    return tuple(stages)


def _normalization_markdown() -> str:
    count = sum(len(columns) for columns in _NORMALIZED_STRING_COLUMNS.values())
    lines = [
        "# UK spine parity string normalization",
        "",
        f"The unchanged legacy transforms retain these {count} textual table columns as",
        "pandas `object`. The frozen graph dtype token `string` is specified by",
        'interface-freeze amendment 10 as pandas `StringDtype(storage="python")`.',
        "Before computing the legacy oracle's `uk_frame_content_identity` (live,",
        "in `legacy_oracle_identity`), exactly this audited surface is cast to that",
        "dtype. No values, row order, column order, weights, strata, mass records,",
        "or metadata change.",
        "",
    ]
    for entity, columns in _NORMALIZED_STRING_COLUMNS.items():
        lines.append(f"- `{entity}`: " + ", ".join(f"`{name}`" for name in columns))
    lines.append("")
    return "\n".join(lines)


def _normalize_legacy_strings(frame: Frame) -> Frame:
    tables = {entity: frame.table(entity).copy(deep=True) for entity in frame.entities}
    audited = {
        (entity, column)
        for entity, columns in _NORMALIZED_STRING_COLUMNS.items()
        for column in columns
    }
    legacy_object_strings = {
        (entity, column)
        for entity, table in tables.items()
        for column in table.columns
        if table[column].dtype == object
        and not table[column].dropna().empty
        and table[column].dropna().map(lambda value: isinstance(value, str)).all()
    }
    if legacy_object_strings != audited:
        raise RuntimeError(
            "Legacy object-string audit drifted: "
            f"expected {sorted(audited)}, observed {sorted(legacy_object_strings)}."
        )
    observed: list[tuple[str, str]] = []
    for entity, columns in _NORMALIZED_STRING_COLUMNS.items():
        for column in columns:
            if column not in tables[entity]:
                raise RuntimeError(
                    f"Audited normalization column {entity}.{column} is absent."
                )
            if tables[entity][column].dtype != object:
                raise RuntimeError(
                    f"Audited normalization column {entity}.{column} is "
                    f"{tables[entity][column].dtype}, not legacy object."
                )
            tables[entity][column] = tables[entity][column].astype(
                pd.StringDtype(storage="python")
            )
            observed.append((entity, column))
    expected_order = [
        (entity, column)
        for entity, columns in _NORMALIZED_STRING_COLUMNS.items()
        for column in columns
    ]
    if observed != expected_order or len(observed) != 36:
        raise RuntimeError("The legacy normalization audit is not exactly 36 cells.")
    return Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata.copy(deep=True),
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _write_root_source(root: Path, frame: Frame) -> None:
    graph = uk_spine_graph()
    declared = {
        (owned.entity, owned.column): owned.dtype
        for owned in graph.node("create_uk_frs").outputs
    }
    dtypes: dict[str, dict[str, str]] = {}
    for entity in frame.entities:
        table = frame.table(entity).copy(deep=True)
        dtypes[entity] = {}
        id_column = frame.schema.entity_id_column(entity)
        structural = {id_column}
        if entity == frame.schema.person_entity:
            structural.update(
                frame.schema.membership_column(group)
                for group in frame.schema.group_entities
            )
        for column in table.columns:
            dtype = declared.get((entity, column))
            if dtype is None and column not in structural:
                raise RuntimeError(
                    f"Root transform emitted undeclared cell {entity}.{column}."
                )
            dtypes[entity][column] = "int64" if dtype is None else dtype
        if entity == frame.schema.person_entity:
            table["__stratum__"] = frame.strata.astype(
                pd.StringDtype(storage="python")
            ).array
            dtypes[entity]["__stratum__"] = "string"
        _write_root_csv(root / f"{entity}.csv", table, dtypes[entity])
    _write_json(
        root / "schema.json",
        {
            "schema": {
                "person_entity": frame.schema.person_entity,
                "group_entities": list(frame.schema.group_entities),
                "links": [],
            },
            "dtypes": dtypes,
            "strata_column": "__stratum__",
            "weights": {
                "household": {"kind": frame.weights_for("household").kind.value}
            },
        },
    )
    _write_json(
        root / "weights.json",
        {
            "weights": {
                "household": {"values": frame.weights_for("household").values.tolist()}
            }
        },
    )


def _build_implementations(
    *,
    stages: Mapping[str, SourceStageSpec],
    raw_dir: Path,
    was: pd.DataFrame,
    was_person: pd.DataFrame,
    nts_household: pd.DataFrame,
    nts_individual: pd.DataFrame,
    nts_trip: pd.DataFrame,
    nts_stage: pd.DataFrame,
    nts_ticket: pd.DataFrame,
    nts_vehicle: pd.DataFrame,
    lcfs_household: pd.DataFrame,
    lcfs_person: pd.DataFrame,
    etb: pd.DataFrame,
    aps: pd.DataFrame,
    spi_donor: pd.DataFrame,
    income_targets: HMRCIncomeTargetSet,
    cgt_distribution: HMRCCapitalGainsJointDistribution,
    cgt_parameters: UKCGTPolicyParameters,
    cgt_badr_parameters: UKCGTBADRParameters,
    geographic_clones: int,
    supports: Mapping[str, bytes],
    cgt_asset_type_facts: HMRCCGTAssetTypeFacts | None = None,
    property_rental_facts: HMRCPropertyRentalFacts | None = None,
    property_purchase_targets: UKPropertyPurchaseTargets | None = None,
) -> tuple[dict[str, object], dict[str, Frame]]:
    # The engine refuses a frame carrying another clone count than the
    # spine's, as the graph registry's fixture engine does (microcosm#931).
    engine = PolicyEngineUKEngine(clones=geographic_clones)
    contract = load_uk_take_up_contract()
    root_capture: dict[str, Frame] = {}
    root_transform = UKFRSSpineStageTransform(raw_dir, stage=stages["frs_spine"])

    def capture_root(frame: Frame) -> Frame:
        result = root_transform(frame)
        # Snapshot the root: the next legacy stage (age_tail) rewrites the
        # person table in place, so an aliased capture would carry its ages.
        root_capture["frame"] = Frame(
            {
                entity: result.table(entity).copy(deep=True)
                for entity in result.entities
            },
            result.schema,
            {entity: result.weights_for(entity) for entity in result.weighted_entities},
            result.strata.copy(deep=True),
            mass_log=result.mass_log,
            metadata=dict(result.metadata),
        )
        return result

    implementations: dict[str, object] = {
        "frs_spine": capture_root,
        "frs_relationships": UKFRSRelationshipsStageTransform(
            raw_dir, stage=stages["frs_relationships"]
        ),
        "frs_employment": UKFRSEmploymentStageTransform(
            raw_dir, stage=stages["frs_employment"]
        ),
        "frs_council_tax": UKFRSCouncilTaxStageTransform(
            raw_dir, stage=stages["frs_council_tax"]
        ),
        "frs_disability": UKFRSDisabilityStageTransform(stage=stages["frs_disability"]),
        "frs_education": UKFRSEducationStageTransform(
            raw_dir, stage=stages["frs_education"]
        ),
        "frs_legacy_proxies": UKFRSLegacyProxiesStageTransform(
            raw_dir,
            stage=stages["frs_legacy_proxies"],
            engine=engine,
        ),
        "frs_education_grant_split": UKFRSEducationGrantSplitStageTransform(
            stage=stages["frs_education_grant_split"], engine=engine
        ),
        "frs_take_up": UKFRSTakeUpStageTransform(
            contract=contract, stage=stages["frs_take_up"]
        ),
        "frs_person_draws": UKFRSPersonDrawsStageTransform(
            contract=contract, stage=stages["frs_person_draws"]
        ),
        "frs_household_draws": UKFRSHouseholdDrawsStageTransform(
            contract=contract, stage=stages["frs_household_draws"]
        ),
        # Each clone's area, local authority and fuel-relief flag, drawn on
        # the toy conditioned supports before the draws, its BRMA in
        # frs_brma's place after them, and the SPI copies' own keys and areas
        # (microcosm#931), built as the graph registry's fixture
        # implementations build them.
        "atomic_area_assign": UKAtomicAreaAssignStageTransform(
            stage=stages["atomic_area_assign"], supports=supports
        ),
        "local_authority": UKLocalAuthorityStageTransform(
            stage=stages["local_authority"]
        ),
        "rfdr": UKRFDRStageTransform(stage=stages["rfdr"], supports=supports),
        "area_brma": UKAreaBRMAStageTransform(stage=stages["area_brma"], engine=engine),
        "spi_copy_areas": UKSPICopyAreasStageTransform(
            stage=stages["spi_copy_areas"], engine=engine, supports=supports
        ),
        # The fixture is a sampled rung, as its SPI stages are, so the
        # private rents take the sampled rung's region rule (microcosm#931).
        "private_rent": UKPrivateRentStageTransform(
            stage=stages["private_rent"], sampled_rung=True
        ),
        # Each clone's council tax at its local authority's committed Band D
        # over the expected Band D of its draw cell on the toy supports, just
        # before the WAS chain (microcosm#931), built as the graph registry's
        # fixture implementations build it.
        "council_tax_localise": UKCouncilTaxLocaliseStageTransform(
            stage=stages["council_tax_localise"], supports=supports
        ),
        "was_wealth": UKWASWealthStageTransform(
            stage=stages["was_wealth"], engine=engine, donor=was
        ),
        "was_lisa": UKWASLISAStageTransform(
            stage=stages["was_lisa"],
            engine=engine,
            donor_household=was,
            donor_person=was_person,
        ),
        "isa_subscriptions": UKISASubscriptionsStageTransform(
            stage=stages["isa_subscriptions"],
            engine=engine,
            donor_household=was,
            donor_person=was_person,
        ),
        "pip_points": UKPIPPointsStageTransform(stage=stages["pip_points"]),
        "trading_allowance_receipts": UKTradingAllowanceReceiptsStageTransform(
            stage=stages["trading_allowance_receipts"]
        ),
        "company_cars": UKCompanyCarsStageTransform(
            stage=stages["company_cars"],
            engine=engine,
            donor_person=was_person,
        ),
        "nts_bus_travel": UKNTSBusTravelStageTransform(
            stage=stages["nts_bus_travel"],
            engine=engine,
            nts_household=nts_household,
            nts_individual=nts_individual,
            nts_trip=nts_trip,
            nts_stage=nts_stage,
            nts_ticket=nts_ticket,
        ),
        "regional_property_uprating": UKRegionalPropertyUpratingStageTransform(
            stage=stages["regional_property_uprating"]
        ),
        "property_components": UKPropertyComponentsStageTransform(
            stage=stages["property_components"],
            spi_tab_path=raw_dir.parent / "spi_donor.csv",
            donor_table=spi_donor,
            facts=property_rental_facts,
        ),
        "property_purchases": UKPropertyPurchasesStageTransform(
            stage=stages["property_purchases"],
            targets=property_purchase_targets,
        ),
        "lcfs_consumption": UKLCFSConsumptionStageTransform(
            stage=stages["lcfs_consumption"],
            engine=engine,
            lcfs_household=lcfs_household,
            lcfs_person=lcfs_person,
            nts_household=nts_household,
            nts_vehicle=nts_vehicle,
        ),
        "etb_vat": UKETBVATStageTransform(
            stage=stages["etb_vat"], engine=engine, donor=etb
        ),
        "etb_services": UKETBServicesStageTransform(
            stage=stages["etb_services"], engine=engine, donor=etb
        ),
        "frs_hmrc_spine_leaves": UKFRSHMRCSpineLeavesStageTransform(
            raw_dir, stage=stages["frs_hmrc_spine_leaves"]
        ),
        "frs_annual_income_spells": UKFRSAnnualIncomeStageTransform(
            raw_dir, stage=stages["frs_annual_income_spells"]
        ),
        # The fixture is one FRS year, so the year ager returns its frame
        # unchanged (microcosm#1765).
        "frs_year_aging": UKFRSYearAgingStageTransform(stage=stages["frs_year_aging"]),
        "scottish_council_tax_level": UKScottishCouncilTaxLevelStageTransform(
            stage=stages["scottish_council_tax_level"]
        ),
        # Every stage that reads the raw FRS tabs runs before the clones
        # exist: geographic_expand gives every household geographic_clones
        # clones, and geographic_identity keys each one (microcosm#931).
        "geographic_expand": UKGeographicExpandStageTransform(
            stage=stages["geographic_expand"], clones=geographic_clones
        ),
        "geographic_identity": UKGeographicIdentityStageTransform(
            stage=stages["geographic_identity"]
        ),
        "spi_support_channel": UKSPISupportChannelStageTransform(
            stage=stages["spi_support_channel"],
            sample_fraction=_SPI_SAMPLE_FRACTION,
        ),
        "spi_income_band_donors": UKSPIIncomeBandDonorStageTransform(
            raw_dir.parent / "spi_donor.csv",
            stage=stages["spi_income_band_donors"],
            sample_fraction=_SPI_SAMPLE_FRACTION,
            donor_table=spi_donor,
        ),
        "hmrc_spi_income_spine": UKSPIIncomeSpineStageTransform(
            raw_dir.parent / "spi_donor.csv",
            raw_dir.parent / "hmrc_income_targets.json",
            stage=stages["hmrc_spi_income_spine"],
            qrf_estimators=_QRF_ESTIMATORS,
            donor_sample_size=_SPI_DONOR_SAMPLE_SIZE,
            sampled_rung=True,
            donor_table=spi_donor,
            source_targets=income_targets,
        ),
        "spi_employment_shell": UKSPIEmploymentShellStageTransform(
            stage=stages["spi_employment_shell"], boosted_max_iter=_QRF_ESTIMATORS
        ),
        "aps_occupation": UKAPSOccupationStageTransform(
            stage=stages["aps_occupation"],
            donor=aps,
            boosted_max_iter=_QRF_ESTIMATORS,
        ),
        # The Great Britain copies' bills at their region's expected Band D
        # on the toy supports, at the committed 2024-25 Band D (microcosm#931),
        # built as the graph registry's fixture implementations build it.
        "spi_housing_shell": UKSPIHousingShellStageTransform(
            stage=stages["spi_housing_shell"],
            supports=supports,
            n_estimators=_QRF_ESTIMATORS,
        ),
        "uc_reporter_redraw": UKUCReporterRedrawStageTransform(
            stage=stages["uc_reporter_redraw"], engine=engine
        ),
        "spi_benefit_coherence": UKSPIBenefitCoherenceStageTransform(
            stage=stages["spi_benefit_coherence"], contract=contract
        ),
        "uc_capital_coherence": UKUCCapitalCoherenceStageTransform(
            stage=stages["uc_capital_coherence"]
        ),
        "uc_limited_capability": UKUCLimitedCapabilityStageTransform(
            stage=stages["uc_limited_capability"], engine=engine
        ),
        "uc_housing_costs_claim": UKUCHousingCostsClaimStageTransform(
            stage=stages["uc_housing_costs_claim"], engine=engine
        ),
        "uc_new_claimant_draw": UKUCNewClaimantDrawStageTransform(
            stage=stages["uc_new_claimant_draw"], engine=engine
        ),
        "uc_take_up": UKUCTakeUpStageTransform(
            stage=stages["uc_take_up"], engine=engine
        ),
        "uc_legacy_closure_take_up": UKLegacyClosureTakeUpStageTransform(
            stage=stages["uc_legacy_closure_take_up"]
        ),
        "pension_credit_take_up": UKPensionCreditTakeUpStageTransform(
            stage=stages["pension_credit_take_up"], engine=engine
        ),
        "tv_licence_holding": UKTVLicenceHoldingStageTransform(
            stage=stages["tv_licence_holding"], engine=engine
        ),
        "child_benefit_take_up": UKChildBenefitTakeUpStageTransform(
            stage=stages["child_benefit_take_up"], engine=engine
        ),
        "carers_allowance_take_up": UKCarersAllowanceTakeUpStageTransform(
            stage=stages["carers_allowance_take_up"],
            engine=engine,
            contract=contract,
        ),
        "uc_deduction_attributes": UKUCDeductionAttributesStageTransform(
            stage=stages["uc_deduction_attributes"]
        ),
        # The high-value copies' own keys and areas on the toy supports, and
        # their council tax at the committed Band D (microcosm#931).
        "high_value_home_support": UKHighValueHomeSupportStageTransform(
            stage=stages["high_value_home_support"],
            engine=engine,
            supports=supports,
        ),
        "cgt_support_split": UKCGTSupportSplitStageTransform(
            stage=stages["cgt_support_split"],
            distribution=cgt_distribution,
            parameters=cgt_parameters,
        ),
        "cgt_incidence_clone": UKCGTIncidenceCloneStageTransform(
            stage=stages["cgt_incidence_clone"]
        ),
        "hmrc_cgt_gains_spine": uk_cgt_spine_stage_transform(
            stages["hmrc_cgt_gains_spine"],
            distribution=cgt_distribution,
            parameters=cgt_parameters,
        ),
        "cgt_incidence_anchor": UKCGTIncidenceAnchorStageTransform(
            stage=stages["cgt_incidence_anchor"], parameters=cgt_parameters
        ),
        "cgt_residential_split": UKCGTResidentialSplitStageTransform(
            stage=stages["cgt_residential_split"],
            facts=cgt_asset_type_facts,
            parameters=cgt_parameters,
        ),
        "hmrc_cgt_asset_type_spine": UKCGTAssetTypeStageTransform(
            stage=stages["hmrc_cgt_asset_type_spine"],
            facts=cgt_asset_type_facts,
            parameters=cgt_parameters,
            badr_parameters=cgt_badr_parameters,
        ),
        "salary_sacrifice": UKSalarySacrificeStageTransform(
            stage=stages["salary_sacrifice"]
        ),
        "student_loans": UKStudentLoansStageTransform(
            stage=stages["student_loans"], calibration_year=2025
        ),
        "private_school_attendance": UKPrivateSchoolAttendanceStageTransform(
            stage=stages["private_school_attendance"],
            engine=engine,
            calibration_year=2025,
        ),
        "childcare_copy_take_up": UKChildcareCopyTakeUpStageTransform(
            contract=contract, stage=stages["childcare_copy_take_up"]
        ),
        "age_tail": UKAgeTailStageTransform(stage=stages["age_tail"]),
    }
    return implementations, root_capture


def _given_copied_tables(
    implementation: Callable[[Frame], Frame],
) -> Callable[[Frame], Frame]:
    """``implementation``, run on one copy of each column of its input frame.

    ``uk_national_frame`` shares the columns it is given, so a stage of the
    legacy plan would otherwise read the block layout the stage before it left.
    The graph gives each of its stages ``copy_table`` copies
    (``graph_kernels._minimal_frame``), and NumPy can round a sum of products
    differently from one layout to another, so the legacy stages get them too.
    """

    def run_on_copies(frame: Frame) -> Frame:
        return implementation(
            Frame.adopt(
                {entity: copy_table(frame.table(entity)) for entity in frame.entities},
                frame.schema,
                {
                    entity: frame.weights_for(entity)
                    for entity in frame.weighted_entities
                },
                copy_series(frame.strata),
                mass_log=frame.mass_log,
                metadata=frame.metadata,
            )
        )

    return run_on_copies


def _run_legacy_plan(
    stages: Iterable[SourceStageSpec],
    implementations: Mapping[str, Callable[[Frame], Frame]],
) -> Frame:
    """Run the legacy StagePlan oracle and return its final frame."""

    stages = tuple(stages)
    committed = load_country_spec("uk")
    fixture_spec = replace(
        committed,
        sources=SourceManifest(
            country="uk",
            version=1,
            policy="Hermetic real-transform H2 parity fixture.",
            stages=stages,
        ),
        geography_spine=None,
    )
    plan = country_stage_plan(
        fixture_spec,
        {
            name: _given_copied_tables(implementation)
            for name, implementation in implementations.items()
        },
    )
    # Pandas 3 infers its transitional ``str`` dtype for text by default;
    # the legacy spine contract predates that switch and its physical text
    # surface is object. Preserve that legacy side of the comparison; the
    # one explicit interface normalization happens in
    # ``_normalize_legacy_strings``.
    with pd.option_context("future.infer_string", False):
        final, records = plan.run(uk_frs_spine_seed_frame())
    expected_stage_names = tuple(stage.stage for stage in stages)
    if tuple(record.stage for record in records) != expected_stage_names:
        raise RuntimeError(
            f"The legacy fixture StagePlan did not execute all {UK_FIXTURE_STAGE_COUNT} stages."
        )
    return final


def legacy_oracle_frame(fixture: Path) -> Frame:
    """The legacy oracle's final frame on the fixture, computed live.

    Rebuilds the same transforms the graph's UK registry reconstructs from
    ``fixture/sources``, runs them through the legacy StagePlan in this
    process, root included, and applies the one string normalization the
    fixture documents. The content identity is a byte-exact fingerprint of
    every cell, and the root transform's household weights differ by one ulp
    between machines (2026-09-02: two of 135 fixture households on x86 versus
    the Mac that wrote the capture), so parity is asserted against this live
    frame, with the graph deriving its root the same way, never against a
    pinned string or the captured root.
    """

    from microcosm.build.uk_runtime.graph_kernels import fixture_stage_plan_inputs

    stages, implementations = fixture_stage_plan_inputs(fixture / "sources")
    return _normalize_legacy_strings(_run_legacy_plan(stages, implementations))


def legacy_oracle_identity(fixture: Path) -> str:
    """``uk_frame_content_identity`` of :func:`legacy_oracle_frame`."""

    return uk_frame_content_identity(legacy_oracle_frame(fixture))


def generate(output: Path) -> None:
    """Write all deterministic H2 artifacts beneath ``output``."""

    output.mkdir(parents=True, exist_ok=True)
    sources = output / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    raw_dir = sources / "frs_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    frs_artifacts = _write_frs_raw(raw_dir)
    stages = _fixture_stages(frs_artifacts)
    stage_map = {stage.stage: stage for stage in stages}

    was = _was_donor()
    was_person = _was_person_donor()
    nts_household, nts_individual, nts_trip, nts_stage, nts_ticket = _nts_donors()
    nts_vehicle = _nts_vehicles(nts_household)
    lcfs_household, lcfs_person = _lcfs_donors()
    etb = _etb_donor()
    aps = _aps_donor()
    spi_donor = _spi_donor()
    _write_csv(sources / "was.csv", was)
    _write_csv(sources / "was_person.csv", was_person)
    _write_csv(sources / "nts_household.csv", nts_household)
    _write_csv(sources / "nts_individual.csv", nts_individual)
    _write_csv(sources / "nts_trip.csv", nts_trip)
    _write_csv(sources / "nts_stage.csv", nts_stage)
    _write_csv(sources / "nts_ticket.csv", nts_ticket)
    _write_csv(sources / "nts_vehicle.csv", nts_vehicle)
    _write_csv(sources / "lcfs_household.csv", lcfs_household)
    _write_csv(sources / "lcfs_person.csv", lcfs_person)
    _write_csv(sources / "etb.csv", etb)
    _write_csv(sources / "aps.csv", aps)
    _write_csv(sources / "spi_donor.csv", spi_donor)
    # The toy conditioned supports, read back as the graph registry's fixture
    # implementations read them (microcosm#931).
    support_inputs = _write_supports(sources)
    supports = {
        system: (sources / support_inputs[source_id]).read_bytes()
        for system, source_id in FIXTURE_SUPPORT_INPUTS.items()
    }

    income_targets = _hmrc_income_targets(Path("synthetic-hmrc.ods"))
    cgt_distribution = _cgt_distribution()
    cgt_parameters = uk_cgt_policy_parameters("2024")
    cgt_badr_parameters = uk_cgt_badr_parameters("2024")
    _write_json(
        sources / "hmrc_income_targets.json", _hmrc_target_payload(income_targets)
    )
    _write_json(
        sources / "cgt_distribution.json",
        _cgt_distribution_payload(cgt_distribution),
    )

    build_kwargs = dict(
        stages=stage_map,
        raw_dir=raw_dir,
        was=was,
        was_person=was_person,
        nts_household=nts_household,
        nts_individual=nts_individual,
        nts_trip=nts_trip,
        nts_stage=nts_stage,
        nts_ticket=nts_ticket,
        nts_vehicle=nts_vehicle,
        lcfs_household=lcfs_household,
        lcfs_person=lcfs_person,
        etb=etb,
        aps=aps,
        spi_donor=spi_donor,
        income_targets=income_targets,
        cgt_distribution=cgt_distribution,
        cgt_parameters=cgt_parameters,
        cgt_badr_parameters=cgt_badr_parameters,
        geographic_clones=_GEOGRAPHIC_CLONES,
        supports=supports,
    )
    # The PRIS facts are sized to the frame property_components reads and the
    # asset-type facts to the frame the amounts redraw and the anchor leave,
    # so run the oracle up to each stage once, derive the facts, and only then
    # run the full plan on fresh transforms.
    implementations, _ = _build_implementations(**build_kwargs)
    stage_names = [stage.stage for stage in stages]
    prefix = stages[: stage_names.index("property_components")]
    prefix_names = {stage.stage for stage in prefix}
    before_receipts = _run_legacy_plan(
        prefix,
        {name: impl for name, impl in implementations.items() if name in prefix_names},
    )
    property_rental_facts = _property_rental_facts(before_receipts)
    _write_json(
        sources / "property_rental_facts.json",
        _property_rental_facts_payload(property_rental_facts),
    )
    build_kwargs["property_rental_facts"] = property_rental_facts
    implementations, _ = _build_implementations(**build_kwargs)
    # The purchase targets are sized to the frames property_purchases reads:
    # the fixture's own, and the after-merge H2 suite's, whose every clone the
    # stage fits on its own (microcosm#1815).
    prefix = stages[: stage_names.index("property_purchases")]
    prefix_names = {stage.stage for stage in prefix}
    suite_implementations, _ = _build_implementations(
        **{**build_kwargs, "geographic_clones": H2_SUITE_CLONES}
    )
    before_purchases = [
        _run_legacy_plan(
            prefix,
            {name: impl for name, impl in plan.items() if name in prefix_names},
        )
        for plan in (implementations, suite_implementations)
    ]
    property_purchase_targets = _property_purchase_targets(before_purchases)
    _write_json(
        sources / "property_purchase_targets.json",
        property_purchase_targets.payload(),
    )
    build_kwargs["property_purchase_targets"] = property_purchase_targets
    implementations, _ = _build_implementations(**build_kwargs)
    prefix = stages[: stage_names.index("cgt_residential_split")]
    prefix_names = {stage.stage for stage in prefix}
    after_redraw = _run_legacy_plan(
        prefix,
        {name: impl for name, impl in implementations.items() if name in prefix_names},
    )
    cgt_asset_type_facts = _cgt_asset_type_facts(
        after_redraw, cgt_parameters, cgt_badr_parameters
    )
    _write_json(
        sources / "cgt_asset_type_facts.json",
        _cgt_asset_type_facts_payload(cgt_asset_type_facts),
    )
    implementations, root_capture = _build_implementations(
        **build_kwargs, cgt_asset_type_facts=cgt_asset_type_facts
    )
    final = _run_legacy_plan(stages, implementations)
    try:
        root_frame = root_capture["frame"]
    except KeyError as error:
        raise RuntimeError("The FRS root transform did not execute.") from error
    _write_root_source(sources, root_frame)

    descriptor = {
        "schema_version": "uk-spine-parity-fixture.v1",
        "description": (
            "Data-only inputs for reconstructing the current UK stage "
            "transforms used by the legacy StagePlan oracle."
        ),
        "stages": {stage.stage: _stage_payload(stage) for stage in stages},
        "config": {
            "spi_sample_fraction": _SPI_SAMPLE_FRACTION,
            "spi_donor_sample_size": _SPI_DONOR_SAMPLE_SIZE,
            "qrf_estimators": _QRF_ESTIMATORS,
            "student_loans_calibration_year": 2025,
            "geographic_clones": _GEOGRAPHIC_CLONES,
        },
        "inputs": {
            "frs_raw": "frs_raw",
            "was": "was.csv",
            "was_person": "was_person.csv",
            "nts_household": "nts_household.csv",
            "nts_individual": "nts_individual.csv",
            "nts_trip": "nts_trip.csv",
            "nts_stage": "nts_stage.csv",
            "nts_ticket": "nts_ticket.csv",
            "nts_vehicle": "nts_vehicle.csv",
            "lcfs_household": "lcfs_household.csv",
            "lcfs_person": "lcfs_person.csv",
            "etb": "etb.csv",
            "aps": "aps.csv",
            "spi_donor": "spi_donor.csv",
            "hmrc_income_targets": "hmrc_income_targets.json",
            "cgt_distribution": "cgt_distribution.json",
            "cgt_asset_type_facts": "cgt_asset_type_facts.json",
            "property_rental_facts": "property_rental_facts.json",
            "property_purchase_targets": "property_purchase_targets.json",
            # The toy conditioned supports, under the ids sources.yaml
            # declares the conditioned supports by (microcosm#931).
            **support_inputs,
        },
        "cgt_parameters": cgt_parameters.__dict__,
        "cgt_badr_parameters": cgt_badr_parameters.__dict__,
    }
    _write_json(sources / "fixture.json", descriptor)

    graph = uk_spine_graph(geographic_clones=_GEOGRAPHIC_CLONES)
    (output / "uk_spine.json").write_text(graph_to_json(graph) + "\n", encoding="utf-8")
    # Reported, never pinned: the identity is machine-specific (see
    # ``legacy_oracle_identity``), so the acceptance test computes it live.
    print(
        "legacy oracle identity on this machine: "
        + uk_frame_content_identity(_normalize_legacy_strings(final))
    )
    (output / "NORMALIZATION.md").write_text(
        _normalization_markdown(), encoding="utf-8"
    )
    (output / "PRODUCED_BY.txt").write_text(
        "tools/graph_uk_spine_fixture.py; current legacy StagePlan oracle "
        "with parsed private-source seams. The acceptance "
        "test runs both sides from frs_raw in-process (root weights differ "
        "by one ulp between machines); the captured root tables serve the "
        "unbound registry's data-only CREATE path.\n",
        encoding="utf-8",
    )


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=_DEFAULT_OUTPUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "regenerate into a temporary directory and fail if any file differs "
            "from, or is missing in, --output"
        ),
    )
    return parser.parse_args(argv)


def _differing_files(generated: Path, committed: Path) -> list[str]:
    """The relative paths whose bytes differ, or which one side lacks."""

    def files(root: Path) -> dict[str, Path]:
        return {
            path.relative_to(root).as_posix(): path
            for path in root.rglob("*")
            if path.is_file()
        }

    new, old = files(generated), files(committed)
    return sorted(
        path
        for path in new.keys() | old.keys()
        if path not in new
        or path not in old
        or new[path].read_bytes() != old[path].read_bytes()
    )


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    output = args.output.resolve()
    if not args.check:
        generate(output)
        return 0
    # The fixture does not depend on where it is written, so a fresh copy in a
    # scratch directory must equal the committed one byte for byte.
    with tempfile.TemporaryDirectory() as scratch:
        generated = Path(scratch) / output.name
        generate(generated)
        differing = _differing_files(generated, output)
    for path in differing:
        print(f"differs: {path}")
    if differing:
        print(f"{len(differing)} file(s) differ from {output}")
        return 1
    print(f"{output} regenerates byte-identically")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

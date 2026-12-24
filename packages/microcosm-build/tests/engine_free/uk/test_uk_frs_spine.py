from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import signal
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.country_spec import country_stage_plan, load_country_spec
from microcosm.build.logbook import load_spool_rows
from microcosm.build.observation import StageObservation
from microcosm.build.source_manifest import SourceManifest, SourceStageSpec
from microcosm.build.stage_evidence import snapshot_stage_evidence
from microcosm.build.staging_v2 import validate_v2_bundle
from microcosm.build.uk_runtime import (
    frs_disability,
    frs_education_grants,
    frs_legacy_proxies,
    frs_spine,
    frs_take_up,
    rowwise_staging,
    spine_build,
)
from microcosm.build.uk_runtime.birth_month import (
    UK_BIRTH_MONTH_COLUMN,
    uk_months_since_last_birthday,
)
from microcosm.build.uk_runtime.content_identity import uk_frame_content_identity
from microcosm.build.uk_runtime.frs_council_tax import (
    FRS_COUNCIL_TAX_OUTPUT_COLUMNS,
    frs_council_tax_operations,
)
from microcosm.build.uk_runtime.frs_disability import CARER_LINK_PARAMETERS
from microcosm.build.uk_runtime.frs_relationships import (
    FRS_RELATIONSHIPS_OUTPUT_COLUMNS,
    frs_relationships_operation_parameters,
)
from microcosm.build.uk_runtime.frs_spine import (
    BENEFIT_CODES,
    BENEFIT_RECIPIENT_RULE,
    BSP_MONTHLY_RATES,
    FRS_AREA_CONDITIONING_COLUMNS,
    FRS_CARE_HELPER_BIT,
    FRS_CARE_OUTSIDE_BIT,
    FRS_CARE_RECIPIENTS_COLUMN,
    FRS_COMPANY_CAR_CARRIER_COLUMNS,
    FRS_COMPANY_CAR_FUEL_CODES,
    FRS_COMPANY_CAR_FUEL_ELECTRIC,
    FRS_COMPANY_CAR_FUEL_HYBRID,
    FRS_COMPANY_CAR_PRICE_BAND_BOUNDS,
    FRS_COMPANY_CAR_PRICE_BAND_OPEN,
    FRS_COMPANY_CAR_PRICE_BANDS,
    FRS_CONDITION_LIMITS_COLUMN,
    FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
    FRS_IMD_DECILE_COLUMN,
    FRS_IMD_DECILE_COLUMN_BY_NATION,
    FRS_IMD_DECILE_UNOBSERVED,
    FRS_IMD_DECILES,
    FRS_SPINE_TABLES,
    FRS_UC_CARER_ELEMENT_COLUMN,
    FRS_UC_CLAIM_MONTHS_COLUMN,
    FRS_UC_CLAIM_MONTHS_NOT_LINKED,
    FRS_UC_HOUSING_ELEMENT_COLUMN,
    FRS_UC_LCW_STATUS_COLUMN,
    OUTPUT_COLUMNS,
    OWNER_MANAGER_COLUMNS,
    REGION_MAP,
    SCOTTISH_WATER_CHARGES_REDUCTION_RECIPIENT_SHARE,
    UC_CAPITAL_UNAVAILABLE,
    WEEKS_IN_YEAR,
    WPA_WEEKLY_RATE,
    UKFRSSpineStageTransform,
    _add_benefits,
    access_fund_annual,
    benefits_by_recipient,
    build_uk_frs_spine_frame,
    completed_months,
    frs_care_recipients,
    frs_claimant_or_partner,
    frs_condition_limits_activities,
    frs_council_tax_band,
    frs_council_tax_band_observed,
    frs_dwp_carer_care_hours,
    frs_imd_decile,
    frs_lcwra_proxy,
    frs_uc_carer_element,
    frs_uc_claim_months,
    frs_uc_housing_element_status,
    frs_uc_lcw_status,
    parse_frs_uc_claim_start,
    scottish_water_and_sewerage_weekly,
    uc_gainful_self_employment,
    uc_trade_years,
    uk_frs_spine_seed_frame,
)
from microcosm.build.uk_runtime.national_frame import (
    load_uk_national_frame,
    uk_household_weight_kind,
    uk_national_frame,
    uk_time_period,
    validate_uk_national_frame,
)
from microcosm.build.uk_runtime.spi_support import (
    SPI_SYNTHETIC_SUPPORT_CHANNEL,
    create_uk_spi_support_tables,
    support_channel_column,
    support_source_id_column,
)
from microcosm.build.uk_runtime.uc_relationships import frs_uc_claimant_mask
from microcosm.frame import Frame, WeightKind, engine_tables
from test_support.microcosm_build.telemetry import (
    started_step_ends,
    steps_without_figures,
)

# The driver lives in the package now; ``tools/build_uk_frs_spine.py`` is a
# shim over it. Each test still executes its own module copy so per-test
# monkeypatches never leak through the shared import.
_TOOL_PATH = Path(spine_build.__file__)


#: The fixture households' interview date, 15 October 2024, as a SAS date.
_FIXTURE_INTERVIEW_SAS_DATE = 23664


def _load_tool():
    spec = importlib.util.spec_from_file_location("build_uk_frs_spine", _TOOL_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register the copy before executing it (the documented recipe for
    # importing a source file by path): ``dataclass`` resolves the driver's
    # string annotations through ``sys.modules[cls.__module__]``, and each
    # test's fresh copy replaces the previous one under this private name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _stored_stage_evidence(*, stage_names, implementations) -> dict[str, object]:
    """The sidecar's ``stage_evidence`` block from per-stage stored snapshots.

    Mirrors ``spine_sidecar_evidence`` over ``snapshot_stage_evidence``: the
    driver no longer collects from live objects, it reads what each kernel
    stored. Only the executed stages are consulted, exactly as each kernel
    snapshots its own transform after it has run.
    """

    documents = {
        stage: snapshot_stage_evidence(stage, implementations[stage])
        for stage in stage_names
        if stage in implementations
    }
    return {
        stage: document["evidence"]
        for stage, document in documents.items()
        if document["evidence"] is not None
    }


def _stored_fit_weight_records(
    *, stage_names, implementations
) -> dict[str, list[dict[str, str]]]:
    """The sidecar's ``fit_weight_records`` block from per-stage stored snapshots."""

    documents = {
        stage: snapshot_stage_evidence(stage, implementations[stage])
        for stage in stage_names
        if stage in implementations
    }
    return {
        stage: document["fit_weight_records"]
        for stage, document in documents.items()
        if "fit_weight_records" in document
    }


def test_stage_observer_reports_to_emitter_and_staging_bundle_independently() -> None:
    tool = _load_tool()
    bundle_calls = []
    emitter_calls = []

    class RecordingBundle:
        def stage(self, stage_id: str, **payload: object) -> None:
            bundle_calls.append((stage_id, payload))

    class RecordingEmitter:
        def transition_stage(self, stage_id: str, **payload: object) -> None:
            emitter_calls.append((stage_id, payload))

    observer = tool._stage_observer(RecordingBundle(), RecordingEmitter())
    observer(
        StageObservation(
            stage_id="frs_spine",
            status="completed",
            elapsed_seconds=1.25,
            produced_column_count=4,
            entity_row_counts={"household": 2},
        )
    )

    details = {
        "elapsed_seconds": 1.25,
        "entity_row_counts": {"household": 2},
        "produced_column_count": 4,
    }
    assert bundle_calls == [
        (
            "frs_spine",
            {
                "event_status": "completed",
                **details,
            },
        )
    ]
    assert emitter_calls == [("frs_spine", {"status": "completed", **details})]


def _write_tab(root: Path, table: str, rows: list[dict[str, object]]) -> None:
    path = root / f"{table}.tab"
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


#: Bereavement Support Payment's standard rate, GBP 100 a month, weekly.
_BSP_STANDARD_WEEKLY = 100 * 12 / 52


def _fixture_tables() -> dict[str, list[dict[str, object]]]:
    household_2 = {
        "SERNUM": 2,
        "GROSS4": 20.0,
        "GVTREGNO": 1,
        "HRPNUM": 1,
        "PTENTYP2": 5,
        "TYPEACC": 1,
        "BEDROOM6": 3,
        "CTANNUAL": 1000.0,
        # Someone in the household pays council tax (CTPAID 1).
        "CTPAID": 1,
        "CTBAND": 4,
        "CTDISC": 2,
        "CT25D50D": "",
        "CTREB": 2,
        "CTREBAMT": 2.0,
        "ADULTH": 1,
        # CWATAMT/CSEWAMT are retired in FRS 2024-25: the headers survive but
        # carry no data at all, so the fixture leaves them blank exactly as the
        # real tab does. CWATAMT1/CSEWAMT1 are their Scotland-only successors.
        "CSEWAMT": "",
        "CWATAMTD": 0.0,
        "CWATAMT1": "",
        "CSEWAMT1": "",
        "WATSEWRT": 3.0,
        "NIRATLIA": 4.0,
        "RT2REBAM": 0.0,
        "HHRENT": 5.0,
        "SUBRENT": 6.0,
        "TENTYP2": 5,
        "MORTINT": 7.0,
        "STRUINS": 8.0,
        **{f"CHRGAMT{i}": float(i) for i in range(1, 10)},
        # 15 October 2024 as a SAS date (days since 1 January 1960).
        "INTDATE": float(_FIXTURE_INTERVIEW_SAS_DATE),
        # A conventional household (HHSTAT 1), not a shared one.
        "HHSTAT": 1,
        # Each nation's IMD decile variable; a household has its own nation's
        # (England here) and the others blank (microcosm#931).
        "IMDE": 3,
        "IMDW": "",
        "IMDS": "",
        "IMDN": "",
    }
    household_1 = {
        **household_2,
        "SERNUM": 1,
        "GROSS4": 10.0,
        "GVTREGNO": 12,
        "HRPNUM": 1,
        "PTENTYP2": 6,
        "TYPEACC": 4,
        "BEDROOM6": 2,
        "IMDE": "",
        "IMDS": 7,
        "CTANNUAL": -1.0,
        "CTBAND": 2,
        "CTDISC": 1,
        "CT25D50D": 1,
        "CTREB": 1,
        "CTREBAMT": 1.0,
        "CSEWAMT": "",
        "CWATAMTD": 3.0,
        "CWATAMT1": 4.0,
        "CSEWAMT1": 5.0,
        "WATSEWRT": 99.0,
        "NIRATLIA": -1.0,
        "RT2REBAM": 5.0,
        "HHRENT": 6.0,
        "SUBRENT": 0.0,
        "MORTINT": 8.0,
        "STRUINS": 9.0,
    }
    adult_1 = {
        "SERNUM": 1,
        "BENUNIT": 1,
        "PERSON": 1,
        "AGE80": 0,
        "AGE": 40,
        "SEX": 1,
        "TOTHOURS": 40,
        # HOURTOT 5 = 35-49 hours of care a week (#882).
        "HOURTOT": 5,
        # No long-standing illness, so CONDIT is blank (PolicyEngine/microcosm#1663).
        "HEALTH1": 2,
        "CONDIT": "",
        "HRPID": 1,
        "UPERSON": 1,
        # #791 household grid: the HRP carries a blank relhrp and the parent
        # code toward person 2 (the child).
        "RELHRP": "",
        **{f"R{index:02d}": "" for index in range(1, 15)},
        "R02": 7,
        "MARITAL": 1,
        "EMPSTATI": 5,
        "SAMESIT": 1,
        **{f"SDEMP{month:02d}": 5 for month in range(1, 13)},
        "SRENTAMT": "",
        # CVPAY below is rent paid to the householder as a lodger (CONVBL 2).
        "CONVBL": 2,
        "MJOBSECT": 1,
        "SIC": 84,
        "SOC2020": 4000,
        "FTED": 2,
        "TYPEED2": 0,
        "EDUCQUAL": 17,
        "TRAINEE": 2,
        "EMAAMT": 0.0,
        "CHEMAAMT": 0.0,
        "INEARNS": 10.0,
        "SEINCAM2": 3.0,
        "MNTUS1": 2,
        "MNTUSAM1": 1.0,
        "MNTAMT1": 9.0,
        "MNTAMT2": 2.0,
        # CVPAY is rent a boarder or lodger pays, so it is never their income.
        "CVPAY": 1.0,
        "ROYYR1": 2.0,
        "RENTPROF": 1,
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
        "PAREAMT": 13.0,
        # The last alimony was not the usual amount (ALIUS 2): ALUAMT counts.
        "ALIUS": 2,
        "ALUAMT": 3.0,
        "ALIAMT": 4.0,
        "REDAMT": 100.0,
        "SLREPAMT": 2.0,
        # A repayer answers no to SLOS; EDUCLEFT dates the course (#868).
        "SLOS": 2,
        "EDUCLEFT": 21,
        "SSPADJ": 1.0,
        "SMPADJ": 0.5,
        "SPPADJ": 0.25,
        "TUBORR": 500.0,
        "ACCSSAMT": 1.0,
        "ACCSSPD": 52.0,
        "GRTDIR1": 2.0,
        "GRTDIR2": 3.0,
        # heartval is on the adult tape too; the three school columns are not.
        "HEARTVAL": 5.0,
    }
    adult_2 = {
        **adult_1,
        "SERNUM": 2,
        "PERSON": 1,
        "SEX": 2,
        "HRPID": 1,
        "R02": "",
        "HOURTOT": "",
    }
    child_1 = {
        "SERNUM": 1,
        "BENUNIT": 1,
        "PERSON": 2,
        "AGE80": 0,
        "AGE": 8,
        "SEX": 2,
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
        "CHEARNS": 0.0,
    }
    return {
        "adult": [adult_2, adult_1],
        "child": [child_1],
        "benunit": [
            {
                "SERNUM": 2,
                "BENUNIT": 1,
                "FAMTYPB2": 5,
                "DEPCHLDB": 0,
                "TOTCAPB4": 222.0,
                "HBOTHAMT": 0.0,
            },
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "FAMTYPB2": 7,
                "DEPCHLDB": 1,
                "TOTCAPB4": 111.0,
                "HBOTHAMT": 0.0,
            },
        ],
        "househol": [household_2, household_1],
        "pension": [
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "PENTYPE": 1,
                "PENPAY": 10.0,
                "PTAMT": 2.0,
                "PTINC": 2,
                "POAMT": 3.0,
                "POINC": 2,
                "PENOTH": 0,
            },
            # Income from a trust (PENTYPE 5) stays private pension income,
            # where the engine's means tests read it; its part is stored for
            # SPI Table 3.7's other income (microcosm#1428).
            {
                "SERNUM": 2,
                "BENUNIT": 1,
                "PERSON": 1,
                "PENTYPE": 5,
                "PENPAY": 6.0,
                "PTAMT": 0.0,
                "PTINC": 0,
                "POAMT": 0.0,
                "POINC": 0,
                "PENOTH": 0,
            },
        ],
        "oddjob": [{"SERNUM": 1, "BENUNIT": 1, "PERSON": 1, "OJAMT": 4.0, "OJNOW": 1}],
        "accounts": [
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "ACCOUNT": 21,
                "ACCINT": 1.0,
                "ACCTAX": 0,
                "INVTAX": 0,
            },
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "ACCOUNT": 1,
                "ACCINT": 2.0,
                "ACCTAX": 1,
                "INVTAX": 0,
            },
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "ACCOUNT": 7,
                "ACCINT": 3.0,
                "ACCTAX": 0,
                "INVTAX": 0,
            },
            # An NS&I Direct Saver paid after tax, deposit interest since
            # microcosm#1428 (SPI Table 3.7 note 4), and a gilt paid after tax,
            # other interest (microcosm#1418), both grossed up at the basic rate.
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "ACCOUNT": 2,
                "ACCINT": 2.0,
                "ACCTAX": 1,
                "INVTAX": 0,
            },
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "ACCOUNT": 6,
                "ACCINT": 4.0,
                "ACCTAX": 0,
                "INVTAX": 1,
            },
            # A Premium Bond holding is tax-free and books nothing.
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "ACCOUNT": 15,
                "ACCINT": 9.0,
                "ACCTAX": 0,
                "INVTAX": 0,
            },
        ],
        "job": [
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "DEDUC1": 2.0,
                "SPNAMT": 3.0,
                "SALSAC": "1",
                "ETYPE": 1,
                "JOBTYPE": 1,
                "SEEND": "",
                "SEJBLONG": "",
                "JOBBUS": 1,
                # Not a director: the owner-manager inputs keep their defaults.
                "DIRECTOR": 2,
                "NATURE": 4,
                "DIRPERC": -1,
                "DIVIDEND": 0.0,
                # No company car and no fuel for private use (EXPBEN 2), so the
                # car's questions are not asked.
                "EXPBEN01": 2,
                "EXPBEN03": 2,
                "CARVAL": "",
                "FUELTYP": "",
                "CARCON": "",
                "CARAMT": "",
                # Two bonuses (#1340): 1,000 before tax, and 500 after a weekly
                # imputed tax of 2.
                **{
                    f"BONAMT{index}": {1: 1_000.0, 2: 500.0}.get(index, "")
                    for index in range(1, 7)
                },
                **{
                    f"BONTAX{index}": {1: 1, 2: 2}.get(index, "")
                    for index in range(1, 7)
                },
                **{
                    f"BONTXAM{index}": 2.0 if index == 2 else ""
                    for index in range(1, 7)
                },
            }
        ],
        "benefits": [
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "BENEFIT": 14,
                "VAR2": 1,
                "BENAMT": 2.0,
                "UCSTART": "",
                "UCLCW": "",
                "UCCAREEL": "",
                "UCHOUSEL": "",
            },
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "BENEFIT": 14,
                "VAR2": 2,
                "BENAMT": 3.0,
                "UCSTART": "",
                "UCLCW": "",
                "UCCAREEL": "",
                "UCHOUSEL": "",
            },
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "BENEFIT": 16,
                "VAR2": 3,
                # ESAGROUP: 1 work-related activity group, 3 assessment phase.
                "VAR3": 1,
                "BENAMT": 4.0,
                "UCSTART": "",
                "UCLCW": "",
                "UCCAREEL": "",
                "UCHOUSEL": "",
            },
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "BENEFIT": 16,
                "VAR2": 4,
                # ESAGROUP: 1 work-related activity group, 3 assessment phase.
                "VAR3": 3,
                "BENAMT": 5.0,
                "UCSTART": "",
                "UCLCW": "",
                "UCCAREEL": "",
                "UCHOUSEL": "",
            },
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "BENEFIT": 6,
                "VAR2": 0,
                # Bereavement Support Payment's standard rate, GBP 100 a
                # month, as a weekly amount.
                "BENAMT": _BSP_STANDARD_WEEKLY,
                "UCSTART": "",
                "UCLCW": "",
                "UCCAREEL": "",
                "UCHOUSEL": "",
            },
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "BENEFIT": 3,
                "VAR2": 0,
                "BENAMT": 7.0,
                "UCSTART": "",
                "UCLCW": "",
                "UCCAREEL": "",
                "UCHOUSEL": "",
            },
        ],
        "maint": [
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "MRUS": 2,
                "MRUAMT": 2.0,
                "MRAMT": 9.0,
            }
        ],
        "penprov": [
            {"SERNUM": 1, "BENUNIT": 1, "PERSON": 1, "STEMPPEN": 5, "PENAMT": 4.0},
            {"SERNUM": 1, "BENUNIT": 1, "PERSON": 1, "STEMPPEN": 6, "PENAMT": 100.0},
        ],
        "chldcare": [
            {
                "SERNUM": 1,
                "BENUNIT": 1,
                "PERSON": 1,
                "CHAMT": 5.0,
                "COST": 1,
                "REGISTRD": 1,
            }
        ],
        "extchild": [{"SERNUM": 1, "BENUNIT": 1, "NHHAMT": 2.0}],
        # Person 1 cares for household member 2 at 35-49 hours a week, the
        # largest band, and for a parent outside the household at 5-9.
        "care": [
            {"SERNUM": 1, "BENUNIT": 1, "NEEDPER": 2, "WHOLOO01": 1, "HOUR01": 5},
            {"SERNUM": 1, "BENUNIT": 1, "NEEDPER": 15, "WHOLOO01": 1, "HOUR01": 2},
        ],
        "mortgage": [
            {"SERNUM": 1, "RMORT": 1, "RMAMT": 120.0, "BORRAMT": 240.0, "MORTEND": 12.0}
        ],
    }


def _write_fixture(
    root: Path, tables: dict[str, list[dict[str, object]]] | None = None
) -> SourceStageSpec:
    root.mkdir(exist_ok=True)
    tables = tables or _fixture_tables()
    for table, rows in tables.items():
        _write_tab(root, table, rows)
    if "care" not in tables:
        # Tables written before the care tab joined the spine (A3) take the
        # fixture's own care rows.
        _write_tab(root, "care", _fixture_tables()["care"])
    artifacts = []
    for table in FRS_SPINE_TABLES:
        path = root / f"{table}.tab"
        artifacts.append(
            {
                "role": "frs_table",
                "table": table,
                "kind": "licensed_microdata",
                "format": "tab",
                "vintage": "2024_25",
                "locator": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
                "runtime_sha256_required": True,
            }
        )
    return SourceStageSpec.from_mapping(
        {
            "stage": "frs_spine",
            "survey": "Synthetic FRS",
            "source": "local fabricated rows",
            "grain": "household",
            "artifacts": artifacts,
            "operations": [{"kind": "read_tables"}],
            "outputs": ["employment_income"],
        }
    )


def _manifest_stage() -> SourceStageSpec:
    spec = load_country_spec("uk")
    assert spec.sources is not None
    return spec.sources.stage_map()["frs_spine"]


def _synthetic_spec(
    stage: SourceStageSpec, *, assembled_boundary: bool = False
) -> SimpleNamespace:
    """A synthetic roster over the fixture's tabs. ``assembled_boundary`` adds
    the packaged area_brma stage, the assembled checkpoint's last, after the
    draws, for a test that arms the spine battery without running a stage:
    the stage reads the areas the synthetic roster draws none of
    (microcosm#931)."""
    packaged = load_country_spec("uk")
    assert packaged.sources is not None
    packaged_stages = packaged.sources.stage_map()

    def source_stage(
        name: str,
        *,
        tables: tuple[str, ...] = (),
        outputs: tuple[str, ...],
        operations: list[dict[str, object]] | None = None,
        nonnegative_outputs: tuple[str, ...] = (),
        rewrites: tuple[str, ...] = (),
        grain: str = "person",
        extra_artifacts: tuple[dict[str, object], ...] = (),
    ) -> SourceStageSpec:
        artifacts = [
            artifact for artifact in stage.artifacts if artifact.get("table") in tables
        ]
        artifacts.extend(extra_artifacts)
        payload = {
            "stage": name,
            "survey": "Synthetic FRS",
            "source": "local fabricated rows",
            "grain": grain,
            "artifacts": artifacts,
            "operations": operations or [{"kind": "derive"}],
            "outputs": list(outputs),
            "nonnegative_outputs": list(nonnegative_outputs),
        }
        if rewrites:
            payload["rewrites"] = list(rewrites)
        return SourceStageSpec.from_mapping(payload)

    return SimpleNamespace(
        country="uk",
        sources=SourceManifest(
            country="uk",
            version=1,
            policy="Synthetic FRS spine spec.",
            stages=(
                stage,
                # #791: the relationship-grid stage runs right after the root
                # (age_tail sits later in this synthetic roster) and declares
                # the same operation parameters the runtime lockstep-asserts.
                source_stage(
                    "frs_relationships",
                    tables=("adult", "child", "househol"),
                    operations=[
                        {"kind": "read_tables"},
                        frs_relationships_operation_parameters(),
                    ],
                    outputs=FRS_RELATIONSHIPS_OUTPUT_COLUMNS,
                    nonnegative_outputs=("ons_family_index",),
                    grain="household+person",
                ),
                source_stage(
                    "frs_employment",
                    tables=("adult",),
                    operations=[{"kind": "read_tables"}, {"kind": "map_coded_amounts"}],
                    outputs=(
                        "employment_status",
                        "employment_sector",
                        "sic_industry_division",
                    ),
                    nonnegative_outputs=("sic_industry_division",),
                ),
                # The bill and its provenance, as the runtime's drift check
                # requires them (microcosm#931).
                source_stage(
                    "frs_council_tax",
                    tables=("househol",),
                    operations=[
                        {"kind": "read_tables"},
                        *frs_council_tax_operations(),
                    ],
                    outputs=FRS_COUNCIL_TAX_OUTPUT_COLUMNS,
                    nonnegative_outputs=("council_tax",),
                ),
                source_stage(
                    "frs_disability",
                    operations=[
                        {
                            "kind": "derive",
                            "parameters": "disability category thresholds from the fiscal-converted gov.dwp tree at the survey year",
                            "year_rule": "survey_year",
                        },
                        {
                            "kind": "derive",
                            "parameters": "disability flags from the fiscal-converted gov.dwp tree at the survey year",
                            "year_rule": "survey_year",
                        },
                        # The carer link (A3 of the November event-data plan's
                        # PR3, microcosm#1095).
                        {
                            "kind": "derive",
                            "parameters": CARER_LINK_PARAMETERS,
                            "year_rule": "survey_year",
                        },
                    ],
                    outputs=(
                        "aa_category",
                        "dla_sc_category",
                        "dla_m_category",
                        "pip_m_category",
                        "pip_dl_category",
                        "is_disabled_for_benefits",
                        "is_enhanced_disabled_for_benefits",
                        "cares_for_severely_disabled_person",
                    ),
                ),
                source_stage(
                    "frs_education",
                    tables=("adult", "child"),
                    operations=[{"kind": "read_tables"}, {"kind": "derive"}],
                    outputs=(
                        "current_education",
                        "highest_education",
                        "is_in_non_advanced_education",
                        "is_in_approved_training",
                        "age_started_or_accepted_current_education_or_training",
                        "is_before_universal_credit_qualifying_young_person_terminal_date",
                        "adult_ema",
                        "child_ema",
                        "receives_benefits_in_own_right",
                        # frs_person_draws never draws a full-time student as
                        # an apprentice (nit 3 of #1535's review).
                        "is_in_full_time_education",
                    ),
                    nonnegative_outputs=(
                        "adult_ema",
                        "child_ema",
                        "age_started_or_accepted_current_education_or_training",
                    ),
                ),
                source_stage(
                    "frs_legacy_proxies",
                    tables=("adult",),
                    operations=[
                        {"kind": "read_tables"},
                        {
                            "kind": "materialize_rules_engine_predictors",
                            "predictors": ["state_pension_age"],
                        },
                        {"kind": "derive"},
                    ],
                    outputs=(
                        "legacy_jobseeker_proxy",
                        "esa_health_condition_proxy",
                        "esa_support_group_proxy",
                    ),
                ),
                source_stage(
                    "frs_education_grant_split",
                    operations=[
                        {
                            "kind": "materialize_rules_engine_predictors",
                            "predictors": [
                                "childcare_grant",
                                "parents_learning_allowance",
                                "adult_dependants_grant",
                            ],
                            "consumed_only": True,
                            "year_rule": "survey_year",
                        },
                        {
                            "kind": "materialize_rules_engine_predictors",
                            "predictors": [
                                "maintenance_loan_in_england_system",
                                "disabled_students_allowance_course_eligible",
                                "disabled_students_allowance_has_qualifying_condition",
                            ],
                            "consumed_only": True,
                            "year_rule": "calibration_year",
                        },
                        {
                            "kind": "derive",
                            "scope": "proportional split of aggregate education_grants and DSA residual capacity",
                            "parameters": "DSA maximum from gov.dfe.disabled_students_allowance.maximum at the calibration year",
                            "year_rule": "calibration_year",
                        },
                    ],
                    outputs=("disabled_students_allowance_eligible_expenses",),
                    rewrites=("education_grants",),
                    nonnegative_outputs=(
                        "disabled_students_allowance_eligible_expenses",
                    ),
                ),
                # microcosm#931: the HMRC leaves read the raw tabs, so they
                # run before the geographic clones, which the draws follow, as
                # in the packaged roster; the clones and their keys run under
                # their packaged declarations.
                source_stage(
                    "frs_hmrc_spine_leaves",
                    tables=("adult", "benefits"),
                    operations=[
                        {"kind": "retain_adjudicated_frs_hmrc_leaves"},
                        {
                            "kind": "derive",
                            "output": "employer_pension_contributions",
                        },
                    ],
                    outputs=(
                        "hmrc_spi_pay",
                        "hmrc_spi_unemployment_benefit_income",
                        "hmrc_spi_incapacity_benefit_income",
                        "ossben_identifiable_subset",
                        "srp_regular_code5",
                        "employer_pension_contributions",
                    ),
                ),
                packaged_stages["geographic_expand"],
                packaged_stages["geographic_identity"],
                source_stage(
                    "frs_take_up",
                    grain="benunit",
                    operations=[
                        {"kind": "aggregate_person_to_benunit"},
                        {
                            "kind": "aggregate_person_to_benunit",
                            "method": (
                                "any_uc_claimant_aged_18_under_pension_credit_age"
                            ),
                            "consumed_only": True,
                            "aggregates": {"uc_age_eligible": "age"},
                            "role_column": "is_uc_claimant",
                        },
                        {
                            "kind": "assign_binary_with_anchored_residual",
                            "output": "would_claim_child_benefit",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_binary_from_rate",
                            "output": "child_benefit_opts_out",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_binary_with_anchored_residual",
                            "output": "would_claim_pc",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_binary_with_anchored_residual",
                            "output": "would_claim_uc",
                            "population": "uc_age_eligible",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_binary_from_rate",
                            "output": "would_claim_tfc",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_binary_from_rate",
                            "output": "would_claim_extended_childcare",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_binary_from_rate",
                            "output": "would_claim_universal_childcare",
                            "nested_under": "would_claim_extended_childcare",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_binary_from_rate",
                            "output": "would_claim_targeted_childcare",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_binary_from_banded_rates",
                            "output": "would_claim_uc_childcare",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_clipped_normal",
                            "output": "maximum_extended_childcare_hours_usage",
                            "seed": 0,
                        },
                        *(
                            {
                                "kind": "assign_binary_from_rate",
                                "output": "max_free_entitlement_hours_used",
                                "rate_key": f"extended_childcare_age_{age}_usage",
                                "assignment_unit": "person",
                                "seed": 0,
                            }
                            for age in (0, 1)
                        ),
                    ],
                    outputs=(
                        "would_claim_child_benefit",
                        "child_benefit_opts_out",
                        "would_claim_pc",
                        "would_claim_uc",
                        "would_claim_tfc",
                        "would_claim_extended_childcare",
                        "would_claim_universal_childcare",
                        "would_claim_targeted_childcare",
                        "would_claim_uc_childcare",
                        "maximum_extended_childcare_hours_usage",
                        "max_free_entitlement_hours_used",
                    ),
                    nonnegative_outputs=(
                        "maximum_extended_childcare_hours_usage",
                        "max_free_entitlement_hours_used",
                    ),
                ),
                source_stage(
                    "frs_person_draws",
                    operations=[
                        {
                            "kind": "assign_binary_from_rate",
                            "output": "would_claim_marriage_allowance",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_binary_from_banded_rates",
                            "output": "would_claim_scp",
                            "seed": 0,
                        },
                        {
                            "kind": "assign_uniform_draw",
                            "output": "attends_private_school_random_draw",
                            "seed": 0,
                        },
                    ],
                    outputs=(
                        "would_claim_marriage_allowance",
                        "would_claim_scp",
                        "attends_private_school_random_draw",
                    ),
                ),
                source_stage(
                    "frs_household_draws",
                    grain="household",
                    operations=[
                        {
                            "kind": "assign_uniform_draw",
                            "output": "warm_home_discount_random_draw",
                            "seed": 0,
                        },
                    ],
                    outputs=("warm_home_discount_random_draw",),
                    # A non-tab resource artifact, as the real manifest's
                    # area stages declare one, so the driver's pin split is
                    # exercised without licensed data; the synthetic roster
                    # runs no area stage (microcosm#931).
                    extra_artifacts=(
                        {
                            "role": "count_resource",
                            "resource": "brma_private_rented_households.json",
                            "kind": "public_aggregated_counts",
                            "format": "json",
                        },
                    ),
                ),
                *((packaged_stages["area_brma"],) if assembled_boundary else ()),
                source_stage(
                    "spi_support_channel",
                    grain="household",
                    operations=[
                        {
                            "kind": "stack_zero_weight_donors",
                            "count": 10000,
                            "seed": 42,
                            "salt": "spi_support_channel:inclusion",
                            "draw": "keyed_bernoulli_share",
                        },
                        {
                            "kind": "gate_zero_weight_strata",
                            "declarations": [
                                {
                                    "name": "e7_spi_synthetic_share",
                                    "selector": {"household_is_spi_synthetic": True},
                                    "maximum_zero_weight_rows_rule": {
                                        "rule": "binomial_share_band",
                                        "sigma": 4,
                                    },
                                    "reason": "synthetic driver fixture",
                                }
                            ],
                        },
                        {
                            "kind": "allocate_zero_weight_prior_mass",
                            "share": 0.5,
                            "strata": ["region"],
                        },
                    ],
                    outputs=(
                        "household_is_spi_synthetic",
                        "person_support_channel",
                        "person_support_clone_index",
                        "person_source_id",
                        "benunit_support_channel",
                        "benunit_support_clone_index",
                        "benunit_source_id",
                        "household_support_channel",
                        "household_support_clone_index",
                        "household_source_id",
                    ),
                ),
                source_stage(
                    "hmrc_spi_income_spine",
                    operations=[
                        {"kind": "verify_pinned_hmrc_source_pair"},
                        {"kind": "strict_read_private_table", "seed": 42},
                        {
                            "kind": "fit_weighted_qrf_stage1",
                            "seed": 42,
                            "sample_size": 100000,
                            "initialize_frs_channel_columns": {
                                "gift_aid": 0.0,
                                "charitable_investment_gifts": 0.0,
                            },
                        },
                        {"kind": "fit_weighted_qrf_stage2", "seed": 43},
                    ],
                    outputs=(
                        "other_investment_income",
                        "gift_aid",
                        "charitable_investment_gifts",
                        "hmrc_spi_employment_benefits",
                        "hmrc_spi_employment_expenses",
                        "hmrc_spi_other_social_security_income",
                        "hmrc_spi_taxable_termination_pay",
                        "hmrc_spi_miscellaneous_employment_income",
                        "hmrc_spi_other_income",
                        "hmrc_spi_state_pension_income",
                        "hmrc_spi_employed_income",
                        "hmrc_spi_total_earned_income",
                        "hmrc_spi_total_investment_income",
                        "hmrc_spi_assessable_income",
                    ),
                ),
            ),
        ),
        geography_spine=None,
        resource_hashes={
            "brma_private_rented_households.json": "f" * 64,
            # The geography keys' FRS release, the packaged bytes'.
            "frs_release.json": packaged.resource_hashes["frs_release.json"],
            # The BRMA layer, which the packaged area_brma stage declares.
            "brma_area_layer.json": packaged.resource_hashes["brma_area_layer.json"],
            # S2(a): scottish_council_tax_level levels the Scottish bills to
            # these facts (microcosm#1765).
            "scotgov_band_d_liability_facts.json": "f" * 64,
        },
    )


class _FakeUKEngine:
    country = "uk"

    def materialize(self, frame, variables, period):
        person_count = len(frame.table("person"))
        values = {}
        for variable in variables:
            if variable == "state_pension_age":
                values[variable] = np.full(person_count, 66.0)
            elif variable == "LHA_category":
                values[variable] = np.array(["A"] * len(frame.table("benunit")))
            else:
                values[variable] = np.zeros(person_count)
        return values


def _fake_rules_engine(*, clones: int | None = None) -> _FakeUKEngine:
    """The driver's engine, as the spine build asks for it: with the spine's
    clone count, which the stand-in does not check (microcosm#931)."""

    return _FakeUKEngine()


def test_manifest_stage_and_runtime_agree_on_artifacts_and_operations() -> None:
    stage = _manifest_stage()

    # Every pinned FRS vintage declares the same 15 tables (microcosm#1765).
    vintages = sorted({artifact["vintage"] for artifact in stage.artifacts})
    assert vintages == ["2022_23", "2023_24", "2024_25"]
    assert len(stage.artifacts) == 15 * len(vintages)
    for vintage in vintages:
        assert [
            artifact["table"]
            for artifact in stage.artifacts
            if artifact["vintage"] == vintage
        ] == sorted(FRS_SPINE_TABLES)
    assert {operation.kind for operation in stage.operations} == {
        "read_tables",
        "replace_sentinels",
        "assemble_group_entities",
        "map_columns",
        "map_coded_amounts",
        "annualize_periodic_amounts",
        "assign_binary_from_rate",
    }
    assert set(stage.outputs) == set(UKFRSSpineStageTransform.output_columns())


def test_full_roster_artifact_pins_are_coherent() -> None:
    # Regression armor for the #723 licensed-run finding: the WAS round-8 tab
    # was declared by two stages (was_wealth, lcfs_consumption) with different
    # locator strings, so `_artifact_pins()` refused the full-roster driver
    # run — a break only a licensed build could see. Collecting pins over the
    # complete manifest keeps the same-artifact-same-pin invariant CI-visible.
    tool = _load_tool()
    spec = load_country_spec("uk")
    stages = list(spec.sources.stage_map().values())
    pins = tool._artifact_pins(stages)
    assert pins, "full-roster pin collection must not be empty"


def test_builds_structural_frame_from_pinned_tabs(tmp_path: Path) -> None:
    stage = _write_fixture(tmp_path)

    frame = build_uk_frs_spine_frame(tmp_path, stage=stage)

    validate_uk_national_frame(frame)
    assert uk_time_period(frame) == "2024"
    assert frame.weights_for("household").kind is WeightKind.DESIGN
    np.testing.assert_array_equal(
        frame.weights_for("household").values,
        np.array([10.0, 20.0]),
    )
    assert frame.table("household")["household_id"].tolist() == [1, 2]
    assert frame.table("person")["person_id"].tolist() == [1001, 1002, 2001]
    assert not frame.table("person").isna().any().any()
    assert not frame.table("benunit").isna().any().any()
    assert not frame.table("household").isna().any().any()


def test_root_stage_ignores_seed_frame_content(tmp_path: Path) -> None:
    stage = _write_fixture(tmp_path)
    plan = country_stage_plan(
        load_country_spec("uk"),
        {"frs_spine": UKFRSSpineStageTransform(tmp_path, stage=stage)},
        stage_names=("frs_spine",),
    )

    frame, records = plan.run(uk_frs_spine_seed_frame())

    assert frame.table("household")["household_id"].tolist() == [1, 2]
    assert records[0].stage == "frs_spine"


def test_root_stage_reports_capital_sentinel_mapping_count(tmp_path: Path) -> None:
    stage = _write_fixture(tmp_path)
    transform = UKFRSSpineStageTransform(tmp_path, stage=stage)

    transform(uk_frs_spine_seed_frame())

    assert transform.checkpoint_metadata()["evidence"]["frs_benunit_capital"] == {
        "unavailable_sentinel": UC_CAPITAL_UNAVAILABLE,
        "mapped_rows": 0,
    }


def test_root_stage_reports_the_access_fund_repair(tmp_path: Path) -> None:
    # Both fixture adults report an annual-coded award of 1 a week, so the
    # threshold is twice that, annualised, and nothing is repaired.
    stage = _write_fixture(tmp_path)
    transform = UKFRSSpineStageTransform(tmp_path, stage=stage)

    transform(uk_frs_spine_seed_frame())

    assert transform.checkpoint_metadata()["evidence"]["access_fund"] == {
        "paid_awards": 2,
        "annual_coded_awards": 2,
        "calendar_month_awards": 0,
        "repair_multiple": 2.0,
        "repair_threshold_annual": pytest.approx(2 * WEEKS_IN_YEAR),
        "repaired_awards": 0,
    }


def test_benunit_capital_maps_unavailable_raw_values_to_named_sentinel(
    tmp_path: Path,
) -> None:
    tables = _fixture_tables()
    tables["benunit"][0]["TOTCAPB4"] = ""
    tables["benunit"][1]["TOTCAPB4"] = -7
    stage = _write_fixture(tmp_path, tables)
    transform = UKFRSSpineStageTransform(tmp_path, stage=stage)

    frame = transform(uk_frs_spine_seed_frame())

    assert frame.table("benunit")["frs_benunit_capital"].tolist() == [
        UC_CAPITAL_UNAVAILABLE,
        UC_CAPITAL_UNAVAILABLE,
    ]
    assert (
        transform.checkpoint_metadata()["evidence"]["frs_benunit_capital"][
            "mapped_rows"
        ]
        == 2
    )


def test_direct_person_mapping_values_are_ported(tmp_path: Path) -> None:
    stage = _write_fixture(tmp_path)

    person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")
    adult = person.loc[person["person_id"] == 1001].iloc[0]

    assert adult["age"] == 40
    assert adult["gender"] == "MALE"
    assert adult["marital_status"] == "MARRIED"
    assert adult["is_household_head"]
    assert adult["is_benunit_head"]
    assert adult["is_parent"]
    assert adult["hours_worked"] == pytest.approx(40 * WEEKS_IN_YEAR)
    assert adult["care_hours"] == 35.0
    assert bool(adult["would_claim_carers_allowance"]) == bool(
        adult["carers_allowance_reported"] > 0
    )
    other = person.loc[person["person_id"] == 2001].iloc[0]
    assert other["care_hours"] == 0.0
    # Household 2's sub-letting rent (6) goes to its reference person.
    assert other["property_income"] == pytest.approx(8 * WEEKS_IN_YEAR)
    assert adult["employment_income"] == pytest.approx(10 * WEEKS_IN_YEAR)
    assert adult["self_employment_income"] == pytest.approx(3 * WEEKS_IN_YEAR)
    assert adult["trading_loss"] == 0.0
    assert adult["private_pension_income"] == pytest.approx(15 * WEEKS_IN_YEAR)
    # ISA interest apart from non-ISA interest (microcosm#1360).
    assert adult["individual_savings_account_interest_income"] == pytest.approx(
        1 * WEEKS_IN_YEAR
    )
    # The current account (2 x 1.25) and the NS&I Direct Saver (2 x 1.25),
    # deposit interest since microcosm#1428 (SPI Table 3.7 note 4).
    assert adult["savings_interest_income"] == pytest.approx(5.0 * WEEKS_IN_YEAR)
    assert "tax_free_savings_income" not in adult
    # The gilt is other interest, no longer a dividend (microcosm#1418).
    assert adult["dividend_income"] == pytest.approx(3 * WEEKS_IN_YEAR)
    assert adult["other_investment_income"] == pytest.approx(5.0 * WEEKS_IN_YEAR)
    # Household 2's trust income stays private pension, where the engine's
    # means tests and household income read it, and its part is stored as
    # the descriptor SPI Table 3.7's other-income measure adds (microcosm#1428).
    assert other["other_investment_income"] == 0.0
    assert other["private_pension_income"] == pytest.approx(6.0 * WEEKS_IN_YEAR)
    assert other["annuity_and_trust_income"] == pytest.approx(6.0 * WEEKS_IN_YEAR)
    assert adult["annuity_and_trust_income"] == 0.0
    # ROYYR1 2 only: CVPAY (1 a week) is rent the adult pays as a lodger
    # (rent_paid_as_lodger, pe-uk#2006), not their own income, and household 1
    # does not sub-let.
    assert adult["property_income"] == pytest.approx(2 * WEEKS_IN_YEAR)
    assert adult["rent_paid_as_lodger"] == pytest.approx(WEEKS_IN_YEAR)
    assert adult["rent_paid_as_boarder"] == 0
    assert adult["maintenance_income"] == pytest.approx(3 * WEEKS_IN_YEAR)
    # Odd jobs 4, ALLPAY2 6, ROYYR2-4 3 + 4 + 5, CHAMTERN 9 and CHAMTTST 10.
    assert adult["miscellaneous_income"] == pytest.approx(41 * WEEKS_IN_YEAR)
    # ALUAMT 3 (ALIUS 2) and APAMT 11 (#1320).
    assert adult["spousal_maintenance_income"] == pytest.approx(14 * WEEKS_IN_YEAR)
    # APDAMT 12, PAREAMT 13, ALLPAY3 7 and ALLPAY4 8: ALLPAY2 is miscellaneous
    # income alone and APAMT spousal maintenance (#1320).
    assert adult["private_transfer_income"] == pytest.approx(40 * WEEKS_IN_YEAR)
    assert adult["lump_sum_income"] == pytest.approx(100)
    assert adult["student_loan_repayments"] == pytest.approx(2 * WEEKS_IN_YEAR)
    assert adult["statutory_sick_pay"] == pytest.approx(WEEKS_IN_YEAR)
    assert adult["statutory_maternity_pay"] == pytest.approx(0.5 * WEEKS_IN_YEAR)
    assert adult["statutory_paternity_pay"] == pytest.approx(0.25 * WEEKS_IN_YEAR)
    assert adult["student_loans"] == pytest.approx(500)
    assert adult["access_fund"] == pytest.approx(WEEKS_IN_YEAR)
    assert adult["education_grants"] == pytest.approx(5)
    assert adult["council_tax_benefit_reported"] == pytest.approx(WEEKS_IN_YEAR)
    assert adult["maintenance_expenses"] == pytest.approx(2 * WEEKS_IN_YEAR)
    assert adult["childcare_expenses"] == pytest.approx(5 * WEEKS_IN_YEAR)
    # Reported personal and stakeholder amounts, no longer clipped at the 95th
    # percentile of every PENPROV amount (microcosm#1069 c8).
    assert adult["personal_pension_contributions"] == pytest.approx(
        104.0 * WEEKS_IN_YEAR
    )
    assert adult["employee_pension_contributions"] == pytest.approx(2 * WEEKS_IN_YEAR)
    assert adult["pension_contributions_via_salary_sacrifice"] == pytest.approx(
        3 * WEEKS_IN_YEAR
    )
    assert adult["salary_sacrifice_reported"] == 1
    assert adult["salary_sacrifice_asked"] == 1


#: The spine's person income columns (#1320, uk-data#627). ISA interest is one
#: since the additive contract stores it apart from non-ISA interest
#: (microcosm#1360).
_PERSON_INCOME_COLUMNS = (
    "employment_income",
    "self_employment_income",
    "private_pension_income",
    "savings_interest_income",
    "individual_savings_account_interest_income",
    "dividend_income",
    "other_investment_income",
    "property_income",
    "maintenance_income",
    "spousal_maintenance_income",
    "miscellaneous_income",
    "private_transfer_income",
    "lump_sum_income",
    "statutory_sick_pay",
    "statutory_maternity_pay",
    "statutory_paternity_pay",
    "student_loans",
    "access_fund",
    "education_grants",
    "healthy_start_vouchers",
    "free_school_breakfasts",
    "free_school_fruit_veg",
    "free_school_meals",
    "council_tax_benefit_reported",
    *(f"{name}_reported" for name in BENEFIT_CODES),
    "jsa_contrib_reported",
    "jsa_income_reported",
    "esa_contrib_reported",
    "esa_income_reported",
    "bsp_reported",
    "widowed_parents_allowance_reported",
)


def test_no_frs_field_feeds_two_income_columns(tmp_path: Path) -> None:
    """Each FRS field adds to one person income column at most (#1320).

    ALLPAY2, "Amount of allowance: organisation", was counted in both
    miscellaneous_income and private_transfer_income (uk-data#627). Household
    1 is copied once for each field of its adult, child, household, odd-job
    and pension rows, with that field raised by one in its copy, and each
    copy's people are compared with an unchanged copy's. The benefits and
    accounts tabs route one amount column by a row code, and the other tabs
    carry no person income, so they are not varied. Nor are the record keys
    or UPERSON, which place a person in their benefit unit: a child raised to
    UPERSON 1 would head the unit beside its adult head, which the spine
    refuses. Nor are the household codes mapped through their data
    dictionary, which refuse a raised code outside it (uk-data#636), nor
    ADULT's HEALTH1 and CONDIT, refused the same way (PolicyEngine/
    microcosm#1663).
    """

    tables = _fixture_tables()
    fields = [
        (table, field)
        for table in ("adult", "child", "househol", "oddjob", "pension")
        for field in dict.fromkeys(
            field for row in tables[table] if row["SERNUM"] == 1 for field in row
        )
        if field
        not in {
            "SERNUM",
            "BENUNIT",
            "PERSON",
            "UPERSON",
            "GVTREGNO",
            "PTENTYP2",
            "TYPEACC",
            "HEALTH1",
            "CONDIT",
        }
    ]
    copies: dict[str, list[dict[str, object]]] = {table: [] for table in tables}
    for household, varied in enumerate([None, *fields], start=1):
        for table, rows in tables.items():
            for row in rows:
                if row["SERNUM"] != 1:
                    continue
                copy = {**row, "SERNUM": household}
                if varied is not None and varied[0] == table:
                    value = pd.to_numeric(copy[varied[1]], errors="coerce")
                    copy[varied[1]] = float(np.nan_to_num(value)) + 1.0
                copies[table].append(copy)
    stage = _write_fixture(tmp_path, copies)

    person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")
    incomes = person.set_index("person_id")[list(_PERSON_INCOME_COLUMNS)]
    moved: dict[tuple[str, str], set[str]] = {}
    for household, varied in enumerate(fields, start=2):
        for number in (1, 2):
            changed = ~np.isclose(
                incomes.loc[household * 1000 + number], incomes.loc[1000 + number]
            )
            moved.setdefault(varied, set()).update(incomes.columns[changed])

    assert {
        field: columns for field, columns in moved.items() if len(columns) > 1
    } == {}
    # The comparison sees a field's own column.
    assert moved[("adult", "ALLPAY2")] == {"miscellaneous_income"}
    assert moved[("adult", "APAMT")] == {"spousal_maintenance_income"}
    assert moved[("adult", "APDAMT")] == {"private_transfer_income"}
    assert moved[("adult", "ALUAMT")] == {"spousal_maintenance_income"}
    # ALIUS 2 reads the usual amount, so the last one moves nothing.
    assert moved[("adult", "ALIAMT")] == set()
    assert moved[("adult", "INEARNS")] == {"employment_income"}
    assert moved[("househol", "CTREBAMT")] == {"council_tax_benefit_reported"}
    assert moved[("oddjob", "OJAMT")] == {"miscellaneous_income"}
    assert moved[("pension", "PENPAY")] == {"private_pension_income"}


@pytest.mark.parametrize(
    ("inearns", "deduction", "capped_at", "case"),
    [
        (10.0, 15.0, 10.0, "above_recorded_pay"),
        (0.0, 2.0, 0.0, "beside_no_recorded_pay"),
    ],
    ids=["above_pay", "no_pay"],
)
def test_a_net_pay_deduction_above_pay_is_capped_at_it(
    tmp_path: Path, inearns: float, deduction: float, capped_at: float, case: str
) -> None:
    """The FRS records each job's pension deduction apart from the adult's
    usual earnings, so a deduction can exceed them; the spine caps it at them
    (uk_runtime.pension_coherence). A deduction beside no recorded pay may
    stand for pay the adult tab left blank, so the receipt counts it apart
    (Vahid's review of microcosm#1332)."""

    from microcosm.build.uk_runtime.receipt_counts import support_band

    tables = _fixture_tables()
    adult = next(
        row for row in tables["adult"] if row["SERNUM"] == 1 and row["PERSON"] == 1
    )
    adult["INEARNS"] = inearns
    tables["job"][0]["DEDUC1"] = deduction
    stage = _write_fixture(tmp_path, tables)
    evidence: dict[str, object] = {}
    person = (
        build_uk_frs_spine_frame(tmp_path, stage=stage, evidence=evidence)
        .table("person")
        .set_index("person_id")
    )

    assert person.loc[1001, "employment_income"] == pytest.approx(
        inearns * WEEKS_IN_YEAR
    )
    assert person.loc[1001, "employee_pension_contributions"] == pytest.approx(
        capped_at * WEEKS_IN_YEAR
    )
    receipt = evidence["net_pay_contributions"]
    other = ({"above_recorded_pay", "beside_no_recorded_pay"} - {case}).pop()
    assert receipt[case]["support"] == support_band(1)
    assert receipt[other]["support"] == 0


@pytest.mark.parametrize("seed", range(8))
def test_property_income_matches_a_merge_of_the_raw_tabs(
    tmp_path: Path, seed: int
) -> None:
    """The built spine against an independent reading of the raw tabs.

    Covers the call site: upper-case raw names, the sernum household key,
    child rows, an unsorted household tab and every tenure code.
    """

    rng = np.random.default_rng(seed)
    tables = _fixture_tables()
    tables["adult"].append(
        {**tables["adult"][0], "PERSON": 2, "UPERSON": 2, "HRPID": 2, "R02": ""}
    )

    def amount() -> float:
        return float(rng.choice([0.0, -1.0, rng.uniform(0, 500)]))

    for household in tables["househol"]:
        household["TENTYP2"] = int(rng.integers(1, 9))
        household["SUBRENT"] = amount()
    for adult in tables["adult"]:
        adult["ROYYR1"] = amount()
        adult["RENTPROF"] = ("", -1, 1, 2)[int(rng.integers(4))]
        adult["CVPAY"] = float(rng.uniform(0, 400))
    stage = _write_fixture(tmp_path, tables)

    person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")

    adult = pd.read_csv(tmp_path / "adult.tab", sep="\t")
    raw = adult.merge(
        pd.read_csv(tmp_path / "househol.tab", sep="\t")[["SERNUM", "SUBRENT"]],
        on="SERNUM",
    ).apply(pd.to_numeric, errors="coerce")
    profit = raw.ROYYR1.clip(lower=0).where(raw.RENTPROF != 2, 0).fillna(0)
    subrent = raw.SUBRENT.clip(lower=0).where(raw.HRPID == 1, 0).fillna(0)
    expected = pd.Series(
        ((profit + subrent) * WEEKS_IN_YEAR).to_numpy(),
        index=(raw.SERNUM * 1000 + raw.PERSON).astype(int),
    )
    built = person.set_index("person_id")["property_income"]
    np.testing.assert_allclose(built.reindex(expected.index), expected)
    assert (built.drop(expected.index) == 0).all()
    # The landlord carrier holds wherever ROYYR1 is positive, a loss included,
    # though property_income counts that loss as zero.
    landlord = pd.Series(
        (raw.ROYYR1 > 0).to_numpy(),
        index=(raw.SERNUM * 1000 + raw.PERSON).astype(int),
    )
    carrier = person.set_index("person_id")["reports_rent_from_other_property"]
    assert carrier.dtype == bool
    assert carrier.reindex(landlord.index).tolist() == landlord.tolist()
    assert not carrier.drop(landlord.index).any()


@pytest.mark.parametrize("code", [-1.0, -9.0])
def test_household_subrent_column_floors_missing_value_codes(
    tmp_path: Path, code: float
) -> None:
    """A negative SUBRENT is an FRS missing-value code, not an amount.

    The household ``subrent`` column floors it at zero, as the reference
    person's ``property_income`` does, so later stages never read a negative
    sub-letting rent; a reported amount passes through annualised.
    """

    tables = _fixture_tables()
    for household in tables["househol"]:
        if household["SERNUM"] == 1:
            household["SUBRENT"] = code
    stage = _write_fixture(tmp_path, tables)

    frame = build_uk_frs_spine_frame(tmp_path, stage=stage)
    household = frame.table("household").set_index("household_id")

    assert household.loc[1, "subrent"] == 0
    assert household.loc[2, "subrent"] == pytest.approx(6 * WEEKS_IN_YEAR)


@pytest.mark.parametrize(
    ("alius", "expected"),
    [(1, 4.0), (2, 3.0), (3, 4.0)],
    ids=["usual", "not_usual", "no_usual"],
)
def test_spousal_maintenance_reads_the_usual_alimony_where_the_last_was_not(
    tmp_path: Path, alius: int, expected: float
) -> None:
    """ALIUS 2 (the last amount was not the usual one) reads ALUAMT; any other
    answer reads ALIAMT, beside APAMT (#1320; María's ruling of 2026-10-22)."""

    tables = _fixture_tables()
    for row in tables["adult"]:
        row.update(ALIUS=alius, ALUAMT=3.0, ALIAMT=4.0, APAMT=0.0)
    stage = _write_fixture(tmp_path, tables)
    person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")
    adults = person[person["age"] >= 16]
    assert adults["spousal_maintenance_income"].to_numpy() == pytest.approx(
        expected * WEEKS_IN_YEAR
    )


@pytest.mark.parametrize("column", ["ALIAMT", "ALUAMT", "ALIUS"])
def test_frs_spine_refuses_an_adult_tab_without_alimony(
    tmp_path: Path, column: str
) -> None:
    """A vintage without the alimony columns refuses; it never sets nobody's
    spousal maintenance."""

    tables = _fixture_tables()
    for row in tables["adult"]:
        row.pop(column)
    stage = _write_fixture(tmp_path, tables)
    with pytest.raises(KeyError, match=column):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_frs_spine_refuses_a_pension_tab_without_pentype(tmp_path: Path) -> None:
    """A vintage without PENTYPE refuses; it never reads every annuity and
    trust payment as a pension (microcosm#1428)."""

    tables = _fixture_tables()
    tables["pension"] = [
        {key: value for key, value in row.items() if key != "PENTYPE"}
        for row in tables["pension"]
    ]
    stage = _write_fixture(tmp_path, tables)

    with pytest.raises(ValueError, match="PENTYPE"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_frs_spine_refuses_an_adult_tab_without_sppadj(tmp_path: Path) -> None:
    """A vintage without SPPADJ refuses; it never sets nobody's paternity pay."""

    tables = _fixture_tables()
    tables["adult"] = [
        {key: value for key, value in row.items() if key != "SPPADJ"}
        for row in tables["adult"]
    ]
    stage = _write_fixture(tmp_path, tables)

    with pytest.raises(KeyError, match="no SPPADJ column"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_frs_spine_refuses_raw_ids_that_reach_the_first_copy_id_field(
    tmp_path: Path,
) -> None:
    """A synthetic sernum of 100,000 puts its person ids (sernum x 1000 + p)
    at the copy-id table's first radix, 10**8, which the copy layers' fields
    sit above; the spine refuses it by count, never naming the id
    (microcosm#931)."""

    tables = _fixture_tables()
    for rows in tables.values():
        for row in rows:
            if row.get("SERNUM") == 2:
                row["SERNUM"] = 100_000
    stage = _write_fixture(tmp_path, tables)

    with pytest.raises(
        ValueError,
        match=r"^1 of the raw FRS person_id values reach the 'vintage' copy-id field",
    ) as caught:
        build_uk_frs_spine_frame(tmp_path, stage=stage)
    assert "100000001" not in str(caught.value)


@pytest.mark.parametrize(
    ("job", "sic", "expected"),
    [
        # A director owning more than half of the company, as their first job,
        # in a trade: like a sole owner, main employment, trading.
        (
            {"DIRECTOR": 1, "NATURE": 4, "DIRPERC": 2, "JOBTYPE": 1},
            84,
            (True, True, True, True, False, 900.0),
        ),
        # NATURE 1 names a director too; SIC division 68 is real estate.
        (
            {"DIRECTOR": 2, "NATURE": 1, "DIRPERC": 3, "JOBTYPE": 1},
            68,
            (True, True, True, False, True, 900.0),
        ),
        # A second job's company: no SIC, so neither trade nor property.
        (
            {"DIRECTOR": 1, "NATURE": 4, "DIRPERC": 1, "JOBTYPE": 2},
            84,
            (True, True, False, False, False, 900.0),
        ),
        # Less than half of the company: an investor, not an owner.
        (
            {"DIRECTOR": 1, "NATURE": 4, "DIRPERC": 4, "JOBTYPE": 1},
            84,
            (False, False, False, False, False, 0.0),
        ),
    ],
)
def test_owner_managers_come_from_the_job_tab(
    tmp_path: Path, job: dict, sic: int, expected: tuple
) -> None:
    """A director owning at least half of a company stands as its sole owner
    or partner (María's ruling of 2026-10-16, microcosm#1095)."""

    tables = _fixture_tables()
    tables["job"][0].update({**job, "DIVIDEND": 900.0})
    adult_1 = next(row for row in tables["adult"] if row["SERNUM"] == 1)
    adult_1["SIC"] = sic
    frame = build_uk_frs_spine_frame(tmp_path, stage=_write_fixture(tmp_path, tables))
    person = frame.table("person")
    adult = person.loc[person["person_id"] == 1001].iloc[0]

    assert tuple(adult[column] for column in OWNER_MANAGER_COLUMNS) == expected
    # Nobody else in the fixture holds a job: the inputs keep their defaults.
    others = person.loc[person["person_id"] != 1001, list(OWNER_MANAGER_COLUMNS)]
    assert not others.iloc[:, :5].to_numpy().any()
    assert (others["owned_company_income_share"] == 0).all()


def test_frs_spine_refuses_a_job_tab_without_the_director_answers(
    tmp_path: Path,
) -> None:
    tables = _fixture_tables()
    tables["job"] = [
        {key: value for key, value in row.items() if key != "DIRPERC"}
        for row in tables["job"]
    ]
    stage = _write_fixture(tmp_path, tables)

    with pytest.raises(KeyError, match="owner-managers cannot be set"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_is_blind_reads_blind_registration_on_the_adult_and_child_tabs(
    tmp_path: Path,
) -> None:
    """``is_blind`` is SPCREG1 registration, never partial sight (uk-data#523)."""

    tables = _fixture_tables()
    adult_1 = next(row for row in tables["adult"] if row["SERNUM"] == 1)
    adult_2 = next(row for row in tables["adult"] if row["SERNUM"] == 2)
    # Registered blind; registered partially sighted only; and the child tab
    # asks the same registration question.
    adult_1.update({"SPCREG1": 1, "SPCREG2": 2})
    adult_2.update({"SPCREG1": 2, "SPCREG2": 1})
    tables["child"][0]["SPCREG1"] = 1
    stage = _write_fixture(tmp_path / "registered", tables)

    person = build_uk_frs_spine_frame(tmp_path / "registered", stage=stage).table(
        "person"
    )
    blind = person.set_index("person_id")["is_blind"]

    assert blind.dtype == bool
    assert blind.to_dict() == {1001: True, 1002: True, 2001: False}

    # A person the question was not asked of (blank SPCREG1) is not blind.
    stage = _write_fixture(tmp_path / "unasked")
    person = build_uk_frs_spine_frame(tmp_path / "unasked", stage=stage).table("person")
    assert not person["is_blind"].any()


def test_esa_support_group_is_read_from_the_esa_rows(tmp_path: Path) -> None:
    """``esa_includes_support_component`` reads ESAGROUP (VAR3) on ESA rows.

    The fixture's adult in household 1 reports ESA in the work-related activity
    group and in the assessment phase, so the column is false for them and
    true for everyone else, the engine's own default (microcosm#1095).
    """

    stage = _write_fixture(tmp_path / "groups")
    person = build_uk_frs_spine_frame(tmp_path / "groups", stage=stage).table("person")
    group = person.set_index("person_id")["esa_includes_support_component"]
    assert group.dtype == bool
    assert group.to_dict() == {1001: False, 1002: True, 2001: True}

    # One ESA row in the support group is enough.
    tables = _fixture_tables()
    esa_rows = [row for row in tables["benefits"] if row["BENEFIT"] == 16]
    esa_rows[0]["VAR3"] = 2
    stage = _write_fixture(tmp_path / "support", tables)
    person = build_uk_frs_spine_frame(tmp_path / "support", stage=stage).table("person")
    assert person["esa_includes_support_component"].all()

    # A benefits tab without VAR3 refuses rather than set nobody's group.
    tables = _fixture_tables()
    tables["benefits"] = [
        {key: value for key, value in row.items() if key != "VAR3"}
        for row in tables["benefits"]
    ]
    stage = _write_fixture(tmp_path / "unasked", tables)
    with pytest.raises(KeyError, match="no VAR3 column"):
        build_uk_frs_spine_frame(tmp_path / "unasked", stage=stage)


@pytest.mark.parametrize(
    ("code", "expected"),
    [(1, False), (2, True), (3, False), (0, True)],
    ids=["work_related_activity", "support", "assessment", "no_group"],
)
def test_each_esa_group_code_sets_the_support_component_on_its_own(
    tmp_path: Path, code: int, expected: bool
) -> None:
    """One ESA row with one ESAGROUP code, so each code is pinned on its own
    (Vahid's review of microcosm#1299): the work-related activity group (1)
    and the assessment phase (3) lie outside the support group (2), and any
    other code records no group, which leaves the engine's default."""

    tables = _fixture_tables()
    esa_rows = [row for row in tables["benefits"] if row["BENEFIT"] == 16]
    kept = esa_rows[0]
    tables["benefits"] = [
        row for row in tables["benefits"] if row["BENEFIT"] != 16 or row is kept
    ]
    kept["VAR3"] = code
    stage = _write_fixture(tmp_path / f"code_{code}", tables)
    person = build_uk_frs_spine_frame(tmp_path / f"code_{code}", stage=stage).table(
        "person"
    )
    group = person.set_index("person_id")["esa_includes_support_component"]
    assert group.to_dict() == {1001: expected, 1002: True, 2001: True}


def test_birth_months_are_spread_at_the_frs_weights_and_kept_by_copies(
    tmp_path: Path,
) -> None:
    """The spine stores ``months_since_last_birthday`` spread the engine's way
    at each household's GROSS4, and an SPI support copy keeps its source
    person's months (Vahid's review of microcosm#1271)."""

    tables = _fixture_tables()
    # Both adults are then men aged 40: one stratum holding households of
    # weight 10 and 20. A person alone in a stratum sits mid-year whatever the
    # weight, so without this the months could not tell the weights apart.
    adult_2 = next(row for row in tables["adult"] if row["SERNUM"] == 2)
    adult_2["SEX"] = 1
    stage = _write_fixture(tmp_path, tables)
    frame = build_uk_frs_spine_frame(tmp_path, stage=stage)
    person = frame.table("person")

    gross4 = {row["SERNUM"]: float(row["GROSS4"]) for row in tables["househol"]}
    weights = person["person_household_id"].map(gross4).to_numpy(dtype=float)
    assert not np.isnan(weights).any()
    draw = {
        "age": person["age"].to_numpy(),
        "is_male": person["gender"].eq("MALE").to_numpy(),
        "person_ids": person["person_id"].to_numpy(),
    }
    expected = uk_months_since_last_birthday(**draw, weights=weights)
    equal_weights = uk_months_since_last_birthday(**draw, weights=np.ones(len(person)))

    np.testing.assert_array_equal(person[UK_BIRTH_MONTH_COLUMN].to_numpy(), expected)
    # The fixture can tell the FRS weights from equal weights, and no month is
    # left at zero.
    assert not np.array_equal(expected, equal_weights)
    assert (expected > 0.0).all()

    tables_with_weights = engine_tables(frame)
    support = create_uk_spi_support_tables(
        person=tables_with_weights["person"],
        benunit=tables_with_weights["benunit"],
        household=tables_with_weights["household"],
        expected_spi_households=None,
    )
    copies = support.person[
        support.person[support_channel_column("person")]
        == SPI_SYNTHETIC_SUPPORT_CHANNEL
    ]
    assert len(copies) == len(person)
    source_months = person.set_index("person_id")[UK_BIRTH_MONTH_COLUMN]
    np.testing.assert_array_equal(
        copies[UK_BIRTH_MONTH_COLUMN].to_numpy(),
        source_months.loc[copies[support_source_id_column("person")]].to_numpy(),
    )


def test_person_types_follow_the_adult_and_child_tables(tmp_path: Path) -> None:
    """Claimant or partner is the adult table, HBAI dependent child the child
    table (uk-data#524, uk-data#486), whatever the ages say."""

    tables = _fixture_tables()
    # A 19-year-old on the child table stays a dependent child, and a
    # 17-year-old partner on the adult table is a claimant's partner.
    tables["child"][0]["AGE"] = 19
    tables["adult"].append(
        {
            **tables["adult"][0],
            "PERSON": 2,
            "UPERSON": 2,
            "HRPID": 0,
            "AGE": 17,
            "MARITAL": 2,
            "RELHRP": 2,
            "R01": 2,
            "R02": "",
        }
    )
    stage = _write_fixture(tmp_path, tables)

    person = (
        build_uk_frs_spine_frame(tmp_path, stage=stage)
        .table("person")
        .set_index("person_id")
    )

    assert person["is_claimant_or_partner"].to_dict() == {
        1001: True,
        1002: False,
        2001: True,
        2002: True,
    }
    assert (
        person["is_hbai_dependent_child"] == ~person["is_claimant_or_partner"]
    ).all()
    assert person["is_claimant_or_partner"].dtype == bool


def test_a_benefit_unit_with_three_adult_records_refuses(tmp_path: Path) -> None:
    tables = _fixture_tables()
    for number in (2, 3):
        tables["adult"].append(
            {**tables["adult"][0], "PERSON": number, "UPERSON": number, "HRPID": 0}
        )
    stage = _write_fixture(tmp_path, tables)

    # Adult-table membership is always a single claimant or a couple
    # (uk-data#524), so a third adult record refuses the build.
    with pytest.raises(ValueError, match="one or two adult-table records"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_a_dependent_child_at_uperson_2_is_not_a_partner(tmp_path: Path) -> None:
    # A dependent child can be UPERSON 2 under a single head (raw FRS 2020-21
    # to 2024-25 all have such records): UPERSON alone would make a
    # 17-year-old the lone parent's partner.
    tables = _fixture_tables()
    tables["child"][0].update({"UPERSON": 2, "AGE": 17})
    stage = _write_fixture(tmp_path, tables)
    person = (
        build_uk_frs_spine_frame(tmp_path, stage=stage)
        .table("person")
        .set_index("person_id")
    )
    assert person["is_claimant_or_partner"].to_dict() == {
        1001: True,
        1002: False,
        2001: True,
    }
    assert not person.loc[1002, "is_benunit_head"]


def test_a_benefit_unit_with_no_adult_record_refuses(tmp_path: Path) -> None:
    # A unit holding only a child record. With DEPCHLDB 0 the dependant-count
    # rule would make the child its claimant; adult-table membership refuses.
    tables = _fixture_tables()
    tables["child"].append({**tables["child"][0], "BENUNIT": 2, "PERSON": 3})
    tables["benunit"].append({**tables["benunit"][1], "BENUNIT": 2, "DEPCHLDB": 0})
    stage = _write_fixture(tmp_path, tables)
    with pytest.raises(ValueError, match="one or two adult-table records"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_claimant_roles_must_agree_with_the_dependant_count(tmp_path: Path) -> None:
    # DEPCHLDB 0 beside a child record: the dependant-count rule would make the
    # child a UC claimant while the adult table makes them a dependant, and
    # policyengine-uk derives is_uc_claimant from is_claimant_or_partner.
    tables = _fixture_tables()
    tables["benunit"][1]["DEPCHLDB"] = 0
    stage = _write_fixture(tmp_path, tables)
    with pytest.raises(
        ValueError,
        match=(
            r"must be the same roles\. 1 benefit unit\(s\) have a DEPCHLDB other "
            r"than their child-record count, and 0 child record\(s\) are at UPERSON 1"
        ),
    ):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_a_child_record_at_uperson_1_refuses(tmp_path: Path) -> None:
    # is_benunit_head reads UPERSON 1 on either tab, so a child record there
    # would be a second head: the dependant-count rule makes it a UC claimant
    # while the adult table makes it a dependant. Raw FRS 2020-21 to 2024-25
    # have exactly one UPERSON 1 adult per unit and no child at UPERSON 1.
    tables = _fixture_tables()
    tables["child"][0]["UPERSON"] = 1
    stage = _write_fixture(tmp_path, tables)
    with pytest.raises(
        ValueError,
        match=(
            r"must be the same roles\. 0 benefit unit\(s\) have a DEPCHLDB other "
            r"than their child-record count, and 1 child record\(s\) are at UPERSON 1"
        ),
    ):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


@st.composite
def _frs_benefit_units(draw):
    """FRS-shaped records: units of one or two adult records plus children.

    Adult records are aged 16-80 with UPERSON 1 (head) and 2 (partner); child
    records are aged 0-19 and carry UPERSON 2 or above, as raw FRS 2020-21 to
    2024-25 do. Rows arrive in a random order.
    """
    rows = []
    for household in range(1, draw(st.integers(1, 5)) + 1):
        person = 0
        for benunit in range(1, draw(st.integers(1, 3)) + 1):
            n_adults = draw(st.integers(1, 2))
            for index in range(n_adults + draw(st.integers(0, 4))):
                person += 1
                adult = index < n_adults
                rows.append(
                    {
                        "person_id": household * 1000 + person,
                        "benunit_id": household * 100 + benunit,
                        "adult": adult,
                        "age": draw(
                            st.integers(16, 80) if adult else st.integers(0, 19)
                        ),
                        "uperson": index + 1 if adult else draw(st.integers(2, 9)),
                    }
                )
    frame = pd.DataFrame(rows)
    order = draw(st.permutations(range(len(frame))))
    return frame.iloc[list(order)].reset_index(drop=True)


def _roles(frame: pd.DataFrame) -> np.ndarray:
    return frs_claimant_or_partner(
        frame["person_id"],
        frame["benunit_id"],
        frame.loc[frame["adult"], "person_id"],
    )


@settings(max_examples=300, deadline=None)
@given(_frs_benefit_units())
def test_claimant_or_partner_properties(frame: pd.DataFrame) -> None:
    role = _roles(frame)
    adult = frame["adult"].to_numpy()
    assert role.dtype == bool
    assert (role == adult).all()
    per_unit = pd.Series(role).groupby(frame["benunit_id"].to_numpy()).sum()
    assert per_unit.between(1, 2).all()
    # Never a child record; always everyone aged 20 or more (FRS dependants are
    # 19 at most) and every head.
    assert not (role & ~adult).any()
    assert role[frame["age"].to_numpy() >= 20].all()
    assert role[adult & (frame["uperson"] == 1).to_numpy()].all()


@settings(max_examples=200, deadline=None)
@given(_frs_benefit_units(), st.randoms(use_true_random=False))
def test_claimant_or_partner_ignores_record_order(frame: pd.DataFrame, rng) -> None:
    order = list(range(len(frame)))
    rng.shuffle(order)
    shuffled = frame.iloc[order].reset_index(drop=True)
    by_person = dict(zip(frame["person_id"], _roles(frame), strict=True))
    assert [by_person[p] for p in shuffled["person_id"]] == _roles(shuffled).tolist()


@settings(max_examples=300, deadline=None)
@given(_frs_benefit_units())
def test_claimant_or_partner_agrees_with_the_dependant_count_rule(
    frame: pd.DataFrame,
) -> None:
    # Differential: where each unit's dependant count is its number of child
    # records and no child record is at UPERSON 1 (every unit of the pinned
    # FRS 2024-25), the UC rule (head, or adult with dependants, or any member
    # of a childless unit) and adult-table membership name the same people.
    # The generator draws no child head; test_a_child_record_at_uperson_1_refuses
    # covers that case.
    adult = frame["adult"].to_numpy()
    children = pd.Series(~adult).groupby(frame["benunit_id"].to_numpy()).sum()
    benunit_ids = np.sort(frame["benunit_id"].unique())
    person = pd.DataFrame(
        {
            "person_benunit_id": frame["benunit_id"],
            # The spine reads UPERSON 1 on either tab as the head.
            "is_benunit_head": (frame["uperson"] == 1).to_numpy(),
            "is_parent": adult & frame["benunit_id"].map(children).gt(0).to_numpy(),
        }
    )
    benunit = pd.DataFrame(
        {
            "benunit_id": benunit_ids,
            "dependent_children": children.reindex(benunit_ids).to_numpy(),
        }
    )
    assert (frs_uc_claimant_mask(person, benunit) == _roles(frame)).all()


@settings(max_examples=200, deadline=None)
@given(_frs_benefit_units(), st.data())
def test_claimant_or_partner_refuses_no_or_a_third_adult(
    frame: pd.DataFrame, data
) -> None:
    benunit = data.draw(st.sampled_from(sorted(frame["benunit_id"].unique())))
    members = (frame["benunit_id"] == benunit).to_numpy()
    if data.draw(st.booleans()):
        frame = frame.assign(adult=frame["adult"] & ~members)
    else:
        n_extra = 3 - int(frame.loc[members, "adult"].sum())
        start = int(frame["person_id"].max()) + 1
        extra = pd.DataFrame(
            {
                "person_id": range(start, start + n_extra),
                "benunit_id": benunit,
                "adult": True,
                "age": 40,
                "uperson": 2,
            }
        )
        frame = pd.concat([frame, extra], ignore_index=True)
    with pytest.raises(ValueError, match="one or two adult-table records"):
        _roles(frame)


def _shared_household_tables(
    *, hhstat: int, srentamt: object = "", hbothamt: float = 0.0, uchousel: object = ""
) -> dict[str, list[dict[str, object]]]:
    """Household 2 with a second benefit unit (its own adult) beside the first."""

    tables = _fixture_tables()
    household_2 = next(row for row in tables["househol"] if row["SERNUM"] == 2)
    household_2["HHSTAT"] = hhstat
    adult_2 = next(row for row in tables["adult"] if row["SERNUM"] == 2)
    tables["adult"].append(
        {
            **adult_2,
            "BENUNIT": 2,
            "PERSON": 2,
            "UPERSON": 1,
            "HRPID": 0,
            "SRENTAMT": srentamt,
        }
    )
    tables["benunit"].append(
        {
            "SERNUM": 2,
            "BENUNIT": 2,
            "FAMTYPB2": 5,
            "DEPCHLDB": 0,
            "TOTCAPB4": 50.0,
            "HBOTHAMT": hbothamt,
        }
    )
    tables["benefits"].append(
        {**_uc_row(2, ""), "BENUNIT": 2, "PERSON": 2, "UCHOUSEL": uchousel}
    )
    return tables


@pytest.mark.parametrize(
    ("hhstat", "answers", "liable"),
    [
        (2, {"srentamt": 40.0}, True),
        (2, {"hbothamt": 25.0}, True),
        (2, {"uchousel": 60.0}, True),
        (2, {}, False),
        (1, {"srentamt": 40.0}, False),
    ],
)
def test_a_later_unit_of_a_shared_household_shares_its_rent(
    tmp_path: Path, hhstat: int, answers: dict, liable: bool
) -> None:
    """uk-data#512: shared households only, later units with rent evidence."""

    tables = _shared_household_tables(hhstat=hhstat, **answers)
    stage = _write_fixture(tmp_path, tables)

    benunit = (
        build_uk_frs_spine_frame(tmp_path, stage=stage)
        .table("benunit")
        .set_index("benunit_id")
    )

    assert benunit["liable_for_share_of_household_rent"].to_dict() == {
        101: False,
        201: False,
        202: liable,
    }


@pytest.mark.parametrize(("convbl", "boarder"), [(1, True), (2, False), ("", False)])
def test_rent_paid_to_the_householder_splits_on_meals(
    tmp_path: Path, convbl: object, boarder: bool
) -> None:
    tables = _fixture_tables()
    adult_1 = next(row for row in tables["adult"] if row["SERNUM"] == 1)
    adult_1.update({"CVPAY": 80.0, "CONVBL": convbl})
    stage = _write_fixture(tmp_path, tables)

    adult = (
        build_uk_frs_spine_frame(tmp_path, stage=stage)
        .table("person")
        .set_index("person_id")
        .loc[1001]
    )

    paid = 80.0 * WEEKS_IN_YEAR
    assert adult["rent_paid_as_boarder"] == pytest.approx(paid if boarder else 0.0)
    assert adult["rent_paid_as_lodger"] == pytest.approx(0.0 if boarder else paid)


@pytest.mark.parametrize("couple_has_children", [False, True])
def test_uc_claimant_input_uses_frs_membership_not_age_or_marriage(
    tmp_path: Path, couple_has_children: bool
) -> None:
    tables = _fixture_tables()
    # A lone parent with a 19-year-old child remains a single claimant.
    tables["child"][0]["AGE"] = 19
    # A young cohabiting partner is a claimant even below the generic adult age.
    tables["adult"].append(
        {
            **tables["adult"][0],
            "PERSON": 2,
            "UPERSON": 2,
            "HRPID": 0,
            "AGE": 17,
            "MARITAL": 2,
            "RELHRP": 2,
            "R01": 2,
            "R02": "",
        }
    )
    tables["adult"][0]["R02"] = 2
    tables["benunit"][0]["FAMTYPB2"] = 6
    if couple_has_children:
        tables["benunit"][0]["DEPCHLDB"] = 1
        tables["child"].append(
            {**tables["child"][0], "SERNUM": 2, "PERSON": 3, "AGE": 18, "R02": 3}
        )
        tables["adult"][0]["R03"] = 7
        tables["adult"][-1]["R03"] = 7
    stage = _write_fixture(tmp_path, tables)
    frame = build_uk_frs_spine_frame(tmp_path, stage=stage)
    person = frame.table("person").set_index("person_id")
    expected = {1001: True, 1002: False, 2001: True, 2002: True}
    if couple_has_children:
        expected[2003] = False
    assert person["is_uc_claimant"].to_dict() == expected
    assert person["is_uc_claimant"].dtype == bool
    assert not frame.table("benunit").set_index("benunit_id").loc[201, "is_married"]


def test_benefit_code_splits_are_ported(tmp_path: Path) -> None:
    stage = _write_fixture(tmp_path)

    adult = (
        build_uk_frs_spine_frame(tmp_path, stage=stage)
        .table("person")
        .loc[lambda frame: frame["person_id"] == 1001]
        .iloc[0]
    )

    assert adult["child_benefit_reported"] == pytest.approx(7 * WEEKS_IN_YEAR)
    assert adult["jsa_contrib_reported"] == pytest.approx(2 * WEEKS_IN_YEAR)
    assert adult["jsa_income_reported"] == pytest.approx(3 * WEEKS_IN_YEAR)
    assert adult["esa_contrib_reported"] == pytest.approx(4 * WEEKS_IN_YEAR)
    assert adult["esa_income_reported"] == pytest.approx(5 * WEEKS_IN_YEAR)
    assert adult["bsp_reported"] == pytest.approx(_BSP_STANDARD_WEEKLY * WEEKS_IN_YEAR)
    assert adult["widowed_parents_allowance_reported"] == 0.0


@pytest.mark.parametrize(
    ("weekly", "payment"),
    [
        # Each monthly rate at 12/52 and at four weeks, and 1% either side.
        (350 * 12 / 52, "bsp"),
        (350 / 4, "bsp"),
        (100 * 12 / 52, "bsp"),
        (100 / 4, "bsp"),
        (350 * 12 / 52 * 1.0099, "bsp"),
        (100 * 12 / 52 * 0.9901, "bsp"),
        # Off every rate: Widowed Parent's Allowance, at its 2024-25 full
        # rate and 1% above it, at a reduced rate, and just outside the band.
        (148.40, "wpa"),
        (148.40 * 1.0099, "wpa"),
        (65.0, "wpa"),
        (350 * 12 / 52 * 1.011, "wpa"),
        (100 / 4 * 0.989, "wpa"),
        # Above the allowance's rate and at no rate (a lump sum, a part month
        # or a misreport): the payment (Vahid's review of #1383, item 12).
        (148.40 * 1.011, "bsp"),
        (3_500 / 4, "bsp"),
        # A lump sum spread over the year reads as a reduced allowance: the
        # rule cannot tell the two apart below the allowance's rate.
        (2_500 / 52, "wpa"),
    ],
)
def test_code_6_splits_at_the_bereavement_support_payment_rates(
    tmp_path: Path, weekly: float, payment: str
) -> None:
    """A code-6 amount at a Bereavement Support Payment rate stays
    bsp_reported; one at Widowed Parent's Allowance's rate or below it is the
    allowance, which policyengine-uk 2.149.0 gives its own input (#1222,
    pe-uk#2572); any other stays bsp_reported."""

    assert BSP_MONTHLY_RATES == (350.0, 100.0)
    assert WPA_WEEKLY_RATE == 148.40
    tables = _fixture_tables()
    (row,) = [entry for entry in tables["benefits"] if entry["BENEFIT"] == 6]
    row["BENAMT"] = weekly
    stage = _write_fixture(tmp_path, tables)
    person = (
        build_uk_frs_spine_frame(tmp_path, stage=stage)
        .table("person")
        .set_index("person_id")
    )
    columns = {"bsp": "bsp_reported", "wpa": "widowed_parents_allowance_reported"}
    assert person.loc[1001, columns[payment]] == pytest.approx(weekly * WEEKS_IN_YEAR)
    other = columns["wpa" if payment == "bsp" else "bsp"]
    assert person[other].eq(0.0).all()
    assert person.drop(index=1001)[columns[payment]].eq(0.0).all()


def test_bonuses_are_summed_gross_over_the_year(tmp_path: Path) -> None:
    """A bonus given after tax adds back its imputed weekly tax over the year;
    BONAMT is the sum received, not weekly (#1340)."""

    stage = _write_fixture(tmp_path, _fixture_tables())
    person = (
        build_uk_frs_spine_frame(tmp_path, stage=stage)
        .table("person")
        .set_index("person_id")
    )
    assert person.loc[1001, "frs_bonus_amount"] == pytest.approx(
        1_000.0 + 500.0 + 2.0 * WEEKS_IN_YEAR
    )
    assert person.drop(index=1001)["frs_bonus_amount"].eq(0.0).all()


@pytest.mark.parametrize("column", ["BONAMT1", "BONTAX3", "BONTXAM6"])
def test_frs_spine_refuses_a_job_tab_without_the_bonus_fields(
    tmp_path: Path, column: str
) -> None:
    tables = _fixture_tables()
    for row in tables["job"]:
        row.pop(column)
    stage = _write_fixture(tmp_path, tables)
    with pytest.raises(KeyError, match=column.lower()):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def _company_car_carriers(tmp_path: Path, tables: dict) -> pd.DataFrame:
    frame = build_uk_frs_spine_frame(tmp_path, stage=_write_fixture(tmp_path, tables))
    return frame.table("person").set_index("person_id")[
        list(FRS_COMPANY_CAR_CARRIER_COLUMNS)
    ]


@pytest.mark.parametrize(
    ("answers", "expected"),
    [
        # A diesel listed at GBP 30,001 to 40,000, with fuel for private use and
        # a contribution to its cost.
        (
            {
                "EXPBEN01": 1,
                "EXPBEN03": 1,
                "CARVAL": 8,
                "FUELTYP": 2,
                "CARCON": 1,
                "CARAMT": 1_500.0,
            },
            (8, 2, True, 1_500.0),
        ),
        # "Don't know" for the band and the fuel; no contribution.
        (
            {"EXPBEN01": 1, "CARVAL": 10, "FUELTYP": 6, "CARCON": 2},
            (10, 6, False, 0.0),
        ),
        # A car whose band and fuel are unanswered carries the unknown codes.
        ({"EXPBEN01": 1}, (10, 6, False, 0.0)),
        # A contribution with a missing-value amount counts as none.
        (
            {"EXPBEN01": 1, "CARVAL": 5, "FUELTYP": 1, "CARCON": 1, "CARAMT": -9},
            (5, 1, False, 0.0),
        ),
        # A van's list price is asked too, but without EXPBEN01 there is no car.
        ({"CARVAL": 7, "CARCON": 1, "CARAMT": 900.0}, (0, 0, False, 0.0)),
    ],
)
def test_company_car_carriers_come_from_the_job_tab(
    tmp_path: Path, answers: dict, expected: tuple
) -> None:
    """The company_cars stage's carriers (dashboard #316)."""

    tables = _fixture_tables()
    tables["job"][0].update(answers)
    carriers = _company_car_carriers(tmp_path, tables)
    assert tuple(carriers.loc[1001]) == expected
    assert carriers["frs_company_car_price_band"].dtype == "int64"
    assert carriers["frs_company_car_fuel_code"].dtype == "int64"
    # Nobody else in the fixture holds a job, so nobody else has a car.
    others = carriers.drop(index=1001)
    assert not others.to_numpy(dtype=float).any()


def test_the_company_car_code_views_follow_their_definitions() -> None:
    """CARVAL's bands and FUELTYP's codes are defined once here and the
    company_cars stage reads them (docs/shared-constants.md)."""

    assert FRS_COMPANY_CAR_PRICE_BANDS == tuple(range(1, 10))
    assert FRS_COMPANY_CAR_PRICE_BAND_OPEN == 9
    bounds = list(FRS_COMPANY_CAR_PRICE_BAND_BOUNDS.values())
    # The bands tile from zero, each opening where the last closes; the top is open.
    assert bounds[0][0] == 0.0 and bounds[-1][1] is None
    assert [low for low, _ in bounds[1:]] == [high for _, high in bounds[:-1]]
    assert FRS_COMPANY_CAR_FUEL_CODES == tuple(range(1, 6))
    assert (FRS_COMPANY_CAR_FUEL_HYBRID, FRS_COMPANY_CAR_FUEL_ELECTRIC) == (3, 4)


def test_a_persons_main_job_car_is_their_company_car(tmp_path: Path) -> None:
    """One car per person, as in the engine: the lowest JOBTYPE's, whatever the
    tab's order."""

    tables = _fixture_tables()
    main = tables["job"][0]
    second = {**main, "JOBTYPE": 2, "EXPBEN01": 1, "CARVAL": 3, "FUELTYP": 1}
    main.update({"EXPBEN01": 1, "CARVAL": 9, "FUELTYP": 4})
    tables["job"] = [second, main]
    carriers = _company_car_carriers(tmp_path, tables)
    assert tuple(carriers.loc[1001]) == (9, 4, False, 0.0)


@pytest.mark.parametrize("column", ["EXPBEN01", "CARVAL", "CARAMT"])
def test_frs_spine_refuses_a_job_tab_without_the_company_car_answers(
    tmp_path: Path, column: str
) -> None:
    tables = _fixture_tables()
    for row in tables["job"]:
        row.pop(column)
    stage = _write_fixture(tmp_path, tables)
    with pytest.raises(KeyError, match="company cars cannot be set"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_war_widows_pension_leaves_bereavement_support(tmp_path: Path) -> None:
    """FRS code 9, War Widow's or Widower's Pension, goes to its own input
    (pe-uk#2382), and Bereavement Support Payment keeps code 6 alone (#1222)."""

    tables = _fixture_tables()
    tables["benefits"].append(
        {
            "SERNUM": 1,
            "BENUNIT": 1,
            "PERSON": 1,
            "BENEFIT": 9,
            "VAR2": 0,
            "BENAMT": 8.0,
            "UCSTART": "",
            "UCLCW": "",
            "UCCAREEL": "",
            "UCHOUSEL": "",
        }
    )
    stage = _write_fixture(tmp_path, tables)
    person = (
        build_uk_frs_spine_frame(tmp_path, stage=stage)
        .table("person")
        .set_index("person_id")
    )

    assert person.loc[1001, "bsp_reported"] == pytest.approx(
        _BSP_STANDARD_WEEKLY * WEEKS_IN_YEAR
    )
    assert person.loc[1001, "war_widows_pension_reported"] == pytest.approx(
        8 * WEEKS_IN_YEAR
    )
    assert person.drop(index=1001)["war_widows_pension_reported"].eq(0.0).all()


def test_scottish_disability_payments_land_in_the_pip_and_dla_columns() -> None:
    """ADP and CDP rows map to the columns of the benefits they replace (uk-data#500).

    Adult Disability Payment (117 daily living, 118 mobility) mirrors PIP and Child
    Disability Payment (121 care, 122 mobility) mirrors DLA; the benefit recovery
    codes 69 and 70 are deductions and reach no reported amount.
    """

    person = pd.DataFrame({"person_id": [1001, 1002, 1003]})
    pe_person = pd.DataFrame(index=person.index)
    benefits = pd.DataFrame(
        {
            "person_id": [1001, 1001, 1002, 1002, 1003, 1003, 1001, 1002],
            "benefit": [117, 118, 121, 122, 96, 1, 69, 70],
            "var2": [0] * 8,
            "var3": [0] * 8,
            "benamt": [110.40, 28.70, 72.65, 28.70, 73.90, 29.20, 9.0, 11.0],
        }
    )

    _add_benefits(pe_person, person, benefits)

    weekly = pe_person.div(WEEKS_IN_YEAR)
    assert weekly["pip_dl_reported"].tolist() == pytest.approx([110.40, 0.0, 73.90])
    assert weekly["pip_m_reported"].tolist() == pytest.approx([28.70, 0.0, 0.0])
    assert weekly["dla_sc_reported"].tolist() == pytest.approx([0.0, 72.65, 29.20])
    assert weekly["dla_m_reported"].tolist() == pytest.approx([0.0, 28.70, 0.0])
    # With no ESA rows, nobody's ESA group is recorded outside the support group.
    assert pe_person["esa_includes_support_component"].all()
    reported = pe_person.drop(
        columns=["winter_fuel_allowance_reported", "esa_includes_support_component"]
    )
    assert reported.to_numpy().sum() == pytest.approx(
        (110.40 + 28.70 + 72.65 + 28.70 + 73.90 + 29.20) * WEEKS_IN_YEAR
    )


def _recipient_rows() -> pd.DataFrame:
    """One household's disability benefit rows, as the normalized BENEFITS table.

    Person 1 is a parent, 2 a child with DLA on her own row, 3 and 4 children
    whose Child Disability Payment sits on the parent's row (WHOREC names them).
    """

    return pd.DataFrame(
        {
            "household_id": [1] * 8,
            "person_id": [1001, 1001, 1001, 1002, 1001, 1001, 1001, 1001],
            "benefit": [121, 122, 121, 1, 12, 19, 96, 13],
            "var2": [0] * 8,
            "var3": [0] * 8,
            "benamt": [72.65, 28.70, 100.0, 29.20, 72.65, 50.0, 73.90, 83.30],
            # 3 and 4: the children; 2: her own row; 97: someone outside the
            # household; 9: a person number the household doesn't hold; -1:
            # missing. The income support and Carer's Allowance rows name a
            # child too, and never move.
            "whorec1": [3, 3, 3, 2, 97, 3, 9, 3],
            "whorec2": [-1, -1, 4, -1, -1, -1, -1, -1],
            "whorec3": [-1] * 8,
            "whorec4": [-1] * 8,
            "whorec5": [-1] * 8,
        }
    )


def test_disability_benefits_move_to_the_household_member_they_are_for() -> None:
    """A Child Disability Payment row on a parent's record moves to the child (A3a).

    The FRS records it on the receiving adult's row with WHOREC naming the
    child; a row naming two children splits evenly, and a row naming its own
    person, someone outside the household or a person number the household
    doesn't hold stays, as every non-disability row does.
    """

    rows = _recipient_rows()
    moved, evidence = benefits_by_recipient(rows, [1001, 1002, 1003, 1004])

    by_person = (
        moved.assign(weekly=moved["benamt"])
        .groupby(["person_id", "benefit"])["weekly"]
        .sum()
    )
    assert by_person[(1003, 121)] == pytest.approx(72.65 + 50.0)
    assert by_person[(1004, 121)] == pytest.approx(50.0)
    assert by_person[(1003, 122)] == pytest.approx(28.70)
    assert (1001, 121) not in by_person and (1001, 122) not in by_person
    # The child's own DLA, the AA naming someone outside the household and the
    # PIP naming a person number the household doesn't hold stay put.
    assert by_person[(1002, 1)] == pytest.approx(29.20)
    assert by_person[(1001, 12)] == pytest.approx(72.65)
    assert by_person[(1001, 96)] == pytest.approx(73.90)
    # Other benefits never move, whatever WHOREC says.
    assert by_person[(1001, 19)] == pytest.approx(50.0)
    assert by_person[(1001, 13)] == pytest.approx(83.30)
    # Nothing is gained or lost.
    assert moved["benamt"].sum() == pytest.approx(rows["benamt"].sum())

    assert evidence["rule"] == BENEFIT_RECIPIENT_RULE
    # One or two rows of each kind: the receipt rounds them, never exact.
    assert evidence["rows_moved"] == "<3"
    assert evidence["rows_split"] == "<3"
    assert evidence["households"] == "<3"
    assert evidence["by_code"]["121"] == "<3"
    assert evidence["by_code"]["1"] == 0
    assert evidence["rows_naming_someone_outside"] == "<3"
    assert evidence["rows_naming_a_person_number_not_held"] == "<3"


def test_moved_disability_benefits_reach_the_childs_reported_amounts() -> None:
    """After the move the parent reports no DLA care, and each child reports her own."""

    rows = _recipient_rows()
    person = pd.DataFrame({"person_id": [1001, 1002, 1003, 1004]})
    pe_person = pd.DataFrame(index=person.index)
    moved, _ = benefits_by_recipient(rows, person["person_id"])

    _add_benefits(pe_person, person, moved)

    weekly = pe_person.div(WEEKS_IN_YEAR)
    assert weekly["dla_sc_reported"].tolist() == pytest.approx(
        [0.0, 29.20, 72.65 + 50.0, 50.0]
    )
    assert weekly["dla_m_reported"].tolist() == pytest.approx([0.0, 0.0, 28.70, 0.0])
    assert weekly["attendance_allowance_reported"].tolist() == pytest.approx(
        [72.65, 0.0, 0.0, 0.0]
    )


def test_a_benefits_table_without_whorec_is_left_as_it_is() -> None:
    """A table with no WHOREC columns (a synthetic fixture's) moves nothing."""

    rows = _recipient_rows().drop(columns=[f"whorec{n}" for n in range(1, 6)])
    moved, evidence = benefits_by_recipient(rows, [1001, 1002, 1003, 1004])

    pd.testing.assert_frame_equal(moved, rows)
    assert evidence["rows_moved"] == 0 and evidence["rows_split"] == 0


def test_care_recipients_are_the_people_given_the_line() -> None:
    """Each carer's recipients at 35 hours: household members by number, outside as one bit (A3).

    Person 1 cares for member 2 at 35-49 hours and for someone outside at 5-9,
    so member 2 alone is at the line. Person 3 gives member 2 and someone
    outside 50-99 hours each, so both count. Every listed carer carries the
    helper bit. Person 4's row names themself, which is left out, and person 5
    helps nobody.
    """

    care = pd.DataFrame(
        {
            "household_id": [1, 1, 1, 1, 1],
            "needper": [2, 15, 17, 2, 4],
            "wholoo01": [1, 1, 2, 2, 2],
            "hour01": [5, 2, 0, 0, 0],
            "wholoo03": [2, 2, 1, 1, 2],
            "hour03": [0, 0, 6, 6, 0],
            "wholoo04": [2, 2, 2, 2, 1],
            "hour04": [0, 0, 0, 0, 5],
        }
    )
    person = pd.DataFrame({"person_id": [1001, 1002, 1003, 1004, 1005]})

    recipients, evidence = frs_care_recipients(care, person)

    helper = 1 << FRS_CARE_HELPER_BIT
    assert recipients.tolist() == [
        helper | (1 << 2),
        0,
        helper | (1 << 2) | (1 << FRS_CARE_OUTSIDE_BIT),
        0,
        0,
    ]
    # Two carers: one with household recipients only, one with both.
    assert evidence["carers"] == "<3"
    assert evidence["household_only"] == "<3"
    assert evidence["both"] == "<3"
    assert evidence["outside_only"] == 0
    assert evidence["nobody_at_the_line"] == 0
    assert evidence["helpers_not_held"] == 0


def test_care_spread_over_two_people_gives_nobody_the_line() -> None:
    """Vahid's case (review of microcosm#1583, Should 1): 20-34 hours to each of two members.

    HOURTOT puts the carer at 50-99 hours in all, but the Invalid Care
    Allowance Regulations 1976 reg. 4(1A) count care for two or more people
    only where one of them gets 35 hours on their own. So the carer is listed,
    with the helper bit, and has no recipient at the line. A band that
    varies at 35 or more (code 10) reaches it; one that varies at 20-34
    (code 9) doesn't.
    """

    care = pd.DataFrame(
        {
            "household_id": [1, 1, 2, 2],
            "needper": [2, 3, 2, 15],
            "wholoo01": [1, 1, 1, 1],
            "hour01": [4, 4, 9, 10],
        }
    )
    person = pd.DataFrame({"person_id": [1001, 1002, 1003, 2001, 2002]})

    recipients, evidence = frs_care_recipients(care, person)

    helper = 1 << FRS_CARE_HELPER_BIT
    assert recipients.tolist() == [
        helper,
        0,
        0,
        helper | (1 << FRS_CARE_OUTSIDE_BIT),
        0,
    ]
    assert evidence["nobody_at_the_line"] == "<3"
    assert evidence["outside_only"] == "<3"


def test_the_spine_stores_each_carers_recipients_at_the_line(tmp_path: Path) -> None:
    """The fixture's carer gives member 2 alone at least 35 hours (A3)."""

    stage = _write_fixture(tmp_path)
    person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")

    stored = person.set_index("person_id")[FRS_CARE_RECIPIENTS_COLUMN]
    assert stored.loc[1001] == (1 << FRS_CARE_HELPER_BIT) | (1 << 2)
    assert (stored.drop(index=1001) == 0).all()


def test_weekly_benefits_annualise_at_52_weeks() -> None:
    """policyengine-uk reads weekly amounts back at 52 weeks a year.

    At 365.25 / 7 a full-rate pensioner would read above the full rate and the
    excess would become a protected payment (María's ruling of 2026-10-20),
    and every other weekly amount would read 0.34% high at the rule that tests
    it; since her ruling of 2026-10-23 every weekly FRS amount annualises at
    52 (uk-data#531). The Winter Fuel Payment, already annual, keeps its
    amount.
    """

    person = pd.DataFrame({"person_id": [1001, 1002, 1003]})
    pe_person = pd.DataFrame(index=person.index)
    benefits = pd.DataFrame(
        {
            "person_id": [1001, 1002, 1002, 1002, 1003, 1003],
            # The 2024-25 full new and basic State Pensions, a second State
            # Pension row, Carer's Allowance and the Winter Fuel Payment.
            "benefit": [5, 5, 5, 13, 13, 62],
            "var2": [0] * 6,
            "var3": [0] * 6,
            "benamt": [221.20, 169.50, 10.0, 81.90, 81.90, 300.0],
        }
    )

    _add_benefits(pe_person, person, benefits)

    assert WEEKS_IN_YEAR == 52
    state_pension = pe_person["state_pension_reported"]
    assert state_pension.tolist() == pytest.approx([221.20 * 52, 179.50 * 52, 0.0])
    # Read back at the engine's 52 weeks, the full rate is the full rate.
    assert (state_pension / 52).tolist() == pytest.approx([221.20, 179.50, 0.0])
    assert pe_person["carers_allowance_reported"].tolist() == pytest.approx(
        [0.0, 81.90 * WEEKS_IN_YEAR, 81.90 * WEEKS_IN_YEAR]
    )
    assert pe_person["winter_fuel_allowance_reported"].tolist() == pytest.approx(
        [0.0, 0.0, 300.0]
    )
    # The State Pension is re-summed on its own, beside the other benefits.
    reported = pe_person.drop(
        columns=[
            "state_pension_reported",
            "winter_fuel_allowance_reported",
            "esa_includes_support_component",
        ]
    )
    assert reported.to_numpy().sum() == pytest.approx(2 * 81.90 * WEEKS_IN_YEAR)


def test_manifest_declares_52_weeks_for_every_weekly_amount() -> None:
    operation = next(
        operation
        for operation in _manifest_stage().operations
        if operation.kind == "annualize_periodic_amounts"
    )
    parameters = dict(operation.parameters)

    assert parameters["weeks_in_year"] == WEEKS_IN_YEAR == 52
    # The State Pension's exception of 2026-10-20 became the rule.
    assert "weeks_in_year_exceptions" not in parameters


def test_every_reader_of_weekly_frs_amounts_annualises_at_52() -> None:
    """One week count for every FRS amount a weekly or monthly rule reads.

    María's ruling of 2026-10-23 (uk-data#531): the spine, the HMRC replay
    leaves and the private-rent localisation read 52; LCFS spending keeps
    365.25 / 7 and NTS trips 52.14, since no weekly rule reads them back.
    """

    from microcosm.build.uk_runtime import (
        frs_council_tax,
        frs_disability,
        frs_education,
        frs_hmrc_source,
        frs_legacy_proxies,
        lcfs_consumption,
        nts_bus_travel,
        private_rent_localisation,
    )

    for module in (
        frs_council_tax,
        frs_disability,
        frs_education,
        frs_legacy_proxies,
    ):
        assert module.WEEKS_IN_YEAR is WEEKS_IN_YEAR, module.__name__
    assert frs_hmrc_source.FRS_WEEKS_IN_YEAR == WEEKS_IN_YEAR == 52
    assert private_rent_localisation.WEEKS_IN_YEAR == WEEKS_IN_YEAR
    formulas = [
        str(entry["formula"])
        for entry in frs_hmrc_source.FRS_HMRC_RETAINED_LEAF_SOURCE_EVIDENCE.values()
        if "formula" in entry
    ]
    assert formulas and not [formula for formula in formulas if "365.25" in formula]
    assert lcfs_consumption.WEEKS_IN_YEAR == pytest.approx(365.25 / 7)
    assert nts_bus_travel.WEEKS_IN_YEAR == 52.14


def test_northern_ireland_households_take_the_placeholder_band() -> None:
    # Northern Ireland pays domestic rates, so a ctband code there is ignored;
    # elsewhere codes 1-9 are bands A-I and any other code is the placeholder.
    household = pd.DataFrame(
        {"gvtregno": [13, 13, 6, 11, 6], "ctband": [5, 0, 5, 9, 0]}
    )
    assert frs_council_tax_band(household).tolist() == ["D", "D", "E", "I", "D"]


def test_the_root_writes_each_households_imd_decile_and_band_flag_typed(
    tmp_path: Path,
) -> None:
    """The root's two area-conditioning carriers (microcosm#931): the decile
    int64, the band flag bool, both declared outputs of the stage. The
    Scottish fixture household reads IMDS and the English one IMDE."""

    stage = _write_fixture(tmp_path)

    household = (
        build_uk_frs_spine_frame(tmp_path, stage=stage)
        .table("household")
        .set_index("household_id")
    )

    assert household[FRS_IMD_DECILE_COLUMN].dtype == np.dtype("int64")
    assert household[FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN].dtype == np.dtype(bool)
    assert household[FRS_IMD_DECILE_COLUMN].to_dict() == {1: 7, 2: 3}
    assert household[FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN].to_dict() == {
        1: True,
        2: True,
    }
    assert FRS_AREA_CONDITIONING_COLUMNS == (
        FRS_IMD_DECILE_COLUMN,
        FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN,
    )
    assert set(FRS_AREA_CONDITIONING_COLUMNS) <= set(OUTPUT_COLUMNS)
    assert set(FRS_AREA_CONDITIONING_COLUMNS) <= set(_manifest_stage().outputs)


def test_the_root_names_the_conditioned_supports_decile_and_every_nation() -> None:
    """The root's decile codes are the conditioned supports', and it reads
    every nation's own decile (microcosm#931)."""

    from microcosm.build.uk_runtime.atomic_area_support import IMD_DECILES
    from microcosm.build.uk_runtime.council_tax_constants import UK_NATION_BY_REGION

    assert tuple(str(decile) for decile in FRS_IMD_DECILES) == IMD_DECILES
    assert FRS_IMD_DECILE_UNOBSERVED not in FRS_IMD_DECILES
    assert set(FRS_IMD_DECILE_COLUMN_BY_NATION) == set(UK_NATION_BY_REGION.values())
    assert sorted(FRS_IMD_DECILE_COLUMN_BY_NATION.values()) == [
        "imde",
        "imdn",
        "imds",
        "imdw",
    ]


def test_imd_decile_reads_the_households_own_nation_and_codes_one_to_ten() -> None:
    # England, Wales, Scotland and Northern Ireland read their own variables.
    # Then 0 for: a blank region code, codes 0 and 11, a non-integral code, a
    # blank own variable beside another nation's code, and a negative code.
    household = pd.DataFrame(
        {
            "gvtregno": [1, 11, 12, 13, np.nan, 8, 9, 10, 5, 4],
            "imde": [1, 9, 9, 9, 5, 0, 11, 5.5, np.nan, -1],
            "imdw": [9, 10, 9, 9, 5, 9, 9, 9, 9, 9],
            "imds": [9, 9, 2, 9, 5, 9, 9, 9, 9, 9],
            "imdn": [9, 9, 9, 3, 5, 9, 9, 9, 9, 9],
        },
        index=range(101, 111),
    )

    decile = frs_imd_decile(household)

    assert decile.dtype == np.dtype("int64")
    assert decile.index.equals(household.index)
    assert decile.tolist() == [1, 10, 2, 3, 0, 0, 0, 0, 0, 0]


def test_the_band_flag_is_false_unless_the_frs_gives_a_band_its_region_uses() -> None:
    # Northern Ireland pays domestic rates; codes outside 1-9 and blanks take
    # the placeholder; band I is Welsh only; a household of no known region
    # holds no band of its region. council_tax_band itself is unchanged.
    household = pd.DataFrame(
        {
            "gvtregno": [13, 13, 6, 11, 6, 12, 1, np.nan, 12, 8],
            "ctband": [5, 0, 5, 9, 0, 9, 9, 4, 8, np.nan],
        },
        index=range(201, 211),
    )

    observed = frs_council_tax_band_observed(household)

    assert frs_council_tax_band(household).tolist() == [
        *("D", "D", "E", "I", "D"),
        *("I", "I", "D", "H", "D"),
    ]
    assert observed.dtype == np.dtype(bool)
    assert observed.index.equals(household.index)
    assert observed.tolist() == [
        *(False, False, True, True, False),
        *(False, False, False, True, False),
    ]


@pytest.mark.parametrize("column", ["IMDE", "IMDW", "IMDS", "IMDN"])
def test_frs_spine_refuses_a_household_tab_without_an_imd_variable(
    tmp_path: Path, column: str
) -> None:
    """A vintage without one of the four IMD variables refuses, naming it and
    no count; it never reads the absent variable as zeros (microcosm#931)."""

    tables = _fixture_tables()
    tables["househol"] = [
        {key: value for key, value in row.items() if key != column}
        for row in tables["househol"]
    ]
    stage = _write_fixture(tmp_path, tables)

    with pytest.raises(KeyError) as caught:
        build_uk_frs_spine_frame(tmp_path, stage=stage)
    assert caught.value.args == (
        f"The FRS household tab has no {[column]} column(s), so the IMD decile "
        "cannot be set.",
    )


def test_the_imd_and_band_codes_move_only_the_two_carriers(tmp_path: Path) -> None:
    """Every other column of the root is the same whatever the IMD codes say,
    and a code outside 1-9 moves only the band flag beside the placeholder
    band it already took (microcosm#931)."""

    tables = _fixture_tables()
    before = build_uk_frs_spine_frame(
        tmp_path / "before", stage=_write_fixture(tmp_path / "before", tables)
    )
    for row in tables["househol"]:
        row.update({"IMDE": 10, "IMDW": 10, "IMDS": 10, "IMDN": 10})
        if row["SERNUM"] == 2:
            # Band D either way: code 4 is band D, code 0 the placeholder.
            row["CTBAND"] = 0
    after = build_uk_frs_spine_frame(
        tmp_path / "after", stage=_write_fixture(tmp_path / "after", tables)
    )

    moved = {
        entity: [
            column
            for column in before.table(entity).columns
            if not before.table(entity)[column].equals(after.table(entity)[column])
        ]
        for entity in before.entities
    }
    assert moved == {
        "person": [],
        "benunit": [],
        "household": [FRS_IMD_DECILE_COLUMN, FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN],
    }
    household = after.table("household").set_index("household_id")
    assert household[FRS_IMD_DECILE_COLUMN].to_dict() == {1: 10, 2: 10}
    assert household[FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN].to_dict() == {
        1: True,
        2: False,
    }
    assert household["council_tax_band"].to_dict() == {1: "B", 2: "D"}


def test_household_and_benunit_mapping_values_are_ported(tmp_path: Path) -> None:
    stage = _write_fixture(tmp_path)

    frame = build_uk_frs_spine_frame(tmp_path, stage=stage)
    household = frame.table("household").set_index("household_id")
    benunit = frame.table("benunit").set_index("benunit_id")

    # GVTREGNO=12 is Scotland in the skip-3 FRS coding — consistent with the
    # Scottish water-charge treatment this same household receives below.
    assert household.loc[1, "region"] == "SCOTLAND"
    assert household.loc[1, "tenure_type"] == "OWNED_WITH_MORTGAGE"
    assert household.loc[1, "accommodation_type"] == "FLAT"
    assert household.loc[1, "num_bedrooms"] == 2
    assert household.loc[1, "council_tax_reported"] == 0
    assert household.loc[1, "council_tax_band"] == "B"
    assert household.loc[1, "council_tax_rebate"] == pytest.approx(WEEKS_IN_YEAR)
    assert household.loc[1, "council_tax_single_adult_raw"] == 1
    # Scotland: the gross CWATAMT1 4 + CSEWAMT1 5; the household is a council
    # tax reduction recipient with the 25% status discount, which the Water
    # Charges Reduction Scheme tops up to 35%, not stacks under: 9 * 0.65.
    # WATSEWRT is not asked in Scotland and is ignored.
    assert household.loc[1, "water_and_sewerage_charges"] == pytest.approx(
        9.0 * 0.65 * WEEKS_IN_YEAR
    )
    assert household.loc[1, "domestic_rates"] == pytest.approx(5 * WEEKS_IN_YEAR)
    assert household.loc[1, "rent"] == pytest.approx(6 * WEEKS_IN_YEAR)
    assert household.loc[1, "subrent"] == 0
    assert household.loc[1, "mortgage_interest_repayment"] == pytest.approx(
        8 * WEEKS_IN_YEAR
    )
    assert household.loc[1, "mortgage_capital_repayment"] == pytest.approx(10)
    assert household.loc[1, "structural_insurance_payments"] == pytest.approx(
        9 * WEEKS_IN_YEAR
    )
    assert household.loc[1, "housing_service_charges"] == pytest.approx(
        45 * WEEKS_IN_YEAR
    )
    assert household.loc[1, "external_child_payments"] == pytest.approx(
        2 * WEEKS_IN_YEAR
    )
    assert benunit.loc[101, "is_married"]
    assert benunit.loc[101, "dependent_children"] == 1
    assert benunit.loc[101, "frs_benunit_capital"] == 111.0
    assert benunit.loc[201, "frs_benunit_capital"] == 222.0


@pytest.mark.parametrize(
    ("column", "code"), [("GVTREGNO", 3), ("PTENTYP2", 7), ("TYPEACC", 8)]
)
def test_frs_spine_refuses_a_household_code_outside_the_data_dictionary(
    tmp_path: Path, column: str, code: int
) -> None:
    """An unknown region, tenure or accommodation code stops the build and
    names the FRS variable, where it used to take a default (uk-data#636)."""

    tables = _fixture_tables()
    tables["househol"][0][column] = code
    stage = _write_fixture(tmp_path, tables)

    with pytest.raises(ValueError, match=f"FRS {column} carries code"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_a_blank_accommodation_code_keeps_the_detached_house_default(
    tmp_path: Path,
) -> None:
    tables = _fixture_tables()
    household_1 = next(row for row in tables["househol"] if row["SERNUM"] == 1)
    household_1["TYPEACC"] = ""

    frame = build_uk_frs_spine_frame(tmp_path, stage=_write_fixture(tmp_path, tables))

    household = frame.table("household").set_index("household_id")
    assert household.loc[1, "accommodation_type"] == "HOUSE_DETACHED"


def test_region_code_map_covers_all_twelve_regions() -> None:
    # FRS GVTREGNO skip-3 coding: no code 3 (retired Merseyside), Scotland
    # is 12 (the water-charge branch reads the same code), Northern Ireland
    # is 13. Verified against the 2023-24 tabs in the #692 review: zero
    # code-3 households, 1,844 code-13 households.
    assert 3 not in REGION_MAP
    assert REGION_MAP == {
        1: "NORTH_EAST",
        2: "NORTH_WEST",
        4: "YORKSHIRE",
        5: "EAST_MIDLANDS",
        6: "WEST_MIDLANDS",
        7: "EAST_OF_ENGLAND",
        8: "LONDON",
        9: "SOUTH_EAST",
        10: "SOUTH_WEST",
        11: "WALES",
        12: "SCOTLAND",
        13: "NORTHERN_IRELAND",
    }


def test_shuffled_household_fixture_produces_identical_output(tmp_path: Path) -> None:
    sorted_dir = tmp_path / "sorted"
    shuffled_dir = tmp_path / "shuffled"
    sorted_tables = _fixture_tables()
    sorted_tables["househol"] = sorted(
        sorted_tables["househol"], key=lambda row: int(row["SERNUM"])
    )
    shuffled_tables = _fixture_tables()

    sorted_stage = _write_fixture(sorted_dir, sorted_tables)
    shuffled_stage = _write_fixture(shuffled_dir, shuffled_tables)

    sorted_frame = build_uk_frs_spine_frame(sorted_dir, stage=sorted_stage)
    shuffled_frame = build_uk_frs_spine_frame(shuffled_dir, stage=shuffled_stage)

    for entity in ("person", "benunit", "household"):
        pd.testing.assert_frame_equal(
            sorted_frame.table(entity).reset_index(drop=True),
            shuffled_frame.table(entity).reset_index(drop=True),
        )


def _stub_policy_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make the driver run engine-hermetic.

    The us-extra CI lane and the wheel-gate venv have no policyengine-uk,
    so the driver tests stub the three deferred parameter readers and then
    block the engine import outright — a regression to eager engine use
    fails loudly in every environment, not just engine-less ones.
    """

    monkeypatch.setattr(
        frs_disability,
        "uk_dwp_disability_category_rates",
        lambda period: frs_disability.UKDWPDisabilityCategoryRates(
            aa_lower=68.1,
            aa_higher=101.75,
            dla_sc_lower=26.9,
            dla_sc_middle=68.1,
            dla_sc_higher=101.75,
            dla_m_lower=26.9,
            dla_m_higher=71.0,
            pip_m_standard=26.9,
            pip_m_enhanced=71.0,
            pip_dl_standard=68.1,
            pip_dl_enhanced=101.75,
            instant=f"{period}-01-01",
            source="test stub",
        ),
    )
    monkeypatch.setattr(
        frs_disability,
        "uk_dwp_disability_flag_rates",
        lambda period: frs_disability.UKDWPDisabilityFlagRates(
            aa_higher=101.75,
            dla_sc_higher=101.75,
            pip_dl_enhanced=101.75,
            instant=f"{period}-01-01",
            source="test stub",
        ),
    )
    # The carer link's hours line (A3), gov.dwp.carers_allowance.min_hours.
    monkeypatch.setattr(
        frs_disability, "uk_dwp_carers_allowance_min_hours", lambda period: 35.0
    )
    monkeypatch.setattr(
        frs_legacy_proxies,
        "uk_legacy_jsa_policy",
        lambda period: frs_legacy_proxies.UKLegacyJSAPolicy(
            max_weekly_hours_single=16.0,
            instant=f"{period}-01-01",
            source="test stub",
        ),
    )
    monkeypatch.setattr(
        frs_education_grants,
        "uk_dsa_policy",
        lambda period: frs_education_grants.UKDSAPolicy(
            maximum=0.0,
            instant=f"{period}-01-01",
            source="test stub",
        ),
    )
    monkeypatch.setattr(
        frs_take_up,
        "uk_take_up_population_policy",
        lambda period: frs_take_up.UKTakeUpPopulationPolicy(
            adult_age=18,
            state_pension_age=66,
            instant=f"{period}-01-01",
            source="test stub",
        ),
    )
    monkeypatch.setitem(sys.modules, "policyengine_uk", None)


def _patch_spi_spine_driver_runtime(
    tool,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[Path, Path]:
    spi_tab = tmp_path / "put2324uk.tab"
    hmrc_ods = tmp_path / "Collated_Tables_3_1_to_3_11_2324.ods"
    spi_tab.write_text("synthetic\\n", encoding="utf-8")
    hmrc_ods.write_text("synthetic\\n", encoding="utf-8")

    class _FakeStageTransform:
        def __init__(self, *args, stage, **kwargs) -> None:
            self.stage = stage
            self.last_result = None

        def __call__(self, frame: Frame) -> Frame:
            tables = engine_tables(frame)
            person = tables["person"].copy()
            benunit = tables["benunit"].copy()
            household = tables["household"].copy()
            for column in self.stage.outputs:
                if column.startswith("household_") or column.startswith("source_"):
                    household[column] = _fake_value(column, len(household))
                elif column.startswith("benunit_"):
                    benunit[column] = _fake_value(column, len(benunit))
                else:
                    person[column] = _fake_value(column, len(person))
            result = uk_national_frame(
                person=person,
                benunit=benunit,
                household=household,
                time_period=uk_time_period(frame),
                weight_kind=(
                    WeightKind.IMPORTANCE
                    if self.stage.stage == "spi_support_channel"
                    else uk_household_weight_kind(frame)
                ),
                household_weights=frame.weights_for("household").values,
                mass_log=frame.mass_log,
            )
            self.last_result = SimpleNamespace(replay_report={"report_kind": "fake"})
            return result

        def checkpoint_metadata(self) -> dict[str, object]:
            if self.last_result is None:
                raise RuntimeError("Stage evidence requires completed computation.")
            return {
                "evidence": {"stage": self.stage.stage},
                "replay_payload": {"report_kind": "fake_spine_replay"},
            }

    monkeypatch.setattr(tool, "UKFRSHMRCSpineLeavesStageTransform", _FakeStageTransform)
    monkeypatch.setattr(tool, "UKSPISupportChannelStageTransform", _FakeStageTransform)
    monkeypatch.setattr(tool, "UKSPIIncomeSpineStageTransform", _FakeStageTransform)
    return spi_tab, hmrc_ods


def _fake_value(column: str, rows: int):
    if column.endswith("_support_channel"):
        return ["frs"] * rows
    if column == "source_household_key":
        return [f"2024:{index + 1}" for index in range(rows)]
    if column == "household_is_spi_synthetic":
        return [False] * rows
    return np.arange(1, rows + 1, dtype=float)


def test_driver_writes_spine_h5_sidecars_and_logbook(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The driver writes the spine H5 through the shared writer, which needs
    # pytables — an extra the packaging-gate wheels venv deliberately lacks.
    pytest.importorskip("tables")
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "spine.h5"
    shares = tmp_path / "shares.json"
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    # The engine the build asks for, by the clone count it asks with.
    asked: list[int | None] = []

    def recording_rules_engine(*, clones: int | None = None) -> _FakeUKEngine:
        asked.append(clones)
        return _fake_rules_engine(clones=clones)

    monkeypatch.setattr(tool, "_rules_engine", recording_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    monkeypatch.delenv("POPULACE_LEDGER_URL", raising=False)
    monkeypatch.delenv("POPULACE_LEDGER_KEY", raising=False)
    monkeypatch.delenv("POPULACE_LEDGER_API_KEY", raising=False)
    monkeypatch.delenv("POPULACE_LOGBOOK_PREV_ROW_DIGEST", raising=False)

    # Stale sidecars from an earlier interrupted run must never survive
    # beside a fresh H5 (adversarial-review finding on #717).
    stale_replay = output.with_suffix(".hmrc_replay.json")
    stale_build = output.with_suffix(".build.json")
    stale_replay.write_text('{"report_kind": "stale_leftover"}')
    stale_build.write_text('{"stale": true}')

    assert (
        tool.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(output),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--emit-nonzero-shares",
                str(shares),
                "--no-staging",
            ]
        )
        == 0
    )

    frame, _ = load_uk_national_frame(output)
    assert len(frame.table("person")) == 3
    assert len(frame.table("benunit")) == 2
    assert len(frame.table("household")) == 2
    assert {
        "would_claim_child_benefit",
        "child_benefit_opts_out",
        "would_claim_pc",
        "would_claim_uc",
        "would_claim_tfc",
        "would_claim_extended_childcare",
        "would_claim_universal_childcare",
        "would_claim_targeted_childcare",
        "maximum_extended_childcare_hours_usage",
    } <= set(frame.table("benunit"))
    assert {
        "would_claim_marriage_allowance",
        "would_claim_scp",
        "attends_private_school_random_draw",
        "max_free_entitlement_hours_used",
    } <= set(frame.table("person"))
    assert "warm_home_discount_random_draw" in set(frame.table("household"))
    # The spine build clones every household once (microcosm#931): it asks
    # for its engine at that one clone, so the adapter refuses a frame of any
    # other clone count; every clone index is zero, each household is its own
    # source, and each has a geography key of its own.
    assert asked == [1]
    household = frame.table("household")
    for entity in ("person", "benunit", "household"):
        assert set(frame.table(entity)[f"{entity}_clone_index"].tolist()) == {0}
    assert household["source_household_id"].tolist() == (
        household["household_id"].tolist()
    )
    assert household["geography_household_key"].is_unique
    sidecar = json.loads(output.with_suffix(".build.json").read_text())
    assert sidecar["pipeline"] == "uk-frs-spine"
    assert sidecar["geographic_clone_count"] == 1
    # The build record says which of its stages read the SPI Public Use Tape
    # (microcosm#1095), from the artifacts the run's spec declares. This
    # synthetic spec's SPI stage reads a fabricated tab, not the tape.
    from microcosm.build.uk_runtime.spi_dependency import (
        uk_spi_public_use_tape_marker,
    )

    assert sidecar["spi_public_use_tape"] == uk_spi_public_use_tape_marker(
        _synthetic_spec(stage).sources.stages
    )
    assert sidecar["spi_public_use_tape"]["dependent"] is False
    for name in (
        "graph_declaration",
        "graph_manifest",
        "graph_schema",
        "graph_execution_evidence",
    ):
        reference = sidecar[name]
        assert not Path(reference["path"]).is_absolute()
        evidence_path = output.parent / reference["path"]
        assert "graph-evidence" in evidence_path.parts
        assert (
            hashlib.sha256(evidence_path.read_bytes()).hexdigest()
            == reference["sha256"]
        )
    from microcosm.graph import ContentStore, load_run_evidence

    index_path = output.parent / sidecar["graph_execution_evidence"]["path"]
    runs = load_run_evidence(
        index_path,
        store=ContentStore(index_path.parents[2] / "node-graph", create=False),
    )
    assert set(runs[0].binding["source_identities"]) == {
        name for node in runs[0].compiled.graph.nodes for name in node.sources
    }
    assert sidecar["schema_version"] == 2
    assert sidecar["stages"] == list(tool._uk_spine_stage_names(_synthetic_spec(stage)))
    assert sidecar["uk_frame_content_identity"] == uk_frame_content_identity(frame)
    assert sidecar["entity_row_counts"] == {
        "person": 3,
        "benunit": 2,
        "household": 2,
    }
    assert sidecar["household_weight_total"] == 30.0
    assert set(sidecar["artifact_pins"]) == set(FRS_SPINE_TABLES)
    assert sidecar["declared_seeds"]["frs_take_up"]["would_claim_child_benefit"] == 0
    # The synthetic roster runs no area stage, so the sidecar records no
    # geography block (microcosm#931).
    assert "frs_brma" not in sidecar["declared_seeds"]
    assert "geography" not in sidecar
    assert sidecar["declared_seeds"]["spi_support_channel"] == {
        "stack_zero_weight_donors": 42
    }
    assert sidecar["declared_seeds"]["hmrc_spi_income_spine"] == {
        "donor_bootstrap": 42,
        "stage1": 42,
        "stage2": 43,
    }
    assert sidecar["source_vintages"] == {"frs": "2024_25"}
    assert sidecar["sampling"] is None
    replay_bytes = output.with_suffix(".hmrc_replay.json").read_bytes()
    assert json.loads(replay_bytes) == {"report_kind": "fake_spine_replay"}
    # The synthetic spec declares no non-table pinned artifacts, so the pin
    # map is present but empty; the replay binding must match the file on
    # disk byte-for-byte.
    assert sidecar["input_artifact_pins"] == {}
    assert sidecar["hmrc_replay"] == {
        "filename": output.with_suffix(".hmrc_replay.json").name,
        "report_kind": "fake_spine_replay",
        "sha256": hashlib.sha256(replay_bytes).hexdigest(),
    }
    assert len(sidecar["stochastic_contract_sha256"]) == 64
    # The geography keys' stage declares the FRS release (microcosm#931).
    # The council tax stage reads no Scottish facts: its level moved to its own
    # stage, which this manifest leaves out (microcosm#1765).
    assert sidecar["resource_pins"] == {
        "brma_private_rented_households.json": "f" * 64,
        "frs_release.json": load_country_spec("uk").resource_hashes["frs_release.json"],
    }
    # Resolve the expected version the way the driver does, so the assertion
    # holds in the engine-hermetic lane too: the real version where
    # policyengine-uk is installed, the documented fallback where it is not.
    # Either way this still fails on the "unknown" the U1 pin fix removed.
    try:
        expected_engine_version = metadata.version("policyengine-uk")
    except metadata.PackageNotFoundError:
        expected_engine_version = "unavailable"
    assert sidecar["rules_engine"]["version"] == expected_engine_version
    share_payload = json.loads(shares.read_text())
    assert share_payload["stages"]["frs_spine"]["employment_income"] == pytest.approx(
        2 / 3
    )
    assert "education_grants" in share_payload["final"]
    rows = load_spool_rows(tmp_path / "logbook-spool")
    assert len(rows) == 1
    assert rows[0].pipeline == "uk-frs-spine"
    assert rows[0].disposition == "iterating"


@pytest.mark.parametrize("observed", [False, True])
def test_driver_kernels_free_each_stage_result_once_its_evidence_is_captured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, observed: bool
) -> None:
    """The spine driver, and the full build that prepares its spine through
    it, read stage evidence only from the store. So every stage kernel the
    preparation binds frees its transform's result once that evidence is
    captured, an expanding stage's too. ``main`` wraps each stage in an
    observation wrapper and the full build does not, so the run is checked
    both ways (microcosm#931)."""

    from microcosm.build.stage_evidence import _proxy_chain
    from microcosm.graph import ContentStore, compile_graph, run_graph

    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)

    prepared = tool.prepare_uk_spine_execution(
        tool.parse_uk_spine_args(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(tmp_path / "spine.h5"),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--no-staging",
            ]
        ),
        observer=(lambda observation: None) if observed else None,
    )

    kernels = prepared.kernels.as_mapping()
    stage_refs = {
        ref for ref in kernels if ref == "uk.create@1" or ref.startswith("uk.stage.")
    }
    assert "uk.stage.expand.spi_support_channel@1" in stage_refs
    assert all(kernels[ref].release_stage_results is True for ref in stage_refs)
    run_graph(
        compile_graph(prepared.graph),
        sources=prepared.sources,
        store=ContentStore(tmp_path / "store"),
        kernels=prepared.kernels,
        resume="forbid",
        decisions=(),
    )
    # Every object behind a stage's wrappers that keeps a result holds none
    # now. The SPI support stage expands its rows; the relationships stage is
    # built by a graph source transform.
    kept = {
        name: candidate.__dict__["last_result"]
        for name, transform in prepared.implementations.items()
        for candidate in _proxy_chain(transform)
        if "last_result" in getattr(candidate, "__dict__", {})
    }
    assert {"spi_support_channel", "frs_relationships"} <= kept.keys()
    assert {name for name, result in kept.items() if result is not None} == set()


def test_driver_writes_payload_identical_h5s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The driver writes the spine H5 through the shared writer, which needs
    # pytables — an extra the packaging-gate wheels venv deliberately lacks.
    pytest.importorskip("tables")
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "spine.h5"
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    monkeypatch.delenv("POPULACE_LEDGER_URL", raising=False)
    monkeypatch.delenv("POPULACE_LEDGER_KEY", raising=False)
    monkeypatch.delenv("POPULACE_LEDGER_API_KEY", raising=False)

    assert (
        tool.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(output),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--no-staging",
            ]
        )
        == 0
    )
    first_frame, _ = load_uk_national_frame(output)
    assert (
        tool.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(output),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--no-staging",
            ]
        )
        == 0
    )
    second_frame, _ = load_uk_national_frame(output)

    for entity in ("person", "benunit", "household"):
        pd.testing.assert_frame_equal(
            first_frame.table(entity).reset_index(drop=True),
            second_frame.table(entity).reset_index(drop=True),
        )


def test_driver_keeps_only_the_final_graph_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spine reads one version from its graph manifest and keeps only it.

    The graph run frees every other version once nothing reads it (#931), so
    the manifest attaches the final stage's version and nothing else.
    """
    pytest.importorskip("tables")
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "spine.h5"
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    runs = []
    run_graph = tool.run_graph

    def recorded(compiled, **kwargs):
        manifest = run_graph(compiled, **kwargs)
        runs.append((compiled, kwargs["retain_populations"], manifest))
        return manifest

    monkeypatch.setattr(tool, "run_graph", recorded)

    assert (
        tool.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(output),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--no-staging",
            ]
        )
        == 0
    )
    [(compiled, retained, manifest)] = runs
    stage_names = tool._uk_spine_stage_names(_synthetic_spec(stage))
    final = compiled.versions[stage_names[-1]]
    assert retained == (final,)
    assert set(manifest.populations) == set(manifest.mass_ledgers) == {final}
    assert len(set(compiled.versions.values())) > 1


def _driver_arguments(raw_dir: Path, output: Path, spi_tab: Path, hmrc_ods: Path):
    return [
        "--frs-raw-dir",
        str(raw_dir),
        "--spine-h5",
        str(output),
        "--spi-tab",
        str(spi_tab),
        "--hmrc-ods",
        str(hmrc_ods),
        "--no-staging",
    ]


def test_driver_builds_the_geographic_clone_count_it_is_asked_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--n-clones K`` (microcosm#931) is the geographic_expand node's
    parameter, the clone count of the transform that makes the clones and of
    the engine the spine build asks for, which refuses a frame carrying
    another count. It never reaches the engine identity: the gates' engine
    identity and the provenance in the sidecar's rules engine are the same at
    every K, and the rules engine adds the adapter's batch record only at
    K > 1. The sidecar records K, and every household comes out K times."""

    from microcosm.frame.adapters.policyengine_uk import PolicyEngineUKEngine

    pytest.importorskip("tables")
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    asked: list[int | None] = []

    class _BatchRecordingEngine(_FakeUKEngine):
        """The stand-in, with the real adapter's batch record at its clone
        count (read from the frame alone; no engine is built)."""

        def __init__(self, clones: int | None) -> None:
            self._adapter = PolicyEngineUKEngine(clones=clones)

        def batch_record(self, frame):
            return self._adapter.batch_record(frame)

    def recording_rules_engine(*, clones: int | None = None) -> _FakeUKEngine:
        asked.append(clones)
        return _BatchRecordingEngine(clones)

    monkeypatch.setattr(tool, "_rules_engine", recording_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    identities: dict[int, str] = {}
    sidecars: dict[int, dict] = {}
    households: dict[int, pd.DataFrame] = {}
    for clones in (1, 2):
        output = tmp_path / f"k{clones}" / "spine.h5"
        output.parent.mkdir()
        argv = [
            *_driver_arguments(raw_dir, output, spi_tab, hmrc_ods),
            "--n-clones",
            str(clones),
            # The invented fixture is a few households: no memory floor
            # (microcosm#1815), whatever machine runs the test.
            "--min-memory-gib",
            "0",
        ]
        prepared = tool.prepare_uk_spine_execution(tool.parse_uk_spine_args(argv))
        expand = prepared.graph.node("geographic_expand")
        assert expand.params["geographic_clones"] == clones
        assert prepared.implementations["geographic_expand"].clones == clones
        identities[clones] = prepared.engine_identity
        assert tool.main(argv) == 0
        frame, _ = load_uk_national_frame(output)
        households[clones] = frame.table("household")
        sidecars[clones] = json.loads(output.with_suffix(".build.json").read_text())
    # The preparation and the build each ask for their engine at K.
    assert asked == [1, 1, 2, 2]
    assert identities[1] == identities[2]
    batched = ("engine_batches", "microdf_python")
    provenance = {
        clones: {
            key: value
            for key, value in sidecar["rules_engine"].items()
            if key not in batched
        }
        for clones, sidecar in sidecars.items()
    }
    assert provenance[1] == provenance[2]
    assert not set(batched) & set(sidecars[1]["rules_engine"])
    assert sidecars[2]["rules_engine"]["engine_batches"]["batches"] == 2
    for clones, sidecar in sidecars.items():
        assert sidecar["geographic_clone_count"] == clones
        household = households[clones]
        assert sorted(set(household["household_clone_index"])) == list(range(clones))
        assert len(household) == clones * len(households[1])
        assert set(household["source_household_id"]) == set(
            households[1]["household_id"]
        )


@pytest.mark.parametrize("value", ["0", "101", "-1", "2.5", "two"])
def test_driver_refuses_a_clone_count_outside_the_copy_id_fields_bound(
    tmp_path: Path, value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = _load_tool()
    base = _driver_arguments(
        tmp_path, tmp_path / "spine.h5", tmp_path / "put2324uk.tab", tmp_path / "x"
    )
    with pytest.raises(SystemExit):
        tool._parse_args([*base, "--n-clones", value])
    # The refusal names the bound the copy-id field declares.
    message = capsys.readouterr().err
    assert "--n-clones must be a whole number from 1 to 100" in message
    assert tool._parse_args(base).n_clones == 1
    assert tool._parse_args([*base, "--n-clones", "100"]).n_clones == 100


@pytest.mark.parametrize("clones", ["2", "7", "16"])
def test_a_release_candidate_spine_takes_one_clone_or_the_dense_releases_k(
    tmp_path: Path, clones: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """A release candidate builds the spine at one geographic clone on the
    anchor FRS year, as the national line does, or, on a geography-first
    roster, at the dense release's 5 on the local line's three years
    (microcosm#931, microcosm#1765); any other count is refused on either
    line's years, by the parser and by the preparation the full build hands a
    spine request it has marked a release candidate after parsing it."""

    tool = _load_tool()
    base = _driver_arguments(
        tmp_path, tmp_path / "spine.h5", tmp_path / "put2324uk.tab", tmp_path / "x"
    )
    for years in ((), ("--frs-years", "2022", "2023", "2024")):
        asked = "['2024_25']" if not years else "['2022_23', '2023_24', '2024_25']"
        refusal = (
            "--release-candidate builds a release line's recipe: the national "
            "FRS years ['2024_25'] at --n-clones 1, or the local FRS years "
            "['2022_23', '2023_24', '2024_25'] at --n-clones 5 on a "
            f"geography-first roster; this spine asks for {asked} at {clones} "
            "(microcosm#1765)."
        )
        with pytest.raises(SystemExit):
            tool._parse_args(
                [*base, *years, "--release-candidate", "--n-clones", clones]
            )
        assert refusal in capsys.readouterr().err
        requested = tool._parse_args([*base, *years, "--n-clones", clones])
        requested.release_candidate = True
        with pytest.raises(ValueError) as refused:
            tool.prepare_uk_spine_execution(requested)
        assert str(refused.value) == refusal
    assert tool._parse_args([*base, "--release-candidate"]).n_clones == 1


def test_the_spine_reads_frs_years_and_each_years_raw_directory(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--frs-years`` names the pooled FRS vintages, the anchor alone by
    default; ``--frs-raw-dir VINTAGE=PATH`` names each other year's tab
    directory, and a plain path stays the anchor's (microcosm#1765)."""

    tool = _load_tool()
    base = _driver_arguments(
        tmp_path, tmp_path / "spine.h5", tmp_path / "put2324uk.tab", tmp_path / "x"
    )
    assert tool._parse_args(base).frs_pool.vintages == ("2024_25",)
    older = {"2022": tmp_path / "frs_2022_23", "2023_24": tmp_path / "frs_2023_24"}
    pooled = tool._parse_args(
        [
            *base,
            "--frs-years",
            "2022",
            "2023_24",
            "2024",
            *(f"--frs-raw-dir={name}={path}" for name, path in older.items()),
        ]
    )
    assert pooled.frs_pool.vintages == ("2022_23", "2023_24", "2024_25")
    assert pooled.frs_raw_dir == tmp_path
    assert pooled.frs_raw_dirs == list(older.items())
    with pytest.raises(SystemExit):
        tool._parse_args([*base, "--frs-years", "2021", "2024"])
    assert "'2021' is not a pinned FRS vintage" in capsys.readouterr().err
    # A year without its directory is refused before any stage runs.
    for path in older.values():
        path.mkdir()
    missing = tool._parse_args(
        [
            *base,
            "--frs-years",
            "2022",
            "2023",
            "2024",
            f"--frs-raw-dir=2022={older['2022']}",
        ]
    )
    with pytest.raises(ValueError, match=r"missing \['2023_24'\]"):
        tool._validate_args(missing)


def test_the_later_stages_committed_inputs_are_loaded_before_any_stage_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ager's inputs for a pool, each pooled year's earnings window and
    Scotland's level facts are loaded while the spine is prepared, so their
    refusals come before any stage runs; each only where its stage is
    scheduled (microcosm#1765)."""
    from microcosm.build.uk_runtime.frs_pool import uk_frs_pool

    tool = _load_tool()
    pool = uk_frs_pool(("2022_23", "2023_24", "2024_25"))
    seen: list[object] = []
    monkeypatch.setattr(tool, "check_uk_frs_aging", lambda p: seen.append(p.vintages))
    monkeypatch.setattr(tool, "load_earnings_growth", seen.append)
    monkeypatch.setattr(
        tool, "load_scottish_council_tax_level", lambda: seen.append("level")
    )
    tool._check_static_stage_inputs(
        pool,
        ["frs_annual_income_spells", "frs_year_aging", "scottish_council_tax_level"],
    )
    assert seen == [("2022_23", "2023_24", "2024_25"), 2022, 2023, 2024, "level"]
    seen.clear()
    tool._check_static_stage_inputs(pool, ["frs_spine"])
    assert seen == []


def test_a_pooled_spine_needs_the_anchor_years_time_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each pooled household's survey year is read off the time period, so a
    pooled request is refused before any stage runs where the build's time
    period is not the anchor's survey year (microcosm#1765)."""
    import dataclasses

    tool = _load_tool()
    base = _driver_arguments(
        tmp_path, tmp_path / "spine.h5", tmp_path / "put2324uk.tab", tmp_path / "x"
    )
    moved = dataclasses.replace(
        tool.load_uk_frs_release(), base_year=2025, time_period="2025"
    )
    monkeypatch.setattr(tool, "load_uk_frs_release", lambda vintage=None: moved)
    pooled = tool._parse_args([*base, "--frs-years", "2023", "2024"])
    with pytest.raises(
        ValueError,
        match="time period, 2025, to be the anchor FRS year's survey year, 2024",
    ):
        tool._validate_args(pooled)


def test_a_release_candidate_pools_only_a_release_lines_years(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A release candidate is a release line's recipe: years and K together.
    The national line reads the anchor alone at one clone, and the local line
    its three years at the dense release's 5; every other pair is refused,
    the anchor alone at the dense K and the three years at one clone among
    them, naming years and clone counts only (microcosm#1765)."""

    tool = _load_tool()
    base = _driver_arguments(
        tmp_path, tmp_path / "spine.h5", tmp_path / "put2324uk.tab", tmp_path / "x"
    )
    pooled = ("--frs-years", "2022", "2023", "2024")
    refused = (
        ((), "5", "['2024_25'] at 5"),
        ((), "15", "['2024_25'] at 15"),
        (pooled, "1", "['2022_23', '2023_24', '2024_25'] at 1"),
        (pooled, "15", "['2022_23', '2023_24', '2024_25'] at 15"),
        (("--frs-years", "2023", "2024"), "5", "['2023_24', '2024_25'] at 5"),
    )
    for years, clones, asked in refused:
        with pytest.raises(SystemExit):
            tool._parse_args(
                [*base, *years, "--release-candidate", "--n-clones", clones]
            )
        message = capsys.readouterr().err
        assert "a release line's recipe" in message
        assert f"this spine asks for {asked} (microcosm#1765)." in message
    # Each line's own recipe: the packaged spec's roster is geography-first.
    assert tool._release_candidate_recipe_refusal(("2024_25",), 1) is None
    assert (
        tool._release_candidate_recipe_refusal(("2022_23", "2023_24", "2024_25"), 5)
        is None
    )
    local = tool._parse_args([*base, *pooled, "--release-candidate", "--n-clones", "5"])
    assert (local.n_clones, local.frs_pool.vintages) == (
        5,
        ("2022_23", "2023_24", "2024_25"),
    )


def test_the_logbook_digest_names_pooled_years_only_when_there_are_several(
    tmp_path: Path,
) -> None:
    tool = _load_tool()
    base = _driver_arguments(
        tmp_path, tmp_path / "spine.h5", tmp_path / "put2324uk.tab", tmp_path / "x"
    )

    def config(argv):
        return tool._logbook_run_config(
            tool._parse_args(argv),
            stage_names=["frs_spine"],
            artifact_pins_digest="0" * 64,
            synthetic_fixture=None,
        )

    assert "frs_years" not in config(base)
    assert config([*base, "--frs-years", "2023", "2024"])["frs_years"] == [
        "2023_24",
        "2024_25",
    ]


def _geography_first_roster():
    """A roster that runs every geography-first stage and operation."""
    from microcosm.build.uk_runtime.geography_first_roster import (
        GEOGRAPHY_FIRST_OPERATIONS,
        GEOGRAPHY_FIRST_STAGES,
    )

    stages = ("frs_spine", *GEOGRAPHY_FIRST_STAGES, *GEOGRAPHY_FIRST_OPERATIONS)
    return stages, {
        stage: GEOGRAPHY_FIRST_OPERATIONS.get(stage, ()) for stage in stages
    }


def test_a_release_candidate_spine_takes_the_dense_k_only_on_a_geography_first_roster(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """At the dense release's 5 clones, on the local line's three FRS years
    (microcosm#1765), a release-candidate spine needs a geography-first
    roster, one whose stages give every clone its area (microcosm#931, C-38):
    the parser and the preparation refuse 5 on a roster that lacks them,
    naming what it lacks and nothing else, and accept it on a geography-first
    one. The check reads the packaged spec's roster, so it switches on by
    itself once the spec declares its area stages."""

    from microcosm.build.country_spec import load_country_spec
    from microcosm.build.uk_runtime.spine_posture import roster_failures, spec_roster

    tool = _load_tool()
    base = _driver_arguments(
        tmp_path, tmp_path / "spine.h5", tmp_path / "put2324uk.tab", tmp_path / "x"
    )
    pooled = ("--frs-years", "2022", "2023", "2024")
    release = [*base, *pooled, "--release-candidate", "--n-clones", "5"]
    # A roster before the area stages: the clone-first stages and the WAS
    # chain without its localiser.
    pre_geography = (
        ("frs_spine", "geographic_expand", "geographic_identity", "was_wealth"),
        {"was_wealth": ("assign_was_wealth",)},
    )
    monkeypatch.setattr(tool, "spec_roster", lambda spec: pre_geography)
    expected = (
        "--release-candidate builds the spine at the dense release's 5 "
        "geographic clones only on a geography-first roster, one that assigns "
        "every geographic clone its area (microcosm#931); the packaged UK "
        "spec's roster lacks: stage atomic_area_assign; stage local_authority; "
        "stage rfdr; stage area_brma; stage spi_copy_areas; stage private_rent; "
        "stage council_tax_localise; "
        "operation derive in spi_housing_shell; "
        "operation localise_main_residence_value in was_wealth."
    )
    with pytest.raises(SystemExit):
        tool._parse_args(release)
    assert expected in capsys.readouterr().err
    requested = tool._parse_args([*base, *pooled, "--n-clones", "5"])
    requested.release_candidate = True
    with pytest.raises(ValueError) as refused:
        tool.prepare_uk_spine_execution(requested)
    assert str(refused.value) == expected
    monkeypatch.setattr(tool, "spec_roster", lambda spec: _geography_first_roster())
    assert tool._parse_args(release).n_clones == 5
    assert tool._release_candidate_clones_refusal(5) is None
    assert tool._release_candidate_clones_refusal(7) is not None
    # The packaged spec's roster is geography-first, the WAS chain's
    # main-residence localiser included, so it takes 5 (microcosm#931).
    monkeypatch.setattr(tool, "spec_roster", spec_roster)
    packaged = roster_failures(
        *spec_roster(load_country_spec("uk")), from_sidecar=False
    )
    assert packaged == ()
    assert tool._release_candidate_clones_refusal(5) is None
    assert tool._parse_args(release).n_clones == 5


def test_driver_refuses_a_clone_count_its_synthetic_fixture_does_not_make(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A synthetic fixture's transforms and engine clone at its own
    config.geographic_clones, so a request for another count is refused while
    the spine is prepared, before any stage runs (microcosm#931)."""

    from microcosm.build.uk_runtime import graph_kernels

    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "fixture.json").write_text("{}", encoding="utf-8")
    tool = _load_tool()
    spec = _synthetic_spec(stage)
    monkeypatch.setattr(tool, "load_country_spec", lambda country: spec)
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    names = tool._uk_spine_stage_names(spec)
    monkeypatch.setattr(
        graph_kernels,
        "fixture_stage_plan_inputs",
        lambda source: (
            tuple(SimpleNamespace(stage=name) for name in names),
            {"geographic_expand": SimpleNamespace(clones=1)},
        ),
    )
    args = tool.parse_uk_spine_args(
        [
            "--synthetic-fixture-dir",
            str(fixture),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--smoke",
            "--no-staging",
            "--n-clones",
            "2",
        ]
    )
    with pytest.raises(ValueError, match="config.geographic_clones"):
        tool.prepare_uk_spine_execution(args)


def test_the_spine_build_takes_no_per_node_profile_option(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each step's memory and CPU figures are in the build's figures file and
    its record (tracker task 3.2 · 2), so the per-node memory profile, and
    the option that asked for it, are gone."""

    tool = _load_tool()

    with pytest.raises(SystemExit):
        tool._parse_args(["--help"])

    assert "profile" not in capsys.readouterr().out


def test_the_logbook_identity_takes_a_clone_count_other_than_one(
    tmp_path: Path,
) -> None:
    """A spine of more geographic clones is another build, so its clone count
    joins the Logbook identity digest; a one-clone build's digest is hashed
    from what it always was (microcosm#931)."""

    tool = _load_tool()
    base = _driver_arguments(
        tmp_path, tmp_path / "spine.h5", tmp_path / "put2324uk.tab", tmp_path / "x"
    )
    configs = {
        clones: tool._logbook_run_config(
            tool._parse_args([*base, "--n-clones", str(clones)]),
            stage_names=("frs_spine", "geographic_expand"),
            artifact_pins_digest="f" * 64,
            synthetic_fixture=None,
        )
        for clones in (1, 2)
    }
    assert set(configs[1]) == {
        "pipeline",
        "stages",
        "artifact_pins_digest",
        "spine_h5",
        "synthetic_fixture",
    }
    assert configs[2] == {**configs[1], "geographic_clones": 2}


def test_driver_refuses_missing_spi_tab(tmp_path: Path) -> None:
    tool = _load_tool()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    hmrc_ods = tmp_path / "Collated_Tables_3_1_to_3_11_2324.ods"
    hmrc_ods.write_text("synthetic\n", encoding="utf-8")
    args = tool._parse_args(
        [
            "--frs-raw-dir",
            str(raw_dir),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--spi-tab",
            str(tmp_path / "put2324uk.tab"),
            "--hmrc-ods",
            str(hmrc_ods),
        ]
    )

    with pytest.raises(ValueError, match="--spi-tab must be an existing file"):
        tool._validate_args(args)


def test_driver_reports_validation_failure_through_early_emitter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = _load_tool()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    hmrc_ods = tmp_path / "Collated_Tables_3_1_to_3_11_2324.ods"
    hmrc_ods.write_text("synthetic\n", encoding="utf-8")
    events = []

    class FakeEmitter:
        available = True

        def __init__(self, run_id: str) -> None:
            self.run = SimpleNamespace(run_id=run_id)

        def close(self) -> None:
            events.append(("close",))

        def fail(self, error: BaseException, **classification) -> None:
            events.append(("failed", str(error), classification))

    def start_emitter(**run):
        events.append(("started", run["run_id"]))
        return FakeEmitter(run["run_id"])

    monkeypatch.setattr(rowwise_staging, "_ACTIVE_EMITTER", None)
    monkeypatch.setattr(
        rowwise_staging, "start_local_telemetry_emitter_service", start_emitter
    )
    monkeypatch.setattr(tool, "preflight_digest", lambda pipeline: "0" * 64)
    monkeypatch.delenv("POPULACE_LOGBOOK_PREV_ROW_DIGEST", raising=False)

    status = tool.main(
        [
            "--frs-raw-dir",
            str(raw_dir),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--spi-tab",
            str(tmp_path / "missing-put2324uk.tab"),
            "--hmrc-ods",
            str(hmrc_ods),
            "--no-staging",
        ]
    )

    assert status == 1
    assert events[0][0] == "started"
    assert events[1][0] == "failed"
    assert "--spi-tab must be an existing file" in events[1][1]
    assert events[1][2] == {"failure_class": "error", "error_code": "BUILD_FAILED"}


def test_driver_refuses_misnamed_spi_tab(tmp_path: Path) -> None:
    tool = _load_tool()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    spi_tab = tmp_path / "spi.tab"
    spi_tab.write_text("synthetic\n", encoding="utf-8")
    hmrc_ods = tmp_path / "Collated_Tables_3_1_to_3_11_2324.ods"
    hmrc_ods.write_text("synthetic\n", encoding="utf-8")
    args = tool._parse_args(
        [
            "--frs-raw-dir",
            str(raw_dir),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--spi-tab",
            str(spi_tab),
            "--hmrc-ods",
            str(hmrc_ods),
        ]
    )

    with pytest.raises(ValueError, match="--spi-tab must name put2324uk.tab"):
        tool._validate_args(args)


def test_driver_refuses_missing_hmrc_ods(tmp_path: Path) -> None:
    tool = _load_tool()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    spi_tab = tmp_path / "put2324uk.tab"
    spi_tab.write_text("synthetic\n", encoding="utf-8")
    args = tool._parse_args(
        [
            "--frs-raw-dir",
            str(raw_dir),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--spi-tab",
            str(spi_tab),
            "--hmrc-ods",
            str(tmp_path / "hmrc.ods"),
        ]
    )

    with pytest.raises(ValueError, match="--hmrc-ods must be an existing file"):
        tool._validate_args(args)


def test_driver_refuses_misnamed_hmrc_ods(tmp_path: Path) -> None:
    tool = _load_tool()
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    spi_tab = tmp_path / "put2324uk.tab"
    spi_tab.write_text("synthetic\n", encoding="utf-8")
    hmrc_ods = tmp_path / "hmrc.txt"
    hmrc_ods.write_text("synthetic\n", encoding="utf-8")
    args = tool._parse_args(
        [
            "--frs-raw-dir",
            str(raw_dir),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--spi-tab",
            str(spi_tab),
            "--hmrc-ods",
            str(hmrc_ods),
        ]
    )

    with pytest.raises(ValueError, match="--hmrc-ods must end with '.ods'"):
        tool._validate_args(args)


def test_driver_rejects_non_rung_sample_fraction(tmp_path: Path) -> None:
    tool = _load_tool()

    with pytest.raises(SystemExit):
        tool._parse_args(
            [
                "--frs-raw-dir",
                str(tmp_path),
                "--spine-h5",
                str(tmp_path / "spine.h5"),
                "--spi-tab",
                str(tmp_path / "put2324uk.tab"),
                "--hmrc-ods",
                str(tmp_path / "hmrc.ods"),
                "--sample-fraction",
                "0.5",
            ]
        )


def test_driver_derives_rung_tokens_from_sample_fraction() -> None:
    tool = _load_tool()

    assert tool.UK_SAMPLE_RUNG_TOKENS[tool._rung_sample_fraction("0.01")] == "f001"
    assert tool.UK_SAMPLE_RUNG_TOKENS[tool._rung_sample_fraction("0.10")] == "f010"
    assert tool.UK_SAMPLE_RUNG_TOKENS[tool._rung_sample_fraction("1.0")] == "f100"


def test_driver_accepts_full_fixture_smoke_posture(tmp_path: Path) -> None:
    tool = _load_tool()

    args = tool._parse_args(
        [
            "--frs-raw-dir",
            str(tmp_path),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--spi-tab",
            str(tmp_path / "put2324uk.tab"),
            "--hmrc-ods",
            str(tmp_path / "hmrc.ods"),
            "--sample-seed",
            "41",
            "--smoke",
        ]
    )

    assert args.sample_fraction == 1.0
    assert tool._sample_token(args) == "f100"
    assert (
        tool._new_build_id(datetime(2026, 9, 8, tzinfo=UTC))
        == "uk-frs-spine-20260908T000000Z"
    )


def test_driver_accepts_synthetic_fixture_for_remote_smoke(tmp_path: Path) -> None:
    tool = _load_tool()

    args = tool._parse_args(
        [
            "--synthetic-fixture-dir",
            str(tmp_path / "fixture"),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--smoke",
            "--staging-read-back",
        ]
    )

    assert args.smoke
    assert args.staging_read_back
    assert not args.staging_local_only


@pytest.mark.parametrize(
    "extra",
    [
        ["--smoke", "--release-candidate"],
        [
            "--sample-fraction",
            "0.10",
            "--checkpoint-dir",
            "checkpoints",
        ],
    ],
)
def test_driver_refuses_incompatible_smoke_or_sampling_options(
    tmp_path: Path, extra: list[str]
) -> None:
    tool = _load_tool()

    with pytest.raises(SystemExit):
        tool._parse_args(
            [
                "--frs-raw-dir",
                str(tmp_path),
                "--spine-h5",
                str(tmp_path / "spine.h5"),
                "--spi-tab",
                str(tmp_path / "put2324uk.tab"),
                "--hmrc-ods",
                str(tmp_path / "hmrc.ods"),
                *extra,
            ]
        )


def test_driver_refuses_synthetic_fixture_without_smoke(tmp_path: Path) -> None:
    tool = _load_tool()

    with pytest.raises(SystemExit):
        tool._parse_args(
            [
                "--synthetic-fixture-dir",
                str(tmp_path / "fixture"),
                "--spine-h5",
                str(tmp_path / "spine.h5"),
                "--staging-local-only",
            ]
        )


def test_remote_spine_staging_hands_its_run_files_to_the_build_emitter(
    tmp_path: Path, fake_telemetry_emitters
) -> None:
    from microcosm.build.uk_runtime import rowwise_staging, spine_build

    tool = _load_tool()
    args = tool._parse_args(
        [
            "--frs-raw-dir",
            str(tmp_path),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--spi-tab",
            str(tmp_path / "put2324uk.tab"),
            "--hmrc-ods",
            str(tmp_path / "hmrc.ods"),
        ]
    )
    state = SimpleNamespace(build_id="uk-spine-attempt-fixture")
    # The household build starts the process's one emitter through the UK
    # run telemetry module, as the calibration does.
    emitter = rowwise_staging.start_telemetry_emitter(
        args,
        build_id=state.build_id,
        pipeline="uk-frs-spine",
        run_kind="spine",
        resource_plan=None,
    )
    assert rowwise_staging.active_emitter() is emitter
    bundle = spine_build._create_staging_run_bundle(args, state=state)

    assert bundle.emitter_client is emitter.client
    # The run's start reached the emitter when the bundle opened.
    request = emitter.client.run_file_requests[-1]
    assert (request.repository, request.run_id, request.prefix) == (
        "policyengine/populace-uk-staging",
        "uk-spine-attempt-fixture",
        "runs",
    )
    assert "runs/uk-spine-attempt-fixture/progress.json" in emitter.client.paths(
        "policyengine/populace-uk-staging"
    )
    emitter.close()


def test_driver_exposes_all_staging_modes_and_rejects_empty_remote(
    tmp_path: Path,
) -> None:
    tool = _load_tool()
    base = [
        "--frs-raw-dir",
        str(tmp_path),
        "--spine-h5",
        str(tmp_path / "spine.h5"),
        "--spi-tab",
        str(tmp_path / "put2324uk.tab"),
        "--hmrc-ods",
        str(tmp_path / "hmrc.ods"),
    ]

    remote = tool._parse_args(base)
    local = tool._parse_args([*base, "--staging-local-only"])
    disabled = tool._parse_args([*base, "--no-staging"])

    assert remote.staging_repo_id == "policyengine/populace-uk-staging"
    assert not remote.staging_local_only and not remote.no_staging
    assert local.staging_local_only and not local.no_staging
    assert disabled.no_staging and not disabled.staging_local_only
    with pytest.raises(SystemExit):
        tool._parse_args([*base, "--staging-repo-id", ""])
    with pytest.raises(SystemExit):
        tool._parse_args([*base, "--staging-local-only", "--staging-read-back"])


def test_driver_refuses_checkpoint_dir_on_sampled_rung(tmp_path: Path) -> None:
    tool = _load_tool()

    with pytest.raises(SystemExit):
        tool._parse_args(
            [
                "--frs-raw-dir",
                str(tmp_path),
                "--spine-h5",
                str(tmp_path / "spine.h5"),
                "--spi-tab",
                str(tmp_path / "put2324uk.tab"),
                "--hmrc-ods",
                str(tmp_path / "hmrc.ods"),
                "--sample-fraction",
                "0.10",
                "--checkpoint-dir",
                str(tmp_path / "checkpoints"),
            ]
        )


def test_driver_records_sampled_spine_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tables")
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "spine.h5"
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    # The root's rung sampler lives in national_sampling (microcosm#931).
    from microcosm.build.uk_runtime import national_sampling

    monkeypatch.setattr(
        national_sampling,
        "sample_frame_households",
        lambda frame, **kwargs: (
            frame,
            {"eligible_households": len(frame.table("household"))},
        ),
    )
    monkeypatch.setattr(
        national_sampling,
        "normalize_sampled_household_mass",
        lambda frame, **kwargs: (frame, 1.0),
    )

    assert (
        tool.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(output),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--sample-fraction",
                "0.10",
                "--sample-seed",
                "999",
                "--no-staging",
            ]
        )
        == 0
    )

    sidecar = json.loads(output.with_suffix(".build.json").read_text())
    assert sidecar["sampling"] == {
        "fraction": 0.1,
        "seed": 999,
        "rung_token": "f010",
        "pre_household_count": 2,
        "post_household_count": 2,
        "normalization_factor": 1.0,
        "receipt": {"eligible_households": 2},
    }
    rows = load_spool_rows(tmp_path / "logbook-spool")
    assert rows[0].rung == "f010"


def test_driver_marks_full_fixture_smoke_outputs_non_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tables")
    h5py = pytest.importorskip("h5py")
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "smoke.h5"
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    assert (
        tool.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(output),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--sample-seed",
                "41",
                "--smoke",
                "--staging-local-only",
                "--staging-run-id",
                "full-smoke-test",
                "--staging-dir",
                str(tmp_path / "staging"),
            ]
        )
        == 0
    )

    sidecar = json.loads(output.with_suffix(".build.json").read_text())
    assert sidecar["non_release"] is True
    assert sidecar["release_posture"] == "non_release_smoke"
    assert sidecar["sampling"] is None
    bundle = validate_v2_bundle(tmp_path / "staging", "full-smoke-test")
    assert bundle["run_manifest"]["non_release"] is True
    assert bundle["run_manifest"]["sample"] == {"mode": "full"}
    assert sidecar["staging_delivery"] == bundle["run_manifest"]["delivery"]
    event_pairs = [(event["stage_id"], event["status"]) for event in bundle["events"]]
    assert ("frs_spine", "started") in event_pairs
    assert ("frs_spine", "completed") in event_pairs
    assert ("sampling", "completed") in event_pairs
    assert ("spine_h5_creation", "completed") in event_pairs
    assert ("sidecar_creation", "completed") in event_pairs
    assert event_pairs[-1] == ("complete", "completed")
    with h5py.File(output, mode="r") as file:
        assert bool(file.attrs["populace_non_release"]) is True
        assert file.attrs["populace_release_posture"] == "smoke"
        assert file.attrs["populace_smoke_build_id"].startswith("uk-frs-spine-")
    rows = load_spool_rows(tmp_path / "logbook-spool")
    assert rows[0].rung == "f100"
    # The written file's digest (after smoke marking) is recorded everywhere
    # a downstream build or an operator would look for it.
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    assert sidecar["output"] == {
        "filename": output.name,
        "sha256": digest,
        "size_bytes": output.stat().st_size,
    }
    assert (tmp_path / "smoke.h5.sha256").read_text() == f"{digest}  smoke.h5\n"
    created = [
        event
        for event in bundle["events"]
        if (event["stage_id"], event["status"]) == ("spine_h5_creation", "completed")
    ]
    assert created[0]["details"]["sha256"] == digest
    assert rows[0].gate_verdicts["pipeline"]["artifact_sha256"] == digest


_RECORDED_SMOKE_RUN_ID = "recorded-smoke-spine"


def _run_recorded_smoke_spine(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    checkpoint_dir: Path | None,
) -> tuple[Path, list[tuple[str, str, dict[str, bool]]]]:
    """Run the full-fixture smoke spine and record its stage updates in order.

    Each entry names one stage update, or the graph run's return, together
    with which of the build's files existed at that moment. A test can then
    tell which stage was open while each file was written.
    """

    pytest.importorskip("tables")
    pytest.importorskip("h5py")
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "smoke.h5"
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    checkpoint_root = (
        checkpoint_dir
        if checkpoint_dir is not None
        else tmp_path / f".{output.stem}.checkpoints"
    )
    watched_files = {
        "graph_manifest": checkpoint_root / "spine.graph.json",
        "evidence_capture_timing": checkpoint_root / "evidence-capture-timing.jsonl",
        "spine_h5": output,
        "replay_sidecar": output.with_suffix(".hmrc_replay.json"),
        "build_sidecar": output.with_suffix(".build.json"),
    }
    if checkpoint_dir is not None:
        watched_files["checkpoint_h5"] = checkpoint_dir / "frs_spine.h5"
    timeline: list[tuple[str, str, dict[str, bool]]] = []

    def existing_files() -> dict[str, bool]:
        return {name: path.exists() for name, path in watched_files.items()}

    record_stage = tool._record_stage
    run_graph = tool.run_graph

    def recording_record_stage(staging_bundle, emitter, stage_id, status, **details):
        timeline.append((stage_id, status, existing_files()))
        record_stage(staging_bundle, emitter, stage_id, status, **details)

    def recording_run_graph(*args, **kwargs):
        manifest = run_graph(*args, **kwargs)
        timeline.append(("graph", "returned", existing_files()))
        return manifest

    monkeypatch.setattr(tool, "_record_stage", recording_record_stage)
    monkeypatch.setattr(tool, "run_graph", recording_run_graph)
    argv = [
        "--frs-raw-dir",
        str(raw_dir),
        "--spine-h5",
        str(output),
        "--spi-tab",
        str(spi_tab),
        "--hmrc-ods",
        str(hmrc_ods),
        "--sample-seed",
        "41",
        "--smoke",
        "--staging-local-only",
        "--staging-run-id",
        _RECORDED_SMOKE_RUN_ID,
        "--staging-dir",
        str(tmp_path / "staging"),
    ]
    if checkpoint_dir is not None:
        argv += ["--checkpoint-dir", str(checkpoint_dir)]

    assert tool.main(argv) == 0
    return output, timeline


@pytest.mark.parametrize("with_checkpoint_dir", [False, True])
def test_driver_reports_work_after_the_graph_run_inside_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_checkpoint_dir: bool
) -> None:
    """Every stretch of work after the graph run belongs to a reported stage.

    The staging dashboard draws one bar segment per top-level stage, so work
    done between two stages shows as an unexplained empty stretch.
    """

    checkpoint_dir = tmp_path / "checkpoints" if with_checkpoint_dir else None
    _output, timeline = _run_recorded_smoke_spine(
        tmp_path, monkeypatch, checkpoint_dir=checkpoint_dir
    )

    updates = [(stage_id, status) for stage_id, status, _files in timeline]
    after_graph = timeline[updates.index(("graph", "returned")) :]
    checkpoint_updates = (
        [("checkpoint_h5_creation", "started"), ("checkpoint_h5_creation", "completed")]
        if with_checkpoint_dir
        else []
    )
    assert [(stage_id, status) for stage_id, status, _files in after_graph] == [
        ("graph", "returned"),
        ("graph_evidence_capture", "started"),
        ("graph_evidence_capture", "completed"),
        ("sampling", "completed"),
        ("validation", "started"),
        ("validation", "completed"),
        ("spine_h5_creation", "started"),
        ("spine_h5_creation", "completed"),
        *checkpoint_updates,
        ("sidecar_creation", "started"),
        ("sidecar_creation", "completed"),
    ]
    files_at = {(stage_id, status): files for stage_id, status, files in after_graph}
    # The graph manifest and the run evidence are written inside the
    # evidence-capture stage, which opens as soon as the graph run returns.
    capture_started = files_at["graph_evidence_capture", "started"]
    capture_completed = files_at["graph_evidence_capture", "completed"]
    assert not capture_started["graph_manifest"]
    assert not capture_started["evidence_capture_timing"]
    assert capture_completed["graph_manifest"]
    assert capture_completed["evidence_capture_timing"]
    if with_checkpoint_dir:
        assert files_at["checkpoint_h5_creation", "started"]["spine_h5"]
        assert not files_at["checkpoint_h5_creation", "started"]["checkpoint_h5"]
        assert files_at["checkpoint_h5_creation", "completed"]["checkpoint_h5"]
    # The HMRC replay sidecar is written inside sidecar_creation.
    assert not files_at["sidecar_creation", "started"]["replay_sidecar"]
    assert files_at["sidecar_creation", "completed"]["replay_sidecar"]
    assert files_at["sidecar_creation", "completed"]["build_sidecar"]


def test_driver_copies_the_finished_spine_h5_into_the_checkpoint_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checkpoint is the output file whose digest the sidecar records."""

    h5py = pytest.importorskip("h5py")
    checkpoint_dir = tmp_path / "checkpoints"
    output, _timeline = _run_recorded_smoke_spine(
        tmp_path, monkeypatch, checkpoint_dir=checkpoint_dir
    )

    checkpoint = checkpoint_dir / "frs_spine.h5"
    sidecar = json.loads(output.with_suffix(".build.json").read_text())
    digest = sidecar["output"]["sha256"]
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    # The copy keeps the smoke marking, so a non-release frame never passes
    # as a release checkpoint.
    with h5py.File(checkpoint, mode="r") as file:
        assert bool(file.attrs["populace_non_release"]) is True
        assert file.attrs["populace_release_posture"] == "smoke"
    bundle = validate_v2_bundle(tmp_path / "staging", _RECORDED_SMOKE_RUN_ID)
    checkpoint_events = [
        event
        for event in bundle["events"]
        if (event["stage_id"], event["status"])
        == ("checkpoint_h5_creation", "completed")
    ]
    assert len(checkpoint_events) == 1
    assert checkpoint_events[0]["details"] == {
        "sha256": digest,
        "size_bytes": checkpoint.stat().st_size,
    }


def test_driver_records_sanitized_failed_staging_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "failed.h5"
    staging_dir = tmp_path / "staging"
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    secret = "operator-secret-value"

    def _fail_graph(*args, **kwargs):
        raise RuntimeError(f"{tmp_path}/adult.tab token={secret}")

    monkeypatch.setattr(tool, "run_graph", _fail_graph)

    assert (
        tool.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(output),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--staging-local-only",
                "--staging-dir",
                str(staging_dir),
                "--staging-run-id",
                "failed-staging-test",
            ]
        )
        == 1
    )

    bundle = validate_v2_bundle(staging_dir, "failed-staging-test")
    manifest = bundle["run_manifest"]
    serialized = json.dumps(bundle, default=str)
    assert manifest["status"] == "failed"
    assert manifest["failure"]["error_code"] == "BUILD_FAILED"
    assert secret not in serialized
    assert str(tmp_path) not in serialized


@pytest.mark.parametrize(
    ("stop", "exit_type", "error_code", "failure_class"),
    [
        ("sigint", KeyboardInterrupt, "INTERRUPTED", "interrupted"),
        ("sigterm", SystemExit, "TERMINATED", "terminated"),
    ],
)
def test_driver_records_an_operator_stop_as_a_discarded_attempt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
    exit_type: type[BaseException],
    error_code: str,
    failure_class: str,
) -> None:
    """Ctrl-C and SIGTERM close the staging run failed with their own class,
    record a discarded row, and leave the process with the matching exit."""
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "stopped.h5"
    staging_dir = tmp_path / "staging"
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)

    def _stop_graph(*args, **kwargs):
        if stop == "sigterm":
            os.kill(os.getpid(), signal.SIGTERM)
        raise KeyboardInterrupt

    monkeypatch.setattr(tool, "run_graph", _stop_graph)
    previous_handler = signal.getsignal(signal.SIGTERM)

    with pytest.raises(exit_type) as raised:
        tool.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(output),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--staging-local-only",
                "--staging-dir",
                str(staging_dir),
                "--staging-run-id",
                "stopped-staging-test",
            ]
        )

    if exit_type is SystemExit:
        assert raised.value.code == 143
    assert signal.getsignal(signal.SIGTERM) == previous_handler
    manifest = validate_v2_bundle(staging_dir, "stopped-staging-test")["run_manifest"]
    assert manifest["status"] == "failed"
    assert (
        manifest["failure"]["error_code"],
        manifest["failure"]["failure_class"],
    ) == (error_code, failure_class)
    rows = load_spool_rows(tmp_path / "logbook-spool")
    assert [row.disposition for row in rows] == ["discarded"]


def test_uk_spine_build_blocks_after_the_assembled_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A check refusal inside ``run_graph`` still leaves ``spine_gates.json``
    as today, and the build stops when it finishes its household-base part.

    The assembled checks run as a graph node and the first later stage
    refuses on its stored verdict, so ``run_graph`` raises before the
    success-path materialisation. The driver records the stored report in
    ``spine_gates.json``: blocked at ``assembled``, the transferred phase
    unreached. It then finishes the ``spine`` part with the stage the node
    saved, which the refusal carries: the part file is stopped at
    ``spine.assembled``, the stop is in the receipt and on stderr, and no H5
    is written.
    """
    from microcosm.build.gate_battery import (
        EvaluatorBinding,
        EvidenceContext,
        GateOutcome,
        GatePhaseReport,
        GateStatus,
        gate_phase_report_payload,
    )
    from microcosm.build.gates import GateResult
    from microcosm.build.uk_runtime.graph_check_runs import run_stage_in_node
    from microcosm.build.uk_runtime.graph_evidence import (
        require_uk_spine_gate_admission,
    )
    from microcosm.graph import NodeRejected
    from test_support.microcosm_build.uk_household_base import passing_registry

    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "blocked.h5"
    tool = _load_tool()
    # The assembled checkpoint ends at area_brma, which the roster carries; no
    # stage runs here (microcosm#931).
    spec = _synthetic_spec(stage, assembled_boundary=True)
    # The synthetic roster carries the real gate declarations, so the driver
    # arms the spine battery and the graph gains its gate nodes.
    spec.gates = load_country_spec("uk").gates
    monkeypatch.setattr(tool, "load_country_spec", lambda country: spec)
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)

    gates = tool._spine_gate_manifest_from_spec(spec)
    assembled = [entry for entry in gates.gates if entry.phase == "spine.assembled"]
    failed = assembled[0]
    report = GatePhaseReport(
        "spine.assembled",
        tuple(
            GateOutcome(
                entry,
                GateStatus.FAILED if entry is failed else GateStatus.PASSED,
                GateResult(
                    name=entry.id,
                    passed=entry is not failed,
                    failures=(
                        ("synthetic assembled failure",) if entry is failed else ()
                    ),
                    details={},
                ),
            )
            for entry in assembled
        ),
    )
    stored = json.dumps(gate_phase_report_payload(report, gates=gates)).encode()
    # The stage as the node saved it, under the run's settings.
    registry = passing_registry(gates)
    registry[failed.gate] = EvaluatorBinding(
        name=failed.gate,
        evaluator=lambda context, parameters: GateResult(
            name=failed.gate, passed=False, failures=("synthetic assembled failure",)
        ),
        parameter_keys=registry[failed.gate].parameter_keys,
        needs_frame=False,
    )
    _, saved = run_stage_in_node(
        gates,
        "spine",
        "spine.assembled",
        release_id="uk-spine-blocked-test",
        release_candidate=False,
        reduced_build=None,
        synthetic_smoke=False,
        conditions=None,
        evidence=EvidenceContext(),
        registry=registry,
    )

    def _refuse_admission(*_args, **_kwargs):
        # What the first post-checkpoint stage does with the stored verdict,
        # wrapped the way the executor wraps a kernel failure.
        context = SimpleNamespace(
            artifacts={
                "spine_gate": SimpleNamespace(payload=stored),
                "spine_check_results": SimpleNamespace(payload=saved),
            },
            node=SimpleNamespace(artifact_inputs=()),
            params={
                "spine_gate_phase": "assembled",
                "spine_gate_release_candidate": False,
                "spine_gate_synthetic_smoke": False,
            },
        )
        try:
            require_uk_spine_gate_admission(context)
        except ValueError as refusal:
            raise NodeRejected(
                f"Node 'frs_age_tail' kernel 'uk.stage@1' failed: {refusal}"
            ) from refusal
        pytest.fail("the stored assembled verdict did not refuse admission")

    monkeypatch.setattr(tool, "run_graph", _refuse_admission)

    assert (
        tool.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(output),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--no-staging",
            ]
        )
        == 1
    )

    report_path = output.with_suffix(".spine_gates.json")
    results_path = output.with_suffix(".spine.check_results.json")
    err = capsys.readouterr().err
    assert (
        "UK FRS spine build failed: Checks stopped the build at stage "
        f"'spine.assembled' (results: {results_path})"
    ) in err
    assert f"[{failed.id}] synthetic assembled failure" in err
    (part,) = json.loads(results_path.read_text(encoding="utf-8"))["parts"]
    assert (part["part"], part["finished"], part["stopped_at"]) == (
        "spine",
        True,
        "spine.assembled",
    )
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["blocked_at_phase"] == "spine.assembled"
    assert payload["gates"][failed.id]["status"] == "failed"
    transferred = [
        entry.id for entry in gates.gates if entry.phase == "spine.transferred"
    ]
    assert transferred
    assert {payload["gates"][gate_id]["status"] for gate_id in transferred} == {
        "unreached"
    }
    assert not output.exists()
    receipts = list((tmp_path / "logbook-receipts").rglob("error.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["error_type"].endswith(
        "StageBlockedError"
    )
    rows = load_spool_rows(tmp_path / "logbook-spool")
    assert len(rows) == 1
    assert rows[0].disposition == "failed"


def test_driver_sampled_named_edge_aborts_with_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "spine.h5"
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)

    def _raise_named_edge(*args, **kwargs):
        raise ValueError(tool._RUNG_NAMED_EDGE_SIGNATURE)

    # The root's rung sampler lives in national_sampling (microcosm#931).
    from microcosm.build.uk_runtime import national_sampling

    monkeypatch.setattr(national_sampling, "sample_frame_households", _raise_named_edge)

    assert (
        tool.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(output),
                "--spi-tab",
                str(spi_tab),
                "--hmrc-ods",
                str(hmrc_ods),
                "--sample-fraction",
                "0.10",
                "--no-staging",
            ]
        )
        == tool._RUNG_ABORT_EXIT_CODE
    )

    receipt = json.loads(output.with_suffix(".rung_abort.json").read_text())
    assert receipt["named_edge"] == "spine_split_singleton_class"
    assert receipt["sampling"]["rung_token"] == "f010"
    assert not output.exists()
    rows = load_spool_rows(tmp_path / "logbook-spool")
    assert rows[0].disposition == "discarded"
    assert rows[0].rung == "f010"


def test_refuses_missing_tab(tmp_path: Path) -> None:
    stage = _write_fixture(tmp_path)
    (tmp_path / "adult.tab").unlink()

    with pytest.raises(FileNotFoundError, match="adult.tab"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_refuses_size_mismatch(tmp_path: Path) -> None:
    stage = _write_fixture(tmp_path)
    with (tmp_path / "adult.tab").open("a", encoding="utf-8") as stream:
        stream.write("\n")

    with pytest.raises(ValueError, match="differs from the registered"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_refuses_sha_mismatch(tmp_path: Path) -> None:
    stage = _write_fixture(tmp_path)
    adult_path = tmp_path / "adult.tab"
    payload = adult_path.read_bytes()
    replacement = b"2" if payload[:1] != b"2" else b"1"
    adult_path.write_bytes(replacement + payload[1:])
    assert adult_path.stat().st_size == next(
        int(artifact["size_bytes"])
        for artifact in stage.artifacts
        if artifact["table"] == "adult"
    )

    with pytest.raises(ValueError, match="sha256 differs from the registered pin"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_read_pinned_tab_refuses_a_zero_placeholder_pin(tmp_path) -> None:
    """A 64-zero digest with size 0 (the pre-landing NTS placeholder) never reads."""

    from microcosm.build.uk_runtime.frs_spine import read_pinned_tab

    tab = tmp_path / "trip_eul_2002-2024.tab"
    tab.write_text("TripID\tW5\n1\t1.0\n", encoding="utf-8")
    placeholder = {"sha256": "0" * 64, "size_bytes": 0}
    with pytest.raises(ValueError, match="differs from the registered 0"):
        read_pinned_tab(tab, placeholder)


def test_read_pinned_tab_reads_only_the_declared_columns(tmp_path) -> None:
    """A wide tab reads selectively after the whole file's pins are checked."""

    import hashlib

    from microcosm.build.uk_runtime.frs_spine import read_pinned_tab

    tab = tmp_path / "was_round_8_person.tab"
    tab.write_text(
        "CASER8\tPersonR8\tDVFLISAvR8\tunused\n1\t1\t500\tx\n1\t2\t0\ty\n",
        encoding="utf-8",
    )
    pins = {
        "sha256": hashlib.sha256(tab.read_bytes()).hexdigest(),
        "size_bytes": tab.stat().st_size,
    }

    table = read_pinned_tab(tab, pins, columns=("caser8", "PERSONR8", "DVFLISAvR8"))

    assert list(table.columns) == ["caser8", "personr8", "dvflisavr8"]
    assert table["dvflisavr8"].tolist() == [500, 0]
    with pytest.raises(
        ValueError, match=r"missing required column\(s\): \['flisavr8'\]"
    ):
        read_pinned_tab(tab, pins, columns=("CASER8", "FLISAVR8"))
    with pytest.raises(ValueError, match="sha256 differs from the registered pin"):
        read_pinned_tab(tab, {**pins, "sha256": "f" * 64}, columns=("CASER8",))


def test_read_pinned_tab_selects_columns_of_a_long_mixed_type_tab(tmp_path) -> None:
    """A long tab whose selected column turns from numbers to text reads.

    pandas' chunked parser mis-indexes such a column under a callable column
    filter and raises IndexError (FRS 2024-25 adult.tab did), so a selective
    read names its columns by position and reads them as text.
    """

    import hashlib

    from microcosm.build.uk_runtime.frs_spine import read_pinned_tab

    rows = 300_000
    tab = tmp_path / "adult.tab"
    lines = ["SERNUM\tB\tC\tD\tMIXED", *(f"{row}\t1\t2\t3\t1" for row in range(rows))]
    lines[-1] = f"{rows - 1}\t1\t2\t3\tx"
    tab.write_text("\n".join(lines) + "\n", encoding="utf-8")
    pins = {
        "sha256": hashlib.sha256(tab.read_bytes()).hexdigest(),
        "size_bytes": tab.stat().st_size,
    }

    table = read_pinned_tab(tab, pins, columns=("sernum", "mixed"))

    assert list(table.columns) == ["sernum", "mixed"]
    assert len(table) == rows
    assert table["mixed"].iloc[0] == 1
    assert np.isnan(table["mixed"].iloc[-1])


def _pinned_tab_file(path: Path, lines: list[str]) -> dict[str, object]:
    """Write ``lines`` as a tab and return the pins of its bytes."""

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    payload = path.read_bytes()
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "size_bytes": len(payload),
    }


def test_a_selective_read_converts_each_column_as_a_whole_read_does(
    tmp_path: Path,
) -> None:
    """The named columns, read as text in blocks of rows and converted once
    joined, equal the same columns of a whole read, types included: a
    true-or-false column without blanks is bool, one with a blank holds 1.0,
    0.0 and NaN, a field of spaces is NaN, and a column whose values turn to
    text in a later block reads."""

    from microcosm.build.uk_runtime.frs_spine import read_pinned_tab

    rows = 45_000  # more than two of the reader's blocks of rows
    lines = ["SERNUM\tAmount\tTRUTH\tGappy\tLATE\tSPACED\tEMPTY\tUNUSED"]
    for row in range(rows):
        amount = "" if row % 9_000 == 4 else f"{row}.25"
        truth = "True" if row % 3 else "FALSE"
        gappy = "" if row == 30_000 else ("true" if row % 2 else "False")
        late = "x" if row == rows - 1 else str(row % 7)
        spaced = " " if row % 11 == 0 else str(row % 5)
        lines.append(f"{row}\t{amount}\t{truth}\t{gappy}\t{late}\t{spaced}\t\tjunk")
    tab = tmp_path / "survey.tab"
    pins = _pinned_tab_file(tab, lines)

    chosen = read_pinned_tab(
        tab,
        pins,
        columns=("late", "SERNUM", "amount", "truth", "gappy", "spaced", "empty"),
    )
    whole = read_pinned_tab(tab, pins)

    assert list(chosen.columns) == [
        "sernum",
        "amount",
        "truth",
        "gappy",
        "late",
        "spaced",
        "empty",
    ]
    pd.testing.assert_frame_equal(chosen, whole[list(chosen.columns)], check_exact=True)
    assert chosen["truth"].dtype == bool
    assert chosen["gappy"].dtype == np.float64
    assert set(chosen["gappy"].dropna()) == {0.0, 1.0}
    assert chosen["gappy"].isna().sum() == 1
    assert np.isnan(chosen["late"].iloc[-1])
    assert chosen["spaced"].isna().sum() == len(range(0, rows, 11))


def test_a_selective_read_reads_true_or_false_text_in_any_capitals(
    tmp_path: Path,
) -> None:
    """pandas reads true or false in any capitals as bool, so a selective
    read does too; text with spaces around it stays text, which converts to
    NaN."""

    from microcosm.build.uk_runtime.frs_spine import read_pinned_tab

    tab = tmp_path / "survey.tab"
    pins = _pinned_tab_file(
        tab,
        [
            "SERNUM\tMIXED\tGAPPY\tPADDED",
            "1\ttRuE\tfAlSe\t true",
            "2\tFaLsE\t\tfalse ",
            "3\tTRUE\tTrUe\tTrue",
        ],
    )

    chosen = read_pinned_tab(tab, pins, columns=("mixed", "gappy", "padded"))
    whole = read_pinned_tab(tab, pins)

    pd.testing.assert_frame_equal(chosen, whole[list(chosen.columns)], check_exact=True)
    assert chosen["mixed"].tolist() == [True, False, True]
    assert chosen["gappy"].tolist()[::2] == [0.0, 1.0]
    assert chosen["padded"].isna().all()


def test_a_selective_read_converts_long_integer_text_as_a_whole_read_does(
    tmp_path: Path,
) -> None:
    """Integer text of 17 or more digits converts to the same float as in a
    whole read, to the last bit: in a column with a blank (the whole read
    types it as float), beyond 2**64, and beside a decimal."""

    from microcosm.build.uk_runtime.frs_spine import read_pinned_tab

    with_blank = ["92532813112654177", "123456789012345678", "-987654321098765432"]
    beyond_uint64 = [str(2**70), str(2**65 + 1), "123456789012345678901234"]
    beside_decimal = ["9007199254740993", "1.5", "99999999999999999"]
    lines = ["SERNUM\tWITH_BLANK\tBEYOND\tDECIMAL\tSMALL"]
    for row in range(3):
        lines.append(
            f"{row}\t{with_blank[row]}\t{beyond_uint64[row]}\t{beside_decimal[row]}\t{row}"
        )
    lines.append("3\t\t1\t2\t3")
    tab = tmp_path / "survey.tab"
    pins = _pinned_tab_file(tab, lines)

    chosen = read_pinned_tab(
        tab, pins, columns=("with_blank", "beyond", "decimal", "small")
    )
    whole = read_pinned_tab(tab, pins)

    pd.testing.assert_frame_equal(chosen, whole[list(chosen.columns)], check_exact=True)
    assert chosen["with_blank"].iloc[0] == float(92532813112654177)
    assert chosen["beyond"].iloc[0] == float(2**70)


def test_long_integer_text_beside_quoted_tabs_and_line_breaks_converts_as_before(
    tmp_path: Path,
) -> None:
    """A quoted field holding a tab, a line break or a quote keeps its text
    when a column of long integer text is read again, so pandas converts it
    as in the whole read: a tab or line break around digits still reads as
    that number."""

    from microcosm.build.uk_runtime.frs_spine import read_pinned_tab

    tab = tmp_path / "survey.tab"
    pins = _pinned_tab_file(
        tab,
        [
            "SERNUM\tTABBED\tBROKEN\tQUOTED",
            '1\t"\t5"\t"5\n"\t"5""x"',
            "2\t92532813112654177\t92532813112654177\t92532813112654177",
            "3\t\t7\t",
        ],
    )

    chosen = read_pinned_tab(tab, pins, columns=("tabbed", "broken", "quoted"))
    whole = read_pinned_tab(tab, pins)

    pd.testing.assert_frame_equal(chosen, whole[list(chosen.columns)], check_exact=True)
    assert chosen["tabbed"].tolist()[:2] == [5.0, float(92532813112654177)]
    assert chosen["broken"].dtype == np.int64


def test_a_selective_read_of_a_tab_without_rows_gives_the_whole_reads_types(
    tmp_path: Path,
) -> None:
    """A tab with a header and no rows reads as empty columns of the type a
    whole read gives them, whether read selectively or whole."""

    from microcosm.build.uk_runtime.frs_spine import read_pinned_tab

    tab = tmp_path / "survey.tab"
    pins = _pinned_tab_file(tab, ["SERNUM\tAmount\tUNUSED"])

    chosen = read_pinned_tab(tab, pins, columns=("sernum", "amount"))
    whole = read_pinned_tab(tab, pins)

    assert len(chosen) == 0
    assert list(chosen.columns) == ["sernum", "amount"]
    pd.testing.assert_frame_equal(chosen, whole[list(chosen.columns)], check_exact=True)


def test_a_selective_read_keeps_the_text_of_salsac_and_ucstart(
    tmp_path: Path,
) -> None:
    """The job tab's SALSAC and the benefits tab's UCSTART keep their text
    beside the numeric conversion, which blanks a date."""

    from microcosm.build.uk_runtime.frs_spine import read_pinned_tab

    job = tmp_path / "job.tab"
    job_pins = _pinned_tab_file(job, ["SERNUM\tSALSAC\tUGROSS", "1\t1\t300", "2\t \t0"])
    benefits = tmp_path / "benefits.tab"
    benefit_pins = _pinned_tab_file(
        benefits, ["SERNUM\tUCSTART\tBENEFIT", "1\t03/01/2024\t95", "2\t\t4"]
    )

    chosen_job = read_pinned_tab(job, job_pins, columns=("sernum", "salsac"))
    chosen_benefits = read_pinned_tab(
        benefits, benefit_pins, columns=("sernum", "ucstart")
    )

    assert chosen_job["salsac_raw"].tolist() == ["1", " "]
    assert chosen_benefits["ucstart_raw"].iloc[0] == "03/01/2024"
    assert pd.isna(chosen_benefits["ucstart_raw"].iloc[1])
    assert chosen_benefits["ucstart"].isna().all()


def test_a_linked_tab_reads_as_the_file_it_links_to(tmp_path: Path) -> None:
    """The pin check refuses a link, so the reader resolves the tab's path
    first: a build that links its tabs reads them as before."""

    from microcosm.build.uk_runtime.frs_spine import read_pinned_tab

    store = tmp_path / "store"
    store.mkdir()
    target = store / "blob"
    pins = _pinned_tab_file(target, ["SERNUM\tAGE", "1\t40", "2\t50"])
    link = tmp_path / "adult.tab"
    link.symlink_to(target)

    pd.testing.assert_frame_equal(
        read_pinned_tab(link, pins), read_pinned_tab(target, pins)
    )
    assert read_pinned_tab(link, pins, columns=["age"])["age"].tolist() == [40, 50]


def test_refuses_nan_in_produced_weight_column(tmp_path: Path) -> None:
    tables = _fixture_tables()
    tables["househol"][0]["GROSS4"] = ""
    stage = _write_fixture(tmp_path, tables)

    with pytest.raises(ValueError, match="produced NaN"):
        build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_input_artifact_pins_bind_spi_donor_and_ods() -> None:
    tool = _load_tool()
    spec = load_country_spec("uk")
    assert spec.sources is not None
    stage_map = spec.sources.stage_map()
    stages = [stage_map[name] for name in tool._uk_spine_stage_names(spec)]

    pins = tool._input_artifact_pins(stages)

    assert set(pins) == {
        "aps_person_tab",
        "etb_household_tab",
        "lcfs_household_tab",
        "lcfs_person_tab",
        "nts_household_tab",
        "nts_individual_tab",
        "nts_trip_tab",
        "nts_stage_tab",
        "nts_ticket_tab",
        "nts_vehicle_tab",
        "published_fact_surface",
        "qrf_donor",
        "was_person_tab",
        "was_qrf_donor",
    }
    # Every private input, the three NTS tabs included since the SN 5340
    # 19th-edition extract was pinned (#930), carries a real size and digest.
    for pin in pins.values():
        assert len(str(pin["sha256"])) == 64
        assert str(pin["sha256"]) != "0" * 64
        assert str(pin["filename"])
        assert int(pin["size_bytes"]) > 0
    assert pins["nts_trip_tab"]["filename"] == "trip_eul_2002-2024.tab"
    declared = {
        str(artifact["role"]): str(artifact["sha256"])
        for stage_name in (
            "was_wealth",
            "was_lisa",
            "nts_bus_travel",
            "lcfs_consumption",
            "etb_vat",
            "etb_services",
            "aps_occupation",
            "hmrc_spi_income_spine",
            "hmrc_cgt_gains_spine",
        )
        for artifact in stage_map[stage_name].artifacts
        if "table" not in artifact
        and "resource" not in artifact
        and "sha256" in artifact
    }
    assert {role: pin["sha256"] for role, pin in pins.items()} == declared


def test_e8_manifest_seeds_all_reach_the_build_sidecar_harvester() -> None:
    tool = _load_tool()
    spec = load_country_spec("uk")
    assert spec.sources is not None
    stages = spec.sources.stage_map()

    declared = tool._declared_seeds(
        [stages[name] for name in tool._uk_spine_stage_names(spec)]
    )

    assert declared["frs_spine"] == {"uc_is_in_startup_period": 0}
    assert declared["cgt_incidence_clone"] == {"cgt_prior_amount": 0}
    assert declared["nts_bus_travel"] == {"local_bus_use_band": 0}
    assert declared["was_lisa"] == {"has_lifetime_isa": 0, "lifetime_isa_balance": 0}
    assert declared["lcfs_consumption"] == {
        "has_fuel_consumption": 0,
        "lcfs_consumption": 0,
        "gas_disconnection": 0,
        # The prepayment-meter flag (microcosm#1110).
        "uses_energy_prepayment_meter": 0,
        # The TV licence gate, whose forest the seed fits (microcosm#2040).
        "pays_tv_licence_fee": 0,
    }
    # The TV licence draw, under the salt its uniforms are keyed with
    # (microcosm#2040).
    assert declared["tv_licence_holding"] == {"lcfs_tv_licence": 0}
    assert declared["uc_capital_coherence"] == {"frs_benunit_capital": 0}
    assert declared["uc_deduction_attributes"] == {
        "uc_deduction_random_draw": 0,
        "uc_deduction_type_random_draw": 0,
    }
    # The support splits' and the receipts walk's tie-breaks, under their
    # salts (microcosm#931).
    assert declared["cgt_support_split"] == {"cgt_support_split:wealth_tie": 0}
    assert declared["high_value_home_support"] == {
        "high_value_home_support:value_tie": 0,
        # The copies' own areas on the area draw's stream, and Northern
        # Ireland's copies' BRMAs under its benefit-unit salt (microcosm#931).
        "uk-spine-atomic-area-v1": 0,
        "brma": 0,
    }
    assert declared["property_components"] == {"allocate_property_rental_income:tie": 0}
    assert declared["spi_income_band_donors"] == {"spi_income_band_donor_draw": 3}
    assert declared["hmrc_spi_income_spine"]["spi_income_band_donor_leaf_draw"] == 44
    assert declared["hmrc_cgt_gains_spine"] == {"within_band_draws": 552}
    # The residential flag is carried as weight by cgt_residential_split
    # (microcosm#1063), which seeds nothing; only the BADR draw remains.
    assert "cgt_residential_split" not in declared
    assert declared["hmrc_cgt_asset_type_spine"] == {
        "assign_badr_qualifying_gains": 555,
    }
    # The #970 incidence anchor is deterministic and consumes no seed.
    assert "cgt_incidence_anchor" not in declared
    assert declared["salary_sacrifice"] == {
        "salary_sacrifice": 42,
        "salary_sacrifice_conversion": 2024,
        # The bonus route's conversion (microcosm#1340).
        "pension_contributions_via_bonus_sacrifice": 2024,
    }
    assert declared["student_loans"] == {
        "student_loan_plan_5": 42,
        "student_loan_plan_2": 42,
    }
    # microcosm#1490: the employment shell's keyed draws under its stage name,
    # the APS draw under the column it writes.
    assert declared["spi_employment_shell"] == {"spi_employment_shell": 0}
    assert declared["aps_occupation"] == {"soc2020_sub_major_group": 0}


def test_spine_sidecar_collects_stage_evidence_by_duck_type() -> None:
    class _EvidenceResult:
        def __init__(self, payload: dict[str, object]) -> None:
            self.payload = payload

        def evidence(self) -> dict[str, object]:
            return self.payload

    class _CheckpointStage:
        def __init__(self, payload: dict[str, object]) -> None:
            self.payload = payload

        def checkpoint_metadata(self) -> dict[str, object]:
            return {"evidence": self.payload}

    e8_payloads = {
        "cgt_support_split": {"stage": "cgt_support_split", "rows": 2},
        "cgt_incidence_clone": {"stage": "cgt_incidence_clone", "rows": 1},
        "salary_sacrifice": {"stage": "salary_sacrifice", "rows": 3},
        "student_loans": {"stage": "student_loans", "rows": 4},
        "age_tail": {"stage": "age_tail", "rows": 5},
    }
    spi_payloads = {
        "frs_hmrc_spine_leaves": {
            "stage": "frs_hmrc_spine_leaves",
            "source_signal_rows": {"employment_income": 2},
        },
        "spi_support_channel": {
            "stage": "spi_support_channel",
            "spi_households": 7,
        },
        "hmrc_spi_income_spine": {
            "stage": "hmrc_spi_income_spine",
            "targets": {"count": 8},
        },
    }
    new_payload = {"stage": "future_stage", "rows": 9}
    implementations = {
        "frs_spine": SimpleNamespace(),
        "frs_hmrc_spine_leaves": _CheckpointStage(
            spi_payloads["frs_hmrc_spine_leaves"]
        ),
        "spi_support_channel": _CheckpointStage(spi_payloads["spi_support_channel"]),
        "hmrc_spi_income_spine": _CheckpointStage(
            spi_payloads["hmrc_spi_income_spine"]
        ),
        "cgt_support_split": _CheckpointStage(e8_payloads["cgt_support_split"]),
        "cgt_incidence_clone": _CheckpointStage(e8_payloads["cgt_incidence_clone"]),
        "salary_sacrifice": _CheckpointStage(e8_payloads["salary_sacrifice"]),
        "student_loans": SimpleNamespace(
            last_result=_EvidenceResult(e8_payloads["student_loans"])
        ),
        "age_tail": SimpleNamespace(last_result=e8_payloads["age_tail"]),
        "future_stage": _CheckpointStage(new_payload),
    }

    evidence = _stored_stage_evidence(
        stage_names=(
            "frs_spine",
            "frs_hmrc_spine_leaves",
            "spi_support_channel",
            "hmrc_spi_income_spine",
            "cgt_support_split",
            "cgt_incidence_clone",
            "salary_sacrifice",
            "student_loans",
            "age_tail",
            "future_stage",
        ),
        implementations=implementations,
    )

    assert evidence == {
        **spi_payloads,
        **e8_payloads,
        "future_stage": new_payload,
    }
    assert list(evidence) == [
        "frs_hmrc_spine_leaves",
        "spi_support_channel",
        "hmrc_spi_income_spine",
        "cgt_support_split",
        "cgt_incidence_clone",
        "salary_sacrifice",
        "student_loans",
        "age_tail",
        "future_stage",
    ]
    assert "frs_spine" not in evidence


def test_the_sidecar_reports_no_share_of_the_root_area_carriers() -> None:
    """The root's area-conditioning carriers stay out of every stage record's
    nonzero shares in the sidecar, whichever route built the records, and the
    graph route's projection asks no artifact for them (microcosm#931)."""

    from microcosm.build.plan import StageRecord

    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_benunit_id": [1, 2],
                "person_household_id": [1, 2],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2]}),
        household=pd.DataFrame(
            {
                "household_id": [1, 2],
                "region": ["LONDON", "WALES"],
                FRS_IMD_DECILE_COLUMN: [0, 4],
                FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN: [False, True],
            }
        ),
        time_period="2024",
        household_weights=np.asarray([1.0, 2.0]),
    )
    produced = ("household_id", "region", *FRS_AREA_CONDITIONING_COLUMNS)
    # A record whose shares name the carriers, as a plan-built one does.
    record = StageRecord(
        stage="frs_spine",
        produced=produced,
        donor_survey=None,
        nonzero_share={
            "household_id": 1.0,
            "region": 1.0,
            FRS_IMD_DECILE_COLUMN: 0.5,
            FRS_COUNCIL_TAX_BAND_OBSERVED_COLUMN: 0.5,
        },
    )

    sidecar = spine_build._build_sidecar(
        frame=frame,
        stages=[],
        records=[record],
        artifact_pins={},
        resource_pins={},
        input_artifact_pins={},
        hmrc_replay={},
        stochastic_contract_sha256="0" * 64,
        frs_vintage="synthetic",
        sampling=None,
    )

    (written,) = sidecar["stage_records"]
    assert written["nonzero_share"] == {"household_id": 1.0, "region": 1.0}
    assert written["produced"] == list(produced)

    # The graph route: the root's node exposes the region's artifact alone.
    manifest = SimpleNamespace(
        nodes={
            "frs_spine": SimpleNamespace(artifacts={("household", "region"): "k"}),
            "create_uk_frs": SimpleNamespace(wall_time=1.5),
        }
    )
    store = SimpleNamespace(load_column=lambda key: pd.Series(["LONDON", "WALES"]))
    stage = SimpleNamespace(
        stage="frs_spine", outputs=produced, rewrites=(), survey="Synthetic FRS"
    )
    (projected,) = spine_build._graph_stage_records(
        manifest=manifest, store=store, stages=[stage], frame=frame
    )
    assert projected.nonzero_share == {"household_id": 1.0, "region": 1.0}
    assert projected.produced == produced


def test_the_sidecar_reports_no_share_of_the_council_tax_carriers() -> None:
    """Each bill's provenance from frs_council_tax and the paid bill
    council_tax_localise keeps stay out of every stage record's nonzero
    shares in the sidecar, as the root's area carriers do, whichever route
    built the records, and the graph route asks no artifact for them
    (microcosm#931). The localised bill's share stays."""

    from microcosm.build.plan import StageRecord
    from microcosm.build.uk_runtime.frs_council_tax import (
        FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN,
        FRS_COUNCIL_TAX_OUTPUT_COLUMNS,
    )
    from microcosm.build.uk_runtime.spine_council_tax import (
        COUNCIL_TAX_FRS_BILL_COLUMN,
        UK_COUNCIL_TAX_LOCALISE_OUTPUT_COLUMNS,
        UK_COUNCIL_TAX_LOCALISE_REWRITES,
    )

    carriers = {FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN, COUNCIL_TAX_FRS_BILL_COLUMN}
    assert carriers <= spine_build._UNREPORTED_SHARE_COLUMNS
    assert set(FRS_AREA_CONDITIONING_COLUMNS) <= spine_build._UNREPORTED_SHARE_COLUMNS
    frame = uk_national_frame(
        person=pd.DataFrame(
            {
                "person_id": [1, 2],
                "person_benunit_id": [1, 2],
                "person_household_id": [1, 2],
                "council_tax_benefit_reported": [0.0, 120.0],
            }
        ),
        benunit=pd.DataFrame({"benunit_id": [1, 2]}),
        household=pd.DataFrame(
            {
                "household_id": [1, 2],
                "region": ["LONDON", "WALES"],
                "council_tax": [1_500.0, 1_000.0],
                "council_tax_rebate": [0.0, 120.0],
                FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN: pd.Series(
                    ["observed_gross", "missing"], dtype=pd.StringDtype("python")
                ),
                COUNCIL_TAX_FRS_BILL_COLUMN: [1_400.0, 900.0],
            }
        ),
        time_period="2024",
        household_weights=np.asarray([1.0, 2.0]),
    )
    stage_five = StageRecord(
        stage="frs_council_tax",
        produced=FRS_COUNCIL_TAX_OUTPUT_COLUMNS,
        donor_survey=None,
        nonzero_share={"council_tax": 1.0, FRS_COUNCIL_TAX_BILL_PROVENANCE_COLUMN: 1.0},
    )
    localisation = StageRecord(
        stage="council_tax_localise",
        produced=(
            *UK_COUNCIL_TAX_LOCALISE_OUTPUT_COLUMNS,
            *UK_COUNCIL_TAX_LOCALISE_REWRITES,
        ),
        donor_survey=None,
        nonzero_share={
            COUNCIL_TAX_FRS_BILL_COLUMN: 1.0,
            "council_tax": 1.0,
            "council_tax_rebate": 0.5,
            "council_tax_benefit_reported": 0.5,
        },
    )

    sidecar = spine_build._build_sidecar(
        frame=frame,
        stages=[],
        records=[stage_five, localisation],
        artifact_pins={},
        resource_pins={},
        input_artifact_pins={},
        hmrc_replay={},
        stochastic_contract_sha256="0" * 64,
        frs_vintage="synthetic",
        sampling=None,
    )

    written_five, written_localisation = sidecar["stage_records"]
    assert written_five["nonzero_share"] == {"council_tax": 1.0}
    assert written_localisation["nonzero_share"] == {
        "council_tax": 1.0,
        "council_tax_rebate": 0.5,
        "council_tax_benefit_reported": 0.5,
    }

    # The graph route: frs_council_tax's node exposes the bill's artifact alone.
    manifest = SimpleNamespace(
        nodes={
            "frs_council_tax": SimpleNamespace(
                artifacts={("household", "council_tax"): "k"}, wall_time=0.5
            ),
        }
    )
    store = SimpleNamespace(load_column=lambda key: pd.Series([1_500.0, 0.0]))
    stage = SimpleNamespace(
        stage="frs_council_tax",
        outputs=FRS_COUNCIL_TAX_OUTPUT_COLUMNS,
        rewrites=(),
        survey="Synthetic FRS",
    )
    (projected,) = spine_build._graph_stage_records(
        manifest=manifest, store=store, stages=[stage], frame=frame
    )
    assert projected.nonzero_share == {"council_tax": 0.5}
    assert projected.produced == FRS_COUNCIL_TAX_OUTPUT_COLUMNS


def test_collect_fit_weight_records_is_duck_typed_and_fail_visible():
    class _Record:
        def __init__(self, fit_name, weight_kind):
            self.fit_name = fit_name
            self.weight_kind = weight_kind

    class _Broken:
        @property
        def fit_weight_records(self):
            raise RuntimeError("records unreadable")

    implementations = {
        "frs_spine": SimpleNamespace(),
        "was_wealth": SimpleNamespace(
            fit_weight_records=(_Record("uk_was_2018_20_wealth:savings", "design"),)
        ),
        "etb_vat": SimpleNamespace(fit_weight_records=()),
        "lcfs_consumption": _Broken(),
    }
    records = _stored_fit_weight_records(
        stage_names=("frs_spine", "was_wealth", "etb_vat", "lcfs_consumption"),
        implementations=implementations,
    )
    # Stages without the hook contribute nothing; a fitting stage with no or
    # unreadable records persists an empty list, so the release-cut weights
    # audit fails visibly instead of the gap vanishing from the sidecar.
    assert records == {
        "was_wealth": [
            {"fit_name": "uk_was_2018_20_wealth:savings", "weight_kind": "design"}
        ],
        "etb_vat": [],
        "lcfs_consumption": [],
    }
    assert "frs_spine" not in records


@pytest.mark.parametrize("late_error", [False, True])
def test_spine_completion_waits_for_attempt_record(
    tmp_path, monkeypatch, fake_telemetry_emitters, late_error
):
    tool = _load_tool()
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    if late_error:

        def fail_record(**kwargs):
            raise OSError("attempt record unavailable")

        monkeypatch.setattr(tool, "_record_attempt", fail_record)
    status = tool.main(
        [
            "--frs-raw-dir",
            str(raw_dir),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--spi-tab",
            str(spi_tab),
            "--hmrc-ods",
            str(hmrc_ods),
            "--no-staging",
        ]
    )
    assert status == (1 if late_error else 0)
    emitter = fake_telemetry_emitters[-1]
    events = [event for event in emitter.events if event["event_type"] == "run"]
    assert [event["status"] for event in events] == [
        "failed" if late_error else "completed"
    ]
    assert not emitter.available


def test_spine_interrupt_fails_emitter_and_preserves_exception(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    tool = _load_tool()
    interrupt = KeyboardInterrupt("operator stopped build")

    def interrupt_preflight(*args, **kwargs):
        raise interrupt

    monkeypatch.setattr(tool, "preflight_digest", interrupt_preflight)
    with pytest.raises(KeyboardInterrupt) as caught:
        tool.main(
            [
                "--frs-raw-dir",
                str(tmp_path),
                "--spine-h5",
                str(tmp_path / "spine.h5"),
                "--spi-tab",
                str(tmp_path / "put2324uk.tab"),
                "--hmrc-ods",
                str(tmp_path / "Collated_Tables_3_1_to_3_11_2324.ods"),
                "--no-staging",
            ]
        )
    assert caught.value is interrupt
    emitter = fake_telemetry_emitters[-1]
    events = [event for event in emitter.events if event["event_type"] == "run"]
    assert [event["status"] for event in events] == ["failed"]
    assert not emitter.available


def _smoke_spine_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *staging: str
) -> tuple[object, list[str], Path]:
    """The household build over the synthetic inputs, its arguments for the
    full-fixture smoke spine, and the H5 it writes."""

    pytest.importorskip("tables")
    pytest.importorskip("h5py")
    raw_dir = tmp_path / "raw"
    stage = _write_fixture(raw_dir)
    output = tmp_path / "smoke.h5"
    tool = _load_tool()
    monkeypatch.setattr(
        tool, "load_country_spec", lambda country: _synthetic_spec(stage)
    )
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    _stub_policy_readers(monkeypatch)
    spi_tab, hmrc_ods = _patch_spi_spine_driver_runtime(tool, monkeypatch, tmp_path)
    argv = [
        "--frs-raw-dir",
        str(raw_dir),
        "--spine-h5",
        str(output),
        "--spi-tab",
        str(spi_tab),
        "--hmrc-ods",
        str(hmrc_ods),
        "--smoke",
        *staging,
    ]
    return tool, argv, output


def _run_smoke_spine_with_telemetry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *staging: str
) -> Path:
    """Run the full-fixture smoke spine with the in-memory emitter; return
    its H5."""

    tool, argv, output = _smoke_spine_command(tmp_path, monkeypatch, *staging)
    assert tool.main(argv) == 0
    return output


def test_each_household_step_s_end_carries_its_memory_and_cpu_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_telemetry_emitters
) -> None:
    """The household build sends a resource plan with its survey years and
    copies, turns the process-tree recorder on, and every step it starts
    ends with that step's own figures; the figures file beside its
    checkpoints and its record keep them (tracker task 3.2 · 2)."""

    output = _run_smoke_spine_with_telemetry(
        tmp_path,
        monkeypatch,
        "--staging-local-only",
        "--staging-dir",
        str(tmp_path / "staging"),
    )

    [emitter] = fake_telemetry_emitters
    assert emitter.start_options["pipeline"] == "uk-frs-spine"
    assert emitter.start_options["run_kind"] == "smoke"
    assert emitter.start_options["record_stage_resources"] is True
    plan = emitter.start_options["resource_plan"]
    assert plan["household_recipe"] == {"survey_years": 1, "household_copies": 1}
    assert "sample" not in plan
    pairs = [
        (event["stage_id"], event["status"])
        for event in emitter.events
        if event["event_type"] == "stage"
    ]
    configured = pairs.index(("configuration", "completed"))
    assert pairs[configured + 1] == ("input_verification", "started")
    assert steps_without_figures(emitter.events) == []
    ends = started_step_ends(emitter.events)
    [capture_end] = [
        details for stage_id, details in ends if stage_id == "graph_evidence_capture"
    ]
    # A fresh checkpoint store: every node computed.
    assert capture_end["nodes_reused"] == 0

    ended = emitter.completed_stage_resource_use()
    assert [entry["stage_id"] for entry in ended] == [
        stage_id for stage_id, _details in ends
    ]
    [figures_file] = (
        tmp_path / f".{output.stem}.checkpoints" / "stage-resource-use"
    ).iterdir()
    h5py = pytest.importorskip("h5py")
    with h5py.File(output, mode="r") as file:
        build_id = str(file.attrs["populace_smoke_build_id"])
    assert figures_file.name == f"{build_id}.json"
    assert json.loads(figures_file.read_text()) == ended

    sidecar = json.loads(output.with_suffix(".build.json").read_text())
    assert sidecar["resource_plan"] == plan
    block = sidecar["stage_resource_use"]
    assert block["memory_measure"] == "footprint"
    # Written again once the staging bundle completed: every step had ended.
    assert block["stages"] == ended
    assert block["run_tree_peak_footprint_bytes"] >= max(
        entry["tree_peak_footprint_bytes"] for entry in ended
    )


def test_a_resumed_household_build_reports_the_nodes_it_reused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_telemetry_emitters
) -> None:
    """An interrupted build's successor loads the nodes it stored: the cost
    model leaves out a run that reports any, so the count must be the graph
    manifest's. Each attempt keeps its own figures file."""

    tool, argv, output = _smoke_spine_command(tmp_path, monkeypatch, "--no-staging")
    monkeypatch.delenv("POPULACE_LOGBOOK_PREV_ROW_DIGEST", raising=False)
    # Build IDs name the second an attempt started in.
    new_build_id = tool._new_build_id
    attempts = iter(range(2))
    monkeypatch.setattr(
        tool,
        "_new_build_id",
        lambda timestamp: new_build_id(timestamp + timedelta(minutes=next(attempts))),
    )
    progress_observer = tool._graph_progress_observer

    def interrupted_observer(emitter, *, total):
        report = progress_observer(emitter, total=total)
        seen = []

        def observe(node_id, population):
            report(node_id, population)
            seen.append(node_id)
            if len(seen) == 8:
                raise KeyboardInterrupt("synthetic interrupt")

        return observe

    with monkeypatch.context() as interrupted:
        interrupted.setattr(tool, "_graph_progress_observer", interrupted_observer)
        with pytest.raises(KeyboardInterrupt):
            tool.main(argv)
    [row] = load_spool_rows(tmp_path / "logbook-spool")

    assert tool.main([*argv, "--logbook-prev-row-digest", row.row_digest]) == 0

    checkpoints = tmp_path / f".{output.stem}.checkpoints"
    nodes = json.loads((checkpoints / "spine.graph.json").read_text())["nodes"]
    receipts = list(nodes.values() if isinstance(nodes, dict) else nodes)
    reused = sum(bool(receipt["hit"]) for receipt in receipts)
    assert 0 < reused < len(receipts)
    first, second = fake_telemetry_emitters
    [capture_end] = [
        details
        for stage_id, details in started_step_ends(second.events)
        if stage_id == "graph_evidence_capture"
    ]
    assert capture_end["nodes_reused"] == reused
    kept = [
        json.loads(figures.read_text())
        for figures in sorted((checkpoints / "stage-resource-use").iterdir())
    ]
    assert kept == [
        first.completed_stage_resource_use(),
        second.completed_stage_resource_use(),
    ]


def test_a_household_build_that_fails_without_an_emitter_keeps_its_figures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_telemetry_emitters
) -> None:
    """The whole command, with no emitter to send to."""
    from test_support.microcosm_build.telemetry import configure_fake_emitter

    configure_fake_emitter(monkeypatch, modules=())
    tool, argv, output = _smoke_spine_command(tmp_path, monkeypatch, "--no-staging")

    def run_out_of_memory(*positional, **options):
        raise MemoryError("synthetic")

    monkeypatch.setattr(tool, "prepare_uk_spine_execution", run_out_of_memory)

    assert tool.main(argv) == 1

    [emitter] = fake_telemetry_emitters
    assert not emitter.available
    [figures] = (
        tmp_path / f".{output.stem}.checkpoints" / "stage-resource-use"
    ).iterdir()
    entries = json.loads(figures.read_text())
    assert entries == emitter.completed_stage_resource_use()
    assert (entries[-1]["stage_id"], entries[-1]["status"]) == (
        "input_verification",
        "failed",
    )


def test_a_household_record_written_once_holds_the_steps_ended_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_telemetry_emitters
) -> None:
    output = _run_smoke_spine_with_telemetry(tmp_path, monkeypatch, "--no-staging")

    [emitter] = fake_telemetry_emitters
    sidecar = json.loads(output.with_suffix(".build.json").read_text())
    recorded = [entry["stage_id"] for entry in sidecar["stage_resource_use"]["stages"]]
    ended = [entry["stage_id"] for entry in emitter.completed_stage_resource_use()]
    # sidecar_creation was open while the record was written.
    assert ended[-1] == "sidecar_creation"
    assert recorded == ended[:-1]


def test_a_refused_memory_budget_stops_the_household_build_before_any_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_telemetry_emitters
) -> None:
    tool = _load_tool()
    monkeypatch.setenv("MICROCOSM_MEMORY_BUDGET", "lots")

    with pytest.raises(SystemExit) as refused:
        tool.main(
            [
                "--frs-raw-dir",
                str(tmp_path),
                "--spine-h5",
                str(tmp_path / "spine.h5"),
                "--spi-tab",
                str(tmp_path / "put2324uk.tab"),
                "--hmrc-ods",
                str(tmp_path / "hmrc.ods"),
                "--no-staging",
            ]
        )

    assert "MICROCOSM_MEMORY_BUDGET" in str(refused.value)
    assert fake_telemetry_emitters == []


def test_a_household_build_on_a_sample_records_it_in_its_plan(tmp_path: Path) -> None:
    tool = _load_tool()
    args = tool._parse_args(
        [
            "--frs-raw-dir",
            str(tmp_path),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--spi-tab",
            str(tmp_path / "put2324uk.tab"),
            "--hmrc-ods",
            str(tmp_path / "hmrc.ods"),
            "--sample-fraction",
            "0.1",
            "--n-clones",
            "3",
        ]
    )

    plan = tool._household_resource_plan(args)

    assert plan["sample"] == {"fraction": 0.1, "households": None}
    assert plan["household_recipe"] == {"survey_years": 1, "household_copies": 3}
    assert plan["memory_budget"]["source"] in {"MICROCOSM_MEMORY_BUDGET", "default"}


def _unavailable_recording_emitter(tmp_path: Path):
    """An adapter whose emitter could not be used, recording each step into a
    figures file, as a build with no collector to send to."""

    from microcosm.build.stage_resource_use import (
        StageResourceFile,
        StageResourceRecorder,
    )
    from microcosm.build.telemetry_emitter import LocalTelemetryEmitter, TelemetryRun

    recorder = StageResourceRecorder(run_id="uk-frs-spine-attempt")
    emitter = LocalTelemetryEmitter(
        run=TelemetryRun("uk-frs-spine-attempt", "GB", "uk-frs-spine"),
        client=None,
        stage_resources=recorder,
    )
    figures = StageResourceFile(tmp_path / "stage-resource-use" / "attempt.json")
    recorder.add_stage_end_listener(figures.add)
    return emitter, figures


def test_a_failed_household_step_reaches_the_figures_file_without_an_emitter(
    tmp_path: Path,
) -> None:
    tool = _load_tool()
    emitter, figures = _unavailable_recording_emitter(tmp_path)
    emitter.transition_stage("hmrc_spi_income_spine", status="started")

    tool._close_failed_telemetry(None, emitter, MemoryError("out of memory"))

    assert [(entry["stage_id"], entry["status"]) for entry in figures.entries()] == [
        ("hmrc_spi_income_spine", "failed")
    ]


def test_a_refused_household_step_reaches_the_figures_file_without_an_emitter(
    tmp_path: Path,
) -> None:
    from microcosm.build.gate_battery import GateBatteryBlockedError

    tool = _load_tool()
    emitter, figures = _unavailable_recording_emitter(tmp_path)
    emitter.transition_stage("validation", status="started")
    refusal = GateBatteryBlockedError(
        "spine",
        ["[spine_gate] refused"],
        tmp_path / "absent-report.json",
        blocking_gate_ids=["spine_gate"],
    )

    tool._close_failed_telemetry(None, emitter, refusal)

    assert [(entry["stage_id"], entry["status"]) for entry in figures.entries()] == [
        ("validation", "completed")
    ]


class TestScottishWaterAndSewerage:
    """The charge a Scottish household pays, at the shapes the 2024-25 tab presents.

    CWATAMT/CSEWAMT survive as headers in this vintage but carry no data; the
    gross successors CWATAMT1/CSEWAMT1 carry the charge, less the household's
    status discount, and the Water Charges Reduction Scheme tops a council tax
    reduction recipient's discount up to 35% of the gross charges
    (uk-data#499, microcosm#1095).
    """

    @staticmethod
    def _frame(**columns: object) -> pd.DataFrame:
        cells = {
            "CSEWAMT": "",
            "CWATAMTD": 0.0,
            "CWATAMT1": 0.0,
            "CSEWAMT1": 0.0,
            "CTDISC": 2,
            "CT25D50D": "",
            "CTREB": 2,
            **columns,
        }
        frame = pd.DataFrame({name: [value] for name, value in cells.items()})
        frame.columns = [column.lower() for column in frame.columns]
        return frame

    def test_undiscounted_household_pays_the_gross_charges(self) -> None:
        # CWATAMTD sits below the gross water cell even without a discount, so
        # it is not read where the gross cell exists.
        frame = self._frame(CWATAMTD=3.0, CWATAMT1=4.0, CSEWAMT1=5.0)
        assert scottish_water_and_sewerage_weekly(frame).iloc[0] == pytest.approx(9.0)

    @pytest.mark.parametrize(("code", "discount"), [(1, 0.25), (2, 0.5)])
    def test_status_discount_applies_to_both_charges(self, code, discount) -> None:
        frame = self._frame(CWATAMT1=4.0, CSEWAMT1=5.0, CTDISC=1, CT25D50D=code)
        assert scottish_water_and_sewerage_weekly(frame).iloc[0] == pytest.approx(
            9.0 * (1 - discount)
        )

    def test_discount_code_without_a_status_discount_is_ignored(self) -> None:
        frame = self._frame(CWATAMT1=4.0, CSEWAMT1=5.0, CTDISC=2, CT25D50D=1)
        assert scottish_water_and_sewerage_weekly(frame).iloc[0] == pytest.approx(9.0)

    @pytest.mark.parametrize(
        ("ctdisc", "code", "paid_share"),
        [
            # No discount: the scheme's full 35% reduction.
            (2, "", SCOTTISH_WATER_CHARGES_REDUCTION_RECIPIENT_SHARE),
            # The single-person 25% is topped up to 35%, not stacked under it.
            (1, 1, SCOTTISH_WATER_CHARGES_REDUCTION_RECIPIENT_SHARE),
            # A 50% discount already exceeds the scheme's maximum.
            (1, 2, 0.5),
        ],
    )
    def test_reduction_recipient_pays_the_larger_of_discount_and_scheme(
        self, ctdisc, code, paid_share
    ) -> None:
        frame = self._frame(
            CWATAMT1=4.0, CSEWAMT1=5.0, CTDISC=ctdisc, CT25D50D=code, CTREB=1
        )
        assert scottish_water_and_sewerage_weekly(frame).iloc[0] == pytest.approx(
            9.0 * paid_share
        )

    def test_recorded_water_without_a_gross_bill_cell_is_paid_as_recorded(
        self,
    ) -> None:
        # 22 Scottish households carry a recorded CWATAMTD with CWATAMT1 == 0;
        # their CSEWAMT1 is zero too.
        frame = self._frame(CWATAMTD=3.0, CTDISC=1, CT25D50D=1, CTREB=1)
        assert scottish_water_and_sewerage_weekly(frame).iloc[0] == pytest.approx(3.0)

    def test_sewerage_without_a_gross_water_bill_is_refused(self) -> None:
        # The domain claim in the docstring — that a household with no gross
        # water bill also carries no gross sewerage — is what makes CWATAMTD
        # the whole charge there. A vintage refresh that breaks it must refuse
        # at build time rather than mix the two bases.
        frame = self._frame(CWATAMTD=3.0, CSEWAMT1=5.0)
        with pytest.raises(ValueError, match="cannot be assembled on one basis"):
            scottish_water_and_sewerage_weekly(frame)

    def test_the_older_vintages_pay_their_final_charges_without_a_gross_water_bill(
        self,
    ) -> None:
        # FRS 2022-23 and 2023-24 leave a few households with gross sewerage
        # and no gross water bill, and still carry the final charges after
        # discount, which those households pay (microcosm#1765, María's
        # ruling of 1 December 2026).
        from microcosm.build.uk_runtime.frs_spine import (
            FRS_SCOTTISH_WATER_FINAL_CHARGE_VINTAGES,
        )

        frame = self._frame(CWATAMTD=3.0, CSEWAMT1=5.0, CWATAMT=2.0, CSEWAMT=4.0)
        assert scottish_water_and_sewerage_weekly(
            frame, final_charge_where_unbilled=True
        ).iloc[0] == pytest.approx(6.0)
        # The anchor's rule still refuses them, and so does the older rule
        # where the final charges are empty too.
        with pytest.raises(ValueError, match="cannot be assembled on one basis"):
            scottish_water_and_sewerage_weekly(frame)
        with pytest.raises(ValueError, match="cannot be assembled on one basis"):
            scottish_water_and_sewerage_weekly(
                self._frame(CWATAMTD=3.0, CSEWAMT1=5.0),
                final_charge_where_unbilled=True,
            )
        assert FRS_SCOTTISH_WATER_FINAL_CHARGE_VINTAGES == frozenset(
            {"2022_23", "2023_24"}
        )

    def test_household_without_council_tax_cells_is_zero(self) -> None:
        # 21 Scottish households carry no council-tax cells at all.
        frame = self._frame(CWATAMTD="", CWATAMT1="", CSEWAMT1="", CTDISC="", CTREB="")
        assert scottish_water_and_sewerage_weekly(frame).iloc[0] == pytest.approx(0.0)

    def test_missing_raw_cells_refuse(self) -> None:
        frame = self._frame(CWATAMT1=4.0, CSEWAMT1=5.0).drop(columns="ctdisc")
        with pytest.raises(KeyError, match="ctdisc"):
            scottish_water_and_sewerage_weekly(frame)

    def test_retired_cells_cannot_reintroduce_the_incumbent_zeroing(self) -> None:
        # The incumbent adds CSEWAMT before filling, so an all-blank CSEWAMT
        # propagates NaN and zeroes every Scottish household. The successor
        # cells must decide the answer on their own.
        blank = self._frame(CWATAMT1=4.0, CSEWAMT1=5.0)
        absent = blank.drop(columns="csewamt")
        result = scottish_water_and_sewerage_weekly(blank).iloc[0]
        assert result == pytest.approx(
            scottish_water_and_sewerage_weekly(absent).iloc[0]
        )
        assert result > 0


class TestAccessFundAnnual:
    """The access-fund award: ACCSSAMT annualised, with the calendar-month repair.

    An access-fund award is paid per academic year or term; a calendar-month
    award that annualises to more than twice every award the tab records as
    annual is read as the annual award (microcosm#1095, from the review of
    #1100).
    """

    @staticmethod
    def _frame(rows: list[tuple[float, float]]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=["accssamt", "accsspd"])

    def test_awards_are_annualised_as_the_frs_weeklyised_them(self) -> None:
        frame = self._frame([(10.0, 52.0), (5.0, 5.0), (0.0, float("nan"))])
        assert access_fund_annual(frame).tolist() == pytest.approx(
            [10.0 * WEEKS_IN_YEAR, 5.0 * WEEKS_IN_YEAR, 0.0]
        )

    def test_monthly_award_above_every_annual_award_is_read_as_annual(self) -> None:
        # 100 a week from a calendar-month code is about 433 a month; annualised
        # it is far above the largest annual-coded award, so it is that award.
        frame = self._frame([(20.0, 52.0), (100.0, 5.0)])
        result = access_fund_annual(frame)
        assert result.iloc[0] == pytest.approx(20.0 * WEEKS_IN_YEAR)
        assert result.iloc[1] == pytest.approx(100.0 * 52 / 12)

    def test_a_monthly_award_within_twice_the_largest_annual_stays(self) -> None:
        # Annualised, 30 a week is 1.5 times the largest annual-coded award:
        # large for a monthly payment, but plausible, so it stays as reported.
        frame = self._frame([(20.0, 52.0), (30.0, 5.0)])
        assert access_fund_annual(frame).iloc[1] == pytest.approx(30.0 * WEEKS_IN_YEAR)

    def test_monthly_awards_without_an_annual_award_refuse(self) -> None:
        # The threshold is twice the tab's largest annual-coded award, so a
        # tab with calendar-month awards and none coded annual cannot set it
        # (microcosm#1095 review round 1): refuse rather than repair nothing.
        frame = self._frame([(100.0, 5.0), (3.0, 5.0)])
        with pytest.raises(ValueError, match="no annual-coded award"):
            access_fund_annual(frame)

    def test_awards_with_neither_code_need_no_threshold(self) -> None:
        frame = self._frame([(10.0, 1.0), (5.0, float("nan"))])
        evidence: dict[str, object] = {}
        assert access_fund_annual(frame, evidence=evidence).tolist() == pytest.approx(
            [10.0 * WEEKS_IN_YEAR, 5.0 * WEEKS_IN_YEAR]
        )
        assert evidence["repair_threshold_annual"] is None
        assert evidence["repaired_awards"] == 0

    def test_the_repair_is_recorded_as_evidence(self) -> None:
        frame = self._frame([(20.0, 52.0), (100.0, 5.0), (30.0, 5.0), (0.0, 5.0)])
        evidence: dict[str, object] = {}
        access_fund_annual(frame, evidence=evidence)
        assert evidence == {
            "paid_awards": 3,
            "annual_coded_awards": 1,
            "calendar_month_awards": 2,
            "repair_multiple": 2.0,
            "repair_threshold_annual": pytest.approx(2 * 20.0 * WEEKS_IN_YEAR),
            "repaired_awards": 1,
        }

    def test_no_paid_award_records_an_empty_repair(self) -> None:
        evidence: dict[str, object] = {}
        access_fund_annual(self._frame([(0.0, float("nan"))]), evidence=evidence)
        assert evidence["paid_awards"] == 0
        assert evidence["repair_threshold_annual"] is None

    def test_an_award_without_a_period_code_stays_as_weeklyised(self) -> None:
        # The 2024-25 tab carries a few awards with no period code; the FRS
        # has weeklyised them already, and only a calendar-month code can be
        # repaired.
        frame = self._frame([(20.0, 52.0), (100.0, float("nan"))])
        assert access_fund_annual(frame).iloc[1] == pytest.approx(100.0 * WEEKS_IN_YEAR)

    def test_a_tab_without_the_period_column_refuses(self) -> None:
        frame = pd.DataFrame({"accssamt": [10.0]})
        with pytest.raises(KeyError, match="ACCSSPD"):
            access_fund_annual(frame)


def _uc_row(
    sernum: int, ucstart: str, uclcw: object = "", uccareel: object = ""
) -> dict[str, object]:
    return {
        "SERNUM": sernum,
        "BENUNIT": 1,
        "PERSON": 1,
        "BENEFIT": 95,
        "VAR2": 0,
        "BENAMT": 1.0,
        "UCSTART": ucstart,
        "UCLCW": uclcw,
        "UCCAREEL": uccareel,
    }


def _self_employed_job(
    sernum: int, *, years: object, business: bool
) -> dict[str, object]:
    return {
        "SERNUM": sernum,
        "BENUNIT": 1,
        "PERSON": 1,
        "DEDUC1": 0.0,
        "SPNAMT": 0.0,
        "SALSAC": "2",
        "ETYPE": 2 if business else 4,
        "JOBTYPE": 1,
        "SEEND": "",
        "SEJBLONG": years,
        "JOBBUS": 2 if business else 1,
    }


def _start_up_flags(tmp_path: Path, tables) -> dict[int, bool]:
    stage = _write_fixture(tmp_path, tables)
    person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")
    assert person["uc_is_in_startup_period"].dtype == bool
    return person.set_index("person_id")["uc_is_in_startup_period"].to_dict()


class TestUCStartUpPeriod:
    """The UC start-up period from claim and trade start dates (uk-data#527)."""

    def test_completed_months_counts_whole_calendar_months(self) -> None:
        later = pd.Series(pd.to_datetime(["2025-03-15", "2025-03-14", "2025-03-31"]))
        earlier = pd.Series(pd.to_datetime(["2024-03-15", "2024-03-15", "2025-02-28"]))

        assert completed_months(later, earlier).tolist() == [12.0, 11.0, 1.0]
        missing = pd.Series(pd.to_datetime([None, None, None]))
        assert np.isnan(completed_months(later, missing)).all()

    def test_claim_start_reads_month_day_year_and_refuses_other_spellings(
        self,
    ) -> None:
        parsed = parse_frs_uc_claim_start(pd.Series(["03/31/2024", " ", None]))

        assert parsed.iloc[0] == pd.Timestamp("2024-03-31")
        assert parsed.iloc[1:].isna().all()
        with pytest.raises(ValueError, match="not month/day/year"):
            parse_frs_uc_claim_start(pd.Series(["2024-03-31"]))

    def test_a_new_engagement_in_a_year_round_trade_does_not_date_it(self) -> None:
        years = uc_trade_years(
            np.array([0.0, 0.0, 0.0, 3.0]),
            describes_business=np.array([False, True, False, False]),
            self_employed_all_year=np.array([True, True, False, True]),
        )

        assert np.isnan(years[0])
        assert years[1:].tolist() == [0.0, 0.0, 3.0]

    def test_a_recent_claim_or_a_new_business_starts_the_period(
        self, tmp_path: Path
    ) -> None:
        tables = _fixture_tables()
        # Household 1: a claim three months before interview; its adult is
        # self-employed through SEINCAM2, its child is not.
        tables["benefits"].append(_uc_row(1, "07/15/2024"))
        # Household 2: a claim two years old, but a business started this year.
        tables["benefits"].append(_uc_row(2, "09/15/2022"))
        tables["job"].append(_self_employed_job(2, years=0, business=True))

        flags = _start_up_flags(tmp_path, tables)

        assert flags == {1001: True, 1002: False, 2001: True}

    @pytest.mark.parametrize(("business", "expected"), [(True, True), (False, False)])
    def test_a_year_round_traders_new_self_employed_job_is_not_a_new_trade(
        self, tmp_path: Path, business: bool, expected: bool
    ) -> None:
        tables = _fixture_tables()
        adult_2 = next(row for row in tables["adult"] if row["SERNUM"] == 2)
        adult_2.update({"EMPSTATI": 3, "SAMESIT": 2})
        tables["benefits"].append(_uc_row(2, "09/15/2022"))
        tables["job"].append(_self_employed_job(2, years=0, business=business))

        assert _start_up_flags(tmp_path, tables)[2001] is expected

    @pytest.mark.parametrize(
        ("linked_start", "expected"), [("07/15/2024", True), ("09/15/2022", False)]
    )
    def test_an_unlinked_claim_is_drawn_at_the_linked_share(
        self, tmp_path: Path, linked_start: str, expected: bool
    ) -> None:
        # The one linked self-employed claim sets the share to 1 or 0, so the
        # unlinked unit's draw is certain either way.
        tables = _fixture_tables()
        tables["benefits"].append(_uc_row(1, linked_start))
        tables["benefits"].append(_uc_row(2, ""))

        assert _start_up_flags(tmp_path, tables)[2001] is expected

    def test_without_the_raw_date_columns_the_spine_refuses(
        self, tmp_path: Path
    ) -> None:
        tables = _fixture_tables()
        for row in tables["job"]:
            del row["SEJBLONG"]
        stage = _write_fixture(tmp_path, tables)

        with pytest.raises(KeyError, match="job.sejblong"):
            build_uk_frs_spine_frame(tmp_path, stage=stage)


def test_a_self_employment_loss_goes_to_trading_loss(tmp_path: Path) -> None:
    # uk-data#528, pe-uk#2085: SEINCAM2 carries a loss as a negative amount;
    # the engine takes profits in self_employment_income, never below zero,
    # and the year's loss in trading_loss as a positive amount.
    tables = _fixture_tables()
    adult_2 = next(row for row in tables["adult"] if row["SERNUM"] == 2)
    adult_2["SEINCAM2"] = -4.0
    stage = _write_fixture(tmp_path, tables)
    person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")
    by_id = person.set_index("person_id")

    assert by_id.loc[2001, "self_employment_income"] == 0.0
    assert by_id.loc[2001, "trading_loss"] == pytest.approx(4 * WEEKS_IN_YEAR)
    assert by_id.loc[1001, "self_employment_income"] == pytest.approx(3 * WEEKS_IN_YEAR)
    assert by_id.loc[1001, "trading_loss"] == 0.0
    # Never both, and never negative.
    assert not (
        (person["self_employment_income"] > 0) & (person["trading_loss"] > 0)
    ).any()
    assert (person["trading_loss"] >= 0).all()


def _gainful_flags(tmp_path: Path, tables) -> dict[int, bool]:
    stage = _write_fixture(tmp_path, tables)
    person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")
    assert person["uc_is_in_gainful_self_employment"].dtype == bool
    return person.set_index("person_id")["uc_is_in_gainful_self_employment"].to_dict()


class TestUCLimitedCapabilityCarrier:
    """DWP's admin-linked LCW status on a linked UC claim (microcosm#1095, Y1)."""

    @staticmethod
    def _benefits(rows) -> pd.DataFrame:
        return pd.DataFrame(
            rows, columns=["benunit_id", "person_id", "benefit", "uclcw"]
        )

    def test_the_uc_rows_person_carries_the_claims_status(self) -> None:
        benefits = self._benefits(
            [
                (101, 1001, 95, 2.0),  # LCFWRA Group, on the claimant
                (201, 2002, 95, 0.0),  # None, on the partner's row
                (301, 3001, 95, np.nan),  # no linked record
                (401, 4001, 96, np.nan),  # PIP daily living, not UC
                (501, 5001, 95, 1.0),  # LCFW Group
            ]
        )
        person = pd.DataFrame({"person_id": [1001, 1002, 2001, 2002, 3001, 4001, 5001]})

        assert frs_uc_lcw_status(benefits, person).tolist() == [
            "LCWRA",
            "NOT_LINKED",
            "NOT_LINKED",
            "NONE",
            "NOT_LINKED",
            "NOT_LINKED",
            "LCW",
        ]

    def test_the_carrier_refuses_what_it_cannot_read(self) -> None:
        person = pd.DataFrame({"person_id": [1001, 1002]})
        with pytest.raises(KeyError, match="uclcw"):
            frs_uc_lcw_status(
                pd.DataFrame(
                    {"benunit_id": [101], "person_id": [1001], "benefit": [95]}
                ),
                person,
            )
        with pytest.raises(ValueError, match="two FRS UC rows"):
            frs_uc_lcw_status(
                self._benefits([(101, 1001, 95, 2.0), (101, 1002, 95, 2.0)]), person
            )
        with pytest.raises(ValueError, match="outside the data dictionary"):
            frs_uc_lcw_status(self._benefits([(101, 1001, 95, 3.0)]), person)
        with pytest.raises(ValueError, match="does not hold"):
            frs_uc_lcw_status(self._benefits([(101, 9999, 95, 2.0)]), person)

    def test_the_spine_stores_the_carrier_from_the_raw_tab(
        self, tmp_path: Path
    ) -> None:
        tables = _fixture_tables()
        tables["benefits"].append(_uc_row(1, "07/15/2024", 2))
        tables["benefits"].append(_uc_row(2, "", ""))
        stage = _write_fixture(tmp_path, tables)
        person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")

        status = person.set_index("person_id")[FRS_UC_LCW_STATUS_COLUMN].to_dict()
        assert status[1001] == "LCWRA"
        assert status[2001] == "NOT_LINKED"
        assert {value for key, value in status.items() if key not in (1001,)} == {
            "NOT_LINKED"
        }


class TestUCClaimRecencyCarrier:
    """How recent a linked UC claim is, for the new-claimant draw (microcosm#1095)."""

    @staticmethod
    def _tables(rows):
        benefits = pd.DataFrame(
            rows, columns=["benunit_id", "household_id", "benefit", "ucstart_raw"]
        )
        household = pd.DataFrame(
            {"intdate": [float(_FIXTURE_INTERVIEW_SAS_DATE)] * 4},
            index=pd.Index([1, 2, 3, 4], name="household_id"),
        )
        benunit = pd.DataFrame({"benunit_id": [101, 201, 301, 401, 402]})
        return benefits, benunit, household

    def test_each_linked_claim_carries_its_months_and_every_other_unit_none(
        self,
    ) -> None:
        benefits, benunit, household = self._tables(
            [
                (101, 1, 95, "07/15/2024"),  # three months before the interview
                (201, 2, 95, "09/15/2022"),  # 25 months
                (301, 3, 95, " "),  # no linked record
                (401, 4, 96, "01/15/2020"),  # PIP daily living, not UC
            ]
        )

        assert frs_uc_claim_months(benefits, benunit, household).tolist() == [
            3.0,
            25.0,
            FRS_UC_CLAIM_MONTHS_NOT_LINKED,
            FRS_UC_CLAIM_MONTHS_NOT_LINKED,
            FRS_UC_CLAIM_MONTHS_NOT_LINKED,
        ]

    def test_the_carrier_refuses_what_it_cannot_read(self) -> None:
        benefits, benunit, household = self._tables([(101, 1, 95, "07/15/2024")])
        with pytest.raises(KeyError, match="ucstart"):
            frs_uc_claim_months(
                benefits.drop(columns=["ucstart_raw"]), benunit, household
            )
        twice, _, _ = self._tables(
            [(101, 1, 95, "07/15/2024"), (101, 1, 95, "07/15/2024")]
        )
        with pytest.raises(ValueError, match="two FRS UC rows"):
            frs_uc_claim_months(twice, benunit, household)
        later, _, _ = self._tables([(101, 1, 95, "11/15/2024")])
        with pytest.raises(ValueError, match="after the interview"):
            frs_uc_claim_months(later, benunit, household)
        stray, _, _ = self._tables([(999, 1, 95, "07/15/2024")])
        with pytest.raises(ValueError, match="does not hold"):
            frs_uc_claim_months(stray, benunit, household)

    def test_the_spine_stores_the_carrier_from_the_raw_tab(
        self, tmp_path: Path
    ) -> None:
        tables = _fixture_tables()
        tables["benefits"].append(_uc_row(1, "07/15/2024", 2))
        tables["benefits"].append(_uc_row(2, "", ""))
        stage = _write_fixture(tmp_path, tables)
        benunit = build_uk_frs_spine_frame(tmp_path, stage=stage).table("benunit")

        months = benunit.set_index("benunit_id")[FRS_UC_CLAIM_MONTHS_COLUMN]
        assert months.dtype == np.float64
        assert months.to_dict() == {101: 3.0, 201: FRS_UC_CLAIM_MONTHS_NOT_LINKED}


class TestUCCarerElementCarrier:
    """DWP's admin-linked UC carer element on a linked claim (microcosm#1095, A3 (f))."""

    @staticmethod
    def _benefits(rows) -> pd.DataFrame:
        return pd.DataFrame(
            rows,
            columns=["benunit_id", "person_id", "benefit", "uccareel", "ucstart_raw"],
        )

    def test_the_uc_rows_person_carries_the_claims_carer_element(self) -> None:
        benefits = self._benefits(
            [
                (101, 1001, 95, 1.0, "07/15/2024"),  # a carer element, claimant
                (201, 2002, 95, 0.0, "01/15/2022"),  # none, on the partner's row
                (301, 3001, 95, np.nan, ""),  # no linked record
                (401, 4001, 96, np.nan, ""),  # PIP daily living, not UC
                (501, 5001, 95, 1.0, ""),  # a value on a claim with no start
            ]
        )
        person = pd.DataFrame({"person_id": [1001, 1002, 2001, 2002, 3001, 4001, 5001]})

        assert frs_uc_carer_element(benefits, person).tolist() == [
            "CARER",
            "NOT_LINKED",
            "NOT_LINKED",
            "NONE",
            "NOT_LINKED",
            "NOT_LINKED",
            "NOT_LINKED",
        ]

    def test_the_carrier_refuses_what_it_cannot_read(self) -> None:
        person = pd.DataFrame({"person_id": [1001, 1002]})
        with pytest.raises(KeyError, match="uccareel"):
            frs_uc_carer_element(
                pd.DataFrame(
                    {"benunit_id": [101], "person_id": [1001], "benefit": [95]}
                ),
                person,
            )
        with pytest.raises(KeyError, match="benefits.ucstart"):
            frs_uc_carer_element(
                pd.DataFrame(
                    {
                        "benunit_id": [101],
                        "person_id": [1001],
                        "benefit": [95],
                        "uccareel": [1.0],
                    }
                ),
                person,
            )
        linked = "07/15/2024"
        with pytest.raises(ValueError, match="two FRS UC rows; UCCAREEL"):
            frs_uc_carer_element(
                self._benefits(
                    [(101, 1001, 95, 1.0, linked), (101, 1002, 95, 1.0, linked)]
                ),
                person,
            )
        with pytest.raises(ValueError, match="outside the 0 and 1"):
            frs_uc_carer_element(self._benefits([(101, 1001, 95, 2.0, linked)]), person)
        with pytest.raises(ValueError, match="does not hold"):
            frs_uc_carer_element(self._benefits([(101, 9999, 95, 1.0, linked)]), person)

    def test_the_spine_stores_the_carrier_from_the_raw_tab(
        self, tmp_path: Path
    ) -> None:
        tables = _fixture_tables()
        tables["benefits"].append(_uc_row(1, "07/15/2024", 2, 1))
        tables["benefits"].append(_uc_row(2, "", "", ""))
        stage = _write_fixture(tmp_path, tables)
        person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")

        status = person.set_index("person_id")[FRS_UC_CARER_ELEMENT_COLUMN].to_dict()
        assert status[1001] == "CARER"
        assert {value for key, value in status.items() if key != 1001} == {"NOT_LINKED"}


class TestUCHousingElementCarrier:
    """DWP's housing costs element on a linked claim's statement (B1 of microcosm#1710)."""

    @staticmethod
    def _benefits(rows) -> pd.DataFrame:
        return pd.DataFrame(
            rows,
            columns=["benunit_id", "person_id", "benefit", "uchousel", "ucstart_raw"],
        )

    def test_the_uc_rows_person_carries_whether_the_statement_holds_it(self) -> None:
        benefits = self._benefits(
            [
                (101, 1001, 95, 85.5, "07/15/2024"),  # an element in the statement
                (201, 2002, 95, 0.0, "01/15/2022"),  # none, on the partner's row
                (301, 3001, 95, np.nan, ""),  # no linked record
                (401, 4001, 96, 10.0, "07/15/2024"),  # PIP daily living, not UC
                (501, 5001, 95, 50.0, ""),  # an amount on a claim with no start
                (601, 6001, 95, np.nan, "07/15/2024"),  # a linked claim, no amount
            ]
        )
        person = pd.DataFrame(
            {"person_id": [1001, 1002, 2001, 2002, 3001, 4001, 5001, 6001]}
        )

        assert frs_uc_housing_element_status(benefits, person).tolist() == [
            "PAID",
            "NOT_LINKED",
            "NOT_LINKED",
            "NONE",
            "NOT_LINKED",
            "NOT_LINKED",
            "NOT_LINKED",
            "NOT_LINKED",
        ]

    def test_the_carrier_refuses_what_it_cannot_read(self) -> None:
        person = pd.DataFrame({"person_id": [1001, 1002]})
        with pytest.raises(KeyError, match="uchousel"):
            frs_uc_housing_element_status(
                pd.DataFrame(
                    {
                        "benunit_id": [101],
                        "person_id": [1001],
                        "benefit": [95],
                        "ucstart_raw": ["07/15/2024"],
                    }
                ),
                person,
            )
        with pytest.raises(KeyError, match="benefits.ucstart"):
            frs_uc_housing_element_status(
                pd.DataFrame(
                    {
                        "benunit_id": [101],
                        "person_id": [1001],
                        "benefit": [95],
                        "uchousel": [1.0],
                    }
                ),
                person,
            )
        linked = "07/15/2024"
        with pytest.raises(ValueError, match="negative UCHOUSEL"):
            frs_uc_housing_element_status(
                self._benefits([(101, 1001, 95, -1.0, linked)]), person
            )
        with pytest.raises(ValueError, match="two FRS UC rows"):
            frs_uc_housing_element_status(
                self._benefits(
                    [(101, 1001, 95, 1.0, linked), (101, 1002, 95, 1.0, linked)]
                ),
                person,
            )
        with pytest.raises(ValueError, match="does not hold"):
            frs_uc_housing_element_status(
                self._benefits([(101, 9999, 95, 1.0, linked)]), person
            )

    def test_the_spine_stores_the_carrier_from_the_raw_tab(
        self, tmp_path: Path
    ) -> None:
        tables = _fixture_tables()
        tables["benefits"].append({**_uc_row(1, "07/15/2024", 2), "UCHOUSEL": 75.0})
        tables["benefits"].append({**_uc_row(2, "07/15/2024"), "UCHOUSEL": 0.0})
        stage = _write_fixture(tmp_path, tables)
        person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")

        status = person.set_index("person_id")[FRS_UC_HOUSING_ELEMENT_COLUMN].to_dict()
        assert status[1001] == "PAID"
        assert status[2001] == "NONE"
        assert {value for key, value in status.items() if key not in (1001, 2001)} == {
            "NOT_LINKED"
        }


class TestDWPCarerCareHours:
    """B3 (microcosm#1095; María's ruling of 2026-11-11): DWP's UC carer element
    on a linked claim puts a carer at the 35-hour line where the survey has none."""

    @staticmethod
    def _people(rows) -> pd.DataFrame:
        people = pd.DataFrame(
            rows,
            columns=[
                "person_id",
                "person_benunit_id",
                "person_household_id",
                "is_claimant_or_partner",
                "care_hours",
                "carers_allowance_reported",
                FRS_UC_CARER_ELEMENT_COLUMN,
            ],
        )
        # The claim's limited capability status sits on the UC row's person,
        # as frs_uc_lcw_status writes it: NONE on a linked claim here.
        linked = people[FRS_UC_CARER_ELEMENT_COLUMN].isin(["CARER", "NONE"])
        people[FRS_UC_LCW_STATUS_COLUMN] = np.where(linked, "NONE", "NOT_LINKED")
        return people

    @staticmethod
    def _joint_claim(
        claimant_hours: float,
        partner_hours: float,
        *,
        status: str = "NONE",
        claimant_pip: float = 0.0,
        partner_pip: float = 0.0,
    ) -> pd.DataFrame:
        """A joint claim: the UC row's person 1001 with the carer element, partner 1002."""

        return pd.DataFrame(
            {
                "person_id": [1001, 1002],
                "person_benunit_id": [11, 11],
                "person_household_id": [1, 1],
                "is_claimant_or_partner": [True, True],
                "care_hours": [claimant_hours, partner_hours],
                "carers_allowance_reported": [0.0, 0.0],
                FRS_UC_CARER_ELEMENT_COLUMN: ["CARER", "NOT_LINKED"],
                FRS_UC_LCW_STATUS_COLUMN: [status, "NOT_LINKED"],
                "pip_dl_reported": [claimant_pip, partner_pip],
            }
        )

    def test_the_partner_who_reports_more_care_takes_the_line(self) -> None:
        """Vahid's review of microcosm#1583, Should 2: not always the UC row's person."""

        hours, evidence = frs_dwp_carer_care_hours(self._joint_claim(0.0, 20.0))

        assert hours.tolist() == [0.0, 35.0]
        assert evidence["raised_the_partner_of_the_uc_rows_person"]["people"] == "<3"

    def test_a_tie_raises_the_uc_rows_person(self) -> None:
        hours, _ = frs_dwp_carer_care_hours(self._joint_claim(5.0, 5.0))

        assert hours.tolist() == [35.0, 5.0]

    def test_an_lcwra_claim_passes_over_the_claimant_the_proxy_flags(self) -> None:
        """Vahid's case: the UC row's person gets PIP daily living, the partner cares.

        On a claim DWP records with LCWRA and the carer element, the carer
        isn't the claimant who holds LCWRA (UC Regs 2013 reg. 29(4)), so the
        claimant Y1's proxy flags is passed over even with more care hours.
        """

        flagged = 72.65 * 52
        hours, evidence = frs_dwp_carer_care_hours(
            self._joint_claim(20.0, 0.0, status="LCWRA", claimant_pip=flagged)
        )

        assert hours.tolist() == [20.0, 35.0]
        assert evidence["lcwra_claims_the_proxy_moved"]["people"] == "<3"
        assert evidence["lcwra_claims"]["people"] == "<3"

    def test_an_lcwra_claim_the_proxy_flags_whole_keeps_the_hours_rule(self) -> None:
        both = 72.65 * 52
        hours, evidence = frs_dwp_carer_care_hours(
            self._joint_claim(
                0.0, 20.0, status="LCWRA", claimant_pip=both, partner_pip=both
            )
        )

        assert hours.tolist() == [0.0, 35.0]
        assert evidence["lcwra_claims_the_proxy_flags_every_claimant"]["people"] == "<3"

    def test_the_lcwra_proxy_follows_the_engines_formula(self) -> None:
        """is_disabled_for_benefits, unless one's own ESA award lacks the support component."""

        people = pd.DataFrame(
            {
                "pip_dl_reported": [100.0, 0.0, 0.0, 0.0],
                "esa_income_reported": [0.0, 100.0, 100.0, 0.0],
                "esa_includes_support_component": [True, True, False, True],
            }
        )

        assert frs_lcwra_proxy(people).tolist() == [True, True, False, False]

    def test_the_spines_strict_proxy_refuses_a_missing_column(self) -> None:
        """A partial frame reads missing columns as no benefit; the spine's call refuses."""

        from microcosm.build.uk_runtime.frs_disability import (
            UK_DISABILITY_FLAG_REPORTED_COLUMNS,
        )

        full = pd.DataFrame(
            {column: [0.0, 100.0] for column in UK_DISABILITY_FLAG_REPORTED_COLUMNS}
        )
        full["esa_includes_support_component"] = [True, True]
        assert frs_lcwra_proxy(full, strict=True).tolist() == [False, True]

        renamed = full.drop(columns=[UK_DISABILITY_FLAG_REPORTED_COLUMNS[0]])
        assert frs_lcwra_proxy(renamed).tolist() == [False, True]
        with pytest.raises(ValueError, match="LCWRA proxy needs"):
            frs_lcwra_proxy(renamed, strict=True)
        without_support = full.drop(columns=["esa_includes_support_component"])
        with pytest.raises(ValueError, match="esa_includes_support_component"):
            frs_lcwra_proxy(without_support, strict=True)

    def test_a_claim_without_lcwra_ignores_the_proxy(self) -> None:
        flagged = 72.65 * 52
        hours, evidence = frs_dwp_carer_care_hours(
            self._joint_claim(20.0, 0.0, status="LCW", claimant_pip=flagged)
        )

        assert hours.tolist() == [35.0, 0.0]
        assert evidence["lcwra_claims"]["people"] == 0

    def test_a_dwp_carer_claim_with_no_carer_at_the_line_takes_35_hours(self) -> None:
        rows = []
        for household in range(1, 4):
            # No care recorded, and care below the line: raised to 35.
            rows.append(
                (
                    household * 1000 + 1,
                    household * 10 + 1,
                    household,
                    True,
                    0.0,
                    0.0,
                    "CARER",
                )
            )
            rows.append(
                (
                    household * 1000 + 2,
                    household * 10 + 1,
                    household,
                    True,
                    0.0,
                    0.0,
                    "NOT_LINKED",
                )
            )
        for household in range(4, 7):
            rows.append(
                (
                    household * 1000 + 1,
                    household * 10 + 1,
                    household,
                    True,
                    20.0,
                    0.0,
                    "CARER",
                )
            )
        # A partner already at the line, or Carer's Allowance reported: kept.
        rows.append((7001, 71, 7, True, 0.0, 0.0, "CARER"))
        rows.append((7002, 71, 7, True, 50.0, 0.0, "NOT_LINKED"))
        rows.append((8001, 81, 8, True, 0.0, 4258.8, "CARER"))
        # No carer element, or no linked record: the survey's answers stand.
        rows.append((9001, 91, 9, True, 0.0, 0.0, "NONE"))
        rows.append((10001, 101, 10, True, 10.0, 0.0, "NOT_LINKED"))
        people = self._people(rows)

        hours, evidence = frs_dwp_carer_care_hours(people)

        by_id = dict(zip(people["person_id"], hours, strict=True))
        assert [by_id[h * 1000 + 1] for h in range(1, 7)] == [35.0] * 6
        assert [by_id[h * 1000 + 2] for h in range(1, 4)] == [0.0] * 3
        assert by_id[7001] == 0.0 and by_id[7002] == 50.0
        assert by_id[8001] == 0.0 and by_id[9001] == 0.0 and by_id[10001] == 10.0
        assert evidence["raised"]["support"] == "3-9"
        assert evidence["raised_from_no_care"]["support"] == "3-9"
        assert evidence["raised_from_below_the_line"]["support"] == "3-9"
        assert evidence["hours"] == 35.0
        # The input frame is left as it was.
        assert people.loc[people["person_id"] == 1001, "care_hours"].item() == 0.0

    def test_the_spine_raises_a_dwp_carers_hours(self, tmp_path: Path) -> None:
        tables = _fixture_tables()
        tables["benefits"].append(_uc_row(1, "07/15/2024", 0, 1))
        stage = _write_fixture(tmp_path, tables)
        person = build_uk_frs_spine_frame(tmp_path, stage=stage).table("person")

        hours = person.set_index("person_id")["care_hours"]
        assert hours[1001] >= 35.0


class TestUCGainfulSelfEmployment:
    """UC gainful self-employment from the main job and earnings (uk-data#525)."""

    @staticmethod
    def _oracle(main_job: bool, profit: float, pay: float) -> bool:
        # Written out per person, independently of the vectorised rule.
        if main_job:
            return True
        return profit > 0 and profit > pay

    @pytest.mark.parametrize("main_job", [True, False])
    @pytest.mark.parametrize(
        ("profit", "pay"),
        [(0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (2.0, 1.0), (1.0, 2.0)],
    )
    def test_the_rule_matches_its_truth_table(
        self, main_job: bool, profit: float, pay: float
    ) -> None:
        flag = uc_gainful_self_employment([main_job], [profit], [pay])

        assert flag.tolist() == [self._oracle(main_job, profit, pay)]

    def test_a_side_trade_counts_only_when_it_out_earns_pay(self) -> None:
        # ADM H4034 example 1: fewer self-employed hours but more profit.
        # ADM H4035 example 2: the job earns more. A self-employed main job
        # is gainful at a loss, which reaches this build floored at zero.
        flags = uc_gainful_self_employment(
            [False, False, False, True, True],
            [140 * 52, 40 * 52, 10_000.0, 0.0, 0.0],
            [80 * 52, 49.6 * 52, 10_000.0, 0.0, 50_000.0],
        )

        assert flags.tolist() == [True, False, False, True, True]

    def test_the_spine_sets_it_from_the_main_job_and_a_side_trade(
        self, tmp_path: Path
    ) -> None:
        tables = _fixture_tables()
        # Both fixture adults are neither employed nor self-employed (EMPSTATI
        # 5), with SEINCAM2 3 below INEARNS 10.
        assert _gainful_flags(tmp_path / "base", tables) == {
            1001: False,
            1002: False,
            2001: False,
        }
        adult_1 = next(row for row in tables["adult"] if row["SERNUM"] == 1)
        adult_2 = next(row for row in tables["adult"] if row["SERNUM"] == 2)
        # Household 1: an employee whose side trade earns more than the job.
        adult_1.update({"EMPSTATI": 1, "SEINCAM2": 20.0})
        # Household 2: a self-employed main job at no profit.
        adult_2.update({"EMPSTATI": 3, "SEINCAM2": 0.0})

        assert _gainful_flags(tmp_path / "changed", tables) == {
            1001: True,
            1002: False,
            2001: True,
        }


def test_in_kind_benefits_map_from_the_raw_person_tapes(tmp_path: Path) -> None:
    """The four in-kind benefit columns, ported at #686.

    They were absent from the spine while the incumbent mapped them straight
    off the person tapes, so the parity screen reported them as columns the
    candidate did not produce. Each is a plain weeklyised amount.
    """

    stage = _write_fixture(tmp_path)

    frame = build_uk_frs_spine_frame(tmp_path, stage=stage)
    person = frame.table("person").set_index("person_id")

    children = person.loc[person["age"] < 16]
    assert len(children) == 1
    child = children.iloc[0]
    assert child["free_school_meals"] == pytest.approx(3.0 * WEEKS_IN_YEAR)
    assert child["free_school_fruit_veg"] == pytest.approx(1.0 * WEEKS_IN_YEAR)
    assert child["free_school_breakfasts"] == pytest.approx(2.0 * WEEKS_IN_YEAR)
    assert child["healthy_start_vouchers"] == pytest.approx(4.0 * WEEKS_IN_YEAR)

    # heartval is on the adult tape as well; the school columns are child-only
    # and must read as zero for adults rather than propagating NaN.
    adults = person.loc[person["age"] > 16]
    assert (adults["healthy_start_vouchers"] > 0).all()
    for column in (
        "free_school_meals",
        "free_school_fruit_veg",
        "free_school_breakfasts",
    ):
        assert (adults[column] == 0).all()
        assert person[column].notna().all()


def test_boundary_evidence_asks_only_the_stages_that_have_run() -> None:
    """The first licensed battery run failed at the assembled boundary because
    the evidence provider consulted all 27 implementations, and an un-run
    stage's checkpoint hook (correctly) refuses. Each boundary must offer only
    its executed prefix — an un-run stage being consulted is the regression.
    """

    class _RefusesUntilRun:
        def __init__(self) -> None:
            self.ran = False

        def checkpoint_metadata(self) -> dict[str, object]:
            if not self.ran:
                raise RuntimeError(
                    "checkpoint metadata requires a completed stage run."
                )
            return {"evidence": {"stage": "late_stage", "ok": True}}

    late = _RefusesUntilRun()
    implementations = {"early_stage": SimpleNamespace(), "late_stage": late}

    # The assembled-boundary call: only the executed prefix is offered, so the
    # un-run late stage is never consulted and nothing raises.
    assembled = _stored_stage_evidence(
        stage_names=("early_stage",), implementations=implementations
    )
    assert assembled == {}

    late.ran = True
    transferred = _stored_stage_evidence(
        stage_names=("early_stage", "late_stage"), implementations=implementations
    )
    assert transferred == {"late_stage": {"stage": "late_stage", "ok": True}}


def test_care_hours_map_the_hourtot_band_codes_and_refuse_unknown_codes() -> None:
    from microcosm.build.uk_runtime.frs_spine import (
        FRS_CARE_HOURS_BY_BAND,
        frs_care_hours,
    )

    person = pd.DataFrame(
        {"hourtot": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, "", np.nan, "x"]}
    )
    hours = frs_care_hours(person)
    assert hours.tolist() == [0, 0, 5, 10, 20, 35, 50, 100, 0, 20, 35, 0, 0, 0]
    assert hours.dtype == "float64"
    # Only the 35-hour codes reach the Carer's Allowance line the engine tests.
    assert [code for code, value in FRS_CARE_HOURS_BY_BAND.items() if value >= 35] == [
        5,
        6,
        7,
        10,
    ]
    assert frs_care_hours(pd.DataFrame({"age": [1, 2]})).tolist() == [0.0, 0.0]
    with pytest.raises(ValueError, match="unknown band code"):
        frs_care_hours(pd.DataFrame({"hourtot": [11]}))
    with pytest.raises(ValueError, match="must be integral"):
        frs_care_hours(pd.DataFrame({"hourtot": [2.5]}))


def test_collect_fit_weight_records_sees_through_the_run_proxies():
    """A staged run wraps every stage in ObservedTransform, and the graph
    driver in a source transform that proxies attribute reads; the collector
    must find the hook through both, or every telemetry-enabled spine loses
    its weights-audit evidence (as every one since 2026-09-01 did)."""

    from microcosm.build.observation import ObservedTransform

    record = SimpleNamespace(
        fit_name="uk_was_2018_20_wealth:savings", weight_kind="design"
    )

    class _Fit:
        fit_weight_records = (record,)

        def __call__(self, frame):
            return frame

    class _GraphLike:
        """The graph source transform after run_with_sources: the hook
        copied into its own __dict__, reads proxied to the inner stage."""

        def __init__(self, inner):
            self.transform = inner
            self.fit_weight_records = inner.fit_weight_records

        def run_with_sources(self, frame, sources):
            return frame

        def __getattr__(self, name):
            return getattr(self.__dict__["transform"], name)

    def observed(transform, stage_id):
        return ObservedTransform(
            transform, stage_id=stage_id, produced_column_count=1, observer=None
        )

    implementations = {
        "frs_spine": observed(lambda frame: frame, "frs_spine"),
        "was_wealth": observed(_Fit(), "was_wealth"),
        "etb_vat": observed(_GraphLike(_Fit()), "etb_vat"),
    }
    records = _stored_fit_weight_records(
        stage_names=("frs_spine", "was_wealth", "etb_vat"),
        implementations=implementations,
    )
    expected = [{"fit_name": "uk_was_2018_20_wealth:savings", "weight_kind": "design"}]
    assert records == {"was_wealth": expected, "etb_vat": expected}
    assert "frs_spine" not in records


def test_a_spine_build_that_must_send_telemetry_stops_before_any_input_without_an_emitter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MICROCOSM_TELEMETRY_REQUIRED=1 and no emitter: the spine build stops first.

    It starts its emitter right after reading its arguments, so with the real
    adapter (not the shared fixture's in-memory one) it stops before it
    resolves its Logbook predecessor, reads an input or writes anything.
    """
    from microcosm.build import telemetry_emitter
    from microcosm.build.uk_runtime import spine_build
    from test_support.microcosm_build.telemetry import ADAPTER_START

    monkeypatch.setattr(
        telemetry_emitter.LocalTelemetryEmitter, "start", classmethod(ADAPTER_START)
    )
    monkeypatch.setenv("MICROCOSM_TELEMETRY_REQUIRED", "1")
    monkeypatch.setenv(
        "MICROCOSM_EMITTER_COMMAND", str(tmp_path / "missing" / "microcosm-emitter")
    )

    def went_on(*args, **kwargs):
        pytest.fail("the build went on without the emitter it must use")

    # The build's first step after starting its emitter.
    monkeypatch.setattr(spine_build, "resolve_predecessor", went_on)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    with pytest.raises(telemetry_emitter.TelemetryRequiredError) as raised:
        spine_build.main(
            [
                "--frs-raw-dir",
                str(raw_dir),
                "--spine-h5",
                str(tmp_path / "out" / "spine.h5"),
                "--spi-tab",
                str(tmp_path / "put2324uk.tab"),
                "--hmrc-ods",
                str(tmp_path / "Collated_Tables_3_1_to_3_11_2324.ods"),
                "--no-staging",
            ]
        )

    assert raised.value.reason == "command_not_found"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["raw"]


#: The geography stages whose seeds the driver records (microcosm#931).
_GEOGRAPHY_STAGES = (
    "atomic_area_assign",
    "local_authority",
    "rfdr",
    "area_brma",
    "spi_copy_areas",
    "private_rent",
)


def test_the_geography_stages_declare_their_seeds_to_the_sidecar() -> None:
    """The area draw and the private rents declare seed 0 on their own
    streams, recorded under each stream; the SPI copies' areas record the
    area draw's seed on its stream and the BRMA's under its benefit-unit salt;
    and the BRMA records its seed through its output, as frs_brma's did
    (C-43, microcosm#931). The local authority and the fuel-relief flag draw
    nothing, so record none."""

    tool = _load_tool()
    stages = load_country_spec("uk").sources.stage_map()
    assert "frs_brma" not in stages
    assert tool._declared_seeds([stages[name] for name in _GEOGRAPHY_STAGES]) == {
        "atomic_area_assign": {"uk-spine-atomic-area-v1": 0},
        "area_brma": {"brma": 0},
        "spi_copy_areas": {"uk-spine-atomic-area-v1": 0, "brma": 0},
        "private_rent": {"uk-spine-private-rent-v1": 0},
    }


def _support_arguments(**paths: Path | None) -> SimpleNamespace:
    """The support flags as the parser leaves them, without a fixture."""

    return SimpleNamespace(
        synthetic_fixture_dir=None,
        atomic_support_ew=paths.get("ew"),
        atomic_support_scotland=paths.get("scotland"),
        atomic_support_ni=paths.get("ni"),
    )


def test_the_area_draw_requires_every_conditioned_support() -> None:
    """Where atomic_area_assign is scheduled, every --atomic-support-* flag is
    required, and the refusal names the missing flags only; a roster without
    the area draw, or a synthetic fixture with its own toy supports, reads
    none (microcosm#931)."""

    tool = _load_tool()
    roster = ("frs_spine", "geographic_identity", "atomic_area_assign")
    with pytest.raises(ValueError) as refused:
        tool._registered_atomic_supports(_support_arguments(), roster)
    assert str(refused.value) == (
        "atomic_area_assign draws every geographic clone's area on the "
        "conditioned atomic-area supports, so it requires --atomic-support-ew, "
        "--atomic-support-scotland, --atomic-support-ni (microcosm#931)."
    )
    assert (
        tool._registered_atomic_supports(_support_arguments(), ("frs_spine",)) is None
    )
    synthetic = _support_arguments()
    synthetic.synthetic_fixture_dir = Path("fixture")
    assert tool._registered_atomic_supports(synthetic, roster) is None


def test_a_support_off_the_register_is_refused_by_its_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each support is held to the conditioned register before any stage runs
    (C-22, microcosm#931): files whose SHA-256 and size are the register's are
    read, and one byte more, or a path that is not a file, is refused by the
    flag and the system it names, never a digest, a size or a path. The
    toy supports stand in for the register's."""

    from test_support.microcosm_build.uk_conditioned_support_fixtures import (
        toy_conditioned_support_payloads,
    )

    tool = _load_tool()
    payloads = toy_conditioned_support_payloads()
    register = {
        system: {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        }
        for system, payload in payloads.items()
    }
    asked: list[bool] = []

    def toy_register(spec=None, *, conditioned=False):
        asked.append(conditioned)
        return {system: dict(pin) for system, pin in register.items()}

    monkeypatch.setattr(tool, "uk_atomic_support_register", toy_register)
    paths = {}
    for label, payload in zip(("ew", "scotland", "ni"), payloads.values(), strict=True):
        paths[label] = tmp_path / f"{label}.bin"
        paths[label].write_bytes(payload)
    roster = ("frs_spine", "atomic_area_assign")
    assert tool._registered_atomic_supports(_support_arguments(**paths), roster) == (
        payloads
    )
    assert asked == [True]
    with pytest.raises(ValueError) as absent:
        tool._registered_atomic_supports(
            _support_arguments(**{**paths, "ni": tmp_path}), roster
        )
    assert str(absent.value) == "--atomic-support-ni must name an existing file."
    paths["scotland"].write_bytes(payloads["uk_scotland_output_area_2022"] + b" ")
    with pytest.raises(ValueError) as refused:
        tool._registered_atomic_supports(_support_arguments(**paths), roster)
    message = str(refused.value)
    assert message == (
        "--atomic-support-scotland is not the conditioned support sources.yaml "
        "registers for uk_scotland_output_area_2022: its SHA-256 or size is not "
        "the register's (microcosm#931)."
    )
    assert str(tmp_path) not in message
    assert not any(pin["sha256"][:8] in message for pin in register.values())


def test_the_parser_refuses_supports_beside_a_synthetic_fixture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A synthetic fixture carries its own toy conditioned supports, so the
    parser refuses a support flag beside it (microcosm#931)."""

    tool = _load_tool()
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    with pytest.raises(SystemExit):
        tool._parse_args(
            [
                "--spine-h5",
                str(tmp_path / "spine.h5"),
                "--synthetic-fixture-dir",
                str(fixture),
                "--smoke",
                "--atomic-support-ni",
                str(tmp_path / "ni.bin"),
            ]
        )
    assert (
        "--synthetic-fixture-dir cannot be combined with --atomic-support-ni: the "
        "fixture carries its own toy conditioned supports (microcosm#931)."
    ) in capsys.readouterr().err


#: The packaged roster's private inputs besides the FRS, SPI and HMRC ones,
#: which the spine CLI requires by name before it reads the supports.
_PACKAGED_PRIVATE_TAB_FLAGS = (
    "--was-tab",
    "--was-person-tab",
    "--nts-household-tab",
    "--nts-individual-tab",
    "--nts-trip-tab",
    "--nts-stage-tab",
    "--nts-ticket-tab",
    "--nts-vehicle-tab",
    "--lcfs-hh-tab",
    "--lcfs-person-tab",
    "--etb-tab",
    "--aps-tab",
)


def test_the_spine_cli_holds_each_support_to_the_register_before_its_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The spine CLI, parsing and preparing the packaged roster as main does,
    holds each --atomic-support-* file to the conditioned register before it
    builds its engine (C-22, microcosm#931). Supports whose SHA-256 and size
    are the register's reach the engine. A file of the register's size whose
    SHA-256 is not the register's, for each of the three systems, is refused
    by its flag and system alone, and no engine is built. Against
    sources.yaml's own register the toy supports are refused too. With the
    engine built, the preparation composes the sidecar's geography block from
    those supports under sources.yaml's register, hands the area stages, the housing
    shell and the council-tax localisation the three files as graph sources, which
    they hold to the block's pins, and gives a full-scale spine's private rents the
    strict rule. The toy supports stand in for the register's; the other
    private inputs are named and never read."""

    from test_support.microcosm_build.uk_conditioned_support_fixtures import (
        toy_conditioned_support_payloads,
    )

    tool = _load_tool()
    payloads = toy_conditioned_support_payloads()
    toy_register = {
        system: {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        }
        for system, payload in payloads.items()
    }
    packaged_register = tool.uk_atomic_support_register

    def conditioned_toys(spec=None, *, conditioned=False):
        assert conditioned, "the spine CLI reads the conditioned register"
        return {system: dict(pin) for system, pin in toy_register.items()}

    class _EngineBuiltError(Exception):
        """The preparation reached its engine."""

    built: list[int | None] = []

    def rules_engine(*, clones: int | None = None):
        built.append(clones)
        raise _EngineBuiltError

    monkeypatch.setattr(tool, "uk_atomic_support_register", conditioned_toys)
    monkeypatch.setattr(tool, "_rules_engine", rules_engine)
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    spi_tab, hmrc_ods = tmp_path / "put2324uk.tab", tmp_path / "hmrc.ods"
    spi_tab.write_bytes(b"")
    hmrc_ods.write_bytes(b"")
    private = [
        argument
        for flag in _PACKAGED_PRIVATE_TAB_FLAGS
        for argument in (flag, str(tmp_path / f"{flag.removeprefix('--')}.tab"))
    ]
    supports: dict[str, Path] = {}
    for flag, (system, payload) in zip(
        ("--atomic-support-ew", "--atomic-support-scotland", "--atomic-support-ni"),
        payloads.items(),
        strict=True,
    ):
        supports[flag] = tmp_path / f"{system}.npz"
        supports[flag].write_bytes(payload)

    def prepare():
        argv = [
            *_driver_arguments(raw_dir, tmp_path / "spine.h5", spi_tab, hmrc_ods),
            *private,
            *(argument for flag, path in supports.items() for argument in (flag, path)),
        ]
        return tool.prepare_uk_spine_execution(
            tool.parse_uk_spine_args([str(argument) for argument in argv])
        )

    with pytest.raises(_EngineBuiltError):
        prepare()
    assert built == [1]

    def flipped(payload: bytes) -> bytes:
        """``payload`` with its last byte flipped: its size, another SHA-256."""

        tampered = bytearray(payload)
        tampered[-1] ^= 0xFF
        return bytes(tampered)

    for flag, system in zip(supports, payloads, strict=True):
        tampered = flipped(payloads[system])
        assert len(tampered) == toy_register[system]["size_bytes"]
        supports[flag].write_bytes(tampered)
        with pytest.raises(ValueError) as refused:
            prepare()
        # The refusal names the flag and the system, never a digest, a size
        # or a path.
        assert str(refused.value) == (
            f"{flag} is not the conditioned support sources.yaml registers for "
            f"{system}: its SHA-256 or size is not the register's (microcosm#931)."
        )
        assert str(tmp_path) not in str(refused.value)
        assert built == [1]
        supports[flag].write_bytes(payloads[system])
    # sources.yaml's own conditioned register: the toys are not its supports,
    # so the first system's flag is refused.
    monkeypatch.setattr(tool, "uk_atomic_support_register", packaged_register)
    with pytest.raises(ValueError) as refused:
        prepare()
    assert str(refused.value) == (
        "--atomic-support-ew is not the conditioned support sources.yaml "
        "registers for uk_ew_output_area_2021: its SHA-256 or size is not "
        "the register's (microcosm#931)."
    )
    assert built == [1]

    # The register's supports and an engine: the preparation completes.
    monkeypatch.setattr(tool, "uk_atomic_support_register", conditioned_toys)
    monkeypatch.setattr(tool, "_rules_engine", _fake_rules_engine)
    monkeypatch.setattr(
        tool,
        "_rules_engine_provenance",
        lambda: {"package": "policyengine-uk", "version": "stand-in"},
    )
    prepared = prepare()
    assert prepared.geography == tool.uk_spine_geography_binding(
        payloads, register=tool.UK_SPINE_SUPPORT_REGISTER
    )
    assert prepared.geography["register"] == "sources.yaml"
    for flag, system in zip(supports, payloads, strict=True):
        assert prepared.sources[tool.CONDITIONED_SOURCES[system]] == supports[flag]
    assert prepared.implementations["private_rent"].sampled_rung is False
    # The area stages, the housing shell and the council-tax localisation
    # hold the files they read to the block's pins: a support replaced after
    # the spine was prepared is refused by its system and graph source alone,
    # before the shell or the localisation builds anything (microcosm#931).
    area_draw = prepared.implementations["atomic_area_assign"]
    area_draw.factory(prepared.sources)
    from microcosm.build.uk_runtime.spi_housing_shell import (
        UKSPIHousingShellStageTransform,
    )
    from microcosm.build.uk_runtime.spine_council_tax import (
        UKCouncilTaxLocaliseStageTransform,
    )

    shell = prepared.implementations["spi_housing_shell"].factory(prepared.sources)
    assert isinstance(shell, UKSPIHousingShellStageTransform)
    assert shell.stage.stage == "spi_housing_shell"
    localiser = prepared.implementations["council_tax_localise"].factory(
        prepared.sources
    )
    assert isinstance(localiser, UKCouncilTaxLocaliseStageTransform)
    assert localiser.stage.stage == "council_tax_localise"
    supports["--atomic-support-ni"].write_bytes(
        flipped(payloads["uk_ni_data_zone_2021"])
    )
    for stage in (
        "atomic_area_assign",
        "rfdr",
        "spi_copy_areas",
        "spi_housing_shell",
        "council_tax_localise",
    ):
        with pytest.raises(ValueError) as refused:
            prepared.implementations[stage].factory(prepared.sources)
        assert str(refused.value) == (
            "The uk_ni_data_zone_2021 conditioned support the area stages read "
            "(graph source uk_ni_data_zone_2021_conditioned_support) is not the "
            "one the spine's geography block pins: it changed after the spine "
            "was prepared (microcosm#931)."
        )


def test_the_limiting_condition_carrier_reads_health1_and_condit() -> None:
    """ADULT.CONDIT's three codes, NO_CONDITION and NOT_ASKED (PolicyEngine/microcosm#1663)."""

    person = pd.DataFrame({"health1": [1, 1, 1, 2, 0], "condit": [1, 2, 3, 0, 0]})
    adult = np.array([True, True, True, True, False])

    assert frs_condition_limits_activities(person, adult).tolist() == [
        "A_LOT",
        "A_LITTLE",
        "NOT_AT_ALL",
        "NO_CONDITION",
        "NOT_ASKED",
    ]
    with pytest.raises(KeyError, match="CONDIT"):
        frs_condition_limits_activities(person[["health1"]], adult)
    with pytest.raises(ValueError, match="HEALTH1 outside"):
        frs_condition_limits_activities(person.assign(health1=[1, 1, 1, 3, 0]), adult)
    with pytest.raises(ValueError, match="codes 1 to 3"):
        frs_condition_limits_activities(person.assign(condit=[1, 2, 0, 0, 0]), adult)
    with pytest.raises(ValueError, match="without a long-standing"):
        frs_condition_limits_activities(person.assign(condit=[1, 2, 3, 1, 0]), adult)
    with pytest.raises(ValueError, match="align"):
        frs_condition_limits_activities(person, adult[:-1])


def test_the_2023_24_rule_reads_a_blank_condit_as_not_asked() -> None:
    """FRS 2023-24 leaves CONDIT blank for a few adults with a long-standing
    illness, who read as NOT_ASKED; every other vintage refuses them
    (microcosm#1765, María's ruling of 1 December 2026)."""

    from microcosm.build.uk_runtime.frs_spine import (
        FRS_BLANK_CONDIT_NOT_ASKED_VINTAGES,
    )

    person = pd.DataFrame({"health1": [1, 1], "condit": [1, None]})
    adult = np.array([True, True])

    assert frs_condition_limits_activities(
        person, adult, blank_reads_not_asked=True
    ).tolist() == ["A_LOT", "NOT_ASKED"]
    with pytest.raises(ValueError, match="codes 1 to 3"):
        frs_condition_limits_activities(person, adult)
    # A code outside the listing still refuses under the rule.
    with pytest.raises(ValueError, match="codes 1 to 3"):
        frs_condition_limits_activities(
            person.assign(condit=[1, 9]), adult, blank_reads_not_asked=True
        )
    assert FRS_BLANK_CONDIT_NOT_ASKED_VINTAGES == frozenset({"2023_24"})


def test_the_spine_carries_the_limiting_condition() -> None:
    from microcosm.build.uk_runtime.frs_spine import OUTPUT_COLUMNS

    assert FRS_CONDITION_LIMITS_COLUMN in OUTPUT_COLUMNS


def test_a_dependent_childs_pay_is_its_chearns(tmp_path: Path) -> None:
    # Vahid's review of PolicyEngine/microcosm#1663: a dependent aged 16 to 19
    # in full-time non-advanced education sits on the child tab, whose pay is
    # CHEARNS, never INEARNS.
    tables = _fixture_tables()
    tables["child"][0].update({"AGE": 17, "CHEARNS": 40.0})
    plain = UKFRSSpineStageTransform(
        tmp_path / "plain", stage=_write_fixture(tmp_path / "plain")
    )(uk_frs_spine_seed_frame()).table("person")
    paid = UKFRSSpineStageTransform(
        tmp_path / "paid", stage=_write_fixture(tmp_path / "paid", tables)
    )(uk_frs_spine_seed_frame()).table("person")

    child = paid["is_hbai_dependent_child"].to_numpy(dtype=bool)
    assert child.sum() == 1
    assert paid.loc[child, "employment_income"].tolist() == [40.0 * 52]
    assert plain.loc[child, "employment_income"].tolist() == [0.0]
    # Adults keep their INEARNS pay.
    assert (
        paid.loc[~child, "employment_income"].tolist()
        == plain.loc[~child, "employment_income"].tolist()
    )


def test_a_child_tab_without_chearns_is_refused(tmp_path: Path) -> None:
    tables = _fixture_tables()
    for child in tables["child"]:
        child.pop("CHEARNS")
    stage = _write_fixture(tmp_path, tables)
    with pytest.raises(KeyError, match="CHEARNS"):
        UKFRSSpineStageTransform(tmp_path, stage=stage)(uk_frs_spine_seed_frame())


def test_a_failed_spine_run_confirms_its_final_commit_before_its_outcome(tmp_path):
    """The emitter drops events after a run's outcome, so the check goes first."""
    from microcosm.build.staging_v2 import StagingRunBundleWriterV2
    from microcosm.build.telemetry_emitter import TelemetryRun
    from test_support.microcosm_build.emitter import FakeEmitterClient
    from test_support.microcosm_build.telemetry import FakeTelemetryEmitter

    client = FakeEmitterClient()
    emitter = FakeTelemetryEmitter(
        TelemetryRun(
            run_id="uk-spine-final",
            country_code="GB",
            pipeline="uk_national_spine",
            candidate_id="uk-spine-final",
            producer_id="producer-a",
        ),
        client=client,
    )
    bundle = StagingRunBundleWriterV2(
        run_id="uk-spine-final",
        country_code="GB",
        operation_id="uk_frs_spine",
        pipeline_id="uk_national_spine",
        pipeline_version="2026.10",
        candidate_id="uk-spine-final",
        local_dir=tmp_path / "staging",
        run_kind="smoke",
        delivery_mode="local_and_remote",
        repo_id="policyengine/populace-uk-staging",
        emitter_client=client,
    )

    spine_build._close_failed_telemetry(bundle, emitter, RuntimeError("spine failed"))

    assert client.read_back_waits == [120.0]
    final_commit = [
        (event["event_type"], event["stage_id"], event["status"])
        for event in emitter.events
        if event["details"].get("check") == "staging_final_commit"
    ]
    assert final_commit == [("progress", None, "completed")]
    assert [
        event["status"] for event in emitter.events if event["event_type"] == "run"
    ] == ["failed"]


def test_an_interrupt_during_a_spine_refusal_checks_by_receipt_only(tmp_path):
    """A SIGTERM that lands while a refusal unwinds closes the run blocked,
    and its check must fit the grace before SIGKILL."""
    from microcosm.build.gate_battery import GateBatteryBlockedError
    from microcosm.build.staging_v2 import StagingRunBundleWriterV2
    from microcosm.build.telemetry_emitter import TelemetryRun
    from microcosm.build.termination import BuildTerminatedError
    from test_support.microcosm_build.emitter import FakeEmitterClient
    from test_support.microcosm_build.telemetry import FakeTelemetryEmitter

    client = FakeEmitterClient()
    emitter = FakeTelemetryEmitter(
        TelemetryRun(
            run_id="uk-spine-refused",
            country_code="GB",
            pipeline="uk_national_spine",
            candidate_id="uk-spine-refused",
            producer_id="producer-a",
        ),
        client=client,
    )
    bundle = StagingRunBundleWriterV2(
        run_id="uk-spine-refused",
        country_code="GB",
        operation_id="uk_frs_spine",
        pipeline_id="uk_national_spine",
        pipeline_version="2026.10",
        candidate_id="uk-spine-refused",
        local_dir=tmp_path / "staging",
        run_kind="smoke",
        delivery_mode="local_and_remote",
        repo_id="policyengine/populace-uk-staging",
        emitter_client=client,
    )
    terminated = BuildTerminatedError()
    terminated.__context__ = GateBatteryBlockedError(
        "spine",
        ["[uk_spine_check] missed"],
        tmp_path / "missing-report.json",
        blocking_gate_ids=["uk_spine_check"],
    )

    spine_build._close_failed_telemetry(bundle, emitter, terminated)

    assert "read_back_run_files" not in client.calls
    assert [
        event["status"] for event in emitter.events if event["event_type"] == "run"
    ] == ["blocked"]


def _househol_tab(tmp_path: Path, columns: dict[str, list]) -> tuple[Path, dict]:
    path = tmp_path / "househol_v2.tab"
    pd.DataFrame(columns).to_csv(path, sep="\t", index=False)
    return path, {
        "role": "frs_table",
        "table": "househol",
        "vintage": "2022_23",
        "locator": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }


def test_ctpaid_from_whynoct_follows_the_questions_routing() -> None:
    """WHYNOCT is asked exactly when no council tax is paid and no reduction
    is received: a reason given is CTPAID 3, none is CTPAID 1; recipients and
    Northern Ireland stay blank (María's ruling of 1 Dec 2026,
    microcosm#1765)."""

    table = pd.DataFrame(
        {
            "whynoct": [np.nan, 5.0, 1.0, np.nan, np.nan],
            "ctreb": [2.0, 2.0, np.nan, 1.0, 2.0],
            "gvtregno": [1.0, 7.0, 12.0, 1.0, 13.0],
        }
    )

    derived = frs_spine.ctpaid_from_whynoct(table)

    assert derived.iloc[:3].tolist() == [1.0, 3.0, 3.0]
    assert derived.iloc[3:].isna().all()


def test_an_older_vintages_household_tab_derives_ctpaid_on_read(
    tmp_path: Path,
) -> None:
    path, artifact = _househol_tab(
        tmp_path,
        {
            "SERNUM": [1, 2],
            "WHYNOCT": ["", "5"],
            "CTREB": [2, 2],
            "GVTREGNO": [1, 1],
            "CTANNUAL": [0, 0],
        },
    )

    full = frs_spine.read_pinned_tab(path, artifact)
    chosen = frs_spine.read_pinned_tab(path, artifact, columns=["CTPAID", "CTANNUAL"])
    # A selective read that asks for no derived column derives none, and
    # needs none of its sources (the annual income spells read the household
    # tab this way).
    other = frs_spine.read_pinned_tab(path, artifact, columns=["CTANNUAL"])

    assert full["ctpaid"].tolist() == [1.0, 3.0]
    assert chosen["ctpaid"].tolist() == [1.0, 3.0]
    assert list(other.columns) == ["ctannual"]
    # The anchor's tab is read as it is: no column is derived.
    anchor = {**artifact, "vintage": "2024_25"}
    assert "ctpaid" not in frs_spine.read_pinned_tab(path, anchor).columns


def test_a_tab_that_carries_a_column_its_vintage_derives_is_refused(
    tmp_path: Path,
) -> None:
    path, artifact = _househol_tab(
        tmp_path,
        {"SERNUM": [1], "WHYNOCT": [""], "CTREB": [2], "GVTREGNO": [1], "CTPAID": [1]},
    )

    with pytest.raises(ValueError, match="already carries 'ctpaid'"):
        frs_spine.read_pinned_tab(path, artifact)


# --- the memory floor of a spine of several clones (microcosm#1815) -------------------


def _floor_args(tool, tmp_path, *extra):
    """A licensed-input spine request whose files exist, so that validation
    reaches the memory floor."""

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(exist_ok=True)
    spi = tmp_path / "put2324uk.tab"
    spi.write_text("synthetic\n", encoding="utf-8")
    hmrc_ods = tmp_path / "Collated_Tables_3_1_to_3_11_2324.ods"
    hmrc_ods.write_text("synthetic\n", encoding="utf-8")
    return tool._parse_args(
        [
            "--frs-raw-dir",
            str(raw_dir),
            "--spine-h5",
            str(tmp_path / "spine.h5"),
            "--spi-tab",
            str(spi),
            "--hmrc-ods",
            str(hmrc_ods),
            *extra,
        ]
    )


def test_the_floor_is_the_measured_peak_plus_its_margin() -> None:
    """The floor comes from a finished build of the local recipe, named by its
    record on the Hub and its commit: the largest resident memory the build
    recorded, plus the margin, in whole GiB. The record's folder names the
    commit too, and a peak of exactly some number of GiB was typed, not
    recorded."""

    from microcosm.build.uk_runtime import spine_memory_floor

    measured = getattr(spine_memory_floor, "UK_MULTI_CLONE_SPINE_MEASURED_PEAK", None)
    assert measured is not None, "the floor names no measured build"
    assert (measured.survey_years, measured.household_copies) == (3, 5)
    assert spine_memory_floor.UK_MULTI_CLONE_SPINE_FLOOR_MARGIN == 0.10
    floor = spine_memory_floor.UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB
    assert isinstance(floor, float)
    assert floor == math.ceil(measured.peak_bytes * 1.10 / 2**30)
    assert re.fullmatch(r"[0-9a-f]{40}", measured.commit)
    assert re.fullmatch(
        r"policyengine/microcosm-uk-build-inputs/spines/[\w-]+-"
        + measured.commit[:9]
        + r"/stage_profile\.json",
        measured.source,
    )
    assert measured.peak_bytes % 2**30 != 0


def test_a_full_sample_spine_of_several_clones_is_held_to_the_memory_floor(
    tmp_path, monkeypatch
) -> None:
    """``tools/build_uk_frs_spine.py --n-clones K`` held no floor: a host too
    small stopped hours in, at the SPI income stage. The spine build now
    refuses it before any input is read, naming the figure, its source and
    the floor; ``--min-memory-gib`` sets another floor, and 0 none."""

    from microcosm.build import host_resources
    from microcosm.build.uk_runtime.spine_memory_floor import (
        UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB,
    )

    tool = _load_tool()
    floor = UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB
    too_small = floor - 8
    monkeypatch.setattr(
        host_resources,
        "memory_ceiling",
        lambda: (int(too_small * 2**30), "cgroup_limit"),
    )
    args = _floor_args(tool, tmp_path, "--n-clones", "15")
    assert args.min_memory_gib == floor
    with pytest.raises(ValueError) as refused:
        tool._validate_args(args)
    assert str(refused.value) == (
        "A full-sample spine of 15 geographic clones is held to a memory floor: "
        f"{too_small:.1f} GiB (a control group's memory limit); floor {floor:g} "
        "GiB: too little for the peak of a full-sample spine of 3 survey years at "
        "5 copies; --min-memory-gib lowers the floor."
    )
    lowered = f"{too_small - 4:g}"
    tool._validate_args(
        _floor_args(tool, tmp_path, "--n-clones", "15", "--min-memory-gib", lowered)
    )
    tool._validate_args(
        _floor_args(tool, tmp_path, "--n-clones", "15", "--min-memory-gib", "0")
    )
    monkeypatch.setattr(
        host_resources,
        "memory_ceiling",
        lambda: (int(floor * 2**30), "physical_memory"),
    )
    tool._validate_args(args)

    def unreadable():
        raise host_resources.HostResourcesError("no physical memory")

    monkeypatch.setattr(host_resources, "memory_ceiling", unreadable)
    with pytest.raises(ValueError, match=f"could not be read; floor {floor:g} GiB"):
        tool._validate_args(args)
    for value in ("nan", "inf", "many"):
        with pytest.raises(SystemExit):
            _floor_args(tool, tmp_path, "--min-memory-gib", value)


@pytest.mark.parametrize(
    ("measured_years", "frs_years", "copies", "told"),
    [
        # As many years times copies as the measured build, but more copies.
        (3, ("2024",), 15, "1 survey year at 15 copies"),
        (3, ("2024",), 6, "1 survey year at 6 copies"),
        (3, ("2022", "2023", "2024"), 6, "3 survey years at 6 copies"),
        (2, ("2022", "2023", "2024"), 5, "3 survey years at 5 copies"),
        (3, ("2022", "2023", "2024"), 5, None),
        (3, ("2024",), 5, None),
    ],
)
def test_a_spine_of_more_years_or_copies_is_told_what_its_floor_was_measured_on(
    tmp_path, monkeypatch, capsys, measured_years, frs_years, copies, told
) -> None:
    """Survey years times copies don't predict a spine's memory: one year at
    15 copies peaked above 3 years at 5. Nobody has measured what a spine of
    more years or more copies needs on today's code, so the floor doesn't
    refuse it: the build says which recipe the floor was measured on."""

    from microcosm.build import host_resources
    from microcosm.build.uk_runtime import spine_build, spine_memory_floor

    tool = _load_tool()
    monkeypatch.setattr(
        host_resources, "memory_ceiling", lambda: (1024 * 2**30, "physical_memory")
    )
    monkeypatch.setattr(
        spine_build,
        "UK_MULTI_CLONE_SPINE_MEASURED_PEAK",
        replace(
            spine_memory_floor.UK_MULTI_CLONE_SPINE_MEASURED_PEAK,
            survey_years=measured_years,
        ),
    )
    pool = ["--frs-years", *frs_years]
    for year in frs_years:
        if year != "2024":
            raw_dir = tmp_path / f"raw-{year}"
            raw_dir.mkdir()
            pool += ["--frs-raw-dir", f"{year}={raw_dir}"]
    tool._validate_args(_floor_args(tool, tmp_path, "--n-clones", str(copies), *pool))
    floor = spine_memory_floor.UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB
    assert capsys.readouterr().err == (
        ""
        if told is None
        else f"The default memory floor, {floor:g} GiB, was measured on a spine of "
        f"{measured_years} survey years at 5 copies. This spine has more survey "
        f"years or more copies, {told}, and may need more memory.\n"
    )


def test_a_one_clone_a_sampled_and_a_synthetic_spine_are_not_held_to_the_floor(
    tmp_path, monkeypatch, capsys
) -> None:
    from microcosm.build import host_resources
    from microcosm.build.uk_runtime.spine_memory_floor import (
        uk_spine_memory_floor_applies,
    )

    def never_read():
        raise AssertionError("the memory is not read where no floor applies")

    monkeypatch.setattr(host_resources, "memory_ceiling", never_read)
    tool = _load_tool()
    tool._validate_args(_floor_args(tool, tmp_path, "--n-clones", "1"))
    # At full sample, 16 copies are told that the floor was measured on 5.
    tool._validate_args(
        _floor_args(tool, tmp_path, "--n-clones", "16", "--sample-fraction", "0.1")
    )
    assert capsys.readouterr().err == ""
    applies = uk_spine_memory_floor_applies
    assert applies(clones=2, sample_fraction=1.0, synthetic=False)
    assert not applies(clones=1, sample_fraction=1.0, synthetic=False)
    assert not applies(clones=15, sample_fraction=0.1, synthetic=False)
    assert not applies(clones=15, sample_fraction=1.0, synthetic=True)


def test_uk_spine_build_writes_its_part(tmp_path: Path) -> None:
    """After the graph, the household-base build records each stored stage
    in ``spine_gates.json`` as today and finishes its ``spine`` part with the
    stages the nodes saved: ``<stem>.spine.check_results.json`` beside the
    H5, finished, every stage passed, which the sidecar binds by name and
    SHA-256."""
    import hashlib

    from microcosm.build.gate_battery import (
        EvidenceContext,
        GateBatteryRun,
        GatePhaseReport,
        gate_phase_report_payload,
        part_manifest,
    )
    from microcosm.build.uk_runtime.graph_check_runs import run_stage_in_node
    from microcosm.build.uk_runtime.spine_build import write_spine_check_part
    from microcosm.diagnostics.check_results import CheckResultsV1
    from test_support.microcosm_build.uk_household_base import passing_registry

    gates = part_manifest(load_country_spec("uk").gates, "spine")
    registry = passing_registry(gates)
    stored: dict[str, bytes] = {}
    nodes = {}
    for stage in gates.phases:
        result, saved = run_stage_in_node(
            gates,
            "spine",
            stage,
            release_id="uk-spine-part-test",
            release_candidate=False,
            reduced_build=None,
            synthetic_smoke=False,
            conditions=None,
            evidence=EvidenceContext(),
            registry=registry,
        )
        report = GatePhaseReport(stage, tuple(result.outcomes.values()))
        stored[f"{stage}/gate_report"] = json.dumps(
            gate_phase_report_payload(report, gates=gates)
        ).encode()
        stored[f"{stage}/check_results"] = saved
        nodes[f"spine.gates.{stage.split('.', 1)[1]}"] = SimpleNamespace(
            opaque_artifacts={
                "gate_report": f"{stage}/gate_report",
                "check_results": f"{stage}/check_results",
            }
        )
    spine_h5 = tmp_path / "spine.h5"
    battery = GateBatteryRun(
        gates,
        release_id="uk-spine-part-test",
        report_path=spine_h5.with_suffix(".spine_gates.json"),
        release_candidate=False,
        registry=registry,
    )
    binding = write_spine_check_part(
        SimpleNamespace(nodes=nodes),
        SimpleNamespace(load_bytes=stored.__getitem__),
        battery=battery,
        gates=gates,
        spine_h5=spine_h5,
        release_id="uk-spine-part-test",
        release_candidate=False,
        synthetic_smoke=False,
        registry=registry,
    )
    results_path = tmp_path / "spine.spine.check_results.json"
    document = json.loads(results_path.read_text(encoding="utf-8"))
    CheckResultsV1.model_validate(document)
    (part,) = document["parts"]
    assert (part["part"], part["finished"], part["stopped_at"]) == ("spine", True, None)
    assert [(row["stage"], row["status"]) for row in part["stages"]] == [
        (stage, "passed") for stage in gates.phases
    ]
    assert binding == {
        "filename": "spine.spine.check_results.json",
        "sha256": hashlib.sha256(results_path.read_bytes()).hexdigest(),
    }
    written = json.loads(spine_h5.with_suffix(".spine_gates.json").read_text())
    assert written["blocked_at_phase"] is None
    assert written["phases"] == list(gates.phases)

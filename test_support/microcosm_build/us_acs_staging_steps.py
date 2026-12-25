"""A pooled staging frame that every step after the ACS join can run on.

The legacy staging tool (``tools/_legacy/build_us_acs_multispine_base.py``)
joins the donor base and the ACS frame, then runs the steps in
:func:`staging_steps` on the pooled frame, in that order. :func:`staging_sources`
makes a small donor base and ACS frame that carry every column those steps
read, so a test can join them with the real join, run the real steps, write
the staging file and trace what each step holds in memory.

The SIPP SSI disability model is replaced by a stub whose draws follow the
step's keyed uniforms (:func:`stub_ssi_disability_model`), so the results do
not depend on a forest; the voluntary-filing model is the real one, fitted on
the stub SIPP donor its own tests use. Every fixture value is a whole number
or a short decimal, so the digests of the results hold on macOS and Linux.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import ssi_disability_criteria
from microcosm.build.us_runtime.acs_inputs import (
    acs_self_employment_identity_gate,
)
from microcosm.build.us_runtime.acs_local_hours import acs_local_hours_signal_gate
from microcosm.build.us_runtime.acs_local_immigration import (
    acs_local_immigration_signal_gate,
    with_acs_local_immigration_inputs,
)
from microcosm.build.us_runtime.acs_local_income import (
    ACS_LOCAL_INCOME_TRANSFER_COLUMNS,
    acs_local_income_transfer_signal_gate,
)
from microcosm.build.us_runtime.acs_local_spm_units import (
    acs_local_spm_unit_signal_gate,
)
from microcosm.build.us_runtime.acs_local_ssi_disability import (
    ACS_LOCAL_SSI_DISABILITY_COLUMN,
    with_acs_local_ssi_disability_criteria,
)
from microcosm.build.us_runtime.acs_local_voluntary_filing import (
    ACS_LOCAL_VOLUNTARY_FILING_COLUMN,
    with_acs_local_voluntary_filing,
)
from microcosm.build.us_runtime.acs_local_work_disability import (
    acs_local_work_disability_signal_gate,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_release_predictors import ACS_DIFFICULTY_TO_CPS
from microcosm.build.us_runtime.base_pool import spine_column, with_optional_acs_spine
from microcosm.build.us_runtime.ssi_disability_criteria import (
    SIPP_SSI_DISABILITY_MODEL_PREDICTORS,
)
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights
from test_support.microcosm_build.us_voluntary_filing import _donor as filing_donor

PERIOD = 2024
#: How many times the fixture repeats its donor and ACS populations: 2,000
#: people each. With fewer donor people, a step that copied whole donor rows
#: would hold too little more for the tracing test to see it.
_DONOR_COPIES = 20
_ACS_COPIES = 5
#: What each source population's household weights add up to.
_HOUSEHOLD_WEIGHT_TOTAL = 5.5e8
_ACS_HOUSEHOLDS_PER_COPY = 200
_SSI = ACS_LOCAL_SSI_DISABILITY_COLUMN
_FILING = ACS_LOCAL_VOLUNTARY_FILING_COLUMN
_DIFFICULTY_ITEMS = tuple(ACS_DIFFICULTY_TO_CPS)
#: The person columns the SSI disability step reads as transferred amounts.
_TRANSFERRED_AMOUNTS = (
    "taxable_interest_income",
    "tax_exempt_interest_income",
    "qualified_dividend_income",
    "non_qualified_dividend_income",
    "rental_income",
    "bank_account_assets",
    "stock_assets",
    "bond_assets",
    "social_security_disability",
    "disability_benefits",
)
_SELF_EMPLOYMENT_COLUMNS = (
    "self_employment_income_before_lsr",
    "farm_operations_income",
    "partnership_self_employment_net_earnings",
    "sstb_self_employment_income_before_lsr",
    "partnership_income",
    "s_corp_income",
    "passive_partnership_s_corp_income",
)

#: A US-born citizen adult with no ACS legal-status indicator.
_ACS_CITIZEN: dict[str, object] = {
    "CIT": 1,
    "YOEP": np.nan,
    "POBP": 6,
    "AGEP": 40,
    "A_MARITL": 7,
    "A_SPOUSE": 0,
    "WAGP": 0.0,
    "SEMP": 0.0,
    "SSP": 0.0,
    "SSIP": 0.0,
    "HINS3": 2,
    "HINS4": 2,
    "HINS5": 2,
    "HINS6": 2,
    "HINS7": 2,
    "COW": np.nan,
    "SCHG": np.nan,
    "ESR": 6,
    "ACS_MIL": 4,
}
#: A US-born citizen on the donor spine, labelled by the donor release.
#: ``PENATVTY`` 57 is the ASEC code for the United States; the humanitarian
#: immigration statuses read each donor's country of birth (microcosm#767).
_DONOR_CITIZEN: dict[str, object] = {
    "PRCITSHP": 1,
    "PEINUSYR": 0,
    "PENATVTY": 57,
    "WSAL_VAL": 0.0,
    "SEMP_VAL": 0.0,
    "A_HSCOL": 0,
    "ssn_card_type": "CITIZEN",
    "immigration_status_str": "CITIZEN",
}


def _noncitizen(**overrides: object) -> dict[str, object]:
    """An ACS non-citizen who arrived in 2015 as an adult, no indicators."""

    return {"CIT": 5, "YOEP": 2015, "POBP": 303, "AGEP": 35, **overrides}


def _acs_population() -> list[dict[str, object]]:
    """400 ACS persons in households of two, 7% non-citizen."""

    noncitizens = (
        [
            _noncitizen(**indicator)
            for indicator in (
                {"HINS4": 1},
                {"HINS3": 1},
                {"HINS5": 1},
                {"HINS6": 1},
                {"HINS7": 1},
                {"COW": 5, "WAGP": 30_000.0},
                {"ESR": 4},
                {"ACS_MIL": 2},
            )
        ]
        + [_noncitizen(WAGP=25_000.0, COW=1, ESR=1) for _ in range(14)]
        + [_noncitizen(SCHG=15, AGEP=20, YOEP=2018) for _ in range(2)]
        + [_noncitizen(YOEP=2016) for _ in range(4)]
    )
    citizens: list[dict[str, object]] = [
        {"CIT": 4, "YOEP": 2000, "POBP": 303} for _ in range(20)
    ] + [
        {"WAGP": 1_000.0 * (index % 9), "SSIP": 600.0 * (index % 13 == 0)}
        for index in range(352)
    ]
    rows: list[dict[str, object]] = []
    for household in range(_ACS_HOUSEHOLDS_PER_COPY):
        rows.append(
            noncitizens[household] if household < len(noncitizens) else citizens.pop()
        )
        rows.append(citizens.pop())
    return rows


def _donor_population() -> list[dict[str, object]]:
    """100 donor persons, 7% non-citizen, already labelled by the donor.

    The donor's cards follow the status, as the national base writes them.
    """

    lpr = {
        "ssn_card_type": "NON_CITIZEN_VALID_EAD",
        "immigration_status_str": "LEGAL_PERMANENT_RESIDENT",
    }
    return (
        [{} for _ in range(88)]
        + [{"PRCITSHP": 4, "PEINUSYR": 20, "PENATVTY": 303} for _ in range(5)]
        + [{"PRCITSHP": 5, "PEINUSYR": 24, "PENATVTY": 303, **lpr} for _ in range(3)]
        + [
            {
                "PRCITSHP": 5,
                "PEINUSYR": 29,
                "PENATVTY": 303,
                "ssn_card_type": "NON_CITIZEN_VALID_EAD",
                "immigration_status_str": "LEGAL_PERMANENT_RESIDENT",
            }
        ]
        + [
            {
                "PRCITSHP": 5,
                "PEINUSYR": 24,
                "PENATVTY": 303,
                "WSAL_VAL": 20_000.0,
                "ssn_card_type": "NONE",
                "immigration_status_str": "UNDOCUMENTED",
            }
            for _ in range(3)
        ]
    )


def _group_tables(person: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        group: pd.DataFrame(
            {
                US_SCHEMA.id_column(group): np.unique(
                    person[US_SCHEMA.membership_column(group)].to_numpy()
                )
            }
        )
        for group in US_SCHEMA.group_entities
        if group not in ("household", "tax_unit")
    }


def _donor_base() -> Frame:
    """One donor person per household, with what the donor release carries."""

    records: list[dict[str, object]] = []
    population = _donor_population() * _DONOR_COPIES
    for index, row in enumerate(population):
        person_id = index + 1
        worker = index % 3 != 0
        records.append(
            {
                "person_id": person_id,
                **{
                    US_SCHEMA.membership_column(group): person_id
                    for group in US_SCHEMA.group_entities
                },
                "age": float(20 + index % 60),
                "is_female": index % 2 == 0,
                "employment_income_before_lsr": 2_000.0 * (index % 11),
                **_DONOR_CITIZEN,
                **row,
                _SSI: index % 9 == 0,
                "is_disabled": index % 5 == 0,
                "is_blind": index % 11 == 0,
                "weekly_hours_worked_before_lsr": 40.0 if worker else 0.0,
                "hours_worked_last_week": 38.0 if worker else 0.0,
                "tax_unit_role_input": "HEAD",
                **{
                    column: 100.0 * (index % (position + 2) == 0)
                    for position, column in enumerate(_TRANSFERRED_AMOUNTS)
                },
                **{
                    column: 250.0 * (index % (position + 3) == 0)
                    for position, column in enumerate(ACS_LOCAL_INCOME_TRANSFER_COLUMNS)
                },
                **dict.fromkeys(_SELF_EMPLOYMENT_COLUMNS, 0.0),
            }
        )
    person = pd.DataFrame(records)
    person[["ssn_card_type", "immigration_status_str"]] = person[
        ["ssn_card_type", "immigration_status_str"]
    ].astype(object)
    ids = person["person_id"].to_numpy()
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": ids, "state_fips": 6}),
        "tax_unit": pd.DataFrame(
            {
                "tax_unit_id": ids,
                "filing_status_input": "SINGLE",
                _FILING: ids % 2 == 0,
            }
        ),
        **_group_tables(person),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.full(len(ids), _HOUSEHOLD_WEIGHT_TOTAL / len(ids)),
                WeightKind.CALIBRATED,
            )
        },
    )


def _acs_frame() -> Frame:
    """ACS households of two, as the staging tool hands them to the join."""

    records: list[dict[str, object]] = []
    population = _acs_population() * _ACS_COPIES
    for index, row in enumerate(population):
        record = {**_ACS_CITIZEN, **row}
        household_id = index // 2 + 1
        order = index % 2 + 1
        age = int(record["AGEP"])
        wages = float(record["WAGP"])
        worker = wages > 0
        items = {
            item: 1 if (index + position) % 17 == 0 else 2
            for position, item in enumerate(_DIFFICULTY_ITEMS)
        }
        ssi = float(record["SSIP"])
        records.append(
            {
                "person_id": index + 1,
                "person_household_id": household_id,
                "person_tax_unit_id": index + 1,
                "person_spm_unit_id": household_id,
                "person_family_id": household_id,
                "person_marital_unit_id": index + 1,
                **record,
                "SPORDER": order,
                # The reference person and a brother or sister, who share the
                # household's SPM unit.
                "RELSHIPP": 20 if order == 1 else 28,
                "A_LINENO": order,
                "age": float(age),
                "is_female": index % 2 == 1,
                "employment_income_before_lsr": wages,
                "ssi_reported": ssi,
                **items,
                "is_disabled": any(code == 1 for code in items.values())
                or (ssi > 0 and age < 65),
                "is_blind": items["DEYE"] == 1,
                "WKHP": 40.0 if worker else np.nan,
                "WKWN": 52.0 if worker else np.nan,
                "WKL": 1.0 if worker else 3.0,
                "weeks_worked": 52.0 if worker else 0.0,
                "weekly_hours_worked_before_lsr": 40.0 if worker else 0.0,
                "hours_worked_last_week": 40.0 if worker else 0.0,
                "tax_unit_role_input": "HEAD",
                "ADJINC": 1_000_000,
                **{
                    column: 50.0 * (index % (position + 2) == 0)
                    for position, column in enumerate(_TRANSFERRED_AMOUNTS)
                },
                **{
                    column: 125.0 * (index % (position + 4) == 0)
                    for position, column in enumerate(ACS_LOCAL_INCOME_TRANSFER_COLUMNS)
                },
                **dict.fromkeys(_SELF_EMPLOYMENT_COLUMNS, 0.0),
            }
        )
    person = pd.DataFrame(records)
    households = np.unique(person["person_household_id"].to_numpy())
    tax_units = person["person_tax_unit_id"].to_numpy()
    tables = {
        "person": person,
        "household": pd.DataFrame(
            {
                "household_id": households,
                "state_fips": np.where(households % 2 == 0, 36, 6),
                "SERIALNO": [f"2024HU{household:07d}" for household in households],
            }
        ),
        "tax_unit": pd.DataFrame(
            {"tax_unit_id": tax_units, "filing_status_input": "SINGLE"}
        ),
        **_group_tables(person),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.full(len(households), _HOUSEHOLD_WEIGHT_TOTAL / len(households)),
                WeightKind.DESIGN,
            )
        },
    )


def staging_sources() -> tuple[Frame, Frame]:
    """The donor base and the ACS frame the staging join takes, made anew."""

    return _donor_base(), _acs_frame()


def pooled_staging_frame() -> Frame:
    """The real join of :func:`staging_sources`, as the staging tool runs it."""

    base, acs = staging_sources()
    return with_optional_acs_spine(base, acs, max_peak_bytes=None)


def _sipp_ssi_disability_donor(rows: int = 60) -> pd.DataFrame:
    """A stub SIPP training frame; the pinned SIPP file is never read."""

    index = np.arange(rows)
    donor = pd.DataFrame(index=index)
    for position, predictor in enumerate(SIPP_SSI_DISABILITY_MODEL_PREDICTORS):
        donor[predictor] = ((index + position) % 2).astype(np.float64)
    donor["age"] = index.astype(np.float64)
    donor[_SSI] = index % 4 == 0
    donor["household_weight"] = (index + 1).astype(np.float64)
    donor.attrs["source_audit"] = {"training_rows": rows, "pinned_transform": False}
    return donor


class _StubSsiDisabilityModel:
    """Positive where the step's quantile draw is at least one half."""

    def __init__(self, *, n_estimators: int, seed: int) -> None:
        self.n_estimators = n_estimators
        self.seed = seed

    def fit(self, training, *, predictors, targets, weights) -> _StubSsiDisabilityModel:
        return self

    def predict_from_uniforms(self, receiver, *, quantiles, sign_uniforms):
        draws = np.asarray(quantiles[_SSI], dtype=np.float64)
        return pd.DataFrame(
            {_SSI: (draws >= 0.5).astype(np.float64)}, index=receiver.index
        )


@contextmanager
def stub_ssi_disability_model() -> Iterator[None]:
    """Replace the SIPP SSI disability forest with :class:`_StubSsiDisabilityModel`."""

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ssi_disability_criteria, "QRF", _StubSsiDisabilityModel)
        yield


def _acs_people(frame: Frame) -> np.ndarray:
    person = frame.table("person")
    return (
        person[spine_column("person")]
        .astype("string")
        .eq(ACS_2024_1YR_SPINE)
        .fillna(False)
        .to_numpy(dtype=bool)
    )


@dataclass(frozen=True)
class StagingStep:
    """One step the staging tool runs after the join.

    ``run`` returns the frame the step makes, or ``None`` for a check, which
    leaves the frame as it is.
    """

    name: str
    run: Callable[[Frame], Frame | None]


def _check(gate: Callable[[Frame], object]) -> Callable[[Frame], None]:
    def run(frame: Frame) -> None:
        gate(frame)

    return run


def staging_steps() -> tuple[StagingStep, ...]:
    """The steps that read rows of the pooled tables, in the staging tool's order.

    The SSI disability step needs :func:`stub_ssi_disability_model` around it.
    """

    return (
        StagingStep(
            "self-employment identity check",
            _check(
                lambda frame: acs_self_employment_identity_gate(
                    frame.table("person"), rows=_acs_people(frame)
                )
            ),
        ),
        StagingStep(
            "SPM unit check",
            _check(lambda frame: acs_local_spm_unit_signal_gate(frame, receipt=None)),
        ),
        StagingStep(
            "immigration step",
            lambda frame: with_acs_local_immigration_inputs(
                frame, seed=0, time_period=PERIOD
            )[0],
        ),
        StagingStep(
            "immigration check",
            _check(
                lambda frame: acs_local_immigration_signal_gate(
                    frame, time_period=PERIOD
                )
            ),
        ),
        StagingStep(
            "work and disability check",
            _check(
                lambda frame: acs_local_work_disability_signal_gate(frame, receipt=None)
            ),
        ),
        StagingStep(
            "transferred income check",
            _check(
                lambda frame: acs_local_income_transfer_signal_gate(frame, receipt=None)
            ),
        ),
        StagingStep(
            "SSI disability step",
            lambda frame: with_acs_local_ssi_disability_criteria(
                frame,
                sipp_donor=_sipp_ssi_disability_donor(),
                seed=11,
                donor_identity={"sha256": "1" * 64},
            )[0],
        ),
        StagingStep(
            "voluntary filing step",
            lambda frame: with_acs_local_voluntary_filing(
                frame,
                sipp_donor=filing_donor(120),
                seed=31,
                donor_identity={"sha256": "5" * 64},
                n_estimators=8,
            )[0],
        ),
        StagingStep("hours check", _check(acs_local_hours_signal_gate)),
    )


def run_staging_steps(frame: Frame) -> Frame:
    """Every step of :func:`staging_steps` on ``frame``; the frame they leave."""

    with stub_ssi_disability_model():
        for step in staging_steps():
            result = step.run(frame)
            if result is not None:
                frame = result
    return frame

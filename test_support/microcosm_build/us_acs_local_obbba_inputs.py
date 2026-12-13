"""Synthetic ACS-only frames and donors for the ACS local OBBBA input stages.

The stages (microcosm#1720) run the donor release's SIPP tip, CPS ORG wage and
FLSA premium, and SCF car-loan functions on ACS rows before pooling. These
frames carry what the stages read there: the raw ACS job, race and
Hispanic-origin items, the native wages and weeks with their universe blanks
(WAGP from age 15, WKWN from 16), complete usual and reference-week hours,
the status-inputs stage's exemption flags and the CPS-named family pointers.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_release_predictors import (
    crosswalk_acs_occupation_and_work_experience,
)
from microcosm.build.us_runtime.org_wages import us_flsa_occupation_flags
from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

#: FLSA thresholds the overtime tests pass, so no engine is read:
#: (HCE salary, salary basis, computer salary, hours, multiplier).
FLSA_TEST_POLICY: tuple[float, float, float, float, float] = (
    107_432.0,
    35_568.0,
    57_470.4,
    40.0,
    1.5,
)

#: (OCCP, INDP, ESR, WKWN, wages, usual hours, reference-week hours), cycled
#: over the persons aged 16 and over.
_JOBS: tuple[tuple[object, ...], ...] = (
    (4110, 8680, 1, 52, 28_000.0, 35.0, 35.0),  # waiter: a listed occupation
    (4040, 8680, 1, 48, 32_000.0, 40.0, 45.0),  # bartender: listed
    (1021, 7380, 1, 52, 120_000.0, 45.0, 50.0),  # software developer: POCCU2 8
    (6050, 170, 1, 40, 25_000.0, 50.0, 55.0),  # farm worker: POCCU2 41
    (9800, 9670, 4, 52, 45_000.0, 50.0, 50.0),  # armed forces: POCCU2 52
    (10, 7380, 1, 52, 90_000.0, 50.0, 50.0),  # chief executive: EAP
    (2310, 7860, 1, 40, 50_000.0, 45.0, 0.0),  # teacher
    (4020, 8680, 1, 52, 30_000.0, 48.0, 50.0),  # cook
    (None, None, 6, None, 0.0, 0.0, 0.0),  # not in the labor force
)
_RAC1P = (1, 2, 6, 3, 8, 9, 1, 1, 2, 5, 4, 7)
_HISP = (1, 1, 1, 2, 1, 24, 1, 3, 1, 1)
_STATES = (6, 36, 48, 12)
#: Households 3 and 9 are one-person group quarters (TYPEHUGQ 2 and 3).
GROUP_QUARTERS = {3: 2, 9: 3}


def acs_person_rows(households: int = 48) -> pd.DataFrame:
    """ACS person rows: a reference adult, a spouse in two households of
    three, a child under 15 in one of four and a 15-year-old in one of ten."""

    records: list[dict[str, object]] = []
    adult = 0
    for household in range(1, households + 1):
        alone = household in GROUP_QUARTERS
        spouse = household % 3 != 0 and not alone
        reference_age = 25 + (household * 7) % 45
        members: list[tuple[int, bool, int, int, int]] = [
            (reference_age, household % 2 == 0, -1, -1, 1 if spouse else 7)
        ]
        if spouse:
            members.append((max(reference_age - 2, 18), household % 2 != 0, -1, -1, 1))
        if household % 4 == 0 and not alone:
            members.append(
                (3 + household % 12, household % 2 == 0, 1, 2 if spouse else -1, 7)
            )
        if household % 10 == 5 and not alone:
            members.append((15, household % 2 != 0, 1, 2 if spouse else -1, 7))
        for line, (age, female, parent1, parent2, marital) in enumerate(members, 1):
            index = len(records)
            row: dict[str, object] = {
                "person_id": index + 1,
                "person_household_id": household,
                "person_tax_unit_id": household,
                "person_spm_unit_id": household,
                "person_family_id": household,
                "person_marital_unit_id": household,
                "age": float(age),
                "AGEP": age,
                "is_female": female,
                "RAC1P": _RAC1P[index % len(_RAC1P)],
                "HISP": _HISP[index % len(_HISP)],
                "A_MARITL": marital,
                "A_LINENO": line,
                "PH_SEQ": household,
                "PEPAR1": parent1,
                "PEPAR2": parent2,
                "taxable_interest_income": 150.0 if index % 5 == 0 else 0.0,
                "social_security_retirement": 14_000.0 if age >= 65 else 0.0,
            }
            if age >= 16:
                occp, indp, esr, wkwn, wages, usual, reference = _JOBS[
                    adult % len(_JOBS)
                ]
                adult += 1
                row.update(
                    OCCP=occp,
                    INDP=indp,
                    ESR=esr,
                    WKWN=wkwn,
                    employment_income_before_lsr=wages,
                    weeks_worked=float(wkwn) if wkwn is not None else 0.0,
                    weekly_hours_worked_before_lsr=usual,
                    hours_worked_last_week=reference,
                )
            else:
                # The ACS universe blanks: WAGP from 15, ESR, OCCP, INDP and
                # WKWN from 16. Usual hours carry the under-15 completion.
                row.update(
                    OCCP=None,
                    INDP=None,
                    ESR=None,
                    WKWN=None,
                    employment_income_before_lsr=0.0 if age >= 15 else np.nan,
                    weeks_worked=np.nan,
                    weekly_hours_worked_before_lsr=0.0,
                    hours_worked_last_week=0.0,
                )
            records.append(row)
    person = pd.DataFrame.from_records(records)
    for column in ("OCCP", "INDP", "ESR", "WKWN"):
        person[column] = pd.to_numeric(person[column], errors="coerce")
    person.loc[7, "taxable_interest_income"] = np.nan
    jobs = crosswalk_acs_occupation_and_work_experience(person)
    # What the status-inputs stage writes on ACS rows: the occupation recode
    # and its FLSA flags, with is_military from ACS MIL. One cook reports
    # active duty and one armed-forces worker does not, so the staged flag
    # and the donor's occupation rule disagree once each way.
    person["detailed_occupation_recode"] = jobs["POCCU2"].to_numpy()
    person["detailed_industry_recode"] = jobs["WEIND"].to_numpy()
    person["major_industry_recode"] = jobs["WEMIND"].to_numpy()
    person["worked_last_year"] = jobs["WKSWORK"].to_numpy() > 0
    flags = us_flsa_occupation_flags(jobs["POCCU2"])
    for column in flags.columns:
        person[column] = flags[column].to_numpy(dtype=bool)
    cook = int(np.flatnonzero(person["OCCP"].eq(4020))[0])
    soldier = int(np.flatnonzero(person["OCCP"].eq(9800))[0])
    person.loc[cook, "is_military"] = True
    person.loc[soldier, "is_military"] = False
    return person


def acs_frame(households: int = 48, *, person: pd.DataFrame | None = None) -> Frame:
    """An ACS-only US frame with design weights large enough that the car-loan
    share falls below 1."""

    person = acs_person_rows(households) if person is None else person
    ids = np.arange(1, households + 1, dtype=np.int64)
    household = pd.DataFrame(
        {
            "household_id": ids,
            "state_fips": np.resize(np.asarray(_STATES), households),
            "TYPEHUGQ": [GROUP_QUARTERS.get(int(value), 1) for value in ids],
        }
    )
    return Frame(
        {
            "person": person,
            "household": household,
            "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
        },
        US_SCHEMA,
        {
            "household": Weights(
                np.linspace(800_000.0, 1_200_000.0, households), WeightKind.DESIGN
            )
        },
    )


def replace_table(frame: Frame, entity: str, table: pd.DataFrame) -> Frame:
    """``frame`` with one table replaced and the same weights."""

    return Frame(
        {
            name: table if name == entity else frame.table(name)
            for name in frame.entities
        },
        frame.schema,
        {name: frame.weights_for(name) for name in frame.weighted_entities},
    )


def with_person_values(frame: Frame, **columns: object) -> Frame:
    """``frame`` with person columns set (a scalar fills the column)."""

    person = frame.table("person").copy()
    for column, values in columns.items():
        person[column] = values
    return replace_table(frame, "person", person)


def tips_donor(n: int = 400) -> pd.DataFrame:
    """A SIPP tip donor table in the donor loader's columns."""

    rng = np.random.default_rng(11)
    tipped = rng.random(n) < 0.3
    return pd.DataFrame(
        {
            "employment_income": rng.uniform(15_000, 90_000, n),
            "age": rng.integers(18, 70, n).astype(float),
            "count_under_18": rng.integers(0, 3, n).astype(float),
            "count_under_6": rng.integers(0, 2, n).astype(float),
            "is_tipped_occupation": tipped.astype(float),
            "tip_income": np.where(
                tipped & (rng.random(n) < 0.8), rng.uniform(1_000, 12_000, n), 0.0
            ),
            "sipp_weight": rng.uniform(1, 5, n),
        }
    )


def org_donor(n: int = 300) -> pd.DataFrame:
    """A CPS ORG donor table in the donor loader's columns."""

    rng = np.random.default_rng(12)
    return pd.DataFrame(
        {
            "employment_income": rng.uniform(10_000, 150_000, n),
            "weekly_hours_worked": rng.uniform(20, 60, n),
            "age": rng.integers(18, 80, n),
            "is_female": rng.integers(0, 2, n),
            "is_hispanic": rng.integers(0, 2, n),
            "race_wbho": rng.integers(1, 5, n),
            "state_fips": np.resize(np.asarray(_STATES), n),
            "hourly_wage": rng.uniform(8, 80, n),
            "is_paid_hourly": rng.integers(0, 2, n),
            "sample_weight": rng.uniform(1, 5, n),
        }
    )


def scf_donor(n: int = 300) -> pd.DataFrame:
    """An SCF car-loan donor table in the donor loader's columns."""

    rng = np.random.default_rng(13)
    balance = np.where(rng.random(n) < 0.6, rng.uniform(5_000, 40_000, n), 0.0)
    return pd.DataFrame(
        {
            "age": rng.integers(20, 85, n).astype(float),
            "is_female": rng.integers(0, 2, n).astype(float),
            "cps_race": rng.choice([1, 2, 3, 4, 7], n).astype(float),
            "is_married": rng.integers(0, 2, n).astype(float),
            "own_children_in_household": rng.integers(0, 3, n).astype(float),
            "employment_income": rng.uniform(0, 150_000, n),
            "interest_dividend_income": rng.uniform(0, 5_000, n),
            "social_security_pension_income": rng.uniform(0, 30_000, n),
            "auto_loan_balance": balance,
            "auto_loan_interest": balance * rng.uniform(0.04, 0.09, n),
            "scf_weight": rng.uniform(1, 5, n),
        }
    )


__all__ = [name for name in globals() if not name.startswith("__")]

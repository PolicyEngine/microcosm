"""Person-level contribution patterns from the full 2022 SCF.

The IRA and Keogh questions cover new contributions in 2021. Main-job plans
report employee payments in 2022, with a prior amount for variable or stopped
payments. Only the proportions scale the ASEC total. No amount is aged.

The survey pools contributions across IRA and Keogh accounts. Exclude mixed
owners when the annual amount cannot be assigned. Split IRAs by balance
when both tax types are held. One type keeps the full amount even at zero
balance. Keogh and self-employed main-job payments go to the pension input.

Only two plans have details. Exclude incomplete responses and extra plans.
The receipt counts exclusions by rule. The public file reports partners and
contractors as self-employed. A rollover IRA counts as traditional.
The workplace inputs include employee payments to account plans such as
403(b) and 457 plans. The Roth share is a proxy within those payments.
Defined benefits and employer contributions are outside the measured total.

https://www.federalreserve.gov/econres/files/codebk2022.txt
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.joint_retirement import RETIREMENT_COLUMNS
from microcosm.build.us_runtime.scf_auto_loans import (
    fetch_scf_2022_full_extract,
    read_scf_2022_full_extract,
)

SCF_RETIREMENT_OUTPUT_COLUMNS = RETIREMENT_COLUMNS
_PERSON_FIELDS = (
    # Age, sex, main-job status, hours, weeks, detailed plan count, IRA flag,
    # IRA contribution, ownership flags, and corresponding account balances.
    (
        "x8022",
        "x8021",
        "x4106",
        "x4110",
        "x4111",
        "x4201",
        "x6791",
        "x6792",
        "x6444",
        "x6446",
        "x6447",
        "x3605",
        "x6551",
        "x6552",
        "x6553",
        "x6554",
    ),
    (
        "x104",
        "x103",
        "x4706",
        "x4710",
        "x4711",
        "x4801",
        "x6793",
        "x6794",
        "x6448",
        "x6450",
        "x6451",
        "x3615",
        "x6559",
        "x6560",
        "x6561",
        "x6562",
    ),
)
_PLAN_PREFIXES = (("x110", "x111"), ("x113", "x114"))
_PLAN_SUFFIXES = ("01", "40", "42", "43", "45", "46")
SCF_RETIREMENT_SOURCE_COLUMNS = tuple(
    dict.fromkeys(
        ("y1", "yy1", "x42001")
        + tuple(field for person in _PERSON_FIELDS for field in person)
        + tuple(
            prefix + suffix
            for prefixes in _PLAN_PREFIXES
            for prefix in prefixes
            for suffix in _PLAN_SUFFIXES
        )
    )
)
SCF_RETIREMENT_EXCLUSIONS = (
    "age_sex_or_weight",
    "main_job",
    "invalid_plan_count",
    "ira_answer",
    "plan_answer",
)
_DC_PLAN_TYPES = {2, 5, 6, 21, 22, 25}
_DB_PLAN_TYPES = {1, 7, 8, 30}


def _annual_amount(
    amount: float, frequency: float, hours: float, weeks: float
) -> float:
    """Annualize a payment only if its frequency is known."""

    if not np.isfinite(amount) or amount < 0:
        return np.nan
    fixed_multipliers = {4: 12.0, 5: 4.0, 6: 1.0, 8: 1.0, 11: 2.0, 12: 6.0, 31: 24.0}
    if frequency in fixed_multipliers:
        return amount * fixed_multipliers[frequency]
    if frequency in {2, 3, 18} and np.isfinite(weeks) and 0 < weeks <= 52:
        if frequency == 2:
            return amount * weeks
        if frequency == 3:
            return amount * weeks / 2
        if np.isfinite(hours) and 0 < hours <= 168:
            return amount * hours * weeks
    return np.nan


def _plan_amount(row: pd.Series, prefix: str, hours: float, weeks: float) -> float:
    kind, status = row[prefix + "01"], row[prefix + "40"]
    if kind in _DB_PLAN_TYPES or kind == 0:
        return 0.0
    if kind not in _DC_PLAN_TYPES or status not in {0, 1, 3, 5}:
        return np.nan
    if status in {0, 5}:
        return 0.0
    current = row[prefix + "42"]
    if status == 1 and current > 0:
        return _annual_amount(current, row[prefix + "43"], hours, weeks)
    previous = row[prefix + "45"]
    if previous > 0:
        return _annual_amount(previous, row[prefix + "46"], hours, weeks)
    return np.nan


def _ira_components(row: pd.Series, fields: tuple[str, ...]) -> np.ndarray:
    flag, amount = row[fields[6]], row[fields[7]]
    if flag in {0, 5}:
        return np.zeros(3)
    if flag != 1 or not np.isfinite(amount) or amount <= 0:
        return np.full(3, np.nan)
    flags = row[list(fields[8:12])].to_numpy(dtype=np.float64)
    if not np.isin(flags, [0, 1, 5]).all():
        return np.full(3, np.nan)
    owned = np.array([flags[0] == 1, flags[1] == 1 or flags[2] == 1, flags[3] == 1])
    if owned[2] and owned[:2].any():
        return np.full(3, np.nan)
    balances = row[list(fields[12:16])].to_numpy(dtype=np.float64)
    if not np.isfinite(balances).all() or (balances < -1).any():
        return np.full(3, np.nan)
    balances = np.maximum(balances, 0)
    masses = np.array([balances[0], balances[1] + balances[2], balances[3]]) * owned
    if owned.sum() == 1:
        shares = owned.astype(np.float64)
    elif masses.sum() > 0:
        shares = masses / masses.sum()
    else:
        return np.full(3, np.nan)
    # Return traditional IRA, Roth IRA, Keogh in leaf order.
    return amount * shares[[1, 0, 2]]


def extract_scf_retirement_donor(
    raw: pd.DataFrame, *, roth_dc_share: float = 0.15
) -> pd.DataFrame:
    """Keep one set of contributions for each usable person and implicate.

    All five public implicates are retained, each with X42001 / 5 weight.
    Positive donor vectors only are returned, for conditioning on CPS savers.
    Exclusion counts and the period/split limitations travel in ``attrs``.
    """

    if not np.isfinite(roth_dc_share) or not 0 <= roth_dc_share <= 1:
        raise ValueError("roth_dc_share must be between zero and one.")
    raw = raw.rename(columns=str.lower)
    missing = sorted(set(SCF_RETIREMENT_SOURCE_COLUMNS) - set(raw.columns))
    if missing:
        raise ValueError(f"SCF retirement source is missing columns: {missing}.")
    if raw[["y1", "yy1"]].isna().any().any() or raw[["y1", "yy1"]].duplicated().any():
        raise ValueError("SCF family/implicate keys must be unique and complete.")
    records = []
    excluded = dict.fromkeys(SCF_RETIREMENT_EXCLUSIONS, 0)
    people = 0
    for _, row in raw.iterrows():
        for person, fields in enumerate(_PERSON_FIELDS):
            age, sex, job, hours, weeks, plans = (row[field] for field in fields[:6])
            if person == 1 and age == 0:
                continue
            people += 1
            ira = _ira_components(row, fields)
            dc = sum(
                _plan_amount(row, prefix, hours, weeks)
                for prefix in _PLAN_PREFIXES[person]
            )
            # Each person counts once, under the first rule that applies.
            failed = {
                "age_sex_or_weight": not np.isfinite(age)
                or age <= 0
                or sex not in {1, 2}
                or not np.isfinite(row["x42001"])
                or row["x42001"] <= 0,
                "main_job": job not in {0, 1, 2},
                # The file describes at most two plans in detail.
                "invalid_plan_count": plans not in {0, 1, 2},
                "ira_answer": not np.isfinite(ira).all(),
                "plan_answer": not np.isfinite(dc),
            }
            rule = next((name for name, applies in failed.items() if applies), None)
            if rule is not None:
                excluded[rule] += 1
                continue
            se = ira[2] + (dc if job == 2 else 0.0)
            employer = dc if job != 2 else 0.0
            vector = np.array(
                [
                    employer * (1 - roth_dc_share),
                    employer * roth_dc_share,
                    ira[0],
                    ira[1],
                    se,
                ]
            )
            total = float(vector.sum())
            if total <= 0:
                continue
            records.append(
                dict(
                    donor_id=f"{int(row['y1'])}:{int(row['yy1'])}:{person}",
                    age=float(age),
                    is_female=sex == 2,
                    has_wages=job == 1,
                    has_self_employment=job == 2,
                    scf_weight=float(row["x42001"]) / 5,
                    total_contributions=total,
                    rank_value=total,
                    **dict(zip(SCF_RETIREMENT_OUTPUT_COLUMNS, vector, strict=True)),
                )
            )
    donor = pd.DataFrame.from_records(records)
    if donor.empty:
        raise ValueError(
            "SCF retirement donor has no usable positive contribution tuples."
        )
    donor.attrs["scf_retirement"] = {
        "survey_year": 2022,
        "ira_contribution_year": 2021,
        "workplace_contribution_period": "2022 with prior amounts for variable or stopped payments",
        "ira_tax_type_method": "balance shares for owners of both types",
        "ira_keogh_mixed_owners": "excluded when contributions are pooled",
        "roth_dc_share": roth_dc_share,
        "excluded_person_implicates": sum(excluded.values()),
        "excluded_person_implicates_by_rule": excluded,
        "source_person_implicates": people,
    }
    return donor


def load_scf_retirement_donor(
    *, roth_dc_share: float, full_extract: str | Path | None = None
) -> pd.DataFrame:
    """Use the same verified 2022 file and cache as the auto loan stage.

    ``full_extract`` names a local copy. It must match the same pin.
    """

    raw = read_scf_2022_full_extract(
        fetch_scf_2022_full_extract() if full_extract is None else full_extract,
        list(SCF_RETIREMENT_SOURCE_COLUMNS),
    )
    return extract_scf_retirement_donor(raw, roth_dc_share=roth_dc_share)

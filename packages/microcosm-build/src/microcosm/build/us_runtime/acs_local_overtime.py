"""The FLSA overtime premium and its ORG inputs on ACS rows (ACS local lane).

``fsla_overtime_premium`` reached the ACS local-area release missing on every
ACS row, and the reviewed-null fill gave it 0, so no ACS worker could take the
overtime deduction (tax years 2025 to 2028, P.L. 119-21; microcosm#1720). So
did the CPS ORG inputs the premium is derived from (``hourly_wage``,
``is_paid_hourly``, ``is_union_member_or_covered``) and the race and
Hispanic-origin inputs the ORG model reads (``cps_race``, ``is_hispanic``).

This fresh-build stage runs the donor release's own functions, unchanged, on
the ACS-only frame after the shared transfer and before pooling:

- **ORG model.** :func:`~microcosm.build.us_runtime.org_wages.impute_us_org_wages`
  draws ``hourly_wage`` and ``is_paid_hourly`` with the donor's weighted QRF
  on the pinned 2024 CPS ORG donor, assigns union coverage from the 2024 BLS
  state rates, and carries ``cps_race`` and ``is_hispanic``. Its CPS-named
  inputs come from the ACS rows' own items through the release predictor
  crosswalk, as the national build gives its ACS people: ``PRDTRACE`` and
  ``PRDTHSP`` from ``RAC1P`` and ``HISP``, and ``POCCU2``, ``WEIND``,
  ``WEMIND`` and ``WKSWORK`` from ``OCCP``, ``INDP`` and ``WKWN``. They exist
  for the call only and never reach the frame.
- **Premium.** :func:`~microcosm.build.us_runtime.org_wages.derive_flsa_overtime_premium`
  reads wages (native WAGP, whose blank under 15 reads as 0), usual weekly
  hours (WKHP and its completion), reference-week hours (from the shared
  transfer, so the stage runs after it), weeks worked (WKWN, whose blank under
  16 reads as 0), ``is_paid_hourly`` and the five occupation exemption flags.
  The flags are the ones the status-inputs stage wrote on the ACS rows
  (:mod:`~.acs_local_status_inputs`): ``is_military`` is ACS MIL == 1 there,
  where the donor reads a military occupation (POCCU2 52); the receipt
  records how often the two agree. The FLSA thresholds are policyengine-us's
  for the build period, as on the donor.
- **Null cells only.** A stored ACS value stands; donor rows are never seen.

The stage records a receipt and refuses only inputs the functions cannot
read.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_local_cps_predictors import (
    ACS_LOCAL_OBBBA_INPUTS_ISSUE,
    ACS_WAGES,
    ACS_WAGES_MINIMUM_AGE,
    ACS_WEEKS_WORKED,
    ACS_WEEKS_WORKED_MINIMUM_AGE,
    AcsLocalDonor,
    acs_cps_race_predictors,
    fill_missing_cells,
    json_ready,
    universe_amount,
    weighted_share,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_release_predictors import (
    crosswalk_acs_occupation_and_work_experience,
)
from microcosm.build.us_runtime.org_wages import (
    FLSA_OVERTIME_OCCUPATION_CODES,
    ORG_2024_DONOR_CONTENT_SHA256,
    ORG_PREDICTORS,
    US_ORG_WAGES_OUTPUT_COLUMNS,
    US_ORG_WAGES_STAGE_NAME,
    _flsa_policy,
    derive_flsa_overtime_premium,
    fetch_org_2024_donor,
    impute_us_org_wages,
    load_org_2024_donor,
    us_org_wages_summary,
)
from microcosm.frame import Frame
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "ACS_LOCAL_OVERTIME_COLUMNS",
    "ACS_LOCAL_OVERTIME_FLAG_COLUMNS",
    "ACS_LOCAL_OVERTIME_ISSUE",
    "ACS_LOCAL_OVERTIME_METHOD",
    "load_acs_local_overtime_donor",
    "with_acs_local_overtime",
]

ACS_LOCAL_OVERTIME_ISSUE = ACS_LOCAL_OBBBA_INPUTS_ISSUE
ACS_LOCAL_OVERTIME_METHOD = (
    "donor_impute_us_org_wages_and_derive_flsa_overtime_premium_on_acs_rows_"
    "missing_cells_only"
)
_PREMIUM = "fsla_overtime_premium"
#: The ORG family's outputs the ACS rows lack, in the donor's order.
ACS_LOCAL_OVERTIME_COLUMNS: tuple[str, ...] = (
    "cps_race",
    "is_hispanic",
    "hourly_wage",
    "is_paid_hourly",
    "is_union_member_or_covered",
    _PREMIUM,
)
#: The premium's exemption flags, which the status-inputs stage writes.
ACS_LOCAL_OVERTIME_FLAG_COLUMNS: tuple[str, ...] = (
    *FLSA_OVERTIME_OCCUPATION_CODES,
    "is_executive_administrative_professional",
)
_WAGES = ACS_WAGES
_WEEKS = ACS_WEEKS_WORKED
_USUAL_HOURS = "weekly_hours_worked_before_lsr"
_REFERENCE_HOURS = "hours_worked_last_week"
_WAGE_MINIMUM_AGE = ACS_WAGES_MINIMUM_AGE
_WEEKS_MINIMUM_AGE = ACS_WEEKS_WORKED_MINIMUM_AGE
_REQUIRED_PERSON_COLUMNS: tuple[str, ...] = (
    "person_household_id",
    "age",
    "is_female",
    _WAGES,
    _WEEKS,
    _USUAL_HOURS,
    _REFERENCE_HOURS,
    *ACS_LOCAL_OVERTIME_FLAG_COLUMNS,
)
_POLICY_FIELDS = (
    "hce_salary_threshold",
    "salary_basis_annual_threshold",
    "computer_salary_annual_threshold",
    "hours_threshold",
    "rate_multiplier",
)
#: The donor's own default, which the national build uses, whatever R1's
#: ``--n-estimators`` (the transfer passes' count): María's ruling of 2026-12-07.
_DEFAULT_N_ESTIMATORS = 100


def load_acs_local_overtime_donor(path: str | Path | None = None) -> AcsLocalDonor:
    """The donor release's CPS ORG donor, checked against its content pin.

    Args:
        path: A local copy of the donor file
            (``census_cps_org_2024_wages.csv.gz``). Without it, the canonical
            cache is read, and the file is built there from the twelve 2024
            Census basic-month files on first use
            (:func:`~.org_wages.fetch_org_2024_donor`).

    Returns:
        The donor table from the donor's loader, and its identity.

    Raises:
        ValueError: If the file's canonical content is not the pinned donor.
    """

    source = Path(path) if path is not None else fetch_org_2024_donor()
    table = load_org_2024_donor(
        source, expected_content_sha256=ORG_2024_DONOR_CONTENT_SHA256
    )
    return AcsLocalDonor(
        table,
        {
            "path": str(source.resolve()),
            "content_sha256": ORG_2024_DONOR_CONTENT_SHA256,
            "training_rows": len(table),
        },
    )


def _complete_amount(person: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(person[column], errors="coerce")
    if values.isna().any():
        raise ValueError(
            f"{int(values.isna().sum())} ACS person(s) have a blank {column}; "
            "the shared transfer and the hours completion must fill every ACS "
            f"row before this stage runs ({ACS_LOCAL_OVERTIME_ISSUE})."
        )
    return values.to_numpy(dtype=np.float64)


def _complete_flag(person: pd.DataFrame, column: str) -> np.ndarray:
    values = person[column]
    if values.isna().any() or not values.isin([0, 1]).all():
        raise ValueError(
            f"ACS {column} must be a complete boolean; the status-inputs stage "
            f"writes it on every ACS row first ({ACS_LOCAL_OVERTIME_ISSUE})."
        )
    return values.astype(bool).to_numpy(dtype=bool)


def _needs_fill(person: pd.DataFrame, column: str) -> bool:
    return column not in person or bool(person[column].isna().any())


def _flag_agreement(staged: np.ndarray, donor_rule: np.ndarray) -> dict[str, int]:
    return {
        "true_rows": int(staged.sum()),
        "both_rows": int((staged & donor_rule).sum()),
        "staged_only_rows": int((staged & ~donor_rule).sum()),
        "donor_rule_only_rows": int((~staged & donor_rule).sum()),
    }


def with_acs_local_overtime(
    frame: Frame,
    *,
    org_donor: pd.DataFrame,
    seed: int,
    time_period: int,
    donor_identity: Mapping[str, Any] | None = None,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
    policy: tuple[float, float, float, float, float] | None = None,
) -> tuple[Frame, dict[str, Any]]:
    """Fill the ACS rows' missing ORG inputs and FLSA overtime premium.

    Args:
        frame: The ACS-only frame after the shared transfer and the
            status-inputs stage, before pooling.
        org_donor: The donor table from :func:`load_acs_local_overtime_donor`.
        seed: The QRF seed, the staging seed.
        time_period: The build period, whose FLSA thresholds the premium
            reads.
        donor_identity: What the receipt records about the donor file.
        n_estimators: QRF trees; the donor's default unless a test sets it.
        policy: The FLSA thresholds as
            :func:`~.org_wages.derive_flsa_overtime_premium` takes them;
            ``None`` reads policyengine-us's for ``time_period``.

    Returns:
        The frame with filled cells, and a JSON-ready receipt: the model, its
        donor, the thresholds, the cells filled and kept, the blanks read as
        0, the staged flags' agreement with the donor's occupation rule, the
        weighted incidences and the donor's own summary (recorded, not
        graded).

    Raises:
        ValueError: If the frame is not US-schema, a required column is
            absent, or an input is blank where the functions need a value.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS overtime inputs require the US schema.")
    person = frame.table("person")
    missing = [column for column in _REQUIRED_PERSON_COLUMNS if column not in person]
    if missing:
        raise ValueError(
            f"ACS overtime inputs require person column(s) {missing}; they come "
            "from the native mapping, the status-inputs stage and the shared "
            f"transfer ({ACS_LOCAL_OVERTIME_ISSUE})."
        )
    wages, wage_blanks = universe_amount(person, _WAGES, minimum_age=_WAGE_MINIMUM_AGE)
    weeks, weeks_blanks = universe_amount(
        person, _WEEKS, minimum_age=_WEEKS_MINIMUM_AGE
    )
    usual_hours = _complete_amount(person, _USUAL_HOURS)
    reference_hours = _complete_amount(person, _REFERENCE_HOURS)
    flags = {
        column: _complete_flag(person, column)
        for column in ACS_LOCAL_OVERTIME_FLAG_COLUMNS
    }
    race = acs_cps_race_predictors(person)
    jobs = crosswalk_acs_occupation_and_work_experience(person)
    needs = {
        column: _needs_fill(person, column) for column in ACS_LOCAL_OVERTIME_COLUMNS
    }
    fit = any(needs.values())
    receipt: dict[str, Any] = {
        "issue": ACS_LOCAL_OVERTIME_ISSUE,
        "method": ACS_LOCAL_OVERTIME_METHOD,
        "spine": ACS_2024_1YR_SPINE,
        "seed": int(seed),
        "time_period": int(time_period),
        "model": {
            "stage": US_ORG_WAGES_STAGE_NAME,
            "functions": [
                "org_wages.impute_us_org_wages",
                "org_wages.derive_flsa_overtime_premium",
            ],
            "predictors": list(ORG_PREDICTORS),
            "crosswalk": {
                "PRDTRACE": "RAC1P via ACS_RAC1P_TO_CONSUMED_PRDTRACE",
                "PRDTHSP": "HISP: 1 is 0, 2-24 are 1",
                "POCCU2, WEIND, WEMIND, WKSWORK": (
                    "OCCP, INDP and WKWN via "
                    "crosswalk_acs_occupation_and_work_experience"
                ),
            },
            "n_estimators": int(n_estimators),
            "fitted": fit,
            "training_rows": len(org_donor),
        },
        "org_donor": dict(donor_identity or {}),
        "predictor_view": {
            "acs_persons": len(person),
            "wage_blank_under_15_rows": wage_blanks,
            "weeks_blank_under_16_rows": weeks_blanks,
            "hispanic_rows": int(race["PRDTHSP"].gt(0).sum()),
            "race_bin_rows": {
                str(code): int(count)
                for code, count in race["PRDTRACE"].value_counts().sort_index().items()
            },
        },
    }
    if not fit:
        receipt["columns"] = {
            column: {"filled_rows": 0, "preserved_rows": len(person)}
            for column in ACS_LOCAL_OVERTIME_COLUMNS
        }
        return frame, json_ready(receipt)

    view = frame.with_columns(
        "person",
        PRDTRACE=race["PRDTRACE"].to_numpy(),
        PRDTHSP=race["PRDTHSP"].to_numpy(),
        **{
            column: jobs[column].to_numpy()
            for column in ("POCCU2", "WEIND", "WEMIND", "WKSWORK")
        },
    )
    carried, drawn = impute_us_org_wages(
        view, org_donor, seed=int(seed), n_estimators=int(n_estimators)
    )
    del view
    derived = {
        "cps_race": carried["cps_race"].to_numpy(dtype=np.int16),
        "is_hispanic": carried["is_hispanic"].to_numpy(dtype=bool),
        "hourly_wage": drawn["hourly_wage"].to_numpy(dtype=np.float64),
        "is_paid_hourly": drawn["is_paid_hourly"].to_numpy(dtype=bool),
        "is_union_member_or_covered": drawn["is_union_member_or_covered"].to_numpy(
            dtype=bool
        ),
    }
    merged: dict[str, np.ndarray] = {}
    columns: dict[str, dict[str, int]] = {}
    for column, values in derived.items():
        merged[column], filled, preserved = fill_missing_cells(person, column, values)
        columns[column] = {"filled_rows": filled, "preserved_rows": preserved}
    resolved = tuple(policy) if policy is not None else _flsa_policy(int(time_period))
    premium = derive_flsa_overtime_premium(
        time_period=int(time_period),
        employment_income=wages,
        hours_worked_last_week=reference_hours,
        usual_weekly_hours=usual_hours,
        weeks_worked=weeks,
        is_paid_hourly=merged["is_paid_hourly"],
        has_never_worked=flags["has_never_worked"],
        is_military=flags["is_military"],
        is_executive_administrative_professional=flags[
            "is_executive_administrative_professional"
        ],
        is_farmer_fisher=flags["is_farmer_fisher"],
        is_computer_scientist=flags["is_computer_scientist"],
        policy=resolved,
    )
    merged[_PREMIUM], filled, preserved = fill_missing_cells(person, _PREMIUM, premium)
    columns[_PREMIUM] = {"filled_rows": filled, "preserved_rows": preserved}
    result = frame.with_columns(
        "person",
        **{
            column: merged[column]
            for column in merged
            if columns[column]["filled_rows"]
        },
    )

    final = result.table("person")
    weights = np.asarray(result.resolve_weights("person").values, dtype=np.float64)
    premium_values = pd.to_numeric(final[_PREMIUM], errors="coerce").to_numpy(
        dtype=np.float64
    )
    positive = premium_values > 0
    threshold_hours = float(resolved[3])
    usual_leg = positive & (usual_hours > threshold_hours)
    receipt["columns"] = columns
    receipt["policy"] = {
        "source": (
            "given"
            if policy is not None
            else f"policyengine-us gov.irs.income.exemption.overtime at {int(time_period)}-01-01"
        ),
        **dict(zip(_POLICY_FIELDS, (float(value) for value in resolved), strict=True)),
    }
    receipt["exemption_flags"] = {
        "source": "acs_local_status_inputs",
        "agreement_with_donor_occupation_rule": {
            column: _flag_agreement(flags[column], carried[column].to_numpy(dtype=bool))
            for column in ACS_LOCAL_OVERTIME_FLAG_COLUMNS
        },
    }
    receipt["outcome"] = {
        "paid_hourly_weighted_share": weighted_share(
            weights, final["is_paid_hourly"].astype(bool).to_numpy()
        ),
        "union_weighted_share": weighted_share(
            weights, final["is_union_member_or_covered"].astype(bool).to_numpy()
        ),
        "hourly_wage_positive_weighted_share": weighted_share(
            weights,
            pd.to_numeric(final["hourly_wage"], errors="coerce").to_numpy() > 0,
        ),
        "premium_positive_rows": int(positive.sum()),
        "premium_positive_weighted_share": weighted_share(weights, positive),
        "premium_weighted_total": float(
            (weights * np.nan_to_num(premium_values)).sum()
        ),
        "premium_positive_usual_hours_leg_rows": int(usual_leg.sum()),
        "premium_positive_reference_week_leg_rows": int((positive & ~usual_leg).sum()),
        "donor_summary": (
            us_org_wages_summary(result)
            if all(column in final for column in US_ORG_WAGES_OUTPUT_COLUMNS)
            else None
        ),
    }
    return result, json_ready(receipt)

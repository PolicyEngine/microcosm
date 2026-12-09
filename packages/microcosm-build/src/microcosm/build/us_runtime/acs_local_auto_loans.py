"""Car-loan amounts and qualified car-loan interest of ACS households.

``qualified_passenger_vehicle_loan_interest`` reached the ACS local-area
release missing on every ACS household, and the reviewed-null fill gave it 0,
so no ACS tax unit could take the car-loan interest deduction (tax years 2025
to 2028, P.L. 119-21; microcosm#1720). So did the two SCF amounts it is
derived from, ``auto_loan_balance`` and ``auto_loan_interest``. The ACS has no
loan item.

This fresh-build stage runs the donor release's own functions, unchanged, on
the ACS-only frame before pooling:

- **SCF model.** :func:`~microcosm.build.us_runtime.scf_auto_loans.impute_us_scf_auto_loans`
  draws the balance and the interest jointly, once per household, with the
  donor's weighted QRF on the pinned SCF 2022 summary and full extracts. It
  reads the household's reference person under the donor's SCF rule (age,
  sex, ``A_MARITL``, ``A_LINENO``, and the ``PH_SEQ``/``PEPAR1``/``PEPAR2``
  pointers the ACS loader synthesizes for own children) and the household's
  wages, interest and dividends, and Social Security and pensions. Race and
  Hispanic origin (``PRDTRACE``, ``PRDTHSP``) come from ACS ``RAC1P`` and
  ``HISP`` through the release predictor crosswalk's maps, for the call only.
- **Qualified interest.** :func:`~microcosm.build.us_runtime.scf_auto_loans.qualified_auto_loan_interest_proxy`
  scales the drawn interest by one share: 6 million qualifying loans a year
  over the weighted households with positive interest, capped at 1. Here the
  share is computed on the ACS rows' own design weights (WGTP, the ACS-only
  frame at national scale before pooling; María's ruling of 2026-12-07),
  while donor rows keep the donor release's own share. When the donor release
  is given, the receipt records its share and what it would give beside the
  applied one.
- **Null cells only.** A stored ACS value stands; donor rows are never seen.

The stage records a receipt and refuses only inputs the functions cannot
read. Transferred income components the model sums are read as the donor
reads them, a blank as 0; the receipt counts such blanks.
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
    AcsLocalDonor,
    acs_cps_race_predictors,
    fill_missing_cells,
    json_ready,
    universe_amount,
    weighted_share,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.scf_auto_loans import (
    _RECIPIENT_INTEREST_DIVIDEND_COLUMNS,
    _RECIPIENT_SS_PENSION_COLUMNS,
    QUALIFIED_AUTO_LOAN_ANNUAL_ISSUANCE_TARGET,
    SCF_2022_FULL_EXTRACT_MEMBER_SHA256,
    US_SCF_AUTO_LOAN_OUTPUT_COLUMNS,
    fetch_scf_2022_full_extract,
    impute_us_scf_auto_loans,
    load_scf_2022_auto_loan_donor,
    qualified_auto_loan_interest_proxy,
    us_scf_auto_loans_summary,
)
from microcosm.build.us_runtime.scf_wealth import (
    SCF_WEALTH_PREDICTORS,
    fetch_scf_2022_summary_extract,
    require_pinned_scf_2022_summary_extract,
)
from microcosm.frame import Frame
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "ACS_LOCAL_AUTO_LOANS_COLUMNS",
    "ACS_LOCAL_AUTO_LOANS_ISSUE",
    "ACS_LOCAL_AUTO_LOANS_METHOD",
    "ACS_LOCAL_AUTO_LOANS_SHARE_BASIS",
    "load_acs_local_auto_loans_donor",
    "with_acs_local_auto_loans",
]

ACS_LOCAL_AUTO_LOANS_ISSUE = ACS_LOCAL_OBBBA_INPUTS_ISSUE
ACS_LOCAL_AUTO_LOANS_METHOD = (
    "donor_impute_us_scf_auto_loans_and_qualified_interest_proxy_on_acs_"
    "households_missing_cells_only"
)
#: ``("auto_loan_balance", "auto_loan_interest",
#: "qualified_passenger_vehicle_loan_interest")``, household columns.
ACS_LOCAL_AUTO_LOANS_COLUMNS: tuple[str, ...] = US_SCF_AUTO_LOAN_OUTPUT_COLUMNS
_BALANCE, _INTEREST, _QUALIFIED = ACS_LOCAL_AUTO_LOANS_COLUMNS
#: Where the qualified-interest share is computed (María's ruling of
#: 2026-12-07).
ACS_LOCAL_AUTO_LOANS_SHARE_BASIS = "acs_rows_own_design_weights"
_SHARE_RULING = (
    "María's ruling of 2026-12-07: the ACS rows' own design weights, not the "
    "donor release's share, which the receipt records beside it"
)
_WAGES = ACS_WAGES
_WAGE_MINIMUM_AGE = ACS_WAGES_MINIMUM_AGE
_REQUIRED_PERSON_COLUMNS: tuple[str, ...] = (
    "person_household_id",
    "age",
    "is_female",
    "A_MARITL",
    "A_LINENO",
    "PH_SEQ",
    "PEPAR1",
    "PEPAR2",
    _WAGES,
)
_INCOME_COMPONENTS: tuple[str, ...] = (
    *_RECIPIENT_INTEREST_DIVIDEND_COLUMNS,
    *_RECIPIENT_SS_PENSION_COLUMNS,
)
#: ACS group quarters (TYPEHUGQ 2 institutional, 3 noninstitutional).
_GROUP_QUARTERS_TYPES = (2, 3)
#: The donor's own default, which the national build uses, whatever R1's
#: ``--n-estimators`` (the transfer passes' count): María's ruling of 2026-12-07.
_DEFAULT_N_ESTIMATORS = 100


def load_acs_local_auto_loans_donor(
    summary_extract: str | Path | None = None,
    full_extract: str | Path | None = None,
) -> AcsLocalDonor:
    """The donor release's SCF auto-loan donor, checked against its pins.

    Args:
        summary_extract: A local copy of the SCF 2022 summary-extract member
            (``rscfp2022.dta``); any pinned member. Without it, the canonical
            cache is read, fetching the current reissue there on first use.
        full_extract: A local copy of the SCF 2022 full-extract member
            (``p22i6.dta``). Without it, the canonical cache is read,
            fetching it there on first use.

    Returns:
        The joined donor table from the donor's loader, and its identity.

    Raises:
        ValueError: If either file is not a pinned member.
    """

    summary_path = (
        Path(summary_extract)
        if summary_extract is not None
        else fetch_scf_2022_summary_extract()
    )
    summary_sha256 = require_pinned_scf_2022_summary_extract(
        summary_path, require_current=summary_extract is None
    )
    full_path = (
        Path(full_extract)
        if full_extract is not None
        else fetch_scf_2022_full_extract()
    )
    table = load_scf_2022_auto_loan_donor(
        summary_path,
        full_path,
        expected_summary_member_sha256=summary_sha256,
        expected_full_member_sha256=SCF_2022_FULL_EXTRACT_MEMBER_SHA256,
    )
    return AcsLocalDonor(
        table,
        {
            "summary_extract": {
                "path": str(summary_path.resolve()),
                "member_sha256": summary_sha256,
            },
            "full_extract": {
                "path": str(full_path.resolve()),
                "member_sha256": SCF_2022_FULL_EXTRACT_MEMBER_SHA256,
            },
            "training_rows": len(table),
        },
    )


def _needs_fill(table: pd.DataFrame, column: str) -> bool:
    return column not in table or bool(table[column].isna().any())


def _household_values(table: pd.DataFrame, column: str) -> np.ndarray:
    return (
        pd.to_numeric(table[column], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )


def _donor_release_share(donor_release: Frame, interest_total: float) -> dict[str, Any]:
    """The share the donor release applied, read back from its own columns.

    The donor's qualified interest is its drawn interest times one share, so
    the ratio of the two weighted totals is that share whatever the weights.
    """

    household = donor_release.table("household")
    if _INTEREST not in household or _QUALIFIED not in household:
        return {"available": False}
    weights = np.asarray(
        donor_release.weights_for("household").values, dtype=np.float64
    )
    interest = _household_values(household, _INTEREST)
    qualified = _household_values(household, _QUALIFIED)
    donor_interest_total = float((weights * interest).sum())
    applied = (
        float((weights * qualified).sum()) / donor_interest_total
        if donor_interest_total > 0
        else 0.0
    )
    positive_mass = float(weights[interest > 0].sum())
    return {
        "available": True,
        "applied_share": applied,
        "positive_interest_weighted_households": positive_mass,
        "share_on_its_current_weights": (
            min(QUALIFIED_AUTO_LOAN_ANNUAL_ISSUANCE_TARGET / positive_mass, 1.0)
            if positive_mass > 0
            else 0.0
        ),
        "acs_qualified_weighted_total_at_this_share": applied * interest_total,
    }


def with_acs_local_auto_loans(
    frame: Frame,
    *,
    scf_donor: pd.DataFrame,
    seed: int,
    donor_identity: Mapping[str, Any] | None = None,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
    donor_release: Frame | None = None,
) -> tuple[Frame, dict[str, Any]]:
    """Fill the ACS households' missing car-loan amounts and qualified interest.

    Args:
        frame: The ACS-only frame after the shared transfer, before pooling;
            its household weights are the ACS design weights.
        scf_donor: The donor table from :func:`load_acs_local_auto_loans_donor`.
        seed: The QRF seed, the staging seed.
        donor_identity: What the receipt records about the donor files.
        n_estimators: QRF trees; the donor's default unless a test sets it.
        donor_release: The donor release frame, read only to record the share
            it applied beside the one applied here.

    Returns:
        The frame with filled household cells, and a JSON-ready receipt: the
        model, its donor, the share and its basis, the cells filled and kept,
        the blanks read as 0, the weighted totals and the donor's own summary
        (recorded, not graded).

    Raises:
        ValueError: If the frame is not US-schema, a required column is
            absent, a wage blank sits in WAGP's universe (15+), or race or
            Hispanic origin is blank or unknown.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS car-loan inputs require the US schema.")
    person = frame.table("person")
    household = frame.table("household")
    missing = [column for column in _REQUIRED_PERSON_COLUMNS if column not in person]
    if missing:
        raise ValueError(
            f"ACS car-loan inputs require person column(s) {missing}; the ACS "
            f"loader and the native mapping write them ({ACS_LOCAL_AUTO_LOANS_ISSUE})."
        )
    _, wage_blanks = universe_amount(person, _WAGES, minimum_age=_WAGE_MINIMUM_AGE)
    race = acs_cps_race_predictors(person)
    needs = {
        column: _needs_fill(household, column)
        for column in ACS_LOCAL_AUTO_LOANS_COLUMNS
    }
    fit = needs[_BALANCE] or needs[_INTEREST]
    receipt: dict[str, Any] = {
        "issue": ACS_LOCAL_AUTO_LOANS_ISSUE,
        "method": ACS_LOCAL_AUTO_LOANS_METHOD,
        "spine": ACS_2024_1YR_SPINE,
        "seed": int(seed),
        "model": {
            "stage": "scf_auto_loans",
            "functions": [
                "scf_auto_loans.impute_us_scf_auto_loans",
                "scf_auto_loans.qualified_auto_loan_interest_proxy",
            ],
            "predictors": list(SCF_WEALTH_PREDICTORS),
            "crosswalk": {
                "PRDTRACE": "RAC1P via ACS_RAC1P_TO_CONSUMED_PRDTRACE",
                "PRDTHSP": "HISP: 1 is 0, 2-24 are 1",
            },
            "n_estimators": int(n_estimators),
            "fitted": fit,
            "training_rows": len(scf_donor),
        },
        "scf_donor": dict(donor_identity or {}),
        "predictor_view": {
            "acs_households": len(household),
            "acs_persons": len(person),
            "wage_blank_under_15_rows": wage_blanks,
            "income_components_absent": [
                column for column in _INCOME_COMPONENTS if column not in person
            ],
            "income_component_blank_rows_read_as_zero": {
                column: int(pd.to_numeric(person[column], errors="coerce").isna().sum())
                for column in _INCOME_COMPONENTS
                if column in person
            },
        },
    }
    if not any(needs.values()):
        receipt["columns"] = {
            column: {"filled_rows": 0, "preserved_rows": len(household)}
            for column in ACS_LOCAL_AUTO_LOANS_COLUMNS
        }
        return frame, json_ready(receipt)

    merged: dict[str, np.ndarray] = {}
    columns: dict[str, dict[str, int]] = {}
    if fit:
        view = frame.with_columns(
            "person",
            PRDTRACE=race["PRDTRACE"].to_numpy(),
            PRDTHSP=race["PRDTHSP"].to_numpy(),
        )
        drawn = impute_us_scf_auto_loans(
            view, scf_donor, seed=int(seed), n_estimators=int(n_estimators)
        )
        del view
        for column in (_BALANCE, _INTEREST):
            merged[column], filled, preserved = fill_missing_cells(
                household, column, drawn[column].to_numpy(dtype=np.float64)
            )
            columns[column] = {"filled_rows": filled, "preserved_rows": preserved}
    else:
        for column in (_BALANCE, _INTEREST):
            merged[column] = _household_values(household, column)
            columns[column] = {"filled_rows": 0, "preserved_rows": len(household)}
    weights = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    qualified, share = qualified_auto_loan_interest_proxy(merged[_INTEREST], weights)
    merged[_QUALIFIED], filled, preserved = fill_missing_cells(
        household, _QUALIFIED, qualified
    )
    columns[_QUALIFIED] = {"filled_rows": filled, "preserved_rows": preserved}
    result = frame.with_columns(
        "household",
        **{
            column: merged[column]
            for column in merged
            if columns[column]["filled_rows"]
        },
    )

    final = result.table("household")
    interest = _household_values(final, _INTEREST)
    positive = interest > 0
    interest_total = float((weights * interest).sum())
    receipt["columns"] = columns
    receipt["qualified_share"] = {
        "basis": ACS_LOCAL_AUTO_LOANS_SHARE_BASIS,
        "ruling": _SHARE_RULING,
        "annual_issuance_target": QUALIFIED_AUTO_LOAN_ANNUAL_ISSUANCE_TARGET,
        "positive_interest_weighted_households": float(weights[positive].sum()),
        "applied_share": float(share),
        "donor_release": (
            _donor_release_share(donor_release, interest_total)
            if donor_release is not None
            else None
        ),
    }
    group_quarters = (
        pd.to_numeric(final["TYPEHUGQ"], errors="coerce").isin(_GROUP_QUARTERS_TYPES)
        if "TYPEHUGQ" in final
        else None
    )
    receipt["outcome"] = {
        "interest_positive_households": int(positive.sum()),
        "interest_positive_weighted_share": weighted_share(weights, positive),
        "group_quarters_interest_positive_households": (
            int((positive & group_quarters.to_numpy(dtype=bool)).sum())
            if group_quarters is not None
            else None
        ),
        "balance_weighted_total": float(
            (weights * _household_values(final, _BALANCE)).sum()
        ),
        "interest_weighted_total": interest_total,
        "qualified_weighted_total": float(
            (weights * _household_values(final, _QUALIFIED)).sum()
        ),
        "donor_summary": us_scf_auto_loans_summary(result),
    }
    return result, json_ready(receipt)

"""Tip income and the Treasury tipped-occupation code of ACS rows.

``tip_income`` and ``treasury_tipped_occupation_code`` reached the ACS
local-area release missing on every ACS row, and the reviewed-null fill gave
both 0, so no ACS worker could take the tip deduction (tax years 2025 to 2028,
P.L. 119-21; microcosm#1720). ACS WAGP includes tips but does not separate
them.

This fresh-build stage runs the donor release's own SIPP model,
:func:`~microcosm.build.us_runtime.sipp_tips.impute_us_sipp_tips`, unchanged,
on the ACS-only frame before pooling, as the national build runs it on its
ACS people:

- **Predictors.** Wages (native WAGP, whose blank under 15 reads as 0), age,
  the household's persons under 18 and under 6, and whether the detailed
  Census occupation is on the Treasury list. The occupation code is ACS OCCP
  through the release predictor crosswalk (``PEIOOCC``; a blank OCCP is the
  CPS not-in-universe code -1, which no list names).
- **Outputs.** ``tip_income`` is the model's non-negative QRF draw, and the
  Treasury code is the donor's map of the same occupation code. The
  deduction needs both: tips count only in a listed occupation.
- **Donor.** The pinned SIPP 2023 slim extract the donor release reads,
  through the donor's loader (:func:`load_acs_local_tips_donor`).
- **Null cells only.** A stored ACS value stands; donor rows are never seen.

Tips stay inside wages, as on donor rows: ``tip_income`` is the tipped part
of ``employment_income``. policyengine-us's Florida School Readiness income
counts ``employment_income`` and ``tip_income`` from October 2025, so it
counts tips twice on ACS rows as it already does on donor rows (CPS ASEC
wages include tips too). The stage records a receipt and refuses only inputs
the model cannot read.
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
    fill_missing_cells,
    json_ready,
    universe_amount,
    weighted_share,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.acs_release_predictors import (
    crosswalk_acs_occupation_and_work_experience,
)
from microcosm.build.us_runtime.sipp_tips import (
    SIPP_2023_TIP_DONOR_DOWNLOAD_REVISION,
    SIPP_2023_TIP_DONOR_REVISION,
    SIPP_2023_TIP_DONOR_SHA256,
    SIPP_TIP_PREDICTORS,
    US_SIPP_TIPS_OUTPUT_COLUMNS,
    US_SIPP_TIPS_STAGE_NAME,
    derive_treasury_tipped_occupation_code,
    fetch_sipp_2023_tip_donor,
    impute_us_sipp_tips,
    load_sipp_2023_tip_donor,
    us_sipp_tips_summary,
)
from microcosm.frame import Frame
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "ACS_LOCAL_TIPS_COLUMNS",
    "ACS_LOCAL_TIPS_ISSUE",
    "ACS_LOCAL_TIPS_METHOD",
    "load_acs_local_tips_donor",
    "with_acs_local_tips",
]

ACS_LOCAL_TIPS_ISSUE = ACS_LOCAL_OBBBA_INPUTS_ISSUE
ACS_LOCAL_TIPS_METHOD = "donor_impute_us_sipp_tips_on_acs_rows_missing_cells_only"
#: ``("tip_income", "treasury_tipped_occupation_code")``.
ACS_LOCAL_TIPS_COLUMNS: tuple[str, ...] = US_SIPP_TIPS_OUTPUT_COLUMNS
_TIPS, _CODE = ACS_LOCAL_TIPS_COLUMNS
_WAGES = ACS_WAGES
_WAGE_MINIMUM_AGE = ACS_WAGES_MINIMUM_AGE
#: The CPS not-in-universe occupation code the crosswalk gives a blank OCCP.
_OCCUPATION_NIU = -1
#: The donor's own default, which the national build uses, whatever R1's
#: ``--n-estimators`` (the transfer passes' count): María's ruling of 2026-12-07.
_DEFAULT_N_ESTIMATORS = 100


def load_acs_local_tips_donor(path: str | Path | None = None) -> AcsLocalDonor:
    """The donor release's SIPP tip donor, checked against its pin.

    Args:
        path: A local copy of the pinned SIPP 2023 slim extract. Without it,
            the canonical cache is read, and the file is fetched there on
            first use (:func:`~.sipp_tips.fetch_sipp_2023_tip_donor`).

    Returns:
        The donor table from the donor's loader, and its identity.

    Raises:
        ValueError: If the file is not the pinned extract.
    """

    source = Path(path) if path is not None else fetch_sipp_2023_tip_donor()
    table = load_sipp_2023_tip_donor(source, expected_sha256=SIPP_2023_TIP_DONOR_SHA256)
    return AcsLocalDonor(
        table,
        {
            "path": str(source.resolve()),
            "sha256": SIPP_2023_TIP_DONOR_SHA256,
            "revision": SIPP_2023_TIP_DONOR_REVISION,
            "download_revision": SIPP_2023_TIP_DONOR_DOWNLOAD_REVISION,
            "training_rows": len(table),
        },
    )


def _model_view(person: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """The person columns the SIPP model reads, and the wage blanks read as 0.

    Raises:
        ValueError: If a column is missing, a wage blank sits in WAGP's
            universe (15+), or OCCP, INDP, WKWN or ESR break the crosswalk.
    """

    missing = [
        column
        for column in ("person_household_id", "age", _WAGES)
        if column not in person
    ]
    if missing:
        raise ValueError(
            f"ACS tips require person column(s) {missing} ({ACS_LOCAL_TIPS_ISSUE})."
        )
    wages, wage_blanks = universe_amount(person, _WAGES, minimum_age=_WAGE_MINIMUM_AGE)
    jobs = crosswalk_acs_occupation_and_work_experience(person)
    view = pd.DataFrame(index=person.index)
    view["person_household_id"] = person["person_household_id"].to_numpy()
    view[_WAGES] = wages
    view["age"] = pd.to_numeric(person["age"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    view["PEIOOCC"] = jobs["PEIOOCC"].to_numpy()
    return view, wage_blanks


def _needs_fill(person: pd.DataFrame, column: str) -> bool:
    return column not in person or bool(person[column].isna().any())


def with_acs_local_tips(
    frame: Frame,
    *,
    sipp_donor: pd.DataFrame,
    seed: int,
    donor_identity: Mapping[str, Any] | None = None,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
) -> tuple[Frame, dict[str, Any]]:
    """Fill missing ACS ``tip_income`` and ``treasury_tipped_occupation_code``.

    Args:
        frame: The ACS-only frame (every row an ACS row), before pooling.
        sipp_donor: The donor table from :func:`load_acs_local_tips_donor`.
        seed: The QRF seed, the staging seed.
        donor_identity: What the receipt records about the donor file.
        n_estimators: QRF trees; the donor's default unless a test sets it.

    Returns:
        The frame with filled cells, and a JSON-ready receipt: the model, its
        donor, the cells filled and kept, the wage blanks read as 0, the
        persons in a listed occupation and with positive tips, and the
        donor's own incidence summary with its plausibility bands (recorded,
        not graded).

    Raises:
        ValueError: If the frame is not US-schema or the model cannot read an
            input (see :func:`_model_view`).
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("ACS tips require the US schema.")
    person = frame.table("person")
    view, wage_blanks = _model_view(person)
    fit = _needs_fill(person, _TIPS)
    refill_code = _needs_fill(person, _CODE)
    receipt: dict[str, Any] = {
        "issue": ACS_LOCAL_TIPS_ISSUE,
        "method": ACS_LOCAL_TIPS_METHOD,
        "spine": ACS_2024_1YR_SPINE,
        "seed": int(seed),
        "model": {
            "stage": US_SIPP_TIPS_STAGE_NAME,
            "function": "sipp_tips.impute_us_sipp_tips",
            "predictors": list(SIPP_TIP_PREDICTORS),
            "occupation_source": "OCCP via crosswalk_acs_occupation_and_work_experience",
            "n_estimators": int(n_estimators),
            "fitted": fit,
            "training_rows": len(sipp_donor),
        },
        "sipp_donor": dict(donor_identity or {}),
        "predictor_view": {
            "acs_persons": len(person),
            "wage_blank_under_15_rows": wage_blanks,
            "occupation_blank_rows": int(view["PEIOOCC"].eq(_OCCUPATION_NIU).sum()),
        },
    }
    if not (fit or refill_code):
        receipt["columns"] = {
            column: {"filled_rows": 0, "preserved_rows": len(person)}
            for column in ACS_LOCAL_TIPS_COLUMNS
        }
        return frame, json_ready(receipt)

    if fit:
        imputed = impute_us_sipp_tips(
            view, sipp_donor, seed=int(seed), n_estimators=int(n_estimators)
        )
        derived = {
            _TIPS: imputed[_TIPS].to_numpy(dtype=np.float64),
            _CODE: imputed[_CODE].to_numpy(dtype=np.int16),
        }
    else:
        derived = {
            _CODE: derive_treasury_tipped_occupation_code(view["PEIOOCC"]).astype(
                np.int16
            )
        }
    merged: dict[str, np.ndarray] = {}
    columns: dict[str, dict[str, int]] = {}
    for column in ACS_LOCAL_TIPS_COLUMNS:
        if column not in derived:
            columns[column] = {"filled_rows": 0, "preserved_rows": len(person)}
            continue
        merged[column], filled, preserved = fill_missing_cells(
            person, column, derived[column]
        )
        columns[column] = {"filled_rows": filled, "preserved_rows": preserved}
    result = frame.with_columns("person", **merged)

    final = result.table("person")
    tips = pd.to_numeric(final[_TIPS], errors="coerce").to_numpy(dtype=np.float64)
    listed = pd.to_numeric(final[_CODE], errors="coerce").to_numpy() > 0
    positive = tips > 0
    weights = np.asarray(result.resolve_weights("person").values, dtype=np.float64)
    receipt["columns"] = columns
    receipt["predictor_view"]["listed_occupation_rows"] = int(listed.sum())
    receipt["outcome"] = {
        "tip_positive_rows": int(positive.sum()),
        "tip_positive_weighted_share": weighted_share(weights, positive),
        "listed_occupation_weighted_share": weighted_share(weights, listed),
        "tip_positive_outside_listed_rows": int((positive & ~listed).sum()),
        "tip_weighted_total": float((weights * tips).sum()),
        "donor_summary": us_sipp_tips_summary(result),
    }
    return result, json_ready(receipt)

"""CPS ASEC variables carried into PolicyEngine leaf inputs.

This stage translates raw CPS ASEC value columns already present on the
source spine into PolicyEngine input leaves needed by downstream donor stages.
It intentionally does not emit PolicyEngine formula-owned totals such as
``dividend_income`` or ``social_security``.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.alimony import (
    US_ASEC_OTHER_INCOME_OUTPUT_COLUMNS,
    derive_us_alimony_from_asec,
)
from microcosm.build.us_runtime.asec_census_person_columns import (
    asec_outside_interest_dollars,
)
from microcosm.build.us_runtime.pension_source import (
    asec_federal_pension_from_public,
    split_asec_pensions_public_private,
    validate_federal_pension,
)
from microcosm.build.us_runtime.public_assistance_type_source import (
    PAW_TYPE_TANF_CODES,
    fill_asec_public_assistance_type_source,
)
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

__all__ = [
    "CPS_CARRIED_FORMULA_OWNED_COLUMNS",
    "CPS_CARRIED_PERSON_INPUTS",
    "CPS_CARRIED_SPM_UNIT_INPUTS",
    "CPS_REPORTED_SNAP_RAW_COLUMN",
    "CPS_REPORTED_SUBSIDIZED_MARKETPLACE_RAW_COLUMN",
    "CPS_REPORTED_TANF_AMOUNT_RAW_COLUMN",
    "CPS_REPORTED_TANF_TYPE_RAW_COLUMN",
    "CPS_REPORTED_UNSUBSIDIZED_MARKETPLACE_RAW_COLUMN",
    "CPS_REPORTED_WIC_RAW_COLUMN",
    "US_REPORTED_COVERAGE_PERSON_INPUTS",
    "WIC_CARRIER_ADJUDICATION_URL",
    "derive_us_cps_carried_inputs",
    "reported_snap_receipt_by_spm_unit",
    "reported_subsidized_marketplace_coverage_at_interview",
    "reported_tanf_enrollment_by_spm_unit",
    "reported_unsubsidized_marketplace_coverage_at_interview",
    "reported_wic_receipt_carrier",
]

TAXABLE_INTEREST_FRACTION = 0.680
QUALIFIED_DIVIDEND_FRACTION = 0.448
TAXABLE_PENSION_FRACTION = 0.590
LONG_TERM_CAPITAL_GAIN_FRACTION = 0.880
CPS_REPORTED_SNAP_RAW_COLUMN = "SPM_SNAPSUB"
CPS_REPORTED_SUBSIDIZED_MARKETPLACE_RAW_COLUMN = "NOW_MRKS"
CPS_REPORTED_UNSUBSIDIZED_MARKETPLACE_RAW_COLUMN = "NOW_MRKUN"
CPS_REPORTED_TANF_AMOUNT_RAW_COLUMN = "PAW_VAL"
CPS_REPORTED_TANF_TYPE_RAW_COLUMN = "PAW_TYP"
CPS_REPORTED_WIC_RAW_COLUMN = "WICYN"
WIC_CARRIER_ADJUDICATION_URL = (
    "https://github.com/PolicyEngine/microcosm/issues/591#issuecomment-5160668979"
)

# The nine reported-coverage person inputs _fill_health_coverage_inputs derives
# from the ASEC NOW_* at-interview recodes (microcosm #720).
US_REPORTED_COVERAGE_PERSON_INPUTS: tuple[str, ...] = (
    "has_champva_health_coverage_at_interview",
    "has_esi",
    "has_indian_health_service_coverage_at_interview",
    "has_marketplace_health_coverage_at_interview",
    "has_medicaid_health_coverage_at_interview",
    "has_non_marketplace_direct_purchase_health_coverage_at_interview",
    "has_other_means_tested_health_coverage_at_interview",
    "has_tricare_health_coverage_at_interview",
    "has_va_health_coverage_at_interview",
)

CPS_CARRIED_FORMULA_OWNED_COLUMNS = frozenset(
    {
        "capital_gains",
        "dividend_income",
        "employment_income",
        "interest_income",
        "long_term_capital_gains",
        "ordinary_dividend_income",
        "self_employment_income",
        "social_security",
        "taxable_pension_income",
    }
)

CPS_CARRIED_PERSON_INPUTS = frozenset(
    {
        "age",
        "employment_income_before_lsr",
        "self_employment_income_before_lsr",
        "taxable_interest_income",
        "qualified_dividend_income",
        "non_qualified_dividend_income",
        "short_term_capital_gains",
        "long_term_capital_gains_before_response",
        "social_security_retirement",
        "social_security_disability",
        "social_security_survivors",
        "social_security_dependents",
        "taxable_private_pension_income",
        "tax_exempt_private_pension_income",
        "taxable_public_pension_income",
        "taxable_federal_pension_income",
        "tax_exempt_public_pension_income",
        "taxable_ira_distributions",
        "health_insurance_premiums_without_medicare_part_b",
        "other_medical_expenses",
        "over_the_counter_health_expenses",
        "receives_wic",
        "rental_income",
        "farm_operations_income",
        "has_champva_health_coverage_at_interview",
        "has_esi",
        "has_indian_health_service_coverage_at_interview",
        "has_marketplace_health_coverage_at_interview",
        "has_medicaid_health_coverage_at_interview",
        "has_non_marketplace_direct_purchase_health_coverage_at_interview",
        "has_other_means_tested_health_coverage_at_interview",
        "has_tricare_health_coverage_at_interview",
        "has_va_health_coverage_at_interview",
        "is_female",
        "unemployment_compensation",
        *US_ASEC_OTHER_INCOME_OUTPUT_COLUMNS,
    }
)

CPS_CARRIED_SPM_UNIT_INPUTS = frozenset(
    {
        "receives_tanf",
        "receives_snap",
        "spm_unit_pre_subsidy_childcare_expenses",
    }
)


@fragmentation_warnings_silenced()
def derive_us_cps_carried_inputs(
    frame: Frame,
    *,
    public_assistance_type_source: pd.DataFrame | None = None,
    pension_source: pd.DataFrame | None = None,
) -> Frame:
    """Carry raw CPS ASEC values onto PE input leaves.

    Existing leaf input columns are preserved, making the transform idempotent.
    The transform refuses to run on a non-US frame and never creates
    formula-owned aggregate variables.

    ``PAW_VAL``, ``SPM_SNAPSUB``, and ``WICYN`` are annual reported facts,
    while the engine's ``receives_tanf``, ``receives_snap``, and
    ``receives_wic`` leaves are monthly booleans. An annual receipt report is
    therefore broadcast to all 12 modeled months. The annual source cannot
    reveal entry or exit timing, and ``PAW_VAL > 0`` misses enrolled TANF
    units receiving zero dollars, including sanctioned cases.

    ``receives_tanf`` is additionally gated on ``PAW_TYP`` because
    ``PAW_VAL`` alone conflates TANF with other cash welfare; see
    :func:`reported_tanf_enrollment_by_spm_unit`. When the frame does not
    already carry ``PAW_TYP`` (the frozen census_cps inputs never did),
    callers with positive ``PAW_VAL`` rows must pass
    ``public_assistance_type_source`` — the pinned sidecar loaded by
    :func:`~microcosm.build.us_runtime.public_assistance_type_source.load_asec_public_assistance_type_sources`
    — which is joined transiently and never lands on the output frame.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("CPS-carried derivations require the US schema.")
    person = copy_for_pandas_writes(frame.table("person"))
    spm_unit = copy_for_pandas_writes(frame.table("spm_unit"))

    _fill_missing(person, "age", _source(person, "A_AGE"))
    _fill_bool_missing(person, "is_female", _integer_source(person, "A_SEX") == 2)
    _fill_bool_missing(person, "receives_wic", reported_wic_receipt_carrier(person))
    _fill_missing(person, "employment_income_before_lsr", _source(person, "WSAL_VAL"))
    _fill_missing(
        person,
        "self_employment_income_before_lsr",
        _source(person, "SEMP_VAL"),
    )

    if "taxable_interest_income" not in person:
        person["taxable_interest_income"] = (
            _interest_outside_retirement_accounts(person) * TAXABLE_INTEREST_FRACTION
        )

    dividends = _source(person, "DIV_VAL")
    _fill_missing(
        person,
        "qualified_dividend_income",
        dividends * QUALIFIED_DIVIDEND_FRACTION,
    )
    _fill_missing(
        person,
        "non_qualified_dividend_income",
        dividends * (1 - QUALIFIED_DIVIDEND_FRACTION),
    )

    capital_gains = _source(person, "CAP_VAL")
    _fill_missing(
        person,
        "long_term_capital_gains_before_response",
        capital_gains * LONG_TERM_CAPITAL_GAIN_FRACTION,
    )
    _fill_missing(
        person,
        "short_term_capital_gains",
        capital_gains * (1 - LONG_TERM_CAPITAL_GAIN_FRACTION),
    )

    _fill_social_security_leaves(person)
    _fill_pension_leaves(person, pension_source=pension_source)
    _fill_missing(person, "taxable_ira_distributions", _ira_distributions(person))

    person = derive_us_alimony_from_asec(person)

    direct_sources: Mapping[str, str] = {
        "rental_income": "RNT_VAL",
        "farm_operations_income": "FRSE_VAL",
        "unemployment_compensation": "UC_VAL",
        "health_insurance_premiums_without_medicare_part_b": "PHIP_VAL",
        "other_medical_expenses": "PMED_VAL",
        "over_the_counter_health_expenses": "POTC_VAL",
    }
    # PEMCPREM remains on the source frame as evidence only. The corresponding
    # reported Part B leaf has no engine-formula consumers, so the pool must not
    # promote or transfer it onto ACS rows.
    for output, source in direct_sources.items():
        _fill_missing(person, output, _source(person, source))

    _fill_health_coverage_inputs(person)
    _fill_spm_unit_reported_enrollment_inputs(
        person,
        spm_unit,
        public_assistance_type_source=public_assistance_type_source,
    )
    _fill_spm_unit_childcare_inputs(person, spm_unit)

    formula_owned = sorted(CPS_CARRIED_FORMULA_OWNED_COLUMNS.intersection(person))
    if formula_owned:
        raise ValueError(
            "CPS-carried derivations must not carry formula-owned aggregate "
            f"columns: {formula_owned}."
        )

    return frame.replace_tables(person=person, spm_unit=spm_unit)


def reported_tanf_enrollment_by_spm_unit(
    person: pd.DataFrame,
    public_assistance_type_source: pd.DataFrame | None = None,
) -> pd.Series:
    """Return reported TANF enrollment per SPM unit, gated on ``PAW_TYP``.

    A unit is TANF-enrolled when any member reports a positive annual
    public-assistance amount (``PAW_VAL > 0``) whose reported type is
    TANF/AFDC (``PAW_TYP`` 1) or both TANF/AFDC and other assistance
    (``PAW_TYP`` 3). ``PAW_TYP`` 2 (other cash welfare, e.g. general
    assistance) and unreported-type PAW recipients are NOT marked
    receiving TANF: the engine's ``receives_tanf`` input is TANF-specific,
    and conflating other cash welfare with TANF would poison the downstream
    ``is_tanf_enrolled`` formula and its TANF helpers (microcosm#591). The
    conflation is material — in the 2023 ASEC (income year 2022), 271 of 682
    PAW-positive SPM units (39.7% unweighted, 42.6% SPM-weighted) have no
    member reporting a TANF type.

    ``PAW_TYP`` is read from ``person`` when present (the pool's raw-stage
    checkpoint carries it). Otherwise, when any ``PAW_VAL`` is positive, the
    pinned public-assistance-type sidecar is required and joined transiently
    without mutating ``person``; refusing to fall back to ``PAW_VAL > 0``
    keeps the gate impossible to silently drop.
    """

    if "person_spm_unit_id" not in person.columns:
        raise ValueError(
            "Reported TANF enrollment requires person column(s): "
            "['person_spm_unit_id']."
        )
    amounts = _source(person, CPS_REPORTED_TANF_AMOUNT_RAW_COLUMN)
    if CPS_REPORTED_TANF_TYPE_RAW_COLUMN in person.columns:
        types = _integer_source(person, CPS_REPORTED_TANF_TYPE_RAW_COLUMN)
    elif not (amounts > 0.0).any():
        types = np.zeros(len(person), dtype=np.int64)
    elif public_assistance_type_source is not None:
        joined = fill_asec_public_assistance_type_source(
            person,
            public_assistance_type_source,
        )
        types = _integer_source(joined, CPS_REPORTED_TANF_TYPE_RAW_COLUMN)
    else:
        raise ValueError(
            "Reported TANF enrollment requires PAW_TYP for the positive "
            f"{CPS_REPORTED_TANF_AMOUNT_RAW_COLUMN} rows: carry the column on "
            "the frame or pass public_assistance_type_source; PAW_VAL alone "
            "conflates TANF with other cash welfare (microcosm#591)."
        )
    member_enrolled = (amounts > 0.0) & np.isin(types, sorted(PAW_TYPE_TANF_CODES))
    return (
        pd.DataFrame(
            {
                "person_spm_unit_id": person["person_spm_unit_id"],
                "_reported_tanf_enrollment": member_enrolled,
            }
        )
        .groupby("person_spm_unit_id", sort=True)["_reported_tanf_enrollment"]
        .any()
        .rename("reported_tanf_enrollment")
    )


def reported_snap_receipt_by_spm_unit(person: pd.DataFrame) -> pd.Series:
    """Return the shared max-positive annual SNAP receipt interpretation.

    ``SPM_SNAPSUB`` is an annual SPM-unit amount replicated on person rows.
    A unit reports SNAP receipt when the maximum member value is positive;
    non-numeric and missing values are treated as zero.
    """

    required = [CPS_REPORTED_SNAP_RAW_COLUMN, "person_spm_unit_id"]
    missing = [column for column in required if column not in person.columns]
    if missing:
        raise ValueError(f"Reported SNAP receipt requires person column(s): {missing}.")
    subsidy = pd.to_numeric(
        person[CPS_REPORTED_SNAP_RAW_COLUMN], errors="coerce"
    ).fillna(0.0)
    return (
        person.assign(_reported_snap_subsidy=subsidy)
        .groupby("person_spm_unit_id", sort=True)["_reported_snap_subsidy"]
        .max()
        .gt(0.0)
        .rename("reported_snap_receipt")
    )


def reported_wic_receipt_carrier(person: pd.DataFrame) -> np.ndarray:
    """Carry the SPM unit's reported WIC receipt fact on its reporting adult.

    Census asks ``WICYN`` only of adult women, and a woman may report receipt
    for herself or for a child beneficiary. ``receives_wic`` therefore remains
    stored on that reporting adult solely as the carrier for her SPM unit's
    receipt fact; it does not identify the person who received WIC. A direct
    person-grain consumer therefore applies only to that carrier, while a
    group aggregation applies only to the carrier's group. Every new or
    changed consumer requires explicit re-adjudication under microcosm#591:
    https://github.com/PolicyEngine/microcosm/issues/591#issuecomment-5160668979
    """

    return _integer_source(person, CPS_REPORTED_WIC_RAW_COLUMN) == 1


def _parse_census_yes_no_numeric(person: pd.DataFrame, column: str) -> pd.Series:
    raw = person[column]
    if (
        pd.api.types.is_bool_dtype(raw)
        or pd.api.types.is_datetime64_any_dtype(raw)
        or pd.api.types.is_timedelta64_dtype(raw)
    ):
        raise ValueError(
            f"{column} must carry Census ASEC yes/no codes (1=yes, 2=no), "
            "not boolean or datetime/timedelta values."
        )
    if raw.dtype == object or isinstance(raw.dtype, pd.CategoricalDtype):
        if any(
            isinstance(
                value,
                (
                    bool,
                    np.bool_,
                    pd.Timestamp,
                    pd.Timedelta,
                    np.datetime64,
                    np.timedelta64,
                ),
            )
            for value in raw
        ):
            raise ValueError(
                f"{column} must carry Census ASEC yes/no codes (1=yes, 2=no), "
                "not boolean or datetime/timedelta values."
            )
    return pd.to_numeric(raw, errors="coerce")


def reported_subsidized_marketplace_coverage_at_interview(
    person: pd.DataFrame,
) -> np.ndarray:
    """Return reported subsidized Marketplace coverage at interview from ``NOW_MRKS``.

    Census CPS ASEC ``NOW_MRKS`` identifies subsidized Marketplace coverage
    at interview (``NOW_MRKS == 1``), a strict subset of broader Marketplace
    coverage (``NOW_MRK == 1``) which also includes unsubsidized enrollees.
    Reading ``NOW_MRKS == 1`` gives the ACA Marketplace take-up stage its
    narrower APTC anchor without freezing unsubsidized Marketplace enrollees
    (``NOW_MRK == 1``, ``NOW_MRKS == 2``) as APTC recipients (microcosm#74).

    When ``NOW_MRKS`` is absent (for example on synthetic frames or non-ASEC
    rows) or carries missing/non-integer values, this returns ``False`` rather
    than falling back to broader Marketplace coverage ``NOW_MRK``.
    """

    if CPS_REPORTED_SUBSIDIZED_MARKETPLACE_RAW_COLUMN not in person.columns:
        return np.zeros(len(person), dtype=bool)
    numeric = _parse_census_yes_no_numeric(
        person, CPS_REPORTED_SUBSIDIZED_MARKETPLACE_RAW_COLUMN
    )
    return numeric.eq(1).fillna(False).to_numpy(dtype=bool)


def reported_unsubsidized_marketplace_coverage_at_interview(
    person: pd.DataFrame,
) -> np.ndarray:
    """Return reported unsubsidized Marketplace coverage at interview from ``NOW_MRKUN``.

    Census CPS ASEC ``NOW_MRKUN == 1`` identifies unsubsidized Marketplace
    coverage at interview. On pooled ASEC bases where older vintages (income
    year 2022 / survey year 2023) leave ``NOW_MRKUN`` missing while carrying
    ``NOW_MRK`` (or ``has_marketplace_health_coverage_at_interview``) and
    ``NOW_MRKS``, missing rows fall back to the exact Census recode identity
    ``(NOW_MRK == 1) & (NOW_MRKS == 2)`` (verified identical on every row of
    ASEC 2024 and 2025). When both ``NOW_MRKUN`` and ``NOW_MRKS`` are absent,
    returns ``False``.
    """

    has_mrkun = CPS_REPORTED_UNSUBSIDIZED_MARKETPLACE_RAW_COLUMN in person.columns
    has_mrks = CPS_REPORTED_SUBSIDIZED_MARKETPLACE_RAW_COLUMN in person.columns
    if not has_mrkun and not has_mrks:
        return np.zeros(len(person), dtype=bool)

    if has_mrkun:
        mrkun = _parse_census_yes_no_numeric(
            person, CPS_REPORTED_UNSUBSIDIZED_MARKETPLACE_RAW_COLUMN
        )
        observed = mrkun.notna().to_numpy(dtype=bool)
        result = mrkun.eq(1).fillna(False).to_numpy(dtype=bool)
        if observed.all() or not has_mrks:
            return result
    else:
        observed = np.zeros(len(person), dtype=bool)
        result = np.zeros(len(person), dtype=bool)

    mrks = _parse_census_yes_no_numeric(
        person, CPS_REPORTED_SUBSIDIZED_MARKETPLACE_RAW_COLUMN
    )
    canonical_mkt = (
        person["has_marketplace_health_coverage_at_interview"]
        .fillna(False)
        .to_numpy(dtype=bool)
        if "has_marketplace_health_coverage_at_interview" in person.columns
        else None
    )
    if "NOW_MRK" in person.columns:
        now_mrk = _parse_census_yes_no_numeric(person, "NOW_MRK")
        now_mrk_observed = now_mrk.notna().to_numpy(dtype=bool)
        now_mrk_yes = now_mrk.eq(1).fillna(False).to_numpy(dtype=bool)
        if canonical_mkt is not None:
            has_mrk = np.where(now_mrk_observed, now_mrk_yes, canonical_mkt)
        else:
            has_mrk = now_mrk_yes
    elif canonical_mkt is not None:
        has_mrk = canonical_mkt
    else:
        return result

    fallback = has_mrk & mrks.eq(2).fillna(False).to_numpy(dtype=bool)
    return np.where(observed, result, fallback)


def _fill_missing(table: pd.DataFrame, column: str, values: np.ndarray) -> None:
    if column not in table.columns:
        table[column] = values.astype("float64")


_PRIVATE_PENSION_LEAF_COLUMNS = (
    "taxable_private_pension_income",
    "tax_exempt_private_pension_income",
)
_PUBLIC_PENSION_LEAF_COLUMNS = (
    "taxable_public_pension_income",
    "tax_exempt_public_pension_income",
)
_PENSION_LEAF_COLUMNS = (
    *_PRIVATE_PENSION_LEAF_COLUMNS,
    *_PUBLIC_PENSION_LEAF_COLUMNS,
)


def _has_complete_numeric_column(table: pd.DataFrame, column: str) -> bool:
    if column not in table.columns:
        return False
    raw = table[column]
    if (
        pd.api.types.is_bool_dtype(raw.dtype)
        or pd.api.types.is_datetime64_any_dtype(raw.dtype)
        or pd.api.types.is_timedelta64_dtype(raw.dtype)
        or np.iscomplexobj(raw.to_numpy())
        or any(
            isinstance(
                value,
                (
                    bool,
                    np.bool_,
                    complex,
                    np.complexfloating,
                    pd.Timestamp,
                    pd.Timedelta,
                    np.datetime64,
                    np.timedelta64,
                ),
            )
            or value is pd.NaT
            for value in raw
        )
    ):
        return False
    values = pd.to_numeric(raw, errors="coerce").to_numpy(dtype=np.float64)
    return bool(np.isfinite(values).all())


def _fill_pension_leaves(
    person: pd.DataFrame,
    *,
    pension_source: pd.DataFrame | None = None,
) -> None:
    """Populate the four private/public pension leaves without double-counting.

    - Preserve a complete split on re-entry, adding only a missing federal subset.
    - If none of the four leaves are present, derive them from raw ASEC
      pension columns.
    - If only pre-split private leaves are present and raw ASEC pension source
      columns exist, recompute and overwrite all four leaves from the raw
      columns so public pensions are moved cleanly instead of double-counted.
    - Reject any other partial pension-leaf state or pre-split leaves lacking
      raw ASEC pension source columns.
    """

    present = {col for col in _PENSION_LEAF_COLUMNS if col in person.columns}
    complete = len(present) == len(_PENSION_LEAF_COLUMNS)
    if present and not complete:
        has_raw_pension_source = _has_complete_numeric_column(person, "PNSN_VAL") or (
            _has_complete_numeric_column(person, "PEN_VAL1")
            and _has_complete_numeric_column(person, "PEN_VAL2")
        )
        if present != set(_PRIVATE_PENSION_LEAF_COLUMNS) or not has_raw_pension_source:
            missing = sorted(set(_PENSION_LEAF_COLUMNS) - present)
            raise ValueError(
                "Incompatible partial pension leaves on person table "
                f"(present={sorted(present)}, missing={missing}): cannot "
                "safely populate missing leaves without raw ASEC pension "
                "source columns (microcosm#1068)."
            )
    if not complete:
        private_pensions, public_pensions, federal = split_asec_pensions_public_private(
            person, pension_source=pension_source, include_federal=True
        )
        person["taxable_private_pension_income"] = (
            private_pensions * TAXABLE_PENSION_FRACTION
        ).astype("float64")
        person["tax_exempt_private_pension_income"] = (
            private_pensions * (1 - TAXABLE_PENSION_FRACTION)
        ).astype("float64")
        person["taxable_public_pension_income"] = (
            public_pensions * TAXABLE_PENSION_FRACTION
        ).astype("float64")
        person["tax_exempt_public_pension_income"] = (
            public_pensions * (1 - TAXABLE_PENSION_FRACTION)
        ).astype("float64")
        person["taxable_federal_pension_income"] = federal * TAXABLE_PENSION_FRACTION
    elif "taxable_federal_pension_income" not in person:
        person["taxable_federal_pension_income"] = asec_federal_pension_from_public(
            person,
            taxable_fraction=TAXABLE_PENSION_FRACTION,
            pension_source=pension_source,
        )
    validate_federal_pension(
        person["taxable_public_pension_income"].to_numpy(dtype=np.float64),
        person["taxable_federal_pension_income"].to_numpy(dtype=np.float64),
    )


def _fill_bool_missing(table: pd.DataFrame, column: str, values: np.ndarray) -> None:
    if column not in table.columns:
        table[column] = values.astype(bool)


def _interest_outside_retirement_accounts(person: pd.DataFrame) -> np.ndarray:
    """INT_VAL also includes RINT_VAL1 and RINT_VAL2 (microcosm#2094)."""
    if "TRDINT_VAL" not in person:
        if "INT_VAL" in person:
            raise ValueError(
                "ASEC INT_VAL includes retirement interest. Restore TRDINT_VAL "
                "from the Census person file (microcosm#2094)."
            )
        return np.zeros(len(person), dtype=np.float64)

    outside = asec_outside_interest_dollars(person["TRDINT_VAL"], label="ASEC")
    if "INT_VAL" in person:
        total = pd.to_numeric(person["INT_VAL"], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        if not np.isfinite(total).all():
            raise ValueError(
                "ASEC interest requires complete INT_VAL (microcosm#2094)."
            )
        if (total < outside).any():
            raise ValueError("ASEC TRDINT_VAL exceeds INT_VAL (microcosm#2094).")
    return outside


def _source(person: pd.DataFrame, column: str) -> np.ndarray:
    if column not in person.columns:
        return np.zeros(len(person), dtype=np.float64)
    return (
        pd.to_numeric(person[column], errors="coerce")
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )


def _fill_social_security_leaves(person: pd.DataFrame) -> None:
    social_security = _source(person, "SS_VAL")
    reason_1 = _integer_source(person, "RESNSS1")
    reason_2 = _integer_source(person, "RESNSS2")
    age = _integer_source(person, "A_AGE")

    is_retirement = (reason_1 == 1) | (reason_2 == 1)
    is_disability = (reason_1 == 2) | (reason_2 == 2)
    is_survivor = np.isin(reason_1, [3, 5]) | np.isin(reason_2, [3, 5])
    is_dependent = np.isin(reason_1, [4, 6, 7]) | np.isin(reason_2, [4, 6, 7])
    unclassified = (
        (social_security > 0)
        & ~is_retirement
        & ~is_disability
        & ~is_survivor
        & ~is_dependent
    )

    _fill_missing(
        person,
        "social_security_retirement",
        np.where(is_retirement | (unclassified & (age >= 62)), social_security, 0.0),
    )
    _fill_missing(
        person,
        "social_security_disability",
        np.where(
            (is_disability & ~is_retirement) | (unclassified & (age < 62)),
            social_security,
            0.0,
        ),
    )
    _fill_missing(
        person,
        "social_security_survivors",
        np.where(is_survivor & ~is_retirement & ~is_disability, social_security, 0.0),
    )
    _fill_missing(
        person,
        "social_security_dependents",
        np.where(
            is_dependent & ~is_retirement & ~is_disability & ~is_survivor,
            social_security,
            0.0,
        ),
    )


def _fill_health_coverage_inputs(person: pd.DataFrame) -> None:
    if (
        "has_medicaid_health_coverage_at_interview" not in person.columns
        and "NOW_MCAID" in person.columns
    ):
        if "NOW_CAID" not in person.columns:
            raise ValueError(
                "has_medicaid_health_coverage_at_interview requires NOW_CAID "
                "rather than the broader NOW_MCAID recode (which includes CHIP "
                "and other means-tested coverage; microcosm#1412)."
            )
        now_mcaid_present = pd.to_numeric(person["NOW_MCAID"], errors="coerce").notna()
        now_caid_missing = pd.to_numeric(person["NOW_CAID"], errors="coerce").isna()
        missing_with_mcaid = int((now_mcaid_present & now_caid_missing).sum())
        if missing_with_mcaid:
            raise ValueError(
                "has_medicaid_health_coverage_at_interview requires NOW_CAID on "
                f"every row carrying NOW_MCAID ({missing_with_mcaid} row(s) "
                "carry NOW_MCAID with missing NOW_CAID; regenerate or restore "
                "the ASEC source with NOW_CAID, microcosm#1412)."
            )
    marketplace = _yes_code(person, "NOW_MRK")
    _fill_bool_missing(
        person,
        "has_marketplace_health_coverage_at_interview",
        marketplace,
    )
    source_columns: Mapping[str, str] = {
        "has_non_marketplace_direct_purchase_health_coverage_at_interview": "NOW_NONM",
        "has_medicaid_health_coverage_at_interview": "NOW_CAID",
        "has_esi": "NOW_GRP",
        "has_champva_health_coverage_at_interview": "NOW_CHAMPVA",
        "has_tricare_health_coverage_at_interview": "NOW_MIL",
        "has_va_health_coverage_at_interview": "NOW_VACARE",
        "has_other_means_tested_health_coverage_at_interview": "NOW_OTHMT",
        "has_indian_health_service_coverage_at_interview": "NOW_IHSFLG",
    }
    for output, source in source_columns.items():
        _fill_bool_missing(person, output, _yes_code(person, source))


def _fill_spm_unit_childcare_inputs(
    person: pd.DataFrame,
    spm_unit: pd.DataFrame,
) -> None:
    """Carry ASEC SPM childcare expenses onto the SPM-unit input leaf.

    ``SPM_CHILDCAREXPNS`` is an SPM-unit value replicated on every member's
    person record, so the unit's value is its members' maximum. The engine
    derives person, tax-unit, and CDCC childcare expenses from this leaf;
    a base without it zeroes every CDCC baseline (microcosm issue #278).
    """

    column = "spm_unit_pre_subsidy_childcare_expenses"
    if column in spm_unit.columns:
        return
    member_values = pd.DataFrame(
        {
            "person_spm_unit_id": person["person_spm_unit_id"],
            column: _source(person, "SPM_CHILDCAREXPNS"),
        }
    )
    unit_values = member_values.groupby("person_spm_unit_id", sort=False)[column].max()
    spm_unit[column] = (
        unit_values.reindex(spm_unit["spm_unit_id"])
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )


def _fill_spm_unit_reported_enrollment_inputs(
    person: pd.DataFrame,
    spm_unit: pd.DataFrame,
    *,
    public_assistance_type_source: pd.DataFrame | None = None,
) -> None:
    """Carry annual reported TANF and SNAP receipt onto monthly leaves."""

    if "receives_tanf" not in spm_unit.columns:
        tanf = reported_tanf_enrollment_by_spm_unit(
            person,
            public_assistance_type_source,
        )
        spm_unit["receives_tanf"] = (
            tanf.reindex(spm_unit["spm_unit_id"]).fillna(False).to_numpy(dtype=bool)
        )

    if "receives_snap" not in spm_unit.columns:
        snap_person = person
        if CPS_REPORTED_SNAP_RAW_COLUMN not in snap_person.columns:
            snap_person = person.assign(**{CPS_REPORTED_SNAP_RAW_COLUMN: 0.0})
        reported = reported_snap_receipt_by_spm_unit(snap_person)
        spm_unit["receives_snap"] = (
            reported.reindex(spm_unit["spm_unit_id"]).fillna(False).to_numpy(dtype=bool)
        )


def _ira_distributions(person: pd.DataFrame) -> np.ndarray:
    values = np.zeros(len(person), dtype=np.float64)
    for suffix in ("1", "2", "1_YNG", "2_YNG"):
        code = _integer_source(person, f"DST_SC{suffix}")
        amount = _source(person, f"DST_VAL{suffix}")
        values += np.where(code == 4, amount, 0.0)
    return values


def _integer_source(person: pd.DataFrame, column: str) -> np.ndarray:
    return _source(person, column).astype("int64")


def _yes_code(person: pd.DataFrame, column: str) -> np.ndarray:
    return _integer_source(person, column) == 1

"""CPS/ACS housing and tenure inputs carried by the retired eCPS build.

The archived pipeline used two primary sources for this family:

* CPS ASEC household ``H_TENURE`` mapped directly to household
  ``tenure_type``.  ASEC SPM ``SPM_CAPHOUSESUB`` and
  ``SPM_TENMORTSTATUS`` mapped directly to ``receives_housing_assistance``
  and ``spm_unit_tenure_type``.  Measured assistance receipt also anchors
  ``takes_up_housing_assistance_if_eligible`` without adding unobserved
  recipients; and
* the processed 2022 ACS public-use artifact supplied annual rent and property
  tax. The archived QRF selected household heads and used a shared 10,000-row
  sample with target-specific allocation masks.

Microcosm preserves those source semantics and uses its shared design-weighted
QRF.  Weighting the ACS fit deliberately strengthens the retired
implementation: the archived fit loaded ``household_weight`` but did not pass
it through to microimpute. Separate nine-predictor forests draw rent for
renter heads and property tax for owner heads. Each uses up to 10,000
unallocated observations from its own tenure group. Everyone else gets zero
for that target. The property tax forest learns in the build year's dollars,
and rent stays in 2022 dollars. The PUF-support housing-assistance QRF conditions both
training and prediction strictly on renter SPM units
(``spm_unit_tenure_type == "RENTER"``) and sets non-renter PUF SPM units to
``False`` without calling the model, so homeowners cannot receive leaked
housing assistance.  No housing values are manufactured from defaults or from
the retired eCPS output.
"""

from __future__ import annotations

import hashlib
import warnings
from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_manifest import SourceStageSpec, load_source_manifest
from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    has_support_role_metadata,
    support_role_series,
)
from microcosm.frame import US_SCHEMA, Frame

__all__ = [
    "ACS_2022_RENT_ARTIFACT_SHA256",
    "HOUSING_INPUTS_ARCHIVED_ACS_DERIVATION_URL",
    "HOUSING_INPUTS_ARCHIVED_CPS_RENT_URL",
    "HOUSING_INPUTS_ARCHIVED_CPS_SPM_URL",
    "HOUSING_INPUTS_ARCHIVED_PUF_IMPUTATION_URL",
    "HOUSING_TAKE_UP_ARCHIVED_DERIVATION_URL",
    "HOUSING_TAKE_UP_ARCHIVED_HUD_ETL_URL",
    "HOUSING_TAKE_UP_ARCHIVED_PARAMETER_URL",
    "US_HOUSING_HOUSEHOLD_OUTPUT_COLUMNS",
    "US_HOUSING_INPUTS_OUTPUT_COLUMNS",
    "US_HOUSING_INPUTS_STAGE_NAME",
    "US_HOUSING_ASSISTANCE_PUF_MAX_TRAIN_SAMPLES",
    "US_HOUSING_ASSISTANCE_PUF_N_ESTIMATORS",
    "US_HOUSING_NONCONSTANT_HOUSEHOLD_COLUMNS",
    "US_HOUSING_NONCONSTANT_PERSON_COLUMNS",
    "US_HOUSING_NONCONSTANT_SPM_UNIT_COLUMNS",
    "US_HOUSING_PERSON_OUTPUT_COLUMNS",
    "US_HOUSING_REQUIRED_HOUSEHOLD_SOURCE_COLUMNS",
    "US_HOUSING_REQUIRED_PERSON_SOURCE_COLUMNS",
    "US_HOUSING_SPM_UNIT_OUTPUT_COLUMNS",
    "derive_us_housing_inputs",
    "impute_us_pre_subsidy_rent",
    "impute_us_housing_assistance_to_puf_support",
    "load_acs_2022_rent_donor",
    "us_housing_inputs_signal_gate",
    "us_housing_inputs_stage_spec",
    "us_housing_inputs_summary",
    "with_us_housing_inputs",
]

_ARCHIVED_COMMIT = "42ed5d45c56df80d754fbe24cce21cfeb8d05cbe"
_ARCHIVED_ROOT = (
    "https://github.com/PolicyEngine/"
    + "policyengine-"
    + "us-data/blob/"
    + _ARCHIVED_COMMIT
)
HOUSING_INPUTS_ARCHIVED_CPS_RENT_URL = (
    _ARCHIVED_ROOT + "/policyengine_" + "us_data/datasets/cps/cps.py#L417-L535"
)
HOUSING_INPUTS_ARCHIVED_CPS_SPM_URL = (
    _ARCHIVED_ROOT + "/policyengine_" + "us_data/datasets/cps/cps.py#L1612-L1635"
)
HOUSING_INPUTS_ARCHIVED_ACS_DERIVATION_URL = (
    _ARCHIVED_ROOT + "/policyengine_" + "us_data/datasets/acs/acs.py#L82-L135"
)
HOUSING_INPUTS_ARCHIVED_PUF_IMPUTATION_URL = (
    _ARCHIVED_ROOT + "/policyengine_" + "us_data/datasets/cps/extended_cps.py#L135-L194"
)
HOUSING_TAKE_UP_ARCHIVED_DERIVATION_URL = (
    _ARCHIVED_ROOT + "/policyengine_" + "us_data/datasets/cps/cps.py#L664-L682"
)
HOUSING_TAKE_UP_ARCHIVED_PARAMETER_URL = (
    _ARCHIVED_ROOT
    + "/policyengine_"
    + "us_data/parameters/take_up/housing_assistance.yaml#L1-L15"
)
HOUSING_TAKE_UP_ARCHIVED_HUD_ETL_URL = (
    _ARCHIVED_ROOT + "/policyengine_" + "us_data/db/etl_housing_assistance.py#L35-L169"
)

US_HOUSING_INPUTS_STAGE_NAME = "acs_rent"
US_HOUSING_PERSON_OUTPUT_COLUMNS: tuple[str, ...] = (
    "pre_subsidy_rent",
    "real_estate_taxes",
)
US_HOUSING_HOUSEHOLD_OUTPUT_COLUMNS: tuple[str, ...] = ("tenure_type",)
US_HOUSING_SPM_UNIT_OUTPUT_COLUMNS: tuple[str, ...] = (
    "receives_housing_assistance",
    "takes_up_housing_assistance_if_eligible",
    "spm_unit_tenure_type",
)
US_HOUSING_INPUTS_OUTPUT_COLUMNS: tuple[str, ...] = (
    *US_HOUSING_PERSON_OUTPUT_COLUMNS,
    *US_HOUSING_SPM_UNIT_OUTPUT_COLUMNS,
    *US_HOUSING_HOUSEHOLD_OUTPUT_COLUMNS,
)
US_HOUSING_NONCONSTANT_PERSON_COLUMNS = US_HOUSING_PERSON_OUTPUT_COLUMNS
US_HOUSING_NONCONSTANT_SPM_UNIT_COLUMNS = US_HOUSING_SPM_UNIT_OUTPUT_COLUMNS
US_HOUSING_NONCONSTANT_HOUSEHOLD_COLUMNS = US_HOUSING_HOUSEHOLD_OUTPUT_COLUMNS

US_HOUSING_REQUIRED_PERSON_SOURCE_COLUMNS: tuple[str, ...] = (
    "SPM_CAPHOUSESUB",
    "SPM_TENMORTSTATUS",
    "person_spm_unit_id",
    "person_household_id",
    "is_household_head",
    "age",
    "is_female",
    "employment_income_before_lsr",
    "self_employment_income_before_lsr",
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
    "taxable_private_pension_income",
    "tax_exempt_private_pension_income",
    "taxable_public_pension_income",
    "tax_exempt_public_pension_income",
)
US_HOUSING_REQUIRED_HOUSEHOLD_SOURCE_COLUMNS: tuple[str, ...] = (
    "H_TENURE",
    "state_fips",
)

# SHA-256 of the hermetic processed ACS_2022 ARRAYS artifact used by Build J.
# The loader below does not trust the local generating checkout: it validates
# the exact arrays and entity relationships documented by the immutable
# archived implementation before exposing a donor.
ACS_2022_RENT_ARTIFACT_SHA256 = (
    "0b319b496f19a6913066f9c5ea572edfda3d78a187be6f375846617d0b441bd4"
)

ACS_RENT_PREDICTORS: tuple[str, ...] = (
    "is_household_head",
    "age",
    "is_male",
    "employment_income",
    "self_employment_income",
    "social_security",
    "pension_income",
    "state_code_str",
    "household_size",
)
_ACS_RENT_TENURE_FILTER = "RENTED"
_ACS_OWNER_TENURE_FILTER = "OWNED_WITH_MORTGAGE"
# A tax-file copy of a Census record can also own its home outright. The survey's
# own answer doesn't tell the two apart.
_HOMEOWNER_TENURES = frozenset({"OWNED_WITH_MORTGAGE", "OWNED_OUTRIGHT"})
_SPM_HOUSING_ASSISTANCE_TENURE_FILTER = "RENTER"
_DONOR_WEIGHT_COLUMN = "household_weight"
_DONOR_ALLOCATION_COLUMN = "rent_is_allocated"
_DONOR_REAL_ESTATE_TAX_COLUMN = "real_estate_taxes"
_DONOR_REAL_ESTATE_TAX_ALLOCATION_COLUMN = "real_estate_taxes_is_allocated"
# Census totals for US owner households, from the 1-year American Community
# Survey: households (B25003_E002), household income (B25120_E002) and property
# tax (B25090_E001), at
# https://www2.census.gov/programs-surveys/acs/summary_file/<year>/table-based-SF/data/1YRData/acsdt1y<year>-<table>.dat
_ACS_OWNER_TOTALS: dict[int, tuple[int, int, int]] = {
    2022: (84_649_084, 10_612_278_501_000, 328_751_796_000),
    2024: (86_635_506, 11_712_917_897_200, 370_014_207_600),
}
_ACS_DONOR_YEAR = 2022
_ACS_DOLLAR_PREDICTORS: tuple[str, ...] = (
    "employment_income",
    "self_employment_income",
    "social_security",
    "pension_income",
)
_MAX_TRAIN_SAMPLES = 10_000
_DEFAULT_N_ESTIMATORS = 100
US_HOUSING_ASSISTANCE_PUF_N_ESTIMATORS = 100
US_HOUSING_ASSISTANCE_PUF_MAX_TRAIN_SAMPLES = 5_000
_RENT_SHARE_BAND = (0.05, 0.25)
# In the pinned donor 95.0% of owner households pay property tax, by weight, and
# owners average $3,953 with the zeros counted. Allow twice the donor's share of
# zeros, and all-positive small samples. The loader checks this range on the donor.
_OWNER_TAX_SHARE_BAND = (0.90, 1.0)
# About half to double that average, in 2022 or 2024 dollars. The share alone
# passes $1 bills and monthly amounts, so this band catches a wrong scale. It
# can't catch swapped amounts.
_OWNER_TAX_MEAN_BAND = (2_000.0, 8_000.0)
# An owner on the tax-file half has the property tax a return drew, or else the
# survey's (microcosm#2242). With the survey's alone 95% would pay, and any draws
# add to that. The rule that kept only the draws left 52% with an amount.
_TAX_FILE_OWNER_TAX_SHARE_BAND = (0.93, 1.0)
_HOUSING_ASSISTANCE_SHARE_BAND = (0.005, 0.08)

_HOUSEHOLD_TENURE_MAP = {
    0: "NONE",
    1: "OWNED_WITH_MORTGAGE",
    2: "RENTED",
    3: "NONE",
}
_HOUSEHOLD_TENURE_CODES = {
    "NONE": 0.0,
    "OWNED_WITH_MORTGAGE": 1.0,
    "OWNED_OUTRIGHT": 1.0,
    "RENTED": 2.0,
}
_ACS_CATEGORICAL_PREDICTORS = ("state_code_str",)
_SPM_TENURE_MAP = {
    1: "OWNER_WITH_MORTGAGE",
    2: "OWNER_WITHOUT_MORTGAGE",
    3: "RENTER",
}
_HOUSEHOLD_TENURE_VALUES = frozenset(_HOUSEHOLD_TENURE_CODES)
_SPM_TENURE_VALUES = frozenset(_SPM_TENURE_MAP.values())
_EXPECTED_HOUSEHOLD_TENURE_VALUES = frozenset({"NONE", "OWNED_WITH_MORTGAGE", "RENTED"})
_EXPECTED_SPM_TENURE_VALUES = frozenset(
    {"OWNER_WITH_MORTGAGE", "OWNER_WITHOUT_MORTGAGE", "RENTER"}
)

QRF: Any | None = None


def us_housing_inputs_stage_spec() -> SourceStageSpec:
    """Load and validate the packaged ACS/CPS housing-stage declaration."""

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    stage_map = manifest.stage_map()
    if US_HOUSING_INPUTS_STAGE_NAME not in stage_map:
        raise ValueError(
            f"US source manifest declares no {US_HOUSING_INPUTS_STAGE_NAME!r} stage."
        )
    spec = stage_map[US_HOUSING_INPUTS_STAGE_NAME]
    missing = sorted(set(US_HOUSING_INPUTS_OUTPUT_COLUMNS) - set(spec.outputs))
    if missing:
        raise ValueError(
            f"{US_HOUSING_INPUTS_STAGE_NAME!r} manifest stage does not declare "
            f"output(s) {missing}; the runtime and manifest have drifted."
        )
    puf_op = next(
        (
            operation
            for operation in spec.operations
            if operation.kind == "impute_housing_assistance_to_puf_support"
        ),
        None,
    )
    if (
        puf_op is None
        or puf_op.parameters.get("tenure_filter")
        != _SPM_HOUSING_ASSISTANCE_TENURE_FILTER
    ):
        raise ValueError(
            f"{US_HOUSING_INPUTS_STAGE_NAME!r} manifest stage must declare "
            "impute_housing_assistance_to_puf_support tenure_filter="
            f"{_SPM_HOUSING_ASSISTANCE_TENURE_FILTER!r}."
        )
    return spec


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _decode_strings(values: np.ndarray) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype.kind == "S":
        return np.char.decode(raw, "utf-8")
    return raw.astype(str)


def _decode_text_value(value: object, *, strict_utf8: bool) -> str | None:
    if isinstance(value, (bytes, np.bytes_)):
        raw = bytes(value)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            if strict_utf8:
                raise ValueError(
                    f"US housing text column contains invalid UTF-8 bytes: {raw!r}."
                ) from exc
            return f"<invalid-utf8:{raw!r}>"
    if isinstance(value, str):
        return value
    if value is None or (pd.api.types.is_scalar(value) and bool(pd.isna(value))):
        return None
    if not pd.api.types.is_scalar(value):
        if strict_utf8:
            raise ValueError(
                f"US housing text column contains non-scalar value: {value!r}."
            )
        return f"<non-scalar:{type(value).__name__}>"
    return str(value)


def _decode_text_series(
    values: pd.Series, *, strict_utf8: bool = True
) -> pd.Series:
    return values.map(lambda value: _decode_text_value(value, strict_utf8=strict_utf8))


def _numeric_array(values: Any, *, name: str) -> np.ndarray:
    result = pd.to_numeric(pd.Series(np.asarray(values)), errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(result).all():
        raise ValueError(f"Housing source column {name!r} contains nonfinite values.")
    return result


def load_acs_2022_rent_donor(
    path: str | Path,
    *,
    expected_sha256: str | None = ACS_2022_RENT_ARTIFACT_SHA256,
) -> pd.DataFrame:
    """Load the archived ACS 2022 household-head rent and property tax donor.

    The loader reads entity arrays directly, aligns household variables through
    ``person_household_id``, collapses ACS owned-outright tenure to the CPS
    tenure enum, and retains only household heads.  The archived allocation
    flags let each forest train on unallocated observations of its target.
    """

    import h5py

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"ACS 2022 rent donor not found: {source}")
    if expected_sha256 is not None:
        actual = _sha256(source)
        if actual != expected_sha256:
            raise ValueError(
                f"ACS 2022 rent donor SHA-256 mismatch: {actual} != {expected_sha256}."
            )

    person_columns = (
        "person_id",
        "person_household_id",
        "is_household_head",
        "age",
        "is_male",
        "employment_income",
        "self_employment_income",
        "social_security",
        "taxable_private_pension_income",
        "rent",
        "rent_is_allocated",
        "real_estate_taxes",
        "real_estate_taxes_is_allocated",
    )
    household_columns = (
        "household_id",
        "household_weight",
        "state_fips",
        "tenure_type",
    )
    with h5py.File(source, mode="r") as h5:
        missing = [
            column
            for column in (*person_columns, *household_columns)
            if column not in h5
        ]
        if missing:
            raise ValueError(f"ACS 2022 rent donor missing array(s): {missing}.")
        arrays = {
            column: np.asarray(h5[column])
            for column in (*person_columns, *household_columns)
        }

    person_n = len(arrays["person_id"])
    household_n = len(arrays["household_id"])
    bad_person_lengths = {
        column: len(arrays[column])
        for column in person_columns
        if len(arrays[column]) != person_n
    }
    bad_household_lengths = {
        column: len(arrays[column])
        for column in household_columns
        if len(arrays[column]) != household_n
    }
    if bad_person_lengths or bad_household_lengths:
        raise ValueError(
            "ACS 2022 rent donor entity-array lengths disagree: "
            f"person={bad_person_lengths}, household={bad_household_lengths}."
        )

    household_ids = np.asarray(arrays["household_id"])
    if pd.Index(household_ids).duplicated().any():
        raise ValueError("ACS 2022 household_id must be unique.")
    person_household_ids = np.asarray(arrays["person_household_id"])
    household_index = pd.Index(household_ids)
    positions = household_index.get_indexer(person_household_ids)
    if (positions < 0).any():
        bad = np.unique(person_household_ids[positions < 0])[:5].tolist()
        raise ValueError(
            f"ACS 2022 people reference missing household_id value(s): {bad}."
        )

    head_mask = np.asarray(arrays["is_household_head"], dtype=bool)
    head_household_ids = person_household_ids[head_mask]
    if pd.Index(head_household_ids).duplicated().any():
        raise ValueError("ACS 2022 rent donor has multiple heads in a household.")
    household_size = pd.Series(person_household_ids).value_counts(sort=False)

    household_tenure = _decode_strings(arrays["tenure_type"])
    normalized_tenure = np.asarray(
        [
            "OWNED_WITH_MORTGAGE" if value == "OWNED_OUTRIGHT" else value
            for value in household_tenure
        ],
        dtype=object,
    )
    unknown_tenure = sorted(set(normalized_tenure) - _HOUSEHOLD_TENURE_VALUES)
    if unknown_tenure:
        raise ValueError(
            f"ACS 2022 rent donor has unknown tenure value(s): {unknown_tenure}."
        )

    head_positions = positions[head_mask]
    donor = pd.DataFrame(
        {
            "is_household_head": np.ones(int(head_mask.sum()), dtype=np.float64),
            "age": _numeric_array(arrays["age"][head_mask], name="age"),
            "is_male": np.asarray(arrays["is_male"][head_mask], dtype=np.float64),
            "tenure_type": normalized_tenure[head_positions].astype(str),
            "employment_income": _numeric_array(
                arrays["employment_income"][head_mask], name="employment_income"
            ),
            "self_employment_income": _numeric_array(
                arrays["self_employment_income"][head_mask],
                name="self_employment_income",
            ),
            "social_security": _numeric_array(
                arrays["social_security"][head_mask], name="social_security"
            ),
            "pension_income": _numeric_array(
                arrays["taxable_private_pension_income"][head_mask],
                name="taxable_private_pension_income",
            ),
            "state_code_str": np.asarray(
                [f"{int(value):02d}" for value in arrays["state_fips"][head_positions]],
                dtype=object,
            ),
            "household_size": household_size.reindex(head_household_ids).to_numpy(
                dtype=np.float64
            ),
            "rent": _numeric_array(arrays["rent"][head_mask], name="rent"),
            _DONOR_ALLOCATION_COLUMN: np.asarray(
                arrays["rent_is_allocated"][head_mask], dtype=bool
            ),
            _DONOR_REAL_ESTATE_TAX_COLUMN: _numeric_array(
                arrays["real_estate_taxes"][head_mask], name="real_estate_taxes"
            ),
            _DONOR_REAL_ESTATE_TAX_ALLOCATION_COLUMN: np.asarray(
                arrays["real_estate_taxes_is_allocated"][head_mask], dtype=bool
            ),
            _DONOR_WEIGHT_COLUMN: _numeric_array(
                arrays["household_weight"][head_positions], name="household_weight"
            ),
        }
    )
    if (donor["rent"] < 0.0).any():
        raise ValueError("ACS 2022 rent donor contains negative rent values.")
    if (donor[_DONOR_REAL_ESTATE_TAX_COLUMN] < 0.0).any():
        raise ValueError(
            "ACS 2022 rent donor contains negative real-estate-tax values."
        )
    # Keep zero-WGTP group-quarters heads through the archived joint-target
    # sampler.  The retired unweighted fit retained them; Microcosm's deliberate
    # design-weighting strengthening gives them zero modeling mass without
    # changing which deterministic 10,000-row sample was selected.
    if (donor[_DONOR_WEIGHT_COLUMN] < 0.0).any():
        raise ValueError("ACS 2022 rent donor contains negative weights.")
    if float(donor[_DONOR_WEIGHT_COLUMN].sum()) <= 0.0:
        raise ValueError("ACS 2022 rent donor has no positive household weight.")
    if not (~donor[_DONOR_ALLOCATION_COLUMN]).any():
        raise ValueError("ACS 2022 rent donor has no unallocated rent observations.")
    if not (~donor[_DONOR_REAL_ESTATE_TAX_ALLOCATION_COLUMN]).any():
        raise ValueError(
            "ACS 2022 rent donor has no unallocated real-estate-tax observations."
        )
    if expected_sha256 == ACS_2022_RENT_ARTIFACT_SHA256:
        # A cached frame must pass the same gate without reopening the donor.
        # Check its fixed band against all eligible owners before subsampling.
        owners = (
            donor["tenure_type"].eq(_ACS_OWNER_TENURE_FILTER)
            & ~donor[_DONOR_REAL_ESTATE_TAX_ALLOCATION_COLUMN]
        )
        weights = donor.loc[owners, _DONOR_WEIGHT_COLUMN]
        positive = donor.loc[owners, _DONOR_REAL_ESTATE_TAX_COLUMN].gt(0)
        total = weights.sum()
        share = weights[positive].sum() / total if total else 0.0
        low, high = _OWNER_TAX_SHARE_BAND
        if not low <= share <= high:
            raise ValueError(
                f"ACS 2022 real_estate_taxes positive owner share {share:.3f} "
                f"outside plausibility band [{low}, {high}]."
            )
    return donor


def _required_columns(
    table: pd.DataFrame, columns: tuple[str, ...], label: str
) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"US housing inputs require {label} column(s): {missing}.")


def _constant_source_by_unit(
    person: pd.DataFrame,
    *,
    membership_column: str,
    source_column: str,
    unit_ids: pd.Series,
) -> np.ndarray:
    source = pd.to_numeric(person[source_column], errors="coerce")
    if source.isna().any():
        raise ValueError(
            f"US housing source {source_column!r} contains missing values."
        )
    source_values = source.to_numpy(dtype=np.float64)
    if not np.isfinite(source_values).all():
        raise ValueError(
            f"US housing source {source_column!r} contains nonfinite values."
        )
    replicas = pd.DataFrame(
        {
            "unit_id": person[membership_column].to_numpy(),
            "value": source_values,
        }
    )
    bounds = replicas.groupby("unit_id", sort=False)["value"].agg(["min", "max"])
    unequal = bounds["min"].to_numpy() != bounds["max"].to_numpy()
    if unequal.any():
        bad = bounds.index.to_numpy()[unequal][:5].tolist()
        raise ValueError(
            f"US housing source {source_column!r} must be constant within its "
            f"SPM unit; unit id(s) {bad} disagree."
        )
    values = bounds["min"].reindex(unit_ids)
    if values.isna().any():
        bad = unit_ids.loc[values.isna()].head().tolist()
        raise ValueError(
            f"US housing source {source_column!r} does not cover SPM unit id(s) {bad}."
        )
    return values.to_numpy(dtype=np.float64)


def derive_us_housing_inputs(frame: Frame) -> Frame:
    """Carry the three exact ASEC housing/tenure inputs onto their entities."""

    if frame.schema != US_SCHEMA:
        raise ValueError("US housing inputs require the US schema.")
    us_housing_inputs_stage_spec()
    person = frame.table("person")
    household = frame.table("household")
    spm_unit = frame.table("spm_unit")
    _required_columns(
        person,
        ("SPM_CAPHOUSESUB", "SPM_TENMORTSTATUS", "person_spm_unit_id"),
        "person",
    )
    _required_columns(household, ("H_TENURE",), "household")

    raw_household_tenure = pd.to_numeric(
        household["H_TENURE"], errors="coerce"
    ).to_numpy(dtype=np.float64)
    if not np.isfinite(raw_household_tenure).all():
        raise ValueError("US housing source H_TENURE contains nonfinite values.")
    raw_household_codes = raw_household_tenure.astype(np.int64)
    if not np.array_equal(raw_household_tenure, raw_household_codes):
        raise ValueError("US housing source H_TENURE contains non-integer codes.")
    unknown_household_codes = sorted(
        set(raw_household_codes) - set(_HOUSEHOLD_TENURE_MAP)
    )
    if unknown_household_codes:
        raise ValueError(
            "US housing source H_TENURE contains unknown code(s): "
            f"{unknown_household_codes}."
        )

    subsidy = _constant_source_by_unit(
        person,
        membership_column="person_spm_unit_id",
        source_column="SPM_CAPHOUSESUB",
        unit_ids=spm_unit["spm_unit_id"],
    )
    if (subsidy < 0.0).any():
        raise ValueError("US housing source SPM_CAPHOUSESUB contains negative values.")
    raw_spm_tenure = _constant_source_by_unit(
        person,
        membership_column="person_spm_unit_id",
        source_column="SPM_TENMORTSTATUS",
        unit_ids=spm_unit["spm_unit_id"],
    )
    raw_spm_codes = raw_spm_tenure.astype(np.int64)
    if not np.array_equal(raw_spm_tenure, raw_spm_codes):
        raise ValueError("US housing source SPM_TENMORTSTATUS has non-integer codes.")
    unknown_spm_codes = sorted(set(raw_spm_codes) - set(_SPM_TENURE_MAP))
    if unknown_spm_codes:
        raise ValueError(
            "US housing source SPM_TENMORTSTATUS contains unknown code(s): "
            f"{unknown_spm_codes}."
        )

    return frame.with_columns(
        "household",
        tenure_type=np.asarray(
            [_HOUSEHOLD_TENURE_MAP[code] for code in raw_household_codes], dtype=object
        ),
    ).with_columns(
        "spm_unit",
        receives_housing_assistance=subsidy > 0.0,
        takes_up_housing_assistance_if_eligible=subsidy > 0.0,
        spm_unit_tenure_type=np.asarray(
            [_SPM_TENURE_MAP[code] for code in raw_spm_codes], dtype=object
        ),
    )


def _person_numeric(person: pd.DataFrame, *columns: str) -> np.ndarray:
    for column in columns:
        if column in person.columns:
            values = pd.to_numeric(person[column], errors="coerce").to_numpy(
                dtype=np.float64
            )
            if not np.isfinite(values).all():
                raise ValueError(
                    f"US housing recipient column {column!r} contains nonfinite values."
                )
            return values
    raise ValueError(
        f"US housing recipient is missing every alternative column: {list(columns)}."
    )


def _person_sum(person: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    present = [column for column in columns if column in person.columns]
    if not present:
        raise ValueError(
            f"US housing recipient is missing component column(s): {list(columns)}."
        )
    values = np.zeros(len(person), dtype=np.float64)
    for column in present:
        values += _person_numeric(person, column)
    return values


def _strict_boolean_signal(
    values: pd.Series,
) -> tuple[np.ndarray, int, int]:
    """Normalize boolean/0/1 values while retaining missing/invalid counts."""

    raw = values.to_numpy(dtype=object)
    normalized = np.zeros(len(raw), dtype=bool)
    missing = 0
    invalid = 0
    for index, value in enumerate(raw):
        if pd.isna(value):
            missing += 1
            continue
        if isinstance(value, (bool, np.bool_)):
            normalized[index] = bool(value)
            continue
        if isinstance(value, (int, np.integer, float, np.floating)):
            numeric = float(value)
            if np.isfinite(numeric) and numeric in (0.0, 1.0):
                normalized[index] = numeric == 1.0
                continue
        invalid += 1
    return normalized, missing, invalid


def _recipient_head_features(
    frame: Frame,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    person = frame.table("person")
    household = frame.table("household")
    _required_columns(
        person,
        (
            "person_household_id",
            "is_household_head",
            "age",
            "is_female",
            "employment_income_before_lsr",
            "self_employment_income_before_lsr",
        ),
        "person",
    )
    _required_columns(
        household,
        ("household_id", "state_fips", "tenure_type"),
        "household",
    )

    head_mask = person["is_household_head"].fillna(False).astype(bool).to_numpy()
    heads = person.loc[head_mask]
    head_ids = heads["person_household_id"].to_numpy()
    if pd.Index(head_ids).duplicated().any():
        raise ValueError("US housing recipient selected multiple heads per household.")
    household_ids = household["household_id"].to_numpy()
    missing = sorted(set(household_ids) - set(head_ids))
    extra = sorted(set(head_ids) - set(household_ids))
    if missing or extra:
        raise ValueError(
            "US housing household-head alignment failed: "
            f"missing={missing[:5]}, extra={extra[:5]}."
        )

    tenure = household["tenure_type"].astype(str)
    unknown = sorted(set(tenure) - _HOUSEHOLD_TENURE_VALUES)
    if unknown:
        raise ValueError(
            f"US housing recipient has unknown tenure value(s): {unknown}."
        )
    tenure_by_id = pd.Series(tenure.to_numpy(), index=household_ids)
    state_by_id = pd.Series(
        pd.to_numeric(household["state_fips"], errors="coerce").to_numpy(),
        index=household_ids,
    )
    size_by_id = person["person_household_id"].value_counts(sort=False)

    social_security = _person_sum(
        person,
        (
            "social_security_retirement",
            "social_security_disability",
            "social_security_survivors",
            "social_security_dependents",
        ),
    )
    pension_income = _person_sum(
        person,
        (
            "taxable_private_pension_income",
            "tax_exempt_private_pension_income",
            "taxable_public_pension_income",
            "tax_exempt_public_pension_income",
        ),
    )
    all_features = pd.DataFrame(
        {
            "is_household_head": np.ones(len(person), dtype=np.float64),
            "age": _person_numeric(person, "age", "A_AGE"),
            "is_male": (~person["is_female"].fillna(False).astype(bool)).to_numpy(
                dtype=np.float64
            ),
            "employment_income": _person_numeric(
                person, "employment_income_before_lsr"
            ),
            "self_employment_income": _person_numeric(
                person, "self_employment_income_before_lsr"
            ),
            "social_security": social_security,
            "pension_income": pension_income,
        },
        index=person.index,
    ).loc[head_mask]
    all_features["tenure_type"] = pd.Series(head_ids).map(tenure_by_id).to_numpy()
    all_features["state_code_str"] = np.asarray(
        [f"{int(value):02d}" for value in pd.Series(head_ids).map(state_by_id)],
        dtype=object,
    )
    all_features["household_size"] = pd.Series(head_ids).map(size_by_id).to_numpy()
    all_features.index = head_ids
    aligned = all_features.reindex(household_ids)
    for column in set(ACS_RENT_PREDICTORS) - set(_ACS_CATEGORICAL_PREDICTORS):
        numeric = pd.to_numeric(aligned[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if not np.isfinite(numeric).all():
            raise ValueError(
                f"US housing recipient predictor {column!r} contains nonfinite values."
            )
        aligned[column] = numeric
    return (
        aligned.loc[:, list(ACS_RENT_PREDICTORS)],
        aligned["tenure_type"].to_numpy(),
        head_mask,
    )


def _encode_acs_predictors(
    training: pd.DataFrame,
    prediction: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
    """Dummy-encode the retired QRF's string predictors without ordinality."""

    numeric_predictors = tuple(
        predictor
        for predictor in ACS_RENT_PREDICTORS
        if predictor not in _ACS_CATEGORICAL_PREDICTORS
    )
    encoded_training = training.loc[:, numeric_predictors].copy()
    encoded_prediction = prediction.loc[:, numeric_predictors].copy()
    encoded_columns = list(numeric_predictors)
    for column in _ACS_CATEGORICAL_PREDICTORS:
        training_values = training[column].astype(str)
        prediction_values = prediction[column].astype(str)
        levels = tuple(sorted(training_values.unique()))
        unknown = sorted(set(prediction_values.unique()) - set(levels))
        if unknown:
            raise ValueError(
                f"ACS housing recipient {column!r} has donor-unsupported value(s): "
                f"{unknown}."
            )
        if not levels:
            raise ValueError(
                f"ACS housing donor categorical predictor {column!r} is empty."
            )
        for level in levels[1:]:
            dummy = f"{column}__{level}"
            encoded_training[dummy] = training_values.eq(level).to_numpy(
                dtype=np.float64
            )
            encoded_prediction[dummy] = prediction_values.eq(level).to_numpy(
                dtype=np.float64
            )
            encoded_columns.append(dummy)
    return encoded_training, encoded_prediction, tuple(encoded_columns)


def _stable_string_hash(value: str) -> np.uint64:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "overflow encountered", RuntimeWarning)
        result = np.uint64(0)
        for byte in value.encode("utf-8"):
            result = result * np.uint64(31) + np.uint64(byte)
        result = result ^ (result >> np.uint64(33))
        result = result * np.uint64(0xFF51AFD7ED558CCD)
        result = result ^ (result >> np.uint64(33))
    return result


def _archived_training_rng(*, salt: str | None = None) -> np.random.Generator:
    key = "legacy_acs_rent_training_sample"
    if salt is not None:
        key = f"{key}:{salt}"
    return np.random.default_rng(int(_stable_string_hash(key)) % (2**63))


def _sample_acs_training_rows(
    donor: pd.DataFrame, *, target: str, tenure: str, allocation: str
) -> pd.DataFrame:
    """Sample unallocated heads in the target tenure, including genuine zeros."""

    eligible = (
        donor["tenure_type"].astype(str).eq(tenure).to_numpy()
        & np.isfinite(donor[target].to_numpy(dtype=np.float64))
        & ~donor[allocation].astype(bool).to_numpy()
    )
    positions = np.flatnonzero(eligible)
    if not len(positions):
        raise ValueError(
            f"ACS {target} donor has no unallocated {tenure} training rows."
        )
    if len(positions) > _MAX_TRAIN_SAMPLES:
        positions = np.asarray(
            _archived_training_rng(salt=target).choice(
                positions,
                size=_MAX_TRAIN_SAMPLES,
                replace=False,
            ),
            dtype=np.int64,
        )
    return donor.iloc[positions].copy().reset_index(drop=True)


def impute_us_pre_subsidy_rent(
    frame: Frame,
    donor: pd.DataFrame,
    *,
    seed: int,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
) -> np.ndarray:
    """Draw annual ACS rent once per CPS renter household and place it on the head.

    Both training and prediction are conditioned strictly on renter households
    (``tenure_type == "RENTED"``). Owner and no-cash-rent heads receive exact
    zero rent without entering the QRF.
    """

    return _draw_acs_head_amount(
        frame,
        donor,
        _recipient_head_features(frame),
        seed=seed,
        n_estimators=n_estimators,
    )


def _draw_acs_head_amount(
    frame: Frame,
    donor: pd.DataFrame,
    heads: tuple[pd.DataFrame, np.ndarray, np.ndarray],
    *,
    seed: int,
    n_estimators: int,
    target: str = "rent",
    tenure: str = _ACS_RENT_TENURE_FILTER,
    allocation: str = _DONOR_ALLOCATION_COLUMN,
    growth: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Fit one tenure-specific forest and match draws to heads by household ID.

    ``growth`` multiplies the named training columns before the fit.
    """

    required = (
        *ACS_RENT_PREDICTORS,
        "tenure_type",
        target,
        allocation,
        _DONOR_WEIGHT_COLUMN,
    )
    missing = [column for column in required if column not in donor.columns]
    if missing:
        raise ValueError(f"ACS {target} donor table missing column(s): {missing}.")
    features, tenures, head_mask = heads
    eligible = tenures == tenure
    if not eligible.any():
        return np.zeros(frame.n("person"), dtype=np.float64)
    fit_frame = _sample_acs_training_rows(
        donor.loc[:, required], target=target, tenure=tenure, allocation=allocation
    )
    for column in (*ACS_RENT_PREDICTORS, target, _DONOR_WEIGHT_COLUMN):
        if column in _ACS_CATEGORICAL_PREDICTORS:
            continue
        fit_frame[column] = pd.to_numeric(fit_frame[column], errors="coerce")
        if not np.isfinite(fit_frame[column].to_numpy(dtype=np.float64)).all():
            raise ValueError(
                f"ACS {target} donor column {column!r} contains nonfinite values."
            )
    for column, factor in (growth or {}).items():
        fit_frame[column] = fit_frame[column] * factor
    if (fit_frame[target] < 0.0).any():
        raise ValueError(f"ACS {target} donor contains negative {target} values.")
    if (fit_frame[_DONOR_WEIGHT_COLUMN] < 0.0).any():
        raise ValueError(f"ACS {target} donor weights must be nonnegative.")
    if float(fit_frame[_DONOR_WEIGHT_COLUMN].sum()) <= 0.0:
        raise ValueError(f"ACS {target} donor sampled weights sum to zero.")

    global QRF
    if QRF is None:
        from importlib import import_module

        QRF = import_module("microcosm.fit").QRF
    training, recipients, predictors = _encode_acs_predictors(
        fit_frame, features.loc[eligible]
    )
    for column in (target, _DONOR_WEIGHT_COLUMN):
        training[column] = fit_frame[column].to_numpy(dtype=np.float64)
    fitted = QRF(n_estimators=int(n_estimators), seed=int(seed)).fit(
        training,
        predictors=list(predictors),
        targets=[target],
        weights=_DONOR_WEIGHT_COLUMN,
    )
    draws = pd.to_numeric(fitted.predict(recipients)[target], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(draws).all():
        raise ValueError(f"ACS {target} QRF produced nonfinite predictions.")
    # Heads need not appear in household order. Nonrecipients get exact zero.
    by_household = pd.Series(np.maximum(draws, 0.0), index=recipients.index)
    head_household_ids = frame.table("person")["person_household_id"].to_numpy()[
        head_mask
    ]
    amounts = np.zeros(frame.n("person"), dtype=np.float64)
    amounts[head_mask] = by_household.reindex(head_household_ids, fill_value=0.0)
    return amounts


def _person_puf_predictors(
    frame: Frame,
    *,
    row_positions: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build the retired eight CPS-to-PUF receiver predictors on people.

    When ``row_positions`` is supplied, person-level predictor extraction and
    finiteness checks run strictly on those rows while ``tax_unit_count_dependents``
    retains full tax-unit membership across all people in ``frame``.
    """

    person = frame.table("person")
    tax_unit = frame.table("tax_unit")
    social_security_columns = (
        "social_security_retirement",
        "social_security_disability",
        "social_security_dependents",
        "social_security_survivors",
    )
    needed_columns: list[str] = ["person_tax_unit_id"]
    for candidates in (
        ("age", "A_AGE"),
        ("is_male", "is_female", "A_SEX"),
        ("has_esi",),
        ("employment_income_before_lsr", "WSAL_VAL"),
        ("self_employment_income_before_lsr", "SEMP_VAL"),
    ):
        chosen = next((col for col in candidates if col in person.columns), None)
        if chosen is not None and chosen not in needed_columns:
            needed_columns.append(chosen)
    if all(column in person.columns for column in social_security_columns):
        needed_columns.extend(
            col for col in social_security_columns if col not in needed_columns
        )
    elif "SS_VAL" in person.columns and "SS_VAL" not in needed_columns:
        needed_columns.append("SS_VAL")
    projected = person.loc[:, needed_columns]
    selected = projected if row_positions is None else projected.iloc[row_positions]
    predictors = pd.DataFrame(index=selected.index)
    predictors["age"] = _person_numeric(selected, "age", "A_AGE")
    if "is_male" in selected:
        predictors["is_male"] = (
            selected["is_male"].fillna(False).astype(bool).to_numpy(dtype=bool)
        )
    elif "is_female" in selected:
        predictors["is_male"] = (
            ~selected["is_female"].fillna(False).astype(bool).to_numpy(dtype=bool)
        )
    elif "A_SEX" in selected:
        predictors["is_male"] = _person_numeric(selected, "A_SEX") == 1
    else:
        raise ValueError(
            "US housing PUF imputation requires is_male, is_female, or A_SEX."
        )
    if "has_esi" not in selected:
        raise ValueError("US housing PUF imputation requires person.has_esi.")
    predictors["has_esi"] = (
        selected["has_esi"].fillna(False).astype(bool).to_numpy(dtype=bool)
    )

    filing_status_column = next(
        (
            column
            for column in ("filing_status_input", "filing_status")
            if column in tax_unit
        ),
        None,
    )
    if filing_status_column is None:
        raise ValueError("US housing PUF imputation requires tax-unit filing status.")
    filing_status = tax_unit[filing_status_column].map(
        lambda value: (
            value.decode() if isinstance(value, (bytes, np.bytes_)) else str(value)
        )
    )
    joint_by_id = pd.Series(
        filing_status.eq("JOINT").to_numpy(),
        index=tax_unit["tax_unit_id"].to_numpy(),
    )
    predictors["tax_unit_is_joint"] = (
        selected["person_tax_unit_id"]
        .map(joint_by_id)
        .fillna(False)
        .astype(bool)
        .to_numpy(dtype=bool)
    )
    if "tax_unit_role_input" not in person:
        raise ValueError(
            "US housing PUF imputation requires tax_unit_role_input to count "
            "dependents."
        )
    dependent = (
        person["tax_unit_role_input"]
        .map(
            lambda value: (
                value.decode() if isinstance(value, (bytes, np.bytes_)) else str(value)
            )
        )
        .eq("DEPENDENT")
    )
    full_dependents = (
        dependent.groupby(person["person_tax_unit_id"])
        .transform("sum")
        .to_numpy(dtype=np.float64)
    )
    predictors["tax_unit_count_dependents"] = (
        full_dependents if row_positions is None else full_dependents[row_positions]
    )
    predictors["employment_income"] = _person_numeric(
        selected, "employment_income_before_lsr", "WSAL_VAL"
    )
    predictors["self_employment_income"] = _person_numeric(
        selected, "self_employment_income_before_lsr", "SEMP_VAL"
    )
    if all(column in selected for column in social_security_columns):
        predictors["social_security"] = _person_sum(selected, social_security_columns)
    else:
        predictors["social_security"] = _person_numeric(selected, "SS_VAL")
    return predictors


def impute_us_housing_assistance_to_puf_support(
    frame: Frame,
    *,
    seed: int,
    n_estimators: int = US_HOUSING_ASSISTANCE_PUF_N_ESTIMATORS,
    max_train_samples: int = US_HOUSING_ASSISTANCE_PUF_MAX_TRAIN_SAMPLES,
) -> Frame:
    """Replace only the PUF clone's housing-assistance receipt flag by QRF.

    The archived extended-CPS stage included this one housing leaf in its
    common eight-predictor CPS-to-PUF fit, then reduced person predictions to
    the SPM unit by first-person value.  Microcosm conditions both training and
    prediction strictly on renter SPM units
    (``spm_unit_tenure_type == "RENTER"``) and sets non-renter PUF SPM units to
    ``False`` without entering the QRF.  The measured ASEC half remains exact;
    rent and both tenure enums are cloned unchanged.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("US housing inputs require the US schema.")
    us_housing_inputs_stage_spec()
    person = frame.table("person")
    spm_unit = frame.table("spm_unit")
    _required_columns(
        person,
        ("person_spm_unit_id", "person_id"),
        "person",
    )
    _required_columns(
        spm_unit,
        (
            "spm_unit_id",
            "spm_unit_tenure_type",
            "receives_housing_assistance",
            "takes_up_housing_assistance_if_eligible",
        ),
        "spm_unit",
    )
    if not has_support_role_metadata(person, entity="person"):
        raise ValueError("US housing PUF imputation requires person support metadata.")
    if not has_support_role_metadata(spm_unit, entity="spm_unit"):
        raise ValueError(
            "US housing PUF imputation requires SPM-unit support metadata."
        )
    if pd.Index(spm_unit["spm_unit_id"]).duplicated().any():
        raise ValueError("US housing PUF imputation requires unique spm_unit_id values.")
    spm_tenure = _decode_text_series(
        spm_unit["spm_unit_tenure_type"], strict_utf8=True
    )
    if spm_tenure.isna().any():
        raise ValueError(
            "US housing PUF imputation requires non-null spm_unit_tenure_type values."
        )
    unknown_spm_tenure = sorted(set(spm_tenure) - _SPM_TENURE_VALUES)
    if unknown_spm_tenure:
        raise ValueError(
            "US housing PUF imputation has unknown spm_unit_tenure_type value(s): "
            f"{unknown_spm_tenure}."
        )
    receipt_values, receipt_missing, receipt_invalid = _strict_boolean_signal(
        spm_unit["receives_housing_assistance"]
    )
    take_up_values, take_up_missing, take_up_invalid = _strict_boolean_signal(
        spm_unit["takes_up_housing_assistance_if_eligible"]
    )
    if receipt_missing or receipt_invalid or take_up_missing or take_up_invalid:
        raise ValueError(
            "US housing PUF imputation requires complete boolean receipt/take-up "
            "anchors; "
            f"receipt_missing={receipt_missing}, receipt_invalid={receipt_invalid}, "
            f"take_up_missing={take_up_missing}, take_up_invalid={take_up_invalid}."
        )
    mismatches = int(np.count_nonzero(receipt_values != take_up_values))
    if mismatches:
        raise ValueError(
            "US housing PUF imputation requires take-up to equal measured receipt "
            f"before fitting; mismatches={mismatches}."
        )
    spm_unit_ids = spm_unit["spm_unit_id"].to_numpy()
    spm_roles = support_role_series(spm_unit, entity="spm_unit")
    asec_units = spm_roles.eq(BASE_ASEC_SUPPORT_CHANNEL).to_numpy()
    puf_units = spm_roles.eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL).to_numpy()
    spm_is_renter = spm_tenure.eq(_SPM_HOUSING_ASSISTANCE_TENURE_FILTER).to_numpy()
    asec_nonrenter_assisted = int(
        np.count_nonzero(asec_units & ~spm_is_renter & receipt_values)
    )
    if asec_nonrenter_assisted:
        raise ValueError(
            "US housing PUF imputation found ASEC housing assistance outside "
            f"renter SPM units: {asec_nonrenter_assisted}."
        )
    receipt_by_unit = pd.Series(receipt_values, index=spm_unit_ids)
    person_target = person["person_spm_unit_id"].map(receipt_by_unit)
    if person_target.isna().any():
        bad = person.loc[person_target.isna(), "person_spm_unit_id"].head().tolist()
        raise ValueError(
            f"US housing assistance target does not cover person SPM unit id(s) {bad}."
        )
    renter_by_unit = pd.Series(spm_is_renter, index=spm_unit_ids)
    person_is_renter_mapped = person["person_spm_unit_id"].map(renter_by_unit)
    if person_is_renter_mapped.isna().any():
        bad = (
            person.loc[person_is_renter_mapped.isna(), "person_spm_unit_id"]
            .head()
            .tolist()
        )
        raise ValueError(
            f"US housing tenure does not cover person SPM unit id(s) {bad}."
        )
    person_is_renter = person_is_renter_mapped.to_numpy(dtype=bool)

    role = support_role_series(person, entity="person")
    role_by_unit = pd.Series(spm_roles.to_numpy(dtype=object), index=spm_unit_ids)
    person_unit_role = person["person_spm_unit_id"].map(role_by_unit)
    mismatched_roles = int(
        np.count_nonzero(
            person_unit_role.to_numpy(dtype=object) != role.to_numpy(dtype=object)
        )
    )
    if mismatched_roles:
        raise ValueError(
            "US housing PUF imputation found person/SPM-unit support-channel "
            f"mismatch on {mismatched_roles} person row(s)."
        )
    asec_mask = (role == BASE_ASEC_SUPPORT_CHANNEL).to_numpy(dtype=bool)
    puf_mask = (role == PUF_TAX_DETAIL_SUPPORT_CHANNEL).to_numpy(dtype=bool)
    if not asec_mask.any() or not puf_mask.any():
        raise ValueError(
            "US housing PUF imputation requires nonempty ASEC and PUF-tax-detail "
            "support channels."
        )
    asec_renter_mask = asec_mask & person_is_renter
    puf_renter_mask = puf_mask & person_is_renter
    person_result = person_target.to_numpy(dtype=bool).copy()
    person_result[puf_mask] = False

    if puf_renter_mask.any():
        if not asec_renter_mask.any():
            raise ValueError(
                "US housing PUF imputation requires nonempty ASEC renter "
                "training rows."
            )
        asec_renter_positions = np.flatnonzero(asec_renter_mask)
        puf_renter_positions = np.flatnonzero(puf_renter_mask)
        training = _person_puf_predictors(
            frame, row_positions=asec_renter_positions
        )
        predictor_names = tuple(training.columns)
        training["receives_housing_assistance"] = person_target.to_numpy(
            dtype=np.float64
        )[asec_renter_positions]
        weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)[
            asec_renter_positions
        ]
        if not np.isfinite(weights).all() or (weights < 0.0).any():
            raise ValueError(
                "US housing PUF QRF person weights must be finite/nonnegative."
            )
        if float(weights.sum()) <= 0.0:
            raise ValueError("US housing PUF QRF person weights sum to zero.")
        if len(training) > int(max_train_samples):
            selected_positions = (
                pd.RangeIndex(len(training))
                .to_series()
                .sample(n=int(max_train_samples), random_state=int(seed))
                .to_numpy(dtype=np.int64)
            )
            training = training.iloc[selected_positions]
            weights = weights[selected_positions]
            if float(weights.sum()) <= 0.0:
                raise ValueError(
                    "US housing PUF QRF sampled person weights sum to zero."
                )
        test = _person_puf_predictors(frame, row_positions=puf_renter_positions)
        for column in (*predictor_names, "receives_housing_assistance"):
            training[column] = pd.to_numeric(training[column], errors="coerce")
            if not np.isfinite(training[column].to_numpy(dtype=np.float64)).all():
                raise ValueError(
                    f"US housing PUF QRF training column {column!r} is nonfinite."
                )
        for column in predictor_names:
            test[column] = pd.to_numeric(test[column], errors="coerce")
            if not np.isfinite(test[column].to_numpy(dtype=np.float64)).all():
                raise ValueError(
                    f"US housing PUF QRF prediction column {column!r} is nonfinite."
                )

        global QRF
        if QRF is None:
            from importlib import import_module

            QRF = import_module("microcosm.fit").QRF
        fitted = QRF(n_estimators=int(n_estimators), seed=int(seed)).fit(
            training,
            predictors=list(predictor_names),
            targets=["receives_housing_assistance"],
            weights=weights,
        )
        predicted = pd.to_numeric(
            fitted.predict(test)["receives_housing_assistance"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        if not np.isfinite(predicted).all():
            raise ValueError("US housing PUF QRF produced nonfinite predictions.")
        person_result[puf_renter_positions] = predicted >= 0.5

    unit_values = (
        pd.DataFrame(
            {
                "spm_unit_id": person["person_spm_unit_id"].to_numpy(),
                "value": person_result,
            }
        )
        .groupby("spm_unit_id", sort=False)["value"]
        .first()
    )
    aligned = unit_values.reindex(spm_unit["spm_unit_id"])
    if aligned.isna().any():
        raise ValueError("US housing PUF QRF output does not cover every SPM unit.")
    puf_assigned = aligned.to_numpy(dtype=bool)[puf_units] & spm_is_renter[puf_units]
    final_receipt = receipt_values.copy()
    final_receipt[puf_units] = puf_assigned
    return frame.with_columns(
        "spm_unit",
        receives_housing_assistance=final_receipt,
        takes_up_housing_assistance_if_eligible=final_receipt.copy(),
    )


def _acs_owner_growth(time_period: int) -> dict[str, float]:
    """Return what moves the 2022 tax donor's dollar columns to ``time_period``.

    Property tax grows by the Census total per owner household, and the four
    incomes by owners' income per household. The survey records hold later
    incomes, of 2023 to 2025 in the default pool, and no step ages them. A 2022
    owner matched on them has a higher real income and a higher bill, so scaling
    the tax alone would count income growth twice.
    """

    if time_period not in _ACS_OWNER_TOTALS:
        raise ValueError(
            "Property tax for owner households can be drawn for "
            f"{sorted(_ACS_OWNER_TOTALS)}, not {time_period}. Add that year's "
            "American Community Survey totals to _ACS_OWNER_TOTALS first."
        )
    households, income, tax = _ACS_OWNER_TOTALS[time_period]
    donor_households, donor_income, donor_tax = _ACS_OWNER_TOTALS[_ACS_DONOR_YEAR]
    income_growth = (income / households) / (donor_income / donor_households)
    tax_growth = (tax / households) / (donor_tax / donor_households)
    return {
        **dict.fromkeys(_ACS_DOLLAR_PREDICTORS, income_growth),
        _DONOR_REAL_ESTATE_TAX_COLUMN: tax_growth,
    }


def with_us_housing_inputs(
    frame: Frame,
    *,
    seed: int,
    time_period: int,
    acs_rent_donor: pd.DataFrame,
    n_estimators: int = _DEFAULT_N_ESTIMATORS,
) -> Frame:
    """Materialize source-backed housing and tenure inputs on a US frame.

    Every frame gets all six inputs again, even one that passes the signal gate:
    an amount doesn't say which year's dollars it is in. ASEC supplies tenure and
    assistance. Separate ACS models draw rent for renter heads, in 2022 dollars,
    and property tax for owner heads, in ``time_period`` dollars. Callers gate
    the result.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("US housing inputs require the US schema.")
    us_housing_inputs_stage_spec()
    growth = _acs_owner_growth(time_period)
    carried = derive_us_housing_inputs(frame)
    heads = _recipient_head_features(carried)
    rent = _draw_acs_head_amount(
        carried, acs_rent_donor, heads, seed=seed, n_estimators=n_estimators
    )
    # Leave rent on the original build seed. Use a dedicated stream for #2242.
    tax_seed = np.random.SeedSequence([int(seed), 2242]).generate_state(1)[0]
    taxes = _draw_acs_head_amount(
        carried,
        acs_rent_donor,
        heads,
        seed=int(tax_seed),
        n_estimators=n_estimators,
        target=_DONOR_REAL_ESTATE_TAX_COLUMN,
        tenure=_ACS_OWNER_TENURE_FILTER,
        allocation=_DONOR_REAL_ESTATE_TAX_ALLOCATION_COLUMN,
        growth=growth,
    )
    return carried.with_columns(
        "person", pre_subsidy_rent=rent, real_estate_taxes=taxes
    )


def us_housing_inputs_summary(frame: Frame) -> dict[str, object]:
    """Return weighted signal and entity-coherence diagnostics."""

    person = frame.table("person")
    household = frame.table("household")
    spm_unit = frame.table("spm_unit")
    rent = pd.to_numeric(person["pre_subsidy_rent"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    person_weights = np.asarray(
        frame.resolve_weights("person").values, dtype=np.float64
    )
    total_person_weight = float(person_weights.sum())
    positive_rent = np.isfinite(rent) & (rent > 0.0)
    rent_share = (
        float(person_weights[positive_rent].sum()) / total_person_weight
        if total_person_weight > 0.0
        else 0.0
    )

    head = person["is_household_head"].fillna(False).astype(bool).to_numpy()
    household_tenure = _decode_text_series(
        household["tenure_type"], strict_utf8=False
    )
    tenure_by_household = pd.Series(
        household_tenure.to_numpy(),
        index=household["household_id"].to_numpy(),
    )
    person_tenure = person["person_household_id"].map(tenure_by_household)
    nonrenter_positive = (
        positive_rent & ~person_tenure.eq(_ACS_RENT_TENURE_FILTER).to_numpy()
    )

    # Tax-file clones allocate a tax-unit amount across people, so theirs is
    # counted by household, apart from the survey's.
    survey = np.ones(len(person), dtype=bool)
    tax_file = np.zeros(len(person), dtype=bool)
    if has_support_role_metadata(person, entity="person"):
        role = support_role_series(person, entity="person")
        survey = role.eq(BASE_ASEC_SUPPORT_CHANNEL).to_numpy()
        tax_file = role.eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL).to_numpy()
    taxes = pd.to_numeric(person["real_estate_taxes"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    positive_tax = survey & np.isfinite(taxes) & (taxes > 0.0)
    owner = person_tenure.eq(_ACS_OWNER_TENURE_FILTER).to_numpy()
    household_ids = household["household_id"]
    membership = person["person_household_id"]
    survey_owners = household_ids.isin(membership[survey & owner]).to_numpy()
    # Each household's tax on its owner head, and zero where that head pays none.
    owner_tax = (
        pd.Series(np.where(positive_tax & owner & head, taxes, 0.0))
        .groupby(membership.to_numpy())
        .sum()
        .reindex(household_ids, fill_value=0.0)
        .to_numpy()
    )
    weights = np.asarray(frame.resolve_weights("household").values, dtype=np.float64)
    owner_weight = float(weights[survey_owners].sum())
    tax_share = (
        float(weights[owner_tax > 0.0].sum()) / owner_weight
        if owner_weight > 0
        else 0.0
    )
    tax_mean = float(weights @ owner_tax) / owner_weight if owner_weight > 0 else 0.0
    homeowner = person_tenure.isin(_HOMEOWNER_TENURES).to_numpy()
    tax_file_owners = household_ids.isin(membership[tax_file & homeowner]).to_numpy()
    tax_file_paying = household_ids.isin(
        membership[tax_file & np.isfinite(taxes) & (taxes > 0.0)]
    ).to_numpy()
    tax_file_owner_weight = float(weights[tax_file_owners].sum())
    # None where the frame has no tax-file owners: there is no share to check.
    tax_file_share = (
        float(weights[tax_file_owners & tax_file_paying].sum()) / tax_file_owner_weight
        if tax_file_owner_weight > 0
        else None
    )

    receives, receives_missing, receives_invalid = _strict_boolean_signal(
        spm_unit["receives_housing_assistance"]
    )
    takes_up, takes_up_missing, takes_up_invalid = _strict_boolean_signal(
        spm_unit["takes_up_housing_assistance_if_eligible"]
    )
    spm_tenure = _decode_text_series(
        spm_unit["spm_unit_tenure_type"], strict_utf8=False
    )
    nonrenter_assisted = (
        receives & ~spm_tenure.eq(_SPM_HOUSING_ASSISTANCE_TENURE_FILTER).to_numpy()
    )
    spm_weights = np.asarray(frame.resolve_weights("spm_unit").values, dtype=np.float64)
    total_spm_weight = float(spm_weights.sum())
    receives_share = (
        float(spm_weights[receives].sum()) / total_spm_weight
        if total_spm_weight > 0.0
        else 0.0
    )
    assistance_share_by_channel: dict[str, float] = {}
    assistance_positive_by_channel: dict[str, int] = {}
    has_spm_support_metadata = has_support_role_metadata(
        spm_unit,
        entity="spm_unit",
    )
    if has_spm_support_metadata:
        channels = support_role_series(spm_unit, entity="spm_unit").to_numpy()
        for channel_name in (
            BASE_ASEC_SUPPORT_CHANNEL,
            PUF_TAX_DETAIL_SUPPORT_CHANNEL,
        ):
            channel_mask = channels == channel_name
            if not channel_mask.any():
                continue
            channel_weight = float(spm_weights[channel_mask].sum())
            assistance_share_by_channel[channel_name] = (
                float(spm_weights[channel_mask & receives].sum()) / channel_weight
                if channel_weight > 0.0
                else 0.0
            )
            assistance_positive_by_channel[channel_name] = int(
                np.count_nonzero(channel_mask & receives)
            )
    household_values = sorted(set(household_tenure.dropna()))
    tax_file_households = household_ids.isin(membership[tax_file]).to_numpy()
    survey_household_values = sorted(
        set(household_tenure[~tax_file_households].dropna())
    )
    spm_values = sorted(set(spm_tenure.dropna()))
    return {
        "pre_subsidy_rent_share": rent_share,
        "pre_subsidy_rent_share_band": list(_RENT_SHARE_BAND),
        "pre_subsidy_rent_total": float(np.nansum(rent * person_weights)),
        "pre_subsidy_rent_unweighted_total": float(np.nansum(rent)),
        "real_estate_taxes_owner_share": tax_share,
        "real_estate_taxes_owner_share_band": list(_OWNER_TAX_SHARE_BAND),
        "real_estate_taxes_owner_mean": tax_mean,
        "real_estate_taxes_owner_mean_band": list(_OWNER_TAX_MEAN_BAND),
        "real_estate_taxes_tax_file_owner_share": tax_file_share,
        "real_estate_taxes_tax_file_owner_share_band": list(
            _TAX_FILE_OWNER_TAX_SHARE_BAND
        ),
        "positive_real_estate_taxes_tax_file_nonowner_households": int(
            np.count_nonzero(tax_file_paying & ~tax_file_owners)
        ),
        "nonfinite_real_estate_taxes": int(
            np.count_nonzero(survey & ~np.isfinite(taxes))
        ),
        "negative_real_estate_taxes": int(np.count_nonzero(survey & (taxes < 0))),
        "nonfinite_tax_file_real_estate_taxes": int(
            np.count_nonzero(tax_file & ~np.isfinite(taxes))
        ),
        "negative_tax_file_real_estate_taxes": int(
            np.count_nonzero(tax_file & (taxes < 0))
        ),
        "positive_real_estate_taxes_nonhead": int(
            np.count_nonzero(positive_tax & ~head)
        ),
        "positive_real_estate_taxes_nonowner": int(
            np.count_nonzero(positive_tax & ~owner)
        ),
        "housing_assistance_share": receives_share,
        "housing_assistance_share_band": list(_HOUSING_ASSISTANCE_SHARE_BAND),
        "housing_assistance_receipt_missing_count": receives_missing,
        "housing_assistance_receipt_invalid_count": receives_invalid,
        "housing_assistance_take_up_missing_count": takes_up_missing,
        "housing_assistance_take_up_invalid_count": takes_up_invalid,
        "housing_assistance_take_up_source_mismatch_count": int(
            np.count_nonzero(takes_up != receives)
        ),
        "housing_assistance_nonrenter": int(np.count_nonzero(nonrenter_assisted)),
        "housing_assistance_share_by_support_channel": assistance_share_by_channel,
        "housing_assistance_positive_by_support_channel": (
            assistance_positive_by_channel
        ),
        "has_spm_support_channel_metadata": has_spm_support_metadata,
        "nonfinite_rent": int(np.count_nonzero(~np.isfinite(rent))),
        "negative_rent": int(np.count_nonzero(rent < 0.0)),
        "positive_rent_nonhead": int(np.count_nonzero(positive_rent & ~head)),
        "positive_rent_nonrenter": int(np.count_nonzero(nonrenter_positive)),
        "household_tenure_values": household_values,
        "survey_household_tenure_values": survey_household_values,
        "spm_tenure_values": spm_values,
        "missing_household_tenure": int(household_tenure.isna().sum()),
        "missing_spm_tenure": int(spm_tenure.isna().sum()),
        "unknown_household_tenure_values": sorted(
            set(household_values) - _HOUSEHOLD_TENURE_VALUES
        ),
        "unknown_spm_tenure_values": sorted(set(spm_values) - _SPM_TENURE_VALUES),
    }


def us_housing_inputs_signal_gate(frame: Frame) -> GateResult:
    """Require plausible non-default signal for all six restored inputs.

    Survey property tax may sit only on owner heads. Check its positive
    share and its mean among survey owner households using household weights.
    On the tax-file half, check the share of owner households with any, on
    whichever person. No tax-file household that rents may have some.
    Positive rent may sit only on the head of a renter household. Rent written
    to anyone in an owner or no-cash-rent household fails; rent moved from one
    renter household's head to another's passes. Housing assistance may sit
    only on renter SPM units (``spm_unit_tenure_type == "RENTER"``).
    """

    missing: list[str] = []
    for entity, columns in (
        ("person", US_HOUSING_PERSON_OUTPUT_COLUMNS),
        ("spm_unit", US_HOUSING_SPM_UNIT_OUTPUT_COLUMNS),
        ("household", US_HOUSING_HOUSEHOLD_OUTPUT_COLUMNS),
    ):
        table = frame.table(entity)
        missing.extend(
            f"{entity}.{column}" for column in columns if column not in table.columns
        )
    if missing:
        return GateResult(
            name="housing_inputs_signal",
            passed=False,
            failures=(f"columns missing: {missing}.",),
            details={"missing": missing},
        )
    person = frame.table("person")
    required_person = ("is_household_head", "person_household_id")
    missing_support = [column for column in required_person if column not in person]
    if missing_support:
        return GateResult(
            name="housing_inputs_signal",
            passed=False,
            failures=(f"person support columns missing: {missing_support}.",),
            details={"missing": missing_support},
        )

    summary = us_housing_inputs_summary(frame)
    failures: list[str] = []
    for key, label in (
        (
            "housing_assistance_receipt_missing_count",
            "receives_housing_assistance missing values",
        ),
        (
            "housing_assistance_receipt_invalid_count",
            "receives_housing_assistance invalid non-boolean values",
        ),
        (
            "housing_assistance_take_up_missing_count",
            "takes_up_housing_assistance_if_eligible missing values",
        ),
        (
            "housing_assistance_take_up_invalid_count",
            "takes_up_housing_assistance_if_eligible invalid non-boolean values",
        ),
    ):
        count = int(summary[key])
        if count:
            failures.append(f"{label}: {count}.")
    take_up_mismatches = int(
        summary["housing_assistance_take_up_source_mismatch_count"]
    )
    if take_up_mismatches:
        failures.append(
            "takes_up_housing_assistance_if_eligible differs from measured "
            f"receives_housing_assistance on {take_up_mismatches} SPM unit(s)."
        )
    for key, label in (
        ("nonfinite_rent", "nonfinite pre_subsidy_rent"),
        ("negative_rent", "negative pre_subsidy_rent"),
        ("positive_rent_nonhead", "positive rent on non-head people"),
        ("positive_rent_nonrenter", "positive rent outside renter households"),
        ("nonfinite_real_estate_taxes", "nonfinite survey real_estate_taxes"),
        ("negative_real_estate_taxes", "negative survey real_estate_taxes"),
        (
            "nonfinite_tax_file_real_estate_taxes",
            "nonfinite tax-file real_estate_taxes",
        ),
        ("negative_tax_file_real_estate_taxes", "negative tax-file real_estate_taxes"),
        (
            "positive_real_estate_taxes_nonhead",
            "positive real_estate_taxes on survey non-heads",
        ),
        (
            "positive_real_estate_taxes_nonowner",
            "positive real_estate_taxes outside survey owner households",
        ),
        (
            "positive_real_estate_taxes_tax_file_nonowner_households",
            "tax-file households with real_estate_taxes that own no home",
        ),
        ("housing_assistance_nonrenter", "housing assistance outside renter SPM units"),
    ):
        count = int(summary[key])
        if count:
            failures.append(f"{label}: {count}.")
    for value_key, band_key, label in (
        (
            "pre_subsidy_rent_share",
            "pre_subsidy_rent_share_band",
            "positive pre-subsidy-rent share",
        ),
        (
            "real_estate_taxes_owner_share",
            "real_estate_taxes_owner_share_band",
            "positive real_estate_taxes share among survey owner households",
        ),
        (
            "real_estate_taxes_owner_mean",
            "real_estate_taxes_owner_mean_band",
            "mean real_estate_taxes among survey owner households",
        ),
        (
            "real_estate_taxes_tax_file_owner_share",
            "real_estate_taxes_tax_file_owner_share_band",
            "positive real_estate_taxes share among tax-file owner households",
        ),
        (
            "housing_assistance_share",
            "housing_assistance_share_band",
            "housing-assistance receipt share",
        ),
    ):
        if summary[value_key] is None:
            continue
        value = float(summary[value_key])
        low, high = summary[band_key]
        if not (low <= value <= high):
            failures.append(
                f"{label} {value:.3f} outside plausibility band [{low}, {high}]."
            )
    channel_shares = summary["housing_assistance_share_by_support_channel"]
    if summary["has_spm_support_channel_metadata"]:
        if PUF_TAX_DETAIL_SUPPORT_CHANNEL not in channel_shares:
            failures.append(
                "housing assistance support metadata has no PUF-tax-detail channel."
            )
        else:
            puf_share = float(channel_shares[PUF_TAX_DETAIL_SUPPORT_CHANNEL])
            low, high = _HOUSING_ASSISTANCE_SHARE_BAND
            if not (low <= puf_share <= high):
                failures.append(
                    "PUF-tax-detail housing-assistance receipt share "
                    f"{puf_share:.3f} outside plausibility band [{low}, {high}]."
                )
    # The ASEC groups every owner under OWNED_WITH_MORTGAGE. A tax-file copy may
    # also hold OWNED_OUTRIGHT, so only the other households need the exact set.
    household_values = summary["survey_household_tenure_values"]
    spm_values = summary["spm_tenure_values"]
    if set(household_values) != _EXPECTED_HOUSEHOLD_TENURE_VALUES:
        failures.append(
            "survey household tenure_type does not carry the three locked ASEC "
            f"categories: {household_values}."
        )
    if set(spm_values) != _EXPECTED_SPM_TENURE_VALUES:
        failures.append(
            "spm_unit_tenure_type does not carry the three locked ASEC "
            f"categories: {spm_values}."
        )
    if summary["missing_household_tenure"]:
        failures.append(
            f"missing household tenure values: {summary['missing_household_tenure']}."
        )
    if summary["missing_spm_tenure"]:
        failures.append(
            f"missing SPM tenure values: {summary['missing_spm_tenure']}."
        )
    if summary["unknown_household_tenure_values"]:
        failures.append(
            "unknown household tenure value(s): "
            f"{summary['unknown_household_tenure_values']}."
        )
    if summary["unknown_spm_tenure_values"]:
        failures.append(
            f"unknown SPM tenure value(s): {summary['unknown_spm_tenure_values']}."
        )
    return GateResult(
        name="housing_inputs_signal",
        passed=not failures,
        failures=tuple(failures),
        details=summary,
    )

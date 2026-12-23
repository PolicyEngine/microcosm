"""ASEC-reported retirement contributions split into PolicyEngine leaves.

The retired eCPS pipeline read the measured annual contribution total from
ASEC ``RETCB_VAL`` and allocated it across five account-type inputs.  The
allocation is pinned to the final archived implementation at
``9a823603e6b5fb916d65ec45d74c9c7eb0043db1``:

* ``datasets/cps/cps.py`` lines 1504-1552 gates the self-employed share on
  positive ``SEMP_VAL``, the defined-contribution share on positive
  ``WSAL_VAL``, and the IRA remainder on either earnings source; and
* ``datasets/cps/imputation_parameters.yaml`` lines 24-55 records the
  administrative sources and the four allocation shares.

Survey rows use this split for all five accounts. Copies keep the tax
record's traditional IRA and self-employed pension deductions. The survey
model supplies both workplace plans and the Roth IRA on those rows.
PolicyEngine-US applies the contribution limits.
"""

from __future__ import annotations

from importlib.resources import files
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_manifest import (
    SourceOperationSpec,
    SourceStageSpec,
    load_source_manifest,
)
from microcosm.build.source_runtime import (
    SourceRuntimeConfig,
    SourceRuntimeContext,
    SourceRuntimeError,
    run_source_stage,
)
from microcosm.build.us_runtime.support_provenance import (
    BASE_ASEC_SUPPORT_CHANNEL,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    has_assembled_support_metadata,
    has_support_role_metadata,
    support_gate_source_channel_series,
    support_role_series,
)
from microcosm.build.us_runtime.unit_placement import (
    TAX_UNIT_ROLE_COLUMN,
    tax_unit_filer_mask,
)
from microcosm.build.us_runtime.us_late_overlap_ownership import (
    US_LATE_RETIREMENT_PUF_TARGETS,
)
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "US_RETIREMENT_CONTRIBUTION_NONCONSTANT_PERSON_COLUMNS",
    "US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS",
    "US_RETIREMENT_CONTRIBUTION_REQUIRED_SOURCE_COLUMNS",
    "US_RETIREMENT_CONTRIBUTION_STAGE_NAME",
    "US_RETIREMENT_WORKPLACE_REMOVALS_ATTR",
    "clear_retirement_draws_for_ira",
    "derive_us_retirement_contributions_from_manifest",
    "impute_us_retirement_contributions_to_puf_support_from_manifest",
    "postprocess_us_retirement_contribution_predictions",
    "us_retirement_contributions_signal_gate",
    "us_retirement_contributions_stage_spec",
    "us_retirement_contributions_summary",
    "with_us_retirement_contribution_inputs",
]

QRF: Any | None = None

US_RETIREMENT_CONTRIBUTION_STAGE_NAME = "retirement_contributions"

US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS: tuple[str, ...] = (
    "traditional_401k_contributions_desired",
    "roth_401k_contributions_desired",
    "traditional_ira_contributions_desired",
    "roth_ira_contributions_desired",
    "self_employed_pension_contributions_desired",
)
US_RETIREMENT_CONTRIBUTION_NONCONSTANT_PERSON_COLUMNS = (
    US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
)
US_RETIREMENT_CONTRIBUTION_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "RETCB_VAL",
    "WSAL_VAL",
    "SEMP_VAL",
)

_PERSON_WEIGHT_COLUMN = "person_weight"
_PUF_PREDICTED_COLUMNS = tuple(
    column
    for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
    if column not in US_LATE_RETIREMENT_PUF_TARGETS
)
US_RETIREMENT_WORKPLACE_REMOVALS_ATTR = "retirement_workplace_removals"
_PUF_PREDICTORS: tuple[str, ...] = (
    "age",
    "is_male",
    "has_esi",
    "tax_unit_is_joint",
    "tax_unit_count_dependents",
    "employment_income",
    "self_employment_income",
    "social_security",
)
_PUF_PREDICTOR_PREFIX = "retirement_contribution_predictor_"
_SHARE_PARAMETER_KEYS = frozenset(
    {
        "se_pension_share",
        "dc_share_of_remainder",
        "roth_dc_share",
        "traditional_ira_share",
    }
)
_PUF_IMPUTATION_PARAMETER_KEYS = frozenset(
    {
        "predictors",
        "puf_owned_columns",
        "max_train_samples",
        "n_estimators",
        "seed_from_build_config",
        "weight",
    }
)
# Deliberately broad source-plausibility bound.  Its job is to reject a
# default/near-universal surface, while the exact allocation identities below
# protect the family semantics.
_NONZERO_SHARE_BAND = (0.0001, 0.75)


def us_retirement_contributions_stage_spec() -> SourceStageSpec:
    """Load the packaged retirement-contribution source-stage declaration."""

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    stage_map = manifest.stage_map()
    if US_RETIREMENT_CONTRIBUTION_STAGE_NAME not in stage_map:
        raise ValueError(
            "US source manifest declares no "
            f"{US_RETIREMENT_CONTRIBUTION_STAGE_NAME!r} stage."
        )
    spec = stage_map[US_RETIREMENT_CONTRIBUTION_STAGE_NAME]
    missing = sorted(set(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS) - set(spec.outputs))
    if missing:
        raise ValueError(
            f"{US_RETIREMENT_CONTRIBUTION_STAGE_NAME!r} manifest stage does not "
            f"declare output(s) {missing}; the runtime and manifest have drifted."
        )
    return spec


def _share_parameters(operation: SourceOperationSpec) -> dict[str, float]:
    unexpected = sorted(set(operation.parameters) - _SHARE_PARAMETER_KEYS)
    missing = sorted(_SHARE_PARAMETER_KEYS - set(operation.parameters))
    if unexpected or missing:
        raise SourceRuntimeError(
            "US retirement-contribution derivation parameters must match the "
            f"archived allocation contract; missing={missing}, "
            f"unexpected={unexpected}."
        )
    shares = {key: float(operation.parameters[key]) for key in _SHARE_PARAMETER_KEYS}
    invalid = {key: value for key, value in shares.items() if not 0 <= value <= 1}
    if invalid:
        raise SourceRuntimeError(
            "US retirement-contribution allocation shares must be in [0, 1]: "
            f"{invalid}."
        )
    return shares


def _numeric_source(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=np.float64)
    nonfinite = int(np.count_nonzero(~np.isfinite(values)))
    if nonfinite:
        raise SourceRuntimeError(
            f"US retirement-contribution source {column!r} contains "
            f"{nonfinite} nonfinite value(s); the measured source must not be "
            "silently replaced."
        )
    return values


def _asec_source_mask(frame: pd.DataFrame) -> np.ndarray:
    """Select physical ASEC rows while retaining the legacy all-row source."""

    if not has_assembled_support_metadata(frame, entity="person"):
        return np.ones(len(frame), dtype=bool)
    source_channels = support_gate_source_channel_series(frame, entity="person")
    mask = source_channels.eq(BASE_ASEC_SUPPORT_CHANNEL).to_numpy()
    if not mask.any():
        raise SourceRuntimeError(
            "US retirement-contribution support has no physical ASEC source rows."
        )
    return mask


def _source_reconciliation_mask(frame: pd.DataFrame) -> np.ndarray:
    """Select direct ASEC operator rows whose allocation remains source-exact."""

    source_mask = _asec_source_mask(frame)
    if not has_assembled_support_metadata(frame, entity="person"):
        return source_mask
    roles = support_role_series(frame, entity="person").to_numpy()
    return source_mask & (roles == BASE_ASEC_SUPPORT_CHANNEL)


def derive_us_retirement_contributions_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    _context: SourceRuntimeContext | None,
) -> pd.DataFrame:
    """Split survey contributions without overwriting either tax deduction."""

    if operation.kind != "derive_retirement_contributions":
        raise SourceRuntimeError(
            "US retirement-contribution derivation received unexpected "
            f"operation {operation.kind!r}."
        )
    if frame is None:
        raise SourceRuntimeError(
            "US retirement-contribution derivation requires the person table "
            "to be read first."
        )
    missing = [
        column
        for column in US_RETIREMENT_CONTRIBUTION_REQUIRED_SOURCE_COLUMNS
        if column not in frame.columns
    ]
    if missing:
        raise SourceRuntimeError(
            "US retirement-contribution derivation requires measured ASEC "
            f"source column(s): {missing}."
        )
    shares = _share_parameters(operation)

    result = copy_for_pandas_writes(frame)
    retirement_contributions = _numeric_source(result, "RETCB_VAL")
    negative_source = int(np.count_nonzero(retirement_contributions < 0))
    if negative_source:
        raise SourceRuntimeError(
            "US retirement-contribution source 'RETCB_VAL' contains "
            f"{negative_source} negative value(s)."
        )
    has_wages = _numeric_source(result, "WSAL_VAL") > 0
    has_self_employment = _numeric_source(result, "SEMP_VAL") > 0
    has_earned_income = has_wages | has_self_employment

    self_employed = np.where(
        has_self_employment,
        retirement_contributions * shares["se_pension_share"],
        0.0,
    )
    remaining = np.maximum(retirement_contributions - self_employed, 0.0)
    dc_pool = np.where(
        has_wages,
        remaining * shares["dc_share_of_remainder"],
        0.0,
    )
    ira_pool = np.where(has_earned_income, remaining - dc_pool, 0.0)

    result["traditional_401k_contributions_desired"] = dc_pool * (
        1.0 - shares["roth_dc_share"]
    )
    result["roth_401k_contributions_desired"] = dc_pool * shares["roth_dc_share"]
    result["roth_ira_contributions_desired"] = ira_pool * (
        1.0 - shares["traditional_ira_share"]
    )
    # This split also runs after the tax draw. Keep its physical values on
    # every copy, including zeroes and pensions without Schedule C income.
    copies = np.zeros(len(frame), dtype=bool)
    if has_support_role_metadata(frame, entity="person"):
        roles = support_role_series(frame, entity="person")
        copies = roles.eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL).to_numpy()
    for column, amounts in (
        (
            "traditional_ira_contributions_desired",
            ira_pool * shares["traditional_ira_share"],
        ),
        ("self_employed_pension_contributions_desired", self_employed),
    ):
        if not copies.any():
            result[column] = amounts
        elif column not in frame:
            raise SourceRuntimeError(f"Missing PUF retirement deduction {column!r}.")
        else:
            dtype = frame[column].dtype
            survey = amounts[~copies]
            if pd.api.types.is_float_dtype(dtype):
                survey = pd.array(survey, dtype=dtype)
            result.loc[~copies, column] = survey
            if result[column].dtype != dtype:
                raise SourceRuntimeError(
                    f"The survey split changed the dtype of PUF deduction {column!r}."
                )
    return result


def impute_us_retirement_contributions_to_puf_support_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    context: SourceRuntimeContext | None,
) -> pd.DataFrame:
    """Predict workplace plans and Roth IRAs on copies after the tax draw.

    Before cloning there is nothing to impute. Afterwards both deductions
    must carry valid tax amounts. A unit with an IRA deduction cannot lose
    it to a workplace plan drawn for either filer or a Roth IRA drawn for
    the person with the deduction.
    """

    if operation.kind != "impute_retirement_contributions_to_puf_support":
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation received unexpected "
            f"operation {operation.kind!r}."
        )
    if frame is None:
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation requires the person "
            "table to be read first."
        )
    unexpected = sorted(set(operation.parameters) - _PUF_IMPUTATION_PARAMETER_KEYS)
    missing_parameters = sorted(
        _PUF_IMPUTATION_PARAMETER_KEYS - set(operation.parameters)
    )
    if unexpected or missing_parameters:
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation parameters must match "
            f"the manifest contract. Missing={missing_parameters}, "
            f"unexpected={unexpected}."
        )
    kept = operation.parameters["puf_owned_columns"]
    if (
        not isinstance(kept, (list, tuple))
        or tuple(kept) != US_LATE_RETIREMENT_PUF_TARGETS
    ):
        raise SourceRuntimeError(
            "US retirement-contribution puf_owned_columns must be "
            f"{list(US_LATE_RETIREMENT_PUF_TARGETS)}."
        )
    if not has_support_role_metadata(frame, entity="person"):
        return copy_for_pandas_writes(frame)
    roles = support_role_series(frame, entity="person")
    asec_mask = roles == BASE_ASEC_SUPPORT_CHANNEL
    puf_mask = roles == PUF_TAX_DETAIL_SUPPORT_CHANNEL
    if not puf_mask.any():
        return copy_for_pandas_writes(frame)
    if not asec_mask.any():
        raise SourceRuntimeError("PUF retirement imputation requires survey rows.")

    predictors = tuple(str(value) for value in operation.parameters["predictors"])
    if predictors != _PUF_PREDICTORS:
        raise SourceRuntimeError(
            "US retirement-contribution PUF predictors drifted from the "
            f"archived method: expected {list(_PUF_PREDICTORS)}, got "
            f"{list(predictors)}."
        )
    if operation.parameters["weight"] != _PERSON_WEIGHT_COLUMN:
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation must use the typed "
            f"person-weight column {_PERSON_WEIGHT_COLUMN!r}."
        )
    if operation.parameters["seed_from_build_config"] is not True:
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation seed must come from "
            "the build config."
        )
    max_train_samples = int(operation.parameters["max_train_samples"])
    n_estimators = int(operation.parameters["n_estimators"])
    if max_train_samples <= 0 or n_estimators <= 0:
        raise SourceRuntimeError(
            "US retirement-contribution PUF max_train_samples and n_estimators "
            "must be positive."
        )

    required = [
        _PERSON_WEIGHT_COLUMN,
        "person_tax_unit_id",
        TAX_UNIT_ROLE_COLUMN,
        *(_PUF_PREDICTOR_PREFIX + predictor for predictor in predictors),
        *US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS,
    ]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation is missing source "
            f"column(s): {missing}."
        )

    for column in kept:
        values = pd.to_numeric(frame.loc[puf_mask, column], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        if (
            not np.isfinite(values).all()
            or (values < 0).any()
            or not (values > 0).any()
        ):
            raise SourceRuntimeError(
                f"PUF retirement deduction {column!r} must be finite and "
                "nonnegative on copies with at least one positive amount."
            )

    predictor_columns = [_PUF_PREDICTOR_PREFIX + predictor for predictor in predictors]
    training_columns = [
        *predictor_columns,
        *US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS,
    ]
    training = frame.loc[asec_mask, training_columns].copy()
    training.columns = [
        *(predictors),
        *US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS,
    ]
    weights = pd.to_numeric(
        frame.loc[asec_mask, _PERSON_WEIGHT_COLUMN], errors="coerce"
    ).fillna(0.0)
    if len(training) > max_train_samples:
        sample = training.sample(
            n=max_train_samples,
            random_state=(context.config.seed if context is not None else 0),
        ).index
        training = training.loc[sample]
        weights = weights.loc[sample]

    test = frame.loc[puf_mask, predictor_columns].copy()
    test.columns = list(predictors)
    for column in (*predictors, *US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS):
        if column in training:
            training[column] = pd.to_numeric(training[column], errors="coerce")
            if not np.isfinite(training[column].to_numpy(dtype=np.float64)).all():
                raise SourceRuntimeError(
                    "US retirement-contribution QRF training column "
                    f"{column!r} contains nonfinite values."
                )
    for column in predictors:
        test[column] = pd.to_numeric(test[column], errors="coerce")
        if not np.isfinite(test[column].to_numpy(dtype=np.float64)).all():
            raise SourceRuntimeError(
                "US retirement-contribution QRF prediction column "
                f"{column!r} contains nonfinite values."
            )

    global QRF
    if QRF is None:
        from importlib import import_module

        QRF = import_module("microcosm.fit").QRF
    seed = context.config.seed if context is not None else 0
    fitted = QRF(n_estimators=n_estimators, seed=seed).fit(
        training,
        list(predictors),
        list(US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS),
        weights=weights.to_numpy(dtype=np.float64),
    )
    # Keep the fitted chain in its original order. The Roth IRA draw uses
    # earlier draws in the chain, including the model's traditional IRA.
    predictions = postprocess_us_retirement_contribution_predictions(
        fitted.predict(test)[list(_PUF_PREDICTED_COLUMNS)],
        employment_income=test["employment_income"].to_numpy(dtype=np.float64),
    )

    result = copy_for_pandas_writes(frame)
    for column in _PUF_PREDICTED_COLUMNS:
        result.loc[puf_mask, column] = predictions[column].to_numpy(dtype=np.float64)
    result.attrs[US_RETIREMENT_WORKPLACE_REMOVALS_ATTR] = (
        clear_retirement_draws_for_ira(
            result,
            rows=puf_mask.to_numpy(),
            weights=frame[_PERSON_WEIGHT_COLUMN].to_numpy(dtype=np.float64),
        )
    )
    return result


#: The archived split's earnings gates: employer-plan deferrals need wages,
#: and the self-employed pension needs self-employment income.
_WAGE_GATED_CONTRIBUTIONS: tuple[str, ...] = (
    "traditional_401k_contributions_desired",
    "roth_401k_contributions_desired",
)
_SELF_EMPLOYMENT_GATED_CONTRIBUTIONS: tuple[str, ...] = (
    "self_employed_pension_contributions_desired",
)


def clear_retirement_draws_for_ira(
    person: pd.DataFrame,
    *,
    rows: np.ndarray,
    weights: np.ndarray,
    filled: pd.DataFrame | None = None,
) -> dict[str, int | float]:
    """Clear competing draws in place. With ``filled``, only those cells qualify.

    Either filer's workplace coverage can reduce the deduction. Only the
    holder's own Roth IRA shares the traditional IRA contribution limit.
    """

    def eligible(column: str) -> np.ndarray:
        return rows if filled is None else rows & filled[column].to_numpy()

    ira = "traditional_ira_contributions_desired"
    roth = "roth_ira_contributions_desired"
    units = person["person_tax_unit_id"]
    holders = eligible(ira) & person[ira].gt(0).to_numpy(dtype=bool, na_value=False)
    affected = rows & units.isin(units[holders]).to_numpy()
    filers = np.zeros(len(person), dtype=bool)
    filers[affected] = tax_unit_filer_mask(person.loc[affected, TAX_UNIT_ROLE_COLUMN])
    removed = np.zeros(len(person), dtype=np.float64)
    for column in _WAGE_GATED_CONTRIBUTIONS:
        clear = filers & eligible(column)
        removed[clear] += person.loc[clear, column].to_numpy(dtype=np.float64)
        person.loc[clear, column] = 0.0
    clear_roth = holders & eligible(roth)
    roth_removed = person.loc[clear_roth, roth]
    roth_returns = units.loc[clear_roth].loc[roth_removed.gt(0)].nunique()
    roth_dollars = np.sum(roth_removed.to_numpy(dtype=np.float64) * weights[clear_roth])
    person.loc[clear_roth, roth] = 0.0
    return {
        "people": int(np.count_nonzero(removed > 0)),
        "weighted_dollars": float(np.sum(removed * weights)),
        "roth_ira_returns": int(roth_returns),
        "roth_ira_weighted_dollars": float(roth_dollars),
    }


def postprocess_us_retirement_contribution_predictions(
    predictions: pd.DataFrame,
    *,
    employment_income: np.ndarray,
    self_employment_income: np.ndarray | None = None,
) -> pd.DataFrame:
    """Clip predictions at zero and require wages for workplace deferrals.

    A predicted self-employed pension requires self-employment income.
    The national copies and ACS local lane pass only the two workplace
    plans and Roth IRA. The engine caps a kept pension using the person's
    own Schedule C income.

    Raises:
        ValueError: If the self-employed pension is predicted without
            ``self_employment_income``.
    """

    result = predictions.clip(lower=0.0)
    no_wages = np.asarray(employment_income, dtype=np.float64) == 0
    wage_gated = [column for column in _WAGE_GATED_CONTRIBUTIONS if column in result]
    if wage_gated:
        result.loc[no_wages, wage_gated] = 0.0
    self_employment_gated = [
        column for column in _SELF_EMPLOYMENT_GATED_CONTRIBUTIONS if column in result
    ]
    if self_employment_gated:
        if self_employment_income is None:
            raise ValueError(
                "The self-employed pension's earnings gate needs "
                "self_employment_income."
            )
        no_self_employment = np.asarray(self_employment_income, dtype=np.float64) == 0
        result.loc[no_self_employment, self_employment_gated] = 0.0
    return result


def _person_retirement_predictors(frame: Frame) -> pd.DataFrame:
    """Build the retired QRF predictors on person rows, failing closed."""

    person = frame.table("person")
    tax_unit = frame.table("tax_unit")
    predictors = pd.DataFrame(index=person.index)

    def _numeric(*columns: str) -> np.ndarray:
        for column in columns:
            if column in person:
                values = pd.to_numeric(person[column], errors="coerce").to_numpy(
                    dtype=np.float64
                )
                if not np.isfinite(values).all():
                    raise SourceRuntimeError(
                        "US retirement-contribution QRF predictor source "
                        f"{column!r} contains nonfinite values."
                    )
                return values
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation cannot construct "
            f"predictor from any of {list(columns)}."
        )

    predictors["age"] = _numeric("age", "A_AGE")
    if "is_male" in person:
        predictors["is_male"] = person["is_male"].fillna(False).astype(bool)
    elif "is_female" in person:
        predictors["is_male"] = ~person["is_female"].fillna(False).astype(bool)
    elif "A_SEX" in person:
        predictors["is_male"] = _numeric("A_SEX") == 1
    else:
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation requires is_male, "
            "is_female, or measured A_SEX."
        )
    if "has_esi" not in person:
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation requires has_esi."
        )
    predictors["has_esi"] = person["has_esi"].fillna(False).astype(bool)

    filing_status_column = next(
        (
            column
            for column in ("filing_status_input", "filing_status")
            if column in tax_unit
        ),
        None,
    )
    if filing_status_column is None:
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation requires tax-unit filing status."
        )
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
        person["person_tax_unit_id"].map(joint_by_id).fillna(False).astype(bool)
    )

    if "tax_unit_role_input" not in person:
        raise SourceRuntimeError(
            "US retirement-contribution PUF imputation requires "
            "tax_unit_role_input to count dependents."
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
    dependent_count = dependent.groupby(person["person_tax_unit_id"]).transform("sum")
    predictors["tax_unit_count_dependents"] = dependent_count.to_numpy(dtype=np.float64)
    predictors["employment_income"] = _numeric(
        "employment_income_before_lsr",
        "WSAL_VAL",
    )
    predictors["self_employment_income"] = _numeric(
        "self_employment_income_before_lsr",
        "SEMP_VAL",
    )
    social_security_columns = (
        "social_security_retirement",
        "social_security_disability",
        "social_security_dependents",
        "social_security_survivors",
    )
    if all(column in person for column in social_security_columns):
        predictors["social_security"] = np.sum(
            np.column_stack([_numeric(column) for column in social_security_columns]),
            axis=1,
        )
    else:
        predictors["social_security"] = _numeric("SS_VAL")
    return predictors


@fragmentation_warnings_silenced()
def with_us_retirement_contribution_inputs(
    frame: Frame,
    *,
    seed: int,
    time_period: int,
) -> Frame:
    """Split survey totals and fill three inputs beside the two tax deductions."""

    if frame.schema != US_SCHEMA:
        raise ValueError("US retirement contributions require the US schema.")
    person = frame.table("person")
    has_support_roles = has_support_role_metadata(person, entity="person")
    if not has_support_roles and _retirement_contribution_surface_carries_signal(frame):
        return frame

    stage_person = copy_for_pandas_writes(person)
    stage_person[_PERSON_WEIGHT_COLUMN] = frame.resolve_weights("person").values
    copies = np.zeros(len(person), dtype=bool)
    if has_support_roles:
        roles = support_role_series(person, entity="person")
        copies = roles.eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL).to_numpy()
    if copies.any():
        dependents = np.zeros(len(person), dtype=bool)
        dependents[copies] = ~tax_unit_filer_mask(
            person.loc[copies, TAX_UNIT_ROLE_COLUMN]
        )
        for column in US_LATE_RETIREMENT_PUF_TARGETS:
            if column not in person:
                raise SourceRuntimeError(
                    f"Missing PUF retirement deduction {column!r}."
                )
            if person.loc[dependents, column].ne(0).any():
                raise SourceRuntimeError(
                    f"A copied dependent holds {column!r} or has no value for "
                    "it. A base built before the filer-only rule must be rebuilt."
                )
        predictors = _person_retirement_predictors(frame)
        for column in _PUF_PREDICTORS:
            stage_person[_PUF_PREDICTOR_PREFIX + column] = predictors[column].to_numpy()
    output = run_source_stage(
        us_retirement_contributions_stage_spec(),
        tables={"person": stage_person},
        operation_handlers={
            "derive_retirement_contributions": (
                derive_us_retirement_contributions_from_manifest
            ),
            "impute_retirement_contributions_to_puf_support": (
                impute_us_retirement_contributions_to_puf_support_from_manifest
            ),
        },
        config=SourceRuntimeConfig(seed=int(seed), target_year=int(time_period)),
    )
    aligned = output.set_index("person_id").reindex(person["person_id"])
    if copies.any():
        for column in US_LATE_RETIREMENT_PUF_TARGETS:
            before = person.loc[copies, column]
            after = aligned.loc[copies, column]
            if before.dtype != after.dtype or (
                before.to_numpy().tobytes() != after.to_numpy().tobytes()
            ):
                raise SourceRuntimeError(
                    f"PUF retirement deduction {column!r} changed on copies."
                )
    for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS:
        if aligned[column].isna().any():
            raise ValueError(
                "US retirement-contribution stage output does not cover every "
                f"person for {column!r}."
            )
        person[column] = aligned[column].array
    if US_RETIREMENT_WORKPLACE_REMOVALS_ATTR in output.attrs:
        person.attrs[US_RETIREMENT_WORKPLACE_REMOVALS_ATTR] = output.attrs[
            US_RETIREMENT_WORKPLACE_REMOVALS_ATTR
        ]
    return frame.replace_tables(person=person)


def us_retirement_contributions_summary(frame: Frame) -> dict[str, object]:
    """Report contribution levels, survey allocation and removed retirement draws.

    The imputation receipt uses the weights at the time of the draw.
    It is unavailable before cloning or after a reload without table attributes.
    """

    person = frame.table("person")
    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    total_weight = float(weights.sum())
    contributions = {
        column: pd.to_numeric(person[column], errors="coerce").to_numpy(
            dtype=np.float64
        )
        for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
    }
    source = np.full(len(person), np.nan, dtype=np.float64)
    source_mask = np.zeros(len(person), dtype=bool)
    reconciliation_mask = np.zeros(len(person), dtype=bool)
    if "RETCB_VAL" in person:
        source_mask = _asec_source_mask(person)
        source[source_mask] = _numeric_source(
            person.loc[source_mask],
            "RETCB_VAL",
        )
        reconciliation_mask = _source_reconciliation_mask(person)
    combined = np.sum(np.column_stack(tuple(contributions.values())), axis=1)

    def _share(values: np.ndarray) -> float:
        positive = np.isfinite(values) & (values > 0)
        return (
            float(weights[positive].sum()) / total_weight if total_weight > 0 else 0.0
        )

    nonfinite = {
        column: int(np.count_nonzero(~np.isfinite(values)))
        for column, values in contributions.items()
    }
    negative = {
        column: int(np.count_nonzero(values < 0))
        for column, values in contributions.items()
    }
    source_positive = reconciliation_mask & (source > 0)
    allocation_mismatch = source_positive & ~np.isclose(
        combined,
        source,
        rtol=1e-9,
        atol=1e-6,
    )
    return {
        "workplace_removals": person.attrs.get(US_RETIREMENT_WORKPLACE_REMOVALS_ATTR),
        "nonzero_shares": {
            column: _share(values) for column, values in contributions.items()
        },
        "weighted_totals": {
            column: float(np.sum(np.nan_to_num(values) * weights))
            for column, values in contributions.items()
        },
        "nonzero_share_band": list(_NONZERO_SHARE_BAND),
        "nonfinite": nonfinite,
        "negative": negative,
        "source_rows": int(np.count_nonzero(source_mask)),
        "source_reconciliation_rows": int(np.count_nonzero(reconciliation_mask)),
        "source_positive_rows": int(np.count_nonzero(source_positive)),
        "allocation_mismatch_rows": int(np.count_nonzero(allocation_mismatch)),
        "source_total": float(
            np.sum(np.where(reconciliation_mask, source, 0.0) * weights)
        ),
        "allocated_total": float(np.sum(np.nan_to_num(combined) * weights)),
    }


def us_retirement_contributions_signal_gate(frame: Frame) -> GateResult:
    """Require every retirement-contribution leaf to carry valid signal."""

    person = frame.table("person")
    missing = [
        column
        for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
        if column not in person.columns
    ]
    if missing:
        return GateResult(
            name="retirement_contributions_signal",
            passed=False,
            failures=(f"person columns missing: {missing}.",),
            details={"missing": missing},
        )

    summary = us_retirement_contributions_summary(frame)
    failures: list[str] = []
    low, high = summary["nonzero_share_band"]
    for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS:
        nonfinite = int(summary["nonfinite"][column])
        negative = int(summary["negative"][column])
        share = float(summary["nonzero_shares"][column])
        if nonfinite:
            failures.append(f"{column}: {nonfinite} nonfinite values.")
        if negative:
            failures.append(f"{column}: {negative} negative values.")
        if not (low <= share <= high):
            failures.append(
                f"{column}: nonzero share {share:.4f} outside plausibility "
                f"band [{low}, {high}]."
            )
    return GateResult(
        name="retirement_contributions_signal",
        passed=not failures,
        failures=tuple(failures),
        details=summary,
    )


def _retirement_contribution_surface_carries_signal(frame: Frame) -> bool:
    person = frame.table("person")
    if not all(
        column in person for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
    ):
        return False
    return us_retirement_contributions_signal_gate(frame).passed

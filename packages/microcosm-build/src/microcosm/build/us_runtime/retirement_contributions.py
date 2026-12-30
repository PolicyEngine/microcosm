"""Allocate each positive ASEC total using one SCF contributor's proportions.

A survey row keeps the participation pattern of its donor. On copies the
five-target forest learns from those survey rows. It supplies both workplace
plans and the Roth IRA. Tax records supply the other two amounts.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path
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
from microcosm.build.us_runtime.joint_retirement import (
    RETIREMENT_COLUMNS,
    draw_joint_retirement_vectors,
)
from microcosm.build.us_runtime.puf_wages import RETURN_WAGE, restore_puf_wages
from microcosm.build.us_runtime.scf_retirement import load_scf_retirement_donor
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
    "US_RETIREMENT_COPY_TRAINING_ATTR",
    "US_RETIREMENT_SURVEY_DRAW_ATTR",
    "US_RETIREMENT_WORKPLACE_REMOVALS_ATTR",
    "clear_retirement_draws_for_ira",
    "derive_us_retirement_contributions_from_manifest",
    "impute_us_retirement_contributions_to_puf_support_from_manifest",
    "postprocess_us_retirement_contribution_predictions",
    "retirement_participation",
    "us_retirement_contributions_signal_gate",
    "us_retirement_contributions_stage_spec",
    "us_retirement_contributions_summary",
    "with_us_retirement_contribution_inputs",
]

QRF: Any | None = None

US_RETIREMENT_CONTRIBUTION_STAGE_NAME = "retirement_contributions"

US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS = RETIREMENT_COLUMNS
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
US_RETIREMENT_COPY_TRAINING_ATTR = "retirement_copy_training"
US_RETIREMENT_SURVEY_DRAW_ATTR = "retirement_survey_draw"
US_RETIREMENT_WORKPLACE_REMOVALS_ATTR = "retirement_workplace_removals"
_DRAW_RECEIPT_ATTRS = (
    US_RETIREMENT_SURVEY_DRAW_ATTR,
    US_RETIREMENT_COPY_TRAINING_ATTR,
    US_RETIREMENT_WORKPLACE_REMOVALS_ATTR,
)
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
_JOINT_PARAMETER_KEYS = frozenset(
    {"donor_table", "age_breaks", "seed_from_build_config", "roth_dc_share"}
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


def _copy_mask(person: pd.DataFrame) -> np.ndarray:
    if not has_support_role_metadata(person, entity="person"):
        return np.zeros(len(person), dtype=bool)
    roles = support_role_series(person, entity="person")
    return roles.eq(PUF_TAX_DETAIL_SUPPORT_CHANNEL).to_numpy()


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


def _asec_source_mask(frame: pd.DataFrame, *, required: bool = True) -> np.ndarray:
    """Select physical ASEC rows while retaining the legacy all-row source."""

    if not has_assembled_support_metadata(frame, entity="person"):
        return np.ones(len(frame), dtype=bool)
    source_channels = support_gate_source_channel_series(frame, entity="person")
    mask = source_channels.eq(BASE_ASEC_SUPPORT_CHANNEL).to_numpy()
    if required and not mask.any():
        raise SourceRuntimeError(
            "US retirement-contribution support has no physical ASEC source rows."
        )
    return mask


def _source_reconciliation_mask(frame: pd.DataFrame) -> np.ndarray:
    """Select direct ASEC operator rows whose allocation remains source-exact."""

    return _asec_source_mask(frame) & ~_copy_mask(frame)


def derive_us_retirement_contributions_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    context: SourceRuntimeContext | None,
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
    params = operation.parameters
    if (
        set(params) != _JOINT_PARAMETER_KEYS
        or params["seed_from_build_config"] is not True
        or params["donor_table"] != "scf_retirement"
    ):
        raise SourceRuntimeError("Invalid joint retirement draw parameters.")

    copies = _copy_mask(frame)
    age = "age" if "age" in frame else "A_AGE"
    fields = [
        *US_RETIREMENT_CONTRIBUTION_REQUIRED_SOURCE_COLUMNS,
        "person_id",
        age,
        _PERSON_WEIGHT_COLUMN,
    ]
    available = [column for column in fields if column in frame]
    survey = frame.loc[~copies, available]
    total = _numeric_source(survey, "RETCB_VAL")
    if (total < 0).any():
        raise SourceRuntimeError("ASEC RETCB_VAL contains negative contributions.")
    wages = _numeric_source(survey, "WSAL_VAL")
    earnings = _numeric_source(survey, "SEMP_VAL")
    positive = total > 0
    amounts = np.zeros((len(survey), len(RETIREMENT_COLUMNS)))
    result = copy_for_pandas_writes(frame)
    result.attrs.pop(US_RETIREMENT_SURVEY_DRAW_ATTR, None)
    if positive.any():
        missing = [column for column in fields if column not in available]
        if missing:
            raise SourceRuntimeError(f"Missing survey fields for the draw: {missing}.")
        if context is None:
            raise SourceRuntimeError("Joint retirement draw requires a build context.")
        recipient = pd.DataFrame(
            {
                "person_id": survey["person_id"].to_numpy(),
                "age": _numeric_source(survey, age),
                "has_wages": wages > 0,
                "has_self_employment": earnings > 0,
                "rank_value": total,
                _PERSON_WEIGHT_COLUMN: _numeric_source(survey, _PERSON_WEIGHT_COLUMN),
            }
        )
        donor = context.read_table(params["donor_table"])
        draws = draw_joint_retirement_vectors(
            donor,
            recipient.loc[positive],
            donor_weight="scf_weight",
            recipient_weight=_PERSON_WEIGHT_COLUMN,
            seed=context.config.seed,
            age_breaks=params["age_breaks"],
        )
        scale = total[positive] / draws.sum(axis=1).to_numpy()
        amounts[positive] = draws.to_numpy() * scale[:, None]
        result.attrs[US_RETIREMENT_SURVEY_DRAW_ATTR] = {
            **draws.attrs["joint_retirement"],
            "seed": context.config.seed,
            "donor": donor.attrs.get("scf_retirement"),
        }

    # This operation can follow the tax draw. A write to the whole column
    # could change the dtype or the signed zeroes on copies.
    for i, column in enumerate(RETIREMENT_COLUMNS):
        values = amounts[:, i]
        if not copies.any():
            result[column] = values
        elif column in US_LATE_RETIREMENT_PUF_TARGETS:
            if column not in frame:
                raise SourceRuntimeError(
                    f"Missing PUF retirement deduction {column!r}."
                )
            dtype = frame[column].dtype
            if pd.api.types.is_float_dtype(dtype):
                values = pd.array(values, dtype=dtype)
            result.loc[~copies, column] = values
            if result[column].dtype != dtype:
                raise SourceRuntimeError(
                    f"The survey split changed the dtype of PUF deduction {column!r}."
                )
        else:
            # The forest replaces these cells on copies in the next operation.
            if column not in result:
                result[column] = 0.0
            result.loc[~copies, column] = values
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
    # The forest predicts an account from few holders when few rows have it.
    result.attrs[US_RETIREMENT_COPY_TRAINING_ATTR] = {
        "rows": len(training),
        "rows_with_account": {
            column: int((training[column] > 0).sum())
            for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS
        },
    }
    result.attrs[US_RETIREMENT_WORKPLACE_REMOVALS_ATTR] = (
        clear_retirement_draws_for_ira(
            result,
            rows=puf_mask.to_numpy(),
            weights=frame[_PERSON_WEIGHT_COLUMN].to_numpy(dtype=np.float64),
        )
    )
    return result


# Workplace deferrals require wages. A predicted pension needs self-employment.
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

    A predicted self-employed pension requires positive self-employment income.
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
        no_self_employment = np.asarray(self_employment_income, dtype=np.float64) <= 0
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
        RETURN_WAGE,
        "employment_income_before_lsr",
        "WSAL_VAL",
    )
    main = "self_employment_income_before_lsr"
    service = "sstb_self_employment_income_before_lsr"
    # The survey fallback already covers the whole business.
    earnings = _numeric(main, "SEMP_VAL")
    if main in person and service in person:
        earnings = earnings + _numeric(service)
    predictors["self_employment_income"] = earnings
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
    donor: pd.DataFrame | None = None,
    scf_full_extract: str | Path | None = None,
) -> Frame:
    """Split survey totals and fill three inputs beside the two tax deductions.

    The stage draws again on every call, so a frame that already holds the five
    amounts still needs ``RETCB_VAL``. ``scf_full_extract`` names a local copy
    of the pinned survey file, which is otherwise fetched and cached.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("US retirement contributions require the US schema.")
    person = frame.table("person")

    stage_person = copy_for_pandas_writes(person)
    # An earlier call's receipts say nothing about this draw.
    for key in _DRAW_RECEIPT_ATTRS:
        stage_person.attrs.pop(key, None)
    stage_person[_PERSON_WEIGHT_COLUMN] = frame.resolve_weights("person").values
    copies = _copy_mask(person)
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
    spec = us_retirement_contributions_stage_spec()
    tables = {"person": stage_person}
    if (
        "RETCB_VAL" in person
        and (_numeric_source(person.loc[~copies, ["RETCB_VAL"]], "RETCB_VAL") > 0).any()
    ):
        if donor is None:
            derive = next(
                op
                for op in spec.operations
                if op.kind == "derive_retirement_contributions"
            )
            donor = load_scf_retirement_donor(
                roth_dc_share=derive.parameters["roth_dc_share"],
                full_extract=scf_full_extract,
            )
        tables["scf_retirement"] = donor
    output = run_source_stage(
        spec,
        tables=tables,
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
    for key in _DRAW_RECEIPT_ATTRS:
        if key in output.attrs:
            person.attrs[key] = output.attrs[key]
        else:
            person.attrs.pop(key, None)
    result = frame.replace_tables(person=person)
    if RETURN_WAGE in person:
        result, _ = restore_puf_wages(result, time_period)
    return result


def retirement_participation(
    contributions: Mapping[str, np.ndarray], weights: np.ndarray
) -> dict[str, float]:
    """Weight of people with only IRAs, only workplace plans, and both."""

    paid = {
        column: np.nan_to_num(np.asarray(contributions[column], dtype=np.float64)) > 0
        for column in US_RETIREMENT_CONTRIBUTION_OUTPUT_COLUMNS[:4]
    }
    ira = (
        paid["traditional_ira_contributions_desired"]
        | paid["roth_ira_contributions_desired"]
    )
    workplace = (
        paid["traditional_401k_contributions_desired"]
        | paid["roth_401k_contributions_desired"]
    )
    return {
        "ira_only": float(weights[ira & ~workplace].sum()),
        "workplace_only": float(weights[workplace & ~ira].sum()),
        "both": float(weights[ira & workplace].sum()),
    }


def _holder_share(
    weights: np.ndarray, holders: np.ndarray, workplace: np.ndarray
) -> float | None:
    """Weighted share of ``holders`` who also pay into a workplace plan."""

    denominator = weights[holders].sum()
    if denominator <= 0:
        return None
    return float(weights[holders & workplace].sum() / denominator)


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
    copies = _copy_mask(person)
    reconciliation_mask = np.zeros(len(person), dtype=bool)
    if "RETCB_VAL" in person:
        source_mask = _asec_source_mask(person)
        source[source_mask] = _numeric_source(
            person.loc[source_mask, ["RETCB_VAL"]],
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
    allocation_mismatch = reconciliation_mask & ~np.isclose(
        combined, source, rtol=1e-9, atol=1e-6
    )
    traditional = contributions["traditional_ira_contributions_desired"] > 0
    workplace = (contributions["traditional_401k_contributions_desired"] > 0) | (
        contributions["roth_401k_contributions_desired"] > 0
    )
    # Predictions on copies cannot supply a missing survey participation group.
    # Neither can ACS people, who stay apart without the survey total too.
    direct = _asec_source_mask(person, required=False) & ~copies
    participation = retirement_participation(contributions, weights * direct)
    # A later pool step clears workplace draws on ACS people with an IRA, so
    # their shares say nothing about the survey draw.
    roth = contributions["roth_ira_contributions_desired"] > 0
    overlap = {
        kind: {
            half: _holder_share(weights, rows & holders, workplace)
            for half, rows in (
                ("survey", direct),
                ("copies", copies),
                ("other", ~direct & ~copies),
            )
        }
        for kind, holders in (("traditional_ira", traditional), ("roth_ira", roth))
    }
    return {
        "survey_draw": person.attrs.get(US_RETIREMENT_SURVEY_DRAW_ATTR),
        "survey_joint_participation": participation,
        "workplace_share_among_ira_contributors": overlap,
        "copy_training": person.attrs.get(US_RETIREMENT_COPY_TRAINING_ATTR),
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
    for group, weight in summary["survey_joint_participation"].items():
        if weight <= 0:
            failures.append(
                f"No positive-weight survey rows in group {group}. A pool or base "
                "built before the joint retirement draw must be rebuilt."
            )
    if summary["allocation_mismatch_rows"]:
        failures.append("Survey contributions do not add up to RETCB_VAL.")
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

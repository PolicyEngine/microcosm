"""ACS-2024 bedroom donors and a separate, pre-clone CPS categorical draw.

The pool coordinator supplies the CPS evidence projection; this kernel does
not infer eligibility from source or support-channel labels. An optional
household mask restricts the entire cohort, including its rent ranks. Native
bedroom cells are never replaced. The pool coordinator owns wiring, checkpoint
invalidation and completeness diagnostics; the shared rent stage is unchanged.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import (
    integer_record_keys,
    stable_identity_uniforms,
)
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_VINTAGE
from microcosm.build.us_runtime.housing_inputs import _HOUSEHOLD_TENURE_CODES
from microcosm.build.us_runtime.support_provenance import support_source_id_column
from microcosm.fit.categorical import BoostedClassifierSettings, CategoricalClassifier
from microcosm.frame import US_SCHEMA, Frame

__all__ = [
    "CPS_BEDROOM_DRAW_SALT",
    "acs_bedroom_contract_identity",
    "prepare_acs_bedroom_donor",
    "with_cps_bedrooms",
    "within_state_rent_ranks",
]

CPS_BEDROOM_DRAW_SALT = "cps_bedrooms_from_acs_2024"
_COMMON_PREDICTORS = (
    "state_fips",
    "tenure",
    "household_size",
    "children",
    "head_age",
)
_RENT_PREDICTORS = ("rent_rank", "rent_missing")
_WEIGHT = "household_weight"


def _bedroom_classifier(seed: int) -> CategoricalClassifier:
    return CategoricalClassifier(
        categorical_predictors=("state_fips", "tenure"),
        boosted=BoostedClassifierSettings(early_stopping=False),
        unseen_categories="ignore",
        seed=seed,
    )


def acs_bedroom_contract_identity() -> dict[str, object]:
    """Bind the pool donor and draw semantics without reading survey records.

    The checkpoint's verified ACS household/person input pins identify the
    donor bytes. This contract describes their interpretation and the fit;
    the pool materializer ledger invalidates changes to producer kernels.
    """
    model = _bedroom_classifier(seed=0)
    body = {
        "schema_version": 1,
        "donor": {
            "vintage": ACS_2024_1YR_VINTAGE,
            "verified_input_roles": ["acs_household", "acs_person"],
            "preparation": "full_native_mapped_acs_before_pool_sampling",
            "eligibility": "TYPEHUGQ=1; NP>0; finite WGTP>0; observed BDSP; FBDSP=0",
            "weight": "raw_WGTP",
            "support": "observed_integer_BDSP_0_through_99_without_topcode_collapse",
            "fit_order": "SERIALNO",
            "source_year": "every_eligible_member_2024_when_present",
        },
        "predictors": {
            "common": list(_COMMON_PREDICTORS),
            "renter_additions": list(_RENT_PREDICTORS),
            "tenure": "owners_combined; renters_separate; no_cash_separate",
            "children": "age_under_18",
        },
        "rent_rank": {
            "formula": "(weight_below + weight_at_tie / 2) / observed_rent_weight",
            "scope": "within_survey_and_state_entire_eligible_renter_cohort",
            "acs_amount": "acs_monthly_contract_rent",
            "cps_amount": "head_annual_pre_subsidy_rent",
            "missing": "exclude_from_mass; rank=0.5; indicator=1",
            "zero": "observed",
            "negative_or_infinite": "refuse",
        },
        "classifier": {
            "cohorts": ["nonrenters", "renters"],
            "missing_cohort": "refuse",
            "boosted_weight": model.boosted_weight,
            "boosted": asdict(model.boosted),
            "logit": asdict(model.logit),
            "categorical_predictors": list(model.categorical_predictors),
            "arcsinh_scales": dict(model.arcsinh_scales),
            "unseen_categories": model.unseen_categories,
        },
        "draw": {
            "method": "predict_from_uniforms",
            "uniforms": "stable_identity_uniforms",
            "stream": CPS_BEDROOM_DRAW_SALT,
            "identity": "household_source_id_else_household_id; unique_integers",
            "seed": "POOL_RANDOM_SEED",
        },
        "application": {
            "order": "after_housing_tenure_and_rent_before_cloning",
            "projection": "nonblank_PERIDNUM; merge_declared_outputs_by_entity_id",
            "eligibility": (
                "known_tenure; positive_integer_state; observed_nonnegative_ages; "
                "observed_head_flags; exactly_one_head; finite_nonnegative_weight; "
                "TYPEHUGQ_missing_or_1"
            ),
            "fill": "missing_CPS_bedrooms_only",
            "preservation": "native_ACS_including_allocated_values_and_GQ_nulls",
            "clones": "inherit_preclone_draw",
        },
    }
    digest = hashlib.sha256(
        json.dumps(
            body, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    return {**body, "sha256": digest}


def _require(table: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = sorted(set(columns) - set(table.columns))
    if missing:
        raise ValueError(f"Bedroom inputs require columns {missing}.")


def _numeric(values: pd.Series) -> np.ndarray:
    result = pd.to_numeric(values, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    if (values.notna().to_numpy() & np.isnan(result)).any():
        raise ValueError(f"Bedroom input {values.name!r} must be numeric or missing.")
    return result


def _cohort(frame: Frame, household_mask: np.ndarray | None) -> np.ndarray:
    if frame.schema != US_SCHEMA:
        raise ValueError("Bedroom inputs require the US schema.")
    if household_mask is None:
        return np.ones(frame.n("household"), dtype=bool)
    mask = np.asarray(household_mask)
    if mask.dtype != bool or mask.shape != (frame.n("household"),):
        raise ValueError("household_mask must be one boolean per household.")
    return mask.copy()


def within_state_rent_ranks(rent, state, weights) -> np.ndarray:
    """Weighted midpoint CDFs in each population/state, with shared tie ranks.

    A tied rent's rank is (weight below + half the tied weight) / total.
    Missing rents stay NaN and contribute no mass to the denominator. Zero
    rent is observed, not missing. A state with no observed positive-weight
    rent stays missing. Sorting weights within ties makes summation invariant
    to row order, including when survey weights are unequal.

    ACS and CPS call this separately, on their eligible renter cohorts with
    their own household weights. No CPS amount is ranked against ACS dollars.
    """
    rent = np.asarray(rent, dtype=np.float64)
    state = np.asarray(state)
    weights = np.asarray(weights, dtype=np.float64)
    if rent.ndim != 1 or rent.shape != state.shape or rent.shape != weights.shape:
        raise ValueError("Rent, state and weights must be aligned 1-D arrays.")
    if pd.isna(state).any():
        raise ValueError("Rent ranks require nonmissing states.")
    if np.isinf(rent).any() or (rent < 0).any():
        raise ValueError("Rent must be nonnegative and finite or missing.")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Rent-rank weights must be finite and nonnegative.")
    result = np.full(len(rent), np.nan)
    for value in np.unique(state):
        rows = np.flatnonzero((state == value) & np.isfinite(rent))
        order = rows[np.lexsort((weights[rows], rent[rows]))]
        total = weights[order].sum()
        if total <= 0:
            continue
        starts = np.r_[0, np.flatnonzero(np.diff(rent[order])) + 1]
        mass = np.add.reduceat(weights[order], starts)
        midpoint = (np.cumsum(mass) - mass / 2) / total
        result[order] = np.repeat(midpoint, np.diff(np.r_[starts, len(order)]))
    return result


def _household_features(frame: Frame, rows: np.ndarray) -> pd.DataFrame:
    """Common measured demographics, aligned by household ID, never row index."""
    household = frame.table("household").loc[rows]
    person = frame.table("person")
    _require(household, ("household_id", "state_fips"))
    _require(person, ("person_household_id", "is_household_head", "age"))
    ids = household["household_id"].to_numpy()
    person = person.loc[person["person_household_id"].isin(ids)]
    age = _numeric(person["age"])
    if not np.isfinite(age).all() or (age < 0).any():
        raise ValueError("Bedroom predictors require finite nonnegative ages.")
    if not person["is_household_head"].isin([True, False]).all():
        raise ValueError("Bedroom predictors require observed household-head flags.")
    heads = person.loc[person["is_household_head"].astype(bool)]
    if heads["person_household_id"].duplicated().any() or set(
        heads["person_household_id"]
    ) != set(ids):
        raise ValueError("Bedroom predictors require exactly one head per household.")
    state = _numeric(household["state_fips"])
    if (
        not np.isfinite(state).all()
        or (state < 1).any()
        or (state != np.floor(state)).any()
    ):
        raise ValueError("Bedroom predictors require positive integer state_fips.")
    children = (
        pd.Series(age < 18).groupby(person["person_household_id"].to_numpy()).sum()
    )
    head_age = heads.set_index("person_household_id")["age"]
    return pd.DataFrame(
        {
            "state_fips": state.astype(np.int64),
            "household_size": person["person_household_id"]
            .value_counts()
            .reindex(ids)
            .to_numpy(),
            "children": children.reindex(ids).to_numpy(),
            "head_age": _numeric(head_age.reindex(ids)),
        },
        index=ids,
    )


def _with_rent_ranks(
    features: pd.DataFrame, rent: np.ndarray, weights: np.ndarray
) -> None:
    renter = features["tenure"].eq(2).to_numpy()
    ranks = np.full(len(features), np.nan)
    ranks[renter] = within_state_rent_ranks(
        rent[renter], features["state_fips"].to_numpy()[renter], weights[renter]
    )
    features["rent_rank"] = np.where(np.isnan(ranks), 0.5, ranks)
    features["rent_missing"] = np.isnan(ranks).astype(np.int64)


def prepare_acs_bedroom_donor(
    frame: Frame,
    *,
    vintage: int = ACS_2024_1YR_VINTAGE,
    household_mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Prepare occupied, unallocated ACS-2024 housing units for weighted fits.

    Pass the full mapped ACS frame before pool sampling. Raw ``WGTP`` supplies
    training weights; resolved frame weights can include group-quarters
    person weights or pool sampling adjustments. Missing ``FBDSP`` evidence
    fails closed. Allocated/missing bedrooms, unknown allocation, GQ, vacant
    and nonpositive-weight rows never affect training or rent ranks.

    ``BDSP`` remains the observed integer category, including studios and
    Census top codes; there is no 4+/5+ collapse. Donor ordering uses the
    native ``SERIALNO``, independent of structural IDs and input row order.
    """
    if vintage != ACS_2024_1YR_VINTAGE:
        raise ValueError("Bedroom training requires 2024 ACS household records.")
    rows = _cohort(frame, household_mask)
    household = frame.table("household")
    _require(household, ("SERIALNO", "WGTP", "BDSP", "FBDSP", "TYPEHUGQ", "NP", "TEN"))
    candidate = household.loc[rows]
    weights = _numeric(candidate["WGTP"])
    bedrooms = _numeric(candidate["BDSP"])
    allocation = _numeric(candidate["FBDSP"])
    if (
        candidate["BDSP"].notna().to_numpy()
        & (
            ~np.isfinite(bedrooms)
            | (bedrooms < 0)
            | (bedrooms > 99)
            | (bedrooms != np.floor(bedrooms))
        )
    ).any():
        raise ValueError("ACS BDSP must be an integer from 0 to 99 or missing.")
    if (candidate["FBDSP"].notna().to_numpy() & ~np.isin(allocation, [0, 1])).any():
        raise ValueError("ACS FBDSP must be 0, 1 or missing.")
    eligible = (
        (_numeric(candidate["TYPEHUGQ"]) == 1)
        & (_numeric(candidate["NP"]) > 0)
        & np.isfinite(weights)
        & (weights > 0)
        & np.isfinite(bedrooms)
        & (allocation == 0)
    )
    rows[np.flatnonzero(rows)] = eligible
    if not rows.any():
        raise ValueError("ACS bedroom donor has no eligible training households.")
    household = household.loc[rows]
    person = frame.table("person")
    if "source_year" in person:
        _require(person, ("person_household_id",))
        source_year = _numeric(
            person.loc[
                person["person_household_id"].isin(household["household_id"]),
                "source_year",
            ]
        )
        if not (source_year == ACS_2024_1YR_VINTAGE).all():
            raise ValueError(
                "Bedroom donors must carry source_year 2024 when supplied."
            )
    keys = household["SERIALNO"].astype("string")
    if keys.isna().any() or keys.str.strip().eq("").any() or keys.duplicated().any():
        raise ValueError("ACS bedroom donors require unique nonmissing SERIALNO keys.")
    tenure = _numeric(household["TEN"])
    if not np.isin(tenure, [1, 2, 3, 4]).all():
        raise ValueError("ACS bedroom donors require occupied TEN codes 1 to 4.")
    donor = _household_features(frame, rows)
    if not np.array_equal(
        donor["household_size"].to_numpy(), _numeric(household["NP"])
    ):
        raise ValueError("ACS bedroom donor NP disagrees with person membership.")
    donor["tenure"] = np.where(tenure == 3, 2, np.where(tenure == 4, 0, 1))
    donor["SERIALNO"] = keys.to_numpy(dtype=str)
    donor["bedrooms"] = _numeric(household["BDSP"]).astype(np.int64)
    donor[_WEIGHT] = _numeric(household["WGTP"])
    _require(household, ("acs_monthly_contract_rent",))
    _with_rent_ranks(
        donor,
        _numeric(household["acs_monthly_contract_rent"]),
        donor[_WEIGHT].to_numpy(),
    )
    return donor.sort_values("SERIALNO", kind="stable").reset_index(drop=True)


def _cps_features(frame: Frame, rows: np.ndarray) -> pd.DataFrame:
    household = frame.table("household").loc[rows]
    features = _household_features(frame, rows)
    _require(household, ("tenure_type",))
    tenure = household["tenure_type"].map(_HOUSEHOLD_TENURE_CODES)
    if tenure.isna().any():
        raise ValueError("CPS bedroom predictors require known household tenure.")
    # CPS H_TENURE does not distinguish mortgage status. Both surveys use
    # the existing rent stage's coarse owner code, including ACS TEN 1/2.
    features["tenure"] = tenure.to_numpy(dtype=np.int64)
    rent = np.full(len(features), np.nan)
    renter = features["tenure"].eq(2).to_numpy()
    if renter.any():
        person = frame.table("person")
        _require(person, ("pre_subsidy_rent",))
        heads = person.loc[
            person["person_household_id"].isin(features.index[renter])
            & person["is_household_head"].eq(True)
        ].set_index("person_household_id")
        rent[renter] = _numeric(
            heads["pre_subsidy_rent"].reindex(features.index[renter])
        )
    weights = frame.weights_for("household").values[rows]
    _with_rent_ranks(features, rent, weights)
    return features


def with_cps_bedrooms(
    frame: Frame,
    donor: pd.DataFrame,
    *,
    seed: int,
    household_mask: np.ndarray | None = None,
) -> Frame:
    """Fill missing bedrooms on the coordinator's eligible CPS households.

    ``donor`` is :func:`prepare_acs_bedroom_donor`'s full ACS-2024 training
    table. Call after the existing housing coordinator has supplied tenure
    and annual head-level ``pre_subsidy_rent``, once before cloning. A mask,
    when supplied, describes the eligible cohort, not just missing targets:
    already completed households remain in that cohort's rent distribution.

    Renters use a separate conditional categorical fit with their within-state
    rent rank and missing-rent indicator. Other tenures use demographics and
    coarse tenure only. Every eligible donor is fitted at raw household
    weight; no subsample or early-stopping split can drop rare top codes.
    Classes are sampled from fitted probabilities by inverse CDF using the
    household's own named stream, never the rent model's draw or RNG state.

    The pool's preserved ``household_source_id`` keys draws when present;
    otherwise the pre-clone household ID is required to be stable. Repeated
    source IDs are refused: physical copies must inherit the pre-clone draw.
    No support-role or source-label metadata influences the probabilities.
    """
    rows = _cohort(frame, household_mask)
    household = frame.table("household")
    missing = (
        household["bedrooms"].isna().to_numpy()
        if "bedrooms" in household
        else np.ones(len(household), dtype=bool)
    )
    if not (rows & missing).any():
        return frame
    features = _cps_features(frame, rows)
    key_column = support_source_id_column("household")
    if key_column not in household:
        key_column = "household_id"
    keys = integer_record_keys(
        household.loc[rows, key_column].to_numpy(), label=key_column
    )
    uniforms = stable_identity_uniforms(keys, seed=seed, salt=CPS_BEDROOM_DRAW_SALT)
    _require(
        donor, (*_COMMON_PREDICTORS, *_RENT_PREDICTORS, "SERIALNO", "bedrooms", _WEIGHT)
    )
    if donor["SERIALNO"].isna().any() or donor["SERIALNO"].duplicated().any():
        raise ValueError("Bedroom training requires unique nonmissing SERIALNO keys.")
    # The caller may reorder a prepared table; learner fitting sees the same
    # canonical sequence and seeded validation/optimisation state each time.
    training = donor.sort_values("SERIALNO", kind="stable")
    weights = _numeric(training[_WEIGHT])
    targets = _numeric(training["bedrooms"])
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Bedroom training requires positive finite household weights.")
    if (
        not np.isfinite(targets).all()
        or ((targets < 0) | (targets > 99) | (targets != np.floor(targets))).any()
    ):
        raise ValueError("Bedroom training requires integer BDSP support from 0 to 99.")
    if not training["tenure"].isin([0, 1, 2]).all():
        raise ValueError("Bedroom training requires coarse tenure codes 0, 1 or 2.")
    positions = np.flatnonzero(rows)
    result = household.copy()
    if "bedrooms" not in result:
        result["bedrooms"] = np.nan
    for renter in (False, True):
        recipients = (features["tenure"].eq(2).to_numpy() == renter) & missing[rows]
        if not recipients.any():
            continue
        fit_rows = training.loc[training["tenure"].eq(2) == renter]
        if fit_rows.empty:
            raise ValueError("ACS bedroom donor lacks the requested tenure cohort.")
        predictors = [*_COMMON_PREDICTORS, *(_RENT_PREDICTORS if renter else ())]
        fitted = _bedroom_classifier(seed).fit(
            fit_rows, predictors=predictors, targets=["bedrooms"], weights=_WEIGHT
        )
        predicted = fitted.predict_from_uniforms(
            features.loc[recipients], uniforms[recipients]
        )["bedrooms"].to_numpy()
        if not np.isin(predicted, fit_rows["bedrooms"].to_numpy()).all():
            raise ValueError("Bedroom classifier drew outside its donor support.")
        result.iloc[positions[recipients], result.columns.get_loc("bedrooms")] = (
            predicted
        )
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables.update({link: frame.link(link) for link in frame.links})
    tables["household"] = result
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )

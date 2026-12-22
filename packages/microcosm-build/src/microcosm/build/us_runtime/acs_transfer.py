"""Transfer missing PolicyEngine input leaves onto an ACS recipient frame.

ACS observes a dense demographic and geography spine but not every input the
US model consumes. This module learns missing numeric and boolean leaves from
an ASEC x PUF donor with :mod:`microcosm.fit`. Native values always win: only
null target cells are filled, and model-only predictors are never added to the
returned frame.

Optional ACS predictors keep their source missingness. Recipient rows are
partitioned by the predictors they actually observe, then one weighted QRF is
fit per availability pattern using complete donor rows for that predictor set.
No missing value is ever converted to zero merely to satisfy an estimator.

Imputation provenance is external to the frame. ``imputed_inputs`` records one
immutable entry per filled column, including every availability-pattern fit;
it is not an export column and cannot leak into a PolicyEngine dataset.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import import_module
from typing import Any, Protocol

import numpy as np
import pandas as pd

from microcosm.build.gates import FitWeightRecord
from microcosm.build.serialization_dtypes import canonicalize_frame_string_dtypes
from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_VINTAGE
from microcosm.build.us_runtime.capital_gain_distributions import (
    capital_gain_distribution_shares_asset_identity,
)
from microcosm.build.us_runtime.immigration import (
    US_IMMIGRATION_YEARS_SINCE_ENTRY_COLUMN,
    bound_transferred_us_entry_clock,
    reconcile_us_immigration_humanitarian_transfer,
    us_immigration_evidence_features,
)
from microcosm.build.us_runtime.pension_source import (
    ASEC_PENSION_CODE_COLUMNS,
    validate_federal_pension,
)
from microcosm.build.us_runtime.puf_support import (
    PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS,
    PUF_TAX_DETAIL_PERSON_LEAVES,
    PUF_TAX_DETAIL_SUPPORT_CHANNEL,
    resolve_formula_owned_outputs,
)
from microcosm.build.us_runtime.support_provenance import (
    has_support_role_metadata,
    support_role_series,
)
from microcosm.fit import DEFAULT_ZERO_ATOL, QRFChainState
from microcosm.fit.qrf import detect_regime
from microcosm.frame import (
    EntitySchema,
    Frame,
    Weights,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)

QRF: Any | None = None

__all__ = [
    "ACS_DONOR_CHANNEL_AUTO",
    "ACS_DEFERRED_GEOGRAPHY_INPUTS",
    "ACS_GROUP_TRANSFER_PREDICTORS",
    "DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT",
    "ACS_NATIVE_PERSON_INPUTS",
    "ACS_OPTIONAL_PERSON_TRANSFER_PREDICTORS",
    "ACS_PERSON_TRANSFER_PREDICTORS",
    "ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS",
    "ACS_SEMP_COVERED_LINE_32_INPUTS",
    "ASEC_PUF_DONOR_SPINE",
    "AcsImputedInput",
    "AcsPersonPredictorExtension",
    "AcsTransferBankPatternStep",
    "AcsTransferPattern",
    "AcsTransferResult",
    "AcsTransferTargetBank",
    "AcsTransferTargetCheckpoint",
    "TargetFamilies",
    "acs_transfer_donor_requirements",
    "acs_transfer_execution_contract_identity",
    "acs_adult_care_qualifying_rows",
    "ACS_INCOME_UNIVERSE_AMOUNT_INPUTS",
    "ACS_INCOME_UNIVERSE_FLAG_INPUTS",
    "ACS_INCOME_UNIVERSE_INPUTS",
    "ACS_INCOME_UNIVERSE_MIN_AGE",
    "acs_semp_age_counts",
    "acs_semp_values",
    "acs_tax_unit_head_or_spouse",
    "assert_acs_transfer_targets_are_input_leaves",
    "clear_under_15_income",
    "declared_acs_transfer_target_families",
    "default_acs_transfer_target_families",
    "ACS_DERIVED_TRANSFER_INPUTS",
    "ACS_TAX_UNIT_ROLES",
    "derive_acs_schedule_d_capital_gain_distributions",
    "keep_measured_self_employment_totals",
    "keep_semp_covered_partnership_income",
    "normalize_acs_pension_donor",
    "reconcile_acs_adult_care",
    "required_acs_transfer_inputs",
    "resolve_acs_donor_channel",
    "semp_covered_partnership_cells",
    "transfer_acs_inputs",
]

ASEC_PUF_DONOR_SPINE = "asec_puf"

# Safe production default. When support-channel metadata is present, AUTO
# resolves to the PUF channel; an unchanneled donor is used as-is. Explicit
# ``None`` remains the deliberate whole-donor escape hatch.
ACS_DONOR_CHANNEL_AUTO = "auto"

# Families wider than this are split into batches of chained targets. Each
# target is fitted, drawn and freed before the next, so the bound no longer
# sets how many forests are in memory; it still decides which targets are
# chained together, and so the draws, which is why it stays fixed.
DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT = 8

# Required ACS predictor columns. State is broadcast from the household table
# so every modeled imputation is conditioned on the ACS record's real state
# rather than drawing from a national donor mixture. Cross-spine assembly may
# leave peer rows null; row-level complete-case masks keep those rows out of QRF.
_STATE_FEATURE = "__acs_transfer_state_fips"
ACS_PERSON_TRANSFER_PREDICTORS: tuple[str, ...] = (
    "age",
    "is_female",
    _STATE_FEATURE,
)

# Native leaves are never default transfer targets. Their column-level and
# row-level missingness belongs to the ACS loader.
ACS_NATIVE_PERSON_INPUTS = frozenset(
    {
        "employment_income_before_lsr",
        "self_employment_income_before_lsr",
        "real_estate_taxes",
    }
)

# Self-employment components: person leaves that split one self-employment
# total by kind. PolicyEngine-US 2.2.1 adds all three to the self-employment
# tax base (``taxable_self_employment_income``); SSTB and farm operations
# income are also gross-income sources. ACS SEMP is a single total covering
# farm and non-farm self-employment, including income from one's own
# partnership (2024 ACS Subject Definitions, p. 94), and the native mapping
# puts all of it on ``self_employment_income_before_lsr``. A component drawn
# from a donor onto a row whose own self-employment measurement stands would
# add to that total (microcosm#1380), so the post-transfer structure keeps
# such draws at zero. They stay QRF targets so every other draw in their
# chained batches is unchanged.
_SELF_EMPLOYMENT_TOTAL = "self_employment_income_before_lsr"
ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS: tuple[str, ...] = (
    "farm_operations_income",
    "partnership_self_employment_net_earnings",
    "sstb_self_employment_income_before_lsr",
)

# Geography must remain native to the ACS spine. Drawing a donor block, tract,
# county, or district would sever the PUMS state/PUMA geography the second
# spine exists to preserve. ``state_fips`` is already mapped natively, but is
# listed here too so a malformed recipient can never make it a transfer target.
ACS_DEFERRED_GEOGRAPHY_INPUTS = frozenset(
    {
        "block_geoid",
        "congressional_district_geoid",
        "county_fips",
        "tract_geoid",
    }
)

# These inputs are numeric in current dense artifacts, but their domain has
# finite integer support. QRF quantile interpolation is valid for continuous
# amounts and invalid for year codes or counts, so predictions are snapped to
# observed donor support exactly as the existing PUF support stage does.
_DISCRETE_NUMERIC_TARGETS = frozenset(
    {
        "first_home_mortgage_origination_year",
        "second_home_mortgage_origination_year",
        "weeks_unemployed",
        # Whole years since entry (microcosm#776): every engine consumer
        # compares it with a whole number of years, so a transferred value
        # must stay on the donors' integer support.
        "years_since_us_entry",
    }
)

_PREGNANCY_TARGET = "is_pregnant"
_PREGNANCY_AGE_RANGE = (15, 44)
_PERSON_SOURCE_ID_COLUMN = "person_source_id"
_PERSON_ID_COLUMN = "person_id"
_PERSON_CLONE_INDEX_COLUMN = "person_support_clone_index"


def _pregnancy_structural_policy_identity(*, enabled: bool) -> dict[str, object]:
    """Return the complete hard-domain and clone-fanout transfer policy."""

    payload: dict[str, object] = {
        "enabled": enabled,
        "target": _PREGNANCY_TARGET,
        "eligibility": {
            "is_female": True,
            "minimum_age_inclusive": _PREGNANCY_AGE_RANGE[0],
            "maximum_age_inclusive": _PREGNANCY_AGE_RANGE[1],
        },
        "source_person_key_precedence": [
            _PERSON_SOURCE_ID_COLUMN,
            _PERSON_ID_COLUMN,
        ],
        "assembled_representative": {
            "clone_index_column": _PERSON_CLONE_INDEX_COLUMN,
            "clone_index": 0,
        },
        "qrf_scope": "one_eligible_representative_per_source_person",
        "ineligible_missing_value": False,
        "fanout": "one_source_person_result_to_every_missing_clone",
        "preexisting_domain_violations": "refuse",
        "preexisting_clone_disagreement": "refuse",
        "final_domain_violations": "refuse",
        "final_clone_disagreement": "refuse",
    }
    payload["sha256"] = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return payload


def _federal_pension_structural_policy_identity(*, enabled: bool) -> dict[str, object]:
    """Return the federal pension share policy, bound like the pregnancy policy."""

    payload: dict[str, object] = {
        "enabled": enabled,
        "target": _FEDERAL_PENSION,
        "parent": _PUBLIC_PENSION,
        "encoding": "federal_dollars_divided_by_public_dollars",
        "donor_filter": "observed_pair_with_positive_public_dollars",
        "zero_public_recipient": "zero_without_draw",
        "positive_public_recipient": "drawn_share_times_resolved_public_dollars",
        "invalid_pairs": "refuse",
    }
    payload["sha256"] = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return payload


_IMMIGRATION_STATUS_TARGETS = (
    "ssn_card_type",
    "immigration_status_str",
)
_IMMIGRATION_STATUS_MODEL_TARGET = "__acs_transfer_immigration_status_pair"
_IMMIGRATION_CITIZENSHIP_FEATURE = "__acs_transfer_is_us_citizen"
_IMMIGRATION_ORIGIN_FEATURE = "__acs_transfer_birth_country_code"
_IMMIGRATION_ARRIVAL_FEATURE = "__acs_transfer_arrival_year"
_IMMIGRATION_REQUIRED_FEATURES = (
    _IMMIGRATION_CITIZENSHIP_FEATURE,
    _IMMIGRATION_ORIGIN_FEATURE,
    _IMMIGRATION_ARRIVAL_FEATURE,
)
_HUMANITARIAN_IMMIGRATION_STATUSES = frozenset(
    {
        "PAROLED_ONE_YEAR",
        "REFUGEE",
        "ASYLEE",
        "DEPORTATION_WITHHELD",
        "TPS",
    }
)
_EVIDENCE_DERIVED_IMMIGRATION_STATUSES = frozenset(
    {
        "CUBAN_HAITIAN_ENTRANT",
        "DACA",
    }
)
_CONSTRAINED_IMMIGRATION_STATUSES = (
    _HUMANITARIAN_IMMIGRATION_STATUSES | _EVIDENCE_DERIVED_IMMIGRATION_STATUSES
)

# RNTP/GRNTP are not pre-subsidy rent, so this leaf remains donor-transferable.
_ADDITIONAL_PERSON_TRANSFER_TARGETS = ("pre_subsidy_rent",)
_HOUSING_TRANSFER_TARGETS = frozenset(_ADDITIONAL_PERSON_TRANSFER_TARGETS)

_EMPLOYMENT_FEATURE = "__acs_transfer_employment_income"
_SELF_EMPLOYMENT_FEATURE = "__acs_transfer_self_employment_income"
_SOCIAL_SECURITY_FEATURE = "__acs_transfer_social_security_income"
_RETIREMENT_FEATURE = "__acs_transfer_retirement_income"
_PUBLIC_PENSION = "taxable_public_pension_income"
_FEDERAL_PENSION = "taxable_federal_pension_income"
_INVESTMENT_FEATURE = "__acs_transfer_interest_dividend_rental_income"
_HEAD_FEATURE = "__acs_transfer_is_household_head"
_TENURE_FEATURE = "__acs_transfer_tenure_code"

ACS_OPTIONAL_PERSON_TRANSFER_PREDICTORS: tuple[str, ...] = (
    _EMPLOYMENT_FEATURE,
    _SELF_EMPLOYMENT_FEATURE,
    _SOCIAL_SECURITY_FEATURE,
    _RETIREMENT_FEATURE,
    _INVESTMENT_FEATURE,
    _HEAD_FEATURE,
    _TENURE_FEATURE,
)

_GROUP_PERSON_COUNT = "__acs_transfer_person_count"
_GROUP_AGE_SUM = "__acs_transfer_age_sum"
_GROUP_FEMALE_COUNT = "__acs_transfer_female_count"
ACS_GROUP_TRANSFER_PREDICTORS: tuple[str, ...] = (
    _GROUP_PERSON_COUNT,
    _GROUP_AGE_SUM,
    _GROUP_FEMALE_COUNT,
    _STATE_FEATURE,
)

_GROUP_OPTIONAL_NAMES: Mapping[str, str] = {
    _EMPLOYMENT_FEATURE: "__acs_transfer_group_employment_income_sum",
    _SELF_EMPLOYMENT_FEATURE: "__acs_transfer_group_self_employment_income_sum",
    _SOCIAL_SECURITY_FEATURE: "__acs_transfer_group_social_security_income_sum",
    _RETIREMENT_FEATURE: "__acs_transfer_group_retirement_income_sum",
    _INVESTMENT_FEATURE: "__acs_transfer_group_investment_income_sum",
    _HEAD_FEATURE: "__acs_transfer_group_head_count",
    _TENURE_FEATURE: "__acs_transfer_group_tenure_code",
}

_DONOR_COMBINED_COMPONENTS: Mapping[str, tuple[str, ...]] = {
    _SOCIAL_SECURITY_FEATURE: (
        "social_security_retirement",
        "social_security_disability",
        "social_security_dependents",
        "social_security_survivors",
    ),
    _RETIREMENT_FEATURE: (
        "taxable_private_pension_income",
        "tax_exempt_private_pension_income",
        "taxable_public_pension_income",
        "tax_exempt_public_pension_income",
        "taxable_ira_distributions",
    ),
    _INVESTMENT_FEATURE: (
        "taxable_interest_income",
        "tax_exempt_interest_income",
        "qualified_dividend_income",
        "non_qualified_dividend_income",
        "rental_income",
        "estate_income",
    ),
}

_RECIPIENT_COMBINED_SOURCES: Mapping[str, str] = {
    _SOCIAL_SECURITY_FEATURE: "acs_social_security_income",
    _RETIREMENT_FEATURE: "acs_retirement_income",
    _INVESTMENT_FEATURE: "acs_interest_dividend_rental_income",
}

_TENURE_CODES: Mapping[str, float] = {
    "NONE": 0.0,
    "OWNED_WITH_MORTGAGE": 1.0,
    "OWNED WITH MORTGAGE": 1.0,
    "OWNER_WITH_MORTGAGE": 1.0,
    "OWNER WITH MORTGAGE": 1.0,
    "OWNED_OUTRIGHT": 2.0,
    "OWNED OUTRIGHT": 2.0,
    "OWNER_WITHOUT_MORTGAGE": 2.0,
    "OWNER WITHOUT MORTGAGE": 2.0,
    "RENTED": 3.0,
    "RENTER": 3.0,
}

#: Model-only namespace an opt-in person predictor extension must use, so it
#: can never be mistaken for, or written as, a frame column.
_EXTENSION_FEATURE_PREFIX = "__acs_transfer_"

_AVAILABILITY_PATTERN_DTYPE = np.uint64
_AVAILABILITY_PATTERN_MAX_OPTIONAL_PREDICTORS = np.iinfo(
    _AVAILABILITY_PATTERN_DTYPE
).bits


@dataclass(frozen=True)
class AcsPersonPredictorExtension:
    """An opt-in combined person predictor for the families one call names.

    The shared transfer never uses one: every family an extension does not
    name, and every call that passes none, keeps the shared predictors, seeds,
    draws and execution-contract payload byte for byte. On the donor the
    feature is the row sum of ``donor_components`` (a missing component makes
    the row's feature missing, as for the shared combined analogs); on the
    recipient it is the ``recipient_source`` column. With ``replaces=None``
    the feature follows the shared optional predictors; otherwise it stands
    in, at the same position, for that shared combined predictor. Each family
    can have up to 64 optional predictors, including the shared ones.
    """

    feature: str
    donor_components: tuple[str, ...]
    recipient_source: str
    families: tuple[str, ...]
    replaces: str | None = None

    def identity(self) -> dict[str, object]:
        """The JSON-ready definition bound into the execution contract."""

        return {
            "feature": self.feature,
            "donor_components": list(self.donor_components),
            "recipient_source": self.recipient_source,
            "families": list(self.families),
            "replaces": self.replaces,
        }


def _distinct_names(values: object) -> bool:
    return (
        isinstance(values, tuple)
        and bool(values)
        and all(isinstance(value, str) and value.strip() for value in values)
        and len(set(values)) == len(values)
    )


def _normalize_person_predictor_extensions(
    extensions: Iterable[AcsPersonPredictorExtension] | None,
) -> tuple[AcsPersonPredictorExtension, ...]:
    """Validate opt-in extensions on their own; ``None`` means none."""

    if extensions is None:
        return ()
    if isinstance(extensions, (str, bytes, AcsPersonPredictorExtension)):
        raise TypeError(
            "person_predictor_extensions must be a sequence of "
            "AcsPersonPredictorExtension."
        )
    items = tuple(extensions)
    reserved = {
        *ACS_PERSON_TRANSFER_PREDICTORS,
        *ACS_OPTIONAL_PERSON_TRANSFER_PREDICTORS,
        *ACS_GROUP_TRANSFER_PREDICTORS,
        *_GROUP_OPTIONAL_NAMES.values(),
    }
    features: set[str] = set()
    for item in items:
        if not isinstance(item, AcsPersonPredictorExtension):
            raise TypeError(
                "person_predictor_extensions must contain only "
                f"AcsPersonPredictorExtension, got {type(item).__name__}."
            )
        feature = item.feature
        if (
            not isinstance(feature, str)
            or not feature.startswith(_EXTENSION_FEATURE_PREFIX)
            or feature == _EXTENSION_FEATURE_PREFIX
        ):
            raise ValueError(
                f"ACS person predictor extension feature {feature!r} must be a "
                f"model-only name starting with {_EXTENSION_FEATURE_PREFIX!r}."
            )
        if feature in reserved or feature in features:
            raise ValueError(
                f"ACS person predictor extension feature {feature!r} clashes "
                "with a shared transfer predictor or another extension."
            )
        features.add(feature)
        if not _distinct_names(item.donor_components):
            raise ValueError(
                f"ACS person predictor extension {feature!r} needs a non-empty "
                "tuple of distinct donor component column names."
            )
        if not isinstance(item.recipient_source, str) or not (
            item.recipient_source.strip()
        ):
            raise ValueError(
                f"ACS person predictor extension {feature!r} needs a recipient "
                "source column name."
            )
        if not _distinct_names(item.families):
            raise ValueError(
                f"ACS person predictor extension {feature!r} needs a non-empty "
                "tuple of distinct family names."
            )
        if item.replaces is not None and item.replaces not in (
            _DONOR_COMBINED_COMPONENTS
        ):
            raise ValueError(
                f"ACS person predictor extension {feature!r} may replace only a "
                f"shared combined predictor {sorted(_DONOR_COMBINED_COMPONENTS)}, "
                f"not {item.replaces!r}."
            )
    return items


def acs_transfer_execution_contract_identity(
    *,
    targets: Sequence[str] | None = None,
    derive_schedule_d: bool = True,
    person_predictor_extensions: Sequence[AcsPersonPredictorExtension] | None = None,
    semp_covers_partnership_income: bool = False,
) -> dict[str, object]:
    """Bind the complete runtime predictor and target-codec contract.

    ``person_predictor_extensions`` enters the payload only when it is
    non-empty, so every caller that uses none (the shared plan, the pool lane,
    banked checkpoints and the spec projection) keeps the same payload and
    SHA-256. ``semp_covers_partnership_income`` (the ACS local lane,
    microcosm#1387) likewise enters only when True.
    """

    extensions = _normalize_person_predictor_extensions(person_predictor_extensions)
    requested_targets = frozenset(() if targets is None else targets)
    schedule_d_enabled = derive_schedule_d and bool(
        requested_targets & {_SCHEDULE_D_CGD_SOURCE, _SCHEDULE_D_CGD_EXCLUSIVE_WITH}
    )
    adult_care_enabled = _ADULT_CARE_EXPENSE in requested_targets
    entry_clock_enabled = _ENTRY_CLOCK_TARGET in requested_targets
    passive_enabled = _PASSIVE_PARTNERSHIP_S_CORP in requested_targets
    payload: dict[str, object] = {
        "schema_version": 3,
        "person_required_predictors": list(ACS_PERSON_TRANSFER_PREDICTORS),
        "immigration_required_predictors": list(_IMMIGRATION_REQUIRED_FEATURES),
        "person_optional_predictors": list(ACS_OPTIONAL_PERSON_TRANSFER_PREDICTORS),
        "group_required_predictors": list(ACS_GROUP_TRANSFER_PREDICTORS),
        "group_optional_names": dict(sorted(_GROUP_OPTIONAL_NAMES.items())),
        "donor_combined_components": {
            feature: list(columns)
            for feature, columns in sorted(_DONOR_COMBINED_COMPONENTS.items())
        },
        "recipient_combined_sources": dict(sorted(_RECIPIENT_COMBINED_SOURCES.items())),
        "housing": {
            "targets": sorted(_HOUSING_TRANSFER_TARGETS),
            "mandatory_features": [_HEAD_FEATURE, _TENURE_FEATURE],
            "head_source_precedence": [
                {"source": "is_household_head", "head_codes": [True]},
                {"source": "A_EXPRRP", "head_codes": [1, 2]},
                {"source": "A_LINENO", "head_codes": [1]},
            ],
            "tenure_source_precedence": [
                "tenure_type",
                "spm_unit_tenure_type",
            ],
        },
        "tenure_codes": dict(sorted(_TENURE_CODES.items())),
        "immigration_status_targets": list(_IMMIGRATION_STATUS_TARGETS),
        "immigration_status_model_target": _IMMIGRATION_STATUS_MODEL_TARGET,
        "immigration_baseline_excluded_statuses": sorted(
            _CONSTRAINED_IMMIGRATION_STATUSES
        ),
        "discrete_numeric_targets": sorted(_DISCRETE_NUMERIC_TARGETS),
        "structural_target_policies": {
            _PREGNANCY_TARGET: _pregnancy_structural_policy_identity(
                enabled=_PREGNANCY_TARGET in requested_targets,
            ),
            # A public pension request always draws the federal companion,
            # even when the caller names only the parent.
            _FEDERAL_PENSION: _federal_pension_structural_policy_identity(
                enabled=bool(requested_targets & {_PUBLIC_PENSION, _FEDERAL_PENSION}),
            ),
        },
        "post_transfer_structure": {
            "under_15_income": {
                "enabled": True,
                "age": _INCOME_UNIVERSE_AGE,
                "minimum_age": ACS_INCOME_UNIVERSE_MIN_AGE,
                "amounts": list(ACS_INCOME_UNIVERSE_AMOUNT_INPUTS),
                "flags": list(ACS_INCOME_UNIVERSE_FLAG_INPUTS),
                "operation": "set_amounts_to_zero_and_flags_to_false",
                "order": "before_every_other_post_transfer_step",
                "mutable_rows": "newly_imputed_cells_below_the_minimum_age",
                "refuse": ["age_not_finite_on_a_newly_imputed_cell"],
                "receipt": "cleared_draws_net_and_absolute",
            },
            "schedule_d_capital_gain_distributions": {
                "enabled": schedule_d_enabled,
                "source": _SCHEDULE_D_CGD_SOURCE,
                "exclusive_with": _SCHEDULE_D_CGD_EXCLUSIVE_WITH,
                "output": _SCHEDULE_D_CGD_COLUMN,
                "preserve_preexisting_nonnull": True,
                "share_asset": (
                    capital_gain_distribution_shares_asset_identity()
                    if schedule_d_enabled
                    else None
                ),
            },
            "adult_care": {
                "enabled": adult_care_enabled,
                "flag": _ADULT_CARE_FLAG,
                "expense": _ADULT_CARE_EXPENSE,
                "tax_unit_role": _ADULT_CARE_ROLE,
                "tax_unit_link": _ADULT_CARE_UNIT,
                "mutable_rows": "newly_imputed_expense_cells_only",
            },
            "humanitarian_immigration": {
                "enabled": set(_IMMIGRATION_STATUS_TARGETS).issubset(requested_targets),
                "targets": list(_IMMIGRATION_STATUS_TARGETS),
                "mutable_rows": "newly_imputed_paired_cells_only",
                "target_basis": "manifest_residual_after_immutable_asec_mass",
                "selection": "stable_person_hash_in_manifest_draw_order",
                "candidate_shortfall": "take_every_candidate_error_below_composition_band_floor",
            },
            "immigration_clock_age_bound": {
                "enabled": entry_clock_enabled,
                "target": _ENTRY_CLOCK_TARGET,
                "age": _ENTRY_CLOCK_AGE,
                "rule": "cap_at_floor_age_plus_one",
                "mutable_rows": "newly_imputed_clock_cells_only",
            },
            "passive_partnership_s_corp": {
                "enabled": passive_enabled,
                "subset": _PASSIVE_PARTNERSHIP_S_CORP,
                "line_32": list(_LINE_32_COMPONENTS),
                "tax_unit_link": _ADULT_CARE_UNIT,
                "rule": "zero_subset_where_person_or_tax_unit_line_32_is_zero",
                "mutable_rows": "newly_imputed_subset_cells_only",
            },
            "self_employment_components": {
                "enabled": True,
                "measured_total": _SELF_EMPLOYMENT_TOTAL,
                "components": list(ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS),
                "operation": "set_to_zero",
                "mutable_rows": (
                    "newly_imputed_component_cells_where_recipient_total_not_imputed"
                ),
            },
        },
    }
    if extensions:
        # Opt-in only: an empty extension list must not change the payload.
        payload["person_predictor_extensions"] = [
            extension.identity() for extension in extensions
        ]
    if semp_covers_partnership_income:
        # Opt-in only: the key is absent, not False, when the lane is off, so
        # every national and default digest stays the same.
        post_transfer = payload["post_transfer_structure"]
        assert isinstance(post_transfer, dict)
        post_transfer["semp_covered_partnership_income"] = {
            "enabled": _SEMP_COVERED_PARTNERSHIP in requested_targets,
            "covered": list(ACS_SEMP_COVERED_LINE_32_INPUTS),
            "measured_column": _ACS_SEMP,
            "tax_unit_link": _ADULT_CARE_UNIT,
            "tax_unit_role": _ADULT_CARE_ROLE,
            "rows": [
                "own_semp_finite_nonzero",
                "head_or_spouse_of_unit_with_head_or_spouse_semp_finite_nonzero",
                "semp_blank",
            ],
            "operation": "set_to_zero",
            "order": "before_passive_partnership_s_corp",
            "mutable_rows": ("newly_imputed_cells_where_recipient_total_not_imputed"),
            "tax_unit_roles": list(ACS_TAX_UNIT_ROLES),
            "role_decoding": "utf8_replace_then_ascii_upper",
            "refuse": [
                "missing_column",
                "malformed_tax_unit_role",
                "non_numeric_semp",
                "semp_blank_on_every_person_aged_15_plus",
            ],
            "receipt": "discarded_draws_unweighted_and_household_weighted",
        }
    payload["sha256"] = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    return payload


type TargetFamilies = Mapping[str, Mapping[str, Sequence[str]]]

# The production QRF surface is an ACS-transfer contract, not the release
# export-coverage contract.  Runtime-owned leaves (take-up draws, immigration,
# hours-before-LSR, and marketplace-plan inputs) are deliberately absent: the
# fiscal-refresh runtime seeds them after the raw donor/base-pool stage.  A raw
# donor therefore cannot provide a meaningful QRF target for those columns.
#
# Keep this declaration entity- and family-scoped so the donor-readiness gate,
# transfer, and post-transfer coverage audit all consume the exact same plan.
_DECLARED_ACS_TRANSFER_TARGET_FAMILIES: dict[str, dict[str, tuple[str, ...]]] = {
    "person": {
        # Every PUF person output the ACS does not observe natively. Schedule E
        # line 32 travels by entity: the donor carries partnership_income and
        # s_corp_income as separate leaves (microcosm#1258), so neither is an
        # exact-zero universe that the transfer must leave alone.
        "puf_tax_itemization": tuple(
            target
            for target in PUF_TAX_DETAIL_PERSON_LEAVES
            if target not in ACS_NATIVE_PERSON_INPUTS
        ),
        # The Schedule D capital-gain-distributions memo leg is deliberately
        # NOT a QRF target: the base derives it deterministically as a
        # packaged share of positive long-term gains where the non-Schedule-D
        # route is absent (the reporting routes are mutually exclusive on a
        # real return), and an independent fit would break that accounting
        # identity. The transfer re-derives it from the transferred parents
        # instead — see :func:`derive_acs_schedule_d_capital_gain_distributions`.
        #
        # CDCC adult-care leg (#451 items 1-2): the qualifying-person flag
        # and the pre-subsidy care-expense carrier. Post-fit, the expense
        # surface is reconciled to the statute structure (one qualifying
        # carrier per tax unit) — see :func:`reconcile_acs_adult_care`.
        "adult_care": (
            "is_incapable_of_self_care",
            "pre_subsidy_care_expenses",
        ),
        "housing": _ADDITIONAL_PERSON_TRANSFER_TARGETS,
        "model_required_numeric": (
            "bank_account_assets",
            "bond_assets",
            "health_insurance_premiums_without_medicare_part_b",
            "hours_worked_last_week",
            "other_medical_expenses",
            "over_the_counter_health_expenses",
            "stock_assets",
            "tax_exempt_private_pension_income",
            "tax_exempt_public_pension_income",
            "unemployment_compensation",
            "veterans_benefits",
        ),
        "model_required_boolean": (
            "has_champva_health_coverage_at_interview",
            "has_esi",
            "has_indian_health_service_coverage_at_interview",
            "has_marketplace_health_coverage_at_interview",
            "has_medicaid_health_coverage_at_interview",
            "has_non_marketplace_direct_purchase_health_coverage_at_interview",
            "has_other_means_tested_health_coverage_at_interview",
            "has_tricare_health_coverage_at_interview",
            "has_va_health_coverage_at_interview",
            "is_blind",
            "is_disabled",
            "is_full_time_college_student",
            "is_pregnant",
            # WICYN's adult-female reporter is the physical carrier for this
            # source receipt fact. The consumer-source index separately pins
            # every engine receiver and aggregation entity so new or regrouped
            # receives_wic consumers require explicit review (microcosm#591).
            "receives_wic",
        ),
        "model_required_discrete": ("own_children_in_household",),
    },
    "tax_unit": {
        # The 23-stage base carries the second-home mortgage legs as
        # all-zero schema columns (the mortgage surface consolidated onto
        # the first-home leaves), so they offer no donor signal; the
        # donor-coverage gate hard-fails an all-engine-default target.
        "puf_tax_itemization": tuple(
            target
            for target in PUF_TAX_DETAIL_DEFAULT_TAX_UNIT_OUTPUTS
            if target
            not in {
                "second_home_mortgage_balance",
                "second_home_mortgage_origination_year",
            }
        ),
    },
    "spm_unit": {
        # Housing-assistance receipt is source-observed in the raw pool. Other
        # takes_up_* leaves are runtime-owned draws and are not donor targets.
        "benefit_participation": ("takes_up_housing_assistance_if_eligible",),
        # Reported TANF/SNAP receipt is produced from annual ASEC amounts before
        # cloning and transferred with the other model-required booleans.
        "model_required_boolean": ("receives_snap", "receives_tanf"),
        "model_required_numeric": ("spm_unit_pre_subsidy_childcare_expenses",),
    },
}


@dataclass(frozen=True)
class AcsTransferPattern:
    """One complete-case QRF used for an ACS availability pattern."""

    name: str
    observed_optional_predictors: tuple[str, ...]
    predictors: tuple[str, ...]
    seed: int
    weight_kind: str
    donor_rows: int
    recipient_rows: int
    #: Ordered ``(model_target, regime)`` pairs explicitly requested by the
    #: transfer owner and detected from this pattern's exact encoded donors.
    #: Ordinary callers opt out, preserving the legacy provenance surface.
    target_regimes: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class AcsImputedInput:
    """Provenance for one input column imputed onto the ACS frame."""

    column: str
    entity: str
    family: str
    donor_spine: str
    donor_channel: str | None
    predictors: tuple[str, ...]
    seed: int
    weight_kind: str
    patterns: tuple[AcsTransferPattern, ...] = ()
    #: Number of recipient null cells this operation filled.
    imputed_recipient_rows: int = 0
    unmodeled_recipient_rows: int = 0
    #: Non-fit derivation kind for deterministic post-transfer columns
    #: (e.g. ``"split_component_by_share"``); ``None`` for QRF-fitted ones.
    derivation: str | None = None
    #: Post-fit structural reconciliation counts, when the column's surface
    #: was adjusted to a statute contract after prediction.
    reconciliation: Mapping[str, object] | None = None
    #: Hard-domain and source-person fanout proof for structurally constrained
    #: transfer targets. This is receipt-only and never enters the frame.
    structural_receipt: Mapping[str, object] | None = None
    #: What the under-15 rule took out of this column
    #: (:func:`clear_under_15_income`); ``None`` for a column it does not
    #: cover. Apart from ``reconciliation``, which a later step may write.
    under_15_income: Mapping[str, object] | None = None


@dataclass(frozen=True)
class AcsTransferResult:
    """An ACS frame plus immutable, non-export imputation provenance."""

    frame: Frame
    imputed_inputs: tuple[AcsImputedInput, ...] = ()
    fit_records: tuple[FitWeightRecord, ...] = ()
    deferred_inputs: tuple[str, ...] = ()
    resolved_donor_channel: str | None = None


@dataclass(frozen=True)
class AcsTransferBankPatternStep:
    """One availability pattern's state transition for a banked target."""

    pattern: str
    state_before: QRFChainState
    state_after: QRFChainState


@dataclass(frozen=True)
class AcsTransferTargetCheckpoint:
    """Raw draws and chain states for one ordered ACS model target."""

    target_index: int
    total_targets: int
    entity: str
    family: str
    family_targets: tuple[str, ...]
    model_targets: tuple[str, ...]
    model_target: str
    exported_targets: tuple[str, ...]
    raw_draw: np.ndarray
    pattern_steps: tuple[AcsTransferBankPatternStep, ...]
    federal_pension_policy: Mapping[str, object] | None = None

    def __post_init__(self) -> None:
        raw_draw = np.asarray(self.raw_draw)
        if raw_draw.ndim != 1 or raw_draw.dtype != np.dtype(np.float64):
            raise ValueError(
                "ACS transfer target checkpoints require a one-dimensional "
                "float64 raw draw."
            )
        raw_draw = np.ascontiguousarray(raw_draw)
        raw_draw.setflags(write=False)
        object.__setattr__(self, "raw_draw", raw_draw)


class AcsTransferTargetBank(Protocol):
    """Durable target store consumed by the checkpointed ACS transfer path."""

    def load_target(
        self,
        *,
        target_index: int,
        total_targets: int,
        entity: str,
        family: str,
        family_targets: tuple[str, ...],
        model_targets: tuple[str, ...],
        model_target: str,
        exported_targets: tuple[str, ...],
        recipient_rows: int,
        expected_states: Mapping[str, QRFChainState],
        federal_pension_policy: Mapping[str, object] | None = None,
    ) -> AcsTransferTargetCheckpoint | None:
        """Load one valid target or return ``None`` so it is rebuilt."""

        ...

    def write_target(self, checkpoint: AcsTransferTargetCheckpoint) -> None:
        """Atomically persist one completed target."""

        ...


@dataclass(frozen=True)
class _FeatureSurface:
    donor: pd.DataFrame
    recipient: pd.DataFrame
    required: tuple[str, ...]
    optional: tuple[str, ...]


@dataclass(frozen=True)
class _FamilyFit:
    predictions: Mapping[str, np.ndarray]
    patterns: tuple[AcsTransferPattern, ...]
    fit_records: tuple[FitWeightRecord, ...]
    predictors: tuple[str, ...]
    weight_kind: str
    family_seed: int
    target_encodings: Mapping[str, _TargetEncoding]


@dataclass(frozen=True)
class _BankPatternContext:
    pattern: AcsTransferPattern
    recipient_positions: np.ndarray
    donor_mask: np.ndarray


@dataclass(frozen=True)
class _TargetEncoding:
    """A QRF-compatible representation with enough information to decode it."""

    model_values: pd.Series
    kind: str
    support: np.ndarray | None = None
    categories: tuple[Any, ...] = ()
    model_target: str = ""
    category_position: int | None = None


@dataclass(frozen=True)
class _PregnancyStructuralPlan:
    """Pre-QRF pregnancy scope plus enough state for deterministic fanout."""

    qrf_missing: np.ndarray
    source_codes: np.ndarray
    source_values: np.ndarray
    qrf_source_groups: np.ndarray
    representative_positions: np.ndarray
    eligibility: np.ndarray
    receipt: Mapping[str, object]


def required_acs_transfer_inputs() -> frozenset[str]:
    """Return every model leaf in the declared production transfer plan."""

    return frozenset(
        target
        for entity_families in _DECLARED_ACS_TRANSFER_TARGET_FAMILIES.values()
        for targets in entity_families.values()
        for target in targets
    )


#: Person columns the default transfer DERIVES deterministically after the
#: QRF fits (never fitted themselves). Coverage checks require them on the
#: recipient exactly like declared plan targets.
ACS_DERIVED_TRANSFER_INPUTS: tuple[str, ...] = (
    "schedule_d_capital_gain_distributions",
)


def acs_derived_transfer_expectations(
    target_families: TargetFamilies,
) -> dict[str, str]:
    """Derived columns a plan implies, mapped to their entity.

    The Schedule D CGD memo leg is derivable exactly when both of its
    parents are person targets of the plan — the same condition
    :func:`_apply_post_transfer_structure` derives under, so coverage
    expectations and production stay in lockstep (a custom test plan that
    never transfers the parents owes no derived column).
    """

    person_targets = {
        target
        for targets in target_families.get("person", {}).values()
        for target in targets
    }
    if {_SCHEDULE_D_CGD_SOURCE, _SCHEDULE_D_CGD_EXCLUSIVE_WITH} <= person_targets:
        return {_SCHEDULE_D_CGD_COLUMN: "person"}
    return {}


_SCHEDULE_D_CGD_COLUMN = "schedule_d_capital_gain_distributions"
_SCHEDULE_D_CGD_SOURCE = "long_term_capital_gains_before_response"
_SCHEDULE_D_CGD_EXCLUSIVE_WITH = "non_sch_d_capital_gains"

_ADULT_CARE_FLAG = "is_incapable_of_self_care"
_ADULT_CARE_EXPENSE = "pre_subsidy_care_expenses"
# Schedule E line 32 by entity and its section 469 passive subset
# (microcosm#1239, #1258). The primary PUF pass places the subset on the people
# who carry line 32 and zeros it where the unit drew none; a person-grain
# transfer draw must keep the same coherence, so the post-transfer step below
# restores it on cells it filled.
_PASSIVE_PARTNERSHIP_S_CORP = "passive_partnership_s_corp_income"
_LINE_32_COMPONENTS = ("partnership_income", "s_corp_income")
_ADULT_CARE_ROLE = "tax_unit_role_input"
_ADULT_CARE_UNIT = "person_tax_unit_id"
# A transferred entry clock is drawn from donors near the recipient's age, not
# at it, so the post-transfer step below caps it at the recipient's floor(age)
# + 1 (see :func:`bound_transferred_us_entry_clock`).
_ENTRY_CLOCK_TARGET = US_IMMIGRATION_YEARS_SINCE_ENTRY_COLUMN
_ENTRY_CLOCK_AGE = "age"
# microcosm#1387: the raw ACS self-employment column, and the one line-32 leaf
# it already contains. ACS SEMP includes own-partnership income (2024 ACS
# Subject Definitions p. 94) and excludes incorporated-business profit, whose
# owners ACS counts as wage workers (p. 65), so s_corp_income is not covered.
_ACS_SEMP = "SEMP"
_SEMP_COVERED_PARTNERSHIP = "partnership_income"
ACS_SEMP_COVERED_LINE_32_INPUTS: tuple[str, ...] = (_SEMP_COVERED_PARTNERSHIP,)
_SEMP_COVERED_REQUIRED = (_ACS_SEMP, _ADULT_CARE_UNIT, _ADULT_CARE_ROLE)
#: The tax-unit roles microunit emits (microcosm-frame units.py).
ACS_TAX_UNIT_ROLES: tuple[str, ...] = ("HEAD", "SPOUSE", "DEPENDENT")


def acs_tax_unit_head_or_spouse(
    roles: pd.Series,
    units: pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(head_or_spouse, malformed)`` masks for tax-unit roles.

    Bytes decode as UTF-8 (an undecodable byte becomes U+FFFD) and ASCII
    roles fold to upper case, as the PUF tax-unit demographics read roles.
    ``malformed`` marks a role outside HEAD/SPOUSE/DEPENDENT, a non-ASCII
    role (so a lookalike such as ``"ſpouſe"`` is not read as SPOUSE) and a
    missing role on a row that has a tax unit. The SEMP-covered partnership
    rule and its gate refuse those rows rather than read them as neither head
    nor spouse, which would skip their tax unit silently (microcosm#1387).
    """

    decoded = (
        roles.map(
            lambda value: (
                value.decode("utf-8", errors="replace")
                if isinstance(value, bytes)
                else value
            )
        )
        .astype("object")
        .astype("string")
    )
    ascii_only = (
        decoded.map(lambda value: value.isascii(), na_action="ignore")
        .astype("boolean")
        .to_numpy(dtype=bool, na_value=False)
    )
    decoded = decoded.str.upper()
    present = decoded.notna().to_numpy(dtype=bool)
    known = ascii_only & decoded.isin(ACS_TAX_UNIT_ROLES).to_numpy(
        dtype=bool, na_value=False
    )
    has_unit = units.notna().to_numpy(dtype=bool)
    head_or_spouse = known & decoded.isin(("HEAD", "SPOUSE")).to_numpy(
        dtype=bool, na_value=False
    )
    malformed = (present & ~known) | (~present & has_unit)
    return head_or_spouse, malformed


def _require_semp_covered_columns(columns: Sequence[str]) -> None:
    missing = [column for column in _SEMP_COVERED_REQUIRED if column not in columns]
    if missing:
        raise ValueError(
            "The SEMP-covered partnership rule needs person column(s) "
            f"{missing}; refusing to treat them as zero."
        )


#: ACS asks the income questions of people aged 15 and over (2024 ACS Subject
#: Definitions, p. 93); SEMP is blank below that age (2024 ACS PUMS data
#: dictionary).
ACS_INCOME_UNIVERSE_MIN_AGE = 15
_INCOME_UNIVERSE_AGE = "age"

#: Person columns a transfer never leaves a drawn value in below
#: ``ACS_INCOME_UNIVERSE_MIN_AGE`` (microcosm#2105). The ACS asks nobody under
#: 15 about income, and neither does the CPS ASEC (2025 ASEC documentation,
#: data dictionary pp. 6C-21 to 6C-31, where the universe is "All Persons aged
#: 15+"). A draw there comes from other people's records and measures nothing.
#:
#: The columns are every income amount a declared plan draws for a person, in
#: the order of the eight ACS income types (Subject Definitions pp. 94-96),
#: then the income only a tax return counts, then the business columns that
#: describe that income. The two native earnings leaves and the Schedule D memo
#: are named for a plan that draws them; no declared plan does. The federal
#: pension, passive and collectibles columns are parts of other columns here.
#:
#: Left out: the four Social Security columns and ``ssi``, because children do
#: receive them, and everything that is not income (deductions, contributions,
#: expenses, assets, hours and weeks, health coverage, take-up, schooling and
#: immigration). Tax-unit and SPM-unit columns belong to the unit, not to a
#: child in it.
ACS_INCOME_UNIVERSE_AMOUNT_INPUTS: tuple[str, ...] = (
    # Wages and self-employment, the owner's business and farm included.
    "employment_income_before_lsr",
    "self_employment_income_before_lsr",
    "self_employment_income_last_year",
    "sstb_self_employment_income_before_lsr",
    "farm_income",
    "farm_operations_income",
    "partnership_income",
    "partnership_self_employment_net_earnings",
    # Interest, dividends, net rent, royalties, estates and trusts.
    "taxable_interest_income",
    "tax_exempt_interest_income",
    "qualified_dividend_income",
    "non_qualified_dividend_income",
    "rental_income",
    "farm_rent_income",
    "estate_income",
    # Retirement, survivor and disability pensions, account withdrawals too.
    "taxable_private_pension_income",
    "tax_exempt_private_pension_income",
    "taxable_public_pension_income",
    "tax_exempt_public_pension_income",
    "taxable_federal_pension_income",
    "taxable_ira_distributions",
    "tax_exempt_ira_distributions",
    "taxable_401k_distributions",
    "taxable_403b_distributions",
    "taxable_sep_distributions",
    "keogh_distributions",
    "disability_benefits",
    # All other income. Educational assistance is a CPS income item (ED_VAL).
    "unemployment_compensation",
    "workers_compensation",
    "strike_benefits",
    "veterans_benefits",
    "alimony_income",
    "child_support_received",
    "educational_assistance",
    "miscellaneous_income",
    # Income a tax return counts and the ACS leaves out.
    "short_term_capital_gains",
    "long_term_capital_gains_before_response",
    "long_term_capital_gains_on_collectibles",
    "non_sch_d_capital_gains",
    "schedule_d_capital_gain_distributions",
    "investment_income_elected_form_4952",
    "salt_refund_income",
    "s_corp_income",
    "passive_partnership_s_corp_income",
    "qualified_bdc_income",
    "qualified_reit_and_ptp_income",
    # A business's wages and property, which cap the deduction on its income.
    "w2_wages_from_qualified_business",
    "sstb_w2_wages_from_qualified_business",
    "unadjusted_basis_qualified_property",
    "sstb_unadjusted_basis_qualified_property",
)
#: Flags that describe business income. Without the income there is nothing for
#: them to describe, so they are False below the age, as they are on a copied
#: record's dependent.
ACS_INCOME_UNIVERSE_FLAG_INPUTS: tuple[str, ...] = (
    "estate_income_would_be_qualified",
    "farm_operations_income_would_be_qualified",
    "farm_rent_income_would_be_qualified",
    "partnership_s_corp_income_would_be_qualified",
    "rental_income_would_be_qualified",
    "self_employment_income_would_be_qualified",
    "sstb_self_employment_income_would_be_qualified",
    "business_is_sstb",
)
ACS_INCOME_UNIVERSE_INPUTS: tuple[str, ...] = (
    *ACS_INCOME_UNIVERSE_AMOUNT_INPUTS,
    *ACS_INCOME_UNIVERSE_FLAG_INPUTS,
)


def acs_semp_values(semp: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(values, non_numeric)`` for an ACS ``SEMP`` column.

    ``values`` is float64 with blank cells as NaN. ``non_numeric`` marks a
    cell that holds something (text, a blank string) that does not parse as
    a number; reading it as blank would put the row outside the income
    universe and zero its partnership draw silently (microcosm#1387).
    """

    values = pd.to_numeric(semp, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    non_numeric = semp.notna().to_numpy(dtype=bool) & np.isnan(values)
    return values, non_numeric


def acs_semp_age_counts(
    person: pd.DataFrame, semp: np.ndarray
) -> dict[str, int] | None:
    """Count SEMP cells that disagree with the ACS income universe's age.

    Returns ``None`` without an ``age`` column. ``blank_semp_age_15_plus_rows``
    counts blank SEMP at age 15 or over and ``finite_semp_under_15_rows``
    finite SEMP below it; real PUMS has neither, and
    ``persons_aged_15_plus`` is the denominator.
    """

    if "age" not in person.columns:
        return None
    age = pd.to_numeric(person["age"], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    adult = age >= ACS_INCOME_UNIVERSE_MIN_AGE
    child = age < ACS_INCOME_UNIVERSE_MIN_AGE
    return {
        "persons_aged_15_plus": int(adult.sum()),
        "blank_semp_age_15_plus_rows": int((adult & np.isnan(semp)).sum()),
        "finite_semp_under_15_rows": int((child & np.isfinite(semp)).sum()),
    }


def _check_semp_covered_inputs(
    person: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, int] | None]:
    """Refuse inputs the SEMP-covered partnership rule cannot read honestly.

    Returns ``(semp, head_or_spouse, age_counts)``. Refuses a missing column,
    a malformed tax-unit role, a ``SEMP`` cell that is not a number, and a
    frame with an ``age`` column in which every person aged 15 or over has
    blank ``SEMP`` (an extract that lost SEMP would otherwise zero every
    partnership draw as outside the income universe). Partial disagreement
    with the income universe's age is counted, not refused.
    """

    _require_semp_covered_columns(person.columns)
    semp, non_numeric = acs_semp_values(person[_ACS_SEMP])
    if non_numeric.any():
        examples = sorted(
            {repr(value) for value in person[_ACS_SEMP].to_numpy()[non_numeric]}
        )[:5]
        raise ValueError(
            f"The SEMP-covered partnership rule found {int(non_numeric.sum())} "
            f"SEMP value(s) that are not numbers (examples {examples}); "
            "refusing to read them as blank."
        )
    head_or_spouse, malformed = acs_tax_unit_head_or_spouse(
        person[_ADULT_CARE_ROLE], person[_ADULT_CARE_UNIT]
    )
    if malformed.any():
        examples = sorted(
            {str(value) for value in person[_ADULT_CARE_ROLE].to_numpy()[malformed]}
        )[:5]
        raise ValueError(
            "The SEMP-covered partnership rule found "
            f"{int(malformed.sum())} person row(s) whose tax_unit_role_input is "
            f"not one of {list(ACS_TAX_UNIT_ROLES)} (examples {examples}); "
            "refusing to read them as neither head nor spouse."
        )
    age_counts = acs_semp_age_counts(person, semp)
    if (
        age_counts is not None
        and age_counts["persons_aged_15_plus"] > 0
        and age_counts["blank_semp_age_15_plus_rows"]
        == age_counts["persons_aged_15_plus"]
    ):
        raise ValueError(
            "SEMP is blank on every one of the "
            f"{age_counts['persons_aged_15_plus']} person row(s) aged 15 or "
            "over; the ACS extract has lost SEMP, and the SEMP-covered "
            "partnership rule would zero every partnership draw."
        )
    return semp, head_or_spouse, age_counts


def _acs_person_design_weights(recipient: Frame) -> np.ndarray | None:
    """Return each person's household design weight, or None without one.

    PolicyEngine weights a person by their household, so the under-15 and
    SEMP-covered partnership receipts sum the draws they remove with these
    weights. A frame without household weights, ids or a unique weight per
    household gives None, and a receipt then carries unweighted sums only.
    """

    if "household" not in recipient.weighted_entities:
        return None
    person = recipient.table(recipient.schema.person_entity)
    household = recipient.table("household")
    if (
        "household_id" not in household.columns
        or "person_household_id" not in person.columns
    ):
        return None
    by_household = pd.Series(
        np.asarray(recipient.weights_for("household").values, dtype=np.float64),
        index=household["household_id"].to_numpy(),
    )
    if not by_household.index.is_unique:
        return None
    weights = (
        pd.Series(person["person_household_id"].to_numpy())
        .map(by_household)
        .to_numpy(dtype=np.float64, na_value=np.nan)
    )
    return None if np.isnan(weights).any() else weights


def derive_acs_schedule_d_capital_gain_distributions(
    person: pd.DataFrame,
    *,
    share: float | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    """Re-derive the Schedule D CGD memo leg from transferred parents.

    Mirrors the base's ``split_component_by_share`` operation exactly: the
    packaged SOCA share of positive long-term gains, eligible only where the
    mutually exclusive non-Schedule-D route is non-positive. Deterministic —
    an independent QRF fit of this leaf would break the route-exclusivity
    and share-of-parent identities the base construction guarantees.
    """

    from microcosm.build.us_runtime.capital_gain_distributions import (
        load_capital_gain_distribution_shares,
    )

    ratio = (
        float(
            load_capital_gain_distribution_shares().schedule_d_cgd_share_of_lt_net_gains
        )
        if share is None
        else float(share)
    )
    if not np.isfinite(ratio) or not 0.0 < ratio < 1.0:
        raise ValueError(
            "Schedule D capital-gain-distribution share must be finite in (0, 1)."
        )
    source = pd.to_numeric(person[_SCHEDULE_D_CGD_SOURCE], errors="coerce")
    other_route = pd.to_numeric(person[_SCHEDULE_D_CGD_EXCLUSIVE_WITH], errors="coerce")
    if source.isna().any() or other_route.isna().any():
        raise ValueError(
            "Schedule D CGD derivation requires complete transferred "
            f"parents; {_SCHEDULE_D_CGD_SOURCE} has "
            f"{int(source.isna().sum())} and {_SCHEDULE_D_CGD_EXCLUSIVE_WITH} "
            f"has {int(other_route.isna().sum())} missing value(s)."
        )
    eligible = (source > 0.0) & (other_route <= 0.0)
    values = np.where(eligible.to_numpy(), ratio * source.to_numpy(), 0.0)
    provenance = {
        "share": ratio,
        "eligible_rows": int(eligible.sum()),
        "rows": int(len(person)),
        "derived_total": float(values.sum()),
    }
    return values.astype(np.float64), provenance


def acs_adult_care_qualifying_rows(person: pd.DataFrame) -> pd.Series:
    """Return the section 21 qualifying-person mask for ACS adult care.

    An incapable dependent qualifies directly.  An incapable tax-unit head or
    spouse qualifies only when the unit contains a spouse row.  Missing input
    columns fail closed so callers cannot silently broaden the carrier set.
    """

    required = {_ADULT_CARE_FLAG, _ADULT_CARE_ROLE, _ADULT_CARE_UNIT}
    missing = sorted(required - set(person.columns))
    if missing:
        raise ValueError(
            "ACS adult-care qualification is missing required person "
            f"columns: {missing}."
        )

    flag = person[_ADULT_CARE_FLAG].fillna(False).astype(bool)
    role = person[_ADULT_CARE_ROLE].astype(str)
    units = person[_ADULT_CARE_UNIT]
    is_dependent = role.eq("DEPENDENT")
    is_head = role.eq("HEAD")
    is_spouse = role.eq("SPOUSE")
    unit_married = is_spouse.groupby(units).transform("any")
    return flag & (is_dependent | ((is_head | is_spouse) & unit_married))


def reconcile_acs_adult_care(
    person: pd.DataFrame,
    *,
    mutable_rows: np.ndarray | pd.Series | None = None,
) -> tuple[pd.Series, dict[str, int]]:
    """Reconcile transferred adult-care expenses to the statute structure.

    The base's construction guarantees every expense carrier is a section 21
    qualifying person of its tax unit and each unit carries at most one
    carrier; independent person-grain predictions cannot. Deterministically:
    clear expenses on non-qualifying people, then keep only the largest
    carrier per unit (ties broken by row order).

    When ``mutable_rows`` is supplied, only those newly imputed expense cells
    may change. A pre-existing positive carrier blocks every mutable carrier
    in its unit, preserving raw values while preventing the transfer from
    introducing an additional carrier.
    """

    raw_expenses = pd.to_numeric(person[_ADULT_CARE_EXPENSE], errors="coerce")
    expenses = raw_expenses.fillna(0.0)
    if mutable_rows is None:
        mutable = pd.Series(True, index=person.index)
    else:
        mutable_array = np.asarray(mutable_rows, dtype=bool)
        if mutable_array.ndim != 1 or len(mutable_array) != len(person):
            raise ValueError(
                "mutable_rows must be a one-dimensional mask aligned to person."
            )
        mutable = pd.Series(mutable_array, index=person.index)
    units = person[_ADULT_CARE_UNIT]
    qualifying = acs_adult_care_qualifying_rows(person)

    mutable_positive = mutable & (expenses > 0.0)
    cleared_ineligible_mask = mutable_positive & ~qualifying
    cleared_ineligible = int(cleared_ineligible_mask.sum())

    candidates = mutable_positive & qualifying
    immutable_positive = ~mutable & (expenses > 0.0)
    unit_has_immutable = immutable_positive.groupby(units).transform("any")
    ranked = (-expenses.where(candidates, 0.0)).groupby(units).rank(method="first")
    keep = candidates & ~unit_has_immutable & ranked.eq(1.0)
    cleared_multi_carrier = int((candidates & ~keep).sum())

    reconciled = expenses.copy() if mutable_rows is None else raw_expenses.copy()
    reconciled.loc[keep] = expenses.loc[keep]
    reconciled.loc[mutable & ~keep] = 0.0

    counts = {
        "cleared_ineligible_carriers": cleared_ineligible,
        "cleared_multi_carrier_rows": cleared_multi_carrier,
        "remaining_carriers": int((reconciled > 0.0).sum()),
    }
    return reconciled, counts


def reconcile_acs_passive_partnership_s_corp(
    person: pd.DataFrame,
    *,
    mutable_rows: np.ndarray | pd.Series,
) -> tuple[pd.Series, dict[str, int]]:
    """Zero a transferred passive subset that has no line-32 total under it.

    The passive amount is a subset of Schedule E line 32. On every cell this
    transfer filled, it is set to zero when the person's own line-32 amount
    (``partnership_income`` plus ``s_corp_income``) is zero, or when the
    person's tax unit has a zero line-32 total. Cells the transfer did not fill
    keep their values, and nonzero subsets under a nonzero total are kept in
    full: a passive amount larger than, or of the other sign from, line 32 is
    lawful when nonpassive losses offset it.
    """

    missing_components = [
        component
        for component in _LINE_32_COMPONENTS
        if component not in person.columns
    ]
    if missing_components:
        raise ValueError(
            "Passive partnership/S-corp reconciliation requires both "
            "transferred line-32 components (partnership_income and "
            f"s_corp_income) on the recipient; missing {missing_components}."
        )
    if _ADULT_CARE_UNIT not in person.columns:
        raise ValueError(
            "Passive partnership/S-corp reconciliation requires person_tax_unit_id."
        )
    mutable = np.asarray(mutable_rows, dtype=bool)
    if mutable.ndim != 1 or len(mutable) != len(person):
        raise ValueError(
            "mutable_rows must be a one-dimensional mask aligned to person."
        )
    raw = pd.to_numeric(person[_PASSIVE_PARTNERSHIP_S_CORP], errors="coerce")
    person_total = pd.Series(0.0, index=person.index)
    for component in _LINE_32_COMPONENTS:
        person_total = person_total + pd.to_numeric(
            person[component], errors="coerce"
        ).fillna(0.0)
    unit_total = person_total.groupby(person[_ADULT_CARE_UNIT]).transform("sum")
    no_line_32 = ((person_total == 0.0) | (unit_total == 0.0)).to_numpy()
    clear = mutable & no_line_32 & raw.fillna(0.0).ne(0.0).to_numpy()
    reconciled = raw.copy()
    reconciled.loc[clear] = 0.0
    counts = {
        "cleared_subset_without_line_32": int(clear.sum()),
        "remaining_nonzero_subset_rows": int(
            (mutable & reconciled.fillna(0.0).ne(0.0).to_numpy()).sum()
        ),
    }
    return reconciled, counts


def declared_acs_transfer_target_families() -> TargetFamilies:
    """Return the donor-independent production QRF target declaration.

    The nested tuples are immutable; fresh dictionaries prevent a caller from
    mutating the module-owned contract. Unlike
    :func:`default_acs_transfer_target_families`, this declaration retains
    absent targets so a preflight gate can fail closed before ACS acquisition.
    """

    return {
        entity: dict(entity_families)
        for entity, entity_families in _DECLARED_ACS_TRANSFER_TARGET_FAMILIES.items()
    }


def default_acs_transfer_target_families(donor: Frame) -> TargetFamilies:
    """Return declared production targets that this donor actually carries.

    Library callers using the implicit plan retain donor-observed behavior.
    The production staging builder instead uses the unfiltered declaration,
    gates it, and passes that exact plan explicitly to the transfer.
    """

    families: dict[str, dict[str, tuple[str, ...]]] = {}
    for entity, entity_families in declared_acs_transfer_target_families().items():
        if entity not in donor.entities:
            continue
        columns = donor.table(entity).columns
        for family, declared_targets in entity_families.items():
            targets = tuple(target for target in declared_targets if target in columns)
            if targets:
                families.setdefault(entity, {})[family] = targets
    return families


def acs_transfer_donor_requirements(
    donor: Frame,
    target_families: TargetFamilies,
) -> dict[str, tuple[str, ...]]:
    """Resolve raw donor columns consumed by one exact QRF transfer plan.

    Required person/state predictors and every entity-scoped target are hard
    requirements. Raw sources for donor-available optional predictors are also
    included because the production ACS recipient exposes their counterparts,
    so QRF availability patterns consume them. Housing transfer additionally
    requires the concrete head and tenure sources that it promotes to mandatory.
    """

    required: dict[str, set[str]] = {
        donor.schema.person_entity: {"age", "is_female"},
    }
    state_owner = _column_owner_or_none(donor, "state_fips")
    if state_owner is None:
        raise ValueError("required donor feature 'state_fips' is absent")
    required.setdefault(state_owner, set()).add("state_fips")

    target_names: set[str] = set()
    for entity, entity_families in target_families.items():
        entity_required = required.setdefault(entity, set())
        for targets in entity_families.values():
            entity_required.update(targets)
            if _FEDERAL_PENSION in targets:
                entity_required.add(_PUBLIC_PENSION)
            if _PUBLIC_PENSION in targets and _FEDERAL_PENSION in donor.person:
                entity_required.add(_FEDERAL_PENSION)
            target_names.update(targets)

    person = donor.table(donor.schema.person_entity)
    for source in (
        "employment_income_before_lsr",
        "self_employment_income_before_lsr",
    ):
        if source in person.columns:
            required[donor.schema.person_entity].add(source)
    for components in _DONOR_COMBINED_COMPONENTS.values():
        if all(component in person.columns for component in components):
            required[donor.schema.person_entity].update(components)

    person_targets = {
        target
        for targets in target_families.get(donor.schema.person_entity, {}).values()
        for target in targets
    }
    if set(_IMMIGRATION_STATUS_TARGETS).issubset(person_targets):
        evidence_triplets = (
            ("PRCITSHP", "PENATVTY", "PEINUSYR"),
            ("CIT", "POBP", "YOEP"),
        )
        active_triplets: list[tuple[str, str, str]] = []
        for triplet in evidence_triplets:
            citizenship = triplet[0]
            if citizenship not in person or not person[citizenship].notna().any():
                continue
            missing = sorted(set(triplet) - set(person.columns))
            if missing:
                raise ValueError(
                    "paired immigration targets have an incomplete donor "
                    f"evidence triplet {triplet!r}; missing={missing}."
                )
            active_triplets.append(triplet)
        if not active_triplets:
            raise ValueError(
                "paired immigration targets require a live ASEC "
                "PRCITSHP/PENATVTY/PEINUSYR or ACS CIT/POBP/YOEP donor "
                "evidence triplet."
            )
        for triplet in active_triplets:
            required[donor.schema.person_entity].update(triplet)

    housing = bool(_HOUSING_TRANSFER_TARGETS.intersection(target_names))
    head_source = next(
        (
            source
            for source in (
                "is_household_head",
                "A_EXPRRP",
                "A_LINENO",
            )
            if source in person.columns
        ),
        None,
    )
    if head_source is not None:
        required[donor.schema.person_entity].add(head_source)
    elif housing:
        raise ValueError(
            "pre_subsidy_rent target has no donor household-head feature source"
        )

    tenure_source = next(
        (
            (owner, source)
            for source in (
                "tenure_type",
                "spm_unit_tenure_type",
            )
            if (owner := _column_owner_or_none(donor, source)) is not None
        ),
        None,
    )
    if tenure_source is not None:
        owner, source = tenure_source
        required.setdefault(owner, set()).add(source)
    elif housing:
        raise ValueError(
            "pre_subsidy_rent target has no donor housing-tenure feature source"
        )

    return {
        entity: tuple(sorted(columns)) for entity, columns in sorted(required.items())
    }


def assert_acs_transfer_targets_are_input_leaves(
    targets: Iterable[str],
    *,
    engine: Any | None = None,
    require_known: bool = False,
) -> None:
    """Reject transfer targets the engine owns or, optionally, does not know.

    The formula-owned branch is the production transfer check. Keeping it in
    one helper lets the committed full-plan sweep exercise the exact same
    classifier and error path before a Modal build starts. Generic library
    callers may use non-engine fixture columns, so strict engine membership is
    opt-in for the production-plan sweep.
    """

    target_names = set(targets)
    formula_owned = sorted(resolve_formula_owned_outputs(target_names, engine=engine))
    if formula_owned:
        raise ValueError(
            "ACS transfer targets must be PolicyEngine input leaves, not "
            f"formula-owned outputs: {formula_owned}."
        )
    if not require_known:
        return

    try:
        if engine is None:
            from microcosm.frame.adapters.policyengine_us import (
                PolicyEngineUSVariableMetadataIndex,
            )

            engine = PolicyEngineUSVariableMetadataIndex()
        engine_leaves = set(engine.variables())
    except ImportError as exc:
        raise RuntimeError(
            "Strict ACS transfer leaf classification requires policyengine-us; "
            "install the microcosm-build US extra."
        ) from exc
    unknown = sorted(target_names - engine_leaves)
    if unknown:
        raise ValueError(
            "ACS transfer targets must be known PolicyEngine input leaves; "
            f"unknown or non-leaf targets: {unknown}."
        )


def _pregnancy_eligibility(table: pd.DataFrame, *, role: str) -> np.ndarray:
    """Resolve the hard female-age domain without coercing missing predictors."""

    _require_columns(
        table,
        ("age", "is_female"),
        context=f"ACS transfer pregnancy {role} domain",
    )
    try:
        age = _as_float_array(table["age"])
        female = _as_float_array(table["is_female"])
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"ACS transfer pregnancy {role} domain requires numeric age and "
            "boolean is_female."
        ) from exc
    invalid_age = ~np.isfinite(age)
    invalid_female = ~np.isfinite(female) | ~np.isin(female, [0.0, 1.0])
    if invalid_age.any() or invalid_female.any():
        raise ValueError(
            f"ACS transfer pregnancy {role} domain requires complete finite age "
            "and boolean is_female; found "
            f"invalid_age_rows={int(invalid_age.sum())}, "
            f"invalid_is_female_rows={int(invalid_female.sum())}."
        )
    low, high = _PREGNANCY_AGE_RANGE
    return (female == 1.0) & (age >= low) & (age <= high)


def _pregnancy_boolean_values(
    series: pd.Series,
    *,
    role: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return observed/true masks while refusing non-boolean physical values."""

    observed = series.notna().to_numpy(dtype=bool)
    try:
        values = _as_float_array(series)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"ACS transfer pregnancy {role} values must be physical booleans."
        ) from exc
    valid = ~observed | (values == 0.0) | (values == 1.0)
    if not valid.all():
        raise ValueError(
            f"ACS transfer pregnancy {role} values contain "
            f"{int((~valid).sum())} non-boolean row(s)."
        )
    return observed, observed & (values == 1.0)


def _pregnancy_source_groups(
    table: pd.DataFrame,
) -> tuple[np.ndarray, int, str, np.ndarray]:
    """Return stable source-person codes and one canonical representative."""

    has_clone_index = _PERSON_CLONE_INDEX_COLUMN in table
    if has_clone_index and _PERSON_SOURCE_ID_COLUMN not in table:
        raise ValueError(
            "ACS transfer pregnancy clone fanout requires person_source_id when "
            f"{_PERSON_CLONE_INDEX_COLUMN} is present."
        )
    key_column = (
        _PERSON_SOURCE_ID_COLUMN
        if _PERSON_SOURCE_ID_COLUMN in table
        else _PERSON_ID_COLUMN
    )
    _require_columns(
        table,
        (key_column,),
        context="ACS transfer pregnancy source-person identity",
    )
    keys = table[key_column]
    if keys.isna().any():
        raise ValueError(
            f"ACS transfer pregnancy source-person identity {key_column!r} has "
            f"{int(keys.isna().sum())} missing row(s)."
        )
    codes, unique_keys = pd.factorize(keys, sort=False)
    if (codes < 0).any():  # pragma: no cover - missing keys refused above
        raise AssertionError("Pregnancy source-person factorization lost a key.")
    group_count = len(unique_keys)
    representatives = np.full(group_count, -1, dtype=np.int64)
    positions = np.arange(len(table), dtype=np.int64)

    if not has_clone_index:
        _, first_positions = np.unique(codes, return_index=True)
        representatives[:] = first_positions
        return codes, group_count, key_column, representatives

    clone_numeric = pd.to_numeric(
        table[_PERSON_CLONE_INDEX_COLUMN],
        errors="coerce",
    ).to_numpy(dtype=np.float64)
    invalid_clone = (
        ~np.isfinite(clone_numeric)
        | (clone_numeric < 0.0)
        | (clone_numeric != np.floor(clone_numeric))
    )
    if invalid_clone.any():
        raise ValueError(
            "ACS transfer pregnancy clone fanout found "
            f"{int(invalid_clone.sum())} invalid clone-index row(s)."
        )
    clone_index = clone_numeric.astype(np.int64)
    duplicate_pairs = pd.DataFrame(
        {"_source": codes, "_clone": clone_index}
    ).duplicated()
    if duplicate_pairs.any():
        raise ValueError(
            "ACS transfer pregnancy clone fanout found "
            f"{int(duplicate_pairs.sum())} duplicate source-person/clone row(s)."
        )
    clone_zero = clone_index == 0
    clone_zero_counts = np.bincount(codes[clone_zero], minlength=group_count)
    bad_groups = clone_zero_counts != 1
    if bad_groups.any():
        raise ValueError(
            "ACS transfer pregnancy clone fanout requires exactly one clone-0 "
            f"representative for every source person; {int(bad_groups.sum())} "
            "source person(s) violate that contract."
        )
    representatives[codes[clone_zero]] = positions[clone_zero]
    return codes, group_count, key_column, representatives


def _prepare_pregnancy_structural_plan(
    donor: Frame,
    recipient: Frame,
    *,
    target_missing: np.ndarray,
) -> _PregnancyStructuralPlan:
    """Refuse invalid inputs and select one eligible QRF row per source person."""

    donor_table = donor.table(donor.schema.person_entity)
    donor_eligible = _pregnancy_eligibility(donor_table, role="donor")
    donor_observed, donor_true = _pregnancy_boolean_values(
        donor_table[_PREGNANCY_TARGET],
        role="donor",
    )
    donor_domain_violations = donor_observed & donor_true & ~donor_eligible
    if donor_domain_violations.any():
        raise ValueError(
            "ACS transfer pregnancy structural policy refused "
            f"{int(donor_domain_violations.sum())} preexisting donor domain "
            "violation row(s); pregnancy requires female ages 15 through 44."
        )

    table = recipient.table(recipient.schema.person_entity)
    eligibility = _pregnancy_eligibility(table, role="recipient")
    if _PREGNANCY_TARGET in table:
        observed, true_values = _pregnancy_boolean_values(
            table[_PREGNANCY_TARGET],
            role="recipient",
        )
    else:
        observed = np.zeros(len(table), dtype=bool)
        true_values = np.zeros(len(table), dtype=bool)
    recipient_domain_violations = observed & true_values & ~eligibility
    if recipient_domain_violations.any():
        raise ValueError(
            "ACS transfer pregnancy structural policy refused "
            f"{int(recipient_domain_violations.sum())} preexisting recipient "
            "domain violation row(s); pregnancy requires female ages 15 "
            "through 44."
        )

    source_codes, group_count, key_column, representatives = _pregnancy_source_groups(
        table
    )
    eligible_min = np.ones(group_count, dtype=np.int8)
    eligible_max = np.zeros(group_count, dtype=np.int8)
    np.minimum.at(eligible_min, source_codes, eligibility.astype(np.int8))
    np.maximum.at(eligible_max, source_codes, eligibility.astype(np.int8))
    inconsistent_domain_groups = eligible_min != eligible_max
    if inconsistent_domain_groups.any():
        raise ValueError(
            "ACS transfer pregnancy structural policy refused "
            f"{int(inconsistent_domain_groups.sum())} source person(s) whose "
            "clones disagree on female-age eligibility."
        )

    group_has_true = (
        np.bincount(source_codes[observed & true_values], minlength=group_count) > 0
    )
    group_has_false = (
        np.bincount(source_codes[observed & ~true_values], minlength=group_count) > 0
    )
    preexisting_disagreement = group_has_true & group_has_false
    if preexisting_disagreement.any():
        raise ValueError(
            "ACS transfer pregnancy structural policy refused "
            f"{int(preexisting_disagreement.sum())} source person(s) with "
            "preexisting clone disagreement."
        )

    missing = np.asarray(target_missing, dtype=bool)
    if missing.shape != (len(table),):
        raise ValueError("ACS pregnancy target-missing mask has the wrong row count.")
    group_observed = group_has_true | group_has_false
    group_eligible = eligibility[representatives]
    qrf_source_groups = ~group_observed & group_eligible
    qrf_missing = np.zeros(len(table), dtype=bool)
    qrf_missing[representatives[qrf_source_groups]] = True

    source_values = np.full(group_count, np.nan, dtype=np.float64)
    source_values[group_observed] = group_has_true[group_observed].astype(np.float64)
    source_values[~group_eligible] = 0.0
    group_sizes = np.bincount(source_codes, minlength=group_count)
    missing_by_group = np.bincount(
        source_codes,
        weights=missing.astype(np.int64),
        minlength=group_count,
    ).astype(np.int64)
    qrf_group_count = int(qrf_source_groups.sum())
    policy = _pregnancy_structural_policy_identity(enabled=True)
    receipt: dict[str, object] = {
        "policy_sha256": policy["sha256"],
        "source_person_key": key_column,
        "source_persons_checked": group_count,
        "physical_rows_checked": int(len(table)),
        "clone_rows_checked": int(len(table) - group_count),
        "donor_rows_checked": int(len(donor_table)),
        "qrf_draw_source_persons": qrf_group_count,
        "qrf_draw_rows": qrf_group_count,
        "qrf_fanout_rows": int(
            missing_by_group[qrf_source_groups].sum() - qrf_group_count
        ),
        "preexisting_value_fanout_rows": int(
            missing_by_group[group_observed & group_eligible].sum()
        ),
        "ineligible_rows_assigned_false": int((missing & ~eligibility).sum()),
        "donor_preexisting_domain_violation_rows": 0,
        "recipient_preexisting_domain_violation_rows": 0,
        "preexisting_clone_disagreement_source_persons": 0,
        "inconsistent_eligibility_source_persons": 0,
        "maximum_clones_per_source_person": int(group_sizes.max(initial=0)),
    }
    return _PregnancyStructuralPlan(
        qrf_missing=qrf_missing,
        source_codes=source_codes,
        source_values=source_values,
        qrf_source_groups=qrf_source_groups,
        representative_positions=representatives,
        eligibility=eligibility,
        receipt=receipt,
    )


def _fan_pregnancy_predictions(
    plan: _PregnancyStructuralPlan,
    prediction: np.ndarray | pd.api.extensions.ExtensionArray | None,
) -> np.ndarray:
    """Fan one decoded QRF result across each source person's missing clones."""

    source_values = plan.source_values.copy()
    if plan.qrf_source_groups.any():
        if prediction is None:  # pragma: no cover - caller invariant
            raise RuntimeError("Pregnancy structural plan is missing its QRF draw.")
        predicted = _as_float_array(pd.Series(prediction))
        positions = plan.representative_positions[plan.qrf_source_groups]
        values = predicted[positions]
        valid = np.isfinite(values) & ((values == 0.0) | (values == 1.0))
        if not valid.all():
            raise ValueError(
                "ACS transfer pregnancy QRF produced "
                f"{int((~valid).sum())} invalid representative result(s)."
            )
        source_values[plan.qrf_source_groups] = (values == 1.0).astype(np.float64)
    if not np.isfinite(source_values).all():  # pragma: no cover - plan invariant
        raise RuntimeError("Pregnancy structural fanout left unresolved source people.")
    return source_values[plan.source_codes] == 1.0


def _finalize_pregnancy_structural_receipt(
    table: pd.DataFrame,
    plan: _PregnancyStructuralPlan,
) -> dict[str, object]:
    """Refuse post-transfer violations and seal the successful count receipt."""

    eligibility = _pregnancy_eligibility(table, role="post-transfer")
    observed, true_values = _pregnancy_boolean_values(
        table[_PREGNANCY_TARGET],
        role="post-transfer",
    )
    incomplete = ~observed
    domain_violations = observed & true_values & ~eligibility
    group_count = len(plan.source_values)
    group_has_true = (
        np.bincount(
            plan.source_codes[observed & true_values],
            minlength=group_count,
        )
        > 0
    )
    group_has_false = (
        np.bincount(
            plan.source_codes[observed & ~true_values],
            minlength=group_count,
        )
        > 0
    )
    clone_disagreements = group_has_true & group_has_false
    if incomplete.any() or domain_violations.any() or clone_disagreements.any():
        raise ValueError(
            "ACS transfer pregnancy structural postcondition refused output: "
            f"incomplete_rows={int(incomplete.sum())}, "
            f"domain_violation_rows={int(domain_violations.sum())}, "
            "clone_disagreement_source_persons="
            f"{int(clone_disagreements.sum())}."
        )
    return {
        **dict(plan.receipt),
        "final_incomplete_rows": 0,
        "final_domain_violation_rows": 0,
        "final_clone_disagreement_source_persons": 0,
        "status": "verified",
    }


def normalize_acs_pension_donor(donor: Frame) -> Frame:
    """Supply the synthetic subset only on frames without ASEC source codes."""

    person_entity = donor.schema.person_entity
    person = donor.table(person_entity)
    if _PUBLIC_PENSION not in person or _FEDERAL_PENSION in person:
        return donor
    if any(column in person for column in ASEC_PENSION_CODE_COLUMNS):
        raise ValueError(
            f"ACS donor carries pension source codes but lacks {_FEDERAL_PENSION}. "
            "Rebuild the donor with the federal pension subset."
        )
    federal = np.where(person[_PUBLIC_PENSION].isna(), np.nan, 0.0)
    return donor.with_columns(person_entity, taxable_federal_pension_income=federal)


@fragmentation_warnings_silenced()
def transfer_acs_inputs(
    recipient: Frame,
    donor: Frame,
    *,
    target_families: TargetFamilies | None = None,
    donor_spine: str = ASEC_PUF_DONOR_SPINE,
    donor_channel: str | None = ACS_DONOR_CHANNEL_AUTO,
    seed: int = 0,
    n_estimators: int = 100,
    max_targets_per_fit: int = DEFAULT_ACS_TRANSFER_MAX_TARGETS_PER_FIT,
    target_bank: AcsTransferTargetBank | None = None,
    derive_schedule_d: bool = True,
    execution_contract: Mapping[str, object] | None = None,
    regime_evidence_targets: Iterable[tuple[str, str]] = (),
    person_predictor_extensions: Sequence[AcsPersonPredictorExtension] | None = None,
    semp_covers_partnership_income: bool = False,
) -> AcsTransferResult:
    """Impute requested missing leaves from ``donor`` onto ``recipient``.

    ``target_families`` is an ``entity -> family -> targets`` mapping. Each
    family is split into recipient optional-predictor availability patterns.
    Every pattern gets a separately seeded QRF fit on donor rows complete for
    every family target and finite for exactly the predictors that pattern
    observes. Existing non-null target cells remain unchanged.

    Families wider than ``max_targets_per_fit`` are deterministically split
    into bounded chained-QRF batches. Joint categorical codecs remain in one
    batch even when their two exported columns cross the nominal limit.

    Every availability-pattern QRF fits and draws one target at a time
    through the chain API, and frees each target's forests and sign
    classifier before fitting the next, so one target's forests are in
    memory at once. The draws equal fitting every target and then
    predicting.

    ``donor_channel="auto"`` is the safe default: it selects the
    ``puf_tax_detail`` clone role when support-role metadata exists and
    otherwise uses an unchanneled donor. Source-spine channel labels never
    determine fit eligibility. Pass ``None`` only to deliberately fit every
    donor row. The resolved role, patterns, seeds, row counts, and weight kind
    are recorded outside the returned frame.

    When ``target_bank`` is provided, raw draws and advanced RNG states are
    banked after each ordered model target, so a retry can continue without
    changing the monolithic chained-QRF result. Without one, each pattern's
    chain runs in memory, which is the default for library callers that do
    not request durable banking.

    ``regime_evidence_targets`` is an explicit ``(entity, target)`` audit
    selection. Only those targets incur donor-regime detection, fitted-result
    verification, and pattern provenance. The default is empty so an owner
    cannot accidentally broaden every transfer's runtime or receipt contract.

    ``person_predictor_extensions`` is an opt-in sequence of
    :class:`AcsPersonPredictorExtension`: an extra (or stand-in) combined
    person predictor for the families each one names. Families it does not
    name, and every call that passes none, keep the shared predictors, seeds,
    draws and execution-contract SHA-256 byte for byte; a call that uses one
    binds it into the contract. An extension is refused on a group-entity
    family, on a family outside the plan, on a feature name that clashes with
    a shared predictor or another extension, when the donor lacks a component
    and when the recipient lacks the source column.

    ``semp_covers_partnership_income`` (the ACS local lane, microcosm#1387)
    declares that the recipient's raw ``SEMP`` already includes
    own-partnership income. A ``partnership_income`` draw is then kept at zero
    on the rows :func:`semp_covered_partnership_cells` names, before the
    passive subset is reconciled to line 32. A plan that draws
    ``partnership_income`` without ``s_corp_income`` is refused, because the
    rule covers only the partnership leaf; that guard reads the plan, so a
    caller whose donor might carry the combined column in
    ``partnership_income`` with an all-zero ``s_corp_income`` must refuse
    that donor itself (the legacy builder's dense-donor gate does). A
    recipient without ``SEMP``, ``person_tax_unit_id`` or
    ``tax_unit_role_input`` is refused before any fit when
    ``partnership_income`` has cells to draw. Off by default: every other
    caller keeps its draws and execution-contract SHA-256.
    """

    _validate_frames(recipient, donor)
    _validate_fit_options(
        seed=seed,
        n_estimators=n_estimators,
        max_targets_per_fit=max_targets_per_fit,
    )
    extensions = _normalize_person_predictor_extensions(person_predictor_extensions)
    default_plan = target_families is None or (
        target_families == declared_acs_transfer_target_families()
    )
    deferred_inputs = (
        tuple(sorted(ACS_DEFERRED_GEOGRAPHY_INPUTS)) if default_plan else ()
    )
    requested = _normalize_target_families(
        target_families
        if target_families is not None
        else default_acs_transfer_target_families(donor),
        recipient=recipient,
    )
    # Narrow transfer plans can request just the public parent. Keep the
    # companion in the same family, including its local predictor extensions.
    requested_names = {name for _, _, names in requested for name in names}
    if _PUBLIC_PENSION in requested_names or _FEDERAL_PENSION in requested_names:
        donor = normalize_acs_pension_donor(donor)
    if _PUBLIC_PENSION in requested_names and _FEDERAL_PENSION not in requested_names:
        requested = [
            (
                entity,
                family,
                (*names, _FEDERAL_PENSION) if _PUBLIC_PENSION in names else names,
            )
            for entity, family, names in requested
        ]
    extension_scope = _person_predictor_extension_scope(
        requested,
        extensions,
        person_entity=recipient.schema.person_entity,
        max_targets_per_fit=max_targets_per_fit,
    )
    requested = _split_large_target_families(
        requested,
        max_targets_per_fit=max_targets_per_fit,
    )
    requested_target_keys = frozenset(
        (entity, target) for entity, _family, targets in requested for target in targets
    )
    selected_regime_evidence = _normalize_regime_evidence_targets(
        regime_evidence_targets,
        requested=requested_target_keys,
    )
    if not requested:
        return AcsTransferResult(
            frame=canonicalize_frame_string_dtypes(
                recipient,
                boundary="ACS transfer result",
            ),
            deferred_inputs=deferred_inputs,
        )

    all_targets = [
        target for _entity, _family, targets in requested for target in targets
    ]
    if (
        semp_covers_partnership_income
        and _SEMP_COVERED_PARTNERSHIP in all_targets
        and not set(_LINE_32_COMPONENTS) <= set(all_targets)
    ):
        raise ValueError(
            "The SEMP-covered partnership rule needs a plan that transfers "
            "partnership_income and s_corp_income as separate leaves; this "
            "plan transfers partnership_income without s_corp_income, so a "
            "combined partnership and S-corp column could be zeroed whole."
        )
    resolved_execution_contract = acs_transfer_execution_contract_identity(
        targets=all_targets,
        derive_schedule_d=derive_schedule_d,
        person_predictor_extensions=extensions,
        semp_covers_partnership_income=semp_covers_partnership_income,
    )
    if execution_contract is not None and dict(execution_contract) != (
        resolved_execution_contract
    ):
        raise ValueError(
            "ACS transfer runtime execution contract differs from its bound input."
        )
    assert_acs_transfer_targets_are_input_leaves(all_targets)

    active = _missing_target_families(requested, recipient=recipient)
    if semp_covers_partnership_income and any(
        entity == "person" and _SEMP_COVERED_PARTNERSHIP in targets
        for entity, _family, targets in active
    ):
        # Before any fit: partnership_income has cells to draw, so the rule
        # will need these columns, numeric SEMP and well-formed roles.
        _check_semp_covered_inputs(recipient.table(recipient.schema.person_entity))
    if selected_regime_evidence:
        requested_families = {
            (entity, family): targets for entity, family, targets in requested
        }
        active = [
            (
                entity,
                family,
                (
                    requested_families[(entity, family)]
                    if all(
                        (entity, target) in selected_regime_evidence
                        for target in requested_families[(entity, family)]
                    )
                    else active_targets
                ),
            )
            for entity, family, active_targets in active
        ]
    structural_records: tuple[AcsImputedInput, ...] = ()
    fit_donor: Frame | None = None
    resolved_channel: str | None = None
    pregnancy_plan: _PregnancyStructuralPlan | None = None
    pregnancy_request = next(
        (
            item
            for item in requested
            if item[0] == recipient.schema.person_entity
            and _PREGNANCY_TARGET in item[2]
        ),
        None,
    )
    if pregnancy_request is not None:
        _validate_donor_source(
            donor_spine=donor_spine,
            donor_channel=donor_channel,
        )
        fit_donor, resolved_channel = resolve_acs_donor_channel(
            donor,
            donor_channel,
        )
        person = recipient.table(recipient.schema.person_entity)
        pregnancy_missing = (
            person[_PREGNANCY_TARGET].isna().to_numpy(dtype=bool)
            if _PREGNANCY_TARGET in person
            else np.ones(len(person), dtype=bool)
        )
        pregnancy_plan = _prepare_pregnancy_structural_plan(
            fit_donor,
            recipient,
            target_missing=pregnancy_missing,
        )
        if not pregnancy_missing.any():
            structural_receipt = _finalize_pregnancy_structural_receipt(
                person,
                pregnancy_plan,
            )
            pregnancy_entity, pregnancy_family, pregnancy_targets = pregnancy_request
            if pregnancy_targets != (_PREGNANCY_TARGET,):  # pragma: no cover
                raise AssertionError(
                    "Pregnancy structural target was not isolated before receipt."
                )
            structural_records = (
                AcsImputedInput(
                    column=_PREGNANCY_TARGET,
                    entity=pregnancy_entity,
                    family=pregnancy_family,
                    donor_spine=donor_spine,
                    donor_channel=resolved_channel,
                    predictors=ACS_PERSON_TRANSFER_PREDICTORS,
                    seed=_family_seed(
                        seed,
                        entity=pregnancy_entity,
                        family=pregnancy_family,
                    ),
                    weight_kind="structural",
                    structural_receipt=structural_receipt,
                ),
            )

    if not active:
        if _FEDERAL_PENSION in all_targets:
            person = recipient.table(recipient.schema.person_entity)
            validate_federal_pension(
                _as_float_array(person[_PUBLIC_PENSION]),
                _as_float_array(person[_FEDERAL_PENSION]),
            )
        return AcsTransferResult(
            frame=canonicalize_frame_string_dtypes(
                recipient,
                boundary="ACS transfer result",
            ),
            imputed_inputs=structural_records,
            deferred_inputs=deferred_inputs,
            resolved_donor_channel=resolved_channel,
        )

    if fit_donor is None:
        _validate_donor_source(donor_spine=donor_spine, donor_channel=donor_channel)
        fit_donor, resolved_channel = resolve_acs_donor_channel(donor, donor_channel)
    assert fit_donor is not None
    output_tables = {
        entity: copy_for_pandas_writes(recipient.table(entity))
        for entity in recipient.entities
    }
    provenance = list(structural_records)
    fit_records: list[FitWeightRecord] = []
    imputed_masks: dict[tuple[str, str], np.ndarray] = {}
    ordered_bank_targets = [
        (entity, family, model_target)
        for entity, family, targets in requested
        for model_target in _model_target_names(targets)
    ]
    bank_target_indexes = {key: index for index, key in enumerate(ordered_bank_targets)}

    for entity, family, targets in active:
        family_regime_evidence_targets = tuple(
            target for target in targets if (entity, target) in selected_regime_evidence
        )
        family_extensions = (
            extension_scope.get(family, ())
            if entity == recipient.schema.person_entity
            else ()
        )
        recipient_table = recipient.table(entity)
        target_missing = {
            target: (
                recipient_table[target].isna().to_numpy(dtype=bool)
                if target in recipient_table.columns
                else np.ones(len(recipient_table), dtype=bool)
            )
            for target in targets
        }
        active_pregnancy_plan: _PregnancyStructuralPlan | None = None
        federal_amounts = None
        fit_target_missing = target_missing
        if _PREGNANCY_TARGET in targets:
            if targets != (_PREGNANCY_TARGET,):
                raise AssertionError(
                    "Pregnancy structural target was not isolated before QRF."
                )
            if pregnancy_plan is None:  # pragma: no cover - preflight invariant
                raise AssertionError("Pregnancy structural plan was not prepared.")
            active_pregnancy_plan = pregnancy_plan
            fit_target_missing = {
                _PREGNANCY_TARGET: active_pregnancy_plan.qrf_missing,
            }
        elif targets == (_FEDERAL_PENSION,):
            # Public was resolved in an earlier batch. Structural zeros need
            # neither a matching availability pattern nor a banked draw.
            public = _as_float_array(output_tables[entity][_PUBLIC_PENSION])
            federal_amounts = np.where(public == 0, 0.0, np.nan)
            needs_share = target_missing[_FEDERAL_PENSION] & (public > 0)
            fit_target_missing = {_FEDERAL_PENSION: needs_share}
            if not needs_share.any():
                # Still reject inconsistent observed donor pairs.
                _positive_public_donors(fit_donor.table(entity))

        fitted: _FamilyFit | None
        if not any(mask.any() for mask in fit_target_missing.values()):
            fitted = None
        elif target_bank is None:
            fitted = _fit_family_patterns(
                fit_donor,
                recipient,
                entity=entity,
                family=family,
                targets=targets,
                target_missing=fit_target_missing,
                seed=seed,
                n_estimators=n_estimators,
                regime_evidence_targets=family_regime_evidence_targets,
                extensions=family_extensions,
            )
        else:
            policies = resolved_execution_contract["structural_target_policies"]
            assert isinstance(policies, dict)
            fitted = _fit_family_patterns_banked(
                fit_donor,
                recipient,
                entity=entity,
                family=family,
                targets=targets,
                target_missing=fit_target_missing,
                seed=seed,
                n_estimators=n_estimators,
                target_bank=target_bank,
                federal_pension_policy=(
                    policies[_FEDERAL_PENSION]
                    if targets == (_FEDERAL_PENSION,)
                    else None
                ),
                target_indexes={
                    model_target: bank_target_indexes[(entity, family, model_target)]
                    for model_target in _model_target_names(targets)
                },
                total_targets=len(ordered_bank_targets),
                regime_evidence_targets=family_regime_evidence_targets,
                extensions=family_extensions,
            )
        patterns_without_regimes = (
            tuple(replace(pattern, target_regimes=()) for pattern in fitted.patterns)
            if fitted is not None and family_regime_evidence_targets
            else fitted.patterns
            if fitted is not None
            else ()
        )
        for target in targets:
            decoded = (
                _prediction_values(
                    fitted.predictions[target],
                    encoding=fitted.target_encodings[target],
                    entity=entity,
                    target=target,
                )
                if fitted is not None
                else None
            )
            predicted = (
                _fan_pregnancy_predictions(active_pregnancy_plan, decoded)
                if active_pregnancy_plan is not None
                else decoded
            )
            if federal_amounts is not None:
                # QRF interpolates a conditional quantile, with no donor ID.
                # Its share draw scales the actual public amount on this row.
                if decoded is not None:
                    np.multiply(public, decoded, out=federal_amounts, where=needs_share)
                predicted = federal_amounts
            if predicted is None:  # pragma: no cover - structural invariant
                raise AssertionError("ACS transfer target has no prediction values.")
            merged, imputed = _fill_recipient_nulls(
                output_tables[entity],
                target=target,
                predicted=predicted,
            )
            output_tables[entity][target] = merged
            imputed_masks[(entity, target)] = imputed
            missing_rows = target_missing[target]
            if not missing_rows.any():
                continue
            structural_receipt = (
                _finalize_pregnancy_structural_receipt(
                    output_tables[entity],
                    active_pregnancy_plan,
                )
                if active_pregnancy_plan is not None
                else None
            )
            provenance.append(
                AcsImputedInput(
                    column=target,
                    entity=entity,
                    family=family,
                    donor_spine=donor_spine,
                    donor_channel=resolved_channel,
                    predictors=(
                        fitted.predictors
                        if fitted is not None
                        else ACS_PERSON_TRANSFER_PREDICTORS
                    ),
                    seed=(
                        fitted.family_seed
                        if fitted is not None
                        else _family_seed(seed, entity=entity, family=family)
                    ),
                    weight_kind=(
                        fitted.weight_kind if fitted is not None else "structural"
                    ),
                    patterns=(
                        fitted.patterns
                        if fitted is not None
                        and target in family_regime_evidence_targets
                        else patterns_without_regimes
                    ),
                    imputed_recipient_rows=int(imputed.sum()),
                    unmodeled_recipient_rows=int((missing_rows & ~imputed).sum()),
                    structural_receipt=structural_receipt,
                )
            )
        if fitted is not None:
            fit_records.extend(fitted.fit_records)

    _apply_post_transfer_structure(
        output_tables,
        provenance,
        recipient=recipient,
        imputed_masks=imputed_masks,
        donor_spine=donor_spine,
        resolved_channel=resolved_channel,
        execution_contract=resolved_execution_contract,
        seed=seed,
        person_weights=_acs_person_design_weights(recipient),
    )

    if _FEDERAL_PENSION in all_targets:
        person = output_tables[recipient.schema.person_entity]
        validate_federal_pension(
            _as_float_array(person[_PUBLIC_PENSION]),
            _as_float_array(person[_FEDERAL_PENSION]),
        )
    frame = recipient.replace_tables(**output_tables)
    frame = canonicalize_frame_string_dtypes(
        frame,
        boundary="ACS transfer result",
        in_place=True,
    )
    return AcsTransferResult(
        frame=frame,
        imputed_inputs=tuple(provenance),
        fit_records=tuple(fit_records),
        deferred_inputs=deferred_inputs,
        resolved_donor_channel=resolved_channel,
    )


def _apply_post_transfer_structure(
    output_tables: dict[str, pd.DataFrame],
    provenance: list[AcsImputedInput],
    *,
    recipient: Frame,
    imputed_masks: Mapping[tuple[str, str], np.ndarray],
    donor_spine: str,
    resolved_channel: str | None,
    execution_contract: Mapping[str, object],
    seed: int,
    person_weights: np.ndarray | None = None,
) -> None:
    """Apply the deterministic post-fit steps the base's construction implies.

    Every step keys off cells THIS transfer filled, so custom test plans that
    never touch these families are unaffected:

    - Nobody under 15 keeps a drawn income amount or business flag (see
      :func:`clear_under_15_income`, microcosm#2105). This runs first. The
      steps below that touch a covered column either derive it from others the
      rule has cleared or set more cells to zero, so none can give a child
      income again.
    - The Schedule D CGD memo leg is derived from the two transferred
      capital-gain parents at the packaged share with route exclusivity.
    - The adult-care expense surface is reconciled to the statute structure
      (qualifying carriers only, at most one per tax unit).
    - The paired immigration baseline is reconciled to manifest humanitarian
      residual targets after the immutable ASEC contribution.
    - A transferred ``years_since_us_entry`` is capped at the recipient's
      ``floor(age) + 1``, so no recipient has been in the US longer than it
      has been alive (microcosm#776).
    - On the ACS local lane only, partnership_income draws that the row's or
      its tax unit's SEMP already accounts for are kept at zero (see
      :func:`keep_semp_covered_partnership_income`, microcosm#1387).
    - The passive partnership/S-corp subset is zeroed where it has no line-32
      total under it (microcosm#1239).
    - Self-employment components drawn onto rows whose self-employment total
      was not drawn alongside them are kept at zero, so the row's own measured
      total stands (see :func:`keep_measured_self_employment_totals`).
    """

    person = output_tables.get("person")
    if person is None:
        return

    post_transfer_contract = execution_contract["post_transfer_structure"]
    assert isinstance(post_transfer_contract, Mapping)

    under_15_contract = post_transfer_contract["under_15_income"]
    assert isinstance(under_15_contract, Mapping)
    if under_15_contract["enabled"] is True:
        under_15_counts = clear_under_15_income(
            person,
            imputed_masks=imputed_masks,
            person_weights=person_weights,
        )
        for index, item in enumerate(provenance):
            counts = under_15_counts.get(item.column)
            if counts is not None and item.entity == "person":
                provenance[index] = replace(item, under_15_income=counts)

    immigration_contract = post_transfer_contract["humanitarian_immigration"]
    assert isinstance(immigration_contract, Mapping)
    immigration_masks = [
        imputed_masks.get(("person", target)) for target in _IMMIGRATION_STATUS_TARGETS
    ]
    if immigration_contract["enabled"] is True and all(
        mask is not None for mask in immigration_masks
    ):
        assert immigration_masks[0] is not None
        assert immigration_masks[1] is not None
        if not np.array_equal(immigration_masks[0], immigration_masks[1]):
            raise ValueError(
                "ACS immigration transfer must impute its paired target cells "
                "on exactly the same recipient rows."
            )
        mutable_immigration = immigration_masks[0]
        if mutable_immigration.any():
            reconciled, receipt = reconcile_us_immigration_humanitarian_transfer(
                person,
                weights=np.asarray(
                    recipient.resolve_weights("person").values,
                    dtype=np.float64,
                ),
                mutable_rows=mutable_immigration,
                seed=seed,
                time_period=ACS_2024_1YR_VINTAGE,
            )
            for target in _IMMIGRATION_STATUS_TARGETS:
                person[target] = reconciled[target]
            for index, item in enumerate(provenance):
                if (
                    item.entity == "person"
                    and item.column in _IMMIGRATION_STATUS_TARGETS
                ):
                    provenance[index] = replace(item, reconciliation=receipt)

    entry_clock_contract = post_transfer_contract["immigration_clock_age_bound"]
    assert isinstance(entry_clock_contract, Mapping)
    entry_clock_mask = imputed_masks.get(("person", _ENTRY_CLOCK_TARGET))
    if (
        entry_clock_contract["enabled"] is True
        and entry_clock_mask is not None
        and entry_clock_mask.any()
    ):
        clock, counts = bound_transferred_us_entry_clock(
            person, mutable_rows=entry_clock_mask
        )
        person[_ENTRY_CLOCK_TARGET] = clock
        for index, item in enumerate(provenance):
            if item.column == _ENTRY_CLOCK_TARGET and item.entity == "person":
                provenance[index] = replace(item, reconciliation=counts)
                break

    schedule_d_contract = post_transfer_contract[
        "schedule_d_capital_gain_distributions"
    ]
    assert isinstance(schedule_d_contract, Mapping)
    cgd_parents = {_SCHEDULE_D_CGD_SOURCE, _SCHEDULE_D_CGD_EXCLUSIVE_WITH}
    cgd_candidate = np.zeros(len(person), dtype=bool)
    for parent in cgd_parents:
        cgd_candidate |= imputed_masks.get(
            ("person", parent),
            np.zeros(len(person), dtype=bool),
        )
    if (
        schedule_d_contract["enabled"] is True
        and cgd_candidate.any()
        and cgd_parents <= set(person.columns)
    ):
        source = pd.to_numeric(person[_SCHEDULE_D_CGD_SOURCE], errors="coerce")
        other_route = pd.to_numeric(
            person[_SCHEDULE_D_CGD_EXCLUSIVE_WITH],
            errors="coerce",
        )
        derivable = (
            cgd_candidate
            & np.isfinite(source.to_numpy(dtype=np.float64))
            & np.isfinite(other_route.to_numpy(dtype=np.float64))
        )
        if _SCHEDULE_D_CGD_COLUMN in person.columns:
            derived_output = person[_SCHEDULE_D_CGD_COLUMN].copy()
        else:
            derived_output = pd.Series(
                np.nan,
                index=person.index,
                name=_SCHEDULE_D_CGD_COLUMN,
            )
        fill = derivable & derived_output.isna().to_numpy(dtype=bool)
        if not fill.any():
            derivation: dict[str, object] = {}
        else:
            values, derivation = derive_acs_schedule_d_capital_gain_distributions(
                person.loc[fill],
                share=float(
                    schedule_d_contract["share_asset"][
                        "schedule_d_cgd_share_of_lt_net_gains"
                    ]
                ),
            )
            derived_output.loc[fill] = values
            person[_SCHEDULE_D_CGD_COLUMN] = derived_output
        if fill.any():
            provenance.append(
                AcsImputedInput(
                    column=_SCHEDULE_D_CGD_COLUMN,
                    entity="person",
                    family="capital_gain_details",
                    donor_spine=donor_spine,
                    donor_channel=resolved_channel,
                    predictors=(
                        _SCHEDULE_D_CGD_SOURCE,
                        _SCHEDULE_D_CGD_EXCLUSIVE_WITH,
                    ),
                    seed=0,
                    weight_kind="deterministic",
                    imputed_recipient_rows=int(fill.sum()),
                    unmodeled_recipient_rows=int(
                        (
                            cgd_candidate
                            & derived_output.isna().to_numpy(dtype=bool)
                            & ~derivable
                        ).sum()
                    ),
                    derivation="split_component_by_share",
                    reconciliation={
                        key: int(value)
                        for key, value in derivation.items()
                        if isinstance(value, int)
                    },
                )
            )

    adult_care_expense_mask = imputed_masks.get(("person", _ADULT_CARE_EXPENSE))
    if (
        adult_care_expense_mask is not None
        and adult_care_expense_mask.any()
        and _ADULT_CARE_FLAG in person.columns
    ):
        structural = {_ADULT_CARE_ROLE, _ADULT_CARE_UNIT}
        missing = sorted(structural - set(person.columns))
        if missing:
            raise ValueError(
                "Adult-care reconciliation requires the recipient structural "
                f"column(s) {missing}; refusing to ship an unreconciled "
                "expense surface."
            )
        expenses, counts = reconcile_acs_adult_care(
            person,
            mutable_rows=adult_care_expense_mask,
        )
        person[_ADULT_CARE_EXPENSE] = expenses
        for index, item in enumerate(provenance):
            if item.column == _ADULT_CARE_EXPENSE and item.entity == "person":
                provenance[index] = replace(item, reconciliation=counts)
                break

    # microcosm#1387: before the passive block, so a partnership draw this
    # step zeroes also clears the passive subset that rested on it.
    semp_contract = post_transfer_contract.get("semp_covered_partnership_income")
    semp_counts: dict[str, int] | None = None
    semp_discarded = np.zeros(len(person), dtype=bool)
    if isinstance(semp_contract, Mapping) and semp_contract["enabled"] is True:
        semp_counts, semp_discarded = _keep_semp_covered_partnership_income(
            person,
            imputed_masks=imputed_masks,
            person_weights=person_weights,
        )

    passive_contract = post_transfer_contract.get("passive_partnership_s_corp")
    passive_mask = imputed_masks.get(("person", _PASSIVE_PARTNERSHIP_S_CORP))
    if (
        isinstance(passive_contract, Mapping)
        and passive_contract["enabled"] is True
        and passive_mask is not None
        and passive_mask.any()
    ):
        passive, counts = reconcile_acs_passive_partnership_s_corp(
            person,
            mutable_rows=passive_mask,
        )
        person[_PASSIVE_PARTNERSHIP_S_CORP] = passive
        for index, item in enumerate(provenance):
            if item.column == _PASSIVE_PARTNERSHIP_S_CORP and item.entity == "person":
                provenance[index] = replace(item, reconciliation=counts)
                break

    if semp_counts is not None:
        # The passive step clears passive only where line 32 is zero. A row
        # whose partnership draw the SEMP rule discarded but whose S-corp
        # income is nonzero keeps a passive draw that was made jointly with
        # the discarded partnership value; the identity gate cannot see it,
        # so the receipt measures it (microcosm#1387).
        semp_counts.update(
            _passive_kept_on_discarded_rows(person, semp_discarded, person_weights)
        )
        for index, item in enumerate(provenance):
            if item.column == _SEMP_COVERED_PARTNERSHIP and item.entity == "person":
                provenance[index] = replace(item, reconciliation=semp_counts)
                break

    component_contract = post_transfer_contract["self_employment_components"]
    assert isinstance(component_contract, Mapping)
    if component_contract["enabled"] is True:
        component_counts = keep_measured_self_employment_totals(
            person,
            imputed_masks=imputed_masks,
        )
        for index, item in enumerate(provenance):
            counts = component_counts.get(item.column)
            if counts is not None and item.entity == "person":
                provenance[index] = replace(item, reconciliation=counts)


def clear_under_15_income(
    person: pd.DataFrame,
    *,
    imputed_masks: Mapping[tuple[str, str], np.ndarray],
    person_weights: np.ndarray | None = None,
) -> dict[str, dict[str, int]]:
    """Clear the income a transfer drew for people under 15.

    Neither the ACS nor the CPS ASEC asks anyone under
    ``ACS_INCOME_UNIVERSE_MIN_AGE`` about income. Every cell this transfer
    filled in an ``ACS_INCOME_UNIVERSE_INPUTS`` column is therefore set to zero
    below that age, a loss as well as a gain, and a flag to False. A cell the
    transfer did not fill keeps its value, and so does every other column,
    Social Security and SSI among them. The fits are done by then, so nobody
    else's draw changes. ``person`` is updated in place. A filled cell on a row
    without a finite age is refused.

    Returns a receipt for each covered column the transfer filled:

    - ``cells_cleared``: the filled cells below the age;
    - ``people_cleared``: those that held a nonzero amount or a True flag.

    An amount's receipt also has, in whole dollars, ``positive_``,
    ``negative_``, ``net_`` and ``absolute_dollars_cleared``: a loss makes the
    net smaller and the absolute sum larger. ``transfer_people_cleared`` is the
    people who held an amount in any covered column, each counted once, so
    every amount of a transfer repeats it. Don't add dollars across columns:
    some columns are parts of others.

    With ``person_weights`` the people and the dollars are also summed with
    those weights, under ``household_weighted_`` names, and
    ``household_weights_applied`` is 1. The cleared draws never reach the
    output, so the receipt is the only record of them.
    """

    filled: dict[str, np.ndarray] = {}
    for column in ACS_INCOME_UNIVERSE_INPUTS:
        mask = imputed_masks.get(("person", column))
        if mask is None or column not in person.columns:
            continue
        mask = _aligned_bool_mask(mask, person, "imputed masks")
        if mask.any():
            filled[column] = mask
    if not filled:
        return {}
    if person_weights is not None:
        person_weights = np.asarray(person_weights, dtype=np.float64)
        if person_weights.shape != (len(person),):
            raise ValueError("person_weights must be aligned to person.")
    _require_columns(
        person, (_INCOME_UNIVERSE_AGE,), context="The under-15 income rule"
    )
    age = pd.to_numeric(person[_INCOME_UNIVERSE_AGE], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    unknown = np.logical_or.reduce(list(filled.values())) & ~np.isfinite(age)
    if unknown.any():
        raise ValueError(
            f"The under-15 income rule found {int(unknown.sum())} person row(s) "
            "with drawn income and no finite age; refusing to guess whether "
            "they are under 15."
        )
    under_15 = age < ACS_INCOME_UNIVERSE_MIN_AGE

    def add(name: str, values: np.ndarray, into: dict[str, int]) -> None:
        into[name] = int(np.round(values.sum()))
        if person_weights is not None:
            into[f"household_weighted_{name}"] = int(
                np.round((values * person_weights).sum())
            )

    receipts: dict[str, dict[str, int]] = {}
    holders = np.zeros(len(person), dtype=bool)
    for column, mask in filled.items():
        cleared = mask & under_15
        values = pd.to_numeric(person[column], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        held = cleared & np.isfinite(values) & (values != 0.0)
        counts = {"cells_cleared": int(cleared.sum())}
        add("people_cleared", held.astype(np.float64), counts)
        if column not in ACS_INCOME_UNIVERSE_FLAG_INPUTS:
            holders |= held
            amounts = np.where(held, values, 0.0)
            add("positive_dollars_cleared", np.maximum(amounts, 0.0), counts)
            add("negative_dollars_cleared", np.minimum(amounts, 0.0), counts)
            for prefix in ("", "household_weighted_"):
                positive = counts.get(f"{prefix}positive_dollars_cleared")
                negative = counts.get(f"{prefix}negative_dollars_cleared")
                if positive is None or negative is None:
                    continue
                # From the rounded parts, so the four sums always agree.
                counts[f"{prefix}net_dollars_cleared"] = positive + negative
                counts[f"{prefix}absolute_dollars_cleared"] = positive - negative
        receipts[column] = counts
        if cleared.any():
            # A flag a donor holds as numbers stays one: 0 is its False.
            dtype = person[column].dtype
            is_flag = column in ACS_INCOME_UNIVERSE_FLAG_INPUTS and (
                pd.api.types.is_bool_dtype(dtype)
                or not pd.api.types.is_numeric_dtype(dtype)
            )
            person.loc[cleared, column] = False if is_flag else 0.0
    for column, counts in receipts.items():
        if column not in ACS_INCOME_UNIVERSE_FLAG_INPUTS:
            add("transfer_people_cleared", holders.astype(np.float64), counts)
        counts["household_weights_applied"] = int(person_weights is not None)
    return receipts


def _passive_kept_on_discarded_rows(
    person: pd.DataFrame,
    discarded: np.ndarray,
    person_weights: np.ndarray | None,
) -> dict[str, int]:
    """Measure passive income left on rows whose partnership draw was discarded."""

    if _PASSIVE_PARTNERSHIP_S_CORP not in person.columns:
        return {}
    passive = pd.to_numeric(
        person[_PASSIVE_PARTNERSHIP_S_CORP], errors="coerce"
    ).to_numpy(dtype=np.float64, na_value=np.nan)
    kept = discarded & np.isfinite(passive) & (passive != 0.0)
    counts = {
        "passive_kept_on_discarded_rows": int(kept.sum()),
        "passive_kept_on_discarded_rows_dollars": int(np.round(passive[kept].sum())),
    }
    if person_weights is not None:
        counts["passive_kept_on_discarded_rows_household_weighted_dollars"] = int(
            np.round((passive[kept] * person_weights[kept]).sum())
        )
    return counts


def keep_measured_self_employment_totals(
    person: pd.DataFrame,
    *,
    imputed_masks: Mapping[tuple[str, str], np.ndarray],
) -> dict[str, dict[str, int]]:
    """Zero self-employment component draws that would add to a measured total.

    A component cell this transfer filled is set to zero unless the same
    transfer also drew the row's ``self_employment_income_before_lsr``. When
    the total was not drawn, it is the row's own source value (or the
    source's structural blank), and the component it would split is already
    inside it. A recipient with no self-employment total at all has nothing
    a component could add to, so its draws stand. Cells the transfer did not
    fill are never changed, and the total itself is never changed. ``person``
    is updated in place; the return value maps each touched component to its
    receipt counts.
    """

    if _SELF_EMPLOYMENT_TOTAL not in person.columns:
        return {}
    rows = len(person)
    total_drawn = np.asarray(
        imputed_masks.get(("person", _SELF_EMPLOYMENT_TOTAL), np.zeros(rows, bool)),
        dtype=bool,
    )
    counts: dict[str, dict[str, int]] = {}
    for column in ACS_SELF_EMPLOYMENT_COMPONENT_INPUTS:
        drawn = imputed_masks.get(("person", column))
        if drawn is None or column not in person.columns:
            continue
        kept = np.asarray(drawn, dtype=bool) & ~total_drawn
        if not kept.any():
            continue
        values = pd.to_numeric(person[column], errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
        counts[column] = {
            "cells_kept_at_zero": int(kept.sum()),
            "nonzero_draws_discarded": int(
                (kept & np.isfinite(values) & (values != 0.0)).sum()
            ),
        }
        person.loc[kept, column] = 0.0
    return counts


def semp_covered_partnership_cells(person: pd.DataFrame) -> dict[str, np.ndarray]:
    """Return the person rows whose ACS SEMP already accounts for partnership income.

    ACS SEMP includes own-partnership income (2024 ACS Subject Definitions
    p. 94) but not incorporated-business profit (p. 65), so these masks cover
    ``partnership_income`` and never ``s_corp_income``. Three row sets, each
    reported separately so a build can measure it:

    - ``own_semp``: the row's raw ``SEMP`` is finite and nonzero.
    - ``tax_unit``: the row is a tax-unit HEAD or SPOUSE whose own ``SEMP`` is
      not finite and nonzero, and a HEAD or SPOUSE row of the same
      ``person_tax_unit_id`` has finite nonzero ``SEMP``. The 2024 form tells
      respondents to report jointly received income wholly under one person
      (questionnaire item 43), so a spouse's zero there is not a measurement.
    - ``blank_semp``: ``SEMP`` is blank, which places the row outside the ACS
      income universe (under 15). In a transfer :func:`clear_under_15_income`
      has already cleared a draw under 15, ``s_corp_income`` as well, so the
      cells this set zeroes there are zero already.

    The masks are disjoint. A missing ``SEMP``, ``person_tax_unit_id`` or
    ``tax_unit_role_input`` column raises ``ValueError``: none is read as zero.
    So does a role outside HEAD/SPOUSE/DEPENDENT, or a missing role on a row
    with a tax unit (:func:`acs_tax_unit_head_or_spouse`), a ``SEMP`` value
    that is not a number, and blank ``SEMP`` on every person aged 15 or over
    (:func:`_check_semp_covered_inputs`). An infinite ``SEMP`` is in none of
    the sets; the identity gate refuses it. Tax-unit rows are grouped over
    the whole frame, so pass whole tax units.
    """

    semp, head_or_spouse, _age_counts = _check_semp_covered_inputs(person)
    own = np.isfinite(semp) & (semp != 0.0)
    blank = np.isnan(semp)
    reporter = pd.Series(own & head_or_spouse, index=person.index)
    # A row without a tax unit has no spouse to extend from.
    unit_reports = (
        reporter.groupby(person[_ADULT_CARE_UNIT], sort=False)
        .transform("any")
        .astype("boolean")
        .fillna(False)
        .to_numpy(dtype=bool)
    )
    return {
        "own_semp": own,
        "tax_unit": head_or_spouse & unit_reports & ~own & ~blank,
        "blank_semp": blank,
    }


def _aligned_bool_mask(mask: object, person: pd.DataFrame, name: str) -> np.ndarray:
    if isinstance(mask, pd.Series | pd.Index) and not (
        isinstance(mask, pd.Series) and mask.index.equals(person.index)
    ):
        raise ValueError(f"{name} must be a boolean array aligned to person.")
    values = np.asarray(mask)
    if values.dtype != np.bool_ or values.shape != (len(person),):
        raise ValueError(f"{name} must be a boolean array aligned to person.")
    return values


def keep_semp_covered_partnership_income(
    person: pd.DataFrame,
    *,
    imputed_masks: Mapping[tuple[str, str], np.ndarray],
    person_weights: np.ndarray | None = None,
) -> dict[str, int] | None:
    """Zero partnership_income draws that ACS SEMP already accounts for.

    A ``partnership_income`` cell this transfer filled is set to zero on the
    rows of :func:`semp_covered_partnership_cells`, unless the same transfer
    also drew the row's ``self_employment_income_before_lsr`` (then the row's
    self-employment is a draw, not its own SEMP; the declared plan never
    draws it, because it is ACS-native). This rule leaves every other cell and
    column alone, ``s_corp_income`` included: SEMP says nothing about a
    corporation's profit. What a person under 15 may hold is
    :func:`clear_under_15_income`'s to say, and a transfer runs it first.
    ``person`` is updated in place.

    Returns the receipt, or ``None`` when the transfer drew no
    ``partnership_income`` cell. Per row set it counts the cells kept at zero
    and the nonzero draws discarded, and sums the discarded draws' positive
    and negative parts in whole dollars, unweighted and, when
    ``person_weights`` is given, weighted by them. The discarded draws never
    reach the output, so these sums are the only measure of what the rule
    removed. A draw the under-15 rule cleared first is in that rule's receipt
    and not in this one. Each sum is rounded on its own, so the per-set sums
    can differ from the total by up to a dollar per set.
    ``household_design_weights_applied`` is 1 when the weighted sums are
    present: they use the ACS household design
    weights before pooling, not the staging or calibrated weights. With an
    ``age`` column the receipt also counts SEMP cells that disagree with the
    income universe's age (:func:`acs_semp_age_counts`).
    """

    counts, _discarded = _keep_semp_covered_partnership_income(
        person, imputed_masks=imputed_masks, person_weights=person_weights
    )
    return counts


def _keep_semp_covered_partnership_income(
    person: pd.DataFrame,
    *,
    imputed_masks: Mapping[tuple[str, str], np.ndarray],
    person_weights: np.ndarray | None = None,
) -> tuple[dict[str, int] | None, np.ndarray]:
    """:func:`keep_semp_covered_partnership_income`, plus the discarded rows.

    The second value marks the rows whose nonzero draw the rule discarded.
    """

    nothing = np.zeros(len(person), dtype=bool)
    drawn = imputed_masks.get(("person", _SEMP_COVERED_PARTNERSHIP))
    if drawn is None or _SEMP_COVERED_PARTNERSHIP not in person.columns:
        return None, nothing
    drawn = _aligned_bool_mask(drawn, person, "imputed masks")
    total_drawn = _aligned_bool_mask(
        imputed_masks.get(("person", _SELF_EMPLOYMENT_TOTAL), nothing),
        person,
        "imputed masks",
    )
    if person_weights is not None:
        person_weights = np.asarray(person_weights, dtype=np.float64)
        if person_weights.shape != (len(person),):
            raise ValueError("person_weights must be aligned to person.")
    if not drawn.any():
        return None, nothing
    mutable = drawn & ~total_drawn
    cells = semp_covered_partnership_cells(person)
    semp, _non_numeric = acs_semp_values(person[_ACS_SEMP])
    values = pd.to_numeric(person[_SEMP_COVERED_PARTNERSHIP], errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    nonzero = np.isfinite(values) & (values != 0.0)
    positive = np.where(nonzero & (values > 0.0), values, 0.0)
    negative = np.where(nonzero & (values < 0.0), values, 0.0)

    def dollars(prefix: str, rows: np.ndarray, into: dict[str, int]) -> None:
        into[f"{prefix}discarded_positive_dollars"] = int(
            np.round(positive[rows].sum())
        )
        into[f"{prefix}discarded_negative_dollars"] = int(
            np.round(negative[rows].sum())
        )
        if person_weights is not None:
            into[f"{prefix}household_weighted_discarded_positive_dollars"] = int(
                np.round((positive[rows] * person_weights[rows]).sum())
            )
            into[f"{prefix}household_weighted_discarded_negative_dollars"] = int(
                np.round((negative[rows] * person_weights[rows]).sum())
            )

    covered = np.zeros(len(person), dtype=bool)
    counts: dict[str, int] = {}
    for name, rows in cells.items():
        cleared = mutable & rows
        covered |= cleared
        counts[f"{name}_cells"] = int(cleared.sum())
        counts[f"{name}_nonzero_draws_discarded"] = int((cleared & nonzero).sum())
        dollars(f"{name}_", cleared, counts)
    own = mutable & cells["own_semp"]
    counts["own_semp_positive_cells"] = int((own & (semp > 0.0)).sum())
    counts["own_semp_negative_cells"] = int((own & (semp < 0.0)).sum())
    counts["cells_kept_at_zero"] = int(covered.sum())
    counts["nonzero_draws_discarded"] = int((covered & nonzero).sum())
    dollars("", covered, counts)
    counts["household_design_weights_applied"] = int(person_weights is not None)
    age_counts = acs_semp_age_counts(person, semp)
    if age_counts is not None:
        counts.update(age_counts)
    person.loc[covered, _SEMP_COVERED_PARTNERSHIP] = 0.0
    return counts, covered & nonzero


def _model_target_names(targets: Sequence[str]) -> tuple[str, ...]:
    """Return the exact chained-QRF target order for exported leaves."""

    requested = set(targets)
    immigration_pair = set(_IMMIGRATION_STATUS_TARGETS)
    model_targets: list[str] = []
    joint_added = False
    for target in targets:
        if target in immigration_pair and immigration_pair.issubset(requested):
            if not joint_added:
                model_targets.append(_IMMIGRATION_STATUS_MODEL_TARGET)
                joint_added = True
            continue
        model_targets.append(target)
    return tuple(model_targets)


def _selected_model_target_names(
    family_targets: Sequence[str],
    selected_targets: Sequence[str],
) -> tuple[str, ...]:
    """Resolve an exported-target subset against the full family codec."""

    family = tuple(family_targets)
    family_set = set(family)
    selected = set(selected_targets)
    unknown = sorted(selected - family_set)
    if unknown:
        raise ValueError(
            f"Selected ACS regime-evidence targets are outside the family: {unknown}."
        )
    immigration_pair = set(_IMMIGRATION_STATUS_TARGETS)
    selected_model_targets = {
        (
            _IMMIGRATION_STATUS_MODEL_TARGET
            if target in immigration_pair and immigration_pair.issubset(family_set)
            else target
        )
        for target in selected
    }
    return tuple(
        target
        for target in _model_target_names(family)
        if target in selected_model_targets
    )


def _regime_evidence_model_targets(
    *,
    model_targets: Sequence[str],
    target_encodings: Mapping[str, _TargetEncoding],
    regime_evidence_targets: Sequence[str],
) -> tuple[str, ...]:
    """Project selected exported leaves onto the fitted model-target order."""

    selected = {
        target_encodings[target].model_target for target in regime_evidence_targets
    }
    return tuple(target for target in model_targets if target in selected)


def _model_target_regimes(
    model_frame: Frame,
    *,
    entity: str,
    model_targets: Sequence[str],
    zero_atol: float,
) -> tuple[tuple[str, str], ...]:
    """Detect ordered regimes on the exact encoded donor fit surface."""

    table = model_frame.table(entity)
    return tuple(
        (
            target,
            detect_regime(
                table[target].to_numpy(dtype=np.float64),
                zero_atol=zero_atol,
            ),
        )
        for target in model_targets
    )


def _verify_chain_target_regime(
    result: object,
    *,
    expected: str,
    entity: str,
    family: str,
    pattern: str,
    model_target: str,
) -> None:
    """Verify one targetwise chain result when it exposes regime evidence."""

    reported = getattr(result, "regime", None)
    if reported is None:
        # Lightweight test doubles may omit QRF diagnostics.
        return
    if reported != expected:
        raise RuntimeError(
            f"ACS transfer {entity!r}/{family!r}/{pattern!r} target "
            f"{model_target!r} reported regime {reported!r}, expected exact "
            f"donor-support regime {expected!r}."
        )


def _require_chain_api(model: object) -> None:
    """Refuse a QRF without the one-target-at-a-time chain methods."""

    if not hasattr(model, "start_chain") or not hasattr(model, "fit_draw_next"):
        raise TypeError(
            "ACS transfer requires a QRF with start_chain and fit_draw_next support."
        )


def _fit_draw_pattern_target(
    model: Any,
    model_frame: Frame,
    recipient_pattern: pd.DataFrame,
    raw_priors: pd.DataFrame,
    *,
    state: QRFChainState,
    weight_kind: str,
    model_target: str,
    expected_regime: str | None,
    entity: str,
    family: str,
    pattern: str,
) -> tuple[np.ndarray, QRFChainState]:
    """Fit and draw one availability pattern's next chained model target.

    Returns the raw draw (one value per ``recipient_pattern`` row) and the
    advanced chain state. The step result, which holds the target's forests
    and sign classifier, is dropped on return, so they are freed before the
    caller fits the next target.
    """

    result = model.fit_draw_next(
        model_frame,
        recipient_pattern,
        raw_priors,
        state=state,
        weights=weight_kind,
    )
    if result.target != model_target:
        raise AssertionError(
            f"ACS transfer chain returned {result.target!r}, expected {model_target!r}."
        )
    if result.weight_kind != weight_kind:
        raise RuntimeError(
            f"ACS transfer {entity!r}/{family!r}/{pattern!r} "
            f"resolved weight kind {result.weight_kind!r}, expected "
            f"{weight_kind!r}."
        )
    if expected_regime is not None:
        _verify_chain_target_regime(
            result,
            expected=expected_regime,
            entity=entity,
            family=family,
            pattern=pattern,
            model_target=model_target,
        )
    _validate_prediction_values(
        pd.DataFrame({model_target: result.raw_draw}, index=recipient_pattern.index),
        entity=entity,
        family=family,
        pattern=pattern,
    )
    return result.raw_draw, result.state


def _pattern_donor_mask(
    surface: _FeatureSurface,
    target_complete: np.ndarray,
    *,
    entity: str,
    family: str,
    targets: tuple[str, ...],
    observed_optional: tuple[str, ...],
) -> np.ndarray:
    predictors = (*surface.required, *observed_optional)
    donor_mask = (
        _complete_predictor_mask(surface.donor, predictors=predictors) & target_complete
    )
    if not donor_mask.any():
        if _FEDERAL_PENSION in targets:
            raise ValueError(
                "ACS federal pension share has no donor with positive public pension "
                f"for availability pattern {list(observed_optional)}."
            )
        raise ValueError(
            f"ACS transfer family {family!r} on entity {entity!r} has no "
            f"donor rows finite for availability pattern "
            f"{list(observed_optional)} and predictors {list(predictors)}."
        )
    return donor_mask


def _fit_family_patterns(
    donor: Frame,
    recipient: Frame,
    *,
    entity: str,
    family: str,
    targets: tuple[str, ...],
    target_missing: Mapping[str, np.ndarray],
    seed: int,
    n_estimators: int,
    regime_evidence_targets: tuple[str, ...],
    extensions: Sequence[AcsPersonPredictorExtension] = (),
) -> _FamilyFit:
    _validate_donor_targets(donor, entity=entity, targets=targets)
    donor_table = donor.table(entity)
    target_complete = _complete_target_mask(donor_table, targets=targets)
    if not target_complete.any():
        raise ValueError(
            f"ACS transfer family {family!r} on entity {entity!r} has no "
            f"donor rows complete for every target {list(targets)}."
        )
    target_encodings = _complete_case_target_encodings(
        donor_table,
        targets=targets,
        complete=target_complete,
    )
    model_targets = _model_target_names(targets)
    evidence_model_targets = _regime_evidence_model_targets(
        model_targets=model_targets,
        target_encodings=target_encodings,
        regime_evidence_targets=regime_evidence_targets,
    )
    surface = _transfer_feature_surface(
        donor,
        recipient,
        entity=entity,
        targets=targets,
        extensions=extensions,
    )
    overlap = sorted(set(surface.required).intersection(targets))
    if overlap:
        raise ValueError(
            f"ACS transfer family {family!r} on entity {entity!r} has target(s) "
            f"that are required predictors: {overlap}."
        )

    needs_prediction = np.logical_or.reduce(
        [np.asarray(target_missing[target], dtype=bool) for target in targets]
    )
    eligible = (
        _complete_predictor_mask(
            surface.recipient,
            predictors=surface.required,
        )
        & needs_prediction
    )
    if not eligible.any():
        raise ValueError(
            f"ACS transfer family {family!r} on entity {entity!r} has no "
            f"recipient rows with required predictors {list(surface.required)}."
        )

    n_recipient = len(surface.recipient)
    predictions = {
        target: np.full(n_recipient, np.nan, dtype=np.float64) for target in targets
    }
    pattern_records: list[AcsTransferPattern] = []
    fit_records: list[FitWeightRecord] = []
    family_seed = _family_seed(seed, entity=entity, family=family)

    for position, (observed_optional, recipient_positions) in enumerate(
        _availability_patterns(surface, eligible=eligible, family=family)
    ):
        predictors = (*surface.required, *observed_optional)
        donor_mask = _pattern_donor_mask(
            surface,
            target_complete,
            entity=entity,
            family=family,
            targets=targets,
            observed_optional=observed_optional,
        )
        donor_rows = int(donor_mask.sum())

        pattern_name = _pattern_name(position, observed_optional)
        pattern_seed = _pattern_seed(
            seed,
            entity=entity,
            family=family,
            observed_optional=observed_optional,
        )
        model_frame = _model_frame(
            donor,
            entity=entity,
            features=surface.donor,
            predictors=predictors,
            target_encodings=target_encodings,
            mask=donor_mask,
        )
        resolved_kind = model_frame.resolve_weights(entity).kind.value
        model = _qrf()(n_estimators=n_estimators, seed=pattern_seed)
        target_regimes = (
            _model_target_regimes(
                model_frame,
                entity=entity,
                model_targets=evidence_model_targets,
                zero_atol=float(getattr(model, "zero_atol", DEFAULT_ZERO_ATOL)),
            )
            if evidence_model_targets
            else ()
        )
        # One target at a time: each is fitted, drawn and freed before the
        # next is fitted, so one target's forests are in memory at once. The
        # draws equal fitting every target and then predicting (the chain API
        # keeps the fit and draw random streams apart).
        _require_chain_api(model)
        state = model.start_chain(
            model_frame,
            list(predictors),
            list(model_targets),
            weights=resolved_kind,
        )
        if state.weight_kind != resolved_kind:
            raise RuntimeError(
                f"ACS transfer {entity!r}/{family!r}/{pattern_name!r} resolved "
                f"weight kind {state.weight_kind!r}, expected the donor "
                f"Frame's {resolved_kind!r}."
            )

        recipient_pattern = _encoded_predictor_frame(
            surface.recipient.iloc[recipient_positions],
            predictors=predictors,
        )
        expected_regimes = dict(target_regimes)
        raw_draws = pd.DataFrame(index=recipient_pattern.index)
        for model_target in model_targets:
            draw, state = _fit_draw_pattern_target(
                model,
                model_frame,
                recipient_pattern,
                raw_draws,
                state=state,
                weight_kind=resolved_kind,
                model_target=model_target,
                expected_regime=expected_regimes.get(model_target),
                entity=entity,
                family=family,
                pattern=pattern_name,
            )
            raw_draws[model_target] = draw
        for target in targets:
            model_target = target_encodings[target].model_target
            predictions[target][recipient_positions] = raw_draws[model_target].to_numpy(
                dtype=np.float64
            )

        pattern_record = AcsTransferPattern(
            name=pattern_name,
            observed_optional_predictors=observed_optional,
            predictors=predictors,
            seed=pattern_seed,
            weight_kind=state.weight_kind,
            donor_rows=donor_rows,
            recipient_rows=len(recipient_positions),
            target_regimes=target_regimes,
        )
        pattern_records.append(pattern_record)
        fit_records.append(
            FitWeightRecord(
                f"acs_transfer:{entity}:{family}:{pattern_name}",
                state.weight_kind,
            )
        )

    patterns = tuple(pattern_records)
    kinds = {pattern.weight_kind for pattern in patterns}
    if len(kinds) != 1:  # pragma: no cover - every subset resolves one donor kind
        raise RuntimeError(
            f"ACS transfer family {family!r} resolved mixed weight kinds: "
            f"{sorted(kinds)}."
        )
    used_predictors = tuple(
        predictor
        for predictor in (*surface.required, *surface.optional)
        if any(predictor in pattern.predictors for pattern in patterns)
    )
    return _FamilyFit(
        predictions=predictions,
        patterns=patterns,
        fit_records=tuple(fit_records),
        predictors=used_predictors,
        weight_kind=next(iter(kinds)),
        family_seed=family_seed,
        target_encodings=target_encodings,
    )


def _fit_family_patterns_banked(
    donor: Frame,
    recipient: Frame,
    *,
    entity: str,
    family: str,
    targets: tuple[str, ...],
    target_missing: Mapping[str, np.ndarray],
    seed: int,
    n_estimators: int,
    target_bank: AcsTransferTargetBank,
    federal_pension_policy: Mapping[str, object] | None,
    target_indexes: Mapping[str, int],
    total_targets: int,
    regime_evidence_targets: tuple[str, ...],
    extensions: Sequence[AcsPersonPredictorExtension] = (),
) -> _FamilyFit:
    """Fit one family targetwise, resuming exact raw chained draws."""

    _validate_donor_targets(donor, entity=entity, targets=targets)
    donor_table = donor.table(entity)
    target_complete = _complete_target_mask(donor_table, targets=targets)
    if not target_complete.any():
        raise ValueError(
            f"ACS transfer family {family!r} on entity {entity!r} has no "
            f"donor rows complete for every target {list(targets)}."
        )
    target_encodings = _complete_case_target_encodings(
        donor_table,
        targets=targets,
        complete=target_complete,
    )
    model_targets = _model_target_names(targets)
    encoded_model_targets = tuple(
        dict.fromkeys(encoding.model_target for encoding in target_encodings.values())
    )
    if model_targets != encoded_model_targets:  # pragma: no cover - codec invariant
        raise AssertionError(
            "ACS transfer model-target ordering changed during encode."
        )
    evidence_model_targets = _regime_evidence_model_targets(
        model_targets=model_targets,
        target_encodings=target_encodings,
        regime_evidence_targets=regime_evidence_targets,
    )

    surface = _transfer_feature_surface(
        donor,
        recipient,
        entity=entity,
        targets=targets,
        extensions=extensions,
    )
    overlap = sorted(set(surface.required).intersection(targets))
    if overlap:
        raise ValueError(
            f"ACS transfer family {family!r} on entity {entity!r} has target(s) "
            f"that are required predictors: {overlap}."
        )
    needs_prediction = np.logical_or.reduce(
        [np.asarray(target_missing[target], dtype=bool) for target in targets]
    )
    eligible = (
        _complete_predictor_mask(
            surface.recipient,
            predictors=surface.required,
        )
        & needs_prediction
    )
    if not eligible.any():
        raise ValueError(
            f"ACS transfer family {family!r} on entity {entity!r} has no "
            f"recipient rows with required predictors {list(surface.required)}."
        )

    contexts: list[_BankPatternContext] = []
    states: dict[str, QRFChainState] = {}
    raw_priors: dict[str, pd.DataFrame] = {}
    pattern_records: list[AcsTransferPattern] = []
    fit_records: list[FitWeightRecord] = []
    for position, (observed_optional, recipient_positions) in enumerate(
        _availability_patterns(surface, eligible=eligible, family=family)
    ):
        predictors = (*surface.required, *observed_optional)
        donor_mask = _pattern_donor_mask(
            surface,
            target_complete,
            entity=entity,
            family=family,
            targets=targets,
            observed_optional=observed_optional,
        )
        donor_rows = int(donor_mask.sum())
        pattern_name = _pattern_name(position, observed_optional)
        pattern_seed = _pattern_seed(
            seed,
            entity=entity,
            family=family,
            observed_optional=observed_optional,
        )
        model_frame = _model_frame(
            donor,
            entity=entity,
            features=surface.donor,
            predictors=predictors,
            target_encodings=target_encodings,
            mask=donor_mask,
        )
        resolved_kind = model_frame.resolve_weights(entity).kind.value
        model = _qrf()(n_estimators=n_estimators, seed=pattern_seed)
        target_regimes = (
            _model_target_regimes(
                model_frame,
                entity=entity,
                model_targets=evidence_model_targets,
                zero_atol=float(getattr(model, "zero_atol", DEFAULT_ZERO_ATOL)),
            )
            if evidence_model_targets
            else ()
        )
        _require_chain_api(model)
        state = model.start_chain(
            model_frame,
            list(predictors),
            list(model_targets),
            weights=resolved_kind,
        )
        if state.weight_kind != resolved_kind:
            raise RuntimeError(
                f"ACS transfer {entity!r}/{family!r}/{pattern_name!r} resolved "
                f"weight kind {state.weight_kind!r}, expected the donor "
                f"Frame's {resolved_kind!r}."
            )
        pattern = AcsTransferPattern(
            name=pattern_name,
            observed_optional_predictors=observed_optional,
            predictors=predictors,
            seed=pattern_seed,
            weight_kind=state.weight_kind,
            donor_rows=donor_rows,
            recipient_rows=len(recipient_positions),
            target_regimes=target_regimes,
        )
        contexts.append(
            _BankPatternContext(
                pattern=pattern,
                recipient_positions=recipient_positions,
                donor_mask=donor_mask,
            )
        )
        states[pattern_name] = state
        raw_priors[pattern_name] = pd.DataFrame(
            index=surface.recipient.iloc[recipient_positions].index
        )
        pattern_records.append(pattern)
        fit_records.append(
            FitWeightRecord(
                f"acs_transfer:{entity}:{family}:{pattern_name}",
                state.weight_kind,
            )
        )

    n_recipient = len(surface.recipient)
    raw_by_model_target: dict[str, np.ndarray] = {}
    for model_target in model_targets:
        exported_targets = tuple(
            target
            for target in targets
            if target_encodings[target].model_target == model_target
        )
        expected_states = dict(states)
        checkpoint = target_bank.load_target(
            target_index=target_indexes[model_target],
            total_targets=total_targets,
            entity=entity,
            family=family,
            family_targets=targets,
            model_targets=model_targets,
            model_target=model_target,
            exported_targets=exported_targets,
            recipient_rows=n_recipient,
            expected_states=expected_states,
            # Only federal share draws pass a policy, so a bank written to the
            # earlier load_target signature still serves every other target.
            **(
                {}
                if federal_pension_policy is None
                else {"federal_pension_policy": federal_pension_policy}
            ),
        )
        if checkpoint is None:
            raw_draw = np.full(n_recipient, np.nan, dtype=np.float64)
            steps: list[AcsTransferBankPatternStep] = []
            for context in contexts:
                pattern = context.pattern
                state_before = states[pattern.name]
                model_frame = _model_frame(
                    donor,
                    entity=entity,
                    features=surface.donor,
                    predictors=pattern.predictors,
                    target_encodings=target_encodings,
                    mask=context.donor_mask,
                )
                recipient_pattern = _encoded_predictor_frame(
                    surface.recipient.iloc[context.recipient_positions],
                    predictors=pattern.predictors,
                )
                pattern_draw, state_after = _fit_draw_pattern_target(
                    _qrf()(n_estimators=n_estimators, seed=pattern.seed),
                    model_frame,
                    recipient_pattern,
                    raw_priors[pattern.name],
                    state=state_before,
                    weight_kind=pattern.weight_kind,
                    model_target=model_target,
                    expected_regime=dict(pattern.target_regimes).get(model_target),
                    entity=entity,
                    family=family,
                    pattern=pattern.name,
                )
                raw_draw[context.recipient_positions] = pattern_draw
                steps.append(
                    AcsTransferBankPatternStep(
                        pattern=pattern.name,
                        state_before=state_before,
                        state_after=state_after,
                    )
                )
            checkpoint = AcsTransferTargetCheckpoint(
                target_index=target_indexes[model_target],
                total_targets=total_targets,
                entity=entity,
                family=family,
                family_targets=targets,
                model_targets=model_targets,
                model_target=model_target,
                exported_targets=exported_targets,
                raw_draw=raw_draw,
                pattern_steps=tuple(steps),
                federal_pension_policy=federal_pension_policy,
            )
            target_bank.write_target(checkpoint)
        elif checkpoint.federal_pension_policy != federal_pension_policy:
            raise ValueError(
                "ACS transfer bank returned an incompatible federal pension share "
                "policy. Rebuild the federal pension checkpoint."
            )

        _validate_banked_target_checkpoint(
            checkpoint,
            target_index=target_indexes[model_target],
            total_targets=total_targets,
            entity=entity,
            family=family,
            family_targets=targets,
            model_targets=model_targets,
            model_target=model_target,
            exported_targets=exported_targets,
            recipient_rows=n_recipient,
            expected_states=expected_states,
            expected_patterns=tuple(context.pattern.name for context in contexts),
        )
        steps_by_pattern = {step.pattern: step for step in checkpoint.pattern_steps}
        raw_by_model_target[model_target] = checkpoint.raw_draw
        for context in contexts:
            pattern_name = context.pattern.name
            raw_priors[pattern_name][model_target] = checkpoint.raw_draw[
                context.recipient_positions
            ]
            states[pattern_name] = steps_by_pattern[pattern_name].state_after

    incomplete_states = [
        name for name, state in states.items() if not state.is_complete
    ]
    if incomplete_states:  # pragma: no cover - one step per declared target
        raise AssertionError(
            f"ACS transfer bank left incomplete pattern chains: {incomplete_states}."
        )
    patterns = tuple(pattern_records)
    kinds = {pattern.weight_kind for pattern in patterns}
    if len(kinds) != 1:  # pragma: no cover - every subset resolves one donor kind
        raise RuntimeError(
            f"ACS transfer family {family!r} resolved mixed weight kinds: "
            f"{sorted(kinds)}."
        )
    used_predictors = tuple(
        predictor
        for predictor in (*surface.required, *surface.optional)
        if any(predictor in pattern.predictors for pattern in patterns)
    )
    return _FamilyFit(
        predictions={
            target: raw_by_model_target[target_encodings[target].model_target]
            for target in targets
        },
        patterns=patterns,
        fit_records=tuple(fit_records),
        predictors=used_predictors,
        weight_kind=next(iter(kinds)),
        family_seed=_family_seed(seed, entity=entity, family=family),
        target_encodings=target_encodings,
    )


def _validate_banked_target_checkpoint(
    checkpoint: AcsTransferTargetCheckpoint,
    *,
    target_index: int,
    total_targets: int,
    entity: str,
    family: str,
    family_targets: tuple[str, ...],
    model_targets: tuple[str, ...],
    model_target: str,
    exported_targets: tuple[str, ...],
    recipient_rows: int,
    expected_states: Mapping[str, QRFChainState],
    expected_patterns: tuple[str, ...],
) -> None:
    observed_binding = (
        checkpoint.target_index,
        checkpoint.total_targets,
        checkpoint.entity,
        checkpoint.family,
        checkpoint.family_targets,
        checkpoint.model_targets,
        checkpoint.model_target,
        checkpoint.exported_targets,
    )
    expected_binding = (
        target_index,
        total_targets,
        entity,
        family,
        family_targets,
        model_targets,
        model_target,
        exported_targets,
    )
    if observed_binding != expected_binding:
        raise ValueError(
            f"ACS transfer bank returned the wrong target binding for "
            f"{entity}.{model_target}."
        )
    if len(checkpoint.raw_draw) != recipient_rows:
        raise ValueError(
            f"ACS transfer bank returned {len(checkpoint.raw_draw)} rows for "
            f"{entity}.{model_target}; expected {recipient_rows}."
        )
    if tuple(step.pattern for step in checkpoint.pattern_steps) != expected_patterns:
        raise ValueError(
            f"ACS transfer bank returned the wrong availability patterns for "
            f"{entity}.{model_target}."
        )
    for step in checkpoint.pattern_steps:
        state_before = expected_states[step.pattern]
        if step.state_before != state_before:
            raise ValueError(
                f"ACS transfer bank target {entity}.{model_target} does not "
                f"continue pattern {step.pattern!r}'s prior state."
            )
        if state_before.next_target != model_target:
            raise ValueError(
                f"ACS transfer bank target {entity}.{model_target} is not the "
                f"next target for pattern {step.pattern!r}."
            )
        expected_completed = (*state_before.completed_targets, model_target)
        if step.state_after.completed_targets != expected_completed:
            raise ValueError(
                f"ACS transfer bank target {entity}.{model_target} advanced "
                f"pattern {step.pattern!r} to the wrong target prefix."
            )
        if (
            step.state_after.predictors != state_before.predictors
            or step.state_after.targets != state_before.targets
            or step.state_after.entity != state_before.entity
            or step.state_after.weight_kind != state_before.weight_kind
            or step.state_after.weight_sha256 != state_before.weight_sha256
            or step.state_after.donor_index != state_before.donor_index
            or (
                state_before.recipient_index is not None
                and step.state_after.recipient_index != state_before.recipient_index
            )
        ):
            raise ValueError(
                f"ACS transfer bank target {entity}.{model_target} changed "
                f"pattern {step.pattern!r}'s bound chain identity."
            )


def _availability_patterns(
    surface: _FeatureSurface,
    *,
    eligible: np.ndarray,
    family: str,
) -> list[tuple[tuple[str, ...], np.ndarray]]:
    if len(surface.optional) > _AVAILABILITY_PATTERN_MAX_OPTIONAL_PREDICTORS:
        raise ValueError(
            f"ACS transfer family {family!r} has {len(surface.optional)} optional "
            "predictors, but availability patterns support at most "
            f"{_AVAILABILITY_PATTERN_MAX_OPTIONAL_PREDICTORS}."
        )
    codes = np.zeros(len(surface.recipient), dtype=_AVAILABILITY_PATTERN_DTYPE)
    for bit, predictor in enumerate(surface.optional):
        observed = np.isfinite(_as_float_array(surface.recipient[predictor]))
        codes |= observed.astype(_AVAILABILITY_PATTERN_DTYPE) << np.uint64(bit)

    patterns: list[tuple[tuple[str, ...], np.ndarray]] = []
    for code in np.unique(codes[eligible]):
        observed_optional = tuple(
            predictor
            for bit, predictor in enumerate(surface.optional)
            if int(code) & (1 << bit)
        )
        positions = np.flatnonzero(eligible & (codes == code))
        patterns.append((observed_optional, positions))
    return patterns


def _transfer_feature_surface(
    donor: Frame,
    recipient: Frame,
    *,
    entity: str,
    targets: Sequence[str],
    extensions: Sequence[AcsPersonPredictorExtension] = (),
) -> _FeatureSurface:
    if entity == donor.schema.person_entity:
        surface = _person_feature_surface(donor, recipient, extensions=extensions)
    elif extensions:  # pragma: no cover - the extension scope refuses groups
        raise AssertionError("ACS person predictor extensions reached a group family.")
    else:
        surface = _group_feature_surface(donor, recipient, entity=entity)

    if set(_IMMIGRATION_STATUS_TARGETS).issubset(targets):
        if entity != donor.schema.person_entity:
            raise ValueError(
                "The paired immigration targets must be transferred on person."
            )
        donor_evidence = us_immigration_evidence_features(
            donor,
            time_period=ACS_2024_1YR_VINTAGE,
        ).rename(
            columns={
                "is_us_citizen": _IMMIGRATION_CITIZENSHIP_FEATURE,
                "birth_country_code": _IMMIGRATION_ORIGIN_FEATURE,
                "arrival_year": _IMMIGRATION_ARRIVAL_FEATURE,
            }
        )
        recipient_evidence = us_immigration_evidence_features(
            recipient,
            time_period=ACS_2024_1YR_VINTAGE,
        ).rename(
            columns={
                "is_us_citizen": _IMMIGRATION_CITIZENSHIP_FEATURE,
                "birth_country_code": _IMMIGRATION_ORIGIN_FEATURE,
                "arrival_year": _IMMIGRATION_ARRIVAL_FEATURE,
            }
        )
        surface = _FeatureSurface(
            donor=pd.concat([surface.donor, donor_evidence], axis=1),
            recipient=pd.concat([surface.recipient, recipient_evidence], axis=1),
            required=(*surface.required, *_IMMIGRATION_REQUIRED_FEATURES),
            optional=surface.optional,
        )

    housing = bool(_HOUSING_TRANSFER_TARGETS.intersection(targets))
    if not housing:
        return surface
    if entity != donor.schema.person_entity:
        raise ValueError("pre_subsidy_rent must be transferred on the person entity.")
    mandatory = (_HEAD_FEATURE, _TENURE_FEATURE)
    missing = [name for name in mandatory if name not in surface.optional]
    if missing:
        raise ValueError(
            "pre_subsidy_rent transfer requires head and tenure predictors on "
            f"both donor and recipient; missing temporary feature(s): {missing}."
        )
    return _FeatureSurface(
        donor=surface.donor,
        recipient=surface.recipient,
        required=(*surface.required, *mandatory),
        optional=tuple(name for name in surface.optional if name not in mandatory),
    )


def _person_feature_surface(
    donor: Frame,
    recipient: Frame,
    *,
    extensions: Sequence[AcsPersonPredictorExtension] = (),
) -> _FeatureSurface:
    donor_required = _required_person_features(donor, role="donor")
    recipient_required = _required_person_features(recipient, role="recipient")
    donor_optional = _person_optional_features(donor, role="donor")
    recipient_optional = _person_optional_features(recipient, role="recipient")
    optional = tuple(
        name
        for name in ACS_OPTIONAL_PERSON_TRANSFER_PREDICTORS
        if name in donor_optional and name in recipient_optional
    )
    if extensions:
        donor_optional, recipient_optional, optional = _extend_person_optional(
            donor,
            recipient,
            donor_optional,
            recipient_optional,
            shared=optional,
            extensions=extensions,
        )
    return _FeatureSurface(
        donor=pd.concat(
            [donor_required, donor_optional.loc[:, list(optional)]], axis=1
        ),
        recipient=pd.concat(
            [recipient_required, recipient_optional.loc[:, list(optional)]], axis=1
        ),
        required=ACS_PERSON_TRANSFER_PREDICTORS,
        optional=optional,
    )


def _extend_person_optional(
    donor: Frame,
    recipient: Frame,
    donor_optional: pd.DataFrame,
    recipient_optional: pd.DataFrame,
    *,
    shared: tuple[str, ...],
    extensions: Sequence[AcsPersonPredictorExtension],
) -> tuple[pd.DataFrame, pd.DataFrame, tuple[str, ...]]:
    """Add one family's opt-in predictors to its shared optional surface.

    A stand-in takes the position of the shared predictor it replaces; an
    addition follows the shared predictors. An extension is explicit, so a
    donor lacking a component or a recipient lacking the source column is
    refused rather than silently dropped from the fit.
    """

    donor_optional = donor_optional.copy()
    recipient_optional = recipient_optional.copy()
    donor_person = donor.table(donor.schema.person_entity)
    for extension in extensions:
        missing = [
            component
            for component in extension.donor_components
            if component not in donor_person.columns
        ]
        if missing:
            raise ValueError(
                f"ACS person predictor extension {extension.feature!r} needs "
                f"donor component(s) {missing}, which the donor lacks."
            )
        donor_values = _complete_component_sum(
            donor,
            extension.donor_components,
            feature=extension.feature,
        )
        if donor_values is None:  # pragma: no cover - components checked above
            raise AssertionError("ACS extension donor components vanished.")
        recipient_values = _person_column(recipient, extension.recipient_source)
        if recipient_values is None:
            raise ValueError(
                f"ACS person predictor extension {extension.feature!r} needs "
                f"recipient source column {extension.recipient_source!r}, which "
                "the recipient lacks."
            )
        donor_optional[extension.feature] = donor_values.to_numpy()
        recipient_optional[extension.feature] = recipient_values.to_numpy()
    _validate_optional_numeric_frame(
        recipient_optional.loc[:, [extension.feature for extension in extensions]],
        context="ACS transfer recipient person predictor extensions",
    )
    replaced = {
        extension.replaces: extension.feature
        for extension in extensions
        if extension.replaces is not None
    }
    ordered = tuple(
        replaced.get(name, name)
        for name in ACS_OPTIONAL_PERSON_TRANSFER_PREDICTORS
        if name in replaced or name in shared
    )
    added = tuple(
        extension.feature for extension in extensions if extension.replaces is None
    )
    return donor_optional, recipient_optional, (*ordered, *added)


def _required_person_features(frame: Frame, *, role: str) -> pd.DataFrame:
    person = frame.table(frame.schema.person_entity)
    direct = ("age", "is_female")
    _require_columns(
        person,
        direct,
        context=f"ACS transfer {role} person predictors",
    )
    result = person.loc[:, list(direct)].copy()
    state = _column_broadcast_to_person(frame, "state_fips")
    if state is None:
        raise ValueError(
            f"ACS transfer {role} person predictors missing household/person "
            "column 'state_fips'."
        )
    result[_STATE_FEATURE] = state.to_numpy()
    _validate_required_numeric_frame(
        result,
        context=f"ACS transfer {role} person predictors",
    )
    return result


def _person_optional_features(frame: Frame, *, role: str) -> pd.DataFrame:
    person = frame.table(frame.schema.person_entity)
    result = pd.DataFrame(index=person.index)

    direct = {
        _EMPLOYMENT_FEATURE: "employment_income_before_lsr",
        _SELF_EMPLOYMENT_FEATURE: "self_employment_income_before_lsr",
    }
    for feature, source in direct.items():
        values = _person_column(frame, source)
        if values is not None:
            result[feature] = values.to_numpy()

    if role == "donor":
        for feature, components in _DONOR_COMBINED_COMPONENTS.items():
            values = _complete_component_sum(frame, components, feature=feature)
            if values is not None:
                result[feature] = values.to_numpy()
    else:
        for feature, source in _RECIPIENT_COMBINED_SOURCES.items():
            values = _person_column(frame, source)
            if values is not None:
                result[feature] = values.to_numpy()

    head = _person_head_feature(frame)
    if head is not None:
        result[_HEAD_FEATURE] = head.to_numpy()
    tenure = _person_tenure_feature(frame)
    if tenure is not None:
        result[_TENURE_FEATURE] = tenure.to_numpy()

    _validate_optional_numeric_frame(
        result,
        context=f"ACS transfer {role} optional person predictors",
    )
    return result


def _person_column(frame: Frame, column: str) -> pd.Series | None:
    person = frame.table(frame.schema.person_entity)
    if column not in person.columns:
        return None
    series = person[column]
    if not _is_numeric_or_bool(series):
        raise TypeError(
            f"ACS transfer optional person predictor {column!r} must be "
            f"numeric/boolean, got dtype {series.dtype}."
        )
    return pd.Series(_as_float_array(series), index=person.index, name=column)


def _complete_component_sum(
    frame: Frame,
    components: Sequence[str],
    *,
    feature: str,
) -> pd.Series | None:
    person = frame.table(frame.schema.person_entity)
    if any(component not in person.columns for component in components):
        return None
    columns = person.loc[:, list(components)]
    _validate_optional_numeric_frame(
        columns,
        context=f"ACS donor analog {feature!r} components",
    )
    # NumPy propagation is intentional: any missing component makes the
    # combined analog missing, so its row enters a pattern without this feature.
    values = (
        _encoded_predictor_frame(
            columns,
            predictors=components,
        )
        .to_numpy(copy=False)
        .sum(axis=1)
    )
    return pd.Series(values, index=person.index, name=feature)


def _person_head_feature(frame: Frame) -> pd.Series | None:
    person = frame.table(frame.schema.person_entity)
    direct = _person_column(frame, "is_household_head")
    if direct is not None:
        invalid = direct.notna() & ~direct.isin([0.0, 1.0])
        if invalid.any():
            raise ValueError("is_household_head must contain only boolean values.")
        return direct.rename(_HEAD_FEATURE)

    for source, head_codes in (
        ("A_EXPRRP", {1, 2}),
        ("A_LINENO", {1}),
    ):
        if source not in person.columns:
            continue
        raw = _numeric_source(person[source], context=f"head predictor {source}")
        values = np.where(
            np.isnan(raw),
            np.nan,
            np.isin(raw, list(head_codes)).astype(np.float64),
        )
        return pd.Series(values, index=person.index, name=_HEAD_FEATURE)
    return None


def _person_tenure_feature(frame: Frame) -> pd.Series | None:
    for source in ("tenure_type", "spm_unit_tenure_type"):
        values = _column_broadcast_to_person(frame, source)
        if values is None:
            continue
        mapped = np.full(len(values), np.nan, dtype=np.float64)
        invalid: list[object] = []
        for position, value in enumerate(values.to_numpy(dtype=object)):
            if pd.isna(value):
                continue
            if isinstance(value, bytes):
                value = value.decode()
            name = getattr(value, "name", None)
            key = str(name if name is not None else value).upper()
            if key not in _TENURE_CODES:
                invalid.append(value)
                continue
            mapped[position] = _TENURE_CODES[key]
        if invalid:
            raise ValueError(
                f"ACS transfer tenure predictor {source!r} contains unsupported "
                f"value(s): {list(map(str, invalid[:5]))}."
            )
        return pd.Series(mapped, index=frame.person.index, name=_TENURE_FEATURE)

    return None


def _column_broadcast_to_person(frame: Frame, column: str) -> pd.Series | None:
    owner = _column_owner_or_none(frame, column)
    if owner is None:
        return None
    if owner == frame.schema.person_entity:
        return frame.person[column].copy()
    return frame.broadcast(column)


def _numeric_source(series: pd.Series, *, context: str) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    invalid = series.notna() & numeric.isna()
    if invalid.any():
        raise ValueError(f"ACS transfer {context} contains non-numeric values.")
    values = numeric.to_numpy(dtype=np.float64)
    if np.isinf(values).any():
        raise ValueError(f"ACS transfer {context} contains infinity.")
    return values


def _group_feature_surface(
    donor: Frame,
    recipient: Frame,
    *,
    entity: str,
) -> _FeatureSurface:
    donor_required = _required_group_features(donor, entity=entity, role="donor")
    recipient_required = _required_group_features(
        recipient, entity=entity, role="recipient"
    )
    donor_person_optional = _person_optional_features(donor, role="donor")
    recipient_person_optional = _person_optional_features(recipient, role="recipient")
    person_optional = tuple(
        name
        for name in ACS_OPTIONAL_PERSON_TRANSFER_PREDICTORS
        if name in donor_person_optional and name in recipient_person_optional
    )
    donor_optional = _aggregate_optional_to_group(
        donor,
        entity=entity,
        person_features=donor_person_optional.loc[:, list(person_optional)],
    )
    recipient_optional = _aggregate_optional_to_group(
        recipient,
        entity=entity,
        person_features=recipient_person_optional.loc[:, list(person_optional)],
    )
    optional = tuple(_GROUP_OPTIONAL_NAMES[name] for name in person_optional)
    return _FeatureSurface(
        donor=pd.concat([donor_required, donor_optional], axis=1),
        recipient=pd.concat([recipient_required, recipient_optional], axis=1),
        required=ACS_GROUP_TRANSFER_PREDICTORS,
        optional=optional,
    )


def _required_group_features(
    frame: Frame,
    *,
    entity: str,
    role: str,
) -> pd.DataFrame:
    person = _required_person_features(frame, role=role)
    positions = _group_positions(frame, entity)
    n_groups = frame.n(entity)
    counts = np.bincount(positions, minlength=n_groups).astype(np.float64)
    age_sum = np.zeros(n_groups, dtype=np.float64)
    female_count = np.zeros(n_groups, dtype=np.float64)
    np.add.at(age_sum, positions, _as_float_array(person["age"]))
    np.add.at(female_count, positions, _as_float_array(person["is_female"]))
    person_state = _as_float_array(person[_STATE_FEATURE])
    finite_state = np.isfinite(person_state)
    finite_state_counts = np.bincount(
        positions,
        weights=finite_state.astype(np.int64),
        minlength=n_groups,
    )
    state_low = np.full(n_groups, np.inf, dtype=np.float64)
    state_high = np.full(n_groups, -np.inf, dtype=np.float64)
    np.minimum.at(state_low, positions[finite_state], person_state[finite_state])
    np.maximum.at(state_high, positions[finite_state], person_state[finite_state])
    spans_states = (finite_state_counts > 0) & (state_low != state_high)
    if spans_states.any():
        raise ValueError(
            f"ACS transfer {role} {entity!r} groups span multiple state_fips values."
        )
    state = np.full(n_groups, np.nan, dtype=np.float64)
    complete_state = (counts > 0) & (finite_state_counts == counts)
    state[complete_state] = state_low[complete_state]
    result = pd.DataFrame(
        {
            _GROUP_PERSON_COUNT: counts,
            _GROUP_AGE_SUM: age_sum,
            _GROUP_FEMALE_COUNT: female_count,
            _STATE_FEATURE: state,
        },
        index=frame.table(entity).index,
    )
    _validate_required_numeric_frame(
        result,
        context=f"ACS transfer {role} group predictors for {entity!r}",
    )
    return result


def _aggregate_optional_to_group(
    frame: Frame,
    *,
    entity: str,
    person_features: pd.DataFrame,
) -> pd.DataFrame:
    positions = _group_positions(frame, entity)
    n_groups = frame.n(entity)
    total_counts = np.bincount(positions, minlength=n_groups)
    result = pd.DataFrame(index=frame.table(entity).index)
    for person_name in person_features.columns:
        values = _as_float_array(person_features[person_name])
        finite = np.isfinite(values)
        observed_counts = np.bincount(
            positions,
            weights=finite.astype(np.int64),
            minlength=n_groups,
        )
        complete = observed_counts == total_counts
        group_name = _GROUP_OPTIONAL_NAMES[person_name]
        if person_name == _TENURE_FEATURE:
            low = np.full(n_groups, np.inf, dtype=np.float64)
            high = np.full(n_groups, -np.inf, dtype=np.float64)
            np.minimum.at(low, positions[finite], values[finite])
            np.maximum.at(high, positions[finite], values[finite])
            consistent = complete & (low == high)
            group_values = np.full(n_groups, np.nan, dtype=np.float64)
            group_values[consistent] = low[consistent]
        else:
            sums = np.zeros(n_groups, dtype=np.float64)
            # Missing rows contribute nothing to this internal accumulator, but
            # incomplete groups are reset to NaN below; no partial sum escapes.
            np.add.at(sums, positions[finite], values[finite])
            group_values = sums
            group_values[~complete] = np.nan
        result[group_name] = group_values
    _validate_optional_numeric_frame(
        result,
        context=f"ACS transfer optional group predictors for {entity!r}",
    )
    return result


def _group_positions(frame: Frame, entity: str) -> np.ndarray:
    membership = frame.person[frame.schema.membership_column(entity)].to_numpy()
    ids = frame.table(entity)[frame.schema.id_column(entity)].to_numpy()
    return np.searchsorted(ids, membership)


def _model_frame(
    donor: Frame,
    *,
    entity: str,
    features: pd.DataFrame,
    predictors: Sequence[str],
    target_encodings: Mapping[str, _TargetEncoding],
    mask: np.ndarray,
) -> Frame:
    selected = np.flatnonzero(mask)
    n = len(selected)
    resolved = donor.resolve_weights(entity)
    weights = Weights(resolved.values[selected], resolved.kind)
    model_values = pd.DataFrame(index=np.arange(n))
    encoded_features = _encoded_predictor_frame(features, predictors=predictors)
    for predictor in predictors:
        model_values[predictor] = encoded_features[predictor].iloc[selected].to_numpy()
    seen_model_targets: set[str] = set()
    for encoding in target_encodings.values():
        if encoding.model_target in seen_model_targets:
            continue
        model_values[encoding.model_target] = encoding.model_values.iloc[
            selected
        ].to_numpy()
        seen_model_targets.add(encoding.model_target)

    person_entity = donor.schema.person_entity
    if entity == person_entity:
        model_group = "model_unit"
        schema = EntitySchema(group_entities=(model_group,))
        person = model_values.copy()
        person.insert(0, "person_model_unit_id", np.arange(n, dtype=np.int64))
        person.insert(0, "person_id", np.arange(n, dtype=np.int64))
        unit = pd.DataFrame({"model_unit_id": np.arange(n, dtype=np.int64)})
        return Frame(
            {"person": person, model_group: unit},
            schema,
            {"person": weights},
        )

    schema = EntitySchema(group_entities=(entity,))
    group = model_values.copy()
    group.insert(0, f"{entity}_id", np.arange(n, dtype=np.int64))
    person = pd.DataFrame(
        {
            "person_id": np.arange(n, dtype=np.int64),
            f"person_{entity}_id": np.arange(n, dtype=np.int64),
        }
    )
    return Frame(
        {"person": person, entity: group},
        schema,
        {entity: weights},
    )


def _validate_frames(recipient: Frame, donor: Frame) -> None:
    if not isinstance(recipient, Frame):
        raise TypeError(f"recipient must be a Frame, got {type(recipient).__name__}.")
    if not isinstance(donor, Frame):
        raise TypeError(f"donor must be a Frame, got {type(donor).__name__}.")
    if recipient.schema != donor.schema:
        raise ValueError("ACS recipient and donor must use the same entity schema.")


def _validate_fit_options(
    *,
    seed: int,
    n_estimators: int,
    max_targets_per_fit: int,
) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")
    if (
        isinstance(n_estimators, bool)
        or not isinstance(n_estimators, int)
        or n_estimators <= 0
    ):
        raise ValueError(
            f"n_estimators must be a positive integer, got {n_estimators!r}."
        )
    if (
        isinstance(max_targets_per_fit, bool)
        or not isinstance(max_targets_per_fit, int)
        or max_targets_per_fit <= 0
    ):
        raise ValueError(
            "max_targets_per_fit must be a positive integer, got "
            f"{max_targets_per_fit!r}."
        )


def _normalize_regime_evidence_targets(
    targets: Iterable[tuple[str, str]],
    *,
    requested: frozenset[tuple[str, str]],
) -> frozenset[tuple[str, str]]:
    """Validate an explicit owner selection against the requested surface."""

    if isinstance(targets, (str, bytes)):
        raise TypeError(
            "regime_evidence_targets must contain (entity, target) pairs, not a string."
        )
    try:
        items = tuple(targets)
    except TypeError as exc:
        raise TypeError(
            "regime_evidence_targets must be an iterable of (entity, target) pairs."
        ) from exc
    malformed = [
        item
        for item in items
        if (
            not isinstance(item, tuple)
            or len(item) != 2
            or any(not isinstance(value, str) or not value for value in item)
        )
    ]
    if malformed:
        raise TypeError(
            "regime_evidence_targets contains malformed (entity, target) "
            f"pair(s): {malformed!r}."
        )
    selected = frozenset(items)
    unknown = sorted(selected - requested)
    if unknown:
        raise ValueError(
            "regime_evidence_targets names target(s) outside the requested "
            f"transfer surface: {unknown}."
        )
    return selected


def _normalize_target_families(
    families: TargetFamilies,
    *,
    recipient: Frame,
) -> list[tuple[str, str, tuple[str, ...]]]:
    if not isinstance(families, Mapping):
        raise TypeError("target_families must map entity names to family mappings.")
    unknown_entities = sorted(set(families) - set(recipient.entities))
    if unknown_entities:
        raise ValueError(
            f"target_families names unknown entity/entities: {unknown_entities}; "
            f"schema declares {list(recipient.entities)}."
        )

    normalized: list[tuple[str, str, tuple[str, ...]]] = []
    seen_targets: dict[str, tuple[str, str]] = {}
    for entity in recipient.entities:
        entity_families = families.get(entity, {})
        if not isinstance(entity_families, Mapping):
            raise TypeError(f"target_families[{entity!r}] must be a family mapping.")
        bad_family_names = [
            name
            for name in entity_families
            if not isinstance(name, str) or not name.strip()
        ]
        if bad_family_names:
            raise ValueError(
                f"ACS transfer family names must be non-empty strings on entity "
                f"{entity!r}; got {bad_family_names}."
            )
        for family in sorted(entity_families):
            raw_targets = entity_families[family]
            if isinstance(raw_targets, str) or not isinstance(raw_targets, Sequence):
                raise TypeError(
                    f"ACS transfer family {family!r} on entity {entity!r} must "
                    "provide a sequence of target names, not a string."
                )
            targets = tuple(raw_targets)
            bad = [
                target
                for target in targets
                if not isinstance(target, str) or not target.strip()
            ]
            if bad:
                raise ValueError(
                    f"ACS transfer family {family!r} on entity {entity!r} has "
                    f"invalid target name(s): {bad}."
                )
            duplicates = sorted(
                {target for target in targets if targets.count(target) > 1}
            )
            if duplicates:
                raise ValueError(
                    f"ACS transfer family {family!r} on entity {entity!r} has "
                    f"duplicate target(s): {duplicates}."
                )
            for target in targets:
                previous = seen_targets.get(target)
                if previous is not None:
                    raise ValueError(
                        f"ACS transfer target {target!r} is declared by both "
                        f"{previous} and {(entity, family)}; each column needs "
                        "one transfer family."
                    )
                seen_targets[target] = (entity, family)
            if targets:
                normalized.append((entity, family, targets))
    if _FEDERAL_PENSION in seen_targets and (
        seen_targets.get(_PUBLIC_PENSION) != seen_targets[_FEDERAL_PENSION]
    ):
        raise ValueError(
            f"ACS transfer requires {_FEDERAL_PENSION} and {_PUBLIC_PENSION} "
            "in the same family so public dollars are resolved before the share."
        )
    return normalized


def _person_predictor_extension_scope(
    families: Sequence[tuple[str, str, tuple[str, ...]]],
    extensions: tuple[AcsPersonPredictorExtension, ...],
    *,
    person_entity: str,
    max_targets_per_fit: int,
) -> dict[str, tuple[AcsPersonPredictorExtension, ...]]:
    """Map each fitted person family (batch) to the extensions naming it."""

    if not extensions:
        return {}
    person_families = {
        family: targets
        for entity, family, targets in families
        if entity == person_entity
    }
    group_families = {
        family: entity
        for entity, family, _targets in families
        if entity != person_entity
    }
    scoped: dict[str, list[AcsPersonPredictorExtension]] = {}
    for extension in extensions:
        for family in extension.families:
            if family not in person_families:
                if family in group_families:
                    raise ValueError(
                        f"ACS person predictor extension {extension.feature!r} "
                        f"names family {family!r} on group entity "
                        f"{group_families[family]!r}; extensions are person "
                        "predictors only."
                    )
                raise ValueError(
                    f"ACS person predictor extension {extension.feature!r} names "
                    f"family {family!r}, which is not a requested person family."
                )
            if extension.recipient_source in person_families[family]:
                raise ValueError(
                    f"ACS person predictor extension {extension.feature!r} reads "
                    f"recipient source {extension.recipient_source!r}, a target of "
                    f"family {family!r}; the source must be an observed total."
                )
            scoped.setdefault(family, []).append(extension)
    scope: dict[str, tuple[AcsPersonPredictorExtension, ...]] = {}
    for family, family_extensions in scoped.items():
        replaced = [
            extension.replaces
            for extension in family_extensions
            if extension.replaces is not None
        ]
        if len(replaced) != len(set(replaced)):
            raise ValueError(
                f"ACS transfer family {family!r} has two person predictor "
                f"extensions replacing the same shared predictor: {replaced}."
            )
        for _entity, batch, _targets in _split_large_target_families(
            [(person_entity, family, person_families[family])],
            max_targets_per_fit=max_targets_per_fit,
        ):
            scope[batch] = tuple(family_extensions)
    return scope


def _split_large_target_families(
    families: Sequence[tuple[str, str, tuple[str, ...]]],
    *,
    max_targets_per_fit: int,
) -> list[tuple[str, str, tuple[str, ...]]]:
    """Split families into bounded chained batches; isolate hard-domain draws."""

    bounded: list[tuple[str, str, tuple[str, ...]]] = []
    immigration_pair = set(_IMMIGRATION_STATUS_TARGETS)
    for entity, family, targets in families:
        atoms: list[tuple[str, ...]] = []
        pair_added = False
        for target in targets:
            if target == _FEDERAL_PENSION:
                continue
            if target in immigration_pair and immigration_pair.issubset(targets):
                if not pair_added:
                    atoms.append(_IMMIGRATION_STATUS_TARGETS)
                    pair_added = True
                continue
            atoms.append((target,))

        batches: list[tuple[str, ...]] = []
        current: list[str] = []
        for atom in atoms:
            if atom == (_PREGNANCY_TARGET,):
                if current:
                    batches.append(tuple(current))
                    current = []
                batches.append(atom)
                continue
            if current and len(current) + len(atom) > max_targets_per_fit:
                batches.append(tuple(current))
                current = []
            current.extend(atom)
        if current:
            batches.append(tuple(current))

        width = len(str(len(batches)))
        for position, batch in enumerate(batches, start=1):
            name = (
                family if len(batches) == 1 else f"{family}__batch_{position:0{width}d}"
            )
            bounded.append((entity, name, batch))
        if _FEDERAL_PENSION in targets:
            # Fit the share separately, after all previous batches. Keep their
            # complete cases, chain predictors, batch names and seeds identical.
            name = f"{family}__batch_{len(batches) + 1}" if batches else family
            bounded.append((entity, name, (_FEDERAL_PENSION,)))
    seen: set[tuple[str, str]] = set()
    for entity, name, _ in bounded:
        if (entity, name) in seen:
            raise ValueError(
                f"Duplicate ACS transfer batch name {name!r} on entity {entity!r}."
            )
        seen.add((entity, name))
    return bounded


def _missing_target_families(
    families: Sequence[tuple[str, str, tuple[str, ...]]],
    *,
    recipient: Frame,
) -> list[tuple[str, str, tuple[str, ...]]]:
    active: list[tuple[str, str, tuple[str, ...]]] = []
    for entity, family, targets in families:
        incomplete: list[str] = []
        table = recipient.table(entity)
        for target in targets:
            if target in table.columns:
                if table[target].isna().any():
                    incomplete.append(target)
                continue
            owner = _column_owner_or_none(recipient, target)
            if owner is not None:
                raise ValueError(
                    f"ACS transfer target {target!r} was requested on entity "
                    f"{entity!r}, but the recipient already carries it on "
                    f"entity {owner!r}."
                )
            incomplete.append(target)

        # A joint codec needs both columns to learn only observed donor pairs.
        # The complete companion is fitted but its recipient values are not
        # written because target-level null masks remain authoritative.
        immigration_pair = set(_IMMIGRATION_STATUS_TARGETS)
        if immigration_pair.issubset(targets) and immigration_pair.intersection(
            incomplete
        ):
            incomplete = [
                target
                for target in targets
                if target in immigration_pair or target in incomplete
            ]
        if incomplete:
            active.append((entity, family, tuple(incomplete)))
    return active


def _column_owner_or_none(frame: Frame, column: str) -> str | None:
    try:
        return frame.column_entity(column)
    except ValueError:
        return None


def _validate_donor_source(
    *,
    donor_spine: str,
    donor_channel: str | None,
) -> None:
    if not isinstance(donor_spine, str) or not donor_spine.strip():
        raise ValueError("donor_spine must be a non-empty string.")
    if donor_channel is not None and (
        not isinstance(donor_channel, str) or not donor_channel.strip()
    ):
        raise ValueError(
            "donor_channel must be 'auto', None, or a non-empty channel string."
        )


def resolve_acs_donor_channel(
    donor: Frame,
    channel: str | None,
) -> tuple[Frame, str | None]:
    """Resolve the requested transfer role without reading source-spine identity.

    ``donor_channel`` is the legacy public API name. Its non-``None`` values
    identify operator roles derived by :func:`support_role_series`; on an
    assembled pool those roles come from clone indices while receipt-declared
    source channels (for example ``"acs"`` and ``"asec"``) remain untouched.
    """

    if channel is None:
        return donor, None

    # Donor-role selection is person-grain: Frame.select() propagates the
    # person mask to group tables through structural IDs. Other-entity
    # metadata is checked only to distinguish an untagged legacy donor from
    # malformed partial metadata with no person role. Current assembled pools
    # receive their cross-grain provenance validation at the clone boundary.
    metadata_entities = {
        entity
        for entity in donor.entities
        if has_support_role_metadata(donor.table(entity), entity=entity)
    }
    person_entity = donor.schema.person_entity
    if not metadata_entities:
        if channel == ACS_DONOR_CHANNEL_AUTO:
            return donor, None
        raise ValueError(
            f"donor_channel={channel!r} requested a support role, but the donor "
            "carries no support-role metadata."
        )
    if person_entity not in metadata_entities:
        raise ValueError(
            "Donor-role resolution found partial support metadata but the "
            f"{person_entity!r} table has no support-role metadata."
        )

    role = (
        PUF_TAX_DETAIL_SUPPORT_CHANNEL if channel == ACS_DONOR_CHANNEL_AUTO else channel
    )
    roles = support_role_series(donor.table(person_entity), entity=person_entity)
    return _select_donor_role(donor, roles=roles, role=role), role


def _select_donor_role(
    donor: Frame,
    *,
    roles: pd.Series,
    role: str,
) -> Frame:
    mask = roles.eq(role)
    if not mask.any():
        available = sorted(map(str, roles.dropna().unique()))
        raise ValueError(
            f"donor support role {role!r} has no person rows; available roles: "
            f"{available}. Pass None only for a deliberate whole-donor fit."
        )
    if mask.all():
        return donor
    return donor.select(mask)


def _require_columns(
    table: pd.DataFrame,
    columns: Sequence[str],
    *,
    context: str,
) -> None:
    missing = [column for column in columns if column not in table.columns]
    if missing:
        raise ValueError(f"{context} missing column(s): {missing}.")


def _validate_required_numeric_frame(frame: pd.DataFrame, *, context: str) -> None:
    """Validate required predictor columns without rejecting peer-row nulls."""

    _validate_optional_numeric_frame(frame, context=context)


def _validate_optional_numeric_frame(frame: pd.DataFrame, *, context: str) -> None:
    _validate_numeric_kinds(frame, context=context)
    infinite = [
        column
        for column in frame.columns
        if np.isinf(_as_float_array(frame[column])).any()
    ]
    if infinite:
        raise ValueError(f"{context} contains infinite values: {infinite}.")


def _validate_numeric_kinds(frame: pd.DataFrame, *, context: str) -> None:
    non_numeric = [
        column for column in frame.columns if not _is_numeric_or_bool(frame[column])
    ]
    if non_numeric:
        raise TypeError(f"{context} must be numeric/boolean: {non_numeric}.")


def _validate_donor_targets(
    donor: Frame,
    *,
    entity: str,
    targets: Sequence[str],
) -> None:
    table = donor.table(entity)
    missing = [target for target in targets if target not in table.columns]
    if missing:
        wrong_entity = {
            target: owner
            for target in missing
            if (owner := _column_owner_or_none(donor, target)) is not None
        }
        if wrong_entity:
            raise ValueError(
                f"ACS transfer donor target(s) requested on entity {entity!r} "
                f"live on other entities: {wrong_entity}."
            )
        raise ValueError(
            f"ACS transfer donor entity {entity!r} is missing target(s): {missing}."
        )
    metadata_by_target = {
        target: _engine_variable_metadata(target) for target in targets
    }
    unsupported = [
        target
        for target in targets
        if not _is_supported_target(table[target])
        # Known booleans with observed object values reach the encoder, which
        # owns the semantic-boolean check and its value-type diagnostics.
        and not (
            (metadata := metadata_by_target[target]) is not None
            and metadata.dtype == "bool"
            and pd.api.types.is_object_dtype(table[target].dtype)
            and table[target].notna().any()
        )
    ]
    if unsupported:
        raise TypeError(
            f"ACS transfer donor targets on entity {entity!r} must be numeric, "
            f"boolean, or categorical string/enum values: {unsupported}."
        )
    wrong_engine_entity = {
        target: metadata.entity
        for target in targets
        if (metadata := metadata_by_target[target]) is not None
        and metadata.entity != entity
    }
    if wrong_engine_entity:
        raise ValueError(
            f"ACS transfer targets requested on entity {entity!r} disagree with "
            f"PolicyEngine-US ownership: {wrong_engine_entity}."
        )


def _positive_public_donors(table: pd.DataFrame) -> np.ndarray:
    """Ignore wholly absent pairs and reject partial or inconsistent observations."""

    _require_columns(
        table, (_PUBLIC_PENSION, _FEDERAL_PENSION), context="ACS pension donor"
    )
    public = _as_float_array(table[_PUBLIC_PENSION])
    federal = _as_float_array(table[_FEDERAL_PENSION])
    try:
        validate_federal_pension(public, federal, allow_absent_pairs=True)
    except ValueError as error:
        raise ValueError(
            f"{error} Rows are positions among the donor rows of the selected "
            "support role."
        ) from error
    return public > 0


def _complete_target_mask(
    table: pd.DataFrame,
    *,
    targets: Sequence[str],
) -> np.ndarray:
    """Rows observed and finite for every target in one chained fit."""

    if _FEDERAL_PENSION in targets:
        complete = _positive_public_donors(table)
        if not complete.any():
            raise ValueError(
                "ACS federal pension share has no donor with positive public pension."
            )
    else:
        complete = np.ones(len(table), dtype=bool)
    for target in targets:
        values = table[target]
        observed = values.notna().to_numpy(dtype=bool, copy=True)
        if _is_numeric_or_bool(values):
            observed &= np.isfinite(_as_float_array(values))
        complete &= observed
    return complete


def _complete_predictor_mask(
    table: pd.DataFrame,
    *,
    predictors: Sequence[str],
) -> np.ndarray:
    """Rows whose encoded predictor values are all finite.

    ACS transfer owns stricter missing-value semantics than the underlying QRF:
    this mask selects rows complete for required predictors and for the optional
    predictors in each recipient availability pattern. Encoding maps missing
    values to ``NaN``; it never maps a nullable boolean's missing cells to
    ``False``.
    """

    encoded = _encoded_predictor_frame(table, predictors=predictors)
    return np.isfinite(encoded.to_numpy(copy=False)).all(axis=1)


def _is_supported_target(series: pd.Series) -> bool:
    if _is_numeric_or_bool(series):
        return True
    if isinstance(series.dtype, pd.CategoricalDtype):
        return True
    inferred = pd.api.types.infer_dtype(series, skipna=True)
    return inferred in {
        "bytes",
        "categorical",
        "mixed",
        "string",
        "unicode",
    } and all(_is_hashable(value) for value in series.dropna())


def _is_hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _target_encodings(
    table: pd.DataFrame,
    *,
    targets: Sequence[str],
) -> dict[str, _TargetEncoding]:
    """Encode requested targets, preserving registered joint support."""

    requested = set(targets)
    immigration = requested.intersection(_IMMIGRATION_STATUS_TARGETS)
    if immigration and immigration != set(_IMMIGRATION_STATUS_TARGETS):
        missing = sorted(set(_IMMIGRATION_STATUS_TARGETS) - immigration)
        raise ValueError(
            "ACS transfer must impute ssn_card_type and immigration_status_str "
            f"jointly; missing paired target(s): {missing}."
        )

    result: dict[str, _TargetEncoding] = {}
    if immigration:
        pairs = list(
            _baseline_immigration_pair(ssn, status)
            for ssn, status in zip(
                table[_IMMIGRATION_STATUS_TARGETS[0]].to_numpy(dtype=object),
                table[_IMMIGRATION_STATUS_TARGETS[1]].to_numpy(dtype=object),
                strict=True,
            )
        )
        categories = tuple(
            sorted(
                set(pairs),
                key=lambda pair: tuple(
                    (
                        type(value).__module__,
                        type(value).__qualname__,
                        repr(value),
                    )
                    for value in pair
                ),
            )
        )
        lookup = {pair: position for position, pair in enumerate(categories)}
        codes = np.fromiter(
            (lookup[pair] for pair in pairs),
            dtype=np.float64,
            count=len(pairs),
        )
        model_values = pd.Series(
            codes,
            index=table.index,
            name=_IMMIGRATION_STATUS_MODEL_TARGET,
        )
        for position, target in enumerate(_IMMIGRATION_STATUS_TARGETS):
            result[target] = _TargetEncoding(
                model_values=model_values,
                kind="joint_categorical",
                support=np.arange(len(categories), dtype=np.float64),
                categories=categories,
                model_target=_IMMIGRATION_STATUS_MODEL_TARGET,
                category_position=position,
            )

    for target in targets:
        if target in result:
            continue
        values = table[target]
        if target == _FEDERAL_PENSION:
            values = values / table[_PUBLIC_PENSION]
        result[target] = _target_encoding(values, target=target)
    return result


def _baseline_immigration_pair(ssn: object, status: object) -> tuple[object, object]:
    """Remove evidence-constrained labels from the unconstrained codec."""

    if status not in _CONSTRAINED_IMMIGRATION_STATUSES:
        return ssn, status
    if ssn == "CITIZEN":
        return "CITIZEN", "CITIZEN"
    if ssn == "NONE":
        return "NONE", "UNDOCUMENTED"
    return ssn, "LEGAL_PERMANENT_RESIDENT"


def _complete_case_target_encodings(
    table: pd.DataFrame,
    *,
    targets: Sequence[str],
    complete: np.ndarray,
) -> dict[str, _TargetEncoding]:
    """Learn target support on complete cases, then restore donor alignment."""

    complete_table = table.iloc[np.flatnonzero(complete)]
    encodings = _target_encodings(complete_table, targets=targets)
    result: dict[str, _TargetEncoding] = {}
    positions = np.flatnonzero(complete)
    for target, encoding in encodings.items():
        aligned = pd.Series(
            np.nan,
            index=table.index,
            name=encoding.model_values.name,
        )
        aligned.iloc[positions] = encoding.model_values.to_numpy(dtype=np.float64)
        result[target] = replace(encoding, model_values=aligned)
    return result


def _target_encoding(series: pd.Series, *, target: str) -> _TargetEncoding:
    """Encode one scalar donor target for QRF without changing its support."""

    metadata = _engine_variable_metadata(target)
    target_dtype = metadata.dtype if metadata is not None else None
    semantic_boolean = _is_semantic_boolean(series)

    if (
        target_dtype == "bool"
        and pd.api.types.is_object_dtype(series.dtype)
        and not semantic_boolean
    ):
        offending_types = sorted(
            {
                f"{type(value).__module__}.{type(value).__qualname__}"
                for value in series.dropna()
                if not isinstance(value, (bool, np.bool_))
            }
        )
        if not offending_types:
            offending_types = ["<no observed values>"]
        raise TypeError(
            f"ACS transfer boolean target {target!r} is object-backed but "
            "contains non-boolean donor values; offending value types: "
            f"{offending_types}."
        )

    if target_dtype == "bool" and not (_is_numeric_or_bool(series) or semantic_boolean):
        raise TypeError(
            f"ACS transfer boolean target {target!r} must be boolean or use "
            "the supported physical numeric 0/1 primary-QRF/HDF representation; got "
            f"dtype {series.dtype!s}."
        )

    if target_dtype == "bool" or semantic_boolean:
        # Retiring primary-PUF and HDF artifacts can carry boolean targets in
        # the audited physical numeric 0/1 representation. Keep that legacy
        # compatibility explicit; the canonical stacked late path now
        # materializes booleans physically and validates every callback output.
        # Object-backed 0/1 values remain rejected rather than being coerced
        # through metadata.
        values = pd.Series(
            _as_float_array(series),
            index=series.index,
            name=target,
        )
        support = np.unique(values.to_numpy(dtype=np.float64))
        if not np.isin(support, [0.0, 1.0]).all():
            raise ValueError(
                f"ACS transfer boolean target {target!r} has donor support "
                f"outside {{0, 1}}: {support.tolist()}."
            )
        return _TargetEncoding(
            model_values=values,
            kind="boolean",
            support=support,
            model_target=target,
        )

    if pd.api.types.is_numeric_dtype(series.dtype):
        values = pd.Series(
            _as_float_array(series),
            index=series.index,
            name=target,
        )
        if target_dtype == "int" or target in _DISCRETE_NUMERIC_TARGETS:
            raw = values.to_numpy(dtype=np.float64)
            if not np.equal(raw, np.rint(raw)).all():
                raise ValueError(
                    f"ACS transfer integer target {target!r} contains "
                    "non-integral donor values."
                )
            return _TargetEncoding(
                model_values=values,
                kind="discrete_numeric",
                support=np.unique(raw),
                model_target=target,
            )
        return _TargetEncoding(
            model_values=values,
            kind="continuous",
            model_target=target,
        )

    raise TypeError(
        f"ACS transfer categorical target {target!r} has no registered joint "
        "support codec."
    )


@lru_cache(maxsize=1)
def _policyengine_us_adapter() -> Any | None:
    try:
        adapter = import_module(
            "microcosm.frame.adapters.policyengine_us"
        ).PolicyEngineUSVariableMetadataIndex()
        # Force the optional source index to load once so an absent extra uses
        # the documented dtype fallback rather than failing mid-family.
        adapter.variables()
    except ImportError:
        return None
    return adapter


def _engine_variable_metadata(target: str) -> Any | None:
    adapter = _policyengine_us_adapter()
    if adapter is None:
        return None
    try:
        return adapter.variable_metadata(target)
    except ValueError:
        return None


def _is_numeric_or_bool(series: pd.Series) -> bool:
    """Recognize physical numeric dtypes and semantic boolean columns."""

    return bool(
        _is_semantic_boolean(series)
        or (
            pd.api.types.is_numeric_dtype(series.dtype)
            and not pd.api.types.is_complex_dtype(series.dtype)
        )
    )


def _is_semantic_boolean(series: pd.Series) -> bool:
    """Recognize nullable object columns whose observed values are booleans."""

    if pd.api.types.is_bool_dtype(series.dtype):
        return True
    return bool(
        pd.api.types.is_object_dtype(series.dtype)
        and pd.api.types.infer_dtype(series, skipna=True) == "boolean"
    )


def _as_float_array(series: pd.Series) -> np.ndarray:
    return series.to_numpy(dtype=np.float64, na_value=np.nan)


def _encoded_predictor_frame(
    table: pd.DataFrame,
    *,
    predictors: Sequence[str],
) -> pd.DataFrame:
    """Encode validated numeric/semantic-boolean predictors as float64."""

    return pd.DataFrame(
        {predictor: _as_float_array(table[predictor]) for predictor in predictors},
        index=table.index,
    )


def _family_seed(seed: int, *, entity: str, family: str) -> int:
    payload = f"{seed}\0{entity}\0{family}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _pattern_seed(
    seed: int,
    *,
    entity: str,
    family: str,
    observed_optional: Sequence[str],
) -> int:
    pattern = "\0".join(observed_optional)
    payload = f"{seed}\0{entity}\0{family}\0{pattern}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")


def _pattern_name(position: int, observed_optional: Sequence[str]) -> str:
    payload = "\0".join(observed_optional).encode()
    digest = hashlib.sha256(payload).hexdigest()[:8]
    return f"pattern_{position:02d}_{digest}"


def _qrf() -> Any:
    global QRF
    if QRF is None:
        QRF = import_module("microcosm.fit").QRF
    return QRF


def _validate_prediction_values(
    predictions: pd.DataFrame,
    *,
    entity: str,
    family: str,
    pattern: str,
) -> None:
    non_finite = [
        column
        for column in predictions.columns
        if not np.isfinite(_as_float_array(predictions[column])).all()
    ]
    if non_finite:
        raise ValueError(
            f"ACS transfer predictions for {entity!r}/{family!r}/{pattern!r} "
            f"contain non-finite values: {non_finite}."
        )


def _prediction_values(
    prediction: np.ndarray,
    *,
    encoding: _TargetEncoding,
    entity: str,
    target: str,
) -> np.ndarray | pd.arrays.BooleanArray:
    values = np.asarray(prediction, dtype=np.float64)
    if encoding.support is not None:
        finite = np.isfinite(values)
        values = values.copy()
        values[finite] = _snap_to_support(values[finite], encoding.support)

    if encoding.kind == "continuous":
        return values
    if encoding.kind == "discrete_numeric":
        finite = np.isfinite(values)
        if finite.all():
            return values.astype(np.int64)
        result = pd.array([pd.NA] * len(values), dtype="Int64")
        result[finite] = values[finite].astype(np.int64)
        return result

    if encoding.kind == "joint_categorical":
        result = np.full(len(values), np.nan, dtype=object)
        finite = np.isfinite(values)
        codes = values[finite].astype(np.int64)
        if ((codes < 0) | (codes >= len(encoding.categories))).any():
            raise ValueError(
                f"ACS transfer categorical target {target!r} on entity "
                f"{entity!r} produced codes outside donor support."
            )
        if encoding.category_position is None:  # pragma: no cover - codec invariant
            raise RuntimeError("Joint categorical encoding lacks a component index.")
        decoded = np.asarray(
            [encoding.categories[code][encoding.category_position] for code in codes],
            dtype=object,
        )
        result[finite] = decoded
        return result

    finite = np.isfinite(values)
    valid = np.isclose(values[finite], 0.0) | np.isclose(values[finite], 1.0)
    if not valid.all():
        raise ValueError(
            f"ACS transfer boolean target {target!r} on entity {entity!r} "
            "produced values outside boolean support."
        )
    if finite.all():
        return np.isclose(values, 1.0)
    result = pd.array([pd.NA] * len(values), dtype="boolean")
    result[finite] = np.isclose(values[finite], 1.0)
    return result


def _fill_recipient_nulls(
    table: pd.DataFrame,
    *,
    target: str,
    predicted: np.ndarray | pd.api.extensions.ExtensionArray,
) -> tuple[pd.Series, np.ndarray]:
    """Merge predictions into null cells without changing observed values."""

    prediction = pd.Series(predicted, index=table.index, name=target)
    predicted_observed = prediction.notna().to_numpy(dtype=bool)
    if target not in table.columns:
        return prediction, predicted_observed

    result = table[target].copy()
    imputed = result.isna().to_numpy(dtype=bool) & predicted_observed
    if not imputed.any():
        return result, imputed

    if isinstance(result.dtype, pd.CategoricalDtype):
        additions = [
            value
            for value in pd.unique(prediction.iloc[np.flatnonzero(imputed)])
            if value not in result.cat.categories
        ]
        if additions:
            result = result.cat.add_categories(additions)

    positions = np.flatnonzero(imputed)
    result.iloc[positions] = prediction.iloc[positions].to_numpy()
    return result, imputed


def _snap_to_support(values: np.ndarray, support: np.ndarray) -> np.ndarray:
    """Map values to nearest sorted donor support in O(n log k) memory."""

    observed = np.unique(np.asarray(support, dtype=np.float64))
    if len(observed) == 0:
        raise ValueError("ACS transfer discrete donor support is empty.")
    positions = np.searchsorted(observed, values, side="left")
    upper_positions = np.minimum(positions, len(observed) - 1)
    lower_positions = np.maximum(positions - 1, 0)
    lower = observed[lower_positions]
    upper = observed[upper_positions]
    choose_upper = np.abs(upper - values) < np.abs(values - lower)
    return np.where(choose_upper, upper, lower)

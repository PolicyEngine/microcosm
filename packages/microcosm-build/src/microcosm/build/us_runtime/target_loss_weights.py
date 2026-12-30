"""Calibration target-loss weights for US releases, in one implementation.

A US calibration minimizes the weighted mean of each target's capped, scaled
miss. This module computes those weights. The national fiscal release
(``tools/build_us_fiscal_refresh_release.py``) and the ACS local-area release
(``tools/build_us_acs_local_release.py``) both call :func:`target_loss_weights`.
They differ only in the *row mapping*, which tells the formula what each
target is.

Scored-only JCT and SOI comparisons have zero weight. The formula below applies
to the training rows (:data:`US_FISCAL_TARGET_LOSS_WEIGHTING`).

1. **Value basis.** Each target is a ``"count"`` (people, households,
   returns, enrollees, recipients) or an ``"amount"`` (dollars).
2. **Value weight.** ``max(|value|, 1) ** 0.5``, divided by that quantity's
   mean over the target's basis.
3. **Concept budget.** Targets that share a concept-budget key form a group,
   whose weights are rescaled to sum to the largest member's weight, keeping
   their proportions. The aim is that the congressional-district targets of
   one concept in one state form one group, so adding district geography
   cannot multiply a concept's weight. National itemized AGI bands share
   their total's group. Other targets each have their own group.
4. **Basis budget.** Each basis present is rescaled to carry an equal share
   of the total weight (half each when both are present).
5. Normalize to mean 1.
6. **Family multipliers** (optional, ``FAMILY=MULTIPLIER``). Each named
   family's weights are multiplied, in sorted family order, and the result is
   renormalized to mean 1. A multiplier that names no target's family is an
   error. :func:`parse_target_family_loss_multipliers` admits only positive
   finite multipliers.
7. **Target multipliers** (optional, ``NAME@PERIOD=MULTIPLIER``). Each named
   row and its itemized income bands are multiplied after the family
   multipliers. The result is renormalized to mean 1. A multiplier must
   name a training row.
   :func:`parse_target_loss_multipliers` admits only positive finite
   multipliers. Without target multipliers the weights are bit for bit those
   of steps 1-6.

Row mappings:

- :data:`US_FISCAL_TARGET_LOSS_ROW_MAPPING` reads the ledger compiler's
  target metadata: ``ledger_measure_unit`` for the basis (``measure_mode``
  and ``source_measure_id`` for a row with no ledger unit), and
  ``ledger_geography_level``, ``state_fips``, the filter and the other
  semantic metadata for the concept key. It is the national release's
  mapping, moved here unchanged, except that since microcosm#1760 a ledger
  row's unit gives its basis. Its district key does read two labels the
  ledger compiler stamps on every row, ``ledger_fact_label`` and
  ``ledger_layout_groupby_value_label``, which name the district, so each
  compiled district row is its own group under it (measured in
  ``experiments/us-acs-local-target-loss-weights-20261004/``).
- :data:`US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING` classifies every row of the
  ACS local-area surface explicitly and refuses any row it cannot classify:
  a row must be a ledger-compiled row (any family; on the surface, SNAP,
  Medicaid and SOI) or a Census ladder population row. Ledger rows take the
  basis of their ``ledger_measure_unit``, as under the national mapping. The
  Census ladder population rows (``pop_state_*``, ``pop_cd_*``), which carry no ledger
  metadata, are counts, as the national release's Census population targets
  are. Each state's ``pop_cd_*`` rows share one concept budget. District SOI
  rows take the national district key without the metadata that names the
  district (:data:`ACS_LOCAL_PER_DISTRICT_METADATA`), so the districts of one
  concept in one state share one budget. :func:`validate_acs_local_concept_groups`
  refuses a surface whose district rows of one concept in one state land in
  more than one group, or whose ``state_cd`` reconciliation blocks are not
  exactly one group each.
- :func:`us_acs_local_county_loss_row_mapping` (``us_acs_local_county.v2``)
  extends the local mapping for a surface with county rows or ACS household
  rows: the county rows of one concept in one state share one budget.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from microcosm.build.cross_grain import PARENT_KEY, VALUE_BEFORE_KEY
from microcosm.build.ledger_cells import ALSO_GIVEN_BY_KEY
from microcosm.build.target_holdouts import ROLE_SCORED_ONLY
from microcosm.calibrate.target_loss_rules import (
    TargetLossRows,
    TargetWeightRule,
    apply_family_multipliers,
    budget_group_weights,
    budget_groups,
    target_loss_weights_for_rule,
    value_basis_weights,
)

from .target_sets import us_target_level

#: The loss formula's identifier, recorded in release diagnostics.
US_FISCAL_TARGET_LOSS_WEIGHTING = "sqrt_value_concept_budget_v2_weighted_mape_50_50_amount_count_target_scale_cap_100pct"
US_FISCAL_TARGET_VALUE_WEIGHT_POWER = 0.5
US_FISCAL_SCORED_ONLY = MappingProxyType(
    {
        "families": ("jct", "irs_soi"),
        "role": ROLE_SCORED_ONLY,
        "weight": 0.0,
        "exclude_before_normalization": True,
    }
)
US_FISCAL_ITEMIZED_AGI_PARENT_RULE = (
    "share_budget_and_total_multiplier_with_named_total"
)
#: The US releases' declaration of the formula above: the shared rule
#: (:mod:`microcosm.calibrate.target_loss_rules`) and its parameters. The row
#: mapping says what each row is; the arithmetic is the shared rule's
#: (microcosm#1729).
US_FISCAL_TARGET_WEIGHT_RULE = TargetWeightRule(
    "sqrt_value_concept_budget",
    {"value_power": US_FISCAL_TARGET_VALUE_WEIGHT_POWER},
)
# Local weights did not change when the national release added income bands.
US_ACS_LOCAL_TARGET_LOSS_WEIGHTING = (
    "sqrt_value_concept_budget_weighted_mape_50_50_amount_count_target_scale_cap_100pct"
)
#: The weight rules the ACS local-area release may run under, by name. The
#: first is its default and the only one any build has used. The second is
#: the shared level and family rule, which gives each geography level one
#: equal share of the loss; it changes the weights, so a build must ask for it
#: by name.
US_ACS_LOCAL_TARGET_WEIGHT_RULE = "concept_budget"
US_ACS_LOCAL_TARGET_WEIGHT_RULES: Mapping[str, TargetWeightRule] = {
    US_ACS_LOCAL_TARGET_WEIGHT_RULE: US_FISCAL_TARGET_WEIGHT_RULE,
    "level_family_equal_sqrt_count": TargetWeightRule(
        "level_family_equal", {"count_power": 0.5}
    ),
}
#: Metadata that identifies a target's place, record or reconciliation rather
#: than its concept. The concept-budget key of a congressional-district target
#: ignores it, so that the districts of one concept in one state share one
#: key. It does not list the compiler's per-row labels (see the module
#: docstring and :data:`ACS_LOCAL_PER_DISTRICT_METADATA`).
US_FISCAL_TARGET_CONCEPT_METADATA_EXCLUSIONS = frozenset(
    {
        "congressional_district_geoid",
        "geography_scope",
        "hierarchy_child_ids",
        "hierarchy_child_sum_raw",
        "hierarchy_coverage_ratio",
        "hierarchy_expected_child_count",
        "hierarchy_observed_child_count",
        "hierarchy_parent_geography_id",
        "hierarchy_parent_geography_level",
        "hierarchy_parent_key",
        "hierarchy_parent_target_name",
        "hierarchy_parent_target_period",
        "hierarchy_parent_value",
        "hierarchy_raw_value",
        "hierarchy_reconciliation_factor",
        "hierarchy_reconciliation_method",
        "hierarchy_reconciliation_rule",
        "ledger_aggregate_fact_key",
        # The other facts that a kept target of one cell stands for: provenance,
        # not concept.
        ALSO_GIVEN_BY_KEY,
        "ledger_dimension_set_key",
        "ledger_fact_key",
        "ledger_geography_id",
        "ledger_geography_level",
        "ledger_geography_name",
        "ledger_geography_vintage",
        "ledger_legacy_fact_key",
        "ledger_layout_groupby_dimension",
        "ledger_layout_groupby_value_id",
        "ledger_layout_record_set_id",
        "ledger_observed_measure_key",
        "ledger_semantic_fact_key",
        "ledger_source_record_id",
        "state_fips",
    }
)

COUNT_BASIS = "count"
AMOUNT_BASIS = "amount"
CONGRESSIONAL_DISTRICT = "congressional_district"
STATE = "state"


# ---------------------------------------------------------------------------
# The formula
# ---------------------------------------------------------------------------


def target_loss_weights_from_rows(
    values: Sequence[float],
    bases: Sequence[str],
    concept_budget_keys: Sequence[Hashable],
    families: Sequence[str | None],
    family_multipliers: Mapping[str, float] | None = None,
    *,
    rule: TargetWeightRule = US_FISCAL_TARGET_WEIGHT_RULE,
    levels: Sequence[str] | None = None,
    row_names: Sequence[str] | None = None,
    target_multipliers: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Steps 2-7 of the formula, over row-aligned per-target inputs.

    The arithmetic is the shared rule ``rule`` names, by default
    :data:`US_FISCAL_TARGET_WEIGHT_RULE`. ``levels`` is each row's geography
    level, which only a rule that balances across levels reads.

    Returns float64 weights, row-aligned with the inputs. With at least one
    row they are positive, and of mean 1 under the default rule, given
    positive finite multipliers whose products stay within float64 range (the
    CLI parsers admit only positive finite ones; this function, like the
    national helper it came from, does not check them). ``target_multipliers``
    (step 7) needs the row-aligned ``row_names`` it is keyed by.
    """

    n_rows = len(values)
    if not len(bases) == len(concept_budget_keys) == len(families) == n_rows:
        raise ValueError(
            "Target-loss inputs are not row-aligned: "
            f"{n_rows} values, {len(bases)} bases, "
            f"{len(concept_budget_keys)} concept keys, {len(families)} families."
        )
    if rule.name == "level_family_equal":
        from microcosm.build.us_runtime.ny_place_shares import NY_PLACE_SHARES_FAMILY

        if NY_PLACE_SHARES_FAMILY in families:
            raise ValueError(
                "level_family_equal_sqrt_count is unmeasured for ny_place_shares."
            )
    rows = TargetLossRows(
        values=values,
        levels=levels,
        families=families,
        bases=bases,
        groups=concept_budget_keys,
    )
    weights = target_loss_weights_for_rule(rows, rule.with_family_multipliers(None))
    if family_multipliers and n_rows:
        present = set(families)
        for family in sorted(family_multipliers):
            if family not in present:
                raise ValueError(
                    f"--target-family-loss-multiplier family {family!r} matches "
                    "no compiled target."
                )
        weights = apply_family_multipliers(weights, families, family_multipliers)
    if target_multipliers:
        weights = _apply_target_multipliers(weights, row_names, target_multipliers)
    return weights


def _apply_target_multipliers(
    weights: np.ndarray,
    row_names: Sequence[str] | None,
    target_multipliers: Mapping[str, float],
) -> np.ndarray:
    """Step 7: multiply the named rows, then renormalize to mean 1."""

    if row_names is None or len(row_names) != len(weights):
        raise ValueError(
            "--target-loss-multiplier needs the targets' row names, one per "
            f"weight: got {None if row_names is None else len(row_names)} for "
            f"{len(weights)} weights."
        )
    weights = np.array(weights, dtype=np.float64)
    name_array = np.asarray([str(name) for name in row_names], dtype=object)
    for name, multiplier in sorted(target_multipliers.items()):
        mask = name_array == name
        if not mask.any():
            raise ValueError(
                f"--target-loss-multiplier target {name!r} matches no compiled "
                "target (name@period, as the diagnostics name its row)."
            )
        weights[mask] *= multiplier
    return weights / weights.mean()


def _value_basis_weights(values: Sequence[float], bases: np.ndarray) -> np.ndarray:
    """Step 2: ``max(|value|, 1) ** 0.5`` over its basis mean."""

    return value_basis_weights(values, bases, power=US_FISCAL_TARGET_VALUE_WEIGHT_POWER)


def _concept_budget_weights(
    weights: np.ndarray, concept_budget_keys: Sequence[Hashable]
) -> np.ndarray:
    """Step 3: each group sums to its largest member's weight."""

    return budget_group_weights(weights, concept_budget_keys)


def concept_budget_groups(
    concept_budget_keys: Sequence[Hashable],
) -> list[list[int]]:
    """Row indices sharing each concept-budget key, in first-row order."""

    return budget_groups(concept_budget_keys)


# ---------------------------------------------------------------------------
# Row mappings
# ---------------------------------------------------------------------------


_GroupValidator = Callable[[Sequence[Any], Sequence[str], Sequence[Hashable]], None]


@dataclass(frozen=True)
class TargetLossRowMapping:
    """How one calibration tells the formula what each of its targets is.

    ``value_basis`` returns ``"count"`` or ``"amount"`` and
    ``concept_budget_key`` a hashable key; both read one target spec.
    ``validate``, if set, sees the whole surface with its bases and keys and
    raises if the grouping is not the one the mapping promises.
    """

    mapping_id: str
    value_basis: Callable[[Any], str]
    concept_budget_key: Callable[[Any], Hashable]
    validate: _GroupValidator | None = None


def fiscal_target_value_basis(spec) -> str:
    """``"count"`` or ``"amount"``: a ledger row's unit, else the name rules.

    A ledger-compiled row's ``ledger_measure_unit`` is its basis. The name
    rules classify the rows that carry no ledger unit. On the pinned feed they
    agree with the unit of every ledger row but one measure: the filer count
    (``tax_filer_individual_count``, individuals on returns) is a count in
    ``sum`` mode with no "return" in its id, so they would file it as an
    amount (microcosm#1760).
    """

    metadata = spec.metadata
    unit_basis = LEDGER_MEASURE_UNIT_BASIS.get(metadata.get("ledger_measure_unit", ""))
    if unit_basis is not None:
        return unit_basis
    measure_mode = metadata.get("measure_mode", "")
    source_measure_id = metadata.get("source_measure_id", "")
    if measure_mode in {
        "indicator_sum",
        "less_than_indicator_sum",
    }:
        return "count"
    if "enrollment" in source_measure_id or "recipients" in source_measure_id:
        return "count"
    if "return" in source_measure_id and "count" in source_measure_id:
        return "count"
    return "amount"


def fiscal_target_concept_budget_key(spec) -> tuple[object, ...]:
    return _ledger_concept_budget_key(
        spec,
        fiscal_target_value_basis(spec),
        US_FISCAL_TARGET_CONCEPT_METADATA_EXCLUSIONS,
    )


def _ledger_concept_budget_key(
    spec, basis: str, metadata_exclusions: frozenset[str]
) -> tuple[object, ...]:
    metadata = spec.metadata
    if metadata.get("ledger_geography_level") != "congressional_district":
        return (
            basis,
            spec.entity,
            spec.period,
            spec.family,
            metadata.get("itemized_agi_parent", spec.name),
        )
    semantic_metadata = tuple(
        sorted(
            (key, value)
            for key, value in metadata.items()
            if key not in metadata_exclusions
        )
    )
    return (
        basis,
        spec.entity,
        spec.period,
        spec.family,
        spec.filter or "",
        metadata.get("state_fips", ""),
        semantic_metadata,
    )


#: The national release's mapping: the ledger compiler's metadata, as is.
US_FISCAL_TARGET_LOSS_ROW_MAPPING = TargetLossRowMapping(
    mapping_id="us_fiscal_ledger_metadata.v1",
    value_basis=fiscal_target_value_basis,
    concept_budget_key=fiscal_target_concept_budget_key,
)


#: Family of the ACS local release's Census ladder population rows.
ACS_LOCAL_POPULATION_FAMILY = "census_population"
#: ``population_target_specs`` in ``tools/build_us_acs_local_release.py``
#: names ladder population rows by geography, with the FIPS digits after the
#: prefix: two for a state, four (state then district) for a district.
ACS_LOCAL_POPULATION_PREFIXES: Mapping[str, tuple[str, int]] = {
    STATE: ("pop_state_", 2),
    CONGRESSIONAL_DISTRICT: ("pop_cd_", 4),
}
#: Per-row metadata that differs between the districts of one concept in one
#: state, so the ACS local concept key must not read it:
#:
#: - ``ledger_fact_label`` and ``ledger_layout_groupby_value_label``: the
#:   human-readable labels the ledger compiler (``ledger_targets.py``) stamps
#:   on every row, which name the district. A translated IRS SOI row's group
#:   value label is the current district's Census name ("Congressional
#:   District 1 (119th Congress), West Virginia"); its fact label is the
#:   label of a source-plan fact, which the translation does not change.
#:   :data:`US_FISCAL_TARGET_CONCEPT_METADATA_EXCLUSIONS` does not list them,
#:   so under the national mapping every compiled district row is its own
#:   group; the national mapping is kept as it is here.
#: - ``cross_grain_value_before``: the district file's own value of the row,
#:   which the shared cross-grain operator's pass stamps when it divides the
#:   state row among the districts. The pass's block-level stamps (parent,
#:   control, factor) are equal across a block and may stay.
#: - ``diagnostic_target_label``: the fact's own label, which the ledger
#:   compiler stamps only on a row whose fact period is the build period
#:   (``_diagnostic_target_label_metadata`` in ``ledger_targets.py``). The
#:   IRS SOI district rows are of tax year 2023 and carry none; the ACS 2024
#:   district age and households rows carry one that names the district
#:   (microcosm#1731).
#:
#: :func:`validate_acs_local_concept_groups` refuses a surface where any other
#: per-district key splits a reconciliation block.
ACS_LOCAL_PER_DISTRICT_METADATA = frozenset(
    {
        "diagnostic_target_label",
        "ledger_fact_label",
        "ledger_layout_groupby_value_label",
        VALUE_BEFORE_KEY,
    }
)
US_ACS_LOCAL_CONCEPT_METADATA_EXCLUSIONS = (
    US_FISCAL_TARGET_CONCEPT_METADATA_EXCLUSIONS | ACS_LOCAL_PER_DISTRICT_METADATA
)
#: The ledger's unit for a measure, and the basis that unit implies. Both row
#: mappings read it (:func:`fiscal_target_value_basis`).
LEDGER_MEASURE_UNIT_BASIS: Mapping[str, str] = {
    "count": COUNT_BASIS,
    "usd": AMOUNT_BASIS,
}


def acs_local_population_geography(spec) -> tuple[str, str] | None:
    """``(level, fips)`` of a Census ladder population row, else None.

    A ladder row is a ``census_population`` spec with no ledger metadata. Its
    ``geography_level`` must be state or congressional district, and its name
    must carry that level's prefix and FIPS digits; any other combination is
    refused rather than guessed.
    """

    metadata = spec.metadata
    if spec.family != ACS_LOCAL_POPULATION_FAMILY or "ledger_measure_unit" in (
        metadata
    ):
        return None
    level = metadata.get("geography_level")
    if level not in ACS_LOCAL_POPULATION_PREFIXES:
        raise ValueError(
            f"{spec.name}: a Census ladder population row must have "
            f"geography_level state or congressional_district, got {level!r}."
        )
    prefix, n_digits = ACS_LOCAL_POPULATION_PREFIXES[level]
    fips = spec.name.removeprefix(prefix)
    if (
        not spec.name.startswith(prefix)
        or len(fips) != n_digits
        or not (fips.isdigit())
    ):
        raise ValueError(
            f"{spec.name}: a {level} ladder population row is named "
            f"{prefix}<{n_digits} FIPS digits>."
        )
    return level, fips


def acs_local_target_value_basis(spec) -> str:
    """The basis of one ACS local target, classified explicitly.

    A Census ladder population row is a count. A ledger row takes the basis
    of its ``ledger_measure_unit``, as under the national mapping. Any other
    row, or a unit with no basis, is refused.
    """

    if acs_local_population_geography(spec) is not None:
        return COUNT_BASIS
    unit = spec.metadata.get("ledger_measure_unit")
    if unit is None:
        raise ValueError(
            f"{spec.name} ({spec.family}): the ACS local loss weights classify "
            "ledger-compiled rows and Census ladder population rows only; "
            "this row is neither (it has no ledger_measure_unit)."
        )
    basis = LEDGER_MEASURE_UNIT_BASIS.get(unit)
    if basis is None:
        raise ValueError(
            f"{spec.name}: ledger_measure_unit {unit!r} has no loss basis "
            f"(known: {sorted(LEDGER_MEASURE_UNIT_BASIS)})."
        )
    return basis


def acs_local_target_concept_budget_key(spec) -> tuple[object, ...]:
    """The concept key of one ACS local target, classified explicitly."""

    basis = acs_local_target_value_basis(spec)
    geography = acs_local_population_geography(spec)
    if geography is None:
        if spec.metadata.get(
            "ledger_geography_level"
        ) == CONGRESSIONAL_DISTRICT and not spec.metadata.get("state_fips"):
            raise ValueError(
                f"{spec.name}: a district row without state_fips would share a "
                "concept budget across states."
            )
        return _ledger_concept_budget_key(
            spec, basis, US_ACS_LOCAL_CONCEPT_METADATA_EXCLUSIONS
        )
    level, fips = geography
    if level == STATE:
        return (basis, spec.entity, spec.period, spec.family, spec.name)
    # The national district form: one budget per (concept, state).
    return (
        basis,
        spec.entity,
        spec.period,
        spec.family,
        spec.filter or "",
        fips[:2],
        (("geography_level", CONGRESSIONAL_DISTRICT),),
    )


#: The metadata that tells two district SOI concepts of one state apart: the
#: measure, its source file, its AGI band, filing status, return universe and
#: domain, and every ledger filter. Rows equal on all of these (and on family,
#: entity, period, filter and state) are the districts of one concept.
DISTRICT_CONCEPT_IDENTITY_KEYS = (
    "source_measure_id",
    "ledger_layout_record_set_spec_id",
    "measure_mode",
    "agi_lower_bound",
    "agi_upper_bound",
    "filing_status",
    "taxable_only",
    "itemized_only",
    "ledger_domain",
    "soi_return_universe",
)


def district_concept_identity(spec) -> tuple:
    """What makes a district ledger row the concept it is, without the place.

    Independent of the concept key, so the validator can check the key
    against it: every district row of one identity must share one key.
    """

    metadata = spec.metadata
    return (
        spec.family,
        spec.entity,
        spec.period,
        spec.filter or "",
        str(metadata.get("state_fips")),
        *(str(metadata.get(key, "")) for key in DISTRICT_CONCEPT_IDENTITY_KEYS),
        tuple(
            sorted(
                (key, value)
                for key, value in metadata.items()
                if key.startswith("ledger_filter_")
            )
        ),
    )


def validate_acs_local_concept_groups(
    specs: Sequence[Any],
    bases: Sequence[str],
    concept_budget_keys: Sequence[Hashable],
) -> None:
    """Refuse an ACS local grouping that is not the promised one.

    - The district ledger rows of one concept in one state
      (:func:`district_concept_identity`) must share one concept group: a
      per-district metadata key reaching the key would split them into one
      group per district, whatever the SOI mode.
    - Each ``state_cd`` reconciliation block (the district rows sharing one
      ``cross_grain_parent``) must be exactly one concept group, and
      no group may hold two blocks.
    - Each district group must lie in one state.
    """

    del bases
    group_of_parent: dict[str, set[Hashable]] = {}
    parent_of_group: dict[Hashable, set[str]] = {}
    states_of_group: dict[Hashable, set[str]] = {}
    groups_of_identity: dict[tuple, set[Hashable]] = {}
    for spec, key in zip(specs, concept_budget_keys, strict=True):
        population = acs_local_population_geography(spec)
        if population is not None:
            level, fips = population
            if level == CONGRESSIONAL_DISTRICT:
                states_of_group.setdefault(key, set()).add(fips[:2])
            continue
        metadata = spec.metadata
        if metadata.get("ledger_geography_level") != CONGRESSIONAL_DISTRICT:
            continue
        states_of_group.setdefault(key, set()).add(str(metadata.get("state_fips")))
        groups_of_identity.setdefault(district_concept_identity(spec), set()).add(key)
        parent = metadata.get(PARENT_KEY)
        if parent:
            group_of_parent.setdefault(str(parent), set()).add(key)
            parent_of_group.setdefault(key, set()).add(str(parent))
    scattered = [
        (identity, keys)
        for identity, keys in groups_of_identity.items()
        if len(keys) > 1
    ]
    if scattered:
        identity, keys = scattered[0]
        raise ValueError(
            f"{len(scattered)} district concept(s) land in more than one concept "
            f"group, e.g. {identity[:6]} in {len(keys)} groups; a per-district "
            "metadata key is reaching the concept key."
        )
    split = {parent: keys for parent, keys in group_of_parent.items() if len(keys) > 1}
    if split:
        parent, keys = next(iter(sorted(split.items())))
        raise ValueError(
            f"{len(split)} state_cd block(s) split across concept groups, e.g. "
            f"the district rows under {parent} land in {len(keys)} groups; a "
            "per-district metadata key is reaching the concept key."
        )
    pooled = {
        key: parents for key, parents in parent_of_group.items() if len(parents) > 1
    }
    if pooled:
        parents = next(iter(pooled.values()))
        raise ValueError(
            f"{len(pooled)} concept group(s) pool several state_cd blocks, e.g. "
            f"{sorted(parents)[:3]}."
        )
    spread = [states for states in states_of_group.values() if len(states) > 1]
    if spread:
        raise ValueError(
            f"{len(spread)} district concept group(s) span states, e.g. "
            f"{sorted(spread[0])}."
        )


#: The ACS local-area release's mapping (see the module docstring).
US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING = TargetLossRowMapping(
    mapping_id="us_acs_local.v1",
    value_basis=acs_local_target_value_basis,
    concept_budget_key=acs_local_target_concept_budget_key,
    validate=validate_acs_local_concept_groups,
)
#: The id of :func:`us_acs_local_county_loss_row_mapping`'s mapping.
US_ACS_LOCAL_COUNTY_ROW_MAPPING_ID = "us_acs_local_county.v2"


def _is_county_row(spec) -> bool:
    return (
        spec.metadata.get(
            "ledger_geography_level", spec.metadata.get("geography_level")
        )
        == "county"
    )


def us_acs_local_county_loss_row_mapping(specs: Sequence[Any]) -> TargetLossRowMapping:
    """The ACS local-area release's mapping for a surface with county rows.

    Without a county row or an ACS household row in ``specs`` it is
    :data:`US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING`. Otherwise it extends that
    mapping (id ``us_acs_local_county.v2``) with county count and amount
    budgets: each county concept (the row's parent, ``PARENT_KEY``, else the
    resident population) shares one budget across its state's counties, so
    adding thousands of counties does not multiply its loss budget. ACS
    household rows are counts, and each state households parent has its own
    budget, as each state population row does. Its check is the local
    mapping's, on the rows that are neither county rows nor ACS household
    rows. ``tools/us_acs_local_county_surface.py`` (``loss_row_mapping``)
    and the comparison of stored builds both use it.
    """

    # Imported here: the nesting module is large, and this module loads
    # without it.
    from microcosm.build.us_runtime.target_nesting import ACS_HOUSEHOLDS_FAMILY

    def is_acs_households_row(spec) -> bool:
        return spec.family == ACS_HOUSEHOLDS_FAMILY

    base = US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING
    if not any(_is_county_row(spec) or is_acs_households_row(spec) for spec in specs):
        return base

    def basis(spec) -> str:
        if is_acs_households_row(spec) or (
            _is_county_row(spec) and spec.family == ACS_LOCAL_POPULATION_FAMILY
        ):
            return COUNT_BASIS
        return base.value_basis(spec)

    def key(spec) -> Hashable:
        if is_acs_households_row(spec) and not _is_county_row(spec):
            return (basis(spec), spec.entity, spec.period, spec.family, spec.name)
        if not _is_county_row(spec):
            return base.concept_budget_key(spec)
        if "county_fips" not in spec.metadata:
            from microcosm.build.us_runtime.target_nesting import cell_members

            states = {code // 1000 for code in cell_members(spec.metadata)}
            if len(states) != 1:
                raise ValueError(f"{spec.name} must group counties of one state.")
            return (
                basis(spec),
                spec.entity,
                spec.period,
                spec.family,
                "county_group",
                f"{states.pop():02d}",
                spec.metadata[PARENT_KEY],
            )
        code = spec.metadata["county_fips"]
        concept = spec.metadata.get(PARENT_KEY, "resident_population")
        return (
            basis(spec),
            spec.entity,
            spec.period,
            spec.family,
            "county",
            code[:2],
            concept,
        )

    def validate(rows, bases, keys) -> None:
        # The rows the base mapping owns, each with its basis and key, paired
        # without indexing (the runtime's spine-blindness scan refuses a
        # subscript it cannot resolve).
        owned = [
            (spec, row_basis, row_key)
            for spec, row_basis, row_key in zip(rows, bases, keys, strict=True)
            if not (_is_county_row(spec) or is_acs_households_row(spec))
        ]
        if base.validate is not None:
            base.validate(
                [spec for spec, _row_basis, _row_key in owned],
                [row_basis for _spec, row_basis, _row_key in owned],
                [row_key for _spec, _row_basis, row_key in owned],
            )

    return TargetLossRowMapping(
        US_ACS_LOCAL_COUNTY_ROW_MAPPING_ID, basis, key, validate
    )


# ---------------------------------------------------------------------------
# Spec-level entry points
# ---------------------------------------------------------------------------


def is_fiscal_comparison(spec) -> bool:
    """Measure these rows without giving them any of the training budget."""

    return (
        spec.family in US_FISCAL_SCORED_ONLY["families"]
        and spec.metadata.get("role") == ROLE_SCORED_ONLY
    )


def target_loss_weights(
    specs: Iterable[Any],
    family_multipliers: Mapping[str, float] | None = None,
    *,
    row_mapping: TargetLossRowMapping = US_FISCAL_TARGET_LOSS_ROW_MAPPING,
    rule: TargetWeightRule = US_FISCAL_TARGET_WEIGHT_RULE,
    target_multipliers: Mapping[str, float] | None = None,
) -> np.ndarray:
    """The weights ``rule`` gives ``specs``, row-aligned, under one mapping.

    The mapping says what each row is (its basis and its concept budget
    group); its level is :func:`target_geography_level`. ``rule`` is the
    shared rule that turns those into weights, by default the formula of the
    module docstring. ``target_multipliers``, keyed by
    :func:`target_row_name`, then multiplies the named rows' weights (step 7).
    """

    all_specs = tuple(specs)
    # Exclude comparisons before dividing the amount and count budgets.
    # Restore their positions for the solver and the diagnostics writer.
    train = [i for i, spec in enumerate(all_specs) if not is_fiscal_comparison(spec)]
    specs = tuple(all_specs[i] for i in train)
    if target_multipliers:
        for spec in all_specs:
            if (
                is_fiscal_comparison(spec)
                and target_row_name(spec) in target_multipliers
            ):
                raise ValueError(
                    f"--target-loss-multiplier target {target_row_name(spec)!r} "
                    "is measured but carries no weight."
                )
        # A total's multiplier applies to its whole budget. An explicit
        # band multiplier can further scale that band alone.
        expanded = dict(target_multipliers)
        for spec in specs:
            parent = spec.metadata.get("itemized_agi_parent")
            if parent and (key := f"{parent}@{spec.period}") in target_multipliers:
                name = target_row_name(spec)
                expanded[name] = target_multipliers[key] * expanded.get(name, 1.0)
        target_multipliers = expanded
    bases = [row_mapping.value_basis(spec) for spec in specs]
    keys = [row_mapping.concept_budget_key(spec) for spec in specs]
    if row_mapping.validate is not None:
        row_mapping.validate(specs, bases, keys)
    weights = target_loss_weights_from_rows(
        [spec.value for spec in specs],
        bases,
        keys,
        [spec.family for spec in specs],
        family_multipliers,
        rule=rule,
        levels=[target_geography_level(spec) for spec in specs],
        row_names=(
            [target_row_name(spec) for spec in specs] if target_multipliers else None
        ),
        target_multipliers=target_multipliers,
    )
    if len(train) == len(all_specs):
        return weights
    aligned = np.full(len(all_specs), US_FISCAL_SCORED_ONLY["weight"], dtype=np.float64)
    aligned[train] = weights
    return aligned


def fiscal_target_loss_weights(
    registry,
    family_multipliers: Mapping[str, float] | None = None,
    target_multipliers: Mapping[str, float] | None = None,
) -> np.ndarray:
    """The national release's weights for a compiled ``TargetRegistry``."""

    return target_loss_weights(
        registry.specs, family_multipliers, target_multipliers=target_multipliers
    )


def fiscal_target_value_basis_weights(registry) -> np.ndarray:
    """Step 2 alone, under the national mapping."""

    bases = np.asarray(
        [fiscal_target_value_basis(spec) for spec in registry.specs],
        dtype=object,
    )
    return _value_basis_weights([spec.value for spec in registry.specs], bases)


def fiscal_target_concept_budget_weights(registry) -> np.ndarray:
    """Steps 2-3 alone, under the national mapping."""

    return _concept_budget_weights(
        fiscal_target_value_basis_weights(registry),
        [fiscal_target_concept_budget_key(spec) for spec in registry.specs],
    )


def acs_local_target_weight_rule(name: str) -> TargetWeightRule:
    """The ACS local release's declared weight rule of that name."""

    try:
        return US_ACS_LOCAL_TARGET_WEIGHT_RULES[name]
    except KeyError:
        raise ValueError(
            "the ACS local target weight rule must be one of "
            f"{sorted(US_ACS_LOCAL_TARGET_WEIGHT_RULES)}, got {name!r}."
        ) from None


def us_acs_local_target_loss_weights(
    specs: Iterable[Any],
    family_multipliers: Mapping[str, float] | None = None,
    *,
    rule: str = US_ACS_LOCAL_TARGET_WEIGHT_RULE,
) -> np.ndarray:
    """The ACS local release's weights for its training target specs."""

    specs = tuple(specs)
    if family_multipliers and not specs:
        raise ValueError(
            f"--target-family-loss-multiplier families {sorted(family_multipliers)} "
            "match no compiled target: there are no training targets."
        )
    return target_loss_weights(
        specs,
        family_multipliers,
        row_mapping=US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING,
        rule=acs_local_target_weight_rule(rule),
    )


# ---------------------------------------------------------------------------
# Options, digests and summaries
# ---------------------------------------------------------------------------


def parse_target_family_loss_multipliers(entries: Iterable[str]) -> dict[str, float]:
    """``FAMILY=MULTIPLIER`` command-line entries as a mapping.

    Raises ``ValueError`` for a malformed entry, a multiplier that is not
    positive and finite, or a repeated family.
    """

    multipliers: dict[str, float] = {}
    for entry in entries:
        family, separator, raw_value = entry.partition("=")
        try:
            value = float(raw_value)
        except ValueError:
            value = math.nan
        if not separator or not family or not math.isfinite(value) or value <= 0.0:
            raise ValueError(
                "--target-family-loss-multiplier expects FAMILY=MULTIPLIER "
                f"with a positive finite multiplier, got {entry!r}."
            )
        if family in multipliers:
            raise ValueError(
                f"--target-family-loss-multiplier repeats family {family!r}."
            )
        multipliers[family] = value
    return multipliers


def parse_target_loss_multipliers(entries: Iterable[str]) -> dict[str, float]:
    """``NAME@PERIOD=MULTIPLIER`` command-line entries as a mapping.

    ``NAME@PERIOD`` is a target's diagnostic row name (:func:`target_row_name`),
    which carries no ``=``. Raises ``ValueError`` for a malformed entry, a
    multiplier that is not positive and finite, or a repeated row.
    """

    multipliers: dict[str, float] = {}
    for entry in entries:
        name, separator, raw_value = entry.rpartition("=")
        try:
            value = float(raw_value)
        except ValueError:
            value = math.nan
        if (
            not separator
            or not name
            or "@" not in name
            or "=" in name
            or not math.isfinite(value)
            or value <= 0.0
        ):
            raise ValueError(
                "--target-loss-multiplier expects NAME@PERIOD=MULTIPLIER (a "
                "diagnostic row name) with a positive finite multiplier, got "
                f"{entry!r}."
            )
        if name in multipliers:
            raise ValueError(f"--target-loss-multiplier repeats target {name!r}.")
        multipliers[name] = value
    return multipliers


def target_row_name(spec) -> str:
    """A spec's diagnostic row name, ``name@period``."""

    return f"{spec.name}@{spec.period}"


def target_loss_weights_sha256(names: Sequence[str], weights: np.ndarray) -> str:
    """Content digest of a row-aligned loss-weight vector.

    The canonical form is the national release's ``loss_vector_sha256``: one
    ``{"row_name", "weight_hex"}`` object per row (row names as
    :func:`target_row_name` gives them), in row order, as compact sorted-key
    JSON. Any change to a name, a weight bit or the row order changes it.
    """

    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(names),):
        raise ValueError(
            f"{weights.shape} loss weights do not align with {len(names)} names."
        )
    rows = [
        {"row_name": str(name), "weight_hex": float(weight).hex()}
        for name, weight in zip(names, weights, strict=True)
    ]
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
            "utf-8"
        )
    ).hexdigest()


def target_geography_level(spec) -> str:
    """A spec's geography level, by the level rule of ``us/spec/target_sets.yaml``.

    The declared target sets place a target by the same rule
    (:func:`~.target_sets.us_target_level`), so a US target has one level in
    the selection, in the loss weights and in the summaries.
    """

    return us_target_level(spec)


def target_loss_weight_distribution(
    specs: Sequence[Any],
    weights: np.ndarray,
    *,
    row_mapping: TargetLossRowMapping,
) -> dict[str, object]:
    """Loss-weight shares by family x geography level x basis, and by basis.

    ``loss_share`` is a cell's share of the total weight (the share of the
    loss it would carry at equal misses); ``equal_share`` is what it would
    carry with every target weighted equally. District concept groups are
    counted too.
    """

    specs = tuple(specs)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (len(specs),):
        raise ValueError(
            f"{weights.shape} loss weights do not align with {len(specs)} specs."
        )
    bases = [row_mapping.value_basis(spec) for spec in specs]
    keys = [row_mapping.concept_budget_key(spec) for spec in specs]
    total = float(weights.sum())
    n_rows = len(specs)

    def cell(mask: np.ndarray) -> dict[str, object]:
        selected = weights[mask]
        return {
            "n_targets": int(mask.sum()),
            "weight_sum": float(selected.sum()),
            "loss_share": float(selected.sum()) / total if total else 0.0,
            "equal_share": float(mask.sum()) / n_rows if n_rows else 0.0,
            "min_weight": float(selected.min()) if selected.size else None,
            "max_weight": float(selected.max()) if selected.size else None,
        }

    families = np.asarray([str(spec.family) for spec in specs], dtype=object)
    levels = np.asarray([target_geography_level(spec) for spec in specs], dtype=object)
    basis_array = np.asarray(bases, dtype=object)
    cells = []
    for family, level, basis in sorted(
        set(zip(families.tolist(), levels.tolist(), bases, strict=True))
    ):
        mask = (families == family) & (levels == level) & (basis_array == basis)
        cells.append(
            {"family": family, "geography_level": level, "basis": basis, **cell(mask)}
        )
    district_rows = levels == CONGRESSIONAL_DISTRICT
    groups = concept_budget_groups(keys)
    district_groups = [
        indices for indices in groups if all(district_rows[i] for i in indices)
    ]
    return {
        "row_mapping": row_mapping.mapping_id,
        "n_targets": n_rows,
        "by_family_level_basis": cells,
        "by_basis": {basis: cell(basis_array == basis) for basis in sorted(set(bases))},
        "concept_groups": {
            "n_groups": len(groups),
            "n_district_rows": int(district_rows.sum()),
            "n_district_groups": len(district_groups),
            "n_singleton_district_groups": sum(
                1 for indices in district_groups if len(indices) == 1
            ),
            "max_district_group_size": max(
                (len(indices) for indices in district_groups), default=0
            ),
        },
    }

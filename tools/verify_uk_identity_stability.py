"""Verify E4 stochastic stage identity stability on an existing UK frame.

Recomputes every E4 column twice from the pure derivations — once in the
frame's row order, once on row-permuted tables — un-permutes by entity id,
and also compares the original-order recomputation against the columns
stored in the artifact. Exit status is nonzero on any mismatch. With the
spine's build sidecar (``--spine-sidecar``) the frame's geographic clone
count is first checked against the spine's (microcosm#931).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from microcosm.build.source_lineage import copy_paths
from microcosm.build.uk_runtime import copy_id_table
from microcosm.build.uk_runtime.area_home_values import (
    UKAreaHomeValuesResources,
    load_committed_area_home_values_resources,
    localise_area_home_values,
)
from microcosm.build.uk_runtime.childcare_copy_take_up import (
    BENUNIT_SUPPORT_CLONE_INDEX,
    CHILDCARE_COPY_TAKE_UP_STAGE_NAME,
)
from microcosm.build.uk_runtime.frs_brma import (
    _enum_name,
    load_brma_count_resource,
)
from microcosm.build.uk_runtime.frs_household_draws import derive_frs_household_draws
from microcosm.build.uk_runtime.frs_person_draws import derive_frs_person_draws
from microcosm.build.uk_runtime.frs_take_up import (
    UK_EXTENDED_CHILDCARE_OUTPUT,
    UK_UNDER_TWO_USAGE_OUTPUT,
    aggregate_person_reported_to_benunit,
    derive_frs_take_up,
    derive_under_two_childcare_usage,
    geographic_clone_indices,
    person_unit_flag,
    uc_age_eligible_benunits,
    uk_take_up_population_policy,
)
from microcosm.build.uk_runtime.geographic_clones import (
    geographic_clone_count,
    ladder_clone_index_column,
)
from microcosm.build.uk_runtime.household_lineage import (
    UK_COPY_LINEAGE,
    without_geographic_branch,
)
from microcosm.build.uk_runtime.national_frame import (
    load_uk_national_frame,
    uk_build_identifier_frame,
    uk_time_period,
)
from microcosm.build.uk_runtime.property_localisation import RANK_BASIS_COLUMN
from microcosm.build.uk_runtime.receipt_counts import own_source_households
from microcosm.build.uk_runtime.regional_uprating import (
    UK_REGIONAL_PROPERTY_DENOMINATORS,
    declared_regional_reference_denominator,
    load_regional_land_values_resource,
    uprate_household_property_by_region,
)
from microcosm.build.uk_runtime.spi_band_donors import (
    HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR,
    SPI_INCOME_BAND_DONOR_CLONE_INDEX,
    UK_SPI_INCOME_BAND_DONORS_STAGE_NAME,
)
from microcosm.build.uk_runtime.spine_geography import (
    AREA_BRMA_STAGE_NAME,
    HIGH_VALUE_SUPPORT_BRANCH,
    SPI_COPY_AREAS_STAGE_NAME,
    load_committed_brma_layer,
    uk_area_brmas,
)
from microcosm.build.uk_runtime.was_wealth import (
    allocate_student_loan_balance_to_people,
)
from microcosm.frame import copy_for_pandas_writes, fragmentation_warnings_silenced


def identity_stability_receipt(
    frame,
    *,
    transform: Callable[[object], object],
    columns_by_entity: dict[str, Sequence[str]],
) -> dict[str, object]:
    """Run a transform on original and permuted rows, then compare by id."""

    original = transform(frame)
    permuted_input = _reverse_rows(frame)
    permuted = transform(permuted_input)
    mismatches: dict[str, list[str]] = {}
    for entity, columns in columns_by_entity.items():
        id_column = f"{entity}_id"
        left = original.table(entity).set_index(id_column)
        right = permuted.table(entity).set_index(id_column).reindex(left.index)
        bad = [
            column
            for column in columns
            if not left[column]
            .reset_index(drop=True)
            .equals(right[column].reset_index(drop=True))
        ]
        if bad:
            mismatches[entity] = bad
    return {
        "check": "uk_e4_identity_stability",
        "identical": not mismatches,
        "mismatches": mismatches,
        "columns_by_entity": {
            key: list(value) for key, value in columns_by_entity.items()
        },
    }


def e4_identity_receipt(
    frame,
    *,
    contract,
    count_resource: Mapping[str, object],
    lha_category: Sequence[object] | None = None,
    engine=None,
    permutation_seed: int,
    population_policy=None,
    rewritten_later: Mapping[str, Sequence[str]] | None = None,
    reversed_stages: Sequence[str] | None = None,
    brma_layer=None,
) -> dict[str, object]:
    """Recompute every E4 column in original and permuted row order.

    ``frame`` is the population E4's four stages drew on, at the weights they
    read: every geographic clone of the raw FRS rows, before the SPI support
    channel stacked its copies (``_frame_as_draw_stages_saw``, which the tool
    passes). ``population_policy`` is the engine's working-age bounds the
    take-up draw used (``uk_take_up_population_policy``); it is read from the
    engine when not supplied, so a hermetic caller passes one.

    frs_take_up's anchored draws and frs_person_draws' apprentice walk count
    within each geographic clone (microcosm#931), so both recomputes take each
    row's clone as the stages read it (``geographic_clone_indices``), carried
    by entity id onto the permuted tables; a frame without the clone index is
    one clone.

    The BRMA is area_brma's (microcosm#931), through the stage's own
    derivation (``spine_geography.uk_area_brmas``): each Great Britain
    household's BRMA is read off its stored drawn area through the
    area-to-BRMA layer (``brma_layer``, the committed layer by default), and
    each Northern Ireland household's is drawn on its own benefit units from
    the census count table (``count_resource``) with frs_brma's keys, seed and
    salts. A frame without the drawn area columns is refused, by the stage's
    own text: no retired-rule path reads a spine built before them. The two
    later stages that declare writing ``brma`` rewrite it on copies alone,
    which the scope drops: spi_copy_areas on the rows the SPI support channel
    copied, and high_value_home_support on its own copies (María's ruling of
    2026-11-25). So by default (``reversed_stages`` unset) both rewrites
    count as taken back and ``brma`` is compared bitwise; a frame that keeps
    such a copy is then refused (``_require_no_support_channel_copies``,
    ``_require_no_high_value_copies``).
    So is childcare_copy_take_up's: it re-draws the childcare columns it
    declares on copies alone (``childcare_copy_take_up.copy_benunits``), so by
    default they are compared bitwise too, and a frame that keeps a copy is
    refused (``_require_no_childcare_copies``).

    ``lha_category`` is the Northern Ireland draw's predictor, aligned to the
    benefit-unit rows; a Great Britain unit's is not read. Without it,
    ``engine`` materializes it on the frame the BRMA stage read, as far as
    the artifact restores it (``_brma_stage_lha_category``): LHA_category
    reads would_claim_uc, which frs_take_up draws and later stages rewrite,
    so the final frame's flags would draw some Northern Ireland benefit units
    from another cell.

    Two claims are receipted: a row permutation of the input tables changes
    no assignment per entity id, and the original-order recomputation equals
    the columns stored in the artifact (re-derivation identity). A column a
    stage after its own declares writing, in the packaged manifest
    (``rewritten_later``, by default ``_later_writers`` over the E4 stages,
    the stages in ``reversed_stages`` excepted), may hold the later stage's
    value, so it is not compared: the receipt names the stages that wrote
    it and, under ``rewritten_later_still_equal``, the columns the store
    still holds bitwise (a later stage may write only rows the scope drops,
    such as copies). ``is_apprentice`` is held exactly, or where it differs,
    to its walk within each clone on the restored weights
    (``_apprentice_walk_holds``), since those are the stage's to rounding
    only; the receipt names it then.
    """

    from microcosm.build.uk_runtime.frs_person_draws import (
        APPRENTICE_OUTPUT,
        APPRENTICE_RATE_KEY,
    )

    person = frame.table("person")
    benunit = copy_for_pandas_writes(frame.table("benunit"))
    household = frame.table("household")
    if population_policy is None:
        population_policy = uk_take_up_population_policy(uk_time_period(frame))
    if reversed_stages is None:
        reversed_stages = _E4_SCOPE_REVERSALS
    if SPI_COPY_AREAS_STAGE_NAME in reversed_stages:
        _require_no_support_channel_copies(household)
    if _HIGH_VALUE_STAGE in reversed_stages:
        _require_no_high_value_copies(household)
    if CHILDCARE_COPY_TAKE_UP_STAGE_NAME in reversed_stages:
        _require_no_childcare_copies(benunit, household)
    # is_apprentice's rate among eligible employees reads the household
    # weights, which a row permutation carries with each household id.
    weight_by_household = dict(
        zip(
            household["household_id"].to_numpy(),
            np.asarray(frame.weights_for("household").values, dtype=float),
            strict=True,
        )
    )
    # Each benefit unit's and person's geographic clone, by id, which a row
    # permutation carries with each id.
    clone_by_id = {
        entity: _clone_index_by_id(frame, entity) for entity in ("benunit", "person")
    }

    def draws(person_t, benunit_t, household_t) -> dict[str, pd.DataFrame]:
        """The take-up, person and household draws, keyed by entity id."""

        anchors = aggregate_person_reported_to_benunit(person_t, benunit_t)
        take_up = derive_frs_take_up(
            benunit_t,
            anchors=anchors,
            contract=contract,
            uc_age_eligible=uc_age_eligible_benunits(
                person_t, benunit_t, population_policy
            ),
            clone_index=_clones_on(clone_by_id["benunit"], benunit_t["benunit_id"]),
        )
        claiming = person_unit_flag(
            person_t,
            benunit_t,
            take_up[UK_EXTENDED_CHILDCARE_OUTPUT].to_numpy(),
        )
        take_up.index = benunit_t["benunit_id"].to_numpy()
        person_draws = derive_frs_person_draws(
            person_t,
            contract=contract,
            person_weights=person_t["person_household_id"]
            .map(weight_by_household)
            .to_numpy(dtype=float),
            # Only the draws are compared, never the receipt's support
            # counts, so each row's household stands as its source.
            person_sources=own_source_households(person_t),
            person_clone_index=_clones_on(clone_by_id["person"], person_t["person_id"]),
        )
        person_draws[UK_UNDER_TWO_USAGE_OUTPUT] = derive_under_two_childcare_usage(
            person_t, claiming=claiming, contract=contract
        )
        person_draws.index = person_t["person_id"].to_numpy()
        household_draws = derive_frs_household_draws(household_t)
        household_draws.index = household_t["household_id"].to_numpy()
        return {
            "benunit": take_up,
            "person": person_draws,
            "household": household_draws,
        }

    lha_scope = None
    if lha_category is None:
        if engine is None:
            raise ValueError(
                "e4 identity receipt: pass lha_category, or an engine to "
                "materialize it on the frame the BRMA stage read."
            )
        lha_category, lha_scope = _brma_stage_lha_category(
            frame,
            engine=engine,
            drawn=draws(person, benunit, household),
            reversed_stages=reversed_stages,
        )
    if len(lha_category) != len(benunit):
        raise ValueError("LHA_category materialization must align to benunit rows.")
    # Carried as a column, so a row permutation moves each unit's category
    # with it.
    with fragmentation_warnings_silenced():
        benunit["LHA_category"] = [_enum_name(value) for value in lha_category]
    if brma_layer is None:
        brma_layer, _ = load_committed_brma_layer()

    def recompute(person_t, benunit_t, household_t) -> dict[str, pd.DataFrame]:
        values = draws(person_t, benunit_t, household_t)
        values["household"]["brma"] = uk_area_brmas(
            person_t,
            benunit_t,
            household_t,
            lha_category=benunit_t["LHA_category"].to_numpy(dtype=object),
            layer=brma_layer,
            count_resource=count_resource,
            what="E4's BRMA recompute",
        )
        return values

    original = recompute(person, benunit, household)
    rng = np.random.default_rng(permutation_seed)
    permuted = recompute(
        person.iloc[rng.permutation(len(person))].reset_index(drop=True),
        benunit.iloc[rng.permutation(len(benunit))].reset_index(drop=True),
        household.iloc[rng.permutation(len(household))].reset_index(drop=True),
    )
    if rewritten_later is None:
        rewritten_later = _later_writers(
            [column for values in original.values() for column in values.columns],
            checked_stages=_E4_STAGES,
            reversed_stages=reversed_stages,
        )

    stored = {
        "person": frame.table("person").set_index("person_id"),
        "benunit": frame.table("benunit").set_index("benunit_id"),
        "household": frame.table("household").set_index("household_id"),
    }
    permutation_mismatches: dict[str, list[str]] = {}
    stored_mismatches: dict[str, list[str]] = {}
    stored_columns_missing: dict[str, list[str]] = {}
    rewritten: dict[str, dict[str, list[str]]] = {}
    rewritten_still_equal: dict[str, list[str]] = {}
    held_to_tolerance: dict[str, list[str]] = {}
    for entity, values in original.items():
        for column in values.columns:
            left = values[column]
            right = permuted[entity][column].reindex(left.index)
            if not np.array_equal(left.to_numpy(), right.to_numpy()):
                permutation_mismatches.setdefault(entity, []).append(column)
            if column not in stored[entity].columns:
                stored_columns_missing.setdefault(entity, []).append(column)
                continue
            kept = stored[entity][column].reindex(left.index)
            if column in rewritten_later:
                # Not compared, but said where the store still holds the
                # recompute: a later writer whose rows the scope does not keep
                # (copies only, say) leaves these rows as the stage wrote them.
                rewritten.setdefault(entity, {})[column] = list(rewritten_later[column])
                if _equal_where_comparable(left, kept):
                    rewritten_still_equal.setdefault(entity, []).append(column)
                continue
            if np.array_equal(
                left.to_numpy(), kept.to_numpy().astype(left.to_numpy().dtype)
            ):
                continue
            if (entity, column) == ("person", APPRENTICE_OUTPUT) and (
                _apprentice_walk_holds(
                    person,
                    stored["person"][column]
                    .reindex(person["person_id"].to_numpy())
                    .to_numpy(dtype=bool),
                    person_weights=person["person_household_id"]
                    .map(weight_by_household)
                    .to_numpy(dtype=float),
                    rate=contract.rate(APPRENTICE_RATE_KEY, contract.build_year),
                    clone_index=_clones_on(clone_by_id["person"], person["person_id"]),
                )
            ):
                held_to_tolerance.setdefault(entity, []).append(column)
                continue
            stored_mismatches.setdefault(entity, []).append(column)
    receipt: dict[str, object] = {
        "check": "uk_e4_identity_stability",
        "permutation_seed": permutation_seed,
        "identical_under_permutation": not permutation_mismatches,
        "matches_stored_columns": not stored_mismatches and not stored_columns_missing,
        "permutation_mismatches": permutation_mismatches,
        "stored_mismatches": stored_mismatches,
        "stored_columns_missing": stored_columns_missing,
        "rewritten_later": rewritten,
        "rewritten_later_still_equal": rewritten_still_equal,
        "held_to_tolerance": held_to_tolerance,
        "tolerance_policy": (
            "permutation: bitwise for every column; stored columns: bitwise, "
            "except a column a stage after its own declares writing, which is "
            "not compared (rewritten_later names the stages, and "
            "rewritten_later_still_equal the columns the store still holds "
            "bitwise), and is_apprentice, which where it differs is held to "
            "its walk within each geographic clone on the "
            "restored stage-time weights (they are the stage's to rounding): "
            "in each clone the stored flags must be exactly the clone's "
            "eligible employees whose keyed uniform lies at or below the "
            "largest flagged one's, and their weight must lie as near the "
            "clone's target as the recompute's, to "
            f"a relative {_APPRENTICE_WALK_RELATIVE_TOLERANCE:g} of the weight "
            "of the clone's people aged 21 to 24 (held_to_tolerance names it "
            "then); "
            "brma: bitwise, area_brma's, Great Britain's read off the stored "
            "drawn areas through the area-to-BRMA layer and Northern Ireland's "
            "drawn on LHA_category materialized on the frame area_brma read as "
            "far as the artifact restores it (lha_category_scope); "
            "spi_copy_areas rewrites it on the rows the SPI support channel "
            "copied alone, and high_value_home_support on its own copies "
            "alone, which the scope drops, so both rewrites are taken back "
            "(a scoped frame keeping such a row is refused); "
            "the childcare take-up columns: bitwise, frs_take_up's, since "
            "childcare_copy_take_up re-draws them on copies alone, which the "
            "scope drops, so its rewrite is taken back too (a scoped frame "
            "keeping a copy is refused)"
        ),
        "columns_by_entity": {
            entity: list(values.columns) for entity, values in original.items()
        },
        "entity_row_counts": {
            entity: int(len(frame.table(entity))) for entity in frame.entities
        },
    }
    if lha_scope is not None:
        receipt["lha_category_scope"] = lha_scope
    return receipt


def _equal_where_comparable(recomputed: pd.Series, stored: pd.Series) -> bool:
    """Whether ``stored`` holds ``recomputed`` bitwise, False where the
    stored column cannot be read as the recompute's dtype: a later stage's
    writes need not keep it."""

    try:
        kept = stored.to_numpy().astype(recomputed.to_numpy().dtype)
    except (TypeError, ValueError):
        return False
    return bool(np.array_equal(recomputed.to_numpy(), kept))


def _brma_stage_lha_category(
    frame,
    *,
    engine,
    drawn: Mapping[str, pd.DataFrame],
    reversed_stages: Sequence[str],
) -> tuple[object, dict[str, object]]:
    """LHA_category materialized on the frame the BRMA stage read.

    The stage materialized it on its own input (``UKAreaBRMAStageTransform``,
    one call over the whole frame, as frs_brma's), which carried no column a
    later stage first writes and the flags E4's earlier stages drew; only
    its Northern Ireland units read it. policyengine-uk's LHA_category reads
    both: its bedrooms and its shared-accommodation test read which family
    counts the household's non-dependants (``uc_non_dependants_counted``),
    which reads ``claims_universal_credit``, would_claim_uc or a claim at
    legacy closure; later stages rewrite would_claim_uc, and
    ``uc_legacy_closure_take_up`` first writes the closure claim's input. So
    the engine reads ``frame`` without the columns first written after the
    BRMA stage (``_columns_first_written_after``), with every column an E4
    stage before it wrote and a later stage declares rewriting put back from
    the recompute (``drawn``, keyed by entity id). A column a later stage
    declares rewriting that the artifact cannot restore stays as stored; the
    scope names each with the stages that rewrite it, salary_sacrifice among
    them, whose reversal takes back only the records it converted.
    """

    from microcosm.build.uk_runtime.national_frame import (
        uk_household_weight_kind,
        uk_national_frame,
    )

    first_later = _columns_first_written_after(_BRMA_STAGE)
    # The salary-sacrifice reversal takes back only the converted records' pay
    # and contributions, not what the stage wrote on the others, so the
    # columns it writes count as rewritten here and are named if carried.
    rewritten = _rewritten_after(
        _BRMA_STAGE,
        reversed_stages=tuple(
            stage for stage in reversed_stages if stage != _SALARY_SACRIFICE_STAGE
        ),
    )
    last_writer = _last_writers(at_or_before=_BRMA_STAGE)
    id_columns = {"person": "person_id", "benunit": "benunit_id"}
    id_columns["household"] = "household_id"
    tables: dict[str, pd.DataFrame] = {}
    dropped: set[str] = set()
    restored: list[str] = []
    for entity, id_column in id_columns.items():
        table = frame.table(entity)
        drop = [column for column in table.columns if column in first_later]
        dropped.update(drop)
        table = table.drop(columns=drop)
        ids = table[id_column].to_numpy()
        for column in drawn[entity].columns:
            if (
                column in rewritten
                and column in table.columns
                and last_writer.get(column) in _E4_STAGES
            ):
                table[column] = drawn[entity][column].reindex(ids).to_numpy()
                restored.append(column)
        tables[entity] = table
    carried = {
        column: list(stages)
        for column, stages in sorted(rewritten.items())
        if column not in restored
        and any(column in table.columns for table in tables.values())
    }
    staged = uk_national_frame(
        person=tables["person"],
        benunit=tables["benunit"],
        household=tables["household"],
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )
    lha_category = engine.materialize(
        _engine_safe_frame(staged), ("LHA_category",), uk_time_period(frame)
    )["LHA_category"]
    scope = {
        "stage": _BRMA_STAGE,
        "columns_first_written_later": len(dropped),
        "restored_from_the_recompute": sorted(restored),
        "carried_as_stored": carried,
    }
    return lha_category, scope


def _apprentice_walk_holds(
    person: pd.DataFrame,
    flags: np.ndarray,
    *,
    person_weights: np.ndarray,
    rate: float,
    clone_index: np.ndarray | None = None,
) -> bool:
    """Whether stored ``is_apprentice`` flags are the stage's walk, to rounding.

    ``frs_person_draws`` flags the employees aged 21 to 24 outside full-time
    education (``APPRENTICE_EXCLUDED_FLAG``) of each geographic clone
    (``clone_index``, aligned with ``person``; everyone in one clone when not
    given) in the order of their identity-keyed uniform until their weight
    lies nearest ``rate`` times the weight of the clone's people aged 21 to
    24 (``derive_is_apprentice``). ``person_weights`` are
    each person's household weight restored to the stage's to rounding
    (``_frame_as_draw_stages_saw``), so where a clone's target lies within
    rounding of the midpoint between two consecutive prefixes of its walk a
    recompute can flag one person more or fewer than the stage did. The
    stored flags hold where, in every clone, they are exactly the clone's
    eligible employees whose uniform lies at or below the largest flagged
    one's, and their weight lies as near the clone's target as the
    recompute's, to :data:`_APPRENTICE_WALK_RELATIVE_TOLERANCE` of the weight
    of the clone's people aged 21 to 24.
    """

    from microcosm.build.uk_runtime.frs_person_draws import (
        APPRENTICE_EMPLOYEE_STATUSES,
        APPRENTICE_EXCLUDED_FLAG,
        APPRENTICE_MAX_AGE_EXCLUSIVE,
        APPRENTICE_MIN_AGE,
        APPRENTICE_OUTPUT,
        _clone_rows,
        _draws,
        _nearest_target_threshold,
    )

    flags = np.asarray(flags, dtype=bool)
    weights = np.asarray(person_weights, dtype=float)
    age = pd.to_numeric(person["age"], errors="coerce").to_numpy(dtype=float)
    in_ages = (age >= APPRENTICE_MIN_AGE) & (age < APPRENTICE_MAX_AGE_EXCLUSIVE)
    # The stage's eligible employees, without a full-time student among them.
    eligible = (
        in_ages
        & person["employment_status"]
        .astype(str)
        .isin(APPRENTICE_EMPLOYEE_STATUSES)
        .to_numpy()
        & ~person[APPRENTICE_EXCLUDED_FLAG].to_numpy(dtype=bool)
    )
    uniforms = _draws(person["person_id"].to_numpy(), APPRENTICE_OUTPUT)
    if (flags & ~eligible).any():
        return False
    for rows in _clone_rows(clone_index, len(person)):
        clone_flags = flags & rows
        clone_eligible = eligible & rows
        if clone_flags.any() and not np.array_equal(
            clone_flags, clone_eligible & (uniforms <= uniforms[clone_flags].max())
        ):
            return False
        population = float(weights[in_ages & rows].sum())
        target = float(rate) * population
        threshold = _nearest_target_threshold(
            target, draws=uniforms[clone_eligible], weights=weights[clone_eligible]
        )
        walked = float(weights[clone_eligible & (uniforms < threshold)].sum())
        stored = float(weights[clone_flags].sum())
        if not abs(stored - target) <= (
            abs(walked - target) + _APPRENTICE_WALK_RELATIVE_TOLERANCE * population
        ):
            return False
    return True


def _clone_index_by_id(frame, entity: str) -> pd.Series | None:
    """Each ``entity`` row's geographic clone, by its id, as frs_take_up and
    frs_person_draws read it (``geographic_clone_indices``), or None on a
    frame without the clone index (one clone)."""

    indices = geographic_clone_indices(frame, entity)
    if indices is None:
        return None
    return pd.Series(indices, index=frame.table(entity)[f"{entity}_id"].to_numpy())


def _clones_on(clone_by_id: pd.Series | None, ids: pd.Series) -> np.ndarray | None:
    """``clone_by_id`` on the rows ``ids`` name, in their order, or None."""

    if clone_by_id is None:
        return None
    return clone_by_id.loc[ids.to_numpy()].to_numpy()


def e5_identity_receipt(
    frame,
    *,
    regional_resource: Mapping[str, object] | None = None,
    permutation_seed: int,
    rewritten_later: Mapping[str, Sequence[str]] | None = None,
    reversed_stages: Sequence[str] | None = None,
    denominator: str | None = None,
    area_home_values_resources: UKAreaHomeValuesResources | None = None,
) -> dict[str, object]:
    """Receipt E5 deterministic layers under row permutation by entity id.

    The regional property uprating is recomputed as its stage runs, dividing
    by the column the packaged stage declares (``denominator``, by default
    ``_declared_uprating_denominator()``). Dividing by
    ``main_residence_value``, the stage leaves its values at the factor's
    fixed point, so re-applying it to the stored values gives them back.
    Dividing by the WAS chain's kept draw, ``main_residence_value_rank_basis``
    (microcosm#931), it does not: the factor reads a column the stage does
    not rewrite. Its input is then the area home values' output, a layer of
    ``was_wealth`` keyed on the household id (``area_home_values``, G8), so
    the main residence is recomputed from the kept draw through both: an
    England and Wales owner's draw read off its constituency's knots
    (``area_home_values_resources``, the committed ones by default) at its
    weighted mid-rank within its FRS region at the frame's household
    weights, divided by its region's factor and uprated by it; every other
    owner's draw uprated. Both read ``regional_resource``, as the WAS stage
    and the uprating declare the one regional reference. The property total
    the stage scales was drawn later in the WAS chain, on the localised
    value, so it is not recomputed; ``not_recomputed`` names it, and both
    columns on a frame that keeps them without the kept draw (a release,
    whose boundary drops it).

    A column a stage after its own declares writing, in the packaged manifest
    (``rewritten_later``, by default ``_later_writers`` over the E5 stages,
    the stages in ``reversed_stages`` excepted: by default
    ``_E5_SCOPE_REVERSALS``, those whose rewrite ``_frame_as_stage_saw``
    takes back and ``high_value_home_support``), may hold the later stage's
    value, so it is not compared with the store and the receipt names the
    stages that wrote it: ``student_loans`` re-splits each household's
    student loan balance after ``was_wealth`` allocated it.
    ``high_value_home_support`` reads the main residence again, and moves
    the property total with it, on its own copies alone, where their
    constituency changed (microcosm#1815); the scope drops every such copy,
    so its rewrite is taken back and both columns are compared. A frame
    that keeps one of its copies while taking that rewrite back is refused
    (``_require_no_high_value_copies``).

    A frame that leaves no recomputed column to compare with the store (one
    the artifact lacks, one a later stage rewrites, or none recomputed at
    all, as on a release, whose boundary drops the uprating's declared
    denominator) is refused, as e7 refuses an artifact without its layer: a
    receipt that compared nothing must not pass. The refusal names the
    columns and why each is not compared, never a value.
    """

    resource = regional_resource or load_regional_land_values_resource()
    denominator = (
        _declared_uprating_denominator() if denominator is None else denominator
    )
    if denominator not in UK_REGIONAL_PROPERTY_DENOMINATORS:
        raise ValueError(
            "E5 recomputes the regional property uprating dividing by one of "
            f"{list(UK_REGIONAL_PROPERTY_DENOMINATORS)}, as the stage does."
        )
    uprating_columns = {"region", "main_residence_value", "property_wealth"}
    not_recomputed: dict[str, dict[str, str]] = {}
    if denominator == RANK_BASIS_COLUMN and uprating_columns <= set(
        frame.table("household").columns
    ):
        not_recomputed["household"] = (
            {
                "property_wealth": (
                    "drawn by the WAS chain on the localised main residence and "
                    "scaled by the uprating's factor; the artifact keeps no "
                    "value it was drawn from"
                )
            }
            if RANK_BASIS_COLUMN in frame.table("household").columns
            else {
                column: (
                    f"the artifact does not keep {RANK_BASIS_COLUMN}, the "
                    "denominator the regional property uprating declares (the "
                    "release boundary drops it)"
                )
                for column in ("main_residence_value", "property_wealth")
            }
        )
    area_resources = None
    if (
        denominator == RANK_BASIS_COLUMN
        and RANK_BASIS_COLUMN in frame.table("household").columns
    ):
        area_resources = replace(
            area_home_values_resources or load_committed_area_home_values_resources(),
            regional_reference=resource,
        )

    def recompute(
        person_t, benunit_t, household_t, household_weights
    ) -> dict[str, pd.DataFrame]:
        del benunit_t
        household = copy_for_pandas_writes(household_t)
        person = pd.DataFrame(index=person_t["person_id"].to_numpy())
        household_out = pd.DataFrame(index=household_t["household_id"].to_numpy())
        if {"corporate_wealth_excl_isa", "stocks_and_shares_isa"} <= set(
            household.columns
        ):
            household_out["corporate_wealth"] = household[
                "corporate_wealth_excl_isa"
            ].to_numpy(dtype=float) + household["stocks_and_shares_isa"].to_numpy(
                dtype=float
            )
            with fragmentation_warnings_silenced():
                household["corporate_wealth"] = household_out[
                    "corporate_wealth"
                ].to_numpy()
        if area_resources is not None and uprating_columns <= set(household.columns):
            household_out["main_residence_value"] = _area_home_values_uprated(
                household,
                household_weights,
                resource=resource,
                resources=area_resources,
            )
        elif denominator != RANK_BASIS_COLUMN and uprating_columns <= set(
            household.columns
        ):
            uprated = uprate_household_property_by_region(
                household, resource, denominator_column=denominator
            )
            household_out["main_residence_value"] = uprated[
                "main_residence_value"
            ].to_numpy()
            household_out["property_wealth"] = uprated["property_wealth"].to_numpy()
        if "student_loan_balance" in household.columns:
            person["student_loan_balance"] = allocate_student_loan_balance_to_people(
                household_balances=household["student_loan_balance"],
                household_ids=household["household_id"],
                person=person_t,
            )
        elif {"student_loan_balance", "person_household_id"} <= set(person_t.columns):
            # The stage consumed the household-level balance; the allocation
            # conserves mass, so the household balance is reconstructible as
            # the per-household sum of the person column, and the waterfall
            # can be re-run from it. Sums and proportional splits are float
            # arithmetic, so this layer is compared at fp tolerance rather
            # than bitwise (the math, not the summation order, is the
            # contract).
            canonical = person_t.sort_values("person_id")
            reconstructed = (
                pd.Series(
                    canonical["student_loan_balance"].to_numpy(dtype=float),
                    index=canonical["person_household_id"].to_numpy(),
                )
                .groupby(level=0)
                .sum()
            )
            balances = (
                reconstructed.reindex(household_t["household_id"].to_numpy())
                .fillna(0.0)
                .to_numpy()
            )
            person["student_loan_balance"] = allocate_student_loan_balance_to_people(
                household_balances=pd.Series(balances),
                household_ids=household_t["household_id"],
                person=person_t,
            )
        return {"household": household_out, "person": person}

    # The caller scopes the frame to the population the wealth and uprating
    # stages saw (``_frame_as_stage_saw``): the SPI support rows run before
    # them and are imputed there, while the high-value home copies and the
    # CGT layers are stacked later, and folding them back gives the rows the
    # weights the area home values ranked at, to rounding.
    person = frame.table("person")
    benunit = frame.table("benunit")
    household = frame.table("household")
    household_weights = np.asarray(frame.weights_for("household").values, dtype=float)
    original = recompute(person, benunit, household, household_weights)
    rng = np.random.default_rng(permutation_seed)
    person_order = rng.permutation(len(person))
    benunit_order = rng.permutation(len(benunit))
    household_order = rng.permutation(len(household))
    permuted = recompute(
        person.iloc[person_order].reset_index(drop=True),
        benunit.iloc[benunit_order].reset_index(drop=True),
        household.iloc[household_order].reset_index(drop=True),
        household_weights[household_order],
    )
    # Permutation comparison is bitwise for the uprating layer (its factor
    # is computed order-independently, and the area home values' rank too).
    # The stored-column cross-check re-applies uprating to already-uprated
    # values, or recomputes the main residence from the kept draw at the
    # restored weights: the fixed point holds exactly only in exact
    # arithmetic, and the restored weights are the stage's to rounding, so
    # one rounding generation of tolerance applies there, as it does to the
    # waterfall re-allocation (sums and proportional splits are float
    # arithmetic).
    tolerances = {("person", "student_loan_balance"): (1e-12, 1e-6)}
    stored_tolerances = {
        ("household", "main_residence_value"): (1e-12, 1e-6),
        ("household", "property_wealth"): (1e-12, 1e-6),
        ("person", "student_loan_balance"): (1e-12, 1e-6),
    }
    if reversed_stages is None:
        reversed_stages = _E5_SCOPE_REVERSALS
    if _HIGH_VALUE_STAGE in reversed_stages:
        _require_no_high_value_copies(
            household,
            receipt="E5",
            compares="the main residence and the property total",
            scope="_frame_as_stage_saw",
        )
    if rewritten_later is None:
        rewritten_later = _later_writers(
            [column for values in original.values() for column in values.columns],
            checked_stages=_E5_STAGES,
            reversed_stages=reversed_stages,
        )
    mismatches: dict[str, list[str]] = {}
    stored_mismatches: dict[str, list[str]] = {}
    rewritten: dict[str, dict[str, list[str]]] = {}
    compared: dict[str, list[str]] = {}
    absent: list[str] = []
    stored_tables = {"household": household, "person": person}
    for entity, values in original.items():
        for column in values.columns:
            rtol, atol = tolerances.get((entity, column), (0.0, 0.0))
            left = values[column]
            right = permuted[entity][column].reindex(left.index)
            if not np.allclose(
                left.to_numpy(dtype=float),
                right.to_numpy(dtype=float),
                rtol=rtol,
                atol=atol,
            ):
                mismatches.setdefault(entity, []).append(column)
            stored_table = stored_tables[entity]
            if column in stored_table.columns and column in rewritten_later:
                rewritten.setdefault(entity, {})[column] = list(rewritten_later[column])
            elif column in stored_table.columns:
                compared.setdefault(entity, []).append(column)
                stored_rtol, stored_atol = stored_tolerances.get(
                    (entity, column), (rtol, atol)
                )
                if not np.allclose(
                    left.to_numpy(dtype=float),
                    stored_table[column].to_numpy(dtype=float),
                    rtol=stored_rtol,
                    atol=stored_atol,
                ):
                    stored_mismatches.setdefault(entity, []).append(column)
            else:
                absent.append(f"{entity}.{column}")
    if not compared:
        raise ValueError(
            _e5_nothing_compared(
                absent=absent, rewritten=rewritten, not_recomputed=not_recomputed
            )
        )
    return {
        "check": "uk_e5_identity_stability",
        "permutation_seed": permutation_seed,
        "identical_under_permutation": not mismatches,
        "permutation_mismatches": mismatches,
        "matches_stored_columns": not stored_mismatches,
        "stored_column_mismatches": stored_mismatches,
        "stored_columns_compared": {
            entity: sorted(columns) for entity, columns in compared.items()
        },
        "rewritten_later": rewritten,
        "uprating_denominator": denominator,
        "not_recomputed": not_recomputed,
        "tolerance_policy": (
            "permutation: bitwise for the regional-uprating rewrite "
            "(order-independent factor, and the area home values' "
            "order-independent rank where the uprating divides by their kept "
            "draw), rtol 1e-12 / atol 1e-6 GBP for the waterfall "
            "re-allocation; stored-column cross-check: rtol 1e-12 / atol 1e-6 "
            "GBP for both layers (re-applying uprating to the uprated fixed "
            "point, ranking at weights the scoping restores to rounding and "
            "re-summing allocations each cost one float rounding generation), "
            "except a column a stage after its own declares writing, which is "
            "not compared (rewritten_later names the stages), and a column "
            "the artifact cannot recompute (not_recomputed names it); a frame "
            "that leaves no column to compare is refused "
            "(stored_columns_compared names those compared); "
            "corporate_wealth fold not reconstructible from the artifact "
            "(components consumed) - unit-tested only"
        ),
        "columns_by_entity": {
            entity: list(values.columns) for entity, values in original.items()
        },
        "qrf_draw_columns_scope": (
            "excluded: seeded-stream QRF draws are covered by twin-build "
            "determinism rather than identity-keyed row permutation"
        ),
    }


def _e5_nothing_compared(
    *,
    absent: Sequence[str],
    rewritten: Mapping[str, Mapping[str, Sequence[str]]],
    not_recomputed: Mapping[str, Mapping[str, str]],
) -> str:
    """E5's refusal of a frame it compares no stored column on: each column
    it recomputed and why it is not compared, and each it could not
    recompute, by name."""

    def named(columns: Sequence[str]) -> str:
        return ", ".join(sorted(columns)) or "none"

    later = [
        f"{entity}.{column} ({', '.join(stages)})"
        for entity, columns in rewritten.items()
        for column, stages in columns.items()
    ]
    skipped = [
        f"{entity}.{column}"
        for entity, columns in not_recomputed.items()
        for column in columns
    ]
    return (
        "e5 identity receipt: the frame leaves E5 no recomputed column to "
        "compare with the store, so a pass would certify nothing; e7 refuses "
        "an artifact without its layer for the same reason. Recomputed but "
        f"absent from the store: {named(absent)}. Rewritten by a later stage: "
        f"{named(later)}. Not recomputed: {named(skipped)}. Run the check on "
        "a frame that keeps a column the wealth stages wrote and no later "
        "stage rewrites, such as the spine."
    )


#: The stage E5 recomputes the regional property uprating of.
_UPRATING_STAGE = "regional_property_uprating"


def _declared_uprating_denominator() -> str:
    """The column the packaged regional property uprating's factor divides
    by, read off its stage as the stage reads it
    (``regional_uprating.declared_regional_reference_denominator``)."""

    from microcosm.build.source_manifest import SourceStageSpec

    (stage,) = [
        stage for stage in _source_stage_roster() if stage["stage"] == _UPRATING_STAGE
    ]
    return declared_regional_reference_denominator(SourceStageSpec.from_mapping(stage))


def _area_home_values_uprated(
    household: pd.DataFrame,
    household_weights: np.ndarray,
    *,
    resource: Mapping[str, object],
    resources: UKAreaHomeValuesResources,
) -> np.ndarray:
    """Each household's main residence as the WAS chain's area home values
    and then the regional property uprating, dividing by their kept draw,
    leave it (microcosm#931), recomputed from that draw at
    ``household_weights``, in ``household``'s row order."""

    localised = localise_area_home_values(
        household,
        household_weights,
        household[RANK_BASIS_COLUMN].to_numpy(dtype=float),
        resources=resources,
    )
    staged = copy_for_pandas_writes(household)
    with fragmentation_warnings_silenced():
        staged["main_residence_value"] = localised.value
    uprated = uprate_household_property_by_region(
        staged, resource, denominator_column=RANK_BASIS_COLUMN
    )
    return uprated["main_residence_value"].to_numpy(dtype=float)


def e6_identity_receipt(
    frame,
    *,
    permutation_seed: int,
) -> dict[str, object]:
    """Receipt E6 deterministic layers under row permutation by entity id.

    Covered: the domestic-energy fold (elec + gas), the rail_usage ratio,
    petrol/diesel zeroing idempotence for non-fuel households, and the NHS
    age-gender person allocation recomputed from the committed resource.
    The production contract is stage-time-age-derived: ``age_tail`` now runs
    immediately after ``frs_spine``, so ``etb_services`` allocates NHS use on
    the disaggregated age surface. Stored NHS columns are therefore checked
    against final age without reconstructing the former top code.
    The QRF chain draws and the NEED raking outcome are covered by
    twin-build determinism and the aggregate_admin NEED-margin receipt
    respectively (raking inputs are consumed by the stage and are not
    reconstructible from the artifact).
    """

    from microcosm.build.uk_runtime.etb_services import (
        allocate_nhs_by_age_gender,
        load_etb_services_anchors,
        rail_fare_index_denominator_key,
    )

    rail_fare_index = float(
        load_etb_services_anchors()[rail_fare_index_denominator_key()]["value"]
    )

    def recompute(person_t, benunit_t, household_t) -> dict[str, pd.DataFrame]:
        del benunit_t
        household = household_t
        household_out = pd.DataFrame(index=household_t["household_id"].to_numpy())
        person_out = pd.DataFrame(index=person_t["person_id"].to_numpy())
        if {"electricity_consumption", "gas_consumption"} <= set(household.columns):
            household_out["domestic_energy_consumption"] = household[
                "electricity_consumption"
            ].to_numpy(dtype=float) + household["gas_consumption"].to_numpy(dtype=float)
        if "rail_subsidy_spending" in household.columns:
            household_out["rail_usage"] = (
                household["rail_subsidy_spending"].to_numpy(dtype=float)
                / rail_fare_index
            )
        if {"has_fuel_consumption", "petrol_spending", "diesel_spending"} <= set(
            household.columns
        ):
            no_fuel = household["has_fuel_consumption"].to_numpy(dtype=float) == 0.0
            for column in ("petrol_spending", "diesel_spending"):
                household_out[column] = np.where(
                    no_fuel, 0.0, household[column].to_numpy(dtype=float)
                )
        if {"age", "gender"} <= set(person_t.columns):
            nhs_person = copy_for_pandas_writes(person_t)
            nhs_person["age"] = (
                pd.to_numeric(nhs_person["age"], errors="coerce")
                .fillna(0)
                .to_numpy(dtype=float)
            )
            nhs = allocate_nhs_by_age_gender(
                nhs_person,
                household_weights=household["household_weight"].to_numpy(dtype=float),
                household=household,
                nhs_table=None,
            )
            for column in nhs.columns:
                person_out[column] = nhs[column].to_numpy(dtype=float)
        return {"household": household_out, "person": person_out}

    person = frame.table("person")
    benunit = frame.table("benunit")
    household = copy_for_pandas_writes(frame.table("household"))
    with fragmentation_warnings_silenced():
        household["household_weight"] = frame.weights_for("household").values
    # Scope to the rows the E6 stages actually saw, and restore the grossing
    # scale they saw them at. Every stacking stage that runs after E6 copies
    # its source row's consumption/services values onto the new rows, so those
    # rows are the later stage's receipt surface, not E6's; and every later
    # stage that redistributes mass leaves these rows carrying a fraction of
    # the weight E6 normalized against. The SPI support rows (and their band
    # donors) are stacked before E6 and imputed there, so they stay in scope at
    # their allocated mass. The CGT support split and the clone are stacked
    # after: their created rows (copies and clones) are dropped and their mass
    # is folded back - the clone's by pair (equal halves before the #970
    # anchor, pair-conserving afterwards) and the split's by family onto the
    # root - so the surviving rows carry the pre-split weights E6 saw.
    later_flags = _flags_stacked_after(_E6_FIRST_STAGE, household)
    if later_flags:
        household["household_weight"] = _pre_split_household_weights(frame)
        spine_mask = ~household[later_flags].astype(bool).any(axis=1)
        household = household.loc[spine_mask].reset_index(drop=True)
        spine_household_ids = set(household["household_id"].tolist())
        person = person.loc[
            person["person_household_id"].isin(spine_household_ids)
        ].reset_index(drop=True)
        applied = tuple(
            _MASS_STAGE_BY_FLAG[flag]
            for flag in later_flags
            if flag in _MASS_STAGE_BY_FLAG
        )
        household["household_weight"] = household["household_weight"].to_numpy(
            dtype=float
        ) / _stage_time_weight_divisor(after_stages=applied)
    original = recompute(person, benunit, household)
    rng = np.random.default_rng(permutation_seed)
    permuted = recompute(
        person.iloc[rng.permutation(len(person))].reset_index(drop=True),
        benunit.iloc[rng.permutation(len(benunit))].reset_index(drop=True),
        household.iloc[rng.permutation(len(household))].reset_index(drop=True),
    )
    # The fold, ratio, and zeroing layers are order-independent elementwise
    # arithmetic on stored columns: bitwise under permutation and against
    # the store. The NHS layer's cell normalization sums weights per
    # (age-band, gender) cell, so permutation changes float summation
    # order: one rounding generation of tolerance applies, and the same
    # tolerance covers the stored cross-check.
    nhs_columns = tuple(original["person"].columns)
    tolerances = {("person", column): (1e-12, 1e-9) for column in nhs_columns}
    stored_tolerances = dict(tolerances)
    mismatches: dict[str, list[str]] = {}
    stored_mismatches: dict[str, list[str]] = {}
    stored_tables = {"household": household, "person": person}
    for entity, values in original.items():
        for column in values.columns:
            rtol, atol = tolerances.get((entity, column), (0.0, 0.0))
            left = values[column]
            right = permuted[entity][column].reindex(left.index)
            if not np.allclose(
                left.to_numpy(dtype=float),
                right.to_numpy(dtype=float),
                rtol=rtol,
                atol=atol,
            ):
                mismatches.setdefault(entity, []).append(column)
            stored_table = stored_tables[entity]
            if column in stored_table.columns:
                stored_rtol, stored_atol = stored_tolerances.get(
                    (entity, column), (rtol, atol)
                )
                if not np.allclose(
                    left.to_numpy(dtype=float),
                    stored_table[column].to_numpy(dtype=float),
                    rtol=stored_rtol,
                    atol=stored_atol,
                ):
                    stored_mismatches.setdefault(entity, []).append(column)
    return {
        "check": "uk_e6_identity_stability",
        "permutation_seed": permutation_seed,
        "nhs_age_basis": "stage_time_disaggregated",
        "identical_under_permutation": not mismatches,
        "permutation_mismatches": mismatches,
        "matches_stored_columns": not stored_mismatches,
        "stored_column_mismatches": stored_mismatches,
        "tolerance_policy": (
            "permutation and stored-column: bitwise for the domestic-energy "
            "fold, the rail_usage ratio, and petrol/diesel zeroing "
            "(order-independent elementwise arithmetic); rtol 1e-12 / "
            "atol 1e-9 for the NHS allocation (cell weight sums cost one "
            "float rounding generation under reordering)"
        ),
        "columns_by_entity": {
            entity: list(values.columns) for entity, values in original.items()
        },
        "qrf_draw_columns_scope": (
            "excluded: seeded-stream QRF draws are covered by twin-build "
            "determinism; the NEED raking outcome is covered by the "
            "aggregate_admin NEED-margin receipt (raking inputs are "
            "consumed by the stage and not reconstructible from the "
            "artifact)"
        ),
    }


def e7_identity_receipt(
    frame,
    *,
    permutation_seed: int,
) -> dict[str, object]:
    """Receipt E7 deterministic layers under row permutation by entity id.

    Covered: the support-channel labelling the SPI stack introduces — each
    entity's channel and clone index, and the propagation of a household's
    channel down to its persons and benefit units — and the composite source
    key. These are pure functions of the synthetic flag, the entity ids and
    each household's source year and source id, so they are bitwise both
    under permutation and against the store. The labelling is the layer E7
    actually contributes to the artifact; the source key, which E7 wrote
    before, is written by the clone-first spine's ``geographic_expand`` stage
    (microcosm#931), and the receipt still checks it.

    Not covered here, and deliberately so:

    * the stage-1/stage-2 QRF fits, which twin-build
      determinism covers — the e6 and e8 precedent for QRF surfaces;
    * the ``employer_pension_contributions = 3 * employee_pension_contributions``
      derive, which is a genuine E7 deterministic layer but which E8's
      salary_sacrifice rewrites in place afterwards. Measured on the E8
      roster the relation survives on only 95.9% of survey-channel persons,
      so the stage-time relation is not reconstructible from the final
      artifact. That is the #721 rewrites-provenance class, not a defect, and
      asserting it here would fail for the wrong reason.
    """

    def recompute(person_t, benunit_t, household_t) -> dict[str, pd.DataFrame]:
        household_out = pd.DataFrame(index=household_t["household_id"].to_numpy())
        person_out = pd.DataFrame(index=person_t["person_id"].to_numpy())
        benunit_out = pd.DataFrame(index=benunit_t["benunit_id"].to_numpy())

        # An artifact without the synthetic flag carries no E7 layer, so
        # there is nothing this receipt could certify about it. Returning an
        # empty receipt here would report a vacuous pass — the mismatch loops
        # never run over an empty recomputation — which is the one outcome a
        # receipt must never produce. Refuse instead.
        if "household_is_spi_synthetic" not in household_t.columns:
            raise ValueError(
                "e7 identity receipt: the artifact carries no "
                "household_is_spi_synthetic column, so the E7 support-channel "
                "layer is absent and there is nothing to receipt. Run the "
                "check against an artifact built with the SPI channel, or "
                "drop --check e7 for this artifact."
            )
        synthetic = household_t["household_is_spi_synthetic"].astype(bool).to_numpy()
        channel = np.where(synthetic, "spi", "frs")
        household_out["household_support_channel"] = channel
        # The SPI support copy sits at clone index 1 and the income band donors,
        # which carry the same synthetic flag, at their own index; a frame built
        # before the donor stage carries no donor flag and no donors.
        donor = (
            household_t[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR].astype(bool).to_numpy()
            if HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR in household_t.columns
            else np.zeros(len(household_t), dtype=bool)
        )
        household_out["household_support_clone_index"] = np.where(
            synthetic, np.where(donor, SPI_INCOME_BAND_DONOR_CLONE_INDEX, 1), 0
        )

        missing_keys = {"source_year", "source_household_id"} - set(household_t.columns)
        if missing_keys:
            raise ValueError(
                "e7 identity receipt: the artifact carries the synthetic flag "
                f"but not {sorted(missing_keys)}; the source key cannot be "
                "recomputed, and skipping it would silently shrink the "
                "receipt's coverage."
            )
        household_out["source_household_key"] = [
            f"{int(year)}:{int(source)}"
            for year, source in zip(
                household_t["source_year"].to_numpy(),
                household_t["source_household_id"].to_numpy(),
                strict=True,
            )
        ]

        # The channel is a household property; persons and benefit units
        # inherit it through membership, never redraw it.
        by_household = pd.Series(channel, index=household_t["household_id"].to_numpy())
        person_channel = (
            person_t["person_household_id"].map(by_household).to_numpy(dtype=object)
        )
        person_out["person_support_channel"] = person_channel
        by_benunit = pd.Series(
            person_channel, index=person_t["person_benunit_id"].to_numpy()
        )
        by_benunit = by_benunit[~by_benunit.index.duplicated(keep="first")]
        benunit_out["benunit_support_channel"] = (
            benunit_t["benunit_id"].map(by_benunit).to_numpy(dtype=object)
        )
        return {
            "household": household_out,
            "person": person_out,
            "benunit": benunit_out,
        }

    person = frame.table("person")
    benunit = frame.table("benunit")
    household = frame.table("household")

    original = recompute(person, benunit, household)
    rng = np.random.default_rng(permutation_seed)
    permuted = recompute(
        person.iloc[rng.permutation(len(person))].reset_index(drop=True),
        benunit.iloc[rng.permutation(len(benunit))].reset_index(drop=True),
        household.iloc[rng.permutation(len(household))].reset_index(drop=True),
    )

    stored_tables = {
        "person": person.set_index("person_id"),
        "benunit": benunit.set_index("benunit_id"),
        "household": household.set_index("household_id"),
    }
    mismatches: dict[str, list[str]] = {}
    stored_mismatches: dict[str, list[str]] = {}
    # Labels and integer indices: bitwise on both surfaces, no tolerance.
    for entity, values in original.items():
        for column in values.columns:
            left = values[column]
            right = permuted[entity][column].reindex(left.index)
            if not np.array_equal(
                left.to_numpy().astype(str), right.to_numpy().astype(str)
            ):
                mismatches.setdefault(entity, []).append(column)
            stored_table = stored_tables[entity]
            if column not in stored_table.columns:
                # The store not carrying a column this receipt certifies is a
                # failed comparison, not a narrower one.
                stored_mismatches.setdefault(entity, []).append(column)
            else:
                kept = stored_table[column].reindex(left.index)
                if not np.array_equal(
                    left.to_numpy().astype(str), kept.to_numpy().astype(str)
                ):
                    stored_mismatches.setdefault(entity, []).append(column)
    return {
        "check": "uk_e7_identity_stability",
        "permutation_seed": permutation_seed,
        "columns_compared": {
            entity: sorted(values.columns) for entity, values in original.items()
        },
        "identical_under_permutation": not mismatches,
        "permutation_mismatches": mismatches,
        "matches_stored_columns": not stored_mismatches,
        "stored_column_mismatches": stored_mismatches,
        "tolerance_policy": (
            "bitwise on both surfaces: the support channel, clone index and "
            "source key are labels and integer indices, so no float "
            "tolerance applies"
        ),
        "columns_by_entity": {
            entity: list(values.columns) for entity, values in original.items()
        },
        "qrf_draw_columns_scope": (
            "excluded: the stage-1/stage-2 QRF fits are covered by twin-build "
            "determinism (the e6 and e8 precedent)"
        ),
        "rewritten_layer_scope": (
            "excluded: employer_pension_contributions = 3 x "
            "employee_pension_contributions is an E7 derive, but E8 "
            "salary_sacrifice rewrites the multiplicand in place afterwards, "
            "so the stage-time relation is not reconstructible from the "
            "final artifact (#721 rewrites-provenance class)"
        ),
    }


def _e8_clone_pairs(
    frame, problems: dict[str, object], *, parameters=None
) -> dict[str, object]:
    """Check the clone/original pairs, before or after the #970 anchor.

    Every pre-clone household is paired, the support split's copies included
    (they are pre-clone rows with clones of their own). Before the anchor
    both halves carry the same weight. After it (the frame's mass log
    carries the anchor's record) each pair still sums to its pre-clone
    weight, the clone side never exceeds the original, and the anchor is
    recomputed from the reconstructed pre-anchor state (both halves at half
    the pair sum, the clone stage's split up to rounding) in original and
    reversed person order and compared with the stored weights.
    ``parameters`` are the policy parameters the anchor's proxy reads; they
    are read from the engine when not supplied.
    """

    from microcosm.build.uk_runtime.cgt_imputation import uk_cgt_policy_parameters
    from microcosm.build.uk_runtime.cgt_structure import (
        CGT_ANCHOR_MASS_CHANGE_REASON,
        anchor_cgt_incidence,
        load_advani_summers_distribution,
        pair_clone_households,
    )
    from microcosm.build.uk_runtime.national_frame import (
        uk_household_weight_kind,
        uk_national_frame,
    )

    person = frame.table("person")
    benunit = frame.table("benunit")
    household = frame.table("household")
    weights = np.asarray(frame.weights_for("household").values, dtype=float)
    anchor_records = [
        index
        for index, record in enumerate(frame.mass_log)
        if record.reason == CGT_ANCHOR_MASS_CHANGE_REASON
    ]
    receipt: dict[str, object] = {"anchored": bool(anchor_records)}
    try:
        clone_positions, original_positions, _ = pair_clone_households(
            person, benunit, household
        )
    except ValueError as error:
        problems["clone_pairing"] = str(error)
        return receipt
    left = weights[original_positions]
    right = weights[clone_positions]
    receipt["pairs"] = int(len(clone_positions))
    if not anchor_records:
        if not np.allclose(left, right, rtol=1e-12, atol=1e-6):
            problems["clone_pair_weights"] = int(
                (~np.isclose(left, right, rtol=1e-12, atol=1e-6)).sum()
            )
        if not np.isclose(left.sum(), right.sum(), rtol=1e-12, atol=1e-6):
            problems["clone_half_masses"] = [float(left.sum()), float(right.sum())]
        return receipt
    exceeds = right > left * (1.0 + 1e-12) + 1e-6
    if exceeds.any():
        problems["clone_exceeds_original"] = int(exceeds.sum())
    pre = weights.copy()
    halves = 0.5 * (left + right)
    pre[original_positions] = halves
    pre[clone_positions] = halves
    pre_frame = uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=pre,
        mass_log=tuple(frame.mass_log[: anchor_records[0]]),
    )
    distribution = load_advani_summers_distribution()
    if parameters is None:
        parameters = uk_cgt_policy_parameters(uk_time_period(frame))
    recomputed = anchor_cgt_incidence(
        pre_frame, distribution=distribution, parameters=parameters
    )
    stored = pd.Series(weights, index=household["household_id"].to_numpy())

    def by_household_id(result) -> np.ndarray:
        return (
            pd.Series(
                result.frame.weights_for("household").values,
                index=result.frame.table("household")["household_id"].to_numpy(),
            )
            .reindex(stored.index)
            .to_numpy(dtype=float)
        )

    again = by_household_id(recomputed)
    close = np.isclose(again, stored.to_numpy(), rtol=1e-9, atol=1e-6)
    receipt["anchor_max_abs_weight_diff"] = float(np.abs(again - stored).max())
    receipt["anchor_targets"] = dict(recomputed.targets)
    receipt["anchor_after"] = dict(recomputed.after)
    if not close.all():
        problems["anchor_recompute"] = int((~close).sum())
    permuted = anchor_cgt_incidence(
        _reverse_rows(pre_frame), distribution=distribution, parameters=parameters
    )
    if not np.array_equal(by_household_id(permuted), again):
        problems["anchor_permutation"] = True
    return receipt


def _e8_support_split(
    frame,
    problems: dict[str, object],
    *,
    distribution,
    parameters,
    permutation_seed: int,
) -> dict[str, object]:
    """Recompute the CGT support split from the folded pre-split frame.

    The split (microcosm#1045) is deterministic - its one draw, the selection
    walk's tie-break, is keyed on each household's own id under the declared
    seed and salt (microcosm#931), which the recompute passes too - so it is
    reconstructible from the artifact alone: every clone folded onto its
    original and every support copy onto its root gives the pre-split
    household table at the weights the stage saw, and the stage's own helpers
    rerun its rule on that table from the vendored Table 3 joint
    (``distribution``), the stored income components under the policy
    ``parameters``, and the stored wealth columns. The stored layer must
    agree: the households the rule divides are exactly the roots of the
    flagged copies (the pre-clone rows carrying ``cgt_support_copies`` above
    one), and each family's count is ``ceil(K x w / maximum_copy_weight)``,
    ``K`` the geographic clone count the stage read from the frame
    (microcosm#931; the recompute reads it from the pre-split table the same
    way). The fold re-sums the ``n`` copies, which can land ulps from ``w``:
    for a weight a few ulps above a multiple of the maximum (at ``K > 1``, by
    more than the count's snap absorbs), or where an exact-total correction
    or the #970 anchor's and the residential arms' roundings moved a member.
    So neither a family's count nor whether a household is a family at all
    is recounted from the fold. At any ``K`` a family of more than three
    members is held exactly where it can be (``_support_count_held_exactly``).
    Where at least four of its members show their two clone halves at equal
    weights and every member that does shares one pair sum ``c``, whatever
    the others carry, the stored ``n`` must be the count of a weight ``w``
    with ``fl(w / n) == c``.
    Where every member shares ``c`` but fewer show equal halves,
    ``fl(w / n)`` may lie within one float of ``c``, or two where ``c`` sits
    that close to a power of two, the most the anchor and the arms move an
    uncorrected member. Every other family, and whether each household is a
    family at all, is held to the family weights' relative tolerance of
    1e-9: the counts at the folded weight times ``1 - 1e-9`` and
    ``1 + 1e-9`` bound the stored ``n``, and a household the rule selects is
    possibly a family where the higher count exceeds one and possibly whole
    where the lower is one, its stored state accepted in between. Where the
    hold applies, its counts decide both instead. That bracket opens for a
    household whose source-scaled weight ``K x w`` lies within a relative
    1e-9 of a multiple of 60 (at ``K = 1``, its own weight), where it accepts
    ``n`` or ``n + 1`` copies, a whole household or a family of two among
    them. A stored count moved there on its own is still reported, by the
    flag and family-weight checks, but a household the stage split
    consistently into one copy more there, every member at ``w / (n + 1)``
    and indexed in full, is reported by no check. Where the hold applies,
    that blind spot narrows to a few floats of ``w`` next to the count's
    step, for some counts ``n``. At ``K = 1`` the step sits a float above the
    multiple, so at most the multiple itself is blind where the family is
    held exactly, and the multiple and the float either side of it in the
    one-float tier. At ``K > 1`` the snapped count's step sits 3 to 17
    floats above the multiple of ``60 / K`` (at ``K`` from 2 to 15): at most
    the float on either side of the step is blind where the family is held
    exactly, and those up to three floats from it in the one-float tier, so a
    family on the multiple itself split into one copy more is reported. The
    receipt's ``copies_recomputed`` stays the exact recount from the
    re-summed fold, so it can differ from ``copies`` by one for each family
    whose re-summed weight lands across a multiple, or that was split into
    one copy more, while the count check passes.
    Every member of a family carries ``w / n`` at stage time (its clone pair
    sum, since the clone runs afterwards), the copies of each root are
    indexed ``1..n-1`` without gaps and carry the root's count, no count is
    below one, and the stage's mass record conserves the total. The
    recompute is repeated on permuted person and household tables and must
    reproduce the divided set and the counts exactly. A selected household
    light enough for a single copy leaves no trace in the artifact, so only
    families are compared. Problems land under ``support_split_*`` keys.
    """

    from microcosm.build.uk_runtime.cgt_support import (
        CGT_SUPPORT_CLONE_SPLIT_FACTOR,
        CGT_SUPPORT_COPIES_COLUMN,
        CGT_SUPPORT_COPY_INDEX_COLUMN,
        CGT_SUPPORT_HEADROOM,
        CGT_SUPPORT_MASS_CHANGE_REASON,
        CGT_SUPPORT_MAXIMUM_COPY_WEIGHT,
        CGT_SUPPORT_MINIMUM_GAIN_BAND_LOWER,
        HOUSEHOLD_IS_CGT_SUPPORT_COPY,
        cgt_support_copy_counts,
        cgt_support_household_wealth,
        cgt_support_income_band,
        cgt_support_mass_by_income_band,
        cgt_support_tie_break,
        geographic_clone_count,
        select_cgt_support_households,
    )

    person = frame.table("person")
    household = frame.table("household")
    missing = [
        column
        for column in (HOUSEHOLD_IS_CGT_SUPPORT_COPY, CGT_SUPPORT_COPIES_COLUMN)
        if column not in household.columns
    ]
    if missing:
        # An artifact without the split layer cannot be receipted for it, and
        # skipping the block would report a pass over an unchecked layer (the
        # E7 rule). Refuse instead.
        raise ValueError(
            "e8 identity receipt: the artifact carries no "
            f"{missing} column(s), so the CGT support-split layer is absent "
            "and there is nothing to receipt. Receipt the artifact with the "
            "tool at the commit that built it."
        )
    receipt: dict[str, object] = {}
    mass_records = [
        record
        for record in frame.mass_log
        if record.reason == CGT_SUPPORT_MASS_CHANGE_REASON
    ]
    if not mass_records:
        problems["support_split_mass_record"] = "missing"
    else:
        record = mass_records[-1]
        receipt["mass"] = {
            "old_total": float(record.old_total),
            "new_total": float(record.new_total),
        }
        if not np.isclose(record.new_total, record.old_total, rtol=1e-9, atol=0.0):
            problems["support_split_mass_record"] = [
                float(record.old_total),
                float(record.new_total),
            ]
    try:
        lineage = _support_copy_lineage(household)
    except ValueError as error:
        problems["support_split_lineage"] = str(error)
        return receipt
    household_ids = lineage.household_ids
    pre_split = lineage.pre_split
    stored_copies = (
        pd.to_numeric(household[CGT_SUPPORT_COPIES_COLUMN], errors="raise")
        .astype("int64")
        .to_numpy()
    )
    # The declared radix of the split's copy-id field (microcosm#931), no
    # longer one read off the frame's largest id.
    receipt["id_multiplier"] = int(lineage.radix)
    receipt["pre_split_households"] = int(pre_split.sum())
    receipt["copies"] = int(len(lineage.copy_positions))
    # The explicit copy index (microcosm#1045 review): present on artifacts
    # built since it was added, checked against the id scheme by the lineage
    # above, and recorded so a receipt says which lineage it read.
    receipt["copy_index_column_stored"] = bool(
        CGT_SUPPORT_COPY_INDEX_COLUMN in household.columns
    )

    # Flag and count consistency of the stored layer: every copy carries its
    # root's count and the root's count exceeds one; each family's copies are
    # indexed 1..n-1 exactly; no count is below one.
    root_positions = lineage.root_positions
    root_copies = stored_copies[root_positions]
    copy_copies = stored_copies[lineage.copy_positions]
    flag_problems: dict[str, int] = {}
    disagreeing = int(((copy_copies != root_copies) | (root_copies < 2)).sum())
    if disagreeing:
        flag_problems["copies_disagreeing_with_root"] = disagreeing
    copy_index_by_root: dict[int, list[int]] = {}
    for root, index in zip(
        root_positions.tolist(), lineage.copy_index.tolist(), strict=True
    ):
        copy_index_by_root.setdefault(root, []).append(index)
    family_positions = np.flatnonzero(pre_split & (stored_copies > 1))
    gapped = 0
    for position in family_positions.tolist():
        expected_indices = list(range(1, int(stored_copies[position])))
        if sorted(copy_index_by_root.get(position, [])) != expected_indices:
            gapped += 1
    if gapped:
        flag_problems["families_with_missing_or_extra_copies"] = gapped
    below_one = int((stored_copies < 1).sum())
    if below_one:
        flag_problems["counts_below_one"] = below_one
    if flag_problems:
        problems["support_split_flags"] = flag_problems
    receipt["families"] = int(len(family_positions))

    # Fold: clones onto originals (pair sums), then copies onto roots. Which
    # members' halves agree feeds the count hold below.
    pre_clone, equal_halves = _pre_clone_fold(frame)
    folded = pre_clone.copy()
    np.add.at(folded, root_positions, pre_clone[lineage.copy_positions])

    # Each family member's stage-time weight (its clone pair sum) is w / n.
    expected = np.full(len(household), np.nan)
    expected[family_positions] = folded[family_positions] / np.maximum(
        stored_copies[family_positions], 1
    )
    expected[lineage.copy_positions] = folded[root_positions] / np.maximum(
        stored_copies[root_positions], 1
    )
    members = np.concatenate([family_positions, lineage.copy_positions])
    if members.size:
        difference = np.abs(pre_clone[members] - expected[members])
        receipt["max_abs_family_weight_diff"] = float(difference.max())
        off = ~np.isclose(pre_clone[members], expected[members], rtol=1e-9, atol=1e-6)
        if off.any():
            problems["support_split_family_weights"] = int(off.sum())

    # The rule rerun on the folded pre-split table with the stage's helpers.
    mass_rows = cgt_support_mass_by_income_band(
        distribution,
        clone_split_factor=CGT_SUPPORT_CLONE_SPLIT_FACTOR,
        headroom=CGT_SUPPORT_HEADROOM,
        minimum_gain_band_lower=CGT_SUPPORT_MINIMUM_GAIN_BAND_LOWER,
    )
    support_by_band = {
        int(row["income_lower_bound"]): float(row["support_mass"]) for row in mass_rows
    }
    pre_household = household.loc[pre_split].reset_index(drop=True)
    pre_ids = household_ids[pre_split]
    pre_weights = folded[pre_split]
    pre_person = person.loc[
        person["person_household_id"].isin(set(pre_ids.tolist()))
    ].reset_index(drop=True)
    # The geographic clone count the copies were counted on, read from the
    # pre-split table as the stage read it from its input (microcosm#931).
    clone_count = geographic_clone_count(pre_household)
    # The walk's declared tie-break, so households tied on wealth fall in the
    # order the stage walked them (microcosm#931).
    tie_seed, tie_salt = cgt_support_tie_break()

    def recompute(person_t, household_t, weights_t):
        ids_t = (
            pd.to_numeric(household_t["household_id"], errors="raise")
            .astype("int64")
            .to_numpy()
        )
        wealth = cgt_support_household_wealth(household_t)
        band = cgt_support_income_band(
            person_t, household_ids=ids_t, parameters=parameters
        )
        selected, band_rows = select_cgt_support_households(
            ids_t,
            weights_t,
            band,
            wealth,
            support_by_band,
            seed=tie_seed,
            salt=tie_salt,
        )
        copies = np.ones(len(ids_t), dtype="int64")
        copies[selected] = cgt_support_copy_counts(
            weights_t[selected],
            CGT_SUPPORT_MAXIMUM_COPY_WEIGHT,
            clone_count=clone_count,
        )
        return (
            pd.DataFrame({"selected": selected, "copies": copies}, index=ids_t),
            band_rows,
        )

    original, band_rows = recompute(pre_person, pre_household, pre_weights)
    receipt["bands"] = [dict(row) for row in band_rows]
    receipt["support_mass"] = float(sum(support_by_band.values()))
    receipt["households_selected"] = int(original["selected"].sum())
    receipt["copies_recomputed"] = int((original["copies"] - 1).sum())

    # The fold re-sums the n copies, which can land ulps from w: for a weight
    # a few ulps above a multiple of 60 (at K > 1, by more than the count's
    # K-ulp snap absorbs: an exact multiple of 60 at K = 11, for one), or
    # where an exact-total correction or the anchor's and the arms'
    # roundings moved a member. An exact recount of the fold would report a
    # count the stage got right, or a family missing that it made (a
    # two-copy family a float above 60 that folds onto 60, for one), so
    # neither is recounted exactly (microcosm#931 review). Each household is
    # held to the family weights' tolerance, the counts at its folded weight
    # times 1 - 1e-9 and 1 + 1e-9, at the K-aware count: one the rule selects
    # is possibly a family where the higher count exceeds one and possibly
    # whole where the lower is one, its stored state accepted in between,
    # one it does not select is whole, and a family's stored n must lie
    # between the two counts. That bracket opens for a household whose
    # source-scaled weight K x w lies within a relative 1e-9 of a multiple
    # of 60 (at K = 1, its own weight), where it cannot tell n copies from
    # n + 1. A family of more than three members whose members carry its
    # weight as _support_count_held_exactly requires is held exactly
    # instead, at any K: the counts at the ends of its run of weights decide
    # both its count and that it is a family.
    selected = original["selected"].to_numpy(dtype=bool)
    stored_count = stored_copies[pre_split]
    stored_family = stored_count > 1
    lowest, highest = (
        cgt_support_copy_counts(
            pre_weights * factor,
            CGT_SUPPORT_MAXIMUM_COPY_WEIGHT,
            clone_count=clone_count,
        )
        for factor in (1.0 - 1e-9, 1.0 + 1e-9)
    )
    held, held_lowest, held_highest = _support_count_held_exactly(
        pre_clone,
        equal_halves,
        roots=np.flatnonzero(pre_split)[stored_family],
        stored_counts=stored_count[stored_family],
        lineage=lineage,
        clone_count=clone_count,
    )
    lowest[stored_family] = np.where(held, held_lowest, lowest[stored_family])
    highest[stored_family] = np.where(held, held_highest, highest[stored_family])
    may_be_family = selected & (highest > 1)
    may_be_whole = ~selected | (lowest == 1)
    missing_families = int((stored_family & ~may_be_family).sum())
    extra_families = int((~stored_family & ~may_be_whole).sum())
    if missing_families or extra_families:
        problems["support_split_selection_stored"] = {
            "missing": missing_families,
            "extra": extra_families,
        }
    agreed = stored_family & may_be_family
    count_off = int(((stored_count < lowest) | (stored_count > highest))[agreed].sum())
    if count_off:
        problems["support_split_copies_stored"] = count_off

    rng = np.random.default_rng(permutation_seed)
    household_order = rng.permutation(len(pre_household))
    permuted, _ = recompute(
        pre_person.iloc[rng.permutation(len(pre_person))].reset_index(drop=True),
        pre_household.iloc[household_order].reset_index(drop=True),
        pre_weights[household_order],
    )
    permuted = permuted.reindex(original.index)
    if not (
        np.array_equal(original["selected"].to_numpy(), permuted["selected"].to_numpy())
        and np.array_equal(original["copies"].to_numpy(), permuted["copies"].to_numpy())
    ):
        problems["support_split_selection_permutation"] = True
    return receipt


#: The exact-total corrections between the CGT support split's division and
#: the identity tool's read, each of which moves one household row: the
#: split's own (only where none of the whole households it tries can carry
#: it does spi_support's shared fallback put it on a root or copy), the
#: incidence clone's and the residential split's. The #970 anchor applies
#: none. So at most this many support-family members carry a corrected
#: weight, and among more members than this one carries none.
#: test_uk_identity_stability_receipts derives the premises of this count
#: and of the two reaches below from the spine graph and the stages' code.
_SUPPORT_SPLIT_CORRECTED_ROWS = 3
#: How many floats the #970 anchor and the residential arms' fold can move
#: the pair sum of a support-family member no correction touched, where the
#: floats either side of it are equally wide.
_SUPPORT_SPLIT_PAIR_ROUNDING_FLOATS = 1
#: The same where that pair sum sits within this many floats of a power of
#: two, below which the floats are half as wide.
_SUPPORT_SPLIT_PAIR_ROUNDING_FLOATS_NEAR_A_POWER_OF_TWO = 2


def _support_count_held_exactly(
    pre_clone: np.ndarray,
    equal_halves: np.ndarray,
    *,
    roots: np.ndarray,
    stored_counts: np.ndarray,
    lineage: _SupportCopyLineage,
    clone_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The support families whose copy count is held exactly, and its counts.

    ``roots`` are the positions of the stored families, ``stored_counts``
    their stored counts ``n``. The split counted ``n`` on the family's
    weight ``w`` as ``cgt_support_copy_counts(w, 60, clone_count=K)``, ``K``
    the frame's geographic clone count (``clone_count``), and gave every
    member ``c = fl(w / n)``. A family is held where all ``n`` members are
    present (its root and copies 1 to ``n - 1``), ``n`` exceeds
    :data:`_SUPPORT_SPLIT_CORRECTED_ROWS`, the most members the exact-total
    corrections after the split can have moved, and its members' clone pair
    sums (``pre_clone``) pin ``c`` in one of two ways:

    - Exactly, where more than that many members show their two clone halves
      at equal weights (``equal_halves``) and those members' pair sums are
      all one value, whatever the other members carry (trimmed or liable
      members, a corrected one). One of those members is uncorrected. The
      incidence clone halves a weight exactly. The #970 anchor scales a
      pair's clone half by a factor of at most one and adds what it took to
      the original. The residential split divides only a liable clone half,
      which the anchor leaves at factor one, and never an original (the
      clone stage gives gains to clone carriers alone). So an uncorrected
      member whose halves are still equal after the anchor and the arms'
      fold carries both at exactly ``c / 2``, and the shared value is ``c``.
    - To within a float or two, where every member's pair sum is one value
      ``c'`` but fewer than that many show equal halves: at least one member
      is uncorrected, and ``c`` lies within
      :data:`_SUPPORT_SPLIT_PAIR_ROUNDING_FLOATS` float of ``c'``, or
      :data:`_SUPPORT_SPLIT_PAIR_ROUNDING_FLOATS_NEAR_A_POWER_OF_TWO` where
      ``c'`` sits that close to a power of two (:func:`_pair_rounding_floats`).
      Let ``s`` be the spacing of the floats at and just above ``c``, so its
      half ``c / 2`` has spacing ``s / 2``. The anchor sets a trimmed pair's
      clone half to ``k = fl(c / 2 x f)`` and its original to
      ``fl(c / 2 + fl(c / 2 - k))``. The difference is exact where ``k`` is
      at least ``c / 4`` and otherwise rounds by at most ``s / 4``, and the
      sum rounds by at most ``s / 2``, so the pair sum lies within
      ``3 s / 4`` of ``c`` before its own rounding. The anchor refuses gains
      on a clone member but its carrier, so a liable clone half becomes its
      own row and one arm. The two arms' products and their fold land within
      a float of the half, so the pair sum lies within ``s / 2`` of ``c``
      before its rounding. Where the floats either side of ``c`` are ``s``
      apart, both round to within one float of ``c``. Below a power of two
      the floats are half as wide, so the bound allows two there. At
      ``K = 1``, ``c`` lies in (45, 60] once ``n > 3``, far from a power of
      two. At ``K > 1`` it lies in (45 / K, 60 / K] (to within the snap),
      which holds one at some ``K``: 16 at ``K = 3``, 8 at 6 and 7, and 4 at
      12 to 15.

    Every other family keeps the bracket. In a family of three or fewer
    members every member may carry a corrected weight. In one whose members
    differ, with fewer than four equal halves to vouch for ``c``, no member
    is known to be uncorrected. A held family's stored ``n`` must then be
    the count ``cgt_support_copy_counts(w', 60, clone_count=K)`` of some
    ``w'`` whose quotient ``fl(w' / n)`` lies that close to the shared
    value. Those ``w'`` are one run of floats, which holds ``w``. The count
    rises with ``w'``, at ``K > 1`` too, since the snap moves a quotient
    within ``K`` ulps of an integer onto that integer and so keeps their
    order. So the counts at the run's ends bound it, and a family the stage
    counted right always passes. One it split consistently into one copy
    more or fewer passes only where that run reaches across the count's
    step. By design arithmetic over every ``n`` from 4 to 9,998: at
    ``K = 1``, where the step sits a float above the multiple of 60, that
    leaves at most the multiple itself blind where the family is held
    exactly (for 31 of those counts), and the multiple and the float either
    side of it in the one-float tier. At ``K`` from 2 to 15, where the snap
    puts the step 3 to 17 floats above the multiple of ``60 / K``, it leaves
    at most the float on either side of the step where the family is held
    exactly, and up to three floats from it in the one-float tier, so a
    family on the multiple itself split into one copy more is reported.
    Returns the held mask over ``roots`` and the counts at the run's ends
    (zero where not held).
    """

    from microcosm.build.uk_runtime.cgt_support import (
        CGT_SUPPORT_MAXIMUM_COPY_WEIGHT,
        cgt_support_copy_counts,
    )

    rows = len(pre_clone)
    roots = np.asarray(roots, dtype=np.int64)
    copy_roots = lineage.root_positions
    members = np.concatenate([roots, lineage.copy_positions])
    member_roots = np.concatenate([roots, copy_roots])
    sums = pre_clone[members]
    equal = equal_halves[members]

    def spread(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The least and greatest pair sum of each family's members in ``mask``."""

        least = np.full(rows, np.inf)
        greatest = np.full(rows, -np.inf)
        np.minimum.at(least, member_roots[mask], sums[mask])
        np.maximum.at(greatest, member_roots[mask], sums[mask])
        return least[roots], greatest[roots]

    copies_present = np.bincount(copy_roots, minlength=rows)[roots]
    showing_equal_halves = np.bincount(member_roots[equal], minlength=rows)[roots]
    least, greatest = spread(np.ones(len(members), dtype=bool))
    least_equal, greatest_equal = spread(equal)
    complete = (copies_present + 1 == stored_counts) & (
        stored_counts > _SUPPORT_SPLIT_CORRECTED_ROWS
    )
    on_equal_halves = (
        complete
        & (showing_equal_halves > _SUPPORT_SPLIT_CORRECTED_ROWS)
        & (least_equal == greatest_equal)
    )
    on_every_member = complete & ~on_equal_halves & (least == greatest)
    shared = np.where(on_equal_halves, least_equal, least)
    # A pair sum below the normal floats would not halve exactly; no family
    # the split divided carries one.
    held = (on_equal_halves | on_every_member) & (shared >= np.finfo(float).tiny)
    lowest = np.zeros(len(roots), dtype=np.int64)
    highest = np.zeros(len(roots), dtype=np.int64)
    if held.any():
        floats = np.where(on_equal_halves[held], 0, _pair_rounding_floats(shared[held]))
        least_weight, greatest_weight = _floats_dividing_to(
            shared[held], stored_counts[held], floats
        )
        lowest[held] = cgt_support_copy_counts(
            least_weight, CGT_SUPPORT_MAXIMUM_COPY_WEIGHT, clone_count=clone_count
        )
        highest[held] = cgt_support_copy_counts(
            greatest_weight, CGT_SUPPORT_MAXIMUM_COPY_WEIGHT, clone_count=clone_count
        )
    return held, lowest, highest


def _pair_rounding_floats(weights: np.ndarray) -> np.ndarray:
    """The hold's reach, in floats, around each family's shared pair sum.

    :data:`_SUPPORT_SPLIT_PAIR_ROUNDING_FLOATS`, or
    :data:`_SUPPORT_SPLIT_PAIR_ROUNDING_FLOATS_NEAR_A_POWER_OF_TWO` where
    the weight sits within that many floats of a power of two. Positive
    floats order as their bit patterns do, so the floats between a weight
    and a power of two are the difference of the two read as integers.
    """

    values = np.asarray(weights, dtype=float)
    _, exponent = np.frexp(values)
    power_below = np.ldexp(1.0, exponent - 1)
    power_above = np.ldexp(1.0, exponent)
    apart = np.minimum(
        values.view(np.int64) - power_below.view(np.int64),
        power_above.view(np.int64) - values.view(np.int64),
    )
    near = _SUPPORT_SPLIT_PAIR_ROUNDING_FLOATS_NEAR_A_POWER_OF_TWO
    return np.where(apart <= near, near, _SUPPORT_SPLIT_PAIR_ROUNDING_FLOATS)


def _floats_dividing_to(
    quotients: np.ndarray, divisors: np.ndarray, floats: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The least and greatest float ``w`` with ``fl(w / n)`` near each ``c``.

    Near means within ``floats`` floats of ``c``. Division by a positive
    ``n`` is monotone, so those ``w`` are one run of consecutive floats,
    found by stepping with ``np.nextafter`` from ``fl(n x c)``. Where no
    float divides to within reach (a weight no division by ``n`` gives,
    which no member the split divided carries), the two floats either side
    of the gap are returned instead, the lesser first.
    """

    targets = np.asarray(quotients, dtype=float)
    divisors = np.asarray(divisors, dtype=float)
    floats = np.asarray(floats, dtype=np.int64)
    low, high = targets.copy(), targets.copy()
    for step in range(int(floats.max(initial=0))):
        reach = floats > step
        low = np.where(reach, np.nextafter(low, -np.inf), low)
        high = np.where(reach, np.nextafter(high, np.inf), high)
    least = _step_while(low * divisors, lambda w: w / divisors < low, np.inf)
    least = _step_while(
        least, lambda w: np.nextafter(w, -np.inf) / divisors >= low, -np.inf
    )
    greatest = _step_while(high * divisors, lambda w: w / divisors > high, -np.inf)
    greatest = _step_while(
        greatest, lambda w: np.nextafter(w, np.inf) / divisors <= high, np.inf
    )
    return np.minimum(least, greatest), np.maximum(least, greatest)


def _step_while(
    values: np.ndarray, condition: Callable[[np.ndarray], np.ndarray], toward: float
) -> np.ndarray:
    """``values`` stepped one float at a time toward ``toward`` while ``condition``."""

    values = values.copy()
    for _ in range(64):
        moving = condition(values)
        if not moving.any():
            return values
        values = np.where(moving, np.nextafter(values, toward), values)
    raise RuntimeError(
        "e8 identity receipt: the support-split count hold found no float "
        "run within 64 steps."
    )


def _e8_residential_split(
    frame,
    problems: dict[str, object],
    *,
    parameters,
    facts,
    permutation_seed: int,
) -> dict[str, object]:
    """Recompute the residential split from the folded pre-split frame.

    The split (microcosm#1063) is deterministic - no draw, no seed - so it is
    reconstructible from the artifact alone: every arm folded onto the arm
    that kept its household's ids gives the household table at the weights
    the stage saw, and the stage's own function rerun on that table from the
    vendored Table 8 rows and the policy parameters must reproduce the stored
    arms (ids, indices and weights), the stored probabilities and the stored
    residential gains, in original and permuted person order. The stored
    layer must also agree with itself (every arm has a source, flag and index
    agree, the mass record conserves the total at declared factor one).
    Problems land under ``residential_split_*`` keys.
    """

    from microcosm.build.uk_runtime.cgt_asset_type import (
        CGT_RESIDENTIAL_GAINS_COLUMN,
    )
    from microcosm.build.uk_runtime.cgt_residential_split import (
        CGT_RESIDENTIAL_CLONE_INDEX_COLUMN,
        CGT_RESIDENTIAL_PROBABILITY_COLUMN,
        CGT_RESIDENTIAL_SPLIT_MASS_CHANGE_REASON,
        HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE,
        split_cgt_residential_households,
    )
    from microcosm.build.uk_runtime.national_frame import (
        uk_household_weight_kind,
        uk_national_frame,
    )

    household = frame.table("household")
    person = frame.table("person")
    if HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE not in household.columns:
        raise ValueError(
            "e8 identity receipt: the artifact carries no "
            f"{HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE!r} column, so the CGT "
            "residential split layer is absent and there is nothing to receipt. "
            "Receipt the artifact with the tool at the commit that built it."
        )
    receipt: dict[str, object] = {}
    mass_records = [
        record
        for record in frame.mass_log
        if record.reason == CGT_RESIDENTIAL_SPLIT_MASS_CHANGE_REASON
    ]
    if not mass_records:
        problems["residential_split_mass_record"] = "missing"
    else:
        record = mass_records[-1]
        receipt["mass"] = {
            "old_total": float(record.old_total),
            "new_total": float(record.new_total),
            "declared_factor": record.declared_factor,
        }
        if record.declared_factor != 1.0 or not np.isclose(
            record.new_total, record.old_total, rtol=1e-9, atol=0.0
        ):
            problems["residential_split_mass_record"] = [
                float(record.old_total),
                float(record.new_total),
                record.declared_factor,
            ]
    try:
        lineage = _residential_arm_lineage(household)
    except ValueError as error:
        problems["residential_split_lineage"] = str(error)
        return receipt
    # The declared radix of the arms' copy-id field (microcosm#931).
    receipt["id_multiplier"] = int(lineage.radix)
    receipt["arms"] = int(len(lineage.arm_positions))
    receipt["households_split"] = int(np.unique(lineage.source_positions).size)
    receipt["largest_arm_index"] = (
        int(lineage.arm_index.max()) if lineage.arm_index.size else 0
    )

    # The frame the split saw: arms folded onto their sources and dropped,
    # the stage's own columns removed.
    pre = _drop_stacked_layers(frame, [HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE])
    pre_person = pre.table("person").drop(
        columns=[CGT_RESIDENTIAL_PROBABILITY_COLUMN, CGT_RESIDENTIAL_GAINS_COLUMN]
    )
    pre_household = pre.table("household").drop(
        columns=[HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE, CGT_RESIDENTIAL_CLONE_INDEX_COLUMN]
    )

    def pre_frame(person_table: pd.DataFrame):
        return uk_national_frame(
            person=person_table,
            benunit=pre.table("benunit"),
            household=pre_household,
            time_period=uk_time_period(frame),
            weight_kind=uk_household_weight_kind(frame),
            household_weights=pre.weights_for("household").values,
            mass_log=pre.mass_log,
        )

    def recompute(person_table: pd.DataFrame):
        result = split_cgt_residential_households(
            pre_frame(person_table), facts=facts, parameters=parameters
        )
        table = result.frame.table("household")
        weights = pd.Series(
            np.asarray(result.frame.weights_for("household").values, dtype=float),
            index=pd.to_numeric(table["household_id"]).astype("int64").to_numpy(),
        )
        index = pd.Series(
            table[CGT_RESIDENTIAL_CLONE_INDEX_COLUMN].to_numpy(dtype="int64"),
            index=weights.index,
        )
        people = result.frame.table("person")
        ids = pd.to_numeric(people["person_id"]).astype("int64").to_numpy()
        probability = pd.Series(
            people[CGT_RESIDENTIAL_PROBABILITY_COLUMN].to_numpy(dtype=float), index=ids
        )
        gains = pd.Series(
            people[CGT_RESIDENTIAL_GAINS_COLUMN].to_numpy(dtype=float), index=ids
        )
        return weights, index, probability, gains, result.evidence()

    weights, index, probability, gains, evidence = recompute(pre_person)
    receipt["identities"] = dict(evidence["identities"])
    receipt["arm_weights"] = dict(evidence["arm_weights"])
    receipt["concentration"] = dict(evidence["concentration"])
    stored_weights = pd.Series(
        np.asarray(frame.weights_for("household").values, dtype=float),
        index=lineage.household_ids,
    )
    stored_index = pd.Series(
        household[CGT_RESIDENTIAL_CLONE_INDEX_COLUMN].to_numpy(dtype="int64"),
        index=lineage.household_ids,
    )
    missing = int((~stored_weights.index.isin(weights.index)).sum())
    extra = int((~weights.index.isin(stored_weights.index)).sum())
    if missing or extra:
        problems["residential_split_arms_stored"] = {
            "missing": missing,
            "extra": extra,
        }
    else:
        aligned = weights.reindex(stored_weights.index)
        receipt["max_abs_weight_diff"] = float(
            np.abs(aligned.to_numpy() - stored_weights.to_numpy()).max()
        )
        off = ~np.isclose(
            aligned.to_numpy(), stored_weights.to_numpy(), rtol=1e-9, atol=1e-6
        )
        if off.any():
            problems["residential_split_weights_stored"] = int(off.sum())
        if not index.reindex(stored_index.index).equals(stored_index):
            problems["residential_split_index_stored"] = True
    person_ids = pd.to_numeric(person["person_id"]).astype("int64").to_numpy()
    stored_probability = pd.Series(
        person[CGT_RESIDENTIAL_PROBABILITY_COLUMN].to_numpy(dtype=float),
        index=person_ids,
    )
    stored_gains = pd.Series(
        person[CGT_RESIDENTIAL_GAINS_COLUMN].to_numpy(dtype=float), index=person_ids
    )
    if not stored_probability.index.isin(probability.index).all():
        problems["residential_split_people_stored"] = True
    else:
        if not np.allclose(
            probability.reindex(stored_probability.index).to_numpy(),
            stored_probability.to_numpy(),
            rtol=1e-9,
            atol=0.0,
        ):
            problems["residential_split_probability_stored"] = True
        if not np.array_equal(
            gains.reindex(stored_gains.index).to_numpy(), stored_gains.to_numpy()
        ):
            problems["residential_split_gains_stored"] = True

    rng = np.random.default_rng(permutation_seed)
    permuted_weights, permuted_index, permuted_probability, permuted_gains, _ = (
        recompute(
            pre_person.iloc[rng.permutation(len(pre_person))].reset_index(drop=True)
        )
    )
    if not (
        permuted_weights.sort_index().equals(weights.sort_index())
        and permuted_index.sort_index().equals(index.sort_index())
        and permuted_probability.sort_index().equals(probability.sort_index())
        and permuted_gains.sort_index().equals(gains.sort_index())
    ):
        problems["residential_split_permutation"] = True
    return receipt


#: The relative tolerance E8 holds each SPI income band donor funding factor
#: it rebuilds from the stored weights to: the band-donor weights' own. The
#: rebuilt factors carry the stage's exact-total correction, which moves one
#: incumbent row by the last bits of the whole frame's total, so they are the
#: stage's to rounding, not to the stage gate's few ulps (microcosm#931).
_BAND_DONOR_FUNDING_RTOL = 1e-9


def _e8_band_donors(
    frame,
    problems: dict[str, object],
    *,
    propensity: pd.DataFrame | None,
    band_taxpayers: Mapping[int, float] | None,
    permutation_seed: int,
) -> dict[str, object]:
    """Reconstruct the SPI income band donor seating from ids (microcosm#1063).

    The donors are a funded support channel: each band's donors carry equal
    weights and their mass left the incumbent households of each donor's
    region in proportion; where the frame carries geographic clones, the
    region within the donor's clone, and each clone seats its own donors
    (microcosm#931). ``frame`` is the artifact as built.
    ``spi_income_band_donors`` saw none of the rows minted after it: the
    high-value home copies of ``high_value_home_support`` and the CGT support
    copies, incidence twins and residential arms of ``cgt_support_split``,
    ``cgt_incidence_clone`` and ``cgt_residential_split``, the households
    whose ids hold an ordinal in a copy-id field above
    ``spi_support_channel``. Dropping them with their people and
    benefit units, each one's mass folded back onto the row it came from
    (``_frame_as_stage_saw``), gives the frame the stage wrote at the weights
    it left, to rounding, and the stored seats, carriers and band weights are
    read there, so a later copy of a donor is not read as a donor. That
    scoping also reverses the in-place rewrite of ``salary_sacrifice``, so
    ``frame`` must not be a frame already scoped or reversed: a second
    salary-sacrifice reversal refuses. Scaling each funding stratum's
    incumbents back to the stratum's whole mass then gives the weights the
    stage read. The stored layer must agree with
    itself (one carrier per donor, each parent household copied once, equal
    weights within a band, the mass record conserving the total) and, when
    the tape's band propensities are supplied (they need the licensed SPI
    tape), with the stage's own function rerun on the reconstructed
    pre-donor frame: the same source households in the same bands, the same
    carriers and the same band weights, in original and permuted row order.
    The seating is keyed on person ids, so the rerun needs no stage-time row
    order. Without the propensities the receipt says the seating was not
    recomputed. A row minted after the stage that the scoping leaves in
    place is refused by count, since the rerun would seat it as a household
    the stage saw. Problems land under ``band_donor_*`` keys.

    The receipt gives the layer in the forms of the stage's capped receipt,
    at every seating (microcosm#931): the donors and each band's donors in
    rounded distinct source households; each funding stratum with its donors
    so counted and its masses and factor withheld, as the stage's funding
    rows give them; and, for the funding, the stage's rule recomputed from
    the stored weights (``funding_within_share``), every stratum within the
    declared reallocation share. The checks compare the exact weights,
    factors and seats; the receipt writes none of them.
    """

    from microcosm.build.uk_runtime.national_frame import (
        uk_household_weight_kind,
        uk_national_frame,
    )
    from microcosm.build.uk_runtime.receipt_counts import (
        UK_WITHHELD,
        distinct_count,
        rounded_count,
        source_household_ids,
    )
    from microcosm.build.uk_runtime.spi_band_donors import (
        HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR,
        PERSON_IS_SPI_INCOME_BAND_CARRIER,
        SPI_INCOME_BAND_DONOR_DRAW_SALT,
        SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN,
        SPI_INCOME_BAND_DONOR_LOWER_BOUNDS,
        SPI_INCOME_BAND_DONOR_MASS_CHANGE_REASON,
        SPI_INCOME_BAND_DONOR_SEED,
        SPI_INCOME_BAND_MAXIMUM_REALLOCATION_SHARE,
        UK_SPI_INCOME_BAND_DONORS_STAGE_NAME,
        stack_spi_income_band_donors,
    )
    from microcosm.build.uk_runtime.spi_support import SPI_SUPPORT_COPY_ID_FIELD

    if HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR not in frame.table("household").columns:
        raise ValueError(
            "e8 identity receipt: the artifact carries no "
            f"{HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR!r} column, so the SPI income "
            "band donor layer is absent and there is nothing to receipt. "
            "Receipt the artifact with the tool at the commit that built it."
        )
    receipt: dict[str, object] = {
        "seed": SPI_INCOME_BAND_DONOR_SEED,
        "salt": SPI_INCOME_BAND_DONOR_DRAW_SALT,
    }
    mass_records = [
        record
        for record in frame.mass_log
        if record.reason == SPI_INCOME_BAND_DONOR_MASS_CHANGE_REASON
    ]
    if not mass_records:
        problems["band_donor_mass_record"] = "missing"
    else:
        record = mass_records[-1]
        receipt["mass"] = {
            "old_total": float(record.old_total),
            "new_total": float(record.new_total),
            "declared_factor": record.declared_factor,
        }
        if record.declared_factor != 1.0 or not np.isclose(
            record.new_total, record.old_total, rtol=1e-9, atol=0.0
        ):
            problems["band_donor_mass_record"] = [
                float(record.old_total),
                float(record.new_total),
                record.declared_factor,
            ]

    # The frame the donor stage wrote: every row minted after it dropped with
    # its people and benefit units, its mass folded back onto the row it came
    # from, so every remaining household carries the weight the stage left,
    # to rounding. The rerun mints its donors at ordinal 2 of the
    # spi_support_channel field, below every later field: a later row left in
    # scope would be seated as a household the stage saw, and break the
    # frame's ascending ids once the donors are appended after it.
    staged = _frame_as_stage_saw(frame, UK_SPI_INCOME_BAND_DONORS_STAGE_NAME)
    household = staged.table("household")
    minted_later = _households_minted_after(SPI_SUPPORT_COPY_ID_FIELD, household)
    if minted_later:
        raise ValueError(
            f"{minted_later} household row(s) left in the scope to the SPI "
            "income band donor stage hold an ordinal in a copy-id field minted "
            "after it (microcosm#931); the band-donor rerun would seat them as "
            "households the stage saw."
        )
    person = staged.table("person")
    benunit = staged.table("benunit")
    weights = np.asarray(staged.weights_for("household").values, dtype=float)
    is_donor = household[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR].astype(bool).to_numpy()
    donor_band = household[SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN].to_numpy(float)
    donor_source = (
        pd.to_numeric(household.loc[is_donor, "household_source_id"], errors="raise")
        .astype("int64")
        .to_numpy()
    )
    # Each donor's true source household, which the receipt counts by, as the
    # stage's receipt does: a clone's donor and a one-clone donor of the same
    # survey household are one source (microcosm#931).
    donor_sources = source_household_ids(
        household.loc[is_donor], stage=UK_SPI_INCOME_BAND_DONORS_STAGE_NAME
    )
    donor_bands = donor_band[is_donor]
    receipt["donor_households"] = rounded_count(
        distinct_count(donor_sources, np.ones(len(donor_sources), dtype=bool))
    )
    stored_seats = pd.Series(donor_band[is_donor], index=donor_source).sort_index()

    # Stored-layer consistency.
    layer: dict[str, int] = {}
    if not stored_seats.index.is_unique:
        layer["source_households_copied_twice"] = int(
            stored_seats.index.duplicated().sum()
        )
    undeclared = ~np.isin(donor_band[is_donor], SPI_INCOME_BAND_DONOR_LOWER_BOUNDS)
    if undeclared.any():
        layer["donors_in_undeclared_bands"] = int(undeclared.sum())
    if (donor_band[~is_donor] != 0.0).any():
        layer["incumbents_carrying_a_band"] = int((donor_band[~is_donor] != 0.0).sum())
    carriers = person[PERSON_IS_SPI_INCOME_BAND_CARRIER].astype(bool)
    carriers_per_household = (
        person.loc[carriers, "person_household_id"].value_counts().to_dict()
    )
    donor_ids = household.loc[is_donor, "household_id"].tolist()
    without_one = sum(
        1 for value in donor_ids if carriers_per_household.get(value, 0) != 1
    )
    if without_one or len(carriers_per_household) != len(donor_ids):
        layer["donors_without_exactly_one_carrier"] = int(without_one)
    # Each band's donors in rounded distinct source households, the form the
    # stage's capped receipt gives them in. A band keeps one donor weight
    # within each geographic clone, since each clone funds its donors at its
    # own mass scale (microcosm#1815): each is held here and against the
    # rerun below, never written.
    band_rows: list[dict[str, object]] = []
    clone_column = ladder_clone_index_column("household")
    row_clone = (
        household[clone_column].to_numpy(dtype=np.int64)
        if clone_column in household.columns
        else np.zeros(len(household), dtype=np.int64)
    )
    band_weight: dict[tuple[int, int], float] = {}
    unequal = 0
    for band in SPI_INCOME_BAND_DONOR_LOWER_BOUNDS:
        in_band = is_donor & (donor_band == band)
        uneven = False
        for clone in np.unique(row_clone[in_band]).tolist():
            band_weights = weights[in_band & (row_clone == clone)]
            if not np.allclose(band_weights, band_weights[0], rtol=1e-9, atol=1e-6):
                uneven = True
            band_weight[(int(band), int(clone))] = float(band_weights[0])
        unequal += int(uneven)
        band_rows.append(
            {
                "lower_bound": int(band),
                "donor_households": rounded_count(
                    distinct_count(donor_sources, donor_bands == band)
                ),
            }
        )
    if unequal:
        layer["bands_with_unequal_donor_weights"] = unequal
    if layer:
        problems["band_donor_layer"] = layer
    receipt["bands"] = band_rows

    # The weights the stage read: every funding stratum's incumbents (a
    # region, within its geographic clone where the frame carries clones)
    # gave up the stratum's donor mass in proportion, so scaling them back to
    # the stratum's whole mass restores them.
    strata, factor = _band_donor_funding_factors(household, weights)
    if factor is None:
        problems["band_donor_funding"] = "a donor stratum has no incumbent mass"
        return receipt
    # The funding rows in the stage's form at every seating: each stratum and
    # its donors in rounded distinct source households, its masses and factor
    # withheld (microcosm#931), and the stage's funding rule for the factors.
    donor_strata = strata[is_donor]
    receipt["funding"] = [
        {
            "stratum": str(stratum),
            "donor_households": rounded_count(
                distinct_count(donor_sources, donor_strata == stratum)
            ),
            "incumbent_mass": UK_WITHHELD,
            "donor_mass": UK_WITHHELD,
            "factor": UK_WITHHELD,
        }
        for stratum in sorted(factor.index, key=str)
    ]
    # Every stratum's incumbents keep from one less the declared share to all
    # of its mass. Rebuilt from the stored weights, the factors carry the
    # stage's exact-total correction, which lands on one incumbent row and
    # can move a small stratum's factor by far more than the few ulps the
    # stage holds its own factors to, so they are held at E8's weight
    # tolerance (_BAND_DONOR_FUNDING_RTOL).
    rebuilt = factor.to_numpy(dtype=float)
    floor = 1.0 - SPI_INCOME_BAND_MAXIMUM_REALLOCATION_SHARE
    within_share = bool(
        (
            (rebuilt >= floor * (1.0 - _BAND_DONOR_FUNDING_RTOL))
            & (rebuilt <= 1.0 + _BAND_DONOR_FUNDING_RTOL)
        ).all()
    )
    receipt["funding_within_share"] = within_share
    if not within_share:
        problems["band_donor_funding_share"] = (
            "a funding stratum's incumbents kept less than one less the declared "
            "reallocation share of its mass"
        )
    pre_weights = weights[~is_donor] / pd.Series(strata[~is_donor]).map(
        factor
    ).to_numpy(dtype=float)
    pre_household = (
        household.loc[~is_donor]
        .drop(
            columns=[
                HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR,
                SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN,
            ]
        )
        .reset_index(drop=True)
    )
    donor_id_set = set(donor_ids)
    pre_person_rows = ~person["person_household_id"].isin(donor_id_set)
    pre_person = (
        person.loc[pre_person_rows]
        .drop(columns=[PERSON_IS_SPI_INCOME_BAND_CARRIER])
        .reset_index(drop=True)
    )
    pre_benunit = benunit.loc[
        benunit["benunit_id"].isin(set(pre_person["person_benunit_id"]))
    ].reset_index(drop=True)
    stored_carriers = set(
        pd.to_numeric(person.loc[carriers, "person_source_id"], errors="raise")
        .astype("int64")
        .tolist()
    )

    if propensity is None or band_taxpayers is None:
        receipt["seating_recomputed"] = False
        receipt["seating_scope"] = (
            "not recomputed: the propensities come from the licensed SPI tape; "
            "pass --spi-tab to rerun the seating from ids"
        )
        return receipt
    period = int(uk_time_period(frame))

    def recompute(person_t, household_t, weights_t):
        result = stack_spi_income_band_donors(
            uk_national_frame(
                person=person_t,
                benunit=pre_benunit,
                household=household_t,
                time_period=uk_time_period(frame),
                weight_kind=uk_household_weight_kind(frame),
                household_weights=weights_t,
            ),
            propensity=propensity,
            band_taxpayers=band_taxpayers,
            seed=SPI_INCOME_BAND_DONOR_SEED,
            taxpayer_period=period,
        )
        table = result.frame.table("household")
        seated = table[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR].astype(bool)
        seats = pd.Series(
            table.loc[seated, SPI_INCOME_BAND_DONOR_LOWER_BOUND_COLUMN].to_numpy(float),
            index=pd.to_numeric(table.loc[seated, "household_source_id"])
            .astype("int64")
            .to_numpy(),
        ).sort_index()
        people = result.frame.table("person")
        carrier_ids = set(
            pd.to_numeric(
                people.loc[
                    people[PERSON_IS_SPI_INCOME_BAND_CARRIER].astype(bool),
                    "person_source_id",
                ]
            )
            .astype("int64")
            .tolist()
        )
        # Each band's donor weight in each clone: its planned weight at the
        # clone's own mass scale.
        clone_weights = {
            (int(row["lower_bound"]), clone): float(row["planned_donor_weight"]) * scale
            for row in result.band_rows
            for clone, scale in enumerate(result.clone_mass_scales)
        }
        return seats, carrier_ids, result.evidence(), clone_weights

    seats, carrier_ids, evidence, recomputed_weight = recompute(
        pre_person, pre_household, pre_weights
    )
    receipt["seating_recomputed"] = True
    # Full or capped, as the stage's receipt says (microcosm#931). The mass
    # scale enters the band weights compared below and is not written.
    receipt["seating_scale"] = evidence["seating_scale"]
    missing = int((~stored_seats.index.isin(seats.index)).sum())
    extra = int((~seats.index.isin(stored_seats.index)).sum())
    if missing or extra:
        problems["band_donor_seats_stored"] = {"missing": missing, "extra": extra}
    else:
        moved = int((seats.to_numpy() != stored_seats.to_numpy()).sum())
        if moved:
            problems["band_donor_bands_stored"] = moved
    if carrier_ids != stored_carriers:
        problems["band_donor_carriers_stored"] = len(carrier_ids ^ stored_carriers)
    stored_bands = {band for band, _ in band_weight}
    weight_off = sorted(
        {
            band
            for (band, clone), stored_weight in band_weight.items()
            if (band, clone) not in recomputed_weight
            or not np.isclose(
                stored_weight, recomputed_weight[(band, clone)], rtol=1e-9, atol=1e-6
            )
        }
        | {
            int(band)
            for band in SPI_INCOME_BAND_DONOR_LOWER_BOUNDS
            if int(band) not in stored_bands
        }
    )
    if weight_off:
        problems["band_donor_weights_stored"] = weight_off

    # A frame keeps its group tables sorted by id, so the permutation is over
    # the person rows, the table the candidates are read from.
    rng = np.random.default_rng(permutation_seed)
    permuted_seats, permuted_carriers, _, _ = recompute(
        pre_person.iloc[rng.permutation(len(pre_person))].reset_index(drop=True),
        pre_household,
        pre_weights,
    )
    if not (permuted_seats.equals(seats) and permuted_carriers == carrier_ids):
        problems["band_donor_seats_permutation"] = True
    return receipt


def _band_donor_funding_factors(
    household: pd.DataFrame, weights: np.ndarray
) -> tuple[np.ndarray, pd.Series | None]:
    """Each household's funding stratum, and each stratum's funding factor.

    ``household`` and ``weights`` are the frame the SPI income band donor
    stage wrote (``_frame_as_stage_saw``). The stage scaled every incumbent
    of a stratum (a region, within its geographic clone where the frame
    carries clones) by one factor and gave the rest of the stratum's mass to
    its donors, so the incumbents' mass over the stratum's whole mass is that
    factor, to rounding. The factor is None where a stratum holds no
    incumbent mass, which no stage-written frame does.
    """

    from microcosm.build.uk_runtime.spi_band_donors import (
        HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR,
        _funding_strata,
    )

    is_donor = household[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR].astype(bool).to_numpy()
    strata = _funding_strata(household).to_numpy()
    stratum_mass = pd.Series(weights).groupby(strata).sum()
    incumbent_mass = pd.Series(weights[~is_donor]).groupby(strata[~is_donor]).sum()
    if (incumbent_mass.reindex(stratum_mass.index).fillna(0.0) <= 0.0).any():
        return strata, None
    return strata, incumbent_mass / stratum_mass.reindex(incumbent_mass.index)


def _band_donor_seating_inputs(
    frame, spi_tab: Path | None
) -> tuple[pd.DataFrame | None, dict[int, float] | None]:
    """The stage's band target table and the build year's Table 2.5 taxpayers.

    Built exactly as the stage builds them, from the verified licensed tape
    and the packaged Table 3.11 region shares; ``(None, None)`` without a
    tape.
    """

    from microcosm.build.uk_runtime.spi_band_donors import (
        load_hmrc_itl_band_taxpayers,
        spi_income_band_donor_propensity,
    )
    from microcosm.build.uk_runtime.spi_income import (
        load_spi_donor_age_model,
        read_spi_donor_tape,
        verify_spi_donor_identity,
    )

    if spi_tab is None:
        return None, None
    identity = verify_spi_donor_identity(spi_tab)
    period = int(uk_time_period(frame))
    propensity = spi_income_band_donor_propensity(
        read_spi_donor_tape(identity.path),
        age_model=load_spi_donor_age_model(period),
    )
    return propensity, load_hmrc_itl_band_taxpayers(period)


def e8_identity_receipt(
    frame,
    *,
    permutation_seed: int,
    spi_tab: Path | None = None,
) -> dict[str, object]:
    """Receipt E8 deterministic layers under row permutation by entity id.

    Covered: (1) the clone-pair structure - every pre-clone household, the
    support split's copies included, has exactly one clone paired by the
    clone stage's id offset; before the #970 anchor their paired weights
    agree to the exact-total correction tolerance and their half-masses
    match, after it the clone side never exceeds the original and the anchor
    recomputed from the reconstructed pre-anchor halves reproduces the
    stored weights in original and reversed person order; (2) the CGT
    support split (microcosm#1045) recomputed from the folded pre-split
    frame with the stage's own helpers - the wealthiest households of each
    Table 3 income band (bands from the stored income components under the
    policy parameters, wealth from the stored columns, support masses from
    the vendored joint) divided into ``ceil(K x w / 60)`` copies at ``w / n``,
    ``K`` the geographic clone count -
    in original and permuted row order, against the stored copies, counts,
    family weights, flags and mass record; (3) the student-loan plan column
    recomputed in full (identity-keyed top-ups at the release calibration
    year) in original and permuted row order against the stored column;
    (4) the SPI income band donors (microcosm#1063) - the stored layer's
    structure, equal band weights, funding within the declared share and
    conserving mass record, and, with the licensed SPI tape (``spi_tab``),
    the identity-keyed seating rerun on the reconstructed pre-donor frame in
    original and permuted row order, given in the forms of the stage's
    capped receipt;
    (5) the CGT residential split (microcosm#1063) recomputed from the folded
    pre-split frame with the stage's own function - the solved probability
    carried as arm weights - in original and permuted row order against the
    stored arms, indices, weights, probabilities and residential gains. The
    clone-pair and support-split checks run on the frame with the arms folded
    onto their sources, the state those layers were written in; the
    band-donor check runs on the frame ``spi_income_band_donors`` wrote, every
    row minted after it (the high-value home copies of
    ``high_value_home_support`` too) folded onto the row it came from
    (``_frame_as_stage_saw``).
    Every CGT layer ran before ``salary_sacrifice``, whose conversion
    rewrites a converted record's pay in place, so the recomputes first
    reverse it from the stage's pre-conversion pay carrier
    (``_pre_salary_sacrifice_frame``).
    The A&S prior amounts (overwritten by the Table 3 redraw and its
    sub-AEA remainder mapping), the redraw's seeded within-band draws
    (covered by the merged #560 embedded published-surface tests), and the
    salary-sacrifice QRF and conversion (the pre-conversion state is
    consumed by the stage) are covered by twin-build determinism.
    """

    from microcosm.build.uk_runtime.cgt_asset_type import (
        load_hmrc_cgt_asset_type_facts,
    )
    from microcosm.build.uk_runtime.cgt_imputation import uk_cgt_policy_parameters
    from microcosm.build.uk_runtime.cgt_residential_split import (
        HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE,
    )
    from microcosm.build.uk_runtime.cgt_structure import HOUSEHOLD_IS_CGT_CLONE
    from microcosm.build.uk_runtime.cgt_support import (
        CGT_SUPPORT_COPIES_COLUMN,
        HOUSEHOLD_IS_CGT_SUPPORT_COPY,
    )
    from microcosm.build.uk_runtime.frs_release import load_uk_frs_release
    from microcosm.build.uk_runtime.hmrc_capital_gains import (
        load_hmrc_cgt_joint_distribution,
    )
    from microcosm.build.uk_runtime.student_loans import (
        assign_student_loan_plans,
        load_slc_liable_stocks,
    )

    problems: dict[str, object] = {}
    person = frame.table("person")

    # The split's income-band proxy, the anchor and the residential split
    # read the same policy parameters (the tapered Personal Allowance and
    # the annual exempt amount) at the frame's build period.
    parameters = uk_cgt_policy_parameters(uk_time_period(frame))

    # Every CGT layer ran before salary_sacrifice, which rewrites a converted
    # record's pay and employee contribution in place; the recomputes band
    # on the income those stages saw, restored from the stage's carrier.
    pre_sacrifice = _pre_salary_sacrifice_frame(frame)

    # (5) Residential split recomputed from the folded pre-split frame; the
    # CGT layers below it are then checked with the arms folded away.
    residential_split = _e8_residential_split(
        pre_sacrifice,
        problems,
        parameters=parameters,
        facts=load_hmrc_cgt_asset_type_facts(),
        permutation_seed=permutation_seed,
    )
    cgt_frame = _drop_stacked_layers(
        pre_sacrifice, [HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE]
    )
    household = cgt_frame.table("household")

    # (1) Clone-pair structure over every household: the support split's
    # copies are pre-clone rows with clones of their own.
    is_clone = household[HOUSEHOLD_IS_CGT_CLONE].astype(bool).to_numpy()
    if int((~is_clone).sum()) != int(is_clone.sum()):
        problems["clone_half_counts"] = [int((~is_clone).sum()), int(is_clone.sum())]
    clone_pairs = _e8_clone_pairs(cgt_frame, problems, parameters=parameters)

    # (2) Support split recomputed from the folded pre-split frame. Same
    # contract as the E6 NHS check: age_tail runs immediately after
    # frs_spine, so the split classified each household by its oldest-adult
    # carrier on the disaggregated age surface stored in the artifact.
    support_split = _e8_support_split(
        cgt_frame,
        problems,
        distribution=load_hmrc_cgt_joint_distribution(),
        parameters=parameters,
        permutation_seed=permutation_seed,
    )

    # (4) SPI income band donors: the seating reconstructed from ids, on the
    # frame spi_income_band_donors wrote. The check scopes the artifact itself
    # to it (``_frame_as_stage_saw``), every layer stacked after
    # spi_income_band_donors folded away; that scoping reverses the
    # salary-sacrifice conversion on its own, so it takes ``frame``, not the
    # reversed ``cgt_frame``.
    propensity, band_taxpayers = _band_donor_seating_inputs(frame, spi_tab)
    band_donors = _e8_band_donors(
        frame,
        problems,
        propensity=propensity,
        band_taxpayers=band_taxpayers,
        permutation_seed=permutation_seed,
    )

    # (3) Student-loan plan recomputed in full.
    stocks = load_slc_liable_stocks()
    year = load_uk_frs_release().calibration_year
    recomputed = assign_student_loan_plans(frame, stocks=stocks, year=year)
    stored_plan = person.set_index("person_id")["student_loan_plan"]
    recomputed_plan = (
        recomputed.frame.table("person")
        .set_index("person_id")["student_loan_plan"]
        .reindex(stored_plan.index)
    )

    # Compared by value: the stored column comes back from HDF5 under one
    # string dtype and the recomputed one under another, and ``Series.equals``
    # calls two equal columns of different string dtypes unequal.
    def plans_equal(left: pd.Series, right: pd.Series) -> bool:
        return bool(
            np.array_equal(
                left.astype(object).to_numpy(), right.astype(object).to_numpy()
            )
        )

    plan_matches_store = plans_equal(stored_plan, recomputed_plan)
    permuted_result = assign_student_loan_plans(
        _reverse_rows(frame), stocks=stocks, year=year
    )
    permuted_plan = (
        permuted_result.frame.table("person")
        .set_index("person_id")["student_loan_plan"]
        .reindex(stored_plan.index)
    )
    plan_permutation_stable = plans_equal(recomputed_plan, permuted_plan)
    if not plan_matches_store:
        problems["student_loan_plan_stored"] = True
    if not plan_permutation_stable:
        problems["student_loan_plan_permutation"] = True

    return {
        "check": "uk_e8_identity_stability",
        "carrier_age_basis": "stage_time_disaggregated",
        "permutation_seed": permutation_seed,
        "identical_under_permutation": not any(
            key.endswith("_permutation") for key in problems
        ),
        "clone_pairs": clone_pairs,
        "pre_salary_sacrifice_restored": pre_sacrifice is not frame,
        "support_split": support_split,
        "band_donors": band_donors,
        "residential_split": residential_split,
        "permutation_mismatches": {
            key: value
            for key, value in problems.items()
            if key.endswith("_permutation")
        },
        "matches_stored_columns": not any(
            not key.endswith("_permutation") for key in problems
        ),
        "stored_column_mismatches": {
            key: value
            for key, value in problems.items()
            if not key.endswith("_permutation")
        },
        "tolerance_policy": (
            "anchored clone pairs: recomputed #970 anchor weights rtol 1e-9 / "
            "atol 1e-6, reversed-order recompute exact; unanchored clone-pair "
            "weights and half-masses: rtol 1e-12 / atol 1e-6 "
            "(the exact-total correction may move single weights by bit "
            "corrections); support-split family weights: each member's clone "
            "pair sum against w / n at rtol 1e-9 / atol 1e-6 (the fold and "
            "the anchor each cost one float rounding generation); "
            "support-split mass record: new_total against old_total at rtol "
            "1e-9; support-split copy counts, at any K: for a family of more "
            "than three members, exactly the count of a weight w with "
            "fl(w / n) == c where at least four members show their two clone "
            "halves at equal weights and every member that does shares the "
            "pair sum c, whatever the others carry, or, where every member's "
            "pair sum is c but fewer "
            "show equal halves, with fl(w / n) within one float of c, or two "
            "where c sits within two floats of a power of two; either run "
            "can reach across the count's step from the floats next to it "
            "(at K = 1, the multiple of 60 itself), where it does not report "
            "a family split consistently into one copy more or fewer; for "
            "every other family, between the counts at the folded family "
            "weight times 1 - 1e-9 and 1 + 1e-9, which for a household whose "
            "source-scaled weight K x w lies within a relative 1e-9 of a "
            "multiple of 60 (at K = 1, its own weight) does not report one "
            "split consistently into one copy more; copies_recomputed is the "
            "exact recount from the re-summed fold; support-split families: "
            "a household the rule selects is possibly a family where its "
            "count at the folded weight times 1 + 1e-9 exceeds one and "
            "possibly whole where its count at the folded weight times "
            "1 - 1e-9 is one, its stored state accepted in between, or the "
            "held counts where the count is held; support-split flags and "
            "student_loan_plan: exact equality; "
            "band-donor seats, bands and "
            "carriers: exact equality; band-donor weights within a band and "
            "against the rerun: rtol 1e-9 / atol 1e-6; band-donor funding "
            "factors: rebuilt from the stored weights, each from one less the "
            "declared reallocation share to one at rtol 1e-9 (they carry the "
            "stage's exact-total correction); band-donor mass "
            "record: new_total against old_total at rtol 1e-9 with declared "
            "factor one; residential-split arms, indices and residential "
            "gains: exact equality; residential-split weights against the "
            "rerun: rtol 1e-9 / atol 1e-6; probabilities: rtol 1e-9; mass "
            "record: new_total against old_total at rtol 1e-9 with declared "
            "factor one"
        ),
        "columns_by_entity": {
            "household": [
                HOUSEHOLD_IS_CGT_CLONE,
                HOUSEHOLD_IS_CGT_SUPPORT_COPY,
                CGT_SUPPORT_COPIES_COLUMN,
                HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE,
                "cgt_residential_clone_index",
                "household_weight",
            ],
            "person": [
                "student_loan_plan",
                "cgt_residential_probability",
                "capital_gains_residential_property",
            ],
        },
        "qrf_draw_columns_scope": (
            "excluded: the A&S prior amounts (overwritten by the Table 3 "
            "redraw and its sub-AEA remainder mapping), the redraw's seeded "
            "within-band draws (the merged #560 embedded published-surface "
            "tests cover the amounts logic), and the salary-sacrifice QRF "
            "and conversion (the pre-conversion column state is consumed "
            "by the stage) are covered by twin-build determinism"
        ),
    }


def e9_identity_receipt(
    frame,
    *,
    permutation_seed: int,
) -> dict[str, object]:
    """Recompute the E9 UC deduction attributes in original and permuted order.

    The four benunit columns are pure functions of ``benunit_id`` and the
    household region under the committed resource, so they are re-derived
    here in full and compared with the stored artifact. The stage runs
    before the CGT support split and the clone, which copy the completed
    columns onto re-keyed rows (support copies and clones); those rows are
    excluded and their count is reported, since their ids are not the ids
    the stage drew on. A split root keeps its ids and stays in scope.
    """

    from microcosm.build.uk_runtime.cgt_structure import HOUSEHOLD_IS_CGT_CLONE
    from microcosm.build.uk_runtime.cgt_support import HOUSEHOLD_IS_CGT_SUPPORT_COPY
    from microcosm.build.uk_runtime.uc_deduction_attributes import (
        UC_DEDUCTION_OUTPUT_COLUMNS,
        UK_UC_DEDUCTION_ATTRIBUTES_DECLARED_SEEDS,
        _banded_rate_mapping,
        _identity_float32_uniforms,
        load_uc_deduction_distributions,
        map_uniform_to_categorical,
        validate_uc_deduction_resource,
    )

    resource = load_uc_deduction_distributions()
    validate_uc_deduction_resource(resource)
    person = frame.table("person")
    benunit = frame.table("benunit")
    household = frame.table("household")
    copied_flags = [
        column
        for column in (HOUSEHOLD_IS_CGT_CLONE, HOUSEHOLD_IS_CGT_SUPPORT_COPY)
        if column in household.columns
    ]
    copied_households = (
        household[copied_flags].astype(bool).any(axis=1)
        if copied_flags
        else pd.Series(False, index=household.index)
    )
    copied_ids = set(household.loc[copied_households, "household_id"])
    benunit_household = person.drop_duplicates("person_benunit_id").set_index(
        "person_benunit_id"
    )["person_household_id"]
    benunit_scope = ~benunit["benunit_id"].map(benunit_household).isin(copied_ids)
    scoped = benunit.loc[benunit_scope.to_numpy()].reset_index(drop=True)
    region_by_household = household.set_index("household_id")["region"]

    def recompute(benunit_t: pd.DataFrame) -> pd.DataFrame:
        ids = benunit_t["benunit_id"].to_numpy()
        regions = (
            benunit_t["benunit_id"]
            .map(benunit_household)
            .map(region_by_household)
            .map(_enum_name)
            .to_numpy(dtype=object)
        )
        u = _identity_float32_uniforms(
            ids,
            seed=UK_UC_DEDUCTION_ATTRIBUTES_DECLARED_SEEDS["uc_deduction_random_draw"],
            salt="uc_deduction_random_draw",
        )
        v = _identity_float32_uniforms(
            ids,
            seed=UK_UC_DEDUCTION_ATTRIBUTES_DECLARED_SEEDS[
                "uc_deduction_type_random_draw"
            ],
            salt="uc_deduction_type_random_draw",
        )
        mapping = _banded_rate_mapping(u, regions, resource)
        combination = map_uniform_to_categorical(
            v, gate=mapping.rates > 0.0, resource=resource
        )
        return pd.DataFrame(
            {
                "uc_deduction_random_draw": u,
                "uc_deduction_type_random_draw": v,
                "uc_latent_deduction_rate": mapping.rates,
                "uc_deduction_combination": combination.astype(str),
            },
            index=ids,
        )

    original = recompute(scoped)
    rng = np.random.default_rng(permutation_seed)
    permuted = recompute(
        scoped.iloc[rng.permutation(len(scoped))].reset_index(drop=True)
    )
    stored = benunit.set_index("benunit_id")
    permutation_mismatches: list[str] = []
    stored_mismatches: list[str] = []
    stored_columns_missing: list[str] = []
    for column in UC_DEDUCTION_OUTPUT_COLUMNS:
        left = original[column]
        right = permuted[column].reindex(left.index)
        if not np.array_equal(left.to_numpy(), right.to_numpy()):
            permutation_mismatches.append(column)
        if column not in stored.columns:
            stored_columns_missing.append(column)
            continue
        kept = stored[column].reindex(left.index)
        if column == "uc_deduction_combination":
            equal = np.array_equal(
                left.to_numpy().astype(str), kept.map(_enum_name).to_numpy().astype(str)
            )
        else:
            equal = np.array_equal(left.to_numpy(), kept.to_numpy(dtype=float))
        if not equal:
            stored_mismatches.append(column)
    return {
        "check": "uk_e9_identity_stability",
        "permutation_seed": permutation_seed,
        "identical_under_permutation": not permutation_mismatches,
        "matches_stored_columns": not stored_mismatches and not stored_columns_missing,
        "permutation_mismatches": {"benunit": permutation_mismatches}
        if permutation_mismatches
        else {},
        "stored_mismatches": {"benunit": stored_mismatches}
        if stored_mismatches
        else {},
        "stored_columns_missing": {"benunit": stored_columns_missing}
        if stored_columns_missing
        else {},
        "columns_by_entity": {"benunit": list(UC_DEDUCTION_OUTPUT_COLUMNS)},
        "benunits_recomputed": int(len(scoped)),
        "benunits_excluded_as_copies": int(len(benunit) - len(scoped)),
        "entity_row_counts": {
            entity: int(len(frame.table(entity))) for entity in frame.entities
        },
    }


#: The sidecar key the spine build records its geographic clone count under,
#: and the stage whose receipt records the count it counted its copies on
#: (microcosm#931).
_SIDECAR_CLONE_COUNT_KEY = "geographic_clone_count"
_CGT_SUPPORT_SPLIT_STAGE = "cgt_support_split"


def _read_sidecar(path: Path) -> dict[str, object]:
    """The spine's build sidecar, refused unless it is a JSON object."""

    try:
        sidecar = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("The spine sidecar is not valid JSON.") from error
    if not isinstance(sidecar, dict):
        raise ValueError("The spine sidecar is not a JSON object.")
    return sidecar


def _is_clone_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def geographic_clone_counts(
    frame,
    *,
    sidecar: Mapping[str, object] | None = None,
    input_h5: Path | None = None,
) -> dict[str, int | None]:
    """The frame's geographic clone count ``K``, checked against its spine.

    The frame carries ``K`` as its household clone indices, 0 to ``K - 1``
    (``geographic_clones.geographic_clone_count``; a frame without them is
    one clone). Given the spine's build ``sidecar``, ``K`` must also be the
    count the spine build recorded (``geographic_clone_count``) and, where
    the spine ran ``cgt_support_split``, the count that stage's receipt says
    it counted its copies on; and a sidecar that records its spine's file
    digest must name ``input_h5``. The receipts scale by ``K`` and E4's
    engine refuses any other count, so the tool refuses a disagreement by
    count, and a missing record or another file in a fixed sentence
    (microcosm#931). Returns the counts by source, ``None`` for a stage the
    spine did not run.
    """

    counts: dict[str, int | None] = {
        "frame": geographic_clone_count(frame.table("household"))
    }
    if sidecar is None:
        return counts
    recorded_output = sidecar.get("output")
    digest = (
        recorded_output.get("sha256") if isinstance(recorded_output, Mapping) else None
    )
    if isinstance(digest, str) and input_h5 is not None:
        hasher = hashlib.sha256()
        with Path(input_h5).open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                hasher.update(block)
        if hasher.hexdigest() != digest:
            raise ValueError(
                "The spine sidecar records another H5 file than --input-h5: its "
                "output digest differs."
            )
    recorded = sidecar.get(_SIDECAR_CLONE_COUNT_KEY)
    if not _is_clone_count(recorded):
        raise ValueError(
            f"The spine sidecar records no {_SIDECAR_CLONE_COUNT_KEY}, so the "
            "frame's geographic clone count cannot be checked against the "
            "spine's (microcosm#931)."
        )
    counts["sidecar"] = int(recorded)
    stages = sidecar.get("stages")
    if not isinstance(stages, list):
        raise ValueError("The spine sidecar records no stage list.")
    counts[_CGT_SUPPORT_SPLIT_STAGE] = None
    if _CGT_SUPPORT_SPLIT_STAGE in stages:
        evidence = sidecar.get("stage_evidence")
        receipt = (
            evidence.get(_CGT_SUPPORT_SPLIT_STAGE)
            if isinstance(evidence, Mapping)
            else None
        )
        parameters = receipt.get("parameters") if isinstance(receipt, Mapping) else None
        stage_count = (
            parameters.get("clone_count") if isinstance(parameters, Mapping) else None
        )
        if not _is_clone_count(stage_count):
            raise ValueError(
                f"The spine sidecar's {_CGT_SUPPORT_SPLIT_STAGE} receipt records "
                "no clone_count, so the count it counted its copies on cannot be "
                "checked (microcosm#931)."
            )
        counts[_CGT_SUPPORT_SPLIT_STAGE] = int(stage_count)
    if len({count for count in counts.values() if count is not None}) != 1:
        stage = counts[_CGT_SUPPORT_SPLIT_STAGE]
        if stage is None:
            named = "The frame's geographic clone count and the spine sidecar's"
            found = f"frame {counts['frame']}, sidecar {counts['sidecar']}"
        else:
            named = (
                "The frame's geographic clone count, the spine sidecar's and the "
                f"one {_CGT_SUPPORT_SPLIT_STAGE} counted its copies on"
            )
            found = (
                f"frame {counts['frame']}, sidecar {counts['sidecar']}, "
                f"{_CGT_SUPPORT_SPLIT_STAGE} {stage}"
            )
        raise ValueError(
            f"{named} are not one count ({found}); every receipt reads one clone "
            "count (microcosm#931)."
        )
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-h5", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--check", choices=("e4", "e5", "e6", "e7", "e8", "e9"), default="e4"
    )
    parser.add_argument("--permutation-seed", type=int, default=123)
    parser.add_argument(
        "--spi-tab",
        type=Path,
        default=None,
        help=(
            "Licensed SPI public use tape (put2324uk.tab). With it the e8 "
            "receipt reruns the income band donor seating from ids; without "
            "it that layer is checked for structure and mass only."
        ),
    )
    parser.add_argument(
        "--spine-sidecar",
        type=Path,
        default=None,
        help=(
            "The spine's build sidecar (<spine>.build.json). The tool then "
            "checks the frame's geographic clone count against the sidecar's "
            "and the one cgt_support_split counted its copies on, refusing by "
            "count where they differ, and refuses a sidecar whose output "
            "digest is not --input-h5's."
        ),
    )
    args = parser.parse_args()

    frame, _provenance = load_uk_national_frame(args.input_h5)
    # Every draw these receipts replay is keyed on the build's identifiers; a
    # release carries them beside its renumbered ones (microcosm#1194).
    frame = uk_build_identifier_frame(frame)
    # The receipts decode copy ids at the copy-id table's declared radices
    # (microcosm#931); a spine minted by the rule the table replaced is
    # refused once, here, before any receipt reads it.
    _require_copy_ids_on_the_declared_table(frame.table("household"))
    # The geographic clone count K every receipt reads, checked against the
    # spine's sidecar where one is given (microcosm#931).
    clones = geographic_clone_counts(
        frame,
        sidecar=None
        if args.spine_sidecar is None
        else _read_sidecar(args.spine_sidecar),
        input_h5=args.input_h5,
    )
    if args.check == "e4":
        from microcosm.build.uk_runtime.take_up_contract import load_uk_take_up_contract
        from microcosm.frame.adapters.policyengine_uk import PolicyEngineUKEngine

        # E4's stages drew on every geographic clone of the raw FRS rows,
        # before the SPI rows were stacked, and its take-up targets are
        # unweighted int(rate * n_units) within each clone: recompute on the
        # survey channel only, or every target moves with the synthetic rows
        # (the post-#717 scoping rule the E5 receipt already applies), at the
        # weights the stages read, as far as the artifact restores them. The
        # engine runs clone by clone at the spine's clone count, as the
        # stages' did. The scope drops every row the SPI support channel
        # copied, the only rows spi_copy_areas rewrites, and every copy, the
        # only rows high_value_home_support places again and
        # childcare_copy_take_up re-draws, so their rewrites are taken back
        # too and brma and the childcare columns are compared (microcosm#931).
        population_policy = uk_take_up_population_policy(uk_time_period(frame))
        receipt = e4_identity_receipt(
            _frame_as_draw_stages_saw(
                frame, state_pension_age=population_policy.state_pension_age
            ),
            contract=load_uk_take_up_contract(),
            count_resource=load_brma_count_resource(),
            engine=PolicyEngineUKEngine(clones=clones["frame"]),
            permutation_seed=args.permutation_seed,
            population_policy=population_policy,
            reversed_stages=(
                *_reversals_applied(frame, UK_SPI_INCOME_BAND_DONORS_STAGE_NAME),
                *_E4_COPY_ONLY_STAGES,
            ),
        )
        ok = bool(
            receipt["identical_under_permutation"] and receipt["matches_stored_columns"]
        )
    elif args.check == "e5":
        # E5's wealth stages run after the SPI support rows are stacked and
        # before the high-value home copies and the CGT layers. The regional
        # property uprating's mean is over FRS-base owners, and the area home
        # values rank every owner of a region at the stage's weights, so a
        # frame still carrying the later copies shifts both and the
        # recomputation stops matching what the stages stored. Scope to the
        # population the stages saw, at the weights they read. The one later
        # stage that writes either property column is high_value_home_support,
        # which reads a home again on its own copies alone
        # (microcosm#1815); the scope drops every copy, so its rewrite is
        # taken back and both columns are compared. A frame that leaves no
        # stored column to compare, a release among them, is refused rather
        # than passed.
        receipt = e5_identity_receipt(
            _frame_as_stage_saw(frame, _E5_FIRST_STAGE),
            permutation_seed=args.permutation_seed,
            reversed_stages=(
                *_reversals_applied(frame, _E5_FIRST_STAGE),
                *_E5_COPY_ONLY_STAGES,
            ),
        )
        ok = bool(
            receipt["identical_under_permutation"] and receipt["matches_stored_columns"]
        )
    elif args.check == "e7":
        # E7's own layer is the support-channel stack, which is defined over
        # the whole frame including the rows it stacks — so unlike e4/e5 this
        # receipt deliberately does NOT scope to the unstacked rows.
        receipt = e7_identity_receipt(
            frame,
            permutation_seed=args.permutation_seed,
        )
        ok = bool(
            receipt["identical_under_permutation"] and receipt["matches_stored_columns"]
        )
    elif args.check == "e6":
        receipt = e6_identity_receipt(
            frame,
            permutation_seed=args.permutation_seed,
        )
        ok = bool(
            receipt["identical_under_permutation"] and receipt["matches_stored_columns"]
        )
    elif args.check == "e9":
        # E9 drew on every benunit present after the SPI stack and before the
        # CGT support split and clone; the block excludes the support copies
        # and the clones itself.
        receipt = e9_identity_receipt(
            frame,
            permutation_seed=args.permutation_seed,
        )
        ok = bool(
            receipt["identical_under_permutation"] and receipt["matches_stored_columns"]
        )
    else:
        receipt = e8_identity_receipt(
            frame,
            permutation_seed=args.permutation_seed,
            spi_tab=args.spi_tab,
        )
        ok = bool(
            receipt["identical_under_permutation"] and receipt["matches_stored_columns"]
        )
    receipt["input_h5"] = str(args.input_h5)
    receipt["geographic_clones"] = clones
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(
        "identity stability:",
        "PASS" if ok else f"FAIL ({args.output})",
    )
    return 0 if ok else 1


#: Every flag that marks a row as stacked onto the survey channel rather than
#: drawn from the raw FRS. A stage that stacks rows copies its source row's
#: already-computed columns onto the new rows, so an identity-keyed
#: recomputation for a stacked row's *own* id legitimately disagrees with what
#: is stored there — that value was drawn for the source id, not this one.
#: A new stacking stage MUST add its flag here, or these receipts silently
#: start comparing inherited values against fresh draws and report a spine
#: defect that is really an instrument defect; a receipts test holds the map
#: to the structural stages' declared flags.
_STACKING_STAGE_BY_FLAG = {
    # #717 SPI support channel; the #1006 income band donors carry the same flag.
    "household_is_spi_synthetic": "spi_support_channel",
    # microcosm#1240: the high-value home copies; every CGT layer copies them
    # with this flag, so dropping this layer drops their CGT rows too.
    "household_is_high_value_support_copy": "high_value_home_support",
    "household_is_capital_gains_clone": "cgt_incidence_clone",  # E8 clone
    "household_is_cgt_support_copy": "cgt_support_split",  # E8 support copies
    # microcosm#1063: the residential split's arms carry their source's clone
    # and copy flags, so dropping the clone layer drops them too; dropping
    # this layer alone folds each arm onto its source.
    "household_is_cgt_residential_clone": "cgt_residential_split",
}
_STACKED_ROW_FLAGS = tuple(_STACKING_STAGE_BY_FLAG)

#: The first stage of each receipted block. A layer stacked before it was part
#: of the population the block imputed onto; one stacked after it was not.
_E5_FIRST_STAGE = "was_wealth"
_E6_FIRST_STAGE = "nts_bus_travel"

#: The stages each receipt recomputes, in the roster's order. A recomputed
#: column belongs to the last of them that declares writing it, and a stage
#: after that one that declares writing it again can leave the final frame
#: holding its value instead of the recomputed stage's (``_later_writers``). E4's
#: stages run after geographic_expand, on every geographic clone, and before
#: the SPI support channel stacks its copies (microcosm#931); E5 checks the
#: wealth stage's layers, its area home values among them, and the regional
#: uprating, dividing by the denominator it declares. The BRMA is
#: area_brma's, in frs_brma's place since the area stages landed
#: (microcosm#931). The area stages before the draws (atomic_area_assign,
#: local_authority, rfdr) add no rows and draw nothing E4 recomputes: E4 reads
#: their stored areas.
_E4_STAGES = (
    "frs_take_up",
    "frs_person_draws",
    "frs_household_draws",
    AREA_BRMA_STAGE_NAME,
)
_E5_STAGES = ("was_wealth", "regional_property_uprating")
#: The stage whose LHA_category E4's BRMA draw reads
#: (``_brma_stage_lha_category``).
_BRMA_STAGE = AREA_BRMA_STAGE_NAME
#: The SPI support channel, whose prior-mass allocation E4's scope takes back
#: (``_frame_as_draw_stages_saw``).
_SPI_SUPPORT_STAGE = "spi_support_channel"
#: The high-value home support stage and its branch of the copy lineage.
_HIGH_VALUE_STAGE = "high_value_home_support"
_HIGH_VALUE_BRANCH = HIGH_VALUE_SUPPORT_BRANCH
_SPI_PRIOR_MASS_OPERATION = "allocate_zero_weight_prior_mass"
#: How far, relative to the weight of a clone's people aged 21 to 24, a
#: clone's stored is_apprentice flags may lie further from its target than
#: the recompute's on the restored weights (``_apprentice_walk_holds``): the
#: restored weights are the stage's to a few floats per row, and to the
#: exact-total corrections of two stages, far inside it.
_APPRENTICE_WALK_RELATIVE_TOLERANCE = 1e-9

#: The stage that stacks each flag, for artifacts that carry it, when that
#: stage's mass move is a uniform divisor (``_stage_time_weight_divisor``).
#: The weight restoration is driven by what the *artifact* actually contains
#: rather than by the committed roster: a spine built before a stacking stage
#: existed never had that stage's mass factor applied, and dividing it out
#: anyway skews the comparison in the opposite direction. The CGT clone, the
#: CGT support split and the high-value home split are deliberately absent:
#: none is a uniform factor, so their mass is restored by fold instead
#: (``_pre_split_household_weights``, ``_pre_high_value_household_weights``).
_MASS_STAGE_BY_FLAG = {
    "household_is_spi_synthetic": "spi_support_channel",
}


def _pre_clone_household_weights(frame) -> np.ndarray:
    """Household weights with each clone's mass folded back onto its original.

    Before the #970 anchor both halves carry half the source weight; after it
    the split varies per pair while the pair sum is still the pre-clone
    weight (the anchor conserves every pair to rounding). Folding the clone
    onto its original is therefore exact either way, where a uniform
    ``mass_split`` divisor would be wrong after the anchor. Every pre-clone
    household is paired, the support split's copies included. An artifact
    without the clone layer is returned unchanged.
    """

    return _pre_clone_fold(frame)[0]


def _pre_clone_fold(frame) -> tuple[np.ndarray, np.ndarray]:
    """``_pre_clone_household_weights`` and, per row, whether its halves agree.

    The mask is true on an original whose clone carries bitwise the
    original's own weight, with the residential arms folded onto both, and
    on every row of an artifact without the clone layer; false on the
    clones and the arms. The count hold of ``_e8_support_split`` reads
    it: the incidence clone halves each weight exactly, and halves still
    equal after the #970 anchor and the arms' fold are both still exactly
    half the weight the clone halved, unless an exact-total correction moved
    one of them (``_support_count_held_exactly``).
    """

    from microcosm.build.uk_runtime.cgt_residential_split import (
        HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE,
    )
    from microcosm.build.uk_runtime.cgt_structure import (
        HOUSEHOLD_IS_CGT_CLONE,
        pair_clone_households,
    )

    household = frame.table("household")
    person = frame.table("person")
    benunit = frame.table("benunit")
    weights = _pre_residential_household_weights(frame)
    if HOUSEHOLD_IS_CGT_CLONE not in household.columns:
        return weights, np.ones(len(household), dtype=bool)
    # The residential arms (microcosm#1063) are stacked after the clone, so
    # the clone pairing runs on the frame without them, their mass already
    # folded onto their sources.
    keep = np.ones(len(household), dtype=bool)
    if HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE in household.columns:
        keep &= ~household[HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE].to_numpy(dtype=bool)
    if keep.all():
        clone_positions, original_positions, _ = pair_clone_households(
            person, benunit, household
        )
    else:
        kept_household = household.loc[keep].reset_index(drop=True)
        kept_ids = set(kept_household["household_id"].tolist())
        kept_person = person.loc[
            person["person_household_id"].isin(kept_ids)
        ].reset_index(drop=True)
        kept_benunit = benunit.loc[
            benunit["benunit_id"].isin(set(kept_person["person_benunit_id"]))
        ].reset_index(drop=True)
        clone_kept, original_kept, _ = pair_clone_households(
            kept_person, kept_benunit, kept_household
        )
        kept_positions = np.flatnonzero(keep)
        clone_positions = kept_positions[clone_kept]
        original_positions = kept_positions[original_kept]
    equal_halves = np.zeros(len(household), dtype=bool)
    # The members' weights are positive and finite, so == is bitwise
    # equality on them.
    equal_halves[original_positions] = (
        weights[original_positions] == weights[clone_positions]
    )
    weights[original_positions] += weights[clone_positions]
    return weights, equal_halves


def _pre_residential_household_weights(frame) -> np.ndarray:
    """Household weights with every residential arm folded onto its source.

    The arms of ``cgt_residential_split`` (microcosm#1063) divide a
    household's mass by the solved residential probabilities, so summing
    them back onto the arm that kept the household's ids is exact. An
    artifact without the arm layer is returned unchanged. The arms keep their
    own weights in the returned vector; the scoping that calls this drops
    those rows.
    """

    from microcosm.build.uk_runtime.cgt_residential_split import (
        HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE,
    )

    household = frame.table("household")
    weights = np.asarray(frame.weights_for("household").values, dtype=float).copy()
    if HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE not in household.columns:
        return weights
    lineage = _residential_arm_lineage(household)
    np.add.at(weights, lineage.source_positions, weights[lineage.arm_positions])
    return weights


# --- copy ids at the copy-id table's declared radices (microcosm#931) --------
#
# Every UK copy layer mints its copies' ids in a decimal field of its own,
# declared in ``uk_runtime.copy_id_table``: copy ``k`` of a row in field ``f``
# carries the row's ids plus ``k`` times ``f``'s radix. The receipts decode
# the CGT support copies and the residential arms through
# ``_copy_ordinals_and_parents``, and pair the incidence twins through
# ``cgt_structure.pair_clone_households``, which pairs at the twin field's
# radix too. A spine built before the table offset each layer's copies by a
# power of ten above the largest of the five id columns of the rows the layer
# saw; ``_require_copy_ids_on_the_declared_table`` refuses such a spine, which
# is receipted with the tool at the commit that built it. The refusal is one
# small function. Decoding the retired rule as well would take more: the
# person and benefit-unit tables threaded back through
# ``_support_copy_lineage`` and ``_residential_arm_lineage`` (which read the
# household table only) and their four callers, and a tool-local twin pairing
# at the three ``pair_clone_households`` call sites.

#: The old-spine refusal, after its count of household rows.
_OFF_TABLE_REFUSAL = (
    "household row(s) carry ids that do not follow the declared copy-id table "
    "(microcosm#931): each copy field of an id must hold the ordinal its row's "
    "lineage columns give. A spine built before the table follows the rule the "
    "table replaced; receipt it with this tool at the commit that built it."
)


def _exact_household_ids(household: pd.DataFrame, *, what: str) -> np.ndarray:
    """``household_id`` as exact int64; a non-integer column is refused, not cast."""

    values = household["household_id"]
    if not pd.api.types.is_integer_dtype(values.dtype):
        raise TypeError(f"{what} requires integer household ids, not {values.dtype}.")
    return values.to_numpy(dtype=np.int64)


def _copy_id_rows_off_the_declared_table(household: pd.DataFrame) -> int:
    """How many household rows' ids disagree with their copy lineage.

    Each field of the copy-id table holds the ordinal of one copying step of
    the UK's copy lineage (``household_lineage.UK_COPY_LINEAGE``): the step's
    ordinal column where the artifact carries it, else whether the step's
    marker flags the row, else zero, the step not having run. The ``vintage``
    field, which nothing mints yet, holds zero. A row follows the table when
    its id holds exactly those ordinals.
    """

    ids = _exact_household_ids(household, what="The copy-id table check")
    branches = {branch.name: branch for branch in UK_COPY_LINEAGE.branches}
    off = np.zeros(len(ids), dtype=bool)
    for field in copy_id_table.UK_COPY_ID_FIELDS:
        held = copy_id_table.ordinal(ids, field.name)
        branch = branches.get(field.name)
        index = None if branch is None else branch.index
        marker = None if branch is None else branch.marker
        if index is not None and index in household.columns:
            ordinals = household[index]
            if not pd.api.types.is_integer_dtype(ordinals.dtype):
                raise TypeError(
                    f"The copy-id table check requires integer {index!r} ordinals."
                )
            off |= held != ordinals.to_numpy(dtype=np.int64)
        elif marker is not None and marker in household.columns:
            flagged = household[marker].eq(branch.copy).to_numpy(dtype=bool)
            off |= (held != 0) != flagged
        else:
            off |= held != 0
    return int(off.sum())


def _require_copy_ids_on_the_declared_table(household: pd.DataFrame) -> None:
    """Refuse a frame whose copy ids are off the declared table, by count."""

    off = _copy_id_rows_off_the_declared_table(household)
    if off:
        raise ValueError(f"{off} {_OFF_TABLE_REFUSAL}")


def _households_minted_after(field: str, household: pd.DataFrame) -> int:
    """How many household ids hold an ordinal in a copy-id field above ``field``.

    The copy-id table lists its fields in the order the spine mints them, so
    the fields above ``field`` are the copy layers stacked after every stage
    that mints in it.
    """

    names = [spec.name for spec in copy_id_table.UK_COPY_ID_FIELDS]
    ids = _exact_household_ids(household, what="The copy-id field scope")
    later = np.zeros(len(ids), dtype=bool)
    for name in names[names.index(field) + 1 :]:
        later |= copy_id_table.ordinal(ids, name) != 0
    return int(later.sum())


def _copy_ordinals_and_parents(
    ids: np.ndarray, field: str
) -> tuple[np.ndarray, np.ndarray]:
    """Each copy id's ordinal in ``field`` and the id it was copied from.

    Read at the field's declared radix in the copy-id table, on exact int64.
    """

    return copy_id_table.ordinal(ids, field), copy_id_table.parent(ids, field)


def _parent_positions(
    household_ids: np.ndarray,
    ordinals: np.ndarray,
    parents: np.ndarray,
    *,
    eligible: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Each copy's parent's position, and how many copies have none.

    A copy without one has ordinal zero, or a parent id absent from the frame
    or outside ``eligible`` (the rows the stage copied).
    """

    positions = pd.Index(household_ids).get_indexer(parents)
    found = positions >= 0
    orphaned = (ordinals < 1) | ~found
    orphaned[found] |= ~eligible[positions[found]]
    return positions, int(orphaned.sum())


class _ResidentialArmLineage(NamedTuple):
    """Where every residential arm sits and which source it came from."""

    household_ids: np.ndarray
    pre_split: np.ndarray
    arm_positions: np.ndarray
    source_positions: np.ndarray
    arm_index: np.ndarray
    radix: int


def _residential_arm_lineage(household: pd.DataFrame) -> _ResidentialArmLineage:
    """Every residential arm's position, its source's position and its index.

    Arm ``j`` of source ``r`` carries ``r + j x R`` on every id, ``R`` the
    declared radix of the copy-id table's ``cgt_residential_split`` field
    (microcosm#931), so ``j`` is the id's ordinal in that field and ``r`` the
    id with the field cleared; the split's sources are the households whose
    arm flag is false. An arm without a source, or with index zero, fails
    closed, and the stored ``cgt_residential_clone_index`` must agree with the
    id on every arm. The refusals print counts, never an id.
    """

    from microcosm.build.uk_runtime.cgt_residential_split import (
        CGT_RESIDENTIAL_CLONE_INDEX_COLUMN,
        CGT_RESIDENTIAL_COPY_ID_FIELD,
        HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE,
    )

    household_ids = _exact_household_ids(household, what="CGT residential-arm lineage")
    if not pd.Index(household_ids).is_unique:
        raise ValueError("CGT residential-arm lineage requires unique household ids.")
    is_arm = household[HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE].to_numpy(dtype=bool)
    if CGT_RESIDENTIAL_CLONE_INDEX_COLUMN not in household.columns:
        raise ValueError(
            f"CGT residential-arm lineage requires {CGT_RESIDENTIAL_CLONE_INDEX_COLUMN!r}."
        )
    stored_index = (
        pd.to_numeric(household[CGT_RESIDENTIAL_CLONE_INDEX_COLUMN], errors="raise")
        .astype("int64")
        .to_numpy()
    )
    flag_disagreements = int(((stored_index != 0) != is_arm).sum())
    if flag_disagreements:
        raise ValueError(
            "CGT residential-arm flag and stored arm index disagree on "
            f"{flag_disagreements} household(s)."
        )
    pre_split = ~is_arm
    arm_positions = np.flatnonzero(is_arm)
    arm_index, source_ids = _copy_ordinals_and_parents(
        household_ids[arm_positions], CGT_RESIDENTIAL_COPY_ID_FIELD
    )
    source_positions, orphaned = _parent_positions(
        household_ids, arm_index, source_ids, eligible=pre_split
    )
    if orphaned:
        raise ValueError(
            f"{orphaned} CGT residential arm(s) without a source household at the "
            "declared radix of the copy-id table's "
            f"{CGT_RESIDENTIAL_COPY_ID_FIELD!r} field."
        )
    scheme_disagreements = int((stored_index[arm_positions] != arm_index).sum())
    if scheme_disagreements:
        raise ValueError(
            f"CGT residential arm index stored on {scheme_disagreements} arm(s) "
            "disagrees with the id scheme (the id's ordinal in the copy-id "
            f"table's {CGT_RESIDENTIAL_COPY_ID_FIELD!r} field)."
        )
    return _ResidentialArmLineage(
        household_ids=household_ids,
        pre_split=pre_split,
        arm_positions=arm_positions,
        source_positions=source_positions,
        arm_index=arm_index,
        radix=copy_id_table.radix(CGT_RESIDENTIAL_COPY_ID_FIELD),
    )


class _SupportCopyLineage(NamedTuple):
    """Where every CGT support copy sits and which root it came from."""

    household_ids: np.ndarray
    pre_split: np.ndarray
    copy_positions: np.ndarray
    root_positions: np.ndarray
    copy_index: np.ndarray
    radix: int


def _support_copy_lineage(household: pd.DataFrame) -> _SupportCopyLineage:
    """Every support copy's position, its root's position and its index ``k``.

    Copy ``k`` of root ``r`` carries ``r + k x R`` on every id, ``R`` the
    declared radix of the copy-id table's ``cgt_support_split`` field
    (microcosm#931), so ``k`` is the id's ordinal in that field and ``r`` the
    id with the field cleared. The split's roots are recoverable from the
    artifact: the households whose copy flag is false, the clone stage's rows
    excluded (the split runs before the clone, so a clone of a copy carries
    the copy flag but is not a pre-clone row). A copy without a root, or with
    index zero, fails closed. An artifact that carries the split's explicit
    ``cgt_support_copy_index`` (0 on roots and unsplit households, ``k`` on
    copy ``k``; the lineage the copy readers read,
    ``household_lineage.UK_COPY_LINEAGE``) must agree with the id on every
    copy, or the lineage fails closed too. The refusals print counts, never
    an id.
    """

    from microcosm.build.uk_runtime.cgt_structure import HOUSEHOLD_IS_CGT_CLONE
    from microcosm.build.uk_runtime.cgt_support import (
        CGT_SUPPORT_COPY_ID_FIELD,
        CGT_SUPPORT_COPY_INDEX_COLUMN,
        HOUSEHOLD_IS_CGT_SUPPORT_COPY,
    )

    household_ids = _exact_household_ids(household, what="CGT support-copy lineage")
    if not pd.Index(household_ids).is_unique:
        raise ValueError("CGT support-copy lineage requires unique household ids.")
    is_copy = household[HOUSEHOLD_IS_CGT_SUPPORT_COPY].to_numpy(dtype=bool)
    stored_index = None
    if CGT_SUPPORT_COPY_INDEX_COLUMN in household.columns:
        # The explicit lineage is authoritative: the flag and the stored index
        # must agree before any id is decoded.
        stored_index = (
            pd.to_numeric(household[CGT_SUPPORT_COPY_INDEX_COLUMN], errors="raise")
            .astype("int64")
            .to_numpy()
        )
        flag_disagreements = int(((stored_index != 0) != is_copy).sum())
        if flag_disagreements:
            raise ValueError(
                "CGT support-copy flag and stored copy index disagree on "
                f"{flag_disagreements} household(s)."
            )
    pre_clone = (
        ~household[HOUSEHOLD_IS_CGT_CLONE].to_numpy(dtype=bool)
        if HOUSEHOLD_IS_CGT_CLONE in household.columns
        else np.ones(len(household), dtype=bool)
    )
    pre_split = pre_clone & ~is_copy
    copy_positions = np.flatnonzero(pre_clone & is_copy)
    copy_index, root_ids = _copy_ordinals_and_parents(
        household_ids[copy_positions], CGT_SUPPORT_COPY_ID_FIELD
    )
    root_positions, orphaned = _parent_positions(
        household_ids, copy_index, root_ids, eligible=pre_split
    )
    if orphaned:
        raise ValueError(
            f"{orphaned} CGT support copy(ies) without a root household at the "
            "declared radix of the copy-id table's "
            f"{CGT_SUPPORT_COPY_ID_FIELD!r} field."
        )
    if stored_index is not None:
        scheme_disagreements = int((stored_index[copy_positions] != copy_index).sum())
        if scheme_disagreements:
            raise ValueError(
                f"CGT support copy index stored on {scheme_disagreements} "
                "copy(ies) disagrees with the id scheme (the id's ordinal in the "
                f"copy-id table's {CGT_SUPPORT_COPY_ID_FIELD!r} field)."
            )
    return _SupportCopyLineage(
        household_ids=household_ids,
        pre_split=pre_split,
        copy_positions=copy_positions,
        root_positions=root_positions,
        copy_index=copy_index,
        radix=copy_id_table.radix(CGT_SUPPORT_COPY_ID_FIELD),
    )


def _pre_split_household_weights(frame) -> np.ndarray:
    """Household weights with every created CGT row folded back onto its source.

    Clones fold onto their originals first (``_pre_clone_household_weights``:
    pair sums, exact before and after the #970 anchor), then every support
    copy folds onto its root, so a household the split divided into ``n``
    rows at ``w / n`` is back at ``w``: the pre-split table's weights, which
    are what every stage before ``cgt_support_split`` saw. The fold is exact
    by construction where no uniform divisor could be - copy counts vary per
    household (microcosm#1045). An artifact without the copy layer returns
    the pre-clone weights; one without the clone layer folds the copies
    only. Copies and clones keep their own weights in the returned vector;
    the scoping that calls this drops those rows.
    """

    from microcosm.build.uk_runtime.cgt_support import HOUSEHOLD_IS_CGT_SUPPORT_COPY

    weights = _pre_clone_household_weights(frame)
    household = frame.table("household")
    if HOUSEHOLD_IS_CGT_SUPPORT_COPY not in household.columns:
        return weights
    lineage = _support_copy_lineage(household)
    np.add.at(weights, lineage.root_positions, weights[lineage.copy_positions])
    return weights


class _HighValueCopyLineage(NamedTuple):
    """Where every high-value home copy sits and which root it came from."""

    copy_positions: np.ndarray
    root_positions: np.ndarray
    copy_index: np.ndarray


def _high_value_copy_lineage(household: pd.DataFrame) -> _HighValueCopyLineage:
    """Every high-value home copy's position, its root's and its index ``k``.

    ``high_value_home_support`` (microcosm#1240) divides each owner household
    in the top value stratum of its region into ``high_value_support_copies``
    rows: copy ``k`` of root ``r`` carries ``r + k x R`` on every id, ``R`` the
    declared radix of the copy-id table's ``high_value_support`` field
    (microcosm#931), and ``k`` in ``high_value_support_copy_index`` (0 on
    roots and unsplit households). Every CGT layer runs after it and copies
    the flag with the row, so the copies and roots read here are the rows no
    CGT layer created. A copy without a root, a flag that disagrees with the
    stored index, an index that disagrees with the id, or a family whose
    decoded size disagrees with the stored ``high_value_support_copies``
    fails closed. The refusals print counts, never an id.
    """

    from microcosm.build.uk_runtime.cgt_residential_split import (
        HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE,
    )
    from microcosm.build.uk_runtime.cgt_structure import HOUSEHOLD_IS_CGT_CLONE
    from microcosm.build.uk_runtime.cgt_support import HOUSEHOLD_IS_CGT_SUPPORT_COPY
    from microcosm.build.uk_runtime.high_value_home_support import (
        HIGH_VALUE_SUPPORT_COPIES_COLUMN,
        HIGH_VALUE_SUPPORT_COPY_ID_FIELD,
    )
    from microcosm.build.uk_runtime.household_lineage import (
        HIGH_VALUE_SUPPORT_COPY_COLUMN,
        HIGH_VALUE_SUPPORT_INDEX_COLUMN,
    )

    household_ids = _exact_household_ids(household, what="High-value home lineage")
    if not pd.Index(household_ids).is_unique:
        raise ValueError("High-value home lineage requires unique household ids.")
    missing = [
        column
        for column in (
            HIGH_VALUE_SUPPORT_INDEX_COLUMN,
            HIGH_VALUE_SUPPORT_COPIES_COLUMN,
        )
        if column not in household.columns
    ]
    if missing:
        raise ValueError(f"High-value home lineage requires {missing}.")
    is_copy = household[HIGH_VALUE_SUPPORT_COPY_COLUMN].to_numpy(dtype=bool)
    stored_index = (
        pd.to_numeric(household[HIGH_VALUE_SUPPORT_INDEX_COLUMN], errors="raise")
        .astype("int64")
        .to_numpy()
    )
    family_size = (
        pd.to_numeric(household[HIGH_VALUE_SUPPORT_COPIES_COLUMN], errors="raise")
        .astype("int64")
        .to_numpy()
    )
    flag_disagreements = int(((stored_index != 0) != is_copy).sum())
    if flag_disagreements:
        raise ValueError(
            "High-value home copy flag and stored copy index disagree on "
            f"{flag_disagreements} household(s)."
        )
    created_later = np.zeros(len(household), dtype=bool)
    for flag in (
        HOUSEHOLD_IS_CGT_SUPPORT_COPY,
        HOUSEHOLD_IS_CGT_CLONE,
        HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE,
    ):
        if flag in household.columns:
            created_later |= household[flag].to_numpy(dtype=bool)
    copy_positions = np.flatnonzero(is_copy & ~created_later)
    copy_index, root_ids = _copy_ordinals_and_parents(
        household_ids[copy_positions], HIGH_VALUE_SUPPORT_COPY_ID_FIELD
    )
    root_positions, orphaned = _parent_positions(
        household_ids, copy_index, root_ids, eligible=~is_copy & ~created_later
    )
    if orphaned:
        raise ValueError(
            f"{orphaned} high-value home copy(ies) without a root household at the "
            "declared radix of the copy-id table's "
            f"{HIGH_VALUE_SUPPORT_COPY_ID_FIELD!r} field."
        )
    scheme_disagreements = int((stored_index[copy_positions] != copy_index).sum())
    if scheme_disagreements:
        raise ValueError(
            f"High-value home copy index stored on {scheme_disagreements} "
            "copy(ies) disagrees with the id scheme (the id's ordinal in the "
            f"copy-id table's {HIGH_VALUE_SUPPORT_COPY_ID_FIELD!r} field)."
        )
    # Each root's family is the root and the copies decoded onto it; a copy
    # missing from the artifact would leave its root's fold short.
    decoded_size = np.bincount(root_positions, minlength=len(household)) + 1
    roots = ~is_copy & ~created_later
    family_disagreements = int(
        (decoded_size[roots] != family_size[roots]).sum()
        + (family_size[copy_positions] != family_size[root_positions]).sum()
    )
    if family_disagreements:
        raise ValueError(
            f"{HIGH_VALUE_SUPPORT_COPIES_COLUMN!r} stored on "
            f"{family_disagreements} household(s) disagrees with the copies "
            "their ids decode to."
        )
    return _HighValueCopyLineage(
        copy_positions=copy_positions,
        root_positions=root_positions,
        copy_index=copy_index,
    )


def _pre_high_value_household_weights(frame) -> np.ndarray:
    """Household weights with every high-value home copy folded onto its root.

    ``high_value_home_support`` (microcosm#1240) divides each owner household
    in the top value stratum of its region into ``n`` rows at ``w / n``, so
    adding each copy's weight back onto its root restores ``w``: no uniform
    divisor could, since only the stratum is divided. Every CGT layer is
    stacked after this split, so those layers fold first
    (``_pre_split_household_weights``), which leaves each copy the weight
    this split gave it, and then the copies fold. An artifact without the
    copy layer returns the CGT folds alone. Copies keep their own weights in
    the returned vector; the scoping that calls this drops those rows.
    """

    from microcosm.build.uk_runtime.household_lineage import (
        HIGH_VALUE_SUPPORT_COPY_COLUMN,
    )

    weights = _pre_split_household_weights(frame)
    household = frame.table("household")
    if HIGH_VALUE_SUPPORT_COPY_COLUMN not in household.columns:
        return weights
    lineage = _high_value_copy_lineage(household)
    np.add.at(weights, lineage.root_positions, weights[lineage.copy_positions])
    return weights


def _roster_positions() -> dict[str, int]:
    """Stage positions in the committed source-stage roster."""

    from importlib.resources import files as _files

    spec = json.loads(
        _files("microcosm.build.uk")
        .joinpath("source_stages.json")
        .read_text(encoding="utf-8")
    )
    return {stage["stage"]: index for index, stage in enumerate(spec["stages"])}


def _flags_stacked_after(stage: str, household: pd.DataFrame) -> list[str]:
    """Stacking flags present in the artifact whose layer runs after ``stage``.

    Presence is read from the artifact, order from the committed roster, so
    receipt an artifact with the tool at the commit that built it.
    """

    positions = _roster_positions()
    return [
        flag
        for flag, stacker in _STACKING_STAGE_BY_FLAG.items()
        if flag in household.columns and positions[stacker] > positions[stage]
    ]


def _stage_time_weight_divisor(*, after_stages: Sequence[str]) -> float:
    """Product of the declared mass factors applied after a receipted stage.

    Scoping to the unstacked rows restores the stage's *population* but not
    its *weights*: every later stage that redistributes household mass leaves
    the surviving survey rows carrying a fraction of what the receipted stage
    saw. A receipt whose recomputation normalizes against weights — the NHS
    allocation's budget normalization is absolute, not relative — must divide
    that back out or it compares against a different grossing scale.

    On the E8 roster one stage does this uniformly: `spi_support_channel`
    reserves ``share`` of prior mass for the synthetic channel. The factor
    is read from the declared operation rather than hardcoded, so a change
    is picked up automatically; a *new* uniform mass-redistributing op kind
    still has to be added here. The capital-gains clone is not uniform once
    the #970 anchor has run, so its mass is restored by pair sum instead,
    and the capital-gains support split (microcosm#1045) is not a divisor at
    all - it divides each selected household's weight among
    ``ceil(K x w / 60)`` copies (``K`` the geographic clone count) at
    conserved mass - so its mass is restored by folding each copy
    onto its root after the clone fold (``_pre_split_household_weights``).

    ``after_stages`` names only the stages that actually ran in the artifact
    under receipt — see ``_MASS_STAGE_BY_FLAG``. Deriving it from the
    committed roster instead would divide out a factor that a spine built
    before that stage never had applied, which is a regression the pre-E8
    artifact catches immediately.
    """

    from importlib.resources import files as _files

    spec = json.loads(
        _files("microcosm.build.uk")
        .joinpath("source_stages.json")
        .read_text(encoding="utf-8")
    )
    wanted = set(after_stages)
    divisor = 1.0
    for stage in spec["stages"]:
        if stage.get("stage") not in wanted:
            continue
        for operation in stage.get("operations", ()):
            kind = operation.get("kind")
            if kind == "allocate_zero_weight_prior_mass":
                divisor *= 1.0 - float(operation["share"])
    if divisor <= 0.0:
        raise ValueError(
            "stage-time weight divisor collapsed to zero; the declared mass "
            "factors are not usable for a grossing-scale restoration."
        )
    return divisor


def _frs_only_frame(frame):
    """Scope the artifact to the unstacked survey rows (raw FRS only).

    On the E8 roster this leaves the 16,288 raw FRS households, which is the
    population the pre-stacking stages actually drew for. Their weights fold
    each clone back onto its original (exact before and after the #970
    anchor), and each CGT support copy and each high-value home copy back
    onto its root, so every surviving row carries its pre-split weight.
    Every pre-stacking stage precedes salary_sacrifice, so the conversion's
    pay rewrite is reversed too.
    """

    frame = _pre_salary_sacrifice_frame(frame)
    household = frame.table("household")
    return _drop_stacked_layers(
        frame, [flag for flag in _STACKED_ROW_FLAGS if flag in household.columns]
    )


def _frame_as_stage_saw(frame, stage: str):
    """Scope the artifact to the rows present when ``stage`` ran.

    A stage before ``salary_sacrifice`` also saw every converted record's
    pay and employee contribution before the conversion rewrote them. No
    other stage rewrites a column in place for the scope to take back: the
    retired ``regional_home_values`` did, and the WAS chain's area home
    values, which replace it, keep their draw beside the value they write;
    ``council_tax_localise`` rewrites the council tax, its rebate and the
    reported council tax reduction in place, and no receipted recompute
    reads them (microcosm#931).
    """

    positions = _roster_positions()
    if positions[stage] < positions[_SALARY_SACRIFICE_STAGE]:
        frame = _pre_salary_sacrifice_frame(frame)
    return _drop_stacked_layers(
        frame, _flags_stacked_after(stage, frame.table("household"))
    )


def _reversals_applied(frame, stage: str) -> tuple[str, ...]:
    """The stages whose rewrite ``_frame_as_stage_saw(frame, stage)`` takes back.

    The reversal reads a carrier the artifact keeps (the salary-sacrifice
    stage's pre-conversion pay), so an artifact without it, a release say,
    keeps the later stage's values, and a receipt reports that stage's
    columns as rewritten later.
    """

    from microcosm.build.uk_runtime.salary_sacrifice import (
        SALSAC_PRE_CONVERSION_PAY_COLUMN,
    )

    positions = _roster_positions()
    applied: list[str] = []
    if positions[stage] < positions[_SALARY_SACRIFICE_STAGE] and (
        SALSAC_PRE_CONVERSION_PAY_COLUMN in frame.table("person").columns
    ):
        applied.append(_SALARY_SACRIFICE_STAGE)
    return tuple(applied)


def _frame_as_draw_stages_saw(frame, *, state_pension_age: int | None):
    """The FRS rows E4's stages drew on, at the weights they read.

    E4's stages ran on every geographic clone of the raw FRS rows, before the
    SPI support channel stacked its copies, at the weights geographic_expand
    left (microcosm#931). The rows are ``_frs_only_frame``'s. Their weights
    are taken back in the roster's reverse order, as far as the artifact
    allows: every layer stacked after the SPI income band donors folds back
    onto the row it came from (``_frame_as_stage_saw``, which also reverses
    the salary-sacrifice conversion); the band donors' funding is taken
    back, every incumbent of a funding stratum divided by the stratum's
    factor (``_band_donor_funding_factors``); and the support channel's
    prior mass is taken back, every base household divided by one less the
    share the packaged manifest declares for it (``_spi_prior_mass_shares``),
    the pension-age share where a member is at or over ``state_pension_age``
    and the share otherwise. Neither move is uniform: the two shares differ,
    and so do the strata's factors. The folds re-add floats, each move
    divides in floats, and the stages that move mass correct a row each to
    an exact total, so the weights are the stages' to rounding, not bit for
    bit (``_apprentice_walk_holds`` holds the one draw that reads them to
    that). An artifact without either layer skips its step.
    """

    from microcosm.build.uk_runtime.national_frame import (
        uk_household_weight_kind,
        uk_national_frame,
    )
    from microcosm.build.uk_runtime.spi_support import HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN

    staged = _frame_as_stage_saw(frame, UK_SPI_INCOME_BAND_DONORS_STAGE_NAME)
    household = staged.table("household")
    person = staged.table("person")
    weights = np.asarray(staged.weights_for("household").values, dtype=float).copy()
    keep = np.ones(len(household), dtype=bool)
    if HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR in household.columns:
        donor = household[HOUSEHOLD_IS_SPI_INCOME_BAND_DONOR].astype(bool).to_numpy()
        strata, factor = _band_donor_funding_factors(household, weights)
        if factor is None:
            raise ValueError(
                "A funding stratum of the SPI income band donors holds no "
                "incumbent mass, so E4's scope cannot take their funding back."
            )
        weights[~donor] = weights[~donor] / pd.Series(strata[~donor]).map(
            factor
        ).to_numpy(dtype=float)
        keep &= ~donor
    if HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN in household.columns:
        synthetic = household[HOUSEHOLD_IS_SPI_SYNTHETIC_COLUMN].astype(bool).to_numpy()
        share, pension_age_share = _spi_prior_mass_shares()
        # The share of each base household's mass the channel moved to its
        # SPI copies; the household kept one less it.
        moved_share = np.full(len(household), share)
        if pension_age_share is not None:
            if state_pension_age is None:
                raise ValueError(
                    "The SPI support channel's pension-age share needs the State "
                    "Pension age it split the strata at; E4's scope takes it from "
                    "the take-up population policy."
                )
            # The ages of the rows the scope keeps, which the channel read and
            # refused unless numeric, as this does in a fixed sentence.
            base = set(household.loc[keep & ~synthetic, "household_id"])
            members = person.loc[person["person_household_id"].isin(base)]
            ages = pd.to_numeric(members["age"], errors="coerce")
            if ages.isna().any():
                raise ValueError(
                    "person.age must be numeric to take the SPI support channel's "
                    "pension-age share back."
                )
            older = members.loc[ages.ge(int(state_pension_age)), "person_household_id"]
            pension_age = household["household_id"].isin(set(older)).to_numpy()
            moved_share = np.where(pension_age, pension_age_share, share)
        weights[~synthetic] = weights[~synthetic] / (1.0 - moved_share[~synthetic])
        keep &= ~synthetic
    kept = household.loc[keep].reset_index(drop=True)
    kept_ids = set(kept["household_id"].tolist())
    kept_person = person.loc[person["person_household_id"].isin(kept_ids)]
    benunit = staged.table("benunit")
    return uk_national_frame(
        person=kept_person.reset_index(drop=True),
        benunit=benunit.loc[
            benunit["benunit_id"].isin(set(kept_person["person_benunit_id"]))
        ].reset_index(drop=True),
        household=kept,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(staged),
        household_weights=weights[keep],
        mass_log=staged.mass_log,
    )


def _spi_prior_mass_shares() -> tuple[float, float | None]:
    """The SPI support channel's declared prior-mass share, and its pension-age
    share where it declares one, from the packaged manifest."""

    (stage,) = [
        stage
        for stage in _source_stage_roster()
        if stage.get("stage") == _SPI_SUPPORT_STAGE
    ]
    (operation,) = [
        operation
        for operation in stage.get("operations", ())
        if operation.get("kind") == _SPI_PRIOR_MASS_OPERATION
    ]
    pension_age_share = operation.get("pension_age_share")
    return float(operation["share"]), (
        None if pension_age_share is None else float(pension_age_share)
    )


def _roster_writes() -> tuple[tuple[str, ...], tuple[frozenset[str], ...]]:
    """The packaged roster's stage names and, per stage, the columns it
    declares writing: its outputs and its rewrites."""

    stages = _source_stage_roster()
    return (
        tuple(str(stage["stage"]) for stage in stages),
        tuple(
            frozenset(
                str(column)
                for key in ("outputs", "rewrites")
                for column in stage.get(key) or ()
            )
            for stage in stages
        ),
    )


def _later_writers(
    columns: Sequence[str],
    *,
    checked_stages: Sequence[str],
    reversed_stages: Sequence[str] = (),
) -> dict[str, tuple[str, ...]]:
    """The stages after each column's own that declare writing it again.

    A recomputed column's own stage is the last of ``checked_stages`` (the
    stages a receipt recomputes) whose entry in the packaged manifest declares
    it among its outputs or rewrites. Every stage after that one that declares
    it too can leave the final frame holding its value, so the receipt does
    not compare the column with the store (microcosm#931); the stages in
    ``reversed_stages``, whose rewrite the receipt's scope took back, leave
    the own stage's value and are not counted. Columns no later stage writes
    are left out. A column no checked stage declares is refused: the receipt
    could not place it.
    """

    names, writes = _roster_writes()
    own_positions = sorted(names.index(stage) for stage in checked_stages)
    skipped = set(reversed_stages)
    later: dict[str, tuple[str, ...]] = {}
    for column in columns:
        declaring = [
            position for position in own_positions if column in writes[position]
        ]
        if not declaring:
            raise ValueError(
                f"No stage of {list(checked_stages)} declares writing {column!r} in "
                "the packaged manifest, so the receipt cannot place it."
            )
        writers = tuple(
            names[position]
            for position in range(declaring[-1] + 1, len(names))
            if column in writes[position] and names[position] not in skipped
        )
        if writers:
            later[column] = writers
    return later


def _last_writers(*, at_or_before: str) -> dict[str, str]:
    """Each column a stage up to ``at_or_before`` declares writing, mapped to
    the last such stage: the stage whose value ``at_or_before`` read."""

    names, writes = _roster_writes()
    last: dict[str, str] = {}
    for position in range(names.index(at_or_before) + 1):
        for column in writes[position]:
            last[column] = names[position]
    return last


def _rewritten_after(
    stage: str, *, reversed_stages: Sequence[str] = ()
) -> dict[str, tuple[str, ...]]:
    """The columns ``stage`` read that a later stage declares writing again.

    A column a stage up to ``stage`` declares writing, mapped to the later
    stages that declare it too, the stages in ``reversed_stages`` excepted.
    """

    names, writes = _roster_writes()
    end = names.index(stage) + 1
    seen = set().union(*writes[:end])
    skipped = set(reversed_stages)
    rewritten: dict[str, tuple[str, ...]] = {}
    for column in sorted(seen):
        writers = tuple(
            names[position]
            for position in range(end, len(names))
            if column in writes[position] and names[position] not in skipped
        )
        if writers:
            rewritten[column] = writers
    return rewritten


def _columns_first_written_after(stage: str) -> frozenset[str]:
    """The columns a later stage declares writing that no stage up to
    ``stage`` declares: columns the frame ``stage`` read did not carry."""

    names, writes = _roster_writes()
    end = names.index(stage) + 1
    seen = set().union(*writes[:end])
    return frozenset(set().union(*writes[end:]) - seen)


#: The stage whose conversion rewrites pay in place (microcosm#1069 c9).
_SALARY_SACRIFICE_STAGE = "salary_sacrifice"


def _pre_salary_sacrifice_frame(frame):
    """The artifact with the salary-sacrifice conversion reversed.

    ``salary_sacrifice`` moves a converted record's employee pension
    contribution, up to half its pay, into
    ``pension_contributions_via_salary_sacrifice``, leaves the rest in the
    source and lowers ``employment_income`` by the amount moved,
    after the capital-gains stages have banded every carrier on that pay
    (microcosm#1063: on the 2 October spine the E8 recomputes banded 2,797
    clone carriers on post-sacrifice pay and derived different anchor targets
    and a different support family). The stage keeps a converted record's
    pre-conversion pay on ``SALSAC_PRE_CONVERSION_PAY_COLUMN`` (zero for
    everyone else), so the rewrite reverses: pay back to the carrier, exactly,
    and the amount moved back from the salary-sacrifice column onto the
    employee contribution the record kept. That sum is the contribution
    before the conversion, to the last bit unless the contribution was above
    the pay it came from; no receipted layer before the stage reads it. The
    stage's QRF predictions and its limit of every amount to pay stay as
    stored for the records it did not convert; no receipted layer before the
    stage reads them either. An artifact without the carrier is returned as
    it is.
    """

    from microcosm.build.uk_runtime.national_frame import (
        uk_household_weight_kind,
        uk_national_frame,
    )
    from microcosm.build.uk_runtime.salary_sacrifice import (
        SALSAC_OUTPUT,
        SALSAC_PRE_CONVERSION_PAY_COLUMN,
    )

    person = frame.table("person")
    if SALSAC_PRE_CONVERSION_PAY_COLUMN not in person.columns:
        return frame
    carrier = pd.to_numeric(
        person[SALSAC_PRE_CONVERSION_PAY_COLUMN], errors="raise"
    ).to_numpy(dtype=float)
    if not np.isfinite(carrier).all() or (carrier < 0.0).any():
        raise ValueError(
            f"{SALSAC_PRE_CONVERSION_PAY_COLUMN} must be finite and non-negative."
        )
    converted = carrier > 0.0
    if not converted.any():
        return frame
    person = copy_for_pandas_writes(person)
    pay = pd.to_numeric(person["employment_income"], errors="raise").to_numpy(
        dtype=float, copy=True
    )
    employee = pd.to_numeric(
        person["employee_pension_contributions"], errors="raise"
    ).to_numpy(dtype=float, copy=True)
    sacrifice = pd.to_numeric(person[SALSAC_OUTPUT], errors="raise").to_numpy(
        dtype=float, copy=True
    )
    if (
        (employee[converted] < 0.0).any()
        or (sacrifice[converted] <= 0.0).any()
        or not np.allclose(
            pay[converted] + sacrifice[converted],
            carrier[converted],
            rtol=1e-12,
            atol=0.0,
        )
    ):
        raise ValueError(
            "A converted salary-sacrifice record must carry a positive salary "
            "sacrifice that, added to its pay, gives its pay before the "
            f"conversion; the artifact's {SALSAC_PRE_CONVERSION_PAY_COLUMN} "
            "disagrees with its columns."
        )
    pay[converted] = carrier[converted]
    employee[converted] = employee[converted] + sacrifice[converted]
    sacrifice[converted] = 0.0
    person["employment_income"] = pay
    person["employee_pension_contributions"] = employee
    person[SALSAC_OUTPUT] = sacrifice
    return uk_national_frame(
        person=person,
        benunit=frame.table("benunit"),
        household=frame.table("household"),
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )


#: The stages whose rewrite ``_frame_as_stage_saw`` takes back for a stage
#: before them, when the artifact keeps the carrier (``_reversals_applied``):
#: what a receipt assumes of a frame it is handed scoped. The retired
#: regional_home_values was the other; the WAS chain's area home values,
#: which replace it, keep their draw beside the value they write, so they
#: need none (microcosm#931).
_SCOPE_REVERSALS = (_SALARY_SACRIFICE_STAGE,)
#: The later stages that rewrite copies alone (microcosm#931), every one of
#: which E4's scope drops (``_frame_as_draw_stages_saw``): spi_copy_areas,
#: whose rewrites (brma among them) fall on the rows the SPI support channel
#: copied; high_value_home_support, which places its own copies again, brma
#: among their columns (María's ruling of 2026-11-25); and
#: childcare_copy_take_up, which re-draws the childcare take-up of every
#: copy's benefit units (``childcare_copy_take_up.copy_benunits``). E4 takes
#: their rewrites back, so it compares the columns they declare, and refuses
#: a frame that keeps a row one of them rewrites
#: (``_require_no_support_channel_copies``, ``_require_no_high_value_copies``,
#: ``_require_no_childcare_copies``).
_E4_COPY_ONLY_STAGES = (
    SPI_COPY_AREAS_STAGE_NAME,
    _HIGH_VALUE_STAGE,
    CHILDCARE_COPY_TAKE_UP_STAGE_NAME,
)
#: What E4 assumes of a frame it is handed scoped: the scope's reversals, and
#: the stages that rewrite copies alone.
_E4_SCOPE_REVERSALS = (*_SCOPE_REVERSALS, *_E4_COPY_ONLY_STAGES)
#: The later stage that rewrites E5's columns on copies alone:
#: high_value_home_support, which reads the main residence again, and moves
#: the property total with it, on each of its own copies whose constituency
#: changed (microcosm#1815). E5's scope drops every such copy
#: (``_frame_as_stage_saw``), so E5 takes the rewrite back, compares both
#: columns, and refuses a frame that keeps one of those copies
#: (``_require_no_high_value_copies``).
_E5_COPY_ONLY_STAGES = (_HIGH_VALUE_STAGE,)
#: What E5 assumes of a frame it is handed scoped.
_E5_SCOPE_REVERSALS = (*_SCOPE_REVERSALS, *_E5_COPY_ONLY_STAGES)


def _require_no_childcare_copies(
    benunit: pd.DataFrame, household: pd.DataFrame
) -> None:
    """Refuse tables that keep a benefit unit childcare_copy_take_up re-draws.

    That stage re-draws its childcare columns on copies alone
    (``childcare_copy_take_up.copy_benunits``): the benefit units of a
    household whose copy path, the geographic clones' branch aside, is not
    empty, and a unit whose own support clone index is positive. E4 takes its
    rewrite back, and so compares those columns with frs_take_up's draws, only
    because its scope drops every copy (microcosm#931). The paths are read
    through the shared reader on the UK's copy lineage, over the copy steps
    the table carries: a step none of whose columns the table carries made no
    copy in it, and a table carrying no lineage column at all holds no copy
    (the reader refuses one that carries a step's column without the source).
    A household that is a copy, or a unit whose support clone index is not 0,
    is refused; the refusal names the stage and no count.
    """

    kept = False
    if any(
        column in household.columns
        for column in (UK_COPY_LINEAGE.source, *UK_COPY_LINEAGE.copy_columns)
    ):
        _, paths = copy_paths(household, UK_COPY_LINEAGE)
        kept = any(without_geographic_branch(paths))
    if BENUNIT_SUPPORT_CLONE_INDEX in benunit.columns:
        ordinals = pd.to_numeric(benunit[BENUNIT_SUPPORT_CLONE_INDEX], errors="coerce")
        kept = kept or bool(ordinals.isna().any() or ordinals.ne(0).any())
    if kept:
        raise ValueError(
            "E4 compares the childcare columns childcare_copy_take_up declares by "
            "taking its rewrite back, which holds only where the frame keeps no "
            "copy; the frame keeps a copy, so it is not scoped as E4's stages saw "
            "it (_frame_as_draw_stages_saw)."
        )


def _require_no_support_channel_copies(household: pd.DataFrame) -> None:
    """Refuse a household table that keeps a row the SPI support channel
    copied: an SPI copy or an income band donor, a nonzero ordinal on the
    channel's branch of the copy lineage.

    E4 takes spi_copy_areas' rewrite back, and so compares ``brma`` with
    area_brma's, only because its scope drops every such row, the only rows
    that stage rewrites (microcosm#931). A table without the branch's ordinal
    holds no copy. The refusal names the column only.
    """

    (branch,) = [
        branch
        for branch in UK_COPY_LINEAGE.branches
        if branch.name == _SPI_SUPPORT_STAGE
    ]
    if branch.index not in household.columns:
        return
    ordinals = pd.to_numeric(household[branch.index], errors="coerce")
    if ordinals.isna().any() or ordinals.ne(0).any():
        raise ValueError(
            "E4 compares area_brma's brma by taking spi_copy_areas' rewrite back, "
            "which holds only on rows the SPI support channel did not copy; the "
            f"frame keeps rows whose {branch.index} is not 0, so it is not scoped "
            "as E4's stages saw it (_frame_as_draw_stages_saw)."
        )


def _require_no_high_value_copies(
    household: pd.DataFrame,
    *,
    receipt: str = "E4",
    compares: str = "area_brma's brma",
    scope: str = "_frame_as_draw_stages_saw",
) -> None:
    """Refuse a household table that keeps a high-value support copy: a
    nonzero ordinal on the high-value branch of the copy lineage.

    E4 takes high_value_home_support's rewrite back, and so compares ``brma``
    with area_brma's, only because its scope drops every such row, the only
    rows that stage places again (María's ruling of 2026-11-25). E5 takes it
    back for the main residence and the property total, which the stage
    reads again on those rows alone (microcosm#1815); ``receipt``,
    ``compares`` and ``scope`` name the receipt, what it compares and the
    scope it assumes. A table without the branch's ordinal holds no copy. The
    refusal names the column only.
    """

    (branch,) = [
        branch
        for branch in UK_COPY_LINEAGE.branches
        if branch.name == _HIGH_VALUE_BRANCH
    ]
    if branch.index not in household.columns:
        return
    ordinals = pd.to_numeric(household[branch.index], errors="coerce")
    if ordinals.isna().any() or ordinals.ne(0).any():
        raise ValueError(
            f"{receipt} compares {compares} by taking high_value_home_support's "
            "rewrite back, which holds only on rows that stage did not copy; the "
            f"frame keeps rows whose {branch.index} is not 0, so it is not scoped "
            f"as {receipt}'s stages saw it ({scope})."
        )


def _source_stage_roster() -> list[dict[str, object]]:
    """The committed source-stage roster's stages, in order."""

    from importlib.resources import files as _files

    spec = json.loads(
        _files("microcosm.build.uk")
        .joinpath("source_stages.json")
        .read_text(encoding="utf-8")
    )
    return list(spec["stages"])


def _drop_stacked_layers(frame, flags: Sequence[str]):
    from microcosm.build.uk_runtime.cgt_residential_split import (
        HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE,
    )
    from microcosm.build.uk_runtime.cgt_structure import HOUSEHOLD_IS_CGT_CLONE
    from microcosm.build.uk_runtime.cgt_support import HOUSEHOLD_IS_CGT_SUPPORT_COPY
    from microcosm.build.uk_runtime.household_lineage import (
        HIGH_VALUE_SUPPORT_COPY_COLUMN,
    )
    from microcosm.build.uk_runtime.national_frame import (
        uk_household_weight_kind,
        uk_national_frame,
    )

    household = frame.table("household")
    flags = list(flags)
    if not flags:
        return frame
    stacked = household[flags].astype(bool).any(axis=1)
    keep = ~stacked
    # Fold created rows' mass back only when their layer is the one being
    # dropped: the clone by pair, the support copy by family onto its root.
    # The split runs before the clone, so dropping the split layer while the
    # artifact's clone layer stays in scope would fold clones that remain.
    # The high-value home copies also fold by family onto their roots, and
    # every CGT layer is stacked after them, so dropping them requires
    # dropping every CGT layer the artifact carries.
    if HIGH_VALUE_SUPPORT_COPY_COLUMN in flags:
        kept_later = [
            flag
            for flag in (
                HOUSEHOLD_IS_CGT_SUPPORT_COPY,
                HOUSEHOLD_IS_CGT_CLONE,
                HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE,
            )
            if flag in household.columns and flag not in flags
        ]
        if kept_later:
            raise ValueError(
                "Dropping the high-value home copies requires dropping the CGT "
                f"layers stacked after them; the artifact carries {kept_later} "
                f"but {flags} does not name them."
            )
        all_weights = _pre_high_value_household_weights(frame)
    elif HOUSEHOLD_IS_CGT_SUPPORT_COPY in flags:
        if HOUSEHOLD_IS_CGT_CLONE in household.columns and (
            HOUSEHOLD_IS_CGT_CLONE not in flags
        ):
            raise ValueError(
                "Dropping the CGT support-split layer requires dropping the "
                "clone layer stacked after it; the artifact carries "
                f"{HOUSEHOLD_IS_CGT_CLONE!r} but {flags} does not name it."
            )
        all_weights = _pre_split_household_weights(frame)
    elif HOUSEHOLD_IS_CGT_CLONE in flags:
        all_weights = _pre_clone_household_weights(frame)
    elif HOUSEHOLD_IS_CGT_RESIDENTIAL_CLONE in flags:
        all_weights = _pre_residential_household_weights(frame)
    else:
        all_weights = np.asarray(frame.weights_for("household").values, dtype=float)
    weights = all_weights[keep.to_numpy()]
    household = household.loc[keep].reset_index(drop=True)
    ids = set(household["household_id"].tolist())
    person = (
        frame.table("person")
        .loc[lambda t: t["person_household_id"].isin(ids)]
        .reset_index(drop=True)
    )
    benunit_ids = set(person["person_benunit_id"].tolist())
    benunit = (
        frame.table("benunit")
        .loc[lambda t: t["benunit_id"].isin(benunit_ids)]
        .reset_index(drop=True)
    )
    return uk_national_frame(
        person=person,
        benunit=benunit,
        household=household,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=weights,
        mass_log=frame.mass_log,
    )


def _engine_safe_frame(frame):
    """Fill by-design NaN on channel-only auxiliary columns for engine reads.

    The #717 SPI channel leaves hmrc_spi_* auxiliaries (e.g.
    other_investment_income) NaN on FRS rows by design; instruments fill 0,
    matching stage-time semantics, because the engine adapter rejects NaN.
    LHA_category derivation does not read these columns.
    """

    from microcosm.build.uk_runtime.national_frame import (
        uk_household_weight_kind,
        uk_national_frame,
    )

    tables = {}
    for entity in ("person", "benunit", "household"):
        table = copy_for_pandas_writes(frame.table(entity))
        for column in table.columns:
            if table[column].dtype.kind == "f" and table[column].isna().any():
                table[column] = table[column].fillna(0.0)
        tables[entity] = table
    return uk_national_frame(
        person=tables["person"],
        benunit=tables["benunit"],
        household=tables["household"],
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )


def _reverse_rows(frame):
    from microcosm.build.uk_runtime.national_frame import (
        uk_household_weight_kind,
        uk_national_frame,
    )

    return uk_national_frame(
        person=frame.table("person").iloc[::-1].reset_index(drop=True),
        benunit=frame.table("benunit"),
        household=frame.table("household"),
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
    )


if __name__ == "__main__":
    sys.exit(main())

"""Optional ACS augmentation of the US ASEC-by-PUF base pool."""

from __future__ import annotations

import copy
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
from microcosm.build.us_runtime.block_location import (
    LOCATION_CANDIDATE_BLOCKS_COLUMN,
    LOCATION_CLONE_INDEX_COLUMN,
    LOCATION_SOURCE_GEOGRAPHY_COLUMN,
    SOURCE_GEOGRAPHY_PUMA,
    US_LOCATION_RULE_BLOCK_V1,
    US_LOCATION_RULE_CHOICES,
    US_LOCATION_RULE_LEGACY,
    UsLocationLadder,
    derive_us_block_geography,
    draw_us_block_locations,
    location_geography_columns,
    us_block_location_manifest,
)
from microcosm.build.us_runtime.county_vintage import (
    COUNTY_FIPS_2023_COLUMN,
    county_fips_2023_from_tracts,
)
from microcosm.build.us_runtime.puf_support import (
    shift_person_references,
    support_channel_column,
    support_clone_index_column,
    support_source_id_column,
)
from microcosm.build.us_runtime.puma_ladder import (
    UsPumaLadder,
    assign_us_puma_ladder,
)
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    MassChangeRecord,
    WeightKind,
    Weights,
    fragmentation_warnings_silenced,
)

__all__ = [
    "ACS_2024_1YR_SPINE",
    "ACS_POOL_BLOCK_LOCATION_METADATA_KEY",
    "ACS_POOL_LOCATION_CLONES_REFUSAL",
    "ASEC_PUF_SPINE",
    "DEFAULT_ACS_POOL_PEAK_LIMIT_BYTES",
    "DONOR_ASSIGNED_GEOGRAPHY_COLUMNS",
    "ACS_POOL_DONOR_LOCATION_REFUSAL",
    "DONOR_BLOCK_PRESERVED",
    "donor_assigned_geography_complete",
    "estimate_optional_acs_pool_peak_bytes",
    "preflight_pooled_ladder_geography",
    "spine_column",
    "validate_pool_location_options",
    "with_optional_acs_spine",
]

ASEC_PUF_SPINE = "asec_puf"

#: The block-ladder columns whose presence marks a donor with certified
#: assigned geography (the base-O build line). Such a donor keeps its
#: congressional district and county through pooling, with its PUMA derived
#: exactly from its 2020 tract instead of drawn within its state.
DONOR_ASSIGNED_GEOGRAPHY_COLUMNS = (
    "tract_geoid",
    "congressional_district_geoid",
    "county_fips",
)

# The launch worker has a 30 GB RSS budget. The estimate includes the two
# incoming frames, the pooled tables once, the household tables that
# assigning geography holds beside them (see _geography_household_tables),
# and a fixed allowance for pandas/Python scratch allocations.
DEFAULT_ACS_POOL_PEAK_LIMIT_BYTES = int(
    os.environ.get("POPULACE_ACS_POOL_PEAK_LIMIT_BYTES", 30_000_000_000)
)
_PEAK_ESTIMATE_FIXED_OVERHEAD_BYTES = 256 * 1024**2
_ID_OVERLAP_CHUNK_ROWS = 65_536
_PUMA_LADDER_ANCHOR_COLUMN = "__microcosm_puma_ladder_anchor"

#: Frame-metadata key of the pooled ``block_v1`` location record (the
#: :func:`~microcosm.build.us_runtime.block_location.us_block_location_manifest`
#: record plus this line's donor-block accounting).
ACS_POOL_BLOCK_LOCATION_METADATA_KEY = "acs_pool_block_location"
#: Donor (ASEC-by-PUF) rows under ``block_v1`` keep the block their
#: ``block_v1`` base drew within their CPS source geography, with no redraw.
#: The line refuses a donor base located under any other rule, and any donor
#: row without a block (:data:`ACS_POOL_DONOR_LOCATION_REFUSAL`).
DONOR_BLOCK_PRESERVED = "preserved_donor_block"
#: Why a ``block_v1`` ACS pool refuses a donor base its own rule did not
#: locate. A legacy base draws a district by SOI return counts and then a
#: block within it, so its blocks can leave the county the CPS identifies.
ACS_POOL_DONOR_LOCATION_REFUSAL = (
    "location_rule='block_v1' on the ACS pool keeps each donor's block, so "
    "the donor base must have drawn those blocks under block_v1, each "
    "household within its CPS source geography. Build the base with "
    "tools/build_us_puf_support_base.py --location-rule block_v1."
)
#: Why this line refuses ``location_clones > 1`` today; admitting K > 1 end
#: to end is the follow-up to microcosm#696.
ACS_POOL_LOCATION_CLONES_REFUSAL = (
    "location_clones > 1 is not yet admitted on the ACS local-release line. "
    "(1) block_location.clone_frame_for_location adds an "
    "'{entity}_location_clone_index' column to every entity table; those "
    "names are model-named, are not policyengine-us variables and are not in "
    "microcosm.data.stored_inputs.US_STORED_NON_VARIABLE_COLUMNS, so the "
    "package stage's stored-inputs gate "
    "(tools/build_us_acs_local_release.py:_require_stored_inputs -> "
    "stored_inputs.require_h5_stored_inputs) refuses the release. "
    "(2) base_pool._assign_pooled_block_location preserves each ASEC-by-PUF "
    "donor's already-assigned block rather than redrawing it, so K copies of "
    "a preserved donor would be K identical locations, not K draws; no rule "
    "for redrawing preserved donor blocks per clone exists yet. "
    "Use location_clones=1."
)


def spine_column(entity: str) -> str:
    """Return the entity-prefixed base-spine metadata column."""

    if not isinstance(entity, str) or not entity:
        raise ValueError("entity must be a non-empty string.")
    return f"{entity}_spine"


def with_optional_acs_spine(
    base: Frame,
    acs: Frame | None = None,
    *,
    acs_share: float = 0.5,
    max_peak_bytes: int | None = DEFAULT_ACS_POOL_PEAK_LIMIT_BYTES,
    puma_ladder: UsPumaLadder | None = None,
    geography_seed: int = 0,
    expected_congressional_district_vintage: str | None = None,
    location_rule: str = US_LOCATION_RULE_LEGACY,
    block_ladder: UsLocationLadder | None = None,
    location_seed: int = 0,
    location_clones: int = 1,
    donor_location_rule: str | None = None,
    dropped_base_person_columns: Sequence[str] = (),
) -> Frame:
    """Append an ACS frame while conserving the base's household mass.

    The no-ACS path is an identity operation: it returns ``base`` itself before
    validating, copying, tagging, estimating memory, or changing weights. When
    ACS is present, the two frames receive entity-prefixed spine tags, are
    aligned with missing values for source-specific columns, and are assembled
    with the same ID-remapping semantics as :meth:`microcosm.frame.Frame.concat`.

    ``acs_share`` allocates that share of the incoming base household mass to
    ACS. The remaining share stays on the ASEC-by-PUF spine. Each allocation is
    recorded as a deliberate :class:`~microcosm.frame.MassChangeRecord`.

    When ``puma_ladder`` is present, ACS records retain their known 2020 PUMA.
    ASEC-by-PUF records without assigned geography draw a PUMA within their
    state and then draw a congressional district and county from the ladder;
    records carrying the certified block-ladder triple (tract, congressional
    district, county) keep their assigned district and county, with PUMA
    derived exactly from the 2020 tract (see
    :func:`donor_assigned_geography_complete`). Assignment happens on the
    newly assembled household table before the result is built from the
    pooled tables with :meth:`~microcosm.frame.Frame.adopt`, which stores
    them without copying.

    The pool takes ``acs`` over. It builds the pooled tables one at a time,
    the person table first, and each table one column at a time, so it holds
    one pooled copy of the data; once a pooled table is built it replaces
    the ACS frame's table with one that has the same rows and no columns, so
    the ACS table and its pooled table are not held together. ``acs`` can't
    be used after the call, nor after a failure once the tables are being
    pooled, such as a geography error. Only the ACS frame object changes:
    the DataFrame objects it held are left as they were, so another frame
    or caller that holds one still reads it. ``base`` is unchanged.

    ``max_peak_bytes`` is a fail-fast bound on estimated frame-resident peak
    memory. Pass ``None`` to disable the preflight. The estimate counts both
    inputs, the pooled tables once and, when the pool assigns geography, the
    household tables that holds beside them: two for a ``puma_ladder``, one
    for ``location_rule='block_v1'``. It intentionally does not claim to
    account for unrelated objects already in the process.

    ``location_rule`` selects the household location rule. ``"legacy"`` (the
    default) is the PUMA-ladder behaviour above, byte for byte, and refuses
    ``block_ladder``, a nonzero ``location_seed`` and ``location_clones != 1``.
    ``"block_v1"`` (microcosm#696) replaces the PUMA-ladder draw with one 2020
    census block per household from ``block_ladder`` (which must carry the
    per-block ``puma``): ACS rows draw a block within their observed PUMA,
    and ASEC-by-PUF donor rows keep the block their base drew (no redraw).
    ``donor_location_rule`` is the rule the donor base recorded; ``block_v1``
    requires it to be ``"block_v1"``, so every kept block lies in its CPS
    source geography, and refuses a donor row without a block. Every
    geography column then derives from the block (see
    :func:`_assign_pooled_block_location`), and the location record is stored
    in the result's metadata under :data:`ACS_POOL_BLOCK_LOCATION_METADATA_KEY`.
    ``puma_ladder`` and ``geography_seed`` play no part in a ``block_v1``
    assignment, so a ``puma_ladder`` or a nonzero ``geography_seed`` is
    refused rather than ignored.

    ``dropped_base_person_columns`` names base person columns the pool leaves
    out, for a column only base rows carry that no ACS row could fill (the
    CPS attainment stage's, microcosm#297). The pool's column order leaves
    them out, so the base is never copied without them and the memory
    preflight sees the inputs as received and budgets the projected output.
    Each name must be a base person column the ACS frame does not carry.
    """

    if acs is None:
        return base

    validate_pool_location_options(
        location_rule,
        block_ladder=block_ladder,
        location_seed=location_seed,
        location_clones=location_clones,
        geography_seed=geography_seed,
        donor_location_rule=donor_location_rule,
    )
    if location_rule == US_LOCATION_RULE_BLOCK_V1 and puma_ladder is not None:
        raise ValueError(
            "puma_ladder assigns geography only under the legacy location "
            "rule; a block_v1 pool derives every geography from block_ladder. "
            "Refusing puma_ladder rather than ignoring it."
        )
    share = _validated_acs_share(acs_share)
    limit = _validated_peak_limit(max_peak_bytes)
    _require_us_base_frame(base, label="base")
    _require_us_base_frame(acs, label="ACS")
    dropped = _validated_dropped_base_person_columns(
        base, acs, dropped_base_person_columns
    )

    base_tables = _entity_table_refs(base)
    acs_tables = _entity_table_refs(acs)
    _validate_spine_metadata(base_tables, spine=ASEC_PUF_SPINE)
    _validate_spine_metadata(acs_tables, spine=ACS_2024_1YR_SPINE)
    base_support_metadata = _has_complete_support_metadata(
        base_tables,
        label="Base",
    )
    acs_support_metadata = False
    if base_support_metadata:
        acs_support_metadata = _has_complete_support_metadata(
            acs_tables,
            label="ACS",
        )
        if acs_support_metadata:
            _validate_acs_support_metadata(acs_tables)
    populate_acs_support_metadata = base_support_metadata and not acs_support_metadata
    column_orders = _aligned_column_orders(
        base,
        acs,
        add_acs_support_metadata=base_support_metadata,
        dropped_base_person_columns=dropped,
    )
    id_offsets = _id_remap_offsets(base_tables, acs_tables)
    _validate_concat_strata(base, id_offsets)

    estimated_peak = _estimate_peak_bytes(
        base,
        acs,
        base_tables=base_tables,
        acs_tables=acs_tables,
        column_orders=column_orders,
        populate_acs_support_metadata=populate_acs_support_metadata,
        geography_household_tables=_geography_household_tables(
            location_rule, puma_ladder=puma_ladder
        ),
    )
    # The pool empties each ACS table as it goes; nothing else may hold them.
    del acs_tables
    if limit is not None and estimated_peak > limit:
        raise MemoryError(
            "Optional ACS pool assembly is estimated to require "
            f"{_format_bytes(estimated_peak)} of frame-resident peak memory, "
            f"above max_peak_bytes={_format_bytes(limit)}. Increase the limit "
            "only on a worker with sufficient memory, or reduce the input pool."
        )

    original_mass = base.weights_for("household").total
    base_target = original_mass * (1.0 - share)
    acs_target = original_mass - base_target
    household_weights, mass_log = _pooled_household_weights(
        base,
        acs,
        base_target=base_target,
        acs_target=acs_target,
        original_mass=original_mass,
    )
    acs_strata = pd.Series(
        ACS_2024_1YR_SPINE,
        index=pd.RangeIndex(acs.n("person")),
        dtype=object,
        name="stratum",
    )
    tables, household_order = _combined_tables(
        base_tables,
        acs,
        column_orders=column_orders,
        id_offsets=id_offsets,
        populate_acs_support_metadata=populate_acs_support_metadata,
    )
    location_record: dict[str, Any] | None = None
    if location_rule == US_LOCATION_RULE_BLOCK_V1:
        assert block_ladder is not None  # validate_pool_location_options
        location_record = _assign_pooled_block_location(
            tables,
            block_ladder,
            seed=location_seed,
            donor_location_rule=donor_location_rule,
            expected_congressional_district_vintage=(
                expected_congressional_district_vintage
            ),
        )
    elif puma_ladder is not None:
        _assign_pooled_puma_ladder(
            tables,
            puma_ladder,
            seed=geography_seed,
            expected_congressional_district_vintage=(
                expected_congressional_district_vintage
            ),
        )
    if household_order is not None:
        reordered = household_weights.values[household_order]
        household_weights = Weights(reordered, household_weights.kind)

    household_weights = _with_exact_total(household_weights, original_mass)
    strata = pd.concat([base.strata, acs_strata], ignore_index=True)
    result = Frame.adopt(
        tables,
        base.schema,
        {"household": household_weights},
        strata,
        mass_log=mass_log,
        metadata=(
            None
            if location_record is None
            else {ACS_POOL_BLOCK_LOCATION_METADATA_KEY: location_record}
        ),
    )
    if not np.isclose(
        result.weights_for("household").total,
        original_mass,
        rtol=1e-12,
        atol=0.0,
    ):
        raise RuntimeError("Optional ACS pool assembly failed to conserve mass.")
    return result


def estimate_optional_acs_pool_peak_bytes(
    base: Frame,
    acs: Frame,
    *,
    dropped_base_person_columns: Sequence[str] = (),
) -> int:
    """Estimate frame-resident peak bytes for optional ACS pool assembly.

    This is a conservative data-dependent estimate rather than an RSS
    measurement. It counts both live input frames, the pooled tables once,
    and a fixed pandas/Python allowance. The pooled tables leave out
    ``dropped_base_person_columns``, as :func:`with_optional_acs_spine` does.
    It counts a pool without geography: a pool that assigns geography (a
    ``puma_ladder``, or ``location_rule='block_v1'``) holds more household
    tables for a moment, and its own preflight counts them too
    (:func:`_geography_household_tables`).
    """

    _require_us_base_frame(base, label="base")
    _require_us_base_frame(acs, label="ACS")
    dropped = _validated_dropped_base_person_columns(
        base, acs, dropped_base_person_columns
    )
    base_tables = _entity_table_refs(base)
    acs_tables = _entity_table_refs(acs)
    _validate_spine_metadata(base_tables, spine=ASEC_PUF_SPINE)
    _validate_spine_metadata(acs_tables, spine=ACS_2024_1YR_SPINE)
    base_support_metadata = _has_complete_support_metadata(
        base_tables,
        label="Base",
    )
    acs_support_metadata = False
    if base_support_metadata:
        acs_support_metadata = _has_complete_support_metadata(
            acs_tables,
            label="ACS",
        )
        if acs_support_metadata:
            _validate_acs_support_metadata(acs_tables)
    column_orders = _aligned_column_orders(
        base,
        acs,
        add_acs_support_metadata=base_support_metadata,
        dropped_base_person_columns=dropped,
    )
    id_offsets = _id_remap_offsets(base_tables, acs_tables)
    _validate_concat_strata(base, id_offsets)
    return _estimate_peak_bytes(
        base,
        acs,
        base_tables=base_tables,
        acs_tables=acs_tables,
        column_orders=column_orders,
        populate_acs_support_metadata=(
            base_support_metadata and not acs_support_metadata
        ),
        geography_household_tables=0,
    )


def _validated_acs_share(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("acs_share must be a number strictly between 0 and 1.")
    try:
        share = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "acs_share must be a number strictly between 0 and 1."
        ) from exc
    if not np.isfinite(share) or not 0.0 < share < 1.0:
        raise ValueError("acs_share must be a finite number strictly between 0 and 1.")
    return share


def _validated_peak_limit(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError("max_peak_bytes must be a positive integer or None.")
    limit = int(value)
    if limit <= 0:
        raise ValueError("max_peak_bytes must be a positive integer or None.")
    return limit


def _require_us_base_frame(frame: Frame, *, label: str) -> None:
    if not isinstance(frame, Frame):
        raise TypeError(f"{label} must be a Frame, got {type(frame).__name__}.")
    if frame.schema != US_SCHEMA:
        raise ValueError(f"{label} must use the US entity schema.")
    if frame.weighted_entities != ("household",):
        raise ValueError(
            f"{label} must carry household weights only; got weighted entities "
            f"{list(frame.weighted_entities)}."
        )


def _entity_table_refs(frame: Frame) -> dict[str, pd.DataFrame]:
    return {entity: frame.table(entity) for entity in frame.entities}


def _validated_dropped_base_person_columns(
    base: Frame, acs: Frame, columns: Sequence[str]
) -> tuple[str, ...]:
    if isinstance(columns, str):
        raise TypeError("dropped_base_person_columns must be a sequence of names.")
    dropped = tuple(str(column) for column in columns)
    if len(set(dropped)) != len(dropped):
        raise ValueError(f"dropped_base_person_columns repeats a name: {dropped}.")
    base_person = base.table(US_SCHEMA.person_entity)
    acs_person = acs.table(US_SCHEMA.person_entity)
    protected = {
        US_SCHEMA.person_id_column,
        spine_column(US_SCHEMA.person_entity),
        *(US_SCHEMA.membership_column(group) for group in US_SCHEMA.group_entities),
        *_support_metadata_columns(US_SCHEMA.person_entity),
    }
    for column in dropped:
        if column in protected:
            raise ValueError(
                f"dropped_base_person_columns names {column!r}, a column the "
                "pool needs."
            )
        if column not in base_person.columns:
            raise ValueError(
                f"dropped_base_person_columns names {column!r}, which the base "
                "person table does not carry."
            )
        if column in acs_person.columns:
            raise ValueError(
                f"dropped_base_person_columns names {column!r}, which the ACS "
                "person table carries; dropping it from the base would leave it "
                "missing on every base row."
            )
    return dropped


def _combined_tables(
    base_tables: dict[str, pd.DataFrame],
    acs: Frame,
    *,
    column_orders: dict[str, list[str]],
    id_offsets: dict[str, int],
    populate_acs_support_metadata: bool,
) -> tuple[dict[str, pd.DataFrame], np.ndarray | None]:
    """Pool the base's and the ACS frame's tables, one column at a time.

    Each pooled column is ``pd.concat`` of the base's and the ACS view's
    one-column frames, or of a frame with no columns and the side's rows
    where a side lacks the column, which gives the type a whole-table join
    gives. A group table whose pooled IDs are out of order takes each column
    in the stable order of its IDs as it builds it. Each pooled table holds
    one block per column, its ``attrs`` and column-index name as
    ``pd.concat`` of the two views keeps them, and a ``RangeIndex``. Once an
    entity's pooled table is built, the ACS frame's table is replaced by one
    with its rows and no columns (:func:`_release_acs_table`).
    """

    tables: dict[str, pd.DataFrame] = {}
    household_order: np.ndarray | None = None
    for entity in US_SCHEMA.entities:
        base_view = _prepared_source_view(
            base_tables[entity],
            entity=entity,
            spine=ASEC_PUF_SPINE,
            id_offsets={},
            populate_support_metadata=False,
        )
        acs_view = _prepared_source_view(
            acs.table(entity),
            entity=entity,
            spine=ACS_2024_1YR_SPINE,
            id_offsets=id_offsets,
            populate_support_metadata=populate_acs_support_metadata,
        )
        order: np.ndarray | None = None
        if entity in US_SCHEMA.group_entities:
            ids = _pooled_column(base_view, acs_view, US_SCHEMA.id_column(entity))
            if not ids.is_monotonic_increasing:
                order = np.argsort(ids.to_numpy(), kind="stable")
                if entity == "household":
                    household_order = order
            del ids
        columns: dict[str, pd.Series] = {}
        for column in column_orders[entity]:
            pooled = _pooled_column(base_view, acs_view, column)
            if order is not None:
                pooled = pooled.take(order).reset_index(drop=True)
            columns[column] = pooled
        table = pd.DataFrame(columns, copy=False)
        del columns
        if base_view.columns.name == acs_view.columns.name:
            table.columns.name = base_view.columns.name
        if base_view.attrs and base_view.attrs == acs_view.attrs:
            table.attrs = copy.deepcopy(base_view.attrs)
        del base_view, acs_view
        _release_acs_table(acs, entity)
        tables[entity] = table
    return tables, household_order


def _pooled_column(
    base_view: pd.DataFrame, acs_view: pd.DataFrame, column: str
) -> pd.Series:
    """One pooled column: the base's rows, then the ACS rows.

    A side without the column gives a frame with its rows and no columns,
    so ``pd.concat`` fills those rows with missing values in the type a
    whole-table join gives the column.
    """

    parts = [
        view[column].to_frame()
        if column in view.columns
        else pd.DataFrame(index=pd.RangeIndex(len(view)))
        for view in (base_view, acs_view)
    ]
    return pd.concat(parts, ignore_index=True, sort=False)[column]


def _release_acs_table(acs: Frame, entity: str) -> None:
    """Replace the ACS frame's ``entity`` table with its rows and no columns.

    The pool takes the ACS frame over, so its data and the pooled tables are
    not held together. Only the frame's own mappings change, of its tables
    and of the read-only views it keeps of them: the DataFrame object it held
    is left as it was, so another frame or a caller that holds it still reads
    it, and keeps it in memory.
    """

    held = acs._tables  # the pool owns ``acs`` from here on
    held[entity] = pd.DataFrame(index=held[entity].index)
    acs._read_only_views.pop(entity, None)  # holds the table's data too


def donor_assigned_geography_complete(
    household: pd.DataFrame,
    donor_mask: pd.Series | None = None,
) -> bool:
    """True when every (masked) row carries the assigned-geography triple.

    The triple is :data:`DONOR_ASSIGNED_GEOGRAPHY_COLUMNS` — the columns a
    donor built through the block-ladder geography stage carries. All-present
    and all-non-empty means the donor's certified assignment can be preserved
    through pooling; all-absent means the legacy state-conditional PUMA draw
    applies. Anything in between is a defective donor and fails loudly rather
    than silently mixing preserved and drawn geography.
    """

    present = [
        column
        for column in DONOR_ASSIGNED_GEOGRAPHY_COLUMNS
        if column in household.columns
    ]
    if not present:
        return False
    if len(present) != len(DONOR_ASSIGNED_GEOGRAPHY_COLUMNS):
        missing = sorted(set(DONOR_ASSIGNED_GEOGRAPHY_COLUMNS) - set(present))
        raise ValueError(
            "Donor household table carries a partial assigned-geography "
            f"surface: {sorted(present)} present but {missing} absent. A "
            "donor either provides the full block-ladder triple or none of it."
        )
    view = household if donor_mask is None else household.loc[donor_mask]
    incomplete: dict[str, int] = {}
    for column in DONOR_ASSIGNED_GEOGRAPHY_COLUMNS:
        values = view[column]
        empty = values.isna() | values.astype(str).str.strip().eq("")
        if empty.any():
            incomplete[column] = int(empty.sum())
    if incomplete:
        raise ValueError(
            "Donor household rows carry a partially assigned geography "
            f"surface (empty value counts: {incomplete}). Preserving a mix "
            "of assigned and unassigned donor geography would silently blend "
            "certified and drawn assignments; fix the donor instead."
        )
    return True


def _tract_to_puma(ladder: UsPumaLadder) -> pd.Series:
    """The ladder's (PUMA, tract) overlap read as an exact tract -> PUMA map.

    2020 tracts nest in exactly one 2020 PUMA, so each tract appears in the
    overlap table under a single PUMA; a duplicate with a conflicting PUMA is
    a ladder defect, not an overlap.
    """

    tracts = np.asarray(ladder.tract_overlap_tract, dtype=np.int64)
    pumas = np.asarray(ladder.tract_overlap_puma, dtype=np.int64)
    mapping = pd.Series(pumas, index=tracts)
    duplicated = mapping.index.duplicated(keep=False)
    if duplicated.any():
        conflicting = mapping[duplicated].groupby(level=0).nunique()
        conflicting = conflicting[conflicting > 1]
        if len(conflicting):
            raise ValueError(
                "US PUMA ladder tract overlap assigns tract(s) to multiple "
                f"PUMAs: {conflicting.head().index.tolist()}; 2020 tracts "
                "nest in exactly one 2020 PUMA."
            )
        mapping = mapping[~mapping.index.duplicated(keep="first")]
    return mapping


def _derived_donor_puma(
    household: pd.DataFrame,
    donor_rows: pd.Series,
    ladder: UsPumaLadder,
) -> pd.Series:
    """Derive donor PUMAs from assigned tracts via the ladder overlap."""

    tracts = pd.to_numeric(household.loc[donor_rows, "tract_geoid"], errors="coerce")
    invalid = (
        tracts.isna()
        | ~np.isfinite(tracts)
        | (tracts <= 0)
        | (np.mod(tracts.fillna(0.5), 1) != 0)
    )
    if invalid.any():
        examples = household.loc[donor_rows, "tract_geoid"].loc[invalid].head().tolist()
        raise ValueError(
            "Donor households must carry parseable integral 11-digit tract "
            f"geoids to derive their PUMA; invalid value(s): {examples}."
        )
    mapping = _tract_to_puma(ladder)
    derived = tracts.astype(np.int64).map(mapping)
    unmapped = derived.isna()
    if unmapped.any():
        examples = sorted(set(tracts.astype(np.int64)[unmapped].head().tolist()))
        raise ValueError(
            "Donor tract geoid(s) absent from the US PUMA ladder tract "
            f"overlap: {examples}. The donor's geography vintage must match "
            "the ladder's 2020 tract layer."
        )
    derived = derived.astype(np.int64)
    states = pd.to_numeric(household.loc[donor_rows, "state_fips"]).astype(np.int64)
    inconsistent = (derived // 100_000) != states
    if inconsistent.any():
        examples = sorted(
            set(
                zip(
                    states[inconsistent].head(),
                    derived[inconsistent].head(),
                    strict=True,
                )
            )
        )
        raise ValueError(
            f"Derived donor PUMA state prefixes disagree with state_fips: {examples}."
        )
    return derived


def _preserved_donor_geography(
    household: pd.DataFrame,
    donor_rows: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Validate and normalize the donor's assigned CD and county columns."""

    states = pd.to_numeric(household.loc[donor_rows, "state_fips"]).astype(np.int64)
    cd = pd.to_numeric(
        household.loc[donor_rows, "congressional_district_geoid"],
        errors="coerce",
    )
    cd_invalid = cd.isna() | (np.mod(cd.fillna(0.5), 1) != 0)
    if cd_invalid.any():
        examples = (
            household.loc[donor_rows, "congressional_district_geoid"]
            .loc[cd_invalid]
            .head()
            .tolist()
        )
        raise ValueError(
            "Donor congressional_district_geoid values must be integral "
            f"state*100+district geoids; invalid value(s): {examples}."
        )
    cd = cd.astype(np.int64)
    if ((cd // 100) != states).any():
        raise ValueError(
            "Donor congressional_district_geoid state prefixes disagree "
            "with state_fips."
        )
    county = pd.to_numeric(household.loc[donor_rows, "county_fips"], errors="coerce")
    county_invalid = county.isna() | (np.mod(county.fillna(0.5), 1) != 0)
    if county_invalid.any():
        examples = (
            household.loc[donor_rows, "county_fips"].loc[county_invalid].head().tolist()
        )
        raise ValueError(
            "Donor county_fips values must be integral 5-digit state+county "
            f"codes; invalid value(s): {examples}."
        )
    county = county.astype(np.int64)
    if ((county // 1_000) != states).any():
        raise ValueError("Donor county_fips state prefixes disagree with state_fips.")
    # 2020 tracts nest in counties: the assigned county must equal the
    # tract's own county prefix, or the preserved pair is incoherent.
    tracts = pd.to_numeric(
        household.loc[donor_rows, "tract_geoid"], errors="coerce"
    ).astype(np.int64)
    mismatched = (tracts // 1_000_000) != county
    if mismatched.any():
        examples = sorted(
            set(
                zip(
                    tracts[mismatched].head().tolist(),
                    county[mismatched].head().tolist(),
                    strict=True,
                )
            )
        )
        raise ValueError(
            "Donor county_fips disagrees with the assigned tract's county "
            f"prefix: {examples}."
        )
    county_strings = pd.Series(
        [f"{value:05d}" for value in county.tolist()],
        index=county.index,
        dtype=object,
    )
    return cd, county_strings


def preflight_pooled_ladder_geography(
    base_household: pd.DataFrame,
    acs_household: pd.DataFrame,
    ladder: UsPumaLadder | None,
    *,
    location_rule: str = US_LOCATION_RULE_LEGACY,
    block_ladder: UsLocationLadder | None = None,
    donor_location_rule: str | None = None,
) -> str:
    """Validate everything pooled ladder assignment needs, before transfer.

    The QRF transfer is the expensive stage; geography incompatibilities
    (an unmapped donor tract, incoherent preserved values, an ACS PUMA the
    ladder does not know, a donor state without ladder PUMAs) must fail
    here, not after the fits have run. Returns the donor geography mode
    (``"preserved_assigned"`` or ``"ladder_drawn"``); raises ``ValueError``
    on any incompatibility, matching the assignment-time checks.

    Under ``location_rule="block_v1"`` the checks are the block assignment's
    instead (:func:`_assign_pooled_block_location`), against
    ``block_ladder``; ``ladder`` is not consulted. ``donor_location_rule``
    must then be ``"block_v1"``, every donor must carry a ladder block, and
    the returned mode is :data:`DONOR_BLOCK_PRESERVED`.
    """

    if location_rule != US_LOCATION_RULE_LEGACY:
        if location_rule != US_LOCATION_RULE_BLOCK_V1:
            raise ValueError(
                f"location_rule must be one of {US_LOCATION_RULE_CHOICES}, got "
                f"{location_rule!r}."
            )
        if block_ladder is None:
            raise ValueError("location_rule='block_v1' requires a block_ladder.")
        _require_block_v1_donor_rule(donor_location_rule)
        return _preflight_pooled_block_location(
            base_household, acs_household, block_ladder
        )
    if block_ladder is not None:
        raise ValueError(
            "block_ladder is only used by location_rule='block_v1'; the legacy "
            "rule assigns geography from the PUMA ladder."
        )
    if donor_location_rule is not None:
        raise ValueError(_LEGACY_DONOR_RULE_REFUSAL)
    if ladder is None:
        raise ValueError("The legacy location rule requires a PUMA ladder.")

    mode = "ladder_drawn"
    if len(base_household):
        donor_rows = pd.Series(True, index=base_household.index)
        if donor_assigned_geography_complete(base_household):
            _derived_donor_puma(base_household, donor_rows, ladder)
            _preserved_donor_geography(base_household, donor_rows)
            mode = "preserved_assigned"
        else:
            states = set(pd.to_numeric(base_household["state_fips"]).astype(np.int64))
            ladder_states = set((ladder.puma // 100_000).astype(int).tolist())
            missing = sorted(states - ladder_states)
            if missing:
                raise ValueError(
                    "Donor state_fips without any ladder PUMA (state-"
                    f"conditional draw impossible): {missing}."
                )
    if len(acs_household):
        if "puma" not in acs_household.columns:
            raise ValueError(
                "ACS household table must carry canonical seven-digit puma "
                "geoids before PUMA-ladder assignment."
            )
        parsed = pd.to_numeric(acs_household["puma"], errors="coerce")
        invalid = parsed.isna() | ~np.isfinite(parsed) | (parsed <= 0)
        if invalid.any():
            examples = acs_household["puma"].loc[invalid].head().tolist()
            raise ValueError(
                "Every ACS household must carry its observed seven-digit "
                f"PUMA geoid; invalid value(s): {examples}."
            )
        known = np.isin(parsed.astype(np.int64).to_numpy(), ladder.puma)
        if not known.all():
            examples = sorted(set(parsed.astype(np.int64)[~known].head().tolist()))
            raise ValueError(f"ACS PUMA geoid(s) absent from the ladder: {examples}.")
    return mode


def _assign_pooled_puma_ladder(
    tables: dict[str, pd.DataFrame],
    ladder: UsPumaLadder,
    *,
    seed: int,
    expected_congressional_district_vintage: str | None,
) -> None:
    """Assign the ladder, preserving a donor's certified assigned geography.

    ACS PUMAs are always observed anchors. Donor (ASEC-by-PUF) rows come in
    two build lines: a donor without assigned geography draws a PUMA within
    its state (the buildl behavior), while a donor carrying the block-ladder
    triple (tract, congressional district, county — the base-O behavior)
    keeps its certified congressional district and county, with its PUMA
    derived exactly from its 2020 tract. Assigned and drawn donor geography
    never mix; partial assignment fails loudly.
    """

    household = tables["household"]
    tag = spine_column("household")
    if tag not in household:
        raise ValueError(f"Pooled household table lacks required spine tag {tag!r}.")
    if "puma" not in household:
        raise ValueError(
            "ACS household table must carry canonical seven-digit puma geoids "
            "before PUMA-ladder assignment."
        )
    if _PUMA_LADDER_ANCHOR_COLUMN in household:
        raise ValueError(
            "Pooled household table conflicts with the internal PUMA-ladder "
            f"anchor column {_PUMA_LADDER_ANCHOR_COLUMN!r}."
        )

    acs_rows = household[tag].eq(ACS_2024_1YR_SPINE)
    known = pd.to_numeric(household.loc[acs_rows, "puma"], errors="coerce")
    invalid = known.isna() | ~np.isfinite(known) | (known <= 0)
    if invalid.any():
        examples = household.loc[acs_rows, "puma"].loc[invalid].head().tolist()
        raise ValueError(
            "Every ACS household must carry its observed seven-digit PUMA "
            f"geoid before ladder assignment; invalid value(s): {examples}."
        )

    donor_rows = ~acs_rows
    preserve = bool(donor_rows.any()) and donor_assigned_geography_complete(
        household, donor_rows
    )

    # Anchor semantics: the ACS spine's source PUMA is always observed. A
    # donor with certified assigned geography anchors on its tract-derived
    # PUMA; a legacy donor leaves its anchor empty and draws within state.
    anchor = household["puma"].where(acs_rows).astype(object)
    preserved_cd: pd.Series | None = None
    preserved_county: pd.Series | None = None
    if preserve:
        derived_puma = _derived_donor_puma(household, donor_rows, ladder)
        preserved_cd, preserved_county = _preserved_donor_geography(
            household, donor_rows
        )
        anchor.loc[donor_rows] = pd.Series(
            [f"{value:07d}" for value in derived_puma.tolist()],
            index=derived_puma.index,
            dtype=object,
        )
    # The pooled household table holds one block per column.
    with fragmentation_warnings_silenced():
        household[_PUMA_LADDER_ANCHOR_COLUMN] = anchor
    assigned = assign_us_puma_ladder(
        household,
        ladder,
        seed=seed,
        expected_congressional_district_vintage=(
            expected_congressional_district_vintage
        ),
        puma_column=_PUMA_LADDER_ANCHOR_COLUMN,
    )
    if preserve:
        assert preserved_cd is not None and preserved_county is not None
        assigned.loc[donor_rows, "congressional_district_geoid"] = preserved_cd
        assigned.loc[donor_rows, "county_fips"] = preserved_county
        # The sampled county is overwritten above; the retained tract also
        # determines the donor's calibration county, including CT regions.
        # _derived_donor_puma validated the tracts as integral, but pooling
        # beside tractless ACS rows can leave them as floats.
        tracts = pd.to_numeric(assigned.loc[donor_rows, "tract_geoid"])
        assigned.loc[donor_rows, COUNTY_FIPS_2023_COLUMN] = (
            county_fips_2023_from_tracts(
                [f"{tract:011d}" for tract in tracts.astype(np.int64).tolist()]
            )
        )
    assigned.drop(columns=[_PUMA_LADDER_ANCHOR_COLUMN], inplace=True)
    tables["household"] = assigned


def validate_pool_location_options(
    location_rule: str,
    *,
    block_ladder: UsLocationLadder | None,
    location_seed: int,
    location_clones: int,
    geography_seed: int,
    donor_location_rule: str | None = None,
) -> None:
    """Refuse location options the selected rule would silently ignore.

    ``donor_location_rule`` is the rule the donor base recorded: ``block_v1``
    requires ``"block_v1"`` (:data:`ACS_POOL_DONOR_LOCATION_REFUSAL`), and the
    legacy rule, which never reads it, refuses any value.
    """

    if location_rule not in US_LOCATION_RULE_CHOICES:
        raise ValueError(
            f"location_rule must be one of {US_LOCATION_RULE_CHOICES}, got "
            f"{location_rule!r}."
        )
    if isinstance(location_seed, bool) or not isinstance(
        location_seed, (int, np.integer)
    ):
        raise ValueError(f"location_seed must be an integer, got {location_seed!r}.")
    if isinstance(location_clones, bool) or not isinstance(
        location_clones, (int, np.integer)
    ):
        raise ValueError(
            f"location_clones must be an integer, got {location_clones!r}."
        )
    if location_rule == US_LOCATION_RULE_LEGACY:
        if block_ladder is not None:
            raise ValueError(
                "block_ladder is only used by location_rule='block_v1'; the "
                "legacy rule assigns geography from the PUMA ladder."
            )
        if int(location_seed) != 0 or int(location_clones) != 1:
            raise ValueError(
                "location_seed and location_clones apply only to "
                "location_rule='block_v1'; the legacy rule takes its seed from "
                f"geography_seed (got location_seed={location_seed!r}, "
                f"location_clones={location_clones!r})."
            )
        if donor_location_rule is not None:
            raise ValueError(_LEGACY_DONOR_RULE_REFUSAL)
        return
    if block_ladder is None:
        raise ValueError("location_rule='block_v1' requires a block_ladder.")
    _require_block_v1_donor_rule(donor_location_rule)
    if block_ladder.puma is None:
        raise ValueError(
            "location_rule='block_v1' on the ACS pool needs a block ladder that "
            "carries the per-block 'puma' array: ACS rows draw within their "
            "observed PUMA."
        )
    if int(location_seed) < 0:
        raise ValueError(f"location_seed must be non-negative, got {location_seed!r}.")
    if int(location_clones) < 1:
        raise ValueError(f"location_clones must be >= 1, got {location_clones!r}.")
    if int(location_clones) > 1:
        raise ValueError(ACS_POOL_LOCATION_CLONES_REFUSAL)
    if int(geography_seed) != 0:
        raise ValueError(
            "geography_seed seeds only the legacy PUMA-ladder draw; under "
            "location_rule='block_v1' the draw is seeded by location_seed. "
            f"Refusing geography_seed={geography_seed!r} rather than ignoring it."
        )


def _acs_block_pumas(puma: pd.Series, ladder: UsLocationLadder) -> np.ndarray:
    """Each ACS household's observed 2020 PUMA, validated against the ladder."""

    parsed = pd.to_numeric(puma, errors="coerce")
    invalid = parsed.isna() | ~np.isfinite(parsed) | (parsed <= 0)
    if invalid.any():
        examples = puma.loc[invalid].head().tolist()
        raise ValueError(
            "Every ACS household must carry its observed seven-digit PUMA "
            f"geoid before block location; invalid value(s): {examples}."
        )
    values = parsed.astype(np.int64).to_numpy()
    assert ladder.puma is not None  # validate_pool_location_options
    known = np.isin(values, ladder.puma)
    if not known.all():
        examples = sorted(set(values[~known][:5].tolist()))
        raise ValueError(
            f"ACS PUMA geoid(s) absent from the block ladder's PUMA layer: {examples}."
        )
    return values


def _donor_block_index(
    donor: pd.DataFrame, ladder: UsLocationLadder
) -> tuple[np.ndarray, np.ndarray]:
    """Donor rows' already-assigned blocks as ladder indices.

    Returns ``(has_block, block_index)``: a donor row whose ``block_geoid`` is
    missing or blank has no block (``-1``), which the caller refuses
    (:func:`_require_every_donor_block`). A present block must be a 15-digit code the ladder carries, in the row's
    ``state_fips``; anything else fails loudly, because preserving an
    unknown or mis-stated block would publish geography the ladder cannot
    derive.
    """

    n = len(donor)
    if "block_geoid" not in donor.columns or n == 0:
        return np.zeros(n, dtype=bool), np.full(n, -1, dtype=np.int64)
    raw = donor["block_geoid"]
    if pd.api.types.is_numeric_dtype(raw):
        # An integer-typed block geoid loses the leading zero of states 01-09.
        text = pd.Series(
            ["" if pd.isna(value) else f"{int(value):015d}" for value in raw.tolist()],
            index=raw.index,
            dtype=object,
        )
    else:
        text = raw.astype(object).where(raw.notna(), "").astype(str).str.strip()
    has_block = (text != "").to_numpy()
    index = np.full(n, -1, dtype=np.int64)
    if not has_block.any():
        return has_block, index
    present = text.to_numpy()[has_block].astype(np.str_)
    malformed = ~((np.char.str_len(present) == 15) & np.char.isdigit(present))
    if malformed.any():
        examples = present[malformed][:5].tolist()
        raise ValueError(
            "Donor block_geoid values must be 15-digit 2020 block codes; "
            f"invalid value(s): {examples}."
        )
    blocks = present.astype(np.int64)
    position = np.clip(np.searchsorted(ladder.block_geoid, blocks), 0, len(ladder) - 1)
    unknown = ladder.block_geoid[position] != blocks
    if unknown.any():
        examples = sorted(set(blocks[unknown][:5].tolist()))
        raise ValueError(
            "Donor block_geoid(s) absent from the block ladder: "
            f"{[f'{value:015d}' for value in examples]}. The donor's block "
            "vintage must match the ladder's 2020 tabulation blocks."
        )
    states = pd.to_numeric(donor["state_fips"], errors="coerce").to_numpy()[has_block]
    mismatch = (blocks // 10**13) != states
    if mismatch.any():
        examples = sorted(
            {
                (f"{block:015d}", int(state))
                for block, state in zip(
                    blocks[mismatch][:5].tolist(),
                    states[mismatch][:5].tolist(),
                    strict=True,
                )
            }
        )
        raise ValueError(
            f"Donor block_geoid state prefixes disagree with state_fips: {examples}."
        )
    index[has_block] = position
    return has_block, index


#: Why the legacy pool rule refuses a donor location rule it would ignore.
_LEGACY_DONOR_RULE_REFUSAL = (
    "donor_location_rule is only read by location_rule='block_v1'; the legacy "
    "rule never reads the donor base's location rule."
)


def _require_block_v1_donor_rule(donor_location_rule: str | None) -> None:
    """Refuse a ``block_v1`` pool whose donor base its own rule did not locate."""

    if donor_location_rule != US_LOCATION_RULE_BLOCK_V1:
        raise ValueError(
            f"{ACS_POOL_DONOR_LOCATION_REFUSAL} The donor base records "
            f"location rule {donor_location_rule!r}."
        )


def _require_every_donor_block(donor: pd.DataFrame, has_block: np.ndarray) -> None:
    """Refuse donor rows without a block: this line never draws one itself."""

    if has_block.all():
        return
    ids = (
        donor["household_id"]
        if "household_id" in donor.columns
        else pd.Series(donor.index, index=donor.index)
    )
    examples = ids[~has_block].head(5).tolist()
    raise ValueError(
        f"{int((~has_block).sum())} donor household(s) carry no block_geoid "
        f"(household_id {examples}). A block_v1 base gives every household a "
        "block, and the ACS pool keeps each donor's block rather than drawing "
        "one."
    )


def _preflight_pooled_block_location(
    base_household: pd.DataFrame,
    acs_household: pd.DataFrame,
    ladder: UsLocationLadder,
) -> str:
    """The ``block_v1`` half of :func:`preflight_pooled_ladder_geography`."""

    if ladder.puma is None:
        raise ValueError(
            "location_rule='block_v1' on the ACS pool needs a block ladder that "
            "carries the per-block 'puma' array."
        )
    if len(base_household):
        has_block, _ = _donor_block_index(base_household, ladder)
        _require_every_donor_block(base_household, has_block)
    if len(acs_household):
        if "puma" not in acs_household.columns:
            raise ValueError(
                "ACS household table must carry canonical seven-digit puma "
                "geoids before block location."
            )
        _acs_block_pumas(acs_household["puma"], ladder)
    return DONOR_BLOCK_PRESERVED


def _assign_pooled_block_location(
    tables: dict[str, pd.DataFrame],
    ladder: UsLocationLadder,
    *,
    seed: int,
    donor_location_rule: str | None,
    expected_congressional_district_vintage: str | None,
) -> dict[str, Any]:
    """Locate every pooled household on one 2020 block (``block_v1``).

    - ACS rows (``household_spine == "acs_2024_1yr"``) draw one block within
      their observed 2020 PUMA, proportional to block population
      (:func:`~microcosm.build.us_runtime.block_location.draw_us_block_locations`,
      keyed by the pooled ``household_id``).
    - ASEC-by-PUF donor rows keep the ``block_geoid`` their base drew. The
      base must record ``donor_location_rule == "block_v1"``, so it drew each
      donor's block within the donor's CPS source geography. Each kept block
      must exist in the ladder and lie in the row's state, and is never
      redrawn. A donor row without a block is refused.

    Every geography column (:func:`location_geography_columns`: block,
    tract, county, place, SLDU/SLDL, CBSA, PUMA, primary CD and any attached
    plan) is then written from the ladder's lookup of the block, for every
    row, so no household carries a geography its block contradicts.
    ``state_fips`` is never rewritten. Returns the manifest record.
    """

    _require_block_v1_donor_rule(donor_location_rule)
    household = tables["household"]
    tag = spine_column("household")
    if tag not in household:
        raise ValueError(f"Pooled household table lacks required spine tag {tag!r}.")
    if "puma" not in household:
        raise ValueError(
            "ACS household table must carry canonical seven-digit puma geoids "
            "before block location."
        )
    if expected_congressional_district_vintage is not None:
        plan = ladder.primary_congressional_district_plan
        if plan != expected_congressional_district_vintage:
            raise ValueError(
                f"US block ladder congressional-district vintage {plan!r} does "
                "not match the vintage the caller expects "
                f"({expected_congressional_district_vintage!r})."
            )
    n = len(household)
    acs_rows = household[tag].eq(ACS_2024_1YR_SPINE).to_numpy()
    donor_rows = ~acs_rows
    household_key = pd.to_numeric(household["household_id"]).to_numpy(np.int64)
    state = pd.to_numeric(household["state_fips"]).to_numpy(np.int64)

    block_index = np.full(n, -1, dtype=np.int64)
    source_geography = np.full(n, DONOR_BLOCK_PRESERVED, dtype=object)
    donor_has_block, donor_index = _donor_block_index(household.loc[donor_rows], ladder)
    _require_every_donor_block(household.loc[donor_rows], donor_has_block)
    preserved = donor_rows.copy()
    block_index[preserved] = donor_index

    drawn = acs_rows
    puma = np.zeros(n, dtype=np.int64)
    if acs_rows.any():
        puma[acs_rows] = _acs_block_pumas(household.loc[acs_rows, "puma"], ladder)
    if drawn.any():
        draw = draw_us_block_locations(
            ladder,
            household_key=household_key[drawn],
            state_fips=state[drawn],
            seed=seed,
            clones=1,
            puma=puma[drawn],
        )
        block_index[drawn] = draw.block_index
        source_geography[drawn] = draw.source_geography
    if (block_index < 0).any():
        raise AssertionError("internal error: a pooled household received no block.")
    if ((ladder.block_geoid[block_index] // 10**13) != state).any():
        raise AssertionError("internal error: a pooled block left its state.")

    derived = derive_us_block_geography(ladder, block_index)
    columns = location_geography_columns(ladder)
    changed = _rederived_donor_changes(household, derived, preserved, columns)
    with fragmentation_warnings_silenced():  # one block per column
        for column in columns:
            household[column] = derived[column]
    if acs_rows.any():
        drawn_puma = pd.to_numeric(household.loc[acs_rows, "puma"]).to_numpy(np.int64)
        if not np.array_equal(drawn_puma, puma[acs_rows]):
            raise AssertionError("internal error: an ACS block left its PUMA.")
    tables["household"] = household

    record = us_block_location_manifest(
        pd.DataFrame(
            {
                LOCATION_CLONE_INDEX_COLUMN: np.zeros(n, dtype=np.int64),
                LOCATION_SOURCE_GEOGRAPHY_COLUMN: source_geography,
                LOCATION_CANDIDATE_BLOCKS_COLUMN: np.zeros(n, dtype=np.int64),
            }
        ),
        ladder,
        seed=seed,
        clones=1,
        candidate_set_rule={
            ACS_2024_1YR_SPINE: (
                f"{SOURCE_GEOGRAPHY_PUMA}: the blocks of the record's observed "
                "2020 PUMA (ACS PUMS ST+PUMA)"
            ),
            ASEC_PUF_SPINE: (
                f"{DONOR_BLOCK_PRESERVED}: the block the donor base drew under "
                "block_v1 within the donor's CPS source geography, kept (never "
                "redrawn) and re-derived through this ladder"
            ),
        },
    )
    record.update(
        {
            "household_key": "pooled household_id (after ACS id remapping)",
            "spine_households": {
                ACS_2024_1YR_SPINE: int(acs_rows.sum()),
                ASEC_PUF_SPINE: int(donor_rows.sum()),
            },
            "donor_blocks": {
                "mode": DONOR_BLOCK_PRESERVED,
                DONOR_BLOCK_PRESERVED: int(preserved.sum()),
                "donor_location_rule": donor_location_rule,
                "rederived_columns_changed": changed,
            },
        }
    )
    return record


def _rederived_donor_changes(
    household: pd.DataFrame,
    derived: dict[str, np.ndarray],
    preserved: np.ndarray,
    columns: tuple[str, ...],
) -> dict[str, int]:
    """Preserved donor rows whose stored, non-empty column differs from the block.

    Preserving a donor's block re-derives every other geography from this
    ladder. A nonzero count means the donor was located against a ladder that
    disagrees with this one on that column; it is recorded, not hidden. A
    stored value that is missing or blank is filled, not changed, and is not
    counted.
    """

    changes: dict[str, int] = {}
    if not preserved.any():
        return changes
    for column in columns:
        if column not in household.columns:
            continue
        want = derived[column][preserved]
        stored = pd.Series(household[column].to_numpy()[preserved], dtype=object)
        text = stored.where(stored.notna(), "").astype(str).str.strip()
        present = (text != "").to_numpy()
        if want.dtype.kind in "iu":
            got = pd.to_numeric(stored, errors="coerce").to_numpy(dtype=np.float64)
            differs = got != want.astype(np.float64)
        else:
            differs = text.to_numpy() != want.astype(str)
        count = int((differs & present).sum())
        if count:
            changes[column] = count
    return changes


def _prepared_source_view(
    source: pd.DataFrame,
    *,
    entity: str,
    spine: str,
    id_offsets: dict[str, int],
    populate_support_metadata: bool,
) -> pd.DataFrame:
    """Return a shallow source view with only new/replaced columns allocated."""

    column = spine_column(entity)
    table = source.copy(deep=False)
    # Always replace a compatible existing tag: nullable StringDtype columns
    # can pass validation with pd.NA because Series.all() skips missing values.
    # Every pooled record must receive a concrete spine value.
    table[column] = spine
    if populate_support_metadata:
        source_id, channel, clone_index = _support_metadata_columns(entity)
        table[source_id] = source[US_SCHEMA.entity_id_column(entity)].to_numpy()
        table[channel] = ACS_2024_1YR_SPINE
        table[clone_index] = 0

    if entity == US_SCHEMA.person_entity:
        person_offset = id_offsets.get(entity)
        if person_offset is not None:
            id_column = US_SCHEMA.person_id_column
            table[id_column] = source[id_column].to_numpy() + person_offset
            shift_person_references(table, person_offset)
        for group in US_SCHEMA.group_entities:
            offset = id_offsets.get(group)
            if offset is not None:
                membership = US_SCHEMA.membership_column(group)
                table[membership] = source[membership].to_numpy() + offset
    else:
        offset = id_offsets.get(entity)
        if offset is not None:
            id_column = US_SCHEMA.id_column(entity)
            table[id_column] = source[id_column].to_numpy() + offset
    return table


def _validate_spine_metadata(
    tables: dict[str, pd.DataFrame],
    *,
    spine: str,
) -> None:
    for entity, table in tables.items():
        column = spine_column(entity)
        if column in table and not table[column].eq(spine).all():
            raise ValueError(
                f"{entity!r} already carries conflicting spine metadata in {column!r}."
            )


def _aligned_column_orders(
    base: Frame,
    acs: Frame,
    *,
    add_acs_support_metadata: bool,
    dropped_base_person_columns: tuple[str, ...] = (),
) -> dict[str, list[str]]:
    orders: dict[str, list[str]] = {}
    for entity in US_SCHEMA.entities:
        base_columns = list(base.table(entity).columns)
        if entity == US_SCHEMA.person_entity and dropped_base_person_columns:
            base_columns = [
                column
                for column in base_columns
                if column not in dropped_base_person_columns
            ]
        acs_columns = list(acs.table(entity).columns)
        tag = spine_column(entity)
        if tag not in base_columns:
            base_columns.append(tag)
        if tag not in acs_columns:
            acs_columns.append(tag)
        if add_acs_support_metadata:
            for column in _support_metadata_columns(entity):
                if column not in acs_columns:
                    acs_columns.append(column)
        orders[entity] = [
            *base_columns,
            *(column for column in acs_columns if column not in base_columns),
        ]
    return orders


def _has_complete_support_metadata(
    tables: dict[str, pd.DataFrame],
    *,
    label: str,
) -> bool:
    presence: list[bool] = []
    incomplete: list[str] = []
    for entity, table in tables.items():
        expected = _support_metadata_columns(entity)
        present = [column for column in expected if column in table]
        presence.append(bool(present))
        if present and len(present) != len(expected):
            incomplete.append(entity)
    if incomplete or (any(presence) and not all(presence)):
        affected = incomplete or [
            entity
            for entity, present in zip(tables, presence, strict=True)
            if not present
        ]
        raise ValueError(
            f"{label} support metadata must be complete on every entity; "
            f"incomplete entity table(s): {affected}."
        )
    return all(presence)


def _support_metadata_columns(entity: str) -> tuple[str, str, str]:
    return (
        support_source_id_column(entity),
        support_channel_column(entity),
        support_clone_index_column(entity),
    )


def _validate_acs_support_metadata(tables: dict[str, pd.DataFrame]) -> None:
    conflicts: list[str] = []
    for entity, table in tables.items():
        source_id, channel, clone_index = _support_metadata_columns(entity)
        own_ids = table[US_SCHEMA.entity_id_column(entity)].reset_index(drop=True)
        source_ids = table[source_id].reset_index(drop=True)
        source_ids_match = np.array_equal(source_ids.to_numpy(), own_ids.to_numpy())
        channels_match = table[channel].eq(ACS_2024_1YR_SPINE).all()
        clone_indexes_match = table[clone_index].eq(0).all()
        if not (source_ids_match and channels_match and clone_indexes_match):
            conflicts.append(entity)
    if conflicts:
        raise ValueError(
            "ACS support metadata conflicts with native ACS IDs/channel; "
            f"entity table(s): {conflicts}."
        )


def _id_remap_offsets(
    base_tables: dict[str, pd.DataFrame],
    acs_tables: dict[str, pd.DataFrame],
) -> dict[str, int]:
    offsets: dict[str, int] = {}
    for entity in US_SCHEMA.entities:
        id_column = US_SCHEMA.entity_id_column(entity)
        mine = base_tables[entity][id_column].to_numpy()
        theirs = acs_tables[entity][id_column].to_numpy()
        if not _arrays_overlap(mine, theirs):
            continue
        if not (
            np.issubdtype(mine.dtype, np.integer)
            and np.issubdtype(theirs.dtype, np.integer)
        ):
            raise ValueError(
                f"Cannot concat: id spaces for entity {entity!r} overlap and "
                f"are not integer-typed ({mine.dtype} vs {theirs.dtype}); "
                "remap ids to disjoint spaces before concatenating."
            )
        offsets[entity] = int(mine.max()) + 1 - int(theirs.min())
    return offsets


def _arrays_overlap(left: np.ndarray, right: np.ndarray) -> bool:
    """Return exact ID overlap while bounding temporary arrays to one chunk."""

    if left.size == 0 or right.size == 0:
        return False
    if left.max() < right.min() or right.max() < left.min():
        return False

    left_sorted = pd.Index(left).is_monotonic_increasing
    right_sorted = pd.Index(right).is_monotonic_increasing
    if left_sorted and right_sorted:
        probes, target = (left, right) if left.size <= right.size else (right, left)
    elif left_sorted:
        probes, target = right, left
    elif right_sorted:
        probes, target = left, right
    elif left.size <= right.size:
        probes, target = right, np.sort(left)
    else:
        probes, target = left, np.sort(right)

    for start in range(0, probes.size, _ID_OVERLAP_CHUNK_ROWS):
        chunk = probes[start : start + _ID_OVERLAP_CHUNK_ROWS]
        positions = np.searchsorted(target, chunk)
        in_bounds = positions < target.size
        if (
            in_bounds.any()
            and np.equal(
                target[positions[in_bounds]],
                chunk[in_bounds],
            ).any()
        ):
            return True
    return False


def _validate_concat_strata(base: Frame, id_offsets: dict[str, int]) -> None:
    if ACS_2024_1YR_SPINE not in set(base.strata.unique()) or not id_offsets:
        return
    raise ValueError(
        "Cannot concat: bundles share strata "
        f"{[ACS_2024_1YR_SPINE]} and overlapping id spaces for entities "
        f"{list(id_offsets)}; concatenated strata must differ or id spaces "
        "must be disjoint."
    )


def _pooled_household_weights(
    base: Frame,
    acs: Frame,
    *,
    base_target: float,
    acs_target: float,
    original_mass: float,
) -> tuple[Weights, tuple[MassChangeRecord, ...]]:
    base_existing = base.weights_for("household")
    acs_existing = acs.weights_for("household")
    base_factor = base_target / base_existing.total
    acs_factor = acs_target / acs_existing.total
    base_values = base_existing.values * base_factor
    acs_values = acs_existing.values * acs_factor
    # Rescaling and mixing distinct source frames creates importance weights.
    # A calibrated donor does not make the new, explicitly uncalibrated union
    # calibrated; the downstream solve owns that transition.
    pooled = Weights(
        np.concatenate([base_values, acs_values]),
        WeightKind.IMPORTANCE,
    )
    mass_log = (
        *base.mass_log,
        MassChangeRecord(
            entity="household",
            old_total=base_existing.total,
            new_total=float(base_values.sum()),
            declared_factor=base_factor,
            reason="allocated ASEC-by-PUF mass for the optional ACS multispine pool",
        ),
        *acs.mass_log,
        MassChangeRecord(
            entity="household",
            old_total=acs_existing.total,
            new_total=float(acs_values.sum()),
            declared_factor=acs_factor,
            reason="allocated ACS mass for the optional ACS multispine pool",
        ),
    )
    if not np.isclose(pooled.total, original_mass, rtol=1e-9, atol=0.0):
        raise RuntimeError("Optional ACS weight allocation changed household mass.")
    return pooled, mass_log


def _with_exact_total(weights: Weights, target: float) -> Weights:
    if weights.total == target:
        return weights
    values = _values_nearest_total(weights.values, target)
    return Weights(values, weights.kind)


def _values_nearest_total(values: np.ndarray, target: float) -> np.ndarray:
    result = np.array(values, dtype=np.float64, copy=True)
    correction_index = int(np.argmax(result))
    result[correction_index] += target - float(result.sum())
    return result


def _estimate_peak_bytes(
    base: Frame,
    acs: Frame,
    *,
    base_tables: dict[str, pd.DataFrame],
    acs_tables: dict[str, pd.DataFrame],
    column_orders: dict[str, list[str]],
    populate_acs_support_metadata: bool,
    geography_household_tables: int,
) -> int:
    """The inputs, the pooled tables once, ``geography_household_tables``
    more household tables (:func:`_geography_household_tables`), and the
    fixed allowance."""

    input_bytes = _frame_storage_bytes(base) + _frame_storage_bytes(acs)
    output_table_bytes: dict[str, int] = {}
    for entity in US_SCHEMA.entities:
        output_table_bytes[entity] = _estimated_aligned_table_bytes(
            base_tables[entity],
            acs_tables[entity],
            entity=entity,
            columns=column_orders[entity],
            populate_acs_support_metadata=populate_acs_support_metadata,
        )

    output_bytes = sum(output_table_bytes.values())
    output_bytes += _estimated_strata_bytes(base, acs)
    output_bytes += 8 * (base.n("household") + acs.n("household"))
    geography_bytes = geography_household_tables * output_table_bytes["household"]
    return int(
        input_bytes
        + output_bytes
        + geography_bytes
        + _PEAK_ESTIMATE_FIXED_OVERHEAD_BYTES
    )


def _geography_household_tables(
    location_rule: str, *, puma_ladder: UsPumaLadder | None
) -> int:
    """How many household tables assigning geography holds beside the pooled
    tables.

    The PUMA ladder (:func:`assign_us_puma_ladder`) deep-copies the pooled
    household table, whose columns sit in one block each, and pandas then
    merges the copy's blocks into one block per type, so the copy and the
    merged table are held together for a moment: two tables. The ladder
    also builds an anchor column and per-row strings, which can take
    another half table or more; the fixed allowance and the ACS input,
    whose tables the pool has freed by then but the estimate still counts,
    cover them. The block location rule selects the donor rows of every
    household column, about one table. A pool without geography holds none.
    """

    if location_rule == US_LOCATION_RULE_BLOCK_V1:
        return 1
    if puma_ladder is not None:
        return 2
    return 0


def _frame_storage_bytes(frame: Frame) -> int:
    tables = sum(
        int(frame.table(entity).memory_usage(index=True, deep=True).sum())
        for entity in frame.entities
    )
    weights = sum(
        frame.weights_for(entity).values.nbytes for entity in frame.weighted_entities
    )
    strata = int(frame.strata.memory_usage(index=True, deep=True))
    return tables + weights + strata


def _estimated_aligned_table_bytes(
    base: pd.DataFrame,
    acs: pd.DataFrame,
    *,
    entity: str,
    columns: list[str],
    populate_acs_support_metadata: bool,
) -> int:
    n_base = len(base)
    n_acs = len(acs)
    tag = spine_column(entity)
    support_columns = _support_metadata_columns(entity)
    total = 8 * (n_base + n_acs)  # Conservative materialized-index allowance.
    for column in columns:
        if column == tag:
            base_series = _constant_object_series(ASEC_PUF_SPINE)
            acs_series = _constant_object_series(ACS_2024_1YR_SPINE)
        else:
            base_series = base[column] if column in base else None
            acs_series = acs[column] if column in acs else None
            if (
                acs_series is None
                and populate_acs_support_metadata
                and column in support_columns
            ):
                source_id, channel, clone_index = support_columns
                if column == source_id:
                    acs_series = acs[US_SCHEMA.entity_id_column(entity)]
                elif column == channel:
                    acs_series = _constant_object_series(ACS_2024_1YR_SPINE)
                elif column == clone_index:
                    acs_series = pd.Series([0], dtype=np.int64)
        base_width = _column_width(base_series) if base_series is not None else None
        acs_width = _column_width(acs_series) if acs_series is not None else None
        present_widths = [
            width for width in (base_width, acs_width) if width is not None
        ]
        width = max(
            *present_widths,
            _concat_sample_width(base_series, acs_series),
            8,
        )
        total += width * (n_base + n_acs)
    return int(total)


def _column_width(series: pd.Series) -> int:
    if len(series) == 0:
        return max(8, int(getattr(series.dtype, "itemsize", 8)))
    return max(
        1,
        int(np.ceil(series.memory_usage(index=False, deep=True) / len(series))),
    )


def _constant_object_series(value: str) -> pd.Series:
    return pd.Series([value], dtype=object)


def _concat_sample_width(
    base: pd.Series | None,
    acs: pd.Series | None,
) -> int:
    """Estimate pandas' promoted storage width from one value per source."""

    parts = [
        series.iloc[:1] if series is not None else pd.Series([np.nan])
        for series in (base, acs)
    ]
    combined = pd.concat(parts, ignore_index=True)
    if isinstance(combined.dtype, pd.CategoricalDtype):
        # The sample retains the entire category dictionary. Full-column
        # widths above already amortize that fixed dictionary correctly.
        return 1
    return int(np.ceil(combined.memory_usage(index=False, deep=True) / len(combined)))


def _estimated_strata_bytes(base: Frame, acs: Frame) -> int:
    base_width = _column_width(base.strata)
    acs_width = _column_width(_constant_object_series(ACS_2024_1YR_SPINE))
    return max(base_width, acs_width) * (base.n("person") + acs.n("person"))


def _format_bytes(value: int) -> str:
    return f"{value / 1024**3:.2f} GiB"

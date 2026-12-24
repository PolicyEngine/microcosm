"""Dataset-level UK row-wise geography assignment.

This module ties the row-wise household geography primitives to the
PolicyEngine-UK single-year table contract. It deliberately works with explicit
frames or H5 files and does not import an incumbent data package.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult

# Moved to geographic_clones (microcosm#931): the spine stages that count by
# lineage read the clone index columns' names through household_lineage and
# hash that small module, not this one, and the full build's export kernels
# hash it beside this one. Kept importable from here for this module's other
# callers. The households' source columns, which the clone-first spine's
# geographic_expand writes, are named there too.
from microcosm.build.uk_runtime.geographic_clones import (
    ARTIFACT_CLONE_INDEX_COLUMN,
    UK_GEOGRAPHIC_SOURCE_COLUMNS,
    ladder_clone_index_column,
)
from microcosm.build.uk_runtime.geography_ladder import (
    UK_GEOGRAPHY_LADDER_COLUMNS,
    UkOaLadder,
    assign_uk_geography_ladder,
    uk_geography_ladder_gate,
)
from microcosm.build.uk_runtime.local_authority_input import (
    verify_local_authority_engine_domain,
)
from microcosm.build.uk_runtime.national_frame import (
    _mass_log_from_stored,
    _read_isa_income_contract,
    _read_savings_income_projection,
    _read_weight_metadata,
    _weight_kind_from_stored,
    _write_uk_single_year_tables,
    uk_household_weight_kind,
    uk_isa_income_contract,
    uk_national_frame,
    uk_savings_income_projection,
    uk_time_period,
)
from microcosm.build.uk_runtime.rowwise_geography import (
    ROWWISE_GEOGRAPHY_COLUMNS,
    RowwiseGeographyAssignment,
    _source_household_keys,
    assign_household_geography,
    clone_entity_frame,
    id_multiplier_for_values,
)
from microcosm.frame import (
    Frame,
    MassChangeRecord,
    WeightKind,
    copy_for_pandas_writes,
    engine_tables,
    fragmentation_warnings_silenced,
)

#: Declared bound for the clone operator's exact mass conservation: dividing
#: each household weight by ``n_clones`` and duplicating rows changes the
#: total only by float summation error, so anything beyond this relative
#: tolerance is a defect, never an acceptable drift.
MASS_CONSERVATION_RELATIVE_TOLERANCE = 1e-9

#: Pool-grain lineage layer derived by ``apply_uk_source_lineage_modulus``.
#: Distinct from the immediate-layer ``source_household_id`` the national
#: staging H5 already carries.
POOL_SOURCE_LINEAGE_COLUMN = "pool_source_household_id"

#: Explicit lineage carried by accepted UK spine inputs. These columns are
#: authoritative for the spine id scheme and make the pool-only modulus rule
#: inapplicable.
UK_SPINE_LINEAGE_COLUMNS = (
    "household_support_channel",
    "household_support_clone_index",
    "household_is_spi_synthetic",
    "household_is_spi_income_band_donor",
    "household_is_capital_gains_clone",
    "household_is_cgt_support_copy",
    "cgt_support_copy_index",
    "household_is_cgt_residential_clone",
    "cgt_residential_clone_index",
)

PERSON_ID_COLUMNS = (
    "person_id",
    "person_household_id",
    "person_benunit_id",
)
BENUNIT_ID_COLUMNS = ("benunit_id",)
HOUSEHOLD_ID_COLUMNS = ("household_id",)
UK_SINGLE_YEAR_TABLES = ("person", "benunit", "household", "time_period")

_INT64_MAX = int(np.iinfo(np.int64).max)


def refuse_rowwise_clone_id_overflow(
    *,
    n_clones: int,
    id_multiplier: int,
    ids: tuple[object, ...],
) -> None:
    """Refuse row-wise clones whose ids int64 cannot hold, in one clear message.

    The row-wise lane's clone ``c`` offsets every id by ``c`` times a
    multiplier above the spine's largest id. Since microcosm#931 the spine
    mints its copies' ids in fixed fields of the copy-id table, the CGT
    incidence twins at 10**17 and the residential arms at multiples of
    10**18, so a spine carrying arms, as a production national spine does,
    leaves no int64 room for a second clone. This refuses wherever the
    offset would overflow int64; one clone, and any spine whose ids leave
    room (one without copy rows, say), expand as before, as long as the
    spine carries no geographic clone index. A dataset of more than one clone
    of such a spine is the dense graph's, on the geography-first spine,
    which mints the geographic clones at its start; the lane's expansion
    refuses a spine carrying geographic_expand's clone index, at any clone
    count, before it reaches this check. The message names no id.
    """

    if type(n_clones) is not int or n_clones <= 1:
        return
    largest = 0
    for values in ids:
        array = np.asarray(values)
        if array.size:
            largest = max(largest, int(np.abs(array.astype(np.int64)).max()))
    if (n_clones - 1) * int(id_multiplier) + largest > _INT64_MAX:
        raise ValueError(
            f"Row-wise geographic clones of this spine at n_clones={n_clones} "
            "would overflow int64: since microcosm#931 the spine mints its copy "
            "ids in the copy-id table's fixed fields, with residential arms at "
            "multiples of 10**18, and every row-wise clone is offset above the "
            "spine's largest id. A dataset of more than one clone of such a "
            "spine is built by the dense graph on the geography-first, "
            "clone-first spine of microcosm#931, which mints the geographic "
            "clones at its start; n_clones=1 still expands a spine that "
            "carries no geographic clone index."
        )


def _refuse_preassigned_geography(
    table: pd.DataFrame,
    *,
    label: str,
) -> None:
    preassigned_columns = [
        column
        for column in (
            *UK_GEOGRAPHY_LADDER_COLUMNS,
            "la_code_oa",
            "constituency_code_oa",
            "region_code_oa",
        )
        if column in table.columns
    ]
    if preassigned_columns:
        raise ValueError(
            f"{label} carries pre-assigned geography column(s) "
            f"{preassigned_columns!r}; pre-assigned geography cannot be "
            "silently overwritten and stale *_oa columns cannot ride through."
        )


@dataclass(frozen=True)
class UKRowwiseDatasetResult:
    """Cloned UK single-year tables and row-wise geography metadata.

    ``household_weight_kind`` and ``mass_log`` carry the national seam's
    weight provenance through the clone. Dataset-object entry points require
    in-memory inputs to declare ``household_weight_kind``; only an attr-less H5
    defaults to ``WeightKind.DESIGN``. The clone always appends one
    mass-conserving record documenting the ``n_clones`` split.
    """

    person: pd.DataFrame
    benunit: pd.DataFrame
    household: pd.DataFrame
    assignment: RowwiseGeographyAssignment
    time_period: str
    output_path: Path | None = None
    household_weight_kind: WeightKind = WeightKind.DESIGN
    mass_log: tuple[MassChangeRecord, ...] = ()
    #: The source's ISA income contract; ``None`` is the producer's.
    isa_income_contract: Mapping[str, object] | None = None
    #: The source's savings income projection rule; ``None`` is the producer's.
    savings_income_projection: str | None = None

    @property
    def id_multiplier(self) -> int:
        return self.assignment.id_multiplier

    @property
    def n_clones(self) -> int:
        return self.assignment.n_clones


def clone_uk_dataset_tables_with_rowwise_geography(
    *,
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    crosswalk: pd.DataFrame,
    n_clones: int = 1,
    seed: int = 42,
    time_period: int | str | None = None,
    source_year: int | None = None,
    id_multiplier: int | None = None,
    household_id_column: str = "household_id",
    household_weight_column: str = "household_weight",
    country_column: str | None = None,
    region_column: str = "region",
    clone_index_column: str | None = "clone_index",
    require_all_countries: bool = True,
    require_constituency: bool = True,
    constrain_to_region: bool = True,
    allow_zero_population_distribution: bool = False,
    avoid_constituency_collisions: bool = True,
    household_weight_kind: WeightKind = WeightKind.DESIGN,
    mass_log: tuple[MassChangeRecord, ...] = (),
    source_lineage_modulus: int | None = None,
    isa_income_contract: Mapping[str, object] | None = None,
    savings_income_projection: str | None = None,
) -> UKRowwiseDatasetResult:
    """Clone UK person/benunit/household tables and assign row-wise geography."""

    _validate_weight_metadata(household_weight_kind, mass_log)
    # Every step below reads these tables or copies them itself, so they are
    # not copied here.
    person_frame = person
    benunit_frame = benunit
    household_frame = household
    _validate_input_tables(
        person_frame,
        benunit_frame,
        household_frame,
        household_id_column=household_id_column,
        household_weight_column=household_weight_column,
    )
    if source_lineage_modulus is not None:
        household_frame = apply_uk_source_lineage_modulus(
            household_frame,
            modulus=source_lineage_modulus,
            household_id_column=household_id_column,
        )
    input_total = float(
        np.asarray(
            pd.to_numeric(household_frame[household_weight_column], errors="raise"),
            dtype=np.float64,
        ).sum()
    )
    if not np.isfinite(input_total):
        raise ValueError("household weight total must be finite before cloning.")
    if input_total <= 0.0:
        raise ValueError(
            "household weights must carry positive total mass before cloning; "
            "an all-zero pool would clone to a dataset the national loader "
            "rejects."
        )
    _assert_mass_log_current(mass_log, input_total)

    if id_multiplier is None:
        id_multiplier = id_multiplier_for_values(
            household_frame[household_id_column],
            person_frame["person_id"],
            person_frame["person_household_id"],
            person_frame["person_benunit_id"],
            benunit_frame["benunit_id"],
        )
    refuse_rowwise_clone_id_overflow(
        n_clones=n_clones,
        id_multiplier=id_multiplier,
        ids=(
            household_frame[household_id_column],
            *(person_frame[column] for column in PERSON_ID_COLUMNS),
            benunit_frame["benunit_id"],
        ),
    )
    assignment = assign_household_geography(
        household_frame,
        crosswalk,
        n_clones=n_clones,
        seed=seed,
        id_multiplier=id_multiplier,
        household_id_column=household_id_column,
        weight_column=household_weight_column,
        country_column=country_column,
        region_column=region_column,
        source_year=source_year,
        require_all_countries=require_all_countries,
        require_constituency=require_constituency,
        constrain_to_region=constrain_to_region,
        allow_zero_population_distribution=allow_zero_population_distribution,
        avoid_constituency_collisions=avoid_constituency_collisions,
    )

    cloned_person = clone_entity_frame(
        person_frame,
        id_columns=PERSON_ID_COLUMNS,
        n_clones=n_clones,
        id_multiplier=assignment.id_multiplier,
        clone_index_column=clone_index_column,
    )
    cloned_benunit = clone_entity_frame(
        benunit_frame,
        id_columns=BENUNIT_ID_COLUMNS,
        n_clones=n_clones,
        id_multiplier=assignment.id_multiplier,
        clone_index_column=clone_index_column,
    )
    output_total = float(
        np.asarray(
            assignment.household["household_weight"],
            dtype=np.float64,
        ).sum()
    )
    _assert_household_mass_conserved(input_total, output_total)
    clone_record = MassChangeRecord(
        entity="household",
        old_total=input_total,
        new_total=output_total,
        declared_factor=1.0,
        reason=(
            f"Rowwise geography clone at n_clones={n_clones} divides each "
            f"household weight by {n_clones}; total household mass is "
            "conserved."
        ),
    )
    result = UKRowwiseDatasetResult(
        person=cloned_person.reset_index(drop=True),
        benunit=cloned_benunit.reset_index(drop=True),
        household=assignment.household.reset_index(drop=True),
        assignment=assignment,
        time_period=_normalise_time_period(time_period, source_year=source_year),
        household_weight_kind=household_weight_kind,
        mass_log=(*mass_log, clone_record),
        isa_income_contract=isa_income_contract,
        savings_income_projection=savings_income_projection,
    )
    validate_uk_rowwise_dataset_tables(result.person, result.benunit, result.household)
    return result


@dataclass(frozen=True)
class UKLadderRowwiseDatasetResult:
    """Cloned UK ladder frame with the passed release gate.

    The ladder route is the release path (#495 increment 6a): geography comes
    from :func:`assign_uk_geography_ladder` under the artifact's vintage
    discipline, and the release-blocking :func:`uk_geography_ladder_gate`
    must pass before a result exists. The clone travels as a microcosm
    ``Frame`` (#612 increment 2): typed household weights carry the #501
    weight-kind fence chain, the mass log and ``time_period`` live on the
    frame, and clone indices are per-entity ``{entity}_clone_index`` columns
    so Frame's global column-uniqueness holds. The written artifact keeps
    the legacy single ``clone_index`` name per table — the writer renames at
    the export boundary, so the published schema is unchanged. Declared
    design delta vs the crosswalk route: no cross-clone constituency
    collision avoidance — duplicate (source, constituency) pairs are a
    reported diagnostic.
    """

    frame: Frame
    gate: GateResult
    n_clones: int
    id_multiplier: int
    output_path: Path | None = None


@dataclass(frozen=True)
class UKGeographicPool:
    """Linked geographic copies before any location draw.

    ``n_clones`` is the total copies K, independent of output household size.
    Source IDs, replicate IDs and the original SPI/CGT ancestry stay distinct.
    """

    frame: Frame
    n_clones: int
    id_multiplier: int


def expand_uk_geographic_pool(
    *,
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    n_clones: int = 1,
    time_period: int | str | None = None,
    source_year: int | None = None,
    id_multiplier: int | None = None,
    household_weight_kind: WeightKind = WeightKind.DESIGN,
    mass_log: tuple[MassChangeRecord, ...] = (),
    source_lineage_modulus: int | None = None,
    isa_income_contract: Mapping[str, object] | None = None,
    savings_income_projection: str | None = None,
) -> UKGeographicPool:
    """Prepare lineage and expand linked entities using shared clone operations.

    The existing clone-major row order, ID multiplier and weight split are
    preserved. This operation consumes no randomness.
    """

    _validate_weight_metadata(household_weight_kind, mass_log)
    # Dropped columns and the source lineage are written through pandas, so
    # each table shares the columns it keeps with the caller's.
    person_frame = copy_for_pandas_writes(person)
    benunit_frame = copy_for_pandas_writes(benunit)
    household_frame = copy_for_pandas_writes(household)
    _validate_input_tables(
        person_frame,
        benunit_frame,
        household_frame,
        household_id_column="household_id",
        household_weight_column="household_weight",
    )
    _refuse_preassigned_geography(household_frame, label="household")
    # The artifact's clone_index names the rowwise clone dimension. A
    # candidate-tier clone_index inherited from the staging input (SPI/pool
    # lineage) is replaced, exactly as the pre-Frame clone overwrote the
    # column in place — dropped here so the per-entity in-memory names
    # cannot collide with it at the writer's rename. The reserved
    # {entity}_clone_index names fail closed rather than being silently
    # overwritten: their one other producer is the clone-first spine's
    # geographic_expand (microcosm#931), whose spine carries its geographic
    # clones already; the dense graph builds on such a spine as it stands, and
    # this expansion, which clones a spine itself, refuses it.
    tables = {
        "person": person_frame,
        "benunit": benunit_frame,
        "household": household_frame,
    }
    for entity, table in tables.items():
        reserved = ladder_clone_index_column(entity)
        if reserved in table.columns:
            raise ValueError(
                f"input {entity} table already carries the reserved in-memory "
                f"clone column {reserved!r}; the ladder clone owns that name. A "
                "clone-first spine, whose geographic_expand stage writes it, "
                "carries its geographic clones already: the dense graph builds "
                "on a geography-first spine as it stands (microcosm#931), and "
                "this clone refuses one at any n_clones."
            )
        if ARTIFACT_CLONE_INDEX_COLUMN in table.columns:
            table.drop(columns=[ARTIFACT_CLONE_INDEX_COLUMN], inplace=True)
    if source_lineage_modulus is not None:
        household_frame = apply_uk_source_lineage_modulus(
            household_frame,
            modulus=source_lineage_modulus,
        )
    with fragmentation_warnings_silenced():
        household_frame = _attach_source_lineage(
            household_frame, source_year=source_year
        )
    weight_values = np.asarray(
        pd.to_numeric(household_frame["household_weight"], errors="raise"),
        dtype=np.float64,
    )
    if not np.isfinite(weight_values).all() or (weight_values < 0).any():
        raise ValueError(
            "household weights must be finite and non-negative before "
            "cloning; a negative component cannot hide behind a positive "
            "aggregate."
        )
    input_total = float(weight_values.sum())
    if input_total <= 0.0:
        raise ValueError(
            "household weights must carry positive total mass before cloning."
        )
    _assert_mass_log_current(mass_log, input_total)

    if id_multiplier is None:
        id_multiplier = id_multiplier_for_values(
            household_frame["household_id"],
            person_frame["person_id"],
            person_frame["person_household_id"],
            person_frame["person_benunit_id"],
            benunit_frame["benunit_id"],
        )
    refuse_rowwise_clone_id_overflow(
        n_clones=n_clones,
        id_multiplier=id_multiplier,
        ids=(
            household_frame["household_id"],
            *(person_frame[column] for column in PERSON_ID_COLUMNS),
            benunit_frame["benunit_id"],
        ),
    )
    cloned_household = clone_entity_frame(
        household_frame,
        id_columns=HOUSEHOLD_ID_COLUMNS,
        n_clones=n_clones,
        id_multiplier=id_multiplier,
        clone_index_column=ladder_clone_index_column("household"),
    ).reset_index(drop=True)
    cloned_household["household_weight"] = (
        np.asarray(cloned_household["household_weight"], dtype=np.float64) / n_clones
    )
    cloned_person = clone_entity_frame(
        person_frame,
        id_columns=PERSON_ID_COLUMNS,
        n_clones=n_clones,
        id_multiplier=id_multiplier,
        clone_index_column=ladder_clone_index_column("person"),
    ).reset_index(drop=True)
    cloned_benunit = clone_entity_frame(
        benunit_frame,
        id_columns=BENUNIT_ID_COLUMNS,
        n_clones=n_clones,
        id_multiplier=id_multiplier,
        clone_index_column=ladder_clone_index_column("benunit"),
    ).reset_index(drop=True)

    _assert_clone_link_alignment(cloned_person, cloned_household)

    output_total = float(
        np.asarray(cloned_household["household_weight"], dtype=np.float64).sum()
    )
    _assert_household_mass_conserved(input_total, output_total)
    clone_record = MassChangeRecord(
        entity="household",
        old_total=input_total,
        new_total=output_total,
        declared_factor=1.0,
        reason=(
            f"Rowwise ladder clone at n_clones={n_clones} divides each "
            f"household weight by {n_clones}; total household mass is "
            "conserved."
        ),
    )

    return UKGeographicPool(
        frame=uk_national_frame(
            person=cloned_person,
            benunit=cloned_benunit,
            household=cloned_household,
            time_period=_normalise_time_period(time_period, source_year=source_year),
            weight_kind=household_weight_kind,
            mass_log=(*mass_log, clone_record),
            isa_income_contract=isa_income_contract,
            savings_income_projection=savings_income_projection,
        ),
        n_clones=n_clones,
        id_multiplier=id_multiplier,
    )


def assign_uk_geographic_pool(
    pool: UKGeographicPool,
    ladder: UkOaLadder,
    *,
    seed: int = 42,
    expected_constituency_vintage: str | None = None,
    region_column: str = "region",
) -> Frame:
    """Draw and derive current ladder geography, retaining legacy RNG order."""

    frame = pool.frame
    assigned = assign_uk_geography_ladder(
        frame.table("household"),
        ladder,
        seed=seed,
        expected_constituency_vintage=expected_constituency_vintage,
        region_column=region_column,
    ).reset_index(drop=True)
    return uk_national_frame(
        person=frame.table("person"),
        benunit=frame.table("benunit"),
        household=assigned,
        time_period=uk_time_period(frame),
        weight_kind=frame.weights_for("household").kind,
        household_weights=frame.weights_for("household").values,
        mass_log=frame.mass_log,
        isa_income_contract=uk_isa_income_contract(frame),
        savings_income_projection=uk_savings_income_projection(frame),
    )


def validate_uk_geographic_pool(
    frame: Frame,
    *,
    region_column: str = "region",
) -> GateResult:
    """Check assigned geography and entity links before contributions compile."""

    household = frame.table("household")
    gate = uk_geography_ladder_gate(
        household,
        frame.weights_for("household").values,
        region_column=region_column,
    )
    if not gate.passed:
        raise ValueError(
            "UK geography ladder gate failed on the cloned assignment: "
            + "; ".join(gate.failures)
        )
    # Fail closed against the installed engine: every assigned local_authority
    # member name must exist in this pin's LocalAuthority enum. Only the
    # assigned keys are checked here, so a toy ladder stays evaluable and an
    # engine-free unit lane is not asked to import the engine; the whole
    # roster is asserted by test_uk_local_authority_input.py (microcosm#953).
    if importlib.util.find_spec("policyengine_uk") is not None:
        verify_local_authority_engine_domain(household["local_authority"].unique())
    validate_uk_ladder_rowwise_dataset_tables(
        frame.table("person"), frame.table("benunit"), household
    )
    return gate


def clone_uk_dataset_tables_with_ladder_geography(
    *,
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    ladder: UkOaLadder,
    n_clones: int = 1,
    seed: int = 42,
    time_period: int | str | None = None,
    source_year: int | None = None,
    id_multiplier: int | None = None,
    expected_constituency_vintage: str | None = None,
    region_column: str = "region",
    household_weight_kind: WeightKind = WeightKind.DESIGN,
    mass_log: tuple[MassChangeRecord, ...] = (),
    source_lineage_modulus: int | None = None,
    isa_income_contract: Mapping[str, object] | None = None,
    savings_income_projection: str | None = None,
) -> UKLadderRowwiseDatasetResult:
    """Clone UK tables and assign geography through the OA ladder.

    The result carries a validated UK national frame; clone indices land on
    the canonical per-entity :func:`ladder_clone_index_column` names.
    """

    pool = expand_uk_geographic_pool(
        person=person,
        benunit=benunit,
        household=household,
        n_clones=n_clones,
        time_period=time_period,
        source_year=source_year,
        id_multiplier=id_multiplier,
        household_weight_kind=household_weight_kind,
        mass_log=mass_log,
        source_lineage_modulus=source_lineage_modulus,
        isa_income_contract=isa_income_contract,
        savings_income_projection=savings_income_projection,
    )
    frame = assign_uk_geographic_pool(
        pool,
        ladder,
        seed=seed,
        expected_constituency_vintage=expected_constituency_vintage,
        region_column=region_column,
    )
    gate = validate_uk_geographic_pool(frame, region_column=region_column)
    return UKLadderRowwiseDatasetResult(
        frame=frame,
        gate=gate,
        n_clones=n_clones,
        id_multiplier=pool.id_multiplier,
    )


def clone_uk_dataset_with_ladder_geography(
    dataset: Frame | str | Path,
    ladder: UkOaLadder,
    *,
    output_path: str | Path | None = None,
    n_clones: int = 1,
    seed: int = 42,
    source_year: int | None = None,
    id_multiplier: int | None = None,
    expected_constituency_vintage: str | None = None,
    region_column: str = "region",
    source_lineage_modulus: int | None = None,
) -> UKLadderRowwiseDatasetResult:
    """Clone a UK national frame or H5 with OA-ladder geography.

    The weight kind and mass log are carried from the input: a frame
    supplies them through its typed weights and mass log (nothing can be
    absent or silently defaulted); only an attr-less H5 defaults to the
    national loader's ``WeightKind.DESIGN`` semantics. Unknown stored kinds
    fail closed. The duck-typed in-memory carrier retired with the #612
    Frame migration — an in-memory input must be a microcosm ``Frame``.
    """

    if not isinstance(dataset, Frame | str | Path):
        raise TypeError(
            "ladder clone requires a microcosm Frame or a UK single-year H5 "
            f"path, got {type(dataset).__name__}; the duck-typed in-memory "
            "carrier retired with the #612 Frame migration."
        )
    tables = _dataset_tables(dataset, source_year=source_year)
    result = clone_uk_dataset_tables_with_ladder_geography(
        person=tables["person"],
        benunit=tables["benunit"],
        household=tables["household"],
        ladder=ladder,
        n_clones=n_clones,
        seed=seed,
        time_period=tables["time_period"],
        source_year=source_year,
        id_multiplier=id_multiplier,
        expected_constituency_vintage=expected_constituency_vintage,
        region_column=region_column,
        household_weight_kind=tables["household_weight_kind"],
        mass_log=tables["mass_log"],
        source_lineage_modulus=source_lineage_modulus,
        isa_income_contract=tables["isa_income_contract"],
        savings_income_projection=tables["savings_income_projection"],
    )
    if output_path is None:
        return result
    path = write_uk_rowwise_dataset(result, output_path)
    return replace(result, output_path=path)


def validate_uk_ladder_rowwise_dataset_tables(
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
) -> None:
    """Validate entity IDs, links, and ladder geography columns."""

    _require_columns(person, PERSON_ID_COLUMNS, label="person")
    _require_columns(benunit, BENUNIT_ID_COLUMNS, label="benunit")
    _require_columns(household, HOUSEHOLD_ID_COLUMNS, label="household")
    _require_columns(household, UK_GEOGRAPHY_LADDER_COLUMNS, label="household")
    for column in UK_GEOGRAPHY_LADDER_COLUMNS:
        values = household[column].fillna("").astype(str).str.strip()
        blank = values == ""
        if blank.any():
            raise ValueError(
                f"household.{column} contains {int(blank.sum())} blank "
                "value(s); every ladder rung must be assigned."
            )

    _require_unique(person, "person_id", label="person")
    _require_unique(benunit, "benunit_id", label="benunit")
    _require_unique(household, "household_id", label="household")
    _require_person_links(person, benunit, household)


def _require_person_links(
    person: pd.DataFrame, benunit: pd.DataFrame, household: pd.DataFrame
) -> None:
    """Refuse a person whose household or benefit unit is absent, by name."""

    for column, table, id_column, label in (
        ("person_household_id", household, "household_id", "household"),
        ("person_benunit_id", benunit, "benunit_id", "benunit"),
    ):
        if (~person[column].isin(table[id_column])).any():
            raise ValueError(f"person.{column} names a {label} absent from {label}.")


def _assert_clone_link_alignment(
    person: pd.DataFrame,
    household: pd.DataFrame,
) -> None:
    """Refuse cross-clone links an undersized explicit id_multiplier allows.

    Set-membership FK validation cannot see a clone-1 person pointing at a
    clone-0 household when remapped ids collide; the clone indices must
    agree row by row.
    """

    household_clone = household.set_index("household_id")[
        ladder_clone_index_column("household")
    ]
    mapped = person["person_household_id"].map(household_clone)
    misaligned = (
        mapped.to_numpy() != person[ladder_clone_index_column("person")].to_numpy()
    )
    if misaligned.any():
        raise ValueError(
            f"{int(misaligned.sum())} person row(s) link across clone "
            "generations; id_multiplier is too small for these ids."
        )


def _attach_source_lineage(
    household: pd.DataFrame,
    *,
    source_year: int | None,
) -> pd.DataFrame:
    """Default the immediate-layer lineage columns the crosswalk route adds.

    Only on a household table without the geographic clone index: on the
    clone-first spine, geographic_expand writes every household's source
    columns and a clone's own ids are not its source, so a table carrying
    the index must carry all three and is refused, by column name alone, if
    it lacks any (microcosm#931). The reserved-column refusal before it
    already refuses every such table, so this refusal is a second guard.
    """

    frame = household
    clone_index = ladder_clone_index_column("household")
    if clone_index in frame.columns:
        missing = [
            column
            for column in UK_GEOGRAPHIC_SOURCE_COLUMNS
            if column not in frame.columns
        ]
        if missing:
            raise ValueError(
                f"The household table carries {clone_index!r} but not {missing}: "
                "on the clone-first spine geographic_expand writes every "
                "household's source columns, and a clone's own ids are never "
                "taken for its source (microcosm#931)."
            )
        return frame
    if "source_household_id" not in frame.columns:
        frame["source_household_id"] = frame["household_id"]
    if "source_year" not in frame.columns and source_year is not None:
        frame["source_year"] = source_year
    if "source_household_key" not in frame.columns:
        frame["source_household_key"] = _source_household_keys(
            frame["source_year"] if "source_year" in frame.columns else None,
            frame["source_household_id"],
            source_year=source_year,
        )
    return frame


def clone_uk_dataset_with_rowwise_geography(
    dataset: Frame | str | Path,
    crosswalk: pd.DataFrame,
    *,
    output_path: str | Path | None = None,
    n_clones: int = 1,
    seed: int = 42,
    source_year: int | None = None,
    id_multiplier: int | None = None,
    country_column: str | None = None,
    region_column: str = "region",
    clone_index_column: str | None = "clone_index",
    require_all_countries: bool = True,
    require_constituency: bool = True,
    constrain_to_region: bool = True,
    allow_zero_population_distribution: bool = False,
    avoid_constituency_collisions: bool = True,
    source_lineage_modulus: int | None = None,
) -> UKRowwiseDatasetResult:
    """Clone a UK national frame or H5 path with row-wise geography.

    The input's weight kind and mass log are carried, never overridden. A
    frame supplies them through its typed weights and mass log; an H5 supplies
    them via the national metadata attrs, with an attr-less H5 retaining the
    loader's documented ``WeightKind.DESIGN`` and empty-log semantics. The
    duck-typed in-memory carrier retired with the #612 Frame migration — an
    in-memory input must be a microcosm ``Frame``.
    """

    if not isinstance(dataset, Frame | str | Path):
        raise TypeError(
            "rowwise clone requires a microcosm Frame or a UK single-year H5 "
            f"path, got {type(dataset).__name__}; the duck-typed in-memory "
            "carrier retired with the #612 Frame migration."
        )
    tables = _dataset_tables(dataset, source_year=source_year)
    result = clone_uk_dataset_tables_with_rowwise_geography(
        person=tables["person"],
        benunit=tables["benunit"],
        household=tables["household"],
        crosswalk=crosswalk,
        n_clones=n_clones,
        seed=seed,
        time_period=tables["time_period"],
        source_year=source_year,
        id_multiplier=id_multiplier,
        country_column=country_column,
        region_column=region_column,
        clone_index_column=clone_index_column,
        require_all_countries=require_all_countries,
        require_constituency=require_constituency,
        constrain_to_region=constrain_to_region,
        allow_zero_population_distribution=allow_zero_population_distribution,
        avoid_constituency_collisions=avoid_constituency_collisions,
        household_weight_kind=tables["household_weight_kind"],
        mass_log=tables["mass_log"],
        source_lineage_modulus=source_lineage_modulus,
        isa_income_contract=tables["isa_income_contract"],
        savings_income_projection=tables["savings_income_projection"],
    )
    if output_path is None:
        return result
    path = write_uk_rowwise_dataset(result, output_path)
    return UKRowwiseDatasetResult(
        person=result.person,
        benunit=result.benunit,
        household=result.household,
        assignment=result.assignment,
        time_period=result.time_period,
        output_path=path,
        household_weight_kind=result.household_weight_kind,
        mass_log=result.mass_log,
        isa_income_contract=result.isa_income_contract,
        savings_income_projection=result.savings_income_projection,
    )


def load_uk_rowwise_dataset(path: str | Path):
    """Load a written rowwise (ladder-cloned) UK H5 back into a Frame.

    The export boundary renames every entity's in-memory clone-index column
    to the artifact's single ``clone_index`` name; the Frame's flattening
    rule refuses that name on three tables, so the compact national loader
    cannot open a rowwise artifact. This reader is the inverse of the
    writer's rename: ``clone_index`` becomes ``<entity>_clone_index`` on each
    table before the Frame is assembled and validated exactly as the
    national loader does. Returns ``(frame, provenance)``.
    """

    from microcosm.build.uk_runtime.national_frame import (
        UKStagingProvenance,
        _read_uk_national_tables,
        _with_contiguous_tables,
        uk_national_frame,
        validate_uk_national_frame,
    )

    payload, fingerprint, input_path = _read_uk_national_tables(path)
    tables = {}
    for entity in ("person", "benunit", "household"):
        table = payload[entity]
        if ARTIFACT_CLONE_INDEX_COLUMN in table.columns:
            table = table.rename(
                columns={ARTIFACT_CLONE_INDEX_COLUMN: ladder_clone_index_column(entity)}
            )
        tables[entity] = table
    frame = _with_contiguous_tables(
        uk_national_frame(
            person=tables["person"],
            benunit=tables["benunit"],
            household=tables["household"],
            time_period=payload["time_period"],
            weight_kind=payload["household_weight_kind"],
            mass_log=payload["mass_log"],
            isa_income_contract=payload["isa_income_contract"],
            savings_income_projection=payload["savings_income_projection"],
        )
    )
    validate_uk_national_frame(frame)
    return frame, UKStagingProvenance(source_h5=input_path, fingerprint=fingerprint)


def write_uk_rowwise_dataset(
    result: UKRowwiseDatasetResult | UKLadderRowwiseDatasetResult,
    output_path: str | Path,
) -> Path:
    """Write cloned UK row-wise tables as a valid single-year H5 dataset."""

    if isinstance(result, UKLadderRowwiseDatasetResult):
        return _write_uk_ladder_rowwise_dataset(result, output_path)
    # A frozen dataclass does not freeze DataFrames: re-verify the mass log
    # against the tables actually being written, so a post-clone mutation
    # cannot ship under a stale conservation record.
    _assert_mass_log_current(
        result.mass_log,
        float(np.asarray(result.household["household_weight"], dtype=np.float64).sum()),
    )
    # The national seam's shared physical writer supplies the atomic
    # two-phase rename and the weight-kind/mass-log attrs, so the rowwise
    # output is self-describing under ``read_uk_single_year_weight_metadata``
    # and the
    # two artifacts can never drift in layout.
    return _write_uk_single_year_tables(
        person=result.person,
        benunit=result.benunit,
        household=result.household,
        time_period=result.time_period,
        weight_kind=result.household_weight_kind,
        mass_log=result.mass_log,
        isa_income_contract=_result_isa_income_contract(result),
        path=Path(output_path),
        savings_income_projection=result.savings_income_projection,
    )


def _result_isa_income_contract(result: UKRowwiseDatasetResult) -> Mapping[str, object]:
    from microcosm.frame.adapters.policyengine_uk import UK_ISA_INCOME_CONTRACT

    if result.isa_income_contract is None:
        return UK_ISA_INCOME_CONTRACT
    return result.isa_income_contract


def _write_uk_ladder_rowwise_dataset(
    result: UKLadderRowwiseDatasetResult,
    output_path: str | Path,
) -> Path:
    """Materialize the ladder frame into the legacy single-year H5 schema.

    The export boundary is unchanged by the Frame carrier: typed weights are
    authoritative (``engine_tables`` overwrites ``household_weight``), and
    the per-entity in-memory clone-index columns are renamed back to the
    artifact's single ``clone_index`` name per table, in place, so column
    order is preserved.
    """

    frame = result.frame
    tables = engine_tables(frame, weighted_entities=("household",))
    renamed: dict[str, pd.DataFrame] = {}
    for entity in ("person", "benunit", "household"):
        table = tables[entity]
        in_memory = ladder_clone_index_column(entity)
        if in_memory not in table.columns:
            raise ValueError(
                f"ladder rowwise {entity} table is missing {in_memory!r}; "
                "the clone-index lineage must reach the written artifact."
            )
        renamed[entity] = table.rename(columns={in_memory: ARTIFACT_CLONE_INDEX_COLUMN})
    # The frame's typed weights are what a frozen dataclass cannot protect
    # against table mutation, but re-run the release gate on the household
    # table actually being written so a post-gate geography mutation cannot
    # ship either.
    household = renamed["household"]
    regate = uk_geography_ladder_gate(
        household,
        np.asarray(household["household_weight"], dtype=np.float64),
    )
    if not regate.passed:
        raise ValueError(
            "UK geography ladder gate failed on the frame being written "
            "(mutated after the clone?): " + "; ".join(regate.failures)
        )
    _assert_mass_log_current(
        frame.mass_log,
        float(np.asarray(household["household_weight"], dtype=np.float64).sum()),
    )
    return _write_uk_single_year_tables(
        person=renamed["person"],
        benunit=renamed["benunit"],
        household=household,
        time_period=uk_time_period(frame),
        weight_kind=uk_household_weight_kind(frame),
        mass_log=frame.mass_log,
        isa_income_contract=uk_isa_income_contract(frame),
        path=Path(output_path),
        savings_income_projection=uk_savings_income_projection(frame),
    )


def validate_uk_rowwise_dataset_tables(
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
) -> None:
    """Validate entity IDs and row-wise household geography columns."""

    _require_columns(person, PERSON_ID_COLUMNS, label="person")
    _require_columns(benunit, BENUNIT_ID_COLUMNS, label="benunit")
    _require_columns(household, HOUSEHOLD_ID_COLUMNS, label="household")
    _require_columns(household, ROWWISE_GEOGRAPHY_COLUMNS, label="household")

    _require_unique(person, "person_id", label="person")
    _require_unique(benunit, "benunit_id", label="benunit")
    _require_unique(household, "household_id", label="household")
    _require_person_links(person, benunit, household)


def read_uk_single_year_weight_metadata(
    path: str | Path,
) -> tuple[WeightKind, tuple[MassChangeRecord, ...]]:
    """Read the national weight-kind/mass-log attrs of a UK single-year H5.

    Absence has the national loader's semantics: an attr-less H5 is
    ``WeightKind.DESIGN`` with an empty mass log. An unrecognized stored kind
    fails closed.
    """

    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"UK single-year dataset not found: {dataset_path}.")
    stored_kind, stored_mass_log = _read_weight_metadata(dataset_path)
    return _weight_kind_from_stored(stored_kind), _mass_log_from_stored(stored_mass_log)


def _dataset_tables(
    dataset: Frame | str | Path,
    *,
    source_year: int | None,
) -> dict[str, Any]:
    if isinstance(dataset, str | Path):
        return _read_uk_single_year_h5(dataset)
    if isinstance(dataset, Frame):
        # The #612 carrier: tables through the shared materializer (typed
        # weights authoritative), the weight kind from the typed weights
        # themselves, and the mass log from the frame — nothing here can be
        # absent or silently defaulted.
        tables = engine_tables(dataset)
        return {
            "person": tables["person"],
            "benunit": tables["benunit"],
            "household": tables["household"],
            "time_period": _normalise_time_period(
                uk_time_period(dataset), source_year=source_year
            ),
            "household_weight_kind": uk_household_weight_kind(dataset),
            "mass_log": dataset.mass_log,
            "isa_income_contract": uk_isa_income_contract(dataset),
            "savings_income_projection": uk_savings_income_projection(dataset),
        }
    raise TypeError(
        "UK dataset table extraction requires a microcosm Frame or a UK "
        f"single-year H5 path, got {type(dataset).__name__}; the duck-typed "
        "in-memory carrier retired with the #612 Frame migration."
    )


def _read_uk_single_year_h5(path: str | Path) -> dict[str, Any]:
    dataset_path = Path(path)
    if dataset_path.suffix != ".h5":
        raise ValueError("UK single-year dataset path must end with '.h5'.")
    if not dataset_path.exists():
        raise FileNotFoundError(f"UK single-year dataset not found: {dataset_path}.")
    weight_kind, mass_log = read_uk_single_year_weight_metadata(dataset_path)
    isa_income_contract = _read_isa_income_contract(dataset_path)
    savings_income_projection = _read_savings_income_projection(dataset_path)
    with pd.HDFStore(dataset_path, mode="r") as store:
        keys = {key.lstrip("/") for key in store.keys()}
        missing = sorted(set(UK_SINGLE_YEAR_TABLES) - keys)
        if missing:
            raise ValueError(f"UK single-year dataset is missing table(s): {missing}.")
        time_period = str(store["time_period"].iloc[0])
        return {
            "person": store["person"],
            "benunit": store["benunit"],
            "household": store["household"],
            "time_period": time_period,
            "household_weight_kind": weight_kind,
            "mass_log": mass_log,
            "isa_income_contract": isa_income_contract,
            "savings_income_projection": savings_income_projection,
        }


def _validate_input_tables(
    person: pd.DataFrame,
    benunit: pd.DataFrame,
    household: pd.DataFrame,
    *,
    household_id_column: str,
    household_weight_column: str,
) -> None:
    _require_columns(person, PERSON_ID_COLUMNS, label="person")
    _require_columns(benunit, BENUNIT_ID_COLUMNS, label="benunit")
    _require_columns(household, [household_id_column], label="household")
    _require_columns(household, [household_weight_column], label="household")
    _require_unique(person, "person_id", label="person")
    _require_unique(benunit, "benunit_id", label="benunit")
    _require_unique(household, household_id_column, label="household")


def _validate_weight_metadata(
    household_weight_kind: WeightKind,
    mass_log: tuple[MassChangeRecord, ...],
) -> None:
    if not isinstance(household_weight_kind, WeightKind):
        raise TypeError(
            "household_weight_kind must be a WeightKind, got "
            f"{household_weight_kind!r}."
        )
    if not isinstance(mass_log, tuple) or any(
        not isinstance(record, MassChangeRecord) for record in mass_log
    ):
        raise TypeError("mass_log must be a tuple of MassChangeRecord.")


def _assert_household_mass_conserved(
    input_total: float,
    output_total: float,
) -> None:
    """Require the clone's exact mass-conservation bound to hold."""

    if not (np.isfinite(input_total) and np.isfinite(output_total)):
        raise ValueError(
            "rowwise clone mass totals must be finite, got "
            f"{input_total!r} vs {output_total!r}."
        )
    if not np.isclose(
        output_total,
        input_total,
        rtol=MASS_CONSERVATION_RELATIVE_TOLERANCE,
        atol=0.0,
    ):
        raise ValueError(
            "rowwise clone leaked household mass: input total "
            f"{input_total!r} vs cloned total {output_total!r} exceeds the "
            f"declared relative tolerance {MASS_CONSERVATION_RELATIVE_TOLERANCE}."
        )


def apply_uk_source_lineage_modulus(
    household: pd.DataFrame,
    *,
    modulus: int,
    household_id_column: str = "household_id",
) -> pd.DataFrame:
    """Derive pool-grain lineage as ``pool_source_household_id``.

    The pool scheme is ``household_id = tier * 10**8 + base``; a modulus of
    ``10**8`` recovers the enhanced-FRS pool source as a *distinct lineage
    layer*, leaving any immediate-layer ``source_household_id`` or
    ``source_household_key`` untouched.

    Spine inputs use a different scheme, the copy-id table's fixed fields
    (microcosm#931): ``household_id = sernum + ordinal{spi} * 10**11 +
    k{high_value_copy} * 10**12 + k{support_copy} * 10**13 +
    1{cgt_clone} * 10**17 + j{residential_arm} * 10**18``. Their explicit spine
    lineage columns are the source of truth, so applying the pool modulus
    would mint a false second lineage layer and is refused.

    The mapping is refused when it would be ambiguous (the pool column
    already exists) or vacuous (no id reaches the modulus, making it the
    identity), and household ids must be finite non-negative integers —
    validated on the numeric values, not after a lossy integer cast.
    """

    if not isinstance(modulus, int) or isinstance(modulus, bool) or modulus <= 0:
        raise ValueError("source_lineage_modulus must be a positive integer.")
    if POOL_SOURCE_LINEAGE_COLUMN in household.columns:
        raise ValueError(
            f"household already carries {POOL_SOURCE_LINEAGE_COLUMN!r}; "
            "applying source_lineage_modulus would be ambiguous."
        )
    spine_lineage_columns = [
        column for column in UK_SPINE_LINEAGE_COLUMNS if column in household.columns
    ]
    if spine_lineage_columns:
        raise ValueError(
            "household carries explicit spine lineage column(s) "
            f"{spine_lineage_columns!r}; explicit spine lineage columns are "
            "the source of truth. The source_lineage_modulus rule was written "
            "for the pool's tier·10^8+base scheme and would mint a false "
            "second lineage layer."
        )
    numeric = pd.to_numeric(household[household_id_column], errors="raise").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(numeric).all():
        raise ValueError("source_lineage_modulus requires finite household ids.")
    if (numeric < 0).any():
        raise ValueError("source_lineage_modulus requires non-negative household ids.")
    if (numeric != np.floor(numeric)).any():
        raise ValueError("source_lineage_modulus requires integral household ids.")
    ids = (
        pd.to_numeric(household[household_id_column], errors="raise")
        .astype("int64")
        .to_numpy()
    )
    if (ids // modulus == 0).all():
        raise ValueError(
            f"source_lineage_modulus={modulus} exceeds every household_id and "
            "would be an identity mapping; pass the pool's real clone-tier "
            "offset."
        )
    frame = copy_for_pandas_writes(household)
    with fragmentation_warnings_silenced():
        frame[POOL_SOURCE_LINEAGE_COLUMN] = ids % modulus
    return frame


def _assert_mass_log_current(
    mass_log: tuple[MassChangeRecord, ...],
    household_total: float,
) -> None:
    """Refuse a household mass log whose latest record disagrees with reality.

    Without this, a stale incoming chain would be hidden by the clone's own
    self-consistent appended record and pass downstream validation.
    """

    household_records = [record for record in mass_log if record.entity == "household"]
    if not household_records:
        return
    latest = household_records[-1]
    if not np.isclose(
        latest.new_total,
        household_total,
        rtol=MASS_CONSERVATION_RELATIVE_TOLERANCE,
        atol=0.0,
    ):
        raise ValueError(
            "household mass log is stale: latest household record new_total "
            f"{latest.new_total!r} disagrees with the actual household weight "
            f"total {household_total!r}; refusing to extend a broken chain."
        )


def _require_columns(
    frame: pd.DataFrame,
    columns: tuple[str, ...] | list[str],
    *,
    label: str,
) -> None:
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{label} table is missing column(s): {missing}.")


def _require_unique(frame: pd.DataFrame, column: str, *, label: str) -> None:
    if frame[column].isna().any():
        raise ValueError(f"{label}.{column} contains missing values.")
    if frame[column].duplicated().any():
        raise ValueError(
            f"{label}.{column} must be unique; a row repeats an earlier row's value."
        )


def _normalise_time_period(
    value: int | str | None,
    *,
    source_year: int | None,
) -> str:
    if value is None:
        if source_year is None:
            raise ValueError("time_period or source_year is required.")
        value = source_year
    return str(value)

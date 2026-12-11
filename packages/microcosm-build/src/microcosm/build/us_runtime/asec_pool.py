"""CPS ASEC source-year pooling for US support construction.

The production build needs to pool ASEC years before unit construction and
donor/source stages, not append partially populated rows after an H5 has
already been enhanced. This module is the reusable source-side primitive:
load raw Census CPS ASEC H5 files, make household ids globally unique across
years, scale each year to an explicit person-population share, and construct
the Microcosm US unit frame from the pooled person table.

When a source names its pinned complete Census person file
(``AsecSource.census_person_source``), the reviewed Census person columns its
H5 lacks are restored from that file by exact ``PERIDNUM`` identity before the
year is prepared (:mod:`.asec_census_person_columns`, microcosm #720), so the
relationship recode, unit construction and every later reader see the same
columns for every vintage.

When the sources carry a sample (``AsecSource.sample``, tracker task 2.7 · 3),
the years' households are drawn once every year is prepared, after that
restoration, which needs every person of the file: households of adjacent
years that share a person are drawn together, and the drawn households'
weights are scaled so each year's weighted person count equals the whole
file's (:mod:`.base_sample`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.source_pool import (
    PooledYear,
    PoolIdRule,
    anchor_total,
    globalize_unit_ids,
    require_unique_years,
    resolve_shares,
    year_scale,
)
from microcosm.build.us_runtime.asec_census_person_columns import (
    restore_asec_census_person_columns,
)
from microcosm.build.us_runtime.base_sample import (
    BaseSample,
    draw_asec_household_units,
)
from microcosm.build.us_runtime.spm_role_source import AsecSpmRoleSource
from microcosm.frame import (
    MICROUNIT_REQUIRED_COLUMNS,
    US_SCHEMA,
    Frame,
    WeightKind,
    Weights,
    assign_us_unit_structure,
)

__all__ = [
    "AsecSource",
    "PooledAsecSource",
    "build_pooled_asec_unit_frame",
    "load_asec_h5_tables",
    "pool_asec_sources",
]

ASEC_WEIGHT_SCALE = 0.01
ASEC_PERSON_WEIGHT_COLUMN = "_populace_household_weight"
#: Pooled ASEC households are numbered 1..N across the years, in pool order,
#: by raw ``H_SEQ`` within a year (the shared pool core's renumbering rule).
US_ASEC_POOL_ID_RULE = PoolIdRule.renumber()


@dataclass(frozen=True)
class AsecSource:
    """One raw CPS ASEC H5 input to pool."""

    year: int
    path: Path
    share: float | None = None
    max_households: int | None = None
    #: This income year's pinned complete Census ASEC person file (the
    #: official archive or its extracted CSV). When set, the reviewed Census
    #: person columns the H5 lacks are restored from it before anything else
    #: reads the year (microcosm #720); production build tools always set it.
    census_person_source: Path | None = None
    #: Synthetic-test pin override for ``census_person_source``; production
    #: uses ``spm_role_source.ASEC_SPM_ROLE_SOURCES[year]``.
    census_person_pin: AsecSpmRoleSource | None = None
    #: A seeded sample of the pooled years' households (tracker task
    #: 2.7 · 3), drawn once every year's Census person columns are restored;
    #: every pooled year takes the same sample or none. ``None`` keeps every
    #: household.
    sample: BaseSample | None = None

    def __post_init__(self) -> None:
        if self.max_households is not None and self.sample is not None:
            raise ValueError(
                f"ASEC {self.year} takes a household sample or a "
                "max_households smoke limit, not both: the limit keeps the "
                "first households in file order, the sample a seeded draw."
            )


@dataclass(frozen=True)
class PooledAsecSource:
    """Pooled ASEC person frame plus household-table-aligned weights."""

    person: pd.DataFrame
    household_weights: Weights
    metadata: Mapping[str, Any]


def load_asec_h5_tables(path: Path) -> dict[str, pd.DataFrame]:
    """Load the raw Census CPS ASEC H5 tables needed for source pooling."""

    if not path.exists():
        raise FileNotFoundError(f"ASEC H5 not found: {path}")
    required = ("person", "household")
    tables: dict[str, pd.DataFrame] = {}
    with pd.HDFStore(path, mode="r") as store:
        available = {key.strip("/") for key in store.keys()}
        missing = sorted(set(required) - available)
        if missing:
            raise ValueError(f"ASEC H5 {path} is missing table(s): {missing}.")
        for key in required:
            tables[key] = store[key].copy()
    return tables


def pool_asec_sources(
    sources: Iterable[AsecSource],
    *,
    weight_scale: float = ASEC_WEIGHT_SCALE,
    anchor_year: int | None = None,
) -> PooledAsecSource:
    """Pool raw ASEC source years before unit construction.

    Shares are resolved at the weighted-person-population level. If no source
    declares shares, every year receives equal share. When ``anchor_year`` is
    provided, total population is anchored to that source year's weighted
    person population; otherwise it is anchored to the first source.
    """

    source_list = tuple(sources)
    if not source_list:
        raise ValueError("At least one ASEC source is required.")
    years = [source.year for source in source_list]
    require_unique_years(years, label="ASEC")
    shares = resolve_shares([source.share for source in source_list], label="ASEC")
    raw_inputs = [
        _prepare_year_input(source, weight_scale=weight_scale) for source in source_list
    ]
    pool_sample = _drawn_sample(source_list, raw_inputs, weight_scale=weight_scale)
    target_population = anchor_total(
        years,
        [float(prepared["raw_person_population"]) for prepared in raw_inputs],
        anchor_year,
        label="ASEC",
    )

    pieces: list[pd.DataFrame] = []
    metadata_sources: list[dict[str, Any]] = []
    household_offset = 0
    for source, share, prepared in zip(source_list, shares, raw_inputs, strict=True):
        person = prepared["person"]
        household = prepared["household"]
        raw_person_population = float(prepared["raw_person_population"])
        scale = year_scale(target_population, share, raw_person_population)
        pooled, household_offset = _remap_source_year(
            source,
            person=person,
            household=household,
            household_offset=household_offset,
            weight_scale=weight_scale * scale,
            source_rows=prepared["source_rows"],
        )
        year = PooledYear(
            year=source.year,
            share=share,
            scale=scale,
            raw_total=raw_person_population,
            pooled_total=float(pooled[ASEC_PERSON_WEIGHT_COLUMN].sum()),
        )
        pieces.append(pooled)
        source_metadata: dict[str, Any] = {
            "year": year.year,
            "source_file": source.path.name,
            "share": year.share,
            "raw_person_rows": int(len(person)),
            "raw_household_rows": int(len(household)),
            "raw_person_population": year.raw_total,
            "relationship_recode_source": prepared["relationship_recode_source"],
            "census_person_columns": prepared["census_person_columns"],
            "scale": year.scale,
            "weighted_person_population": year.pooled_total,
        }
        if prepared["sample"] is not None:
            # Only on a sampled year, so a full build's metadata is unchanged.
            source_metadata["sample"] = prepared["sample"]
        metadata_sources.append(source_metadata)

    pooled_person = pd.concat(pieces, ignore_index=True)
    pooled_person = globalize_unit_ids(pooled_person, "SPM_ID")
    metadata = {
        "anchor_year": anchor_year,
        "target_person_population": float(target_population),
        "weighted_person_population": float(
            pooled_person[ASEC_PERSON_WEIGHT_COLUMN].sum()
        ),
        "sources": metadata_sources,
    }
    if pool_sample is not None:
        # Only on a sampled pool, so a full build's metadata is unchanged.
        metadata["sample"] = pool_sample
    return PooledAsecSource(
        person=pooled_person,
        household_weights=_household_weights_for_pooled_person(pooled_person),
        metadata=metadata,
    )


def build_pooled_asec_unit_frame(
    sources: Iterable[AsecSource],
    *,
    target_year: int,
    tax_unit_mode: str = "policyengine",
) -> tuple[Frame, Mapping[str, Any]]:
    """Construct the US entity frame from pooled raw ASEC years."""

    pooled = pool_asec_sources(sources, anchor_year=target_year)
    strata = pd.Series(
        "asec_" + pooled.person["source_year"].astype(str),
        index=pooled.person.index,
        dtype="object",
    )
    frame = assign_us_unit_structure(
        pooled.person.drop(columns=[ASEC_PERSON_WEIGHT_COLUMN]),
        year=target_year,
        household_weights=pooled.household_weights,
        schema=US_SCHEMA,
        tax_unit_mode=tax_unit_mode,
        strata=strata,
    )
    # Keep raw household tenure through unit construction.  The archived eCPS
    # housing stage maps H_TENURE directly; SPM_TENMORTSTATUS is a distinct
    # concept and cannot reconstruct rent-free occupancy (H_TENURE == 3).
    frame = _attach_household_attributes(frame, ("state_fips", "H_TENURE"))
    return frame, pooled.metadata


def _prepare_year_input(source: AsecSource, *, weight_scale: float) -> dict[str, Any]:
    tables = load_asec_h5_tables(source.path)
    person = tables["person"].reset_index(drop=True)
    household = tables["household"].reset_index(drop=True)
    census_person_columns: dict[str, Any] | None = None
    if source.census_person_source is not None:
        # Before the relationship recode (which prefers a source A_EXPRRP) and
        # before the smoke-household limit, so the PERIDNUM join is checked
        # against the complete person universe of the Census member.
        person, census_person_columns = restore_asec_census_person_columns(
            person,
            income_year=source.year,
            source_path=source.census_person_source,
            pin=source.census_person_pin,
        )
    person, relationship_source = _with_relationship_recode(person)
    _require_columns(person, ("PH_SEQ", *MICROUNIT_REQUIRED_COLUMNS), label="person")
    _require_columns(household, ("H_SEQ", "HSUP_WGT"), label="household")

    if source.max_households is not None:
        keep = set(household["H_SEQ"].head(source.max_households).tolist())
        household = household[household["H_SEQ"].isin(keep)].copy()
        person = person[person["PH_SEQ"].isin(keep)].copy()
    return {
        "person": person.reset_index(drop=True),
        "household": household.reset_index(drop=True),
        "raw_person_population": _raw_person_population(
            person, household, weight_scale=weight_scale
        ),
        "relationship_recode_source": relationship_source,
        "census_person_columns": census_person_columns,
        # The year's draw record; set by _drawn_sample on a sampled pool.
        "sample": None,
        # Each sampled person's row in the whole person table; None numbers
        # the persons 0..n-1, as every full build and the first-N limit do.
        "source_rows": None,
    }


def _raw_person_population(
    person: pd.DataFrame, household: pd.DataFrame, *, weight_scale: float
) -> float:
    raw_weights = _household_weights_by_raw_id(household, weight_scale=weight_scale)
    person_weights = person["PH_SEQ"].map(raw_weights).astype(float)
    if person_weights.isna().any():
        missing = person.loc[person_weights.isna(), "PH_SEQ"].head().tolist()
        raise ValueError(
            f"ASEC person rows reference household ids missing from household: {missing}."
        )
    return float(person_weights.sum())


def _drawn_sample(
    sources: tuple[AsecSource, ...],
    raw_inputs: list[dict[str, Any]],
    *,
    weight_scale: float,
) -> dict[str, Any] | None:
    """Draw the pooled years' household units in place, when sampled.

    Replaces each prepared year's tables with its sampled households and
    persons, its person rows in the whole file and its draw record, and
    returns the pool's draw record; ``None``, changing nothing, when no
    source is sampled. Refuses sources that do not all take the same sample,
    since households of adjacent years are drawn together.
    """

    samples = {source.sample for source in sources}
    if samples == {None}:
        return None
    if len(samples) > 1:
        described = ", ".join(f"{source.year}: {source.sample!r}" for source in sources)
        raise ValueError(
            "Every pooled ASEC year takes the same sample or none does, since "
            f"households of adjacent years are drawn together; got {described}."
        )
    (sample,) = samples
    assert sample is not None
    drawn, pool_record = draw_asec_household_units(
        [
            (source.year, prepared["household"], prepared["person"])
            for source, prepared in zip(sources, raw_inputs, strict=True)
        ],
        sample=sample,
        weight_scale=weight_scale,
    )
    for prepared, (household, person, source_rows, record) in zip(
        raw_inputs, drawn, strict=True
    ):
        prepared["household"] = household.reset_index(drop=True)
        prepared["person"] = person.reset_index(drop=True)
        prepared["raw_person_population"] = _raw_person_population(
            prepared["person"], prepared["household"], weight_scale=weight_scale
        )
        prepared["source_rows"] = source_rows
        prepared["sample"] = record
    return pool_record


def _remap_source_year(
    source: AsecSource,
    *,
    person: pd.DataFrame,
    household: pd.DataFrame,
    household_offset: int,
    weight_scale: float,
    source_rows: np.ndarray | None = None,
) -> tuple[pd.DataFrame, int]:
    household_map, next_offset = US_ASEC_POOL_ID_RULE.numbering(
        household["H_SEQ"], offset=household_offset
    )
    raw_weights = _household_weights_by_raw_id(household, weight_scale=weight_scale)

    result = person.copy(deep=True)
    result["source_year"] = int(source.year)
    result["source_household_id"] = result["PH_SEQ"].to_numpy()
    result["source_person_id"] = _source_person_id(result)
    if source_rows is None:
        result["source_row_id"] = np.arange(len(result), dtype=np.int64)
    else:
        # A household sample keeps each person's row in the whole file, which
        # the SPM role step compares with the full Census person file.
        if len(source_rows) != len(result):
            raise ValueError(
                f"ASEC {source.year} has {len(result)} sampled persons but "
                f"{len(source_rows)} source rows."
            )
        result["source_row_id"] = np.asarray(source_rows, dtype=np.int64)
    if "GESTFIPS" in household:
        state_by_household = (
            household[["H_SEQ", "GESTFIPS"]]
            .drop_duplicates("H_SEQ")
            .set_index("H_SEQ")["GESTFIPS"]
        )
        result["state_fips"] = (
            result["source_household_id"]
            .map(state_by_household)
            .astype("int64")
            .to_numpy()
        )
    if "H_TENURE" in household:
        tenure_by_household = (
            household[["H_SEQ", "H_TENURE"]]
            .drop_duplicates("H_SEQ")
            .set_index("H_SEQ")["H_TENURE"]
        )
        result["H_TENURE"] = result["source_household_id"].map(tenure_by_household)
        if result["H_TENURE"].isna().any():
            missing = (
                result.loc[result["H_TENURE"].isna(), "source_household_id"]
                .head()
                .tolist()
            )
            raise ValueError(
                f"ASEC H_TENURE is missing for source household id(s): {missing}."
            )
    result["PH_SEQ"] = result["PH_SEQ"].map(household_map).astype("int64")
    result["household_id"] = result["PH_SEQ"]
    result[ASEC_PERSON_WEIGHT_COLUMN] = (
        result["source_household_id"].map(raw_weights).astype(float)
    )
    return result, next_offset


def _attach_household_attributes(frame: Frame, columns: tuple[str, ...]) -> Frame:
    person = frame.table("person")
    available = [column for column in columns if column in person]
    if not available:
        return frame

    household = frame.table("household").copy()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    for column in available:
        values = person.groupby("person_household_id", sort=True)[column]
        low = values.min()
        high = values.max()
        unequal = low.to_numpy() != high.to_numpy()
        if unequal.any():
            bad = low.index.to_numpy()[unequal][:5].tolist()
            raise ValueError(
                f"Household attribute {column!r} must be constant within "
                f"household; household id(s) {bad} carry unequal values."
            )
        household[column] = (
            pd.Series(household["household_id"])
            .map(low)
            .astype(person[column].dtype)
            .to_numpy()
        )
        tables["person"] = tables["person"].drop(columns=[column])
    tables["household"] = household
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _household_weights_for_pooled_person(person: pd.DataFrame) -> Weights:
    weights = person.groupby("PH_SEQ", sort=True)[ASEC_PERSON_WEIGHT_COLUMN]
    low = weights.min()
    high = weights.max()
    unequal = ~np.isclose(low.to_numpy(), high.to_numpy())
    if unequal.any():
        bad = low.index.to_numpy()[unequal][:5].tolist()
        raise ValueError(
            "Pooled ASEC household weights must be constant within each "
            f"household; household id(s) {bad} carry unequal values."
        )
    return Weights(low.to_numpy(dtype=np.float64), WeightKind.DESIGN)


def _household_weights_by_raw_id(
    household: pd.DataFrame, *, weight_scale: float
) -> pd.Series:
    weights = (
        household[["H_SEQ", "HSUP_WGT"]]
        .drop_duplicates("H_SEQ")
        .set_index("H_SEQ")["HSUP_WGT"]
    )
    return pd.to_numeric(weights, errors="coerce").fillna(0.0).astype(float) * float(
        weight_scale
    )


def _source_person_id(person: pd.DataFrame) -> pd.Series:
    if "PERIDNUM" in person:
        return person["PERIDNUM"].astype(str)
    return pd.Series(np.arange(len(person), dtype=np.int64), index=person.index)


def _with_relationship_recode(person: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    if "A_EXPRRP" in person:
        return person, "source:A_EXPRRP"
    _require_columns(
        person,
        ("PH_SEQ", "A_LINENO", "A_SPOUSE", "A_SEX", "PEPAR1", "PEPAR2"),
        label="person",
    )
    result = person.copy(deep=True)
    line = pd.to_numeric(result["A_LINENO"], errors="coerce").fillna(0).astype(int)
    spouse = pd.to_numeric(result["A_SPOUSE"], errors="coerce").fillna(0).astype(int)
    sex = pd.to_numeric(result["A_SEX"], errors="coerce").fillna(0).astype(int)
    parent1 = pd.to_numeric(result["PEPAR1"], errors="coerce").fillna(0).astype(int)
    parent2 = pd.to_numeric(result["PEPAR2"], errors="coerce").fillna(0).astype(int)
    household_size = result.groupby("PH_SEQ")["PH_SEQ"].transform("size")

    # CPSRelationshipCode values from microunit's public enum.
    recode = pd.Series(14, index=result.index, dtype="int64")
    recode.loc[household_size > 1] = 12
    recode.loc[(parent1 > 0) | (parent2 > 0)] = 5
    recode.loc[(spouse > 0) & (sex == 1)] = 3
    recode.loc[(spouse > 0) & (sex == 2)] = 4
    recode.loc[(line == 1) & (household_size > 1)] = 1
    recode.loc[(line == 1) & (household_size <= 1)] = 2
    result["A_EXPRRP"] = recode
    return result, "derived:line_spouse_parent"


def _require_columns(
    frame: pd.DataFrame, columns: tuple[str, ...], *, label: str
) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(
            f"ASEC {label} table is missing required column(s): {missing}."
        )

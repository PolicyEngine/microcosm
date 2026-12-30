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
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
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
from microcosm.build.us_runtime.asec_household_type import (
    ASEC_HOUSEHOLD_KIND_COLUMN,
    ASEC_HOUSEHOLD_KIND_STORAGE,
    ASEC_HOUSEHOLD_KINDS,
    invalid_household_kinds,
)
from microcosm.build.us_runtime.spm_role_source import AsecSpmRoleSource
from microcosm.frame import (
    MICROUNIT_REQUIRED_COLUMNS,
    US_SCHEMA,
    Frame,
    WeightKind,
    Weights,
    assign_us_unit_structure,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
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

    Each year's full household table needs unique, nonmissing H_SEQ values
    and finite, nonnegative HSUP_WGT weights, even with a household limit.

    When present, HRHTYPE accepts integer and floating-point columns and
    object columns of Python or NumPy integers or floats. Validate exact
    codes before converting them to int64.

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
    raw_inputs = [_prepare_year_input(source) for source in source_list]
    _prepare_household_kinds(
        {
            year: prepared["household"]
            for year, prepared in zip(years, raw_inputs, strict=True)
        }
    )
    for prepared in raw_inputs:
        prepared["raw_person_population"] = _raw_person_population(
            prepared["person"], prepared["household"], weight_scale=weight_scale
        )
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
        )
        year = PooledYear(
            year=source.year,
            share=share,
            scale=scale,
            raw_total=raw_person_population,
            pooled_total=float(pooled[ASEC_PERSON_WEIGHT_COLUMN].sum()),
        )
        pieces.append(pooled)
        metadata_sources.append(
            {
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
        )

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
    # The source producer retains HRHTYPE, including positively weighted
    # group quarters. Carry it through the person-only unit constructor so
    # household targets can distinguish housing units from those records.
    frame = _attach_household_attributes(
        frame, ("state_fips", "H_TENURE", ASEC_HOUSEHOLD_KIND_COLUMN)
    )
    return frame, pooled.metadata


def _prepare_year_input(source: AsecSource) -> dict[str, Any]:
    tables = load_asec_h5_tables(source.path)
    person = tables["person"].reset_index(drop=True)
    household = tables["household"].reset_index(drop=True)
    if ASEC_HOUSEHOLD_KIND_COLUMN in person:
        raise ValueError(
            f"ASEC {source.year} person table must not carry {ASEC_HOUSEHOLD_KIND_COLUMN}."
        )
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
    _prepare_household_keys_and_weights(household, year=source.year)

    if source.max_households is not None:
        keep = set(household["H_SEQ"].head(source.max_households).tolist())
        household = household[household["H_SEQ"].isin(keep)].copy()
        person = person[person["PH_SEQ"].isin(keep)].copy()

    return {
        "person": person.reset_index(drop=True),
        "household": household.set_index("H_SEQ"),
        "relationship_recode_source": relationship_source,
        "census_person_columns": census_person_columns,
    }


def _prepare_household_keys_and_weights(household: pd.DataFrame, *, year: int) -> None:
    """Check all rows before sampling and convert weights once for both maps."""
    ids = household["H_SEQ"]
    if ids.dtype == object:
        missing = ids.map(_object_id_unusable).to_numpy(dtype=bool)
    else:
        missing = ids.isna().to_numpy(dtype=bool) | _float_nan(ids)
    if missing.any():
        rows = ids.index[missing][:5].tolist()
        raise ValueError(
            f"ASEC {year} household H_SEQ has {int(missing.sum())} missing or "
            f"unusable value(s) (zero-based rows {rows})."
        )
    repeated = ids.duplicated(keep=False)
    if repeated.any():
        examples = _shown(ids[repeated].unique()[:5].tolist())
        raise ValueError(
            f"ASEC {year} household H_SEQ has {int(repeated.sum())} rows with "
            f"repeated IDs (examples {examples})."
        )

    weights = household["HSUP_WGT"]
    if weights.dtype.kind in "iuf":
        # Compared in the column's own precision: a long double negative too
        # small for a float would otherwise round to -0.0 and pass.
        negative = weights.lt(0).fillna(False).to_numpy(dtype=bool)
        values = weights.to_numpy(dtype=float, na_value=np.nan)
    else:
        negative = np.zeros(len(weights), dtype=bool)
        values = weights.map(_parse_household_weight).to_numpy(
            dtype=float, na_value=np.nan
        )
    invalid = ~np.isfinite(values) | (values < 0) | negative
    if invalid.any():
        bad = household.loc[invalid, ["H_SEQ", "HSUP_WGT"]].head(5)
        examples = ", ".join(
            f"H_SEQ {_shown_value(hid)}: {_shown_value(weight)}"
            for hid, weight in bad.itertuples(index=False, name=None)
        )
        raise ValueError(
            f"ASEC {year} household HSUP_WGT has {int(invalid.sum())} invalid "
            "value(s). Weights must be finite, nonnegative numbers. "
            f"Examples {examples}."
        )
    # Adding 0.0 turns a stored -0.0 into 0.0, so no weight carries a sign.
    household["HSUP_WGT"] = values + 0.0


def _object_id_unusable(value: Any) -> bool:
    """A missing or unusable key in an object ID column.

    Checked one value at a time: pandas' own missing check raises on a
    signaling Decimal NaN and passes a masked value or an array.
    """
    if isinstance(value, np.ndarray):  # arrays, including np.ma.masked
        return True
    if isinstance(value, Decimal):
        return value.is_nan()
    if not pd.api.types.is_scalar(value):
        return True
    return bool(pd.isna(value))


def _float_nan(values: pd.Series) -> np.ndarray:
    """IEEE NaN in a float column, which a nullable dtype need not mark missing."""
    if values.dtype.kind != "f":
        return np.zeros(len(values), dtype=bool)
    return np.isnan(values.to_numpy(dtype=float, na_value=np.nan))


def _shown(values: list[Any]) -> str:
    """Render up to five values for a message."""
    return f"[{', '.join(_shown_value(value) for value in values[:5])}]"


def _shown_value(value: Any) -> str:
    """Render one value in at most 40 characters, even one too large to print."""
    try:
        text = str(value)
    except ValueError:
        return f"<{type(value).__name__} too large to show>"
    return text if len(text) <= 40 else f"{text[:37]}..."


#: Plain decimal notation: digits with an optional point and exponent. No
#: underscores, no "inf" or "nan", ASCII digits only.
_WEIGHT_TEXT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _is_plain_number_type(kind: type) -> bool:
    """Python's int and float and numpy's own integer and float scalars.

    Exact types only: a subclass can override the conversion it reports, and
    bool, numpy's bool and timedelta64 (which subclasses np.integer) are not
    numbers here.
    """
    if kind is int or kind is float:
        return True
    return (
        kind.__module__ == "numpy"
        and issubclass(kind, (np.integer, np.floating))
        and not issubclass(kind, np.timedelta64)
    )


def _parse_household_weight(value: Any) -> float:
    """Read one stored weight: a real number or numeric text.

    Weights are Python and numpy integer and float scalars, ``Decimal``, and
    plain decimal text (str, or ASCII bytes). Booleans, dates, durations,
    arrays, subclasses and every other object are not. Text is read exactly,
    and a negative is refused in its own precision, so "-1e-400" or a long
    double too small for a float stays negative instead of rounding to -0.0.
    """
    kind = type(value)
    try:
        if kind is bytes:
            value, kind = value.decode("ascii"), str
        if kind is str:
            text = value.strip()
            if _WEIGHT_TEXT.fullmatch(text) is None:
                return np.nan
            value, kind = Decimal(text), Decimal
        if kind is Decimal:
            if not value.is_finite():
                return np.nan
            return -1.0 if value < 0 else float(value)
        if _is_plain_number_type(kind):
            return -1.0 if value < 0 else float(value)
    except (InvalidOperation, OverflowError, UnicodeDecodeError, ValueError):
        return np.nan
    return np.nan


def _prepare_household_kinds(households: Mapping[int, pd.DataFrame]) -> None:
    """Validate every retained household row before any join can hide it."""
    column = ASEC_HOUSEHOLD_KIND_COLUMN
    present = {year for year, table in households.items() if column in table}
    if not present:
        return
    absent = households.keys() - present
    if absent:
        raise ValueError(
            f"ASEC {column} is present in years {sorted(present)} "
            f"and absent in years {sorted(absent)}."
        )

    for year, household in households.items():
        if (household.columns == column).sum() > 1:
            raise ValueError(
                f"ASEC {year} household table has duplicate {column} columns."
            )
        kinds = household[column]
        invalid, storage = invalid_household_kinds(kinds, ASEC_HOUSEHOLD_KINDS)
        if invalid.any():
            ids = household.index[invalid][:5].tolist()
            raise ValueError(
                f"ASEC {year} {column} requires valid codes for H_SEQ {ids} "
                f"(observed {storage}). {ASEC_HOUSEHOLD_KIND_STORAGE}"
            )
        household[column] = kinds.astype("int64")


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


def _remap_source_year(
    source: AsecSource,
    *,
    person: pd.DataFrame,
    household: pd.DataFrame,
    household_offset: int,
    weight_scale: float,
) -> tuple[pd.DataFrame, int]:
    household_map, next_offset = US_ASEC_POOL_ID_RULE.numbering(
        household.index, offset=household_offset
    )
    raw_weights = _household_weights_by_raw_id(household, weight_scale=weight_scale)

    result = person.copy(deep=True)
    result["source_year"] = int(source.year)
    result["source_household_id"] = result["PH_SEQ"].to_numpy()
    result["source_person_id"] = _source_person_id(result)
    result["source_row_id"] = np.arange(len(result), dtype=np.int64)
    if "GESTFIPS" in household:
        result["state_fips"] = (
            result["source_household_id"]
            .map(household["GESTFIPS"])
            .astype("int64")
            .to_numpy()
        )
    for column in ("H_TENURE", ASEC_HOUSEHOLD_KIND_COLUMN):
        if column not in household:
            continue
        result[column] = result["source_household_id"].map(household[column])
        if result[column].isna().any():
            missing = (
                result.loc[result[column].isna(), "source_household_id"].head().tolist()
            )
            raise ValueError(
                f"ASEC {column} is missing for source household id(s): {missing}."
            )
    result["PH_SEQ"] = result["PH_SEQ"].map(household_map).astype("int64")
    result["household_id"] = result["PH_SEQ"]
    result[ASEC_PERSON_WEIGHT_COLUMN] = (
        result["source_household_id"].map(raw_weights).astype(float)
    )
    return result, next_offset


@fragmentation_warnings_silenced()
def _attach_household_attributes(frame: Frame, columns: tuple[str, ...]) -> Frame:
    person = frame.table("person")
    available = [column for column in columns if column in person]
    if not available:
        return frame

    household = copy_for_pandas_writes(frame.table("household"))
    output_person = person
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
        output_person = output_person.drop(columns=[column])
    return frame.replace_tables(person=output_person, household=household)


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
    return household["HSUP_WGT"] * float(weight_scale)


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
    # Code 5 adds a parent edge to line 1. Other families' children and
    # grandchildren retain their own parent pointers without that extra edge.
    reference_spouse = (
        spouse.where(line == 1, 0).groupby(result["PH_SEQ"]).transform("max")
    )
    own_child = (parent1 == 1) | (parent2 == 1)
    stepchild = (reference_spouse > 0) & (
        (parent1 == reference_spouse) | (parent2 == reference_spouse)
    )
    recode.loc[own_child | stepchild] = 5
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

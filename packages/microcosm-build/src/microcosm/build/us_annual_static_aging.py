"""Build local, pinned annual US H5 candidates without publishing a release.

Each projection starts from the same base frame. Only one projected year is
held in memory at a time. A candidate projects either a national build
(``microcosm-us-2024-national``) or a local-area build
(``microcosm-us-2024-local``, the County Files base); the base build's release
picks the line. Run ``python -m microcosm.build.us_annual_static_aging --help``.

**National line.** The original H5 is copied byte for byte, and all later
files retain its entity/column/row layout in table format with an explicit
``_time_period``. Each projected year's H5 is ``microcosm_us_<year>`` (key and
file name); the base year, and the family, take the key of the base build's
dataset (``base_dataset``, ``microcosm_us_<base year>`` unless given), so the
candidate's names match the build it projects (:func:`annual_dataset_names`).

**Local-area line.** The base is a build folder of ``microcosm-us-2024-local``
(``base_build_dir``; its H5 may sit in ``base_artifact_root``), whose release
manifest pins the H5's SHA-256. Each projected year's H5 is
``microcosm_us_<year>_acs_local``, written in the base's own layout: the
fixed-format nullable tables of
:func:`microcosm.build.us_runtime.h5_io.write_nullable_us_h5`, the same
artifact-metadata row and root attributes, and ``_time_period`` set to the
year. The base H5 is never copied into the candidate; the candidate manifest
records it as the base build's artifact (``source: base_build``) and the
assembler carries it from the base build. Every column the year's uprating did
not factor (ids, memberships, every geography column such as ``state_fips``,
``county_fips``, ``county_fips_2023``, ``congressional_district_geoid``,
``puma`` and ``block_geoid``, and the person attributes: age, relationships,
work indicators, industry and occupation) is checked equal, values and dtype,
to the base before the year is written; a factor on a geography or protected
attribute column is refused.

**What the projection changes.** Static aging (:mod:`microcosm.calibrate.static_aging`)
recalibrates household weights toward a target for each age-by-sex cell of
the demographic source (SSA's Trustees Report table by default, or CBO's
Social Security area population): the cell's base-year weighted count times
the source's national projected growth
(``anchor="frame"``: the base-year calibration is kept and only growth is
applied). Under the default Adam calibration the target is fitted, not
imposed, so a cell's realized count can miss it, within the calibration's fit
and the ``max_weight_ratio`` cap; under ``aging_method="raking"`` each target
the year keeps is met to ``margin_tolerance`` or the year fails. It
then scales each monetary column that follows an engine uprating series by
one national factor per column, or per column group:

* A column whose series is a national total gets ``growth * base weighted
  total / reweighted total``, where both totals are the column's base-year
  values summed nationally, under the base and the new weights. The
  column's national weighted total then grows by exactly the series' growth,
  and the factor absorbs only what the reweighting did not. A $100 amount
  whose weight moves from 1 to 1.1, under growth of 1.2, becomes $109.09, not
  $120. A column with both positive amounts and losses gets two such factors,
  one solved over each sign.
* On the national line by default (``social_security_factor="pooled"``,
  :data:`DEFAULT_SOCIAL_SECURITY_FACTORS`), the Social Security columns
  (:data:`SOCIAL_SECURITY_COLUMNS`) share one such factor, solved over their
  sum: their summed national total grows by exactly the series' growth, and
  each type's own total need not. A stored ``social_security`` sum borrows
  that factor. Before any calibration the build checks that the installed
  engine grows all four types and the sum by one national total, whichever
  of them the base stores, and that a stored sum equals the types the base
  stores, record by record; either failure refuses the build. The
  local-area line keeps per-column factors unless asked.
* A column whose series is a per-person rate or a price index gets the
  index's ratio directly.

It imposes no state or county target. State and county totals and shares
therefore move only through each household's composition in the targeted
cells (age and sex, and with ``marital_margin`` marital status), within the
year's ratio bounds: ``max_weight_ratio`` under Adam and under raking with
fixed bounds (by default no household's weight moves above 5 times its base
weight), or under the raking ladder the rung the year keeps, whose bounds
follow the year's cell growth and can pass 5 (the receipt's ``bounds``);
they are not re-targeted, and county rows still sum to their state by
construction because each household keeps its one county and state. The
local receipt for each
year records the drift (:func:`geography_share_drift`). Every projected year,
2026 and 2027 included, is a forecast from the 2024 base. This module adds no
county-level re-targeting.

A local frame mixes single-year ACS ages with CPS-coded donor ages (80 for
80-84, 85 for 85 and over), so aging bands every age the CPS way (80-84 to 80,
85 and over to 85) in a projection-only column of a slim aging frame; the
stored ``age`` column is unchanged.

**Memory.** For a base frame of S bytes in memory the national line holds at
most five full copies of the entity tables at once, inside
:func:`microcosm.frame.adapters.policyengine_us.multi_year_dataset` (the frame,
its export copy, the base-year dataset, the year's tables and the year's
dataset). The calibration result's frame shares the calibrated frame's tables
rather than copying them, and the result is released before that call. The
local line holds the same five plus the slim aging frame (only ids,
memberships, the age-sex cells and the factored columns), whose calibration
result shares its tables, then the frame, the year's frame and one entity
table during the write, and the frame plus the native reload during the
loader check.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from importlib.resources import files
from numbers import Integral
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build import cps_constants, pinned_inputs
from microcosm.build.cps_constants import A_MARITL_SS_AREA_STATUS
from microcosm.calibrate import (
    ADAM,
    AGING_METHODS,
    BOUNDS_LADDER,
    COUNT_FORM,
    DEFAULT_MARGIN_TOLERANCE,
    DEFAULT_MAX_ITERATIONS,
    DISTANCE_FORMS,
    MARITAL_AGE_BANDS,
    RAKING,
    RATIO_BOUNDS,
    CellPooling,
    ColumnGroup,
    DemographicProjection,
    SeriesProjection,
    age_band,
    cbo_marital_projection,
    cbo_population_projection,
    five_year_age_pooling,
    ssa_marital_projection,
    ssa_population_projection,
    static_aging,
    weight_shift,
)
from microcosm.calibrate.static_aging import (
    LADDER_BOX_MULTIPLIERS,
    LADDER_WIDE_BOUNDS,
)
from microcosm.data.contract import US_LOCAL_RELEASE_ID, US_NATIONAL_RELEASE_ID
from microcosm.data.us_stored_names import (
    build_tables,
    stored_layout,
    stored_tables,
)
from microcosm.frame import US_SCHEMA, Frame, SignedScale, WeightKind, Weights
from microcosm.frame.adapters.policyengine_us import (
    multi_year_dataset,
    series_provenance,
    uprating_series,
)
from microcosm.frame.materialize import (
    engine_tables,
    materialize_nullable_booleans_for_pytables,
    put_frame_table,
    read_frame_table,
)

#: A dataset key a release manifest can name an artifact by.
_DATASET_KEY = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
#: One line of a checksum ledger, as ``sha256sum`` writes it.
_LEDGER_LINE = re.compile(r"(?P<digest>[0-9a-f]{64}) [ *](?P<name>.+)")

#: The two lines a candidate can project, named by their base release.
NATIONAL_LINE = "national"
LOCAL_LINE = "local_area"
BASE_RELEASE_LINES: Mapping[str, str] = MappingProxyType(
    {US_NATIONAL_RELEASE_ID: NATIONAL_LINE, US_LOCAL_RELEASE_ID: LOCAL_LINE}
)
#: The local line's H5 layout, recorded as the candidate manifest's ``layout``.
LOCAL_LAYOUT = "fixed_nullable"
#: The artifact-metadata row a local base and each projected local year carry.
LOCAL_ARTIFACT_KIND = "calibrated_local_area_artifact"
LOCAL_BASE_METADATA: Mapping[str, str] = MappingProxyType(
    {
        "artifact_kind": LOCAL_ARTIFACT_KIND,
        "entity_hdf_format": LOCAL_LAYOUT,
        "household_weight_kind": WeightKind.CALIBRATED.value,
    }
)
#: Household geography columns a projection must carry unchanged.
GEOGRAPHY_COLUMNS = frozenset(
    {
        "state_fips",
        "state_code",
        "county_fips",
        "county_fips_2023",
        "congressional_district_geoid",
        "puma",
        "puma_geoid",
        "block_geoid",
        "tract_geoid",
        "place_fips",
        "sldu",
        "sldl",
        "cbsa_code",
        "zip_code",
        "ST",
        "PUMA",
    }
)
_GEOGRAPHY_PREFIXES = ("congressional_district_geoid__",)
#: Person attributes no factor may touch, besides every ``is_*`` flag and every
#: column whose name holds ``relationship``, ``occupation`` or ``industry``.
_PROTECTED_ATTRIBUTES = frozenset({"age", "is_female", "worked_last_year"})
#: The columns whose weighted household shares a local receipt reports, the
#: county column being the first of the two the household table has.
_SHARE_STATE_COLUMN = "state_fips"
_SHARE_COUNTY_COLUMNS = ("county_fips_2023", "county_fips")
#: The SSA cells (CPS ASEC age coding) and the projection-only column that
#: holds each person's banded age on the local line.
_SSA_AGE_TOP = 85
_SSA_AGE_BANDS = MappingProxyType({80: 84})
_AGE_CELL_COLUMN = "_ssa_age_cell"
_MARITAL_BAND_COLUMN = "_ssa_marital_band"
_MARITAL_COLUMN = "_ssa_marital_status"
#: The packaged pin of the two population files Chronicle registers raw-only
#: (PolicyEngine/chronicle#471): SSA's 2024 Trustees Report table
#: (``ssa-trustees-population-tr2024``) and CBO's January 2026 Social Security
#: area population (``cbo-ss-area-population-2026-01``). It names the
#: Chronicle commit, and for each registration its ids, its manifest's and
#: file's paths in a Chronicle checkout, and the file's SHA-256 and size, as
#: the manifests at that commit state them. ``chronicle_root`` reads both
#: files from a checkout through it (:func:`_chronicle_inputs`). It is package
#: data beside this module, not a resource of the US country package
#: (``microcosm/build/us/``), whose files that package must declare.
SS_AREA_POPULATION_PINS_RESOURCE = "us_ss_area_population_pins.json"
#: The pin's top-level fields, and the registrations it must name, by the
#: builder's key for each.
_PIN_TOP = ("schema_version", "repository", "commit", "registrations")
_PIN_KEYS = ("ssa", "cbo")
_PIN_FIELDS = (
    "source_id",
    "package_id",
    "registration_kind",
    "manifest_path",
    "file_key",
    "filename",
    "path",
    "sha256",
    "size_bytes",
    "vintage",
)


def load_ss_area_population_pins(data: bytes | None = None) -> Mapping[str, Any]:
    """The packaged Chronicle pin of the SSA and CBO population files.

    ``data`` is the pin's bytes; without it, the packaged resource is read.
    Refuses a pin without exactly its four top-level fields, schema 1 of
    PolicyEngine/chronicle, and the ``ssa`` and ``cbo`` registrations; a
    registration without exactly its fields, or with a field that is not
    nonempty text (``size_bytes`` aside); a digest or commit that is not
    lowercase hex of the right length; a size that is not a positive
    integer; or a path that is absolute or climbs out of the checkout. The
    result is read-only.
    """
    if data is None:
        data = (
            files("microcosm.build")
            .joinpath(SS_AREA_POPULATION_PINS_RESOURCE)
            .read_bytes()
        )
    pin = json.loads(data.decode("utf-8"))
    subject = SS_AREA_POPULATION_PINS_RESOURCE
    if not isinstance(pin, dict) or set(pin) != set(_PIN_TOP):
        raise ValueError(f"{subject} must have exactly {_PIN_TOP}")
    version = pin["schema_version"]
    if (
        type(version) is not int
        or version != 1
        or pin["repository"] != "PolicyEngine/chronicle"
    ):
        raise ValueError(f"{subject} must be schema 1 of PolicyEngine/chronicle")
    commit = pin["commit"]
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"{subject} must name a full Chronicle commit")
    registrations = pin["registrations"]
    if not isinstance(registrations, dict) or sorted(registrations) != sorted(
        _PIN_KEYS
    ):
        raise ValueError(f"{subject} must pin exactly {_PIN_KEYS}")
    checked = {}
    for key in _PIN_KEYS:
        entry = registrations[key]
        if not isinstance(entry, dict) or set(entry) != set(_PIN_FIELDS):
            raise ValueError(f"{subject}: {key} must have exactly {_PIN_FIELDS}")
        for field in _PIN_FIELDS:
            value = entry[field]
            if field != "size_bytes" and (not isinstance(value, str) or not value):
                raise ValueError(f"{subject}: {key}'s {field} must be nonempty text")
        if not _SHA256.match(entry["sha256"]):
            raise ValueError(f"{subject}: {key}'s sha256 must be 64 lowercase hex")
        size = entry["size_bytes"]
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"{subject}: {key}'s size_bytes must be positive")
        for field in ("manifest_path", "path"):
            relative = Path(entry[field])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(
                    f"{subject}: {key}'s {field} must stay in the checkout"
                )
        checked[key] = MappingProxyType(dict(entry))
    return MappingProxyType(
        {
            "repository": pin["repository"],
            "commit": pin["commit"],
            "registrations": MappingProxyType(checked),
        }
    )


_SS_AREA_POPULATION_PINS_BYTES = (
    files("microcosm.build").joinpath(SS_AREA_POPULATION_PINS_RESOURCE).read_bytes()
)
SS_AREA_POPULATION_PINS = load_ss_area_population_pins(_SS_AREA_POPULATION_PINS_BYTES)
#: The SHA-256 of the pin's bytes this module loaded. The runtime record
#: stores it, and a build stops if the packaged resource no longer has it
#: (:func:`_runtime_provenance`), so the record never attests a pin other
#: than the one the digests above came from.
SS_AREA_POPULATION_PINS_SHA256 = hashlib.sha256(
    _SS_AREA_POPULATION_PINS_BYTES
).hexdigest()
#: CBO's January 2026 Social Security area population projection, the
#: comparison baseline Microcosm pins apart from the model:
#: ``ss_area_population_2026-01.csv`` in US-CBO/cbo-data (commit 284a9566,
#: unchanged at c22d416f), as Chronicle registers it. The receipts do not
#: attest that the selected model's factor series were built from it: the
#: model's parameter metadata can cite several vintages without saying which
#: supplied a value. Its label, as Chronicle's manifest names it, and the
#: SHA-256 of its bytes, both from the pin. A receipt compares the weights'
#: growth with this file and no other: a file given as ``vintage_cbo_csv``,
#: else the one in a Chronicle checkout (``chronicle_root``), else, under the
#: CBO source, a ``cbo_csv`` whose ``cbo_sha256`` is this digest. A build
#: given none of them records the comparison as not made, with the reason.
CBO_JANUARY_2026_VINTAGE = SS_AREA_POPULATION_PINS["registrations"]["cbo"]["vintage"]
CBO_JANUARY_2026_SHA256 = SS_AREA_POPULATION_PINS["registrations"]["cbo"]["sha256"]
#: SSA's 2024 Trustees Report population table, as Chronicle registers it:
#: the file a build from a Chronicle checkout takes as ``ssa_csv``.
SSA_TR2024_SHA256 = SS_AREA_POPULATION_PINS["registrations"]["ssa"]["sha256"]
#: The Adam settings the builder's signature defaults to; raking takes neither.
_ADAM_DEFAULTS = MappingProxyType({"epochs": 300, "seed": 0})
#: The weight cap Adam and fixed-bounds raking take when none is given.
_DEFAULT_MAX_WEIGHT_RATIO = 5.0
#: The files the weights' age and sex cells can come from.
SSA_SOURCE = "ssa"
CBO_SOURCE = "cbo"
DEMOGRAPHIC_SOURCES = (SSA_SOURCE, CBO_SOURCE)
#: The ages at and above which composition is reported, by sex.
_COMPOSITION_AGES = (65, 85)
#: The ages at and above which widowed and never-married persons are counted.
_MARITAL_COUNT_AGES = (60, 65)
#: A person 65 or over lives with another generation when someone in their
#: household is at least this many years younger. US bases store no
#: relationship to the reference person, so generations are read from ages.
_GENERATION_GAP = 20
#: The Social Security benefit columns, one per type of benefit. PolicyEngine-US
#: grows all four by the one national Social Security total.
SOCIAL_SECURITY_COLUMNS = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
)
#: Columns that follow the Social Security total without being one of its
#: types: PolicyEngine-US's stored sum of the four, where a base keeps it.
#: Each takes the pooled factor and adds nothing to the pooled totals, so
#: before calibration the build checks that it equals, record by record, the
#: sum of the types the base stores (:func:`check_social_security_sums`).
SOCIAL_SECURITY_BORROWERS = ("social_security",)
#: The relative gap a stored Social Security sum may show, per record, from
#: the sum of the types the base stores, when every column is float64. A
#: float64 sum of four values rounds by at most about 3 * 2**-53 (3.3e-16) of
#: their magnitudes' sum, on each side of the comparison; 1e-12 leaves room
#: for a few more float64 steps on the stored values (an uprating, another
#: order of addition) and still refuses any gap above a millionth of a cent
#: on a $10,000 sum (1e-12 * $10,000 = $1e-8). A float32 column widens it to
#: four float32 machine epsilons (4 * 2**-23, about 4.8e-7), above the
#: 3 * 2**-24 (about 1.8e-7) a float32 sum of four values can round by.
SOCIAL_SECURITY_SUM_RELATIVE_TOLERANCE = 1e-12
#: How the Social Security columns are factored: ``"pooled"`` gives every
#: mapped column one factor, solved over their sum; ``"per_column"`` (legacy)
#: solves each column's own factor, as the builder did before.
POOLED_SOCIAL_SECURITY, PER_COLUMN_SOCIAL_SECURITY = "pooled", "per_column"
SOCIAL_SECURITY_FACTORS = (POOLED_SOCIAL_SECURITY, PER_COLUMN_SOCIAL_SECURITY)
#: Each line's Social Security factor when none is chosen. The national line
#: pools; the local-area line keeps the per-column factors, so a default local
#: rebuild keeps the County Files line's values.
DEFAULT_SOCIAL_SECURITY_FACTORS: Mapping[str, str] = MappingProxyType(
    {
        NATIONAL_LINE: POOLED_SOCIAL_SECURITY,
        LOCAL_LINE: PER_COLUMN_SOCIAL_SECURITY,
    }
)
_SOCIAL_SECURITY_GROUP = "social_security"
#: PyTables' own root attributes, which are not the artifact's.
_PYTABLES_ROOT_ATTRIBUTES = frozenset(
    {"CLASS", "PYTABLES_FORMAT_VERSION", "TITLE", "VERSION"}
)
#: float64's smallest normal value: a nonzero quotient below it rounds to 0
#: or keeps only some of its digits.
_TINY = float(np.finfo(np.float64).tiny)


def ungrouped_shared_series(
    mapping: Mapping[str, str],
    totals: Mapping[str, object],
    column_groups: Mapping[str, ColumnGroup],
) -> dict[str, list[str]]:
    """The national totals that more than one mapped column follows outside
    every column group, with those columns.

    Each such column still solves its own factor against the shared total.
    Grouping them (wages, taxable pensions and others), as Social Security
    is grouped, is a follow-up; each receipt lists what remains.
    """
    grouped = {
        column
        for group in column_groups.values()
        for column in (*group.columns, *group.borrowers)
    }
    shared: dict[str, list[str]] = {}
    for column, series in mapping.items():
        if series in totals and column not in grouped:
            shared.setdefault(series, []).append(column)
    return {
        series: sorted(columns)
        for series, columns in sorted(shared.items())
        if len(columns) > 1
    }


def social_security_series(base_year: int, *, system: Any) -> str:
    """The one national total the engine grows every declared Social
    Security column by.

    The whole declaration (:data:`SOCIAL_SECURITY_COLUMNS` and
    :data:`SOCIAL_SECURITY_BORROWERS`) is looked up under ``system``, not
    only the columns a base stores. Otherwise an engine that moved one type
    to another total would let a base storing that type and another type's
    twin pool the one type alone, while the twin kept a factor of its own.

    Raises:
        ValueError: If a declared column has no uprating series, follows an
            index, or follows a total the others do not, naming each
            column's series.
    """
    declared = (*SOCIAL_SECURITY_COLUMNS, *SOCIAL_SECURITY_BORROWERS)
    totals, _, followed = uprating_series(declared, (base_year,), system=system)
    names = {followed.get(column) for column in declared}
    if len(names) != 1 or None in names or not names <= set(totals):
        described = {
            column: (
                "no uprating series"
                if column not in followed
                else f"{followed[column]} (national total)"
                if followed[column] in totals
                else f"{followed[column]} (index)"
            )
            for column in declared
        }
        raise ValueError(
            "The pooled Social Security factor needs every declared Social "
            "Security column, stored in the base or not, to follow one "
            f"national total under the installed engine, which maps {described}. "
            "Pass social_security_factor='per_column', or revise "
            "SOCIAL_SECURITY_COLUMNS and SOCIAL_SECURITY_BORROWERS for this "
            "engine."
        )
    (series,) = names
    return series


def check_social_security_sums(
    frame: Frame, members: tuple[str, ...], sums: tuple[str, ...]
) -> None:
    """Refuse a stored Social Security sum that is not its members' sum.

    A sum borrows the members' pooled factor ``g * B / A``, so its weighted
    total grows by ``g`` times its own weighted-total ratio over the
    members' (``A_s / B_s`` over ``A / B``; no such ratio is defined when
    its base-year weighted total ``B_s`` is zero). A sum that holds exactly
    what the members hold grows by ``g``. One that also holds a type the base
    does not store takes a factor solved without that type, so it misses
    ``g``, up or down, unless its ratio happens to equal the members'. With
    retirement ``[100, 0]`` alone beside a sum ``[100, 100]`` and growth
    1.2, weights moving from ``[1, 1]`` to ``[2, 1]`` give the factor
    ``1.2 * 100 / 200 = 0.6``, and the sum's total falls from 200 to 180
    instead of growing to 240; weights moving to ``[1, 2]`` give
    ``1.2 * 100 / 100 = 1.2``, and it rises to 360. The check reads no
    weights, so it refuses such a sum whichever way the weights move.

    Each record's stored sum must equal the sum of ``members`` on that record
    to within :data:`SOCIAL_SECURITY_SUM_RELATIVE_TOLERANCE` of the larger of
    the stored sum's magnitude and the members' magnitudes summed (float64's
    rounding of the sum), plus each field's own storage rounding on that
    record: four machine epsilons of its column's dtype times its value
    there. A coarse column (float16, float32) widens the gap only by its own
    amounts, so a float16 type that holds 0 adds nothing (r2 of
    microcosm#1965: a zero float16 type let a float64 sum sit $70 off). A
    record whose members are all zero therefore needs a stored sum of
    exactly zero, and a non-finite
    sum never matches. A record whose stored sum and members are finite but
    whose magnitudes sum past float64's largest value (members of opposite
    signs near it can still sum to a finite value) is refused too: the
    tolerance of an infinite scale is infinite and would accept any stored
    value. The sum and its members must sit on one entity, so records pair
    one to one.

    Raises:
        ValueError: If a sum sits on another entity than a member, or any
            record's magnitudes sum past float64's range, or any record
            differs, naming the sum, the number of such records and the
            first of them.
    """
    for column in sums:
        entity = frame.column_entity(column)
        astray = {
            member: frame.column_entity(member)
            for member in members
            if frame.column_entity(member) != entity
        }
        if astray:
            raise ValueError(
                f"The stored {column!r} sits on {entity!r} but members {astray} "
                "do not, so its records cannot be checked against their sum."
            )
        table = frame.table(entity)
        stored = table[column].to_numpy(dtype=float)
        parts = [table[member].to_numpy(dtype=float) for member in members]
        # An overflow here is refused below, by name, so numpy need not warn.
        with np.errstate(over="ignore", invalid="ignore"):
            summed = np.sum(parts, axis=0)
            scale = np.maximum(np.abs(stored), np.sum(np.abs(parts), axis=0))
            gap = np.abs(stored - summed)
            # Each field's storage rounding, on its own amount on the record.
            rounding = sum(
                4 * _machine_epsilon(table[name].dtype) * np.abs(values)
                for name, values in zip(
                    (column, *members), (stored, *parts), strict=True
                )
            )
            allowed = SOCIAL_SECURITY_SUM_RELATIVE_TOLERANCE * scale + rounding
        # Finite amounts whose magnitudes sum past float64's largest value give
        # an infinite scale, and so an infinite tolerance that any stored value
        # meets: refuse such a record rather than compare it.
        unbounded = (
            np.isfinite(stored) & np.isfinite(parts).all(axis=0) & ~np.isfinite(scale)
        )
        if unbounded.any():
            first = int(np.flatnonzero(unbounded)[0])
            raise ValueError(
                f"The stored {column!r} cannot be checked against the sum of the "
                f"types the base stores, {list(members)}: on "
                f"{int(unbounded.sum())} of {unbounded.size} {entity} records the "
                "magnitudes of the sum and its types add up past float64's "
                "largest value, so no relative tolerance bounds their gap; the "
                f"first is row {first} ({column} {float(stored[first])!r}, the "
                f"types' sum {float(summed[first])!r}). Store amounts float64 can "
                "sum, or pass social_security_factor='per_column'."
            )
        differs = ~np.isfinite(stored) | ~np.isfinite(summed) | ~(gap <= allowed)
        if differs.any():
            first = int(np.flatnonzero(differs)[0])
            raise ValueError(
                f"The stored {column!r} borrows the pooled Social Security "
                "factor, so it must hold exactly the sum of the types the base "
                f"stores, {list(members)}, record by record; "
                f"{int(differs.sum())} of {differs.size} {entity} records differ "
                f"by more than a relative {SOCIAL_SECURITY_SUM_RELATIVE_TOLERANCE:.3g} "
                "plus each field's own storage rounding, the first at row "
                f"{first} ({column} {float(stored[first])!r}, the types' sum "
                f"{float(summed[first])!r}). A sum holding anything else, such as "
                "a type the base does not store, takes a factor solved without it "
                "and need not grow by the series: store every type it sums, drop "
                "it, or pass social_security_factor='per_column'."
            )


def _machine_epsilon(dtype: Any) -> float:
    """A floating column's machine epsilon; 0 for a column of exact numbers.

    A pandas masked dtype is read through its NumPy dtype.
    """
    dtype = getattr(dtype, "numpy_dtype", dtype)
    try:
        floating = np.issubdtype(dtype, np.floating)
    except TypeError:
        return 0.0
    return float(np.finfo(dtype).eps) if floating else 0.0


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def projection_years(
    base_year: int, end_year: int, years: Iterable[int] | None = None
) -> tuple[int, ...]:
    """The projected years a candidate writes, in ascending order.

    Without ``years``, every year after ``base_year`` through ``end_year``.
    With them, exactly those: a non-empty set of distinct integer years, each
    after ``base_year`` and no later than ``end_year``.
    """
    if years is None:
        return tuple(range(base_year + 1, end_year + 1))
    chosen = list(years)
    if (
        not chosen
        or any(not isinstance(y, Integral) or isinstance(y, bool) for y in chosen)
        or len(set(chosen)) != len(chosen)
        or any(not base_year < y <= end_year for y in chosen)
    ):
        raise ValueError(
            "years must be distinct integer years after base_year "
            f"{base_year} and no later than end_year {end_year}; got {chosen!r}"
        )
    return tuple(sorted(int(y) for y in chosen))


def _projected_name(year: int, line: str) -> str:
    if line == NATIONAL_LINE:
        return f"microcosm_us_{year}"
    if line == LOCAL_LINE:
        return f"microcosm_us_{year}_acs_local"
    raise ValueError(f"line must be {NATIONAL_LINE!r} or {LOCAL_LINE!r}; got {line!r}")


def annual_dataset_names(
    base_year: int,
    end_year: int,
    *,
    base_dataset: str | None = None,
    line: str = NATIONAL_LINE,
    years: Iterable[int] | None = None,
) -> dict[int, str]:
    """The dataset key of the base year and each projected year's H5.

    Each H5 is written as ``<key>.h5``. On the national line a projected year
    is ``microcosm_us_<year>``; on the local-area line it is
    ``microcosm_us_<year>_acs_local``. The base year is ``base_dataset``, the
    key of the base build's dataset: by default ``microcosm_us_<base year>``
    (national) or ``microcosm_us_<base year>_acs_local`` (local), or
    ``populace_us_<base year>`` for a national build the switch moved. It must
    be a lowercase dataset key that no projected year has. The projected years
    are :func:`projection_years` of ``years``.
    """
    projected = projection_years(base_year, end_year, years)
    names = {base_year: _projected_name(base_year, line)}
    names.update({year: _projected_name(year, line) for year in projected})
    base_key = names[base_year] if base_dataset is None else base_dataset
    taken = {
        _projected_name(year, line)
        for year in (*range(base_year + 1, end_year + 1), *projected)
    }
    if (
        not isinstance(base_key, str)
        or not _DATASET_KEY.fullmatch(base_key)
        or base_key in taken
    ):
        raise ValueError(
            "base_dataset must be the base build's dataset key (lowercase "
            f"letters, digits and underscores), not a projected year's; got "
            f"{base_dataset!r}"
        )
    names[base_year] = base_key
    return names


def _json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    temporary.replace(path)


def _check_pin(path: Path, expected: str) -> None:
    if len(expected) != 64 or _sha256(path) != expected:
        raise ValueError(f"SHA256 mismatch for {path}")


def _pinned_bytes(path: Path, expected: str, data: bytes | None = None) -> bytes:
    """``path``'s bytes, read once and checked against ``expected``.

    ``data``, when given, is the bytes already read once from ``path`` (from
    a Chronicle checkout, :func:`_chronicle_inputs`); they are checked
    instead, and the path is not read again here. The caller parses these
    bytes, never the path again, so a file changed between the check and the
    read cannot reach the build. The end-of-build recheck
    (:func:`_check_pin`) then confirms the path still holds them.
    """
    if len(expected) != 64:
        raise ValueError(f"SHA256 mismatch for {path}")
    if data is None:
        data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path}")
    return data


def _inside(path: Path, root: Path, label: str) -> None:
    """Refuse ``path`` unless it is a regular file, not a link, that resolves
    inside ``root`` (already resolved), whatever links its folders are."""
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path} must be a regular file, not a link")
    if not path.resolve().is_relative_to(root):
        raise ValueError(f"{label} {path} resolves outside the checkout {root}")


def _chronicle_inputs(root: Path) -> dict[str, dict[str, Any]]:
    """The SSA and CBO population files in a Chronicle checkout, checked
    against the packaged pin (:data:`SS_AREA_POPULATION_PINS`).

    For each pinned registration, the checkout's manifest must be a regular
    file, not a link, inside the checkout, with no key given twice. It must
    be that registration (its source and package ids, raw-only) and
    register exactly one file, with the pinned file name, vintage, size and
    SHA-256 (:data:`SSA_TR2024_SHA256` or :data:`CBO_JANUARY_2026_SHA256`).
    The file must be a regular file, not a link, inside the checkout, and
    the bytes read from it must have the pinned size and hash to the pinned
    digest. Both files are checked, whether or not the build then uses
    them, so a checkout that differs from the pin is refused even when
    explicit arguments stand in for all its files. Each file is read once,
    here: the build checks and parses these bytes for each argument the
    checkout supplies (:func:`_pinned_bytes`, :func:`_vintage_comparison`),
    never reading the path again before the end-of-build recheck. The
    checkout's own commit is not checked; the digests are.

    Returns, by key (``ssa``, ``cbo``), the file's path, its digest, its
    bytes and the registration record the candidate manifest stores.
    """
    if not root.is_dir():
        raise ValueError(f"chronicle_root {root} is not a directory")
    inside = root.resolve()
    inputs = {}
    for key in _PIN_KEYS:
        pin = SS_AREA_POPULATION_PINS["registrations"][key]
        manifest_path = root / pin["manifest_path"]
        if not manifest_path.exists() and not manifest_path.is_symlink():
            raise ValueError(
                f"{root} has no {pin['manifest_path']}; chronicle_root must be a "
                "checkout of PolicyEngine/chronicle at or after "
                f"{SS_AREA_POPULATION_PINS['commit']}"
            )
        _inside(manifest_path, inside, "the manifest")
        manifest, entries = pinned_inputs.manifest_files(
            manifest_path, unique_keys=True
        )
        expected = {
            field: pin[field]
            for field in ("source_id", "package_id", "registration_kind")
        }
        found = {field: manifest.get(field) for field in expected}
        if found != expected:
            raise ValueError(
                f"{manifest_path} registers {found}, not the pinned {expected}"
            )
        if list(entries) != [pin["file_key"]]:
            raise ValueError(
                f"{manifest_path} must register exactly one file, "
                f"{pin['file_key']!r}; it registers {sorted(entries)}"
            )
        entry = entries[pin["file_key"]]
        pinned = {
            field: pin[field]
            for field in ("filename", "vintage", "size_bytes", "sha256")
        }
        registered = {field: entry.get(field) for field in pinned}
        # 8.0 == 8 and True == 1 in Python: the size must be an integer.
        if registered != pinned or type(registered["size_bytes"]) is not int:
            raise ValueError(
                f"{manifest_path} registers {registered}, not the pinned {pinned}"
            )
        path = root / pin["path"]
        _inside(path, inside, "the file")
        if path.stat().st_size != pin["size_bytes"]:
            raise ValueError(
                f"{path} has {path.stat().st_size} bytes, not the pinned "
                f"{pin['size_bytes']}"
            )
        data = path.read_bytes()
        if len(data) != pin["size_bytes"]:
            raise ValueError(
                f"{path} gave {len(data)} bytes when read, not the pinned "
                f"{pin['size_bytes']}"
            )
        actual = hashlib.sha256(data).hexdigest()
        if actual != pin["sha256"]:
            raise ValueError(
                f"{path} has SHA-256 {actual}, not the pinned {pin['sha256']}"
            )
        inputs[key] = {
            "path": path,
            "sha256": pin["sha256"],
            "bytes": data,
            "record": {
                **expected,
                "manifest_path": pin["manifest_path"],
                "path": pin["path"],
                "sha256": pin["sha256"],
            },
        }
    return inputs


@dataclass(frozen=True)
class BaseBuild:
    """A base build read from its folder, its H5 checked against its manifest.

    ``build`` is the base build's ID (the candidate's ``parent_release``),
    ``dataset`` the H5's artifact key and ``file_name`` its bare file name.
    """

    release: str
    build: str
    line: str
    dataset: str
    file_name: str
    path: Path
    sha256: str


def _read_object(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(document, dict):
        raise ValueError(f"{path} is not a JSON object")
    return document


def read_base_build(
    build_dir: str | Path, artifact_root: str | Path | None = None
) -> BaseBuild:
    """Read a base build folder and authenticate its H5 against its manifest.

    Both manifests must name the same release and build, the release being
    the national or the local-area release. The dataset is the national
    build's ``default_datasets.national`` artifact, or the local build's one
    microdata artifact (a local build claims no default). Its path is a bare
    file name, found in the build folder or else in ``artifact_root`` (where
    the local release tool's package stage writes it). Its bytes must have
    the SHA-256 the release manifest records and, when the folder has a
    ``sha256sums.txt`` ledger, the digest the ledger lists for it. Nothing is
    written.
    """
    folder = Path(build_dir).expanduser().absolute()
    release_manifest = _read_object(folder / "release_manifest.json")
    build_manifest = _read_object(folder / "build_manifest.json")
    release = release_manifest.get("release")
    build = release_manifest.get("build")
    if release not in BASE_RELEASE_LINES or not (isinstance(build, str) and build):
        raise ValueError(
            f"{folder} is not a build of {US_NATIONAL_RELEASE_ID} or "
            f"{US_LOCAL_RELEASE_ID}: its release manifest names release "
            f"{release!r} and build {build!r}"
        )
    if (build_manifest.get("release"), build_manifest.get("build")) != (
        release,
        build,
    ):
        raise ValueError(
            f"{folder}/build_manifest.json does not name release {release} and "
            f"build {build}"
        )
    line = BASE_RELEASE_LINES[release]
    artifacts = release_manifest.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, Mapping) else {}
    defaults = release_manifest.get("default_datasets")
    if line == NATIONAL_LINE:
        key = defaults.get("national") if isinstance(defaults, Mapping) else None
        keys = [key] if isinstance(key, str) else []
    else:
        if defaults != {}:
            raise ValueError(
                f"local build {build} must claim no default dataset "
                f"(default_datasets {{}}); it has {defaults!r}"
            )
        keys = [
            name
            for name, entry in artifacts.items()
            if isinstance(entry, Mapping) and entry.get("kind") == "microdata"
        ]
    entry = artifacts.get(keys[0]) if len(keys) == 1 else None
    if not isinstance(entry, Mapping) or entry.get("kind") != "microdata":
        raise ValueError(
            f"base build {build} must declare one microdata dataset; found {keys!r}"
        )
    dataset = keys[0]
    file_name = entry.get("path")
    sha256 = entry.get("sha256")
    if (
        not isinstance(file_name, str)
        or not file_name
        or file_name in {".", ".."}
        or set(file_name) & {"/", "\\"}
    ):
        raise ValueError(
            f"base build {build}'s H5 path must be a bare file name, not {file_name!r}"
        )
    if not isinstance(sha256, str) or not _SHA256.fullmatch(sha256):
        raise ValueError(f"base build {build}'s H5 has no sha256 in its manifest")
    path = folder / file_name
    if not path.is_file() and artifact_root is not None:
        path = Path(artifact_root).expanduser().absolute() / file_name
    if not path.is_file():
        raise ValueError(
            f"{file_name} is not in {folder}"
            + (
                f" or in {Path(artifact_root).expanduser().absolute()}"
                if artifact_root is not None
                else ""
            )
            + "; pass --base-artifact-root, the directory that holds the base "
            "build's H5"
        )
    actual = _sha256(path)
    if actual != sha256:
        raise ValueError(
            f"{path} has sha256 {actual}, not the {sha256} base build {build}'s "
            "release manifest records; the base build's manifest and H5 do not "
            "match"
        )
    ledger = folder / "sha256sums.txt"
    if ledger.is_file():
        listed = []
        for line_text in ledger.read_text().splitlines():
            match = _LEDGER_LINE.fullmatch(line_text)
            if match is not None and match["name"] == file_name:
                listed.append(match["digest"])
        if listed != [sha256]:
            raise ValueError(
                f"{ledger} must list {file_name} once with sha256 {sha256}; "
                f"it lists {listed}"
            )
    return BaseBuild(
        release=release,
        build=build,
        line=line,
        dataset=dataset,
        file_name=file_name,
        path=path,
        sha256=sha256,
    )


def _model_provenance(*, source: Path, commit: str, version: str) -> dict:
    import policyengine_us

    source = source.resolve()
    if (
        not Path(policyengine_us.__file__)
        .resolve()
        .is_relative_to(source / "policyengine_us")
    ):
        raise ValueError("Imported policyengine_us does not come from model_source")
    actual_version = importlib.metadata.version("policyengine-us")
    if actual_version != version:
        raise ValueError(
            f"Model version mismatch: expected {version}, got {actual_version}"
        )

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(source), *args], text=True
        ).strip()

    head = git("rev-parse", "HEAD")
    if len(commit) != 40 or head != commit:
        raise ValueError(f"Model commit mismatch: expected {commit}, got {head}")
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("Model source must be a clean, committed checkout")
    files = {
        name: _sha256(source / name)
        for name in git(
            "ls-files", "--", "policyengine_us", "pyproject.toml", "uv.lock"
        ).splitlines()
        if (source / name).is_file()
    }
    digest = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "version": actual_version,
        "commit": head,
        "source": str(source),
        "source_tree_sha256": digest,
        "source_files": files,
    }


def _runtime_provenance() -> dict:
    # Hash the installed implementation, including solver/Frame helpers, rather
    # than inferring a source identity from an editable package version.
    import microcosm.calibrate
    import microcosm.frame

    sources = {}
    for package in (microcosm.calibrate, microcosm.frame):
        root = Path(package.__file__).resolve().parent
        sources.update(
            {
                f"{package.__name__}/{p.relative_to(root)}": _sha256(p)
                for p in sorted(root.rglob("*.py"))
            }
        )
    sources["annual_static_aging.py"] = _sha256(Path(__file__))
    # The A_MARITL mapping the marital margin and composition receipts read.
    sources["cps_constants.py"] = _sha256(Path(cps_constants.__file__))
    # The Chronicle pin that sets the population digests, and its reader.
    sources["pinned_inputs.py"] = _sha256(Path(pinned_inputs.__file__))
    current = hashlib.sha256(
        files("microcosm.build").joinpath(SS_AREA_POPULATION_PINS_RESOURCE).read_bytes()
    ).hexdigest()
    if current != SS_AREA_POPULATION_PINS_SHA256:
        raise ValueError(
            f"{SS_AREA_POPULATION_PINS_RESOURCE} has SHA-256 {current}, not the "
            f"{SS_AREA_POPULATION_PINS_SHA256} this builder loaded; it changed "
            "after the builder was imported, so start the build again"
        )
    sources[SS_AREA_POPULATION_PINS_RESOURCE] = current
    return {
        "source_sha256": sources,
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "policyengine-us",
                "policyengine-core",
                "spm-calculator",
                "microdf-python",
                "numpy",
                "pandas",
                "scipy",
                "torch",
                "tables",
                "microcosm-frame",
                "microcosm-calibrate",
                "microcosm-build",
            )
        },
    }


def _local_writer_sha256() -> str:
    """The local line's writer module, which the runtime record also pins."""
    from microcosm.build.us_runtime import h5_io

    return _sha256(Path(h5_io.__file__))


def _period(store: pd.HDFStore, year: int) -> None:
    if "/_time_period" not in store.keys():
        raise ValueError("Annual H5 must have explicit _time_period metadata")
    if not store.get_storer("_time_period").is_table:
        raise ValueError("Annual H5 requires table-format _time_period metadata")
    values = store["_time_period"]
    if (
        len(values) != 1
        or not isinstance(values.iloc[0], Integral)
        or values.iloc[0] != year
    ):
        raise ValueError(f"Annual H5 _time_period must be exactly {year}")


def _verify(path: Path, tables: Mapping[str, pd.DataFrame], year: int) -> dict:
    from policyengine_us.data import USSingleYearDataset

    native = USSingleYearDataset(file_path=str(path))
    if str(native.time_period) != str(year):
        raise ValueError(f"Native loader did not retain year {year}")
    with pd.HDFStore(path, "r") as store:
        _period(store, year)
        for entity, expected in tables.items():
            if not store.get_storer(entity).is_table:
                raise ValueError(
                    f"Annual native layout requires table-format storage for {entity}; "
                    "fixed-format nullable inputs need a separately certified contract"
                )
            if set(expected.columns) - set(store.get_storer(entity).table.colnames):
                raise ValueError(
                    f"Annual native layout requires direct HDF fields for {entity}; "
                    "packed value blocks need a separately certified contract"
                )
            actual = read_frame_table(store, entity)
            pd.testing.assert_frame_equal(
                actual, expected, check_dtype=False, check_exact=True
            )
            external = materialize_nullable_booleans_for_pytables(expected).table
            pd.testing.assert_frame_equal(
                getattr(native, entity), external, check_dtype=False, check_exact=True
            )
    return {"logical_tables": True, "native_loader": True, "time_period": year}


def _write_year(path: Path, tables: Mapping[str, pd.DataFrame], year: int) -> dict:
    """Write one national year and check it round-trips.

    The person table stores the four Social Security amounts under their
    ``_reported`` names (:func:`microcosm.data.us_stored_names.stored_tables`),
    and the round trip compares the file with the renamed tables.
    """
    tables = stored_tables(tables)
    temporary = path.with_suffix(".tmp.h5")
    with pd.HDFStore(temporary, "w") as store:
        for entity, table in tables.items():
            put_frame_table(
                store, entity, table, preferred_format="table", data_columns=True
            )
        store.put("_time_period", pd.Series([year]), format="table")
    receipt = _verify(temporary, tables, year)
    temporary.replace(path)
    return receipt


# --- The local-area line ----------------------------------------------------


def is_geography_column(column: str) -> bool:
    """Whether ``column`` is a geography column a projection carries unchanged."""
    return column in GEOGRAPHY_COLUMNS or column.startswith(_GEOGRAPHY_PREFIXES)


def _is_protected(column: str) -> bool:
    return (
        is_geography_column(column)
        or column in _PROTECTED_ATTRIBUTES
        or column.startswith("is_")
        or "relationship" in column
        or "occupation" in column
        or "industry" in column
    )


def refuse_protected_factors(columns: Iterable[str], *, what: str) -> None:
    """Refuse a factor on a geography column or a protected person attribute.

    Static aging changes weights and monetary amounts only; a factor on a
    geography code, age, relationship, work indicator, an ``is_*`` flag, or an
    industry or occupation column would change a carried attribute.
    """
    protected = sorted(column for column in columns if _is_protected(column))
    if protected:
        raise ValueError(
            f"{what} would scale {protected}, which the local projection must "
            "carry unchanged (geography and person attributes)"
        )


@dataclass(frozen=True)
class LocalBase:
    """A local base H5: its frame, its stored column order, its root attributes."""

    frame: Frame
    columns: dict[str, list[str]]
    root_attributes: dict[str, str]


def _attribute_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode()
    if isinstance(value, np.bytes_):
        return bytes(value).decode()
    if isinstance(value, str):
        return str(value)
    raise ValueError(f"root attribute value {value!r} is not text")


def local_root_attributes(store: pd.HDFStore) -> dict[str, str]:
    """The artifact's own root attributes (the block_v1 location attributes).

    PyTables' own attributes are left out; every other attribute must be text,
    as :func:`~microcosm.build.us_runtime.h5_io.write_nullable_us_h5` writes it.
    """
    attributes = store.get_node("/")._v_attrs
    return {
        name: _attribute_text(attributes[name])
        for name in sorted(attributes._v_attrnamesuser)
        if name not in _PYTABLES_ROOT_ATTRIBUTES
    }


def _stored_columns(store: pd.HDFStore, entity: str) -> list[str]:
    """A fixed-format table's column order, read without loading the table."""
    storer = store.get_storer(entity)
    if storer is None or storer.is_table:
        raise ValueError(
            f"a local base stores {entity} in the fixed nullable layout; this "
            "file does not"
        )
    return [_attribute_text(name) for name in store.get_node(f"/{entity}/axis0").read()]


def read_local_base(path: str | Path, base_year: int) -> LocalBase:
    """Read a local-area base H5 and check it is the local release's layout.

    The file must hold the six entity tables in fixed format, a table-format
    ``_time_period`` equal to ``base_year``, exactly the artifact-metadata row
    :data:`LOCAL_BASE_METADATA`, and no stored weight but ``household_weight``.
    """
    from microcosm.build.us_runtime.h5_io import (
        load_legacy_calibrated_us_h5,
        read_nullable_us_h5_metadata,
    )

    path = Path(path)
    metadata = read_nullable_us_h5_metadata(path)
    if metadata != dict(LOCAL_BASE_METADATA):
        raise ValueError(
            f"{path} is not a calibrated local-area artifact: its metadata row is "
            f"{metadata!r}, not {dict(LOCAL_BASE_METADATA)!r}"
        )
    with pd.HDFStore(path, "r") as store:
        _period(store, base_year)
        columns = {
            entity: _stored_columns(store, entity) for entity in US_SCHEMA.entities
        }
        root_attributes = local_root_attributes(store)
    stray = sorted(
        f"{entity}.{column}"
        for entity, names in columns.items()
        for column in names
        if column.endswith("_weight")
        and column.removesuffix("_weight") in US_SCHEMA.entities
        and (entity, column) != ("household", "household_weight")
    )
    if stray or "household_weight" not in columns["household"]:
        raise ValueError(
            f"{path} must store household_weight as its only weight; it stores "
            f"{stray or 'no household_weight'}"
        )
    frame = load_legacy_calibrated_us_h5(path)
    _require_positive_local_weights(frame.weights_for("household").values)
    return LocalBase(frame=frame, columns=columns, root_attributes=root_attributes)


def age_cells(age: pd.Series) -> np.ndarray:
    """Each person's SSA age cell: 80-84 pooled at 80, 85 and over at 85.

    Single-year ages and CPS-coded ages (80 meaning 80-84, 85 meaning 85 and
    over) land in the same cell. Ages must be whole, nonnegative numbers.
    """
    values = pd.to_numeric(age, errors="coerce").to_numpy(dtype=np.float64)
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or not np.array_equal(values, np.floor(values))
    ):
        raise ValueError("age must be a whole nonnegative number for every person")
    cells = np.minimum(values.astype(np.int64), _SSA_AGE_TOP)
    for lower, upper in _SSA_AGE_BANDS.items():
        cells[(cells >= lower) & (cells <= upper)] = lower
    return cells


def marital_cells(person: pd.DataFrame) -> dict[str, np.ndarray]:
    """Each person's SSA marital age band and status, from ``age`` and ``A_MARITL``.

    The band is the lower edge of the person's :data:`MARITAL_AGE_BANDS` band,
    taken from their SSA age cell (:func:`age_cells`), so CPS's code 80 (ages
    80-84) falls in the 75 band with SSA's ages 80-84. Persons under the first
    edge (15) get band -1 and status ``"under_15"``: they are outside the
    margin, and their ``A_MARITL`` is not read. Every other person's code must
    be one that :data:`A_MARITL_SS_AREA_STATUS` maps: CPS's codes 1-7, read
    in the Social Security area files' four statuses (separated counts as
    married).
    """
    if "A_MARITL" not in person:
        raise ValueError(
            "the marital margin needs the base's person A_MARITL column (CPS "
            "marital status), which this base does not store"
        )
    band = age_band(age_cells(person["age"]), MARITAL_AGE_BANDS)
    adult = band >= 0
    codes, known = _marital_codes(person["A_MARITL"])
    if not known[adult].all():
        bad = sorted({str(code) for code in person["A_MARITL"][adult & ~known]})
        raise ValueError(
            f"A_MARITL holds codes outside CPS's {sorted(A_MARITL_SS_AREA_STATUS)} "
            f"for persons aged 15 or over: {bad[:10]}"
        )
    status = np.full(len(person), "under_15", dtype=object)
    status[adult] = [A_MARITL_SS_AREA_STATUS[int(code)] for code in codes[adult]]
    return {_MARITAL_BAND_COLUMN: band, _MARITAL_COLUMN: status}


def _marital_codes(codes: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """``A_MARITL`` as floats (missing and non-numeric values NaN), and which
    of them :data:`A_MARITL_SS_AREA_STATUS` maps."""
    values = pd.to_numeric(codes, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )
    return values, np.isin(values, list(A_MARITL_SS_AREA_STATUS))


def aging_frame(frame: Frame, factored: Iterable[str]) -> Frame:
    """The slim frame static aging calibrates on the local line.

    It keeps each entity's id, the person memberships, ``is_female``, the
    banded age cell (:func:`age_cells`) and the columns that follow a series,
    with the base household weights. Static aging reads nothing else, so its
    weights and factors equal those of the full frame with banded ages.
    """
    schema = frame.schema
    wanted = set(factored)
    tables = {}
    for entity in frame.entities:
        table = frame.table(entity)
        keep = [schema.entity_id_column(entity)]
        if entity == schema.person_entity:
            keep += [schema.membership_column(group) for group in schema.group_entities]
            keep.append("is_female")
        keep += [c for c in table.columns if c in wanted and c not in keep]
        tables[entity] = table.loc[:, keep]
    tables[schema.person_entity][_AGE_CELL_COLUMN] = age_cells(frame.person["age"])
    return Frame(
        tables,
        schema,
        {
            "household": Weights(
                frame.weights_for("household").values, WeightKind.CALIBRATED
            )
        },
    )


def check_carried_columns(
    base: Frame,
    projected: Mapping[str, pd.DataFrame],
    *,
    factored: Iterable[str],
) -> None:
    """Refuse a projected year whose carried columns differ from the base's.

    Every entity keeps its rows and its columns in order (the household table
    adds ``household_weight``), and every column the year did not factor
    (ids, memberships, geography, person attributes) equals the base column
    exactly, values and dtype.
    """
    factored = set(factored)
    for entity in base.entities:
        expected = base.table(entity)
        actual = projected[entity]
        names = [c for c in actual.columns if c != f"{entity}_weight"]
        if names != list(expected.columns):
            raise ValueError(
                f"the projected {entity} table's columns differ from the base"
            )
        if len(actual) != len(expected):
            raise ValueError(f"the projected {entity} table has another row count")
        for column in expected.columns:
            if column in factored:
                continue
            try:
                pd.testing.assert_series_equal(
                    actual[column].reset_index(drop=True),
                    expected[column].reset_index(drop=True),
                    check_exact=True,
                )
            except AssertionError as error:
                raise ValueError(
                    f"the projected {entity}.{column} differs from the base: {error}"
                ) from error


def _receipt_quotient(
    numerator: float, denominator: float, *, over: str
) -> tuple[float | None, str | None]:
    """``numerator / denominator`` for a receipt, and why it is withheld.

    ``over`` names the denominator in the reason. The value is Python's own
    division of the two floats, so wherever the old receipt code divided the
    same two values it is that value bit for bit. It is ``None``, with the
    reason, where it would be wrong or would stop the year's receipt from
    being written: a numerator or denominator that is not finite (a sum past
    float64's largest value, whose quotient came out 0 or ``NaN``), a zero
    denominator (Python raised ``ZeroDivisionError``, numpy gave ``NaN``, and
    the quotient is undefined), a quotient past float64's largest value
    (``inf``, which the receipt's JSON refuses), or a nonzero quotient below
    float64's smallest normal value, which rounds to 0 or loses digits.
    """
    if not math.isfinite(numerator):
        return None, f"withheld: the value divided by {over} is not finite in float64"
    if not math.isfinite(denominator):
        return None, f"withheld: {over} is not finite in float64"
    if denominator == 0.0:
        return None, f"withheld: {over} is 0, so the quotient is undefined"
    value = numerator / denominator
    if not math.isfinite(value):
        return None, (
            f"withheld: the quotient by {over} is past float64's largest value"
        )
    if numerator != 0.0 and abs(value) < _TINY:
        return None, (
            f"withheld: the quotient by {over} is nonzero but below float64's "
            f"smallest normal value ({_TINY:.6g}), where it rounds to 0 or "
            "loses digits"
        )
    return value, None


def _receipt_finite(value: float, what: str) -> tuple[float | None, str | None]:
    """``value`` for a receipt, or ``None`` and why when it is not finite.

    A sum of finite counts or weights past float64's largest value is
    ``inf``, which the receipt's JSON refuses; ``what`` names it.
    """
    if math.isfinite(value):
        return value, None
    return None, f"withheld: {what} is not finite in float64"


def geography_share_drift(
    households: pd.DataFrame,
    base_weights: np.ndarray,
    projected_weights: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Each state's and county's weighted household share, base and projected.

    The county column is ``county_fips_2023`` when the household table has
    it, else ``county_fips``. Geography is carried unchanged, so only the
    weights differ. ``max_abs_share_change`` is the largest absolute change
    of one value's share.

    Raises:
        ValueError: When the weights are not one per household, either
            vector's total is not positive or not finite in float64 (a total
            past float64's largest value made every share 0 or ``NaN``), or
            a value's positive share is below float64's smallest normal
            value, where it rounds to 0 or loses digits.
    """
    base = np.asarray(base_weights, dtype=np.float64)
    year = np.asarray(projected_weights, dtype=np.float64)
    with np.errstate(over="ignore"):
        base_total, year_total = base.sum(), year.sum()
    if not (np.isfinite(base_total) and np.isfinite(year_total)):
        raise ValueError(
            "share drift needs household weights whose totals are finite in "
            f"float64; the base total is {base_total} and the year's {year_total}"
        )
    if (
        base_total <= 0
        or year_total <= 0
        or not len(base) == len(year) == len(households)
    ):
        raise ValueError("share drift needs one positive-mass weight per household")
    columns = [_SHARE_STATE_COLUMN] if _SHARE_STATE_COLUMN in households else []
    columns += [c for c in _SHARE_COUNTY_COLUMNS if c in households][:1]
    drift = {}
    for column in columns:
        codes = households[column].astype(str).to_numpy()
        shares = pd.DataFrame({"code": codes, "base": base, "projected": year})
        totals = shares.groupby("code", sort=True)[["base", "projected"]].sum()
        held = totals > 0.0
        totals["base"] /= base_total
        totals["projected"] /= year_total
        lost = (held & (totals < _TINY)).any(axis=1)
        if lost.any():
            named = sorted(str(code) for code in totals.index[lost.to_numpy()])
            raise ValueError(
                f"the weighted household share of {column} {named[:10]} is "
                "positive but below float64's smallest normal value "
                f"({_TINY:.6g}), where it rounds to 0 or loses digits"
            )
        change = (totals["projected"] - totals["base"]).abs()
        drift[column] = {
            "values": {
                str(code): {
                    "base_share": float(row.base),
                    "projected_share": float(row.projected),
                }
                for code, row in totals.iterrows()
            },
            "value_count": int(len(totals)),
            "max_abs_share_change": float(change.max()) if len(change) else 0.0,
        }
    return drift


def composition_diagnostics(
    frame: Frame, household_weights: np.ndarray
) -> dict[str, Any]:
    """Household composition, for each year's receipt.

    The age-sex cells target each group's weighted count (``persons``) in
    every build. The weights target none of the rest unless the build adds
    the marital margin. Its cells' targets then imply the marital statistics
    at 65 and over (the married shares and the widowed and never-married
    counts) and, at 60 and over, all but ages 60-64, which share the 55-64
    band, as closely as the year's fit meets those cells.

    Every share is over persons, each carrying their household's weight in
    ``household_weights``:

    * ``groups``: for persons 65 and over and 85 and over, by sex, their
      weighted count, the share living alone (a one-person household) and
      the share married (``A_MARITL`` codes 1, 2, 3 and 6, as
      :data:`A_MARITL_SS_AREA_STATUS` maps them), with
      ``married_share_unavailable``.
    * ``multigenerational_share_65_plus``: the share of persons 65 and over
      whose household holds someone at least :data:`_GENERATION_GAP` years
      younger.
    * ``mean_household_size``: persons per household, weighted by household.
    * ``marital_codes``: whether the base stores ``A_MARITL`` (``stored``)
      and, if it does, its ``coverage`` (the weighted share of persons whose
      code :data:`A_MARITL_SS_AREA_STATUS` maps), ``unmapped_persons`` (how
      many persons hold a code it does not map, a missing code included) and
      ``unmapped_codes`` (up to ten of those codes, as text); all three are
      ``None`` without the column.
    * ``marital_counts``: weighted widowed and never-married persons at 60
      and over and 65 and over, each age with ``unavailable``.
    * ``unavailable``: the reason for each other ``None`` value, keyed by its
      path (``groups.85_plus_male.living_alone_share``,
      ``mean_household_size``); empty on ordinary weights.

    A marital statistic (a group's married share, or an age's widowed and
    never-married counts) is ``None``, and its ``married_share_unavailable``
    or ``unavailable`` field gives the reason, when the base stores no
    ``A_MARITL`` or when any person in the statistic's population, whatever
    their weight, holds a code the mapping does not map. A statistic over the
    mapped codes alone would leave those persons out: with one married man of
    70 and an equally weighted man of 72 whose code is unknown, it would
    report half of men 65 and over married. Availability on that count turns
    on ages, sex and codes only, so a base's and a year's receipts agree on
    it.

    A share or mean is also ``None``, with its reason
    (:func:`_receipt_quotient`, :func:`_receipt_finite`), when its group has
    no weight (the group's count is then 0.0), or when the quotient is past
    float64's largest value or nonzero and below its smallest normal value;
    a share, count or mean is ``None`` when a weighted sum is past float64's
    largest value. A married share's reason is in
    ``married_share_unavailable`` (``None`` exactly when the share is
    given), and every other reason in the top-level ``unavailable``. On any
    other weights each value is the plain quotient or sum, bit for bit.

    CPS-coded ages (80 for 80-84, 85 for 85 and over) fall in the same groups
    as single ages.
    """
    schema = frame.schema
    person = frame.person
    ids = frame.table("household")[schema.entity_id_column("household")].to_numpy()
    membership = person[schema.membership_column("household")].to_numpy()
    order = np.argsort(ids, kind="stable")
    position = order[np.searchsorted(ids[order], membership)]
    if not np.array_equal(ids[position], membership):
        raise ValueError("every person must belong to a household row")
    weights = np.asarray(household_weights, dtype=np.float64)
    if weights.shape != ids.shape:
        raise ValueError("composition needs one weight per household")
    person_weight = weights[position]
    size = np.bincount(position, minlength=len(ids))
    alone = size[position] == 1
    age = pd.to_numeric(person["age"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(age).all():
        raise ValueError("composition needs a finite age for every person")
    female = person["is_female"].to_numpy(dtype=bool)
    youngest = np.full(len(ids), np.inf)
    np.minimum.at(youngest, position, age)
    other_generation = age - youngest[position] >= _GENERATION_GAP
    withheld: dict[str, str] = {}

    def kept(name: str, value: float | None, reason: str | None) -> float | None:
        """``value``, with ``reason`` recorded under ``name`` when withheld."""
        if reason is not None:
            withheld[name] = reason
        return value

    def weighted(mask: np.ndarray) -> float:
        # A sum past float64's largest value is withheld where it is used.
        with np.errstate(over="ignore"):
            return float(person_weight[mask].sum())

    def share(
        mask: np.ndarray, flag: np.ndarray, over: str
    ) -> tuple[float | None, str | None]:
        return _receipt_quotient(weighted(mask & flag), weighted(mask), over=over)

    status = None
    mapped = None
    marital_codes: dict[str, Any] = {
        "column": "A_MARITL",
        "stored": False,
        "coverage": None,
        "unmapped_persons": None,
        "unmapped_codes": None,
    }
    if "A_MARITL" in person:
        codes, mapped = _marital_codes(person["A_MARITL"])
        status = np.full(len(person), None, dtype=object)
        for code, label in A_MARITL_SS_AREA_STATUS.items():
            status[codes == code] = label
        unmapped_codes = sorted({str(code) for code in person["A_MARITL"][~mapped]})
        with np.errstate(over="ignore"):
            total = float(person_weight.sum())
        marital_codes.update(
            stored=True,
            coverage=kept(
                "marital_codes.coverage",
                *_receipt_quotient(
                    weighted(mapped), total, over="the weighted count of all persons"
                ),
            ),
            unmapped_persons=int((~mapped).sum()),
            unmapped_codes=unmapped_codes[:10],
        )

    def unavailable(population: np.ndarray) -> str | None:
        """Why a marital statistic over ``population`` is not computed."""
        if status is None:
            return "the base stores no A_MARITL (CPS marital status)"
        unmapped = int((population & ~mapped).sum())
        if unmapped == 0:
            return None
        return (
            f"{unmapped} of the {int(population.sum())} persons in this "
            f"population hold an A_MARITL code outside CPS's "
            f"{sorted(A_MARITL_SS_AREA_STATUS)}; a statistic over the mapped "
            "codes alone would leave them out"
        )

    groups = {}
    for lower in _COMPOSITION_AGES:
        for sex, is_female in (("female", True), ("male", False)):
            name = f"{lower}_plus_{sex}"
            chosen = (age >= lower) & (female == is_female)
            group = f"the weighted count of {sex} persons {lower} and over"
            married, reason = None, unavailable(chosen)
            if reason is None:
                married, reason = share(chosen, status == "married", group)
            groups[name] = {
                "persons": kept(
                    f"groups.{name}.persons", *_receipt_finite(weighted(chosen), group)
                ),
                "living_alone_share": kept(
                    f"groups.{name}.living_alone_share", *share(chosen, alone, group)
                ),
                "married_share": married,
                "married_share_unavailable": reason,
            }
    marital_counts = {}
    for lower in _MARITAL_COUNT_AGES:
        population = age >= lower
        reason = unavailable(population)
        marital_counts[f"{lower}_plus"] = {
            **{
                kind: None
                if reason is not None
                else kept(
                    f"marital_counts.{lower}_plus.{kind}",
                    *_receipt_finite(
                        weighted(population & (status == kind)),
                        f"the weighted count of {kind} persons {lower} and over",
                    ),
                )
                for kind in ("widowed", "never_married")
            },
            "unavailable": reason,
        }
    multigenerational = kept(
        "multigenerational_share_65_plus",
        *share(
            age >= 65, other_generation, "the weighted count of persons 65 and over"
        ),
    )
    with np.errstate(over="ignore"):
        household_persons = float((weights * size).sum())
        household_total = float(weights.sum())
    mean_household_size = kept(
        "mean_household_size",
        *_receipt_quotient(
            household_persons, household_total, over="the households' total weight"
        ),
    )
    return {
        "groups": groups,
        "multigenerational_share_65_plus": multigenerational,
        "mean_household_size": mean_household_size,
        "marital_codes": marital_codes,
        "marital_counts": marital_counts,
        "unavailable": withheld,
    }


def _ladder_pooling(
    demographics: DemographicProjection, age_column: str, base_year: int
) -> CellPooling | None:
    """Single ages below the CPS 80-84 band pooled into five-year bands.

    ``None`` when no five-year band holds two of the projection's ages.
    """
    first_band = min(_SSA_AGE_BANDS)
    ages = sorted(
        int(age)
        for age in demographics.for_year(base_year)[age_column].unique()
        if int(age) < first_band
    )
    bands: dict[int, int] = {}
    for age in ages:
        bands[age // 5] = bands.get(age // 5, 0) + 1
    if not any(count > 1 for count in bands.values()):
        return None
    return five_year_age_pooling(ages, column=age_column)


def _require_positive_local_weights(weights: np.ndarray) -> None:
    if not np.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("local household weights must be finite and strictly positive")


def projected_local_frame(tables: Mapping[str, pd.DataFrame], base: Frame) -> Frame:
    """A projected year's tables as a frame with calibrated household weights.

    Refuses weights that are not finite and strictly positive on every row.
    """
    tables = {entity: tables[entity] for entity in base.entities}
    household = tables["household"]
    weights = household["household_weight"].to_numpy(dtype=np.float64)
    _require_positive_local_weights(weights)
    tables["household"] = household.drop(columns="household_weight")
    return Frame(
        tables, base.schema, {"household": Weights(weights, WeightKind.CALIBRATED)}
    )


def write_local_year(
    frame: Frame,
    path: Path,
    year: int,
    *,
    root_attributes: Mapping[str, str],
    columns: Mapping[str, list[str]],
) -> dict:
    """Write one projected local year in the base's layout and check it.

    :func:`~microcosm.build.us_runtime.h5_io.write_nullable_us_h5` round-trips
    every table, the period, the metadata row and the root attributes before
    the file is moved into place; this then checks the stored column order
    against the base's and the stored root attributes against the base's.

    The person table stores the four Social Security amounts under their
    ``_reported`` names (:func:`microcosm.data.us_stored_names.stored_tables`),
    whichever names the base stored, so ``columns`` (the base's stored
    columns) is compared under those names.
    """
    from microcosm.build.us_runtime.h5_io import (
        read_nullable_us_h5_metadata,
        write_nullable_us_h5,
    )

    _require_positive_local_weights(frame.weights_for("household").values)
    person = frame.table("person")
    stored_person = stored_tables({"person": person})["person"]
    if stored_person is not person:
        frame = frame.replace_tables(person=stored_person)
    del person, stored_person
    write_nullable_us_h5(
        frame,
        path,
        period=year,
        artifact_kind=LOCAL_ARTIFACT_KIND,
        root_attributes=dict(root_attributes),
    )
    if read_nullable_us_h5_metadata(path) != dict(LOCAL_BASE_METADATA):
        raise ValueError(f"{path} does not carry the local metadata row")
    with pd.HDFStore(path, "r") as store:
        _period(store, year)
        stored = {entity: _stored_columns(store, entity) for entity in columns}
        stored_attributes = local_root_attributes(store)
    if stored != stored_layout(columns):
        raise ValueError(f"{path} does not keep the base's columns in order")
    if stored_attributes != dict(root_attributes):
        raise ValueError(f"{path} does not keep the base's root attributes")
    return {
        "logical_tables": True,
        "time_period": year,
        "layout": LOCAL_LAYOUT,
        "metadata_row": True,
        "root_attributes": True,
        "carried_columns": True,
    }


def _verify_native_local(path: Path, year: int, rows: Mapping[str, int]) -> bool:
    """The engine's own loader opens the projected local year at its year."""
    from policyengine_us.data import USSingleYearDataset

    native = USSingleYearDataset(file_path=str(path))
    if str(native.time_period) != str(year):
        raise ValueError(f"Native loader did not retain year {year}")
    for entity, count in rows.items():
        if len(getattr(native, entity)) != count:
            raise ValueError(f"Native loader read another {entity} row count")
    return True


# --- The build ----------------------------------------------------------------


def _factor_record(factors: Mapping[str, Any]) -> dict:
    return {
        column: {"positive": factor.positive, "negative": factor.negative}
        if isinstance(factor, SignedScale)
        else float(factor)
        for column, factor in factors.items()
    }


@dataclass(frozen=True)
class _VintageComparison:
    """The file the receipts compare the weights' growth with, or why none.

    ``path`` and ``projection`` are set together: the projection is parsed
    from the same bytes, read once, that were checked against
    ``required_sha256`` (the value of :data:`CBO_JANUARY_2026_SHA256` when
    the build started); otherwise both are ``None`` and ``reason`` says why
    the comparison is not made.
    """

    required_sha256: str
    path: Path | None = None
    projection: DemographicProjection | None = None
    reason: str | None = None

    def record(
        self, year: int, base_year: int
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """A receipt's ``factor_demographics`` for ``year``, and the reason
        for each of its ``None`` values, keyed by its field name.

        The population and its growth are withheld as
        :func:`_receipt_finite` and :func:`_receipt_quotient` say (a zero
        base-year population, for one); on any other counts the growth is
        the plain quotient, bit for bit.
        """
        record = {
            "vintage": CBO_JANUARY_2026_VINTAGE,
            "required_sha256": self.required_sha256,
            "compared": self.projection is not None,
        }
        if self.projection is None:
            return {**record, "reason": self.reason}, {}
        # A sum past float64's largest value is withheld, without a warning.
        with np.errstate(over="ignore"):
            population = float(self.projection.total(year))
            base_population = float(self.projection.total(base_year))
        reasons: dict[str, str] = {}
        values = {
            "population": _receipt_finite(
                population, f"the comparison file's population in {year}"
            ),
            "growth": _receipt_quotient(
                population,
                base_population,
                over=f"the comparison file's population in {base_year}",
            ),
        }
        for name, (_, reason) in values.items():
            if reason is not None:
                reasons[name] = reason
        return {
            **record,
            "path": str(self.path),
            "sha256": self.required_sha256,
            "source": self.projection.source,
            **{name: value for name, (value, _) in values.items()},
        }, reasons


def _vintage_comparison(
    *,
    demographic_source: str,
    cbo: Path | None,
    cbo_sha256: str | None,
    vintage: Path | None,
    vintage_bytes: bytes | None = None,
) -> tuple[_VintageComparison, Path | None, bytes | None]:
    """The file the receipts compare the weights' growth with, and its bytes.

    It is ``vintage`` (``vintage_cbo_csv``) when given, or else, under the
    CBO source, the weights' own file when its pinned digest is the January
    2026 one. Either way its bytes, read once, must hash to
    :data:`CBO_JANUARY_2026_SHA256`, whatever ``cbo_sha256`` says, or the
    build stops before parsing them. ``vintage_bytes``, when given, is the
    bytes already read once from ``vintage`` (from a Chronicle checkout);
    they are checked instead, and the path is not read again here. Returns
    the comparison, without its projection, the file's path and the checked
    bytes to parse (both
    ``None`` when no comparison is made). The caller parses those bytes,
    never the path again, so a file changed after the check cannot reach
    the receipts.
    """
    required = CBO_JANUARY_2026_SHA256
    if vintage is None and demographic_source == CBO_SOURCE and cbo_sha256 == required:
        vintage = cbo
    if vintage is None:
        if demographic_source == CBO_SOURCE:
            reason = (
                f"the weights' CBO file (SHA-256 {cbo_sha256}) is not CBO's "
                f"January 2026 Social Security area projection (SHA-256 "
                f"{required}), the pinned comparison baseline, and no "
                "vintage_cbo_csv was given"
            )
        else:
            reason = (
                "no vintage_cbo_csv was given, so the weights' growth is not "
                "compared with CBO's January 2026 Social Security area "
                "projection, the pinned comparison baseline"
            )
        return _VintageComparison(required_sha256=required, reason=reason), None, None
    data = vintage.read_bytes() if vintage_bytes is None else vintage_bytes
    digest = hashlib.sha256(data).hexdigest()
    if digest != required:
        raise ValueError(
            f"the vintage comparison file {vintage} has SHA-256 {digest}, not "
            f"{required}, the digest of CBO's January 2026 Social Security area "
            "projection (ss_area_population_2026-01.csv); the receipts compare "
            "the weights' growth with that file only"
        )
    return _VintageComparison(required_sha256=required), vintage, data


def _vintage_record(
    year: int,
    base_year: int,
    fit: pd.DataFrame,
    demographics: DemographicProjection,
    demographic_input: Mapping[str, str],
    comparison: _VintageComparison,
    provenance: dict,
) -> dict:
    """The population paths a year rests on, for its receipt.

    * ``demographic``: the file behind the weights' cells, its population in
      the year and its growth since the base year.
    * ``weights``: the weights' own growth since the base year, targeted
      (``sum(target) / sum(base)`` over the year's demographic cells) and
      achieved. Under the frame anchor each cell grows at the file's rate
      for that cell (a cell the file counts zero in both years keeps its
      count), so the targeted growth is the cells' growths averaged over the
      frame's age-sex mix and the file's growth the same growths averaged
      over the file's mix. A frame mix that matches the file's is enough
      for the two to agree, but not needed: when every cell grows at one
      rate they agree whatever the mix.
    * ``factor_demographics``: the comparison with CBO's January 2026 Social
      Security area population (``vintage`` ``cbo_2026_01``), the baseline
      Microcosm pins for this comparison. It does not attest that the
      selected model's factor series were built from that projection: the
      model's metadata does not say which vintage supplied its values (see
      ``aggregate``). ``compared`` says whether it was made; ``required_sha256``
      is the digest the file must have (:data:`CBO_JANUARY_2026_SHA256`).
      When it was made the record names the file (``path`` and ``sha256``,
      checked on the bytes the comparison was parsed from), its ``source``,
      its population in the year and its growth since the base year; when
      it was not, ``reason`` says why.
    * ``aggregate``: PolicyEngine-US's population series, which grows its own
      weights and divides totals for per-capita uprating, with the uprating
      chain and cited sources of each total. ``references`` lists what each
      chain parameter's metadata cites; the receipt does not say which
      vintage the series or the totals follow, and nothing states that the
      series is the population behind those totals.

    ``growth_ratio`` is the weights' targeted growth over the factor
    demographics' growth (``None`` when the comparison is not made, with
    ``factor_demographics.reason`` saying why): the gap between the
    population the weights grow by and the one behind the totals the factors
    follow, as far as the pinned baseline stands for that population.
    ``policyengine_us_growth_ratio`` compares the same growth with
    PolicyEngine-US's series, and ``population_ratio`` the levels of the
    weights' file and that series. Each records a gap; none removes one.

    Each population, growth and ratio is ``None`` when float64 cannot give
    it (:func:`_receipt_finite`, :func:`_receipt_quotient`): a zero
    denominator, as when the file counts nobody in the base year (its held
    cells then each keep the frame's count, since a held cell the file grows
    from zero stops the build earlier, in static aging's anchoring), a sum
    or quotient past float64's largest value, or a nonzero quotient
    below its smallest normal value. A ratio of a withheld growth is
    ``None`` too. ``unavailable`` gives the reason for each ``None``, keyed
    by its path (``demographic.growth``, ``growth_ratio``); it is empty
    when the comparison is made and nothing is withheld. On any other inputs
    each value is the plain quotient, bit for bit.
    """
    unavailable: dict[str, str] = {}

    def kept(name: str, value: float | None, reason: str | None) -> float | None:
        if reason is not None:
            unavailable[name] = reason
        return value

    def ratio(
        name: str,
        numerator: str,
        value: float | None,
        denominator: str,
        by: float | None,
    ) -> float | None:
        """``value / by``, withheld when either was withheld."""
        for path, part in ((numerator, value), (denominator, by)):
            if part is None:
                return kept(name, None, f"withheld: {path} is withheld")
        return kept(name, *_receipt_quotient(value, by, over=denominator))

    # A sum past float64's largest value is withheld below, without a warning.
    with np.errstate(over="ignore"):
        file_total = float(demographics.total(year))
        file_base = float(demographics.total(base_year))
        base = float(fit["base"].sum())
        targeted = float(fit["target"].sum())
        achieved = float(fit["achieved"].sum())
    series_total = float(provenance["population"][year])
    weights_base = f"the base-year weighted count of the {year} demographic cells"
    target_growth = kept(
        "weights.target_growth",
        *_receipt_quotient(targeted, base, over=weights_base),
    )
    achieved_growth = kept(
        "weights.achieved_growth",
        *_receipt_quotient(achieved, base, over=weights_base),
    )
    series_growth = kept(
        "aggregate.growth",
        *_receipt_quotient(
            series_total,
            float(provenance["population"][base_year]),
            over=f"PolicyEngine-US's population in {base_year}",
        ),
    )
    factor, factor_reasons = comparison.record(year, base_year)
    for name, reason in factor_reasons.items():
        unavailable[f"factor_demographics.{name}"] = reason
    record = {
        "demographic": {
            **demographic_input,
            "source": demographics.source,
            "population": kept(
                "demographic.population",
                *_receipt_finite(file_total, f"the file's population in {year}"),
            ),
            "growth": kept(
                "demographic.growth",
                *_receipt_quotient(
                    file_total, file_base, over=f"the file's population in {base_year}"
                ),
            ),
        },
        "weights": {
            "target_growth": target_growth,
            "achieved_growth": achieved_growth,
        },
        "factor_demographics": factor,
        "aggregate": {
            "population_series": provenance["population_series"],
            "population": kept(
                "aggregate.population",
                *_receipt_finite(
                    series_total, f"PolicyEngine-US's population in {year}"
                ),
            ),
            "growth": series_growth,
            "series": provenance["series"],
            "references": provenance["references"],
        },
        "growth_ratio": (
            ratio(
                "growth_ratio",
                "weights.target_growth",
                target_growth,
                "factor_demographics.growth",
                factor["growth"],
            )
            if factor["compared"]
            else kept(
                "growth_ratio",
                None,
                "the comparison with the factor demographics was not made; "
                "factor_demographics.reason says why",
            )
        ),
        "policyengine_us_growth_ratio": ratio(
            "policyengine_us_growth_ratio",
            "weights.target_growth",
            target_growth,
            "aggregate.growth",
            series_growth,
        ),
        "population_ratio": kept(
            "population_ratio",
            *_receipt_quotient(
                file_total,
                series_total,
                over=f"PolicyEngine-US's population in {year}",
            ),
        ),
    }
    record["unavailable"] = unavailable
    return record


def build_annual_static_aging(
    *,
    ssa_csv: str | Path | None = None,
    ssa_sha256: str | None = None,
    model_source: str | Path,
    model_commit: str,
    model_version: str,
    output_dir: str | Path,
    base_h5: str | Path | None = None,
    base_sha256: str | None = None,
    parent_release: str | None = None,
    base_year: int = 2024,
    end_year: int = 2035,
    epochs: int = 300,
    seed: int = 0,
    max_weight_ratio: float | None = None,
    aging_method: str = ADAM,
    min_weight_ratio: float | None = None,
    margin_tolerance: float | None = None,
    max_iterations: int | None = None,
    marital_margin: bool = False,
    social_security_factor: str | None = None,
    base_dataset: str | None = None,
    base_build_dir: str | Path | None = None,
    base_artifact_root: str | Path | None = None,
    years: Iterable[int] | None = None,
    distance_form: str | None = None,
    raking_bounds: str | None = None,
    demographic_source: str = SSA_SOURCE,
    cbo_csv: str | Path | None = None,
    cbo_sha256: str | None = None,
    vintage_cbo_csv: str | Path | None = None,
    chronicle_root: str | Path | None = None,
) -> dict:
    """Build a fresh local candidate, requiring explicit source and input pins.

    The base is either a build folder (``base_build_dir``, read by
    :func:`read_base_build`, which derives the base H5, its SHA-256, the base
    build's ID and its dataset key, and picks the line from the base build's
    release), or, for a national build only, the explicit ``base_h5``,
    ``base_sha256`` and ``parent_release``, which the caller attests;
    certification must independently verify that build's base SHA.
    ``base_dataset`` is the base build's dataset key, which the base year and
    the family keep (:func:`annual_dataset_names`). ``years`` picks the
    projected years (:func:`projection_years`).

    ``aging_method`` picks static aging's weight step. ``"adam"`` (default)
    runs ``calibrate`` with ``epochs``, ``seed`` and ``max_weight_ratio``
    (default 5) exactly as before. ``"raking"`` finds the weights nearest the
    base weights in KL distance that meet every target the year keeps (at
    the ladder's pooling rung, a pooled cell's target stands in for the
    single cells inside it) to ``margin_tolerance``,
    and fails the build when no such weights exist; ``epochs`` and ``seed``
    must stay at their defaults. ``distance_form`` (``"count"`` by default,
    or ``"mean"``) is the distance's unit. ``raking_bounds="ladder"`` (the
    default) sets each year's ratio bounds from its cell growth, pooling
    single ages into five-year bands, oldest first, when every rung at a
    step fails; ``"fixed"`` keeps each household's weight ratio in
    ``[min_weight_ratio, max_weight_ratio]`` (default ``[0, 5]``).
    ``marital_margin`` adds the demographic file's split of each 15-and-over
    age band and sex by marital status (:func:`marital_cells`) within the age
    and sex cells; the base must store ``A_MARITL``.
    ``social_security_factor="pooled"`` gives the mapped Social Security
    columns (:data:`SOCIAL_SECURITY_COLUMNS`) one shared factor that makes
    their summed weighted total grow by the national total's growth;
    ``"per_column"`` (legacy) solves each column's own factor. Unset, the
    national line pools and the local-area line keeps per-column factors
    (:data:`DEFAULT_SOCIAL_SECURITY_FACTORS`). Pooling refuses the build,
    before any calibration or output, unless the installed engine grows all
    four types and the ``social_security`` sum by one national total
    (:func:`social_security_series`), and unless a stored sum equals the
    types the base stores, record by record
    (:func:`check_social_security_sums`).

    ``demographic_source`` picks the file behind the weights' cells: SSA's
    Trustees Report table (``ssa_csv``, the default) or CBO's Social Security
    area population (``cbo_csv``, with its ``cbo_sha256``, which only the CBO
    source takes). Each receipt can compare the weights' growth since the
    base year with CBO's January 2026 Social Security area projection, the
    pinned comparison baseline (:func:`_vintage_record`).
    That file is ``vintage_cbo_csv`` when given; else, with
    ``chronicle_root``, the checkout's January 2026 file; else, under the
    CBO source, ``cbo_csv`` when ``cbo_sha256`` is the January 2026 digest.
    Its bytes must hash to
    :data:`CBO_JANUARY_2026_SHA256`, whatever ``cbo_sha256`` says: any other
    file is refused before it is parsed. Without such a file the receipts
    record the comparison as not made, with the reason.

    ``chronicle_root`` is a checkout of PolicyEngine/chronicle. The build
    then takes the files Chronicle registers (:func:`_chronicle_inputs`,
    checked against the packaged pin): SSA's 2024 Trustees Report table as
    ``ssa_csv`` with its pinned digest, unless ``ssa_csv`` and
    ``ssa_sha256`` are given; CBO's January 2026 file as
    ``vintage_cbo_csv``, unless that is given; and, under the CBO source,
    the same file as ``cbo_csv`` with its pinned digest, unless ``cbo_csv``
    and ``cbo_sha256`` are given. So a build from a checkout makes the
    comparison. The candidate manifest records which inputs came from which
    registration (``inputs.chronicle``). Without ``chronicle_root``,
    ``ssa_csv`` and ``ssa_sha256`` are required. The SSA, CBO and
    comparison files are each parsed only from bytes checked against their
    digests in the read that produced them, never from their paths again,
    so a file changed after the check cannot reach the weights or the
    receipts; each path the build used is hashed again at the end of the
    build. The checkout check reads each registered file once, and those
    bytes serve every argument the checkout supplies (under the CBO source,
    with neither ``cbo_csv`` nor ``vintage_cbo_csv`` given, the CBO file is
    both). A file given explicitly is read by its own reader, even when it
    is the checkout's file; without a checkout or ``vintage_cbo_csv``, a
    ``cbo_csv`` that serves the comparison is read a second time for it.

    Each year's receipt records the weight shift from the base weights, the
    distance over persons beside its lower bound, the skipped cells, the
    cells whose source counts zero in both years (each keeps the base count),
    the bounds rung under the ladder, household composition
    (:func:`composition_diagnostics`), state and county share drift, each
    column group's pooled factor (``column_groups``) and the national totals
    several columns still follow outside any group
    (``ungrouped_shared_series``). A
    complete candidate is not a certified release. Existing output
    directories are never reused, including failed attempts. A failure
    preserves its partial artifacts and status receipt.
    """
    output = Path(output_dir).resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to reuse output directory: {output}")
    if (
        any(
            not isinstance(y, Integral) or isinstance(y, bool)
            for y in (base_year, end_year)
        )
        or end_year <= base_year
    ):
        raise ValueError("end_year must be an integer after integer base_year")
    if aging_method not in AGING_METHODS:
        raise ValueError(
            f"aging_method must be one of {AGING_METHODS}, got {aging_method!r}"
        )
    if demographic_source not in DEMOGRAPHIC_SOURCES:
        raise ValueError(
            f"demographic_source must be one of {DEMOGRAPHIC_SOURCES}, got "
            f"{demographic_source!r}"
        )
    if (ssa_csv is None) != (ssa_sha256 is None):
        raise ValueError("ssa_csv and ssa_sha256 go together")
    if ssa_csv is None and chronicle_root is None:
        raise ValueError(
            "pass chronicle_root (a PolicyEngine/chronicle checkout), or ssa_csv "
            "with ssa_sha256"
        )
    if (cbo_csv is None) != (cbo_sha256 is None):
        raise ValueError("cbo_csv and cbo_sha256 go together")
    if demographic_source == CBO_SOURCE and cbo_csv is None and chronicle_root is None:
        raise ValueError(
            "demographic_source='cbo' needs cbo_csv and cbo_sha256, or chronicle_root"
        )
    if demographic_source != CBO_SOURCE and cbo_csv is not None:
        raise ValueError(
            "cbo_csv is the weights' file under demographic_source='cbo'; to "
            "compare the weights' growth with CBO's January 2026 projection, "
            "pass that file as vintage_cbo_csv"
        )
    if (
        social_security_factor is not None
        and social_security_factor not in SOCIAL_SECURITY_FACTORS
    ):
        raise ValueError(
            f"social_security_factor must be one of {SOCIAL_SECURITY_FACTORS}, "
            f"got {social_security_factor!r}"
        )
    if aging_method == RAKING:
        moved = sorted(
            name
            for name, value in (("epochs", epochs), ("seed", seed))
            if value != _ADAM_DEFAULTS[name]
        )
        if moved:
            raise ValueError(
                f"{', '.join(moved)} configure aging_method='adam'; raking "
                "takes margin_tolerance and max_iterations instead"
            )
        distance_form = COUNT_FORM if distance_form is None else distance_form
        if distance_form not in DISTANCE_FORMS:
            raise ValueError(
                f"distance_form must be one of {DISTANCE_FORMS}, got {distance_form!r}"
            )
        raking_bounds = BOUNDS_LADDER if raking_bounds is None else raking_bounds
        if raking_bounds not in RATIO_BOUNDS:
            raise ValueError(
                f"raking_bounds must be one of {RATIO_BOUNDS}, got {raking_bounds!r}"
            )
        if raking_bounds == BOUNDS_LADDER:
            fixed = [
                name
                for name, value in (
                    ("min_weight_ratio", min_weight_ratio),
                    ("max_weight_ratio", max_weight_ratio),
                )
                if value is not None
            ]
            if fixed:
                raise ValueError(
                    f"{', '.join(fixed)} set fixed bounds, but the bounds ladder "
                    "sets each year's own; pass raking_bounds='fixed' to use them"
                )
        elif max_weight_ratio is None:
            max_weight_ratio = _DEFAULT_MAX_WEIGHT_RATIO
        aging_options = {
            "method": RAKING,
            "max_weight_ratio": max_weight_ratio,
            "min_weight_ratio": min_weight_ratio,
            "margin_tolerance": margin_tolerance,
            "max_iterations": max_iterations,
            "distance_form": distance_form,
            "ratio_bounds": raking_bounds,
        }
    else:
        passed = [
            name
            for name, value in (
                ("min_weight_ratio", min_weight_ratio),
                ("margin_tolerance", margin_tolerance),
                ("max_iterations", max_iterations),
                ("distance_form", distance_form),
                ("raking_bounds", raking_bounds),
            )
            if value is not None
        ]
        if passed:
            raise ValueError(f"{', '.join(passed)} apply only to aging_method='raking'")
        if max_weight_ratio is None:
            max_weight_ratio = _DEFAULT_MAX_WEIGHT_RATIO
        aging_options = {
            "method": ADAM,
            "epochs": epochs,
            "seed": seed,
            "max_weight_ratio": max_weight_ratio,
            "anchor": "frame",
            "learning_rate": 0.02,
            "l2_lambda": 0.0,
        }
    explicit = (base_h5, base_sha256, parent_release, base_dataset)
    base_build: BaseBuild | None = None
    if base_build_dir is not None:
        if any(value is not None for value in explicit):
            raise ValueError(
                "a base build folder names its own H5, SHA-256, build and dataset; "
                "do not also pass base_h5, base_sha256, parent_release or "
                "base_dataset"
            )
        base_build = read_base_build(base_build_dir, base_artifact_root)
        base_h5, base_sha256 = base_build.path, base_build.sha256
        parent_release, base_dataset = base_build.build, base_build.dataset
        line = base_build.line
    else:
        if base_artifact_root is not None:
            raise ValueError("base_artifact_root needs base_build_dir")
        if base_h5 is None or base_sha256 is None or parent_release is None:
            raise ValueError(
                "name the base with base_build_dir, or (a national build only) "
                "with base_h5, base_sha256 and parent_release"
            )
        if isinstance(base_dataset, str) and base_dataset.endswith("_acs_local"):
            raise ValueError(
                "a local-area base needs its build folder (base_build_dir), so "
                "its H5 is checked against the build's manifest"
            )
        line = NATIONAL_LINE
    if not parent_release.strip():
        raise ValueError("parent_release must identify the pinned base release")
    projected = projection_years(base_year, end_year, years)
    names = annual_dataset_names(
        base_year, end_year, base_dataset=base_dataset, line=line, years=projected
    )
    local = line == LOCAL_LINE
    if social_security_factor is None:
        social_security_factor = DEFAULT_SOCIAL_SECURITY_FACTORS[line]
    # Hugging Face snapshot paths are .h5 symlinks to extensionless blobs.
    # Keep the logical suffix required by the native loader; hashing and reads
    # still follow the link to authenticate the actual bytes.
    base = Path(base_h5).expanduser().absolute()
    # Files taken from a Chronicle checkout, by the argument each stands in
    # for, recorded under the candidate manifest's inputs.chronicle; and,
    # by that argument, the bytes already read once from the checkout, which
    # the build checks and parses instead of reading the path again.
    chronicle_record = None
    checkout_bytes: dict[str, bytes] = {}
    if chronicle_root is not None:
        root = Path(chronicle_root).expanduser().absolute()
        registered = _chronicle_inputs(root)
        taken: dict[str, list[str]] = {}
        if ssa_csv is None:
            ssa_csv, ssa_sha256 = registered["ssa"]["path"], registered["ssa"]["sha256"]
            checkout_bytes["ssa_csv"] = registered["ssa"]["bytes"]
            taken.setdefault("ssa", []).append("ssa_csv")
        if demographic_source == CBO_SOURCE and cbo_csv is None:
            cbo_csv, cbo_sha256 = registered["cbo"]["path"], registered["cbo"]["sha256"]
            checkout_bytes["cbo_csv"] = registered["cbo"]["bytes"]
            taken.setdefault("cbo", []).append("cbo_csv")
        if vintage_cbo_csv is None:
            vintage_cbo_csv = registered["cbo"]["path"]
            checkout_bytes["vintage_cbo_csv"] = registered["cbo"]["bytes"]
            taken.setdefault("cbo", []).append("vintage_cbo_csv")
        chronicle_record = {
            "repository": SS_AREA_POPULATION_PINS["repository"],
            "pin_commit": SS_AREA_POPULATION_PINS["commit"],
            "root": str(root),
            "registrations": {
                key: {**registered[key]["record"], "used_as": arguments}
                for key, arguments in sorted(taken.items())
            },
        }
    ssa = Path(ssa_csv).expanduser().absolute()
    cbo = None if cbo_csv is None else Path(cbo_csv).expanduser().absolute()
    _check_pin(base, base_sha256)
    # The SSA and CBO files are read once (here, or from a checkout above)
    # and parsed from these checked bytes, never from their paths again.
    ssa_bytes = _pinned_bytes(ssa, ssa_sha256, checkout_bytes.get("ssa_csv"))
    cbo_bytes = (
        None
        if cbo is None
        else _pinned_bytes(cbo, cbo_sha256, checkout_bytes.get("cbo_csv"))
    )
    comparison, comparison_path, comparison_bytes = _vintage_comparison(
        demographic_source=demographic_source,
        cbo=cbo,
        cbo_sha256=cbo_sha256,
        vintage=None
        if vintage_cbo_csv is None
        else Path(vintage_cbo_csv).expanduser().absolute(),
        vintage_bytes=checkout_bytes.get("vintage_cbo_csv"),
    )
    model_kwargs = {
        "source": Path(model_source),
        "commit": model_commit,
        "version": model_version,
    }
    model = _model_provenance(**model_kwargs)
    base_runtime = _runtime_provenance()
    runtime = base_runtime
    if local:
        writer_sha256 = _local_writer_sha256()
        runtime = {
            **base_runtime,
            "source_sha256": {
                **base_runtime["source_sha256"],
                "us_runtime/h5_io.py": writer_sha256,
            },
        }
        local_base = read_local_base(base, base_year)
        frame = local_base.frame
        columns = local_base.columns
    else:
        local_base = None
        with pd.HDFStore(base, "r") as store:
            _period(store, base_year)
            tables = {
                entity: read_frame_table(store, entity) for entity in US_SCHEMA.entities
            }
        columns = {entity: list(table.columns) for entity, table in tables.items()}
        weights = tables["household"].pop("household_weight").to_numpy(dtype=float)
        if any(
            f"{entity}_weight" in table
            for entity in US_SCHEMA.entities
            for table in tables.values()
        ):
            raise ValueError("Base must store only household weights")
        frame = Frame(
            tables, US_SCHEMA, {"household": Weights(weights, WeightKind.CALIBRATED)}
        )
        base_tables = {
            entity: table.loc[:, columns[entity]]
            for entity, table in engine_tables(
                frame, weighted_entities=("household",)
            ).items()
        }
        _verify(base, base_tables, base_year)
        del tables, base_tables
        # The build code uses the build names of the four Social Security
        # amounts, whichever names the base stores them under.
        person = build_tables({"person": frame.table("person")})["person"]
        if person is not frame.table("person"):
            frame = frame.replace_tables(person=person)
        del person
    age_column = _AGE_CELL_COLUMN if local else "age"
    cell_options = {
        "age_top": _SSA_AGE_TOP,
        "age_bands": dict(_SSA_AGE_BANDS),
        "age_column": age_column,
    }
    if demographic_source == CBO_SOURCE:
        demographics = cbo_population_projection(
            io.BytesIO(cbo_bytes), label=cbo.name, **cell_options
        )
        demographic_input = {"path": str(cbo), "sha256": cbo_sha256}
    else:
        demographics = ssa_population_projection(
            io.BytesIO(ssa_bytes), label=ssa.name, **cell_options
        )
        demographic_input = {"path": str(ssa), "sha256": ssa_sha256}
    if comparison_path is not None:
        # The bytes checked against the January 2026 digest above.
        comparison = replace(
            comparison,
            path=comparison_path,
            projection=cbo_population_projection(
                io.BytesIO(comparison_bytes), label=comparison_path.name, **cell_options
            ),
        )
    for year in range(base_year, end_year + 1):
        demographics.for_year(year)
        if comparison.projection is not None:
            comparison.projection.for_year(year)
    pooling = None
    if aging_method == RAKING and raking_bounds == BOUNDS_LADDER:
        pooling = _ladder_pooling(demographics, age_column, base_year)
        if pooling is not None:
            aging_options["pooling"] = pooling
    cells = list(demographics.cells)
    known_cells = pd.MultiIndex.from_frame(demographics.for_year(base_year)[cells])
    if local:
        person_cells = pd.DataFrame(
            {
                _AGE_CELL_COLUMN: age_cells(frame.person["age"]),
                "is_female": frame.person["is_female"].to_numpy(),
            }
        )
    else:
        person_cells = frame.person[cells]
    observed_cells = pd.MultiIndex.from_frame(person_cells.drop_duplicates())
    if not observed_cells.isin(known_cells).all():
        raise ValueError(
            "Base demographic cells do not match the projection's age/sex coding"
        )
    del person_cells

    from policyengine_us import CountryTaxBenefitSystem

    system = CountryTaxBenefitSystem()
    totals, indices, mapping = uprating_series(
        [column for entity in frame.entities for column in frame.table(entity)],
        tuple(range(base_year, end_year + 1)),
        system=system,
    )
    provenance = series_provenance(
        totals, tuple(range(base_year, end_year + 1)), system=system
    )
    column_groups: dict[str, ColumnGroup] = {}
    if social_security_factor == POOLED_SOCIAL_SECURITY:
        # The whole declaration must follow one total before the stored
        # columns are picked from it.
        social_security_total = social_security_series(base_year, system=system)
        pooled = tuple(
            column for column in SOCIAL_SECURITY_COLUMNS if column in mapping
        )
        if pooled:
            borrowers = tuple(
                column for column in SOCIAL_SECURITY_BORROWERS if column in mapping
            )
            check_social_security_sums(frame, pooled, borrowers)
            column_groups[_SOCIAL_SECURITY_GROUP] = ColumnGroup(
                columns=pooled, borrowers=borrowers
            )
        else:
            # With no member stored there is no group, and so no check that
            # every column on the series is declared: refuse them here.
            followers = sorted(
                column
                for column, name in mapping.items()
                if name == social_security_total
            )
            if followers:
                raise ValueError(
                    f"Columns {followers} follow the Social Security total, but "
                    f"the base stores none of {list(SOCIAL_SECURITY_COLUMNS)}, "
                    "the columns the pooled factor is solved over. Declare them "
                    "as members or borrowers, or pass "
                    "social_security_factor='per_column'."
                )
    shared_series = ungrouped_shared_series(mapping, totals, column_groups)
    if local:
        refuse_protected_factors(mapping, what="the uprating map")
        aged_frame = aging_frame(frame, mapping)
    else:
        aged_frame = frame
    nested = ()
    if marital_margin:
        read_marital = (
            cbo_marital_projection
            if demographic_source == CBO_SOURCE
            else ssa_marital_projection
        )
        source_path, source_bytes = (
            (cbo, cbo_bytes) if demographic_source == CBO_SOURCE else (ssa, ssa_bytes)
        )
        marital = read_marital(
            io.BytesIO(source_bytes),
            label=source_path.name,
            band_column=_MARITAL_BAND_COLUMN,
            marital_column=_MARITAL_COLUMN,
        )
        for year in range(base_year, end_year + 1):
            marital.projection.for_year(year)
        # The marital columns go on the frame static aging reads, never on the
        # exported frame.
        aged_frame = aged_frame.with_columns("person", **marital_cells(frame.person))
        nested = (marital,)
    family = names[base_year]
    settings = {
        "base_year": base_year,
        "end_year": end_year,
        "age_top": _SSA_AGE_TOP,
        "age_bands": {str(lower): upper for lower, upper in _SSA_AGE_BANDS.items()},
        "epochs": epochs,
        "seed": seed,
        "max_weight_ratio": max_weight_ratio,
        "anchor": "frame",
        "learning_rate": 0.02,
        "l2_lambda": 0.0,
    }
    settings["aging_method"] = aging_method
    settings["demographic_source"] = demographic_source
    settings["social_security_factor"] = social_security_factor
    if column_groups:
        settings["column_groups"] = {
            name: {"columns": list(group.columns), "borrowers": list(group.borrowers)}
            for name, group in column_groups.items()
        }
    if aging_method == RAKING:
        for key in ("epochs", "seed", "learning_rate", "l2_lambda"):
            del settings[key]
        settings.update(
            distance="kl",
            distance_form=distance_form,
            raking_bounds=raking_bounds,
            margin_tolerance=(
                DEFAULT_MARGIN_TOLERANCE
                if margin_tolerance is None
                else margin_tolerance
            ),
            max_iterations=(
                DEFAULT_MAX_ITERATIONS if max_iterations is None else max_iterations
            ),
        )
        if raking_bounds == BOUNDS_LADDER:
            settings["min_weight_ratio"] = None
            settings["bounds_ladder"] = {
                "box_multipliers": list(LADDER_BOX_MULTIPLIERS),
                "wide_bounds": list(LADDER_WIDE_BOUNDS),
                "pooling": None
                if pooling is None
                else {
                    "column": pooling.column,
                    "groups": [list(group) for group in pooling.groups],
                },
            }
        else:
            settings["min_weight_ratio"] = (
                0.0 if min_weight_ratio is None else min_weight_ratio
            )
    if marital_margin:
        settings["marital_margin"] = {
            "age_bands": list(MARITAL_AGE_BANDS),
            "cps_marital_status": {
                str(code): status for code, status in A_MARITL_SS_AREA_STATUS.items()
            },
            "rule": (
                f"{'CBO' if demographic_source == CBO_SOURCE else 'SSA'} never "
                "married, married, widowed and divorced counts by age band and "
                "sex, each band and sex scaled to its age and sex targets; ages "
                "under 15 are outside the margin"
            ),
        }
    if years is not None or local:
        settings["years"] = list(projected)
    if local:
        settings["age_cells"] = (
            "age banded at aging time, 80-84 to 80 and 85 and over to 85; the "
            "stored age column is unchanged"
        )
    base_record = {
        "dataset": family,
        "year": base_year,
        "parent_release": parent_release,
        "path": str(base),
        "sha256": base_sha256,
    }
    if local:
        base_record["release"] = base_build.release
    rows = {entity: frame.n(entity) for entity in frame.entities}
    manifest = {
        "schema_version": 1,
        "kind": "us_annual_static_aging_candidate",
        "status": "complete",
        "base": base_record,
        "inputs": {
            "ssa": {"path": str(ssa), "sha256": ssa_sha256},
            **(
                {"cbo": {"path": str(cbo), "sha256": cbo_sha256}}
                if cbo is not None
                else {}
            ),
            **(
                {
                    "vintage_cbo": {
                        "path": str(comparison.path),
                        "sha256": comparison.required_sha256,
                    }
                }
                if comparison.path is not None
                else {}
            ),
            **({"chronicle": chronicle_record} if chronicle_record is not None else {}),
        },
        "model": model,
        "runtime": runtime,
        "settings": settings,
        "metadata": {
            "dataset_years": {
                family: {str(year): names[year] for year in sorted(names)}
            }
        },
        "artifacts": {},
    }
    if local:
        manifest["layout"] = LOCAL_LAYOUT
        manifest["artifacts"][family] = {
            "path": base_build.file_name,
            "sha256": base_sha256,
            "year": base_year,
            "rows": rows,
            "columns": columns,
            "source": "base_build",
        }
    written = list(projected) if local else [base_year, *projected]
    completed: list[int] = []
    output.mkdir(parents=True, exist_ok=False)
    _json(output / "build_status.json", {"status": "running", "completed_years": []})
    base_weights = frame.weights_for("household").values
    base_composition = composition_diagnostics(frame, base_weights)
    try:
        for year in written:
            name = names[year]
            path = output / f"{name}.h5"
            if year == base_year:
                shutil.copyfile(base, path)
                _check_pin(path, base_sha256)
                round_trip = {
                    "logical_tables": True,
                    "native_loader": True,
                    "time_period": year,
                }
                projection_receipt = None
            else:
                result = static_aging(
                    aged_frame,
                    base_year=base_year,
                    years=(year,),
                    demographics=demographics,
                    series=SeriesProjection(totals=totals, indices=indices),
                    column_series=mapping,
                    **aging_options,
                    **({"nested": nested} if nested else {}),
                    **({"column_groups": column_groups} if column_groups else {}),
                )
                projection = result.year(year)
                year_weights = projection.weights.values
                factors = dict(projection.factors)
                receipt = {
                    "year": year,
                    "base_year": base_year,
                    "column_series": mapping,
                    "totals": totals,
                    "indices": indices,
                    "factors": _factor_record(factors),
                    "demographic_fit": projection.demographic_fit.to_dict(
                        orient="records"
                    ),
                    "fraction_within_10pct": float(projection.fraction_within_10pct),
                    "weight_shift": weight_shift(
                        aged_frame.weights_for("household").values,
                        year_weights,
                        (projection.demographic_fit, *projection.nested_fit),
                    ).to_dict(),
                    "person_distance": None
                    if projection.person_distance is None
                    else projection.person_distance.to_dict(),
                    "skipped_cells": None
                    if projection.skipped_cells is None
                    else projection.skipped_cells.to_dict(orient="records"),
                    "zero_source_cells": None
                    if projection.zero_source_cells is None
                    else projection.zero_source_cells.to_dict(orient="records"),
                    "bounds": None
                    if projection.bounds is None
                    else projection.bounds.to_dict(),
                    "composition": {
                        "base": base_composition,
                        "projected": composition_diagnostics(frame, year_weights),
                    },
                    "vintages": _vintage_record(
                        year,
                        base_year,
                        projection.demographic_fit,
                        demographics,
                        demographic_input,
                        comparison,
                        provenance,
                    ),
                }
                if nested:
                    receipt["marital_fit"] = projection.nested_fit[0].to_dict(
                        orient="records"
                    )
                if projection.column_groups:
                    receipt["column_groups"] = [
                        group.to_dict() for group in projection.column_groups
                    ]
                receipt["ungrouped_shared_series"] = shared_series
                if aging_method == RAKING:
                    options = projection.calibration.options
                    receipt["raking"] = {
                        "iterations": options["iterations"],
                        "max_relative_error": options["max_relative_error"],
                    }
                # The calibration result's frame shares the calibrated frame's
                # tables (Frame.with_weights does not copy them); release the
                # result, and its constraint matrix, before the export copies
                # are made.
                del projection, result
                if local:
                    refuse_protected_factors(factors, what=f"the {year} factors")
                dataset = multi_year_dataset(
                    frame, base_year, {year: (year_weights, factors)}
                ).datasets[year]
                if local:
                    # The engine's dataset stores the four Social Security
                    # amounts under their ``_reported`` names; the checks and
                    # the frame use the build names.
                    projected_tables = build_tables(
                        {entity: getattr(dataset, entity) for entity in frame.entities}
                    )
                    del dataset
                    check_carried_columns(frame, projected_tables, factored=factors)
                    year_frame = projected_local_frame(projected_tables, frame)
                    del projected_tables
                    receipt["geography_shares"] = geography_share_drift(
                        frame.table("household"),
                        frame.weights_for("household").values,
                        year_frame.weights_for("household").values,
                    )
                    round_trip = write_local_year(
                        year_frame,
                        path,
                        year,
                        root_attributes=local_base.root_attributes,
                        columns=columns,
                    )
                    del year_frame
                    round_trip["native_loader"] = _verify_native_local(path, year, rows)
                else:
                    receipt["geography_shares"] = geography_share_drift(
                        frame.table("household"), base_weights, year_weights
                    )
                    projected_tables = {
                        entity: getattr(dataset, entity).loc[
                            :, stored_layout(columns)[entity]
                        ]
                        for entity in frame.entities
                    }
                    del dataset
                    round_trip = _write_year(path, projected_tables, year)
                    del projected_tables
                receipt_path = output / f"projection_{year}.json"
                _json(receipt_path, receipt)
                projection_receipt = {
                    "path": receipt_path.name,
                    "sha256": _sha256(receipt_path),
                }
                del receipt
            artifact = {
                "path": path.name,
                "sha256": _sha256(path),
                "year": year,
                "rows": rows,
                # The base year is the base's own bytes; a projected year
                # stores the four Social Security amounts as ``_reported``.
                "columns": columns if year == base_year else stored_layout(columns),
                "round_trip": round_trip,
            }
            if projection_receipt:
                artifact["projection_receipt"] = projection_receipt
            manifest["artifacts"][name] = artifact
            completed.append(year)
            _json(
                output / "build_status.json",
                {"status": "running", "completed_years": list(completed)},
            )
        _check_pin(base, base_sha256)
        _check_pin(ssa, ssa_sha256)
        if cbo is not None:
            _check_pin(cbo, cbo_sha256)
        if comparison.path is not None:
            _check_pin(comparison.path, comparison.required_sha256)
        if (
            _model_provenance(**model_kwargs) != model
            or _runtime_provenance() != base_runtime
            or (local and _local_writer_sha256() != writer_sha256)
        ):
            raise ValueError("Implementation or model source changed during the build")
        _json(
            output / "build_status.json",
            {"status": "complete", "completed_years": list(completed)},
        )
        # The manifest is the completion marker and is written last.
        _json(output / "annual_manifest.json", manifest)
    except BaseException as exc:
        _json(
            output / "build_status.json",
            {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "completed_years": list(completed),
            },
        )
        raise
    return manifest


def command_parser() -> argparse.ArgumentParser:
    """The command's arguments, which name :func:`build_annual_static_aging`'s."""
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in (
        "model-source",
        "model-commit",
        "model-version",
        "output-dir",
    ):
        parser.add_argument(f"--{argument}", required=True)
    parser.add_argument(
        "--chronicle-root",
        help=(
            "A checkout of PolicyEngine/chronicle. The build takes SSA's 2024 "
            "Trustees Report table (as --ssa-csv) and CBO's January 2026 Social "
            "Security area population (as --vintage-cbo-csv, and as --cbo-csv "
            "under --demographic-source cbo) from the files Chronicle registers, "
            "each checked against the pin Microcosm ships "
            f"({SS_AREA_POPULATION_PINS_RESOURCE}). An argument given "
            "explicitly takes precedence over the checkout's file."
        ),
    )
    parser.add_argument(
        "--ssa-csv",
        help=(
            "SSA's Trustees Report population table; needs --ssa-sha256. "
            "Required without --chronicle-root."
        ),
    )
    parser.add_argument("--ssa-sha256", help="The SHA-256 of --ssa-csv.")
    parser.add_argument(
        "--base-build-dir",
        help=(
            "The base build's folder (release_manifest.json, build_manifest.json "
            "and, if present, sha256sums.txt), from which the base H5, its "
            "SHA-256, the build and the dataset key are read; required for a "
            "build of microcosm-us-2024-local."
        ),
    )
    parser.add_argument(
        "--base-artifact-root",
        help=(
            "The directory holding the base build's H5 when it is not in "
            "--base-build-dir (the local release tool's package stage writes "
            "it beside releases/)."
        ),
    )
    parser.add_argument("--base-h5", help="National only, without --base-build-dir.")
    parser.add_argument(
        "--base-sha256", help="National only, without --base-build-dir."
    )
    parser.add_argument(
        "--parent-release", help="National only, without --base-build-dir."
    )
    parser.add_argument("--base-year", type=int, default=2024)
    parser.add_argument("--end-year", type=int, default=2035)
    parser.add_argument(
        "--years",
        type=int,
        nargs="+",
        help=(
            "Write exactly these projected years (after --base-year, no later "
            "than --end-year); default every year after --base-year through "
            "--end-year."
        ),
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-weight-ratio",
        type=float,
        help=(
            "The highest household weight ratio, for adam and for raking with "
            "--raking-bounds fixed (default 5)."
        ),
    )
    parser.add_argument(
        "--aging-method",
        choices=AGING_METHODS,
        default=ADAM,
        help=(
            "Static aging's weight step: adam (default, as before) or raking "
            "(the weights nearest the base weights that meet every target the "
            "year keeps to --margin-tolerance, or the year fails)."
        ),
    )
    parser.add_argument(
        "--min-weight-ratio",
        type=float,
        help=(
            "Raking with --raking-bounds fixed only: the lowest household "
            "weight ratio (default 0)."
        ),
    )
    parser.add_argument(
        "--distance-form",
        choices=DISTANCE_FORMS,
        help=(
            "Raking only: count (default) sums the KL distance over households; "
            "mean sums it over persons, so a household moves on its members' "
            "mean multiplier."
        ),
    )
    parser.add_argument(
        "--raking-bounds",
        choices=RATIO_BOUNDS,
        help=(
            "Raking only: ladder (default) sets each year's ratio bounds from "
            "its cell growth and pools single ages into five-year bands when "
            "every rung at a step fails; fixed uses --min-weight-ratio and "
            "--max-weight-ratio."
        ),
    )
    parser.add_argument(
        "--margin-tolerance",
        type=float,
        help="Raking only: the largest relative cell error (default 1e-9).",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        help="Raking only: the cap on Newton iterations (default 100).",
    )
    parser.add_argument(
        "--marital-margin",
        action="store_true",
        help=(
            "Add the selected demographic source's marital-status split within "
            "each 15-and-over age band and sex (needs A_MARITL in the base)."
        ),
    )
    parser.add_argument(
        "--demographic-source",
        choices=DEMOGRAPHIC_SOURCES,
        default=SSA_SOURCE,
        help=(
            "The file behind the weights' age and sex cells (and the marital "
            "margin): ssa (default, --ssa-csv) or cbo (--cbo-csv)."
        ),
    )
    parser.add_argument(
        "--cbo-csv",
        help=(
            "CBO's Social Security area population projection behind the "
            "weights' cells; with --demographic-source cbo only. Needs "
            "--cbo-sha256. Omit both to take CBO's January 2026 file from "
            "--chronicle-root."
        ),
    )
    parser.add_argument("--cbo-sha256", help="The SHA-256 of --cbo-csv.")
    parser.add_argument(
        "--vintage-cbo-csv",
        help=(
            "CBO's January 2026 Social Security area projection "
            "(ss_area_population_2026-01.csv), the pinned baseline each "
            "receipt compares the weights' growth with. "
            "Its SHA-256 must be the one Microcosm pins; any other file is "
            "refused. --chronicle-root supplies it unless this is given. "
            "Without either, under --demographic-source cbo, --cbo-csv serves "
            "when it is that file. Without any of them, the receipts record "
            "the comparison as not made."
        ),
    )
    parser.add_argument(
        "--social-security-factor",
        choices=SOCIAL_SECURITY_FACTORS,
        default=None,
        help=(
            "pooled: one factor for the Social Security columns, solved over "
            "their sum; per_column (legacy): each column's own factor. Default: "
            "pooled on the national line, per_column on the local-area line."
        ),
    )
    parser.add_argument(
        "--base-dataset",
        help=(
            "The base build's dataset key, which the base year and the family "
            "keep (default microcosm_us_<base year>; populace_us_2024 for a "
            "build the switch moved). Without --base-build-dir only."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    build_annual_static_aging(**vars(command_parser().parse_args(argv)))


if __name__ == "__main__":
    main()

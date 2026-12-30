"""Congressional-district geography-vintage translation for Ledger facts."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.ledger_cells import one_row_per_cell, restricting
from microcosm.calibrate.geography_constants import (
    US_STATE_FIPS_TO_NAME,
    US_STATE_FIPS_TO_POSTAL,
)

CURRENT_CONGRESSIONAL_DISTRICT_PREFIX = "5001900US"
CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE = "119th_congress"
#: The Congress whose plan ``CURRENT_CONGRESSIONAL_DISTRICT_PREFIX`` identifies,
#: as the Census Bureau's district names spell it.
CURRENT_CONGRESS_NAME = "119th Congress"
#: The packaged crosswalks onto the current plan, one for each source plan,
#: built from Census sources by
#: ``tools/build_us_congressional_district_vintage_crosswalk.py`` and shipped
#: under ``microcosm.build.us_runtime.data``. See each sibling
#: ``.provenance.json`` and ``CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK.md`` for
#: the exact source files and per-state population conservation. The national
#: location draw reads the 117th crosswalk (its digest is pinned there).
PACKAGED_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCES: Mapping[str, str] = (
    MappingProxyType(
        {
            "117th_congress": "congressional_district_vintage_crosswalk.csv",
            "118th_congress": "congressional_district_vintage_crosswalk_118_to_119.csv",
        }
    )
)
#: The plan of the district facts in the pinned US feed: the plan of the
#: Congress in office in the district file's tax year (the IRS SOI district
#: file for tax year 2023 is on the 118th Congress's plan). The default
#: crosswalk is the packaged crosswalk of this plan. A compile translates the
#: district facts of one plan and refuses a district fact of another plan, so
#: a feed on another plan passes that plan's crosswalk
#: (:func:`packaged_congressional_district_vintage_crosswalk_path`). The
#: location draw keeps the 117th plan's crosswalk, named by file and sha256.
DEFAULT_CONGRESSIONAL_DISTRICT_SOURCE_PLAN = "118th_congress"
DEFAULT_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCE = (
    PACKAGED_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCES[
        DEFAULT_CONGRESSIONAL_DISTRICT_SOURCE_PLAN
    ]
)
CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR = (
    "populace_congressional_district_vintage_crosswalk_sha256"
)
CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR = (
    "populace_congressional_district_vintage_target"
)
#: The key of a lineage contribution that names the other source facts of its
#: row: copies of one quantity at one source district, which count one time.
_COPIES_KEY = "also_given_by"

_CONGRESS_PLAN = re.compile(r"^(1\d\d)(?:st|nd|rd|th)_congress$")
_CONGRESS_PLAN_PREFIX = re.compile(r"^500(\d\d)00US$")


def _ordinal(number: int) -> str:
    suffix = "th"
    if not 11 <= number % 100 <= 13:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def congressional_district_plan_prefix(plan: str) -> str:
    """The geography-id prefix of a plan's districts.

    The Census Bureau writes a district id as summary level ``500``, the last
    two digits of the Congress, ``00US``, then the state and the district:
    ``5001800US0101`` is Alabama's district 1 in the 118th Congress's plan.
    """

    match = _CONGRESS_PLAN.fullmatch(plan)
    if match is None or plan != f"{_ordinal(int(match.group(1)))}_congress":
        raise ValueError(
            f"Unknown congressional-district plan {plan!r}; expected a plan id "
            "such as '118th_congress'."
        )
    return f"500{int(match.group(1)) - 100:02d}00US"


def congressional_district_plan_of_prefix(prefix: str) -> str:
    """The plan whose districts carry ``prefix``: ``5001800US`` is ``118th_congress``."""

    match = _CONGRESS_PLAN_PREFIX.fullmatch(prefix)
    if match is None:
        raise ValueError(
            f"{prefix!r} is not a congressional-district plan prefix such as "
            "'5001800US'."
        )
    return f"{_ordinal(100 + int(match.group(1)))}_congress"


def congressional_district_plan_prefix_of_id(geography_id: str) -> str | None:
    """The plan prefix of a district id (``5001800US0101`` gives ``5001800US``).

    ``None`` for an id that is not a district of any plan.
    """

    prefix, geoid = geography_id[:-4], geography_id[-4:]
    if _CONGRESS_PLAN_PREFIX.fullmatch(prefix) is None or not (
        len(geoid) == 4 and geoid.isdigit()
    ):
        return None
    return prefix


def packaged_congressional_district_vintage_crosswalk_path(source_plan: str) -> Path:
    """The packaged crosswalk from ``source_plan``'s districts onto the current plan."""

    resource = PACKAGED_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCES.get(
        source_plan
    )
    if resource is None:
        raise ValueError(
            "No packaged congressional-district crosswalk from the "
            f"{source_plan!r} plan; the package ships "
            f"{sorted(PACKAGED_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCES)}."
        )
    return Path(str(files("microcosm.build.us_runtime.data").joinpath(resource)))


def _packaged_source_plan(path: Path) -> str | None:
    for plan in PACKAGED_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCES:
        if path == packaged_congressional_district_vintage_crosswalk_path(plan):
            return plan
    return None


def load_congressional_district_vintage_crosswalk(path: str | Path) -> pd.DataFrame:
    """Load a CD-vintage crosswalk artifact from CSV, JSON, or JSONL.

    The source plan is read from the source district ids: every source
    district of one crosswalk is on one plan. The target districts are on the
    current plan. A packaged crosswalk is also held to the packaged contract
    (:func:`validate_packaged_congressional_district_vintage_crosswalk`).
    """

    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"CD vintage crosswalk artifact not found: {source}")
    if source.suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with source.open() as file:
            for line_number, line in enumerate(file, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid CD vintage crosswalk JSONL row {line_number}: "
                        f"{exc.msg}"
                    ) from exc
                if not isinstance(row, Mapping):
                    raise ValueError(
                        f"Invalid CD vintage crosswalk JSONL row {line_number}: "
                        f"expected object, got {type(row).__name__}."
                    )
                rows.append(dict(row))
        return _prepare_crosswalk(
            rows, target_prefix=CURRENT_CONGRESSIONAL_DISTRICT_PREFIX
        )
    if source.suffix == ".json":
        payload = json.loads(source.read_text())
        if not isinstance(payload, list):
            raise ValueError("CD vintage crosswalk JSON artifact must be an array.")
        return _prepare_crosswalk(
            payload, target_prefix=CURRENT_CONGRESSIONAL_DISTRICT_PREFIX
        )
    prepared = _prepare_crosswalk(
        pd.read_csv(source), target_prefix=CURRENT_CONGRESSIONAL_DISTRICT_PREFIX
    )
    packaged_plan = _packaged_source_plan(source)
    if packaged_plan is not None:
        validate_packaged_congressional_district_vintage_crosswalk(
            prepared, source_plan=packaged_plan
        )
    return prepared


def default_congressional_district_vintage_crosswalk_path() -> Path:
    """The packaged crosswalk of the pinned feed's district plan.

    That plan is :data:`DEFAULT_CONGRESSIONAL_DISTRICT_SOURCE_PLAN`.
    """

    return packaged_congressional_district_vintage_crosswalk_path(
        DEFAULT_CONGRESSIONAL_DISTRICT_SOURCE_PLAN
    )


def load_default_congressional_district_vintage_crosswalk() -> pd.DataFrame:
    """Load the packaged crosswalk of the pinned feed's district plan.

    Each packaged crosswalk is built by
    ``tools/build_us_congressional_district_vintage_crosswalk.py`` from the
    block -> congressional-district plan registry (the source plan and the
    119th plan on 2020 blocks, weighted by 2020 P.L. 94-171 block
    populations). Builds may still pass an explicit crosswalk path to
    override it.
    """

    return load_congressional_district_vintage_crosswalk(
        default_congressional_district_vintage_crosswalk_path()
    )


#: The jurisdictions at large on both plans of every packaged crosswalk
#: (one district in the 117th or the 118th Congress and in the 119th): AK,
#: DE, DC (delegate), ND, SD, VT, WY. Montana left this set in the 2020
#: apportionment (1 -> 2 seats from the 118th Congress), so it is at large on
#: the 117th plan only.
_BOTH_VINTAGE_AT_LARGE_STATE_FIPS = frozenset(
    {"02", "10", "11", "38", "46", "50", "56"}
)
_PACKAGED_CROSSWALK_DISTRICT_COUNT = 436

#: The Census Bureau numbers a non-voting delegate seat 98: the District of
#: Columbia's district is ``1198``. The packaged crosswalk, like every district
#: id in Microcosm, numbers each at-large seat ``00``. Chronicle's district
#: packages use the Census number since PolicyEngine/chronicle#451, so a
#: source fact at seat 98 is read at the seat 00 of its state (microcosm#1760).
CENSUS_DELEGATE_DISTRICT = "98"
AT_LARGE_DISTRICT = "00"


def _district_roster_by_state(geoids: pd.Series) -> dict[str, list[str]]:
    frame = pd.DataFrame(
        {"state": geoids.str[:2], "district": geoids.str[2:]}
    ).drop_duplicates()
    return {
        state: sorted(group["district"])
        for state, group in frame.groupby("state", sort=True)
    }


def validate_packaged_congressional_district_vintage_crosswalk(
    prepared: pd.DataFrame,
    *,
    source_plan: str | None = None,
) -> None:
    """Strict shape contract for a packaged Census-built crosswalk.

    The generic loader accepts any positive-mass crosswalk (external overrides
    may use e.g. ACS dollar proxies); the packaged artifact is held to the
    exact published redistricting geometry: 436 districts on each side across
    51 jurisdictions, contiguous district rosters, normalized weights that sum
    to 1 per source district alongside their 2020 population masses, and
    identity rows for the jurisdictions that were at-large in both vintages.
    ``source_plan``, when given, must be the plan of the source districts.
    """

    if "pair_population" not in prepared.columns:
        raise ValueError(
            "Packaged CD vintage crosswalk must carry the pair_population "
            "provenance column."
        )
    source_prefix = _crosswalk_source_prefix(prepared["source_geography_id"])
    if source_prefix is None:
        raise ValueError("Packaged CD vintage crosswalk has no rows.")
    if source_plan is not None and (
        congressional_district_plan_prefix(source_plan) != source_prefix
    ):
        raise ValueError(
            f"Packaged CD vintage crosswalk of the {source_plan} plan has source "
            f"districts on {congressional_district_plan_of_prefix(source_prefix)}."
        )
    source_geoids = prepared["source_geography_id"].str.removeprefix(source_prefix)
    target_geoids = prepared["target_geography_id"].str.removeprefix(
        CURRENT_CONGRESSIONAL_DISTRICT_PREFIX
    )
    for label, geoids in (("source", source_geoids), ("target", target_geoids)):
        count = geoids.nunique()
        if count != _PACKAGED_CROSSWALK_DISTRICT_COUNT:
            raise ValueError(
                f"Packaged CD vintage crosswalk must cover exactly "
                f"{_PACKAGED_CROSSWALK_DISTRICT_COUNT} {label} districts, "
                f"found {count}."
            )
        rosters = _district_roster_by_state(geoids)
        if len(rosters) != 51:
            raise ValueError(
                f"Packaged CD vintage crosswalk must cover 51 {label} "
                f"jurisdictions, found {len(rosters)}."
            )
        for state, districts in rosters.items():
            expected = (
                ["00"]
                if districts == ["00"]
                else [f"{number:02d}" for number in range(1, len(districts) + 1)]
            )
            if districts != expected:
                raise ValueError(
                    f"Packaged CD vintage crosswalk {label} districts for "
                    f"state {state} are not a contiguous roster: {districts}."
                )
    weights = prepared["weight"].to_numpy(dtype=np.float64)
    if (weights <= 0.0).any() or (weights > 1.0).any():
        raise ValueError("Packaged CD vintage crosswalk weights must lie in (0, 1].")
    source_sums = prepared.groupby("source_geography_id")["weight"].sum()
    off = source_sums[(source_sums - 1.0).abs() > 1e-9]
    if len(off):
        raise ValueError(
            "Packaged CD vintage crosswalk weights must sum to 1 per source "
            f"district; offenders: {off.head(5).to_dict()}."
        )
    at_large_sources = source_geoids.str[:2].isin(_BOTH_VINTAGE_AT_LARGE_STATE_FIPS)
    identity = prepared.loc[at_large_sources]
    identity_states = set(source_geoids.loc[at_large_sources].str[:2])
    if identity_states != set(_BOTH_VINTAGE_AT_LARGE_STATE_FIPS):
        raise ValueError(
            "Packaged CD vintage crosswalk is missing both-vintage at-large "
            f"jurisdictions: {sorted(_BOTH_VINTAGE_AT_LARGE_STATE_FIPS - identity_states)}."
        )
    non_identity = identity[
        (identity["weight"] != 1.0)
        | (
            identity["source_geography_id"].str[-4:]
            != identity["target_geography_id"].str[-4:]
        )
    ]
    if len(non_identity):
        raise ValueError(
            "Both-vintage at-large jurisdictions must map identically with "
            f"weight 1.0; offenders: {non_identity.head(5).to_dict('records')}."
        )


def translate_congressional_district_facts_to_current_vintage(
    facts: Iterable[Mapping[str, Any]],
    crosswalk: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    source_prefix: str | None = None,
    target_prefix: str = CURRENT_CONGRESSIONAL_DISTRICT_PREFIX,
    target_vintage: str = CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
    crosswalk_basis: str = "population",
) -> tuple[dict[str, Any], ...]:
    """Translate old-vintage CD Ledger facts onto current CD geography.

    The crosswalk is a proportional source-to-target table. It may split one
    source district across multiple current districts, and it may merge several
    source districts into one current district. Derived pieces are therefore
    aggregated before returning so downstream target compilation sees one fact
    per current geography/measure slice.

    The crosswalk's source districts are on one plan, and ``source_prefix``
    defaults to that plan's prefix. A district fact on another plan is
    refused: one call translates the district facts of one plan.

    A slice is one quantity, whatever way a source row writes a dimension
    that restricts nothing: a row that states ``income_range=all`` and a row
    that leaves the dimension out add into one fact. Two facts of one
    quantity at one district would reach the target compile as one target
    shape, and it would keep one of them (review of microcosm#1791).

    A source district counts one time. The rows of one quantity at one
    source district are one row (:func:`microcosm.build.ledger_cells.one_row_per_cell`):
    rows that give one value are copies, and the translated fact names the
    copies of the row that it adds; rows that give different values refuse
    the compile. Before, the translation added each of them, so a copy of a
    row under a second fact id gave its district two times the value, and a
    published total of the file hid it (review of microcosm#1791).

    Raises:
        LedgerRowConflictError: If the rows of one quantity at one source
            district give different values.
    """

    prepared_crosswalk = _prepare_crosswalk(
        crosswalk,
        source_prefix=source_prefix,
        target_prefix=target_prefix,
    )
    if source_prefix is None:
        source_prefix = _crosswalk_source_prefix(
            prepared_crosswalk["source_geography_id"]
        )
    materialized_facts = tuple(facts)
    if source_prefix is not None:
        materialized_facts = _with_state_total_proxy_source_districts(
            materialized_facts,
            prepared_crosswalk=prepared_crosswalk,
            source_prefix=source_prefix,
        )
    rows_by_source = {
        source_id: source_rows
        for source_id, source_rows in prepared_crosswalk.groupby(
            "source_geography_id", sort=False
        )
    }
    passthrough: list[dict[str, Any]] = []
    source_rows_read: list[_SourceDistrictRow] = []
    period_types: dict[tuple[str, ...], str] = {}
    for fact in materialized_facts:
        geography = _mapping_at(fact, "geography")
        geography_id = str(geography.get("id") or "")
        geography_level = str(geography.get("level") or "")
        if geography_level != "congressional_district":
            passthrough.append(copy.deepcopy(dict(fact)))
            continue
        if geography_id.startswith(target_prefix):
            passthrough.append(copy.deepcopy(dict(fact)))
            continue
        if source_prefix is None or not geography_id.startswith(source_prefix):
            raise ValueError(
                _unsupported_district_message(
                    geography_id,
                    source_prefix=source_prefix,
                    target_prefix=target_prefix,
                )
            )
        crosswalk_id = crosswalk_source_geography_id(
            geography_id, source_prefix=source_prefix
        )
        if crosswalk_id not in rows_by_source:
            raise ValueError(
                f"CD vintage crosswalk is missing source geography {geography_id!r}."
            )
        # Check before duplicate collapse or addition. The translation key
        # also determines published ids, so leave its serialization intact.
        quantity = _translated_quantity_key(fact, target_geography_id="")
        period_type = _str_at(fact, "period", "type")
        previous = period_types.setdefault(quantity, period_type)
        if previous != period_type:
            raise ValueError(
                f"Mixed period types for {_source_record_id(fact)}: "
                f"{previous!r} and {period_type!r}"
            )
        source_rows_read.append(
            _SourceDistrictRow(
                fact=fact,
                geography_id=geography_id,
                crosswalk_id=crosswalk_id,
                value=_required_numeric_value(fact),
            )
        )
    translated: dict[tuple[str, ...], dict[str, Any]] = {}
    # The keys of each quantity at each current district: one key, or one for
    # each way that its source rows write a dimension that restricts nothing.
    spellings: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    # One row for each quantity at each source district, so the sums below
    # count a source district one time.
    for source_row, copies in one_row_per_cell(
        source_rows_read,
        cell=lambda row: (
            row.crosswalk_id,
            *_translated_quantity_key(row.fact, target_geography_id=""),
        ),
        row_id=lambda row: _source_record_id(row.fact),
        value=lambda row: row.value,
        step="the congressional district crosswalk (one quantity at one source district)",
    ):
        fact = source_row.fact
        for row in rows_by_source[source_row.crosswalk_id].to_dict("records"):
            target_geography_id = str(row["target_geography_id"])
            share = float(row["share"])
            key = _translated_fact_key(
                fact,
                target_geography_id=target_geography_id,
            )
            target_fact = translated.get(key)
            if target_fact is None:
                target_fact = _translated_fact_shell(
                    fact,
                    source_geography_id=source_row.geography_id,
                    target_geography_id=target_geography_id,
                    target_vintage=target_vintage,
                    crosswalk_basis=crosswalk_basis,
                    key=key,
                )
                translated[key] = target_fact
                spellings.setdefault(
                    _translated_quantity_key(
                        fact, target_geography_id=target_geography_id
                    ),
                    [],
                ).append(key)
            target_fact["value"] = (
                _numeric_value(target_fact) + source_row.value * share
            )
            _append_lineage_contribution(
                target_fact,
                source_fact=fact,
                source_geography_id=source_row.geography_id,
                target_geography_id=target_geography_id,
                share=share,
                crosswalk_basis=crosswalk_basis,
                copies=tuple(_source_record_id(copy_.fact) for copy_ in copies),
            )
    return tuple(
        [
            *passthrough,
            *(
                _one_fact_of_a_quantity([translated[key] for key in sorted(keys)])
                for keys in spellings.values()
            ),
        ]
    )


def _unsupported_district_message(
    geography_id: str, *, source_prefix: str | None, target_prefix: str
) -> str:
    message = f"Unsupported congressional-district geography id {geography_id!r}"
    fact_prefix = congressional_district_plan_prefix_of_id(geography_id)
    if fact_prefix is None:
        expected = " or ".join(
            repr(prefix) for prefix in (source_prefix, target_prefix) if prefix
        )
        return f"{message}; expected {expected}."
    fact_plan = congressional_district_plan_of_prefix(fact_prefix)
    crosswalk_plan = (
        f"the {congressional_district_plan_of_prefix(source_prefix)} plan"
        if source_prefix is not None
        else "no plan (it has no rows)"
    )
    packaged = (
        " The package ships it: "
        f"packaged_congressional_district_vintage_crosswalk_path({fact_plan!r})."
        if fact_plan in PACKAGED_CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_RESOURCES
        else ""
    )
    return (
        f"{message}: the fact is on the {fact_plan} plan, and the crosswalk maps "
        f"{crosswalk_plan} onto the current plan. One compile translates the "
        f"district facts of one plan; pass the crosswalk of the {fact_plan} "
        f"plan.{packaged}"
    )


def congressional_district_crosswalk_source_plan(
    crosswalk: pd.DataFrame | Iterable[Mapping[str, Any]],
) -> str:
    """The plan of a crosswalk's source districts, such as ``118th_congress``.

    It reads only the source district ids, so a crosswalk that holds only the
    district ids of the two plans (as the target nesting reads it) names its
    plan too.
    """

    frame = (
        crosswalk if isinstance(crosswalk, pd.DataFrame) else pd.DataFrame(crosswalk)
    )
    if "source_geography_id" not in frame.columns:
        raise ValueError(
            "CD vintage crosswalk is missing column(s): ['source_geography_id']."
        )
    prefix = _crosswalk_source_prefix(frame["source_geography_id"].astype(str))
    if prefix is None:
        raise ValueError("The CD vintage crosswalk has no rows, so it names no plan.")
    return congressional_district_plan_of_prefix(prefix)


@dataclass(frozen=True)
class _SourceDistrictRow:
    """One source-plan district fact that the translation reads.

    ``crosswalk_id`` is the district as the crosswalk names it (seat 98 is
    read at seat 00), and ``value`` the fact's value as a number.
    """

    fact: Mapping[str, Any]
    geography_id: str
    crosswalk_id: str
    value: float


def prepare_congressional_district_vintage_crosswalk(
    crosswalk: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    source_prefix: str | None = None,
    target_prefix: str = CURRENT_CONGRESSIONAL_DISTRICT_PREFIX,
) -> pd.DataFrame:
    """Check a crosswalk and read it into a frame, one time.

    The translation and :func:`congressional_district_plans` accept a frame or
    any iterable of row mappings. A one-shot iterable can be read only one
    time, so a caller that needs both reads the crosswalk here and passes the
    frame to each.
    """

    return _prepare_crosswalk(
        crosswalk,
        source_prefix=source_prefix,
        target_prefix=target_prefix,
    )


@dataclass(frozen=True)
class CongressionalDistrictPlans:
    """The district ids of the two plans that a crosswalk joins.

    ``source`` holds the old plan's districts and ``current`` the current
    plan's, as the crosswalk names them.
    :func:`translate_congressional_district_facts_to_current_vintage` puts
    every district fact on a ``current`` id, so a district file that covers
    every district holds one row of each source district before the
    translation and one row of each current district after it.
    """

    source: frozenset[str]
    current: frozenset[str]


def congressional_district_plans(
    crosswalk: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    source_prefix: str | None = None,
    target_prefix: str = CURRENT_CONGRESSIONAL_DISTRICT_PREFIX,
) -> CongressionalDistrictPlans:
    """The districts of the old and the current plan, as the crosswalk names them."""

    prepared = _prepare_crosswalk(
        crosswalk,
        source_prefix=source_prefix,
        target_prefix=target_prefix,
    )
    return CongressionalDistrictPlans(
        source=frozenset(prepared["source_geography_id"]),
        current=frozenset(prepared["target_geography_id"]),
    )


def congressional_district_vintage_sources(
    fact: Mapping[str, Any],
    *,
    source_prefix: str | None = None,
) -> tuple[str, ...]:
    """The source districts that the translation added into a fact.

    One entry for each source row that the crosswalk sent to this fact's
    district, the state-total proxies included, as the crosswalk names the
    source district (seat 98 is read at seat 00). The translation reads the
    copies of a row as one row, so a source district is here one time. The
    translation writes them in the fact's lineage. A fact that did not come
    through the crosswalk has none.
    """

    contributions = (
        _mapping_at(fact, "lineage").get("congressional_district_vintage_contributions")
        or ()
    )
    return tuple(
        crosswalk_source_geography_id(
            str(contribution.get("source_geography_id") or ""),
            source_prefix=source_prefix,
        )
        for contribution in contributions
    )


def crosswalk_source_geography_id(
    geography_id: str, *, source_prefix: str | None = None
) -> str:
    """The crosswalk's id of a source district: seat 98 is read at seat 00.

    Any other id is returned as it is. The translated fact keeps the source
    id in its lineage. ``source_prefix`` defaults to the plan of the id.
    """

    if source_prefix is None:
        source_prefix = congressional_district_plan_prefix_of_id(geography_id)
        if source_prefix is None:
            return geography_id
    geoid = geography_id.removeprefix(source_prefix)
    if (
        geography_id.startswith(source_prefix)
        and len(geoid) == 4
        and geoid[2:] == CENSUS_DELEGATE_DISTRICT
    ):
        return f"{source_prefix}{geoid[:2]}{AT_LARGE_DISTRICT}"
    return geography_id


def _with_state_total_proxy_source_districts(
    facts: tuple[Mapping[str, Any], ...],
    *,
    prepared_crosswalk: pd.DataFrame,
    source_prefix: str,
) -> tuple[Mapping[str, Any], ...]:
    """Add source-plan district facts for the one-seat states that a source lacks.

    In a state with one seat, the state and its district are one area, so a
    state total is the seat's value. Each source of SOI district rows (a
    record set) fills the one seat of a state where it gives no district
    row, from each SOI state total of a shape that its own district rows
    have, in whichever record set that total sits. The gaps of a source are
    its own: the district rows of another source in the state neither stop
    nor make its fill. A state total never fills a seat in a state where its
    own record set gives a district row: the seat row would be a second row
    of that source at the seat. The state
    rows stay, and bind at their own level. With one source of district
    rows, as on the pinned feeds, a seat is filled where no SOI district row
    sits. Two sources that then give one seat two values are refused after
    the compile (:mod:`microcosm.build.ledger_cells`).
    """

    source_ids_by_state: dict[str, set[str]] = {}
    for source_id in prepared_crosswalk["source_geography_id"].drop_duplicates():
        source_id = str(source_id)
        source_ids_by_state.setdefault(
            _source_state_fips(source_id, source_prefix=source_prefix), set()
        ).add(source_id)
    one_seat = {
        state_fips: next(iter(source_ids))
        for state_fips, source_ids in source_ids_by_state.items()
        if len(source_ids) == 1
    }

    # The states and the shapes of each source's district rows.
    district_sources: dict[str, tuple[set[str], set[tuple[str, ...]]]] = {}
    for fact in facts:
        if not _is_source_soi_congressional_district_fact(
            fact,
            source_prefix=source_prefix,
        ):
            continue
        states, shapes = district_sources.setdefault(
            _str_at(fact, "layout", "record_set_id"), (set(), set())
        )
        states.add(
            _source_state_fips(
                str(_mapping_at(fact, "geography").get("id") or ""),
                source_prefix=source_prefix,
            )
        )
        shapes.add(_proxy_shape_key(fact))
    # The shapes that a source lacks in each one-seat state.
    gaps: dict[str, set[tuple[str, ...]]] = {}
    for states, shapes in district_sources.values():
        for state_fips in one_seat.keys() - states:
            gaps.setdefault(state_fips, set()).update(shapes)
    if not gaps:
        return facts

    # A state total fills a seat only where its own record set gives no
    # district row in that state: there, its seat row would be a second row
    # of the same source at the seat.
    proxy_facts = [
        _state_total_proxy_source_district_fact(
            fact,
            source_geography_id=one_seat[state_fips],
            source_prefix=source_prefix,
        )
        for fact in facts
        if _is_state_proxy_candidate_fact(fact)
        and (state_fips := _state_fips_from_fact(fact) or "") in gaps
        and _proxy_shape_key(fact) in gaps[state_fips]
        and state_fips
        not in district_sources.get(
            _str_at(fact, "layout", "record_set_id"), (set(), set())
        )[0]
    ]
    if not proxy_facts:
        return facts
    return (*facts, *proxy_facts)


def _state_total_proxy_source_district_fact(
    fact: Mapping[str, Any],
    *,
    source_geography_id: str,
    source_prefix: str,
) -> dict[str, Any]:
    # The copy keeps every field it does not rewrite. On a chronicle.consumer_fact.v5
    # row that includes package_dimension_value_labels (microcosm#1509), still
    # keyed by the state row's values; no code reads it, so no label changes.
    proxy = copy.deepcopy(dict(fact))
    source_geoid = source_geography_id.removeprefix(source_prefix)
    state_geography_id = str(_mapping_at(fact, "geography").get("id") or "")

    geography = dict(_mapping_at(proxy, "geography"))
    geography["level"] = "congressional_district"
    geography["id"] = source_geography_id
    geography["vintage"] = "state_total_proxy_source_congressional_district"
    proxy["geography"] = geography

    layout = dict(_mapping_at(proxy, "layout"))
    layout["groupby_dimension"] = "irs_soi.congressional_district"
    layout["groupby_value_id"] = source_geoid
    layout["source_row_id"] = source_geoid
    proxy["layout"] = layout

    original_source_record_id = _source_record_id(fact)
    digest_payload = {
        "source_record_id": original_source_record_id,
        "source_geography_id": source_geography_id,
        "value": fact.get("value"),
    }
    digest = hashlib.sha256(
        json.dumps(digest_payload, sort_keys=True).encode()
    ).hexdigest()[:16]
    source_record_id = (
        f"{original_source_record_id}.state_total_proxy_cd."
        f"{source_geography_id}.{digest}"
    )
    proxy["source_record_id"] = source_record_id
    proxy["aggregate_fact_key"] = (
        f"microcosm.derived_fact.congressional_district_state_total_proxy.v1:{digest}"
    )
    proxy["semantic_fact_key"] = (
        f"microcosm.semantic_fact.congressional_district_state_total_proxy.v1:{digest}"
    )
    proxy.pop("legacy_fact_key", None)

    lineage = dict(_mapping_at(proxy, "lineage"))
    lineage["source_record_id"] = source_record_id
    lineage["congressional_district_state_total_proxy_source_record_id"] = (
        original_source_record_id
    )
    lineage["congressional_district_state_total_proxy_source_geography_id"] = (
        state_geography_id
    )
    lineage["congressional_district_state_total_proxy_cd_geography_id"] = (
        source_geography_id
    )
    proxy["lineage"] = lineage
    return proxy


def _is_source_congressional_district_fact(
    fact: Mapping[str, Any],
    *,
    source_prefix: str,
) -> bool:
    geography = _mapping_at(fact, "geography")
    return str(geography.get("level") or "") == "congressional_district" and str(
        geography.get("id") or ""
    ).startswith(source_prefix)


def _is_source_soi_congressional_district_fact(
    fact: Mapping[str, Any],
    *,
    source_prefix: str,
) -> bool:
    return _source_name(fact) == "irs_soi" and _is_source_congressional_district_fact(
        fact,
        source_prefix=source_prefix,
    )


def _is_state_proxy_candidate_fact(fact: Mapping[str, Any]) -> bool:
    geography = _mapping_at(fact, "geography")
    return (
        str(geography.get("level") or "") == "state"
        and _source_name(fact) == "irs_soi"
        and _state_fips_from_fact(fact) is not None
    )


def _state_fips_from_fact(fact: Mapping[str, Any]) -> str | None:
    geography_id = str(_mapping_at(fact, "geography").get("id") or "")
    if not geography_id.startswith("0400000US"):
        return None
    fips = geography_id.removeprefix("0400000US")
    if len(fips) != 2 or not fips.isdigit():
        return None
    return fips


def _source_state_fips(source_geography_id: str, *, source_prefix: str) -> str:
    source_geoid = source_geography_id.removeprefix(source_prefix)
    return source_geoid[:2]


def _proxy_shape_key(fact: Mapping[str, Any]) -> tuple[str, ...]:
    """The quantity of a fact, as the fill of a one-seat state compares it.

    A dimension whose value restricts nothing (``all``, or empty) is left
    out, so a state total that states ``income_range=all`` has the shape of
    district rows that leave it out (review of microcosm#1791).
    """

    return (
        _source_name(fact),
        _measure_id(fact),
        _str_at(fact, "entity", "name"),
        _str_at(fact, "aggregation", "method"),
        _soi_return_universe(fact),
        json.dumps(restricting(_mapping_at(fact, "dimensions")), sort_keys=True),
        json.dumps(_mapping_at(fact, "universe_constraints"), sort_keys=True),
    )


def _soi_return_universe(fact: Mapping[str, Any]) -> str:
    record_set_id = _str_at(fact, "layout", "record_set_id")
    normalized = ".".join(
        part for part in record_set_id.split(".") if not _is_period_token(part)
    )
    if "itemized_all_returns" in normalized:
        return "itemized_returns"
    if "all_returns_excluding_dependents" in normalized:
        return "returns_excluding_dependents"
    return "all_returns"


def _is_period_token(value: str) -> bool:
    normalized = value.lower().replace("-", "_")
    parts = normalized.split("_", maxsplit=1)
    if len(parts) == 2 and all(part.isdigit() for part in parts):
        return len(parts[0]) == 4 and len(parts[1]) in {1, 2}
    if normalized[:2] in {"ty", "cy", "fy"}:
        normalized = normalized[2:]
    return normalized.isdigit() and len(normalized) == 4


def _crosswalk_source_prefix(source_ids: pd.Series) -> str | None:
    """The plan prefix of a crosswalk's source districts; ``None`` with no rows.

    Every source district of one crosswalk is on one plan.
    """

    prefixes = sorted({str(value)[:-4] for value in source_ids})
    if not prefixes:
        return None
    if len(prefixes) > 1:
        raise ValueError(
            "CD vintage crosswalk source districts must all be on one plan; "
            f"found the prefixes {prefixes}. One compile translates the district "
            "facts of one plan."
        )
    (prefix,) = prefixes
    if _CONGRESS_PLAN_PREFIX.fullmatch(prefix) is None:
        raise ValueError(
            "CD vintage crosswalk source_geography_id must use a congressional-"
            f"district plan prefix such as '5001800US'; invalid "
            f"{source_ids.head(5).tolist()}."
        )
    return prefix


def _prepare_crosswalk(
    crosswalk: pd.DataFrame | Iterable[Mapping[str, Any]],
    *,
    source_prefix: str | None = None,
    target_prefix: str = CURRENT_CONGRESSIONAL_DISTRICT_PREFIX,
) -> pd.DataFrame:
    frame = (
        crosswalk.copy()
        if isinstance(crosswalk, pd.DataFrame)
        else pd.DataFrame(crosswalk)
    )
    required = {"source_geography_id", "target_geography_id", "weight"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"CD vintage crosswalk is missing column(s): {missing}.")
    columns = ["source_geography_id", "target_geography_id", "weight"]
    if "pair_population" in frame.columns:
        columns.append("pair_population")
    prepared = frame.loc[:, columns].copy()
    prepared["source_geography_id"] = prepared["source_geography_id"].map(str)
    prepared["target_geography_id"] = prepared["target_geography_id"].map(str)
    if source_prefix is None:
        source_prefix = _crosswalk_source_prefix(prepared["source_geography_id"])
        if source_prefix is None:
            prepared["weight"] = prepared["weight"].astype(np.float64)
            prepared["share"] = prepared["weight"]
            return prepared
    bad_source = prepared[
        ~prepared["source_geography_id"].str.startswith(source_prefix, na=False)
    ]
    if len(bad_source):
        raise ValueError(
            "CD vintage crosswalk source_geography_id must use prefix "
            f"{source_prefix!r}; invalid {bad_source['source_geography_id'].head(5).tolist()}."
        )
    bad_target = prepared[
        ~prepared["target_geography_id"].str.startswith(target_prefix, na=False)
    ]
    if len(bad_target):
        raise ValueError(
            "CD vintage crosswalk target_geography_id must use prefix "
            f"{target_prefix!r}; invalid {bad_target['target_geography_id'].head(5).tolist()}."
        )
    source_geoids = prepared["source_geography_id"].map(
        lambda value: value.removeprefix(source_prefix)
    )
    target_geoids = prepared["target_geography_id"].map(
        lambda value: value.removeprefix(target_prefix)
    )
    invalid_geoids = prepared[
        ~source_geoids.str.fullmatch(r"\d{4}") | ~target_geoids.str.fullmatch(r"\d{4}")
    ]
    if len(invalid_geoids):
        raise ValueError(
            "CD vintage crosswalk geography ids must end in four-digit state+district "
            f"geoids; invalid {invalid_geoids.head(5).to_dict('records')}."
        )
    cross_state = prepared[source_geoids.str[:2] != target_geoids.str[:2]]
    if len(cross_state):
        raise ValueError(
            "CD vintage crosswalk rows must stay within the source state; invalid "
            f"{cross_state.head(5).to_dict('records')}."
        )
    weights = pd.to_numeric(prepared["weight"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    if not np.isfinite(weights).all() or (weights <= 0.0).any():
        raise ValueError("CD vintage crosswalk weight must be positive and finite.")
    prepared["weight"] = weights
    duplicated = prepared.duplicated(
        ["source_geography_id", "target_geography_id"], keep=False
    )
    if duplicated.any():
        raise ValueError(
            "CD vintage crosswalk contains duplicate source/target pairs: "
            f"{prepared.loc[duplicated].head(5).to_dict('records')}."
        )
    prepared = prepared.sort_values(
        ["source_geography_id", "target_geography_id"]
    ).reset_index(drop=True)
    totals = prepared.groupby("source_geography_id")["weight"].transform("sum")
    if (totals <= 0.0).any():
        raise ValueError("CD vintage crosswalk source weights must sum positive.")
    prepared["share"] = prepared["weight"] / totals
    if "pair_population" in prepared.columns:
        populations = pd.to_numeric(
            prepared["pair_population"], errors="coerce"
        ).to_numpy(dtype=np.float64)
        if not np.isfinite(populations).all() or (populations <= 0.0).any():
            raise ValueError(
                "CD vintage crosswalk pair_population must be positive and finite."
            )
        prepared["pair_population"] = populations
        population_shares = populations / (
            prepared.groupby("source_geography_id")["pair_population"]
            .transform("sum")
            .to_numpy(dtype=np.float64)
        )
        if not np.allclose(
            prepared["share"].to_numpy(), population_shares, rtol=0.0, atol=1e-9
        ):
            raise ValueError(
                "CD vintage crosswalk weight column is inconsistent with "
                "pair_population: weights must be each pair's share of its "
                "source district's population."
            )
    return prepared


def _translated_fact_shell(
    fact: Mapping[str, Any],
    *,
    source_geography_id: str,
    target_geography_id: str,
    target_vintage: str,
    crosswalk_basis: str,
    key: tuple[str, ...],
) -> dict[str, Any]:
    # The copy keeps every field it does not rewrite. On a chronicle.consumer_fact.v5
    # row that includes package_dimension_value_labels (microcosm#1509): package
    # wording for the group-by district stays keyed by the source district's id,
    # not the target's. No code reads the field (labels come from
    # dimension_value_labels and layout.groupby_value_label, rewritten below), so
    # no label changes; as with v4's geography.publisher_name, it is left as is.
    translated = copy.deepcopy(dict(fact))
    target_geoid = target_geography_id.removeprefix(
        CURRENT_CONGRESSIONAL_DISTRICT_PREFIX
    )
    target_geography_label = congressional_district_label(target_geography_id)
    geography = dict(_mapping_at(translated, "geography"))
    geography["id"] = target_geography_id
    geography["level"] = "congressional_district"
    geography["name"] = target_geography_label
    geography["vintage"] = target_vintage
    translated["geography"] = geography

    layout = dict(_mapping_at(translated, "layout"))
    layout["groupby_value_id"] = target_geoid
    layout["groupby_dimension_label"] = "Congressional district"
    layout["groupby_value_label"] = target_geography_label
    layout["source_row_id"] = target_geoid
    translated["layout"] = layout

    groupby_dimension = str(layout.get("groupby_dimension") or "")
    if groupby_dimension:
        dimension_labels = dict(_mapping_at(translated, "dimension_labels"))
        dimension_labels[groupby_dimension] = "Congressional district"
        translated["dimension_labels"] = dimension_labels
        dimension_value_labels = dict(_mapping_at(translated, "dimension_value_labels"))
        dimension_value_labels[groupby_dimension] = {
            target_geoid: target_geography_label
        }
        translated["dimension_value_labels"] = dimension_value_labels

    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    source_record_id = _derived_source_record_id(
        translated,
        target_geography_id=target_geography_id,
        digest=digest,
    )
    translated["source_record_id"] = source_record_id
    translated["aggregate_fact_key"] = (
        f"microcosm.derived_fact.congressional_district_vintage.v1:{digest}"
    )
    translated["semantic_fact_key"] = (
        f"microcosm.semantic_fact.congressional_district_vintage.v1:{digest}"
    )
    translated.pop("legacy_fact_key", None)
    lineage = dict(_mapping_at(translated, "lineage"))
    lineage["source_record_id"] = source_record_id
    lineage["source_geography_vintage"] = str(
        _mapping_at(fact, "geography").get("vintage") or ""
    )
    lineage["target_geography_vintage"] = target_vintage
    lineage["congressional_district_vintage_crosswalk_basis"] = crosswalk_basis
    lineage["congressional_district_vintage_source_geography_id"] = source_geography_id
    lineage["congressional_district_vintage_target_geography_id"] = target_geography_id
    lineage["congressional_district_vintage_contributions"] = []
    translated["lineage"] = lineage
    translated["value"] = 0.0
    return translated


def congressional_district_label(geography_id: str) -> str:
    """The Census Bureau's name for a current congressional district.

    The Census Bureau names a 119th Congress district "Congressional District
    1 (119th Congress), Alabama", an at-large seat "Congressional District (at
    Large) (119th Congress), Alaska", and the District of Columbia's
    non-voting seat (district ``00`` here, Census's ``98``) "Delegate District
    (at Large) (119th Congress), District of Columbia". Chronicle's ACS
    district facts carry these names for the same ids. The IRS SOI district
    rows translated here and the ACS local release's population targets both
    take their label from this function, so each district has one label
    across target sources (microcosm#1335).
    """

    geoid = geography_id.removeprefix(CURRENT_CONGRESSIONAL_DISTRICT_PREFIX)
    if (
        not geography_id.startswith(CURRENT_CONGRESSIONAL_DISTRICT_PREFIX)
        or len(geoid) != 4
        or not geoid.isdigit()
    ):
        raise ValueError(
            f"Invalid current congressional-district geography id {geography_id!r}."
        )
    state_fips, district = geoid[:2], geoid[2:]
    state_name = US_STATE_FIPS_TO_NAME.get(state_fips)
    if state_name is None:
        raise ValueError(
            f"Unknown state FIPS code in congressional-district id {geography_id!r}."
        )
    if district == "00":
        seat = (
            "Delegate District"
            if US_STATE_FIPS_TO_POSTAL[state_fips] == "DC"
            else "Congressional District"
        )
        district_name = f"{seat} (at Large)"
    else:
        district_name = f"Congressional District {int(district)}"
    return f"{district_name} ({CURRENT_CONGRESS_NAME}), {state_name}"


def _append_lineage_contribution(
    target_fact: dict[str, Any],
    *,
    source_fact: Mapping[str, Any],
    source_geography_id: str,
    target_geography_id: str,
    share: float,
    crosswalk_basis: str,
    copies: tuple[str, ...] = (),
) -> None:
    """Add one source row to a translated fact's lineage.

    ``copies`` names the other source facts that give the same row
    (:data:`_COPIES_KEY`). A row with no copy has no such key, so the lineage
    of a feed with no copies is as it was.
    """

    contribution = {
        "source_record_id": _source_record_id(source_fact),
        "source_geography_id": source_geography_id,
        "target_geography_id": target_geography_id,
        "share": share,
        "basis": crosswalk_basis,
    }
    if copies:
        contribution[_COPIES_KEY] = sorted(copies)
    _set_lineage_contributions(
        target_fact, [*_lineage_contributions(target_fact), contribution]
    )


def _lineage_contributions(fact: Mapping[str, Any]) -> list[Any]:
    return list(
        _mapping_at(fact, "lineage").get("congressional_district_vintage_contributions")
        or []
    )


def _set_lineage_contributions(
    target_fact: dict[str, Any], contributions: list[Any]
) -> None:
    lineage = dict(_mapping_at(target_fact, "lineage"))
    lineage["congressional_district_vintage_contributions"] = contributions
    lineage["source_record_ids"] = sorted(
        {
            str(source_record_id)
            for contribution in contributions
            for source_record_id in (
                contribution.get("source_record_id"),
                *(contribution.get(_COPIES_KEY) or ()),
            )
            if source_record_id
        }
    )
    target_fact["lineage"] = lineage


def _one_fact_of_a_quantity(pieces: list[dict[str, Any]]) -> dict[str, Any]:
    """One translated fact from the pieces of one quantity at one district.

    The pieces differ only in how their source rows write a dimension that
    restricts nothing, and the caller gives them in key order. The first one
    gives the fact its id and its fields, so feed order does not choose; the
    values add, and the fact names the source rows of every piece. One piece,
    the case of a file that writes its rows one way, is returned as it is.
    """

    fact, *others = pieces
    for other in others:
        fact["value"] = _numeric_value(fact) + _numeric_value(other)
        _set_lineage_contributions(
            fact, [*_lineage_contributions(fact), *_lineage_contributions(other)]
        )
    return fact


def _translated_fact_key(
    fact: Mapping[str, Any],
    *,
    target_geography_id: str,
) -> tuple[str, ...]:
    """The id key of a translated fact: its quantity, as its source rows write it.

    The id of a translated fact is a digest of this key, so the key keeps the
    dimensions as written. :func:`_translated_quantity_key` says which keys
    are one quantity.
    """

    return (
        _source_name(fact),
        _measure_id(fact),
        str(_mapping_at(fact, "period").get("value") or ""),
        target_geography_id,
        _str_at(fact, "entity", "name"),
        _str_at(fact, "aggregation", "method"),
        _str_at(fact, "layout", "record_set_id"),
        _str_at(fact, "layout", "groupby_dimension"),
        json.dumps(_mapping_at(fact, "dimensions"), sort_keys=True),
        json.dumps(_mapping_at(fact, "universe_constraints"), sort_keys=True),
    )


def _translated_quantity_key(
    fact: Mapping[str, Any],
    *,
    target_geography_id: str,
) -> tuple[str, ...]:
    """The quantity of a translated fact at a current district.

    :func:`_translated_fact_key` without the dimensions that restrict
    nothing: source rows that state ``income_range=all`` and source rows that
    leave it out are one quantity.
    """

    *head, _dimensions, constraints = _translated_fact_key(
        fact, target_geography_id=target_geography_id
    )
    return (
        *head,
        json.dumps(restricting(_mapping_at(fact, "dimensions")), sort_keys=True),
        constraints,
    )


def _derived_source_record_id(
    fact: Mapping[str, Any],
    *,
    target_geography_id: str,
    digest: str,
) -> str:
    record_set_id = _str_at(fact, "layout", "record_set_id") or "ledger"
    measure_id = _measure_id(fact) or "measure"
    target_geoid = target_geography_id.removeprefix(
        CURRENT_CONGRESSIONAL_DISTRICT_PREFIX
    )
    return f"{record_set_id}.current_cd.{target_geoid}.{measure_id}.{digest}"


def _mapping_at(fact: Mapping[str, Any], *path: str) -> Mapping[str, Any]:
    current: Any = fact
    for key in path:
        if isinstance(current, Mapping):
            current = current.get(key)
        else:
            return {}
    return current if isinstance(current, Mapping) else {}


def _str_at(fact: Mapping[str, Any], *path: str) -> str:
    current: Any = fact
    for key in path:
        if isinstance(current, Mapping):
            current = current.get(key)
        else:
            return ""
    return "" if current is None else str(current)


def _numeric_value(fact: Mapping[str, Any]) -> float:
    try:
        return float(fact.get("value") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _required_numeric_value(fact: Mapping[str, Any]) -> float:
    value = fact.get("value")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"CD Ledger fact {_source_record_id(fact)!r} has invalid value {value!r}."
        ) from exc
    if not np.isfinite(numeric):
        raise ValueError(
            f"CD Ledger fact {_source_record_id(fact)!r} has invalid value {value!r}."
        )
    return numeric


def _source_record_id(fact: Mapping[str, Any]) -> str:
    return _str_at(fact, "source_record_id") or _str_at(
        fact, "lineage", "source_record_id"
    )


def _source_name(fact: Mapping[str, Any]) -> str:
    return _str_at(fact, "source", "source_name") or _str_at(
        fact, "observed_measure", "source_name"
    )


def _measure_id(fact: Mapping[str, Any]) -> str:
    return _str_at(fact, "observed_measure", "source_measure_id") or _str_at(
        fact, "layout", "measure_id"
    )

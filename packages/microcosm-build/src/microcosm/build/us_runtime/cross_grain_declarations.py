"""US cross-grain nesting declarations (microcosm#1760).

``us/cross_grain_declarations.json`` holds the US choices of the shared
cross-grain operator (:mod:`microcosm.build.cross_grain`), under the key names
of ``uk/cross_grain_declarations.json`` where the meaning is the same:

- ``grain_precedence``, ``control_grains``, ``signature_fields``;
- ``bridge_selectors``: the bridges between two sources of one quantity, one
  entry for all the measures of a pair of sources;
- ``derived_controls``: a control that no source publishes as one row;
- ``same_measurement``: one source at two levels, where nothing else is
  declared;
- ``partitions``: rows that divide one parent at the same geography;
- ``relations`` and ``local_routes``: the pairs that are not reconciled and
  the lower targets with no higher control, each with a reason;
- ``members`` and ``registers``: what each leg must hold, and which rows of
  a source enter the surface;
- ``known_gaps``: the gaps that no rule covers yet.

Every reconciliation runs on the operator: since microcosm#1760 moved rows 1
to 3 of the issue into the one call over the SOI levels, no rule of the
compile changes a target value outside it.

This module reads the file and hands out typed views of it.
:func:`us_cross_grain_coverage_violations` checks a set of compiled specs
against it. That check is a receipt and a test of the declaration: no build
calls it and it refuses nothing. The adapter that runs the operator is
:mod:`microcosm.build.us_runtime.target_nesting`.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from importlib import resources as importlib_resources
from typing import Any

from microcosm.build.cross_grain import PARTITION_KINDS, CrossGrainBridgeSelector

US_CROSS_GRAIN_DECLARATIONS_RESOURCE = "cross_grain_declarations.json"

#: The passes below the state level, by their declared id.
DISTRICT_SOI = "historic_table_2_state_vs_district_file"
COUNTY_SOI = "state_soi_vs_county_file"
COUNTY_ACS_HOUSEHOLDS = "acs_households_state_is_the_county_sum"
#: The population tier (decision 4 of microcosm#1760): the Census state total
#: over its districts' ACS age band totals (the ruling of 15 December 2026 on
#: microcosm#2036) and over the PUMA ladder's county shares.
DISTRICT_POPULATION = "pep_state_total_vs_acs_districts"
COUNTY_POPULATION = "pep_state_total_vs_ladder_counties"
#: The district age tier of the ACS local-area release (microcosm#1731): each
#: state's Census Vintage 2025 age groups over its districts' ACS age bands.
DISTRICT_AGE = "pep_state_age_groups_vs_acs_district_age_bands"
#: The pass of the compile, which every build runs: the state rows of a
#: quantity under the newer national control (microcosm#1243).
NATIONAL_SOI = "newer_national_soi_control_vs_historic_table_2_states"
#: The partition of the compile: a state's Historic Table 2 AGI bands divide
#: its all-returns row (microcosm#940).
STATE_AGI_BANDS = "historic_table_2_state_agi_bands"
#: The partitions that the adapter runs. A partition declared outside this
#: list would run nowhere.
NATIONAL_AGI_CLASSES = "pub_1304_national_agi_classes"
US_PARTITIONS = (STATE_AGI_BANDS, NATIONAL_AGI_CLASSES)

_RELATION_KINDS = ("subset", "independent")
#: What the lower side of a bridge across two years gives: its shares of the
#: higher side, which holds the level (``year_relation``).
_LOWER_GIVES = ("shares",)
_YEAR_RELATION_KEYS = frozenset({"higher_period", "lower_period", "lower_gives"})
_LOCAL_ROUTE_KINDS = ("no_higher_control",)
#: The derivations that the adapter can run for a derived control.
US_DERIVATIONS = ("sum_of_lower_rows", "scaled")
#: What each pair of a scaled derived control must give.
_SCALED_PAIR_FIELDS = (
    "lower_measure",
    "control_record_set_family",
    "control_measure",
    "source_concept",
    "reason",
)
#: What a pair does where it has no control that is not older than its rows:
#: leave the rows as they are, or drop every row of the state rows' concept.
WITHOUT_CONTROL_KEEP = "keep"
WITHOUT_CONTROL_DROP = "drop"
_WITHOUT_CONTROL = (WITHOUT_CONTROL_KEEP, WITHOUT_CONTROL_DROP)
#: What each US partition must give.
_PARTITION_FIELDS = (
    "partition_id",
    "family",
    "kind",
    "grain",
    "record_set_family",
    "member_record_set_prefix",
    "reason",
)
#: Every key of the file. A key outside this set would be read by nothing.
_KEYS = frozenset(
    {
        "schema_version",
        "description",
        "grain_precedence",
        "control_grains",
        "signature_fields",
        "bridges",
        "bridge_selectors",
        "derived_controls",
        "same_measurement",
        "partitions",
        "relations",
        "local_routes",
        "members",
        "registers",
        "known_gaps",
    }
)


@functools.lru_cache(maxsize=1)
def load_us_cross_grain_declarations() -> Mapping[str, Any]:
    """The declarations file, checked for the fields every reader relies on."""

    payload = json.loads(
        importlib_resources.files("microcosm.build.us")
        .joinpath(US_CROSS_GRAIN_DECLARATIONS_RESOURCE)
        .read_text(encoding="utf-8")
    )
    if payload.get("schema_version") != 1:
        raise ValueError(
            "US cross-grain declarations schema_version must be 1, got "
            f"{payload.get('schema_version')!r}."
        )
    _validate(payload)
    return payload


def _validate(payload: Mapping[str, Any]) -> None:
    unknown = sorted(set(payload) - _KEYS)
    if unknown:
        raise ValueError(
            f"US cross-grain declarations hold unknown key(s) {unknown}; "
            "nothing would read them."
        )
    # The US passes take their bridges from ``bridge_selectors``. A bridge by
    # id written here would not run.
    if payload["bridges"]:
        raise ValueError(
            "US cross-grain declarations hold 'bridges' entries, and no US pass "
            "runs them; declare a bridge selector, or add the pass."
        )
    grains = tuple(payload["grain_precedence"])
    controls = tuple(payload["control_grains"])
    unknown_controls = [grain for grain in controls if grain not in grains]
    if unknown_controls:
        raise ValueError(
            f"US cross-grain control_grains {unknown_controls} are not in "
            "grain_precedence."
        )

    def nests(pass_id: str, higher: object, lower: object) -> None:
        if (
            higher not in controls
            or lower not in grains
            or grains.index(higher) >= grains.index(lower)
        ):
            raise ValueError(
                f"US cross-grain pass {pass_id!r} must name a control grain "
                f"above its lower grain, got {higher!r} over {lower!r}."
            )

    pass_ids: list[str] = []
    for selector in payload["bridge_selectors"]:
        nests(
            selector["bridge_id"],
            selector["higher"].get("grain"),
            selector["lower"].get("grain"),
        )
        if not selector["pair_on"] or not str(selector.get("reason", "")).strip():
            raise ValueError(
                f"US cross-grain bridge selector {selector['bridge_id']!r} must "
                "name what its sides are paired on, and give a reason."
            )
        _validate_year_relation(selector)
        unread = sorted(
            set(selector.get("paired_values") or {}) - set(selector["pair_on"])
        )
        if unread:
            raise ValueError(
                f"US cross-grain bridge selector {selector['bridge_id']!r} maps "
                f"values of {unread}, which it is not paired on; nothing reads them."
            )
        pass_ids.append(selector["bridge_id"])
    for derived in payload["derived_controls"]:
        nests(derived["bridge_id"], derived["higher_grain"], derived["lower_grain"])
        if derived["derive"] not in US_DERIVATIONS:
            raise ValueError(
                f"US cross-grain derived control {derived['bridge_id']!r} names "
                f"unknown derivation {derived['derive']!r}; expected one of "
                f"{US_DERIVATIONS}."
            )
        if derived["derive"] == "scaled":
            pairs = derived.get("pairs") or ()
            lowers = [str(pair.get("lower_measure", "")) for pair in pairs]
            if (
                not str(derived.get("lower_record_set_family", "")).strip()
                or not str(derived.get("reason", "")).strip()
                or not pairs
                or len(set(lowers)) != len(lowers)
                or any(
                    not str(pair.get(field, "")).strip()
                    for pair in pairs
                    for field in _SCALED_PAIR_FIELDS
                )
            ):
                raise ValueError(
                    f"US cross-grain derived control {derived['bridge_id']!r} is "
                    "scaled: it must give a reason, the record set family of its "
                    "lower rows, and pairs that each name a lower measure one "
                    f"time with {_SCALED_PAIR_FIELDS[1:]}."
                )
            for pair in pairs:
                _validate_pair_bridges(str(derived["bridge_id"]), pair)
            if "follower_record_set_families" in derived:
                raise ValueError(
                    f"US cross-grain derived control {derived['bridge_id']!r} "
                    "names follower_record_set_families. The district rows of a "
                    "paired measure take its factor through their state row, in "
                    "the one call over the SOI levels, so no file takes it at its "
                    "own level (microcosm#1760)."
                )
        pass_ids.append(derived["bridge_id"])
    for same in payload["same_measurement"]:
        nests(same["id"], same["higher_grain"], same["lower_grain"])
        pass_ids.append(same["id"])
    for partition in payload["partitions"]:
        _validate_partition(partition, grains)
        pass_ids.append(str(partition["partition_id"]))
        if "independent_of" in partition:
            relation = partition["independent_of"]
            if (
                not isinstance(relation, Mapping)
                or not str(relation.get("reason", "")).strip()
                or relation.get("partition_id") not in US_PARTITIONS
            ):
                raise ValueError(
                    "An independent partition needs a partition id and a reason."
                )
            lower = _partition_by_id(payload, relation["partition_id"])
            nests(partition["partition_id"], partition["grain"], lower["grain"])
    if len(set(pass_ids)) != len(pass_ids):
        raise ValueError(f"US cross-grain pass ids repeat: {sorted(pass_ids)}.")
    for relation in payload["relations"]:
        targets = [str(target) for target in relation["targets"]]
        subset_sides = {str(relation.get("part")), str(relation.get("whole"))}
        if (
            len(targets) != 2
            or relation.get("relation") not in _RELATION_KINDS
            or (relation["relation"] == "subset" and subset_sides != set(targets))
            or not str(relation.get("reason", "")).strip()
        ):
            raise ValueError(
                f"US cross-grain relation over {targets} is malformed: it needs "
                f"two targets, one of {_RELATION_KINDS}, a part and a whole for "
                "a subset, and a reason."
            )
        levels = {
            target: grains.index(_relation_target(target, grains)[2])
            for target in targets
        }
        if relation["relation"] == "subset" and (
            levels[str(relation["part"])] <= levels[str(relation["whole"])]
        ):
            raise ValueError(
                f"US cross-grain relation over {targets} is malformed: the part "
                "of a subset is at a lower level than its whole."
            )
    for target, route in payload["local_routes"].items():
        _route_target(target, grains)
        if (
            route.get("route") not in _LOCAL_ROUTE_KINDS
            or not str(route.get("reason", "")).strip()
        ):
            raise ValueError(
                f"US cross-grain local route {target!r} must be one of "
                f"{_LOCAL_ROUTE_KINDS} with a reason."
            )
    for entry in payload["known_gaps"]:
        levels = tuple(entry.get("levels") or ())
        if (
            not entry.get("id")
            or not entry.get("family")
            or not levels
            or any(level not in grains for level in levels)
            or entry.get("higher_level") not in grains
            or not str(entry.get("reason", "")).strip()
            or not entry.get("issues")
            or ("roles" in entry and not entry["roles"])
        ):
            raise ValueError(
                f"US cross-grain known gap {entry.get('id')!r} must name a "
                "family, its levels, a reason and an issue."
            )


def _validate_year_relation(selector: Mapping[str, Any]) -> None:
    """Check a selector's declared relation between the years of its sides.

    A bridge whose two sides are of two years declares them
    (``year_relation``): the period of the higher side, which holds the
    level, the period of the lower side, and what the lower side gives
    (``shares``). The adapter reads it and refuses rows of other periods.
    """

    relation = selector.get("year_relation")
    if relation is None:
        return
    if (
        not isinstance(relation, Mapping)
        or set(relation) != _YEAR_RELATION_KEYS
        or any(
            not str(relation[key]).strip() for key in ("higher_period", "lower_period")
        )
        or relation["lower_gives"] not in _LOWER_GIVES
        or str(relation["higher_period"]) == str(relation["lower_period"])
    ):
        raise ValueError(
            f"US cross-grain bridge selector {selector['bridge_id']!r} declares a "
            "malformed year_relation: it needs the keys "
            f"{sorted(_YEAR_RELATION_KEYS)}, two different periods, and "
            f"lower_gives one of {_LOWER_GIVES}."
        )


def _validate_pair_bridges(pass_id: str, pair: Mapping[str, Any]) -> None:
    """A pair's bridges: each one optional, and each one complete.

    A concept bridge (``control_concept`` other than ``source_concept``) binds
    the state rows only as shares of a control of another concept. Where no
    control is bound, rows of the state rows' concept would bind at their own
    level, which is the concept that the model does not measure, so such a
    pair must declare ``without_control: drop``. A pair whose two tables name
    one concept with two ids declares ``concept_bridge: false``: its control
    has the other id, and the pair is a plain pair.
    """

    where = f"US cross-grain pair {pair.get('lower_measure')!r} of {pass_id!r}"
    for field in ("control_concept", "control_universe"):
        if field in pair and not str(pair[field]).strip():
            raise ValueError(f"{where} gives an empty {field!r}.")
    ids_differ = str(pair.get("control_concept", pair["source_concept"])) != str(
        pair["source_concept"]
    )
    if "concept_bridge" in pair:
        if not isinstance(pair["concept_bridge"], bool):
            raise ValueError(
                f"{where} gives a concept_bridge that is not true or false."
            )
        if not ids_differ:
            raise ValueError(
                f"{where} names concept_bridge, and its control has the concept id "
                "of the state rows: there is no second id to read."
            )
    without = pair.get("without_control", WITHOUT_CONTROL_KEEP)
    if without not in _WITHOUT_CONTROL:
        raise ValueError(
            f"{where} names without_control {without!r}; expected one of "
            f"{_WITHOUT_CONTROL}."
        )
    concept_bridged = ids_differ and pair.get("concept_bridge", True)
    if concept_bridged and without != WITHOUT_CONTROL_DROP:
        raise ValueError(
            f"{where} bridges concept {pair['source_concept']!r} to "
            f"{pair['control_concept']!r}: its rows bind only as shares of the "
            "control, so it must declare without_control 'drop'."
        )
    if "issue_row" in pair and (
        isinstance(pair["issue_row"], bool) or not isinstance(pair["issue_row"], int)
    ):
        raise ValueError(f"{where} gives an issue_row that is not an integer.")


def _validate_partition(partition: Mapping[str, Any], grains: tuple[str, ...]) -> None:
    partition_id = partition.get("partition_id")
    if (
        any(not str(partition.get(field, "")).strip() for field in _PARTITION_FIELDS)
        or partition_id not in US_PARTITIONS
        or partition.get("kind") not in PARTITION_KINDS
        or partition.get("grain") not in grains
    ):
        raise ValueError(
            f"US cross-grain partition {partition_id!r} must be one of "
            f"{US_PARTITIONS}, give {_PARTITION_FIELDS}, one of {PARTITION_KINDS} "
            "as its kind, and a declared grain."
        )
    if partition_id in US_PARTITIONS:
        measures = partition.get("measures") or ()
        bound = partition.get("binding_lower_bound")
        if (
            not measures
            or len(set(measures)) != len(measures)
            or isinstance(bound, bool)
            or not isinstance(bound, (int, float))
            or not math.isfinite(bound)
        ):
            raise ValueError(
                f"US cross-grain partition {partition_id!r} must name its "
                "measures one time each and a finite binding_lower_bound."
            )


def _partition_by_id(
    declared: Mapping[str, Any], partition_id: str
) -> Mapping[str, Any]:
    for entry in declared["partitions"]:
        if entry["partition_id"] == partition_id:
            return entry
    raise ValueError(f"Unknown US cross-grain partition {partition_id!r}.")


def us_partition_relation(
    spec: Any, higher: Iterable[Any], declared: Mapping[str, Any]
) -> str | None:
    """Two partitions can divide their own totals independently in one column."""

    measure = spec.metadata.get("source_measure_id")

    def member(row: Any, partition: Mapping[str, Any]) -> bool:
        return (
            row.family == partition["family"]
            and row.metadata.get("ledger_geography_level") == partition["grain"]
            and measure in partition["measures"]
            and row.metadata.get("source_measure_id") == measure
            and str(row.metadata.get("cross_grain_control", "")).startswith(
                f"{partition['partition_id']}#"
            )
        )

    for upper in declared["partitions"]:
        relation = upper.get("independent_of")
        if not relation:
            continue
        lower = _partition_by_id(declared, relation["partition_id"])
        if member(spec, lower) and any(member(row, upper) for row in higher):
            return f"independent: {lower['partition_id']} / {upper['partition_id']}"
    return None


def _relation_target(target: str, grains: tuple[str, ...]) -> tuple[str, str, str]:
    """``family.role@level`` as ``(family, role, level)``."""

    name, _, level = target.partition("@")
    family, _, role = name.partition(".")
    if not family or not role or level not in grains:
        raise ValueError(
            f"US cross-grain relation target {target!r} must read "
            "family.role@level, with a declared level."
        )
    return family, role, level


def _route_target(target: str, grains: tuple[str, ...]) -> tuple[str, str]:
    """``family@level`` as ``(family, level)``."""

    family, _, level = target.partition("@")
    if not family or level not in grains:
        raise ValueError(
            f"US cross-grain local route {target!r} must read family@level, "
            "with a declared level."
        )
    return family, level


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------


def _selector_entry(bridge_id: str) -> Mapping[str, Any]:
    for selector in load_us_cross_grain_declarations()["bridge_selectors"]:
        if selector["bridge_id"] == bridge_id:
            return selector
    raise ValueError(f"Unknown US cross-grain bridge selector {bridge_id!r}.")


def us_bridge_selector(
    bridge_id: str, *, bounded: bool = True
) -> CrossGrainBridgeSelector:
    """A declared selector as the operator takes it.

    ``bounded=False`` leaves the declared bound out, for a caller that turns
    the bound off.
    """

    declared = _selector_entry(bridge_id)
    bound = (
        {
            "max_factor_shift": declared.get("max_factor_shift"),
            "min_factor_shift": declared.get("min_factor_shift"),
            "shift_around": declared.get("shift_around", "one"),
            "out_of_bound": declared.get("out_of_bound", "refuse"),
        }
        if bounded and declared.get("max_factor_shift") is not None
        else {}
    )
    return CrossGrainBridgeSelector(
        bridge_id=str(declared["bridge_id"]),
        concept=str(declared["concept"]),
        higher=dict(declared["higher"]),
        lower=dict(declared["lower"]),
        pair_on=tuple(str(name) for name in declared["pair_on"]),
        paired_values=declared.get("paired_values"),
        **bound,
    )


def us_pass_grains(pass_id: str) -> tuple[str, str]:
    """``(higher grain, lower grain)`` of a declared pass."""

    declared = load_us_cross_grain_declarations()
    for selector in declared["bridge_selectors"]:
        if selector["bridge_id"] == pass_id:
            return str(selector["higher"]["grain"]), str(selector["lower"]["grain"])
    for entry in declared["derived_controls"]:
        if entry["bridge_id"] == pass_id:
            return str(entry["higher_grain"]), str(entry["lower_grain"])
    for entry in declared["same_measurement"]:
        if entry["id"] == pass_id:
            return str(entry["higher_grain"]), str(entry["lower_grain"])
    raise ValueError(f"Unknown US cross-grain pass {pass_id!r}.")


def us_derived_closure_rtol(pass_id: str) -> float:
    """How far the lower rows of a derived-control pass may add up from their row.

    The compile's final check reads it for a derived control whose lower rows
    split the row that they make (``closure_rtol``).
    """

    for entry in load_us_cross_grain_declarations()["derived_controls"]:
        if entry["bridge_id"] == pass_id:
            return float(entry["closure_rtol"])
    raise ValueError(f"Unknown US cross-grain derived control {pass_id!r}.")


def us_bridge_closure_rtol(bridge_id: str) -> float:
    """How far the lower rows of a bridge selector's block may add up from it."""

    return float(_selector_entry(bridge_id)["closure_rtol"])


def us_derivation(pass_id: str) -> str:
    """The declared derivation of the control of a derived-control pass."""

    for entry in load_us_cross_grain_declarations()["derived_controls"]:
        if entry["bridge_id"] == pass_id:
            return str(entry["derive"])
    raise ValueError(f"Unknown US cross-grain derived control {pass_id!r}.")


@dataclass(frozen=True)
class DistrictSoiNesting:
    """The declared choices of the state-to-district SOI pass."""

    vintage_rule: str
    max_factor_shift: float
    min_factor_shift: float
    #: A Historic Table 2 measure id -> the district file's id of the same
    #: IRS column, where the two files name it differently.
    paired_measure_ids: Mapping[str, str]
    closure_rtol: float
    reviewed_crosswalk_sha256: str
    unparented_lower_measures: Mapping[str, str]
    excluded_legs: Mapping[str, str]

    @property
    def factor_band(self) -> float:
        """The bound as a ratio to the median: one plus the highest shift."""

        return 1.0 + self.max_factor_shift


@functools.lru_cache(maxsize=1)
def us_district_soi_nesting() -> DistrictSoiNesting:
    declared = load_us_cross_grain_declarations()
    selector = _selector_entry(DISTRICT_SOI)
    registers = declared["registers"]
    return DistrictSoiNesting(
        vintage_rule=str(selector["vintage_rule"]),
        max_factor_shift=selector["max_factor_shift"],
        min_factor_shift=selector["min_factor_shift"],
        paired_measure_ids=dict(
            (selector.get("paired_values") or {}).get("source_measure_id", {})
        ),
        closure_rtol=selector["closure_rtol"],
        reviewed_crosswalk_sha256=str(
            declared["members"]["congressional_district"]["reviewed_crosswalk_sha256"]
        ),
        unparented_lower_measures=dict(
            registers["unparented_lower_measures"]["entries"]
        ),
        excluded_legs=dict(registers["excluded_legs"]["entries"]),
    )


@dataclass(frozen=True)
class CountySoiNesting:
    """The declared choices of the state-to-county SOI pass."""

    required_measures: tuple[str, ...]
    max_factor_shift: float
    min_factor_shift: float
    #: Absent county -> host county, as five-digit integer codes.
    combined_cells: Mapping[int, int]
    combined_cell_basis: str
    #: How far a county block's sum may sit from its state row at the end of
    #: the compile, relative to the state row.
    closure_rtol: float

    @property
    def factor_band(self) -> float:
        """The bound as a ratio to the median: one plus the highest shift."""

        return 1.0 + self.max_factor_shift


@functools.lru_cache(maxsize=1)
def us_county_soi_nesting() -> CountySoiNesting:
    declared = load_us_cross_grain_declarations()
    combined = [
        cell
        for cell in declared["members"]["county"]["combined"]
        if cell["bridge_id"] == COUNTY_SOI
    ]
    bases = {str(cell["basis"]) for cell in combined}
    if len(bases) > 1:
        raise ValueError("US combined county cells of one pass must share a basis.")
    selector = _selector_entry(COUNTY_SOI)
    return CountySoiNesting(
        required_measures=tuple(
            str(measure) for measure in selector["required_measures"]
        ),
        max_factor_shift=selector["max_factor_shift"],
        min_factor_shift=selector["min_factor_shift"],
        combined_cells={int(cell["absent"]): int(cell["host"]) for cell in combined},
        combined_cell_basis=next(iter(bases), ""),
        closure_rtol=selector["closure_rtol"],
    )


@dataclass(frozen=True)
class PopulationNesting:
    """The declared choices of the population tier (decision 4 of microcosm#1760).

    ``higher_period`` is the period of the Census state rows, which hold the
    level. The district rows are the sums of the districts' ACS age bands, of
    the state rows' year (the ruling of 15 December 2026 on microcosm#2036),
    so their selector declares no year relation. ``ladder_period`` is the year
    of the PUMA ladder, whose county populations give only shares
    (``year_relation`` of the county selector). ``closure_rtol`` is how far a
    block's sum may sit from its state row at the end of the compile, relative
    to the row: the two selectors declare one, as they divide one state row.
    """

    higher_period: str
    ladder_period: str
    closure_rtol: float


@functools.lru_cache(maxsize=1)
def us_population_nesting() -> PopulationNesting:
    district = _selector_entry(DISTRICT_POPULATION)
    county = _selector_entry(COUNTY_POPULATION)
    if "year_relation" in district:
        raise ValueError(
            f"The population selector {DISTRICT_POPULATION!r} declares a "
            "year_relation: its district rows are the sums of the ACS age bands, "
            "of the state rows' year, so they are levels and not shares of "
            "another year (microcosm#2036)."
        )
    if "year_relation" not in county:
        raise ValueError(
            f"The population selector {COUNTY_POPULATION!r} must declare a "
            "year_relation: the ladder's county populations are of another year "
            "than the state rows, and give only shares."
        )
    tolerances = {float(entry["closure_rtol"]) for entry in (district, county)}
    if len(tolerances) != 1:
        raise ValueError(
            f"The population selectors {DISTRICT_POPULATION!r} and "
            f"{COUNTY_POPULATION!r} must agree on closure_rtol: they divide one "
            "state row."
        )
    relation = county["year_relation"]
    return PopulationNesting(
        higher_period=str(relation["higher_period"]),
        ladder_period=str(relation["lower_period"]),
        closure_rtol=next(iter(tolerances)),
    )


@dataclass(frozen=True)
class NationalSoiPair:
    """One quantity that two tables give at national level.

    ``lower_measure`` is the measure id of the state rows and of the US total
    of their own file. ``control_measure`` is the measure id of the newer
    national row, in the record set family ``control_record_set_family``.
    ``source_concept`` is the publisher's concept id of the state rows and of
    their own file's total. ``control_concept`` is that of the control: the
    same, unless the pair declares a concept bridge or names the same concept
    with another id (``concept_bridge`` false). ``control_universe`` is
    the control's return universe where the pair declares a universe bridge,
    and empty otherwise. ``without_control`` says what the rows do where no
    control is bound (``keep`` or ``drop``). ``retire_also`` names record set
    families whose national row of ``lower_measure`` is the same total as the
    own file's, and stops binding with it.
    """

    lower_measure: str
    control_record_set_family: str
    control_measure: str
    source_concept: str
    retire_also: tuple[str, ...]
    control_concept: str = ""
    control_universe: str = ""
    without_control: str = WITHOUT_CONTROL_KEEP
    #: Whether a ``control_concept`` other than ``source_concept`` is another
    #: concept. ``False`` declares one concept that the two tables name with
    #: two ids.
    concept_bridge: bool = True

    def __post_init__(self) -> None:
        if not self.control_concept:
            object.__setattr__(self, "control_concept", self.source_concept)

    @property
    def concept_bridged(self) -> bool:
        """The control measures another concept than the state rows."""

        return self.concept_bridge and self.control_concept != self.source_concept

    @property
    def drops_without_control(self) -> bool:
        return self.without_control == WITHOUT_CONTROL_DROP


@dataclass(frozen=True)
class NationalSoiNesting:
    """The declared choices of the national-to-state SOI pass."""

    pass_id: str
    lower_record_set_family: str
    pairs: tuple[NationalSoiPair, ...]


@functools.lru_cache(maxsize=1)
def us_national_soi_nesting() -> NationalSoiNesting:
    for entry in load_us_cross_grain_declarations()["derived_controls"]:
        if entry["bridge_id"] == NATIONAL_SOI:
            return NationalSoiNesting(
                pass_id=NATIONAL_SOI,
                lower_record_set_family=str(entry["lower_record_set_family"]),
                pairs=tuple(
                    NationalSoiPair(
                        lower_measure=str(pair["lower_measure"]),
                        control_record_set_family=str(
                            pair["control_record_set_family"]
                        ),
                        control_measure=str(pair["control_measure"]),
                        source_concept=str(pair["source_concept"]),
                        retire_also=tuple(
                            str(family) for family in pair.get("retire_also", ())
                        ),
                        control_concept=str(pair.get("control_concept", "")),
                        control_universe=str(pair.get("control_universe", "")),
                        without_control=str(
                            pair.get("without_control", WITHOUT_CONTROL_KEEP)
                        ),
                        concept_bridge=bool(pair.get("concept_bridge", True)),
                    )
                    for pair in entry["pairs"]
                ),
            )
    raise ValueError(f"Unknown US cross-grain derived control {NATIONAL_SOI!r}.")


@dataclass(frozen=True)
class StateAgiBandPartition:
    """The declared partition of a state's all-returns row by AGI band.

    ``member_record_set_prefix`` is the period-free record set id prefix of
    the band rows. A band binds when its lower AGI edge is at least
    ``binding_lower_bound``; the bands below it are members for the
    denominator only.
    """

    partition_id: str
    family: str
    kind: str
    grain: str
    record_set_family: str
    member_record_set_prefix: str
    measures: tuple[str, ...]
    binding_lower_bound: float


@functools.lru_cache(maxsize=2)
def us_state_agi_band_partition(
    partition_id: str = STATE_AGI_BANDS,
) -> StateAgiBandPartition:
    for entry in load_us_cross_grain_declarations()["partitions"]:
        if entry["partition_id"] == partition_id:
            return StateAgiBandPartition(
                partition_id=partition_id,
                family=str(entry["family"]),
                kind=str(entry["kind"]),
                grain=str(entry["grain"]),
                record_set_family=str(entry["record_set_family"]),
                member_record_set_prefix=str(entry["member_record_set_prefix"]),
                measures=tuple(str(measure) for measure in entry["measures"]),
                binding_lower_bound=float(entry["binding_lower_bound"]),
            )
    raise ValueError(f"Unknown US cross-grain partition {partition_id!r}.")


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def us_cross_grain_coverage_violations(
    specs: Iterable[Any],
    *,
    level_key: str = "ledger_geography_level",
    role_key: str = "target_role",
) -> list[dict[str, str]]:
    """Every gap between a set of compiled specs and the declarations.

    ``specs`` are compiled target specs (anything with ``family``, ``value``
    and ``metadata``). The top level of ``grain_precedence`` nests in
    nothing. A family at a lower level is covered by a bridge selector, a
    derived control, a same-measurement entry, a partition, a relation, a
    local route or a known gap. A violation is one of:

    * ``family_level_without_route``: a family has rows at a lower level
      that nothing covers;
    * ``role_at_two_levels_without_relation``: rows of one family and one
      role (``role_key``) are at the top level and at a lower level, and no
      relation names that role, nor a derived control or a known gap that
      lists it under ``roles``. A family is covered as a whole, so without
      this a new role in a covered family would pass unseen;
    * ``stale_declaration``: a relation, a local route or a known gap names
      rows that the specs do not hold;
    * ``partition_without_members``: no row of a partition's family and grain
      is a member of it (``cross_grain_control`` is ``<partition id>#<n>``);
    * ``subset_exceeded``: the parts of a ``subset`` relation sum to more
      than their whole, beyond the declared ``max_excess``;
    * ``subset_whole_not_one_positive_row``: the whole of a ``subset``
      relation is more than one row, or is not positive, so the sum of its
      parts cannot be compared with it.

    What the check does not read: a row with no ``level_key`` in its
    metadata. The rows that a pass makes (the population tier, the county
    households) are such rows, and their pass declares them.

    Returns the violations. The caller decides what one means: this function
    refuses nothing.
    """

    declared = load_us_cross_grain_declarations()
    grains = tuple(declared["grain_precedence"])
    top = grains[0]
    rows: dict[tuple[str, str], list[Any]] = {}
    for spec in specs:
        level = spec.metadata.get(level_key)
        if level is not None:
            rows.setdefault((str(spec.family), str(level)), []).append(spec)
    compiled = {key for key in rows if key[1] != top}
    covered: set[tuple[str, str]] = set()
    for selector in declared["bridge_selectors"]:
        covered.add((str(selector["family"]), str(selector["lower"]["grain"])))
    for entry in (*declared["derived_controls"], *declared["same_measurement"]):
        covered.add((str(entry["family"]), str(entry["lower_grain"])))
    violations: list[dict[str, str]] = []

    def stale(family: str, level: str, where: str) -> None:
        violations.append(
            {
                "kind": "stale_declaration",
                "family": family,
                "level": level,
                "where": where,
            }
        )

    related: set[tuple[str, str]] = set()
    for entry in declared["derived_controls"]:
        # A derived control can name the roles whose rows it controls, as a
        # known gap can.
        key = (str(entry["family"]), str(entry["lower_grain"]))
        for role in entry.get("roles", ()):
            related.add((key[0], str(role)))
            if not any(
                spec.metadata.get(role_key) == role for spec in rows.get(key, ())
            ):
                stale(*key, str(role))
    for relation in declared["relations"]:
        sides = {}
        for target in relation["targets"]:
            family, role, level = _relation_target(str(target), grains)
            related.add((family, role))
            held = [
                spec
                for spec in rows.get((family, level), ())
                if spec.metadata.get(role_key) == role
            ]
            sides[str(target)] = held
            if level != top:
                covered.add((family, level))
            if not held:
                stale(family, level, str(target))
        if relation["relation"] == "subset":
            part, whole = sides[str(relation["part"])], sides[str(relation["whole"])]
            if not part or not whole:
                continue  # A side with no row is a stale declaration, above.
            if len(whole) != 1 or not whole[0].value > 0:
                violations.append(
                    {
                        "kind": "subset_whole_not_one_positive_row",
                        "family": str(whole[0].family),
                        "level": str(whole[0].metadata.get(level_key)),
                        "where": f"{relation['whole']} holds {len(whole)} row(s)",
                    }
                )
                continue
            ratio = math.fsum(spec.value for spec in part) / whole[0].value
            if ratio > 1.0 + float(relation.get("max_excess", 0.0)):
                violations.append(
                    {
                        "kind": "subset_exceeded",
                        "family": str(part[0].family),
                        "level": str(part[0].metadata.get(level_key)),
                        "where": f"{relation['part']} is {ratio!r} of its whole",
                    }
                )
    for target in declared["local_routes"]:
        family, level = _route_target(str(target), grains)
        covered.add((family, level))
        if (family, level) not in rows:
            stale(family, level, str(target))
    active_partitions = set()
    for partition in declared["partitions"]:
        key = (str(partition["family"]), str(partition["grain"]))
        # A registry without the opt-in classes has no national partition
        # to check. The release gate separately requires every enabled cell.
        if partition["partition_id"] == NATIONAL_AGI_CLASSES and not any(
            spec.metadata.get("requires_national_agi_class_rebase") == "true"
            for spec in rows.get(key, ())
        ):
            continue
        covered.add(key)
        prefix = f"{partition['partition_id']}#"
        if not any(
            str(spec.metadata.get("cross_grain_control", "")).startswith(prefix)
            for spec in rows.get(key, ())
        ):
            violations.append(
                {
                    "kind": "partition_without_members",
                    "family": key[0],
                    "level": key[1],
                    "where": str(partition["partition_id"]),
                }
            )
        else:
            active_partitions.add(partition["partition_id"])
    for partition in declared["partitions"]:
        relation = partition.get("independent_of")
        if relation and partition["partition_id"] in active_partitions:
            lower = _partition_by_id(declared, relation["partition_id"])
            if lower["partition_id"] not in active_partitions:
                stale(lower["family"], lower["grain"], lower["partition_id"])
    for entry in declared["known_gaps"]:
        for role in entry.get("roles", ()):
            related.add((str(entry["family"]), str(role)))
            if not any(
                spec.metadata.get(role_key) == role
                for level in entry["levels"]
                for spec in rows.get((str(entry["family"]), str(level)), ())
            ):
                stale(str(entry["family"]), "/".join(entry["levels"]), str(role))
        for level in entry["levels"]:
            key = (str(entry["family"]), str(level))
            covered.add(key)
            if key not in rows:
                stale(*key, str(entry["id"]))
    violations.extend(
        {
            "kind": "family_level_without_route",
            "family": family,
            "level": level,
            "where": "compiled specs",
        }
        for family, level in sorted(compiled - covered)
    )
    # A family is covered as a whole. A role that two levels measure must be
    # named: by a relation of its own, or by a derived control or a known gap
    # that lists it.
    levels_of_role: dict[tuple[str, str], set[str]] = {}
    for (family, level), held in rows.items():
        for spec in held:
            role = spec.metadata.get(role_key)
            if role is not None:
                levels_of_role.setdefault((family, str(role)), set()).add(level)
    for (family, role), levels in sorted(levels_of_role.items()):
        if top in levels and len(levels) > 1 and (family, role) not in related:
            violations.extend(
                {
                    "kind": "role_at_two_levels_without_relation",
                    "family": family,
                    "level": level,
                    "where": f"{family}.{role}",
                }
                for level in sorted(levels - {top})
            )
    return violations


def us_cross_grain_coverage_receipt(specs: Iterable[Any]) -> dict[str, Any]:
    """The coverage of a set of compiled specs, as a receipt.

    It records the violations and never raises on one.
    """

    specs = tuple(specs)
    violations = us_cross_grain_coverage_violations(specs)
    return {
        "declarations": US_CROSS_GRAIN_DECLARATIONS_RESOURCE,
        "checked_specs": len(specs),
        "violations": violations,
        "covered": not violations,
    }

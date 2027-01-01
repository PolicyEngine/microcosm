"""US target nesting on the shared cross-grain operator (microcosm#1760).

A target for a small area must agree with the target of the area that
contains it. Each pass here makes the rows of a lower geography level from a
control at a higher level. The arithmetic and the checks are not here:

- :func:`microcosm.build.cross_grain_controls.reconcile_rows` runs the shared
  operator (:mod:`microcosm.build.cross_grain`) on the rows of a pass and
  says what it did with each row. The operator divides each control among
  its lower rows, bounds the factor of each bridge, refuses a leg that does
  not hold its declared members, and writes the receipt.
- ``us/cross_grain_declarations.json`` declares the passes, under the key
  names of the UK file: the bridge between Historic Table 2 and the district
  file, the bridge between the state rows and the county file, the derived
  control of the county households, and the bridges between each state's
  Census total and the PUMA ladder's district and county populations.

What is here is the US side of each pass: which specs or facts are the
control and the lower rows, which rows a reviewed register keeps off the
surface, and the validation of the county facts. A reconciled row keeps the
``cross_grain_*`` metadata keys that the UK rows keep.

The module reads specs and facts only. It reads no frame and no household.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build import cross_grain_controls as controls
from microcosm.build.cross_grain import (
    CONTROL_KEY,
    EXACT_SIGNATURE_CONTROL,
    FACTOR_KEY,
    MEMBERS_KEY,
    PARENT_KEY,
    VALUE_BEFORE_KEY,
    CrossGrainBridge,
    CrossGrainBridgeSelector,
    CrossGrainPartition,
    CrossGrainRule,
    cross_grain_metadata,
    expand_bridge_selectors,
)
from microcosm.build.cross_grain_controls import SurfaceRow
from microcosm.build.target_adjustments import (
    PublishedTotal,
    Rescale,
    SumOfRows,
    adjust,
    made,
    with_period,
)
from microcosm.build.us_runtime.congressional_district_vintage import (
    CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
    congressional_district_crosswalk_source_plan,
)
from microcosm.build.us_runtime.cross_grain_declarations import (
    COUNTY_ACS_HOUSEHOLDS,
    COUNTY_POPULATION,
    COUNTY_SOI,
    DISTRICT_AGE,
    DISTRICT_POPULATION,
    DISTRICT_SOI,
    NATIONAL_AGI_CLASSES,
    NATIONAL_SOI,
    STATE_AGI_BANDS,
    load_us_cross_grain_declarations,
    us_bridge_selector,
    us_county_soi_nesting,
    us_derivation,
    us_district_soi_nesting,
    us_pass_grains,
    us_population_nesting,
)
from microcosm.build.us_runtime.target_aging import rebased

#: The file a materialize stage writes the operator's receipts to.
NESTING_RECEIPTS_FILENAME = "target_nesting.json"
#: The record-set spec prefix of the IRS SOI congressional-district file.
CD_FILE_RECORD_SET_SPEC_PREFIX = "irs_soi.congressional_district_"

# ---------------------------------------------------------------------------
# One pass on the operator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NestedSurface:
    """The specs of one nested surface, its receipt and the operator's."""

    specs: tuple
    receipt: dict
    operator_receipt: dict


def geography_id(grain: str, code: str) -> str:
    """A surface geography id that cannot collide across grains."""

    return f"{grain}:{code}"


def _own_measurement(target_id: str) -> dict[str, Any]:
    """A measurement that only this target has.

    A US target is one source's rows of one concept. Two sources have two
    measurements, so only a declared bridge ties them. One target at two
    levels is one measurement at both.
    """

    return {"measurement": {"concept": target_id, "filters": []}}


def run_pass(
    pass_id: str,
    rows: Sequence[SurfaceRow],
    *,
    bound_higher_targets: Iterable[str],
    legs: Mapping[str, str],
    bridges: Sequence[CrossGrainBridge] = (),
    expected_members: Mapping[str, Mapping[str, frozenset[str]]] | None = None,
    measurements: Mapping[str, str] | None = None,
    covered_legs: Mapping[str, Sequence[str]] | None = None,
    licensed_empty_legs: Mapping[str, frozenset[str]] | None = None,
    partitions: Sequence[CrossGrainPartition] = (),
) -> tuple[list[controls.RowOutcome], dict[str, Any]]:
    """Run one declared pass on the shared operator.

    ``legs`` maps each lower geography to the control geography it sits
    under. ``measurements`` names the measurement of a target where it is
    not the target's own. A control geography covers its own leg;
    ``covered_legs`` names the legs of one that covers others (a country
    over its states, each of which is a leg). ``licensed_empty_legs`` names,
    for a lower target, the covered legs where it has no row: a state with no
    row of a quantity takes no share of its control. ``partitions`` run on
    the result, at the geography of their parent. Returns the outcome of
    each row and the operator's receipt.
    """

    declarations = load_us_cross_grain_declarations()
    control_grains = tuple(declarations["control_grains"])
    rule = CrossGrainRule(
        grain_precedence=tuple(declarations["grain_precedence"]),
        signature_fields=tuple(declarations["signature_fields"]),
        bridges=tuple(bridges),
        leg_of_area=legs.__getitem__,
        parent_geography_legs={
            **{
                row.geography_id: (row.geography_id,)
                for row in rows
                if row.grain in control_grains
            },
            **{area: tuple(covered) for area, covered in (covered_legs or {}).items()},
        },
        control_grains=control_grains,
    )
    outcomes, receipt = controls.reconcile_rows(
        rows,
        tuple(dict.fromkeys(bound_higher_targets)),
        {
            row.target_id: _own_measurement(
                (measurements or {}).get(row.target_id, row.target_id)
            )
            for row in rows
        },
        rule,
        expected_members=expected_members,
        licensed_empty_legs=licensed_empty_legs,
        partitions=partitions,
    )
    _record(pass_id, receipt)
    return outcomes, receipt


def bounded_selector(pass_id: str, factor_band: float) -> CrossGrainBridgeSelector:
    """The declared selector of a pass, with the bound that a caller asks for.

    ``factor_band`` is the bound as a ratio to the median factor: a leg may
    sit between ``1 / factor_band`` and ``factor_band`` of it. The declared
    band gives the declared selector. An infinite band turns the bound off.
    """

    if math.isinf(factor_band):
        return us_bridge_selector(pass_id, bounded=False)
    declared = us_bridge_selector(pass_id)
    if factor_band == 1.0 + declared.max_factor_shift:
        return declared
    return replace(
        declared,
        max_factor_shift=factor_band - 1.0,
        min_factor_shift=1.0 / factor_band - 1.0,
    )


def bound_limits(
    bridge: CrossGrainBridge | CrossGrainBridgeSelector,
) -> tuple[float, float]:
    """The lowest and the highest ratio to its reference that a bound allows."""

    if bridge.max_factor_shift is None:
        return 0.0, math.inf
    lowest = (
        -bridge.max_factor_shift
        if bridge.min_factor_shift is None
        else bridge.min_factor_shift
    )
    return 1.0 + lowest, 1.0 + bridge.max_factor_shift


def refuse_unpaired(
    pass_id: str,
    unpaired: Mapping[str, Sequence[str]],
    *,
    own_control: Iterable[str] = (),
) -> None:
    """Refuse a lower target that the declared selector gives no higher target.

    ``own_control`` names the lower targets that a row of their own
    measurement controls: they need no bridge.
    """

    left = sorted(set(unpaired.get(pass_id, ())) - set(own_control))
    if left:
        raise ValueError(
            f"US cross-grain pass {pass_id!r} pairs no higher target with "
            f"lower target(s) {left[:5]}; their rows would have no control."
        )


#: The derivations of a derived control, by their declared name.
DERIVATIONS = {
    "sum_of_lower_rows": controls.sum_of_lower_rows,
    "scaled": controls.scaled_control,
}


def bridge_receipt(
    bridge_id: str,
    bridge: CrossGrainBridge | CrossGrainBridgeSelector,
    unbound: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """What a surface receipt says of its bridge: the bound, and the legs it unbound."""

    return {
        "bridge_id": bridge_id,
        "max_factor_shift": bridge.max_factor_shift,
        "min_factor_shift": bridge.min_factor_shift,
        "shift_around": bridge.shift_around,
        "out_of_bound": bridge.out_of_bound,
        "unbound": sorted(unbound, key=lambda row: (row["concept"], row["state_fips"])),
    }


# ---------------------------------------------------------------------------
# The operator's receipts
# ---------------------------------------------------------------------------

_RECEIPTS: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "us_target_nesting_receipts", default=None
)


def start_nesting_receipts() -> list[dict[str, Any]]:
    """Start a fresh record of the nesting passes that run from here on.

    A stage calls this first and writes the list with
    :func:`write_nesting_receipts` when its targets are made. Without a call,
    nothing is recorded.
    """

    receipts: list[dict[str, Any]] = []
    _RECEIPTS.set(receipts)
    return receipts


def stop_nesting_receipts() -> None:
    """End the record that :func:`start_nesting_receipts` started."""

    _RECEIPTS.set(None)


def _record(pass_id: str, receipt: Mapping[str, Any]) -> None:
    receipts = _RECEIPTS.get()
    if receipts is not None:
        receipts.append(
            {
                "pass": pass_id,
                "operator_receipt": dict(receipt),
            }
        )


def record_pass_receipt(pass_id: str, receipt: Mapping[str, Any]) -> None:
    """Record a pass's own receipt, beside the operator's receipts.

    For a pass that also stops rows from binding or leaves declared pairs as
    they are: the operator's receipt does not say so. Without a record
    started by :func:`start_nesting_receipts`, this does nothing.
    """

    receipts = _RECEIPTS.get()
    if receipts is not None:
        receipts.append({"pass": pass_id, "pass_receipt": dict(receipt)})


@contextlib.contextmanager
def nesting_record() -> Iterator[list[dict[str, Any]]]:
    """The record of the nesting passes that run in the block.

    Inside a record that a stage started, the passes of the block join it.
    Without one, the block has a record of its own, which ends with it.
    """

    receipts = _RECEIPTS.get()
    if receipts is not None:
        yield receipts
        return
    receipts = start_nesting_receipts()
    try:
        yield receipts
    finally:
        stop_nesting_receipts()


def last_pass_receipt(
    receipts: Sequence[Mapping[str, Any]], pass_id: str
) -> dict[str, Any] | None:
    """The pass receipt that ``pass_id`` recorded last, or ``None``."""

    for entry in reversed(receipts):
        if entry.get("pass") == pass_id and "pass_receipt" in entry:
            return dict(entry["pass_receipt"])
    return None


def write_nesting_receipts(
    checkpoint_dir: Path, receipts: Sequence[Mapping[str, Any]]
) -> Path:
    """Write the recorded receipts beside the stage's other files.

    The file is a receipt only. No stage reads it, and it is not part of the
    run identity.
    """

    path = Path(checkpoint_dir) / NESTING_RECEIPTS_FILENAME
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "operator": "microcosm.build.cross_grain",
                "declarations": "us/cross_grain_declarations.json",
                "passes": list(receipts),
            },
            indent=2,
        )
    )
    return path


# ---------------------------------------------------------------------------
# State to congressional district: IRS SOI (issue row 5)
# ---------------------------------------------------------------------------

#: The sources of a district SOI target, as the declared selector names them.
STATE_SURFACE = "state_surface"
LOWER_FILE = "lower_file"
#: An SOI row at country level of the state rows' own file, other than its
#: total: a part of that total, in the one call over the SOI levels.
COUNTRY_SURFACE = "country_surface"
#: The lower file's own state total, where it is the parent of its districts.
LOWER_FILE_STATE = "lower_file_state"
#: The fields of a concept identity, in its order. The district bridge
#: selector pairs a higher and a lower target on these fields.
IDENTITY_FIELDS = (
    "source_measure_id",
    "agi_lower_bound",
    "agi_upper_bound",
    "filing_status",
    "eitc_child_count",
)


def crosswalk_district_sets(crosswalk: pd.DataFrame):
    """(source districts per state, target districts per state) as SSDD."""

    source: dict[str, set[str]] = defaultdict(set)
    target: dict[str, set[str]] = defaultdict(set)
    for source_id, target_id in zip(
        crosswalk["source_geography_id"].astype(str),
        crosswalk["target_geography_id"].astype(str),
        strict=True,
    ):
        source[source_id[-4:-2]].add(source_id[-4:])
        target[target_id[-4:-2]].add(target_id[-4:])
    return dict(source), dict(target)


def _factor_summary(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "n": int(array.size),
        "min": float(array.min()),
        "median": float(np.median(array)),
        "max": float(array.max()),
    }


def _identity_attributes(identity: tuple[str, ...]) -> dict[str, str]:
    if len(identity) != len(IDENTITY_FIELDS):
        raise ValueError(
            f"A district SOI concept identity has {len(IDENTITY_FIELDS)} fields "
            f"({IDENTITY_FIELDS}), got {identity!r}."
        )
    return dict(zip(IDENTITY_FIELDS, identity, strict=True))


def _require_one_loss_concept(
    specs: Sequence[Any], children: Sequence[int], *, identity, state: str
) -> None:
    """Refuse district rows of one state row that are two concepts of the loss.

    The loss of the local release keeps the districts of one state row in one
    concept group, and its concept holds the row's file and the spelling of
    each ledger filter (``district_concept_identity`` of
    :mod:`~microcosm.build.us_runtime.target_loss_weights`). Two files (two
    plans, or two publications) divide two totals (review of microcosm#1791,
    round 1, C1), and one filter written two ways is two concepts to that loss.
    It would refuse the block after the engine pass, so the compile refuses
    it here.
    """

    from microcosm.build.us_runtime.target_loss_weights import (
        DISTRICT_CONCEPT_IDENTITY_KEYS,
        district_concept_identity,
    )

    if len({district_concept_identity(specs[index]) for index in children}) == 1:
        return
    keys = {
        *DISTRICT_CONCEPT_IDENTITY_KEYS,
        *(
            key
            for index in children
            for key in specs[index].metadata
            if key.startswith("ledger_filter_")
        ),
    }
    differ = sorted(
        key
        for key in keys
        if len({specs[index].metadata.get(key) for index in children}) > 1
    )
    raise ValueError(
        f"District rows of {identity} in state {state} differ in "
        f"{', '.join(differ) or 'their family, entity, period or filter'}; the "
        "districts of one state row are one concept of the local loss (one "
        "file, and one spelling of each ledger filter)."
    )


def is_cd_file_spec(spec) -> bool:
    """Whether a spec comes from the IRS SOI congressional-district file."""

    spec_id = spec.metadata.get("ledger_layout_record_set_spec_id") or ""
    return str(spec_id).startswith(CD_FILE_RECORD_SET_SPEC_PREFIX)


def _ledger_filter_rules():
    """The rules the ``irs_soi`` slice reads; imported here, not at the top,
    because that module imports the compile that imports this one."""

    from microcosm.build.us_runtime import ledger_filter_rules

    return ledger_filter_rules


def is_state_surface_spec(spec) -> bool:
    """Whether a spec is a row of the IRS SOI state surface.

    It is an IRS SOI row at state level that names its state and the record
    set of its contract, outside the congressional-district file: the test of
    the ``soi`` clause of the local ``state`` mode
    (``us/spec/target_sets.yaml``). Historic Table 2 gives these rows.
    """

    metadata = spec.metadata
    state_level, _district_level = us_pass_grains(DISTRICT_SOI)
    return (
        spec.family == "irs_soi"
        and metadata.get("ledger_geography_level") == state_level
        and bool(metadata.get("state_fips"))
        and bool(metadata.get("ledger_layout_record_set_spec_id"))
        and not is_cd_file_spec(spec)
    )


# ---------------------------------------------------------------------------
# The SOI levels in one call: country, state and congressional district
# ---------------------------------------------------------------------------

#: The label of the operator's receipt of the one call over the SOI levels.
SOI_LEVELS = "irs_soi_levels"
#: The label of the operator's receipt of the call over the district file's
#: AGI classes, which runs after the one call (microcosm#1731).
SOI_DISTRICT_AGI_CLASSES = "irs_soi_district_agi_classes"
#: The metadata key of a district row whose control is the sum of several
#: state rows: their names, lowest band first, joined by commas. Such a row
#: names no single parent (``cross_grain_parent``), so the ACS local release
#: materializes it directly (microcosm#1731).
PARENTS_KEY = "cross_grain_parents"


def parents_of(spec) -> tuple[str, ...]:
    """The names of the state rows a district row is divided from.

    One name (``cross_grain_parent``), the names of a row whose control is
    the sum of several (``cross_grain_parents``), or none.
    """

    metadata = spec.metadata
    if metadata.get(PARENT_KEY) is not None:
        return (str(metadata[PARENT_KEY]),)
    joined = metadata.get(PARENTS_KEY)
    return tuple(str(joined).split(",")) if joined else ()


def is_agi_class(identity: Sequence[str]) -> bool:
    """Whether an SOI concept identity is of a bounded AGI class.

    An all-income row runs from minus to plus infinity
    (:func:`microcosm.build.us_runtime.ledger_filter_rules.soi_concept_identity`).
    """

    return identity[1] != repr(-math.inf) or identity[2] != repr(math.inf)


@dataclass(frozen=True)
class ShareLeg:
    """One quantity whose rows keep their shares of their own total.

    ``control_value`` is the level that the control source gives the whole
    quantity. ``total_value`` is the total of the rows' own source, of which
    the rows are parts (they need not be all its parts). ``rows`` are the
    positions of the rows in the specs of the call: state rows for a
    national leg, country rows for a national part.
    """

    concept: str
    control_name: str
    control_value: float
    total_name: str
    total_value: float
    rows: tuple[int, ...]


@dataclass(frozen=True)
class StatePartition:
    """The rows of one state that divide a state row of the call.

    ``partition_id`` is the declared partition. ``parent`` is the position of
    the state row in the specs of the call, and ``members`` the positions of
    the member rows that bind. ``others`` are the members that are not specs:
    they bind nothing and enter the denominator only, each as its concept
    identity and its value.
    """

    partition_id: str
    parent: int
    members: tuple[int, ...]
    others: tuple[tuple[tuple[str, ...], float], ...] = ()


@dataclass(frozen=True)
class SoiLevels:
    """What the one call made of the IRS SOI rows of a list of specs.

    ``specs`` has one entry for each spec that the call read, in its order:
    the spec after the call, or ``None`` where the row leaves. ``national``
    has the receipt block of each national leg, and ``parts`` that of each
    national part, in the order given. ``partitions`` has one receipt block
    for each declared partition of the state partitions. ``district`` is the
    receipt of the district surface, and ``operator`` the operator's receipt
    of the one call. With county facts, ``added`` has the rows that the
    county tier made, the SOI county rows and then the households rows, and
    ``county`` and ``households`` are their receipts. With the ladder's
    populations, ``added`` then has the population rows (each state's total,
    then its district and county rows), and ``population`` is their receipt.
    """

    specs: tuple
    national: tuple[dict[str, Any], ...]
    district: dict[str, Any]
    operator: dict[str, Any]
    parts: tuple[dict[str, Any], ...] = ()
    partitions: tuple[dict[str, Any], ...] = ()
    added: tuple = ()
    county: dict[str, Any] | None = None
    households: dict[str, Any] | None = None
    population: dict[str, Any] | None = None

    @property
    def kept(self) -> list:
        """The specs that stay, in their order."""

        return [spec for spec in self.specs if spec is not None]


def nest_soi_levels(
    specs: Sequence,
    national_legs: Sequence[ShareLeg] = (),
    *,
    crosswalk: pd.DataFrame | None,
    national_parts: Sequence[ShareLeg] = (),
    state_partitions: Sequence[StatePartition] = (),
    crosswalk_sha256: str | None = None,
    factor_band: float | None = None,
    state_surface_predicate: Callable[[object], bool] = is_state_surface_spec,
    closure_report: Callable[[Sequence], list[dict]] | None = None,
    county_facts: Iterable[Mapping[str, Any]] | None = None,
    target_period: int | str | None = None,
    county_factor_band: float | None = None,
    combined_cells: Mapping[int, int] | None = None,
    population_ladder: LadderPopulations | None = None,
) -> SoiLevels:
    """Reconcile the IRS SOI rows of every level in one call of the operator.

    The shared operator (:mod:`microcosm.build.cross_grain`) reconciles the
    tiers top down in one call, so a state row is moved to its national
    control before it controls its districts:

    - **Country to state** (``NATIONAL_SOI``). Each leg of ``national_legs``
      is a quantity whose newer national row is its control. The control of
      the leg's state rows is derived, of the kind ``scaled``: the national
      value times the state rows' share of their own file's total. The
      operator divides it among them, so each state row takes one factor and
      keeps its share, and the state rows are not scaled to sum to the
      national row. A state with no row of the quantity takes no share: its
      leg is licensed empty.
    - **The own file's other country rows** (``national_parts``). A country
      row of the state rows' own file other than its total (an AGI band of
      the US row) is a part of that total. The rows of a part are the
      members of an exhaustive partition whose parent is derived the same
      way: the national value times their share of the total. So each takes
      the factor of its leg.
    - **Partitions of a state row** (``state_partitions``). The rows of one
      state that divide a state row (its AGI bands) are the members of an
      exhaustive partition of that row, whose value they take as the tiers
      leave it. The members that bind nothing enter the denominator only.
      The states whose members are the same concepts share one partition of
      the operator, ``<partition id>#<n>``. A partition runs after the tiers,
      so a member is no row of another tier.
    - **State to congressional district** (``DISTRICT_SOI``). Historic Table
      2 supplies a state concept's level wherever it has that concept. The
      district file then supplies only each district's share of its state.
      The declared bridge ties the two files, one bridge for each concept. A
      state whose factor is outside the bridge's bound around the median
      across states is unbound: its district rows leave and the receipt names
      them. A concept that Historic Table 2 lacks in every state keeps the
      district file's own state row as its parent. Reviewed registers keep
      some district rows off: the district rows of a state that is at-large
      on the source plan, of an excluded state, and of a measure with no
      state parent.
    - **State to county** (``COUNTY_SOI`` and ``COUNTY_ACS_HOUSEHOLDS``),
      only with ``county_facts``, the pinned county facts that a county run
      passes (microcosm#922). The counties are those of the facts' ACS
      households table. The county file's rows of a measure and tax year are
      shares of the broad state row of that measure, whose tax year pairs it
      (the declared bridge ``state_soi_vs_county_file``, with its bound
      around the median across states). A state whose factor is outside the
      bound keeps its state row, and its county rows of that measure leave.
      Each state's households row is new: the sum of its counties'
      estimates, which its county rows then divide. These rows are new
      specs (``added``). A county row is a child: it never moves a row that
      the call makes without the county facts.
    - **State to district and county: population** (``DISTRICT_POPULATION``
      and ``COUNTY_POPULATION``), only with ``population_ladder``, the PUMA
      ladder's populations that a local run passes (decision 4). Each
      state's total is new: the sum of its Census PEP age rows. Each of its
      districts' rows is the sum of the district's ACS age bands, which the
      compile has nested in the state's Census age groups before the call
      (``DISTRICT_AGE``; the ruling of 15 December 2026 on microcosm#2036):
      they are of the state rows' year and sum to its total. The ladder's
      county populations, where the run passes them, divide it too: the
      ladder is of 2020 and the state rows of 2024, as the county selector
      declares (``year_relation``), so the ladder gives only shares. These
      rows are new specs too, after the county rows. A population row never
      moves a row that the call makes without the ladder.

    A row that is not an IRS SOI row at state or district level passes as it
    is. A district row that is not of the district file is refused, outside
    the states that are at-large on the source plan: no declared bridge ties
    it to a state row. A district-file state row of a concept that Historic
    Table 2 carries leaves: one state concept has one vintage.

    Args:
        specs: The specs of a compile, or of a surface.
        national_legs: The country-to-state legs; their ``rows`` are
            positions in ``specs``.
        national_parts: The country rows of the legs' own file other than
            its totals, one entry for each quantity.
        state_partitions: One entry for each state row that its members
            divide.
        crosswalk: The CD crosswalk the compile used, from the district
            file's plan onto the current plan; it names each state's
            source-plan and current-plan districts. ``None`` is refused when
            a district row is among ``specs``.
        crosswalk_sha256: Recorded in the receipt.
        factor_band: The bound as a ratio to the median factor: a state may
            sit between ``1 / factor_band`` and ``factor_band`` of it.
            Infinity turns the bound off. The default is the declared band.
        state_surface_predicate: Which specs are the state surface.
        closure_report: Every (state parent, district rows) block of the
            result and whether it adds up; a block that does not is refused.
            The default is :func:`district_block_closure` at the declared
            tolerance.
        county_facts: The rows of the pinned county facts, or ``None`` for
            no county tier.
        target_period: The build period, the period of the households rows
            (counts that no aging moves). Needed with ``county_facts``.
        county_factor_band: The bound of the county bridge, as
            ``factor_band`` is that of the district bridge. The default is
            the declared band.
        combined_cells: Absent county -> host county; the default is the
            declared cells.
        population_ladder: The ladder's district and county populations, or
            ``None`` for no population tier. It needs the crosswalk, whose
            current plan must have the ladder's districts, and the districts'
            ACS age bands among ``specs``, nested and of those districts. With
            county facts the ladder's counties must be theirs.

    Raises:
        ValueError: If a district row of a state with districts is not of
            the district file, if district rows come without a crosswalk, if
            two rows of one file measure one concept in one state, if a
            district concept is not complete in a state, if its district
            rows disagree on what they materialize, if a parent's
            materialization differs from its children's, if a concept takes
            its parent from two sources, if a national leg holds a row that
            is not of the state surface or not all the state rows of its
            concept, if a national part holds a row that is not at country
            level or two rows of one concept, if two legs or parts have one
            concept, if a state partition's parent or members are not state
            rows of one state, if its members repeat a concept or are rows of
            another tier, if the county facts lack a table of the county
            tier, a state row that every state must carry or a county of a
            block, or if the operator refuses a block (rows that sum to zero
            under a control that is not zero, or a sign conflict).
    """

    rules = _ledger_filter_rules()
    concept_identity = rules.soi_concept_identity
    materializer_semantics = rules.soi_materializer_semantics
    nesting = us_district_soi_nesting()
    state_level, district_level = us_pass_grains(DISTRICT_SOI)
    country_level, national_lower_level = us_pass_grains(NATIONAL_SOI)
    if national_lower_level != state_level:
        raise ValueError(
            f"The national SOI pass nests {national_lower_level!r} rows and the "
            f"district pass nests rows under {state_level!r}; one call needs "
            "one state level."
        )
    if factor_band is None:
        factor_band = nesting.factor_band
    if closure_report is None:

        def closure_report(surface: Sequence) -> list[dict]:
            return district_block_closure(surface, rtol=nesting.closure_rtol)

    unparented = nesting.unparented_lower_measures
    excluded_states = nesting.excluded_legs
    paired = nesting.paired_measure_ids

    out: list = list(specs)
    dropped: Counter = Counter()
    dropped_examples: dict[str, str] = {}

    def drop(index: int, reason: str) -> None:
        dropped[reason] += 1
        dropped_examples.setdefault(reason, specs[index].name)
        out[index] = None

    ht2_state: list[int] = []
    cd_file_state: list[int] = []
    cd_rows: list[int] = []
    unplaced: list[int] = []
    for index, spec in enumerate(specs):
        if spec.family != "irs_soi":
            continue
        level = spec.metadata.get("ledger_geography_level")
        if state_surface_predicate(spec):
            ht2_state.append(index)
        elif is_cd_file_spec(spec) and level == state_level:
            cd_file_state.append(index)
        elif is_cd_file_spec(spec) and level == district_level:
            cd_rows.append(index)
        elif level == district_level:
            unplaced.append(index)
    if cd_rows and crosswalk is None:
        raise ValueError(
            f"{len(cd_rows)} district row(s) of the IRS SOI district file, e.g. "
            f"{specs[cd_rows[0]].name}, and no congressional-district crosswalk. "
            "A district row nests in its state row, and the crosswalk names the "
            "districts of each state."
        )
    source_districts, target_districts = (
        crosswalk_district_sets(crosswalk) if crosswalk is not None else ({}, {})
    )
    at_large_source_states = sorted(
        state for state, districts in source_districts.items() if len(districts) == 1
    )
    # In a state with one seat on the source plan, a district row is a copy
    # of a state row, whichever file gives it: the crosswalk fills such a
    # seat from a state total where a file gives no row there. The register
    # keeps it off.
    refused = []
    for index in unplaced:
        if str(specs[index].metadata.get("state_fips")) in at_large_source_states:
            drop(index, "at_large_on_source_plan")
        else:
            refused.append(index)
    if refused:
        raise ValueError(
            f"{len(refused)} IRS SOI district row(s), e.g. "
            f"{specs[refused[0]].name}, are not of the congressional-district "
            f"file ({CD_FILE_RECORD_SET_SPEC_PREFIX}*). A district row nests in "
            "its state row through the district file's bridge, and these rows "
            "have no bridge."
        )

    # A Historic Table 2 row is keyed by the district file's id of its
    # concept: the declared selector maps the ids that the files name
    # differently.
    ht2_by_key: dict[tuple, int] = {}
    for index in ht2_state:
        spec = specs[index]
        identity = concept_identity(spec)
        key = (
            spec.metadata["state_fips"],
            (paired.get(identity[0], identity[0]), *identity[1:]),
        )
        if key in ht2_by_key:
            raise ValueError(
                f"Two Historic Table 2 state specs measure {key}: "
                f"{specs[ht2_by_key[key]].name} and {spec.name}."
            )
        ht2_by_key[key] = index
    cd_file_state_by_key: dict[tuple, int] = {}
    for index in cd_file_state:
        spec = specs[index]
        key = (spec.metadata["state_fips"], concept_identity(spec))
        if key in cd_file_state_by_key:
            raise ValueError(
                f"Two district-file state specs measure {key}: "
                f"{specs[cd_file_state_by_key[key]].name} and {spec.name}."
            )
        cd_file_state_by_key[key] = index

    # Which district rows enter the surface: the reviewed registers. A row of
    # an AGI class nests in its state's bands, after the partitions
    # (:func:`_nest_district_agi_classes`).
    kept_cd_by_key: dict[tuple, list[int]] = defaultdict(list)
    kept_class_by_key: dict[tuple, list[int]] = defaultdict(list)
    for index in cd_rows:
        metadata = specs[index].metadata
        measure = str(metadata.get("source_measure_id"))
        state = str(metadata["state_fips"])
        if measure in unparented:
            drop(index, f"no_state_parent:{measure}")
        elif state in at_large_source_states:
            drop(index, "at_large_on_source_plan")
        elif state in excluded_states:
            drop(index, f"excluded_state:{state}")
        else:
            identity = concept_identity(specs[index])
            kept = kept_class_by_key if is_agi_class(identity) else kept_cd_by_key
            kept[(state, identity)].append(index)

    # The surface: one row for each spec in it, and one derived control row
    # for each national leg.
    rows: list[SurfaceRow] = []
    spec_of_row: list[int | None] = []
    row_of_spec: dict[int, int] = {}

    def add_row(index: int | None, row: SurfaceRow) -> int:
        if index is not None and index in row_of_spec:
            position = row_of_spec[index]
            if rows[position].target_id != row.target_id:
                raise ValueError(
                    f"{specs[index].name} would be a row of two targets, "
                    f"{rows[position].target_id!r} and {row.target_id!r}."
                )
            return position
        rows.append(row)
        spec_of_row.append(index)
        if index is not None:
            row_of_spec[index] = len(rows) - 1
        return len(rows) - 1

    bridges: list[CrossGrainBridge] = []
    bound: list[str] = []
    measurements: dict[str, str] = {}

    # Country to state.
    derive = DERIVATIONS[us_derivation(NATIONAL_SOI)]
    country_area = geography_id(country_level, "US")
    covered: dict[str, None] = {}
    national: list[tuple[ShareLeg, str, float, list[int]]] = []
    repeated = sorted(
        concept
        for concept, count in Counter(
            leg.concept for leg in (*national_legs, *national_parts)
        ).items()
        if count > 1
    )
    if repeated:
        raise ValueError(
            f"The national legs and parts name the concept(s) {repeated} more "
            "than once; one concept has one derived control."
        )
    for leg in national_legs:
        if not leg.rows:
            raise ValueError(
                f"The national leg {leg.concept!r} holds no state row; a leg "
                "with no row below its control is not passed."
            )
        for index in leg.rows:
            if not state_surface_predicate(specs[index]):
                raise ValueError(
                    f"{specs[index].name} is a row of the national leg "
                    f"{leg.concept!r} and is not a row of the state surface."
                )
        identities = {concept_identity(specs[index]) for index in leg.rows}
        states = Counter(str(specs[index].metadata["state_fips"]) for index in leg.rows)
        if len(identities) != 1 or max(states.values()) > 1:
            raise ValueError(
                f"The state rows of the national leg {leg.concept!r} measure "
                f"{len(identities)} concept(s) and give some state "
                f"{max(states.values())} rows; a leg is one concept, one row "
                "for each state."
            )
        (identity,) = identities
        lower_id = f"{STATE_SURFACE}|{'|'.join(identity)}"
        higher_id = f"{NATIONAL_SOI}|{leg.concept}#scaled"
        try:
            control = derive(
                leg.control_value,
                controls.sum_of_lower_rows(specs[index].value for index in leg.rows),
                leg.total_value,
            )
        except ValueError as error:
            raise ValueError(
                f"{NATIONAL_SOI}, {leg.concept!r} ({leg.control_name} over "
                f"{leg.total_name}): {error}"
            ) from error
        add_row(None, SurfaceRow(country_level, country_area, higher_id, control))
        positions = []
        for index in leg.rows:
            area = geography_id(state_level, str(specs[index].metadata["state_fips"]))
            covered[area] = None
            positions.append(
                add_row(
                    index,
                    SurfaceRow(state_level, area, lower_id, float(specs[index].value)),
                )
            )
        bridges.append(
            CrossGrainBridge(
                bridge_id=f"{NATIONAL_SOI}:{leg.concept}",
                concept=leg.concept,
                higher_target_ids=(higher_id,),
                lower_side=lower_id,
            )
        )
        bound.extend((higher_id, lower_id))
        measurements[higher_id] = higher_id
        measurements[lower_id] = lower_id
        national.append((leg, lower_id, control, positions))

    # The own file's other country rows: the members of a partition of a
    # derived parent, the control times their share of the own total.
    partitions: list[CrossGrainPartition] = []
    parts: list[tuple[ShareLeg, str, float, list[int]]] = []
    for leg in national_parts:
        if not leg.rows:
            raise ValueError(
                f"The national part {leg.concept!r} holds no country row; a "
                "part with no row is not passed."
            )
        identities = []
        for index in leg.rows:
            spec = specs[index]
            if (
                spec.family != "irs_soi"
                or spec.metadata.get("ledger_geography_level") != country_level
                or spec.metadata.get("state_fips")
            ):
                raise ValueError(
                    f"{spec.name} is a row of the national part {leg.concept!r} "
                    f"and is not an IRS SOI row at {country_level} level."
                )
            identities.append(concept_identity(spec))
        if len(set(identities)) != len(identities):
            raise ValueError(
                f"The national part {leg.concept!r} holds two rows of one "
                "concept; a part is one row of each concept."
            )
        parent_id = f"{NATIONAL_SOI}|{leg.concept}#scaled"
        partition_id = f"{NATIONAL_SOI}:{leg.concept}"
        try:
            control = derive(
                leg.control_value,
                controls.sum_of_lower_rows(specs[index].value for index in leg.rows),
                leg.total_value,
            )
        except ValueError as error:
            raise ValueError(
                f"{NATIONAL_SOI}, {leg.concept!r} ({leg.control_name} over "
                f"{leg.total_name}): {error}"
            ) from error
        add_row(None, SurfaceRow(country_level, country_area, parent_id, control))
        member_ids = tuple(
            f"{COUNTRY_SURFACE}|{'|'.join(identity)}" for identity in identities
        )
        positions = [
            add_row(
                index,
                SurfaceRow(
                    country_level, country_area, member_id, float(specs[index].value)
                ),
            )
            for index, member_id in zip(leg.rows, member_ids, strict=True)
        ]
        partitions.append(
            CrossGrainPartition(
                partition_id=partition_id,
                parent_target_id=parent_id,
                member_target_ids=member_ids,
            )
        )
        parts.append((leg, partition_id, control, positions))

    # State to congressional district.
    selector = bounded_selector(DISTRICT_SOI, factor_band)
    blocks: list[tuple] = []
    legs: dict[str, str] = {}
    expected: dict[str, dict[str, frozenset[str]]] = {}
    targets: dict[str, dict[str, str]] = {}
    parent_source: dict[tuple, str] = {}
    parent_of_lower: dict[str, str] = {}
    block_states: dict[str, set[str]] = defaultdict(set)
    for key in sorted(kept_cd_by_key):
        state, identity = key
        children = sorted(
            kept_cd_by_key[key],
            key=lambda index: specs[index].metadata["congressional_district_geoid"],
        )
        semantics = {materializer_semantics(specs[index]) for index in children}
        if len(semantics) != 1:
            raise ValueError(
                f"District rows of {identity} in state {state} materialize "
                f"differently: {sorted(map(repr, semantics))}."
            )
        (child_semantics,) = semantics
        _require_one_loss_concept(specs, children, identity=identity, state=state)
        lower_id = f"{LOWER_FILE}|{'|'.join(identity)}"
        state_area = geography_id(state_level, state)
        members = frozenset(
            geography_id(district_level, district)
            for district in target_districts.get(state, ())
        )
        parent = ht2_by_key.get(key)
        source = STATE_SURFACE
        if parent is None:
            parent = cd_file_state_by_key.get(key)
            source = LOWER_FILE_STATE
            if parent is None:
                raise ValueError(
                    f"District concept {identity} in state {state} has no "
                    "state parent in either vintage."
                )
        if parent_source.setdefault(identity, source) != source:
            raise ValueError(
                f"District concept {identity} takes its state parent from "
                "Historic Table 2 in some states and from the district file in "
                "others; one concept has one parent source."
            )
        if materializer_semantics(specs[parent]) != child_semantics:
            raise ValueError(
                f"State parent {specs[parent].name} materializes differently "
                f"from its district rows ({identity}, state {state})."
            )
        parent_identity = concept_identity(specs[parent])
        higher_id = f"{source}|{'|'.join(parent_identity)}"
        targets[higher_id] = {
            "source": source,
            "grain": state_level,
            **_identity_attributes(parent_identity),
        }
        targets[lower_id] = {
            "source": LOWER_FILE,
            "grain": district_level,
            **_identity_attributes(identity),
        }
        # The lower file's own state total has the measurement of its
        # district rows, so the operator ties them with no bridge.
        measurements[higher_id] = lower_id if source == LOWER_FILE_STATE else higher_id
        measurements[lower_id] = lower_id
        bound.append(higher_id)
        add_row(
            parent,
            SurfaceRow(state_level, state_area, higher_id, float(specs[parent].value)),
        )
        positions = []
        for child in children:
            area = geography_id(
                district_level, specs[child].metadata["congressional_district_geoid"]
            )
            legs[area] = state_area
            positions.append(
                add_row(
                    child,
                    SurfaceRow(
                        district_level, area, lower_id, float(specs[child].value)
                    ),
                )
            )
        expected.setdefault(lower_id, {})[state_area] = members
        parent_of_lower[lower_id] = higher_id
        block_states[lower_id].add(state_area)
        blocks.append((key, parent, children, positions))

    district_bridges, unpaired = expand_bridge_selectors([selector], targets)
    refuse_unpaired(
        DISTRICT_SOI,
        unpaired,
        # A concept that only the lower file has: its own state total, which
        # has the measurement of its district rows, is the control.
        own_control={
            measured for target, measured in measurements.items() if target != measured
        },
    )
    bridges.extend(district_bridges)

    # State to county, with the county facts. It comes before the partitions,
    # so a partition member that a county block divides is refused.
    county_tier = None
    if county_facts is not None:
        if target_period is None:
            raise ValueError(
                "The county tier needs the build period: its households rows "
                "are counts at that period."
            )
        county_tier = _plan_county_tier(
            specs,
            ht2_state,
            county_facts,
            add_row=add_row,
            legs=legs,
            expected=expected,
            bound=bound,
            bridges=bridges,
            concept_identity=concept_identity,
            target_period=target_period,
            factor_band=county_factor_band,
            combined_cells=combined_cells,
        )

    # State to district and county, population, with the ladder.
    population_tier = None
    if population_ladder is not None:
        if crosswalk is None:
            raise ValueError(
                "The population tier needs the congressional-district crosswalk: "
                "it names the districts of the current plan, which must be the "
                "ladder's."
            )
        population_tier = _plan_population_tier(
            specs,
            population_ladder,
            add_row=add_row,
            legs=legs,
            expected=expected,
            bound=bound,
            bridges=bridges,
            plan_districts=target_districts,
            county_universe=(
                None if county_tier is None else frozenset(county_tier.household_values)
            ),
        )

    # Rows of one state that divide a state row. The states whose members are
    # the same concepts share one partition of the operator.
    district_parents = {parent for _key, parent, _children, _positions in blocks}
    member_sets: dict[tuple, list[StatePartition]] = defaultdict(list)
    partition_parents = {cell.parent for cell in state_partitions}
    shared = sorted(
        specs[index].name
        for index, count in Counter(
            index for cell in state_partitions for index in cell.members
        ).items()
        if count > 1 or index in partition_parents
    )
    if shared:
        raise ValueError(
            f"{len(shared)} row(s), e.g. {shared[:3]}, are members of two state "
            "partitions, or a member of one and the parent of another; a member "
            "divides one parent."
        )
    for cell in state_partitions:
        parent_spec = specs[cell.parent]
        national_partition = cell.partition_id == NATIONAL_AGI_CLASSES
        if national_partition:
            for index in (cell.parent, *cell.members):
                spec = specs[index]
                if (
                    spec.family != "irs_soi"
                    or spec.metadata.get("ledger_geography_level") != country_level
                    or spec.metadata.get("state_fips")
                ):
                    raise ValueError(f"{spec.name} must be a national IRS row.")
        elif not state_surface_predicate(parent_spec):
            raise ValueError(
                f"{parent_spec.name} is the parent of partition "
                f"{cell.partition_id!r} and is not a row of the state surface."
            )
        state = str(parent_spec.metadata.get("state_fips", ""))
        for index in cell.members:
            if not national_partition and (
                not state_surface_predicate(specs[index])
                or str(specs[index].metadata["state_fips"]) != state
            ):
                raise ValueError(
                    f"{specs[index].name} is a member of partition "
                    f"{cell.partition_id!r} under {parent_spec.name}, and is "
                    "not a state surface row of the parent's state."
                )
            if index in row_of_spec or index in district_parents:
                raise ValueError(
                    f"{specs[index].name} is a member of partition "
                    f"{cell.partition_id!r} and a row of another tier; a "
                    "partition runs after the tiers, so its member takes no "
                    "other control."
                )
        identities = [concept_identity(specs[index]) for index in cell.members] + [
            tuple(identity) for identity, _value in cell.others
        ]
        parent_identity = concept_identity(parent_spec)
        if not cell.members or (
            len(set(identities)) != len(identities) or parent_identity in identities
        ):
            raise ValueError(
                f"Partition {cell.partition_id!r} of {parent_spec.name} needs a "
                "member that binds, and members of distinct concepts other "
                "than its parent's."
            )
        member_sets[
            (cell.partition_id, parent_identity, tuple(sorted(identities)))
        ].append(cell)
    state_cells: list[tuple[str, StatePartition, list[int]]] = []
    numbers: Counter = Counter()
    for key in sorted(member_sets):
        partition_id, parent_identity, identities = key
        operator_id = f"{partition_id}#{numbers[partition_id]}"
        numbers[partition_id] += 1
        national_partition = partition_id == NATIONAL_AGI_CLASSES
        surface = COUNTRY_SURFACE if national_partition else STATE_SURFACE
        level = country_level if national_partition else state_level
        parent_id = f"{surface}|{'|'.join(parent_identity)}"
        member_id = {
            identity: f"{operator_id}|{'|'.join(identity)}" for identity in identities
        }
        partitions.append(
            CrossGrainPartition(
                partition_id=operator_id,
                parent_target_id=parent_id,
                member_target_ids=tuple(member_id.values()),
            )
        )
        for cell in member_sets[key]:
            parent_spec = specs[cell.parent]
            area = (
                country_area
                if national_partition
                else geography_id(level, str(parent_spec.metadata["state_fips"]))
            )
            add_row(
                cell.parent,
                SurfaceRow(level, area, parent_id, float(parent_spec.value)),
            )
            positions = [
                add_row(
                    index,
                    SurfaceRow(
                        level,
                        area,
                        member_id[concept_identity(specs[index])],
                        float(specs[index].value),
                    ),
                )
                for index in cell.members
            ]
            for identity, value in cell.others:
                add_row(
                    None,
                    SurfaceRow(level, area, member_id[tuple(identity)], float(value)),
                )
            state_cells.append((operator_id, cell, positions))

    # Every row of a national leg's state target is a lower row of its
    # bridge, so the leg must hold them all: a state row that only a district
    # block brought in would take the national factor unplanned.
    held: dict[str, set[int]] = defaultdict(set)
    for position, row in enumerate(rows):
        held[row.target_id].add(position)
    licences: dict[str, frozenset[str]] = {}
    for leg, lower_id, _control, positions in national:
        outside = held[lower_id] - set(positions)
        if outside:
            raise ValueError(
                f"{len(outside)} state row(s) of {lower_id}, e.g. "
                f"{specs[spec_of_row[min(outside)]].name}, are not rows of the "
                f"national leg {leg.concept!r}, and its bridge would scale them."
            )
        empty = frozenset(covered) - {
            rows[position].geography_id for position in positions
        }
        if empty:
            licences[lower_id] = empty
    # A state row that a national leg brought in has no district rows in a
    # state that a register keeps off, or that the district file lacks: its
    # district leg is licensed empty.
    for lower_id, higher_id in parent_of_lower.items():
        empty = (
            frozenset(rows[position].geography_id for position in held[higher_id])
            - block_states[lower_id]
        )
        if empty:
            licences[lower_id] = empty

    outcomes: list[controls.RowOutcome] = []
    operator_receipt: dict[str, Any] = {}
    if rows:
        outcomes, operator_receipt = run_pass(
            SOI_LEVELS,
            rows,
            bound_higher_targets=bound,
            legs=legs,
            bridges=bridges,
            expected_members=expected,
            measurements=measurements,
            covered_legs={country_area: tuple(covered)} if covered else None,
            licensed_empty_legs=licences or None,
            partitions=partitions,
        )

    def take(
        positions: Sequence[int],
        parent: str,
        what: str,
        control: str | None = None,
        denominator: PublishedTotal | None = None,
    ) -> list[controls.RowOutcome]:
        """Give each spec of ``positions`` the value the operator gave its row.

        The row's rescale divides by ``denominator`` (a national leg's own
        total) or else by the rows of its leg or partition cell.
        """

        block = [outcomes[position] for position in positions]
        left = [
            specs[spec_of_row[position]].name
            for position, outcome in zip(positions, block, strict=True)
            if outcome.status != controls.RECONCILED
            or (control is not None and outcome.control != control)
        ]
        if left:
            raise ValueError(
                f"The operator did not reconcile {len(left)} row(s) of {what} "
                f"under {parent}, e.g. {left[:3]}."
            )
        for position, outcome in zip(positions, block, strict=True):
            index = spec_of_row[position]
            spec = specs[index]
            out[index] = adjust(
                spec,
                _operator_rescale(outcome, parent, denominator),
                record=cross_grain_metadata(
                    value_before=spec.value,
                    factor=outcome.factor,
                    control=outcome.control,
                    parent=parent,
                ),
                value=outcome.value,
            )
        return block

    def national_block(
        leg: ShareLeg, control: float, block: Sequence[controls.RowOutcome]
    ) -> dict[str, Any]:
        return {
            "concept": leg.concept,
            "control": leg.control_name,
            "control_value": leg.control_value,
            "own_total": leg.total_name,
            "own_total_value": leg.total_value,
            "lower_rows": len(leg.rows),
            "derived_control": control,
            "factor": block[0].factor,
            "lower_sum_after": controls.sum_of_lower_rows(
                outcome.value for outcome in block
            ),
        }

    national_blocks = [
        national_block(
            leg,
            control,
            take(
                positions,
                leg.control_name,
                f"the national leg {leg.concept!r}",
                denominator=PublishedTotal(leg.total_name, leg.total_value),
            ),
        )
        for leg, _lower_id, control, positions in national
    ]
    part_blocks = [
        {
            **national_block(
                leg,
                control,
                take(
                    positions,
                    leg.control_name,
                    f"the national part {leg.concept!r}",
                    control=partition_id,
                    denominator=PublishedTotal(leg.total_name, leg.total_value),
                ),
            ),
            "partition": partition_id,
        }
        for leg, partition_id, control, positions in parts
    ]
    partition_factors: dict[str, list[float]] = defaultdict(list)
    partition_sets: dict[str, set[str]] = defaultdict(set)
    for operator_id, cell, positions in state_cells:
        block = take(
            positions,
            specs[cell.parent].name,
            f"partition {operator_id!r}",
            control=operator_id,
        )
        partition_factors[cell.partition_id].append(float(block[0].factor))
        partition_sets[cell.partition_id].add(operator_id)
    partition_blocks = tuple(
        {
            "partition": partition_id,
            "operator_partitions": sorted(partition_sets[partition_id]),
            "parents": len(factors),
            "members_bound": sum(
                len(cell.members)
                for _operator_id, cell, _positions in state_cells
                if cell.partition_id == partition_id
            ),
            "factor": _factor_summary(factors),
        }
        for partition_id, factors in sorted(partition_factors.items())
    )

    factors_by_measure: dict[str, list[float]] = defaultdict(list)
    unbound: list[dict] = []
    for key, parent, children, positions in blocks:
        state, identity = key
        block = [outcomes[position] for position in positions]
        statuses = {outcome.status for outcome in block}
        if statuses == {controls.UNBOUND}:
            unbound.append(
                {
                    "state_fips": state,
                    "concept": identity[0],
                    "parent": specs[parent].name,
                    "factor": block[0].factor,
                }
            )
            for child in children:
                drop(child, f"rebase_out_of_band:{identity[0]}")
            continue
        if statuses != {controls.RECONCILED}:
            raise ValueError(
                f"The operator did not reconcile the district rows of "
                f"{identity} under {specs[parent].name}."
            )
        factors_by_measure[identity[0]].append(block[0].factor)
        for child, outcome in zip(children, block, strict=True):
            spec = specs[child]
            out[child] = adjust(
                spec,
                _operator_rescale(outcome, specs[parent].name),
                record=cross_grain_metadata(
                    value_before=spec.value,
                    factor=outcome.factor,
                    control=outcome.control,
                    parent=specs[parent].name,
                ),
                value=outcome.value,
                signed=outcome.value < 0.0,
            )

    class_receipt = None
    if kept_class_by_key:
        bands: dict[tuple, int] = {}
        for _operator_id, cell, _positions in state_cells:
            if cell.partition_id != STATE_AGI_BANDS:
                continue
            state = str(specs[cell.parent].metadata["state_fips"])
            for index in cell.members:
                bands[(state, concept_identity(specs[index]))] = index
        class_receipt = _nest_district_agi_classes(
            specs,
            out,
            drop,
            kept_class_by_key,
            bands,
            selector=selector,
            target_districts=target_districts,
            concept_identity=concept_identity,
            materializer_semantics=materializer_semantics,
        )

    added: list = []
    county_receipt = households_receipt = population_receipt = None
    if county_tier is not None:
        county_specs, county_receipt = _county_soi_specs(specs, county_tier, outcomes)
        household_specs, households_receipt = _county_household_specs(
            county_tier, outcomes
        )
        added = [*county_specs, *household_specs]
    if population_tier is not None:
        population_specs, population_receipt = _population_specs(
            population_tier, outcomes
        )
        added.extend(population_specs)

    kept_cd_file_state = []
    for index in cd_file_state:
        key = (specs[index].metadata["state_fips"], concept_identity(specs[index]))
        if key in ht2_by_key:
            drop(index, "second_vintage_of_state_concept")
        else:
            kept_cd_file_state.append(index)

    surface = [
        out[index]
        for index in (*ht2_state, *kept_cd_file_state, *cd_rows)
        if out[index] is not None
    ]
    # Fail closed on the invariant the whole surface rests on.
    unreconciled = [block for block in closure_report(surface) if not block["ok"]]
    if unreconciled:
        raise ValueError(
            f"{len(unreconciled)} district block(s) do not add up to a bound "
            f"state parent, e.g. {unreconciled[:2]}."
        )
    district_receipt = {
        "vintage_rule": nesting.vintage_rule,
        "vintage_rule_description": (
            "Historic Table 2 is the single vintage of every state concept it "
            "carries. District-file district rows keep only their "
            "within-state shares and are divided from that parent by the "
            "shared cross-grain operator, after the parent took its national "
            "control. A concept that Historic Table 2 lacks in every state "
            "keeps the district file's own state row as its parent."
        ),
        "counts": soi_surface_counts(
            surface, state_surface_predicate=state_surface_predicate
        ),
        "dropped": dict(sorted(dropped.items())),
        "dropped_examples": dict(sorted(dropped_examples.items())),
        "unparented_cd_measures": dict(unparented),
        "excluded_cd_states": dict(excluded_states),
        "at_large_on_source_plan": at_large_source_states,
        "paired_measure_ids": dict(paired),
        "bridge": bridge_receipt(DISTRICT_SOI, selector, unbound),
        "factor_by_measure": {
            measure: _factor_summary(values)
            for measure, values in sorted(factors_by_measure.items())
        },
        "crosswalk": {
            "source_plan": (
                congressional_district_crosswalk_source_plan(crosswalk)
                if crosswalk is not None
                else None
            ),
            "target_plan": CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE,
            "method": "packaged 2020-block population crosswalk",
            "sha256": crosswalk_sha256,
        },
        "sigma": soi_surface_sigma(surface),
    }
    if class_receipt is not None:
        district_receipt["agi_classes"] = class_receipt
    return SoiLevels(
        specs=tuple(out),
        national=tuple(national_blocks),
        district=district_receipt,
        operator=operator_receipt,
        parts=tuple(part_blocks),
        partitions=partition_blocks,
        added=tuple(added),
        county=county_receipt,
        households=households_receipt,
        population=population_receipt,
    )


def _band_tiling(
    state: str, identity: tuple[str, ...], bands: Mapping[tuple, int]
) -> tuple[int, ...] | None:
    """The state's bands whose AGI intervals make up the class of ``identity``.

    The band of the class itself where the state has one; else the bands of
    its measure, filing status and EITC filter that run without a gap from
    the class's lower bound to its upper bound. ``None`` if no bands do.
    """

    own = bands.get((state, tuple(identity)))
    if own is not None:
        return (own,)
    measure, lower, upper, status, eitc = identity
    candidates = sorted(
        (float(key[1][1]), float(key[1][2]), index)
        for key, index in bands.items()
        if key[0] == state
        and (key[1][0], key[1][3], key[1][4]) == (measure, status, eitc)
    )
    tiling: list[int] = []
    edge = float(lower)
    for band_lower, band_upper, index in candidates:
        if band_lower == edge and band_upper <= float(upper):
            tiling.append(index)
            edge = band_upper
    if not tiling or edge != float(upper):
        return None
    return tuple(tiling)


def _without_agi_bounds(semantics: tuple) -> tuple:
    """A materializer semantics without its AGI bounds (fields 4 and 5)."""

    return (*semantics[:4], *semantics[6:])


def _nest_district_agi_classes(
    specs: Sequence,
    out: list,
    drop: Callable[[int, str], None],
    kept_class_by_key: Mapping[tuple, Sequence[int]],
    bands: Mapping[tuple, int],
    *,
    selector: CrossGrainBridgeSelector,
    target_districts: Mapping[str, Iterable[str]],
    concept_identity: Callable[[Any], tuple[str, ...]],
    materializer_semantics: Callable[[Any], tuple],
) -> dict[str, Any]:
    """Divide the district file's AGI classes from their states' bands.

    A district row of an AGI class keeps its share of its state, as an
    all-income district row does (microcosm#1731). Its parent is its state's
    Historic Table 2 band of the same class, at the value that the partition
    of the state's all-returns row leaves it (``bands``: the members of the
    partitions, ``historic_table_2_state_agi_bands``). A partition runs after
    the tiers of a call, so this is a second call of the operator, on the
    bands' values after the first. The district file's top class ($500,000
    or more) has no band of its own, since Historic Table 2 splits it at
    $1,000,000: its control is the sum of the bands that make it up, one
    bridge with two higher targets. Such a row names its parents in
    ``cross_grain_parents`` and no single ``cross_grain_parent``. The bridge
    and its bound are those of the district bridge (``selector``), so a
    state whose factor is outside the bound around the median is unbound and
    its rows of the class leave. A class that no band of its state makes up
    leaves too. The receipt names both.

    ``out`` holds the specs after the first call; this sets the entries of
    the class rows. Returns the receipt.
    """

    state_level, district_level = us_pass_grains(DISTRICT_SOI)
    rows: list[SurfaceRow] = []
    row_of_spec: dict[int, int] = {}

    def add_row(index: int, row: SurfaceRow) -> int:
        if index not in row_of_spec:
            rows.append(row)
            row_of_spec[index] = len(rows) - 1
        return row_of_spec[index]

    targets: dict[str, dict[str, str]] = {}
    higher_of_lower: dict[str, tuple[str, ...]] = {}
    legs: dict[str, str] = {}
    expected: dict[str, dict[str, frozenset[str]]] = {}
    bound: list[str] = []
    blocks: list[tuple] = []
    for key in sorted(kept_class_by_key):
        state, identity = key
        children = sorted(
            kept_class_by_key[key],
            key=lambda index: specs[index].metadata["congressional_district_geoid"],
        )
        parents = _band_tiling(state, identity, bands)
        if parents is None:
            for child in children:
                drop(child, f"no_state_band:{identity[0]}")
            continue
        semantics = {materializer_semantics(specs[index]) for index in children}
        if len(semantics) != 1:
            raise ValueError(
                f"District rows of {identity} in state {state} materialize "
                f"differently: {sorted(map(repr, semantics))}."
            )
        (child_semantics,) = semantics
        _require_one_loss_concept(specs, children, identity=identity, state=state)
        for parent in parents:
            if _without_agi_bounds(
                materializer_semantics(out[parent])
            ) != _without_agi_bounds(child_semantics):
                raise ValueError(
                    f"State band {out[parent].name} materializes differently "
                    f"from the district rows of {identity} in state {state}, "
                    "beyond its AGI bounds."
                )
        if len(parents) == 1 and materializer_semantics(out[parents[0]]) != (
            child_semantics
        ):
            raise ValueError(
                f"State band {out[parents[0]].name} materializes differently "
                f"from its district rows ({identity}, state {state})."
            )
        state_area = geography_id(state_level, state)
        higher_ids = []
        for parent in parents:
            parent_identity = concept_identity(out[parent])
            higher_id = f"{STATE_SURFACE}|{'|'.join(parent_identity)}"
            targets[higher_id] = {
                "source": STATE_SURFACE,
                "grain": state_level,
                **_identity_attributes(parent_identity),
            }
            bound.append(higher_id)
            add_row(
                parent,
                SurfaceRow(
                    state_level, state_area, higher_id, float(out[parent].value)
                ),
            )
            higher_ids.append(higher_id)
        lower_id = f"{LOWER_FILE}|{'|'.join(identity)}"
        targets[lower_id] = {
            "source": LOWER_FILE,
            "grain": district_level,
            **_identity_attributes(identity),
        }
        if higher_of_lower.setdefault(lower_id, tuple(higher_ids)) != tuple(higher_ids):
            raise ValueError(
                f"District class {identity} takes its control from the bands "
                f"{higher_ids} in state {state} and from "
                f"{list(higher_of_lower[lower_id])} in another; one class has "
                "one control."
            )
        positions = []
        for child in children:
            area = geography_id(
                district_level, specs[child].metadata["congressional_district_geoid"]
            )
            legs[area] = state_area
            positions.append(
                add_row(
                    child,
                    SurfaceRow(
                        district_level, area, lower_id, float(specs[child].value)
                    ),
                )
            )
        expected.setdefault(lower_id, {})[state_area] = frozenset(
            geography_id(district_level, district)
            for district in target_districts.get(state, ())
        )
        blocks.append((key, parents, children, positions))

    composite = {
        lower_id: higher_ids
        for lower_id, higher_ids in higher_of_lower.items()
        if len(higher_ids) > 1
    }
    bridges, unpaired = expand_bridge_selectors([selector], targets)
    bridges = (
        *bridges,
        *(
            CrossGrainBridge(
                bridge_id=f"{selector.bridge_id}:{lower_id}",
                concept=selector.concept,
                higher_target_ids=higher_ids,
                lower_side=lower_id,
                max_factor_shift=selector.max_factor_shift,
                min_factor_shift=selector.min_factor_shift,
                shift_around=selector.shift_around,
                out_of_bound=selector.out_of_bound,
            )
            for lower_id, higher_ids in sorted(composite.items())
        ),
    )
    refuse_unpaired(DISTRICT_SOI, unpaired, own_control=composite)
    outcomes: list[controls.RowOutcome] = []
    if rows:
        outcomes, _receipt = run_pass(
            SOI_DISTRICT_AGI_CLASSES,
            rows,
            bound_higher_targets=bound,
            legs=legs,
            bridges=bridges,
            expected_members=expected,
        )

    factors: dict[tuple[str, ...], list[float]] = defaultdict(list)
    unbound: list[dict[str, Any]] = []
    nested = 0
    for key, parents, children, positions in blocks:
        state, identity = key
        block = [outcomes[position] for position in positions]
        statuses = {outcome.status for outcome in block}
        parent_names = tuple(out[parent].name for parent in parents)
        if statuses == {controls.UNBOUND}:
            unbound.append(
                {
                    "state_fips": state,
                    "concept": identity[0],
                    "agi_lower_bound": identity[1],
                    "agi_upper_bound": identity[2],
                    "parents": list(parent_names),
                    "factor": block[0].factor,
                }
            )
            for child in children:
                drop(child, f"agi_class_out_of_band:{identity[0]}")
            continue
        if statuses != {controls.RECONCILED}:
            raise ValueError(
                f"The operator did not reconcile the district rows of "
                f"{identity} under {list(parent_names)}."
            )
        factors[identity].append(block[0].factor)
        nested += len(children)
        control = parent_names[0] if len(parent_names) == 1 else ",".join(parent_names)
        for child, outcome in zip(children, block, strict=True):
            spec = specs[child]
            record = cross_grain_metadata(
                value_before=spec.value,
                factor=outcome.factor,
                control=outcome.control,
                parent=parent_names[0] if len(parent_names) == 1 else None,
            )
            if len(parent_names) > 1:
                record[PARENTS_KEY] = ",".join(parent_names)
            out[child] = adjust(
                spec,
                _operator_rescale(outcome, control),
                record=record,
                value=outcome.value,
                signed=outcome.value < 0.0,
            )
    return {
        "rule": (
            "A district row of an AGI class keeps its share of its state. Its "
            "parent is its state's Historic Table 2 band of the class, as the "
            "partition of the state's all-returns row leaves it, in a second "
            "call of the operator. The top class ($500,000 or more) is divided "
            "from the sum of the state's bands that make it up ($500,000 under "
            "$1,000,000 and $1,000,000 or more)."
        ),
        "operator_pass": SOI_DISTRICT_AGI_CLASSES,
        "bridge": bridge_receipt(DISTRICT_SOI, selector, unbound),
        "classes": [
            {
                "concept": identity[0],
                "agi_lower_bound": identity[1],
                "agi_upper_bound": identity[2],
                "parents": [
                    target.split("|", 1)[1]
                    for target in higher_of_lower[f"{LOWER_FILE}|{'|'.join(identity)}"]
                ],
                "states": len(values),
                "factor": _factor_summary(values),
            }
            for identity, values in sorted(factors.items())
        ],
        "district_rows": nested,
    }


def _age_interval(spec) -> tuple[float, float]:
    metadata = spec.metadata
    return float(metadata["age_lower_bound"]), float(metadata["age_upper_bound"])


def _interval_of(
    age: tuple[float, float], intervals: Sequence[tuple[float, float]]
) -> tuple[float, float]:
    """The interval of ``intervals`` that holds the age band ``age``."""

    return next(
        (lower, upper)
        for lower, upper in intervals
        if lower <= age[0] and age[1] <= upper
    )


def _require_age_tiling(state: str, what: str, intervals: Sequence) -> None:
    """Refuse age bands that do not run without a gap from 0 to infinity."""

    edge = 0.0
    for lower, upper in sorted(intervals):
        if lower != edge or upper <= lower:
            raise ValueError(
                f"The {what} of state {state} do not run without a gap or an "
                f"overlap from age 0: {sorted(intervals)}."
            )
        edge = upper
    if edge != math.inf:
        raise ValueError(f"The {what} of state {state} stop at age {edge}.")


def nest_district_age_bands(
    specs: Sequence,
    *,
    crosswalk: pd.DataFrame | None,
    state_record_set_spec_id: str,
    district_record_set_spec_id: str,
) -> tuple[list, dict[str, Any] | None]:
    """Divide each state's Census age groups among its districts' ACS age bands.

    The district age tier of the ACS local-area release (``DISTRICT_AGE``,
    microcosm#1731). The higher rows are each state's age groups of the
    record set ``state_record_set_spec_id`` (Census Vintage 2025), the lower
    rows its districts' five-year age bands of ``district_record_set_spec_id``
    (ACS S0101). The two sets of bands meet at the intervals whose edges both
    have: on the pinned feed 0 to 4, 5 to 24, the ten-year groups 25 to 74,
    and 75 and over. For each state and interval, the shared operator divides
    the sum of the state's groups in the interval among its districts' sums
    of their bands in it, and each band takes its district's factor, which is
    the factor of its state and interval. So the district bands of an
    interval sum to the state's groups in it, and each band keeps its share
    of its state's bands of the interval. A band row names the groups of its
    interval in ``cross_grain_parents``. A factor outside the declared bound,
    a state's bands that do not run from 0 to infinity, a state with bands
    and no groups, or a district of the crosswalk's current plan with no band
    refuses the pass.

    Returns the specs, in their order, and the receipt (``None`` when no
    district band is among them).
    """

    state_level, district_level = us_pass_grains(DISTRICT_AGE)
    selector = us_bridge_selector(DISTRICT_AGE)
    groups: dict[str, list[int]] = defaultdict(list)
    bands: dict[str, list[int]] = defaultdict(list)
    for index, spec in enumerate(specs):
        metadata = spec.metadata
        if (
            spec.family != POPULATION_FAMILY
            or metadata.get("target_role") != POPULATION_AGE_ROLE
        ):
            continue
        spec_id = metadata.get("ledger_layout_record_set_spec_id")
        level = metadata.get("ledger_geography_level")
        if spec_id == district_record_set_spec_id and level == district_level:
            bands[str(metadata["state_fips"])].append(index)
        elif spec_id == state_record_set_spec_id and level == state_level:
            groups[str(metadata["state_fips"])].append(index)
    if not bands:
        return list(specs), None
    orphans = sorted(set(bands) - set(groups))
    if orphans:
        raise ValueError(
            f"District age bands of state(s) {orphans}, which have no age group "
            f"of {state_record_set_spec_id}: a district band is a share of its "
            "state's groups."
        )
    plan_districts = (
        crosswalk_district_sets(crosswalk)[1] if crosswalk is not None else {}
    )

    rows: list[SurfaceRow] = []
    targets_of_interval: dict[str, tuple[str, ...]] = {}
    legs: dict[str, str] = {}
    expected: dict[str, dict[str, frozenset[str]]] = {}
    bound: list[str] = []
    #: For each lower row: its state, interval and the band specs it sums.
    lower_rows: list[tuple[int, str, tuple[float, float], list[int]]] = []
    group_names: dict[tuple[str, tuple[float, float]], tuple[str, ...]] = {}
    for state in sorted(bands):
        group_intervals = [_age_interval(specs[index]) for index in groups[state]]
        band_intervals = sorted({_age_interval(specs[index]) for index in bands[state]})
        _require_age_tiling(state, "Census age groups", group_intervals)
        _require_age_tiling(state, "district age bands", band_intervals)
        edges = sorted(
            ({lower for lower, _upper in group_intervals} | {math.inf})
            & ({lower for lower, _upper in band_intervals} | {math.inf})
        )
        intervals = list(zip(edges[:-1], edges[1:], strict=True))
        state_area = geography_id(state_level, state)
        by_interval: dict[tuple[float, float], list[int]] = defaultdict(list)
        for index in sorted(
            groups[state], key=lambda index: _age_interval(specs[index])
        ):
            age = _age_interval(specs[index])
            group_id = f"{state_record_set_spec_id}|{age[0]!r}:{age[1]!r}"
            rows.append(
                SurfaceRow(state_level, state_area, group_id, float(specs[index].value))
            )
            bound.append(group_id)
            by_interval[_interval_of(age, intervals)].append(index)
        by_district: dict[tuple[str, tuple[float, float]], list[int]] = defaultdict(
            list
        )
        for index in bands[state]:
            district = str(specs[index].metadata["congressional_district_geoid"])
            interval = _interval_of(_age_interval(specs[index]), intervals)
            by_district[(district, interval)].append(index)
        districts = sorted({district for district, _interval in by_district})
        members = frozenset(
            geography_id(district_level, district)
            for district in plan_districts.get(state, districts)
        )
        for interval in intervals:
            lower_id = f"{district_record_set_spec_id}|{interval[0]!r}:{interval[1]!r}"
            higher = tuple(
                f"{state_record_set_spec_id}|{age[0]!r}:{age[1]!r}"
                for age in (
                    _age_interval(specs[index]) for index in by_interval[interval]
                )
            )
            if targets_of_interval.setdefault(lower_id, higher) != higher:
                raise ValueError(
                    f"The age interval {interval} takes the groups {list(higher)} "
                    f"in state {state} and {list(targets_of_interval[lower_id])} "
                    "in another; one interval has one control."
                )
            group_names[(state, interval)] = tuple(
                specs[index].name for index in by_interval[interval]
            )
            expected.setdefault(lower_id, {})[state_area] = members
            for district in districts:
                held = by_district.get((district, interval), [])
                area = geography_id(district_level, district)
                legs[area] = state_area
                rows.append(
                    SurfaceRow(
                        district_level,
                        area,
                        lower_id,
                        float(sum(specs[index].value for index in held)),
                    )
                )
                lower_rows.append((len(rows) - 1, state, interval, held))

    bridges = tuple(
        CrossGrainBridge(
            bridge_id=f"{selector.bridge_id}:{lower_id}",
            concept=selector.concept,
            higher_target_ids=higher,
            lower_side=lower_id,
            max_factor_shift=selector.max_factor_shift,
            min_factor_shift=selector.min_factor_shift,
            shift_around=selector.shift_around,
            out_of_bound=selector.out_of_bound,
        )
        for lower_id, higher in sorted(targets_of_interval.items())
    )
    outcomes, _receipt = run_pass(
        DISTRICT_AGE,
        rows,
        bound_higher_targets=bound,
        legs=legs,
        bridges=bridges,
        expected_members=expected,
    )

    out = list(specs)
    factors: dict[tuple[float, float], dict[str, float]] = defaultdict(dict)
    nested = 0
    for position, state, interval, held in lower_rows:
        outcome = outcomes[position]
        if outcome.status != controls.RECONCILED:
            raise ValueError(
                f"The operator did not reconcile the district age bands of "
                f"state {state}, ages {interval}: {outcome.status}."
            )
        factor = factors[interval].setdefault(state, float(outcome.factor))
        if factor != float(outcome.factor):
            raise ValueError(
                f"The district age bands of state {state}, ages {interval}, took "
                "two factors; an interval of a state has one."
            )
        parents = group_names[(state, interval)]
        for index in held:
            spec = specs[index]
            record = cross_grain_metadata(
                value_before=spec.value,
                factor=outcome.factor,
                control=outcome.control,
            )
            record[PARENTS_KEY] = ",".join(parents)
            out[index] = adjust(
                spec,
                _operator_rescale(outcome, ",".join(parents)),
                record=record,
                value=float(spec.value) * float(outcome.factor),
            )
            nested += 1
    receipt = {
        "rule": (
            "Each district's ACS age bands are shares of its state's Census "
            "age groups: for each state and age interval where the two sets of "
            "bands meet, the district bands in the interval divide the sum of "
            "the state's groups in it, and each takes the factor of its state "
            "and interval."
        ),
        "state_groups": state_record_set_spec_id,
        "district_bands": district_record_set_spec_id,
        "bridge": bridge_receipt(DISTRICT_AGE, selector),
        "states": len(bands),
        "district_rows": nested,
        "intervals": [
            {
                "ages": [repr(interval[0]), repr(interval[1])],
                "states": len(by_state),
                "factor": _factor_summary(list(by_state.values())),
            }
            for interval, by_state in sorted(factors.items())
        ],
    }
    return out, receipt


def soi_surface_counts(
    specs: Sequence,
    *,
    state_surface_predicate: Callable[[object], bool] = is_state_surface_spec,
) -> dict[str, Any]:
    """The counts of an SOI surface, as its receipt gives them.

    The state rows of each file, the district rows by the source of their
    parent, and the total. A district row of a Historic Table 2 parent is
    tied to it by the district bridge; one of a district-file state row, by
    their one measurement (``exact_signature``).
    """

    state_level, district_level = us_pass_grains(DISTRICT_SOI)
    counts: Counter = Counter()
    basis: Counter = Counter()
    for spec in specs:
        if spec.family != "irs_soi":
            continue
        level = spec.metadata.get("ledger_geography_level")
        if state_surface_predicate(spec):
            counts["historic_table_2_state"] += 1
        elif is_cd_file_spec(spec) and level == state_level:
            counts["cd_file_state"] += 1
        elif level == district_level:
            counts["congressional_district"] += 1
            control = spec.metadata.get(CONTROL_KEY)
            basis[
                "cd_file_state_total"
                if control == EXACT_SIGNATURE_CONTROL
                else "historic_table_2"
            ] += 1
        else:
            continue
        counts["total"] += 1
    return {
        "historic_table_2_state": counts["historic_table_2_state"],
        "cd_file_state": counts["cd_file_state"],
        "congressional_district": counts["congressional_district"],
        "congressional_district_by_parent_basis": dict(basis),
        "total": counts["total"],
    }


def soi_surface_sigma(specs: Sequence) -> dict[str, Any]:
    """How many targets of a surface carry an uncertainty, as its receipt says."""

    with_sigma = sum(1 for spec in specs if getattr(spec, "se", None) is not None)
    return {
        "targets_with_sigma": with_sigma,
        "targets_without_sigma": len(specs) - with_sigma,
        "note": (
            "The pinned feed carries no uncertainty field for any fact; "
            "IRS SOI tables are administrative. target_roles.json records "
            "sigma and sigma_basis for every target, null wherever a spec "
            "carries none."
        ),
    }


def district_soi_surface(
    soi_specs: Sequence,
    *,
    state_surface_predicate: Callable[[object], bool],
    crosswalk: pd.DataFrame,
    crosswalk_sha256: str | None = None,
    factor_band: float | None = None,
    closure_report: Callable[[Sequence], list[dict]] | None = None,
) -> NestedSurface:
    """The state and district SOI surface of :func:`nest_soi_levels`, alone.

    The call with no national leg: the district rows nest in the state rows
    as they are given. A row at another level leaves, as off the surface.

    Returns:
        The surface in a fixed order (Historic Table 2 state rows, district
        file state rows, district rows), its receipt and the operator's.
    """

    soi_specs = tuple(soi_specs)
    state_level, district_level = us_pass_grains(DISTRICT_SOI)
    off: Counter = Counter()
    off_examples: dict[str, str] = {}
    surface_specs = []
    for spec in soi_specs:
        level = spec.metadata.get("ledger_geography_level")
        if (
            state_surface_predicate(spec)
            or is_cd_file_spec(spec)
            or level == district_level
        ):
            surface_specs.append(spec)
        else:
            reason = f"not_state_cd_geography:{level}"
            off[reason] += 1
            off_examples.setdefault(reason, spec.name)
    levels = nest_soi_levels(
        surface_specs,
        crosswalk=crosswalk,
        crosswalk_sha256=crosswalk_sha256,
        factor_band=factor_band,
        state_surface_predicate=state_surface_predicate,
        closure_report=closure_report,
    )
    kept = {
        position: spec for position, spec in enumerate(levels.specs) if spec is not None
    }

    def rank(position: int) -> int:
        spec = surface_specs[position]
        if state_surface_predicate(spec):
            return 0
        if spec.metadata.get("ledger_geography_level") == state_level:
            return 1
        return 2

    specs = tuple(
        kept[position] for position in sorted(kept, key=lambda p: (rank(p), p))
    )
    receipt = dict(levels.district)
    if off:
        receipt["dropped"] = dict(sorted((Counter(receipt["dropped"]) + off).items()))
        receipt["dropped_examples"] = dict(
            sorted({**off_examples, **receipt["dropped_examples"]}.items())
        )
    return NestedSurface(specs=specs, receipt=receipt, operator_receipt=levels.operator)


def children_take_parent_periods(specs: Sequence, *, level: str) -> list:
    """Give each nested row at ``level`` the period of its parent's value.

    A rule that rebases a parent onto a control of another period leaves its
    value at the control's period (``uprating_to_period``), and target aging
    ages it from there. A child divided from that parent holds a share of the
    same value, so it sits at the same period and takes the same aging
    factor: its control takes the parent's period (``with_period``), its
    record takes the parent's period keys, and it records its own factor
    from its source value (``cross_grain_factor``) as ``uprating_factor``. A
    child of a parent that no rule rebased keeps its keys.

    Raises:
        ValueError: If a child names a parent that is not among ``specs``, if
            a child's control already left its value at a period (a row takes
            one control), or if a child's source period is not its parent's
            own data year.
    """

    by_name = {spec.name: spec for spec in specs}
    out = []
    for spec in specs:
        metadata = spec.metadata
        names = parents_of(spec)
        if not names or metadata.get("ledger_geography_level") != level:
            out.append(spec)
            continue
        missing = [name for name in names if name not in by_name]
        if missing:
            raise ValueError(
                f"{spec.name} is nested in {missing[0]}, which is not a target."
            )
        # A row divided from the sum of several state rows (cross_grain_parents)
        # holds a share of their one period: the bands of one partition take
        # the period of their parent.
        parent_name = names[0]
        parent = by_name[parent_name]
        periods = {
            (
                rebased(by_name[name]),
                tuple(
                    by_name[name].metadata.get(key)
                    for key in (*_PARENT_PERIOD_KEYS, "uprating_from_period")
                ),
                by_name[name].metadata.get("source_period"),
            )
            for name in names
        }
        if len(periods) != 1:
            raise ValueError(
                f"{spec.name} is divided from {list(names)}, whose values sit at "
                "different periods; a row holds a share of one period."
            )
        parent_metadata = parent.metadata
        parent_rebased = rebased(parent)
        own_period = parent_metadata.get(
            "uprating_from_period" if parent_rebased else "source_period"
        )
        if metadata.get("source_period") != own_period:
            raise ValueError(
                f"{spec.name} is of period {metadata.get('source_period')!r} and "
                f"its parent {parent_name} is of {own_period!r}; a child holds a "
                "share of its parent's period."
            )
        if not parent_rebased:
            out.append(spec)
            continue
        out.append(_take_parent_period(spec, parent))
    return out


def _take_parent_period(spec, parent, keys: Mapping[str, str] | None = None):
    """Leave a nested row's value at the period of its parent's value.

    The row's control takes the period, and its record takes ``keys`` (by
    default the parent's period keys), the row's own data year and its own
    factor (``cross_grain_factor``) as ``uprating_factor``.
    """

    if keys is None:
        keys = {
            key: parent.metadata[key]
            for key in _PARENT_PERIOD_KEYS
            if key in parent.metadata
        }
    return with_period(
        spec,
        keys.get("uprating_to_period", ""),
        record={
            **keys,
            "uprating_from_period": spec.metadata.get("source_period", ""),
            "uprating_factor": spec.metadata[FACTOR_KEY],
            "stale_distribution_rebased_to_active_total": "true",
        },
    )


def _operator_rescale(
    outcome: controls.RowOutcome,
    parent: str,
    denominator: PublishedTotal | None = None,
) -> Rescale:
    """The rescale of a row that the shared operator reconciled.

    Its rule is the bridge or partition that gave the factor, and it divides
    by ``denominator`` or else by the rows of its leg or partition cell.
    """

    if denominator is None and outcome.lower_total is not None:
        denominator = SumOfRows(source=str(outcome.control), value=outcome.lower_total)
    return Rescale(
        rule=str(outcome.control),
        factor=outcome.factor,
        control=parent,
        denominator=denominator,
    )


#: The keys that say at which period a rebased row's value sits and which
#: control put it there (target aging and the restamp register read them).
_PARENT_PERIOD_KEYS = (
    "uprating_index",
    "uprating_to_period",
    "uprating_index_source_period",
    "uprating_index_source_record_id",
)


def members_take_parent_periods(
    specs: Sequence, *, partition_ids: Iterable[str]
) -> list:
    """Give each member of a state partition the period of its parent's value.

    A member of a partition of ``partition_ids`` (its ``cross_grain_control``
    is ``<partition id>#<n>``) holds a share of its parent's value, so it sits
    at the parent's period and takes the parent's aging. It records its own
    factor from its source value (``cross_grain_factor``) as
    ``uprating_factor``. Where a rule rebased the parent, the member takes
    the parent's period keys. Otherwise the parent's own period is the
    period of the value, and the partition is the index. A member can be of
    another period than its parent: the partition declares the bands of the
    newest vintage that tiles the AGI line, and they take the level and the
    period of the parent.

    Raises:
        ValueError: If a member names a parent that is not among ``specs``,
            or if a member's control already left its value at a period (a
            row takes one control).
    """

    ids = frozenset(partition_ids)
    by_name = {spec.name: spec for spec in specs}
    out = []
    for spec in specs:
        metadata = spec.metadata
        partition_id = str(metadata.get(CONTROL_KEY, "")).split("#", 1)[0]
        if partition_id not in ids:
            out.append(spec)
            continue
        parent_name = metadata.get(PARENT_KEY)
        parent = by_name.get(parent_name)
        if parent is None:
            raise ValueError(
                f"{spec.name} is a member of partition {partition_id!r} under "
                f"{parent_name}, which is not a target."
            )
        parent_metadata = parent.metadata
        if rebased(parent):
            keys = {
                key: parent_metadata[key]
                for key in _PARENT_PERIOD_KEYS
                if key in parent_metadata
            }
        else:
            parent_period = parent_metadata.get("source_period", "")
            keys = {
                "uprating_index": partition_id,
                "uprating_to_period": parent_period,
                "uprating_index_source_period": parent_period,
                "uprating_index_source_record_id": parent_metadata.get(
                    "ledger_source_record_id", parent.name
                ),
            }
        out.append(_take_parent_period(spec, parent, keys))
    return out


def district_block_closure(specs: Sequence, *, rtol: float) -> list[dict]:
    """Every (state parent, district rows) block of IRS SOI rows and whether it adds up.

    A block is the district SOI specs that name one parent
    (``cross_grain_parent``), or one set of parents whose sum is their
    control (``cross_grain_parents``). Returns one entry per block with the
    parent value, the district sum and ``ok`` (relative difference within
    ``rtol``).
    """

    _state_level, district_level = us_pass_grains(DISTRICT_SOI)
    return _block_closure(
        specs,
        rtol=rtol,
        child="district",
        member=lambda spec: (
            spec.family == "irs_soi"
            and spec.metadata.get("ledger_geography_level") == district_level
        ),
    )


def district_age_block_closure(specs: Sequence, *, rtol: float) -> list[dict]:
    """Every (state age groups, district age bands) block and whether it adds up.

    A block is the district bands of one state and age interval, which name
    the state's Census groups of the interval (``cross_grain_parents``):
    :func:`nest_district_age_bands`.
    """

    _state_level, district_level = us_pass_grains(DISTRICT_AGE)
    return _block_closure(
        specs,
        rtol=rtol,
        child="district",
        member=lambda spec: (
            spec.family == POPULATION_FAMILY
            and spec.metadata.get("ledger_geography_level") == district_level
        ),
    )


#: The report keys of a block's lower rows: their sum and their number.
_CLOSURE_KEYS = {
    "district": ("district_sum", "n_districts"),
    "county": ("county_sum", "n_counties"),
}


def _block_closure(
    specs: Sequence, *, rtol: float, child: str, member: Callable[[Any], bool]
) -> list[dict]:
    """Every block of the ``member`` rows that name a parent, and whether it adds up."""

    sum_key, count_key = _CLOSURE_KEYS[child]
    by_name = {spec.name: spec for spec in specs}
    blocks: dict[tuple[str, ...], list] = defaultdict(list)
    for spec in specs:
        names = parents_of(spec)
        if names and member(spec):
            blocks[names].append(spec)
    report = []
    for names, children in sorted(blocks.items()):
        # A row divided from the sum of several state rows (cross_grain_parents)
        # adds up to their sum.
        parents = [by_name.get(name) for name in names]
        bound_parents = all(parent is not None for parent in parents)
        child_sum = controls.sum_of_lower_rows(spec.value for spec in children)
        parent_value = (
            controls.sum_of_lower_rows(float(parent.value) for parent in parents)
            if bound_parents
            else None
        )
        scale = max(abs(parent_value or 0.0), 1.0)
        report.append(
            {
                "parent": ",".join(names),
                "parent_bound": bound_parents,
                "parent_value": parent_value,
                sum_key: child_sum,
                count_key: len(children),
                "ok": bound_parents and abs(child_sum - parent_value) <= rtol * scale,
            }
        )
    return report


# ---------------------------------------------------------------------------
# County helpers the county passes share
# ---------------------------------------------------------------------------

#: The GEOID prefix of a county-equivalent in the ledger feeds.
COUNTY_PREFIX = "0500000US"
#: Puerto Rico (state 72) is outside the County Files. The county facts loader
#: drops its municipios with a count; a row that still reaches the county rung
#: is a defect, never a county to fit.
PUERTO_RICO_STATE = 72


def county_code_of(fact, *, source):
    """The five-digit county code of a county fact, refusing bad geography.

    The row geography is authoritative. A layout group value, when present,
    must name the same county (a FIPS/state mismatch is refused), and a
    Puerto Rico row reaching the rung is refused explicitly.
    """
    geography = fact.get("geography", {})
    if geography.get("level") != "county":
        raise ValueError(f"{source} county facts must be county rows: {geography!r}.")
    geoid = str(geography.get("id", ""))
    digits = geoid[len(COUNTY_PREFIX) :]
    if (
        not geoid.startswith(COUNTY_PREFIX)
        or len(digits) != 5
        or not (digits.isascii() and digits.isdigit())
    ):
        raise ValueError(f"Invalid county {source} geography {geoid!r}.")
    code = int(digits)
    if code // 1000 == PUERTO_RICO_STATE:
        raise ValueError(
            f"Puerto Rico {source} county fact {geoid} reached the county rung; "
            "state 72 is outside the 3,144 County Files county-equivalents and "
            "the county facts loader must drop it."
        )
    if not 1 <= code // 1000 <= 56 or code % 1000 == 0:
        raise ValueError(f"Invalid county {source} geography {geoid!r}.")
    group = (fact.get("layout") or {}).get("groupby_value_id")
    if group is not None and str(group)[-5:] != digits:
        raise ValueError(
            f"{source} county fact {geoid} names layout county {group!r}; "
            "geography and layout disagree on the county FIPS."
        )
    return code


def county_hierarchy(name, code, *, parent=None):
    """The hierarchy of a county row: its parent's, or the population one."""

    from microcosm.calibrate import (
        CalibrationHierarchy,
        HierarchyCategory,
        HierarchyGeography,
        HierarchyNode,
    )

    # One deterministic label for a county in all families. Source labels are
    # retained in metadata; no mutable county-name registry is needed.
    geography = HierarchyGeography(f"{COUNTY_PREFIX}{code}", f"County {code}", "county")
    if parent is not None and parent.hierarchy is not None:
        return replace(
            parent.hierarchy,
            geography=geography,
            target=HierarchyNode(
                name, f"{parent.hierarchy.target.label}, county {code}"
            ),
        )
    provider = HierarchyNode("census_population", "Census population")
    return CalibrationHierarchy(
        provider=provider,
        category=HierarchyCategory(
            "census_population.resident_population", "Resident population", provider.id
        ),
        geography=geography,
        dimensions=(),
        target=HierarchyNode(name, f"County {code} resident population"),
    )


def cell_members(metadata: Mapping[str, Any]) -> list[int]:
    """The county codes one county child row covers (one unless combined)."""
    members = metadata.get(MEMBERS_KEY)
    if members:
        return [int(member) for member in str(members).split(",")]
    return [int(metadata["county_fips"])]


def is_broad_state_parent(spec) -> bool:
    """A state SOI row county facts can divide: all returns, no class."""

    metadata = spec.metadata
    return (
        spec.family == "irs_soi"
        and metadata.get("ledger_geography_level") == "state"
        and str(metadata.get("filing_status", "all")).lower() == "all"
        and float(metadata.get("agi_lower_bound", "-inf")) == -math.inf
        and float(metadata.get("agi_upper_bound", "inf")) == math.inf
        and metadata.get("soi_return_universe", "all_returns") == "all_returns"
        and metadata.get("itemized_only", "false").lower() != "true"
        and metadata.get("taxable_only", "false").lower() != "true"
        and spec.filter is None
        and all(
            str(metadata.get(key, "all")).lower() == "all"
            for key in ("ledger_filter_filing_status", "ledger_filter_income_range")
        )
    )


def validated_combined_cells(combined_cells):
    """Declared combined cells as ``{absent: host}`` codes, refusing bad ones."""

    cells = {int(absent): int(host) for absent, host in dict(combined_cells).items()}
    for absent, host in cells.items():
        if absent == host or absent // 1000 != host // 1000:
            raise ValueError(
                f"Declared SOI combined cell {absent:05d}->{host:05d} must join two "
                "distinct counties of one state."
            )
        if host in cells:
            raise ValueError(
                f"Declared SOI combined cell host {host:05d} is itself merged."
            )
    return cells


def _state_label(state):
    from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_NAME

    label = US_STATE_FIPS_TO_NAME.get(f"{int(state):02d}")
    if label is None:
        raise ValueError(f"State {int(state):02d} has no Census state name.")
    return label


def _acs_hierarchy(name, source_name, *, state=None, county=None):
    from microcosm.calibrate import (
        CalibrationHierarchy,
        HierarchyCategory,
        HierarchyGeography,
        HierarchyNode,
    )
    from microcosm.calibrate.provider_labels import calibration_provider_label

    provider = HierarchyNode(source_name, calibration_provider_label("us", source_name))
    if county is not None:
        # The same label every county family gives this county
        # (county_hierarchy).
        geography = HierarchyGeography(
            f"{COUNTY_PREFIX}{county}", f"County {county}", "county"
        )
        label = f"County {county} households (ACS)"
    else:
        state_label = _state_label(state)
        geography = HierarchyGeography(
            f"0400000US{int(state):02d}", state_label, "state"
        )
        label = f"{state_label} households (ACS)"
    return CalibrationHierarchy(
        provider=provider,
        category=HierarchyCategory("census_acs.households", "Households", provider.id),
        geography=geography,
        dimensions=(),
        target=HierarchyNode(name, label),
    )


def acs_households_parent_name(state):
    return f"acs_households_state_{int(state):02d}"


# ---------------------------------------------------------------------------
# State to district and county: resident population (issue row 8)
# ---------------------------------------------------------------------------

#: The family and the role of the population tier's rows.
POPULATION_FAMILY = "census_population"
POPULATION_TOTAL_ROLE = "population_total"
#: The role and the concept of the Census PEP age rows whose sum is a
#: state's total.
POPULATION_AGE_ROLE = "population_age"
PEP_POPULATION_CONCEPT = "census_pep.resident_population"
#: The sources and the quantity of the population tier, as the declared
#: selectors name them.
PEP_STATE_TOTAL = "pep_state_total"
ACS_DISTRICT_AGE_BANDS = "acs_district_age_bands"
PUMA_LADDER = "puma_ladder"
POPULATION_QUANTITY = "resident_population"
#: The Census PEP state age estimates whose sum can be a state's total, newest
#: first, by the record set of their rows, each with the name that the
#: population rows' sources give it (microcosm#1760, decision 4). The compile
#: takes the newest estimate that it holds, for every state: the Vintage 2025
#: age groups, which the ACS local-area release always compiles
#: (``state_age_band_targets``, microcosm#1528), else the Vintage 2024
#: five-year groups.
PEP_STATE_AGE_ESTIMATES: tuple[tuple[str, str], ...] = (
    ("census_pep.v2025.state_resident_population_age_bands.v1", "Vintage 2025"),
    ("census_pep.v2024.state_resident_population_age.v1", "Vintage 2024"),
)
#: The metadata key of a compiled row that names its Ledger record set.
RECORD_SET_SPEC_KEY = "ledger_layout_record_set_spec_id"
#: The ACS district age bands whose sum is a district's population row (the
#: ruling of 15 December 2026 on microcosm#2036): the record set of their
#: rows, and the name that the population rows' sources give it.
ACS_DISTRICT_AGE_BANDS_RECORD_SET: tuple[str, str] = (
    "census_acs.s0101.congressional_district_age.v1",
    "ACS 1-year age bands (S0101)",
)


@dataclass(frozen=True)
class LadderPopulations:
    """The PUMA ladder's populations: the county shares of the population tier.

    ``districts`` maps each district of the current plan (the state FIPS
    times 100 plus the district number, 0 for a state at large: 601 for
    California's first) to its ladder population, the sum of its PUMA
    overlaps. The ladder places the households in their districts, so its
    districts must be the plan's; the district rows take their populations
    from the ACS age bands (:func:`acs_district_population_totals`), not from
    these. ``counties`` maps each county (five-digit FIPS) to its ladder
    population on the run's county boundaries, or is ``None`` for a run with
    no county geography: the county rows are its shares. ``period`` is the
    year of the ladder's counts, which the county selector's year relation
    names. ``sha256`` names the ladder in the receipt.
    """

    districts: Mapping[int, float]
    period: str
    counties: Mapping[int, float] | None = None
    sha256: str | None = None


@dataclass(frozen=True)
class PepStateTotal:
    """A state's Census PEP total: the sum of its age rows of one estimate.

    ``estimate`` is the estimate's name and ``record_set_spec_id`` the record
    set of its rows (:data:`PEP_STATE_AGE_ESTIMATES`).
    """

    total: float
    age_rows: int
    period: Any
    source_period: str
    estimate: str
    record_set_spec_id: str


def pep_state_totals(specs: Sequence) -> dict[int, PepStateTotal]:
    """Each state's Census PEP total, the sum of its age rows, by state FIPS.

    The age rows (family ``census_population``, role ``population_age``,
    concept ``census_pep.resident_population``) are of the estimates that
    :data:`PEP_STATE_AGE_ESTIMATES` names by record set. Every total is of
    the newest estimate that ``specs`` hold, so no state's total mixes two
    estimates and no two states' totals are of two estimates. A state's age
    rows of that estimate must cover every age once, from zero with no upper
    bound, and be of one period.

    Raises:
        ValueError: If an age row is of a record set that no declared estimate
            names, if a state's age rows leave a gap, overlap, or are of two
            periods, or if a row is not a finite count at or above zero.
    """

    names = dict(PEP_STATE_AGE_ESTIMATES)
    rows_of_estimate: dict[str, dict[int, list]] = {}
    for spec in specs:
        metadata = spec.metadata
        if (
            spec.family == POPULATION_FAMILY
            and metadata.get("target_role") == POPULATION_AGE_ROLE
            and metadata.get("ledger_geography_level") == "state"
            and metadata.get("ledger_measure_concept") == PEP_POPULATION_CONCEPT
        ):
            record_set = metadata.get(RECORD_SET_SPEC_KEY)
            if record_set not in names:
                raise ValueError(
                    f"{spec.name} is a Census PEP state age row of the record set "
                    f"{record_set!r}, which no declared estimate names "
                    f"({sorted(names)}): a state total is the sum of the age rows "
                    "of one estimate."
                )
            rows_of_estimate.setdefault(record_set, defaultdict(list))[
                int(metadata["state_fips"])
            ].append(spec)
    newest = next(
        (
            record_set
            for record_set, _name in PEP_STATE_AGE_ESTIMATES
            if record_set in rows_of_estimate
        ),
        None,
    )
    if newest is None:
        return {}
    totals: dict[int, PepStateTotal] = {}
    for state, rows in sorted(rows_of_estimate[newest].items()):
        bands = sorted(
            (
                float(row.metadata["age_lower_bound"]),
                float(row.metadata["age_upper_bound"]),
            )
            for row in rows
        )
        if (
            bands[0][0] != 0.0
            or bands[-1][1] != math.inf
            or any(
                low[1] != high[0] for low, high in zip(bands, bands[1:], strict=False)
            )
        ):
            raise ValueError(
                f"The Census PEP {names[newest]} age rows of state {state:02d} do "
                f"not cover every age once ({bands}); the state total is their sum."
            )
        values = [float(row.value) for row in rows]
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError(
                f"A Census PEP age row of state {state:02d} is not a finite count "
                "at or above zero."
            )
        periods = {row.period for row in rows}
        source_periods = {str(row.metadata.get("source_period")) for row in rows}
        if len(periods) != 1 or len(source_periods) != 1:
            raise ValueError(
                f"The Census PEP age rows of state {state:02d} are of two periods "
                f"({sorted(map(str, periods))}, {sorted(source_periods)})."
            )
        totals[state] = PepStateTotal(
            total=controls.sum_of_lower_rows(values),
            age_rows=len(rows),
            period=next(iter(periods)),
            source_period=next(iter(source_periods)),
            estimate=names[newest],
            record_set_spec_id=newest,
        )
    return totals


@dataclass(frozen=True)
class AcsDistrictTotal:
    """A district's population: the sum of its ACS age bands, as nested.

    ``total`` is the sum of the district's bands after the district age tier
    made them shares of its state's Census age groups
    (:func:`nest_district_age_bands`), and ``acs_total`` the sum of the same
    bands as the ACS gives them (``cross_grain_value_before``). ``bands`` is
    the number of bands and ``source_period`` their one period.
    """

    total: float
    acs_total: float
    bands: int
    source_period: str


def acs_district_population_totals(specs: Sequence) -> dict[int, AcsDistrictTotal]:
    """Each district's population: the sum of its nested ACS age bands.

    The ruling of 15 December 2026 on microcosm#2036: a district's population
    row is the sum of its ACS 2024 1-year age bands (table S0101) as the
    district age tier nests them in its state's Census Vintage 2025 age groups
    (``DISTRICT_AGE``), so the row and its age rows agree, and a state's
    districts sum to its total. The bands are the compiled rows of family
    ``census_population`` and role ``population_age`` at the district level.
    Keyed as the population tier keys a district: the state FIPS times 100
    plus the district number, from ``congressional_district_geoid`` (where
    the compile reads DC's seat 98 at 00).

    Raises:
        ValueError: If a district age row is not of the declared record set
            (:data:`ACS_DISTRICT_AGE_BANDS_RECORD_SET`), if a band was not
            nested (it names no state groups in ``cross_grain_parents``), if a
            district's bands do not cover every age once, if a band is not a
            finite count at or above zero, or if the bands are of two periods.
    """

    record_set, _name = ACS_DISTRICT_AGE_BANDS_RECORD_SET
    _state_level, district_level = us_pass_grains(DISTRICT_AGE)
    bands: dict[int, list] = defaultdict(list)
    for spec in specs:
        metadata = spec.metadata
        if (
            spec.family != POPULATION_FAMILY
            or metadata.get("target_role") != POPULATION_AGE_ROLE
            or metadata.get("ledger_geography_level") != district_level
        ):
            continue
        if metadata.get(RECORD_SET_SPEC_KEY) != record_set:
            raise ValueError(
                f"The district age row {spec.name} is of the record set "
                f"{metadata.get(RECORD_SET_SPEC_KEY)!r}; a district's population "
                f"row sums the bands of {record_set!r}."
            )
        if (
            not metadata.get(PARENTS_KEY)
            or FACTOR_KEY not in metadata
            or VALUE_BEFORE_KEY not in metadata
        ):
            raise ValueError(
                f"The district age band {spec.name} is not nested in its state's "
                f"Census age groups ({DISTRICT_AGE!r}): a district's population "
                "row is the sum of its nested bands, so the compile nests the "
                "bands before the population tier."
            )
        bands[int(metadata["congressional_district_geoid"])].append(spec)
    periods = sorted(
        {
            str(spec.metadata.get("source_period"))
            for rows in bands.values()
            for spec in rows
        }
    )
    if len(periods) > 1:
        raise ValueError(
            f"The district age bands are of {periods}; a district's population "
            "row sums the bands of one period."
        )
    totals: dict[int, AcsDistrictTotal] = {}
    for district, rows in sorted(bands.items()):
        _require_age_tiling(
            f"{district // 100:02d}",
            f"age bands of district {district:04d}",
            [_age_interval(row) for row in rows],
        )
        values = [float(row.value) for row in rows]
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError(
                f"An age band of district {district:04d} is not a finite count "
                "at or above zero."
            )
        totals[district] = AcsDistrictTotal(
            total=controls.sum_of_lower_rows(values),
            acs_total=controls.sum_of_lower_rows(
                float(row.metadata[VALUE_BEFORE_KEY]) for row in rows
            ),
            bands=len(rows),
            source_period=periods[0],
        )
    return totals


def require_county_boundaries(compiled: Iterable[int], ladder: Iterable[int]) -> None:
    """Refuse ladder counties that are not the counties of the county facts.

    ``compiled`` are the counties of the county facts' ACS households table,
    ``ladder`` those of the ladder's county populations on the run's county
    column.
    """

    compiled = {int(code) for code in compiled}
    ladder = {int(code) for code in ladder}
    missing, extra = sorted(ladder - compiled), sorted(compiled - ladder)
    if missing or extra:
        raise ValueError(
            f"Incomplete ACS county inventory for {ACS_HOUSEHOLDS_MEASURE}: "
            f"missing={[f'{code:05d}' for code in missing][:20]} "
            f"({len(missing)}), unexpected="
            f"{[f'{code:05d}' for code in extra][:20]} ({len(extra)}). "
            "County facts, ladder and county column must use matching "
            "boundaries."
        )


@dataclass(frozen=True)
class _PopulationBlock:
    """One state's population rows: its total and the positions of its rows."""

    state: int
    total: PepStateTotal
    districts: tuple[int, ...]
    district_positions: tuple[int, ...]
    counties: tuple[int, ...]
    county_positions: tuple[int, ...]


@dataclass(frozen=True)
class _PopulationTier:
    """What the population tier added to the rows of the one call."""

    blocks: tuple[_PopulationBlock, ...]
    ladder: LadderPopulations
    district_totals: Mapping[int, AcsDistrictTotal]
    selectors: tuple[CrossGrainBridgeSelector, ...]


def _ladder_values(values: Mapping[int, float], *, what: str) -> dict[int, float]:
    out = {int(code): float(value) for code, value in values.items()}
    bad = sorted(
        code for code, value in out.items() if not math.isfinite(value) or value < 0.0
    )
    if bad:
        raise ValueError(
            f"The ladder's {what} populations must be finite and at or above "
            f"zero; {bad[:5]} are not."
        )
    return out


def _plan_population_tier(
    specs: Sequence,
    ladder: LadderPopulations,
    *,
    add_row: Callable[[int | None, SurfaceRow], int],
    legs: dict[str, str],
    expected: dict[str, dict[str, frozenset[str]]],
    bound: list[str],
    bridges: list[CrossGrainBridge],
    plan_districts: Mapping[str, Iterable[str]],
    county_universe: Iterable[int] | None,
) -> _PopulationTier:
    """Add the population rows to the rows of the one call (decision 4).

    Each state's row is new: the sum of its Census PEP age rows
    (:func:`pep_state_totals`). Its lower rows through the declared selector
    ``pep_state_total_vs_acs_districts`` are its districts' totals, each the
    sum of the district's ACS age bands as the district age tier has nested
    them (:func:`acs_district_population_totals`; the ruling of 15 December
    2026 on microcosm#2036): they are of the state rows' year and sum to the
    state's total, so their factor is one. The ladder's county populations,
    where the run passes them, are its lower rows through
    ``pep_state_total_vs_ladder_counties``, whose ``year_relation`` declares
    the year of each side: the state rows hold the level and the ladder gives
    only shares, so a state row or a ladder of another year is refused. The
    ladder places the households, so its districts must be the districts of
    the current plan (``plan_districts``, from the crosswalk), as must the
    districts with bands. With county facts (``county_universe``), the
    ladder's counties must be their counties.
    """

    nesting = us_population_nesting()
    if str(ladder.period) != nesting.ladder_period:
        raise ValueError(
            f"The ladder's counts are of {ladder.period!r}; the population tier "
            f"declares ladder shares of {nesting.ladder_period!r} (year_relation "
            f"of {COUNTY_POPULATION!r})."
        )
    totals = pep_state_totals(specs)
    if not totals:
        raise ValueError(
            "The population tier needs each state's Census PEP age rows "
            f"({PEP_POPULATION_CONCEPT}, role {POPULATION_AGE_ROLE!r}); the "
            "compiled targets hold none."
        )
    periods = sorted({total.source_period for total in totals.values()})
    if periods != [nesting.higher_period]:
        raise ValueError(
            f"The Census PEP state rows are of {periods}; the population tier "
            f"declares state rows of {nesting.higher_period!r} (year_relation of "
            f"{COUNTY_POPULATION!r})."
        )
    state_level, district_level = us_pass_grains(DISTRICT_POPULATION)
    county_state_level, county_level = us_pass_grains(COUNTY_POPULATION)
    if county_state_level != state_level:
        raise ValueError(
            f"The population selectors divide rows of {state_level!r} and "
            f"{county_state_level!r}; one state row has one level."
        )

    districts = _ladder_values(ladder.districts, what="district")
    plan = {int(code) for codes in plan_districts.values() for code in codes}
    if set(districts) != plan:
        raise ValueError(
            "The ladder's districts are not the districts of the current plan: "
            f"missing {sorted(plan - set(districts))[:5]}, extra "
            f"{sorted(set(districts) - plan)[:5]}."
        )
    district_totals = acs_district_population_totals(specs)
    if not district_totals:
        raise ValueError(
            "The population tier's district rows are the sums of the districts' "
            f"ACS age bands as they nest in their states' age groups "
            f"({DISTRICT_AGE!r}, microcosm#2036); the compiled targets hold none. "
            "A run that passes the ladder compiles the district age bands "
            "(district_age_band_targets)."
        )
    if set(district_totals) != plan:
        raise ValueError(
            "The districts with ACS age bands are not the districts of the "
            f"current plan: missing {sorted(plan - set(district_totals))[:5]}, "
            f"extra {sorted(set(district_totals) - plan)[:5]}."
        )
    band_periods = sorted({total.source_period for total in district_totals.values()})
    if band_periods != [nesting.higher_period]:
        raise ValueError(
            f"The district age bands are of {band_periods} and the state rows of "
            f"{nesting.higher_period!r}: a district's population row is a level of "
            f"the state rows' year ({DISTRICT_POPULATION!r} declares no "
            "year_relation)."
        )
    counties = (
        None
        if ladder.counties is None
        else _ladder_values(ladder.counties, what="county")
    )
    if counties is not None and county_universe is not None:
        require_county_boundaries(county_universe, counties)
    states = set(totals)
    ladder_states = {code // 100 for code in districts} | {
        code // 1000 for code in (counties or ())
    }
    if ladder_states != states:
        raise ValueError(
            "The ladder and the Census PEP age rows name different states: "
            f"ladder only {sorted(ladder_states - states)}, PEP only "
            f"{sorted(states - ladder_states)}."
        )

    higher_id = f"{PEP_STATE_TOTAL}|{POPULATION_QUANTITY}"
    district_id = f"{ACS_DISTRICT_AGE_BANDS}|{district_level}|{POPULATION_QUANTITY}"
    county_id = f"{PUMA_LADDER}|{county_level}|{POPULATION_QUANTITY}"
    targets: dict[str, dict[str, str]] = {
        higher_id: {
            "source": PEP_STATE_TOTAL,
            "grain": state_level,
            "quantity": POPULATION_QUANTITY,
        },
        district_id: {
            "source": ACS_DISTRICT_AGE_BANDS,
            "grain": district_level,
            "quantity": POPULATION_QUANTITY,
        },
    }
    selectors = [us_bridge_selector(DISTRICT_POPULATION)]
    if counties is not None:
        targets[county_id] = {
            "source": PUMA_LADDER,
            "grain": county_level,
            "quantity": POPULATION_QUANTITY,
        }
        selectors.append(us_bridge_selector(COUNTY_POPULATION))

    def lower_rows(
        state_area: str,
        codes: Sequence[int],
        values: Mapping[int, float],
        grain: str,
        lower_id: str,
    ) -> tuple[int, ...]:
        """Add a state's lower rows of one level; return their positions."""

        areas = [
            geography_id(grain, f"{code:0{_CODE_DIGITS[grain]}d}") for code in codes
        ]
        positions = []
        for code, area in zip(codes, areas, strict=True):
            legs[area] = state_area
            positions.append(
                add_row(None, SurfaceRow(grain, area, lower_id, values[code]))
            )
        expected.setdefault(lower_id, {})[state_area] = frozenset(areas)
        return tuple(positions)

    district_values = {code: total.total for code, total in district_totals.items()}
    blocks: list[_PopulationBlock] = []
    for state, total in sorted(totals.items()):
        state_area = geography_id(state_level, f"{state:02d}")
        add_row(None, SurfaceRow(state_level, state_area, higher_id, total.total))
        state_districts = sorted(code for code in districts if code // 100 == state)
        state_counties = sorted(
            code for code in (counties or ()) if code // 1000 == state
        )
        blocks.append(
            _PopulationBlock(
                state=state,
                total=total,
                districts=tuple(state_districts),
                district_positions=lower_rows(
                    state_area,
                    state_districts,
                    district_values,
                    district_level,
                    district_id,
                ),
                counties=tuple(state_counties),
                county_positions=(
                    lower_rows(
                        state_area, state_counties, counties, county_level, county_id
                    )
                    if counties is not None
                    else ()
                ),
            )
        )
    made, unpaired = expand_bridge_selectors(selectors, targets)
    for selector in selectors:
        refuse_unpaired(selector.bridge_id, unpaired)
    bridges.extend(made)
    bound.append(higher_id)
    return _PopulationTier(
        blocks=tuple(blocks),
        ladder=ladder,
        district_totals=district_totals,
        selectors=tuple(selectors),
    )


#: Digits of a geography code in the population tier's areas and names.
_CODE_DIGITS = {"state": 2, "congressional_district": 4, "county": 5}


def _population_specs(
    tier: _PopulationTier, outcomes: Sequence[controls.RowOutcome]
) -> tuple[list, dict[str, Any]]:
    """The population rows: each state's new total, then its district and county rows.

    The state and district specs are the shared ladder population specs of
    the declared US levels (``us/local_target_construction.json``), and the
    county specs carry the county hierarchy (:func:`county_hierarchy`). Each
    district row records the sum of its nested ACS age bands, and each county
    row its ladder population, with its factor (``cross_grain_*``).
    """

    from microcosm.build.ladder_population_targets import population_target_specs
    from microcosm.build.us_runtime.local_target_construction import (
        us_ladder_population,
        us_population_labels,
    )
    from microcosm.calibrate import TargetSpec

    declaration = us_ladder_population()
    nesting = us_population_nesting()
    _state_level, county_level = us_pass_grains(COUNTY_POPULATION)

    def outcome_of(position: int, name: str, parent: str) -> controls.RowOutcome:
        outcome = outcomes[position]
        if outcome.status != controls.RECONCILED:
            raise ValueError(
                f"The operator did not reconcile {name} under {parent} "
                f"({outcome.status})."
            )
        return outcome

    def share_keys(
        value_before: float, outcome, parent: str, share_period: str
    ) -> dict[str, str]:
        return {
            "target_role": POPULATION_TOTAL_ROLE,
            "source_period": nesting.higher_period,
            "share_source_period": share_period,
            **cross_grain_metadata(
                value_before=value_before,
                factor=outcome.factor,
                control=outcome.control,
                parent=parent,
            ),
        }

    record_set, bands_name = ACS_DISTRICT_AGE_BANDS_RECORD_SET
    specs: list = []
    receipts: list[dict[str, Any]] = []
    for block in tier.blocks:
        state = f"{block.state:02d}"
        names = [declaration.target_name("state", block.state)] + [
            declaration.target_name("cd", code) for code in block.districts
        ]
        district_values = [
            outcome_of(position, name, names[0]).value
            for position, name in zip(block.district_positions, names[1:], strict=True)
        ]
        shared = population_target_specs(
            names,
            [block.total.total, *district_values],
            declaration,
            period=block.total.period,
            labels=us_population_labels(),
        )
        parent = shared[0]
        specs.append(
            made(
                replace(
                    parent,
                    source=(
                        f"US Census Bureau {block.total.estimate} population "
                        "estimates (PEP), state: the sum of its age rows"
                    ),
                    metadata={
                        **dict(parent.metadata),
                        "state_fips": state,
                        "target_role": POPULATION_TOTAL_ROLE,
                        "source_period": block.total.source_period,
                        "pep_age_rows": str(block.total.age_rows),
                        "new_state_target": "true",
                    },
                ),
                source_value=block.total.total,
            )
        )
        for code, spec, position in zip(
            block.districts, shared[1:], block.district_positions, strict=True
        ):
            outcome = outcomes[position]
            district = tier.district_totals[code]
            specs.append(
                made(
                    replace(
                        spec,
                        source=(
                            f"US Census Bureau {district.source_period} "
                            f"{bands_name}, district: the sum of its age rows, "
                            f"nested in the state's {block.total.estimate} age "
                            "groups"
                        ),
                        metadata={
                            **dict(spec.metadata),
                            "state_fips": state,
                            "congressional_district_geoid": f"{code:04d}",
                            **share_keys(
                                district.total,
                                outcome,
                                parent.name,
                                district.source_period,
                            ),
                        },
                    ),
                    source_value=district.total,
                    adjustments=(_operator_rescale(outcome, parent.name),),
                )
            )
        county_sum = None
        for code, position in zip(block.counties, block.county_positions, strict=True):
            name = f"{declaration.name_prefix}county_{code:05d}"
            outcome = outcome_of(position, name, parent.name)
            county = f"{code:05d}"
            specs.append(
                made(
                    TargetSpec(
                        name=name,
                        measure=name,
                        entity=declaration.entity,
                        value=outcome.value,
                        period=block.total.period,
                        source=(
                            "US Census Bureau 2020 PUMA ladder county share of the "
                            f"state's {block.total.estimate} population estimate"
                        ),
                        family=POPULATION_FAMILY,
                        metadata={
                            "geography_level": county_level,
                            "county_fips": county,
                            "state_fips": state,
                            **share_keys(
                                tier.ladder.counties[code],
                                outcome,
                                parent.name,
                                nesting.ladder_period,
                            ),
                        },
                        hierarchy=county_hierarchy(name, county),
                    ),
                    source_value=tier.ladder.counties[code],
                    adjustments=(_operator_rescale(outcome, parent.name),),
                )
            )
        if block.counties:
            county_sum = controls.sum_of_lower_rows(
                outcomes[position].value for position in block.county_positions
            )
        factor = outcomes[block.district_positions[0]].factor
        county_factor = (
            outcomes[block.county_positions[0]].factor if block.counties else None
        )
        receipts.append(
            {
                "state_fips": state,
                "state_target": parent.name,
                "state_total": block.total.total,
                "age_rows": block.total.age_rows,
                "districts": len(block.districts),
                "district_sum": controls.sum_of_lower_rows(district_values),
                "district_acs_sum": controls.sum_of_lower_rows(
                    tier.district_totals[code].acs_total for code in block.districts
                ),
                "counties": len(block.counties),
                "county_sum": county_sum,
                "factor": factor,
                "county_factor": county_factor,
            }
        )
    (estimate,) = {
        (block.total.record_set_spec_id, block.total.estimate) for block in tier.blocks
    }
    (band_period,) = {total.source_period for total in tier.district_totals.values()}
    county_factors = [
        row["county_factor"] for row in receipts if row["county_factor"] is not None
    ]
    receipt = {
        "family": POPULATION_FAMILY,
        "bridges": [
            bridge_receipt(selector.bridge_id, selector) for selector in tier.selectors
        ],
        "district_rows": {
            "source": ACS_DISTRICT_AGE_BANDS,
            "record_set_spec_id": record_set,
            "source_period": band_period,
            "bands": sum(total.bands for total in tier.district_totals.values()),
        },
        "year_relation": {
            "state_rows": nesting.higher_period,
            "ladder": nesting.ladder_period,
        },
        "state_estimate": {"record_set_spec_id": estimate[0], "name": estimate[1]},
        "ladder_sha256": tier.ladder.sha256,
        "new_state_targets": len(tier.blocks),
        "district_targets": sum(len(block.districts) for block in tier.blocks),
        "county_targets": sum(len(block.counties) for block in tier.blocks),
        "factor": _factor_summary([row["factor"] for row in receipts]),
        "county_factor": (_factor_summary(county_factors) if county_factors else None),
        "note": (
            "Decision 4 of microcosm#1760, with the ruling of 15 December 2026 on "
            "microcosm#2036: each state's total is the sum of its age rows of the "
            f"newest Census PEP estimate that the compile holds ({estimate[1]}); "
            "each district row is the sum of the district's ACS age bands as they "
            "nest in the state's age groups, so a state's districts sum to its "
            "total; and each county row is the 2020 PUMA ladder's population "
            "times the state's total over the state's ladder total."
        ),
        "blocks": receipts,
    }
    return specs, receipt


def population_block_closure(specs: Sequence, *, rtol: float) -> list[dict]:
    """Every (state total, district or county rows) block of the population tier.

    A block is the population rows of one level that name one parent
    (``cross_grain_parent``). Returns one entry per block with the parent
    value, the sum of its rows and ``ok`` (relative difference within
    ``rtol``).
    """

    by_name = {spec.name: spec for spec in specs}
    blocks: dict[tuple[str, str], list] = defaultdict(list)
    for spec in specs:
        metadata = spec.metadata
        parent = metadata.get(PARENT_KEY)
        if (
            parent is not None
            and spec.family == POPULATION_FAMILY
            and metadata.get("target_role") == POPULATION_TOTAL_ROLE
        ):
            blocks[(parent, str(metadata.get("geography_level")))].append(spec)
    report = []
    for (parent_name, level), children in sorted(blocks.items()):
        parent = by_name.get(parent_name)
        child_sum = controls.sum_of_lower_rows(spec.value for spec in children)
        parent_value = None if parent is None else float(parent.value)
        scale = max(abs(parent_value or 0.0), 1.0)
        report.append(
            {
                "parent": parent_name,
                "level": level,
                "parent_bound": parent is not None,
                "parent_value": parent_value,
                "lower_sum": child_sum,
                "lower_rows": len(children),
                "ok": parent is not None
                and abs(child_sum - parent_value) <= rtol * scale,
            }
        )
    return report


# ---------------------------------------------------------------------------
# State to county: IRS SOI (issue row 6) and ACS households (issue row 7)
# ---------------------------------------------------------------------------

#: The county file's rows, as the declared selector names their source.
COUNTY_FILE = "county_file"
#: The ACS households rows of the county tier (microcosm#922): the source and
#: the tables of the county facts that give them, and their family and
#: measure.
ACS_SOURCE_NAME = "census_acs"
ACS_TABLES = "ACS 2020-2024 5-year"
ACS_HOUSEHOLDS_FAMILY = "acs_households"
ACS_HOUSEHOLDS_MEASURE = "B11001_001E"
#: Who is a household in the ACS households measure.
ACS_HOUSEHOLD_UNIVERSE = "excludes ACS group quarters (TYPEHUGQ 2, 3)"


def _moe_id(measure_id: str) -> str:
    return measure_id[:-1] + "M"


def acs_county_values(facts, measure_ids, *, required=None):
    """``{measure: {county: (estimate, moe or None, name)}}`` from ACS rows.

    Reads every record set (B01003 splits its counties across two). Trains
    and scores on estimates only: a row is an estimate exactly when its
    ``statistic`` is ``estimate`` and its id ends in ``E``; its margin of
    error (id ending ``M``) is carried when present and never required.
    Duplicate, negative or nonfinite estimates are refused. With
    ``required`` (county codes), every measure must cover exactly those
    counties.
    """
    wanted = set(measure_ids)
    moe_ids = {_moe_id(measure): measure for measure in wanted}
    estimates = {measure: {} for measure in wanted}
    margins = {measure: {} for measure in wanted}
    for fact in facts:
        observed = fact.get("observed_measure", {})
        if observed.get("source_name") != ACS_SOURCE_NAME:
            continue
        measure = observed.get("source_measure_id")
        if measure not in wanted and measure not in moe_ids:
            continue
        statistic = (fact.get("dimensions") or {}).get("statistic")
        is_estimate = measure in wanted
        if statistic != ("estimate" if is_estimate else "margin_of_error"):
            raise ValueError(
                f"ACS county fact {measure} carries statistic {statistic!r}; "
                "an id ending E is an estimate and one ending M its margin of error."
            )
        code = county_code_of(fact, source="ACS")
        value = float(fact["value"])
        target = estimates[measure] if is_estimate else margins[moe_ids[measure]]
        if code in target:
            raise ValueError(f"Duplicate ACS county fact {measure} for {code:05d}.")
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"ACS county fact {measure} for {code:05d} must be finite and "
                f"nonnegative, got {value!r}."
            )
        target[code] = (value, str((fact.get("geography") or {}).get("name", "")))
    result = {}
    for measure in sorted(wanted):
        values = estimates[measure]
        if required is not None:
            expected = {int(code) for code in required}
            missing = sorted(expected - values.keys())
            extra = sorted(values.keys() - expected)
            if missing or extra:
                raise ValueError(
                    f"Incomplete ACS county inventory for {measure}: "
                    f"missing={[f'{code:05d}' for code in missing][:20]} "
                    f"({len(missing)}), unexpected="
                    f"{[f'{code:05d}' for code in extra][:20]} ({len(extra)}). "
                    "County facts, ladder and county column must use matching "
                    "boundaries."
                )
        result[measure] = {
            code: (
                value,
                margins[measure][code][0] if code in margins[measure] else None,
                name,
            )
            for code, (value, name) in sorted(values.items())
        }
    return result


@dataclass(frozen=True)
class _CountySoiBlock:
    """The county file's rows of one measure in one state, under its state row.

    ``parent`` is the position of the state row in the specs of the call,
    ``counties`` the counties of the state in the county facts, ``values``
    the county file's value and fact for each county it gives, ``merged``
    each declared absent county with the host that stands for it, and
    ``positions`` the rows of the county file's counties in the call, in
    county order.
    """

    state: int
    measure: str
    period: str
    parent: int
    counties: frozenset[int]
    values: Mapping[int, tuple[float, Mapping[str, Any]]]
    merged: Mapping[int, int]
    positions: tuple[int, ...]

    @property
    def codes(self) -> list[int]:
        return sorted(self.values)


@dataclass(frozen=True)
class _HouseholdBlock:
    """The ACS households rows of one state: its derived row and its counties."""

    state: int
    codes: tuple[int, ...]
    total: float
    parent_name: str
    parent_hierarchy: Any
    positions: tuple[int, ...]


@dataclass(frozen=True)
class _CountyTier:
    """The county rows of the one call, before the operator runs."""

    soi: tuple[_CountySoiBlock, ...]
    households: tuple[_HouseholdBlock, ...]
    household_values: Mapping[int, tuple[float, float | None, str]]
    selector: CrossGrainBridgeSelector
    household_bridge: CrossGrainBridge
    combined_cell_basis: str
    period: int | str


def _county_soi_facts(facts) -> dict[tuple, dict[int, tuple[float, Mapping]]]:
    """The county file's values by (state, measure, tax year), refusing bad rows."""

    blocks: dict[tuple, dict[int, tuple[float, Mapping]]] = defaultdict(dict)
    for fact in facts:
        observed = fact.get("observed_measure", {})
        if observed.get("source_name") != "irs_soi":
            continue
        code = county_code_of(fact, source="SOI")
        dimensions = fact.get("dimensions", {})
        if any(
            str(dimensions.get(key, "all")).lower() != "all"
            for key in ("filing_status", "income_range")
        ):
            raise ValueError(
                "County SOI requires all-return facts without AGI classes."
            )
        measure = observed.get("source_measure_id")
        period = str(fact.get("period", {}).get("value", ""))
        if fact.get("period", {}).get("type") != "tax_year":
            raise ValueError("County SOI facts must carry a tax_year period.")
        key = (code // 1000, measure, period)
        if code in blocks[key]:
            raise ValueError(f"Duplicate county SOI fact for {key}, {code:05d}.")
        value = float(fact["value"])
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"County SOI shares require finite nonnegative values: {code:05d}."
            )
        blocks[key][code] = (value, fact)
    if not blocks:
        raise ValueError(
            "County facts carry no IRS SOI county rows; pass the pinned "
            "--county-facts file (us/chronicle_county_facts.json, microcosm#922)."
        )
    return blocks


def _county_soi_parents(
    specs: Sequence,
    candidates: Iterable[int],
    blocks: Mapping[tuple, Mapping],
    required_measures: Sequence[str],
    states: Iterable[int],
) -> dict[tuple, int]:
    """The state row of each (state, measure, tax year) that county rows divide.

    A candidate is a parent when it is a broad state row (all returns, no
    class) of a measure that every state must carry or that the county file
    gives. The tax year of the row's own data pairs it with the county file:
    a state row that took the level of a newer national control sits at that
    control's period, and its shares are still of its own year.
    """

    measures = {key[1] for key in blocks}
    parents: dict[tuple, int] = {}
    for index in candidates:
        spec = specs[index]
        if not is_broad_state_parent(spec):
            continue
        metadata = spec.metadata
        key = (
            int(metadata["state_fips"]),
            metadata.get("source_measure_id"),
            str(
                metadata.get("uprating_from_period")
                or metadata.get("source_period", "")
            ),
        )
        if key[1] not in required_measures and key[1] not in measures:
            continue
        if key in parents:
            raise ValueError(f"Two state SOI parents for county concept {key}.")
        parents[key] = index
    if not parents:
        raise ValueError(
            "No county SOI concept has an already materialized broad state parent."
        )
    for state in sorted(states):
        for measure in required_measures:
            if not any(key[:2] == (state, measure) for key in parents):
                raise ValueError(
                    f"Missing broad state SOI parent state={state:02d}, concept={measure}; "
                    "state_county requires return count and AGI in every state."
                )
    return parents


def _plan_county_tier(
    specs: Sequence,
    candidates: Sequence[int],
    county_facts: Iterable[Mapping[str, Any]],
    *,
    add_row: Callable[[int | None, SurfaceRow], int],
    legs: dict[str, str],
    expected: dict[str, dict[str, frozenset[str]]],
    bound: list[str],
    bridges: list[CrossGrainBridge],
    concept_identity: Callable[[object], tuple[str, ...]],
    target_period: int | str,
    factor_band: float | None,
    combined_cells: Mapping[int, int] | None,
) -> _CountyTier:
    """Add the county rows to the rows of the one call.

    The county facts name the counties: those of their ACS households table
    (B11001_001E), which covers each county-equivalent once. For each broad
    state row of a measure that the county file gives, the county file's
    rows of that measure and tax year are its lower rows, through the
    declared bridge ``state_soi_vs_county_file``. A county absent from a
    block is refused unless ``combined_cells`` declares it with its host
    present: then the host's row stands for both counties. Each state's
    households row is derived, the sum of its counties' estimates, and its
    counties are its lower rows.
    """

    facts = tuple(county_facts)
    nesting = us_county_soi_nesting()
    state_level, county_level = us_pass_grains(COUNTY_SOI)
    if factor_band is None:
        factor_band = nesting.factor_band
    combined = validated_combined_cells(
        nesting.combined_cells if combined_cells is None else combined_cells
    )
    household_values = acs_county_values(facts, [ACS_HOUSEHOLDS_MEASURE])[
        ACS_HOUSEHOLDS_MEASURE
    ]
    if not household_values:
        raise ValueError(
            f"The county facts carry no ACS households rows ({ACS_HOUSEHOLDS_MEASURE}); "
            "they name the counties of the county tier (microcosm#922)."
        )
    counties_of_state: dict[int, set[int]] = defaultdict(set)
    for code in household_values:
        counties_of_state[code // 1000].add(code)
    soi_facts = _county_soi_facts(facts)
    parents = _county_soi_parents(
        specs,
        candidates,
        soi_facts,
        nesting.required_measures,
        counties_of_state,
    )

    soi_blocks: list[_CountySoiBlock] = []
    targets: dict[str, dict[str, str]] = {}
    for key, parent in sorted(parents.items()):
        state, measure, period = key
        counties = frozenset(counties_of_state.get(state, ()))
        if not counties:
            raise ValueError(
                f"State {state:02d} has a broad SOI parent for {measure} and no "
                "county in the county facts. County facts, ladder and county "
                "column must use matching boundaries."
            )
        block = soi_facts.get(key, {})
        absent = counties - block.keys()
        merged = {
            code: combined[code]
            for code in absent
            if code in combined
            and combined[code] in block
            and combined[code] in counties
        }
        codes = sorted(block)
        if codes and controls.sum_of_lower_rows(block[code][0] for code in codes) <= 0:
            raise ValueError(
                f"County SOI block {key} has no positive share denominator."
            )
        parent_spec = specs[parent]
        for code in codes:
            unit = block[code][1].get("observed_measure", {}).get("unit")
            if (
                parent_spec.metadata.get("ledger_measure_unit") is not None
                and unit != parent_spec.metadata["ledger_measure_unit"]
            ):
                raise ValueError(
                    f"County SOI units differ from state parent {parent_spec.name}: "
                    f"{unit!r}."
                )
        attributes = {"source_measure_id": str(measure), "source_period": period}
        higher_id = f"{STATE_SURFACE}|{'|'.join(concept_identity(parent_spec))}"
        lower_id = f"{COUNTY_FILE}|{measure}|{period}"
        held = targets.setdefault(
            higher_id, {"source": STATE_SURFACE, "grain": state_level, **attributes}
        )
        if held["source_period"] != period:
            raise ValueError(
                f"The state rows of {higher_id!r} are of tax years "
                f"{held['source_period']} and {period}; the county file pairs "
                "one tax year with one state target."
            )
        targets[lower_id] = {"source": COUNTY_FILE, "grain": county_level, **attributes}
        state_area = geography_id(state_level, f"{state:02d}")
        bound.append(higher_id)
        add_row(
            parent,
            SurfaceRow(state_level, state_area, higher_id, float(parent_spec.value)),
        )
        positions = []
        for code in codes:
            area = geography_id(county_level, f"{code:05d}")
            legs[area] = state_area
            positions.append(
                add_row(None, SurfaceRow(county_level, area, lower_id, block[code][0]))
            )
        expected.setdefault(lower_id, {})[state_area] = frozenset(
            geography_id(county_level, f"{code:05d}")
            for code in counties - merged.keys()
        )
        soi_blocks.append(
            _CountySoiBlock(
                state=state,
                measure=str(measure),
                period=period,
                parent=parent,
                counties=counties,
                values=block,
                merged=merged,
                positions=tuple(positions),
            )
        )
    selector = bounded_selector(COUNTY_SOI, factor_band)
    soi_bridges, unpaired = expand_bridge_selectors([selector], targets)
    refuse_unpaired(COUNTY_SOI, unpaired)
    bridges.extend(soi_bridges)

    # The households: no source in the feed publishes the state level, so
    # the control of each state is derived, the sum of its counties.
    household_state_level, household_county_level = us_pass_grains(
        COUNTY_ACS_HOUSEHOLDS
    )
    lower_id = f"{ACS_SOURCE_NAME}|{ACS_HOUSEHOLDS_MEASURE}"
    higher_id = f"{lower_id}#sum"
    derive = DERIVATIONS[us_derivation(COUNTY_ACS_HOUSEHOLDS)]
    households: list[_HouseholdBlock] = []
    for state in sorted(counties_of_state):
        codes = sorted(counties_of_state[state])
        public = [household_values[code][0] for code in codes]
        total = derive(public)
        if total <= 0:
            raise ValueError(
                f"ACS county households for state {state:02d} have no positive "
                "share denominator."
            )
        parent_name = acs_households_parent_name(state)
        parent_hierarchy = _acs_hierarchy(parent_name, ACS_SOURCE_NAME, state=state)
        state_area = geography_id(household_state_level, f"{state:02d}")
        add_row(None, SurfaceRow(household_state_level, state_area, higher_id, total))
        positions = []
        for code, estimate in zip(codes, public, strict=True):
            area = geography_id(household_county_level, f"{code:05d}")
            legs[area] = state_area
            positions.append(
                add_row(
                    None,
                    SurfaceRow(household_county_level, area, lower_id, estimate),
                )
            )
        households.append(
            _HouseholdBlock(
                state=state,
                codes=tuple(codes),
                total=total,
                parent_name=parent_name,
                parent_hierarchy=parent_hierarchy,
                positions=tuple(positions),
            )
        )
    household_bridge = CrossGrainBridge(
        bridge_id=COUNTY_ACS_HOUSEHOLDS,
        concept=f"{ACS_SOURCE_NAME}.{ACS_HOUSEHOLDS_MEASURE}",
        higher_target_ids=(higher_id,),
        lower_side=lower_id,
    )
    bridges.append(household_bridge)
    bound.append(higher_id)
    return _CountyTier(
        soi=tuple(soi_blocks),
        households=tuple(households),
        household_values=household_values,
        selector=selector,
        household_bridge=household_bridge,
        combined_cell_basis=nesting.combined_cell_basis,
        period=target_period,
    )


def _county_soi_specs(
    specs: Sequence,
    tier: _CountyTier,
    outcomes: Sequence[controls.RowOutcome],
) -> tuple[list, dict[str, Any]]:
    """The county SOI rows that the operator made, and their receipt.

    A state whose factor is outside the bound is one where the state row and
    the county file disagree: the operator unbinds that leg, its county rows
    leave, the receipt names it, and its state row stays.
    """

    _state_level, county_level = us_pass_grains(COUNTY_SOI)
    out, receipts = [], []
    unbound: list[dict] = []
    unbound_counties: set[int] = set()
    merges: dict[tuple[int, int], list[str]] = defaultdict(list)
    for block in tier.soi:
        parent = specs[block.parent]
        codes = block.codes
        block_outcomes = [outcomes[position] for position in block.positions]
        statuses = {outcome.status for outcome in block_outcomes}
        if statuses == {controls.UNBOUND}:
            unbound.append(
                {
                    "state_fips": f"{block.state:02d}",
                    "concept": block.measure,
                    "parent": parent.name,
                    "factor": block_outcomes[0].factor,
                    "counties": len(block.counties),
                }
            )
            unbound_counties |= block.counties
            continue
        if statuses != {controls.RECONCILED}:
            raise ValueError(
                f"The operator did not reconcile the county rows of {block.measure} "
                f"under {parent.name}."
            )
        members = {code: [code] for code in codes}
        for code, host in sorted(block.merged.items()):
            members[host].append(code)
            merges[(host, code)].append(f"{block.measure}|{block.period}")
        for code, outcome in zip(codes, block_outcomes, strict=True):
            raw, fact = block.values[code]
            county = f"{code:05d}"
            cell = sorted(members[code])
            name = f"county_{county}__{parent.name}"
            metadata = {
                **parent.metadata,
                "ledger_geography_level": county_level,
                "ledger_geography_id": f"{COUNTY_PREFIX}{county}",
                "ledger_geography_vintage": str(
                    fact["geography"].get("vintage", block.period)
                ),
                "ledger_layout_record_set_spec_id": str(
                    fact.get("layout", {}).get("record_set_spec_id", "county_soi")
                ),
                "county_fips": county,
                "county_label": str(fact["geography"].get("name", county)),
                **cross_grain_metadata(
                    value_before=raw,
                    factor=outcome.factor,
                    control=outcome.control,
                    parent=parent.name,
                    members=(
                        [f"{member:05d}" for member in cell] if len(cell) > 1 else ()
                    ),
                ),
            }
            out.append(
                made(
                    replace(
                        parent,
                        name=name,
                        measure=name,
                        value=outcome.value,
                        se=None,
                        metadata=metadata,
                        hierarchy=county_hierarchy(name, county, parent=parent),
                        source=(
                            f"{parent.source}; IRS SOI county {block.period} "
                            "within-state shares"
                        ),
                    ),
                    source_value=raw,
                    adjustments=(_operator_rescale(outcome, parent.name),),
                )
            )
        receipts.append(
            {
                "state_fips": f"{block.state:02d}",
                "concept": block.measure,
                "parent": parent.name,
                "counties": len(block.counties),
                "cells": len(codes),
                "target_sum": controls.sum_of_lower_rows(
                    outcome.value for outcome in block_outcomes
                ),
            }
        )
    # Counties without a state parent cannot silently disappear. The counties
    # of an unbound leg are named in the receipt.
    covered = {int(member) for spec in out for member in cell_members(spec.metadata)}
    missing = sorted(set(tier.household_values) - covered - unbound_counties)
    if missing:
        raise ValueError(f"Counties have no materialized SOI state parent: {missing}.")
    receipt = {
        "county_targets": len(out),
        "concepts": sorted({block.measure for block in tier.soi}),
        "bridge": bridge_receipt(COUNTY_SOI, tier.selector, unbound),
        "blocks": receipts,
        "combined_cells": [
            {
                "members": sorted((f"{host:05d}", f"{absent:05d}")),
                "host": f"{host:05d}",
                "absent_from_soi": f"{absent:05d}",
                "concepts": sorted(concepts),
                "basis": tier.combined_cell_basis,
                "source": "https://www.irs.gov/pub/irs-soi/22incydocguide.docx",
                "own_rows_kept": "ladder population, ACS households and "
                "ACS validation rows stay per county",
            }
            for (host, absent), concepts in sorted(merges.items())
        ],
        "new_engine_columns": 0,
        "basis": "state target x county fact / state sum of county facts",
    }
    return out, receipt


def _county_household_specs(
    tier: _CountyTier, outcomes: Sequence[controls.RowOutcome]
) -> tuple[list, dict[str, Any]]:
    """The ACS households rows: each state's new target and its county rows.

    ACS margins of error ride in metadata.
    """

    from microcosm.calibrate import TargetSpec

    measure = ACS_HOUSEHOLDS_MEASURE
    source = (
        f"US Census Bureau {ACS_TABLES} {measure} (households), county; "
        "state = sum of its counties"
    )
    specs, receipts = [], []
    for block in tier.households:
        block_outcomes = [outcomes[position] for position in block.positions]
        specs.append(
            made(
                TargetSpec(
                    name=block.parent_name,
                    entity="household",
                    measure=block.parent_name,
                    value=block.total,
                    period=tier.period,
                    source=source,
                    family=ACS_HOUSEHOLDS_FAMILY,
                    metadata={
                        "geography_level": "state",
                        "state_fips": f"{block.state:02d}",
                        "source_measure_id": measure,
                        "acs_state_parent_basis": "sum of county estimates",
                        "household_universe": ACS_HOUSEHOLD_UNIVERSE,
                        "new_state_target": "true",
                    },
                    hierarchy=block.parent_hierarchy,
                ),
                source_value=block.total,
            )
        )
        for code, outcome in zip(block.codes, block_outcomes, strict=True):
            if outcome.status != controls.RECONCILED:
                raise ValueError(
                    f"The operator did not reconcile county {code:05d} under "
                    f"{block.parent_name}."
                )
            county = f"{code:05d}"
            name = f"county_{county}__{block.parent_name}"
            estimate, moe, label = tier.household_values[code]
            metadata = {
                "geography_level": "county",
                "county_fips": county,
                "state_fips": f"{block.state:02d}",
                "source_measure_id": measure,
                **cross_grain_metadata(
                    value_before=estimate,
                    factor=outcome.factor,
                    control=outcome.control,
                    parent=block.parent_name,
                ),
                "household_universe": ACS_HOUSEHOLD_UNIVERSE,
            }
            if label:
                metadata["county_label"] = label
            if moe is not None:
                metadata["acs_margin_of_error"] = str(moe)
            specs.append(
                made(
                    TargetSpec(
                        name=name,
                        entity="household",
                        measure=name,
                        value=outcome.value,
                        period=tier.period,
                        source=f"US Census Bureau {ACS_TABLES} {measure} "
                        "(households), county share of the state sum",
                        family=ACS_HOUSEHOLDS_FAMILY,
                        metadata=metadata,
                        hierarchy=_acs_hierarchy(name, ACS_SOURCE_NAME, county=county),
                    ),
                    source_value=estimate,
                    adjustments=(_operator_rescale(outcome, block.parent_name),),
                )
            )
        receipts.append(
            {
                "state_fips": f"{block.state:02d}",
                "state_target": block.parent_name,
                "state_households": block.total,
                "counties": len(block.codes),
                "target_sum": controls.sum_of_lower_rows(
                    outcome.value for outcome in block_outcomes
                ),
                "counties_with_moe": sum(
                    tier.household_values[code][1] is not None for code in block.codes
                ),
            }
        )
    receipt = {
        "family": ACS_HOUSEHOLDS_FAMILY,
        "source_measure_id": measure,
        "source": f"{ACS_TABLES} county B11001",
        "bridge": bridge_receipt(COUNTY_ACS_HOUSEHOLDS, tier.household_bridge),
        "new_state_targets": len(receipts),
        "county_targets": len(specs) - len(receipts),
        "note": (
            "New state targets: each state's households target is the sum "
            "of its counties' ACS 5-year B11001_001E estimates, which moves "
            "state household counts to ACS 5-year levels (the county pilot "
            "found the release about 6% under ACS households). County rows "
            "split those state targets; group-quarters records count as "
            "no household."
        ),
        "blocks": receipts,
        "new_engine_columns": 0,
    }
    return specs, receipt


def county_block_closure(specs: Sequence, *, rtol: float) -> list[dict]:
    """Every (state parent, county rows) block of the SOI county rows.

    A block is the county specs that name one parent (``cross_grain_parent``).
    Returns one entry per block with the parent value, the county sum and
    ``ok`` (relative difference within ``rtol``).
    """

    _state_level, county_level = us_pass_grains(COUNTY_SOI)
    return _block_closure(
        specs,
        rtol=rtol,
        child="county",
        member=lambda spec: spec.metadata.get("ledger_geography_level") == county_level,
    )


def households_block_closure(specs: Sequence, *, rtol: float) -> list[dict]:
    """Every (state households row, county rows) block of the county tier.

    A block is the ACS households county rows that name one parent
    (``cross_grain_parent``); a made row carries ``geography_level``, not the
    Ledger's level. The state row is the sum of its counties
    (``acs_households_state_is_the_county_sum``), so a block that does not
    add up means that a later step moved one side. The entries are those of
    :func:`county_block_closure`.
    """

    _state_level, county_level = us_pass_grains(COUNTY_ACS_HOUSEHOLDS)
    return _block_closure(
        specs,
        rtol=rtol,
        child="county",
        member=lambda spec: (
            spec.family == ACS_HOUSEHOLDS_FAMILY
            and spec.metadata.get("geography_level") == county_level
        ),
    )

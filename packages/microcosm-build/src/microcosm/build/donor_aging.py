"""Declared aging of an imputation donor's dollar columns to the build year.

A donor file holds amounts at the level of its own year, or of whatever year a
processing step left them at. Every dollar column that a build imputes from
the donor must reach the build year's level once, before any step reads the
donor's levels: the fit's predictors, positive rates and tail bounds, and the
transfer that keeps the donor's level on the recipient arm. This module
applies one declared plan to a donor table and returns its receipt. It holds
no country's columns or sources. A country module resolves its declaration
into a :class:`DonorAgingPlan`, and :func:`age_donor` refuses a donor whose
outputs the plan does not cover exactly, so a new column cannot enter unaged.

Groups are the unit of aging. A group names its member columns. A record's
*leg* is the sign of the members' sum on that record: ``pos`` (above zero),
``neg`` (below zero) or ``signed`` (nonzero, one factor for both signs, for a
published "net income less loss" line). Every member of a record takes the
factor of the record's leg, so the members' ratios inside a record do not
change. A record whose members cancel (nonzero members, zero sum) takes the
factor of the group's first leg, so its sum stays zero. A leg takes its factor
from one basis:

* :class:`AnchorLeg`: a published level per carrier at the build year. The
  factor is that level over the donor's weighted level per carrier on the leg.
  So the aged donor carries the published level, whatever factor its file
  already carried.
* :class:`IndexLeg`: a factor that the country module gives, for a column with
  no comparable published line.
* :class:`ResidualLeg`: the factor that brings a published parent line to its
  level, given the factors of the parent's other members (a column that the
  publisher reports only inside a total).

A column outside every group follows group members:

* :class:`FollowRule`: the record factor of one base column (a derived
  column keeps its ratio to its base on every record).
* :class:`ComponentFollowRule`: the sum of components, each aged by the record
  factor of its own base (a subset of two entities' amounts).
* :class:`RatioFollowRule`: the ratio of the positive part of a base sum after
  and before aging (a column that a simulation drew in proportion to that
  positive part).

A column that is not a dollar amount, or that a later stage replaces, is
declared unaged with a reason.

A ``signed`` leg ages a record's profit and its loss by one factor. Where an
anchor or residual sets that factor from a net line, a net that is small next
to the gross amounts makes the factor sensitive to the donor's mass on either
sign. So the receipt gives each sign's level per carrier before and after the
factor, and marks an anchor or residual factor outside
:data:`SIGNED_FACTOR_REVIEW_RANGE` for review. The mark is a diagnostic: the
donor still ages.

Receipts hold aggregates only. Legs with fewer than
:data:`RECEIPT_MIN_RECORDS` unweighted records still age, but the receipt
withholds their levels and their anchor and residual factors, because a
published anchor and its factor give the donor's level back. Record counts
below ten are written ``"<3"`` or ``"3-9"``. A signed leg's gross detail
follows the same rule for each sign. Where one sign has fewer than ten
records, the detail withholds both signs' levels and the other sign's count,
because the leg's own count and level would give the small sign back by
difference. A country can mark rows that do not stand for one unit, such as
synthetic records made from a publisher's aggregate rows
(``disclosure_records``). They still age, but they do not count toward the
floor, so a cell of such rows alone is withheld.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

__all__ = [
    "DONOR_AGING_ATTR",
    "LEG_NEGATIVE",
    "LEG_POSITIVE",
    "LEG_SIGNED",
    "POSITIVE_PART_OF_EACH",
    "POSITIVE_PART_OF_SUM",
    "RECEIPT_MIN_RECORDS",
    "SIGNED_FACTOR_REVIEW",
    "SIGNED_FACTOR_REVIEW_RANGE",
    "AgingGroup",
    "AnchorLeg",
    "ComponentFollowRule",
    "DonorAgingError",
    "DonorAgingPlan",
    "FollowRule",
    "IndexLeg",
    "RatioFollowRule",
    "RatioTerm",
    "ResidualLeg",
    "age_donor",
    "band_record_count",
    "leg_level_scales",
    "record_leg_masks",
    "weighted_leg_level",
]

LEG_POSITIVE = "pos"
LEG_NEGATIVE = "neg"
LEG_SIGNED = "signed"
_LEGS = (LEG_POSITIVE, LEG_NEGATIVE, LEG_SIGNED)

POSITIVE_PART_OF_SUM = "of_sum"
POSITIVE_PART_OF_EACH = "of_each"
_POSITIVE_PARTS = (POSITIVE_PART_OF_SUM, POSITIVE_PART_OF_EACH)

#: The ``DataFrame.attrs`` key that marks an aged donor. A donor that carries
#: it is refused, so no column is aged twice.
DONOR_AGING_ATTR = "microcosm_donor_aging"

#: Receipts withhold the levels and the anchor and residual factors of a leg
#: with fewer unweighted records than this.
RECEIPT_MIN_RECORDS = 10

#: The receipt marks a ``signed`` leg's anchor or residual factor outside this
#: range for review. Halving or doubling a column's level per carrier is more
#: than income growth moves it between the donor's year and a build year, so
#: a factor outside the range is more likely a small net than growth. The
#: receipt's gross levels show which. An index factor does not depend on the
#: donor and is not marked.
SIGNED_FACTOR_REVIEW_RANGE = (0.5, 2.0)

#: The review mark of a signed factor outside :data:`SIGNED_FACTOR_REVIEW_RANGE`.
SIGNED_FACTOR_REVIEW = "signed_factor_outside_review_range"

#: Relative tolerance for the check that components sum to their column.
_COMPONENT_RTOL = 1e-9


class DonorAgingError(ValueError):
    """A donor or a plan that the declared aging refuses."""


@dataclass(frozen=True)
class AnchorLeg:
    """A leg aged to a published level per carrier at the build year.

    ``level`` is a magnitude per carrier for a ``pos`` or ``neg`` leg, and a
    signed amount per nonzero record for a ``signed`` leg. ``lineage`` names
    the published rows and the projection that gave it.
    """

    leg: str
    level: float
    lineage: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class IndexLeg:
    """A leg aged by a factor that the country module gives."""

    leg: str
    factor: float
    lineage: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ResidualLeg:
    """A leg aged so that a published parent line reaches its level.

    The parent is the sum of ``parent_members`` on the records where that sum
    is on ``parent_leg``. Its published level per carrier is ``parent_level``.
    The parent's other members age in their own groups first. Then this
    leg's factor makes the parent's aged level equal ``parent_level``.
    """

    leg: str
    parent_members: tuple[str, ...]
    parent_leg: str
    parent_level: float
    lineage: Mapping[str, object] = field(default_factory=dict)


Leg = AnchorLeg | IndexLeg | ResidualLeg


@dataclass(frozen=True)
class AgingGroup:
    """Member columns aged together, one factor for each leg of their sum."""

    name: str
    members: tuple[str, ...]
    legs: tuple[Leg, ...]


@dataclass(frozen=True)
class FollowRule:
    """A column aged by the record factor of one group member.

    Where the base's group gives the record no factor (the base's group is
    zero there), the column takes the base group's factor for its own sign.
    """

    column: str
    base: str
    note: str = ""


@dataclass(frozen=True)
class ComponentFollowRule:
    """A column that is a sum of components, each aged by its own base.

    ``components`` pairs each component column (a helper column of the donor
    table, not an output) with the group member whose record factor ages it.
    The components must sum to the column on every record.
    """

    column: str
    components: tuple[tuple[str, str], ...]
    note: str = ""


@dataclass(frozen=True)
class RatioTerm:
    """One term of a :class:`RatioFollowRule`: a base sum, gated by a flag.

    Without ``before``, the term is the sum of the donor's ``bases`` before
    aging and the sum of the aged ``bases`` after. With ``before``, a helper
    column that holds the value the follower was drawn from, the term is that
    value before aging and that value times the bases' record factor after:
    the bases' factors weighted by their magnitudes on the record, or, where
    every base is zero, the first base's group factor for the sign of the
    value. ``flag`` gates the term on both sides: a helper column, or an
    output that the plan declares unaged (a flag is read, never aged).
    """

    bases: tuple[str, ...]
    flag: str | None = None
    before: str | None = None


@dataclass(frozen=True)
class RatioFollowRule:
    """A column aged by the growth of the positive part of its terms.

    ``of_sum``: the factor is ``max(T', 0) / T`` where ``T > 0`` and one
    elsewhere, with ``T`` the terms' sum before aging and ``T'`` after.
    ``of_each``: the factor is ``sum(max(t', 0)) / sum(max(t, 0))`` over the
    terms, where the denominator is above zero, and one elsewhere.
    """

    column: str
    terms: tuple[RatioTerm, ...]
    positive_part: str = POSITIVE_PART_OF_SUM
    note: str = ""


Follow = FollowRule | ComponentFollowRule | RatioFollowRule


@dataclass(frozen=True)
class DonorAgingPlan:
    """One donor's resolved aging: groups, follow rules and unaged columns."""

    plan_id: str
    to_period: int | str
    groups: tuple[AgingGroup, ...]
    follows: tuple[Follow, ...] = ()
    unaged: Mapping[str, str] = field(default_factory=dict)

    def declared_columns(self) -> tuple[str, ...]:
        """Return every output column the plan declares, in plan order."""

        columns: list[str] = []
        for group in self.groups:
            columns.extend(group.members)
        columns.extend(rule.column for rule in self.follows)
        columns.extend(self.unaged)
        return tuple(columns)


def band_record_count(count: int) -> int | str:
    """Return a record count, written ``"<3"`` or ``"3-9"`` below ten."""

    count = int(count)
    if count < 3:
        return "<3"
    if count < 10:
        return "3-9"
    return count


def record_leg_masks(values: np.ndarray) -> dict[str, np.ndarray]:
    """Return the record mask of each leg of ``values``."""

    values = np.asarray(values, dtype=np.float64)
    return {
        LEG_POSITIVE: values > 0.0,
        LEG_NEGATIVE: values < 0.0,
        LEG_SIGNED: values != 0.0,
    }


def weighted_leg_level(
    values: np.ndarray,
    weights: np.ndarray,
    leg: str,
) -> tuple[float | None, float, int]:
    """Return a leg's weighted level per carrier, carrier weight and records.

    The level is a magnitude for ``pos`` and ``neg`` and a signed mean for
    ``signed``. It is ``None`` where the leg has no carrier weight.
    """

    if leg not in _LEGS:
        raise DonorAgingError(f"Unknown leg {leg!r}; expected one of {_LEGS}.")
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    mask = record_leg_masks(values)[leg]
    carrier_weight = float(weights[mask].sum())
    records = int(mask.sum())
    if carrier_weight <= 0.0:
        return None, carrier_weight, records
    level = float(weights[mask] @ values[mask]) / carrier_weight
    if leg != LEG_SIGNED:
        level = abs(level)
    return level, carrier_weight, records


def leg_level_scales(
    arm_values: np.ndarray,
    arm_weights: np.ndarray,
    reference_values: np.ndarray,
    reference_weights: np.ndarray,
) -> dict[str, dict[str, object]]:
    """Return the scale for each sign leg that gives the arm the reference level.

    Both inputs are group sums at the grain that carries the weights. The
    ``pos`` and ``neg`` legs each get ``reference level / arm level`` per
    carrier. A leg that the reference lacks gets scale zero, so the
    reference's sign pattern holds. A leg that the arm lacks keeps scale one
    and is reported, because scaling cannot make carriers. Each entry also
    holds the arm's and the reference's carrier rates and levels before the
    scale.
    """

    reference_values = np.asarray(reference_values, dtype=np.float64)
    reference_weights = np.asarray(reference_weights, dtype=np.float64)
    arm_values = np.asarray(arm_values, dtype=np.float64)
    arm_weights = np.asarray(arm_weights, dtype=np.float64)
    reference_total = float(reference_weights.sum())
    arm_total = float(arm_weights.sum())
    result: dict[str, dict[str, object]] = {}
    for leg in (LEG_POSITIVE, LEG_NEGATIVE):
        reference_level, reference_weight, reference_records = weighted_leg_level(
            reference_values, reference_weights, leg
        )
        arm_level, arm_weight, arm_records = weighted_leg_level(
            arm_values, arm_weights, leg
        )
        entry: dict[str, object] = {
            "reference_records": reference_records,
            "arm_records": arm_records,
            "reference_carrier_rate": (
                reference_weight / reference_total if reference_total > 0 else None
            ),
            "arm_carrier_rate": arm_weight / arm_total if arm_total > 0 else None,
            "reference_level": reference_level,
            "arm_level_before": arm_level,
        }
        if arm_level is None or arm_level == 0.0:
            entry["scale"] = 1.0
            entry["status"] = (
                "arm_lacks_leg" if reference_level is not None else "both_lack_leg"
            )
        elif reference_level is None:
            entry["scale"] = 0.0
            entry["status"] = "reference_lacks_leg"
        else:
            entry["scale"] = reference_level / arm_level
            entry["status"] = "scaled"
        result[leg] = entry
    return result


def age_donor(
    frame: pd.DataFrame,
    *,
    weights: Sequence[float] | np.ndarray,
    plan: DonorAgingPlan,
    columns: Sequence[str],
    disclosure_records: Sequence[bool] | np.ndarray | None = None,
    withheld_columns: Collection[str] = (),
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Age ``columns`` of ``frame`` by ``plan``; return the frame and receipt.

    Args:
        frame: The donor table, one row per donor record. It holds the
            outputs and any helper columns that the plan's follow rules name.
        weights: Donor weights aligned with the rows.
        plan: The resolved plan. It must declare ``columns`` exactly.
        columns: The donor's output columns.
        disclosure_records: Which rows count toward the receipt's floor of
            :data:`RECEIPT_MIN_RECORDS` records; by default every row. Mark
            ``False`` a row that does not stand for one unit, such as a
            synthetic record made from a publisher's aggregate row, so that
            a receipt cell of such rows alone is withheld.
        withheld_columns: Columns whose levels the receipt withholds however
            many records they have, because a later step drops some of their
            amounts and the published file shows the rest.

    Returns:
        A copy of ``frame`` with every aged column moved, stamped under
        :data:`DONOR_AGING_ATTR`, and the receipt.

    Raises:
        DonorAgingError: If the frame is already aged; the plan and the
            outputs differ; a column is declared twice or is missing from the
            frame; a group has nonzero records outside its declared legs; a
            factor is not finite and positive; an anchored or residual leg has
            no carriers; components do not sum to their column; or a follower
            needs a leg that its base's group does not declare.
    """

    if DONOR_AGING_ATTR in frame.attrs:
        raise DonorAgingError(
            f"Donor is already aged ({frame.attrs[DONOR_AGING_ATTR]!r}); "
            "a column must not be aged twice."
        )
    _check_plan(plan, columns, frame)
    weight_array = np.asarray(weights, dtype=np.float64)
    if weight_array.shape != (len(frame),) or not np.isfinite(weight_array).all():
        raise DonorAgingError("Donor weights must be finite and align with the rows.")
    if (weight_array < 0.0).any():
        raise DonorAgingError("Donor weights must be nonnegative.")
    if disclosure_records is None:
        counted = np.ones(len(frame), dtype=bool)
    else:
        counted = np.asarray(disclosure_records)
        if counted.dtype != np.bool_ or counted.shape != (len(frame),):
            raise DonorAgingError(
                "disclosure_records must be one boolean per row of the donor."
            )

    raw = {
        column: _numeric_column(frame, column)
        for column in plan.declared_columns()
        if column not in plan.unaged
    }
    withheld = set(withheld_columns)
    unknown = sorted(withheld - set(plan.declared_columns()))
    if unknown:
        raise DonorAgingError(f"Donor aging withholds undeclared column(s) {unknown}.")
    # A leg without counted records shows no level.
    none_counted = np.zeros(len(frame), dtype=bool)
    state = _AgingState(raw=raw, weights=weight_array, counted=counted)

    receipt_groups = []
    for group in _group_order(plan.groups):
        state.counted = (
            none_counted if withheld.intersection(group.members) else counted
        )
        receipt_groups.append(_age_group(group, state))

    receipt_follows = []
    for rule in plan.follows:
        state.counted = none_counted if rule.column in withheld else counted
        receipt_follows.append(_age_follower(rule, frame, state))

    result = frame.copy()
    for column, values in state.aged.items():
        if not np.isfinite(values).all():
            raise DonorAgingError(f"Aging made {column!r} nonfinite.")
        result[column] = values
    result.attrs[DONOR_AGING_ATTR] = plan.plan_id
    receipt: dict[str, object] = {
        "plan": plan.plan_id,
        "to_period": plan.to_period,
        "records": len(frame),
        "groups": receipt_groups,
        "follows": receipt_follows,
        "unaged": dict(plan.unaged),
        "signed_factor_review_range": list(SIGNED_FACTOR_REVIEW_RANGE),
        "disclosure": (
            "aggregates only: levels and anchor or residual factors of legs "
            f"with at least {RECEIPT_MIN_RECORDS} counted records; a signed "
            f"leg's gross levels only where both signs have at least "
            f"{RECEIPT_MIN_RECORDS} counted records; record counts below 10 "
            "banded; rows marked as not standing for one unit (such as "
            "synthetic records from aggregate rows) do not count"
        ),
    }
    if withheld:
        receipt["withheld_columns"] = sorted(withheld)
    return result, receipt


@dataclass
class _AgingState:
    raw: Mapping[str, np.ndarray]
    weights: np.ndarray
    #: The rows that count toward the receipt's disclosure floor.
    counted: np.ndarray
    aged: dict[str, np.ndarray] = field(default_factory=dict)
    record_factors: dict[str, np.ndarray] = field(default_factory=dict)
    group_of: dict[str, AgingGroup] = field(default_factory=dict)
    assigned: dict[str, np.ndarray] = field(default_factory=dict)
    leg_factors: dict[str, dict[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.aged = {column: values.copy() for column, values in self.raw.items()}


def _numeric_column(frame: pd.DataFrame, column: str) -> np.ndarray:
    values = pd.to_numeric(frame[column], errors="raise").to_numpy(
        dtype=np.float64, copy=True
    )
    if not np.isfinite(values).all():
        raise DonorAgingError(f"Donor column {column!r} has nonfinite values.")
    return values


def _check_plan(
    plan: DonorAgingPlan,
    columns: Sequence[str],
    frame: pd.DataFrame,
) -> None:
    declared = plan.declared_columns()
    duplicates = sorted({c for c in declared if declared.count(c) > 1})
    if duplicates:
        raise DonorAgingError(f"Donor aging declares {duplicates} more than once.")
    undeclared = sorted(set(columns) - set(declared))
    extra = sorted(set(declared) - set(columns))
    if undeclared or extra:
        raise DonorAgingError(
            "Donor aging must declare every donor output exactly: "
            f"undeclared {undeclared}, declared but not an output {extra}. "
            "Declare each new column's basis: an anchor, an index, a follow "
            "rule, or unaged with a reason."
        )
    missing = sorted(set(declared) - set(frame.columns))
    if missing:
        raise DonorAgingError(f"Donor table lacks declared column(s) {missing}.")
    members = {member for group in plan.groups for member in group.members}
    for group in plan.groups:
        _check_legs(group)
    for rule in plan.follows:
        bases, helpers = _follow_inputs(rule, plan.unaged)
        not_members = sorted(base for base in bases if base not in members)
        if not bases or not_members:
            raise DonorAgingError(
                f"Follow rule for {rule.column!r} needs group members as bases; "
                f"got {sorted(bases)} (not members: {not_members})."
            )
        declared_helpers = sorted(helper for helper in helpers if helper in declared)
        missing_helpers = sorted(h for h in helpers if h not in frame.columns)
        if declared_helpers or missing_helpers:
            raise DonorAgingError(
                f"Follow rule for {rule.column!r} needs helper columns that are "
                f"in the table and are not outputs; outputs {declared_helpers}, "
                f"missing {missing_helpers}."
            )
        if (
            isinstance(rule, RatioFollowRule)
            and rule.positive_part not in _POSITIVE_PARTS
        ):
            raise DonorAgingError(
                f"Follow rule for {rule.column!r} has positive part "
                f"{rule.positive_part!r}; expected one of {_POSITIVE_PARTS}."
            )


def _follow_inputs(
    rule: Follow,
    unaged: Mapping[str, str] | None = None,
) -> tuple[set[str], set[str]]:
    """Return a follow rule's base columns and its helper columns.

    A ratio term's flag that the plan declares unaged is an output the rule
    reads, not a helper, so it is in neither set.
    """

    unaged = unaged or {}
    if isinstance(rule, FollowRule):
        return {rule.base}, set()
    if isinstance(rule, ComponentFollowRule):
        return (
            {base for _, base in rule.components},
            {component for component, _ in rule.components},
        )
    if isinstance(rule, RatioFollowRule):
        bases: set[str] = set()
        helpers: set[str] = set()
        for term in rule.terms:
            bases.update(term.bases)
            if term.flag is not None and term.flag not in unaged:
                helpers.add(term.flag)
            if term.before is not None:
                helpers.add(term.before)
        return bases, helpers
    raise DonorAgingError(f"Unknown follow rule {type(rule).__name__}.")


def _check_legs(group: AgingGroup) -> None:
    names = [leg.leg for leg in group.legs]
    if not group.members:
        raise DonorAgingError(f"Aging group {group.name!r} has no member.")
    if not names:
        raise DonorAgingError(f"Aging group {group.name!r} has no leg.")
    if len(set(names)) != len(names) or any(name not in _LEGS for name in names):
        raise DonorAgingError(
            f"Aging group {group.name!r} has invalid legs {names}: name each of "
            f"{_LEGS} at most once."
        )
    if LEG_SIGNED in names and len(names) > 1:
        raise DonorAgingError(
            f"Aging group {group.name!r} mixes a signed leg with sign legs."
        )


def _group_order(groups: Sequence[AgingGroup]) -> list[AgingGroup]:
    """Return groups with residual groups after the groups they read."""

    def is_residual(group: AgingGroup) -> bool:
        return any(isinstance(leg, ResidualLeg) for leg in group.legs)

    return [g for g in groups if not is_residual(g)] + [
        g for g in groups if is_residual(g)
    ]


def _age_group(group: AgingGroup, state: _AgingState) -> dict[str, object]:
    weights = state.weights
    group_sum = np.sum([state.raw[member] for member in group.members], axis=0)
    masks = record_leg_masks(group_sum)
    declared = [leg.leg for leg in group.legs]
    covered = np.zeros(len(group_sum), dtype=bool)
    for name in declared:
        covered |= masks[name]
    outside = (group_sum != 0.0) & ~covered
    if outside.any():
        raise DonorAgingError(
            f"Aging group {group.name!r} has "
            f"{band_record_count(int(outside.sum()))} record(s) on a leg it "
            f"does not declare (declared {declared}); declare that leg's basis."
        )
    any_member = np.zeros(len(group_sum), dtype=bool)
    for member in group.members:
        any_member |= state.raw[member] != 0.0
    cancelled = any_member & (group_sum == 0.0)

    factors = np.ones(len(group_sum), dtype=np.float64)
    leg_factors: dict[str, float] = {}
    leg_receipts = []
    for leg in group.legs:
        level, carrier_weight, records = weighted_leg_level(group_sum, weights, leg.leg)
        factor, basis, extra = _leg_factor(group, leg, level, state)
        factors[masks[leg.leg]] = factor
        leg_factors[leg.leg] = factor
        counted_records = int((masks[leg.leg] & state.counted).sum())
        leg_receipt = _leg_receipt(
            leg, basis, factor, level, carrier_weight, records, counted_records, extra
        )
        if leg.leg == LEG_SIGNED:
            leg_receipt.update(
                _signed_leg_detail(
                    group_sum,
                    weights,
                    state.counted,
                    basis,
                    factor,
                    leg_receipt["factor"],
                )
            )
        leg_receipts.append(leg_receipt)
    factors[cancelled] = leg_factors[declared[0]]

    for member in group.members:
        state.aged[member] = state.raw[member] * factors
        state.record_factors[member] = factors
        state.group_of[member] = group
    state.assigned[group.name] = covered | cancelled
    state.leg_factors[group.name] = leg_factors
    return {
        "group": group.name,
        "members": list(group.members),
        "legs": leg_receipts,
        "cancelled_records": band_record_count(int(cancelled.sum())),
    }


def _leg_factor(
    group: AgingGroup,
    leg: Leg,
    level: float | None,
    state: _AgingState,
) -> tuple[float, str, dict[str, object]]:
    extra: dict[str, object] = {}
    if isinstance(leg, AnchorLeg):
        if level is None or level == 0.0:
            raise DonorAgingError(
                f"Aging group {group.name!r} anchors its {leg.leg} leg, which "
                "has no donor carriers."
            )
        factor = float(leg.level) / level
        basis = "anchor"
        extra["anchor_level"] = float(leg.level)
    elif isinstance(leg, IndexLeg):
        factor = float(leg.factor)
        basis = "index"
    elif isinstance(leg, ResidualLeg):
        factor = _residual_factor(group, leg, state)
        basis = "residual"
        extra["parent_level"] = float(leg.parent_level)
        extra["parent_members"] = list(leg.parent_members)
        extra["parent_leg"] = leg.parent_leg
    else:
        raise DonorAgingError(f"Unknown leg type {type(leg).__name__}.")
    if not np.isfinite(factor) or factor <= 0.0:
        raise DonorAgingError(
            f"Aging group {group.name!r} {leg.leg} leg factor {factor!r} must be "
            "finite and positive."
        )
    extra["lineage"] = dict(leg.lineage)
    return factor, basis, extra


def _residual_factor(
    group: AgingGroup,
    leg: ResidualLeg,
    state: _AgingState,
) -> float:
    if leg.parent_leg not in (LEG_POSITIVE, LEG_NEGATIVE):
        raise DonorAgingError(
            f"Residual group {group.name!r} needs a pos or neg parent leg."
        )
    own = [m for m in leg.parent_members if m in group.members]
    others = [m for m in leg.parent_members if m not in group.members]
    if not own:
        raise DonorAgingError(
            f"Residual group {group.name!r} is not a member of its parent "
            f"{list(leg.parent_members)}."
        )
    not_aged = [m for m in others if m not in state.group_of]
    if not_aged:
        raise DonorAgingError(
            f"Residual group {group.name!r} needs parent member(s) {not_aged} "
            "aged by a group that is not residual."
        )
    weights = state.weights
    parent_raw = np.sum([state.raw[m] for m in leg.parent_members], axis=0)
    mask = record_leg_masks(parent_raw)[leg.parent_leg]
    parent_weight = float(weights[mask].sum())
    if parent_weight <= 0.0:
        raise DonorAgingError(
            f"Residual group {group.name!r} parent leg has no donor carriers."
        )
    others_aged = (
        float(weights[mask] @ np.sum([state.aged[m] for m in others], axis=0)[mask])
        if others
        else 0.0
    )
    own_raw = float(weights[mask] @ np.sum([state.raw[m] for m in own], axis=0)[mask])
    if own_raw == 0.0:
        raise DonorAgingError(
            f"Residual group {group.name!r} has no mass on its parent's leg."
        )
    sign = -1.0 if leg.parent_leg == LEG_NEGATIVE else 1.0
    target_mass = sign * float(leg.parent_level) * parent_weight
    return (target_mass - others_aged) / own_raw


def _leg_receipt(
    leg: Leg,
    basis: str,
    factor: float,
    level: float | None,
    carrier_weight: float,
    records: int,
    counted_records: int,
    extra: Mapping[str, object],
) -> dict[str, object]:
    disclosed = counted_records >= RECEIPT_MIN_RECORDS
    entry: dict[str, object] = {
        "leg": leg.leg,
        "basis": basis,
        "records": band_record_count(records),
        "weighted_carriers": carrier_weight if disclosed else None,
        "donor_level_before": level if disclosed else None,
        "donor_level_after": (
            level * factor if disclosed and level is not None else None
        ),
        # An index factor does not depend on the donor. An anchor or residual
        # factor does, and the receipt withholds it with the level it reveals.
        "factor": factor if disclosed or basis == "index" else None,
    }
    entry.update(extra)
    return entry


def _signed_leg_detail(
    values: np.ndarray,
    weights: np.ndarray,
    counted: np.ndarray,
    basis: str,
    factor: float,
    disclosed_factor: float | None,
) -> dict[str, object]:
    """Return a signed leg's gross levels by sign and its review marks.

    One factor scales the leg's profits and losses alike, so each sign's
    level per carrier moves by that factor. Where a sign has fewer than
    :data:`RECEIPT_MIN_RECORDS` records, its count is banded and the other
    sign's count is withheld. Where a sign has fewer counted records than
    that, both signs' levels are withheld.
    """

    by_sign = {
        sign: weighted_leg_level(values, weights, sign)
        for sign in (LEG_POSITIVE, LEG_NEGATIVE)
    }
    counted_by_sign = {
        sign: int((record_leg_masks(values)[sign] & counted).sum())
        for sign in (LEG_POSITIVE, LEG_NEGATIVE)
    }
    few_records = (
        min(records for _, _, records in by_sign.values()) < RECEIPT_MIN_RECORDS
    )
    withheld = min(counted_by_sign.values()) < RECEIPT_MIN_RECORDS
    gross: dict[str, dict[str, object]] = {}
    for sign, (level, carrier_weight, records) in by_sign.items():
        if few_records:
            shown_records = (
                band_record_count(records) if records < RECEIPT_MIN_RECORDS else None
            )
        else:
            shown_records = records
        gross[sign] = {
            "records": shown_records,
            "weighted_carriers": None if withheld else carrier_weight,
            "level_before": None if withheld else level,
            "level_after": None if withheld or level is None else level * factor,
        }
    review = []
    low, high = SIGNED_FACTOR_REVIEW_RANGE
    if (
        basis != "index"
        and disclosed_factor is not None
        and not low <= disclosed_factor <= high
    ):
        review.append(SIGNED_FACTOR_REVIEW)
    return {"gross": gross, "review": review}


def _base_factor(
    base: str,
    values: np.ndarray,
    state: _AgingState,
    column: str,
) -> tuple[np.ndarray, int]:
    """Return ``base``'s record factors for ``values`` and the fallback count.

    Where the base's group gives the record no factor and ``values`` is
    nonzero, the record takes the group's factor for the sign of ``values``.
    """

    group = state.group_of[base]
    factors = state.record_factors[base].copy()
    fallback = ~state.assigned[group.name] & (values != 0.0)
    legs = state.leg_factors[group.name]
    for sign, leg in ((1.0, LEG_POSITIVE), (-1.0, LEG_NEGATIVE)):
        rows = fallback & (np.sign(values) == sign)
        if not rows.any():
            continue
        if leg in legs:
            factors[rows] = legs[leg]
        elif LEG_SIGNED in legs:
            factors[rows] = legs[LEG_SIGNED]
        else:
            raise DonorAgingError(
                f"Follow rule for {column!r} has {band_record_count(int(rows.sum()))} "
                f"{leg} record(s) where its base {base!r} is zero, and the "
                f"base's group {group.name!r} declares no {leg} leg."
            )
    return factors, int(fallback.sum())


def _age_follower(
    rule: Follow,
    frame: pd.DataFrame,
    state: _AgingState,
) -> dict[str, object]:
    raw = state.raw[rule.column]
    fallback_records = 0
    if isinstance(rule, FollowRule):
        factors, fallback_records = _base_factor(rule.base, raw, state, rule.column)
        aged = raw * factors
        kind = "follow"
        bases = [rule.base]
    elif isinstance(rule, ComponentFollowRule):
        aged = np.zeros(len(raw), dtype=np.float64)
        total = np.zeros(len(raw), dtype=np.float64)
        for component, base in rule.components:
            values = _numeric_column(frame, component)
            factors, count = _base_factor(base, values, state, rule.column)
            fallback_records += count
            aged = aged + values * factors
            total = total + values
        tolerance = _COMPONENT_RTOL * np.maximum(1.0, np.abs(raw))
        if (np.abs(total - raw) > tolerance).any():
            raise DonorAgingError(
                f"Components of {rule.column!r} do not sum to the column."
            )
        kind = "components"
        bases = [base for _, base in rule.components]
    elif isinstance(rule, RatioFollowRule):
        factors, fallback_records = _ratio_factors(rule, frame, state)
        aged = raw * factors
        kind = f"positive_part_ratio_{rule.positive_part}"
        bases = sorted({base for term in rule.terms for base in term.bases})
    else:
        raise DonorAgingError(f"Unknown follow rule {type(rule).__name__}.")
    state.aged[rule.column] = aged

    weights = state.weights
    nonzero = raw != 0.0
    raw_mass = float(weights[nonzero] @ raw[nonzero])
    disclosed = (
        int((nonzero & state.counted).sum()) >= RECEIPT_MIN_RECORDS and raw_mass != 0.0
    )
    return {
        "column": rule.column,
        "kind": kind,
        "bases": bases,
        "note": rule.note,
        "nonzero_records": band_record_count(int(nonzero.sum())),
        "fallback_records": band_record_count(fallback_records),
        "mass_ratio": (
            float(weights[nonzero] @ aged[nonzero]) / raw_mass if disclosed else None
        ),
    }


def _term_record_factor(
    term: RatioTerm,
    before: np.ndarray,
    state: _AgingState,
    column: str,
) -> tuple[np.ndarray, int]:
    """Return the bases' magnitude-weighted record factor for ``before``."""

    magnitude = np.zeros(len(before), dtype=np.float64)
    weighted = np.zeros(len(before), dtype=np.float64)
    for base in term.bases:
        size = np.abs(state.raw[base])
        magnitude = magnitude + size
        weighted = weighted + size * state.record_factors[base]
    covered = magnitude > 0.0
    fallback_values = np.where(covered, 0.0, before)
    factors, fallback_records = _base_factor(
        term.bases[0], fallback_values, state, column
    )
    factors[covered] = weighted[covered] / magnitude[covered]
    return factors, fallback_records


def _ratio_factors(
    rule: RatioFollowRule,
    frame: pd.DataFrame,
    state: _AgingState,
) -> tuple[np.ndarray, int]:
    size = len(state.raw[rule.column])
    before_terms = []
    after_terms = []
    fallback_records = 0
    for term in rule.terms:
        gate = (
            pd.to_numeric(frame[term.flag], errors="raise").to_numpy() != 0
            if term.flag is not None
            else np.ones(size, dtype=bool)
        )
        if term.before is None:
            before = np.sum([state.raw[base] for base in term.bases], axis=0)
            after = np.sum([state.aged[base] for base in term.bases], axis=0)
        else:
            before = _numeric_column(frame, term.before)
            factors, count = _term_record_factor(
                term, np.where(gate, before, 0.0), state, rule.column
            )
            fallback_records += count
            after = before * factors
        before_terms.append(np.where(gate, before, 0.0))
        after_terms.append(np.where(gate, after, 0.0))
    if rule.positive_part == POSITIVE_PART_OF_SUM:
        before_total = np.sum(before_terms, axis=0)
        after_total = np.maximum(np.sum(after_terms, axis=0), 0.0)
    else:
        before_total = np.sum([np.maximum(t, 0.0) for t in before_terms], axis=0)
        after_total = np.sum([np.maximum(t, 0.0) for t in after_terms], axis=0)
    factors = np.ones(size, dtype=np.float64)
    positive = before_total > 0.0
    factors[positive] = after_total[positive] / before_total[positive]
    return factors, fallback_records

"""The row-level pass beside the cross-grain operator.

:mod:`microcosm.build.cross_grain` reconciles a surface that is a data frame,
and its receipt names legs, not rows. A caller that holds target rows wants
the answer for each row: its new value, what reconciled it, with which
factor, and under which control row. :func:`reconcile_rows` runs the operator
and gives that answer. It holds no country: the caller supplies the rows,
the measurements and the rule.

The module also holds the arithmetic of the two kinds of derived control: a
control that no source publishes as one row. :func:`sum_of_lower_rows` is the
sum of the lower rows, and :func:`scaled_control` is a value times a share.
Every control is divided by the operator's own rule (microcosm#1760).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.cross_grain import (
    EXACT_SIGNATURE_CONTROL,
    CrossGrainPartition,
    CrossGrainRule,
    _contract_target_id,
    _control_grains,
    _inconsistency_identity,
    _measurement_signature,
    _row_legs,
    apply_cross_grain_partitions,
    apply_cross_grain_reconciliation,
)

# ---------------------------------------------------------------------------
# The row-level pass
# ---------------------------------------------------------------------------

RECONCILED = "reconciled"
UNBOUND = "unbound"
UNTOUCHED = "untouched"


@dataclass(frozen=True)
class SurfaceRow:
    """One row of a reconciliation surface."""

    grain: str
    geography_id: str
    target_id: str
    value: float


@dataclass(frozen=True)
class RowOutcome:
    """What a pass did with one surface row.

    ``status`` is :data:`RECONCILED` (the row was divided from a control),
    :data:`UNBOUND` (its leg was out of the bound of a bridge that unbinds, so
    the row keeps its value and the caller takes it off its surface) or
    :data:`UNTOUCHED` (a control row, or a row that no group covers).
    ``control`` is the bridge id, ``exact_signature``, or the id of the
    partition whose member the row is. ``factor`` and ``lower_total`` are
    those of the row's leg, or of its partition's cell. ``parent`` is the
    position of the control row, when the control is one row.
    """

    value: float
    status: str = UNTOUCHED
    control: str | None = None
    factor: float | None = None
    lower_total: float | None = None
    parent: int | None = None


def reconcile_rows(
    rows: Sequence[SurfaceRow],
    bound_higher_targets: Iterable[str],
    signatures: Mapping[str, Mapping[str, Any]],
    rule: CrossGrainRule,
    *,
    expected_members: Mapping[str, Mapping[str, frozenset[str]]] | None = None,
    licensed_empty_legs: Mapping[str, frozenset[str]] | None = None,
    partitions: Sequence[CrossGrainPartition] = (),
) -> tuple[list[RowOutcome], dict[str, Any]]:
    """Run the operator on ``rows`` and say what it did with each row.

    ``partitions`` run after the reconciliation, on its result
    (:func:`microcosm.build.cross_grain.apply_cross_grain_partitions`): a
    member takes the factor of its partition's cell, from the parent's value
    as the reconciliation left it. Returns one :class:`RowOutcome` for each
    row, in the order of ``rows``, and the operator's pass receipt, which
    holds the partition receipt under ``partitions``,
    ``parents_without_members`` and ``members_absent`` when partitions run.

    Three shapes that the operator accepts are refused here, because the
    answer for a row would be wrong:

    - a leg whose id holds ``+``: the operator's receipt joins the legs of
      one control with ``+``, so such a leg cannot be found again;
    - a row that two groups reconcile (a lower target under a bridge and
      under a control of its own measurement): a row names one control and
      one factor;
    - a partition member that a group or another partition also reconciles,
      or the parent of a partition that is a member of one: a partition runs
      after the reconciliation, so a second control would not be met.
    """

    for row in rows:
        joined = [leg for leg in _row_legs(row.geography_id, rule) if "+" in leg]
        if joined:
            raise ValueError(
                f"cross-grain row at {row.geography_id!r} sits on leg "
                f"{joined[0]!r}; a leg id that holds '+' cannot be named for "
                "each row."
            )
    frame = pd.DataFrame(
        [
            (row.grain, row.geography_id, row.target_id, float(row.value))
            for row in rows
        ],
        columns=["grain", "geography_id", "target_id", "value"],
    )
    reconciled, receipt = apply_cross_grain_reconciliation(
        frame,
        bound_higher_targets,
        signatures,
        rule,
        expected_members=expected_members,
        licensed_empty_legs=licensed_empty_legs,
    )
    partitions = tuple(partitions)
    partition_receipt: dict[str, Any] | None = None
    if partitions:
        members = {
            _contract_target_id(member)
            for partition in partitions
            for member in partition.member_target_ids
        }
        nested = sorted(
            partition.partition_id
            for partition in partitions
            if _contract_target_id(partition.parent_target_id) in members
        )
        if nested:
            raise ValueError(
                f"cross-grain partition(s) {nested} have a parent that is a "
                "member of a partition; a member's value is final only after "
                "every partition ran."
            )
        reconciled, partition_receipt = apply_cross_grain_partitions(
            frame, reconciled, partitions
        )
    values = reconciled["value"].to_numpy(dtype=np.float64).tolist()
    control_grains = set(_control_grains(rule))
    target_ids = [_contract_target_id(row.target_id) for row in rows]
    controls: dict[tuple[str, str], int] = {}
    lower: dict[tuple[str, str, str], list[int]] = {}
    for position, (row, target_id) in enumerate(zip(rows, target_ids, strict=True)):
        if row.grain in control_grains:
            controls.setdefault((target_id, row.geography_id), position)
        for leg in _row_legs(row.geography_id, rule):
            lower.setdefault((target_id, row.grain, leg), []).append(position)
    identities: dict[str, list[str]] = {}
    for target_id in dict.fromkeys(target_ids):
        if target_id in signatures:
            identity = _inconsistency_identity(
                "signature",
                "",
                _measurement_signature(signatures[target_id], rule.signature_fields),
            )
            identities.setdefault(identity, []).append(target_id)
    lower_side = {
        bridge.bridge_id: _contract_target_id(bridge.lower_side)
        for bridge in rule.bridges
    }

    def parent_of(leg: Mapping[str, Any]) -> int | None:
        higher = leg["higher_target_ids"]
        if len(higher) != 1:
            return None
        return controls.get((str(higher[0]), str(leg["parent_geography_id"])))

    outcomes = [RowOutcome(value=value) for value in values]
    for group in receipt["groups"]:
        bridge_id = group["bridge_id"]
        if bridge_id is None:
            control = EXACT_SIGNATURE_CONTROL
            lower_targets = identities.get(
                group["inconsistency_id"].rsplit(":", 1)[0], []
            )
        else:
            control = str(bridge_id)
            lower_targets = [lower_side[bridge_id]]
        for leg in group["legs"]:
            parent = parent_of(leg)
            for target_id in lower_targets:
                for name in str(leg["leg"]).split("+"):
                    for position in lower.get(
                        (target_id, group["lower_grain"], name), ()
                    ):
                        if outcomes[position].status != UNTOUCHED:
                            raise ValueError(
                                f"cross-grain row {position} of target "
                                f"{target_id!r} is reconciled by "
                                f"{outcomes[position].control!r} and by "
                                f"{control!r}; a row names one control."
                            )
                        outcomes[position] = RowOutcome(
                            value=values[position],
                            status=RECONCILED,
                            control=control,
                            factor=float(leg["declared_factor"]),
                            lower_total=float(leg["old_total"]),
                            parent=parent,
                        )
    for leg in receipt.get("unbound_legs", ()):
        parent = parent_of(leg)
        for position in leg["positions"]:
            outcomes[position] = RowOutcome(
                value=values[position],
                status=UNBOUND,
                control=str(leg["bridge_id"]),
                factor=float(leg["factor_on_input_totals"]),
                parent=parent,
            )
    if partition_receipt is None:
        return outcomes, receipt
    at_cell: dict[tuple[str, str, str], list[int]] = {}
    for position, (row, target_id) in enumerate(zip(rows, target_ids, strict=True)):
        at_cell.setdefault((target_id, row.grain, row.geography_id), []).append(
            position
        )
    for partition, block in zip(
        partitions, partition_receipt["partitions"], strict=True
    ):
        for cell in block["cells"]:
            where = (str(cell["grain"]), str(cell["geography_id"]))
            (parent,) = at_cell[
                (_contract_target_id(partition.parent_target_id), *where)
            ]
            for member in partition.member_target_ids:
                for position in at_cell.get((_contract_target_id(member), *where), ()):
                    if outcomes[position].status != UNTOUCHED:
                        raise ValueError(
                            f"cross-grain row {position} of target {member!r} "
                            f"is a member of partition {partition.partition_id!r} "
                            f"and is reconciled by {outcomes[position].control!r}; "
                            "a row names one control."
                        )
                    outcomes[position] = RowOutcome(
                        value=values[position],
                        status=RECONCILED,
                        control=partition.partition_id,
                        factor=float(cell["declared_factor"]),
                        lower_total=float(cell["old_total"]),
                        parent=parent,
                    )
    return outcomes, {**receipt, **partition_receipt}


# ---------------------------------------------------------------------------
# A derived control
# ---------------------------------------------------------------------------


def sum_of_lower_rows(values: Iterable[float]) -> float:
    """A total that is the exactly rounded sum of its own lower rows."""

    return math.fsum(float(value) for value in values)


def scaled_control(value: float, numerator: float, denominator: float) -> float:
    """A control that is a value times a share: ``value x numerator / denominator``.

    The lower rows are parts of a total of their own source, ``denominator``,
    and ``numerator`` is their sum. Another source gives ``value`` for that
    total. The control is the part of ``value`` that belongs to the lower
    rows. Dividing it among them gives each lower row one factor,
    ``value / denominator``: a lower row keeps its share of its own source's
    total, and the lower rows are not scaled to sum to ``value``.

    Raises:
        ValueError: If a term is not finite, if the denominator is zero, or
            if the numerator and the denominator differ in sign.
    """

    value, numerator, denominator = float(value), float(numerator), float(denominator)
    if not all(math.isfinite(term) for term in (value, numerator, denominator)):
        raise ValueError(
            "A scaled control needs finite terms, got "
            f"{value!r} x {numerator!r} / {denominator!r}."
        )
    if denominator == 0.0:
        raise ValueError("A scaled control has a denominator of zero.")
    if numerator * denominator < 0.0:
        raise ValueError(
            "A scaled control has a numerator and a denominator of opposite "
            f"signs ({numerator!r} over {denominator!r})."
        )
    return value * (numerator / denominator)

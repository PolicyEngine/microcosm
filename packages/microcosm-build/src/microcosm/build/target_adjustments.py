"""A target's adjustments, as typed data (review of microcosm#1791, step 3).

A compile changes the value of a target only by a rescale: the value times a
factor that a declared rule gives. An :class:`AdjustedTarget` holds its source
value and its rescales, in order. Its value is its source value times every
factor, and the period of its value is the period at which the last rescale
left it.

There are two kinds of rescale:

- A **control** rescales a row to a control: a national total, a parent row,
  an uprating index. It comes first, and a target takes at most one. "A row
  takes one control" is this one check, in :func:`adjust` and
  :func:`with_period`, and not a check in each pass.
- **Aging** comes last, at most once.

A pass gives each rescale the metadata that records it (``record``):
:func:`adjust` writes it when the pass applies the rescale, and it is the
metadata that a saved registry carried before these types, key for key and in
the same order. :func:`saved` gives the plain target that a registry saves. A
plain :class:`~microcosm.calibrate.TargetSpec` (one from a saved registry, or
one that a test writes) holds no typed record: it has only its metadata.

This module holds no country code. Each pass gives its own rule ids and
metadata keys.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from typing import Any

from microcosm.calibrate import TargetSpec

#: A rescale to a control: the one that a target takes before aging.
CONTROL = "control"
#: The aging of a value to the build period: the last rescale.
AGING = "aging"
KINDS = (CONTROL, AGING)


@dataclass(frozen=True)
class PublishedTotal:
    """A denominator that one published row gives: its name and value."""

    fact_id: str
    value: float


@dataclass(frozen=True)
class SumOfRows:
    """A denominator that the compile adds up: the rows of one block."""

    source: str
    value: float
    members: tuple[str, ...] = ()


@dataclass(frozen=True)
class Rescale:
    """One change of a target's value: the value times ``factor``.

    Attributes:
        rule: The declared rule that gave the factor: a bridge or partition
            id, an uprating index, an aging model.
        factor: The factor.
        control: What the rule rescaled the row to: the control or parent
            row, or the series that gave an aging factor.
        denominator: What the factor divides the control by, where the rule
            has one.
        to_period: The period at which the rescale leaves the value, or
            ``None`` where the value keeps its period.
        kind: :data:`CONTROL` or :data:`AGING`.
    """

    rule: str
    factor: float
    control: str
    denominator: PublishedTotal | SumOfRows | None = None
    to_period: str | None = None
    kind: str = CONTROL

    def __post_init__(self) -> None:
        if not isinstance(self.rule, str) or not self.rule:
            raise ValueError(f"A rescale needs a rule id, got {self.rule!r}.")
        if not isinstance(self.control, str) or not self.control:
            raise ValueError(
                f"Rescale {self.rule!r} needs a control, got {self.control!r}."
            )
        factor = float(self.factor)
        if not math.isfinite(factor):
            raise ValueError(f"Rescale {self.rule!r} has the factor {factor!r}.")
        object.__setattr__(self, "factor", factor)
        if self.kind not in KINDS:
            raise ValueError(
                f"Rescale {self.rule!r} is of kind {self.kind!r}, not one of {KINDS}."
            )
        if self.to_period is not None:
            object.__setattr__(self, "to_period", str(self.to_period))


@dataclass(frozen=True, eq=False)
class AdjustedTarget(TargetSpec):
    """A target that holds its source value and its rescales.

    ``source_value`` is the value of the target where the compile made it,
    before any rescale (the value of a new target, when left out). Two
    targets are equal when their saved forms are (:func:`saved`), so a typed
    target equals the plain target that a registry saves for it.
    """

    source_value: float | None = field(default=None, repr=False)
    adjustments: tuple[Rescale, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        source = self.value if self.source_value is None else float(self.source_value)
        object.__setattr__(self, "source_value", source)
        adjustments = tuple(self.adjustments)
        wrong = [
            type(item).__name__ for item in adjustments if not isinstance(item, Rescale)
        ]
        if wrong:
            raise TypeError(
                f"Target {self.name!r}: adjustments must be Rescale, got {wrong}."
            )
        _require_order(self.name, adjustments)
        object.__setattr__(self, "adjustments", adjustments)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TargetSpec):
            return NotImplemented
        return saved(self) == saved(other)

    __hash__ = TargetSpec.__hash__

    @property
    def control_rescale(self) -> Rescale | None:
        """The control that rescaled the target, or ``None``."""

        return next((item for item in self.adjustments if item.kind == CONTROL), None)

    @property
    def factor(self) -> float:
        """The product of every factor: the value over the source value."""

        return math.prod(item.factor for item in self.adjustments)

    def value_period(self, source_period: str) -> str:
        """The period of the value: where the last rescale that moved it left it."""

        for item in reversed(self.adjustments):
            if item.to_period is not None:
                return item.to_period
        return source_period

    def to_dict(self) -> dict[str, Any]:
        """The saved form: that of the plain target (:func:`saved`)."""

        return saved(self).to_dict()


def _require_order(name: str, adjustments: tuple[Rescale, ...]) -> None:
    """Refuse a second control, a second aging, or a control after aging."""

    controls = [item.rule for item in adjustments if item.kind == CONTROL]
    if len(controls) > 1:
        raise ValueError(
            f"{name} takes the control {controls[1]!r} after {controls[0]!r}; a "
            "row takes one control."
        )
    agings = [index for index, item in enumerate(adjustments) if item.kind == AGING]
    if len(agings) > 1:
        raise ValueError(f"{name} is aged twice; a value is aged once.")
    if agings and agings[0] != len(adjustments) - 1:
        raise ValueError(
            f"{name} takes the control {adjustments[-1].rule!r} after its aging; "
            "aging is the last rescale."
        )


def _spec_fields(spec: TargetSpec) -> dict[str, Any]:
    return {item.name: getattr(spec, item.name) for item in fields(TargetSpec)}


def _record(record: Mapping[str, Any] | Iterable[tuple[str, Any]]) -> dict[str, str]:
    pairs = record.items() if isinstance(record, Mapping) else record
    return {str(key): str(value) for key, value in pairs}


def as_adjusted(spec: TargetSpec) -> AdjustedTarget:
    """A typed target: ``spec`` itself, or a plain one with its value as source."""

    if isinstance(spec, AdjustedTarget):
        return spec
    return AdjustedTarget(**_spec_fields(spec), source_value=spec.value)


def adjust(
    spec: TargetSpec,
    rescale: Rescale,
    *,
    record: Mapping[str, Any] | Iterable[tuple[str, Any]] = (),
    value: float | None = None,
    **changes: Any,
) -> AdjustedTarget:
    """Rescale a target: the one way that a pass changes a target's value.

    The value becomes ``value`` (the operator's value of the row, where it
    gives one) or the value times the factor. ``record`` goes to the
    metadata, in its order, and ``changes`` to the other fields. A plain
    target starts its typed record here, with its value as its source value.

    Raises:
        ValueError: If the target takes a second control or a second aging,
            or a control after aging.
    """

    target = as_adjusted(spec)
    new_value = target.value * rescale.factor if value is None else float(value)
    return replace(
        target,
        value=new_value,
        metadata={**target.metadata, **_record(record)},
        adjustments=(*target.adjustments, rescale),
        **changes,
    )


def made(
    spec: TargetSpec,
    *,
    source_value: float,
    adjustments: Iterable[Rescale] = (),
) -> AdjustedTarget:
    """A new target that a pass makes, with its source value and its rescales.

    The pass has already written the record of each rescale into the
    metadata of ``spec`` (a new row's keys can sit between other keys). A
    target that a pass makes from another target (``replace(parent, ...)``)
    takes none of the other's record.
    """

    return AdjustedTarget(
        **_spec_fields(spec),
        source_value=float(source_value),
        adjustments=tuple(adjustments),
    )


def with_period(
    spec: TargetSpec,
    to_period: str,
    *,
    record: Mapping[str, Any] | Iterable[tuple[str, Any]] = (),
    correct: bool = False,
) -> TargetSpec:
    """Give the period at which a target's control leaves its value.

    ``record`` goes to the metadata. With ``correct``, the control already
    has a period and this one replaces it (a restamped control fact is read
    at its data year). A plain target has no typed control: only its
    metadata changes.

    Raises:
        ValueError: If a typed target has no control, if its control already
            has a period (a row takes one control), or, with ``correct``, if
            it has none to correct.
    """

    if not isinstance(spec, AdjustedTarget):
        return replace(spec, metadata={**spec.metadata, **_record(record)})
    position = next(
        (index for index, item in enumerate(spec.adjustments) if item.kind == CONTROL),
        None,
    )
    if position is None:
        raise ValueError(
            f"{spec.name} has no control to leave its value at {to_period!r}."
        )
    control = spec.adjustments[position]
    if correct and control.to_period is None:
        raise ValueError(
            f"{spec.name}'s control {control.rule!r} has no period to correct."
        )
    if not correct and control.to_period is not None:
        raise ValueError(
            f"{spec.name}'s control {control.rule!r} already left its value at "
            f"{control.to_period!r}; a row takes one control."
        )
    adjustments = list(spec.adjustments)
    adjustments[position] = replace(control, to_period=str(to_period))
    return replace(
        spec,
        metadata={**spec.metadata, **_record(record)},
        adjustments=tuple(adjustments),
    )


def saved(spec: TargetSpec) -> TargetSpec:
    """The plain target that a registry saves: the typed record dropped."""

    if type(spec) is TargetSpec:
        return spec
    return TargetSpec(**_spec_fields(spec))

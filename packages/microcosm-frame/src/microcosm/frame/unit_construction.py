"""Declared unit partitions built from concept relationship pointers.

``MultiUnitRule`` dispatches each declaration to its registered membership
constructor. NZ benefit units and tax assessment units share partition
validation, household nesting, stable physical ids, lineage and inherited
household weights. Tax units consume an explicit eligibility column; they
never infer legal status or place children with their parents for tax relief.

A transported concept frame (:mod:`microcosm.frame.concepts`) has persons and
households only. A target country's rules assess many programs on a smaller
unit: a New Zealand benefit is assessed on a person, their partner and their
dependent children. This module builds that unit from the concept pointers
alone (``partner_person_id``, ``parent_1_person_id``, ``parent_2_person_id``
and the household's ``reference_person_id``), so no donor-country roster
column reaches the target engine. :mod:`microcosm.frame.units` is the
precedent for building unit structure in this package; it builds the US
units from raw CPS roster columns instead.

The rule
--------
Who counts as a dependent child is law, so it is a declared
:class:`BenefitUnitRule`, never a constant here. Its values come from the
country's RuleSpec where the RuleSpec encodes them and otherwise from the
country's spec data, with their citations. Given the rule:

1. A person is a *candidate child* when their age is at most the rule's
   ``max_age``, they have no co-resident partner, and they do not meet the
   declared parent-independence or financial-independence test. The parent
   test can declare a minimum age: younger parents remain candidates and
   their children follow them into their caregiver's unit.
2. A candidate child with a co-resident parent is a *dependent child* of
   that parent's unit. A candidate child with none who is not the household's
   reference person is placed by the rule's ``unparented_child`` policy: in
   the unit that contains the household's reference person (the caregiver
   the pointers can name), in a unit of their own, or refused. A reference
   person is never their own caregiver. Earlier declarations let a candidate
   reference person without a parent head a unit; a strict reference rule
   keeps them dependent and refuses placement with any dependent reference.
3. Every person who is not a dependent child heads a unit with their
   co-resident partner, if any. These are the units' adults: every unit has
   one or two.

A child whose two co-resident parents are in different units (two parents who
are not partners of each other) is ambiguous; the rule's ``split_parents``
policy refuses the frame or places the child with ``parent_1_person_id``.
Pointers that leave the household, dangle, or break any other concept-frame
contract are refused before any unit is built
(:func:`~microcosm.frame.concepts.validate_concept_tables`), so units always
nest in households.

Identity
--------
A unit's id is its head's ``person_id``: unique, deterministic, and
independent of row order, so rebuilding from the same records reproduces the
same ids. A unit's head is one of its adults: the household's reference person
when they are one of them, otherwise the older adult of a couple, ties broken
by the smaller ``person_id`` (a reference person who is a dependent child is
never a head).
The unit table is sorted by id, as a :class:`~microcosm.frame.bundle.Frame`
group table must be, and carries the head (``<entity>_head_person_id``) and
the household the unit nests in (``<entity>_household_id``); consumers read
those columns rather than rely on the id's value. Units carry no weight of
their own: a unit takes its household's weight through its members
(:meth:`~microcosm.frame.bundle.Frame.resolve_weights`).

The unit table and the membership hold ids as ``int64``. The concept-frame
contract accepts ids of any integer dtype, unsigned ones included; every id
and pointer this module reads is carried over exactly, and an unsigned id
above ``2**63 - 1``, which ``int64`` cannot hold, is refused before any
conversion rather than wrapped to a negative id.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from numbers import Integral
from types import MappingProxyType

import numpy as np
import pandas as pd

from microcosm.frame.concept_mapping import GroupMembership, UnitRole
from microcosm.frame.concepts import (
    _INT64_MAX,
    HOUSEHOLD_ID_COLUMN,
    PERSON_HOUSEHOLD_ID_COLUMN,
    PERSON_ID_COLUMN,
    SOURCE_HOUSEHOLD_ID_COLUMN,
    _exceeds_int64,
    _parsing,
    _record_fields,
    validate_concept_tables,
)

__all__ = [
    "prepare_census_family_counts",
    "prepare_roster_counts",
    "BENEFIT_UNIT_RULE_FORMAT",
    "MULTI_UNIT_RULE_FORMAT",
    "TAX_UNIT_RULE_FORMAT",
    "MultiUnitRule",
    "TaxUnitRule",
    "UnitDeclaration",
    "build_declared_units",
    "declared_unit_attributes",
    "reciprocal_partner_rows",
    "BenefitUnitRule",
    "DependentChildRule",
    "FinancialIndependenceTest",
    "SplitParentsPolicy",
    "UnparentedChildPlacement",
    "benefit_unit_attributes",
    "benefit_unit_diagnostics",
    "benefit_unit_membership",
    "benefit_unit_roles",
    "build_benefit_units",
    "units_per_household",
]

#: The serialized rule format :meth:`BenefitUnitRule.to_dict` writes.
BENEFIT_UNIT_RULE_FORMAT = "microcosm.benefit_unit_rule.v1"
MULTI_UNIT_RULE_FORMAT = "microcosm.multi_unit_rule.v1"
TAX_UNIT_RULE_FORMAT = "microcosm.tax_unit_rule.v1"

_PERSON_ID = PERSON_ID_COLUMN
_PERSON_HOUSEHOLD_ID = PERSON_HOUSEHOLD_ID_COLUMN
_HOUSEHOLD_ID = HOUSEHOLD_ID_COLUMN
_ENTITY_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_POINTERS = ("partner_person_id", "parent_1_person_id", "parent_2_person_id")
#: Every id and pointer column unit construction reads, by concept table.
_ID_COLUMNS = {
    "person": (_PERSON_ID, _PERSON_HOUSEHOLD_ID, *_POINTERS),
    "household": (_HOUSEHOLD_ID, "reference_person_id"),
}


class UnparentedChildPlacement(StrEnum):
    """Where a candidate child with no co-resident parent goes.

    A reference person is never their own caregiver. Under earlier rules a
    candidate child who is the household's reference person heads their own
    unit whatever the placement; a strict reference rule
    (``refuse_dependent_reference_person``) keeps them dependent and refuses
    a parentless child whose reference person is a dependent child.
    """

    #: Into the unit that contains the household's reference person.
    REFERENCE_PERSON_UNIT = "reference_person_unit"
    #: Into a unit of their own: they are not a dependent child.
    OWN_UNIT = "own_unit"
    #: Nowhere: the frame is refused.
    REFUSE = "refuse"


class SplitParentsPolicy(StrEnum):
    """What happens to a child whose two co-resident parents are not partners."""

    #: The frame is refused: the child's unit is ambiguous.
    REFUSE = "refuse"
    #: The child joins the unit of ``parent_1_person_id``.
    FIRST_PARENT_UNIT = "first_parent_unit"


@dataclass(frozen=True, kw_only=True)
class FinancialIndependenceTest:
    """When a candidate child counts as financially independent.

    A person at least :attr:`min_age` old who usually works at least
    :attr:`min_usual_weekly_hours` a week is not a dependent child. Only the
    employment arm of a statutory test can be read from concepts; receipt of
    a benefit or allowance is model state that depends on the units, so it
    cannot decide them.
    """

    min_age: int
    min_usual_weekly_hours: float

    def __post_init__(self) -> None:
        if isinstance(self.min_age, bool) or not isinstance(self.min_age, int):
            raise ValueError("A financial-independence age must be an integer.")
        hours = self.min_usual_weekly_hours
        if isinstance(hours, bool) or not isinstance(hours, int | float):
            raise ValueError("Financial-independence hours must be a number.")
        hours = float(hours)
        if not math.isfinite(hours) or not 0.0 < hours <= 168.0:
            raise ValueError(
                f"Financial-independence hours must lie on (0, 168], got {hours}."
            )
        if self.min_age < 0:
            raise ValueError("A financial-independence age cannot be negative.")
        object.__setattr__(self, "min_usual_weekly_hours", hours)


@dataclass(frozen=True, kw_only=True)
class DependentChildRule:
    """Who can be a dependent child.

    Attributes:
        max_age: The oldest age, in completed years, a dependent child can be.
        financial_independence: The test that takes a candidate out of
            dependency, or ``None`` when the rule declares none.
        parent_independence_min_age: Parents at or above this age anchor
            units; younger parents can remain dependent. ``None`` makes
            every parent independent, preserving earlier declarations.
    """

    max_age: int
    financial_independence: FinancialIndependenceTest | None
    parent_independence_min_age: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.max_age, bool) or not isinstance(self.max_age, int):
            raise ValueError("A dependent child's maximum age must be an integer.")
        if not 0 <= self.max_age <= 130:
            raise ValueError(f"max_age must lie on [0, 130], got {self.max_age}.")
        test = self.financial_independence
        if test is not None and not isinstance(test, FinancialIndependenceTest):
            raise ValueError("A financial-independence test must be declared as one.")
        if test is not None and test.min_age > self.max_age:
            raise ValueError(
                "A financial-independence age above max_age can never apply."
            )
        minimum = self.parent_independence_min_age
        if minimum is not None and (
            isinstance(minimum, bool)
            or not isinstance(minimum, int)
            or not 0 <= minimum <= self.max_age
        ):
            raise ValueError("A parent-independence age must lie on [0, max_age].")


class _UnitColumns:
    """Shared physical columns for every declared partition."""

    entity: str

    @property
    def id_column(self) -> str:
        """The unit table's id column."""
        return f"{self.entity}_id"

    @property
    def household_column(self) -> str:
        """The unit table's column naming the household the unit nests in."""
        return f"{self.entity}_household_id"

    @property
    def source_household_column(self) -> str:
        """Original donor lineage, distinct from every other entity column."""
        return f"{self.entity}_{SOURCE_HOUSEHOLD_ID_COLUMN}"

    @property
    def head_column(self) -> str:
        """The unit table's column naming the unit's head."""
        return f"{self.entity}_head_person_id"

    @property
    def membership_column(self) -> str:
        """The person table's column naming each person's unit."""
        return f"person_{self.entity}_id"


@dataclass(frozen=True, kw_only=True)
class BenefitUnitRule(_UnitColumns):
    """How a country groups persons into benefit units.

    Attributes:
        entity: The frame group entity the units become (``family``). Its
            table carries ``<entity>_id``, ``<entity>_household_id`` and
            ``<entity>_head_person_id``; persons carry
            ``person_<entity>_id``.
        dependent_child: Who can be a dependent child.
        unparented_child: Where a candidate child with no co-resident parent
            goes.
        split_parents: What happens to a child whose co-resident parents are
            in different units.
        refuse_dependent_reference_person: Refuse parentless child placement
            with a reference person who is dependent, including themselves.
        provenance: Where each value comes from (statute, RuleSpec rule or
            spec data, with citations). Carried verbatim for review; it does
            not change any unit.
    """

    entity: str
    dependent_child: DependentChildRule
    unparented_child: UnparentedChildPlacement
    split_parents: SplitParentsPolicy
    provenance: Mapping[str, str]
    refuse_dependent_reference_person: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.entity, str) or not _ENTITY_NAME.match(self.entity):
            raise ValueError(f"A unit entity must be snake_case, got {self.entity!r}.")
        if self.entity in ("person", "household"):
            raise ValueError(f"Units cannot be named {self.entity!r}.")
        if not isinstance(self.dependent_child, DependentChildRule):
            raise ValueError("A unit rule needs a DependentChildRule.")
        object.__setattr__(
            self, "unparented_child", UnparentedChildPlacement(self.unparented_child)
        )
        object.__setattr__(
            self, "split_parents", SplitParentsPolicy(self.split_parents)
        )
        if not isinstance(self.provenance, Mapping) or not all(
            isinstance(key, str) and isinstance(text, str) and key and text
            for key, text in self.provenance.items()
        ):
            raise ValueError("A unit rule's provenance maps text to non-empty text.")
        object.__setattr__(self, "provenance", dict(self.provenance))
        if not isinstance(self.refuse_dependent_reference_person, bool):
            raise ValueError("Dependent-reference refusal must be a boolean.")

    def __hash__(self) -> int:
        return hash(
            (
                self.entity,
                self.dependent_child,
                self.unparented_child,
                self.split_parents,
                self.refuse_dependent_reference_person,
                tuple(sorted(self.provenance.items())),
            )
        )

    def to_dict(self) -> dict[str, object]:
        """A JSON-ready form that :meth:`from_dict` reads back unchanged."""
        test = self.dependent_child.financial_independence
        return {
            "format": BENEFIT_UNIT_RULE_FORMAT,
            "entity": self.entity,
            "dependent_child": {
                "max_age": self.dependent_child.max_age,
                "parent_independence_min_age": self.dependent_child.parent_independence_min_age,
                "financial_independence": None
                if test is None
                else {
                    "min_age": test.min_age,
                    "min_usual_weekly_hours": test.min_usual_weekly_hours,
                },
            },
            "unparented_child": self.unparented_child.value,
            "split_parents": self.split_parents.value,
            "refuse_dependent_reference_person": self.refuse_dependent_reference_person,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> BenefitUnitRule:
        """The rule ``data`` describes (see :meth:`to_dict`).

        Raises:
            ValueError: If the format is not :data:`BENEFIT_UNIT_RULE_FORMAT`,
                or a field is missing, unexpected or malformed.
        """
        with _parsing("benefit unit rule"):
            fields = _record_fields(
                data,
                "benefit unit rule",
                required=(
                    "format",
                    "entity",
                    "dependent_child",
                    "unparented_child",
                    "split_parents",
                    "provenance",
                ),
                optional=("refuse_dependent_reference_person",),
            )
            if fields.pop("format") != BENEFIT_UNIT_RULE_FORMAT:
                raise ValueError(
                    f"A benefit unit rule must declare format "
                    f"{BENEFIT_UNIT_RULE_FORMAT!r}."
                )
            child = _record_fields(
                fields["dependent_child"],
                "dependent child rule",
                required=("max_age", "financial_independence"),
                optional=("parent_independence_min_age",),
            )
            raw_test = child["financial_independence"]
            test = None
            if raw_test is not None:
                test_fields = _record_fields(
                    raw_test,
                    "financial independence test",
                    required=("min_age", "min_usual_weekly_hours"),
                )
                test = FinancialIndependenceTest(**test_fields)
            fields["dependent_child"] = DependentChildRule(
                max_age=child["max_age"],
                financial_independence=test,
                parent_independence_min_age=child.get("parent_independence_min_age"),
            )
            for name in ("entity", "unparented_child", "split_parents"):
                if not isinstance(fields[name], str):
                    raise ValueError(f"A benefit unit rule's {name!r} must be text.")
            if not isinstance(fields["provenance"], Mapping):
                raise ValueError(
                    "A benefit unit rule's 'provenance' must be an object."
                )
            return cls(**fields)

    @classmethod
    def from_spec(cls, data: Mapping[str, object]) -> BenefitUnitRule:
        """Read a serialized rule or a country spec's cited unit declaration.

        The country declaration uses an exclusive age limit and retains its
        citations and disclosures alongside the executable policy fields.
        """
        with _parsing("benefit unit spec"):
            if not isinstance(data, Mapping):
                raise ValueError("A benefit unit spec must be an object.")
            if "format" in data:
                return cls.from_dict(data)
            child = data["dependent_child"]
            limit = child["age_limit_years"]
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise ValueError("A dependent-child age limit must be an integer.")
            if child["age_limit_inclusive"] is not False:
                raise ValueError("A country spec must declare an exclusive age limit.")
            if child["partnered_person_is_dependent_child"] is not False:
                raise ValueError("Unit construction requires partners to be adults.")
            raw_test = child.get("financial_independence")
            test = None
            if raw_test is not None:
                if raw_test["hours_concept"] != "fact:person.usual_weekly_hours":
                    raise ValueError(
                        "Unsupported financial-independence hours concept."
                    )
                test = FinancialIndependenceTest(
                    min_age=raw_test["min_age"],
                    min_usual_weekly_hours=raw_test["min_usual_weekly_hours"],
                )
            placement = data["child_without_coresident_parent"]
            central = placement["central"]
            if central == "household_reference_person_unit":
                central = UnparentedChildPlacement.REFERENCE_PERSON_UNIT
            return cls(
                entity=data["entity"],
                dependent_child=DependentChildRule(
                    max_age=limit - 1,
                    financial_independence=test,
                    parent_independence_min_age=child["parent_independence_min_age"],
                ),
                unparented_child=central,
                split_parents=data["split_parents"],
                refuse_dependent_reference_person=placement[
                    "refuse_dependent_reference_person"
                ],
                provenance={
                    "spec": json.dumps(dict(data), sort_keys=True, ensure_ascii=False)
                },
            )


def build_benefit_units(
    person: pd.DataFrame,
    household: pd.DataFrame,
    rule: BenefitUnitRule,
) -> tuple[pd.DataFrame, pd.Series]:
    """Group a concept frame's persons into benefit units.

    Args:
        person: The concept frame's person table. It needs ``person_id``,
            ``person_household_id``, ``age`` and the three person pointers,
            plus ``usual_weekly_hours`` when the rule declares a
            financial-independence test.
        household: The concept frame's household table, with
            ``household_id`` and ``reference_person_id``.
        rule: The country's benefit-unit rule.

    Returns:
        The unit table, one row per unit sorted by id, with ``<entity>_id``,
        ``<entity>_household_id`` and ``<entity>_head_person_id`` (all
        ``int64``); and each person's unit id (``int64``), aligned to
        ``person``'s rows and index and named ``person_<entity>_id``.
        When the household table carries original source lineage, the unit
        table also carries ``<entity>_source_household_id`` unchanged.

    Raises:
        ValueError: If a needed column is missing, the frame breaks a
            concept-frame contract (pointers that dangle or leave the
            household, asymmetric partners, parent cycles, a reference person
            outside their household, bad ages or hours), an id or pointer
            is an unsigned integer above ``2**63 - 1`` (the unit tables hold
            ``int64`` ids), or the rule refuses a child's placement.
    """

    rows = _Pointers.read(person, household, rule)
    dependent = _dependents(rows, rule)
    head = _heads(rows, dependent, rule)
    return _build_partition(person, household, rule, rows, head)


@dataclass(frozen=True, kw_only=True)
class TaxUnitRule(_UnitColumns):
    """Assessment membership from an explicitly supplied eligibility result.

    Eligibility is a non-null boolean person column. Two reciprocal partners
    form a pair only when both are eligible. Every other person, children
    included, gets an individual assessment unit; dependant relief is a
    separate association. A is the smaller person id (the ``head`` role),
    B is their ``partner``. No income or implicit legal-status test is read.
    """

    entity: str
    pairing_eligibility_column: str
    provenance: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.entity, str) or not _ENTITY_NAME.fullmatch(self.entity):
            raise ValueError("A tax-unit entity must be snake_case.")
        if self.entity in ("person", "household"):
            raise ValueError(f"Units cannot be named {self.entity!r}.")
        column = self.pairing_eligibility_column
        if not isinstance(column, str) or not _ENTITY_NAME.fullmatch(column):
            raise ValueError(
                "A tax-unit pairing eligibility column must be snake_case."
            )
        if not isinstance(self.provenance, Mapping) or not all(
            isinstance(key, str) and isinstance(value, str) and key and value
            for key, value in self.provenance.items()
        ):
            raise ValueError(
                "A tax-unit rule's provenance maps text to non-empty text."
            )
        object.__setattr__(self, "provenance", MappingProxyType(dict(self.provenance)))

    def to_dict(self) -> dict[str, object]:
        return {
            "format": TAX_UNIT_RULE_FORMAT,
            "entity": self.entity,
            "pairing_eligibility_column": self.pairing_eligibility_column,
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> TaxUnitRule:
        with _parsing("tax unit rule"):
            fields = _record_fields(
                data,
                "tax unit rule",
                required=(
                    "format",
                    "entity",
                    "pairing_eligibility_column",
                    "provenance",
                ),
            )
            if fields.pop("format") != TAX_UNIT_RULE_FORMAT:
                raise ValueError(
                    f"A tax unit rule must declare format {TAX_UNIT_RULE_FORMAT!r}."
                )
            return cls(**fields)


@dataclass(frozen=True, kw_only=True)
class UnitDeclaration:
    """A registered membership kind and its cited construction rule."""

    kind: str
    rule: BenefitUnitRule | TaxUnitRule

    def __post_init__(self) -> None:
        registration = (
            _UNIT_KINDS.get(self.kind) if isinstance(self.kind, str) else None
        )
        if registration is None:
            raise ValueError(f"Unknown unit kind {self.kind!r}.")
        if not isinstance(self.rule, registration[0]):
            raise ValueError(
                f"Unit kind {self.kind!r} requires {registration[0].__name__}."
            )

    @property
    def entity(self) -> str:
        return self.rule.entity

    def to_dict(self) -> dict[str, object]:
        return {"kind": self.kind, "rule": self.rule.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> UnitDeclaration:
        fields = _record_fields(data, "unit declaration", required=("kind", "rule"))
        kind = fields["kind"]
        registration = _UNIT_KINDS.get(kind) if isinstance(kind, str) else None
        if registration is None:
            raise ValueError(f"Unknown unit kind {kind!r}.")
        return cls(kind=kind, rule=registration[0].from_dict(fields["rule"]))


@dataclass(frozen=True, kw_only=True)
class MultiUnitRule:
    """Versioned ordered declarations shared by CREATE, CLI and registry."""

    units: tuple[UnitDeclaration, ...]

    def __post_init__(self) -> None:
        if isinstance(self.units, str | bytes) or not isinstance(self.units, Sequence):
            raise ValueError("Declared units must be a non-empty list.")
        units = tuple(self.units)
        if not units or not all(isinstance(item, UnitDeclaration) for item in units):
            raise ValueError(
                "Declared units must be a non-empty list of UnitDeclaration values."
            )
        entities = [item.entity for item in units]
        if len(entities) != len(set(entities)):
            raise ValueError("Declared units repeat an entity.")
        object.__setattr__(self, "units", units)

    @classmethod
    def from_benefit_unit(cls, rule: BenefitUnitRule) -> MultiUnitRule:
        return cls(units=(UnitDeclaration(kind="benefit_unit", rule=rule),))

    def to_dict(self) -> dict[str, object]:
        return {
            "format": MULTI_UNIT_RULE_FORMAT,
            "units": [item.to_dict() for item in self.units],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> MultiUnitRule:
        with _parsing("multi unit rule"):
            fields = _record_fields(
                data, "multi unit rule", required=("format", "units")
            )
            if fields["format"] != MULTI_UNIT_RULE_FORMAT:
                raise ValueError(
                    f"Declared units must declare format {MULTI_UNIT_RULE_FORMAT!r}."
                )
            units = fields["units"]
            if not isinstance(units, list):
                raise ValueError("Declared units must be a list.")
            return cls(units=tuple(UnitDeclaration.from_dict(item) for item in units))

    @classmethod
    def from_spec(cls, data: Mapping[str, object]) -> MultiUnitRule:
        """Read the versioned country unit-declaration resource."""
        return cls.from_dict(data)

    def entity_schema(self):
        """The physical partition schema and shared household nesting."""
        from microcosm.frame.schema import EntitySchema

        entities = tuple(item.entity for item in self.units)
        return (
            EntitySchema(group_entities=("household", *entities)),
            MappingProxyType(dict.fromkeys(entities, "household")),
        )


def _benefit_unit_heads(
    rows: _Pointers, person: pd.DataFrame, rule: BenefitUnitRule
) -> np.ndarray:
    return _heads(rows, _dependents(rows, rule), rule)


def _tax_unit_heads(
    rows: _Pointers, person: pd.DataFrame, rule: TaxUnitRule
) -> np.ndarray:
    column = rule.pairing_eligibility_column
    if column not in person:
        raise ValueError(f"Building tax units needs eligibility column {column!r}.")
    eligibility = person[column]
    if not pd.api.types.is_bool_dtype(eligibility.dtype) or eligibility.isna().any():
        raise ValueError("Tax-unit pairing eligibility must hold non-null booleans.")
    eligible = eligibility.to_numpy(dtype=bool)
    own = np.arange(len(rows.ids))
    other = np.maximum(rows.partner, 0)
    paired = (rows.partner >= 0) & eligible & eligible[other]
    return np.where(paired & (rows.ids[other] < rows.ids), other, own)


# Registration owns parsing and membership dispatch. All physical construction,
# validation, roles, lineage and weight semantics are shared below.
_UNIT_KINDS: Mapping[str, tuple[type, Callable]] = MappingProxyType(
    {
        "benefit_unit": (BenefitUnitRule, _benefit_unit_heads),
        "tax_unit": (TaxUnitRule, _tax_unit_heads),
    }
)


def build_declared_units(
    person: pd.DataFrame,
    household: pd.DataFrame,
    declaration: MultiUnitRule,
) -> dict[str, GroupMembership]:
    """Construct each declared partition without adding unit weight columns."""
    if not isinstance(declaration, MultiUnitRule):
        raise TypeError("build_declared_units requires a MultiUnitRule.")
    result = {}
    for item in declaration.units:
        rows = _Pointers.read(person, household, item.rule)
        head = _UNIT_KINDS[item.kind][1](rows, person, item.rule)
        units, membership = _build_partition(person, household, item.rule, rows, head)
        result[item.entity] = benefit_unit_membership(
            person, units, membership, item.rule
        )
    return result


def declared_unit_attributes(
    person: pd.DataFrame,
    units: pd.DataFrame,
    membership: pd.Series,
    declaration: UnitDeclaration,
) -> pd.DataFrame:
    """Composition attributes from the shared head/partner/child role contract."""
    return benefit_unit_attributes(person, units, membership, declaration.rule)


def _build_partition(
    person: pd.DataFrame,
    household: pd.DataFrame,
    rule: BenefitUnitRule | TaxUnitRule,
    rows: _Pointers,
    head: np.ndarray,
) -> tuple[pd.DataFrame, pd.Series]:
    """Materialize and validate the one physical partition contract."""
    if (
        head.shape != (len(person),)
        or head.dtype.kind not in "iu"
        or ((head < 0).any() or (head >= len(person)).any())
    ):
        raise ValueError(
            "A declared partition must assign exactly one head to every person."
        )
    if not np.array_equal(rows.household_ids[head], rows.household_ids):
        raise ValueError("A declared unit must nest inside one household.")
    head_rows = np.unique(head)
    if not np.array_equal(head[head_rows], head_rows):
        raise ValueError("A declared unit head must belong to its own unit.")
    head_rows = head_rows[np.argsort(rows.ids[head_rows], kind="stable")]
    units = pd.DataFrame(
        {
            rule.id_column: rows.ids[head_rows],
            rule.household_column: rows.household_ids[head_rows],
            rule.head_column: rows.ids[head_rows],
        }
    )
    if SOURCE_HOUSEHOLD_ID_COLUMN in household:
        lineage = household.set_index(_HOUSEHOLD_ID)[SOURCE_HOUSEHOLD_ID_COLUMN]
        units[rule.source_household_column] = units[rule.household_column].map(lineage)
    membership = pd.Series(
        rows.ids[head], index=person.index, name=rule.membership_column, dtype=np.int64
    )
    return units, membership


def reciprocal_partner_rows(
    person: pd.DataFrame, household: pd.DataFrame
) -> np.ndarray:
    """Resolve reciprocal co-resident partner pointers, refusing invalid ones.

    Row positions use -1 for absence, leaving every integer person id valid.
    Both NZ and tax-unit construction use this one pointer implementation.
    """
    columns = [_PERSON_ID, _PERSON_HOUSEHOLD_ID, "partner_person_id"]
    missing = [name for name in columns if name not in person]
    if missing:
        raise ValueError(f"Partner pointers need columns {missing}.")
    subset = {
        "person": person.loc[:, columns],
        "household": household.loc[:, [_HOUSEHOLD_ID, "reference_person_id"]],
    }
    violations = validate_concept_tables(subset)
    if violations:
        detail = "; ".join(
            f"{item.column} {item.code}: {item.message}" for item in violations
        )
        raise ValueError(f"Partner pointers refuse an invalid concept frame: {detail}")
    ids = _int64_ids(person[_PERSON_ID], f"person.{_PERSON_ID}")
    pointers = person["partner_person_id"]
    present = pointers.notna().to_numpy()
    rows = np.full(len(person), -1, dtype=np.int64)
    rows[present] = pd.Index(ids).get_indexer(
        _int64_ids(pointers[present], "person.partner_person_id")
    )
    return rows


def benefit_unit_roles(
    person: pd.DataFrame,
    family: pd.DataFrame,
    membership: pd.Series,
    rule: BenefitUnitRule,
) -> pd.Series:
    """Each person's role in their unit, read back from the built units.

    A unit is its head, the head's co-resident partner when the partner shares
    the unit, and dependent children; so the roles follow from the unit table
    and the partner pointers without re-running the rule.

    Returns:
        A string series aligned to ``person``, with values from
        :class:`~microcosm.frame.concept_mapping.UnitRole`.
    """

    ids = _int64_ids(person[_PERSON_ID], f"person.{_PERSON_ID}")
    units = _unit_rows(family, membership, rule)
    head_of = _int64_ids(family[rule.head_column], rule.head_column)[units]
    is_head = ids == head_of
    # Partner presence is a mask, not a sentinel id: any integer, -1
    # included, can be a person id.
    present = person["partner_person_id"].notna().to_numpy()
    partner = np.zeros(len(ids), dtype=np.int64)
    partner[present] = _int64_ids(
        person["partner_person_id"][present], "person.partner_person_id"
    )
    head_row = pd.Index(ids).get_indexer(head_of)
    found = head_row >= 0
    head_row = np.where(found, head_row, 0)
    is_partner = ~is_head & found & present[head_row] & (partner[head_row] == ids)
    roles = np.where(
        is_head,
        UnitRole.HEAD.value,
        np.where(
            is_partner,
            UnitRole.PARTNER.value,
            UnitRole.DEPENDENT_CHILD.value,
        ),
    )
    return pd.Series(
        roles, index=person.index, name=f"{rule.entity}_role", dtype=object
    )


def benefit_unit_membership(
    person: pd.DataFrame,
    family: pd.DataFrame,
    membership: pd.Series,
    rule: BenefitUnitRule,
) -> GroupMembership:
    """The built units as :meth:`ConceptMapping.encode_groups` reads them."""

    return GroupMembership(
        entity=rule.entity,
        units=family,
        person_unit=membership,
        person_role=benefit_unit_roles(person, family, membership, rule),
    )


def benefit_unit_attributes(
    person: pd.DataFrame,
    family: pd.DataFrame,
    membership: pd.Series,
    rule: BenefitUnitRule,
) -> pd.DataFrame:
    """Composition attributes of each built unit.

    Returns:
        A table aligned to ``family``'s rows with ``<entity>_id`` and:

        - ``n_members``, ``n_adults`` and ``n_dependent_children`` (``int64``);
          the adults are the head and a partner who shares the unit;
        - ``is_couple``: the unit has two adults;
        - ``is_sole_parent``: one adult and at least one dependent child;
        - ``family_type``: ``single``, ``couple``, ``sole_parent`` or
          ``couple_with_children``;
        - ``youngest_dependent_child_age``: nullable ``Int64``, null when the
          unit has no dependent child.
    """

    roles = benefit_unit_roles(person, family, membership, rule).to_numpy()
    unit_rows = _unit_rows(family, membership, rule)
    n_units = len(family)
    is_adult = roles != UnitRole.DEPENDENT_CHILD.value
    n_members = np.bincount(unit_rows, minlength=n_units).astype(np.int64)
    n_adults = np.bincount(unit_rows[is_adult], minlength=n_units).astype(np.int64)
    n_children = n_members - n_adults
    youngest = np.full(n_units, np.inf)
    child_rows = np.flatnonzero(~is_adult)
    if len(child_rows):
        ages = person["age"].to_numpy(dtype=np.float64)
        np.minimum.at(youngest, unit_rows[child_rows], ages[child_rows])
    youngest_age = pd.array(
        [None if math.isinf(value) else int(value) for value in youngest],
        dtype="Int64",
    )
    is_couple = n_adults == 2
    with_children = n_children > 0
    family_type = np.where(
        is_couple,
        np.where(with_children, "couple_with_children", "couple"),
        np.where(with_children, "sole_parent", "single"),
    )
    return pd.DataFrame(
        {
            rule.id_column: _int64_ids(family[rule.id_column], rule.id_column),
            "n_members": n_members,
            "n_adults": n_adults,
            "n_dependent_children": n_children,
            "is_couple": is_couple,
            "is_sole_parent": ~is_couple & with_children,
            "family_type": family_type.astype(object),
            "youngest_dependent_child_age": youngest_age,
        }
    )


def benefit_unit_diagnostics(
    person: pd.DataFrame,
    household: pd.DataFrame,
    family: pd.DataFrame,
    membership: pd.Series,
    rule: BenefitUnitRule,
) -> dict[str, int]:
    """Unweighted counts of the unit rule's observed placement branches.

    Employment counts persons excluded by the hours limb who otherwise
    qualify as candidate children. Parent counts partition parents under the
    child age limit three ways: not dependent at or above the declared
    parent-independence age, not dependent below it (for example a partner or
    a parentless reference person), and dependent; with no declared age, every
    parent who is not dependent is in the first. Co-parent counts distinct
    households; reference placements count dependent children. Reference heads
    count parentless candidate children who head their own unit only because
    they are their household's reference person. Own-unit placement makes
    every parentless candidate a head, so it counts none; under the other
    placements, the strict reference flag refuses those frames before any
    count.
    """
    rows = _Pointers.read(person, household, rule)
    dependent = (
        benefit_unit_roles(person, family, membership, rule).to_numpy()
        == UnitRole.DEPENDENT_CHILD.value
    )
    minimum = rule.dependent_child.parent_independence_min_age
    young_parent = _parents(rows) & (rows.age <= rule.dependent_child.max_age)
    independent_parent = young_parent & ~dependent
    if minimum is not None:
        independent_parent &= rows.age >= minimum
    both = dependent & (rows.parent_1 >= 0) & (rows.parent_2 >= 0)
    first, second = rows.parent_1[both], rows.parent_2[both]
    nonpartners = rows.partner[first] != second
    is_reference = rows.reference == np.arange(len(rows.ids))
    reference_head = (
        _candidate_children(rows, rule)
        & ~_hours_independent(rows, rule)
        & (rows.parent_1 < 0)
        & is_reference
        & ~dependent
        & (rule.unparented_child is not UnparentedChildPlacement.OWN_UNIT)
    )
    return {
        "hours_independent_children": int(
            (_candidate_children(rows, rule) & _hours_independent(rows, rule)).sum()
        ),
        "independent_teen_parents": int(independent_parent.sum()),
        "younger_independent_teen_parents": int(
            (young_parent & ~dependent & ~independent_parent).sum()
        ),
        "dependent_teen_parents": int((young_parent & dependent).sum()),
        "non_partnered_coparent_households": int(
            len(np.unique(rows.household_ids[both][nonpartners]))
        ),
        "children_with_reference_person": int((dependent & (rows.parent_1 < 0)).sum()),
        "parentless_reference_person_heads": int(reference_head.sum()),
    }


def units_per_household(
    household: pd.DataFrame, family: pd.DataFrame, rule: BenefitUnitRule
) -> pd.Series:
    """How many units each household holds, aligned to ``household``'s rows.

    Raises:
        ValueError: If the household ids or the units' household column hold
            anything but non-null integer ids, or an unsigned id above
            ``2**63 - 1``: both are matched as int64.
    """

    # Both sides as int64: reindexing by ids pandas would cast down to a
    # narrower unsigned unit column (household 261 onto 5 for uint8).
    counts = pd.Series(
        _int64_ids(family[rule.household_column], rule.household_column)
    ).value_counts()
    households = _int64_ids(household[_HOUSEHOLD_ID], f"household.{_HOUSEHOLD_ID}")
    return pd.Series(
        counts.reindex(households, fill_value=0).to_numpy().astype(np.int64),
        index=household.index,
        name=f"n_{rule.entity}_units",
    )


# --- Construction helpers --------------------------------------------------


@dataclass(frozen=True, eq=False)
class _Pointers:
    """Pointer targets resolved to row positions (-1 when absent)."""

    ids: np.ndarray
    household_ids: np.ndarray
    age: np.ndarray
    hours: np.ndarray | None
    partner: np.ndarray
    parent_1: np.ndarray
    parent_2: np.ndarray
    reference: np.ndarray

    @classmethod
    def read(
        cls,
        person: pd.DataFrame,
        household: pd.DataFrame,
        rule: BenefitUnitRule | TaxUnitRule,
    ) -> _Pointers:
        benefit = isinstance(rule, BenefitUnitRule)
        test = rule.dependent_child.financial_independence if benefit else None
        person_columns = [_PERSON_ID, _PERSON_HOUSEHOLD_ID, "partner_person_id"]
        person_columns += [
            name
            for name in ("age", "parent_1_person_id", "parent_2_person_id")
            if benefit or name in person
        ]
        if test is not None:
            person_columns.append("usual_weekly_hours")
        missing = [name for name in person_columns if name not in person.columns]
        missing += [
            f"household.{name}"
            for name in (_HOUSEHOLD_ID, "reference_person_id")
            if name not in household.columns
        ]
        if missing:
            raise ValueError(f"Building benefit units needs columns {missing}.")
        subset = {
            "person": person.loc[:, person_columns],
            "household": household.loc[:, [_HOUSEHOLD_ID, "reference_person_id"]],
        }
        # Validation matches pointers as int64 too, so an id int64 cannot
        # hold is refused before it, not only before this module's casts.
        wide = [
            f"{entity}.{column}"
            for entity, columns in _ID_COLUMNS.items()
            for column in columns
            if column in subset[entity] and _exceeds_int64(subset[entity][column])
        ]
        if wide:
            raise ValueError(
                f"Benefit units hold ids as int64, and {wide} hold unsigned ids "
                f"above {_INT64_MAX}, which int64 cannot represent."
            )
        violations = validate_concept_tables(subset)
        if violations:
            detail = "; ".join(
                f"{item.entity}.{item.column} {item.code}: {item.message}"
                + (f" ({item.rows} rows)" if item.rows else "")
                for item in violations
            )
            raise ValueError(f"Benefit units refuse an invalid concept frame: {detail}")
        ids = _int64_ids(person[_PERSON_ID], f"person.{_PERSON_ID}")
        index = pd.Index(ids)

        def rows(table: pd.DataFrame, entity: str, column: str) -> np.ndarray:
            if column not in table:
                return np.full(len(table), -1, dtype=np.int64)
            values = table[column]
            present = values.notna().to_numpy()
            found = np.full(len(values), -1, dtype=np.int64)
            if present.any():
                found[present] = index.get_indexer(
                    _int64_ids(values[present], f"{entity}.{column}")
                )
            return found

        household_ids = _int64_ids(
            person[_PERSON_HOUSEHOLD_ID], f"person.{_PERSON_HOUSEHOLD_ID}"
        )
        household_rows = pd.Index(
            _int64_ids(household[_HOUSEHOLD_ID], f"household.{_HOUSEHOLD_ID}")
        ).get_indexer(household_ids)
        reference_by_household = rows(household, "household", "reference_person_id")
        return cls(
            ids=ids,
            household_ids=household_ids,
            age=person["age"].to_numpy(dtype=np.float64)
            if "age" in person
            else np.zeros(len(person)),
            hours=None
            if test is None
            else person["usual_weekly_hours"].to_numpy(dtype=np.float64),
            partner=reciprocal_partner_rows(person, household),
            parent_1=rows(person, "person", "parent_1_person_id"),
            parent_2=rows(person, "person", "parent_2_person_id"),
            reference=reference_by_household[household_rows],
        )


def _parents(rows: _Pointers) -> np.ndarray:
    """Persons named as a parent by a co-resident person."""
    named = np.concatenate(
        [rows.parent_1[rows.parent_1 >= 0], rows.parent_2[rows.parent_2 >= 0]]
    )
    return np.bincount(named, minlength=len(rows.ids)) > 0


def _candidate_children(rows: _Pointers, rule: BenefitUnitRule) -> np.ndarray:
    """Age, partnership and parenthood limbs before the employment test."""
    child_rule = rule.dependent_child
    minimum = child_rule.parent_independence_min_age
    independent_parent = _parents(rows)
    if minimum is not None:
        independent_parent &= rows.age >= minimum
    return (rows.age <= child_rule.max_age) & (rows.partner < 0) & ~independent_parent


def _hours_independent(rows: _Pointers, rule: BenefitUnitRule) -> np.ndarray:
    test = rule.dependent_child.financial_independence
    if test is None:
        return np.zeros(len(rows.ids), dtype=bool)
    assert rows.hours is not None
    return (rows.age >= test.min_age) & (rows.hours >= test.min_usual_weekly_hours)


def _dependents(rows: _Pointers, rule: BenefitUnitRule) -> np.ndarray:
    """Which persons are dependent children under ``rule``."""

    n = len(rows.ids)
    candidate = _candidate_children(rows, rule)
    candidate &= ~_hours_independent(rows, rule)
    has_parent = rows.parent_1 >= 0
    is_reference = rows.reference == np.arange(n)
    # Earlier rules let a parentless reference candidate anchor a unit.
    # A strict reference rule keeps them dependent and refuses self-placement.
    unparented = (
        candidate
        & ~has_parent
        & (~is_reference | rule.refuse_dependent_reference_person)
    )
    placement = rule.unparented_child
    if placement is UnparentedChildPlacement.REFUSE and unparented.any():
        raise ValueError(
            f"The unit rule refuses {int(unparented.sum())} candidate "
            "child(ren) with no co-resident parent."
        )
    with_parent = candidate & has_parent
    if placement is UnparentedChildPlacement.REFERENCE_PERSON_UNIT:
        return with_parent | unparented
    return with_parent


def _heads(rows: _Pointers, dependent: np.ndarray, rule: BenefitUnitRule) -> np.ndarray:
    """Each person's unit head, as a person row."""

    n = len(rows.ids)
    own = np.arange(n)
    head = np.full(n, -1, dtype=np.int64)
    adult = ~dependent
    partner = rows.partner
    is_reference = rows.reference == own
    # A partnered person is never a candidate child, so both partners are
    # adults here; validation guarantees the pointers are symmetric.
    paired = adult & (partner >= 0)
    other = np.where(paired, partner, own)
    mine_first = (
        is_reference
        | (~is_reference[other] & (rows.age > rows.age[other]))
        | (
            ~is_reference[other]
            & (rows.age == rows.age[other])
            & (rows.ids <= rows.ids[other])
        )
    )
    head[adult] = np.where(mine_first, own, other)[adult]

    # A younger parent can be dependent: resolve caregiver chains until they
    # reach an adult's unit, so that parent's child joins the same unit.
    with_parent = dependent & (rows.parent_1 >= 0)
    unparented = dependent & ~with_parent
    if (
        rule.refuse_dependent_reference_person
        and dependent[rows.reference[unparented]].any()
    ):
        raise ValueError(
            "The unit rule refuses a parentless child whose reference person "
            "is a dependent child."
        )
    caregiver = np.where(with_parent, rows.parent_1, rows.reference)
    pending = dependent.copy()
    while pending.any():
        resolved = pending & (head[caregiver] >= 0)
        if not resolved.any():
            raise ValueError("Dependent caregiver pointers do not reach an adult.")
        head[resolved] = head[caregiver[resolved]]
        pending[resolved] = False

    first = head[rows.parent_1[with_parent]]
    second_rows = rows.parent_2[with_parent]
    second = np.where(second_rows >= 0, head[np.maximum(second_rows, 0)], first)
    split = second != first
    if split.any() and rule.split_parents is SplitParentsPolicy.REFUSE:
        raise ValueError(
            f"{int(split.sum())} dependent child(ren) have co-resident parents "
            "in different units; the unit rule refuses the ambiguity."
        )
    if (head < 0).any():  # pragma: no cover - construction guarantees it
        raise AssertionError("A person was left without a benefit unit.")
    return head


def _unit_rows(
    family: pd.DataFrame, membership: pd.Series, rule: BenefitUnitRule
) -> np.ndarray:
    unit_ids = _int64_ids(family[rule.id_column], rule.id_column)
    rows = pd.Index(unit_ids).get_indexer(
        _int64_ids(membership, rule.membership_column)
    )
    if (rows < 0).any():
        raise ValueError("A person's unit is missing from the unit table.")
    return rows


def _int64_ids(values: pd.Series, label: str) -> np.ndarray:
    """Integer ids as int64, exactly; an id int64 cannot hold is refused.

    NumPy and pandas cast an unsigned id above ``2**63 - 1`` to a negative
    one without complaint, so a bare cast could silently rename a person,
    unit or household.
    """

    if values.dtype.kind not in "iu":
        raise ValueError(f"{label} must hold integer ids, found dtype {values.dtype}.")
    if _exceeds_int64(values):
        raise ValueError(
            f"{label} holds ids above {_INT64_MAX}; unit tables hold ids as "
            "int64, which cannot represent them."
        )
    return values.to_numpy(dtype=np.int64)


def _roster_identity(value: object) -> tuple[type, object]:
    if (
        isinstance(value, bool)
        or not isinstance(value, (str, Integral))
        or isinstance(value, str)
        and not value
    ):
        raise ValueError(
            "Calibration membership identities must be strings or integers."
        )
    return (str, value) if isinstance(value, str) else (int, int(value))


def prepare_roster_counts(
    tables: dict[str, pd.DataFrame], entries: object, required: Mapping[str, object]
) -> dict[str, set[str]]:
    """Validate and prepare declared roster counts on independent caller tables."""
    if not isinstance(entries, (list, tuple)):
        raise ValueError("Calibration roster_counts must be a list.")
    derived: dict[str, set[str]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("Calibration roster count must be an object.")
        entity, members, name = (
            entry.get("entity"),
            entry.get("member_entity"),
            entry.get("name"),
        )
        group_id, member_id, membership = (
            entry.get("entity_id"),
            entry.get("member_id"),
            entry.get("membership"),
        )
        if (
            entity not in required
            or members not in required
            or not isinstance(name, str)
            or not name
            or name.endswith("_id")
            or name in required[entity]
            or name in derived.get(entity, ())
            or group_id not in required[entity]
            or member_id not in required[members]
            or membership not in required[members]
            or not isinstance(entry.get("representation"), str)
            or not entry["representation"]
        ):
            raise ValueError(
                "Calibration roster count needs declared identities and representation."
            )
        groups = [
            _roster_identity(value) for value in tables[entity][group_id].tolist()
        ]
        identities = [
            _roster_identity(value) for value in tables[members][member_id].tolist()
        ]
        if len(set(groups)) != len(groups) or len(set(identities)) != len(identities):
            raise ValueError(
                "Calibration roster contains duplicate membership identities."
            )
        counts = dict.fromkeys(groups, 0)
        for value in tables[members][membership].tolist():
            key = _roster_identity(value)
            if key not in counts:
                raise ValueError("Calibration roster contains orphan membership.")
            counts[key] += 1
        if any(count == 0 for count in counts.values()):
            raise ValueError("Calibration roster contains empty households or groups.")
        tables[entity][name] = [counts[key] for key in groups]
        derived.setdefault(entity, set()).add(name)
    return derived


def _float_safe_int_limit(dtype_or_value: object) -> int:
    """Return the exclusive upper bound on exact integer values for a float dtype or scalar."""
    dtype = getattr(dtype_or_value, "dtype", dtype_or_value)
    if dtype is not None:
        itemsize = getattr(dtype, "itemsize", None)
        if itemsize == 2:
            return 1 << 11
        if itemsize == 4:
            return 1 << 24
    return 1 << 53


def _nullable_roster_identity(
    value: object, *, float_limit: int = 1 << 53
) -> tuple[type, object] | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (float, np.floating)) and not isinstance(value, bool):
        eff_limit = min(float_limit, _float_safe_int_limit(value))
        fval = float(value)
        if math.isfinite(fval) and fval == int(fval) and abs(fval) < eff_limit:
            return (int, int(fval))
        raise ValueError(
            "Calibration membership identities must be strings or exact integers "
            "within float precision limits."
        )
    return _roster_identity(value)


def _resolve_census_pointer_col(
    member_table: pd.DataFrame,
    members: str,
    col_name: str,
    person_index: Mapping[tuple[type, object], int],
    hh_of: np.ndarray,
) -> np.ndarray:
    series = member_table[col_name]
    float_limit = _float_safe_int_limit(series.dtype)
    arr = np.full(len(hh_of), -1, dtype=np.int64)
    for i, raw_ptr in enumerate(series.tolist()):
        key = _nullable_roster_identity(raw_ptr, float_limit=float_limit)
        if key is None:
            continue
        if key not in person_index:
            raise ValueError(
                f"Calibration census family pointer {members}.{col_name} dangles."
            )
        target = person_index[key]
        if target == i:
            raise ValueError(
                f"Calibration census family pointer {members}.{col_name} is self-referential."
            )
        if hh_of[target] != hh_of[i]:
            raise ValueError(
                f"Calibration census family pointer {members}.{col_name} crosses households."
            )
        arr[i] = target
    return arr


def _resolve_reference_person_col(
    group_table: pd.DataFrame,
    entity: str,
    col_name: str,
    person_index: Mapping[tuple[type, object], int],
    hh_of: np.ndarray,
) -> np.ndarray:
    series = group_table[col_name]
    float_limit = _float_safe_int_limit(series.dtype)
    arr = np.full(len(group_table), -1, dtype=np.int64)
    for g_idx, raw_ptr in enumerate(series.tolist()):
        key = _nullable_roster_identity(raw_ptr, float_limit=float_limit)
        if key is None:
            continue
        if key not in person_index:
            raise ValueError(
                f"Calibration census family pointer {entity}.{col_name} dangles."
            )
        target = person_index[key]
        if hh_of[target] != g_idx:
            raise ValueError(
                f"Calibration census family pointer {entity}.{col_name} crosses households."
            )
        arr[g_idx] = target
    return arr


def prepare_census_family_counts(
    tables: dict[str, pd.DataFrame], entries: object, required: Mapping[str, object]
) -> dict[str, set[str]]:
    """Classify Stats NZ Census family nuclei and count type 1/2/3 multiplicities per household.

    Implements the Stats NZ Statistical Standard for Families (Census 2023):
    - Type 1 (Couple Without Children): two reciprocal co-resident partners with
      no qualifying child.
    - Type 2 (Couple With Child(ren)): two reciprocal co-resident partners with
      one or more qualifying co-resident children (of any age) who have neither
      a co-resident partner nor a co-resident child of their own.
    - Type 3 (One Parent With Child(ren)): an unpartnered person with one or
      more qualifying co-resident children who have neither a co-resident
      partner nor a co-resident child of their own.

    When ``assigned_parent_max_age``, ``age``, and ``reference_person_id`` are
    declared, applies Stats NZ Census 2023 Step 2e (Modified Matrix) parent-role
    assignment for children below ``assigned_parent_max_age`` (15 in Census
    2023) who have no co-resident parent, partner, or child of their own: each
    such child is assigned to the household reference person's nucleus (or the
    oldest member at or above ``assigned_parent_max_age`` when the reference
    person is below that age).

    A household may contain zero, one, or multiple family nuclei; outputs are
    non-negative integer multiplicities aligned to the group entity table.
    """
    if not isinstance(entries, (list, tuple)):
        raise ValueError("Calibration census_family_counts must be a list.")
    derived: dict[str, set[str]] = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("Calibration census family count entry must be an object.")
        entity = entry.get("entity")
        members = entry.get("member_entity")
        group_id = entry.get("entity_id")
        member_id = entry.get("member_id")
        membership = entry.get("membership")
        partner_col = entry.get("partner_id")
        parent_1_col = entry.get("parent_1_id")
        parent_2_col = entry.get("parent_2_id")
        split_parents = entry.get("split_parents", "refuse")
        age_col = entry.get("age")
        ref_person_col = entry.get("reference_person_id")
        assigned_parent_max_age = entry.get("assigned_parent_max_age")
        assigned_parent_min_age = entry.get("assigned_parent_min_age")
        outputs = entry.get("outputs")
        representation = entry.get("representation")

        has_assigned_parent = any(
            x is not None
            for x in (
                age_col,
                ref_person_col,
                assigned_parent_max_age,
                assigned_parent_min_age,
            )
        )
        effective_min_age = (
            18 if assigned_parent_min_age is None else assigned_parent_min_age
        )
        if has_assigned_parent and (
            age_col not in required.get(members, ())
            or ref_person_col not in required.get(entity, ())
            or isinstance(assigned_parent_max_age, bool)
            or not isinstance(assigned_parent_max_age, int)
            or assigned_parent_max_age <= 0
            or isinstance(effective_min_age, bool)
            or not isinstance(effective_min_age, int)
            or effective_min_age < assigned_parent_max_age
        ):
            raise ValueError(
                "Calibration census_family_counts assigned-parent configuration needs "
                "declared person age, household reference_person_id, positive integer "
                "assigned_parent_max_age, and integer assigned_parent_min_age >= assigned_parent_max_age."
            )

        if (
            entity not in required
            or members not in required
            or group_id not in required[entity]
            or member_id not in required[members]
            or membership not in required[members]
            or partner_col not in required[members]
            or parent_1_col not in required[members]
            or parent_2_col not in required[members]
            or split_parents not in ("parent_1", "refuse")
            or not isinstance(representation, str)
            or not representation
            or not isinstance(outputs, Mapping)
        ):
            raise ValueError(
                "Calibration census_family_counts needs declared identities, "
                "relationship pointers, split_parents policy, outputs, and representation."
            )

        out_names: dict[int, str] = {}
        for code in (1, 2, 3):
            out_name = outputs.get(str(code), outputs.get(code))
            if (
                not isinstance(out_name, str)
                or not out_name
                or out_name.endswith("_id")
                or out_name in required[entity]
                or out_name in derived.get(entity, ())
                or out_name in out_names.values()
            ):
                raise ValueError(
                    f"Calibration census_family_counts output for type {code} is invalid or repeated."
                )
            out_names[code] = out_name
        if len(outputs) != 3:
            raise ValueError(
                "Calibration census_family_counts outputs must declare exactly types 1, 2, and 3."
            )

        groups = [_roster_identity(v) for v in tables[entity][group_id].tolist()]
        person_ids = [_roster_identity(v) for v in tables[members][member_id].tolist()]
        if len(set(groups)) != len(groups) or len(set(person_ids)) != len(person_ids):
            raise ValueError(
                "Calibration census family classifier found duplicate identities."
            )
        group_index = {key: idx for idx, key in enumerate(groups)}
        person_index = {key: idx for idx, key in enumerate(person_ids)}
        n_groups = len(groups)
        n_people = len(person_ids)

        hh_of = np.empty(n_people, dtype=np.int64)
        hh_member_count = np.zeros(n_groups, dtype=np.int64)
        for i, raw_hh in enumerate(tables[members][membership].tolist()):
            key = _roster_identity(raw_hh)
            if key not in group_index:
                raise ValueError(
                    "Calibration census family classifier found orphan membership."
                )
            g_idx = group_index[key]
            hh_of[i] = g_idx
            hh_member_count[g_idx] += 1
        if np.any(hh_member_count == 0):
            raise ValueError(
                "Calibration census family classifier found empty households."
            )

        partner_row = _resolve_census_pointer_col(
            tables[members], members, partner_col, person_index, hh_of
        )
        parent_1_row = _resolve_census_pointer_col(
            tables[members], members, parent_1_col, person_index, hh_of
        )
        parent_2_row = _resolve_census_pointer_col(
            tables[members], members, parent_2_col, person_index, hh_of
        )

        # Verify canonical relationship invariants: partner reciprocity,
        # partner-cannot-be-parent, parent order, and distinct parent pointers.
        for i in range(n_people):
            p = partner_row[i]
            if p >= 0 and partner_row[p] != i:
                raise ValueError(
                    f"Calibration census family pointer {members}.{partner_col} is not reciprocal."
                )
            if p >= 0 and (parent_1_row[i] == p or parent_2_row[i] == p):
                raise ValueError(
                    "Calibration census family partner cannot also be a person's parent."
                )
            if parent_2_row[i] >= 0 and parent_1_row[i] < 0:
                raise ValueError(
                    "Calibration census family parent_2 is set while parent_1 is null."
                )
            if parent_1_row[i] >= 0 and parent_1_row[i] == parent_2_row[i]:
                raise ValueError(
                    "Calibration census family parent_1 and parent_2 point to the same person."
                )

        # Verify parent pointers are acyclic (3-color DFS).
        color = np.zeros(n_people, dtype=np.int8)
        for start in range(n_people):
            if color[start] != 0:
                continue
            stack: list[tuple[int, bool]] = [(start, False)]
            while stack:
                node, expanded = stack.pop()
                if expanded:
                    color[node] = 2
                    continue
                if color[node] == 2:
                    continue
                if color[node] == 1:
                    raise ValueError(
                        "Calibration census family parent pointers contain a cycle."
                    )
                color[node] = 1
                stack.append((node, True))
                for p in (parent_1_row[node], parent_2_row[node]):
                    if p >= 0:
                        if color[p] == 1:
                            raise ValueError(
                                "Calibration census family parent pointers contain a cycle."
                            )
                        if color[p] == 0:
                            stack.append((int(p), False))

        # Stats NZ Census 2023 Step 2e (Modified Matrix) approximation: before
        # deriving family roles, assign parentless unpartnered children below
        # `assigned_parent_max_age` (15) to an eligible adult aged at least
        # `assigned_parent_min_age` (18): the household reference person if
        # eligible, otherwise the oldest eligible adult (broken stably by
        # canonical person identity, independent of row order).
        if has_assigned_parent:
            ref_person_row = _resolve_reference_person_col(
                tables[entity], entity, ref_person_col, person_index, hh_of
            )
            ages_arr = np.asarray(tables[members][age_col], dtype=np.float64)
            if not np.all(np.isfinite(ages_arr)) or np.any(ages_arr < 0):
                raise ValueError(
                    f"Calibration census family column {members}.{age_col} must be finite and non-negative."
                )
            explicit_parent = np.zeros(n_people, dtype=bool)
            for i in range(n_people):
                if parent_1_row[i] >= 0:
                    explicit_parent[parent_1_row[i]] = True
                if parent_2_row[i] >= 0:
                    explicit_parent[parent_2_row[i]] = True

            oldest_eligible_by_hh = np.full(n_groups, -1, dtype=np.int64)
            oldest_key_by_hh: list[tuple[float, int, object] | None] = [None] * n_groups
            for i in range(n_people):
                if ages_arr[i] >= effective_min_age:
                    g_idx = int(hh_of[i])
                    pid_type, pid_val = person_ids[i]
                    cand_key = (
                        -float(ages_arr[i]),
                        0 if pid_type is int else 1,
                        pid_val,
                    )
                    best_key = oldest_key_by_hh[g_idx]
                    if best_key is None or cand_key < best_key:
                        oldest_key_by_hh[g_idx] = cand_key
                        oldest_eligible_by_hh[g_idx] = i

            for i in range(n_people):
                if (
                    parent_1_row[i] >= 0
                    or parent_2_row[i] >= 0
                    or partner_row[i] >= 0
                    or explicit_parent[i]
                    or ages_arr[i] >= assigned_parent_max_age
                ):
                    continue
                g_idx = int(hh_of[i])
                caregiver = int(ref_person_row[g_idx])
                if (
                    caregiver < 0
                    or caregiver == i
                    or ages_arr[caregiver] < effective_min_age
                ):
                    caregiver = int(oldest_eligible_by_hh[g_idx])
                if caregiver < 0 or caregiver == i:
                    continue
                parent_1_row[i] = caregiver

        # Mark every person who has any co-resident child (explicit or Step 2e).
        is_parent = np.zeros(n_people, dtype=bool)
        for i in range(n_people):
            if parent_1_row[i] >= 0:
                is_parent[parent_1_row[i]] = True
            if parent_2_row[i] >= 0:
                is_parent[parent_2_row[i]] = True

        # Canonical nucleus head for each adult/parent: min(i, partner[i]) if partnered else i.
        nucleus_head = np.where(
            partner_row >= 0,
            np.minimum(np.arange(n_people, dtype=np.int64), partner_row),
            np.arange(n_people, dtype=np.int64),
        )

        # Attach every qualifying child (co-resident parent, no co-resident partner,
        # no co-resident child of their own) to their parent's family nucleus.
        nucleus_children = np.zeros(n_people, dtype=np.int64)
        for i in range(n_people):
            p1, p2 = int(parent_1_row[i]), int(parent_2_row[i])
            if p1 < 0 and p2 < 0:
                continue
            if partner_row[i] >= 0 or is_parent[i]:
                continue
            if p1 >= 0 and p2 >= 0:
                h1, h2 = int(nucleus_head[p1]), int(nucleus_head[p2])
                if h1 != h2 and split_parents == "refuse":
                    raise ValueError(
                        "Calibration census family classifier found a child with "
                        "co-resident parents in different family nuclei."
                    )
                target_head = h1
            elif p1 >= 0:
                target_head = int(nucleus_head[p1])
            else:
                target_head = int(nucleus_head[p2])
            nucleus_children[target_head] += 1

        # Count family nuclei per household by Stats NZ type 1 / 2 / 3.
        t1 = np.zeros(n_groups, dtype=np.int64)
        t2 = np.zeros(n_groups, dtype=np.int64)
        t3 = np.zeros(n_groups, dtype=np.int64)
        for i in range(n_people):
            p = int(partner_row[i])
            g_idx = int(hh_of[i])
            if p >= 0:
                if i < p:
                    if nucleus_children[i] > 0:
                        t2[g_idx] += 1
                    else:
                        t1[g_idx] += 1
            elif nucleus_children[i] > 0:
                t3[g_idx] += 1

        tables[entity][out_names[1]] = t1
        tables[entity][out_names[2]] = t2
        tables[entity][out_names[3]] = t3
        derived.setdefault(entity, set()).update(out_names.values())
    return derived

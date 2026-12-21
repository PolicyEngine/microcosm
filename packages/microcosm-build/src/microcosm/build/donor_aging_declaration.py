"""Read a declared donor-aging plan into the shared kernel's types.

A country declares each donor's aging as data: groups of member columns with
one leg per sign, follow rules for the columns that other columns age, and the
columns left unaged, each with a reason. This module reads such a declaration
into a :class:`~microcosm.build.donor_aging.DonorAgingPlan`. It holds no
country's bases. The country passes a callback that resolves each declared
leg into an :class:`~microcosm.build.donor_aging.AnchorLeg`,
:class:`~microcosm.build.donor_aging.IndexLeg` or
:class:`~microcosm.build.donor_aging.ResidualLeg`, and
:func:`~microcosm.build.donor_aging.age_donor` then ages the donor.

The grammar is the one the US PUF declaration uses (microcosm#1248):

* ``groups``: a list of ``{"name", "members", "legs"}``. Each leg is a
  mapping with ``"leg"`` (``pos``, ``neg`` or ``signed``) and the keys that
  its basis needs, which only the country's callback reads.
* ``follows``: a list of ``{"column", "rule", "note"}``. ``rule`` is
  ``follow`` (with ``base``), ``components`` (with ``components``, a list of
  ``[helper, base]`` pairs) or ``positive_part_ratio`` (with ``terms``, the
  name of a term set, and ``positive_part``).
* ``helpers``: the names of the helper columns that follow rules read. The
  donor table carries each one as :func:`helper_column` of its name, so a
  helper is never an output.
* ``term_sets``: named lists of ratio terms, each ``{"bases", "flag",
  "before"}`` (``flag`` and ``before`` optional; a name in ``helpers`` reads
  the helper column).
* ``unaged``: ``{column: {"kind", "reason"}}``, with ``kind`` one of the
  kinds that the country allows.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

import pandas as pd

from microcosm.build.donor_aging import (
    LEG_NEGATIVE,
    LEG_POSITIVE,
    LEG_SIGNED,
    POSITIVE_PART_OF_EACH,
    POSITIVE_PART_OF_SUM,
    AgingGroup,
    AnchorLeg,
    ComponentFollowRule,
    DonorAgingError,
    DonorAgingPlan,
    FollowRule,
    IndexLeg,
    RatioFollowRule,
    RatioTerm,
    ResidualLeg,
)

__all__ = [
    "FOLLOW_RULE_KINDS",
    "HELPER_PREFIX",
    "LegResolver",
    "declaration_problems",
    "drop_helper_columns",
    "helper_column",
    "read_donor_aging_plan",
]

#: The prefix of a helper column: a value that a follow rule reads, held
#: apart from the outputs so that the kernel never ages it.
HELPER_PREFIX = "__donor_aging__"
FOLLOW_RULE_KINDS = ("follow", "components", "positive_part_ratio")
_LEG_NAMES = (LEG_POSITIVE, LEG_NEGATIVE, LEG_SIGNED)
_POSITIVE_PARTS = (POSITIVE_PART_OF_SUM, POSITIVE_PART_OF_EACH)

#: Resolves one declared leg of the named group into a kernel leg.
LegResolver = Callable[[str, Mapping[str, Any]], AnchorLeg | IndexLeg | ResidualLeg]


def helper_column(name: str) -> str:
    """Return the donor-table column that holds the helper ``name``."""

    return f"{HELPER_PREFIX}{name}"


def drop_helper_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ``frame`` without its helper columns, keeping its attributes."""

    helpers = [
        column
        for column in frame.columns
        if isinstance(column, str) and column.startswith(HELPER_PREFIX)
    ]
    if not helpers:
        return frame
    result = frame.drop(columns=helpers)
    result.attrs.update(frame.attrs)
    return result


def declaration_problems(
    declaration: Mapping[str, Any],
    *,
    unaged_kinds: Collection[str],
) -> list[str]:
    """Return every structural problem of a declared plan; empty if none.

    The check covers the grammar only. Whether the declared columns are
    exactly the donor's outputs is checked when the donor ages
    (:func:`~microcosm.build.donor_aging.age_donor`).
    """

    problems: list[str] = []
    groups = declaration.get("groups", ())
    if not isinstance(groups, Sequence) or isinstance(groups, str):
        return ["groups must be a list"]
    names: list[str] = []
    for index, group in enumerate(groups):
        if not isinstance(group, Mapping):
            problems.append(f"group {index} must be a mapping")
            continue
        name = group.get("name")
        if not isinstance(name, str) or not name:
            problems.append(f"group {index} needs a name")
            continue
        names.append(name)
        members = group.get("members")
        if (
            not isinstance(members, Sequence)
            or isinstance(members, str)
            or not members
            or not all(isinstance(member, str) and member for member in members)
        ):
            problems.append(f"group {name!r} needs a list of member columns")
        legs = group.get("legs")
        if not isinstance(legs, Sequence) or isinstance(legs, str) or not legs:
            problems.append(f"group {name!r} needs a list of legs")
            continue
        for leg in legs:
            if not isinstance(leg, Mapping) or leg.get("leg") not in _LEG_NAMES:
                problems.append(
                    f"group {name!r} has a leg that names none of {_LEG_NAMES}"
                )
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        problems.append(f"groups {duplicates} are declared more than once")

    helpers = declaration.get("helpers", ())
    if (
        not isinstance(helpers, Sequence)
        or isinstance(helpers, str)
        or not all(isinstance(helper, str) and helper for helper in helpers)
    ):
        problems.append("helpers must be a list of names")
        helpers = ()
    term_sets = declaration.get("term_sets", {})
    if not isinstance(term_sets, Mapping):
        problems.append("term_sets must be a mapping")
        term_sets = {}
    for set_name, terms in term_sets.items():
        if not isinstance(terms, Sequence) or isinstance(terms, str) or not terms:
            problems.append(f"term set {set_name!r} needs a list of terms")
            continue
        for term in terms:
            bases = term.get("bases") if isinstance(term, Mapping) else None
            if not isinstance(bases, Sequence) or isinstance(bases, str) or not bases:
                problems.append(f"term set {set_name!r} has a term with no bases")

    follows = declaration.get("follows", ())
    if not isinstance(follows, Sequence) or isinstance(follows, str):
        problems.append("follows must be a list")
        follows = ()
    for rule in follows:
        problems.extend(_follow_problems(rule, helpers, term_sets))

    unaged = declaration.get("unaged", {})
    if not isinstance(unaged, Mapping):
        problems.append("unaged must be a mapping")
        unaged = {}
    for column, entry in unaged.items():
        if not isinstance(entry, Mapping):
            problems.append(f"unaged {column!r} needs a kind and a reason")
            continue
        if entry.get("kind") not in unaged_kinds:
            problems.append(
                f"unaged {column!r} has kind {entry.get('kind')!r}; expected one "
                f"of {sorted(unaged_kinds)}"
            )
        if not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
            problems.append(f"unaged {column!r} needs a reason")
    return problems


def read_donor_aging_plan(
    declaration: Mapping[str, Any],
    *,
    plan_id: str,
    to_period: int | str,
    resolve_leg: LegResolver,
    unaged_kinds: Collection[str],
) -> DonorAgingPlan:
    """Read a declared plan, resolving each leg through ``resolve_leg``.

    Raises:
        DonorAgingError: If the declaration breaks the grammar, or a leg
            resolves to something other than a kernel leg of the declared
            sign.
    """

    problems = declaration_problems(declaration, unaged_kinds=unaged_kinds)
    if problems:
        raise DonorAgingError(
            f"Donor aging plan {plan_id!r} is malformed: " + "; ".join(problems)
        )
    groups: list[AgingGroup] = []
    for group in declaration.get("groups", ()):
        legs = []
        for declared in group["legs"]:
            leg = resolve_leg(group["name"], declared)
            if not isinstance(leg, (AnchorLeg, IndexLeg, ResidualLeg)):
                raise DonorAgingError(
                    f"Donor aging plan {plan_id!r} group {group['name']!r} "
                    f"resolved a leg to {type(leg).__name__}."
                )
            if leg.leg != declared["leg"]:
                raise DonorAgingError(
                    f"Donor aging plan {plan_id!r} group {group['name']!r} "
                    f"declared a {declared['leg']} leg and resolved a {leg.leg} one."
                )
            legs.append(leg)
        groups.append(AgingGroup(group["name"], tuple(group["members"]), tuple(legs)))

    helpers = set(declaration.get("helpers", ()))
    term_sets = declaration.get("term_sets", {})

    def column(name: str | None) -> str | None:
        if name is None:
            return None
        return helper_column(name) if name in helpers else name

    follows: list[FollowRule | ComponentFollowRule | RatioFollowRule] = []
    for rule in declaration.get("follows", ()):
        note = str(rule.get("note", ""))
        if rule["rule"] == "follow":
            follows.append(FollowRule(rule["column"], rule["base"], note))
        elif rule["rule"] == "components":
            follows.append(
                ComponentFollowRule(
                    rule["column"],
                    tuple(
                        (helper_column(part), base) for part, base in rule["components"]
                    ),
                    note,
                )
            )
        else:
            terms = tuple(
                RatioTerm(
                    tuple(term["bases"]),
                    flag=column(term.get("flag")),
                    before=column(term.get("before")),
                )
                for term in term_sets[rule["terms"]]
            )
            follows.append(
                RatioFollowRule(rule["column"], terms, rule["positive_part"], note)
            )
    unaged = {
        name: f"{entry['kind']}: {entry['reason']}"
        for name, entry in declaration.get("unaged", {}).items()
    }
    return DonorAgingPlan(
        plan_id=plan_id,
        to_period=to_period,
        groups=tuple(groups),
        follows=tuple(follows),
        unaged=unaged,
    )


def _follow_problems(
    rule: object,
    helpers: Collection[str],
    term_sets: Mapping[str, Any],
) -> list[str]:
    if not isinstance(rule, Mapping):
        return ["a follow rule must be a mapping"]
    column = rule.get("column")
    if not isinstance(column, str) or not column:
        return ["a follow rule needs a column"]
    kind = rule.get("rule")
    if kind not in FOLLOW_RULE_KINDS:
        return [f"follow {column!r} has rule {kind!r}"]
    problems: list[str] = []
    if kind == "follow" and not rule.get("base"):
        problems.append(f"follow {column!r} needs a base")
    if kind == "components":
        components = rule.get("components") or []
        if not components:
            problems.append(f"follow {column!r} needs components")
        for component in components:
            if (
                not isinstance(component, Sequence)
                or isinstance(component, str)
                or len(component) != 2
                or component[0] not in helpers
            ):
                problems.append(
                    f"follow {column!r} component {component!r} must be "
                    "[helper, base] with a declared helper"
                )
    if kind == "positive_part_ratio":
        if rule.get("positive_part") not in _POSITIVE_PARTS:
            problems.append(f"follow {column!r} has an invalid positive_part")
        if rule.get("terms") not in term_sets:
            problems.append(f"follow {column!r} names an unknown term set")
    return problems

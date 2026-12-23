"""Age the processed IRS PUF donor to the build year (microcosm#1248).

The processed PUF that the donor reads holds TY2015 records. An archived
generator aged some fields to TY2021 by their own SOI line, some by a flat 2%
a year or by AGI per return, and some not at all, so no donor column sat at
the build year's level and each new column took whatever level its source
held. ``us/puf_donor_aging.json`` declares, for every donor output, how it
reaches the build year. This module resolves that declaration against the
consumer feed and the TY2015 source, checks the carried levels record by
record, and applies the plan with the shared kernel
(:mod:`microcosm.build.donor_aging`), which refuses a donor whose outputs the
declaration does not cover exactly.

Anchors (rulings R1 and R2). A leg's level at the build year is the TY2023
SOI amount per carrier of its all-returns line (the line's amount over its
number of returns; Table 1.4, else Historic Table 2) times the factor that
the targets give that line from TY2023 to the build year
(:class:`~microcosm.build.us_runtime.target_aging.TargetProjectionFactors`).
Counts are not aged, as for the targets. So a donor column and the targets
that bind it carry one level and one projection, whatever factor the file
carried.

Education. Use the aligned 2015 credit without uprating. After the
deduction check, rebuild tuition from the deduction and Form 8863 line 10.

Index (ruling R4). AGI per return at the build year is Table 1.1's TY2023 AGI
per return times the targets' AGI factor. A column that carries factor ``c``
from TY2015 takes ``AGI_pr(build) / (AGI_pr(2015) * c)``.

Gate. Every index leg and the self-employed health anchor check regular
records against their TY2015 field times the carried factor. A share below
the declared minimum refuses the donor before the QRF fit. For an anchor,
this check verifies the source only. The SOI level sets the new amount.

Rebuild (ruling R7). ``partnership_self_employment_net_earnings`` is the
archived generator's gross Schedule SE income less Schedule C and Schedule F,
on returns with partnership activity. Its Schedule C had two factors and the
rest none. On regular records the donor rebuilds it from the TY2015 row by
the same rule, then ages it with partnership income. Synthetic records keep
the processed value, which then ages the same way.

Helpers. Some follow rules read values that are not donor outputs: the
passive part of each entity (from
:func:`~microcosm.build.us_runtime.puf_source_schedule_e.source_year_puf_partnership_s_corp_income`),
the processed partnership and S corporation column that the archived QBI
draws read (TY2015 components), and the self-employment qualification flag
before the archived SSTB split. They join the donor table for the aging only.

Receipts hold aggregates only (see the kernel), and the gate's shares.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.donor_aging import (
    LEG_SIGNED,
    POSITIVE_PART_OF_EACH,
    POSITIVE_PART_OF_SUM,
    AgingGroup,
    AnchorLeg,
    ComponentFollowRule,
    DonorAgingPlan,
    FollowRule,
    IndexLeg,
    RatioFollowRule,
    RatioTerm,
    ResidualLeg,
    age_donor,
    band_record_count,
)
from microcosm.build.us_runtime.education_tuition import (
    AOTC_TOTAL,
    EDUCATION_TOTALS,
    LLC_TOTAL,
)
from microcosm.build.us_runtime.puf_source_agi import source_year_puf_layout
from microcosm.build.us_runtime.puf_source_schedule_e import (
    PUF_SOURCE_YEAR_SCHEDULE_E_REQUIRED_COLUMNS,
    SCHEDULE_E_PASSIVE_PARTNERSHIP_PART,
    SCHEDULE_E_PASSIVE_PARTS,
    SCHEDULE_E_PASSIVE_S_CORP_PART,
    processed_puf_tax_unit_partnership_s_corp_income,
    source_year_puf_partnership_s_corp_income,
)
from microcosm.build.us_runtime.puf_support import PUF_SE_HEALTH_DEDUCTION
from microcosm.build.us_runtime.target_aging import TargetProjectionFactors

__all__ = [
    "US_PUF_DONOR_AGING_RESOURCE",
    "US_PUF_DONOR_AGING_SUMMARY_KEY",
    "UsPufDonorAging",
    "UsPufDonorAgingDeclaration",
    "load_us_puf_donor_aging_declaration",
    "prepare_us_puf_donor_aging",
    "resolve_us_puf_donor_aging_plan",
    "us_puf_donor_aging_declaration_path",
]

US_PUF_DONOR_AGING_RESOURCE = "puf_donor_aging.json"
US_PUF_DONOR_AGING_SCHEMA_VERSION = 1
#: The key of the donor build summary that receives the aging receipt.
US_PUF_DONOR_AGING_SUMMARY_KEY = "donor_aging"

_SOI_SOURCE_NAME = "irs_soi"
_BASES = ("anchor", "index", "residual")
_LEGS = ("pos", "neg", LEG_SIGNED)
_FOLLOW_RULES = ("follow", "components", "positive_part_ratio")
_POSITIVE_PARTS = (POSITIVE_PART_OF_SUM, POSITIVE_PART_OF_EACH)
_UNAGED_KINDS = ("structural", "replaced")
_HELPER_PREFIX = "__donor_aging__"

#: Helper columns this module can build, by the name the declaration uses.
_PASSIVE_PARTNERSHIP = SCHEDULE_E_PASSIVE_PARTNERSHIP_PART
_PASSIVE_S_CORPORATION = SCHEDULE_E_PASSIVE_S_CORP_PART
_PROCESSED_PARTNERSHIP_S_CORP = "processed_partnership_s_corp"
_SELF_EMPLOYMENT_QUALIFIED = "self_employment_qualified"
_KNOWN_HELPERS = (
    _PASSIVE_PARTNERSHIP,
    _PASSIVE_S_CORPORATION,
    _PROCESSED_PARTNERSHIP_S_CORP,
    _SELF_EMPLOYMENT_QUALIFIED,
)
_SELF_EMPLOYMENT_FLAGS = (
    "self_employment_income_would_be_qualified",
    "sstb_self_employment_income_would_be_qualified",
)

#: The rebuild of ruling R7 and the archived rule it repeats
#: (the archived generator's ``preprocess_puf`` at commit 42ed5d45).
_REBUILD_PARTNERSHIP_SE = "source_year_partnership_self_employment"
_KNOWN_REBUILDS = (_REBUILD_PARTNERSHIP_SE,)
_SE_DEDUCTION_FACTOR = 0.9235
_TAXABLE_SE_FIELDS = ("E30400", "E30500")
_SCHEDULE_C_FIELD = "E00900"
_SCHEDULE_F_FIELD = "E02100"
_PARTNERSHIP_ACTIVITY_INCOME = ("E25940", "E25980")
_PARTNERSHIP_ACTIVITY_LOSS = ("E25920", "E25960")
_REBUILD_FIELDS = (
    *_TAXABLE_SE_FIELDS,
    _SCHEDULE_C_FIELD,
    _SCHEDULE_F_FIELD,
    *_PARTNERSHIP_ACTIVITY_INCOME,
    *_PARTNERSHIP_ACTIVITY_LOSS,
)
_PROCESSED_SCHEDULE_C_COLUMNS = (
    "self_employment_income_before_lsr",
    "sstb_self_employment_income_before_lsr",
)
_PROCESSED_SCHEDULE_F_COLUMN = "farm_operations_income"
#: The rebuild first checks that the processed column is the archived rule
#: over the processed Schedule C and Schedule F columns and the TY2015 fields.
#: The rule is a difference of large amounts, so its tolerance scales with
#: the amounts, not with the difference.
_REBUILD_CHECK_MIN_SHARE = 0.99
_REBUILD_CHECK_RTOL = 1e-6


def us_puf_donor_aging_declaration_path() -> Path:
    """Return the packaged US PUF donor aging declaration."""

    return Path(str(files("microcosm.build.us").joinpath(US_PUF_DONOR_AGING_RESOURCE)))


@dataclass(frozen=True)
class UsPufDonorAgingDeclaration:
    """The validated ``us/puf_donor_aging.json``."""

    payload: Mapping[str, Any]

    @property
    def plan_id(self) -> str:
        return str(self.payload["plan_id"])

    @property
    def source_year(self) -> int:
        return int(self.payload["source_year"])

    @property
    def anchor_year(self) -> int:
        return int(self.payload["anchor_year"])

    @property
    def groups(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self.payload["groups"])

    @property
    def follows(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self.payload["follows"])

    @property
    def unaged(self) -> Mapping[str, Mapping[str, Any]]:
        return self.payload["unaged"]

    def record_set_id(self, key: str) -> str:
        return str(self.payload["record_sets"][key])

    def carried_factor(self, key: str) -> float:
        return float(self.payload["carried"][key]["factor"])

    def declared_columns(self) -> tuple[str, ...]:
        """Every donor output the declaration names, in declaration order."""

        columns: list[str] = []
        for group in self.groups:
            columns.extend(group["members"])
        columns.extend(rule["column"] for rule in self.follows)
        columns.extend(self.unaged)
        return tuple(columns)

    def index_legs(self) -> tuple[tuple[str, Mapping[str, Any]], ...]:
        """Return (group name, leg) for every index leg."""

        return tuple(
            (str(group["name"]), leg)
            for group in self.groups
            for leg in group["legs"]
            if leg["basis"] == "index"
        )

    def gated_legs(self) -> tuple[tuple[str, Mapping[str, Any]], ...]:
        """Return all legs with a per-record check, including anchors."""

        return tuple(
            (str(group["name"]), leg)
            for group in self.groups
            for leg in group["legs"]
            if "gate" in leg
        )

    def anchored_legs(self) -> tuple[tuple[str, Mapping[str, Any]], ...]:
        """Return (group name, leg) for every anchor and residual leg."""

        return tuple(
            (str(group["name"]), leg)
            for group in self.groups
            for leg in group["legs"]
            if leg["basis"] in ("anchor", "residual")
        )

    def source_fields(self) -> tuple[str, ...]:
        """Return the TY2015 fields that the gate and the rebuilds read."""

        fields: list[str] = []
        for _, leg in self.gated_legs():
            for check in leg["gate"]:
                fields.append(str(check["field"]))
        if AOTC_TOTAL in self.unaged:
            fields.extend(("E87521", "E87530", "E03230"))
        if any(rule.get("rebuild") for rule in self.follows):
            fields.extend(_REBUILD_FIELDS)
        return tuple(dict.fromkeys(fields))


def load_us_puf_donor_aging_declaration(
    path: str | Path | None = None,
) -> UsPufDonorAgingDeclaration:
    """Load and validate the US PUF donor aging declaration.

    Raises:
        ValueError: If the declaration's structure is invalid. All problems
            are collected into one error.
    """

    source = Path(path) if path is not None else us_puf_donor_aging_declaration_path()
    payload = json.loads(source.read_text())
    problems = _declaration_problems(payload)
    if problems:
        raise ValueError(
            f"Invalid US PUF donor aging declaration {source}: " + "; ".join(problems)
        )
    return UsPufDonorAgingDeclaration(payload=payload)


def _declaration_problems(payload: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    if payload.get("schema_version") != US_PUF_DONOR_AGING_SCHEMA_VERSION:
        problems.append(
            f"schema_version must be {US_PUF_DONOR_AGING_SCHEMA_VERSION}, got "
            f"{payload.get('schema_version')!r}"
        )
    for key in (
        "plan_id",
        "source_year",
        "anchor_year",
        "record_sets",
        "index",
        "carried",
        "gate",
        "groups",
        "follows",
        "term_sets",
        "helpers",
        "unaged",
    ):
        if key not in payload:
            problems.append(f"missing {key!r}")
    if problems:
        return problems
    record_sets = payload["record_sets"]
    carried = payload["carried"]
    helpers = payload["helpers"]
    term_sets = payload["term_sets"]
    index = payload["index"]
    if set(index) != {"agi_per_return"}:
        problems.append("index must declare exactly 'agi_per_return'")
    else:
        anchor = index["agi_per_return"].get("anchor", {})
        if anchor.get("record_set") not in record_sets:
            problems.append("the AGI index anchor names an unknown record set")
        level = index["agi_per_return"].get("source_year_level", {})
        for key in ("adjusted_gross_income", "return_count"):
            if not _positive_number(level.get(key)):
                problems.append(f"the AGI index source_year_level needs {key!r} > 0")
    for name, entry in carried.items():
        if not _positive_number(entry.get("factor")):
            problems.append(f"carried factor {name!r} must be a number above zero")
    unknown_helpers = sorted(set(helpers) - set(_KNOWN_HELPERS))
    if unknown_helpers:
        problems.append(f"unknown helper column(s) {unknown_helpers}")

    names: list[str] = []
    for group in payload["groups"]:
        name = group.get("name")
        names.append(str(name))
        members = group.get("members") or []
        legs = group.get("legs") or []
        if not members or not legs:
            problems.append(f"group {name!r} needs members and legs")
            continue
        leg_names = [leg.get("leg") for leg in legs]
        if len(set(leg_names)) != len(leg_names) or any(
            leg not in _LEGS for leg in leg_names
        ):
            problems.append(f"group {name!r} has invalid legs {leg_names}")
        for leg in legs:
            problems.extend(_leg_problems(name, leg, record_sets, carried))
        for related in group.get("related_measures", []):
            if len(related) != 2 or related[0] not in record_sets:
                problems.append(f"group {name!r} names an invalid related measure")
    if len(set(names)) != len(names):
        problems.append("group names must be unique")
    if not any(
        group.get("members") == [PUF_SE_HEALTH_DEDUCTION]
        and any(
            leg.get("basis") == "anchor" and leg.get("gate")
            for leg in group.get("legs", [])
        )
        for group in payload["groups"]
    ):
        problems.append(f"{PUF_SE_HEALTH_DEDUCTION} needs its own checked anchor")

    rebuilds = 0
    for rule in payload["follows"]:
        problems.extend(_follow_problems(rule, helpers, term_sets))
        if rule.get("rebuild"):
            rebuilds += 1
    for name, terms in term_sets.items():
        for term in terms:
            if not term.get("bases"):
                problems.append(f"term set {name!r} has a term with no base")
            for key in ("flag", "before"):
                value = term.get(key)
                if value is not None and not isinstance(value, str):
                    problems.append(f"term set {name!r} has an invalid {key}")
    for column, entry in payload["unaged"].items():
        kind = entry.get("kind")
        if kind not in _UNAGED_KINDS:
            problems.append(f"unaged column {column!r} has kind {kind!r}")
        if kind == "replaced" and not entry.get("stage"):
            problems.append(f"replaced column {column!r} must name its stage")
        if not entry.get("reason"):
            problems.append(f"unaged column {column!r} needs a reason")

    columns = [
        *(member for group in payload["groups"] for member in group.get("members", [])),
        *(rule.get("column") for rule in payload["follows"]),
        *payload["unaged"],
    ]
    duplicates = sorted({column for column in columns if columns.count(column) > 1})
    if duplicates:
        problems.append(f"column(s) declared more than once: {duplicates}")
    return problems


def _leg_problems(
    group: object,
    leg: Mapping[str, Any],
    record_sets: Mapping[str, Any],
    carried: Mapping[str, Any],
) -> list[str]:
    problems: list[str] = []
    basis = leg.get("basis")
    label = f"group {group!r} leg {leg.get('leg')!r}"
    if basis not in _BASES:
        return [f"{label} has basis {basis!r}"]
    if basis in ("anchor", "residual"):
        if leg.get("record_set") not in record_sets:
            problems.append(f"{label} names an unknown record set")
        for key in ("amount", "returns"):
            if not leg.get(key):
                problems.append(f"{label} needs {key!r}")
    if basis == "residual":
        if leg.get("parent_leg") not in ("pos", "neg"):
            problems.append(f"{label} needs a pos or neg parent leg")
        if not leg.get("parent_members"):
            problems.append(f"{label} needs parent members")
    if basis == "index" or "carried" in leg or "gate" in leg:
        if leg.get("carried") not in carried:
            problems.append(f"{label} names an unknown carried factor")
        checks = leg.get("gate") or []
        if not checks:
            problems.append(f"{label} has no gate check for its carried factor")
        for check in checks:
            if not check.get("columns") or not check.get("field"):
                problems.append(f"{label} has a gate check without columns or field")
    return problems


def _follow_problems(
    rule: Mapping[str, Any],
    helpers: Mapping[str, Any],
    term_sets: Mapping[str, Any],
) -> list[str]:
    column = rule.get("column")
    kind = rule.get("rule")
    if kind not in _FOLLOW_RULES:
        return [f"follow {column!r} has rule {kind!r}"]
    problems: list[str] = []
    rebuild = rule.get("rebuild")
    if rebuild is not None and rebuild not in _KNOWN_REBUILDS:
        problems.append(f"follow {column!r} names an unknown rebuild {rebuild!r}")
    if kind == "follow" and not rule.get("base"):
        problems.append(f"follow {column!r} needs a base")
    if kind == "components":
        components = rule.get("components") or []
        if not components:
            problems.append(f"follow {column!r} needs components")
        for component in components:
            if len(component) != 2 or component[0] not in helpers:
                problems.append(
                    f"follow {column!r} component {component!r} must be [helper, base]"
                )
    if kind == "positive_part_ratio":
        if rule.get("positive_part") not in _POSITIVE_PARTS:
            problems.append(f"follow {column!r} has an invalid positive_part")
        if rule.get("terms") not in term_sets:
            problems.append(f"follow {column!r} names an unknown term set")
    return problems


def _positive_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


def _helper(name: str) -> str:
    return f"{_HELPER_PREFIX}{name}"


# --- the feed: TY2023 SOI levels and the targets' factors -------------------


def _at(obj: object, *path: str) -> object:
    current: object = obj
    for key in path:
        if current is None:
            return None
        if isinstance(current, Mapping):
            current = current.get(key)
        else:
            current = getattr(current, key, None)
    return current


def _str_at(obj: object, *path: str) -> str:
    value = _at(obj, *path)
    return "" if value is None else str(value)


def _national_soi_facts(
    facts: Sequence[object],
    wanted: set[tuple[str, str]],
    *,
    year: int,
) -> dict[tuple[str, str], tuple[float, str]]:
    """Return each wanted national all-returns SOI value and its record id."""

    found: dict[tuple[str, str], tuple[float, str]] = {}
    for fact in facts:
        source_name = _str_at(fact, "observed_measure", "source_name") or _str_at(
            fact, "source", "source_name"
        )
        if source_name != _SOI_SOURCE_NAME:
            continue
        if _str_at(fact, "geography", "level") != "country":
            continue
        if _str_at(fact, "layout", "groupby_value_id") not in ("all", "total"):
            continue
        measure = _str_at(fact, "observed_measure", "source_measure_id") or _str_at(
            fact, "layout", "measure_id"
        )
        key = (_str_at(fact, "layout", "record_set_id"), measure)
        if key not in wanted:
            continue
        period = _at(fact, "period", "value")
        try:
            if int(str(period)) != year:
                continue
        except ValueError:
            continue
        try:
            value = float(_at(fact, "value"))  # type: ignore[arg-type]
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"The feed's national {key[1]!r} in {key[0]!r} has no numeric value."
            ) from error
        if not math.isfinite(value):
            raise ValueError(
                f"The feed's national {key[1]!r} in {key[0]!r} is not finite."
            )
        record_id = _str_at(fact, "lineage", "source_record_id")
        if key in found and found[key] != (value, record_id):
            raise ValueError(
                f"The feed has two national {key[1]!r} values in {key[0]!r}; the "
                "donor's anchor must be unambiguous."
            )
        found[key] = (value, record_id)
    return found


@dataclass(frozen=True)
class _ResolvedLevels:
    legs: dict[tuple[str, str], tuple[float, dict[str, object]]]
    index_factors: dict[str, float]
    index_lineage: dict[str, object]


def _resolve_levels(
    declaration: UsPufDonorAgingDeclaration,
    facts: Sequence[object],
    *,
    build_year: int,
) -> _ResolvedLevels:
    anchor_year = declaration.anchor_year
    index = declaration.payload["index"]["agi_per_return"]
    index_anchor = index["anchor"]
    wanted: set[tuple[str, str]] = {
        (declaration.record_set_id(index_anchor["record_set"]), index_anchor["amount"]),
        (
            declaration.record_set_id(index_anchor["record_set"]),
            index_anchor["returns"],
        ),
    }
    for _, leg in declaration.anchored_legs():
        record_set = declaration.record_set_id(leg["record_set"])
        wanted.add((record_set, leg["amount"]))
        wanted.add((record_set, leg["returns"]))
    found = _national_soi_facts(facts, wanted, year=anchor_year)
    missing = sorted(wanted - set(found))
    projections = TargetProjectionFactors(facts)
    problems = [
        f"the feed has no national TY{anchor_year} {measure!r} in {record_set!r}"
        for record_set, measure in missing
    ]

    def factor_for(measure: str) -> tuple[float, dict[str, object]] | None:
        projection = projections.for_soi_measure(
            measure, source_period=anchor_year, build_period=build_year
        )
        if projection is None:
            problems.append(
                f"the targets give {measure!r} no factor from {anchor_year} to "
                f"{build_year}"
            )
            return None
        return projection.factor, {
            "factor": projection.factor,
            "income_source": projection.income_source,
            "measure_income_source": projection.measure_income_source,
            "factor_source": projection.factor_source,
        }

    legs: dict[tuple[str, str], tuple[float, dict[str, object]]] = {}
    for group, leg in declaration.anchored_legs():
        record_set = declaration.record_set_id(leg["record_set"])
        amount_key = (record_set, leg["amount"])
        returns_key = (record_set, leg["returns"])
        projection = factor_for(leg["amount"])
        if amount_key not in found or returns_key not in found or projection is None:
            continue
        amount, amount_record = found[amount_key]
        returns, returns_record = found[returns_key]
        if returns <= 0:
            problems.append(f"{returns_key[1]!r} must be above zero")
            continue
        per_return = amount / returns
        if leg["basis"] == "residual" or leg["leg"] != LEG_SIGNED:
            # A sign leg's anchor and a residual's parent leg are magnitudes
            # per carrier (feed losses are positive magnitudes).
            per_return = abs(per_return)
        factor, projection_lineage = projection
        legs[(group, leg["leg"])] = (
            per_return * factor,
            {
                "record_set": record_set,
                "amount": leg["amount"],
                "returns": leg["returns"],
                "period": anchor_year,
                "amount_source_record_id": amount_record,
                "returns_source_record_id": returns_record,
                "projection": projection_lineage,
            },
        )

    index_factors: dict[str, float] = {}
    index_lineage: dict[str, object] = {}
    agi_record_set = declaration.record_set_id(index_anchor["record_set"])
    agi_key = (agi_record_set, index_anchor["amount"])
    agi_returns_key = (agi_record_set, index_anchor["returns"])
    agi_projection = factor_for(index_anchor["amount"])
    if agi_key in found and agi_returns_key in found and agi_projection is not None:
        agi, agi_record = found[agi_key]
        agi_returns, agi_returns_record = found[agi_returns_key]
        agi_factor, agi_projection_lineage = agi_projection
        source_level = index["source_year_level"]
        source_per_return = float(source_level["adjusted_gross_income"]) / float(
            source_level["return_count"]
        )
        build_per_return = agi / agi_returns * agi_factor
        growth = build_per_return / source_per_return
        for name in declaration.payload["carried"]:
            index_factors[name] = growth / declaration.carried_factor(name)
        index_lineage = {
            "basis": "agi_per_return",
            "source_year": declaration.source_year,
            "anchor": {
                "record_set": agi_record_set,
                "amount": index_anchor["amount"],
                "returns": index_anchor["returns"],
                "period": anchor_year,
                "amount_source_record_id": agi_record,
                "returns_source_record_id": agi_returns_record,
                "projection": agi_projection_lineage,
            },
            "growth_from_source_year": growth,
            "carried": {
                name: declaration.carried_factor(name)
                for name in declaration.payload["carried"]
            },
            "factors": dict(index_factors),
        }
    if problems:
        raise ValueError(
            "The US PUF donor aging cannot resolve its anchors: " + "; ".join(problems)
        )
    return _ResolvedLevels(
        legs=legs, index_factors=index_factors, index_lineage=index_lineage
    )


def resolve_us_puf_donor_aging_plan(
    declaration: UsPufDonorAgingDeclaration,
    facts: Iterable[object],
    *,
    build_year: int,
) -> tuple[DonorAgingPlan, dict[str, object]]:
    """Resolve the declaration into the kernel's plan for ``build_year``.

    Returns:
        The plan and the index lineage (AGI per return growth and each
        carried basis's factor).

    Raises:
        ValueError: If the feed lacks an anchor row or the targets give a
            line no factor.
    """

    resolved = _resolve_levels(declaration, tuple(facts), build_year=build_year)
    groups = []
    for group in declaration.groups:
        legs = []
        for leg in group["legs"]:
            basis = leg["basis"]
            if basis == "anchor":
                level, lineage = resolved.legs[(group["name"], leg["leg"])]
                legs.append(AnchorLeg(leg["leg"], level, lineage))
            elif basis == "residual":
                level, lineage = resolved.legs[(group["name"], leg["leg"])]
                legs.append(
                    ResidualLeg(
                        leg["leg"],
                        parent_members=tuple(leg["parent_members"]),
                        parent_leg=leg["parent_leg"],
                        parent_level=level,
                        lineage=lineage,
                    )
                )
            else:
                carried = leg["carried"]
                legs.append(
                    IndexLeg(
                        leg["leg"],
                        resolved.index_factors[carried],
                        {"basis": "agi_per_return", "carried": carried},
                    )
                )
        groups.append(AgingGroup(group["name"], tuple(group["members"]), tuple(legs)))

    helpers = set(declaration.payload["helpers"])
    term_sets = declaration.payload["term_sets"]

    def column(name: str | None) -> str | None:
        if name is None:
            return None
        return _helper(name) if name in helpers else name

    follows: list[FollowRule | ComponentFollowRule | RatioFollowRule] = []
    for rule in declaration.follows:
        note = str(rule.get("note", ""))
        if rule["rule"] == "follow":
            follows.append(FollowRule(rule["column"], rule["base"], note))
        elif rule["rule"] == "components":
            follows.append(
                ComponentFollowRule(
                    rule["column"],
                    tuple((_helper(part), base) for part, base in rule["components"]),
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
        for name, entry in declaration.unaged.items()
    }
    plan = DonorAgingPlan(
        plan_id=declaration.plan_id,
        to_period=int(build_year),
        groups=tuple(groups),
        follows=tuple(follows),
        unaged=unaged,
    )
    return plan, resolved.index_lineage


# --- the TY2015 source: gate fields, rebuild fields and passive parts -------


@dataclass(frozen=True)
class UsPufDonorAging:
    """A resolved aging step for one processed PUF donor and build year.

    Built by :func:`prepare_us_puf_donor_aging`; applied by
    :meth:`apply` inside the donor build, after the E19200 split and before
    any step that reads donor levels.
    """

    declaration: UsPufDonorAgingDeclaration
    plan: DonorAgingPlan
    build_year: int
    processed_tax_unit_ids: np.ndarray
    regular_count: int
    source_year_fields: Mapping[str, np.ndarray]
    helper_values: Mapping[str, np.ndarray]
    index_lineage: Mapping[str, object]

    def apply(
        self,
        tax_unit: pd.DataFrame,
        *,
        columns: Sequence[str],
        donor_build_summary: dict[str, object] | None = None,
    ) -> pd.DataFrame:
        """Gate, rebuild and age ``tax_unit``; return the aged table.

        Args:
            tax_unit: The donor table in processed tax-unit order, with
                ``tax_unit_id``, ``weight`` and every output.
            columns: The donor's outputs. The declaration must name each
                exactly once.
            donor_build_summary: Optional sink for the receipt, under
                :data:`US_PUF_DONOR_AGING_SUMMARY_KEY`.

        Raises:
            ValueError: If the table is not in processed order, or a gate
                check or the rebuild check fails (every failure in one
                error).
            microcosm.build.donor_aging.DonorAgingError: If the kernel
                refuses the plan or the donor.
        """

        ids = pd.to_numeric(tax_unit["tax_unit_id"], errors="raise").to_numpy()
        if len(ids) != len(self.processed_tax_unit_ids) or not np.array_equal(
            ids.astype(np.int64), self.processed_tax_unit_ids
        ):
            raise ValueError(
                "The PUF donor table is not in the processed tax-unit order that "
                "its aging was prepared for."
            )
        gate = self._gate(tax_unit)
        frame = tax_unit.copy()
        rebuild = self._rebuild(frame)
        failures = [
            *(check for check in gate if not check["passed"]),
            *([rebuild] if rebuild and not rebuild["passed"] else []),
        ]
        if failures:
            raise ValueError(
                "The PUF donor does not carry the levels its aging declares: "
                + "; ".join(_failure_text(check) for check in failures)
            )
        if AOTC_TOTAL in self.declaration.unaged:
            # The gate saw the processed deduction alone. Now use the aligned
            # source amounts. The processed E87521 has been scaled up.
            regular = self.regular_count
            fields = self.source_year_fields
            credit = fields["E87521"]
            # Section 222(c)(2)(A) rules out both claims for one student.
            # Treat deduction students as Lifetime Learning students.
            tuition = fields["E87530"] + fields["E03230"]
            for name in ("E87521", "E87530", "E03230"):
                if not np.isfinite(fields[name]).all() or (fields[name] < 0).any():
                    raise ValueError(f"Invalid source education amounts for {name}.")
            # Aggregate replacements have no student evidence. Give them
            # zero. Restore the carried level so the existing index applies.
            padding = (0, len(frame) - regular)
            frame[AOTC_TOTAL] = np.pad(credit, padding)
            frame[LLC_TOTAL] = np.pad(
                tuition, padding
            ) * self.declaration.carried_factor("agi_per_return")
        helper_columns = []
        for name, values in self.helper_values.items():
            frame[_helper(name)] = values
            helper_columns.append(_helper(name))
        if _SELF_EMPLOYMENT_QUALIFIED in self.declaration.payload["helpers"]:
            flags = np.zeros(len(frame), dtype=bool)
            for flag in _SELF_EMPLOYMENT_FLAGS:
                flags |= pd.to_numeric(frame[flag], errors="raise").to_numpy() != 0
            frame[_helper(_SELF_EMPLOYMENT_QUALIFIED)] = flags.astype(np.float64)
            helper_columns.append(_helper(_SELF_EMPLOYMENT_QUALIFIED))
        # Each regular record stands for one return. The synthetic records
        # that replace the PUF's aggregate rows age with them, but do not
        # count toward the receipt's disclosure floor.
        aged, receipt = age_donor(
            frame,
            weights=pd.to_numeric(frame["weight"], errors="raise").to_numpy(),
            plan=self.plan,
            columns=columns,
            disclosure_records=np.arange(len(frame)) < self.regular_count,
            # Placement drops some returns' tuition and the finished file shows
            # the rest, so the donors' level could give one return away.
            withheld_columns=[
                column for column in EDUCATION_TOTALS if column in columns
            ],
        )
        aged = aged.drop(columns=helper_columns)
        if donor_build_summary is not None:
            donor_build_summary[US_PUF_DONOR_AGING_SUMMARY_KEY] = {
                **receipt,
                "declaration": US_PUF_DONOR_AGING_RESOURCE,
                "source_year": self.declaration.source_year,
                "anchor_year": self.declaration.anchor_year,
                "index": dict(self.index_lineage),
                "gate": gate,
                "rebuild": rebuild,
            }
        return aged

    def _gate(self, tax_unit: pd.DataFrame) -> list[dict[str, object]]:
        payload = self.declaration.payload["gate"]
        regular = slice(0, self.regular_count)
        results: list[dict[str, object]] = []
        for group, leg in self.declaration.gated_legs():
            carried = leg["carried"]
            factor = self.declaration.carried_factor(carried)
            for check in leg["gate"]:
                observed = np.sum(
                    [
                        pd.to_numeric(tax_unit[column], errors="raise").to_numpy(
                            dtype=np.float64
                        )[regular]
                        for column in check["columns"]
                    ],
                    axis=0,
                )
                raw = self.source_year_fields[check["field"]]
                results.append(
                    _match_check(
                        observed,
                        raw * factor,
                        considered=(raw != 0) | (observed != 0),
                        rtol=float(check.get("rtol", payload["rtol"])),
                        min_share=float(
                            check.get("min_match_share", payload["min_match_share"])
                        ),
                        identity={
                            "group": group,
                            "leg": leg["leg"],
                            "columns": list(check["columns"]),
                            "field": check["field"],
                            "carried": carried,
                        },
                    )
                )
        return results

    def _rebuild(self, frame: pd.DataFrame) -> dict[str, object] | None:
        rules = [rule for rule in self.declaration.follows if rule.get("rebuild")]
        if not rules:
            return None
        (rule,) = rules
        column = rule["column"]
        regular = slice(0, self.regular_count)
        fields = self.source_year_fields
        gross_se = (fields["E30400"] + fields["E30500"]) / _SE_DEDUCTION_FACTOR
        activity = (
            fields["E25940"] + fields["E25980"] - fields["E25920"] - fields["E25960"]
        ) != 0
        processed_schedule_c = np.sum(
            [
                pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=np.float64)[
                    regular
                ]
                for name in _PROCESSED_SCHEDULE_C_COLUMNS
            ],
            axis=0,
        )
        processed_schedule_f = pd.to_numeric(
            frame[_PROCESSED_SCHEDULE_F_COLUMN], errors="raise"
        ).to_numpy(dtype=np.float64)[regular]
        observed = pd.to_numeric(frame[column], errors="raise").to_numpy(
            dtype=np.float64
        )
        archived = np.where(
            activity, gross_se - (processed_schedule_c + processed_schedule_f), 0.0
        )
        result = _match_check(
            observed[regular],
            archived,
            considered=(archived != 0) | (observed[regular] != 0),
            rtol=_REBUILD_CHECK_RTOL,
            min_share=_REBUILD_CHECK_MIN_SHARE,
            scale=np.abs(gross_se)
            + np.abs(processed_schedule_c)
            + np.abs(processed_schedule_f),
            identity={
                "rebuild": rule["rebuild"],
                "column": column,
                "fields": list(_REBUILD_FIELDS),
                "check": (
                    "the processed column is the archived rule over the processed "
                    "Schedule C and the TY2015 fields"
                ),
            },
        )
        if result["passed"]:
            rebuilt = observed.copy()
            rebuilt[regular] = np.where(
                activity,
                gross_se - (fields[_SCHEDULE_C_FIELD] + fields[_SCHEDULE_F_FIELD]),
                0.0,
            )
            frame[column] = rebuilt
            result["synthetic_records"] = "processed value kept"
        return result


def _match_check(
    observed: np.ndarray,
    expected: np.ndarray,
    *,
    considered: np.ndarray,
    rtol: float,
    min_share: float,
    identity: Mapping[str, object],
    scale: np.ndarray | None = None,
) -> dict[str, object]:
    scale = np.abs(expected) if scale is None else scale
    matched = np.abs(observed - expected) <= rtol * np.maximum(1.0, scale)
    records = int(considered.sum())
    share = float(matched[considered].mean()) if records else None
    return {
        **identity,
        "records": band_record_count(records),
        "match_share": None if share is None else round(share, 6),
        "min_match_share": min_share,
        "rtol": rtol,
        "passed": share is None or share >= min_share,
    }


def _failure_text(check: Mapping[str, object]) -> str:
    label = check.get("columns") or check.get("column")
    return (
        f"{label} against {check.get('field') or check.get('rebuild')} matches "
        f"{check['match_share']} of {check['records']} records "
        f"(needs {check['min_match_share']})"
    )


def _source_frame(
    source: str | Path | pd.DataFrame | Mapping[str, Sequence[Any]],
    fields: Sequence[str],
) -> pd.DataFrame:
    wanted = {
        "RECID",
        "MARS",
        "S006",
        *fields,
        *PUF_SOURCE_YEAR_SCHEDULE_E_REQUIRED_COLUMNS,
    }
    if isinstance(source, (str, Path)):
        frame = pd.read_csv(Path(source), usecols=lambda name: name in wanted)
    else:
        frame = pd.DataFrame(source).copy()
    missing = sorted(wanted - set(frame.columns))
    if missing:
        raise ValueError(f"TY2015 PUF source is missing column(s): {missing}.")
    frame = frame.loc[:, sorted(wanted)].copy()
    for column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.isna().any().any():
        raise ValueError(
            "TY2015 PUF source fields for the donor aging must be numeric."
        )
    return frame


def prepare_us_puf_donor_aging(
    *,
    facts: Iterable[object],
    build_year: int,
    arrays: Mapping[str, Sequence[Any]],
    source_year_puf_csv: str | Path | pd.DataFrame | Mapping[str, Sequence[Any]],
    declaration: UsPufDonorAgingDeclaration | None = None,
) -> UsPufDonorAging:
    """Resolve the donor's aging for ``build_year`` from the feed and the source.

    Args:
        facts: The consumer feed's facts: the TY2023 SOI rows and the CBO
            series that age the targets.
        build_year: The year the donor ages to.
        arrays: The processed PUF arrays (``tax_unit_id``,
            ``household_weight``, ``person_tax_unit_id`` and
            ``partnership_s_corp_income``).
        source_year_puf_csv: The pinned TY2015 PUF CSV, or a table with its
            columns.
        declaration: The declaration; the packaged one by default.

    Raises:
        ValueError: If the feed cannot resolve an anchor, or the source does
            not align to the processed tax units.
    """

    declaration = declaration or load_us_puf_donor_aging_declaration()
    plan, index_lineage = resolve_us_puf_donor_aging_plan(
        declaration, facts, build_year=int(build_year)
    )
    source = _source_frame(source_year_puf_csv, declaration.source_fields())
    ids = arrays["tax_unit_id"]
    weights = arrays["household_weight"]
    layout = source_year_puf_layout(
        source,
        processed_tax_unit_ids=ids,
        processed_tax_unit_weights=weights,
    )
    regular_count = len(layout.regular)
    fields = {
        field: layout.regular[field].to_numpy(dtype=np.float64)
        for field in declaration.source_fields()
    }
    helpers = set(declaration.payload["helpers"])
    helper_values: dict[str, np.ndarray] = {}
    processed_partnership_s_corp = processed_puf_tax_unit_partnership_s_corp_income(
        arrays
    )
    if helpers & {_PASSIVE_PARTNERSHIP, _PASSIVE_S_CORPORATION}:
        aligned = source_year_puf_partnership_s_corp_income(
            source,
            processed_tax_unit_ids=ids,
            processed_tax_unit_weights=weights,
            processed_nonpassive_partnership_s_corp_income=processed_partnership_s_corp,
            passive_parts=True,
        )
        for part in SCHEDULE_E_PASSIVE_PARTS:
            if part in helpers:
                helper_values[part] = aligned[part]
    if _PROCESSED_PARTNERSHIP_S_CORP in helpers:
        helper_values[_PROCESSED_PARTNERSHIP_S_CORP] = processed_partnership_s_corp
    return UsPufDonorAging(
        declaration=declaration,
        plan=plan,
        build_year=int(build_year),
        processed_tax_unit_ids=np.asarray(ids).astype(np.int64),
        regular_count=regular_count,
        source_year_fields=fields,
        helper_values=helper_values,
        index_lineage=index_lineage,
    )

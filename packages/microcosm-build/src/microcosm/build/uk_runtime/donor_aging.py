"""The UK's declared donor aging on the shared kernel.

Every UK imputation donor reaches the build's calendar-2024 price basis once,
before any step reads its levels, through :func:`age_uk_donor`. A stage
declares an ``age_donor_columns`` operation that names its plan in the
committed ``uk/donor_aging.json``. The plan groups the donor's columns by the
index that moves them, declares the columns that follow others, and names
every column left unaged with a kind and a reason. The shared reader
(:mod:`microcosm.build.donor_aging_declaration`) reads the plan, this module
resolves each leg's factor, and the shared kernel
(:func:`microcosm.build.donor_aging.age_donor`) ages the donor and refuses
one whose columns the plan does not declare exactly.

A leg takes its factor from one basis:

* ``engine_parameter``: the ratio of an index that the installed
  policyengine-uk carries, between the donor's placement and the plan's
  destination. The factor stays in step with the engine's own later uprating.
* ``engine_variable``: the same, for the index that the engine uprates the
  named variables by (``Variable.uprating``). Every named variable must name
  the same index, so a change to the engine's mapping stops the build.
* ``vendored_litre_proxy``: road fuel's publisher outturn, the DESNZ annual
  pump-price ratio times the HMRC fiscal-year litres ratio over the ONS
  population ratio (María's ruling of 2026-09-14; the engine's litre-proxy
  index is recorded beside it, not applied).
* ``vendored_ratio``: one vendored concept's value at two fiscal starts.
* ``plan_group``: the factor of a group of another plan, resolved there, for
  donor columns whose recipient copies that other plan's donor aged.

A placement says when the donor's values were measured. ``calendar_year``
reads the index's level for that year. ``fiscal_years`` places each
April-to-March year on the calendar-year index at three quarters of its
starting year and one quarter of the next (microcosm#1113), and a survey
round over several such years takes their mean. The destination is the
plan's ``to_period`` unless a leg declares its own ``to`` placement.

An index level is read from the engine only where the engine's own growth
for the next year confirms it. Where the next year's level over this year's
does not match one plus that growth, this year's entry is a placeholder that
the engine fills back before its series starts (house prices and GDP per head
hold 1.0 before 2021), and the level is the next year's over one plus that
growth. A series without a growth series stops the build.

A plan may also declare a ``recipient_deflation`` (:func:`resolve_recipient_deflation`)
for a predictor whose donor amount no one factor can age: one amount of
several parts that the engine ages on different indices, as WAS records
interest and dividends together. The donor holds the column, and the
recipient reads it as the engine's parts instead, each part taken back to
the donor's placement by its own index, so the pair meets on the donor's
terms with each recipient's own mix of parts.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.country_spec import country_resource
from microcosm.build.donor_aging import (
    LEG_SIGNED,
    AnchorLeg,
    ComponentFollowRule,
    DonorAgingError,
    DonorAgingPlan,
    FollowRule,
    IndexLeg,
    ResidualLeg,
    age_donor,
)
from microcosm.build.donor_aging_declaration import (
    drop_helper_columns,
    helper_column,
    read_donor_aging_plan,
)
from microcosm.build.source_manifest import SourceStageSpec
from microcosm.build.uk_runtime.ledger_fact_vendoring import vendored_rows

__all__ = [
    "AGE_DONOR_COLUMNS_KIND",
    "BASIS_ENGINE_PARAMETER",
    "BASIS_ENGINE_VARIABLE",
    "BASIS_PLAN_GROUP",
    "BASIS_VENDORED_LITRE_PROXY",
    "BASIS_VENDORED_RATIO",
    "INDEX_GROWTH_TOLERANCE",
    "RECIPIENT_DEFLATION_KEY",
    "UK_DONOR_AGING_RESOURCE",
    "UK_DONOR_AGING_UNAGED_KINDS",
    "UK_FISCAL_YEAR_CALENDAR_WEIGHTS",
    "EngineIndices",
    "ParameterReader",
    "RecipientDeflation",
    "RecipientDeflationPart",
    "age_uk_donor",
    "declared_plan_name",
    "donor_aging_columns_view",
    "donor_aging_operation",
    "engine_indices",
    "engine_indices_from",
    "engine_parameter_reader",
    "plan_column_factor_ranges",
    "plan_column_factors",
    "plan_declaration",
    "resolve_recipient_deflation",
    "resolve_uk_donor_aging_plan",
    "uk_donor_aging_declaration",
]

AGE_DONOR_COLUMNS_KIND = "age_donor_columns"
UK_DONOR_AGING_RESOURCE = "donor_aging.json"
BASIS_ENGINE_PARAMETER = "engine_parameter"
BASIS_ENGINE_VARIABLE = "engine_variable"
BASIS_VENDORED_LITRE_PROXY = "vendored_litre_proxy"
BASIS_VENDORED_RATIO = "vendored_ratio"
BASIS_PLAN_GROUP = "plan_group"
_INDEX_BASES = (BASIS_ENGINE_PARAMETER, BASIS_ENGINE_VARIABLE)
#: The plan key of a held predictor that the recipient reads in engine parts,
#: each taken back to the donor's placement by its own index.
RECIPIENT_DEFLATION_KEY = "recipient_deflation"
#: ``structural``: not an amount of money (a count, flag, code, category or
#: fraction). ``replaced``: a later step sets the column's level for the
#: build year. ``held``: an amount left at its donor level, for the reason
#: given.
UK_DONOR_AGING_UNAGED_KINDS = ("structural", "replaced", "held")
#: Where an April-to-March year sits on a calendar-year index: three quarters
#: in its starting year and one in the next.
UK_FISCAL_YEAR_CALENDAR_WEIGHTS = (0.75, 0.25)
#: How far an index step may sit from one plus the engine's own growth for
#: that year and still confirm the level (the engine builds each index from
#: its growth series; a back-filled placeholder misses by the whole growth).
INDEX_GROWTH_TOLERANCE = 1e-4
#: How many years back a level may be cast from the first confirmed one.
_MAX_BACKCAST_YEARS = 3

#: Reads an engine parameter at a year's January-first instant.
ParameterReader = Callable[[str, int], float]


def engine_parameter_reader(system: Any | None = None) -> ParameterReader:
    """Read a parameter path at a January-first instant from ``system``, by
    default the installed engine's."""

    if system is None:
        from policyengine_uk import CountryTaxBenefitSystem

        system = CountryTaxBenefitSystem()

    def read(path: str, year: int) -> float:
        node = system.parameters(f"{int(year)}-01-01")
        try:
            for part in path.split("."):
                node = getattr(node, part)
        except AttributeError as error:
            raise ValueError(f"Missing engine parameter {path!r}.") from error
        return float(node)

    return read


@dataclass(frozen=True)
class EngineIndices:
    """The engine's index levels and the index each variable is uprated by."""

    read: ParameterReader
    variable_index: Callable[[str], str | None]

    def level(self, path: str, year: int) -> tuple[float, dict[str, Any]]:
        """Return the index's level for ``year`` and how it was read."""

        growth_path = _growth_path(path)
        entry = self.read(path, year)
        for step in range(_MAX_BACKCAST_YEARS + 1):
            current = year + step
            value = self.read(path, current)
            following = self.read(path, current + 1)
            growth = self.read(growth_path, current + 1)
            _require_positive(path, value, following)
            if abs(following / value - (1.0 + growth)) > INDEX_GROWTH_TOLERANCE:
                continue
            if step == 0:
                return value, {"level": value}
            level = value
            growths = {}
            for back in range(current, year, -1):
                back_growth = self.read(growth_path, back)
                if not np.isfinite(back_growth) or back_growth <= -1.0:
                    raise DonorAgingError(
                        f"Engine growth {growth_path!r} at {back} cannot cast "
                        f"{path!r} back."
                    )
                level = level / (1.0 + back_growth)
                growths[str(back)] = back_growth
            return level, {
                "level": level,
                "placeholder_entry": entry,
                "cast_back_from": current,
                "growth": growths,
            }
        raise DonorAgingError(
            f"Engine index {path!r} at {year}: no level within "
            f"{_MAX_BACKCAST_YEARS} years matches the engine's own growth "
            f"({growth_path!r}); the level cannot be read. Bring it to the UK "
            "build's lead."
        )


def engine_indices_from(system: Any) -> EngineIndices:
    """A tax-benefit system's index levels and variable indices.

    A variable whose ``uprating`` is not a parameter path (absent, blank or a
    callable) names no index.
    """

    def variable_index(name: str) -> str | None:
        variable = system.variables.get(name)
        if variable is None:
            raise DonorAgingError(f"The engine has no variable {name!r}.")
        path = getattr(variable, "uprating", None)
        return path if isinstance(path, str) and path else None

    return EngineIndices(
        read=engine_parameter_reader(system), variable_index=variable_index
    )


@lru_cache(maxsize=1)
def engine_indices() -> EngineIndices:
    """The installed engine's index levels and variable indices."""

    from policyengine_uk import CountryTaxBenefitSystem

    return engine_indices_from(CountryTaxBenefitSystem())


@lru_cache(maxsize=1)
def uk_donor_aging_declaration() -> Mapping[str, Any]:
    """The committed UK donor-aging declaration (``uk/donor_aging.json``)."""

    resource = country_resource("uk", UK_DONOR_AGING_RESOURCE)
    return json.loads(resource.read_text(encoding="utf-8"))


def donor_aging_operation(stage: SourceStageSpec) -> Mapping[str, Any] | None:
    """The stage's declared ``age_donor_columns`` parameters, if any."""

    for operation in stage.operations:
        if operation.kind == AGE_DONOR_COLUMNS_KIND:
            parameters = dict(operation.parameters)
            if parameters.get("spec") != UK_DONOR_AGING_RESOURCE:
                raise DonorAgingError(
                    f"{stage.stage}: {AGE_DONOR_COLUMNS_KIND} must name "
                    f"{UK_DONOR_AGING_RESOURCE!r}, not {parameters.get('spec')!r}."
                )
            return parameters
    return None


def declared_plan_name(stage: SourceStageSpec) -> str | None:
    """The plan that the stage's ``age_donor_columns`` operation names."""

    operation = donor_aging_operation(stage)
    return None if operation is None else str(operation["plan"])


def plan_declaration(
    name: str, declaration: Mapping[str, Any] | None = None
) -> Mapping[str, Any]:
    """One plan of the declaration, refused if it is not declared."""

    declaration = uk_donor_aging_declaration() if declaration is None else declaration
    plans = declaration.get("plans", {})
    if name not in plans:
        raise DonorAgingError(
            f"{UK_DONOR_AGING_RESOURCE} declares no plan {name!r}; declared "
            f"{sorted(plans)}."
        )
    return plans[name]


def resolve_uk_donor_aging_plan(
    name: str,
    *,
    indices: EngineIndices | None = None,
    declaration: Mapping[str, Any] | None = None,
    alternates: Collection[str] = (),
) -> DonorAgingPlan:
    """Resolve the named plan's legs into a kernel plan.

    ``alternates`` names groups that take their leg's declared ``alternate``
    basis instead (a run-time choice that the plan declares, such as a
    column that an earlier step could not rebase).
    """

    declaration = uk_donor_aging_declaration() if declaration is None else declaration
    plan = plan_declaration(name, declaration)
    to_period = int(declaration["to_period"])
    unknown = sorted(set(alternates) - {group["name"] for group in plan["groups"]})
    if unknown:
        raise DonorAgingError(f"Plan {name!r} has no group(s) {unknown}.")
    state = {"indices": indices}

    def lazy_indices() -> EngineIndices:
        if state["indices"] is None:
            state["indices"] = engine_indices()
        return state["indices"]

    def resolve(
        group: str, leg: Mapping[str, Any]
    ) -> AnchorLeg | IndexLeg | ResidualLeg:
        if group in alternates:
            if "alternate" not in leg:
                raise DonorAgingError(
                    f"Plan {name!r} group {group!r} declares no alternate leg."
                )
            leg = {"leg": leg["leg"], **leg["alternate"]}
        return _resolve_leg(
            name,
            group,
            leg,
            default_from=plan.get("from"),
            to_period=to_period,
            indices=lazy_indices,
            declaration=declaration,
        )

    return read_donor_aging_plan(
        plan,
        plan_id=f"uk:{name}",
        to_period=to_period,
        resolve_leg=resolve,
        unaged_kinds=UK_DONOR_AGING_UNAGED_KINDS,
    )


def age_uk_donor(
    frame: pd.DataFrame,
    *,
    plan: str | DonorAgingPlan,
    weights: Sequence[float] | np.ndarray,
    columns: Sequence[str],
    helpers: Mapping[str, Sequence[float] | np.ndarray | pd.Series] | None = None,
    indices: EngineIndices | None = None,
    disclosure_records: Sequence[bool] | np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Age ``columns`` of a UK donor by its plan; return the donor and receipt.

    ``helpers`` gives the values of the helper columns that the plan's follow
    rules read, by helper name. They are added for the aging and dropped
    after it. The receipt is the kernel's, with each group's factor lineage.
    """

    resolved = (
        plan
        if isinstance(plan, DonorAgingPlan)
        else resolve_uk_donor_aging_plan(plan, indices=indices)
    )
    table = frame
    if helpers:
        table = frame.copy()
        for name, values in helpers.items():
            table[helper_column(name)] = np.asarray(values, dtype=np.float64)
    aged, receipt = age_donor(
        table,
        weights=weights,
        plan=resolved,
        columns=columns,
        disclosure_records=disclosure_records,
    )
    receipt["lineage"] = {
        group.name: {leg.leg: dict(leg.lineage) for leg in group.legs}
        for group in resolved.groups
    }
    return drop_helper_columns(aged), receipt


def plan_column_factor_ranges(
    plan: DonorAgingPlan,
) -> dict[str, tuple[float, float]]:
    """Each aged column's smallest and largest factor, in a plan of single-leg
    index groups.

    A member column has its group's one factor. A follow rule's column takes
    the smallest and largest among its bases, between which its own factor
    lies where its parts share one sign, so a bound moved by them stays
    outward. Unaged columns are left out.
    """

    factors: dict[str, tuple[float, float]] = {}
    for group in plan.groups:
        if len(group.legs) != 1 or not isinstance(group.legs[0], IndexLeg):
            raise DonorAgingError(
                f"Plan {plan.plan_id!r} group {group.name!r} is not one index leg."
            )
        factor = float(group.legs[0].factor)
        for member in group.members:
            factors[member] = (factor, factor)
    for rule in plan.follows:
        if isinstance(rule, FollowRule):
            bases = [rule.base]
        elif isinstance(rule, ComponentFollowRule):
            bases = [base for _, base in rule.components]
        else:
            bases = [base for term in rule.terms for base in term.bases]
        factors[rule.column] = (
            min(factors[base][0] for base in bases),
            max(factors[base][1] for base in bases),
        )
    return factors


def plan_column_factors(plan: DonorAgingPlan) -> dict[str, float]:
    """Each aged column's factor, a follow rule's the largest of its bases'.

    See :func:`plan_column_factor_ranges`; unaged columns are left out.
    """

    return {
        column: high for column, (_, high) in plan_column_factor_ranges(plan).items()
    }


def donor_aging_columns_view(stage: SourceStageSpec) -> dict[str, Any] | None:
    """The stage's declared legs by member column, with the plan's periods.

    For readers that need a column's declared basis (LCFS's road-fuel audit
    reads the litre-proxy resource and concepts): ``{"to_period",
    "columns": {member: leg}}``, each leg its group's single declared leg.
    """

    name = declared_plan_name(stage)
    if name is None:
        return None
    declaration = uk_donor_aging_declaration()
    plan = plan_declaration(name, declaration)
    columns: dict[str, Mapping[str, Any]] = {}
    for group in plan["groups"]:
        if len(group["legs"]) != 1:
            raise DonorAgingError(
                f"Plan {name!r} group {group['name']!r} has more than one leg."
            )
        for member in group["members"]:
            columns[member] = dict(group["legs"][0])
    return {"to_period": int(declaration["to_period"]), "columns": columns}


@dataclass(frozen=True)
class RecipientDeflationPart:
    """Engine variables that one index takes back to the donor's placement."""

    name: str
    variables: tuple[str, ...]
    factor: float
    lineage: Mapping[str, Any]


@dataclass(frozen=True)
class RecipientDeflation:
    """A held donor predictor's recipient side, read in parts and deflated.

    The donor keeps ``column`` at its own levels, declared ``held``. The
    recipient reads the engine's ``total`` as its parts' variables, and each
    part is divided by the factor that its index moves from the donor's
    placement to the plan's destination, so that donor and recipient meet on
    the donor's terms, each recipient with its own mix of parts.
    """

    plan: str
    column: str
    total: str
    parts: tuple[RecipientDeflationPart, ...]

    @property
    def variables(self) -> tuple[str, ...]:
        """Every part's engine variables, in declared order."""

        return tuple(variable for part in self.parts for variable in part.variables)

    def deflate(self, values: Mapping[str, Any]) -> np.ndarray:
        """The parts' sum on the donor's terms, each part over its factor."""

        total: np.ndarray | None = None
        for part in self.parts:
            for variable in part.variables:
                deflated = np.asarray(values[variable], dtype=np.float64) / part.factor
                total = deflated if total is None else total + deflated
        assert total is not None
        return total

    def evidence(self) -> dict[str, Any]:
        """The parts, their factors and how each factor was read."""

        return {
            "plan": self.plan,
            "column": self.column,
            "total": self.total,
            "parts": {
                part.name: {
                    "variables": list(part.variables),
                    "factor": part.factor,
                    "lineage": dict(part.lineage),
                }
                for part in self.parts
            },
        }


def resolve_recipient_deflation(
    name: str,
    *,
    indices: EngineIndices | None = None,
    declaration: Mapping[str, Any] | None = None,
) -> RecipientDeflation:
    """Resolve the named plan's ``recipient_deflation``; refused if absent.

    Each part takes the factor that a donor leg on its basis would take, from
    the plan's placement to its destination. The deflated column must be one
    the plan holds, each part must name an engine index basis and its own
    variables, and no variable may sit in two parts.
    """

    declaration = uk_donor_aging_declaration() if declaration is None else declaration
    plan = plan_declaration(name, declaration)
    spec = plan.get(RECIPIENT_DEFLATION_KEY)
    if not isinstance(spec, Mapping):
        raise DonorAgingError(f"Plan {name!r} declares no {RECIPIENT_DEFLATION_KEY}.")
    column, total, parts = spec.get("column"), spec.get("total"), spec.get("parts")
    if not isinstance(column, str) or not column:
        raise DonorAgingError(f"Plan {name!r}: the deflation needs a column.")
    if not isinstance(total, str) or not total:
        raise DonorAgingError(
            f"Plan {name!r}: the deflation of {column!r} needs the engine total "
            "that its parts make up."
        )
    held = plan.get("unaged", {}).get(column)
    if not isinstance(held, Mapping) or held.get("kind") != "held":
        raise DonorAgingError(
            f"Plan {name!r} deflates {column!r} on the recipient, so the donor "
            "must hold it (unaged, kind 'held')."
        )
    if not isinstance(parts, Sequence) or isinstance(parts, str) or not parts:
        raise DonorAgingError(f"Plan {name!r}: the deflation needs a list of parts.")
    to_period = int(declaration["to_period"])
    state = {"indices": indices}

    def lazy_indices() -> EngineIndices:
        if state["indices"] is None:
            state["indices"] = engine_indices()
        return state["indices"]

    resolved: list[RecipientDeflationPart] = []
    seen_names: set[str] = set()
    seen_variables: set[str] = set()
    for part in parts:
        part_name = part.get("name") if isinstance(part, Mapping) else None
        variables = part.get("variables") if isinstance(part, Mapping) else None
        if not isinstance(part_name, str) or not part_name or part_name in seen_names:
            raise DonorAgingError(
                f"Plan {name!r}: each deflation part needs its own name."
            )
        if (
            not isinstance(variables, Sequence)
            or isinstance(variables, str)
            or not variables
            or not all(isinstance(variable, str) and variable for variable in variables)
        ):
            raise DonorAgingError(
                f"Plan {name!r} part {part_name!r} needs a list of engine variables."
            )
        repeated = sorted(seen_variables & set(variables))
        if repeated or len(set(variables)) != len(variables):
            raise DonorAgingError(
                f"Plan {name!r} part {part_name!r} repeats variables "
                f"{repeated or list(variables)}."
            )
        if part.get("basis") not in _INDEX_BASES:
            raise DonorAgingError(
                f"Plan {name!r} part {part_name!r} must take an engine index "
                f"({list(_INDEX_BASES)}), not {part.get('basis')!r}."
            )
        leg = {key: value for key, value in part.items() if key not in ("name", "note")}
        index_leg = _resolve_leg(
            name,
            f"{RECIPIENT_DEFLATION_KEY}:{part_name}",
            {**leg, "leg": LEG_SIGNED},
            default_from=plan.get("from"),
            to_period=to_period,
            indices=lazy_indices,
            declaration=declaration,
        )
        seen_names.add(part_name)
        seen_variables.update(variables)
        resolved.append(
            RecipientDeflationPart(
                name=part_name,
                variables=tuple(variables),
                factor=float(index_leg.factor),
                lineage=dict(index_leg.lineage),
            )
        )
    return RecipientDeflation(
        plan=name, column=column, total=total, parts=tuple(resolved)
    )


def _resolve_leg(
    plan: str,
    group: str,
    leg: Mapping[str, Any],
    *,
    default_from: Mapping[str, Any] | None,
    to_period: int,
    indices: Callable[[], EngineIndices],
    declaration: Mapping[str, Any],
    seen: tuple[str, ...] = (),
) -> IndexLeg:
    basis = leg.get("basis")
    if basis == BASIS_PLAN_GROUP:
        return _plan_group_leg(
            plan,
            group,
            leg,
            to_period=to_period,
            indices=indices,
            declaration=declaration,
            seen=seen,
        )
    placement = leg.get("from", default_from)
    if placement is None:
        raise DonorAgingError(f"Plan {plan!r} group {group!r} declares no placement.")
    destination = leg.get("to", {"calendar_year": to_period})
    lineage: dict[str, Any] = {"basis": basis}
    if basis in _INDEX_BASES:
        if basis == BASIS_ENGINE_PARAMETER:
            path = str(leg["parameter_path"])
            lineage["parameter_path"] = path
        else:
            path = _variable_index(plan, group, leg, indices())
            lineage.update({"variables": list(leg["variables"]), "index": path})
        before, from_detail = _placed_level(path, placement, indices())
        after, to_detail = _placed_level(path, destination, indices())
        factor = after / before
        lineage.update({"from": from_detail, "to": to_detail})
    elif basis == BASIS_VENDORED_LITRE_PROXY:
        from_year = _calendar_year(plan, group, placement)
        to_year = _calendar_year(plan, group, destination)
        factor, detail = _litre_proxy_factor(leg, from_year, to_year)
        lineage.update(detail)
        audit_path = leg.get("audit_parameter_path")
        if audit_path:
            lineage["engine_audit"] = _engine_index_audit(
                indices().read, str(audit_path), from_year, to_year, factor
            )
    elif basis == BASIS_VENDORED_RATIO:
        factor, detail = _vendored_ratio_factor(leg)
        lineage.update(detail)
    else:
        raise DonorAgingError(
            f"Plan {plan!r} group {group!r} has unknown basis {basis!r}."
        )
    if not np.isfinite(factor) or factor <= 0.0:
        raise DonorAgingError(
            f"Plan {plan!r} group {group!r} factor {factor!r} is not positive."
        )
    lineage["factor"] = float(factor)
    return IndexLeg(str(leg["leg"]), float(factor), lineage)


def _plan_group_leg(
    plan: str,
    group: str,
    leg: Mapping[str, Any],
    *,
    to_period: int,
    indices: Callable[[], EngineIndices],
    declaration: Mapping[str, Any],
    seen: tuple[str, ...],
) -> IndexLeg:
    """The leg of another plan's group, resolved in that plan."""

    target_plan, target_group = str(leg["plan"]), str(leg["group"])
    key = f"{target_plan}/{target_group}"
    if key in seen or target_plan == plan:
        raise DonorAgingError(
            f"Plan {plan!r} group {group!r} refers in a cycle to {key!r}."
        )
    other = plan_declaration(target_plan, declaration)
    groups = [g for g in other["groups"] if g["name"] == target_group]
    if len(groups) != 1 or len(groups[0]["legs"]) != 1:
        raise DonorAgingError(
            f"Plan {plan!r} group {group!r} refers to {key!r}, which is not one "
            "group with one leg."
        )
    target_leg = groups[0]["legs"][0]
    if target_leg["leg"] != leg["leg"]:
        raise DonorAgingError(
            f"Plan {plan!r} group {group!r} declares a {leg['leg']} leg; {key!r} "
            f"has a {target_leg['leg']} one."
        )
    resolved = _resolve_leg(
        target_plan,
        target_group,
        target_leg,
        default_from=other.get("from"),
        to_period=to_period,
        indices=indices,
        declaration=declaration,
        seen=(*seen, key),
    )
    lineage = {
        "basis": BASIS_PLAN_GROUP,
        "plan": target_plan,
        "group": target_group,
        "resolved": dict(resolved.lineage),
        "factor": resolved.factor,
    }
    return IndexLeg(str(leg["leg"]), resolved.factor, lineage)


def _variable_index(
    plan: str, group: str, leg: Mapping[str, Any], indices: EngineIndices
) -> str:
    variables = leg.get("variables")
    if not variables or isinstance(variables, str):
        raise DonorAgingError(
            f"Plan {plan!r} group {group!r} needs the engine variables whose "
            "index it takes."
        )
    paths = {variable: indices.variable_index(str(variable)) for variable in variables}
    named = set(paths.values())
    if len(named) != 1 or None in named:
        raise DonorAgingError(
            f"Plan {plan!r} group {group!r}: the engine uprates its variables by "
            f"{paths}; they must name one index. Bring the change to the UK "
            "build's lead."
        )
    return named.pop()


def _placed_level(
    path: str, placement: Mapping[str, Any], indices: EngineIndices
) -> tuple[float, dict[str, Any]]:
    """An index's level at a placement, and how it was read."""

    if set(placement) == {"calendar_year"}:
        year = int(placement["calendar_year"])
        level, detail = indices.level(path, year)
        return level, {
            "calendar_year": year,
            "levels": {str(year): detail},
            "level": level,
        }
    if set(placement) == {"fiscal_years"}:
        years = [int(year) for year in placement["fiscal_years"]]
        if not years or len(set(years)) != len(years):
            raise DonorAgingError(f"Placement {placement!r} needs distinct years.")
        start_weight, next_weight = UK_FISCAL_YEAR_CALENDAR_WEIGHTS
        levels: dict[str, Any] = {}
        bases = []
        for year in years:
            for calendar in (year, year + 1):
                if str(calendar) not in levels:
                    levels[str(calendar)] = indices.level(path, calendar)
            bases.append(
                start_weight * levels[str(year)][0]
                + next_weight * levels[str(year + 1)][0]
            )
        level = sum(bases) / len(bases)
        return level, {
            "fiscal_years": years,
            "fiscal_year_bridge": {
                "start_year_weight": start_weight,
                "next_year_weight": next_weight,
            },
            "levels": {year: detail for year, (_, detail) in levels.items()},
            "level": level,
        }
    raise DonorAgingError(
        f"Placement {placement!r} must be {{'calendar_year': year}} or "
        "{'fiscal_years': [years]}."
    )


def _calendar_year(plan: str, group: str, placement: Mapping[str, Any]) -> int:
    if set(placement) != {"calendar_year"}:
        raise DonorAgingError(
            f"Plan {plan!r} group {group!r}: a vendored basis reads calendar "
            f"years; got {placement!r}."
        )
    return int(placement["calendar_year"])


def _growth_path(path: str) -> str:
    marker = ".indices."
    if marker not in path:
        raise DonorAgingError(
            f"{path!r} is not an engine index (gov.economic_assumptions.indices.*), "
            "so its growth cannot confirm its levels."
        )
    return path.replace(marker, ".yoy_growth.", 1)


def _litre_proxy_factor(
    spec: Mapping[str, Any], from_period: int, to_period: int
) -> tuple[float, dict[str, Any]]:
    resource = str(spec["resource"])
    price_from = _single_value(
        resource,
        concept=str(spec["price_concept"]),
        period_type="calendar_year",
        period_value=from_period,
    )
    price_to = _single_value(
        resource,
        concept=str(spec["price_concept"]),
        period_type="calendar_year",
        period_value=to_period,
    )
    litres_from = _single_value(
        resource,
        concept=str(spec["litres_concept"]),
        period_type="fiscal_year",
        fiscal_start=f"{from_period}-04-01",
    )
    litres_to = _single_value(
        resource,
        concept=str(spec["litres_concept"]),
        period_type="fiscal_year",
        fiscal_start=f"{to_period}-04-01",
    )
    population_from = _single_value(
        resource,
        concept=str(spec["population_concept"]),
        period_type="calendar_year",
        period_value=from_period,
    )
    population_to = _single_value(
        resource,
        concept=str(spec["population_concept"]),
        period_type="calendar_year",
        period_value=to_period,
    )
    for name, value in (
        ("price", price_from),
        ("price", price_to),
        ("litres", litres_from),
        ("litres", litres_to),
        ("population", population_from),
        ("population", population_to),
    ):
        if not np.isfinite(value) or value <= 0:
            raise DonorAgingError(
                f"vendored litre proxy {name} input must be positive."
            )
    price_ratio = price_to / price_from
    litres_ratio = litres_to / litres_from
    population_ratio = population_to / population_from
    factor = price_ratio * litres_ratio / population_ratio
    detail = {
        "resource": resource,
        "price_concept": spec["price_concept"],
        "price": {
            str(from_period): price_from,
            str(to_period): price_to,
            "ratio": price_ratio,
        },
        "litres_concept": spec["litres_concept"],
        "litres": {
            f"fy{from_period}": litres_from,
            f"fy{to_period}": litres_to,
            "ratio": litres_ratio,
        },
        "population_concept": spec["population_concept"],
        "population": {
            str(from_period): population_from,
            str(to_period): population_to,
            "ratio": population_ratio,
        },
        "formula": "price_ratio * litres_ratio / population_ratio",
    }
    return float(factor), detail


def _vendored_ratio_factor(spec: Mapping[str, Any]) -> tuple[float, dict[str, Any]]:
    resource = str(spec["resource"])
    concept = str(spec["concept"])
    criteria: dict[str, Any] = {}
    if spec.get("dimension_values"):
        criteria["dimensions"] = dict(spec["dimension_values"])
    if spec.get("geography_id"):
        criteria["geography_id"] = str(spec["geography_id"])
    numerator_period = str(spec["numerator_period"])
    denominator_period = str(spec["denominator_period"])
    numerator = _single_value(
        resource, concept=concept, fiscal_start=numerator_period, **criteria
    )
    denominator = _single_value(
        resource, concept=concept, fiscal_start=denominator_period, **criteria
    )
    if (
        not np.isfinite([numerator, denominator]).all()
        or denominator <= 0
        or numerator <= 0
    ):
        raise DonorAgingError(
            f"vendored ratio for {concept!r} needs two positive values."
        )
    detail = {
        "resource": resource,
        "concept": concept,
        "numerator": {"fiscal_start": numerator_period, "value": numerator},
        "denominator": {"fiscal_start": denominator_period, "value": denominator},
        **(
            {"dimension_values": dict(spec["dimension_values"])}
            if spec.get("dimension_values")
            else {}
        ),
        **(
            {"geography_id": str(spec["geography_id"])}
            if spec.get("geography_id")
            else {}
        ),
    }
    return float(numerator / denominator), detail


def _engine_index_audit(
    reader: ParameterReader,
    path: str,
    from_period: int,
    to_period: int,
    outturn_factor: float,
) -> dict[str, Any]:
    """Record the engine's own index ratio beside the applied outturn factor.

    The engine's ``*_spending_litre_proxy`` indices are not applied. Up to
    policyengine-uk 2.126.10 they reproduced its 2023 pump-price parameters,
    which disagreed with DESNZ; 2.126.11 re-based them on DESNZ pump prices
    (PolicyEngine/policyengine-uk#2186), and they still differ from the
    outturn applied here. The ratio is recorded so the divergence stays
    visible in the evidence.
    """

    before = reader(path, from_period)
    after = reader(path, to_period)
    _require_positive(path, before, after)
    engine_ratio = after / before
    return {
        "parameter_path": path,
        "before": before,
        "after": after,
        "engine_ratio": engine_ratio,
        "outturn_over_engine": float(outturn_factor) / engine_ratio,
        "applied": "outturn",
    }


def _single_value(resource: str, **criteria: Any) -> float:
    rows = vendored_rows(resource, **criteria)
    if len(rows) != 1:
        raise DonorAgingError(
            f"{resource}: expected exactly one row for {criteria}, found {len(rows)}."
        )
    return float(rows[0]["value"])


def _require_positive(name: str, before: float, after: float) -> None:
    if not np.isfinite([before, after]).all() or before <= 0 or after <= 0:
        raise DonorAgingError(f"Donor aging index must be positive for {name!r}.")

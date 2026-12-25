"""Tribal status for the Medicaid and SNAP work rules, drawn for some people.

This is a drawn stand-in for exemption rules. It is not a statement about
anyone's tribal membership, and it shouldn't be used to describe tribes.

PolicyEngine-US exempts American Indians and Alaska Natives from Medicaid's
work requirement and from SNAP's time limit. It reads one yes-or-no person
input for each: ``is_american_indian_or_alaska_native_for_medicaid_ce`` and
``is_snap_abawd_indian_exempt``. Without this stage both are false for
everyone (microcosm#1657). The stage writes the same answer to both.

The law covers members of tribes and other people eligible for care from the
Indian Health Service (IHS), not everyone who reports the race. The survey asks
about race and about IHS coverage, never about that status, so the stage draws
a share of the people who report the race:

- Group A reports American Indian or Alaska Native (AIAN) as the only race and
  isn't Hispanic. Group M reports AIAN with another race and isn't Hispanic.
  Group H reports AIAN and is Hispanic.
- Everyone in a group who reports IHS coverage gets the status. The others get
  it at the rate that brings the group's weighted total to its target.
- A household shares one draw, because membership runs in families. The draw is
  a seeded blake2b hash of the household's survey identity (``source_year`` and
  ``source_household_id``), so a survey record and its tax-file copy get the
  same number, and a second run gives the same answer.

The three targets are data, not code: they are in the ``tribal_status`` stage
of ``microcosm/build/us/source_stages.json``, each with its source. They are
shares of 2.8 million people and sum to 2,153,200, because some of those people
don't report the race. The 2.8 million is KFF's number of members of federally
recognized tribes, used as a stand-in for the Indian Health Service's service
population, the people the law covers.

What the stage can't see:

- Race codes 25 and 26 are "other" combinations of three, and of four or five,
  races. Most of them include AIAN (two of the three combinations in code 25,
  and three of the four in code 26), but the code doesn't say which one a
  person reported, so the stage counts everyone with either code.
- People who report IHS coverage but not the race stay exempt for Medicaid,
  whose rule also reads ``has_indian_health_service_coverage_at_interview``,
  and get nothing for SNAP. Members of tribes who report neither get nothing.
- ``acs_release_predictors.join_acs_release_predictors`` gives race code 3 to
  the ACS's Pacific Islander, other-race and multiracial people too, so the
  stage runs before it. ACS people have no race code there, and the stage stops
  on them rather than read a blank as "doesn't report the race".

A second run returns a frame that already carries both columns, equal and not
constant, unchanged. It draws where neither column carries a signal, and stops
on anything else.

The totals check runs twice. Right after the stage it stops a build whose fresh
draw misses a target. A base that came with the status has weights an earlier
build fitted, and the fit can move the old draw's totals, so there the check
passes, says that it judged nothing and lists the misses. The build asks
:func:`carries_us_tribal_status` before the stage runs, so a fresh draw never
passes as one that came with the base. The check on every person has no such
exception. On the finished file, at its delivered weights, the totals check
judges every status, as a record that stops nothing. The race codes are still the
survey's there: the ACS join returns a frame without ACS rows as it is, and in a
pool it writes only to the ACS rows.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from importlib.resources import files

import numpy as np
import pandas as pd

from microcosm.build.gates import GateResult
from microcosm.build.source_manifest import (
    SourceOperationSpec,
    SourceStageSpec,
    load_source_manifest,
)
from microcosm.build.source_runtime import (
    SourceRuntimeConfig,
    SourceRuntimeContext,
    SourceRuntimeError,
    run_source_stage,
)
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.calibrate.geography_constants import US_STATE_FIPS_TO_NAME
from microcosm.frame import (
    Frame,
    copy_for_pandas_writes,
    fragmentation_warnings_silenced,
)
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "US_TRIBAL_STATUS_AIAN_RACE_CODES",
    "US_TRIBAL_STATUS_GROUPS",
    "US_TRIBAL_STATUS_NONCONSTANT_PERSON_COLUMNS",
    "US_TRIBAL_STATUS_OUTPUT_COLUMNS",
    "US_TRIBAL_STATUS_REQUIRED_SOURCE_COLUMNS",
    "US_TRIBAL_STATUS_STAGE_NAME",
    "assign_us_tribal_status",
    "carries_us_tribal_status",
    "derive_us_tribal_status_from_manifest",
    "us_tribal_status_draw_rates",
    "us_tribal_status_groups",
    "us_tribal_status_medicaid_by_state",
    "us_tribal_status_signal_gate",
    "us_tribal_status_stage_spec",
    "us_tribal_status_targets",
    "us_tribal_status_totals_gate",
    "with_us_tribal_status_inputs",
]

US_TRIBAL_STATUS_STAGE_NAME = "tribal_status"

#: The two PolicyEngine-facing person inputs this stage owns: the exemption
#: from Medicaid's work requirement, and the one from SNAP's time limit. Both
#: always carry the same answer.
US_TRIBAL_STATUS_OUTPUT_COLUMNS: tuple[str, ...] = (
    "is_american_indian_or_alaska_native_for_medicaid_ce",
    "is_snap_abawd_indian_exempt",
)

#: Release gates require these person columns to carry signal (≥2 values).
US_TRIBAL_STATUS_NONCONSTANT_PERSON_COLUMNS = US_TRIBAL_STATUS_OUTPUT_COLUMNS

#: What the stage reads: the CPS ASEC race and Hispanic-origin codes, and the
#: report of IHS coverage that the ASEC carry takes from ``NOW_IHSFLG``.
US_TRIBAL_STATUS_REQUIRED_SOURCE_COLUMNS: tuple[str, ...] = (
    "PRDTRACE",
    "PRDTHSP",
    "has_indian_health_service_coverage_at_interview",
)

#: ``PRDTRACE`` codes that mention American Indian or Alaska Native (AIAN). 3 is
#: AIAN only. 25 and 26 are the "other" combinations of three, and of four or
#: five, races, most of which include AIAN (see the module docstring).
US_TRIBAL_STATUS_AIAN_RACE_CODES: tuple[int, ...] = (
    3,
    7,
    10,
    13,
    14,
    16,
    19,
    20,
    22,
    23,
    24,
    25,
    26,
)

_AIAN_ONLY_RACE_CODE = 3

#: Every published ``PRDTRACE`` code. Anything else is a blank.
_RACE_CODES: tuple[int, ...] = tuple(range(1, 27))

#: The three groups drawn at their own rates: AIAN only and not Hispanic (A),
#: AIAN with another race and not Hispanic (M), AIAN and Hispanic (H).
US_TRIBAL_STATUS_GROUPS: tuple[str, ...] = ("A", "M", "H")

#: The group of everyone who doesn't report the race. It is never drawn.
_NO_GROUP = ""

_OPERATION_KIND = "derive_tribal_status"

_OPERATION_PARAMETER_KEYS = frozenset({"seed_from_build_config", "group_targets"})

_PERSON_WEIGHT_COLUMN = "person_weight"

_DRAW_SALT = "tribal_status"

#: A survey household's identity, which its tax-file copy carries too.
_SOURCE_HOUSEHOLD_COLUMNS = ("source_year", "source_household_id")


def us_tribal_status_groups(race: np.ndarray, hispanic: np.ndarray) -> np.ndarray:
    """Each person's group: ``"A"``, ``"M"``, ``"H"`` or ``""`` for no mention.

    Args:
        race: ``PRDTRACE`` codes.
        hispanic: ``PRDTHSP`` codes, 0 for people who aren't Hispanic.
    """

    race = np.asarray(race)
    mention = np.isin(race, US_TRIBAL_STATUS_AIAN_RACE_CODES)
    return np.select(
        [~mention, np.asarray(hispanic) > 0, race == _AIAN_ONLY_RACE_CODE],
        [_NO_GROUP, "H", "A"],
        default="M",
    )


def us_tribal_status_draw_rates(
    groups: np.ndarray,
    reports_ihs: np.ndarray,
    weights: np.ndarray,
    targets: Mapping[str, float],
) -> dict[str, float]:
    """The rate at which each group's people without IHS coverage are drawn.

    With ``W`` the group's weight and ``I`` the weight of its people who report
    IHS coverage, the rate is ``(target - I) / (W - I)``, held to 0 to 1, and 0
    where nobody is left to draw.
    """

    rates: dict[str, float] = {}
    for group in US_TRIBAL_STATUS_GROUPS:
        members = groups == group
        ihs_weight = float(weights[members & reports_ihs].sum())
        # W - I, summed directly, so it is exactly 0 when everyone reports IHS.
        drawn_weight = float(weights[members & ~reports_ihs].sum())
        rates[group] = (
            min(max((float(targets[group]) - ihs_weight) / drawn_weight, 0.0), 1.0)
            if drawn_weight > 0.0
            else 0.0
        )
    return rates


def assign_us_tribal_status(
    *,
    race: np.ndarray,
    hispanic: np.ndarray,
    reports_ihs: np.ndarray,
    weights: np.ndarray,
    u: np.ndarray,
    targets: Mapping[str, float],
) -> np.ndarray:
    """The rule, on plain arrays with one row per person.

    Args:
        race: ``PRDTRACE`` codes.
        hispanic: ``PRDTHSP`` codes, 0 for people who aren't Hispanic.
        reports_ihs: Whether the person reports IHS coverage.
        weights: Person weights.
        u: One uniform per person in [0, 1), the same for a whole household.
        targets: Weighted people with the status wanted in each group.

    Returns:
        Whether each person has the status.
    """

    reports_ihs = np.asarray(reports_ihs, dtype=bool)
    groups = us_tribal_status_groups(race, hispanic)
    rates = us_tribal_status_draw_rates(
        groups, reports_ihs, np.asarray(weights, dtype=np.float64), targets
    )
    rate = np.zeros(len(groups), dtype=np.float64)
    for group, value in rates.items():
        rate[groups == group] = value
    return (groups != _NO_GROUP) & (reports_ihs | (np.asarray(u) < rate))


def _household_keys(persons: pd.DataFrame) -> pd.Series:
    """Each person's household key: a survey household and its tax-file copy
    share one, and a frame without the survey's columns keys on the household
    ID."""

    # ACS households can hold the same year and number as survey households, so
    # the key needs the survey's name before any ACS row is drawn.
    if set(_SOURCE_HOUSEHOLD_COLUMNS) <= set(persons.columns):
        year, household = _SOURCE_HOUSEHOLD_COLUMNS
        return persons[year].astype(str) + ":" + persons[household].astype(str)
    return persons["person_household_id"].astype(str)


def _stable_household_draws(persons: pd.DataFrame, *, seed: int) -> np.ndarray:
    """One seeded uniform per household, given to each of its people."""

    return stable_identity_uniforms(
        _household_keys(persons), seed=seed, salt=_DRAW_SALT
    )


def us_tribal_status_stage_spec() -> SourceStageSpec:
    """Load the packaged ``tribal_status`` manifest entry."""

    manifest = load_source_manifest(
        files("microcosm.build.us").joinpath("source_stages.json")
    )
    stage_map = manifest.stage_map()
    if US_TRIBAL_STATUS_STAGE_NAME not in stage_map:
        raise ValueError(
            f"US source manifest declares no {US_TRIBAL_STATUS_STAGE_NAME!r} stage."
        )
    return stage_map[US_TRIBAL_STATUS_STAGE_NAME]


def _group_targets(operation: SourceOperationSpec) -> dict[str, float]:
    """The manifest's target for each group, validated."""

    declared = operation.parameters.get("group_targets")
    if not isinstance(declared, Mapping) or set(declared) != set(
        US_TRIBAL_STATUS_GROUPS
    ):
        raise SourceRuntimeError(
            "Tribal status requires a manifest group_targets parameter with one "
            f"target for each of the groups {list(US_TRIBAL_STATUS_GROUPS)}."
        )
    targets: dict[str, float] = {}
    for group in US_TRIBAL_STATUS_GROUPS:
        entry = declared[group]
        if not isinstance(entry, Mapping) or not {"value", "source"} <= set(entry):
            raise SourceRuntimeError(
                f"Tribal status target {group} requires a value and a source."
            )
        value = float(entry["value"])
        if not (math.isfinite(value) and value > 0.0):
            raise SourceRuntimeError(
                f"Tribal status target {group} must be a positive number, got {value!r}."
            )
        targets[group] = value
    return targets


def us_tribal_status_targets() -> dict[str, float]:
    """The packaged manifest's targets: weighted people with the status."""

    (operation,) = (
        operation
        for operation in us_tribal_status_stage_spec().operations
        if operation.kind == _OPERATION_KIND
    )
    return _group_targets(operation)


def _numbers(column: pd.Series) -> np.ndarray:
    """A column's codes or yes-or-no answers as floats, NaN where it is blank."""

    return pd.to_numeric(column, errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )


def _source_columns(persons: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Race codes, Hispanic codes and reports of IHS coverage, none of them blank.

    Raises:
        SourceRuntimeError: Naming each column that is missing, or blank or not
            a code in some row, and the number of rows.
    """

    race_column, hispanic_column, ihs_column = US_TRIBAL_STATUS_REQUIRED_SOURCE_COLUMNS
    rows = len(persons)
    problems: list[str] = []
    values: dict[str, np.ndarray] = {}
    for column in US_TRIBAL_STATUS_REQUIRED_SOURCE_COLUMNS:
        if column not in persons.columns:
            problems.append(f"{column} is missing on all {rows} row(s)")
            continue
        values[column] = _numbers(persons[column])
        if column == race_column:
            readable = np.isin(values[column], _RACE_CODES)
        elif column == hispanic_column:
            readable = values[column] >= 0.0
        else:
            readable = np.isin(values[column], (0.0, 1.0))
        blank = int((~readable).sum())
        if blank:
            problems.append(
                f"{column} is blank or not a code on {blank} of {rows} row(s)"
            )
    if problems:
        raise SourceRuntimeError(
            f"Tribal status can't be drawn: {'; '.join(problems)}. A blank isn't an "
            "answer, so the stage stops rather than read it as one."
        )
    return values[race_column], values[hispanic_column], values[ihs_column] == 1.0


def derive_us_tribal_status_from_manifest(
    frame: pd.DataFrame | None,
    operation: SourceOperationSpec,
    context: SourceRuntimeContext,
) -> pd.DataFrame:
    """Draw the status and write it to both columns.

    The current frame must be the person table with its weights (from the
    stage's ``read_table`` operation).
    """

    if operation.kind != _OPERATION_KIND:
        raise SourceRuntimeError(
            f"Tribal status received unexpected operation {operation.kind!r}."
        )
    if frame is None:
        raise SourceRuntimeError(
            "Tribal status requires the person table to be read first."
        )
    unexpected = sorted(set(operation.parameters) - _OPERATION_PARAMETER_KEYS)
    if unexpected:
        raise SourceRuntimeError(
            f"Tribal status received unsupported parameter(s): {unexpected}."
        )
    targets = _group_targets(operation)
    race, hispanic, reports_ihs = _source_columns(frame)
    if _PERSON_WEIGHT_COLUMN not in frame.columns:
        raise SourceRuntimeError(
            f"Tribal status requires the person column {_PERSON_WEIGHT_COLUMN}."
        )
    status = assign_us_tribal_status(
        race=race,
        hispanic=hispanic,
        reports_ihs=reports_ihs,
        weights=frame[_PERSON_WEIGHT_COLUMN].to_numpy(dtype=np.float64),
        u=_stable_household_draws(frame, seed=context.config.seed),
        targets=targets,
    )
    result = copy_for_pandas_writes(frame)
    for column in US_TRIBAL_STATUS_OUTPUT_COLUMNS:
        result[column] = status
    return result


def carries_us_tribal_status(persons: pd.DataFrame) -> bool:
    """Whether the person table already carries the status, so nothing is drawn.

    A missing column, or a constant one, which looks like the engine's default,
    carries no signal. The stage draws by this rule, and the build asks it before
    the stage runs, to tell the totals check whether the status came with the
    base.

    Raises:
        SourceRuntimeError: If a column carries a signal and the two don't give
            everyone the same answer. Medicaid and SNAP must read one status.
    """

    present = {
        column: _numbers(persons[column])
        for column in US_TRIBAL_STATUS_OUTPUT_COLUMNS
        if column in persons.columns
    }
    with_signal = [
        column
        for column, values in present.items()
        if np.unique(values[~np.isnan(values)]).size > 1
    ]
    if not with_signal:
        return False
    if len(present) == len(US_TRIBAL_STATUS_OUTPUT_COLUMNS):
        medicaid, snap = present.values()
        # A blank equals nothing, itself included, so it counts as a difference.
        differing = int((medicaid != snap).sum())
        if differing == 0:
            return True
        problem = f"the two columns differ on {differing} of {len(persons)} row(s)"
    else:
        (absent,) = set(US_TRIBAL_STATUS_OUTPUT_COLUMNS) - set(present)
        problem = f"{absent} is missing"
    raise SourceRuntimeError(
        f"The person table already carries a tribal status in {with_signal}, but "
        f"{problem}. Medicaid and SNAP must read one status; drop both columns to "
        "draw it again."
    )


@fragmentation_warnings_silenced()
def with_us_tribal_status_inputs(frame: Frame, *, seed: int, time_period: int) -> Frame:
    """Run the ``tribal_status`` manifest stage over a US frame.

    A frame that already carries both columns, equal and not constant, passes
    through untouched. A frame on which neither carries a signal is drawn.

    Args:
        frame: A US-schema frame whose person table carries the race and
            Hispanic-origin codes and the report of IHS coverage on every row
            (unless both outputs already carry the status).
        seed: Build-wide imputation seed (keys the stable draws).
        time_period: The dataset's time period.

    Returns:
        A new frame whose person table carries the two columns.

    Raises:
        ValueError: If the frame is not US-schema or the stage output does not
            cover every person.
        SourceRuntimeError: If a column the stage reads is missing or blank in
            any row, or the frame's two columns don't agree.
    """

    if frame.schema != US_SCHEMA:
        raise ValueError("US tribal-status inputs require the US schema.")
    person = frame.table("person")
    if carries_us_tribal_status(person):
        return frame

    stage_person = copy_for_pandas_writes(person)
    stage_person[_PERSON_WEIGHT_COLUMN] = frame.resolve_weights("person").values
    output = run_source_stage(
        us_tribal_status_stage_spec(),
        tables={"person": stage_person},
        operation_handlers={_OPERATION_KIND: derive_us_tribal_status_from_manifest},
        config=SourceRuntimeConfig(seed=int(seed), target_year=int(time_period)),
    )
    aligned = output.set_index("person_id").reindex(person["person_id"])
    for column in US_TRIBAL_STATUS_OUTPUT_COLUMNS:
        if aligned[column].isna().any():
            raise ValueError(
                "US tribal-status stage output does not cover every person for "
                f"{column!r}."
            )
    return frame.with_columns(
        "person",
        **{
            column: aligned[column].to_numpy(dtype=bool)
            for column in US_TRIBAL_STATUS_OUTPUT_COLUMNS
        },
    )


def _missing_outputs_result(name: str, person: pd.DataFrame) -> GateResult | None:
    """The failed verdict of a frame without both columns, or None."""

    missing = [
        column
        for column in US_TRIBAL_STATUS_OUTPUT_COLUMNS
        if column not in person.columns
    ]
    if not missing:
        return None
    return GateResult(
        name=name,
        passed=False,
        failures=(f"person column(s) missing: {', '.join(missing)}.",),
        details={"missing": missing},
    )


def us_tribal_status_signal_gate(frame: Frame) -> GateResult:
    """Hold the two columns to the rule, person by person.

    Fails when a column is missing or constant, when the two differ, when
    someone who doesn't report the race has the status, when someone who
    reports the race and IHS coverage lacks it, or when a group's rate leaves
    0 to 1.
    """

    name = "tribal_status_signal"
    person = frame.table("person")
    failed = _missing_outputs_result(name, person)
    if failed is not None:
        return failed
    try:
        race, hispanic, reports_ihs = _source_columns(person)
    except SourceRuntimeError as error:
        return GateResult(name=name, passed=False, failures=(str(error),))

    groups = us_tribal_status_groups(race, hispanic)
    mention = groups != _NO_GROUP
    answers = {
        column: _numbers(person[column]) for column in US_TRIBAL_STATUS_OUTPUT_COLUMNS
    }
    failures: list[str] = []
    medicaid, snap = answers.values()
    differing = int((medicaid != snap).sum())
    if differing:
        failures.append(f"the two columns differ on {differing} row(s).")
    for column, values in answers.items():
        if np.unique(values[~np.isnan(values)]).size < 2:
            failures.append(
                f"{column}: constant column (one observed value), so it carries no signal."
            )
        outside = int(((values == 1.0) & ~mention).sum())
        if outside:
            failures.append(
                f"{column}: true for {outside} person row(s) that don't report the race."
            )
        left_out = int((mention & reports_ihs & (values != 1.0)).sum())
        if left_out:
            failures.append(
                f"{column}: not true for {left_out} person row(s) that report the "
                "race and IHS coverage."
            )
    rates = us_tribal_status_draw_rates(
        groups,
        reports_ihs,
        np.asarray(frame.resolve_weights("person").values, dtype=np.float64),
        us_tribal_status_targets(),
    )
    for group, rate in rates.items():
        if not 0.0 <= rate <= 1.0:
            failures.append(f"group {group}: the rate {rate!r} is outside 0 to 1.")
    return GateResult(
        name=name,
        passed=not failures,
        failures=tuple(failures),
        details={
            "people_records": len(person),
            "records_that_report_the_race": int(mention.sum()),
            "records_with_the_status": int((medicaid == 1.0).sum()),
            "rates": rates,
        },
    )


# The gate takes both of its thresholds from its entries in us/checks.json.
def us_tribal_status_totals_gate(
    frame: Frame,
    *,
    total_relative_tolerance: float,
    hispanic_standard_errors: float,
    came_with_base: bool = False,
    finished_file: bool = False,
) -> GateResult:
    """Hold each group's weighted total with the status near its target.

    A group's total must lie within ``total_relative_tolerance`` of
    ``max(target, weight with IHS coverage)``. Group H is drawn at so low a rate
    that chance alone can miss by more, so it may miss by
    ``hispanic_standard_errors`` standard errors of its drawn total where that
    is larger. A household shares one draw, so the standard error adds up a
    household's weight before it squares it. Group H's details also say whether
    the group would pass with nobody drawn; where it would, this check can't see
    a draw that misses the whole group. The details carry the report by State
    too, which never fails the check.

    Args:
        frame: The frame whose totals are held to the targets.
        total_relative_tolerance: The distance every group may miss by.
        hispanic_standard_errors: The standard errors group H may miss by.
        came_with_base: Whether the base carried the status before the stage ran
            (:func:`carries_us_tribal_status`), so nothing was drawn. Right after
            the stage the check then judges nothing: it passes, and its details
            say why and list the misses it would have reported.
        finished_file: Whether the frame is the finished file at its delivered
            weights. The check judges it wherever the status came from.
    """

    measured = _measured_totals(
        frame,
        total_relative_tolerance=total_relative_tolerance,
        hispanic_standard_errors=hispanic_standard_errors,
        finished_file=finished_file,
    )
    details = {"status_came_with_base": bool(came_with_base), **measured.details}
    if finished_file or not came_with_base:
        return dataclasses.replace(measured, details=details)
    return GateResult(
        name=measured.name,
        passed=True,
        details={
            **details,
            "judged": False,
            "why_not_judged": (
                "The status came with the base, so the stage drew nothing. The "
                "base's weights were fitted after its draw and can move the "
                "totals, so this check judged nothing."
            ),
            "misses_not_judged": list(measured.failures),
        },
    )


def _measured_totals(
    frame: Frame,
    *,
    total_relative_tolerance: float,
    hispanic_standard_errors: float,
    finished_file: bool,
) -> GateResult:
    """The totals check's verdict, wherever the status came from."""

    name = "tribal_status_totals"
    person = frame.table("person")
    failed = _missing_outputs_result(name, person)
    if failed is not None:
        return failed
    try:
        race, hispanic, reports_ihs = _source_columns(person)
    except SourceRuntimeError as error:
        return GateResult(name=name, passed=False, failures=(str(error),))

    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    groups = us_tribal_status_groups(race, hispanic)
    targets = us_tribal_status_targets()
    rates = us_tribal_status_draw_rates(groups, reports_ihs, weights, targets)
    # The strict check holds the SNAP column equal to this one.
    status = _numbers(person[US_TRIBAL_STATUS_OUTPUT_COLUMNS[0]]) == 1.0
    keys = _household_keys(person).to_numpy()

    failures: list[str] = []
    summary: dict[str, dict[str, object]] = {}
    for group in US_TRIBAL_STATUS_GROUPS:
        members = groups == group
        ihs_weight = float(weights[members & reports_ihs].sum())
        total = float(weights[members & status].sum())
        base = max(targets[group], ihs_weight)
        allowed = float(total_relative_tolerance) * base
        standard_error = None
        if group == "H":
            drawn = members & ~reports_ihs
            household_weights = (
                pd.Series(weights[drawn]).groupby(keys[drawn]).sum().to_numpy()
            )
            rate = rates[group]
            standard_error = math.sqrt(
                rate * (1.0 - rate) * float(np.square(household_weights).sum())
            )
            allowed = max(allowed, float(hispanic_standard_errors) * standard_error)
        if not abs(total - base) <= allowed:
            failures.append(
                f"group {group}: {total:,.0f} weighted people have the status, "
                f"more than {allowed:,.0f} away from {base:,.0f}."
            )
        summary[group] = {
            "records": int(members.sum()),
            "weight": float(weights[members].sum()),
            "weight_with_ihs_coverage": ihs_weight,
            "rate": rates[group],
            "target": targets[group],
            "base": base,
            "total_with_status": total,
            "allowed_distance": allowed,
        }
        if standard_error is not None:
            summary[group]["standard_error"] = standard_error
            # With nobody drawn, only the weight with IHS coverage has the status.
            summary[group]["would_pass_with_nobody_drawn"] = (
                base - ihs_weight <= allowed
            )
    return GateResult(
        name=name,
        passed=not failures,
        failures=tuple(failures),
        details={
            "groups": summary,
            "medicaid_by_state": us_tribal_status_medicaid_by_state(
                frame, finished_file=finished_file
            ),
        },
    )


_MEDICAID_COLUMN = "has_medicaid_health_coverage_at_interview"
_STATE_COLUMN = "state_fips"
_UNKNOWN_STATE = "unknown"

#: IHS registrants in the 2023 Medicaid records, for five States and the United
#: States.
_IHS_REGISTRANTS_ON_MEDICAID_SOURCE = (
    "National Indian Health Board, CMS/IHS Data Match Report, October 2025, pp. 4-7, "
    "https://www.nihb.org/wp-content/uploads/2025/12/"
    "CMSIHS-DATA-MATCH-Report_Oct-2025_FINAL_DESIGNED.pdf"
)
_IHS_REGISTRANTS_ON_MEDICAID_BY_STATE: dict[str, int] = {
    "40": 160_339,
    "04": 159_375,
    "35": 104_700,
    "06": 71_304,
    "02": 66_825,
}
_IHS_REGISTRANTS_ON_MEDICAID_UNITED_STATES = 941_168


def _state_codes(frame: Frame) -> np.ndarray:
    """Each person's State as two digits, or ``"unknown"`` where it is blank."""

    codes = _numbers(frame.broadcast(_STATE_COLUMN))
    return np.array(
        [_UNKNOWN_STATE if np.isnan(code) else f"{int(code):02d}" for code in codes],
        dtype=object,
    )


def us_tribal_status_medicaid_by_state(
    frame: Frame, *, finished_file: bool = False
) -> dict[str, object]:
    """People with the status who report Medicaid, by State: a report, not a check.

    It gives each State's weighted number and its share of the national number,
    and sets five States and the United States beside published counts. Where a
    column it needs is missing, it says which. ``finished_file`` says whether the
    weights are the delivered ones, which the report names.
    """

    report: dict[str, object] = {
        "what_is_compared": (
            "The two numbers aren't the same thing. The published one counts IHS "
            "registrants in a year's Medicaid records. Ours counts people with the "
            "drawn status who report Medicaid when interviewed, with "
            + (
                "the finished file's weights."
                if finished_file
                else "weights from before the final fit."
            )
        ),
        "published_source": _IHS_REGISTRANTS_ON_MEDICAID_SOURCE,
    }
    person = frame.table("person")
    status_column = US_TRIBAL_STATUS_OUTPUT_COLUMNS[0]
    missing = [
        column
        for column in (status_column, _MEDICAID_COLUMN)
        if column not in person.columns
    ]
    if _STATE_COLUMN not in frame.table("household").columns:
        missing.append(_STATE_COLUMN)
    if missing:
        return {**report, "missing_columns": missing}

    weights = np.asarray(frame.resolve_weights("person").values, dtype=np.float64)
    counted = (_numbers(person[status_column]) == 1.0) & (
        _numbers(person[_MEDICAID_COLUMN]) == 1.0
    )
    people_by_state = (
        pd.Series(np.where(counted, weights, 0.0)).groupby(_state_codes(frame)).sum()
    )
    national = float(weights[counted].sum())
    states: dict[str, dict[str, object]] = {}
    for code in sorted(
        {*people_by_state.index, *_IHS_REGISTRANTS_ON_MEDICAID_BY_STATE}
    ):
        people = float(people_by_state.get(code, 0.0))
        states[code] = {
            "state": US_STATE_FIPS_TO_NAME.get(code, code),
            "people": people,
            "share": people / national if national else 0.0,
        }
        published = _IHS_REGISTRANTS_ON_MEDICAID_BY_STATE.get(code)
        if published is not None:
            states[code].update(
                published_people=published,
                published_share=round(
                    published / _IHS_REGISTRANTS_ON_MEDICAID_UNITED_STATES, 3
                ),
                ratio=people / published,
            )
    return {
        **report,
        "united_states": {
            "people": national,
            "published_people": _IHS_REGISTRANTS_ON_MEDICAID_UNITED_STATES,
            "ratio": national / _IHS_REGISTRANTS_ON_MEDICAID_UNITED_STATES,
        },
        "states": states,
    }

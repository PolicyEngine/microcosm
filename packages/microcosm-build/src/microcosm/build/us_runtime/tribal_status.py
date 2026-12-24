"""Tribal status for the Medicaid and SNAP work rules, drawn for some people.

This is a drawn stand-in for exemption rules. It is not a statement about
anyone's tribal membership, and it shouldn't be used to describe tribes.

PolicyEngine-US exempts American Indians and Alaska Natives from Medicaid's
work requirement and from SNAP's time limit. It reads one yes-or-no person
input for each: ``is_american_indian_or_alaska_native_for_medicaid_ce`` and
``is_snap_abawd_indian_exempt``. Without this stage both are false for
everyone, so neither exemption is ever used (microcosm#1657). The stage writes
the same answer to both.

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
of ``microcosm/build/us/source_stages.json``, each with its source. They split
2.8 million people, the Indian Health Service's service population, used as a
stand-in for the people the law covers.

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
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from microcosm.build.stochastic_assignment import stable_identity_uniforms

__all__ = [
    "US_TRIBAL_STATUS_AIAN_RACE_CODES",
    "US_TRIBAL_STATUS_GROUPS",
    "US_TRIBAL_STATUS_STAGE_NAME",
    "assign_us_tribal_status",
    "us_tribal_status_draw_rates",
    "us_tribal_status_groups",
]

US_TRIBAL_STATUS_STAGE_NAME = "tribal_status"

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

#: The three groups drawn at their own rates: AIAN only and not Hispanic (A),
#: AIAN with another race and not Hispanic (M), AIAN and Hispanic (H).
US_TRIBAL_STATUS_GROUPS: tuple[str, ...] = ("A", "M", "H")

#: The group of everyone who doesn't report the race. It is never drawn.
_NO_GROUP = ""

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

    if set(_SOURCE_HOUSEHOLD_COLUMNS) <= set(persons.columns):
        year, household = _SOURCE_HOUSEHOLD_COLUMNS
        return persons[year].astype(str) + ":" + persons[household].astype(str)
    return persons["person_household_id"].astype(str)


def _stable_household_draws(persons: pd.DataFrame, *, seed: int) -> np.ndarray:
    """One seeded uniform per household, given to each of its people."""

    return stable_identity_uniforms(
        _household_keys(persons), seed=seed, salt=_DRAW_SALT
    )

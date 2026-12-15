"""Frozen UK FRS raw-vintage release loader.

``build/uk/frs_release.json`` pins every Family Resources Survey vintage the
build can read, one entry per vintage (its survey year, UKDS study, DOI, zip
and acquisition), and one ``build`` block: the anchor vintage and the build's
base year, calibration year and time period. The build years belong to the
build and its anchor, not to a survey, so each vintage's
:class:`UKFRSRelease` carries the same ones.

:func:`load_uk_frs_release` with no argument returns the anchor, which is what
every reader that knows one FRS year reads. :func:`load_uk_frs_releases`
returns every pinned vintage, oldest first, for a build that pools several
years (microcosm#1765).
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache, lru_cache
from importlib.resources import files
from types import MappingProxyType
from typing import Any

__all__ = [
    "UK_YEAR_RULES",
    "UKFRSRelease",
    "load_uk_frs_release",
    "load_uk_frs_releases",
    "resolve_uk_year_rule",
    "uk_frs_anchor_vintage",
    "uk_frs_vintage_for_survey_year",
]

_LOWER_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_VINTAGE = re.compile(r"^\d{4}_\d{2}$")
UK_YEAR_RULES = ("survey_year", "calibration_year")
_REGISTRY_VERSION = 2


@dataclass(frozen=True)
class UKFRSRelease:
    """Checked-in identity of one UK raw FRS vintage, with the build's years."""

    version: int
    country: str
    policy: str
    name: str
    survey_year: int
    base_year: int
    calibration_year: int
    time_period: str
    vintage: str
    ukds_study_number: int
    doi: str
    ukds_tab_zip: Mapping[str, Any]
    acquisition: Mapping[str, Any]
    notes: str


@dataclass(frozen=True)
class _Registry:
    releases: Mapping[str, UKFRSRelease]
    anchor_vintage: str


def _release_path():
    return files("microcosm.build.uk").joinpath("frs_release.json")


@lru_cache(maxsize=1)
def _registry() -> _Registry:
    raw = json.loads(_release_path().read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError("UK FRS release must contain a JSON object.")
    version = _int(raw, "version")
    if version != _REGISTRY_VERSION:
        raise ValueError(
            f"UK FRS release registry must be version {_REGISTRY_VERSION}, "
            f"not {version}."
        )
    build = _mapping(raw, "build")
    entries = raw.get("releases")
    if not isinstance(entries, list) or not entries:
        raise ValueError("UK FRS release requires a non-empty list of releases.")
    releases: list[UKFRSRelease] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise ValueError("Each UK FRS release must be a JSON object.")
        release = UKFRSRelease(
            version=version,
            country=_str(raw, "country"),
            policy=_str(raw, "policy"),
            name=_str(entry, "name"),
            survey_year=_int(entry, "survey_year"),
            base_year=_int(build, "base_year"),
            calibration_year=_int(build, "calibration_year"),
            time_period=_str(build, "time_period"),
            vintage=_str(entry, "vintage"),
            ukds_study_number=_int(entry, "ukds_study_number"),
            doi=_str(entry, "doi"),
            ukds_tab_zip=_mapping(entry, "ukds_tab_zip"),
            acquisition=_mapping(entry, "acquisition"),
            notes=_str(entry, "notes"),
        )
        _validate(release)
        releases.append(release)
    years = [release.survey_year for release in releases]
    if len(set(years)) != len(years):
        raise ValueError("UK FRS release survey years must be unique.")
    vintages = [release.vintage for release in releases]
    if len(set(vintages)) != len(vintages):
        raise ValueError("UK FRS release vintages must be unique.")
    if vintages != sorted(vintages):
        raise ValueError("UK FRS releases must be listed oldest first.")
    anchor = _str(build, "anchor_vintage")
    if anchor not in vintages:
        raise ValueError(
            f"UK FRS release anchor vintage {anchor!r} is not a pinned vintage."
        )
    return _Registry(
        releases=MappingProxyType({release.vintage: release for release in releases}),
        anchor_vintage=anchor,
    )


def load_uk_frs_releases() -> Mapping[str, UKFRSRelease]:
    """Every pinned FRS vintage, oldest first, keyed by vintage."""

    return _registry().releases


def uk_frs_anchor_vintage() -> str:
    """The build's anchor vintage: the year a pooled build's money is aged to."""

    return _registry().anchor_vintage


@cache
def load_uk_frs_release(vintage: str | None = None) -> UKFRSRelease:
    """One pinned vintage's release; the anchor when no vintage is named."""

    registry = _registry()
    name = registry.anchor_vintage if vintage is None else vintage
    try:
        return registry.releases[name]
    except KeyError as error:
        raise ValueError(
            f"No pinned UK FRS vintage {name!r}; pinned vintages are "
            f"{sorted(registry.releases)}."
        ) from error


_clear_release_cache = load_uk_frs_release.cache_clear


def _clear_caches() -> None:
    _registry.cache_clear()
    _clear_release_cache()


# Clearing the release loader's cache clears the registry's too, so a test
# that swaps the registry file reloads it with one call.
load_uk_frs_release.cache_clear = _clear_caches  # type: ignore[method-assign]


def uk_frs_vintage_for_survey_year(year: int) -> str:
    """The pinned vintage whose survey year is ``year``, or refuse."""

    for vintage, release in load_uk_frs_releases().items():
        if release.survey_year == int(year):
            return vintage
    raise ValueError(f"No pinned UK FRS vintage has survey year {year}.")


def resolve_uk_year_rule(
    rule: str,
    *,
    release: UKFRSRelease | None = None,
) -> int:
    """Map a declared year_rule to its release year; reject any other string.

    With no ``release``, the anchor's: ``survey_year`` is the anchor
    vintage's survey year, the year every record of a pooled frame is in
    once its money is aged to the anchor.
    """

    if rule not in UK_YEAR_RULES:
        raise ValueError(
            f"Unknown UK year_rule {rule!r}; expected one of {UK_YEAR_RULES}."
        )
    release = release or load_uk_frs_release()
    return int(getattr(release, rule))


def _int(raw: Mapping[str, Any], key: str) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"UK FRS release requires integer {key}.")
    return value


def _str(raw: Mapping[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"UK FRS release requires non-empty string {key}.")
    return value


def _mapping(raw: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = raw.get(key)
    if not isinstance(value, Mapping):
        raise ValueError(f"UK FRS release requires object {key}.")
    return dict(value)


def _validate(release: UKFRSRelease) -> None:
    if release.country != "uk":
        raise ValueError("UK FRS release country must be 'uk'.")
    if not (release.survey_year <= release.base_year < release.calibration_year):
        raise ValueError(
            "UK FRS release years must satisfy survey_year <= base_year < "
            "calibration_year."
        )
    if release.time_period != str(release.base_year):
        raise ValueError("UK FRS release time_period must equal base_year.")
    if not _VINTAGE.fullmatch(release.vintage):
        raise ValueError("UK FRS release vintage must match YYYY_YY.")
    if not release.vintage.startswith(str(release.survey_year)):
        raise ValueError("UK FRS release vintage must start with survey_year.")
    _validate_sha256(release.ukds_tab_zip, "ukds_tab_zip.sha256", "sha256")
    _validate_sha256(release.acquisition, "acquisition.zip_sha256", "zip_sha256")


def _validate_sha256(raw: Mapping[str, Any], label: str, key: str) -> None:
    value = raw.get(key)
    if not isinstance(value, str) or not _LOWER_SHA256.fullmatch(value):
        raise ValueError(f"UK FRS release {label} must be 64 lowercase hex chars.")

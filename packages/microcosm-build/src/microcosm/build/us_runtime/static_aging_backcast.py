"""The US scorecard for the static-aging backcast harness.

:mod:`microcosm.calibrate.backcast` projects a base frame to a later year with
several methods and scores each against published actuals. This module
supplies the US side: the quantities a Microcosm US frame predicts, the
actuals they are scored against, a reader for a base release H5 and the
command-line entry point behind ``tools/report_us_static_aging_backcast.py``.

Actuals come from unmodified captures of public US government publications,
committed under ``us_runtime/data/static_aging_backcast/`` with their URL,
retrieval date and sha256 (``captures.json``). Every value is parsed from those
bytes at run time, after the digest check:

* Census Vintage 2025 national population by single year of age and sex
  (July 1, 2020 to 2025), which also supplies realized demographics;
* the SSA Monthly Statistical Snapshot, Table 2, for December 2022 to 2025:
  beneficiaries and monthly benefits by type of beneficiary;
* SSA OACT Table 4.A3: calendar-year OASDI benefit payments;
* USDA FNS SNAP national summaries for fiscal years 2022 to 2025: average
  monthly households and persons, and annual benefits;
* CBO's February 2026 baseline projections for Old-Age and Survivors
  Insurance (51308) and Disability Insurance (51307): December beneficiaries
  and average monthly benefits by type, and the published totals. They are
  projections (``kind`` ``projection``), scored only for a pair of years
  SSA's December snapshots do not both cover, and summarized apart from the
  outturns. A reader for CBO's DI benefit outlays is supplied too; no row
  scores them.

IRS SOI wage aggregates come from the pinned Chronicle feed instead of a new
capture: pass the feed's ``consumer_facts.jsonl`` and its digest must equal the
pin in ``us/chronicle_feed.json``.

Every actual names its statistical series (the ``*_SERIES`` constants), and
so does every input but an index. A method's row is targeted only when it fits the series
the row scores, and says whether it is an outturn or a projection: uprating
Social Security by SSA's calendar-year payments fits those payments and no
other series. Which policyengine-us parameters hold outturns, and over which
years, is :data:`ENGINE_OUTTURNS`, by engine version.

Social Security is scored like for like: totals against SSA's calendar-year
payments, counts and averages against SSA's December stocks. CBO's
fiscal-year outlays are not scored: a calendar-year total is never scored
against fiscal-year values, and CBO's outlays by type are never a comparator
for a type's count × average. CBO's December counts and averages stand in
only where SSA has no December outturn.

policyengine-us ``calibration/gov/cbo/social_security.yaml`` holds SSA's
calendar-year value for 2023 and a different, lower value for 2024, so
growth read across 2023 to 2024 from it is about 1.2% low as a factor, or
1.23 percentage points as an annual rate (see
``docs/static-aging-backcast.md``); :func:`main` refuses engine series across
that break.

Ages are scored and reweighted in the annual builder's SSA age cells
(:func:`~microcosm.build.us_annual_static_aging.age_cells`: 80 to 84 pooled
at 80, 85 and over at 85), on a cell column beside the frame's raw ``age``.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import inspect
import io
import json
import math
import os
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from importlib.resources import files
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_annual_static_aging import (
    _AGE_CELL_COLUMN,
    _DEFAULT_MAX_WEIGHT_RATIO,
    _SSA_AGE_BANDS,
    _SSA_AGE_TOP,
    age_cells,
    build_annual_static_aging,
)
from microcosm.build.us_runtime.population_structure_holdout import (
    SOCIAL_SECURITY_COMPONENTS,
    SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT,
)
from microcosm.calibrate.backcast import (
    AMOUNT,
    AVERAGE,
    COUNT,
    DEMOGRAPHICS_INPUT,
    FORECAST,
    MEASUREMENT_RTOL,
    MIXED,
    OUTTURN,
    POPULATION_INPUT,
    PROJECTION,
    REALIZED,
    VINTAGES,
    Actual,
    ActualSet,
    BackcastInputError,
    BackcastResult,
    Filter,
    ProjectionInputs,
    ProjectionMethod,
    Quantity,
    Source,
    _as_float,
    _checked_tables,
    _column_values,
    _exact,
    _factor_text,
    _float_values,
    _is_integer,
    _log_gap,
    _log_growth,
    _read_collection,
    _same_growth,
    _text,
    _typed,
    backcast,
    backcast_markdown,
    backcast_report,
    measure_quantity,
    static_aging_method,
    uniform_growth,
)
from microcosm.calibrate.static_aging import (
    ADAM,
    YEAR,
    DemographicProjection,
    SeriesProjection,
)
from microcosm.calibrate.static_aging import (
    COUNT as CELL_COUNT,
)
from microcosm.data.us_stored_names import build_tables
from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame.materialize import read_frame_table
from microcosm.frame.units import US_SCHEMA

__all__ = [
    "AGE_CELL_COLUMN",
    "CAPTURE_DIRECTORY",
    "CAPTURE_MANIFEST",
    "CBO_BASELINE_SERIES",
    "CENSUS_SERIES",
    "CENSUS_YEARS",
    "ENGINE_OUTTURNS",
    "ENGINE_SERIES_PREFIX",
    "FNS_SNAP_SERIES",
    "SOI_SOCIAL_SECURITY_SERIES",
    "SOI_WAGES_SERIES",
    "SSA_PAYMENTS_SERIES",
    "SSA_SNAPSHOT_SERIES",
    "SOCIAL_SECURITY_COLUMNS",
    "STATIC_AGING_SETTINGS",
    "TRUSTEES_POPULATION_FILES",
    "US_QUANTITIES",
    "Capture",
    "EngineOutturn",
    "SeriesInputs",
    "TrusteesPopulationFile",
    "cbo_beneficiaries",
    "cbo_di_benefit_outlays",
    "cbo_total_beneficiaries",
    "census_demographics",
    "census_population",
    "census_population_totals",
    "check_trustees_population",
    "chronicle_soi_actuals",
    "command_parser",
    "engine_outturn_identities",
    "fns_snap_summary",
    "load_captures",
    "main",
    "read_capture",
    "read_series",
    "read_us_base_frame",
    "run_us_backcast",
    "ssa_benefit_payments",
    "ssa_snapshot_table_2",
    "us_actuals",
    "us_methods",
    "us_quantity",
    "with_age_cells",
]

CAPTURE_PACKAGE = "microcosm.build.us_runtime.data"
CAPTURE_DIRECTORY = "static_aging_backcast"
CAPTURE_MANIFEST = "captures.json"

CENSUS_CAPTURE = "nc-est2025-agesex-res.csv"
SSA_BENEFIT_PAYMENTS_CAPTURE = "ssa_oact_table4a3.html"
#: CBO publishes its baseline tables as PDFs; the parser reads each one's
#: committed ``pdftotext -layout`` rendering, and both digests are checked.
CBO_OASI_CAPTURE = "cbo_51308-2026-02-socialsecurity.pdf"
CBO_DI_CAPTURE = "cbo_51307-2026-02-ssdi.pdf"
CBO_RENDERING_SUFFIX = ".layout.txt"


def _snapshot_capture(year: int) -> str:
    return f"ssa_stat_snapshot_{year}-12.html"


def _snap_capture(fiscal_year: int) -> str:
    return f"fns_snap_FY{fiscal_year % 100:02d}.xlsx"


#: The annual builder's age cells: ages at or above ``AGE_TOP`` pool into one
#: cell and 80 to 84 pool at 80, as CPS ASEC codes them. The cell column sits
#: beside the frame's raw ``age``.
AGE_CELL_COLUMN = _AGE_CELL_COLUMN
AGE_TOP = _SSA_AGE_TOP
AGE_BANDS: Mapping[int, int] = _SSA_AGE_BANDS

_BUILDER_DEFAULTS = inspect.signature(build_annual_static_aging).parameters

#: The annual builder's static-aging settings under its default aging method
#: (``adam``), which the CLI's ``static_aging`` method uses. ``method`` is
#: static aging's ``ADAM``, which the builder passes; ``epochs`` and ``seed``
#: are the builder's defaults, read from its signature; ``max_weight_ratio``
#: is the cap the builder applies under Adam when it is given none, its
#: default. ``anchor``, ``learning_rate`` and ``l2_lambda`` are literals the
#: builder passes inline and exports nowhere, so they are copied here until
#: it exports them (``us_annual_static_aging`` is not this change's file). A
#: test reads the builder's Adam options, its resolution of the cap and its
#: command-line defaults, and fails if any setting differs.
STATIC_AGING_SETTINGS: Mapping[str, Any] = MappingProxyType(
    {
        "anchor": "frame",
        "epochs": _BUILDER_DEFAULTS["epochs"].default,
        "learning_rate": 0.02,
        "l2_lambda": 0.0,
        "max_weight_ratio": _DEFAULT_MAX_WEIGHT_RATIO,
        "method": ADAM,
        "seed": _BUILDER_DEFAULTS["seed"].default,
    }
)

#: Statistical series identifiers. Each is one series across years and
#: editions; an actual and the input a method fits must name the same one for
#: the method's row to count as targeted.
CENSUS_SERIES = "census.popest.vintage_2025.national.july_1"
SSA_SNAPSHOT_SERIES = "ssa.monthly_statistical_snapshot.table_2.december"
SSA_PAYMENTS_SERIES = "ssa.oact.table_4a3.oasdi_benefit_payments.calendar_year"
FNS_SNAP_SERIES = "usda.fns.snap.national_summary.fiscal_year"
CBO_BASELINE_SERIES = "cbo.baseline_projections.2026_02.social_security.december"
SOI_WAGES_SERIES = "irs.soi.table_1_4.wages.tax_year"
SOI_SOCIAL_SECURITY_SERIES = "irs.soi.table_1_4.social_security.tax_year"
#: An engine parameter's series is its path under this prefix.
ENGINE_SERIES_PREFIX = "policyengine-us:"
#: An SSA Trustees population file's series is the name its entry in
#: :data:`TRUSTEES_POPULATION_FILES` gives it, under this prefix.
SSA_TRUSTEES_SERIES_PREFIX = "ssa.trustees.population:"

SOCIAL_SECURITY_COLUMNS = SOCIAL_SECURITY_COMPONENTS

#: SSA snapshot Table 2 rows, grouped as the release's SSA payment targets
#: group them (as in ``population_structure_holdout``).
SSA_TABLE_2_ROWS: Mapping[str, str] = MappingProxyType(
    {
        "Total": "total",
        "Retired workers": "retired_workers",
        "Spouses of retired workers": "spouses_of_retired_workers",
        "Children of retired workers": "children_of_retired_workers",
        "Children of deceased workers": "children_of_deceased_workers",
        "Widowed mothers and fathers": "widowed_mothers_and_fathers",
        "Nondisabled widow(er)s": "nondisabled_widowers",
        "Disabled widow(er)s": "disabled_widowers",
        "Parents of deceased workers": "parents_of_deceased_workers",
        "Disabled workers": "disabled_workers",
        "Spouses of disabled workers": "spouses_of_disabled_workers",
        "Children of disabled workers": "children_of_disabled_workers",
    }
)
#: The snapshot's rows by Social Security type, as the release's SSA payment
#: targets group them: the grouping ``population_structure_holdout`` holds.
SSA_COMPONENT_ROWS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        column: tuple(labels)
        for column, labels in SSA_SNAPSHOT_2024_12_TABLE_2_BY_COMPONENT.items()
    }
)

#: CBO baseline rows (table, heading, label) grouped as ``SSA_COMPONENT_ROWS``
#: groups the snapshot's rows.
CBO_COMPONENT_ROWS: Mapping[str, tuple[tuple[str, str, str], ...]] = MappingProxyType(
    {
        "social_security_retirement": (
            ("oasi", "Retired Workers and Families", "Retired workers"),
        ),
        "social_security_disability": (
            ("di", "Disabled Workers", "All Disabled Workers"),
        ),
        "social_security_survivors": (
            ("oasi", "Survivors", "Children"),
            ("oasi", "Survivors", "Mothers and fathers of surviving children"),
            ("oasi", "Survivors", "Aged widows and widowers"),
            ("oasi", "Survivors", "Disabled widows and widowers"),
            ("oasi", "Survivors", "Parents of deceased workers"),
        ),
        "social_security_dependents": (
            ("oasi", "Retired Workers and Families", "Wives and husbands"),
            ("oasi", "Retired Workers and Families", "Children"),
            ("di", "Disabled Workers", "Spouses"),
            ("di", "Disabled Workers", "Children"),
        ),
    }
)

_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")


# --------------------------------------------------------------------------
# Captures
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Capture:
    """One committed source file and where its bytes came from."""

    name: str
    publisher: str
    title: str
    url: str
    retrieved: str
    sha256: str
    archive_member: str = ""
    archive_sha256: str = ""
    original_url: str = ""
    rendered_from: str = ""
    renderer: str = ""

    def source(self, locator: str) -> Source:
        """Provenance for a value read from this capture.

        The source URL is the publisher's; where the bytes came from an
        archive's copy of it (``original_url`` set), the archive URL is kept
        beside it.
        """
        if self.archive_member:
            locator = (
                f"{locator}; archive member {self.archive_member} "
                f"(archive sha256 {self.archive_sha256})"
            )
        return Source(
            url=self.original_url or self.url,
            retrieved=self.retrieved,
            sha256=self.sha256,
            locator=locator,
            publisher=self.publisher,
            archive_url=self.url if self.original_url else "",
        )


def _capture_root():
    return files(CAPTURE_PACKAGE).joinpath(CAPTURE_DIRECTORY)


def load_captures() -> dict[str, Capture]:
    """The capture manifest, checked for complete provenance on every entry."""
    payload = json.loads(_capture_root().joinpath(CAPTURE_MANIFEST).read_text())
    if payload.get("kind") != "static_aging_backcast_source_captures":
        raise BackcastInputError(f"{CAPTURE_MANIFEST} has the wrong kind.")
    captures = {}
    for name, entry in payload["captures"].items():
        captures[name] = _checked_capture(Capture(name=name, **entry))
    _check_renderings(captures)
    return captures


def _checked_capture(capture: Capture) -> Capture:
    """A capture with complete provenance, refused by name otherwise."""
    name = capture.name
    if not capture.url.startswith("https://"):
        raise BackcastInputError(f"Capture {name!r} has a non-https URL.")
    if not _DATE.match(capture.retrieved):
        raise BackcastInputError(f"Capture {name!r} has no ISO retrieval date.")
    if not _SHA256.match(capture.sha256):
        raise BackcastInputError(f"Capture {name!r} has a malformed sha256.")
    if bool(capture.archive_member) != bool(capture.archive_sha256):
        raise BackcastInputError(
            f"Capture {name!r} names an archive member without the archive "
            "digest, or the reverse."
        )
    if bool(capture.rendered_from) != bool(capture.renderer):
        raise BackcastInputError(
            f"Capture {name!r} names a rendering source without its "
            "renderer, or the reverse."
        )
    if capture.original_url and not capture.original_url.startswith("https://"):
        raise BackcastInputError(f"Capture {name!r} has a non-https original URL.")
    return capture


def _check_renderings(captures: Mapping[str, Capture]) -> None:
    """Refuse a capture rendered from one the captures do not list."""
    for capture in captures.values():
        if capture.rendered_from and capture.rendered_from not in captures:
            raise BackcastInputError(
                f"Capture {capture.name!r} renders {capture.rendered_from!r}, "
                "which the manifest does not list."
            )


def _read_captures(captures: Any) -> dict[str, Capture]:
    """A caller's captures read once, as :func:`load_captures` reads the
    manifest's: each name and field as its characters, each entry exactly a
    :class:`Capture` named by its key, with complete provenance. Later
    lookups then read this mapping, so a mapping or name that answers
    differently on each read never adds or drops a source."""
    if not isinstance(captures, Mapping):
        raise BackcastInputError(
            f"captures maps names to Capture entries, not {_typed(captures)}."
        )
    read: dict[str, Capture] = {}
    for name, capture in list(captures.items()):
        plain = _text(name)
        if plain is None or type(capture) is not Capture:
            raise BackcastInputError(
                f"captures maps names to Capture entries, not {_typed(name)} to "
                f"a {type(capture).__name__}."
            )
        fields = {
            field: _text(getattr(capture, field))
            for field in Capture.__dataclass_fields__
        }
        unread = sorted(field for field, value in fields.items() if value is None)
        if unread or fields["name"] != plain or plain in read:
            raise BackcastInputError(
                f"Capture {plain!r} has fields that are not strings {unread}, "
                "another name than its key, or a key given twice."
            )
        read[plain] = _checked_capture(Capture(**fields))
    _check_renderings(read)
    return read


def read_capture(name: str, captures: Mapping[str, Capture] | None = None) -> bytes:
    """A capture's bytes, refused unless they match the manifest digest."""
    captures = load_captures() if captures is None else captures
    if name not in captures:
        raise BackcastInputError(
            f"No committed capture {name!r}; the manifest lists {sorted(captures)}."
        )
    data = _capture_root().joinpath(name).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != captures[name].sha256:
        raise BackcastInputError(
            f"Capture {name!r} has sha256 {digest}, not the manifest's "
            f"{captures[name].sha256}."
        )
    return data


# --------------------------------------------------------------------------
# Parsers
# --------------------------------------------------------------------------


_CENSUS_SEXES = (0, 1, 2)
_CENSUS_AGES = (*range(101), 999)
#: The July 1 estimate years Census Vintage 2025 publishes.
CENSUS_YEARS = tuple(range(2020, 2026))


def census_population(data: bytes) -> pd.DataFrame:
    """Census national estimates as ``year, sex, age, count`` rows.

    ``sex`` is the file's code (0 both, 1 male, 2 female) and ``age`` its
    single year (100 is 100 and over; 999 is all ages). The file must carry
    every year in :data:`CENSUS_YEARS`, and every year exactly the sexes and
    ages above (integral codes, no others), with non-negative counts that
    add up: single ages to the all-ages row, and male plus female to both
    sexes. Every code and count is read from the digits the file writes, as
    a whole number (:func:`_census_whole`), never through a float first.
    """
    table = pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)
    columns = [c for c in table.columns if re.fullmatch(r"POPESTIMATE\d{4}", c)]
    if not {"SEX", "AGE"} <= set(table.columns) or not columns:
        raise BackcastInputError(
            "The Census file lacks SEX, AGE or POPESTIMATE<year> columns."
        )
    whole = table[["SEX", "AGE"]].copy()
    for column in ("SEX", "AGE"):
        whole[column] = _census_whole(table[column], f"{column} code")
    for column in columns:
        whole[column] = _census_whole(table[column], f"{column} count")
    long = whole.melt(
        id_vars=["SEX", "AGE"], value_vars=columns, var_name="column", value_name="n"
    )
    result = pd.DataFrame(
        {
            "year": long["column"].str.removeprefix("POPESTIMATE").astype(int),
            "sex": long["SEX"].astype(int),
            "age": long["AGE"].astype(int),
            # Whole numbers below 2**53, so each float is exact.
            "count": long["n"].astype(float),
        }
    )
    if result.duplicated(["year", "sex", "age"]).any():
        raise BackcastInputError("The Census file repeats a (sex, age) row.")
    years = sorted(set(result["year"]))
    if years != list(CENSUS_YEARS):
        raise BackcastInputError(
            f"The Census file has estimate years {years}; Vintage 2025 publishes "
            f"{list(CENSUS_YEARS)}."
        )
    _check_census(result)
    return result


_WHOLE_TOKEN = re.compile(r"[+-]?[0-9]+(?:\.0*)?")


def _census_whole(values: pd.Series, what: str) -> pd.Series:
    """A Census column's values as the whole numbers its text writes, read
    from the digits (``40`` or ``40.0``). The file writes every code and
    count as an integer, so a blank, fractional or exponent-written value is
    refused, as is one of 2**53 or more, past which a float may round: no
    value is read through a float first (3e-324 and 7e-324 would both read
    as 5e-324)."""
    tokens = values.astype(str).str.strip()
    bad = ~tokens.str.fullmatch(_WHOLE_TOKEN)
    if bad.any():
        raise BackcastInputError(
            f"The Census file has a missing or non-integer {what}: "
            f"{tokens[bad].iloc[0]!r}."
        )
    numbers = [int(Decimal(token)) for token in tokens]
    if any(abs(number) >= 2**53 for number in numbers):
        raise BackcastInputError(
            f"The Census file has a {what} of 2**53 or more, past which a float "
            "may round."
        )
    return pd.Series(numbers, index=values.index, dtype="int64")


def _check_census(population: pd.DataFrame) -> None:
    counts = population["count"].to_numpy(dtype=float)
    if not (np.isfinite(counts).all() and (counts >= 0).all()):
        raise BackcastInputError(
            "The Census file has a missing, infinite or negative count."
        )
    expected = pd.MultiIndex.from_product(
        [sorted(set(population["year"])), _CENSUS_SEXES, _CENSUS_AGES],
        names=["year", "sex", "age"],
    )
    table = population.set_index(["year", "sex", "age"])["count"]
    missing = expected.difference(table.index)
    if len(missing):
        raise BackcastInputError(
            f"The Census file lacks {len(missing)} (year, sex, age) rows, for "
            f"example {list(missing[:3])}."
        )
    extra = table.index.difference(expected)
    if len(extra):
        raise BackcastInputError(
            f"The Census file has {len(extra)} (year, sex, age) rows outside "
            f"sexes {_CENSUS_SEXES} and ages 0 to 100 and 999, for example "
            f"{list(extra[:3])}."
        )
    table = table.reindex(expected)
    single = table.drop(999, level="age")
    by_sex = single.groupby(level=["year", "sex"]).sum()
    totals = table.xs(999, level="age")
    if not np.allclose(
        by_sex.to_numpy(), totals.reindex(by_sex.index).to_numpy(), rtol=0, atol=0.5
    ):
        raise BackcastInputError(
            "The Census file's single ages do not sum to its all-ages rows."
        )
    both = table.xs(0, level="sex")
    parts = table.xs(1, level="sex") + table.xs(2, level="sex")
    if not np.allclose(
        both.to_numpy(), parts.reindex(both.index).to_numpy(), rtol=0, atol=0.5
    ):
        raise BackcastInputError(
            "The Census file's male and female rows do not sum to both sexes."
        )


def census_population_totals(population: pd.DataFrame) -> dict[int, float]:
    """Total resident population by year (both sexes, all ages)."""
    total = population[(population["sex"] == 0) & (population["age"] == 999)]
    return {int(row.year): float(row.count) for row in total.itertuples()}


def census_demographics(
    population: pd.DataFrame, *, source: str = ""
) -> DemographicProjection:
    """Realized person counts by ``(AGE_CELL_COLUMN, is_female)`` cell.

    Ages fall in the annual builder's SSA age cells (``age_cells``: 80 to 84
    at 80, 85 and over at 85), the cells :func:`with_age_cells` adds to a
    frame. Its series is :data:`CENSUS_SERIES`.
    """
    people = population[population["sex"].isin((1, 2)) & (population["age"] < 999)]
    cells = pd.DataFrame(
        {
            YEAR: people["year"].to_numpy(),
            AGE_CELL_COLUMN: age_cells(people["age"]),
            "is_female": (people["sex"] == 2).to_numpy(),
            CELL_COUNT: people["count"].to_numpy(),
        }
    )
    counts = cells.groupby([YEAR, AGE_CELL_COLUMN, "is_female"], as_index=False)[
        CELL_COUNT
    ].sum()
    return DemographicProjection(
        counts=counts,
        cells=(AGE_CELL_COLUMN, "is_female"),
        source=source or "Census Vintage 2025 national population estimates",
    )


def _cell_text(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", "", fragment)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


#: Digits as a publication writes them: grouped by commas in threes, or
#: not grouped at all. A misplaced comma ("1,2345") is refused, not dropped.
_DIGITS = r"(?:\d{1,3}(?:,\d{3})+|\d+)"


def _whole_number(text: str, what: str) -> int:
    cleaned = text.replace("$", "").strip()
    if not re.fullmatch(rf"-?{_DIGITS}", cleaned):
        raise BackcastInputError(f"{what} is {text!r}, not a whole number.")
    return int(cleaned.replace(",", ""))


def ssa_snapshot_table_2(data: bytes, year: int) -> dict[str, tuple[int, int]]:
    """Snapshot Table 2 for December ``year``.

    Returns ``row -> (beneficiaries in thousands, monthly benefits in millions
    of dollars)`` for every row in :data:`SSA_TABLE_2_ROWS`.
    """
    page = data.decode("utf-8")
    match = re.search(r'id="table2">(.*?)</table>', page, flags=re.S)
    if match is None:
        raise BackcastInputError("The snapshot has no Table 2.")
    table = match.group(1)
    caption = re.search(r"<caption>(.*?)</caption>", table, flags=re.S)
    if caption is None or f"December {year}" not in _cell_text(caption.group(1)):
        raise BackcastInputError(
            f"Snapshot Table 2 does not describe December {year}: "
            f"{_cell_text(caption.group(1)) if caption else 'no caption'}."
        )
    rows: dict[str, tuple[int, int]] = {}
    for body in re.findall(r"<tr>(.*?)</tr>", table, flags=re.S):
        stub = re.search(r"<th[^>]*>(.*?)</th>", body, flags=re.S)
        if stub is None:
            continue
        key = SSA_TABLE_2_ROWS.get(_cell_text(stub.group(1)))
        if key is None:
            continue
        cells = dict(
            (headers.split()[-1], _cell_text(value))
            for headers, value in re.findall(
                r'<td headers="([^"]+)">(.*?)</td>', body, flags=re.S
            )
        )
        if "c5" not in cells or "c3" not in cells:
            raise BackcastInputError(f"Snapshot Table 2 row {key!r} lacks a value.")
        if key in rows:
            raise BackcastInputError(f"Snapshot Table 2 repeats row {key!r}.")
        rows[key] = (
            _whole_number(cells["c5"], f"Table 2 {key} beneficiaries"),
            _whole_number(cells["c3"], f"Table 2 {key} monthly benefits"),
        )
    missing = sorted(set(SSA_TABLE_2_ROWS.values()) - set(rows))
    if missing:
        raise BackcastInputError(f"Snapshot Table 2 lacks rows {missing}.")
    # Each row is rounded to the thousand on its own, so the eleven types may
    # miss the published total by up to half a thousand each.
    detail = sum(value[0] for key, value in rows.items() if key != "total")
    if abs(detail - rows["total"][0]) > (len(rows) - 1) / 2:
        raise BackcastInputError(
            f"Snapshot Table 2 types sum to {detail} thousand, not the total "
            f"{rows['total'][0]} thousand."
        )
    return rows


def ssa_benefit_payments(data: bytes) -> dict[int, int]:
    """OACT Table 4.A3 calendar-year OASDI benefit payments (millions of dollars).

    Read from the table captioned "... Trust Funds Cost" (columns: calendar
    year, total cost, benefit payments, administrative expenses, Railroad
    Retirement transfers).
    """
    page = data.decode("utf-8", errors="replace")
    tables = re.findall(r"<table.*?</table>", page, flags=re.S)
    cost = [
        t
        for t in tables
        if re.search(r"Trust Funds Cost\s*</span>", t)
        and "Benefit<br>payments" in t.replace(" ", "")
    ]
    if len(cost) != 1:
        raise BackcastInputError(
            f"Table 4.A3 should hold one cost table; found {len(cost)}."
        )
    payments: dict[int, int] = {}
    for body in re.findall(r"<tr[^>]*>(.*?)</tr>", cost[0], flags=re.S):
        cells = [_cell_text(c) for c in re.findall(r"<td[^>]*>(.*?)</td>", body, re.S)]
        if len(cells) < 3 or not re.fullmatch(r"\d{4}", cells[0]):
            continue
        year = int(cells[0])
        if year in payments:
            raise BackcastInputError(f"Table 4.A3 repeats calendar year {year}.")
        payments[year] = _whole_number(cells[2], f"Table 4.A3 {year} benefits")
    if not payments:
        raise BackcastInputError("Table 4.A3 has no calendar-year rows.")
    return payments


def fns_snap_summary(data: bytes, fiscal_year: int) -> dict[str, float]:
    """FNS ``US Summary`` fiscal-year total row.

    Returns average monthly ``households`` and ``persons`` and annual
    ``benefits`` in dollars. Each must be a number of at least one: a
    national total below one household, person or dollar is not a total,
    and the workbook reader hands over a cell written with a decimal point
    or an exponent as a float (one written as digits as an integer), so a
    total below one would arrive already rounded (3e-324 and 7e-324 both
    read as 5e-324). A number of at least one is a float to one part in
    2**53.
    """
    try:
        import openpyxl
    except ImportError as error:  # pragma: no cover - present in the workspace
        raise BackcastInputError(
            "Reading the FNS SNAP workbooks needs openpyxl. It comes with the "
            "workspace's dev group (`uv sync`) and microcosm-build's uk extra; "
            "it is not in the us extra, so the uv.lock digest the primary-QRF "
            "worker identity pins stays unchanged."
        ) from error

    workbook = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    try:
        if "US Summary" not in workbook.sheetnames:
            raise BackcastInputError("The FNS workbook has no US Summary sheet.")
        rows = list(workbook["US Summary"].iter_rows(values_only=True))
    finally:
        workbook.close()
    title = " ".join(str(c) for row in rows[:3] for c in row if c is not None)
    if f"Fiscal Year {fiscal_year}" not in title:
        raise BackcastInputError(
            f"The FNS workbook does not describe fiscal year {fiscal_year}."
        )
    header = [str(c).strip() if c is not None else "" for c in rows[6]]
    if header[1:3] != ["Household", "Persons"]:
        raise BackcastInputError(
            f"The FNS US Summary header is {header[:4]}, not Household, Persons."
        )
    totals = [row for row in rows if row and str(row[0]).strip() == "Total"]
    if len(totals) != 1:
        raise BackcastInputError(
            f"The FNS US Summary should have one Total row; found {len(totals)}."
        )
    cells = tuple(totals[0][1:4])
    found = {}
    for label, cell in zip(("households", "persons", "benefits"), cells, strict=False):
        number = _as_float(cell)
        if number is None or not math.isfinite(number) or number < 1:
            raise BackcastInputError(
                f"The FNS US Summary Total row's {label} is {cell!r}, not a "
                "finite number of at least one."
            )
        found[label] = number
    if len(found) != 3:
        raise BackcastInputError(
            "The FNS US Summary Total row lacks households, persons or benefits."
        )
    return found


_CBO_VALUE = re.compile(rf"-?{_DIGITS}(?:\.\d+)?|\*{{1,2}}|n\.a\.")
_CBO_ROW = re.compile(r"(\S.*?)\s{2,}(\S.*)")
_CBO_STOPS = ("Page ", "PARTICIPATION", "KEY ASSUMPTIONS", "Average Monthly Benefit")


def _cbo_section(
    text: str, start: str
) -> dict[tuple[str, str], dict[int, float | None]]:
    """The rows of one section of a CBO baseline table's layout rendering.

    Keys are (heading, label); a heading is a line without values, such as
    "Survivors". Values are by the table's twelve year columns; ``*``,
    ``**`` and ``n.a.`` (under half a unit, or not applicable) are None.
    Each other value is read as the decimal it writes and refused when a
    float does not hold it to one part in 2**53 (:func:`_cbo_number`): a
    long decimal below a float's normal range would otherwise round, and
    two of them to one value.
    Every row must carry exactly as many values as the header has columns:
    the twelve years, then the two multi-year sums where the header has
    them, so a dropped or shifted cell is refused rather than misread.
    """
    lines = text.splitlines()
    begin = [i for i, line in enumerate(lines) if line.strip().startswith(start)]
    if len(begin) != 1:
        raise BackcastInputError(
            f"The CBO table has {len(begin)} sections {start!r}, not one."
        )
    years: tuple[int, ...] = ()
    columns = 0
    for line in reversed(lines[: begin[0]]):
        found = [int(token) for token in re.findall(r"\b(20\d\d)\b", line)]
        if len(found) >= 12:
            years, columns = tuple(found[:12]), len(found)
            break
    if (
        not years
        or years != tuple(range(years[0], years[0] + 12))
        or columns not in (12, 14)
    ):
        raise BackcastInputError(
            f"The CBO section {start!r} has no header of twelve consecutive years."
        )
    heading = ""
    rows: dict[tuple[str, str], dict[int, float | None]] = {}
    for line in lines[begin[0] + 1 :]:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(_CBO_STOPS) or stripped[0].isdigit():
            break
        match = _CBO_ROW.fullmatch(stripped)
        if match is None:
            heading = stripped
            continue
        label, rest = match.groups()
        tokens = rest.split()
        if len(tokens) != columns or not all(
            _CBO_VALUE.fullmatch(token) for token in tokens
        ):
            raise BackcastInputError(
                f"Cannot read the CBO row {stripped!r}: it needs {columns} values."
            )
        if (heading, label) in rows:
            raise BackcastInputError(f"The CBO table repeats {heading}: {label}.")
        rows[(heading, label)] = {
            year: (
                None
                if token in ("*", "**", "n.a.")
                else _cbo_number(token, f"{heading}: {label}", year)
            )
            for year, token in zip(years, tokens[: len(years)], strict=True)
        }
    if not rows:
        raise BackcastInputError(f"The CBO section {start!r} has no rows.")
    return rows


def _cbo_number(token: str, row: str, year: int) -> float:
    """A CBO value token as the float of the decimal it writes, refused when
    a float does not hold it to one part in 2**53 (:func:`_as_float`)."""
    number = _as_float(Decimal(token.replace(",", "")))
    if number is None:
        raise BackcastInputError(
            f"The CBO row {row} has {_number_text(token.replace(',', ''))} in "
            f"{year}, which a float does not hold to one part in 2**53."
        )
    return number


def _cbo_total(
    rows: Mapping[tuple[str, str], Mapping[int, float | None]], label: str
) -> Mapping[int, float | None]:
    found = [values for (_, row), values in rows.items() if row == label]
    if len(found) != 1:
        raise BackcastInputError(f"The CBO table has {len(found)} {label!r} rows.")
    return found[0]


def _check_cbo_sum(
    parts: Sequence[Mapping[int, float | None]],
    total: Mapping[int, float | None],
    what: str,
) -> None:
    # Each published value is rounded to the unit, so a sum of n parts may
    # differ from the published total by up to n / 2 units.
    for year, published in total.items():
        values = [part[year] for part in parts]
        if published is None or any(value is None for value in values):
            continue
        if abs(sum(values) - published) > len(values) / 2:
            raise BackcastInputError(
                f"CBO {what} for {year} sum to {sum(values):,.0f}, not the "
                f"published {published:,.0f}."
            )


_CBO_BENEFICIARIES = "Beneficiaries on December 31"
_CBO_AVERAGES = "Average Monthly Benefit on December 31"


def cbo_beneficiaries(oasi: str, di: str) -> dict[str, dict[int, tuple[float, float]]]:
    """CBO's December beneficiaries and monthly benefits by Social Security type.

    ``oasi`` and ``di`` are the layout renderings of CBO's OASI (51308) and DI
    (51307) baseline tables. Returns, for each of ``SOCIAL_SECURITY_COLUMNS``,
    each year's (people, monthly benefits in dollars): the sum over the
    type's rows of count × average. A year in which a row is published only
    as fewer than 500 people is left out of its type. The all-types count is
    :func:`cbo_total_beneficiaries`.
    """
    counts = {
        "oasi": _cbo_section(oasi, _CBO_BENEFICIARIES),
        "di": _cbo_section(di, _CBO_BENEFICIARIES),
    }
    averages = {
        "oasi": _cbo_section(oasi, _CBO_AVERAGES),
        "di": _cbo_section(di, _CBO_AVERAGES),
    }
    oasi_rows = [
        values
        for (heading, label), values in counts["oasi"].items()
        if heading in ("Retired Workers and Families", "Survivors")
        and label != "Total Beneficiaries"
    ]
    _check_cbo_sum(
        oasi_rows,
        _cbo_total(counts["oasi"], "Total Beneficiaries"),
        "OASI beneficiaries",
    )
    di_counts = counts["di"]
    _check_cbo_sum(
        [
            di_counts[("Disabled Workers", "Men")],
            di_counts[("Disabled Workers", "Women")],
        ],
        di_counts[("Disabled Workers", "All Disabled Workers")],
        "disabled workers",
    )
    _check_cbo_sum(
        [
            di_counts[("Disabled Workers", label)]
            for label in ("All Disabled Workers", "Spouses", "Children")
        ],
        _cbo_total(di_counts, "Total Beneficiaries"),
        "DI beneficiaries",
    )
    result: dict[str, dict[int, tuple[float, float]]] = {}
    for column, rows in CBO_COMPONENT_ROWS.items():
        by_year: dict[int, tuple[float, float]] = {}
        years = set.intersection(
            *(set(counts[table][tuple(key)]) for table, *key in rows)
        )
        for year in sorted(years):
            people = [counts[table][tuple(key)][year] for table, *key in rows]
            dollars = [averages[table][tuple(key)][year] for table, *key in rows]
            if any(value is None for value in (*people, *dollars)):
                continue
            by_year[year] = (
                1_000.0 * sum(people),
                1_000.0 * sum(p * d for p, d in zip(people, dollars, strict=True)),
            )
        if not by_year:
            raise BackcastInputError(f"CBO's tables give no year for {column}.")
        result[column] = by_year
    return result


def cbo_total_beneficiaries(oasi: str, di: str) -> dict[int, float]:
    """CBO's December OASDI beneficiaries by year: the published OASI and DI
    "Total Beneficiaries" rows, summed (people).

    Read from the published totals, not the sum of the types: a type row
    published only as fewer than 500 people leaves the types incomplete but
    not the totals.
    """
    totals = [
        _cbo_total(_cbo_section(text, _CBO_BENEFICIARIES), "Total Beneficiaries")
        for text in (oasi, di)
    ]
    result = {}
    for year in sorted(set(totals[0]) & set(totals[1])):
        values = [total[year] for total in totals]
        if any(value is None for value in values):
            raise BackcastInputError(f"CBO's total beneficiaries lack {year}.")
        result[year] = 1_000.0 * sum(values)
    if not result:
        raise BackcastInputError("CBO's tables give no total beneficiaries.")
    return result


def cbo_di_benefit_outlays(di: str) -> dict[int, float]:
    """CBO's DI benefit outlays by fiscal year, in billions of dollars.

    Regular plus retroactive benefits (51307), the line to compare with DI
    benefit dollars; vocational rehabilitation and other outlays are left out.
    It is the reference line for DI dollars that the future-years design
    asks for. No scorecard row uses it: its years are fiscal years and the
    frame's are calendar years, and a calendar-year total is never scored
    against fiscal-year values.
    """
    rows = _cbo_section(di, "Components of the Social Security Disability")
    regular = _cbo_total(rows, "Estimated Outlays for Regular Benefits")
    retroactive = _cbo_total(rows, "Estimated Outlays for Retroactive Benefits")
    outlays = {}
    for year, value in regular.items():
        if value is None or retroactive[year] is None:
            raise BackcastInputError(f"CBO's DI outlays lack fiscal year {year}.")
        outlays[year] = value + retroactive[year]
    return outlays


# --------------------------------------------------------------------------
# Quantities
# --------------------------------------------------------------------------

_SEXES = (("male", False), ("female", True))
_AGE_GROUPS = (("under_18", 0, 17), ("18_to_64", 18, 64), ("65_plus", 65, None))


def _population_quantities() -> tuple[Quantity, ...]:
    quantities = [
        Quantity(
            name="census_population_total",
            family="census",
            entity="person",
            metrics=(COUNT,),
            count_margin=(AGE_CELL_COLUMN, "is_female"),
            description="Resident population, July 1.",
        )
    ]
    for group, low, high in _AGE_GROUPS:
        for sex, female in _SEXES:
            quantities.append(
                Quantity(
                    name=f"census_population_{group}_{sex}",
                    family="census",
                    entity="person",
                    metrics=(COUNT,),
                    # Group bounds fall on cell bounds, so the cell column
                    # selects exactly the ages in the group.
                    filters=(
                        Filter(AGE_CELL_COLUMN, low=low, high=high),
                        Filter("is_female", values=(female,)),
                    ),
                    count_margin=(AGE_CELL_COLUMN, "is_female"),
                    description=f"Resident {sex} population aged {group}, July 1.",
                )
            )
    return tuple(quantities)


def _social_security_quantities() -> tuple[Quantity, ...]:
    by_type = tuple(
        Quantity(
            name=f"ssa_{column.removeprefix('social_security_')}",
            family="ssa",
            entity="person",
            metrics=(COUNT, AMOUNT, AVERAGE),
            amount_columns=(column,),
            description=(
                f"People with {column} > 0 and its sum, against SSA's December "
                "beneficiaries and monthly benefits of the matching types."
            ),
        )
        for column in SOCIAL_SECURITY_COLUMNS
    )
    return (
        *by_type,
        Quantity(
            name="ssa_beneficiaries",
            family="ssa",
            entity="person",
            metrics=(COUNT,),
            amount_columns=SOCIAL_SECURITY_COLUMNS,
            description="People with any Social Security benefit.",
        ),
        Quantity(
            name="ssa_oasdi_benefit_payments",
            family="ssa",
            entity="person",
            metrics=(AMOUNT,),
            amount_columns=SOCIAL_SECURITY_COLUMNS,
            description="Calendar-year OASDI benefit payments.",
        ),
    )


def _snap_quantities() -> tuple[Quantity, ...]:
    note = (
        " Reads the frame's spm_unit `snap` column, an engine output: a frame "
        "of survey inputs alone lacks it."
    )
    return (
        Quantity(
            name="fns_snap_households",
            family="fns",
            entity="spm_unit",
            metrics=(COUNT, AMOUNT, AVERAGE),
            amount_columns=("snap",),
            description="SPM units receiving SNAP and their benefits." + note,
        ),
        Quantity(
            name="fns_snap_persons",
            family="fns",
            entity="person",
            metrics=(COUNT,),
            amount_columns=("snap",),
            description="People in SPM units receiving SNAP." + note,
        ),
    )


def _soi_quantities() -> tuple[Quantity, ...]:
    return (
        Quantity(
            name="soi_wages",
            family="soi",
            entity="tax_unit",
            metrics=(COUNT, AMOUNT, AVERAGE),
            amount_columns=("employment_income_before_lsr",),
            description=(
                "Tax units with wages and their total, against SOI Table 1.4 "
                "returns with wages and total wages."
            ),
        ),
    )


def _cbo_quantities() -> tuple[Quantity, ...]:
    by_type = tuple(
        Quantity(
            name=f"cbo_{column.removeprefix('social_security_')}",
            family="cbo",
            entity="person",
            metrics=(COUNT, AMOUNT, AVERAGE),
            amount_columns=(column,),
            description=(
                f"People with {column} > 0 and its sum, against CBO's projected "
                "December beneficiaries and monthly benefits of the matching "
                "types; scored only where SSA's snapshots do not cover both years."
            ),
        )
        for column in SOCIAL_SECURITY_COLUMNS
    )
    return (
        *by_type,
        Quantity(
            name="cbo_beneficiaries",
            family="cbo",
            entity="person",
            metrics=(COUNT,),
            amount_columns=SOCIAL_SECURITY_COLUMNS,
            description="People with any Social Security benefit, against CBO.",
        ),
    )


US_QUANTITIES: tuple[Quantity, ...] = (
    *_population_quantities(),
    *_social_security_quantities(),
    *_cbo_quantities(),
    *_snap_quantities(),
    *_soi_quantities(),
)


def us_quantity(name: str) -> Quantity:
    """The US quantity of this name, read as its characters, so a name's own
    comparison never picks another quantity."""
    text = _text(name)
    if text is None:
        raise BackcastInputError(f"A US quantity name is a string, not {_typed(name)}.")
    for quantity in US_QUANTITIES:
        if quantity.name == text:
            return quantity
    raise BackcastInputError(
        f"No US quantity {text!r}; known: {[q.name for q in US_QUANTITIES]}."
    )


# --------------------------------------------------------------------------
# Actuals
# --------------------------------------------------------------------------

_CENSUS_NOTE = (
    "July 1 resident population, which includes people in institutions; the "
    "CPS ASEC universe leaves most of them out."
)
_SNAPSHOT_NOTE = (
    "December current-pay beneficiaries, and December monthly benefits times "
    "12; the frame holds people who received a benefit during the year and "
    "the year's amounts."
)
_PAYMENTS_NOTE = (
    "Calendar-year payments, including benefits paid abroad and retroactive "
    "lump sums. 2025 may include retroactive amounts under the Social "
    "Security Fairness Act (inferred; no committed capture separates them)."
)
_CBO_BASELINE_NOTE = (
    "CBO February 2026 baseline projection, not an outturn: December "
    "beneficiaries, and December monthly benefits (count × average) times 12; "
    "scored only where SSA's December snapshots do not cover both years."
)
_SNAP_NOTE = (
    "Fiscal-year average monthly households and persons and annual benefits; "
    "FNS households are SNAP cases, not SPM units."
)


def _census_actuals(
    population: pd.DataFrame, capture: Capture, years: Iterable[int]
) -> list[Actual]:
    actuals = []
    available = set(population["year"])
    for year in years:
        if year not in available:
            continue
        rows = population[population["year"] == year]
        total = rows[(rows["sex"] == 0) & (rows["age"] == 999)]["count"].sum()
        actuals.append(
            Actual(
                quantity="census_population_total",
                year=year,
                period="july_1",
                values={COUNT: total},
                source=capture.source(f"SEX=0, AGE=999, POPESTIMATE{year}"),
                level_comparable=False,
                note=_CENSUS_NOTE,
                series=CENSUS_SERIES,
                kind=OUTTURN,
            )
        )
        for group, low, high in _AGE_GROUPS:
            top = 100 if high is None else high
            for sex, female in _SEXES:
                code = 2 if female else 1
                count = rows[(rows["sex"] == code) & rows["age"].between(low, top)][
                    "count"
                ].sum()
                actuals.append(
                    Actual(
                        quantity=f"census_population_{group}_{sex}",
                        year=year,
                        period="july_1",
                        values={COUNT: count},
                        source=capture.source(
                            f"SEX={code}, AGE {low}-{top} summed, POPESTIMATE{year}"
                        ),
                        level_comparable=False,
                        note=_CENSUS_NOTE,
                        series=CENSUS_SERIES,
                        kind=OUTTURN,
                    )
                )
    return actuals


def _snapshot_actuals(year: int, captures: Mapping[str, Capture]) -> list[Actual]:
    name = _snapshot_capture(year)
    rows = ssa_snapshot_table_2(read_capture(name, captures), year)
    capture = captures[name]
    actuals = []
    for column, labels in SSA_COMPONENT_ROWS.items():
        actuals.append(
            Actual(
                quantity=f"ssa_{column.removeprefix('social_security_')}",
                year=year,
                period="december",
                values={
                    COUNT: 1_000.0 * sum(rows[label][0] for label in labels),
                    AMOUNT: 12e6 * sum(rows[label][1] for label in labels),
                },
                source=capture.source(
                    "Table 2, rows " + ", ".join(labels) + ": number (thousands) "
                    "and total monthly benefits (millions of dollars)"
                ),
                level_comparable=False,
                note=_SNAPSHOT_NOTE,
                series=SSA_SNAPSHOT_SERIES,
                kind=OUTTURN,
            )
        )
    actuals.append(
        Actual(
            quantity="ssa_beneficiaries",
            year=year,
            period="december",
            values={COUNT: 1_000.0 * rows["total"][0]},
            source=capture.source("Table 2, row Total: number (thousands)"),
            level_comparable=False,
            note=_SNAPSHOT_NOTE,
            series=SSA_SNAPSHOT_SERIES,
            kind=OUTTURN,
        )
    )
    return actuals


def _payment_actuals(
    years: Iterable[int], captures: Mapping[str, Capture]
) -> list[Actual]:
    payments = ssa_benefit_payments(
        read_capture(SSA_BENEFIT_PAYMENTS_CAPTURE, captures)
    )
    capture = captures[SSA_BENEFIT_PAYMENTS_CAPTURE]
    return [
        Actual(
            quantity="ssa_oasdi_benefit_payments",
            year=year,
            period="calendar_year",
            values={AMOUNT: 1e6 * payments[year]},
            source=capture.source(
                f"Trust Funds Cost table, calendar year {year}, benefit payments "
                "(millions of dollars)"
            ),
            level_comparable=False,
            note=_PAYMENTS_NOTE,
            series=SSA_PAYMENTS_SERIES,
            kind=OUTTURN,
        )
        for year in years
        if year in payments
    ]


def _cbo_rendering(name: str, captures: Mapping[str, Capture]) -> tuple[str, str]:
    """A CBO table's layout rendering, with the PDF's digest checked too."""
    read_capture(name, captures)
    rendering = name.removesuffix(".pdf") + CBO_RENDERING_SUFFIX
    if captures.get(rendering) is None or captures[rendering].rendered_from != name:
        raise BackcastInputError(f"No committed rendering of {name!r}.")
    text = read_capture(rendering, captures).decode("utf-8")
    return text, (
        f"read from its {captures[rendering].renderer} rendering {rendering} "
        f"(sha256 {captures[rendering].sha256})"
    )


def _cbo_actuals(years: Sequence[int], captures: Mapping[str, Capture]) -> list[Actual]:
    """CBO's projected December stocks, each marked a projection.

    A row read from both tables (dependents, and the all-types total) cites
    the OASI table as its source and the DI table in its locator.
    """
    oasi, oasi_note = _cbo_rendering(CBO_OASI_CAPTURE, captures)
    di, di_note = _cbo_rendering(CBO_DI_CAPTURE, captures)
    renderings = {"oasi": oasi_note, "di": di_note}
    names = {"oasi": CBO_OASI_CAPTURE, "di": CBO_DI_CAPTURE}

    def source(tables: Sequence[str], rows: str, year: int) -> Source:
        first, *others = sorted(set(tables), key=("oasi", "di").index)
        also = ""
        for table in others:
            capture = captures[names[table]]
            also += (
                f"; also {table.upper()} table {capture.original_url or capture.url} "
                f"(sha256 {capture.sha256})"
            )
        read = "; ".join(f"{t.upper()} {renderings[t]}" for t in (first, *others))
        return captures[names[first]].source(
            f"Beneficiaries and Average Monthly Benefit on December 31, {year}, "
            f"rows {rows}{also}; {read}"
        )

    actuals = []
    for column, by_year in cbo_beneficiaries(oasi, di).items():
        rows = CBO_COMPONENT_ROWS[column]
        labels = "; ".join(
            f"{t.upper()} {heading}: {label}" for t, heading, label in rows
        )
        for year in years:
            if year not in by_year:
                continue
            people, monthly = by_year[year]
            actuals.append(
                Actual(
                    quantity=f"cbo_{column.removeprefix('social_security_')}",
                    year=year,
                    period="december",
                    values={COUNT: people, AMOUNT: 12 * monthly},
                    source=source([t for t, *_ in rows], labels, year),
                    level_comparable=False,
                    note=_CBO_BASELINE_NOTE,
                    series=CBO_BASELINE_SERIES,
                    kind=PROJECTION,
                )
            )
    totals = cbo_total_beneficiaries(oasi, di)
    for year in years:
        if year not in totals:
            continue
        actuals.append(
            Actual(
                quantity="cbo_beneficiaries",
                year=year,
                period="december",
                values={COUNT: totals[year]},
                source=source(
                    ("oasi", "di"),
                    "OASI Total Beneficiaries; DI Total Beneficiaries",
                    year,
                ),
                level_comparable=False,
                note=_CBO_BASELINE_NOTE,
                series=CBO_BASELINE_SERIES,
                kind=PROJECTION,
            )
        )
    return actuals


def _snap_actuals(year: int, captures: Mapping[str, Capture]) -> list[Actual]:
    name = _snap_capture(year)
    summary = fns_snap_summary(read_capture(name, captures), year)
    source = captures[name].source(
        "US Summary sheet, Total row: Participation Household and Persons "
        "(average monthly), Cost (annual dollars)"
    )
    return [
        Actual(
            quantity="fns_snap_households",
            year=year,
            period="fiscal_year",
            values={COUNT: summary["households"], AMOUNT: summary["benefits"]},
            source=source,
            level_comparable=False,
            note=_SNAP_NOTE,
            series=FNS_SNAP_SERIES,
            kind=OUTTURN,
        ),
        Actual(
            quantity="fns_snap_persons",
            year=year,
            period="fiscal_year",
            values={COUNT: summary["persons"]},
            source=source,
            level_comparable=False,
            note=_SNAP_NOTE,
            series=FNS_SNAP_SERIES,
            kind=OUTTURN,
        ),
    ]


#: SOI Table 1.4 wage measures in the Chronicle feed.
SOI_WAGE_MEASURES: Mapping[str, str] = {
    "wages_salaries_returns": COUNT,
    "wages_salaries_amount": AMOUNT,
}


def _given_years(years: Iterable[Any], what: str) -> list[int]:
    """``years`` read once, each an integer by exact type (``_is_integer``):
    a boolean, a float, a subclass or a NumPy duration is refused, by name,
    rather than converted."""
    given = list(_read_collection(years, what, BackcastInputError, names=False))
    bad = [year for year in given if not _is_integer(year)]
    if bad:
        raise BackcastInputError(
            f"{what} must be integers: {', '.join(_typed(year) for year in bad)}."
        )
    return [int(year) for year in given]


def chronicle_soi_actuals(
    facts_path: str | Path,
    *,
    years: Iterable[int],
    expected_sha256: str | None = None,
) -> list[Actual]:
    """SOI wage actuals from a Chronicle ``consumer_facts.jsonl``.

    The file's sha256 must equal ``expected_sha256``, by default the pinned
    feed's ``facts_sha256`` (``us/chronicle_feed.json``). Each year needs
    exactly one all-returns row per measure in :data:`SOI_WAGE_MEASURES` from
    record set ``irs_soi.ty<year>.table_1_4``. A year with some of the
    measures and not others is refused. A year the feed lacks is skipped,
    and :func:`run_us_backcast` then reports the quantity as not scored; a
    feed with no wage rows for any of ``years`` (both years of a run) is
    refused. Each line is read as :func:`read_series` reads a file: a
    repeated key is refused, and numbers are read as the decimals the
    file writes and checked by :class:`Actual`, so a value past a float's
    range is refused, as is one below its normal range that a float holds
    only rounded by more than one part in 2**53 (a file of another digest
    may hold one); one below it that rounds by less passes.
    """
    from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed

    wanted = set(_given_years(years, "years"))
    pin = load_us_chronicle_feed()
    if expected_sha256 is None:
        expected = pin.facts_sha256
    else:
        # Read as its characters, so its own comparison never passes a file.
        expected = _text(expected_sha256)
        if expected is None or not _SHA256.match(expected):
            raise BackcastInputError(
                "expected_sha256 is a sha256 digest in lowercase hex, not "
                f"{_typed(expected_sha256)}."
            )
    path = _read_path(facts_path, "The Chronicle facts")
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise BackcastInputError(
            f"Chronicle facts {path} have sha256 {digest}, not the pinned {expected}."
        )
    found: dict[tuple[int, str], dict[str, Any]] = {}
    carried: set[int] = set()
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line, object_pairs_hook=_unique_object, parse_float=Decimal)
        layout = row.get("layout") or {}
        period = row.get("period") or {}
        measure = layout.get("measure_id")
        year = period.get("value")
        if (
            measure not in SOI_WAGE_MEASURES
            or period.get("type") != "tax_year"
            or type(year) is not int
            or layout.get("record_set_id") != f"irs_soi.ty{year}.table_1_4"
            or layout.get("source_row_id") != "all"
        ):
            continue
        carried.add(int(year))
        if year not in wanted:
            continue
        if row.get("schema_version") not in pin.consumer_fact_schema_versions:
            raise BackcastInputError(
                f"Chronicle SOI row {row.get('aggregate_fact_key')!r} has schema "
                f"{row.get('schema_version')!r}, not the pin's "
                f"{list(pin.consumer_fact_schema_versions)}."
            )
        key = (int(year), measure)
        if key in found:
            raise BackcastInputError(
                f"Chronicle facts hold two SOI Table 1.4 {measure} rows for {year}."
            )
        found[key] = row
    actuals = []
    url = (
        f"https://github.com/{pin.source_repo}/tree/{pin.source_commit}/"
        "packages/irs_soi/table_1_4"
    )
    for year in sorted(wanted):
        rows = {m: found.get((year, m)) for m in SOI_WAGE_MEASURES}
        if all(row is None for row in rows.values()):
            continue
        missing = sorted(m for m, row in rows.items() if row is None)
        if missing:
            raise BackcastInputError(
                f"Chronicle facts for SOI {year} lack Table 1.4 measures {missing}."
            )
        keys = ", ".join(rows[m]["aggregate_fact_key"] for m in SOI_WAGE_MEASURES)
        actuals.append(
            Actual(
                quantity="soi_wages",
                year=year,
                period="tax_year",
                values={
                    metric: rows[measure]["value"]
                    for measure, metric in SOI_WAGE_MEASURES.items()
                },
                source=Source(
                    url=url,
                    retrieved=_chronicle_pin_date(pin.build),
                    sha256=digest,
                    locator=f"Chronicle consumer facts {keys}",
                    publisher="IRS Statistics of Income, via Chronicle",
                ),
                level_comparable=False,
                note=(
                    "Returns with wages and total wages (Publication 1304 Table "
                    "1.4); CPS tax units include non-filers."
                ),
                series=SOI_WAGES_SERIES,
                kind=OUTTURN,
            )
        )
    if not actuals:
        raise BackcastInputError(
            f"Chronicle facts {path} carry no SOI Table 1.4 wage rows for "
            f"{sorted(wanted)}; they carry tax years {sorted(carried)}."
        )
    return actuals


def _chronicle_pin_date(build: str) -> str:
    """The pinned Chronicle commit's merge date, as the pin's build note states it."""
    match = re.search(r"\((?:the merge of [^,]+, )?(\d{1,2}) (\w+) (\d{4})\)", build)
    months = {
        "Jan": 1,
        "Feb": 2,
        "Mar": 3,
        "Apr": 4,
        "May": 5,
        "Jun": 6,
        "Jul": 7,
        "Aug": 8,
        "Sep": 9,
        "Oct": 10,
        "Nov": 11,
        "Dec": 12,
    }
    if match is None or match.group(2)[:3] not in months:
        raise BackcastInputError(
            "The Chronicle pin's build note does not state its commit date."
        )
    day, month, year = int(match.group(1)), months[match.group(2)[:3]], match.group(3)
    return f"{year}-{month:02d}-{day:02d}"


def us_actuals(
    years: Iterable[int],
    *,
    chronicle_facts: str | Path | None = None,
    chronicle_sha256: str | None = None,
    captures: Mapping[str, Capture] | None = None,
) -> ActualSet:
    """Every US actual available for ``years``, parsed from the captures.

    A year a source does not cover is left out; the harness then refuses a
    quantity that lacks it, and :func:`run_us_backcast` reports it skipped.
    """
    years = sorted(set(_given_years(years, "years")))
    captures = load_captures() if captures is None else _read_captures(captures)
    population = census_population(read_capture(CENSUS_CAPTURE, captures))
    actuals = _census_actuals(population, captures[CENSUS_CAPTURE], years)
    for year in years:
        if _snapshot_capture(year) in captures:
            actuals += _snapshot_actuals(year, captures)
        if _snap_capture(year) in captures:
            actuals += _snap_actuals(year, captures)
    actuals += _payment_actuals(years, captures)
    # CBO projects December stocks; they stand in only for a pair of years
    # SSA's snapshots do not both cover, and then for every year, so both
    # years of a growth come from one series.
    if any(_snapshot_capture(year) not in captures for year in years):
        actuals += _cbo_actuals(years, captures)
    if chronicle_facts is not None:
        actuals += chronicle_soi_actuals(
            chronicle_facts, years=years, expected_sha256=chronicle_sha256
        )
    return ActualSet(actuals)


# --------------------------------------------------------------------------
# Base frame, inputs and methods
# --------------------------------------------------------------------------


def with_age_cells(frame: Frame) -> Frame:
    """``frame`` with each person's SSA age cell in :data:`AGE_CELL_COLUMN`.

    The raw ``age`` column is kept. Any US frame scored with the Census
    quantities or reweighted to Census or SSA cells needs this column: a
    survey frame for a survey-to-survey backcast as much as a release.
    Each age is read by its exact value and capped at the age top before
    the builder's ``age_cells`` reads it (:func:`_capped_ages`), which reads
    ages as floats: a decimal age just under 18 would round to 18 and pass
    for a whole number.
    """
    person = frame.person
    if "age" not in person.columns:
        raise BackcastInputError(
            "Cannot place persons in age cells: the frame has no person age."
        )
    capped = _capped_ages(person["age"])
    try:
        cells = age_cells(pd.Series(capped, index=person.index))
    except (KeyError, ValueError) as error:
        raise BackcastInputError(
            f"Cannot place persons in age cells: {error}"
        ) from error
    return frame.with_columns(frame.schema.person_entity, **{AGE_CELL_COLUMN: cells})


def _capped_ages(column: pd.Series) -> np.ndarray:
    """Each person's age as an int64, read by its exact value and capped at
    :data:`_SSA_AGE_TOP` (85 and over share a cell) before anything converts
    it, so no age is rounded first. An age must be a whole, nonnegative
    number: an integer of a NumPy integer column, a value of a NumPy float
    column, or, in any other column (:func:`_column_values`), a value of a
    type :func:`_exact` reads (a Python or NumPy integer or float, a
    ``Fraction`` or a ``Decimal``). A boolean is not an age, nor is a
    missing value, NaN, an infinity, a date, a duration or a string; each is
    refused by name."""
    values = _column_values(column)
    kind = values.dtype.kind
    bad: list[Any] = []
    if kind in "iu":
        if (values < 0).any():
            bad = values[values < 0][:3].tolist()
        else:
            return np.minimum(values, _SSA_AGE_TOP).astype(np.int64)
    elif kind == "f":
        whole = np.isfinite(values) & (np.floor(values) == values) & (values >= 0)
        if whole.all():
            return np.minimum(values, _SSA_AGE_TOP).astype(np.int64)
        bad = values[~whole][:3].tolist()
    elif kind == "O":
        capped = np.zeros(len(values), dtype=np.int64)
        for at, value in enumerate(values):
            exact = (
                None
                if type(value) is bool or type(value) is np.bool_
                else _exact(value)
            )
            if exact is None or exact.denominator != 1 or exact < 0:
                bad.append(value)
                if len(bad) == 3:
                    break
                continue
            capped[at] = min(exact.numerator, _SSA_AGE_TOP)
        if not bad:
            return capped
    else:
        raise BackcastInputError(
            "Cannot place persons in age cells: age must be a whole "
            f"nonnegative number for every person; its values are {values.dtype}."
        )
    shown = ", ".join(_typed(value) for value in bad)
    raise BackcastInputError(
        "Cannot place persons in age cells: age must be a whole nonnegative "
        f"number for every person, not {shown}."
    )


def _read_path(value: Any, what: str) -> Path:
    """A path given as a string or a path-like object, read once: a string as
    its characters (:func:`_text`), a path-like object through its
    ``__fspath__`` once, the result read as characters. The file the harness
    opens, and the one it names, are then the ones those characters name; a
    string type's own ``__str__`` could otherwise open another file."""
    text = _text(value)
    if text is None:
        try:
            given = os.fspath(value)
        except TypeError as error:
            raise BackcastInputError(
                f"{what} is a path, not {_typed(value)}."
            ) from error
        text = _text(given)
        if text is None:
            raise BackcastInputError(f"{what} is a text path, not {_typed(given)}.")
    return Path(text)


def read_us_base_frame(path: str | Path, base_year: int) -> Frame:
    """A national Microcosm US release H5 as a frame, without the engine.

    The file must carry a table-format ``_time_period`` equal to
    ``base_year`` and store only household weights, as the annual builder
    requires of its base. The frame gains :data:`AGE_CELL_COLUMN`
    (:func:`with_age_cells`).
    """
    if not _is_integer(base_year):
        raise BackcastInputError(
            f"The base year must be an integer, not {_typed(base_year)}."
        )
    base_year = int(base_year)
    path = _read_path(path, "The base H5")
    with pd.HDFStore(str(path), "r") as store:
        if "/_time_period" not in store.keys():
            raise BackcastInputError(f"{path} has no _time_period metadata.")
        period = store["_time_period"]
        if (
            len(period) != 1
            or not _is_integer(period.iloc[0])
            or int(period.iloc[0]) != int(base_year)
        ):
            raise BackcastInputError(
                f"{path} describes {list(period)}, not base year {base_year}."
            )
        # A release file stores the four Social Security amounts under their
        # ``_reported`` names; the build code uses the build names.
        tables = build_tables(
            {entity: read_frame_table(store, entity) for entity in US_SCHEMA.entities}
        )
    if "household_weight" not in tables["household"]:
        raise BackcastInputError(f"{path} stores no household_weight.")
    # Read as the harness reads a column: a weight a float does not hold
    # exactly, or one that is not finite, is refused by name.
    weights = _float_values(
        _column_values(tables["household"].pop("household_weight")),
        "household_weight",
        "the weights would carry the rounded value",
    )
    stray = sorted(
        f"{entity}.{column}"
        for entity, table in tables.items()
        for column in table.columns
        if column.endswith("_weight")
        and column.removesuffix("_weight") in US_SCHEMA.entities
    )
    if stray:
        raise BackcastInputError(f"{path} must store only household weights: {stray}.")
    return with_age_cells(
        Frame(
            tables,
            US_SCHEMA,
            {"household": Weights(weights, WeightKind.CALIBRATED)},
            metadata={"time_period": int(base_year)},
        )
    )


def _year_map(values: Any, what: str) -> dict[int, float]:
    if not isinstance(values, Mapping):
        raise BackcastInputError(f"{what} is not an object of years to values.")
    result = {}
    for year, value in values.items():
        if not re.fullmatch(r"[0-9]{4}", str(year)):
            raise BackcastInputError(f"{what} has a non-year key {year!r}.")
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            raise BackcastInputError(f"{what} {year} is not a number: {value!r}.")
        number = _as_float(value)
        if number is not None and math.isfinite(number):
            result[int(year)] = number
            continue
        if number is not None or (isinstance(value, Decimal) and not value.is_finite()):
            raise BackcastInputError(f"{what} {year} is not finite.")
        if isinstance(value, int):
            raise BackcastInputError(
                f"{what} {year} is an integer too large for a float."
            )
        if abs(value) > 1:
            raise BackcastInputError(
                f"{what} {year} is {_number_text(value)}, past a float's range."
            )
        raise BackcastInputError(
            f"{what} {year} is {_number_text(value)}, which a float holds only "
            f"as {float(value)!r}, more than one part in 2**53 away: below a "
            "float's normal range rounding is not relative."
        )
    return result


def _number_text(value: Any) -> str:
    """A number as the file writes it, shortened to 17 significant digits
    when it runs long."""
    text = str(value)
    return text if len(text) <= 32 else format(Decimal(value), ".17g")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object, refused when it repeats a key (``json`` keeps the last)."""
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise BackcastInputError(f"A JSON object repeats the key {key!r}.")
        seen[key] = value
    return seen


def _identifier(value: Any, what: str) -> str:
    """A series identifier or name: a non-empty string with no surrounding
    spaces, read as its characters before it is checked, never coerced or
    stripped."""
    plain = _text(value)
    if plain is None or not plain.strip() or plain != plain.strip():
        raise BackcastInputError(
            f"{what} must be a non-empty string with no surrounding spaces, "
            f"not {_typed(value)}."
        )
    return plain


def _string_map(value: Any, what: str) -> dict[str, str]:
    """A mapping of names to identifiers, each read as its characters; a
    key that reads as one already given is refused."""
    if not isinstance(value, Mapping):
        raise BackcastInputError(f"{what} is not an object.")
    read: dict[str, str] = {}
    for key, item in list(value.items()):
        name = _identifier(key, f"{what} key")
        if name in read:
            raise BackcastInputError(f"{what} names {name!r} more than once.")
        read[name] = _identifier(item, f"{what}[{name!r}]")
    return read


def _read_series_inputs(chosen: Any) -> SeriesInputs:
    """Series inputs read once, as the harness reads its own: of their class
    exactly, the series of theirs with names, years and values read
    (:func:`~microcosm.calibrate.backcast._checked_tables`), and every name,
    identifier and column a plain string, so a value's own comparison, hash
    or method never picks a series or its role. Later steps read this copy."""
    if type(chosen) is not SeriesInputs:
        raise BackcastInputError(
            f"Series inputs must be a SeriesInputs, not a {type(chosen).__name__}."
        )
    if type(chosen.series) is not SeriesProjection:
        raise BackcastInputError(
            "SeriesInputs.series must be a SeriesProjection, not a "
            f"{type(chosen.series).__name__}."
        )
    series = replace(
        chosen.series,
        totals=_checked_tables(chosen.series.totals, "totals"),
        indices=_checked_tables(chosen.series.indices, "indices"),
    )
    if not isinstance(chosen.column_series, Mapping):
        raise BackcastInputError("SeriesInputs.column_series is not a mapping.")
    column_series: dict[str, str] = {}
    for column, name in list(chosen.column_series.items()):
        plain = _text(column)
        if not plain or plain in column_series:
            raise BackcastInputError(
                "SeriesInputs.column_series maps a column that is not a "
                f"non-empty string, or one given twice: {_typed(column)}."
            )
        column_series[plain] = _identifier(name, f"column_series[{plain!r}]")
    if not isinstance(chosen.total_columns, Mapping):
        raise BackcastInputError("SeriesInputs.total_columns is not a mapping.")
    total_columns: dict[str, tuple[str, ...]] = {}
    for name, columns in list(chosen.total_columns.items()):
        plain = _identifier(name, "total_columns key")
        if plain in total_columns:
            raise BackcastInputError(f"total_columns names {plain!r} more than once.")
        total_columns[plain] = _read_collection(
            columns, f"total_columns[{plain!r}]", BackcastInputError
        )
    source = _text(chosen.source)
    if source is None:
        raise BackcastInputError(
            f"SeriesInputs.source is a string, not {_typed(chosen.source)}."
        )
    return replace(
        chosen,
        series=series,
        column_series=MappingProxyType(column_series),
        series_ids=MappingProxyType(_string_map(chosen.series_ids, "series_ids")),
        source=source,
        population_series=None
        if chosen.population_series is None
        else _identifier(chosen.population_series, "population_series"),
        projected_inputs=frozenset(
            _read_collection(
                chosen.projected_inputs,
                "projected_inputs",
                BackcastInputError,
                item="input name",
            )
        ),
        total_columns=MappingProxyType(total_columns),
    )


@dataclass(frozen=True)
class SeriesInputs:
    """National series for a backcast, and the series identifier of each."""

    series: SeriesProjection
    column_series: Mapping[str, str]
    series_ids: Mapping[str, str]
    source: str
    population: Mapping[int, float] | None = None
    population_series: str | None = None
    #: Inputs whose target-year values are projections, by slot: the name of
    #: a total or an index, or
    #: :data:`~microcosm.calibrate.backcast.POPULATION_INPUT`.
    projected_inputs: frozenset[str] = frozenset()
    #: ``total name -> columns`` the total measures, when fewer than every
    #: column that follows it (``ProjectionInputs.total_columns``).
    total_columns: Mapping[str, tuple[str, ...]] = MappingProxyType({})


_SERIES_KEYS = {
    "totals",
    "indices",
    "column_series",
    "series_ids",
    "population",
    "population_series",
    "projected_inputs",
    "source",
    "total_columns",
}


def read_series(path: str | Path) -> SeriesInputs:
    """A series file.

    Keys: ``totals`` and ``indices`` (``name -> {year: value}``),
    ``column_series`` (``column -> name``), ``series_ids`` (``total name ->
    series identifier``, exactly one for every total), an optional
    ``total_columns`` (``total name -> [columns]``, the columns a total
    measures when fewer than every column that follows it), an optional
    ``population`` (total population by year) with its
    ``population_series``, an optional ``projected_inputs`` (the inputs
    whose target-year values are projections: names of totals and indices,
    and ``"population"`` for the population), and ``source``. Under
    ``--vintage mixed`` some input must be a projection, here or in the
    demographics.

    The file is read strictly: a repeated key at any level, an identifier
    that is not a non-empty string (JSON ``null`` included), or a
    ``series_ids`` entry for no total is refused, so a malformed identity
    cannot turn a fitted row into held-out evidence. Numbers are read as
    the decimals the file writes, then as floats: below a float's normal
    range rounding is not relative (3e-324 and 7e-324 would both read as
    5e-324 and grow by 1, not 7/3), so a value there is refused unless its
    float is within one part in 2**53 of it, as is a value past a float's
    range.
    """
    path = _read_path(path, "The series file")
    payload = json.loads(
        path.read_text(), object_pairs_hook=_unique_object, parse_float=Decimal
    )
    if not isinstance(payload, dict):
        raise BackcastInputError(f"Series file {path} is not a JSON object.")
    if "forecast_series" in payload:
        raise BackcastInputError(
            f"Series file {path} has forecast_series; name the projected inputs "
            f"in projected_inputs instead, by total name or {POPULATION_INPUT!r}."
        )
    unknown = sorted(set(payload) - _SERIES_KEYS)
    if unknown:
        raise BackcastInputError(f"Series file {path} has unknown keys {unknown}.")
    if not payload.get("source"):
        raise BackcastInputError(f"Series file {path} names no source.")
    source = _identifier(payload["source"], f"Series file {path} source")
    totals = {
        _identifier(name, "total name"): _year_map(values, f"total {name!r}")
        for name, values in _objects(payload, "totals", path).items()
    }
    indices = {
        _identifier(name, "index name"): _year_map(values, f"index {name!r}")
        for name, values in _objects(payload, "indices", path).items()
    }
    series_ids = _string_map(payload.get("series_ids", {}), "series_ids")
    unnamed = sorted(set(totals) - set(series_ids))
    if unnamed:
        raise BackcastInputError(
            f"Series file {path} gives totals {unnamed} no series_ids entry; "
            f"name each total's statistical series (for example "
            f"{SSA_PAYMENTS_SERIES!r})."
        )
    extra = sorted(set(series_ids) - set(totals))
    if extra:
        raise BackcastInputError(
            f"Series file {path} series_ids names {extra}, which are not among "
            f"its totals {sorted(totals)}."
        )
    column_series = _string_map(payload.get("column_series", {}), "column_series")
    total_columns_raw = payload.get("total_columns", {})
    if not isinstance(total_columns_raw, Mapping) or not all(
        isinstance(columns, list)
        and all(isinstance(column, str) and column for column in columns)
        for columns in total_columns_raw.values()
    ):
        raise BackcastInputError(
            f"Series file {path} total_columns maps total names to lists of "
            "column names."
        )
    total_columns = {
        str(name): tuple(columns) for name, columns in total_columns_raw.items()
    }
    population = payload.get("population")
    population_series = None
    if population is not None:
        if payload.get("population_series") is None:
            raise BackcastInputError(
                f"Series file {path} gives a population and no population_series."
            )
        population_series = _identifier(
            payload["population_series"], f"Series file {path} population_series"
        )
    elif "population_series" in payload:
        raise BackcastInputError(
            f"Series file {path} names a population_series and no population."
        )
    projected = payload.get("projected_inputs", [])
    if not isinstance(projected, list) or not all(
        isinstance(name, str) for name in projected
    ):
        raise BackcastInputError(
            f"Series file {path} projected_inputs is not a list of input names."
        )
    if len(set(projected)) != len(projected):
        raise BackcastInputError(f"Series file {path} projected_inputs repeats a name.")
    slots = {
        *totals,
        *indices,
        *((POPULATION_INPUT,) if population is not None else ()),
    }
    unknown_slots = sorted(set(projected) - slots)
    if unknown_slots:
        raise BackcastInputError(
            f"Series file {path} projected_inputs names {unknown_slots}, which are "
            f"not among its inputs {sorted(slots)}."
        )
    return SeriesInputs(
        series=SeriesProjection(totals=totals, indices=indices),
        projected_inputs=frozenset(projected),
        column_series=column_series,
        series_ids=series_ids,
        source=source,
        population=_year_map(population, "population")
        if population is not None
        else None,
        population_series=population_series,
        total_columns=MappingProxyType(total_columns),
    )


def _objects(payload: Mapping[str, Any], key: str, path: str | Path) -> Mapping:
    value = payload.get(key, {})
    if not isinstance(value, Mapping):
        raise BackcastInputError(f"Series file {path} {key} is not an object.")
    return value


#: policyengine-us's CBO series holds SSA calendar-year Social Security
#: payments through 2023 and CBO's fiscal-year outlays from 2024. Its SOI
#: series grows by the CBO series after its own last year (2021 through
#: 2.180.7, 2023 from 2.239.23), so both cross the break between 2023 and 2024.
ENGINE_SOCIAL_SECURITY_BREAK = 2024


def _engine_parameters(
    columns: Sequence[str], years: Sequence[int], *, system: Any | None = None
) -> tuple[
    dict[str, dict[int, float]],
    dict[str, dict[int, float]],
    dict[str, str],
    tuple[str, dict[int, float]],
]:
    """policyengine-us's uprating series for ``columns`` and its population.

    The population is the parameter the engine grows every weight by, read
    at each year's January 1 as the engine reads it; it is not the Census
    estimate (needs the engine). ``system`` is a ``CountryTaxBenefitSystem``,
    built when ``None``.
    """
    from policyengine_core.parameters.operations.get_parameter import get_parameter

    from microcosm.frame.adapters.policyengine_us import (
        _POPULATION_SERIES,
        uprating_series,
    )

    if system is None:
        from policyengine_us import CountryTaxBenefitSystem

        system = CountryTaxBenefitSystem()
    totals, indices, mapping = uprating_series(columns, years, system=system)
    parameter = get_parameter(system.parameters, _POPULATION_SERIES)
    population = {int(year): float(parameter(f"{year}-01-01")) for year in years}
    return totals, indices, mapping, (_POPULATION_SERIES, population)


def _engine_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("policyengine-us")
    except PackageNotFoundError:
        return "(version unknown)"


def _engine_series(frame: Frame, years: Sequence[int]) -> SeriesInputs:
    """The series and population policyengine-us projects with (needs the engine).

    Refuses a year pair that crosses the Social Security basis break
    (:data:`ENGINE_SOCIAL_SECURITY_BREAK`) for any column whose series is a
    Social Security total; pass ``--series`` with calendar-year totals
    instead.
    """
    base_year, target_year = years
    columns = [c for entity in frame.entities for c in frame.table(entity).columns]
    totals, indices, mapping, (population_path, population) = _engine_parameters(
        columns, years
    )
    crossing = base_year < ENGINE_SOCIAL_SECURITY_BREAK <= target_year
    spliced = sorted(
        column
        for column, name in mapping.items()
        if crossing and name in totals and "social_security" in name
    )
    if spliced:
        raise BackcastInputError(
            f"policyengine-us series for {spliced} change basis between "
            f"{ENGINE_SOCIAL_SECURITY_BREAK - 1} and {ENGINE_SOCIAL_SECURITY_BREAK} "
            "(calendar-year or tax-year benefits, then the growth of CBO's "
            "fiscal-year outlays), so their growth "
            f"from {base_year} to {target_year} is not a clean rate. Pass --series "
            "with calendar-year totals (SSA OACT Table 4.A3)."
        )
    return SeriesInputs(
        series=SeriesProjection(totals=totals, indices=indices),
        column_series=mapping,
        series_ids={name: ENGINE_SERIES_PREFIX + name for name in totals},
        source=(
            f"policyengine-us {_engine_version()} uprating parameters "
            f"(uprating_series) and its population parameter {population_path}"
        ),
        population=population,
        population_series=ENGINE_SERIES_PREFIX + population_path,
        # The engine's values after its last outturn are CBO projections made
        # later than the base year, so every engine input, indices included,
        # counts as one until engine_outturn_identities names the outturn its
        # version holds over the pair.
        projected_inputs=frozenset({*totals, *indices, POPULATION_INPUT}),
    )


@dataclass(frozen=True)
class EngineOutturn:
    """An outturn series a policyengine-us parameter holds over a span of years.

    Between any two years from ``first_year`` to ``last_year``, ``parameter``
    grows as ``series`` does. ``note`` says how, from the parameter file.
    ``columns`` are the frame columns whose sum the series measures, which
    can be fewer than every column the parameter grows: SOI's wage total
    measures ``employment_income_before_lsr``, though in 2.145.3 23 other
    variables follow it (21 by their own uprating, ``employment_income`` and
    ``employment_income_last_year`` by the engine's dataset overrides), and
    SOI's Social Security total measures the four types, though the engine
    also uprates ``social_security`` by it. Empty means every column that
    follows the parameter, whichever those are on the frame, so no frame
    falls short of it: the total always takes the series' identifier (SSA's
    calendar-year OASDI payments, which ``calibration.gov.cbo.social_security``
    holds through 2023, are such a series).
    """

    parameter: str
    series: str
    first_year: int
    last_year: int
    note: str
    columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # One string, bytes or a mapping would read as characters or keys, and
        # empty bytes as the every-column declaration.
        columns = _read_collection(
            self.columns, f"EngineOutturn {self.parameter} columns"
        )
        object.__setattr__(self, "columns", columns)

    def holds(self, base_year: int, target_year: int) -> bool:
        return self.first_year <= base_year and target_year <= self.last_year


#: The outturns that ``calibration/gov/cbo/social_security.yaml``,
#: ``calibration/gov/irs/soi/social_security.yaml`` and
#: ``calibration/gov/irs/soi/employment_income.yaml`` hold in policyengine-us
#: 2.145.3 and 2.180.7. The three files are byte for byte the same in both
#: (2.180.7 read at policyengine-us ``f57cf15d10``, the commit that set its
#: version), so both versions list these entries. Every entry is listed,
#: reachable or not: in 2.145.3 no frame column follows
#: ``calibration.gov.cbo.social_security`` directly (the first entry), and no
#: actual is of :data:`SOI_SOCIAL_SECURITY_SERIES` (the second), so those two
#: name nothing in today's runs; they say what the files hold for a column or
#: actual that later does.
_CALIBRATION_FILE_OUTTURNS: tuple[EngineOutturn, ...] = (
    EngineOutturn(
        parameter="calibration.gov.cbo.social_security",
        series=SSA_PAYMENTS_SERIES,
        first_year=1957,
        last_year=2023,
        note=(
            "calibration/gov/cbo/social_security.yaml holds SSA Table "
            "4.A3 calendar-year payments through 2023, a 2024 value "
            "that is not Table 4.A3's, then CBO's February 2026 "
            "projections"
        ),
    ),
    EngineOutturn(
        parameter="calibration.gov.irs.soi.social_security",
        series=SOI_SOCIAL_SECURITY_SERIES,
        first_year=2015,
        last_year=2021,
        note=(
            "calibration/gov/irs/soi/social_security.yaml holds IRS SOI "
            "Table 1.4 values for tax years 2015 to 2021"
        ),
        columns=SOCIAL_SECURITY_COLUMNS,
    ),
    EngineOutturn(
        parameter="calibration.gov.irs.soi.social_security",
        series=SSA_PAYMENTS_SERIES,
        first_year=2021,
        last_year=2023,
        note=(
            "calibration/gov/irs/soi/social_security.yaml extends its "
            "2021 value by calibration.gov.cbo.social_security, so it "
            "grows as SSA's payments through 2023; its level stays SOI's"
        ),
        columns=SOCIAL_SECURITY_COLUMNS,
    ),
    EngineOutturn(
        parameter="calibration.gov.irs.soi.employment_income",
        series=SOI_WAGES_SERIES,
        first_year=2015,
        last_year=2021,
        note=(
            "calibration/gov/irs/soi/employment_income.yaml holds IRS SOI "
            "Table 1.4 wages for tax years 2015 to 2021"
        ),
        columns=("employment_income_before_lsr",),
    ),
)


#: The outturns the same three files hold in policyengine-us 2.239.23 (read at
#: ``1e6d01017b``, the commit that set its version). The CBO file's values did
#: not change. Both SOI files gained tax years 2022 and 2023, equal to the
#: Table 1.4 values in the pinned Chronicle feed, so the CBO series extends the
#: SOI Social Security total only after 2023, where it holds CBO's fiscal-year
#: outlays. Within 2021 to 2023 the total is therefore SOI's series and no
#: longer grows as SSA's payments: the earlier versions' second entry for it
#: is gone, and the payments row is held out, not targeted, over those years.
#: policyengine-us 2.247.2 (read at ``6c372787ed``, the commit that set its
#: version) holds the same three files, so it lists these entries too.
_CALIBRATION_FILE_OUTTURNS_2_239_23: tuple[EngineOutturn, ...] = (
    EngineOutturn(
        parameter="calibration.gov.cbo.social_security",
        series=SSA_PAYMENTS_SERIES,
        first_year=1957,
        last_year=2023,
        note=(
            "calibration/gov/cbo/social_security.yaml holds SSA Table "
            "4.A3 calendar-year payments through 2023, CBO's fiscal-year "
            "actuals for 2024 and 2025, then CBO's February 2026 "
            "projections"
        ),
    ),
    EngineOutturn(
        parameter="calibration.gov.irs.soi.social_security",
        series=SOI_SOCIAL_SECURITY_SERIES,
        first_year=2015,
        last_year=2023,
        note=(
            "calibration/gov/irs/soi/social_security.yaml holds IRS SOI "
            "Table 1.4 values for tax years 2015 to 2023"
        ),
        columns=SOCIAL_SECURITY_COLUMNS,
    ),
    EngineOutturn(
        parameter="calibration.gov.irs.soi.employment_income",
        series=SOI_WAGES_SERIES,
        first_year=2015,
        last_year=2023,
        note=(
            "calibration/gov/irs/soi/employment_income.yaml holds IRS SOI "
            "Table 1.4 wages for tax years 2015 to 2023: Form 1040 line 1 "
            "through 2021 and line 1z from 2022, which leaves out three "
            "amounts that moved to Schedule 1"
        ),
        columns=("employment_income_before_lsr",),
    ),
)


#: The outturns each policyengine-us version's uprating parameters hold, read
#: from that version's parameter files, not inferred from the actuals scored.
#: A run on a version not listed here is refused, since which of its totals
#: are outturns is then unknown.
ENGINE_OUTTURNS: Mapping[str, tuple[EngineOutturn, ...]] = MappingProxyType(
    {
        "2.145.3": _CALIBRATION_FILE_OUTTURNS,
        "2.180.7": _CALIBRATION_FILE_OUTTURNS,
        "2.239.23": _CALIBRATION_FILE_OUTTURNS_2_239_23,
        "2.247.2": _CALIBRATION_FILE_OUTTURNS_2_239_23,
    }
)


def engine_outturn_identities(
    chosen: SeriesInputs,
    actuals: ActualSet,
    years: Sequence[int],
    quantities: Sequence[Quantity] | None = None,
    *,
    engine_version: str | None = None,
) -> SeriesInputs:
    """Name each engine total by the outturn series it holds over ``years``.

    Which parameter holds which outturn, and over which years, comes from
    :data:`ENGINE_OUTTURNS` for the installed policyengine-us version (or
    ``engine_version``). An engine total (series identifier under
    :data:`ENGINE_SERIES_PREFIX`) whose parameter holds an outturn over both
    years leaves ``projected_inputs``: its values over the pair are that
    outturn, whatever the frame holds. It also takes the series' identifier,
    so a method grown by it is fitted to the outturn and its rows are
    targeted, when the frame binds the series' statistic to it. An entry
    that names its ``columns`` declares them as the total's statistic
    (``total_columns``); a total that does not drive every one of them (one
    is missing from the frame or follows another total) keeps its engine
    identifier, since no set of columns that follow it on that frame sums
    the statistic, so it fits no row; it is reported as an outturn all the
    same.
    Every other engine total stays a projection, however closely its growth
    matches an actual's.

    The actuals corroborate the mapping and never extend it. For each
    unfiltered quantity whose amount sums exactly the columns a renamed
    total measures, an outturn actual of that series must grow as the total
    does (log growths within the harness's
    :data:`~microcosm.calibrate.backcast.SAME_SERIES_GROWTH_RTOL`, compared
    as the harness compares them, after allowing for rounding), or the run
    is refused: an actual not shown to grow as the total does may be
    another vintage of the series, which the engine does not hold. A
    quantity over other columns, or filtered, measures another statistic and
    tests nothing. A version
    not in :data:`ENGINE_OUTTURNS`, or a parameter it maps to two series over
    one pair, is refused. Totals from a ``--series`` file keep the
    identifiers the file names.
    """
    given = _given_years(years, "years")
    if len(given) != 2 or given[0] >= given[1]:
        raise BackcastInputError(
            f"years must be a base year and a later target year, not {given}."
        )
    base_year, target_year = given
    # Read once: the corroboration below reads only this set, these inputs
    # and these quantities.
    actuals = actuals if type(actuals) is ActualSet else ActualSet(actuals)
    chosen = _read_series_inputs(chosen)
    if quantities is not None:
        quantities = _read_collection(
            quantities, "quantities", BackcastInputError, names=False
        )
        if any(type(quantity) is not Quantity for quantity in quantities):
            raise BackcastInputError(
                "quantities holds a value that is not a Quantity: "
                + ", ".join(
                    type(quantity).__name__
                    for quantity in quantities
                    if type(quantity) is not Quantity
                )
                + "."
            )
    engine = {
        name: series_id.removeprefix(ENGINE_SERIES_PREFIX)
        for name, series_id in chosen.series_ids.items()
        if series_id.startswith(ENGINE_SERIES_PREFIX)
    }
    if not engine:
        return chosen
    version = _engine_version() if engine_version is None else _text(engine_version)
    if version is None:
        raise BackcastInputError(
            f"engine_version is a string, not {_typed(engine_version)}."
        )
    registry = ENGINE_OUTTURNS.get(version)
    if registry is None:
        raise BackcastInputError(
            f"policyengine-us {version} is not in ENGINE_OUTTURNS (which lists "
            f"{sorted(ENGINE_OUTTURNS)}), so which of its parameters hold outturns "
            f"from {base_year} to {target_year} is unknown. Read its parameter "
            "files and add an entry, or pass a --series file naming each total's "
            "series."
        )
    renamed: dict[str, EngineOutturn] = {}
    unbound: dict[str, tuple[EngineOutturn, list[str]]] = {}
    for name, parameter in sorted(engine.items()):
        held = [
            outturn
            for outturn in registry
            if outturn.parameter == parameter and outturn.holds(base_year, target_year)
        ]
        series = sorted({outturn.series for outturn in held})
        # A statistic is a set of columns: two orders of one set are one.
        statistics = {frozenset(outturn.columns) for outturn in held}
        if len(series) == 1 and len(statistics) > 1:
            raise BackcastInputError(
                f"ENGINE_OUTTURNS gives {parameter} two statistics of one series "
                f"{series[0]!r} over {base_year} to {target_year}: "
                + "; ".join(
                    sorted(
                        str(sorted(columns))
                        if columns
                        else "every column that follows the parameter"
                        for columns in statistics
                    )
                )
                + "."
            )
        if len(series) > 1:
            raise BackcastInputError(
                f"ENGINE_OUTTURNS maps {parameter} to more than one outturn series "
                f"from {base_year} to {target_year}: {series}."
            )
        if not held:
            continue
        outturn = next(iter(held))
        follows = {c for c, s in chosen.column_series.items() if s == name}
        if set(outturn.columns) <= follows:
            renamed[name] = outturn
        else:
            # The parameter holds the outturn whatever this frame holds, so
            # the total is an outturn; with the columns that follow it on
            # this frame not summing the series' statistic, it keeps its
            # engine identifier and fits no row.
            unbound[name] = (outturn, sorted(set(outturn.columns) - follows))
    if not renamed and not unbound:
        return chosen
    statistics = {
        name: frozenset(outturn.columns)
        or frozenset(c for c, s in chosen.column_series.items() if s == name)
        for name, outturn in renamed.items()
    }
    quantities = US_QUANTITIES if quantities is None else quantities
    for quantity in quantities:
        # A filtered sum is another statistic, as in the harness's roles.
        if AMOUNT not in quantity.metrics or quantity.filters:
            continue
        measured = [
            name
            for name, columns in statistics.items()
            if columns == set(quantity.amount_columns)
        ]
        if len(measured) != 1:
            continue
        (name,) = measured
        outturn = renamed[name]
        held_years = actuals.years(quantity.name)
        if base_year not in held_years or target_year not in held_years:
            continue
        base, target = (
            actuals.get(quantity.name, year) for year in (base_year, target_year)
        )
        if any(
            actual.series != outturn.series
            or actual.kind != OUTTURN
            or AMOUNT not in actual.values
            for actual in (base, target)
        ):
            continue
        total = chosen.series.totals.get(name, {})
        # A value the series could not read is refused when the run reads
        # its years; it corroborates nothing here.
        if not all(type(total.get(year)) is float for year in (base_year, target_year)):
            continue
        if total[base_year] <= 0 or base.values[AMOUNT] <= 0:
            continue
        # Log growths, compared as the harness compares them.
        growth = _log_growth(total[base_year], total[target_year])
        published = _log_growth(base.values[AMOUNT], target.values[AMOUNT])
        if not _same_growth(growth, published):
            raise BackcastInputError(
                f"policyengine-us {version} holds {outturn.series} in "
                f"{outturn.parameter} from {base_year} to {target_year} "
                f"({outturn.note}), but the total grows by "
                f"{_factor_text(growth)} and the {quantity.name} actual by "
                f"{_factor_text(published)} ({_log_gap(growth, published)}), so "
                "the two cannot be shown to be one vintage: the actual may be "
                "another vintage of the series. Pass a --series file naming the "
                "series each total holds."
            )
    return replace(
        chosen,
        series_ids={
            name: renamed[name].series if name in renamed else series_id
            for name, series_id in chosen.series_ids.items()
        },
        projected_inputs=chosen.projected_inputs - set(renamed) - set(unbound),
        total_columns=MappingProxyType(
            {
                **chosen.total_columns,
                **{
                    name: outturn.columns
                    for name, outturn in renamed.items()
                    if outturn.columns
                },
            }
        ),
        source=chosen.source
        + "; "
        + "; ".join(
            [
                f"{name} holds {outturn.series} over {base_year}-{target_year} "
                f"(policyengine-us {version}: {outturn.note})"
                for name, outturn in sorted(renamed.items())
            ]
            + [
                f"{name} holds {outturn.series} over {base_year}-{target_year} "
                f"(policyengine-us {version}: {outturn.note}), an outturn kept "
                f"under its engine identifier: {missing}, which its statistic "
                "sums, do not follow it on this frame, so it fits no row"
                for name, (outturn, missing) in sorted(unbound.items())
            ]
        ),
    )


def _option_value(text: str) -> Any:
    """A variant option's value: JSON when it parses as JSON, its text
    otherwise. A number is read as the decimal it writes, then as the float
    that holds it to one part in 2**53 (:func:`_option_floats`): parsed
    straight to a float, 3e-324 and 7e-324 would both read as 5e-324."""
    try:
        value = json.loads(text, parse_float=Decimal)
    except json.JSONDecodeError:
        return text
    return _option_floats(value, text)


def _option_floats(value: Any, text: str) -> Any:
    """``value`` with each decimal read as its float, or refused when a float
    holds it only past its range or rounded below its normal range."""
    if type(value) is Decimal:
        held = _as_float(value)
        if held is None:
            raise BackcastInputError(
                f"Variant value {text!r} holds {value}, which a float holds only "
                "past its range or rounded below its normal range."
            )
        return held
    if type(value) is list:
        return [_option_floats(each, text) for each in value]
    if type(value) is dict:
        return {key: _option_floats(each, text) for key, each in value.items()}
    return value


def us_methods(
    names: Sequence[str], variants: Sequence[str] = ()
) -> list[ProjectionMethod]:
    """Methods by name, plus static-aging variants as ``NAME:key=value,...``.

    Names: ``uniform_per_capita``, ``uniform_aggregate``, ``static_aging``
    (the annual builder's settings for its default method, Adam:
    :data:`STATIC_AGING_SETTINGS`). A variant starts from those settings
    and overrides the given keys, for example
    ``chi_square:l2_basis=\"chi_square\",l2_lambda=0.01``. Static aging
    refuses Adam's own settings under raking, so a raking variant
    (``method="raking"``) sets ``epochs``, ``learning_rate``,
    ``l2_lambda`` and ``seed`` to ``null``, and ``max_weight_ratio`` too
    under ``ratio_bounds="ladder"``.
    """
    builders = {
        "uniform_per_capita": lambda: uniform_growth(per_capita=True),
        "uniform_aggregate": lambda: uniform_growth(per_capita=False),
        "static_aging": lambda: static_aging_method(
            "static_aging",
            description="the annual builder's settings",
            **STATIC_AGING_SETTINGS,
        ),
    }
    # One string would read as its characters, and a mapping of flags as its
    # keys, its False values ignored.
    names = _read_collection(
        names,
        "us_methods names (a sequence of strings)",
        BackcastInputError,
        item="method name",
    )
    variants = _read_collection(
        variants,
        "us_methods variants (a sequence of strings)",
        BackcastInputError,
        item="variant spec",
    )
    methods = []
    for name in names:
        if name not in builders:
            raise BackcastInputError(
                f"Unknown method {name!r}; choose from {sorted(builders)} or "
                "pass a --static-aging-variant."
            )
        methods.append(builders[name]())
    for spec in variants:
        name, _, options = spec.partition(":")
        if not name or not options:
            raise BackcastInputError(
                f"Variant {spec!r} must read NAME:key=value[,key=value]."
            )
        settings = dict(STATIC_AGING_SETTINGS)
        given: set[str] = set()
        for option in options.split(","):
            key, equals, value = option.partition("=")
            if not equals or not key.strip():
                raise BackcastInputError(f"Variant option {option!r} is not key=value.")
            if key.strip() in given:
                # A repeat would keep the last value silently; ``anchor``
                # decides whether cell counts are marked as fitted.
                raise BackcastInputError(
                    f"Variant {spec!r} sets {key.strip()!r} more than once."
                )
            given.add(key.strip())
            settings[key.strip()] = _option_value(value.strip())
        methods.append(static_aging_method(name, **settings))
    return methods


def _skip_reason(
    frame: Frame, quantity: Quantity, actuals: ActualSet, years: Sequence[int]
) -> str | None:
    for column in quantity.columns():
        try:
            frame.column_entity(column)
        except (KeyError, ValueError):
            return f"the base frame has no column {column!r}"
    if quantity.family == "cbo":
        twin = "ssa_" + quantity.name.removeprefix("cbo_")
        if all(year in actuals.years(twin) for year in years):
            return (
                "SSA's December snapshots cover both years; CBO's projections "
                "stand in only where they do not"
            )
    missing = [year for year in years if year not in actuals.years(quantity.name)]
    if missing:
        return f"no actual for {missing}"
    measured = measure_quantity(frame, quantity)

    def levels(metric: str) -> tuple[str, ...]:
        # An average grows as its amount less its count, the levels the
        # harness reads and checks for it, never the divided average.
        return (AMOUNT, COUNT) if metric == AVERAGE else (metric,)

    imprecise = [
        metric
        for metric in quantity.metrics
        if any(math.isnan(measured[level]) for level in levels(metric))
    ]
    if imprecise:
        # measure_quantity gives NaN only for an amount it cannot measure at
        # full precision.
        return (
            f"the base frame's amount is not measured to {MEASUREMENT_RTOL:g} "
            f"(for {', '.join(imprecise)})"
        )
    empty = [
        metric
        for metric in quantity.metrics
        if not all(
            math.isfinite(measured[level]) and measured[level] > 0
            for level in levels(metric)
        )
    ]
    if empty:
        return f"the base frame has no positive {', '.join(empty)}"
    return None


def run_us_backcast(
    frame: Frame,
    *,
    base_year: int,
    target_year: int,
    methods: Sequence[ProjectionMethod],
    inputs: ProjectionInputs,
    actuals: ActualSet,
    quantities: Sequence[str] | None = None,
) -> tuple[BackcastResult, list[dict[str, str]]]:
    """Score ``methods``; returns the result and the quantities left out.

    With ``quantities`` named, every one must be scorable (the harness fails
    closed). With ``quantities=None``, every US quantity whose columns the
    frame carries and whose actuals cover both years is scored, and each one
    left out is returned with its reason.
    """
    if not (_is_integer(base_year) and _is_integer(target_year)):
        raise BackcastInputError(
            f"Base and target years must be integers: {_typed(base_year)}, "
            f"{_typed(target_year)}."
        )
    base_year, target_year = int(base_year), int(target_year)
    years = (base_year, target_year)
    # Read once into an ActualSet, which the harness then reads as given:
    # the quantities left out are chosen from the same actuals it scores.
    actuals = actuals if type(actuals) is ActualSet else ActualSet(actuals)
    skipped: list[dict[str, str]] = []
    if quantities is None:
        chosen = []
        for quantity in US_QUANTITIES:
            reason = _skip_reason(frame, quantity, actuals, years)
            if reason is None:
                chosen.append(quantity)
            else:
                skipped.append({"quantity": quantity.name, "reason": reason})
        if not chosen:
            raise BackcastInputError(
                "No US quantity is scorable: "
                + "; ".join(f"{s['quantity']}: {s['reason']}" for s in skipped)
            )
    else:
        chosen = [
            us_quantity(name)
            for name in _read_collection(
                quantities, "quantities", BackcastInputError, item="quantity name"
            )
        ]
    result = backcast(
        frame,
        base_year=base_year,
        target_year=target_year,
        methods=methods,
        inputs=inputs,
        quantities=chosen,
        actuals=actuals,
    )
    return result, skipped


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------


def command_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Project a Microcosm US base H5 to a later year with each method and "
            "score the projections against published actuals."
        )
    )
    parser.add_argument("--base-h5", required=True, help="National release H5.")
    parser.add_argument("--base-year", type=int, required=True)
    parser.add_argument("--target-year", type=int, required=True)
    parser.add_argument(
        "--vintage",
        choices=VINTAGES,
        required=True,
        help=(
            "realized: every target-year input is an outturn; forecast: every "
            "input is a projection made by the base year; mixed: some of each, "
            "or projections made later. Census demographics are outturns, so "
            "they refuse forecast; policyengine-us series mix CBO projections "
            "with outturns, so they require mixed."
        ),
    )
    parser.add_argument(
        "--demographics",
        default="census",
        help=(
            "'census' for the committed Census estimates (outturns), or the "
            "path of an SSA Trustees population file listed, by digest, in "
            "TRUSTEES_POPULATION_FILES (SSPopJul_TR2024.csv)."
        ),
    )
    series = parser.add_mutually_exclusive_group(required=True)
    series.add_argument(
        "--series",
        help=(
            "JSON with totals, indices, column_series, series_ids, source and "
            "an optional population by year with its population_series."
        ),
    )
    series.add_argument(
        "--series-from-engine",
        action="store_true",
        help=(
            "Read the series and the population from policyengine-us "
            "parameters, as the engine projects (needs the engine)."
        ),
    )
    series.add_argument(
        "--no-series",
        action="store_true",
        help="Move weights only; amounts stay at base-year values.",
    )
    parser.add_argument(
        "--methods",
        default="uniform_per_capita,uniform_aggregate,static_aging",
        help="Comma-separated method names.",
    )
    parser.add_argument(
        "--static-aging-variant",
        action="append",
        default=[],
        metavar="NAME:key=value,...",
        help="A static-aging variant over the builder's settings; repeatable.",
    )
    parser.add_argument(
        "--quantities",
        help=(
            "Comma-separated quantities, every one required to score. Default: "
            "every scorable quantity, with the rest listed as skipped."
        ),
    )
    parser.add_argument(
        "--chronicle-facts",
        help="The pinned Chronicle consumer_facts.jsonl, for SOI quantities.",
    )
    parser.add_argument("--output-dir", required=True)
    return parser


def _check_vintage(
    args: argparse.Namespace, trustees: TrusteesPopulationFile | None
) -> None:
    """Refuse a vintage the inputs cannot have.

    Census estimates are outturns published after the target year, so they
    are never a forecast made from the base year. policyengine-us parameters
    mix outturns with CBO projections made after the base year, so they are
    neither realized nor a real-time forecast. A Trustees population is a
    projection, and a forecast only if its report (``trustees``, from the
    file's checked digest) was published by the base year.
    """
    if trustees is None and args.vintage == FORECAST:
        raise BackcastInputError(
            "Census demographics are outturns, not a forecast made from the base "
            "year; pass an SSA Trustees file published by the base year, or "
            f"--vintage {REALIZED} or {MIXED}."
        )
    if args.series_from_engine and args.vintage != MIXED:
        raise BackcastInputError(
            "policyengine-us series and population mix outturns with projections "
            f"made after the base year; pass --vintage {MIXED}."
        )
    if trustees is not None and args.vintage == REALIZED:
        raise BackcastInputError(
            "An SSA Trustees population is a projection, not an outturn; pass "
            f"--vintage {FORECAST} or {MIXED}."
        )
    if (
        trustees is not None
        and args.vintage == FORECAST
        and trustees.report_year > args.base_year
    ):
        raise BackcastInputError(
            f"The {trustees.report_year} Trustees Report ({trustees.name}) was "
            f"published after base year {args.base_year}, so its population is "
            f"not a forecast made from it; pass --vintage {MIXED}."
        )


_TRUSTEES_COLUMNS = ("Year", "Age", "M Tot", "F Tot")


@dataclass(frozen=True)
class TrusteesPopulationFile:
    """An SSA Trustees population file this harness has checked.

    ``name`` and ``report_year`` come from SSA's URL for the file, not from
    the local file's name. Every year from ``years[0]`` to ``years[1]``
    carries single ages 0 to ``top_age`` and no others.
    """

    name: str
    report_year: int
    years: tuple[int, int]
    top_age: int
    url: str


_TR2024_JULY_SHA256 = "cb6ab96eba35554e92e279e839662106602078ba7ff0dfaa306a8a0ca5a919e5"

#: SSA Trustees population files by sha256. Any other file is refused, since
#: its report year, and so whether it was published by the base year, would
#: rest on its name. Checked 2026-12-08 against the Internet Archive's capture
#: of the URL (https://web.archive.org/web/20250406022301id_/ plus the URL):
#: this digest, 16,160 rows, every year from 1941 to 2100 with ages 0 to 100.
TRUSTEES_POPULATION_FILES: Mapping[str, TrusteesPopulationFile] = MappingProxyType(
    {
        _TR2024_JULY_SHA256: TrusteesPopulationFile(
            name="SSPopJul_TR2024.csv",
            report_year=2024,
            years=(1941, 2100),
            top_age=100,
            url="https://www.ssa.gov/oact/HistEst/Population/2024/SSPopJul_TR2024.csv",
        ),
    }
)


def check_trustees_population(path: str | Path) -> TrusteesPopulationFile:
    """The checked entry for an SSA Trustees population file.

    The file's sha256 must be in :data:`TRUSTEES_POPULATION_FILES`, whose
    entry, not the file's name, gives its report year. The file must then
    carry exactly the entry's years, each with every single age from 0 to
    the entry's top age once and no other, with finite, non-negative male
    and female totals: a missing, repeated, truncated or blank row would
    change the cells and the population growth unseen. The file is hashed
    and checked from one read. The projection is read from the path again,
    by :func:`~microcosm.calibrate.static_aging.ssa_population_projection`;
    :func:`main` hashes the file again after that read and refuses one that
    changed. A caller that builds the projection itself checks the file's
    sha256 against the entry's registry key after its own read.
    """
    path = _read_path(path, "The SSA population file")
    # Hashed and parsed from one read, so the rows checked are the ones the
    # digest names.
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    entry = TRUSTEES_POPULATION_FILES.get(digest)
    if entry is None:
        raise BackcastInputError(
            f"SSA population file {path} (sha256 {digest}) is not in "
            "TRUSTEES_POPULATION_FILES, so its report year and coverage are "
            "unchecked. Compare it with SSA's published file, then add its "
            "digest, report year and coverage there."
        )
    table = pd.read_csv(io.BytesIO(data))
    missing = sorted(set(_TRUSTEES_COLUMNS) - set(table.columns))
    if missing:
        raise BackcastInputError(f"SSA population file {path} lacks {missing}.")
    counts = table[["M Tot", "F Tot"]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(counts.to_numpy(dtype=float)).all() or (counts < 0).any().any():
        raise BackcastInputError(
            f"SSA population file {path} has blank, non-numeric or negative totals."
        )
    keys = table[["Year", "Age"]].apply(pd.to_numeric, errors="coerce")
    if keys.isna().any().any() or (keys % 1 != 0).any().any():
        raise BackcastInputError(f"SSA population file {path} has a non-integer key.")
    keys = keys.astype(int)
    if keys.duplicated().any():
        repeated = keys[keys.duplicated()].head(3).to_dict(orient="records")
        raise BackcastInputError(
            f"SSA population file {path} repeats rows, for example {repeated}."
        )
    first, last = entry.years
    found = sorted(set(keys["Year"]))
    if found != list(range(first, last + 1)):
        raise BackcastInputError(
            f"SSA population file {path} has {len(found)} years from {min(found)} "
            f"to {max(found)}; {entry.name} has every year from {first} to {last}."
        )
    ages = set(range(entry.top_age + 1))
    for year, group in keys.groupby("Year"):
        present = set(group["Age"])
        absent = sorted(ages - present)
        if absent:
            raise BackcastInputError(
                f"SSA population file {path} lacks ages {absent[:5]} in {year}."
            )
        extra = sorted(present - ages)
        if extra:
            raise BackcastInputError(
                f"SSA population file {path} has ages {extra[:5]} outside 0 to "
                f"{entry.top_age} in {year}."
            )
    return entry


def _require_unchanged(path: Path, digest: str) -> None:
    """Refuse a file whose bytes changed after it was hashed: the rows read
    would not be the ones the digest names."""
    now = _sha256(path)
    if now != digest:
        raise BackcastInputError(
            f"{path} changed while it was read (sha256 {digest}, then {now})."
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    if argv is not None:
        # Read once, each argument as its characters: argparse would read a
        # string subclass through its own methods.
        given = _read_collection(argv, "argv", BackcastInputError, names=False)
        if not all(isinstance(argument, str) for argument in given):
            raise BackcastInputError(
                "argv holds a value that is not a string: "
                + ", ".join(_typed(a) for a in given if not isinstance(a, str))
                + "."
            )
        argv = [str.__str__(argument) for argument in given]
    args = command_parser().parse_args(argv)
    base = Path(args.base_h5)
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise BackcastInputError(f"Output directory {output} is not empty.")
    years = (args.base_year, args.target_year)
    trustees = (
        None
        if args.demographics == "census"
        else check_trustees_population(args.demographics)
    )
    # The digest the registry files the checked entry under.
    trustees_digest = next(
        (key for key, entry in TRUSTEES_POPULATION_FILES.items() if entry is trustees),
        "",
    )
    _check_vintage(args, trustees)
    base_digest = _sha256(base)
    frame = read_us_base_frame(base, args.base_year)
    _require_unchanged(base, base_digest)
    captures = load_captures()
    if trustees is None:
        population = census_population(read_capture(CENSUS_CAPTURE, captures))
        demographics = census_demographics(population)
        demographics_series = CENSUS_SERIES
        population_totals = census_population_totals(population)
    else:
        from microcosm.calibrate.static_aging import ssa_population_projection

        demographics = ssa_population_projection(
            args.demographics,
            age_top=AGE_TOP,
            age_bands=dict(AGE_BANDS),
            age_column=AGE_CELL_COLUMN,
        )
        # Read again by the projection: the bytes it read must be the ones
        # checked.
        _require_unchanged(Path(args.demographics), trustees_digest)
        demographics_series = SSA_TRUSTEES_SERIES_PREFIX + trustees.name
        counts = demographics.counts
        population_totals = {
            int(year): float(total)
            for year, total in counts.groupby(YEAR)[CELL_COUNT].sum().items()
        }
    population_series = demographics_series
    if args.series:
        chosen = read_series(args.series)
    elif args.series_from_engine:
        # The engine grows weights by its own population parameter, not by
        # the demographics' total: the comparator must use the same one.
        chosen = _engine_series(frame, years)
    else:
        chosen = SeriesInputs(SeriesProjection(), {}, {}, "none")
    actuals = us_actuals(years, chronicle_facts=args.chronicle_facts, captures=captures)
    if args.series_from_engine:
        chosen = engine_outturn_identities(chosen, actuals, years)
    projected = set(chosen.projected_inputs)
    if trustees is not None:
        projected.add(DEMOGRAPHICS_INPUT)
    if chosen.population is not None:
        population_totals = dict(chosen.population)
        population_series = str(chosen.population_series)
    elif trustees is not None:
        projected.add(POPULATION_INPUT)
    inputs = ProjectionInputs(
        demographics=demographics,
        population=population_totals,
        series=chosen.series,
        column_series=dict(chosen.column_series),
        vintage=args.vintage,
        source=(
            f"demographics: {demographics.source}; population: "
            f"{population_series}; series: {chosen.source}"
        ),
        demographics_series=demographics_series,
        population_series=population_series,
        series_ids=dict(chosen.series_ids),
        total_columns=dict(chosen.total_columns),
        projected_inputs=frozenset(projected),
    )
    methods = us_methods(
        [m.strip() for m in args.methods.split(",") if m.strip()],
        args.static_aging_variant,
    )
    quantities = (
        [q.strip() for q in args.quantities.split(",") if q.strip()]
        if args.quantities
        else None
    )
    result, skipped = run_us_backcast(
        frame,
        base_year=args.base_year,
        target_year=args.target_year,
        methods=methods,
        inputs=inputs,
        actuals=actuals,
        quantities=quantities,
    )
    report = backcast_report(result)
    report["base"] = {
        "path": str(base),
        "sha256": base_digest,
        "year": args.base_year,
    }
    report["skipped_quantities"] = skipped
    report["captures"] = {
        name: {
            "url": c.original_url or c.url,
            "archive_url": c.url if c.original_url else "",
            "retrieved": c.retrieved,
            "sha256": c.sha256,
        }
        for name, c in sorted(captures.items())
    }
    markdown = backcast_markdown(result)
    if skipped:
        markdown += "\n## Quantities not scored\n\n" + "".join(
            f"- `{s['quantity']}`: {s['reason']}\n" for s in skipped
        )
    output.mkdir(parents=True, exist_ok=True)
    (output / "backcast.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    (output / "backcast.md").write_text(markdown)
    print(f"Wrote {output / 'backcast.json'} and {output / 'backcast.md'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

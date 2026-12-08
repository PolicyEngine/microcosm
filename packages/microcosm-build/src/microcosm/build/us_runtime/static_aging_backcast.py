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
  and average monthly benefits by type, and DI benefit outlays. They are
  projections, scored only for a pair of years SSA's December snapshots do
  not both cover.

IRS SOI wage aggregates come from the pinned Chronicle feed instead of a new
capture: pass the feed's ``consumer_facts.jsonl`` and its digest must equal the
pin in ``us/chronicle_feed.json``.

Every actual names its statistical series (the ``*_SERIES`` constants), and
so does every input. A method's row is targeted only when it fits the series
the row scores: uprating Social Security by SSA's calendar-year payments fits
those payments and no other series.

Social Security is scored like for like: totals against SSA's calendar-year
payments, counts and averages against SSA's December stocks. CBO's
fiscal-year outlays are not scored: a calendar-year total is never scored
against fiscal-year values, and CBO's outlays by type are never a comparator
for a type's count × average. CBO's December counts and averages stand in
only where SSA has no December outturn.

policyengine-us ``calibration/gov/cbo/social_security.yaml`` holds SSA's
calendar-year value for 2023 and a different, lower value for 2024, so a
growth rate read across 2023 to 2024 from it is about 1.2% low (see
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
import re
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.resources import files
from numbers import Integral
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from microcosm.build.us_annual_static_aging import (
    _AGE_CELL_COLUMN,
    _SSA_AGE_BANDS,
    _SSA_AGE_TOP,
    age_cells,
    build_annual_static_aging,
)
from microcosm.calibrate.backcast import (
    AMOUNT,
    AVERAGE,
    COUNT,
    FORECAST,
    MIXED,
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
    backcast,
    backcast_markdown,
    backcast_report,
    measure_quantity,
    static_aging_method,
    uniform_growth,
)
from microcosm.calibrate.static_aging import (
    COUNT as CELL_COUNT,
)
from microcosm.calibrate.static_aging import (
    YEAR,
    DemographicProjection,
    SeriesProjection,
)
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
    "ENGINE_SERIES_PREFIX",
    "FNS_SNAP_SERIES",
    "SAME_GROWTH_RTOL",
    "SOI_WAGES_SERIES",
    "SSA_PAYMENTS_SERIES",
    "SSA_SNAPSHOT_SERIES",
    "SOCIAL_SECURITY_COLUMNS",
    "STATIC_AGING_SETTINGS",
    "US_QUANTITIES",
    "Capture",
    "SeriesInputs",
    "cbo_beneficiaries",
    "cbo_di_benefit_outlays",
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

#: The annual builder's static-aging settings: ``epochs``, ``seed`` and
#: ``max_weight_ratio`` are its defaults, read from its signature; ``anchor``,
#: ``learning_rate`` and ``l2_lambda`` are the values it passes inline. The
#: CLI's ``static_aging`` method uses them.
STATIC_AGING_SETTINGS: Mapping[str, Any] = {
    "anchor": "frame",
    "epochs": _BUILDER_DEFAULTS["epochs"].default,
    "learning_rate": 0.02,
    "l2_lambda": 0.0,
    "max_weight_ratio": _BUILDER_DEFAULTS["max_weight_ratio"].default,
    "seed": _BUILDER_DEFAULTS["seed"].default,
}

#: Statistical series identifiers. Each is one series across years and
#: editions; an actual and the input a method fits must name the same one for
#: the method's row to count as targeted.
CENSUS_SERIES = "census.popest.vintage_2025.national.july_1"
SSA_SNAPSHOT_SERIES = "ssa.monthly_statistical_snapshot.table_2.december"
SSA_PAYMENTS_SERIES = "ssa.oact.table_4a3.oasdi_benefit_payments.calendar_year"
FNS_SNAP_SERIES = "usda.fns.snap.national_summary.fiscal_year"
CBO_BASELINE_SERIES = "cbo.baseline_projections.2026_02.social_security.december"
SOI_WAGES_SERIES = "irs.soi.table_1_4.wages.tax_year"
#: An engine parameter's series is its path under this prefix.
ENGINE_SERIES_PREFIX = "policyengine-us:"
#: An SSA Trustees population file's series is its file name under this prefix.
SSA_TRUSTEES_SERIES_PREFIX = "ssa.trustees.population:"

SOCIAL_SECURITY_COLUMNS = (
    "social_security_retirement",
    "social_security_disability",
    "social_security_survivors",
    "social_security_dependents",
)

#: SSA snapshot Table 2 rows, grouped as the release's SSA payment targets
#: group them (as in ``population_structure_holdout``).
SSA_TABLE_2_ROWS: Mapping[str, str] = {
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
SSA_COMPONENT_ROWS: Mapping[str, tuple[str, ...]] = {
    "social_security_retirement": ("retired_workers",),
    "social_security_disability": ("disabled_workers",),
    "social_security_survivors": (
        "children_of_deceased_workers",
        "widowed_mothers_and_fathers",
        "nondisabled_widowers",
        "disabled_widowers",
        "parents_of_deceased_workers",
    ),
    "social_security_dependents": (
        "spouses_of_retired_workers",
        "children_of_retired_workers",
        "spouses_of_disabled_workers",
        "children_of_disabled_workers",
    ),
}

#: CBO baseline rows (table, heading, label) grouped as ``SSA_COMPONENT_ROWS``
#: groups the snapshot's rows.
CBO_COMPONENT_ROWS: Mapping[str, tuple[tuple[str, str, str], ...]] = {
    "social_security_retirement": (
        ("oasi", "Retired Workers and Families", "Retired workers"),
    ),
    "social_security_disability": (("di", "Disabled Workers", "All Disabled Workers"),),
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
        if self.archive_member:
            locator = (
                f"{locator}; archive member {self.archive_member} "
                f"(archive sha256 {self.archive_sha256})"
            )
        return Source(
            url=self.url,
            retrieved=self.retrieved,
            sha256=self.sha256,
            locator=locator,
            publisher=self.publisher,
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
        capture = Capture(name=name, **entry)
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
        captures[name] = capture
    for capture in captures.values():
        if capture.rendered_from and capture.rendered_from not in captures:
            raise BackcastInputError(
                f"Capture {capture.name!r} renders {capture.rendered_from!r}, "
                "which the manifest does not list."
            )
    return captures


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
    every year in :data:`CENSUS_YEARS`, and every year every sex and age,
    with finite non-negative counts that add up: single ages to the all-ages
    row, and male plus female to both sexes.
    """
    table = pd.read_csv(io.BytesIO(data))
    columns = [c for c in table.columns if re.fullmatch(r"POPESTIMATE\d{4}", c)]
    if not {"SEX", "AGE"} <= set(table.columns) or not columns:
        raise BackcastInputError(
            "The Census file lacks SEX, AGE or POPESTIMATE<year> columns."
        )
    long = table.melt(
        id_vars=["SEX", "AGE"], value_vars=columns, var_name="column", value_name="n"
    )
    result = pd.DataFrame(
        {
            "year": long["column"].str.removeprefix("POPESTIMATE").astype(int),
            "sex": long["SEX"].astype(int),
            "age": long["AGE"].astype(int),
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


def _whole_number(text: str, what: str) -> int:
    cleaned = text.replace(",", "").replace("$", "").strip()
    if not re.fullmatch(r"-?\d+", cleaned):
        raise BackcastInputError(f"{what} is {text!r}, not a whole number.")
    return int(cleaned)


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
    ``benefits`` in dollars.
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
    households, persons, benefits = (float(v) for v in totals[0][1:4])
    return {"households": households, "persons": persons, "benefits": benefits}


_CBO_VALUE = re.compile(r"-?\d[\d,]*(?:\.\d+)?|\*{1,2}|n\.a\.")
_CBO_ROW = re.compile(r"(\S.*?)\s{2,}(\S.*)")
_CBO_STOPS = ("Page ", "PARTICIPATION", "KEY ASSUMPTIONS", "Average Monthly Benefit")


def _cbo_section(
    text: str, start: str
) -> dict[tuple[str, str], dict[int, float | None]]:
    """The rows of one section of a CBO baseline table's layout rendering.

    Keys are (heading, label); a heading is a line without values, such as
    "Survivors". Values are by the table's first twelve year columns; ``*``,
    ``**`` and ``n.a.`` (under half a unit, or not applicable) are None.
    """
    lines = text.splitlines()
    begin = [i for i, line in enumerate(lines) if line.strip().startswith(start)]
    if len(begin) != 1:
        raise BackcastInputError(
            f"The CBO table has {len(begin)} sections {start!r}, not one."
        )
    years: tuple[int, ...] = ()
    for line in reversed(lines[: begin[0]]):
        found = [int(token) for token in re.findall(r"\b(20\d\d)\b", line)]
        if len(found) >= 12:
            years = tuple(found[:12])
            break
    if not years or years != tuple(range(years[0], years[0] + 12)):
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
        if len(tokens) < len(years) or not all(
            _CBO_VALUE.fullmatch(token) for token in tokens
        ):
            raise BackcastInputError(f"Cannot read the CBO row {stripped!r}.")
        if (heading, label) in rows:
            raise BackcastInputError(f"The CBO table repeats {heading}: {label}.")
        rows[(heading, label)] = {
            year: (
                None if token in ("*", "**", "n.a.") else float(token.replace(",", ""))
            )
            for year, token in zip(years, tokens, strict=False)
        }
    if not rows:
        raise BackcastInputError(f"The CBO section {start!r} has no rows.")
    return rows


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
    (51307) baseline tables. Returns, for each of ``SOCIAL_SECURITY_COLUMNS``
    and ``"total"``, each year's (people, monthly benefits in dollars): the
    sum over the type's rows of count × average. A year in which a row is
    published only as fewer than 500 people is left out of its type.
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
    totals = {}
    for year in set.intersection(*(set(v) for v in result.values())):
        totals[year] = tuple(
            sum(result[column][year][i] for column in result) for i in (0, 1)
        )
    result["total"] = dict(sorted(totals.items()))
    return result


def cbo_di_benefit_outlays(di: str) -> dict[int, float]:
    """CBO's DI benefit outlays by fiscal year, in billions of dollars.

    Regular plus retroactive benefits (51307), the line to compare with DI
    benefit dollars; vocational rehabilitation and other outlays are left out.
    No scorecard row uses it yet: the frame's years are calendar years.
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
    for quantity in US_QUANTITIES:
        if quantity.name == name:
            return quantity
    raise BackcastInputError(
        f"No US quantity {name!r}; known: {[q.name for q in US_QUANTITIES]}."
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
    oasi, oasi_note = _cbo_rendering(CBO_OASI_CAPTURE, captures)
    di, di_note = _cbo_rendering(CBO_DI_CAPTURE, captures)
    table = cbo_beneficiaries(oasi, di)
    actuals = []
    for key, by_year in table.items():
        is_total = key == "total"
        quantity = (
            "cbo_beneficiaries"
            if is_total
            else f"cbo_{key.removeprefix('social_security_')}"
        )
        rows = (
            "every type"
            if is_total
            else "; ".join(
                f"{table.upper()} {heading}: {label}"
                for table, heading, label in CBO_COMPONENT_ROWS[key]
            )
        )
        for year in years:
            if year not in by_year:
                continue
            people, monthly = by_year[year]
            values = (
                {COUNT: people} if is_total else {COUNT: people, AMOUNT: 12 * monthly}
            )
            source_name = (
                CBO_DI_CAPTURE
                if key == "social_security_disability"
                else CBO_OASI_CAPTURE
            )
            actuals.append(
                Actual(
                    quantity=quantity,
                    year=year,
                    period="december",
                    values=values,
                    source=captures[source_name].source(
                        f"Beneficiaries and Average Monthly Benefit on December 31, "
                        f"{year}, rows {rows}; OASI {oasi_note}; DI {di_note}"
                    ),
                    level_comparable=False,
                    note=_CBO_BASELINE_NOTE,
                    series=CBO_BASELINE_SERIES,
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
        ),
    ]


#: SOI Table 1.4 wage measures in the Chronicle feed.
SOI_WAGE_MEASURES: Mapping[str, str] = {
    "wages_salaries_returns": COUNT,
    "wages_salaries_amount": AMOUNT,
}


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
    record set ``irs_soi.ty<year>.table_1_4``; years the feed lacks are
    skipped and the scorecard then reports the quantity as unscorable.
    """
    from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed

    pin = load_us_chronicle_feed()
    expected = expected_sha256 or pin.facts_sha256
    path = Path(facts_path)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != expected:
        raise BackcastInputError(
            f"Chronicle facts {path} have sha256 {digest}, not the pinned {expected}."
        )
    wanted = {int(year) for year in years}
    found: dict[tuple[int, str], dict[str, Any]] = {}
    carried: set[int] = set()
    for line in data.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        layout = row.get("layout") or {}
        period = row.get("period") or {}
        measure = layout.get("measure_id")
        year = period.get("value")
        if (
            measure not in SOI_WAGE_MEASURES
            or period.get("type") != "tax_year"
            or not isinstance(year, Integral)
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
                    metric: float(rows[measure]["value"])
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
    captures = load_captures() if captures is None else captures
    years = sorted({int(year) for year in years})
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
    """
    person = frame.person.copy()
    try:
        person[AGE_CELL_COLUMN] = age_cells(person["age"])
    except (KeyError, ValueError) as error:
        raise BackcastInputError(
            f"Cannot place persons in age cells: {error}"
        ) from error
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables[frame.schema.person_entity] = person
    tables.update({link: frame.link(link) for link in frame.links})
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def read_us_base_frame(path: str | Path, base_year: int) -> Frame:
    """A national Microcosm US release H5 as a frame, without the engine.

    The file must carry a table-format ``_time_period`` equal to
    ``base_year`` and store only household weights, as the annual builder
    requires of its base. The frame gains :data:`AGE_CELL_COLUMN`
    (:func:`with_age_cells`).
    """
    with pd.HDFStore(str(path), "r") as store:
        if "/_time_period" not in store.keys():
            raise BackcastInputError(f"{path} has no _time_period metadata.")
        period = store["_time_period"]
        if (
            len(period) != 1
            or not isinstance(period.iloc[0], Integral)
            or int(period.iloc[0]) != int(base_year)
        ):
            raise BackcastInputError(
                f"{path} describes {list(period)}, not base year {base_year}."
            )
        tables = {
            entity: read_frame_table(store, entity) for entity in US_SCHEMA.entities
        }
    if "household_weight" not in tables["household"]:
        raise BackcastInputError(f"{path} stores no household_weight.")
    weights = tables["household"].pop("household_weight").to_numpy(dtype=float)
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


def _year_map(values: Mapping[str, Any], what: str) -> dict[int, float]:
    result = {}
    for year, value in values.items():
        if not re.fullmatch(r"\d{4}", str(year)):
            raise BackcastInputError(f"{what} has a non-year key {year!r}.")
        number = float(value)
        if not math.isfinite(number):
            raise BackcastInputError(f"{what} {year} is not finite.")
        result[int(year)] = number
    return result


@dataclass(frozen=True)
class SeriesInputs:
    """National series for a backcast, and the series identifier of each."""

    series: SeriesProjection
    column_series: Mapping[str, str]
    series_ids: Mapping[str, str]
    source: str
    population: Mapping[int, float] | None = None
    population_series: str | None = None
    forecast_series: tuple[str, ...] = ()


_SERIES_KEYS = {
    "totals",
    "indices",
    "column_series",
    "series_ids",
    "population",
    "population_series",
    "forecast_series",
    "source",
}


def read_series(path: str | Path) -> SeriesInputs:
    """A series file.

    Keys: ``totals`` and ``indices`` (``name -> {year: value}``),
    ``column_series`` (``column -> name``), ``series_ids`` (``total name ->
    series identifier``, one for every total), an optional ``population``
    (total population by year) with its ``population_series``, an optional
    ``forecast_series`` (the identifiers whose target-year values are
    projections, required under ``--vintage mixed``), and ``source``.
    """
    payload = json.loads(Path(path).read_text())
    unknown = sorted(set(payload) - _SERIES_KEYS)
    if unknown:
        raise BackcastInputError(f"Series file {path} has unknown keys {unknown}.")
    if not payload.get("source"):
        raise BackcastInputError(f"Series file {path} names no source.")
    totals = {
        name: _year_map(values, f"total {name!r}")
        for name, values in payload.get("totals", {}).items()
    }
    indices = {
        name: _year_map(values, f"index {name!r}")
        for name, values in payload.get("indices", {}).items()
    }
    series_ids = {str(n): str(i) for n, i in payload.get("series_ids", {}).items()}
    unnamed = sorted(set(totals) - set(series_ids))
    if unnamed:
        raise BackcastInputError(
            f"Series file {path} gives totals {unnamed} no series_ids entry; "
            f"name each total's statistical series (for example "
            f"{SSA_PAYMENTS_SERIES!r})."
        )
    population = payload.get("population")
    population_series = payload.get("population_series")
    if population is not None and not population_series:
        raise BackcastInputError(
            f"Series file {path} gives a population and no population_series."
        )
    forecast_series = payload.get("forecast_series", [])
    if not isinstance(forecast_series, list):
        raise BackcastInputError(
            f"Series file {path} forecast_series is not a list of identifiers."
        )
    return SeriesInputs(
        series=SeriesProjection(totals=totals, indices=indices),
        forecast_series=tuple(str(name) for name in forecast_series),
        column_series={
            str(c): str(s) for c, s in payload.get("column_series", {}).items()
        },
        series_ids=series_ids,
        source=str(payload["source"]),
        population=_year_map(population, "population")
        if population is not None
        else None,
        population_series=str(population_series) if population is not None else None,
    )


#: policyengine-us holds SSA calendar-year Social Security payments through
#: 2023 and another basis from 2024, in the CBO series and in the SOI series
#: it extends.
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
            "(calendar-year SSA payments, then another basis), so their growth "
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
        # later than the base year, so every engine series counts as one until
        # engine_outturn_identities finds the outturn it holds over the pair.
        forecast_series=(
            *(ENGINE_SERIES_PREFIX + name for name in totals),
            ENGINE_SERIES_PREFIX + population_path,
        ),
    )


#: Relative tolerance within which an engine total's growth over a pair of
#: years counts as an outturn's growth.
SAME_GROWTH_RTOL = 1e-9


def engine_outturn_identities(
    chosen: SeriesInputs,
    actuals: ActualSet,
    years: Sequence[int],
    quantities: Sequence[Quantity] | None = None,
) -> SeriesInputs:
    """Name each engine total by the outturn series it holds over ``years``.

    policyengine-us stores published outturns in its uprating parameters up
    to a last outturn year: its Social Security total carries SSA Table 4.A3
    calendar-year payments through 2023. Over a pair inside that span a
    method grown by the engine's total is fitted to the outturn, and its rows
    must be labelled targeted, not held out.

    An engine total (series identifier under :data:`ENGINE_SERIES_PREFIX`)
    takes an actual's series identifier when, over ``years``, its growth
    equals the actual's amount growth within :data:`SAME_GROWTH_RTOL`, and
    every amount column of the actual's quantity is grown by that total.
    The total then leaves ``forecast_series``. A total that matches two
    series is refused. Totals from a ``--series`` file keep the identifiers
    the file names.
    """
    base_year, target_year = (int(year) for year in years)
    quantities = US_QUANTITIES if quantities is None else quantities
    totals = chosen.series.totals
    matches: dict[str, set[str]] = {}
    for quantity in quantities:
        names = {chosen.column_series.get(c) for c in quantity.amount_columns}
        if len(names) != 1 or AMOUNT not in quantity.metrics:
            continue
        (name,) = names
        if name not in totals:
            continue
        if not chosen.series_ids.get(name, "").startswith(ENGINE_SERIES_PREFIX):
            continue
        held = actuals.years(quantity.name)
        if base_year not in held or target_year not in held:
            continue
        base = actuals.get(quantity.name, base_year)
        target = actuals.get(quantity.name, target_year)
        if AMOUNT not in base.values or AMOUNT not in target.values:
            continue
        if base.series != target.series:
            continue
        engine = totals[name]
        if base_year not in engine or target_year not in engine:
            continue
        if engine[base_year] <= 0 or base.values[AMOUNT] <= 0:
            continue
        growth = engine[target_year] / engine[base_year]
        published = target.values[AMOUNT] / base.values[AMOUNT]
        if math.isclose(growth, published, rel_tol=SAME_GROWTH_RTOL, abs_tol=0.0):
            matches.setdefault(name, set()).add(base.series)
    ambiguous = {name: sorted(ids) for name, ids in matches.items() if len(ids) > 1}
    if ambiguous:
        raise BackcastInputError(
            f"Engine totals {ambiguous} grow from {base_year} to {target_year} "
            "exactly as more than one outturn series; name their series in a "
            "--series file instead."
        )
    if not matches:
        return chosen
    renamed = {name: next(iter(ids)) for name, ids in matches.items()}
    old_ids = {chosen.series_ids[name] for name in renamed}
    kept = {
        chosen.series_ids[name] for name in chosen.series_ids if name not in renamed
    }
    return replace(
        chosen,
        series_ids={
            name: renamed.get(name, series_id)
            for name, series_id in chosen.series_ids.items()
        },
        forecast_series=tuple(
            series_id
            for series_id in chosen.forecast_series
            if series_id not in old_ids - kept
        ),
        source=chosen.source
        + "; "
        + ", ".join(
            f"{name} holds {series_id} over {base_year}-{target_year}"
            for name, series_id in sorted(renamed.items())
        ),
    )


def _option_value(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def us_methods(
    names: Sequence[str], variants: Sequence[str] = ()
) -> list[ProjectionMethod]:
    """Methods by name, plus static-aging variants as ``NAME:key=value,...``.

    Names: ``uniform_per_capita``, ``uniform_aggregate``, ``static_aging``
    (the annual builder's settings, :data:`STATIC_AGING_SETTINGS`). A
    variant starts from those settings and overrides the given keys, for
    example ``chi_square:l2_basis=\"chi_square\",l2_lambda=0.01``.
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
        for option in options.split(","):
            key, equals, value = option.partition("=")
            if not equals or not key:
                raise BackcastInputError(f"Variant option {option!r} is not key=value.")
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
    empty = [
        metric
        for metric in quantity.metrics
        if not (math.isfinite(measured[metric]) and measured[metric] > 0)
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
    years = (base_year, target_year)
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
        chosen = [us_quantity(name) for name in quantities]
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
            "path of an SSA Trustees population file (SSPopJul_TR<year>.csv)."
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


def _check_vintage(args: argparse.Namespace) -> None:
    """Refuse a vintage the inputs cannot have.

    Census estimates are outturns published after the target year, so they
    are never a forecast made from the base year. policyengine-us parameters
    mix outturns with CBO projections made after the base year, so they are
    neither realized nor a real-time forecast.
    """
    if args.demographics == "census" and args.vintage == FORECAST:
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
    if args.demographics != "census" and args.vintage == REALIZED:
        raise BackcastInputError(
            "An SSA Trustees population is a projection, not an outturn; pass "
            f"--vintage {FORECAST} or {MIXED}."
        )
    if args.demographics != "census" and args.vintage == FORECAST:
        report = re.search(r"TR(\d{4})", Path(args.demographics).name)
        if report is None:
            raise BackcastInputError(
                "A forecast needs the Trustees Report year in the population "
                "file's name (SSPopJul_TR<year>.csv) to show it was published by "
                "the base year."
            )
        if int(report.group(1)) > args.base_year:
            raise BackcastInputError(
                f"The {report.group(1)} Trustees Report was published after base "
                f"year {args.base_year}, so its population is not a forecast made "
                f"from it; pass --vintage {MIXED}."
            )


_TRUSTEES_COLUMNS = ("Year", "Age", "M Tot", "F Tot")


def check_trustees_population(path: str | Path) -> None:
    """Refuse an SSA Trustees population file with gaps or bad counts.

    Every year must carry each single age from 0 to the file's top age once,
    with finite, non-negative male and female totals: a missing, repeated or
    blank row would change the cells and the population growth unseen.
    """
    table = pd.read_csv(path)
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
    ages = range(0, int(keys["Age"].max()) + 1)
    for year, group in keys.groupby("Year"):
        absent = sorted(set(ages) - set(group["Age"]))
        if absent or group["Age"].min() < 0:
            raise BackcastInputError(
                f"SSA population file {path} lacks ages {absent[:5]} in {year}."
            )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    args = command_parser().parse_args(argv)
    base = Path(args.base_h5)
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise BackcastInputError(f"Output directory {output} is not empty.")
    years = (args.base_year, args.target_year)
    _check_vintage(args)
    frame = read_us_base_frame(base, args.base_year)
    captures = load_captures()
    if args.demographics == "census":
        population = census_population(read_capture(CENSUS_CAPTURE, captures))
        demographics = census_demographics(population)
        demographics_series = CENSUS_SERIES
        population_totals = census_population_totals(population)
    else:
        from microcosm.calibrate.static_aging import ssa_population_projection

        check_trustees_population(args.demographics)
        demographics = ssa_population_projection(
            args.demographics,
            age_top=AGE_TOP,
            age_bands=dict(AGE_BANDS),
            age_column=AGE_CELL_COLUMN,
        )
        demographics_series = SSA_TRUSTEES_SERIES_PREFIX + Path(args.demographics).name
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
    if chosen.population is not None:
        population_totals = dict(chosen.population)
        population_series = str(chosen.population_series)
    forecast_series = set(chosen.forecast_series)
    if args.demographics != "census":
        forecast_series.add(demographics_series)
        if population_series == demographics_series:
            forecast_series.add(population_series)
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
        forecast_series=frozenset(forecast_series),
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
        "sha256": _sha256(base),
        "year": args.base_year,
    }
    report["skipped_quantities"] = skipped
    report["captures"] = {
        name: {"url": c.url, "retrieved": c.retrieved, "sha256": c.sha256}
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

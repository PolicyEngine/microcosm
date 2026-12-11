#!/usr/bin/env python3
"""Extract ONS public sector headcounts for the UK firm public sector rescale.

Reads the ONS *Public sector employment* reference table workbook, March 2025
edition (``datasets8.xlsx``, "Public sector employment, UK: March 2025"),
sheet ``Table 1`` (*Public sector employment by sector classification;
Headcount*, United Kingdom, thousands, seasonally adjusted), row ``Mar 2025``,
and writes ``ons_public_sector_employment.csv`` with one row for central
government (series G6NQ) and one for local government (series G6NT):

``sector,ons_legal_status,series_id,period,headcount_thousand``

``ons_legal_status`` is the ONS business-count legal status the firm build
spreads each headcount over (5 central government, 6 local authority).

openpyxl is imported only when a workbook is read, so engine-free CI, which
reads the committed CSV, never needs it.

Usage::

    uv run --no-sync python tools/extract_uk_firm_public_sector_table.py \\
        --xlsx <download>/datasets8.xlsx

    # Also record what a later edition gives for the same quarter.
    uv run --no-sync python tools/extract_uk_firm_public_sector_table.py \\
        --xlsx <download>/datasets8.xlsx --later-xlsx <download>/datasets3.xlsx

    # Exit 1 if re-extraction would change the committed CSV's bytes.
    uv run --no-sync python tools/extract_uk_firm_public_sector_table.py \\
        --xlsx <download>/datasets8.xlsx --check

``--industry`` (tier 2 step T4a) is a separate mode. It reads the same
workbook, pinned by size and sha256, with a standard-library reader
(``zipfile`` and ``xml.etree``; no openpyxl), and writes
``firm_public_sector_industry_2025/ons_public_sector_employment_by_industry.csv``:
Table 2 (*Public sector employment by industry; Headcount*) and five Table 1
columns, row ``Mar 2025``, with checks E1-E7 and the notes' text in the
provenance. It imports only the standard library and is run under ``-I``::

    .venv/bin/python -I tools/extract_uk_firm_public_sector_table.py \\
        --industry --xlsx <download>/datasets8.xlsx --access-date 2026-12-08
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = (
    REPOSITORY_ROOT
    / "packages"
    / "microcosm-build"
    / "tests"
    / "fixtures"
    / "uk"
    / "firm_public_sector_2025"
)
CSV_NAME = "ons_public_sector_employment.csv"
PROVENANCE_NAME = CSV_NAME + ".provenance.json"

LANDING_PAGE = (
    "https://www.ons.gov.uk/employmentandlabourmarket/peopleinwork/"
    "publicsectorpersonnel/datasets/publicsectoremploymentreferencetable"
)
_FILE_BASE = (
    "https://www.ons.gov.uk/file?uri=/employmentandlabourmarket/peopleinwork/"
    "publicsectorpersonnel/datasets/publicsectoremploymentreferencetable/"
)
XLSX_URL = _FILE_BASE + "march2025/datasets8.xlsx"
LATER_XLSX_URL = _FILE_BASE + "june2026/datasets3.xlsx"
#: The committed fixture's recorded access date: the default for
#: ``--access-date``, which the person who downloads the workbook sets.
ACCESS_DATE = "2026-11-22"

INDEX_SHEET = "Index"
EDITION_TITLE = "Public sector employment, UK: March 2025"
SHEET = "Table 1"
TITLE_PREFIX = "Table 1: Public sector employment by sector classification; Headcount"
UNITS = "United Kingdom (thousands), seasonally adjusted"
PERIOD = "Mar 2025"
#: sector, ONS legal status, series identifier, header words.
SECTORS = (
    ("central_government", 5, "G6NQ", ("Central", "government")),
    ("local_government", 6, "G6NT", ("Local", "government")),
)
HEADER = ("sector", "ons_legal_status", "series_id", "period", "headcount_thousand")


def _text(value: Any) -> str:
    return "" if value is None else " ".join(str(value).split())


def _period(value: Any) -> str:
    """A period label without a revision marker such as ``[r]``."""

    return _text(value).split("[")[0].strip()


def extract_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """The CSV rows from sheet ``Table 1``'s cell rows."""

    if not _text(rows[0][0]).startswith(TITLE_PREFIX):
        raise ValueError(f"unexpected title {_text(rows[0][0])!r}")
    if not any(_text(cell) == UNITS for row in rows[:8] for cell in row):
        raise ValueError(f"sheet lacks the units line {UNITS!r}")
    series_rows = [
        row for row in rows[:12] if SECTORS[0][2] in [_text(cell) for cell in row]
    ]
    if len(series_rows) != 1:
        raise ValueError(f"series row with {SECTORS[0][2]} found {len(series_rows)}x")
    series = [_text(cell) for cell in series_rows[0]]
    labels = rows[rows.index(series_rows[0]) - 2]
    period_rows = [row for row in rows if _period(row[0]) == PERIOD]
    if len(period_rows) != 1:
        raise ValueError(f"period {PERIOD!r} found {len(period_rows)}x")
    out = []
    for sector, status, series_id, words in SECTORS:
        if series.count(series_id) != 1:
            raise ValueError(f"series {series_id} found {series.count(series_id)}x")
        column = series.index(series_id)
        label = _text(labels[column])
        if not all(word in label for word in words) or "Total" in label:
            raise ValueError(f"series {series_id} sits under {label!r}")
        value = period_rows[0][column]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{sector}: expected a number, got {value!r}")
        if value <= 0 or value != int(value):
            raise ValueError(f"{sector}: expected whole thousands, got {value!r}")
        out.append((sector, status, series_id, PERIOD, int(value)))
    return out


def to_csv_bytes(rows: list[tuple[Any, ...]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _read(xlsx: Path) -> tuple[list[tuple[Any, ...]], list[str]]:
    import openpyxl  # noqa: PLC0415 - local-only dependency, kept out of CI imports

    book = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    try:
        rows = list(book[SHEET].iter_rows(values_only=True))
        index = [
            _text(row[0])
            for row in book[INDEX_SHEET].iter_rows(max_row=2, values_only=True)
        ]
    finally:
        book.close()
    return rows, index


def extract(xlsx: Path) -> tuple[list[tuple[Any, ...]], list[str]]:
    rows, index = _read(xlsx)
    if index[0] != EDITION_TITLE:
        raise ValueError(f"workbook is {index[0]!r}, not {EDITION_TITLE!r}")
    return extract_rows(rows), index


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _iso_date(value: str) -> str:
    try:
        return dt.date.fromisoformat(value).isoformat()
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"access date {value!r} is not YYYY-MM-DD"
        ) from None


def provenance(
    xlsx: Path,
    rows: list[tuple[Any, ...]],
    index: list[str],
    payload: bytes,
    access_date: str = ACCESS_DATE,
    later_xlsx: Path | None = None,
) -> dict[str, Any]:
    workbook = xlsx.read_bytes()
    record: dict[str, Any] = {
        "kind": "uk_firm_public_sector_employment_fixture",
        "schema_version": 1,
        "period": "March 2025 quarter (the last quarter of tax year 2024-25)",
        "accessed": access_date,
        "method": (
            "Figures were read from the downloaded workbook on the access date "
            "by tools/extract_uk_firm_public_sector_table.py; none was filled "
            "from memory. headcount_thousand is the Table 1 cell as published "
            "(thousands of people, seasonally adjusted). ons_legal_status is "
            "the firm build's mapping of each sector to an ONS business-count "
            "legal status (5 central government, 6 local authority), an "
            "assumption beyond the source."
        ),
        "source": {
            "publisher": "Office for National Statistics",
            "dataset_title": "Public sector employment",
            "landing_page": LANDING_PAGE,
            "url": XLSX_URL,
            "edition": f"March 2025 edition: {index[0]}; {index[1]}",
            "file": xlsx.name,
            "size_bytes": len(workbook),
            "sha256": _sha256(workbook),
            "sheet": SHEET,
            "table": (
                "Table 1: Public sector employment by sector classification; "
                "Headcount; United Kingdom (thousands), seasonally adjusted; "
                f"row '{PERIOD}'"
            ),
            "series": {sector: series_id for sector, _, series_id, _ in SECTORS},
            "survey": "Quarterly Public Sector Employment Survey",
            "licence": "Open Government Licence v3.0",
        },
        "edition_note": (
            "The March 2025 edition is not the dataset's latest: the landing "
            "page listed a June 2026 edition (release date 15 September 2026) "
            "on the access date. The March 2025 edition is used so the "
            "headcount is the first published estimate for the quarter that "
            "closes the 2024-25 frame; later editions revise it."
        ),
        "coverage": (
            "Headcount, full-time and part-time. Table 1 does not list the "
            "bodies in each sector; the workbook's Table 2 splits the public "
            "sector total by industry (HM Forces, police, public "
            "administration, education, National Health Service, other), and "
            "its Reclassification notes place English further education "
            "colleges and Network Rail in central government. Police "
            "(England and Wales) are based on projections (footnote 4). "
            "Public corporations (series G7AR) are not extracted."
        ),
        "extraction_date": dt.date.today().isoformat(),
        "tool": "tools/extract_uk_firm_public_sector_table.py",
        "command": (
            "uv run --no-sync python tools/extract_uk_firm_public_sector_table.py "
            "--xlsx <download>/datasets8.xlsx --later-xlsx <download>/datasets3.xlsx"
        ),
        "files": {
            CSV_NAME: {
                "sha256": _sha256(payload),
                "bytes": len(payload),
                "rows": len(rows),
                "columns": list(HEADER),
            }
        },
    }
    if later_xlsx is not None:
        later_rows, later_index = _read(later_xlsx)
        later = later_xlsx.read_bytes()
        record["later_edition"] = {
            "note": (
                "The same row and series in a later edition, recorded for "
                "comparison only; the CSV does not use it."
            ),
            "url": LATER_XLSX_URL,
            "edition": f"{later_index[0]}; {later_index[1]}",
            "file": later_xlsx.name,
            "size_bytes": len(later),
            "sha256": _sha256(later),
            "headcount_thousand": {row[0]: row[4] for row in extract_rows(later_rows)},
        }
    return record


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xlsx", type=Path, required=True)
    parser.add_argument("--later-xlsx", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--check",
        action="store_true",
        help="re-extract and compare bytes with the committed CSV; write nothing",
    )
    parser.add_argument(
        "--access-date",
        type=_iso_date,
        default=ACCESS_DATE,
        help=(
            "date (YYYY-MM-DD) the workbook was downloaded, written to the "
            f"provenance (default {ACCESS_DATE}, the committed fixture's)"
        ),
    )
    args = parser.parse_args(argv)
    xlsx = args.xlsx.resolve()
    rows, index = extract(xlsx)
    payload = to_csv_bytes(rows)
    if args.check:
        path = args.out / CSV_NAME
        if not path.is_file() or path.read_bytes() != payload:
            print(f"stale or missing: {CSV_NAME}", file=sys.stderr)
            return 1
        print(f"{CSV_NAME} matches the workbook")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / CSV_NAME).write_bytes(payload)
    later = args.later_xlsx.resolve() if args.later_xlsx else None
    record = provenance(xlsx, rows, index, payload, args.access_date, later)
    (args.out / PROVENANCE_NAME).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out / CSV_NAME} ({len(rows)} rows)")
    print(f"wrote {args.out / PROVENANCE_NAME}")
    return 0


# --- Tier 2 step T4a: Table 2 by industry, read with the standard library ----

INDUSTRY_OUT = DEFAULT_OUT.parent / "firm_public_sector_industry_2025"
INDUSTRY_CSV_NAME = "ons_public_sector_employment_by_industry.csv"
INDUSTRY_PROVENANCE_NAME = INDUSTRY_CSV_NAME + ".provenance.json"
INDUSTRY_HEADER = ("table", "column", "series_id", "period", "headcount_thousand")
#: The workbook the T4a pre-registration pins (download record, 8 Dec 2026).
WORKBOOK_BYTES = 218_985
WORKBOOK_SHA256 = "00f38ef61bd115ac0acc9a2351530feedd8e68f3982fd86e9a9f823311698cd2"
MAX_MEMBER_BYTES = 50 * 1024 * 1024
TABLE_2_SHEET = "Table 2"
RECLASSIFICATION_SHEET = "Reclassification notes"
#: Table 2: column, series, required words in its label.
TABLE_2_SERIES = (
    ("construction", "G7ER", ("Construction",)),
    ("hm_forces", "G7EU", ("HM Forces",)),
    ("police", "G7EX", ("Police",)),
    ("public_administration", "G7F2", ("Public administration",)),
    ("education", "G7F5", ("Education",)),
    ("nhs", "G7FG", ("National Health Service",)),
    ("other_health_and_social_work", "G7FJ", ("Other health and social work",)),
    ("other_public_sector", "G7FM", ("Other public sector",)),
    ("total_public_sector", "G7AU", ("Total public sector",)),
)
#: Table 1: column, series, required words, whether "Total" is allowed.
TABLE_1_SERIES = (
    ("central_government", "G6NQ", ("Central", "government"), False),
    ("local_government", "G6NT", ("Local", "government"), False),
    ("general_government", "G6NW", ("general government", "Total"), True),
    ("public_corporations", "G7AR", ("public corporations",), True),
    ("total_public_sector", "G7AU", ("Total public sector",), True),
)
#: Table 2 column -> industry class (the T4a mapping; an assumption).
INDUSTRY_CLASSES = {
    "construction": "other",
    "hm_forces": "O",
    "police": "O",
    "public_administration": "O",
    "education": "P",
    "nhs": "Q",
    "other_health_and_social_work": "Q",
    "other_public_sector": "other",
}
#: The committed Table 1 fixture's values (thousands): check E1.
E1_TABLE_1 = {"central_government": 4020, "local_government": 1977}
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"


def _xml(data: bytes) -> Any:
    import xml.etree.ElementTree as ET  # noqa: PLC0415 - standard library

    if b"<!DOCTYPE" in data.upper():
        raise ValueError("refusing XML with a DOCTYPE")
    return ET.fromstring(data)


def _column_index(ref: str) -> int:
    letters = "".join(ch for ch in ref if ch.isalpha())
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch.upper()) - 64)
    return index - 1


def _number(text: str) -> int | float:
    value = float(text)
    if value == int(value) and not any(ch in text for ch in ".eE"):
        return int(value)
    return value


def read_xlsx_sheets(
    xlsx: Path, names: Sequence[str]
) -> dict[str, list[tuple[Any, ...]]]:
    """Dense cell rows (from row 1) of the named sheets, standard library only.

    Cells are ``str`` (shared or inline strings), ``int`` or ``float``
    (numbers), ``bool`` or ``None``. Refuses a workbook whose members total
    over ``MAX_MEMBER_BYTES`` uncompressed, a member name that is absolute or
    climbs (``..``), and any XML with a DOCTYPE. Only the workbook, its
    relationships, the shared strings and the named sheets are parsed.
    """

    import zipfile  # noqa: PLC0415 - standard library

    def path_of(target: str) -> str:
        target = target.lstrip("/")
        return target if target.startswith("xl/") else "xl/" + target

    with zipfile.ZipFile(xlsx) as book:
        sizes = {info.filename: info.file_size for info in book.infolist()}
        for name in sizes:
            parts = name.replace("\\", "/").split("/")
            if name.startswith(("/", "\\")) or ":" in name or ".." in parts:
                raise ValueError(f"refusing workbook member name {name!r}")
        if sum(sizes.values()) > MAX_MEMBER_BYTES:
            raise ValueError(
                f"workbook is {sum(sizes.values())} bytes uncompressed in all"
            )

        def member(name: str) -> bytes:
            if name not in sizes:
                raise ValueError(f"workbook has no member {name}")
            if sizes[name] > MAX_MEMBER_BYTES:
                raise ValueError(f"member {name} is {sizes[name]} bytes uncompressed")
            return book.read(name)

        workbook = _xml(member("xl/workbook.xml"))
        rels = _xml(member("xl/_rels/workbook.xml.rels"))
        targets = {
            rel.get("Id"): rel.get("Target")
            for rel in rels.iter(f"{{{_PKG_REL}}}Relationship")
        }
        sheets = {
            sheet.get("name"): targets[sheet.get(f"{{{_REL_NS}}}id")]
            for sheet in workbook.iter(f"{{{_NS['m']}}}sheet")
        }
        shared: list[str] = []
        if "xl/sharedStrings.xml" in sizes:
            for si in _xml(member("xl/sharedStrings.xml")).findall("m:si", _NS):
                phonetic = {
                    id(t)
                    for ph in si.iter(f"{{{_NS['m']}}}rPh")
                    for t in ph.iter(f"{{{_NS['m']}}}t")
                }
                shared.append(
                    "".join(
                        t.text or ""
                        for t in si.iter(f"{{{_NS['m']}}}t")
                        if id(t) not in phonetic
                    )
                )
        out: dict[str, list[tuple[Any, ...]]] = {}
        for name in names:
            if name not in sheets:
                raise ValueError(f"workbook has no sheet {name!r}")
            root = _xml(member(path_of(sheets[name])))
            cells: dict[int, dict[int, Any]] = {}
            for row in root.iter(f"{{{_NS['m']}}}row"):
                r = int(row.get("r")) - 1
                for c in row.findall("m:c", _NS):
                    kind = c.get("t", "n")
                    v = c.find("m:v", _NS)
                    if kind == "s":
                        value: Any = shared[int(v.text)]
                    elif kind == "inlineStr":
                        value = "".join(
                            t.text or "" for t in c.iter(f"{{{_NS['m']}}}t")
                        )
                    elif v is None or v.text is None:
                        value = None
                    elif kind == "b":
                        value = v.text == "1"
                    elif kind in ("str", "e"):
                        value = v.text
                    else:
                        value = _number(v.text)
                    cells.setdefault(r, {})[_column_index(c.get("r"))] = value
            height = max(cells, default=-1) + 1
            width = max((max(row) for row in cells.values() if row), default=-1) + 1
            out[name] = [
                tuple(cells.get(r, {}).get(k) for k in range(width))
                for r in range(height)
            ]
    return out


def _label(value: Any) -> str:
    """A header label without note markers (trailing numbers, ``[note N]``)."""

    import re  # noqa: PLC0415 - standard library

    text = re.sub(r"\[note \d+\]", " ", _text(value), flags=re.IGNORECASE)
    words = text.split()
    while words and words[-1].isdigit():
        words.pop()
    return " ".join(words)


def _series_row(rows: list[tuple[Any, ...]], anchor: str, limit: int) -> int:
    found = [i for i, row in enumerate(rows[:limit]) if anchor in map(_text, row)]
    if len(found) != 1:
        raise ValueError(f"series row with {anchor} found {len(found)}x")
    return found[0]


def _column_label(rows: list[tuple[Any, ...]], series_row: int, column: int) -> str:
    for r in range(series_row - 1, max(series_row - 5, -1), -1):
        if column < len(rows[r]) and _label(rows[r][column]):
            return _label(rows[r][column])
    return ""


def _period_row(rows: list[tuple[Any, ...]], series_row: int) -> int:
    below = range(series_row + 1, len(rows))
    first = [r for r in below if rows[r] and _period(rows[r][0]) == PERIOD]
    if len(first) != 1:
        raise ValueError(f"period {PERIOD!r} found {len(first)}x")
    changes = [r for r in below if rows[r] and "change" in _text(rows[r][0]).lower()]
    if changes and first[0] > changes[0]:
        raise ValueError(f"period {PERIOD!r} sits below the first change row")
    return first[0]


def _value(row: tuple[Any, ...], column: int, name: str) -> int | float:
    import math  # noqa: PLC0415 - standard library

    value = row[column] if column < len(row) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name}: not finite")
    return value


def extract_table_2(rows: list[tuple[Any, ...]]) -> dict[str, int | float]:
    """Table 2's March 2025 values (thousands) by column, checked."""

    title = _text(rows[0][0]) if rows and rows[0] else ""
    if not (
        title.startswith("Table 2")
        and "Public sector employment by industry" in title
        and "Headcount" in title
    ):
        raise ValueError(f"unexpected Table 2 title {title!r}")
    if not any(_text(cell) == UNITS for row in rows[:8] for cell in row):
        raise ValueError(f"Table 2 lacks the units line {UNITS!r}")
    s = _series_row(rows, "G7AU", 15)
    series = [_text(cell) for cell in rows[s]]
    p = _period_row(rows, s)
    out: dict[str, int | float] = {}
    for column, series_id, words in TABLE_2_SERIES:
        if series.count(series_id) != 1:
            raise ValueError(f"series {series_id} found {series.count(series_id)}x")
        k = series.index(series_id)
        label = _column_label(rows, s, k)
        if not all(word in label for word in words):
            raise ValueError(f"series {series_id} sits under {label!r}")
        if "Total" in label and series_id != "G7AU":
            raise ValueError(f"series {series_id} sits under a total {label!r}")
        value = _value(rows[p], k, column)
        if value < 0 or (series_id == "G7AU" and value <= 0):
            raise ValueError(f"{column}: expected a non-negative value, got {value!r}")
        out[column] = value
    return out


def extract_table_1(rows: list[tuple[Any, ...]]) -> dict[str, int | float]:
    """Five Table 1 columns' March 2025 values (thousands), checked."""

    if not _text(rows[0][0]).startswith(TITLE_PREFIX):
        raise ValueError(f"unexpected Table 1 title {_text(rows[0][0])!r}")
    if not any(_text(cell) == UNITS for row in rows[:8] for cell in row):
        raise ValueError(f"Table 1 lacks the units line {UNITS!r}")
    s = _series_row(rows, "G6NQ", 12)
    series = [_text(cell) for cell in rows[s]]
    labels = rows[s - 2]
    p = _period_row(rows, s)
    out: dict[str, int | float] = {}
    for column, series_id, words, total_ok in TABLE_1_SERIES:
        if series.count(series_id) != 1:
            raise ValueError(f"series {series_id} found {series.count(series_id)}x")
        k = series.index(series_id)
        label = _label(labels[k]) if k < len(labels) else ""
        if not all(word in label for word in words) or (
            not total_ok and "Total" in label
        ):
            raise ValueError(f"series {series_id} sits under {label!r}")
        value = _value(rows[p], k, column)
        if value <= 0:
            raise ValueError(f"{column}: expected a positive value, got {value!r}")
        out[column] = value
    return out


def industry_checks(
    table_2: dict[str, int | float], table_1: dict[str, int | float]
) -> dict[str, Any]:
    """E1-E7 of the T4a pre-registration (thousands); E7 is report-only."""

    import math  # noqa: PLC0415 - standard library

    total = table_2["total_public_sector"]
    components = math.fsum(table_2[c] for c in INDUSTRY_CLASSES)
    opq = math.fsum(table_2[c] for c, k in INDUSTRY_CLASSES.items() if k != "other")
    pins = table_1["central_government"] + table_1["local_government"]
    outside = table_2["construction"] + table_2["other_public_sector"]
    pc, gg = table_1["public_corporations"], table_1["general_government"]
    implied = outside - pc + (pins - gg)
    return {
        "E1": {
            "values": {k: table_1[k] for k in E1_TABLE_1},
            "expected": dict(E1_TABLE_1),
            "holds": all(table_1[k] == v for k, v in E1_TABLE_1.items()),
        },
        "E2": {
            "table_2_total": total,
            "table_1_total": table_1["total_public_sector"],
            "holds": total == table_1["total_public_sector"],
        },
        "E3": {
            "sum_of_components": components,
            "gap": components - total,
            "limit": 0.01 * total,
            "holds": abs(components - total) <= 0.01 * total,
        },
        "E4": {
            "general_government_plus_public_corporations": gg + pc,
            "gap": gg + pc - table_1["total_public_sector"],
            "limit": 0.01 * total,
            "holds": abs(gg + pc - table_1["total_public_sector"]) <= 0.01 * total,
        },
        "E5": {"o_p_q": opq, "pins": pins, "holds": opq < pins},
        "E6": {
            "construction_plus_other_public_sector": outside,
            "public_corporations": pc,
            "slack": 0.005 * total,
            "holds": outside >= pc - 0.005 * total,
        },
        "E7": {
            "implied_general_government_other": implied,
            "residual_other": pins - opq,
            "difference": implied - (pins - opq),
            "unexpected": abs(implied - (pins - opq)) > 60,
        },
    }


def industry_targets(
    table_2: dict[str, int | float], table_1: dict[str, int | float]
) -> dict[str, dict[str, float]]:
    """Class targets (people) under the rule, and OS61's memo (never used)."""

    import math  # noqa: PLC0415 - standard library

    pins = 1000.0 * (table_1["central_government"] + table_1["local_government"])
    levels = {
        cls: 1000.0
        * math.fsum(table_2[c] for c, k in INDUSTRY_CLASSES.items() if k == cls)
        for cls in ("O", "P", "Q", "other")
    }
    targets = {cls: levels[cls] for cls in ("O", "P", "Q")}
    targets["other"] = pins - math.fsum(targets.values())
    components = math.fsum(levels.values())
    memo = {cls: pins * levels[cls] / components for cls in levels}
    return {"targets": targets, "memo": memo}


def _published(value: int | float) -> int | float | str:
    if isinstance(value, int) or value == int(value):
        return int(value)
    return repr(float(value))


def industry_rows(
    table_2: dict[str, int | float], table_1: dict[str, int | float]
) -> list[tuple[Any, ...]]:
    rows = [
        ("table_2", column, series_id, PERIOD, _published(table_2[column]))
        for column, series_id, _ in TABLE_2_SERIES
    ]
    rows += [
        ("table_1", column, series_id, PERIOD, _published(table_1[column]))
        for column, series_id, _, _ in TABLE_1_SERIES
    ]
    return rows


def industry_csv_bytes(rows: list[tuple[Any, ...]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(INDUSTRY_HEADER)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def _notes(rows: list[tuple[Any, ...]]) -> dict[str, str]:
    import re  # noqa: PLC0415 - standard library

    out = {}
    for row in rows:
        text = _text(row[0]) if row else ""
        match = re.match(r"^(\d+)\.\s", text)
        if match:
            out[match.group(1)] = text
    return out


def _all_text(rows: list[tuple[Any, ...]]) -> list[str]:
    return [
        " | ".join(_text(cell) for cell in row if isinstance(cell, str) and _text(cell))
        for row in rows
        if any(isinstance(cell, str) and _text(cell) for cell in row)
    ]


def check_workbook(xlsx: Path) -> bytes:
    """The workbook's bytes; raises unless size and sha256 equal the pins."""

    data = xlsx.read_bytes()
    if len(data) != WORKBOOK_BYTES or _sha256(data) != WORKBOOK_SHA256:
        raise ValueError(
            f"{xlsx.name} is {len(data)} bytes, sha256 {_sha256(data)}; the "
            f"pinned workbook is {WORKBOOK_BYTES} bytes, {WORKBOOK_SHA256}"
        )
    return data


def extract_industry(xlsx: Path) -> dict[str, Any]:
    """Read, check and return everything the industry fixture needs."""

    workbook = check_workbook(xlsx)
    sheets = read_xlsx_sheets(
        xlsx, (INDEX_SHEET, SHEET, TABLE_2_SHEET, RECLASSIFICATION_SHEET)
    )
    index = [_text(row[0]) if row else "" for row in sheets[INDEX_SHEET][:2]]
    if not index or index[0] != EDITION_TITLE:
        raise ValueError(f"workbook is {index[:1]!r}, not {EDITION_TITLE!r}")
    table_2 = extract_table_2(sheets[TABLE_2_SHEET])
    table_1 = extract_table_1(sheets[SHEET])
    checks = industry_checks(table_2, table_1)
    failed = [k for k in ("E1", "E2", "E3", "E4", "E5", "E6") if not checks[k]["holds"]]
    return {
        "workbook": workbook,
        "index": index,
        "table_2": table_2,
        "table_1": table_1,
        "checks": checks,
        "failed": failed,
        "targets": industry_targets(table_2, table_1) if not failed else None,
        "table_2_notes": {
            k: v
            for k, v in _notes(sheets[TABLE_2_SHEET]).items()
            if k in {"3", "4", "5", "6", "7"}
        },
        "reclassification_notes": _all_text(sheets[RECLASSIFICATION_SHEET]),
    }


def industry_provenance(
    xlsx: Path, extracted: dict[str, Any], payload: bytes, rows: int, access_date: str
) -> dict[str, Any]:
    workbook = extracted["workbook"]
    index = extracted["index"]
    return {
        "kind": "uk_firm_public_sector_employment_by_industry_fixture",
        "schema_version": 1,
        "period": "March 2025 quarter (the last quarter of tax year 2024-25)",
        "accessed": access_date,
        "extraction_date": dt.date.today().isoformat(),
        "method": (
            "Read from the downloaded workbook by "
            "tools/extract_uk_firm_public_sector_table.py --industry (standard "
            "library reader, no openpyxl) after the T4a pre-registration was "
            "timestamped; none from memory. headcount_thousand is the cell as "
            "published (thousands of people, seasonally adjusted)."
        ),
        "source": {
            "publisher": "Office for National Statistics",
            "dataset_title": "Public sector employment",
            "landing_page": LANDING_PAGE,
            "url": XLSX_URL,
            "edition": f"March 2025 edition: {'; '.join(index)}",
            "file": xlsx.name,
            "size_bytes": len(workbook),
            "sha256": _sha256(workbook),
            "sheets": [SHEET, TABLE_2_SHEET],
            "row": PERIOD,
            "series": {
                "table_2": {c: s for c, s, _ in TABLE_2_SERIES},
                "table_1": {c: s for c, s, _, _ in TABLE_1_SERIES},
            },
            "survey": "Quarterly Public Sector Employment Survey",
            "licence": "Open Government Licence v3.0",
        },
        "assumptions": {
            "note": "Beyond the source; the T4a pre-registration's OS65 and OS66.",
            "mapping": dict(INDUSTRY_CLASSES),
            "public_corporations": (
                "assumed to hold no employment in Table 2's HM Forces, Police, "
                "Public administration, Education, National Health Service or "
                "Other health and social work columns; O, P and Q take Table 2's "
                "levels and other is the Table 1 pins' (G6NQ + G6NT) residual"
            ),
        },
        "checks": extracted["checks"],
        "class_targets": extracted["targets"]["targets"],
        "memo_targets_os61_default": extracted["targets"]["memo"],
        "table_2_notes": extracted["table_2_notes"],
        "reclassification_notes": extracted["reclassification_notes"],
        "tool": "tools/extract_uk_firm_public_sector_table.py",
        "command": (
            ".venv/bin/python -I tools/extract_uk_firm_public_sector_table.py "
            f"--industry --xlsx <download>/datasets8.xlsx --access-date {access_date}"
        ),
        "files": {
            INDUSTRY_CSV_NAME: {
                "sha256": _sha256(payload),
                "bytes": len(payload),
                "rows": rows,
                "columns": list(INDUSTRY_HEADER),
            }
        },
    }


def industry_main(argv: Sequence[str] | None = None) -> int:
    """``--industry``: write the T4a fixture. Exit 0 written, 2 a check failed."""

    parser = argparse.ArgumentParser(description="Extract ONS PSE Table 2 (T4a).")
    parser.add_argument("--industry", action="store_true", required=True)
    parser.add_argument("--xlsx", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=INDUSTRY_OUT)
    parser.add_argument("--access-date", type=_iso_date, required=True)
    args = parser.parse_args(argv)
    xlsx = args.xlsx.resolve()
    try:
        extracted = extract_industry(xlsx)
    except ValueError as error:
        print(f"STOP S2: {error}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001 - exits are 0 or 2 only
        print(f"STOP S2 (error): {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    checks = extracted["checks"]
    print(
        json.dumps({"table_2": extracted["table_2"], "table_1": extracted["table_1"]})
    )
    print(json.dumps(checks, indent=2))
    if extracted["failed"]:
        stop = "S3" if extracted["failed"] == ["E6"] else "S2"
        print(f"STOP {stop}: {extracted['failed']} failed", file=sys.stderr)
        return 2
    print(json.dumps(extracted["targets"], indent=2))
    rows = industry_rows(extracted["table_2"], extracted["table_1"])
    payload = industry_csv_bytes(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / INDUSTRY_CSV_NAME).write_bytes(payload)
    record = industry_provenance(xlsx, extracted, payload, len(rows), args.access_date)
    (args.out / INDUSTRY_PROVENANCE_NAME).write_text(
        json.dumps(record, indent=2) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.out / INDUSTRY_CSV_NAME} ({len(rows)} rows)")
    print(f"wrote {args.out / INDUSTRY_PROVENANCE_NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(industry_main() if "--industry" in sys.argv[1:] else main())

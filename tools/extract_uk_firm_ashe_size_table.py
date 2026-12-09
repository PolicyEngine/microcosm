#!/usr/bin/env python3
"""Read ONS ASHE weekly gross earnings by employer size band (tier 2 step T5).

The source is ONS user-requested data 004960, "Annual Survey of Hours and
Earnings (ASHE) 2003 to 2015 - Estimates of weekly gross earnings by employer
size band, UK" (``earningsbyemployersizeband20032015_tcm77-425890.xls``,
78,336 bytes, pinned by sha256 below). The file is a legacy Excel 97-2003
workbook: an OLE2 compound file holding a BIFF8 ``Workbook`` stream.

This tool reads it with the standard library only (``struct``; no xlrd, no
olefile). It is meant to be run under ``-I``. The reader:

- checks the compound-file header, the sector size, the sector count against
  the file length, and a 50 MB cap;
- follows FAT chains with a visited set, so a loop or a pointer outside the
  file is refused;
- reads only the ``Workbook`` stream (never ``_VBA_PROJECT``, macros or any
  other stream) and refuses an encrypted workbook (``FILEPASS``);
- decodes only cell records (shared strings, labels, numbers, RK and MULRK
  values, and formulas' cached results). Nothing in the file is executed.

``--extract`` (tier 2 step T5, after its pre-registration) finds Table B's
year header row and its mean and median blocks by label, never by position;
checks X2-X6 and E1-E3 (stop S2) and the window stability check E4 (stop
S3); and writes ``ashe_weekly_pay_by_employer_size.csv`` (144 rows) and its
provenance JSON into ``--out``. With ``--post-hoc-t5ph`` (T5-ph, post hoc,
after the pre-registered T5's stop S3) E4 is a report, not a stop: bands
whose window range exceeds 0.04 are labelled "window-unstable" in the
provenance and the summary. A stop prints the rule and any offending
cell's text, never a numeric value, and writes nothing. Exit codes are 0
(written) and 2 (any stop or exception); never 1. It imports only the
standard library.

``--headers`` prints the sheet names and every text cell with its position,
and for each row only the count of numeric cells. It prints no numeric value.

Usage::

    .venv/bin/python -I tools/extract_uk_firm_ashe_size_table.py \\
        --headers --xls <download>/earningsbyemployersizeband20032015_tcm77-425890.xls
    .venv/bin/python -I tools/extract_uk_firm_ashe_size_table.py \\
        --extract --xls <download>/earningsbyemployersizeband20032015_tcm77-425890.xls \\
        --access-date 2026-12-09 \\
        --out packages/microcosm-build/tests/fixtures/uk/firm_pay_by_size_2015
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import re
import shlex
import struct
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

WORKBOOK_NAME = "earningsbyemployersizeband20032015_tcm77-425890.xls"
WORKBOOK_URL = (
    "https://www.ons.gov.uk/file?uri=/employmentandlabourmarket/peopleinwork/"
    "earningsandworkinghours/adhocs/004960annualsurveyofhoursandearningsashe2003to2015"
    "estimatesofweeklygrossearningsbyemployersizebanduk/"
    "earningsbyemployersizeband20032015_tcm77-425890.xls"
)
WORKBOOK_BYTES = 78_336
WORKBOOK_SHA256 = "45f2b05e7623971bbd264f5336123248ee6bbdd13fc3bbd784702d7f54247541"
MAX_FILE_BYTES = 50 * 1024 * 1024

OLE_SIGNATURE = bytes.fromhex("d0cf11e0a1b11ae1")
FREESECT = 0xFFFFFFFF
ENDOFCHAIN = 0xFFFFFFFE
FATSECT = 0xFFFFFFFD
DIFSECT = 0xFFFFFFFC
MAX_REGULAR_SECT = 0xFFFFFFFA

# BIFF8 record types read here.
BOF, EOF, BOUNDSHEET, SST, CONTINUE = 0x0809, 0x000A, 0x0085, 0x00FC, 0x003C
LABELSST, LABEL, NUMBER, RK, MULRK = 0x00FD, 0x0204, 0x0203, 0x027E, 0x00BD
FORMULA, STRING, FILEPASS = 0x0006, 0x0207, 0x002F


class ReaderError(ValueError):
    """The file is not a well-formed BIFF8 workbook this reader accepts."""


# --- OLE2 compound file ------------------------------------------------------


def _u16(b: bytes, o: int) -> int:
    return struct.unpack_from("<H", b, o)[0]


def _u32(b: bytes, o: int) -> int:
    return struct.unpack_from("<I", b, o)[0]


@dataclass
class _Compound:
    data: bytes
    sector_size: int
    fat: list[int]
    sectors: int

    def sector(self, sid: int) -> bytes:
        if sid >= self.sectors:
            raise ReaderError(f"sector {sid} is outside the file")
        start = (sid + 1) * self.sector_size
        return self.data[start : start + self.sector_size]

    def chain(self, start: int, limit: int | None = None) -> list[int]:
        out: list[int] = []
        seen: set[int] = set()
        sid = start
        bound = limit if limit is not None else self.sectors
        while sid != ENDOFCHAIN:
            if sid > MAX_REGULAR_SECT or sid >= self.sectors or sid >= len(self.fat):
                raise ReaderError(f"chain points outside the file ({sid:#x})")
            if sid in seen:
                raise ReaderError("FAT chain loops")
            seen.add(sid)
            out.append(sid)
            if len(out) > bound:
                raise ReaderError("FAT chain longer than the file allows")
            sid = self.fat[sid]
        return out

    def read_chain(self, start: int, size: int | None = None) -> bytes:
        limit = None if size is None else -(-size // self.sector_size)
        payload = b"".join(self.sector(s) for s in self.chain(start, limit))
        if size is not None:
            if len(payload) < size:
                raise ReaderError("stream shorter than its directory size")
            payload = payload[:size]
        return payload


def _compound(data: bytes) -> _Compound:
    if len(data) > MAX_FILE_BYTES:
        raise ReaderError("file larger than 50 MB")
    if len(data) < 512 or data[:8] != OLE_SIGNATURE:
        raise ReaderError("not an OLE2 compound file")
    if _u16(data, 28) != 0xFFFE:
        raise ReaderError("unexpected byte order mark")
    major, shift = _u16(data, 26), _u16(data, 30)
    if (major, shift) not in {(3, 9), (4, 12)}:
        raise ReaderError(f"unsupported version/sector shift {major}/{shift}")
    sector_size = 1 << shift
    if (len(data) - sector_size) % sector_size and major == 4:
        raise ReaderError("file length is not a whole number of sectors")
    sectors = (len(data) - sector_size + sector_size - 1) // sector_size
    n_fat, n_difat, first_difat = _u32(data, 44), _u32(data, 72), _u32(data, 68)
    if n_fat > sectors or n_difat > sectors:
        raise ReaderError("sector counts exceed the file")
    fat_sids = [s for s in struct.unpack_from("<109I", data, 76) if s != FREESECT]
    per = sector_size // 4
    seen: set[int] = set()
    sid = first_difat
    for _ in range(n_difat):
        if sid >= sectors or sid in seen:
            raise ReaderError("DIFAT chain loops or leaves the file")
        seen.add(sid)
        block = data[(sid + 1) * sector_size : (sid + 2) * sector_size]
        entries = struct.unpack_from(f"<{per}I", block, 0)
        fat_sids += [s for s in entries[:-1] if s != FREESECT]
        sid = entries[-1]
    fat_sids = fat_sids[:n_fat]
    if len(fat_sids) != n_fat:
        raise ReaderError("fewer FAT sectors than the header states")
    fat: list[int] = []
    for s in fat_sids:
        if s >= sectors:
            raise ReaderError("FAT sector outside the file")
        block = data[(s + 1) * sector_size : (s + 2) * sector_size]
        fat += struct.unpack_from(f"<{per}I", block, 0)
    return _Compound(data, sector_size, fat, sectors)


def workbook_stream(data: bytes) -> bytes:
    """The ``Workbook`` stream's bytes (BIFF8). Nothing else is read."""

    comp = _compound(data)
    directory = comp.read_chain(_u32(data, 48))
    cutoff = _u32(data, 56)
    found: list[tuple[int, int]] = []
    for off in range(0, len(directory) - 127, 128):
        entry = directory[off : off + 128]
        name_len = _u16(entry, 64)
        if name_len < 2 or name_len > 64:
            continue
        name = entry[: name_len - 2].decode("utf-16-le", errors="replace")
        if entry[66] == 2 and name == "Workbook":
            size = _u32(entry, 120)
            found.append((_u32(entry, 116), size))
    if len(found) != 1:
        raise ReaderError(f"expected one Workbook stream, found {len(found)}")
    start, size = found[0]
    if size < cutoff:
        raise ReaderError("Workbook stream in the mini stream (not supported)")
    if size > MAX_FILE_BYTES:
        raise ReaderError("Workbook stream larger than 50 MB")
    return comp.read_chain(start, size)


# --- BIFF8 records -----------------------------------------------------------


def _records(stream: bytes) -> list[tuple[int, int, bytes]]:
    out = []
    pos = 0
    while pos + 4 <= len(stream):
        rtype, length = struct.unpack_from("<HH", stream, pos)
        if pos + 4 + length > len(stream):
            raise ReaderError("record runs past the end of the stream")
        out.append((pos, rtype, stream[pos + 4 : pos + 4 + length]))
        pos += 4 + length
    return out


class _Segments:
    """A cursor over a record and its CONTINUE records (for SST strings)."""

    def __init__(self, parts: list[bytes]) -> None:
        self.parts, self.i, self.o = parts, 0, 0

    def _ensure(self) -> None:
        while self.i < len(self.parts) and self.o >= len(self.parts[self.i]):
            self.i, self.o = self.i + 1, 0
        if self.i >= len(self.parts):
            raise ReaderError("SST runs past its records")

    def raw(self, n: int) -> bytes:
        out = bytearray()
        while n:
            self._ensure()
            part = self.parts[self.i]
            take = min(n, len(part) - self.o)
            out += part[self.o : self.o + take]
            self.o += take
            n -= take
        return bytes(out)

    def chars(self, count: int, high: bool) -> str:
        out: list[str] = []
        while count:
            if self.o >= len(self.parts[self.i]):
                self.i, self.o = self.i + 1, 0
                if self.i >= len(self.parts):
                    raise ReaderError("SST string runs past its records")
                high = bool(self.parts[self.i][0] & 1)
                self.o = 1
            part = self.parts[self.i]
            width = 2 if high else 1
            take = min(count, (len(part) - self.o) // width)
            if take == 0:
                raise ReaderError("SST string split inside a character")
            blob = part[self.o : self.o + take * width]
            out.append(blob.decode("utf-16-le" if high else "latin-1"))
            self.o += take * width
            count -= take
        return "".join(out)


def _sst(parts: list[bytes]) -> list[str]:
    cur = _Segments(parts)
    _total, unique = struct.unpack("<II", cur.raw(8))
    strings = []
    for _ in range(unique):
        cch = struct.unpack("<H", cur.raw(2))[0]
        flags = cur.raw(1)[0]
        runs = struct.unpack("<H", cur.raw(2))[0] if flags & 0x08 else 0
        ext = struct.unpack("<I", cur.raw(4))[0] if flags & 0x04 else 0
        # No _ensure() here: if the header ends a record, the characters
        # resume in the next CONTINUE after its own flag byte, which chars()
        # reads (MS-XLS; xlrd does the same).
        strings.append(cur.chars(cch, bool(flags & 1)))
        if runs or ext:
            cur.raw(4 * runs + ext)
    return strings


def _unicode(b: bytes, o: int, count_bytes: int) -> str:
    cch = b[o] if count_bytes == 1 else _u16(b, o)
    flags = b[o + count_bytes]
    start = o + count_bytes + 1
    if flags & 1:
        return b[start : start + 2 * cch].decode("utf-16-le")
    return b[start : start + cch].decode("latin-1")


def _rk(value: int) -> float:
    if value & 0x02:
        number = float(value >> 2 if value < 0x80000000 else (value >> 2) - (1 << 30))
    else:
        number = struct.unpack("<d", b"\0\0\0\0" + struct.pack("<I", value & ~3))[0]
    return number / 100 if value & 0x01 else number


@dataclass
class Sheet:
    name: str
    cells: dict[tuple[int, int], str | float] = field(default_factory=dict)


def read_xls(data: bytes) -> list[Sheet]:
    """Every sheet's cells: text as ``str``, numbers as ``float``."""

    stream = workbook_stream(data)
    records = _records(stream)
    if not records or records[0][1] != BOF:
        raise ReaderError("Workbook stream does not start with BOF")
    if _u16(records[0][2], 0) != 0x0600:
        raise ReaderError("not BIFF8")
    sheets_at: list[tuple[int, str]] = []
    strings: list[str] = []
    index = {pos: i for i, (pos, _, _) in enumerate(records)}
    for i, (_, rtype, body) in enumerate(records):
        if rtype == FILEPASS:
            raise ReaderError("encrypted workbook")
        if rtype == BOUNDSHEET and body[5] == 0:  # worksheets only
            sheets_at.append((_u32(body, 0), _unicode(body, 6, 1)))
        if rtype == SST:
            parts = [body]
            j = i + 1
            while j < len(records) and records[j][1] == CONTINUE:
                parts.append(records[j][2])
                j += 1
            strings = _sst(parts)
        if rtype == EOF:
            break
    sheets = []
    for pos, name in sheets_at:
        if pos not in index:
            raise ReaderError(f"sheet {name!r} points outside the stream")
        sheet = Sheet(name)
        pending: tuple[int, int] | None = None
        for _, rtype, body in records[index[pos] + 1 :]:
            if rtype == EOF:
                break
            if rtype == LABELSST:
                row, col, _xf, isst = struct.unpack_from("<HHHI", body, 0)
                if isst >= len(strings):
                    raise ReaderError("shared string index out of range")
                sheet.cells[(row, col)] = strings[isst]
            elif rtype == LABEL:
                row, col = struct.unpack_from("<HH", body, 0)
                sheet.cells[(row, col)] = _unicode(body, 6, 2)
            elif rtype == NUMBER:
                row, col, _xf, value = struct.unpack_from("<HHHd", body, 0)
                sheet.cells[(row, col)] = value
            elif rtype == RK:
                row, col, _xf, value = struct.unpack_from("<HHHI", body, 0)
                sheet.cells[(row, col)] = _rk(value)
            elif rtype == MULRK:
                row, first = struct.unpack_from("<HH", body, 0)
                last = _u16(body, len(body) - 2)
                for k in range(last - first + 1):
                    _xf, value = struct.unpack_from("<HI", body, 4 + 6 * k)
                    sheet.cells[(row, first + k)] = _rk(value)
            elif rtype == FORMULA:
                row, col = struct.unpack_from("<HH", body, 0)
                result = body[6:14]
                if result[6:8] == b"\xff\xff":
                    pending = (row, col) if result[0] == 0 else None
                else:
                    sheet.cells[(row, col)] = struct.unpack("<d", result)[0]
                    pending = None
            elif rtype == STRING and pending is not None:
                sheet.cells[pending] = _unicode(body, 0, 2)
                pending = None
        sheets.append(sheet)
    return sheets


# --- the source --------------------------------------------------------------


def check_workbook(xls: Path) -> bytes:
    data = xls.read_bytes()
    if len(data) != WORKBOOK_BYTES:
        raise ReaderError(f"{xls}: {len(data)} bytes, expected {WORKBOOK_BYTES}")
    sha = hashlib.sha256(data).hexdigest()
    if sha != WORKBOOK_SHA256:
        raise ReaderError(f"{xls}: sha256 {sha} differs from the pin")
    return data


def _numeric_text(text: str) -> bool:
    try:
        float(text.replace(",", "").strip())
    except ValueError:
        return False
    return True


def headers(sheets: list[Sheet]) -> str:
    """Sheet names, every text cell, and numeric-cell counts per row only."""

    lines = []
    for sheet in sheets:
        rows = sorted({r for r, _ in sheet.cells})
        lines.append(f"== sheet {sheet.name!r}: {len(sheet.cells)} cells")
        for r in rows:
            texts = [
                f"c{c}={v!r}"
                for (rr, c), v in sorted(sheet.cells.items())
                if rr == r and isinstance(v, str) and v.strip() and not _numeric_text(v)
            ]
            numbers = sum(
                1
                for (rr, _), v in sheet.cells.items()
                if rr == r and (not isinstance(v, str) or _numeric_text(v))
            )
            if texts or numbers:
                lines.append(f"r{r}: {' | '.join(texts)}  [numeric cells: {numbers}]")
    return "\n".join(lines)


#: The 16 period labels of the year header row, in published order.
PERIODS: tuple[str, ...] = (
    "2003",
    "2004",
    "2004 exc.",
    "2005",
    "2006",
    "2006*",
    "2007",
    "2008",
    "2009",
    "2010",
    "2011 soc00",
    "2011 soc10",
    "2012",
    "2013",
    "2014",
    "2015p",
)
WINDOW: tuple[str, ...] = ("2011 soc10", "2012", "2013", "2014", "2015p")
LAST = "2015p"
#: (fixture key, published row label), "All" first.
ROWS: tuple[tuple[str, str], ...] = (
    ("all", "All"),
    ("below_20", "Below 20"),
    ("20_49", "20-49"),
    ("50_99", "50-99"),
    ("100_249", "100-249"),
    ("250_499", "250-499"),
    ("500_999", "500-999"),
    ("1000_plus", "1,000 and above"),
)
BANDS: tuple[str, ...] = tuple(key for key, _ in ROWS[1:])
CHANGE_LABEL = "% annual change"
SHEETS = ("Notes", "Table A - Full-time", "Table B - All")
MEDIAN_HEADER = "median gross weekly earnings"
MEAN_HEADER = "mean gross weekly earnings"
#: Proposed amendment PA2 (pending the pre-build review): the share label
#: may carry one glued footnote letter, as published ("% of all jobsc (2015)").
SHARE_LABEL = re.compile(r"^% of all jobs[a-e]? \(2015\)$")
#: Proposed amendment PA3: the label column is the column of this text cell
#: in the year header row.
LABEL_HEADER = "employer size band"
#: Proposed amendment PA1: Table B's title may carry glued footnote letters
#: ("Alla employees' pay by employer size bandb").
TABLE_B_TITLE = re.compile(r"\ball[a-e]? employees\b")
YEAR_LIKE = re.compile(r"^(\d{4})(\D.*)?$")
CSV_FILE = "ashe_weekly_pay_by_employer_size.csv"
CSV_COLUMNS = ("statistic", "band", "period", "value", "marker")
E1_LIMIT = 0.05
E2_RANGE = (90.0, 101.0)
E2_ALL_RANGE = (99.0, 101.0)
E3_RANGE = (0.3, 3.0)
E4_LIMIT = 0.04
E5_LIMIT = 0.08
SHARE_AGREEMENT = 0.05


class StopError(Exception):
    """A pre-registered stop (S2 structure, S3 stability). Messages carry no
    numeric cell value."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def norm(text: str) -> str:
    """Whitespace collapsed, en/em dashes to '-', case folded."""

    text = text.replace("–", "-").replace("—", "-")
    return " ".join(text.split()).casefold()


def _is_number(value: object) -> bool:
    return isinstance(value, float) and not isinstance(value, bool)


def _year_like(value: object) -> bool:
    if _is_number(value):
        return value.is_integer() and 1990 <= value <= 2030
    if isinstance(value, str):
        match = YEAR_LIKE.match(norm(value))
        return bool(match) and 1990 <= int(match.group(1)) <= 2030
    return False


def _matches(value: object, label: str) -> bool:
    if label.isdigit():
        if _is_number(value):
            return value == float(int(label))
        return isinstance(value, str) and norm(value) == label
    return isinstance(value, str) and norm(value) == norm(label)


def _describe(value: object) -> str:
    """A cell for a stop message: text shown, numbers never."""

    if value is None:
        return "blank"
    if _is_number(value):
        return "a number"
    if _numeric_text(value):
        return "number-like text"
    return f"text {value!r}"


@dataclass(frozen=True)
class Layout:
    header_row: int
    columns: dict[str, int]
    share_column: int
    label_column: int
    median_rows: dict[str, int]
    mean_rows: dict[str, int]


def _row(sheet: Sheet, r: int) -> dict[int, str | float]:
    return {c: v for (rr, c), v in sheet.cells.items() if rr == r}


def _header_columns(
    sheet: Sheet, r: int, label_column: int | None = None
) -> tuple[dict[str, int], int, int | None]:
    """The year columns, the share column and the label column of row ``r``.

    The first header row must carry exactly one "Employer size band" cell. A
    repeated header (``label_column`` given) need not; if it has one, it must
    be in ``label_column`` (PA3, N6).
    """

    cells = _row(sheet, r)
    columns: dict[str, int] = {}
    for label in PERIODS:
        hits = [c for c, v in cells.items() if _matches(v, label)]
        if len(hits) != 1:
            raise StopError(
                "S2", f"X4: label {label!r} appears {len(hits)} times in row {r}"
            )
        columns[label] = hits[0]
    shares = [
        c for c, v in cells.items() if isinstance(v, str) and SHARE_LABEL.match(norm(v))
    ]
    if len(shares) != 1:
        raise StopError(
            "S2", f"X4: the jobs share label appears {len(shares)} times in row {r}"
        )
    used = set(columns.values())
    for c, v in sorted(cells.items()):
        if c not in used and _year_like(v):
            raise StopError(
                "S2", f"X4: row {r} column {c} is an extra year-like {_describe(v)}"
            )
    labels = [
        c for c, v in cells.items() if isinstance(v, str) and norm(v) == LABEL_HEADER
    ]
    if label_column is not None:
        if labels and labels != [label_column]:
            raise StopError("S2", f"X5: repeated header row {r} moves {LABEL_HEADER!r}")
        return columns, shares[0], label_column
    if len(labels) != 1:
        raise StopError(
            "S2", f"X5: {LABEL_HEADER!r} appears {len(labels)} times in row {r}"
        )
    return columns, shares[0], labels[0]


def _block_rows(
    sheet: Sheet, label_column: int, start: int, stop: int, block: str
) -> dict[str, int]:
    labels = [
        (r, v)
        for (r, c), v in sorted(sheet.cells.items())
        if c == label_column
        and start < r < stop
        and not (isinstance(v, str) and not v.strip())
    ]
    expected: list[str] = []
    for _, label in ROWS:
        expected += [label, CHANGE_LABEL]
    if len(labels) < len(expected):
        raise StopError(
            "S2", f"X5: the {block} block has {len(labels)} labels, fewer than 16"
        )
    rows: dict[str, int] = {}
    for (r, value), label in zip(labels, expected, strict=False):
        if not _matches(value, label):
            raise StopError(
                "S2",
                f"X5: {block} block row {r} column {label_column} is "
                f"{_describe(value)}, expected {label!r}",
            )
        for key, row_label in ROWS:
            if label == row_label:
                rows[key] = r
    return rows


def locate(sheets: list[Sheet]) -> Layout:
    """X2-X5: sheets, titles, the year header row and the two blocks."""

    names = [s.name for s in sheets]
    if [norm(n) for n in names] != [norm(n) for n in SHEETS]:
        raise StopError("S2", f"X2: sheets are {names}, expected {list(SHEETS)}")
    table_a, table_b = sheets[1], sheets[2]

    def titled(sheet: Sheet, test) -> bool:
        return any(
            isinstance(v, str) and test(norm(v))
            for (r, _), v in sheet.cells.items()
            if r < 5
        )

    if not titled(
        table_b,
        lambda t: bool(TABLE_B_TITLE.search(t)) and "employer size band" in t,
    ):
        raise StopError("S2", "X3: Table B has no all-employees size-band title")
    if not titled(table_a, lambda t: "full-time" in t and "employer size band" in t):
        raise StopError("S2", "X3: Table A has no full-time size-band title")
    header_rows = sorted(
        {r for (r, _), v in table_b.cells.items() if r < 10 and _matches(v, LAST)}
    )
    if len(header_rows) != 1:
        raise StopError(
            "S2", f"X4: {len(header_rows)} rows among the first 10 hold '2015p'"
        )
    header_row = header_rows[0]
    columns, share_column, label_column = _header_columns(table_b, header_row)
    for r in sorted(
        {
            rr
            for (rr, _), v in table_b.cells.items()
            if rr > header_row and _matches(v, LAST)
        }
    ):
        again, again_share, _ = _header_columns(table_b, r, label_column)
        if again != columns or again_share != share_column:
            raise StopError("S2", f"X4: repeated header row {r} moves a column")
    found = {}
    for key, text in (("median", MEDIAN_HEADER), ("mean", MEAN_HEADER)):
        hits = [
            (r, c)
            for (r, c), v in table_b.cells.items()
            if isinstance(v, str) and text in norm(v)
        ]
        if len(hits) != 1:
            raise StopError("S2", f"X5: {len(hits)} cells contain {text!r} in Table B")
        found[key] = hits[0]
    (median_row, median_col), (mean_row, mean_col) = found["median"], found["mean"]
    if not (header_row < median_row < mean_row) or median_col != mean_col:
        raise StopError("S2", "X5: the median and mean headers are misplaced")
    end = max(r for r, _ in table_b.cells) + 1
    median_rows = _block_rows(table_b, label_column, median_row, mean_row, "median")
    mean_rows = _block_rows(table_b, label_column, mean_row, end, "mean")
    return Layout(
        header_row, columns, share_column, label_column, median_rows, mean_rows
    )


def _block_shares(
    sheet: Sheet, rows: dict[str, int], column: int, block: str
) -> tuple[dict[str, float] | None, float | None]:
    shares = {}
    for band in BANDS:
        value = sheet.cells.get((rows[band], column))
        if _is_number(value) and math.isfinite(value) and 0 <= value <= 100:
            shares[band] = value
    value = sheet.cells.get((rows["all"], column))
    if value is None or (isinstance(value, str) and not value.strip()):
        all_share = None
    elif _is_number(value) and math.isfinite(value):
        all_share = value
    else:
        raise StopError("S2", f"X6: {block} block All share cell is {_describe(value)}")
    return (shares if len(shares) == len(BANDS) else None), all_share


def extract_values(sheets: list[Sheet], layout: Layout) -> dict[str, Any]:
    """X6: the mean block, the median 2015p memo and the jobs shares."""

    sheet = sheets[2]
    means: dict[str, dict[str, float]] = {}
    markers: dict[str, dict[str, str]] = {}
    for key, _ in ROWS:
        means[key], markers[key] = {}, {}
        r = layout.mean_rows[key]
        for period in PERIODS:
            c = layout.columns[period]
            value = sheet.cells.get((r, c))
            where = f"mean block row {r} column {c} ({key}, {period})"
            if _is_number(value):
                if not (math.isfinite(value) and value > 0):
                    raise StopError("S2", f"X6: {where} is not a positive number")
                means[key][period] = value
            elif period in WINDOW:
                raise StopError("S2", f"X6: {where} is {_describe(value)} (window)")
            elif isinstance(value, str) and value.strip() and not _numeric_text(value):
                markers[key][period] = value.strip()
            else:
                raise StopError("S2", f"X6: {where} is {_describe(value)}")
    medians: dict[str, float] = {}
    median_markers: dict[str, str] = {}
    for key, _ in ROWS:
        r, c = layout.median_rows[key], layout.columns[LAST]
        value = sheet.cells.get((r, c))
        if _is_number(value) and math.isfinite(value) and value > 0:
            medians[key] = value
        elif isinstance(value, str) and value.strip() and not _numeric_text(value):
            median_markers[key] = value.strip()
    mean_shares, mean_all = _block_shares(
        sheet, layout.mean_rows, layout.share_column, "mean"
    )
    median_shares, median_all = _block_shares(
        sheet, layout.median_rows, layout.share_column, "median"
    )
    if mean_shares is None and median_shares is None:
        raise StopError("S2", "X6: no block has all seven jobs shares in [0, 100]")
    if mean_shares is not None and median_shares is not None:
        for band in BANDS:
            if abs(mean_shares[band] - median_shares[band]) > SHARE_AGREEMENT:
                raise StopError(
                    "S2", f"X6: the two blocks' jobs shares disagree for {band}"
                )
    if mean_shares is not None:
        shares, all_share, share_block = mean_shares, mean_all, "mean"
    else:
        shares, all_share, share_block = median_shares, median_all, "median"
    return {
        "means": means,
        "markers": markers,
        "medians": medians,
        "median_markers": median_markers,
        "shares": shares,
        "all_share": all_share,
        "share_block": share_block,
        "share_blocks": [
            b
            for b, s in (("median", median_shares), ("mean", mean_shares))
            if s is not None
        ],
    }


def consistency(
    means: dict[str, dict[str, float]],
    shares: dict[str, float],
    all_share: float | None,
) -> dict[str, Any]:
    """E1-E4 (the module ``firm_pay_by_size`` recomputes the same from the CSV)."""

    s = [shares[b] for b in BANDS]
    implied = math.fsum(si * means[b][LAST] for si, b in zip(s, BANDS, strict=True))
    implied /= math.fsum(s)
    m_all = means["all"][LAST]
    total = math.fsum(s)
    ratios = {b: [means[b][y] / means["all"][y] for y in WINDOW] for b in BANDS}
    rho = {b: math.fsum(r) / len(r) for b, r in ratios.items()}
    spread = {b: max(r) - min(r) for b, r in ratios.items()}
    return {
        "E1": {
            "implied_all_mean": implied,
            "published_all_mean": m_all,
            "gap_over_all": abs(implied - m_all) / m_all,
            "limit": E1_LIMIT,
            "holds": abs(implied - m_all) <= E1_LIMIT * m_all,
        },
        "E2": {
            "band_share_total": total,
            "all_share": all_share,
            "holds": E2_RANGE[0] <= total <= E2_RANGE[1]
            and (all_share is None or E2_ALL_RANGE[0] <= all_share <= E2_ALL_RANGE[1]),
        },
        "E3": {
            "rho": rho,
            "range": list(E3_RANGE),
            "holds": all(
                math.isfinite(v) and E3_RANGE[0] < v < E3_RANGE[1] for v in rho.values()
            ),
        },
        "E4": {
            "window_range": spread,
            "worst": max(spread.values()),
            "limit": E4_LIMIT,
            "holds": all(v <= E4_LIMIT for v in spread.values()),
        },
    }


def memos(values: dict[str, Any], rho: dict[str, float]) -> dict[str, Any]:
    """E5 (long path, "vintage-sensitive"), E6 (median memo), E7 (2015p memo)."""

    means = values["means"]
    e5 = {}
    for b in BANDS:
        path = {
            y: means[b][y] / means["all"][y]
            for y in PERIODS
            if y in means[b] and y in means["all"]
        }
        spread = max(path.values()) - min(path.values())
        e5[b] = {
            "path": path,
            "range": spread,
            "last_minus_first": (
                path[LAST] - path[PERIODS[0]] if PERIODS[0] in path else None
            ),
            "vintage_sensitive": spread > E5_LIMIT,
        }
    medians = values["medians"]
    e6 = {
        b: (medians[b] / medians["all"] if b in medians and "all" in medians else None)
        for b in BANDS
    }
    e7 = {}
    for b in BANDS:
        last = means[b][LAST] / means["all"][LAST]
        e7[b] = {"rho_2015p": last, "abs_rho_minus_2015p": abs(rho[b] - last)}
    return {"E5": e5, "E6": e6, "E7": e7}


POST_HOC = "T5-ph (post hoc, after S3)"


def extract(sheets: list[Sheet], post_hoc: bool = False) -> dict[str, Any]:
    """Layout, values, E1-E4 (stops) and E5-E7 (memos); raises ``StopError``.

    With ``post_hoc`` (T5-ph) E4 is a report: its failing bands are returned
    as ``window_unstable`` instead of stopping S3.
    """

    layout = locate(sheets)
    values = extract_values(sheets, layout)
    checks = consistency(values["means"], values["shares"], values["all_share"])
    for name in ("E1", "E2", "E3"):
        if not checks[name]["holds"]:
            raise StopError("S2", f"{name} fails")
    failing = [b for b, v in checks["E4"]["window_range"].items() if v > E4_LIMIT]
    if failing and not post_hoc:
        raise StopError("S3", f"E4 fails for bands {failing}")
    return {
        "variant": POST_HOC if post_hoc else None,
        "window_unstable": failing if post_hoc else [],
        "layout": layout,
        "values": values,
        "checks": checks,
        "memos": memos(values, checks["E3"]["rho"]),
        "notes": [
            {"row": r, "col": c, "text": v}
            for (r, c), v in sorted(sheets[0].cells.items())
            if isinstance(v, str) and v.strip()
        ],
    }


def fixture_rows(result: dict[str, Any]) -> list[tuple[str, str, str, str, str]]:
    values = result["values"]
    rows = []
    for key, _ in ROWS:
        for period in PERIODS:
            if period in values["means"][key]:
                rows.append(
                    (
                        "mean_weekly_gbp",
                        key,
                        period,
                        repr(values["means"][key][period]),
                        "",
                    )
                )
            else:
                rows.append(
                    ("mean_weekly_gbp", key, period, "", values["markers"][key][period])
                )
    for key, _ in ROWS:
        value = values["medians"].get(key)
        rows.append(
            (
                "median_weekly_gbp",
                key,
                LAST,
                "" if value is None else repr(value),
                values["median_markers"].get(key, ""),
            )
        )
    for key, _ in ROWS:
        value = values["all_share"] if key == "all" else values["shares"][key]
        rows.append(
            (
                "jobs_share_percent",
                key,
                "2015",
                "" if value is None else repr(value),
                "",
            )
        )
    return rows


def fixture_csv(rows: list[tuple[str, str, str, str, str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def provenance(
    result: dict[str, Any],
    payload: bytes,
    rows: int,
    access_date: str,
    command: str,
) -> dict[str, Any]:
    layout = result["layout"]
    variant = {}
    if result.get("variant"):
        variant = {
            "variant": result["variant"],
            "window_unstable": result["window_unstable"],
            "E4": "a report, not a stop (T5-ph, post hoc, after S3)",
        }
    return {
        "kind": "uk_firm_pay_by_size_fixture",
        "schema_version": 1,
        **variant,
        "accessed": access_date,
        "extraction_date": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "method": (
            "Read from the downloaded workbook by "
            "tools/extract_uk_firm_ashe_size_table.py --extract (standard library "
            "OLE2/BIFF8 reader, no xlrd) after the T5 pre-registration was "
            "timestamped; none from memory. Values are the cells as published "
            "(pounds a week; jobs share in percent)."
        ),
        "source": {
            "publisher": "Office for National Statistics",
            "reference": "user-requested data 004960",
            "title": (
                "Annual Survey of Hours and Earnings (ASHE) 2003 to 2015 - "
                "Estimates of weekly gross earnings by employer size band, UK"
            ),
            "released": "2015-11-27",
            "url": WORKBOOK_URL,
            "file": WORKBOOK_NAME,
            "bytes": WORKBOOK_BYTES,
            "sha256": WORKBOOK_SHA256,
            "sheets": list(SHEETS),
            "table": "Table B - All (all employees)",
            "block": "Mean gross weekly earnings (£)",
            "header_row": layout.header_row,
            "label_column": layout.label_column,
            "columns": layout.columns,
            "share_column": layout.share_column,
            "share_block": result["values"]["share_block"],
            "share_blocks_with_values": result["values"]["share_blocks"],
            "window": list(WINDOW),
        },
        "assumptions": {
            "status": "assumed (beyond the source)",
            "band_mapping": {
                "1, 2-4, 5-9, 10-19": "below_20",
                "20-49": "20_49",
                "50-99": "50_99",
                "100-199, 200-249": "100_249",
                "250-499": "250_499",
                "500-999": "500_999",
                "1000+": "1000_plus",
                "0": "factor 1",
            },
            "normalisation": (
                "within each pay-level group (SIC section), the non-public "
                "weighted paybill is held"
            ),
        },
        "checks": result["checks"],
        "memos": result["memos"],
        "notes_sheet": result["notes"],
        "tool": "tools/extract_uk_firm_ashe_size_table.py",
        "command": command,
        "files": {
            CSV_FILE: {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
                "rows": rows,
            }
        },
    }


def write_fixture(
    out: Path, result: dict[str, Any], access_date: str, command: str
) -> dict[str, Any]:
    csv_path = out / CSV_FILE
    json_path = out / f"{CSV_FILE}.provenance.json"
    for path in (csv_path, json_path):
        if path.exists():
            raise StopError("S2", f"{path} exists; the fixture is written once")
    rows = fixture_rows(result)
    payload = fixture_csv(rows)
    record = provenance(result, payload, len(rows), access_date, command)
    out.mkdir(parents=True, exist_ok=True)
    # Both files go to temporary names first and are renamed only after both
    # writes succeed; on any failure the temporaries are removed (N12).
    temps = [out / f".{csv_path.name}.tmp", out / f".{json_path.name}.tmp"]
    try:
        temps[0].write_bytes(payload)
        temps[1].write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
        temps[0].replace(csv_path)
        temps[1].replace(json_path)
    except BaseException:
        for path in temps:
            path.unlink(missing_ok=True)
        # Neither file existed before (checked above), so a lone CSV is ours.
        if csv_path.exists() and not json_path.exists():
            csv_path.unlink()
        raise
    return record


def summary(result: dict[str, Any]) -> str:
    checks, memo = result["checks"], result["memos"]
    unstable = set(result.get("window_unstable", []))
    lines = [f"{result['variant']}: E4 is a report"] if result.get("variant") else []
    lines += [
        f"E1 gap/all {checks['E1']['gap_over_all']:.4f} (limit {E1_LIMIT})",
        f"E2 band shares {checks['E2']['band_share_total']:.2f}; all {checks['E2']['all_share']}",
        f"E4 worst window range {checks['E4']['worst']:.4f} (limit {E4_LIMIT})",
    ]
    for b in BANDS:
        lines.append(
            f"{b:>10}: rho {checks['E3']['rho'][b]:.4f}  window range "
            f"{checks['E4']['window_range'][b]:.4f}  path range "
            f"{memo['E5'][b]['range']:.4f}"
            f"{' VINTAGE-SENSITIVE' if memo['E5'][b]['vintage_sensitive'] else ''}"
            f"  2015p {memo['E7'][b]['rho_2015p']:.4f}  median {memo['E6'][b]}"
            f"{'  WINDOW-UNSTABLE' if b in unstable else ''}"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--xls", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--headers", action="store_true")
    mode.add_argument("--extract", action="store_true")
    parser.add_argument("--access-date", default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--post-hoc-t5ph", action="store_true")
    try:
        args = parser.parse_args(argv)
    except SystemExit:
        print("STOP S2 (error): bad arguments", file=sys.stderr)
        return 2
    try:
        if args.extract and (args.access_date is None or args.out is None):
            raise StopError("S2", "--extract needs --access-date and --out")
        sheets = read_xls(check_workbook(args.xls))
        if args.headers:
            print(headers(sheets))
            return 0
        result = extract(sheets, post_hoc=args.post_hoc_t5ph)
        given = list(sys.argv[1:] if argv is None else argv)
        command = ".venv/bin/python -I tools/extract_uk_firm_ashe_size_table.py " + (
            shlex.join(
                f"<download>/{WORKBOOK_NAME}" if a == str(args.xls) else a
                for a in given
            )
        )
        write_fixture(args.out, result, args.access_date, command)
    except StopError as stop:
        print(f"STOP {stop.code} {stop}", file=sys.stderr)
        return 2
    except Exception as error:  # noqa: BLE001 - exits are 0 or 2 only
        print(f"STOP S2 (error): {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    print(summary(result))
    print(f"Wrote {args.out / CSV_FILE} and its provenance")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

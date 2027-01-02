"""Extract PAYE RTI payrolled employees and pay by SIC section (check only).

Writes ``packages/microcosm-build/tests/fixtures/uk/firm_rti_section_2024_25/
paye_rti_section.csv`` and its ``provenance.json`` from the ONS/HMRC PAYE
Real Time Information reference table, not seasonally adjusted
(``rtinsanov2026.xlsx``, edition 17 November 2026, the file tier 1 pinned):

- sheet "23. Employees (Industry)": payrolled employees by industry, the mean
  of the twelve months April 2024 to March 2025;
- sheet "26. Aggregate pay (Industry)": aggregate pay by industry, the sum of
  the same months (published, so ``pay_basis`` is ``published``);
- sheets "1. Payrolled employees (UK)" and "4. Aggregate pay (UK)": only to
  check each industry sheet's UK column (E4).

No other sheet is read. The column-to-section table is a literal, checked
against the workbook's header rows; nothing is matched in code. The
extraction checks E1-E4 of the step 6b pre-registration run on every
extraction and are written, with their residuals, into ``provenance.json``;
any failure stops the extraction and writes nothing. ``--check`` compares a
fresh extraction with the committed files byte for byte.

    uv run --no-sync python -I tools/extract_uk_firm_rti_section.py \
        --rti-xlsx <copy>/rtinsanov2026.xlsx [--check]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import openpyxl

FIXTURE = Path("packages/microcosm-build/tests/fixtures/uk/firm_rti_section_2024_25")
ANCHORS = Path(
    "packages/microcosm-build/tests/fixtures/uk/firm_paybill_anchor_2024/paybill_anchors.csv"
)
# Equal to ``tools/extract_uk_firm_paybill_anchor.py`` (a test checks both).
RTI_SHA256 = "8aafec63ce93a6a8b299c438faf4ce54a535d9ed331c2e2dc30106b8c163748c"
RTI_BYTES = 2248167
TAX_YEAR = [
    "April 2024", "May 2024", "June 2024", "July 2024", "August 2024", "September 2024",
    "October 2024", "November 2024", "December 2024", "January 2025", "February 2025", "March 2025",
]  # fmt: skip

EMPLOYEES_SHEET = "23. Employees (Industry)"
PAY_SHEET = "26. Aggregate pay (Industry)"
UK_EMPLOYEES_SHEET = "1. Payrolled employees (UK)"
UK_PAY_SHEET = "4. Aggregate pay (UK)"
INDUSTRY_FIRST_ROW = 125  # April 2024 on sheets 23 and 26
UK_FIRST_ROW = 124  # April 2024 on sheets 1 and 4

# (column, row 6 letter, row 7 label, fixture sic_section), from the structure
# addendum. T and U are published as one column and kept as one row.
INDUSTRY_COLUMNS = [
    ("B", "A", "Agriculture, forestry and fishing", "A"),
    ("C", "B", "Mining and quarrying", "B"),
    ("D", "C", "Manufacturing", "C"),
    ("E", "D", "Energy production and supply", "D"),
    ("F", "E", "Water supply, sewerage and waste", "E"),
    ("G", "F", "Construction", "F"),
    ("H", "G", "Wholesale and retail; repair of motor vehicles", "G"),
    ("I", "H", "Transportation and storage", "H"),
    ("J", "I", "Accommodation and food service activities", "I"),
    ("K", "J", "Information and communication", "J"),
    ("L", "K", "Finance and insurance", "K"),
    ("M", "L", "Real estate", "L"),
    ("N", "M", "Professional, scientific and technical", "M"),
    ("O", "N", "Administrative and support services", "N"),
    ("P", "O", "Public administration and defence; social security", "O"),
    ("Q", "P", "Education", "P"),
    ("R", "Q", "Health and social work", "Q"),
    ("S", "R", "Arts, entertainment and recreation", "R"),
    ("T", "S", "Other service activities", "S"),
    ("U", "T-U", "Households and Extraterritorial", "T-U"),
]
UK_COLUMN = "V"
FRAME_SECTIONS = [letter for _, letter, _, _ in INDUSTRY_COLUMNS[:19]]
COLUMNS = (
    "sic_section",
    "workbook_label",
    "payrolled_employees",
    "aggregate_pay_gbp",
    "pay_basis",
)
E3_TOLERANCE = 0.002
E4_TOLERANCE = 0.0001


class ExtractionStopError(ValueError):
    """An extraction condition failed: stop and report, write nothing."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _anchors(path: Path = ANCHORS) -> dict[str, float]:
    with path.open(newline="") as handle:
        return {row["anchor"]: float(row["value"]) for row in csv.DictReader(handle)}


def _cell(ws, ref: str):
    return ws[ref].value


def _check_header(ws, sheet: str) -> None:
    if _cell(ws, "A7") != "Date" or _cell(ws, f"{UK_COLUMN}7") != "UK":
        raise ExtractionStopError(
            f"{sheet}: header row 7 is not as the addendum records"
        )
    for column, letter, label, _ in INDUSTRY_COLUMNS:
        if _cell(ws, f"{column}6") != letter or _cell(ws, f"{column}7") != label:
            raise ExtractionStopError(
                f"{sheet}: column {column} is not {letter!r} / {label!r}"
            )


def _months(ws, sheet: str, first_row: int) -> list[int]:
    rows = []
    for offset, month in enumerate(TAX_YEAR):
        row = first_row + offset
        if str(_cell(ws, f"A{row}") or "").strip() != month:
            raise ExtractionStopError(f"{sheet}: row {row} is not {month!r}")
        rows.append(row)
    return rows


def _number(value) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _industry_sheet(wb, sheet: str) -> tuple[dict[str, list], list[float | None]]:
    ws = wb[sheet]
    _check_header(ws, sheet)
    rows = _months(ws, sheet, INDUSTRY_FIRST_ROW)
    values = {
        section: [_number(_cell(ws, f"{column}{row}")) for row in rows]
        for column, _, _, section in INDUSTRY_COLUMNS
    }
    uk = [_number(_cell(ws, f"{UK_COLUMN}{row}")) for row in rows]
    return values, uk


def _uk_sheet(wb, sheet: str) -> list[float | None]:
    ws = wb[sheet]
    rows = _months(ws, sheet, UK_FIRST_ROW)
    return [_number(_cell(ws, f"B{row}")) for row in rows]


def _relative(a: float, b: float) -> float:
    return a / b - 1.0


def extract(rti: Path, anchors_path: Path = ANCHORS) -> tuple[list[tuple], dict]:
    """Return the fixture rows and the extraction checks; raise on any stop."""
    if rti.stat().st_size != RTI_BYTES or _sha256(rti) != RTI_SHA256:
        raise ValueError(f"{rti.name} is not the pinned file ({RTI_SHA256})")
    wb = openpyxl.load_workbook(rti, read_only=False, data_only=True)
    employees, employees_uk = _industry_sheet(wb, EMPLOYEES_SHEET)
    pay, pay_uk = _industry_sheet(wb, PAY_SHEET)
    uk_employees = _uk_sheet(wb, UK_EMPLOYEES_SHEET)
    uk_pay = _uk_sheet(wb, UK_PAY_SHEET)

    failures = []
    # E1: A to S have twelve positive months on both industry sheets.
    e1_bad = [
        f"{name} {section} {TAX_YEAR[i]}"
        for name, table in (("employees", employees), ("pay", pay))
        for section in FRAME_SECTIONS
        for i, value in enumerate(table[section])
        if value is None or value <= 0
    ]
    blanks_t_u = [
        f"{name} {TAX_YEAR[i]}"
        for name, table in (("employees", employees), ("pay", pay))
        for i, value in enumerate(table["T-U"])
        if value is None
    ]
    if e1_bad:
        failures.append(f"E1: missing or non-positive months: {e1_bad}")

    rows = []
    for _, _, label, section in INDUSTRY_COLUMNS:
        mean_employees = sum(v or 0.0 for v in employees[section]) / len(TAX_YEAR)
        total_pay = sum(v or 0.0 for v in pay[section])
        rows.append((section, label, mean_employees, total_pay, "published"))

    # E2: one row per frame section.
    counts = {s: sum(1 for r in rows if r[0] == s) for s in FRAME_SECTIONS}
    e2_bad = {s: n for s, n in counts.items() if n != 1}
    if e2_bad:
        failures.append(f"E2: sections without exactly one row: {e2_bad}")

    # E3: the rows sum to the national anchors within 0.2%. Uses the values
    # as written to the CSV (two decimals), as the test does.
    anchors = _anchors(anchors_path)
    sum_employees = sum(round(r[2], 2) for r in rows)
    sum_pay = sum(round(r[3], 2) for r in rows)
    e3 = {
        "payrolled_employees": {
            "rows_sum": round(sum_employees, 2),
            "anchor": anchors["paye_rti_payrolled_employees"],
            "relative_residual": _relative(
                sum_employees, anchors["paye_rti_payrolled_employees"]
            ),
        },
        "aggregate_pay_gbp": {
            "rows_sum": round(sum_pay, 2),
            "anchor": anchors["paye_rti_aggregate_pay"],
            "relative_residual": _relative(sum_pay, anchors["paye_rti_aggregate_pay"]),
        },
        "tolerance": E3_TOLERANCE,
    }
    for key in ("payrolled_employees", "aggregate_pay_gbp"):
        if abs(e3[key]["relative_residual"]) > E3_TOLERANCE:
            failures.append(f"E3: {key} residual {e3[key]['relative_residual']:.6f}")

    # E4: each industry sheet's UK column equals the UK sheet, month by month.
    e4 = {"tolerance": E4_TOLERANCE}
    for name, column, reference in (
        ("employees", employees_uk, uk_employees),
        ("aggregate_pay", pay_uk, uk_pay),
    ):
        residuals = []
        for i, (a, b) in enumerate(zip(column, reference, strict=True)):
            if a is None or b is None or b == 0:
                failures.append(f"E4: {name} {TAX_YEAR[i]} has no UK figure")
                continue
            residuals.append(_relative(a, b))
        worst = max((abs(r) for r in residuals), default=None)
        e4[name] = {"max_abs_relative_residual": worst, "months": len(residuals)}
        if worst is not None and worst > E4_TOLERANCE:
            failures.append(f"E4: {name} worst monthly residual {worst:.8f}")

    checks = {
        "E1": {
            "passed": not e1_bad,
            "sections": FRAME_SECTIONS,
            "months": TAX_YEAR,
            "failures": e1_bad,
            "t_u_blank_months": blanks_t_u,
        },
        "E2": {"passed": not e2_bad, "rows": len(rows)},
        "E3": {**e3, "passed": not any("E3" in f for f in failures)},
        "E4": {**e4, "passed": not any("E4" in f for f in failures)},
    }
    print(json.dumps(checks, indent=2))
    if failures:
        raise ExtractionStopError("; ".join(failures))
    return rows, checks


def _csv(rows: list[tuple]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(COLUMNS)
    for section, label, employees, pay, basis in rows:
        writer.writerow((section, label, f"{employees:.2f}", f"{pay:.2f}", basis))
    return buffer.getvalue().encode()


def _provenance(payload: bytes, rows: list[tuple], checks: dict) -> bytes:
    record = {
        "kind": "uk_firm_rti_section_fixture",
        "schema_version": 1,
        "accessed": "2026-12-08",
        "use": "check only: never a target, never a guard, not a Chronicle source",
        "concept_notes": [
            "Industry is the sector of the recipient's PAYE scheme (workbook note 8), not the enterprise's SIC section.",
            "Payrolled employees are persons, not jobs (notes 3, 4): the mean of the twelve monthly figures, each an average of daily counts.",
            "Aggregate pay is gross PAYE pay, pensions excluded (notes 6, 12), summed over April 2024 to March 2025; published by industry, not formed.",
            "T and U are published as one column, kept as the row 'T-U'; the frame has no rows there.",
            "Calendar months April 2024 to March 2025, not seasonally adjusted; the tax year runs 6 April to 5 April and no adjustment is made.",
        ],
        "source": {
            "publisher": "Office for National Statistics with HM Revenue & Customs",
            "dataset": "Real Time Information statistics reference table, not seasonally adjusted",
            "landing_page": "https://www.ons.gov.uk/employmentandlabourmarket/peopleinwork/earningsandworkinghours/datasets/realtimeinformationstatisticsreferencetablenonseasonallyadjusted",
            "url": "https://www.ons.gov.uk/file?uri=/employmentandlabourmarket/peopleinwork/earningsandworkinghours/datasets/realtimeinformationstatisticsreferencetablenonseasonallyadjusted/current/rtinsanov2026.xlsx",
            "edition": "Earnings and employment from PAYE RTI, UK: November 2026 (17 November 2026)",
            "file": "rtinsanov2026.xlsx",
            "size_bytes": RTI_BYTES,
            "sha256": RTI_SHA256,
            "sheets_read": {
                EMPLOYEES_SHEET: f"B6:V7 headers, A{INDUSTRY_FIRST_ROW}:V{INDUSTRY_FIRST_ROW + 11}",
                PAY_SHEET: f"B6:V7 headers, A{INDUSTRY_FIRST_ROW}:V{INDUSTRY_FIRST_ROW + 11}",
                UK_EMPLOYEES_SHEET: f"A{UK_FIRST_ROW}:B{UK_FIRST_ROW + 11} (E4 only)",
                UK_PAY_SHEET: f"A{UK_FIRST_ROW}:B{UK_FIRST_ROW + 11} (E4 only)",
            },
            "label_mapping": {
                f"{column} {label}": section
                for column, _, label, section in INDUSTRY_COLUMNS
            },
        },
        "extraction_checks": checks,
        "tool": "tools/extract_uk_firm_rti_section.py",
        "files": {
            "paye_rti_section.csv": {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
                "rows": len(rows),
            }
        },
    }
    return (json.dumps(record, indent=2) + "\n").encode()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--rti-xlsx", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=FIXTURE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    rows, checks = extract(args.rti_xlsx)
    payload = _csv(rows)
    provenance = _provenance(payload, rows, checks)
    targets = {
        args.out_dir / "paye_rti_section.csv": payload,
        args.out_dir / "provenance.json": provenance,
    }
    if args.check:
        stale = [p.name for p, data in targets.items() if p.read_bytes() != data]
        if stale:
            print(f"differs from a fresh extraction: {stale}", file=sys.stderr)
            return 1
        print("ok: extraction matches the committed files")
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path, data in targets.items():
        path.write_bytes(data)
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

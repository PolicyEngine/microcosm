#!/usr/bin/env python3
"""Extract the ONS Supply and Use Tables' industry accounts for UK firm input ratios.

Reads the ONS Supply and Use Tables 1997-2024 workbook (consistent with UK
National Accounts 2026 Blue Book, ``supublicationtablesbb26.xlsx``), year
2024, and writes two CSVs plus provenance to
``tests/fixtures/uk/firm_sut_industry_2024/``:

``sut_industry_accounts.csv``
    One row per industry column of "Table 2 - Int Con 2024" (103 industries):
    total intermediate consumption at purchasers' prices, taxes less subsidies
    on production, compensation of employees, gross operating surplus and
    mixed income, and total output at basic prices, in pounds million. Each
    row carries its SIC section (the code's first letter) and whether it is
    the imputed rent of owner-occupiers (``L68A``).

``sut_trade_margins.csv``
    One row: distributors' trading margins summed over the products that
    bear a positive margin, and those products' total supply at purchasers'
    prices ("Table 1 - Supply 2024"). Their ratio is the average margin rate
    on goods sold through trade.

The script checks that the industry rows sum to the table's own total column
and that intermediate consumption, taxes on production, compensation and
operating surplus add up to output in each industry, within rounding.

openpyxl is imported only when a workbook is read, so engine-free CI, which
reads the committed CSVs, never needs it.

Usage::

    uv run --no-sync python tools/extract_uk_firm_sut_industry_tables.py \\
        --xlsx <download>/supublicationtablesbb26.xlsx

    # Exit 1 if re-extraction would change the committed CSVs' bytes.
    uv run --no-sync python tools/extract_uk_firm_sut_industry_tables.py \\
        --xlsx <download>/supublicationtablesbb26.xlsx --check
"""

from __future__ import annotations

import argparse
import csv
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
    / "firm_sut_industry_2024"
)
ACCOUNTS_NAME = "sut_industry_accounts.csv"
MARGINS_NAME = "sut_trade_margins.csv"
PROVENANCE_NAME = "provenance.json"

LANDING_PAGE = (
    "https://www.ons.gov.uk/economy/nationalaccounts/supplyandusetables/"
    "datasets/inputoutputsupplyandusetables"
)
XLSX_URL = (
    "https://www.ons.gov.uk/file?uri=/economy/nationalaccounts/"
    "supplyandusetables/datasets/inputoutputsupplyandusetables/current/"
    "supublicationtablesbb26.xlsx"
)
#: The workbook the committed CSVs were extracted from (the same download as
#: tests/fixtures/uk/firm_supply_use_2024).
XLSX_SHA256 = "716c9e023e95cad60d3ca6affb058540887f436ad21a2f3c0f8f01eec0bbeaa8"
ACCESS_DATE = "2026-12-07"

YEAR = 2024
INT_CON = f"Table 2 - Int Con {YEAR}"
SUPPLY = f"Table 1 - Supply {YEAR}"
IMPUTED_RENT_CODE = "L68A"

#: Table 2 row label (whitespace-normalised, lower case) -> CSV column.
ACCOUNT_ROWS = {
    "total intermediate consumption at purchasers' prices": "intermediate_consumption",
    "taxes less subsidies on production": "taxes_less_subsidies_on_production",
    "compensation of employees": "compensation_of_employees",
    "gross operating surplus and mixed income": "gross_operating_surplus_mixed_income",
    "total output at basic prices": "output_basic_prices",
}
ACCOUNT_COLUMNS = (
    "industry_code",
    "industry_label",
    "sic_section",
    "imputed_rent",
    *ACCOUNT_ROWS.values(),
)
MARGIN_COLUMNS = (
    "positive_margin_products",
    "distributors_margins",
    "total_supply_purchasers_prices",
)
SECTIONS = frozenset("ABCDEFGHIJKLMNOPQRST")


def _text(value: Any) -> str:
    return " ".join(str(value).split()) if value is not None else ""


def _number(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}: expected a number, got {value!r}")
    if float(value) != round(float(value)):
        raise ValueError(f"{where}: expected whole pounds million, got {value!r}")
    return int(round(float(value)))


def _read(xlsx: Path) -> dict[str, list[tuple[Any, ...]]]:
    import openpyxl

    workbook = openpyxl.load_workbook(xlsx, read_only=True, data_only=True)
    try:
        return {
            name: list(workbook[name].iter_rows(values_only=True))
            for name in (INT_CON, SUPPLY)
        }
    finally:
        workbook.close()


def extract_accounts(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Industry rows of Table 2's account block, with the totals checked."""

    codes = rows[3]
    labels = rows[4]
    total_column = next(
        j for j, label in enumerate(labels) if _text(label).lower().startswith("total")
    )
    industries = [
        (j, _text(codes[j]), _text(labels[j]))
        for j in range(2, total_column)
        if _text(codes[j])
    ]
    found: dict[str, tuple[Any, ...]] = {}
    for row in rows:
        label = _text(row[1] if len(row) > 1 else None).lower()
        label = label or _text(row[0]).lower()
        for key, column in ACCOUNT_ROWS.items():
            if label == key:
                found[column] = row
    missing = sorted(set(ACCOUNT_ROWS.values()) - set(found))
    if missing:
        raise ValueError(f"{INT_CON}: account rows not found: {missing}")

    out = []
    for j, code, label in industries:
        section = code[0]
        if section not in SECTIONS:
            raise ValueError(f"{INT_CON}: industry {code!r} has no SIC section")
        values = [
            _number(found[column][j], f"{INT_CON} {column} {code}")
            for column in ACCOUNT_ROWS.values()
        ]
        ic, tax, coe, gos, output = values
        if abs(ic + tax + coe + gos - output) > 3:
            raise ValueError(
                f"{INT_CON} {code}: inputs and value added sum to "
                f"{ic + tax + coe + gos}, output is {output}"
            )
        out.append(
            (code, label, section, str(code == IMPUTED_RENT_CODE).lower(), *values)
        )
    for position, column in enumerate(ACCOUNT_ROWS.values()):
        total = _number(found[column][total_column], f"{INT_CON} {column} total")
        summed = sum(row[4 + position] for row in out)
        if abs(summed - total) > len(out):
            raise ValueError(
                f"{INT_CON} {column}: industries sum to {summed}, total is {total}"
            )
    return out


def extract_margins(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Positive distributors' margins and those products' total supply."""

    header_index = next(
        i
        for i, row in enumerate(rows)
        if any("distributors" in _text(c).lower() for c in row)
    )
    header = [_text(c).lower() for c in rows[header_index]]
    margin_col = next(j for j, c in enumerate(header) if "distributors" in c)
    supply_col = next(
        j for j, c in enumerate(header) if "total supply" in c and "purchasers" in c
    )
    margins = supply = products = 0
    for row in rows[header_index + 1 :]:
        code = _text(row[0])
        if not code.startswith("CPA_"):
            continue
        margin = _number(row[margin_col], f"{SUPPLY} margins {code}")
        if margin > 0:
            products += 1
            margins += margin
            supply += _number(row[supply_col], f"{SUPPLY} total supply {code}")
    return [(products, margins, supply)]


def to_csv_bytes(header: Sequence[str], rows: list[tuple[Any, ...]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue().encode("utf-8")


def payloads(xlsx: Path) -> dict[str, bytes]:
    sheets = _read(xlsx)
    return {
        ACCOUNTS_NAME: to_csv_bytes(ACCOUNT_COLUMNS, extract_accounts(sheets[INT_CON])),
        MARGINS_NAME: to_csv_bytes(MARGIN_COLUMNS, extract_margins(sheets[SUPPLY])),
    }


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def provenance(files: dict[str, bytes], *, access_date: str) -> dict[str, Any]:
    return {
        "kind": "uk_firm_sut_industry_fixture",
        "schema_version": 1,
        "period": "calendar year 2024",
        "accessed": access_date,
        "method": (
            "Figures were read from the downloaded workbook on the access date by "
            "tools/extract_uk_firm_sut_industry_tables.py; none was filled from "
            "memory. Values are pounds million at current prices as published. "
            "Industry accounts are the account rows under Table 2's combined use "
            "matrix; trade margins are Table 1's distributors' trading margins."
        ),
        "identities_checked": [
            "intermediate consumption + taxes less subsidies on production + "
            "compensation of employees + gross operating surplus and mixed income "
            "= output at basic prices (each industry, within 3)",
            "industries sum to Table 2's total column (each account row)",
        ],
        "notes": [
            "Gross operating surplus includes mixed income, the self-employed's "
            "return; the table does not split them.",
            "L68A is the imputed rent of owner-occupiers, output with no firm "
            "behind it.",
            "Compensation of employees (D.1) includes employers' social "
            "contributions; wages and salaries alone are D.11.",
        ],
        "source": {
            "publisher": "Office for National Statistics",
            "dataset_title": "Input-output supply and use tables",
            "landing_page": LANDING_PAGE,
            "url": XLSX_URL,
            "edition": (
                "Supply and Use Tables, 1997 - 2024 (consistent with UK National "
                "Accounts 2026 Blue Book), released October 2026"
            ),
            "sha256": XLSX_SHA256,
            "sheets": [INT_CON, SUPPLY],
            "units": "pounds million, current prices",
            "licence": "Open Government Licence v3.0",
        },
        "tool": "tools/extract_uk_firm_sut_industry_tables.py",
        "files": {
            name: {"sha256": _sha256(data), "bytes": len(data)}
            for name, data in sorted(files.items())
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--xlsx", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--access-date", default=ACCESS_DATE)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if re-extraction would change the committed CSVs.",
    )
    args = parser.parse_args(argv)
    digest = _sha256(args.xlsx.read_bytes())
    if digest != XLSX_SHA256:
        print(
            f"{args.xlsx}: sha256 {digest} is not the pinned workbook", file=sys.stderr
        )
        return 1
    files = payloads(args.xlsx)
    if args.check:
        stale = [
            name
            for name, data in files.items()
            if not (args.out / name).is_file() or (args.out / name).read_bytes() != data
        ]
        if stale:
            print(f"stale fixture files: {stale}", file=sys.stderr)
            return 1
        print(f"{args.out} matches the workbook.")
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.out / name).write_bytes(data)
    record = provenance(files, access_date=args.access_date)
    (args.out / PROVENANCE_NAME).write_text(
        json.dumps(record, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {sorted(files)} and {PROVENANCE_NAME} to {args.out}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

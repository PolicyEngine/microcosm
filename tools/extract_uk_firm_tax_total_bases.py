"""Write the official figures the UK firm tax totals record compares with.

Writes ``packages/microcosm-build/tests/fixtures/uk/firm_tax_totals_2024_25/
tax_total_bases.csv`` and its ``provenance.json`` from fixtures the repo
already holds. No value is typed: each is read from the named fixture, and
GBP million figures are converted to pounds with exact decimal arithmetic.
Figures whose source belongs to a later step are written ``not_pinned``
with no value (tier 2 step T2 pre-registration, section 6):

- employer NIC less Class 1A (T8), the apprenticeship levy payer count (T7),
  and the NNDR3 small business, charitable and retail, hospitality and
  leisure relief lines (T13a).

One row per official figure: ``total``, ``role`` (``compare`` or ``memo``),
``basis``, ``value``, ``unit``, ``source_fixture``, ``source_locator``,
``source_sha256``, ``status`` (``pinned``, ``derived`` or ``not_pinned``),
``note``. ``--check`` compares a fresh extraction with the committed files
byte for byte.

    uv run --no-sync python -I tools/extract_uk_firm_tax_total_bases.py [--check]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from decimal import Decimal
from pathlib import Path

UK = Path("packages/microcosm-build/tests/fixtures/uk")
FIXTURE = UK / "firm_tax_totals_2024_25"
RECEIPTS = UK / "firm_tax_receipts_2024_25.csv"
VAT_BANDS = UK / "firm_2024_25" / "hmrc_vat_liability_by_turnover_band.csv"
EA = UK / "firm_employment_allowance_2024_25" / "hmrc_employment_allowance.csv"
CT_BANDS = UK / "firm_ct_2024" / "ct_liability_bands.csv"
NNDR3 = UK / "firm_empty_property_2024_25" / "mhclg_nndr3_2024_25.csv"
ANCHORS = UK / "firm_paybill_anchor_2024" / "paybill_anchors.csv"

COLUMNS = [
    "total",
    "role",
    "basis",
    "value",
    "unit",
    "source_fixture",
    "source_locator",
    "source_sha256",
    "status",
    "note",
]
# The six HMRC VAT bands from the registration threshold up.
VAT_TARGET_BANDS = [
    "£Threshold_to_£150k",
    "£150k_to_£300k",
    "£300k_to_£500k",
    "£500k_to_£1m",
    "£1m_to_£10m",
    "Greater_than_£10m",
]
# All eight, in order (the record's banding rule, pre-registration section 6).
VAT_ALL_BANDS = ["Negative_or_Zero", "£1_to_Threshold", *VAT_TARGET_BANDS]
MILLION = Decimal(1_000_000)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _one(rows: list[dict], key: str, value: str) -> dict:
    found = [r for r in rows if r[key] == value]
    if len(found) != 1:
        raise ValueError(f"expected one row with {key}={value!r}, found {len(found)}")
    return found[0]


def _gbp(text: str) -> str:
    return _plain(Decimal(text))


def _gbp_from_million(text: str) -> str:
    return _plain(Decimal(text) * MILLION)


def _plain(d: Decimal) -> str:
    return format(d.normalize(), "f")


def extract() -> list[dict]:
    receipts = _rows(RECEIPTS)
    vat = _one(_rows(VAT_BANDS), "Financial_Year", "2024-25")
    ea = _one(_rows(EA), "tax_year", "2024-25")
    ct = _one(_rows(CT_BANDS), "band", "POSITIVE")
    nndr3 = _rows(NNDR3)
    gross = _one(nndr3, "item", "gross_rates_payable")
    empty = _one(nndr3, "item", "empty_premises_relief")
    anchors = _rows(ANCHORS)
    for row in (gross, empty):
        if row["unit"] != "GBP million" or not row["year"].startswith("2024 to 2025"):
            raise ValueError(f"unexpected NNDR3 row {row}")

    def receipt(tax: str) -> dict:
        return _one(receipts, "tax", tax)

    out: list[dict] = []

    def add(total, role, basis, value, unit, source, locator, status, note=""):
        out.append(
            {
                "total": total,
                "role": role,
                "basis": basis,
                "value": value,
                "unit": unit,
                "source_fixture": str(source) if source else "",
                "source_locator": locator,
                "source_sha256": _sha(source) if source else "",
                "status": status,
                "note": note,
            }
        )

    # VAT
    add(
        "firm_vat",
        "compare",
        "hmrc_net_liability_all_bands",
        _gbp_from_million(vat["Total"]),
        "GBP",
        VAT_BANDS,
        "row Financial_Year=2024-25, column Total (GBP million)",
        "pinned",
    )
    six = sum(Decimal(vat[c]) for c in VAT_TARGET_BANDS)
    add(
        "firm_vat",
        "memo",
        "hmrc_net_liability_six_target_bands",
        _plain(six * MILLION),
        "GBP",
        VAT_BANDS,
        "row Financial_Year=2024-25, sum of columns "
        + " + ".join(VAT_TARGET_BANDS)
        + " (GBP million)",
        "derived",
        "the six bands from the registration threshold up",
    )
    add(
        "firm_vat",
        "memo",
        "cash",
        _gbp(receipt("firm_vat")["official_value_gbp"]),
        "GBP",
        RECEIPTS,
        "row tax=firm_vat, column official_value_gbp",
        "pinned",
    )
    # HMRC's eight turnover bands, for the record's VAT by band table only.
    for column in VAT_ALL_BANDS:
        add(
            "firm_vat",
            "memo",
            f"hmrc_net_liability_band:{column}",
            _gbp_from_million(vat[column]),
            "GBP",
            VAT_BANDS,
            f"row Financial_Year=2024-25, column {column} (GBP million)",
            "pinned",
            "one HMRC turnover band; read only by the VAT by turnover band table",
        )
    # Employer NIC
    add(
        "firm_employer_ni",
        "compare",
        "cash_nic1_employer_including_class_1a",
        _gbp(receipt("firm_employer_ni")["official_value_gbp"]),
        "GBP",
        RECEIPTS,
        "row tax=firm_employer_ni, column official_value_gbp",
        "pinned",
        "HMRC PAYE NIC1 (employer): Class 1 secondary plus Class 1A, excluding Class 1B",
    )
    add(
        "firm_employer_ni",
        "memo",
        "cash_less_class_1a",
        "",
        "GBP",
        None,
        "",
        "not_pinned",
        "Class 1A is pinned at step T8",
    )
    # Apprenticeship levy
    add(
        "apprenticeship_levy",
        "compare",
        "cash",
        _gbp(receipt("apprenticeship_levy")["official_value_gbp"]),
        "GBP",
        RECEIPTS,
        "row tax=apprenticeship_levy, column official_value_gbp",
        "pinned",
    )
    add(
        "apprenticeship_levy",
        "memo",
        "payer_count",
        "",
        "firms",
        None,
        "",
        "not_pinned",
        "the levy payer count is pinned at step T7",
    )
    # Employment allowance
    add(
        "employment_allowance",
        "compare",
        "hmrc_cost",
        _gbp(ea["cost_gbp"]),
        "GBP",
        EA,
        "row tax_year=2024-25, column cost_gbp",
        "pinned",
    )
    add(
        "employment_allowance_claimants",
        "compare",
        "hmrc_claimants",
        _gbp(ea["claimants"]),
        "firms",
        EA,
        "row tax_year=2024-25, column claimants",
        "pinned",
    )
    # Corporation tax
    add(
        "corporation_tax",
        "compare",
        "hmrc_liabilities_fy",
        _gbp_from_million(ct["liability_gbp_million"]),
        "GBP",
        CT_BANDS,
        "row band=POSITIVE, column liability_gbp_million",
        "pinned",
        "the fourteen band rows sum to 87,944 against POSITIVE's 87,945 (rounding in the source)",
    )
    add(
        "corporation_tax",
        "memo",
        "cash",
        _gbp(receipt("corporation_tax")["official_value_gbp"]),
        "GBP",
        RECEIPTS,
        "row tax=corporation_tax, column official_value_gbp",
        "pinned",
    )
    # Bank surcharge
    add(
        "bank_surcharge",
        "compare",
        "cash",
        _gbp(receipt("bank_surcharge")["official_value_gbp"]),
        "GBP",
        RECEIPTS,
        "row tax=bank_surcharge, column official_value_gbp",
        "pinned",
    )
    # Business rates, England
    net = Decimal(receipt("firm_business_rates")["official_value_gbp"])
    add(
        "firm_business_rates",
        "compare",
        "nndr_net_collectable_england",
        _plain(net),
        "GBP",
        RECEIPTS,
        "row tax=firm_business_rates, column official_value_gbp",
        "pinned",
    )
    gross_gbp = Decimal(gross["value"]) * MILLION
    add(
        "firm_business_rates",
        "memo",
        "nndr3_gross_rates_payable",
        _plain(gross_gbp),
        "GBP",
        NNDR3,
        "row item=gross_rates_payable, column value (GBP million)",
        "pinned",
    )
    add(
        "firm_business_rates",
        "memo",
        "nndr3_empty_premises_relief",
        _gbp_from_million(empty["value"]),
        "GBP",
        NNDR3,
        "row item=empty_premises_relief, column value (GBP million)",
        "pinned",
        "no model counterpart: the doubles refuse unoccupied property",
    )
    add(
        "firm_business_rates",
        "memo",
        "nndr3_total_reliefs",
        _plain(gross_gbp - net),
        "GBP",
        NNDR3,
        "gross_rates_payable (NNDR3) less nndr_net_collectable_england (receipts fixture)",
        "derived",
    )
    for basis, label in (
        ("nndr3_small_business_rate_relief", "small business rate relief"),
        ("nndr3_charitable_rate_relief", "charitable rate relief"),
        (
            "nndr3_retail_hospitality_leisure_relief",
            "retail, hospitality and leisure relief",
        ),
    ):
        add(
            "firm_business_rates",
            "memo",
            basis,
            "",
            "GBP",
            None,
            "",
            "not_pinned",
            f"the NNDR3 {label} line is pinned at step T13a",
        )
    # Pay base
    pay = _one(anchors, "anchor", "paye_rti_aggregate_pay")
    heads = _one(anchors, "anchor", "paye_rti_payrolled_employees")
    add(
        "firm_paybill",
        "compare",
        "paye_rti_aggregate_pay",
        _gbp(pay["value"]),
        "GBP",
        ANCHORS,
        "row anchor=paye_rti_aggregate_pay, column value",
        "pinned",
    )
    add(
        "firm_employees",
        "compare",
        "paye_rti_payrolled_employees",
        _gbp(heads["value"]),
        "persons",
        ANCHORS,
        "row anchor=paye_rti_payrolled_employees, column value",
        "pinned",
    )
    return out


def _csv(rows: list[dict]) -> bytes:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode()


def _provenance(rows: list[dict], payload: bytes) -> bytes:
    sources = sorted({r["source_fixture"] for r in rows if r["source_fixture"]})
    doc = {
        "kind": "uk_firm_tax_total_bases",
        "schema_version": 1,
        "period": "2024-25",
        "method": (
            "Every value is copied from a fixture the repository already holds, named in its "
            "row with that file's sha256; GBP million figures are multiplied by 1,000,000 with "
            "exact decimal arithmetic. No new source and no typed value. not_pinned rows carry "
            "no value; their sources belong to later steps (T7, T8, T13a)."
        ),
        "tool": "tools/extract_uk_firm_tax_total_bases.py",
        "sources": {s: _sha(Path(s)) for s in sources},
        "tax_total_bases.csv": {
            "sha256": hashlib.sha256(payload).hexdigest(),
            "rows": len(rows),
        },
    }
    return (json.dumps(doc, indent=2) + "\n").encode()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", type=Path, default=FIXTURE)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    rows = extract()
    payload = _csv(rows)
    provenance = _provenance(rows, payload)
    files = {"tax_total_bases.csv": payload, "provenance.json": provenance}
    if args.check:
        bad = [n for n, b in files.items() if (args.out_dir / n).read_bytes() != b]
        if bad:
            print(f"differs from a fresh extraction: {bad}", file=sys.stderr)
            return 1
        print("ok: extraction matches the committed files")
        return 0
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (args.out_dir / name).write_bytes(data)
    print(f"wrote {args.out_dir}: {len(rows)} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

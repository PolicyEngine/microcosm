"""Build and check the 2023 IRS state net income scale list."""

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path

from microcosm.calibrate.geography_constants import US_STATE_POSTAL_TO_NUMERIC_FIPS

CSV_SHA256 = "d1f7c8901fcefb2c46f5dd14f22715b7c8513794ce7b9ea6a6a947f1c548668f"
XLS_SHA256 = "b6c1f87fbb5533417e195f6938538e5de09b6a0825a6a54346bf9363a18d96af"
# Table 1.4, row 9, in thousands of dollars.
LOSSES = {"BO9": 53_570_273, "BS9": 168_884_100, "BW9": 89_543_715, "AI9": 153_441_387}
# Measure, Historic Table 2 column number, US return count, loss cells.
KINDS = {
    "rental": ("rental_royalty_income_amount", "25870", 9_177_090, ("BO9",)),
    "partnership_scorp": (
        "partnership_scorp_income_amount",
        "26270",
        9_590_010,
        ("BS9", "BW9"),
    ),
    "business": ("schedule_c_income_amount", "00900", 30_691_060, ("AI9",)),
}
STATES = sorted(US_STATE_POSTAL_TO_NUMERIC_FIPS)
NATIONAL_RETURNS = {kind: entry[2] for kind, entry in KINDS.items()}


def _row(state, kind, net, returns):
    measure, _, national, cells = KINDS[kind]
    name = f"irs_soi.ty2023.historic_table_2.state_broad.{state.lower()}.all.{measure}"
    if not math.isfinite(net) or not net or not math.isfinite(returns) or returns <= 0:
        raise SystemExit(f"{name} needs a finite nonzero net and positive returns.")
    losses = 1000 * sum(LOSSES[cell] for cell in cells) * returns / national
    ratio = (net + 2 * losses) / abs(net)
    if not math.isfinite(ratio) or ratio < 1 - 1e-12:
        raise SystemExit(f"{name} has a nonfinite scale or one below the target size.")
    return {
        "name": name,
        "kind": kind,
        "state": state,
        "net": net,
        "returns": returns,
        "losses": losses,
        "ratio": ratio,
    }


def _number(text):
    value = float(text.replace(",", ""))
    if not math.isfinite(value):
        raise SystemExit(f"Nonfinite Historic Table 2 figure {text!r}")
    return int(value) if value.is_integer() else value


def build(source: Path, output: Path, *, expected_sha256=CSV_SHA256):
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        raise SystemExit(f"Unexpected Historic Table 2 sha256 for {source}: {digest}")
    reader = csv.DictReader(io.StringIO(raw.decode("latin-1")))
    reader.fieldnames = [field.strip().upper() for field in reader.fieldnames]
    state_column = reader.fieldnames[0]
    totals = {}
    for record in reader:
        state = record[state_column].strip().upper()
        if (state == "US" or state in STATES) and _number(record["AGI_STUB"]) == 0:
            if state in totals:
                raise SystemExit(f"Duplicate total for {state}")
            totals[state] = record
    if missing := {"US", *STATES} - totals.keys():
        raise SystemExit(f"Missing total for {min(missing)}")
    rows = []
    for kind, (_, code, national, _) in KINDS.items():
        if _number(totals["US"]["N" + code]) != national:
            raise SystemExit(f"Unexpected US return count for {kind}")
        for state in STATES:
            total = totals[state]
            net = _number(total["A" + code]) * 1000
            rows.append(_row(state, kind, net, _number(total["N" + code])))
    document = {
        "tax_year": 2023,
        "historic_table_2_sha256": digest,
        "table_1_4_sha256": XLS_SHA256,
        "national_losses_thousands": LOSSES,
        "national_returns": NATIONAL_RETURNS,
        "formula": (
            "Allocate national losses by the state's share of returns. Multiply "
            "the absolute target by the sum of net and twice those losses, then "
            "divide by the absolute net. Use 2023 dollars and return counts."
        ),
        "rows": rows,
    }
    content = json.dumps(document, indent=2, allow_nan=False) + "\n"
    output.write_bytes(content.encode())


def read_rows(path: Path, selection: str):
    """Check the whole file even when only rental rows will be used."""
    try:
        raw = path.read_bytes()
        data = json.loads(raw)
        if (
            data["tax_year"] != 2023
            or data["historic_table_2_sha256"] != CSV_SHA256
            or data["table_1_4_sha256"] != XLS_SHA256
            or data["national_losses_thousands"] != LOSSES
            or data["national_returns"] != NATIONAL_RETURNS
        ):
            raise SystemExit(f"{path} has the wrong tax year, checksum or US figures.")
        rows = data["rows"]
        if len(rows) != 153:
            raise SystemExit(f"{path} must contain 153 rows.")
        by_name = {}
        for row in rows:
            name = row["name"]
            if name in by_name:
                raise SystemExit(f"Duplicate name in {path}: {name}")
            state, kind = row["state"], row["kind"]
            if state not in STATES:
                raise SystemExit(f"Unknown state for {name}")
            if row != _row(state, kind, row["net"], row["returns"]):
                raise SystemExit(f"Inconsistent net income figures or name for {name}")
            by_name[name] = row
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as error:
        raise SystemExit(f"Invalid net income list {path}: {error}") from error
    selected = {
        name: row
        for name, row in by_name.items()
        if selection == "net_income" or row["kind"] == selection
    }
    return selected, hashlib.sha256(raw).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)

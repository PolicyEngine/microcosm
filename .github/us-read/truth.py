"""Independent ACS controls for hidden homes, from SHEET sections 2, 5 and 6.

Only aggregates derived from this frame belong in the report. The uppercase
columns retain the inputs needed to run the separate donor calculation.
"""

import csv
import re
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


_FIELDS = """SERIALNO TYPEHUGQ NP TEN BLD WGTP VALP MRGX MRGP MRGT MRGI
    SMX SMP FS HHLDRAGEP HINCP ADJINC TAXAMT INSP CONP ADJHSG""".split()
_VALUE = (100000, 200000, 300000, 400000, 600000, 800000, 1200000)
_MOBILE = (20000, 50000, 100000, 150000, *_VALUE[1:])
_INCOME = (50000, 120000)
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_UNIT = 1_000_000


def _whole(row, field, blank=None):
    text = row[field].strip(" \t")
    if not text and blank is not None:
        return blank
    if not text.removeprefix("-").isdecimal():
        raise ValueError(f"ACS requires a whole number in {field}")
    return int(text)


def _code(row, field):
    text = row[field].strip(" \t")
    return int(text) if text.isdecimal() else 0


def _dollars(millionths):
    whole, rest = divmod(millionths, _UNIT)
    return whole + int(rest > 500000 or (rest == 500000 and whole % 2))


def _inputs(row):
    """Parse only the payments and flags for loans the owner has."""
    ten = _code(row, "TEN")
    first = ten == 1 and _code(row, "MRGX") in (1, 2)
    second = ten == 1 and _code(row, "SMX") in (1, 2, 4)
    return dict(
        TEN=ten,
        TAXAMT=_whole(row, "TAXAMT", 0),
        INSP=_whole(row, "INSP", 0),
        CONP=_whole(row, "CONP", 0),
        ADJHSG=_whole(row, "ADJHSG", 0),
        MRGX=_code(row, "MRGX") if first else 0,
        MRGP=_whole(row, "MRGP") if first else 0,
        MRGT=_code(row, "MRGT") if first else 0,
        MRGI=_code(row, "MRGI") if first else 0,
        SMX=_code(row, "SMX") if second else 0,
        SMP=_whole(row, "SMP") if second else 0,
    )


def _costs(home):
    """Keep all intermediate amounts in millionths of a dollar, using Python ints."""
    factor = home["ADJHSG"]
    tax = home["TAXAMT"]
    insurance = home["INSP"] * factor
    first = 12 * home["MRGP"] * factor
    if home["MRGT"] == 1:
        first -= tax * _UNIT
    if home["MRGI"] == 1:
        first -= insurance
    payments = max(0, first) + 12 * home["SMP"] * factor
    return dict(
        property_tax=tax,
        payments=_dollars(payments),
        insurance=_dollars(insurance),
        fees=_dollars(12 * home["CONP"] * factor),
    )


def annual_costs(frame):
    """Calculate the four yearly costs for a frame of eligible ACS records."""
    def as_text(x):
        if pd.isna(x):
            return ""
        # A column of integers with blanks may have been loaded as floats.
        if isinstance(x, float) and x.is_integer():
            return str(int(x))
        return str(x)

    rows = ({key: as_text(x) for key, x in row.items()} for row in frame.to_dict("records"))
    return pd.DataFrame([_costs(_inputs(row)) for row in rows], index=frame.index)


def _owner(row, counts):
    if _code(row, "TYPEHUGQ") != 1 or _code(row, "TEN") not in (1, 2):
        return None
    # Exclude blanks and out-of-scope homes here. Delay errors on malformed
    # size and state until we know the row otherwise qualifies as a donor.
    people, state = row["NP"].strip(" \t"), row["STATE"].strip(" \t")
    if not people or not state:
        return None
    if people.removeprefix("-").isdecimal() and int(people) <= 0:
        return None
    if state.isdecimal() and int(state) > 56:
        return None
    first = _code(row, "MRGX") in (1, 2)
    second = _code(row, "SMX") in (1, 2, 4)
    loan = _code(row, "TEN") == 1
    if not loan and (first or second):
        raise ValueError("ACS outright owner with a loan")
    if first:
        counts["first"] += 1
        if (
            _whole(row, "MRGP", 0) < 1
            or _code(row, "MRGT") not in (1, 2)
            or _code(row, "MRGI") not in (1, 2)
        ):
            counts["bad"] += 1
            return None
    if (second and not row["SMP"].strip(" \t")) or (loan and not (first or second)):
        return None
    building = _code(row, "BLD")
    weight, value = _whole(row, "WGTP", 0), _whole(row, "VALP", 0)
    if building == 10 or weight < 1 or value < 1:
        return None
    serial = row["SERIALNO"]
    if not serial.strip(" \t") or _CONTROL.search(serial):
        raise ValueError("Invalid ACS SERIALNO")
    income = _dollars(_whole(row, "HINCP") * _whole(row, "ADJINC"))
    source = _inputs(row)
    return dict(
        SERIALNO=serial, BLD=building, w=weight, state=_whole(row, "STATE"),
        loan=int(loan), mobile=int(building == 1), snap=int(_code(row, "FS") == 1),
        old=int(_whole(row, "HHLDRAGEP") >= 65), size=min(5, _whole(row, "NP")),
        value=value, income=income,
        fine=bisect_left(_MOBILE if building == 1 else _VALUE, value),
        inc=bisect_left(_INCOME, income), **source, **_costs(source),
    )


def read_acs(folder):
    """Keep projected rows in batches and check loan faults across all parts."""
    chunks, batch, counts = [], [], Counter()
    for path in sorted(Path(folder).rglob("*")):
        name = path.name.lower()
        if not path.is_file() or not name.startswith("psam_hus") or not name.endswith(".csv"):
            continue
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            positions = {name: header.index(name) for name in _FIELDS}
            positions["STATE"] = header.index("STATE" if "STATE" in header else "ST")
            for fields in reader:
                if not fields:
                    continue
                home = _owner({key: fields[i] for key, i in positions.items()}, counts)
                if home is not None:
                    batch.append(home)
                if len(batch) == 25000:
                    chunks.append(pd.DataFrame.from_records(batch))
                    batch.clear()
    if counts["bad"] * 1000 > counts["first"]:
        raise ValueError(f"ACS first loan faults {counts['bad']} of {counts['first']}")
    if batch:
        chunks.append(pd.DataFrame.from_records(batch))
    if not chunks:
        raise ValueError("No eligible ACS homes")
    homes = pd.concat(chunks, ignore_index=True)
    del chunks
    if homes["SERIALNO"].duplicated().any():
        raise ValueError("Duplicate ACS SERIALNO")
    homes.sort_values("SERIALNO", ignore_index=True, inplace=True)
    homes["seq"] = np.arange(len(homes))
    homes["year"] = 2024
    return homes

"""One ACS donor per owned CPS home, by SHEET.md.

Usage: program.py ACS_FOLDER CPS_FOLDER OUT.csv
"""
import csv
import hashlib
import re
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import accumulate
from math import gcd
from operator import attrgetter
from pathlib import Path

YEARS, BASE = (2024, 2025, 2026), 2025
SCALE, MILLION = 1 << 64, 1_000_000
FEW, ENOUGH = {0: 10, 1: 5}, 50
FINE = {0: (100_000, 200_000, 300_000, 400_000, 600_000, 800_000, 1_200_000),
        1: (20_000, 50_000, 100_000, 150_000, 200_000, 300_000, 400_000, 600_000, 800_000, 1_200_000)}
COARSE = {0: (200_000, 500_000), 1: (50_000, 150_000, 300_000)}
STEPS = {
    0: ["snap state fine inc old size", "snap state fine inc old", "snap state fine inc",
        "snap state coarse inc", "snap state coarse", "snap state", "state", ""],
    1: ["snap state fine inc old size", "snap state fine inc old", "snap state fine inc",
        "snap state fine", "state fine inc", "state fine", "state coarse", "fine", "state", ""],
}
CPS_RULES = "not_house not_owned kept same_key weight value loan reference".split()
ACS_RULES = (
    "type people tenure state owned boat weight value first_payment first_flags second_payment "
    "loan_missing left_out kept same_serial no_serial outright_with_loan first_loans first_loan_faults"
).split()
INTEGER = re.compile(r"[+-]?[0-9]+")
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


class Stop(Exception):
    """A rule failed after counting a section."""


def even(n, d):
    """n / d to the nearest whole number, halves to the even one. d is above 0."""
    q, r = divmod(n, d)
    return q + (2 * r > d or (2 * r == d and q % 2 == 1))


def number(purpose, year, seq, repeat=0):
    key = f"housing|{purpose}|CPS|{year}|{seq}|{repeat}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


@dataclass(slots=True)
class Home:
    state: int
    loan: int
    mobile: int
    snap: int
    old: int
    size: int
    value: int
    income: int
    weight: int
    fine: int = field(init=False, default=0)
    coarse: int = field(init=False, default=0)
    inc: int = field(init=False, default=0)

    def bands(self, value, income):
        self.fine = bisect_left(FINE[self.mobile], value)
        self.coarse = bisect_left(COARSE[self.mobile], value)
        self.inc = bisect_left((50_000, 120_000), income)


@dataclass(slots=True)
class Donor(Home):
    serialno: str
    amounts: tuple


@dataclass(slots=True)
class CPS(Home):
    year: int
    h_seq: int
    cell: str = ""
    totals: tuple = ()
    value_p: int = 0
    income_p: int = 0
    matched_value: int = 0
    matched_income: int = 0
    step: int = 0
    donors: int = 0
    donor: Donor | None = None


class Row:
    def __init__(self, data, errors):
        self.data, self.errors = data, errors

    def text(self, name):
        return self.data.get(name, "").strip(" \t")

    def code(self, name):
        text = self.text(name)
        return int(text) if INTEGER.fullmatch(text) else None

    def integer(self, name, blank=None):
        if blank is not None and not self.text(name):
            return blank
        n = self.code(name)
        if n is None:
            self.errors[name] += 1
            return 0  # Finish counting bad cells in this file before stopping.
        return n


def rows(path):
    errors = Counter()
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, restval="")
        reader.fieldnames = [name.upper() for name in reader.fieldnames or ()]
        for data in reader:
            yield Row(data, errors)
    if errors:
        detail = ", ".join(f"{k}={v}" for k, v in sorted(errors.items()))
        raise SystemExit(f"stop: {path.name} expected whole numbers in {detail}")


def duplicates(keys):
    return sum(n for n in Counter(keys).values() if n > 1)


def cps_homes(folder, counts):
    homes, yearly = [], []
    for year in YEARS:
        n = Counter()
        yearly.append(n)
        owned = []
        for r in rows(folder / f"hhpub{year % 100}.csv"):
            house, owner = r.code("H_HHTYPE") == 1, r.code("H_TENURE") == 1
            n["not_house"] += not house
            n["not_owned"] += not owner
            if not (house and owner):
                continue
            weight, value = r.integer("HSUP_WGT", 0), r.integer("HPROP_VAL", 0)
            mortgage = r.code("HPRES_MORT")
            n["weight"] += weight <= 0
            n["value"] += value < 1
            n["loan"] += mortgage not in (1, 2)
            owned.append(CPS(
                r.integer("GESTFIPS"), int(mortgage == 1), int(r.code("H_LIVQRT") in (5, 6)),
                int(r.code("HFOODSP") == 1), 0, min(5, r.integer("H_NUMPER")),
                value, r.integer("HTOTVAL"), weight, year, r.integer("H_SEQ"),
            ))
        n["kept"] = len(owned)
        n["same_key"] = duplicates(h.h_seq for h in owned)
        refs = {h.h_seq: [] for h in owned}
        for r in rows(folder / f"pppub{year % 100}.csv"):
            seq = r.code("PH_SEQ")
            if seq in refs and r.code("PERRP") in (40, 41):
                refs[seq].append(r.integer("A_AGE"))
        for h in owned:
            ages = refs[h.h_seq]
            if len(ages) == 1:
                h.old = int(ages[0] >= 65)
            else:
                n["reference"] += 1
        homes.extend(owned)
    for rule in CPS_RULES:
        nums = [n[rule] for n in yearly]
        counts.append((f"cps_{rule}", *nums, sum(nums)))
    for rule in CPS_RULES[3:]:
        total = sum(n[rule] for n in yearly)
        if total:
            raise Stop(f"cps_{rule}={total}")
    return sorted(homes, key=attrgetter("year", "h_seq"))


def amounts(r, first_payment, tax_included, insurance_included, second_payment):
    tax, k = r.integer("TAXAMT", 0), r.integer("ADJHSG", 0)
    insurance = r.integer("INSP", 0) * k
    fees = 12 * r.integer("CONP", 0) * k
    pay = 12 * first_payment * k
    if tax_included:
        pay -= tax * MILLION
    if insurance_included:
        pay -= insurance
    pay = max(0, pay) + 12 * second_payment * k
    return tax, even(pay, MILLION), even(insurance, MILLION), even(fees, MILLION)


def acs_homes(folder, counts):
    donors, n = [], Counter()
    for path in sorted(folder.glob("psam_hus*.csv")):
        for r in rows(path):
            state_col = "STATE" if "STATE" in r.data else "ST"
            kind, ten = r.code("TYPEHUGQ"), r.code("TEN")
            size, state = r.code("NP"), r.code(state_col)
            n["type"] += kind != 1
            n["people"] += size is None or size <= 0
            n["tenure"] += ten not in (1, 2)
            n["state"] += state is None or state > 56
            if kind != 1 or ten not in (1, 2):
                continue
            # Blanks fail ownership. Defer malformed nonblank size/state
            # until we know whether another rule excludes this row.
            if not r.text("NP") or not r.text(state_col):
                continue
            if (size is not None and size <= 0) or (state is not None and state > 56):
                continue
            owned = size is not None and state is not None
            first, second = r.code("MRGX") in (1, 2), r.code("SMX") in (1, 2, 4)
            bld = r.code("BLD")
            weight, value = r.integer("WGTP", 0), r.integer("VALP", 0)
            payment = r.integer("MRGP", 0) if first else 0
            tax = r.code("MRGT") if first else None
            ins = r.code("MRGI") if first else None
            bad_pay = first and payment < 1
            bad_flags = first and (tax not in (1, 2) or ins not in (1, 2))
            faults = dict(boat=bld == 10, weight=weight <= 0, value=value < 1,
                          first_payment=bad_pay, first_flags=bad_flags,
                          second_payment=second and not r.text("SMP"),
                          loan_missing=ten == 1 and not (first or second))
            excluded = any(faults.values())
            if owned:
                n["owned"] += 1
                n["outright_with_loan"] += ten == 2 and (first or second)
                n["first_loans"] += first
                n["first_loan_faults"] += bad_pay or bad_flags
                n.update(faults)
                n["left_out"] += excluded
            if excluded:
                continue
            if not owned:
                r.integer("NP")
                r.integer(state_col)
                continue
            serial = r.data.get("SERIALNO", "")
            n["no_serial"] += not serial.strip(" \t") or bool(CONTROL.search(serial))
            income = even(r.integer("HINCP") * r.integer("ADJINC"), MILLION)
            costs = amounts(r, payment, tax == 1, ins == 1, r.integer("SMP") if second else 0)
            donors.append(Donor(
                state, int(ten == 1), int(bld == 1), int(r.code("FS") == 1),
                int(r.integer("HHLDRAGEP") >= 65), min(5, size), value, income, weight, serial, costs,
            ))
    n["kept"] = len(donors)
    n["same_serial"] = duplicates(d.serialno for d in donors)
    counts.extend((f"acs_{rule}", "", "", "", n[rule]) for rule in ACS_RULES)
    for rule in ("same_serial", "no_serial", "outright_with_loan"):
        if n[rule]:
            raise Stop(f"acs_{rule}={n[rule]}")
    if 1000 * n["first_loan_faults"] > n["first_loans"]:
        raise Stop(f'acs_first_loan_faults={n["first_loan_faults"]} of {n["first_loans"]}')
    # UTF-8 preserves Unicode code point order.
    donors.sort(key=attrgetter("serialno"))
    return donors


def groups(items, key):
    result = defaultdict(list)
    for item in items:
        result[key(item)].append(item)
    return result


def convert(homes):
    """Keep products and sums as Python integers, including the weight totals."""
    by_year = groups(homes, attrgetter("year"))
    weights = {y: sum(h.weight for h in by_year[y]) for y in YEARS}
    factors = {y: [] for y in YEARS}
    for year in YEARS:
        if not by_year[year]:
            raise Stop(f"{year} has no owned home")
    for col in ("value", "income"):
        sums = {y: sum(h.weight * getattr(h, col) for h in by_year[y]) for y in YEARS}
        for year, total in sums.items():
            if total <= 0:
                raise Stop(f"{year} weighted {col} sum <= 0")
        for year in YEARS:
            n, d = sums[BASE] * weights[year], weights[BASE] * sums[year]
            g = gcd(n, d)
            n, d = n // g, d // g
            factors[year].extend((n, d))
            if year != BASE:
                for h in by_year[year]:
                    setattr(h, col, even(getattr(h, col) * n, d))
    return [(y, *factors[y]) for y in YEARS]


def cumulative(donors):
    return list(accumulate(d.weight for d in donors))


def rank(homes, donors, col, cell, repeat=0):
    """Rank all homes in this cell. Country ranks only fill gaps."""
    def order(h):
        tie = number(f"{col}-order", h.year, h.h_seq, repeat)
        return getattr(h, col), tie, h.year, h.h_seq

    ordered = sorted(donors, key=attrgetter(col))
    cum = cumulative(ordered)
    weight = sum(h.weight for h in homes)
    totals = len(homes), len(donors), weight, cum[-1]
    at = 0
    for h in sorted(homes, key=order):
        at += h.weight
        if cell == "country" and h.cell == "state":
            continue
        h.cell, h.totals = cell, totals
        p = at * SCALE - h.weight * number(f"{col}-place", h.year, h.h_seq, repeat)
        # First cumulative donor weight at least P * V / (W * 2^64).
        need = -(-p * cum[-1] // (weight * SCALE))
        donor = ordered[bisect_left(cum, need)]
        setattr(h, f"{col}_p", p)
        setattr(h, f"matched_{col}", getattr(donor, col))


def match(homes, donors, repeat=0):
    pair, state = attrgetter("loan", "mobile"), attrgetter("state")
    pools = groups(donors, pair)
    for key, country in groups(homes, pair).items():
        pool = pools[key]
        local = groups(pool, state)
        fallback = False
        for st, part in groups(country, state).items():
            if key == (0, 1) or min(len(part), len(local[st])) < ENOUGH:
                fallback = True
                continue
            for col in ("value", "income"):
                rank(part, local[st], col, "state", repeat)
        if fallback:
            if min(len(country), len(pool)) < ENOUGH:
                raise Stop(f"country cell {key} needs 50 homes and 50 donors")
            for col in ("value", "income"):
                rank(country, pool, col, "country", repeat)


def draw(homes, donors, repeat=0):
    """Keep serial order, constructing only the groups still needed at each step."""
    for h in homes:
        h.bands(h.matched_value, h.matched_income)
    for d in donors:
        d.bands(d.value, d.income)
    for kind, steps in STEPS.items():
        left = [h for h in homes if h.mobile == kind]
        pool = [d for d in donors if d.mobile == kind]
        for step, cols in enumerate(steps, 1):
            if not left:
                break
            key = attrgetter("loan", *cols.split())
            waiting = groups(left, key)
            available = {k: [] for k in waiting}
            for d in pool:
                group = available.get(key(d))
                if group is not None:
                    group.append(d)
            left = []
            need = 1 if step == len(steps) else FEW[kind]
            for k, batch in waiting.items():
                group = available[k]
                if len(group) < need:
                    left.extend(batch)
                    continue
                cum = cumulative(group)
                for h in batch:
                    t = number("donor", h.year, h.h_seq, repeat) * cum[-1] // SCALE
                    h.step, h.donors = step, len(group)
                    h.donor = group[bisect_right(cum, t)]
        if left:
            raise Stop("no donor in the last step")


def write(path, header, records):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(records)


def main(acs, cps, out):
    out = Path(out)
    folder, counts = out.parent, []
    try:
        homes = cps_homes(Path(cps), counts)
        donors = acs_homes(Path(acs), counts)
        factors = convert(homes)
        match(homes, donors)
        draw(homes, donors)
    except Stop as e:
        write(folder / "counts.csv", "rule 2024 2025 2026 together", counts)
        raise SystemExit(f"stop: {e}") from None

    for year, vn, vd, inn, ind in factors:
        if year != BASE:
            print(f"{year} value {vn}/{vd}")
            print(f"{year} income {inn}/{ind}")
    write(folder / "counts.csv", "rule 2024 2025 2026 together", counts)
    write(folder / "factors.csv", "year value_numerator value_denominator income_numerator income_denominator", factors)
    write(folder / "places.csv", "year h_seq value_p income_p cell_homes cell_donors cell_weight cell_donor_weight",
          ((h.year, h.h_seq, h.value_p, h.income_p, *h.totals) for h in homes))
    fields = "serialno state loan mobile snap old size value income weight"
    write(folder / "donors.csv", fields, map(attrgetter(*fields.split()), donors))
    write(out, "year h_seq value income cell matched_value matched_income step donors serialno property_tax payments insurance fees",
          ((h.year, h.h_seq, h.value, h.income, h.cell, h.matched_value, h.matched_income,
            h.step, h.donors, h.donor.serialno, *h.donor.amounts) for h in homes))


if __name__ == "__main__":
    main(*sys.argv[1:])

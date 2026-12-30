"""Match ACS donors to CPS owned homes, following SHEET.md."""

import argparse
import csv
import hashlib
import re
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from operator import attrgetter, itemgetter
from pathlib import Path

YEARS = (2024, 2025, 2026)
MILLION = 1_000_000
HOUSEHOLD = (
    "H_SEQ H_HHTYPE H_TENURE HSUP_WGT HPROP_VAL HPRES_MORT H_LIVQRT "
    "GESTFIPS HFOODSP H_NUMPER HTOTVAL"
).split()
PERSON = "PH_SEQ PERRP A_AGE".split()
ACS = (
    "SERIALNO TYPEHUGQ NP TEN STATE BLD WGTP VALP MRGX MRGP MRGT MRGI SMX SMP "
    "FS HHLDRAGEP HINCP ADJINC ADJHSG TAXAMT INSP CONP"
).split()


class Stop(ValueError):
    """An input or sample that cannot be matched."""


CPS_RULES = """
cps_not_house cps_not_owned cps_kept cps_same_key cps_weight cps_value
cps_loan cps_reference
""".split()
ACS_RULES = """
acs_type acs_people acs_tenure acs_state acs_owned acs_boat acs_weight acs_value
acs_first_payment acs_first_flags acs_second_payment acs_loan_missing acs_left_out
acs_kept acs_same_serial acs_no_serial acs_outright_with_loan acs_first_loans
acs_first_loan_faults
""".split()

INTEGER = re.compile(r"[+-]?[0-9]+")
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def whole(text):
    text = text.strip(" \t")
    return int(text) if INTEGER.fullmatch(text) else None


class Table:
    """Read CSV cells verbatim. Validate only the fields needed for each row."""

    def __init__(self, path, columns):
        self.path = path
        self.columns = columns
        self.errors = Counter()

    def __iter__(self):
        with self.path.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source)
            header = next(reader, [])
            self.names = {name.strip().upper(): name for name in header}
            if "STATE" not in self.names and "ST" in self.names:
                self.names["STATE"] = self.names["ST"]
            missing = [c for c in self.columns if c not in self.names]
            if missing:
                raise ValueError(f"{self.path} is missing {', '.join(missing)}")
            project = itemgetter(*(header.index(self.names[c]) for c in self.columns))
            for row in reader:
                if row:
                    if len(row) < len(header):
                        row.extend([""] * (len(header) - len(row)))
                    yield dict(zip(self.columns, project(row)))

    def integer(self, row, column, required=False):
        text = row[column]
        value = whole(text)
        if value is None and (required or text.strip(" \t")):
            self.errors[column] += 1
            return 0  # Keep scanning to report all the bad cells in this file.
        return value

    def check(self):
        if self.errors:
            details = ", ".join(f"{self.names[c]}={n}" for c, n in sorted(self.errors.items()))
            raise ValueError(f"{self.path}: expected whole numbers, invalid cells {details}")


def round_even(n, d):
    """Nearest integer to n/d, including negative amounts and exact halves."""
    if d < 0:
        n, d = -n, -d
    q, r = divmod(n, d)
    if 2 * r > d or (2 * r == d and q % 2):
        q += 1
    return q


@dataclass(slots=True)
class Record:
    weight: int
    loan: bool
    mobile: bool
    state: int
    snap: bool
    senior: bool
    size: int
    value: int
    income: int
    fine: int = field(init=False)
    coarse: int = field(init=False)
    band: int = field(init=False)

    def set_bands(self, value, income):
        self.fine = bisect_left(FINE[self.mobile], value)
        self.coarse = bisect_left(COARSE[self.mobile], value)
        self.band = bisect_left(INCOME, income)


@dataclass(slots=True)
class Donor(Record):
    serialno: str
    # In output order: tax, payments, insurance, fees.
    amounts: tuple[int, int, int, int]


@dataclass(slots=True)
class Home(Record):
    year: int
    seq: int
    cell: str = "country"
    matched_value: int = 0
    matched_income: int = 0
    value_p: int = 0
    income_p: int = 0
    cell_stats: tuple = ()
    step: int = 0
    donors: int = 0
    donor: Donor | None = None


def duplicates(keys):
    return sum(n for n in Counter(keys).values() if n > 1)


def read_cps(folder, counts):
    homes = []
    yearly = []
    for year in YEARS:
        c = Counter()
        yearly.append(c)
        owned = []
        households = Table(folder / f"hhpub{year % 100}.csv", HOUSEHOLD)
        num = households.integer
        for row in households:
            wrong_type = num(row, "H_HHTYPE") != 1
            wrong_tenure = num(row, "H_TENURE") != 1
            c["cps_not_house"] += wrong_type
            c["cps_not_owned"] += wrong_tenure
            if wrong_type or wrong_tenure:
                continue

            weight = num(row, "HSUP_WGT") or 0
            value = num(row, "HPROP_VAL") or 0
            mortgage = num(row, "HPRES_MORT")
            c["cps_weight"] += weight <= 0
            c["cps_value"] += value < 1
            c["cps_loan"] += mortgage not in (1, 2)
            owned.append(Home(
                weight, mortgage == 1, num(row, "H_LIVQRT") in (5, 6),
                num(row, "GESTFIPS", True), num(row, "HFOODSP") == 1, False,
                min(num(row, "H_NUMPER", True), 5), value, num(row, "HTOTVAL", True),
                year, num(row, "H_SEQ", True),
            ))
        households.check()
        c["cps_kept"] = len(owned)
        c["cps_same_key"] = duplicates(h.seq for h in owned)

        # Resolve ownership and uniqueness before inspecting any reference age.
        keys = {h.seq for h in owned}
        people = Table(folder / f"pppub{year % 100}.csv", PERSON)
        refs = {}
        for row in people:
            seq = whole(row["PH_SEQ"])
            if seq in keys and people.integer(row, "PERRP") in (40, 41):
                refs[seq] = row if seq not in refs else None
        senior = {seq: people.integer(row, "A_AGE", True) >= 65
                  for seq, row in refs.items() if row is not None}
        people.check()
        for h in owned:
            c["cps_reference"] += h.seq not in senior
            h.senior = senior.get(h.seq, False)
        homes.extend(owned)

    faults = []
    for rule in CPS_RULES:
        values = [c[rule] for c in yearly]
        total = sum(values)
        counts.append((rule, *values, total))
        if rule in ("cps_same_key", "cps_weight", "cps_value", "cps_loan", "cps_reference") and total:
            faults.append(f"{rule}={total}")
    if faults:
        raise Stop(", ".join(faults))
    return homes


def convert(homes):
    """Section 3. Calculate both factors from answers before changing any."""
    by_year = defaultdict(list)
    for home in homes:
        by_year[home.year].append(home)
    weights = {y: sum(h.weight for h in by_year[y]) for y in YEARS}
    sums = {
        field: {y: sum(h.weight * getattr(h, field) for h in by_year[y]) for y in YEARS}
        for field in ("value", "income")
    }
    for year in YEARS:
        if not by_year[year]:
            raise Stop(f"no owned CPS homes in {year}")
        for field, totals in sums.items():
            if totals[year] <= 0:
                raise Stop(f"{year} weighted {field} sum={totals[year]} must be positive")

    rows = []
    for year in YEARS:
        factors = {}
        for field, totals in sums.items():
            factor = Fraction(totals[2025] * weights[year], weights[2025] * totals[year])
            factors[field] = factor
            for h in by_year[year]:
                n = getattr(h, field) * factor.numerator
                setattr(h, field, round_even(n, factor.denominator))
        print(f"Factors {year}", *(
            f"{name}={f.numerator}/{f.denominator}" for name, f in factors.items()
        ))
        v, i = factors["value"], factors["income"]
        rows.append((year, v.numerator, v.denominator, i.numerator, i.denominator))
    return rows


def annual_amounts(adj, tax, insp, conp, first, mrgp, mrgt, mrgi, second, smp):
    # Accumulate the two loans in millionths of a dollar. Only the remainder
    # from the first loan is floored at zero.
    insurance = insp * adj
    payment = 0
    if first:
        payment = 12 * mrgp * adj
        if mrgt == 1:
            payment -= tax * MILLION
        if mrgi == 1:
            payment -= insurance
        payment = max(0, payment)
    if second:
        payment += 12 * smp * adj
    return (
        tax, round_even(payment, MILLION), round_even(insurance, MILLION),
        round_even(12 * conp * adj, MILLION),
    )


def read_acs(folder, counts):
    files = sorted(folder.glob("psam_hus*.csv"))
    if not files:
        raise ValueError(f"no psam_hus*.csv in {folder}")
    c = Counter()
    donors = []
    for path in files:
        table = Table(path, ACS)
        num = table.integer
        for row in table:
            size, state = whole(row["NP"]), whole(row["STATE"])
            tenure = num(row, "TEN")
            wrong_type = num(row, "TYPEHUGQ") != 1
            bad_tenure = tenure not in (1, 2)
            c["acs_type"] += wrong_type
            c["acs_people"] += size is None or size <= 0
            c["acs_tenure"] += bad_tenure
            c["acs_state"] += state is None or state > 56
            if wrong_type or bad_tenure:
                continue
            # Blank ownership fields fail outright. For malformed, nonblank
            # NP/STATE, first see if another rule independently excludes the row.
            if not row["NP"].strip(" \t") or not row["STATE"].strip(" \t"):
                continue
            if (size is not None and size <= 0) or (state is not None and state > 56):
                continue

            building = num(row, "BLD")
            weight = num(row, "WGTP") or 0
            value = num(row, "VALP") or 0
            first = num(row, "MRGX") in (1, 2)
            second = num(row, "SMX") in (1, 2, 4)
            mrgp = num(row, "MRGP") if first else None
            mrgt = num(row, "MRGT") if first else None
            mrgi = num(row, "MRGI") if first else None
            smp = num(row, "SMP") if second else None
            payment = first and (mrgp is None or mrgp < 1)
            flags = first and (mrgt not in (1, 2) or mrgi not in (1, 2))
            exclusions = {
                "acs_boat": building == 10,
                "acs_weight": weight <= 0,
                "acs_value": value < 1,
                "acs_first_payment": payment,
                "acs_first_flags": flags,
                "acs_second_payment": second and smp is None,
                "acs_loan_missing": tenure == 1 and not (first or second),
            }
            excluded = any(exclusions.values())
            if size is None or state is None:
                if not excluded:
                    num(row, "NP", True)
                    num(row, "STATE", True)
                continue

            c["acs_owned"] += 1
            c.update(exclusions)
            c["acs_outright_with_loan"] += tenure == 2 and (first or second)
            c["acs_first_loans"] += first
            c["acs_first_loan_faults"] += payment or flags
            if excluded:
                c["acs_left_out"] += 1
                continue

            serial = row["SERIALNO"]
            c["acs_no_serial"] += not serial.strip(" \t") or bool(CONTROL.search(serial))
            donors.append(Donor(
                weight, tenure == 1, building == 1, state, num(row, "FS") == 1,
                num(row, "HHLDRAGEP", True) >= 65, min(size, 5), value,
                round_even(num(row, "HINCP", True) * num(row, "ADJINC", True), MILLION),
                serial, annual_amounts(
                    num(row, "ADJHSG") or 0, num(row, "TAXAMT") or 0,
                    num(row, "INSP") or 0, num(row, "CONP") or 0,
                    first, mrgp, mrgt, mrgi, second, smp,
                ),
            ))
        table.check()

    c["acs_kept"] = len(donors)
    c["acs_same_serial"] = duplicates(d.serialno for d in donors)
    counts.extend((rule, "", "", "", c[rule]) for rule in ACS_RULES)
    faults = [f"{rule}={c[rule]}" for rule in
              ("acs_same_serial", "acs_no_serial", "acs_outright_with_loan") if c[rule]]
    if c["acs_first_loan_faults"] * 1000 > c["acs_first_loans"]:
        faults.append(f"acs_first_loan_faults={c['acs_first_loan_faults']} of {c['acs_first_loans']}")
    if faults:
        raise Stop(", ".join(faults))
    return donors


def number(purpose, year, seq, repeat=0):
    key = f"housing|{purpose}|CPS|{year}|{seq}|{repeat}"
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")


def rank_amount(homes, donors, field):
    """Section 4. Scan two ordered lists once, comparing integer cross products."""
    amount = attrgetter(field)
    order = field + "-order"
    place = field + "-place"
    ordered = sorted(homes, key=lambda h: (
        amount(h), number(order, h.year, h.seq), h.year, h.seq,
    ))
    supply = iter(sorted(donors, key=amount))
    scale = sum(h.weight for h in homes) << 64
    total = sum(d.weight for d in donors)
    stats = (len(homes), len(donors), scale >> 64, total)
    cumulative = 0
    donor = next(supply)
    boundary = donor.weight * scale
    for home in ordered:
        cumulative += home.weight
        position = (cumulative << 64) - home.weight * number(place, home.year, home.seq)
        setattr(home, field + "_p", position)
        home.cell_stats = stats
        target = position * total
        # Equality belongs to this donor. The next home is strictly further on.
        while boundary < target:
            donor = next(supply)
            boundary += donor.weight * scale
        setattr(home, "matched_" + field, amount(donor))


def by_state(records):
    groups = defaultdict(list)
    for rec in records:
        groups[rec.state].append(rec)
    return groups


def rank_cells(homes, donors):
    """One loan/mobile combination. National ranks include well-filled states."""
    demand = by_state(homes)
    supply = by_state(donors)
    use_state = {
        state for state, local in demand.items()
        if len(local) >= 50 and len(supply[state]) >= 50
        and (local[0].loan or not local[0].mobile)
    }
    if len(use_state) < len(demand):
        if len(homes) < 50 or len(donors) < 50:
            sample = homes[0]
            raise Stop(
                f"country loan={int(sample.loan)} mobile={int(sample.mobile)} "
                f"has {len(homes)} CPS homes and {len(donors)} donors, needs 50 each"
            )
        for field in ("value", "income"):
            rank_amount(homes, donors, field)

    # Replace the national results in states that have both local samples.
    for state in use_state:
        for h in demand[state]:
            h.cell = "state"
        for field in ("value", "income"):
            rank_amount(demand[state], supply[state], field)


FINE = {
    False: (100_000, 200_000, 300_000, 400_000, 600_000, 800_000, 1_200_000),
    True: (20_000, 50_000, 100_000, 150_000, 200_000, 300_000, 400_000,
           600_000, 800_000, 1_200_000),
}
COARSE = {False: (200_000, 500_000), True: (50_000, 150_000, 300_000)}
INCOME = (50_000, 120_000)
COMMON = (
    "snap state fine band senior size",
    "snap state fine band senior",
    "snap state fine band",
)
STEPS = {
    False: COMMON + ("snap state coarse band", "snap state coarse", "snap state",
                     "state", ""),
    True: COMMON + ("snap state fine", "state fine band", "state fine",
                    "state coarse", "fine", "state", ""),
}


class Group:
    """Donors in serial order with inclusive cumulative weights."""

    __slots__ = ("members", "ends")

    def __init__(self):
        self.members = []
        self.ends = []

    def append(self, donor):
        self.members.append(donor)
        self.ends.append((self.ends[-1] if self.ends else 0) + donor.weight)

    def draw(self, h):
        threshold = (h * self.ends[-1]) >> 64
        return self.members[bisect_right(self.ends, threshold)]


def assign(homes, donors):
    mobile = homes[0].mobile
    for h in homes:
        h.set_bands(h.matched_value, h.matched_income)
    ordered = sorted(donors, key=lambda d: d.serialno.encode("utf-8"))
    for d in ordered:
        d.set_bands(d.value, d.income)

    pending = homes
    for step, fields in enumerate(STEPS[mobile], 1):
        minimum = (5 if mobile else 10) if fields else 1
        key = attrgetter(*fields.split()) if fields else lambda rec: ()
        # Only index groups still needed at this step. Each filtered list
        # inherits the serial order, even at non-nested steps for mobiles.
        groups = {key(h): None for h in pending}
        for k in groups:
            groups[k] = Group()
        for d in ordered:
            group = groups.get(key(d))
            if group is not None:
                group.append(d)

        remaining = []
        for h in pending:
            group = groups[key(h)]
            if len(group.members) < minimum:
                remaining.append(h)
                continue
            h.step = step
            h.donors = len(group.members)
            h.donor = group.draw(number("donor", h.year, h.seq))
        if not remaining:
            return
        pending = remaining
    raise Stop(f"no donor in last group for {len(pending)} CPS homes")


def match(homes, donors):
    demand = defaultdict(list)
    supply = defaultdict(list)
    for h in homes:
        demand[h.loan, h.mobile].append(h)
    for d in donors:
        supply[d.loan, d.mobile].append(d)
    for key in sorted(demand):
        rank_cells(demand[key], supply[key])
        assign(demand[key], supply[key])


HEADER = (
    "year,h_seq,value,income,cell,matched_value,matched_income,step,donors,"
    "serialno,property_tax,payments,insurance,fees"
)


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(header.split(","))
        writer.writerows(rows)


def run(acs_folder, cps_folder, output):
    folder = output.parent
    counts = []
    try:
        homes = read_cps(cps_folder, counts)
        donors = read_acs(acs_folder, counts)
        factors = convert(homes)
        match(homes, donors)
    except Stop:
        # Malformed cells raise ValueError directly, before any file is written.
        write_csv(folder / "counts.csv", "rule,2024,2025,2026,together", counts)
        raise

    write_csv(folder / "counts.csv", "rule,2024,2025,2026,together", counts)
    homes.sort(key=attrgetter("year", "seq"))
    donors.sort(key=lambda d: d.serialno.encode("utf-8"))
    write_csv(folder / "donors.csv",
              "serialno,state,loan,mobile,snap,old,size,value,income,weight",
              ((d.serialno, d.state, int(d.loan), int(d.mobile), int(d.snap),
                int(d.senior), d.size, d.value, d.income, d.weight) for d in donors))
    write_csv(folder / "places.csv",
              "year,h_seq,value_p,income_p,cell_homes,cell_donors,cell_weight,cell_donor_weight",
              ((h.year, h.seq, h.value_p, h.income_p, *h.cell_stats) for h in homes))
    write_csv(folder / "factors.csv",
              "year,value_numerator,value_denominator,income_numerator,income_denominator",
              factors)
    write_csv(output, HEADER, (
        (h.year, h.seq, h.value, h.income, h.cell, h.matched_value, h.matched_income,
         h.step, h.donors, h.donor.serialno, *h.donor.amounts) for h in homes
    ))
    with output.open("rb") as result:
        print("SHA-256", hashlib.file_digest(result, "sha256").hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("acs_folder", type=Path, metavar="ACS_FOLDER")
    parser.add_argument("cps_folder", type=Path, metavar="CPS_FOLDER")
    parser.add_argument("output", type=Path, metavar="OUT.csv")
    args = parser.parse_args()
    try:
        run(args.acs_folder, args.cps_folder, args.output)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"STOPPED {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

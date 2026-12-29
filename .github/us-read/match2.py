"""Match ACS donors to CPS owned homes, following MATCH-EXACT.md."""

import argparse
import csv
import hashlib
import sys
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from fractions import Fraction
from operator import attrgetter, itemgetter
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    pd = None


YEARS = (2024, 2025, 2026)
MILLION = 1_000_000
CHUNK_ROWS = 50_000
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


def rows(path, columns):
    """Project into a fixed column order. Keep text, including blanks and zeros."""
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader, [])
        names = {name.strip().upper(): name for name in header}
        if "STATE" not in names and "ST" in names:
            names["STATE"] = names["ST"]
        missing = [name for name in columns if name not in names]
        if missing:
            raise Stop(f"{path} is missing {', '.join(missing)}")
        selected = [names[name] for name in columns]
        if pd is None:
            project = itemgetter(*(header.index(name) for name in selected))
            for row in reader:
                if row:
                    yield project(row)
            return

    with pd.read_csv(
        path, encoding="utf-8-sig", usecols=selected, chunksize=CHUNK_ROWS,
        dtype=str, na_filter=False,
    ) as chunks:
        for chunk in chunks:
            yield from chunk[selected].itertuples(index=False, name=None)


def optional(text):
    return int(text) if text.strip() else None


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
    step: int = 0
    donors: int = 0
    donor: Donor | None = None


def print_counts(label, counts):
    print(label, *(f"{key}={value}" for key, value in counts.items()))


def read_cps(folder):
    homes = []
    totals = Counter()
    for year in YEARS:
        counts = Counter(dict.fromkeys((
            "rows", "H_HHTYPE_not_1", "H_TENURE_not_1", "not_owned", "owned",
            "bad_weight", "bad_value", "bad_mortgage", "bad_reference_count",
            "stopped_homes",
        ), 0))
        references = {}
        for seq, perrp, age in rows(folder / f"pppub{year % 100}.csv", PERSON):
            if optional(perrp) in (40, 41):
                key = int(seq)
                # None distinguishes multiple references from one aged under 65.
                references[key] = None if key in references else int(age) >= 65

        seen = set()
        for row in rows(folder / f"hhpub{year % 100}.csv", HOUSEHOLD):
            seq, kind, tenure, wgt, val, mort, living, state, food, size, inc = row
            counts["rows"] += 1
            wrong_type = optional(kind) != 1
            wrong_tenure = optional(tenure) != 1
            counts["H_HHTYPE_not_1"] += wrong_type
            counts["H_TENURE_not_1"] += wrong_tenure
            if wrong_type or wrong_tenure:
                counts["not_owned"] += 1
                continue

            counts["owned"] += 1
            seq = int(seq)
            if seq in seen:
                raise Stop(f"duplicate owned CPS key {year}, {seq}")
            seen.add(seq)
            weight, value, mortgage = optional(wgt), optional(val), optional(mort)
            senior = references.get(seq)
            bad_weight = weight is None or weight <= 0
            bad_value = value is None or value < 1
            bad_mortgage = mortgage not in (1, 2)
            counts["bad_weight"] += bad_weight
            counts["bad_value"] += bad_value
            counts["bad_mortgage"] += bad_mortgage
            counts["bad_reference_count"] += senior is None
            if bad_weight or bad_value or bad_mortgage or senior is None:
                counts["stopped_homes"] += 1
                continue

            homes.append(Home(
                weight, mortgage == 1, optional(living) in (5, 6), int(state),
                optional(food) == 1, senior, min(int(size), 5), value, int(inc),
                year, seq,
            ))
        print_counts(f"CPS {year}", counts)
        totals.update(counts)
    print_counts("CPS pooled", totals)
    if totals["stopped_homes"]:
        raise Stop(f"{totals['stopped_homes']} owned CPS homes failed checks")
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
        if not weights[year]:
            raise Stop(f"no owned CPS homes in {year}")
        factors = {}
        for field, totals in sums.items():
            if year == 2025:
                factor = Fraction(1)
            elif not totals[year]:
                raise Stop(f"undefined {year} {field} factor (zero weighted sum)")
            else:
                factor = Fraction(
                    totals[2025] * weights[year], weights[2025] * totals[year]
                )
            factors[field] = factor
            for h in by_year[year]:
                n = getattr(h, field) * factor.numerator
                setattr(h, field, round_even(n, factor.denominator))
        print(f"Factors {year}", *(
            f"{name}={f.numerator}/{f.denominator}" for name, f in factors.items()
        ))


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


def read_acs(folder):
    files = sorted(folder.glob("psam_hus*.csv"))
    if not files:
        raise Stop(f"no psam_hus*.csv in {folder}")
    counts = Counter(dict.fromkeys((
        "rows", "TYPEHUGQ_not_1", "bad_NP", "bad_TEN", "bad_STATE", "not_owned",
        "owned", "boat_or_van", "bad_weight", "blank_VALP", "low_VALP",
        "first_loans", "blank_MRGP", "zero_MRGP", "bad_MRGT", "bad_MRGI",
        "bad_first", "blank_SMP", "missing_loan", "TEN_2_with_loan",
        "excluded", "donors",
    ), 0))
    donors = []
    serials = set()
    for path in files:
        for row in rows(path, ACS):
            (serial, kind, np, ten, state, bld, wgt, val, mrgx, mrgp, mrgt, mrgi,
             smx, smp, fs, age, inc, adjinc, adjhsg, tax, insp, conp) = row
            counts["rows"] += 1
            size, tenure, state = optional(np), optional(ten), optional(state)
            wrong_type = optional(kind) != 1
            bad_size = size is None or size <= 0
            bad_tenure = tenure not in (1, 2)
            bad_state = state is None or state > 56
            counts["TYPEHUGQ_not_1"] += wrong_type
            counts["bad_NP"] += bad_size
            counts["bad_TEN"] += bad_tenure
            counts["bad_STATE"] += bad_state
            if wrong_type or bad_size or bad_tenure or bad_state:
                counts["not_owned"] += 1
                continue

            counts["owned"] += 1
            building, weight, value = optional(bld), optional(wgt), optional(val)
            first = optional(mrgx) in (1, 2)
            second = optional(smx) in (1, 2, 4)
            mrgp, mrgt, mrgi, smp = map(optional, (mrgp, mrgt, mrgi, smp))
            bad_weight = weight is None or weight <= 0
            bad_value = value is None or value < 1
            bad_first = first and (
                mrgp in (None, 0) or mrgt not in (1, 2) or mrgi not in (1, 2)
            )
            bad_second = second and smp is None
            missing_loan = tenure == 1 and not (first or second)

            # Count each failed rule independently, then take the union once.
            counts["boat_or_van"] += building == 10
            counts["bad_weight"] += bad_weight
            counts["blank_VALP"] += value is None
            counts["low_VALP"] += value is not None and value < 1
            counts["first_loans"] += first
            counts["blank_MRGP"] += first and mrgp is None
            counts["zero_MRGP"] += first and mrgp == 0
            counts["bad_MRGT"] += first and mrgt not in (1, 2)
            counts["bad_MRGI"] += first and mrgi not in (1, 2)
            counts["bad_first"] += bad_first
            counts["blank_SMP"] += bad_second
            counts["missing_loan"] += missing_loan
            counts["TEN_2_with_loan"] += tenure == 2 and (first or second)
            if (building == 10 or bad_weight or bad_value or bad_first
                    or bad_second or missing_loan):
                counts["excluded"] += 1
                continue

            if not serial or serial in serials:
                raise Stop(f"blank or duplicate donor SERIALNO {serial!r}")
            serials.add(serial)
            donors.append(Donor(
                weight, tenure == 1, building == 1, state, optional(fs) == 1,
                int(age) >= 65, min(size, 5), value,
                round_even(int(inc) * int(adjinc), MILLION), serial,
                annual_amounts(
                    optional(adjhsg) or 0, optional(tax) or 0,
                    optional(insp) or 0, optional(conp) or 0,
                    first, mrgp, mrgt, mrgi, second, smp,
                ),
            ))
    counts["donors"] = len(donors)
    print_counts("ACS pooled", counts)
    if counts["bad_first"] * 1000 > counts["first_loans"]:
        raise Stop(f"{counts['bad_first']} of {counts['first_loans']} first loans failed checks")
    if counts["TEN_2_with_loan"]:
        raise Stop(f"{counts['TEN_2_with_loan']} owned ACS homes have TEN=2 and a loan")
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
    cumulative = 0
    donor = next(supply)
    boundary = donor.weight * scale
    for home in ordered:
        cumulative += home.weight
        position = (cumulative << 64) - home.weight * number(place, home.year, home.seq)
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
    for key, subset in demand.items():
        rank_cells(subset, supply[key])
        assign(subset, supply[key])


HEADER = (
    "year,h_seq,value,income,cell,matched_value,matched_income,step,donors,"
    "serialno,property_tax,payments,insurance,fees"
)


def write_output(path, homes):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(HEADER.split(","))
        for h in sorted(homes, key=attrgetter("year", "seq")):
            d = h.donor
            writer.writerow((
                h.year, h.seq, h.value, h.income, h.cell, h.matched_value,
                h.matched_income, h.step, h.donors, d.serialno, *d.amounts,
            ))
    with path.open("rb") as output:
        return hashlib.file_digest(output, "sha256").hexdigest()


def run(acs_folder, cps_folder, output):
    homes = read_cps(cps_folder)
    convert(homes)
    donors = read_acs(acs_folder)
    match(homes, donors)
    print("SHA-256", write_output(output, homes))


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

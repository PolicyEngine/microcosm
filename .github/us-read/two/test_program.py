"""Hand-worked checks for SHEET.md, using only invented records."""

import csv
import hashlib
import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pytest

import program as m


def home(seq, year=2025, **changes):
    fields = dict(weight=1, loan=False, mobile=False, state=1, snap=True,
                  senior=True, size=5, value=100_000, income=50_000,
                  matched_value=100_000, matched_income=50_000)
    return m.Home(year=year, seq=seq, **(fields | changes))


def donor(i, **changes):
    fields = dict(weight=1, loan=False, mobile=False, state=1, snap=True,
                  senior=True, size=5, value=100_000, income=50_000,
                  serialno=str(i), amounts=(0, 0, 0, 0))
    return m.Donor(**(fields | changes))


class Arithmetic(unittest.TestCase):
    def test_check_numbers(self):
        self.assertEqual(m.number("donor", 2025, 12345), 6423669198256233059)
        self.assertEqual(m.number("value-order", 2024, 7), 16157122123327749141)
        self.assertEqual(m.number("income-place", 2026, 100001), 9050023242855119269)

    def test_weighted_factors(self):
        # The annual means are (4,3), (6,9/2), (12,9). The first year
        # therefore multiplies both by 3/2, the last by 1/2.
        homes = [
            home(1, 2024, value=1, income=-3),
            home(2, 2024, value=5, income=5, weight=3),
            home(1, 2025, value=6, income=4),
            home(2, 2025, value=6, income=5),
            home(1, 2026, value=12, income=9),
        ]
        with redirect_stdout(io.StringIO()) as log:
            m.convert(homes)
        self.assertEqual([(h.value, h.income) for h in homes],
                         [(2, -4), (8, 8), (6, 4), (6, 5), (6, 4)])
        self.assertEqual(log.getvalue().splitlines(), [
            "Factors 2024 value=3/2 income=3/2",
            "Factors 2025 value=1/1 income=1/1",
            "Factors 2026 value=1/2 income=1/2",
        ])

    def test_annual_amounts(self):
        # k = 1.125. 13.5 - 1 - 1.125 + 13.5 = 24.875, rounded once.
        self.assertEqual(m.annual_amounts(
            1_125_000, 1, 1, 1, True, 1, 1, 1, True, 1,
        ), (1, 25, 1, 14))
        # The first remainder is negative. The second loan still pays 12.
        self.assertEqual(m.annual_amounts(
            1_000_000, 30, 10, 1, True, 1, 1, 2, True, 1,
        ), (30, 12, 10, 12))
        # No tax deduction. Insurance is deducted before rounding 7.5 to 8.
        self.assertEqual(m.annual_amounts(
            1_500_000, 30, 5, 0, True, 1, 2, 1, False, 11,
        ), (30, 10, 8, 0))
        self.assertEqual(m.annual_amounts(
            1_000_000, 20, 1, 2, False, 100, 1, 1, False, 200,
        ), (20, 0, 1, 24))


class Ranking(unittest.TestCase):
    def test_unequal_weight_tie(self):
        # The order numbers put seq 30,20,10 in that order despite the tie.
        # Home 20 spans (40%,50%]. The ACS boundaries are 40,45,50,100%.
        homes = [home(10, weight=50), home(20, weight=10), home(30, weight=40)]
        donors = [donor(i, weight=w, value=i) for i, w in [(4, 50), (1, 40), (3, 5), (2, 5)]]
        half = 1 << 63
        for place, expected in ((half, 2), (half - 1, 3), (0, 3), (2**64 - 1, 2)):
            # One unit less than half is just above 45%. A float loses this.
            def numbers(purpose, year, seq):
                return 31 - seq if purpose == "value-order" else place

            with patch.object(m, "number", numbers):
                m.rank_amount(homes, donors, "value")
            self.assertEqual(homes[1].value_p, (50 << 64) - 10 * place)
            self.assertEqual([h.matched_value for h in homes], [4, expected, 1])

    def test_collision_then_year_then_numeric_seq(self):
        homes = [home(10), home(2), home(33, 2024)]
        donors = [donor(i, income=i) for i in [-5, 0, 1]]
        with patch.object(m, "number", return_value=0):
            m.rank_amount(homes, donors, "income")
        self.assertEqual([h.matched_income for h in homes], [1, 0, -5])

    def test_country_contains_full_states(self):
        # State 2 has the lowest CPS value and highest income, but its sole
        # donor has the opposite ranks. All state 1 homes use only state 1.
        homes = [home(i) for i in range(50)] + [home(50, state=2, value=1, income=80_000)]
        donors = [donor(i) for i in range(50)] + [donor(50, state=2, value=200_000, income=-1)]
        m.rank_cells(homes, donors)
        self.assertEqual([h.cell for h in homes], ["state"] * 50 + ["country"])
        self.assertEqual({(h.matched_value, h.matched_income) for h in homes},
                         {(100_000, 50_000)})

    def test_country_too_small(self):
        for n, k in [(49, 50), (50, 49)]:
            with self.assertRaisesRegex(m.Stop, "needs 50 each"):
                m.rank_cells([home(i) for i in range(n)], [donor(i) for i in range(k)])


class Groups(unittest.TestCase):
    def test_inclusive_ends(self):
        h = home(1)
        for mobile, value, income, expected in [
            (False, 100_000, -9, (0, 0, 0)),
            (False, 200_000, 50_000, (1, 0, 0)),
            (False, 200_001, 50_001, (2, 1, 1)),
            (False, 500_000, 120_000, (4, 1, 1)),
            (False, 1_200_001, 120_001, (7, 2, 2)),
            (True, 20_000, 0, (0, 0, 0)),
            (True, 50_000, 0, (1, 0, 0)),
            (True, 50_001, 0, (2, 1, 0)),
            (True, 300_000, 0, (5, 2, 0)),
            (True, 1_200_001, 0, (10, 3, 0)),
        ]:
            h.mobile = mobile
            h.set_bands(value, income)
            self.assertEqual((h.fine, h.coarse, h.band), expected)

    def test_every_step(self):
        # Each row changes the first feature(s) that the indicated step
        # no longer requires. The final group has only one donor.
        common = [{}, dict(size=4), dict(senior=False)]
        other = common + [
            dict(value=200_000), dict(value=200_000, income=50_001),
            dict(value=800_000), dict(snap=False), dict(state=2),
        ]
        mobile = common + [
            dict(income=50_001), dict(snap=False), dict(snap=False, income=50_001),
            dict(value=20_000), dict(state=2), dict(value=50_001),
            dict(value=50_001, state=2),
        ]
        for mob, cases, minimum in [(False, other, 10), (True, mobile, 5)]:
            value = 50_000 if mob else 100_000
            for step, changes in enumerate(cases, 1):
                with self.subTest(mobile=mob, step=step):
                    h = home(1, mobile=mob, matched_value=value)
                    attrs = dict(mobile=mob, value=value) | changes
                    n = 1 if step == len(cases) else minimum
                    m.assign([h], [donor(i, **attrs) for i in range(n)])
                    self.assertEqual((h.step, h.donors), (step, n))

    def test_tenth_donor_and_strict_draw(self):
        # In byte order "10" precedes "2". The weights in that order are
        # 8,4,1,1,1,1,1,1,1,1. At h=1/2 the threshold is 10, inside "2".
        # At h=2/5 (rounded up) T=8 exactly, so "10" must also be skipped.
        donors = [donor(i, weight=4 if i == 2 else 1) for i in range(2, 11)]
        donors.append(donor(11))
        donors[8].weight = 8
        # Give the extra donor a serial after "2" to keep that boundary.
        donors[-1].serialno = "90"
        for hval, expected in [(0, "10"), ((2 * 2**64 + 4) // 5, "2"),
                               (2**63, "2"), (2**64 - 1, "90")]:
            h = home(1)
            with patch.object(m, "number", return_value=hval):
                m.assign([h], donors)
            self.assertEqual((h.step, h.donors, h.donor.serialno), (1, 10, expected))
        donors[-1].size = 4
        h = home(1)
        m.assign([h], donors)
        self.assertEqual((h.step, h.donors), (2, 10))


def household(seq, **changes):
    return dict(H_SEQ=f"{seq:05d}", H_HHTYPE=1, H_TENURE=1, HSUP_WGT=100,
                HPROP_VAL=100000, HPRES_MORT=1, H_LIVQRT=2, GESTFIPS=1,
                HFOODSP=1, H_NUMPER=6, HTOTVAL=11) | changes


def person(seq, **changes):
    return dict(PH_SEQ=seq, PERRP=40, A_AGE=65) | changes


def acs(seq, **changes):
    # Only a second loan. Both MRGP and the first-loan flags must be ignored.
    return dict(SERIALNO=f"{seq:05d}", TYPEHUGQ=1, NP=5, TEN=1, STATE=1, BLD=2,
                WGTP=1, VALP=100000, MRGX=3, MRGP=1000, MRGT="", MRGI="", SMX=4,
                SMP=7, FS=1, HHLDRAGEP=70, HINCP=-5, ADJINC=500000,
                ADJHSG=1500000, TAXAMT=345, INSP=3, CONP=1) | changes


def write_csv(path, records, *, lower=False, use_st=False, shuffle=False):
    keys = list(records[0])
    if shuffle:
        records = records[1::2] + records[::2][::-1]
        keys.reverse()
    header = ["ST" if use_st and k == "STATE" else k for k in keys]
    if lower:
        header = [k.lower() for k in header]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["UNUSED"] + header)
        for row in records:
            writer.writerow(["extra, column"] + [row[k] for k in keys])


OUTPUTS = {"result.csv", "places.csv", "counts.csv", "factors.csv", "donors.csv"}
YEARS = (2024, 2025, 2026)


@pytest.fixture
def files(tmp_path):
    """Separate inputs and output. Always exercise three March years and two parts."""
    for folder in ("acs", "cps", "out"):
        (tmp_path / folder).mkdir()

    def build(hh=None, pp=None, donors=None, *, shuffle=False, lower=False):
        for year in YEARS:
            for prefix, data, factory in [("hh", hh, household), ("pp", pp, person)]:
                records = (data or {}).get(year, [factory(i) for i in range(1, 18)])
                write_csv(tmp_path / "cps" / f"{prefix}pub{year % 100}.csv", records,
                          lower=lower and year != 2024, shuffle=shuffle)
        if donors is None:
            donors = [acs(i) for i in range(50)]
        for i, part in enumerate("ba" if shuffle else "ab"):
            write_csv(tmp_path / "acs" / f"psam_hus{part}.csv", donors[i::2],
                      use_st=(i == 1 and "ST" not in donors[0]), shuffle=shuffle)
        return tmp_path / "acs", tmp_path / "cps", tmp_path / "out" / "result.csv"

    return build


def cli(args, error=None):
    run = subprocess.run([sys.executable, "-B", m.__file__, *args],
                         capture_output=True, text=True)
    if error:
        assert run.returncode == 1
        assert run.stderr.startswith("STOPPED ") and error in run.stderr
        assert len(run.stderr.splitlines()) == 1
    else:
        assert run.returncode == 0, run.stderr
    return run


def outputs(args):
    return {p.name: p.read_bytes() for p in args[-1].parent.iterdir()}


def counts(args):
    with (args[-1].parent / "counts.csv").open() as f:
        data = csv.reader(f)
        assert next(data) == ["rule", "2024", "2025", "2026", "together"]
        return {name: tuple(int(s) if s else None for s in values) for name, *values in data}


def test_command_and_shuffled_bytes(files):
    # 50/50, 49/50 and 50/49 after the boat is removed. Only ten in each
    # state have capped size 5. All three years have the same positive means.
    hh, pp = {}, {}
    for state, year in enumerate(YEARS, 1):
        seqs = list(range(1, 51)) if state != 2 else list(range(1, 49)) + [12345]
        hh[year] = [household(seq, GESTFIPS=state) for seq in seqs]
        hh[year].append(household(52, H_TENURE=2, HSUP_WGT=0))
        pp[year] = [person(seq, PERRP=41 if seq % 2 else 40) for seq in seqs]
        pp[year].extend(person(seq, PERRP=42, A_AGE=22) for seq in seqs)
    donors = [acs(1000 * s + i, STATE=s, NP=5 if i <= 10 else 3,
                  BLD=10 if (s, i) == (3, 50) else 2)
              for s in (1, 2, 3) for i in range(1, 51)]
    args = files(hh, pp, donors, lower=True)
    result = cli(args)
    data = outputs(args)
    assert set(data) == OUTPUTS
    for contents in data.values():
        assert contents.endswith(b"\n") and b"\r" not in contents
        assert not contents.startswith(b"\xef\xbb\xbf")
    assert "SHA-256 " + hashlib.sha256(data["result.csv"]).hexdigest() in result.stdout
    assert result.stdout.count("value=1/1 income=1/1") == 3
    lines = data["result.csv"].decode().splitlines()
    assert lines[0] == ("year,h_seq,value,income,cell,matched_value,matched_income,"
                        "step,donors,serialno,property_tax,payments,insurance,fees")
    assert len(lines) == 150
    # floor(6423669198256233059 * 10 / 2^64) = 3. The fourth serial is 02004.
    assert lines[99] == "2025,12345,100000,11,country,100000,-2,1,10,02004,345,126,4,18"
    places = data["places.csv"].decode().splitlines()
    assert places[0] == "year,h_seq,value_p,income_p,cell_homes,cell_donors,cell_weight,cell_donor_weight"
    assert len(places) == 150
    for i, line in enumerate(lines[1:]):
        year = 2024 if i < 50 else 2025 if i < 99 else 2026
        seq = i + 1 if i < 50 else i - 49 if i < 99 else i - 98
        if i == 98:
            seq = 12345
        cell = "state" if year == 2024 else "country"
        fields = line.split(",")
        assert fields[:9] == [str(year), str(seq), "100000", "11", cell, "100000", "-2", "1", "10"]
        assert fields[9] in [f"0{year - 2023}{j:03d}" for j in range(1, 11)]
        assert fields[10:] == ["345", "126", "4", "18"]
        stats = 50 if year == 2024 else 149
        place = list(map(int, places[i + 1].split(",")))
        assert place[:2] == [year, seq]
        assert place[4:] == [stats, stats, stats * 100, stats]

    # Independently check both complete tie orders and place hashes.
    for field, col in [("value", 2), ("income", 3)]:
        def number(purpose, key):
            text = f"housing|{field}-{purpose}|CPS|{key[0]}|{key[1]}|0"
            return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)

        rows = [list(map(int, r.split(","))) for r in places[1:]]
        for group in (rows, rows[:50]):
            for j, row in enumerate(sorted(group, key=lambda r: number("order", r)), 1):
                if row[4] == len(group):
                    assert row[col] == 100 * ((j << 64) - number("place", row))

    assert data["donors.csv"].splitlines()[0] == b"serialno,state,loan,mobile,snap,old,size,value,income,weight"
    assert data["donors.csv"].splitlines()[1] == b"01001,1,1,0,1,1,5,100000,-2,1"
    assert len(data["donors.csv"].splitlines()) == 150
    assert data["factors.csv"] == (
        b"year,value_numerator,value_denominator,income_numerator,income_denominator\n"
        b"2024,1,1,1,1\n2025,1,1,1,1\n2026,1,1,1,1\n"
    )
    assert counts(args)["cps_not_owned"] == (1, 1, 1, 3)
    assert counts(args)["acs_left_out"] == (None, None, None, 1)
    for path in args[-1].parent.iterdir():
        path.unlink()
    args = files(hh, pp, donors, shuffle=True, lower=True)
    assert cli(args).stdout == result.stdout
    assert outputs(args) == data


def test_cps_counts_and_stop(files):
    hh = {2024: [
        household(1, HSUP_WGT=0, HPROP_VAL=-1, HPRES_MORT=3),
        household(2), household(2, H_SEQ="2"), household(2),
        household(3), household(4, H_HHTYPE=2, H_TENURE=""),
        household(5, H_HHTYPE="\t"), household(6, H_TENURE=2),
    ], 2025: [household(1, HSUP_WGT=" ", HPROP_VAL="", HPRES_MORT="")]}
    pp = {2024: [person(2), person(3), person(3, PERRP=41)]}
    args = files(hh, pp)
    result = cli(args, "cps_same_key=3")
    assert set(outputs(args)) == {"counts.csv"}
    assert outputs(args)["counts.csv"] == (
        b"rule,2024,2025,2026,together\n"
        b"cps_not_house,2,0,0,2\ncps_not_owned,2,0,0,2\ncps_kept,5,1,17,23\n"
        b"cps_same_key,3,0,0,3\ncps_weight,1,1,0,2\ncps_value,1,1,0,2\n"
        b"cps_loan,1,1,0,2\ncps_reference,2,0,0,2\n"
    )
    for fault in ("weight", "value", "loan", "reference"):
        assert f"cps_{fault}=2" in result.stderr


def test_acs_counts_and_stop(files):
    donors = [
        acs(1), acs(1), acs(1), acs(4, SERIALNO="  "), acs(5, SERIALNO="a\nb"),
        acs(6, TYPEHUGQ=2, NP=0, TEN=3, STATE=72),
        acs(7, TYPEHUGQ="", NP=" ", TEN="\t", STATE=""),
        acs(8, BLD=10, WGTP=0, VALP="", MRGX=1, MRGP=-1, SMP=""),
        acs(9, TEN=2, BLD=10, VALP=0), acs(10, SMX=3),
        acs(11, MRGX=2, MRGP=1, MRGT=1, MRGI=2, SMP="\t"),
        acs(12, WGTP=-1, MRGX=1, MRGP=1, MRGT=3, MRGI=1),
        acs(13, MRGX=1, MRGP="", MRGT=1, MRGI=2),
    ]
    args = files(donors=donors)
    result = cli(args, "acs_first_loan_faults=3 of 4")
    assert "acs_outright_with_loan=1" in result.stderr
    assert set(outputs(args)) == {"counts.csv"}
    expected = [
        ("type", 2), ("people", 2), ("tenure", 2), ("state", 2), ("owned", 11),
        ("boat", 2), ("weight", 2), ("value", 2), ("first_payment", 2),
        ("first_flags", 2), ("second_payment", 2), ("loan_missing", 1),
        ("left_out", 6), ("kept", 5), ("same_serial", 3), ("no_serial", 2),
        ("outright_with_loan", 1), ("first_loans", 4), ("first_loan_faults", 3),
    ]
    assert outputs(args)["counts.csv"].decode().splitlines()[9:] == [
        f"acs_{rule},,,,{n}" for rule, n in expected
    ]
    assert counts(args)["cps_kept"] == (17, 17, 17, 51)


@pytest.mark.parametrize("rule,bad,good", [
    ("weight", dict(HSUP_WGT=0), dict(HSUP_WGT=1)),
    ("value", dict(HPROP_VAL=0), dict(HPROP_VAL=1)),
    ("loan", dict(HPRES_MORT=3), dict(HPRES_MORT=1)),
    ("same_key", dict(H_SEQ="00002"), dict(H_SEQ="001")),
])
def test_cps_limits(files, rule, bad, good):
    rows = [household(i) for i in range(2, 18)]
    args = files({2025: [household(1, **bad), *rows]})
    with pytest.raises(m.Stop, match="cps_" + rule):
        m.run(*args)
    assert counts(args)["cps_" + rule] == (0, 2 if rule == "same_key" else 1, 0,
                                            2 if rule == "same_key" else 1)
    m.run(*files({2025: [household(1, **good), *rows]}))
    assert counts(args)["cps_" + rule] == (0, 0, 0, 0)


@pytest.mark.parametrize("n", [0, 2])
def test_reference_count(files, n):
    refs = [person(i) for i in range(2, 18)]
    added = [person(1, PERRP=40 + i, A_AGE="") for i in range(n)]
    args = files(pp={2024: refs + added})
    with pytest.raises(m.Stop, match="cps_reference=1"):
        m.run(*args)
    m.run(*files(pp={2024: refs + [person(1, PERRP=41)]}))
    assert counts(args)["cps_reference"][-1] == 0


@pytest.mark.parametrize("source,field,bad", [
    ("hh", "GESTFIPS", "1.0"), ("hh", "H_NUMPER", "1.5"),
    ("hh", "HTOTVAL", "-3.5"), ("hh", "H_SEQ", "1.0"),
    ("hh", "HTOTVAL", ""), ("hh", "GESTFIPS", " "), ("hh", "H_NUMPER", "\t"),
    ("hh", "H_SEQ", ""), ("hh", "HTOTVAL", "NA"),
    ("hh", "HSUP_WGT", "100.00"), ("hh", "HPROP_VAL", "1_000"),
    ("pp", "A_AGE", "64.5"), ("pp", "A_AGE", " \t"),
    ("acs", "NP", "2.5"), ("acs", "STATE", "5.0"),
    ("acs", "HHLDRAGEP", "65.0"), ("acs", "HHLDRAGEP", "NA"),
    ("acs", "HINCP", "1.0"), ("acs", "HINCP", "NA"), ("acs", "HINCP", ""),
    ("acs", "ADJINC", ""), ("acs", "HHLDRAGEP", " \t"),
    ("acs", "ADJINC", "1e6"), ("acs", "ADJHSG", "NA"),
    ("acs", "SMP", "NA"), ("acs", "CONP", "\n"),
    ("acs", "TAXAMT", "1.5"), ("acs", "VALP", "1.5"),
    ("acs", "WGTP", "1.5"),
])
def test_bad_cells_before_counts(files, source, field, bad):
    args = files()
    if source == "acs":
        path, factory, n = args[0] / "psam_husa.csv", acs, 25
    else:
        path = args[1] / f"{source}pub25.csv"
        factory, n = (household if source == "hh" else person), 17
    rows = [factory(i + 1) for i in range(n)]
    for row in rows[:2]:
        row[field] = bad
    if source == "acs":
        # Keep keys distinct from part b on the successful run.
        for i, row in enumerate(rows):
            row["SERIALNO"] = f"A{i}"
    write_csv(path, rows)
    with pytest.raises(ValueError) as stop:
        m.run(*args)
    assert path.name in str(stop.value) and f"{field}=2" in str(stop.value)
    assert outputs(args) == {}
    for i, row in enumerate(rows[:2]):
        row[field] = factory(i + 1)[field]
    write_csv(path, rows)
    m.run(*args)
    assert set(outputs(args)) == OUTPUTS


def test_missing_age_and_cli_diagnostic(files):
    args = files()
    path = args[1] / "pppub25.csv"
    path.write_text("PH_SEQ,PERRP,A_AGE\n1,40\n2,41,\t\n3,40,NA\n")
    assert "pppub25.csv" in cli(args, "A_AGE=3").stderr
    assert outputs(args) == {}
    write_csv(path, [person(i) for i in range(1, 18)])
    m.run(*args)


def test_ignored_fields_and_blanks(files):
    hh = [household(i, H_LIVQRT=" ", HFOODSP="\t") for i in range(1, 18)]
    hh.append(household(99, H_TENURE="", HTOTVAL="NA", H_NUMPER="?", GESTFIPS="1.1"))
    pp = [person(i, A_AGE=64) for i in range(1, 18)]
    pp += [person(99, A_AGE="?", PERRP="NA"), person(1, A_AGE="", PERRP=42)]
    donors = [
        acs(1, SMX=1, SMP=0, MRGP="NA", MRGT="?", MRGI=".", INSP="", CONP=" ", TAXAMT=""),
        acs(2, TEN=2, SMX=3, MRGP="NA", SMP="?", ADJHSG="", BLD="", FS="", HHLDRAGEP=64),
        acs(3, SMX=3, SMP="na", MRGX=1, MRGP=1, MRGT=2, MRGI=2),
        acs(4, VALP="", HHLDRAGEP="?", HINCP="1.5", ADJINC="", SERIALNO=""),
        acs(5, TYPEHUGQ=0, NP="NA", STATE="?", HINCP="NA"),
        acs(6, BLD=10, NP="1.5", STATE="NA"),
    ] + [acs(i) for i in range(7, 57)]
    args = files({2024: hh}, {2024: pp}, donors)
    homes = m.read_cps(args[1], [])
    assert len(homes) == 51 and not any((homes[0].mobile, homes[0].snap, homes[0].senior))
    ds = {d.serialno: d for d in m.read_acs(args[0], [])}
    assert len(ds) == 53
    assert ds["00001"].amounts == (0, 0, 0, 0)
    assert ds["00002"].amounts == (345, 0, 0, 0)
    assert not any((ds["00002"].loan, ds["00002"].mobile, ds["00002"].snap, ds["00002"].senior))
    assert ds["00003"].amounts == (345, 18, 4, 18)
    m.run(*args)


@pytest.mark.parametrize("serial", ["", " ", "\t ", "ab\n", "a\rb", "x\0y", "x\ty", "a\x7f", "x\x85"])
def test_serial_controls(files, serial):
    donors = [acs(i) for i in range(50)]
    donors[0]["SERIALNO"] = serial
    args = files(donors=donors)
    with pytest.raises(m.Stop, match="acs_no_serial=1"):
        m.run(*args)
    assert set(outputs(args)) == {"counts.csv"}
    donors[0]["SERIALNO"] = " ab "
    m.run(*files(donors=donors))
    assert outputs(args)["donors.csv"].splitlines()[1].startswith(b" ab ,")


def test_serial_order_and_duplicates(files):
    serials = ["NA", "01", "1", "10", "2", "1.0", "a,b", 'a"b', "é", " 7 "]
    donors = [acs(i, SERIALNO=s, ST=72, STATE=56, HINCP=7)
              for i, s in enumerate(serials + ["z" + str(i) for i in range(40)])]
    donors.append(acs(50, SERIALNO="01", ST=72, BLD=10))
    args = files(donors=donors)
    m.run(*args)
    lines = outputs(args)["donors.csv"].decode().splitlines()
    assert [r[0] for r in csv.reader(lines[1:])] == sorted(
        (d["SERIALNO"] for d in donors[:-1]), key=str.encode)
    assert lines[1] == " 7 ,56,1,0,1,1,5,100000,4,1"
    assert lines[8].startswith('"a""b",') and lines[9].startswith('"a,b",')
    donors[-1]["BLD"] = 2
    with pytest.raises(m.Stop, match="acs_same_serial=2"):
        m.run(*files(donors=donors))


@pytest.mark.parametrize("loan", [dict(MRGX=1, MRGT=2, MRGI=1, SMX=3), dict(SMX=2)])
def test_loan_conflict_even_if_excluded(files, loan):
    donors = [acs(i) for i in range(50)]
    args = files(donors=donors + [acs(99, TEN=2, BLD=10, **loan)])
    with pytest.raises(m.Stop, match="acs_outright_with_loan=1"):
        m.run(*args)
    m.run(*files(donors=donors + [acs(99, TEN=1, BLD=10, **loan)]))
    assert counts(args)["acs_outright_with_loan"][-1] == 0


@pytest.mark.parametrize("bad", [
    dict(MRGP=-1), dict(MRGP=0), dict(MRGP=" "), dict(MRGT=0),
    dict(MRGI=""), dict(MRGP=0, MRGT=3, MRGI=3),
])
def test_first_loan_threshold_across_parts(files, bad):
    # One bad home, excluded twice. Another with missing SMP is in the
    # denominator only. Each half alone would give a different answer.
    donors = [acs(i, MRGX=2, MRGP=1, MRGT=1, MRGI=2) for i in range(1000)]
    donors[0].update(BLD=10, **bad)
    donors[1]["SMP"] = ""
    args = files(donors=donors)
    m.run(*args)
    c = counts(args)
    assert [c["acs_" + k][-1] for k in ("first_loans", "first_loan_faults", "left_out", "kept")] == [1000, 1, 2, 998]
    with pytest.raises(m.Stop, match="acs_first_loan_faults=1 of 999"):
        m.run(*files(donors=donors[:-1]))
    assert counts(args)["acs_first_loans"][-1] == 999


@pytest.mark.parametrize("year", YEARS)
@pytest.mark.parametrize("field", ["income", "value"])
def test_weighted_sum_limits(year, field):
    for total in (-1, 0, 1):
        homes = [home(1, y) for y in YEARS if y != year]
        homes += [home(1, year, **{field: -3}, weight=2), home(2, year, **{field: 6 + total})]
        if total <= 0:
            with pytest.raises(m.Stop, match=f"{year} weighted {field} sum={total}"):
                m.convert(homes)
        else:
            m.convert(homes)


@pytest.mark.parametrize("year", YEARS)
def test_no_owned_homes(files, year):
    other = next(y for y in YEARS if y != year)
    hh = {year: [household(1, H_TENURE=2)], other: [household(i) for i in range(1, 33)]}
    args = files(hh, {other: [person(i) for i in range(1, 33)]})
    with pytest.raises(m.Stop, match=f"no owned CPS homes in {year}"):
        m.run(*args)
    assert set(outputs(args)) == {"counts.csv"} and len(counts(args)) == 27
    write_csv(args[1] / f"hhpub{year % 100}.csv", [household(1)])
    m.run(*args)
    assert counts(args)["cps_kept"][-1] == 50


def test_factor_stop_order_and_exact_fractions(files):
    bad = {2025: [household(1, HTOTVAL=-1)]}
    args = files(bad, donors=[acs(1), acs(1)])
    with pytest.raises(m.Stop, match="acs_same_serial"):
        m.run(*args)
    with pytest.raises(m.Stop, match="2025 weighted income"):
        m.run(*files(bad))
    assert set(outputs(args)) == {"counts.csv"} and len(counts(args)) == 27
    hh = {y: [household(i, HPROP_VAL=v, HTOTVAL=income, HSUP_WGT=2**63 + i)
              for i in range(1, 18)]
          for y, v, income in [(2024, 4, 7), (2025, 6, 5), (2026, 9, 15)]}
    args = files(hh, donors=[acs(i, WGTP=2**63 + 1) for i in range(50)])
    m.run(*args)
    data = outputs(args)
    assert data["factors.csv"].splitlines()[1:] == [
        b"2024,3,2,5,7", b"2025,1,1,1,1", b"2026,2,3,1,3"]
    assert data["result.csv"].splitlines()[1].startswith(b"2024,1,6,5,state,")
    assert data["places.csv"].splitlines()[1].endswith(
        f",{51 * 2**63 + 3 * sum(range(1, 18))},{50 * (2**63 + 1)}".encode())


def test_full_state_cells(files):
    # Each year has the same CPS amounts, so both conversion factors are 1.
    # State 1 has lower values and higher incomes on the CPS side only.
    hh, pp, donors = {}, {}, []
    amounts = {1: (200_000, 10_000), 2: (20_000, 150_000)}
    for year, loan, mobile in [(2024, False, True), (2025, True, True), (2026, False, False)]:
        hh[year] = []
        pp[year] = [person(i) for i in range(1, 101)]
        for i in range(1, 101):
            state = 1 if i <= 50 else 2
            hh[year].append(household(
                i, GESTFIPS=state, HPRES_MORT=1 if loan else 2, H_LIVQRT=5 if mobile else 2,
                HPROP_VAL=i * 1000, HTOTVAL=(101 - i) * 1000))
            value, income = amounts[state]
            donors.append(acs(
                year * 1000 + i, STATE=state, TEN=1 if loan else 2, SMX=4 if loan else 3,
                BLD=1 if mobile else 2, WGTP=3, VALP=value, HINCP=income, ADJINC=1_000_000))

    args = files(hh, pp, donors)
    m.run(*args)
    data = outputs(args)
    results = list(csv.reader(data["result.csv"].decode().splitlines()))[1:]
    places = list(csv.reader(data["places.csv"].decode().splitlines()))[1:]
    assert len(results) == len(places) == 300
    for row, place in zip(results, places):
        year, seq = map(int, row[:2])
        state = 1 if seq <= 50 else 2
        country = year == 2024
        assert row[4] == ("country" if country else "state")
        assert tuple(map(int, row[5:7])) == amounts[3 - state if country else state]
        assert row[7:9] == ["8" if country else "1", "50"]

        n = 100 if country else 50
        rank = (seq - 1) % n + 1
        value_p = 100 * ((rank << 64) - m.number("value-place", year, seq))
        income_p = 100 * (((n + 1 - rank) << 64) - m.number("income-place", year, seq))
        assert list(map(int, place)) == [year, seq, value_p, income_p, n, n, 100 * n, 3 * n]


@pytest.mark.parametrize("n,k", [(0, 1), (1, 50), (49, 50), (50, 49), (50, 50)])
def test_mobile_outright_country_limits(files, n, k):
    # The same state already has 51 mobile homes with a loan and 50 such donors.
    hh = {y: [household(i, H_LIVQRT=5) for i in range(1, 18)] for y in YEARS}
    hh[2025].extend(household(i, H_LIVQRT=6, HPRES_MORT=2) for i in range(18, 18 + n))
    pp = {2025: [person(i) for i in range(1, 18 + n)]}
    donors = [acs(i, BLD=1) for i in range(50)]
    donors.extend(acs(50 + i, BLD=1, TEN=2, SMX=3, WGTP=100) for i in range(k))
    args = files(hh, pp, donors)
    if n and min(n, k) < 50:
        with pytest.raises(m.Stop, match=f"country loan=0 mobile=1 has {n} CPS homes and {k} donors"):
            m.run(*args)
        assert set(outputs(args)) == {"counts.csv"}
    else:
        m.run(*args)
        result = outputs(args)["result.csv"]
        assert result.count(b",country,") == n
        assert result.count(b",state,") == 51
    c = counts(args)
    assert len(c) == 27
    assert c["cps_kept"] == (17, 17 + n, 17, 51 + n)
    assert c["acs_kept"][-1] == 50 + k


@pytest.mark.parametrize("n,k", [(49, 50), (50, 49), (50, 50)])
def test_country_limits(files, n, k):
    # Every home in state 1, every donor in state 2. An extra cell with
    # no demand can't be used to fill a gap or trigger its own error.
    hh = {2024: [household(i) for i in range(1, n - 33)]}
    donors = [acs(i, STATE=2, WGTP=100) for i in range(k)]
    donors += [acs(90, BLD=1), acs(91, TEN=2, SMX=3)]
    args = files(hh, donors=donors)
    if min(n, k) < 50:
        with pytest.raises(m.Stop, match=f"has {n} CPS homes and {k} donors"):
            m.run(*args)
        assert set(outputs(args)) == {"counts.csv"} and len(counts(args)) == 27
    else:
        m.run(*args)
        assert outputs(args)["result.csv"].count(b",country,100000,-2,8,50,") == 50


@pytest.mark.parametrize("mobile,step", [(False, 8), (True, 10)])
def test_last_group(mobile, step):
    homes = [home(i, mobile=mobile) for i in (1, 2)]
    with pytest.raises(m.Stop, match="no donor in last group"):
        m.assign(homes, [])
    only = donor(1, mobile=mobile, state=2, value=900000)
    m.assign(homes, [only])
    assert all(h.step == step and h.donors == 1 and h.donor is only for h in homes)


def test_rounding():
    assert [m.round_even(x, 2) for x in (1, 3, 5, 7, -1, -3, -5, -7)] == [0, 2, 2, 4, 0, -2, -2, -4]
    # Subtracting 1.5 before rounding gives 12 - 1 - 1.5 + 6 = 15.5 -> 16,
    # while deducting a rounded 2 would leave 15.
    assert m.annual_amounts(500000, 1, 3, 1, True, 2, 1, 1, True, 1) == (1, 16, 2, 6)


def test_unique_amount_has_place_and_weighted_boundary(monkeypatch):
    # At h=1/2, home 1 is at 1/4. One hash unit closer to the upper
    # boundary crosses into donor 2. Total donor weight is six times demand.
    homes = [home(1, value=1), home(2, value=2)]
    donors = [donor(1, value=3, weight=3), donor(2, value=4, weight=9)]
    for h, expected in [(2**63, 3), (2**63 - 1, 4)]:
        monkeypatch.setattr(m, "number", lambda *args: h)
        m.rank_amount(homes, donors, "value")
        assert homes[0].matched_value == expected


@pytest.mark.parametrize("mobile,minimum", [(False, 10), (True, 5)])
def test_step_one_minimum(mobile, minimum):
    h = home(1, mobile=mobile)
    group = [donor(i, mobile=mobile) for i in range(minimum)]
    group[-1].size = 4
    m.assign([h], group)
    assert (h.step, h.donors) == (2, minimum)
    group[-1].size = 5
    m.assign([h], group)
    assert (h.step, h.donors) == (1, minimum)


def test_mobile_outright_file_and_unrounded_answers(files):
    hh = {y: [household(i, HPRES_MORT=2, H_LIVQRT=5 if i % 2 else 6,
                        HFOODSP="", HTOTVAL=-7 if i == 1 else 1)
              for i in range(1, 18)] for y in YEARS}
    donors = [acs(i, TEN=2, MRGX="", SMX="", BLD=1, FS="", NP=8, HHLDRAGEP=65,
                  VALP=50000, HINCP=5, MRGP="1.5", SMP="NA", SERIALNO=f'0,"{i}')
              for i in range(50)]
    args = files(hh=hh, donors=donors)
    m.run(*args)
    data = outputs(args)
    assert data["donors.csv"].splitlines()[1] == b'"0,""0",1,0,1,0,1,5,50000,2,1'
    rows = list(csv.reader(data["result.csv"].decode().splitlines()))[1:]
    assert rows[0][:9] == ["2024", "1", "100000", "-7", "country", "50000", "2", "1", "50"]
    assert all(r[10:] == ["345", "0", "4", "18"] for r in rows)
    assert all(r[9].startswith('0,"') for r in rows)

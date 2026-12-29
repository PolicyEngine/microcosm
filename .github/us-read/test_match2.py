"""Hand-worked checks for MATCH-EXACT.md, using only invented records."""

import csv
import hashlib
import io
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import match2 as m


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
                HFOODSP=1, H_NUMPER=6, HTOTVAL=-11) | changes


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


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.acs = self.folder / "acs"
        self.cps = self.folder / "cps"
        self.acs.mkdir()
        self.cps.mkdir()

    def cps_files(self, year, households, persons, shuffle=False):
        for prefix, data in [("hh", households), ("pp", persons)]:
            write_csv(self.cps / f"{prefix}pub{year % 100}.csv", data,
                      lower=year != 2024, shuffle=shuffle)

    def fixture(self, shuffle=False):
        # State 1 has 50/50, state 2 has 49/50, state 3 has 50/49.
        # State 3's fiftieth donor is a boat. All three years have the
        # same mean answers, so all factors are 1. Each state has exactly
        # ten size-5 donors, including the capped households of size 6.
        for state, year in enumerate((2024, 2025, 2026), 1):
            seqs = list(range(1, 51)) if state != 2 else list(range(1, 49)) + [12345]
            hh = [household(seq, GESTFIPS=state) for seq in seqs]
            hh.append(household(52, H_TENURE=2, HSUP_WGT=0))
            pp = [person(seq, PERRP=41 if seq % 2 else 40) for seq in seqs]
            pp.extend(person(seq, PERRP=42, A_AGE=22) for seq in seqs)
            self.cps_files(year, hh, pp, shuffle)
        donors = [acs(1000 * s + i, STATE=s, NP=5 if i <= 10 else 3,
                      BLD=10 if (s, i) == (3, 50) else 2)
                  for s in (1, 2, 3) for i in range(1, 51)]
        if shuffle:
            donors.reverse()
        for part, suffix in enumerate("ab"):
            write_csv(self.acs / f"psam_hus{suffix}.csv", donors[part::2],
                      use_st=(part == 1), shuffle=shuffle)

    def test_command_and_shuffled_bytes(self):
        self.fixture()
        output = self.folder / "result.csv"
        result = subprocess.run(
            [sys.executable, "-B", str(Path(m.__file__)), self.acs, self.cps, output],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        data = output.read_bytes()
        self.assertIn("SHA-256 " + hashlib.sha256(data).hexdigest(), result.stdout)
        self.assertIn("not_owned=3 owned=149", result.stdout)
        self.assertIn("boat_or_van=1", result.stdout)
        self.assertIn("excluded=1 donors=149", result.stdout)
        self.assertEqual(result.stdout.count("value=1/1 income=1/1"), 3)
        self.assertTrue(data.endswith(b"\n"))
        self.assertNotIn(b"\r", data)
        lines = data.decode("utf-8").splitlines()
        self.assertEqual(lines[0], "year,h_seq,value,income,cell,matched_value,matched_income,"
                         "step,donors,serialno,property_tax,payments,insurance,fees")
        self.assertEqual(len(lines), 150)
        # At 2025/12345, floor(6423669198256233059 * 10 / 2^64) = 3.
        # The fourth serial is 02004. -2.5 rounds to -2 and 4.5 to 4.
        self.assertEqual(lines[99], "2025,12345,100000,-11,country,100000,-2,1,10,"
                         "02004,345,126,4,18")
        for i, line in enumerate(lines[1:]):
            year = 2024 if i < 50 else 2025 if i < 99 else 2026
            seq = i + 1 if i < 50 else i - 49 if i < 99 else i - 98
            if i == 98:
                seq = 12345
            cell = "state" if year == 2024 else "country"
            fields = line.split(",")
            self.assertEqual(fields[:9], [str(year), str(seq), "100000", "-11", cell,
                                          "100000", "-2", "1", "10"])
            self.assertIn(fields[9], [f"0{year - 2023}{j:03d}" for j in range(1, 11)])
            self.assertEqual(fields[10:], ["345", "126", "4", "18"])

        self.fixture(shuffle=True)
        second = self.folder / "shuffled.csv"
        with patch.object(m, "CHUNK_ROWS", 11), redirect_stdout(io.StringIO()) as log:
            m.run(self.acs, self.cps, second)
        self.assertEqual(second.read_bytes(), data)
        self.assertEqual(log.getvalue(), result.stdout)

    def test_cps_stops(self):
        for year in (2024, 2025, 2026):
            hh, pp = [household(1)], [person(1)]
            if year == 2024:
                hh.extend([household(2, HSUP_WGT=0, HPROP_VAL=0, HPRES_MORT=3),
                           household(3), household(4, H_HHTYPE=2, H_TENURE=2)])
                pp.extend([person(3), person(3, PERRP=41)])
            self.cps_files(year, hh, pp)
        with redirect_stdout(io.StringIO()) as log, self.assertRaisesRegex(m.Stop, "2 owned"):
            m.read_cps(self.cps)
        self.assertIn("bad_weight=1 bad_value=1 bad_mortgage=1 bad_reference_count=2 "
                      "stopped_homes=2", log.getvalue())
        self.assertIn("H_HHTYPE_not_1=1 H_TENURE_not_1=1 not_owned=1", log.getvalue())

    def test_acs_exclusions_and_blanks(self):
        data = [
            acs(1, SMX=1, SMP=0, INSP="", CONP=" ", TAXAMT=""),
            acs(2, TEN=2, SMX=3, ADJHSG=""),
            acs(3, TYPEHUGQ=2, NP=0, TEN=3, STATE=72),
            acs(4, WGTP=0, BLD=10), acs(5, VALP=""), acs(6, VALP=0),
            acs(7, SMX=2, SMP=""), acs(8, SMX=3),
        ]
        write_csv(self.acs / "psam_husa.csv", data)
        with redirect_stdout(io.StringIO()) as log:
            donors = m.read_acs(self.acs)
        self.assertEqual([(d.serialno, d.loan, d.amounts) for d in donors],
                         [("00001", True, (0, 0, 0, 0)), ("00002", False, (345, 0, 0, 0))])
        self.assertIn("TYPEHUGQ_not_1=1 bad_NP=1 bad_TEN=1 bad_STATE=1 not_owned=1",
                      log.getvalue())
        self.assertIn("boat_or_van=1 bad_weight=1 blank_VALP=1 low_VALP=1", log.getvalue())
        self.assertIn("blank_SMP=1 missing_loan=1", log.getvalue())
        self.assertIn("excluded=5 donors=2", log.getvalue())

    def test_loan_conflict_even_if_excluded(self):
        write_csv(self.acs / "psam_husa.csv", [acs(1, TEN=2, BLD=10)])
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(m.Stop, "TEN=2"):
            m.read_acs(self.acs)

    def test_first_loan_threshold_across_parts(self):
        # Three bad fields on one home give a numerator of one. Exactly
        # 1/1000 passes even though the entire first file fails. 1/999 stops.
        write_csv(self.acs / "psam_husa.csv", [acs(1, MRGX=1, MRGP=0)])
        good = [acs(i, MRGX=2, MRGT=1, MRGI=2, SMX=3) for i in range(2, 1001)]
        part = self.acs / "psam_husb.csv"
        write_csv(part, good)
        with redirect_stdout(io.StringIO()) as log:
            self.assertEqual(len(m.read_acs(self.acs)), 999)
        self.assertIn("zero_MRGP=1 bad_MRGT=1 bad_MRGI=1 bad_first=1", log.getvalue())
        write_csv(part, good[:-1])
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(m.Stop, "1 of 999"):
            m.read_acs(self.acs)


if __name__ == "__main__":
    unittest.main()

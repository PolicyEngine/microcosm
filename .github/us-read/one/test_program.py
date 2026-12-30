"""Invented March public files and two ACS parts. No external test data."""
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

import program as p

YEARS = (2024, 2025, 2026)
CPS_RULES = "not_house not_owned kept same_key weight value loan reference".split()
ACS_RULES = (
    "type people tenure state owned boat weight value first_payment first_flags second_payment "
    "loan_missing left_out kept same_serial no_serial outright_with_loan first_loans first_loan_faults"
).split()
HH = dict(H_HHTYPE=1, H_TENURE=1, H_SEQ=1, HSUP_WGT=2, HPROP_VAL=100000, HPRES_MORT=2,
          H_LIVQRT=1, GESTFIPS=1, HFOODSP=1, H_NUMPER=6, HTOTVAL=50000)
PP = dict(PH_SEQ=1, PERRP=40, A_AGE=65)
ACS = dict(SERIALNO="abc", TYPEHUGQ=1, NP=5, TEN=2, STATE=1, ST=99, WGTP=3, BLD=2,
           VALP=100000, HINCP=50000, ADJINC=1000000, ADJHSG=1000000, FS=1, HHLDRAGEP=65,
           TAXAMT=100, INSP=200, CONP=25, MRGX=3, MRGP="junk", MRGT="junk", MRGI="junk",
           SMX=3, SMP="junk")
FIRST = dict(TEN=1, MRGX=1, MRGP=1000, MRGT=1, MRGI=1)
SECOND = dict(TEN=1, SMX=4, SMP=0)
S = 1 << 64


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows, reverse=False):
    with path.open("w", encoding="utf-8", newline="") as f:
        fields = list(rows[0])
        if reverse:
            fields.reverse()
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(reversed(rows) if reverse else rows)


class Public:
    def __init__(self, root):
        self.root = root
        self.hh = {y: [dict(HH, H_SEQ=f"{i:03d}") for i in range(1, 21)] for y in YEARS}
        self.pp = {y: [dict(PP, PH_SEQ=i) for i in range(1, 21)] for y in YEARS}
        self.acs = [dict(ACS, SERIALNO=f"{i:04d}", TAXAMT=i) for i in range(60)]
        self.runs = 0

    @property
    def homes(self):
        return [h for y in YEARS for h in self.hh[y]]

    def files(self, reverse=False):
        for y in YEARS:
            save(self.root / f"hhpub{y % 100}.csv", self.hh[y], reverse)
            save(self.root / f"pppub{y % 100}.csv", self.pp[y], reverse)
        for i, name in enumerate(("a", "b")):
            save(self.root / f"psam_hus{name}.csv", self.acs[i ^ reverse::2], reverse)

    def run(self, stop=None, bad=None, reverse=False):
        self.files(reverse)
        self.runs += 1
        folder = self.root / str(self.runs)
        folder.mkdir()
        args = self.root, self.root, folder / "homes.csv"
        if stop or bad:
            with pytest.raises(SystemExit) as e:
                p.main(*args)
            msg = str(e.value)
            assert len(msg.splitlines()) == 1
            if bad:
                assert all(word in msg for word in bad), msg
                assert not list(folder.iterdir())
                return
            assert stop in msg
            assert [f.name for f in folder.iterdir()] == ["counts.csv"]
        else:
            p.main(*args)
            assert {f.name for f in folder.iterdir()} == {
                "homes.csv", "places.csv", "counts.csv", "donors.csv", "factors.csv"}
        return folder


@pytest.fixture
def public():
    with TemporaryDirectory() as folder:
        yield Public(Path(folder))


def check_counts(folder, cps=None, acs=None):
    expected = ["rule,2024,2025,2026,together"]
    values = {"kept": (20, 20, 20), **(cps or {})}
    for rule in CPS_RULES:
        nums = values.get(rule, (0, 0, 0))
        expected.append(f"cps_{rule}," + ",".join(map(str, (*nums, sum(nums)))))
    if acs is not None:
        for rule in ACS_RULES:
            expected.append(f"acs_{rule},,,,{acs.get(rule, 0)}")
    assert (folder / "counts.csv").read_bytes() == ("\n".join(expected) + "\n").encode()


def test_five_files(public, capsys):
    out = public.run()
    check_counts(out, acs=dict(owned=60, kept=60))
    assert set(capsys.readouterr().out.splitlines()) == {
        f"{y} {col} 1/1" for y in (2024, 2026) for col in ("value", "income")}
    assert (out / "factors.csv").read_bytes() == (
        b"year,value_numerator,value_denominator,income_numerator,income_denominator\n"
        b"2024,1,1,1,1\n2025,1,1,1,1\n2026,1,1,1,1\n")
    donors = ["serialno,state,loan,mobile,snap,old,size,value,income,weight"]
    donors.extend(f"{i:04d},1,0,0,1,1,5,100000,50000,3" for i in range(60))
    assert (out / "donors.csv").read_bytes() == ("\n".join(donors) + "\n").encode()

    def num(purpose, key):
        data = f"housing|{purpose}|CPS|{key[0]}|{key[1]}|0".encode()
        return int(hashlib.sha256(data).hexdigest()[:16], 16)

    keys = [(y, i) for y in YEARS for i in range(1, 21)]
    orders = [sorted(keys, key=lambda k: num(col + "-order", k)) for col in ("value", "income")]
    homes = ["year,h_seq,value,income,cell,matched_value,matched_income,step,donors,serialno,property_tax,payments,insurance,fees"]
    places = ["year,h_seq,value_p,income_p,cell_homes,cell_donors,cell_weight,cell_donor_weight"]
    for y, i in keys:
        key = (y, i)
        j = num("donor", key) * 60 // S
        homes.append(f"{y},{i},100000,50000,state,100000,50000,1,60,{j:04d},{j},0,200,300")
        vp = 2 * ((orders[0].index(key) + 1) * S - num("value-place", key))
        ip = 2 * ((orders[1].index(key) + 1) * S - num("income-place", key))
        places.append(f"{y},{i},{vp},{ip},60,60,120,180")
    assert (out / "homes.csv").read_bytes() == ("\n".join(homes) + "\n").encode()
    assert (out / "places.csv").read_bytes() == ("\n".join(places) + "\n").encode()


def test_order_independent(public):
    for i, h in enumerate(public.homes):
        h.update(HSUP_WGT=10 + i % 4, HTOTVAL=i * i, HPROP_VAL=i * 2000 + 100, GESTFIPS=1 + i % 7)
    for i, d in enumerate(public.acs):
        d.update(WGTP=i + 1, VALP=800000 - 12000 * i, HINCP=i * 3000 - 5, STATE=i % 4 + 1)
    for d, serial in zip(public.acs, ['a,"x"', "NA", "002", "2", "10", " Z ", "é", "abc.01"]):
        d.update(SERIALNO=serial)
    a, b = public.run(), public.run(reverse=True)
    for path in a.iterdir():
        assert path.read_bytes() == (b / path.name).read_bytes()
    expected = sorted((d["SERIALNO"] for d in public.acs), key=str.encode)
    assert [r["serialno"] for r in read(a / "donors.csv")] == expected
    assert b'"a,""x""",1,' in (a / "donors.csv").read_bytes()


def test_cps_counts(public):
    public.hh[2024].append(dict(HH, H_HHTYPE=" ", H_TENURE="\t", H_SEQ="bad"))
    public.hh[2025].extend([dict(HH, H_SEQ=1), dict(HH, H_SEQ="01", HSUP_WGT=0)])
    public.hh[2026][0].update(HSUP_WGT="\t", HPROP_VAL="", HPRES_MORT=0)
    public.hh[2026][1].update(HSUP_WGT=-1, HPROP_VAL=-1, HPRES_MORT="")
    public.pp[2025].append(dict(PP, PH_SEQ=2, PERRP=41))
    public.pp[2024][0]["PERRP"] = 42
    out = public.run(stop="cps_same_key=3")
    check_counts(out, dict(not_house=(1, 0, 0), not_owned=(1, 0, 0), kept=(20, 22, 20),
                           same_key=(0, 3, 0), weight=(0, 1, 2), value=(0, 0, 2),
                           loan=(0, 0, 2), reference=(1, 1, 0)))


@pytest.mark.parametrize("field,wrong,right,rule", [
    ("H_SEQ", "0002", "001", "same_key"), ("HSUP_WGT", 0, 1, "weight"),
    ("HPROP_VAL", 0, 1, "value"), ("HPRES_MORT", 3, 2, "loan"),
    ("PERRP", " ", 41, "reference"), ("PERRP", 42, 40, "reference"),
])
def test_cps_stop(public, field, wrong, right, rule):
    r = (public.pp if field == "PERRP" else public.hh)[2024][0]
    r[field] = wrong
    count = 2 if rule == "same_key" else 1
    check_counts(public.run(stop=f"cps_{rule}={count}"), {rule: (count, 0, 0)})
    r[field] = right
    public.run()


def test_extra_reference(public):
    public.pp[2026].append(dict(PP, PERRP=41))
    check_counts(public.run(stop="cps_reference=1"), {"reference": (0, 0, 1)})
    public.pp[2026][-1].update(PERRP=39, A_AGE="bad")
    public.run()


def test_acs_counts(public):
    public.acs.extend([
        dict(ACS, TYPEHUGQ=2, NP=0, TEN=3, STATE=57),
        dict(ACS, TYPEHUGQ="", NP=" ", TEN="\t", STATE=" "),
        dict(ACS, **FIRST, BLD=10, WGTP="", VALP=0, SMX=1, SMP=" ", SERIALNO="") |
            dict(MRGP=0, MRGT=" ", MRGI=5),
        dict(ACS, TEN=1, WGTP=-1, VALP="\t"),
        dict(ACS, **FIRST, SMX=4, SMP=0) | dict(MRGP=-1),
        dict(ACS, **FIRST) | dict(MRGT=0),
        dict(ACS, TEN=1, SMX=2, SMP=""),
        dict(ACS, **FIRST, BLD=10) | dict(TEN=2),
        dict(ACS, SERIALNO="0000"), dict(ACS, SERIALNO="0000"), dict(ACS, SERIALNO="a\nb"),
    ])
    out = public.run(stop="acs_same_serial=3")
    check_counts(out, acs=dict(type=2, people=2, tenure=2, state=2, owned=69,
        boat=2, weight=2, value=2, first_payment=2, first_flags=2, second_payment=2,
        loan_missing=1, left_out=6, kept=63, same_serial=3, no_serial=1,
        outright_with_loan=1, first_loans=4, first_loan_faults=3))


@pytest.mark.parametrize("serial", ["", " \t ", "a\nb", "a\tb", "a\rb", "a\x00", "a\x7f", "a\x85", "0001"])
def test_serial_stop(public, serial):
    public.acs[0]["SERIALNO"] = serial
    bad = {"same_serial": 2} if serial == "0001" else {"no_serial": 1}
    out = public.run(stop="acs_" + next(iter(bad)))
    check_counts(out, acs=dict(owned=60, kept=60, **bad))
    public.acs[0]["SERIALNO"] = " 0001 "
    public.run()


@pytest.mark.parametrize("loan", [FIRST, SECOND])
def test_outright_stop(public, loan):
    public.acs[0].update(loan)
    public.acs[0].update(TEN=2, BLD=10)
    out = public.run(stop="acs_outright_with_loan=1")
    check_counts(out, acs=dict(owned=60, boat=1, left_out=1, kept=59,
                               outright_with_loan=1, first_loans=int(loan == FIRST)))
    public.acs[0]["TEN"] = 1
    public.run()


@pytest.mark.parametrize("fault", [dict(MRGP="\t"), dict(MRGP=0), dict(MRGT=3),
                                   dict(MRGI=""), dict(MRGP=-1, MRGT="", MRGI=0)])
def test_first_loan_boundary(public, fault):
    extra = [dict(ACS, **FIRST, SERIALNO=f"a{i}") for i in range(1000)]
    extra[0].update(fault, BLD=10)
    extra[1].update(SMX=1, SMP="")
    extra[-1].update(WGTP=0)
    public.acs.extend(extra[:-1])
    check = dict(boat=1, first_payment=int("MRGP" in fault), first_flags=int("MRGT" in fault or "MRGI" in fault),
                 second_payment=1, first_loan_faults=1, kept=1057)
    check_counts(public.run(stop="acs_first_loan_faults=1 of 999"),
                 acs=dict(check, owned=1059, left_out=2, first_loans=999))
    public.acs.append(extra[-1])
    check_counts(public.run(), acs=dict(check, owned=1060, weight=1, left_out=3, first_loans=1000))


@pytest.mark.parametrize("source,col,bad", [
    ("hhpub24", "H_SEQ", "1.0"), ("hhpub24", "HSUP_WGT", "1.0"),
    ("hhpub24", "HPROP_VAL", "99.5"), ("hhpub24", "GESTFIPS", "1.0"),
    ("hhpub24", "GESTFIPS", "\t"), ("hhpub24", "H_NUMPER", "2.5"),
    ("hhpub24", "H_NUMPER", "NA"), ("hhpub24", "HTOTVAL", "  "),
    ("hhpub24", "HTOTVAL", "12.0"), ("pppub24", "A_AGE", ""),
    ("pppub24", "A_AGE", "65.0"), ("pppub24", "A_AGE", "NA"),
    ("psam_husa", "HHLDRAGEP", "\t"), ("psam_husa", "HHLDRAGEP", "64.5"),
    ("psam_husa", "HINCP", "NA"), ("psam_husa", "HINCP", "1.5"),
    ("psam_husa", "ADJINC", ""), ("psam_husa", "ADJINC", "1.0"),
    ("psam_husa", "STATE", "2.0"), ("psam_husa", "NP", "1.5"),
    ("psam_husa", "VALP", "1.0"), ("psam_husa", "WGTP", "1e2"),
    ("psam_husa", "ADJHSG", "NA"), ("psam_husa", "INSP", "10.0"),
    ("psam_husa", "CONP", "1_2"), ("psam_husa", "TAXAMT", "1.5"),
    ("psam_husa", "MRGP", "1.0"), ("psam_husa", "SMP", "NA"),
])
def test_integer_cells(public, source, col, bad):
    rows = {"hhpub24": public.hh[2024], "pppub24": public.pp[2024], "psam_husa": public.acs}[source]
    for i in (0, 2):
        if col in ("MRGP", "SMP"):
            rows[i].update(FIRST if col == "MRGP" else SECOND)
        rows[i][col] = bad
    public.run(bad=(source + ".csv", col + "=2"))
    rows[0][col] = " 1\t"
    rows[2][col] = "+003"
    public.run()


@pytest.mark.parametrize("cps", [True, False])
def test_missing_age_column(public, cps):
    for r in public.pp[2025] if cps else public.acs:
        del r["A_AGE" if cps else "HHLDRAGEP"]
    public.run(bad=("pppub25.csv", "A_AGE=20") if cps else ("psam_husa.csv", "HHLDRAGEP=30"))


def test_ignored_fields(public):
    public.hh[2024].append(dict(HH, H_TENURE="", H_SEQ=101, HTOTVAL="NA", GESTFIPS="NA", H_NUMPER=""))
    public.pp[2024].append(dict(PP, PH_SEQ=101, A_AGE="3.0"))
    public.pp[2024].append(dict(PP, PERRP=20, A_AGE="NA"))
    public.acs.extend([dict(ACS, TEN=3, HINCP="NA", NP="1.0", STATE="bad"),
                       dict(ACS, STATE=" ", HINCP="", HHLDRAGEP=""),
                       dict(ACS, NP=" ", HINCP="", HHLDRAGEP=""),
                       dict(ACS, BLD=10, HINCP="1.0", HHLDRAGEP="", SERIALNO="")])
    for h in public.homes:
        h.update(HFOODSP="\t", H_LIVQRT="")
    for r in public.acs:
        r.update(FS=" ")
    out = public.run()
    check_counts(out, dict(not_owned=(1, 0, 0)), dict(people=2, state=2, tenure=1, owned=61,
                                                    boat=1, left_out=1, kept=60))
    assert {r["step"] for r in read(out / "homes.csv")} == {"1"}


@pytest.mark.parametrize("liv", [5, 6])
def test_mobile_loan_st(public, liv):
    for h in public.homes:
        h.update(H_LIVQRT=liv, HPRES_MORT=1, GESTFIPS=56, H_NUMPER=7)
    for pp in public.pp.values():
        for r in pp:
            r.update(PERRP=41, A_AGE=64)
    for i, r in enumerate(public.acs):
        r.update(SECOND, SMX=(1, 2, 4)[i % 3], BLD=1, ST=56, HHLDRAGEP=64, NP=8)
        del r["STATE"]
    out = public.run()
    assert {tuple(d[k] for k in "state loan mobile old size".split()) for d in read(out / "donors.csv")} == {
        ("56", "1", "1", "0", "5")}
    assert {(r["step"], r["payments"]) for r in read(out / "homes.csv")} == {("1", "0")}


@pytest.mark.parametrize("year", YEARS)
@pytest.mark.parametrize("fault", ["empty", "zero", "negative"])
def test_year_stops(public, year, fault):
    for h in public.hh[year]:
        h.update(HTOTVAL=0)
    first = public.hh[year][0]
    if fault == "empty":
        for h in public.hh[year]:
            h.update(H_TENURE=2)
        msg = f"{year} has no owned home"
    else:
        first.update(HTOTVAL=-2)
        public.hh[year][1].update(HTOTVAL=2 if fault == "zero" else 1)
        msg = f"{year} weighted income"
    out = public.run(stop=msg)
    assert len(read(out / "counts.csv")) == 27
    first.update(HTOTVAL=1, H_TENURE=1)
    if fault == "empty":
        # Keep the country cell at 50 or more with just one home in this year.
        other = 2025 if year != 2025 else 2026
        for seq in range(21, 30):
            public.hh[other].append(dict(HH, H_SEQ=seq))
            public.pp[other].append(dict(PP, PH_SEQ=seq))
    public.run()


def test_factors_and_large_weights(public):
    # Means by year: 6.5, 3.25, 13 for value, 4, 2, 6 for income.
    for i in range(20):
        for year, value, income, weight in [
            (2024, [5, 7], [-5, 7], [1, 3]), (2025, [3, 4], [2, 2], [3, 1]),
            (2026, [13, 13], [6, 6], [1, 2]),
        ]:
            public.hh[year][i].update(HSUP_WGT=weight[i % 2] * 10**18,
                                      HPROP_VAL=value[i % 2], HTOTVAL=income[i % 2])
    for d in public.acs:
        d.update(WGTP=10**18, HINCP=10**15+1, ADJINC=1500000)
    out = public.run()
    assert (out / "factors.csv").read_text().splitlines()[1:] == ["2024,1,2,1,2", "2025,1,1,1,1", "2026,1,4,1,3"]
    rows = read(out / "homes.csv")
    assert [(r["value"], r["income"]) for r in rows[:2]] == [("2", "-2"), ("4", "4")]
    assert rows[-1]["matched_income"] == "1500000000000002"
    place = read(out / "places.csv")[0]
    assert int(place["cell_weight"]) == 110 * 10**18
    assert int(place["cell_donor_weight"]) == 60 * 10**18


@pytest.mark.parametrize("n,m", [(49, 50), (50, 49), (50, 50)])
def test_state_cell(public, n, m):
    for h in public.homes[n:]:
        h.update(GESTFIPS=2)
    for d in public.acs[m:]:
        d.update(STATE=2)
    out = public.run()
    rows, places = read(out / "homes.csv"), read(out / "places.csv")
    for i, (r, place) in enumerate(zip(rows, places, strict=True)):
        state = i < 50 and n == m == 50
        assert r["cell"] == ("state" if state else "country")
        count = 50 if state else 60
        assert [int(place[k]) for k in ("cell_homes", "cell_donors", "cell_weight", "cell_donor_weight")] == [
            count, count, count * 2, count * 3]


@pytest.mark.parametrize("side", ["homes", "donors"])
def test_country_cell(public, side):
    public.homes[0].update(GESTFIPS=2)
    if side == "homes":
        for h in public.homes[49:]:
            h.update(H_TENURE=2)
    else:
        for d in public.acs[49:]:
            d.update(BLD=10)
    out = public.run(stop="country cell")
    assert len(read(out / "counts.csv")) == 27
    public.homes[49].update(H_TENURE=1)
    public.acs[49].update(BLD=2)
    public.acs.append(dict(ACS, SERIALNO="unused", **FIRST))
    public.run()


def add_mobile(public, homes=60, donors=60, *, state=1, loan=False):
    for i in range(homes):
        year = YEARS[i % 3]
        seq = len(public.hh[year]) + 1
        public.hh[year].append(dict(HH, H_SEQ=seq, GESTFIPS=state, H_LIVQRT=5 + i % 2,
                                    HPRES_MORT=1 if loan else 2))
        public.pp[year].append(dict(PP, PH_SEQ=seq))
    for i in range(donors):
        public.acs.append(dict(ACS, SERIALNO=f"m{state}-{loan}-{i}", STATE=state, BLD=1,
                               **(FIRST if loan else {})))


def test_mobile_without_loan_country(public):
    add_mobile(public, loan=True)
    add_mobile(public)
    add_mobile(public, state=2)
    # The two states exchange positions between CPS and ACS for both amounts.
    for h in public.homes:
        if h["GESTFIPS"] == 2:
            h.update(HPROP_VAL=50000, HTOTVAL=75000)
    for d in public.acs:
        if d["STATE"] == 2:
            d.update(VALP=200000, HINCP=25000)
    out = public.run()
    check_counts(out, dict(kept=(80, 80, 80)), dict(owned=240, kept=240, first_loans=60))
    rows, places = read(out / "homes.csv"), read(out / "places.csv")
    for h, row, place in zip(public.homes, rows, places, strict=True):
        country = h["H_LIVQRT"] in (5, 6) and h["HPRES_MORT"] == 2
        assert row["cell"] == ("country" if country else "state")
        n = 120 if country else 60
        assert [int(place[k]) for k in ("cell_homes", "cell_donors", "cell_weight", "cell_donor_weight")] == [
            n, n, 2 * n, 3 * n]
        if country:
            state_one = h["GESTFIPS"] == 1
            assert (int(place["value_p"]) > 120 * S) == state_one
            assert (int(place["income_p"]) <= 120 * S) == state_one
            assert (row["matched_value"], row["matched_income"]) == (
                ("200000", "25000") if state_one else ("100000", "50000"))


@pytest.mark.parametrize("homes,donors,stops", [
    (0, 1, False), (1, 50, True), (49, 50, True), (50, 49, True), (50, 50, False),
])
def test_mobile_without_loan_limit(public, homes, donors, stops):
    # The state's 60 other outright owners and donors cannot fill this cell.
    add_mobile(public, homes, donors)
    out = public.run(stop="country cell (0, 1) needs 50 homes and 50 donors" if stops else None)
    check_counts(out, dict(kept=tuple(len(public.hh[y]) for y in YEARS)),
                 dict(owned=60 + donors, kept=60 + donors))
    if not stops:
        assert sum(r["cell"] == "country" for r in read(out / "homes.csv")) == homes


def home(**kw):
    defaults = dict(state=1, loan=0, mobile=0, snap=1, old=1, size=3, value=500000,
                    income=130000, weight=1, year=2024, h_seq=1,
                    matched_value=75000, matched_income=40000)
    return p.CPS(**(defaults | kw))


def donor(**kw):
    defaults = dict(state=1, loan=0, mobile=0, snap=1, old=1, size=3, value=75000,
                    income=40000, weight=1, serialno="0", amounts=())
    return p.Donor(**(defaults | kw))


@pytest.mark.parametrize("year", YEARS)
def test_sum_guard_direct(year):
    # The CPS value check normally catches this condition first.
    homes = [home(year=y, value=int(y != year)) for y in YEARS]
    with pytest.raises(p.Stop, match=f"{year} weighted value"):
        p.convert(homes)
    for h in homes:
        h.value = 1
    assert p.convert(homes) == [(y, 1, 1, 1, 1) for y in YEARS]


@pytest.mark.parametrize("h,expected,amount", [
    (1 << 63, 45 * S, 300), (0, 50 * S, 400), (S - 1, 40 * S + 10, 200),
])
def test_section4_example(monkeypatch, h, expected, amount):
    monkeypatch.setattr(p, "number", lambda *args: h)
    homes = [home(value=i, weight=w) for i, w in enumerate([40, 10, 50], 1)]
    donors = [donor(value=100 * i, weight=w) for i, w in enumerate([40, 4, 1, 5, 50], 1)]
    p.rank(homes, donors[::-1], "value", "state")
    assert homes[1].value_p == expected
    assert homes[1].matched_value == amount
    assert homes[1].totals == (3, 5, 100, 100)


def test_tie_fallback(monkeypatch):
    monkeypatch.setattr(p, "number", lambda *args: 0)
    homes = [home(year=2025), home(h_seq=10), home(h_seq=2)]
    donors = [donor(value=i, income=4-i) for i in (3, 1, 2)]
    for col in ("value", "income"):
        p.rank(homes, donors, col, "state")
        assert [getattr(h, "matched_" + col) for h in homes] == [3, 2, 1]


@pytest.mark.parametrize("name,year,seq,expected", [
    ("donor", 2025, 12345, 6423669198256233059),
    ("value-order", 2024, 7, 16157122123327749141),
    ("income-place", 2026, 100001, 9050023242855119269),
])
def test_numbers(name, year, seq, expected):
    assert p.number(name, year, seq) == expected


@pytest.mark.parametrize("mobile,attr,ends", [
    (0, "fine", [100, 200, 300, 400, 600, 800, 1200]),
    (1, "fine", [20, 50, 100, 150, 200, 300, 400, 600, 800, 1200]),
    (0, "coarse", [200, 500]), (1, "coarse", [50, 150, 300]),
    (0, "inc", [50, 120]), (1, "inc", [50, 120]),
])
def test_bands(mobile, attr, ends):
    h = home(mobile=mobile)
    for i, end in enumerate(ends):
        for delta in (0, 1):
            dollars = 1000 * end + delta
            h.bands(dollars, dollars)
            assert getattr(h, attr) == i + delta
    h.bands(1, -1000)
    assert h.inc == 0


@pytest.mark.parametrize("mobile,changes", [
    (0, [{}, dict(size=4), dict(old=0), dict(value=150000), dict(value=150000, income=60000),
         dict(value=300000), dict(snap=0), dict(state=2)]),
    (1, [{}, dict(size=4), dict(old=0), dict(income=60000), dict(snap=0),
         dict(snap=0, income=60000), dict(value=140000), dict(state=2),
         dict(value=300000), dict(state=2, value=300000)]),
])
def test_all_steps(mobile, changes):
    threshold = 5 if mobile else 10
    h = home(mobile=mobile)
    other = [donor(mobile=1-mobile), donor(mobile=mobile, loan=1)] * 10
    for i, change in enumerate(changes, 1):
        n = 1 if i == len(changes) else threshold
        ds = [donor(mobile=mobile, serialno=str(j), **change) for j in range(n)]
        p.draw([h], other + ds)
        assert (h.step, h.donors) == (i, n)
        assert h.donor in ds
    p.draw([h], [donor(mobile=mobile)] * (threshold - 1))
    assert (h.step, h.donors) == (len(changes), threshold - 1)
    with pytest.raises(p.Stop, match="no donor in the last step"):
        p.draw([h], other)


@pytest.mark.parametrize("draw,expected", [(0, "001"), (S//4, "01"), (S//2, "10"), (S-1, "2")])
def test_draw_boundary(public, monkeypatch, draw, expected):
    for d, sn, weight in zip(public.acs, ("2", "001", "10", "01"), (1, 2, 3, 2)):
        d.update(SERIALNO=sn, WGTP=weight)
    public.acs = public.acs[:4]
    public.files()
    ds = p.acs_homes(public.root, [])
    monkeypatch.setattr(p, "number", lambda *args: draw)
    homes = [home(), home(h_seq=2)]
    p.draw(homes, ds)
    assert [h.donor.serialno for h in homes] == [expected, expected]


@pytest.mark.parametrize("n,answer", [(5, 2), (7, 4), (-5, -2), (-7, -4)])
def test_halves(n, answer):
    assert p.even(n, 2) == answer


def test_amounts(public):
    # Insurance is 1.5. Subtracting it after rounding would give 1 instead of 2.
    values = [
        (FIRST | dict(MRGX=2, MRGP=1, INSP=6, TAXAMT=0, CONP=1, ADJHSG=250000), (0, 2, 2, 3)),
        (FIRST | SECOND | dict(TAXAMT=15000, SMP=25), (15000, 300, 200, 300)),
        (FIRST | dict(MRGT=2, MRGI=2, TAXAMT=42), (42, 12000, 200, 300)),
        (FIRST | dict(MRGT=1, MRGI=1, TAXAMT=42), (42, 11758, 200, 300)),
        (dict(TAXAMT=" ", INSP="\t", CONP=""), (0, 0, 0, 0)),
        (dict(ADJHSG="", TAXAMT=55), (55, 0, 0, 0)),
        (SECOND | dict(SMP=50, TAXAMT=55), (55, 600, 200, 300)),
        (FIRST | SECOND | dict(MRGP=1, SMP=1, TAXAMT=0, INSP=0, ADJHSG=125000), (0, 3, 0, 38)),
    ]
    public.acs = [ACS | fields | dict(SERIALNO=str(i), HINCP=-5-i, ADJINC=500000)
                  for i, (fields, _) in enumerate(values)]
    public.files()
    ds = p.acs_homes(public.root, [])
    assert [d.amounts for d in ds] == [expected for _, expected in values]
    assert [d.income for d in ds] == [-2, -3, -4, -4, -4, -5, -6, -6]


def test_different_ranks(public):
    # Equal CPS weights, equal donor weights and equal population counts make
    # the donor index the zero-based rank, for every possible place number.
    for i, h in enumerate(public.homes):
        h.update(HPROP_VAL=(i % 20 + 1) * (i // 20 + 1),
                 HTOTVAL=(20 - i % 20) * (3 - i // 20))
    for i, d in enumerate(public.acs):
        d.update(VALP=(60 - i) * 10000, HINCP=(i - 10) * 5000)
    rows = read(public.run() / "homes.csv")
    assert [int(r["value"]) for r in rows] == list(range(2, 41, 2)) * 3
    assert [int(r["income"]) for r in rows] == list(range(40, 1, -2)) * 3
    for col, start, step in [("value", 10000, 10000), ("income", -50000, 5000)]:
        ordered = sorted(rows, key=lambda r: (
            int(r[col]), p.number(col + "-order", int(r["year"]), int(r["h_seq"]))))
        assert [int(r["matched_" + col]) for r in ordered] == [start + step * i for i in range(60)]

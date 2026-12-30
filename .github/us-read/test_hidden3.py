"""Invented ACS and CPS data only. No external files or network access."""
import json
from fractions import Fraction
from hashlib import sha256

import numpy as np
import pandas as pd
import pytest

import hidden3 as testbed
import survey_errors as survey
import truth


def _acs_record(**changes):
    base = dict(
        SERIALNO="001", TYPEHUGQ=1, NP=6, TEN=1, STATE="06", BLD="01",
        WGTP=17, VALP=20000, MRGX=1, MRGP=100, MRGT=1, MRGI=1,
        SMX=3, SMP="ignored", FS=1, HHLDRAGEP=65, HINCP=100001,
        ADJINC=500000, TAXAMT=201, INSP=45, CONP=3, ADJHSG=1125000,
    )
    return {**base, **changes}


@pytest.mark.parametrize("changes,expected", [
    ({}, (201, 1098, 51, 40)),
    (dict(MRGX=2, MRGT=2, MRGI=2), (201, 1350, 51, 40)),
    (dict(MRGT=2), (201, 1299, 51, 40)),
    (dict(MRGI=2), (201, 1149, 51, 40)),
    (dict(MRGX=3, MRGP="ignored", SMX=4, SMP=5), (201, 68, 51, 40)),
    (dict(MRGX=3, SMX=2, SMP=0), (201, 0, 51, 40)),
    (dict(MRGP=1, SMX=1, SMP=1), (201, 14, 51, 40)),  # floor first before adding second
    (dict(MRGP=1, ADJHSG=500000, TAXAMT=1, INSP=1), (1, 4, 0, 18)),
    (dict(INSP="\t", TAXAMT=" ", CONP=""), (0, 1350, 0, 0)),
    (dict(ADJHSG=" \t"), (201, 0, 0, 0)),
    (dict(TEN=2, MRGX=3, MRGP="ignored", SMP="x"), (201, 0, 51, 40)),
])
def test_truth_annual_costs(changes, expected):
    result = truth.annual_costs(pd.DataFrame([_acs_record(**changes)]))
    assert tuple(result.loc[0, ["property_tax", "payments", "insurance", "fees"]]) == expected


def test_truth_eligibility_and_bands(tmp_path):
    pd.DataFrame([
        _acs_record(SERIALNO="NA", ST=72, MRGX=3, MRGP="x", SMX=1, SMP=0),
        _acs_record(MRGX=3, SMX=1, SMP="  "),
        _acs_record(WGTP=0, HHLDRAGEP=""),
        _acs_record(BLD=10, HINCP="x"),
        _acs_record(MRGX=3),
    ]).to_csv(tmp_path / "psam_husa.csv", index=False)
    other = _acs_record(TEN=2, MRGX=3, BLD=2, VALP=100001, HINCP=-3)
    other["ST"] = other.pop("STATE")
    pd.DataFrame([other]).to_csv(tmp_path / "psam_husb.csv", index=False)
    homes = truth.read_acs(tmp_path)
    assert homes.SERIALNO.tolist() == ["001", "NA"]
    assert homes.seq.tolist() == [0, 1]
    assert homes.income.tolist() == [-2, 50000]
    assert homes.fine.tolist() == [1, 0]
    assert homes.inc.tolist() == [0, 0]
    assert homes.payments.tolist() == [0, 0]
    assert homes.state.tolist() == [6, 6]
    assert homes["size"].tolist() == [5, 5]


@pytest.mark.parametrize("bad,field", [
    (dict(HINCP="1.0"), "HINCP"), (dict(HHLDRAGEP=""), "HHLDRAGEP"),
    (dict(SERIALNO=" "), "SERIALNO"), (dict(SERIALNO="ab\ncd"), "SERIALNO"),
    (dict(TEN=2, BLD=10), "outright"),
])
def test_truth_bad_source(tmp_path, bad, field):
    pd.DataFrame([_acs_record(**bad)]).to_csv(tmp_path / "psam_husa.csv", index=False)
    with pytest.raises(ValueError, match=field):
        truth.read_acs(tmp_path)


def test_truth_first_loan_fault_rate_across_files(tmp_path):
    pd.DataFrame([_acs_record(MRGT="", MRGP=-1, BLD=10)]).to_csv(
        tmp_path / "psam_husa.csv", index=False
    )
    good = pd.DataFrame([_acs_record(SERIALNO=str(n)) for n in range(999)])
    good.to_csv(tmp_path / "psam_husb.csv", index=False)
    assert len(truth.read_acs(tmp_path)) == 999
    good.iloc[1:].to_csv(tmp_path / "psam_husb.csv", index=False)
    with pytest.raises(ValueError, match="faults 1 of 999"):
        truth.read_acs(tmp_path)


def survey_files(folder):
    # Both endpoints repeat in mobile homes. Neither repeats in other homes.
    households = []
    for i in range(40):
        mobile = i < 20
        households.append(dict(
            H_SEQ=i, H_HHTYPE=1, H_TENURE=1, H_NUMPER=2, H_LIVQRT=5 if mobile else 1,
            HPRES_MORT=1 if (i % 4 == 1 or not mobile) else 2, GESTFIPS=1 if mobile else 2,
            HSUP_WGT=3 if i % 4 == 0 else 1,
            HPROP_VAL=(10_000, 50_000, 100_000, 100_000)[i % 4] if mobile else 330_000 + i,
            HTOTVAL=(55_000, 75_000, 95_000, 95_000)[i % 4] if mobile else 75_000 + i,
        ))
    households.append(dict(H_SEQ=40, H_HHTYPE=1, H_TENURE=2, H_NUMPER="x"))
    persons = [dict(PH_SEQ=i, PERRP=40 + i % 2, A_AGE=55 if i < 40 else "") for i in range(41)]
    for y in (24, 25, 26):
        pd.DataFrame(households, dtype=object).to_csv(folder / f"hhpub{y}.csv", index=False)
        pd.DataFrame(persons).to_csv(folder / f"pppub{y}.csv", index=False)
    seq = np.arange(256)
    return pd.DataFrame(dict(seq=seq, year=2024, loan=seq % 2, w=1, mobile=(seq < 128).astype(int),
                             state=np.where(seq < 128, 1, 2), value=np.where(seq % 4 < 2, 12_345, 299_999),
                             income=np.where(seq % 4 < 2, 56_789, 121_345)))


def test_survey_table_and_answers(tmp_path):
    frame = survey_files(tmp_path)
    frame.loc[127, "state"] = 3  # national same-kind fallback
    table = json.loads(json.dumps(survey.calibrate(tmp_path, frame)))
    cells = {(c["state"], c["mobile"]): c for c in table["cells"]}
    assert cells[None, 1]["fallback_states"] == [3]
    mobile = cells[1, 1]
    assert mobile["cps_homes"] == 60 and mobile["cps_year_weights"] == [30, 30, 30]
    assert mobile["value"]["cps_multiple_weights"] == [90, 90, 90, 45, 30]
    assert mobile["value"]["topcodes"][0] == dict(cap=100_000, homes=10, weight=10)
    assert mobile["income"]["topcodes"][1]["cap"] == 95_000
    assert cells[2, 0]["value"]["topcodes"] == [None] * 3
    assert mobile["cps_loan_share"] == "1/6" and mobile["acs_loan_share"] == "63/127"
    assert Fraction(mobile["hide_loan"]) == 1 - Fraction(1, 6) / Fraction(63, 127)
    assert cells[2, 0]["hide_loan"] == "0"
    got = survey.answer(frame, table, 2)
    pd.testing.assert_frame_equal(got, survey.answer(frame.iloc[::-1], table, 2).iloc[::-1])
    pd.testing.assert_frame_equal(got[128:], frame[128:])
    assert set(got.value[:128]) == {10_000, 100_000}
    assert set(got.income[:128]) == {55_000, 95_000}
    for i in range(128):
        digest = sha256(f"housing|hidden-answer|CPS|2024|{i}|11".encode()).digest()
        u = Fraction(int.from_bytes(digest[:8], "big"), 2**64)
        rate = Fraction(cells[None if i == 127 else 1, 1]["hide_loan"])
        assert got.loan[i] == (i % 2 and u >= rate)
    assert (frame.loan == frame.seq % 2).all()


@pytest.mark.parametrize(("field", "value"), [("A_AGE", " "), ("A_AGE", "64.0"), ("PERRP", "42")])
def test_survey_references(tmp_path, field, value):
    acs = survey_files(tmp_path)
    path = tmp_path / "pppub25.csv"
    p = pd.read_csv(path, dtype=str)
    p.loc[1, field] = value
    p.to_csv(path, index=False)
    with pytest.raises(ValueError, match="A_AGE|reference"):
        survey.calibrate(tmp_path, acs)


def test_survey_nominal_dollars(tmp_path):
    acs = survey_files(tmp_path)
    path = tmp_path / "hhpub24.csv"
    h = pd.read_csv(path, dtype=str)
    h.loc[:39, "HPROP_VAL"] = (2 * h.loc[:39, "HPROP_VAL"].astype(int)).astype(str)
    h.to_csv(path, index=False)
    table = survey.calibrate(tmp_path, acs)
    assert table["factors"]["value"] == ["1/2", "1", "1"]
    country = next(c for c in table["cells"] if c["state"] is None and c["mobile"] == 1)
    assert country["value"]["topcodes"][0]["cap"] == 200_000
    assert survey.answer(acs, table, 0).value[:128].max() == 100_000
    x = np.array([-5, -3, 3, 5], dtype=np.int64)
    assert survey._scale(x, Fraction(1, 2)).tolist() == [-2, -2, 2, 2]


def invented(folder, n=12000):
    """Eight equally frequent borrower/kind/income groups with separable costs.

    High and low reports preserve order but both wind up in the lowest true
    bands without ranks. CPS loan shares agree with ACS by construction.
    """
    i = np.arange(n)
    loan, mobile, high = i % 2, (i // 2) % 2, (i // 4) % 2
    frame = pd.DataFrame(dict(
        SERIALNO=[f"private{x:07}" for x in i], TYPEHUGQ=1, NP=2, TEN=2-loan,
        STATE=1, BLD=2-mobile, WGTP=2,
        VALP=np.where(mobile, 10000 + 90000*high, 50000 + 450000*high),
        MRGX=np.where(loan, 1, 3), MRGP=300 + 500*high, MRGT=2, MRGI=2,
        SMX=3, SMP="", FS=1, HHLDRAGEP=66,
        HINCP=20000 + 140000*high, ADJINC=1000000,
        TAXAMT=800 + 1200*high, INSP=200 + 200*high,
        CONP=(1-mobile)*(25 + 50*high), ADJHSG=1000000))
    frame.iloc[::-1].to_csv(folder / "psam_husa.csv", index=False)
    j = np.arange(96)
    for y in (24, 25, 26):
        m = mobile[j]
        pd.DataFrame(dict(
            H_SEQ=j, H_HHTYPE=1, H_TENURE=1, H_NUMPER=2, H_LIVQRT=1+4*m,
            HPRES_MORT=2-loan[j], GESTFIPS=1, HSUP_WGT=3,
            HPROP_VAL=np.where(m, 10000 + 8000*high[j], 50000 + 40000*high[j]),
            HTOTVAL=20000 + 25000*high[j]
        )).to_csv(folder / f"hhpub{y}.csv", index=False)
        pd.DataFrame(dict(PH_SEQ=j, PERRP=40, A_AGE=66)).to_csv(folder / f"pppub{y}.csv", index=False)


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    folder = tmp_path_factory.mktemp("surveys")
    invented(folder)
    return testbed.prepare(folder, folder)


@pytest.fixture(scope="module")
def outcome(experiment):
    # Keep the small fixture's band comparisons. Test the production 500
    # boundary separately below.
    splits = [testbed.one_split(experiment, i) for i in testbed.SPLITS]
    result = testbed.combine(splits, experiment.survey, minimum=100)
    return json.loads(json.dumps(result, allow_nan=False))


def test_perfect_and_original_groups(experiment):
    h = experiment.homes
    parts = [testbed.measure(h, h, h[testbed.COSTS].to_numpy(), 0, {})] * 5
    rows = testbed.comparisons(parts, "plain")
    assert set(testbed.LIMITS) <= {r["level"] for r in rows}
    assert all(r["holds"] and r["error"] == "0" for r in rows)
    assert not testbed.misses(rows)


@pytest.mark.parametrize("fault,cost", zip(testbed.FAULTS, [
    "property_tax", "fees", "fees", "insurance", "fees"
]))
def test_broken_detected(outcome, fault, cost):
    assert outcome["caught"][fault]
    bad = testbed.misses(outcome["faults"][fault])
    assert any(r["cost"] == cost for r in bad)
    if fault == "$1 mobile fees":
        assert any(r["cost"] == "fees" and r["limit"] == 0 and r["error"] is None for r in bad)
    # There must be a failure that the unbroken match did not have.
    baseline = {testbed.label(r) for r in outcome["present"][testbed.TOGETHER] if r["holds"]}
    assert any(testbed.label(r) in baseline for r in bad)


def test_aggregate_file_and_report(outcome, capsys):
    assert set(outcome["present"]) == set(outcome["repair"]) == set(testbed.CASES)
    for arm in ("present", "repair", "faults"):
        for rows in outcome[arm].values():
            assert rows
            for r in rows:
                parts = r["splits"]
                assert [s["split"] for s in parts] == list(range(5))
                assert all({"true", "drawn", "weight", "homes"} <= s.keys() for s in parts)
                if r["holds"] is None:
                    continue
                assert sum(s["homes"] for s in parts) >= outcome["minimum_mean_homes"] * 5
                if r["unit"] == "points":
                    e = sum(Fraction(s["drawn_share"]) - Fraction(s["true_share"]) for s in parts) / 5
                elif any(s["true"] == 0 and s["drawn"] for s in parts):
                    assert not r["holds"]
                    continue
                else:
                    e = sum(Fraction(s["drawn"]-s["true"], s["true"] or 1) for s in parts) / 5
                assert Fraction(r["error"]) == e
                assert r["holds"] == (abs(e)*100 <= r["limit"])
    testbed.report(outcome)
    text = capsys.readouterr().out
    assert "5/5 broken matches caught" in text.splitlines()[0]
    assert text.index("CAUSE |") < text.index("REPAIR |")
    assert "private" not in text + json.dumps(outcome)


@pytest.mark.parametrize("limit", [3, 5, 10, 15])
@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_limits(limit, sign):
    p = dict(true=10_000, drawn=10_000 + sign * 100 * limit)
    assert testbed.evaluate([p]*5, limit)["holds"]
    assert not testbed.evaluate([p]*4 + [dict(p, drawn=p["drawn"]+sign)], limit)["holds"]


@pytest.mark.parametrize("limit", [1, 2])
def test_exact_points(limit):
    p = dict(true_share="1/5", drawn_share=f"{20+limit}/100")
    assert testbed.evaluate([p]*5, limit, True)["holds"]
    assert not testbed.evaluate([p]*4 + [dict(p, drawn_share=f"{2001+limit*100}/10000")], limit, True)["holds"]


def test_zeros_and_mean_of_split_errors():
    good = dict(true=0, drawn=0)
    assert testbed.evaluate([good]*5, 3)["holds"]
    assert not testbed.evaluate([good]*4 + [dict(true=0, drawn=1)], 15)["holds"]
    parts = [dict(true=1000, drawn=1000)]*4 + [dict(true=1, drawn=2)]
    assert testbed.evaluate(parts, 15) == dict(error="1/5", holds=False)


def test_threshold_by_average():
    def part(n):
        return {("kind", "mobile outright", "insurance"): dict(homes=n, weight=3000, true=30, drawn=31)}
    assert testbed.comparisons([part(499)]*4 + [part(504)], "plain")
    assert not testbed.comparisons([part(499)]*4 + [part(503)], "plain")


def test_weighted_median_is_of_ratios():
    assert testbed.weighted_median(np.array([10, 1, 20]), np.array([20, 5, 1000]),
                                   np.array([2, 1, 1])) == "1/5"


def test_loans_and_full_loss(experiment, outcome):
    def payments(case):
        return next(r for r in outcome["present"][case] if r["level"] == "country" and r["cost"] == "payments")
    chance, cheap = map(payments, [testbed.CHANCE, testbed.CHEAP])
    for i, (a, b) in enumerate(zip(chance["splits"], cheap["splits"])):
        assert a["hidden"]["homes"] == b["hidden"]["homes"] > 0
        assert a["borrowers"] == dict(a["borrowers"], drawn=a["drawn"], true=a["true"]+a["hidden"]["true"])
        idx = testbed.partition(experiment.homes.seq.to_numpy(), i)[0]
        h = experiment.homes.iloc[idx]
        c = testbed.said(h, testbed.CHEAP, experiment, i)
        assert (h.value[h.loan != c.loan] < experiment.median).all()
        assert a["borrowers"]["true"] == b["borrowers"]["true"] == payments("plain")["splits"][i]["true"]
    assert Fraction(chance["all_borrowers"]) == (
        Fraction(chance["hidden_loss"]) + Fraction(chance["reported_contribution"]))
    assert Fraction(chance["hidden_loss"]) < 0
    for case in (testbed.CHANCE, testbed.CHEAP):
        true_groups = lambda c: [(testbed.label(r), r["splits"]) for r in outcome["present"][c]
                                 if r["cost"] == "insurance"]
        assert [[(s["homes"], s["true"]) for s in parts] for _, parts in true_groups(case)] == [
            [(s["homes"], s["true"]) for s in parts] for _, parts in true_groups("plain")]


def test_disjoint_samples(experiment, outcome):
    for split in testbed.SPLITS:
        seq = experiment.homes.seq.to_numpy()
        hidden, rest, donors, peers = testbed.partition(seq, split)
        assert not np.intersect1d(donors, peers).size
        assert not np.intersect1d(rest, hidden).size
        assert len(donors) - len(peers) in (0, 1)
        np.testing.assert_array_equal(np.union1d(donors, peers), rest)
    for case in testbed.CASES:
        rows = outcome["cause"][case]
        assert {r["arm"] for r in rows} == {a[0] for a in testbed.CAUSE_ARMS}
        for r in rows:
            m = r["movement"]
            assert m["all"]["homes"] == sum(m["all"]["steps"]) == m["moved"]["homes"] + m["stayed"]["homes"]
            if r["arm"].startswith("country"):
                assert not m["all"]["state_homes"]



def test_equal_loan_counts_on_source(experiment):
    h = experiment.homes
    for split in testbed.SPLITS:
        chance = testbed.said(h, testbed.CHANCE, experiment, split)
        cheap = testbed.said(h, testbed.CHEAP, experiment, split)
        assert (h.loan != chance.loan).sum() == (h.loan != cheap.loan).sum() > 0
        assert (h.value[h.loan != cheap.loan] < experiment.median).all()


def test_actual_rankers_and_donors(experiment, monkeypatch):
    """Inspect the data passed into the rank calculation, including geography."""
    data = experiment
    h = data.homes
    hidden, _, donors, peers = testbed.partition(h.seq.to_numpy(), 0)
    independent = h.iloc[peers]
    eligible = donors[testbed.mobile_outright(h)[donors]]
    truth_set = h.iloc[hidden].reset_index(drop=True)
    real = testbed.insert_ranks
    sizes = set()

    def checked(targets, helpers, pool, n, split, new_ties=False):
        assert not set(helpers.seq).intersection(pool.seq)
        assert not set(targets.seq).intersection(pool.seq)
        assert not set(targets.seq).intersection(helpers.seq)
        sizes.add(n)
        return real(targets, helpers, pool, n, split, new_ties)

    monkeypatch.setattr(testbed, "insert_ranks", checked)
    result = testbed.cause(data, truth_set, truth_set[testbed.FEATURES],
                           independent[testbed.FEATURES], eligible, "plain", 0)
    assert sizes == {50, 200, 1000}
    for size in sizes:
        state = result[f"state1000/{size}"]["all"]
        assert sum(x["state_homes"] for x in state.values()) == sum(x["homes"] for x in state.values()) > 0


def test_insert_ranks_and_geography(experiment):
    # With one target, inserting it among 49 peers is exactly a Sheet rank.
    a = experiment.homes
    m = a.loc[testbed.mobile_outright(a), testbed.FEATURES].reset_index(drop=True).copy()
    m["w"] = m.seq % 13 + 1
    target, peers, donors = m.iloc[:1], m.iloc[1:50], m.iloc[50:150].reset_index(drop=True)
    expected = testbed.match.rank(m.iloc[:50], donors, "value", np.zeros(50, bool), 2)
    actual = testbed.insert_ranks(target, peers, donors, 50, 2)
    assert actual[0] == expected[0]
    # A 200-home state changes eligibility only for the geography comparison.
    peer = m.iloc[1:1251].copy()
    pool = m.iloc[1251:2501].copy()
    for rows in (peer, pool):
        rows["state"] = np.where(np.arange(len(rows)) < 200, 1, 2)
    for size in (50, 200, 1000):
        values, own = testbed.controlled_values(target, peer, pool, 1000, size, 0)
        assert not own.any()
        assert values[0] == testbed.insert_ranks(target, peer, pool, size, 0)[0]
    assert testbed.controlled_values(target, peer, pool, 200, 200, 0)[1].all()


def test_repair_only_changes_reported_outright_mobile_ranks(experiment, monkeypatch):
    h = experiment.homes
    idx, back, *_ = testbed.partition(h.seq.to_numpy(), 0)
    c, pool = [h.iloc[rows][testbed.FEATURES].reset_index(drop=True) for rows in (idx, back)]
    segments = []
    real = testbed.ranks

    def inspect_geo(frame, donor, split, country=False):
        if country:
            assert testbed.mobile_outright(frame).all() and testbed.mobile_outright(donor).all()
            segments.append(len(frame))
        return real(frame, donor, split, country)

    monkeypatch.setattr(testbed, "ranks", inspect_geo)
    result = testbed.main_draws({testbed.TOGETHER: c}, pool, 0)
    assert segments == [testbed.mobile_outright(c).sum()]
    own = testbed.match.cells(c, pool)
    v, i = [testbed.match.rank(c, pool, field, own, 0) for field in ("value", "income")]
    step, _, take = testbed.match.draw(c, pool, v, i, 0)
    np.testing.assert_array_equal(result[testbed.TOGETHER][0], step)
    np.testing.assert_array_equal(result[testbed.TOGETHER][1], take)



def test_single_hidden_loan_is_not_published():
    p = dict(homes=750, weight=900, true=1000, drawn=1010,
             borrowers=dict(homes=751, weight=915, true=1110, drawn=1010),
             hidden=dict(homes=1, weight=15, true=110, drawn=0))
    rows = testbed.comparisons([{("country", "US", "payments"): p}] * 5, "plain")
    s = rows[0]["splits"][0]
    assert s["hidden"] == {"homes": 1}
    assert s["borrowers"] == {"homes": 751}
    assert (s["true"], s["drawn"]) == (1000, 1010)
    assert rows[0]["hidden_dollars"] == 550


def test_mixed_numeric_and_blank_cost_inputs():
    frame = pd.DataFrame([_acs_record(MRGP=100), _acs_record(TEN=2, MRGX=3, MRGP=None)])
    assert truth.annual_costs(frame).payments.tolist() == [1098, 0]


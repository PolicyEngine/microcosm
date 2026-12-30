"""Exercise the eight-run file contract and planted failures on three invented states without an engine."""
from copy import deepcopy
from dataclasses import replace
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import assemble
import results
from common import (ACS, ARMS, CHECKS, DONOR, ENGINE, SHA, SURFACE_RUN, Layout, digest,
                    read_json, saves, sha, start_weights, write_json)
from districts import EITC, FEED_SHA, ROLES, SOI, comparisons
from draw import aggregate, choose, draw, nearest, table, tie
from judge import LIMITS, judge, print_report
from make_yml import workflow
from results import finish, load_runs
from solve import describe, district_operator, sources
from targets import ANNUAL, GROWTH, objective, relevel, yardstick

STATES = (1, 2, 4)
OFFICIAL = {"families": {1: 10., 2: .9, 4: 1.}, "dollars": {1: 500., 2: 900., 4: 1250.}}
DISTS = [101, 102, 200, 400]


@pytest.fixture
def folder():
    with TemporaryDirectory(dir=Path(__file__).parent) as root:
        yield Path(root)


@pytest.fixture
def small(monkeypatch):
    """Four invented districts of a few homes. The real limit of 15 effective homes has a test of its own."""
    monkeypatch.setattr(results, "FLOORS", (.25, 1.))


def survey():
    h = pd.DataFrame(dict(
        household_id=np.arange(100, 112), pos=np.arange(12), state_fips=np.repeat(STATES, 4),
        congressional_district_geoid=np.repeat(DISTS, [2, 2, 4, 4]),
        household_spine=([DONOR] + [ACS] * 3) * 2 + [ACS] * 4,
        household_source_id=[10, 11, 11, *range(13, 22)],
        household_support_clone_index=[0, 0, 1] + [0] * 9,
        w0=np.ones(12), w_end=np.arange(1., 13.) / 6.5, size=np.full(12, 6),
    ))
    # Home 108 has two units.
    i = [*range(9), 8, 9, 10, 11]
    u = h.iloc[i].reset_index(drop=True).rename(columns={
        "state_fips": "state", "household_spine": "spine",
        "household_source_id": "home_source", "household_support_clone_index": "home_clone",
    })[["household_id", "state", "spine", "home_source", "home_clone"]]
    u["spm_unit_id"] = np.arange(13)
    u["published_weight"] = h.w_end.to_numpy()[i]
    u["source"] = [30, 31, 31, *range(33, 43)]
    u["clone"] = u.home_clone
    u["key"] = ["" if s == DONOR else f"acs:{a}:{b}" for s, a, b in zip(u.spine, u.source, u.clone)]
    u["share"] = [.5, .5, .5, 0, 1, .5, 1, 1, .25, .5, .5, .5, .25]
    u["old"] = u.index.isin([0, 3, 5, 7, 8, 9, 11])
    u["payable"] = (u.index + 1) * 120 * u.share
    u["paid"] = u.payable * u.old
    u["pap"] = u.index.isin([5, 6, 8])
    u["no"] = u.index.isin([1, 2, 7, 9, 11, 12])
    u["income"] = [0., 50, 50, 100, 0, 70, 40, -50, 100, 100, 10, 10, -10]
    return h, u


def records():
    result = []

    def add(family, state, measure, name, district=0, role="", value=100.):
        factor = ANNUAL if measure in GROWTH and measure.endswith("_amount") else 1.
        m = dict(ledger_geography_level="congressional_district" if district else "state",
                 state_fips=str(state), source_measure_id=measure, target_role=role, aging_factor=str(factor))
        if district:
            m["congressional_district_geoid"] = str(district)
        result.append(dict(name=name, family=family, target=value * factor, loss_weight=3.0,
                           metadata=m))
    for s in STATES:
        for (family, role), kind in ROLES.items():
            suffix = {"snap": "total_benefits", "snap_households": "average_monthly_households"}.get(kind, role)
            add(family, s, role, f"{family}.{s}.{suffix}", role=role)
        for measure in [*SOI, *GROWTH, *EITC]:
            add("irs_soi", s, measure, f"irs.state_broad.{s}.all.{measure}")
    for d in DISTS[:2]:
        for kind in GROWTH:
            add("irs_soi", 1, kind, f"irs.cd.{d}.{kind}", district=d, value=50.)
    add("pop", 1, "pop", "pop_state_01")
    result.insert(1, result.pop())
    return result


L = Layout(homes=12, size=2, units=13, states=STATES, rows=len(records()), districts=4)


def district_rows(rows):
    specs = [SimpleNamespace(name=r["name"], value=r["target"], metadata=r["metadata"])
             for r in rows if r["family"] == "irs_soi"]
    for d in DISTS[:2]:
        for m in ("adjusted_gross_income", "income_tax_liability_amount", *EITC):
            meta = dict(source_measure_id=m, state_fips="1", congressional_district_geoid=str(d),
                        ledger_geography_level="congressional_district", cross_grain_parent=f"irs.state_broad.1.all.{m}")
            specs.append(SimpleNamespace(name=f"{m}.{d}", metadata=meta, value=50.))
    return comparisons(rows, DISTS, specs)


def test_draw(folder):
    h, u = survey()
    h.to_parquet(folder / "homes.parquet")
    write_json(folder / "rows.json", records())
    sparse.save_npz(folder / "matrix.npz", sparse.eye(L.rows, L.homes))
    for low in L.lows:
        u[u.household_id.isin(h.household_id.iloc[low:low + 2])].to_parquet(folder / f"units-{low:07d}.parquet")
    out = folder / "draw"
    draw(folder, folder, out, folder, OFFICIAL, L)
    flags = pd.concat([pd.read_parquet(p) for p in sorted(out.glob("flags-*.parquet"))], ignore_index=True)
    assert np.array_equal(flags.spm_unit_id, u.spm_unit_id)
    assert flags.new.iloc[:5].tolist() == [True, True, True, True, False] and not flags.new.iloc[7]
    # Two units reported cash assistance in state 2. Which one gets it is random, not a matter of income.
    first = 5 if tie(u.key[5]) < tie(u.key[6]) else 6
    assert flags.new.iloc[first] and not flags.new.iloc[11 - first]
    assert flags.new.iloc[8] and not flags.new.iloc[9] and flags.new.iloc[12]
    assert flags.new.iloc[10] == (tie(u.key[10]) < tie(u.key[11])) and flags.new.iloc[10] != flags.new.iloc[11]
    doc = read_json(folder / "draw.json")
    assert doc["1"]["short"] and doc["1"]["donor_families"] == .5
    assert doc["1"]["drawn_families"] == 1.5 and doc["1"]["no"] == 1
    assert doc["2"]["pap"] == u.share[first] and doc["2"]["no"] == 0 and doc["2"]["payable_pap"] == 1.5
    assert doc["4"]["drawn_families"] == 1 and doc["4"]["pap"] == .25
    cash = pd.read_parquet(out / "cash.parquet")
    assert cash.old_families.iloc[8] == .75 and cash.new_families.iloc[8] == .25
    assert cash.old_dollars.iloc[8] == u.paid.iloc[8:10].sum()
    shuffled = u.sample(frac=1, random_state=7)
    got, _ = choose(h, shuffled, OFFICIAL, L)
    np.testing.assert_array_equal(got, flags.new.iloc[shuffled.index])


@pytest.mark.parametrize("column,value", [("paid", 77.), ("state", 4), ("share", .13),
                                          ("spm_unit_id", 2), ("pap", True), ("key", ""), ("key", "acs:31:1"),
                                          ("income", np.inf)])
def test_draw_faults(column, value):
    h, u = survey()
    u.loc[1, column] = value
    with pytest.raises(AssertionError):
        choose(h, u, OFFICIAL, L)


def test_families_without_a_paid_month_follow_the_full_rate():
    """As in the build: they change no dollar now, but the flag stays in the file."""
    h, u = survey()
    u.loc[5:6, ["share", "payable"]] = 0.
    u["paid"] = u.payable * u.old
    seen = set()
    for goal in (.1, .5, .9, 1.4, 1.8, 5.):
        goals = deepcopy(OFFICIAL)
        goals["families"][2] = goal
        flags, _ = choose(h, u, goals, L)
        rate = min(1., goal / (u["share"][4] + u["share"][7]))  # The donor and the one family still payable.
        acs = [i for i in (5, 6) if u.spine[i] == ACS]
        assert len(acs) == 2 and all(flags[i] == (tie(u.key[i]) < rate) for i in acs)
        seen |= {bool(flags[i]) for i in acs}
    assert seen == {False, True}


def test_nearest_and_donor_first():
    h, u = survey()
    goals = deepcopy(OFFICIAL)
    for goal, taken in ((1., 1), (.75, 0), (.76, 1), (1.24, 1), (1.26, 2), (.1, 0)):
        goals["families"][1] = goal  # The donor's half family counts first and always stays.
        flags, _ = choose(h, u, goals, L)
        assert flags[0] and flags[1:3].sum() == taken, goal
    assert [nearest(np.array([1., 1., 4.]), x) for x in (0., .5, .51, 1., 2., 4., 4.1, 99.)] == [0, 0, 1, 1, 2, 2, 3, 3]


def test_reporters_are_not_ranked_by_income():
    """With many reporters the poorest must not come first, and the serial number must not decide."""
    h, u = survey()
    many = []
    for seed in range(40):
        v = u.copy()
        v["key"] = ["" if k == "" else f"{k}:{seed}" for k in v.key]
        many.append(choose(h, v, OFFICIAL, L)[0][5:7].tolist())
    assert [True, False] in many and [False, True] in many


def test_relevel():
    before = records()
    rows = yardstick(before, OFFICIAL, L)
    assert before == records()
    for kind, growth in GROWTH.items():
        credit = rows[rows.kind == kind]
        np.testing.assert_allclose(credit.target, np.array([100., 100., 100., 50., 50.]) * growth)
    assert rows[rows.kind == "rental"].target.eq(100).all()
    assert rows[rows.kind == "dollars"].weight.iloc[0] == pytest.approx(.3 * np.sqrt(500.))
    assert rows[rows.kind == "families"].weight.iloc[1] == pytest.approx(.3)
    for arm in "OTCJ":
        t, w = objective(rows, arm)
        assert len(t) == len(w) == L.rows + (6 if arm in "TJ" else 0)
        assert np.array_equal(w[:L.rows], np.full(L.rows, 3.))
        assert np.array_equal(t[:L.rows], (rows.target if arm in "CJ" else rows.old_target).iloc[:L.rows])


@pytest.mark.parametrize("field,value", [("aging_factor", "1.1"), ("state_fips", "2"),
                                        ("source_measure_id", "irrelevant")])
def test_relevel_faults(field, value):
    data = records()
    item = next(r for r in data if r["metadata"]["source_measure_id"] == "ctc_amount")
    item["metadata"][field] = value
    with pytest.raises(AssertionError):
        relevel(data, L)


def matrix_fixture(folder, fault=""):
    h, u = survey()
    records_ = records()
    original = np.zeros((L.rows, len(h)), dtype=np.float32)
    for i, r in enumerate(records_):
        m = r["metadata"]
        where = h.state_fips == int(m["state_fips"])
        if m.get("congressional_district_geoid"):
            where &= h.congressional_district_geoid == int(m["congressional_district_geoid"])
        original[i, where] = i + 1
    engine = np.delete(original, 1, axis=0)
    inputs = {}
    for low in L.lows:
        which = slice(low, low + 2)
        d = dict(low=low, ids=h.household_id.to_numpy()[which].copy(), flags_sha="fixture",
                 children=[2, 3], age17=[0, 1], citizen=[2, 2], married=[True, False],
                 poor_old=[1, 2], poor_new=[0, 1], deep_old=[1, 0], deep_new=[0, 0])
        d.update(ssi_old=[.75, 0], ssi_new=[0, 10.5], ssi_count_old=[1, 0], ssi_count_new=[0, 1])
        inputs[f"flags-{low:07d}.parquet"] = "fixture"
        r, c = np.nonzero(engine[:, which])
        v = engine[r, c + low]
        d.update(r=r, c=c + low, v=v * 2)
        if low in (L.lows[0], L.lows[-1]):
            d.update(old_r=r, old_c=c + low, old_v=v)
        if low == 0:
            if fault == "ids":
                d["ids"] = d["ids"][::-1]
            elif fault == "old":
                d["old_v"][0] += 1.
            elif fault == "missing":
                continue
            elif fault == "column":
                d["c"][0] = 3
            elif fault == "nan":
                d["v"][0] = np.nan
        np.savez(folder / f"part-{low:07d}.npz", **d)
    mat, traits = assemble.assemble(h, records_, sparse.csr_matrix(original), folder, inputs, L)
    return h, u, records_, original, mat, traits


def test_assembly(folder):
    h, u, records_, original, mat, traits = matrix_fixture(folder)
    original[1] /= 2
    np.testing.assert_array_equal(mat.toarray(), 2 * original)
    assert traits.age17.sum() == 6
    flag, pos = choose(h, u, OFFICIAL, L)
    cash = aggregate(h, u, pos, flag)
    rows = yardstick(records_, OFFICIAL, L)
    for label in ("old", "new"):
        full = assemble.append_cash(mat, cash, h, rows, label)
        assert full.shape == (len(rows), L.homes)
        for j in range(L.rows, len(rows)):
            r = rows.iloc[j]
            expected = cash[f"{label}_{r.kind}"] * (h.state_fips == r.state)
            np.testing.assert_array_equal(full[j].toarray()[0], expected)
    cash["new_dollars"] = 0.
    full = assemble.append_cash(mat, cash, h, rows, "new")
    assert full[L.rows:L.rows + 3].nnz == 0 and full.shape[0] == len(rows)
    d = pd.DataFrame(district_rows(records_))
    assert d.held.sum() == 6 and d.at_large.sum() == 6
    got = district_operator(h, mat, rows, d) @ h.w0.to_numpy()
    for i, r in enumerate(d.itertuples()):
        assert got[i] == mat[r.parent, h.congressional_district_geoid.to_numpy() == r.district].sum()
        assert r.target == (100 if r.at_large else (200 if r.kind == "eitc" else 50))


def test_december_must_give_its_published_estimates():
    h, _ = survey()
    m = sparse.csr_matrix(np.arange(1., 25.).reshape(2, 12).astype(np.float32))
    rows = [dict(start=float(a), end=float(b)) for a, b in zip(m @ h.w0, m @ h.w_end)]
    assert max(assemble.check_published(m, h, rows)) < 1e-12
    for key in ("start", "end"):
        bad = deepcopy(rows)
        bad[1][key] *= 1 + 1e-8  # Far less than what would make 761 rows look like December's.
        with pytest.raises(AssertionError):
            assemble.check_published(m, h, bad)


@pytest.mark.parametrize("fault", ["ids", "old", "missing", "column", "nan"])
def test_assembly_faults(folder, fault):
    with pytest.raises(AssertionError):
        matrix_fixture(folder, fault)


def run_homes(tables=None):
    h, u = survey()
    flag, pos = choose(h, u, OFFICIAL, L)
    cash = aggregate(h, u, pos, flag)
    if tables is not None:
        tables.append(table(h, cash, OFFICIAL))
    for k in cash:
        h[k] = cash[k]
    h["children"] = np.tile([1, 2, 3, 4], 3)
    h["married"] = h.pos >= 4
    h["age17"] = h["deep_old"] = h["deep_new"] = 0
    h["poor_old"], h["poor_new"], h["citizen"] = 1, 0, 1
    h["ssi_old"] = h["ssi_new"] = 42.5
    h["ssi_count_old"] = h["ssi_count_new"] = 1
    return h


def run_fixture(steps=1500):
    made = []
    h = run_homes(made)
    draw_doc = made[0]
    rows = yardstick(records(), OFFICIAL, L)
    points = saves(steps)
    runs = {}
    for name in ARMS:
        arm, begin = name.split("-")
        error = dict(O=.08, T=.07, C=.06, J=.05)[arm] + (.001 if begin == "n1" else 0.)
        v = "new" if arm in "TJ" else "old"
        w = h.w0.to_numpy() if begin == "dec" else start_weights(h.w0.to_numpy())
        start = describe(h, w, v)
        end = deepcopy(start)
        end.update(collapsed=[], gate=dict(criteria_met=True, failures=[], n_districts=4, collapsed=[],
                                          below_floor=[], relative_floor=.25, absolute_floor=1.))
        est = np.tile(rows.target.to_numpy(), (len(points), 1))
        est[1:, rows.kind.isin(GROWTH)] *= 1 + error
        d = pd.DataFrame(district_rows(records()))
        runs[name] = dict(steps=steps, points=points, est=est, rows=rows.copy(), districts=d, draw=draw_doc,
                          district_est=np.tile(d.target.to_numpy(), (len(points), 1)),
                          inputs="the same", start=start, checks={str(c): deepcopy(end) for c in CHECKS[steps]})
    for run in runs.values():  # One published file for all eight.
        run["published"] = runs["O-dec"]["est"][-1][:L.rows].copy()
    return runs


def opened(root):
    runs = run_fixture()
    w0 = np.ones(L.homes)
    weights = {"dec": w0, "n1": start_weights(w0)}
    h, _ = survey()
    for name, run in runs.items():
        f = root / name
        f.mkdir()
        write_json(f / "summary.json", {k: run[k] for k in ("start", "checks", "draw")})
        write_json(f / "yardstick.json", run["rows"].to_dict("records"))
        write_json(f / "districts.json", run["districts"].to_dict("records"))
        files = {k: sha(f / k) for k in ("yardstick.json", "districts.json")}
        np.savez(f / "published.npz", start=runs["O-dec"]["est"][0][:L.rows], end=run["published"])
        files["published.npz"] = sha(f / "published.npz")
        files.update({k: "a" * 64 for k in ("old.npz", "new.npz", "homes.parquet")})
        write_json(f / "inputs.json", dict(
            engine=ENGINE, surface_run=SURFACE_RUN, local=SHA["local.h5"], feed=FEED_SHA,
            diagnostics=SHA["diag.json"], hhs=SHA["hhs_tanf_2024.json"], draw="b" * 64,
            files=files, starts={k: digest(v) for k, v in weights.items()},
            source={k: "c" * 64 for k in ("rows.json", "matrix.npz", "homes.parquet")},
        ))
        t, loss = objective(run["rows"], name[0])
        np.savez(f / "columns.npz", household_id=h.household_id, district=h.congressional_district_geoid,
                 source=sources(h))
        np.savez(f / "fit.npz", target=t, weight=loss)
        np.save(f / "weights.npy", np.tile(weights[name.split("-")[1]], (len(run["points"]), 1)))
        np.save(f / "estimates.npy", run["est"])
        np.save(f / "district_estimates.npy", run["district_est"])
        finish(f, name, 1500)


def test_opened_judge(folder, capsys, small):
    opened(folder)
    results = load_runs(folder, L, OFFICIAL)
    report = judge(results)
    json.dumps(report, allow_nan=False)
    assert report["C"] == "J" and report["picks"] == ["J"] * 3 and report["known"]["same"]
    assert all(v["better"] and v["harmless"] for k, v in report["checks"][-1]["scores"].items() if k[0] != "O")
    assert report["told"]["O-dec"]["children"]["end"]["poor"] == L.homes
    assert report["told"]["J-dec"]["children"]["end"]["poor"] == 0
    assert report["told"]["O-dec"]["tanf"]["US"]["hhs_dollars"] == 2650.
    assert report["told"]["O-dec"]["totals"]["ctc_claims"]["target"] == pytest.approx(300 * .993808)
    assert len(report["path"]) == 8 * 6
    # Homes 101 and 102 are copies of one survey home.
    assert report["checks"][-1]["scores"]["O-dec"]["effective"] == pytest.approx(144 / (10 + 4))
    print_report(report)
    said = capsys.readouterr().out
    assert "B6" in said and "RESULT J after 1500 steps" in said

    # A changed row with the original digest, then the same bad number with a fresh digest.
    f = folder / "J-n1"
    est = results["J-n1"]["est"].copy()
    est[1, 1] = np.nan
    np.save(f / "estimates.npy", est)
    with pytest.raises(AssertionError):
        load_runs(folder, L, OFFICIAL)
    finish(f, "J-n1", 1500)
    with pytest.raises(AssertionError):
        load_runs(folder, L, OFFICIAL)
    # O from December's start must begin where the published file began.
    np.save(f / "estimates.npy", results["J-n1"]["est"])
    finish(f, "J-n1", 1500)
    load_runs(folder, L, OFFICIAL)
    for wrong in (True, False):  # C shares O's matrix, so both would be wrong together.
        for name in ("O-dec", "C-dec"):
            est = results[name]["est"].copy()
            est[0, 3] *= 1 + 1e-8 if wrong else 1.
            np.save(folder / name / "estimates.npy", est)
            finish(folder / name, name, 1500)
        if wrong:
            with pytest.raises(AssertionError):
                load_runs(folder, L, OFFICIAL)

    # Two copies of one home, counted as two in a single run.
    with np.load(f / "columns.npz") as z:
        columns = dict(z)
    fresh = dict(columns, source=np.where(columns["household_id"] == 105, 77, columns["source"]))
    np.savez(f / "columns.npz", **fresh)
    finish(f, "J-n1", 1500)
    with pytest.raises(ValueError, match="mixed input"):
        load_runs(folder, L, OFFICIAL)
    np.savez(f / "columns.npz", **columns)
    finish(f, "J-n1", 1500)
    load_runs(folder, L, OFFICIAL)
    (f / "result.json").rename(f / "missing.json")
    with pytest.raises(ValueError, match="eight"):
        load_runs(folder, L, OFFICIAL)


def test_district_limits_are_the_release_tools(folder):
    """A run judged with a softer limit for districts isn't read at all."""
    opened(folder)
    assert results.FLOORS == (.25, 15.)
    with pytest.raises(AssertionError):
        load_runs(folder, L, OFFICIAL)


def test_judge_integrity():
    runs = run_fixture()
    bad = runs["T-dec"]
    bad["rows"].loc[0, "target"] += 2.
    with pytest.raises(ValueError, match="yardsticks"):
        judge(runs)
    bad["rows"] = runs["O-dec"]["rows"].copy()
    bad["districts"].loc[0, "target"] += 2.
    with pytest.raises(ValueError, match="yardsticks"):
        judge(runs)
    bad["districts"] = runs["O-dec"]["districts"].copy()
    bad["est"][1, 0] = np.inf
    with pytest.raises(ValueError, match="nonfinite"):
        judge(runs)


def test_optional_ssa():
    raw = [r for r in records() if r["family"] != "ssa"]
    reduced = yardstick(raw, OFFICIAL, replace(L, rows=len(raw)))
    runs = run_fixture()
    for run in runs.values():
        keep = run["rows"].family.ne("ssa")
        run["est"], run["published"] = run["est"][:, keep], run["published"][keep[:L.rows]]
        run["rows"] = reduced
    reported = judge(runs)["told"]["O-dec"]["totals"]
    assert reported["ssi"] == dict(target=None, estimate=42.5 * L.homes, miss=None)
    assert reported["ssi_count"]["estimate"] == L.homes


def spoil(run, step=None, **changes):
    for key, item in run["checks"].items():
        if step in (None, int(key)):
            item.update(changes)


def test_judge_choice():
    runs = run_fixture()
    spoil(runs["J-n1"], collapsed=["102"])  # One bad start is enough.
    assert judge(runs)["C"] == "C"
    for item in runs["C-dec"]["checks"].values():
        item["ess_source"] *= .89
    assert judge(runs)["C"] == "T"
    for item in runs["T-dec"]["checks"].values():
        item["children"]["groups"][0] += 1
    assert judge(runs)["C"] == "neither"


def test_gain_must_beat_the_spread():
    """Closer by less than the spread of December's ordinary fits is no improvement, at either start."""
    for start in ("dec", "n1"):
        runs = run_fixture()
        base = runs[f"O-{start}"]["est"]
        j = runs[f"J-{start}"]
        j["est"] = base.copy()
        share = j["rows"].kind.isin(GROWTH).to_numpy()
        for factor, better in ((.9, False), (1.1, True)):
            step = factor * LIMITS["A_plain"] * len(share) / share.sum()
            j["est"][1:, share] = base[1:, share] - j["rows"].target.to_numpy()[share] * step
            score = judge(runs)["checks"][-1]["scores"][f"J-{start}"]
            assert (score["gain"]["plain"] > LIMITS["A_plain"]) == better and score["better"] == better


def exact(start, plain, weighted):
    """O misses every row by 0.02. J misses the TANF rows and the others by what gives these two gains."""
    runs = run_fixture()
    rows = runs["O-dec"]["rows"]
    tanf = rows.kind.isin(["dollars", "families"]).to_numpy(float)
    w = rows.weight.to_numpy()
    a, b = np.linalg.solve([[tanf.mean(), 1 - tanf.mean()], [w @ tanf / w.sum(), w @ (1 - tanf) / w.sum()]],
                           [plain, weighted])
    for arm, value in (("O", np.full(len(rows), .02)), ("J", .02 - np.where(tanf, a, b))):
        run = runs[f"{arm}-{start}"]
        run["est"] = np.tile(rows.target + value * np.maximum(rows.target, 1.), (len(run["points"]), 1))
    for run in runs.values():
        run["published"] = runs["O-dec"]["est"][-1][:L.rows].copy()
    return judge(runs)["checks"][-1]["scores"][f"J-{start}"]


def test_a_tie_is_not_closer():
    """Closer by exactly a margin fails, whatever the last digit of the arithmetic says."""
    limit = dict(plain=LIMITS["A_plain"], weighted=LIMITS["A_weighted"])
    for start in ("dec", "n1"):
        assert exact(start, 2 * limit["plain"], 2 * limit["weighted"])["better"]
        for k in limit:
            for nudge, better in ((-1e-9, False), (-1e-14, False), (0., False), (1e-14, False), (1e-9, True)):
                want = {**{x: 2 * v for x, v in limit.items()}, k: limit[k] + nudge}
                score = exact(start, **want)
                assert abs(score["gain"][k] - want[k]) < 1e-14 and score["better"] == better, (k, nudge)


def test_a_row_at_exactly_a_tenth_is_within():
    """1.1 against 1 misses by 0.10000000000000009 in this arithmetic. That's a tenth."""
    from judge import averages, beyond, known_answer, miss
    got = np.array([1.1, .9, 1.1000001])
    e, near = miss(got, np.ones(3)), ~beyond(got, np.ones(3), LIMITS["B1_within"])
    assert e[0] > .1 and averages(e, np.ones(3), np.ones(3, bool), near)["hit"] == 2
    want = np.full(100, 103.)
    for wrong, same in ((2, True), (3, False)):
        got = np.r_[np.full(97, 104.03), np.full(wrong, 104.04), np.full(3 - wrong, 103.)]
        run = dict(published=want, est=got[None])
        assert known_answer(run)["share_away"] == wrong / 100 and known_answer(run)["same"] == same


def test_a_group_that_moves_by_exactly_a_point_is_no_harm():
    """One group ends at 51% after a start at 50%. Summed naively, a million weights of 1.02 give a hair more."""
    n = 1_000_000
    weighted = np.full(n, 1.02)
    naive, right = float(np.bincount(np.zeros(n, int), weighted)[0]), math.fsum(weighted)
    assert naive / (naive + 980_000) - .5 > .01 + 1e-13 and right == 1_020_000.
    h = run_homes()
    h["children"], h["married"] = 1, h.pos >= 10  # Ten homes of a tenth each, and two others.
    assert describe(h, np.full(12, .1), "old")["children"]["groups"][0] == 1.
    assert np.bincount(np.zeros(10, int), np.full(10, .1))[0] < 1.
    for amount, ok in ((right, True), (right * (1 + 1e-14), True), (right * (1 + 1e-9), False)):
        runs = run_fixture()
        for name, run in runs.items():
            half = [1_000_000., 0, 0, 0, 1_000_000., 0, 0, 0]
            for item in (run["start"], *run["checks"].values()):
                item["children"].update(groups=half, citizen=0., age17=0., poor=0., deep=0.)
            if name == "J-dec":
                for item in run["checks"].values():
                    item["children"]["groups"] = [amount, 0, 0, 0, 980_000., 0, 0, 0]
        score = judge(runs)["checks"][-1]["scores"]["J-dec"]
        assert abs(max(score["extra_drift"]) - .01) < 1e-8 and score["B5"] == ok


def test_a_row_a_hair_beyond_the_allowance_is_beyond():
    """The fourth reader's two examples: rounding alone would let them pass."""
    from judge import EDGE, beyond, known_answer
    got, want = np.array([109_998_899_999., 109_998_899_998.]), np.full(2, 99_998_999_999.)
    assert (abs(got - want) / want <= LIMITS["B1_within"] + EDGE).all()
    assert beyond(got, want, LIMITS["B1_within"]).tolist() == [True, False]
    want = np.full(38_006, 9_999_999_999.)
    got = want.copy()
    got[:760] *= 2
    assert known_answer(dict(published=want, est=got[None]))["same"]
    got[-1] = 10_099_999_999.
    assert abs(got[-1] - want[-1]) / want[-1] <= LIMITS["known_gap"] + EDGE
    assert not known_answer(dict(published=want, est=got[None]))["same"]


def test_the_allowance_itself_is_a_whole_trillionth():
    """A group of 125 billion children passes at a point and a trillionth, and fails at two trillionths."""
    for moved, ok in ((10_000_000_001, True), (10_000_000_002, False)):
        runs = run_fixture()
        for name, run in runs.items():
            for item in (run["start"], *run["checks"].values()):
                item["children"].update(groups=[125e9 * 1.5 / 2**31] * 8, citizen=0., age17=0., poor=0., deep=0.)
            if name == "J-dec":
                for item in run["checks"].values():
                    item["children"]["groups"][0] = (125_000_000_000 + moved) * 1.5 / 2**31
                    item["children"]["groups"][4] = (125_000_000_000 - moved) * 1.5 / 2**31
        assert judge(runs)["checks"][-1]["scores"]["J-dec"]["B5"] == ok


def test_a_tie_in_b_is_no_harm():
    for extra, ok in ((0., True), (1e-9, False)):
        runs = run_fixture()
        t, o = runs["J-dec"], runs["O-dec"]
        held = t["districts"].held.to_numpy()
        target = t["districts"].target.to_numpy()
        o["district_est"][1:, held] = target[held] * 1.03
        t["district_est"][1:, held] = target[held] * (1.03 + LIMITS["B3_rise"] + extra)
        score = judge(runs)["checks"][-1]["scores"]["J-dec"]
        assert max(abs(x - .01) for x in score["held_miss"].values()) < 2e-9 and score["B3"] == ok


def test_nothing_missed_in_o_can_be_reported():
    """If O misses nothing among the other rows, a ratio to it doesn't exist. B6 fails all the same."""
    runs = run_fixture()
    plain = runs["J-dec"]["rows"].kind.eq("").to_numpy()
    runs["J-dec"]["est"][1:, plain] *= 1.001
    report = judge(runs)
    score = report["checks"][-1]["scores"]["J-dec"]
    assert score["others"] == dict(plain=None, weighted=None) and not score["B6"]
    json.dumps(report, allow_nan=False)
    print_report(report)


def test_a_repeat_only_when_asked():
    # Agreement at all three steps: no repeat may change it.
    with pytest.raises(ValueError, match="already agree"):
        judge(run_fixture(), run_fixture(3000))
    # A repeat alone is no result, nor is one in place of the first eight.
    with pytest.raises(ValueError, match="1500 steps"):
        judge(run_fixture(3000))
    for step in CHECKS[1500][:2]:
        runs = run_fixture()
        spoil(runs["J-dec"], step, collapsed=["102"])
        report = judge(runs)
        assert report["C"] == "rerun" and report["picks"].count("C") == 1
        done = judge(runs, run_fixture(3000))
        assert done["C"] == "J" and done["steps"] == 3000 and done["first"]["picks"] == report["picks"]
        again = run_fixture(3000)  # Another runner's last digit is no other start.
        again["T-n1"]["start"]["children"]["citizen"] *= 1 + 1e-13
        assert judge(runs, again)["C"] == "J"
        with pytest.raises(ValueError, match="3000 steps"):
            judge(runs, run_fixture())
        for later in CHECKS[3000][:2]:
            again = run_fixture(3000)
            spoil(again["J-dec"], later, collapsed=["102"])
            assert judge(runs, again)["C"] == "no result"
        for fault in ("inputs", "est", "draw", "published", "start"):
            again = run_fixture(3000)
            bad = again["T-n1"]
            if fault == "inputs":
                bad["inputs"] = "another"
            elif fault == "est":
                bad["est"][0, 0] += 1
            elif fault == "published":
                bad["published"][0] += 1
            elif fault == "start":
                bad["start"] = dict(bad["start"], ess=0.)
            else:
                for run in again.values():
                    run["draw"] = dict(run["draw"], **{"1": {}})
            with pytest.raises(ValueError, match="started from something else"):
                judge(runs, again)
    # An arm that isn't picked may change its mind.
    runs = run_fixture()
    spoil(runs["T-dec"], CHECKS[1500][0], collapsed=["102"])
    assert judge(runs)["C"] == "J"


def test_known_answer(capsys):
    """A wrong kit gives no picks at all, and no repeat can heal it."""
    runs = run_fixture()
    spoil(runs["J-dec"], 1200, collapsed=["102"])
    assert judge(runs)["C"] == "rerun"
    runs["O-dec"]["published"][:3] *= 1.02
    report = judge(runs, run_fixture(3000))
    assert not report["known"]["same"] and report["C"] == "kit is wrong"
    assert set(report) == {"known", "limits", "C", "steps"}  # No result, the draw's totals included.
    assert not {"checks", "picks", "path", "told"} & set(report)
    print_report(report)
    assert "nothing was judged" in capsys.readouterr().out


def test_judge_harm():
    runs = run_fixture()
    t = runs["T-dec"]
    t["district_est"][1:, t["districts"].held] *= 1.02  # As at the start: no harm yet.
    t["est"][1:, t["rows"].kind.isin(["tax", "snap", "agi"])] *= 1.11
    report = judge(runs)
    score = report["checks"][-1]["scores"]["T-dec"]
    assert not any(score[k] for k in ("B1", "B2", "B3", "B6"))
    assert report["told"]["T-dec"]["by_family"]["usda_snap"]["worse"] == 3


def test_new_targets_cannot_hide_the_rest():
    """B6 alone: many other rows get a little worse, nobody crosses a tenth, no B2 measure is touched."""
    for worse, ok in ((.0103, True), (.0107, False)):
        runs = run_fixture()
        for name, run in runs.items():
            plain = run["rows"].kind.eq("").to_numpy()
            run["est"][1:, plain] *= 1 + (worse if name[0] == "J" else .01)
        score = judge(runs)["checks"][-1]["scores"]["J-dec"]
        assert score["B6"] == ok and all(score[k] for k in ("B1", "B2", "B3", "B4", "B5")) and score["better"]


def test_workflow():
    import yaml

    assert len(yaml.load(workflow(1500, first=True), Loader=yaml.BaseLoader)["jobs"]) == 3
    assert workflow(1500).strip() == Path(__file__).with_name("us-read.yml").read_text().strip()
    with pytest.raises(AssertionError):
        workflow(3000)
    for steps, origin in ((1500, None), (3000, 4711)):
        doc = yaml.load(workflow(steps, origin=origin), Loader=yaml.BaseLoader)
        assert doc["on"]["push"]["branches"] == ["us-read-*"]
        for name, job in doc["jobs"].items():
            assert int(job["timeout-minutes"]) < 200
            if "strategy" in job:
                assert int(job["strategy"]["max-parallel"]) <= 16
            commands = [s["run"] for s in job["steps"] if "run" in s]
            assert len(commands) == 1 and commands[0].startswith(f"bash .github/us-read/run.sh {name} ")
            if name == "solve":
                assert tuple(job["strategy"]["matrix"]["part"]) == ARMS
                assert commands[0].endswith(f" {steps}")
                given = [x["with"] for x in job["steps"] if "download" in x.get("uses", "")]
                assert [x["name"] for x in given] == ["assembled"] and given[0].get("run-id") == (
                    None if origin is None else "4711")
            assert any(s.get("with", {}).get("path", "").endswith("/sealed/part.bin") for s in job["steps"])
        assert (len(doc["jobs"]) == 1) == (steps == 3000)


def test_eight_handoffs(folder, monkeypatch, small):
    """Exercise the actual output writer and reader with eight deterministic, invented weight paths."""
    import sys
    import solve

    h, units, raw, old, new, traits = matrix_fixture(folder)
    src, root = folder / "inputs", folder / "opened"
    src.mkdir()
    flag, pos = choose(h, units, OFFICIAL, L)
    cash = aggregate(h, units, pos, flag)
    rows = yardstick(raw, OFFICIAL, L)
    write_json(src / "yardstick.json", rows.to_dict("records"))
    write_json(src / "districts.json", district_rows(raw))
    h["n1"] = start_weights(h.w0.to_numpy())
    pd.concat([h, traits, cash.drop(columns="household_id")], axis=1).to_parquet(src / "homes.parquet")
    for label, m in (("old", sparse.csr_matrix(old)), ("new", new)):
        full = assemble.append_cash(m, cash, h, rows, label)
        sparse.save_npz(src / f"{label}.npz", full)
        if label == "old":
            np.savez(src / "published.npz", start=(full @ h.w0)[:L.rows], end=(full @ h.w_end)[:L.rows])
    write_json(src / "inputs.json", dict(
        engine=ENGINE, surface_run=SURFACE_RUN, local=SHA["local.h5"], feed=FEED_SHA,
        diagnostics=SHA["diag.json"], hhs=SHA["hhs_tanf_2024.json"], draw="b" * 64,
        files={f.name: sha(f) for f in src.iterdir()},
        starts={"dec": digest(h.w0.to_numpy()), "n1": digest(h.n1.to_numpy())},
        source={k: "c" * 64 for k in ("rows.json", "matrix.npz", "homes.parquet")},
    ))

    def fake_fit(matrix, rows, arm, begin, steps):
        for step in saves(steps):
            yield step, np.roll(begin, 1) if step else begin

    def fake_gate(origin):
        assert origin.keys() == {"design", "calibrated"}
        return dict(criteria_met=True, failures=[], n_districts=4, collapsed=[], below_floor=[],
                    relative_floor=.25, absolute_floor=1.)

    monkeypatch.setitem(sys.modules, "build_us_acs_local_release", SimpleNamespace(district_ess_collapse_gate=fake_gate))
    monkeypatch.setattr(solve, "US", L)
    monkeypatch.setattr(solve, "fit", fake_fit)
    monkeypatch.setattr(solve, "official", lambda: OFFICIAL)
    for name in ARMS:
        solve.solve(src, root / name, name, 3000)
    runs = load_runs(root, L, OFFICIAL)
    for name in ARMS:
        solve.solve(src, folder / "first" / name, name, 1500)
    first = load_runs(folder / "first", L, OFFICIAL)
    assert judge(first)["C"] == "kit is wrong"  # These invented weights end nowhere near December's.
    from judge import check_repeat
    check_repeat(first, runs)
    assert runs["C-dec"]["est"].shape == (len(saves(3000)), len(rows)) == (10, len(rows))
    assert not np.array_equal(runs["O-dec"]["est"][0], runs["J-dec"]["est"][0])
    doc = read_json(root / "O-dec/summary.json")
    doc["checks"]["2800"]["ess_source"] *= .9
    write_json(root / "O-dec/summary.json", doc)
    finish(root / "O-dec", "O-dec", 3000)
    with pytest.raises(AssertionError):
        load_runs(root, L, OFFICIAL)


def test_raw_answers(monkeypatch):
    import blocks

    monkeypatch.setattr(blocks, "keys", lambda frame, units: np.array(["a", "b", "c"], dtype=object))

    h = survey()[0].iloc[[0, 1, 2]]
    u = pd.DataFrame(dict(spm_unit_id=[90, 80, 70, 60], spm_unit_spine=[DONOR, ACS, ACS, ACS],
                          spm_unit_source_id=[9, 8, 7, 6], spm_unit_support_clone_index=[0, 0, 0, 1],
                          takes_up_tanf_if_eligible=[False, True, True, True]))
    p = pd.DataFrame(dict(
        person_household_id=[101, 101, 100, 101, 102, 102],
        person_spm_unit_id=[80, 70, 90, 80, 60, 60], person_spine=[ACS, ACS, DONOR, ACS, ACS, ACS],
        age=[32, 17, 34, 7, 28, 29], AGEP=[32, 17, 34, 7, 28, 29],
        employment_income_before_lsr=[900., 30., np.nan, 0., 10., 0.],
        self_employment_income_before_lsr=[-100., 0., 5., 0., 0., 20.], PAP=[0, 0, np.nan, np.nan, 50, 0],
        is_household_head=[1, 0, 1, 0, 1, 0], A_SPOUSE=[0, 0, np.nan, 0, 2, 1],
        RELSHIPP=[20, 25, np.nan, 25, 20, 23], ssn_card_type=["CITIZEN"] * 3 + ["NONE"] + ["CITIZEN"] * 2,
        CIT=[1, 3, np.nan, 5, 1, 1]))
    data = {"person": p, "household": h, "spm_unit": u}
    frame = SimpleNamespace(table=data.get, weights_for=lambda _: SimpleNamespace(values=h.w_end.to_numpy()))
    uh = np.array([0, 1, 1, 2])
    facts, traits, _ = blocks.survey(frame, uh)
    assert facts.pap.tolist() == [False, False, False, True]
    # The child of seven wasn't asked, so the mother's 0 is the unit's answer.
    assert facts.no.tolist() == [False, True, True, False]
    assert facts.income.tolist() == [0., 400., 30., 15.] and facts.key.tolist() == ["", "a", "b", "c"]
    blank = p.copy()
    blank.loc[0, "PAP"] = np.nan
    data["person"] = blank
    with pytest.raises(AssertionError):
        blocks.survey(frame, uh)
    data["person"] = p
    assert traits.married.tolist() == [False, False, True]
    assert traits.children.tolist() == [0, 2, 0]
    assert traits.age17.sum() == traits.citizen.sum() == 1
    with pytest.raises(AssertionError):
        blocks.survey(frame, uh[::-1])
    p.loc[0, "person_spine"] = DONOR
    with pytest.raises(AssertionError):
        blocks.survey(frame, uh)

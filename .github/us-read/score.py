"""Second reading of a public file: own counts, own solvers. usage: score.py <part> <output folder>"""

import gc
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
import traceback
import types
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
    os.environ.setdefault(k, "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np
import pandas as pd
from scipy import optimize, sparse

HERE = Path(__file__).resolve().parent
SIZES = np.array([13.004, 3.587, 2.232, 1.466, 0.765, 0.541])
BLOCKS = 8
STATE = None
CUT = "    # Units and outcomes.\n"


def load(name):
    """The row builder of the first reading, up to the rows; everything after them is this file's own."""
    src = (HERE / f"{name}.txt").read_text()
    assert src.count(CUT) == 1
    src = src.replace(CUT, "    return MINE(locals(), j)\n" + CUT)
    m = types.ModuleType(name)
    m.__dict__["MINE"] = mine_nat if name == "nat" else mine_loc
    sys.modules[name] = m
    exec(compile(src, name, "exec"), m.__dict__)
    return m


def chunk(a):
    try:
        return sys.modules[a[0]].work(*a[1:])
    except Exception:
        return traceback.format_exc()


def food_groups(unit, age, spouse, tax, taxhead, parents, pid):
    """Who must be one SNAP household (7 CFR 273.1(b)(1)): spouses; under 22 with a parent; under 18 with the adult who has care of them."""
    n = len(unit)
    where = {int(x): i for i, x in enumerate(pid)}
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    def join(i, j):
        if unit[i] == unit[j]:
            a, b = find(i), find(j)
            root[max(a, b)] = min(a, b)

    seen, claim, eldest = {}, {}, {}
    for i in range(n):
        k = (unit[i], spouse[i])
        join(i, seen.setdefault(k, i))
        if taxhead[i] and age[i] >= 18:
            claim[unit[i], tax[i]] = i
        if unit[i] not in eldest or age[i] > age[eldest[unit[i]]]:
            eldest[unit[i]] = i
    for i in range(n):
        if age[i] < 22:
            for q in parents:
                j = where.get(int(q[i]), -1) if q[i] > 0 else -1
                if j >= 0:
                    join(i, j)
    grown = [False] * n
    for i in range(n):
        if age[i] >= 18:
            grown[find(i)] = True
    alone = [i for i in range(n) if age[i] < 18 and not grown[find(i)]]
    for i in alone:
        join(i, claim.get((unit[i], tax[i]), eldest[unit[i]]))
    g = np.array([find(i) for i in range(n)])
    return np.unique(g, return_inverse=True)[1]


def mine(v, j, hh, two_files):
    """Own outcomes and counts, by home."""
    get, p, at, mem, home, ids, nh, months = (v[k] for k in ("get", "p", "at", "mem", "home", "ids", "nh", "months"))
    age = p["age"].to_numpy(float)
    ms, sh, ns = mem["spm_unit"], home["spm_unit"], len(ids["spm_unit"])
    kid = age < 18
    size, kids = np.bincount(ms, minlength=ns), np.bincount(ms, kid, ns)
    poor = get("spm_unit_net_income") < get("spm_unit_spm_threshold")
    flag = get("spm_unit_is_in_spm_poverty") > 0
    on = np.array([get("snap", m) > 0 for m in months])
    off = np.array([get("is_snap_excluded_member", m) > 0 for m in months])
    c = (on[:, ms] & ~off).mean(0)
    share = on.mean(0)
    H = {}
    H["people"], H["kids"] = np.bincount(at, minlength=nh), np.bincount(at, kid, nh)
    H["poor_people"], H["poor_kids"] = np.bincount(sh, size * poor, nh), np.bincount(sh, kids * poor, nh)
    H["snap_homes"], H["snap_kids"], H["snap_usd"] = np.bincount(sh, share, nh), np.bincount(at, c * kid, nh), np.bincount(sh, get("snap"), nh)
    grown = size - kids
    ratio = get("snap_gross_income") / np.maximum(get("snap_fpg"), 1)
    old = np.bincount(ms, age >= 60, ns) > 0
    for a, m in (("k_1ad", (kids > 0) & (grown == 1)), ("k_2ad", (kids > 0) & (grown > 1)), ("k_0ad", (kids > 0) & (grown < 1)), ("k_low", (kids > 0) & (ratio <= 1)), ("k_high", (kids > 0) & (ratio > 1.3)), ("old", old), ("poor_kidhomes", (kids > 0) & poor)):
        H["snap_" + a] = np.bincount(sh, share * m, nh)
    covered = np.bincount(ms, c, ns)
    H["full"] = np.bincount(sh, covered, nh)
    each = np.clip(np.floor(covered / np.maximum(share, 1e-9) + 0.5), 1, 6)
    for b in range(1, 7):
        H[f"size{b}"] = np.bincount(sh, share * (each == b), nh)
    # Counts of the people a SNAP household inside the home would hold.
    num = lambda q: pd.to_numeric(p[q], errors="coerce").fillna(0).to_numpy().astype(np.int64) if q in p else np.zeros(len(p), np.int64)
    head = np.asarray(v["sim"].calculate("is_tax_unit_head", 2024)).astype(bool)
    g = food_groups(ms, age, mem["marital_unit"], mem["tax_unit"], head, [num("parent_1_id"), num("parent_2_id")], num("person_id"))
    ng = g.max() + 1
    gu = np.zeros(ng, int)
    gu[g] = ms
    gn = np.bincount(g, minlength=ng)
    gi = np.bincount(g, get("snap_earned_income_person") + get("snap_unearned_income_person"), ng) / (15060 + 5380 * (gn - 1))
    pick = {}
    for a, by in (("big", ["unit", "n", "i"]), ("needy", ["unit", "i", "n"])):
        t = pd.DataFrame({"unit": gu, "n": -gn, "i": gi, "g": np.arange(ng)}).sort_values(by)
        lead = np.zeros(ng, bool)
        lead[t.drop_duplicates("unit")["g"]] = True
        pick[a] = lead
    # The same homes by who is inside the group that is counted, which is how the published tables count them.
    for a in ("big", "needy"):
        i = pick[a][g] & (c > 0)
        k1, a1 = np.bincount(ms, i & kid, ns), np.bincount(ms, i & ~kid, ns)
        for b, m in (("k_1ad", (k1 > 0) & (a1 == 1)), ("k_2ad", (k1 > 0) & (a1 > 1)), ("k_0ad", (k1 > 0) & (a1 < 1)), ("one", k1 + a1 == 1)):
            H[f"in_{a}_{b}"] = np.bincount(sh, share * m, nh)
        gl = np.zeros(ns)
        gl[gu[pick[a]]] = gi[pick[a]]
        H[f"in_{a}_k_low"], H[f"in_{a}_k_high"] = np.bincount(sh, share * ((k1 > 0) & (gl <= 1)), nh), np.bincount(sh, share * ((k1 > 0) & (gl > 1.3)), nh)
    s = pd.read_csv("homes.csv")
    s = s[s["on"] == 1]
    a, b = np.minimum(s["n"], 8).astype(int), np.minimum(s["k"], 4).astype(int)
    q = s.assign(a=a, b=b, c=s["w"] * np.minimum(s["HFOODNO"], s["n"]), d=s["w"] * s["n"]).groupby(["a", "b"])[["c", "d"]].sum()
    tab = np.full((9, 5), float(q["c"].sum() / q["d"].sum()))
    tab[q.index.get_level_values(0), q.index.get_level_values(1)] = q["c"] / q["d"]
    first = np.zeros(nh, int)
    first[at[::-1]] = np.arange(len(p))[::-1]
    year = num("source_year")[first]
    said = s.set_index(["year", "H_SEQ"])["HFOODNO"]
    said = said[~said.index.duplicated()].reindex(pd.MultiIndex.from_arrays([year, num("source_household_id")[first]])).fillna(0).to_numpy(float)
    acs = (hh["household_spine"].astype(str) != "asec_puf").to_numpy() if two_files else np.zeros(nh, bool)
    said = np.where(acs, 0, said)
    big = np.bincount(ms, c * pick["big"][g], ns)
    H["big"], H["needy"] = np.bincount(sh, big, nh), np.bincount(at, c * pick["needy"][g], nh)
    H["mid"] = np.bincount(at, c * (pick["big"] | (gi <= 1.3))[g], nh)
    told = np.where(said[sh] > 0, np.minimum(said[sh] * share, covered), -1)
    H["told_or_big"] = np.bincount(sh, np.where(told >= 0, told, big), nh)
    H["survey"] = np.bincount(sh, np.where(told >= 0, told, covered * tab[np.minimum(size, 8), np.minimum(kids, 4).astype(int)]), nh)
    m = told >= 0
    for a, x in (("n", share), ("told", np.maximum(told, 0)), ("full", covered), ("big", big), ("needy", np.bincount(ms, c * pick["needy"][g], ns)), ("mid", np.bincount(ms, c * (pick["big"] | (gi <= 1.3))[g], ns))):
        H["rep_" + a] = np.bincount(sh, x * m, nh)
        H["rep2_" + a] = np.bincount(sh, x * (m & (np.bincount(gu, minlength=ns) > 1)), nh)
    # Families.
    pair = np.bincount(mem["marital_unit"])[mem["marital_unit"]] >= 2
    H["pair"] = (np.bincount(at, pair, nh) > 0) * 1.0
    H["earn"] = np.bincount(at, sum(np.abs(p[q].to_numpy(float)) for q in ("employment_income_before_lsr", "self_employment_income_before_lsr") if q in p), nh)
    ch = hh["household_support_channel"].astype(str).to_numpy() if "household_support_channel" in hh else np.array([""] * nh)
    copy = ~np.isin(ch, ("asec", ""))
    H["cell"] = np.where(acs, 0, 1 + 2 * np.clip(year - 2022, 0, 3) + copy)
    H["state"] = pd.to_numeric(hh["state_fips"]).to_numpy(float)
    H["id"] = hh["household_id"].to_numpy(float)
    np.savez(f"m{j}.npz", differ=float(np.mean(poor != flag)), **{k: np.asarray(x, np.float64) for k, x in H.items()})
    return j


def mine_nat(v, j):
    return mine(v, j, v["hh"], False)


def mine_loc(v, j):
    np.savez(f"r{j}.npz", R=np.concatenate(v["R"]).astype(np.int32), C=np.concatenate(v["C"]).astype(np.int32), V=np.concatenate(v["V"]).astype(np.float32))
    return mine(v, j, v["hh"], True)


def child(f, *a):
    q = mp.get_context("fork").Process(target=f, args=a)
    q.start()
    q.join()
    assert q.exitcode == 0, f


def engine(say, name, args, procs):
    with mp.get_context("fork").Pool(procs, maxtasksperchild=1) as pl:
        for i, x in enumerate(pl.imap_unordered(chunk, [(name, *a) for a in args])):
            if isinstance(x, str):
                say("failed", x[-1800:])
                pl.terminate()
                sys.exit(3)
            if i % 5 == 0:
                say(name, i + 1, "of", len(args))
    d = [np.load(f"m{j}.npz") for j in range(len(args))]
    say("units where the poverty flag differs", max(float(x["differ"]) for x in d))
    return pd.DataFrame({k: np.concatenate([x[k] for x in d]) for k in d[0].files if k != "differ"})


def adam(A, T, S, C, w0, cap, epochs, batch, total):
    """The build's method, written again: signed error over the scale, steps on log weights, five times the start at most, one total."""
    B = A.T.tocsr()
    c, x, top = C / C.sum(), np.zeros(len(w0)), np.log(5.0)
    for t in range(epochs):
        if t % batch == 0:
            m1, m2 = np.zeros_like(x), np.zeros_like(x)
        k = t % batch + 1
        w = w0 * np.exp(x)
        r = (A @ w - T) / S
        g = w * (B @ (c / S * np.sign(r) * (np.abs(r) <= cap)))
        m1 += 0.1 * (g - m1)
        m2 += 0.001 * (g * g - m2)
        x = np.minimum(x - 0.02 * m1 / (1 - 0.9**k) / (np.sqrt(m2 / (1 - 0.999**k)) + 1e-8), top)
        if total:
            x = np.minimum(x + np.log(total / (w0 @ np.exp(x))), top)
    return w0 * np.exp(x)


def close(A, T, S, C, w0, cap, lam=0.002, delta=0.005, steps=700):
    """Another method: the weights closest to the start (relative entropy) that trade fit against distance; L-BFGS."""
    r0 = (A @ w0 - T) / S
    keep = np.flatnonzero(np.abs(r0) <= cap)
    A = A[keep]
    B, T, S, c = A.T.tocsr(), T[keep], S[keep], C[keep] / C.sum()
    M = w0.sum()
    p = w0 / M
    q = 1 / np.sqrt(p)

    def f(z):
        u = z * q
        e = np.exp(u)
        w = w0 * e
        r = (A @ w - T) / S
        h = np.sqrt(r * r + delta * delta)
        d = w.sum() / M - 1
        val = c @ (h - delta) + lam * (p @ (e * (u - 1) + 1)) + 5 * d * d
        g = w * (B @ (c * r / h / S)) + lam * p * e * u + 10 * d * w / M
        return val, g * q

    o = optimize.minimize(f, np.zeros(len(w0)), jac=True, method="L-BFGS-B", bounds=optimize.Bounds(-8 / q, np.log(5.0) / q), options={"maxiter": steps, "maxfun": 2 * steps, "maxcor": 20})
    return w0 * np.exp(o.x * q)


def measure(w, H, A, T, S, C, G, cap):
    """Plain sums, so that parts can be added up."""
    skip = {"id", "state", "cell", "earn", "pair"}
    x = {k: float(w @ H[k].to_numpy()) for k in H if k not in skip}
    k, cell = H["kids"].to_numpy(), H["cell"].to_numpy().astype(int)
    x["homes"], x["ww"] = float(w.sum()), float(w @ w)
    joined = H["pair"].to_numpy() > 0
    x["kid_homes_pair"], x["kid_homes_none"], x["kids_none"] = float(w[(k > 0) & joined].sum()), float(w[(k > 0) & ~joined].sum()), float((w * k)[~joined].sum())
    x["kids_4"] = float((w * k)[k >= 4].sum())
    for a, v in (("homes", 1), ("kids", k), ("poor_kids", H["poor_kids"].to_numpy()), ("snap_homes", H["snap_homes"].to_numpy()), ("full", H["full"].to_numpy())):
        x["cell_" + a] = np.bincount(cell, w * v, 9).round(0).tolist()
    r = np.minimum(np.abs(A @ w - T) / S, cap)
    for a in np.unique(G):
        x["miss_" + a] = [float((r * C)[G == a].sum()), float(C[G == a].sum()), int((r[G == a] < 0.1).sum()), int((G == a).sum())]
    return x


def job(k):
    F, jobs, H, base = STATE
    name, a = jobs[k]
    t = time.time()
    A, T, S, C, cap = (F["A"][a["rows"]].tocsr(), F["T"][a["rows"]].copy(), F["S"][a["rows"]].copy(), F["C"][a["rows"]].copy(), F["cap"])
    if "scale" in a:
        m = F["G"][a["rows"]] == "N"
        A = (sparse.diags(np.where(m, a["scale"], 1.0)) @ A).tocsr()
    w0 = a.get("w0", F["w0"])
    if a.get("how") == "close":
        w = close(A, T, S, C, w0, cap, steps=F["steps"])
    else:
        w = adam(A.astype(np.float32), T, S, C, w0, cap, F["epochs"], F["batch"], a.get("total", F["total"]))
    n = F["listed"]
    x = measure(w, H, F["A"][n], F["T"][n], F["S"][n], F["C"][n], F["G"][n], cap)
    x["sec"] = round(time.time() - t, 1)
    return name, x, (w if a.get("keep") else None)


def add_rows(F, H, w0, st, target_homes, target_people, c_us, share_kids, pep):
    """Own extra rows: other counts by state, homes by size, family rows, and cells."""
    F["extra"] = {}
    A, T, S, C, G = [F["A"]], [F["T"]], [F["S"]], [F["C"]], [F["G"]]
    o = len(F["T"])

    def put(name, xs, ts, cs, kind):
        nonlocal o
        A.append(sparse.vstack([sparse.csr_matrix(np.asarray(x, np.float32)) for x in xs]).tocsr())
        ts = np.asarray(ts, float)
        T.append(ts)
        S.append(np.maximum(np.abs(ts), 1))
        C.append(np.asarray(cs, float))
        G.append(np.array([kind] * len(xs), dtype=object))
        F["extra"][name] = np.arange(o, o + len(xs))
        o += len(xs)

    n = np.flatnonzero((F["G"] == "N") & np.isin(np.arange(o), F["listed"]))
    where = [F["place"][i] for i in n]
    for a in ("big", "needy", "mid", "told_or_big", "survey"):
        x = H[a].to_numpy()
        put(a, [x * (st == f) if f else x for f in where], F["T"][n], F["C"][n], "N")
    # Homes by size: USDA's national shares, tilted so that each state's own average size is met.
    k = np.append(np.arange(1, 6), 6.6)
    xs, ts, cs = [], [], []
    for f in sorted(target_homes):
        m = target_people[f] / target_homes[f]
        b = optimize.brentq(lambda b: (SIZES * np.exp(b * k) @ k) / (SIZES * np.exp(b * k)).sum() - m, -3, 3)
        s = SIZES * np.exp(b * k)
        s /= s.sum()
        for i in range(6):
            xs.append(H[f"size{i + 1}"].to_numpy() * (st == f))
            ts.append(s[i] * target_homes[f])
            cs.append(c_us[f] / 6)
    put("sizes", xs, ts, cs, "Z")
    b5 = {int(k): v[0] for k, v in json.loads((HERE / "b5.json").read_text()).items()}
    f5 = sorted(set(target_homes) & set(b5))
    x = (H["snap_k_1ad"] + H["snap_k_2ad"] + H["snap_k_0ad"]).to_numpy()
    put("young", [x * (st == f) for f in f5], [b5[f] * target_homes[f] for f in f5], [c_us[f] for f in f5], "Z")
    hk = H["kids"].to_numpy()
    e, nk, two = np.digitize(H["earn"].to_numpy(), [1, 30000, 75000.01]), np.minimum(hk, 4), H["pair"].to_numpy() > 0
    xs = [hk * ((nk == a) & (e == b)) for a in range(1, 5) for b in range(4)] + [hk * two, hk * ~two]
    ts = np.array([share_kids @ x for x in xs]) * pep
    put("family", xs, np.maximum(ts, 1), F["unit_c"] * np.sqrt(np.maximum(ts, 0)), "Z")
    cell = H["cell"].to_numpy().astype(int)
    u = sorted(set(cell.tolist()))
    xs = [(cell == q) * v for q in u for v in (1.0, hk)]
    ts = np.array([w0 @ x for x in xs])
    grow = [1.0, F["kids_grow"]] * len(u)
    put("cells", xs, ts * grow, np.full(len(xs), F["C"].max() * 3), "Z")
    F["A"], F["T"], F["S"], F["C"], F["G"] = sparse.vstack(A).tocsr(), np.concatenate(T), np.concatenate(S), np.concatenate(C), np.concatenate(G)


def common(F, more):
    n, G = F["listed"], F["G"]
    less = lambda g, *e: np.concatenate([n[~np.isin(G[n], list(g))]] + [F["extra"][q] for q in e])
    jobs = [("full", {"rows": n, "keep": True}), ("less N", {"rows": less("N"), "keep": True})]
    jobs += [("full, near", {"rows": n, "how": "close"}), ("less N, near", {"rows": less("N"), "how": "close"})]
    jobs += [(a, {"rows": less("N", a)}) for a in ("big", "needy", "mid", "told_or_big", "survey", "sizes")]
    jobs += [("full, cells", {"rows": less("", "cells")}), ("less N, cells", {"rows": less("N", "cells")})]
    jobs += [("full + family", {"rows": less("", "family")}), ("less N + family", {"rows": less("N", "family")}), ("sizes + family", {"rows": less("N", "sizes", "family")}), ("big + family", {"rows": less("N", "big", "family")}), ("survey + family", {"rows": less("N", "survey", "family")}), ("full + young", {"rows": less("", "young")}), ("full + young + family", {"rows": less("", "young", "family")})]
    return jobs + more(n, less)


def solve(say, F, jobs, H, res, out, part, procs=4):
    global STATE
    STATE = (F, jobs, H, None)
    kept = {}
    gc.collect()
    with mp.get_context("fork").Pool(procs) as pl:
        for name, x, w in pl.imap_unordered(job, range(len(jobs))):
            res["fits"][name] = x
            if w is not None:
                kept[name] = w
            if out:
                (out / f"{part}.json").write_text(json.dumps(res))
            say("fit", len(res["fits"]), "of", len(jobs), x["sec"])
    return kept


def national(disk, share, out, part, short):
    """Rows and refits of the first file. With short, only the two solves that the second file's start needs."""
    m = load("nat")
    say = m.say
    d = disk / "nat"
    d.mkdir(exist_ok=True)
    Path("nat").mkdir(exist_ok=True)
    os.chdir("nat")
    m.fetch(m.HUB + m.NAT + "calibration_diagnostics.json", "diag.json")
    if Path("../loc/homes.csv").exists():
        shutil.copy("../loc/homes.csv", "homes.csv")
    else:
        m.survey_table(d)
    child(m.prepare, d, share)
    z = np.load("w.npz")
    n = int(z["n"])
    H = engine(say, "nat", [(j, d) for j in range(n)], 4)
    A = sparse.hstack([sparse.load_npz(f"A{j}.npz") for j in range(n)]).tocsr()
    T = m.targets()
    I = pd.DataFrame([{a: t[a] for a in ("name", "target", "start", "final", "share", "scale")} for t in T])
    w0, w1 = z["w0"].astype(float), z["w1"].astype(float)
    a, b = np.abs((A @ w0) / I["start"] - 1), np.abs((A @ w1) / I["final"] - 1)
    full = share == 1
    good = (np.diff(A.indptr) > 0) & ((a < 0.05) | (not full))
    G = np.array([m.group_of(x) for x in I["name"]], dtype=object)
    G[~np.isin(G, list("NSDECRP"))] = "T"
    res = {"check": {"rows": len(I), "used": int(good.sum()), "share": float(I["share"][good].sum()), "start_0.001": int((a < 0.001).sum()), "final_0.001": int((b < 0.001).sum()), "homes": len(w0)}, "fits": {}}
    say("rows", res["check"])
    st = H["state"].to_numpy().astype(int)
    place = [int(t["md"]["state_fips"]) if t["md"].get("state_fips") else 0 for t in T]
    # Two rows of the same kind can hold the same place only once.
    F = {"A": A, "T": I["target"].to_numpy(float), "S": I["scale"].to_numpy(float), "C": I["share"].to_numpy(float), "G": G, "place": place, "listed": np.flatnonzero(good), "cap": 1.0, "w0": w0, "total": w0.sum(), "epochs": 1500 if full else 60, "steps": 700 if full else 40, "batch": 10**6, "unit_c": 1.946773312460909e-07}
    tot = lambda k: {place[i]: F["T"][i] for i in np.flatnonzero((G == k) & good) if place[i]}
    q = {place[i]: F["C"][i] for i in np.flatnonzero((G == "N") & good) if place[i]}
    hk = H["kids"].to_numpy()
    pep = 73.13e6 / (w0 @ hk)
    F["kids_grow"] = 1.0
    homes, people = tot("S"), tot("N")
    use = set(homes) & set(people)
    add_rows(F, H, w0, st, {f: homes[f] for f in use}, people, q, w0, pep)
    scale = lambda a: float(w0 @ H[a].to_numpy() / (w0 @ H["full"].to_numpy()))

    def more(n, less):
        us = [("sizes, national row only", {"rows": less("N", "us")})]
        us += [("E not by number", {"rows": np.concatenate([n[~(F["split"] | F["by_band"])[n]], F["extra"]["bands"]])}), ("less E bands", {"rows": n[~F["by_band"][n]]}), ("less E by number, state", {"rows": n[~F["split"][n]]}), ("less P", {"rows": less("P")})]
        return us + [(f"flat {a}", {"rows": n, "scale": scale(a)}) for a in ("big", "mid", "survey")] + [("less D", {"rows": less("D")}), ("less ND", {"rows": less("ND")}), ("less E", {"rows": less("E")}), ("less C", {"rows": less("C")}), ("big, near", {"rows": less("N", "big"), "how": "close"}), ("survey, near", {"rows": less("N", "survey"), "how": "close"}), ("mid, near", {"rows": less("N", "mid"), "how": "close"})]

    us = [i for i in np.flatnonzero((G == "S") & good) if not place[i]]
    if us:
        k = len(F["T"])
        F["A"] = sparse.vstack([F["A"]] + [sparse.csr_matrix(H[f"size{b}"].to_numpy(np.float32)) for b in range(1, 7)]).tocsr()
        t = SIZES / SIZES.sum() * F["T"][us[0]]
        F["T"], F["S"], F["G"] = np.append(F["T"], t), np.append(F["S"], t), np.append(F["G"], np.array(["Z"] * 6, dtype=object))
        F["C"] = np.append(F["C"], np.full(6, F["C"][us[0]]))
        F["extra"]["us"] = np.arange(k, k + 6)
    # Rows split by number of children, summed over one, two and three or more.
    names = I["name"].to_numpy(dtype=str)
    split = np.array(["child" in x.split(".")[-1] and "eitc" in x for x in names])
    bands = {}
    for i, x in enumerate(names):
        q1 = re.search(r"table_2_5\.eitc_by_agi_children\.(one|two|three_or_more)_qualifying_child(ren)?\.(.+)$", x)
        if q1 and good[i]:
            bands.setdefault(q1[3], []).append(i)
    say("bands", len(bands), sorted({len(x) for x in bands.values()}), int(split.sum()))
    k = len(F["T"])
    F["A"] = sparse.vstack([F["A"]] + [sparse.csr_matrix(F["A"][x].sum(axis=0)) for x in bands.values()]).tocsr()
    t = np.array([F["T"][x].sum() for x in bands.values()])
    F["C"] = np.append(F["C"], [F["C"][x].sum() for x in bands.values()])
    F["T"], F["S"], F["G"] = np.append(F["T"], t), np.append(F["S"], t), np.append(F["G"], np.array(["E"] * len(t), dtype=object))
    F["extra"]["bands"] = np.arange(k, k + len(t))
    F["split"] = split
    F["by_band"] = np.isin(np.arange(len(names)), np.concatenate(list(bands.values())))
    n = F["listed"]
    look = lambda w: measure(w, H, F["A"][n], F["T"][n], F["S"][n], F["C"][n], F["G"][n], 1.0)
    res["fixed"] = {"start": look(w0), "published": look(w1)}
    res["scale"] = {a: scale(a) for a in ("big", "needy", "mid", "told_or_big", "survey")}
    jobs = common(F, more)
    if short:
        jobs = [j for j in jobs if j[0] in ("full", "less N")]
    kept = solve(say, F, jobs, H, res, None if short else out, part)
    back = {"id": H["id"].to_numpy().astype(np.int64), "w0": w0, "w1": w1, **kept}
    os.chdir("..")
    return res, back


def places(m, T):
    """The state of each row."""
    f = np.zeros(len(T), int)
    for key, levels in m.plan(T).items():
        for lev, rows in levels.items():
            for code, i in rows.items():
                f[i] = code if lev == "state" else code // 100 if lev == "cd" else code // 1000
    return f


def block(disk, share, out, part, b):
    """One eighth of the second file: whole states, so that no row is cut."""
    m = load("loc")
    say = m.say
    d = disk / "loc"
    d.mkdir(exist_ok=True)
    Path("loc").mkdir(exist_ok=True)
    os.chdir("loc")
    m.fetch(m.HUB + m.LOC + "calibration_diagnostics.json", "diag.json")
    m.survey_table(d).to_csv("cover.csv", index=False)
    child(m.prepare, d, 1.0 if share == 1 else 0.05)
    z = np.load("w.npz")
    s = m.Store(d / "d.h5", d)
    q = s.read("household", ["household_id", "state_fips"], z["use"])
    s.close()
    st, hid = pd.to_numeric(q["state_fips"]).to_numpy().astype(int), q["household_id"].to_numpy().astype(np.int64)
    n = pd.Series(st).value_counts()
    load_, mine_ = np.zeros(BLOCKS), {}
    for f, k in n.items():
        i = int(load_.argmin())
        load_[i] += k
        mine_[int(f)] = i
    sel = np.flatnonzero(np.array([mine_[x] for x in st]) == b)
    os.chdir("..")
    nat, back = national(disk, share, None, part, True)
    os.chdir("loc")
    acs = z["acs"]
    half = z["w0"][~acs].sum()
    at = pd.Index(back["id"]).get_indexer(hid)
    starts = {}
    for k in ("w1", "full", "less N"):
        x = np.where(at >= 0, back[k][at], 0.0) * ~acs
        x = np.where(~acs & (x <= 0), z["w0"] * back["w1"].sum() / half, x) if share != 1 else x
        starts[k] = np.where(acs, z["w0"], x * half / x.sum())[sel]
    say("block", b, "homes", len(sel), "of", len(st), "start again within", float(np.abs(starts["w1"] / z["w0"][sel] - 1).max()))
    use = z["use"][sel]
    parts = [use[i : i + m.SIZE] for i in range(0, len(use), m.SIZE)]
    H = engine(say, "loc", [(j, d, x) for j, x in enumerate(parts)], 4)
    assert (H["id"].to_numpy().astype(np.int64) == hid[sel]).all()
    os.unlink(d / "d.h5")
    T = m.targets()
    nT = len(T)
    R, C, V, lo = [], [], [], 0
    for j, x in enumerate(parts):
        r = np.load(f"r{j}.npz")
        R.append(r["R"]); C.append(r["C"] + lo); V.append(r["V"])
        lo += len(x)
    A = sparse.coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(2 * nT, len(use))).tocsr()
    I = pd.DataFrame([{a: t[a] for a in ("name", "target", "start", "final", "share", "scale")} for t in T])
    w0, w1, own = z["w0"][sel], z["w1"][sel], z["own"][sel]
    f = places(m, T)
    here = np.isin(f, [k for k, v in mine_.items() if v == b])
    x, y = (A @ w0)[:nT], (A @ w0)[nT:]
    alt = np.abs(y - I["start"]) < np.abs(x - I["start"])
    A = A[np.where(alt, np.arange(nT) + nT, np.arange(nT))].tocsr()
    a, c = np.abs((A @ w0) / I["start"] - 1), np.abs((A @ w1) / I["final"] - 1)
    full = share == 1
    good = here & (np.diff(A.indptr) > 0) & ((a < 0.05) | (not full))
    G = np.array([m.group_of(t["name"], t["md"]) for t in T], dtype=object)
    usd = np.array([t["name"].startswith("usda_snap") and t["name"].endswith("total_benefits") for t in T])
    G[usd] = "D"
    split = np.array(["child" in t["name"].split(".")[-1] and "eitc" in t["name"] for t in T])
    G[~np.isin(G, list("NSDECRPA"))] = "T"
    res = {"nat": nat, "check": {"rows": int(here.sum()), "used": int(good.sum()), "start_0.001": int((a[here] < 0.001).sum()), "final_0.001": int((c[here] < 0.001).sum()), "homes": len(use)}, "fits": {}}
    say("rows", res["check"])
    w_state = H["state"].to_numpy().astype(int)
    F = {"A": A, "T": I["target"].to_numpy(float), "S": I["scale"].to_numpy(float), "C": I["share"].to_numpy(float), "G": G, "place": f, "listed": np.flatnonzero(good), "cap": 10.0, "w0": w0, "total": None, "epochs": 1500 if full else 60, "steps": 700 if full else 40, "batch": 400, "unit_c": 2.2565823181947824e-07, "kids_grow": 1.0}
    tot = lambda k: {int(f[i]): F["T"][i] for i in np.flatnonzero((G == k) & good)}
    q = {int(f[i]): F["C"][i] for i in np.flatnonzero((G == "N") & good)}
    base = own * acs[sel]
    pep = (w1 @ H["kids"].to_numpy()) / max(base @ H["kids"].to_numpy(), 1)
    homes, people = tot("S"), tot("N")
    use_ = set(homes) & set(people)
    add_rows(F, H, w0, w_state, {k: homes[k] for k in use_}, people, q, base, pep)

    def more(n, less):
        x = [("full, one total", {"rows": n, "total": float(w1.sum())}), ("less N, one total", {"rows": less("N"), "total": float(w1.sum())})]
        x += [("full, start again", {"rows": n, "w0": starts["full"]}), ("less N, start less N", {"rows": less("N"), "w0": starts["less N"]}), ("full, start less N", {"rows": n, "w0": starts["less N"]})]
        x += [("less " + g, {"rows": less(g)}) for g in ("SD", "D", "E", "C", "EC", "A", "P")]
        x += [("less E totals", {"rows": n[~((F["G"][n] == "E") & ~split[n])]}), ("less E by number", {"rows": n[~split[n]]})]
        return x + [("less N, survey start", {"rows": less("N"), "w0": own}), ("full, survey start", {"rows": n, "w0": own})]

    n = F["listed"]
    look = lambda w: measure(w, H, F["A"][n], F["T"][n], F["S"][n], F["C"][n], F["G"][n], 10.0)
    res["fixed"] = {"start": look(w0), "published": look(w1), "own": look(own), "start again": look(starts["full"]), "start less N": look(starts["less N"])}
    solve(say, F, common(F, more), H, res, out, part)
    os.chdir("..")


def main(part, out):
    """pa: first file; p0 to p7: eighths of the second; pat, p0t: tiny trials."""
    print("start", part, flush=True)
    m = load("nat")
    disk = m.room()
    share = 0.02 if part.endswith("t") else 1.0
    import policyengine_us

    f = [x for x in Path(policyengine_us.__file__).parent.glob("parameters/gov/usda/snap/income/deductions/utility/*.yaml")]
    for x in f:
        if "always" in x.name:
            print(x.name, x.read_text()[:3500], flush=True)
    if part[1] == "a":
        res, _ = national(disk, share, out, part, False)
        (out / f"{part}.json").write_text(json.dumps(res))
    else:
        block(disk, share, out, part, int(part[1]))
    m.say("end")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]).resolve())

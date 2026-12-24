"""Run the model on a sample of a public US file and tabulate it. usage: score.py <part> <output folder>"""

import gc
import json
import re
import resource
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

HF = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/"
NF = "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z"
ND = "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z"
PART = {"p0": NF, "p1": ND, "p2": NF, "p3": NF, "p4": ND}
SMALL = {"p0": 0.4, "p1": 0.4, "p2": 0.04, "p3": 0.4, "p4": 0.4}
T0 = time.time()
FIPS = dict(zip("al ak az ar ca co ct de dc fl ga hi id il in ia ks ky la me md ma mi mn ms mo mt ne nv nh nj nm ny nc nd oh ok or pa ri sc sd tn tx ut vt va wa wv wi wy".split(), [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56]))
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")


def say(*a):
    print(f"[{time.time() - T0:6.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:4.1f}G]", *a, flush=True)


def fetch(url, name):
    with urllib.request.urlopen(url) as r, open(name, "wb") as f:
        while b := r.read(1 << 22):
            f.write(b)
    say("fetched", name)
    return name


def money(s):
    m = re.fullmatch(r"(\d+)([km]?)", s)
    return float(m[1]) * {"": 1, "k": 1e3, "m": 1e6}[m[2]]


def cut(s):
    if s in ("all", "total"):
        return -np.inf, np.inf
    if s.startswith("under_"):
        return -np.inf, money(s[6:])
    if s.endswith("_plus"):
        return money(s[:-5]), np.inf
    a, b = s.split("_to_")
    return money(a), money(b)


def main(part, out):
    rng = np.random.default_rng(3)
    folder = PART[part]
    path = fetch(HF + folder + "/microcosm_us_2024.h5", "f.h5")
    z = np.load(fetch(HF + folder + "/microcosm_us_2024_calibration.npz", "f.npz"), allow_pickle=True)
    w0, w1 = z["initial_household_weight"].astype(float), z["household_weight"].astype(float)
    with pd.HDFStore(path, "r") as s:
        t = {k: s[k] for k in ("household", "person") + GROUPS}
    p = t["person"]
    pos = pd.Index(t["household"]["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    age = p["age"].to_numpy(float)
    _, inv = np.unique(p["person_spm_unit_id"].to_numpy(), return_inverse=True)
    k = np.bincount(inv, age < 18).astype(int)
    most = np.zeros(len(w0), int)
    np.maximum.at(most, pos, k[inv])
    pr = np.select([most >= 3, most >= 1], [1.0, 0.5], 0.15) * SMALL[part]
    take = rng.random(len(w0)) < pr
    say("homes taken", int(take.sum()), "of", len(w0))
    keep = take[pos]
    d = {"household": t["household"][take].copy(), "person": p[keep].copy()}
    for g in GROUPS:
        d[g] = t[g][np.isin(t[g][f"{g}_id"].to_numpy(), d["person"][f"person_{g}_id"].to_numpy())].copy()
    W0, W1 = w0[take] / pr[take], w1[take] / pr[take]
    d["household"]["household_weight"] = W1
    del t, p, inv, k
    gc.collect()
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    sim = Microsimulation(dataset=USSingleYearDataset(**d, time_period=2024))
    say("loaded")
    get = lambda v, per=2024: np.array(sim.calculate(v, per))
    p, hh = d["person"], d["household"]
    nh = len(hh)
    pos = pd.Index(hh["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    uid = {g: get(f"{g}_id").astype(np.int64) for g in ("tax_unit", "spm_unit")}
    mem = {g: pd.Index(uid[g]).get_indexer(p[f"person_{g}_id"].to_numpy().astype(np.int64)) for g in uid}
    assert all((m >= 0).all() for m in mem.values())
    home = {g: np.zeros(len(uid[g]), int) for g in uid}
    for g in uid:
        home[g][mem[g]] = pos
    age = p["age"].to_numpy(float)
    nt, ns = len(uid["tax_unit"]), len(uid["spm_unit"])
    kids = np.bincount(mem["spm_unit"], age < 18, ns).astype(int)
    size = np.bincount(mem["spm_unit"], minlength=ns)
    tsize = np.bincount(mem["tax_unit"], minlength=nt)
    tk = np.bincount(mem["tax_unit"], age < 18, nt).astype(int)
    wage = np.bincount(mem["spm_unit"], p["employment_income_before_lsr"].to_numpy(float), ns)
    twage = np.bincount(mem["tax_unit"], p["employment_income_before_lsr"].to_numpy(float), nt)
    var = {}
    for v in ("tax_unit_is_filer", "adjusted_gross_income", "ctc", "ctc_limiting_tax_liability", "refundable_ctc", "eitc", "eitc_child_count", "income_tax_before_credits", "taxable_income"):
        try:
            var[v] = get(v).astype(float)
            say(v, float(var[v].sum()))
        except Exception as e:
            print("no", v, repr(e)[:200])
    on = 0.75 * (get("snap", "2024-02").astype(float) > 0) + 0.25 * (get("snap", "2024-11").astype(float) > 0)
    del sim
    gc.collect()
    say("model done")
    filer = var["tax_unit_is_filer"] > 0
    agi = var["adjusted_gross_income"]
    line19 = np.maximum(np.minimum(var["ctc"], var["ctc_limiting_tax_liability"]), 0)
    state = hh["state_fips"].to_numpy(int)
    th, sh = home["tax_unit"], home["spm_unit"]
    val = {
        "return_count": np.ones(nt), "tax_filer_individual_count": tsize.astype(float), "ctc_claims": line19 > 0, "ctc_amount": line19, "actc_claims": var["refundable_ctc"] > 0, "actc_amount": var["refundable_ctc"],
        "adjusted_gross_income": agi, "wages_salaries_amount": twage, "wages_salaries_returns": twage > 0, "eitc_claims": var["eitc"] > 0, "eitc_amount": var["eitc"], "eitc_returns": var["eitc"] > 0, "eitc_total": var["eitc"],
        "taxable_income_amount": var["taxable_income"], "taxable_income_returns": var["taxable_income"] > 0, "income_tax_before_credits_returns": var["income_tax_before_credits"] > 0, "income_tax_before_credits_amount": var["income_tax_before_credits"],
    }
    val = {a: np.asarray(b, float) for a, b in val.items()}
    ec = np.minimum(var["eitc_child_count"], 3)
    nkid = {"no": 0, "one": 1, "two": 2, "three": 3}
    postal = {v: a for a, v in FIPS.items()}

    def column(name, everyone):
        """One target as a column over homes, or None."""
        m = name.split("@")[0].split(".")
        f = np.ones(nt, bool) if everyone else filer
        if m[0] == "census_pep":
            b = m[-2]
            lo, hi = cut(b)
            hi = hi + 1 if np.isfinite(hi) else hi
            x = np.bincount(pos, (age >= lo) & (age < hi), nh)
            if "state_resident_population" in m:
                x = x * (state == int(m[-3]))
            return "ages", x
        if m[0] == "usda_snap" and m[-1] in ("average_monthly_households", "average_monthly_persons"):
            x = np.bincount(sh, on * (size if m[-1].endswith("persons") else 1), nh)
            if m[-2] in FIPS:
                x = x * (state == FIPS[m[-2]])
            elif m[-2] != "national_total":
                return None
            return ("food people" if m[-1].endswith("persons") else "food homes"), x
        if m[0] != "irs_soi" or m[-1] not in val:
            return None
        v = val[m[-1]].copy()
        q = f.copy()
        g = None
        st = None
        if m[2] == "table_2_5" and m[3] == "eitc_by_agi_children":
            lo, hi = cut(m[5])
            q &= (ec == nkid[m[4].split("_")[0]]) & (agi >= lo) & (agi < hi)
            g = "eitc by kids"
        elif m[2] == "historic_table_2" and m[3] in ("state_agi", "state_broad"):
            lo, hi = cut(m[5])
            q &= (agi >= lo) & (agi < hi)
            st = FIPS.get(m[4])
        elif m[2] == "historic_table_2" and m[3] == "us" and m[4] == "all":
            pass
        elif m[2] in ("table_1_1", "table_1_4") and m[3] == "all":
            pass
        elif m[2] == "table_1_2" and m[3] == "all_returns":
            pass
        else:
            return None
        if st is None and m[2] == "historic_table_2" and m[3] != "us":
            return None
        x = np.bincount(th, np.where(q, v, 0), nh)
        if st is not None:
            x = x * (state == st)
        if g is None:
            g = "people on returns" if m[-1] == "tax_filer_individual_count" else "child credits" if "ctc" in m[-1] else "eitc" if "eitc" in m[-1] else "returns" if m[-1] == "return_count" else "other tax"
        return g, x

    def eitc_state(name, everyone):
        m = name.split("@")[0].split(".")
        if len(m) < 7 or m[3] != "state_eitc" or m[4] not in FIPS:
            return None
        s = m[-1]
        q = np.ones(nt, bool) if everyone else filer.copy()
        g = "eitc"
        for a, n in (("eitc_no_children", 0), ("eitc_one_child", 1), ("eitc_two_children", 2), ("eitc_three_or_more_children", 3)):
            if s.startswith(a):
                q &= ec == n
                g = "eitc by kids"
        v = var["eitc"] if s.endswith("amount") else (var["eitc"] > 0).astype(float)
        return g, np.bincount(th, np.where(q, v, 0), nh) * (state == FIPS[m[4]])

    def rows(which, everyone):
        doc = json.load(open(fetch(HF + which + "/calibration_diagnostics.json", "d.json")))
        cols, info = [], []
        for r in doc["targets"]:
            n = r["target_name"]
            try:
                c = eitc_state(n, everyone) or column(n, everyone)
            except (KeyError, ValueError, TypeError, IndexError):
                c = None
            if c is None or not r["target"]:
                continue
            cols.append(sparse.csr_matrix(c[1]))
            info.append([n, c[0], r["target"], r["initial_estimate"], r["final_estimate"], r["target_loss_weight_share"]])
        A = sparse.vstack(cols).tocsr()
        I = pd.DataFrame(info, columns=["name", "group", "target", "start", "final", "share"])
        I["my_start"], I["my_final"] = A @ W0, A @ W1
        return A, I

    everyone = folder == ND
    A, I = rows(folder, everyone)
    say("rows", A.shape, A.nnz)
    res = {"file": folder, "homes": nh, "check": {}, "engine_note": "own"}
    for g, q in I.groupby("group"):
        res["check"][g] = {"rows": len(q), "share": float(q["share"].sum()), "start/target": float(q["start"].sum() / q["target"].sum()), "mine": float(q["my_start"].sum() / q["target"].sum()), "final/target": float(q["final"].sum() / q["target"].sum()), "mine_final": float(q["my_final"].sum() / q["target"].sum())}
    # Where the big units lose: by receipt, filing, wages, children.
    bk = np.minimum(kids, 5)
    band = np.digitize(wage, [1, 30000, 75000.01])
    tab = {}
    a0, a1 = W0[sh], W1[sh]
    filing = np.zeros(ns, bool)
    first = np.zeros(ns, int)
    first[mem["spm_unit"]] = mem["tax_unit"]
    np.logical_or.at(filing, mem["spm_unit"], filer[mem["tax_unit"]])
    credit = np.zeros(ns, bool)
    np.logical_or.at(credit, mem["spm_unit"], (var["eitc"] > 0)[mem["tax_unit"]])
    actc = np.zeros(ns, bool)
    np.logical_or.at(actc, mem["spm_unit"], (var["refundable_ctc"] > 0)[mem["tax_unit"]])
    food = on > 0
    for nm, key in (("food", food), ("filing", filing), ("eitc", credit), ("actc", actc), ("food_eitc", food * 2 + credit), ("band", band), ("food_band", food * 4 + band), ("all", np.zeros(ns, int))):
        key = np.asarray(key, int)
        for v in np.unique(key):
            for j in range(6):
                q = (key == v) & (bk == j)
                if q.any():
                    tab[f"{nm}|{v}|{j}"] = [int(q.sum()), float(a0[q].sum()), float(a1[q].sum())]
    res["losses"] = tab

    n4 = np.bincount(sh, kids * (kids >= 4), nh).astype(float)
    n1 = np.bincount(sh, kids, nh).astype(float)
    wb = np.digitize(wage, [30000, 75000.01])
    n4b = [np.bincount(sh, kids * (kids >= 4) * (wb == b), nh).astype(float) for b in range(3)]
    n1b = [np.bincount(sh, kids * (wb == b), nh).astype(float) for b in range(3)]
    hs = lambda w: [float(w @ n4 / (w @ n1))] + [float(w @ x / (w @ y)) for x, y in zip(n4b, n1b)]
    res["share_start"], res["share_final"] = hs(W0), hs(W1)

    def solve(A, target, share, epochs=1500, lr=0.02, cap=1.0, top=5.0):
        scale = np.maximum(np.abs(target), 1)
        c = share / share.sum()
        At = A.T.tocsr()
        u = np.zeros(nh)
        m, v = np.zeros(nh), np.zeros(nh)
        mass = W0.sum()

        def weights(u):
            w = W0 * np.exp(np.minimum(u, np.log(top)))
            for _ in range(3):
                w = np.minimum(w * (mass / w.sum()), top * W0)
            return w

        for i in range(1, epochs + 1):
            w = weights(u)
            r = (A @ w - target) / scale
            g = At @ (np.where(np.abs(r) < cap, np.sign(r), 0) * c / scale)
            g = (g - (g @ w) / mass) * w
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            u = np.minimum(u - lr * (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.999**i)) + 1e-8 * np.sqrt(v.max() + 1e-300)), np.log(top))
        w = weights(u)
        r = np.abs(A @ w - target) / scale
        return w, float((c * np.minimum(r, cap)).sum()), r

    if part in ("p3", "p4"):
        # Refits with the count of returns taken over the units that file, or over every unit, and with two groups of rows in or out.
        def record(n, A, T, C, g):
            w, loss, r = solve(A, T, C)
            res["refits"][n] = {"share": hs(w), "loss": loss, "rows": int(A.shape[0]), "within10": float((r < 0.1).mean()), "groups": {str(a): float(np.average(np.minimum(r[g == a], 1), weights=C[g == a])) for a in np.unique(g)}, "kids_by_n": np.bincount(bk[bk > 0], (w[sh] * kids)[bk > 0], 6).tolist()}
            say("refit", n)
            (out / f"{part}.json").write_text(json.dumps(res))
            return w

        res["refits"] = {}
        B, J = rows(NF, False)
        B2, J2 = rows(NF, True)
        assert (J["name"] == J2["name"]).all()
        g = J["group"].to_numpy()
        T, C = J["target"].to_numpy(float), J["share"].to_numpy(float)
        ret = g == "returns"
        order = np.arange(len(g))
        stack = sparse.vstack([B, B2]).tocsr()
        two = np.isin(g, ["people on returns", "food people"])
        for nm, pick in (("filers", order), ("every unit", np.where(ret, order + len(g), order))):
            M = stack[pick]
            for nn, q in (("in", np.ones(len(g), bool)), ("out", ~two)):
                record(f"returns over {nm}, two groups {nn}", M[np.flatnonzero(q)], T[q], C[q], g[q])
        q = ~two & ~np.isin(g, ["child credits", "eitc", "eitc by kids"])
        record("returns over filers, two groups and credits out", B[np.flatnonzero(q)], T[q], C[q], g[q])
        return
    # Refits on the rows that can be built, with groups of rows left out or added.
    other = ND if folder == NF else NF
    grp = I["group"].to_numpy()
    T, C = I["target"].to_numpy(float), I["share"].to_numpy(float)
    runs = {"all rows": np.ones(len(I), bool)}
    if folder == NF:
        runs |= {
            "without people on returns": grp != "people on returns", "without food people": grp != "food people", "without both": ~np.isin(grp, ["people on returns", "food people"]),
            "without child credits and eitc": ~np.isin(grp, ["child credits", "eitc", "eitc by kids"]), "without returns": grp != "returns", "without food homes and people": ~np.isin(grp, ["food people", "food homes"]),
        }
    res["refits"] = {}

    def record(n, A, T, C, g):
        w, loss, r = solve(A, T, C)
        res["refits"][n] = {"share": hs(w), "loss": loss, "rows": int(A.shape[0]), "within10": float((r < 0.1).mean()), "groups": {str(a): float(np.average(np.minimum(r[g == a], 1), weights=C[g == a])) for a in np.unique(g)}, "kids_by_n": np.bincount(bk[bk > 0], (w[sh] * kids)[bk > 0], 6).tolist()}
        say("refit", n)
        (out / f"{part}.json").write_text(json.dumps(res))
        return w

    for n, q in runs.items():
        record(n, A[np.flatnonzero(q)], T[q], C[q], grp[q])
    # A hold on the children in big units, at the start's share of all children.
    kt = float(I.loc[I["name"].str.contains("national_resident_population_age.0_to_4|national_resident_population_age.5_to_9|national_resident_population_age.10_to_14"), "target"].sum())
    share0 = res["share_start"][0]
    goal = share0 * float(W1 @ n1)
    A4 = sparse.vstack([A, sparse.csr_matrix(n4)]).tocsr()
    for s in (0.001, 0.004):
        record(f"all rows and a hold, share {s}", A4, np.append(T, goal), np.append(C, s * C.sum()), np.append(grp, "hold"))
    if folder == ND:
        B, J = rows(other, False)
        gj = J["group"].to_numpy()
        res["other_check"] = {g: [len(q), float(q["my_start"].sum() / q["target"].sum())] for g, q in J.groupby("group")}
        for n, add in {"with people on returns": ["people on returns"], "with food people": ["food people"], "with both": ["people on returns", "food people"]}.items():
            q = np.isin(gj, add)
            record(n, sparse.vstack([A, B[np.flatnonzero(q)]]).tocsr(), np.append(T, J["target"].to_numpy(float)[q]), np.append(C, J["share"].to_numpy(float)[q]), np.append(grp, gj[q]))
        record("the other file's rows", B, J["target"].to_numpy(float), J["share"].to_numpy(float), gj)
    (out / f"{part}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
    say("end")

"""Run the model on a sample of a public US file and tabulate it. usage: score.py <part> <output folder>"""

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
PART = {"p0": NF, "p1": NF, "p2": NF}
SMALL = {"p0": 0.4, "p1": 0.4, "p2": 0.04}
SEED = {"p0": 3, "p1": 11, "p2": 3}
RET = 153076443 / 160602107  # IRS Table 4.3 (returns without dependents' own) over Table 1.1, tax year 2023
ACS = {"1-2": 29932615.0, "3-4": 6718699.0, "5+": 674564.0}  # ACS 2024 1-year B17012, US
UNIT = 1.946773312460909e-07  # loss share per square root of a count row, from the public record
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
    rng = np.random.default_rng(SEED[part])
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
    del t, p
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    sim = Microsimulation(dataset=USSingleYearDataset(**d, time_period=2024))
    say("loaded")
    get = lambda v, per=2024: np.asarray(sim.calculate(v, per).values if hasattr(sim.calculate(v, per), "values") else sim.calculate(v, per))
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
    months = [get("snap", f"2024-{m:02d}").astype(float) for m in range(1, 13)]
    on = np.mean([m > 0 for m in months], axis=0)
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

    # Homes by children, by earnings, for the new rows and for the report.
    hk = np.bincount(pos, age < 18, nh).astype(int)
    pay = sum(p[c].to_numpy(float) for c in ("employment_income_before_lsr", "self_employment_income_before_lsr") if c in p)
    earn = np.bincount(pos, np.abs(pay), nh)
    group = {"1-2": (hk >= 1) & (hk <= 2), "3-4": (hk == 3) | (hk == 4), "5+": hk >= 5}
    idle = (hk > 0) & (earn <= 0)
    nk = np.minimum(hk, 4)
    unit = p["person_marital_unit_id"].to_numpy()
    lead = p["is_household_head"].fillna(False).astype(bool).to_numpy()
    _, ui = np.unique(unit, return_inverse=True)
    pair = np.bincount(ui)[ui] >= 2
    couple = np.zeros(nh, bool)
    couple[pos[lead & pair]] = True
    status = np.asarray(sim.calculate("filing_status", 2024)).astype(str)
    tkid = tk > 0
    res["heads"] = [int(lead.sum()), int((np.bincount(pos, lead, nh) == 1).sum()), nh]
    eb = np.digitize(earn, [1, 30000, 75000.01])

    def solve(A, target, share, epochs=1500, lr=0.02, cap=1.0, top=5.0, dead=None, lam=0.0):
        scale = np.maximum(np.abs(target), 1)
        c = share / share.sum()
        dead = np.zeros(len(target)) if dead is None else dead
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
            g = At @ (np.where((np.abs(r) < cap) & (np.abs(r) > dead), np.sign(r), 0) * c / scale)
            if lam:
                g = g + lam * 2 * (w / W0 - 1) / mass
            g = (g - (g @ w) / mass) * w
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            u = np.minimum(u - lr * (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.999**i)) + 1e-8 * np.sqrt(v.max() + 1e-300)), np.log(top))
        return weights(u)

    B, J = rows(NF, False)
    g = J["group"].to_numpy()
    name = J["name"].to_numpy(str)
    T, C = J["target"].to_numpy(float), J["share"].to_numpy(float)
    res["refits"] = {}

    def look(w):
        r = np.minimum(np.abs(B @ w - T) / np.maximum(np.abs(T), 1), 1)
        q = {"share": hs(w), "loss_on_todays_rows": float((r * C).sum() / C.sum()), "within10": float((r < 0.1).mean()), "groups": {str(a): float(np.average(r[g == a], weights=C[g == a])) for a in np.unique(g)}, "ratio": {str(a): float((B[np.flatnonzero(g == a)] @ w).sum() / T[g == a].sum()) for a in np.unique(g)}}
        q["homes"] = {a: float(w @ b) for a, b in group.items()}
        q["children"] = float(w @ hk)
        q["couple_homes_with_children"], q["other_homes_with_children"] = float(w @ ((hk > 0) & couple)), float(w @ ((hk > 0) & ~couple))
        q["children_in_couple_homes"] = float(w @ (hk * couple) / (w @ hk))
        q["returns"] = {a: float(w @ np.bincount(th, filer & (status == a), nh)) for a in np.unique(status)}
        q["cells"] = [[float(w @ (hk * ((nk == a) & (eb == b)))) for b in range(4)] for a in range(1, 5)]
        q["children_no_earnings"] = float(w @ (hk * idle) / (w @ hk))
        q["children_no_earnings_homes_3+"] = float(w @ (hk * idle * (hk >= 3)) / (w @ (hk * idle)))
        q["distance"] = float(((w - W0) ** 2 / W0).sum() / W0.sum())
        q["effective"] = float(w.sum() ** 2 / (w**2).sum())
        nn = "irs_soi.ty2023.historic_table_2.us.all.tax_filer_individual_count"
        i = [k for k, x in enumerate(name) if x.startswith(nn)]
        j = [k for k, x in enumerate(name) if x.startswith("irs_soi.ty2023.table_1_1.all.return_count")]
        if i and j:
            q["people_per_return"] = float((B[i[0]] @ w)[0] / (B[j[0]] @ w)[0])
        for a in ("eitc_one_child_claims", "eitc_two_children_claims", "eitc_three_or_more_children_claims"):
            k = [x for x, y in enumerate(name) if y.split("@")[0].endswith(a)]
            if k:
                q[a] = float((B[k] @ w).sum() / T[k].sum())
        return q

    res["start"], res["finished"] = look(W0), look(W1)
    ends = np.array([x.split("@")[0].split(".")[-1] for x in name])
    allret = (ends == "return_count") & np.array(["state_agi" not in x for x in name])
    res["return_rows_moved"] = int(allret.sum())
    people = g == "people on returns"
    food = g == "food people"
    eitc = np.isin(g, ["eitc", "eitc by kids"])
    credit = eitc | (g == "child credits")
    T2 = np.where(allret, T * RET, T)
    # Family rows: homes with children by number, US at the ACS count and each state at its own start share of it.
    X, XT = [], []
    for a, b in group.items():
        b = b.astype(float)
        k = ACS[a] / float(W0 @ b)
        X.append(sparse.csr_matrix(b)), XT.append(ACS[a])
        for f in FIPS.values():
            y = b * (state == f)
            if W0 @ y > 0:
                X.append(sparse.csr_matrix(y)), XT.append(float(W0 @ y) * k)
    F, FT = sparse.vstack(X).tocsr(), np.array(XT)
    FC = UNIT * np.sqrt(FT)
    y = idle.astype(float)
    I1, IT = sparse.csr_matrix(y), np.array([float(W0 @ y)])
    F2, FT2, FC2 = sparse.vstack([F, I1]).tocsr(), np.r_[FT, IT], np.r_[FC, UNIT * np.sqrt(IT)]
    res["family_rows"] = {"rows": len(FT), "loss_share": float(FC.sum() / (FC.sum() + 1)), "start": float((F @ W0).sum() / FT.sum())}

    def record(n, A, t, c, **kw):
        w = solve(A, t, c, **kw)
        q = look(w)
        q["family_miss"] = float(np.average(np.minimum(np.abs(F @ w - FT) / FT, 1), weights=FC))
        res["refits"][n] = q
        say("refit", n)
        (out / f"{part}.json").write_text(json.dumps(res))

    ok = np.ones(len(g), bool)
    pick = lambda q: np.flatnonzero(q)
    join = lambda t, q=ok, f=F, ft=FT, fc=FC, k=1.0: (sparse.vstack([B[pick(q)], f]).tocsr(), np.r_[t[q], ft], np.r_[C[q], k * fc])
    # IRS Table 4.3 (returns without dependents' own) over Tables 1.1 and 1.3, tax year 2023.
    whole = np.array(["state_agi" not in x for x in name])
    WAGE, INC, PAY = 121665836 / 128591050, 127394785 / 129936420, 10124883257 / 10204095705
    wret = (ends == "wages_salaries_returns") & whole
    T3 = np.where(allret, T * RET, np.where(wret, T * WAGE, np.where((ends == "taxable_income_returns") & whole, T * INC, np.where((ends == "wages_salaries_amount") & whole, T * PAY, T))))
    res["rows_moved"] = [int(allret.sum()), int(wret.sum())]
    # Children in SNAP homes: 39% of FNS's people (Characteristics of SNAP Households, fiscal year 2023), US and states at the same share.
    fk = np.bincount(sh, on * kids, nh)
    where = [x.split("@")[0].split(".")[-2] for x in name[food]]
    K = sparse.vstack([sparse.csr_matrix(fk if f == "national_total" else fk * (state == FIPS[f])) for f in where]).tocsr()
    KT = 0.39 * T[food]
    KC = UNIT * np.sqrt(KT)
    res["children_on_food_start"] = float(W0 @ fk)
    res["food_homes_with_children_start"] = float(W0 @ np.bincount(sh, on * (kids > 0), nh))
    low = allret | wret
    KIDS = 73132720.0  # Census PEP Vintage 2024, under 18, July 1, 2024 (microcosm#1070)
    first = {}

    def table(sizes, bands, states=False):
        """Children in homes by number of children and home earnings, at the start's own shares of all children."""
        x, t = [], []
        for a in sizes:
            for b in bands:
                y = (hk * (np.isin(nk, a) & np.isin(eb, b))).astype(float)
                k = KIDS / float(W0 @ hk)
                for f in (FIPS.values() if states else [None]):
                    z = y if f is None else y * (state == f)
                    if W0 @ z > 0:
                        x.append(sparse.csr_matrix(z)), t.append(float(W0 @ z) * k)
        t = np.array(t)
        return sparse.vstack(x).tocsr(), t, UNIT * np.sqrt(t)

    def plus(t, c, *tabs, x=1.0):
        return sparse.vstack([B] + [q[0] for q in tabs]).tocsr(), np.concatenate([t] + [q[1] for q in tabs]), np.concatenate([c] + [x * q[2] for q in tabs])

    one = [[1], [2], [3], [4]]
    each = [[0], [1], [2], [3]]
    every = [[0, 1, 2, 3]]
    full = table(one, each)
    size = table(one, every)
    st = table([[3, 4]], every, True)
    st0 = table([[1, 2, 3, 4]], [[0]], True)
    stb = table([[3, 4]], [[0, 1], [2], [3]], True)
    res["table_rows"] = {"us": len(full[1]), "us_share": float(full[2].sum()), "state_3plus": len(st[1]), "state_no_earnings": len(st0[1]), "state_3plus_by_band": len(stb[1])}
    kk = KIDS / float(W0 @ hk)
    two = sparse.vstack([sparse.csr_matrix((hk * couple).astype(float)), sparse.csr_matrix((hk * ~couple).astype(float))]).tocsr()
    tt = np.array([float(W0 @ (hk * couple)), float(W0 @ (hk * ~couple))]) * kk
    duo = (two, tt, UNIT * np.sqrt(tt))
    ways = [(hk > 0) & couple & (eb == b) for b in range(4)] + [(hk > 0) & ~couple & (eb == b) for b in range(4)]
    et = np.array([float(W0 @ (hk * y)) for y in ways]) * kk
    octo = (sparse.vstack([sparse.csr_matrix((hk * y).astype(float)) for y in ways]).tocsr(), et, UNIT * np.sqrt(et))
    record("0 today", B, T, C)
    record("50 US children by number and earnings (16 rows)", *plus(T, C, full))
    record("60 = 50 + children in couples' and other homes (2 rows)", *plus(T, C, full, duo))
    record("61 = 50 + the same by earnings (8 rows)", *plus(T, C, full, octo))
    record("62 = 61, EITC targets times 0.65", *plus(np.where(eitc, T * 0.65, T), C, full, octo))
    record("63 = 61, IRS counts without dependents'", *plus(T3, C, full, octo))
    record("64 EITC targets times 0.65 alone", B, np.where(eitc, T * 0.65, T), C)
    (out / f"{part}.json").write_text(json.dumps(res))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
    say("end")

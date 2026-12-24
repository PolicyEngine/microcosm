"""Rows of a public target list on a public file, and refits. usage: score.py <part> <output folder>"""

import itertools
import json
import multiprocessing as mp
import os
import pickle
import re
import resource
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import sparse

HF = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/"
NF = "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z"
ND = "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z"
PART = {"p0": (NF, 1.0), "p1": (ND, 1.0), "p2": (NF, 0.02)}
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
Y = 2024
T0 = time.time()
MAP = {
    "business_net_income_less_loss": "total_self_employment_income", "capital_gains_gross": "capital_gains", "estate_losses": "estate_income", "miscellaneous_losses": "miscellaneous_income", "deductible_mortgage_interest": "deductible_mortgage_interest_tax_unit",
    "ira_distributions": "taxable_ira_distributions", "ordinary_dividends": "ordinary_dividend_income", "partnership_and_s_corp_net_income_less_loss": "tax_unit_partnership_s_corp_income", "partnership_losses": "partnership_income", "s_corp_losses": "s_corp_income",
    "partnership_and_s_corp_income": "tax_unit_partnership_s_corp_income", "partnership_and_s_corp_losses": "tax_unit_partnership_s_corp_income", "qualified_dividends": "qualified_dividend_income", "rent_and_royalty_net_income_less_loss": "rental_income", "tax_filer_individual_count": "tax_unit_size", "taxable_social_security": "tax_unit_taxable_social_security",
    "total_pension_income": "pension_income", "total_social_security": "tax_unit_social_security", "exempt_interest": "tax_exempt_interest_income",
    "business_net_profits": "self_employment_income", "business_net_losses": "self_employment_income", "rent_and_royalty_net_losses": "rent_and_royalty_net_income",
}
NET = {"business_net_income_less_loss", "partnership_and_s_corp_net_income_less_loss", "rent_and_royalty_net_income_less_loss"}


def say(*a):
    print(f"[{time.time() - T0:6.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:4.1f}G]", *a, flush=True)


def fetch(url, name):
    if not Path(name).exists():
        with urllib.request.urlopen(url) as r, open(name, "wb") as f:
            while b := r.read(1 << 22):
                f.write(b)
    return name


def targets(folder):
    d = json.load(open(fetch(HF + folder + "/calibration_diagnostics.json", folder[-20:] + ".json")))
    out = []
    for t in d["targets"]:
        m = t.get("metadata") or {}
        out.append(dict(name=t["target_name"].split("@")[0], target=t["target"], start=t["initial_estimate"], final=t["final_estimate"], share=t["target_loss_weight_share"], scale=t["target_loss_scale"], md={k: v for k, v in m.items() if not k.startswith("ledger_") or k in ("ledger_source",)}))
    return out


def group_of(n):
    m = n.split(".")
    if m[0] == "usda_snap":
        return "N" if m[-1] == "average_monthly_persons" else "S"
    if m[0] == "irs_soi":
        e = m[-1]
        if e == "return_count":
            return "R"
        if e == "tax_filer_individual_count":
            return "P"
        if "ctc" in e or "eitc" in n or "earned_income_credit" in n:
            return "K"
        return "T"
    return "T"


def split(folder, share, n):
    """Cut the file into parts by home and write each to disk."""
    with pd.HDFStore(fetch(HF + folder + "/microcosm_us_2024.h5", "f.h5"), "r") as s:
        t = {k: s[k] for k in ("household", "person") + GROUPS}
    z = np.load(fetch(HF + folder + "/microcosm_us_2024_calibration.npz", "f.npz"), allow_pickle=True)
    nh = len(t["household"])
    use = np.arange(nh) if share == 1 else np.sort(np.random.default_rng(5).choice(nh, int(nh * share), replace=False))
    hid = t["household"]["household_id"].to_numpy()
    pos = pd.Index(hid).get_indexer(t["person"]["person_household_id"].to_numpy())
    for j, q in enumerate(np.array_split(use, n)):
        take = np.zeros(nh, bool)
        take[q] = True
        d = {"household": t["household"][take].copy(), "person": t["person"][take[pos]].copy()}
        for g in GROUPS:
            d[g] = t[g][np.isin(t[g][f"{g}_id"].to_numpy(), d["person"][f"person_{g}_id"].to_numpy())].copy()
        with open(f"c{j}.pkl", "wb") as f:
            pickle.dump(d, f)
    np.savez("w.npz", use=use, w0=z["initial_household_weight"].astype(float)[use], w1=z["household_weight"].astype(float)[use])
    say("split", len(use), "homes")


def families():
    """The survey's own families of each home: related children under 18 and the poverty line, by year and home number."""
    out = []
    for y in (2024, 2025, 2026):
        z = zipfile.ZipFile(fetch(f"https://www2.census.gov/programs-surveys/cps/datasets/{y}/march/asecpub{y % 100}csv.zip", f"a{y}.zip"))
        n = [x for x in z.namelist() if re.search(r"ffpub\d\d\.csv$", x)][0]
        with z.open(n) as f:
            d = pd.read_csv(f)
        d.columns = [c.upper() for c in d.columns]
        d = d[d["FTYPE"] == 1]
        out.append(pd.DataFrame({"year": y - 1, "home": d["FH_SEQ"], "kids": d["FRELU18"], "poor": (d["FAMLIS"] == 1).astype(int), "w": d["FSUP_WGT"].astype(float) / (100 if d["FSUP_WGT"].sum() > 1e9 else 1)}))
    pd.concat(out).to_csv("fam.csv", index=False)


def chunk(j):
    """Rows of both lists on one part, each list counted over filers and over every unit."""
    with open(f"c{j}.pkl", "rb") as f:
        d = pickle.load(f)
    os.remove(f"c{j}.pkl")
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    ds = USSingleYearDataset(**d, time_period=Y)
    try:
        from policyengine_us.data import extend_single_year_dataset

        ds = extend_single_year_dataset(ds, end_year=Y)
    except Exception as e:
        print("not cut to one year", repr(e)[:200])
    sim = Microsimulation(dataset=ds)
    known = sim.tax_benefit_system.variables
    say("loaded", j)
    p, hh = d["person"], d["household"]
    nh = len(hh)
    at = pd.Index(hh["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    memo = {}

    def get(v, per=Y):
        if (v, per) not in memo:
            memo[v, per] = np.asarray(sim.calculate(v, per)).astype(float)
        return memo[v, per]

    ids, mem, home = {}, {}, {"person": at, "household": np.arange(nh)}
    for g in GROUPS:
        ids[g] = np.asarray(sim.calculate(f"{g}_id", Y)).astype(np.int64)
        mem[g] = pd.Index(ids[g]).get_indexer(p[f"person_{g}_id"].to_numpy().astype(np.int64))
        home[g] = np.zeros(len(ids[g]), int)
        home[g][mem[g]] = at
    assert (np.asarray(sim.calculate("household_id", Y)).astype(np.int64) == hh["household_id"].to_numpy().astype(np.int64)).all()
    age = p["age"].to_numpy(float)
    state = hh["state_fips"].to_numpy(int)
    th = home["tax_unit"]
    nt = len(th)
    ent = lambda v: known[v].entity.key

    def unit(v):
        """A variable by tax unit."""
        x = get(v)
        e = ent(v)
        if e == "tax_unit":
            return x
        if e == "person":
            return np.bincount(mem["tax_unit"], x, nt)
        raise ValueError(f"{v} is by {e}")

    agi = get("adjusted_gross_income")
    files = {}
    for v in ("files_return_for_aca_ptc", "tax_unit_is_filer"):
        if v in known:
            files[v] = get(v) > 0
    filer = files.get("files_return_for_aca_ptc", files.get("tax_unit_is_filer"))
    ec = get("eitc_child_count")
    items = get("tax_unit_itemizes") > 0
    val = {}

    def soi(v):
        if v not in val:
            if v == "count":
                x = np.ones(nt)
            elif v == "ctc":
                x = np.maximum(np.minimum(unit("ctc"), unit("ctc_limiting_tax_liability")), 0)
            elif v == "income_tax_after_nonrefundable_credits":
                x = np.floor(np.maximum(unit("income_tax_before_credits") - unit("income_tax_non_refundable_credits"), 0) + 0.5)
            else:
                u = MAP.get(v, v)
                x = unit("rental_income") + unit("farm_rent_income") if u == "rent_and_royalty_net_income" else unit(u)
                if v not in NET and v not in ("adjusted_gross_income", "rent_and_royalty_net_income"):
                    x = np.maximum(-x if v.endswith("_losses") else x, 0)
            val[v] = x
        return val[v]

    inf = lambda s, z: z if s in (None, "") else float(s)
    direct = {}

    def person_of(v, per):
        x = get(v, per)
        e = ent(v)
        return x if e == "person" else x[at] if e == "household" else x[mem[e]]

    def plain(md):
        """A benefit or income row by home, before the state is applied."""
        bv = tuple((md.get("base_variable") or md.get("base_variables")).split(","))
        mode = md.get("measure_mode", "sum")
        lo, hi = md.get("age_lower_bound"), md.get("age_upper_bound")
        key = (bv, mode, md.get("indicator_map_to"), md.get("indicator_filter_variable"), md.get("indicator_less_than"), md.get("indicator_months"), lo, hi)
        if key in direct:
            return direct[key]
        pers = [f"{Y}-{m:02d}" for m in range(1, 13)] if md.get("indicator_months") == "mean" else [Y]
        tot = 0
        for per in pers:
            if "net_worth" in bv:
                x, e = hh["net_worth"].to_numpy(float), "household"
            elif md.get("indicator_map_to") == "person" or lo is not None or hi is not None:
                x, e = np.sum([person_of(v, per) for v in bv], axis=0), "person"
            elif len(bv) > 1 and mode == "indicator_sum":
                e = ent(bv[0])
                x = np.any([get(v, per) > 0 for v in bv], axis=0).astype(float)
            else:
                e = ent(bv[0])
                x = np.sum([get(v, per) for v in bv], axis=0)
            fl = md.get("indicator_filter_variable")
            on = person_of(fl, per) > 0 if fl else np.ones(len(x), bool)
            if mode == "less_than_indicator_sum":
                x = ((x < float(md["indicator_less_than"])) & on).astype(float)
            elif mode == "indicator_sum":
                x = ((x > 0) & on).astype(float)
            else:
                x = np.where(on, x, 0)
            if lo is not None or hi is not None:
                x = x * ((age >= inf(lo, -np.inf)) & (age < inf(hi, np.inf)))
            tot = tot + np.bincount(home[e], x, nh)
        direct[key] = tot / len(pers)
        return direct[key]

    own, par = (pd.to_numeric(p[c], errors="coerce").fillna(0).to_numpy(float) if c in p else np.zeros(len(p)) for c in ("federal_student_loan_balance", "federal_parent_plus_loan_balance"))

    def row(t, every):
        n, md = t["name"], t["md"]
        st = md.get("state_fips")
        kind = md.get("materializer")
        if kind == "irs_soi_slice":
            if md.get("filing_status", "All") != "All" or md.get("taxable_only") == "true":
                return None
            q = np.ones(nt, bool) if every else filer.copy()
            q &= (agi >= inf(md.get("agi_lower_bound"), -np.inf)) & (agi < inf(md.get("agi_upper_bound"), np.inf))
            c = re.search(r"(no|one|two|three)(_or_more)?_(qualifying_)?child", n)
            if c:
                k = {"no": 0, "one": 1, "two": 2, "three": 3}[c[1]]
                q &= (ec >= 3) if k == 3 else (ec == k)
            v = md.get("source_variable") or md["variable"]
            if "table_2_5" in n and v != "eitc":
                q &= get("eitc") > 0
            if md.get("itemized_only") == "true":
                q &= items
            x = soi(v)
            if md.get("measure_mode") == "indicator_sum" and v != "count":
                x = (x != 0) if v in NET else (x > 0)
            x = np.bincount(th, np.where(q, x, 0), nh)
        elif kind == "population_age":
            x = np.bincount(at, (age >= inf(md.get("age_lower_bound"), -np.inf)) & (age < inf(md.get("age_upper_bound"), np.inf)), nh).astype(float)
        elif kind == "policyengine_variable":
            x = plain(md)
        elif kind == "fsa_stored_student_loan_balances":
            m = md["fsa_measure"]
            x = par if "parent_plus" in m and "excluding" not in m else own if "excluding" in m else own + par
            x = (x > 0).astype(float) if m == "borrowers" else x
            q = (age >= inf(md.get("age_lower_bound"), -np.inf)) & (age < inf(md.get("age_upper_bound"), np.inf))
            q &= (own + par >= inf(md.get("fsa_balance_lower_bound"), -np.inf)) & (own + par < inf(md.get("fsa_balance_upper_bound"), np.inf))
            x = np.bincount(at, x * q, nh)
        else:
            return None
        return x * (state == int(st)) if st else x

    out, why = {}, {}
    for key, folder in (("NF", NF), ("ND", ND)):
        for every in (False, True):
            cols = []
            for i, t in enumerate(targets(folder)):
                if every and not t["name"].startswith("irs_soi"):
                    cols.append(sparse.csr_matrix((1, nh), dtype=np.float32))
                    continue
                try:
                    x = row(t, every)
                except Exception as e:
                    x = None
                    why.setdefault(repr(e)[:160], []).append(t["name"])
                cols.append(sparse.csr_matrix((1, nh), dtype=np.float32) if x is None else sparse.csr_matrix(np.asarray(x, np.float32)))
            sparse.save_npz(f"A-{key}-{int(every)}-{j}.npz", sparse.vstack(cols).tocsr(), compressed=False)
    print("not built", {k: (len(v), v[:3]) for k, v in why.items()})
    ns = len(ids["spm_unit"])
    kids = np.bincount(mem["spm_unit"], age < 18, ns).astype(int)
    wage = np.bincount(mem["spm_unit"], p["employment_income_before_lsr"].to_numpy(float), ns)
    b = np.digitize(wage, [30000, 75000.01])
    sh = home["spm_unit"]
    cell = np.zeros((nh, 3, 6))
    np.add.at(cell, (sh, b, np.minimum(kids, 5)), kids)
    most = np.zeros(nh, int)
    np.maximum.at(most, sh, kids)
    hw = np.bincount(at, p["employment_income_before_lsr"].to_numpy(float), nh)
    tsize = np.bincount(mem["tax_unit"], minlength=nt)
    small = dict(cell=cell, most=most, band=np.digitize(hw, [30000, 75000.01]), kids_home=np.bincount(at, age < 18, nh), units=np.bincount(th, minlength=nh), filers=np.bincount(th, filer, nh), filer_people=np.bincount(th, filer * tsize, nh), people=np.bincount(at, minlength=nh))
    for v, x in files.items():
        small["f_" + v] = np.bincount(th, x, nh)
    poor = get("spm_unit_is_in_spm_poverty") > 0
    assert len(poor) == ns
    small["poor_kids"], small["poor_people"] = np.bincount(sh, kids * poor, nh), np.bincount(sh, np.bincount(mem["spm_unit"], minlength=ns) * poor, nh)
    first = np.full(nh, -1)
    first[at[::-1]] = np.arange(len(p))[::-1]
    key = pd.MultiIndex.from_arrays([p["source_year"].to_numpy(int)[first], pd.to_numeric(p["source_household_id"]).to_numpy(int)[first]])
    fam = pd.read_csv("fam.csv").set_index(["year", "home"])
    fam = fam[~fam.index.duplicated()].reindex(key)
    small["fam_kids"], small["fam_poor"], small["state"] = fam["kids"].fillna(0).to_numpy(int), fam["poor"].fillna(0).to_numpy(int), state
    np.savez(f"s{j}.npz", **small)
    say("part done", j)


class Fit:
    """The build's own solver steps: Adam on log weights, a cap of five times the start, the homes' total held."""

    def __init__(self, M, w0, epochs=1500):
        self.M, self.w0, self.epochs = M, w0, epochs

    def __call__(self, rows, T, C, S, push=False):
        A = self.M[rows].tocsr().astype(np.float32)
        At = A.T.tocsr()
        T, S = T.astype(np.float32), S.astype(np.float32)
        c = (C / C.sum()).astype(np.float32)
        u = np.log(self.w0).astype(np.float32)
        top = np.log(5.0 * self.w0).astype(np.float32)
        total = self.w0.sum()
        m, v = np.zeros_like(u), np.zeros_like(u)
        lam = np.zeros(len(T))
        for i in range(1, self.epochs + 1):
            w = np.exp(u)
            r = (A @ w - T) / S
            s = np.where(np.abs(r) <= 1, np.sign(r), 0).astype(np.float32)
            if push and i > self.epochs - 500:
                lam += s / 500
            g = (At @ (s * c / S)) * w
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g * g
            u = u - 0.02 * (m / (1 - 0.9**i)) / (np.sqrt(v / (1 - 0.999**i)) + 1e-8)
            u = np.minimum(u, top).astype(np.float32)
            u = np.minimum(u + np.float32(np.log(total / np.exp(u.astype(float)).sum())), top).astype(np.float32)
        w = np.minimum(np.exp(u.astype(float)), 5 * self.w0)
        for _ in range(50):
            d = total / w.sum()
            w = np.minimum(w * d, 5 * self.w0)
            if abs(d - 1) < 1e-9:
                break
        r = np.abs(A @ w - T) / S
        return w, np.minimum(r, 1) * c, r, lam, A, c


def main(part, out):
    folder, share = PART[part]
    n = 8 if share == 1 else 1
    me = sys.argv[0]
    subprocess.run([sys.executable, me, "split", folder, str(share), str(n)], check=True)
    for f in (NF, ND):
        targets(f)
    families()
    run = [None] * n
    waiting, live = list(range(n)), []
    while waiting or live:
        while waiting and len(live) < 2:
            j = waiting.pop(0)
            live.append((j, subprocess.Popen([sys.executable, me, "chunk", str(j)])))
        for x in list(live):
            if x[1].poll() is not None:
                live.remove(x)
                assert x[1].returncode == 0, f"part {x[0]} stopped with {x[1].returncode}"
        time.sleep(2)
    say("rows built")
    z = np.load("w.npz")
    w0, w1 = z["w0"], z["w1"]
    s = [np.load(f"s{j}.npz") for j in range(n)]
    s = {k: np.concatenate([x[k] for x in s]) for k in s[0].files}
    A = {(k, e): sparse.hstack([sparse.load_npz(f"A-{k}-{e}-{j}.npz") for j in range(n)]).tocsr() for k in ("NF", "ND") for e in (0, 1)}
    L = {k: pd.DataFrame([{a: t[a] for a in ("name", "target", "start", "final", "share", "scale")} for t in targets(f)]) for k, f in (("NF", NF), ("ND", ND))}
    res = {"file": folder, "homes": len(w0), "nnz": int(A["NF", 0].nnz)}
    here = "NF" if folder == NF else "ND"
    for k in L:
        I = L[k]
        I["group"] = I["name"].map(group_of)
        soi = I["name"].str.startswith("irs_soi").to_numpy()
        for e in (0, 1):
            I[f"start{e}"] = np.where(soi | (e == 0), A[k, e] @ w0, A[k, 0] @ w0)
            I[f"final{e}"] = np.where(soi | (e == 0), A[k, e] @ w1, A[k, 0] @ w1)
        I["built"] = np.diff(A[k, 0].indptr) > 0
        I.to_csv(out / f"rows-{k}-on-{here}.csv.gz", index=False)
    # Checks of the built rows against the record.
    I = L[here]
    e = 0 if here == "NF" else 1
    off = np.abs(I[f"start{e}"] / I["start"].where(I["start"] != 0) - 1)
    res["check"] = {"rows": len(I), "built": int(I["built"].sum()), "share_built": float(I.loc[I["built"], "share"].sum()), "within_0.1pct": int((off < 0.001).sum()), "within_1pct": int((off < 0.01).sum()), "share_within_1pct": float(I.loc[off < 0.01, "share"].sum())}
    say("check", res["check"])
    cell, most = s["cell"], s["most"]
    bw = cell.sum((1, 2))
    b4 = cell[:, :, 4:].sum(2)
    bb = cell.sum(2)
    bk = cell.sum(1)

    def shares(w):
        return [float(100 * (w @ b4.sum(1)) / (w @ bw))] + [float(100 * (w @ b4[:, i]) / (w @ bb[:, i])) for i in range(3)]

    fk, fp = s["fam_kids"], s["fam_poor"]
    size = [(1, 2), (3, 4), (5, 99)]
    cells = [(fk >= a) & (fk <= b) & (fp == p) for p in (1, 0) for a, b in size]

    def more(w):
        return {"share": shares(w), "children_m": float(w @ bw / 1e6), "by_kids_m": (w @ bk / 1e6)[1:].tolist(), "homes_by_kids_m": [float(w[(s["kids_home"] >= a) & (s["kids_home"] <= b)].sum() / 1e6) for a, b in ((1, 2), (3, 4), (5, 99))], "units_m": float(w @ s["units"] / 1e6), "filers_m": float(w @ s["filers"] / 1e6), "filer_people_m": float(w @ s["filer_people"] / 1e6), "child_pov": float(100 * (w @ s["poor_kids"]) / (w @ s["kids_home"])), "pov": float(100 * (w @ s["poor_people"]) / (w @ s["people"])), "cells_m": [float(w[c].sum() / 1e6) for c in cells]}

    res["start"], res["published"] = more(w0), more(w1)
    # One stack: NF over filers, NF over every unit, ND over filers, ND over every unit, holds.
    keep, blocks, T, C, S, G, src = {}, [], [], [], [], [], []
    o = 0
    for k in ("NF", "ND"):
        I = L[k]
        soi = I["name"].str.startswith("irs_soi").to_numpy()
        for e in (0, 1):
            B = A[k, e] if e == 0 else sparse.vstack([A[k, 1][i] if soi[i] else A[k, 0][i] for i in range(len(I))]).tocsr()
            ok = I["built"].to_numpy() & (I["group"] != "J").to_numpy()
            if k == here:
                fit = np.abs(I[f"start{0 if here == 'NF' else 1}"] / I["start"].where(I["start"] != 0) - 1) < 0.05
                ok &= fit.to_numpy()
            keep[k, e] = o + np.flatnonzero(ok)
            o += len(I)
            blocks.append(B)
            T.append(I["target"].to_numpy(float)); C.append(I["share"].to_numpy(float)); S.append(I["scale"].to_numpy(float)); G.append(I["group"].to_numpy())
    acs = pd.read_csv(fetch("https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/data/1YRData/acsdt1y2024-b17012.dat", "acs.dat"), sep="|", dtype=str).set_index("GEO_ID")
    six = [(5, 11, 16), (6, 12, 17), (7, 13, 18), (22, 28, 33), (23, 29, 34), (24, 30, 35)]
    cell_of = lambda g: [float(sum(int(acs.loc[g][f"B17012_E{i:03d}"]) for i in q)) for q in six]
    us = cell_of("0100000US")
    res["acs_cells_m"] = [x / 1e6 for x in us]
    f = pd.read_csv("fam.csv")
    res["cps_cells_m"] = [float(f.loc[f["kids"].between(a, b) & (f["poor"] == p), "w"].sum() / 3e6) for p in (1, 0) for a, b in size]
    r1 = lambda x: sparse.csr_matrix(np.asarray(x, np.float32)[None, :])
    extra, et, holds = [], [], {}

    def add(name, xs, ts, c):
        holds[name] = ([o + len(extra) + i for i in range(len(xs))], c)
        extra.extend(r1(x) for x in xs)
        et.extend(ts)

    add("by wage", [b4[:, i] for i in range(3)], [float(w0 @ b4[:, i]) / float(w0 @ bb[:, i]) * float(w1 @ bb[:, i]) for i in range(3)], 0.001)
    add("three cells", [(fk >= a) & (fk <= b) for a, b in size], [us[i] + us[i + 3] for i in range(3)], 0.001)
    add("six cells", cells, us, 0.001)
    holds["six cells, four times the weight"] = (holds["six cells"][0], 0.004)
    xs, ts = [], []
    for g in [g for g in acs.index if g.startswith("0400000US") and g != "0400000US72"]:
        for x, t in zip(cells, cell_of(g)):
            if t > 0:
                xs.append(x & (s["state"] == int(g[-2:]))); ts.append(t)
    add("cells by state", xs, ts, 0.00015)
    M = sparse.vstack(blocks + extra).tocsr()
    n_own = o
    T, C, S, G = np.concatenate(T + [et]), np.concatenate(C + [np.full(len(et), 0.001)]), np.concatenate(S + [et]), np.concatenate(G + [np.array(["H"] * len(et))])
    say("stack", M.shape, M.nnz)
    f = Fit(M, w0, 1500 if share == 1 else 200)
    letters = "RPKSNT"
    own = {"NF": keep["NF", 0], "ND": keep["ND", 1]}
    pick = lambda take: np.concatenate([own["NF"][np.isin(G[own["NF"]], list(take))], own["ND"][~np.isin(G[own["ND"]], list(take))]])
    jobs = {}
    if here == "NF":
        for k in range(len(letters) + 1):
            for c in itertools.combinations(letters, k):
                jobs["mix:" + "".join(c)] = pick(c)
        jobs["NF less N"] = own["NF"][G[own["NF"]] != "N"]
        jobs["NF less P"] = own["NF"][G[own["NF"]] != "P"]
        jobs["NF less PN"] = own["NF"][~np.isin(G[own["NF"]], ["P", "N"])]
        jobs["NF less R"] = own["NF"][G[own["NF"]] != "R"]
        jobs["ND less R"] = own["ND"][G[own["ND"]] != "R"]
        for h, (q, _) in holds.items():
            jobs["NF and hold " + h] = np.append(own["NF"], q)
        jobs["NF and hold by wage and six cells"] = np.concatenate([own["NF"], holds["by wage"][0], holds["six cells"][0]])
        jobs["NF less PN and hold by wage"] = np.append(jobs["NF less PN"], holds["by wage"][0])
        jobs["ND and hold by wage"] = np.append(own["ND"], holds["by wage"][0])
    else:
        jobs = {"mix:": pick(""), "mix:" + letters: pick(letters), "mix:RPN": pick("RPN")}
    if share != 1:
        jobs = {k: jobs[k] for k in ("mix:", "mix:" + letters, "NF and hold by wage")}
    order = ["mix:" + letters, "mix:"] + [k for k in jobs if not k.startswith("mix")] + [k for k in jobs if k.startswith("mix") and k not in ("mix:", "mix:" + letters)]
    order = [k for k in order if k in jobs]
    res["refits"] = {}
    global WORK, HOLDS
    HOLDS = holds
    WORK = (f, jobs, T, C, S, G, more, w0, w1, most, s["band"], here)
    with mp.get_context("fork").Pool(4) as pool:
        for k, x in pool.imap_unordered(one_fit, order):
            res["refits"][k] = x
            (out / f"{part}.json").write_text(json.dumps(res))
            say("refit", len(res["refits"]), "of", len(order))
    (out / f"{part}.json").write_text(json.dumps(res))


def one_fit(k):
    f, jobs, T, C, S, G, more, w0, w1, most, band, here = WORK
    rows = jobs[k]
    C = C.copy()
    for h, (q, c) in HOLDS.items():
        if k == "NF and hold " + h:
            C[q] = c
    push = k in ("mix:", "mix:RPKSNT", "mix:N", "mix:R", "mix:P")
    w, part, r, lam, A, c = f(rows, T[rows], C[rows], S[rows], push)
    g = G[rows]
    x = more(w)
    x |= {"rows": len(rows), "loss": float(part.sum()), "loss_without_hold": float(part[g != "H"].sum() / c[g != "H"].sum()), "within10": float((r < 0.1).mean()), "miss_by_group": {a: float(part[g == a].sum() / c[g == a].sum()) for a in np.unique(g)}}
    y = np.log(np.maximum(w, 1e-3 * w0) / w0)
    if k in ("mix:", "mix:RPKSNT"):
        z = np.log(np.maximum(w1, 1e-3 * w0) / w0)
        x["corr_log_with_published"] = float(np.corrcoef(y, z)[0, 1])
    if push:
        # Mean gradient by group of rows and kind of home.
        x["pull"] = {}
        for a in np.unique(g):
            q = np.flatnonzero(g == a)
            z = -(A[q].T @ ((lam[q] * c[q] / S[rows][q]).astype(np.float32))) * w0.sum()
            for b in (None, 0, 1, 2):
                for j in range(6):
                    s = (np.minimum(most, 5) == j) & (True if b is None else band == b)
                    x["pull"][f"{a}|{'all' if b is None else b}|{j}"] = float((z * w0)[s].sum() / w0[s].sum())
    return k, x


if __name__ == "__main__":
    if sys.argv[1] == "split":
        split(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]))
    elif sys.argv[1] == "chunk":
        chunk(int(sys.argv[2]))
    else:
        main(sys.argv[1], Path(sys.argv[2]))
        say("end")

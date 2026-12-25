"""Rows of a public target list on a public file, and refits. usage: score.py <part> <output folder>"""

import gc
import json
import multiprocessing as mp
import os
import pickle
import re
import resource
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_MAX_THREADS", "1")
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

HUB = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/"
NAT = "microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/"
PART = {"p0": (1.0, 0), "p1": (1.0, 1), "p3": (1.0, 2), "p2": (0.02, 2)}
HEAT = {1: 0.664, 2: 0.332, 4: 0.44, 5: 0.58, 6: 0.714, 8: 0.481, 9: 0.804, 10: 0.462, 11: 0.532, 12: 0.462, 13: 0.586, 15: 0.011, 16: 0.658, 17: 0.505, 18: 0.533, 19: 0.598, 20: 0.675, 21: 0.626, 22: 0.649, 23: 0.617, 24: 0.79, 25: 0.595, 26: 0.72, 27: 0.55, 28: 0.429, 29: 0.657, 30: 0.581, 31: 0.679, 32: 0.466, 33: 0.654, 34: 0.879, 35: 0.582, 36: 0.783, 37: 0.63, 38: 0.641, 39: 0.616, 40: 0.583, 41: 0.673, 42: 0.836, 44: 0.935, 45: 0.537, 46: 0.592, 47: 0.523, 48: 0.57, 49: 0.433, 50: 0.991, 51: 0.488, 53: 0.649, 54: 0.694, 55: 0.562, 56: 0.571}
AUTO = [6, 9, 11, 25, 23, 26, 30, 36, 41, 42, 44, 50, 53]
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
Y = 2024
SIZE = 14000
CAP = 1.0
LIMIT = 300 * 60
T0 = time.time()
MAP = {
    "business_net_income_less_loss": "total_self_employment_income", "capital_gains_gross": "capital_gains", "estate_losses": "estate_income", "miscellaneous_losses": "miscellaneous_income", "deductible_mortgage_interest": "deductible_mortgage_interest_tax_unit",
    "ira_distributions": "taxable_ira_distributions", "ordinary_dividends": "ordinary_dividend_income", "partnership_and_s_corp_net_income_less_loss": "tax_unit_partnership_s_corp_income", "partnership_losses": "partnership_income", "s_corp_losses": "s_corp_income",
    "partnership_and_s_corp_income": "tax_unit_partnership_s_corp_income", "partnership_and_s_corp_losses": "tax_unit_partnership_s_corp_income", "qualified_dividends": "qualified_dividend_income", "rent_and_royalty_net_income_less_loss": "rental_income", "tax_filer_individual_count": "tax_unit_size", "taxable_social_security": "tax_unit_taxable_social_security",
    "total_pension_income": "pension_income", "total_social_security": "tax_unit_social_security", "exempt_interest": "tax_exempt_interest_income",
    "business_net_profits": "self_employment_income", "business_net_losses": "self_employment_income", "rent_and_royalty_net_losses": "rent_and_royalty_net_income",
}
NET = {"business_net_income_less_loss", "partnership_and_s_corp_net_income_less_loss", "rent_and_royalty_net_income_less_loss"}
FPG1, FPGN = 15060.0, 5380.0
WAYS = ("strict", "main", "loose", "said", "again", "again_all")


def say(*a):
    r = resource.getrusage
    print(f"[{time.time() - T0:6.0f}s {r(resource.RUSAGE_SELF).ru_maxrss / 1024**2:4.1f}G {r(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2:4.1f}G]", *a, flush=True)


def room():
    here = Path(os.environ.get("RUNNER_TEMP", ".")) / "big"
    try:
        subprocess.run("sudo mkdir -p /mnt/big && sudo chown $(id -u) /mnt/big", shell=True, check=True)
        if shutil.disk_usage("/mnt/big").free > shutil.disk_usage(here.parent).free:
            here = Path("/mnt/big")
    except Exception as e:
        say("one disk", repr(e)[:80])
    here.mkdir(parents=True, exist_ok=True)
    return here


def fetch(url, to):
    for k in range(4):
        try:
            q = urllib.request.Request(url, headers={"User-Agent": "microcosm-study/1.0"})
            with urllib.request.urlopen(q) as r, open(to, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 23)
            return str(to)
        except Exception as e:
            say("again", repr(e)[:100])
            time.sleep(15 * (k + 1))
    raise RuntimeError("no answer")


def survey_table(disk):
    """The survey's own count of people covered, by home, and its mean share by size and children."""
    out = []
    for y in (2024, 2025, 2026):
        z = zipfile.ZipFile(fetch(f"https://www2.census.gov/programs-surveys/cps/datasets/{y}/march/asecpub{y % 100}csv.zip", disk / f"a{y}.zip"))
        get = lambda pat: z.open([x for x in z.namelist() if re.search(pat, x)][0])
        h = pd.read_csv(get(r"hhpub\d\d\.csv$"), usecols=lambda c: c.upper() in ("H_SEQ", "HFOODSP", "HFOODNO", "HFOODMO", "HSUP_WGT", "H_HHTYPE", "HTOTVAL"))
        h.columns = [c.upper() for c in h.columns]
        p = pd.read_csv(get(r"pppub\d\d\.csv$"), usecols=lambda c: c.upper() in ("PH_SEQ", "A_AGE", "SPM_ID"))
        p.columns = [c.upper() for c in p.columns]
        p["kid"] = p["A_AGE"] < 18
        g = p.groupby("PH_SEQ").agg(n=("A_AGE", "size"), k=("kid", "sum"), units=("SPM_ID", "nunique"))
        h = h[(h["H_HHTYPE"] == 1) & (h["HSUP_WGT"] > 0)].join(g, on="H_SEQ")
        h["year"], h["w"] = y - 1, h["HSUP_WGT"] / 100
        out.append(h)
        os.unlink(disk / f"a{y}.zip")
    h = pd.concat(out)
    h["on"] = (h["HFOODSP"] == 1).astype(int)
    h[["year", "H_SEQ", "on", "HFOODNO", "HFOODMO", "n", "k", "units", "w", "HTOTVAL"]].to_csv("homes.csv", index=False)
    r = h[h["on"] == 1].copy()
    r["a"], r["b"] = r["n"].clip(upper=8).astype(int), r["k"].clip(upper=4).astype(int)
    r["c"] = np.minimum(r["HFOODNO"], r["n"])
    r["part"], r["covered"], r["people"] = r["w"] * r["c"] / r["n"], r["w"] * r["c"], r["w"] * r["n"]
    q = r.groupby(["a", "b"]).agg(part=("part", "sum"), rows=("w", "size"), homes=("w", "sum"), covered=("covered", "sum"), people=("people", "sum")).reset_index()
    q["share"] = q["part"] / q["homes"]
    q.to_csv("cover.csv", index=False)
    return q


def links(p, age, hid_spm, inc, head):
    """Smallest sets of people in one unit who must be counted together; the set that comes first; each set's own income over its line."""
    n = len(p)
    pid = pd.Index(p["person_id"].to_numpy().astype(np.int64))
    a, b = [], []

    def tie(x, y, m):
        m = m & (y >= 0)
        m[m] &= hid_spm[x[m]] == hid_spm[y[m]]
        a.append(x[m])
        b.append(y[m])

    me = np.arange(n)
    first = lambda u, m=None: pd.Series(np.where(m, me, -1) if m is not None else me).groupby(u).transform("max").to_numpy()
    tie(me, first(p["person_marital_unit_id"].to_numpy()), np.ones(n, bool))
    for c in ("parent_1_id", "parent_2_id"):
        if c in p:
            v = pd.to_numeric(p[c], errors="coerce").fillna(0).to_numpy().astype(np.int64)
            tie(me, np.where(v > 0, pid.get_indexer(v), -1), age < 22)
    tie(me, first(p["person_tax_unit_id"].to_numpy(), head), age < 22)
    build = lambda: connected_components(sparse.coo_matrix((np.ones(sum(map(len, a))), (np.concatenate(a), np.concatenate(b))), shape=(n, n)), directed=False)
    k, g = build()
    grown = np.bincount(g, age >= 18, k) > 0
    order = np.lexsort((-me, age, hid_spm))
    ends = order[np.append(np.flatnonzero(np.diff(hid_spm[order])), n - 1)]
    old = np.full(hid_spm.max() + 1, -1)
    old[hid_spm[ends]] = ends
    old = old[hid_spm]
    tie(me, old, (age < 18) & ~grown[g])
    k, g = build()
    size = np.bincount(g, minlength=k)
    kids = np.bincount(g, age < 18, k)
    own = np.bincount(g, inc, k)
    ratio = own / (FPG1 + FPGN * (size - 1))
    unit = np.zeros(k, np.int64)
    unit[g] = hid_spm
    t = pd.DataFrame({"unit": unit, "kids": -kids, "per": own / size, "size": -size, "g": np.arange(k)}).sort_values(["unit", "kids", "per", "size"])
    lead = np.zeros(k, bool)
    lead[t.groupby("unit")["g"].first().to_numpy()] = True
    return g, lead[g], ratio[g], np.bincount(unit, minlength=hid_spm.max() + 1)


class Fit:
    """The build's own solver steps: Adam on log weights in batches, a cap of five times the start, the homes' total held."""

    def __init__(self, M, w0, epochs=1500, batch=100000):
        self.M, self.w0, self.epochs, self.batch = M, w0, epochs, batch

    def __call__(self, rows, T, C, S, epochs=None, w0=None):
        epochs = epochs or self.epochs
        w0 = self.w0 if w0 is None else w0
        A = self.M[rows].tocsr().astype(np.float32)
        At = A.T.tocsr()
        T, S = T.astype(np.float32), S.astype(np.float32)
        c = (C / C.sum()).astype(np.float32)
        u = np.log(w0).astype(np.float32)
        top = np.log(5.0 * w0).astype(np.float32)
        total = w0.sum()
        for lo in range(0, epochs, self.batch):
            m, v = np.zeros_like(u), np.zeros_like(u)
            for i in range(1, min(self.batch, epochs - lo) + 1):
                w = np.exp(u)
                r = (A @ w - T) / S
                s = np.where(np.abs(r) <= CAP, np.sign(r), 0).astype(np.float32)
                g = (At @ (s * c / S)) * w
                m = np.float32(0.9) * m + np.float32(0.1) * g
                v = np.float32(0.999) * v + np.float32(0.001) * g * g
                u = u - np.float32(0.02) * (m / np.float32(1 - 0.9**i)) / (np.sqrt(v / np.float32(1 - 0.999**i)) + np.float32(1e-8))
                u = np.minimum(u, top)
                u = np.minimum(u + np.float32(np.log(total / np.exp(u).sum(dtype=np.float64))), top)
        w = np.minimum(np.exp(u.astype(float)), 5 * w0)
        for _ in range(50):
            d = total / w.sum()
            w = np.minimum(w * d, 5 * w0)
            if abs(d - 1) < 1e-9:
                break
        return w, c


def outcomes(w, H, acs, cells=False):
    o = lambda x, m=None: float((w * x)[m].sum() if m is not None else w @ x)
    k, n = o(H["kids"]), o(H["people"])
    x = {"a": 100 * o(H["poor_kids"]) / k, "b": 100 * o(H["poor_people"]) / n, "kids_on_m": o(H["on_kids"]) / 1e6, "kids_on_pct": 100 * o(H["on_kids"]) / k, "on_homes_m": o(H["on_homes"]) / 1e6, "on_people_m": o(H["full"]) / 1e6, "kids_m": k / 1e6, "people_m": n / 1e6, "four_pct": 100 * o(H["kids"] * (H["most"] >= 4)) / k, "nopay_pct": 100 * o(H["kids"] * (H["pay"] <= 0)) / k, "ess": float(w.sum() ** 2 / (w @ w))}
    for a, m in (("acs", acs), ("svy", ~acs)):
        q = o(H["kids"], m)
        x["a_" + a], x["kids_" + a] = 100 * o(H["poor_kids"], m) / max(q, 1), q / 1e6
    x |= {q: o(H[q]) / 1e6 for q in H if q.startswith("way_")}
    if cells:
        grown = np.clip(H["people"] - H["kids"], 1, 4).astype(int) - 1
        kid = np.clip(H["kids"], 0, 4).astype(int)
        key = ((((grown * 5 + kid) * 2 + (H["on_homes"] > 0)) * 2 + (H["poor_people"] > 0)) * 4 + np.digitize(H["pay"], [1, 20000, 50000])).astype(int)
        x["cells"] = np.bincount(key, w, 4 * 5 * 2 * 2 * 4).round(0).tolist()
    return x


def family(w, H, half, cells=False):
    """Homes with children by couple, size and pay; children, poor children, children on the program."""
    k = H["kids"]
    m = k > 0
    j = H["joined"] > 0
    x = {"joined_m": float(w[m & j].sum() / 1e6), "single_m": float(w[m & ~j].sum() / 1e6), "single_kids_pct": float(100 * (w @ (k * ~j)) / (w @ k)), "pair_m": float(w[m & (H["pair"] > 0)].sum() / 1e6), "nopair_m": float(w[m & (H["pair"] <= 0)].sum() / 1e6), "home4_pct": float(100 * (w @ (k * (k >= 4))) / (w @ k)), "noearn_pct": float(100 * (w @ (k * (H["earn"] <= 0))) / (w @ k)), "hoh_m": float(w @ H["hoh"] / 1e6), "joint_m": float(w @ H["joint"] / 1e6)}
    for a, q in (("half1", half), ("half0", ~half)):
        x["single_kids_pct_" + a] = float(100 * (w[q] @ (k * ~j)[q]) / max(w[q] @ k[q], 1))
    if cells:
        n = np.clip(k, 1, 4).astype(int) - 1
        b = np.digitize(H["pay"], [1, 15000, 30000, 50000, 75000])
        key = ((half.astype(int) * 2 + j) * 4 + n) * 6 + b
        x["fam_cells"] = [np.bincount(key[m], (w * v)[m], 96).round(0).astype(int).tolist() for v in (np.ones(len(w)), k, H["poor_kids"], H["on_kids"])]
    return x


def composition(w, U):
    """Homes on the program at given weights, by size, children, age and income."""
    v = w[U["home"].astype(int)] * U["months"]
    out = {"homes": float(v.sum()), "usd": float(w[U["home"].astype(int)] @ U["usd"])}
    inside = np.where(U["months"] > 0, 1 / np.maximum(U["months"], 1e-9), 0)
    for a in ("full", "way_strict", "way_main", "way_loose", "way_said"):
        x = U[a] * inside
        d = np.clip(np.floor(x + 0.5), 0, 7).astype(int)
        out[a] = {"people": float(v @ x), "by_size": np.bincount(d, v, 8).tolist()}
    kid = U["kids"] > 0
    out["with_kids"], out["kids"] = float(v[kid].sum()), float(v @ (U["kids_on"] * inside))
    out["with_old"] = float(v[U["old"] > 0].sum())
    b = np.digitize(U["ratio"], [1e-9, 0.25, 0.5, 0.75, 1.0, 1.3])
    out["band_kids"], out["band_none"] = np.bincount(b[kid], v[kid], 7).tolist(), np.bincount(b[~kid], v[~kid], 7).tolist()
    out["poor_kids_homes"] = float(v[kid & (U["poor"] > 0)].sum())
    grown = U["size"] - U["kids"]
    out["kids_one_adult"], out["kids_more_adults"], out["kids_only"] = (float(v[kid & m].sum()) for m in (grown == 1, grown > 1, grown < 1))
    m = U["said_n"] > 0
    q = v[m]
    out["reporters"] = {"homes": float(q.sum()), **{a: float(q @ U[a][m]) for a in ("size", "said_n", "lead_n", "main_n", "loose_n", "sets")}}
    s = np.clip(U["sets"], 0, 5).astype(int)
    out["by_sets"] = np.bincount(s, v, 6).tolist()
    return out


def why(w, U):
    """What the amount is made of, by group of places: averages over homes on the program in an average month."""
    v0 = w[U["home"].astype(int)]
    v = v0 * U["months"]
    auto = np.isin(U["fips"], AUTO)
    amount = U["usd"] / np.maximum(12 * U["months"], 1e-9)
    out = {}
    for g, m in (("auto", auto), ("other", ~auto), ("all", auto | ~auto)):
        a = lambda x: float((v * x)[m].sum() / v[m].sum())
        out[g] = {"homes": float(v[m].sum()), "usd": float((v0 * U["usd"])[m].sum()), "amount": a(amount), "size": a(U["size"]), **{k: a(U[k]) for k in ("gross", "earned", "net", "ded", "util", "rent", "most")}, "any_ded": a(U["ded"] > 0), "any_util": a(U["util"] > 0), "no_gross": a(U["gross"] <= 0), "no_net": a(U["net"] <= 0), "at_most": a(amount >= U["most"] - 1), "low": a(amount <= 24), "kids": a(U["kids"] > 0), "gross_kids": float((v * U["gross"] * (U["kids"] > 0))[m].sum() / (v * (U["kids"] > 0))[m].sum())}
    return out


def places(M, w, T):
    """SNAP rows summed over the two groups of places: file, target."""
    return {g: {a: [float((M[q] @ w).sum()), float(T[q].sum())] for a, q in d.items()} for g, d in PLACES.items()}


def targets():
    d = json.load(open("diag.json"))
    out = []
    for t in d["targets"]:
        m = t.get("metadata") or {}
        out.append(dict(name=t["target_name"].split("@")[0], target=t["target"], start=t["initial_estimate"], final=t["final_estimate"], share=t["target_loss_weight_share"], scale=t["target_loss_scale"], md={k: v for k, v in m.items() if not k.startswith("ledger_")}))
    return out


def group_of(n):
    m = n.split(".")
    e = m[-1]
    if m[0] == "usda_snap":
        return {"average_monthly_persons": "N", "total_benefits": "D"}.get(e, "S")
    if m[0] == "irs_soi":
        if e == "return_count":
            return "R"
        if e == "tax_filer_individual_count":
            return "P"
        if "ctc" in e:
            return "C"
        if "eitc" in n or "earned_income_credit" in n:
            return "E"
    return "T"


def prepare(disk, share, flag):
    """Cut the file into parts by home and write each to disk."""
    with pd.HDFStore(fetch(HUB + NAT + "microcosm_us_2024.h5", disk / "f.h5"), "r") as s:
        t = {k: s[k] for k in ("household", "person") + GROUPS}
    os.unlink(disk / "f.h5")
    z = np.load(fetch(HUB + NAT + "microcosm_us_2024_calibration.npz", disk / "f.npz"), allow_pickle=True)
    nh = len(t["household"])
    use = np.arange(nh) if share == 1 else np.sort(np.random.default_rng(5).choice(nh, int(nh * share), replace=False))
    hid = t["household"]["household_id"].to_numpy()
    pos = pd.Index(hid).get_indexer(t["person"]["person_household_id"].to_numpy())
    parts = [use[i : i + SIZE] for i in range(0, len(use), SIZE)]
    for j, q in enumerate(parts):
        take = np.zeros(nh, bool)
        take[q] = True
        d = {"household": t["household"][take].copy(), "person": t["person"][take[pos]].copy()}
        for g in GROUPS:
            d[g] = t[g][np.isin(t[g][f"{g}_id"].to_numpy(), d["person"][f"person_{g}_id"].to_numpy())].copy()
        if flag:
            u = d["spm_unit"]
            one = d["person"].drop_duplicates("person_spm_unit_id").set_index("person_spm_unit_id")["person_household_id"]
            place = d["household"].set_index("household_id")["state_fips"]
            st = place.reindex(one.reindex(u["spm_unit_id"]).to_numpy()).to_numpy().astype(int)
            draw = (u["spm_unit_id"].to_numpy().astype(np.uint64) * np.uint64(2654435761) % np.uint64(2**32)).astype(float) / 2**32
            u["has_heating_cooling_expense"] = np.ones(len(u), bool) if flag == 1 else draw < np.array([HEAT[x] for x in st])
            if j == 0:
                say("flag", flag, round(float(u["has_heating_cooling_expense"].mean()), 3))
        with open(disk / f"c{j}.pkl", "wb") as f:
            pickle.dump(d, f)
    ch = t["household"]["household_support_channel"].astype(str)
    np.savez("w.npz", use=use, w0=z["initial_household_weight"].astype(float)[use], w1=z["household_weight"].astype(float)[use], copies=(ch != "asec").to_numpy()[use], n=len(parts))
    say("split", len(use), "homes in", len(parts), ch.value_counts().to_dict())


def chunk(a):
    try:
        return work(*a)
    except Exception:
        return traceback.format_exc()


def dataset(d):
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    ds = USSingleYearDataset(**d, time_period=Y)
    try:
        from policyengine_us.data import extend_single_year_dataset

        ds = extend_single_year_dataset(ds, end_year=Y)
    except Exception as e:
        print("not cut to one year", repr(e)[:200])
    return ds


def work(j, disk):
    with open(disk / f"c{j}.pkl", "rb") as f:
        d = pickle.load(f)
    from policyengine_us import Microsimulation

    sim = Microsimulation(dataset=dataset(d))
    known = sim.tax_benefit_system.variables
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
        x, e = get(v), ent(v)
        if e == "tax_unit":
            return x
        if e == "person":
            return np.bincount(mem["tax_unit"], x, nt)
        raise ValueError(f"{v} is by {e}")

    agi = get("adjusted_gross_income")
    filer = get("files_return_for_aca_ptc" if "files_return_for_aca_ptc" in known else "tax_unit_is_filer") > 0
    ec = get("eitc_child_count")
    items = get("tax_unit_itemizes") > 0
    val, direct = {}, {}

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

    def person_of(v, per):
        x, e = get(v, per), ent(v)
        return x if e == "person" else x[at] if e == "household" else x[mem[e]]

    months = [f"{Y}-{m:02d}" for m in range(1, 13)]

    def plain(md):
        bv = tuple((md.get("base_variable") or md.get("base_variables")).split(","))
        mode = md.get("measure_mode", "sum")
        lo, hi = md.get("age_lower_bound"), md.get("age_upper_bound")
        key = (bv, mode, md.get("indicator_map_to"), md.get("indicator_filter_variable"), md.get("indicator_less_than"), md.get("indicator_months"), lo, hi)
        if key in direct:
            return direct[key]
        pers = months if md.get("indicator_months") == "mean" else [Y]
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

    def row(t):
        n, md = t["name"], t["md"]
        st = md.get("state_fips")
        kind = md.get("materializer")
        if kind == "irs_soi_slice":
            if md.get("filing_status", "All") != "All" or md.get("taxable_only") == "true":
                return None
            q = filer & (agi >= inf(md.get("agi_lower_bound"), -np.inf)) & (agi < inf(md.get("agi_upper_bound"), np.inf))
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

    cols, why = [], {}
    for t in targets():
        try:
            x = row(t)
        except Exception as e:
            x = None
            why.setdefault(repr(e)[:160], []).append(t["name"])
        cols.append(sparse.csr_matrix((1, nh), dtype=np.float32) if x is None else sparse.csr_matrix(np.asarray(x, np.float32)))
    sparse.save_npz(f"A{j}.npz", sparse.vstack(cols).tocsr(), compressed=False)
    if j == 0:
        print("not built", {k: (len(v), v[:3]) for k, v in why.items()})
    # Units and outcomes.
    ns = len(ids["spm_unit"])
    ms, sh = mem["spm_unit"], home["spm_unit"]
    young = age < 18
    kids = np.bincount(ms, young, ns).astype(int)
    size = np.bincount(ms, minlength=ns)
    poor = get("spm_unit_is_in_spm_poverty") > 0
    assert len(poor) == ns
    pay = np.bincount(ms, p["employment_income_before_lsr"].to_numpy(float), ns)
    on = np.array([get("snap", m) > 0 for m in months])
    out_of = np.array([get("is_snap_excluded_member", m) > 0 for m in months])
    c = (on[:, ms] & ~out_of).mean(0)
    any_on = on.any(0)
    inc = get("snap_earned_income_person") + get("snap_unearned_income_person")
    head = np.asarray(sim.calculate("is_tax_unit_head", Y)).astype(bool)
    g, lead, ratio, sets = links(p, age, ms, inc, head)
    cover = pd.read_csv("cover.csv")
    tab = np.full((9, 5), np.nan)
    tab[cover["a"], cover["b"]] = cover["share"]
    fill = cover["covered"].sum() / cover["people"].sum()
    e = np.nan_to_num(tab[np.minimum(size, 8), np.minimum(kids, 4)], nan=fill)
    hs = pd.read_csv("homes.csv").set_index(["year", "H_SEQ"])
    hs = hs[hs["on"] == 1]
    i1 = np.zeros(nh, int)
    i1[at[::-1]] = np.arange(len(p))[::-1]
    k2 = pd.MultiIndex.from_arrays([p["source_year"].to_numpy(int)[i1], pd.to_numeric(p["source_household_id"]).to_numpy(int)[i1]])
    said = hs["HFOODNO"].reindex(k2).fillna(0).to_numpy(float)
    onsize = np.bincount(sh, size * any_on, nh)
    said_u = np.minimum(said[sh] * size / np.maximum(onsize[sh], 1), size)
    full = np.bincount(ms, c, ns)
    share_on = on.mean(0)
    z = np.where(said[sh] > 0, said_u, e * size) * share_on
    # The same program worked out again for the smaller sets.
    ng = int(g.max()) + 1
    base = np.zeros(ng, np.int64)
    base[g] = p["person_spm_unit_id"].to_numpy().astype(np.int64)
    first = np.zeros(ng, bool)
    first[g] = lead
    q2 = p.copy()
    q2["person_spm_unit_id"] = g.astype(np.int64) + 1
    s2 = d["spm_unit"].set_index("spm_unit_id").loc[base].reset_index()
    s2["spm_unit_id"] = np.arange(ng, dtype=np.int64) + 1
    for v in s2:
        if v in ("spm_unit_pre_subsidy_childcare_expenses", "spm_unit_energy_subsidy", "receives_tanf", "takes_up_tanf_if_eligible", "receives_housing_assistance", "takes_up_housing_assistance_if_eligible"):
            s2.loc[~first, v] = False if s2[v].dtype == bool else 0
    d2 = {**d, "person": q2, "spm_unit": s2}
    sim2 = Microsimulation(dataset=dataset(d2))
    id2 = np.asarray(sim2.calculate("spm_unit_id", Y)).astype(np.int64) - 1
    back = np.argsort(id2)
    arr = lambda v, per: np.asarray(sim2.calculate(v, per)).astype(float)
    on2 = np.array([arr("snap", m)[back] > 0 for m in months])
    out2 = np.array([arr("is_snap_excluded_member", m) > 0 for m in months])
    usd2 = arr("snap", Y)[back]
    gh = np.zeros(ng, int)
    gh[g] = at
    gs = np.zeros(ng, int)
    gs[g] = ms
    c2 = (on2[:, g] & ~out2).mean(0)
    net = get("spm_unit_net_income")
    old_usd = get("snap")
    limit = get("spm_unit_spm_threshold")
    agree = float(np.mean((net < limit) == poor))
    poor_lead = (net - old_usd + np.bincount(gs, usd2 * first, ns)) < limit
    poor_all = (net - old_usd + np.bincount(gs, usd2, ns)) < limit
    ways = {"strict": np.bincount(ms, c * lead, ns), "main": np.bincount(ms, c * (lead | (ratio <= 1.3)), ns), "loose": np.bincount(ms, c * (lead | (ratio <= 2.0)), ns), "said": np.minimum(z, full), "again": np.bincount(ms, c2 * lead, ns), "again_all": np.bincount(ms, c2, ns)}
    old = np.bincount(ms, age >= 60, ns)
    gross, line = get("snap_gross_income"), get("snap_fpg")
    q = np.flatnonzero(any_on)
    U = {"home": sh[q], "size": size[q], "kids": kids[q], "old": old[q], "full": full[q], "kids_on": np.bincount(ms, c * young, ns)[q], "months": share_on[q], "ratio": (gross / np.maximum(line, 1))[q], "poor": poor[q], "pay": pay[q], "sets": sets[:ns][q] if len(sets) >= ns else np.pad(sets, (0, ns - len(sets)))[q], "usd": old_usd[q], "said_n": said[sh][q], "lead_n": np.bincount(ms, lead, ns)[q], "main_n": np.bincount(ms, lead | (ratio <= 1.3), ns)[q], "loose_n": np.bincount(ms, lead | (ratio <= 2.0), ns)[q], **{"way_" + a: b[q] for a, b in ways.items()}}
    U |= {"fips": state[sh][q]} | {a: get(v)[q] / 12 for a, v in (("gross", "snap_gross_income"), ("earned", "snap_earned_income"), ("net", "snap_net_income"), ("ded", "snap_excess_shelter_expense_deduction"), ("util", "snap_utility_allowance"), ("rent", "housing_cost"), ("most", "snap_max_allotment"))}
    # Homes on the program by number of people counted: whole units, then the survey's count, then the smaller sets.
    inside = np.where(share_on > 0, 1 / np.maximum(share_on, 1e-9), 0)
    size_of = {"full": full * inside, "said": ways["said"] * inside}
    H = {"people": np.bincount(at, minlength=nh), "kids": np.bincount(at, young, nh), "poor_people": np.bincount(sh, size * poor, nh), "poor_kids": np.bincount(sh, kids * poor, nh), "on_kids": np.bincount(sh, kids * share_on, nh), "on_people": np.bincount(sh, size * share_on, nh), "on_homes": np.bincount(sh, share_on, nh), "full": np.bincount(sh, full, nh), "pay": np.bincount(at, p["employment_income_before_lsr"].to_numpy(float), nh), "state": state, "most": np.zeros(nh, int), "count_kids": np.bincount(at, c * young, nh), "homes_kids": np.bincount(sh, share_on * (kids > 0), nh)}
    np.maximum.at(H["most"], sh, kids)
    for a, x in size_of.items():
        k = np.clip(np.floor(x + 0.5), 1, 6).astype(int)
        for b in range(1, 7):
            H[f"size_{a}_{b}"] = np.bincount(sh, share_on * (k == b), nh)
    H |= {"way_" + a: np.bincount(sh, b, nh) for a, b in ways.items()}
    for a, m in (("again", first), ("again_all", np.ones(ng, bool))):
        H["homes_" + a] = np.bincount(gh, on2.mean(0) * m, nh)
        H["usd_" + a] = np.bincount(gh, usd2 * m, nh)
        z2 = np.clip(np.bincount(g, c2, ng) / np.maximum(on2.mean(0), 1e-9) + 0.5, 1, 6).astype(int)
        for b in range(1, 7):
            H[f"size_{a}_{b}"] = np.bincount(gh, on2.mean(0) * m * (z2 == b), nh)
        H["count_kids_" + a] = np.bincount(at, c2 * young * (lead if a == "again" else 1), nh)
    H["poor_kids_again"], H["poor_people_again"] = np.bincount(sh, kids * poor_lead, nh), np.bincount(sh, size * poor_lead, nh)
    H["poor_kids_again_all"], H["poor_people_again_all"] = np.bincount(sh, kids * poor_all, nh), np.bincount(sh, size * poor_all, nh)
    # Homes with children: two people joined, size, pay.
    mu = mem["marital_unit"]
    two = np.bincount(mu)[mu] >= 2
    H["joined"] = (np.bincount(at, two, nh) > 0).astype(float)
    lead1 = np.zeros(len(p), bool)
    if "is_household_head" in p:
        lead1 |= p["is_household_head"].fillna(False).astype(bool).to_numpy()
    if "SPORDER" in p:
        lead1 |= pd.to_numeric(p["SPORDER"], errors="coerce").to_numpy() == 1
    H["pair"] = (np.bincount(at, two & lead1, nh) > 0).astype(float)
    H["earn"] = np.bincount(at, sum(np.abs(p[c].to_numpy(float)) for c in ("employment_income_before_lsr", "self_employment_income_before_lsr") if c in p), nh)
    fs = np.asarray(sim.calculate("filing_status", Y)).astype(str)
    H["hoh"], H["joint"] = np.bincount(th, filer & (fs == "HEAD_OF_HOUSEHOLD"), nh), np.bincount(th, filer & (fs == "JOINT"), nh)
    # Homes that said they were on the program, by whether the file has them on it.
    sb = np.digitize(gross / np.maximum(line, 1), [1e-9, 0.5, 1.0, 1.3])
    for a, m in (("on", any_on), ("off", ~any_on)):
        for b, m2 in (("k", kids > 0), ("n", kids == 0)):
            for i in range(5):
                H[f"rep_{a}_{b}_{i}"] = np.bincount(sh, (said[sh] > 0) & m & m2 & (sb == i), nh)
                H[f"all_{a}_{b}_{i}"] = np.bincount(sh, m & m2 & (sb == i), nh)
    lo = np.digitize(gross / np.maximum(line, 1), [0.5, 1.0 + 1e-9, 1.3 + 1e-9])
    for b, m2 in (("k", kids > 0), ("n", kids == 0)):
        for i in range(4):
            H[f"band_{b}_{i}"] = np.bincount(sh, share_on * m2 * (lo == i), nh)
    np.savez(f"s{j}.npz", agree=agree, **{"U_" + a: np.asarray(b, np.float32) for a, b in U.items()}, **{"H_" + a: np.asarray(b, np.float32) for a, b in H.items()})
    os.remove(disk / f"c{j}.pkl")
    return j


def more(w, H, copies, cells):
    x = outcomes(w, H, copies, cells)
    for a in ("again", "again_all"):
        x["a_" + a] = float(100 * (w @ H["poor_kids_" + a]) / (w @ H["kids"]))
        x["b_" + a] = float(100 * (w @ H["poor_people_" + a]) / (w @ H["people"]))
        x["homes_" + a], x["usd_" + a], x["count_kids_" + a] = (float(w @ H[k + a]) / 1e6 for k in ("homes_", "usd_", "count_kids_"))
    x["count_kids"], x["homes_kids"] = float(w @ H["count_kids"]) / 1e6, float(w @ H["homes_kids"]) / 1e6
    x |= family(w, H, copies, cells)
    x["sizes"] = {a: [float(w @ H[f"size_{a}_{b}"]) / 1e6 for b in range(1, 7)] for a in ("full", "said", "again", "again_all")}
    return x


def one_fit(k):
    f, jobs, T, C, S, G, H, copies, w1, U, lists = STATE
    rows, epochs, cfac, keep = jobs[k]
    t = time.time()
    c1 = C.copy()
    for q, m in (cfac or {}).items():
        c1[list(EXTRA[q]) if q in EXTRA else np.flatnonzero(G == q)] *= m
    w, c = f(rows, T[rows], c1[rows], S[rows], epochs)
    x = more(w, H, copies, keep)
    r = np.abs(f.M @ w - T) / S
    x |= {"rows": len(rows), "epochs": epochs, "sec": time.time() - t}
    for name, q in lists.items():
        e = np.minimum(r[q], CAP)
        x["miss_" + name] = {a: float((e * C[q])[G[q] == a].sum() / C[q][G[q] == a].sum()) for a in np.unique(G[q])}
        x["loss_" + name] = float((e * C[q]).sum() / C[q].sum())
        x["within10_" + name] = float((r[q] < 0.1).mean())
    x["rows_end"] = {q: float((f.M[v] @ w).sum() / T[v].sum()) for q, v in EXTRA.items()}
    x["us"] = {a: float((f.M[i] @ w)[0] / T[i]) for a, i in US.items()}
    if keep:
        q = np.array(list(WATCH.values()))
        x["watch"] = dict(zip(WATCH, (f.M[q] @ w / T[q]).round(4).tolist()))
        x["composition"], x["why"], x["places"] = composition(w, U), why(w, U), places(f.M, w, T)
        lw = lambda z: np.log(np.maximum(z, 1e-3 * f.w0) / f.w0)
        x["corr"] = float(np.corrcoef(lw(w), lw(w1))[0, 1])
    return k, x


def main(part, out):
    global STATE, EXTRA, US, WATCH, PLACES
    share, flag = PART[part]
    disk = room()
    say(part, shutil.disk_usage(disk).free // 10**9)
    fetch(HUB + NAT + "calibration_diagnostics.json", "diag.json")
    survey_table(disk).to_csv(out / "cover.csv", index=False)
    h = pd.read_csv("homes.csv")
    r = h[h["on"] == 1]
    one = r[r["units"] == 1]
    say("survey", {int(y): [round(float(d["w"].sum()) / 1e6, 3), round(float(d["w"] @ d["HFOODNO"]) / 1e6, 3), round(float(d["w"] @ d["n"]) / 1e6, 3)] for y, d in r.groupby("year")}, "one unit", round(float(one["w"].sum() / r["w"].sum()), 3))
    kid = r["k"] > 0
    say("survey with and without young", [[round(float(d["w"].sum()) / 3e6, 3), round(float(d["w"] @ d["HFOODNO"]) / 3e6, 3), round(float(d["w"] @ d["n"]) / 3e6, 3), round(float(d["w"] @ d["k"]) / 3e6, 3)] for d in (r[kid], r[~kid])])
    ln = h["year"].map({2023: 14580, 2024: 15060, 2025: 15650}) + (h["n"] - 1) * h["year"].map({2023: 5140, 2024: 5380, 2025: 5500})
    h["band"] = np.digitize(h["HTOTVAL"] / ln, [1e-9, 0.25, 0.5, 0.75, 1.0, 1.3])
    survey = {f"{int(y)}|{'k' if a else 'n'}|{'on' if o else 'off'}": np.bincount(d["band"], d["w"], 7).round(0).tolist() for (y, a, o), d in h.groupby(["year", h["k"] > 0, "on"])}
    subprocess.run([sys.executable, sys.argv[0], "prepare", str(disk), str(share), str(flag)], check=True)
    z = np.load("w.npz")
    w0, w1, copies, n = z["w0"], z["w1"], z["copies"], int(z["n"])
    import policyengine_us

    say("engine", policyengine_us.__file__)
    with mp.get_context("fork").Pool(3, maxtasksperchild=1) as pl:
        for i, x in enumerate(pl.imap_unordered(chunk, [(j, disk) for j in range(n)])):
            if isinstance(x, str):
                say("failed", x[-1500:])
                pl.terminate()
                sys.exit(3)
            say("part", i + 1, "of", n)
    s = [np.load(f"s{j}.npz") for j in range(n)]
    say("agree", [round(float(x["agree"]), 5) for x in s])
    H, U, lo = {}, {}, 0
    for x in s:
        for k in x.files:
            if k.startswith("H_"):
                H.setdefault(k[2:], []).append(x[k])
            if k.startswith("U_"):
                U.setdefault(k[2:], []).append(x[k] + lo if k == "U_home" else x[k])
        lo += len(x["H_people"])
    H = {k: np.concatenate(v).astype(float) for k, v in H.items()}
    U = {k: np.concatenate([np.asarray(a, float) for a in v]) for k, v in U.items()}
    A = sparse.hstack([sparse.load_npz(f"A{j}.npz") for j in range(n)]).tocsr()
    T = targets()
    nT = len(T)
    I = pd.DataFrame([{a: t[a] for a in ("name", "target", "start", "final", "share", "scale")} for t in T])
    I["group"] = I["name"].map(group_of)
    I["mine"], I["mine_final"], I["ok"] = A @ w0, A @ w1, np.diff(A.indptr) > 0
    I.to_csv(out / "rows.csv.gz", index=False)
    off = np.abs(I["mine"] / I["start"].where(I["start"] != 0) - 1)
    good = I["ok"].to_numpy()
    res = {"survey": survey, "homes": len(w0), "nnz": int(A.nnz), "check": {"rows": nT, "ok": int(I["ok"].sum()), "used": int(good.sum()), "used_share": float(I.loc[good, "share"].sum()), **{f"start_{t}": int((off < t).sum()) for t in (0.001, 0.01, 0.05)}}}
    res["check"]["moved"] = {g: int((off[I["group"] == g] > 0.001).sum()) for g in "NSDECPRT"}
    res["moved"] = I.loc[(off > 0.001) & ~I["group"].isin(list("NSD")), ["name", "start", "mine"]].values.tolist()[:200] if share == 1 else []
    say("check", res["check"])
    T_, C_, S_, G = I["target"].to_numpy(float), I["share"].to_numpy(float), I["scale"].to_numpy(float), I["group"].to_numpy(dtype=object)
    names = I["name"].to_numpy(dtype=str)
    nat = np.array(["national" in x for x in names])
    US = {a: int(np.flatnonzero((G == a) & nat)[0]) for a in "NSD"}
    fp = np.array([int(t["md"].get("state_fips") or 0) for t in T])
    PLACES = {g: {a: np.flatnonzero((G == a) & good & (fp > 0) & (np.isin(fp, AUTO) == (g == "auto"))) for a in "NSD"} for g in ("auto", "other")}
    bare = np.array([not t["md"].get("state_fips") and t["md"].get("agi_lower_bound") in (None, "", "-inf") and t["md"].get("agi_upper_bound") in (None, "", "inf") for t in T])
    WATCH = {names[i]: int(i) for i in np.flatnonzero(bare & np.isin(G, list("ECPR")) & good)}
    extra, eT, eC, EXTRA = [], [], [], {}
    o = nT

    def by_place(name, x, base):
        """The rows of a group with another count of the same thing."""
        nonlocal o
        st = H["state"].astype(int)
        m = []
        for i in base:
            f = T[i]["md"].get("state_fips")
            m.append(sparse.csr_matrix(np.asarray(x * (st == int(f)) if f else x, np.float32)))
        extra.append(sparse.vstack(m))
        EXTRA[name] = list(range(o, o + len(base)))
        o += len(base)
        eT.append(T_[base]); eC.append(C_[base])

    def us_rows(name, xs, ts, share):
        nonlocal o
        extra.append(sparse.vstack([sparse.csr_matrix(np.asarray(x, np.float32)) for x in xs]))
        EXTRA[name] = list(range(o, o + len(xs)))
        o += len(xs)
        eT.append(np.asarray(ts, float)); eC.append(np.full(len(xs), share))

    nb, sb, db = (np.flatnonzero((G == a) & good) for a in "NSD")
    for y in WAYS:
        by_place("N:" + y, H["way_" + y], nb)
    for y in ("again", "again_all"):
        by_place("S:" + y, H["homes_" + y], sb)
        by_place("D:" + y, H["usd_" + y], db)
    homes, people = T_[US["S"]], T_[US["N"]]
    usda = np.array([13.004, 3.587, 2.232, 1.466, 0.765, 0.541])
    c0 = float(C_[US["N"]])
    for y in ("full", "said", "again"):
        us_rows("size:" + y, [H[f"size_{y}_{b}"] for b in range(1, 7)], usda / usda.sum() * homes, c0)
    us_rows("young homes", [H["homes_kids"]], [7.327 / 21.595 * homes], c0)
    us_rows("young people", [H["count_kids"]], [15.560 / 40.168 * people], c0)
    U0 = 1.946773312460909e-07
    hk, nk = H["kids"], np.minimum(H["kids"], 4)
    eb = np.digitize(H["earn"], [1, 30000, 75000.01])
    pep = 73.13e6 / float(w0 @ hk)

    def held(name, xs):
        ts = [float(w0 @ x) * pep for x in xs]
        us_rows(name, xs, ts, 0.0)
        eC[-1] = U0 * np.sqrt(np.array(ts))

    held("a16", [hk * ((nk == a) & (eb == b)) for a in range(1, 5) for b in range(4)])
    held("b2", [hk * (H["pair"] > 0), hk * (H["pair"] <= 0)])
    uk = np.array([1.155 + 0.837 + 1.145, 1.279 + 1.062, 1.032, 0.817])
    un = np.array([4.153 + 1.653 + 1.824, 2.847 + 5.740, 2.864, 2.512]) - uk
    us_rows("bands", [H[f"band_k_{i}"] for i in range(4)] + [H[f"band_n_{i}"] for i in range(4)], np.append(uk, un) / 21.595 * homes, c0)
    M = sparse.vstack([A] + extra).tocsr()
    T_, C_ = np.concatenate([T_] + eT), np.concatenate([C_] + eC)
    S_ = np.concatenate([S_] + [np.maximum(x, 1) for x in eT])
    G = np.concatenate([G, np.array(["X"] * (o - nT), dtype=object)])
    listed = np.flatnonzero(good)
    res["fixed"] = {}
    for k, w in (("start", w0), ("published", w1)):
        x = more(w, H, copies, True) | {"composition": composition(w, U)}
        x["rows_end"] = {q: float((M[v] @ w).sum() / T_[v].sum()) for q, v in EXTRA.items()}
        x["us"] = {a: float((M[i] @ w)[0] / T_[i]) for a, i in US.items()}
        x["why"], x["places"] = why(w, U), places(M, w, T_)
        r = np.abs(M @ w - T_) / S_
        x["loss_own"] = float((np.minimum(r[listed], CAP) * C_[listed]).sum() / C_[listed].sum())
        res["fixed"][k] = x
    say("fixed", {k: [round(v["a"], 2), round(v["b"], 2)] for k, v in res["fixed"].items()})
    (out / f"{part}.json").write_text(json.dumps(res))
    full = 1500 if share == 1 else 60
    less = lambda g: listed[~np.isin(G[listed], list(g))]
    plus = lambda g, *n: np.concatenate([less(g)] + [np.array(EXTRA[x]) for x in n])
    H18 = ("a16", "b2")
    by_n = np.zeros(len(G), bool)
    by_n[:nT] = [("eitc" in x and "child" in x.split(".")[-1]) for x in names]
    jobs = {}
    for tail, h in (("", ()), (" + 18", H18)):
        jobs["full" + tail] = (plus("", *h) if h else listed, full, None, True)
        for g in ("N", "D", "ND", "NSD"):
            jobs["less " + g + tail] = (plus(g, *h) if h else less(g), full, None, True)
        jobs["N as main" + tail] = (plus("N", "N:main", *h), full, None, True)
    if share != 1:
        jobs = {k: jobs[k] for k in ("full", "less N + 18", "less D")}
    res["refits"] = {}
    f = Fit(M, w0)
    STATE = (f, jobs, T_, C_, S_, G, H, copies, w1, U, {"own": listed, "rest": less("N"), "far": less("NSD"), "far2": less("NSDEC")})
    gc.collect()
    say("fits", len(jobs), M.nnz, "watch", len(WATCH), "by number", int(by_n.sum()))
    with mp.get_context("fork").Pool(4) as pl:
        for k, x in pl.imap_unordered(one_fit, list(jobs)):
            res["refits"][k] = x
            (out / f"{part}.json").write_text(json.dumps(res))
            if len(res["refits"]) % 8 == 1:
                say("refit", len(res["refits"]), "of", len(jobs), round(x["sec"]))
            if time.time() - T0 > LIMIT:
                say("time is up")
                pl.terminate()
                break
    say("end")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]))
    else:
        main(sys.argv[1], Path(sys.argv[2]))

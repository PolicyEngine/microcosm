"""Rows of a public target list on a public file, and refits. usage: score.py <part> <output folder>"""

import gc
import itertools
import json
import multiprocessing as mp
import os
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
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py
import numpy as np
import pandas as pd
import tables
from scipy import sparse
from scipy.sparse.csgraph import connected_components

HUB = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/"
LOC = "microcosm-us-2024-local/populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z/"
NAT = "microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/"
PART = {"p0": (1.0, "a"), "p2": (0.02, "t")}
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
Y = 2024
SIZE = 15000
CAP = 10.0
LIMIT = 295 * 60
T0 = time.time()
MAP = {
    "business_net_income_less_loss": "total_self_employment_income", "capital_gains_gross": "capital_gains", "estate_losses": "estate_income", "miscellaneous_losses": "miscellaneous_income", "deductible_mortgage_interest": "deductible_mortgage_interest_tax_unit",
    "ira_distributions": "taxable_ira_distributions", "ordinary_dividends": "ordinary_dividend_income", "partnership_and_s_corp_net_income_less_loss": "tax_unit_partnership_s_corp_income", "partnership_losses": "partnership_income", "s_corp_losses": "s_corp_income",
    "partnership_and_s_corp_income": "tax_unit_partnership_s_corp_income", "partnership_and_s_corp_losses": "tax_unit_partnership_s_corp_income", "qualified_dividends": "qualified_dividend_income", "rent_and_royalty_net_income_less_loss": "rental_income", "tax_filer_individual_count": "tax_unit_size", "taxable_social_security": "tax_unit_taxable_social_security",
    "total_pension_income": "pension_income", "total_social_security": "tax_unit_social_security", "exempt_interest": "tax_exempt_interest_income",
    "business_net_profits": "self_employment_income", "business_net_losses": "self_employment_income", "rent_and_royalty_net_losses": "rent_and_royalty_net_income",
}
NET = {"business_net_income_less_loss", "partnership_and_s_corp_net_income_less_loss", "rent_and_royalty_net_income_less_loss"}
DEFS = ("geography_level", "materializer", "measure_mode", "source_variable", "variable", "base_variable", "base_variables", "agi_lower_bound", "agi_upper_bound", "itemized_only", "taxable_only", "filing_status", "age_lower_bound", "age_upper_bound", "indicator_map_to", "indicator_filter_variable", "indicator_less_than", "indicator_months", "source_measure_id", "target_role")
FPG1, FPGN = 15060.0, 5380.0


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


def words(a):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def plain(v):
    s = pd.Series(v)
    miss = s.isna()
    kinds = set(map(type, s[~miss].unique()[:50]))
    if kinds <= {bool, np.bool_}:
        return s.astype(bool).to_numpy() if not miss.any() else s.astype(float).to_numpy()
    if kinds <= {int, float, np.int64, np.float64}:
        return s.astype(float).to_numpy()
    return s.map(lambda x: x.decode() if isinstance(x, bytes) else str(x), na_action="ignore").to_numpy(dtype=object)


class Store:
    """Reader of a pandas fixed-format file: numbers by memory map, text blocks from side files."""

    def __init__(self, path, side):
        self.path, self.side = str(path), Path(side)
        self.h, self.t = h5py.File(path, "r"), tables.open_file(path, "r")

    def cols(self, key):
        return [c for c in words(self.h[key]["axis0"][:])]

    def blocks(self, key):
        g, i = self.h[key], 0
        while f"block{i}_items" in g:
            yield i, words(g[f"block{i}_items"][:]), getattr(self.t.get_node("/" + key), f"block{i}_values")
            i += 1

    def text(self, key, want):
        """Write every wanted text column of a table to side files, once."""
        n = len(self.h[key]["axis1"])
        for i, names, node in self.blocks(key):
            if not isinstance(node, tables.VLArray) or not set(names) & set(want):
                continue
            a = np.asarray(node[0], dtype=object)
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            if a.shape[0] != n:
                a = a.T
            for j, c in enumerate(names):
                if c not in want:
                    continue
                x = plain(a[:, j])
                if x.dtype == object:
                    code, cat = pd.factorize(x)
                    np.save(self.side / f"{key}.{c}.code.npy", code.astype(np.int32))
                    (self.side / f"{key}.{c}.json").write_text(json.dumps([str(q) for q in cat]))
                else:
                    np.save(self.side / f"{key}.{c}.npy", x)
            del a
            gc.collect()

    def read(self, key, want, rows=None):
        n = len(self.h[key]["axis1"])
        rows = np.arange(n) if rows is None else rows
        out = {}
        for i, names, node in self.blocks(key):
            use = [j for j, c in enumerate(names) if c in want]
            if not use:
                continue
            if isinstance(node, tables.VLArray):
                for j in use:
                    c = names[j]
                    if (self.side / f"{key}.{c}.npy").exists():
                        out[c] = np.asarray(np.load(self.side / f"{key}.{c}.npy", mmap_mode="r")[rows])
                    else:
                        cat = np.array(json.loads((self.side / f"{key}.{c}.json").read_text()) + [None], dtype=object)
                        out[c] = cat[np.asarray(np.load(self.side / f"{key}.{c}.code.npy", mmap_mode="r")[rows])]
                continue
            off = h5py.h5d.open(self.h.id, f"{key}/block{i}_values".encode()).get_offset()
            assert node.shape == (n, len(names)), (key, i)
            if off is not None:
                m = np.memmap(self.path, mode="r", dtype=node.dtype, offset=off, shape=node.shape)
                got = np.concatenate([np.asarray(m[r])[:, use] for r in np.array_split(rows, max(1, len(rows) // 40000))]) if len(rows) else np.empty((0, len(use)))
            else:
                got = np.asarray(node[rows.min() : rows.max() + 1])[rows - rows.min()][:, use]
            for q, j in enumerate(use):
                out[names[j]] = got[:, q]
        return pd.DataFrame({c: out[c] for c in want if c in out})

    def close(self):
        self.h.close()
        self.t.close()


def engine_cols(cols):
    return [c for c in cols if c[0].islower() and not c.startswith("puf_capital_gains_tail_")]


def targets():
    d = json.load(open("diag.json"))
    out = []
    for t in d["targets"]:
        m = {k: v for k, v in (t.get("metadata") or {}).items() if not k.startswith("ledger_")}
        out.append(dict(name=t["target_name"].split("@")[0], target=t["target"], start=t["initial_estimate"], final=t["final_estimate"], share=t["target_loss_weight_share"], scale=t["target_loss_scale"], md=m))
    return out


def group_of(n, m):
    e = n.split(".")[-1]
    if n.startswith("usda_snap"):
        return "N" if e == "average_monthly_persons" else "S"
    if "irs_soi" in n:
        if e == "return_count":
            return "R"
        if e == "tax_filer_individual_count":
            return "P"
        if e.startswith("eitc"):
            return "E"
        return "C" if e.startswith(("ctc", "actc")) else "T"
    return "A" if m.get("materializer") == "population_age" else "T"


def child_rule(n):
    c = re.search(r"(no|one|two|three)(_or_more)?_(qualifying_)?child", n)
    return {"no": 0, "one": 1, "two": 2, "three": 3}[c[1]] if c else -1


def plan(T):
    """Row definitions without their place: definition -> level -> {place code: row}."""
    P = {}
    for i, t in enumerate(T):
        m = t["md"]
        kind = m.get("materializer")
        if kind is None:
            kind = "homes" if m.get("source_measure_id") == "B11001_001E" else "people"
        key = (kind, tuple(m.get(k) for k in DEFS[2:-2]), child_rule(t["name"]))
        if m.get("congressional_district_geoid"):
            lev, codes = "cd", [int(m["congressional_district_geoid"])]
        elif m.get("county_fips"):
            lev, codes = "county", [int(x) for x in (m.get("cross_grain_members") or m["county_fips"]).split(",")]
        else:
            lev, codes = "state", [int(m["state_fips"])]
        for c in codes:
            assert c not in P.get(key, {}).get(lev, {}), t["name"]
            P.setdefault(key, {}).setdefault(lev, {})[c] = i
    return P


def survey_table(disk):
    """The survey's own count of people covered, by home, and its mean share by size and children."""
    out = []
    for y in (2024, 2025, 2026):
        z = zipfile.ZipFile(fetch(f"https://www2.census.gov/programs-surveys/cps/datasets/{y}/march/asecpub{y % 100}csv.zip", disk / f"a{y}.zip"))
        get = lambda pat: z.open([x for x in z.namelist() if re.search(pat, x)][0])
        h = pd.read_csv(get(r"hhpub\d\d\.csv$"), usecols=lambda c: c.upper() in ("H_SEQ", "HFOODSP", "HFOODNO", "HFOODMO", "HSUP_WGT", "H_HHTYPE"))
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
    h[["year", "H_SEQ", "on", "HFOODNO", "HFOODMO", "n", "k", "units", "w"]].to_csv("homes.csv", index=False)
    r = h[h["on"] == 1].copy()
    r["a"], r["b"] = r["n"].clip(upper=8).astype(int), r["k"].clip(upper=4).astype(int)
    r["c"] = np.minimum(r["HFOODNO"], r["n"])
    r["part"], r["covered"], r["people"] = r["w"] * r["c"] / r["n"], r["w"] * r["c"], r["w"] * r["n"]
    q = r.groupby(["a", "b"]).agg(part=("part", "sum"), rows=("w", "size"), homes=("w", "sum"), covered=("covered", "sum"), people=("people", "sum")).reset_index()
    q["share"] = q["part"] / q["homes"]
    q.to_csv("cover.csv", index=False)
    return q


def prepare(disk, share):
    big = fetch(HUB + LOC + "microcosm_us_2024_acs_local.h5", disk / "d.h5")
    say("got", os.path.getsize(big))
    s = Store(big, disk)
    want = {k: engine_cols(s.cols(k)) for k in ("household", "person") + GROUPS}
    want["household"] += [c for c in ("WGTP", "TYPEHUGQ") if c in s.cols("household")]
    want["person"] += [c for c in ("SPORDER",) if c in s.cols("person")]
    s.text("person", want["person"] + ["PWGTP", "SPORDER"])
    gc.collect()
    for k in ("household",) + GROUPS:
        s.text(k, want[k])
    say("text done")
    h = s.read("household", ["household_id", "household_spine", "household_weight", "WGTP"])
    q = s.read("person", ["person_household_id", "PWGTP", "SPORDER"] + [f"person_{g}_id" for g in GROUPS])
    nh = len(h)
    at = pd.Index(h["household_id"]).get_indexer(q["person_household_id"])
    assert (at >= 0).all()
    np.save(disk / "at.person.npy", at.astype(np.int32))
    for g in GROUPS:
        i = s.read(g, [f"{g}_id"])[f"{g}_id"]
        m = pd.Index(i).get_indexer(q[f"person_{g}_id"])
        x = np.full(len(i), -1, np.int32)
        x[m] = at
        np.save(disk / f"at.{g}.npy", x)
    acs = (h["household_spine"].astype(str) != "asec_puf").to_numpy()
    pw = np.zeros(nh)
    np.maximum.at(pw, at, np.where(q["SPORDER"].astype(float) == 1, q["PWGTP"].astype(float).fillna(0), 0))
    w = h["WGTP"].astype(float).fillna(0).to_numpy()
    raw = np.where(w > 0, w, pw) * acs
    s.close()
    with pd.HDFStore(fetch(HUB + NAT + "microcosm_us_2024.h5", disk / "b.h5"), "r") as b:
        B = b["household"][["household_id"]].copy()
    os.unlink(disk / "b.h5")
    z = np.load(fetch(HUB + NAT + "microcosm_us_2024_calibration.npz", disk / "z.npz"), allow_pickle=True)
    f, i0 = z["household_weight"].astype(float), z["initial_household_weight"].astype(float)
    j = pd.Index(B["household_id"]).get_indexer(h["household_id"])
    ok = ~acs & (j >= 0)
    M = f.sum()
    fin, ini = np.zeros(nh), np.zeros(nh)
    fin[ok], ini[ok] = f[j[ok]], i0[j[ok]]
    start = 0.8 * M * raw / raw.sum() + 0.2 * M * fin / fin.sum()
    own = 0.8 * M * raw / raw.sum() + 0.2 * M * ini / ini.sum()
    use = np.arange(nh) if share == 1 else np.sort(np.random.default_rng(5).choice(nh, int(nh * share), replace=False))
    np.savez("w.npz", use=use, w0=start[use], w1=h["household_weight"].astype(float).to_numpy()[use], own=own[use], acs=acs[use])
    (Path("want.json")).write_text(json.dumps(want))
    say("prepared", nh, "homes, survey half", int((~acs).sum()), "matched", int(ok.sum()), "zero starts", int((start[use] <= 0).sum()))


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


def chunk(a):
    try:
        return work(*a)
    except Exception:
        return traceback.format_exc()


def work(j, disk, rows):
    """All rows and outcomes of one part of the homes."""
    out = Path(f"r{j}.npz")
    if out.exists():
        return j
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    s = Store(disk / "d.h5", disk)
    want = json.loads(Path("want.json").read_text())
    h = s.read("household", want["household"], rows)
    inside = np.zeros(len(s.h["household"]["axis1"]), bool)
    inside[rows] = True
    t = {}
    for k in ("person",) + GROUPS:
        x = np.load(disk / f"at.{k}.npy", mmap_mode="r")
        t[k] = s.read(k, want[k], np.flatnonzero(inside[np.maximum(x, 0)] & (x >= 0)))
    s.close()
    p = t.pop("person")
    for c in ("parent_1_id", "parent_2_id"):
        if c in p:
            p[c] = p[c].fillna(0).astype("int64")
    hh = h[[c for c in h if c[0].islower()]]
    ds = USSingleYearDataset(person=p[[c for c in p if c != "SPORDER"]], household=hh, **t, time_period=Y)
    try:
        from policyengine_us.data import extend_single_year_dataset

        ds = extend_single_year_dataset(ds, end_year=Y)
    except Exception as e:
        print("not cut to one year", repr(e)[:200])
    sim = Microsimulation(dataset=ds)
    known = sim.tax_benefit_system.variables
    nh = len(h)
    at = pd.Index(h["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    memo = {}

    def get(v, per=Y):
        if (v, per) not in memo:
            x = sim.calculate(v, per)
            memo[v, per] = np.asarray(getattr(x, "values", x)).astype(float)
        return memo[v, per]

    ids, mem, home = {}, {}, {"person": at, "household": np.arange(nh)}
    for g in GROUPS:
        ids[g] = np.asarray(sim.calculate(f"{g}_id", Y)).astype(np.int64)
        mem[g] = pd.Index(ids[g]).get_indexer(p[f"person_{g}_id"].to_numpy().astype(np.int64))
        assert (mem[g] >= 0).all()
        home[g] = np.zeros(len(ids[g]), int)
        home[g][mem[g]] = at
    assert (np.asarray(sim.calculate("household_id", Y)).astype(np.int64) == h["household_id"].to_numpy().astype(np.int64)).all()
    age = p["age"].to_numpy(float)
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

    def person_of(v, per):
        x, e = get(v, per), ent(v)
        return x if e == "person" else x[at] if e == "household" else x[mem[e]]

    months = [f"{Y}-{m:02d}" for m in range(1, 13)]

    def home_vector(key):
        kind, d, child = key
        md = dict(zip(DEFS[2:-2], d))
        lo, hi, mode = md["age_lower_bound"], md["age_upper_bound"], md["measure_mode"] or "sum"
        if kind == "homes":
            return (~pd.to_numeric(h["TYPEHUGQ"], errors="coerce").isin([2, 3])).to_numpy(float)
        if kind == "people":
            return np.bincount(at, minlength=nh).astype(float)
        if kind == "population_age":
            return np.bincount(at, (age >= inf(lo, -np.inf)) & (age < inf(hi, np.inf)), nh).astype(float)
        if kind == "irs_soi_slice":
            assert (md["filing_status"] or "All") == "All" and md["taxable_only"] != "true"
            q = filer & (agi >= inf(md["agi_lower_bound"], -np.inf)) & (agi < inf(md["agi_upper_bound"], np.inf))
            if child >= 0:
                q &= (ec >= 3) if child == 3 else (ec == child)
            v = md["source_variable"] or md["variable"]
            if md["itemized_only"] == "true":
                q &= items
            x = soi(v)
            if mode == "indicator_sum" and v != "count":
                x = (x != 0) if v in NET else (x > 0)
            return np.bincount(th, np.where(q, x, 0), nh)
        assert kind == "policyengine_variable", kind
        bv = tuple((md["base_variable"] or md["base_variables"]).split(","))
        tot = 0
        pers = months if md["indicator_months"] == "mean" else [Y]
        for per in pers:
            if md["indicator_map_to"] == "person":
                x, e = np.sum([person_of(v, per) for v in bv], axis=0), "person"
            else:
                e = ent(bv[0])
                x = np.sum([get(v, per) for v in bv], axis=0)
            fl = md["indicator_filter_variable"]
            on = person_of(fl, per) > 0 if fl else np.ones(len(x), bool)
            if mode == "less_than_indicator_sum":
                x = ((x < float(md["indicator_less_than"])) & on).astype(float)
            elif mode == "indicator_sum":
                x = ((x > 0) & on).astype(float)
            else:
                x = np.where(on, x, 0)
            tot = tot + np.bincount(home[e], x, nh)
        return tot / len(pers)

    num = lambda c: pd.to_numeric(h[c], errors="coerce").fillna(-1).to_numpy().astype(int) if c in h else np.full(nh, -1)
    code = {"state": num("state_fips"), "cd": num("congressional_district_geoid"), "county": num("county_fips"), "county2": num("county_fips_2023")}
    T = targets()
    nT = len(T)
    R, C, V, why = [], [], [], {}
    for key, levels in plan(T).items():
        try:
            x = np.asarray(home_vector(key), float)
        except Exception as e:
            why[repr(e)[:160]] = why.get(repr(e)[:160], 0) + sum(map(len, levels.values()))
            continue
        for lev, places in levels.items():
            look = np.full(60000, -1)
            look[list(places)] = list(places.values())
            for name, up in ((lev, 0), ("county2", nT)) if lev == "county" else ((lev, 0),):
                r = np.where((code[name] >= 0) & (code[name] < 60000), look[np.clip(code[name], 0, 59999)], -1)
                m = np.flatnonzero((r >= 0) & (x != 0))
                R.append(r[m] + up)
                C.append(m)
                V.append(x[m])
    if j == 0:
        print("not built", why)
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
    acs = (h["household_spine"].astype(str) != "asec_puf").to_numpy()
    cover = pd.read_csv("cover.csv")
    tab = np.full((9, 5), np.nan)
    tab[cover["a"], cover["b"]] = cover["share"]
    fill = cover["covered"].sum() / cover["people"].sum()
    e = np.nan_to_num(tab[np.minimum(size, 8), np.minimum(kids, 4)], nan=fill)
    hs = pd.read_csv("homes.csv").set_index(["year", "H_SEQ"])
    hs = hs[hs["on"] == 1]
    i1 = np.full(nh, 0)
    i1[at[::-1]] = np.arange(len(p))[::-1]
    k2 = pd.MultiIndex.from_arrays([pd.to_numeric(p["source_year"], errors="coerce").fillna(0).to_numpy(int)[i1], pd.to_numeric(p["source_household_id"], errors="coerce").fillna(-1).to_numpy(int)[i1]])
    said = np.where(acs, 0, hs["HFOODNO"].reindex(k2).fillna(0).to_numpy(float))
    onsize = np.bincount(sh, size * any_on, nh)
    said_u = np.minimum(said[sh] * size / np.maximum(onsize[sh], 1), size)
    full = np.bincount(ms, c, ns)
    share_on = on.mean(0)
    z = np.where(said[sh] > 0, said_u, e * size) * share_on
    ways = {"strict": np.bincount(ms, c * lead, ns), "main": np.bincount(ms, c * (lead | (ratio <= 1.3)), ns), "loose": np.bincount(ms, c * (lead | (ratio <= 2.0)), ns), "said": np.minimum(z, full)}
    old = np.bincount(ms, age >= 60, ns)
    gross = get("snap_gross_income")
    line = get("snap_fpg")
    q = np.flatnonzero(any_on)
    U = {"home": sh[q], "size": size[q], "kids": kids[q], "old": old[q], "full": full[q], "kids_on": np.bincount(ms, c * young, ns)[q], "months": share_on[q], "ratio": (gross / np.maximum(line, 1))[q], "poor": poor[q], "pay": pay[q], "sets": sets[:ns][q] if len(sets) >= ns else np.pad(sets, (0, ns - len(sets)))[q], "usd": get("snap")[q], "said_n": said[sh][q], "lead_n": np.bincount(ms, lead, ns)[q], "main_n": np.bincount(ms, lead | (ratio <= 1.3), ns)[q], "loose_n": np.bincount(ms, lead | (ratio <= 2.0), ns)[q], **{"way_" + a: b[q] for a, b in ways.items()}}
    H = {"people": np.bincount(at, minlength=nh), "kids": np.bincount(at, young, nh), "poor_people": np.bincount(sh, size * poor, nh), "poor_kids": np.bincount(sh, kids * poor, nh), "on_kids": np.bincount(sh, kids * share_on, nh), "on_people": np.bincount(sh, size * share_on, nh), "on_homes": np.bincount(sh, share_on, nh), "full": np.bincount(sh, full, nh), "pay": np.bincount(at, p["employment_income_before_lsr"].to_numpy(float), nh), "state": code["state"], "eitc_kids": np.bincount(th, (get("eitc") > 0) * (ec > 0), nh), "most": np.zeros(nh, int), "poor_line_kids": np.bincount(sh, kids * ((gross / np.maximum(line, 1)) <= 1), nh)}
    np.maximum.at(H["most"], sh, kids)
    H |= {"way_" + a: np.bincount(sh, b, nh) for a, b in ways.items()}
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
    np.savez(out, R=np.concatenate(R).astype(np.int32), C=np.concatenate(C).astype(np.int32), V=np.concatenate(V).astype(np.float32), **{"U_" + a: np.asarray(b, np.float32) for a, b in U.items()}, **{"H_" + a: np.asarray(b, np.float32) for a, b in H.items()})
    return j


class Fit:
    """The build's own solver steps: Adam on log weights in batches, a cap of five times the start, the homes' total held."""

    def __init__(self, M, w0, epochs=1500, batch=400):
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
    x |= family(w, H, acs, cells)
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


def one_fit(k):
    f, jobs, T, C, S, G, H, acs, w1, U, lists = STATE
    rows, epochs, start, keep = jobs[k]
    t = time.time()
    w, c = f(rows, T[rows], C[rows], S[rows], epochs, start)
    x = outcomes(w, H, acs, keep)
    r = np.abs(f.M @ w - T) / S
    x |= {"rows": len(rows), "epochs": epochs, "sec": time.time() - t}
    for name, q in lists.items():
        e = np.minimum(r[q], CAP)
        x["miss_" + name] = {a: float((e * C[q])[G[q] == a].sum() / C[q][G[q] == a].sum()) for a in np.unique(G[q])}
        x["loss_" + name] = float((e * C[q]).sum() / C[q].sum())
        x["within10_" + name] = float((r[q] < 0.1).mean())
    if keep:
        x["composition"] = composition(w, U)
        lw = lambda z: np.log(np.maximum(z, 1e-3 * f.w0) / f.w0)
        x["corr"] = float(np.corrcoef(lw(w), lw(w1))[0, 1])
    return k, x


def main(part, out):
    global STATE
    share, which = PART[part]
    disk = room()
    say(part, shutil.disk_usage(disk).free // 10**9)
    fetch(HUB + LOC + "calibration_diagnostics.json", "diag.json")
    q = survey_table(disk)
    q.to_csv(out / "cover.csv", index=False)
    h = pd.read_csv("homes.csv")
    r = h[h["on"] == 1]
    say("survey", {int(y): [round(float(d["w"].sum()) / 1e6, 3), round(float(d["w"] @ d["HFOODNO"]) / 1e6, 3), round(float(d["w"] @ d["n"]) / 1e6, 3)] for y, d in r.groupby("year")})
    subprocess.run([sys.executable, sys.argv[0], "prepare", str(disk), str(share)], check=True)
    z = np.load("w.npz")
    use, w0, w1, own, acs = (z[k] for k in ("use", "w0", "w1", "own", "acs"))
    import policyengine_us

    say("engine", policyengine_us.__file__)
    parts = [use[i : i + SIZE] for i in range(0, len(use), SIZE)]
    with mp.get_context("fork").Pool(4, maxtasksperchild=1) as pl:
        for i, x in enumerate(pl.imap_unordered(chunk, [(j, disk, q) for j, q in enumerate(parts)])):
            if isinstance(x, str):
                say("failed", x[-1500:])
                pl.terminate()
                sys.exit(3)
            if i % 10 == 0:
                say("part", i + 1, "of", len(parts))
    say("rows built")
    os.unlink(disk / "d.h5")
    T = targets()
    nT = len(T)
    R, C, V, H, U = [], [], [], {}, {}
    lo = 0
    for j, q in enumerate(parts):
        d = np.load(f"r{j}.npz")
        R.append(d["R"]); C.append(d["C"] + lo); V.append(d["V"])
        for k in d.files:
            if k.startswith("H_"):
                H.setdefault(k[2:], []).append(d[k])
            if k.startswith("U_"):
                U.setdefault(k[2:], []).append(d[k] + lo if k == "U_home" else d[k])
        lo += len(q)
    H = {k: np.concatenate(v).astype(float) for k, v in H.items()}
    U = {k: np.concatenate([np.asarray(a, float) for a in v]) for k, v in U.items()}
    A = sparse.coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(2 * nT, len(use))).tocsr()
    del R, C, V
    I = pd.DataFrame([{a: t[a] for a in ("name", "target", "start", "final", "share", "scale")} for t in T])
    I["group"] = [group_of(t["name"], t["md"]) for t in T]
    s0 = A @ w0
    a, b = s0[:nT], s0[nT:]
    alt = np.abs(b - I["start"]) < np.abs(a - I["start"])
    pick = np.where(alt, np.arange(nT) + nT, np.arange(nT))
    A = A[pick].tocsr()
    I["built"], I["mine"], I["mine_final"], I["alt"] = A @ w0, A @ w0, A @ w1, alt
    I["ok"] = np.diff(A.indptr) > 0
    I.to_csv(out / "rows.csv.gz", index=False)
    off = np.abs(I["mine"] / I["start"].where(I["start"] != 0) - 1)
    offf = np.abs(I["mine_final"] / I["final"].where(I["final"] != 0) - 1)
    tight = 0.05 if share == 1 else 9
    good = (I["ok"] & (off < tight)).to_numpy()
    res = {"homes": len(use), "nnz": int(A.nnz), "check": {"rows": nT, "ok": int(I["ok"].sum()), "alt": int(alt.sum()), "used": int(good.sum()), "used_share": float(I.loc[good, "share"].sum()), **{f"start_{t}": int((off < t).sum()) for t in (0.001, 0.01, 0.05)}, **{f"final_{t}": int((offf < t).sum()) for t in (0.001, 0.01, 0.05)}, **{f"start_share_{t}": float(I.loc[off < t, "share"].sum()) for t in (0.001, 0.01, 0.05)}}}
    say("check", res["check"])
    say("worst groups", I.assign(off=off).groupby("group")["off"].describe(percentiles=[0.5, 0.9, 0.99]).round(4).to_string())
    n = len(use)
    st = H["state"].astype(int)
    T_, C_, S_, G = I["target"].to_numpy(float), I["share"].to_numpy(float), I["scale"].to_numpy(float), I["group"].to_numpy(dtype=object)
    # The other ways of counting, one set of rows each, same targets.
    extra, eT, eC, eS, eG, where = [], [], [], [], [], {}
    base = np.flatnonzero((G == "N") & good)
    fips = [int(T[i]["md"]["state_fips"]) for i in base]
    o = nT
    for way in ("strict", "main", "loose", "said"):
        x = H["way_" + way]
        row = np.full(100, -1)
        row[fips] = np.arange(len(base))
        r = row[np.clip(st, 0, 99)]
        m = np.flatnonzero((r >= 0) & (x != 0))
        extra.append(sparse.coo_matrix((x[m].astype(np.float32), (r[m], m)), shape=(len(base), n)))
        where[way] = np.arange(o, o + len(base))
        o += len(base)
        eT.append(T_[base]); eC.append(C_[base]); eS.append(S_[base]); eG.append(np.array(["N"] * len(base), dtype=object))
    U0 = 2.2565823181947824e-07
    hk, nk = H["kids"], np.minimum(H["kids"], 4)
    eb = np.digitize(H["earn"], [1, 30000, 75000.01])
    base_w = own * acs
    pep = 73.13e6 / float(base_w @ hk)

    def held(name, xs):
        nonlocal o
        ts, rs = [], []
        for x in xs:
            ts.append(float(base_w @ x) * pep)
            rs.append(sparse.csr_matrix(np.asarray(x, np.float32)))
        ts = np.array(ts)
        extra.append(sparse.vstack(rs))
        where[name] = np.arange(o, o + len(ts))
        o += len(ts)
        eT.append(ts); eC.append(U0 * np.sqrt(ts)); eS.append(np.maximum(ts, 1)); eG.append(np.array(["X"] * len(ts), dtype=object))

    held("a16", [hk * ((nk == a) & (eb == b)) for a in range(1, 5) for b in range(4)])
    held("b2", [hk * (H["pair"] > 0), hk * (H["pair"] <= 0)])
    if share == 1:
        held("st", (hk * (st == f) * v for f in sorted(set(st.tolist())) for v in (H["pair"] > 0, H["pair"] <= 0, hk >= 3, H["earn"] <= 0)))
    M = sparse.vstack([A] + extra).tocsr()
    T_, C_, S_, G = np.concatenate([T_] + eT), np.concatenate([C_] + eC), np.concatenate([S_] + eS), np.concatenate([G] + eG)
    ok = np.concatenate([good, np.ones(o - nT, bool)])
    listed = np.flatnonzero(ok & (np.arange(o) < nT))
    fit = Fit(M, w0)
    res["fixed"] = {k: outcomes(w, H, acs, True) | {"composition": composition(w, U)} for k, w in (("start", w0), ("published", w1), ("own", own))}
    for k in ("start", "published", "own"):
        w = {"start": w0, "published": w1, "own": own}[k]
        r = np.abs(M @ w - T_) / S_
        res["fixed"][k]["loss_own"] = float((np.minimum(r[listed], CAP) * C_[listed]).sum() / C_[listed].sum())
        res["fixed"][k]["ways"] = {y: float((M[q] @ w).sum() / T_[q].sum()) for y, q in where.items()} | {"now": float((M[base] @ w).sum() / T_[base].sum())}
    say("fixed", {k: [round(v["a"], 2), round(v["b"], 2)] for k, v in res["fixed"].items()})
    (out / f"{part}.json").write_text(json.dumps(res))
    letters = "NSECPRAT"
    of = lambda take: listed[np.isin(G[listed], list(take))]
    long, short = (1500, 400) if share == 1 else (60, 30)
    jobs = {}
    names = I["name"].to_numpy(dtype=str)
    by_n = np.zeros(o, bool)
    by_n[:nT] = [("eitc" in x and "child" in x) for x in names]
    is_usd = np.zeros(o, bool)
    is_usd[:nT] = [x.startswith("usda_snap") and x.endswith("total_benefits") for x in names]
    less = lambda g, *h: np.concatenate([listed[~np.isin(G[listed], list(g))]] + [where[x] for x in h])
    H18 = ("a16", "b2")
    jobs["full"] = (listed, long, None, True)
    jobs["full + 18"] = (less("", *H18), long, None, True)
    jobs["less N"] = (less("N"), long, None, True)
    jobs["less N + 18"] = (less("N", *H18), long, None, True)
    if which == "a":
        jobs["full + st"] = (less("", "st"), long, None, True)
        jobs["less N + st"] = (less("N", "st"), long, None, True)
        for g in ("EC", "E", "C", "R", "P", "ER", "S", "A"):
            jobs["less " + g] = (less(g), long, None, True)
        jobs["less E by number"] = (listed[~by_n[listed]], long, None, True)
        jobs["less usd"] = (listed[~is_usd[listed]], long, None, True)
        for g in ("EC", "R", "P", "S", "NS"):
            jobs["less " + g + " + 18"] = (less(g, *H18), long, None, True)
        jobs["less usd + 18"] = (np.concatenate([listed[~is_usd[listed]]] + [where[x] for x in H18]), long, None, True)
        for y in ("strict", "main", "loose", "said"):
            jobs["N as " + y + " + 18"] = (less("N", y, *H18), long, None, True)
    mixes = ["".join(c) for k in range(1, len(letters) + 1) for c in itertools.combinations(letters, k)]
    mixes = ["T"] if which == "t" else mixes
    mixes = [m for m in mixes if ("A" in m) == ("T" in m)]
    for m in sorted(mixes, key=lambda m: ("T" not in m, m not in (letters, letters[1:], "TA"), m)):
        jobs["mix:" + m] = (of(m), short, None, False)
    res["refits"] = {}
    STATE = (fit, jobs, T_, C_, S_, G, H, acs, w1, U, {"own": listed, "rest": listed[G[listed] != "N"]})
    gc.collect()
    say("fits", len(jobs), M.nnz)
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
        prepare(Path(sys.argv[2]), float(sys.argv[3]))
    else:
        main(sys.argv[1], Path(sys.argv[2]))

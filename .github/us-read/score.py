"""Second reader: counts on public files and paired runs, own code. usage: score.py <part> <output folder>"""

import gc
import hashlib
import json
import os
import sys
import time
import traceback
import urllib.request
import zipfile
import zlib
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

HERE, START = Path(__file__).resolve().parent, time.time()
REPO, REV = "policyengine/populace-us", "5d986da457223e7546cdee72e6d53ebf2aba4167"
NAT, LOC = "releases/microcosm-us-2024-national/", "releases/microcosm-us-2024-local/"
FILES = {
    "jul1": (NAT + "populace-us-2024-sparse-l0-refit-57k-71a0887-national-only-20260701/populace_us_2024.h5", "c2065b642ab0"),
    "jul28": (NAT + "populace-us-2024-buildp-sparse-rmloss100-cae8640-20260728T011454Z/populace_us_2024.h5", "48b9d479fb4f"),
    "S": (NAT + "populace-us-2024-spm-20260915/populace_us_2024.h5", "6496cc4393d4"),
    "nov15": (NAT + "populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9/microcosm_us_2024.h5", "2d9c8586c45c"),
    "nov27": (NAT + "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z/microcosm_us_2024.h5", "67a2ed1c0f55"),
    "N": (NAT + "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "23f749c812fc"),
    "F": (NAT + "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", "e3d0758ca178"),
    "L819": (LOC + "populace-us-2024-buildp-acs-local-592ae5d6-20260819T020303Z/populace_us_2024_acs_local.h5", "ae1a46854de7"),
    "L923": (LOC + "populace-us-2024-buildo-acs-local-767312d60-20260923T074941Z/populace_us_2024_acs_local.h5", "769756c31f3c"),
    "L1017": (LOC + "populace-us-2024-buildo-acs-local-766b7c7-20261017T030317Z/populace_us_2024_acs_local.h5", "3ce781c440a7"),
    "L1205": (LOC + "populace-us-2024-buildo-acs-local-5e8944bfa-20261205T213746Z/microcosm_us_2024_acs_local.h5", "c5c2f642e63c"),
    "L1219": (LOC + "populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z/microcosm_us_2024_acs_local.h5", "27d7f9ce6ce1"),
}
SURVEYS = {
    2023: ("2024/march/asecpub24csv.zip", "cdb39cdac34bef99dd0940ab28e306f692404c2eea44d85dfd634214872a0a09", "24"),
    2024: ("2025/march/asecpub25csv.zip", "318845a2b5e0034eb2973898de1738f4df0025727de38499e7669cb9c0deef0b", "25"),
}
HEAT = {"heating_type", "heating_expense", "has_heating_expense", "has_cooling_expense", "has_heating_cooling_expense", "heating_cooling_expense"}
# Census, 2024 one-year tables B25060 and B25056: mean contract rent a year by state
LEVEL = {1: 10785, 2: 16196, 4: 18344, 5: 10129, 6: 24301, 8: 20867, 9: 17332, 10: 15982, 11: 23995, 12: 20480, 13: 15902, 15: 23052, 16: 15442, 17: 15600, 18: 11763, 19: 11220, 20: 11741, 21: 10726, 22: 11139, 23: 14025, 24: 19097, 25: 20789, 26: 12803, 27: 15103, 28: 9843, 29: 11481, 30: 13848, 31: 12240, 32: 18533, 33: 17309, 34: 20812, 35: 12589, 36: 20851, 37: 14437, 38: 11429, 39: 11781, 40: 10893, 41: 17683, 42: 14081, 44: 15169, 45: 13979, 46: 11361, 47: 14074, 48: 16293, 49: 17771, 50: 15518, 51: 18619, 53: 20984, 54: 8618, 55: 13014, 56: 11907}
HIGH, LOW = [6, 11, 15, 25, 34, 36], [1, 5, 21, 28, 40, 54]


def note(*w):
    print(f"[{time.time() - START:6.0f}s]", *w, flush=True)


def fetch(name):
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(REPO, FILES[name][0], repo_type="dataset", revision=REV, local_dir=str(Path.cwd() / "files"))
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    assert h.hexdigest().startswith(FILES[name][1]), h.hexdigest()
    return p, h.hexdigest()


def word(x):
    return x.decode().strip() if isinstance(x, bytes) else str(x).strip()


class Book:
    """One stored file, read by columns; knows both of pandas's layouts."""

    def __init__(self, path):
        self.s = pd.HDFStore(path, "r")
        self.h = self.s._handle

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.s.close()

    def __iter__(self):
        return iter(k.strip("/") for k in self.s.keys())


def layout(h, key):
    """Column name -> (block, position)."""
    st, at = h.s.get_storer(key), {}
    if st.is_table:
        for b in st.table.colnames:
            if b != "index":
                kind = st.table.attrs[f"{b}_kind"] if f"{b}_kind" in st.table.attrs else [b]
                for j, c in enumerate(kind if isinstance(kind, (list, tuple, np.ndarray)) else [b]):
                    at[word(c)] = (b, j)
        return at
    g, i = h.h.get_node("/" + key), 0
    while f"block{i}_items" in g:
        for j, c in enumerate(g[f"block{i}_items"][:]):
            at[word(c)] = (f"block{i}_values", j)
        i += 1
    return at


def columns(h, key, want, rows=None):
    """Some columns of one table; numbers in slices, text blocks once."""
    import tables

    st, at, out = h.s.get_storer(key), layout(h, key), {}
    g = h.h.get_node("/" + key)
    n = st.table.nrows if st.is_table else g["axis1"].nrows
    for b in sorted({at[c][0] for c in want if c in at}):
        pick = [(at[c][1], c) for c in want if c in at and at[c][0] == b]
        js = sorted(j for j, _ in pick)
        if st.is_table:
            part = lambda k: st.table.read(k, min(n, k + 100000), field=b)
        else:
            d = g[b]
            if isinstance(d, tables.VLArray):
                a = np.asarray(d[0], dtype=object)
                a = a.reshape(n, -1) if a.ndim == 1 else a
                a = a.T if a.shape[0] != n else a
                for j, c in pick:
                    out[c] = a[:, j].copy() if rows is None else a[rows, j]
                del a
                gc.collect()
                continue
            assert d.shape[0] == n, (key, b, d.shape, n)
            part = lambda k: d[k : k + 100000]
        got = []
        for k in range(0, n, 100000):
            x = np.asarray(part(k))
            got.append((x.reshape(len(x), -1))[:, js].copy())
        got = np.concatenate(got)
        for j, c in pick:
            v = got[:, js.index(j)]
            out[c] = v.copy() if rows is None else v[rows]
        del got
        gc.collect()
    return pd.DataFrame({c: out[c] for c in want if c in out})


def half(s):
    return s.map(word)


# ------------------------------------------------------------------ counts
def count(name):
    p, sha = fetch(name)
    r = {"file": FILES[name][0], "sha": sha}
    with Book(p) as h:
        heads = {k: set(layout(h, k)) for k in ("person", "household", "spm_unit", "tax_unit")}
        r["heating inputs"] = sorted(c for k in heads for c in heads[k] & HEAT)
        r["bedrooms"] = "bedrooms" in heads["household"]
        r["PERIDNUM"] = "PERIDNUM" in heads["person"]
        home = columns(h, "household", ["household_id", "household_weight", "tenure_type", "state_fips", "household_support_channel", "bedrooms"])
        person = columns(h, "person", ["person_household_id", "person_spm_unit_id", "pre_subsidy_rent", "SPM_CAPHOUSESUB", "age"])
        unit = columns(h, "spm_unit", ["spm_unit_id", "spm_unit_tenure_type", "receives_housing_assistance"])
    os.unlink(p)
    note(name, "read", len(home), len(person))
    home["tenure"], home["half"] = half(home["tenure_type"]), half(home["household_support_channel"]) if "household_support_channel" in home else "?"
    w = home["household_weight"].astype(float).to_numpy()
    at = pd.Index(home["household_id"]).get_indexer(person["person_household_id"])
    assert (at >= 0).all()
    rent = np.bincount(at, weights=np.nan_to_num(person["pre_subsidy_rent"].astype(float)), minlength=len(home))
    size = np.bincount(at, minlength=len(home))
    r["homes"], r["people"] = float(w.sum()), float((w * size).sum())
    rows = []
    for (a, b), g in home.groupby(["half", "tenure"]):
        i = g.index.to_numpy()
        has = rent[i] > 0
        row = {"half": a, "tenure": b, "rows": len(i), "m": w[i].sum() / 1e6, "people m": (w * size)[i].sum() / 1e6, "with rent": float((w[i] * has).sum() / w[i].sum()), "bn": float((w * rent)[i].sum() / 1e9), "mean": float((w * rent)[i].sum() / max((w[i] * has).sum(), 1))}
        st = home["state_fips"].astype(float).to_numpy()[i]
        for k, s in (("dear states", HIGH), ("cheap states", LOW)):
            m = np.isin(st, s) & has
            row[k] = float((w * rent)[i][m].sum() / max(w[i][m].sum(), 1))
        x, y = np.log(np.maximum(rent[i], 1)), size[i]
        row["rows with rent"] = int(has.sum())
        rows.append(row)
    r["table"] = rows
    # mean by state among homes with an amount, each half
    st = home["state_fips"].astype(int).to_numpy()
    r["by state"] = {}
    for x in home["half"].unique():
        m = (home["half"] == x).to_numpy() & (home["tenure"] == "RENTED").to_numpy() & (rent > 0)
        r["by state"][x] = {int(k): [int((m & (st == k)).sum()), float(w[m & (st == k)].sum()), float((w * rent)[m & (st == k)].sum())] for k in np.unique(st)}
    # by size of home
    r["by size"] = {x: {int(k): [float(w[q].sum()), float((w * rent)[q].sum())] for k in range(1, 7) for q in [(home["half"] == x).to_numpy() & (home["tenure"] == "RENTED").to_numpy() & (rent > 0) & (np.minimum(size, 6) == k)]} for x in home["half"].unique()}
    first = ~person["person_spm_unit_id"].duplicated()
    u = pd.DataFrame({"id": person["person_spm_unit_id"][first].to_numpy(), "home": at[first.to_numpy()]})
    u["own"] = np.nan_to_num(person["SPM_CAPHOUSESUB"].astype(float).to_numpy()[first.to_numpy()]) if "SPM_CAPHOUSESUB" in person else 0.0
    q = unit.set_index("spm_unit_id").reindex(u["id"])
    u["flag"] = q["receives_housing_assistance"].astype(float).to_numpy() > 0
    u["renter"] = half(q["spm_unit_tenure_type"]).to_numpy() == "RENTER"
    u["rent"] = np.bincount(pd.Index(u["id"]).get_indexer(person["person_spm_unit_id"]), weights=np.nan_to_num(person["pre_subsidy_rent"].astype(float)), minlength=len(u))
    u["w"], u["half"] = w[u["home"]], home["half"].to_numpy()[u["home"]]
    out = []
    for a, g in u.groupby("half"):
        s = lambda m: float((g["w"] * m).sum() / 1e6)
        out.append({"half": a, "units m": s(1), "renter units m": s(g["renter"]), "renter units without": s(g["renter"] & (g["rent"] <= 0)), "flagged": s(g["flag"]), "flagged without": s(g["flag"] & (g["rent"] <= 0)), "flagged bn": float((g["w"] * g["flag"] * g["rent"]).sum() / 1e9), "own flagged": s(g["own"] > 0), "own bn": float((g["w"] * g["own"]).sum() / 1e9)})
    r["units"] = out
    if r["bedrooms"]:
        flag = np.bincount(u["home"], weights=u["flag"], minlength=len(home)) > 0
        beds = home["bedrooms"].astype(float).to_numpy()
        z = []
        for a in home["half"].unique():
            for k in range(1, 7):
                for f in (True, False):
                    m = (home["half"] == a).to_numpy() & (np.minimum(size, 6) == k) & (flag == f) & (home["tenure"] == "RENTED").to_numpy() & np.isfinite(beds)
                    if m.sum() >= 30:
                        z.append([a, k, f, int(m.sum()), round(float((w * beds)[m].sum() / w[m].sum()), 3), round(float((w * (beds == 0))[m].sum() / w[m].sum()), 3)])
        r["beds"] = z
    return r


def survey(year):
    """The survey's own weights: homes by tenure, units with the survey's housing amount."""
    place, want, yy = SURVEYS[year]
    z = Path.cwd() / f"s{year}.zip"
    q = urllib.request.Request("https://www2.census.gov/programs-surveys/cps/datasets/" + place, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(q, timeout=600) as f:
        z.write_bytes(f.read())
    assert hashlib.sha256(z.read_bytes()).hexdigest() == want
    with zipfile.ZipFile(z) as a:
        name = lambda s: next(n for n in a.namelist() if n.lower().endswith(f"{s}pub{yy}.csv"))
        cols = lambda s, c: pd.read_csv(a.open(name(s)), usecols=lambda x: x.upper() in c).rename(columns=str.upper)
        h = cols("hh", {"H_SEQ", "H_TENURE", "HSUP_WGT", "H_HHTYPE", "HPUBLIC", "HLORENT", "H_NUMPER"})
        p = cols("pp", {"PH_SEQ", "SPM_ID", "SPM_CAPHOUSESUB", "SPM_WEIGHT", "SPM_TENMORTSTATUS", "SPM_HEAD", "MARSUPWT"})
    z.unlink()
    h = h[(h["H_HHTYPE"] == 1)]
    w = h["HSUP_WGT"] / 100
    r = {"homes m": float(w.sum() / 1e6), "by tenure m": {str(k): float(v / 1e6) for k, v in w.groupby(h["H_TENURE"]).sum().items()}}
    for c in ("HPUBLIC", "HLORENT"):
        if c in h:
            r[c] = {str(k): float(v / 1e6) for k, v in w.groupby(h[c]).sum().items()}
    s = p.drop_duplicates("SPM_ID")
    v = s["SPM_WEIGHT"] / 100
    v = v * (1 if v.sum() > 5e7 else 100)
    r["units m"], r["aided units m"], r["aided bn"] = float(v.sum() / 1e6), float(v[s["SPM_CAPHOUSESUB"] > 0].sum() / 1e6), float((v * s["SPM_CAPHOUSESUB"]).sum() / 1e9)
    return r


# ------------------------------------------------------------------ rents from the same home elsewhere
KEYS = ["PERIDNUM", "source_year"]
INCOME = ["employment_income_before_lsr", "self_employment_income_before_lsr", "social_security_retirement", "social_security_disability", "social_security_survivors", "social_security_dependents", "taxable_private_pension_income"]


def heads(person, home):
    """One row a home: key of its head, head's age and sex, cash, size, state, tenure, stored amount."""
    p = person
    at = pd.Index(home["household_id"]).get_indexer(p["person_household_id"])
    cash = np.bincount(at, weights=sum(np.nan_to_num(p[c].astype(float)) for c in INCOME if c in p), minlength=len(home))
    size = np.bincount(at, minlength=len(home))
    amount = np.bincount(at, weights=np.nan_to_num(p["pre_subsidy_rent"].astype(float)), minlength=len(home))
    m = p["is_household_head"].map(lambda x: bool(x) if x == x and x is not None else False).to_numpy(bool)
    t = pd.DataFrame({"key": [f"{word(a).strip()}|{int(float(b))}" for a, b in zip(p["PERIDNUM"][m], p["source_year"][m])], "age": p["age"][m].astype(float).to_numpy(), "sex": p["is_female"][m].astype(float).to_numpy()}, index=at[m])
    assert t.index.is_unique and len(t) == len(home)
    t = t.reindex(np.arange(len(home)))
    t["cash"], t["size"], t["amount"] = cash, size, amount
    t["state"], t["tenure"], t["w"] = home["state_fips"].astype(int).to_numpy(), half(home["tenure_type"]).to_numpy(), home["household_weight"].astype(float).to_numpy()
    t["survey"] = (half(home["household_support_channel"]) == "asec").to_numpy()
    return t


def same_home(person, home):
    """For every renter home: the amount that the repaired code gave the same survey home in the December file."""
    p, sha = fetch("F")
    with Book(p) as h:
        o_home = columns(h, "household", ["household_id", "household_weight", "tenure_type", "state_fips", "household_support_channel"])
        o_person = columns(h, "person", ["person_household_id", "PERIDNUM", "source_year", "is_household_head", "age", "is_female", "pre_subsidy_rent", *INCOME])
    os.unlink(p)
    o = heads(o_person, o_home)
    del o_person
    gc.collect()
    o = o[o["survey"]]
    t = heads(person, home)
    one = o.drop_duplicates("key").set_index("key")
    hit = one.reindex(t["key"])
    ok = hit["amount"].notna().to_numpy()
    renter = (t["tenure"] == "RENTED").to_numpy()
    agree = {c: float((np.abs(hit[c].to_numpy(float)[ok] - t[c].to_numpy(float)[ok]) < 1e-6).mean()) for c in ("age", "sex", "size", "state")}
    agree["tenure"] = float((hit["tenure"].to_numpy()[ok] == t["tenure"].to_numpy()[ok]).mean())
    new = np.zeros(len(t))
    use = ok & renter & (hit["tenure"].to_numpy() == "RENTED")
    new[use] = hit["amount"].to_numpy(float)[use]
    # the rest: ten nearest by cash among renters of the same state and size, one at random by a hash of the key
    pool = o[(o["tenure"] == "RENTED") & (o["amount"] > 0)]
    lists = {k: g.sort_values("cash") for k, g in pool.groupby([pool["state"], pool["size"].clip(upper=4)])}
    for i in np.flatnonzero(renter & ~use):
        g = lists.get((t["state"].iat[i], min(t["size"].iat[i], 4)))
        if g is None or len(g) < 10:
            g = pool[pool["size"].clip(upper=4) == min(t["size"].iat[i], 4)].sort_values("cash")
        j = np.searchsorted(g["cash"].to_numpy(), t["cash"].iat[i])
        lo = int(np.clip(j - 5, 0, len(g) - 10))
        new[i] = g["amount"].to_numpy()[lo + zlib.crc32(t["key"].iat[i].encode()) % 10]
    other, more = np.zeros(len(t)), np.zeros((8, len(t)))
    for i in np.flatnonzero(renter):
        g = lists.get((t["state"].iat[i], min(t["size"].iat[i], 4)))
        if g is None or len(g) < 10:
            g = pool[pool["size"].clip(upper=4) == min(t["size"].iat[i], 4)].sort_values("cash")
        j = np.searchsorted(g["cash"].to_numpy(), t["cash"].iat[i])
        lo = int(np.clip(j - 10, 0, len(g) - 20)) if len(g) >= 20 else 0
        near = g["amount"].to_numpy()[lo : lo + 20]
        other[i] = near[zlib.crc32(("b" + t["key"].iat[i]).encode()) % len(near)]
        for q in range(8):
            more[q, i] = near[int(hashlib.sha256(f"{q}/{t['key'].iat[i]}".encode()).hexdigest()[:8], 16) % len(near)]
    w = t["w"].to_numpy()
    old = t["amount"].to_numpy()
    b = lambda m: [int(m.sum()), round(float(w[m].sum() / 1e6), 3)]
    both = use & (old > 0)
    log = {"sha": sha, "homes": b(np.ones(len(t), bool)), "found": b(ok), "agree": agree, "renters": b(renter), "renters found": b(use), "old with": b(renter & (old > 0)), "old bn renters": float((w * old)[renter].sum() / 1e9), "old bn others": float((w * old)[~renter].sum() / 1e9), "new bn": float((w * new).sum() / 1e9), "new mean": float((w * new).sum() / w[renter].sum()), "new positive": float((w * (new > 0))[renter].sum() / w[renter].sum()), "old and new, rank correlation": float(pd.Series(old[both]).rank().corr(pd.Series(new[both]).rank())), "old against cash": float(pd.Series(old[renter & (old > 0)]).rank().corr(pd.Series(t["cash"].to_numpy()[renter & (old > 0)]).rank())), "new against cash": float(pd.Series(new[renter]).rank().corr(pd.Series(t["cash"].to_numpy()[renter]).rank()))}
    log["second draw mean"] = float((w * other).sum() / w[renter].sum())
    log["means of the eight"] = [float((w * m).sum() / w[renter].sum()) for m in more]
    return new, other, more, log


# ------------------------------------------------------------------ paired runs
SUMS = """housing_assistance spm_unit_capped_housing_subsidy snap ssi tanf wic liheap income_tax state_income_tax household_refundable_state_tax_credits household_state_benefits household_net_income
hi_tax_credit_for_low_income_household_renters ca_renter_credit in_renters_deduction ma_senior_circuit_breaker me_property_tax_fairness_credit mi_homestead_property_tax_credit nj_anchor nj_staynj nj_property_tax_deduction
ny_real_property_tax_credit pa_property_tax_or_rent_rebate ri_property_tax_credit vt_renter_credit wi_homestead_credit az_property_tax_credit mo_property_tax_credit dc_ptc mn_renters_credit""".split()


def frame(name, plan):
    """The tables of one file; a state file without its ACS rows."""
    p, sha = fetch(name)
    if name.startswith("L"):
        with Book(p) as h:
            c = columns(h, "household", ["household_id", "household_support_channel", "household_weight"])
            keep = np.isin(half(c["household_support_channel"]), ["asec", "puf_tax_detail"])
            rest = {"homes m": float(c["household_weight"][~keep].sum() / 1e6)}
            pid = columns(h, "person", ["person_household_id"])["person_household_id"]
            all_w = c.set_index("household_id")["household_weight"].reindex(pid).to_numpy(float)
            ages = columns(h, "person", ["age"])["age"].astype(float).to_numpy()
            rest["people"] = [float(all_w.sum()), float(all_w[ages < 18].sum()), float(all_w[ages >= 65].sum())]
            rows = np.flatnonzero(pid.isin(set(c["household_id"][keep])).to_numpy())
            T = {"household": columns(h, "household", list(layout(h, "household")), np.flatnonzero(keep)), "person": columns(h, "person", list(layout(h, "person")), rows)}
            for g in [k for k in h if k in ("tax_unit", "spm_unit", "family", "marital_unit")]:
                ids = set(T["person"][f"person_{g}_id"])
                m = np.flatnonzero(columns(h, g, [f"{g}_id"])[f"{g}_id"].isin(ids).to_numpy())
                T[g] = columns(h, g, list(layout(h, g)), m)
        for t in T.values():
            for c_ in t:
                if t[c_].dtype == object:
                    s = t[c_].dropna()
                    if len(s) and all(isinstance(x, (bool, np.bool_)) for x in s.iloc[:50]) and len(s) == len(t):
                        t[c_] = t[c_].astype(bool)
    else:
        from policyengine_us.data.dataset_schema import USSingleYearDataset

        d = USSingleYearDataset(file_path=p)
        T, rest = {k: x.reset_index(drop=True) for k, x in zip(d.table_names, d.tables)}, None
    os.unlink(p)
    note(name, {k: len(v) for k, v in T.items()})
    return T, sha, rest


def paired(plan, folder):
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    try:
        from policyengine_us.data import economic_assumptions as ea

        if hasattr(ea, "_get_default_end_year"):
            ea._get_default_end_year = lambda *a, **k: 2026
    except ImportError:
        pass
    year = plan["y"]
    T, sha, rest = frame(plan["f"], plan)
    groups = [k for k in T if k not in ("person", "household")]
    if plan.get("one in"):
        ids = T["household"]["household_id"]
        src = T["household"]["household_source_id"]
        T["household"] = T["household"][[zlib.crc32(f"k{int(x)}".encode()) % plan["one in"] == 0 for x in src]].reset_index(drop=True)
        T["person"] = T["person"][T["person"]["person_household_id"].isin(set(T["household"]["household_id"]))].reset_index(drop=True)
        for g in groups:
            T[g] = T[g][T[g][f"{g}_id"].isin(set(T["person"][f"person_{g}_id"]))].reset_index(drop=True)
    person, home, unit = T["person"], T["household"], T["spm_unit"]
    head = person["is_household_head"].map(lambda x: bool(x) if x == x and x is not None else False).to_numpy(bool)
    at = pd.Index(home["household_id"]).get_indexer(person["person_household_id"])
    log = {}
    rent = {"": person["pre_subsidy_rent"].astype(float).to_numpy()}
    if any(r for r in plan["runs"]):
        new, other, more, log["own"] = same_home(person, home)
        for q in range(8):
            rent[f"d{q}"] = np.where(head, more[q][at], 0.0)
        rent["own"], rent["draw"] = np.where(head, new[at], 0.0), np.where(head, other[at], 0.0)
        note(log["own"])
    w_home = home["household_weight"].astype(float).to_numpy()
    renter_home = (half(home["tenure_type"]) == "RENTED").to_numpy()
    base = np.bincount(at, weights=rent[""], minlength=len(home))
    log["mean now"] = float((base * w_home)[renter_home].sum() / w_home[renter_home & (base > 0)].sum())
    log["factor"] = 63_743_807_800 * 12 / 43_914_059 / log["mean now"]
    st_home = home["state_fips"].astype(int).to_numpy()
    up = np.ones(len(home))
    for k in np.unique(st_home):
        q = renter_home & (base > 0) & (st_home == k)
        if q.any():
            up[st_home == k] = LEVEL[int(k)] / ((base * w_home)[q].sum() / w_home[q].sum())
    log["by state factor"] = {int(k): round(float(up[st_home == k][0]), 4) for k in np.unique(st_home)}
    size = np.bincount(at, minlength=len(home))
    who = person.drop_duplicates("person_spm_unit_id").set_index("person_spm_unit_id").reindex(unit["spm_unit_id"])
    copy = (half(who["person_support_channel"]) != "asec").to_numpy()
    flag = unit["receives_housing_assistance"].astype(float).to_numpy() > 0
    told = who["SPM_CAPHOUSESUB"].astype(float).fillna(0).to_numpy() > 0
    flags = {"": flag, "flag": np.where(copy, told, flag)}
    source = pd.factorize(home["household_source_id"].astype(str))[0]
    # the same flags thinned to HUD's number of homes in the 50 states and DC, whole source homes at random
    hi = pd.Index(home["household_id"]).get_indexer(who["person_household_id"])
    uw_all = w_home[hi]
    lot = np.array([zlib.crc32(f"h{int(x)}".encode()) for x in home["household_source_id"]], dtype=float)[hi]
    want = 4_479_550.0 / plan.get("one in", 1)
    order = np.argsort(lot, kind="stable")
    run_ = np.cumsum((uw_all * flags["flag"])[order])
    line = lot[order][min(np.searchsorted(run_, want), len(order) - 1)]
    flags["hud"] = flags["flag"] & (lot <= line)
    log["flags m"] = {k or "as it is": float((uw_all * v).sum() / 1e6) for k, v in flags.items()}
    note(log["flags m"])
    cut = np.array([zlib.crc32(f"c{x}".encode()) % plan["cuts"] for x in home["household_id"]])
    keep = {r: [] for r in plan["runs"]}
    sums = {r: {} for r in plan["runs"]}
    aid = {r: [] for r in plan["runs"]}
    lost = {}
    for b in range(plan["cuts"]):
        inside = np.flatnonzero(cut == b)
        ids = set(home["household_id"].iloc[inside])
        rows = np.flatnonzero(person["person_household_id"].isin(ids).to_numpy())
        P, H = person.iloc[rows].reset_index(drop=True), home.iloc[inside].reset_index(drop=True)
        G = {g: T[g][T[g][f"{g}_id"].isin(set(P[f"person_{g}_id"]))].reset_index(drop=True) for g in groups}
        at_u = pd.Index(unit["spm_unit_id"]).get_indexer(G["spm_unit"]["spm_unit_id"])
        place = pd.Index(H["household_id"]).get_indexer(P["person_household_id"])
        pw = H["household_weight"].astype(float).to_numpy()[place]
        for r in plan["runs"]:
            marks = r.split("+") if r else []
            p, h, g = P.copy(deep=False), H.copy(deep=False), {k: v.copy(deep=False) for k, v in G.items()}
            x = rent[next((m for m in marks if m in rent), "")][rows]
            p["pre_subsidy_rent"] = x * (log["factor"] if "level" in marks else up[at[rows]] if "state" in marks else 1.0)
            if "flag" in marks or "hud" in marks:
                for c in ("receives_housing_assistance", "takes_up_housing_assistance_if_eligible"):
                    g["spm_unit"][c] = flags["hud" if "hud" in marks else "flag"][at_u].astype(g["spm_unit"][c].dtype)
            if "beds" in marks:
                h["bedrooms"] = np.maximum(1, np.ceil(size[inside] / 2)).astype(int)
            s = Microsimulation(dataset=USSingleYearDataset(person=p, household=h, **g, time_period=2024))
            known = s.tax_benefit_system.variables
            if "takes_up_wic_if_eligible" not in p and "would_claim_wic" in p and "would_claim_wic" not in known:
                for mo in range(1, 13):
                    s.set_input("takes_up_wic_if_eligible", f"{year}-{mo:02d}", p["would_claim_wic"].to_numpy(bool))
            value = lambda v: np.asarray(s.calculate(v, year).values, float)
            uid = np.asarray(s.populations["spm_unit"].ids)
            link = pd.Index(uid).get_indexer(p["person_spm_unit_id"])
            have, need = value("spm_unit_net_income"), value("spm_unit_spm_threshold")
            keep[r].append(pd.DataFrame({"src": source[inside][place], "w": pw, "age": p["age"].astype(float).to_numpy(), "state": h["state_fips"].astype(int).to_numpy()[place], "poor": (have < need)[link].astype(float), "deep": (have < need / 2)[link].astype(float)}))
            uw = pd.Series(pw, index=p["person_spm_unit_id"]).groupby(level=0).first().reindex(uid).to_numpy(float)
            st = pd.Series(h["state_fips"].astype(int).to_numpy()[place], index=p["person_spm_unit_id"]).groupby(level=0).first().reindex(uid).to_numpy(int)
            for v in SUMS:
                if v not in known:
                    lost.setdefault(v, "no such name")
                    continue
                try:
                    e = known[v].entity.key
                    z = np.asarray(s.calculate(v, year, map_to="household").values, float) * h["household_weight"].astype(float).to_numpy()
                    q = np.bincount(h["state_fips"].astype(int), weights=z, minlength=60)
                    sums[r][v] = sums[r].get(v, 0) + q
                except Exception as x_:
                    lost.setdefault(v, f"{type(x_).__name__} {str(x_)[:80]}")
            allow = np.asarray(s.calculate("hud_utility_allowance", year, map_to="spm_unit").values, float) if "hud_utility_allowance" in known else np.zeros(len(uid))
            u = pd.DataFrame({"w": uw, "copy": copy[at_u][pd.Index(G["spm_unit"]["spm_unit_id"]).get_indexer(uid)], "flag": value("receives_housing_assistance") > 0, "rent": np.bincount(link, weights=value("pre_subsidy_rent"), minlength=len(uid)), "gross": value("hud_gross_rent"), "ttp": value("hud_ttp"), "top": value("hud_max_subsidy"), "aid": value("housing_assistance"), "capped": value("spm_unit_capped_housing_subsidy"), "allow": allow, "snap": value("snap")})
            m = u["w"].to_numpy()
            for c in (False, True):
                k = (u["copy"] == c).to_numpy()
                f = k & u["flag"].to_numpy()
                d = lambda z: float((m * np.asarray(z, float)).sum())
                aid[r].append({"copy": c, "flagged": d(f), "with rent": d(f & (u["rent"] > 0)), "rent": d(f * u["rent"]), "gross": d(f * u["gross"]), "allow": d(f * u["allow"]), "allow units": d(f & (u["allow"] > 0)), "ttp": d(f * u["ttp"]), "paid": d(k & (u["aid"] > 0)), "bn": d(k * u["aid"]), "capped": d(k * u["capped"]), "none: rent": d(f & (u["aid"] <= 0) & (u["rent"] <= 0)), "none: share": d(f & (u["aid"] <= 0) & (u["rent"] > 0) & (u["top"] > 0)), "none: standard": d(f & (u["aid"] <= 0) & (u["rent"] > 0) & (u["top"] <= 0)), "snap": d(k * u["snap"]), "snap units": d(k & (u["snap"] > 0))})
            del s, p, h, g, u
            gc.collect()
        note("cut", b)
    U = {r: pd.concat(x, ignore_index=True) for r, x in keep.items()}
    first = U[plan["runs"][0]]
    code, names = pd.factorize(first["src"])
    draws = np.random.default_rng(5).poisson(1.0, size=(300, len(names))).astype(float)
    groups_ = {"all": first["age"].to_numpy() >= 0, "kids": first["age"].to_numpy() < 18, "old": first["age"].to_numpy() >= 65}
    out = {"file": FILES[plan["f"]][0], "sha": sha, "year": year, "versions": {k: metadata.version(k) for k in ("policyengine-us", "policyengine-core", "spm-calculator")}, "commit": os.environ.get("GITHUB_SHA"), "run": os.environ.get("GITHUB_RUN_ID"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "plan": plan, "log": log, "rest of file": rest, "lost": lost, "rows": {}, "states": {}}
    for r in plan["runs"]:
        x = {}
        for f in ("poor", "deep"):
            for k, m in groups_.items():
                w = first["w"].to_numpy() * m
                low = np.bincount(code, weights=w, minlength=len(names))
                top = np.bincount(code, weights=w * U[r][f].to_numpy(), minlength=len(names))
                was = np.bincount(code, weights=w * first[f].to_numpy(), minlength=len(names))
                boot = 100 * (draws @ (top - was)) / (draws @ low)
                whole = low.sum() if rest is None else rest["people"][["all", "kids", "old"].index(k)]
                x[f"{f} {k}"] = [round(100 * top.sum() / low.sum(), 4), round(100 * (top - was).sum() / whole, 4), round(float(boot.std(ddof=1)) * low.sum() / whole, 4)]
        out["rows"][r or "as it is"] = {"rates": x, "sums": {k: round(float(v.sum()) / 1e9, 4) for k, v in sums[r].items()}, "aid": pd.DataFrame(aid[r]).groupby("copy").sum().to_dict("index")}
        U[r]["kid"] = U[r]["age"] < 18
        out.setdefault("state poverty", {})[r or "as it is"] = {k: [[round(float(v)) for v in np.bincount(first["state"], weights=first["w"].to_numpy() * m * z, minlength=60)] for z in (U[r]["poor"].to_numpy(), np.ones(len(first)))] for k, m in groups_.items() if k != "old"}
        out["states"][r or "as it is"] = {k: [round(float(z) / 1e6, 1) for z in v] for k, v in sums[r].items()}
    (folder / f"pair-{plan['f']}-{year}-{out['versions']['policyengine-us']}.json").write_text(json.dumps({**out, "rows": {k: {**v, "aid": {str(a): b for a, b in v["aid"].items()}} for k, v in out["rows"].items()}}, default=float))


if __name__ == "__main__":
    part, folder = sys.argv[1], Path(sys.argv[2])
    plan = json.loads((HERE / "plan.json").read_text())[part]
    bad = 0
    try:
        if "count" in plan:
            got = {}
            for f in plan["count"]:
                try:
                    got[f] = count(f)
                except Exception as x_:
                    traceback.print_exc()
                    note(f, "failed")
                    for q in Path("files").rglob("*.h5"):
                        q.unlink()
                    continue
                (folder / "count.json").write_text(json.dumps(got, default=float))
        if "survey" in plan:
            (folder / "survey.json").write_text(json.dumps({y: survey(y) for y in plan["survey"]}, default=float))
        if "f" in plan:
            paired(plan, folder)
        note("done")
    except Exception:
        traceback.print_exc()
        sys.exit(3)

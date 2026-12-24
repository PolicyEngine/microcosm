"""Tabulate tax units of a public US file by the tests of one credit. usage: score.py <part> <output folder>"""

import gc
import json
import multiprocessing as mp
import os
import resource
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import tables

HF = "https://huggingface.co/datasets/policyengine/populace-us/resolve/"
L = "main/releases/microcosm-us-2024-local/"
FILES = {
    "d": {
        "file": L + "populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z/microcosm_us_2024_acs_local.h5",
        "base": "main/releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5",
        "npz": "main/releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024_calibration.npz",
    },
    "o": {
        "file": L + "populace-us-2024-buildo-acs-local-766b7c7-20261017T030317Z/populace_us_2024_acs_local.h5",
        "base": "populace-us-2024-spm-receipts-20260923/populace_us_2024_receipt_qualified.h5",
        "npz": "populace-us-2024-spm-receipts-20260923/populace_us_2024_calibration.npz",
    },
}
# part: file, share of homes with children, share of the others, variants
PART = {
    "pta": ("d", 0.02, 0.003, ["0", "a", "b", "c", "e", "f"]),
    "ptb": ("o", 0.02, 0.003, ["0"]),
    "pa": ("d", 0.5, 0.08, ["0"]),
    "pb": ("o", 0.35, 0.05, ["0"]),
    "pc": ("d", 0.2, 0.03, ["0"]),
    "pd": ("o", 0.3, 0.04, ["0"]),
    "pe": ("d", 0.2, 0.03, ["0"]),
    "ph": ("d", 0.2, 0.01, ["0", "s", "u", "v", "w"]),
    "pg": ("d", 0.15, 0.01, ["0", "g", "h", "i"]),
    "pf": ("d", 0.2, 0.01, ["0", "a", "b", "c", "e", "f"]),
}
BATCH = 10000
T0 = time.time()
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
RAW = ["SERIALNO", "SPORDER", "PWGTP", "ADJINC", "WAGP", "SEMP", "INTP", "RETP", "WSAL_VAL", "SEMP_VAL", "FRSE_VAL", "INT_VAL", "DIV_VAL", "RNT_VAL", "CAP_VAL", "PNSN_VAL", "ANN_VAL", "DST_VAL1", "DST_VAL2", "UC_VAL", "EIT_CRED", "A_FNLWGT", "SPM_WEIGHT", "RELSHIPP", "SCHG"]
RAWH = ["WGTP", "TYPEHUGQ"]
DRAWN = ["taxable_interest_income", "tax_exempt_interest_income", "qualified_dividend_income", "non_qualified_dividend_income", "long_term_capital_gains_before_response", "short_term_capital_gains", "non_sch_d_capital_gains", "schedule_d_capital_gain_distributions", "rental_income", "farm_rent_income", "passive_partnership_s_corp_income"]
FIRM = ["partnership_income", "s_corp_income", "partnership_self_employment_net_earnings", "passive_partnership_s_corp_income", "estate_income", "farm_operations_income", "farm_income", "miscellaneous_income"]
LIM = {1: 49084, 2: 55768, 3: 59899}  # 2024, one filer
GROW = {2022: 1.0949, 2023: 1.0484, 2024: 1.0, 2025: 0.962}


def say(*a):
    print(f"[{time.time() - T0:6.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:4.1f}G kids {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2:4.1f}G]", *a, flush=True)


def big_disk():
    best = Path(os.environ.get("RUNNER_TEMP", ".")) / "big"
    try:
        subprocess.run(["sudo", "mkdir", "-p", "/mnt/big"], check=True)
        subprocess.run(["sudo", "chown", str(os.getuid()), "/mnt/big"], check=True)
        if shutil.disk_usage("/mnt/big").free > shutil.disk_usage(best.parent).free:
            best = Path("/mnt/big")
    except Exception as e:
        say("no second disk", repr(e)[:100])
    best.mkdir(parents=True, exist_ok=True)
    say("disk", best, shutil.disk_usage(best).free // 10**9, "GB free")
    return best


def fetch(url, name):
    for go in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(HF + url, headers={"User-Agent": "microcosm-study/1.0"})) as r, open(name, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 23)
            break
        except Exception as e:
            say("retry", repr(e)[:120])
            time.sleep(20)
    say("fetched", os.path.getsize(name))
    return str(name)


def tidy(df):
    for c in df.columns:
        if df[c].dtype == object:
            miss = df[c].isna()
            v = df[c][~miss]
            if set(v.unique()) <= {True, False}:
                whole = not miss.any() and pd.api.types.infer_dtype(v) in ("boolean", "empty")
                df[c] = df[c].where(~miss, np.nan).astype(bool if whole else float)
            else:
                df[c] = df[c].where(~miss, np.nan).map(lambda x: x.decode() if isinstance(x, bytes) else str(x), na_action="ignore")
    return df


class Reader:
    """A fixed-format frame, by row chunks; object blocks are read whole."""

    def __init__(self, store, key, want):
        st = store.get_storer(key)
        self.st = st
        self.index = st.read_index("axis1")
        self.items = st.read_index("axis0")
        self.nrows = len(self.index)
        self.want = [c for c in self.items if c in want]
        self.num, obj = [], []
        for i in range(st.nblocks):
            cols = self.items[self.items.get_indexer(st.read_index(f"block{i}_items"))]
            use = [j for j, c in enumerate(cols) if c in want]
            if not use:
                continue
            node = getattr(st.group, f"block{i}_values")
            if isinstance(node, tables.VLArray):
                a = st.read_array(f"block{i}_values")
                a = np.asarray(a, dtype=object)
                if a.ndim == 1:
                    a = a[:, None]
                if a.shape[0] != self.nrows:
                    a = a.T
                obj.append(pd.DataFrame({cols[j]: a[:, j] for j in use}))
                del a
            else:
                self.num.append((node, cols, use))
        self.obj = tidy(pd.concat(obj, axis=1)) if obj else None

    def rows(self, mask=None, step=200000):
        out = []
        for a in range(0, self.nrows, step):
            b = min(self.nrows, a + step)
            m = slice(None) if mask is None else np.flatnonzero(mask[a:b])
            parts = []
            for node, cols, use in self.num:
                x = node[a:b]
                if x.shape[0] != b - a:
                    x = x.T
                x = x[m][:, use]
                parts.append(pd.DataFrame(x, columns=[cols[j] for j in use]))
            if self.obj is not None:
                parts.append(self.obj.iloc[a:b].iloc[m].reset_index(drop=True))
            out.append(pd.concat(parts, axis=1))
        return pd.concat(out, ignore_index=True)[self.want]


def listing(store, key):
    return list(store.get_storer(key).read_index("axis0"))


def load(which, rk, ro):
    disk = big_disk()
    f = FILES[which]
    path = fetch(f["file"], disk / "f.h5")
    base = fetch(f["base"], disk / "b.h5")
    z = np.load(fetch(f["npz"], disk / "b.npz"), allow_pickle=True)
    say("npz", {k: z[k].shape for k in z.files})
    with pd.HDFStore(base, "r") as s:
        B = s["household"]
    keep = [c for c in ("household_id", "household_source_id", "state_fips", "household_weight", "household_support_clone_index") if c in B]
    B = B[keep].copy()
    B["final"] = z["household_weight"].astype(float)
    if "household_weight" not in B:
        B["household_weight"] = B["final"]
    B["own"] = z["initial_household_weight"].astype(float)
    say("base homes", len(B), "npz equals file", float(np.abs(B["final"] - B["household_weight"].astype(float)).max()), "total", B["household_weight"].sum(), B["own"].sum())
    os.unlink(base)
    rng = np.random.default_rng(11)
    d = {}
    with pd.HDFStore(path, "r") as s:
        say(s.keys())
        cols = {e: listing(s, e) for e in ("household", "person") + GROUPS}
        want = {e: {c for c in cols[e] if not c.startswith("puf_capital_gains_tail_") and (c[0].islower() or c in RAW + RAWH)} for e in cols}
        h = Reader(s, "household", want["household"]).rows()
        say("homes", h.shape)
        q = Reader(s, "person", {"person_household_id", "age", "is_full_time_college_student", "PWGTP", "SPORDER", "person_id"}).rows()
        say("people", q.shape)
        pos = pd.Index(h["household_id"]).get_indexer(q["person_household_id"])
        assert (pos >= 0).all()
        young = (q["age"] < 19) | ((q["age"] < 24) & (q["is_full_time_college_student"].fillna(0).astype(float) > 0))
        kid = np.zeros(len(h), bool)
        kid[pos[young.to_numpy()]] = True
        # starting weights
        acs = (h["household_spine"].astype(str) != "asec_puf").to_numpy()
        first = (q["SPORDER"].astype(float) == 1).to_numpy() & acs[pos]
        pw = np.full(len(h), np.nan)
        pw[pos[first]] = q["PWGTP"].astype(float).to_numpy()[first]
        lone = np.full(len(h), np.nan)
        np.fmax.at(lone, pos, np.where(acs[pos], q["PWGTP"].astype(float), np.nan))
        pw = np.where(np.isnan(pw), lone, pw)
        if "WGTP" in h:
            wg = h["WGTP"].astype(float).to_numpy()
            ok = acs & (wg > 0)
            say("house weight equals first person's: share", float(np.mean(wg[ok] == pw[ok])), "totals", wg[ok].sum(), pw[ok].sum())
            raw = np.where(wg > 0, wg, pw)
        else:
            raw = pw
        say("acs homes", int(acs.sum()), "without a weight", int(np.isnan(raw[acs]).sum()), "sum", float(np.nansum(raw[acs])))
        j = pd.Index(B["household_id"]).get_indexer(h["household_id"])
        hit = ~acs & (j >= 0)
        say("survey homes", int((~acs).sum()), "matched", int(hit.sum()), "same state", float(np.mean(B["state_fips"].to_numpy(float)[j[hit]] == h["state_fips"].to_numpy(float)[hit])), "same source", float(np.mean(B["household_source_id"].astype(str).to_numpy()[j[hit]] == h["household_source_id"].astype(str).to_numpy()[hit])))
        M = float(B["household_weight"].sum())
        start = np.where(acs, raw * 0.5 * M / np.nansum(raw[acs]), 0)
        own = np.where(acs, raw * M / np.nansum(raw[acs]), 0)
        start[hit] = B["household_weight"].to_numpy(float)[j[hit]]
        start[~acs] *= 0.5 * M / start[~acs].sum()
        own[hit] = B["own"].to_numpy(float)[j[hit]]
        own[~acs] *= M / own[~acs].sum()
        h["w_start"], h["w_own"], h["w_final"] = np.nan_to_num(start), np.nan_to_num(own), h["household_weight"].astype(float)
        say("mass", M, h["w_start"].sum(), h["w_final"].sum(), "final by spine", h.groupby("household_spine")["w_final"].sum().to_dict())
        say("mass by channel", {w: h.groupby(["household_spine", "household_support_channel"], observed=True)[w].sum().to_dict() for w in ("w_own", "w_start", "w_final")})
        # people under 18 at each weight
        yy = (q["age"] < 18).to_numpy()
        for w in ("w_own", "w_start", "w_final"):
            say("under 18", w, [float((h[w].to_numpy()[pos] * yy * (acs[pos] == v)).sum() / 1e6) for v in (True, False)], "people", [float((h[w].to_numpy()[pos] * (acs[pos] == v)).sum() / 1e6) for v in (True, False)])
        pr = np.where(kid, rk, ro)
        take = rng.random(len(h)) < pr
        for w in ("w_own", "w_start", "w_final"):
            h[w] = h[w] / pr
        d["household"] = h[take].reset_index(drop=True)
        mask = take[pos]
        del q, young, first
        gc.collect()
        r = Reader(s, "person", want["person"])
        d["person"] = r.rows(mask)
        del r
        gc.collect()
        for g in GROUPS:
            ids = np.unique(d["person"][f"person_{g}_id"].to_numpy())
            r = Reader(s, g, want[g])
            t = r.rows()
            d[g] = t[np.isin(t[f"{g}_id"].to_numpy(), ids)].reset_index(drop=True)
            del r, t
    os.unlink(path)
    say("taken", {k: v.shape for k, v in d.items()})
    return d


D = {}


def work(job):
    b, var = job
    try:
        return unit(b, var)
    except Exception:
        return traceback.format_exc()


def unit(ids, var):
    h = D["household"].iloc[ids].copy()
    p = D["person"][D["person"]["person_household_id"].isin(h["household_id"])].copy()
    t = {g: D[g][D[g][f"{g}_id"].isin(p[f"person_{g}_id"])].copy() for g in GROUPS}
    pos = pd.Index(h["household_id"]).get_indexer(p["person_household_id"])
    acs = (h["household_spine"].astype(str) != "asec_puf").to_numpy()[pos]
    raw = pd.DataFrame({c: pd.to_numeric(p[c], errors="coerce").fillna(0).to_numpy(float) if c in p else np.zeros(len(p)) for c in RAW if c not in ("SERIALNO",)})
    adj = np.where(raw["ADJINC"] > 100, raw["ADJINC"] / 1e6, np.where(raw["ADJINC"] > 0, raw["ADJINC"], 1.0))
    year = p["source_year"].fillna(2024).astype(int).to_numpy() if "source_year" in p else np.full(len(p), 2024)
    year = np.where(acs, 2024, year)
    chan = np.where(acs, 0, np.where(p["person_support_channel"].astype(str) == "asec", 1, 2))
    rw = np.where(acs, raw["WAGP"] * adj, raw["WSAL_VAL"])
    rs = np.where(acs, raw["SEMP"] * adj, raw["SEMP_VAL"] + raw["FRSE_VAL"])
    ri = np.where(acs, raw["INTP"] * adj, raw["INT_VAL"] + raw["DIV_VAL"] + raw["RNT_VAL"] + raw["CAP_VAL"])
    rr = np.where(acs, raw["RETP"] * adj, raw["PNSN_VAL"] + raw["ANN_VAL"] + raw["DST_VAL1"] + raw["DST_VAL2"])
    if var == "a":
        for c in DRAWN:
            if c in p:
                p[c] = np.where(ri == 0, 0.0, p[c].astype(float))
    elif var == "b":
        for c in FIRM:
            if c in p:
                p[c] = 0.0
    elif var == "c":
        g = np.array([GROW.get(int(y), 1.0) for y in year])
        p["employment_income_before_lsr"] = np.where(chan == 2, rw * g, p["employment_income_before_lsr"].astype(float))
    if var in ("g", "i"):
        role = p["tax_unit_role_input"].astype(str).str.upper().to_numpy()
        u = p["person_tax_unit_id"].to_numpy()
        heads = pd.Series(np.flatnonzero(role == "HEAD"), index=u[role == "HEAD"])
        heads = heads[~heads.index.duplicated()]
        to = heads.reindex(u).to_numpy()
        for c in DRAWN + FIRM + ["taxable_private_pension_income", "taxable_ira_distributions"]:
            if c in p:
                x = np.nan_to_num(p[c].astype(float).to_numpy()).copy()
                m = (role == "DEPENDENT") & (chan != 1) & (x != 0) & (ri == 0) & ~np.isnan(to)
                np.add.at(x, to[m].astype(int), x[m])
                x[m] = 0
                p[c] = x
    if var == "s":
        p["is_full_time_college_student"] = np.where(chan > 0, 0.0, p["is_full_time_college_student"].fillna(0).astype(float))
    if var in ("u", "v", "w"):
        role = p["tax_unit_role_input"].astype(str).str.upper().to_numpy().astype(object)
        u = p["person_tax_unit_id"].to_numpy().copy()
        rel = raw["RELSHIPP"].to_numpy()
        ag = p["age"].astype(float).to_numpy()
        hid = p["person_household_id"].to_numpy()
        size = pd.Series(1, index=u).groupby(level=0).size()
        ref = pd.Series(u[(rel == 20) & acs], index=hid[(rel == 20) & acs])
        ref = ref[~ref.index.duplicated()]
        moved = 0
        if var in ("u", "w"):
            m = acs & np.isin(rel, [25, 26, 27]) & (ag >= 19) & (ag < 24) & np.isin(raw["SCHG"], [15, 16]) & (role == "HEAD") & (size.reindex(u).to_numpy() == 1)
            to = ref.reindex(hid).to_numpy()
            m &= ~pd.isna(to)
            u[m] = to[m].astype(u.dtype)
            role[m] = "DEPENDENT"
            st_ = p["is_full_time_college_student"].fillna(0).astype(float).to_numpy().copy()
            st_[m] = 1.0
            p["is_full_time_college_student"] = st_
            moved += int(m.sum())
        if var in ("v", "w"):
            g_ = acs & (rel == 30) & (ag < 19) & (role == "DEPENDENT")
            a_ = acs & np.isin(rel, [25, 26, 27]) & (ag >= 16) & (role == "HEAD")
            c_ = pd.DataFrame({"h": hid[a_], "u": u[a_], "age": ag[a_]})
            one = c_.groupby("h").filter(lambda x: len(x) == 1).set_index("h") if len(c_) else c_.set_index("h")
            to, ta = one["u"].reindex(hid).to_numpy(), one["age"].reindex(hid).to_numpy()
            m = g_ & ~pd.isna(to) & (np.nan_to_num(ta) - ag >= 15)
            u[m] = to[m].astype(u.dtype)
            moved += int(m.sum())
        p["person_tax_unit_id"], p["tax_unit_role_input"] = u, role
        t["tax_unit"] = t["tax_unit"][t["tax_unit"]["tax_unit_id"].isin(u)].copy()
        print("moved", var, moved, flush=True)
    if var in ("h", "i"):
        for c in ("employment_income_before_lsr", "self_employment_income_before_lsr", "sstb_self_employment_income_before_lsr"):
            p[c] = np.where(chan == 2, p[c].astype(float) * 1.153, p[c].astype(float))
    if var == "e":
        t["tax_unit"]["takes_up_eitc"] = True
    elif var == "f":
        p["ssn_card_type"] = "CITIZEN"
    for c in ("parent_1_id", "parent_2_id"):
        if c in p:
            p[c] = p[c].fillna(0).astype("int64")
    hh = h.drop(columns=[c for c in RAWH + ["w_own", "w_start", "w_final"] if c in h])
    pp = p.drop(columns=[c for c in RAW if c in p])
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    sim = Microsimulation(dataset=USSingleYearDataset(person=pp, household=hh, **t, time_period=2024))
    have = sim.tax_benefit_system.variables

    def get(v):
        x = sim.calculate(v, 2024)
        return np.asarray(x.values if hasattr(x, "values") else x)

    tid = get("tax_unit_id").astype(np.int64)
    pt = pd.Index(tid).get_indexer(p["person_tax_unit_id"].to_numpy().astype(np.int64))
    assert (pt >= 0).all()
    n = len(tid)
    add = lambda x: np.bincount(pt, np.asarray(x, float), n)
    home = np.zeros(n, int)
    home[pt] = pos
    ch = np.zeros(n, int)
    ch[pt] = chan
    yr = np.zeros(n, int)
    yr[pt] = year
    dep = get("is_tax_unit_dependent").astype(bool)
    filer = ~dep
    if "is_eitc_qualifying_child" in have:
        qc = get("is_eitc_qualifying_child").astype(bool)
    else:
        qc = get("is_qualifying_child_dependent").astype(bool) | (dep & get("is_permanently_and_totally_disabled").astype(bool))
    age = get("age").astype(float)
    k0 = add(qc).astype(int)
    k1 = get("eitc_child_count").astype(int)
    st = get("filing_status")
    st = st if st.dtype.kind in "OSU" else np.asarray(sim.calculate("filing_status", 2024).values).astype(str)
    st = pd.Series(st.astype(str)).replace({"SURVIVING_SPOUSE": "HEAD_OF_HOUSEHOLD"}).to_numpy()
    earn, agi, inv, lim = (get(v).astype(float) for v in ("eitc_earned_income", "adjusted_gross_income", "eitc_relevant_investment_income", "eitc_agi_limit"))
    ssn = get("filer_meets_eitc_identification_requirements").astype(bool)
    demo = get("eitc_demographic_eligible").astype(bool)
    elig = get("eitc_eligible").astype(bool)
    invok = get("eitc_investment_income_eligible").astype(bool)
    mar = get("eitc_marital_eligible").astype(bool) if "eitc_marital_eligible" in have else (st != "SEPARATE")
    files = get("tax_unit_is_required_to_file").astype(bool) | get("would_file_taxes_voluntarily").astype(bool) | get("would_file_if_eligible_for_refundable_credit").astype(bool)
    isf = get("tax_unit_is_filer").astype(bool)
    take = get("takes_up_eitc").astype(bool)
    eitc = get("eitc").astype(float)
    W = {w: h[w].to_numpy(float)[home] for w in ("w_own", "w_start", "w_final")}
    # the survey's own answers for the head and spouse
    g = np.array([GROW.get(int(y), 1.0) for y in year])
    re, rinv, rret = add((rw + rs) * filer), add(ri * filer), add(rr * filer)
    reg = add((rw + rs) * g * filer)
    rawok = (re > 0) & (re < lim) & (re + np.maximum(rinv, 0) + rret < lim) & (rinv <= 11600)
    rawokg = (reg > 0) & (reg < lim) & (reg + np.maximum(rinv, 0) + rret < lim) & (rinv <= 11600)
    kk = lambda x: np.minimum(x, 3)
    base = pd.DataFrame({"ch": ch, "yr": yr, "k0": kk(k0), "k1": kk(k1), "st": st, "has": earn > 0, "elim": earn < lim, "alim": agi < lim, "inv": invok, "ssn": ssn, "mar": mar, "demo": demo, "elig": elig, "files": files, "isf": isf, "take": take, "got": eitc > 0, "raw": rawok, "rawg": rawokg, "census": add(raw["EIT_CRED"]) > 0, "n": 1, **W, "w2": W["w_own"] ** 2, "amt_start": eitc * W["w_start"], "amt_own": eitc * W["w_own"], "amt_final": eitc * W["w_final"]})
    keys = ["ch", "yr", "k0", "k1", "st", "has", "elim", "alim", "inv", "ssn", "mar", "demo", "elig", "files", "isf", "take", "got", "raw", "rawg", "census"]
    out = {"cube": base.groupby(keys, observed=True).sum().reset_index()}
    if var != "0":
        return var, out
    # what stands behind a failed test, units with a counted child
    cur = k1 >= 1
    not_dep = filer.astype(float)

    def part(names, floor=True):
        x = np.zeros(len(p))
        for v in names:
            if v in have:
                y = get(v).astype(float)
                x += np.maximum(y, 0) if floor else y
        return add(x * not_dep)

    comp = {
        "wages": part(["irs_employment_income"]),
        "self-employment": part(["self_employment_income", "sstb_self_employment_income", "farm_operations_income"]),
        "partnership and S corp": part(["partnership_s_corp_income"]),
        "rent and estate": part(["rental_income", "farm_rent_income", "estate_income"]),
        "gains": part(["capital_gains", "non_sch_d_capital_gains"]),
        "interest": part(["taxable_interest_income"]),
        "dividends": part(["dividend_income"]),
        "pensions": part(["taxable_pension_income", "taxable_retirement_distributions"]),
        "social security": part(["taxable_social_security"]),
        "unemployment": part(["taxable_unemployment_compensation"]),
        "miscellaneous": part(["miscellaneous_income"]),
        "disability": part(["taxable_disability_benefits"]),
    }
    gross = add(get("irs_gross_income").astype(float))
    comp["other"] = gross - sum(comp.values())
    comp["less deductions"] = agi - gross
    f = cur & (earn > 0) & (earn < lim) & (agi >= lim)
    rows = []
    big = np.argmax(np.stack([comp[c] for c in comp if c not in ("wages", "self-employment", "less deductions")]), axis=0)
    nm = [c for c in comp if c not in ("wages", "self-employment", "less deductions")]
    for c0 in range(3):
        for k in (1, 2, 3):
            q = f & (ch == c0) & (kk(k1) == k)
            rec = {"ch": c0, "k": k, "what": "all", "n": int(q.sum()), "raw_ok": float(W["w_own"][q & rawok].sum()), **{w: float(W[w][q].sum()) for w in W}}
            rows.append(rec)
            for i, c in enumerate(nm):
                a = q & (agi - comp[c] < lim)
                b = q & (big == i)
                rows.append({"ch": c0, "k": k, "what": "without " + c, "n": int(a.sum()), "raw_ok": float(W["w_own"][a & rawok].sum()), **{w: float(W[w][a].sum()) for w in W}})
                rows.append({"ch": c0, "k": k, "what": "largest " + c, "n": int(b.sum()), "raw_ok": float(W["w_own"][b & rawok].sum()), **{w: float(W[w][b].sum()) for w in W}})
    out["agi"] = pd.DataFrame(rows)
    # earned income: from which source does a unit lose or gain it
    mw = part(["employment_income"], False)
    ms = part(["self_employment_income", "sstb_self_employment_income"], False)
    mf = part(["farm_operations_income"], False)
    mp_ = part(["partnership_self_employment_net_earnings"], False)
    pre = part(["pre_tax_contributions"], False)
    dw = add((get("employment_income").astype(float) + get("self_employment_income").astype(float)) * dep)
    drw = add((rw + rs) * dep)
    out["earned"] = pd.DataFrame({"ch": ch, "k1": kk(k1), "st": st, "model": np.select([earn <= 0, earn < lim], ["none", "under"], "over"), "raw": np.select([re <= 0, re < lim], ["none", "under"], "over"), "rawg": np.select([reg <= 0, reg < lim], ["none", "under"], "over"), "wages": mw > 0, "losses": np.select([mp_ < 0, ms + mf < 0], ["partner", "own firm"], "no"), "partner_up": mp_ > 0, "dep_model": dw > 0, "dep_raw": drw > 0, "n": 1, **W}).groupby(["ch", "k1", "st", "model", "raw", "rawg", "wages", "losses", "partner_up", "dep_model", "dep_raw"], observed=True).sum().reset_index()
    # investment test
    it = {"interest": part(["taxable_interest_income", "tax_exempt_interest_income"]), "dividends": part(["dividend_income"]), "gains": np.maximum(part(["long_term_capital_gains", "short_term_capital_gains"], False), 0) + part(["non_sch_d_capital_gains"]), "rent, passive": np.maximum(part(["rental_income", "farm_rent_income", "passive_partnership_s_corp_income"], False), 0)}
    S = np.stack(list(it.values()))
    out["invest"] = pd.DataFrame({"ch": ch, "k1": kk(k1), "otherwise": (earn > 0) & (earn < lim) & (agi < lim), "earnlow": (earn > 0) & (earn < lim), "fails": ~invok, "largest": np.array(list(it))[S.argmax(0)], "rawinv": np.select([rinv <= 0, rinv <= 11600], ["none", "under"], "over"), "n": 1, **W}).groupby(["ch", "k1", "otherwise", "earnlow", "fails", "largest", "rawinv"], observed=True).sum().reset_index()
    # incomes under and over: means by channel, own answers beside the model's, low earners with a child
    low = cur & (re > 0) & (re < lim)
    rows = []
    for c0 in range(3):
        for a, (m, o) in {"wages": (mw, add(rw * filer)), "self-employment": (ms + mf, add(rs * filer)), "investment": (inv, rinv), "agi": (agi, re + rinv + rret), "earned": (earn, re)}.items():
            q = low & (ch == c0)
            w = W["w_own"][q]
            rows.append({"ch": c0, "what": a, "n": int(q.sum()), "w": float(w.sum()), "model": float(m[q] @ w), "own": float(o[q] @ w), "model_above": float(w[(m[q] >= lim[q])].sum()), "own_above": float(w[(o[q] >= lim[q])].sum())})
    out["low"] = pd.DataFrame(rows)
    # another unit in the home that could hold the children
    kids_h = np.zeros(len(h), int)
    np.maximum.at(kids_h, home, np.where(k1 >= 1, kk(k1), 0))
    room = np.zeros(len(h), bool)
    limk = np.array([0, LIM[1], LIM[2], LIM[3]], float)[kids_h[home]]
    other = (k1 == 0) & (earn > 0) & (earn < limk) & (agi < limk) & (inv <= 11600) & ssn & (kids_h[home] > 0)
    np.logical_or.at(room, home, other)
    units = np.bincount(home, minlength=len(h))
    why = np.select([earn <= 0, earn >= lim, agi >= lim, ~invok, ~ssn, ~mar], ["no earnings", "earnings over", "agi over", "investment", "number", "separate"], "passes")
    out["home"] = pd.DataFrame({"ch": ch, "k1": kk(k1), "st": st, "why": why, "take": take, "units": np.minimum(units[home], 3), "other_fits": room[home], "n": 1, **W})[lambda x: x.k1 > 0].groupby(["ch", "k1", "st", "why", "take", "units", "other_fits"], observed=True).sum().reset_index()
    # children: who is counted, by age group and role
    ab = np.digitize(age, [6, 13, 17, 18, 19, 24])
    pw = {w: h[w].to_numpy(float)[pos] for w in W}
    idok = get("meets_eitc_identification_requirements").astype(bool)
    out["kids"] = pd.DataFrame({"ch": chan, "age": ab, "dep": dep, "qc": qc, "id": idok, "n": 1, **pw})[lambda x: (x.age < 6) | x.qc].groupby(["ch", "age", "dep", "qc", "id"], observed=True).sum().reset_index()
    # units with a child: earned income bands
    eb = np.digitize(earn, [0.01, 10000, 20000, 30000, 40000, 50000, 60000, 75000, 100000])
    rb = np.digitize(re, [0.01, 10000, 20000, 30000, 40000, 50000, 60000, 75000, 100000])
    ab_ = np.digitize(agi, [0.01, 10000, 20000, 30000, 40000, 50000, 60000, 75000, 100000])
    out["bands"] = pd.DataFrame({"ch": ch, "k1": kk(k1), "st": st, "earn": eb, "own": rb, "agi": ab_, "n": 1, **W})[lambda x: x.k1 > 0].groupby(["ch", "k1", "st", "earn", "own", "agi"], observed=True).sum().reset_index()
    return var, out


def main(part, out):
    which, rk, ro, variants = PART[part]
    D.update(load(which, rk, ro))
    nh = len(D["household"])
    order = np.random.default_rng(5).permutation(nh)
    size = BATCH if nh > BATCH else max(nh, 1)
    cuts = [np.sort(order[i : i + size]) for i in range(0, nh, size)]
    jobs = [(c, v) for v in variants for c in cuts]
    say("jobs", len(jobs), "homes", nh)
    gc.collect()
    acc = {}
    bad = 0
    import policyengine_us  # once, before the workers start

    say("engine", policyengine_us.__file__)
    with mp.get_context("fork").Pool(2, maxtasksperchild=1) as pool:
        for i, r in enumerate(pool.imap_unordered(work, jobs)):
            if isinstance(r, str):
                bad += 1
                say("failed job", r[-1500:])
                continue
            v, o = r
            for name, t in o.items():
                acc.setdefault((v, name), []).append(t)
            say("job", i + 1, "of", len(jobs), v)
    for (v, name), L_ in acc.items():
        t = pd.concat(L_, ignore_index=True)
        keys = [c for c in t.columns if t[c].dtype.kind in "OSUbT" or c in ("ch", "yr", "k0", "k1", "k", "age", "earn", "own", "agi", "units") and name != "low" or str(t[c].dtype).startswith("str")]
        if name == "low":
            keys = ["ch", "what"]
        t.groupby(keys, observed=True).sum().reset_index().to_csv(out / f"{v}-{name}.csv", index=False)
    say("done, failed", bad)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))

"""Tables from a public US file. usage: score.py <part> <output folder>"""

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

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import h5py
import numpy as np
import pandas as pd
import tables

HUB = "https://huggingface.co/datasets/policyengine/populace-us/resolve/"
LOC = "main/releases/microcosm-us-2024-local/"
NAT = "main/releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/"
SRC = {
    "d": (LOC + "populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z/microcosm_us_2024_acs_local.h5", NAT + "microcosm_us_2024.h5", NAT + "microcosm_us_2024_calibration.npz", 0.8),
    "o": (LOC + "populace-us-2024-buildo-acs-local-766b7c7-20261017T030317Z/populace_us_2024_acs_local.h5", "populace-us-2024-spm-receipts-20260923/populace_us_2024_receipt_qualified.h5", "populace-us-2024-spm-receipts-20260923/populace_us_2024_calibration.npz", 0.5),
}
LINKS = {"tax_unit": 1, "spm_unit": 1, "family": 1, "marital_unit": 1}
LAW = {0: (0.0765, 632.0, 10330.0, 0.0765), 1: (0.34, 4213.0, 22720.0, 0.1598), 2: (0.40, 6960.0, 22720.0, 0.2106), 3: (0.45, 7830.0, 22720.0, 0.2106)}
WIDER = 6920.0
CAP = 11600.0
T0 = time.time()
SIZE = 6000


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


def get_file(url, to):
    for k in range(4):
        try:
            q = urllib.request.Request(HUB + url, headers={"User-Agent": "microcosm-study/1.0"})
            with urllib.request.urlopen(q) as r, open(to, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 23)
            break
        except Exception as e:
            say("again", repr(e)[:100])
            time.sleep(15 * (k + 1))
    say("got", os.path.getsize(to))
    return str(to)


def words(a):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


class Store:
    """Column-wise reader of a pandas fixed-format file: numbers by memory map, text blocks once."""

    def __init__(self, path):
        self.path, self.h, self.t = path, h5py.File(path, "r"), tables.open_file(path, "r")
        self.text = {}

    def cols(self, key):
        return [c for c in words(self.h[key]["axis0"][:])]

    def read(self, key, want, keep=None, step=150000):
        g, tg = self.h[key], self.t.get_node("/" + key)
        n = len(g["axis1"])
        want = [c for c in want if not c.startswith("puf_capital_gains_tail_")]
        out, i = {}, 0
        rows = np.arange(n) if keep is None else np.flatnonzero(keep)
        while f"block{i}_items" in g:
            names = words(g[f"block{i}_items"][:])
            use = [j for j, c in enumerate(names) if c in want]
            node = getattr(tg, f"block{i}_values")
            if use and isinstance(node, tables.VLArray):
                a = np.asarray(node[0], dtype=object)
                if a.ndim == 1:
                    a = a.reshape(-1, 1) if len(names) == 1 else a
                if a.shape[0] != n:
                    a = a.T
                for j in use:
                    out[names[j]] = plain(a[rows, j])
                del a
            elif use:
                off = h5py.h5d.open(self.h.id, f"{key}/block{i}_values".encode()).get_offset()
                shape, kind = node.shape, node.dtype
                assert shape == (n, len(names)), (key, i, shape, n, len(names))
                m = np.memmap(self.path, mode="r", dtype=kind, offset=off, shape=shape) if off is not None else node
                got = np.empty((len(rows), len(use)), dtype=kind)
                at = 0
                for a in range(0, n, step):
                    r = rows[(rows >= a) & (rows < a + step)] if keep is not None else np.arange(a, min(n, a + step))
                    if not len(r):
                        continue
                    lo, hi = r[0], r[-1] + 1
                    x = np.stack([np.asarray(m[lo:hi, j]) for j in use], axis=1) if off is not None else np.asarray(node[lo:hi])[:, use]
                    got[at : at + len(r)] = x[r - lo]
                    at += len(r)
                for q, j in enumerate(use):
                    out[names[j]] = got[:, q]
            i += 1
        return pd.DataFrame({c: out[c] for c in want if c in out})

    def close(self):
        self.h.close()
        self.t.close()


def plain(v):
    s = pd.Series(v)
    miss = s.isna()
    kinds = set(map(type, s[~miss].unique()[:50]))
    if kinds <= {bool, np.bool_}:
        return s.astype(bool).to_numpy() if not miss.any() else s.astype(float).to_numpy()
    if kinds <= {int, float, np.int64, np.float64}:
        return s.astype(float).to_numpy()
    return s.map(lambda x: x.decode() if isinstance(x, bytes) else str(x), na_action="ignore").to_numpy(dtype=object)


RAWP = ["SERIALNO", "SPORDER", "PWGTP", "ADJINC", "WAGP", "SEMP", "INTP", "RETP", "RELSHIPP", "SCHG", "MAR", "A_MARITL", "EIT_CRED", "PEPAR1", "PEPAR2", "A_LINENO", "SPM_WEIGHT", "PERRP", "CIT", "PRCITSHP"]
RAWH = ["SERIALNO", "WGTP", "TYPEHUGQ"]


def engine_cols(cols):
    return [c for c in cols if c[0].islower() and not c.startswith("puf_capital_gains_tail_")]


def load(which, rate, disk, only_acs=False, serials=None):
    big, base, npz, share = SRC[which]
    path = get_file(big, disk / f"{which}.h5")
    s = Store(path)
    pc, hc = s.cols("person"), s.cols("household")
    say(which, "person", len(pc), "raw", [c for c in pc if not c[0].islower()])
    say(which, "person inputs", [c for c in engine_cols(pc)])
    say(which, "units", {g: s.cols(g) for g in LINKS}, "homes", hc)
    h = s.read("household", engine_cols(hc) + [c for c in RAWH if c in hc])
    q = s.read("person", ["person_household_id", "age", "is_full_time_college_student", "PWGTP", "SPORDER"] + (["SERIALNO"] if "SERIALNO" not in hc else []))
    at = pd.Index(h["household_id"]).get_indexer(q["person_household_id"])
    acs = (h["household_spine"].astype(str) != "asec_puf").to_numpy()
    if "SERIALNO" not in hc:
        ser = np.empty(len(h), dtype=object)
        ser[at] = q["SERIALNO"].to_numpy()
        h["SERIALNO"] = ser
    kid = np.zeros(len(h), bool)
    kid[at[((q["age"] < 19) | ((q["age"] < 24) & (q["is_full_time_college_student"].fillna(0).astype(float) > 0))).to_numpy()]] = True
    say("homes", len(h), "acs", int(acs.sum()), "people", len(q))
    # weights: ACS home weight, or the person's in group quarters; survey homes from the national file
    pw = np.zeros(len(h))
    np.maximum.at(pw, at, np.where(q["SPORDER"].astype(float) == 1, q["PWGTP"].astype(float).fillna(0), 0))
    if "WGTP" in h:
        w = h["WGTP"].astype(float).fillna(0).to_numpy()
        raw = np.where(w > 0, w, pw) * acs
    else:
        raw = pw * acs
    if not only_acs:
        with pd.HDFStore(get_file(base, disk / "b.h5"), "r") as b:
            B = b["household"][["household_id"]].copy()
        z = np.load(get_file(npz, disk / "z.npz"), allow_pickle=True)
        B["f"], B["i"] = z["household_weight"].astype(float), z["initial_household_weight"].astype(float)
        j = pd.Index(B["household_id"]).get_indexer(h["household_id"])
        ok = ~acs & (j >= 0)
        M = B["f"].sum()
        fin, ini = np.zeros(len(h)), np.zeros(len(h))
        fin[ok], ini[ok] = B["f"].to_numpy()[j[ok]], B["i"].to_numpy()[j[ok]]
        say("survey homes", int((~acs).sum()), "matched", int(ok.sum()), "total", M)
        os.unlink(disk / "b.h5")
        h["own"] = raw + np.where(acs, 0, ini * M / ini.sum())
        h["start"] = share * M * raw / raw.sum() + (1 - share) * M * fin / fin.sum()
    else:
        h["own"], h["start"] = raw, raw
    h["final"] = h["household_weight"].astype(float)
    for c in ("own", "start", "final"):
        yy = (q["age"] < 18).to_numpy()
        ww = h[c].to_numpy()[at]
        say(c, "homes, people, under 18 (m), acs then survey", [[round(float(h[c][acs == v].sum()) / 1e6, 2), round(float(ww[acs[at] == v].sum()) / 1e6, 2), round(float(ww[(acs[at] == v) & yy].sum()) / 1e6, 2)] for v in (True, False)])
    rng = np.random.default_rng(1224)
    grown = np.zeros(len(h), bool)
    grown[at[((q["age"] >= 19) & (q["age"] < 24)).to_numpy()]] = True
    pr = np.where(kid, rate[0], np.where(grown, rate[2], rate[1]))
    take = rng.random(len(h)) < pr
    if only_acs:
        take &= acs
    if serials is not None:
        take = acs & h["SERIALNO"].isin(serials).to_numpy()
        pr = np.ones(len(h))
    for c in ("own", "start", "final"):
        h[c] = h[c] / np.maximum(pr, 1e-9)
    h["pr"] = pr
    H = h[take].reset_index(drop=True)
    mask = take[at]
    del q
    gc.collect()
    P = s.read("person", engine_cols(pc) + [c for c in RAWP if c in pc], mask)
    U = {}
    for g in LINKS:
        t = s.read(g, s.cols(g))
        U[g] = t[t[f"{g}_id"].isin(P[f"person_{g}_id"])].reset_index(drop=True)
    s.close()
    os.unlink(path)
    say("taken", len(H), len(P), {k: v.shape for k, v in U.items()})
    return {"household": H, "person": P, **U}


CARD_OK = {"LEGAL_PERMANENT_RESIDENT", "REFUGEE", "ASYLEE", "DEPORTATION_WITHHELD", "CONDITIONAL_ENTRANT", "COFA_RESIDENT", "TPS"}
FIRM = ["partnership_income", "s_corp_income", "partnership_self_employment_net_earnings", "passive_partnership_s_corp_income", "estate_income", "farm_operations_income", "farm_income", "miscellaneous_income"]
FUND = ["taxable_interest_income", "tax_exempt_interest_income", "qualified_dividend_income", "non_qualified_dividend_income", "long_term_capital_gains_before_response", "short_term_capital_gains", "non_sch_d_capital_gains", "schedule_d_capital_gain_distributions", "rental_income", "farm_rent_income"]
PENS = ["taxable_private_pension_income", "taxable_public_pension_income", "taxable_ira_distributions", "taxable_401k_distributions", "taxable_403b_distributions", "taxable_sep_distributions", "keogh_distributions"]
LATE = ["taxable_public_pension_income", "tax_exempt_public_pension_income", "strike_benefits", "passive_partnership_s_corp_income"]
D = {}


def credit(k, earn, agi, joint):
    k = np.minimum(k, 3)
    r, m, s, f = (np.array([LAW[i][q] for i in range(4)])[k] for q in range(4))
    over = np.maximum(0, np.maximum(earn, agi) - s - WIDER * joint)
    return np.minimum(np.minimum(r * np.maximum(earn, 0), m), np.maximum(0, m - f * over))


def cut(which, ids):
    f = D[which]
    h = f["household"].iloc[ids].copy()
    p = f["person"][f["person"]["person_household_id"].isin(h["household_id"])].copy()
    return h, p, {g: f[g][f[g][f"{g}_id"].isin(p[f"person_{g}_id"])].copy() for g in LINKS}


def rel(p):
    return pd.to_numeric(p["RELSHIPP"], errors="coerce").fillna(0).astype(int).to_numpy() if "RELSHIPP" in p else np.zeros(len(p), int)


def num(p, c):
    return pd.to_numeric(p[c], errors="coerce").fillna(0).to_numpy(float) if c in p else np.zeros(len(p))


def move(p, t, m, to, role=True):
    """put the people of mask m into the unit of the same home's person named in to (unit id by home)"""
    hid = p["person_household_id"].to_numpy()
    u = p["person_tax_unit_id"].to_numpy().copy()
    r = p["tax_unit_role_input"].astype(str).to_numpy().astype(object)
    go = to.reindex(hid).to_numpy(dtype=float)
    m = m & ~np.isnan(go)
    u[m] = go[m].astype(u.dtype)
    r[m] = "DEPENDENT"
    p["person_tax_unit_id"], p["tax_unit_role_input"] = u, r
    t["tax_unit"] = t["tax_unit"][t["tax_unit"]["tax_unit_id"].isin(u)].copy()
    return int(m.sum())


def change(var, h, p, t):
    """changes of the record, one letter each; returns how many people they touched"""
    return sum(change_one(v, h, p, t) for v in var)


def change_one(var, h, p, t):
    r, age, hid = rel(p), p["age"].astype(float).to_numpy(), p["person_household_id"].to_numpy()
    u = p["person_tax_unit_id"].to_numpy()
    role = p["tax_unit_role_input"].astype(str).str.upper().to_numpy() if "tax_unit_role_input" in p else np.array([""] * len(p))
    acs = r > 0
    first = lambda m: pd.Series(u[m], index=hid[m]).groupby(level=0).first()
    if var == "n":
        m = (p["ssn_card_type"].astype(str) == "OTHER_NON_CITIZEN") & p["immigration_status_str"].astype(str).isin(CARD_OK)
        p.loc[m, "ssn_card_type"] = "NON_CITIZEN_VALID_EAD"
        return int(m.sum())
    mate = np.isin(r, [22, 24]) & acs
    alone = pd.Series(1, index=u).groupby(level=0).sum().reindex(u).to_numpy() == 1
    if var in ("p", "j"):
        ma = pd.Series(age[mate], index=hid[mate]).groupby(level=0).first().reindex(hid).to_numpy(dtype=float)
        gap = np.nan_to_num(ma, nan=-99) - age
        if var == "p":
            m = (r == 36) & (age < 19) & (gap >= 15) & (gap <= 44) & ((role == "DEPENDENT") | alone)
        else:
            m = (r == 25) & (role == "DEPENDENT") & (gap >= 15)
        return move(p, t, m, first(mate))
    if var == "s":
        m = np.isin(r, [25, 26, 27]) & (age >= 19) & (age < 24) & np.isin(num(p, "SCHG"), [15, 16]) & alone & (role != "DEPENDENT")
        n = move(p, t, m, first(r == 20))
        p["is_full_time_college_student"] = np.where(m, 1.0, num(p, "is_full_time_college_student"))
        return n
    if var == "g":
        a = np.isin(r, [25, 26, 27]) & (age >= 16) & (role != "DEPENDENT")
        a &= pd.Series(a.astype(int), index=hid).groupby(level=0).sum().reindex(hid).to_numpy() == 1
        pa = pd.Series(age[a], index=hid[a]).reindex(hid).to_numpy(dtype=float)
        m = (r == 30) & (age < 19) & (role == "DEPENDENT") & (np.nan_to_num(pa, nan=-99) - age >= 15)
        return move(p, t, m, first(a))
    if var == "o":
        lone = alone & (role != "DEPENDENT") & (num(p, "MAR") == 5) & (age >= 15) & (age < 19)
        a = np.isin(r, [25, 26, 27]) & (age >= 19) & (role != "DEPENDENT")
        a &= pd.Series(a.astype(int), index=hid).groupby(level=0).sum().reindex(hid).to_numpy() == 1
        pa = pd.Series(age[a], index=hid[a]).reindex(hid).to_numpy(dtype=float)
        m = lone & (r == 30) & (np.nan_to_num(pa, nan=-99) - age >= 15)
        n = move(p, t, m, first(a))
        return n + move(p, t, lone & ~m & np.isin(r, [28, 30, 33]), first(r == 20))
    if var == "w":
        chan = p["person_support_channel"].astype(str).to_numpy()
        for c in ("employment_income_before_lsr", "self_employment_income_before_lsr", "sstb_self_employment_income_before_lsr"):
            p[c] = np.where((chan == "puf_tax_detail") & (num(p, c) > 0), num(p, c) * 1.153, num(p, c))
        return int((chan == "puf_tax_detail").sum())
    if var in ("z", "1", "2", "3"):
        n = 0
        kinds = ((FUND, "INTP"), (FIRM, "SEMP"), (PENS, "RETP"))
        for cols, ask in kinds if var == "z" else (kinds[int(var) - 1],):
            m = acs & (num(p, ask) == 0)
            for c in cols:
                if c in p:
                    n += int((m & (num(p, c) != 0)).sum())
                    p[c] = np.where(m, 0.0, num(p, c))
        return n
    raise ValueError(var)


def run(h, p, t):
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    p = p.copy()
    for c in ("parent_1_id", "parent_2_id"):
        if c in p:
            p[c] = p[c].fillna(0).astype("int64")
    hh = h[[c for c in h if c[0].islower() and c not in ("own", "start", "final", "pr")]]
    pp = p[[c for c in p if c[0].islower()]]
    return Microsimulation(dataset=USSingleYearDataset(person=pp, household=hh, **t, time_period=2024))


def measure(h, p, t, acs):
    sim = run(h, p, t)
    have = sim.tax_benefit_system.variables

    def v(name):
        x = sim.calculate(name, 2024)
        return np.asarray(getattr(x, "values", x))

    tid = v("tax_unit_id").astype(np.int64)
    pt = pd.Index(tid).get_indexer(p["person_tax_unit_id"].to_numpy().astype(np.int64))
    assert (pt >= 0).all() and len(np.unique(tid)) == len(tid)
    n = len(tid)
    add = lambda x: np.bincount(pt, np.asarray(x, float), n)
    pos = pd.Index(h["household_id"]).get_indexer(p["person_household_id"])
    home = np.zeros(n, int)
    home[pt] = pos
    dep = v("is_tax_unit_dependent").astype(bool)
    hs = v("is_tax_unit_head_or_spouse").astype(bool)
    qc = v("is_eitc_qualifying_child").astype(bool) if "is_eitc_qualifying_child" in have else v("is_qualifying_child_dependent").astype(bool) | (dep & v("is_permanently_and_totally_disabled").astype(bool))
    card = p["ssn_card_type"].astype(str).to_numpy() if "ssn_card_type" in p else np.array(["CITIZEN"] * len(p))
    stat = p["immigration_status_str"].astype(str).to_numpy() if "immigration_status_str" in p else np.array(["CITIZEN"] * len(p))
    old = np.isin(card, ["CITIZEN", "NON_CITIZEN_VALID_EAD", "nan", "None"]) & (card != "NONE")
    new = old | ((card == "OTHER_NON_CITIZEN") & np.isin(stat, list(CARD_OK)))
    engine_id = v("meets_eitc_identification_requirements").astype(bool)
    st = pd.Series(np.asarray(v("filing_status")).astype(str)).to_numpy()
    joint = st == "JOINT"
    earn, agi, inv = (v(x).astype(float) for x in ("eitc_earned_income", "adjusted_gross_income", "eitc_relevant_investment_income"))
    k = {"r": add(qc), "o": add(qc & old), "c": add(qc & new)}
    f = {"r": np.ones(n, bool), "o": add(hs & ~old) == 0, "c": add(hs & ~new) == 0}
    k = {a: np.minimum(b.astype(int), 3) for a, b in k.items()}
    lim = lambda q: np.array([LAW[i][2] + LAW[i][1] / LAW[i][3] for i in range(4)])[q] + WIDER * joint
    take = v("takes_up_eitc").astype(bool)
    got = v("eitc").astype(float) > 0
    u = pd.DataFrame({"home": home, "ch": acs, "st": np.where(joint, "joint", np.where(st == "SEPARATE", "separate", "one")), "take": take, "got": got, "eng_k": np.minimum(v("eitc_child_count").astype(int), 3), "eng_id": v("filer_meets_eitc_identification_requirements").astype(bool)})
    for a in ("r", "o", "c"):
        q = k[a]
        no = [q == 0, earn <= 0, earn >= lim(q), agi >= lim(q), inv > CAP, ~f[a], st == "SEPARATE", ~take]
        u["k_" + a] = q
        u["s_" + a] = np.select(no, range(8), 8)
        u["e_" + a] = (credit(q, earn, agi, joint) > 0) & (q > 0) & (inv <= CAP) & f[a] & (st != "SEPARATE")
    u["low"] = (earn > 0) & (earn < lim(k["r"])) & (agi < lim(k["r"])) & (inv <= CAP) & (k["r"] > 0)
    u["band"] = np.digitize(agi, [0.01, 10000, 20000, 30000, 40000, 50000, 60000])
    more = dict(sim=sim, v=v, have=have, pt=pt, pos=pos, add=add, dep=dep, hs=hs, qc=qc, old=old, new=new, engine_id=engine_id, card=card, stat=stat, earn=earn, agi=agi, inv=inv, lim=lim(k["r"]), st=st)
    return u, more


def base_tables(h, p, u, x, acsp, chan):
    out = {}
    W = {c: h[c].to_numpy(float) for c in ("own", "start", "final")}
    for c in W:
        u[c] = W[c][u["home"]]
    u["w2"], u["n"] = u["own"] ** 2, 1
    raw_eit = x["add"](num(p, "EIT_CRED")) > 0
    u["census"] = raw_eit
    keys = ["ch", "st", "take", "got", "eng_k", "eng_id", "k_r", "k_o", "k_c", "s_r", "s_o", "s_c", "e_r", "e_o", "e_c", "low", "census"]
    out["cube"] = u.groupby(keys)[["own", "start", "final", "w2", "n"]].sum().reset_index()
    out["band"] = u[u["k_r"] > 0].assign(work=x["earn"][(u["k_r"] > 0).to_numpy()] > 0).groupby(["ch", "st", "k_r", "band", "work", "e_r", "e_c"])[["own", "start", "n"]].sum().reset_index()
    pw = {c: W[c][x["pos"]] for c in W}
    lowp = u["low"].to_numpy()[x["pt"]]
    q = lowp & (x["qc"] | x["hs"])
    out["cards"] = pd.DataFrame({"ch": chan[q], "who": np.where(x["qc"][q], "child", "filer"), "card": x["card"][q], "stat": x["stat"][q], "same": x["engine_id"][q] == x["old"][q], "samenew": x["engine_id"][q] == x["new"][q], "n": 1, **{c: pw[c][q] for c in pw}}).groupby(["ch", "who", "card", "stat", "same", "samenew"]).sum().reset_index()
    # why a unit that passes on income fails on a number: worst card among filer and spouse
    none = x["add"](x["hs"] & (x["card"] == "NONE")) > 0
    oth = x["add"](x["hs"] & ~x["new"] & (x["card"] != "NONE")) > 0
    fix = x["add"](x["hs"] & x["new"] & ~x["old"]) > 0
    cn = x["add"](x["qc"] & (x["card"] == "NONE")) > 0
    out["why"] = u.assign(filer=np.select([none, oth, fix], ["none", "other refused", "corrected"], "fine"), kid_none=cn).loc[u["low"]].groupby(["ch", "st", "filer", "kid_none"])[["own", "start", "n"]].sum().reset_index()
    # everybody: cards by status; children with a parent on card NONE
    young = p["age"].astype(float).to_numpy() < 18
    par = (x["add"](x["hs"] & (x["card"] == "NONE")) > 0)[x["pt"]]
    out["people"] = pd.DataFrame({"ch": chan, "card": x["card"], "stat": x["stat"], "young": young, "parent_none": par, "n": 1, **pw}).groupby(["ch", "card", "stat", "young", "parent_none"]).sum().reset_index()
    # second credit, tax-limited, and dependents of other kinds
    v, add = x["v"], x["add"]
    lt = v("ctc_limiting_tax_liability").astype(float)
    ctc = v("ctc").astype(float)
    cc = v("ctc_qualifying_children").astype(int)
    age = p["age"].astype(float).to_numpy()
    ka = x["dep"] & (age < 17)
    od = x["dep"] & ~ka
    grp = lambda m: np.minimum(add(m), 2).astype(int)
    c = pd.DataFrame({"ch": u["ch"], "st": u["st"], "claims": np.minimum(ctc, lt) > 0, "refund": v("refundable_ctc").astype(float) > 0, "cc": np.minimum(cc, 3), "under17": grp(ka), "d17_18": grp(od & (age < 19)), "d19_23": grp(od & (age >= 19) & (age < 24)), "d24": grp(od & (age >= 24)), **{w: u[w] for w in W}, "n": 1})
    out["second"] = c.groupby(["ch", "st", "claims", "refund", "cc", "under17", "d17_18", "d19_23", "d24"]).sum().reset_index()
    # grown people alone in a unit, low income, by tie to the home's first person
    gi = v("irs_gross_income").astype(float)
    solo = (add(np.ones(len(p))) == 1)[x["pt"]]
    r = rel(p) if "RELSHIPP" in p else np.zeros(len(p), int)
    r = np.where(chan > 0, num(p, "PERRP").astype(int) + 1000, r)
    best = np.zeros(len(h))
    np.maximum.at(best, u["home"].to_numpy(), x["agi"])
    m = solo & (age >= 17)
    out["solo"] = pd.DataFrame({"ch": chan[m], "tie": r[m], "age": np.digitize(age[m], [19, 24, 30, 45, 60, 65]), "poor": gi[m] < 5050, "student": num(p, "is_full_time_college_student")[m] > 0, "school": np.isin(num(p, "SCHG")[m], [15, 16]), "other_over": best[x["pos"]][m] > np.maximum(x["agi"][x["pt"]][m], 14600), "n": 1, **{c: pw[c][m] for c in pw}}).groupby(["ch", "tie", "age", "poor", "student", "school", "other_over"]).sum().reset_index()
    # who the young are attached to
    m = age < 19
    out["young"] = pd.DataFrame({"ch": chan[m], "tie": r[m], "age": np.digitize(age[m], [13, 15, 17, 18]), "dep": x["dep"][m], "solo": solo[m], "n": 1, **{c: pw[c][m] for c in pw}}).groupby(["ch", "tie", "age", "dep", "solo"]).sum().reset_index()
    # what stands behind the income test, own answers beside
    adj = num(p, "ADJINC")
    adj = np.where(adj > 100, adj / 1e6, np.where(adj > 0, adj, 1))
    own = {a: add(num(p, b) * adj * ~x["dep"]) for a, b in (("wage", "WAGP"), ("firm", "SEMP"), ("fund", "INTP"), ("pension", "RETP"))}
    e0 = own["wage"] + own["firm"]
    okown = (e0 > 0) & (e0 < x["lim"]) & (e0 + np.maximum(own["fund"], 0) + own["pension"] < x["lim"]) & (own["fund"] <= CAP)
    fail = (u["k_r"] > 0) & (x["earn"] > 0) & (x["earn"] < x["lim"]) & ((x["agi"] >= x["lim"]) | (x["inv"] > CAP))
    pens = sum(add(np.maximum(v(a).astype(float), 0) * ~x["dep"]) for a in ("taxable_pension_income", "taxable_retirement_distributions") if a in x["have"])
    out["income"] = pd.DataFrame({"ch": u["ch"], "fail": fail, "low": u["low"], "own_ok": okown, "pension_drawn": (pens > 0) & (own["pension"] == 0), "pension_any": pens > 0, "with_pension_only": x["agi"] - pens < x["lim"], **{w: u[w] for w in W}, "n": 1})[(u["k_r"] > 0).to_numpy()].groupby(["ch", "fail", "low", "own_ok", "pension_drawn", "pension_any", "with_pension_only"]).sum().reset_index()
    return out


def flat(h, u, tag):
    """by home: does any unit in it get the credit, under each rule for numbers and each for take-up; and how many"""
    o = pd.DataFrame(index=range(len(h)))
    for a in ("r", "o", "c"):
        for b in ("t", "a"):
            m = u["e_" + a].to_numpy() & (u["take"].to_numpy() | (b == "a"))
            o[f"{tag}{a}{b}"] = np.bincount(u["home"], m, len(h)).astype(int)
    o[tag + "eng"] = np.bincount(u["home"], u["got"] & (u["eng_k"] > 0), len(h)).astype(int)
    return o


def job_base(a):
    which, ids = a
    h, p, t = cut(which, ids)
    acsh = (h["household_spine"].astype(str) != "asec_puf").to_numpy()
    pos = pd.Index(h["household_id"]).get_indexer(p["person_household_id"])
    chan = np.where(acsh[pos], 0, np.where(p["person_support_channel"].astype(str) == "asec", 1, 2))
    u, x = measure(h, p, t, 0)
    cu = np.zeros(len(u), int)
    cu[x["pt"]] = chan
    u["ch"] = cu
    return base_tables(h, p, u, x, acsh[pos], chan)


def job_change(a):
    which, var, ids = a
    h, p, t = cut(which, ids)
    acsh = (h["household_spine"].astype(str) != "asec_puf").to_numpy()
    u0, _ = measure(h, p, t, 0)
    A = flat(h, u0, "b_")
    k = change(var, h, p, t)
    u1, _ = measure(h, p, t, 0)
    B = flat(h, u1, "v_")
    G = pd.concat([A, B], axis=1)
    G["acs"] = acsh
    keys = list(G.columns)
    G["people"] = 0
    for c in ("own", "start"):
        G[c] = h[c].to_numpy(float)
    G["n"] = 1
    return {f"change_{var}": G.groupby(keys)[["own", "start", "n"]].sum().reset_index(), f"touched_{var}": pd.DataFrame({"var": [var], "people": [k], "homes": [len(h)]})}


def job_swap(a):
    ids = a
    h, p, t = cut("d", ids)
    u0, _ = measure(h, p, t, 0)
    A = flat(h, u0, "d_")
    # October's own frame for the same homes
    ho = D["o"]["household"]
    ho = ho[ho["SERIALNO"].isin(h["SERIALNO"])]
    ho = ho.set_index("SERIALNO").loc[h["SERIALNO"]].reset_index()
    po = D["o"]["person"][D["o"]["person"]["person_household_id"].isin(ho["household_id"])].copy()
    to = {g: D["o"][g][D["o"][g][f"{g}_id"].isin(po[f"person_{g}_id"])].copy() for g in LINKS}
    u1, _ = measure(ho, po, to, 0)
    B = flat(ho, u1, "o_")
    # December's homes with October's incomes
    kd = p["person_household_id"].map(h.set_index("household_id")["SERIALNO"]).astype(str) + ":" + num(p, "SPORDER").astype(int).astype(str)
    ko = po["person_household_id"].map(ho.set_index("household_id")["SERIALNO"]).astype(str) + ":" + num(po, "SPORDER").astype(int).astype(str)
    at = pd.Index(ko).get_indexer(kd)
    names = [c for c in p if c in po and c[0].islower() and p[c].dtype.kind == "f" and any(s in c for s in MONEY) and not c.startswith(("takes_up", "parent_", "acs_", "person_", "previous_year")) and not c.endswith(("_id", "_qualified"))]
    y = p.copy()
    differ = {}
    for c in names:
        old = num(po, c)[np.maximum(at, 0)]
        now = num(p, c)
        val = np.where(at >= 0, old, now)
        differ[c] = [int((np.abs(val - now) > 1).sum()), float(now.sum()), float(val.sum())]
        y[c] = val
    for c in LATE:
        if c in y and c not in po:
            differ[c] = [int((np.abs(num(p, c)) > 1).sum()), float(num(p, c).sum()), 0.0]
            y[c] = 0.0
    u2, _ = measure(h, y, t, 0)
    C = flat(h, u2, "x_")
    # same people in the same units?
    s1 = pd.Series(p["person_tax_unit_id"].to_numpy(), index=kd)
    s2 = pd.Series(po["person_tax_unit_id"].to_numpy(), index=ko)
    f1 = s1.groupby(s1.values).transform(lambda q: min(q.index)) if len(s1) else s1
    f2 = s2.groupby(s2.values).transform(lambda q: min(q.index)) if len(s2) else s2
    same = (f2.reindex(kd).to_numpy() == f1.to_numpy()) & (at >= 0)
    pos = pd.Index(h["household_id"]).get_indexer(p["person_household_id"])
    ok = np.ones(len(h), bool)
    ok[pos[~same]] = False
    G = pd.concat([A, B, C], axis=1)
    G["same"] = ok
    keys = list(G.columns)
    G["own"], G["n"] = h["own"].to_numpy(float), 1
    return {"swap": G.groupby(keys)[["own", "n"]].sum().reset_index(), "swapped": pd.DataFrame([[c, *z] for c, z in differ.items()], columns=["what", "people", "now", "then"])}


MONEY = ("income", "gains", "interest", "dividend", "loss", "pension", "distribution", "contribution", "expense", "social_security", "self_employment", "w2_", "business", "partnership", "rent", "royalt", "alimony", "deduct", "compensation", "wages", "tips", "overtime", "premium", "benefit", "basis", "donation", "tax")


def guard(f, a):
    try:
        return f(a)
    except Exception:
        return traceback.format_exc()


def pool(jobs, out, seen, workers=2):
    bad = 0
    with mp.get_context("fork").Pool(workers, maxtasksperchild=1) as pl:
        for i, r in enumerate(pl.imap_unordered(star, jobs)):
            if isinstance(r, str):
                bad += 1
                say("failed", r[-1800:])
                continue
            for k, t in r.items():
                seen.setdefault(k, []).append(t)
            say("done", i + 1, "of", len(jobs))
    return bad


def star(a):
    return guard(*a)


VALS = {"own", "start", "final", "w2", "n", "people", "homes", "now", "then"}


def write(seen, out):
    for k, L in seen.items():
        t = pd.concat(L, ignore_index=True)
        keys = [c for c in t if c not in VALS]
        t.groupby(keys).sum(numeric_only=True).reset_index().to_csv(out / f"{k}.csv", index=False)


def affected(var, f):
    """homes that a change could touch"""
    p = f["person"]
    r, age = rel(p), p["age"].astype(float).to_numpy()
    hid = p["person_household_id"].to_numpy()
    has = lambda m: set(hid[m])
    if var == "p":
        s = has(np.isin(r, [22, 24])) & has((r == 36) & (age < 19))
    elif var == "j":
        s = has(np.isin(r, [22, 24])) & has((r == 25) & (age < 19))
    elif var == "s":
        s = has(np.isin(r, [25, 26, 27]) & (age >= 19) & (age < 24) & np.isin(num(p, "SCHG"), [15, 16]))
    elif var == "g":
        s = has((r == 30) & (age < 19)) & has(np.isin(r, [25, 26, 27]) & (age >= 16))
    elif var == "o":
        s = has((r > 0) & (age >= 15) & (age < 19) & np.isin(r, [28, 30, 33]))
    elif var == "w":
        s = has((p["person_support_channel"].astype(str) == "puf_tax_detail").to_numpy() & (age < 19))
    elif var in ("z", "1", "2", "3", "pgso", "pgsoz"):
        w = num(p, "WAGP") + num(p, "SEMP")
        s = has((r > 0) & (age < 19)) & has((r > 0) & (w > 0) & (w < 67000))
    else:
        s = set(hid)
    return np.flatnonzero(f["household"]["household_id"].isin(s).to_numpy())


def pieces(ids, size, seed=3):
    ids = np.random.default_rng(seed).permutation(ids)
    return [np.sort(ids[i : i + size]) for i in range(0, len(ids), size)]


def main(part, out):
    disk = room()
    small = len(part) == 3
    kind = part[-1]
    import policyengine_us

    say(part, policyengine_us.__file__, shutil.disk_usage(disk).free // 10**9)
    seen, bad = {}, 0
    if kind in ("a", "e"):  # one file, all tables; e = another engine
        D["d"] = load("d", (0.01, 0.002, 0.002) if small else ((0.4, 0.05, 0.08) if kind == "a" else (0.12, 0.01, 0.01)), disk)
        gc.collect()
        bad += pool([(job_base, ("d", c)) for c in pieces(np.arange(len(D["d"]["household"])), SIZE)], out, seen)
        write(seen, out)
    if kind == "o":
        D["o"] = load("o", (0.01, 0.002, 0.002) if small else (0.4, 0.04, 0.06), disk)
        gc.collect()
        bad += pool([(job_base, ("o", c)) for c in pieces(np.arange(len(D["o"]["household"])), SIZE)], out, seen)
    if kind == "b":
        D["d"] = load("d", (0.02, 0.0, 0.02) if small else (0.5, 0.0, 0.4), disk)
        gc.collect()
        jobs, full = [], {}
        for var in ("o", "w", "1", "2", "3", "pgso", "pgsoz"):
            ids = affected("o" if var == "o" else var, D["d"])
            if var in ("pgso", "pgsoz"):
                ids = np.unique(np.concatenate([affected(v, D["d"]) for v in "pgso" + ("z" if var[-1] == "z" else "")]))
            full[var] = float(D["d"]["household"]["own"].iloc[ids].sum())
            ids = np.random.default_rng(8).permutation(ids)[: max(200, int(len(ids) * {"o": 1, "w": 0.4, "pgso": 0.7, "pgsoz": 0.15}.get(var, 0.15)))]
            say("homes", var, len(ids))
            jobs += [(job_change, ("d", var, c)) for c in pieces(ids, 4000)]
        (out / "full.json").write_text(json.dumps(full))
        bad += pool(jobs, out, seen)
    if kind == "x":  # two files, the same homes
        D["d"] = load("d", (0.012, 0.0, 0.0) if small else (0.2, 0.02, 0.02), disk, only_acs=True)
        D["o"] = load("o", (1, 1, 1), disk, only_acs=True, serials=set(D["d"]["household"]["SERIALNO"]))
        both = D["d"]["household"]["SERIALNO"].isin(D["o"]["household"]["SERIALNO"]).to_numpy()
        say("homes in both", int(both.sum()), len(both))
        gc.collect()
        bad += pool([(job_swap, c) for c in pieces(np.flatnonzero(both), 4000)], out, seen)
    write(seen, out)
    say("end, failed", bad)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))

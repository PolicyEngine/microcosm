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

from kinds import AGAIN, FAMILIES, LOW, LOW_EDGES, TESTS, changed_targets, kept, tags

HUB = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/"
NAT = "microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/"
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
Y = 2024
SIZE = 14000
CAP = 1.0
LIMIT = 290 * 60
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


def targets():
    d = json.load(open("diag.json"))
    out = []
    for t in d["targets"]:
        m = t.get("metadata") or {}
        out.append(dict(name=t["target_name"].split("@")[0], target=t["target"], start=t["initial_estimate"], final=t["final_estimate"], share=t["target_loss_weight_share"], scale=t["target_loss_scale"], md={k: v for k, v in m.items() if not k.startswith("ledger_")}))
    return out


def prepare(disk, share):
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
        with open(disk / f"c{j}.pkl", "wb") as f:
            pickle.dump(d, f)
    one = t["person"].drop_duplicates("person_household_id").set_index("person_household_id")[["source_year", "source_household_id"]].reindex(hid[use])
    source = pd.MultiIndex.from_frame(one).factorize()[0]
    ch = t["household"]["household_support_channel"].astype(str)
    np.savez("w.npz", use=use, source=source, ids=hid[use], w0=z["initial_household_weight"].astype(float)[use], w1=z["household_weight"].astype(float)[use], copies=(ch != "asec").to_numpy()[use], n=len(parts))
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
    # Outcomes by home, for children by what their unit is like.
    ms, mt, sh = mem["spm_unit"], mem["tax_unit"], home["spm_unit"]
    ns = len(sh)
    young = age <= 17
    poor_u, deep_u = get("spm_unit_is_in_spm_poverty") > 0, get("spm_unit_is_in_deep_spm_poverty") > 0
    poor = poor_u[ms]
    H = {}

    def put(name, x):
        H[name] = np.bincount(at, np.asarray(x, float), nh)

    put("people", np.ones(len(p))), put("kids", young), put("poor", poor), put("poor kids", poor & young), put("deep", deep_u[ms]), put("deep kids", deep_u[ms] & young), put("every kid", young)
    put("old", age >= 65), put("poor old", poor & (age >= 65))
    total = lambda x: np.bincount(ms, np.asarray(x, float), ns)[ms]
    kids = np.clip(total(young), 1, 4).astype(int) - 1
    mu = mem["marital_unit"]
    couple = (total((np.bincount(mu)[mu] >= 2) & ~young) > 0).astype(int)
    raw = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0).to_numpy(float) if c in p else np.zeros(len(p))
    pay = total(raw("employment_income_before_lsr") + raw("self_employment_income_before_lsr"))
    hours = np.zeros(ns)
    np.maximum.at(hours, ms, np.where(young, 0, person_of("weekly_hours_worked", Y)))
    status = p["immigration_status_str"].astype(str).str.replace("b'", "").str.strip("'").to_numpy() if "immigration_status_str" in p else np.array(["CITIZEN"] * len(p))
    citizen, hidden = status == "CITIZEN", status == "UNDOCUMENTED"
    origin = np.where(~citizen, 3, np.where(total(hidden & ~young) > 0, 2, np.where(total(~citizen & ~young) > 0, 1, 0)))
    ratio = np.digitize(get("spm_unit_net_income") / np.maximum(get("spm_unit_spm_threshold"), 1), [0.5, 0.75, 1, 1.25, 1.5, 2])[ms]
    eitc, credit, agi1 = get("eitc")[mt], get("ctc")[mt], agi[mt]
    own1 = np.maximum(np.bincount(mt, young, nt)[mt], 1)
    snap = get("snap")[ms] > 0
    yes = lambda v: person_of(v, Y) > 0 if v in known else np.zeros(len(p), bool)
    health = yes("medicaid_enrolled") | yes("chip_enrolled")
    house = yes("housing_assistance") | yes("spm_unit_capped_housing_subsidy")
    channel = hh["household_support_channel"].astype(str).to_numpy()[at]
    clone = pd.to_numeric(hh["household_support_clone_index"], errors="coerce").fillna(0).to_numpy(float)[at] if "household_support_clone_index" in hh else np.zeros(len(p))
    cash = np.digitize(agi1, [1, 1e4, 25e3, 50e3, 1e5])
    band = np.digitize(pay, [1, 15e3, 30e3, 50e3, 75e3])
    kinds = {
        "age": np.digitize(age, [5, 10, 15]), "children": kids, "couple": couple, "pay": band, "hours": np.digitize(hours, [1, 35])[ms], "origin": origin, "line": ratio,
        "snap": snap, "health": health, "ssi": total(person_of("ssi", Y)) > 0, "tanf": get("tanf")[ms] > 0, "housing": house,
        "eitc": eitc > 0, "credit": np.digitize(credit / own1, [1, 1000, 1900]), "files": filer[mt], "agi": cash,
        "helped": snap * 1 + (eitc > 0) * 2 + health * 4, "source": channel != "asec", "clone": np.clip(clone, 0, 5), "state": state[at],
        "mix": (couple * 4 + kids) * 6 + band, "mix2": (couple * 4 + kids) * 6 + cash,
    }
    size = {"age": 4, "children": 4, "couple": 2, "pay": 6, "hours": 3, "origin": 4, "line": 7, "credit": 4, "agi": 6, "helped": 8, "clone": 6, "state": 57, "mix": 48, "mix2": 48}
    for name, level in kinds.items():
        level = np.asarray(level).astype(int)
        for i in range(size.get(name, 2)):
            m = young & (level == i)
            put(f"k|{name}|{i}", m), put(f"p|{name}|{i}", m & poor)
    step = np.digitize(agi, LOW_EDGES)
    for i in range(7):
        H[f"filed {i}"], H[f"units {i}"] = np.bincount(th, filer & (step == i), nh), np.bincount(th, step == i, nh)
    first = np.bincount(ms, young, ns) > 0
    for v in ("snap", "tanf", "housing_assistance", "spm_unit_net_income", "spm_unit_spm_threshold", "spm_unit_market_income", "spm_unit_benefits", "spm_unit_taxes", "spm_unit_spm_expenses"):
        if v in known and ent(v) == "spm_unit":
            x = get(v)
            for tail, m in (("", 1), (" kids' units", first), (" poor kids' units", first & poor_u)):
                H[f"usd {v}{tail}"] = np.bincount(sh, x * m, nh)
    H["poor kids' units"], H["kids' units"] = np.bincount(sh, first & poor_u, nh), np.bincount(sh, first, nh)
    for v in ("eitc", "ctc", "refundable_ctc", "non_refundable_ctc", "foreign_tax_credit", "cdcc", "savers_credit", "non_refundable_american_opportunity_credit", "lifetime_learning_credit", "elderly_disabled_credit", "residential_clean_energy_credit", "energy_efficient_home_improvement_credit", "new_clean_vehicle_credit", "used_clean_vehicle_credit", "income_tax_non_refundable_credits", "income_tax_before_credits"):
        if v not in known or ent(v) != "tax_unit":
            continue
        H[f"usd {v}"] = np.bincount(th, get(v), nh)
    if j == 0:
        print("statuses", dict(zip(*np.unique(status, return_counts=True))), "clone", "household_support_clone_index" in hh)
    np.savez(f"s{j}.npz", names=np.array(list(H)), block=np.stack([np.asarray(x, np.float32) for x in H.values()]))
    os.remove(disk / f"c{j}.pkl")
    return j


class Fit:
    """Adam on log weights, one total held by construction, a cap of so many times the start."""

    def __init__(self, M, T, C, S, w0, cap=5.0):
        self.M, self.T, self.C, self.S, self.w0, self.cap = M, T.astype(np.float32), C, S.astype(np.float32), w0, cap

    def __call__(self, on, inside, steps, recipe=False):
        A = self.M[on]
        w0, total = self.w0, self.w0.sum()
        if inside is not None:
            A, w0 = A[:, inside], w0[inside]
            w0 = w0 * (total / w0.sum())
        A = A.tocsr().astype(np.float32)
        At = A.T.tocsr()
        T, S, c = self.T[on], self.S[on], (self.C[on] / self.C[on].sum()).astype(np.float32)
        u = np.log(w0).astype(np.float32)
        top = np.log(self.cap * w0).astype(np.float32)
        m, v, path = np.zeros_like(u), np.zeros_like(u), []
        one = np.float32(total)
        for i in range(1, steps + 1):
            w = np.exp(u)
            r = (A @ w - T) / S
            if i % max(steps // 12, 1) == 1 or i == steps:
                path.append(float((np.minimum(np.abs(r), CAP) * c).sum()))
            s = np.where(np.abs(r) <= CAP, np.sign(r), 0).astype(np.float32)
            g = At @ (s * c / S)
            g = g * w if recipe else (g - (g @ w) / one) * w
            m = np.float32(0.9) * m + np.float32(0.1) * g
            v = np.float32(0.999) * v + np.float32(0.001) * g * g
            u = u - np.float32(0.02) * (m / np.float32(1 - 0.9**i)) / (np.sqrt(v / np.float32(1 - 0.999**i)) + np.float32(1e-8))
            u = np.minimum(u, top)
            for _ in range(1 if recipe else 3):
                u = np.minimum(u + np.float32(np.log(total / np.exp(u).sum(dtype=np.float64))), top)
        w = np.minimum(np.exp(u.astype(float)), self.cap * w0)
        for _ in range(50):
            d = total / w.sum()
            w = np.minimum(w * d, self.cap * w0)
            if abs(d - 1) < 1e-9:
                break
        if inside is not None:
            whole = np.zeros(len(self.w0))
            whole[inside] = w
            w = whole
        return w, path


FIX = ["a", "a!split", "-eitctable"]


def plan_of(part):
    """The solves of one part: (version of the list, start or draw, steps)."""
    top = ["SNAP", "MED", "SSA", "TANF", "ACA", "EITC", "CTC", "TAX", "RET", "PPL", "WAGE", "INC", "DED", "OTH"]
    out = ["-" + x for x in ["POP"] + top] + ["-KID", "-BEN", "-irs", "-CTC_EITC", "-CTC_EITC_POP", "-CTC_popkids", "-snappeople", "-snapusd", "-snaphomes", "-snappeople_snapusd"]
    small = ["creditusd", "creditcount", "ctcusd", "actcusd", "ctccount", "actccount", "eitckids", "eitcnone", "eitctable", "eitcstate", "eitcusd", "eitccount", "popkids", "popold", "medicaid", "chip", "oasdi", "ssi", "agi", "bandcount", "agiusd", "taxable", "taxpaid", "wageusd", "wagecount", "incss", "incunemp", "incwealth", "incretire", "incbusiness", "RET_PPL"]
    add = ["+"] + ["+" + x for x in top] + ["+CTC_EITC", "+KID", "+BEN", "+CTC_EITC_RET_PPL", "+TAX_WAGE_INC"]
    if part == "pt":
        return [(x, "s0", 40) for x in TESTS] + [(x, "h1", 40) for x in AGAIN]
    if part == "pq":
        return [(x, "s0", 5000) for x in ["a", "a!low", "a!split", "+TAX", "+TAX!low", "a!low,split", "-RET!low", "-CTC!low"]]
    if part == "pl1":
        return [(x, "s0", 16000) for x in TESTS] + [(x, f"h{i}", 12000) for i in range(1, 11) for x in AGAIN]
    if part == "p0":
        return [("a", "s0", 0)] + [(x, "s0", 6000) for x in ["a"] + out + add]
    if part == "p1":
        return [(x, "s0", 16000) for x in ["a"] + out + add + ["-" + x for x in small]]
    if part[:2] == "pf":
        return [(x, "s0", 16000) for x in FIX] + [(x, f"h{i}", 12000) for i in range(1, 11) for x in FIX]
    k = int(part[2:])
    return [(x, f"h{i}", 12000) for i in range(5 * k - 4, 5 * k + 1) for x in ["a"] + out[:16] + ["-snappeople", "-snapusd"] + add[:15]]


def one_fit(k):
    fit, plan, good, marks, families, draws, source, block = STATE
    arm, start, steps = plan[k]
    t = time.time()
    if t - T0 > LIMIT:
        return None
    version, _, how = arm.partition("!")
    lows = np.array([m == ["LOW"] for m in marks])
    pair = np.array([m == ["PAIR"] for m in marks])
    on = np.flatnonzero(good & ((np.array(kept(marks, version)) & ~lows & ~pair) | (lows & ("low" in how)) | (pair & ("b4" in how))))
    if how:
        T, C = changed_targets(NAMES, fit.T, fit.C, how)
        fit = Fit(fit.M, T, C, np.where(T == fit.T, fit.S, np.maximum(np.abs(T), 1)), fit.w0, fit.cap)
    inside = None if start == "s0" else np.flatnonzero(draws[int(start[1:])][source])
    w, path = fit(on, inside, steps or 1500, steps == 0)
    return f"{arm} {start} {steps}", judge(w, on, fit) | {"rows": len(on), "path": path, "seconds": time.time() - t}


def judge(w, on, fit=None):
    own, plan, good, marks, families, draws, source, block = STATE
    fit = fit or own
    e = fit.M @ w
    err = np.minimum(np.abs(e - fit.T) / fit.S, CAP)
    lost = lambda m: float((err * fit.C)[m].sum() / fit.C[m].sum())
    return {"loss kept": lost(on), "loss all": lost(good), "within 10%": float((err[on] <= 0.1).mean()), "by family": {f: lost(m) for f, m in families.items()}, "ess": float(w.sum() ** 2 / (w @ w)), "sum": float(w.sum()), "sums": [float(f"{x:.7g}") for x in block @ w], "estimates": e.astype(np.float32)}


def main(part, out):
    global STATE, NAMES
    disk = room()
    share = 0.02 if part == "pt" else 1.0
    say(part, shutil.disk_usage(disk).free // 10**9)
    fetch(HUB + NAT + "calibration_diagnostics.json", "diag.json")
    subprocess.run([sys.executable, sys.argv[0], "prepare", str(disk), str(share)], check=True)
    z = np.load("w.npz")
    w0, w1, n = z["w0"], z["w1"], int(z["n"])
    with mp.get_context("fork").Pool(3, maxtasksperchild=1) as pl:
        for i, x in enumerate(pl.imap_unordered(chunk, [(j, disk) for j in range(n)])):
            if isinstance(x, str):
                say("failed", x[-1500:])
                pl.terminate()
                sys.exit(3)
            say("part", i + 1, "of", n)
    A = sparse.hstack([sparse.load_npz(f"A{j}.npz") for j in range(n)]).tocsr()
    parts = [np.load(f"s{j}.npz") for j in range(n)]
    columns = [str(x) for x in parts[0]["names"]]
    if any([str(x) for x in q["names"]] != columns for q in parts):
        raise ValueError("columns differ")
    block = np.concatenate([q["block"] for q in parts], axis=1).astype(np.float64)
    L = targets()
    T, C, S = (np.array([t[k] for t in L], float) for k in ("target", "share", "scale"))
    start, final = (np.array([t[k] for t in L], float) for k in ("start", "final"))
    good = np.diff(A.indptr) > 0
    gap = lambda w, known: np.abs(A @ w - known)[good] / np.maximum(np.abs(known[good]), 1)
    res = {"part": part, "homes": len(w0), "rows": [len(L), int(good.sum()), float(C[good].sum())], "gate": [float(gap(w0, start).max()), float(gap(w1, final).max()), int((gap(w1, final) > 1e-3).sum())], "columns": columns, "solves": {}}
    say("gate", res["rows"], res["gate"])
    extra = block[[columns.index(f"filed {i}") for i in range(6)]]
    A = sparse.vstack([A, sparse.csr_matrix(extra.astype(np.float32))]).tocsr()
    like = next(t["share"] for t in L if t["name"].endswith("return_count") and "state" not in t["name"] and "agi" not in t["name"].split(".")[-2])
    T, C, S, good = np.append(T, LOW), np.append(C, np.full(6, like)), np.append(S, LOW), np.append(good, np.full(6, True))
    res["low rows"] = {"target": LOW, "start": (extra @ w0).tolist(), "public": (extra @ w1).tolist(), "weight": float(like)}
    say("low rows", res["low rows"], [t["name"] for t in L if t["share"] == like][:3])
    two = block[[columns.index(f"k|couple|{i}") for i in range(2)]]
    A = sparse.vstack([A, sparse.csr_matrix(two.astype(np.float32))]).tocsr()
    level = two @ w0 / (two @ w0).sum() * (two @ w1).sum()
    T, C, S, good = np.append(T, level), np.append(C, np.full(2, like)), np.append(S, level), np.append(good, np.full(2, True))
    res["pair rows"] = {"target": level.tolist(), "start": (two @ w0).tolist(), "public": (two @ w1).tolist()}
    NAMES = names = [t["name"] for t in L] + [f"low.{i}" for i in range(6)] + ["pair.0", "pair.1"]
    marks = [["LOW"] if x.startswith("low.") else ["PAIR"] if x.startswith("pair.") else tags(x) for x in names]
    families = {f: good & np.array([f == t[0] for t in marks]) for f in FAMILIES + ("LOW", "PAIR")}
    families = {f: m for f, m in families.items() if m.any()}
    res["families"] = {f: [int(m.sum()), float(C[m].sum())] for f, m in families.items()}
    source = z["source"]
    draws = {i: np.random.default_rng(3000 + i).random(int(source.max()) + 1) < 0.8 for i in range(1, 11)}
    plan = plan_of(part)
    STATE = (Fit(A, T, C, S, w0), plan, good, marks, families, draws, source, block)
    estimates = {}

    def save():
        (out / f"out-{part}.json").write_text(json.dumps(res))

    for k, w in [("start", w0), ("public", w1)] + [(f"start h{i}", np.where(draws[i][source], w0, 0) * (w0.sum() / w0[draws[i][source]].sum())) for i in draws]:
        r = judge(w, np.flatnonzero(good & np.array([not x.startswith(("low.", "pair.")) for x in names])))
        estimates[k] = r.pop("estimates")
        res["solves"][k] = r
    save()
    gc.collect()
    say("solves", len(plan), A.nnz)
    with mp.get_context("fork").Pool(4) as pl:
        for got in pl.imap(one_fit, range(len(plan))):
            if got is None:
                say("no time for the rest")
                break
            k, r = got
            estimates[k] = r.pop("estimates")
            res["solves"][k] = r
            say(k, {a: round(b, 5) for a, b in r.items() if isinstance(b, float)})
            save()
    save()
    if part[:2] != "ph":
        np.savez_compressed(out / f"estimates-{part}.npz", names=np.array(names), target=T, weight=C, good=good, **estimates)
    say("end")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]), float(sys.argv[3]))
    else:
        main(sys.argv[1], Path(sys.argv[2]))

"""Count who holds each stored column of a public US file, next to the Census person and household files. usage: score.py <part> <output folder>"""

import gc
import hashlib
import json
import os
import resource
import sys
import time
import traceback
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
N = "releases/microcosm-us-2024-national/"
FILES = {
    "ps": (N + "populace-us-2024-spm-20260915/populace_us_2024.h5", "0ff35303e4e5c10bf1cfb2da8f65c83d7dfa9ab3", "6496cc4393d4"),
    "pn": (N + "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "2155df16b8cae2c30b30000355835a3a2d2c2a19", "23f749c8"),
    "pf": (N + "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", "5d986da457223e7546cdee72e6d53ebf2aba4167", ""),
}
PINS = {
    2022: ("2023/march/asecpub23csv.zip", "d2e000250782adfbdd7f29c82b66d866591a30f0d330496698ec19f9c784ce11", "23.csv"),
    2023: ("2024/march/asecpub24csv.zip", "cdb39cdac34bef99dd0940ab28e306f692404c2eea44d85dfd634214872a0a09", "24.csv"),
    2024: ("2025/march/asecpub25csv.zip", "318845a2b5e0034eb2973898de1738f4df0025727de38499e7669cb9c0deef0b", "25.csv"),
    2025: ("2026/march/asecpub26csv.zip", "fe819d0d2fc4470c282e76c247b8aa8b6054811619730307e9f2fe6186707d93", "26.csv"),
}
PAIRS = {
    "wages": (["WSAL_VAL"], ["employment_income_before_lsr"]),
    "self employment": (["SEMP_VAL"], ["self_employment_income_before_lsr", "sstb_self_employment_income_before_lsr"]),
    "farm": (["FRSE_VAL"], ["farm_operations_income"]),
    "rent": (["RNT_VAL"], ["rental_income"]),
    "interest, taxable": (["INT_VAL"], ["taxable_interest_income"]),
    "interest, both": (["INT_VAL"], ["taxable_interest_income", "tax_exempt_interest_income"]),
    "dividends": (["DIV_VAL"], ["qualified_dividend_income", "non_qualified_dividend_income"]),
    "gains": (["CAP_VAL"], ["long_term_capital_gains_before_response", "short_term_capital_gains"]),
    "unemployment": (["UC_VAL"], ["unemployment_compensation"]),
    "workers compensation": (["WC_VAL"], ["workers_compensation"]),
    "veterans": (["VET_VAL"], ["veterans_benefits"]),
    "social security": (["SS_VAL"], ["social_security_retirement", "social_security_disability", "social_security_survivors", "social_security_dependents"]),
    "pensions": (["PNSN_VAL", "ANN_VAL"], ["taxable_private_pension_income", "tax_exempt_private_pension_income", "taxable_public_pension_income", "tax_exempt_public_pension_income"]),
    "accounts": (["DST_VAL1", "DST_VAL2", "DST_VAL1_YNG", "DST_VAL2_YNG"], ["taxable_ira_distributions", "tax_exempt_ira_distributions", "taxable_401k_distributions", "taxable_403b_distributions", "keogh_distributions", "taxable_sep_distributions"]),
    "disability": (["DIS_VAL1", "DIS_VAL2"], ["disability_benefits"]),
    "child support received": (["CSP_VAL"], ["child_support_received"]),
    "child support paid": (["CHSP_VAL"], ["child_support_expense"]),
    "education": (["ED_VAL"], ["educational_assistance"]),
    "other income": (["OI_VAL"], ["miscellaneous_income", "strike_benefits", "alimony_income"]),
    "contributions": (["RETCB_VAL"], ["traditional_401k_contributions_desired", "roth_401k_contributions_desired", "traditional_ira_contributions_desired", "roth_ira_contributions_desired", "self_employed_pension_contributions_desired"]),
    "premiums": (["PHIP_VAL"], ["health_insurance_premiums_without_medicare_part_b"]),
    "medical": (["PMED_VAL"], ["other_medical_expenses"]),
    "counter": (["POTC_VAL"], ["over_the_counter_health_expenses"]),
    "weeks looking": (["LKWEEKS"], ["weeks_unemployed"]),
    "hours": (["HRSWK"], ["weekly_hours_worked_before_lsr"]),
}
UNIT_PAIRS = {"childcare": ("SPM_CHILDCAREXPNS", "spm_unit_pre_subsidy_childcare_expenses"), "energy": ("SPM_ENGVAL", "spm_unit_energy_subsidy")}


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:6.0f}s {peak:5.1f}G]", *words, flush=True)


def archive(year):
    place, want, _ = PINS[year]
    z = Path.cwd() / Path(place).name
    ask = urllib.request.Request("https://www2.census.gov/programs-surveys/cps/datasets/" + place, headers={"User-Agent": "research-client"})
    for turn in range(3):
        try:
            with urllib.request.urlopen(ask, timeout=300) as r, open(z, "wb") as f:
                while block := r.read(1 << 22):
                    f.write(block)
            break
        except OSError:
            if turn == 2:
                raise
            time.sleep(60)
    if hashlib.sha256(z.read_bytes()).hexdigest() != want:
        raise ValueError(f"{year}: unexpected archive")
    return z


def member(z, stem, year, **k):
    with zipfile.ZipFile(z) as a:
        inside = [n for n in a.namelist() if Path(n).name.lower() == stem + PINS[year][2]][0]
        with a.open(inside) as f:
            return pd.read_csv(f, low_memory=False, **k)


def text(s):
    return s.map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).str.strip()


def fetch(part):
    from huggingface_hub import hf_hub_download

    name, revision, want = FILES[part]
    path = hf_hub_download("policyengine/populace-us", name, repo_type="dataset", revision=revision)
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if not sha.startswith(want):
        raise ValueError("unexpected file")
    return path, sha


def groups(keys):
    u, i = np.unique(keys, return_inverse=True)
    first = np.zeros(len(u), int)
    first[i[::-1]] = np.arange(len(i))[::-1]
    return u, i, first


def main(part, folder):
    path, sha = fetch(part)
    out = {"file": FILES[part][0], "sha256": sha, "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "run": os.environ.get("GITHUB_RUN_ID")}
    with pd.HDFStore(path, "r") as s:
        out["tables"] = s.keys()
        t = {k.strip("/"): s[k] for k in s.keys() if k.strip("/") in ("person", "household", "tax_unit", "spm_unit")}
    p, h = t["person"].reset_index(drop=True), t["household"].reset_index(drop=True)
    say("read", {k: v.shape for k, v in t.items()})
    ho = pd.Index(h["household_id"])
    ph = ho.get_indexer(p["person_household_id"])
    chan = text(h["household_support_channel"]).to_numpy() if "household_support_channel" in h else None
    if chan is None:
        chan = np.full(len(h), "", object)
        chan[ph] = text(p["person_support_channel"]).to_numpy()
    clone = h["household_support_clone_index"].to_numpy() if "household_support_clone_index" in h else np.where(chan == "asec", 0, 1)
    half = np.where(chan == "asec", 0, np.where(clone >= 2, 2, 1))
    out["channels"] = {str(k): int(v) for k, v in pd.Series(chan).value_counts().items()}
    w1 = h["household_weight"].to_numpy(float)
    w0 = np.zeros(len(h))
    head = p["is_household_head"].to_numpy(bool) if "is_household_head" in p else np.zeros(len(p), bool)
    if head.any() and "SPM_WEIGHT" in p:
        w0[ph[head]] = p["SPM_WEIGHT"].to_numpy(float)[head] / 100
    w0[half == 2] = 0
    size = np.bincount(ph, minlength=len(h))
    if w0.sum() > 0:
        w0 *= 334.2e6 / (w0 * size).sum()
    tu, ti, tf = groups(p["person_tax_unit_id"].to_numpy())
    su, si, sf = groups(p["person_spm_unit_id"].to_numpy())
    where = {"person": ph, "household": np.arange(len(h)), "tax_unit": None, "spm_unit": None}
    for unit, u, f in (("tax_unit", tu, tf), ("spm_unit", su, sf)):
        if unit in t:
            t[unit] = t[unit].reset_index(drop=True)
            where[unit] = ph[f][np.searchsorted(u, t[unit][f"{unit}_id"].to_numpy())]
    W = {"end": w1, "start": w0}

    def by_half(x, at):
        """dollars, positive dollars, holders and records for each half, at the end and start weights"""
        x = np.nan_to_num(np.asarray(x, float))
        on, r = x != 0, {}
        for name, w in W.items():
            v = w[at]
            r[name] = [np.bincount(half[at], weights=y * v, minlength=3).tolist() for y in (x, np.maximum(x, 0), on)]
        r["records"] = np.bincount(half[at], weights=on, minlength=3).astype(int).tolist()
        return r

    def units(x):
        """tax units and households with any holder, by half, at the end and start weights"""
        on = np.nan_to_num(np.asarray(x, float)) != 0
        a, b = np.bincount(ti, weights=on) > 0, np.bincount(ph, weights=on, minlength=len(h)) > 0
        th = ph[tf]
        return {name: [np.bincount(half[th], weights=a * w[th], minlength=3).tolist(), np.bincount(half, weights=b * w, minlength=3).tolist()] for name, w in W.items()}

    ones = {"person": np.ones(len(p)), "household": np.ones(len(h)), "tax_unit": np.ones(len(tu)), "spm_unit": np.ones(len(su))}
    at_of = {"person": ph, "household": np.arange(len(h)), "tax_unit": ph[tf], "spm_unit": ph[sf]}
    out["base"] = {k: by_half(v, at_of[k]) for k, v in ones.items()}
    out["columns"] = {}
    for unit, table in t.items():
        for c in table.columns:
            if table[c].dtype.kind not in "fiub" or c.endswith("_id") or c in ("index",):
                continue
            row = by_half(table[c], where[unit])
            if unit == "person":
                row["units"] = units(table[c])
            out["columns"][f"{unit}.{c}"] = row
    say("columns", len(out["columns"]))
    (folder / f"{part}.json").write_text(json.dumps(out))

    # who should hold it: the share of each group that does, by half
    g = lambda c: np.nan_to_num(p[c].to_numpy(float)) if c in p else np.zeros(len(p))
    in_home = lambda x: np.bincount(ph, weights=x, minlength=len(h)) > 0
    from_unit = lambda c: (np.nan_to_num(t["tax_unit"].set_index("tax_unit_id")[c].reindex(p["person_tax_unit_id"]).to_numpy(float)) if "tax_unit" in t and c in t["tax_unit"] else np.zeros(len(p)))
    ten = np.zeros(len(h), int)
    ten[ph] = g("SPM_TENMORTSTATUS").astype(int)
    if head.any():
        ten[ph[head]] = g("SPM_TENMORTSTATUS").astype(int)[head]
    out["homes"] = {}
    for c, x in {"home_mortgage_interest": g("home_mortgage_interest"), "first_home_mortgage_balance": from_unit("first_home_mortgage_balance"), "real_estate_taxes": g("real_estate_taxes"), "pre_subsidy_rent": g("pre_subsidy_rent"), "charitable": g("charitable_cash_donations") + g("charitable_non_cash_donations")}.items():
        on = in_home(x != 0)
        out["homes"][c] = {name: {int(k): [[float(w[(half == a) & (ten == k)].sum()), float(w[(half == a) & (ten == k) & on].sum())] for a in range(3)] for k in range(4)} for name, w in W.items()}
    age = g("age")
    occ = g("PEIOOCC").astype(int)
    kinds = {
        "all": np.ones(len(p), bool), "under 18": age < 18, "18 to 64": (age >= 18) & (age < 65), "65 and over": age >= 65,
        "student": g("is_full_time_college_student") > 0, "student debt": g("federal_student_loan_balance") > 0, "parent debt": g("federal_parent_plus_loan_balance") > 0,
        "teacher K-12": np.isin(occ, [2300, 2310, 2320, 2330]), "aide": np.isin(occ, [2540, 2545]), "told interest": g("INT_VAL") > 0, "told self employment": g("SEMP_VAL") != 0,
        "told farm": g("FRSE_VAL") != 0, "told rent": g("RNT_VAL") != 0, "told dividends": g("DIV_VAL") > 0, "age 3 to 5": (age >= 3) & (age <= 5), "marketplace": g("has_marketplace_health_coverage_at_interview") > 0,
        "group policy holder": g("NOW_OWNGRP") == 1, "wages": g("employment_income_before_lsr") > 0,
    }
    wanted = [c for c in p.columns if c == c.lower() and p[c].dtype.kind in "fiub" and not c.endswith("_id")]
    ph_w, hp = w1[ph], half[ph]
    out["kinds"] = {k: np.bincount(hp[m], weights=ph_w[m], minlength=3).tolist() for k, m in kinds.items()}
    out["holders"] = {}
    for c in wanted:
        on = g(c) != 0
        out["holders"][c] = {k: np.bincount(hp[m & on], weights=ph_w[m & on], minlength=3).tolist() for k, m in kinds.items()}
    # the same in tax units: any filer or dependent in the kind, any holder
    tw, tk = w1[ph[tf]], half[ph[tf]]
    out["unit_kinds"], out["unit_holders"] = {}, {}
    any_ = {k: np.bincount(ti, weights=m) > 0 for k, m in kinds.items()}
    out["unit_kinds"] = {k: np.bincount(tk[m], weights=tw[m], minlength=3).tolist() for k, m in any_.items()}
    for c in ("student_loan_interest", "qualified_tuition_expenses", "educator_expense", "tax_exempt_interest_income", "sstb_self_employment_income_before_lsr", "child_support_expense", "takes_up_head_start_if_eligible", "charitable_cash_donations", "salt_refund_income"):
        on = np.bincount(ti, weights=g(c) != 0) > 0
        out["unit_holders"][c] = {k: np.bincount(tk[m & on], weights=tw[m & on], minlength=3).tolist() for k, m in any_.items()}
    aca = from_unit("takes_up_aca_if_eligible") != 0
    out["holders"]["takes_up_aca_if_eligible"] = {k: np.bincount(hp[m & aca], weights=ph_w[m & aca], minlength=3).tolist() for k, m in kinds.items()}
    (folder / f"{part}.json").write_text(json.dumps(out))
    say("groups")

    # what people told the survey against what is stored, record by record
    out["told"] = {}
    for name, (told, kept) in PAIRS.items():
        a, b = sum(np.maximum(g(c), 0) if c == "LKWEEKS" else g(c) for c in told), sum(g(c) for c in kept)
        same = np.abs(a - b) < 1
        r = {"told columns": [c for c in told if c in p], "kept columns": [c for c in kept if c in p]}
        for k in range(3):
            m = hp == k
            v = ph_w[m]
            x, y, z = a[m], b[m], same[m]
            r[k] = {"told": float((x * v).sum()), "kept": float((y * v).sum()), "tellers": float(v[x != 0].sum()), "keepers": float(v[y != 0].sum()), "tellers kept to the dollar": float(v[(x != 0) & z].sum()), "tellers with nothing": float(v[(x != 0) & (y == 0)].sum()), "keepers who told nothing": float(v[(x == 0) & (y != 0)].sum())}
        out["told"][name] = r
    for name, (told, kept) in UNIT_PAIRS.items():
        if "spm_unit" not in t or kept not in t["spm_unit"] or told not in p:
            continue
        a = g(told)[sf]
        b = np.nan_to_num(t["spm_unit"].set_index("spm_unit_id")[kept].reindex(su).to_numpy(float))
        v, k3 = w1[ph[sf]], half[ph[sf]]
        out["told"][name] = {k: {"told": float((a * v)[k3 == k].sum()), "kept": float((b * v)[k3 == k].sum()), "tellers": float(v[(k3 == k) & (a != 0)].sum()), "keepers": float(v[(k3 == k) & (b != 0)].sum()), "tellers kept to the dollar": float(v[(k3 == k) & (a != 0) & (np.abs(a - b) < 1)].sum())} for k in range(3)}
    (folder / f"{part}.json").write_text(json.dumps(out))
    say("told")

    # every amount in Census's own person and household files, on the survey half at the file's weights
    key, year = text(p["PERIDNUM"]).to_numpy(), p["source_year"].to_numpy(int)
    del t
    gc.collect()
    first = np.zeros(len(p), bool)
    first[sf] = True
    out["census"] = {}
    for y in sorted(set(year)):
        z = archive(int(y))
        c = member(z, "pppub", int(y), dtype={"PERIDNUM": str}).drop_duplicates("PERIDNUM")
        at = pd.Index(c["PERIDNUM"].str.strip()).get_indexer(key)
        mine = (year == y) & (at >= 0) & (hp == 0)
        c = c.select_dtypes("number")
        seq = np.where(at >= 0, c["PH_SEQ"].to_numpy(int)[at], -1)
        r = {"matched": float(ph_w[mine].sum()), "of": float(ph_w[(year == y) & (hp == 0)].sum()), "person": {}, "home": {}}
        for n in c.columns:
            x = np.nan_to_num(c[n].to_numpy(float))
            if n.endswith(("WGT", "WT", "ID", "SEQ", "OCC", "IND")) or np.abs(x).max() < 1000:
                continue
            m = mine & (first if n.startswith("SPM_") else True)
            d = x[at[m]]
            r["person"][n] = [float((d * ph_w[m]).sum()), float(ph_w[m][d != 0].sum())]
        del c
        gc.collect()
        c = member(z, "hhpub", int(y))
        at = pd.Index(c["H_SEQ"].to_numpy(int)).get_indexer(seq)
        mine = (year == y) & (at >= 0) & (hp == 0) & head
        c = c.select_dtypes("number")
        for n in c.columns:
            x = np.nan_to_num(c[n].to_numpy(float))
            if n in ("HPRES_MORT", "H_TENURE", "HUNITS"):
                d = x[at[mine]]
                r["home"][n] = {int(k): float(ph_w[mine][d == k].sum()) for k in sorted(set(d.astype(int)))}
            elif not n.endswith(("WGT", "WT", "ID", "SEQ")) and np.abs(x).max() >= 1000:
                d = x[at[mine]]
                r["home"][n] = [float((d * ph_w[mine]).sum()), float(ph_w[mine][d != 0].sum())]
        z.unlink()
        out["census"][int(y)] = r
        (folder / f"{part}.json").write_text(json.dumps(out))
        say("census", y, r["matched"], r["of"])
    say("done")


if __name__ == "__main__":
    where_to = Path(sys.argv[2])
    try:
        main(sys.argv[1], where_to)
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)

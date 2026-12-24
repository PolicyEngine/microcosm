"""Read a public US file and describe its columns. usage: score.py <part> <output folder>"""

import hashlib
import json
import os
import resource
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://huggingface.co/datasets/policyengine/populace-us/resolve/"
NAT = "releases/microcosm-us-2024-national/"
FILES = {
    "S": (
        BASE + "0ff35303e4e5c10bf1cfb2da8f65c83d7dfa9ab3/" + NAT + "populace-us-2024-spm-20260915/populace_us_2024.h5",
        "6496cc4393d4d3c6574f76eca231de5898c803b9067645591fd5c4d3e65aee84",
    ),
    "N": (
        BASE + "2155df16b8cae2c30b30000355835a3a2d2c2a19/" + NAT
        + "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5",
        "23f749c812fca2c4674a51ec82d9e03c223816d26f72f3617f3856d602647f08",
    ),
}
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
T0 = time.time()


def say(*a):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"[{time.time() - T0:7.0f}s peak {peak:5.1f}G]", *a, flush=True)


def fetch(key):
    url, want = FILES[key]
    path = Path(f"{key}.h5")
    urllib.request.urlretrieve(url, path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    assert h.hexdigest() == want, "checksum"
    say("fetched", key, path.stat().st_size)
    return path


def series_table(system, paths):
    from policyengine_us.data import economic_assumptions as ea

    find = getattr(ea, "_resolve_uprating_parameter", ea._resolve_parameter)
    out = {}
    for p in sorted(paths):
        node = find(system.parameters, p)
        if node is None:
            out[p] = None
            continue
        entries = {v.instant_str: v.value for v in node.values_list}
        out[p] = {
            "jan1": {y: node(f"{y}-01-01") for y in range(2021, 2027)},
            "dated": {k: v for k, v in sorted(entries.items()) if "2019" <= k < "2027"},
        }
    return out


def describe(key, out):
    path = fetch(key)
    with pd.HDFStore(path, "r") as s:
        print("keys", s.keys())
        t = {k.strip("/"): s[k] for k in s.keys() if k.strip("/") in GROUPS + ("person",)}
    say("read", {k: v.shape for k, v in t.items()})
    from policyengine_us.data import economic_assumptions as ea
    from policyengine_us.system import system

    p = t["person"]
    hh = t["household"].set_index("household_id")
    w = p["person_household_id"].map(hh["household_weight"]).to_numpy(float)
    support = [c for f in t.values() for c in f.columns if "support" in c or "source" in c or "clone" in c or "spine" in c]
    print("support columns", support)
    for c in support:
        for e, f in t.items():
            if c in f and f[c].nunique() < 12:
                print(" ", e, c, f[c].value_counts().to_dict())
    year = p["source_year"].to_numpy(int)
    chan = p["person_support_channel"].map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).to_numpy()
    print("rows", pd.crosstab(chan, year).to_string())
    print("weight", pd.Series(w).groupby([chan, year]).sum().to_string())
    # First member stands for a unit.
    first = {}
    for g in GROUPS:
        link = f"person_{g}_id"
        ids = p[link].to_numpy()
        u, at = np.unique(ids, return_index=True)
        tid = t[g][f"{g}_id"].to_numpy()
        first[g] = at[np.searchsorted(u, tid)]
        yy = pd.Series(year).groupby(ids).nunique()
        print(g, "units with more than one record year", int((yy > 1).sum()))
    # Same record on the other half.
    hsrc = p["person_household_id"].map(hh["household_source_id"]) if "household_source_id" in hh else p["source_household_id"]
    who = p["source_person_id"] if "source_person_id" in p else p["person_source_id"]
    ident = pd.DataFrame({"y": year, "h": hsrc.to_numpy(), "p": who.astype(str).to_numpy()})
    base = chan == "asec"
    ident["row"] = np.arange(len(p))
    b = ident[base].drop_duplicates(["y", "h", "p"], keep=False)
    parent = ident.merge(b.rename(columns={"row": "parent"}), on=["y", "h", "p"], how="left")["parent"].to_numpy()
    has = ~base & ~np.isnan(parent)
    print("copy rows", int((~base).sum()), "with a parent", int(has.sum()))
    par = np.where(np.isnan(parent), 0, parent).astype(int)
    raw = [c for c in p.columns if (c.endswith("_VAL") or c.startswith("SPM_") or c.endswith("VAL1") or c.endswith("VAL2") or c in ("PMED_VAL", "PHIP_VAL", "HRSWK")) and pd.api.types.is_numeric_dtype(p[c].dtype)]
    print("raw", raw)
    rows, paths = [], set()
    for e, f in t.items():
        at = np.arange(len(p)) if e == "person" else first[e]
        ww, yy, bb, hh_, pp = w[at], year[at], base[at], has[at], par[at]
        # For a unit, the parent is the unit of its first member's parent.
        if e == "person":
            pos = pp
        else:
            ids = f[f"{e}_id"].to_numpy()
            o = np.argsort(ids)
            pos = o[np.searchsorted(ids[o], p[f"person_{e}_id"].to_numpy()[pp])]
        for c in f.columns:
            if f[c].dtype == bool or not pd.api.types.is_numeric_dtype(f[c].dtype):
                continue
            x = np.nan_to_num(f[c].to_numpy(float))
            nz = x != 0
            if nz.sum() == 0:
                rows.append({"entity": e, "column": c, "empty": True})
                continue
            known = c in system.variables
            series = ea.MICRODATA_UPRATING_OVERRIDES.get(c) or (getattr(system.variables[c], "uprating", None) if known else None)
            if series:
                paths.add(series)
            r = {"entity": e, "column": c, "known": known, "series": series, "dtype": str(f[c].dtype), "distinct": int(min(len(np.unique(x[:200000])), 9999)), "negative": bool((x < 0).any())}
            if known:
                v = system.variables[c]
                r["unit"], r["label"], r["type"] = str(v.unit), str(v.label), v.value_type.__name__
                r["formula"] = bool(v.formulas)
            for half, m in (("survey", bb), ("copy", ~bb)):
                for y in np.unique(yy):
                    k = m & (yy == y)
                    kn = k & nz
                    W = ww[k].sum()
                    r[f"{half}{y}"] = [int(kn.sum()), float(ww[kn].sum() / W) if W else None, float((ww[kn] * x[kn]).sum() / ww[kn].sum()) if ww[kn].sum() else None]
            k = hh_ & nz
            if k.sum():
                q = x[pos]
                r["copy_n"] = int(k.sum())
                r["copy_equal"] = float((x[k] == q[k]).mean())
                with np.errstate(all="ignore"):
                    r["copy_within10"] = float((np.abs(x[k] / q[k] - 1) < 0.1).mean())
            if e == "person" and c not in raw:
                k = bb & nz
                if k.sum():
                    best = []
                    for z in raw:
                        q = p[z].to_numpy(float)
                        best.append((float((np.abs(x[k] - q[k]) < 0.51).mean()), z))
                    r["raw_match"] = sorted(best, reverse=True)[:3]
                k = ~bb & nz
                if k.sum():
                    best = []
                    for z in raw:
                        q = p[z].to_numpy(float)
                        with np.errstate(all="ignore"):
                            best.append((float((np.abs(x[k] / q[k] - 1) < 0.1).mean()), z))
                    r["raw_match_copy"] = sorted(best, reverse=True)[:3]
                    dep = ~bb & nz & p["is_tax_unit_dependent"].to_numpy(bool) if "is_tax_unit_dependent" in p else k
                    r["copy_dependent_share"] = float(dep.sum() / k.sum())
            rows.append(r)
    say("described", len(rows))
    pairs = {
        "employment_income_before_lsr": "WSAL_VAL", "self_employment_income_before_lsr": "SEMP_VAL", "taxable_interest_income": "INT_VAL",
        "tax_exempt_interest_income": "INT_VAL", "qualified_dividend_income": "DIV_VAL", "non_qualified_dividend_income": "DIV_VAL",
        "long_term_capital_gains_before_response": "CAP_VAL", "short_term_capital_gains": "CAP_VAL", "schedule_d_capital_gain_distributions": "CAP_VAL",
        "non_sch_d_capital_gains": "CAP_VAL", "taxable_private_pension_income": "PNSN_VAL+ANN_VAL", "tax_exempt_private_pension_income": "PNSN_VAL+ANN_VAL",
        "taxable_public_pension_income": "PNSN_VAL+ANN_VAL", "tax_exempt_public_pension_income": "PNSN_VAL+ANN_VAL",
        "health_insurance_premiums": "PHIP_VAL", "health_insurance_premiums_without_medicare_part_b": "PHIP_VAL", "other_health_insurance_premiums": "PHIP_VAL",
        "rental_income": "RNT_VAL", "farm_operations_income": "FRSE_VAL", "alimony_income": "OI_VAL", "miscellaneous_income": "OI_VAL",
        "fsla_overtime_premium": "WSAL_VAL", "tip_income": "WSAL_VAL", "educational_assistance": "ED_VAL", "spm_unit_pre_subsidy_childcare_expenses": "SPM_CHILDCAREXPNS",
        "spm_unit_energy_subsidy": "SPM_ENGVAL", "child_support_received": "CSP_VAL", "child_support_expense": "CHSP_VAL", "workers_compensation": "WC_VAL",
        "disability_benefits": "DIS_VAL1+DIS_VAL2", "veterans_benefits": "VET_VAL", "unemployment_compensation": "UC_VAL", "strike_benefits": "OI_VAL",
        "employment_income_last_year": "WSAL_VAL", "self_employment_income_last_year": "SEMP_VAL", "other_medical_expenses": "PMED_VAL",
        "over_the_counter_health_expenses": "POTC_VAL", "survivor_benefits": "SUR_VAL1+SUR_VAL2", "financial_assistance": "FIN_VAL",
        "employer_sponsored_insurance_premiums": "PHIP_VAL", "partnership_income": "SEMP_VAL", "s_corp_income": "SEMP_VAL", "estate_income": "RNT_VAL",
    }
    for c in p.columns:
        if c.startswith("social_security"):
            pairs[c] = "SS_VAL"
        elif c.endswith("_distributions") and c not in pairs:
            pairs[c] = "DST_VAL1+DST_VAL2"
        elif c.endswith("_contributions_desired"):
            pairs[c] = "RETCB_VAL"
    ratios = []
    for c, z in pairs.items():
        e = next((e for e, f in t.items() if c in f and pd.api.types.is_numeric_dtype(f[c].dtype)), None)
        have = [q for q in z.split("+") if q in p]
        if e is None or not have:
            ratios.append({"column": c, "raw": z, "missing": True})
            continue
        at = np.arange(len(p)) if e == "person" else first[e]
        q = sum(np.nan_to_num(p[k].to_numpy(float)) for k in have)[at]
        x = np.nan_to_num(t[e][c].to_numpy(float))
        for half, m in (("survey", base[at]), ("copy", ~base[at])):
            for y in np.unique(year):
                k = m & (year[at] == y) & (x != 0)
                j = k & (q != 0)
                r = x[j] / q[j]
                if k.sum():
                    mid = float(np.median(r)) if len(r) else None
                    ratios.append({"column": c, "raw": "+".join(have), "half": half, "year": int(y), "n": int(k.sum()), "raw_too": float(j.sum() / k.sum()),
                                   "q": [round(float(v), 4) for v in np.quantile(r, [0.05, 0.25, 0.5, 0.75, 0.95])] if len(r) else None,
                                   "near_mid": float((np.abs(r / mid - 1) < 0.01).mean()) if len(r) and mid else None})
    (out / f"ratios-{key}.json").write_text(json.dumps(ratios))
    say("ratios", len(ratios))
    print("not numeric", {e: [c for c in f.columns if f[c].dtype == bool or not pd.api.types.is_numeric_dtype(f[c].dtype)] for e, f in t.items()})
    paths |= set(ea.MICRODATA_UPRATING_OVERRIDES.values()) | {"gov.bls.cpi.cpi_u", "gov.hhs.uprating"}
    cpi = system.parameters.gov.bls.cpi.cpi_u
    info = {
        "columns": rows,
        "series": series_table(system, paths),
        "cpi_mean": {y: float(np.mean([cpi(f"{y}-{m:02d}-01") for m in range(1, 13)])) for y in range(2021, 2027)},
    }
    import spm_calculator

    root = Path(spm_calculator.__file__).parent
    info["line"] = {str(q.relative_to(root)): json.loads(q.read_text()) for q in root.rglob("threshold_series.json")}
    (out / f"columns-{key}.json").write_text(json.dumps(info, default=str))
    return t


def main():
    part, out = sys.argv[1], Path(sys.argv[2])
    key = {"p1": "N", "p4": "N"}.get(part, "S")
    if part in ("p0", "p1"):
        describe(key, out)
        return
    # Timing only: the package's own path on the whole file, nothing kept.
    path = fetch(key)
    from policyengine.core import Simulation
    from policyengine.tax_benefit_models.us.datasets import create_datasets
    import policyengine as pe

    if part == "p2":
        import tables

        with pd.HDFStore(path, "r") as s:
            t = {k: s[k] for k in s.keys()}
        ids = np.sort(t["/household"]["household_id"].to_numpy())
        keep = set(ids[::100])
        p = t["/person"]
        p = p[p["person_household_id"].isin(keep)]
        small = Path("small.h5")
        with pd.HDFStore(small, "w") as s:
            for k, f in t.items():
                e = k.strip("/")
                if e == "person":
                    f = p
                elif e in GROUPS:
                    f = f[f[f"{e}_id"].isin(set(p[f"person_{e}_id"]))]
                s.put(k, f, format="table", data_columns=True)
        del t
        with tables.open_file(str(small), "a") as f:
            tab = f.root.person.table
            col = tab.col("employment_income_before_lsr")
            tab.modify_column(colname="employment_income_before_lsr", column=col)
        path = small
        say("small file", path.stat().st_size, len(p))
    ds = create_datasets([str(path.resolve())], years=[2024, 2026], data_folder="./data", allow_unmanaged=True)
    say("year files", list(ds))
    for k, d in ds.items():
        sim = Simulation(dataset=d, tax_benefit_model_version=pe.us.model)
        sim.run()
        say("ran", k, {e: len(getattr(sim.output_dataset.data, e)) for e in ("person",) + GROUPS})
    print("disk", os.popen("df -h . | tail -1").read())


main()

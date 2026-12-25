"""Second reader: one public file, own code. usage: score.py <part> <output folder>"""

import gc
import hashlib
import json
import os
import sys
import time
import urllib.request
import zipfile
import zlib
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
START = time.time()
REPO, REV = "policyengine/populace-us", "5d986da457223e7546cdee72e6d53ebf2aba4167"
NAME = "releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5"
SHA = "e3d0758ca178"
ZIPS = {
    2023: ("2024/march/asecpub24csv.zip", "cdb39cdac34bef99dd0940ab28e306f692404c2eea44d85dfd634214872a0a09", "pppub24.csv"),
    2024: ("2025/march/asecpub25csv.zip", "318845a2b5e0034eb2973898de1738f4df0025727de38499e7669cb9c0deef0b", "pppub25.csv"),
    2025: ("2026/march/asecpub26csv.zip", "fe819d0d2fc4470c282e76c247b8aa8b6054811619730307e9f2fe6186707d93", "pppub26.csv"),
}
COLS = """PERIDNUM MARSUPWT A_AGE PTOTVAL WSAL_VAL SEMP_VAL FRSE_VAL SS_VAL SSI_VAL PAW_VAL VET_VAL SRVS_VAL SUR_SC1 SUR_SC2 SUR_VAL1 SUR_VAL2
DSAB_VAL DIS_SC1 DIS_SC2 DIS_VAL1 DIS_VAL2 UC_VAL WC_VAL INT_VAL TRDINT_VAL RINT_VAL1 RINT_VAL2 DIV_VAL RNT_VAL PNSN_VAL ANN_VAL DBTN_VAL
DST_SC1 DST_SC2 DST_VAL1 DST_VAL2 DST_SC1_YNG DST_SC2_YNG DST_VAL1_YNG DST_VAL2_YNG ED_VAL CSP_VAL FIN_VAL OI_VAL RESNSS1 RESNSS2
SPM_ID SPM_RESOURCES SPM_POVTHRESHOLD SPM_POOR SPM_TOTVAL SPM_WEIGHT""".split()
KINDS = ["social_security_retirement", "social_security_survivors", "social_security_dependents", "social_security_disability"]
OLD, YOUNG = 53_797_639.0, 13_059_006.0  # SSA Supplement 2025, table 5.J5, 50 states and DC


def note(*w):
    print(f"[{time.time() - START:6.0f}s]", *w, flush=True)


def survey(year):
    keep = Path.cwd() / f"s{year}.pkl"
    if keep.exists():
        return pd.read_pickle(keep)
    place, want, member = ZIPS[year]
    z = Path.cwd() / f"s{year}.zip"
    q = urllib.request.Request("https://www2.census.gov/programs-surveys/cps/datasets/" + place, headers={"User-Agent": "research-client"})
    for t in range(4):
        try:
            with urllib.request.urlopen(q, timeout=300) as r:
                z.write_bytes(r.read())
            break
        except OSError:
            if t == 3:
                raise
            time.sleep(45)
    assert hashlib.sha256(z.read_bytes()).hexdigest() == want
    with zipfile.ZipFile(z) as a:
        inside = next(n for n in a.namelist() if n.endswith(member))
        head = a.open(inside).readline().decode().strip().replace('"', "").split(",")
        t = pd.read_csv(a.open(inside), usecols=[c for c in head if c.upper() in COLS], dtype={"PERIDNUM": str}).rename(columns=str.upper)
    z.unlink()
    note(year, len(t), "absent:", [c for c in COLS if c not in t])
    t.to_pickle(keep)
    return t


def fetch():
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(REPO, NAME, repo_type="dataset", revision=REV)
    sha = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert sha.startswith(SHA), sha
    return p, sha


def told(person):
    """Census's own columns for every person of the file, by merge on number and year."""
    key = pd.DataFrame({"PERIDNUM": [x.decode().strip() if isinstance(x, bytes) else str(x).strip() for x in person["PERIDNUM"]], "yr": person["source_year"].astype(int).to_numpy()})
    parts = []
    for y in sorted(key["yr"].unique()):
        c = survey(int(y)).copy()
        c["yr"] = int(y)
        parts.append(c)
    all_ = pd.concat(parts, ignore_index=True)
    out = key.merge(all_, on=["PERIDNUM", "yr"], how="left", validate="many_to_one", indicator=True)
    assert (out["_merge"] == "both").all()
    out.index = person.index
    return out


def is_copy(person):
    s = person["person_support_channel"].map(lambda x: x.decode() if isinstance(x, bytes) else str(x))
    return (s != "asec").to_numpy()


def bn(x, w):
    x = np.nan_to_num(np.asarray(x, float))
    return [round(float(x @ w) / 1e9, 3), round(float(w[x != 0].sum()) / 1e6, 3)]


def other_codes(t):
    """One item's amounts under codes 6, 7 and 10."""
    return sum(t[f"SUR_VAL{i}"].where(t[f"SUR_SC{i}"].isin([6, 7, 10]), 0).fillna(0) for i in (1, 2)).to_numpy(float)


def amount(t, codes):
    return sum(t[f"SUR_VAL{i}"].where(t[f"SUR_SC{i}"].isin(codes), 0).fillna(0) for i in (1, 2)).to_numpy(float)


def counts(folder):
    out = {}
    for y in ZIPS:
        t = survey(y)
        w = t["MARSUPWT"].to_numpy(float) / 100
        one = sum(t[f"DIS_VAL{i}"].where(t[f"DIS_SC{i}"] == 1, 0).fillna(0) for i in (1, 2)).to_numpy(float)
        x = t["WC_VAL"].to_numpy(float)
        out[y] = {"a": bn(x, w), "b": bn(one, w), "a+b": bn(x + one, w), "dis": bn(t["DSAB_VAL"], w), "dis-b": bn(t["DSAB_VAL"].to_numpy(float) - one, w), "ss": bn(t["SS_VAL"], w), "ss65": bn(t["SS_VAL"].where(t["A_AGE"] >= 65, 0), w)}
    path, sha = fetch()
    with pd.HDFStore(path, "r") as h:
        person, home = h["person"], h["household"].set_index("household_id")["household_weight"]
    w = home.reindex(person["person_household_id"]).to_numpy(float)
    c, t = is_copy(person), told(person)
    K = person[KINDS].fillna(0).to_numpy(float)
    n, a = (K > 0).sum(axis=1), person["age"].to_numpy(float)
    m = lambda g: round(float(w[g].sum()) / 1e6, 3)
    r = {"sha": sha, "all": m(n > 0), "65+": m((n > 0) & (a >= 65)), "under": m((n > 0) & (a < 65)), "people 65+": m(a >= 65), "people": m(a >= 0)}
    for name, g in (("first", ~c), ("second", c)):
        r[name] = {"held": {int(k): m(g & (n == k)) for k in range(1, 5)}, "each": {k: m(g & (K[:, i] > 0)) for i, k in enumerate(KINDS)}, "65+": m(g & (n > 0) & (a >= 65)), "under": m(g & (n > 0) & (a < 65)), "told 65+": m(g & (t["SS_VAL"] > 0).to_numpy() & (a >= 65)), "told under": m(g & (t["SS_VAL"] > 0).to_numpy() & (a < 65)), "people 65+": m(g & (a >= 65)),
                   "codes": {k: bn(amount(t, [k])[g], w[g]) for k in range(1, 11)}}
        four = g & (n == 4)
        r[name]["four"] = {"dollars": bn(K[four].sum(axis=1), w[four]), "65+": m(four & (a >= 65)), "told none": m(four & (t["SS_VAL"] == 0).to_numpy())}
    out["file"] = r
    (folder / "counts.json").write_text(json.dumps(out, indent=1, default=float))


# ------------------------------------------------------------------ tables without a model
def tables(folder):
    out = {"survey": {}, "file": {}}

    def poor(t, w, drop):
        """Share poor by the survey's own resources less the given columns, summed over the SPM unit; no benefit answers."""
        less = t.assign(d=drop).groupby("SPM_ID")["d"].transform("sum")
        p = (t["SPM_RESOURCES"] - less < t["SPM_POVTHRESHOLD"]).to_numpy(float)
        a = t["A_AGE"].to_numpy()
        return [round(100 * float((p * w)[m].sum() / w[m].sum()), 3) for m in (a >= 0, a < 18, a >= 65)]

    for y in ZIPS:
        t = survey(y)
        w = t["MARSUPWT"].to_numpy(float) / 100
        inside = t["RINT_VAL1"].fillna(0) + t["RINT_VAL2"].fillna(0)
        r = {c: bn(t[c], w) for c in ("INT_VAL", "TRDINT_VAL", "SRVS_VAL", "FIN_VAL", "SS_VAL", "PTOTVAL")}
        r["inside"] = bn(inside, w)
        r["identity"] = float(((t["INT_VAL"] - t["TRDINT_VAL"] - inside).abs() < 2).mean())
        if "SPM_RESOURCES" in t:
            zero = np.zeros(len(t))
            srv, fin = t["SRVS_VAL"].to_numpy(float), t["FIN_VAL"].to_numpy(float)
            part = 0.32 * t["INT_VAL"].to_numpy(float)
            r["poor"] = {
                "as published": [round(100 * float((t["SPM_POOR"].to_numpy(float) * w)[m].sum() / w[m].sum()), 3) for m in (t["A_AGE"].to_numpy() >= 0, t["A_AGE"].to_numpy() < 18, t["A_AGE"].to_numpy() >= 65)],
                "own": poor(t, w, zero), "less survivor": poor(t, w, srv), "less help": poor(t, w, fin), "less both": poor(t, w, srv + fin),
                "less 32% of interest": poor(t, w, part), "less all three": poor(t, w, srv + fin + part),
                "less interest inside accounts": poor(t, w, inside.to_numpy(float)), "less 32% of cash interest": poor(t, w, 0.32 * t["TRDINT_VAL"].to_numpy(float)),
            }
        out["survey"][y] = r
        note(y, "done")
    path, sha = fetch()
    with pd.HDFStore(path, "r") as h:
        person, home = h["person"], h["household"].set_index("household_id")["household_weight"]
    w = home.reindex(person["person_household_id"]).to_numpy(float)
    c = is_copy(person)
    t = told(person)
    same = {k: float((np.nan_to_num(person[k].to_numpy(float)) == t[k].to_numpy(float)).mean()) for k in ("SS_VAL", "INT_VAL", "A_AGE", "WSAL_VAL") if k in person}
    out["file"]["sha"], out["file"]["same"], out["file"]["people"] = sha, same, [float(w[~c].sum()), float(w[c].sum())]
    got = lambda k: np.nan_to_num(person[k].to_numpy(float)) if k in person else np.zeros(len(person))
    inside = (t["RINT_VAL1"].fillna(0) + t["RINT_VAL2"].fillna(0)).to_numpy(float)
    cash, full = t["TRDINT_VAL"].to_numpy(float), t["INT_VAL"].to_numpy(float)
    kept = got("taxable_interest_income") + got("tax_exempt_interest_income")
    # survey half: every stored item against what the person told, person by person
    stored = ["employment_income_before_lsr", "self_employment_income_before_lsr", "sstb_self_employment_income_before_lsr", "farm_operations_income", "veterans_benefits", "disability_benefits", "unemployment_compensation", "workers_compensation", "taxable_interest_income", "tax_exempt_interest_income", "qualified_dividend_income", "non_qualified_dividend_income", "rental_income", "taxable_private_pension_income", "tax_exempt_private_pension_income", "taxable_public_pension_income", "tax_exempt_public_pension_income", "taxable_ira_distributions", "tax_exempt_ira_distributions", "taxable_401k_distributions", "taxable_403b_distributions", "taxable_sep_distributions", "keogh_distributions", "educational_assistance", "child_support_received", "alimony_income", "miscellaneous_income", "strike_benefits"]
    out["file"]["stored columns absent"] = [k for k in stored if k not in person]
    have = sum(got(k) for k in stored)
    want = (t["PTOTVAL"] - t["SS_VAL"] - t["SSI_VAL"] - t["PAW_VAL"]).to_numpy(float)
    seven = sum(t[f"DST_VAL{i}"].where(t[f"DST_SC{i}"] == 7, 0).fillna(0) for i in ("1", "2")).to_numpy(float)
    seven_y = sum(t[f"DST_VAL{i}"].where(t[f"DST_SC{i}"] == 7, 0).fillna(0) for i in ("1_YNG", "2_YNG")).to_numpy(float)
    young = (t["DST_VAL1_YNG"].fillna(0) + t["DST_VAL2_YNG"].fillna(0)).to_numpy(float)
    code1 = sum(t[f"DIS_VAL{i}"].where(t[f"DIS_SC{i}"] == 1, 0).fillna(0) for i in (1, 2)).to_numpy(float)
    m = ~c
    gap = want - have
    miss = t["SRVS_VAL"].to_numpy(float) + t["FIN_VAL"].to_numpy(float) + (full - kept) + seven + code1 - (young - seven_y)
    left = gap - miss
    out["file"]["survey half"] = {
        "told less stored": bn(gap[m], w[m]), "named pieces": bn(miss[m], w[m]), "left": bn(left[m], w[m]), "left share within 5 dollars": float((np.abs(left[m]) < 5).mean()), "left abs": round(float(np.abs(left[m]) @ w[m]) / 1e9, 3),
        "SRVS": bn(t["SRVS_VAL"][m], w[m]), "FIN": bn(t["FIN_VAL"][m], w[m]), "INT": bn(full[m], w[m]), "kept": bn(kept[m], w[m]), "INT less kept": bn((full - kept)[m], w[m]),
        "cash interest": bn(cash[m], w[m]), "inside interest": bn(inside[m], w[m]), "cash above kept": bn(np.maximum(cash - kept, 0)[m], w[m]), "kept above cash": bn(np.maximum(kept - cash, 0)[m], w[m]),
        "code seven": bn(seven[m], w[m]), "code seven under 58": bn(seven_y[m], w[m]), "distributions under 58": bn(young[m], w[m]), "code one": bn(code1[m], w[m]),
    }
    few = other_codes(t)
    tax = sum(got(k) for k in ("taxable_private_pension_income", "tax_exempt_private_pension_income", "taxable_public_pension_income", "tax_exempt_public_pension_income"))
    estate, div = got("estate_income"), got("taxable_ira_distributions")
    rest = t["SRVS_VAL"].to_numpy(float) - few
    spm_poor = (t["SPM_POOR"] == 1).to_numpy() if "SPM_POOR" in t else np.zeros(len(t), bool)
    h = {"SRVS": bn(t["SRVS_VAL"][c], w[c]), "FIN": bn(t["FIN_VAL"][c], w[c]), "kept codes": bn(few[c], w[c]), "left to tax lines": bn(rest[c], w[c]), "all pensions stored": bn(tax[c], w[c]), "estate stored": bn(estate[c], w[c]), "interest told": bn(full[c], w[c]), "interest stored": bn(kept[c], w[c])}
    for name, g in (("told such survivor income", c & (rest > 0)), ("same, poor in the survey", c & (rest > 0) & spm_poor), ("no such income", c & (rest == 0) & (t["A_AGE"].to_numpy() >= 65))):
        h[name] = {"people m": round(float(w[g].sum()) / 1e6, 3), "rows": int(g.sum()), "told mean": round(float((rest * w)[g].sum() / max(w[g].sum(), 1))), "pension or estate share": round(float(w[g & (tax + estate > 0)].sum() / max(w[g].sum(), 1)), 3), "pension and estate mean": round(float(((tax + estate) * w)[g].sum() / max(w[g].sum(), 1)))}
    out["file"]["copies"] = h
    # one-factor check from the survey half alone
    s = {}
    for k in KINDS:
        g = m & (got(k) > 0)
        q = got(k)[g] / t["SS_VAL"].to_numpy(float)[g]
        s[k] = [round(float(np.quantile(q, x)), 5) for x in (0.05, 0.5, 0.95)] + [bn(got(k), w)]
    out["file"]["factors"] = s
    # the survey's own resources at our weights
    r = {}
    for half, g in (("survey half", m), ("copies", c)):
        tt = t[g].copy()
        tt["SPM_ID"] = person["person_spm_unit_id"].to_numpy()[g]
        v = w[g]
        z = np.zeros(int(g.sum()))
        r[half] = {"own": poor(tt, v, z), "less both": poor(tt, v, (tt["SRVS_VAL"] + tt["FIN_VAL"]).to_numpy(float)), "less both, kept codes": poor(tt, v, few[g] + tt["FIN_VAL"].to_numpy(float)), "less gap in interest": poor(tt, v, np.maximum(full - kept, 0)[g]) if half == "survey half" else None}
    out["file"]["survey resources at our weights"] = r
    (folder / "tables.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ model
def balance(w, X, goal):
    """Smallest relative-entropy change of w that meets X'w = goal; Newton on the dual."""
    size = np.maximum(np.abs(goal), np.abs(X).T @ w * 0.02)
    Z, g = X / size, goal / size
    b = np.zeros(X.shape[1])
    for i in range(80):
        e = np.clip(Z @ b, -4, 4)
        v = w * np.exp(e)
        r = g - Z.T @ v
        if np.abs(r).max() < 1e-6:
            break
        step = np.linalg.lstsq((Z * v[:, None]).T @ Z, r, rcond=1e-12)[0]
        d = lambda b_: float((w * np.exp(np.clip(Z @ b_, -4, 4))).sum() - g @ b_)
        k, now = 1.0, d(b)
        while k > 1e-5 and d(b + k * step) > now + 1e-10:
            k /= 2
        b = b + k * step
    v = w * np.exp(np.clip(Z @ b, -4, 4))
    q = v / w
    return v, {"turns": i + 1, "worst": float(np.abs(g - Z.T @ v).max()), "ratio": [round(float(x), 3) for x in np.quantile(q, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1])], "effective": [round(float(x.sum() ** 2 / (x**2).sum())) for x in (w, v)], "limits": X.shape[1]}


def one_factor(person, t, c, w):
    """One factor on the total; the four factors read off the first half."""
    P = person[KINDS].fillna(0).to_numpy(float)
    f = []
    for i in range(4):
        g = ~c & (P[:, i] > 0)
        f.append(float(np.median(P[g, i] / t["SS_VAL"].to_numpy(float)[g])))
    raw = P / np.array(f)
    total = float((P * w[:, None]).sum())
    k = total / float((raw * w[:, None]).sum())
    return raw * k, {"factors": f, "one": k}


def by_age(person, home, SS, w_home, trial=False):
    """New household weights with two counts by age; held: homes by state and size, people by age and sex, halves, total benefits, wages, pensions."""
    ids = pd.Index(home["household_id"])
    at = ids.get_indexer(person["person_household_id"])
    up = lambda x: np.bincount(at, weights=np.asarray(x, float), minlength=len(ids))
    age, sex = person["age"].to_numpy(float), person["is_female"].to_numpy(float) > 0
    has = SS.sum(axis=1) > 0
    cols, goal = [], []

    def hold(x, g=None):
        cols.append(np.asarray(x, float))
        goal.append(float(x @ w_home) if g is None else g)

    for s in np.unique(home["state_fips"]):
        hold((home["state_fips"] == s).to_numpy(float))
    n = up(np.ones(len(person)))
    for k in range(1, 6):
        hold((n == k).astype(float))
    for a, b in ((0, 6), (6, 18), (18, 25), (25, 35), (35, 45), (45, 55), (55, 62), (62, 65), (65, 70), (70, 75), (75, 80), (80, 200)):
        for q in (True, False):
            hold(up((age >= a) & (age < b) & (sex == q)))
    hold(up(is_copy(person)))
    hold(up(SS.sum(axis=1)))
    for k in ("employment_income_before_lsr", "taxable_private_pension_income", "taxable_public_pension_income", "taxable_interest_income", "taxable_ira_distributions"):
        hold(up(person[k].fillna(0)))
    a65, b65 = up(has & (age >= 65)), up(has & (age < 65))
    hold(a65, 1.05 * float(a65 @ w_home) if trial else OLD)
    hold(b65, 0.85 * float(b65 @ w_home) if trial else YOUNG)
    v, how = balance(w_home, np.stack(cols, 1), np.array(goal))
    how["before"], how["after"] = [float(a65 @ w_home), float(b65 @ w_home)], [float(a65 @ v), float(b65 @ v)]
    return v, how


def model(plan, folder):
    from policyengine_us import Microsimulation
    from policyengine_us.data import economic_assumptions as ea
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    ea._get_default_end_year = lambda *a, **k: 2026
    year = plan["year"]
    path, sha = fetch()
    d = USSingleYearDataset(file_path=path)
    T = {k: x.reset_index(drop=True) for k, x in zip(d.table_names, d.tables)}
    groups = [k for k in T if k not in ("person", "household")]
    pick = lambda i, n, salt: np.array([zlib.crc32(f"{salt}|{x}".encode()) % n for x in i])
    if plan.get("sample"):
        ids = T["household"]["household_id"].to_numpy()
        ok = set(ids[pick(ids, plan["sample"], "s") == 0])
        T["household"] = T["household"][T["household"]["household_id"].isin(ok)].reset_index(drop=True)
        T["person"] = T["person"][T["person"]["person_household_id"].isin(ok)].reset_index(drop=True)
        for g in groups:
            T[g] = T[g][T[g][f"{g}_id"].isin(set(T["person"][f"person_{g}_id"]))].reset_index(drop=True)
    if plan.get("half") is not None:  # source homes whole, two halves that never overlap
        h = T["household"]
        ok = set(h["household_id"][pick(h["household_source_id"].to_numpy(), 2, "h") == plan["half"]])
        T["household"] = h[h["household_id"].isin(ok)].reset_index(drop=True)
        T["person"] = T["person"][T["person"]["person_household_id"].isin(ok)].reset_index(drop=True)
        for g in groups:
            T[g] = T[g][T[g][f"{g}_id"].isin(set(T["person"][f"person_{g}_id"]))].reset_index(drop=True)
    person, home = T["person"], T["household"]
    w_home = home["household_weight"].to_numpy(float)
    place = pd.Index(home["household_id"]).get_indexer(person["person_household_id"])
    w = w_home[place]
    t, c = told(person), is_copy(person)
    kept = (person["taxable_interest_income"].fillna(0) + person["tax_exempt_interest_income"].fillna(0)).to_numpy(float)
    sur = np.where(c, other_codes(t), t["SRVS_VAL"].to_numpy(float))
    few_codes = other_codes(t)
    by = lambda *k: np.where(c, 0, amount(t, k))
    by_line = {"taxable_private_pension_income": 0.59 * by(1, 9), "tax_exempt_private_pension_income": 0.41 * by(1, 9), "taxable_public_pension_income": 0.59 * by(2, 3, 4, 5), "tax_exempt_public_pension_income": 0.41 * by(2, 3, 4, 5), "taxable_federal_pension_income": 0.59 * by(2), "estate_income": by(8)}
    by_line = {k: x for k, x in by_line.items() if k in person}
    note("lines", {k: bn(x, w) for k, x in by_line.items()}, bn(few_codes, w))
    fin = t["FIN_VAL"].to_numpy(float)
    full = np.where(c, 0, np.maximum(t["INT_VAL"].to_numpy(float) - kept, 0))
    cash = np.where(c, 0, np.maximum(t["TRDINT_VAL"].to_numpy(float) - kept, 0))
    # a thinned version: whole source homes dropped at random until the total is the wanted one
    share = 0.835 if plan.get("sample") else min(1.0, 40.0e9 / float(fin @ w))
    lot = pick(home["household_source_id"].to_numpy(), 10**6, "f") / 1e6
    thin = np.where(lot[place] < share, fin, 0)
    SS, how1 = one_factor(person, t, c, w)
    if plan.get("k"):  # the whole file's factor, not the half's
        SS, how1 = SS / how1["one"] * plan["k"], {**how1, "used": plan["k"]}
    new_w, how2 = (w_home, None)
    if any("age" in r for r in plan["runs"]):
        new_w, how2 = by_age(person, home, SS, w_home, trial=bool(plan.get("sample")))
    note("put", bn(sur, w), bn(fin, w), bn(full, w), bn(cash, w), bn(thin, w), how1, how2)

    def variant(name):
        p = person.copy(deep=False)
        parts = name.split("+")
        if "fix" in parts or "few" in parts:
            p["survivor_benefits"] = sur
            p["financial_assistance"] = thin if "few" in parts else fin
        if "full" in parts or "cash" in parts:
            p["tax_exempt_interest_income"] = p["tax_exempt_interest_income"].fillna(0).to_numpy(float) + (full if "full" in parts else cash)
        if "swap" in parts:  # first half: the other column of the same item
            x = t["TRDINT_VAL"].to_numpy(float)
            p["taxable_interest_income"] = np.where(c, p["taxable_interest_income"].fillna(0), 0.826 * x)
            p["tax_exempt_interest_income"] = np.where(c, p["tax_exempt_interest_income"].fillna(0), 0.174 * x)
        if "lines" in parts:  # each code on the line of its own kind
            p["survivor_benefits"], p["financial_assistance"] = few_codes, fin
            for k, x in by_line.items():
                p[k] = p[k].fillna(0).to_numpy(float) + x
        if "one" in parts:
            for i, k in enumerate(KINDS):
                p[k] = SS[:, i]
        return p, (new_w if "age" in parts else w_home)

    P = {n: variant(n) for n in plan["runs"]}
    source = pd.factorize(home["household_source_id"].astype(str))[0]
    cut = pick(home["household_id"].to_numpy(), plan["cuts"], "c")
    store = {n: [] for n in plan["runs"]}
    sums = {n: {} for n in plan["runs"]}
    money = ("household_net_income", "spm_unit_net_income", "snap", "ssi", "tanf", "housing_assistance", "spm_unit_capped_housing_subsidy", "medicaid_cost", "income_tax", "state_income_tax", "survivor_benefits", "financial_assistance", "social_security", "interest_income")
    for b in range(plan["cuts"]):
        inside = cut == b
        ids = set(home["household_id"][inside])
        rows = person["person_household_id"].isin(ids).to_numpy()
        rest = {"household": home[inside].reset_index(drop=True)}
        for g in groups:
            rest[g] = T[g][T[g][f"{g}_id"].isin(set(person.loc[rows, f"person_{g}_id"]))].reset_index(drop=True)
        for n in plan["runs"]:
            p = P[n][0][rows].reset_index(drop=True)
            s = Microsimulation(dataset=USSingleYearDataset(person=p, **{k: x.copy() for k, x in rest.items()}, time_period=2024))
            if "takes_up_wic_if_eligible" not in p and "would_claim_wic" in p and "would_claim_wic" not in s.tax_benefit_system.variables:
                for mo in range(1, 13):
                    s.set_input("takes_up_wic_if_eligible", f"{year}-{mo:02d}", p["would_claim_wic"].to_numpy(bool))
            value = lambda v: np.asarray(s.calculate(v, year).values, float)
            uid = np.asarray(s.populations["spm_unit"].ids)
            have, need = value("spm_unit_net_income"), value("spm_unit_spm_threshold")
            flag = pd.Series(have < need, index=uid).reindex(p["person_spm_unit_id"]).to_numpy(float)
            deep = pd.Series(have < need / 2, index=uid).reindex(p["person_spm_unit_id"]).to_numpy(float)
            at = pd.Index(rest["household"]["household_id"]).get_indexer(p["person_household_id"])
            pw = P[n][1][inside][at]
            store[n].append(pd.DataFrame({"src": source[inside][at], "w": pw, "age": p["age"].to_numpy(float), "poor": flag, "deep": deep}))
            for v in money:
                if v in s.tax_benefit_system.variables:
                    ent = s.tax_benefit_system.variables[v].entity.key
                    key = np.asarray(s.populations[ent].ids)
                    if ent == "person":
                        ww = pd.Series(pw, index=p["person_id"]).reindex(key).to_numpy(float)
                    elif ent == "household":
                        ww = pd.Series(P[n][1][inside], index=rest["household"]["household_id"]).reindex(key).to_numpy(float)
                    else:
                        ww = pd.Series(pw, index=p[f"person_{ent}_id"].to_numpy()).groupby(level=0).first().reindex(key).to_numpy(float)
                    sums[n][v] = sums[n].get(v, 0.0) + float(value(v) @ ww)
            del s, p
            gc.collect()
        note("cut", b)
    who = {"all": lambda a: a >= 0, "kids": lambda a: a < 18, "old": lambda a: a >= 65}
    U = {n: pd.concat(x, ignore_index=True) for n, x in store.items()}
    base = U[plan["runs"][0]]
    code, names = pd.factorize(base["src"])
    draws = np.random.default_rng(11).multinomial(len(names), np.ones(len(names)) / len(names), size=400).astype(float)
    out = {"file": NAME, "sha": sha, "year": year, "versions": {k: metadata.version(k) for k in ("policyengine-us", "policyengine-core", "spm-calculator")}, "run": os.environ.get("GITHUB_RUN_ID"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "one": how1, "age": how2, "share": share,
           "put": {"survivor": bn(sur, w), "help": bn(fin, w), "full": bn(full, w), "cash": bn(cash, w), "thin": bn(thin, w)}, "rows": {}, "sums": {n: {k: round(v / 1e9, 3) for k, v in x.items()} for n, x in sums.items()}}

    def rates(u):
        r = {}
        for f in ("poor", "deep"):
            for k, m in who.items():
                g = m(u["age"].to_numpy())
                top, low = (np.bincount(code, weights=u["w"] * g * z, minlength=len(names)) for z in (u[f].to_numpy(), 1.0))
                r[f, k] = (100 * top.sum() / low.sum(), 100 * (draws @ top) / (draws @ low))
        return r

    R = {n: rates(u) for n, u in U.items()}
    out["parts"] = {n: {f"{f} {k}": [float((u["w"] * u[f])[m(u["age"])].sum()), float(u["w"][m(u["age"])].sum())] for f in ("poor", "deep") for k, m in who.items()} for n, u in U.items()}
    for n in U:
        out["rows"][n] = {f"{f} {k}": {"rate": round(R[n][f, k][0], 4), "change": round(R[n][f, k][0] - R[plan["runs"][0]][f, k][0], 4), "se": round(float(np.std(R[n][f, k][1] - R[plan["runs"][0]][f, k][1], ddof=1)), 4)} for f, k in R[n]}
    (folder / f"model-{year}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    part, folder = sys.argv[1], Path(sys.argv[2])
    plan = json.loads((HERE / "plan.json").read_text())[part]
    counts(folder) if plan.get("counts") else tables(folder) if plan.get("tables") else model(plan, folder)
    note("done")

"""Tabulate public files with one set of definitions. usage: score.py <part> <output folder>"""

import json
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HF = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/"
A = "populace-us-2024-"
FILES = {
    "p0": ("S", A + "spm-20260915/populace_us_2024.h5", A + "buildp-sparse-rmloss100-cae8640-20260728T011454Z/populace_us_2024_calibration.npz"),
    "p1": ("N5", A + "3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", A + "3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024_calibration.npz"),
    "p2": ("NF", A + "f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", A + "f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024_calibration.npz"),
    "p3": ("ND", A + "3b3de63-12693b9db03d-20261127T193416Z/microcosm_us_2024.h5", A + "3b3de63-12693b9db03d-20261127T193416Z/microcosm_us_2024_calibration.npz"),
}
CPS = "https://www2.census.gov/programs-surveys/cps/datasets/{y}/march/asecpub{s}csv.zip"
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:5.0f}s]", *a, flush=True)


def get(url, name):
    r = urllib.request.Request(url, headers={"User-Agent": "python-urllib public data reader"})
    with urllib.request.urlopen(r) as s, open(name, "wb") as f:
        while b := s.read(1 << 22):
            f.write(b)
    say("got", name, Path(name).stat().st_size)
    return name


def summary(d, uid, w, wage, extra=None):
    """d: one row a person with child (0/1). Children by number of children in the unit, by the unit's wages."""
    g = pd.DataFrame({"u": d[uid].to_numpy(), "c": d["child"].to_numpy(), "w": d[w].to_numpy(float), "m": d[wage].to_numpy(float)})
    n = g.groupby("u").agg(k=("c", "sum"), m=("m", "sum"), w=("w", "mean"), w0=("w", "first"))
    g = g[g["c"] == 1].join(n[["k", "m"]].rename(columns={"m": "um"}), on="u")
    g["b"] = np.where(g["um"] < 30000, "under30", np.where(g["um"] <= 75000, "30to75", "over75"))
    g["k5"] = g["k"].clip(upper=5)
    kids = n[n["k"] > 0]
    o = {"children_m": g["w"].sum() / 1e6, "units_m_meanw": kids["w"].sum() / 1e6, "units_m_firstw": kids["w0"].sum() / 1e6, "units_by_k_m": {int(k): v / 1e6 for k, v in kids.groupby(kids["k"].clip(upper=5))["w0"].sum().items()}}
    t = g.groupby("k5")["w"].sum() / g["w"].sum() * 100
    o["pct"] = {int(k): float(v) for k, v in t.items()}
    o["four_plus"] = float(g.loc[g["k"] >= 4, "w"].sum() / g["w"].sum() * 100)
    o["four_plus_children_m"] = float(g.loc[g["k"] >= 4, "w"].sum() / 1e6)
    o["by_wage"] = {b: float(x.loc[x["k"] >= 4, "w"].sum() / x["w"].sum() * 100) for b, x in g.groupby("b")}
    o["children_by_wage_m"] = {b: float(x["w"].sum() / 1e6) for b, x in g.groupby("b")}
    return o


def raw(y, reps=False):
    s = str(y)[2:]
    z = zipfile.ZipFile(get(CPS.format(y=y, s=s), f"a{s}.zip"))
    nm = [n for n in z.namelist() if n.lower().endswith(f"pppub{s}.csv")][0]
    use = ["PH_SEQ", "PPPOS", "A_LINENO", "PF_SEQ", "A_AGE", "MARSUPWT", "WSAL_VAL", "SPM_ID", "SPM_WEIGHT", "SPM_NUMKIDS", "SPM_NUMPER", "TAX_ID", "PERIDNUM", "A_FAMREL", "A_FAMTYP", "PRPERTYP"]
    with z.open(nm) as f:
        head = f.readline().decode().strip().replace('"', "").split(",")
    with z.open(nm) as f:
        d = pd.read_csv(f, usecols=[c for c in use if c in head], dtype={"PERIDNUM": str})
    for c in ("MARSUPWT", "SPM_WEIGHT"):
        d[c] = d[c].astype(float) / (100 if d[c].sum() > 1e9 else 1)
    d["child"] = (d["A_AGE"] < 18).astype(int)
    d["wage"] = d["WSAL_VAL"].clip(lower=0)
    d["fam"] = d["PH_SEQ"] * 100 + d["PF_SEQ"]
    d["year"] = y - 1
    r = None
    if reps:
        rn = [n for n in z.namelist() if "repwgt" in n.lower()]
        print("replicate files", rn)
        if rn:
            with z.open(rn[0]) as f:
                r = pd.read_csv(f)
            print(list(r.columns[:4]), list(r.columns[-4:]), r.shape)
    return d, r


def census(out):
    res, pool, var = {}, [], {}
    for y in (2023, 2024, 2025, 2026):
        d, r = raw(y, True)
        x = {"persons_m": d["MARSUPWT"].sum() / 1e6, "rows": len(d)}
        for u, c in (("spm", "SPM_ID"), ("tax", "TAX_ID"), ("family", "fam"), ("household", "PH_SEQ")):
            for w in ("MARSUPWT", "SPM_WEIGHT"):
                x[f"{u}|{w}"] = summary(d, c, w, "wage")
        k = d.groupby("SPM_ID")["child"].transform("sum")
        c = d["child"] == 1
        x["numkids_equals_count_pct"] = float((d.loc[c, "SPM_NUMKIDS"] == k[c]).mean() * 100)
        x["numkids_four_plus"] = float(d.loc[c & (d["SPM_NUMKIDS"] >= 4), "MARSUPWT"].sum() / d.loc[c, "MARSUPWT"].sum() * 100)
        x["children_not_dependents_unit_all_under18"] = int((d.groupby("SPM_ID")["child"].mean() == 1).sum())
        # Children of the home's own family, relatives included, as the published family tables count them.
        rel = c & d["A_FAMTYP"].isin([1, 3]) & ~d["A_FAMREL"].isin([1, 2]) if "A_FAMTYP" in d else c
        n = d.assign(r=rel.astype(int)).groupby("PH_SEQ").agg(r=("r", "sum"), w=("MARSUPWT", "first"))
        x["homes_by_related_children_m"] = {a: float(n.loc[q, "w"].sum() / 1e6) for a, q in (("1-2", n["r"].between(1, 2)), ("3-4", n["r"].between(3, 4)), ("5+", n["r"] >= 5))}
        n = d.groupby("PH_SEQ").agg(r=("child", "sum"), w=("MARSUPWT", "first"))
        x["homes_by_all_children_m"] = {a: float(n.loc[q, "w"].sum() / 1e6) for a, q in (("1-2", n["r"].between(1, 2)), ("3-4", n["r"].between(3, 4)), ("5+", n["r"] >= 5))}
        if r is not None:
            r.columns = [a.upper() for a in r.columns]
            ks = [a for a in ("H_SEQ", "PH_SEQ", "PPPOS") if a in r.columns]
            W = sorted([a for a in r.columns if a.startswith("PWWGT") or a.startswith("REPWGT")], key=lambda s: int("".join(ch for ch in s if ch.isdigit()) or 0))
            print("keys", ks, "weights", len(W), W[:2])
            m = d.merge(r.rename(columns={"H_SEQ": "PH_SEQ"})[["PH_SEQ", "PPPOS"] + W], on=["PH_SEQ", "PPPOS"], how="left")
            R = m[W].to_numpy(float)
            print("unmatched", int(np.isnan(R[:, 0]).sum()))
            cc = c.to_numpy()
            for u, col in (("spm", "SPM_ID"), ("tax", "TAX_ID")):
                big = (d.groupby(col)["child"].transform("sum") >= 4).to_numpy()
                s = R[cc & big].sum(0) / R[cc].sum(0) * 100
                x[f"{u}_se"] = [float(s[0]), float(np.sqrt(4 / 160 * ((s[1:] - s[0]) ** 2).sum())), len(s)]
                var[(y - 1, u)] = (R[cc & big].sum(0), R[cc].sum(0))
        res[y - 1] = x
        keep = d[["year", "child", "wage", "SPM_ID", "TAX_ID", "MARSUPWT", "SPM_WEIGHT"]].copy()
        for a in ("SPM_ID", "TAX_ID"):
            keep[a] = keep["year"].astype(str) + "_" + keep[a].astype(str)
        pool.append(keep)
        say("year", y)
        (out / "census.json").write_text(json.dumps(res, default=float))
    d = pd.concat(pool)
    for nm, ys in (("2022-2024", (2022, 2023, 2024)), ("2023-2025", (2023, 2024, 2025))):
        q = d[d["year"].isin(ys)].copy()
        q["MARSUPWT"] /= 3
        q["SPM_WEIGHT"] /= 3
        res[nm] = {f"{u}|{w}": summary(q, c, w, "wage") for u, c in (("spm", "SPM_ID"), ("tax", "TAX_ID")) for w in ("MARSUPWT", "SPM_WEIGHT")}
        for u in ("spm", "tax"):
            if all((y, u) in var for y in ys):
                a, b = sum(var[(y, u)][0] for y in ys), sum(var[(y, u)][1] for y in ys)
                s = a / b * 100
                each = [res[y][f"{u}_se"][1] for y in ys]
                res[nm][f"{u}_se_years_apart_and_together"] = [float(np.sqrt(sum(e * e for e in each)) / 3), float(np.sqrt(4 / 160 * ((s[1:] - s[0]) ** 2).sum()))]
    (out / "census.json").write_text(json.dumps(res, default=float))


def national(part, out):
    key, h5, npz = FILES[part]
    z = np.load(get(HF + npz, "c.npz"), allow_pickle=True)
    w1, w0 = z["household_weight"].astype(float), z["initial_household_weight"].astype(float)
    with pd.HDFStore(get(HF + h5, "f.h5"), "r") as s:
        hh = s["household"][["household_id", "household_weight"]]
        p = s["person"]
        spm = s["spm_unit"][["spm_unit_id"]]
        tax = s["tax_unit"][["tax_unit_id"]]
    cols = ["age", "A_AGE", "A_LINENO", "SPM_ID", "SPM_WEIGHT", "SPM_NUMKIDS", "WSAL_VAL", "source_year", "source_household_id", "person_tax_unit_id", "person_spm_unit_id", "person_household_id", "employment_income_before_lsr", "person_support_channel", "person_support_clone_index", "tax_unit_role_input"]
    cols += [c for c in ("MARSUPWT", "TAX_ID", "PH_SEQ", "PERIDNUM", "person_source_id", "source_person_id") if c in p.columns]
    print("columns with 'source' or 'id'", [c for c in p.columns if "source" in c.lower() or c.lower().endswith("id")][:60])
    d = p[[c for c in cols if c in p.columns]].copy()
    del p
    res = {"file": key, "homes": len(hh), "weights_equal_h5": bool(np.allclose(w1, hh["household_weight"].to_numpy(float)))}
    at = pd.Series(np.arange(len(hh)), index=hh["household_id"].to_numpy())
    i = at.loc[d["person_household_id"].to_numpy()].to_numpy()
    d["final"], d["start"] = w1[i], w0[i]
    d["child"] = (d["age"] < 18).astype(int)
    d["wage"] = d["WSAL_VAL"].astype(float).clip(lower=0)
    d["modelwage"] = d["employment_income_before_lsr"].astype(float)
    ch = d["person_support_channel"].map(lambda v: v.decode() if isinstance(v, bytes) else str(v))
    print("channels", ch.value_counts().to_dict())
    d["half"] = np.where(ch == "asec", "survey", "copies")
    res["age_equals_A_AGE_pct"] = float((d["age"].astype(float) == d["A_AGE"].astype(float)).mean() * 100)
    res["children_by_A_AGE_same"] = int(((d["A_AGE"] < 18) != (d["age"] < 18)).sum())
    # The file's units against the survey's own unit numbers.
    d["clone"] = d["person_support_clone_index"].astype(str) + d["half"]
    d["spmkey"] = d["clone"] + "_" + d["source_year"].astype(int).astype(str) + "_" + d["SPM_ID"].astype("int64").astype(str)
    a = d.groupby("person_spm_unit_id")["spmkey"].nunique()
    b = d.groupby("spmkey")["person_spm_unit_id"].nunique()
    res["file_units_with_two_survey_units"] = int((a > 1).sum())
    res["survey_units_split_in_file"] = int((b > 1).sum())
    res["units"] = [int(len(a)), int(len(b))]
    k = d.groupby("person_spm_unit_id")["child"].transform("sum")
    c = d["child"] == 1
    res["numkids_equals_count_pct"] = float((d.loc[c, "SPM_NUMKIDS"] == k[c]).mean() * 100)
    res["empty_units"] = [int((~spm["spm_unit_id"].isin(d["person_spm_unit_id"])).sum()), int((~tax["tax_unit_id"].isin(d["person_tax_unit_id"])).sum())]
    res["zero_weight_homes"] = [int((w1 == 0).sum()), int((w0 == 0).sum())]
    for H, q in (("both", d), ("survey", d[d["half"] == "survey"]), ("copies", d[d["half"] == "copies"])):
        for u, col in (("spm", "person_spm_unit_id"), ("tax", "person_tax_unit_id"), ("household", "person_household_id")):
            for w in ("start", "final", "SPM_WEIGHT"):
                for m in ("modelwage", "wage"):
                    res[f"{u}|{w}|{H}|{m}"] = summary(q, col, w, m)
    n = d.groupby("person_household_id").agg(r=("child", "sum"), a=("start", "first"), b=("final", "first"))
    res["homes_by_children_m"] = {w: {t: float(n.loc[q, x].sum() / 1e6) for t, q in (("1-2", n["r"].between(1, 2)), ("3-4", n["r"].between(3, 4)), ("5+", n["r"] >= 5))} for w, x in (("start", "a"), ("final", "b"))}
    ab = pd.cut(d["age"].astype(float), [-1, 4, 9, 14, 17, 19, 200], labels=["0-4", "5-9", "10-14", "15-17", "18-19", "20+"])
    res["people_by_age_m"] = {w: {str(x): float(v / 1e6) for x, v in d.groupby(ab, observed=True)[w].sum().items()} for w in ("start", "final")}
    # Error of the share: homes of the survey drawn again, all their rows together; 200 draws with replacement.
    src = d["source_year"].astype(int).astype(str) + "_" + d["source_household_id"].astype(str)
    big = c & (k >= 4)
    rng = np.random.default_rng(2026)
    res["se"] = {}
    for w in ("start", "final"):
        for H in ("both", "survey", "copies"):
            q = np.ones(len(d), bool) if H == "both" else (d["half"] == H).to_numpy()
            t = pd.DataFrame({"s": src[q], "a": (d[w] * c)[q], "b": (d[w] * big)[q]}).groupby("s").sum()
            x, y = t["a"].to_numpy(), t["b"].to_numpy()
            r = []
            for _ in range(200):
                m = np.bincount(rng.integers(0, len(x), len(x)), minlength=len(x))
                r.append(100 * (y @ m) / (x @ m))
            res["se"][f"{w}|{H}"] = float(np.std(r, ddof=1))
    (out / f"{key}.json").write_text(json.dumps(res, default=float))
    say("tables")
    # The same people in the survey's own file.
    if key in ("NF", "S"):
        sv = d[(d["half"] == "survey")]
        sv = sv.assign(tk=sv.groupby("person_tax_unit_id")["child"].transform("sum"), sk=sv.groupby("person_spm_unit_id")["child"].transform("sum"))
        res["match"] = {}
        for y in sorted(sv["source_year"].astype(int).unique()):
            r, _ = raw(int(y) + 1)
            r = r.assign(rtk=r.groupby("TAX_ID")["child"].transform("sum"), rsk=r.groupby("SPM_ID")["child"].transform("sum"))
            q = sv[sv["source_year"].astype(int) == y]
            m = q.assign(PH_SEQ=pd.to_numeric(q["source_household_id"], errors="coerce")).merge(r[["PH_SEQ", "A_LINENO", "A_AGE", "SPM_ID", "TAX_ID", "WSAL_VAL", "SPM_WEIGHT", "MARSUPWT", "rtk", "rsk"]], on=["PH_SEQ", "A_LINENO"], how="left", suffixes=("", "_r"))
            ok = m["A_AGE_r"].notna()
            kid = ok & (m["child"] == 1)
            res["match"][str(int(y))] = {
                "file_rows": len(q), "survey_rows": len(r), "matched": int(ok.sum()), "same_age_pct": float((m["A_AGE_r"] == m["A_AGE"])[ok].mean() * 100), "same_spm_id_pct": float((m["SPM_ID_r"] == m["SPM_ID"])[ok].mean() * 100),
                "same_children_spm_pct": float((m["sk"] == m["rsk"])[kid].mean() * 100), "same_children_tax_pct": float((m["tk"] == m["rtk"])[kid].mean() * 100),
                "same_wage_pct": float((m["WSAL_VAL_r"] == m["WSAL_VAL"])[ok].mean() * 100), "model_wage_equal_pct": float((np.abs(m["modelwage"] - m["WSAL_VAL_r"]) < 1)[ok].mean() * 100),
                "tax4_file_by_MARSUPWT": float(m.loc[kid & (m["tk"] >= 4), "MARSUPWT"].sum() / m.loc[kid, "MARSUPWT"].sum() * 100), "tax4_survey_by_MARSUPWT": float(m.loc[kid & (m["rtk"] >= 4), "MARSUPWT"].sum() / m.loc[kid, "MARSUPWT"].sum() * 100),
                "spm4_file_by_MARSUPWT": float(m.loc[kid & (m["sk"] >= 4), "MARSUPWT"].sum() / m.loc[kid, "MARSUPWT"].sum() * 100),
                "start_over_spm_weight": [float(v) for v in (m["start"] / m["SPM_WEIGHT_r"])[ok & (m["SPM_WEIGHT_r"] > 0)].quantile([0.01, 0.25, 0.5, 0.75, 0.99])],
            }
    (out / f"{key}.json").write_text(json.dumps(res, default=float))


def look(out):
    """What a target record and the release's own notes hold."""
    api = "https://huggingface.co/api/datasets/policyengine/populace-us/tree/main/releases/microcosm-us-2024-national/"
    for part in ("p2", "p3"):
        key, h5, _ = FILES[part]
        folder = h5.split("/")[0]
        ls = json.load(urllib.request.urlopen(api + folder))
        print(key, [(x["path"].split("/")[-1], x.get("size")) for x in ls])
        for x in ls:
            n = x["path"].split("/")[-1]
            if n.endswith(".json") and x.get("size", 0) < 3e6 and any(t in n for t in ("manifest", "release", "summary", "build")):
                t = json.load(open(get(HF + folder + "/" + n, key + n)))
                s = json.dumps(t)
                print(key, n, list(t)[:40])
                for w in ("policyengine_us", "policyengine-us", "git_commit", "build_commit", "target_loss"):
                    i = s.find(w)
                    print("   ", w, s[max(0, i - 60) : i + 160] if i >= 0 else None)
        d = json.load(open(get(HF + folder + "/calibration_diagnostics.json", key + "d.json")))
        seen = {}
        for t in d["targets"]:
            m = t["target_name"].split("@")[0].split(".")
            q = (m[0], m[2] if m[0] == "irs_soi" else m[1], m[3] if m[0] == "irs_soi" and len(m) > 3 else "", m[-1])
            if q not in seen:
                seen[q] = {a: t.get(a) for a in ("target_name", "entity", "measure", "filter", "compiled_target", "period", "metadata")}
        (out / f"look-{key}.json").write_text(json.dumps(list(seen.values()), default=str))
        full = [[t["target_name"], json.dumps(t.get("measure"), default=str), json.dumps(t.get("filter"), default=str), t["target"], t["initial_estimate"], t["final_estimate"], t["target_loss_weight_share"], t["target_loss_scale"]] for t in d["targets"]]
        pd.DataFrame(full, columns=["name", "measure", "filter", "target", "start", "final", "share", "scale"]).to_csv(out / f"rows-{key}.csv.gz", index=False)


if __name__ == "__main__":
    part, out = sys.argv[1], Path(sys.argv[2])
    if part in FILES:
        national(part, out)
    elif part == "p4":
        census(out)
    else:
        look(out)
    say("end")

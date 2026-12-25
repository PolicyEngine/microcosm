"""Read public US files next to the Census person files, run the country model, save totals. usage: score.py <part> <output folder>"""

import gc
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
T0 = time.time()
N = "releases/microcosm-us-2024-national/"
FILES = {
    "S": (N + "populace-us-2024-spm-20260915/populace_us_2024.h5", "0ff35303e4e5c10bf1cfb2da8f65c83d7dfa9ab3", "6496cc4393d4"),
    "N": (N + "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "2155df16b8cae2c30b30000355835a3a2d2c2a19", "23f749c8"),
    "F": (N + "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", "5d986da457223e7546cdee72e6d53ebf2aba4167", ""),
}
PINS = {
    2022: ("2023/march/asecpub23csv.zip", "d2e000250782adfbdd7f29c82b66d866591a30f0d330496698ec19f9c784ce11", "pppub23.csv"),
    2023: ("2024/march/asecpub24csv.zip", "cdb39cdac34bef99dd0940ab28e306f692404c2eea44d85dfd634214872a0a09", "pppub24.csv"),
    2024: ("2025/march/asecpub25csv.zip", "318845a2b5e0034eb2973898de1738f4df0025727de38499e7669cb9c0deef0b", "pppub25.csv"),
    2025: ("2026/march/asecpub26csv.zip", "fe819d0d2fc4470c282e76c247b8aa8b6054811619730307e9f2fe6186707d93", "pppub26.csv"),
}
BASE = 2024
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
CODES = ["SUR_SC1", "SUR_SC2", "DST_SC1", "DST_SC2", "DST_SC1_YNG", "DST_SC2_YNG", "DIS_SC1", "DIS_SC2", "OI_OFF", "RESNSS1", "RESNSS2", "PAW_TYP"]
WANT = ["PERIDNUM", "MARSUPWT", "A_AGE", "PTOTVAL", "WSAL_VAL", "SEMP_VAL", "FRSE_VAL", "SS_VAL", "SSI_VAL", "PAW_VAL", "VET_VAL", "SRVS_VAL", "SUR_VAL1", "SUR_VAL2", "DSAB_VAL", "DIS_VAL1", "DIS_VAL2", "UC_VAL", "WC_VAL", "INT_VAL", "DIV_VAL", "RNT_VAL", "PNSN_VAL", "ANN_VAL", "DST_VAL1", "DST_VAL2", "DST_VAL1_YNG", "DST_VAL2_YNG", "DBTN_VAL", "ED_VAL", "CSP_VAL", "FIN_VAL", "OI_VAL", "CAP_VAL"] + CODES


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:6.0f}s {peak:5.1f}G]", *words, flush=True)


def census(year):
    """One year's Census person file, listed columns only, kept beside the work folder."""
    import pandas as pd

    keep = Path.cwd() / f"census-{year}.pkl"
    if keep.exists():
        return pd.read_pickle(keep)
    place, want, member = PINS[year]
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
    with zipfile.ZipFile(z) as a:
        inside = [n for n in a.namelist() if n.endswith(member)][0]
        with a.open(inside) as f:
            have = f.readline().decode().strip().replace('"', "").split(",")
        with a.open(inside) as f:
            t = pd.read_csv(f, usecols=[c for c in WANT if c in have], dtype={"PERIDNUM": str})
    z.unlink()
    t.to_pickle(keep)
    say("census", year, len(t), [c for c in WANT if c not in have])
    return t


def fetch(f):
    from huggingface_hub import hf_hub_download

    name, revision, want = FILES[f]
    path = hf_hub_download("policyengine/populace-us", name, repo_type="dataset", revision=revision)
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if not sha.startswith(want):
        raise ValueError("unexpected file")
    return path, sha


def text(s):
    return s.map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).str.strip()


def join(person, names):
    """The listed Census columns for every record, by the record's own number and year."""
    key, year = text(person["PERIDNUM"]), person["source_year"].astype(int)
    out = pd.DataFrame(0.0, index=person.index, columns=names)
    found = np.zeros(len(person), bool)
    for y in sorted(set(year)):
        c = census(int(y)).drop_duplicates("PERIDNUM").set_index("PERIDNUM")
        m = (year == y).to_numpy()
        at = c.index.get_indexer(key[m])
        found[np.flatnonzero(m)[at >= 0]] = True
        for n in names:
            v = c[n].to_numpy(float)
            out.loc[m, n] = np.where(at >= 0, v[at], 0.0)
    return out, found


def second(person):
    return text(person["person_support_channel"]).to_numpy() != "asec"


# ---------------------------------------------------------------- totals
def add(x, w):
    x = np.nan_to_num(np.asarray(x, float))
    return [float((x * w).sum()), float(w[x != 0].sum()), int((x != 0).sum())]


def table(folder):
    out = {"census": {}, "files": {}}
    for y in PINS:
        c = census(y)
        w = c["MARSUPWT"].to_numpy(float) / 100
        own = {n: add(c[n], w) for n in c.columns if n.endswith("VAL") or "_VAL" in n}
        own["people"] = float(w.sum())
        for code, value in (("SUR_SC1", "SUR_VAL1"), ("SUR_SC2", "SUR_VAL2"), ("OI_OFF", "OI_VAL"), ("DST_SC1", "DST_VAL1"), ("DST_SC1_YNG", "DST_VAL1_YNG"), ("PAW_TYP", "PAW_VAL")):
            if code in c and value in c:
                own[code] = {int(k): add(c[value].where(c[code] == k, 0), w) for k in sorted(set(c[code].fillna(0).astype(int)))}
        items = [n for n in ("WSAL_VAL", "SEMP_VAL", "FRSE_VAL", "SS_VAL", "SSI_VAL", "PAW_VAL", "VET_VAL", "SRVS_VAL", "DSAB_VAL", "UC_VAL", "WC_VAL", "INT_VAL", "DIV_VAL", "RNT_VAL", "PNSN_VAL", "ANN_VAL", "DBTN_VAL", "ED_VAL", "CSP_VAL", "FIN_VAL", "OI_VAL") if n in c]
        gap = c["PTOTVAL"].astype(float) - c[items].astype(float).fillna(0).sum(axis=1)
        own["gap"] = {"items": items, "zero": float((gap.abs() < 1).mean()), "sum": float((gap * w).sum())}
        out["census"][y] = own
    for f in FILES:
        path, sha = fetch(f)
        with pd.HDFStore(path, "r") as s:
            person, home = s["person"], s["household"].set_index("household_id")["household_weight"]
        w = home.reindex(person["person_household_id"]).to_numpy(float)
        two, year = second(person), person["source_year"].astype(int).to_numpy()
        got, found = join(person, ["SRVS_VAL", "FIN_VAL", "ED_VAL", "PTOTVAL", "SS_VAL", "SUR_SC1", "SUR_VAL1", "SUR_VAL2", "SUR_SC2"])
        age = person["age"].to_numpy(float)
        row = {"sha": sha, "rows": len(person), "found": float(found.mean()), "same": float((got["SS_VAL"].to_numpy() == person["SS_VAL"].fillna(0).to_numpy(float)).mean()), "years": {int(y): float(w[year == y].sum()) for y in sorted(set(year))}, "columns": {}, "joined": {}, "stored": [c for c in ("survivor_benefits", "financial_assistance", "SRVS_VAL", "FIN_VAL") if c in person]}
        for name, m in (("one", ~two), ("two", two)):
            p, v = person[m], w[m]
            row["columns"][name] = {c: add(p[c], v) for c in p.columns if p[c].dtype.kind in "fi" and not c.endswith("_id") and (p[c].dtype.kind == "f" or "VAL" in c)}
            row["joined"][name] = {c: add(got[c][m], v) for c in ("SRVS_VAL", "FIN_VAL", "ED_VAL", "PTOTVAL", "SS_VAL")}
            row["joined"][name]["codes"] = {int(k): add(got["SUR_VAL1"][m].where(got["SUR_SC1"][m] == k, 0), v) for k in sorted(set(got["SUR_SC1"].astype(int)))}
            row["joined"][name]["people"] = float(v.sum())
            parts = [c for c in ("social_security_retirement", "social_security_survivors", "social_security_dependents", "social_security_disability")]
            q = p[parts].fillna(0).to_numpy(float) > 0
            a, any_ = age[m], q.any(axis=1)
            row["joined"][name]["kinds"] = {
                "any": float(v[any_].sum()), "old": float(v[any_ & (a >= 65)].sum()), "under 62": float(v[any_ & (a < 62)].sum()), "under 18": float(v[any_ & (a < 18)].sum()),
                "own": float(v[got["SS_VAL"][m].to_numpy() > 0].sum()), "own old": float(v[(got["SS_VAL"][m].to_numpy() > 0) & (a >= 65)].sum()), "all old": float(v[a >= 65].sum()),
                **{c: float(v[q[:, i]].sum()) for i, c in enumerate(parts)}, "several": float(v[q.sum(axis=1) > 1].sum()), "retirement under 62": float(v[q[:, 0] & (a < 62)].sum()),
            }
        out["files"][f] = row
        say("file", f, row["found"], row["same"])
        del person, got
        gc.collect()
    (folder / "table.json").write_text(json.dumps(out))


KINDS = ["social_security_retirement", "social_security_survivors", "social_security_dependents", "social_security_disability"]


def plain(tables, f):
    """Take the listed columns back to one common factor, total held."""
    from huggingface_hub import hf_hub_download

    name, revision, _ = FILES[f]
    d = json.loads(Path(hf_hub_download("policyengine/populace-us", str(Path(name).parent / "calibration_diagnostics.json"), repo_type="dataset", revision=revision)).read_text())
    k = d["build"]["support_value_repairs"]["social_security_components"]["components"]
    person = tables["person"]
    w = tables["household"].set_index("household_id")["household_weight"].reindex(person["person_household_id"]).to_numpy(float)
    before = {c: float((person[c].fillna(0).to_numpy(float) * w).sum()) for c in KINDS}
    for c in KINDS:
        person[c] = person[c].fillna(0).to_numpy(float) / k[c]["factor"]
    after = {c: float((person[c].to_numpy(float) * w).sum()) for c in KINDS}
    one_factor = sum(before.values()) / sum(after.values())
    for c in KINDS:
        person[c] = person[c].to_numpy(float) * one_factor
    return {"before": before, "after": after, "one": one_factor}


def solve(tables, want):
    """Move the household weights as little as possible so that the wanted counts hold and every other stored total stays."""
    person, home = tables["person"], tables["household"]
    ids = pd.Index(home["household_id"])
    n = len(ids)
    w0 = home["household_weight"].to_numpy(float)
    at = ids.get_indexer(person["person_household_id"])
    cols, names, goal = [], [], []

    def put(name, x, target=None):
        x = np.asarray(x, float)
        if (x != 0).sum() < 300:
            return
        total = float((x * w0).sum())
        size = max(abs(total), float((np.abs(x) * w0).sum()) * 0.05)
        cols.append((x / size).astype(np.float32))
        names.append(name)
        goal.append((total if target is None else target) / size)

    up = lambda x: np.bincount(at, weights=np.nan_to_num(np.asarray(x, float)), minlength=n)
    put("homes", np.ones(n))
    for s in sorted(set(home["state_fips"])):
        put(f"state {s}", home["state_fips"].to_numpy() == s)
    age = person["age"].to_numpy(float)
    girl = person["is_female"].to_numpy(float) > 0
    ends = [0, 5, 12, 18, 25, 35, 45, 55, 62, 65, 70, 75, 80, 85, 200]
    for a, b in zip(ends, ends[1:]):
        for g in (True, False):
            put(f"age {a} {g}", up((age >= a) & (age < b) & (girl == g)))
    size = np.bincount(at, minlength=n)
    for k in range(1, 7):
        put(f"size {k}", size == k)
    has = person[KINDS].fillna(0).to_numpy(float).sum(axis=1) > 0
    put("old with", up(has & (age >= 65)), want["old"])
    put("young with", up(has & (age < 65)), want["young"])
    put("sum", up(person[KINDS].fillna(0).sum(axis=1)))
    put("sum old", up(person[KINDS].fillna(0).sum(axis=1) * (age >= 65))) if want.get("hold") else None
    second_ = second(person)
    put("second half", up(second_))
    for t in ("person", "tax_unit", "spm_unit"):
        table = tables[t]
        if t == "person":
            place = at
        else:
            place = ids.get_indexer(person.drop_duplicates(f"person_{t}_id").set_index(f"person_{t}_id")["person_household_id"].reindex(table[f"{t}_id"]))
            put(f"{t}s", np.bincount(place, minlength=n))
        for c in table.columns:
            if c in KINDS or c in ("age",) or c.endswith("_id") or c.endswith("weight") or c[0].isupper() or table[c].dtype.kind not in "fub":
                continue
            x = np.nan_to_num(table[c].to_numpy(float))
            put(f"{t} {c}", np.bincount(place, weights=x, minlength=n))
            if table[c].dtype.kind == "f" and np.any(x > 0) and np.any(x == 0):
                put(f"{t} {c} n", np.bincount(place, weights=(x != 0).astype(float), minlength=n))
    X = np.stack(cols, axis=1)
    del cols
    goal = np.array(goal)
    m = X.shape[1]
    b = np.zeros(m)
    ridge = 1e-6
    scale = 1.0

    def state(b):
        r = np.clip(X @ b, -1.6, 1.6)
        w = w0 * np.exp(r)
        return w, goal - (X.T @ w) - ridge * b, float(w.sum() - goal @ b + ridge / 2 * b @ b)

    w, g, value = state(b)
    for turn in range(60):
        H = np.zeros((m, m))
        for a in range(0, n, 50000):
            Z = X[a : a + 50000].astype(float)
            H += Z.T @ (Z * w[a : a + 50000, None])
        H[np.diag_indices(m)] += ridge + 1e-9
        d = np.linalg.solve(H, g)
        t = 1.0
        while t > 1e-4:
            w2, g2, v2 = state(b + t * d)
            if v2 <= value + 1e-9:
                break
            t /= 2
        b, w, g, value = b + t * d, w2, g2, v2
        if np.abs(g).max() < 1e-4:
            break
    left = goal - X.T @ w
    worst = sorted(zip(np.abs(left), names), reverse=True)[:12]
    r = w / w0
    home["household_weight"] = w
    return {"limits": m, "turns": turn + 1, "worst": [[float(a), b_] for a, b_ in worst], "ratio": [float(q) for q in np.quantile(r, [0, 0.01, 0.1, 0.5, 0.9, 0.99, 1])], "effective": [float(w0.sum() ** 2 / (w0**2).sum()), float(w.sum() ** 2 / (w**2).sum())], "distance": float((w0 * np.abs(r - 1)).sum() / w0.sum())}


# ---------------------------------------------------------------- model runs
def one(part, number, folder):
    plan = json.loads((HERE / "plan.json").read_text())[part]
    run = plan["runs"][number]
    label, mark, year, f = run["n"], run["t"], run["y"], plan["f"]
    versions = {p: metadata.version(p) for p in ("policyengine-us", "policyengine-core", "spm-calculator", "numpy", "pandas")}
    path, sha = fetch(f)
    stamp = {"label": label, "run": run, "file": FILES[f][0], "sha256": sha, "versions": versions, "commit": os.environ.get("GITHUB_SHA"), "github run": os.environ.get("GITHUB_RUN_ID"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    say(stamp)
    from policyengine_us import Microsimulation
    from policyengine_us.data import economic_assumptions as ea
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    ea._get_default_end_year = lambda *a, **k: 2026
    whole = USSingleYearDataset(file_path=path)
    tables = {k: t.reset_index(drop=True) for k, t in zip(whole.table_names, whole.tables)}
    if plan.get("share"):
        keep = set(tables["household"]["household_id"].sample(frac=plan["share"], random_state=3))
        tables["household"] = tables["household"][tables["household"]["household_id"].isin(keep)].reset_index(drop=True)
        person = tables["person"] = tables["person"][tables["person"]["person_household_id"].isin(keep)].reset_index(drop=True)
        for g in GROUPS[1:]:
            tables[g] = tables[g][tables[g][f"{g}_id"].isin(set(person[f"person_{g}_id"]))].reset_index(drop=True)
    person = tables["person"]
    w0 = tables["household"].set_index("household_id")["household_weight"].reindex(person["person_household_id"]).to_numpy(float)
    put = {}
    if set(mark) & set("a"):
        got, found = join(person, ["SRVS_VAL", "FIN_VAL", "SUR_SC1", "SUR_SC2", "SUR_VAL1", "SUR_VAL2"])
        two = second(person)
        a, b = got["SRVS_VAL"].to_numpy(float).copy(), got["FIN_VAL"].to_numpy(float).copy()
        if "p" in mark:  # second half: other codes only
            left = sum(np.where(got[f"SUR_SC{i}"].isin([1, 2, 3, 4, 5, 8, 9]), 0, got[f"SUR_VAL{i}"]) for i in (1, 2))
            a = np.where(two, np.minimum(left, a), a)
        if "n" in mark:  # first half only
            a[two] = b[two] = 0
        if "l" in mark:
            a[:] = 0
        if "j" in mark:
            b[:] = 0
        for name, x in (("survivor_benefits", a), ("financial_assistance", b)):
            if name in person:
                raise ValueError("column is there already")
            person[name] = x
            put[name] = add(x, w0)
        put["found"] = float(found.mean())
    if "w" in mark:  # other codes of two reported items, both halves
        got2, _ = join(person, [f"{a}{i}" for a in ("DIS_VAL", "DIS_SC") for i in (1, 2)] + [f"{a}{i}" for a in ("DST_VAL", "DST_SC") for i in ("1", "2", "1_YNG", "2_YNG")])
        x = sum(got2[f"DIS_VAL{i}"].where(got2[f"DIS_SC{i}"] == 1, 0) for i in (1, 2)).to_numpy(float)
        z = sum(got2[f"DST_VAL{i}"].where(got2[f"DST_SC{i}"] == 7, 0) for i in ("1", "2", "1_YNG", "2_YNG")).to_numpy(float) * ~second(person)
        person["workers_compensation"] = person["workers_compensation"].fillna(0).to_numpy(float) + x
        person["tax_exempt_ira_distributions"] = person["tax_exempt_ira_distributions"].fillna(0).to_numpy(float) + z
        put["code one"], put["code seven"] = add(x, w0), add(z, w0)
    if "i" in mark:  # first half: the rest of one reported item
        one_ = ~second(person)
        rest = np.maximum(person["INT_VAL"].fillna(0).to_numpy(float) - person["taxable_interest_income"].fillna(0).to_numpy(float) - person["tax_exempt_interest_income"].fillna(0).to_numpy(float), 0) * one_
        person["tax_exempt_interest_income"] = person["tax_exempt_interest_income"].fillna(0).to_numpy(float) + rest
        put["rest"] = add(rest, w0)
    if "t" in mark:
        put["plain"] = plain(tables, f)
        person = tables["person"]
    if "s" in mark:
        put["solve"] = solve(tables, plan["want"])
        say("solved", put["solve"]["turns"])
    rows = {"poor": [], "deep": [], "people": [], "kids": [], "old": [], "id": [], "cluster": [], "state": []}
    sums = {}
    for block in np.array_split(tables["household"]["household_id"].to_numpy(), run.get("blocks", plan.get("blocks", 3))):
        keep = set(block)
        p = person[person["person_household_id"].isin(keep)].reset_index(drop=True)
        cut = {"person": p, "household": tables["household"][tables["household"]["household_id"].isin(keep)].reset_index(drop=True)}
        for g in GROUPS[1:]:
            cut[g] = tables[g][tables[g][f"{g}_id"].isin(set(p[f"person_{g}_id"]))].reset_index(drop=True)
        s = Microsimulation(dataset=USSingleYearDataset(**cut, time_period=BASE))
        if "takes_up_wic_if_eligible" not in p and "would_claim_wic" in p and "would_claim_wic" not in s.tax_benefit_system.variables:
            for m in range(1, 13):
                s.set_input("takes_up_wic_if_eligible", f"{year}-{m:02d}", p["would_claim_wic"].to_numpy(bool))
        if not np.array_equal(np.asarray(s.populations["person"].ids), p["person_id"].to_numpy()):
            raise ValueError("people in another order")
        get = lambda n: np.asarray(s.calculate(n, year).values)
        uid = np.asarray(s.populations["spm_unit"].ids)
        at = pd.Series(np.arange(len(uid)), index=uid).reindex(p["person_spm_unit_id"]).to_numpy()
        w, age = get("person_weight").astype(float), get("age").astype(float)
        people = lambda x: np.bincount(at, weights=np.asarray(x, float), minlength=len(uid))
        first = p.drop_duplicates("person_spm_unit_id").set_index("person_spm_unit_id").reindex(uid)
        home = cut["household"].set_index("household_id").reindex(first["person_household_id"])
        rows["id"].append(uid.astype(np.int64))
        rows["poor"].append(get("spm_unit_is_in_spm_poverty") > 0)
        rows["deep"].append(get("spm_unit_is_in_deep_spm_poverty") > 0)
        for name, x in (("people", w), ("kids", w * (age < 18)), ("old", w * (age >= 65))):
            rows[name].append(people(x))
        rows["cluster"].append(home["household_source_id"].to_numpy())
        rows["state"].append(home["state_fips"].to_numpy(int))
        for n in ("household_net_income", "household_benefits", "household_tax", "household_market_income", "adjusted_gross_income", "income_tax", "state_income_tax", "eitc", "ctc", "social_security", "ssi", "snap", "tanf", "wic", "housing_assistance", "spm_unit_capped_housing_subsidy", "spm_unit_energy_subsidy", "medicaid_cost", "chip", "aca_ptc", "spm_unit_net_income", "survivor_benefits", "financial_assistance", "veterans_benefits", "miscellaneous_income"):
            if n in s.tax_benefit_system.variables:
                r = s.calculate(n, year)
                q = sums.setdefault(n, [0.0, 0.0])
                q[0] += float(r.sum())
                q[1] += float((r > 0).sum())
        del s, cut, p
        gc.collect()
        say("block", len(rows["id"]))
    u = {k: np.concatenate(v) for k, v in rows.items()}
    np.savez(Path.cwd() / f"units-{label}.npz", **{k: (v if v.dtype.kind != "O" else v.astype(str)) for k, v in u.items()})
    out = {}
    for flag in ("poor", "deep"):
        for who in ("people", "kids", "old"):
            out[f"{flag} {who}"] = [float((u[who] * u[flag]).sum() / u[who].sum()), float((u[who] * u[flag]).sum())]
    base = Path.cwd() / f"units-{run['against']}.npz" if run.get("against") else None
    pair = {}
    if base is not None and base.exists():
        b = dict(np.load(base, allow_pickle=False))
        if not np.array_equal(b["id"], u["id"]):
            raise ValueError("units differ")
        group = pd.factorize(u["cluster"].astype(str))[0]
        for flag in ("poor", "deep"):
            for who in ("people", "kids", "old"):
                total = u[who].sum()
                r1, r0 = (u[who] * u[flag]).sum() / total, (b[who] * b[flag]).sum() / b[who].sum()
                d = u[who] * (u[flag].astype(float) - r1) - b[who] * (b[flag].astype(float) - r0) * total / b[who].sum()
                g = np.bincount(group, weights=d)
                k = len(g)
                pair[f"{flag} {who}"] = [float(r1 - r0), float(np.sqrt(k / (k - 1) * ((g - g.mean()) ** 2).sum()) / total), float(np.maximum(d, 0).sum()), float(np.minimum(d, 0).sum())]
    (folder / f"row-{label}.json").write_text(json.dumps({"stamp": stamp, "put": put, "out": out, "pair": pair, "sums": sums, "rows": {k: len(t) for k, t in tables.items()}}, default=str))
    say("done", label)


def main():
    global np, pd
    part, folder = sys.argv[1], Path(sys.argv[2])
    plan = json.loads((HERE / "plan.json").read_text())[part]
    if plan.get("notes"):
        from huggingface_hub import hf_hub_download

        out = {}
        for f, (name, revision, _) in FILES.items():
            try:
                d = json.loads(Path(hf_hub_download("policyengine/populace-us", str(Path(name).parent / "calibration_diagnostics.json"), repo_type="dataset", revision=revision)).read_text())
                got = []

                def walk(o, at):
                    if isinstance(o, dict):
                        for k, v in o.items():
                            if k in plan["notes"]:
                                got.append([f"{at}/{k}", v])
                            else:
                                walk(v, f"{at}/{k}")
                    elif isinstance(o, list) and len(o) < 200:
                        for i, v in enumerate(o):
                            walk(v, f"{at}[{i}]")

                walk(d, "")
                rows = [r for k in d for r in (d[k] if isinstance(d[k], list) else []) if isinstance(r, dict) and any(w in json.dumps(r).lower() for w in plan["words"])]
                out[f] = {"keys": list(d), "got": got, "rows": rows[:400]}
            except Exception as e:
                out[f] = repr(e)[:300]
        (folder / "notes.json").write_text(json.dumps(out))
        return
    if plan.get("mix"):
        import numpy as np
        import pandas as pd
        from huggingface_hub import hf_hub_download

        globals().update(np=np, pd=pd)
        out = {}
        for f in FILES:
            path, sha = fetch(f)
            name, revision, _ = FILES[f]
            k = json.loads(Path(hf_hub_download("policyengine/populace-us", str(Path(name).parent / "calibration_diagnostics.json"), repo_type="dataset", revision=revision)).read_text())["build"]["support_value_repairs"]["social_security_components"]["components"]
            with pd.HDFStore(path, "r") as h:
                person, home = h["person"], h["household"].set_index("household_id")["household_weight"]
            w = home.reindex(person["person_household_id"]).to_numpy(float)
            two = second(person)
            x = person[KINDS].fillna(0).to_numpy(float) / np.array([k[c]["factor"] for c in KINDS])
            goal = np.array([k[c]["target"] for c in KINDS])
            start = np.array([k[c]["initial_estimate"] for c in KINDS])
            many = two & ((x > 0).sum(axis=1) == 4)
            told = (x[~two] * w[~two, None]).sum(axis=0)
            mix = told / told.sum()
            y = x.copy()
            y[many] = x[many].sum(axis=1, keepdims=True) * mix
            row = {"kinds": KINDS, "goal": goal.tolist(), "start": start.tolist(), "mix": mix.tolist()}
            for name_, v in (("now", x), ("new", y)):
                tot = (v * w[:, None]).sum(axis=0)
                fac = goal / tot
                single = (v > 0).sum(axis=1) == 1
                row[name_] = {"total": tot.tolist(), "factor": fac.tolist(), "single people": [float(w[single & (v[:, i] > 0)].sum()) for i in range(4)], "single mean": [float((v[:, i] * w)[single].sum() / max(w[single & (v[:, i] > 0)].sum(), 1)) for i in range(4)], "scaled mean": [float(fac[i] * (v[:, i] * w)[single].sum() / max(w[single & (v[:, i] > 0)].sum(), 1)) for i in range(4)]}
                a = v * fac
                was, now = v.sum(axis=1), a.sum(axis=1)
                row[name_]["moved"] = {str(q): float(w[(was > 0) & (now > q * was)].sum()) for q in (1.5, 2, 3, 5)}
                row[name_]["above 60000"] = float(w[now > 60000].sum())
                row[name_]["above 60000 before"] = float(w[was > 60000].sum())
            row["many"] = float(w[many].sum())
            out[f] = row
            say("file", f)
        (folder / "mix.json").write_text(json.dumps(out))
        return
    if plan.get("parts"):
        import numpy as np
        import pandas as pd

        globals().update(np=np, pd=pd)
        out = {}
        for f in FILES:
            path, sha = fetch(f)
            with pd.HDFStore(path, "r") as h:
                person, home = h["person"], h["household"].set_index("household_id")["household_weight"]
            w = home.reindex(person["person_household_id"]).to_numpy(float)
            two = second(person)
            names = ["DSAB_VAL", "DBTN_VAL", "PAW_VAL", "WC_VAL", "INT_VAL", "RNT_VAL", "OI_VAL"] + [f"{a}{i}" for a in ("DIS_VAL", "DIS_SC") for i in (1, 2)] + [f"{a}{i}" for a in ("DST_VAL", "DST_SC") for i in ("1", "2", "1_YNG", "2_YNG")] + ["PAW_TYP"]
            got, _ = join(person, names)
            row = {}
            for half, m in (("one", ~two), ("two", two)):
                g, v = got[m], w[m]
                r = {n: add(g[n], v) for n in names if "VAL" in n}
                r["DIS"] = {int(k): add(sum(g[f"DIS_VAL{i}"].where(g[f"DIS_SC{i}"] == k, 0) for i in (1, 2)), v) for k in range(1, 11)}
                r["DST"] = {int(k): add(sum(g[f"DST_VAL{i}"].where(g[f"DST_SC{i}"] == k, 0) for i in ("1", "2", "1_YNG", "2_YNG")), v) for k in range(1, 8)}
                r["PAW"] = {int(k): add(g["PAW_VAL"].where(g["PAW_TYP"] == k, 0), v) for k in range(0, 4)}
                row[half] = r
            out[f] = {"sha": sha, "row": row}
            say("file", f)
            del person, got
            gc.collect()
        (folder / "parts.json").write_text(json.dumps(out))
        return
    if plan.get("table"):
        import numpy as np
        import pandas as pd

        table(folder)
        return
    bad = 0
    for i, run in enumerate(plan["runs"]):
        say("start", run["n"])
        code = subprocess.run([sys.executable, __file__, "--one", part, str(i), str(folder)], env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"}).returncode
        say("ended", run["n"], code)
        bad += code != 0
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        import numpy as np
        import pandas as pd

        try:
            one(sys.argv[2], int(sys.argv[3]), Path(sys.argv[4]))
        except Exception:
            traceback.print_exc()
            sys.exit(1)
    else:
        main()

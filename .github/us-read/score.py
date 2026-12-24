"""Describe public files by income band. usage: score.py <part> <output folder>   (or: score.py block <folder>)

Totals only: no row, id or single amount is written. The caller seals the output folder.
"""
import gc, hashlib, io, json, os, re, resource, shutil, subprocess, sys, time, traceback
from pathlib import Path

import numpy as np
import pandas as pd

T0 = time.time()
NAT, LOC = "releases/microcosm-us-2024-national/", "releases/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-"
FILES = {  # part: path in the public dataset, sha256, whole file through the model?
    "psep": (NAT + "populace-us-2024-spm-20260915/populace_us_2024.h5", "6496cc4393d4d3c6574f76eca231de5898c803b9067645591fd5c4d3e65aee84", True),
    "pjul": (NAT + "populace-us-2024-buildp-sparse-rmloss100-cae8640-20260728T011454Z/populace_us_2024.h5", "48b9d479fb4fd1c3537f9383ce4697d130b6f618658409d74f6233c43b994c7e", True),
    "pdeca": (NAT + "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "23f749c812fca2c4674a51ec82d9e03c223816d26f72f3617f3856d602647f08", True),
    "pdecb": (NAT + "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", "e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864", False),
    "pnov": (NAT + "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z/microcosm_us_2024.h5", "67a2ed1c0f55a89da7bdbdb23220a3ff5e90098345d34473f83d3ac7986b399e", False),
    "poct": (LOC + "766b7c7-20261017T030317Z/populace_us_2024_acs_local.h5", "3ce781c440a7f933b1d952ff4e9d9f65f4698c64b94d2fad165af0c662838d6c", False),
    "pstd": (LOC + "5e8944bfa-20261205T213746Z/microcosm_us_2024_acs_local.h5", "c5c2f642e63c8e77ad958f60b8d6915401a396cd6d53c4d3e4f13c36ea243cc9", False),
    "pdis": (LOC + "15dab735d-20261218T153440Z/microcosm_us_2024_acs_local.h5", "ea24fb002c04b19ae50055e0ed1ddc3b3e4f5635a385aceb4ba3054047b263c5", False),
    "pcty": (LOC + "15dab735d-20261219T042828Z/microcosm_us_2024_acs_local.h5", "27d7f9ce6ce1d9896cb68ad19b6f8a7462d0b297ef549f33b0a006d81f43f2ec", False),
}
YEAR, CHUNK, BLOCK, FLOOR, SAMPLE = 2024, 250_000, 20_000, 150_000.0, 4_000
UNITS = ("tax_unit", "spm_unit", "family", "marital_unit")
SKIP = "puf_capital_gains_tail_"  # never read further, never printed
WORDS = ("income", "gain", "dividend", "interest", "distribution", "alimony", "pension", "rent", "royalt", "compensation", "wage", "tips", "social_security", "annuit", "winnings", "benefits")
NOT = ("last_year", "expense", "deduction", "contribution", "limit", "tax_", "_tax", "assets", "is_", "has_", "previous", "threshold", "spm_", "parent", "current", "hours", "weeks", "count", "rate", "share", "_id", "mortgage", "premium")
TU = "adjusted_gross_income taxable_income income_tax_before_refundable_credits income_tax net_investment_income_tax alternative_minimum_tax loss_limited_net_capital_gains net_capital_gains tax_unit_is_filer dependent_adjusted_gross_income_unused".split()[:-1]
P = "employment_income irs_employment_income long_term_capital_gains short_term_capital_gains non_sch_d_capital_gains qualified_dividend_income non_qualified_dividend_income taxable_interest_income partnership_s_corp_income self_employment_income sstb_self_employment_income rental_income taxable_pension_income taxable_ira_distributions".split()
BANDS = {"under200k": (-np.inf, 2e5), "200-500k": (2e5, 5e5), "500k-1m": (5e5, 1e6), "1-2m": (1e6, 2e6), "2-5m": (2e6, 5e6), "5-10m": (5e6, 1e7), "10m+": (1e7, np.inf)}
LINES = {"over200k": 2e5, "over500k": 5e5, "over1m": 1e6, "over2m": 2e6, "over5m": 5e6, "over10m": 1e7}


def say(*words):
    print(f"[{time.time() - T0:6.0f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:5.1f}G]", *words, flush=True)


def versions():
    from importlib.metadata import version
    return {p: version(p) for p in ("policyengine-us", "policyengine-core", "numpy", "pandas")}


def fetch(path, sha, folder):
    folder.mkdir(parents=True, exist_ok=True); to = folder / "file.h5"
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-A", "research-check/1.0", "-o", str(to), "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/" + path], check=True)
    h = hashlib.sha256()
    with open(to, "rb") as f:
        while b := f.read(1 << 24): h.update(b)
    assert h.hexdigest() == sha, f"hash {h.hexdigest()}"
    return to


def usable(columns): return [c for c in columns if not str(c).startswith(SKIP)]


def cut(path, whole, work):
    """Keep homes whose positive incomes add up to FLOOR or more (or all homes), and a sample of the rest to check the rule."""
    notes = {}
    with pd.HDFStore(path, "r") as s:
        notes["keys"] = s.keys(); st = s.get_storer("person"); table = bool(getattr(st, "is_table", False)); node = s.get_node("person"); total = int(node.table.nrows if table else node.axis1.nrows)
        house = s["household"]; house = house[usable(house.columns)].reset_index(drop=True); hid = house.household_id.to_numpy(); at = pd.Series(np.arange(len(hid)), index=hid); assert at.index.is_unique
        n, proxy, cols, raw, people = len(hid), np.zeros(len(hid)), None, {}, 0; w = house.household_weight.to_numpy(float)

        def chunk(a):
            c = s.select("person", start=a, stop=a + CHUNK); return c[usable(c.columns)].reset_index(drop=True)

        for a in range(0, total, CHUNK):
            c = chunk(a)
            if cols is None:
                num = c.select_dtypes("number").columns
                cols = [x for x in num if any(k in x for k in WORDS) and not any(k in x for k in NOT)]; notes["income_columns"] = cols; notes["person_columns"] = len(c.columns); say("table format", table, "income columns", len(cols))
            h = at.loc[c.person_household_id.to_numpy()].to_numpy(); v = np.nan_to_num(c[cols].to_numpy(float)); proxy += np.bincount(h, np.maximum(v, 0).sum(1), minlength=n)
            for i, x in enumerate(cols): raw[x] = raw.get(x, 0.0) + float((v[:, i] * w[h]).sum())
            people += len(c); del c, v; gc.collect()
        assert people == total; rng = np.random.default_rng(0); keep = np.ones(n, bool) if whole else proxy >= FLOOR; out = np.flatnonzero(~keep); pick = np.zeros(n, bool)
        if len(out): pick[rng.choice(out, min(SAMPLE, len(out)), replace=False)] = True
        row = np.flatnonzero(keep | pick); block = np.full(n, -1); k = int(np.ceil(len(row) / BLOCK)); block[row] = np.arange(len(row)) * k // len(row)
        notes |= dict(households=n, persons=people, weight=float(w.sum()), kept=int(keep.sum()), sampled=int(pick.sum()), blocks=k, raw_totals_bn={x: round(v / 1e9, 2) for x, v in raw.items()})
        parts = {b: [] for b in range(k)}
        for a in range(0, people, CHUNK):
            c = chunk(a); b = block[at.loc[c.person_household_id.to_numpy()].to_numpy()]
            for x in np.unique(b[b >= 0]): parts[x].append(c[b == x].copy())
            del c; gc.collect()
        tables = {u: s[u] for u in UNITS}
        for u in UNITS: tables[u] = tables[u][usable(tables[u].columns)].reset_index(drop=True)
        folders = []
        for b in range(k):
            p = pd.concat(parts.pop(b), ignore_index=True); f = work / f"b{b:03d}"; f.mkdir(parents=True); folders.append(f)
            t = {"person": p, "household": house[block == b].reset_index(drop=True)} | {u: tables[u][tables[u][f"{u}_id"].isin(p[f"person_{u}_id"])].reset_index(drop=True) for u in UNITS}
            pd.to_pickle(t, f / "t.pkl"); np.save(f / "sample.npy", hid[(block == b) & pick]); np.save(f / "proxy.npy", np.c_[hid[block == b], proxy[block == b]]); del t, p; gc.collect()
    return notes, folders


def fill(tables, variables):
    got = {}
    for name, t in tables.items():
        for c in t.columns:
            v = variables.get(c)
            if v is None: continue
            m = t[c].isna()
            if not m.any(): continue
            d = v.default_value; d = d.name if hasattr(d, "name") else d; t[c] = t[c].where(~m, d); got[f"{name}.{c}"] = int(m.sum())
            if v.value_type in (int, bool): t[c] = t[c].astype(v.value_type)
    return got


def give_adults(tables):
    """Every SPM unit gets an adult, as the ballot pages' own code does: the engine refuses units without one. Incomes and tax units don't change."""
    p = tables["person"]; age = p["age"].to_numpy(float); u = p.person_spm_unit_id
    head = p["is_household_head"].fillna(False).astype(bool).to_numpy() if "is_household_head" in p else np.zeros(len(p), bool)
    adult = (age >= 18) | ((age >= 15) & head); less = ~u.isin(set(u[adult])).to_numpy(); alone = less & (age >= 15); young = less & (age < 15) & ~u.isin(set(u[alone])).to_numpy()
    if "is_household_head" in p or alone.any(): p["is_household_head"] = head | alone
    home = p[(age >= 18) & ~less].groupby("person_household_id")["person_spm_unit_id"].first(); to = p.person_household_id.map(home); merge = young & to.notna().to_numpy()
    p.loc[merge, "person_spm_unit_id"] = to[merge].astype(u.dtype); drop = set(p.person_household_id[young & ~merge]); p = p[~p.person_household_id.isin(drop)].reset_index(drop=True)
    tables["person"] = p; tables["household"] = tables["household"][~tables["household"].household_id.isin(drop)].reset_index(drop=True)
    for x in UNITS: tables[x] = tables[x][tables[x][f"{x}_id"].isin(p[f"person_{x}_id"])].reset_index(drop=True)
    return {"alone": int(alone.sum()), "merged": int(merge.sum()), "homes_dropped": len(drop)}


def one_block(folder):
    from policyengine_us import Microsimulation
    from policyengine_us.system import system
    folder = Path(folder); tables = pd.read_pickle(folder / "t.pkl"); notes = {"filled": fill(tables, system.variables), "failed": {}}; notes["spm"] = give_adults(tables) if (folder.parent / "local").exists() else None
    path = str(folder / "in.h5")
    import warnings; warnings.filterwarnings("ignore")
    with pd.HDFStore(path, "w") as s:
        for k, t in tables.items(): s.put(k, t, format="fixed")
        s.put("_time_period", pd.Series([YEAR]), format="fixed")
    try: sim = Microsimulation(dataset=path, dataset_end_year=YEAR)
    except TypeError: sim = Microsimulation(dataset=path)
    known = sim.tax_benefit_system.variables; v = lambda n: np.asarray(sim.calculate(n, YEAR).values); person = tables["person"]; house = tables["household"].set_index("household_id")
    assert np.array_equal(v("person_id"), person.person_id.to_numpy()), "row order"
    unit = v("tax_unit_id"); pos = pd.Series(np.arange(len(unit)), index=unit).loc[person.person_tax_unit_id.to_numpy()].to_numpy(); home = np.empty(len(unit), person.person_household_id.dtype); home[pos] = person.person_household_id.to_numpy()
    t = pd.DataFrame({"home": home, "w": v("tax_unit_weight").astype(float)}); assert np.allclose(t.w, house.household_weight.loc[home].to_numpy(float), rtol=1e-5), "weights"
    t["state"] = house.state_fips.loc[home].to_numpy(int)
    if "congressional_district_geoid" in house: t["cd"] = pd.to_numeric(house.congressional_district_geoid, errors="coerce").fillna(-1).loc[home].to_numpy(int)
    for n in TU:
        if n not in known: notes["failed"][n] = "not in the model"; continue
        try: x = v(n).astype(float); assert len(x) == len(t); t[n] = x
        except Exception as e:
            notes["failed"][n] = repr(e)[:300]
            if n == "adjusted_gross_income": raise
    dep = v("is_tax_unit_dependent").astype(bool)
    for n in P:
        if n not in known or known[n].entity.key != "person": notes["failed"][n] = "not a person variable in the model"; continue
        try: t[n] = np.bincount(pos, v(n).astype(float) * ~dep, len(t))
        except Exception as e: notes["failed"][n] = repr(e)[:300]
    if "dependent_adjusted_gross_income" in known and known["dependent_adjusted_gross_income"].entity.key == "person":
        x = v("dependent_adjusted_gross_income").astype(float); d = pd.DataFrame({"x": x, "w": person.person_household_id.map(house.household_weight).to_numpy(float)}); notes["dependents"] = {k: [int((d.x >= z).sum()), float(d.w[d.x >= z].sum()), float((d.w * d.x)[d.x >= z].sum())] for k, z in LINES.items()}
    q = pd.Series(np.load(folder / "proxy.npy")[:, 1], index=np.load(folder / "proxy.npy")[:, 0].astype(home.dtype)); t["proxy"] = q.loc[home].to_numpy(); t["sample"] = np.isin(home, np.load(folder / "sample.npy"))
    notes["versions"] = versions(); t.to_pickle(folder / "units.pkl"); (folder / "notes.json").write_text(json.dumps(notes)); os.remove(path); os.remove(folder / "t.pkl"); say("block done", len(t))


def kish(x):
    x = np.abs(x); return float(x.sum() ** 2 / (x ** 2).sum()) if (x > 0).any() else 0.0


def cell(t, line=None):
    """Weighted totals, records and effective sample for one set of returns."""
    w = t.w.to_numpy(); o = {"returns": float(w.sum()), "records": int((w > 0).sum()), "eff_returns": round(kish(w), 1), "homes": int(t.home.nunique())}
    if not len(t): return o
    x = {n: t[n].to_numpy() for n in TU + P if n in t}
    if "long_term_capital_gains" in x and "short_term_capital_gains" in x:
        g = x["long_term_capital_gains"] + x["short_term_capital_gains"]; x["gains_own"] = np.maximum(g, -3000.0); x["gains_positive"] = np.maximum(g, 0)
        if "non_sch_d_capital_gains" in x: x["gains_own_with_distributions"] = x["gains_own"] + x["non_sch_d_capital_gains"]
    if line: x["agi_over_the_line"] = np.maximum(x["adjusted_gross_income"] - line, 0)
    for n, v in x.items():
        m = v != 0; o[n] = {"sum": float((v * w).sum()), "returns": float(w[m].sum()), "records": int((m & (w > 0)).sum()), "eff": round(kish(v * w), 1)}
        if o[n]["records"] >= 200: s = np.sort(np.abs(v * w))[::-1]; o[n]["top10_share"] = round(float(s[:10].sum() / s.sum()), 3)
    return o


def describe(t, whole):
    a = t.adjusted_gross_income; out = {}
    areas = {"US": np.ones(len(t), bool)} | {str(f): (t.state == f).to_numpy() for f in sorted(t.state.unique())}
    if "cd" in t: areas["cd3617"] = (t.cd == 3617).to_numpy()
    for area, m in areas.items():
        u = t[m]; b = a[m]; out[area] = {k: cell(u[(b >= lo) & (b < hi)]) for k, (lo, hi) in BANDS.items() if whole or k != "under200k"} | {k: cell(u[b >= z], z) for k, z in LINES.items()}
        if whole: out[area]["all"] = cell(u)
        if whole and "tax_unit_is_filer" in u: out[area]["filers"] = cell(u[u.tax_unit_is_filer > 0])
    return out


def levels(part, out):
    path, sha, whole = FILES[part]; base = Path(os.environ["RUNNER_TEMP"]) / "data"; say("free GB", {p: round(shutil.disk_usage(p).free / 1e9) for p in ("/", "/mnt") if os.path.exists(p)})
    f = fetch(path, sha, base); say("hash ok", round(f.stat().st_size / 1e9, 2)); (base / "blocks").mkdir(); (base / "blocks" / "local").touch() if LOC in path else None; notes, folders = cut(f, whole, base / "blocks"); os.remove(f); say("cut", {k: v for k, v in notes.items() if k in ("households", "persons", "kept", "sampled", "blocks")})
    frames, block_notes, errors = [], [], []
    for d in folders:
        r = subprocess.run([sys.executable, __file__, "block", str(d)], capture_output=True, text=True); print(r.stdout[-400:], flush=True)
        if r.returncode:
            errors.append(r.returncode); print(d.name, "failed", r.returncode, r.stderr[-6000:], flush=True); assert len(errors) < 3, "too many failed blocks"; continue
        frames.append(pd.read_pickle(d / "units.pkl")); block_notes.append(json.loads((d / "notes.json").read_text()))
    t = pd.concat(frames, ignore_index=True); a = t.adjusted_gross_income; low = t[t["sample"]]
    check = {"units": len(t), "failed_blocks": len(errors), "agi_over_its_home_income": int((a > t.proxy + 1).sum()), "returns_200k_with_home_income_under_floor": int(((a >= 2e5) & (t.proxy < FLOOR)).sum()), "sampled_units": len(low), "sampled_units_200k": int((low.adjusted_gross_income >= 2e5).sum())}
    deps = {k: np.sum([n["dependents"][k] for n in block_notes], 0).tolist() for k in LINES} if all("dependents" in n for n in block_notes) else None
    filled = {}
    for n in block_notes:
        for k, v in n["filled"].items(): filled[k] = filled.get(k, 0) + v
    res = {"part": part, "file": path, "sha256": sha, "year": YEAR, "versions": block_notes[0]["versions"], "made": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime()), "whole": whole, "notes": notes, "check": check, "failed": block_notes[0]["failed"], "spm": [n["spm"] for n in block_notes], "filled": filled, "dependents_records_returns_agi": deps, "areas": describe(t[~t["sample"]], whole)}
    (out / f"{part}.json").write_text(json.dumps(res)); say("check", check); return 1 if errors else 0


def irs(out):
    """Public IRS tables, one polite request each, and which data file an old package version used."""
    import urllib.request, urllib.error
    base = "https://www.irs.gov/pub/irs-soi/"; keep = out / "irs"; keep.mkdir(); log = {}

    def get(url, name):
        time.sleep(2)
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "research-check/1.0"}), timeout=120) as r: b = r.read()
        except urllib.error.HTTPError as e: log[name] = f"{url} HTTP {e.code}"; return None
        except Exception as e: log[name] = f"{url} {e!r}"; return None
        log[name] = {"url": url, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(), "fetched": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}; return b

    page = get("https://www.irs.gov/statistics/filing-season-statistics", "filing-season-statistics.html"); links = []
    if page: links = sorted(set(re.findall(r'href="([^"]+\.xlsx?)"[^>]*>([^<]*)', page.decode("utf8", "ignore")))); (keep / "filing-season-links.json").write_text(json.dumps(links, indent=1)); (keep / "filing-season-statistics.html").write_bytes(page)
    names = ["23in33ar.xls", "23in14acg.xls", "23in11si.xls", "23in14ar.xls", "23in55cmcsv.csv", "22incd.csv", "23incd.csv"]
    urls = [(base + n, n) for n in names] + [((u if u.startswith("http") else "https://www.irs.gov" + u), u.split("/")[-1]) for u, _ in links if re.search(r"/(24|25)in|2024", u)][:8]
    for url, name in urls:
        b = get(url, name)
        if b is None: continue
        if name.endswith("incd.csv"):
            d = pd.read_csv(io.BytesIO(b), dtype=str); d.columns = [c.upper() for c in d.columns]; d[(d.STATE == "NY")].to_csv(keep / ("ny-" + name), index=False); continue
        (keep / name).write_bytes(b)
        if name.endswith(("xls", "xlsx")):
            try:
                for sheet, d in pd.read_excel(keep / name, sheet_name=None, header=None).items(): d.to_csv(keep / f"{name}.{re.sub('[^A-Za-z0-9]+', '_', str(sheet))}.csv", index=False, header=False)
            except Exception as e: log[name]["parse"] = repr(e)[:200]
    (keep / "log.json").write_text(json.dumps(log, indent=1))
    old = Path("old"); subprocess.run(["uv", "pip", "install", "--quiet", "--no-deps", "--target", str(old), "policyengine==4.4.4"], check=False)
    found = {}
    for f in old.rglob("*"):
        if f.is_file() and f.suffix in (".json", ".toml", ".yaml", ".py") and f.stat().st_size < 3e6:
            x = f.read_text(errors="ignore")
            for m in re.finditer(r"[^\n]{0,160}(enhanced_cps|default_dataset|populace_us|policyengine-us-data)[^\n]{0,200}", x): found.setdefault(str(f.relative_to(old)), []).append(m.group(0).strip()[:360])
    (out / "old-package.json").write_text(json.dumps({k: v[:12] for k, v in found.items()}, indent=1)); print(json.dumps(log)[:3000]); return 0


if __name__ == "__main__":
    if sys.argv[1] == "block": one_block(sys.argv[2]); sys.exit(0)
    try: sys.exit(irs(Path(sys.argv[2])) if sys.argv[1] == "pirs" else levels(sys.argv[1], Path(sys.argv[2])))
    except Exception: traceback.print_exc(); sys.exit(1)

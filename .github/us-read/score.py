"""Run the country model on a public US file under several parameter sets and save totals by band. usage: score.py <part> <output folder>"""

import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
T0 = time.time()
FILE = "releases/microcosm-us-2024-national/populace-us-2024-buildp-sparse-rmloss100-cae8640-20260728T011454Z/populace_us_2024.h5"
SHA = "48b9d479fb4fd1c3537f9383ce4697d130b6f618658409d74f6233c43b994c7e"
TABLE = "https://raw.githubusercontent.com/PolicyEngine/obbba-household-by-household/a7a0a662d2e378846aff7cbcd4e7d4e16a0d9b1b/static/household_tax_income_changes_microcosm_buildp.csv"
YEAR = 2026
UNITS = ("tax_unit", "spm_unit", "family", "marital_unit")
SPAN = "2026-01-01.2026-12-31"


def say(*words):
    print(f"[{time.time() - T0:6.0f}s {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:5.1f}G]", *words, flush=True)


def get(url, to):
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-A", "research-check/1.0", "-o", str(to), url], check=True)
    return hashlib.sha256(Path(to).read_bytes()).hexdigest()


def prepare(folder, blocks, only):
    sha = get("https://huggingface.co/datasets/policyengine/populace-us/resolve/main/" + FILE, folder / "file.h5")
    if sha != SHA:
        raise ValueError("unexpected file")
    say("table", get(TABLE, folder / "table.csv"))
    with pd.HDFStore(folder / "file.h5", "r") as s:
        t = {k: s[k].reset_index(drop=True) for k in ("person", "household") + UNITS}
    say({k: v.shape for k, v in t.items()})
    for i, ids in enumerate(np.array_split(t["household"]["household_id"].to_numpy(), blocks)):
        if i >= only:
            break
        p = t["person"][t["person"]["person_household_id"].isin(set(ids))].reset_index(drop=True)
        cut = {"person": p, "household": t["household"][t["household"]["household_id"].isin(set(ids))].reset_index(drop=True)}
        for u in UNITS:
            cut[u] = t[u][t[u][f"{u}_id"].isin(set(p[f"person_{u}_id"]))].reset_index(drop=True)
        pd.to_pickle(cut, folder / f"b{i}.pkl")


def premium(s):
    """The overtime premium, by the model's own later formula: half the regular rate for hours over 40, all year."""
    v = lambda n: np.asarray(s.calculate(n, YEAR).values, float)
    hours, pay, wage = v("hours_worked_last_week"), v("employment_income"), v("hourly_wage")
    over, under = np.maximum(hours - 40, 0), np.clip(hours, 0, 40)
    paid = 52 * (under + 1.5 * over)
    rate = np.where((pay > 0) & (paid > 0), pay / np.maximum(paid, 1), np.where((v("is_paid_hourly") > 0) & (wage > 0), wage, 0))
    return np.where(v("is_eligible_for_fsla_overtime") > 0, rate * 0.5 * over * 52, 0.0)


def one(name, folder, number):
    from policyengine_core.reforms import Reform
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    plan = json.loads((HERE / "plan.json").read_text())
    values = {k: {SPAN: float("inf") if v == "inf" else v} for k, v in plan["values"][name].items()}
    say("imported")
    if True:
        cut = pd.read_pickle(folder / f"b{number}.pkl")
        kw = {"reform": Reform.from_dict(values, country_id="us")} if values else {}
        s = Microsimulation(dataset=USSingleYearDataset(**cut, time_period=2024), **kw)
        if values:
            at = s.tax_benefit_system.parameters
            for k, v in values.items():
                node = at
                for x in k.replace("]", "").replace("[", ".").split("."):
                    node = node.brackets[int(x)] if x.isdigit() and hasattr(node, "brackets") else (node.children[x] if hasattr(node, "children") and x in node.children else getattr(node, x))
                if node(f"{YEAR}-01-01") != v[SPAN]:
                    raise ValueError(f"not set: {k}")
        say("built")
        ot = premium(s)
        s.set_input("fsla_overtime_premium", YEAR, ot)
        h = lambda n: np.asarray(s.calculate(n, YEAR, map_to="household").values, float)
        d = pd.DataFrame({"id": h("household_id"), "w": h("household_weight")})
        for n in ("income_tax", "state_income_tax", "alternative_minimum_tax", "household_net_income", "medicaid", "chip", "assigned_aca_ptc", "adjusted_gross_income"):
            d[n] = h(n)
        d["premium"] = np.asarray(s.map_result(ot, "person", "household"), float)
        d.to_pickle(folder / f"{name}-{number}.pkl")
        say(name, number, len(d))


def total(x, w, g, k):
    return {"all": float((x * w).sum() / 1e9)} | {b: float((x * w)[g == i].sum() / 1e9) for i, b in enumerate(k)}


def describe(name, folder, whole, out, blocks):
    d = pd.concat([pd.read_pickle(folder / f"{name}-{i}.pkl") for i in range(blocks)], ignore_index=True)
    t = pd.read_csv(folder / "table.csv").set_index("Household ID").reindex(d["id"].astype(np.int64)).reset_index()
    if t["Household Weight"].isna().any():
        raise ValueError("homes not matched")
    w, m = d["w"].to_numpy(), t["Market Income"].to_numpy(float)
    edges, bands = [0, 5e4, 2e5, 5e5, 1e6], ["under 0", "0-50k", "50-200k", "200-500k", "500k-1m", "1m+"]
    g = np.searchsorted(edges, m, side="right")
    fed, st = d["income_tax"].to_numpy(), d["state_income_tax"].to_numpy()
    res = (d["household_net_income"] + d["medicaid"] + d["chip"] + d["assigned_aca_ptc"]).to_numpy()
    r = {"homes": total(np.ones(len(w)) * 1e3, w, g, bands), "records": np.bincount(g, minlength=6).tolist()}
    r["federal"], r["state"], r["resources"] = (total(x, w, g, bands) for x in (fed, st, res))
    r["minimum tax"] = total(d["alternative_minimum_tax"].to_numpy(), w, g, bands)
    c = lambda n: t[n].to_numpy(float)
    dist = lambda a, b: {"max": float(np.abs(a - b).max()), "over 1": int((np.abs(a - b) > 1).sum()), "sum bn": float(((a - b) * w).sum() / 1e9)}
    r["against table"] = {"weight": dist(w, c("Household Weight")), "federal": dist(fed, c("Baseline Federal Tax Liability")), "resources": dist(res, c("Baseline Net Income")), "agi": dist(d["adjusted_gross_income"].to_numpy(), c("Adjusted Gross Income")), "premium": dist(d["premium"].to_numpy(), c("Overtime Income"))}
    if whole:
        end, endfed = c("Baseline Net Income") + c("Total change in net income"), c("Baseline Federal Tax Liability") + c("Total change in federal tax liability")
        x = end - res
        r["change"], r["federal change"] = total(x, w, g, bands), total(endfed - fed, w, g, bands)
        share = lambda k: [float(100 * w[k & (x > 1)].sum() / w[k].sum()), float(100 * w[k & (x < -1)].sum() / w[k].sum())]
        r["gain lose"] = {"all": share(g > -9)} | {b: share(g == i) for i, b in enumerate(bands)} | {"200k-1m": share((g == 3) | (g == 4))}
        pct = np.divide(x, np.abs(res), out=np.zeros_like(x), where=res != 0) * 100
        o = np.argsort(pct)
        r["middle pct"] = float(pct[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])
        o = np.argsort(m)
        q = np.empty(len(w))
        q[o] = np.cumsum(w[o]) / w.sum()
        cuts = [0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 1.0000001]
        r["by rank"] = {f"{a}-{min(b, 1)}": [float(100 * (x * w)[(q > a) & (q <= b)].sum() / (res * w)[(q > a) & (q <= b)].sum()), float(100 * (x * w)[(q > a) & (q <= b)].sum() / (x * w).sum())] for a, b in zip(cuts[:-1], cuts[1:])}
        s = t["State"].astype(str).to_numpy()
        r["by state"] = {k: [float((x * w)[s == k].sum() / w[s == k].sum()), float(w[s == k].sum())] for k in sorted(set(s))}
    v = {p: metadata.version(p) for p in ("policyengine-us", "policyengine-core", "spm-calculator", "numpy", "pandas")}
    r["stamp"] = {"file": FILE, "sha256": SHA, "table": TABLE, "year": YEAR, "versions": v, "github run": os.environ.get("GITHUB_RUN_ID"), "commit": os.environ.get("GITHUB_SHA"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / f"{name}.json").write_text(json.dumps(r))
    say("done", name)


def main():
    part, out = sys.argv[1], Path(sys.argv[2])
    plan, folder, bad = json.loads((HERE / "plan.json").read_text()), Path.cwd() / "data", 0
    folder.mkdir()
    prepare(folder, plan["blocks"], plan["only"])
    for name in plan["parts"][part]:
        codes = [subprocess.run([sys.executable, __file__, "--one", name, str(folder), str(i)]).returncode for i in range(plan["only"])]
        say("ended", name, codes)
        if not any(codes):
            describe(name, folder, name in plan["whole"], out, plan["only"])
        bad += any(codes)
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    import numpy as np
    import pandas as pd

    try:
        one(sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])) if sys.argv[1] == "--one" else main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)

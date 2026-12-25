"""Run the country model on a public US file and save results by half. usage: score.py <part> <output folder>"""

import gc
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
N = "releases/microcosm-us-2024-national/"
FILES = {
    "N": (N + "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "2155df16b8cae2c30b30000355835a3a2d2c2a19", "23f749c8"),
    "F": (N + "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", "5d986da457223e7546cdee72e6d53ebf2aba4167", ""),
}
BASE = 2024
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
LINES = ["adjusted_gross_income", "income_tax", "income_tax_before_credits", "state_income_tax", "tax_unit_itemizes", "itemized_taxable_income_deductions", "standard_deduction", "deductible_mortgage_interest_tax_unit", "charitable_deduction", "charitable_deduction_for_non_itemizers", "salt_deduction", "medical_expense_deduction", "student_loan_interest_ald", "educator_expense_ald", "health_savings_account_ald", "american_opportunity_credit", "lifetime_learning_credit", "education_tax_credits", "qualified_business_income_deduction", "tip_income_deduction", "eitc", "ctc", "refundable_ctc", "taxable_income", "tax_unit_is_filer", "snap", "tanf", "ssi", "salt_refund_income", "household_net_income"]


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:6.0f}s {peak:5.1f}G]", *words, flush=True)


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


def change(person, mark, w0):
    """Apply the marked trials to the person table and report what moved."""
    put = {}
    one = text(person["person_support_channel"]).to_numpy() == "asec"
    copy1 = ~one & (person["person_support_clone_index"].to_numpy() == 1)

    def note(name, old, new):
        put[name] = {"before": float((old * w0).sum()), "after": float((new * w0).sum()), "holders before": float(w0[old != 0].sum()), "holders after": float(w0[new != 0].sum())}

    if "r" in mark:  # state refunds brought down to the published total
        old = person["salt_refund_income"].to_numpy(float)
        new = old * (4_311_977_000 * 1.08721346938244 / (old * w0).sum())
        note("salt_refund_income", old, new)
        person["salt_refund_income"] = new
    if "g" in mark:  # the first half takes its twin's gifts
        key = person["person_source_id"].to_numpy()
        twin = pd.Series(np.flatnonzero(copy1), index=key[copy1])
        twin = twin[~twin.index.duplicated()].reindex(key[one])
        ok = twin.notna().to_numpy()
        put["twins"] = float(ok.mean())
        for c in ("charitable_cash_donations", "charitable_non_cash_donations"):
            old = person[c].to_numpy(float)
            new = old.copy()
            new[np.flatnonzero(one)[ok]] = old[twin[ok].to_numpy(int)]
            note(c, old, new)
            person[c] = new
    if "l" in mark:  # the copies take what their own record told
        told = {
            "child_support_expense": person["CHSP_VAL"].to_numpy(float),
            "child_support_received": person["CSP_VAL"].to_numpy(float),
            "workers_compensation": person["WC_VAL"].to_numpy(float),
            "disability_benefits": sum(np.where(person[f"DIS_SC{i}"] == 1, 0, person[f"DIS_VAL{i}"]).astype(float) for i in (1, 2)),
        }
        for c, x in told.items():
            old = person[c].to_numpy(float)
            new = np.where(one, old, np.maximum(x, 0))
            note(c, old, new)
            person[c] = new
    return put


def one(part, number, folder):
    plan = json.loads((HERE / "plan.json").read_text())[part]
    run = plan["runs"][number]
    label, mark, year, f = run["n"], run["t"], run["y"], plan["f"]
    versions = {p: metadata.version(p) for p in ("policyengine-us", "policyengine-core", "spm-calculator", "numpy", "pandas")}
    path, sha = fetch(f)
    stamp = {"label": label, "run": run, "share": plan.get("share"), "file": FILES[f][0], "sha256": sha, "versions": versions, "commit": os.environ.get("GITHUB_SHA"), "github run": os.environ.get("GITHUB_RUN_ID"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    say(stamp)
    from policyengine_us import Microsimulation
    from policyengine_us.data import economic_assumptions as ea
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    ea._get_default_end_year = lambda *a, **k: 2026
    whole = USSingleYearDataset(file_path=path)
    tables = {k: t.reset_index(drop=True) for k, t in zip(whole.table_names, whole.tables)}
    if plan.get("share"):
        src = tables["household"]["household_source_id"]
        some = set(pd.Series(src.unique()).sample(frac=plan["share"], random_state=3))
        tables["household"] = tables["household"][src.isin(some)].reset_index(drop=True)
        keep = set(tables["household"]["household_id"])
        person = tables["person"] = tables["person"][tables["person"]["person_household_id"].isin(keep)].reset_index(drop=True)
        for g in GROUPS[1:]:
            tables[g] = tables[g][tables[g][f"{g}_id"].isin(set(person[f"person_{g}_id"]))].reset_index(drop=True)
    person = tables["person"]
    w0 = tables["household"].set_index("household_id")["household_weight"].reindex(person["person_household_id"]).to_numpy(float)
    put = change(person, mark, w0) if mark else {}
    say(put)
    rows = {"poor": [], "deep": [], "people": [], "kids": [], "old": [], "id": [], "cluster": []}
    sums, missing = {}, []
    for block in np.array_split(tables["household"]["household_id"].to_numpy(), plan["blocks"]):
        keep = set(block)
        p = person[person["person_household_id"].isin(keep)].reset_index(drop=True)
        home = tables["household"][tables["household"]["household_id"].isin(keep)].reset_index(drop=True)
        cut = {"person": p, "household": home}
        for g in GROUPS[1:]:
            cut[g] = tables[g][tables[g][f"{g}_id"].isin(set(p[f"person_{g}_id"]))].reset_index(drop=True)
        s = Microsimulation(dataset=USSingleYearDataset(**cut, time_period=BASE))
        if not np.array_equal(np.asarray(s.populations["person"].ids), p["person_id"].to_numpy()):
            raise ValueError("people in another order")
        get = lambda n: np.asarray(s.calculate(n, year).values)
        chan = pd.Series(np.where(text(home["household_support_channel"]) == "asec", 0, 1), index=home["household_id"])
        half = {"person": chan.reindex(p["person_household_id"]).to_numpy(), "household": None}
        for g in ("tax_unit", "spm_unit", "household"):
            ids = np.asarray(s.populations[g].ids)
            hh = p.drop_duplicates(f"person_{g}_id").set_index(f"person_{g}_id", drop=False)["person_household_id"].reindex(ids)
            half[g] = chan.reindex(hh.to_numpy()).to_numpy()
        for n in LINES:
            if n not in s.tax_benefit_system.variables:
                missing.append(n)
                continue
            r = s.calculate(n, year)
            k, v, w = half[s.tax_benefit_system.variables[n].entity.key], np.asarray(r.values, float), np.asarray(r.weights, float)
            q = sums.setdefault(n, np.zeros((3, 2)))
            q += np.array([[(v * w)[k == a].sum() for a in (0, 1)], [w[(k == a) & (v > 0)].sum() for a in (0, 1)], [w[k == a].sum() for a in (0, 1)]])
        uid = np.asarray(s.populations["spm_unit"].ids)
        at = pd.Series(np.arange(len(uid)), index=uid).reindex(p["person_spm_unit_id"]).to_numpy()
        w, age = get("person_weight").astype(float), get("age").astype(float)
        first = p.drop_duplicates("person_spm_unit_id").set_index("person_spm_unit_id").reindex(uid)
        rows["id"].append(uid.astype(np.int64))
        rows["poor"].append(get("spm_unit_is_in_spm_poverty") > 0)
        rows["deep"].append(get("spm_unit_is_in_deep_spm_poverty") > 0)
        for name, x in (("people", w), ("kids", w * (age < 18)), ("old", w * (age >= 65))):
            rows[name].append(np.bincount(at, weights=x, minlength=len(uid)))
        rows["cluster"].append(home.set_index("household_id").reindex(first["person_household_id"])["household_source_id"].to_numpy())
        del s, cut, p
        gc.collect()
        say("block", len(rows["id"]))
    u = {k: np.concatenate(v) for k, v in rows.items()}
    np.savez(Path.cwd() / f"units-{label}.npz", **u)
    out, pair = {}, {}
    for flag in ("poor", "deep"):
        for who in ("people", "kids", "old"):
            out[f"{flag} {who}"] = float((u[who] * u[flag]).sum() / u[who].sum())
    base = Path.cwd() / f"units-{run.get('against')}.npz"
    if base.exists():
        b = dict(np.load(base))
        if not np.array_equal(b["id"], u["id"]):
            raise ValueError("units differ")
        group = pd.factorize(u["cluster"])[0]
        for flag in ("poor", "deep"):
            for who in ("people", "kids", "old"):
                total = u[who].sum()
                g = np.bincount(group, weights=u[who] * (u[flag].astype(float) - b[flag].astype(float)))
                pair[f"{flag} {who}"] = [float(g.sum() / total), float(np.sqrt(len(g) / (len(g) - 1) * ((g - g.mean()) ** 2).sum()) / total)]
    (folder / f"row-{label}.json").write_text(json.dumps({"stamp": stamp, "put": put, "out": out, "pair": pair, "sums": {k: v.tolist() for k, v in sums.items()}, "missing": sorted(set(missing))}, default=str))
    say("done", label)


def main():
    part, folder = sys.argv[1], Path(sys.argv[2])
    plan, bad = json.loads((HERE / "plan.json").read_text())[part], 0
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

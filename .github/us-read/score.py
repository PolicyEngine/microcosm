"""Results on a public file with one column read two ways, by engine version. usage: score.py <part> <output folder>"""

import gc
import gzip
import json
import os
import pickle
import resource
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

HF = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/"
NF = "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z"
HERE = Path(__file__).resolve().parent
MAIN = "policyengine-us @ git+https://github.com/PolicyEngine/policyengine-us@5bbce63e0ce5e2163d738fbee9d0d999e25e1289"
ENG = {
    "n": ([MAIN, "policyengine-core==3.50.1"], None),
    "o": (["policyengine-us==2.247.2", "policyengine-core==3.49.44"], None),
    "t": (["policyengine-us==2.247.2", "policyengine-core==3.49.44"], "extra.txt"),
}
# part: engine, share of homes, only homes with a changed label, every variable, pieces
PART = {
    **{f"p{i}{c}": (e, 1.0, False, False, 120) for i, e in enumerate("not") for c in "ab"},
    "p3": ("n", 1.0, True, True, 12),
    "p7": ("n", 0.02, False, False, 2), "p8": ("t", 0.02, False, False, 2), "p9": ("n", 0.03, True, True, 1),
}
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
Y = 2024
YEARS = (2024, 2026)
T0 = time.time()
BYSTATUS = ["LEGAL_PERMANENT_RESIDENT", "REFUGEE", "ASYLEE", "DEPORTATION_WITHHELD", "TPS"]
LIST = """household_weight age eitc ctc refundable_ctc non_refundable_ctc cdcc american_opportunity_credit refundable_american_opportunity_credit lifetime_learning_credit premium_tax_credit savers_credit recovery_rebate_credit
additional_senior_deduction tip_income_deduction overtime_income_deduction refundable_credits_denied_by_immigration_status eligible_for_refundable_credits filer_can_be_refunded_restricted_credits
income_tax income_tax_before_credits income_tax_refundable_credits income_tax_non_refundable_credits income_tax_before_refundable_credits adjusted_gross_income taxable_income tax_unit_itemizes tax_unit_is_filer files_return_for_aca_ptc
state_income_tax household_state_income_tax state_refundable_credits household_refundable_tax_credits household_tax_before_refundable_credits household_refundable_state_tax_credits local_income_tax
snap is_snap_eligible is_snap_immigration_status_eligible medicaid medicaid_enrolled is_medicaid_eligible is_medicaid_immigration_status_eligible chip chip_enrolled is_chip_eligible medicare_enrolled aca_ptc assigned_aca_ptc is_aca_ptc_eligible enrolls_in_aca_marketplace person_receives_aca basic_health_program_enrolled
ssi is_ssi_eligible tanf wic housing_assistance free_school_meals reduced_price_school_meals liheap social_security unemployment_compensation employee_payroll_tax self_employment_tax
household_net_income household_market_income household_benefits household_tax spm_unit_net_income spm_unit_is_in_spm_poverty spm_unit_is_in_deep_spm_poverty spm_unit_capped_work_childcare_expenses
hi_liheap ky_liheap ks_total_eitc
has_ssn_valid_for_work meets_eitc_identification_requirements filer_meets_eitc_identification_requirements meets_ctc_identification_requirements meets_ctc_child_identification_requirements immigration_status immigration_status_str ssn_card_type is_citizen_or_legal_immigrant""".split()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2:4.1f}G]", *a, flush=True)


def fetch(url, name):
    if not Path(name).exists():
        for go in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "microcosm-study/1.0"})) as r, open(name + ".tmp", "wb") as f:
                    shutil.copyfileobj(r, f, 1 << 22)
                os.rename(name + ".tmp", name)
                break
            except Exception as e:
                say("retry", repr(e)[:120])
                time.sleep(20)
    return name


NEED = "PRCITSHP PEINUSYR PENATVTY A_AGE A_MARITL A_SPOUSE A_HSCOL PEMLR MCARE CAID IHSFLG CHAMPVA MIL PEN_SC1 PEN_SC2 RESNSS1 RESNSS2 SS_YN SSI_YN PEIO1COW A_MJOCC PEAFEVER SPM_CAPHOUSESUB source_year source_household_id person_id".split()
text_of = lambda s: s.map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).to_numpy(str)


def take_out():
    """Write the survey's own columns of its half, and everybody's keys."""
    with pd.HDFStore(fetch(HF + NF + "/microcosm_us_2024.h5", "f.h5"), "r") as s:
        p, h = s["person"], s["household"]
    z = np.load(fetch(HF + NF + "/microcosm_us_2024_calibration.npz", "f.npz"), allow_pickle=True)
    w0 = z["initial_household_weight"].astype(float)
    at = pd.Index(h["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    text = text_of(p["source_person_id"])
    key = (p["source_year"].astype(np.int64).astype(str) + ":" + p["source_household_id"].astype(np.int64).astype(str)).to_numpy(str)
    key = np.char.add(np.char.add(key, ":"), text)
    q = (p["person_support_channel"].astype(str) == "asec").to_numpy()
    d = {c: pd.to_numeric(p[c][q], errors="coerce").fillna(0).to_numpy(float) for c in NEED}
    np.savez("own.npz", key=key[q], text=text[q], weight=w0[at][q], **d)
    np.savez("all.npz", key=key, person_id=p["person_id"].to_numpy().astype(np.int64), card=text_of(p["ssn_card_type"]), status=text_of(p["immigration_status_str"]))
    say("taken out", int(q.sum()), "of", len(q))


def labels():
    """Run the repository's own stage on the survey half and give the same label to every copy."""
    from microcosm.build.source_runtime import SourceRuntimeConfig, run_source_stage
    from microcosm.build.us_runtime import immigration as m

    z = np.load("own.npz")
    p = pd.DataFrame({c: z[c] for c in NEED})
    for c in p:
        if c != "SPM_CAPHOUSESUB":
            p[c] = p[c].astype(np.int64)
    p["A_LFSR"] = np.select([p["PEMLR"].isin([1, 2, 3, 4]), p["PEMLR"].isin([5, 6, 7])], [p["PEMLR"], 7], 0)
    p["source_person_id"] = z["text"]
    p["person_household_id"] = 0
    p["person_weight"] = z["weight"] * 325952000.0 / z["weight"].sum()
    out = run_source_stage(m.us_immigration_stage_spec(), tables={"person": p}, operation_handlers={"derive_immigration_status": m.derive_us_immigration_status_from_manifest}, config=SourceRuntimeConfig(seed=0, target_year=Y))
    out = out.set_index("person_id").loc[p["person_id"]]
    card, status = out["ssn_card_type"].astype(str).to_numpy(str), out["immigration_status_str"].astype(str).to_numpy(str)
    a = np.load("all.npz")
    j = pd.Index(z["key"]).get_indexer(a["key"])
    say("copies without a twin", int((j < 0).sum()), "of", len(j))
    card, status = np.where(j >= 0, card[j], a["card"]), np.where(j >= 0, status[j], a["status"])
    np.savez("lab.npz", person_id=a["person_id"], card=card, status=status, q=(card == "OTHER_NON_CITIZEN") & np.isin(status, BYSTATUS))


def split(share, only, n):
    """Cut the file into parts by home, with the labels, and write each to disk."""
    with pd.HDFStore("f.h5", "r") as s:
        t = {k: s[k] for k in ("household", "person") + GROUPS}
    z, l = np.load("f.npz", allow_pickle=True), np.load("lab.npz")
    nh = len(t["household"])
    pos = pd.Index(t["household"]["household_id"].to_numpy()).get_indexer(t["person"]["person_household_id"].to_numpy())
    assert (l["person_id"] == t["person"]["person_id"].to_numpy().astype(np.int64)).all()
    t["person"]["ssn_card_type"], t["person"]["immigration_status_str"] = l["card"].astype(object), l["status"].astype(object)
    has = np.bincount(pos, l["q"], nh) > 0
    use = np.flatnonzero(has) if only else np.arange(nh)
    if share < 1:
        use = np.sort(np.random.default_rng(5).choice(use, int(len(use) * share), replace=False))
    w0, w1 = z["initial_household_weight"].astype(float), z["household_weight"].astype(float)
    for j, q in enumerate(np.array_split(use, n)):
        take = np.zeros(nh, bool)
        take[q] = True
        d = {"household": t["household"][take].copy(), "person": t["person"][take[pos]].copy()}
        for g in GROUPS:
            d[g] = t[g][np.isin(t[g][f"{g}_id"].to_numpy(), d["person"][f"person_{g}_id"].to_numpy())].copy()
        with open(f"c{j}.pkl", "wb") as f:
            pickle.dump((d, w0[take], w1[take]), f)
    say("split", len(use), "homes of", nh, "with a changed label", int(has.sum()), "people", int(l["q"].sum()))


def slow(*a):
    raise TimeoutError("slow")


def credit_names(known, system):
    """Files under the credit folders that name a variable, and the state lists of credits by year."""
    import policyengine_us

    root = Path(policyengine_us.__file__).parent / "variables/gov"
    names = {f.stem for pat in ("irs/credits/**/*.py", "states/*/tax/income/credits/**/*.py", "local/**/*.py", "territories/**/credits/**/*.py") for f in root.glob(pat) if "sales" not in f.parts}
    got, lists = [v for v in sorted(names) if v in known], {}
    for y in YEARS:
        for st, node in system.parameters(f"{y}-01-01").gov.states._children.items():
            for kind in ("refundable", "non_refundable"):
                try:
                    lists[f"{st}|{kind}|{y}"] = [str(v) for v in getattr(node.tax.income.credits, kind)]
                except Exception:
                    pass
    return got, lists


def work(every, d):
    """One simulation: work the variables out and hand back every array that it holds."""
    from policyengine_us import Microsimulation
    from policyengine_us.data import extend_single_year_dataset
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    sim = Microsimulation(dataset=extend_single_year_dataset(USSingleYearDataset(**{k: v.copy() for k, v in d.items()}, time_period=Y), end_year=YEARS[-1]))
    known = sim.tax_benefit_system.variables
    credits, lists = credit_names(known, sim.tax_benefit_system)
    also = sorted({v for x in lists.values() for v in x if v in known})
    todo = list(dict.fromkeys([v for v in LIST if v in known] + also + credits + (sorted(known) if every else [])))
    lost = {v: "not there" for v in LIST if v not in known}
    signal.signal(signal.SIGALRM, slow)
    for v in todo:
        for y in YEARS:
            signal.alarm(240 if every else 0)
            try:
                try:
                    sim.calculate(v, y)
                except TimeoutError:
                    raise
                except Exception:
                    for m in range(1, 13):
                        sim.calculate(v, f"{y}-{m:02d}")
            except Exception as e:
                lost[f"{v}|{y}"] = repr(e)[:100]
            finally:
                signal.alarm(0)
    ids = {g: np.asarray(sim.calculate(f"{g}_id", Y)).astype(np.int64) for g in GROUPS + ("household", "person")}
    held = {}
    for v, var in known.items():
        try:
            h = sim.get_holder(v)
            for per in h.get_known_periods():
                if str(per)[:4] in ("2024", "2026", "eter", "ETER"):
                    a = h.get_array(per)
                    if a is not None:
                        held[v, str(per)] = np.asarray(a)
        except Exception as e:
            lost[f"held {v}"] = repr(e)[:100]
    info = {v: (var.entity.key, bool(getattr(var, "formulas", None) or getattr(var, "adds", None) or getattr(var, "subtracts", None))) for v, var in known.items()}
    return held, ids, info, lost, todo, lists


def pair(every, j):
    with open(f"c{j}.pkl", "rb") as f:
        d, W0, W1 = pickle.load(f)
    p, hh = d["person"], d["household"]
    card, status = p["ssn_card_type"].to_numpy(str), p["immigration_status_str"].to_numpy(str)
    q = (card == "OTHER_NON_CITIZEN") & np.isin(status, BYSTATUS)
    A, ids, info, lost, todo, lists = work(every, d)
    say("first", j, len(A))
    gc.collect()
    d["person"] = p.assign(ssn_card_type=np.where(q, "NON_CITIZEN_VALID_EAD", card).astype(object))
    B, ids2, _, lost2, _, _ = work(every, d)
    say("second", j, len(B))
    assert all((ids[g] == ids2[g]).all() for g in ids)
    nh = len(hh)
    assert (ids["household"] == hh["household_id"].to_numpy().astype(np.int64)).all() and (ids["person"] == p["person_id"].to_numpy().astype(np.int64)).all()
    at = pd.Index(hh["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    home, mem = {"person": at, "household": np.arange(nh)}, {"person": np.arange(len(p))}
    for g in GROUPS:
        mem[g] = pd.Index(ids[g]).get_indexer(p[f"person_{g}_id"].to_numpy().astype(np.int64))
        home[g] = np.zeros(len(ids[g]), int)
        home[g][mem[g]] = at
    state = hh["state_fips"].to_numpy(int)
    base = A["household_weight", str(Y)].astype(float)
    grow = {str(y): A["household_weight", str(y)].astype(float) / np.where(base > 0, base, 1) for y in YEARS}
    moved, sums, cells = [], [], 0
    for k in sorted(set(A) | set(B)):
        v, per = k
        if k not in A or k not in B:
            moved.append([v, per, info[v][0], info[v][1], -1, "a" if k in A else "b", 0, 0, 0, 0, 0])
            continue
        a, b = A[k], B[k]
        cells += len(a)
        if a.dtype.kind not in "biufc":
            a, b = a.astype(str), b.astype(str)
        same = (a == b) | ((a != a) & (b != b))
        if not same.all():
            e = info[v][0]
            u = home[e][~same]
            g = grow.get(per[:4], np.ones(nh))
            num = a.dtype.kind in "biuf"
            x = b[~same].astype(float) - a[~same].astype(float) if num else np.zeros(int((~same).sum()))
            x = np.nan_to_num(x)
            rel = np.abs(x) / np.maximum(np.abs(a[~same].astype(float)), 1) if num else x
            moved.append([v, per, e, info[v][1], int((~same).sum()), "", float(np.abs(x).max()), float(rel.max()), float(x @ (W0 * g)[u]), float(x @ (W1 * g)[u]), float((W1 * g)[u].sum())])
    pd.DataFrame(moved, columns="variable period entity formula n only maxabs maxrel d0 d1 w1".split()).to_csv(f"m-{j}.csv", index=False)
    age = {y: A["age", str(y)] for y in YEARS}

    def year_of(H, v, y):
        if (v, str(y)) in H:
            return H[v, str(y)]
        m = [H[v, f"{y}-{i:02d}"] for i in range(1, 13) if (v, f"{y}-{i:02d}") in H]
        return np.sum([x.astype(float) for x in m], 0) if m and m[0].dtype.kind in "biuf" else None

    for v in todo:
        e = info[v][0]
        for y in YEARS:
            r = {}
            for arm, H in (("a", A), ("b", B)):
                x = year_of(H, v, y)
                if x is None or x.dtype.kind not in "biuf":
                    break
                r[arm] = np.nan_to_num(x.astype(float), posinf=0, neginf=0)
            if len(r) < 2 or not (r["a"].any() or r["b"].any()):
                continue
            for w, W in (("0", W0), ("1", W1)):
                u = (W * grow[str(y)])[home[e]]
                r["s" + w] = [np.bincount(state[home[e]], u * r[z], 60) for z in "ab"]
                r["c" + w] = [np.bincount(state[home[e]], u * (r[z] != 0), 60) for z in "ab"]
            sums.append(pd.DataFrame({"variable": v, "year": y, "state": np.arange(60), **{c + w + z: r[c + w][i] for c in "sc" for w in "01" for i, z in enumerate("ab")}}))
    for name, sv, kids in (("PEOPLE", None, False), ("CHILDREN", None, True), ("POOR", "spm_unit_is_in_spm_poverty", False), ("POOR_CHILDREN", "spm_unit_is_in_spm_poverty", True), ("DEEP", "spm_unit_is_in_deep_spm_poverty", False), ("DEEP_CHILDREN", "spm_unit_is_in_deep_spm_poverty", True)):
        for y in YEARS:
            k = age[y] < 18 if kids else np.ones(len(p), bool)
            r = {}
            for z, H in (("a", A), ("b", B)):
                x = k.astype(float) if sv is None else k * (H[sv, str(y)][mem["spm_unit"]] > 0)
                for w, W in (("0", W0), ("1", W1)):
                    r["s" + w + z] = r["c" + w + z] = np.bincount(state[at], x * (W * grow[str(y)])[at], 60)
            sums.append(pd.DataFrame({"variable": name, "year": y, "state": np.arange(60), **r}))
    s = pd.concat(sums)
    s[(s.filter(regex="^[sc]") != 0).any(axis=1)].to_csv(f"s-{j}.csv", index=False)
    pd.DataFrame({"card": card, "status": status, "q": q, "n": 1, "w0": W0[at], "w1": W1[at]}).groupby(["card", "status", "q"]).sum().reset_index().to_csv(f"l-{j}.csv", index=False)
    json.dump({"arrays": len(A), "cells": cells, "names": sorted({v for v, _ in A}), "lost": lost, "lost2": lost2, "lists": lists, "homes": nh, "people": len(p), "changed": int(q.sum())}, open(f"i-{j}.json", "w"))
    say("pair done", j, len(A), "arrays", cells, "values", len(moved), "moved")


def ready(e):
    pk, code = ENG[e]
    env = Path("env-e").resolve()
    subprocess.run(["uv", "venv", "--quiet", "--python", "3.13", str(env)], check=True)
    for go in range(3):
        if subprocess.run(["uv", "pip", "install", "--quiet", "--python", str(env / "bin/python"), *pk, "pandas", "tables", "numpy", "scipy"]).returncode == 0:
            break
        time.sleep(20)
    else:
        raise RuntimeError("install failed")
    subprocess.run(["uv", "pip", "list", "--python", str(env / "bin/python")])
    if code:
        site = next(env.glob("lib/python*/site-packages"))
        subprocess.run(["patch", "-p1", "--forward", "-d", str(site), "-i", str(HERE / code)], check=True)
    return str(env / "bin/python")


def many(jobs, tries=3):
    """Run commands two at a time."""
    waiting, live = [(c, 0) for c in jobs], []
    while waiting or live:
        while waiting and len(live) < 2:
            c, t = waiting.pop(0)
            live.append((c, t, subprocess.Popen(c)))
        for x in list(live):
            if x[2].poll() is not None:
                live.remove(x)
                if x[2].returncode:
                    say("stopped", x[0][-2:], x[2].returncode)
                    if x[1] + 1 >= tries:
                        raise RuntimeError("stopped too often")
                    waiting.append((x[0], x[1] + 1))
        time.sleep(1)


def together(mine, out):
    m = pd.concat([pd.read_csv(f"m-{j}.csv", keep_default_na=False) for j in mine])
    for c in ("maxabs", "maxrel", "d0", "d1", "w1", "n"):
        m[c] = m[c].astype(float)
    m.groupby(["variable", "period", "entity", "formula", "only"]).agg(n=("n", "sum"), maxabs=("maxabs", "max"), maxrel=("maxrel", "max"), d0=("d0", "sum"), d1=("d1", "sum"), w1=("w1", "sum")).reset_index().to_csv(out / "moved.csv", index=False)
    s = pd.concat([pd.read_csv(f"s-{j}.csv") for j in mine]).groupby(["variable", "year", "state"]).sum().reset_index()
    s.to_csv(out / "sums.csv", index=False, float_format="%.9g")
    pd.concat([pd.read_csv(f"l-{j}.csv") for j in mine]).groupby(["card", "status", "q"]).sum().reset_index().to_csv(out / "cards.csv", index=False)
    I = [json.load(open(f"i-{j}.json")) for j in mine]
    lost = {}
    for i in I:
        for k in ("lost", "lost2"):
            lost |= i[k]
    json.dump({"arrays": sum(i["arrays"] for i in I), "cells": sum(i["cells"] for i in I), "homes": sum(i["homes"] for i in I), "people": sum(i["people"] for i in I), "changed": sum(i["changed"] for i in I), "names": sorted(set().union(*[i["names"] for i in I])), "lost": lost, "lists": I[0]["lists"]}, open(out / "info.json", "w"))


def stage(code, f, *a):
    try:
        return f(*a)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(code)


def run(*a, env=None, **k):
    subprocess.run([str(x) for x in a], check=True, env=env, **k)


def main(part, out):
    e, share, only, every, n = PART[part]
    mine = [j for j in range(n) if part[-1] not in "ab" or j % 2 == "ab".index(part[-1])]
    me = sys.argv[0]
    stage(10, run, sys.executable, me, "takeout")
    own = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(Path("env-own").resolve())}
    stage(15, lambda: run("uv", "sync", "--quiet", "--all-packages", "--locked", "--python", "3.13", cwd=HERE.parents[1], env=own))
    stage(16, run, Path("env-own").resolve() / "bin/python", me, "labels")
    stage(17, run, sys.executable, me, "split", share, int(only), n)
    os.remove("f.h5")
    py = stage(20, ready, e)
    say("ready")
    stage(30, many, [[py, me, "pair", str(int(every)), str(j)] for j in mine])
    stage(40, together, mine, out)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "takeout":
        take_out()
    elif a[1] == "labels":
        labels()
    elif a[1] == "split":
        split(float(a[2]), a[3] == "1", int(a[4]))
    elif a[1] == "pair":
        pair(a[2] == "1", int(a[3]))
    else:
        main(a[1], Path(a[2]))
        say("end")

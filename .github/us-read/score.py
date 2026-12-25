"""Results on a public file with one column read two ways. usage: score.py <part> <output folder>"""

import gc
import json
import os
import pickle
import resource
import shutil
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
ENG = {
    "o": (["policyengine-us==2.247.2", "policyengine-core==3.49.44"], None),
    "n": (["policyengine-us==2.276.19"], None),
}
# part: engine, share of homes, pieces
PART = {"p0": (None, 1.0, 0), **{f"p1{c}": ("o", 1.0, 120) for c in "abcd"}, **{f"p2{c}": ("n", 1.0, 120) for c in "ab"}, "p8": ("o", 0.015, 2)}
SHARES = {"p1": "abcd", "p2": "ab"}
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
Y = 2024
YEARS = (2024, 2026)
T0 = time.time()
MAY = ("LEGAL_PERMANENT_RESIDENT", "REFUGEE", "ASYLEE", "DEPORTATION_WITHHELD", "TPS")
FLAGS = "meets_eitc_identification_requirements meets_ctc_identification_requirements meets_ctc_child_identification_requirements".split()
LIST = FLAGS + """filer_meets_eitc_identification_requirements eitc ctc refundable_ctc additional_senior_deduction american_opportunity_credit lifetime_learning_credit tip_income_deduction overtime_income_deduction
income_tax state_income_tax tax_unit_is_filer files_return_for_aca_ptc aca_ptc snap ssi medicaid_enrolled refundable_credits_denied_by_immigration_status household_net_income spm_unit_is_in_spm_poverty hi_liheap ky_liheap""".split()
NEED = "PRCITSHP PEINUSYR PENATVTY A_AGE A_MARITL A_SPOUSE A_HSCOL PEMLR MCARE CAID IHSFLG CHAMPVA MIL PEN_SC1 PEN_SC2 RESNSS1 RESNSS2 SS_YN SSI_YN PEIO1COW A_MJOCC PEAFEVER SPM_CAPHOUSESUB source_year source_household_id person_id".split()
UNITS = ["person_household_id"] + [f"person_{g}_id" for g in GROUPS]
text_of = lambda s: s.map(lambda x: x.decode() if isinstance(x, bytes) else str(x)).to_numpy(str)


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


def take_out():
    """Write the survey's own columns, everybody's keys and the weights."""
    with pd.HDFStore(fetch(HF + NF + "/microcosm_us_2024.h5", "f.h5"), "r") as s:
        p, h = s["person"], s["household"]
    z = np.load(fetch(HF + NF + "/microcosm_us_2024_calibration.npz", "f.npz"), allow_pickle=True)
    text = text_of(p["source_person_id"])
    key = (p["source_year"].astype(np.int64).astype(str) + ":" + p["source_household_id"].astype(np.int64).astype(str)).to_numpy(str)
    key = np.char.add(np.char.add(key, ":"), text)
    d = {c: pd.to_numeric(p[c], errors="coerce").fillna(0).to_numpy(float) for c in NEED}
    u = {c: p[c].to_numpy().astype(np.int64) for c in UNITS}
    np.savez("all.npz", key=key, text=text, half=(p["person_support_channel"].astype(str) == "asec").to_numpy(), hid=h["household_id"].to_numpy().astype(np.int64), w0=z["initial_household_weight"].astype(float), w1=z["household_weight"].astype(float), old_card=text_of(p["ssn_card_type"]), old_status=text_of(p["immigration_status_str"]), **d, **u)
    say("taken out", len(p))


def bundle(person, hid, weight):
    from microcosm.frame import Frame, WeightKind, Weights
    from microcosm.frame.units import US_SCHEMA

    t = {"person": person, "household": pd.DataFrame({"household_id": hid})}
    for g in GROUPS:
        t[g] = pd.DataFrame({f"{g}_id": np.unique(person[f"person_{g}_id"].to_numpy())})
    return Frame(t, US_SCHEMA, {"household": Weights(values=weight, kind=WeightKind.DESIGN)})


def code(out):
    """The commit's own step, gate and masks on everybody, beside the code from before it."""
    import importlib.util

    from microcosm.build.us_runtime import immigration as new

    spec = importlib.util.spec_from_file_location("before_immigration", shutil.copy(HERE / "before.txt", "before_immigration.py"))
    old = importlib.util.module_from_spec(spec)
    sys.modules["before_immigration"] = old
    spec.loader.exec_module(old)
    res = {"has the step": [hasattr(m, "_ssn_card_type_by_status") for m in (old, new)], "file": new.__file__}
    z = np.load("all.npz")
    h = z["half"]
    p = pd.DataFrame({c: z[c][h] for c in NEED})
    for c in p:
        if c != "SPM_CAPHOUSESUB":
            p[c] = p[c].astype(np.int64)
    p["A_LFSR"] = np.select([p["PEMLR"].isin([1, 2, 3, 4]), p["PEMLR"].isin([5, 6, 7])], [p["PEMLR"], 7], 0)
    p["source_person_id"] = z["text"][h]
    for c in UNITS:
        p[c] = z[c][h]
    used = np.isin(z["hid"], p["person_household_id"].to_numpy())
    f = bundle(p, z["hid"][used], z["w0"][used])
    scale = 325952000.0 / float(np.asarray(f.resolve_weights("person").values).sum())
    k = dict(seed=0, time_period=Y, person_weight_scale=scale)
    before = old.with_us_immigration_inputs(f, **k).table("person")
    after_frame = new.with_us_immigration_inputs(f, **k)
    after = after_frame.table("person")
    donor = new.with_us_immigration_inputs(f, feeds_acs_transfer=True, **k).table("person")
    say("stage run three times on", len(p))
    res["donor rows equal the old stage"] = bool(donor.equals(before))
    res["all but the card equal"] = bool(after.drop(columns="ssn_card_type").equals(before.drop(columns="ssn_card_type")))
    res["card dtypes"] = [str(before["ssn_card_type"].dtype), str(after["ssn_card_type"].dtype)]
    res["weights equal"] = bool(np.array_equal(after_frame.resolve_weights("person").values, f.resolve_weights("person").values))
    res["a second call returns the frame"] = new.with_us_immigration_inputs(after_frame, seed=1, time_period=Y + 1) is after_frame
    mine = ["NON_CITIZEN_VALID_EAD" if c == "OTHER_NON_CITIZEN" and s in MAY else c for c, s in zip(before["ssn_card_type"], before["immigration_status_str"], strict=True)]
    res["cards that differ from my own list"] = int(sum(a != b for a, b in zip(after["ssn_card_type"], mine, strict=True)))
    # Everybody: each copy gets the label of the survey person it comes from.
    j = pd.Index(z["key"][h]).get_indexer(z["key"])
    res["copies without a survey person"] = int((j < 0).sum())
    pick = lambda t, c, o: np.where(j >= 0, t[c].to_numpy(str)[j], z[o])
    status = pick(before, "immigration_status_str", "old_status")
    c0, c1 = pick(before, "ssn_card_type", "old_card"), pick(after, "ssn_card_type", "old_card")
    c1 = np.where(j >= 0, c1, new._ssn_card_type_by_status(c1.astype(object), status.astype(object)).astype(str))
    res["step on everybody gives the copies' cards"] = bool((new._ssn_card_type_by_status(c0.astype(object), status.astype(object)).astype(str) == c1).all())
    at = pd.Index(z["hid"]).get_indexer(z["person_household_id"])
    t = pd.DataFrame({"before": c0, "after": c1, "status": status, "n": 1, "w0": z["w0"][at], "w1": z["w1"][at]})
    t.groupby(["before", "after", "status"]).sum().reset_index().to_csv(out / "cards.csv", index=False)
    np.savez("lab.npz", person_id=z["person_id"].astype(np.int64), card=c0, new=c1, status=status)
    ev = pd.DataFrame({c: z[c].astype(np.int64) for c in ("PRCITSHP", "PENATVTY", "PEINUSYR", "A_AGE", "person_id")} | {c: z[c] for c in UNITS})
    P = {n: ev.assign(ssn_card_type=c.astype(object), immigration_status_str=status.astype(object)) for n, c in (("old", c0), ("new", c1))}
    slim = lambda g: {"passed": g.passed, "failures": list(g.failures), "details": {a: ({x: y for x, y in b.items() if x != "ssn_card_type"} if a == "summary" else b) for a, b in g.details.items()}}
    for w in ("w0", "w1"):
        F = {n: bundle(x, z["hid"], z[w]) for n, x in P.items()}
        G = {f"{a} code, {b} card": m.us_immigration_composition_gate(F[b], time_period=Y) for a, m in (("old", old), ("new", new)) for b in F}
        S = {n: slim(g) for n, g in G.items()}
        ref = S["old code, old card"]
        res[f"gate {w}"] = {n: {"passed": s["passed"], "same as before": s == ref, "failures": [x[:300] for x in s["failures"]], "cohort": s["details"].get("evidence_derived_status_compatibility")} for n, s in S.items()}
        res[f"cards in the summary {w}"] = {n: g.details["summary"]["ssn_card_type"]["population"] for n, g in G.items()}
        say("gate", w)
    masks = {}
    for d in new.us_immigration_controls().humanitarian:
        a, b, c, e = (m.us_immigration_humanitarian_draw_mask(F[n], d, time_period=Y) for m, n in ((old, "old"), (new, "new"), (new, "old"), (old, "new")))
        masks[d.label] = {"people": int(a.sum()), "differ, new code and card": int((a != b).sum()), "differ, new code on old card": int((a != c).sum()), "differ, old code on new card": int((a != e).sum())}
    res["stock targets"] = masks
    json.dump(res, open(out / "code.json", "w"), indent=1, default=str)
    say("code done")


def split(share, n):
    """Cut the file into parts by home, with both cards."""
    with pd.HDFStore("f.h5", "r") as s:
        t = {k: s[k] for k in ("household", "person") + GROUPS}
    z, l = np.load("f.npz", allow_pickle=True), np.load("lab.npz")
    nh = len(t["household"])
    pos = pd.Index(t["household"]["household_id"].to_numpy()).get_indexer(t["person"]["person_household_id"].to_numpy())
    assert (l["person_id"] == t["person"]["person_id"].to_numpy().astype(np.int64)).all()
    t["person"]["ssn_card_type"], t["person"]["immigration_status_str"] = l["card"].astype(object), l["status"].astype(object)
    use = np.arange(nh) if share == 1 else np.sort(np.random.default_rng(5).choice(nh, int(nh * share), replace=False))
    w0, w1 = z["initial_household_weight"].astype(float), z["household_weight"].astype(float)
    for j, q in enumerate(np.array_split(use, n)):
        take = np.zeros(nh, bool)
        take[q] = True
        d = {"household": t["household"][take].copy(), "person": t["person"][take[pos]].copy()}
        for g in GROUPS:
            d[g] = t[g][np.isin(t[g][f"{g}_id"].to_numpy(), d["person"][f"person_{g}_id"].to_numpy())].copy()
        with open(f"c{j}.pkl", "wb") as f:
            pickle.dump((d, l["new"][take[pos]], w0[take], w1[take]), f)
    say("split", len(use), "homes of", nh)


def work(d):
    from policyengine_us import Microsimulation
    from policyengine_us.data import extend_single_year_dataset
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    sim = Microsimulation(dataset=extend_single_year_dataset(USSingleYearDataset(**{k: v.copy() for k, v in d.items()}, time_period=Y), end_year=YEARS[-1]))
    known = sim.tax_benefit_system.variables
    x = {}
    for v in LIST + ["is_tax_unit_head", "is_tax_unit_spouse", "household_weight"]:
        for y in YEARS if v in known else ():
            try:
                x[v, y] = np.asarray(sim.calculate(v, y))
            except Exception:
                x[v, y] = np.sum([np.asarray(sim.calculate(v, f"{y}-{m:02d}")).astype(float) for m in range(1, 13)], axis=0)
    ids = {g: np.asarray(sim.calculate(f"{g}_id", Y)).astype(np.int64) for g in GROUPS + ("household", "person")}
    return x, ids, {v: known[v].entity.key for v in LIST if v in known}


def pair(j):
    with open(f"c{j}.pkl", "rb") as f:
        d, card1, W0, W1 = pickle.load(f)
    p, hh = d["person"], d["household"]
    card0, status = p["ssn_card_type"].to_numpy(str), p["immigration_status_str"].to_numpy(str)
    q = card0 != card1
    A, ids, ent = work(d)
    gc.collect()
    say("first", j)
    d["person"] = p.assign(ssn_card_type=card1.astype(object))
    B, ids2, _ = work(d)
    gc.collect()
    say("second", j)
    assert all((ids[g] == ids2[g]).all() for g in ids)
    assert (ids["household"] == hh["household_id"].to_numpy().astype(np.int64)).all() and (ids["person"] == p["person_id"].to_numpy().astype(np.int64)).all()
    nh = len(hh)
    at = pd.Index(hh["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    mem, home, has = {"person": np.arange(len(p)), "household": at}, {"person": at, "household": np.arange(nh)}, {}
    for g in GROUPS:
        mem[g] = pd.Index(ids[g]).get_indexer(p[f"person_{g}_id"].to_numpy().astype(np.int64))
        home[g] = np.zeros(len(ids[g]), int)
        home[g][mem[g]] = at
    for g in home:
        has[g] = np.bincount(mem[g], q, len(home[g])) > 0
    base = A["household_weight", Y].astype(float)
    grow = {y: A["household_weight", y].astype(float) / np.where(base > 0, base, 1) for y in YEARS}
    moves, flags, units, people = [], [], [], []
    for (v, y), a in A.items():
        if v not in ent:
            continue
        b, g = B[v, y], ent[v]
        u0, u1 = (W0 * grow[y])[home[g]], (W1 * grow[y])[home[g]]
        x = np.nan_to_num(b.astype(float)) - np.nan_to_num(a.astype(float))
        # "own": a relabelled person in the same unit. "home": only elsewhere in the home. "none": nobody in the home.
        near = np.where(has[g], "own", np.where(has["household"][home[g]], "home", "none"))
        for n in ("own", "home", "none"):
            k = near == n
            for s, m in (("up", x > 0), ("down", x < 0), ("same", x == 0)):
                m = m & k
                moves.append([v, y, g, n, s, int(m.sum()), u0[m].sum(), u1[m].sum(), x[m] @ u0[m], x[m] @ u1[m]])
        if v in FLAGS:
            t = pd.DataFrame({"variable": v, "year": y, "card": card0, "status": status, "relabelled": q, "a": a.astype(int), "b": b.astype(int), "n": 1, "w0": u0, "w1": u1})
            flags.append(t.groupby(["variable", "year", "card", "status", "relabelled", "a", "b"]).sum().reset_index())
    nt = len(ids["tax_unit"])
    for y in YEARS:
        filer = (A["is_tax_unit_head", y] > 0) | (A["is_tax_unit_spouse", y] > 0)
        order = {s: i for i, s in enumerate(MAY)}
        rank = np.array([order.get(s, 9) for s in status])
        first = np.full(nt, 9)
        np.minimum.at(first, mem["tax_unit"][q & filer], rank[q & filer])
        kid = np.full(nt, 9)
        np.minimum.at(kid, mem["tax_unit"][q & ~filer], rank[q & ~filer])
        group = np.array([MAY[f] if f < 9 else ("only a dependent: " + MAY[k] if k < 9 else "nobody") for f, k in zip(first, kid)])
        a, b = A["eitc", y].astype(float), B["eitc", y].astype(float)
        kind = np.select([(a == 0) & (b == 0), (a == 0) & (b > 0), (a > 0) & (b == 0), b > a, b < a], ["none", "new", "lost", "more", "less"], "same")
        fr = lambda H: (H["files_return_for_aca_ptc", y] if ("files_return_for_aca_ptc", y) in H else H["tax_unit_is_filer", y]) > 0
        u0, u1 = (W0 * grow[y])[home["tax_unit"]], (W1 * grow[y])[home["tax_unit"]]
        t = pd.DataFrame({"year": y, "group": group, "kind": kind, "files_before": fr(A), "files_after": fr(B), "n": 1, "w0": u0, "w1": u1, "a0": a * u0, "a1": a * u1, "b0": b * u0, "b1": b * u1})
        units.append(t.groupby(["year", "group", "kind", "files_before", "files_after"]).sum().reset_index())
        v0, v1 = (W0 * grow[y])[at], (W1 * grow[y])[at]
        t = pd.DataFrame({"year": y, "status": status, "relabelled": q, "filer": filer, "kind": kind[mem["tax_unit"]], "n": 1, "w0": v0, "w1": v1})
        people.append(t.groupby(["year", "status", "relabelled", "filer", "kind"]).sum().reset_index())
    pd.DataFrame(moves, columns="variable year entity near way n w0 w1 d0 d1".split()).to_csv(f"m-{j}.csv", index=False)
    pd.concat(flags).to_csv(f"f-{j}.csv", index=False)
    pd.concat(units).to_csv(f"u-{j}.csv", index=False)
    pd.concat(people).to_csv(f"w-{j}.csv", index=False)
    say("pair done", j, nh, int(q.sum()))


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


def stage(code, f, *a):
    try:
        return f(*a)
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(code)


def run(*a, env=None, **k):
    subprocess.run([str(x) for x in a], check=True, env=env, **k)


def together(mine, out):
    for k, name, by in (("m", "moves", "variable year entity near way"), ("f", "flags", "variable year card status relabelled a b"), ("u", "units", "year group kind files_before files_after"), ("w", "people", "year status relabelled filer kind")):
        pd.concat([pd.read_csv(f"{k}-{j}.csv") for j in mine]).groupby(by.split()).sum().reset_index().to_csv(out / f"{name}.csv", index=False)


def main(part, out):
    e, share, n = PART[part]
    me = sys.argv[0]
    stage(10, run, sys.executable, me, "takeout")
    own = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(Path("env-own").resolve())}
    stage(15, lambda: run("uv", "sync", "--quiet", "--all-packages", "--locked", "--python", "3.13", cwd=HERE.parents[1], env=own))
    stage(16, run, Path("env-own").resolve() / "bin/python", me, "code", out)
    if e is None:
        return
    of = SHARES.get(part[:2], part[-1])
    mine = [j for j in range(n) if j % len(of) == of.index(part[-1])]
    stage(17, run, sys.executable, me, "split", share, n)
    os.remove("f.h5")
    py = stage(20, ready, e)
    say("ready")
    stage(30, many, [[py, me, "pair", str(j)] for j in mine])
    stage(40, together, mine, out)


if __name__ == "__main__":
    a = sys.argv
    if a[1] == "takeout":
        take_out()
    elif a[1] == "code":
        code(Path(a[2]))
    elif a[1] == "split":
        split(float(a[2]), int(a[3]))
    elif a[1] == "pair":
        pair(int(a[2]))
    else:
        main(a[1], Path(a[2]))
        say("end")

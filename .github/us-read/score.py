"""Another way to weight the homes of a public file to a public list of rows. usage: score.py <part> <output folder>"""

import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from pathlib import Path

import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
    os.environ.setdefault(k, "1")
import pickle

import numpy as np
import pandas as pd
from scipy import sparse

import mine
import rows
from fit import Fit
from lists import COUNT, version
from near import Near

T0, LIMIT = time.time(), 300 * 60
CAP = 8.0
SHARES = [12.5, 13.5, 14.5, 15.5, 16.5, 17.5, 18.5]
say = rows.say


def plan_of(part):
    """(method, version, start, stages or steps)"""
    full, short = (1e-2, 3e-3, 1e-3, 3e-4), (1e-2, 3e-3, 1e-3)
    if part == "pt":
        return [("near", v, s, (1e-2,)) for v, s in (("L", "s0"), ("CGK", "s0"), ("C=13.5", "s0"), ("L/-CTC", "pub"), ("L", "d1"), ("L", "flat"), ("C", "j1"), ("CKa", "wide"))] + [("steps", "C", "s0", 0), ("steps", "CK", "s0", 60)]
    if part == "pq":
        return [("near", v, "s0", short) for v in ("L", "C", "CK", "L/-CTC")]
    if part == "pa":
        return [("near", v, "s0", full if v in ("L", "C", "CK") else short) for v in ("L", "C", "CK", "CGK", "LK", "CN", "CR", "CG") + ("L/-CTC", "L/-RET", "L/-EITC", "L/-SNAP", "L/-TAX", "L/-INC", "L/-POP", "L/-BEN", "L/+", "L/+TAX", "L/+CTC", "C/+CTC", "CK/-CTC", "CK/-RET", "CK/-EITC", "CK/-POP")]
    if part == "pd":
        held = [("near", f"{v}={x}", "s0", short) for x in SHARES for v in ("L", "C")]
        other = [("near", v, s, short) for s in ("wide", "j1", "pub", "flat") for v in ("L", "C")]
        return held + other + [("near", v, "s0", short) for v in ("CKa", "CKb", "CKc")]
    if part[:2] == "pb":
        k = int(part[2:])
        return [("near", v, f"d{i}", short) for i in range(5 * k - 4, 5 * k + 1) for v in ("L", "C", "CK", "CGK")]
    if part == "pc":
        return [("steps", v, "s0", 24000) for v in ("L", "C", "CK", "CGK", "CN", "CR", "LK", "CG", "CKO", "CO")] + [("steps", v, "s0", 96000) for v in ("L", "C", "CK", "L/-CTC")] + [("steps", v, f"d{i}", 12000) for i in range(1, 11) for v in ("L", "C", "CK", "CGK")]
    raise ValueError(part)


def begin(start, w0, w1, source):
    """The start: s0 the file's own; pub its public weights; flat one weight a home; j shuffled a little; d survey homes drawn again."""
    if start in ("s0", "wide"):
        return w0
    if start == "pub":
        w = np.maximum(w1, 1e-3 * w0)
    elif start == "flat":
        w = np.ones(len(w0))
    elif start[0] == "j":
        w = w0 * np.exp(0.5 * np.random.default_rng(70 + int(start[1:])).normal(size=len(w0)))
    else:
        w = w0 * np.random.default_rng(900 + int(start[1:])).exponential(size=int(source.max()) + 1)[source]
    return w * (w0.sum() / w.sum())


def one(k):
    A, At, near, names, T, S, a, w0, w1, source, block, plan, A32 = STATE
    how, key, start, stages = plan[k]
    if time.time() - T0 > LIMIT - (1500 if how == "near" else 900):
        return None
    t = time.time()
    Tv, av, keep, note = version(names, T, a, key, None)
    Sv = np.where(Tv == T, S, np.maximum(np.abs(Tv), 1))
    w = begin(start, w0, w1, source)
    out = {}

    def judge(w):
        e = A @ w
        err = np.minimum(np.abs(e - Tv) / Sv, 1)
        m = keep & (av > 0)
        q = [float(f"{x:.7g}") for x in block @ w]
        i = [mine.ALL.index(c) for c in ("poor kids", "kids", "poor", "people")]
        return {"loss": float((err * av)[m].sum() / av[m].sum()), "extra": {names[j]: [float(e[j]), float(Tv[j])] for j in np.flatnonzero((av > 0) & ~keep)}, "ess": float(w.sum() ** 2 / (w @ w)), "child": 100 * q[i[0]] / q[i[1]], "all": 100 * q[i[2]] / q[i[3]], "sums": q, "credit rows": [float(e[j]) for j in CREDIT], "ratio": float((w[w0 > 0] / w0[w0 > 0]).max())}

    if how == "near":
        watch = lambda w: [round(float(100 * (block[3] @ w) / (block[2] @ w)), 3)]
        got = near(Tv, Sv, av, w, stages, cap=1e4 if start == "wide" else CAP, watch=watch, evals=60 if len(w0) < 20000 else 900)
        for lam, r in got.items():
            x = r.pop("w")
            out[f"{key} {start} {lam:g}"] = judge(x) | r | {"closeness": lam}
    else:
        fit = Fit(A32, Tv, av, Sv, w, CAP)
        x, path = fit(np.flatnonzero(av > 0), None, stages or 1500, stages == 0)
        out[f"{key} {start} steps {stages}"] = judge(x) | {"path": path}
    for r in out.values():
        r["note on list"], r["seconds all"] = note, time.time() - t
    return out


GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")


def dataset(d):
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    return USSingleYearDataset(**d, time_period=2024)


def cut(folder, h5, ids, size=9000):
    """The homes in order, a part at a time, for my own reading."""
    with pd.HDFStore(h5, "r") as s:
        t = {k: s[k] for k in ("household", "person") + GROUPS}
    order = t["household"]["household_id"].to_numpy()
    one = t["person"].drop_duplicates("person_household_id").set_index("person_household_id")[["source_year", "source_household_id"]]
    n = 0
    for i in range(0, len(ids), size):
        take = np.isin(order, ids[i : i + size])
        d = {"household": t["household"][take].reset_index(drop=True), "person": t["person"][np.isin(t["person"]["person_household_id"].to_numpy(), order[take])].reset_index(drop=True)}
        for g in GROUPS:
            d[g] = t[g][np.isin(t[g][f"{g}_id"].to_numpy(), d["person"][f"person_{g}_id"].to_numpy())].reset_index(drop=True)
        if not np.array_equal(d["household"]["household_id"].to_numpy(), ids[i : i + size]):
            raise ValueError("homes out of order")
        with open(folder / f"c{n}.pkl", "wb") as f:
            pickle.dump(d, f)
        n += 1
    return n, pd.MultiIndex.from_frame(one.reindex(ids)).factorize()[0]


def main(part, out):
    global STATE, CREDIT
    import build_us_fiscal_refresh_release as release
    import score_us_release_head_to_head as scorer

    trial = part == "pt"
    folder, data = Path("pieces").resolve(), Path("data").resolve()
    folder.mkdir(exist_ok=True), data.mkdir(exist_ok=True)
    h5 = rows.fetch("microcosm_us_2024.h5", data)
    record = json.loads(rows.fetch("calibration_diagnostics.json", data).read_text())
    with np.load(rows.fetch("microcosm_us_2024_calibration.npz", data), allow_pickle=True) as z:
        published = {k: z[k] for k in z.files}
    every = rows.specs_of(record)
    names = [f"{s.name}@{s.period}" for s in every]
    if names != [str(n) for n in published["target_names"]] or not np.array_equal([s.value for s in every], published["target_values"]):
        raise ValueError("the two public records differ")
    frame = scorer._load_h5(h5).frame
    n = frame.n("household")
    use = np.sort(np.random.default_rng(5).choice(n, 1200, replace=False)) if trial else np.arange(n)
    if trial:
        frame, n = release._select_households_by_position(frame, use), len(use)
    ids = frame.table("household")["household_id"].to_numpy()
    w0, w1 = (published[k][use].astype(float) for k in ("initial_household_weight", "household_weight"))
    if np.abs(np.asarray(frame.weights_for("household").values, float) / w1 - 1).max() > 1e-9:
        raise ValueError("stored weights differ")
    (folder / "specs.pkl").write_bytes(pickle.dumps(every))
    count = -(-n // rows.PIECE)
    for k in range(count):
        (folder / f"frame-{k}.pkl").write_bytes(pickle.dumps(release._select_households_by_position(frame, np.arange(k * rows.PIECE, min(n, (k + 1) * rows.PIECE)))))
    del frame
    parts, source = cut(folder, h5, ids)
    say("cut", count, parts)
    with mp.get_context("fork").Pool(2, maxtasksperchild=1) as pl:
        for x in pl.imap_unordered(mine.part, [(j, folder, dataset, 2024) for j in range(parts)]):
            if isinstance(x, str):
                say("failed", x[-1500:])
                pl.terminate()
                sys.exit(3)
            say("read", x)
    block = np.concatenate([np.load(f"mine{j}.npy") for j in range(parts)], axis=1).astype(np.float64)
    rows.run_pieces(folder, out, list(range(count)), False, None)
    A = sparse.hstack([sparse.load_npz(folder / f"matrix-{k}.npz") for k in range(count)]).tocsr().astype(np.float64)
    if not np.array_equal(np.concatenate([np.load(folder / f"ids-{k}.npy") for k in range(count)]), ids):
        raise ValueError("homes out of order")
    keep = np.array([not rows.is_reform(s) for s in every])
    T = np.array([s.value for s in every], float)[keep]
    a = np.array([t["target_loss_weight"] for t in record["targets"]], float)[keep]
    S = np.maximum(np.abs(T), 1)
    known = {"start": published["initial_estimates"][keep], "final": published["final_estimates"][keep]}
    names = [x for x, k in zip(names, keep) if k]
    good = np.diff(A.indptr) > 0
    a = np.where(good, a, 0)
    res = {"part": part, "homes": len(w0), "survey homes": int(source.max()) + 1, "rows": [len(T), int(good.sum())], "columns": mine.ALL, "solves": {}, "largest public ratio": float((w1 / w0).max())}
    res["gate"] = {k: float((np.abs(A @ w - known[k])[good] / np.maximum(np.abs(known[k][good]), 1)).max()) for k, w in (("start", w0), ("final", w1))}
    col = lambda c: block[mine.ALL.index(c)]
    held = [col("poor kids") - x / 100 * col("kids") for x in SHARES]
    A = sparse.vstack([A, sparse.csr_matrix(np.stack([col(c) for c in COUNT] + held))]).tocsr()
    names += list(COUNT) + [f"share {x}" for x in SHARES]
    T = np.r_[T, list(COUNT.values()), np.zeros(len(SHARES))]
    S = np.r_[S, list(COUNT.values()), [x / 100 * float(col("kids") @ w0) for x in SHARES]]
    a = np.r_[a, np.zeros(len(COUNT) + len(SHARES))]
    CREDIT = [i for i, x in enumerate(names) if ".us." in x and x.split("@")[0].endswith((".ctc_amount", ".actc_amount", ".ctc_claims", ".actc_claims"))]
    res["credit rows"] = [[names[i], T[i]] for i in CREDIT]
    for k, w in (("start", w0), ("public", w1)):
        q = block @ w
        res["solves"][k] = {"sums": q.tolist(), "child": 100 * q[3] / q[2], "all": 100 * q[1] / q[0], "flag child": 100 * q[4] / q[2]}
        say(k, {x: v for x, v in res["solves"][k].items() if x != "sums"})
    say("gate", res["rows"], res["gate"], A.nnz)
    At = A.T.tocsr()
    squares = A.multiply(A) @ w0
    plan = plan_of(part)
    STATE = (A, At, Near(A, At, squares), names, T, S, a, w0, w1, source, block, plan, A.astype(np.float32) if any(p[0] == "steps" for p in plan) else None)
    save = lambda: (out / f"out-{part}.json").write_text(json.dumps(res))
    save()
    with mp.get_context("fork").Pool(4) as pl:
        for got in pl.imap_unordered(one, range(len(plan)), chunksize=1):
            if got is None:
                say("no time for one")
                continue
            for k, r in got.items():
                res["solves"][k] = r
                say(k, {x: round(r[x], 6) for x in ("child", "all", "loss", "gap", "kl", "evals", "ess", "ratio", "seconds", "rows moved", "live") if x in r}, r.get("path", [])[-2:], r["note on list"])
            save()
    say("end")


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))

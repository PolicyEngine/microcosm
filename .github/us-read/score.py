"""Another way to weight the homes of a public file to a public list of rows. usage: score.py <part> <output folder>"""

import json
import multiprocessing as mp
import shutil
import subprocess
import sys
import time
from pathlib import Path

import rows  # sets one thread a process first
import numpy as np
from scipy import sparse

import mine
from lists import COUNT, MIX, version
from near import Near

T0, LIMIT = time.time(), 300 * 60
CAP = 5.0
SHARES = [9.5, 10.5, 11.5, 12.5, 13.5, 14.5, 15.5, 17.5]
say = rows.say


def plan_of(part):
    """(method, version, start, stages or steps)"""
    n = 16000
    if part == "pt":
        return [("near", v, s, (1e-2,)) for v, s in (("L", "s0"), ("CGK", "s0"), ("C=13.5", "s0"), ("L", "d1"))] + [("steps", v, s, 60) for v, s in (("C", "s0"), ("CK", "wide"), ("L/-CTC", "pub"), ("CKO", "flat"), ("L=12.5", "j1"), ("LG/+TAX", "s0"), ("CK/-snappeople", "d2"))]
    if part == "pm":
        return [("steps", v, "s0", n) for v in ("L", "C", "CK", "CGK", "CN", "CR", "LK", "CO", "CKO", "CKa", "CKb", "CKc", "L/+", "L/+TAX", "LG/+TAX", "L/+CTC", "C/+CTC", "CK/+CTC")]
    if part == "pf":
        return [("steps", f"{v}/-{x}", "s0", n) for v in ("CK",) for x in ("CTC", "EITC", "SNAP", "snapusd", "snappeople", "TAX", "PPL", "RET", "INC", "MED", "POP", "BEN")]
    if part == "ph":
        return [("steps", f"{v}={x}", "s0", n) for v in ("L", "CK") for x in SHARES]
    if part == "ps":
        return [("steps", v, s, n) for s in ("wide", "pub", "j1", "flat") for v in ("L", "C", "CK")]
    if part == "pl":
        return [("steps", v, "s0", 4 * n) for v in ("L", "C", "CK", "L/-CTC")]
    if part == "pd":
        return [("steps", v, f"d{i}", 12000) for i in range(1, 11) for v in ("L", "C", "CK", "CGK")]
    if part == "pn":
        return [("near", v, "s0", (1e-2, 3e-3)) for v in ("L", "C", "CK", "L/-CTC")]
    if part == "px":
        return [("steps", v, s, n) for s in ("s0", "pub") for v in ("Lm", "Lmfp", "CKm", "CKmf", "CKmfp")] + [("steps", f"CKmfp={x}", "s0", n) for x in (10.5, 12.5, 14.5)] + [("steps", "CKmfp", s, n) for s in ("wide", "j1")]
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
        got = near(Tv, Sv, av, w, stages, cap=1e4 if start == "wide" else CAP, watch=watch, evals=60 if len(w0) < 20000 else 3000)
        for lam, r in got.items():
            x = r.pop("w")
            out[f"{key} {start} {lam:g}"] = judge(x) | r | {"closeness": lam}
    else:
        fit = rows.Fit(A32, Tv, av, Sv, w, 1e4 if start == "wide" else CAP)
        x, path = fit(np.flatnonzero(av > 0), None, stages or 1500, stages == 0)
        out[f"{key} {start} steps {stages}"] = judge(x) | {"path": path}
    for r in out.values():
        r["note on list"], r["seconds all"] = note, time.time() - t
    return out


def main(part, out):
    global STATE, CREDIT
    disk = rows.room()
    share = 0.02 if part == "pt" else 1.0
    say(part, shutil.disk_usage(disk).free // 10**9)
    rows.fetch(rows.HUB + rows.NAT + "calibration_diagnostics.json", "diag.json")
    subprocess.run([sys.executable, str(Path(__file__).with_name("rows.py")), "prepare", str(disk), str(share)], check=True)
    f = np.load("w.npz")
    w0, w1, source, n = f["w0"], f["w1"], f["source"], int(f["n"])
    with mp.get_context("fork").Pool(3, maxtasksperchild=1) as pl:
        for x in pl.imap_unordered(mine.part, [(j, disk, rows.chunk, 2024) for j in range(n)]):
            if isinstance(x, str):
                say("failed", x[:1500], x[-1500:])
                pl.terminate()
                sys.exit(3)
            say("read", x)
    A = sparse.hstack([sparse.load_npz(f"A{j}.npz") for j in range(n)]).tocsr().astype(np.float64)
    block = np.concatenate([np.load(f"mine{j}.npy") for j in range(n)], axis=1).astype(np.float64)
    L = rows.targets()
    T, a, S = (np.array([t[k] for t in L], float) for k in ("target", "share", "scale"))
    known = {k: np.array([t[k] for t in L], float) for k in ("start", "final")}
    good = np.diff(A.indptr) > 0
    names = [t["name"] for t in L]
    a = np.where(good, a, 0)
    res = {"part": part, "homes": len(w0), "survey homes": int(source.max()) + 1, "rows": [len(L), int(good.sum())], "columns": mine.ALL, "solves": {}, "largest public ratio": float((w1 / w0).max())}
    res["gate"] = {k: float((np.abs(A @ w - known[k])[good] / np.maximum(np.abs(known[k][good]), 1)).max()) for k, w in (("start", w0), ("final", w1))}
    col = lambda c: block[mine.ALL.index(c)]
    held = [col("poor kids") - x / 100 * col("kids") for x in SHARES]
    part_of = {k: float(col(c) @ w0) / float(col("kids") @ w0) for k, c in MIX.items()}
    mix = [col(c) - part_of[k] * col("kids") for k, c in MIX.items()]
    A = sparse.vstack([A, sparse.csr_matrix(np.stack([col(c) for c in COUNT] + held + mix))]).tocsr()
    names += list(COUNT) + [f"share {x}" for x in SHARES] + list(MIX)
    T = np.r_[T, list(COUNT.values()), np.zeros(len(SHARES) + len(MIX))]
    S = np.r_[S, list(COUNT.values()), [x / 100 * float(col("kids") @ w0) for x in SHARES], [float(col(c) @ w0) for c in MIX.values()]]
    a = np.r_[a, np.zeros(len(COUNT) + len(SHARES) + len(MIX))]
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

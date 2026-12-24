"""Read a public US file and tabulate it. usage: score.py <part> <output folder>"""

import json
import re
import resource
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HF = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/"
FILES = {
    "p0": ("S", "populace-us-2024-spm-20260915/populace_us_2024.h5", "populace-us-2024-buildp-sparse-rmloss100-cae8640-20260728T011454Z/populace_us_2024_calibration.npz", "populace-us-2024-spm-20260915"),
    "p1": ("N5", "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024_calibration.npz", "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z"),
    "p2": ("NF", "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024_calibration.npz", "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z"),
}
FILES["p8"] = ("ND", "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z/microcosm_us_2024.h5", "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z/microcosm_us_2024_calibration.npz", "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z")
FILES["p9"] = FILES["p2"]
CPS = "https://www2.census.gov/programs-surveys/cps/datasets/"
T0 = time.time()
BANDS = ["under30", "30to75", "over75"]


def say(*a):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"[{time.time() - T0:6.0f}s peak {peak:4.1f}G]", *a, flush=True)


def fetch(url, name):
    p = Path(name)
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib public data reader"})
    with urllib.request.urlopen(req) as r, p.open("wb") as f:
        while b := r.read(1 << 22):
            f.write(b)
    say("fetched", name, p.stat().st_size)
    return p


def band(x):
    return np.where(x < 30000, 0, np.where(x <= 75000, 1, 2))


def unit(ids, child, wage):
    """Children and wages of each person's unit, and the unit's code."""
    u, inv = np.unique(ids, return_inverse=True)
    k = np.bincount(inv, child)
    m = np.bincount(inv, wage)
    first = np.full(len(u), -1)
    first[inv[::-1]] = np.arange(len(ids))[::-1]
    return inv, k.astype(int), m, first


def table(inv, k, m, first, child, w, sel=None):
    """Children and units by number of children (1,2,3,4,5+), by band and in all."""
    sel = np.ones(len(inv), bool) if sel is None else sel
    b = band(m)
    out = {}
    kc = np.minimum(k, 5)
    for name, bs in [("all", None)] + [(BANDS[i], i) for i in range(3)]:
        okp = sel & child if bs is None else sel & child & (b[inv] == bs)
        oku = sel[first] if bs is None else sel[first] & (b == bs)
        c = np.bincount(kc[inv][okp], w[okp], minlength=6)[1:6]
        f = np.bincount(kc[oku], w[first][oku], minlength=6)
        n = np.bincount(kc[oku], minlength=6)
        tot = c.sum()
        out[name] = {
            "children": tot, "share": (c / tot).tolist() if tot else None, "four_plus": float(c[3:].sum() / tot) if tot else None,
            "units_by_kids": f.tolist(), "rows_by_kids": n.tolist(), "children_by_kids": c.tolist(),
            "mean_kids_per_unit_with": float(tot / f[1:].sum()) if f[1:].sum() else None,
        }
    return out


def share_of(w, a, b):
    return float((w * a).sum() / (w * b).sum())


def tilt(X, w0, target, steps=200):
    """Entropy balancing: smallest exponential change of w0 that gives the target totals."""
    s = np.abs(X).max(0)
    s[s == 0] = 1
    X = X / s
    t = target / s
    tot = w0.sum()
    p = w0 / tot
    t = t / tot
    lam = np.zeros(X.shape[1])

    def f(lam):
        e = X @ lam
        q = p * np.exp(np.clip(e, -50, 50))
        return q.sum() - t @ lam, q

    v, q = f(lam)
    for i in range(steps):
        g = X.T @ q - t
        if np.abs(g).max() < 1e-9:
            break
        H = X.T @ (X * q[:, None]) + 1e-12 * np.eye(X.shape[1])
        d = np.linalg.lstsq(H, -g, rcond=None)[0]
        a = 1.0
        while a > 1e-8:
            v2, q2 = f(lam + a * d)
            if v2 <= v + 1e-4 * a * (g @ d):
                break
            a /= 2
        lam, v, q = lam + a * d, v2, q2
    g = X.T @ q - t
    return q * tot, float(np.abs(g / np.where(t == 0, 1, t)).max()), i


def national(part, out):
    key, h5, npz, folder = FILES[part]
    p5 = fetch(HF + h5, "f.h5")
    pn = fetch(HF + npz, "f.npz")
    z = np.load(pn, allow_pickle=True)
    print({k: z[k].shape for k in z.files})
    with pd.HDFStore(p5, "r") as s:
        print(s.keys())
        hh = s["household"]
        tu = s["tax_unit"]
        spm = s["spm_unit"]
        p = s["person"]
    say("read", p.shape, hh.shape, tu.shape, spm.shape)
    keep = [c for c in p.columns if c in ("age", "A_AGE", "A_LINENO", "SPM_WEIGHT", "SPM_ID", "SPM_NUMKIDS", "A_FNLWGT", "source_year", "source_household_id", "person_tax_unit_id", "person_spm_unit_id", "person_family_id", "person_household_id", "employment_income_before_lsr", "self_employment_income_before_lsr", "WSAL_VAL", "person_support_channel", "person_support_clone_index", "tax_unit_role_input", "SPM_SNAPSUB", "is_household_head", "own_children_in_household", "A_MARITL")]
    print("person columns kept", keep)
    print("household columns", list(hh.columns))
    print("tax unit columns", list(tu.columns))
    print("spm unit columns", list(spm.columns))
    p = p[keep].copy()
    w1h = hh["household_weight"].to_numpy(float)
    zf, z0 = z["household_weight"].astype(float), z["initial_household_weight"].astype(float)
    res = {"file": key, "households": len(hh), "npz_rows": len(zf)}
    if len(zf) == len(w1h):
        res["npz_equals_h5"] = float(np.abs(zf - w1h).max() / w1h.max())
        w0h = z0
    else:
        res["npz_equals_h5"] = "length differs"
        w0h = np.full(len(w1h), np.nan)
    print(res)
    pos = pd.Index(hh["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    assert (pos >= 0).all()
    w1, w0 = w1h[pos], w0h[pos]
    age = p["age"].to_numpy(float)
    child = age < 18
    chan = p["person_support_channel"].map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).to_numpy()
    survey = chan == "asec"
    model = p["employment_income_before_lsr"].to_numpy(float)
    raw = p["WSAL_VAL"].to_numpy(float) if "WSAL_VAL" in p else model
    res["children"] = {"final": float(w1[child].sum()), "start": float(w0[child].sum())}
    res["persons"] = {"final": float(w1.sum()), "start": float(w0.sum())}
    res["households_total"] = {"final": float(w1h.sum()), "start": float(w0h.sum())}
    weights = {"final": w1, "start": w0}
    if "SPM_WEIGHT" in p:
        weights["census"] = p["SPM_WEIGHT"].to_numpy(float)
    halves = {"both": None, "survey": survey, "copies": ~survey}
    links = {"spm": "person_spm_unit_id", "tax": "person_tax_unit_id", "family": "person_family_id", "household": "person_household_id"}
    res["tables"] = {}
    units = {}
    for u, link in links.items():
        for wn, wage in (("model", model), ("raw", raw)):
            inv, k, m, first = unit(p[link].to_numpy(), child.astype(float), wage)
            if wn == "model":
                units[u] = (inv, k, m, first)
            for W, w in weights.items():
                for H, sel in halves.items():
                    res["tables"][f"{u}|{wn}|{W}|{H}"] = table(inv, k, m, first, child, w, sel)
        print(u, "units with members in more than one household", int((pd.Series(pos).groupby(inv).nunique() > 1).sum()))
    say("tables")
    # Margin of the file's own figure: resample source homes (all their rows together).
    src = pd.factorize(p["source_year"].astype(str) + "_" + p["source_household_id"].astype(str))[0]
    inv, k, m, first = units["spm"]
    rng = np.random.default_rng(1)
    res["margin"] = {}
    for W in ("final", "start"):
        w = weights[W]
        for H, sel in halves.items():
            ok = child if sel is None else child & sel
            big = ok & (k[inv] >= 4)
            a = np.bincount(src, np.where(ok, w, 0))
            b = np.bincount(src, np.where(big, w, 0))
            r = []
            for _ in range(300):
                g = rng.poisson(1.0, len(a))
                r.append((b * g).sum() / (a * g).sum())
            res["margin"][f"{W}|{H}"] = float(np.std(r))
    # Weight change by home.
    nh = len(hh)
    def ph(x):
        return np.bincount(pos, x, minlength=nh)
    kid_h = ph(child.astype(float))
    wage_h = ph(model)
    half_h = np.zeros(nh, bool)
    half_h[pos] = survey
    big_spm = ph((child & (k[inv] >= 4)).astype(float)) > 0
    maxk = np.zeros(nh)
    np.maximum.at(maxk, pos, k[inv].astype(float))
    ratio = np.divide(w1h, w0h, out=np.zeros(nh), where=w0h > 0)
    chg = {}
    for H, s in (("both", np.ones(nh, bool)), ("survey", half_h), ("copies", ~half_h)):
        for bi in (None, 0, 1, 2):
            for kk in range(6):
                q = s & (np.minimum(maxk, 5) == kk)
                if bi is not None:
                    q &= band(wage_h) == bi
                if not q.sum():
                    continue
                r = ratio[q]
                chg[f"{H}|{'all' if bi is None else BANDS[bi]}|{kk}"] = {
                    "n": int(q.sum()), "start": float(w0h[q].sum()), "final": float(w1h[q].sum()), "ratio": float(w1h[q].sum() / w0h[q].sum()) if w0h[q].sum() else None,
                    "median_ratio": float(np.median(r)), "near_zero": float((w0h[q] * (r < 0.05)).sum() / w0h[q].sum()) if w0h[q].sum() else None,
                    "at_cap": float((w0h[q] * (r > 4.9)).sum() / w0h[q].sum()) if w0h[q].sum() else None,
                    "ess_final": float(w1h[q].sum() ** 2 / (w1h[q] ** 2).sum()) if w1h[q].sum() else 0.0,
                }
    res["change_by_max_kids"] = chg
    # Tax units by number of children under 17, and of any dependent-age children.
    tinv, tk, tm, tfirst = units["tax"]
    c17 = np.bincount(tinv, (age < 17).astype(float)).astype(int)
    c19 = np.bincount(tinv, (age < 19).astype(float)).astype(int)
    size = np.bincount(tinv)
    dep = None
    if "tax_unit_role_input" in p:
        role = p["tax_unit_role_input"].map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).to_numpy()
        print("roles", pd.Series(role).value_counts().to_dict())
        dep = np.bincount(tinv, np.array([("DEP" in r.upper()) for r in role], float)).astype(int)
        joint = np.bincount(tinv, np.array([("SPOUSE" in r.upper()) for r in role], float)) > 0
    tpos = pos[tfirst]
    tab = {}
    for W, wh in (("final", w1h), ("start", w0h)):
        tw = wh[tpos]
        s = survey[tfirst]
        for H, q in (("both", np.ones(len(tw), bool)), ("survey", s), ("copies", ~s)):
            x = {"units": float(tw[q].sum())}
            for nm, c in (("u17", c17), ("u19", c19)) + ((("dep", dep),) if dep is not None else ()):
                x[nm] = np.bincount(np.minimum(c, 5)[q], tw[q], minlength=6).tolist()
                x[nm + "_wage"] = np.bincount(np.minimum(c, 5)[q & (tm > 0)], tw[q & (tm > 0)], minlength=6).tolist()
            tab[f"{W}|{H}"] = x
    res["tax_units_by_children"] = tab
    # Children by age and number of children in the unit.
    ab = np.digitize(age, [5, 10, 15, 18])
    res["children_age_by_kids"] = {W: [[float(w[(ab == a) & (np.minimum(k[inv], 5) == j)].sum()) for j in range(1, 6)] for a in range(4)] for W, w in weights.items()}
    # Which simple totals explain the change.
    adult_b = np.digitize(age, [18, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85])
    Xa = np.column_stack([ph((ab == a).astype(float)) for a in range(4)])
    Xad = np.column_stack([ph((adult_b == a).astype(float)) for a in range(1, 15)])
    one = np.ones((nh, 1))
    def th(x):
        return np.bincount(tpos, x, minlength=nh)
    r17 = th((c17 > 0).astype(float))[:, None]
    r17w = np.column_stack([th(((c17 > 0) & (band(tm) == b)).astype(float)) for b in range(3)])
    rall = np.column_stack([th((band(tm) == b).astype(float)) for b in range(3)])
    r17z = th(((c17 > 0) & (tm <= 0)).astype(float))[:, None]
    wagesum = np.column_stack([ph(np.where(band(tm)[tinv] == b, model, 0)) for b in range(3)])
    kidsw = np.column_stack([ph(np.where((band(tm)[tinv] == b) & (age < 17), 1.0, 0)) for b in range(3)])
    half = half_h.astype(float)[:, None]
    sets = {
        "A child ages + homes": [one, Xa],
        "B returns with children + homes": [one, r17],
        "C child ages + returns with children + homes": [one, Xa, r17],
        "D all ages + homes": [one, Xa, Xad],
        "E all ages + returns with children + homes": [one, Xa, Xad, r17],
        "F all ages + all returns by band + homes": [one, Xa, Xad, rall],
        "G F + returns with children by band": [one, Xa, Xad, rall, r17w],
        "H G + wages by band": [one, Xa, Xad, rall, r17w, wagesum],
        "I H + half": [one, Xa, Xad, rall, r17w, wagesum, half],
        "J I + children under 17 by band": [one, Xa, Xad, rall, r17w, wagesum, half, kidsw],
    }
    se = p["self_employment_income_before_lsr"].to_numpy(float)
    earn = np.bincount(tinv, model + np.maximum(se, 0))
    jt = joint if dep is not None else np.zeros(len(tm), bool)
    lim = np.select([c19 >= 3, c19 == 2, c19 == 1], [59899, 55768, 49084], 18591) + 6920 * jt
    low = (earn > 0) & (earn < lim)
    lowk = np.column_stack([th((low & (np.minimum(c19, 3) == j)).astype(float)) for j in range(4)])
    lowsum = np.column_stack([th(np.where(low & (np.minimum(c19, 3) == j), earn, 0)) for j in range(1, 4)])
    act = th(((c17 > 0) & (earn > 2500) & (earn < 60000)).astype(float))[:, None]
    hi = th(((c17 > 0) & (earn >= lim)).astype(float))[:, None]
    zero = th(((c17 > 0) & (earn <= 0)).astype(float))[:, None]
    snap = ph((p["SPM_SNAPSUB"].to_numpy(float) > 0).astype(float))[:, None]
    sfirst = np.zeros(len(pos), bool)
    sfirst[first] = True
    snaph = ph(((p["SPM_SNAPSUB"].to_numpy(float) > 0) & sfirst).astype(float))[:, None]
    kid4 = ph((child & (k[inv] >= 4)).astype(float))
    kid4b = np.column_stack([ph((child & (k[inv] >= 4) & (band(m)[inv] == b)).astype(float)) for b in range(3)])
    retall = th(np.ones(len(tm)))[:, None]
    ones = th((c19 == 1).astype(float))[:, None]
    twos = th((c19 == 2).astype(float))[:, None]
    threes = th((c19 >= 3).astype(float))[:, None]
    sets.update({
        "K child ages + low-earning returns by 1,2,3+ children + homes": [one, Xa, lowk[:, 1:]],
        "K0 low-earning returns by 1,2,3+ children + homes": [one, lowk[:, 1:]],
        "K1 child ages + low-earning returns with children in all + homes": [one, Xa, lowk[:, 1:].sum(1)[:, None]],
        "L K + higher-earning + zero-earning returns with children": [one, Xa, lowk[:, 1:], hi, zero],
        "L2 L + adult ages": [one, Xa, Xad, lowk[:, 1:], hi, zero],
        "M L + reported food stamp homes and people": [one, Xa, lowk[:, 1:], hi, zero, snap, snaph],
        "M0 child ages + food stamp homes and people + homes": [one, Xa, snap, snaph],
        "N L + all returns": [one, Xa, lowk[:, 1:], hi, zero, retall],
        "O child ages + returns by 1,2,3+ children + homes": [one, Xa, ones, twos, threes],
        "P L + earnings of low returns": [one, Xa, lowk[:, 1:], hi, zero, lowsum],
        "Q M + adult ages + all returns by band + wages by band": [one, Xa, Xad, lowk[:, 1:], hi, zero, snap, snaph, rall, wagesum],
    })
    fine = {}
    eb = np.digitize(earn, [1, 10000, 20000, 30000, 40000, 50000, 60000, 75000, 100000, 200000])
    for jn, jq in (("joint", jt), ("other", ~jt)):
        for e in range(11):
            for kk in range(6):
                q = jq & (eb == e) & (np.minimum(c19, 5) == kk)
                if q.sum():
                    a, b = float(w0h[tpos[q]].sum()), float(w1h[tpos[q]].sum())
                    fine[f"{jn}|{e}|{kk}"] = [int(q.sum()), a, b]
    res["fine"] = fine
    res["proxy_totals"] = {n: [float((c * w0h).sum()), float((c * w1h).sum())] for n, c in {"low1": lowk[:, 1], "low2": lowk[:, 2], "low3plus": lowk[:, 3], "low0": lowk[:, 0], "high": hi[:, 0], "zero": zero[:, 0], "snap_people": snap[:, 0], "snap_homes": snaph[:, 0], "returns": retall[:, 0], "one": ones[:, 0], "two": twos[:, 0], "threeplus": threes[:, 0]}.items()}
    # With a hold on the share in big units, at the start's share: how far the weights must move, and how the other totals hold.
    hold = {}
    pk = w0h / w0h.sum()
    def kl(w):
        q = w / w.sum()
        g = q > 0
        return float((q[g] * np.log(q[g] / pk[g])).sum())
    base_cols = [one, Xa, Xad, lowk, hi, zero, snap, snaph, rall, wagesum]
    Xb = np.column_stack(base_cols)
    tb = Xb.T @ w1h
    wa, ea, _ = tilt(Xb, w0h, tb)
    tot4 = (kid4 * w0h).sum() / (kid_h * w0h).sum() * (kid_h * w1h).sum()
    wb, eb2, _ = tilt(np.column_stack([Xb, kid4]), w0h, np.append(tb, tot4))
    hold = {"without": [share_of(wa, kid4, kid_h), kl(wa), ea, float((wa / w0h).max())], "with": [share_of(wb, kid4, kid_h), kl(wb), eb2, float((wb / w0h).max())], "final_kl": kl(w1h)}
    res["hold"] = hold
    share = lambda wh, sel=child: float((wh[pos] * (sel & (k[inv] >= 4))).sum() / (wh[pos] * sel).sum())
    ok = w0h > 0
    res["tilt"] = {"start": share(w0h), "final": share(w1h)}
    for n, cols in sets.items():
        X = np.column_stack(cols)
        try:
            w, err, it = tilt(X[ok], w0h[ok], X.T @ w1h)
            full = np.zeros(nh)
            full[ok] = w
            res["tilt"][n] = {"four_plus": share(full), "worst": err, "steps": it, "by_band": [share(full, child & (band(m)[inv] == b)) for b in range(3)], "corr_log": float(np.corrcoef(np.log(np.maximum(w, 1e-3) / w0h[ok]), np.log(np.maximum(w1h[ok], 1e-3) / w0h[ok]))[0, 1])}
        except Exception as e:
            res["tilt"][n] = repr(e)
        say("tilt", n)
    res["tilt"]["start_by_band"] = [share(w0h, child & (band(m)[inv] == b)) for b in range(3)]
    res["tilt"]["final_by_band"] = [share(w1h, child & (band(m)[inv] == b)) for b in range(3)]
    # Regression of the log change on the home's make-up.
    y = np.log(np.clip(ratio, 0.02, None))
    names = ["one", "kids0_4", "kids5_9", "kids10_14", "kids15_17", "adults", "returns", "returns_with_children", "wage30_75", "wage75plus", "survey_half", "four_plus_unit"]
    X = np.column_stack([one, Xa, Xad.sum(1), rall.sum(1), r17[:, 0], band(wage_h) == 1, band(wage_h) == 2, half_h, big_spm]).astype(float)
    sw = np.sqrt(w0h)
    beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    res["regression"] = dict(zip(names, beta.tolist()))
    # The rows' own year and half.
    yr = p["source_year"].to_numpy(int)
    res["by_year"] = {f"{h}|{Y}|{W}": (lambda q: [float(w[q].sum()), float((w * (q & (k[inv] >= 4))).sum() / w[q].sum())])(child & (survey if h == "survey" else ~survey) & (yr == Y)) for h in ("survey", "copies") for Y in np.unique(yr) for W, w in weights.items()}
    (out / f"{key}.json").write_text(json.dumps(res))
    diagnostics(key, folder, out)


def diagnostics(key, folder, out):
    p = fetch(HF + folder + "/calibration_diagnostics.json", "d.json")
    d = json.loads(p.read_text())
    print({k: (v if not isinstance(v, (list, dict)) else type(v).__name__) for k, v in d.items()})
    print("options", json.dumps(d.get("options"))[:3000])
    print("build", json.dumps(d.get("build"))[:3000])
    rows = []
    for t in d["targets"]:
        md = t.get("metadata") or {}
        rows.append([t["target_name"], md.get("ledger_geography_level"), t["target"], t["initial_estimate"], t["final_estimate"], t.get("target_loss_weight_share"), t.get("target_loss_weight"), md.get("target_role"), md.get("base_variables")])
    pd.DataFrame(rows, columns=["name", "level", "target", "start", "final", "share", "lw", "role", "base"]).to_csv(out / f"targets-{key}.csv.gz", index=False)
    print("keys of a target", sorted(d["targets"][0]))


def census(part, out):
    year = {"p3": 2024, "p4": 2025, "p5": 2026, "p6": 2023}[part]
    yy = str(year)[2:]
    z = zipfile.ZipFile(fetch(f"{CPS}{year}/march/asecpub{yy}csv.zip", "a.zip"))
    print(z.namelist())
    want = ["PH_SEQ", "PPPOS", "A_LINENO", "PF_SEQ", "A_AGE", "MARSUPWT", "A_FNLWGT", "WSAL_VAL", "SPM_ID", "SPM_WEIGHT", "SPM_NUMKIDS", "TAX_ID", "A_EXPRRP", "FILESTAT", "DEP_STAT"]
    name = [n for n in z.namelist() if re.search(r"pppub\d\d\.csv$", n)][0]
    with z.open(name) as f:
        head = f.readline().decode().strip().replace('"', "").split(",")
    use = [c for c in want if c in head]
    print("missing", set(want) - set(use))
    with z.open(name) as f:
        p = pd.read_csv(f, usecols=use)
    say("read", p.shape)
    w = p["MARSUPWT"].to_numpy(float)
    if w.sum() > 1e9:
        w = w / 100
    ws = p["SPM_WEIGHT"].to_numpy(float)
    if ws.sum() > 1e9:
        ws = ws / 100
    child = p["A_AGE"].to_numpy() < 18
    wage = np.maximum(p["WSAL_VAL"].to_numpy(float), 0)
    res = {"survey_year": year, "persons": float(w.sum()), "children": float(w[child].sum()), "tables": {}}
    links = {"spm": p["SPM_ID"].to_numpy(), "tax": p["TAX_ID"].to_numpy(), "family": p["PH_SEQ"].to_numpy() * 100 + p["PF_SEQ"].to_numpy(), "household": p["PH_SEQ"].to_numpy()}
    units = {}
    for u, ids in links.items():
        units[u] = unit(ids, child.astype(float), wage)
        inv, k, m, first = units[u]
        for W, ww in (("person", w), ("spm", ws)):
            res["tables"][f"{u}|raw|{W}"] = table(inv, k, m, first, child, ww)
    res["numkids_variant"] = {str(j): float(ws[child & (np.minimum(p["SPM_NUMKIDS"].to_numpy(), 5) == j)].sum() / ws[child].sum()) for j in range(6)}
    inv, k, m, first = units["tax"]
    a = p["A_AGE"].to_numpy()
    for nm, lim in (("u17", 17), ("u19", 19)):
        c = np.minimum(np.bincount(inv, (a < lim).astype(float)).astype(int), 5)
        res[f"tax_{nm}"] = np.bincount(c, w[first], minlength=6).tolist()
        res[f"tax_{nm}_wage"] = np.bincount(c[m > 0], w[first][m > 0], minlength=6).tolist()
    (out / f"C{year}.json").write_text(json.dumps(res))
    try:
        r = zipfile.ZipFile(fetch(f"{CPS}{year}/march/CPS_ASEC_ASCII_REPWGT_{year}.ZIP", "r.zip"))
        n = [x for x in r.namelist() if x.upper().endswith(".DAT")][0]
        with r.open(n) as f:
            lines = f.read().decode("ascii").splitlines()
        say("replicates", len(lines), len(lines[0]))
        rw = np.array([[float(s[9 * i : 9 * i + 9]) for i in range(161)] for s in lines], dtype=np.float32)
        key = pd.MultiIndex.from_arrays([[int(s[1449:1454]) for s in lines], [int(s[1454:1456]) for s in lines]])
        at = key.get_indexer(pd.MultiIndex.from_arrays([p["PH_SEQ"].to_numpy(int), p["PPPOS"].to_numpy(int)]))
        print("unmatched", int((at < 0).sum()))
        R = rw[at].astype(float)
        print("full weight ratio", float(R[:, 0].sum() / w.sum()), float(np.abs(R[:, 0] / R[:, 0].sum() - w / w.sum()).max() * len(w)))
        se = {}
        for u in units:
            inv, k, m, first = units[u]
            b = band(m)[inv]
            for bn, q in [("all", child)] + [(BANDS[i], child & (b == i)) for i in range(3)]:
                kk = np.minimum(k[inv], 5)
                D = R[q].sum(0)
                for j in range(1, 6):
                    s = R[q & (kk == j)].sum(0) / D
                    se[f"{u}|{bn}|{j}"] = [float(s[0]), float(np.sqrt(4 / 160 * ((s[1:] - s[0]) ** 2).sum()))]
                s = R[q & (kk >= 4)].sum(0) / D
                se[f"{u}|{bn}|4+"] = [float(s[0]), float(np.sqrt(4 / 160 * ((s[1:] - s[0]) ** 2).sum()))]
        res["se"] = se
    except Exception as e:
        print("replicates failed", repr(e))
    (out / f"C{year}.json").write_text(json.dumps(res))
    say("done")


def tables(out):
    base = "https://www2.census.gov/programs-surveys/acs/summary_file/2024/table-based-SF/"
    for t in ("b17012", "b17023", "b11016", "b11003"):
        for u in (f"data/1YRData/acsdt1y2024-{t}.dat",):
            try:
                f = fetch(base + u, t + ".dat")
                d = pd.read_csv(f, sep="|", dtype=str)
                d[d["GEO_ID"] == "0100000US"].T.to_csv(out / f"{t}.csv")
                print(t, d.shape, int(d["GEO_ID"].str.startswith("0400000US").sum()))
            except Exception as e:
                print(u, repr(e))
            time.sleep(1)


if __name__ == "__main__":
    part, out = sys.argv[1], Path(sys.argv[2])
    if part in FILES:
        national(part, out)
    elif part == "p7":
        tables(out)
    else:
        census(part, out)
    say("end")

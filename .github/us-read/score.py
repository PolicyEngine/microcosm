"""Read some columns of a public US file and save weighted counts. usage: score.py <part> <output folder>"""

import hashlib
import json
import os
import resource
import subprocess
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import tables

HF = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-"
FILES = {
    "p0": ("national/populace-us-2024-spm-20260915/populace_us_2024.h5", "6496cc4393d4"),
    "p1": ("national/populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "23f749c812fc"),
    "p2": ("national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", "e3d0758ca178"),
    "p3": ("national/populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z/microcosm_us_2024.h5", "67a2ed1c0f55"),
    "p4": ("local/populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z/microcosm_us_2024_acs_local.h5", "27d7f9ce6ce1"),
}
PERSON = ["person_id", "person_household_id", "person_spm_unit_id", "person_support_channel", "person_support_role", "is_household_head", "age", "pre_subsidy_rent", "real_estate_taxes", "source_year", "SPM_CAPHOUSESUB", "SPM_TENMORTSTATUS", "SPM_TOTVAL", "PTOTVAL", "household_id", "spm_unit_id", "source_household_id", "employment_income_before_lsr"]
HOUSE = ["household_id", "household_weight", "tenure_type", "H_TENURE", "state_fips", "household_source_id", "household_support_channel", "bedrooms", "source_year", "source_household_id"]
UNIT = ["spm_unit_id", "spm_unit_tenure_type", "receives_housing_assistance", "takes_up_housing_assistance_if_eligible", "spm_unit_energy_subsidy_reported"]
T0 = time.time()


def say(*words):
    print(f"[{time.time() - T0:6.0f}s]", *words, flush=True)


def text(s):
    return s.map(lambda v: v.decode() if isinstance(v, bytes) else str(v))


def words(a):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


class Store:
    """Column-wise reader of a pandas fixed-format file: numbers by memory map, text blocks once."""

    def __init__(self, path):
        self.path, self.h, self.t = path, h5py.File(path, "r"), tables.open_file(path, "r")
        self.text = {}

    def cols(self, key):
        return [c for c in words(self.h[key]["axis0"][:])]

    def read(self, key, want, keep=None, step=150000):
        g, tg = self.h[key], self.t.get_node("/" + key)
        n = len(g["axis1"])
        want = [c for c in want if not c.startswith("puf_capital_gains_tail_")]
        out, i = {}, 0
        rows = np.arange(n) if keep is None else np.flatnonzero(keep)
        while f"block{i}_items" in g:
            names = words(g[f"block{i}_items"][:])
            use = [j for j, c in enumerate(names) if c in want]
            node = getattr(tg, f"block{i}_values")
            if use and isinstance(node, tables.VLArray):
                a = np.asarray(node[0], dtype=object)
                if a.ndim == 1:
                    a = a.reshape(-1, 1) if len(names) == 1 else a
                if a.shape[0] != n:
                    a = a.T
                for j in use:
                    out[names[j]] = plain(a[rows, j])
                del a
            elif use:
                off = h5py.h5d.open(self.h.id, f"{key}/block{i}_values".encode()).get_offset()
                shape, kind = node.shape, node.dtype
                assert shape == (n, len(names)), (key, i, shape, n, len(names))
                m = np.memmap(self.path, mode="r", dtype=kind, offset=off, shape=shape) if off is not None else node
                got = np.empty((len(rows), len(use)), dtype=kind)
                at = 0
                for a in range(0, n, step):
                    r = rows[(rows >= a) & (rows < a + step)] if keep is not None else np.arange(a, min(n, a + step))
                    if not len(r):
                        continue
                    lo, hi = r[0], r[-1] + 1
                    x = np.stack([np.asarray(m[lo:hi, j]) for j in use], axis=1) if off is not None else np.asarray(node[lo:hi])[:, use]
                    got[at : at + len(r)] = x[r - lo]
                    at += len(r)
                for q, j in enumerate(use):
                    out[names[j]] = got[:, q]
            i += 1
        return pd.DataFrame({c: out[c] for c in want if c in out})

    def close(self):
        self.h.close()
        self.t.close()


def plain(v):
    s = pd.Series(v)
    miss = s.isna()
    kinds = set(map(type, s[~miss].unique()[:50]))
    if kinds <= {bool, np.bool_}:
        return s.astype(bool).to_numpy() if not miss.any() else s.astype(float).to_numpy()
    if kinds <= {int, float, np.int64, np.float64}:
        return s.astype(float).to_numpy()
    return s.map(lambda x: x.decode() if isinstance(x, bytes) else str(x), na_action="ignore").to_numpy(dtype=object)


def read(path):
    s, out = Store(path), {}
    for key, want in (("person", PERSON + ["RNTP", "GRNTP", "TEN", "FRNTP"]), ("household", HOUSE + ["household_spine", "RNTP", "GRNTP", "TEN", "FRNTP", "TYPEHUGQ"]), ("spm_unit", UNIT)):
        have = s.cols(key)
        out[key], out[key + " names"] = s.read(key, [c for c in want if c in have]), have
        say(key, out[key].shape, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    s.close()
    return out


def cuts(x, w, at=(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)):
    if not len(x):
        return []
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return [float(x[o][min(np.searchsorted(c, q * c[-1]), len(x) - 1)]) for q in at]


def table(d, by, w, sums=()):
    g = d.groupby(by, dropna=False, observed=True)
    t = g.agg(n=(w, "size"), w=(w, "sum"))
    for s in sums:
        t["sum " + s] = (d[s] * d[w]).groupby([d[b] for b in by], dropna=False, observed=True).sum()
    return json.loads(t.reset_index().to_json(orient="records"))


def main(part, folder):
    name, want = FILES[part]
    path = Path("file.h5")
    subprocess.run(["curl", "-sSL", "--fail", "--retry", "5", "-A", "public-file-reader/1.0", "-o", str(path), HF + name], check=True)
    with open(path, "rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    say(name, sha, path.stat().st_size)
    if not sha.startswith(want):
        raise SystemExit("wrong bytes")
    t = read(path)
    p, h, u = t["person"], t["household"], t["spm_unit"]
    say({k: (v.shape if hasattr(v, "shape") else len(v)) for k, v in t.items()})
    out = {"stamp": {"file": name, "sha256": sha, "commit": os.environ.get("GITHUB_SHA"), "run": os.environ.get("GITHUB_RUN_ID"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}}
    out["columns"] = {k: [c for c in t[k + " names"] if any(x in c.lower() for x in ("rent", "tenure", "hous", "channel", "support", "source", "spm_", "bedroom"))] for k in ("person", "household", "spm_unit")}
    hid = "person_household_id" if "person_household_id" in p else "household_id"
    uid = "person_spm_unit_id" if "person_spm_unit_id" in p else "spm_unit_id"
    chan = next((c for c in ("person_support_channel", "person_support_role") if c in p), None)
    p["chan"] = text(p[chan]) if chan else "all"
    if "household_spine" in h:
        spine = text(h["household_spine"].fillna("none")).set_axis(h["household_id"]).reindex(p[hid]).to_numpy()
        p["chan"] = np.where(spine == "asec_puf", p["chan"], spine)
    p["head"] = p["is_household_head"].fillna(False).astype(bool)
    p["rent"] = pd.to_numeric(p["pre_subsidy_rent"], errors="coerce")
    out["rent missing"] = int(p["rent"].isna().sum())
    p["rent"] = p["rent"].fillna(0.0).astype(float)
    if "SPM_CAPHOUSESUB" not in p:
        p["SPM_CAPHOUSESUB"] = np.nan
    h["tenure"] = text(h["tenure_type"])
    hh = h.set_index("household_id")
    p["w"] = hh["household_weight"].reindex(p[hid]).to_numpy(float)
    p["tenure"] = hh["tenure"].reindex(p[hid]).to_numpy()
    out["rent off head"] = int(((p["rent"] > 0) & ~p["head"]).sum())
    out["people"] = table(p, ["chan"], "w", ["rent"])

    # homes
    out["names"] = {k: [c for c in t[k + " names"] if not c[0].islower()] for k in ("person", "household", "spm_unit")}
    out["home extra"] = {}
    for c in ("RNTP", "TEN", "TYPEHUGQ"):
        if c in h:
            out["home extra"][c] = [float(h[c].notna().sum()), float((pd.to_numeric(h[c], errors="coerce") > 0).sum())]
    if "RNTP" in h and "TEN" in h:
        z = pd.DataFrame({"ten": h["TEN"].fillna(-1).astype(float), "tenure": text(h["tenure_type"]), "paid": pd.to_numeric(h["RNTP"], errors="coerce").fillna(0) > 0, "RNTP": pd.to_numeric(h["RNTP"], errors="coerce").fillna(0).astype(float), "w": h["household_weight"].astype(float), "spine": text(h["household_spine"].fillna("none"))})
        out["raw"] = table(z, ["spine", "ten", "tenure", "paid"], "w", ["RNTP"])
    g = p.groupby(hid)
    r = pd.DataFrame({"rent": g["rent"].sum(), "chan": g["chan"].first(), "size": g.size(), "head": g["head"].sum(), "units": g[uid].nunique()})
    if "SPM_TOTVAL" in p:
        r["cash"] = p.drop_duplicates(uid).groupby(hid)["SPM_TOTVAL"].sum().astype(float)
    r["year"] = g["source_year"].first() if "source_year" in p else 0
    r = r.join(hh[[c for c in ("household_weight", "tenure", "H_TENURE", "state_fips", "household_source_id", "bedrooms") if c in hh]])
    r["w"] = r["household_weight"].astype(float)
    r["has"] = r["rent"] > 0
    out["homes"] = table(r, ["chan", "tenure", "has"], "w", ["rent"])
    out["homes raw"] = table(r, ["chan", "H_TENURE", "has"], "w", ["rent"]) if "H_TENURE" in r else None
    out["homes year"] = table(r, ["chan", "year", "tenure", "has"], "w", ["rent"])
    out["homes heads"] = table(r, ["chan", "head"], "w")
    k = r[r["tenure"] == "RENTED"]
    out["renters by state"] = table(k, ["chan", "state_fips", "has"], "w", ["rent"])
    out["renters by size"] = table(k.assign(size=k["size"].clip(upper=6)), ["chan", "size", "has"], "w", ["rent"])
    if "cash" in k:
        k = k.assign(band=pd.cut(k["cash"], [-np.inf, 0, 10e3, 20e3, 35e3, 50e3, 75e3, 100e3, 150e3, np.inf], labels=False))
        out["renters by cash"] = table(k, ["chan", "band", "has"], "w", ["rent"])
    out["rent cuts"] = {f"{c}/{q}": cuts(d["rent"].to_numpy(), d["w"].to_numpy()) for (c, q), d in r[r["has"]].groupby(["chan", "tenure"])}
    out["renter cuts with zeros"] = {c: cuts(d["rent"].to_numpy(), d["w"].to_numpy()) for c, d in r[r["tenure"] == "RENTED"].groupby("chan")}
    # simple correlations
    z = k[k["has"]]
    for c, d in z.groupby("chan"):
        m = d.groupby("state_fips")["rent"].transform("mean")
        out.setdefault("fit", {})[c] = {"size": float(np.corrcoef(d["size"], d["rent"])[0, 1]), "state share": float(m.var() / d["rent"].var()), "cash": float(d["cash"].rank().corr(d["rent"].rank())) if "cash" in d else None}
    if "household_source_id" in r:
        a = r[r["chan"] == "asec"].drop_duplicates("household_source_id").set_index("household_source_id")
        for c in sorted(set(r["chan"]) - {"asec"}):
            b = r[r["chan"] == c]
            m = a["rent"].reindex(b["household_source_id"]).to_numpy(float)
            q = a["tenure"].reindex(b["household_source_id"]).to_numpy()
            ok = ~np.isnan(m)
            out.setdefault("twins", {})[c] = {"rows": len(b), "with twin": int(ok.sum()), "same rent": int((np.abs(m - b["rent"].to_numpy()) < 0.01)[ok].sum()), "same tenure": int((q == b["tenure"].to_numpy())[ok].sum())}

    (folder / f"{part}.json").write_text(json.dumps(out, default=float))
    say("homes saved")
    # units
    g = p.groupby(uid)
    q = pd.DataFrame({"rent": g["rent"].sum(), "chan": g["chan"].first(), "with head": g["head"].any(), "w": g["w"].first(), "home tenure": g["tenure"].first(), "own": g["SPM_CAPHOUSESUB"].first().astype(float), "home": g[hid].first(), "people": g.size(), "kids": (p["age"] < 18).groupby(p[uid]).sum()})
    u = u.set_index("spm_unit_id")
    q["tenure"] = text(u["spm_unit_tenure_type"]).reindex(q.index).to_numpy()
    q["gets"] = u["receives_housing_assistance"].reindex(q.index).fillna(False).astype(bool).to_numpy()
    q["takes"] = u["takes_up_housing_assistance_if_eligible"].reindex(q.index).fillna(False).astype(bool).to_numpy() if "takes_up_housing_assistance_if_eligible" in u else False
    q["has"] = q["rent"] > 0
    q["own has"] = q["own"] > 0
    q["home has"] = q["home"].map(r["has"])
    q["w kids"] = q["w"] * q["kids"]
    out["units"] = table(q, ["chan", "tenure", "with head", "has"], "w", ["rent"])
    out["units aid"] = table(q, ["chan", "tenure", "gets", "own has", "with head", "has"], "w", ["rent", "own"])
    out["units aid takes"] = table(q, ["chan", "gets", "takes"], "w")
    out["units cross"] = table(q, ["chan", "tenure", "home tenure", "has"], "w", ["rent"])
    out["units home has"] = table(q, ["chan", "tenure", "with head", "home has"], "w")
    d = q[q["gets"]]
    out["aid rent cuts"] = {f"{c}": cuts(e["rent"].to_numpy(), e["w"].to_numpy()) for c, e in d.groupby("chan")}
    out["aid own cuts"] = {f"{c}": cuts(e["own"].fillna(0).to_numpy(), e["w"].to_numpy()) for c, e in q[q["own has"]].groupby("chan")}
    out["w kids of aided"] = {str(c): float(e["w kids"].sum()) for c, e in d.groupby("chan")}
    (folder / f"{part}.json").write_text(json.dumps(out, default=float))
    say("done")


if __name__ == "__main__":
    try:
        main(sys.argv[1], Path(sys.argv[2]))
    except Exception:
        traceback.print_exc()
        sys.exit(3)

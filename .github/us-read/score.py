"""Weighted totals of one income line on a public US file, by state and by source of the record. usage: score.py <part> <output folder>

part s runs the made-up test only. Totals only: a cell under ten homes, or with one home making over half of it, stays hidden.
"""
import gc
import hashlib
import json
import multiprocessing as mp
import os
import resource
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
from importlib import metadata
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_MAX_THREADS"):
    os.environ.setdefault(k, "1")
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
import numpy as np
import pandas as pd

REV = "5d986da457223e7546cdee72e6d53ebf2aba4167"
LOC = f"https://huggingface.co/datasets/policyengine/populace-us/resolve/{REV}/releases/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z/"
SHA = {"microcosm_us_2024_acs_local.h5": "27d7f9ce6ce1d9896cb68ad19b6f8a7462d0b297ef549f33b0a006d81f43f2ec", "calibration_diagnostics.json": "117ba1d82fb3fb0b15d09fea70757aafde59febedeca41aae2ff7ec524229ae5"}
LINE, FILER = "total_self_employment_income", "files_return_for_aca_ptc"
STORED = ["self_employment_income_before_lsr", "sstb_self_employment_income_before_lsr"]
ROWS = "historic_table_2.state_broad."
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
SOURCES = ["acs", "survey", "copy", "gains copy"]
Y, SIZE, MIN_HOMES, MAX_TOP = 2024, 15000, 10, 0.5
T0 = time.time()


def say(*a):
    r = resource.getrusage
    print(f"[{time.time() - T0:6.0f}s {r(resource.RUSAGE_SELF).ru_maxrss / 1024**2:4.1f}G {r(resource.RUSAGE_CHILDREN).ru_maxrss / 1024**2:4.1f}G]", *a, flush=True)


def room():
    here = Path(os.environ.get("RUNNER_TEMP", ".")) / "big"
    try:
        subprocess.run("sudo mkdir -p /mnt/big && sudo chown $(id -u) /mnt/big", shell=True, check=True)
        if shutil.disk_usage("/mnt/big").free > shutil.disk_usage(here.parent).free:
            here = Path("/mnt/big")
    except Exception as e:
        say("one disk", repr(e)[:80])
    here.mkdir(parents=True, exist_ok=True)
    return here


def fetch(name, to):
    for k in range(4):
        try:
            q = urllib.request.Request(LOC + name, headers={"User-Agent": "microcosm-study/1.0"})
            with urllib.request.urlopen(q) as r, open(to, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 23)
            break
        except Exception as e:
            say("again", repr(e)[:100])
            time.sleep(15 * (k + 1))
    h = hashlib.sha256()
    with open(to, "rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    if h.hexdigest() != SHA[name]:
        raise SystemExit(f"{name}: other bytes than expected")
    say("got", name, os.path.getsize(to))
    return str(to)


def words(a):
    return [x.decode() if isinstance(x, bytes) else str(x) for x in a]


def plain(v):
    s = pd.Series(v)
    miss = s.isna()
    kinds = set(map(type, s[~miss].unique()[:50]))
    if kinds <= {bool, np.bool_}:
        return s.astype(bool).to_numpy() if not miss.any() else s.astype(float).to_numpy()
    if kinds <= {int, float, np.int64, np.float64}:
        return s.astype(float).to_numpy()
    return s.map(lambda x: x.decode() if isinstance(x, bytes) else str(x), na_action="ignore").to_numpy(dtype=object)


class Store:
    """Reader of a pandas fixed-format file: numbers by memory map, text blocks from side files."""

    def __init__(self, path, side):
        import h5py
        import tables

        self.h5py, self.tables = h5py, tables
        self.path, self.side = str(path), Path(side)
        self.h, self.t = h5py.File(path, "r"), tables.open_file(path, "r")

    def cols(self, key):
        return words(self.h[key]["axis0"][:])

    def blocks(self, key):
        g, i = self.h[key], 0
        while f"block{i}_items" in g:
            yield i, words(g[f"block{i}_items"][:]), getattr(self.t.get_node("/" + key), f"block{i}_values")
            i += 1

    def text(self, key, want):
        """Write every wanted text column of a table to side files, once."""
        n = len(self.h[key]["axis1"])
        for _, names, node in self.blocks(key):
            if not isinstance(node, self.tables.VLArray) or not set(names) & set(want):
                continue
            a = np.asarray(node[0], dtype=object)
            if a.ndim == 1:
                a = a.reshape(-1, 1)
            if a.shape[0] != n:
                a = a.T
            for j, c in enumerate(names):
                if c not in want:
                    continue
                x = plain(a[:, j])
                if x.dtype == object:
                    code, cat = pd.factorize(x)
                    np.save(self.side / f"{key}.{c}.code.npy", code.astype(np.int32))
                    (self.side / f"{key}.{c}.json").write_text(json.dumps([str(q) for q in cat]))
                else:
                    np.save(self.side / f"{key}.{c}.npy", x)
            del a
            gc.collect()

    def read(self, key, want, rows=None):
        n = len(self.h[key]["axis1"])
        rows = np.arange(n) if rows is None else rows
        out = {}
        for i, names, node in self.blocks(key):
            use = [j for j, c in enumerate(names) if c in want]
            if not use:
                continue
            if isinstance(node, self.tables.VLArray):
                for j in use:
                    c = names[j]
                    if (self.side / f"{key}.{c}.npy").exists():
                        out[c] = np.asarray(np.load(self.side / f"{key}.{c}.npy", mmap_mode="r")[rows])
                    else:
                        cat = np.array(json.loads((self.side / f"{key}.{c}.json").read_text()) + [None], dtype=object)
                        out[c] = cat[np.asarray(np.load(self.side / f"{key}.{c}.code.npy", mmap_mode="r")[rows])]
                continue
            off = self.h5py.h5d.open(self.h.id, f"{key}/block{i}_values".encode()).get_offset()
            assert node.shape == (n, len(names)), (key, i)
            if off is not None:
                m = np.memmap(self.path, mode="r", dtype=node.dtype, offset=off, shape=node.shape)
                got = np.concatenate([np.asarray(m[r])[:, use] for r in np.array_split(rows, max(1, len(rows) // 40000))]) if len(rows) else np.empty((0, len(use)))
            else:
                got = np.asarray(node[rows.min() : rows.max() + 1])[rows - rows.min()][:, use]
            for q, j in enumerate(use):
                out[names[j]] = got[:, q]
        return pd.DataFrame({c: out[c] for c in want if c in out})

    def close(self):
        self.h.close()
        self.t.close()


def prepare(disk):
    """Find the homes that hold the line at all; the rest can't change any total."""
    s = Store(disk / "d.h5", disk)
    want = {k: [c for c in s.cols(k) if c[0].islower() and not c.startswith("puf_capital_gains_tail_")] for k in ("household", "person") + GROUPS}
    s.text("person", want["person"])
    gc.collect()
    for k in ("household",) + GROUPS:
        s.text(k, want[k])
    say("text done")
    h = s.read("household", ["household_id", "household_spine", "household_support_clone_index", "household_weight", "state_fips"])
    q = s.read("person", ["person_household_id", *STORED] + [f"person_{g}_id" for g in GROUPS])
    at = pd.Index(h["household_id"]).get_indexer(q["person_household_id"])
    assert (at >= 0).all() and all(c in q for c in STORED)
    np.save(disk / "at.person.npy", at.astype(np.int32))
    for g in GROUPS:
        i = s.read(g, [f"{g}_id"])[f"{g}_id"]
        m = pd.Index(i).get_indexer(q[f"person_{g}_id"])
        x = np.full(len(i), -1, np.int32)
        x[m] = at
        np.save(disk / f"at.{g}.npy", x)
    s.close()
    v = q[STORED].fillna(0).to_numpy(float)
    use = np.flatnonzero(np.bincount(at, (v != 0).any(axis=1), len(h)) > 0)
    spine = h["household_spine"].astype(str).to_numpy()
    clone = pd.to_numeric(h["household_support_clone_index"], errors="coerce").fillna(-1).to_numpy().astype(int)
    src = np.where(spine == "acs_2024_1yr", 0, np.where((clone >= 0) & (clone <= 2), clone + 1, -1))
    assert (src >= 0).all()
    w = h["household_weight"].to_numpy(float)
    np.savez("w.npz", use=use, w=w, src=src, st=pd.to_numeric(h["state_fips"]).to_numpy().astype(int))
    Path("want.json").write_text(json.dumps(want))
    say("prepared", len(h), "homes", {SOURCES[k]: [int((src == k).sum()), float(w[src == k].sum())] for k in range(4)}, "used", len(use), "stored totals bn", {c: float((q[c].fillna(0).to_numpy(float) * w[at]).sum() / 1e9) for c in STORED}, "stored below zero", int((v < 0).any(axis=1).sum()))


def chunk(a):
    try:
        return work(*a)
    except Exception:
        return traceback.format_exc()


def work(j, disk, rows):
    """The line and the filing answer for every tax unit of some homes, by the model."""
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset

    s = Store(disk / "d.h5", disk)
    want = json.loads(Path("want.json").read_text())
    h = s.read("household", want["household"], rows)
    inside = np.zeros(len(s.h["household"]["axis1"]), bool)
    inside[rows] = True
    t = {}
    for k in ("person",) + GROUPS:
        x = np.load(disk / f"at.{k}.npy", mmap_mode="r")
        t[k] = s.read(k, want[k], np.flatnonzero(inside[np.maximum(x, 0)] & (x >= 0)))
    s.close()
    p = t.pop("person")
    for c in ("parent_1_id", "parent_2_id"):
        if c in p:
            p[c] = p[c].fillna(0).astype("int64")
    ds = USSingleYearDataset(person=p, household=h, **t, time_period=Y)
    try:
        from policyengine_us.data import extend_single_year_dataset

        ds = extend_single_year_dataset(ds, end_year=Y)
    except Exception as e:
        print("not cut to one year", repr(e)[:200])
    sim = Microsimulation(dataset=ds)
    known = sim.tax_benefit_system.variables
    get = lambda v: (lambda x: np.asarray(getattr(x, "values", x)).astype(float))(sim.calculate(v, Y))
    ids = np.asarray(sim.calculate("tax_unit_id", Y)).astype(np.int64)
    mem = pd.Index(ids).get_indexer(p["person_tax_unit_id"].to_numpy().astype(np.int64))
    at = pd.Index(h["household_id"].to_numpy()).get_indexer(p["person_household_id"].to_numpy())
    assert (mem >= 0).all() and (at >= 0).all() and known[LINE].entity.key == "person" and known[FILER].entity.key == "tax_unit"
    home = np.zeros(len(ids), int)
    home[mem] = at
    line = np.bincount(mem, get(LINE), len(ids))
    kept = np.bincount(mem, p[STORED].fillna(0).to_numpy(float).sum(axis=1), len(ids))
    np.savez(f"r{j}.npz", home=rows[home], x=line, kept=kept, f=get(FILER) > 0)
    return j


def cell(d, m):
    q = d[m]
    if not len(q):
        return {"units": 0.0, "bn": 0.0, "homes": 0}
    by = (q.x.abs() * q.w).groupby(q.home).sum()
    n = int(len(by))
    if n < MIN_HOMES or by.max() > MAX_TOP * by.sum():
        return {"hidden": True, "homes": n if n >= MIN_HOMES else "1 to 9"}
    return {"units": float(q.w.sum()), "bn": float((q.x * q.w).sum() / 1e9), "homes": n, "top ten share": float(np.sort(by.to_numpy())[::-1][:10].sum() / by.sum())}


def tally(d):
    """d: one row a tax unit with home, src, st, w, x, f."""
    out = {"nation": {}, "state": {}}
    for who, a in (("filers", d.f), ("all units", pd.Series(True, index=d.index))):
        for side, b in (("loss", d.x < 0), ("gain", d.x > 0)):
            out["nation"][f"{who}|{side}"] = {"all": cell(d, a & b)} | {SOURCES[k]: cell(d, a & b & (d.src == k)) for k in range(4)}
    for s in sorted(set(d.st)):
        for side, b in (("loss", d.x < 0), ("gain", d.x > 0)):
            m = d.f & b & (d.st == s)
            r = {"all": cell(d, m)}
            part = {"acs": cell(d, m & (d.src == 0)), "survey": cell(d, m & (d.src == 1)), "copies": cell(d, m & (d.src >= 2))}
            if any("hidden" in v for v in part.values()) or "hidden" in r["all"]:  # one hidden part could be worked out from the rest
                part = {k: {"homes": v["homes"]} for k, v in part.items()} | {"hidden": True}
            out["state"][f"{s}|{side}"] = r | {"parts": part}
    return out


def published(d, path):
    """The file's own 102 state rows of this line against the same rows counted here."""
    f = d[d.f]
    a, n = (f.x * f.w).groupby(f.st).sum(), f.w[f.x != 0].groupby(f.st[f.x != 0]).sum()
    out = {}
    for t in json.load(open(path))["targets"]:
        name = t["target_name"].split("@")[0]
        if ROWS in name and "schedule_c_income_" in name:
            s, k = int(t["metadata"]["state_fips"]), name.rsplit("_", 1)[1]
            out[f"{s}|{k}"] = [float((a if k == "amount" else n).get(s, 0.0)), t["final_estimate"], t["target"]]
    return out


def selftest():
    """Twenty-two made-up homes, worked out by hand."""
    n = 11
    d = pd.DataFrame({"home": range(2 * n), "src": [0] * n + [1] * n, "st": [6] * (2 * n), "w": [2.0] * n + [1.0] * n, "x": [-1e9] * n + [3e9] * n, "f": [True] * (n - 1) + [False] + [True] * n})
    r = tally(d)
    assert r["nation"]["filers|loss"]["all"]["units"] == 20 and r["nation"]["filers|loss"]["all"]["bn"] == -20 and r["nation"]["all units|loss"]["acs"]["bn"] == -22
    assert r["nation"]["filers|loss"]["survey"]["units"] == 0 and r["nation"]["filers|gain"]["survey"]["bn"] == 33 and r["state"]["6|loss"]["parts"]["acs"]["units"] == 20
    d.loc[1:, "x"] = d.x[1:].clip(lower=0)
    r = tally(d)
    assert r["nation"]["filers|loss"]["all"] == {"hidden": True, "homes": "1 to 9"} and r["state"]["6|loss"]["parts"]["hidden"]
    d = pd.DataFrame({"home": range(12), "src": 0, "st": 9, "w": 1.0, "x": [-100.0] + [-1.0] * 11, "f": True})
    assert tally(d)["state"]["9|loss"]["all"] == {"hidden": True, "homes": 12}
    say("selftest ok")


def main(out):
    disk = room()
    say(shutil.disk_usage(disk).free // 10**9, "GB free")
    fetch("calibration_diagnostics.json", "diag.json")
    fetch("microcosm_us_2024_acs_local.h5", disk / "d.h5")
    subprocess.run([sys.executable, sys.argv[0], "prepare", str(disk)], check=True)
    z = np.load("w.npz")
    use, w, src, st = (z[k] for k in ("use", "w", "src", "st"))
    parts = [use[i : i + SIZE] for i in range(0, len(use), SIZE)]
    with mp.get_context("fork").Pool(4, maxtasksperchild=1) as pl:
        for i, x in enumerate(pl.imap_unordered(chunk, [(j, disk, q) for j, q in enumerate(parts)])):
            if isinstance(x, str):
                say("failed", x[-1500:])
                pl.terminate()
                sys.exit(3)
            say("part", i + 1, "of", len(parts))
    r = [np.load(f"r{j}.npz") for j in range(len(parts))]
    d = pd.DataFrame({k: np.concatenate([q[k] for q in r]) for k in ("home", "x", "kept", "f")})
    d["w"], d["src"], d["st"] = w[d.home], src[d.home], st[d.home]
    res = tally(d)
    res["model line against stored columns, largest gap $"] = float((d.x - d.kept).abs().max())
    res["rows"] = rows = published(d, "diag.json")
    gap = {k: max(abs(a / b - 1) for q, (a, b, _) in rows.items() if q.endswith(k)) for k in ("amount", "returns")}
    res["rows, largest gap"], res["rows, number"] = gap, len(rows)
    say("rows", len(rows), gap)
    v = {p: metadata.version(p) for p in ("policyengine-us", "policyengine-core", "numpy", "pandas")}
    res["stamp"] = {"file": LOC, "sha256": SHA, "versions": v, "year": Y, "line": LINE, "filers": FILER, "github run": os.environ.get("GITHUB_RUN_ID"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (out / "results.json").write_text(json.dumps(res, indent=1))
    say("end")


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare(Path(sys.argv[2]))
    else:
        selftest()
        if sys.argv[1] != "s":
            main(Path(sys.argv[2]))

"""Run the package's own tax model on a public file, in blocks of whole homes. usage: score.py <part> <output folder>"""

import gc
import hashlib
import json
import multiprocessing as mp
import os
import resource
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
T0 = time.time()
GROUPS = ("tax_unit", "spm_unit", "family", "marital_unit")
HF = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-"
FILES = {
    "s1": ("local/populace-us-2024-buildo-acs-local-766b7c7-20261017T030317Z/populace_us_2024_acs_local.h5", "3ce781c440a7f933b1d952ff4e9d9f65f4698c64b94d2fad165af0c662838d6c"),
    "s2": ("local/populace-us-2024-buildo-acs-local-5e8944bfa-20261205T213746Z/microcosm_us_2024_acs_local.h5", "c5c2f642e63c8e77ad958f60b8d6915401a396cd6d53c4d3e4f13c36ea243cc9"),
    "s3": ("local/populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z/microcosm_us_2024_acs_local.h5", "27d7f9ce6ce1d9896cb68ad19b6f8a7462d0b297ef549f33b0a006d81f43f2ec"),
    "n0": ("national/populace-us-2024-buildp-sparse-rmloss100-cae8640-20260728T011454Z/populace_us_2024.h5", "48b9d479fb4fd1c3537f9383ce4697d130b6f618658409d74f6233c43b994c7e"),
    "n1": ("national/populace-us-2024-spm-20260915/populace_us_2024.h5", "6496cc4393d4d3c6574f76eca231de5898c803b9067645591fd5c4d3e65aee84"),
    "n2": ("national/populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5", "23f749c812fca2c4674a51ec82d9e03c223816d26f72f3617f3856d602647f08"),
    "n3": ("national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024.h5", "e3d0758ca178f67e19a642eb7b132966ed17eb28373ad2a7652b52ea8daa0864"),
}
OLD = ("https://huggingface.co/policyengine/policyengine-us-data/resolve/99e0ec7e784cdba43dd21ff1d80a081599a7a537/enhanced_cps_2024.h5", "0ce549af18753287c097718362b8cd5cdccfc47953acf7f282709d604cf314d2")
EDGES = [-np.inf, 2e5, 5e5, 1e6, 2e6, 5e6, 1e7, np.inf]
NAMES = ["under 200k", "200-500k", "500k-1m", "1-2m", "2-5m", "5-10m", "10m+"]
FAR = "2100-12-31"
STATUSES = ["SINGLE", "JOINT", "SEPARATE", "HEAD_OF_HOUSEHOLD", "SURVIVING_SPOUSE"]


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.0f}s {peak:5.1f}G]", *words, flush=True)


def shell(*words):
    done = subprocess.run(words, capture_output=True, text=True)
    say("ran", words[0:3], done.returncode, done.stderr[-300:])
    return done.returncode


def fetch(url, sha, path):
    for attempt in range(5):
        rc = shell("curl", "-sSL", "--fail", "--retry", "5", "-A", "public-file-reader/1.0", "-o", str(path), url)
        if rc == 0:
            with open(path, "rb") as f:
                got = hashlib.file_digest(f, "sha256").hexdigest()
            if got != sha:
                raise SystemExit(f"wrong bytes {got}")
            say("fetched", path.stat().st_size)
            return path
        time.sleep(60 * (attempt + 1))
    raise SystemExit("no file")


# ---------------------------------------------------------------- the file


def link(person, group):
    return next(c for c in (f"person_{group}_id", f"{group}_id") if c in person)


def only(tables, fips):
    """One state's homes."""
    h = tables["household"]
    h = h[h["state_fips"].astype(int) == fips].reset_index(drop=True)
    p = tables["person"]
    p = p[p[link(p, "household")].isin(set(h["household_id"]))].reset_index(drop=True)
    return {"person": p, "household": h} | {g: tables[g][tables[g][f"{g}_id"].isin(set(p[link(p, g)]))].reset_index(drop=True) for g in GROUPS if g in tables}


def read_tables(path, fips=None):
    """Tables of the file, or of some states' homes. Weights are unchanged."""
    with pd.HDFStore(path, mode="r") as s:
        keys = {k.strip("/") for k in s.keys()}
        house = s["household"].reset_index(drop=True)
        if fips:
            house = house[house["state_fips"].astype(int).isin(fips)].reset_index(drop=True)
        ids = set(house["household_id"])
        if fips and s.get_storer("person").is_table:
            n, step, parts = s.get_storer("person").nrows, 200_000, []
            for a in range(0, n, step):
                c = s.select("person", start=a, stop=a + step)
                parts.append(c[c[link(c, "household")].isin(ids)].copy())
            person = pd.concat(parts, ignore_index=True)
        else:
            person = s["person"]
            person = person[person[link(person, "household")].isin(ids)].reset_index(drop=True)
        out = {"person": person, "household": house}
        for g in GROUPS:
            if g in keys:
                t = s[g]
                out[g] = t[t[f"{g}_id"].isin(set(person[link(person, g)]))].reset_index(drop=True)
        year = int(s["_time_period"].iloc[0]) if "_time_period" in keys else 2024
    say("tables", {k: t.shape for k, t in out.items()}, "year", year)
    return out, year


def cut(tables, year, blocks, folder):
    """Write whole homes in blocks."""
    folder.mkdir(exist_ok=True)
    person, house = tables["person"], tables["household"]
    paths = []
    for i, rows in enumerate(np.array_split(np.arange(len(house)), blocks)):
        h = house.iloc[rows].reset_index(drop=True)
        p = person[person[link(person, "household")].isin(set(h["household_id"]))].reset_index(drop=True)
        b = {"person": p, "household": h} | {g: tables[g][tables[g][f"{g}_id"].isin(set(p[link(p, g)]))].reset_index(drop=True) for g in GROUPS if g in tables}
        paths.append(folder / f"b{i:03d}.pkl")
        pd.to_pickle((b, year), paths[-1])
    return paths


# ---------------------------------------------------------------- the changes


def value(path, day):
    from policyengine_core.parameters import get_parameter
    from policyengine_us.system import system

    return get_parameter(system.parameters, path)(day)


def change(name):
    """A parameter change by name."""
    on = lambda start, v: {f"{start}.{FAR}": v}
    if name == "wa":
        return {"gov.states.wa.tax.income.millionaires_tax.in_effect": on("2028-01-01", False)}
    if name == "ca":
        return {"gov.contrib.states.ca.prop3.in_effect": on("2031-01-01", True)}
    if name == "co":
        return {"gov.contrib.states.co.progressive_income_tax.in_effect": on("2027-01-01", True)}
    if name == "cx":
        return {f"gov.states.ca.tax.income.rates.{s}[{n}].rate": on("2031-01-01", 0.093) for s in ("single", "joint", "separate", "head_of_household", "surviving_spouse") for n in (6, 7, 8)}
    if name in ("mt", "mr"):
        rate = {"2028-01-01.2028-12-31": 0.05, "2029-01-01.2100-12-31": 0.047}
        out = {f"gov.states.mt.tax.income.main.{s}[1].rate": rate for s in ("single", "joint", "head_of_household", "separate", "surviving_spouse")}
        return out if name == "mr" else out | {"gov.states.mt.tax.income.credits.eitc.match": on("2028-01-01", 0.3)}
    if name == "o45":
        return {f"gov.irs.capital_gains.rates.{n}": on("2027-01-01", r) for n, r in ((1, 0.02), (2, 0.17), (3, 0.22))}
    if name == "o37":
        return {f"gov.irs.income.bracket.rates.{n}": on("2027-01-01", r) for n, r in ((6, 0.37), (7, 0.39))}
    if name == "o38":
        up = {y: float(value("gov.irs.uprating", f"{y}-01-01")) for y in range(2027, 2037)}
        out = {"gov.contrib.crfb.surtax.in_effect": on("2027-01-01", True)}
        for kind, line in (("single", 300_000), ("joint", 600_000)):
            out[f"gov.contrib.crfb.surtax.rate.{kind}[1].threshold"] = {f"{y}-01-01.{FAR if y == 2036 else f'{y}-12-31'}": line * up[y] / up[2027] for y in up}
            out[f"gov.contrib.crfb.surtax.rate.{kind}[1].rate"] = on("2027-01-01", 0.02)
            out[f"gov.contrib.crfb.surtax.rate.{kind}[2].rate"] = on("2027-01-01", 0.02)
        return out
    if name == "r7":
        return {"gov.irs.income.bracket.rates.7": on("2026-01-01", 0.396)}
    if name in ("t1", "t2", "t3"):
        single, joint, head = {"t1": (1_884_425, 2_120_000, 2_002_200), "t2": (1_528_875, 1_720_000, 1_624_400), "t3": (1_388_875, 1_562_500, 1_475_650)}[name]
        line = {"SINGLE": single, "JOINT": joint, "SEPARATE": joint / 2, "HEAD_OF_HOUSEHOLD": head, "SURVIVING_SPOUSE": joint}
        c, i = "gov.contrib.additional_tax_bracket", "gov.irs.income.bracket"
        out = {f"{c}.in_effect": on("2026-01-01", True)}
        out |= {f"{c}.bracket.rates.{n}": on("2026-01-01", float(value(f"{i}.rates.{n}", "2026-01-01"))) for n in range(1, 8)}
        out |= {f"{c}.bracket.thresholds.{n}.{s}": on("2026-01-01", float(value(f"{i}.thresholds.{n}.{s}", "2026-01-01"))) for n in range(1, 7) for s in STATUSES}
        out |= {f"{c}.bracket.thresholds.7.{s}": on("2026-01-01", float(line[s])) for s in STATUSES}
        return out | {f"{c}.bracket.rates.8": on("2026-01-01", 0.396)}
    if name == "wt":
        return {"gov.contrib.congress.watca.in_effect": {f"2020-01-01.{FAR}": True}, "gov.contrib.congress.watca.surtax.in_effect": {f"2020-01-01.{FAR}": True}}
    if name == "wn":
        return {"gov.contrib.congress.watca.in_effect": {f"2020-01-01.{FAR}": True}, "gov.contrib.congress.watca.surtax.in_effect": {f"2020-01-01.{FAR}": False}}
    if name == "it":
        path, drop = "gov.irs.deductions.deductions_if_itemizing", "itemized_taxable_income_deductions"
        return {path: {"2026-01-01.2028-12-31": [x for x in value(path, "2026-01-01") if x != drop], f"2029-01-01.{FAR}": [x for x in value(path, "2029-01-01") if x != drop]}}
    if name == "qb":
        q = "gov.irs.deductions.qbi"
        return {f"{q}.max.rate": on("2026-01-01", 0), f"{q}.max.reit_ptp_rate": on("2026-01-01", 0), f"{q}.deduction_floor.in_effect": on("2026-01-01", False)}
    if name == "al":
        return {"gov.irs.ald.deductions": on("2026-01-01", ["alimony_expense"])}
    raise ValueError(name)


def reform_of(name):
    if name == "none":
        return None, {}
    from policyengine_core.reforms import Reform

    d = change(name)
    r = Reform.from_dict(d, country_id="us")
    if name in ("wt", "wn"):
        from policyengine_us.reforms.congress.watca.working_americans_tax_cut_act import create_watca

        r = (create_watca(), r)
    return r, d


def applied(sim, d):
    """Refuse a change that the simulation doesn't carry."""
    from policyengine_core.parameters import get_parameter

    for path, periods in d.items():
        node = get_parameter(sim.tax_benefit_system.parameters, path)
        for span, want in periods.items():
            got = node(span.split(".")[0])
            same = list(got) == list(want) if isinstance(want, list) else abs(float(got) - float(want)) < 1e-9
            if not same:
                raise RuntimeError(f"not applied: {path} {span} {got!r} {want!r}")


# ---------------------------------------------------------------- one block


def deep(fn, *args):
    """Run on a thread with a deep stack."""
    box = {}

    def go():
        try:
            box["value"] = fn(*args)
        except BaseException:
            box["error"] = traceback.format_exc()

    sys.setrecursionlimit(20_000)
    threading.stack_size(512 * 2**20)
    t = threading.Thread(target=go)
    t.start()
    t.join()
    if "error" in box:
        raise RuntimeError(box["error"])
    return box["value"]


def fill(tables, variables):
    """Missing model inputs take the model's default, as the published run did."""
    n = {}
    for t in tables.values():
        for c in t.columns:
            v = variables.get(c)
            if v is None:
                continue
            gone = t[c].isna()
            if gone.any():
                d = v.default_value
                t[c] = t[c].where(~gone, d.name if hasattr(d, "name") else d)
                if v.value_type in (int, bool):
                    t[c] = t[c].astype(v.value_type)
                n[c] = int(gone.sum())
    return n


def simulate(source, year, name, wanted, homes):
    from policyengine_us import Microsimulation

    r, d = reform_of(name)
    if isinstance(source, str):
        data = source
    else:
        from policyengine_us.data.dataset_schema import USSingleYearDataset
        from policyengine_us.data.economic_assumptions import extend_single_year_dataset

        single = USSingleYearDataset(**{k: t.copy(deep=False) for k, t in source[0].items()}, time_period=source[1])
        data = extend_single_year_dataset(single, end_year=year)
    sim = Microsimulation(dataset=data, reform=r) if r is not None else Microsimulation(dataset=data)
    applied(sim, d)
    get = lambda v, **k: np.asarray(sim.calculate(v, period=year, **k)).astype(float)
    out = {"id": get("tax_unit_id"), "w": get("tax_unit_weight"), "agi": get("adjusted_gross_income")}
    for v in wanted:
        out[v] = get(v)
    if name == "none":
        try:
            out["filer"], out["gross"] = get("tax_unit_is_filer"), get("income_tax_before_refundable_credits")
        except Exception:
            traceback.print_exc()
    if homes:
        out |= {"h_id": get("household_id"), "h_w": get("household_weight"), "h_agi": get("adjusted_gross_income", map_to="household"), "h_tax": get("income_tax", map_to="household")}
    del sim, data
    gc.collect()
    return out


def block(job):
    path, year, names, wanted, homes, folder, number = job
    start = time.time()
    if str(path).endswith(".pkl"):
        source = pd.read_pickle(path)
        from policyengine_us.system import system

        filled = fill(source[0], system.variables)
    else:
        source, filled = str(path), {}
    for name in names:
        got = deep(simulate, source, year, name, wanted, homes)
        np.savez(Path(folder) / f"{number}-{Path(path).stem}-{year}-{name}.npz", **got)
    return Path(path).stem, year, round(time.time() - start), round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1), filled


# ---------------------------------------------------------------- totals


def eff(x):
    x = np.abs(x)
    return float(x.sum() ** 2 / (x**2).sum()) if (x**2).sum() > 0 else 0.0


def shares(agi, tax, w):
    """The published share formula: cumulative tax against cumulative weight, by AGI."""
    o = np.argsort(agi)
    cw, ct = np.cumsum(w[o]), np.cumsum((tax * w)[o])
    below = lambda p: float(np.interp(p * cw[-1], cw, ct))
    return {"bottom50": below(0.5) / ct[-1]} | {f"top{q}": 1 - below(1 - q / 100) / ct[-1] for q in (0.1, 1, 5, 10, 25)} | {"total": float(ct[-1]), "units": float(cw[-1])} | {f"cut{q}": float(agi[o][min(np.searchsorted(cw, (1 - q / 100) * cw[-1]), len(o) - 1)]) for q in (1, 5, 10, 50)}


def burden(agi, w, x):
    """The credit page's own burden formula, by household AGI."""
    o = np.argsort(agi)
    f = np.cumsum(w[o]) / w.sum()
    return {f"top{q}": float((x * w)[o][f > 1 - q / 100].sum() / (x * w).sum()) for q in (0.1, 1, 5, 10, 20)}


def gather(folder, stems, year, name):
    parts = [np.load(Path(folder) / f"{s}-{year}-{name}.npz") for s in stems]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}


def totals(folder, stems, year, names, wanted, homes):
    base = gather(folder, stems, year, "none")
    w, agi = base["w"], base["agi"]
    band = np.clip(np.searchsorted(EDGES, agi, side="right") - 1, 0, len(NAMES) - 1)
    out = {"year": year, "units": len(w), "base": {"total": {v: float((base[v] * w).sum()) for v in wanted} | {"agi": float((agi * w).sum()), "returns": float(w.sum())}, "bands": {}}, "changes": {}}
    for i, n in enumerate(NAMES):
        m = band == i
        out["base"]["bands"][n] = {"returns": float(w[m].sum()), "agi": float((agi * w)[m].sum()), "rows": int((m & (w > 0)).sum()), "eff": eff(w[m]) if m.any() else 0.0} | {v: float((base[v] * w)[m].sum()) for v in wanted}
    out["base"]["agi above"] = {f"{int(t / 1e6)}m": float((np.maximum(agi - t, 0) * w).sum()) for t in (1e6, 5e6, 1e7)}
    if "filer" in base:
        f = base["filer"] > 0
        out["base"]["shares gross"] = shares(agi[f], base["gross"][f], w[f])
        out["base"]["shares net"] = shares(agi[f], base["income_tax"][f], w[f]) if "income_tax" in base else None
        out["base"]["filer bands"] = {n: {"returns": float(w[f & (band == i)].sum()), "rows": int((f & (band == i) & (w > 0)).sum())} for i, n in enumerate(NAMES)}
    for name in names:
        if name == "none":
            continue
        new = gather(folder, stems, year, name)
        if not (np.array_equal(new["id"], base["id"]) and np.allclose(new["w"], w)):
            raise ValueError("rows moved")
        got = {}
        for v in wanted:
            x = (new[v] - base[v]) * w
            moved = np.abs(new[v] - base[v]) > 1
            top = np.sort(np.abs(x))[::-1]
            got[v] = {"change": float(x.sum()), "moved returns": float(w[moved].sum()), "moved rows": int((moved & (w > 0)).sum()), "eff": eff(x), "top10 rows share": float(top[:10].sum() / max(top.sum(), 1e-9)), "bands": {n: {"change": float(x[band == i].sum()), "rows": int((moved & (band == i) & (w > 0)).sum()), "eff": eff(x[band == i]) if (band == i).any() else 0.0} for i, n in enumerate(NAMES)}}
        if homes:
            got["burden"] = burden(base["h_agi"], base["h_w"], new["h_tax"] - base["h_tax"])
        out["changes"][name] = got
    return out


# ---------------------------------------------------------------- the other package


def outside(plan, out):
    """Run another public repository's own command on the same public file."""
    work = Path("repo")
    if shell("git", "clone", "-q", plan["repo"], str(work)) or shell("git", "-C", str(work), "checkout", "-q", plan["commit"]):
        raise SystemExit("no repository")
    path = fetch(HF + FILES[plan["file"]][0], FILES[plan["file"]][1], Path("data.h5").resolve())
    for i, words in enumerate(plan["commands"]):
        words = [w.replace("@DATA@", str(path)).replace("@OUT@", str(Path(out).resolve())) for w in words]
        done = subprocess.run([sys.executable, *words], cwd=work)
        say("command", i, done.returncode)
        if done.returncode:
            sys.exit(3)


def main():
    part, out = sys.argv[1], Path(sys.argv[2])
    plan = json.loads((HERE / "plan.json").read_text())[part]
    versions = {}
    for p in ("policyengine", "policyengine-us", "policyengine-core", "spm-calculator", "microdf-python", "numpy", "pandas"):
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            versions[p] = None
    say(part, plan, versions, "cpus", os.cpu_count())
    for words in (("sudo", "systemctl", "stop", "systemd-oomd.service", "systemd-oomd.socket"), ("sudo", "systemctl", "stop", "earlyoom"), ("sudo", "swapoff", "-a"), ("sudo", "rm", "-f", "/swapfile", "/mnt/swapfile"), ("sudo", "fallocate", "-l", plan.get("swap", "28G"), "/swap-run"), ("sudo", "chmod", "600", "/swap-run"), ("sudo", "mkswap", "/swap-run"), ("sudo", "swapon", "/swap-run")):
        shell(*words)
    if plan.get("repo"):
        return outside(plan, out)
    sets = plan["sets"]
    blocks = Path("blocks")
    if plan["file"] == "old":
        blocks.mkdir()
        sha = OLD[1]
        sets[0]["paths"] = [fetch(OLD[0], OLD[1], (blocks / "whole.h5").resolve())]
    else:
        name, sha = FILES[plan["file"]]
        path = fetch(HF + name, sha, Path("data.h5").resolve())
        tables, year = read_tables(path, [s["fips"] for s in sets] if sets[0].get("fips") else None)
        path.unlink()
        for i, s in enumerate(sets):
            s["paths"] = cut(only(tables, s["fips"]) if s.get("fips") else tables, year, s["blocks"], Path(f"{blocks}{i}"))
        del tables
        gc.collect()
    folder = Path("arrays").resolve()
    folder.mkdir()
    rows, bad = [], 0
    with ProcessPoolExecutor(plan.get("at once", 3), mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool:
        work = []
        for i, s in enumerate(sets):
            for y in s["years"]:
                work.append((i, s, y, [pool.submit(block, (str(Path(p).resolve()), y, s["names"], s["wanted"], s.get("homes", False), str(folder), i)) for p in s["paths"]]))
        for i, s, y, futures in work:
            stems, trouble = [f"{i}-{Path(p).stem}" for p in s["paths"]], None
            for f in futures:
                try:
                    stem, _, seconds, peak, filled = f.result()
                    say("done", i, stem, y, seconds, "s", peak, "G", filled if stem.endswith("000") else "")
                except Exception:
                    trouble = traceback.format_exc()
            row = {"set": i, "fips": s.get("fips"), "year": y}
            try:
                if trouble:
                    raise RuntimeError(trouble)
                row |= totals(folder, stems, y, s["names"], s["wanted"], s.get("homes", False))
            except Exception:
                bad += 1
                row["error"] = traceback.format_exc()
                say("failed", i, y, row["error"][-1500:])
            rows.append(row)
            (out / f"rows-{part}.json").write_text(json.dumps({"part": part, "plan": plan, "versions": versions, "sha256": sha, "rows": rows}, indent=1, default=str))
            for g in folder.glob(f"{i}-*-{y}-*.npz"):
                g.unlink()
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    main()

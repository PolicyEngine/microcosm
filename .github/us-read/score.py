"""Read a public US file, restate amounts by record year, and run the package. usage: score.py <part> <output folder>"""

import hashlib
import json
import resource
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = "https://huggingface.co/datasets/policyengine/populace-us/resolve/"
NAT = "releases/microcosm-us-2024-national/"
FILES = {
    "S": (
        BASE + "0ff35303e4e5c10bf1cfb2da8f65c83d7dfa9ab3/" + NAT + "populace-us-2024-spm-20260915/populace_us_2024.h5",
        "6496cc4393d4d3c6574f76eca231de5898c803b9067645591fd5c4d3e65aee84",
        "6.25.2",
    ),
    "N": (
        BASE + "2155df16b8cae2c30b30000355835a3a2d2c2a19/" + NAT
        + "populace-us-2024-3b3de63-5f8ee819d241-20261216T170247Z/microcosm_us_2024.h5",
        "23f749c812fca2c4674a51ec82d9e03c223816d26f72f3617f3856d602647f08",
        "6.28.5",
    ),
}
# part: file, rule, one total kept
PARTS = {
    "p0": ("S", "0", False), "p1": ("S", "a", False), "p2": ("S", "a", True), "p3": ("S", "b", False),
    "p4": ("S", "b", True), "p5": ("S", "c", False), "p6": ("S", "c", True),
    "p7": ("N", "0", False), "p8": ("N", "a", False), "p9": ("N", "a", True), "pa": ("N", "c", False),
    "pb": ("N", "c", True),
}
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
TO = 2024
# BLS CPI-U, all items, U.S. city average, annual average (2025: mean of the published months).
CPI = {2022: 292.655, 2023: 304.702, 2024: 313.689, 2025: 321.943}
T0 = time.time()


def say(*a):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
    print(f"[{time.time() - T0:7.0f}s peak {peak:5.1f}G]", *a, flush=True)


def fetch(key):
    url, want, _ = FILES[key]
    path = Path(f"{key}.h5")
    urllib.request.urlretrieve(url, path)
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(1 << 24):
            h.update(b)
    assert h.hexdigest() == want, "checksum"
    return path


def tables_of(path):
    with pd.HDFStore(path, "r") as s:
        return {k.strip("/"): s[k] for k in s.keys()}


def sample(path, step):
    """Every step-th home, with its people and units."""
    t = tables_of(path)
    keep = np.sort(t["household"]["household_id"].to_numpy())[::step]
    p = t["person"][t["person"]["person_household_id"].isin(set(keep))]
    small = Path("sample.h5")
    small.unlink(missing_ok=True)
    with pd.HDFStore(small, "w") as s:
        for e, f in t.items():
            f = p if e == "person" else f[f[f"{e}_id"].isin(set(p[f"person_{e}_id"]))] if e in GROUPS else f
            s.put(e, f, format="table", data_columns=True, index=False)
    return small


def line():
    """Base threshold for the reference unit that rents, by year, from the installed calculator."""
    import spm_calculator

    root = Path(spm_calculator.__file__).parent
    return renter_line(json.loads(next(root.rglob("threshold_series.json")).read_text()))


def renter_line(doc):
    out = {}
    for segment in doc["series"][doc["default_series"]]["segments"].values():
        for y, row in segment["years"].items():
            out[int(y)] = float(row["renter"]["threshold"])
    return {y: out[y] for y in (2022, 2023, 2024, 2025)}


def growth(rule, column, years):
    """{record year: factor to TO} and a word on where it comes from."""
    prices = {y: CPI[TO] / CPI[y] for y in years}
    if rule == "b":
        return prices, "prices"
    if rule == "c":
        at = line()
        return {y: at[TO] / at[y] for y in years}, "line"
    from policyengine_us.data import economic_assumptions as ea
    from policyengine_us.system import system

    find = getattr(ea, "_resolve_uprating_parameter", ea._resolve_parameter)
    var = system.variables.get(column)
    path = ea.MICRODATA_UPRATING_OVERRIDES.get(column) or getattr(var, "uprating", None)
    node = find(system.parameters, path) if path else None
    if node is None:
        return prices, "no series"
    dated = {v.instant_str[:4] for v in node.values_list}
    out, note = {}, [str(path)]
    for y in years:
        if str(y) in dated and str(TO) in dated and node(f"{y}-01-01") and node(f"{TO}-01-01"):
            out[y] = float(node(f"{TO}-01-01") / node(f"{y}-01-01"))
        else:
            out[y] = prices[y]
            note.append(f"{y} prices")
    return out, "; ".join(note)


def restate(source, target, rule, keep_total, spec):
    """Copy a file and restate the listed columns by the record year of each row."""
    import tables

    shutil.copyfile(source, target)
    if rule == "0":
        return []
    t = tables_of(source)
    p = t["person"]
    weight = p["person_household_id"].map(t["household"].set_index("household_id")["household_weight"]).to_numpy(float)
    year = p["source_year"].to_numpy(int)
    half = p["person_support_channel"].map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).to_numpy()
    years = sorted(int(y) for y in np.unique(year))
    notes, new = [], {}
    for item in spec:
        e, c = item["entity"], item["column"]
        if e == "person":
            at = np.arange(len(p))
        else:
            ids, first = np.unique(p[f"person_{e}_id"].to_numpy(), return_index=True)
            at = first[np.searchsorted(ids, t[e][f"{e}_id"].to_numpy())]
        col = t[e][c]
        assert col.dtype.kind == "f", (c, col.dtype)
        x = col.to_numpy(float)
        g, note = growth(rule, c, years)
        f = np.array([g[y] for y in years])[np.searchsorted(years, year[at])]
        f = np.where(np.isin(half[at], item["halves"]), f, 1.0)
        z = x * f
        w = weight[at]
        before, after = float(np.nansum(w * x)), float(np.nansum(w * z))
        k = before / after if keep_total and after else 1.0
        new[e, c] = (z * k).astype(col.dtype)
        notes.append({"entity": e, "column": c, "halves": item["halves"], "from": note, "factors": g, "total_before": before, "total_after": after, "one_number": k})
    with tables.open_file(str(target), "a") as f:
        for (e, c), v in new.items():
            tab = f.get_node(f"/{e}/table")
            assert c in tab.colnames, c
            assert tab.nrows == len(v)
            tab.modify_column(colname=c, column=v)
            tab.flush()
    # Only the listed columns moved, and they hold what was meant.
    u = tables_of(target)
    for e in t:
        for c in t[e].columns if hasattr(t[e], "columns") else ():
            if (e, c) in new:
                assert np.array_equal(u[e][c].to_numpy(), new[e, c], equal_nan=True), c
            else:
                assert u[e][c].equals(t[e][c]), c
    return notes


def own_rate(sim, year_of):
    """Poverty counted here from the run's own tables, apart from the package's function."""
    d = sim.output_dataset.data
    person = pd.DataFrame(d.person)
    unit = pd.DataFrame(d.spm_unit).set_index("spm_unit_id")
    w = person["person_weight"].to_numpy(float)
    child = person["age"].to_numpy(float) < 18
    rec = person["person_id"].map(year_of).to_numpy()
    assert not pd.isna(rec).any()
    out = {"people_m": w.sum() / 1e6, "children_m": w[child].sum() / 1e6}
    for tag, var in (("spm", "spm_unit_is_in_spm_poverty"), ("deep", "spm_unit_is_in_deep_spm_poverty")):
        v = person["spm_unit_id"].map(unit[var])
        known = v.notna().to_numpy()
        poor = v.fillna(False).to_numpy(bool)
        for who, m in (("all", known), ("child", known & child)):
            out[f"{tag}_{who}"] = float(w[m & poor].sum() / w[m].sum())
            out[f"{tag}_{who}_m"] = float(w[m & poor].sum() / 1e6)
            for y in np.unique(rec):
                k = m & (rec == y)
                out[f"{tag}_{who}_{int(y)}"] = float(w[k & poor].sum() / w[k].sum())
    return out


def package_rate(sim):
    from policyengine.outputs.poverty import calculate_us_poverty_by_age, calculate_us_poverty_rates

    out = {}
    for r in calculate_us_poverty_rates(sim).outputs:
        out[f"{r.poverty_type}_all"], out[f"{r.poverty_type}_all_m"] = r.rate, r.headcount / 1e6
    for r in calculate_us_poverty_by_age(sim).outputs:
        if r.filter_group == "child":
            out[f"{r.poverty_type}_child"], out[f"{r.poverty_type}_child_m"] = r.rate, r.headcount / 1e6
    return {k.replace("spm_deep", "deep"): v for k, v in out.items()}


def totals(sim):
    d = sim.output_dataset.data
    out = {}
    for e in ("tax_unit", "household", "spm_unit", "person"):
        f = pd.DataFrame(getattr(d, e))
        w = f[f"{e}_weight"].to_numpy(float)
        for c in f.columns:
            if c.endswith(("_id", "_weight")) or f[c].dtype.kind not in "fiu":
                continue
            out[f"{e}.{c}"] = float(np.nansum(w * f[c].to_numpy(float)) / 1e9)
    return out


def reforms(year):
    from policyengine_us.system import system

    q = system.parameters.gov.irs.credits
    ctc, eitc, ubi = "gov.irs.credits.ctc.", "gov.irs.credits.eitc.", "gov.contrib.ubi_center.basic_income.amount.person."
    now = f"{year}-01-01"
    three = {}
    for i in range(4):
        three[f"{eitc}max[{i}].amount"] = float(q.eitc.max.brackets[i].amount(now)) * 1.5
        three[f"{eitc}phase_in_rate[{i}].amount"] = float(q.eitc.phase_in_rate.brackets[i].amount(now)) * 1.5
    return {
        "r1": {
            ctc + "amount.arpa[0].amount": 3600.0,
            ctc + "amount.arpa[1].amount": 3000.0,
            ctc + "amount.base[1].threshold": 18.0,
            ctc + "phase_out.arpa.in_effect": True,
            ctc + "refundable.fully_refundable": True,
        },
        "r2": {ubi + "by_age[0].amount": 1000.0, ubi + "by_age[1].amount": 1000.0},
        "r3": three,
    }


def run(dataset, year_of, policy=None):
    import policyengine as pe
    from policyengine.core import Simulation

    extra = {"tax_unit": ["basic_income", "adjusted_gross_income"], "spm_unit": ["spm_unit_spm_threshold"]}
    sim = Simulation(dataset=dataset, tax_benefit_model_version=pe.us.model, policy=policy, extra_variables=extra)
    sim.run()
    mine, theirs = own_rate(sim, year_of), package_rate(sim)
    gap = max(abs(mine[k] / theirs[k] - 1) for k in theirs)
    assert gap < 1e-9, gap
    return {"rates": mine, "package": theirs, "gap": gap, "totals": totals(sim)}


def arm(key, path, rule, keep_total, years, with_reforms, managed):
    from policyengine.tax_benefit_models.us.datasets import create_datasets

    p = tables_of(path)["person"]
    year_of = dict(zip(p["person_id"].to_numpy(), p["source_year"].to_numpy(int)))
    spec = json.loads((HERE / "columns.json").read_text())[key]
    name = f"{key.lower()}_{rule}{'k' if keep_total else ''}"
    folder = Path(name)
    folder.mkdir(exist_ok=True)
    target = folder / f"{name}.h5"
    out = {"file": key, "rule": rule, "keep_total": keep_total, "columns": restate(path, target, rule, keep_total, spec), "runs": {}}
    say("restated", name, len(out["columns"]))
    ds = create_datasets([str(target.resolve())], years=years, data_folder=str(folder / "years"), allow_unmanaged=True)
    say("year files", list(ds))
    for d in ds.values():
        out["runs"][f"{d.year}"] = run(d, year_of)
        say("ran", d.year)
        if with_reforms and d.year == 2026:
            for r, policy in reforms(d.year).items():
                out["runs"][f"{d.year}-{r}"] = run(d, year_of, policy) | {"policy": policy}
                say("ran", d.year, r)
    del ds
    if managed:
        # The package's own way: its default file, its loader, its poverty function.
        ds = create_datasets(years=[2026], data_folder=str(folder / "own"))
        for d in ds.values():
            out["runs"][f"{d.year}-managed"] = run(d, year_of)
            say("ran managed", d.name)
    return out


def main():
    part, dest = sys.argv[1], Path(sys.argv[2])
    from importlib.metadata import version

    print({k: version(k) for k in ("policyengine", "policyengine-us", "policyengine-core", "spm-calculator", "pandas", "numpy")})
    if part == "pt":
        path = sample(fetch("S"), 100)
        say("sample")
        for rule, keep in (("0", False), ("a", False), ("a", True), ("b", False), ("c", True)):
            res = arm("S", path, rule, keep, [2024, 2026] if rule == "0" else [2026], rule == "0", False)
            (dest / f"trial-{rule}{int(keep)}.json").write_text(json.dumps(res, default=str))
        return
    key, rule, keep = PARTS[part]
    assert version("policyengine") == FILES[key][2]
    path = fetch(key)
    say("fetched", key)
    res = arm(key, path, rule, keep, [2026, 2024], key == "S" and rule in ("0", "a", "c"), rule == "0")
    res["versions"] = {k: version(k) for k in ("policyengine", "policyengine-us", "policyengine-core", "spm-calculator")}
    res["sha256"] = FILES[key][1]
    (dest / f"{part}.json").write_text(json.dumps(res, default=str))


if __name__ == "__main__":
    main()

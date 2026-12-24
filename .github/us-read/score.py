"""Describe the columns of one public file. usage: score.py <part> <output folder>"""

import json
import resource
import sys
import time
import traceback
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd

PART, OUT = sys.argv[1], Path(sys.argv[2])
T0 = time.time()
GROUPS = ("household", "tax_unit", "spm_unit", "family", "marital_unit")


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.0f}s {peak:5.1f}G]", *words, flush=True)


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=1, default=str))


def attempt(name, function):
    try:
        value = function()
        write(f"{name}.json", value)
        say(name, "ok")
        return value
    except Exception:
        say(name, "failed")
        traceback.print_exc()


import policyengine as pe
from policyengine.provenance.dataset_materialization import materialize_dataset

versions = {
    p: metadata.version(p)
    for p in ("policyengine", "policyengine-us", "policyengine-core", "spm-calculator", "microdf-python", "pandas", "numpy")
}
source = materialize_dataset("us", None, data_dir=Path("data"))
bundle = source.bundle_dataset
write("source.json", {"versions": versions, "name": source.name, "uri": source.source_uri, "sha256": getattr(bundle, "sha256", None)})
say(versions, source.name)

with pd.HDFStore(source.path, mode="r") as store:
    keys = [k.strip("/") for k in store.keys()]
    raw = {k: store[k] for k in keys if k in GROUPS + ("person",)}
write("tables.json", {k: {"rows": len(v), "columns": {c: str(t) for c, t in v.dtypes.items()}} for k, v in raw.items()} | {"keys": keys})
say({k: v.shape for k, v in raw.items()})

person = raw["person"]
links = {g: next(c for c in (f"person_{g}_id", f"{g}_id") if c in person) for g in GROUPS}
house = raw["household"].set_index("household_id")["household_weight"]
person_weight = person[links["household"]].map(house).to_numpy(float)
channel = person["person_support_channel"].astype(str) if "person_support_channel" in person else pd.Series("all", index=person.index)
year = pd.to_numeric(person["source_year"]).astype(int)

lines = {"person": (year.to_numpy(), channel.to_numpy(), person_weight)}
notes = {}
for g in GROUPS:
    first = pd.DataFrame({"g": person[links[g]], "y": year, "c": channel, "w": person_weight})
    spread = first.groupby("g")[["y", "c"]].nunique().max().to_dict()
    notes[g] = spread
    first = first.drop_duplicates("g").set_index("g").reindex(raw[g][f"{g}_id"])
    lines[g] = (first["y"].to_numpy(), first["c"].to_numpy(), first["w"].to_numpy())
notes["rows"] = pd.crosstab(year, channel).to_dict()
notes["weight"] = pd.Series(person_weight).groupby([year.to_numpy(), channel.to_numpy()]).sum().unstack().to_dict()
notes["identity"] = {c: [str(v) for v in person[c].drop_duplicates().head(4)] + [int(person[c].nunique())] for c in person if any(w in c for w in ("support", "source", "clone", "PERIDNUM", "lineage"))}
write("notes.json", notes)

from policyengine_us.data.economic_assumptions import MICRODATA_UPRATING_OVERRIDES, _resolve_parameter
from policyengine_us.system import system


def describe_series():
    out = {}
    for table, frame in raw.items():
        for c in frame:
            v = system.variables.get(c)
            if v is None:
                continue
            path = MICRODATA_UPRATING_OVERRIDES.get(c) or getattr(v, "uprating", None)
            p = _resolve_parameter(system.parameters, path) if path else None
            chain = []
            q, seen = p, path
            while q is not None and len(chain) < 5:
                up = (q.metadata or {}).get("uprating")
                chain.append({"path": seen, "file": str(getattr(q, "file_path", "")).split("parameters/")[-1], "uprating": up, "stored": sorted(str(x.instant_str) for x in q.values_list)[:3]})
                up = up if isinstance(up, str) else (up or {}).get("parameter") if up else None
                q, seen = (_resolve_parameter(system.parameters, up), up) if up else (None, None)
            out[c] = {
                "table": table,
                "entity": v.entity.key,
                "unit": str(v.unit),
                "type": v.value_type.__name__,
                "period": v.definition_period,
                "formula": not v.is_input_variable(),
                "override": c in MICRODATA_UPRATING_OVERRIDES,
                "path": path,
                "values": {y: p(f"{y}-01-01") for y in range(2021, 2028)} if p is not None else None,
                "chain": chain,
            }
    return out


series = attempt("series", describe_series)

AMOUNTS = [c for c, v in series.items() if v["type"] == "float" and "USD" in v["unit"]]
halves = channel.value_counts().index.tolist()
FIRST = next(h for h in halves if "asec" in h.lower())
OTHERS = [h for h in halves if h != FIRST]
dependent = next((person[c].fillna(False).to_numpy(bool) for c in ("is_tax_unit_dependent", "tax_unit_role_input") if c in person and person[c].dtype.kind in "bO" and c == "is_tax_unit_dependent"), None)


def at_unit(table, name):
    """A person-level column seen from a group table, by its first member."""
    seen = pd.DataFrame({"g": person[links[table]], "v": pd.to_numeric(person[name], errors="coerce")}).drop_duplicates("g").set_index("g")["v"]
    return seen.reindex(raw[table][f"{table}_id"]).fillna(0).to_numpy(float)


def ratios():
    """For each amount find the closest raw column on the first half, then test both halves against it, by year."""
    names = [c for c in person if c not in system.variables and c.upper() == c and person[c].dtype.kind in "iuf"]
    names = [c for c in names if float(np.abs(pd.to_numeric(person[c], errors="coerce")).max()) > 200 and c not in ("PH_SEQ", "PENATVTY", "PEIOOCC", "SPM_ID", "TAX_ID", "CENSUS_TAX_ID", "SPM_WEIGHT", "A_FNLWGT")]
    out = {"raw": names}
    for table in ("person", "spm_unit", "tax_unit"):
        y, c, w = lines[table]
        values = {r: (person[r].fillna(0).to_numpy(float) if table == "person" else at_unit(table, r)) for r in names}
        for name in AMOUNTS:
            if series[name]["table"] != table:
                continue
            x = raw[table][name].fillna(0).to_numpy(float)
            held = (c == FIRST) & (x != 0)
            n = int(held.sum())
            if n < 30:
                continue
            best = None
            for r, v in values.items():
                both = held & (v != 0)
                if both.sum() < 0.1 * n:
                    continue
                q = x[both] / v[both]
                k = float(np.median(q))
                if not k:
                    continue
                exact = float((np.abs(q / k - 1) < 0.001).sum() / n)
                if best is None or exact > best[2]:
                    best = [r, k, exact]
            if best is None:
                continue
            r, k, _ = best
            parent = k * values[r]
            row = {"raw": r, "k": k}
            for half in halves:
                for s in ["all", *np.unique(y)]:
                    m = (c == half) & (x != 0) & ((y == s) if s != "all" else True)
                    n = int(m.sum())
                    if not n:
                        continue
                    p = parent[m]
                    d = np.abs(x[m] - p)
                    some = p != 0
                    row[f"{half} {s}"] = {
                        "n": n,
                        "parent has": round(float(some.mean()), 4),
                        "exact": round(float((some & (d <= 0.001 * np.abs(p))).mean()), 4),
                        "near": round(float((some & (d <= 0.1 * np.abs(p))).mean()), 4),
                        "middle": float(np.median(x[m][some] / p[some])) if some.any() else None,
                    }
                    if table == "person" and dependent is not None and s == "all":
                        g = dependent[m]
                        row[f"{half} dependents"] = [int(g.sum()), round(float((some & (d <= 0.001 * np.abs(p)))[g].mean()), 4) if g.any() else None]
                m = (c == half) & (parent != 0)
                row[f"{half} raw kept"] = [int(m.sum()), round(float((x[m] != 0).mean()), 4) if m.any() else None]
            out[name] = row
    return out


attempt("ratios", ratios)


def twins():
    """Compare the two copies of one record where the file keeps both."""
    key = person["PERIDNUM"].astype(str) + "/" + year.astype(str)
    out = {}
    parents = pd.Series(np.arange(len(person)), index=key)[(channel == FIRST).to_numpy()]
    out["repeat"] = int(parents.index.duplicated().sum())
    parents = parents[~parents.index.duplicated()]
    for half in OTHERS:
        rows = np.flatnonzero((channel == half).to_numpy())
        found = parents.reindex(key.iloc[rows]).to_numpy()
        ok = ~np.isnan(found)
        child, parent = rows[ok], found[ok].astype(int)
        out[half] = {"rows": len(rows), "both": int(ok.sum())}
        for table in ("person", "spm_unit", "tax_unit", "household"):
            frame = raw[table]
            if table == "person":
                a, b = child, parent
            else:
                position = pd.Series(np.arange(len(frame)), index=frame[f"{table}_id"])
                a = position.reindex(person[links[table]].to_numpy()[child]).to_numpy()
                b = position.reindex(person[links[table]].to_numpy()[parent]).to_numpy()
                keep = ~pd.Series(a).duplicated().to_numpy()
                a, b = a[keep], b[keep]
            for name in AMOUNTS:
                if series[name]["table"] != table:
                    continue
                x = frame[name].fillna(0).to_numpy(float)
                u, v = x[a], x[b]
                on = u != 0
                n = int(on.sum())
                if n:
                    out[half][name] = {"n": n, "same": round(float((np.abs(u - v)[on] <= 0.001 * np.abs(v[on])).mean()), 4), "near": round(float(((np.abs(u - v)[on] <= 0.1 * np.abs(v[on])) & (v[on] != 0)).mean()), 4), "first has": int((v != 0).sum())}
    return out


attempt("twins", twins)


def year_files():
    """Cut the package's own year files and compare them with the stored columns."""
    from policyengine.tax_benefit_models.us.datasets import ensure_datasets

    cut = {d.year: d for d in ensure_datasets(years=[2024, 2026], data_folder="data").values()}
    say("cut")
    out = {}
    for table in raw:
        a = pd.DataFrame(getattr(cut[2024].data, table))
        b = pd.DataFrame(getattr(cut[2026].data, table))
        ident = f"{table}_id"
        out[f"{table} order"] = [bool((a[ident].to_numpy() == raw[table][ident].to_numpy()).all()), bool((a[ident].to_numpy() == b[ident].to_numpy()).all()), len(a)]
        out[f"{table} not in cut"] = [c for c in raw[table] if c not in a and c in system.variables]
        out[f"{table} only in cut"] = [c for c in a if c not in raw[table]]
        for name in a:
            if a[name].dtype.kind not in "iuf" or name == ident:
                continue
            u, v = a[name].to_numpy(float), b[name].to_numpy(float)
            on = u != 0
            q = v[on] / u[on]
            row = {"dtype": str(a[name].dtype), "ratio": [float(f(q)) for f in (np.min, np.median, np.max)] if on.any() else None, "new nonzero": int(((u == 0) & (v != 0)).sum())}
            if name in raw[table] and raw[table][name].dtype.kind in "iuf":
                s = pd.Series(raw[table][name].to_numpy(float), index=raw[table][ident]).reindex(a[ident]).fillna(0).to_numpy(float)
                row["stored"] = float(np.isclose(u, s, rtol=1e-5, atol=1e-6).mean())
            out[f"{table}.{name}"] = row
    return out


attempt("year_files", year_files)
say("done")

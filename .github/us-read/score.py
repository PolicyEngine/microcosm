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


def consumer_prices():
    p = system.parameters.gov.bls.cpi.cpi_u
    return {"monthly": {f"{y}-{m:02d}": p(f"{y}-{m:02d}-01") for y in range(2021, 2027) for m in range(1, 13)}, "stored": [str(x.instant_str) for x in p.values_list if str(x.instant_str) >= "2025"]}


attempt("prices", consumer_prices)


def lines_of_need():
    from policyengine.tax_benefit_models.us.spm import resolve_spm_selection
    from policyengine_us.spm import create_spm_provider

    config = resolve_spm_selection()
    national = create_spm_provider({**config, "geography_kind": "national"})
    out = {"config": config, "forecast": [a for a in dir(national.forecast) if not a.startswith("_")]}
    for tenure in ("renter", "owner_with_mortgage", "owner_without_mortgage"):
        for y in range(2018, 2028):
            try:
                out[f"{tenure} {y}"] = [float(x) for x in national._amounts(y, 2, 2, tenure, None)]
            except Exception as error:
                out[f"{tenure} {y}"] = repr(error)[:300]
    return out


attempt("need", lines_of_need)


def by_year():
    out = {}
    for table, frame in raw.items():
        y, c, w = lines[table]
        for name in frame:
            x = pd.to_numeric(frame[name], errors="coerce") if frame[name].dtype.kind in "iufb" else None
            if x is None:
                out[f"{table}.{name}"] = {"kind": str(frame[name].dtype), "sample": [str(v) for v in frame[name].drop_duplicates().head(3)]}
                continue
            x = x.fillna(0).to_numpy(float)
            row = {"kind": str(frame[name].dtype), "min": x.min(), "max": x.max()}
            for half in np.unique(c.astype(str)):
                for s in np.unique(y):
                    m = (c == half) & (y == s)
                    k = m & (x != 0)
                    ws, wk = w[m].sum(), w[k].sum()
                    row[f"{half} {s}"] = [int(k.sum()), round(wk / ws, 5) if ws else None, float((x[k] * w[k]).sum() / wk) if wk else None, float(np.median(x[k])) if k.any() else None]
            out[f"{table}.{name}"] = row
    return out


attempt("by_year", by_year)


def raw_names(frame):
    return [c for c in frame if c not in system.variables and c.upper() == c and frame[c].dtype.kind in "iuf"]


def match_raw():
    out = {}
    for table in ("person", "spm_unit", "tax_unit", "household"):
        frame = raw[table]
        _, c, _ = lines[table]
        census = raw_names(frame)
        out[f"{table} raw"] = census
        if table != "person":
            continue
        values = {r: frame[r].fillna(0).to_numpy(float) for r in census}
        values = {r: v for r, v in values.items() if np.abs(v).max() > 200}
        out["raw compared"] = list(values)
        for name, info in series.items():
            if info["table"] != table or info["type"] != "float":
                continue
            x = pd.to_numeric(frame[name], errors="coerce").fillna(0).to_numpy(float)
            for half in np.unique(c.astype(str)):
                held = (c == half) & (x != 0)
                n = int(held.sum())
                if n < 30:
                    continue
                best = []
                for r, v in values.items():
                    both = held & (v != 0)
                    b = int(both.sum())
                    if b < 0.2 * n:
                        continue
                    q = x[both] / v[both]
                    middle = float(np.median(q))
                    if not middle:
                        continue
                    best.append([r, round(b / n, 4), round(middle, 5), round(float((np.abs(q / middle - 1) < 0.001).sum()) / n, 4), round(float((np.abs(q / middle - 1) < 0.1).sum()) / n, 4)])
                best.sort(key=lambda t: -t[4])
                out[f"{name} | {half}"] = [n, best[:3]]
    return out


attempt("match_raw", match_raw)


def follow_parent():
    """Compare a second copy of a record with the first where the file keeps both."""
    key = "person_support_source_id"
    if key not in person:
        return {"note": "no key"}
    halves = channel.value_counts().index.tolist()
    out = {"halves": halves, "clone": pd.crosstab(channel, person.get("person_support_clone_index", 0)).to_dict()}
    idents = [c for c in ("source_year", "source_household_id", "source_person_id") if c in person]
    index = pd.MultiIndex.from_frame(person[idents].astype(str)) if len(idents) == 3 else pd.Index(person[key])
    out["key"] = idents if len(idents) == 3 else key
    first = next((h for h in halves if "asec" in h.lower()), halves[0])
    at = np.flatnonzero((channel == first).to_numpy())
    parents = pd.Series(at, index=index[at])
    parents = parents[~parents.index.duplicated()]
    for half in halves:
        if half == first:
            continue
        rows = np.flatnonzero((channel == half).to_numpy())
        found = parents.reindex(index[rows]).to_numpy()
        ok = ~np.isnan(found)
        out[half] = {"rows": len(rows), "with first": int(ok.sum())}
        child, parent = rows[ok], found[ok].astype(int)
        for table, frame in raw.items():
            if table == "person":
                a, b = child, parent
            else:
                position = pd.Series(np.arange(len(frame)), index=frame[f"{table}_id"])
                a = position.reindex(person[links[table]].to_numpy()[child]).to_numpy()
                b = position.reindex(person[links[table]].to_numpy()[parent]).to_numpy()
                keep = ~pd.Series(a).duplicated().to_numpy()
                a, b = a[keep], b[keep]
            for name in frame:
                if frame[name].dtype.kind not in "iuf" or (name in system.variables and system.variables[name].value_type is not float):
                    continue
                x = frame[name].fillna(0).to_numpy(float)
                u, v = x[a], x[b]
                on = (u != 0) | (v != 0)
                n = int(on.sum())
                if not n:
                    continue
                near = np.abs(u - v) <= 0.1 * np.maximum(np.abs(v), 1e-9)
                out[half][f"{table}.{name}"] = [n, int((u != 0).sum()), int((v != 0).sum()), round(float((near & on).sum() / n), 4), round(float((near & (u != 0)).sum() / max((u != 0).sum(), 1)), 4), round(float((u == v)[on].mean()), 4)]
    return out


attempt("follow", follow_parent)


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
            if a[name].dtype.kind not in "iuf":
                continue
            u, v = a[name].to_numpy(float), b[name].to_numpy(float)
            on = u != 0
            row = {"ratio": [float(f((v[on] / u[on]))) for f in (np.min, np.median, np.max)] if on.any() else None, "new nonzero": int(((u == 0) & (v != 0)).sum())}
            if name in raw[table] and raw[table][name].dtype.kind in "iuf":
                s = raw[table].set_index(ident)[name].reindex(a[ident]).fillna(0).to_numpy(float)
                row["stored"] = float(np.isclose(u, s, rtol=1e-5, atol=1e-6).mean())
            out[f"{table}.{name}"] = row
    return out


attempt("year_files", year_files)
say("done")

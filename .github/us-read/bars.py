"""Under-18 counts and Kish effective households by state in one public state file. usage: bars.py <h5> <census csv> <name> <out.json>"""
import csv, json, sys, time
import h5py, numpy as np
h5, census, name, out = sys.argv[1:]; t0 = time.time(); f = h5py.File(h5, "r")


def columns(table, names):
    g = f[table]; parts = {}
    if "table" in g:   # pandas table layout
        t = g["table"]; got = {c: [] for c in names}
        for a in range(0, t.shape[0], 10_000):
            x = t[a:a + 10_000]
            for c in names: got[c].append(x[c].copy())
        return {c: np.concatenate(v) for c, v in got.items()}
    k = 0   # pandas fixed layout: blocks of columns, rows first
    while f"block{k}_items" in g:
        items = [x.decode() if isinstance(x, bytes) else str(x) for x in g[f"block{k}_items"][:]]; v = g[f"block{k}_values"]
        mine = {c: items.index(c) for c in names if c in items}
        if mine:
            assert v.attrs["transposed"] and v.ndim == 2 and v.shape[1] == len(items), (table, k, v.shape, len(items))
            got = {c: [] for c in mine}
            for a in range(0, v.shape[0], 20_000):
                x = v[a:a + 20_000]
                for c, j in mine.items(): got[c].append(x[:, j].copy())
            parts |= {c: np.concatenate(z) for c, z in got.items()}
        k += 1
    assert set(parts) == set(names), (table, sorted(set(names) - set(parts))); return parts


hh = columns("household", ["household_id", "household_weight", "state_fips"]); pp = columns("person", ["person_household_id", "age"])
order = np.argsort(hh["household_id"], kind="stable"); ids = hh["household_id"][order]; assert (np.diff(ids) > 0).all()
at = order[np.searchsorted(ids, pp["person_household_id"])]; assert (hh["household_id"][at] == pp["person_household_id"]).all()
fips = hh["state_fips"]; fips = np.array([int(x) for x in fips]) if fips.dtype.kind in "SO" else fips.astype(int); w = hh["household_weight"].astype(float); young = pp["age"].astype(float) < 18
want = {int(r["state_fips"]): r for r in csv.DictReader(open(census)) if r["year"] == "2024"}; assert len(want) == 51 and set(np.unique(fips)) == set(want), sorted(set(np.unique(fips)) ^ set(want))
rows = []
for s, r in sorted(want.items()):
    m = fips == s; x = w[m]; x = x[x > 0]; p = fips[at] == s; under = float((w[at] * young)[p].sum()); total = float(w[at][p].sum())
    rows.append({"state": r["state"], "households": int(m.sum()), "kish": float(x.sum() ** 2 / (x ** 2).sum()), "under_18": under, "under_18_off_pct": 100 * (under / float(r["under_18"]) - 1), "people_off_pct": 100 * (total / float(r["total"]) - 1)})
k = np.median([r["kish"] for r in rows]); far = sorted((r for r in rows if abs(r["under_18_off_pct"]) > 2), key=lambda r: -abs(r["under_18_off_pct"]))
res = {"file": name, "median_kish": float(k), "states_over_2pct": [(r["state"], round(r["under_18_off_pct"], 2)) for r in far], "worst_under_18_pct": max(abs(r["under_18_off_pct"]) for r in rows), "states": rows}
json.dump(res, open(out, "w"), indent=1); print(json.dumps({**res, "states": len(rows), "lowest_kish": sorted((round(r["kish"], 1), r["state"]) for r in rows)[:6]})); print(f"{time.time() - t0:.0f} s")

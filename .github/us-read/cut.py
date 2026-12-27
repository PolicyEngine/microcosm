"""Cut one public state and district file into blocks of whole households. usage: cut.py <file.h5> <out folder> <blocks>. Prints names, row counts and pass or fail only."""
import os, sys
import numpy as np, pandas as pd
UNITS, CHUNK = ("tax_unit", "spm_unit", "family", "marital_unit"), 250_000
path, out, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
with pd.HDFStore(path, "r") as s:
    print("tables", s.keys()); house = s["household"].reset_index(drop=True); hid = house.household_id.values; n = len(hid)
    pos = pd.Series(np.arange(n), index=hid); assert pos.index.is_unique; print("households", n, "columns", len(house.columns)); print(sorted(house.columns))
    block = np.arange(n) * k // n; dirs = [f"{out}/block-{b:02d}" for b in range(k)]; [os.makedirs(d, exist_ok=True) for d in dirs]
    for b, d in enumerate(dirs): house[block == b].to_parquet(f"{d}/household-000.parquet", compression="zstd")
    links, seen, i = [], 0, 0
    while True:
        c = s.select("person", start=seen, stop=seen + CHUNK)
        if not len(c): break
        c = c.reset_index(drop=True); ph = pos.loc[c.person_household_id.values].values; pb = block[ph]; links.append(pd.DataFrame({"h": ph, **{u: c[f"person_{u}_id"].values for u in UNITS}}))
        if i == 0: print("person columns", len(c.columns)); print(sorted(c.columns))
        for b in np.unique(pb): c[pb == b].to_parquet(f"{dirs[b]}/person-{i:03d}.parquet", compression="zstd")
        seen += len(c); i += 1
    people = pd.concat(links, ignore_index=True); print("people", len(people)); assert len(np.unique(people.h.values)) == n, "a household without people"
    for u in UNITS:
        t = s[u].reset_index(drop=True); link = people[["h", u]].drop_duplicates(); assert link[u].is_unique, f"a {u} spans two households"
        assert t[f"{u}_id"].is_unique and np.array_equal(np.sort(t[f"{u}_id"].values), np.sort(link[u].values)), f"{u} rows and people don't match"
        ub = block[pd.Series(link.h.values, index=link[u].values).loc[t[f"{u}_id"].values].values]; print(u, len(t), sorted(t.columns))
        for b in np.unique(ub): t[ub == b].to_parquet(f"{dirs[b]}/{u}-000.parquet", compression="zstd")
print("cut pass")

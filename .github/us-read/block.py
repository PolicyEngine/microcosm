"""Keep the first households of the public local-area file, in blocks of 2,000. usage: block.py <file.h5> <out> <blocks>. Prints counts only."""
import os, sys
import numpy as np, pandas as pd
path, out, blocks = sys.argv[1], sys.argv[2], int(sys.argv[3]); SIZE = 2000
with pd.HDFStore(path, "r") as s:
    house = s.select("household", start=0, stop=blocks * SIZE).reset_index(drop=True); at = pd.Series(np.arange(len(house)) // SIZE, index=house.household_id.values)
    parts, a = [], 0
    while True:
        c = s.select("person", start=a, stop=a + 250_000)
        if not len(c): break
        parts.append(c[c.person_household_id.isin(at.index)]); a += len(c)
    person = pd.concat(parts, ignore_index=True); pb = at.loc[person.person_household_id.values].values; groups = {}
    for u in ("tax_unit", "spm_unit", "family", "marital_unit"):
        ids = pd.Series(pb, index=person[f"person_{u}_id"].values); ids = ids[~ids.index.duplicated()]; parts, a = [], 0
        while True:
            c = s.select(u, start=a, stop=a + 500_000)
            if not len(c): break
            parts.append(c[c[f"{u}_id"].isin(ids.index)]); a += len(c)
        t = pd.concat(parts, ignore_index=True); groups[u] = (t, ids.loc[t[f"{u}_id"].values].values)
for b in range(blocks):
    d = f"{out}/{b}"; os.makedirs(d, exist_ok=True); house[at.values == b].to_parquet(f"{d}/household.parquet"); person[pb == b].to_parquet(f"{d}/person.parquet")
    for u, (t, w) in groups.items(): t[w == b].to_parquet(f"{d}/{u}.parquet")
    print("block", b, "households", int((at.values == b).sum()), "people", int((pb == b).sum()))

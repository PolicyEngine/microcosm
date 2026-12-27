"""Give the household file of 2018 or 2019 the three columns that later files have. usage: prep1819.py <folder with psam_hus*.csv and psam_pus*.csv>"""
import glob
import sys

import pandas as pd
from tabulate import COLS

files = sorted(glob.glob(sys.argv[1] + "/psam_pus*.csv"))
name, code = next((n, c) for n, c in (("RELSHIPP", 20), ("RELP", 0)) if n in pd.read_csv(files[0], nrows=0).columns)
age = pd.concat([p.loc[p[name] == code, ["SERIALNO", "AGEP"]] for f in files for p in pd.read_csv(f, usecols=["SERIALNO", name, "AGEP"], chunksize=500_000)])
age = age.drop_duplicates("SERIALNO").set_index("SERIALNO")["AGEP"]
for f in sorted(glob.glob(sys.argv[1] + "/psam_hus*.csv")):
    h = pd.read_csv(f, usecols=lambda c: c in COLS or c in ("SERIALNO", "TYPE", "ST"), low_memory=False)
    h = h.rename(columns={"TYPE": "TYPEHUGQ", "ST": "STATE"})
    h["HHLDRAGEP"] = h["SERIALNO"].map(age)
    lived_in = (h["TYPEHUGQ"] == 1) & (h["NP"] > 0)
    print(f, len(h), "lived in", int(lived_in.sum()), "no age", int(h.loc[lived_in, "HHLDRAGEP"].isna().sum()))
    assert not h.loc[lived_in, "HHLDRAGEP"].isna().any()
    h.to_csv(f, index=False)

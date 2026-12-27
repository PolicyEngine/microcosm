"""Give the 2019 household file the three columns that later files have. usage: prep2019.py <folder with psam_hus*.csv and psam_pus*.csv>"""
import glob
import sys

import pandas as pd
from tabulate import COLS

age = pd.concat([p.loc[p["RELSHIPP"] == 20, ["SERIALNO", "AGEP"]] for f in sorted(glob.glob(sys.argv[1] + "/psam_pus*.csv")) for p in pd.read_csv(f, usecols=["SERIALNO", "RELSHIPP", "AGEP"], chunksize=500_000)])
age = age.drop_duplicates("SERIALNO").set_index("SERIALNO")["AGEP"]
for f in sorted(glob.glob(sys.argv[1] + "/psam_hus*.csv")):
    h = pd.read_csv(f, usecols=lambda c: c in COLS or c in ("SERIALNO", "TYPE", "ST"), low_memory=False)
    h = h.rename(columns={"TYPE": "TYPEHUGQ", "ST": "STATE"})
    h["HHLDRAGEP"] = h["SERIALNO"].map(age)
    lived_in = (h["TYPEHUGQ"] == 1) & (h["NP"] > 0)
    print(f, len(h), "lived in", int(lived_in.sum()), "no age", int(h.loc[lived_in, "HHLDRAGEP"].isna().sum()))
    assert not h.loc[lived_in, "HHLDRAGEP"].isna().any()
    h.to_csv(f, index=False)

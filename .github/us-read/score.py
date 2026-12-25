"""Count people by single age in public Census survey files and in one public US file. usage: score.py <part> <output folder>"""

import hashlib
import io
import json
import sys
import traceback
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RULES = json.loads((HERE / "rules.json").read_text())
AGENT = {"User-Agent": "microcosm-research/1.0"}


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=600) as r:
        return r.read()


def survey(out):
    result = {}
    for y in (23, 24, 25):
        try:
            z = zipfile.ZipFile(io.BytesIO(get(f"https://www2.census.gov/programs-surveys/cps/datasets/20{y}/march/asecpub{y}csv.zip")))
            print(y, z.namelist())
            names = {n.lower().rsplit("/", 1)[-1]: n for n in z.namelist()}
            with z.open(names[f"pppub{y}.csv"]) as f:
                head = pd.read_csv(f, nrows=2).columns
            want = [c for c in ("PH_SEQ", "A_AGE", "MARSUPWT", "SPM_WEIGHT", "SPM_ID", "TAX_ID", "PRCITSHP", "DEP_STAT", "A_LINENO", "PEPAR1", "PEPAR2", "A_FAMTYP", "A_FAMREL", "CTC_CRD", "ACTC_CRD", "AGI", "FILESTAT") if c in head]
            with z.open(names[f"pppub{y}.csv"]) as f:
                p = pd.read_csv(f, usecols=want)
            with z.open(names[f"hhpub{y}.csv"]) as f:
                h = pd.read_csv(f, usecols=["H_SEQ", "HSUP_WGT"]).set_index("H_SEQ")["HSUP_WGT"]
        except Exception as e:
            print(y, "failed", repr(e))
            continue
        p["home"] = h.reindex(p["PH_SEQ"]).to_numpy()
        scale = 100.0 if p["MARSUPWT"].sum() > 1e9 else 1.0
        p["yr"] = np.minimum(p["A_AGE"], 85)
        rows = p.groupby("yr").agg(rows=("A_AGE", "size"), person=("MARSUPWT", "sum"), unit=("SPM_WEIGHT", "sum"), home=("home", "sum"))
        result[y] = {"scale": scale, "columns": list(rows.columns), "rows": [[int(a), *map(float, r)] for a, r in zip(rows.index, rows.to_numpy())]}
        # Children by number of children under 17 in the Census tax unit, person weights and unit weights.
        if "TAX_ID" in p:
            kids = (p["A_AGE"] < 17).groupby(p["TAX_ID"]).transform("sum")
            few = p[p["A_AGE"] < 17]
            result[y]["by size"] = {w: {int(k): float(v) for k, v in few.groupby(np.minimum(kids[few.index], 5))[w].sum().items()} for w in ("MARSUPWT", "SPM_WEIGHT")}
            first = p[p["A_AGE"] < 17].drop_duplicates("TAX_ID")
            result[y]["units with"] = {w: float(first[w].sum()) for w in ("MARSUPWT", "SPM_WEIGHT")}
        for c in ("CTC_CRD", "ACTC_CRD"):
            if c in p:
                result[y][c] = {w: float((p[c] * p[w]).sum()) for w in ("MARSUPWT", "SPM_WEIGHT")}
        if "PRCITSHP" in p:
            few = p[p["A_AGE"] < 17]
            result[y]["citizen"] = {int(k): float(v) for k, v in few.groupby("PRCITSHP")["MARSUPWT"].sum().items()}
    (out / "out-p0.json").write_text(json.dumps(result))


def file(out):
    blobs = {}
    for name in ("microcosm_us_2024.h5", "microcosm_us_2024_calibration.npz"):
        blobs[name] = get(RULES["file"] + name)
        if hashlib.sha256(blobs[name]).hexdigest() != RULES["sha256"][name]:
            raise ValueError(name)
        Path(name).write_bytes(blobs[name])
    person, home = pd.read_hdf("microcosm_us_2024.h5", "person"), pd.read_hdf("microcosm_us_2024.h5", "household")
    with np.load("microcosm_us_2024_calibration.npz", allow_pickle=True) as z:
        w = {"public": pd.Series(z["household_weight"].astype(float), index=home["household_id"]), "start": pd.Series(z["initial_household_weight"].astype(float), index=home["household_id"])}
    (out / "columns.json").write_text(json.dumps({"person": {c: str(t) for c, t in person.dtypes.items()}, "household": {c: str(t) for c, t in home.dtypes.items()}}))
    p = pd.DataFrame({"yr": np.minimum(person["age"], 85).astype(int), "second": person["person_support_channel"].astype(str) != "asec", "year": person["source_year"].astype(int), "one": 1.0})
    for k, v in w.items():
        p[k] = v.reindex(person["person_household_id"]).to_numpy()
    for c in ("MARSUPWT", "SPM_WEIGHT", "A_FNLWGT", "person_weight"):
        if c in person:
            p[c] = person[c].to_numpy(float)
    columns = [c for c in p.columns if c not in ("yr", "second", "year")]
    rows = p.groupby(["yr", "second", "year"])[columns].sum()
    result = {"columns": ["yr", "second", "year", *columns], "rows": [[int(a), int(b), int(c), *map(float, r)] for (a, b, c), r in zip(rows.index, rows.to_numpy())]}
    (out / "out-p1.json").write_text(json.dumps(result))


if __name__ == "__main__":
    try:
        {"p0": survey, "p1": file}[sys.argv[1]](Path(sys.argv[2]).resolve())
        print("done")
    except Exception:
        traceback.print_exc()
        sys.exit(3)

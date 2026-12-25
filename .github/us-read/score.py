"""Read public US files with one engine, in pieces. usage: score.py <part> <output folder>"""

import gzip
import hashlib
import json
import subprocess
import sys
import traceback
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "https://huggingface.co/datasets/policyengine/populace-us/resolve/main/releases/microcosm-us-2024-national/"
DENSE = "populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/microcosm_us_2024"
OLDER = "populace-us-2024-spm-20260915/populace_us_2024"
STARTS = {OLDER: "populace-us-2024-buildp-sparse-rmloss100-cae8640-20260728T011454Z/populace_us_2024_calibration.npz"}
PARTS = {"pt0": (DENSE, 0, 60, 1), "p0": (DENSE, 0, 4, 4), "p1": (DENSE, 1, 4, 4), "p2": (DENSE, 2, 4, 4), "p3": (DENSE, 3, 4, 4), "p4": (OLDER, 0, 1, 3)}


def fetch(name, folder, stamp):
    path = folder / name.rsplit("/", 1)[-1]
    request = urllib.request.Request(BASE + name, headers={"User-Agent": "microcosm-research/1.0"})
    with urllib.request.urlopen(request) as r, open(path, "wb") as f:
        while block := r.read(1 << 22):
            f.write(block)
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            digest.update(block)
    stamp[name] = digest.hexdigest()
    return path


def main(part, out):
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(HERE))
    import cells

    name, k, of, blocks = PARTS[part]
    data = Path("data").resolve()
    data.mkdir(exist_ok=True)
    stamp = {}
    h5 = fetch(name + ".h5", data, stamp)
    home = pd.read_hdf(h5, "household")
    weights = {"public": pd.Series(home["household_weight"].to_numpy(float), index=home["household_id"])}
    try:
        with np.load(fetch(STARTS.get(name, name + "_calibration.npz"), data, stamp), allow_pickle=True) as z:
            print({x: z[x].shape for x in z.files})
            if np.abs(z["household_weight"] / home["household_weight"].to_numpy(float) - 1).max() > 1e-4:
                raise ValueError("weights differ from the file's")
            weights["start"] = pd.Series(z["initial_household_weight"].astype(float), index=home["household_id"])
    except Exception as e:
        print("no starting weights", repr(e))
    del home
    print(stamp, flush=True)
    subprocess.run([sys.executable, str(HERE / "units.py"), str(h5), "units.npz", str(out / "note.json"), f"{k}:{of}", str(blocks)], check=True)
    u, p = cells.load("units.npz")
    result = {"part": part, "stamp": stamp, "check": cells.check(u), "tables": {x: cells.tables(u, p, w) for x, w in weights.items()}}
    if "PRCITSHP" in p:
        few = p[p["yr"] < 17]
        result["citizen"] = {x: few.assign(w=w.reindex(few["home"]).to_numpy()).groupby(["PRCITSHP", "ssn_card_type"])["w"].sum().reset_index().to_numpy().tolist() for x, w in weights.items()}
    (out / f"out-{part}.json.gz").write_bytes(gzip.compress(json.dumps(result, default=lambda x: x.item()).encode()))
    print("done", result["check"], {k: t["all"] for k, t in result["tables"].items()})


if __name__ == "__main__":
    try:
        main(sys.argv[1], Path(sys.argv[2]).resolve())
    except Exception:
        traceback.print_exc()
        sys.exit(3)

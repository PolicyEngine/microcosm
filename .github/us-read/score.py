"""Read one public US file with one engine. usage: score.py <part> <output folder>"""

import hashlib
import json
import subprocess
import sys
import traceback
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULES = json.loads((HERE / "rules.json").read_text())


def fetch(name, folder):
    path = folder / name
    request = urllib.request.Request(RULES["file"] + name, headers={"User-Agent": "microcosm-research/1.0"})
    with urllib.request.urlopen(request) as r, open(path, "wb") as f:
        while block := r.read(1 << 22):
            f.write(block)
    if hashlib.sha256(path.read_bytes()).hexdigest() != RULES["sha256"][name]:
        raise ValueError(f"{name}: unexpected bytes")
    return path


def main(part, out):
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(HERE))
    import cells

    data = Path("data").resolve()
    data.mkdir(exist_ok=True)
    h5 = fetch("microcosm_us_2024.h5", data)
    npz = fetch("microcosm_us_2024_calibration.npz", data)
    share, blocks = (0.03, 1) if part.startswith("pt") else (1.0, 3)
    subprocess.run([sys.executable, str(HERE / "units.py"), str(h5), "units.npz", str(out / "note.json"), str(share), str(blocks)], check=True)
    u, p = cells.load("units.npz")
    with np.load(npz, allow_pickle=True) as z:
        print({k: z[k].shape for k in z.files})
        ids = z["household_id"] if "household_id" in z.files else pd.read_hdf(h5, "household")["household_id"].to_numpy()
        weights = {"public": pd.Series(z["household_weight"].astype(float), index=ids), "start": pd.Series(z["initial_household_weight"].astype(float), index=ids)}
    result = {"part": part, "check": cells.check(u), "tables": {k: cells.tables(u, p, w) for k, w in weights.items()}}
    (out / f"out-{part}.json").write_text(json.dumps(result, default=lambda x: x.item()))
    print("done", result["check"], {k: t["all"] for k, t in result["tables"].items()})


if __name__ == "__main__":
    try:
        main(sys.argv[1], Path(sys.argv[2]).resolve())
    except Exception:
        traceback.print_exc()
        sys.exit(3)

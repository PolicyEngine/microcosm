"""Weighted totals, time and memory of the national build's engine pass on every k-th household of the public f50bd5d file. Usage: national.py FILE.h5 EVERY BATCHES OUT.json"""
import json, resource, sys, time
from importlib.metadata import version
import numpy as np
import pandas as pd
from microcosm.frame.adapters.policyengine_us import us_dataset_through
from policyengine_us import Microsimulation
from policyengine_us.data import USSingleYearDataset
path, every, batches, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
names = json.load(open(__file__.replace("national.py", "scoring_vars.json")))
E = ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")
with pd.HDFStore(path, "r") as store:
    keys = {k.strip("/").split("/")[0]: k for k in store.keys()}; print("tables", sorted(store.keys())[:20], flush=True)
    full = {e: store[keys[e]] for e in E}
homes = full["household"].household_id.to_numpy()[::every]; print("households", len(homes), "of", len(full["household"]), flush=True)
def cut(ids):
    p = full["person"][full["person"].person_household_id.isin(ids)]
    t = {"person": p, "household": full["household"][full["household"].household_id.isin(ids)]}
    for e in E[2:]: t[e] = full[e][full[e][f"{e}_id"].isin(p[f"person_{e}_id"])]
    return {k: v.reset_index(drop=True) for k, v in t.items()}
result = {"us": version("policyengine-us"), "core": version("policyengine-core"), "households": len(homes), "batches": [], "totals": {}, "errors": {}}
for i in range(batches):
    ids = homes[i::batches]; began = time.time()
    sim = Microsimulation(dataset=us_dataset_through(USSingleYearDataset(**cut(ids), time_period=2024), 2024))
    for name in names:
        if name not in sim.tax_benefit_system.variables: result["errors"][name] = "no such variable"; continue
        try:
            v = sim.calculate(name, 2024); x, w = np.asarray(v.values, dtype=float), np.asarray(v.weights, dtype=float)
            t = result["totals"].setdefault(name, [0.0, 0.0]); t[0] += float((x * w).sum()); t[1] += float(((x != 0) * w).sum())
        except Exception as error: result["errors"][name] = f"{type(error).__name__}: {error}"[:300]
    result["batches"].append({"households": len(ids), "seconds": round(time.time() - began), "peak_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 2)}); print(result["batches"][-1], flush=True)
    json.dump(result, open(out, "w"), indent=1); del sim
print("errors", result["errors"])

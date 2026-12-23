"""One full batch (every 175th household of the public f50bd5d file, about 2,000) with and without the batch check: seconds and peak memory.

Usage: batch_cost.py FILE.h5 plain|checked OUT.json   (one process per run, since the peak is the process's)
"""
import json, resource, sys, time
from importlib.metadata import version
import pandas as pd
from microcosm.build.us_runtime import household_batches as hb
from microcosm.data.us_engine_variables import POPULATION_AGGREGATE_VARIABLES as AGGREGATES
from microcosm.frame.adapters.policyengine_us import us_dataset_through
from policyengine_us import Microsimulation
from policyengine_us.data import USSingleYearDataset
path, mode, out = sys.argv[1:4]
names = json.load(open(__file__.replace("batch_cost.py", "scoring_vars.json")))
E = ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")
with pd.HDFStore(path, "r") as store:
    keys = {k.strip("/").split("/")[0]: k for k in store.keys()}
    full = {e: store[keys[e]] for e in E}
ids = full["household"].household_id.to_numpy()[::175]
p = full["person"][full["person"].person_household_id.isin(ids)]
t = {"person": p, "household": full["household"][full["household"].household_id.isin(ids)]}
for e in E[2:]: t[e] = full[e][full[e][f"{e}_id"].isin(p[f"person_{e}_id"])]
t = {k: v.reset_index(drop=True) for k, v in t.items()}
del full
peak = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 3)
result = {"us": version("policyengine-us"), "core": version("policyengine-core"), "mode": mode, "households": len(ids), "runs": []}
for i in range(3):
    began = time.perf_counter(); row = {"peak_gb_before": peak()}
    sim = Microsimulation(dataset=us_dataset_through(USSingleYearDataset(**t, time_period=2024), 2024))
    work = [n for n in names if n in sim.tax_benefit_system.variables]
    row["seconds_to_build"] = round(time.perf_counter() - began, 2); began = time.perf_counter()
    if mode == "plain":
        for name in work: sim.calculate(name, 2024)
        row["seconds"] = round(time.perf_counter() - began, 2)
        hb.release_engine_simulation(sim)
    else:
        try:
            with hb.checked_batch_engine(sim, refuse_population_aggregates=True, batch=1, batches=2, work="check", remedy="none"):
                for name in work: sim.calculate(name, 2024)
                counts = getattr(sim, "_target_materialization_counts", None)
                if counts is not None:
                    records = counts.to_dict()["formulas"]
                    row["records"], row["calculations"] = len(records), sum(r["calculations"] for r in records)
                    row["branches_seen"] = len({(*r["parent_branches"], r["branch"]) for r in records})
                    row["aggregates"] = [r for r in records if r["variable"] in AGGREGATES]
                    del records
            row["check"] = "passed"
        except Exception as error: row["check"] = f"{type(error).__name__}: {error}"[:400]
        row["seconds"] = round(time.perf_counter() - began, 2)
    row["peak_gb"] = peak(); result["runs"].append(row); print(row, flush=True)
    json.dump(result, open(out, "w"), indent=1, default=str); del sim

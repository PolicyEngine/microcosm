"""Peak memory of one batch with and without the count. batch_cost.py couldn't show it: its peak was the loading of the whole file.
Usage: batch_memory.py cut FILE.h5 SUBSET.pkl   then, each in its own process, batch_memory.py plain|checked SUBSET.pkl OUT.json"""
import json, pickle, resource, sys, time, tracemalloc
from importlib.metadata import version
mode = sys.argv[1]
if mode == "cut":
    import pandas as pd
    E = ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")
    with pd.HDFStore(sys.argv[2], "r") as store:
        keys = {k.strip("/").split("/")[0]: k for k in store.keys()}
        full = {e: store[keys[e]] for e in E}
    p = full["person"]; ids = full["household"].household_id.to_numpy()[::175]
    p = p[p.person_household_id.isin(ids)]
    t = {"person": p, "household": full["household"][full["household"].household_id.isin(ids)]}
    for e in E[2:]: t[e] = full[e][full[e][f"{e}_id"].isin(p[f"person_{e}_id"])]
    pickle.dump({k: v.reset_index(drop=True) for k, v in t.items()}, open(sys.argv[3], "wb")); sys.exit()
from microcosm.build.us_runtime import household_batches as hb
from microcosm.frame.adapters.policyengine_us import us_dataset_through
from policyengine_us import Microsimulation
from policyengine_us.data import USSingleYearDataset
t = pickle.load(open(sys.argv[2], "rb"))
names = json.load(open(__file__.replace("batch_memory.py", "scoring_vars.json")))
peak = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9, 3)
row = {"us": version("policyengine-us"), "mode": mode, "peak_gb_before": peak()}
sim = Microsimulation(dataset=us_dataset_through(USSingleYearDataset(**t, time_period=2024), 2024))
work = [n for n in names if n in sim.tax_benefit_system.variables]
row["peak_gb_engine_built"] = peak(); began = time.perf_counter()
if mode == "plain":
    for name in work: sim.calculate(name, 2024)
else:
    with hb.checked_batch_engine(sim, refuse_population_aggregates=True, batch=1, batches=2, work="check", remedy="none"):
        for name in work: sim.calculate(name, 2024)
        row["branches_kept"] = len(sim._target_materialization_branches)
        row["peak_gb_before_the_check"] = peak()
        tracemalloc.start(); report = sim._target_materialization_counts.to_dict()
        row["report_mb"] = round(tracemalloc.get_traced_memory()[1] / 1e6, 2); tracemalloc.stop()
        row["count_pickled_mb"] = round(len(pickle.dumps(report)) / 1e6, 2)
row["seconds"], row["peak_gb"] = round(time.perf_counter() - began, 2), peak()
print(row); json.dump(row, open(sys.argv[3], "w"), indent=1)

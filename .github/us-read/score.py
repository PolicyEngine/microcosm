"""Per home of one public file, 2024: people by a few traits. usage: score.py <blocks folder> <block> <out folder>. The public log gets names, pass or fail and the time."""
import glob, json, os, sys, time
from importlib.metadata import version
import numpy as np, pandas as pd
from policyengine_us import Microsimulation
from policyengine_us.data.dataset_schema import USSingleYearDataset
from microcosm.build.us_runtime.household_batches import checked_batch_engine
root, block, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; Y, t0 = 2024, time.time(); folder = f"{root}/block-{block:02d}"; assert version("policyengine-us") == "2.180.7"
read = lambda e: pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{folder}/{e}-*.parquet"))], ignore_index=True)
tables = {e: read(e) for e in ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")}; people = tables["person"]; hid = tables["household"].household_id.values; n = len(hid)
pos = pd.Series(np.arange(n), index=hid); ph = pos.loc[people.person_household_id.values].values
sim = Microsimulation(dataset=USSingleYearDataset(**{k: v.copy() for k, v in tables.items()}, time_period=Y), dataset_end_year=Y, spm={"geography_kind": "county"})
with checked_batch_engine(sim, refuse_population_aggregates=True, batch=block, batches=64, work="people by trait", remedy="so its value is wrong.") as e:
    v = lambda x, m=None: np.asarray((e.calculate(x, Y, map_to=m) if m else e.calculate(x, Y)).values)
    assert (v("household_id") == hid).all() and (v("person_id") == people.person_id.values).all(), "order"
    poor = v("in_poverty", "person").astype(float) == 1; own = lambda unit, x: pd.Series(v(x).astype(float), index=v(f"{unit}_id")).loc[people[f"person_{unit}_id"].values].values
    eitc, actc, ctc, snap = own("tax_unit", "eitc") > 0, own("tax_unit", "refundable_ctc") > 0, own("tax_unit", "ctc") > 0, own("spm_unit", "snap") > 0
    earn = v("employment_income").astype(float) + np.abs(v("self_employment_income").astype(float))
age = people.age.to_numpy(float); kid = age < 18; _, su = np.unique(people.person_spm_unit_id.values, return_inverse=True); m = su.max() + 1; _, mu, size = np.unique(people.person_marital_unit_id.values, return_inverse=True, return_counts=True)
per = lambda x: np.bincount(su, x.astype(float), minlength=m)[su]; couple = per((size[mu] == 2) & ~kid) > 0; work = per(earn > 0) > 0; kids = per(kid); H = lambda x: np.bincount(ph, x.astype(float), minlength=n).astype(np.float32)
_, first = np.unique(su, return_index=True); lead = np.zeros(len(people), bool); lead[first] = True; fam = lead & (kids > 0)
r = {"household_id": hid, "state": tables["household"].state_fips.to_numpy(int), "weight": tables["household"].household_weight.to_numpy(float), "people": H(np.ones(len(people))), "poor": H(poor), "children": H(kid), "poor_children": H(kid & poor)}
traits = {"eitc": eitc, "actc": actc, "ctc": ctc, "snap": snap, "nocouple": ~couple, "nowork": ~work, "kids1": kids == 1, "kids2": kids == 2, "kids3": kids == 3, "kids4": kids >= 4, "neither": ~eitc & ~ctc}
for k, t in traits.items(): r[f"children_{k}"], r[f"poor_children_{k}"] = H(kid & t), H(kid & poor & t)
for k in ("kids1", "kids2", "kids3", "kids4", "nocouple", "nowork"): r[f"families_{k}"] = H(fam & traits[k])
os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/b{block:02d}.npz", **r); print(f"block {block}: {len(r)} columns, {n} homes, {time.time() - t0:.0f} s", flush=True)

"""Per home of one public file, 2024: cash assistance paid and payable. usage: score_tanf.py <blocks folder> <block> <out folder>. The public log gets names, pass or fail and the time."""
import glob, os, sys, time
from importlib.metadata import version
import numpy as np, pandas as pd
from policyengine_us import CountryTaxBenefitSystem, Microsimulation
from policyengine_us.data.dataset_schema import USSingleYearDataset
from microcosm.build.us_runtime.household_batches import checked_batch_engine
root, block, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; Y, t0 = 2024, time.time(); folder = f"{root}/block-{block:02d}"; assert version("policyengine-us") == "2.180.7"
read = lambda e: pd.concat([pd.read_parquet(p) for p in sorted(glob.glob(f"{folder}/{e}-*.parquet"))], ignore_index=True)
tables = {e: read(e) for e in ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")}; people = tables["person"]; hid = tables["household"].household_id.values; n = len(hid)
pos = pd.Series(np.arange(n), index=hid); ph = pos.loc[people.person_household_id.values].values
sim = Microsimulation(dataset=USSingleYearDataset(**{k: v.copy() for k, v in tables.items()}, time_period=Y), dataset_end_year=Y, spm={"geography_kind": "county"})
with checked_batch_engine(sim, refuse_population_aggregates=True, batch=block, batches=64, work="cash assistance", remedy="so its value is wrong.") as e:
    v = lambda x: np.asarray(e.calculate(x, Y).values).astype(float); assert (v("household_id") == hid).all(), "order"
    unit = v("spm_unit_id"); paid, could, takes = v("tanf"), v("tanf_if_takes_up"), v("takes_up_tanf_if_eligible") == 1
uh = np.zeros(len(unit), int); su = pd.Series(np.arange(len(unit)), index=unit).loc[people.person_spm_unit_id.values].values; uh[su] = ph; assert np.allclose(paid, could * takes, atol=.5), "paid isn't payable times take-up"; H = lambda x: np.bincount(uh, x, minlength=n).astype(np.float32)
os.makedirs(out, exist_ok=True); np.savez_compressed(f"{out}/t{block:02d}.npz", household_id=hid, state=tables["household"].state_fips.to_numpy(int), paid=H(paid), could=H(could), units_paid=H((paid > 0).astype(float)), units_could=H((could > 0).astype(float))); print(f"block {block}: {n} homes, {time.time() - t0:.0f} s", flush=True)

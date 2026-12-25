"""One job's share of the nation's homes, cut into blocks. usage: blocks.py <downloads> <blocks> <share> <of>"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from common import *
import build_us_acs_local_release as T
from microcosm.build.us_runtime.h5_io import LegacyCalibratedUSH5Households
from microcosm.build.us_runtime.local_materialize_pool import MaterializeChunkFiles
from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

down, out, k, of = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); t0 = time.time(); facts = json.loads((out / "nation.json").read_text()); n, size = facts["homes"], facts["size"]
lows = list(range(0, n, size)); mine = np.array_split(np.array(lows), of)[k]; lo, hi = int(mine[0]), min(n, int(mine[-1]) + size)
r = LegacyCalibratedUSH5Households(down / "county.h5", expected_sha256=SHA["county.h5"]); assert r.n_households == n; frame = r.select(np.arange(lo, hi)); r.close(); print(f"{time.time() - t0:.0f} s, homes {lo} to {hi}, {frame.n('person')} people", flush=True)
frame, dropped = T.project_input_only(frame); names = set(PolicyEngineUSEngine().variables())
blank = {f"{e}.{c}": int(frame.table(e)[c].isna().sum()) for e in frame.entities for c in set(frame.table(e).columns) & names if frame.table(e)[c].isna().any()}; assert not blank, blank
ids = frame.table("household")["household_id"].to_numpy().copy(); pp = pd.Index(ids).get_indexer(frame.table("person")["person_household_id"].to_numpy()); T.assert_group_entities_nest_in_households(frame); T.assert_medicaid_claiming_tax_units_local(frame, work="target rows")
files = MaterializeChunkFiles.write(out / "chunks", (T._household_chunk(frame, ids, pp, i, low, size) for i, low in enumerate(range(0, len(ids), size))))
json.dump([[Path(a).name, b] for a, b in files.files], open(out / "chunks.json", "w")); json.dump(lo, open(out / "offset.json", "w")); print(f"{time.time() - t0:.0f} s, blocks {len(files)}", flush=True)

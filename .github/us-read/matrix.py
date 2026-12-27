"""One block's target rows, by the release tool's own _materialize_chunk. usage: matrix.py <blocks> <out> <block>"""
import json, sys, time
from pathlib import Path
import numpy as np
from common import *
import build_us_acs_local_release as T
import build_us_fiscal_refresh_release as release_tool
from importlib.metadata import version
from microcosm.build.us_runtime.local_materialize_pool import MaterializeChunkFiles

assert version("policyengine-us") == "2.180.7" and version("policyengine-core") == "3.43.0"
blocks, out, b = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
rows = json.loads((blocks / "rows.json").read_text())["rows"]; eng = specs(split(rows)[0]); plan = T.cd_surface.plan_district_split(eng); print('rows', plan.n_rows, 'district rows from their state row', len(plan.children), flush=True)
chunk = MaterializeChunkFiles([(str(blocks / "chunks" / a), s) for a, s in json.loads((blocks / "chunks.json").read_text())])[b]
got = T._materialize_chunk(release_tool, plan, chunk, batch=5000, refuse_population_aggregates=True)
missing = sorted({s.name for s in plan.engine_specs} - set(got.compiled_names)); assert not missing, missing[:5]
r, c, v = (np.concatenate(x) if len(x) else np.empty(0) for x in got.matrix_parts); assert v.dtype == np.float32
at = blocks / "offset.json"; o = json.loads(at.read_text()) if at.exists() else 0; low = chunk.low + o; np.savez(out / f"part-{low:07d}.npz", r=r, c=c + o, v=v, low=low, ids=chunk.household_ids); print(f"block {b}: {len(chunk.household_ids)} homes, {len(v)} entries, {time.time() - t0:.0f} s, peak {T.rss():.1f} GB", flush=True)

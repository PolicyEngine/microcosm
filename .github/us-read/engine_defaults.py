"""On the installed engine: every input's default (the pool's projection receipt)."""
import functools, hashlib, json, sys, time
print = functools.partial(print, flush=True); T = time.time(); OUT = sys.argv[1]
from importlib.metadata import version
from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine
e = PolicyEngineUSEngine(); names = list(e.variables()); d = dict(e.default_values(names))
rows = [{"entity": e.variable_metadata(v).entity, "variable": v, **({"source_required": True} if v not in d else {"default": d[v]})} for v in names]
sha = hashlib.sha256(json.dumps(rows, allow_nan=False, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
print("engine", version("policyengine-us"), "core", version("policyengine-core"), "inputs", len(names), "defaults", len(d), "without default", [v for v in names if v not in d], "defaults_sha256", sha, f"{time.time()-T:.0f} s")
json.dump({"names": names, "rows": rows, "defaults_sha256": sha, "default_count": len(d)}, open(OUT, "w"))
print("ENDED")

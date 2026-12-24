"""Time the engine source index and print a digest of everything it returns. Source code only, no data."""
import hashlib, importlib.metadata as md, resource, sys, time
from microcosm.frame.adapters import _policyengine_us_source_index as m
from microcosm.frame.adapters import policyengine_us as a
kept = hasattr(m, "_keeps_hash")
assert kept == (sys.argv[1] == "new"), m.__file__
t = time.perf_counter(); i = a._installed_policyengine_us_variable_sources(); total = time.perf_counter() - t
index = i if hasattr(i, "consumers") else None
if index is None:
    from pathlib import Path
    root = Path(md.distribution("policyengine-us").locate_file("policyengine_us/variables"))
    t = time.perf_counter(); index = m._index_policyengine_us_sources(root); total = time.perf_counter() - t
def digest(value): return hashlib.sha256(repr(value).encode()).hexdigest()[:20]
parts = {
    "definitions": [(k, repr(index.definitions[k])) for k in sorted(index.definitions)],
    "consumers": [(k, index.consumers[k]) for k in index.consumers],
    "reviewed_helpers": index.reviewed_helpers,
    "helper_consumers": [(k, index.helper_consumers[k]) for k in index.helper_consumers],
}
print(f"RESULT {sys.argv[1]} us {md.version('policyengine-us')} index {total:.0f} s peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6:.2f} GB")
for k, v in parts.items(): print(f"RESULT {k} {len(v)} {digest(v)}")

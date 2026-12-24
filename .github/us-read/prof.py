"""Sample where the engine source index spends its time, and digest what it returns. Source code only, no data."""
import collections, hashlib, importlib.metadata as md, sys, threading, time
from pathlib import Path
from microcosm.frame.adapters import _policyengine_us_source_index as m
root = Path(md.distribution("policyengine-us").locate_file("policyengine_us/variables")); main = threading.main_thread().ident
leaf, cum, line, chain, stop, n = collections.Counter(), collections.Counter(), collections.Counter(), collections.Counter(), threading.Event(), 0
def sample():
    global n
    while not stop.wait(0.05):
        f = sys._current_frames().get(main); names = []
        while f is not None:
            names.append((f.f_code.co_name, f.f_lineno)); f = f.f_back
        if not names: continue
        n += 1; leaf[names[0][0]] += 1; line[f"{names[0][0]}:{names[0][1]}"] += 1
        for x in {a for a, _ in names}: cum[x] += 1
        chain[" < ".join(f"{a}:{b}" for a, b in names[:5])] += 1
t = threading.Thread(target=sample, daemon=True); t.start(); s = time.perf_counter(); index = m._index_policyengine_us_sources(root); total = time.perf_counter() - s; stop.set()
def digest(v): return hashlib.sha256(repr(v).encode()).hexdigest()[:20]
print(f"RESULT {sys.argv[1]} us {md.version('policyengine-us')} index {total:.0f} s, samples {n}")
for k, v in {"definitions": [(k, repr(index.definitions[k])) for k in sorted(index.definitions)], "consumers": sorted((k, index.consumers[k]) for k in index.consumers), "reviewed_helpers": index.reviewed_helpers, "helper_consumers": sorted((k, index.helper_consumers[k]) for k in index.helper_consumers)}.items(): print(f"RESULT {k} {len(v)} {digest(v)}")
for title, c in (("leaf", leaf), ("cumulative", cum), ("line", line), ("chain", chain)):
    print("RESULT ==", title)
    for k, v in c.most_common(22): print(f"RESULT {100 * v / n:5.1f}%  {k}")

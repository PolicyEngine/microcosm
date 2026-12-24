"""Time the engine source index, one analysed function at a time. Source code only, no data."""
import collections, time
from microcosm.frame.adapters import _policyengine_us_source_index as m
from microcosm.frame.adapters import policyengine_us as a
own, calls, stack = collections.Counter(), collections.Counter(), []
I = m._ConsumerInterpreter; real = I._analyze_function; hashes = collections.Counter()
def timed(self, *, module, function, **k):
    key = (module.display_path.split("/variables/")[-1], function.name); t = time.perf_counter(); stack.append(0.0)
    try: return real(self, module=module, function=function, **k)
    finally:
        d = time.perf_counter() - t; inner = stack.pop(); own[key] += d - inner; calls[key] += 1
        if stack: stack[-1] += d
I._analyze_function = timed
t = time.perf_counter(); a._installed_policyengine_us_variable_sources(); total = time.perf_counter() - t
print(f"index {total:.0f} s, in analysed functions {sum(own.values()):.0f} s, functions {len(own)}, analyses {sum(calls.values())}")
for k, v in own.most_common(25): print(f"  {v:7.1f} s {calls[k]:6d} times  {k[0]} {k[1]}")

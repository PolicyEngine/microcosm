"""Which functions of policyengine-us take the time on a few homes of the public file. Prints no amount. usage: profile.py HOMES"""
import importlib.metadata as m, io, sys, threading, time
sys.setrecursionlimit(100000); threading.stack_size(512 * 1024 * 1024)
def short(line):
    head, _, tail = line.rpartition('site-packages/')
    return head.split('/')[0] + tail if tail and head else line[-170:]
def main():
    import cProfile, pstats
    from policyengine_us import Microsimulation
    print({p: m.version(p) for p in ("policyengine-us", "policyengine-core")}, sys.argv[1], "homes", flush=True)
    s = Microsimulation(); s.subsample(int(sys.argv[1]))
    for n in ("snap", "state_income_tax"):
        p = cProfile.Profile(); t = time.time(); p.enable(); s.calculate(n, 2026); p.disable()
        print(f"=== {n} {time.time() - t:.1f} s with the profiler on", flush=True)
        for order, only in (("tottime", ""), ("cumulative", "policyengine_us")):
            out = io.StringIO(); st = pstats.Stats(p, stream=out); st.sort_stats(order).print_stats(*([only] if only else []), 28)
            print(f"--- by {order} {only}"); print("\n".join(short(l) for l in out.getvalue().splitlines() if l.strip()), flush=True)
        slow = max(((v[2], k) for k, v in st.stats.items() if "policyengine_us/variables" in k[0]), default=None)
        out = io.StringIO(); pstats.Stats(p, stream=out).sort_stats("tottime").print_callers("ufunc_at|unique|argsort|_at|isin|searchsorted|loop|<listcomp>", 12)
        print("--- callers"); print("\n".join(short(l) for l in out.getvalue().splitlines() if l.strip())[:9000], flush=True)
t = threading.Thread(target=main); t.start(); t.join()

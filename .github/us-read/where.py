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
        # Who asks for the nth member, and how much time hangs on each file of the model.
        by, own = {}, {}
        for (f, line, name), (cc, nc, tt, ct, callers) in pstats.Stats(p).stats.items():
            if name in ("value_nth_person", "nb_persons"):
                for (g, gl, gn), c in callers.items():
                    k = (name, short(g + ":" + str(gl)), gn); by[k] = tuple(a + b for a, b in zip(by.get(k, (0, 0.0)), (c[1], c[3])))
            if "policyengine_us/" in f:
                own[short(f)] = own.get(short(f), 0) + tt
        for title, rows in (("callers", sorted(by.items(), key=lambda x: -x[1][0])[:16]),):
            print("--- " + title); print("\n".join(f"{v[0]:9d} calls {v[1]:7.2f} s  {k[0]}  from {k[1]} {k[2]}" for k, v in rows), flush=True)
        print("--- own time by file"); print("\n".join(f"{v:7.2f} s  {k}" for k, v in sorted(own.items(), key=lambda x: -x[1])[:16]), flush=True)
        size = {e: int(s.calculate("spm_unit_size", 2026).max()) if e == "spm_unit" else None for e in ("spm_unit",)}
        print("largest SPM unit", size["spm_unit"], flush=True)
t = threading.Thread(target=main); t.start(); t.join()

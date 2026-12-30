"""Seconds and memory of each step of one policyengine-us version on a few homes of the public file. Prints no amount. usage: speed.py HOMES"""
import faulthandler, importlib.metadata as m, resource, sys, threading, time
sys.setrecursionlimit(100000); threading.stack_size(512 * 1024 * 1024)
def main():
    T = time.time()
    def step(name, f):
        t = time.time(); v = f()
        print(f"{time.time() - t:8.1f} s  {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:6.2f} GB  {name}", flush=True); return v
    print({p: m.version(p) for p in ("policyengine-us", "policyengine-core", "microdf-python", "numpy", "pandas")}, sys.argv[1], "homes", flush=True)
    pe = step("import", lambda: __import__("policyengine_us"))
    s = step("load the public file", pe.Microsimulation)
    step("take the homes", lambda: s.subsample(int(sys.argv[1])))
    for n in "state_code_str snap employment_income income_tax state_income_tax household_income_decile household_benefits household_tax household_net_income".split():
        step(n, lambda: s.calculate(n, 2026))
    print(f"{time.time() - T:8.1f} s  in all", flush=True)
faulthandler.dump_traceback_later(420, repeat=True, file=sys.stdout)
t = threading.Thread(target=main); t.start(); t.join(); faulthandler.cancel_dump_traceback_later()

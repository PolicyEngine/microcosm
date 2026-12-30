"""Which rules take the time of one step: every 5 ms the innermost rule file on the stack gets the sample. Prints no amount. usage: share.py HOMES"""
import collections, importlib.metadata as m, sys, threading, time
sys.setrecursionlimit(100000); threading.stack_size(512 * 1024 * 1024)
MARK = "policyengine_us/variables/"
def rule(frame):
    while frame:
        f = frame.f_code.co_filename
        if MARK in f:
            p = f.split(MARK)[1].removesuffix(".py").split("/")
            return ("/".join(p[2:5]) if p[:2] == ["gov", "states"] else "/".join(p[:4])), "/".join(p[-2:])
        frame = frame.f_back
    return "(no rule)", ""
def main():
    print({p: m.version(p) for p in ("policyengine-us", "policyengine-core")}, sys.argv[1], "homes", flush=True)
    import policyengine_us
    s = policyengine_us.Microsimulation(); s.subsample(int(sys.argv[1])); s.calculate("state_code_str", 2026); me = threading.get_ident()
    for name in ("snap", "state_income_tax"):
        area, file, ended = collections.Counter(), collections.Counter(), threading.Event()
        def look():
            while not ended.wait(.005):
                a, f = rule(sys._current_frames().get(me)); area[a] += 1; file[a + " | " + f] += 1
        w = threading.Thread(target=look); w.start(); t = time.time(); s.calculate(name, 2026); sec = time.time() - t; ended.set(); w.join(); n = sum(area.values())
        states = collections.Counter()
        for k, v in area.items(): states[k.split("/")[0].upper() if len(k.split("/")[0]) == 2 else "federal and shared"] += v
        print(f"=== {name} {sec:.1f} s, {n} samples")
        print("--- by state: " + ", ".join(f"{k} {v / n * sec:.1f}" for k, v in states.most_common(60)))
        for k, v in area.most_common(45): print(f"  {v / n * sec:7.2f} s {v / n:6.1%}  {k}")
        print("--- files")
        for k, v in file.most_common(30): print(f"  {v / n * sec:7.2f} s  {k}")
        sys.stdout.flush()
t = threading.Thread(target=main); t.start(); t.join()

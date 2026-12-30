"""Count the report's model side again with Microsimulation. Prints relative differences and names only. usage: own.py REPORT.json FILE.h5"""
import json, math, re, sys, threading
import numpy as np
def main():
    from policyengine_us import Microsimulation
    R = json.load(open(sys.argv[1])); rows = {r["item"]: r["model"] for r in R["items"]}; Y = R["year"]
    print("items", len(rows), "| no fact:", [(r["item"], b) for r in R["items"] for b in ("dollars", "returns") if r["irs"][b]["value"] is None])
    sim = Microsimulation(dataset=sys.argv[2]); get = lambda v: sim.calculate(v, Y, map_to="tax_unit")
    agi = get("adjusted_gross_income"); w = np.array(agi.weights, float); agi = np.array(agi, float); num = lambda v: np.array(get(v), float)
    files = np.array(sim.calculate("files_return_for_aca_ptc", Y)).astype(bool); item = np.array(sim.calculate("tax_unit_itemizes", Y)).astype(bool)
    status = np.array(sim.calculate("filing_status", Y)).astype(str); bad = []
    own = {"business_net_losses": lambda: np.maximum(-num("total_self_employment_income"), 0)}
    for name, m in rows.items():
        key = name.split(" [")[0]; keep = files.copy()
        if key == "charitable_deduction": keep &= item
        if "[" in name:
            lo, hi = (float(x.replace(",", "")) for x in re.fullmatch(r".* \[(\S+), (\S+)\)", name).groups()); keep &= (agi >= lo) & (agi < hi)
        if key == "head_of_household": keep &= status == "HEAD_OF_HOUSEHOLD"; x = agi; n = keep
        else: x = own.get(key, lambda: num(key))(); n = keep & (x > 0)
        d, c = math.fsum(w[keep] * x[keep]), math.fsum(w[n]); a, b = (abs(p - q) / max(abs(q), 1e-300) for p, q in ((m["dollars"], d), (m["returns"], c)))
        print(f"{name}: dollars off by {a:.1e}, returns by {b:.1e}, records {'equal' if m['records'] == int((keep & (w * x != 0)).sum()) else 'DIFFER'}"); bad += [name] if max(a, b) > 1e-6 else []
    print("differ:", bad); return bool(bad)
sys.setrecursionlimit(100000); threading.stack_size(512 * 1024 * 1024); out = [1]
t = threading.Thread(target=lambda: out.__setitem__(0, main())); t.start(); t.join(); sys.exit(int(out[0]))

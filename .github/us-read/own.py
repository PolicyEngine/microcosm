"""Count the report's model side again with Microsimulation, HOMES homes at a time. Prints relative differences and names only.
usage: own.py REPORT.json FILE.h5 [HOMES]"""
import gc, json, re, sys, threading
import numpy as np
def pieces(path, homes):
    from policyengine_us.data import USSingleYearDataset
    d = USSingleYearDataset(file_path=path); ids = d.household.household_id.to_numpy(); year = int(d.time_period); left = len(d.person)
    for i in range(0, len(ids), homes):
        h = set(ids[i:i + homes]); p = d.person[d.person.person_household_id.isin(h)]; left -= len(p); parts = {}
        for e in ("tax_unit", "spm_unit", "family", "marital_unit"):
            t = getattr(d, e); parts[e] = t[t[f"{e}_id"].isin(set(p[f"person_{e}_id"]))].reset_index(drop=True)
        yield USSingleYearDataset(person=p.reset_index(drop=True), household=d.household.iloc[i:i + homes].reset_index(drop=True), time_period=year, **parts)
    assert left == 0, "people without a home"
def main():
    from policyengine_us import Microsimulation
    R = json.load(open(sys.argv[1])); rows = {r["item"]: r["model"] for r in R["items"]}; Y = R["year"]; homes = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
    print("items", len(rows), "| no fact:", [(r["item"], b) for r in R["items"] for b in ("dollars", "returns") if r["irs"][b]["value"] is None])
    got = {k: [0.0, 0.0, 0] for k in rows}; n_pieces = 0
    for piece in pieces(sys.argv[2], homes):
        sim = Microsimulation(dataset=piece); get = lambda v: sim.calculate(v, Y, map_to="tax_unit"); n_pieces += 1
        agi = get("adjusted_gross_income"); w = np.array(agi.weights, float); agi = np.array(agi, float); num = lambda v: np.array(get(v), float)
        files = np.array(sim.calculate("files_return_for_aca_ptc", Y)).astype(bool); item = np.array(sim.calculate("tax_unit_itemizes", Y)).astype(bool)
        status = np.array(sim.calculate("filing_status", Y)).astype(str); own = {"business_net_losses": lambda: np.maximum(-num("total_self_employment_income"), 0)}; kept = {}
        for name in rows:
            key = name.split(" [")[0]; keep = files.copy()
            if key == "charitable_deduction": keep &= item
            if "[" in name:
                lo, hi = (float(x.replace(",", "")) for x in re.fullmatch(r".* \[(\S+), (\S+)\)", name).groups()); keep &= (agi >= lo) & (agi < hi)
            if key == "head_of_household": keep &= status == "HEAD_OF_HOUSEHOLD"; x = agi; n = keep
            else:
                if key not in kept: kept[key] = own.get(key, lambda: num(key))()
                x = kept[key]; n = keep & (x > 0)
            g = got[name]; g[0] += float((w[keep] * x[keep]).sum()); g[1] += float(w[n].sum()); g[2] += int((keep & (w * x != 0)).sum())
        del sim, kept; gc.collect()
    bad = []
    for name, m in rows.items():
        d, c, k = got[name]; a, b = (abs(p - q) / max(abs(q), 1e-300) for p, q in ((m["dollars"], d), (m["returns"], c)))
        print(f"{name}: dollars off by {a:.1e}, returns by {b:.1e}, records {'equal' if m['records'] == k else 'DIFFER'}"); bad += [name] if max(a, b) > 1e-6 or m["records"] != k else []
    print("pieces", n_pieces, "| differ:", bad); return bool(bad)
sys.setrecursionlimit(100000); threading.stack_size(512 * 1024 * 1024); out = [1]
def guarded():
    try: out[0] = main()
    except BaseException as e:
        import traceback; traceback.print_exc()
if __name__ == "__main__": t = threading.Thread(target=guarded); t.start(); t.join(); sys.exit(int(out[0]))

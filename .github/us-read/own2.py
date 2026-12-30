"""Check the dependent returns report with my own count: who has to file by the 2024 law (Publication 501, Table 2), from
the people's own amounts, without giving anybody a tax unit. Prints relative differences only. usage: own2.py REPORT.json FILE.h5 [HOMES]"""
import gc, json, sys, threading
import numpy as np
sys.path.insert(0, __file__.rsplit("/", 1)[0])
def main():
    from own import pieces
    from policyengine_us import Microsimulation
    R = json.load(open(sys.argv[1])); Y = R["year"]; homes = int(sys.argv[3]) if len(sys.argv) > 3 else 20000; assert Y == 2024
    T = {k: 0.0 for k in ("n", "wages", "interest", "all wages", "all interest")}
    for piece in pieces(sys.argv[2], homes):
        role = piece.person.tax_unit_role_input.astype(str).str.upper().to_numpy(); dep = ~np.isin(role, ("HEAD", "SPOUSE"))
        weights = piece.household.set_index("household_id").household_weight; w = weights.loc[piece.person.person_household_id].to_numpy(float)
        sim = Microsimulation(dataset=piece); get = lambda v: np.array(sim.calculate(v, Y, map_to="person"), float)
        gross = sum(np.maximum(get(s), 0) for s in sim.tax_benefit_system.parameters("2024-01-01").gov.irs.gross_income.sources)
        wages, own, interest = get("employment_income"), np.maximum(get("self_employment_income"), 0), get("taxable_interest_income")
        earned = np.maximum(wages, 0) + own; unearned = gross - earned; extra = (get("age") >= 65).astype(int) + (get("is_blind") > 0)
        must = (unearned > 1300 + 1950 * extra) | (earned > 14600 + 1950 * extra) | (gross > np.maximum(1300, np.minimum(earned, 14150) + 450) + 1950 * extra) | (own * .9235 >= 400)
        for k, x in (("n", 1), ("wages", wages), ("interest", interest)): T[k] += float((w * dep * must * x).sum())
        for k, x in (("all wages", wages), ("all interest", interest)): T[k] += float((w * dep * x).sum())
        del sim; gc.collect()
    rows = R["dependent_amounts"]; add = lambda m, only: sum(r["amounts"][m] for r in rows if r["required"] or not only)
    theirs = {"n": R["national"]["return_count"]["changes"]["required_minus_today"]["change"], "wages": add("wages_salaries_amount", True), "interest": add("taxable_interest_amount", True),
              "all wages": add("wages_salaries_amount", False), "all interest": add("taxable_interest_amount", False)}
    bad = []
    for k, limit in (("all wages", 1e-6), ("all interest", 1e-6), ("n", .02), ("wages", .02), ("interest", .02)):
        off = abs(theirs[k] - T[k]) / max(abs(T[k]), 1e-300); print(f"{k}: off by {off:.1e} (limit {limit})"); bad += [k] if off > limit else []
    print("differ:", bad); return bool(bad)
sys.setrecursionlimit(100000); threading.stack_size(512 * 1024 * 1024); out = [1]
def guarded():
    try: out[0] = main()
    except BaseException:
        import traceback; traceback.print_exc()
if __name__ == "__main__": t = threading.Thread(target=guarded); t.start(); t.join(); sys.exit(int(out[0]))

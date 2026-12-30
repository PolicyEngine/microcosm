"""Why does my count of dependents who have to file (own2.py) differ from the report's? Each dependent gets a tax unit in a dataset
that holds only dependents; the model says who has to file. Prints shares of the count only. usage: own3.py REPORT.json FILE.h5 [HOMES]"""
import gc, json, sys, threading
import numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit("/", 1)[0])
def main():
    from own import pieces
    from policyengine_us import Microsimulation
    from policyengine_us.data import USSingleYearDataset
    R = json.load(open(sys.argv[1])); Y = R["year"]; homes = int(sys.argv[3]) if len(sys.argv) > 3 else 20000; assert Y == 2024
    n = {"model": 0.0, "mine": 0.0, "only the model": 0.0, "only mine": 0.0}; why = {k: {} for k in ("only the model", "only mine")}
    for piece in pieces(sys.argv[2], homes):
        p = piece.person; dep = ~p.tax_unit_role_input.astype(str).str.upper().isin(("HEAD", "SPOUSE")); p = p[dep].reset_index(drop=True)
        if not len(p): continue
        p["person_tax_unit_id"] = np.arange(1, len(p) + 1); p["tax_unit_role_input"] = "HEAD"
        for f in ("claimable_as_dependent_on_another_return", "claimed_as_dependent_on_another_return"): p[f] = True
        parts = {}
        for e in ("spm_unit", "family", "marital_unit"):
            t = getattr(piece, e); parts[e] = t[t[f"{e}_id"].isin(set(p[f"person_{e}_id"]))].reset_index(drop=True)
        h = piece.household[piece.household.household_id.isin(set(p.person_household_id))].reset_index(drop=True)
        w = h.set_index("household_id").household_weight.loc[p.person_household_id].to_numpy(float)
        sim = Microsimulation(dataset=USSingleYearDataset(person=p, household=h, tax_unit=pd.DataFrame({"tax_unit_id": p.person_tax_unit_id}), time_period=Y, **parts))
        raw = lambda v: np.array(sim.calculate(v, Y, map_to="person")); get = lambda v: raw(v).astype(float)
        model = raw("tax_unit_is_required_to_file").astype(bool)
        gross = sum(np.maximum(get(s), 0) for s in sim.tax_benefit_system.parameters("2024-01-01").gov.irs.gross_income.sources)
        wages, own = get("employment_income"), np.maximum(get("self_employment_income"), 0); earned = np.maximum(wages, 0) + own; unearned = gross - earned
        extra = (get("age") >= 65).astype(int) + (get("is_blind") > 0)
        rule = lambda earned, unearned, net: (unearned > 1300 + 1950 * extra) | (earned > 14600 + 1950 * extra) | (gross > np.maximum(1300, np.minimum(earned, 14150) + 450) + 1950 * extra) | (net * .9235 >= 400)
        mine = rule(earned, unearned, own)
        separate = raw("filing_status").astype(str) == "SEPARATE"; business = {k: get(k) for k in ("farm_operations_income", "sstb_self_employment_income")}
        more = sum(np.maximum(v, 0) for v in business.values()); paid = np.maximum(get("irs_employment_income"), 0)
        kinds = {"files separately": separate & (gross > 0), "farm or SSTB income": more > 0, "wages set aside before tax": wages - paid > .5,
                 "partnership earnings": get("partnership_self_employment_net_earnings") != 0, "Social Security": get("social_security") > 0, "65 or older": get("age") >= 65,
                 "my rule with farm and SSTB as earned agrees": rule(earned + more, unearned - more, own + more) == model,
                 "and with taxed wages": rule(paid + own + more, gross - paid - own - more, own + more) == model,
                 "and with separate filers": (rule(paid + own + more, gross - paid - own - more, own + more) | (separate & (gross > 0))) == model}
        for k, x in (("model", model), ("mine", mine), ("only the model", model & ~mine), ("only mine", mine & ~model)): n[k] += float(w[x].sum())
        for k, x in (("only the model", model & ~mine), ("only mine", mine & ~model)):
            why[k]["people"] = why[k].get("people", 0) + int(x.sum())
            for name, y in kinds.items(): why[k][name] = why[k].get(name, 0) + float(w[x & y].sum())
        del sim; gc.collect()
    theirs = R["national"]["return_count"]["changes"]["required_minus_today"]["change"]
    print(f"the model with a dataset of dependents against the report: off by {abs(n['model'] / theirs - 1):.1e}")
    print(f"my rule against the model: {n['mine'] / n['model'] - 1:+.4f}")
    for k in why:
        print(f"{k}: {n[k] / n['model']:.4f} of the count, {why[k].pop('people', 0)} people; of these " + ", ".join(f"{a} {v / max(n[k], 1e-300):.3f}" for a, v in why[k].items()))
    return abs(n["model"] / theirs - 1) > 1e-6
sys.setrecursionlimit(100000); threading.stack_size(512 * 1024 * 1024); out = [1]
def guarded():
    try: out[0] = main()
    except BaseException:
        import traceback; traceback.print_exc()
if __name__ == "__main__": t = threading.Thread(target=guarded); t.start(); t.join(); sys.exit(int(out[0]))

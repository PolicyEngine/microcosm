"""A public US file through policyengine-us twice: with the survey's Medicaid answer and without it.
usage: pair.py FILE.h5 PART PARTS OUT.json   (households with id % PARTS == PART)
The log gets yes-or-no lines only; every number goes into OUT.json."""
import gc, importlib.metadata as m, json, resource, sys, threading, time
sys.setrecursionlimit(100000); threading.stack_size(512 * 1024 * 1024)
ASKED = "has_medicaid_health_coverage_at_interview"
PERSON = ["is_medicaid_eligible", "medicaid_enrolled", "medicaid", "is_chip_eligible", "chip_enrolled", "chip", "is_aca_ptc_eligible", "ssi", "employment_income", "wic"]
TAX = ["aca_ptc", "used_aca_ptc", "income_tax", "income_tax_before_refundable_credits", "eitc", "refundable_ctc", "state_income_tax", "adjusted_gross_income", "employee_payroll_tax"]
SPM = ["snap", "tanf", "spm_unit_net_income", "free_school_meals", "housing_assistance"]
HOME = ["household_net_income", "household_benefits", "household_tax", "household_market_income"]
def main():
    import numpy as np, pandas as pd
    from policyengine_us import Microsimulation
    from policyengine_us.data.dataset_schema import USSingleYearDataset
    path, part, parts, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; T = time.time()
    with pd.HDFStore(path, mode="r") as f:
        t = {k: f[k] for k in ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")}
        year = int(f["_time_period"].iloc[0])
    p = t["person"]; p = p[p["person_household_id"] % parts == part].reset_index(drop=True)
    t["household"] = t["household"][t["household"]["household_id"] % parts == part].reset_index(drop=True)
    for k in ("tax_unit", "spm_unit", "family", "marital_unit"):
        t[k] = t[k][t[k][f"{k}_id"].isin(p[f"person_{k}_id"])].reset_index(drop=True)
    gc.collect(); asked = p[ASKED].to_numpy(dtype=bool).copy(); age = p["age"].to_numpy(); hid = p["person_household_id"].to_numpy()
    def run(person):
        s = Microsimulation(dataset=USSingleYearDataset(**{**t, "person": person}, time_period=year)); have = s.tax_benefit_system.variables
        get = lambda n, **k: np.asarray(s.calculate(n, year, **k))
        v = {n: get(n).astype(float) for n in PERSON + TAX + SPM + HOME if n in have}
        w = {"person": get("person_weight"), "tax_unit": get("tax_unit_weight"), "spm_unit": get("spm_unit_weight"), "household": get("household_weight")}
        return v, w, get("state_fips", map_to="person").astype(int), sorted(set(PERSON + TAX + SPM + HOME) - set(have))
    a, w, fips, absent = run(p); gc.collect(); b, w2, _, _ = run(p.drop(columns=ASKED)); assert len(fips) == len(p)
    for k in w: assert np.array_equal(w[k], w2[k])
    asked_home = set(hid[asked].tolist()); first = {k: p.drop_duplicates(f"person_{k}_id").set_index(f"person_{k}_id", drop=False)["person_household_id"] for k in ("tax_unit", "spm_unit", "household")}
    home_of = {"person": hid, **{k: first[k].reindex(t[k][f"{k}_id"]).to_numpy() for k in first}}
    kind = {**dict.fromkeys(PERSON, "person"), **dict.fromkeys(TAX, "tax_unit"), **dict.fromkeys(SPM, "spm_unit"), **dict.fromkeys(HOME, "household")}
    rows, stray = {}, {}
    for n in a:
        k = kind[n]; d = np.abs(b[n] - a[n]) > 0.005; homes = np.array([h in asked_home for h in home_of[k][d]], bool)
        stray[n] = int((~homes).sum())
        rows[n] = {"entity": k, "before": float((a[n] * w[k]).sum()), "after": float((b[n] * w[k]).sum()), "units": len(d), "changed": int(d.sum()), "changed_weight": float(w[k][d].sum()), "up": int((b[n] > a[n] + 0.005).sum()), "down": int((b[n] < a[n] - 0.005).sum())}
    f = lambda v, n: v[n].astype(bool); kid = age < 19; W = w["person"]
    masks = {"people": np.ones(len(p), bool), "asked": asked, "asked_kid": asked & kid}
    for s, v in (("before", a), ("after", b)):
        masks |= {f"{s}_chip_eligible": f(v, "is_chip_eligible"), f"{s}_chip": f(v, "chip_enrolled"), f"{s}_chip_asked": f(v, "chip_enrolled") & asked, f"{s}_ptc_eligible": f(v, "is_aca_ptc_eligible"), f"{s}_medicaid": f(v, "medicaid_enrolled"),
                  f"{s}_medicaid_eligible": f(v, "is_medicaid_eligible"), f"{s}_asked_neither_kid": asked & kid & ~f(v, "medicaid_enrolled") & ~f(v, "chip_enrolled")}
    state = {k: {"w": np.bincount(fips, weights=W * x, minlength=57).tolist(), "n": np.bincount(fips, weights=x, minlength=57).astype(int).tolist()} for k, x in masks.items()}
    new = f(b, "is_chip_eligible") & ~f(a, "is_chip_eligible"); lost = f(a, "is_chip_eligible") & ~f(b, "is_chip_eligible"); nptc = f(b, "is_aca_ptc_eligible") & ~f(a, "is_aca_ptc_eligible")
    checks = {"no home without a reporter changes in any measure": not any(stray.values()), "nobody loses CHIP eligibility": not lost.any(), "everybody new on the CHIP list reported Medicaid": bool(asked[new].all()),
              "everybody new on the credit's list reported Medicaid": bool(asked[nptc].all()), "nobody new on the CHIP list is eligible for Medicaid": not (new & f(b, "is_medicaid_eligible")).any(), "Medicaid eligibility is the same": np.array_equal(f(a, "is_medicaid_eligible"), f(b, "is_medicaid_eligible")), "the answer changes something": rows["is_chip_eligible"]["changed"] > 0}
    json.dump({"us": m.version("policyengine-us"), "core": m.version("policyengine-core"), "part": part, "parts": parts, "homes": len(t["household"]), "rows": rows, "stray": stray, "state": state, "checks": checks, "absent": absent}, open(out, "w"))
    print("policyengine-us", m.version("policyengine-us"), "part", part, f"{time.time() - T:.0f} s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform != 'darwin' else 1e9):.1f} GB"); [print("yes" if v else "NO ", k) for k, v in checks.items()]; print("not in this version:", *absent)
e = []
def run():
    try: main()
    except BaseException as x: e.append(x); raise
x = threading.Thread(target=run); x.start(); x.join(); sys.exit(bool(e))

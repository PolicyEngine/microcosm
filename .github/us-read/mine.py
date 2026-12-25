"""Second reading of the credit from the file's own columns, one engine for incomes and tax only. usage: mine.py <h5> <weights npz> <out folder>"""
import gc
import json
import sys
from importlib import metadata

import numpy as np
import pandas as pd
from policyengine_us import Microsimulation
from policyengine_us.data.dataset_schema import USSingleYearDataset

Y = 2024
path, npz, out = sys.argv[1:4]
E = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
with pd.HDFStore(path, mode="r") as f:
    T = {k: f[k].reset_index(drop=True) for k in ("person",) + E}
P = T["person"]
note = {"engine": metadata.version("policyengine-us"), "roles": P["tax_unit_role_input"].astype(str).value_counts().to_dict(), "cards": P["ssn_card_type"].astype(str).value_counts().to_dict(), "columns": list(P.columns)}
BEFORE = ("foreign_tax_credit", "cdcc", "elderly_disabled_credit", "non_refundable_american_opportunity_credit", "lifetime_learning_credit", "savers_credit", "energy_efficient_home_improvement_credit", "used_clean_vehicle_credit", "new_clean_vehicle_credit")
UNIT = ("adjusted_gross_income", "taxable_income", "income_tax_before_credits", "residential_clean_energy_credit", "eitc", "eitc_earned_income", "actc_earned_income", "ctc_social_security_tax", "ctc", "refundable_ctc", "ctc_limiting_tax_liability", "ctc_qualifying_children", "tax_unit_is_filer", "tax_unit_is_required_to_file", "head_or_spouse_is_dependent_elsewhere", "alternative_minimum_tax", "agi_plus_section_911_931_933_exclusions", "refundable_ctc_barred_by_section_911_exclusion") + BEFORE
SELF = ("employment_income", "self_employment_income", "irs_employment_income", "taxable_self_employment_income", "employee_social_security_tax", "employee_medicare_tax", "self_employment_tax_ald_person", "long_term_capital_gains", "qualified_dividend_income", "short_term_capital_gains")
units, people = [], []
word = lambda x: x.map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).str.upper().to_numpy()
for part in np.array_split(T["household"]["household_id"].to_numpy(), 6):
    keep = set(part.tolist())
    p = P[P["person_household_id"].isin(keep)].reset_index(drop=True)
    cut = {"person": p, "household": T["household"][T["household"]["household_id"].isin(keep)].reset_index(drop=True)}
    for g in E[1:]:
        cut[g] = T[g][T[g][f"{g}_id"].isin(set(p[f"person_{g}_id"]))].reset_index(drop=True)
    sim = Microsimulation(dataset=USSingleYearDataset(**cut, time_period=Y))
    have = sim.tax_benefit_system.variables

    def get(name):
        x = sim.calculate(name, Y)
        x = getattr(x, "values", x)
        return np.asarray(x.decode_to_str() if hasattr(x, "decode_to_str") else x)

    u = pd.DataFrame({"unit": get("tax_unit_id").astype(np.int64), **{c: get(c).astype(float) for c in UNIT if c in have}})
    u["status"] = get("filing_status").astype(str)
    q = pd.DataFrame({"person_id": get("person_id").astype(np.int64), **{c: get(c).astype(float) for c in SELF if c in have}, "engine child": get("ctc_child_individual_maximum").astype(float), "engine other": get("ctc_adult_individual_maximum").astype(float), "engine dep": get("is_tax_unit_dependent").astype(float)})
    raw = p.set_index("person_id").reindex(q["person_id"])
    for c in ("person_tax_unit_id", "person_household_id", "age", "source_year"):
        q[c] = raw[c].to_numpy()
    for c in ("tax_unit_role_input", "ssn_card_type", "immigration_status_str"):
        q[c] = word(raw[c])
    q["related"] = raw["is_related_to_head_or_spouse"].to_numpy(bool)
    for c in ("CTC_CRD", "ACTC_CRD", "PRCITSHP", "A_AGE"):
        q[c] = pd.to_numeric(raw[c], errors="coerce").fillna(-1).to_numpy(float) if c in raw else -1.0
    units.append(u), people.append(q)
    note["missing"] = [c for c in UNIT + SELF if c not in have]
    del sim
    gc.collect()
    print("block", len(units), flush=True)
u, q = pd.concat(units, ignore_index=True), pd.concat(people, ignore_index=True)

# Who counts, from the file's own columns.
role = q["tax_unit_role_input"]
dep = role.str.contains("DEPENDENT")
own = role.str.contains("HEAD") | role.str.contains("SPOUSE")
number = q["ssn_card_type"].isin(["CITIZEN", "NON_CITIZEN_VALID_EAD"])
child = dep & (q["age"] < 17) & number & q["related"]
other = dep & ~child
at = pd.Series(np.arange(len(u)), index=u["unit"]).reindex(q["person_tax_unit_id"]).to_numpy()
add = lambda x: np.bincount(at, weights=np.asarray(x, dtype=float), minlength=len(u))
free = ~(u["head_or_spouse_is_dependent_elsewhere"] > 0)
u["kids"], u["others"] = add(child) * free, add(other) * free
u["young"] = add(q["age"] < 17)
u["deps"] = add(dep)
u["home"] = q.drop_duplicates("person_tax_unit_id").set_index("person_tax_unit_id")["person_household_id"].reindex(u["unit"]).to_numpy()

# Schedule 8812 for 2024.
joint = u["status"].eq("JOINT")
line8 = 2000 * u["kids"] + 500 * u["others"]
over = np.maximum(u["agi_plus_section_911_931_933_exclusions"] - np.where(joint, 400000, 200000), 0)
line12 = np.maximum(line8 - 50 * np.ceil(over / 1000), 0)
limit = np.maximum(u["income_tax_before_credits"] - sum(u[c] for c in BEFORE if c in u), 0)
barred = u["refundable_ctc_barred_by_section_911_exclusion"] > 0
limit = np.maximum(limit - np.where((u["kids"] > 0) & ~barred, u["residential_clean_energy_credit"], 0), 0)
line14 = np.minimum(line12, limit)
line17 = np.minimum(line12 - line14, 1700 * u["kids"])
wage = add(q["irs_employment_income"] * own) if "irs_employment_income" in q else add(q["employment_income"] * own)
business, half = add(q["taxable_self_employment_income"] * own), add(q["self_employment_tax_ald_person"] * own)
u["earned mine"] = np.maximum(wage + add(q["self_employment_income"] * own) - half, 0)
line20 = 0.15 * np.maximum(u["actc_earned_income"] - 2500, 0)
line25 = np.maximum(u["ctc_social_security_tax"] - u["eitc"], 0)
line27 = np.minimum(line17, np.where(u["kids"] >= 3, np.maximum(line20, line25), line20)) * ~barred
u["payroll mine"] = add((q["employee_social_security_tax"] + q["employee_medicare_tax"] + q["self_employment_tax_ald_person"]) * own)
u["m8"], u["m12"], u["m14"], u["m27"], u["limit mine"] = line8, line12, line14, line27, limit
u["e14"] = np.minimum(u["ctc"], u["ctc_limiting_tax_liability"])

# Income tax from the 2024 rate table, for units without income taxed at special rates.
CUTS = {"SINGLE": (11600, 47150, 100525, 191950, 243725, 609350), "JOINT": (23200, 94300, 201050, 383900, 487450, 731200), "HEAD_OF_HOUSEHOLD": (16550, 63100, 100500, 191950, 243700, 609350), "SEPARATE": (11600, 47150, 100525, 191950, 243725, 365600), "SURVIVING_SPOUSE": (23200, 94300, 201050, 383900, 487450, 731200)}
STEP = (0.10, 0.02, 0.10, 0.02, 0.08, 0.03, 0.02)
base = u["taxable_income"].to_numpy()
table = np.zeros(len(u))
for s, cuts in CUTS.items():
    m = u["status"].eq(s).to_numpy()
    for lo, r in zip((0,) + cuts, STEP, strict=True):
        table[m] += r * np.maximum(base[m] - lo, 0)
u["table tax"] = table
special = add((q["long_term_capital_gains"].abs() + q["qualified_dividend_income"].abs()))
u["plain"] = (special == 0) & (u["alternative_minimum_tax"] == 0)

with np.load(npz, allow_pickle=True) as z:
    ids = z["household_id"] if "household_id" in z.files else T["household"]["household_id"].to_numpy()
    w = pd.DataFrame({"public": z["household_weight"].astype(float), "start": z["initial_household_weight"].astype(float)}, index=ids)
W = {k: w[k].reindex(u["home"]).to_numpy() for k in w}
V = {k: w[k].reindex(q["person_household_id"]).to_numpy() for k in w}
differ = lambda a, b: {"rows over $1": int(((a - b).abs() > 1).sum()), "largest": float((a - b).abs().max()), "public $bn": [float((a * W["public"]).sum() / 1e9), float((b * W["public"]).sum() / 1e9)]}
note["child mine against engine"] = [int((child != (q["engine child"] > 0)).sum()), int((other != (q["engine other"] > 0)).sum()), int((dep != (q["engine dep"] > 0)).sum())]
note["lines"] = {"14": differ(u["m14"], u["e14"]), "27": differ(u["m27"], u["refundable_ctc"]), "limit": differ(u["limit mine"], u["ctc_limiting_tax_liability"]), "earned": differ(u["earned mine"], u["actc_earned_income"]), "payroll": differ(u["payroll mine"], u["ctc_social_security_tax"])}
pl = u[u["plain"]]
note["tax table"] = {"units": len(pl), "over $1": int(((pl["table tax"] - pl["income_tax_before_credits"]).abs() > 1).sum()), "sums": [float((pl["table tax"] * W["public"][u["plain"]]).sum() / 1e9), float((pl["income_tax_before_credits"] * W["public"][u["plain"]]).sum() / 1e9)]}
filer = (u["tax_unit_is_filer"] > 0).to_numpy()
note["totals"] = {k: {"14": float((u["m14"] * W[k]).sum()), "27": float((u["m27"] * W[k]).sum()), "8 f": float((u["m8"] * W[k])[filer].sum()), "12 f": float((u["m12"] * W[k])[filer].sum()), "kids f": float((u["kids"] * W[k])[filer].sum()), "others f": float((u["others"] * W[k])[filer].sum()), "young": float((V[k] * (q["age"] < 17)).sum()), "deps f": float((u["deps"] * W[k])[filer].sum())} for k in W}
note["before"] = {c: float((u[c] * W["public"]).sum() / 1e9) for c in BEFORE + ("residential_clean_energy_credit", "income_tax_before_credits") if c in u}
note["ages"] = {k: {int(y): float(V[k][(q["age"].astype(int) == y).to_numpy()].sum()) for y in range(0, 26)} for k in V}
asec = q["CTC_CRD"] >= 0
note["census model on the file"] = {k: [float((q["CTC_CRD"].clip(lower=0) * V[k]).sum() / 1e9), float((q["ACTC_CRD"].clip(lower=0) * V[k]).sum() / 1e9), float((V[k] * asec).sum())] for k in V}
json.dump(note, open(f"{out}/mine.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in note.items() if k != "columns"}, default=str), flush=True)
STAT = {s: i for i, s in enumerate(CUTS)}
flags = u["tax_unit_is_required_to_file"].gt(0) + 2 * u["tax_unit_is_filer"].gt(0) + 4 * u["plain"]
np.savez_compressed(f"{out}/mine-units.npz", home=pd.Series(np.arange(len(w)), index=w.index).reindex(u["home"]).to_numpy(np.int32), homes=w.index.to_numpy(), status=u["status"].map(STAT).fillna(9).to_numpy(np.int8), flags=flags.to_numpy(np.int8), **{c: np.rint(u[c]).to_numpy(np.int32) for c in ("adjusted_gross_income", "limit mine", "actc_earned_income", "m14", "m27", "eitc", "ctc_social_security_tax")}, **{c: u[c].to_numpy(np.int8) for c in ("kids", "others", "young", "deps")}, public=w["public"].to_numpy(np.float32), start=w["start"].to_numpy(np.float32))
few = q["age"] < 26
np.savez_compressed(f"{out}/mine-people.npz", unit=at[few.to_numpy()].astype(np.int32), age=q["age"][few].to_numpy(np.int8), dep=dep[few].to_numpy(), child=child[few].to_numpy(), related=q["related"][few].to_numpy(), citizen=q["immigration_status_str"][few].eq("CITIZEN").to_numpy(), number=number[few].to_numpy(), green=q["immigration_status_str"][few].eq("LEGAL_PERMANENT_RESIDENT").to_numpy(), prcit=q["PRCITSHP"][few].to_numpy(np.int8))

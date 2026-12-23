"""Every formula variable at 2024, three ways, on synthetic households.

full:  the engine's own projection of the dataset (2024 to 2026)
cut:   the same dataset stopped at 2024, as Microcosm's builds hold it
batch: the cut dataset in two household batches, split so that every state is in both

full != cut   -> a formula reads a later year's data (the assumption behind us_dataset_through)
cut != batch  -> a formula depends on households outside its batch (the assumption behind household batches)
Usage: core_all.py OUT.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from microcosm.frame.adapters.engine_release import release_engine_simulation
from microcosm.frame.adapters.policyengine_us import us_dataset_through
from policyengine_us import Microsimulation
from policyengine_us.data import USSingleYearDataset, extend_single_year_dataset

OUT = Path(sys.argv[1])
T0 = time.time()
SYSTEM = Microsimulation.default_tax_benefit_system_instance
STATES = [1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 53, 54, 55, 56]
SHAPES = {
    "parent": [dict(age=30, is_female=True, employment_income_before_lsr=24_000.0, weekly_hours_worked_before_lsr=40.0), dict(age=3), dict(age=7)],
    "retired": [dict(age=71, social_security_retirement=26_000.0, taxable_interest_income=3_000.0, taxable_private_pension_income=18_000.0), dict(age=69, is_female=True, social_security_retirement=12_000.0)],
    "couple": [
        dict(age=45, employment_income_before_lsr=210_000.0, weekly_hours_worked_before_lsr=45.0, taxable_interest_income=4_000.0, qualified_dividend_income=6_000.0, long_term_capital_gains_before_response=20_000.0, charitable_cash_donations=9_000.0, real_estate_taxes=11_000.0),
        dict(age=44, is_female=True, self_employment_income_before_lsr=60_000.0, weekly_hours_worked_before_lsr=30.0),
        dict(age=15),
    ],
    "poor": [dict(age=26, is_female=True, employment_income_before_lsr=9_000.0, weekly_hours_worked_before_lsr=20.0, unemployment_compensation=1_500.0), dict(age=1), dict(age=52, is_disabled=True, social_security_disability=7_000.0)],
}
BATCH = {"parent": 0, "retired": 0, "couple": 1, "poor": 1}
fields = sorted({k for m in SHAPES.values() for p in m for k in p if k != "age"})
dropped = [f for f in fields if f not in SYSTEM.variables]
fields = [f for f in fields if f in SYSTEM.variables]
flags = {f for f in fields if SYSTEM.variables[f].value_type is bool}
people, households, spm, batch_of = [], [], [], {}
pid = index = 0
for shape, members in SHAPES.items():
    for state in STATES:
        index += 1
        batch_of[index] = BATCH[shape]
        for p in members:
            pid += 1
            alone = p["age"] < 18 or p is members[-1] and shape == "poor"
            people.append(dict(person_id=pid, person_household_id=index, person_tax_unit_id=index * 10, person_spm_unit_id=index * 100, person_family_id=index * 1000, person_marital_unit_id=100_000_000 + pid if alone else index * 10_000, age=p["age"], **{f: p.get(f, False if f in flags else 0.0) for f in fields}))
        households.append(dict(household_id=index, state_fips=state, county_fips={2: "02020", 9: "09110"}.get(state, f"{state:02d}001"), household_weight=1000.0 + index))
        spm.append(dict(spm_unit_id=index * 100, spm_unit_pre_subsidy_childcare_expenses=9_600.0 if shape in ("parent", "poor") else 0.0))
person = pd.DataFrame(people)
TABLES = dict(person=person, household=pd.DataFrame(households), spm_unit=pd.DataFrame(spm), tax_unit=pd.DataFrame({"tax_unit_id": sorted(person.person_tax_unit_id.unique())}), family=pd.DataFrame({"family_id": sorted(person.person_family_id.unique())}), marital_unit=pd.DataFrame({"marital_unit_id": sorted(person.person_marital_unit_id.unique())}))
BATCHES = {e: np.array([batch_of[h] for h in (t.person_household_id if e == "person" else t.household_id if e == "household" else person.drop_duplicates(f"person_{e}_id").set_index(f"person_{e}_id").person_household_id.loc[t[f"{e}_id"]])]) for e, t in TABLES.items()}


def subset(which):
    return {e: t[BATCHES[e] == which].reset_index(drop=True) for e, t in TABLES.items()}


def dataset(tables):
    return USSingleYearDataset(**{k: v.copy() for k, v in tables.items()}, time_period=2024)


JOBS = []
for name in sorted(SYSTEM.variables):
    v = SYSTEM.variables[name]
    if v.is_input_variable():
        continue
    unit = str(v.definition_period)
    JOBS += [(name, 2024)] if unit in ("year", "eternity") else [(name, "2024-01"), (name, "2024-12")] if unit == "month" else []
RESULT = {"formula_variables": len({n for n, _ in JOBS}), "calculations": len(JOBS), "households": len(households), "dropped_inputs": dropped, "arms": {}}
print(json.dumps(RESULT), flush=True)


def run(simulation, label):
    values, errors, started = {}, {}, time.time()
    for i, (name, period) in enumerate(JOBS):
        try:
            values[name, period] = np.array(np.asarray(simulation.calculate(name, period)))
        except Exception as error:  # noqa: BLE001
            errors[f"{name}@{period}"] = f"{type(error).__name__}: {error}"[:160]
        if i % 1500 == 0:
            print(f"[{time.time() - T0:.0f}s] {label} {i}/{len(JOBS)} errors {len(errors)}", flush=True)
    RESULT["arms"][label] = {"calculated": len(values), "errors": len(errors), "seconds": round(time.time() - started)}
    release_engine_simulation(simulation)
    return values, errors


def compare(a, b, label):
    (va, ea), (vb, eb) = a, b
    rows, worst = {}, 0.0
    for key in va.keys() & vb.keys():
        x, y = va[key], vb[key]
        if x.shape != y.shape:
            rows[f"{key[0]}@{key[1]}"] = [str(x.shape), str(y.shape)]
        elif x.dtype.kind in "OUSb" or y.dtype.kind in "OUSb":
            n = int((x.astype(str) != y.astype(str)).sum())
            if n:
                rows[f"{key[0]}@{key[1]}"] = [n, "not numeric"]
        else:
            x, y = x.astype(np.float64), y.astype(np.float64)
            gap = np.where((x == y) | (np.isnan(x) & np.isnan(y)), 0.0, np.abs(x - y))
            gap = np.where(np.isnan(gap), np.inf, gap)
            far = gap > 1e-6 * np.maximum(1.0, np.abs(x))
            if far.any():
                rows[f"{key[0]}@{key[1]}"] = [int(far.sum()), float(gap.max())]
            else:
                worst = max(worst, float(gap.max(initial=0.0)))
    RESULT[label] = {"compared": len(va.keys() & vb.keys()), "different": dict(sorted(rows.items())), "largest_gap_within_tolerance": worst, "error_only_in_one": sorted(set(ea) ^ set(eb))[:200]}
    print(f"[{time.time() - T0:.0f}s] {label}: {len(rows)} differ of {RESULT[label]['compared']}; errors in one arm only {len(set(ea) ^ set(eb))}", sorted(rows)[:60], flush=True)
    OUT.write_text(json.dumps(RESULT, indent=1))


cut = run(Microsimulation(dataset=us_dataset_through(dataset(TABLES), 2024)), "cut")
full = run(Microsimulation(dataset=extend_single_year_dataset(dataset(TABLES), end_year=2026)), "full")
compare(full, cut, "full_vs_cut")
del full
parts = [run(Microsimulation(dataset=us_dataset_through(dataset(subset(w)), 2024)), f"batch{w}") for w in (0, 1)]
joined, errors = {}, {**parts[0][1], **parts[1][1]}
for key in parts[0][0].keys() & parts[1][0].keys():
    a, b = parts[0][0][key], parts[1][0][key]
    where = BATCHES[SYSTEM.variables[key[0]].entity.key]
    if len(a) != (where == 0).sum() or len(b) != (where == 1).sum():
        errors[f"{key[0]}@{key[1]}"] = f"lengths {len(a)}, {len(b)}"
        continue
    out = np.empty(len(where), dtype=object if a.dtype.kind in "OUS" else np.result_type(a, b))
    out[where == 0], out[where == 1] = a, b
    joined[key] = out
compare(cut, (joined, errors), "cut_vs_batches")
RESULT["errors_cut"] = cut[1]
RESULT["complete"] = True
OUT.write_text(json.dumps(RESULT, indent=1))
print(f"done in {time.time() - T0:.0f}s", flush=True)

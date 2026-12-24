"""Time one block of 2,000 households on the installed engine. usage: run.py <blocks> <block>. Prints times only."""
import gc, resource, sys, time
from importlib.metadata import version
t0 = time.perf_counter()
import pandas as pd
from policyengine_us import Microsimulation
from policyengine_us.data.dataset_schema import USSingleYearDataset
load = time.perf_counter() - t0; d = f"{sys.argv[1]}/{sys.argv[2]}"
tables = {e: pd.read_parquet(f"{d}/{e}.parquet").reset_index(drop=True) for e in ("person", "household", "tax_unit", "spm_unit", "family", "marital_unit")}
NAMES = "adjusted_gross_income income_tax_before_credits income_tax state_income_tax eitc refundable_ctc non_refundable_ctc employee_payroll_tax taxable_social_security qualified_business_income_deduction salt_deduction aca_ptc snap ssi tanf medicaid_enrolled medicaid chip_enrolled chip wic free_school_meals head_start early_head_start spm_unit_net_income household_net_income".split()
for turn in range(2):
    t = time.perf_counter(); sim = Microsimulation(dataset=USSingleYearDataset(**tables, time_period=2024)); built = time.perf_counter() - t; each = {}
    for n in NAMES:
        if n not in sim.tax_benefit_system.variables: each[n] = None; continue
        s = time.perf_counter(); sim.calculate(n, 2024); each[n] = time.perf_counter() - s
    total = sum(v for v in each.values() if v)
    print(f"RESULT us {version('policyengine-us')} core {version('policyengine-core')} block {sys.argv[2]} turn {turn}: import {load:.0f} s, simulation {built:.1f} s, calculations {total:.1f} s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB")
    print("RESULT   slowest", ", ".join(f"{k} {v:.1f}" for k, v in sorted(((k, v) for k, v in each.items() if v), key=lambda x: -x[1])[:8]), "| not there:", [k for k, v in each.items() if v is None])
    del sim; gc.collect()

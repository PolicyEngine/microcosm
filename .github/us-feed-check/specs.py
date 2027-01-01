"""specs_both.py plus, where the compile has the option, the national list with the IRS income classes and the coverage gate on both. usage: specs_both_classes.py FEED COUNTY_FACTS OUT"""
import inspect, pathlib, sys
exec(compile((pathlib.Path(__file__).parent / "specs_base.py").read_text(), "specs_base", "exec"))
from microcosm.build.gates import target_profile_coverage_gate as gate
from microcosm.build.us_runtime import fiscal_targets as ft
OPTION = "national_agi_class_targets"
def compiled(aged, **option):
    got = national(facts, target_period=2024, congressional_district_vintage_crosswalk=load(path()), age_targets=aged, allow_unaged_dollar_targets=not aged, student_loan_targets=True, attainment_targets=True, **option)
    return list((got[0] if isinstance(got, tuple) else got).specs)
def say(r): return f'coverage passed {r.passed}' + ''.join('\n     ' + f for f in r.failures[:25])
for aged in (True, False):
    off = compiled(aged); r = gate(off, ft.US_FISCAL_TARGET_COVERAGE_REQUIREMENTS); print(f"aged {aged}: {len(off)} rows; ", say(r), flush=True)
    if OPTION in inspect.signature(national).parameters:
        on = compiled(aged, **{OPTION: True}); names = {s.name for s in off}; new = [s for s in on if s.name not in names]
        r = gate(on, (*ft.US_FISCAL_TARGET_COVERAGE_REQUIREMENTS, *ft.national_agi_class_requirements())); print(f"aged {aged}, classes on: {len(on)} rows, {len(new)} new; ", say(r), "| shared rows equal and in order", [s for s in on if s.name in names] == off, flush=True)
        for s in new: print("  ", s.name, f"{s.value:,.0f}", s.metadata.get("source_period"), s.metadata.get("cross_grain_control"))

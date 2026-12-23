"""counter_cases.py with an aggregate that runs only where it is asked for (household_income_decile), and each case run twice:
as written, and with the count taken away before the check, to see which refusals depend on it.
Usage: counter_cases_2.py core_all.py OUT.json   (2.247.2, fix applied)"""
import json, sys
from types import SimpleNamespace
from pathlib import Path
import numpy as np
source = Path(sys.argv[1]).read_text().split("JOBS = []")[0].replace("OUT = Path(sys.argv[1])", "OUT = None")
exec(compile(source, "core_all_tables", "exec"))
from microcosm.build.us_runtime import household_batches as hb
from microcosm.data.us_engine_variables import POPULATION_AGGREGATE_VARIABLES as AGGREGATES, engine_known_periods
from policyengine_core.periods import period as to_period
from policyengine_us.tools import period_branch as pb
YEAR, A = to_period(2024), "household_income_decile"
FLAG = "takes_up_snap_if_eligible"
people = lambda s, v: np.full(s.populations[s.tax_benefit_system.variables[FLAG].entity.key].count, v, dtype=bool)
result = {}
def emptied(s): return "tax_benefit_system" not in vars(s)
def case(label, work, blind=False):
    s = Microsimulation(dataset=us_dataset_through(dataset(TABLES), 2024)); row = result[label] = {}
    try:
        with hb.checked_batch_engine(s, refuse_population_aggregates=True, batch=1, batches=2, work="check", remedy="none"):
            work(s, row)
            row["emptied"] = sorted(b.branch_name for b in s._target_materialization_branches if emptied(b))
            row["records"] = [{k: r[k] for k in ("period", "branch", "parent_branches", "calculations", "formula_runs")} for r in s._target_materialization_counts.to_dict()["formulas"] if r["variable"] == A]
            if blind: s._target_materialization_counts = SimpleNamespace(to_dict=lambda: {"formulas": []})
        row["check"] = "passed"
    except Exception as error: row["check"] = f"{type(error).__name__}: {error}"[:260]
    json.dump(result, open(sys.argv[2], "w"), indent=1, default=str); print(label, row, flush=True)
def one_branch(s, row):
    with pb.temporary_override_branch(s, "outer", YEAR, {}) as b: b.calculate(A, 2024)
def nested(s, row):
    with pb.temporary_override_branch(s, "outer", YEAR, {}) as b:
        with pb.temporary_override_branch(b, "inner", YEAR, {}) as c: c.calculate(A, 2024)
def nested_twice(s, row):
    with pb.temporary_override_branch(s, "outer", YEAR, {}) as b:
        with pb.temporary_override_branch(b, "inner", YEAR, {}) as c:
            with pb.temporary_override_branch(c, "innermost", YEAR, {}) as d: d.calculate(A, 2024)
def replaced(s, row):
    # get_override_branch drops the first "kept" branch when the input differs and makes another under its name.
    with pb.temporary_override_branch(s, "outer", YEAR, {}) as b:
        first = pb.get_override_branch(b, "kept", YEAR, {FLAG: people(b, True)}); first.calculate(A, 2024)
        second = pb.get_override_branch(b, "kept", YEAR, {FLAG: people(b, False)}); second.calculate("age", 2024)
        row["replaced"] = first is not second
def cloned_system(s, row):
    with pb.open_temporarily(s, "own_rules", lambda: s.get_branch("own_rules", clone_system=True)) as b: b.calculate(A, 2024)
def raises_after(s, row):
    # The aggregate runs, then the formula that asked for it fails and the caller carries on.
    try:
        with pb.temporary_override_branch(s, "outer", YEAR, {}) as b:
            b.calculate(A, 2024); raise ZeroDivisionError("on purpose")
    except ZeroDivisionError: row["caught"] = True
def the_formula_raises(s, row):
    # The aggregate's own formula fails after it has started, and the caller carries on.
    def boom(population, period, parameters): raise ZeroDivisionError("on purpose")
    with pb.open_temporarily(s, "own_rules", lambda: s.get_branch("own_rules", clone_system=True)) as b:
        v = b.tax_benefit_system.variables[A].clone(); v.formulas = type(v.formulas)({k: boom for k in v.formulas}); b.tax_benefit_system.variables[A] = v
        try: b.calculate(A, 2024)
        except ZeroDivisionError: row["caught"] = True
def supplied_and_read(s, row):
    with pb.temporary_override_branch(s, "outer", YEAR, {A: np.ones(s.populations["household"].count)}) as b: row["read"] = float(np.asarray(b.calculate(A, 2024)).sum())
def supplied_not_read(s, row):
    with pb.temporary_override_branch(s, "outer", YEAR, {A: np.ones(s.populations["household"].count)}) as b: b.calculate("age", 2024)
def none(s, row):
    with pb.temporary_override_branch(s, "outer", YEAR, {}) as b: b.calculate("is_medicaid_eligible", 2024)
for f in (one_branch, nested, nested_twice, replaced, cloned_system, raises_after, the_formula_raises, supplied_and_read, supplied_not_read, none): case(f.__name__, f); case(f.__name__ + " | count taken away", f, blind=True)
print("complete")

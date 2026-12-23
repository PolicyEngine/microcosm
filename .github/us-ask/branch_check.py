"""Does Microcosm's batch check survive branches that policyengine-us empties?

Usage: branch_check.py PATH_TO_core_all.py OUT.json   (run in the 2.247.2 environment, and in the 2.239.23 one)
Synthetic households only (the tables core_all.py builds). Writes OUT.json.
"""
import json
import sys
import time
import traceback
from pathlib import Path

source = Path(sys.argv[1]).read_text().split("JOBS = []")[0].replace("OUT = Path(sys.argv[1])", "OUT = None")
exec(compile(source, "core_all_tables", "exec"))  # TABLES, dataset, subset, SYSTEM, us_dataset_through, Microsimulation

from microcosm.build.us_runtime import household_batches as hb
from microcosm.data.us_engine_variables import POPULATION_AGGREGATE_VARIABLES as AGGREGATES
from microcosm.data.us_engine_variables import engine_known_periods

OUT = Path(sys.argv[2])
WANTED = ["is_medicaid_eligible", "medicaid_enrolled", "ssi", "snap", "tanf", "aca_ptc", "income_tax", "state_income_tax", "ny_itemizes", "va_claims_eitc_or_low_income_credit", "mo_tanf", "ssi_state_supplement", "social_security"]
WANTED = [v for v in WANTED if v in SYSTEM.variables]
result = {"variables": WANTED}


def save():
    OUT.write_text(json.dumps(result, indent=1, default=str))


def engine():
    return Microsimulation(dataset=us_dataset_through(dataset(TABLES), 2024))


def emptied(simulation):
    return "tax_benefit_system" not in vars(simulation)


# 1. The check as it stands.
simulation = engine()
try:
    with hb.checked_batch_engine(simulation, refuse_population_aggregates=True, batch=1, batches=2, work="check", remedy="none"):
        for name in WANTED:
            simulation.calculate(name, 2024)
        kept = simulation._target_materialization_branches
        result["branches_kept"] = len(kept)
        result["branches_emptied"] = sorted({b.branch_name for b in kept if emptied(b)})
        result["branches_not_emptied"] = sorted({b.branch_name for b in kept if not emptied(b)})
        result["still_in_branches"] = sorted(simulation.branches)
    result["check_as_it_stands"] = "passed"
except Exception as error:  # noqa: BLE001
    result["check_as_it_stands"] = f"{type(error).__name__}: {error}"[:400]
    result["traceback"] = traceback.format_exc()[-3000:]
save()

# 2. What core's own counter says each branch computed, and what it costs.
if hasattr(Microsimulation, "count_calculations"):
    for label, counted in (("plain", False), ("counted", True), ("plain_again", False), ("counted_again", True)):
        simulation = engine()
        started = time.perf_counter()
        if counted:
            with simulation.count_calculations() as counts:
                for name in WANTED:
                    simulation.calculate(name, 2024)
            formulas = counts.to_dict()["formulas"]
            result["counter_records"] = len(formulas)
            result["aggregates_in_the_wanted_run"] = [r for r in formulas if r["variable"] in AGGREGATES]
        else:
            for name in WANTED:
                simulation.calculate(name, 2024)
        result[f"seconds_{label}"] = round(time.perf_counter() - started, 2)
        hb.release_engine_simulation(simulation)
        save()

    # 3. A control: an aggregate computed only in a branch that is then dropped.
    simulation = engine()
    with simulation.count_calculations() as counts:
        with hb.record_engine_branches(simulation):
            try:
                from policyengine_us.tools.period_branch import temporary_override_branch
                from policyengine_core.periods import period as to_period

                year = to_period(2024)
                with temporary_override_branch(simulation, "probe", year, {}) as branch:
                    branch.calculate("medicaid_cost", 2024)
                result["control_emptied"] = emptied(branch)
            except ImportError as error:
                result["control_emptied"] = f"no such helper: {error}"
                branch = simulation.get_branch("probe")
                branch.calculate("medicaid_cost", 2024)
                del simulation.branches["probe"]
            try:
                result["control_check_as_it_stands"] = sorted(engine_known_periods(simulation, AGGREGATES))
            except Exception as error:  # noqa: BLE001
                result["control_check_as_it_stands"] = f"{type(error).__name__}: {error}"[:300]
    result["control_counter"] = [{k: r[k] for k in ("variable", "period", "branch", "formula_runs")} for r in counts.to_dict()["formulas"] if r["variable"] in AGGREGATES]
    hb.release_engine_simulation(simulation)
result["complete"] = True
save()
print(json.dumps(result, indent=1, default=str)[:6000])

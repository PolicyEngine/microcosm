"""With fix-12747.diff applied, does the batch check pass, refuse and cost what it should on the real engine?

Usage: branch_fix_check.py PATH_TO_core_all.py PATH_TO_scoring_vars.json OUT.json   (both environments)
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

SCORED = [v for v in json.load(open(sys.argv[2])) if v in SYSTEM.variables]
STAGES = [v for v in ("is_medicaid_eligible", "is_chip_eligible", "is_ssi_eligible", "uncapped_ssi", "is_snap_eligible", "is_wic_eligible", "is_medicare_eligible", "household_state_income_tax", "ny_itemizes", "mo_tanf", "il_smib_eligible", "co_adult_financial_medicaid_enrolled", "marginal_tax_rate") if v in SYSTEM.variables]
READERS = ("income_elasticity_lsr", "medicaid_slcsp_relative_cost_index", "medicaid_slcsp_state_denominator", "relative_capital_gains_mtr_change", "relative_income_change", "relative_wage_change", "substitution_elasticity_lsr")
OUT = Path(sys.argv[3])
result = {"scored": len(SCORED), "stages": STAGES, "errors": {}}


def save():
    OUT.write_text(json.dumps(result, indent=1, default=str))


def engine(**more):
    return Microsimulation(dataset=us_dataset_through(dataset(TABLES), 2024), **more)


def emptied(simulation):
    return "tax_benefit_system" not in vars(simulation)


def compute(simulation, names):
    for name in names:
        try:
            unit = str(SYSTEM.variables[name].definition_period)
            simulation.calculate(name, "2024-12" if unit == "month" else 2024)
        except Exception as error:  # noqa: BLE001
            result["errors"][name] = f"{type(error).__name__}: {error}"[:200]


def watched_counts(simulation, names):
    counts = getattr(simulation, "_target_materialization_counts", None)
    if counts is None:
        return "no count"
    return [{k: r[k] for k in ("variable", "period", "branch", "parent_branches", "calculations", "formula_runs")} for r in counts.to_dict()["formulas"] if r["variable"] in names]


def checked(label, simulation, work):
    started = time.perf_counter()
    row = result[label] = {}
    try:
        with hb.checked_batch_engine(simulation, refuse_population_aggregates=True, batch=1, batches=2, work="check", remedy="none"):
            work(simulation)
            row["seconds"] = round(time.perf_counter() - started, 2)
            kept = simulation._target_materialization_branches
            row["kept"], row["emptied"] = len(kept), sorted({b.branch_name for b in kept if emptied(b)})
            row["watched"] = watched_counts(simulation, set(AGGREGATES) | set(READERS))
        row["check"] = "passed"
    except Exception as error:  # noqa: BLE001
        row["check"] = f"{type(error).__name__}: {error}"[:500]
        if not isinstance(error, ValueError):
            row["traceback"] = traceback.format_exc()[-2500:]
    row["left_over"] = [k for k in vars(simulation) if k.startswith("_target_materialization") or k == "get_branch"]
    save()


# 1. The amounts calibration and its checks use, then the input stages' variables.
checked("scored", engine(), lambda s: compute(s, SCORED))
checked("stages", engine(), lambda s: compute(s, STAGES))
# 2. The same amounts without any recorder, for the time.
simulation = engine()
started = time.perf_counter()
compute(simulation, SCORED)
result["scored_seconds_without_the_recorder"] = round(time.perf_counter() - started, 2)
hb.release_engine_simulation(simulation)
save()
# 3. A reform engine as the JCT passes build it: the reform's system alone.
system = SYSTEM.clone()
system.neutralize_variable("salt_deduction")
row = result["reform"] = {}
try:
    simulation = engine(tax_benefit_system=system)
    with hb.record_engine_branches(simulation):
        simulation.calculate("income_tax", 2024)
        row["aggregates"] = sorted(engine_known_periods(simulation, AGGREGATES))
        row["baseline_readers"] = sorted(engine_known_periods(simulation, READERS))
        row["watched"] = watched_counts(simulation, set(AGGREGATES) | set(READERS))
    hb.release_engine_simulation(simulation)
except Exception as error:  # noqa: BLE001
    row["error"] = f"{type(error).__name__}: {error}"[:500]
    row["traceback"] = traceback.format_exc()[-2500:]
save()


# 4. Controls: an aggregate computed on the main engine, and one computed only in a temporary branch.
def in_a_branch(simulation):
    from policyengine_core.periods import period as to_period

    try:
        from policyengine_us.tools.period_branch import temporary_override_branch
    except ImportError:
        branch = simulation.get_branch("probe")
        branch.calculate("medicaid_cost", 2024)
        del simulation.branches["probe"]
        return
    with temporary_override_branch(simulation, "probe", to_period(2024), {}) as branch:
        branch.calculate("medicaid_cost", 2024)


checked("control_main_engine", engine(), lambda s: s.calculate("medicaid_cost", 2024))
checked("control_branch", engine(), in_a_branch)
result["complete"] = True
save()
print(json.dumps(result, indent=1, default=str)[:9000])

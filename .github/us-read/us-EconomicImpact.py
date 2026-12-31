# Compose decile impacts, program totals, and inequality from policyengine.outputs.
import policyengine as pe
from policyengine.core import Simulation
from policyengine.outputs import (
    Inequality,
    ProgramStatistics,
    calculate_decile_impacts,
)

year = 2026
datasets = pe.us.ensure_datasets(
    years=[year],
    data_folder="./data",
)
dataset = next(iter(datasets.values()))

baseline = Simulation(dataset=dataset, tax_benefit_model_version=pe.us.model)
reformed = Simulation(
    dataset=dataset,
    tax_benefit_model_version=pe.us.model,
    policy={"gov.irs.deductions.standard.amount.SINGLE": 30950},
)

# Decile impacts (baseline vs. reform).
deciles = calculate_decile_impacts(
    baseline_simulation=baseline,
    reform_simulation=reformed,
    income_variable="household_net_income",
)
decile_df = deciles.dataframe[
    ["decile", "baseline_mean", "reform_mean", "absolute_change"]
]
print(decile_df.to_string(index=False))

# Program-by-program stats for programs in the default output set.
programs = []
for name, entity, is_tax in [
    ("income_tax", "tax_unit", True),
    ("employee_payroll_tax", "tax_unit", True),
    ("snap", "spm_unit", False),
    ("eitc", "tax_unit", False),
    ("ctc", "tax_unit", False),
]:
    stats = ProgramStatistics(
        baseline_simulation=baseline,
        reform_simulation=reformed,
        program_name=name,
        entity=entity,
        is_tax=is_tax,
    )
    stats.run()
    programs.append({
        "program_name": name,
        "change": stats.change,
    })

import pandas as pd
print(pd.DataFrame(programs).to_string(index=False))

# Inequality on each side.
baseline_gini = Inequality(simulation=baseline, income_variable="household_net_income", entity="household")
reform_gini = Inequality(simulation=reformed, income_variable="household_net_income", entity="household")
baseline_gini.run()
reform_gini.run()
print(f"baseline Gini: {baseline_gini.gini:.4f}, reform Gini: {reform_gini.gini:.4f}")

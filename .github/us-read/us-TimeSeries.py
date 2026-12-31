import policyengine as pe
from policyengine.core import Simulation
from policyengine.outputs import ChangeAggregate, ChangeAggregateType

# Effect of a reform on household net income in each of ten years.
years = list(range(2026, 2036))
datasets = pe.us.ensure_datasets(
    years=years,
    data_folder="./data",
)
reform = {"gov.irs.deductions.standard.amount.SINGLE": 30950}

datasets_by_year = {dataset.year: dataset for dataset in datasets.values()}
missing_years = [year for year in years if year not in datasets_by_year]
if missing_years:
    raise ValueError(f"Missing datasets for requested years: {missing_years}")

annual_changes = []
for year in years:
    dataset = datasets_by_year[year]
    baseline = Simulation(dataset=dataset, tax_benefit_model_version=pe.us.model)
    reformed = Simulation(
        dataset=dataset,
        tax_benefit_model_version=pe.us.model,
        policy=reform,
    )
    baseline.ensure()
    reformed.ensure()

    income_change = ChangeAggregate(
        baseline_simulation=baseline,
        reform_simulation=reformed,
        variable="household_net_income",
        aggregate_type=ChangeAggregateType.SUM,
    )
    income_change.run()
    change = income_change.result / 1e9
    annual_changes.append((year, change))
    print(f"{year}: ${change:,.1f}B")

total_change = sum(change for _, change in annual_changes)
first = annual_changes[0][1]
last = annual_changes[-1][1]
print(f"{len(years)}-year total: ${total_change:,.1f}B")
if first > 0 and last >= 0:
    cagr = (last / first) ** (1 / (len(years) - 1)) - 1
    print(f"Average growth of the effect: {cagr:.2%} a year")

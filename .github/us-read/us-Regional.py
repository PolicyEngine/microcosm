import policyengine as pe
from policyengine.core import Simulation
from policyengine.outputs import Aggregate, AggregateType

year = 2026
datasets = pe.us.ensure_datasets(
    years=[year],
    data_folder="./data",
)
dataset = next(iter(datasets.values()))
simulation = Simulation(
    dataset=dataset,
    tax_benefit_model_version=pe.us.model,
    # state_code is not in the default output - opt it in with extra_variables
    # (keyed by entity) so the filter below can see it.
    extra_variables={"household": ["state_code"]},
)
simulation.ensure()

# Aggregate supports filter_variable / filter_variable_eq for region slicing.
for state in ("CA", "TX"):
    eitc = Aggregate(
        simulation=simulation,
        variable="eitc",
        aggregate_type=AggregateType.SUM,
        filter_variable="state_code",
        filter_variable_eq=state,
    )
    eitc.run()
    print(f"{state} EITC: ${eitc.result / 1e9:.1f}B")

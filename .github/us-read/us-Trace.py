# The policyengine.py wrapper does not expose the computation-log tracer.
# When you need step-by-step variable provenance (for debugging or teaching),
# drop to the country model package directly. Build a situation dictionary
# for the country package's Simulation.
from policyengine_us import Simulation

situation = {
    "people": {
        "parent_1": {"age": {"2026": 35}, "employment_income": {"2026": 50000}},
    },
    "families": {"family": {"members": ["parent_1"]}},
    "marital_units": {"mu": {"members": ["parent_1"]}},
    "tax_units": {"tu": {"members": ["parent_1"]}},
    "spm_units": {"spm": {"members": ["parent_1"]}},
    "households": {
        "home": {"members": ["parent_1"], "state_code": {"2026": "CA"}},
    },
}

sim = Simulation(situation=situation)
sim.trace = True
sim.calculate("eitc", 2026)
sim.tracer.print_computation_log(max_depth=3)

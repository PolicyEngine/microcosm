# policyengine.py's reform= / policy= accept parametric (dict) reforms only.
# For structural reforms - swapping a formula, adding a variable, neutralizing
# a program - drop to the country package directly. Pin policyengine-us
# explicitly (this path lives outside the policyengine.py reproducibility
# boundary).
from policyengine_us import Microsimulation
from policyengine_us.model_api import Reform

class NeutralizeEITC(Reform):
    def apply(self):
        self.neutralize_variable("eitc")

baseline = Microsimulation()
reform = Microsimulation(reform=NeutralizeEITC)

baseline_eitc = baseline.calculate("eitc", 2026).sum()
reform_eitc = reform.calculate("eitc", 2026).sum()
print(f"Baseline EITC: ${baseline_eitc / 1e9:.1f}B")
print(f"Reform EITC: ${reform_eitc / 1e9:.1f}B")

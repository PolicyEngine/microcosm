"""Print the carer unit's tax less capped credits, the number the SOI test's docstring quotes. Run from the worktree root on GitHub."""
import runpy
from importlib.metadata import version
m = runpy.run_path("packages/microcosm-build/tests/engine_scenario/us/test_us_soi_income_tax_concept.py")
units = getattr(m["tax_units"], "__wrapped__", None) or m["tax_units"].__pytest_wrapped__.obj
carer = units()["carer_unit"]
print("policyengine-us", version("policyengine-us"), "core", version("policyengine-core"))
print("residue", repr(m["_before_less_capped"](carer)), "before credits", repr(carer["income_tax_before_credits"]), "line 22", m["_line_22"](carer))

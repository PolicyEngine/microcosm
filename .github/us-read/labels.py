"""Do the district report's own checks accept a published file? Reads its household labels, no amounts."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, "tools")
import report_us_district_income_poverty as tool

path = Path(sys.argv[1])
with pd.HDFStore(str(path), mode="r") as store:
    household = store["household"]
print("households", len(household))
spine = household.get(tool.SPINE_COLUMN)
kind = household.get(tool.ACS_HOUSING_KIND_COLUMN)
print("spine column", spine is not None, "| housing code", kind is not None, "| dtypes", getattr(spine, "dtype", None), getattr(kind, "dtype", None))
if spine is not None and kind is not None:
    print(pd.crosstab(spine.astype(object).fillna("(blank)"), pd.to_numeric(kind, errors="coerce").fillna(-1)).to_string())
print("district column", tool.DISTRICT_COLUMN in household, "districts", household[tool.DISTRICT_COLUMN].nunique() if tool.DISTRICT_COLUMN in household else None)
for name, call in (("housing kinds", lambda: tool.require_housing_kinds(household)), ("group quarters", lambda: tool.group_quarters_columns(household)),
                   ("plan, unstated", lambda: tool.district_plan(path, None)), ("plan, stated", lambda: tool.district_plan(path, "119th_congress"))):
    try: print(name, "->", call())
    except (ValueError, SystemExit) as stop: print(name, "-> REFUSED:", stop)
from microcosm.build.us_runtime.district_income_poverty_holdout import acs_district_reference, district_code
codes = {district_code(v) for v in household[tool.DISTRICT_COLUMN].unique()}
acs = set(acs_district_reference().index)
print("not in the ACS table:", sorted(codes - acs)[:5], "| without a record:", sorted(acs - codes)[:5])

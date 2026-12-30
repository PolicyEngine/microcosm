"""The loader's own receipt for the student rule, on a share of the public ACS file, and the unmarried students by grade and age."""
import json, sys, time
from pathlib import Path
import pandas as pd
from microcosm.build.us_runtime.acs_pums import AcsPumsSource, build_acs_pums_unit_frame
acs, homes = Path(sys.argv[1]), int(sys.argv[2])
began = time.time()
frame, meta = build_acs_pums_unit_frame(AcsPumsSource(acs / "csv_hus.zip", acs / "csv_pus.zip", max_households=homes), student_rule=True)
r = meta["student_rule"]
print(json.dumps(r, indent=1))
p = frame.table("person"); grade = pd.to_numeric(p["SCHG"]); age = p["A_AGE"]
young = p[age.between(19, 23) & grade.between(11, 16) & p["RELSHIPP"].isin([25, 26, 27])]
role = young["tax_unit_role_input"]
print("own children 19-23 in school, by role:", young.groupby([young["MAR"].eq(1).rename("married"), role])["PWGTP"].sum().round().to_dict())
print(round(time.time() - began), "s")

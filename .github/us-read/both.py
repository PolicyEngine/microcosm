"""Tax units on a share of the public ACS file: neither rule, family links, students, both. Weighted, in thousands."""
import json, sys, time
from pathlib import Path
import pandas as pd
from microcosm.build.us_runtime.acs_pums import AcsPumsSource, build_acs_pums_unit_frame
acs, homes = Path(sys.argv[1]), int(sys.argv[2])
rows, roles = {}, {}
for name, links, students in (("neither", 0, 0), ("links", 1, 0), ("students", 0, 1), ("both", 1, 1)):
    began = time.time()
    frame, _ = build_acs_pums_unit_frame(
        AcsPumsSource(acs / "csv_hus.zip", acs / "csv_pus.zip", max_households=homes),
        family_links=bool(links), student_rule=bool(students))
    p = frame.table("person").reset_index(drop=True); t = frame.table("tax_unit").set_index("tax_unit_id")
    role, unit, w = p["tax_unit_role_input"].astype(str), p["person_tax_unit_id"], p["PWGTP"].astype(float)
    heads = role.eq("HEAD").groupby(unit).sum()
    assert heads.eq(1).all(), "a unit without exactly one head"
    assert p.groupby("person_tax_unit_id")["person_household_id"].nunique().eq(1).all(), "a unit in two homes"
    assert p.groupby("person_tax_unit_id")["person_spm_unit_id"].nunique().eq(1).all(), "a unit in two poverty units"
    status = unit.map(t["filing_status_input"].astype(str)); head = role.eq("HEAD"); dep = role.eq("DEPENDENT")
    band = pd.cut(p["A_AGE"], [-1, 16, 18, 23, 64, 200], labels=["0-16", "17-18", "19-23", "24-64", "65+"]).astype(str)
    out = {"tax units": w[head].sum(), **{s: v for s, v in w[head].groupby(status[head]).sum().items()},
           **{f"dependents {b}": v for b, v in w[dep].groupby(band[dep]).sum().items()}, "dependents": w[dep].sum()}
    kids = w[dep & p["A_AGE"].lt(17)].groupby(unit[dep & p["A_AGE"].lt(17)]).size()
    out["homes' units with a child under 17"] = w[head & unit.isin(kids.index)].sum()
    rows[name] = {k: round(v / 1e3) for k, v in out.items()}; roles[name] = role
    print(name, round(time.time() - began), "s", flush=True)
table = pd.DataFrame(rows).fillna(0).astype(int); table["both - links - students + neither"] = table.both - table.links - table.students + table.neither
print(table.to_string())
base = roles["neither"]
for name in ("links", "students", "both"):
    moved = pd.crosstab(base, roles[name]); print(f"\nrecords by role, neither (rows) v {name}\n", moved.to_string())
only = roles["both"].ne(roles["links"]) & roles["both"].ne(roles["students"]) & roles["links"].eq(roles["neither"]) & roles["students"].eq(roles["neither"])
print("\nrecords whose role changes only with both:", int(only.sum()))

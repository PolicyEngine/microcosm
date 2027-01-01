"""Tax units on a share of the public ACS file: neither rule, family links, students, both. Weighted, in thousands.

Also why the two rules don't add up exactly for filing statuses: the records that change only when both are on."""
import json, sys, time
from pathlib import Path
import pandas as pd
from microcosm.build.us_runtime.acs_pums import AcsPumsSource, build_acs_pums_unit_frame
acs, homes = Path(sys.argv[1]), int(sys.argv[2])
rows, roles, own = {}, {}, {}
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
    grown = p["A_AGE"].between(19, 23) & dep
    own[name] = pd.DataFrame({"status": status.where(head, "no head"), "w": w, "rel": p["RELSHIPP"], "age": p["A_AGE"],
                              "grown": unit.isin(unit[grown]), "deps": unit.map(dep.groupby(unit).sum())})
    rows[name] = {k: round(v / 1e3) for k, v in out.items()}; roles[name] = role
    print(name, round(time.time() - began), "s", flush=True)
table = pd.DataFrame(rows).fillna(0).astype(int); table["both - links - students + neither"] = table.both - table.links - table.students + table.neither
print(table.to_string())
base = roles["neither"]
for name in ("links", "students", "both"):
    moved = pd.crosstab(base, roles[name]); print(f"\nrecords by role, neither (rows) v {name}\n", moved.to_string())
only = roles["both"].ne(roles["links"]) & roles["both"].ne(roles["students"]) & roles["links"].eq(roles["neither"]) & roles["students"].eq(roles["neither"])
print("\nrecords whose role changes only with both:", int(only.sum()))

print("\nfiling statuses, all of them:", sorted({x for o in own.values() for x in o.status.unique()}))
n, l, s, b = (own[k] for k in ("neither", "links", "students", "both"))
for name, o in (("links", l), ("students", s), ("both", b)):
    print(f"\nheads by filing status, thousands, neither (rows) v {name}\n",
          (n.w.groupby([n.status, o.status]).sum().unstack(fill_value=0) / 1e3).round(1).to_string())
# What one rule alone would give a record, if the other changed nothing for it.
expected = l.status.where(l.status.ne(n.status), s.status)
apart = b.status.ne(expected)
both_moved = l.status.ne(n.status) & s.status.ne(n.status)
print("\nrecords whose status with both isn't what the rule that moves them gives alone:", int(apart.sum()),
      "| thousands:", round(b.w[apart].sum() / 1e3, 1), "| of them moved by each rule alone:", int((apart & both_moved).sum()))
case = pd.DataFrame({"neither": n.status, "links": l.status, "students": s.status, "both": b.status, "grown": b.grown, "w": b.w})[apart]
print((case.groupby(["neither", "links", "students", "both", "grown"]).w.agg(["size", "sum"]).assign(sum=lambda x: (x["sum"] / 1e3).round(1))
       .rename(columns={"size": "records", "sum": "thousands"}).sort_values("records", ascending=False).head(25)).to_string())
print("\nof them by RELSHIPP:", b.rel[apart].value_counts().head(12).to_dict())

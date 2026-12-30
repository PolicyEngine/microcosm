"""Counts on the public 2024 one-year ACS person file. Prints counts and weighted sums only, never a record. usage: acs.py FOLDER"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
C = "SERIALNO SPORDER PWGTP AGEP SEX MAR RELSHIPP SCHG WKHP SFN SFR SSIP PAP OIP RETP SSP DDRS DOUT DPHY DREM DEAR DEYE".split()
parts = []
for f in sorted(Path(sys.argv[1]).glob("psam_pus*.csv")):
    head = pd.read_csv(f, nrows=0).columns; miss = [c for c in C if c not in head]
    if miss: print("missing in", f.name, miss)
    parts.append(pd.read_csv(f, usecols=[c for c in C if c in head], dtype={"SERIALNO": str}))
p = pd.concat(parts, ignore_index=True); del parts
p["hh"] = pd.factorize(p.SERIALNO)[0]; p = p.drop(columns="SERIALNO"); W = p.PWGTP.to_numpy(float)
print("people", len(p), "weighted %.1fm" % (W.sum() / 1e6))
def show(title, mask, by=None):
    d = p[mask]
    if by is None: print(f"{title}: {len(d)} records, {d.PWGTP.sum() / 1e6:.3f}m"); return
    t = d.groupby(by, dropna=False).PWGTP.agg(["size", "sum"]); t["sum"] = (t["sum"] / 1e6).round(3); t.columns = ["records", "millions"]
    print(f"\n{title}"); print(t.to_string())
grade = p.SCHG.fillna(0); print("SCHG values", sorted(grade.unique().astype(int).tolist()))
p["school"] = np.select([grade >= 15, grade >= 11, grade > 0], ["college", "grades 9-12", "below"], "none")
rel = p.RELSHIPP
p["rel"] = np.select([rel == 20, rel.isin([21, 23]), rel.isin([22, 24]), rel.isin([25, 26, 27]), rel == 28, rel == 29, rel == 30, rel.isin([31, 32, 33]), rel == 34, rel == 35, rel == 36, rel == 37, rel == 38],
                     ["reference", "spouse", "partner", "own child", "sibling", "parent", "grandchild", "in-law or other relative", "housemate", "foster", "other nonrelative", "institution", "group quarters"], "?")
young = p.AGEP.between(19, 23)
print("\n=== STUDENTS 19 TO 23")
show("by school and relationship", young, ["school", "rel"])
show("own children, by school, married", young & (p.rel == "own child"), ["school", p.MAR.eq(1).rename("married")])
show("own children who study and aren't married, by age", young & (p.rel == "own child") & p.school.isin(["college", "grades 9-12"]) & p.MAR.ne(1), ["AGEP", "school"])
par = p.groupby("hh").rel.transform(lambda s: False) if False else p.hh.isin(p.hh[p.rel == "parent"])
show("reference person studies, a parent lives there", young & (p.rel == "reference") & (p.school != "none") & par)
bab = p.hh.isin(p.hh[(p.rel == "grandchild") & (p.AGEP < 5)])
show("own child studies, a grandchild under 5 lives there", young & (p.rel == "own child") & (p.school != "none") & bab)
hours = p.WKHP.fillna(0); show("college students 19 to 23 by usual hours", young & (p.school == "college"), pd.cut(hours, [-1, 0, 19, 34, 99], labels=["0", "1-19", "20-34", "35+"]).astype(str).rename("hours"))
print("\n=== RELATED SUBFAMILIES")
if "SFN" in p:
    show("SFR by relationship", p.SFN.notna(), ["SFR", "rel"])
    s = p[p.SFN.notna()]; g = s.groupby(["hh", "SFN"])
    t = pd.DataFrame({"adults12": g.SFR.apply(lambda x: int(x.isin([1, 2]).sum())), "parent3": g.SFR.apply(lambda x: int((x == 3).sum())), "kids4": g.SFR.apply(lambda x: int((x == 4).sum())), "kids56": g.SFR.apply(lambda x: int(x.isin([5, 6]).sum())), "w": g.PWGTP.first()})
    t["pattern"] = np.select([(t.adults12 == 2) & (t.parent3 == 0) & (t.kids4 == 0) & (t.kids56 == 0), (t.adults12 == 2) & (t.parent3 == 0) & (t.kids56 == 0), (t.adults12 == 0) & (t.parent3 == 1) & (t.kids4 == 0) & (t.kids56 > 0)], ["couple alone", "couple with children", "one parent with children"], "DOESN'T FIT")
    q = t.groupby("pattern").w.agg(["size", "sum"]); q["sum"] = (q["sum"] / 1e6).round(3); print("\nsubfamilies by pattern (weight of the first member, millions)"); print(q.to_string())
    print("those that don't fit:", t[t.pattern == "DOESN'T FIT"].groupby(["adults12", "parent3", "kids4", "kids56"]).size().sort_values(ascending=False).head(12).to_dict())
    c = s[s.SFR.isin([1, 2])]; print("couples: members married (MAR 1) %.4f" % c.MAR.eq(1).mean(), "| reference person or spouse inside a subfamily:", int(s.rel.isin(["reference", "spouse"]).sum()))
    cs = c.groupby(["hh", "SFN"]).SEX.nunique(); print("couples of two sexes / one sex:", int((cs == 2).sum()), int((cs == 1).sum()))
    k = s[s.SFR.isin([4, 5, 6])]; print("children in subfamilies by age:", {a: int(((k.AGEP >= lo) & (k.AGEP <= hi)).sum()) for a, lo, hi in (("0-14", 0, 14), ("15-17", 15, 17), ("18+", 18, 99))}, "| never married %.4f" % k.MAR.eq(5).mean())
    show("children under 19 of related subfamilies, by relationship (today they go by the reference person)", p.SFR.isin([4, 5, 6]) & (p.AGEP < 19), ["rel"])
    show("grandchildren under 19, in a subfamily or not", (p.rel == "grandchild") & (p.AGEP < 19), [p.SFN.notna().rename("in a subfamily")])
print("\n=== A PARTNER'S CHILD")
pt = p[p.rel == "partner"].drop_duplicates("hh").set_index("hh")
nonrel = p.rel.isin(["other nonrelative", "housemate"]) & (p.AGEP >= 18); n_other = nonrel.groupby(p.hh).sum()
k = p[p.rel.isin(["other nonrelative", "housemate", "foster"]) & (p.AGEP < 19) & p.MAR.eq(5) & p.hh.isin(pt.index)].copy()
k["gap"] = pt.AGEP.reindex(k.hh).to_numpy() - k.AGEP; k["woman"] = pt.SEX.reindex(k.hh).to_numpy() == 2; k["other adult"] = n_other.reindex(k.hh).to_numpy() - (nonrel.loc[k.index]).astype(int).to_numpy() > 0
k["gap 15 to 44"] = k.gap.between(15, 44)
t = k.groupby(["rel", "gap 15 to 44", "woman", "other adult"]).PWGTP.agg(["size", "sum"]); t["sum"] = (t["sum"] / 1e6).round(4); print(t.to_string()); print("homes", k.hh.nunique())
print("\n=== INCOMES THAT THE SUPPORT TEST NEEDS, relatives of 18 and over who aren't the couple")
r = (p.AGEP >= 18) & p.rel.isin(["own child", "sibling", "parent", "grandchild", "in-law or other relative"])
show("all of them", r)
for c in ("SSIP", "PAP", "OIP", "SSP", "RETP"): show(f"{c} above 0", r & (p[c].fillna(0) > 0))
show("a difficulty reported, 24 to 64", r & p.AGEP.between(24, 64) & (p[["DDRS", "DOUT", "DPHY", "DREM", "DEAR", "DEYE"]] == 1).any(axis=1))

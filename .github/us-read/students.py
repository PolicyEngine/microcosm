"""What hangs on counting part-time college students as students? Public CPS ASEC person files, microunit as installed.
usage: students.py FOLDER YY...   Prints weighted totals and shares only."""
import sys
from importlib.metadata import version
from pathlib import Path

import microunit
import numpy as np
import pandas as pd

C = "PH_SEQ A_LINENO A_AGE A_MARITL A_SPOUSE PEPAR1 PEPAR2 A_EXPRRP WSAL_VAL SEMP_VAL FRSE_VAL INT_VAL DIV_VAL RNT_VAL CAP_VAL UC_VAL OI_VAL ANN_VAL PNSN_VAL SS_VAL SSI_VAL PAW_VAL PTOTVAL A_ENRLW A_FTPT A_HSCOL PEDISDRS PEDISEAR PEDISEYE PEDISOUT PEDISPHY PEDISREM MARSUPWT DEP_STAT".split()
text = lambda x: x.decode() if isinstance(x, bytes) else x


def units(d, year):
    person, unit = microunit.construct_tax_units(d.drop(columns=["DEP_STAT"]), year=year)
    role = person.tax_unit_role_input.map(text).to_numpy()
    status = pd.Series(unit.filing_status_input.map(text).to_numpy(), index=unit.TAX_ID.to_numpy())
    return role, person.TAX_ID.to_numpy(), status


out = []
for y in sys.argv[2:]:
    d = pd.read_csv(Path(sys.argv[1]) / f"pppub{y}.csv", usecols=C)
    w = d.pop("MARSUPWT")
    w = (w * (0.01 if w.sum() > 1e10 else 1)).to_numpy()
    part = ((d.A_ENRLW == 1) & (d.A_HSCOL == 2) & (d.A_FTPT != 1)).to_numpy()
    strict = d.copy()
    strict.loc[part, "A_HSCOL"] = 0
    a, ida, sa = units(d, 1999 + int(y))
    b, idb, sb = units(strict, 1999 + int(y))
    out.append(pd.DataFrame({"y": y, "w": w, "age": d.A_AGE, "part": part, "full": ((d.A_ENRLW == 1) & (d.A_HSCOL == 2) & (d.A_FTPT == 1)).to_numpy(), "parent": ((d.PEPAR1 > 0) | (d.PEPAR2 > 0)).to_numpy(), "earn": (d.WSAL_VAL + d.SEMP_VAL + d.FRSE_VAL).to_numpy(), "census": (d.DEP_STAT > 0).to_numpy(), "now": a == "DEPENDENT", "strict": b == "DEPENDENT", "head_now": a == "HEAD", "head_strict": b == "HEAD", "st_now": sa.reindex(ida).to_numpy(), "st_strict": sb.reindex(idb).to_numpy()}))
d = pd.concat(out, ignore_index=True)
n = d.y.nunique()
print(f"microunit {version('microunit')}, files {sorted(d.y.unique())}; all totals are yearly averages in millions")
m = lambda mask: round(float(d.w[mask].sum() / n / 1e6), 3)
print("units now %.3f, strict %.3f | dependents now %.3f, strict %.3f" % (m(d.head_now), m(d.head_strict), m(d.now), m(d.strict)))
print("dependents who become their own unit, by age:", {k: m(d.now & ~d.strict & d.age.between(*v)) for k, v in {"to 18": (0, 18), "19-23": (19, 23), "24+": (24, 99)}.items()}, "| new dependents:", m(~d.now & d.strict))
print("units by status, now:", {s: m(d.head_now & (d.st_now == s)) for s in sorted(set(d.st_now))})
print("units by status, strict:", {s: m(d.head_strict & (d.st_strict == s)) for s in sorted(set(d.st_strict))})
print("records behind the change:", int((d.now & ~d.strict).sum()))
q = d[d.age.between(19, 23) & (d.part | d.full)].copy()
q["study"] = np.where(q.part, "part time", "full time")
q["earnings"] = pd.cut(q.earn, [-1e9, 5049, 14999, 1e12], labels=["under 5,050", "5,050-14,999", "15,000 and more"]).astype(str)


def row(g):
    s = lambda c: round(float(np.average(g[c], weights=g.w)), 3)
    return pd.Series({"records": len(g), "millions a year": round(g.w.sum() / n / 1e6, 3), "Census model": s("census"), "microunit now": s("now"), "microunit strict": s("strict")})


print("\nCollege students of 19 to 23: share counted as somebody's dependent")
print(q.groupby(["parent", "study"]).apply(row, include_groups=False).to_string())
print("\nthe same, living with a parent, by own earnings")
print(q[q.parent].groupby(["study", "earnings"]).apply(row, include_groups=False).to_string())
z = d[d.age.between(19, 23) & d.parent & ~(d.part | d.full)]
print("\nnot in college, 19 to 23, living with a parent:", row(z).to_dict())

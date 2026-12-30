"""Counts on the public CPS ASEC person files. Prints counts, shares and code ranges only. usage: cps.py FOLDER YY..."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
C = "PH_SEQ A_LINENO A_AGE A_SEX A_MARITL A_SPOUSE PEPAR1 PEPAR2 A_EXPRRP PERRP A_ENRLW A_FTPT A_HSCOL A_USLHRS HRSWK MARSUPWT INT_VAL TRDINT_VAL RINT_VAL1 RINT_VAL2 I_INTVAL".split()
all_ = []
for y in sys.argv[2:]:
    f = Path(sys.argv[1]) / f"pppub{y}.csv"; head = pd.read_csv(f, nrows=0).columns
    print(f"== {f.name}: missing", [c for c in C if c not in head]); d = pd.read_csv(f, usecols=[c for c in C if c in head]); d["y"] = int(y)
    d["w"] = d.MARSUPWT * (0.01 if d.MARSUPWT.sum() > 1e10 else 1); print("people", len(d), "weighted %.1fm" % (d.w.sum() / 1e6))
    if "TRDINT_VAL" in d:
        t = d.TRDINT_VAL; r = d.RINT_VAL1.fillna(0) + d.RINT_VAL2.fillna(0)
        print("TRDINT_VAL: dtype", t.dtype, "blank", int(t.isna().sum()), "min", t.min(), "whole", bool((t.dropna() % 1 == 0).all()), "above 0", int((t > 0).sum()), "| under 15 above 0", int((t[d.A_AGE < 15] > 0).sum()))
        print("  INT_VAL = TRDINT_VAL + RINT_VAL1 + RINT_VAL2 on", int((d.INT_VAL == t + r).sum()), "of", len(d), "| INT_VAL below TRDINT_VAL on", int((d.INT_VAL < t).sum()), "| dollars, billions: INT %.1f TRD %.1f RINT %.1f" % tuple((x * d.w).sum() / 1e9 for x in (d.INT_VAL, t, r)))
    all_.append(d)
d = pd.concat(all_, ignore_index=True); h = d.y * 1_000_000 + d.PH_SEQ
print("\n=== FULL-TIME SHARE OF COLLEGE STUDENTS (A_HSCOL 2), all files together")
s = d[d.A_HSCOL == 2].copy(); s["ft"] = (s.A_FTPT == 1).astype(float); print("A_FTPT values", s.A_FTPT.value_counts().to_dict(), "| A_ENRLW values", s.A_ENRLW.value_counts().to_dict())
s["age"] = pd.cut(s.A_AGE, [0, 18, 21, 23, 29, 99], labels=["to 18", "19-21", "22-23", "24-29", "30+"]).astype(str); s["hours"] = pd.cut(s.HRSWK.clip(lower=0), [-1, 0, 19, 34, 99], labels=["0", "1-19", "20-34", "35+"]).astype(str)
def row(g): return pd.Series({"records": len(g), "full-time": round(float(np.average(g.ft, weights=g.w)), 3)})
print(s.groupby(["age", "hours"]).apply(row, include_groups=False).to_string()); print(s.groupby("age").apply(row, include_groups=False).to_string())
print("\n=== A PARTNER'S CHILD: is the partner the parent?")
partner = d.PERRP.isin([43, 44, 46, 47]); pt = d[partner].assign(h=h[partner]).drop_duplicates("h").set_index("h")
non = d.A_EXPRRP.isin([12, 13, 14]) & d.A_AGE.ge(18) & ~partner; n_other = non.groupby(h).sum()
for name, codes in (("other nonrelative (56 to 59)", [56, 57, 58, 59]), ("housemate (54, 55)", [54, 55]), ("foster child (53)", [53])):
    k = d[d.PERRP.isin(codes) & d.A_AGE.lt(19) & d.A_MARITL.eq(7) & h.isin(pt.index)].copy(); kh = h[k.index]
    k["line"] = pt.A_LINENO.reindex(kh).to_numpy(); k["gap"] = pt.A_AGE.reindex(kh).to_numpy() - k.A_AGE; k["woman"] = pt.A_SEX.reindex(kh).to_numpy() == 2
    k["other adult"] = n_other.reindex(kh).to_numpy() - non[k.index].astype(int).to_numpy() > 0; k["ft"] = (k.PEPAR1.eq(k.line) | k.PEPAR2.eq(k.line)).astype(float); k["gap 15 to 44"] = k.gap.between(15, 44)
    print(f"\n{name}: {len(k)} records, {kh.nunique()} homes, {k.w.sum() / 3e6:.3f}m a year")
    if len(k): print(k.groupby(["gap 15 to 44", "woman", "other adult"]).apply(row, include_groups=False).rename(columns={"full-time": "partner is parent"}).to_string()); print(k.groupby(["gap 15 to 44", "woman"]).apply(row, include_groups=False).rename(columns={"full-time": "partner is parent"}).to_string())

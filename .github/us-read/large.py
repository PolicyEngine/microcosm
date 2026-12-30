"""Children under 18 in poverty-measure families of four or more children, by the family's wages, from the public CPS ASEC person files. Prints counts only. usage: large.py FOLDER YY..."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
C = ["PH_SEQ", "A_AGE", "WSAL_VAL", "SPM_ID", "SPM_WEIGHT", "SPM_NUMKIDS", "MARSUPWT", "A_FNLWGT"]
out = []
for y in sys.argv[2:]:
    d = pd.read_csv(Path(sys.argv[1]) / f"pppub{y}.csv", usecols=C)
    assert d.notna().all().all() and d.groupby("SPM_ID").PH_SEQ.nunique().eq(1).all()
    scale = 0.01 if d.MARSUPWT.sum() > 1e10 else 1; w = d.MARSUPWT * scale; child = d.A_AGE < 18
    kids = child.groupby(d.SPM_ID).transform("sum"); wage = d.WSAL_VAL.groupby(d.SPM_ID).transform("sum"); big = child & (kids >= 4)
    band = pd.Series(np.select([wage < 30_000, wage <= 75_000], ["under 30,000", "30,000 to 75,000"], "over 75,000"), index=d.index)
    r = {"survey": 2000 + int(y), "people": len(d), "all people": w.sum(), "children": w[child].sum(), "in 4 or more": w[big].sum(), "share": w[big].sum() / w[child].sum(), "records": int(big.sum()), "families": int(d.SPM_ID[big].nunique()), "at 30,000": int((big & (wage == 30_000)).sum()), "at 75,000": int((big & (wage == 75_000)).sum()), "WSAL below 0": int((d.WSAL_VAL < 0).sum())}
    for b in ("under 30,000", "30,000 to 75,000", "over 75,000"):
        m = big & (band == b); r[b] = w[m].sum(); r[b + ", records"] = int(m.sum()); r[b + ", families"] = int(d.SPM_ID[m].nunique()); r[b + ", all children"] = w[child & (band == b)].sum()
    sw = d.SPM_WEIGHT * (0.01 if d.SPM_WEIGHT.sum() > 1e10 else 1); r["share, SPM weight"] = sw[big].sum() / sw[child].sum(); out.append(r)
t = pd.DataFrame(out).set_index("survey").T; pd.set_option("display.width", 200); print(t.to_string(float_format=lambda v: f"{v:,.4f}" if abs(v) < 2 else f"{v:,.0f}"))

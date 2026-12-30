"""Tax units of the public CPS ASEC person files with the installed microunit. usage: units.py FOLDER OUT YY... ; then units.py compare OLD NEW"""
import sys, time
from pathlib import Path
import pandas as pd
if sys.argv[1] == "compare":
    a, b = pd.read_pickle(sys.argv[2]), pd.read_pickle(sys.argv[3]); print("people", len(a), "| changed role", int((a.role != b.role).sum()), "weighted %.3fm" % (a.w[a.role != b.role].sum() / 1e6))
    m = a.role != b.role; t = pd.crosstab([a.role[m], b.role[m]], a.band[m], values=a.w[m], aggfunc="sum").fillna(0) / 1e6; print(t.round(3).to_string()); sys.exit()
import microunit; from importlib.metadata import version
v = version("microunit"); out = []
C = "PH_SEQ A_LINENO A_AGE A_MARITL A_SPOUSE PEPAR1 PEPAR2 A_EXPRRP WSAL_VAL SEMP_VAL FRSE_VAL INT_VAL DIV_VAL RNT_VAL CAP_VAL UC_VAL OI_VAL ANN_VAL PNSN_VAL SS_VAL SSI_VAL PAW_VAL PTOTVAL A_ENRLW A_FTPT A_HSCOL PEDISDRS PEDISEAR PEDISEYE PEDISOUT PEDISPHY PEDISREM MARSUPWT".split()
extra = ["TRDINT_VAL"] if sys.argv[2].endswith("t.pkl") else []
for y in sys.argv[3:]:
    d = pd.read_csv(Path(sys.argv[1]) / f"pppub{y}.csv", usecols=C + extra); w = d.pop("MARSUPWT"); w = w * (0.01 if w.sum() > 1e10 else 1); t0 = time.time()
    person, unit = microunit.construct_tax_units(d, year=1999 + int(y)); role = person.tax_unit_role_input.map(lambda x: x.decode() if isinstance(x, bytes) else x); status = unit.filing_status_input.map(lambda x: x.decode() if isinstance(x, bytes) else x)
    band = pd.cut(d.A_AGE, [-1, 16, 18, 23, 64, 99], labels=["0-16", "17-18", "19-23", "24-64", "65+"]).astype(str)
    heads = person.TAX_ID[role == "HEAD"]; assert heads.is_unique and len(heads) == len(unit) == person.TAX_ID.nunique(), "a unit without exactly one head"
    assert (pd.DataFrame({"t": person.TAX_ID, "h": d.PH_SEQ}).groupby("t").h.nunique() == 1).all(), "a unit across homes"
    print(f"\n== microunit {v}{' with TRDINT_VAL' if extra else ''}, pppub{y}, {len(d)} people, {len(unit)} units, {time.time() - t0:.0f} s"); dep = role == "DEPENDENT"
    print("dependents, millions:", (w[dep].groupby(band[dep]).sum() / 1e6).round(3).to_dict(), "all %.3f" % (w[dep].sum() / 1e6))
    hw = pd.Series(w[role == "HEAD"].to_numpy(), index=heads.to_numpy()); st = pd.Series(status.to_numpy(), index=unit.TAX_ID.to_numpy()); print("units by status, millions:", (hw.groupby(st.reindex(hw.index).to_numpy()).sum() / 1e6).round(3).to_dict(), "all %.3f" % (hw.sum() / 1e6))
    out.append(pd.DataFrame({"role": role.to_numpy(), "band": band.to_numpy(), "w": w.to_numpy()}))
pd.concat(out, ignore_index=True).to_pickle(sys.argv[2])

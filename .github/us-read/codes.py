"""What do the loan fields hold, by tenure and code, and do the parts add up to the survey's own total, home by home? usage: codes.py <folder> <out.json>"""
import json
import sys

import numpy as np
from tabulate import amounts, load


def main(folder, out):
    h = load(folder)
    h = h[h["TEN"].isin([1, 2])].reset_index(drop=True)
    w, r = h["WGTP"].to_numpy(float), {"homes": len(h), "ADJHSG": float(h["ADJHSG"].iloc[0]), "cells": []}
    key = h[["TEN", "MRGX", "SMX"]].fillna(-9).astype(int)
    print("tenure, MRGX, SMX: homes, millions | MRGP given, median, share of the commonest value | SMP given, zero, median | MRGT 1, MRGI 1")
    for k, m in key.groupby(["TEN", "MRGX", "SMX"]).indices.items():
        g, v = h.iloc[m], w[m]
        p, s = g["MRGP"], g["SMP"]
        top = p.value_counts()
        c = {"cell": [int(x) for x in k], "homes": len(m), "millions": v.sum() / 1e6, "MRGP given": float(p.notna().mean()), "MRGP median": float(p.median()) if p.notna().any() else None,
             "MRGP commonest": [float(top.index[0]), float(top.iloc[0] / top.sum())] if len(top) else None, "SMP given": float(s.notna().mean()), "SMP zero": float((s == 0).mean()), "SMP median": float(s.median()) if s.notna().any() else None,
             "SMP below 10": float((s < 10).mean()), "MRGT given": float(g["MRGT"].notna().mean()), "MRGT 1": float((g["MRGT"] == 1).mean()), "MRGI 1": float((g["MRGI"] == 1).mean())}
        r["cells"].append(c)
        print(" ", c["cell"], len(m), f"{c['millions']:.2f}m | MRGP {c['MRGP given']:.4f} median {c['MRGP median']} commonest {c['MRGP commonest']} | SMP {c['SMP given']:.4f} zero {c['SMP zero']:.4f} below 10 {c['SMP below 10']:.4f} median {c['SMP median']} | {c['MRGT 1']:.3f} {c['MRGI 1']:.3f}")
    a = amounts(h)
    first, second = h["MRGX"].isin([1, 2]), h["SMX"].isin([1, 2, 4])
    k = h["ADJHSG"] / 1e6
    clean = (12 * h["MRGP"].fillna(0) * k - a["tax inside the payment"] - a["insurance inside the payment"]).clip(lower=0).where(first, 0) + (12 * h["SMP"].fillna(0) * k).where(second, 0)
    rest = a["owner costs added up"] - a["principal and interest"]
    for name, pay in (("as I had it", a["principal and interest"]), ("by the codes", clean)):
        for t in (1, 2):
            m = (h["TEN"] == t).to_numpy()
            gap = (rest + pay - a["owner costs"]).to_numpy()[m]
            x = {"mean payment": float(np.average(pay[m], weights=w[m])), "share with one": float(np.average((pay > 0)[m], weights=w[m])), "mean gap": float(np.average(gap, weights=w[m])), "within $60": float(np.average(abs(gap) <= 60, weights=w[m])), "within $200": float(np.average(abs(gap) <= 200, weights=w[m]))}
            r[f"{name}, tenure {t}"] = x
            print(f"{name}, tenure {t}:", {q: round(z, 4) for q, z in x.items()})
    json.dump(r, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])

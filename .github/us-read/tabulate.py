"""Housing costs in the 2024 American Community Survey's public household file.

Totals and shares only. Occupied homes, household weight, 50 states and D.C.
usage: tabulate.py <folder with psam_hus*.csv> <out.json>
"""
import glob
import json
import sys

import numpy as np
import pandas as pd

COLS = (
    "STATE ST TYPEHUGQ NP WGTP ADJHSG ADJINC TEN RNTP GRNTP TAXAMT INSP CONP MHP MRGP MRGT MRGI "
    "MRGX SMP SMX SMOCP VALP BDSP BLD ELEP ELEFP GASP GASFP FULP FULFP WATP WATFP HFL FS "
    "HINCP HHLDRAGEP FTAXP FINSP FCONP FMRGP FSMP FRNTP FVALP FBDSP FELEP FGASP FFULP"
).split()
PUBLISHED = {
    "owned homes": 86_635_506,
    "rented homes": 46_101_640,
    "homes with a mortgage or loan": 51_697_973,
    "property tax": 370.0142,
    "contract rent": 764.9257,
    "gross rent": 870.7430,
    "owner costs": 1847.5646,
}


def load(folder):
    parts = []
    for path in sorted(glob.glob(f"{folder}/psam_hus*.csv")):
        head = pd.read_csv(path, nrows=0).columns
        use = [c for c in COLS if c in head]
        for chunk in pd.read_csv(path, usecols=use, chunksize=200_000, low_memory=False):
            parts.append(chunk[(chunk["TYPEHUGQ"] == 1) & (chunk["NP"] > 0)])
    h = pd.concat(parts, ignore_index=True)
    if "STATE" not in h:
        h = h.rename(columns={"ST": "STATE"})
    missing = [c for c in COLS if c not in h and c != "ST"]
    if missing:
        raise SystemExit(f"columns not in the file: {missing}")
    if h["ADJHSG"].nunique() != 1:
        raise SystemExit("more than one ADJHSG factor")
    return h[h["STATE"] <= 56].reset_index(drop=True)


def amounts(h):
    """Yearly dollars for each home. A blank is a home nobody asked, so it adds nothing."""
    k = h["ADJHSG"] / 1e6

    def z(c):
        return h[c].fillna(0.0)

    # Whether a home has a loan stands in MRGX and SMX. The files of 2021 and 2022 hold $4 a month where there is no first loan.
    first_loan, junior = h["MRGX"].isin([1, 2]), h["SMX"].isin([1, 2, 4])
    mrgp, smp = z("MRGP").where(first_loan, 0.0), z("SMP").where(junior, 0.0)

    a = pd.DataFrame(index=h.index)
    a["contract rent"] = 12 * z("RNTP") * k
    a["gross rent"] = 12 * z("GRNTP") * k
    a["property tax"] = z("TAXAMT")
    a["home insurance"] = z("INSP") * k
    a["association fees"] = 12 * z("CONP") * k
    a["mobile home costs"] = z("MHP") * k
    a["loan payments as answered"] = 12 * (mrgp + smp) * k
    a["tax inside the payment"] = a["property tax"].where(first_loan & (h["MRGT"] == 1), 0.0)
    a["insurance inside the payment"] = a["home insurance"].where(first_loan & (h["MRGI"] == 1), 0.0)
    net = a["loan payments as answered"] - a["tax inside the payment"] - a["insurance inside the payment"]
    first = 12 * mrgp * k - a["tax inside the payment"] - a["insurance inside the payment"]
    a["principal and interest, unfloored"] = net
    has_first = first_loan
    a["principal and interest"] = first.clip(lower=0.0).where(has_first, 0.0) + 12 * smp * k
    a["first loan below its tax and insurance"] = (-first).clip(lower=0.0).where(has_first, 0.0)
    a["electricity"] = 12 * z("ELEP").where(h["ELEFP"] == 3, 0.0) * k
    a["gas"] = 12 * z("GASP").where(h["GASFP"] == 4, 0.0) * k
    a["other fuel"] = z("FULP").where(h["FULFP"] == 3, 0.0) * k
    a["water"] = z("WATP").where(h["WATFP"] == 3, 0.0) * k
    a["owner costs"] = 12 * z("SMOCP") * k
    a["owner costs added up"] = (
        a[["principal and interest", "property tax", "home insurance", "association fees",
           "mobile home costs", "electricity", "gas", "other fuel", "water"]].sum(axis=1)
    ).where(h["TEN"].isin([1, 2]), 0.0)
    fuel = {1: "gas", 2: "gas", 3: "electricity", 4: "other fuel", 5: "other fuel",
            6: "other fuel", 7: "electricity", 8: "other fuel"}
    bill = pd.Series(0.0, index=h.index)
    for code, name in fuel.items():
        bill = bill.where(h["HFL"] != code, a[name])
    a["bill for the heating fuel"] = bill
    if (a.loc[h["TEN"] == 2, "loan payments as answered"] != 0).any():
        raise SystemExit("a home owned outright has a loan payment")
    return a


def spread(y, w, cells):
    """Share of the weighted variance of y between the cells, corrected for the number of cells."""
    y, w = np.asarray(y, float), np.asarray(w, float)
    m = np.average(y, weights=w)
    total = np.sum(w * (y - m) ** 2)
    g = pd.DataFrame({"c": cells, "w": w, "wy": w * y}).groupby("c").sum()
    if not total:
        return None
    raw = float(np.sum(g["w"] * (g["wy"] / g["w"] - m) ** 2) / total)
    return 1 - (1 - raw) * (len(y) - 1) / max(len(y) - len(g), 1)


def main(folder, out):
    h = load(folder)
    a = amounts(h)
    w = h["WGTP"].astype(float)
    own, loan, free = h["TEN"].isin([1, 2]), h["TEN"] == 1, h["TEN"] == 2
    rent, norent = h["TEN"] == 3, h["TEN"] == 4
    groups = {"owned": own, "owned with a loan": loan, "owned outright": free, "cash rent": rent,
              "no cash rent": norent, "all": own | rent | norent,
              "owned, SNAP in the year": own & (h["FS"] == 1), "cash rent, SNAP in the year": rent & (h["FS"] == 1)}
    r = {"records": int(len(h)), "groups": {}}
    for name, mask in groups.items():
        ww = w[mask]
        g = {"homes": float(ww.sum()), "records": int(mask.sum())}
        for col in a:
            y = a.loc[mask, col]
            if not (y != 0).any():
                continue
            pos = y != 0
            g[col] = {"bn": float((ww * y).sum() / 1e9), "share": float(ww[pos].sum() / ww.sum()),
                      "mean where there is one": float(np.average(y[pos], weights=ww[pos]))}
        r["groups"][name] = g
    G = r["groups"]
    mine = {"owned homes": G["owned"]["homes"], "rented homes": G["cash rent"]["homes"] + G["no cash rent"]["homes"],
            "homes with a mortgage or loan": G["owned with a loan"]["homes"], "property tax": G["owned"]["property tax"]["bn"],
            "contract rent": G["cash rent"]["contract rent"]["bn"], "gross rent": G["cash rent"]["gross rent"]["bn"],
            "owner costs": G["owned"]["owner costs"]["bn"]}
    r["against the published tables"] = {k: {"here": mine[k], "published": v, "ratio": mine[k] / v} for k, v in PUBLISHED.items()}

    def pct(mask, base):
        return float(w[mask & base].sum() / w[base].sum())

    first = h["MRGP"].notna()
    r["loans"] = {
        "first loan among owned": pct(first, own), "tax in the payment, of first loans": pct(h["MRGT"] == 1, first),
        "insurance in the payment, of first loans": pct(h["MRGI"] == 1, first),
        "payment below its tax and insurance, of first loans": pct(a["first loan below its tax and insurance"] > 0, first),
        "loan but no first loan, of homes with a loan": pct(~first, loan),
        "counted twice if the payment is stored as answered, bn": G["owned"]["tax inside the payment"]["bn"] + G["owned"]["insurance inside the payment"]["bn"],
    }
    r["allocated by Census, share of asked homes"] = {
        f: pct(h[f] == 1, h[v].notna()) for f, v in
        {"FTAXP": "TAXAMT", "FINSP": "INSP", "FCONP": "CONP", "FMRGP": "MRGP", "FSMP": "SMP", "FRNTP": "RNTP",
         "FVALP": "VALP", "FBDSP": "BDSP", "FELEP": "ELEP", "FGASP": "GASP", "FFULP": "FULP"}.items()}
    heat = {}
    for name, base in {"owned": own, "cash rent": rent, "no cash rent": norent, "all": own | rent | norent}.items():
        paid = a["bill for the heating fuel"] > 0
        inrent = (h["HFL"].isin([1, 2]) & (h["GASFP"] == 1)) | (h["HFL"].isin([3, 7]) & (h["ELEFP"] == 1)) | (h["HFL"].isin([4, 5, 6, 8]) & (h["FULFP"] == 1))
        heat[name] = {"pays a bill for the heating fuel": pct(paid, base), "heating fuel in the rent or fee": pct(inrent, base),
                      "gas inside the electricity bill": pct((h["HFL"] == 1) & (h["GASFP"] == 2), base),
                      "no heating": pct(h["HFL"] == 9, base), "solar": pct(h["HFL"] == 7, base),
                      "any electricity, gas or fuel bill": pct((a[["electricity", "gas", "other fuel"]] > 0).any(axis=1), base),
                      "fuel": {str(int(c)): pct(h["HFL"] == c, base) for c in sorted(h["HFL"].dropna().unique())}}
    r["heating"] = heat
    r["heating fuel against the bill codes, million homes"] = {
        str(int(c)): {v: {str(int(x)): round(float(w[(h["HFL"] == c) & (h[v] == x)].sum() / 1e6), 3) for x in sorted(h[v].dropna().unique())} for v in ("ELEFP", "GASFP", "FULFP")}
        for c in sorted(h["HFL"].dropna().unique())}
    r["owned homes, heating fuel inside the association fee"] = pct(inrent, own)
    gap = (a["owner costs added up"] - a["owner costs"])[own]
    first = h["MRGP"].notna()
    alloc = h[["FTAXP", "FINSP", "FCONP", "FMRGP", "FSMP"]].eq(1).any(axis=1)
    cases = {"owned": own, "tax and insurance in the payment": (h["MRGT"] == 1) & (h["MRGI"] == 1), "only tax in it": (h["MRGT"] == 1) & (h["MRGI"] == 2),
             "only insurance in it": (h["MRGT"] == 2) & (h["MRGI"] == 1), "neither in it": (h["MRGT"] == 2) & (h["MRGI"] == 2), "loan, no first loan": loan & ~first,
             "outright": free, "mobile home": own & (h["BLD"] == 1), "an amount filled in by Census": own & alloc, "all amounts answered": own & ~alloc}
    r["home by home: parts minus the survey's own owner costs"] = {
        n: {"homes, million": float(w[m & own].sum() / 1e6), "mean gap": float(np.average(gap[m & own], weights=w[m & own])), "mean absolute gap": float(np.average(gap[m & own].abs(), weights=w[m & own])),
            "within $60 a year": float(w[m & own][gap[m & own].abs() <= 60].sum() / w[m & own].sum()), "over $600 a year": float(w[m & own][gap[m & own].abs() > 600].sum() / w[m & own].sum())} for n, m in cases.items()}
    r["loan codes, million homes"] = {f"TEN {int(t)}, first {'yes' if f else 'no'}, SMX {int(s)}": round(float(v) / 1e6, 3) for (t, f, s), v in w[own].groupby([h["TEN"], first, h["SMX"].fillna(0)]).sum().items()}
    r["first loan status against the payment"] = {f"MRGX {int(x)}, payment {'yes' if f else 'no'}": round(float(v) / 1e6, 3) for (x, f), v in w[own].groupby([h["MRGX"].fillna(0), first]).sum().items()}
    r["bedrooms"] = {t: {str(b): pct(h["BDSP"].clip(upper=5) == b, m) for b in range(6)} for t, m in {"owned": own, "rented": rent | norent}.items()}
    states = {}
    for s, i in h.groupby("STATE").groups.items():
        ww, aa, t = w.loc[i], a.loc[i], h.loc[i, "TEN"]
        o, c = t.isin([1, 2]), t == 3
        states[str(int(s))] = {
            "records": int(len(i)), "owned": float(ww[o].sum()), "with a loan": float(ww[t == 1].sum()), "cash rent": float(ww[c].sum()),
            **{k: float((ww * aa[k])[o].sum() / 1e9) for k in ("property tax", "home insurance", "association fees", "principal and interest", "owner costs")},
            "fee payers": float(ww[o & (aa["association fees"] > 0)].sum()), "contract rent": float((ww * aa["contract rent"])[c].sum() / 1e9)}
    r["states"] = states
    age = pd.cut(h["HHLDRAGEP"], [0, 34, 44, 54, 64, 74, 200], labels=False).fillna(-1).astype(int).astype(str)
    size = h["NP"].clip(upper=5).astype(int).astype(str)
    st = h["STATE"].astype(int).astype(str)
    inc = pd.cut(h["HINCP"] * h["ADJINC"] / 1e6, [-1e9, 2.5e4, 5e4, 7.5e4, 1e5, 1.5e5, 2.5e5, 1e12], labels=False).fillna(-1).astype(int).astype(str)
    val = pd.cut(h["VALP"], [0, 1e5, 2e5, 3e5, 4e5, 6e5, 8e5, 1.2e6, 1e9], labels=False).fillna(-1).astype(int).astype(str)
    bld = h["BLD"].fillna(0).astype(int).astype(str)
    keys = {"state": st, "state, size, age": st + "|" + size + "|" + age, "state, income": st + "|" + inc,
            "state, home value": st + "|" + val, "state, home value, income": st + "|" + val + "|" + inc,
            "state, home value, building": st + "|" + val + "|" + bld}
    r["what explains the cost"] = {}
    for col, base in {"property tax": own, "home insurance": own, "association fees": own, "principal and interest": loan, "contract rent": rent}.items():
        r["what explains the cost"][col] = {k: spread(a.loc[base, col], w[base], v[base]) for k, v in keys.items() if not (base is rent and "value" in k)}
    both = own & (a["property tax"] > 0)
    c = np.cov(a.loc[loan, ["property tax", "home insurance", "association fees", "principal and interest"]].T, aweights=w[loan])
    c = c / np.sqrt(np.outer(np.diag(c), np.diag(c)))
    names = ["tax", "insurance", "fees", "loan"]
    r["costs that go together, owned homes with a loan"] = {x: {y: round(float(c[i, j]), 3) for j, y in enumerate(names)} for i, x in enumerate(names)}
    r["owned homes that pay property tax"] = float(w[both].sum())
    json.dump(r, open(out, "w"), indent=1)
    show = {k: v for k, v in r.items() if k != "states"}
    print(json.dumps(show, indent=1))
    bad = [k for k, v in r["against the published tables"].items() if abs(v["ratio"] - 1) > 0.01]
    print("TABULATION", "agrees with the published tables within 1%" if not bad else f"differs from the published tables: {bad}")


if __name__ == "__main__":
    main(*sys.argv[1:])

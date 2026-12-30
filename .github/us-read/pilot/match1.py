"""One ACS donor for each owned CPS home, by MATCH-EXACT.md. Public files only. Whole numbers only.

usage: match1.py ACS_FOLDER CPS_FOLDER OUT.csv
"""
import glob
import hashlib
import os
import sys

import numpy as np
import pandas as pd

YEARS, BASE = (2024, 2025, 2026), 2025
ACS = "SERIALNO TYPEHUGQ NP TEN STATE ST WGTP BLD VALP HINCP ADJINC ADJHSG FS HHLDRAGEP TAXAMT INSP CONP MRGP MRGT MRGI MRGX SMP SMX".split()
NAMES = "year h_seq value income cell matched_value matched_income step donors serialno property_tax payments insurance fees".split()
FEW, ENOUGH = {0: 10, 1: 5}, 50
FINE = {0: [100, 200, 300, 400, 600, 800, 1200], 1: [20, 50, 100, 150, 200, 300, 400, 600, 800, 1200]}
COARSE = {0: [200, 500], 1: [50, 150, 300]}
STEPS = {
    0: ["snap state fine inc old size", "snap state fine inc old", "snap state fine inc", "snap state coarse inc", "snap state coarse", "snap state", "state", ""],
    1: ["snap state fine inc old size", "snap state fine inc old", "snap state fine inc", "snap state fine", "state fine inc", "state fine", "state coarse", "fine", "state", ""],
}


def even(n, d):
    """n / d to the nearest whole number, halves to the even one. d is above 0."""
    q, r = divmod(n, d)
    return q + (2 * r > d or (2 * r == d and q % 2 == 1))


def number(purpose, year, seq, repeat=0):
    return int.from_bytes(hashlib.sha256(f"housing|{purpose}|CPS|{year}|{seq}|{repeat}".encode()).digest()[:8], "big")


def cps_homes(folder):
    parts, said = [], {}
    for y in YEARS:
        name = f"{folder}/hhpub{y % 100}.csv"
        up = {c.upper(): c for c in pd.read_csv(name, nrows=0).columns}
        want = "H_HHTYPE H_TENURE H_SEQ HSUP_WGT HPROP_VAL HPRES_MORT H_LIVQRT GESTFIPS HFOODSP H_NUMPER HTOTVAL".split()
        c = pd.read_csv(name, usecols=[up[w] for w in want], low_memory=False).rename(columns={up[w]: w for w in want})
        c = c[(c["H_HHTYPE"] == 1) & (c["H_TENURE"] == 1)].copy()
        name = f"{folder}/pppub{y % 100}.csv"
        up = {x.upper(): x for x in pd.read_csv(name, nrows=0).columns}
        p = pd.read_csv(name, usecols=[up[w] for w in ("PH_SEQ", "A_AGE", "PERRP")], low_memory=False).rename(columns={up[w]: w for w in ("PH_SEQ", "A_AGE", "PERRP")})
        p = p[p["PERRP"].isin([40, 41])]
        ref = p.groupby("PH_SEQ")["A_AGE"].agg(["size", "first"])
        c["refs"], c["age"] = c["H_SEQ"].map(ref["size"]).fillna(0), c["H_SEQ"].map(ref["first"])
        bad = {"weight of 0 or less": int((c["HSUP_WGT"] <= 0).sum()), "no value": int((~(c["HPROP_VAL"] >= 1)).sum()), "no answer on the loan": int((~c["HPRES_MORT"].isin([1, 2])).sum()), "not one reference person": int((c["refs"] != 1).sum())}
        said[y] = {"owned homes": len(c), **bad, "SNAP answer other than 1 or 2": int((~c["HFOODSP"].isin([1, 2])).sum())}
        parts.append(c.assign(year=y))
    print("CPS", said)
    if any(v for d in said.values() for k, v in d.items() if k not in ("owned homes", "SNAP answer other than 1 or 2")):
        raise SystemExit("stop: owned homes that section 1 doesn't allow")
    c = pd.concat(parts, ignore_index=True).sort_values(["year", "H_SEQ"], kind="stable").reset_index(drop=True)
    if c.duplicated(["year", "H_SEQ"]).any():
        raise SystemExit("stop: a home twice")
    if (c["HSUP_WGT"] % 1 != 0).any():
        raise SystemExit("stop: weights aren't whole numbers")
    return pd.DataFrame({"year": c["year"], "seq": c["H_SEQ"].astype("int64"), "w": c["HSUP_WGT"].astype("int64"), "loan": (c["HPRES_MORT"] == 1).astype("int64"), "mobile": c["H_LIVQRT"].isin([5, 6]).astype("int64"), "state": c["GESTFIPS"].astype("int64"),
                         "snap": (c["HFOODSP"] == 1).astype("int64"), "old": (c["age"] >= 65).astype("int64"), "size": c["H_NUMPER"].clip(upper=5).astype("int64"), "value": c["HPROP_VAL"].astype("int64"), "income": c["HTOTVAL"].astype("int64")})


def acs_homes(folder):
    parts = []
    for path in sorted(glob.glob(f"{folder}/psam_hus*.csv")):
        have = pd.read_csv(path, nrows=0).columns
        for x in pd.read_csv(path, usecols=[c for c in ACS if c in have], dtype={"SERIALNO": str}, chunksize=200_000, low_memory=False):
            x = x if "STATE" in x else x.rename(columns={"ST": "STATE"})
            parts.append(x[(x["TYPEHUGQ"] == 1) & (x["NP"] > 0) & x["TEN"].isin([1, 2]) & (x["STATE"] <= 56)])
    h = pd.concat(parts, ignore_index=True)
    first, second, given = h["MRGX"].isin([1, 2]), h["SMX"].isin([1, 2, 4]), lambda c: h[c].fillna(0) > 0  # noqa: E731
    if ((h["TEN"] == 2) & (first | second)).any():
        raise SystemExit("stop: a home owned outright with a loan")
    out = {"boats and vans": h["BLD"] == 10, "weight of 0 or less": ~(h["WGTP"] > 0), "no value": ~(h["VALP"] >= 1), "first loan without payment or flags": first & ~(given("MRGP") & h["MRGT"].isin([1, 2]) & h["MRGI"].isin([1, 2])),
           "second loan, payment blank": second & h["SMP"].isna(), "a loan of neither kind": (h["TEN"] == 1) & ~first & ~second}
    gone = np.logical_or.reduce([m.to_numpy() for m in out.values()])
    print("ACS", {"owned homes": len(h), "with a first loan": int(first.sum()), **{k: int(m.sum()) for k, m in out.items()}, "second loan, no regular payment (stays)": int((second & (h["SMP"] == 0)).sum()), "donors": int((~gone).sum()), "SNAP answer other than 1 or 2": int((~h["FS"].isin([1, 2])).sum())})
    if out["first loan without payment or flags"].sum() * 1000 > first.sum():
        raise SystemExit("stop: more than 0.1% of first loans without payment or flags")
    h = h[~gone].sort_values("SERIALNO", kind="stable").reset_index(drop=True)
    if h["SERIALNO"].duplicated().any():
        raise SystemExit("stop: a donor twice")
    n = h["HINCP"].astype("int64") * h["ADJINC"].astype("int64")
    q, r = np.divmod(n.to_numpy(), 1_000_000)
    h["income"] = q + ((2 * r > 1_000_000) | ((2 * r == 1_000_000) & (q % 2 == 1)))
    return h.assign(w=h["WGTP"].astype("int64"), loan=(h["TEN"] == 1).astype("int64"), mobile=(h["BLD"] == 1).astype("int64"), state=h["STATE"].astype("int64"), snap=(h["FS"] == 1).astype("int64"), old=(h["HHLDRAGEP"] >= 65).astype("int64"),
                    size=h["NP"].clip(upper=5).astype("int64"), value=h["VALP"].astype("int64"))


def convert(c):
    """Values and incomes in the dollars of the March 2025 file, by exact fractions."""
    for col in ("value", "income"):
        s = {y: int(sum(int(a) * int(b) for a, b in zip(c.loc[c["year"] == y, "w"], c.loc[c["year"] == y, col], strict=True))) for y in YEARS}
        w = {y: int(c.loc[c["year"] == y, "w"].sum()) for y in YEARS}
        f = {y: (s[BASE] * w[y], w[BASE] * s[y]) for y in YEARS}
        if min(s.values()) <= 0:
            raise SystemExit("stop: a year without positive amounts")
        print("factor", col, {y: f"{n}/{d} = {n / d:.10f}" for y, (n, d) in f.items()})
        c[col] = [even(int(x) * f[y][0], f[y][1]) for y, x in zip(c["year"], c[col], strict=True)]
    return c


def cells(c, a):
    """The cell of each CPS home: its state's where both sides have 50 homes, else the country's."""
    key = ["loan", "mobile", "state"]
    n, m = c.groupby(key).size(), a.groupby(key).size()
    # A mobile home (second part of the key) without a loan (first part) is always ranked in the country's cell.
    full = {k for k in n.index if n[k] >= ENOUGH and m.get(k, 0) >= ENOUGH and not (k[1] and not k[0])}
    return np.array([k in full for k in zip(c["loan"], c["mobile"], c["state"], strict=True)])


def rank(c, a, col, own, repeat=0):
    """The donors' amount at each home's place."""
    order = np.array([number(f"{col}-order", y, s, repeat) for y, s in zip(c["year"], c["seq"], strict=True)], dtype=object)
    place = [number(f"{col}-place", y, s, repeat) for y, s in zip(c["year"], c["seq"], strict=True)]
    out = np.zeros(len(c), dtype=np.int64)

    def fill(ranked, donors, want):
        if len(ranked) < ENOUGH or len(donors) < ENOUGH:
            raise SystemExit("stop: the country's cell has under 50 homes")
        i = sorted(ranked, key=lambda k: (x[k], order[k], years[k], seqs[k]))
        j = donors[np.argsort(y[donors], kind="stable")]
        cum, amount = np.cumsum(v[j]), y[j]
        total, all_w, at = int(cum[-1]), int(w[ranked].sum()), 0
        for k in i:
            at += int(w[k])
            if want[k]:
                p = (at << 64) - int(w[k]) * place[k]
                need = -(-p * total // (all_w << 64))
                out[k] = amount[np.searchsorted(cum, need, "left")]

    x, w, y, v = c[col].tolist(), c["w"].to_numpy(), a[col].to_numpy(), a["w"].to_numpy()
    years, seqs = c["year"].tolist(), c["seq"].tolist()
    state = c.groupby(["loan", "mobile", "state"]).indices
    there = a.groupby(["loan", "mobile", "state"]).indices
    for k, i in state.items():
        if own[i[0]]:
            fill(i, there[k], own)
    wide, back = c.groupby(["loan", "mobile"]).indices, a.groupby(["loan", "mobile"]).indices
    for k, i in wide.items():
        if not own[i].all():
            fill(i, back.get(k, np.empty(0, int)), ~own)
    return out


def bands(value, income, mobile):
    cut = lambda ends: np.searchsorted(np.array(ends) * 1000, value, "left")  # noqa: E731
    pick = lambda t: np.where(mobile == 1, cut(t[1]), cut(t[0]))  # noqa: E731
    return pd.DataFrame({"fine": pick(FINE), "coarse": pick(COARSE), "inc": np.searchsorted([50_000, 120_000], income, "left")})


def draw(c, a, mv, mi, repeat=0):
    """The step, the number of donors and the donor's row for each home."""
    ck = pd.concat([c[["loan", "mobile", "state", "snap", "old", "size"]], bands(mv, mi, c["mobile"].to_numpy())], axis=1)
    ak = pd.concat([a[["loan", "mobile", "state", "snap", "old", "size"]], bands(a["value"].to_numpy(), a["income"].to_numpy(), a["mobile"].to_numpy())], axis=1)
    step, donors, take, w = np.zeros(len(c), int), np.zeros(len(c), int), np.full(len(c), -1), a["w"].to_numpy()
    for kind, steps in STEPS.items():
        left, pool = np.flatnonzero(ck["mobile"] == kind), ak[ak["mobile"] == kind]
        for s, cols in enumerate(steps, 1):
            by = ["loan", *cols.split()]
            there = pool.groupby(by).groups if len(by) > 1 else {(k,): g for k, g in pool.groupby("loan").groups.items()}
            need, rest, seen = 1 if s == len(steps) else FEW[kind], [], {}
            for k, i in zip(ck.loc[left, by].itertuples(index=False, name=None), left, strict=True):
                g = there.get(k)
                if g is None or len(g) < need:
                    rest.append(i)
                    continue
                if k not in seen:
                    seen[k] = (np.asarray(g), np.cumsum(w[np.asarray(g)]))
                rows, cum = seen[k]
                at = number("donor", c["year"].iat[i], c["seq"].iat[i], repeat) * int(cum[-1]) >> 64
                step[i], donors[i], take[i] = s, len(rows), rows[np.searchsorted(cum, at, "right")]
            left = np.array(rest, dtype=int)
        if len(left):
            raise SystemExit("stop: no donor in the last step")
    return step, donors, take


def amounts(a, rows):
    z = {k: a[k].fillna(0).to_numpy()[rows] for k in ("TAXAMT", "INSP", "CONP", "MRGP", "MRGT", "MRGI", "MRGX", "SMP", "SMX", "ADJHSG")}
    out, million = [], 1_000_000
    for i in range(len(rows)):
        g = {k: int(v[i]) for k, v in z.items()}
        k = g["ADJHSG"]
        pay = 0
        if g["MRGX"] in (1, 2):
            pay = max(0, 12 * g["MRGP"] * k - (g["TAXAMT"] * million if g["MRGT"] == 1 else 0) - (g["INSP"] * k if g["MRGI"] == 1 else 0))
        if g["SMX"] in (1, 2, 4):
            pay += 12 * g["SMP"] * k
        out.append((g["TAXAMT"], even(pay, million), even(g["INSP"] * k, million), even(12 * g["CONP"] * k, million)))
    return pd.DataFrame(out, columns=["property_tax", "payments", "insurance", "fees"])


def main(acs, cps, out):
    c, a = convert(cps_homes(cps)), acs_homes(acs)
    own = cells(c, a)
    mv, mi = rank(c, a, "value", own), rank(c, a, "income", own)
    step, donors, take = draw(c, a, mv, mi)
    r = pd.DataFrame({"year": c["year"], "h_seq": c["seq"], "value": c["value"], "income": c["income"], "cell": np.where(own, "state", "country"), "matched_value": mv, "matched_income": mi, "step": step, "donors": donors, "serialno": a["SERIALNO"].to_numpy()[take]})
    r = pd.concat([r, amounts(a, take)], axis=1)[NAMES]
    r.to_csv(out, index=False, lineterminator="\n")
    print("homes", len(r), "ranked in the country's cell", int((~own).sum()), "steps", dict(pd.Series(step).value_counts().sort_index()))
    print("sha256", hashlib.sha256(open(out, "rb").read()).hexdigest(), os.path.getsize(out), "bytes")
    return c, a, own, mv, mi, take, r


if __name__ == "__main__":
    main(*sys.argv[1:])

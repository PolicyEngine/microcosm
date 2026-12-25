"""Turn the kept lines into cell tables for any set of home weights."""

import numpy as np
import pandas as pd

EDGES = [-np.inf, 1, 5e3, 10e3, 15e3, 20e3, 25e3, 30e3, 40e3, 50e3, 75e3, 100e3, 200e3, 500e3, 1e6, np.inf]
STATUS = {"JOINT": "joint", "HEAD_OF_HOUSEHOLD": "head", "SINGLE": "single"}
CHILD, OTHER, BACK = 2000.0, 500.0, 1700.0


def form(kids, others, d, back=BACK, gate=None):
    """The form's lines from counts and incomes: line 8, 12, 14 and 27."""
    status = d["status"]
    line8 = CHILD * kids + OTHER * others
    top = np.where(status == "JOINT", 400e3, 200e3)
    line11 = np.ceil(np.maximum(d["agi_plus"] - top, 0) / 1000) * 50
    line12 = np.maximum(line8 - line11, 0)
    line14 = np.minimum(line12, d["limit"])
    line17 = np.minimum(line12 - line14, back * kids)
    line20 = 0.15 * np.maximum(d["earned"], 0)
    line25 = np.maximum(d["payroll"] - d["eitc"], 0)
    line27 = np.minimum(line17, np.where(kids >= 3, np.maximum(line20, line25), line20))
    line27 = np.where(d["barred"], 0, line27)
    return line8, line12, line14, line27


def load(path):
    with np.load(path, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    u = pd.DataFrame({k[2:]: v for k, v in raw.items() if k.startswith("u ")})
    p = pd.DataFrame({k[2:]: v for k, v in raw.items() if k.startswith("p ")})
    at = pd.Series(np.arange(len(u)), index=u["id"])
    who = at.reindex(p["unit"]).to_numpy()
    if np.isnan(who.astype(float)).any():
        raise ValueError("people without a unit")
    p["at"] = who.astype(int)

    def total(v):
        return np.bincount(p["at"], weights=np.asarray(v, dtype=float), minlength=len(u))

    dep = p["is_tax_unit_dependent"] > 0
    young = p["age"] < 17
    first = p.drop_duplicates("at").set_index("at").sort_index()
    u["home"], u["second"], u["source_year"] = first["home"].to_numpy(), first["second"].to_numpy(), first["source_year"].to_numpy()
    u["kids"] = total(p["ctc_child_individual_maximum"] > 0)
    u["others"] = total(p["ctc_adult_individual_maximum"] > 0)
    u["young"] = total(young)
    u["young dep"] = total(young & dep)
    u["deps"] = total(dep)
    u["people"] = total(np.ones(len(p)))
    u["young dep unnumbered"] = total(young & dep & ~(p["ctc_child_individual_maximum"] > 0))
    d = {"status": u["status"].to_numpy(), "agi_plus": u.get("agi_plus_section_911_931_933_exclusions", u["adjusted_gross_income"]).to_numpy(float), "limit": u["ctc_limiting_tax_liability"].to_numpy(float), "earned": u["ctc_phase_in_relevant_earnings"].to_numpy(float) / 0.15, "payroll": u["ctc_social_security_tax"].to_numpy(float), "eitc": u["eitc"].to_numpy(float), "barred": u["refundable_ctc_barred_by_section_911_exclusion"].to_numpy() > 0 if "refundable_ctc_barred_by_section_911_exclusion" in u else np.zeros(len(u), bool)}
    k, o = u["kids"].to_numpy(), u["others"].to_numpy()
    u["line 8"], u["line 12"], u["line 14 own"], u["line 27 own"] = form(k, o, d)
    u["line 14"] = np.maximum(np.minimum(u["ctc"], u["ctc_limiting_tax_liability"]), 0).astype(float)
    u["line 27"] = u["refundable_ctc"].astype(float)
    u["paid"] = u["line 14"] + u["line 27"]
    u["claims 14"], u["claims 27"] = (u["line 14"] > 0).astype(float), (u["line 27"] > 0).astype(float)
    a, b, c, e = form(k, 0 * o, d)
    u["paid no others"] = c + e
    u["paid, no tax limit"] = u["line 12"]
    a, b, c, e = form(np.minimum(k, 3), o, d)
    u["paid, 3 at most"] = c + e
    u["one"] = 1.0
    filer, must = u["tax_unit_is_filer"] > 0, u["tax_unit_is_required_to_file"] > 0
    u["files"] = np.where(must, "must", np.where(filer, "chooses", "no"))
    u["band"] = np.digitize(u["adjusted_gross_income"], EDGES) - 1
    u["n"] = np.minimum(k, 4).astype(int)
    u["st"] = [STATUS.get(s, "other") for s in u["status"]]
    p["files"] = u["files"].to_numpy()[p["at"]]
    p["kind"] = np.where(p["ctc_child_individual_maximum"] > 0, "child", np.where(p["ctc_adult_individual_maximum"] > 0, "other", "none"))
    worth = np.where(p["kind"] == "child", CHILD, np.where(p["kind"] == "other", OTHER, 0.0))
    whole = u["line 8"].to_numpy()[p["at"]]
    p["share"] = np.where(whole > 0, worth / np.maximum(whole, 1), 0) * u["paid"].to_numpy()[p["at"]]
    p["got"] = p["share"] > 0
    p["yr"] = np.minimum(p["age"], 26).astype(int)
    p["role"] = np.where(dep, "dep", "own")
    homes = u.groupby("home")["id"].transform("size")
    u["units in home"] = np.minimum(homes, 4).astype(int)
    return u, p


SUMS = ["one", "kids", "others", "young", "young dep", "young dep unnumbered", "deps", "people", "line 8", "line 12", "line 14", "line 27", "line 14 own", "line 27 own", "claims 14", "claims 27", "paid no others", "paid, 3 at most", "adjusted_gross_income", "tax_unit_earned_income", "income_tax_before_credits", "ctc_limiting_tax_liability", "eitc"]


def table(frame, keys, columns, w):
    data = {c: frame[c].to_numpy(float) * w for c in columns} | {k: frame[k].to_numpy() for k in keys}
    got = pd.DataFrame(data).groupby(keys, observed=True)[columns].sum()
    return [[*(x if isinstance(x, tuple) else (x,)), *(float(f"{v:.6g}") for v in row)] for x, row in zip(got.index.tolist(), got.to_numpy(), strict=True)]


def tables(u, p, weight, small=False):
    """weight: Series by home id."""
    wu, wp = weight.reindex(u["home"]).to_numpy(), weight.reindex(p["home"]).to_numpy()
    if np.isnan(wu).any() or np.isnan(wp).any():
        raise ValueError("home without a weight")
    sums = [c for c in SUMS if c in u]
    p = p.assign(one=1.0)
    out = {"columns": sums, "all": {c: float((u[c].to_numpy(float) * wu).sum()) for c in sums} | {"people in all": float(wp.sum())}}
    keys = ["band", "files", "n"] if small else ["band", "files", "n", "st", "second"]
    out["units"] = {"keys": keys, "rows": table(u, keys, sums, wu)}
    keys = ["yr", "role", "kind", "files"] if small else ["yr", "role", "kind", "files", "ssn_card_type", "second"]
    out["people"] = {"keys": keys, "columns": ["one", "share", "got"], "rows": table(p, keys, ["one", "share", "got"], wp)}
    if small:
        return out
    keys = ["n", "units in home", "files", "st"]
    out["homes"] = {"keys": keys, "columns": ["one", "kids", "line 14", "line 27"], "rows": table(u, keys, ["one", "kids", "line 14", "line 27"], wu)}
    if not small and "immigration_status" in p:
        few = p[p["yr"] < 17]
        keys = ["immigration_status", "ssn_card_type", "kind"]
        out["status"] = {"keys": keys, "columns": ["one", "share"], "rows": table(few, keys, ["one", "share"], wp[(p["yr"] < 17).to_numpy()])}
    return out


def check(u):
    """How far the form's lines, worked out here, are from the engine's."""
    out = {}
    for a, b in (("line 14 own", "line 14"), ("line 27 own", "line 27")):
        gap = (u[a] - u[b]).to_numpy()
        out[b] = {"rows over $1": int((np.abs(gap) > 1).sum()), "rows": len(gap), "largest": float(np.abs(gap).max()), "sum of gaps, unweighted": float(gap.sum())}
    return out

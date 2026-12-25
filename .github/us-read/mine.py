"""Own reading of one part of the file: who is poor, what kind of child, and counts of people behind the credits."""

import traceback

import numpy as np
import pandas as pd

COLUMNS = ["people", "poor", "kids", "poor kids", "flag kids"]
KINDS = ["no pay", "four or more", "not citizen", "no return", "no couple", "rich", "15 to 17", "paid"]
COUNTS = ["age 15", "age 16", "age 17", "age 18", "age 19", "young, not citizens", "kids on form", "others on form", "families on form", "below 15"]
DOLLARS = ["against tax", "paid out", "eitc", "snap"]
ALL = COLUMNS + [f"{a}|{b}" for b in KINDS for a in ("k", "p")] + COUNTS + DOLLARS


def read(d, sim, year):
    p, hh = d["person"], d["household"]
    calc = lambda v: np.asarray(sim.calculate(v, year))
    assert (calc("person_id").astype(np.int64) == p["person_id"].to_numpy(np.int64)).all()
    home = pd.Series(np.arange(len(hh)), index=hh["household_id"].to_numpy()).reindex(p["person_household_id"]).to_numpy()
    n = len(hh)

    def link(g):
        ids = calc(f"{g}_id").astype(np.int64)
        return pd.Series(np.arange(len(ids)), index=ids).reindex(p[f"person_{g}_id"].to_numpy(np.int64)).to_numpy(), len(ids)

    (s, ns), (t, nt), (m, nm) = link("spm_unit"), link("tax_unit"), link("marital_unit")
    age = p["age"].to_numpy(float)
    kid = age < 18
    poor = (calc("spm_unit_net_income").astype(float) < calc("spm_unit_spm_threshold").astype(float))[s]
    flag = calc("spm_unit_is_in_spm_poverty").astype(float)[s] > 0
    raw = lambda c: pd.to_numeric(p[c], errors="coerce").fillna(0).to_numpy(float) if c in p else np.zeros(len(p))
    pay = np.bincount(s, raw("employment_income_before_lsr") + raw("self_employment_income_before_lsr"), ns)[s]
    many = np.bincount(s, kid, ns)[s] >= 4
    status = p["immigration_status_str"].astype(str).str.replace("b'", "").str.strip("'").to_numpy() if "immigration_status_str" in p else np.full(len(p), "CITIZEN")
    alien = status != "CITIZEN"
    filer = calc("tax_unit_is_filer").astype(float) > 0
    pair = (np.bincount(m, ~kid, nm)[m] >= 2) & ~kid
    couple = np.bincount(s, pair, ns)[s] > 0
    agi, credit, limit, back = (calc(v).astype(float) for v in ("adjusted_gross_income", "ctc", "ctc_limiting_tax_liability", "refundable_ctc"))
    used = np.maximum(np.minimum(credit, limit), 0) * filer
    child, other = (calc(v).astype(float) > 0 for v in ("ctc_child_individual_maximum", "ctc_adult_individual_maximum"))
    paid = ((credit > 0) & filer)[t]
    first = np.zeros(nt, int)
    first[t] = home
    sh = np.zeros(ns, int)
    sh[s] = home
    out = {}
    put = lambda name, x: out.__setitem__(name, np.bincount(home, np.asarray(x, float), n))
    put("people", np.ones(len(p))), put("poor", poor), put("kids", kid), put("poor kids", kid & poor), put("flag kids", kid & flag)
    for name, q in zip(KINDS, (pay <= 0, many, alien, ~filer[t], ~couple, agi[t] >= 1e5, age >= 15, paid)):
        put(f"k|{name}", kid & q), put(f"p|{name}", kid & q & poor)
    for y in range(15, 20):
        put(f"age {y}", age.astype(int) == y)
    put("young, not citizens", (age < 17) & alien), put("kids on form", child & paid), put("others on form", other & paid), put("below 15", age < 15)
    out["families on form"] = np.bincount(first, (np.bincount(t, child, nt) > 0) & (credit > 0) & filer, n)
    out["against tax"], out["paid out"] = np.bincount(first, used, n), np.bincount(first, back * filer, n)
    out["eitc"], out["snap"] = np.bincount(first, calc("eitc").astype(float), n), np.bincount(sh, calc("snap").astype(float), n)
    return np.stack([out[c] for c in ALL]).astype(np.float32)


def part(a):
    """The rows first, then my own reading from the same engine run (asked in another order, one part of the file stops the engine)."""
    j, disk, chunk, year = a
    try:
        import pickle

        import policyengine_us

        with open(disk / f"c{j}.pkl", "rb") as f:
            d = pickle.load(f)
        made, real = [], policyengine_us.Microsimulation

        def keep(*x, **k):
            made.append(real(*x, **k))
            return made[-1]

        policyengine_us.Microsimulation = keep
        done = chunk((j, disk))
        if isinstance(done, str):
            return done
        np.save(f"mine{j}.npy", read(d, made[-1], year))
        return j
    except Exception:
        return traceback.format_exc()

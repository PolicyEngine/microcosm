"""Versions of a target list, written from the names of the rows alone."""

import numpy as np

from kinds import changed_targets, kept, tags

# Published tables, 2023 and 2024.
LEVEL = {"ctc_amount": 83769784e3 * 80775519 / 81715105, "actc_amount": 33740750e3 * 33487334 / 32679797}
# The same tables, by item and band.
STEP = 1.08721346938244
ITEM = {"taxable_interest_amount": 1.337, "ordinary_dividends_amount": 1.130, "taxable_ira_distributions_amount": 1.213, "taxable_pension_income_amount": 1.053, "limited_state_local_taxes_amount": 0.988, "qbi_amount": 1.019, "taxable_social_security_amount": 1.121}
BAND = {"100k_to_200k": (1.0548, 1.0500), "200k_to_500k": (1.1311, 1.1273), "500k_to_1m": (1.1870, 1.1844), "1m_plus": (1.1984, 1.2117)}
# Published counts of people.
COUNT = {"age 15": 4363695, "age 16": 4532690, "age 17": 4538195, "age 18": 4484083, "age 19": 4457162, "young, not citizens": 2518960, "kids on form": 61994511, "others on form": 20687377, "families on form": 36394302}

HOW = {  # which changes each version has
    "L": "", "C": "ab", "CN": "a", "CR": "b", "LK": "k", "CK": "abk", "CG": "abg", "CGK": "abgk", "LO": "o", "CO": "abo", "CKO": "abgko",
    "LG": "g", "CKa": "abu", "CKb": "abv", "CKc": "abn",
    "Lm": "m", "Lmfp": "mfp", "CKm": "abkm", "CKmf": "abkmf", "CKmfp": "abkmfp",
}
MIX = {"mix m": "k|no couple", "mix f": "k|four or more", "mix p": "k|no pay"}  # held at the file's own share at its start


def version(names, T, a, key, pins):
    """Targets and row weights of one version: key = <changes>[/<rows kept>][=<share held>]."""
    key, _, share = key.partition("=")
    how, _, rows = key.partition("/")
    how = HOW[how]
    T, a = T.astype(float).copy(), a.astype(float).copy()
    base = [n.split("@")[0] for n in names]
    tail = [n.split(".")[-1] for n in base]
    extra = np.array([n in COUNT or n.startswith(("share ", "mix ")) for n in names])
    keep = np.array(kept([["x"] if e else tags(n) for n, e in zip(names, extra)], rows or "a")) & ~extra
    note = {}
    for code, item in (("a", "ctc_amount"), ("b", "actc_amount")):
        if code in how:
            hit = [i for i, (n, t) in enumerate(zip(base, tail)) if t == item and n.startswith("irs_soi.")]
            us = [i for i in hit if base[i].split(".")[3] == "us"]
            note[item] = [len(hit), len(us), LEVEL[item] / T[us[0]]]
            T[hit] *= LEVEL[item] / T[us[0]]
    if "k" in how:
        for item, step in (("ctc_claims", 37235545 / 37467560), ("actc_claims", 16637874 / 16815230)):
            hit = [i for i, (n, t) in enumerate(zip(base, tail)) if t == item and n.startswith("irs_soi.")]
            note[item] = [len(hit), step]
            T[hit] *= step
    if "g" in how:
        real = [i for i, e in enumerate(extra) if not e]
        T[real] = changed_targets([names[i] for i in real], T[real], a[real], "b3")[0]
    if "o" in how:
        hit = [0, 0, 0]
        for i, (n, t) in enumerate(zip(base, tail)):
            q = n.split(".")
            if not n.startswith("irs_soi.ty2023."):
                continue
            if t in ITEM:
                T[i], hit[0] = T[i] / STEP * ITEM[t], hit[0] + 1
            elif q[3] == "state_agi" and q[5] in BAND and t == "adjusted_gross_income":
                T[i], hit[1] = T[i] / STEP * BAND[q[5]][0], hit[1] + 1
            elif q[3] == "state_agi" and q[5] in BAND and t == "return_count":
                T[i], hit[2] = T[i] * BAND[q[5]][1], hit[2] + 1
        note["others"] = hit
    a = np.where(keep, a, 0)
    mean = a[a > 0].mean()
    want = [n for n in COUNT if "k" in how or ("u" in how and n.startswith("age")) or ("v" in how and n.startswith("young")) or ("n" in how and n.endswith("form"))]
    for n in want:
        a[names.index(n)] = 20 * mean
    for n in MIX:
        if n[-1] in how:
            a[names.index(n)] = 20 * mean
    if share:
        a[names.index(f"share {share}")] = 0.5 * a.sum()
    return T, a, keep, note

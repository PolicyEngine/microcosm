"""Second run of the hidden homes, as fixed in LIMITS-2.md: forty fresh splits, a seventh case, four matches.

python -B hidden4.py ACS_FOLDER CPS_FOLDER OUT.json

Everything that measures comes from hidden3.py unchanged. New here are the
splits, the case in which the CPS's own levels are the answers, and matching
all mobile homes among the country's.
"""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import hidden3 as h3
import survey_errors

SPLITS = range(5, 45)
LEVELS = "the CPS's own levels"
CASES = (*h3.CASES, LEVELS)
ARMS = ("now", "A", "B", "no ranks")
CELL = ["mobile", "loan"]


def at_place(own, weights, other, other_weights):
    """The other survey's amounts at each home's weighted place. Equal amounts keep their order."""
    order = np.argsort(own, kind="stable")
    cum = weights[order].cumsum()
    sort = np.argsort(other, kind="stable")
    there = other_weights[sort].cumsum()
    # The middle of each home's own weight, in whole numbers: (2 cum - w) / (2 total)
    need = [-(-(2 * int(c) - int(w)) * int(there[-1]) // (2 * int(cum[-1])))
            for c, w in zip(cum, weights[order])]
    out = np.empty(len(own), np.int64)
    out[order] = other[sort][np.searchsorted(there, need)]
    return out


def owners(cps_folder):
    """The pooled CPS owners in the dollars of the March 2025 file."""
    cps = pd.concat([survey_errors._owners(cps_folder, y) for y in survey_errors.YEARS], ignore_index=True)
    factors = survey_errors._factors(cps)
    for field in ("value", "income"):
        for y, f in zip(survey_errors.YEARS, factors[field]):
            rows = (cps.year == y).to_numpy()
            cps.loc[rows, field] = survey_errors._scale(cps.loc[rows, field].to_numpy(), h3.Fraction(f))
    return cps


def levels(homes, cps):
    """Value and income of every ACS home, had it answered at the CPS's level for its cell."""
    out = {k: np.empty(len(homes), np.int64) for k in ("value", "income")}
    w, cw = homes.w.to_numpy(), cps.w.to_numpy()
    wide, wide_cps = (x.groupby(CELL).indices for x in (homes, cps))
    near, near_cps = (x.groupby([*CELL, "state"]).indices for x in (homes, cps))
    for field, got in out.items():
        own, other = homes[field].to_numpy(), cps[field].to_numpy()
        for cell, idx in wide.items():
            there = wide_cps[cell]
            got[idx] = at_place(own[idx], w[idx], other[there], cw[there])
        for cell, idx in near.items():
            there = near_cps.get(cell, ())
            if min(len(idx), len(there)) >= survey_errors.MIN_CELL:
                got[idx] = at_place(own[idx], w[idx], other[there], cw[there])
    return out


def reports(h, data, bent, split):
    said = {case: h3.said(h[h3.FEATURES], case, data, split) for case in h3.CASES}
    last = said[h3.TOGETHER].copy()
    for field in bent:
        last[field] = bent[field][h.seq.to_numpy()]
    return {**said, LEVELS: last}


def one_split(data, bent, split):
    a = data.homes
    idx, back, _, _ = h3.partition(a.seq.to_numpy(), split)
    h = a.iloc[idx].reset_index(drop=True)
    pool = a[h3.FEATURES].iloc[back].reset_index(drop=True)
    said = reports(h, data, bent, split)
    # Which homes an arm ranks in the country's cell whatever their state's size
    always = {"A": h3.mobile_outright, "B": lambda x: x.mobile.to_numpy() == 1}
    requests = {}
    for case, c in said.items():
        requests["now", case] = (c, *h3.ranks(c, pool, split))
        requests["no ranks", case] = (c, c.value.to_numpy(), c.income.to_numpy())
        for arm, chosen in always.items():
            some = c.loc[chosen(c)].reset_index(drop=True)
            donors = pool.loc[chosen(pool)].reset_index(drop=True)
            requests[arm, case] = (some, *h3.ranks(some, donors, split, country=True))
    taken = {key: data.drawn[back[take]] for key, (_, take) in h3.draws(requests, pool, split).items()}
    result, medians = {arm: {} for arm in ARMS}, {}
    for case, c in said.items():
        for arm in ARMS:
            got = taken[arm, case]
            if arm in always:
                got, part = taken["now", case].copy(), got
                got[always[arm](c)] = part
            result[arm][case] = h3.measure(h, c, got, split, medians)
    return result


def spread(row):
    """Mean and standard error over the splits, for the report only."""
    e = [h3.difference(s, row["level"] == "burden") for s in row["splits"]]
    if None in e or len(e) < 2:
        return None
    e = np.array([float(x) for x in e]) * 100
    return float(e.std(ddof=1) / len(e) ** 0.5)


def combine(splits, survey, minimum=h3.MIN_HOMES):
    arms = {arm: {case: h3.comparisons([s[arm][case] for s in splits], case, minimum) for case in CASES}
            for arm in ARMS}
    for cases in arms.values():
        for rows in cases.values():
            for row in rows:
                row["se"] = spread(row)
    # Pairs of group and cost missed in any old case, each once, and the seventh case's misses
    misses = {arm: (len({h3.label(r) for case in h3.CASES for r in h3.misses(cases[case])}),
                    len(h3.misses(cases[LEVELS]))) for arm, cases in arms.items()}
    stands = [arm for arm in ARMS[:3] if all(a <= b for a, b in zip(misses[arm], misses["now"]))]
    taken = min(stands, key=lambda arm: (sum(misses[arm]), ARMS.index(arm)))
    kept = {h3.label(r) for r in arms[taken][LEVELS] if r["holds"]}
    seen = [h3.label(r) for r in h3.misses(arms["no ranks"][LEVELS]) if h3.label(r) in kept]
    return dict(taken=taken, misses=misses, no_ranks_seen=seen, splits=list(SPLITS), survey=survey, arms=arms)


def report(result):
    first = "" if result["no_ranks_seen"] else " | THIS TEST SHOWS NO USE OF RANKS"
    print(f"TAKEN: {result['taken']} | missed pairs in the six old cases, misses in the seventh: {result['misses']} | without ranks "
          f"{len(result['no_ranks_seen'])} limits break that the rule taken keeps{first}")
    for arm in ARMS:
        for case in CASES:
            rows = result["arms"][arm][case]
            judged = [r for r in rows if r["holds"] is not None]
            print(f"\n{arm} | {case} | {len(h3.misses(rows))} of {len(judged)} missed")
            for r in h3.misses(rows):
                print("  MISS", h3.describe(r), f"| se {r['se']:.2f}" if r["se"] is not None else "")
    print("\nMOBILE HOMES AND THE CHEAPEST | error (se), four matches")
    for case in CASES:
        rows = [{h3.label(r): r for r in result["arms"][arm][case]} for arm in ARMS]
        for name, row in rows[0].items():
            if row["level"] in ("kind", "value") and ("mobile" in name or "band 1" in name):
                cells = [f"{h3.percent(x[name]['error'])} ({x[name]['se'] or 0:.1f})" for x in rows]
                print(f"{case} | {name} | limit {row['limit']} | " + " | ".join(cells))


def _initialize(data, bent):
    global _data, _bent
    _data, _bent = data, bent


def _worker(split):
    return one_split(_data, _bent, split)


def main(acs_folder, cps_folder, out):
    data = h3.prepare(acs_folder, cps_folder)
    bent = levels(data.homes, owners(cps_folder))
    context = multiprocessing.get_context("fork" if sys.platform == "linux" else "spawn")
    with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 1, 4), mp_context=context,
                             initializer=_initialize, initargs=(data, bent)) as pool:
        splits = list(pool.map(_worker, SPLITS))
    result = combine(splits, data.survey)
    report(result)
    # The sums of single splits stay out of the file: means and errors are enough for forty.
    for cases in result["arms"].values():
        for rows in cases.values():
            for row in rows:
                parts = row.pop("splits")
                row["mean_homes"] = sum(p["homes"] for p in parts) / len(parts)
                row["mean_weight"] = sum(p["weight"] for p in parts) / len(parts)
                row["mean_true"] = sum(p["true"] for p in parts) / len(parts)
                row["mean_drawn"] = sum(p["drawn"] for p in parts) / len(parts)
                row["split_errors"] = [None if (e := h3.difference(p, row["level"] == "burden")) is None
                                       else round(float(e) * 100, 4) for p in parts]
    Path(out).write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])

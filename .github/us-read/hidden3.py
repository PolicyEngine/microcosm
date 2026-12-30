"""Second ACS holdout, as frozen in LIMITS.md.

python -B hidden3.py ACS_FOLDER CPS_FOLDER OUT.json

All amounts are whole dollars. The JSON keeps the sufficient statistics for
each split. Fractions are strings in lowest terms. Only the report rounds.
"""
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import match1 as match
import survey_errors
import truth

COSTS = ["property_tax", "payments", "insurance", "fees"]
FEATURES = "seq year w state mobile loan snap old size value income".split()
CHANCE, CHEAP, TOGETHER = "loan, by chance", "loan, cheap homes", "all together"
CASES = ("plain", "round", "cut", CHANCE, CHEAP, TOGETHER)
FAULTS = ("no ranks", "monthly fees", "$1 mobile fees", "swapped incomes", "state means")
SPLITS = range(5)
MIN_HOMES = 500
# In percent, or percentage points for the median cost share.
LIMITS = {"country": (3, 5), "kind": (5, 10), "income": (10, 15),
          "value": (10, 15), "owners": (10, 15), "burden": (1, 2)}


def numbers(purpose, seq, split):
    prefix, suffix = f"housing|{purpose}|CPS|2024|", f"|{split}"
    return np.fromiter((int.from_bytes(hashlib.sha256(f"{prefix}{i}{suffix}".encode()).digest()[:8], "big")
                        for i in seq.tolist()), np.uint64, count=len(seq))


def partition(seq, split):
    """Serial-sorted positions. Only the main experiment uses both halves together."""
    hidden = numbers("hidden-home", seq, split) < np.uint64(2**64 // 10)
    rest = np.flatnonzero(~hidden)
    order = np.argsort(numbers("cause-half", seq[rest], split), kind="stable")
    rank = rest[order[:len(rest) // 2]]
    donors = rest[order[len(rest) // 2:]]
    return np.flatnonzero(hidden), rest, np.sort(donors), rank


def percentile(values, weights, percent):
    order = np.argsort(values, kind="stable")
    cum = weights[order].cumsum()
    return int(values[order[np.searchsorted(cum, (percent * int(cum[-1]) + 99) // 100)]])


@dataclass
class Experiment:
    homes: pd.DataFrame
    drawn: np.ndarray
    monthly: np.ndarray
    caps: dict
    median: int
    survey: dict


def prepare(acs_folder, cps_folder):
    a = truth.read_acs(acs_folder)
    survey = survey_errors.calibrate(cps_folder, a)
    w = a.w.to_numpy()
    caps = {x: percentile(a[x].to_numpy(), w, 96) for x in ("value", "income")}
    loans = a.loan.to_numpy() == 1
    median = percentile(a.value.to_numpy()[loans], w[loans], 50) if loans.any() else 0
    # match1 sees source columns only. Its answer is used only on the donor side.
    drawn = np.empty((len(a), 4), np.int64)
    raw = [k for k in a if k.isupper() and k != "SERIALNO"]
    for start in range(0, len(a), 50000):
        batch = a.iloc[start:start + 50000][raw].reset_index(drop=True)
        drawn[start:start + len(batch)] = match.amounts(batch, np.arange(len(batch)))[COSTS].to_numpy()
    monthly = np.fromiter((match.even(int(c) * int(f), 1_000_000)
                           for c, f in zip(a.CONP, a.ADJHSG)), np.int64, count=len(a))
    homes = a[FEATURES + ["fine", "inc", "BLD"] + COSTS].copy()
    return Experiment(homes, drawn, monthly, caps, median, survey)


def said(homes, case, data, split):
    if case == TOGETHER:
        return survey_errors.answer(homes, data.survey, split)
    c = homes.copy()
    if case == "round":
        c["value"] = np.maximum((c.value + 25000) // 50000 * 50000, 10000)
    elif case == "cut":
        for name, cap in data.caps.items():
            c[name] = np.minimum(c[name], cap)
    elif case in (CHANCE, CHEAP):
        key = numbers("hidden-loan", c.seq, split)
        borrowers = c.loan.to_numpy() == 1
        hide = borrowers & (key < np.uint64((2**64 + 19) // 20))
        if case == CHEAP:
            count = int(hide.sum())
            eligible = np.flatnonzero(borrowers & (c.value.to_numpy() < data.median))
            if len(eligible) < count:
                raise ValueError("Too few borrowers below the national median to hide equal counts")
            order = np.lexsort((c.seq.to_numpy()[eligible], key[eligible]))
            hide[:] = False
            hide[eligible[order[:count]]] = True
        c.loc[hide, "loan"] = 0
    elif case != "plain":
        raise ValueError("Unknown case")
    return c


def weighted_median(cost, income, weight):
    """Lower weighted median of individual fractions, never a ratio of totals."""
    if not len(weight):
        return None
    shares = [Fraction(n, d) for n, d in zip(cost.tolist(), income.tolist())]
    order = sorted(range(len(shares)), key=shares.__getitem__)
    cum = weight[order].cumsum()
    return str(shares[order[np.searchsorted(cum, (int(cum[-1]) + 1) // 2)]])


def groups(h):
    """Use only the independent control frame. Report bands start at 1."""
    yield "country", "US", np.arange(len(h))
    for (mobile, loan), idx in h.groupby(["mobile", "loan"]).indices.items():
        name = ("mobile" if mobile else "other") + (" borrower" if loan else " outright")
        yield "kind", name, idx
        for level, field in (("value", "fine"), ("income", "inc")):
            bands = h[field].to_numpy()[idx]
            for b in np.unique(bands):
                yield level, f"{name} band {b + 1}", idx[bands == b]
    for name, mask in (("SNAP", h.snap == 1), ("65+", h.old == 1), ("up to $25,000", h.income <= 25000)):
        yield "owners", name, np.flatnonzero(mask)
    for b in range(3):
        yield "burden", f"income band {b + 1}", np.flatnonzero((h.inc == b) & (h.income > 0))
    yield "descriptive", "shared building", np.flatnonzero(h.BLD.between(4, 9))


def totals(idx, w, t, d):
    return dict(homes=len(idx), weight=int(w[idx].sum()),
                true=int(t[idx].sum()), drawn=int(d[idx].sum()))


def measure(h, reports, got, split, medians):
    """One arm on one split. Arrays t and d already include ACS weights."""
    w = h.w.to_numpy()
    real = h[COSTS].to_numpy()
    t, d = real * w[:, None], got * w[:, None]
    borrower = h.loan.to_numpy() == 1
    reported = reports.loan.to_numpy() == 1
    if (reported & ~borrower).any() or (got[borrower & ~reported, 1] != 0).any():
        raise ValueError("Unexpected payment or loan in simulated reports")
    result = {}
    for level, group, idx in groups(h):
        if level == "burden":
            income = h.income.to_numpy()[idx]
            if group not in medians:
                medians[group] = weighted_median(real[idx].sum(1), income, w[idx])
            result[level, group, "cost share"] = dict(
                split=split, **totals(idx, w, t, d), true_share=medians[group],
                drawn_share=weighted_median(got[idx].sum(1), income, w[idx]))
            continue
        for k, cost in enumerate(COSTS):
            if cost == "payments":
                all_loans = idx[borrower[idx]]
                if not len(all_loans):
                    continue
                visible = all_loans[reported[all_loans]]
                hidden = all_loans[~reported[all_loans]]
                s = totals(visible, w, t[:, k], d[:, k])
                s["borrowers"] = totals(all_loans, w, t[:, k], d[:, k])
                s["hidden"] = totals(hidden, w, t[:, k], d[:, k])
            else:
                s = totals(idx, w, t[:, k], d[:, k])
            result[level, group, cost] = dict(split=split, **s)
    return result


def difference(s, burden=False):
    """None denotes positive draw on zero truth. It can never average away."""
    if burden:
        t, d = Fraction(s["true_share"]), Fraction(s["drawn_share"])
    else:
        t, d = s["true"], s["drawn"]
    if t == 0:
        return None if d else Fraction(0)
    return d - t if burden else Fraction(d - t, t)


def mean(errors):
    return None if None in errors else sum(errors, Fraction(0)) / len(errors)


def fraction_text(x):
    return None if x is None else str(x)


def evaluate(parts, limit, burden=False):
    """Exact equality passes. A structural zero is checked in every split."""
    error = mean([difference(s, burden) for s in parts])
    return dict(error=fraction_text(error), holds=error is not None and abs(error) <= Fraction(limit, 100))


def payment_errors(parts):
    """Two additive contributions in units of all true payment dollars."""
    total = mean([difference(s["borrowers"]) for s in parts])
    loss = mean([Fraction(-s["hidden"]["true"], s["borrowers"]["true"] or 1) for s in parts])
    residual = None if total is None else total - loss
    return dict(all_borrowers=fraction_text(total), hidden_loss=str(loss),
                reported_contribution=fraction_text(residual))


def payment_details(parts):
    """Keep assessed sums intact without publishing a single hidden borrower's totals."""
    public = []
    for s in parts:
        if s["hidden"]["homes"] == 1:
            public.append(dict(s, borrowers={"homes": s["borrowers"]["homes"]}, hidden={"homes": 1}))
        else:
            public.append(s)
    return public


def comparisons(split_results, case, minimum=MIN_HOMES):
    """Keep each test's denominator, including all original borrowers beside payments."""
    rows = []
    empty = dict(homes=0, weight=0, true=0, drawn=0)
    for level, group, cost in sorted(set().union(*split_results)):
        parts = []
        for split, result in enumerate(split_results):
            s = result.get((level, group, cost))
            if s is None:
                s = dict(split=split, **empty)
                if cost == "payments":
                    s.update(borrowers=empty, hidden=empty)
            parts.append(s)
        count = sum(s["homes"] for s in parts)
        enough = count >= minimum * len(parts)
        if not enough and not (cost == "payments" and
                               sum(s["borrowers"]["homes"] for s in parts) >= minimum * len(parts)):
            continue
        burden = level == "burden"
        limit = LIMITS[level][case != "plain"] if enough and level in LIMITS else None
        if burden and any(s["true_share"] is None for s in parts):
            raise ValueError("An eligible burden group is empty in a split")
        if limit is not None and all(s["true"] == 0 for s in parts):
            limit = 0
        stats = evaluate(parts, limit or 0, burden)
        if limit is None:
            stats["holds"] = None
        if cost == "payments":
            stats.update(payment_errors(parts))
            hidden_count = sum(s["hidden"]["homes"] for s in parts)
            stats["hidden_dollars"] = (sum(s["hidden"]["true"] for s in parts)
                                       if hidden_count != 1 else None)
            parts = payment_details(parts)
        rows.append(dict(level=level, group=group, cost=cost, limit=limit,
                         unit="points" if burden else "percent", splits=parts, **stats))
    return rows


def ranks(c, pool, split, country=False):
    own = np.zeros(len(c), bool) if country else match.cells(c, pool)
    v = match.rank(c, pool, "value", own, split)
    i = match.rank(c, pool, "income", own, split)
    return v, i


def draws(requests, pool, split):
    """Reuse the donor groups for every request with this pool and donor key.

    Ranking is complete before batching. Section 6 makes a separate draw
    for each recipient, independent of the other rows passed to draw().
    """
    frames, values, incomes = zip(*requests.values())
    c = pd.concat(frames, ignore_index=True)
    step, _, take = match.draw(c, pool, np.concatenate(values), np.concatenate(incomes), split)
    ends = np.cumsum([len(f) for f in frames])[:-1]
    return dict(zip(requests, zip(np.split(step, ends), np.split(take, ends)), strict=True))


def broken(data, c, pool, back, take, got, raw, hidden_loans):
    """Perturb the actual selected bundles, retaining the same scoring population."""
    yield FAULTS[0], data.drawn[back[raw]]
    monthly = got.copy()
    monthly[:, 3] = data.monthly[back[take]]
    yield FAULTS[1], monthly
    mobile = got.copy()
    mobile[c.mobile.to_numpy() == 1, 3] = 1
    yield FAULTS[2], mobile

    # Exchange the low/high donor lists in serial order within kind and loan.
    # Reuse the shorter list cyclically, so every extreme-band donor is changed.
    swap = np.arange(len(pool))
    incomes = pool.income.to_numpy()
    for idx in pool.groupby(["mobile", "loan"]).indices.values():
        low, high = idx[incomes[idx] <= 50000], idx[incomes[idx] > 120000]
        if len(low) and len(high):
            swap[low], swap[high] = np.resize(high, len(low)), np.resize(low, len(high))
    yield FAULTS[3], data.drawn[back[swap[take]]]

    means = np.empty_like(got)
    w = pool.w.to_numpy()
    states = pool.groupby("state").indices
    for state, idx in c.groupby("state").indices.items():
        donors = states[state]
        sums = w[donors] @ data.drawn[back[donors]]
        means[idx] = [match.even(int(x), int(w[donors].sum())) for x in sums]
    # The survey forces a zero for a concealed loan even in this faulty arm.
    means[hidden_loans, 1] = 0
    yield FAULTS[4], means


def mobile_outright(a):
    return (a.mobile.to_numpy() == 1) & (a.loan.to_numpy() == 0)


def main_draws(reports, pool, split):
    requests = {}
    donor = pool.loc[mobile_outright(pool)].reset_index(drop=True)
    for case, c in reports.items():
        requests[case] = (c, *ranks(c, pool, split))
        # All reported outright mobiles enter the same national cell, including
        # those from states with 50+ homes and borrowers who hid a loan.
        out = c.loc[mobile_outright(c)].reset_index(drop=True)
        requests["repair", case] = (out, *ranks(out, donor, split, country=True))
    c = reports[TOGETHER]
    requests["no ranks"] = (c, c.value.to_numpy(), c.income.to_numpy())
    return draws(requests, pool, split)


# At a fixed threshold, states either qualify for every size or use the
# country's cell for every size. The 200 threshold provides a second paired
# geography comparison including states too small for the size experiment.
CAUSE_ARMS = (
    ("state1000/50", 1000, 50), ("state1000/200", 1000, 200),
    ("state1000/1000", 1000, 1000), ("state200/200", 200, 200),
    ("country/50", None, 50), ("country/200", None, 200),
    ("country/1000", None, 1000), ("country/200 new ties", None, 200),
    ("country/200 new donors", None, 200),
)


def insert_ranks(targets, helpers, donors, n, split, new_ties=False):
    """Insert each target separately among the same n-1 keyed peers.

    Exactly section 4 on the resulting n observations. The peers are already
    in random order. The size experiments use nested prefixes. A new tie
    order leaves the place within the weight and the donor key untouched.
    """
    if len(helpers) < n - 1 or len(donors) < n:
        raise ValueError("Cause experiment needs larger independent mobile samples")

    def key(value, seq):
        return value, match.number("value-order", 2024, seq, split + (5 if new_ties else 0)), seq

    peers = sorted((key(x, s), w) for x, s, w in
                   helpers.iloc[:n - 1][["value", "seq", "w"]].itertuples(index=False, name=None))
    keys, weights = zip(*peers)
    cum = np.cumsum((0,) + weights).tolist()
    order = np.argsort(donors.value.to_numpy(), kind="stable")
    vals = donors.value.to_numpy()[order]
    dc = donors.w.to_numpy()[order].cumsum()
    total = int(dc[-1])
    need = []
    for x, s, w in targets[["value", "seq", "w"]].itertuples(index=False, name=None):
        before = cum[bisect_left(keys, key(x, s))]
        p = ((before + w) << 64) - w * match.number("value-place", 2024, s, split)
        need.append(-(-p * total // ((cum[-1] + w) << 64)))
    return vals[np.searchsorted(dc, need)]


def controlled_values(c, rankers, pool, threshold, size, split, new_ties=False):
    """Return matched values and which targets ranked within state."""
    state = np.zeros(len(c), bool)
    values = np.empty(len(c), np.int64)
    if threshold:
        peers = rankers.groupby("state").indices
        donors = pool.groupby("state").indices
        for k, idx in c.groupby("state").indices.items():
            if len(peers.get(k, ())) >= threshold and len(donors.get(k, ())) >= threshold:
                state[idx] = True
                values[idx] = insert_ranks(c.iloc[idx], rankers.iloc[peers[k]], pool.iloc[donors[k]],
                                           size, split, new_ties)
    if not state.all():
        values[~state] = insert_ranks(c.loc[~state], rankers, pool, size, split, new_ties)
    return values, state


def movements(h, used, step, insurance, state):
    """Raw diagnostic accumulators, pooled before publication."""
    w = h.w.to_numpy()
    t, d = w * h.insurance.to_numpy(), w * insurance
    band = h.fine.to_numpy()
    result = {}
    for name, mask in (("all", np.ones(len(h), bool)), ("band 1", band == 0), ("band 2", band == 1)):
        stats = {}
        for direction, which in (("up", used > band), ("down", used < band), ("stayed", used == band)):
            idx = np.flatnonzero(mask & which)
            steps = np.bincount(step[idx], minlength=11)[1:]
            stats[direction] = dict(**totals(idx, w, t, d), steps=steps.tolist(),
                                    state_homes=int(state[idx].sum()))
        result[name] = stats
    return result


def cause(data, h, c, rank_frame, donor_idx, case, split):
    # Rankers give the same kinds of answers as hidden homes. Actual donors
    # supply the reference distribution and all four costs, never a peer.
    peers = said(rank_frame, case, data, split)
    peers = peers.loc[mobile_outright(peers)].reset_index(drop=True)
    pool = data.homes.iloc[donor_idx][FEATURES].reset_index(drop=True)
    said_out = np.flatnonzero(mobile_outright(c))
    out = c.iloc[said_out].reset_index(drop=True)
    if out.empty:
        raise ValueError("Cause experiment has no outright mobile homes")
    fixed_income = match.rank(out, pool, "income", match.cells(out, pool), split)
    # Hidden borrowers can affect ranks but never join a true outright group.
    target = mobile_outright(h.iloc[said_out])
    fixed_income = fixed_income[target]
    out = out.loc[target].reset_index(drop=True)
    control = h.iloc[said_out[target]]
    result, requests, states = {}, {}, {}
    for name, threshold, size in CAUSE_ARMS:
        if name.endswith("new donors"):
            continue
        values, states[name] = controlled_values(out, peers, pool, threshold, size, split,
                                                 new_ties=name.endswith("new ties"))
        requests[name] = (out, values, fixed_income)
    selected = draws(requests, pool, split)
    alternate = "country/200 new donors"
    requests[alternate] = requests["country/200"]
    states[alternate] = states["country/200"]
    selected.update(draws({alternate: requests[alternate]}, pool, split + 5))
    for name, (step, take) in selected.items():
        used = match.bands(requests[name][1], fixed_income, out.mobile.to_numpy()).fine.to_numpy()
        result[name] = movements(control, used, step, data.drawn[donor_idx[take], 2], states[name])
    return result


def pool_cause(results):
    """Pool movements across splits. Publish step counts, never per-step costs."""
    rows = []
    for arm, threshold, size in CAUSE_ARMS:
        for band in results[0][arm]:
            by_direction = {}
            for direction in ("up", "down", "stayed"):
                parts = [r[arm][band][direction] for r in results]
                by_direction[direction] = {
                    k: sum(s[k] for s in parts) for k in ("homes", "weight", "true", "drawn", "state_homes")
                }
                by_direction[direction]["steps"] = [sum(x) for x in zip(*(s["steps"] for s in parts))]
            for name, keys in (("moved", ("up", "down")), ("all", ("up", "down", "stayed"))):
                by_direction[name] = {k: sum(by_direction[key][k] for key in keys)
                                      for k in ("homes", "weight", "true", "drawn", "state_homes")}
                by_direction[name]["steps"] = [sum(x) for x in zip(*(by_direction[k]["steps"] for k in keys))]
            for s in by_direction.values():
                s["share"] = str(Fraction(s["weight"], by_direction["all"]["weight"] or 1))
                s["error"] = fraction_text(difference(s)) if s["homes"] else None
                if s["homes"] <= 1:
                    for k in ("weight", "true", "drawn", "error", "share"):
                        s[k] = None
            rows.append(dict(arm=arm, state_minimum=threshold, size=size, mobile_outright=band,
                             movement=by_direction))
    return rows


def one_split(data, split):
    a = data.homes
    idx, back, donors, rankers = partition(a.seq.to_numpy(), split)
    h = a.iloc[idx].reset_index(drop=True)
    pool = a[FEATURES].iloc[back].reset_index(drop=True)
    peer_frame = a[FEATURES].iloc[rankers].reset_index(drop=True)
    donors = donors[mobile_outright(a)[donors]]
    present, repaired, faults, causes, medians = {}, {}, {}, {}, {}
    reports = {case: said(h[FEATURES], case, data, split) for case in CASES}
    selected = main_draws(reports, pool, split)
    for case, c in reports.items():
        take = selected[case][1]
        got = data.drawn[back[take]]
        present[case] = measure(h, c, got, split, medians)
        fixed = got.copy()
        fixed[mobile_outright(c)] = data.drawn[back[selected["repair", case][1]]]
        repaired[case] = measure(h, c, fixed, split, medians)
        if case == TOGETHER:
            hidden_loans = h.loan.to_numpy() != c.loan.to_numpy()
            for name, bad in broken(data, c, pool, back, take, got, selected["no ranks"][1], hidden_loans):
                faults[name] = measure(h, c, bad, split, medians)
        causes[case] = cause(data, h, c, peer_frame, donors, case, split)
    return dict(present=present, repair=repaired, faults=faults, cause=causes,
                samples=dict(split=split, hidden=len(idx), donors=len(back),
                             cause_donors=len(back) - len(rankers), cause_rankers=len(rankers)))


def misses(rows):
    return [r for r in rows if r["holds"] is False]


def combine(splits, survey, minimum=MIN_HOMES):
    arms = {name: {case: comparisons([s[name][case] for s in splits], case, minimum)
                   for case in CASES} for name in ("present", "repair")}
    faults = {name: comparisons([s["faults"][name] for s in splits], TOGETHER, minimum)
              for name in FAULTS}
    caught = {name: bool(misses(rows)) for name, rows in faults.items()}
    verdicts = {}
    for name, cases in arms.items():
        if any(misses(rows) for rows in cases.values()):
            status = "NO-GO"
        elif not all(any(r["holds"] is True for r in rows) for rows in cases.values()):
            status = "NO ELIGIBLE TEST"
        else:
            status = "PASS"
        verdicts[name] = status
    return dict(verdicts=verdicts, caught=caught, minimum_mean_homes=minimum,
                samples=[s["samples"] for s in splits], survey=survey, **arms, faults=faults,
                cause={case: pool_cause([s["cause"][case] for s in splits]) for case in CASES},
                notes=[
                    "Bands are one-based. Sums include ACS weights. Errors are exact fractions, "
                    "averaged across splits. Null error on a judged row means a nonzero draw on zero truth.",
                    "Burden uses two lower weighted medians of annual cost / positive true income. "
                    "The sums on these rows describe combined dollars. Limits are percentage points.",
                    "Payments use reporting borrowers. All-borrower error = hidden loss + reported "
                    "contribution. Both contributions have all true payments as denominator. "
                    "Additional borrower sums are withheld for singleton hidden subgroups.",
                    "Rows without a limit are descriptive. Shared buildings are BLD 4 through 9.",
                    "Cause rows pool splits. Steps are home counts at donor steps 1 through 10. "
                    "State minimum applies to both pools. Smaller cells rank nationally. "
                    "Each target enters among size minus one independent peers. Income stays fixed.",
                ])


def percent(error, points=False):
    if error is None:
        return "nonzero on zero"
    return f"{float(Fraction(error))*100:+.3f}" + (" pp" if points else "%")


def label(r):
    return f"{r['level']} {r['group']} {r['cost']}"


def payment_note(r):
    parts = r["splits"]
    lost = (f"-${r['hidden_dollars'] / len(parts):,.0f}" if r["hidden_dollars"] is not None
            else "withheld")
    hidden = sum(p["hidden"]["homes"] for p in parts) / len(parts)
    return (f"all borrowers {percent(r['all_borrowers'])}, hidden {percent(r['hidden_loss'])} "
            f"({lost}, {hidden:.1f} homes/split), "
            f"reported contribution {percent(r['reported_contribution'])}")


def describe(r):
    parts = r["splits"]
    delta = sum(p["drawn"] - p["true"] for p in parts)
    weight = sum(p["weight"] for p in parts)
    n = sum(p["homes"] for p in parts) / len(parts)
    suffix = " | " + payment_note(r) if r["cost"] == "payments" else ""
    limit = ("drawn must be zero" if r["error"] is None or r["limit"] == 0
             else f"limit {r['limit']} {r['unit']}")
    return (f"{label(r)} | {percent(r['error'], r['unit'] == 'points')} "
            f"({limit}) | ${delta / weight:+,.2f}/home, "
            f"${delta/len(parts):+,.0f} over {weight/len(parts):,.1f} weighted homes, "
            f"{n:,.1f} sampled homes/split{suffix}")


def show_cause(cause_rows):
    print("\nCAUSE | true outright mobile homes | weighted movements and insurance, pooled splits")
    print("Size includes the target. State cells below the named minimum rank nationally.")
    print("Steps give the number of homes ending at each donor step.")
    for case, rows in cause_rows.items():
        for row in rows:
            m = row["movement"]
            def share(direction):
                x = m[direction]
                return f"{float(Fraction(x['share'])):.1%}" if x["share"] else ("0%" if not x["homes"] else "*")

            def error(direction):
                x = m[direction]
                if x["weight"] is None:
                    return "n/a"
                return f"{percent(x['error'])} ${x['drawn'] - x['true']:+,}"

            steps = " ".join(f"{k}={n}" for k, n in enumerate(m["all"]["steps"], 1) if n)
            print(f"{case} | {row['mobile_outright']} | {row['arm']} | "
                  f"state {m['all']['state_homes']}/{m['all']['homes']} | "
                  f"up {share('up')} down {share('down')} | steps {steps} | "
                  f"moved {error('moved')} stayed {error('stayed')} overall {error('all')}")


def report(result):
    caught = result["caught"]
    summary = ", ".join(f"{name} {'caught' if ok else 'NOT CAUGHT'}" for name, ok in caught.items())
    warning = "" if all(caught.values()) else " | TEST INEFFECTIVE for uncaught faults"
    print(f"{result['verdicts']['present']} | {sum(caught.values())}/5 broken matches caught | {summary}{warning}")
    for case, rows in result["present"].items():
        for r in misses(rows):
            print("MISS", case, "|", describe(r))
    print("\nBROKEN MATCHES | all together, example broken limit per fault")
    passed = {label(r) for r in result["present"][TOGETHER] if r["holds"]}
    for fault, rows in result["faults"].items():
        bad = misses(rows)
        # Prefer a newly broken limit, and a direct cost comparison.
        bad.sort(key=lambda r: (label(r) not in passed, r["error"] is not None,
                                r["level"] == "burden", r["level"] != "country"))
        print(f"{fault} | {len(bad)} misses |", describe(bad[0]) if bad else "NOT CAUGHT")
    print("\nPAYMENTS | reporting borrowers and loss on all original loans")
    for case, rows in result["present"].items():
        for r in rows:
            if r["cost"] == "payments":
                print(case, "|", label(r), "| reported", percent(r["error"]), "|", payment_note(r))
    show_cause(result["cause"])
    print("\nREPAIR | outright mobiles always ranked nationally |", result["verdicts"]["repair"])
    for case, rows in result["present"].items():
        repair_rows = result["repair"][case]
        print(case, "| misses present", len(misses(rows)), "repair", len(misses(repair_rows)),
              "of", sum(r["holds"] is not None for r in rows))
        for old, new in zip(rows, repair_rows, strict=True):
            if (old["holds"] is False or new["holds"] is False or
                    (old["group"].startswith("mobile outright") and old["cost"] == "insurance")):
                print(f"{case} | present {percent(old['error'], old['unit'] == 'points')} | repair", describe(new))


def _initialize(data):
    global _data
    _data = data


def _worker(split):
    return one_split(_data, split)


def run(data, workers=4):
    if workers == 1:
        splits = [one_split(data, split) for split in SPLITS]
    else:
        # On the Linux runner share the read-only input pages across workers.
        context = multiprocessing.get_context("fork" if sys.platform == "linux" else "spawn")
        with ProcessPoolExecutor(max_workers=min(workers, 4), mp_context=context,
                                 initializer=_initialize, initargs=(data,)) as pool:
            splits = list(pool.map(_worker, SPLITS))
    return combine(splits, data.survey)


def main(acs_folder, cps_folder, out):
    result = run(prepare(acs_folder, cps_folder), min(os.cpu_count() or 1, 4))
    with Path(out).open("w") as stream:
        json.dump(result, stream, indent=1, allow_nan=False)
        stream.write("\n")
    report(result)


if __name__ == "__main__":
    main(*sys.argv[1:])

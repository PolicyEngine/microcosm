"""Estimate CPS reporting behavior and simulate the "all together" answers.

Usage: python survey_errors.py ACS_FOLDER CPS_FOLDER OUT.json
hidden3 also includes this table in its own JSON. Ratios are exact strings.
"""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


YEARS = (2024, 2025, 2026)
GRIDS = (1_000, 5_000, 10_000, 50_000, 100_000)
MIN_CELL = 50


def _read(folder, name, columns):
    files = [p for p in Path(folder).rglob("*") if p.name.lower() == name]
    if len(files) != 1:
        raise ValueError(f"expected one {name}, found {len(files)}")
    data = pd.read_csv(files[0], dtype=str, na_filter=False,
                       usecols=lambda col: col.upper() in columns)
    data.columns = data.columns.str.upper()
    return data


def _numbers(series):
    return pd.to_numeric(series, errors="coerce")


def _check(bad, rule):
    if bad.any():
        raise ValueError(f"{rule}: {int(bad.sum())}")


def _whole(frame, field, name):
    text = frame[field].str.strip(" \t")
    _check(~text.str.fullmatch(r"[+-]?[0-9]+"), f"{name} {field} invalid integers")
    return text.astype("int64")


def _owners(folder, year):
    """Section 1. Validate references, age and size even though unused below."""
    hh, pp = f"hhpub{year % 100}.csv", f"pppub{year % 100}.csv"
    h = _read(folder, hh, {"H_HHTYPE", "H_TENURE", "H_SEQ", "HSUP_WGT", "HPROP_VAL",
                           "HPRES_MORT", "H_LIVQRT", "GESTFIPS", "HTOTVAL", "H_NUMPER"})
    h = h[(_numbers(h.H_HHTYPE) == 1) & (_numbers(h.H_TENURE) == 1)]
    seq = _whole(h, "H_SEQ", hh)
    _check(seq.duplicated(keep=False), f"{hh} duplicate keys")
    p = _read(folder, pp, {"PERRP", "PH_SEQ", "A_AGE"})
    ref = p[_numbers(p.PERRP).isin([40, 41]) & _numbers(p.PH_SEQ).isin(seq)]
    counts = _whole(ref, "PH_SEQ", pp).value_counts()
    _check(seq.map(counts) != 1, f"{hh} missing or multiple reference persons")
    _whole(ref, "A_AGE", pp)
    _whole(h, "H_NUMPER", hh)
    w = _whole(h, "HSUP_WGT", hh)
    value = _whole(h, "HPROP_VAL", hh)
    loan = _numbers(h.HPRES_MORT)
    _check(w <= 0, f"{hh} bad weight")
    _check(value < 1, f"{hh} bad property value")
    _check(~loan.isin([1, 2]), f"{hh} bad mortgage code")
    return pd.DataFrame(dict(year=year, w=w, value=value, loan=loan.eq(1).astype(int),
                             income=_whole(h, "HTOTVAL", hh), state=_whole(h, "GESTFIPS", hh),
                             mobile=_numbers(h.H_LIVQRT).isin([5, 6]).astype(int)))


def _factors(cps):
    """Whole-sample §3 factors. Roundness must be measured BEFORE conversion."""
    means = {}
    for y in YEARS:
        owners = cps[cps.year == y]
        means[y] = {}
        for field in ("value", "income"):
            total = sum(x * w for x, w in zip(owners[field].tolist(), owners.w.tolist()))
            if total <= 0:
                raise ValueError(f"{y} nonpositive CPS {field} sum")
            means[y][field] = Fraction(total, int(owners.w.sum()))
    return {field: [str(means[2025][field] / means[y][field]) for y in YEARS]
            for field in ("value", "income")}


def _scale(amounts, factor):
    """Exact half-even conversion, including negative incomes and large products."""
    a, b = factor.as_integer_ratio()
    if a == b:
        return amounts

    def scaled(x):
        q, r = divmod(x * a, b)
        return q + (2 * r > b or (2 * r == b and q % 2 == 1))

    return np.fromiter(map(scaled, amounts.tolist()), np.int64, count=len(amounts))


def _endpoint(owners, field):
    # Public aggregates need not be top-coded even when components are.
    # A singleton maximum is neither evidence of censoring nor safe to publish.
    if owners.empty:
        return None
    high = owners[field].max()
    tied = owners[field] == high
    if high <= 0 or tied.sum() < 2 or tied.all():
        return None
    return dict(cap=int(high), homes=int(tied.sum()), weight=int(owners.w[tied].sum()))


def _multiples(amounts, weights):
    return [int(weights[amounts % g == 0].sum()) for g in GRIDS]


def _field(cps, acs, field, factors):
    """Cumulative extra heaping rates, allowing for already-round ACS answers."""
    values, weights = cps[field].to_numpy(), cps.w.to_numpy()
    hits = _multiples(values, weights)
    zero = int(weights[values == 0].sum())
    nonzero = int(weights.sum()) - zero
    observed = [Fraction(n - zero, nonzero) if nonzero else Fraction(0) for n in hits]

    # Express ACS amounts in each March's nominal dollars. Account for
    # mechanical multiples at a cap before attributing excesses to rounding.
    base = [0] * len(GRIDS)
    denom = 0
    endpoints = []
    for y, factor in zip(YEARS, factors):
        owners = cps[cps.year == y]
        endpoint = _endpoint(owners, field)
        endpoints.append(endpoint)
        w = int(owners.w.sum())
        if not w:
            continue
        nominal = _scale(acs[field].to_numpy(), 1 / Fraction(factor))
        if endpoint:
            nominal = np.minimum(nominal, endpoint["cap"])
        keep = nominal != 0
        hw = acs.w.to_numpy()[keep]
        denom += w * int(hw.sum())
        for i, amount in enumerate(_multiples(nominal[keep], hw)):
            base[i] += w * amount
    baseline = [Fraction(n, denom) if denom else Fraction(0) for n in base]
    # A 100k multiple is also a 50k multiple, etc. One draw chooses the
    # coarsest qualifying grid. Never attempt to unround an ACS answer.
    rates = [Fraction(0)] * len(GRIDS)
    for i in reversed(range(len(GRIDS))):
        b = baseline[i]
        extra = (observed[i] - b) / (1 - b) if b < 1 else Fraction(0)
        rates[i] = max(extra, rates[i + 1] if i + 1 < len(rates) else Fraction(0))
    return dict(cps_multiple_weights=hits, cps_zero_weight=zero, topcodes=endpoints,
                cps_nonzero_shares=list(map(str, observed)), acs_nonzero_shares=list(map(str, baseline)),
                round_at_least=list(map(str, rates)))


def _cell(state, mobile, cps, acs, factors):
    def loan_share(data):
        return Fraction(int(data.w[data.loan == 1].sum()), int(data.w.sum()))

    reported, true = loan_share(cps), loan_share(acs)
    hide = max(Fraction(0), 1 - reported / true) if true else Fraction(0)
    return dict(state=state, mobile=int(mobile), cps_homes=len(cps), acs_homes=len(acs),
                cps_year_weights=[int(cps.w[cps.year == y].sum()) for y in YEARS],
                acs_weight=int(acs.w.sum()), cps_loan_share=str(reported),
                acs_loan_share=str(true), hide_loan=str(hide),
                **{field: _field(cps, acs, field, factors[field]) for field in factors})


def calibrate(cps_folder, acs):
    acs = acs[["state", "mobile", "loan", "w", "value", "income"]]
    cps = pd.concat([_owners(cps_folder, y) for y in YEARS], ignore_index=True)
    factors = _factors(cps)
    cells = []
    for mobile, donors in acs.groupby("mobile"):
        owners = cps[cps.mobile == mobile]
        if owners.empty:
            raise ValueError(f"no CPS owners for mobile={mobile}")
        country = _cell(None, mobile, owners, donors, factors)
        country["fallback_states"] = []
        cells.append(country)
        for state, group in donors.groupby("state"):
            sample = owners[owners.state == state]
            if min(len(sample), len(group)) >= MIN_CELL:
                cells.append(_cell(int(state), mobile, sample, group, factors))
            else:
                country["fallback_states"].append(int(state))
    return dict(years=list(YEARS), grids=list(GRIDS), factors=factors, min_cell=MIN_CELL,
                topcode_rule="Repeated positive annual maximum with lower answers. "
                             "Null means no endpoint detected, not proof of no topcoding.",
                cells=cells)


def _numbers64(seq, split, channel):
    """§7. ACS 2024 sorted seq, repeats 4*split + (year, value, income, loan)."""
    prefix = "housing|hidden-answer|CPS|2024|"
    suffix = f"|{4 * split + channel}"
    return np.fromiter((int.from_bytes(sha256(f"{prefix}{i}{suffix}".encode()).digest()[:8], "big")
                        for i in seq.tolist()), np.uint64, count=len(seq))


def _under(draw, probability):
    # Compare h / 2**64 < p as integers, including p = 1.
    a, b = probability.as_integer_ratio()
    threshold = ((a << 64) + b - 1) // b
    if threshold == 1 << 64:
        return np.ones(len(draw), dtype=bool)
    return draw < np.uint64(threshold)


def _reported(values, draw, profile, grids, factor, year_index):
    nominal = _scale(values, 1 / factor)
    step = np.ones(len(values), dtype=np.int64)
    for g, rate in zip(grids, profile["round_at_least"]):
        # Use a finer grid if this one would round a nonzero amount to 0.
        step[_under(draw, Fraction(rate)) & (2 * np.abs(nominal) > g)] = g
    q, r = np.divmod(nominal, step)
    rounded = step * (q + ((2 * r > step) | ((2 * r == step) & (q % 2 == 1))))
    endpoint = profile["topcodes"][year_index]
    if endpoint:
        rounded = np.minimum(rounded, endpoint["cap"])
    return np.where(rounded == nominal, values, _scale(rounded, factor))


def answer(frame, table, split):
    """Simulate answers without changing the hidden keys, weights or true groups."""
    cells = {(row["state"], row["mobile"]): row for row in table["cells"]}
    result = frame.copy()
    values = {k: frame[k].to_numpy(copy=True) for k in ("loan", "value", "income")}
    year, value, income, loan = [_numbers64(frame.seq, split, i) for i in range(4)]
    for (state, mobile), idx in frame.groupby(["state", "mobile"]).indices.items():
        cell = cells.get((state, mobile), cells[None, mobile])
        values["loan"][idx[_under(loan[idx], Fraction(cell["hide_loan"]))]] = 0
        weights = cell["cps_year_weights"]
        remaining = np.ones(len(idx), dtype=bool)
        for y, cumulative in enumerate(np.cumsum(weights)):
            selected = _under(year[idx], Fraction(int(cumulative), sum(weights)))
            use = idx[remaining & selected]
            remaining &= ~selected
            if len(use):
                for field, draw in (("value", value), ("income", income)):
                    factor = Fraction(table["factors"][field][y])
                    values[field][use] = _reported(values[field][use], draw[use], cell[field],
                                                   table["grids"], factor, y)
    for field, amounts in values.items():
        result[field] = amounts
    return result


if __name__ == "__main__":
    from truth import read_acs
    acs_folder, cps_folder, out = sys.argv[1:]
    Path(out).write_text(json.dumps(calibrate(cps_folder, read_acs(acs_folder)), indent=2) + "\n")

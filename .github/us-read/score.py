"""Read a few columns of a public US file and write grouped totals. usage: score.py <part> <folder for the results>"""
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
import pandas as pd
import tables
from huggingface_hub import hf_hub_download

REPO, REV = "policyengine/populace-us", "5d986da457223e7546cdee72e6d53ebf2aba4167"
NAT = "releases/microcosm-us-2024-national/populace-us-2024-f50bd5d-36d85b031e01-20261216T174945Z/"
CTY = "releases/microcosm-us-2024-local/populace-us-2024-buildo-acs-local-15dab735d-20261219T042828Z/"
FARM = "farm_operations_income"
OTHER = ["employment_income_before_lsr", "self_employment_income_before_lsr", "sstb_self_employment_income_before_lsr", "partnership_self_employment_net_earnings"]
MIN_HOMES, MAX_TOP = 10, 0.5
PART, OUT = sys.argv[1], sys.argv[2]
T0 = time.time()


def say(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


def get(path, check=None):
    p = hf_hub_download(REPO, path, repo_type="dataset", revision=REV, local_dir=os.path.join(os.environ["RUNNER_TEMP"], "dl"))
    if check:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            while b := f.read(1 << 24):
                h.update(b)
        say(path.split("/")[-1], h.hexdigest())
        if not h.hexdigest().startswith(check):
            raise SystemExit("other bytes than expected")
    return p


def table(f, name, columns, step=50000):
    t = f[name]["table"]
    out = {c: np.empty(t.shape[0], dtype=t.dtype[c]) for c in columns}
    for a in range(0, t.shape[0], step):
        rows = t.fields(columns)[a : a + step]
        for c in columns:
            out[c][a : a + len(rows)] = rows[c]
    return out


def fixed(path, name, columns, step=100000):
    """The same columns from a table that pandas stored in fixed format: one array per type, strings as one stored list."""
    out = {}
    with tables.open_file(path) as f:
        g = f.get_node("/" + name)
        blocks = sorted((c for c in g._v_children if c.startswith("block") and c.endswith("_items")), key=lambda c: int(c[5:-6]))
        for b in blocks:
            i = g._v_children[b]
            items = i[0] if isinstance(i, tables.VLArray) else i[:]
            items = [v.decode() if isinstance(v, bytes) else str(v) for v in np.asarray(items).ravel()]
            want = [(j, c) for j, c in enumerate(items) if c in columns]
            if not want:
                continue
            v = g._v_children[b.replace("_items", "_values")]
            if isinstance(v, tables.VLArray):
                a = np.asarray(v[0])
                if a.ndim == 2 and a.shape[0] == len(items) and a.shape[1] != len(items):
                    a = a.T
                for j, c in want:
                    out[c] = a[:, j] if a.ndim == 2 else a
                continue
            rows = v.shape[0]
            if v.shape[1] != len(items):
                raise SystemExit(f"a block of {name} has another shape than its labels: {v.shape}, {len(items)}")
            for j, c in want:
                out[c] = np.empty(rows, dtype=v.dtype)
            for a in range(0, rows, step):
                part = v[a : a + step]
                for j, c in want:
                    out[c][a : a + len(part)] = part[:, j]
    if missing := [c for c in columns if c not in out]:
        raise SystemExit(f"{name} lacks {missing}")
    return out


def names(path):
    out = {}
    with tables.open_file(path) as f:
        for e in ("household", "person"):
            g = f.get_node("/" + e)
            if "table" in g:
                out[e] = list(g.table.colnames)
                continue
            out[e] = []
            for c, i in g._v_children.items():
                if c.startswith("block") and c.endswith("_items"):
                    items = i[0] if isinstance(i, tables.VLArray) else i[:]
                    v = g._v_children[c.replace("_items", "_values")]
                    say(e, c, type(v).__name__, v.shape, getattr(v, "dtype", None), dict((k, v._v_attrs[k]) for k in v._v_attrs._v_attrnamesuser))
                    out[e] += [x.decode() if isinstance(x, bytes) else str(x) for x in np.asarray(items).ravel()]
    return out


def load(path, extra=()):
    cols = names(path)
    say("household place, weight and source columns:", [c for c in cols["household"] if any(s in c for s in ("weight", "source", "support", "spine", "county", "state", "channel"))])
    say("person source columns:", [c for c in cols["person"] if any(s in c for s in ("support", "spine", "channel", "transfer_weight"))])
    hw = ["household_id", "household_weight", "state_fips", "county_fips", "household_source_id", "household_support_clone_index", *extra]
    pw = ["person_household_id", "person_tax_unit_id", "person_support_clone_index", FARM, *OTHER]
    with h5py.File(path, "r") as f:
        flat = "table" in f["household"]
        if flat:
            return table(f, "household", hw), table(f, "person", [*pw, "person_support_channel"])
    return fixed(path, "household", hw), fixed(path, "person", pw)


def num(x):
    return None if x is None or not np.isfinite(x) else float(x)


def prepare(h, p):
    """Person and household arrays in one order; amounts are never written singly."""
    o = np.argsort(h["household_id"], kind="stable")
    at = o[np.searchsorted(h["household_id"][o], p["person_household_id"])]
    assert (h["household_id"][at] == p["person_household_id"]).all()
    n = len(h["household_id"])
    x = np.nan_to_num(p[FARM].astype(float))
    earn = x + sum(np.nan_to_num(p[c].astype(float)) for c in OTHER)
    prop = sum(np.nan_to_num(p[c].astype(float)) for c in OTHER[1:])
    return at, n, x, earn, prop


def legs(x, w):
    g, l = float((np.clip(x, 0, None) * w).sum() / 1e9), float((np.clip(x, None, 0) * w).sum() / 1e9)
    return {"gains_b": g, "losses_b": l, "net_b": g + l}


def group(on, x, w, home, unit):
    """Totals for one group of people at one set of weights. Hidden when under ten homes hold an amount or one home makes most of it."""
    on = on & (x != 0)
    if not on.any():
        return {"farm_homes": 0}
    d = np.abs(x[on] * w[on])
    by = pd.Series(d).groupby(home[on]).sum()
    n = int(pd.Series(home[on]).nunique())
    if n < MIN_HOMES or by.max() > MAX_TOP * by.sum():
        return {"farm_homes": "1 to 9" if n < MIN_HOMES else n, "hidden": True}
    u = pd.DataFrame({"u": unit[on], "x": x[on], "w": w[on]}).groupby("u").agg(x=("x", "sum"), w=("w", "first"))
    top = np.sort(by.to_numpy())[::-1]
    gain, loss = on & (x > 0), on & (x < 0)
    one_leg = thin(on, x, home, w)  # one home makes most of the gains or of the losses: the net only
    return {**({"net_b": legs(x[on], w[on])["net_b"], "legs_hidden": True} if one_leg else legs(x[on], w[on])), "farm_homes": n, "records_gain": int(gain.sum()), "records_loss": int(loss.sum()),
            "people_gain": float(w[gain].sum()), "people_loss": float(w[loss].sum()),
            "tax_units_gain_records": int((u.x > 0).sum()), "tax_units_loss_records": int((u.x < 0).sum()),
            "tax_units_gain": float(u.w[u.x > 0].sum()), "tax_units_loss": float(u.w[u.x < 0].sum()),
            **({} if one_leg else {"tax_unit_gains_b": float((u.x.clip(lower=0) * u.w).sum() / 1e9), "tax_unit_losses_b": float((u.x.clip(upper=0) * u.w).sum() / 1e9)}),
            "ten_largest_homes_share": float(top[:10].sum() / top.sum())}


def thin(on, x, home, *weights):
    """True if a cell's dollars must stay hidden: under ten homes, or one home makes most of it at any of these weights."""
    on = on & (x != 0)
    if pd.Series(home[on]).nunique() < MIN_HOMES:
        return True
    for w in weights:
        for leg in (np.clip(x[on], 0, None), np.clip(x[on], None, 0)):
            by = pd.Series(np.abs(leg * w[on])).groupby(home[on]).sum()
            if by.sum() > 0 and by.max() > MAX_TOP * by.sum():
                return True
    return False


EDGES = np.array([-np.inf, -5e4, -1e4, -1, 1, 1e4, 2.5e4, 5e4, 7.5e4, 1e5, 1.5e5, 2e5, 5e5, 1e6, np.inf])
SIZES = [(0, 1e4), (1e4, 5e4), (5e4, 1e5), (1e5, 2e5), (2e5, 5e5), (5e5, np.inf)]


def study(h, p, kinds, hkind, w0, w1, prefix):
    """All groups at starting (w0) and final (w1) household weights."""
    at, n, x, earn, prop = prepare(h, p)
    home, unit = h["household_source_id"][at].astype(np.int64), p["person_tax_unit_id"].astype(np.int64)
    p0, p1 = w0[at], w1[at]
    out = {"households": n, "people_records": int(len(x)), "weight_total": {"start": float(w0.sum()), "final": float(w1.sum())}, "kinds": {}, "sizes": {}, "all_final": legs(x, p1), "all_start": legs(x, p0)}
    for k in sorted(set(hkind)):
        m = hkind == k
        out["kinds"][k] = {"households": int(m.sum()), "weight_share": {"start": float(w0[m].sum() / w0.sum()), "final": float(w1[m].sum() / w1.sum())}, "start": group(kinds == k, x, p0, home, unit), "final": group(kinds == k, x, p1, home, unit)}
        for s, sign in (("gain", 1), ("loss", -1)):
            for a, b in SIZES:
                on = (kinds == k) & (x * sign > a) & (x * sign <= b)
                r = np.divide(p1[on], p0[on], out=np.zeros(on.sum()), where=p0[on] > 0)
                hm = int(pd.Series(home[on]).nunique())
                if hm >= MIN_HOMES:
                    out["sizes"][f"{k}|{s}|{a:.0f}-{b:.0f}"] = {"homes": hm, **({"hidden": True} if thin(on, x, home, p0, p1) else {"start_b": float((x[on] * p0[on]).sum() / 1e9), "final_b": float((x[on] * p1[on]).sum() / 1e9)}), "people_start": float(p0[on].sum()), "people_final": float(p1[on].sum()), "start_weight_share_raised_4.9x_or_more": float(p0[on][r >= 4.9].sum() / p0[on].sum())}
    # Proprietors' income by part, for a check against the release's own diagnostics.
    out["parts_b"] = {c: {"start": float((np.nan_to_num(p[c].astype(float)) * p0).sum() / 1e9), "final": float((np.nan_to_num(p[c].astype(float)) * p1).sum() / 1e9)} for c in [FARM, *OTHER]}
    # What farm homes would hold if their weights had moved like those of similar homes with no farm amount.
    hx, he, hp = np.bincount(at, x, n), np.bincount(at, earn, n), np.bincount(at, prop, n)
    gain, loss = np.bincount(at, np.clip(x, 0, None), n), np.bincount(at, np.clip(x, None, 0), n)
    farm = np.bincount(at, x != 0, n) > 0
    band = np.digitize(he, EDGES)
    pband = np.where(hp > 1, np.where(hp > 1e5, 3, np.where(hp > 2.5e4, 2, 1)), np.where(hp < -1, -1, 0))
    d = pd.DataFrame({"kind": hkind, "state": h["state_fips"], "band": band, "prop": pband, "farm": farm, "w0": w0, "w1": w1, "gain": gain, "loss": loss, "hx": hx, "sign": np.sign(hx).astype(int)})
    if "county" in h:
        d["county"] = h["county"]
        d["size"] = pd.qcut(d.county.map(d.groupby("county").w1.sum()), 10, labels=False, duplicates="drop")
    d = d[d.w0 > 0]
    out["ratio_by_status"] = {}
    for k, g in d.groupby("kind"):
        for name, m in (("no farm amount", ~g.farm), ("farm gain", g.farm & (g.sign > 0)), ("farm loss", g.farm & (g.sign < 0)), ("other business gain, no farm", ~g.farm & (g["prop"] > 0)), ("other business loss, no farm", ~g.farm & (g["prop"] < 0))):
            if m.sum() >= MIN_HOMES:
                out["ratio_by_status"][f"{k}|{name}"] = {"households": int(m.sum()), "weight_ratio": float(g.w1[m].sum() / g.w0[m].sum())}
    refs = {"kind": ["kind"], "kind, earnings band": ["kind", "band"], "kind, state": ["kind", "state"], "kind, state, earnings band": ["kind", "state", "band"], "kind, earnings band, other business band": ["kind", "band", "prop"]}
    if "county" in d:
        refs |= {"kind, county": ["kind", "county"], "kind, county size, earnings band": ["kind", "size", "band"]}
    out["if_weights_moved_like_homes_without_farm"] = {}
    for name, keys in refs.items():
        g = d[~d.farm].groupby(keys)[["w0", "w1"]].sum()
        r = (g.w1 / g.w0).rename("r")
        e = d[d.farm].join(r, on=keys)
        res = {}
        for k, q in e.groupby("kind"):
            miss = q.r.isna()
            res[k] = {"gains_b": float((q.gain * q.w0 * q.r).sum() / 1e9), "losses_b": float((q.loss * q.w0 * q.r).sum() / 1e9), "actual_gains_b_same_homes": float((q.gain * q.w1)[~miss].sum() / 1e9), "actual_losses_b_same_homes": float((q.loss * q.w1)[~miss].sum() / 1e9), "homes_without_a_match": int(miss.sum()), "homes": int(len(q))}
        out["if_weights_moved_like_homes_without_farm"][name] = res
    out["farm_by_earnings_band"] = {}
    for (k, b), q in d.groupby(["kind", "band"]):
        z = q[q.farm]
        if len(z) >= MIN_HOMES:
            nf = q[~q.farm]
            dd = z.hx.abs() * z.w1
            out["farm_by_earnings_band"][f"{k}|{EDGES[b - 1]:.0f} to {EDGES[b]:.0f}"] = {"farm_homes": int(len(z)), "farm_weight_ratio": float(z.w1.sum() / z.w0.sum()), "no_farm_weight_ratio": num(nf.w1.sum() / nf.w0.sum()) if len(nf) else None, **({"start_gain_b": float((z.gain * z.w0).sum() / 1e9), "final_gain_b": float((z.gain * z.w1).sum() / 1e9), "start_loss_b": float((z.loss * z.w0).sum() / 1e9), "final_loss_b": float((z.loss * z.w1).sum() / 1e9)} if not house_thin(z) else {"hidden": True})}
    # Farm homes against homes without a farm amount but with business income of the same size.
    se = np.bincount(at, sum(np.nan_to_num(p[c].astype(float)) for c in OTHER[1:3]), n)[w0 > 0]
    d["se"], d["he"] = se, he[w0 > 0]
    d["own"] = np.select([d.se > 1, d.se < -1], ["own business gain", "own business loss"], "no own business")
    d["status"] = np.select([d.farm & (d.sign > 0), d.farm & (d.sign < 0), d.farm], ["farm gain", "farm loss", "farm zero"], "no farm")
    CUTS = np.array([-np.inf, 0, 2.5e4, 1e5, 2e5, 5e5, np.inf])
    d["broad"] = np.digitize(d.he, CUTS)
    BIZ = np.array([-np.inf, -5e4, -1e4, -1, 1, 1e4, 5e4, 1e5, 2e5, np.inf])
    d["biz_all"], d["biz_own"] = np.digitize(d.hx + d.se, BIZ), np.digitize(d.se, BIZ)
    for name, keys in (("status_by_own_business", ["kind", "status", "own"]), ("status_by_earnings", ["kind", "status", "broad"]), ("status_by_own_business_and_earnings", ["kind", "status", "own", "broad"])):
        out[name] = {}
        for k, q in d.groupby(keys):
            if len(q) >= MIN_HOMES:
                dd = q.hx.abs() * q.w1
                k = [f"{CUTS[v - 1]:.0f} to {CUTS[v]:.0f}" if c == "broad" else str(v) for c, v in zip(keys, k)]
                out[name]["|".join(k)] = {"homes": int(len(q)), "weight_ratio": float(q.w1.sum() / q.w0.sum()), **({"gain_start_b": float((q.gain * q.w0).sum() / 1e9), "gain_final_b": float((q.gain * q.w1).sum() / 1e9), "loss_start_b": float((q.loss * q.w0).sum() / 1e9), "loss_final_b": float((q.loss * q.w1).sum() / 1e9)} if (q.hx != 0).sum() >= MIN_HOMES and not house_thin(q) else {})}
    ref = d[~d.farm].groupby(["kind", "band", "biz_own"])[["w0", "w1"]].sum()
    r = (ref.w1 / ref.w0).rename("r")
    e = d[d.farm].rename(columns={"biz_own": "x_"}).join(r.rename_axis(["kind", "band", "biz_all"]), on=["kind", "band", "biz_all"])
    out["if_like_homes_with_as_much_own_business_income"] = {}
    for k, q in e.groupby("kind"):
        ok = q.r.notna()
        out["if_like_homes_with_as_much_own_business_income"][k] = {"gains_b": float((q.gain * q.w0 * q.r)[ok].sum() / 1e9), "actual_gains_b": float((q.gain * q.w1)[ok].sum() / 1e9), "losses_b": float((q.loss * q.w0 * q.r)[ok].sum() / 1e9), "actual_losses_b": float((q.loss * q.w1)[ok].sum() / 1e9), "homes_without_a_match": int((~ok).sum())}
    out["distinct_farm_homes"] = int(pd.Series(home[x != 0]).nunique())
    say(prefix, "studied")
    return out, (at, x, earn, home, p1, kinds)


def house_thin(q):
    for leg in ("gain", "loss"):
        for w in ("w0", "w1"):
            a = (q[leg] * q[w]).abs()
            if a.sum() > 0 and a.max() > MAX_TOP * a.sum():
                return True
    return False


def places(code, x, w, home, earn_by, kinds):
    """One row a place: homes with an amount, whether one home makes most of it, totals."""
    on = x != 0
    f = pd.DataFrame({"c": code[on], "home": home[on], "usd": x[on] * w[on], "kind": kinds[on]})
    f["gain"], f["loss"] = f.usd.clip(lower=0), f.usd.clip(upper=0)
    t = f.groupby("c")[["usd", "gain", "loss"]].sum().reindex(earn_by.index).fillna(0)
    t["homes"] = f.groupby("c").home.nunique().reindex(t.index).fillna(0).astype(int)
    a = f.assign(a=f.usd.abs()).groupby(["c", "home"]).a.sum().groupby(level=0)
    t["top"] = (a.max() / a.sum()).reindex(t.index).fillna(0)
    t["top_leg"] = 0.0
    for leg in ("gain", "loss"):
        b = f.assign(a=f[leg].abs()).groupby(["c", "home"]).a.sum().groupby(level=0)
        t["top_leg"] = np.maximum(t.top_leg, (b.max() / b.sum().where(b.sum() > 0)).reindex(t.index).fillna(0))
    for k in sorted(set(f.kind)):
        t[f"usd|{k}"] = f[f.kind == k].groupby("c").usd.sum().reindex(t.index).fillna(0)
    t["earnings"] = earn_by
    return t


WIDE = [0, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50, np.inf]


def counties(h, at, x, earn, home, w, kinds, grade):
    code = h["county"][at]
    e = pd.Series(earn * w).groupby(code).sum()
    t = places(code, x, w, home, e, kinds)
    pos = t.earnings > 0
    out = {"counties": int(len(t)), "earnings_b": float(t.earnings.sum() / 1e9), "earnings_not_above_zero": int((~pos).sum()),
           "counties_by_number_of_farm_homes": {k: int(m.sum()) for k, m in (("none", t.homes == 0), ("1", t.homes == 1), ("2 to 4", t.homes.between(2, 4)), ("5 to 9", t.homes.between(5, 9)), ("10 to 24", t.homes.between(10, 24)), ("25 or more", t.homes >= 25))},
           "one_home_makes_over_half": int((t.top > MAX_TOP).sum()), "shares_of_earnings": {}}
    q = (0.5, 1, 5, 10, 25, 50, 75, 90, 95, 99, 99.5)
    for name, col, k in (("2024", "usd", 1.0), ("2024 gains", "gain", 1.0), ("2024 losses", "loss", 1.0), *((f"2024 only {c[4:]}", c, 1.0) for c in t.columns if c.startswith("usd|")), *((f"net share times {k:g}", "usd", k) for k in (0.95, 1.0346, 1.05, 1.1, 1.2))):
        s = (k * t[col] / t.earnings)[pos]
        out["shares_of_earnings"][name] = {"percentiles": {str(i): float(np.percentile(s, i)) for i in q}, "percentiles_of_size": {str(i): float(np.percentile(s.abs(), i)) for i in (50, 75, 90, 95, 99)},
                                           "above": {f"{c:g}": int((s > c).sum()) for c in (0.01, 0.05, 0.10)}, "below": {f"-{c:g}": int((s < -c).sum()) for c in (0.01, 0.05, 0.10)}}
    s = t.usd / t.earnings.where(pos)
    t["share"] = s
    t["people_rank"] = pd.Series(w).groupby(code).sum().rank(pct=True)
    t["tenth"] = np.ceil(t.people_rank * 10).astype(int)
    t["grade"] = grade.reindex(t.index)
    for by in ("grade", "tenth"):
        out[f"by_{by}"] = {}
        for g, z in t.groupby(by):
            m = np.isin(code, z.index) & (x != 0)
            hm = int(pd.Series(home[m]).nunique())
            row = {"counties": int(len(z)), "over_1pct": int((z.share.abs() > 0.01).sum()), "over_5pct": int((z.share.abs() > 0.05).sum()), "over_10pct": int((z.share.abs() > 0.10).sum()), "no_farm_home": int((z.homes == 0).sum()), "earnings_b": float(z.earnings.sum() / 1e9)}
            row["farm_homes"] = hm if hm >= MIN_HOMES else "1 to 9"
            if not thin(m, x, home, w):
                row |= legs(x[m], w[m])
            out[f"by_{by}"][str(g)] = row
    for c in (0.05, 0.10):
        z = t[t.share.abs() > c]
        out[f"states_of_counties_over_{c:g}"] = {str(int(k)): int(v) for k, v in (z.index.to_series() // 1000).value_counts().items()}
        out[f"farm_homes_in_counties_over_{c:g}"] = {k: int(m.sum()) for k, m in (("1", z.homes == 1), ("2 to 4", z.homes.between(2, 4)), ("5 to 9", z.homes.between(5, 9)), ("10 or more", z.homes >= 10))}
    # The table that leaves this machine: amounts only where ten homes or more hold one and no home makes most of it.
    hide = (t.homes < MIN_HOMES) | (t.top > MAX_TOP)
    b = t[["usd", "gain", "loss", "share"]].where(~hide)
    b.loc[t.top_leg > MAX_TOP, ["gain", "loss"]] = np.nan
    b.insert(0, "farm_homes", t.homes.map(lambda n: "0" if n == 0 else "1 to 9" if n < MIN_HOMES else str(n)))
    sign = np.sign(t.share.fillna(0)).astype(int)
    b["band"] = np.where(t.homes == 0, "none", np.where(t.share.isna(), "earnings at or below zero", [f"{'-' if s < 0 else '+'}|{WIDE[i]:g} to {WIDE[i + 1]:g}" for s, i in zip(sign, np.clip(np.searchsorted(WIDE, t.share.abs().fillna(0), side="right") - 1, 0, len(WIDE) - 2))]))
    b["one_home_most"] = np.where((t.homes > 0) & (t.top > MAX_TOP), "yes", "")
    return out, b, t, hide


def states(h, at, x, earn, home, w, w0, kinds, county=None, hidden=None):
    code = h["state_fips"][at].astype(int)
    t = places(code, x, w, home, pd.Series(earn * w).groupby(code).sum(), kinds)
    t["start_usd"] = pd.Series(x * w0).groupby(code).sum()
    hide = (t.homes < MIN_HOMES) | (t.top > MAX_TOP)
    if county is not None:  # a state's total would give away its one hidden county
        n = hidden[county.homes > 0].groupby(hidden[county.homes > 0].index // 1000).sum().reindex(t.index).fillna(0)
        hide |= n == 1
    cols = [c for c in t.columns if c.startswith("usd") or c in ("gain", "loss", "start_usd")]
    t["share_of_earnings"] = t.usd / t.earnings
    t.loc[hide, [*cols, "share_of_earnings"]] = np.nan
    t.loc[t.top_leg > MAX_TOP, ["gain", "loss"]] = np.nan
    t["farm_homes"] = t.homes.map(lambda n: "0" if n == 0 else "1 to 9" if n < MIN_HOMES else str(n))
    for k in [c for c in t.columns if c.startswith("usd|")]:  # each half needs ten homes of its own
        on = (x != 0) & (kinds == k[4:])
        m = pd.Series(home[on]).groupby(code[on]).nunique().reindex(t.index).fillna(0)
        z = pd.DataFrame({"c": code[on], "h": home[on], "a": np.abs(x[on] * w[on])}).groupby(["c", "h"]).a.sum().groupby(level=0)
        bad = (m < MIN_HOMES) | ((z.max() / z.sum()).reindex(t.index).fillna(1) > MAX_TOP)
        t.loc[bad, [c for c in t.columns if c.startswith("usd|")]] = np.nan
    return t.drop(columns=["homes", "top", "top_leg", "earnings"])


def national():
    npz = np.load(get(NAT + "microcosm_us_2024_calibration.npz"))
    path = get(NAT + "microcosm_us_2024.h5", "e3d0758ca178")
    h, p = load(path, ["household_support_channel"])
    os.remove(path)
    w1, w0 = npz["household_weight"].astype(float), npz["initial_household_weight"].astype(float)
    say("file weights equal the fit's weights:", bool(np.allclose(h["household_weight"], w1, rtol=1e-9)), float(np.abs(h["household_weight"] - w1).max()))
    c = {0: "survey", 1: "copy", 2: "gains copy"}
    kinds = np.array([c[i] for i in p["person_support_clone_index"].astype(int)])
    hkind = np.array([c[i] for i in h["household_support_clone_index"].astype(int)])
    ch = pd.crosstab(pd.Series(p["person_support_channel"]).astype(str), pd.Series(kinds))
    say(ch.to_string())
    return h, p, kinds, hkind, w0, h["household_weight"].astype(float)


def main():
    pd.set_option("display.width", 250)
    say("free disk GB", shutil.disk_usage(os.environ["RUNNER_TEMP"]).free / 1e9)
    res = {"part": PART, "stamped_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "repo": REPO, "revision": REV}
    h, p, kinds, hkind, w0, w1 = national()
    if PART == "p0":
        res["file"] = NAT
        res["study"], (at, x, earn, home, pw, kk) = study(h, p, kinds, hkind, w0, w1, "national")
        states(h, at, x, earn, home, pw, w0[at], kinds).to_csv(f"{OUT}/states.csv")
    else:
        key = pd.MultiIndex.from_arrays([h["household_source_id"].astype(np.int64), h["household_support_clone_index"].astype(int)])
        say("source and copy number name one national home:", bool(key.is_unique))
        first = pd.Series(w1, index=key)
        n_total = w1.sum()
        del p, kinds
        gc.collect()
        for d in ("/usr/local/lib/android", "/usr/share/dotnet", "/opt/ghc", "/opt/hostedtoolcache/CodeQL"):
            subprocess.run(["sudo", "rm", "-rf", d], check=False)
        say("free disk GB", shutil.disk_usage(os.environ["RUNNER_TEMP"]).free / 1e9)
        path = get(CTY + "microcosm_us_2024_acs_local.h5", "27d7f9ce6ce1")
        h, p = load(path, ["household_spine"])
        rel = pd.read_csv(get(CTY + "county_reliability.csv"), usecols=["county_fips", "grade"]).set_index("county_fips").grade
        h["county"] = np.array([int(c) for c in h["county_fips"]])
        c = {0: "survey", 1: "copy", 2: "gains copy"}
        spine = pd.Series(h["household_spine"]).map(lambda v: v.decode() if isinstance(v, bytes) else str(v)).to_numpy()
        acs = spine == "acs_2024_1yr"
        say("spines", dict(pd.Series(spine).value_counts()))
        hkind = np.where(acs, "acs", [c.get(i, "other") for i in np.nan_to_num(h["household_support_clone_index"].astype(float), nan=-1).astype(int)])
        o = np.argsort(h["household_id"], kind="stable")
        at = o[np.searchsorted(h["household_id"][o], p["person_household_id"])]
        kinds = hkind[at]
        say("people of the two sources whose own copy number differs from their home's:", int((~acs[at] & (p["person_support_clone_index"].astype(int) != h["household_support_clone_index"].astype(int)[at])).sum()))
        w1 = h["household_weight"].astype(float)
        k2 = pd.MultiIndex.from_arrays([h["household_source_id"].astype(np.int64), np.nan_to_num(h["household_support_clone_index"].astype(float), nan=-1).astype(int)])
        w0 = np.where(acs, 0.0, first.reindex(k2).to_numpy() * 0.2)
        say("homes with no national weight:", int((~acs & ~np.isfinite(w0)).sum()), "of", int((~acs).sum()), "start total", float(np.nansum(w0)), "national total", float(n_total), "final total", float(w1.sum()))
        w0 = np.nan_to_num(w0)
        res["file"] = CTY
        x = np.nan_to_num(p[FARM].astype(float))
        res["acs_rows_with_an_amount"] = int((x[kinds == "acs"] != 0).sum())
        res["study"], (at, x, earn, home, pw, kk) = study(h, p, kinds, hkind, w0, w1, "county")
        res["counties"], tab, t, hide = counties(h, at, x, earn, home, pw, kinds, rel)
        tab.rename_axis("county_fips").to_csv(f"{OUT}/counties.csv")
        g = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "groups.json")))
        base = {k: w1[hkind == k].sum() / w0[hkind == k].sum() for k in ("survey", "copy", "gains copy")}
        plain = w0[at] * np.array([base.get(k, 0.0) for k in kinds])  # start weights, each half raised as a whole
        code = h["county"][at]
        e = pd.Series(earn * pw).groupby(code).sum()
        e0 = pd.Series((earn - x) * pw).groupby(code).sum()
        alt = pd.Series(x * plain).groupby(code).sum()
        res["plain"] = {"total": legs(x, plain), **{k: legs(x[kinds == k], plain[kinds == k]) for k in ("survey", "copy")}}
        for name, z in (("plain", alt / (e0 + alt).where(e0 + alt > 0)), ("file", t.usd / e.where(e > 0))):
            z = z.dropna()
            res["plain"][f"counties_{name}"] = {"above": {f"{c:g}": int((z > c).sum()) for c in (0.01, 0.05, 0.10)}, "below": {f"-{c:g}": int((z < -c).sum()) for c in (0.01, 0.05, 0.10)}, "p95": float(np.percentile(z, 95)), "p99": float(np.percentile(z, 99))}
        res["groups"] = {}
        people = pd.Series(w1).groupby(h["county"]).sum()
        pool = pd.Series(np.where(acs, 0, w1)).groupby(h["county"]).sum()
        farmhomes = pd.DataFrame({"c": code[x != 0], "h": home[x != 0]}).drop_duplicates()
        for name, ids in (("a", g["a"]), ("b", g["b"])):
            ids = {int(i) for i in ids}
            for lab, m in ((f"{name} yes", t.index.isin(ids)), (f"{name} no", ~t.index.isin(ids))):
                z, on = t[m], np.isin(code, t.index[m]) & (x != 0)
                res["groups"][lab] = {"counties": int(m.sum()), "homes_share": float(people[t.index[m]].sum() / people.sum()), "pool_share": float(pool[t.index[m]].sum() / pool.sum()), "farm_homes": int(farmhomes[farmhomes.c.isin(set(t.index[m]))].h.nunique()), "no_farm_home": int((z.homes == 0).sum()), "earnings_b": float(z.earnings.sum() / 1e9), **({"hidden": True, "net_share_of_earnings_under_1pct": bool(abs((x[on] * pw[on]).sum()) < 0.01 * z.earnings.sum()), "net_share_of_all_farm_under_2pct": bool(abs((x[on] * pw[on]).sum()) < 0.02 * (x * pw).sum())} if thin(on, x, home, pw) else legs(x[on], pw[on])),
                    "over": {f"{c:g}": int((z.share.abs() > c).sum()) for c in (0.01, 0.05, 0.10)}}
        states(h, at, x, earn, home, pw, w0[at], kinds, t, hide).rename_axis("state_fips").to_csv(f"{OUT}/states.csv")
    json.dump(res, open(f"{OUT}/{PART}.json", "w"), indent=1, default=str)
    say("done")


if __name__ == "__main__":
    main()

"""Self-test of cut.py's fill on made-up households. Prints pass or stops."""
import numpy as np, pandas as pd
from cut import ACS, ASEC, MIN_DONORS, by_income, draw, pick, versions

rng = np.random.default_rng(7)


def made(n_nat=6000, n_acs=20000, districts=6, stored=3.0, thin=None, no_old_in_state=False):
    """Richer owners pay more, and districts differ. A few tax-record owners store `stored` times that; the other national owners store nothing."""
    n = n_nat + n_acs; spine = np.where(np.arange(n) < n_nat, ASEC, ACS); d = rng.integers(0, districts, n); old = rng.random(n) < 0.3
    if thin is not None: d[(spine == ACS) & (d == thin)] = (thin + 1) % 3; d[np.flatnonzero(spine == ACS)[:12]] = thin
    if no_old_in_state: old[(spine == ACS) & (d >= 3)] = False
    income = rng.lognormal(11, 0.8, n); income[rng.random(n) < .05] = 0; income[rng.random(n) < .01] = -5000; true = 0.02 * np.maximum(income, 1000) * (1 + d); owner = rng.random(n) < 0.65
    nat = spine == ASEC; channel = np.where(~nat, "acs", np.where(rng.random(n) < 0.45, "asec", "puf_tax_detail")); has = (channel == "puf_tax_detail") & (rng.random(n) < 0.3)
    tax = np.where(owner & (~nat | has), true * np.where(nat, stored, 1), 0.0); tax[~nat & (rng.random(n) < 0.03)] = 0; weight = rng.uniform(1, 100, n); weight[rng.random(n) < .01] = 0
    return pd.DataFrame({"household_id": rng.permutation(n) + 10, "spine": spine, "channel": channel, "district": [f"{x + 1:04d}" for x in d], "state": 1 + (d >= 3), "owner": owner, "old": old, "income": income, "tax": tax, "weight": weight})


# Every donor's chance is its share of the weight, whatever the window and however uneven the weights.
for weights, half in ((np.r_[900., np.full(999, 100 / 999)], .05), (np.ones(30), .25), (np.ones(1000), .05), (rng.uniform(1, 100, 200), .075)):
    m = 400_000; got = np.bincount(pick(np.ones(m), weights, half, rng), minlength=len(weights)) / m; want = weights / weights.sum()
    assert np.abs(got - want).max() < .004 and abs(got[-1] - want[-1]) < .002 and abs(got[0] - want[0]) < .004, (len(weights), half)
# The same with one household to fill, or two of very different weight: over their weight, every donor has its share.
for mine in (np.ones(1), np.array([9., 1.]), np.array([1., 9.])):
    times = 40_000; got = np.zeros(30)
    for _ in range(times): got += np.bincount(pick(mine, np.ones(30), .25, rng), mine / mine.sum(), minlength=30)
    assert np.abs(got / times - 1 / 30).max() < .005, mine
# Near its rank, too: the middle one of three stands for the ranks from 1/3 to 2/3.
i = np.array([pick(np.ones(3), np.ones(1000), .05, rng)[1] for _ in range(5000)]); assert i.min() >= 282 and i.max() <= 717 and i.min() < 330 and i.max() > 670
# Equal incomes: the file's order never matters.
hh = made(); assert (hh.income == 0).sum() > 100; mixed = hh.sample(frac=1, random_state=3); a, b = draw(hh, 0)[0], draw(mixed, 0)[0]
assert (pd.Series(a, hh.household_id.values).loc[mixed.household_id.values].values == b).all(); assert (draw(hh, 1)[0] != a).any() and (draw(hh, 0)[0] == a).all()

before = hh.copy(); out, notes = versions(hh); pd.testing.assert_frame_equal(hh, before); w = hh.weight.values
nat, own, zero = hh.spine.values == ASEC, hh.owner.values, hh.tax.values == 0; survey = hh.channel.values == "asec"; mean = lambda v, m: np.average(v[m], weights=w[m])
for name, v in out.items(): assert (v[~nat] == hh.tax.values[~nat]).all() and (v[~own] == 0).all() and (v[~zero] == hh.tax.values[~zero]).all() and (v >= 0).all(), name
assert (out["survey_half"][nat & ~survey] == hh.tax.values[nat & ~survey]).all() and (out["survey_half"][nat & survey & own & (w > 0)] > 0).mean() > .9 and (out["all_unscaled"][nat & own & zero] == a[nat & own & zero]).all()
# Scaling lands on the ACS average exactly where the fill would pass it, leaves the fill alone where it wouldn't, and gives nothing where stored amounts already pass it.
seen = set()
for stored in (0.0, 0.3, 3.0, 12.0):
    h = made(stored=stored) if stored else made(stored=1).assign(tax=lambda x: np.where(x.spine == ASEC, 0, x.tax)); o, note = versions(h); wt = h.weight.values
    for (name, g), d in ((x, d) for x in (("matched", draw(h, 0)[0]), ("matched_seed1", draw(h, 1)[0])) for d in h.district.unique()):
        m = (h.district == d).values & h.owner.values; na = m & (h.spine.values == ASEC); z = na & (h.tax.values == 0) & (g > 0); avg = lambda v, k: np.average(v[k], weights=wt[k])
        goal, had, full = avg(h.tax.values, m & ~na), avg(h.tax.values, na), avg(np.where(h.tax.values == 0, g, h.tax.values), na); now = avg(o[name], na)
        kind = "above" if had >= goal else "scaled" if full > goal else "free"; seen.add(kind); assert abs(now / {"above": had, "scaled": goal, "free": full}[kind] - 1) < 1e-9, (name, stored, d, kind)
        part = o[name][z] / g[z]; assert np.ptp(part) < 1e-9 and {"above": part.max() == 0, "scaled": 0 < part.mean() < 1, "free": abs(part.mean() - 1) < 1e-12}[kind]
assert seen == {"above", "scaled", "free"}, seen
# Unscaled, the draw gives back the donors' average and follows income within a district.
for d in hh.district.unique():
    m = (hh.district == d).values & own & (w > 0); assert abs(mean(a, m & nat) / mean(hh.tax.values, m & ~nat) - 1) < .1, d
    assert np.corrcoef(np.argsort(np.argsort(a[m & nat])), np.argsort(np.argsort(hh.income.values[m & nat])))[0, 1] > .8, d
# A district with 12 donors uses its own state's, and a state with no older donors uses the nation's.
h3 = made(thin=2); g3, lv = draw(h3, 0); assert lv["state"] == 2 and lv["nation"] == 0; third = (h3.district == "0003").values & (h3.spine == ASEC).values & h3.owner.values & (h3.weight > 0).values
for old in (True, False):
    mine = third & (h3.old.values == old); givers = (h3.spine == ACS).values & (h3.state == 1).values & h3.owner.values & (h3.weight > 0).values & (h3.old.values == old); assert mine.sum() > 50 and np.isin(g3[mine], h3.tax.values[givers]).all()
h4 = made(no_old_in_state=True); g4, lv = draw(h4, 0); assert lv["nation"] == 3; far = (h4.state == 2).values & h4.old.values & (h4.spine == ASEC).values & h4.owner.values & (h4.weight > 0).values
assert np.isin(g4[far], h4.tax.values[(h4.spine == ACS).values & h4.old.values & h4.owner.values & (h4.weight > 0).values]).all() and far.sum() > 50 and (draw(hh, 0)[0][w == 0] == 0).all()
# Row order changes nothing in the versions or the notes, and a file with nothing to draw doesn't break the notes.
x, nx = versions(hh); y, ny = versions(mixed); assert nx == ny and all((pd.Series(x[k], hh.household_id.values).loc[mixed.household_id.values].values == y[k]).all() for k in x)
tiny = pd.concat([made(n_nat=0, n_acs=2000, districts=1), made(n_nat=2000, n_acs=0, districts=1).assign(tax=1.0)]).reset_index(drop=True); tiny["household_id"] = np.arange(len(tiny)); assert versions(tiny)[1]["matched"]["share_of_drawn_dollars_kept"] is None
print("fill self-test pass")

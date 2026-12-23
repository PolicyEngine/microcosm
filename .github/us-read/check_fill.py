"""Self-test of cut.py's fill on made-up households. Prints pass or stops."""
import numpy as np, pandas as pd
from cut import ACS, ASEC, draw, versions

rng = np.random.default_rng(7)


def made(n_nat=6000, n_acs=20000, districts=6, itemizer_amount=3.0, thin=None):
    n = n_nat + n_acs; spine = np.where(np.arange(n) < n_nat, ASEC, ACS); d = rng.integers(0, districts, n)
    if thin is not None: d[(spine == ACS) & (d == thin)] = (thin + 1) % districts; d[np.flatnonzero(spine == ACS)[:12]] = thin
    income = rng.lognormal(11, 0.8, n); true = 0.02 * income * (1 + d)     # richer pay more, and districts differ
    owner = rng.random(n) < 0.65; tax = np.where(owner, true, 0.0); channel = np.where(spine == ACS, "acs", np.where(rng.random(n) < 0.45, "asec", "puf_tax_detail"))
    nat = spine == ASEC; itemizes = nat & (channel == "puf_tax_detail") & (rng.random(n) < 0.3); tax = np.where(nat, np.where(itemizes & owner, true * itemizer_amount, 0.0), tax)
    tax[(spine == ACS) & (rng.random(n) < 0.03)] = 0
    return pd.DataFrame({"spine": spine, "channel": channel, "district": [f"{x + 1:04d}" for x in d], "state": 1 + (d >= 3), "owner": owner, "old": rng.random(n) < 0.3, "income": income, "tax": tax, "weight": rng.uniform(1, 100, n)}), true


hh, true = made(); before = hh.copy(); out, notes = versions(hh); pd.testing.assert_frame_equal(hh, before)
nat, own, zero = hh.spine.values == ASEC, hh.owner.values, hh.tax.values == 0
for name, v in out.items():
    assert (v[~nat] == hh.tax.values[~nat]).all() and (v[~own] == 0).all() and (v[~zero] == hh.tax.values[~zero]).all(), name
survey = hh.channel.values == "asec"; assert (out["survey_half"][nat & ~survey] == hh.tax.values[nat & ~survey]).all() and (out["survey_half"][nat & survey & own] > 0).mean() > 0.9
mean = lambda v, m: np.average(v[m], weights=hh.weight.values[m])
for d in hh.district.unique():
    m = (hh.district == d).values & own; assert mean(out["matched"], m & nat) <= mean(hh.tax.values, m & ~nat) * (1 + 1e-6), d
# Unscaled, the draw gives back the donors' average and follows income within a district.
got, fell = draw(hh, 0); assert fell == 0
for d in hh.district.unique():
    m = (hh.district == d).values & own; assert abs(mean(got, m & nat) / mean(hh.tax.values, m & ~nat) - 1) < 0.08, d
    assert np.corrcoef(np.argsort(np.argsort(got[m & nat])), np.argsort(np.argsort(hh.income.values[m & nat])))[0, 1] > 0.8, d
assert (draw(hh, 0)[0] == got).all() and (draw(hh, 1)[0] != got).any()
# With small stored amounts there is room, so nothing is scaled and matched equals the plain draw.
hh2, _ = made(itemizer_amount=0.3); out2, notes2 = versions(hh2); g2 = draw(hh2, 0)[0]; z2 = (hh2.spine == ASEC).values & hh2.owner.values & (hh2.tax.values == 0)
below = notes2["districts"] - notes2["districts_already_above"] - notes2["matched"]["districts_scaled_down"]; assert below > 0
assert (out2["matched"][z2] <= g2[z2] * (1 + 1e-12)).all()
# A district with 12 donors uses its state's.
hh3, _ = made(thin=2); _, fell3 = draw(hh3, 0); assert fell3 >= 1
print("fill self-test pass", notes, notes2)

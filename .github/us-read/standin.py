"""A stand-in for January's records: December's prepared targets with the homes' rental amounts brought to another level. usage: standin.py <surface> <out> <level|high|state|split>

level: one factor for all gains and one for all losses, so that at the starting weights the country's gains and losses are the IRS's (Table 1.4 losses shared out by returns, Historic Table 2 net), on the target's dollars. That's what January's rental fix aims at.
high: as level, but the gains are higher, so that the country's net starts at 1.5 times the target. A bad case.
state: a factor of its own for each state's gains and losses, so that each state starts on its target. What a new step of the state build could do.
split: first as level. Then, in ACS homes only, a factor of its own for each state's gains and losses, so that the state (with its unchanged CPS homes and tax copies) starts on its target; what leaves a home's rent goes to its taxable interest, tax-exempt interest and dividends in proportion (to taxable interest if it has none), and what rent gains comes out of them, never more than there is. The home's sum stays, as the ACS asks one amount for all of them.
Every row that holds a home's rental income moves by the same dollars: the state and district rental amounts and the total income (AGI) rows of the home. Nothing else changes: no counts, no credits, no deductions.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from common import *

src, out, kind = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]; assert kind in ("level", "high", "state", "split"); out.mkdir(parents=True, exist_ok=True)
rows = json.loads((src / "rows.json").read_text())["rows"]; h = pd.read_parquet(src / "homes.parquet"); M = sparse.csr_matrix(sparse.load_npz(src / "matrix.npz")); M.sort_indices(); w = h.w0.to_numpy(float); n = len(h)
name = [r["name"] for r in rows]; irs = {r["name"]: r for r in json.loads((Path(TREE) / "tools/us_net_income_loss_scales.json").read_text())["rows"]}
state = [i for i, x in enumerate(name) if ".state_broad." in x and x.endswith(".all.rental_royalty_income_amount")]; assert len(state) == 51 and all(name[i] in irs for i in state)
rent = state + [i for i, x in enumerate(name) if ".current_cd." in x and ".rental_royalty_income_amount" in x]; agi = [i for i, x in enumerate(name) if ".adjusted_gross_income" in x]
factor = np.array([rows[i]["target"] / irs[name[i]]["net"] for i in state]); factor = float(np.median(factor))
loss = np.array([53_570_273_000 * irs[name[i]]["returns"] / 9_177_090 * factor for i in state]); net = np.array([irs[name[i]]["net"] * factor for i in state]); gain = net + loss; assert (gain > 0).all()
at = np.full(n, -1); old = np.zeros(n)
for k, i in enumerate(state):
    s = slice(M.indptr[i], M.indptr[i + 1]); c, v = M.indices[s], M.data[s].astype(float); assert (at[c] == -1).all(); at[c] = k; old[c] = v
G = np.array([(w[at == k] * np.maximum(old[at == k], 0)).sum() for k in range(51)]); L = np.array([(w[at == k] * -np.minimum(old[at == k], 0)).sum() for k in range(51)]); assert (G > 0).all() and (L > 0).all()
if kind == "state": up, down = gain / G, loss / L
else: up, down = np.full(51, (gain.sum() + (.5 * net.sum() if kind == "high" else 0)) / G.sum()), np.full(51, loss.sum() / L.sum())
home = np.where(at >= 0, at, 0); new = np.where(old > 0, old * up[home], old * down[home]) * (at >= 0); delta = new - old; data = M.data.astype(np.float64)
for i in rent:
    s = slice(M.indptr[i], M.indptr[i + 1]); c = M.indices[s]; assert np.allclose(data[s], old[c], rtol=1e-6, atol=1), name[i]; data[s] = new[c]
for i in agi: s = slice(M.indptr[i], M.indptr[i + 1]); data[s] += delta[M.indices[s]] * (data[s] != 0)
if kind == "split":
    base = new.copy(); acs = (h.household_spine.astype(str).to_numpy() == "acs_2024_1yr") & (at >= 0); part = lambda sign, who: np.array([(w[(at == k) & who] * np.maximum(sign * base[(at == k) & who], 0)).sum() for k in range(51)])
    Ga, La, Gd, Ld = part(1, acs), part(-1, acs), part(1, ~acs), part(-1, ~acs); up2, down2 = np.maximum(gain - Gd, 0) / Ga, np.maximum(loss - Ld, 0) / La
    PARTS = ("taxable_interest_amount", "tax_exempt_interest_amount", "ordinary_dividends_amount"); have = np.zeros((n, 3))
    for j, m in enumerate(PARTS):
        for i in [i for i, x in enumerate(name) if ".state_broad." in x and x.endswith(".all." + m)]: s = slice(M.indptr[i], M.indptr[i + 1]); have[M.indices[s], j] += data[s]
    have = np.maximum(have, 0); held = have.sum(1); want = np.where(base > 0, base * up2[home], base * down2[home]); out_of_rent = np.where(acs, np.maximum(base - want, -held), 0.0); new = base - out_of_rent
    after = have + out_of_rent[:, None] * np.where(held[:, None] > 0, have / np.where(held > 0, held, 1)[:, None], np.array([1.0, 0, 0])); assert (after > -1e-6).all() and np.allclose(after.sum(1) + new, held + base, atol=.01), "a home's sum changed"
    M.data = data; wide = {}; mine = set(rent); fips, cd = h.state_fips.to_numpy(), h.congressional_district_geoid.astype(str).to_numpy()
    for i, x in enumerate(name):  # state and district rows get the home's new amount; rows by income band keep their homes and move in proportion
        s = slice(M.indptr[i], M.indptr[i + 1])
        if i in mine: data[s] = new[M.indices[s]]
        elif ".adjusted_gross_income" in x: c = M.indices[s]; data[s] -= (after[c, 1] - have[c, 1]) * (data[s] != 0)
        for j, m in enumerate((*PARTS, "qualified_dividends_amount")):
            if m not in x: continue
            q = min(j, 2); c = M.indices[s]; ratio = np.divide(after[c, q], have[c, q], out=np.ones(len(c)), where=have[c, q] > 0); data[s] *= ratio
            if j == 0 and len(c) and (".state_broad." in x or ".current_cd." in x): area = fips if ".state_broad." in x else cd; wide[i] = (area == area[c[0]]) & (held == 0) & (out_of_rent > 0)
    add = sparse.lil_matrix(M.shape)
    for i, m in wide.items(): add[i, np.flatnonzero(m)] = after[m, 0]
    M = sparse.csr_matrix(M + add.tocsr()); M.sort_indices(); data = M.data
    print(f"split: ACS homes' factors for gains {up2.min():.2f}..{up2.max():.2f}, losses {down2.min():.2f}..{down2.max():.2f}; moved out of rent {(w * np.maximum(out_of_rent, 0)).sum()/1e9:.1f} bn, into rent {(w * np.maximum(-out_of_rent, 0)).sum()/1e9:.1f} bn, by state", {name[state[k]].split(".")[4]: (round(float(up2[k]), 2), round(float(down2[k]), 2), round((w * out_of_rent)[at == k].sum() / 1e9, 2)) for k in range(51)})
    print("split: homes touched, of ACS homes with rent", int((out_of_rent != 0).sum()), int((acs & (base != 0)).sum()), "; homes without other investment income that get interest", int(((held == 0) & (out_of_rent > 0)).sum()), "; homes where rent couldn't rise as far as wanted", int((base - want < -held - 1e-6)[acs].sum()))
M.data = data.astype(np.float32); sparse.save_npz(out / "matrix.npz", M)
near = np.where(h.rent_gain > 0, up[home], 1.0), np.where(h.rent_loss < 0, down[home], 1.0); h["rent_gain"], h["rent_loss"] = h.rent_gain * near[0], h.rent_loss * near[1]; h.to_parquet(out / "homes.parquet"); shutil.copy(src / "rows.json", out / "rows.json")
start = np.array([(w * new)[at == k].sum() for k in range(51)]); far = np.abs(start - net) > np.maximum(np.abs(net), 1)
print(kind, f"gains {G.sum()/1e9:.1f} -> {(w*np.maximum(new,0)).sum()/1e9:.1f}, losses {L.sum()/1e9:.1f} -> {-(w*np.minimum(new,0)).sum()/1e9:.1f} bn; net target {net.sum()/1e9:.1f}, start {start.sum()/1e9:.1f}; states out of today's reach at the start {int(far.sum())}: {[name[state[k]].split('.')[4] for k in np.flatnonzero(far)]}; factors up {up.min():.2f}..{up.max():.2f}, down {down.min():.2f}..{down.max():.2f}; total income moves by {(w*delta).sum()/1e9:.1f} bn", flush=True)

"""A stand-in for January's records: December's prepared targets with the homes' rental amounts brought to another level. usage: standin.py <surface> <out> <level|high|state>

level: one factor for all gains and one for all losses, so that at the starting weights the country's gains and losses are the IRS's (Table 1.4 losses shared out by returns, Historic Table 2 net), on the target's dollars. That's what January's rental fix aims at.
high: as level, but the gains are higher, so that the country's net starts at 1.5 times the target. A bad case.
state: a factor of its own for each state's gains and losses, so that each state starts on its target. What a new step of the state build could do.
Every row that holds a home's rental income moves by the same dollars: the state and district rental amounts and the total income (AGI) rows of the home. Nothing else changes: no counts, no credits, no deductions.
"""
import json, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from common import *

src, out, kind = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]; assert kind in ("level", "high", "state"); out.mkdir(parents=True, exist_ok=True)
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
M.data = data.astype(M.dtype); sparse.save_npz(out / "matrix.npz", M)
near = np.where(h.rent_gain > 0, up[home], 1.0), np.where(h.rent_loss < 0, down[home], 1.0); h["rent_gain"], h["rent_loss"] = h.rent_gain * near[0], h.rent_loss * near[1]; h.to_parquet(out / "homes.parquet"); shutil.copy(src / "rows.json", out / "rows.json")
start = np.array([(w * new)[at == k].sum() for k in range(51)]); far = np.abs(start - net) > np.maximum(np.abs(net), 1)
print(kind, f"gains {G.sum()/1e9:.1f} -> {(w*np.maximum(new,0)).sum()/1e9:.1f}, losses {L.sum()/1e9:.1f} -> {-(w*np.minimum(new,0)).sum()/1e9:.1f} bn; net target {net.sum()/1e9:.1f}, start {start.sum()/1e9:.1f}; states out of today's reach at the start {int(far.sum())}: {[name[state[k]].split('.')[4] for k in np.flatnonzero(far)]}; factors up {up.min():.2f}..{up.max():.2f}, down {down.min():.2f}..{down.max():.2f}; total income moves by {(w*delta).sum()/1e9:.1f} bn", flush=True)

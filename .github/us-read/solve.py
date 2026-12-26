"""Solve the test states with the release tool's own calibrate_surface, one loss limit after another, and measure each end.

usage: solve.py <surface> <sealed> <start> <mass> <limit> [<limit> ...]   the first limit is the one the others are compared with
start: dec (rebuilt December start), n1, n2 (dec with 5% random noise a home, two draws), don (dec with the donor file's homes 5% heavier), mix (dec with both, a new draw), end (the file's final weights)
mass:  rest (one home stands for the other states, so that the nation's total is what's kept, as in the build), own (the test states' own total is kept)
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from common import *
import build_us_acs_local_release as T
from microcosm.calibrate import Target, TargetSet
from microcosm.build.target_holdouts import csr_row_measure
from microcosm.calibrate.weight_bound import weight_bound_reference
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

src, clear, start, mass, caps = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], [float(x) for x in sys.argv[5:] if "=" not in x]; opt = {"ratio": "5", "bound": "own", **dict(x.split("=") for x in sys.argv[5:] if "=" in x)}
clear.mkdir(parents=True, exist_ok=True); doc = json.loads((src / "rows.json").read_text()); rows = doc["rows"]; h = pd.read_parquet(src / "homes.parquet"); M = sparse.csr_array(sparse.load_npz(src / "matrix.npz").tocsr()); n = len(h); A = M.astype(np.float64)
w0, w_end = h.w0.to_numpy(float), h.w_end.to_numpy(float); nation, epochs = float(doc["nation"]), int(os.environ.get("EPOCHS", opt.get("epochs", 1500))); spine = h.household_spine.astype(str).to_numpy()
if start in ("n1", "n2"): z = w0 * np.exp(.05 * np.random.default_rng(int(start[1])).standard_normal(n)); w0 = z * (w0.sum() / z.sum())
elif start == "don": z = w0 * np.where(spine == "asec_puf", 1.05, 1.0); w0 = z * (w0.sum() / z.sum())
elif start == "mix": z = w0 * np.where(spine == "asec_puf", 1.05, 1.0) * np.exp(.05 * np.random.default_rng(20270126).standard_normal(n)); w0 = z * (w0.sum() / z.sum())
elif start == "end": w0 = np.maximum(w_end, 1e-6)
else: assert start == "dec"
name, value, lw, loss_weight = [r["name"] for r in rows], np.array([r["target"] for r in rows]), np.array([r["loss_weight"] for r in rows]), doc["loss_weight_sum"]
# The other states: one home no target reads. Their share of the loss: one row beyond every limit, so it pulls nothing but keeps the loss divided by the whole build's weights.
extra = 1 if mass == "rest" else 0; every = len(rows) == doc["all_rows"]; assert not (every and extra); begin = np.append(w0, nation - w0.sum()) if extra else w0; N = n + extra
top = sparse.csr_array((M.data, M.indices, M.indptr), shape=(len(rows), N)); X = sparse.csr_array(sparse.vstack([top, sparse.csr_array(np.ones((1, N), np.float32))], format="csr"))
target = lambda i, nm, v: Target(name=nm, entity="household", measure=csr_row_measure(X, i, N), value=float(v), period=2024, source="published county build of 19 December 2026")
targets = TargetSet([*(target(i, nm, v) for i, (nm, v) in enumerate(zip(name, value))), *(() if every else (target(len(rows), "other_states_share_of_loss", 1.0),))]); weights = lw if every else np.append(lw, loss_weight - lw.sum()); assert every or weights[-1] >= 0
ids = np.arange(N, dtype=np.int64); frame = Frame({"household": pd.DataFrame({"household_id": ids}), "person": pd.DataFrame({"person_id": ids, "person_household_id": ids})}, EntitySchema(group_entities=("household",)), {"household": Weights(begin, WeightKind.CALIBRATED)})

meta = [r["metadata"] for r in rows]; fam, lev, st = np.array([r["family"] for r in rows]), np.array([level(m) for m in meta]), np.array([state_of(m) for m in meta]); unit = np.array([m.get("ledger_measure_unit", "") for m in meta]); pub = np.array([r["end"] for r in rows])
off = lambda e: np.abs(e - value) / np.maximum(np.abs(value), 1); is_rent = np.array(["rental_royalty_income_amount" in x and ".state_broad." in x and not x.startswith("county_") for x in name]); agi_county = np.array([x.startswith("county_") and x.endswith("adjusted_gross_income") for x in name]); amounts = (fam == "irs_soi") & (lev == "state") & (unit == "usd")
hs = h.state_fips.to_numpy(int); hc = h.county_fips_2023.astype(int).to_numpy(); V = {int(s): A[[int(np.flatnonzero(is_rent & (st == s))[0])]].toarray()[0] for s in (9, 34, 36) if (is_rent & (st == s)).any()}; rental = sum(V.values()); net = (h.rent_gain + h.rent_loss).to_numpy()
# A home's gains and losses by tax unit when all its units file; else its filers' net amount.
whole = np.abs(rental - net) <= 1e-6 * np.maximum(1, np.abs(net)) + .51; gain, loss = np.where(whole, h.rent_gain, np.maximum(rental, 0)), np.where(whole, h.rent_loss, np.minimum(rental, 0))
plain = lambda x: {str(k): plain(v) for k, v in x.items()} if isinstance(x, dict) else [plain(v) for v in x] if isinstance(x, (list, tuple)) else x.item() if isinstance(x, np.generic) else x
kish = lambda w: float(w.sum() ** 2 / (w ** 2).sum()) if len(w) and w.sum() > 0 else None

def measure(w, base=None):
    e = A @ w; o = off(e); out = {"rental": {}, "states": {}, "rental_by_county": {int(c): [float(g), float(l), float(x)] for c, g, l, x in pd.DataFrame({"c": hc, "g": gain * w, "l": loss * w, "x": w})[np.isin(hs, list(V))].groupby("c")[["g", "l", "x"]].sum().itertuples()}, "rental_split_exact_share": float(np.abs(rental[whole]).dot(w[whole]) / np.abs(rental).dot(w))}
    for s in V:
        k = hs == s; q = int(np.flatnonzero(is_rent & (st == s))[0]); big = np.sort(w[k])[::-1]; r = k & (rental != 0)
        out["rental"][s] = {"target": value[q], "end": e[q], "off": e[q] - value[q], "gains": float(gain[k] @ w[k]), "losses": float(loss[k] @ w[k])}
        out["states"][s] = {"weight": float(w[k].sum()), "effective_homes": kish(w[k]), "homes": int(k.sum()), "effective_homes_with_rental": kish(w[r]), "homes_with_rental": int(r.sum()), "weight_with_rental": float(w[r].sum()), "weight_with_gain": float(w[k & (rental > 0)].sum()), "weight_with_loss": float(w[k & (rental < 0)].sum()),
                            "largest_weight": float(big[0]), "top5_share": float(big[:5].sum() / big.sum()), "top1pct_share": float(big[:max(1, len(big) // 100)].sum() / big.sum()), "homes_at_5x": int((w[k] / w0[k] > 4.99).sum()), "weight_at_5x": float(w[k][w[k] / w0[k] > 4.99].sum()), "homes_under_1pct_of_start": int((w[k] / w0[k] < .01).sum()),
                            "farm_rent": float(h.farm_rent_income.to_numpy()[k] @ w[k]), "farm_operating": float(h.farm_operations_income.to_numpy()[k] @ w[k]), "donor_share": float(w[k & (spine == "asec_puf")].sum() / w[k].sum())}
    out["counties_over_5pct_on_total_income"] = {"n": int((o[agi_county] > .05).sum()), "of": int(agi_county.sum()), "largest": float(o[agi_county].max()), "which": [name[i][7:12] for i in np.flatnonzero(agi_county & (o > .05))]}
    out["state_amounts_over_10pct"] = {name[i]: float((e[i] - value[i]) / max(abs(value[i]), 1)) for i in np.flatnonzero(amounts & (o > .10))}
    out["rows_within"] = {str(c): int((o <= c).sum()) for c in (.001, .01, .05, .1)}; out["loss_uncapped"] = float(lw @ o / loss_weight); out["median_off"] = float(np.median(o))
    for tag, b in (("published", pub), *((("first_limit", base["e"]),) if base else ())):
        ob = off(b); g = np.abs(np.log(np.maximum(e, 1) / np.maximum(b, 1))); out[f"against_{tag}"] = {**{f"left_{int(c * 100)}pct": {name[i]: [float(ob[i]), float(o[i])] for i in np.flatnonzero((ob <= c) & (o > c))} for c in (.01, .05, .1)}, "came_within_1pct": int(((ob > .01) & (o <= .01)).sum()), "was_within_1pct_now_over_5pct": [name[i] for i in np.flatnonzero((ob <= .01) & (o > .05))], "median_abs_log_gap": float(np.median(g)), "max_abs_log_gap_other_rows": float(g[~is_rent].max()), "worst_other_rows": {name[i]: float(g[i]) for i in np.argsort(-np.where(is_rent, 0, g))[:12]}}
    if base:
        dw = w - base["w"]; out["change_in_rental"] = {}
        for s in V:
            k = hs == s; d = rental[k] * dw[k]; tot = d.sum(); by = pd.Series(d).groupby(hc[k]).sum(); at0 = pd.Series(rental[k] * base["w"][k]).groupby(hc[k]).sum(); now = pd.Series(rental[k] * w[k]).groupby(hc[k]).sum(); ho = np.sort(d)[:: -1 if tot > 0 else 1]; b2 = by.sort_values(ascending=tot < 0)
            pe = pd.Series(np.ones(k.sum())).groupby(hc[k]); wt = pd.Series(w[k]).groupby(hc[k]).sum()
            out["change_in_rental"][s] = {"total": float(tot), "from_gains": float(gain[k] @ dw[k]), "from_losses": float(loss[k] @ dw[k]), "largest_county": int(b2.index[0]), "largest_county_share": float(b2.iloc[0] / tot), "largest_county_share_of_weight": float(wt[b2.index[0]] / wt.sum()), "top3_counties_share": float(b2.iloc[:3].sum() / tot), "counties_for_half": int((b2.cumsum() / tot < .5).sum() + 1), "counties": int(len(by)), "top1_home_share": float(ho[0] / tot), "top10_homes_share": float(ho[:10].sum() / tot), "top100_homes_share": float(ho[:100].sum() / tot), "homes_moving_it_that_way": int((np.sign(d) == np.sign(tot)).sum()), "by_county": {int(c): [float(at0[c]), float(now[c]), float(wt[c])] for c in by.index}}
    return e, out

given = {} if opt["bound"] == "own" else {"weight_bound": {"max_weight_reference": weight_bound_reference(begin, "mean") if opt["bound"] == "mean" else weight_bound_reference(begin, "group_mean", groups=(hs if opt["bound"] == "state_mean" else h.congressional_district_geoid.to_numpy()))}}; assert not (given and extra)
if "share" in opt:
    # One home may hold at most this part of its county's target for total income (test only: the release tool has no such option).
    assert opt["bound"] == "own"; q = np.flatnonzero(agi_county); K = A[q]; inc = np.abs(K).T @ np.ones(len(q)); aim = (K != 0).astype(np.float64).T @ np.abs(value[q]); big = inc > 0
    most = np.full(n, np.inf); most[big] = float(opt["share"]) * aim[big] / inc[big]; assert (np.diff(sparse.csc_array(K).indptr) <= 1).all(); given = {"weight_bound": {"max_weight_reference": np.minimum(begin, np.append(most, np.inf)[:N] / float(opt["ratio"]))}}
    if "atleast" in opt: few = np.bincount(hc, weights=(inc > 0).astype(float)); most[few[hc] < float(opt["atleast"])] = np.inf; given = {"weight_bound": {"max_weight_reference": np.minimum(begin, most / float(opt["ratio"]))}}
pull = {}
if "anchor" in opt:
    # The same idea with options the release tool has (--l2-lambda, --l2-anchor, --l2-anchor-weights): a very weak penalty that is felt only by homes that could hold more than this part of their county's target.
    assert "share" not in opt and opt["bound"] == "own"; q = np.flatnonzero(agi_county); K = A[q]; inc = np.abs(K).T @ np.ones(len(q)); aim = (K != 0).astype(np.float64).T @ np.abs(value[q]); big = inc > 0; most = np.full(n, np.inf); most[big] = float(opt["anchor"]) * aim[big] / inc[big]
    few = np.bincount(hc, weights=big.astype(float)); lam, kappa = float(opt.get("lam", 1e-8)), float(opt.get("kappa", .1)); held = (float(opt["ratio"]) * w0 > most) & (few[hc] >= float(opt.get("atleast", 0)))
    if "only" in opt: held &= hc == int(opt["only"])
    size = (np.abs(A).T @ (lw / np.maximum(np.abs(value), 1))) / loss_weight; d = begin.copy(); d[:n][held] = np.sqrt(2 * lam * most[held] / (N * kappa * size[held])); pull = {"l2_lambda": lam, "l2_anchor": {"l2_anchor": "county_share", "l2_anchor_weights": d}}
    pulled = {"homes": int(held.sum()), "counties": int(len(np.unique(hc[held]))), "started_above": int((w0 > most)[held].sum()), "smallest_number": float(d.min())}
if "county" in opt:
    # The county income rows (total income and returns) count this many times as much, renormalised (test only: the release tool's multiplier takes a whole family, state and county rows together).
    assert every; z = weights * np.where((fam == "irs_soi") & (lev == "county"), float(opt["county"]), 1.0); weights = z * (weights.sum() / z.sum())
if "counties" in opt:
    # Every county row (income, returns, people, homes) counts this many times as much, renormalised (test only: the release tool has no multiplier by level).
    assert every and "county" not in opt; z = weights * np.where(lev == "county", float(opt["counties"]), 1.0); weights = z * (weights.sum() / z.sum())
if "rule" in opt and "entity" in rows[0]:
    # Another weight rule the release tool declares, with its own family multiplier: options of the tool, no new code.
    S = specs(rows); z = np.asarray(T.county_surface.target_loss_weights(S, {}), float); assert every and np.allclose(z / z.sum(), lw / lw.sum(), rtol=1e-6); weights = np.asarray(T.county_surface.target_loss_weights(S, {"irs_soi": float(opt["soi"])} if "soi" in opt else {}, rule=opt["rule"]), float)
# The held-out county rows (heldout.py): never in the solve, only scored, after every batch and at the end.
HM = sparse.csr_array(sparse.load_npz(src / "held.npz").tocsr()).astype(np.float64) if (src / "held.npz").exists() else None; hd = json.loads((src / "held.json").read_text()) if HM is not None else {"held": [], "parents": []}; hr = hd["held"]; hv = np.array([r["value"] for r in hr]); hu = np.array([r["holdout_unit"].split("|")[1] for r in hr]); trace, held_end = [], {}
def score(w):
    x = off(A @ w); g = np.abs(HM @ w - hv) / np.maximum(np.abs(hv), 1) if HM is not None else np.zeros(0); each = {"all": np.ones(len(g), bool), **{k: hu == k for k in np.unique(hu)}}
    return {"trained_counties_over_5pct_on_total_income": int((x[agi_county] > .05).sum()), "trained_rows_over_5pct": int((x > .05).sum()), "held_out": {k: {"n": int(q.sum()), "mean": float(g[q].mean()), "median": float(np.median(g[q])), "p90": float(np.quantile(g[q], .9)), "max": float(g[q].max()), "within_5pct": int((g[q] <= .05).sum()), "within_10pct": int((g[q] <= .1).sum()), "within_20pct": int((g[q] <= .2).sum())} for k, q in each.items() if q.any()}}
def after_batch(w, done):
    w = np.asarray(w, float)[:n]; trace.append({"epochs": int(done), **score(w)}); json.dump(trace, open(clear / "trace.json", "w"), indent=1)
    if (clear / "keep").exists(): np.savez_compressed(clear / "latest.npz", w=w.astype(np.float32), epochs=done)
base, table = None, [name, value, A @ w0, pub]; res = {"start": start, "mass": mass, "options": opt, "homes": n, "rows": len(rows), "nonzeros": int(M.nnz), "own_mass_start": float(w0.sum()), "own_mass_published_end": float(w_end.sum()), "limits": {}}
res["at_start"], res["published_file"] = measure(w0)[1], measure(w_end)[1]; o0 = off(A @ w0); res["rows_starting_beyond_10x"] = {name[i]: float(o0[i]) for i in np.flatnonzero(o0 > 10)}
for cap in caps:
    t0 = time.time(); H = T.HISTORICAL_PENALTY
    r, done = T.calibrate_surface(frame, targets, epochs=epochs, epoch_batch=int(opt.get("eb", 400)), max_weight_ratio=float(opt["ratio"]), target_loss_cap=cap, l2_lambda=pull.get("l2_lambda", 0.0), l2_anchor=pull.get("l2_anchor"), l2_basis=H["l2_basis"], mass_parametrization=H["mass_parametrization"], seed=0, target_loss_weights=weights, on_batch=after_batch, **given)
    assert done == epochs and not r.problem.skipped; w = np.asarray(r.weights, float)[:n]; e, m = measure(w, base); m["seconds"] = time.time() - t0; m["epochs"] = epochs; m["share_limit"] = {"homes_it_binds_first": int((most < float(opt["ratio"]) * w0).sum()), "homes_started_above_it": int((w0 > most).sum()), "weight_taken_at_the_start": float(np.maximum(w0 - most, 0).sum()), "homes_at_it_at_the_end": int((w > .999 * most).sum())} if "share" in opt else None; m["own_mass"] = float(w.sum()); m["anchor"] = {**pulled, "above_their_share_at_the_end": int((w > most)[held].sum())} if "anchor" in opt else None
    m["correlation_with_published_weights"] = float(np.corrcoef(np.log(np.maximum(w, 1e-3) / w0), np.log(np.maximum(w_end, 1e-3) / w0))[0, 1]); res["limits"][f"{cap:g}"] = m; table.append(e)
    if HM is not None:
        held_end[f"end_{cap:g}"] = HM @ w; m["held_out"] = {k: v for k, v in T.county_surface.score_county_holdout([*hr, *hd["parents"]], sparse.csr_array(HM.astype(np.float32)), design_weights=w0, final_weights=w, cap=cap).items() if k != "targets"}; m["held_out_short"] = score(w)["held_out"]; pd.DataFrame({"name": [x["name"] for x in hr], "unit": [x["holdout_unit"] for x in hr], "target": hv, "start": HM @ w0, "published": HM @ w_end, **held_end}).to_csv(clear / "held-ends.tsv", sep="\t", index=False)
    base = base or {"w": w, "e": e}; np.savez_compressed(clear / f"w-{cap:g}.npz", w=w.astype(np.float32)) if (clear / "keep").exists() else None; (clear / "latest.npz").unlink(missing_ok=True)
    json.dump(plain(res), open(clear / "result.json", "w"), indent=1); pd.DataFrame(dict(zip(["name", "target", "start", "published", *(f"end_{c:g}" for c in caps[:len(table) - 4])], table))).to_csv(clear / "rows.tsv", sep="\t", index=False); print(f"limit {cap:g} done, {m['seconds']:.0f} s", flush=True)

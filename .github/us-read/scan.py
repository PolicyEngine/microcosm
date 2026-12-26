"""Solve the three states under one set of settings after another, and trace the solve. Everything goes to the sealed folder.

usage: scan.py <surface> <sealed> <start> <mass> <variant> ...
variant: comma list of eb=<steps a batch>, cap=, ratio=, bound=(own|mean|state_mean|district_mean), epochs=, lr=, softmax=1, chi=<l2 lambda, chi square>, rec=<l2 lambda, record>, rent=<times the three rental rows' loss weight>, rule=<another declared weight rule, needs the whole country's rows beside the surface>, share=<largest part of a county's total income one home may hold>, probe=1
"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import sparse
from common import *
import build_us_acs_local_release as T
import microcosm.calibrate.solve as MS
from microcosm.calibrate import Target, TargetSet
from microcosm.calibrate.weight_bound import weight_bound_reference
from microcosm.build.target_holdouts import csr_row_measure
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

src, clear, start, mass, variants = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5:]
clear.mkdir(parents=True, exist_ok=True); doc = json.loads((src / "rows.json").read_text()); rows = doc["rows"]; h = pd.read_parquet(src / "homes.parquet"); M = sparse.csr_array(sparse.load_npz(src / "matrix.npz").tocsr()); n = len(h); A = M.astype(np.float64); C = sparse.csc_array(A)
w0, w_end, spine = h.w0.to_numpy(float), h.w_end.to_numpy(float), h.household_spine.astype(str).to_numpy()
if start in ("n1", "n2"): z = w0 * np.exp(.05 * np.random.default_rng(int(start[1])).standard_normal(n)); w0 = z * (w0.sum() / z.sum())
elif start == "don": z = w0 * np.where(spine == "asec_puf", 1.05, 1.0); w0 = z * (w0.sum() / z.sum())
else: assert start == "dec"
name, value, lw, total_lw = [r["name"] for r in rows], np.array([r["target"] for r in rows]), np.array([r["loss_weight"] for r in rows]), doc["loss_weight_sum"]; scale = np.maximum(np.abs(value), 1); at = {x: i for i, x in enumerate(name)}
extra = 1 if mass == "rest" else 0; assert mass in ("rest", "own"); begin = np.append(w0, doc["nation"] - w0.sum()) if extra else w0; N = n + extra
top = sparse.csr_array((M.data, M.indices, M.indptr), shape=(len(rows), N)); X = sparse.csr_array(sparse.vstack([top, sparse.csr_array(np.ones((1, N), np.float32))], format="csr")); ids = np.arange(N, dtype=np.int64)
targets = TargetSet([*(Target(name=nm, entity="household", measure=csr_row_measure(X, i, N), value=float(v), period=2024, source="published county build of 19 December 2026") for i, (nm, v) in enumerate(zip(name, value))), Target(name="other_states_share_of_loss", entity="household", measure=csr_row_measure(X, len(rows), N), value=1.0, period=2024, source="none")])
frame = Frame({"household": pd.DataFrame({"household_id": ids}), "person": pd.DataFrame({"person_id": ids, "person_household_id": ids})}, EntitySchema(group_entities=("household",)), {"household": Weights(begin, WeightKind.CALIBRATED)})
one = lambda s, k: next(i for i, x in enumerate(name) if x.endswith(f".state_broad.{s}.all.{k}") and not x.startswith("county_"))
AB = {"ny": 36, "nj": 34, "ct": 9}; RENT = {s: one(s, "rental_royalty_income_amount") for s in AB}; AGI = {s: one(s, "adjusted_gross_income") for s in AB}; POP = {s: at[f"pop_state_{f:02d}"] for s, f in AB.items()}
hs = h.state_fips.to_numpy(int); hc = h.county_fips_2023.astype(int).to_numpy(); agi = np.asarray(sum(A[[i]].toarray()[0] for i in AGI.values())); rental = np.asarray(sum(A[[i]].toarray()[0] for i in RENT.values()))
county = {int(x[7:12]): i for i, x in enumerate(name) if x.startswith("county_") and x.endswith("adjusted_gross_income")}; miss = lambda e: (e - value) / scale; dec = miss(A @ w_end); kish = lambda w: float(w.sum() ** 2 / (w ** 2).sum())
plain = lambda x: {str(k): plain(v) for k, v in x.items()} if isinstance(x, dict) else [plain(v) for v in x] if isinstance(x, (list, tuple)) else x.item() if isinstance(x, np.generic) else x
short = lambda x: x.replace("irs_soi.ty2023.historic_table_2.", "").replace("census_pep.v2025.cy2024.state_resident_population_age_bands.", "age.")

# The homes to watch: those that weigh most in the total income of the counties that end far off, by the published weights.
watch = sorted({int(j) for c in (34015, 34003, 34025) for j in np.flatnonzero(hc == c)[np.argsort(-np.abs(agi * w_end)[hc == c])[:3]]}); trace = {}
raw_loss, raw_apply = MS._relative_error_loss, MS._apply_constraint
def loss_hook(estimate, *a, **k): trace["e"].append(estimate.detach().numpy().astype(np.float64).copy()); return raw_loss(estimate, *a, **k)
def apply_hook(matrix, weights): trace["w"].append(weights.detach().numpy()[watch].astype(np.float64).copy()); return raw_apply(matrix, weights)
MS._relative_error_loss, MS._apply_constraint = loss_hook, apply_hook

def pulls(j, lo, hi, weights, cap):
    """Each target's mean pull on home j's log weight over epochs lo to hi: up is positive. Shares are of the sum of all pulls' sizes."""
    k, v = C.indices[C.indptr[j]:C.indptr[j + 1]], C.data[C.indptr[j]:C.indptr[j + 1]]; E = np.array(trace["e"][lo:hi])[:, k]; W = np.array(trace["w"][lo:hi])[:, watch.index(j)]; m = (E - value[k]) / scale[k]
    p = (-(np.sign(m) * (np.abs(m) < cap)) * (weights[k] * v / scale[k]) * W[:, None]).mean(axis=0) / total_lw; size = np.abs(p).sum(); o = np.argsort(-np.abs(p))[:14]
    return {"net_over_size": float(p.sum() / size) if size else 0.0, "size": float(size), "by_target": {short(name[k[q]]): float(p[q] / size) for q in o}}

res = {"start": start, "mass": mass, "december_misses_over_5pct": {c: float(dec[i]) for c, i in county.items() if abs(dec[i]) > .05}, "variants": {}}; first = None
for text in variants:
    o = {"cap": "200", "ratio": "5", "bound": "own", "epochs": "1500", "lr": "0.02"}; o.update(x.split("=") for x in text.split(",")); t0 = time.time(); trace.update(e=[], w=[]); H = T.HISTORICAL_PENALTY; cap = float(o["cap"]); T.SOLVER_LEARNING_RATE = float(o["lr"])
    use = lw.copy(); use[list(RENT.values())] *= float(o.get("rent", 1)); full = total_lw
    if "rule" in o: S = json.loads((src.parent / "whole" / "rows.json").read_text())["rows"]; W = np.asarray(T.county_surface.target_loss_weights(specs(S), {}, rule=o["rule"]), float); by = dict(zip([r["name"] for r in S], W)); use = np.array([by[x] for x in name]); full = float(W.sum())
    weights = np.append(use, full - use.sum()); bound = None
    if o["bound"] != "own": bound = {"max_weight_reference": np.full(N, doc["nation"] / 1875610) if o["bound"] == "mean" else weight_bound_reference(begin, "group_mean", groups=(hs if o["bound"] == "state_mean" else h.congressional_district_geoid.to_numpy()))}
    if "share" in o:
        most = np.full(n, np.inf); big = np.isin(hc, list(county)) & (np.abs(agi) > 0); most[big] = float(o["share"]) * np.array([value[county[c]] for c in hc[big]]) / np.abs(agi[big]); ref = np.minimum(begin, np.append(most, np.inf)[:N] / float(o["ratio"])); bound = {"max_weight_reference": ref}
    r, done = T.calibrate_surface(frame, targets, epochs=int(o["epochs"]), epoch_batch=int(o.get("eb", 400)), max_weight_ratio=float(o["ratio"]), target_loss_cap=cap, l2_lambda=float(o.get("chi", o.get("rec", 0))), l2_basis="chi_square" if "chi" in o else H["l2_basis"], mass_parametrization="softmax" if "softmax" in o else H["mass_parametrization"], seed=0, target_loss_weights=weights, weight_bound=bound)
    assert not r.problem.skipped; w = np.asarray(r.weights, float)[:n]; e = A @ w; m = miss(e); a = np.abs(m); E = np.array(trace["e"]); f = {}
    f["rental_off_bn"] = {s: float((e[i] - value[i]) / 1e9) for s, i in RENT.items()}; f["state_income_miss"] = {s: float(m[i]) for s, i in AGI.items()}; f["counties_over_5"] = {c: float(m[i]) for c, i in county.items() if a[i] > .05}; f["counties_over_15"] = [c for c, i in county.items() if a[i] > .15]
    f["rule6_further_by_10_points"] = {c: [float(dec[i]), float(m[i])] for c, i in county.items() if abs(dec[i]) > .05 and a[i] - abs(dec[i]) > .10}; f["rule6_from_5_to_over_15"] = {c: [float(dec[i]), float(m[i])] for c, i in county.items() if abs(dec[i]) <= .05 and a[i] > .15}
    rent = list(f["rental_off_bn"].values()); f["rules"] = {"3": all(abs(x) <= 2 for x in rent) and sum(map(abs, rent)) < 5, "4": all(abs(x) <= .005 for x in f["state_income_miss"].values()), "5": len(f["counties_over_5"]) <= 5, "6": not f["rule6_further_by_10_points"] and not f["rule6_from_5_to_over_15"]}; f["all_four"] = all(f["rules"].values())
    f["homes"] = {s: kish(w[hs == q]) for s, q in AB.items()}; f["homes_with_rental"] = {s: kish(w[(hs == q) & (rental != 0)]) for s, q in AB.items()}; f["gains_losses_bn"] = {s: [float(np.maximum(rental, 0)[hs == q] @ w[hs == q] / 1e9), float(np.minimum(rental, 0)[hs == q] @ w[hs == q] / 1e9)] for s, q in AB.items()}; f["within"] = {str(c): int((a <= c).sum()) for c in (.001, .01, .05, .1)}
    f["state_amounts_over_10"] = {short(name[i]): float(m[i]) for i, x in enumerate(rows) if x["family"] == "irs_soi" and level(x["metadata"]) == "state" and x["metadata"].get("ledger_measure_unit") == "usd" and ".all." in x["name"] and a[i] > .1}; f["left_1pct_since_first"] = None if first is None else int(((first <= .01) & (a > .01)).sum())
    last = E[-200:]; f["last_200_epochs_miss"] = {short(name[i]): [float(x) for x in np.percentile((last[:, i] - value[i]) / scale[i], [0, 50, 100])] for i in (*AGI.values(), *POP.values(), *RENT.values(), county[34015])}; f["own_mass"] = float(w.sum()); f["ends"] = [float(x) for x in e]; f["donor_share"] = {s: [float(x[(hs == q) & (spine == "asec_puf")].sum() / x[hs == q].sum()) for x in (w0, w_end, w)] for s, q in AB.items()}; f["farm_bn"] = {s: [[float(h[c].to_numpy(float)[hs == q] @ x[hs == q] / 1e9) for c in ("farm_rent_income", "farm_operations_income")] for x in (w_end, w)] for s, q in AB.items()}; f["largest_weight"] = {s: [float(w_end[hs == q].max()), float(w[hs == q].max())] for s, q in AB.items()}; f["largest_of_own_start"] = float((w / w0).max())
    if bound and "max_weight_reference" in bound: top_w = float(o["ratio"]) * bound["max_weight_reference"][:n]; f["pulled_down_at_start"] = {"homes": int((w0 > top_w).sum()), "weight_moved_share": float(np.maximum(w0 - top_w, 0).sum() / w0.sum()), "at_the_bound_at_the_end": int((w > .999 * top_w).sum())}
    f["seconds"] = time.time() - t0
    if "probe" in o:
        k = len(E); f["trace"] = {short(name[i]): [float(x) for x in (E[::25, i] - value[i]) / scale[i]] for i in (*AGI.values(), *POP.values(), *RENT.values(), *(county[c] for c in (34015, 34003, 34025)))}
        f["watched"] = [{"county": int(hc[j]), "kind": str(spine[j]), "people": int(h["size"].iloc[j]), "farm": [float(h.farm_rent_income.iloc[j]), float(h.farm_operations_income.iloc[j])], "stored_rental": float(h.rental_income.iloc[j]), "weight": {"start": float(w0[j]), "december": float(w_end[j]), "now": float(w[j])}, "share_of_county_income": {"start": float(agi[j] * w0[j] / (A[[county[int(hc[j])]]] @ w0)[0]), "december": float(agi[j] * w_end[j] / (A[[county[int(hc[j])]]] @ w_end)[0]), "now": float(agi[j] * w[j] / e[county[int(hc[j])]])}, "share_of_county_target_now": float(agi[j] * w[j] / value[county[int(hc[j])]]),
                         "amounts": {short(name[q]): float(x) for q, x in zip(C.indices[C.indptr[j]:C.indptr[j + 1]], C.data[C.indptr[j]:C.indptr[j + 1]])}, "weight_by_epoch": [float(x) for x in np.array(trace["w"])[::25, i]], "pull_first_epoch": pulls(j, 0, 1, use, cap), "pull_epochs_1_100": pulls(j, 0, 100, use, cap), "pull_epochs_401_800": pulls(j, 400, 800, use, cap), "pull_last_200": pulls(j, k - 200, k, use, cap)} for i, j in enumerate(watch)]
    first = a if first is None else first; res["variants"][text] = f; json.dump(plain(res), open(clear / "scan.json", "w"), indent=1); print(text, "done", f"{f['seconds']:.0f} s", flush=True)

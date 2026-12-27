"""One solve of December's state and district targets with the release tool's own functions. usage: pairs.py <surface> <clear> <start> <ordinary|placebo|option> [steps]

start: dec (December's own start), n1, n2 (5% random noise a home, two draws), don (donor file's homes 5% heavier), mix (both, seed 20270126)
option: --net-income-scale-rows rental --net-income-scale-cap 10; ordinary: today's settings; placebo: today's settings with the 51 state rental rows' weights times 1.001. Nothing else differs.
result.json records what went in (hashes, settings, commit, job) before the solve; rows.tsv.gz holds each row's own weight, scale and limit. The option doesn't start when a failing rental row of the ordinary solve is out of its reach (condition 4 in RULE.md).
"""
import hashlib, json, os, platform, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd
from scipy import sparse
from common import *
import build_us_acs_local_release as T
from microcosm.calibrate import Target, TargetSet, default_target_loss_scales
from microcosm.calibrate.target_loss_rules import single_cap_equivalent
import microcosm.calibrate as kernel
from microcosm.build.target_holdouts import csr_row_measure
from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

src, clear, start, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]; steps = int(sys.argv[5]) if len(sys.argv) > 5 else 1500; assert mode in ("ordinary", "placebo", "option"); clear.mkdir(parents=True, exist_ok=True); t0 = time.time()
rows = json.loads((src / "rows.json").read_text())["rows"]; h = pd.read_parquet(src / "homes.parquet"); M = sparse.csr_array(sparse.load_npz(src / "matrix.npz").tocsr()); n = len(h)
name, value = [r["name"] for r in rows], np.array([r["target"] for r in rows], float); before = np.array([r["loss_weight"] for r in rows], float)
w0, w_end = h.w0.to_numpy(float), h.w_end.to_numpy(float); donor = h.household_spine.astype(str).to_numpy() == "asec_puf"; noise = lambda seed: np.exp(.05 * np.random.default_rng(seed).standard_normal(n)); same = lambda z: z * (w0.sum() / z.sum())
begin = {"dec": lambda: w0, "n1": lambda: same(w0 * noise(1)), "n2": lambda: same(w0 * noise(2)), "don": lambda: same(w0 * np.where(donor, 1.05, 1.0)), "mix": lambda: same(w0 * np.where(donor, 1.05, 1.0) * noise(20270126))}[start]()
weights, cap, scales, report = before, 1.0, None, None
digest = lambda v: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest(); lines = lambda v: hashlib.sha256("\n".join(v).encode()).hexdigest(); begin_sha = digest(begin)
rent = np.array([".state_broad." in x and x.endswith(".all.rental_royalty_income_amount") for x in name]); assert rent.sum() == 51 and len(set(name)) == len(name)
row_scale = default_target_loss_scales(value); default = row_scale.copy(); row_cap = np.ones(len(name))
if mode == "placebo": weights = np.where(rent, before * 1.001, before)
row_weight = weights
if mode == "option":
    args = SimpleNamespace(net_income_scale_rows="rental", net_income_scale_cap=10.0, target_loss_cap=1.0, county_rows_target_loss_cap=None); S = specs(rows) if "entity" in rows[0] else [SimpleNamespace(name=a, value=b, period=2024, metadata={}) for a, b in zip(name, value)]
    income = T._net_income_scales(args, S); stamp = {}; after = income.adjust(S, before, stamp); loss = T.release_target_loss_caps(args, None, S, after, income); weights, cap, scales = loss["weights"], loss["cap"], loss["scales"]; at0 = M.astype(np.float64) @ begin
    row_weight, row_scale, row_cap = after, income.scales, loss["row_caps"]; one = single_cap_equivalent(row_cap, weights=row_weight, scales=row_scale); assert one.cap == cap and np.array_equal(one.weights, weights) and np.array_equal(one.scales, scales)
    first = pd.read_csv(clear.parent / "ordinary" / "rows.tsv.gz", sep="\t", float_precision="round_trip").set_index("name").loc[name]; agi = {x.replace(".all.adjusted_gross_income", ".all.rental_royalty_income_amount"): t for x, t in zip(name, value) if ".state_broad." in x and x.endswith(".all.adjusted_gross_income")}
    irs = {r["name"]: r for r in json.loads((Path(TREE) / "tools/us_net_income_loss_scales.json").read_text())["rows"]}; written = {i: abs(value[i]) * (irs[name[i]]["net"] + 2 * 53_570_000_000 * irs[name[i]]["returns"] / 9_177_090) / abs(irs[name[i]]["net"]) for i in np.flatnonzero(rent)}  # B as condition 2 writes it
    limit = {i: min(2e9, .001 * agi[name[i]], .1 * b) for i, b in written.items()}; far = [name[i] for i in limit if abs(first.end.iloc[i] - value[i]) > limit[i] and abs(at0[i] - value[i]) > 10 * written[i]]
    print(f"rental rows beyond their limit in the ordinary solve and out of the option's reach: {len(far)}", flush=True); assert not far or steps != 1500, far
    report = {"stamp": stamp, "receipt": loss["receipt"], "listed": {name[i]: {"target": value[i], "scale": float(income.scales[i]), "weight_before": float(before[i]), "weight_after": float(after[i]), "cap": float(loss["row_caps"][i]), "start": float(at0[i]), "out_of_reach": bool(abs(at0[i] - value[i]) > loss["row_caps"][i] * income.scales[i])} for i in income.indices}}
ids = np.arange(n, dtype=np.int64); frame = Frame({"household": pd.DataFrame({"household_id": ids}), "person": pd.DataFrame({"person_id": ids, "person_household_id": ids})}, EntitySchema(group_entities=("household",)), {"household": Weights(begin, WeightKind.CALIBRATED)})
targets = TargetSet([Target(name=a, entity="household", measure=csr_row_measure(M, i, n), value=float(v), period=2024, source="published state and district build of 18 December 2026") for i, (a, v) in enumerate(zip(name, value))]); P = T.HISTORICAL_PENALTY
print(f"{time.time() - t0:.0f} s, {n} homes, {len(name)} rows, {M.nnz} entries, start {start}, {mode}", flush=True); t1 = time.time()
settings = {"epochs": steps, "epoch_batch": 400, "max_weight_ratio": 5.0, "l2_lambda": float(os.environ.get("L2") or 0), "l2_basis": "chi_square" if os.environ.get("L2") else P["l2_basis"], "mass_parametrization": P["mass_parametrization"], "seed": 0}
code = Path(kernel.__file__).parent; git = lambda *a: subprocess.run(["git", "-C", TREE, *a], capture_output=True, text=True, check=True).stdout.strip()
evidence = {"files": {f: sha(src / f) for f in ("matrix.npz", "rows.json", "homes.parquet")}, "names": lines(name), "targets": digest(value), "original_weights": digest(before), "settings": {**settings, "method": str(T.SOLVER_METHOD), "learning_rate": T.SOLVER_LEARNING_RATE, "mass": str(T.SOLVER_MASS)}, "solver_cap": cap,
    "commit": git("rev-parse", "HEAD"), "changed_files": git("status", "--porcelain", "--untracked-files=no"), "lock": sha(Path(TREE) / "uv.lock"), "tool": sha(Path(T.__file__)), "kernel": lines([f"{p.relative_to(code)} {sha(p)}" for p in sorted(code.rglob("*.py"))]), "this_script": sha(Path(__file__)),
    "machine": {k: os.environ.get(k, "") for k in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_JOB", "RUNNER_NAME", "GITHUB_SHA")} | {"processor": next((x.split(":")[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")), platform.processor()) if Path("/proc/cpuinfo").exists() else platform.processor()}}
r, done = T.calibrate_surface(frame, targets, **settings, target_loss_cap=cap, target_loss_weights=weights, **({} if scales is None else {"target_loss_scales": scales}), on_batch=lambda w, k: print(f"{time.time() - t1:.0f} s, {k} steps", flush=True))
assert done == steps and not r.problem.skipped and digest(begin) == begin_sha; w = np.asarray(r.weights, float); A = M.astype(np.float64); kish = lambda v: float(v.sum() ** 2 / (v ** 2).sum()) if len(v) and v.sum() > 0 else 0.0
groups = lambda codes, v: {int(c): kish(v[ix]) for c, ix in pd.Series(np.arange(n)).groupby(np.asarray(codes).astype(int)).indices.items()}
def about(v):
    s = h.state_fips.to_numpy(int); order = np.sort(v)[::-1]
    return {"effective_homes": kish(v), "by_state": groups(s, v), "by_district": groups(h.congressional_district_geoid, v), "top1pct_share": float(order[:n // 100].sum() / v.sum()), "largest": float(order[0]), "donor_share": float(v[donor].sum() / v.sum()), "at_bound": int((v / begin > 4.99).sum()),
            "gains": {int(k): float(x) for k, x in pd.Series(h.rent_gain.to_numpy() * v).groupby(s).sum().items()}, "losses": {int(k): float(x) for k, x in pd.Series(h.rent_loss.to_numpy() * v).groupby(s).sum().items()}, "farm_rent": {int(k): float(x) for k, x in pd.Series(h.farm_rent_income.to_numpy() * v).groupby(s).sum().items()}}
pd.DataFrame({"name": name, "target": value, "start": A @ begin, "published": [x["end"] for x in rows], "end": A @ w, "loss_weight": before, "row_weight": row_weight, "row_scale": row_scale, "row_cap": row_cap}).to_csv(clear / "rows.tsv.gz", sep="\t", index=False, float_format="%.17g")
json.dump({"start": start, "mode": mode, "rows_sha256": sha(clear / "rows.tsv.gz"), "begin_sha256": begin_sha, "evidence": evidence, "steps_done": done, "skipped": len(r.problem.skipped), "steps": steps, "homes": n, "rows": len(rows), "seconds": time.time() - t1, "final_loss": float(r.final_loss) if hasattr(r, "final_loss") else None, "mass": [float(begin.sum()), float(w.sum())], "at_start": about(begin), "at_end": about(w), "published": about(w_end), "option": report}, open(clear / "result.json", "w"), indent=1, default=float)
np.savez_compressed(clear / "weights.npz", w=w.astype(np.float32)); print(f"{time.time() - t0:.0f} s, done", flush=True)

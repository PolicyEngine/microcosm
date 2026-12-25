"""Rebuild the weight system of a public file and solve it again. usage: score.py <part> <output folder>  |  score.py work <folder> <k> <jct 0|1>"""

import gc
import hashlib
import json
import os
import pickle
import resource
import subprocess
import sys
import time
import traceback
import urllib.request
from dataclasses import replace
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULES = json.loads((HERE / "rules.json").read_text())
T0 = time.time()
LIMIT = 325 * 60  # stop starting work after this many seconds
PIECE, BATCH = 8000, 2000


def say(*words):
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    print(f"[{time.time() - T0:7.0f}s {peak:5.1f}G]", *words, flush=True)


def fetch(name, folder):
    path = folder / name
    if not path.exists():
        request = urllib.request.Request(RULES["file"] + name, headers={"User-Agent": "microcosm-research/1.0"})
        with urllib.request.urlopen(request) as r, open(path, "wb") as f:
            while block := r.read(1 << 22):
                f.write(block)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != RULES["sha256"][name]:
        raise ValueError(f"{name}: unexpected bytes {digest}")
    return path


def specs_of(record):
    from microcosm.calibrate.registry import TargetSpec

    out = []
    for t in record["targets"]:
        r = t["registry"]
        out.append(
            TargetSpec(
                name=t["target_name"], entity=t["entity"], value=t["target"], measure=t["measure"]["name"],
                filter=None if t["filter"] is None else t["filter"]["name"], period=t["period"], se=r["se"],
                source=t["source"], family=r["family"], signed=r["signed"], notes=r["notes"], metadata=t["metadata"],
            )
        )
    return tuple(out)


def is_reform(spec):
    return spec.family == "jct"


# ---- one piece of the matrix, in its own process ----


def work(folder, k, reforms):
    Path("/proc/self/oom_score_adj").write_text("900")  # short of memory: a piece goes first and is tried again
    import numpy as np
    from scipy import sparse

    import build_us_fiscal_refresh_release as release
    from microcosm.calibrate.matrix import build_constraint_matrix

    frame = pickle.loads((folder / f"frame-{k}.pkl").read_bytes())
    specs = pickle.loads((folder / "specs.pkl").read_bytes())
    if not reforms:
        specs = tuple(s for s in specs if not is_reform(s))
    ids = frame.table("household")["household_id"].to_numpy()
    target_frame, registry, compiled = release._materialize_target_frame(
        frame, specs, maximum_microsim_batch_size=BATCH, refuse_population_aggregates=True
    )
    if compiled["dropped_target_names"]:
        raise ValueError(f"dropped {compiled['dropped_target_names'][:5]}")
    problem = build_constraint_matrix(target_frame, registry.to_target_set())
    if problem.skipped or list(problem.names) != [f"{s.name}@{s.period}" for s in specs]:
        raise ValueError(f"skipped {[(s.target.row_name, s.reason) for s in problem.skipped][:5]}")
    if not np.array_equal(target_frame.table("household")["household_id"].to_numpy(), ids):
        raise ValueError("homes out of order")
    sparse.save_npz(folder / f"part-{k}.tmp.npz", sparse.csr_matrix(problem.matrix), compressed=False)
    np.save(folder / f"ids-{k}.npy", ids)
    os.replace(folder / f"part-{k}.tmp.npz", folder / f"matrix-{k}.npz")
    say("piece", k, problem.matrix.shape, problem.matrix.nnz)


def free_memory():
    rows = dict(line.split(":")[:2] for line in Path("/proc/meminfo").read_text().splitlines())
    return int(rows["MemAvailable"].split()[0]) / 1e6


def run_pieces(folder, out, pieces, reforms, homes):
    """Run the pieces as separate processes, as many at once as memory and cores allow."""
    waiting, running, done, last, tries = list(pieces), {}, [], 0.0, {}
    env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    while waiting or running:
        for k, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[k]
            if p.returncode == 0:
                done.append(k)
                say("piece done", k, f"({len(done)}/{len(pieces)})")
            else:
                tries[k] = tries.get(k, 0) + 1
                say("piece failed", k, "rc", p.returncode, "try", tries[k])
                if tries[k] > 4:
                    raise RuntimeError(f"piece {k} failed: " + (out / f"log-piece-{k}.txt").read_text()[-1500:])
                waiting.append(k)
        busy = len(running) + (homes is not None and homes.poll() is None)
        if waiting and busy < 4 and free_memory() > 5.0 and time.time() - last > 60:
            if time.time() - T0 > LIMIT - 3600:
                raise TimeoutError(f"{len(waiting)} pieces left")
            k = waiting.pop(0)
            log = open(out / f"log-piece-{k}.txt", "w")
            running[k] = subprocess.Popen([sys.executable, __file__, "work", str(folder), str(k), str(int(reforms))], stdout=log, stderr=subprocess.STDOUT, env=env)
            last = time.time()
            say("piece starts", k, f"free {free_memory():.1f}G, going {len(running)}")
        time.sleep(3)


# ---- the solve ----


def quick(matrix):
    """The solver's operator with its transpose kept, as on the repository's main branch."""
    import torch

    class Product(torch.autograd.Function):
        @staticmethod
        def forward(ctx, w, op):
            ctx.op = op
            return torch.mv(op.a, w.squeeze(1)).unsqueeze(1)

        @staticmethod
        def backward(ctx, g):
            return torch.mv(ctx.op.t, g.squeeze(1)).unsqueeze(1), None

    class Operator:
        def __init__(self, m):
            def csr(x):
                x = x.tocsr().astype("float32")
                x.sort_indices()
                return torch.sparse_csr_tensor(torch.from_numpy(x.indptr.astype("int64")), torch.from_numpy(x.indices.astype("int64")), torch.from_numpy(x.data), size=x.shape)

            self.a, self.t, self.shape, self.layout = csr(m), csr(m.T), m.shape, torch.sparse_csr

        def __matmul__(self, w):
            return Product.apply(w, self)

    return Operator(matrix)


SINGLE = {
    "i1": ("taxable_interest_amount",), "i2": ("ordinary_dividends_amount",), "i3": ("taxable_ira_distributions_amount",),
    "i4": ("taxable_pension_income_amount",), "i5": ("limited_state_local_taxes_amount",), "i6": ("ctc_amount", "actc_amount"),
    "i7": ("taxable_social_security_amount",), "in": ("ctc_amount",), "ir": ("actc_amount",),
}


CREDIT = ("ctc_amount", "actc_amount")
LEVELS = {"m1": 0.98, "m2": 0.96, "m3": 0.94, "m4": 0.90}


def arm_specs(specs, arm):
    """Return the list for one arm and the rows it changes."""
    arm = arm.rstrip("RK")
    if arm in LEVELS:
        hit = [s.family == "irs_soi" and s.metadata.get("source_measure_id") in CREDIT for s in specs]
        return tuple(replace(s, value=s.value * LEVELS[arm]) if h else s for s, h in zip(specs, hit, strict=True)), [(s.name, "level", s.value, s.value * LEVELS[arm]) for s, h in zip(specs, hit, strict=True) if h]
    step, chain = RULES["step"], RULES["chain"]
    out, changed = [], []
    for s in specs:
        m, value, why = s.metadata, s.value, None
        kind = m.get("source_measure_id")
        if s.family == "irs_soi":
            aging = float(m.get("aging_factor", 1))
            band = f"{m.get('agi_lower_bound')},{m.get('agi_upper_bound')}"
            if m.get("ledger_geography_level") == "state" and band in RULES["x"] and arm in ("b", "c", "d", "b1", "b2", "cx"):
                if kind == "adjusted_gross_income" and arm != "b2":
                    if abs(aging - chain) > 1e-9:
                        raise ValueError(f"{s.name}: {aging}")
                    value, why = value / step * RULES["x"][band][0], "x0"
                elif kind == "return_count" and arm != "b1":
                    if aging != 1.0:
                        raise ValueError(f"{s.name}: {aging}")
                    value, why = value * RULES["x"][band][1], "x1"
            if kind in RULES["y"] and (arm in ("c", "d", "e") or (arm == "cx" and kind not in CREDIT) or kind in SINGLE.get(arm, ())):
                if abs(aging - chain) < 1e-9:
                    if arm == "d":
                        value, why = value / chain * RULES["z"][kind] * RULES["y"][kind], "yz"
                    else:
                        value, why = value / step * RULES["y"][kind], "y chain"
                elif abs(aging - step) < 1e-9:
                    value, why = value / step * RULES["y"][kind], "y"
                else:
                    raise ValueError(f"{s.name}: {aging}")
        if why:
            changed.append((s.name, why, s.value, value))
        out.append(replace(s, value=value))
    return tuple(out), changed


def by_name(specs, arm):
    """The second reader's own lists, from row names alone."""
    bands = {"100k_to_200k": "100000.0,200000.0", "200k_to_500k": "200000.0,500000.0", "500k_to_1m": "500000.0,1000000.0", "1m_plus": "1000000.0,inf"}
    values = []
    for s in specs:
        parts, value = s.name.split("."), s.value
        if parts[0] == "irs_soi":
            kind = parts[-1]
            if parts[2:4] == ["historic_table_2", "state_agi"] and parts[-2] in bands and arm in ("b", "c", "cx"):
                x = RULES["x"][bands[parts[-2]]]
                value = value * x[0] / RULES["step"] if kind == "adjusted_gross_income" else value * x[1] if kind == "return_count" else value
            if kind in RULES["y"] and (arm == "c" or (arm == "cx" and kind not in CREDIT)) and "week47" not in s.name:
                value = value * RULES["y"][kind] / RULES["step"]
        values.append(value)
    return values


def off_rows(specs, which):
    """Rows switched off: R = counts of all returns, K = numbers of child-credit claims."""
    out = []
    for s in specs:
        parts = s.name.split(".")
        r = parts[0] == "irs_soi" and parts[-1] == "return_count" and "state_agi" not in parts and "eitc" not in s.name and "tips" not in s.name
        k = parts[0] == "irs_soi" and parts[-1] in ("ctc_claims", "actc_claims")
        out.append((r and "R" in which) or (k and "K" in which))
    return out


def ess(w):
    return float(w.sum() ** 2 / (w * w).sum())


def main(part, out):
    import numpy as np
    import torch
    from scipy import sparse

    import build_us_fiscal_refresh_release as release
    import score_us_release_head_to_head as scorer
    from microcosm.build.us_runtime.target_loss_weights import fiscal_target_loss_weights
    from microcosm.calibrate.registry import TargetRegistry
    from microcosm.calibrate.solve import relative_error_loss, solve_constraint_system

    reforms = part == "p1"
    folder = Path("pieces").resolve()
    folder.mkdir(exist_ok=True)
    data = Path("data").resolve()
    data.mkdir(exist_ok=True)
    report = {"part": part, "engine": metadata.version("policyengine-us"), "core": metadata.version("policyengine-core"), "torch": torch.__version__, "python": sys.version.split()[0], "file": RULES["file"], "sha256": RULES["sha256"]}

    def save():
        (out / f"out-{part}.json").write_text(json.dumps(report, indent=1, default=float))

    say(report)
    h5 = fetch("microcosm_us_2024.h5", data)
    record = json.loads(fetch("calibration_diagnostics.json", data).read_text())
    with np.load(fetch("microcosm_us_2024_calibration.npz", data), allow_pickle=True) as z:
        published = {k: z[k] for k in z.files}
    say("fetched")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    homes = None if reforms else subprocess.Popen([os.environ["HOMES_PYTHON"], str(HERE / "homes.py"), str(out)], stdout=open(out / "log-homes.txt", "w"), stderr=subprocess.STDOUT, env=env)

    every = specs_of(record)
    names = [f"{s.name}@{s.period}" for s in every]
    if names != [str(n) for n in published["target_names"]] or not np.array_equal([s.value for s in every], published["target_values"]):
        raise ValueError("the two public records differ")
    stored = np.array([t["target_loss_weight"] for t in record["targets"]])
    remade = fiscal_target_loss_weights(TargetRegistry(every, country="us"))
    report["loss weights, largest gap"] = float(np.abs(remade / stored - 1).max())
    say("loss weights gap", report["loss weights, largest gap"])

    artifact = scorer._load_h5(h5)
    frame = artifact.frame
    report["columns dropped"] = artifact.historical_formula_owned_columns
    n = frame.n("household")
    held = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    ids = frame.table("household")["household_id"].to_numpy()
    report["homes"] = n
    report["stored weight, largest gap"] = float(np.abs(held / published["household_weight"] - 1).max())
    say("loaded", n, report["stored weight, largest gap"], report["columns dropped"])
    (folder / "specs.pkl").write_bytes(pickle.dumps(every))
    count = -(-n // PIECE)
    cut = {k: np.arange(k * PIECE, min(n, (k + 1) * PIECE)) for k in range(count)}
    cut["try"] = np.linspace(0, n - 1, 80).astype(int)
    for k, rows in cut.items():
        (folder / f"frame-{k}.pkl").write_bytes(pickle.dumps(release._select_households_by_position(frame, rows)))
    home, person = frame.table("household"), frame.table("person")
    report["columns, home"] = [c for c in home.columns if "source" in c or "clone" in c or "support" in c or "channel" in c or "year" in c]
    report["columns, person"] = [c for c in person.columns if "source" in c or "clone" in c or "support" in c or "channel" in c or "year" in c]
    link = next(c for c in ("person_household_id", "household_id") if c in person.columns)
    one = person.drop_duplicates(link).set_index(link).reindex(ids)
    pick = lambda *names: next(((t[c].to_numpy() if t is home else t[c].to_numpy()) for c in names for t in (home, one) if c in t.columns), None)
    origin = [pick("source_year", "household_source_year"), pick("source_household_id", "household_source_id")]
    if any(x is None for x in origin):
        source = ids.copy()
        report["source key"] = "none found"
    else:
        import pandas as pd
        source = pd.MultiIndex.from_arrays(origin).factorize()[0]
        report["source key"] = [int(len(np.unique(source))), {int(k): int(c) for k, c in zip(*np.unique(np.bincount(source), return_counts=True), strict=True)}]
    say("source homes", report["source key"], report["columns, home"], report["columns, person"])
    del frame, artifact, home, person, one
    gc.collect()
    say("cut", count)
    save()

    run_pieces(folder, out, ["try"], reforms, homes)
    small = sparse.load_npz(folder / "matrix-try.npz").tocsr()
    some = np.asarray(published["household_weight"][cut["try"]])
    for op, form in ((quick(small), "projection"), (small, "projection"), (quick(small), "softmax")):
        w, path = solve_constraint_system(op, np.array([s.value for s in every])[: small.shape[0]] / 1000, some, target_loss_cap=1.0, mass="conserve", max_weight_ratio=8.0, epochs=5, learning_rate=0.02, mass_parametrization=form)
        say("try solve", w.shape, float(path[-1]))
    say("try piece passed")
    run_pieces(folder, out, list(range(count)), reforms, homes)
    a = sparse.hstack([sparse.load_npz(folder / f"matrix-{k}.npz") for k in range(count)], format="csr")
    got = np.concatenate([np.load(folder / f"ids-{k}.npy") for k in range(count)])
    if not np.array_equal(got, ids):
        raise ValueError("homes out of order")
    keep = np.array([reforms or not is_reform(s) for s in every])
    specs = tuple(s for s, k in zip(every, keep, strict=True) if k)
    w0, w1 = published["initial_household_weight"], published["household_weight"]

    # Gate: the rebuilt rows times the public weights must give the public estimates.
    gate = {"rows": int(a.shape[0]), "nonzero": int(a.nnz), "nonzero in record": record["target_surface"]["constraint_matrix"]["nnz"]}
    for label, w, known in (("start", w0, published["initial_estimates"]), ("end", w1, published["final_estimates"])):
        mine, known = a @ w, known[keep]
        gap = np.abs(mine - known) / np.maximum(np.abs(known), 1)
        order = np.argsort(-gap)[:25]
        gate[label] = {"largest": float(gap.max()), "rows over 1e-6": int((gap > 1e-6).sum()), "rows over 1e-3": int((gap > 1e-3).sum()), "rows over 1e-2": int((gap > 1e-2).sum()), "worst": [[specs[i].name, float(known[i]), float(mine[i])] for i in order]}
    report["gate"] = gate
    say("gate", {k: (v if not isinstance(v, dict) else {x: y for x, y in v.items() if x != "worst"}) for k, v in gate.items()})
    save()

    torch.set_num_threads(4)
    lists, changed = {}, {}
    for arm in ("a", "b", "c", "cx", "aR", "bR", "cR", "cxR", "aK", "bK", "cK"):
        lists[arm], changed[arm] = arm_specs(every, arm)
        if arm in ("b", "c", "cx"):
            gap = max(abs(x.value / y - 1) for x, y in zip(lists[arm], by_name(every, arm), strict=True) if y)
            report[f"own list {arm}, largest gap"] = gap
            say("own list", arm, gap)
    report["changed"] = {k: {"n": len(v), "by rule": {w: sum(r[1] == w for r in v) for w in {r[1] for r in v}}} for k, v in changed.items()}
    (out / f"changed-{part}.json").write_text(json.dumps(changed))
    # Weights come from the whole list, as in the record; part p0 then leaves the reform rows out.
    targets = {k: np.array([s.value for s in v])[keep] for k, v in lists.items()}
    # The record's own multipliers by row, kept for every arm: record weight over the remade one, up to a constant.
    extra = stored / remade
    report["row multipliers"] = {f"{v:.4f}": int(c) for v, c in zip(*np.unique(np.round(extra / np.median(extra), 4), return_counts=True), strict=True)}
    loss_weights = {}
    for k, v in lists.items():
        lw = fiscal_target_loss_weights(TargetRegistry(v, country="us")) * extra
        if k[-1] in "RK":
            off = off_rows(v, k)
            report[f"rows off {k}"] = [int(sum(off)), sorted({s.name.split(".")[-1] + " " + s.metadata.get("ledger_geography_level", "") for s, o in zip(v, off, strict=True) if o}), [s.name for s, o in zip(v, off, strict=True) if o and s.metadata.get("ledger_geography_level") != "state"]]
            lw = np.where(off, lw * 1e-9, lw)
        loss_weights[k] = (lw / lw.mean())[keep]
    report["control weights, largest gap"] = float(np.abs(loss_weights["a"] / stored[keep] * stored.mean() - 1).max())
    say("weights", report["row multipliers"], report["control weights, largest gap"])
    banded = np.array([s.family == "irs_soi" and s.metadata.get("ledger_geography_level") == "state" and s.metadata.get("source_measure_id") in ("adjusted_gross_income", "return_count") and f"{s.metadata.get('agi_lower_bound')},{s.metadata.get('agi_upper_bound')}" in RULES["x"] for s in specs])
    total = float(w0.sum())
    group = {}
    for i, s in enumerate(specs):
        m = s.metadata
        if s.family == "irs_soi" and m.get("ledger_geography_level") == "state":
            kind, lower, upper = m.get("source_measure_id"), m.get("agi_lower_bound"), m.get("agi_upper_bound")
            if kind in CREDIT or kind in ("adjusted_gross_income", "return_count", "ctc_claims", "actc_claims", "eitc_amount", "eitc_claims", "income_tax_before_credits_amount", "income_tax_liability_amount"):
                group.setdefault(f"{kind} {lower},{upper}", []).append(i)
        if "national_resident_population_age" in s.name:
            group.setdefault("people " + s.name.split(".")[-2], []).append(i)
    report["groups"] = {k: len(v) for k, v in group.items()}
    credit = {c: np.asarray(a[[i for i, s in enumerate(specs) if s.family == "irs_soi" and s.metadata.get("ledger_geography_level") == "state" and s.metadata.get("source_measure_id") == c]].sum(axis=0)).ravel() for c in CREDIT}
    say("changed", report["changed"])

    jitter = {i: np.random.default_rng(1000 + i).normal(size=n) for i in range(1, 6)}
    subset = {i: (np.random.default_rng(3000 + i).random(int(source.max()) + 1) < 0.8)[source] for i in range(1, 11)}
    full = quick(a)
    say("operator ready")
    # A start's first letter: none = as in the record, Q = the other mass form (4,000 steps). A number after "x" = that many thousand steps.
    EPOCHS = {"": 1500, "Q": 4000}
    plan = [("a", "s0")] + [(x, "Qs0") for x in ("a", "b", "c", "cx", "aR", "bR", "cR", "cxR", "aK", "bK", "cK")]
    plan += [(x, f"Q{t}") for t in ("j1", "j2") for x in ("a", "aR", "bR", "cR", "aK", "cK")]
    plan += [(x, f"Qh{i}") for i in range(1, 11) for x in ("a", "b", "c", "cx")]
    plan += [(x, f"Qs0x12") for x in ("aR", "bR", "cR")] + [(x, f"Qh{i}") for i in range(1, 5) for x in ("aR", "bR", "cR")]
    solved, estimates, report["solves"] = {}, {}, {}
    ops = {}
    for arm, start in plan:
        key = f"{arm} {start}"
        if time.time() - T0 > LIMIT - 900:
            say("no time for", key)
            continue
        form, base = (start[0], start[1:]) if start[0] in "SQL" else ("", start)
        op, begin, kept, epochs = full, w0, None, EPOCHS[form]
        if "x" in base:
            base, long = base.split("x")
            epochs = int(1000 * float(long))
        if base[0] == "j":
            begin = w0 * np.exp(0.3 * jitter[int(base[1:])])
        elif base == "f":
            begin = w1
        elif base[0] == "h":
            kept = np.flatnonzero(subset[int(base[1:])])
            if base not in ops:
                ops.clear()
                ops[base] = quick(a[:, kept])
            op, begin = ops[base], w0[kept]
        begin = begin * (total / begin.sum())
        t = time.time()
        w, path = solve_constraint_system(op, targets[arm], begin, target_loss_weights=loss_weights[arm], target_loss_cap=1.0, mass="conserve", max_weight_ratio=8.0, l2_lambda=0.0, epochs=epochs, learning_rate=0.02, seed=0, mass_parametrization="softmax" if form else "projection")
        ratios = w / begin
        if kept is not None:
            whole = np.zeros(n)
            whole[kept] = w
            w = whole
        e = a @ w
        scale = np.maximum(np.abs(targets[arm]), 1)
        err = np.abs(e - targets[arm]) / scale
        report["solves"][key] = {
            "loss": relative_error_loss(e, targets[arm], target_loss_weights=loss_weights[arm], target_loss_cap=1.0),
            "loss on a": relative_error_loss(e, targets["a"], target_loss_weights=loss_weights["a"], target_loss_cap=1.0),
            "loss on b": relative_error_loss(e, targets["b"], target_loss_weights=loss_weights["b"], target_loss_cap=1.0),
            "loss on c": relative_error_loss(e, targets["c"], target_loss_weights=loss_weights["c"], target_loss_cap=1.0),
            "within 10%": float((err <= 0.1).mean()), "band rows, median miss": float(np.median(err[banded])), "band rows, loss part": float((np.minimum(err, 1) * loss_weights[arm])[banded].sum() / loss_weights[arm].sum()), "first loss": float(path[0]), "last loss": float(path[-1]), "loss 500 before": float(path[-500]) if len(path) >= 500 else None,
            "ess": ess(w), "largest ratio": float(ratios.max()), "at cap": int((ratios >= 7.999).sum()),
            "groups": {g: [float(e[r].sum()), float(targets[arm][r].sum())] for g, r in group.items()},
            "top 1% share": float(np.sort(w)[-n // 100:].sum() / w.sum()), "sum": float(w.sum()), "seconds": time.time() - t,
        }
        if key == "a s0":
            report["solves"][key]["against public"] = {"largest": float(np.abs(w / w1 - 1).max()), "median": float(np.median(np.abs(w / w1 - 1))), "rows over 1%": int((np.abs(w / w1 - 1) > 0.01).sum()), "correlation": float(np.corrcoef(w, w1)[0, 1])}
        solved[key], estimates[key] = w, e
        say(key, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in report["solves"][key].items() if k != "groups"})
        save()
    solved["public"], estimates["public"] = w1, a @ w1
    solved["start"], estimates["start"] = w0, a @ w0

    say("solved", len(solved))

    if homes is None:
        return
    code = homes.wait(timeout=max(60, LIMIT + 600 - (time.time() - T0)))
    say("homes rc", code)
    with np.load("homes.npz") as z:
        h = {k: z[k] for k in z.files}
    at = np.argsort(ids)
    place = at[np.searchsorted(ids, h["household_id"], sorter=at)]
    if not np.array_equal(ids[place], h["household_id"]) or len(place) != n:
        raise ValueError("homes do not match")
    columns = {k: v for k, v in h.items() if k != "household_id" and not k.startswith("2026 band")}
    got_credit = {c: v[place] for c, v in credit.items()}
    both, kids = sum(got_credit.values()), h["2024 every kid"]
    per = np.where(kids > 0, both / np.maximum(kids, 1), 0)
    for c, v in got_credit.items():
        columns[f"credit {c}"] = v
    for j, (low, high) in enumerate(((-1, 1), (1, 1000), (1000, 1900), (1900, 1e12))):
        m = (per > low if j else per >= -1) & (per <= high)
        columns[f"class {j} kids"], columns[f"class {j} poor kids"] = kids * m, h["2024 poor kids"] * m
        columns[f"class {j} homes"] = (kids > 0) & m
    report["public weight, homes against record"] = float(np.abs(h["2024 weight"] / w1[place] - 1).max())
    report["sums"] = {key: {c: float((v * w[place]).sum()) for c, v in columns.items()} for key, w in solved.items()}
    save()
    say("joined")


if __name__ == "__main__":
    if sys.argv[1] == "work":
        work(Path(sys.argv[2]), int(sys.argv[3]) if sys.argv[3].isdigit() else sys.argv[3], sys.argv[4] == "1")
    else:
        try:
            main(sys.argv[1], Path(sys.argv[2]).resolve())
        except Exception:
            traceback.print_exc()
            sys.exit(3)

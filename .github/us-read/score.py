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
LIMIT = 318 * 60  # stop starting work after this many seconds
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


TRIAL = 1200
FIX = ["a", "a!split", "-eitctable"]


def plan_of(part):
    """The solves of one part: (version of the list, start or draw, thousands of steps)."""
    top = ["SNAP", "MED", "SSA", "TANF", "ACA", "EITC", "CTC", "TAX", "RET", "WAGE", "INC", "DED", "OTH"]
    out = ["-" + x for x in ["POP"] + top] + ["-KID", "-BEN", "-irs", "-CTC_EITC", "-CTC_EITC_POP", "-CTC_popkids"]
    small = ["creditusd", "creditcount", "ctcusd", "actcusd", "ctccount", "actccount", "eitckids", "eitcnone", "eitctable", "eitcstate", "eitcweek", "eitcusd", "eitccount", "popkids", "popold", "snaphomes", "snapusd", "medicaid", "chip", "oasdi", "ssi", "agi", "bandcount", "agiusd", "taxable", "taxpaid", "wageusd", "wagecount", "incss", "incunemp", "incwealth", "incretire", "incbusiness"]
    add = ["+"] + ["+" + x for x in top] + ["+CTC_EITC", "+KID", "+BEN", "+CTC_EITC_RET", "+TAX_WAGE_INC"]
    from kinds import AGAIN, TESTS

    if part == "pt":
        return [(x, "s0", 0.03) for x in TESTS] + [(x, "h1", 0.03) for x in AGAIN]
    if part == "pq":
        return [(x, "s0", 4) for x in ["a", "a!low", "a!split", "+TAX", "+TAX!low", "a!low,split", "-RET!low", "-CTC!low"]]
    if part == "pl1":
        return [(x, "s0", 24) for x in TESTS] + [(x, f"h{i}", 24) for i in range(1, 11) for x in AGAIN]
    if part == "p0":
        return [("a", "s0", 0)] + [(x, "s0", 4) for x in ["a"] + out + add]
    if part == "p1":
        return [("a", "s0", 24)] + [(x, "s0", 24) for x in out + add + ["-" + x for x in small]]
    if part[:2] == "ph":
        k = int(part[2:])
        return [(x, f"h{i}", 24) for i in (2 * k - 1, 2 * k) for x in ["a"] + out[:16] + add[:14]]
    if part[:2] == "pf":
        k = int(part[2:])
        return [(x, "s0", 24) for x in FIX] + [(x, f"h{i}", 24) for i in range(5 * k - 4, 5 * k + 1) for x in FIX]
    if part == "pr1":
        import random

        names = ["POP", "SNAP", "MED", "SSA_TANF", "ACA", "EITC", "CTC", "TAX", "RET", "WAGE", "INC_DED", "OTH"]
        dice, plan, seen = random.Random(25), [("a", "s0", 4)], set()
        for _ in range(60):
            one = names[:]
            dice.shuffle(one)
            for order in (one, one[::-1]):
                for i in range(1, len(order)):
                    arm = "=" + "_".join(sorted(order[:i]))
                    if arm not in seen:
                        seen.add(arm)
                        plan.append((arm, "s0", 4))
        return plan
    raise ValueError(part)


def ess(w):
    return float(w.sum() ** 2 / (w * w).sum())


def main(part, out):
    import numpy as np
    import torch
    from scipy import sparse

    import build_us_fiscal_refresh_release as release
    import score_us_release_head_to_head as scorer
    from kinds import FAMILIES, LOW, changed_targets, kept, tags
    from microcosm.build.us_runtime.target_loss_weights import fiscal_target_loss_weights
    from microcosm.calibrate.registry import TargetRegistry
    from microcosm.calibrate.solve import solve_constraint_system

    trial = part == "pt"
    folder = Path("pieces").resolve()
    folder.mkdir(exist_ok=True)
    data = Path("data").resolve()
    data.mkdir(exist_ok=True)
    report = {"part": part, "engine": metadata.version("policyengine-us"), "core": metadata.version("policyengine-core"), "torch": torch.__version__, "python": sys.version.split()[0], "file": RULES["file"], "sha256": RULES["sha256"]}

    def save():
        (out / f"out-{part}.json").write_text(json.dumps(report, default=float))

    say(report)
    h5 = fetch("microcosm_us_2024.h5", data)
    record = json.loads(fetch("calibration_diagnostics.json", data).read_text())
    with np.load(fetch("microcosm_us_2024_calibration.npz", data), allow_pickle=True) as z:
        published = {k: z[k] for k in z.files}
    say("fetched")
    every = specs_of(record)
    names = [f"{s.name}@{s.period}" for s in every]
    if names != [str(n) for n in published["target_names"]] or not np.array_equal([s.value for s in every], published["target_values"]):
        raise ValueError("the two public records differ")
    stored = np.array([t["target_loss_weight"] for t in record["targets"]])
    report["loss weights, remade over stored"] = float(np.abs(fiscal_target_loss_weights(TargetRegistry(every, country="us")) / stored - 1).max())
    artifact = scorer._load_h5(h5)
    frame = artifact.frame
    n = frame.n("household")
    use = np.sort(np.random.default_rng(5).choice(n, TRIAL, replace=False)) if trial else np.arange(n)
    if trial:
        frame = release._select_households_by_position(frame, use)
        n = TRIAL
    held = np.asarray(frame.weights_for("household").values, dtype=np.float64)
    ids = frame.table("household")["household_id"].to_numpy()
    w0, w1 = published["initial_household_weight"][use], published["household_weight"][use]
    report["homes"] = n
    if np.abs(held / w1 - 1).max() > 1e-9:
        raise ValueError("stored weights differ")
    np.save("keep.npy", ids)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    years = "2024,2026" if part in ("p1", "pt") else "2024"
    homes = subprocess.Popen([os.environ["HOMES_PYTHON"], str(HERE / "homes.py"), str(out), years, "1" if trial else "12"], stdout=open(out / "log-homes.txt", "w"), stderr=subprocess.STDOUT, env=env)
    (folder / "specs.pkl").write_bytes(pickle.dumps(every))
    count = -(-n // PIECE)
    cut = {k: np.arange(k * PIECE, min(n, (k + 1) * PIECE)) for k in range(count)}
    for k, rows in cut.items():
        (folder / f"frame-{k}.pkl").write_bytes(pickle.dumps(release._select_households_by_position(frame, rows)))
    import pandas as pd

    home, person = frame.table("household"), frame.table("person")
    link = next(c for c in ("person_household_id", "household_id") if c in person.columns)
    one = person.drop_duplicates(link).set_index(link).reindex(ids)
    pick = lambda *names: next((t[c].to_numpy() for c in names for t in (home, one) if c in t.columns), None)
    source = pd.MultiIndex.from_arrays([pick("source_year", "household_source_year"), pick("source_household_id", "household_source_id")]).factorize()[0]
    report["source homes"] = int(len(np.unique(source)))
    del frame, artifact, home, person, one
    gc.collect()
    say("cut", count, report["source homes"])
    save()
    run_pieces(folder, out, list(range(count)), False, homes)
    a = sparse.hstack([sparse.load_npz(folder / f"matrix-{k}.npz") for k in range(count)], format="csr")
    if not np.array_equal(np.concatenate([np.load(folder / f"ids-{k}.npy") for k in range(count)]), ids):
        raise ValueError("homes out of order")
    keep = np.array([not is_reform(s) for s in every])
    rows = [n for n, k in zip(names, keep, strict=True) if k]
    target, weight = np.array([s.value for s in every])[keep], stored[keep]
    gate = {"rows": int(a.shape[0]), "nonzero": int(a.nnz)}
    for label, w, known in (("start", w0, published["initial_estimates"]), ("end", w1, published["final_estimates"])):
        gap = np.abs(a @ w - known[keep]) / np.maximum(np.abs(known[keep]), 1)
        gate[label] = float(gap.max())
    report["gate"] = gate
    say("gate", gate)
    if not trial and max(gate["start"], gate["end"]) > 1e-6:
        raise ValueError("the rebuilt rows do not give the public estimates")
    code = homes.wait(timeout=max(60, LIMIT - (time.time() - T0)))
    say("homes rc", code)
    with np.load("homes.npz") as z:
        h = {k: z[k] for k in z.files}
    at = np.argsort(ids)
    place = at[np.searchsorted(ids, h["household_id"], sorter=at)]
    if not np.array_equal(ids[place], h["household_id"]) or len(place) != n:
        raise ValueError("homes do not match")
    torch.set_num_threads(4)
    extra = np.stack([h[f"2024 filed {j}"] for j in range(6)]).astype(float)
    back = np.empty(n, int)
    back[place] = np.arange(n)
    extra = extra[:, back]
    a = sparse.vstack([a, sparse.csr_matrix(extra)], format="csr")
    like = next(weight[i] for i, x in enumerate(rows) if "table_1_1" in x and x.rsplit("@", 1)[0].endswith("return_count"))
    rows += [f"low.{j}" for j in range(6)]
    target, weight = np.append(target, LOW), np.append(weight, np.full(6, like))
    report["low rows"] = {"target": LOW, "start": (extra @ w0).tolist(), "public": (extra @ w1).tolist(), "weight": float(like)}
    say("low rows", report["low rows"])
    marks = [tags(x) if not x.startswith("low.") else ["LOW"] for x in rows]
    lows = np.array([m == ["LOW"] for m in marks])
    families = {f: np.array([f == t[0] for t in marks]) for f in FAMILIES + ("LOW",)}
    families = {f: m for f, m in families.items() if m.any()}
    report["families"] = {f: [int(m.sum()), float(weight[m].sum() / weight.sum())] for f, m in families.items()}
    say(report["families"])
    subset = {i: (np.random.default_rng(3000 + i).random(int(source.max()) + 1) < 0.8)[source] for i in range(1, 11)}
    full, total = quick(a), float(w0.sum())
    ops, solved, estimates, report["solves"] = {}, {}, {}, {}
    scale = np.maximum(np.abs(target), 1)

    def judge(w, on, target=target, weight=weight):
        scale = np.maximum(np.abs(target), 1)
        e = a @ w
        err = np.minimum(np.abs(e - target) / scale, 1)
        lost = lambda m: float((err * weight)[m].sum() / weight[m].sum())
        return e, {"loss kept": lost(on), "loss all": lost(np.ones(len(on), bool)), "within 10%": float((err[on] <= 0.1).mean()), "by family": {f: lost(m) for f, m in families.items()}, "ess": ess(w), "sum": float(w.sum())}

    def solve(op, on, begin, steps, target, weight):
        lw = np.where(on, weight, weight * 1e-9)
        recipe = steps == 0
        return solve_constraint_system(op, target, begin, target_loss_weights=lw / lw.mean(), target_loss_cap=1.0, mass="conserve", max_weight_ratio=8.0, l2_lambda=0.0, epochs=1500 if recipe else int(1000 * steps), learning_rate=0.02, seed=0, mass_parametrization="projection" if recipe else "softmax")

    for arm, start, steps in plan_of(part):
        key = f"{arm} {start} {steps}"
        if time.time() - T0 > LIMIT - 900 - 250 * (steps > 12):
            say("no time for", key)
            continue
        version, _, how = arm.partition("!")
        on = (np.array(kept(marks, version)) & ~lows) | (lows & ("low" in how))
        T, L = changed_targets(rows, target, weight, how)
        op, begin, inside = full, w0, None
        if start[0] == "h":
            inside = np.flatnonzero(subset[int(start[1:])])
            if start not in ops:
                ops.clear()
                ops[start] = quick(a[:, inside])
            op, begin = ops[start], w0[inside]
        begin = begin * (total / begin.sum())
        t = time.time()
        w, path = solve(op, on, begin, steps, T, L)
        ratio = float((w / begin).max())
        if inside is not None:
            whole = np.zeros(n)
            whole[inside] = w
            w = whole
        e, r = judge(w, on, T, L)
        r |= {"rows": int(on.sum()), "largest ratio": ratio, "path": [float(path[i]) for i in np.linspace(0, len(path) - 1, 13).astype(int)], "seconds": time.time() - t}
        if part == "p0" and steps == 0:
            r["against public, correlation"] = float(np.corrcoef(w, w1)[0, 1])
        report["solves"][key] = r
        solved[key], estimates[key] = w, e
        say(key, {k: v if not isinstance(v, float) else round(v, 5) for k, v in r.items() if k not in ("path", "by family")})
        if len(solved) % 10 == 0:
            save()
    solved["public"], solved["start"] = w1, w0
    everything = ~lows
    for k in ("public", "start"):
        estimates[k], report["solves"][k] = judge(solved[k], everything)
    for i in range(1, 11):  # the start on each draw, brought back to the same total
        if any(k.split()[1] == f"h{i}" for k in solved if " " in k):
            w = np.where(subset[i], w0, 0)
            solved[f"start h{i}"] = w * (total / w.sum())
    say("solved", len(solved))
    report["public weight, homes against record"] = float(np.abs(h["2024 weight"] / w1[place] - 1).max())
    columns = [k for k in h if k != "household_id"]
    block = np.stack([h[k] for k in columns]).astype(np.float64)
    report["columns"] = columns
    report["sums"] = {key: [float(f"{v:.7g}") for v in block @ w[place]] for key, w in solved.items()}
    save()
    if part in ("p0", "p1", "pt", "pl1"):
        np.savez_compressed(out / f"estimates-{part}.npz", names=np.array(rows), target=target, weight=weight, **{k: v.astype("float32") for k, v in estimates.items()})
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

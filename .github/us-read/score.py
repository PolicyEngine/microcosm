"""Rebuild the weight system of a public file and solve it again. usage: score.py <part> <output folder>  |  score.py work <folder> <k> <jct 0|1>"""

import gc
import gzip
import hashlib
import io
import json
import os
import pickle
import resource
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from dataclasses import replace
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
RULES = json.loads((HERE / "rules.json").read_text())
TESTS = json.loads((HERE / "tests.json").read_text())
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

    if part == "pm":
        data = Path("data").resolve()
        data.mkdir(exist_ok=True)
        files = [str(fetch(x, data)) for x in ("microcosm_us_2024.h5", "microcosm_us_2024_calibration.npz")]
        subprocess.run([os.environ["PYTHON_X"], str(HERE / "mine.py"), *files, str(out)], check=True, env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
        return
    reforms = part == "p1"
    folder = Path("pieces").resolve()
    folder.mkdir(exist_ok=True)
    data = Path("data").resolve()
    data.mkdir(exist_ok=True)
    report = {"part": part, "engine": metadata.version("policyengine-us"), "core": metadata.version("policyengine-core"), "torch": torch.__version__, "python": sys.version.split()[0], "file": RULES["file"], "sha256": RULES["sha256"]}

    def save():
        (out / f"out-{part}.json.gz").write_bytes(gzip.compress(json.dumps(report, default=float).encode()))

    say(report)
    h5 = fetch("microcosm_us_2024.h5", data)
    record = json.loads(fetch("calibration_diagnostics.json", data).read_text())
    with np.load(fetch("microcosm_us_2024_calibration.npz", data), allow_pickle=True) as z:
        published = {k: z[k] for k in z.files}
    say("fetched")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    def units(python, name, wait):
        text = open(out / f"log-units-{name}.txt", "w")
        p = subprocess.Popen([python, str(HERE / "units.py"), str(h5), f"units-{name}.npz", str(out / f"note-{name}.json"), "1", "6"], stdout=text, stderr=subprocess.STDOUT, env=env)
        if wait and p.wait():
            raise RuntimeError(f"units {name}")
        return p

    later = {"w": units(sys.executable, "w", False)}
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
    del frame, artifact
    gc.collect()
    say("cut", count)
    save()

    run_pieces(folder, out, ["try"], reforms, homes)
    small = sparse.load_npz(folder / "matrix-try.npz").tocsr()
    some = np.asarray(published["household_weight"][cut["try"]])
    for op, form in ((quick(small), "projection"), (small, "projection"), (quick(small), "softmax")):
        w, path = solve_constraint_system(op, np.array([s.value for s in every])[: small.shape[0]] / 1000, some, target_loss_cap=1.0, mass="conserve", max_weight_ratio=8.0, epochs=5, learning_rate=0.02, mass_parametrization=form)
        say("try solve", w.shape, float(path[-1]))
    if later["w"].poll():
        raise RuntimeError("units w")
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

    # ---- units, test rows and solves ----
    import pandas as pd

    sys.path.insert(0, str(HERE))
    import cells

    if homes is not None:
        say("homes rc", homes.wait(timeout=3600))
    if later["w"].wait():
        raise RuntimeError("units w")
    u, p = cells.load("units-w.npz")
    report["check w"] = cells.check(u)
    say("units", len(u), len(p), report["check w"])
    save()
    torch.set_num_threads(4)
    place = pd.Series(np.arange(n), index=ids)

    def by_home(frame, values):
        return np.bincount(place.reindex(frame["home"]).to_numpy(), weights=np.asarray(values, dtype=float), minlength=n)

    files = (u["tax_unit_is_filer"] > 0).to_numpy()
    paid_to = (u["line 12"].to_numpy() > 0) & files
    more = {f"age {y}": by_home(p, p["yr"] == y) for y in TESTS["ages"]}
    more["others"] = by_home(p, (p["kind"] == "other").to_numpy() & paid_to[p["at"].to_numpy()])
    more["young, not citizens"] = by_home(p, (p["yr"] < 17) & (p["immigration_status"] != "CITIZEN"))
    more["line 12"] = by_home(u, u["line 12"].to_numpy() * files)
    more["kids"] = by_home(u, u["kids"].to_numpy() * paid_to)
    more["below 15"] = by_home(p, p["yr"] < 15)
    more["families"] = by_home(u, (u["kids"].to_numpy() > 0) & paid_to)
    extra = stored / remade
    kinds = np.array([s.metadata.get("source_measure_id") if s.family == "irs_soi" else None for s in every], dtype=object)

    seen = np.zeros(2)
    for y in (24, 25):
        ask = urllib.request.Request(f"https://www2.census.gov/programs-surveys/cps/datasets/20{y}/march/asecpub{y}csv.zip", headers={"User-Agent": "microcosm-research/1.0"})
        with urllib.request.urlopen(ask, timeout=600) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        with z.open(next(x for x in z.namelist() if x.lower().endswith(f"pppub{y}.csv"))) as f:
            q = pd.read_csv(f, usecols=["A_AGE", "MARSUPWT", "PRCITSHP"])
        q = q[q["A_AGE"] < 17]
        seen += [q.loc[q["PRCITSHP"] == 5, "MARSUPWT"].sum(), q["MARSUPWT"].sum()]
    TESTS["rows"]["young, not citizens"] = float(seen[0] / seen[1] * TESTS["published"]["young"])
    by_state = np.array([s.metadata.get("ledger_geography_level") == "state" for s in every])
    report["levels"] = {k: float(np.array([s.value for s in every])[(kinds == k) & by_state].sum()) for k in TESTS["published"] if k in set(kinds)} | {"rows": TESTS["rows"]}
    TESTS["rows"]["line 12"] = TESTS["published"]["line 12"][0] * 1000 * TESTS["published"]["line 12"][1] / TESTS["published"]["line 12"][2]
    say("levels", report["levels"], {k: int((kinds == k).sum()) for k in TESTS["published"]})

    def arm(name):
        """Targets, loss weights and extra rows of one version."""
        spec = TESTS["arms"][name]
        value = np.array([s.value for s in every], dtype=float)
        for kind in spec.get("level", []):
            base, now, before = TESTS["published"][kind]
            value[kinds == kind] *= base * 1000 * now / before / value[(kinds == kind) & by_state].sum()
        if spec.get("band"):
            hits = 0
            for i, s in enumerate(every):
                m, kind = s.metadata, kinds[i]
                f = TESTS["bands"].get(f"{m.get('agi_lower_bound')},{m.get('agi_upper_bound')}")
                if f and by_state[i] and kind == "adjusted_gross_income":
                    value[i], hits = value[i] / TESTS["step"] * f[0], hits + 1
                elif f and by_state[i] and kind == "return_count":
                    value[i], hits = value[i] * f[1], hits + 1
            say("band rows", hits)
        lw = fiscal_target_loss_weights(TargetRegistry(tuple(replace(s, value=v) for s, v in zip(every, value, strict=True)), country="us")) * extra
        for kind in spec.get("off", []):
            lw = np.where(kinds == kind, lw * 1e-9, lw)
        lw = (lw / lw.mean())[keep]
        rows = {k: v for k, v in TESTS["rows"].items() if any(k == x or k.startswith(x + " ") for x in spec.get("rows", []))} | {k: v for k, v in spec.get("values", {}).items()}
        return value[keep], lw, rows

    jitter = {i: np.random.default_rng(1000 + i).normal(size=n) for i in range(1, 4)}
    total = float(w0.sum())
    solved, report["solves"], full = {}, {}, {}
    for key in TESTS["plan"]:
        words = key.split()
        name, start, epochs = words[0], words[1] if len(words) > 1 else "s0", int(words[2]) if len(words) > 2 else 4000
        if time.time() - T0 > LIMIT - 1500:
            say("no time for", key)
            continue
        value, lw, rows = arm(name)
        names_here = tuple(rows)
        if names_here not in full:
            full.clear()
            extra_rows = sparse.csr_matrix(np.array([more[k] for k in rows])) if rows else None
            full[names_here] = quick(sparse.vstack([a, extra_rows], format="csr") if rows else a)
        value, lw = np.r_[value, [rows[k] for k in rows]], np.r_[lw, [TESTS["weight"]] * len(rows)]
        begin = w0 * np.exp(0.3 * jitter[int(start[1:])]) if start[0] == "j" else w0
        begin = begin * (total / begin.sum())
        t = time.time()
        w, path = solve_constraint_system(full[names_here], value, begin, target_loss_weights=lw, target_loss_cap=1.0, mass="conserve", max_weight_ratio=8.0, l2_lambda=0.0, epochs=epochs, learning_rate=0.02, seed=0, mass_parametrization="softmax")
        e = a @ w
        err = np.abs(e - value[: len(e)]) / np.maximum(np.abs(value[: len(e)]), 1)
        report["solves"][key] = {"loss": relative_error_loss(e, value[: len(e)], target_loss_weights=lw[: len(e)], target_loss_cap=1.0), "last": float(path[-1]), "500 before": float(path[-500]), "within 10%": float((err <= 0.1).mean()), "ess": ess(w), "rows": {k: [float(more[k] @ w), rows.get(k)] for k in more}, "seconds": time.time() - t}
        solved[key] = w
        say(key, report["solves"][key])
        save()
    solved["public"], solved["start"] = w1, w0
    report["more"] = {k: {x: float(v @ w) for x, v in more.items()} for k, w in solved.items()}
    with np.load("homes.npz") as z:
        h = {k: z[k] for k in z.files}
    at = np.argsort(ids)
    spot = at[np.searchsorted(ids, h["household_id"], sorter=at)]
    if not np.array_equal(ids[spot], h["household_id"]) or len(spot) != n:
        raise ValueError("homes do not match")
    report["sums"] = {key: {c: float((v * w[spot]).sum()) for c, v in h.items() if c != "household_id"} for key, w in solved.items()}
    big = [k for k in TESTS["big"] if k in solved]
    later["x"] = units(os.environ["PYTHON_X"], "x", False)
    report["tables w"] = {k: cells.tables(u, p, pd.Series(w, index=ids), small=k not in big) for k, w in solved.items()}
    save()
    np.savez_compressed(out / "weights.npz", household_id=ids, **{k: solved[k].astype("float32") for k in TESTS["weights kept"] if k in solved})
    say("tables w")
    del u, p
    gc.collect()
    say("units x rc", later["x"].wait())
    u, p = cells.load("units-x.npz")
    report["check x"] = cells.check(u)
    report["tables x"] = {k: cells.tables(u, p, pd.Series(solved[k], index=ids), small=True) for k in big}
    save()
    say("done")


if __name__ == "__main__":
    if sys.argv[1] == "work":
        work(Path(sys.argv[2]), int(sys.argv[3]) if sys.argv[3].isdigit() else sys.argv[3], sys.argv[4] == "1")
    else:
        try:
            main(sys.argv[1], Path(sys.argv[2]).resolve())
        except Exception:
            traceback.print_exc()
            sys.exit(3)

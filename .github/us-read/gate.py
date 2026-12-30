"""Meet the real file, the real model and the real solver once, before the many jobs start.

gate.py model <blocks> <surface>: one block through every engine step, with December's flags. Its
target rows must equal December's finished matrix. gate.py solver: fit() against the release tool's
own calibrate_surface on made-up numbers. Prints times and pass or fail."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def model(folder, src):
    from assemble import block, same_rows
    from blocks import FLAG, load
    from common import SIZE, digest, homes as all_homes, read_json, split, specs, start_weights
    from payable import engine_pass, measure
    from remake import T, children, materialize

    clock = time.time()

    def tell(what):
        print(f"{time.time() - clock:7.0f} s  {what}", flush=True)

    h = all_homes(src / "homes.parquet")
    assert len(digest(start_weights(h.w0.to_numpy(float)))) == 64
    chunk, low, units, homes = load(folder, 0)
    facts = engine_pass(chunk.frame, measure)
    tell("payable")
    assert np.array_equal(facts["paid"], facts["payable"] * units.old)
    assert np.array_equal(chunk.frame.table("spm_unit")[FLAG], units.old)
    children(chunk.frame, facts["payable"], homes["children"], "old")
    tell("poverty")
    rows = read_json(src / "rows.json")["rows"]
    engine, county, acs, population = split(rows)
    assert len(rows) == 38006 and not county and not acs and population
    plan = T.cd_surface.plan_district_split(specs(engine))
    got = materialize(plan, chunk, low)
    tell("target rows")
    hi = min(len(h), low + SIZE)
    where = pd.Index([r["name"] for r in rows]).get_indexer([r["name"] for r in engine])
    want = sparse.load_npz(src / "matrix.npz").tocsr()[:, low:hi][where]
    worst = same_rows(block(got, "", low, hi, len(engine)), want)
    spines = h.household_spine.iloc[low:hi].value_counts().to_dict()
    tell(f"block at {low}, {spines}: equal to December, largest gap {worst:.2g}")


def solver():
    import build_us_acs_local_release as tool
    from microcosm.build.target_holdouts import csr_row_measure
    from microcosm.calibrate import Target, TargetSet
    from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

    from common import saves
    from results import SETTINGS, validate_weights
    from solve import fit

    rng = np.random.default_rng(3)
    n, m = 4000, 60
    dense = rng.gamma(2., 1., (m, n)) * (rng.random((m, n)) < .2)
    matrix = sparse.csr_array(dense)
    begin = rng.gamma(3., 20., n)
    target = (dense @ begin) * rng.uniform(.8, 1.25, m)
    rows = pd.DataFrame(dict(name=[f"row {i}" for i in range(m)], kind=[""] * (m - 4) + ["dollars"] * 2
                             + ["families"] * 2, target=target, old_target=target * rng.uniform(.9, 1.1, m),
                             weight=rng.uniform(1., 5., m)))
    ids = np.arange(n, dtype=np.int64)
    for arm, count in (("J", m), ("O", m - 4)):
        path = dict(fit(matrix, rows, arm, begin, 1500))
        assert sorted(path) == saves(1500)
        frame = Frame({"household": pd.DataFrame({"household_id": ids}),
                       "person": pd.DataFrame({"person_id": ids, "person_household_id": ids})},
                      EntitySchema(group_entities=("household",)),
                      {"household": Weights(begin, WeightKind.CALIBRATED)})
        value = (rows.target if arm == "J" else rows.old_target).to_numpy()[:count]
        targets = TargetSet([Target(name=rows.name[i], entity="household", measure=csr_row_measure(matrix, i, n),
                                    value=float(value[i]), period=2024, source="made up") for i in range(count)])
        options = {k: v for k, v in SETTINGS.items() if k not in ("method", "learning_rate", "mass")}
        for steps in (1350, 1500):
            result, done = tool.calibrate_surface(frame, targets, epochs=steps, epoch_batch=400,
                                                  target_loss_weights=rows.weight.to_numpy()[:count], **options)
            assert done == steps
            validate_weights(path[steps], begin)
            np.testing.assert_allclose(path[steps], result.weights, rtol=1e-6)
            assert not np.allclose(path[steps], begin, rtol=1e-3)
        assert not np.array_equal(path[1350], path[1500])
        print(f"fit() equals calibrate_surface for {arm} at 1,350 and 1,500 steps", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "model":
        model(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        assert sys.argv[1] == "solver"
        solver()

"""Meet the real file, the real model and the real solver once, before the many jobs start.

gate.py model <blocks> <surface> <diagnostics>: December's whole matrix against its published estimates,
the yardstick, and one block through every engine step. With December's flags its target rows must equal
December's finished matrix. The block of ACS homes then gets a draw and goes through once more.
gate.py solver: fit() against the release tool's own calibrate_surface on made-up numbers, in the sparse
arithmetic of the real fits. Prints times and pass or fail."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse


def model(folder, src, diag):
    from dataclasses import replace

    from assemble import block, check_published, check_surface, same_rows
    from blocks import FLAG, load
    from common import (ACS, DONOR, SIZE, Layout, digest, homes as all_homes, official, split, specs,
                        start_weights)
    from draw import checked_positions, choose
    from payable import engine_pass, measure
    from targets import yardstick
    from remake import T, children, materialize

    clock = time.time()

    def tell(what):
        print(f"{time.time() - clock:7.0f} s  {what}", flush=True)

    h = all_homes(src / "homes.parquet")
    assert len(digest(start_weights(h.w0.to_numpy(float)))) == 64
    rows = check_surface(src, diag)
    assert len(yardstick(rows, official())) == 38006 + 102
    matrix = sparse.load_npz(src / "matrix.npz").tocsr()
    start, end = check_published(matrix, h, rows)
    tell(f"December's matrix gives its published estimates: largest gaps {start:.2g} at the start, {end:.2g} at the end")
    chunk, low, units, homes = load(folder, 0)
    facts = engine_pass(chunk.frame, measure)
    tell("payable")
    assert np.array_equal(facts["paid"], facts["payable"] * units.old)
    assert np.array_equal(chunk.frame.table("spm_unit")[FLAG], units.old)
    children(chunk.frame, facts["payable"], homes["children"], "old")
    tell("poverty")
    engine, county, acs, population = split(rows)
    assert len(rows) == 38006 and not county and not acs and population
    plan = T.cd_surface.plan_district_split(specs(engine))
    got = materialize(plan, chunk, low)
    tell("target rows")
    hi = min(len(h), low + SIZE)
    where = pd.Index([r["name"] for r in rows]).get_indexer([r["name"] for r in engine])
    want = matrix[:, low:hi][where]
    worst = same_rows(block(got, "", low, hi, len(engine)), want)
    here = h.iloc[low:hi]
    spines = here.household_spine.value_counts().to_dict()
    tell(f"block at {low}, {spines}: equal to December, largest gap {worst:.2g}")
    assert set(spines) == {ACS if low else DONOR}  # The two blocks of this check cover both kinds of homes.

    units = units.assign(**facts)
    pos = checked_positions(here, units)
    families = pd.Series(here.w0.to_numpy(float)[pos] * units.share).groupby(units.state).sum()
    states = tuple(sorted(map(int, set(here.state_fips))))
    goal = {s: float(families[s]) / 2 for s in states}
    flag, _ = choose(here, units, dict(families=goal, dollars=goal), Layout(
        homes=len(here), size=len(here), units=len(units), states=states))
    changed = int((flag != units.old).sum())
    tell(f"a draw at half of the payable families changes {changed} of {len(units)} flags")
    if not low:
        assert not changed  # Donor homes keep theirs.
        return
    assert (flag & (units.payable > 0)).any() and ((flag != units.old) & (units.payable > 0)).any()
    table = chunk.frame.table("spm_unit").assign(**{FLAG: flag})
    new = replace(chunk, frame=chunk.frame.replace_tables(spm_unit=table))
    children(new.frame, facts["payable"], homes["children"], "new")
    again = block(materialize(plan, new, low), "", low, hi, len(engine))
    tell(f"the same block with its new flags: {abs(again - want).nnz} cells of the target rows change")


def solver():
    from common import saves  # First, because it puts the release tool on the path.
    import build_us_acs_local_release as tool
    from microcosm.calibrate import solve as kernel
    from microcosm.build.target_holdouts import csr_row_measure
    from microcosm.calibrate import Target, TargetSet
    from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

    from results import FLOORS, SETTINGS, validate_weights
    from solve import fit

    assert (tool.DISTRICT_ESS_RELATIVE_FLOOR, tool.DISTRICT_ESS_FLOOR) == FLOORS
    rng = np.random.default_rng(3)
    n, m = 4000, 260
    dense = rng.gamma(2., 1., (m, n)) * (rng.random((m, n)) < .2)
    matrix = sparse.csr_array(dense)
    begin = rng.gamma(3., 20., n)
    # The real fits use the kernel's sparse arithmetic, so this one must too, in every arm.
    assert (m - 4) * n >= kernel._SPARSE_MIN_CELLS and matrix.nnz <= kernel._SPARSE_DENSITY_CUTOFF * (m - 4) * n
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
        model(*map(Path, sys.argv[2:]))
    else:
        assert sys.argv[1] == "solver"
        solver()

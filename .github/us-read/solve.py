"""Run the release kernel in the release tool's own batches and record the saved steps on the common yardstick."""
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd
from scipy import sparse

from common import (ARMS, BATCH, CHECKS, US, digest, official, read_json, saves, sha, start_weights,
                    write_json)
from draw import table
from results import SETTINGS, finish, label, validate_inputs, validate_weights
from targets import objective


def kish(w):
    return float(w.sum() ** 2 / np.square(w).sum()) if w.sum() > 0 else 0.


def sources(h):
    """One number per survey home, shared by its copies."""
    return h.groupby(["household_spine", "household_source_id"]).ngroup().to_numpy()


def describe(h, w, version):
    def by(col):
        return {str(k): kish(w[i]) for k, i in h.groupby(col).indices.items()}

    children = h.children.to_numpy(int)
    cells = np.minimum(children, 4) - 1 + 4 * h.married.to_numpy(int)
    weighted = children * w
    # Correctly rounded sums: adding a million weights one after the other can move a share across a limit.
    groups = [math.fsum(weighted[(cells == k) & (children > 0)]) for k in range(8)]
    summary = dict(groups=groups, citizen=float(w @ h.citizen), age17=float(w @ h.age17),
                   poor=float(w @ h["poor_" + version]), deep=float(w @ h["deep_" + version]))
    tanf = {}
    for state, i in h.groupby("state_fips").indices.items():
        cash = w[i] * h[version + "_dollars"].to_numpy()[i]
        tanf[str(state)] = dict(homes=int(np.count_nonzero(cash)), effective=kish(cash),
                                pap=float(w[i] @ h[version + "_pap"].to_numpy()[i]),
                                no=float(w[i] @ h[version + "_no"].to_numpy()[i]))
    return dict(children=summary, ess=kish(w), ess_source=kish(np.bincount(sources(h), w)),
                ess_state=by("state_fips"), tanf=tanf,
                ssi=float(w @ h["ssi_" + version]), ssi_count=float(w @ h["ssi_count_" + version]),
                ess_district=by("congressional_district_geoid"))


def district_operator(h, matrix, rows, controls):
    # Start with the actual state per-home values, retaining just the named district's columns.
    district = h.congressional_district_geoid.to_numpy(int)
    blocks = []
    for i, group in controls.groupby("parent"):
        row = rows.iloc[i]
        assert row.district == 0 and group.kind.eq(row.kind).all()
        assert group.district.is_unique and (group.district // 100 == row.state).all()
        a, b = matrix.indptr[i:i + 2]
        col, value = matrix.indices[a:b], matrix.data[a:b]
        assert (district[col] // 100 == row.state).all()
        at = pd.Index(group.district).get_indexer(district[col])
        keep = at >= 0
        blocks.append((group.index.to_numpy()[at[keep]], col[keep], value[keep]))
    r, c, v = [np.concatenate(xs) for xs in zip(*blocks)]
    return sparse.csr_matrix((v, (r, c)), shape=(len(controls), len(h)))


def fit(matrix, rows, arm, begin, steps):
    """Follow calibrate_surface: batches of 400 steps, each closing weight the next warm start.

    A check inside a batch gets a run of its own from the batch's start, so the path to the end stays
    the release's. Yields (step, weights)."""
    import build_us_acs_local_release as tool
    from microcosm.calibrate import Target, TargetSet, calibrate
    from microcosm.calibrate.stored_rows import StoredTargetRows
    from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

    assert (tool.SOLVER_METHOD, tool.SOLVER_LEARNING_RATE, tool.SOLVER_MASS) == (
        SETTINGS["method"], SETTINGS["learning_rate"], SETTINGS["mass"])
    assert all(SETTINGS[k] == v for k, v in tool.HISTORICAL_PENALTY.items())
    value, loss = objective(rows, arm)
    names = tuple(rows.name[:len(value)])
    ids = np.arange(len(begin), dtype=np.int64)
    frame = Frame({"household": pd.DataFrame({"household_id": ids}),
                   "person": pd.DataFrame({"person_id": ids, "person_household_id": ids})},
                  EntitySchema(group_entities=("household",)),
                  {"household": Weights(begin, WeightKind.CALIBRATED)})
    # Slice only the row offsets for O and C, sharing the data and index storage.
    ptr = matrix.indptr[:len(names) + 1]
    view = sparse.csr_array((matrix.data[:ptr[-1]], matrix.indices[:ptr[-1]], ptr),
                            shape=(len(names), len(ids)), copy=False)
    stored = StoredTargetRows(view, ids, names)
    targets = TargetSet([Target(name=k, entity="household", measure=k, value=float(v), period=2024,
                                source="December surface and fiscal 2024 HHS")
                         for k, v in zip(names, value, strict=True)])
    def run(warm, count):
        result = calibrate(frame, targets, weight_entity="household", target_rows=stored, epochs=count,
                           target_loss_weights=loss, warm_start_weights=warm, **SETTINGS)
        assert not result.skipped and len(result.loss_trajectory) == count
        assert np.array_equal(result.problem.target_vector, value)
        assert np.array_equal(result.target_loss_weights, loss)
        assert np.array_equal(result.initial_weights, begin)
        return result.weights.copy()

    yield 0, begin
    warm, done = None, 0
    while done < steps:
        count = min(BATCH, steps - done)
        for check in CHECKS[steps]:
            if done < check < done + count:
                yield check, run(warm, check - done)
        warm, done = run(warm, count), done + count
        yield done, warm


def solve(src, out, run, steps):
    import build_us_acs_local_release as tool

    assert run in ARMS and steps in CHECKS
    arm, start = run.split("-")
    version = label(arm)
    inputs = read_json(src / "inputs.json")
    validate_inputs(inputs)
    for f, expected in inputs["files"].items():
        assert sha(src / f) == expected
    out.mkdir(parents=True, exist_ok=True)
    for name in ("inputs.json", "yardstick.json", "districts.json", "published.npz"):
        shutil.copyfile(src / name, out / name)
    h = pd.read_parquet(src / "homes.parquet")
    assert np.array_equal(h.pos, np.arange(US.homes)) and h.household_id.is_unique
    assert set(h.state_fips) == set(US.states) and h.congressional_district_geoid.nunique() == US.districts
    np.savez_compressed(out / "columns.npz", household_id=h.household_id.to_numpy(np.int64),
                        district=h.congressional_district_geoid.to_numpy(np.int32),
                        source=sources(h).astype(np.int32))
    rows = pd.DataFrame(read_json(src / "yardstick.json"))
    controls = pd.DataFrame(read_json(src / "districts.json"))
    assert rows.name.is_unique and len(rows) == US.rows + 2 * len(US.states)
    matrix = sparse.csr_array(sparse.load_npz(src / f"{version}.npz"))
    matrix.eliminate_zeros()
    assert matrix.shape == (len(rows), len(h)) and matrix.dtype == np.float64
    assert matrix.has_canonical_format and np.isfinite(matrix.data).all()
    districts = district_operator(h, matrix, rows, controls)
    begin = h["w0" if start == "dec" else "n1"].to_numpy(float)
    assert (begin > 0).all() and digest(begin) == inputs["starts"][start]
    if start == "n1":
        np.testing.assert_allclose(begin, start_weights(h.w0.to_numpy(float)), rtol=1e-13, atol=0)
    value, loss = objective(rows, arm)
    np.savez(out / "fit.npz", target=value, weight=loss)
    points = saves(steps)
    count = len(points)
    weights = np.lib.format.open_memmap(out / "weights.npy", mode="w+", dtype=float, shape=(count, len(h)))
    est = np.empty((count, len(rows)))
    de = np.empty((count, len(controls)))
    def look(w):
        state = describe(h, w, version)
        gate = tool.district_ess_collapse_gate({
            "design": {"effective_sample_size_by_district": first["ess_district"]},
            "calibrated": {"effective_sample_size_by_district": state["ess_district"]},
        })
        assert not gate["failures"] and gate["criteria_met"] is not None
        state["gate"] = gate
        state["collapsed"] = sorted({str(x["district"]) for x in gate["collapsed"] + gate["below_floor"]})
        return state

    first, checks = describe(h, begin, version), {}
    for i, (step, w) in enumerate(fit(matrix, rows, arm, begin, steps)):
        assert step == points[i]
        validate_weights(w, begin)
        if step in CHECKS[steps]:
            checks[str(step)] = look(w)
        weights[i] = w
        est[i], de[i] = matrix @ w, districts @ w
        assert np.isfinite(est[i]).all() and np.isfinite(de[i]).all()
    assert i == count - 1 and digest(begin) == inputs["starts"][start]
    weights.flush()
    np.save(out / "estimates.npy", est)
    np.save(out / "district_estimates.npy", de)
    draw = table(h, h, official())
    if start == "dec" and version == "new":
        for j in range(US.rows, len(rows)):
            r = rows.iloc[j]
            assert np.isclose(est[0, j], draw[str(r.state)]["drawn_" + r.kind], rtol=1e-11)
    write_json(out / "summary.json", dict(start=first, checks=checks, draw=draw))
    finish(out, run, steps)


if __name__ == "__main__":
    solve(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]))

"""Bind each solve to its inputs and check all eight opened folders before interpreting any result."""
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

from common import (ARMS, BATCH, CHECKS, ENGINE, HERE, PINS, SHA, SOLVER, SURFACE_RUN, US,
                    digest, official, read_json, saves, sha, write_json)
from districts import FEED_SHA
from targets import TANF, check_original, objective

OUTPUTS = ("inputs.json", "yardstick.json", "districts.json", "summary.json",
           "published.npz", "weights.npy", "estimates.npy", "district_estimates.npy", "fit.npz", "columns.npz")
FLOORS = (.25, 15.)  # The release tool's own limits for a district: share of its start, effective homes.
SETTINGS = dict(method="adam", learning_rate=.02, mass="conserve", max_weight_ratio=5.,
                l2_lambda=0., l2_basis="record", mass_parametrization="projection",
                target_loss_cap=1., seed=0)
SCRIPTS = ("common", "draw", "blocks", "payable", "remake", "districts", "targets", "assemble", "solve", "results")


def label(arm):
    return "new" if arm in ("J", "T") else "old"


def hashes():
    return {s: sha(HERE / f"{s}.py") for s in SCRIPTS}


def finish(out, run, steps):
    files = {f: sha(out / f) for f in OUTPUTS}
    write_json(out / "result.json", dict(
        run=run, batch=BATCH, checkpoints=saves(steps), files=files,
        solver=SOLVER, pins=PINS[SOLVER], scripts=hashes(), settings=SETTINGS,
        matrix=label(run[0]), workflow=os.environ.get("GITHUB_RUN_ID", "fixture"),
        commit=os.environ.get("GITHUB_SHA", "fixture"),
    ))
    (out / "result.sha256").write_text(sha(out / "result.json") + "\n")


def validate_inputs(inputs):
    assert inputs["engine"] == ENGINE and inputs["surface_run"] == SURFACE_RUN
    assert inputs["local"] == SHA["local.h5"] and inputs["diagnostics"] == SHA["diag.json"]
    assert inputs["feed"] == FEED_SHA and inputs["hhs"] == SHA["hhs_tanf_2024.json"]
    assert set(inputs["source"]) == {"rows.json", "homes.parquet", "matrix.npz"}
    assert set(inputs["files"]) == {"old.npz", "new.npz", "homes.parquet", "published.npz",
                                    "yardstick.json", "districts.json"}
    assert set(inputs["starts"]) == {"dec", "n1"}
    assert inputs["starts"]["dec"] != inputs["starts"]["n1"]
    for value in (inputs["draw"], *inputs["source"].values(), *inputs["files"].values(), *inputs["starts"].values()):
        assert re.fullmatch("[0-9a-f]{64}", value)


def validate_weights(w, begin):
    assert np.isfinite(w).all() and (w >= 0).all()
    assert (w <= begin * SETTINGS["max_weight_ratio"] * (1 + 1e-9)).all()
    assert np.isclose(w.sum(), begin.sum(), rtol=1e-8, atol=0)


def finite(obj):
    if isinstance(obj, dict):
        for x in obj.values():
            finite(x)
    elif isinstance(obj, list):
        for x in obj:
            finite(x)
    elif isinstance(obj, float):
        assert np.isfinite(obj)


def check_summary(doc, rows, controls, layout, weights, points, district, source):
    finite(doc)
    assert set(doc) == {"draw", "start", "checks"}
    assert list(map(int, doc["checks"])) == list(CHECKS[points[-1]])
    moments = [(doc["start"], weights[0])] + [
        (item, weights[points.index(int(step))]) for step, item in doc["checks"].items()]
    states = set(map(str, layout.states))
    assert set(doc["draw"]) == states
    for kind in TANF:
        part = rows[rows.kind == kind]
        assert sorted(part.state) == list(layout.states)
        for r in part.itertuples():
            assert r.family == "hhs_acf_tanf" and r.district == 0 and r.weight > 0
            assert r.target == r.old_target == controls[kind][r.state]
            assert r.target == doc["draw"][str(r.state)]["official_" + kind]
    for item, w in moments:
        assert item["ess"] > 0 and set(item["tanf"]) == set(item["ess_state"]) == states
        for key, x in (("ess", w), ("ess_source", np.bincount(source, w))):
            assert np.isclose(item[key], x.sum() ** 2 / np.square(x).sum(), rtol=1e-10)
        assert len(item["ess_district"]) == layout.districts
        for key, codes in (("ess_district", district), ("ess_state", district // 100)):
            totals = np.bincount(codes, weights=w)
            squared = np.bincount(codes, weights=np.square(w))
            areas = np.unique(codes)
            assert set(item[key]) == set(map(str, areas))
            expected = np.divide(totals ** 2, squared, out=np.zeros_like(totals), where=squared > 0)
            np.testing.assert_allclose([item[key][str(k)] for k in areas], expected[areas], rtol=1e-10)
        c = item["children"]
        assert len(c["groups"]) == 8 and min(c["groups"]) >= 0
        total = sum(c["groups"])
        assert 0 <= c["deep"] <= c["poor"] <= total + 1e-6
        assert 0 <= c["citizen"] <= total + 1e-6 and 0 <= c["age17"] <= total + 1e-6
    a = doc["start"]["ess_district"]
    for item in doc["checks"].values():
        b, gate = item["ess_district"], item["gate"]
        assert a.keys() == b.keys()
        assert gate["criteria_met"] is not None and not gate["failures"]
        assert gate["n_districts"] == layout.districts
        assert (gate["relative_floor"], gate["absolute_floor"]) == FLOORS
        assert {str(x["district"]) for x in gate["collapsed"]} == {
            k for k in a if b[k] < gate["relative_floor"] * a[k]}
        assert {str(x["district"]) for x in gate["below_floor"]} == {
            k for k in a if b[k] < gate["absolute_floor"]}
        bad = {str(x["district"]) for x in gate["collapsed"] + gate["below_floor"]}
        assert gate["criteria_met"] == (not bad)
        assert bad == set(item["collapsed"]) <= b.keys()


def load_one(folder, layout, controls):
    assert (folder / "result.sha256").read_text().strip() == sha(folder / "result.json")
    doc = read_json(folder / "result.json")
    run = doc["run"]
    assert run in ARMS and doc["matrix"] == label(run[0])
    assert doc["solver"] == SOLVER and tuple(doc["pins"]) == PINS[SOLVER]
    assert doc["settings"] == SETTINGS and doc["batch"] == BATCH and doc["scripts"] == hashes()
    assert doc["files"] == {f: sha(folder / f) for f in OUTPUTS}
    inputs = read_json(folder / "inputs.json")
    validate_inputs(inputs)
    for name in ("yardstick.json", "districts.json", "published.npz"):
        assert inputs["files"][name] == doc["files"][name]
    rows = pd.DataFrame(read_json(folder / "yardstick.json"))
    assert len(rows) == layout.rows + len(layout.states) * len(TANF)
    assert rows.name.is_unique and not rows.isna().any().any()
    assert np.isfinite(rows.select_dtypes("number")).all().all()
    check_original(rows.iloc[:layout.rows], layout)
    target, weight = objective(rows, run[0])
    with np.load(folder / "fit.npz", allow_pickle=False) as fit:
        assert np.array_equal(target, fit["target"]) and np.array_equal(weight, fit["weight"])
    with np.load(folder / "published.npz", allow_pickle=False) as z:
        start, published = z["start"], z["end"]
        assert start.shape == published.shape == (layout.rows,) and np.isfinite([start, published]).all()
    d = pd.DataFrame(read_json(folder / "districts.json"))
    assert not d.isna().any().any() and not d.duplicated(["kind", "district"]).any()
    assert np.isfinite(d.target).all() and (d.target > 0).all()
    parents = rows.iloc[d.parent]
    assert np.array_equal(parents.kind, d.kind) and np.array_equal(parents.state, d.district // 100)
    assert d.held.dtype == bool and d.at_large.dtype == bool and not (d.held & d.at_large).any()
    points = doc["checkpoints"]
    steps = points[-1]
    assert steps in CHECKS and points == saves(steps)
    weights = np.load(folder / "weights.npy", mmap_mode="r")
    assert weights.shape == (len(points), layout.homes) and weights.dtype == np.float64
    assert (weights[0] > 0).all() and digest(weights[0]) == inputs["starts"][run.split("-")[1]]
    for w in weights:
        validate_weights(w, weights[0])
    est = np.load(folder / "estimates.npy")
    de = np.load(folder / "district_estimates.npy")
    assert est.shape == (len(points), len(rows)) and np.isfinite(est).all()
    if run == "O-dec":
        np.testing.assert_array_less(np.abs(est[0][:layout.rows] - start) / np.maximum(np.abs(start), 1.), 1e-5)
    assert de.shape == (len(points), len(d)) and np.isfinite(de).all()
    with np.load(folder / "columns.npz", allow_pickle=False) as z:
        ids, cd, source = z["household_id"], z["district"], z["source"]
        assert ids.shape == cd.shape == source.shape == (layout.homes,) and len(np.unique(ids)) == layout.homes
        assert cd.dtype.kind in "iu" and (cd > 0).all() and source.dtype.kind in "iu" and (source >= 0).all()
    summary = read_json(folder / "summary.json")
    check_summary(summary, rows, controls, layout, weights, points, cd, source)
    assert set(summary["start"]["ess_district"]) == set(map(str, d.district.unique()))
    identity = (doc["workflow"], doc["commit"], doc["files"]["inputs.json"], digest(ids), digest(cd),
                digest(source))
    return run, identity, dict(steps=steps, points=points, rows=rows, est=est, districts=d,
                               district_est=de, published=published, inputs=doc["files"]["inputs.json"], **summary)


def load_runs(root: Path, layout=US, controls=None):
    if controls is None:
        controls = official()
    paths = sorted(root.rglob("result.json"))
    if len(paths) != len(ARMS):
        raise ValueError("Expected one opened result for each of the eight runs")
    identities, runs = set(), {}
    for path in paths:
        name, identity, result = load_one(path.parent, layout, controls)
        if name in runs:
            raise ValueError(f"Duplicate solve {name}")
        runs[name] = result
        identities.add(identity)
    if set(runs) != set(ARMS) or len(identities) != 1:
        raise ValueError("Missing arm or mixed input and workflow hashes")
    for start in ("dec", "n1"):
        for a, b in (("O", "C"), ("J", "T")):
            np.testing.assert_array_equal(runs[f"{a}-{start}"]["est"][0], runs[f"{b}-{start}"]["est"][0])
    return runs

"""Recompute December engine rows with the draw and count poor children under both flag sets."""
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from blocks import FLAG, load, positions
from common import ACS, N, SIZE, sha, specs, split
from payable import calculate, checked_cash, engine_pass
from microcosm.build.us_runtime.household_batches import group_to_household_positions
import build_us_acs_local_release as T
import build_us_fiscal_refresh_release as fiscal


def poverty(sim, part):
    payable, _ = checked_cash(sim, part)
    resources = calculate(sim, "spm_unit_net_income")
    threshold = calculate(sim, "spm_unit_spm_threshold")
    assert (threshold > 0).all()
    # December's release tool can run with or without the optional SSA rows.
    # Keep its QA measure of annual SSI either way.
    p = part.table("person")
    pu = positions(part.table("spm_unit").spm_unit_id, p.person_spm_unit_id)
    ssi = calculate(sim, "ssi")
    assert ssi.shape == pu.shape
    return dict(payable=payable, poor=resources < threshold, deep=resources < threshold / 2,
                ssi=np.bincount(pu, np.maximum(ssi, 0), minlength=len(payable)),
                ssi_count=np.bincount(pu, ssi > 0, minlength=len(payable)))


def children(frame, payable, expected, label):
    result = engine_pass(frame, poverty)
    assert np.array_equal(result.pop("payable"), payable)
    p = frame.table("person")
    pu = positions(frame.table("spm_unit").spm_unit_id, p.person_spm_unit_id)
    uh = group_to_household_positions(frame, "spm_unit")
    kids = np.bincount(pu[p.age.to_numpy(float) < 18], minlength=len(uh))
    assert np.array_equal(np.bincount(uh, kids, minlength=len(expected)), expected)
    return {f"{name}_{label}": np.bincount(
        uh, values * kids if name in ("poor", "deep") else values, minlength=len(expected))
        for name, values in result.items()}


def materialize(plan, chunk, low, prefix=""):
    got = T._materialize_chunk(
        fiscal, plan, chunk, batch=5000, refuse_population_aggregates=True,
        expected_compiled_names=frozenset(s.name for s in plan.engine_specs),
    )
    assert got.households == len(chunk.household_ids)
    r, c, v = (np.concatenate(x) for x in got.matrix_parts)
    assert v.dtype == np.float32 and np.isfinite(v).all()
    assert ((c >= chunk.low) & (c < chunk.low + got.households)).all()
    return {prefix + "r": r, prefix + "c": c + (low - chunk.low), prefix + "v": v}


def remake(folder, out, b, rows_path, draw):
    chunk, low, units, homes = load(folder, b)
    path = draw / f"flags-{low:07d}.parquet"
    expected = json.loads((draw / "input.json").read_text())
    assert sha(path) == expected[path.name] and sha(rows_path) == expected["rows.json"]
    flags = pd.read_parquet(path)
    for col in ("household_id", "spm_unit_id", "old"):
        assert np.array_equal(units[col], flags[col]), col
    assert flags.new.isin([True, False]).all()
    assert ((flags.new == flags.old) | (units.spine == ACS)).all()
    payable = flags.payable.to_numpy(float)
    assert np.isfinite(payable).all() and (payable >= 0).all()
    original = chunk.frame.table("spm_unit")
    changed = original.assign(**{FLAG: flags.new.to_numpy(bool)})
    new = replace(chunk, frame=chunk.frame.replace_tables(spm_unit=changed))
    assert np.array_equal(original[FLAG], units.old)
    for label, part in (("old", chunk), ("new", new)):
        homes.update(children(part.frame, payable, homes["children"], label))

    rows = json.loads(rows_path.read_text())["rows"]
    engine, county, acs, population = split(rows)
    assert len(rows) == 38006 and not county and not acs and population
    plan = T.cd_surface.plan_district_split(specs(engine))
    assert plan.n_rows == len(engine)
    if low == 0 or low + SIZE >= N:
        homes.update(materialize(plan, chunk, low, "old_"))
    homes.update(materialize(plan, new, low))
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f"part-{low:07d}.npz", low=low, flags_sha=expected[path.name], **homes)


if __name__ == "__main__":
    remake(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))

"""Reconcile old blocks, join new engine rows and attach both sets of TANF rows without moving a column."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import sparse

from common import (ENGINE, SHA, SURFACE_RUN, US, block_files, digest, homes, official,
                    read_json, sha, split, start_weights, write_json)
from districts import FEED_SHA
from targets import TANF, yardstick

TRAITS = ("children", "citizen", "age17", "married", "poor_old", "deep_old", "poor_new", "deep_new")
SSI = ("ssi_old", "ssi_new", "ssi_count_old", "ssi_count_new")


def check_surface(src, diag):
    assert sha(diag) == SHA["diag.json"]
    doc = read_json(src / "rows.json")
    rows = doc["rows"]
    expected = read_json(diag)["targets"]
    assert len(rows) == doc["all_rows"] == len(expected) == US.rows
    for i, (row, t) in enumerate(zip(rows, expected, strict=True)):
        assert row["at"] == i and row["name"] == t["target_name"]
        assert row["metadata"] == t["metadata"] and row["family"] == t["registry"]["family"]
        assert row["target"] == t["compiled_target"] and row["loss_weight"] == t["target_loss_weight"]
        assert row["start"] == t["initial_estimate"] and row["end"] == t["final_estimate"]
        assert np.isfinite([row[k] for k in ("start", "end", "target", "loss_weight")]).all()
    return rows


def check_published(matrix, h, rows):
    """December's matrix must give its published estimates at both of its weights. Returns the largest gaps."""
    gaps = []
    for col, key in (("w0", "start"), ("w_end", "end")):
        want = np.array([r[key] for r in rows], dtype=float)
        got = matrix.astype(float) @ h[col].to_numpy(float)
        gaps.append(float((np.abs(got - want) / np.maximum(np.abs(want), 1.)).max()))
    assert max(gaps) <= 1e-5, gaps
    return gaps


def block(z, prefix, low, hi, count):
    r, c, v = (z[prefix + k] for k in ("r", "c", "v"))
    assert r.shape == c.shape == v.shape and r.ndim == 1
    assert r.dtype.kind in "iu" and c.dtype.kind in "iu" and v.dtype == np.float32
    assert ((r >= 0) & (r < count)).all() and ((c >= low) & (c < hi)).all()
    assert np.isfinite(v).all()
    data = sparse.csr_matrix((v, (r, c - low)), shape=(count, hi - low))
    assert data.nnz == len(v), "repeated row and home"
    data.eliminate_zeros()
    return data


def same_rows(got, want):
    """Old flags must give December's rows again, to about single precision. Returns the largest gap."""
    assert got.shape == want.shape
    gap = abs(got.astype(float) - want.astype(float)).tocoo()
    if not gap.nnz:
        return 0.
    size = np.maximum(1., np.abs(np.asarray(want.tocsr()[gap.row, gap.col], float).ravel()))
    worst = float((gap.data / size).max())
    assert worst <= 1e-5, worst
    return worst


def assemble(h, records, original, parts, inputs, layout=US):
    assert original.shape == (len(records), len(h)) == (layout.rows, layout.homes)
    assert original.has_canonical_format and original.dtype == np.float32 and np.isfinite(original.data).all()
    assert h.household_id.is_unique and np.array_equal(h.pos, np.arange(len(h)))
    eng, county, acs, pop = split(records)
    assert not county and not acs and eng and pop
    names = [r["name"] for r in records]
    order = pd.Index([r["name"] for r in eng + pop])
    assert order.is_unique and len(order) == len(names)
    engine_ids = pd.Index(names).get_indexer(order[:len(eng)])
    pop_ids = pd.Index(names).get_indexer(order[len(eng):])
    assert (engine_ids >= 0).all() and (pop_ids >= 0).all()
    paths = block_files(parts, "part-{}.npz", layout)
    pieces, traits = [], []
    seen = np.zeros(len(h), bool)
    checks = 0
    for low, path in zip(layout.lows, paths, strict=True):
        hi = min(len(h), low + layout.size)
        with np.load(path, allow_pickle=False) as z:
            assert int(z["low"]) == low and not seen[low:hi].any()
            assert z["flags_sha"].item() == inputs[f"flags-{low:07d}.parquet"]
            assert np.array_equal(z["ids"], h.household_id.to_numpy()[low:hi])
            seen[low:hi] = True
            traits.append(pd.DataFrame({k: z[k] for k in TRAITS + SSI}, index=range(low, hi)))
            pieces.append(block(z, "", low, hi, len(eng)).tocsc())
            check = low in (0, layout.lows[-1])
            assert check == ("old_r" in z)
            if check:
                got = block(z, "old_", low, hi, len(eng))
                want = original[:, low:hi][engine_ids]
                print("old flags against December, largest gap", same_rows(got, want), flush=True)
                checks += 1
    assert checks == 2 and seen.all()
    t = pd.concat(traits)
    assert t.index.equals(h.index) and np.isfinite(t.to_numpy(float)).all()
    counts = t.drop(columns=["ssi_old", "ssi_new"])
    assert (t >= 0).all().all() and (counts == np.floor(counts.to_numpy(float))).all().all()
    assert (t.ssi_count_old <= h["size"]).all() and (t.ssi_count_new <= h["size"]).all()
    assert t.married.isin([0, 1]).all() and (t.children <= h["size"]).all()
    assert (t[["citizen", "age17", "poor_old", "poor_new"]].le(t.children, axis=0)).all().all()
    assert (t.deep_old <= t.poor_old).all() and (t.deep_new <= t.poor_new).all()
    # Assemble in column order. Only population totals are independent of the engine.
    new = sparse.hstack(pieces, format="csc")
    pieces.clear()
    new = new.tocsr()
    new = sparse.vstack((new, original[pop_ids]), format="csr")[order.get_indexer(names)]
    assert new.shape == original.shape and new.has_canonical_format
    return new, t


def append_cash(matrix, cash, h, rows, label):
    assert np.array_equal(cash.household_id, h.household_id)
    extra = rows.iloc[matrix.shape[0]:]
    assert len(extra) == 2 * h.state_fips.nunique()
    states = h.state_fips.to_numpy()
    parts = []
    for kind in TANF:
        x = cash[label + "_" + kind].to_numpy(float)
        assert np.isfinite(x).all() and (x >= 0).all()
        where = np.flatnonzero(x)
        index = extra[extra.kind == kind].reset_index(drop=True).state
        code = pd.Index(index).get_indexer(states[where])
        assert (code >= 0).all()
        parts.append(sparse.csr_matrix((x[where], (code, where)), shape=(len(index), len(h))))
    assert list(extra.kind) == [k for k in TANF for _ in range(h.state_fips.nunique())]
    return sparse.vstack([matrix, *parts], format="csr")


def main(src, parts, draw, district_path, diag, out):
    out.mkdir(parents=True, exist_ok=True)
    inputs = read_json(draw / "input.json")
    source = {p: sha(src / p) for p in ("rows.json", "homes.parquet", "matrix.npz")}
    assert all(inputs[k] == v for k, v in source.items())
    assert sha(draw / "cash.parquet") == inputs["cash.parquet"]
    district = read_json(district_path)
    assert district["rows_sha256"] == source["rows.json"]
    records = check_surface(src, diag)
    h = homes(src / "homes.parquet")
    cash = pd.read_parquet(draw / "cash.parquet")
    rows = yardstick(records, official())
    original = sparse.load_npz(src / "matrix.npz").tocsr()
    print("December's matrix against its published estimates, largest gaps", check_published(original, h, records))
    new, t = assemble(h, records, original, parts, inputs)
    for label, mat in (("old", original), ("new", new)):
        full = append_cash(mat, cash, h, rows, label)
        assert full.shape == (US.rows + 102, US.homes) and full.has_canonical_format
        sparse.save_npz(out / f"{label}.npz", full)
        del full
    h["n1"] = start_weights(h.w0.to_numpy(float))
    pd.concat([h, t, cash.drop(columns="household_id")], axis=1).to_parquet(out / "homes.parquet", index=False)
    write_json(out / "yardstick.json", rows.to_dict("records"))
    np.savez(out / "published.npz", start=[r["start"] for r in records], end=[r["end"] for r in records])
    write_json(out / "districts.json", district["districts"])
    write_json(out / "inputs.json", dict(
        engine=ENGINE, surface_run=SURFACE_RUN, source=source, draw=sha(draw / "input.json"),
        starts={"dec": digest(h.w0.to_numpy(float)), "n1": digest(h.n1.to_numpy(float))},
        local=SHA["local.h5"], diagnostics=SHA["diag.json"], hhs=SHA["hhs_tanf_2024.json"], feed=FEED_SHA,
        files={p.name: sha(p) for p in out.iterdir() if p.is_file()},
    ))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

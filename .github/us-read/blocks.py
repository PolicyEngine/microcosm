"""Cut a checked share of the December H5, retaining raw survey facts beside the projected engine inputs."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import ACS, DONOR, N, SHA, SIZE, sha

FLAG = "takes_up_tanf_if_eligible"
EARNED = ("employment_income_before_lsr", "self_employment_income_before_lsr")


def keys(frame, units):
    """The release's own identity of an ACS unit: SERIALNO and the lowest SPORDER of its members."""
    from microcosm.build.us_runtime.acs_local_snap_take_up import _acs_draw_keys
    return _acs_draw_keys(frame, units)


def positions(ids, members):
    index = pd.Index(ids)
    assert index.is_unique and not index.hasnans
    result = index.get_indexer(members)
    assert (result >= 0).all()
    return result


def survey(frame, uh):
    """Reduce the raw person answers before input projection, keeping all arrays in file order."""
    h, u, p = (frame.table(e) for e in ("household", "spm_unit", "person"))
    ph = positions(h.household_id, p.person_household_id)
    pu = positions(u.spm_unit_id, p.person_spm_unit_id)
    assert np.array_equal(uh[pu], ph) and (np.bincount(pu, minlength=len(u)) > 0).all()
    assert h.household_spine.isin([ACS, DONOR]).all()
    spine = h.household_spine.to_numpy()
    assert np.array_equal(spine[ph], p.person_spine)
    assert np.array_equal(spine[uh], u.spm_unit_spine)
    assert u[FLAG].isin([False, True]).all()
    acs = spine[ph] == ACS

    # The ACS asks PAP from age 15. A child's blank says nothing, an adult's blank is refused.
    pap = pd.to_numeric(p.PAP).to_numpy(float, na_value=np.nan)
    asked = acs & (pd.to_numeric(p.AGEP).to_numpy(float, na_value=np.nan) >= 15)
    assert not np.isinf(pap).any() and not (pap[acs] < 0).any() and not np.isnan(pap[asked]).any()
    # The build ranks by wages plus self-employment income per member of the unit.
    earned = p[list(EARNED)].apply(pd.to_numeric).to_numpy(float).sum(axis=1)
    assert np.isfinite(earned[acs]).all()
    # Its own grouped mean, too: another way of adding can put two families in the other order.
    mean = pd.DataFrame({"income": earned[acs]}, index=pu[acs]).groupby(level=0).agg({"income": "mean"}).income
    key = np.full(len(u), "", dtype=object)
    key[spine[uh] == ACS] = keys(frame, spine[uh] == ACS)
    units = pd.DataFrame({
        "spm_unit_id": u.spm_unit_id.to_numpy(),
        "household_id": h.household_id.to_numpy()[uh],
        "state": h.state_fips.to_numpy(int)[uh],
        "spine": spine[uh],
        "source": u.spm_unit_source_id.to_numpy(),
        "clone": u.spm_unit_support_clone_index.to_numpy(),
        "home_source": h.household_source_id.to_numpy()[uh],
        "home_clone": h.household_support_clone_index.to_numpy()[uh],
        "published_weight": frame.weights_for("household").values[uh],
        "old": u[FLAG].to_numpy(bool),
        "pap": np.bincount(pu[acs & (pap > 0)], minlength=len(u)) > 0,
        # Somebody was old enough to be asked, and all of them have a recorded zero.
        "no": (np.bincount(pu[asked], minlength=len(u)) > 0)
              & (np.bincount(pu[acs & (pap > 0)], minlength=len(u)) == 0),
        "income": mean.reindex(np.arange(len(u)), fill_value=0.).to_numpy(),
        "key": key,
    })
    assert not units.isna().any().any()

    # Use the ACS spouse relationship and the donor head's spouse line number.
    assert p.is_household_head.isin([False, True]).all()
    head = p.is_household_head.to_numpy(bool)
    spouse = pd.to_numeric(p.A_SPOUSE).fillna(0).to_numpy(float)
    rel = pd.to_numeric(p.RELSHIPP).to_numpy(float, na_value=np.nan)
    assert np.isfinite(rel[acs]).all()
    paired = (acs & np.isin(rel, [21, 23])) | (~acs & head & (spouse > 0))
    married = np.bincount(ph[paired], minlength=len(h)) > 0
    assert p.ssn_card_type.notna().all()
    citizen = p.ssn_card_type.eq("CITIZEN").to_numpy(bool)
    cit = pd.to_numeric(p.CIT).to_numpy(float, na_value=np.nan)[acs]
    assert np.isin(cit, [1, 2, 3, 4, 5]).all() and np.array_equal(cit <= 4, citizen[acs])
    age = p.age.to_numpy(float)
    assert np.isfinite(age).all() and (age >= 0).all()
    homes = pd.DataFrame({
        "ids": h.household_id.to_numpy(),
        "married": married,
        "children": np.bincount(ph[age < 18], minlength=len(h)),
        "citizen": np.bincount(ph[(age < 18) & citizen], minlength=len(h)),
        "age17": np.bincount(ph[age == 17], minlength=len(h)),
    })
    return units, homes, ph


def cut(path, out, k, of):
    import build_us_acs_local_release as T
    from microcosm.build.us_runtime.h5_io import LegacyCalibratedUSH5Households
    from microcosm.build.us_runtime.household_batches import group_to_household_positions
    from microcosm.build.us_runtime.local_materialize_pool import MaterializeChunkFiles
    from microcosm.frame.adapters.policyengine_us import PolicyEngineUSEngine

    lows = np.arange(0, N, SIZE)
    assert 0 <= k < of <= len(lows) and len(lows) >= 64
    mine = np.array_split(lows, of)[k]
    lo, hi = int(mine[0]), min(N, int(mine[-1]) + SIZE)
    out.mkdir(parents=True, exist_ok=True)
    with LegacyCalibratedUSH5Households(path, expected_sha256=SHA["local.h5"]) as reader:
        assert reader.n_households == N
        raw = reader.select(np.arange(lo, hi))
        ids = reader.household_ids[lo:hi].copy()
        assert np.array_equal(ids, raw.table("household").household_id)
    del reader
    uh = group_to_household_positions(raw, "spm_unit")
    units, homes, ph = survey(raw, uh)
    frame, _ = T.project_input_only(raw)
    names = set(PolicyEngineUSEngine().variables())
    for entity in frame.entities:
        table = frame.table(entity)
        key = f"{entity}_id"
        assert np.array_equal(table[key], raw.table(entity)[key])
        for col in names.intersection(table):
            assert not table[col].isna().any(), (entity, col)
    del raw
    T.assert_group_entities_nest_in_households(frame)
    T.assert_medicaid_claiming_tax_units_local(frame, work="TANF and credit")

    def chunks():
        for b, start in enumerate(range(0, len(ids), SIZE)):
            chunk = T._household_chunk(frame, ids, ph, b, start, SIZE)
            group = units[(uh >= start) & (uh < start + SIZE)]
            hh = homes.iloc[start:start + SIZE]
            assert np.array_equal(group.spm_unit_id, chunk.frame.table("spm_unit").spm_unit_id)
            assert np.array_equal(hh.ids, chunk.household_ids)
            group.to_parquet(out / f"unit-{b}.parquet", index=False)
            np.savez(out / f"home-{b}.npz", **{c: hh[c].to_numpy() for c in hh})
            yield chunk

    files = MaterializeChunkFiles.write(out / "chunks", chunks())
    assert len(files) == len(mine)
    records = [[name, digest, int(low), sha(out / f"unit-{b}.parquet"), sha(out / f"home-{b}.npz")]
               for b, ((name, digest), low) in enumerate(zip(files.files, mine, strict=True))]
    (out / "chunks.json").write_text(json.dumps(records))


def load(folder, b):
    from microcosm.build.us_runtime.household_batches import group_to_household_positions
    from microcosm.build.us_runtime.local_materialize_pool import MaterializeChunkFiles

    records = json.loads((folder / "chunks.json").read_text())
    assert 0 <= b < len(records)
    chunk = MaterializeChunkFiles([r[:2] for r in records])[b]
    _, _, low, unit_sha, home_sha = records[b]
    assert low == records[0][2] + chunk.low and low % SIZE == 0
    assert len(chunk.household_ids) == min(SIZE, N - low)
    assert sha(folder / f"unit-{b}.parquet") == unit_sha
    assert sha(folder / f"home-{b}.npz") == home_sha
    units = pd.read_parquet(folder / f"unit-{b}.parquet")
    with np.load(folder / f"home-{b}.npz") as f:
        homes = dict(f)
    h, u = (chunk.frame.table(e) for e in ("household", "spm_unit"))
    uh = group_to_household_positions(chunk.frame, "spm_unit")
    assert np.array_equal(homes["ids"], chunk.household_ids)
    assert np.array_equal(homes["ids"], h.household_id)
    assert np.array_equal(units.household_id, homes["ids"][uh])
    assert np.array_equal(units.spm_unit_id, u.spm_unit_id)
    assert np.array_equal(units.old, u[FLAG])
    return chunk, low, units, homes


if __name__ == "__main__":
    cut(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))

"""Draw ACS recipients once at w0 as the build does, then aggregate each SPM contribution to its own home."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from common import ACS, DONOR, US, block_files, homes, official, sha, write_json
# These three are the same at this kit's commit and in the build's TANF module.
from microcosm.build.stochastic_assignment import stable_identity_uniforms
from microcosm.build.us_runtime.acs_local_snap_take_up import _full_rate, _state_sums

SEED, SALT = 0, "takes_up_tanf_if_eligible"


def checked_positions(h, u):
    pos = pd.Index(h.household_id).get_indexer(u.household_id)
    assert (pos >= 0).all() and (np.bincount(pos, minlength=len(h)) > 0).all()
    for col, key in (("state", "state_fips"), ("spine", "household_spine"),
                     ("published_weight", "w_end"),
                     ("home_source", "household_source_id"), ("home_clone", "household_support_clone_index")):
        assert np.array_equal(u[col], h[key].to_numpy()[pos]), col
    return pos


def read_units(h, folder, layout):
    parts = []
    paths = block_files(folder, "units-{}.parquet", layout)
    for low, path in zip(layout.lows, paths, strict=True):
        part = pd.read_parquet(path)
        checked_positions(h.iloc[low:low + layout.size], part)
        parts.append(part)
    return pd.concat(parts, ignore_index=True), [len(p) for p in parts]


def tie(key):
    return stable_identity_uniforms([key], seed=SEED, salt=SALT)[0]


def nearest(mass, left):
    """How many units to take so that the sum lands nearest: the smaller number on an exact tie."""
    total = np.cumsum(mass)
    n = int(np.searchsorted(total, left))
    before = total[n - 1] if n else 0.
    return n + int(n < len(mass) and total[n] - left < left - before)


def choose(h, units, controls, layout=US):
    u = units.reset_index(drop=True)
    assert len(u) == layout.units and len(h) == layout.homes
    assert u.spm_unit_id.is_unique and not u.isna().any().any()
    assert set(u.state) == set(layout.states) == set(controls["families"]) == set(controls["dollars"])
    assert set(u.spine) <= {ACS, DONOR}
    assert all(pd.api.types.is_bool_dtype(u[k]) for k in ("old", "pap", "no"))
    assert not (u.pap & u.no).any() and not ((u.pap | u.no) & (u.spine != ACS)).any()
    assert np.isfinite(u[["income", "share", "paid", "payable"]]).all().all()
    assert u.share.between(0, 1).all() and (u.payable >= 0).all()
    np.testing.assert_allclose(u.share * 12, np.rint(u.share * 12), atol=1e-12, rtol=0)
    assert np.array_equal(u.paid, u.payable * u.old)
    assert np.array_equal(u.share > 0, u.payable > 0)
    pos = checked_positions(h, u)
    w0 = h.w0.to_numpy(float)[pos]
    assert np.isfinite(w0).all() and (w0 > 0).all()
    size = w0 * u.share.to_numpy(float)
    flag = u.old.to_numpy(bool, copy=True)
    acs = u.spine.eq(ACS).to_numpy()
    assert (u.key[acs] != "").all() and u.key[acs].is_unique and (u.key[~acs] == "").all()
    pap, income = u.pap.to_numpy(bool), u.income.to_numpy(float)
    order = np.zeros(len(u))
    order[acs] = stable_identity_uniforms(u.key[acs], seed=SEED, salt=SALT)
    code, donor = u.state.map("{:02d}".format).to_numpy(object), ~acs
    counted = _state_sums(code[donor], size[donor] * flag[donor])
    could = _state_sums(code[donor], size[donor])
    for state, idx in u.groupby("state", sort=True).indices.items():
        goal, key = controls["families"][state], f"{state:02d}"
        left = max(0., goal - counted.get(key, 0.))
        here = idx[acs[idx]]
        i = here[size[here] > 0]
        # Reporters of cash assistance first and in random order, then the lowest income.
        i = i[np.lexsort((order[i], np.where(pap[i], 0., income[i]), ~pap[i]))]
        flag[i] = np.arange(len(i)) < nearest(size[i], left)
        # A family that the program wouldn't pay in any month gets nothing. Its flag follows the full rate.
        rest = here[size[here] == 0]
        flag[rest] = order[rest] < _full_rate(goal, could.get(key, 0.) + float(size[i].sum()))
    assert not ((flag != u.old.to_numpy()) & ~acs).any()
    return flag, pos


def aggregate(h, u, pos, flag):
    def add(data):
        return np.bincount(pos, weights=np.asarray(data, float), minlength=len(h))

    data = {"household_id": h.household_id, "payable_families": add(u.share),
            "payable_dollars": add(u.payable), "payable_pap": add(u.share * u.pap)}
    for key, f in (("old", u.old.to_numpy()), ("new", flag)):
        data[key + "_families"] = add(f * u.share)
        data[key + "_dollars"] = add(f * u.payable)
        for answer in ("pap", "no"):
            data[key + "_" + answer] = add(f * u.share * u[answer])
    return pd.DataFrame(data)


def table(h, cash, controls):
    # Use a fixed reduction order on every runner, independent of its BLAS library.
    def total(w, x):
        return float(np.sum(w * np.asarray(x, float)))

    assert np.array_equal(h.household_id, cash.household_id)
    answer = {}
    for state, i in h.groupby("state_fips").indices.items():
        group, c = h.iloc[i], cash.iloc[i]
        w = group.w0.to_numpy(float)
        donor = group.household_spine.eq(DONOR).to_numpy()
        result = {}
        for kind in ("families", "dollars"):
            new = c["new_" + kind].to_numpy()
            old = c["old_" + kind].to_numpy()
            assert np.array_equal(new[donor], old[donor])
            result["official_" + kind] = controls[kind][state]
            payable = c["payable_" + kind].to_numpy()
            result["published_" + kind] = total(group.w_end.to_numpy(float), old)
            result["donor_" + kind] = total(w[donor], new[donor])
            result["payable_" + kind] = total(w, payable)
            result["available_" + kind] = result["donor_" + kind] + total(w[~donor], payable[~donor])
            result["drawn_" + kind] = total(w, new)
        goal = result["official_families"]
        result.update(payable_pap=total(w, c.payable_pap), pap=total(w, c.new_pap), no=total(w, c.new_no),
                      reached=result["drawn_families"] >= goal,
                      short=result["payable_families"] < goal,
                      donor_fixed_short=result["available_families"] < goal)
        answer[str(state)] = result
    return answer


def draw(src, units, out, clear, controls, layout=US):
    out.mkdir(parents=True, exist_ok=True)
    h = homes(src / "homes.parquet", layout)
    u, lengths = read_units(h, units, layout)
    flag, pos = choose(h, u, controls, layout)
    cash = aggregate(h, u, pos, flag)
    write_json(clear / "draw.json", table(h, cash, controls))
    cash.to_parquet(out / "cash.parquet", index=False)
    flags = u[["household_id", "spm_unit_id", "old", "payable"]].assign(new=flag)
    first = 0
    for low, length in zip(layout.lows, lengths, strict=True):
        flags.iloc[first:first + length].to_parquet(out / f"flags-{low:07d}.parquet", index=False)
        first += length
    assert first == layout.units
    write_json(out / "input.json", {p.name: sha(p) for p in out.glob("*.parquet")} |
               {name: sha(src / name) for name in ("homes.parquet", "rows.json", "matrix.npz")})


if __name__ == "__main__":
    draw(*map(Path, sys.argv[1:]), official())

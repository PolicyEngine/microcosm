"""Add the donor columns that round two's held-out totals need.

It builds the same families as ``donor.py`` and checks that they line up with
the cached arrays. The new arrays hold donor records, so they stay outside the
repository, beside the first cache.

    python retest_donor.py --donor <h5> --cache <folder outside the repository>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import donor
import numpy as np
import pandas as pd

from microcosm.frame.transport import _donor_extras, _drop_two_person_parent_cycles
from microcosm.frame.unit_construction import build_benefit_units

#: Current Population Survey status: at work, or with a job but not at work.
EMPLOYED_NOW = (1, 2)
#: The bureau's table counts a woman's own children aged 0 to 14.
OWN_CHILD_MAX_AGE = 14


def build(path: Path) -> dict[str, np.ndarray]:
    donor.PERSON_COLUMNS = [*donor.PERSON_COLUMNS, "PEMLR"]
    person, household = donor.read_donor(path)
    staged = _donor_extras(person, household)
    concept = pd.DataFrame(
        {
            "person_id": person["person_id"],
            "person_household_id": person["person_household_id"],
            "age": person["age"].astype(int),
            **staged["pointers"],
        }
    )
    _drop_two_person_parent_cycles(concept)
    homes = pd.DataFrame(
        {
            "household_id": household["household_id"],
            "reference_person_id": staged["reference_person_id"],
        }
    )
    units, membership = build_benefit_units(concept, homes, donor.FAMILY_RULE)
    index = pd.Index(concept["person_id"])
    age = concept["age"].to_numpy()
    young = age <= OWN_CHILD_MAX_AGE
    own = np.zeros(len(concept), dtype=int)
    youngest = np.full(len(concept), 999)
    for column in ("parent_1_person_id", "parent_2_person_id"):
        rows = np.flatnonzero(concept[column].notna().to_numpy() & young)
        parent = index.get_indexer(concept[column].iloc[rows].to_numpy(np.int64))
        np.add.at(own, parent, 1)
        np.minimum.at(youngest, parent, age[rows])
    head = index.get_indexer(units["family_head_person_id"])
    home = pd.Index(household["household_id"])
    unit = pd.Index(units["family_id"]).get_indexer(membership)
    parent_unit = np.full(len(units), -1)
    for column in ("parent_2_person_id", "parent_1_person_id"):
        named = concept[column].iloc[head]
        rows = np.flatnonzero(named.notna().to_numpy())
        parent = index.get_indexer(named.iloc[rows].to_numpy(np.int64))
        parent_unit[rows] = unit[parent]
    return {
        "p_employed_now": person["PEMLR"].isin(EMPLOYED_NOW).to_numpy(),
        "p_own_children": own,
        "p_youngest_own_child": youngest,
        "u_head_age": age[head],
        "u_head_female": person["is_female"].to_numpy(bool)[head],
        "u_parent_unit": parent_unit,
        "check_p_unit": unit,
        "check_p_age": person["age"].to_numpy(float),
        "check_u_hh": home.get_indexer(units["family_household_id"]),
    }


def load(cache: Path) -> dict[str, np.ndarray]:
    """Round one's arrays with round two's added."""

    data = donor.load_cache(cache)
    with np.load(cache / "retest.npz") as stored:
        return data | {name: stored[name] for name in stored.files}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    if donor.HERE.parents[3] in args.cache.resolve().parents:
        raise SystemExit("The cache holds donor records: put it outside the repo.")
    if args.donor.stat().st_size != donor.load_plan()["donor"]["size_bytes"]:
        raise SystemExit("The donor's size differs from New Zealand's pin.")
    arrays = build(args.donor)
    first = donor.load_cache(args.cache)
    for name in [key for key in arrays if key.startswith("check_")]:
        if not np.array_equal(arrays.pop(name), first[name.removeprefix("check_")]):
            raise SystemExit(f"{name} doesn't line up with the first cache.")
    np.savez(args.cache / "retest.npz", **arrays)
    print(args.cache / "retest.npz", {k: len(v) for k, v in arrays.items()})


if __name__ == "__main__":
    main()

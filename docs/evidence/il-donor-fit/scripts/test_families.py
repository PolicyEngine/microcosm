"""Family types, cache guards and cell limits, on made-up households.

python -m pytest -q docs/evidence/il-donor-fit/scripts
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))

import donor  # noqa: E402
import measures  # noqa: E402

HOMES = donor.HERE.parents[3]


def families(*people: tuple) -> dict:
    """One household. A person is (age, partner, parent 1, parent 2), by row."""

    ids = np.arange(1, len(people) + 1)

    def point(at: int) -> pd.Series:
        named = [None if row[at] is None else row[at] + 1 for row in people]
        return pd.Series(named, dtype="Int64")

    concept = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": 1,
            "age": [row[0] for row in people],
            "partner_person_id": point(1),
            "parent_1_person_id": point(2),
            "parent_2_person_id": point(3),
        }
    )
    homes = pd.DataFrame({"household_id": [1], "reference_person_id": [1]})
    return donor.build_families(concept, homes)


def kinds(*people: tuple) -> list[int]:
    return families(*people)["kind"].tolist()


def test_a_couple_raising_an_unparented_child_is_not_also_childless() -> None:
    got = families((40, 1, None, None), (38, 0, None, None), (8, None, None, None))
    assert got["kind"].tolist() == [donor.COUPLE_MINOR]
    assert got["children"].tolist() == [1]
    # The first version's rule called this couple childless too.
    assert not got["named_as_parent"][0]


def test_a_minor_with_parents_in_two_families_makes_neither_parent_grown() -> None:
    got = families((30, None, None, None), (31, None, None, None), (5, None, 0, 1))
    assert got["kind"].tolist() == [donor.LONE_MINOR, donor.SINGLE]
    assert got["children"].tolist() == [1, 0]
    # The first version's rule gave the second parent a youngest child of 18+.
    assert got["named_as_parent"][1]


def test_the_second_parent_with_a_new_partner_is_a_couple_without_children() -> None:
    assert kinds(
        (30, None, None, None),
        (31, 2, None, None),
        (29, 1, None, None),
        (5, None, 0, 1),
    ) == [donor.LONE_MINOR, donor.COUPLE]


@pytest.mark.parametrize(
    ("people", "expected"),
    [
        ([(30, None, None, None)], [donor.SINGLE]),
        ([(60, 1, None, None), (58, 0, None, None)], [donor.COUPLE]),
        (
            [(60, 1, None, None), (58, 0, None, None), (25, None, 0, 1)],
            [donor.COUPLE_GROWN, donor.SINGLE],
        ),
        (
            [(60, None, None, None), (25, None, 0, None)],
            [donor.LONE_GROWN, donor.SINGLE],
        ),
        # The youngest child decides: a minor beside a grown child.
        (
            [(45, None, None, None), (20, None, 0, None), (9, None, 0, None)],
            [donor.LONE_MINOR, donor.SINGLE],
        ),
        # A grown child counts once, for the first parent.
        (
            [(60, None, None, None), (58, None, None, None), (25, None, 0, 1)],
            [donor.LONE_GROWN, donor.SINGLE, donor.SINGLE],
        ),
        # Eighteen is grown, seventeen is not.
        (
            [(45, None, None, None), (18, None, 0, None)],
            [donor.LONE_GROWN, donor.SINGLE],
        ),
        ([(45, None, None, None), (17, None, 0, None)], [donor.LONE_MINOR]),
    ],
)
def test_each_family_has_the_expected_type(people: list, expected: list) -> None:
    assert kinds(*people) == expected


def test_type_columns_never_count_a_family_twice() -> None:
    """Random households: types split the families, and minors set the type."""

    rng = np.random.default_rng(7)
    for _ in range(300):
        people = []
        for at in range(rng.integers(1, 7)):
            older = [
                k for k, row in enumerate(people) if row[0] >= 18 and at and k < at
            ]
            parents = rng.permutation(older)[: rng.integers(0, 3)].tolist()
            age = int(rng.integers(0, 80)) if at else int(rng.integers(18, 80))
            if parents:
                age = min(age, min(people[k][0] for k in parents) - 15)
            people.append((max(age, 0), None, *(parents + [None, None])[:2]))
        free = [k for k, row in enumerate(people) if row[0] >= 18 and row[2] is None]
        if len(free) >= 2 and rng.random() < 0.6:
            a, b = free[:2]
            people[a] = (people[a][0], b, *people[a][2:])
            people[b] = (people[b][0], a, *people[b][2:])
        got = families(*people)
        kind, children = got["kind"], got["children"]
        minor = np.isin(kind, (donor.COUPLE_MINOR, donor.LONE_MINOR))
        assert np.array_equal(minor, children > 0)
        paired = (donor.COUPLE, donor.COUPLE_MINOR, donor.COUPLE_GROWN)
        assert np.array_equal(np.isin(kind, paired), got["couple"])
        assert children.sum() == got["child"].sum()
        counted = sum((kind == k).astype(int) for k in measures.FAMILY_TYPES.values())
        assert np.array_equal(counted, (kind != donor.SINGLE).astype(int))


@pytest.mark.parametrize("folder", [".", "docs", "docs/evidence/il-donor-fit"])
def test_the_cache_cannot_sit_in_the_repository(folder: str) -> None:
    with pytest.raises(SystemExit, match="outside the repo"):
        donor.refuse_repo(HOMES / folder)
    donor.refuse_repo(HOMES.parent / "elsewhere")


def test_a_changed_donor_of_the_same_size_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "donor"
    path.write_bytes(b"abcd")
    pin = {"donor": {"size_bytes": 4, "sha256": hashlib.sha256(b"abcd").hexdigest()}}
    assert donor.verify_donor(path, pin) == pin["donor"]["sha256"]
    path.write_bytes(b"abce")
    with pytest.raises(SystemExit, match="SHA-256"):
        donor.verify_donor(path, pin)


def test_a_cached_file_must_match_the_receipt(tmp_path: Path) -> None:
    digest = donor.load_plan()["donor"]["sha256"]
    (tmp_path / "a.npz").write_bytes(b"one")
    donor.bind(tmp_path, "a.npz", digest, {"donor_sha256": digest})
    assert donor.verify_cache(tmp_path, "a.npz") == tmp_path / "a.npz"
    (tmp_path / "a.npz").write_bytes(b"two")
    with pytest.raises(SystemExit, match="pinned donor"):
        donor.verify_cache(tmp_path, "a.npz")
    with pytest.raises(SystemExit, match="another donor"):
        donor.bind(tmp_path, "a.npz", "0" * 64)
    receipt = {"donor_sha256": "0" * 64, "cache_sha256": {}}
    (tmp_path / "receipt.json").write_text(json.dumps(receipt))
    with pytest.raises(SystemExit, match="pinned donor"):
        donor.verify_cache(tmp_path, "a.npz")


def test_cell_limits_use_unrounded_support_and_the_money() -> None:
    limits = {"cell_ess_min": 100, "cell_single_donor_share_max": 0.1}
    good = {
        "effective_source_households": 100.0,
        "largest_source_share": 0.1,
        "largest_source_wage_share": 0.1,
        "wage_contribution_cv": 2.0,
    }
    assert measures.enough([good], limits)
    for name, value in (
        ("effective_source_households", 99.96),
        ("largest_source_share", 0.11),
        ("largest_source_wage_share", 0.11),
        ("wage_contribution_cv", 2.01),
    ):
        assert not measures.enough([good, {**good, name: value}], limits)


def test_one_high_wage_donor_shows_in_the_cell() -> None:
    n = 200
    data = {
        "hh_source": np.arange(n),
        "u_hh": np.arange(n),
        "u_children": np.ones(n, dtype=int),
        "u_couple": np.zeros(n, dtype=bool),
        "p_unit": np.arange(n),
        "p_child": np.zeros(n, dtype=bool),
    }
    wage = np.full(n, 1000.0)
    wage[0] = 1_000_000.0
    cells = measures.family_cells(data, wage, np.ones(n), 10_000)
    cell = next(c for c in cells if c["children"] == "1" and c["cell"] == "all")
    assert cell["effective_source_households"] == pytest.approx(n)
    assert cell["largest_source_wage_share"] > 0.8
    limits = {"cell_ess_min": 100, "cell_single_donor_share_max": 0.1}
    assert not measures.enough([cell], limits)

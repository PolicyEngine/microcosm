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

from microcosm.build.transport import gate_bindings  # noqa: E402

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


LIMITS = {"cell_ess_min": 100, "cell_single_donor_share_max": 0.1}


def one_child_cells(
    homes: np.ndarray, wage: np.ndarray, weights: np.ndarray
) -> dict[str, dict]:
    """The cells of lone parents with one child. ``homes`` is each one's home."""

    count = len(homes)
    data = {
        "hh_source": np.arange(len(weights)),
        "u_hh": np.asarray(homes),
        "u_children": np.ones(count, dtype=int),
        "u_couple": np.zeros(count, dtype=bool),
        "p_unit": np.arange(count),
        "p_child": np.zeros(count, dtype=bool),
    }
    cells = measures.family_cells(data, np.asarray(wage, float), weights, 10_000)
    return {cell["cell"]: cell for cell in cells if cell["children"] == "1"}


def test_a_household_with_two_families_counts_once() -> None:
    """A review's example: 99 households of weight 1 and one of weight 0.5.

    The last one holds two families. Counted by families, the cell looks like
    100 equal households. New Zealand counts households: 99.75.
    """

    homes = np.append(np.arange(100), 99)
    weights = np.append(np.ones(99), 0.5)
    cell = one_child_cells(homes, np.full(101, 1000.0), weights)["all"]
    assert cell["source_household_ess"] == pytest.approx(99.5**2 / 99.25)
    assert cell["positive_contributors"] == 100
    assert cell["contribution_cv"] == pytest.approx(0)
    assert cell["largest_source_share"] == pytest.approx(0.01)
    assert measures.verdict([cell], LIMITS) == measures.MISSES


def test_copies_of_a_source_household_count_once() -> None:
    """Sixty source households, each in the file twice."""

    count = 120
    data = {
        "hh_source": np.arange(count) // 2,
        "u_hh": np.arange(count),
        "u_children": np.ones(count, dtype=int),
        "u_couple": np.zeros(count, dtype=bool),
        "p_unit": np.arange(count),
        "p_child": np.zeros(count, dtype=bool),
    }
    cell = measures.family_cells(data, np.full(count, 1000.0), np.ones(count), 10_000)[
        0
    ]
    assert cell["source_household_ess"] == pytest.approx(60)
    assert cell["positive_contributors"] == 60
    assert cell["maximum_single_donor_dollar_share"] == pytest.approx(1 / 60)
    assert cell["largest_source_share"] == pytest.approx(1 / 60)
    assert measures.verdict([cell], LIMITS) == measures.MISSES


def test_a_cell_leaves_out_the_wages_of_other_families_at_home() -> None:
    """Each home has one family with wages and one without."""

    homes = np.repeat(np.arange(150), 2)
    cells = one_child_cells(homes, np.tile([1000.0, 0.0], 150), np.ones(150))
    none = cells["no_parent_with_wages"]
    assert none["source_household_ess"] == pytest.approx(150)
    assert none["structural_zero"]
    assert measures.verdict([none], LIMITS) == measures.NO_WAGES


def test_a_childs_wages_are_not_a_parents() -> None:
    """One parent and one child, both with wages."""

    data = {
        "u_hh": np.array([0]),
        "p_unit": np.array([0, 0]),
        "p_child": np.array([False, True]),
    }
    money = measures.family_wages(data, np.array([12_000.0, 6_000.0]))
    assert money["wage"].tolist() == [12_000]
    assert money["earners"].tolist() == [1]


@pytest.mark.parametrize(
    ("over_average", "group"),
    [
        (1.0, "parents_wages_up_to_average_wage"),
        (1.01, "parents_wages_1_to_2_average_wages"),
        (2.0, "parents_wages_1_to_2_average_wages"),
        (2.01, "parents_wages_above_2_average_wages"),
    ],
)
def test_the_wage_groups_split_at_one_and_two_average_wages(
    over_average: float, group: str
) -> None:
    data = {
        "u_hh": np.array([0]),
        "u_children": np.array([1]),
        "u_couple": np.array([False]),
        "p_unit": np.array([0]),
        "p_child": np.array([False]),
    }
    wage = np.array([12 * 10_000 * over_average])
    masks = measures.cell_masks(data, wage, 10_000)
    names = {name for (label, name), mask in masks.items() if label == "1" and mask[0]}
    assert {name for name in names if name.startswith("parents_wages")} == {group}


def test_a_cell_with_no_wages_is_suppressed_under_its_own_label() -> None:
    wage = np.append(np.zeros(200), np.full(200, 1000.0))
    cells = one_child_cells(np.arange(400), wage, np.ones(400))
    none = cells["no_parent_with_wages"]
    assert none["source_household_ess"] == pytest.approx(200)
    assert none["structural_zero"] and none["positive_contributors"] == 0
    assert measures.suppressed(none)
    assert measures.verdict([none, none], LIMITS) == measures.NO_WAGES
    # Wages in one version only: the cell misses, and the label doesn't hide it.
    assert (
        measures.verdict([none, cells["one_parent_with_wages"]], LIMITS)
        == measures.MISSES
    )
    # An empty cell has no wages either.
    empty = cells["two_parents_with_wages"]
    assert empty["source_households"] == 0
    assert measures.verdict([empty], LIMITS) == measures.NO_WAGES


def test_wages_on_no_weight_are_suppressed_too() -> None:
    """New Zealand calls this unsupported, not a structural zero."""

    wage = np.append(np.zeros(150), 1000.0)
    weights = np.append(np.ones(150), 0.0)
    cell = one_child_cells(np.arange(151), wage, weights)["all"]
    assert cell["positive_contributors"] == 0 and not cell["structural_zero"]
    assert measures.verdict([cell], LIMITS) == measures.NO_WAGES


def test_a_well_supported_cell_meets_every_limit() -> None:
    cell = one_child_cells(np.arange(150), np.full(150, 1000.0), np.ones(150))["all"]
    assert cell["source_household_ess"] == pytest.approx(150)
    assert cell["positive_contributors"] == 150
    assert not measures.suppressed(cell)
    assert measures.verdict([cell, cell], LIMITS) == measures.MEETS


def test_each_limit_binds_at_its_own_value() -> None:
    good = {
        "source_household_ess": 100.0,
        "positive_contributors": 100,
        "contribution_cv": 2.0,
        "maximum_single_donor_dollar_share": 0.1,
        "structural_zero": False,
        "largest_source_share": 0.1,
    }
    assert measures.verdict([good], LIMITS) == measures.MEETS
    for name, value in (
        ("source_household_ess", 99.96),
        ("contribution_cv", 2.01),
        ("maximum_single_donor_dollar_share", 0.11),
        ("largest_source_share", 0.11),
    ):
        bad = {**good, name: value}
        assert measures.verdict([good, bad], LIMITS) == measures.MISSES
        # The families' share is our own limit. New Zealand has the others.
        assert measures.suppressed(bad) == (name != "largest_source_share")


def test_one_high_wage_donor_shows_in_the_cell() -> None:
    wage = np.full(200, 1000.0)
    wage[0] = 1_000_000.0
    cell = one_child_cells(np.arange(200), wage, np.ones(200))["all"]
    assert cell["source_household_ess"] == pytest.approx(200)
    assert cell["maximum_single_donor_dollar_share"] > 0.8
    assert measures.verdict([cell], LIMITS) == measures.MISSES


def test_the_plans_use_new_zealands_cell_limits() -> None:
    ours = measures.nz_cell_limits()
    for name in ("plan.json", "retest-plan.json"):
        limits = json.loads((donor.PLAN.parent / name).read_text())["thresholds"]
        assert limits["cell_ess_min"] == ours["minimum_cell_ess"]
        share = limits["cell_single_donor_share_max"]
        assert share == ours["maximum_single_donor_dollar_share"]


def test_new_zealands_release_gate_accepts_the_suppression_flags() -> None:
    """The gate accepts our flags, and refuses a failing cell that isn't suppressed.

    It doesn't object to a cell suppressed without need, so this is one direction.
    """

    rng = np.random.default_rng(11)
    limits = measures.nz_cell_limits()
    seen = set()
    for _ in range(60):
        count = int(rng.integers(20, 400))
        homes = np.sort(rng.integers(0, count, count))
        wage = rng.lognormal(8, rng.uniform(0, 2), count) * (rng.random(count) < 0.8)
        cells = one_child_cells(homes, wage, rng.lognormal(0, 0.7, count))
        for cell in cells.values():
            flag = measures.suppressed(cell)
            seen.add((flag, cell["structural_zero"]))
            share = cell["maximum_single_donor_dollar_share"]
            tracked = (
                not cell["structural_zero"]
                and cell["source_household_ess"] >= limits["target_minimum_cell_ess"]
                and share <= limits["target_maximum_single_donor_dollar_share"]
            )
            row = {**cell, "name": "cell", "period": 2024, "suppressed": flag}
            row["meets_tracked_target"] = bool(tracked)

            def gate(row: dict) -> bool:
                return gate_bindings._cell_support(
                    cell_diagnostics={
                        "schema_version": 1,
                        "kind": "transport_cell_support_diagnostics",
                        "source_household_column": "source_household_id",
                        "weight_entity": "household",
                        "weight_kind": "calibrated",
                        "scenarios": [{"scenario": "one", "cells": [row]}],
                    },
                    required_scenarios=["one"],
                    required_cells=["cell"],
                    aggregation_column="source_household_id",
                    required_weight_entity="household",
                    required_weight_kind="calibrated",
                    **limits,
                ).passed

            assert gate(row)
            if flag:
                assert not gate({**row, "suppressed": False})
    assert seen == {(True, True), (True, False), (False, False)}

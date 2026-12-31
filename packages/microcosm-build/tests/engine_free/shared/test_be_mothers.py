"""Belgian mothers' draws, on invented households and the two made-up feeds.

After the P20 result, published evidence changed the plan. P, P20 and R are aims.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest

from microcosm.build.transport.ordered_take_up import _cell_masks
from test_support.microcosm_build import be_self_employment_on as work
from test_support.microcosm_build.be_pay_off import packaged_without_steps
from test_support.microcosm_build.be_self_employment_facts import (
    MAIN_WORK_FACTORS,
    SPLIT_JOB_FACTORS,
    child_facts,
    self_facts,
)
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator
from tools import report_be_jobs as report


@pytest.fixture
def split(monkeypatch):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)


def _graph():
    return {
        "nodes": [
            *builder.jobs_nodes(True, "who"),
            *builder.self_nodes("who"),
        ]
    }


def test_the_old_draws_keep_their_bytes_without_the_new_facts(monkeypatch):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", False)
    assert generator.SPLIT_MOTHERS is False
    original = _graph()
    rows = work.generated_rows()
    assert len(rows) == 320
    # All eight nodes and the 306 rows that they read, including their descriptions and
    # order. The 14 income rows have their own tests and reach no draw.
    draws = [
        row
        for row in rows
        if row["metadata"].get("contract_target_id") != generator.SELF_INCOME_CONTRACT
    ]
    assert len(draws) == 306
    assert hashlib.sha256(json.dumps([original, draws]).encode()).hexdigest() == (
        "76d6b0f6aa132eef8bd14418dc7090986cd1edcebdb2283555d4ed6092809c89"
    )
    declarations = [
        builder.first_job_assignment(),
        builder.main_work_assignment(),
        builder.job_order_expression(),
    ]
    # The two declarations and the order before the split.
    digest = hashlib.sha256(json.dumps(declarations, sort_keys=True).encode())
    assert (
        digest.hexdigest()
        == "12ddf3b61164058aa443781a94a6f3c186f8f05fee5338de7da27ad0222e788e"
    )
    with monkeypatch.context() as patch:
        patch.setattr(generator, "SPLIT_MOTHERS", True)
        assert generator.self_employment_references(generator.Inventory([])) == (
            [],
            None,
        )
        assert builder.jobs_nodes(True) == original["nodes"][:2] + [
            builder.job_choice_node()
        ]
        changed = work.generated_rows()
        assert len(changed) == 545
        # Neither the 156 main-work rates nor the 14 income rows change.
        for old, new in zip(rows[-170:], changed[-170:], strict=True):
            assert old["name"] == new["name"]
            if work.is_work_row(old):
                old = deepcopy(old)
                old["notes"] = old["notes"].replace("306", "531")
                old["metadata"]["parking_reason"] = old["notes"]
            assert old == new
    assert json.dumps(_graph()) == json.dumps(original)
    assert json.dumps(work.generated_rows()) == json.dumps(rows)


def test_factors_and_exact_totals(split):
    counts = generator.women_group_counts()
    assert {name: row[0] for name, row in counts.items()} == {
        "lone_under_6": 53_300,
        "lone_6_plus": 99_500,
        "other_under_6_one_two": 367_500,
        "other_under_6_three_plus": 99_300,
        "other_6_plus": 540_400,
        "women_without_children": 741_500,
    }
    totals = tuple(map(sum, zip(*counts.values(), strict=True)))
    assert totals == (1_901_500, 1_485_600, 148_560)
    factors = generator.women_group_factors()
    assert {
        name: round(float(job), 6) for name, (job, _) in factors.items()
    } == SPLIT_JOB_FACTORS
    for group in generator.women_groups():
        job, main = factors[group.name]
        assert isinstance(job, Fraction) and isinstance(main, Fraction)
        assert round(float(main), 6) == MAIN_WORK_FACTORS[group.home]
    for index in (0, 1):
        assert (
            sum(row[0] * factors[name][index] for name, row in counts.items())
            == totals[0]
        )


@pytest.mark.parametrize("column", [0, 1, 2])
@pytest.mark.parametrize("move", [False, True])
def test_a_lost_fraction_stops_generation(split, monkeypatch, column, move):
    original = generator._mother_counts

    def lose_one(*args):
        parts = original(*args)
        for home, change in ((generator.LONE_HOME, -1), (generator.OTHER_MOTHERS, 1)):
            key = home, generator.YOUNG
            row = list(parts[key])
            row[column] += Fraction(change, 10**12)
            parts[key] = tuple(row)
            if not move:
                break
        return parts

    monkeypatch.setattr(generator, "_mother_counts", lose_one)
    with pytest.raises(ValueError, match="add up exactly"):
        generator.women_group_factors()


def test_both_child_tables_are_required_and_each_figure_is_checked(split):
    original = self_facts()
    more = child_facts()
    assert len(more) == 9
    read = generator.self_employment_facts
    with pytest.raises(ValueError, match="hhaceday"):
        read(generator.Inventory(original))
    lone = [fact for fact in more if fact["layout"]["record_set_id"] == CHILD_SETS[2]]
    assert len(lone) == 3
    with pytest.raises(ValueError, match="a part of the self-employment") as error:
        read(generator.Inventory(original + lone))
    assert str(error.value).endswith(
        "Missing, or not whole: ['eurostat-lfst-hhacwnc-children-2025']."
    )
    for item in more:
        rest = [fact for fact in more if fact is not item]
        with pytest.raises(ValueError, match="Expected one source cell"):
            read(generator.Inventory(original + rest))
        with pytest.raises(ValueError, match="Expected one source cell"):
            read(generator.Inventory([*original, *more, item]))
        changed = [*original, *rest, item | {"value": item["value"] + 1}]
        with pytest.raises(ValueError, match="Reviewed figure"):
            generator.check_self_figures(read(generator.Inventory(changed)))
    facts = read(generator.Inventory(original + more))
    for what in ("residents", "employed"):
        name = f"eurostat.lfst_hhacwnc.cy2025.female.{what}.by_age_of_youngest_child"
        assert len(facts[name]) == 5
        assert all(
            row["dimensions"]["n_child"] == "TOTAL" for row in facts[name].values()
        )
    for name in CHILD_SETS:
        assert set(facts[name]) == {1, 2, "GE3"}
        assert all(
            row["dimensions"]["agechild"] == "Y_LT6" for row in facts[name].values()
        )
    evidence = generator._self_evidence(facts)
    assert sum(evidence["packages"].values()) == 166
    assert evidence["packages"]["eurostat-lfst-hhacwnc-2025"] == 10
    assert evidence["packages"]["eurostat-lfst-hhacwnc-children-2025"] == 6
    assert evidence["packages"]["eurostat-lfst-hhaceday-2025"] == 3
    # The figure check must also catch a set dropped after reading the feed.
    incomplete = facts.copy()
    del incomplete[CHILD_SETS[0]]
    with pytest.raises(ValueError, match="cover exactly the cells"):
        generator.check_self_figures(incomplete)
    keys = {row["aggregate_fact_key"] for row in evidence["group_factors"]["facts"]}
    assert len(keys) == 18
    assert all(item["aggregate_fact_key"] in keys for item in more)


CHILD_SETS = (
    "eurostat.lfst_hhacwnc.cy2025.female.residents.by_number_of_children",
    "eurostat.lfst_hhacwnc.cy2025.female.employed.by_number_of_children",
    "eurostat.lfst_hhaceday.cy2025.female.residents.by_number_of_children",
)


@pytest.mark.parametrize("name", CHILD_SETS)
def test_one_child_as_text_is_refused(split, name):
    facts = self_facts(split=True)
    (one,) = (
        row
        for row in facts
        if row["layout"]["record_set_id"] == name and row["dimensions"]["n_child"] == 1
    )
    one["dimensions"]["n_child"] = "1"
    with pytest.raises(ValueError, match="Expected one source cell"):
        generator.self_employment_facts(generator.Inventory(facts))


@pytest.mark.parametrize("name", [*CHILD_SETS, "eurostat.lfst_hhaceday.another_set"])
def test_the_old_rule_refuses_even_one_new_record_set(monkeypatch, name):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", False)
    item = child_facts()[0]
    item["layout"]["record_set_id"] = name
    for facts in ([], self_facts()):
        with pytest.raises(ValueError, match="family size"):
            generator.self_employment_facts(generator.Inventory([*facts, item]))


@pytest.mark.parametrize("split_rule", [False, True])
def test_removing_the_work_rows_removes_their_description(monkeypatch, split_rule):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", split_rule)
    documents = packaged_without_steps()
    description = documents["precal_references"]["description"]
    documents["precal_references"]["description"] += generator.work_sentence()
    monkeypatch.setattr(builder, "read", documents.__getitem__)
    assert packaged_without_steps()["precal_references"]["description"] == description


def test_rules_cannot_mix(monkeypatch, tmp_path):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", False)
    old = _graph()
    before = work.work_rows()
    with pytest.raises(ValueError, match="family size"):
        generator.self_employment_facts(generator.Inventory(self_facts(split=True)))
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)
    served = work.turn_self_employment_on(monkeypatch, tmp_path, unemployment=False)
    graph = builder.documents()["transport_graph.json"]
    assert (
        builder.self_employment_state(
            served["precal_references"], served["reference_selection"]
        )
        == "who"
    )
    with pytest.raises(ValueError, match="531 main-work rows"):
        builder.main_work_rows(
            {"target_references": before}, served["reference_selection"]
        )
    rows = work.work_rows()
    for bad in (rows + before[:1], before[:1] + rows[1:], rows[:-1]):
        with pytest.raises(ValueError, match="exactly 531 rows"):
            generator.check_self_rows({"target_references": bad})
    old_nodes = {row["id"]: row for row in old["nodes"]}
    for name in (*work.FIRST_DRAW, "be.self.choose"):
        wrong = graph | {
            "nodes": [
                old_nodes[name] if row["id"] == name else row for row in graph["nodes"]
            ]
        }
        with pytest.raises(ValueError, match="must be exactly"):
            builder.check_jobs_nodes(wrong, True, {"programs": []}, "who")
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", False)
    with pytest.raises(ValueError, match="exactly 306 rows"):
        generator.check_self_rows({"target_references": rows})


@pytest.mark.parametrize("split_rule", [False, True])
def test_only_the_first_draw_and_job_order_read_the_first_group(
    monkeypatch, split_rule
):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", split_rule)
    nodes = _graph()["nodes"]
    written = {item["column"] for node in nodes for item in node["outputs"]}
    for column, readers in {
        "counts_under_six": set(),
        "household_under_six": set(),
        "first_job_group": {"be.jobs.choose_women", "be.jobs.order"},
    }.items():
        assert builder.SELF_READERS[column] == readers
        assert (column in written) == split_rule
        actual = {
            node["id"]
            for node in nodes
            if any(name == column for _, name in builder.cells_read(node))
        }
        assert actual == (readers if split_rule else set())


def test_cells_share_only_the_main_work_rows(split):
    first, main = builder.women_job_cells(), builder.main_work_cells()
    assert (len(first), len(builder.job_cells()), len(main)) == (36, 72, 93)
    expected = {
        "lone_under_6": ["25_49"],
        "lone_6_plus": ["25_49"],
        "other_under_6_one_two": ["25_29", "30_34", "35_39", "40_49"],
        "other_under_6_three_plus": ["25_34", "35_49"],
        "other_6_plus": ["25_34"],
        "women_without_children": ["35_39", "40_44", "45_49"],
    }
    assert [row["name"] for row in first] == [
        f"{region}__{group}__{band}"
        for region in ("be1", "be2", "be3")
        for group, bands in expected.items()
        for band in bands
    ]
    names = [
        Counter(
            name
            for cell in cells
            for side in ("numerator", "denominator")
            for name in cell[side]
        )
        for cells in (first, main)
    ]
    assert len(names[0]) == 375 and set(names[0].values()) == {1}
    assert len(names[1]) == 156
    assert Counter(names[1].values()) == {1: 120, 2: 6, 3: 30}
    assert Counter(row["name"] for row in work.work_rows()) == Counter(
        set(names[0]) | set(names[1])
    )
    for cell in main:
        region, group, ages = cell["name"].split("__")
        if group.startswith("other_"):
            lower, upper = map(int, ages.split("_"))
            bands = [f"{age}_{age + 4}" for age in range(lower, upper, 5)]
            assert cell["numerator"] == [
                generator.main_work_name(region, "other_mothers", band)
                for band in bands
            ]
            assert cell["denominator"] == [
                generator.main_work_residents_name(region, "other_mothers", band)
                for band in bands
            ]
            if "under_6" in group:
                assert ages in ("25_34", "35_49")
            else:
                assert len(bands) == 1


def test_each_woman_has_one_group_and_one_main_cell(split):
    # No partner or parent records. A second adult is enough.
    homes, expected = [], []
    for region, age in product(
        ("BE1", "BE2", "BE3"), (24, 25, 29, 30, 34, 35, 39, 40, 44, 45, 49, 50, 55, 65)
    ):
        for more, children, group in (
            ([], [0], 1),
            ([], [5], 1),
            ([], [5, 8, 17], 1),
            ([], [6], 2),
            ([], [11], 2),
            ([], [17], 2),
            ([18], [5], 3),
            ([60], [2], 3),
            ([60], [17, 5], 3),
            ([60], [17, 5, 6], 4),
            ([60], [5, 7, 9, 11], 4),
            ([60], [17, 0, 2, 6, 11], 4),
            ([60], [6, 6, 17], 5),
            ([60], [17], 5),
            ([], [], 6),
            ([18], [], 6),
        ):
            homes.append(
                [{"age": a, "region": region} for a in (age, *more, *children)]
            )
            code = group if 25 <= age <= 49 else 0
            remainder = (code == 6 and age < 35) or (code == 5 and age >= 35)
            expected.append((code, 0 if remainder else code))
    made = work.tables(homes)
    work.who_works(_graph(), made, stop="be.jobs.choose_women")
    person = made["person"]
    first = ~person["person_household_id"].duplicated()
    codes = person[["women_household_group", "first_job_group"]]
    assert list(codes[first].itertuples(index=False, name=None)) == expected
    assert not codes[~first].to_numpy().any()
    # The preflight has neither group column. Its own ages must give the same draws.
    people = SimpleNamespace(
        age=person["age"].to_numpy(),
        sex=np.full(len(person), list(generator.JOB_SEXES).index("female")),
    )
    report._draw_inputs(
        people,
        person.drop(columns=codes.columns),
        made["household"],
        report._homes(person, made["household"]),
        "main",
        before_build=True,
    )
    np.testing.assert_array_equal(people.group, codes["women_household_group"])
    names = {group.code: group.name for group in generator.women_groups()}
    for assignment, eligible, places in (
        (
            builder.first_job_assignment(),
            codes["first_job_group"] != 0,
            people.first_cell,
        ),
        (builder.main_work_assignment(), person["age"] >= 15, people.main_cell),
    ):
        _, masks = _cell_masks(person, assignment)
        np.testing.assert_array_equal(np.sum(masks, axis=0), eligible.astype(int))
        np.testing.assert_array_equal(places >= 0, eligible)
        for place, (cell, mask) in enumerate(
            zip(assignment["cells"], masks, strict=True)
        ):
            np.testing.assert_array_equal(places == place, mask)
            region, group, band = cell["name"].split("__")
            lower, upper = band.split("_")
            members = person.loc[mask]
            if group == "men":
                assert members.empty
                continue
            assert not members.empty
            assert (members["region_nuts1"] == region.upper()).all()
            assert (members["age"] >= int(lower)).all()
            if upper != "plus":
                assert (members["age"] <= int(upper)).all()
            assert (
                members["women_household_group"].map(names).fillna("women") == group
            ).all()


def test_only_the_remainder_gets_more_jobs_and_others_keep_their_draws(monkeypatch):
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", False)
    before, after = work.family_country(), work.family_country()
    old = work.who_works(_graph(), before)
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)
    graph = _graph()
    new = work.who_works(graph, after)
    assert {key: row["stream"] for key, row in new.items()} == {
        key: row["stream"] for key, row in old.items()
    }
    previous, person = before["person"], after["person"]
    first, job = person["wins_first_job_draw"], person["has_belgian_job"]
    code, age = person["women_household_group"], person["age"]
    loser = (person["first_job_group"] > 0) & ~first
    assert first.any() and job[first].all()
    assert loser.any() and not job[loser].any()
    assert (person.loc[loser, "second_job_draw_class"] == 10).all()
    remainder = (code == 6) & (age < 35) | (code == 5) & (age >= 35)
    assert (job & ~first & (code > 0)).equals(job & remainder)
    assert set(code[job & remainder]) == {5, 6}
    assert (previous["has_belgian_job"] != job).any()
    steady = (
        (person["sex"] == "male") | ~age.between(25, 49) | ((code == 6) & (age >= 35))
    )
    for column in ("wins_first_job_draw", "has_belgian_job", "self_employed_main_work"):
        np.testing.assert_array_equal(
            person.loc[steady, column], previous.loc[steady, column]
        )
    np.testing.assert_array_equal(
        previous["belgian_job_draw"], person["belgian_job_draw"]
    )
    assert not (job & person["self_employed_main_work"]).any()
    broken = person.copy()
    broken.loc[first.idxmax(), "has_belgian_job"] = False
    with pytest.raises(ValueError, match="won the first job draw.*fault"):
        builder.check_first_draw_jobs(broken, new["be.jobs.choose"])


def test_lost_winners_name_their_job_cells_and_the_reason(split):
    made = work.tables(
        [
            [
                {"age": 37, "region": region},
                {"age": 35, "sex": "male", "region": region},
                {"age": 3, "region": region},
            ]
            for region in ("BE1", "BE2", "BE3")
            for _ in range(10)
        ]
    )
    rates = {
        "be.jobs.choose_women": 0.8,
        "be1__female__35_39": 0.76,
        "be2__female__35_39": 0.75,
        "be3__female__35_39": 0.5,
    }
    receipts = work.who_works(_graph(), made, rates, stop="be.self.pool")
    person = made["person"]
    receipt = receipts["be.jobs.choose"]
    with pytest.raises(ValueError) as error:
        builder.check_first_draw_jobs(person, receipt)
    assert "be1" not in str(error.value)
    assert "be2__female__35_39: shortage" in str(error.value)
    assert "be3__female__35_39: shortage" in str(error.value)
    assert "fault" not in str(error.value)
    # The receipt confirms all eight winners in BE1 kept their jobs.
    winner = (person["region_nuts1"] == "BE1") & person["wins_first_job_draw"]
    person.loc[winner.idxmax(), "has_belgian_job"] = False
    with pytest.raises(ValueError, match="be1__female__35_39: fault"):
        builder.check_first_draw_jobs(person, receipt)
    person.loc[winner.idxmax(), "age"] = 14
    with pytest.raises(ValueError, match="outside the job cells: fault"):
        builder.check_first_draw_jobs(person, receipt)

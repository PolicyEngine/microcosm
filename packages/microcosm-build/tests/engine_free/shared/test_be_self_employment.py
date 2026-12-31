"""Belgium's draw of main self-employment: the switch, the two draws and the guard.

The step is off in the package. These tests switch it on in memory with
``be_self_employment_on``. Every household, answer and rate here is made up. The other
files hold what the step changes in theirs: the jobs, unemployment, closure, work income
and transport graph tests, and the one for all steps together. The rows themselves are
tested in ``test_be_self_employment_references.py``.
"""

from __future__ import annotations

import json
from collections import Counter
from copy import deepcopy

import numpy as np
import pytest

from test_support.microcosm_build.be_income_engines import run_node
from test_support.microcosm_build.be_jobs_on import turn_jobs_on
from test_support.microcosm_build.be_self_employment_on import (
    ANSWERS,
    FIRST_DRAW,
    JOB_NODES,
    SELF_NODES,
    add_rows,
    add_work_rows,
    country,
    income_rows,
    is_work_row,
    park,
    tables,
    turn_self_employment_on,
    who_works,
)
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

READ = builder.read
GROUP, WINNER = "women_household_group", "wins_first_job_draw"
JOB, MAIN = "has_belgian_job", "self_employed_main_work"
POOL = "main_work_class"


@pytest.fixture(scope="module", autouse=True)
def pooled_rule():
    """The rule for all mothers together. ``test_be_mothers.py`` tests the split."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(generator, "SPLIT_MOTHERS", False)
        yield


@pytest.fixture
def served(monkeypatch, tmp_path):
    """The served documents, with jobs and the draw on. Later changes count too."""
    return turn_self_employment_on(monkeypatch, tmp_path, unemployment=False)


@pytest.fixture(scope="module")
def graph(tmp_path_factory):
    """The graph with jobs and the draw on. No test here changes it."""
    with pytest.MonkeyPatch.context() as patch:
        turn_self_employment_on(
            patch, tmp_path_factory.mktemp("on"), unemployment=False
        )
        return builder.documents()["transport_graph.json"]


def _node(graph, name):
    (row,) = (row for row in graph["nodes"] if row["id"] == name)
    return row


# ---------------------------------------------------------------------------
# The cells and the switch
# ---------------------------------------------------------------------------


def test_the_two_draws_read_306_rows():
    first, second = builder.women_job_cells(), builder.main_work_cells()
    assert (len(first), len(builder.job_cells()), len(second)) == (18, 72, 78)
    names = [
        [name for cell in cells for name in (*cell["numerator"], *cell["denominator"])]
        for cells in (first, second)
    ]
    assert [len(found) for found in names] == [150, 156]
    assert len({*names[0], *names[1]}) == 306
    # Lone mothers are pooled: four quarters of each age over each age's residents.
    pooled = [cell for cell in first if "lone_mothers" in cell["name"]]
    assert [cell["name"] for cell in pooled] == [
        f"{region}__lone_mothers__25_49" for region in ("be1", "be2", "be3")
    ]
    sizes = {(len(cell["numerator"]), len(cell["denominator"])) for cell in pooled}
    assert sizes == {(20, 5)}
    kinds = Counter(cell["name"].split("__")[1] for cell in second)
    assert kinds == {
        "men": 30,
        "women": 15,
        "women_without_children": 15,
        "other_mothers": 15,
        "lone_mothers": 3,
    }


def test_the_names_of_the_rows():
    """The generator of the reference rows must write exactly these."""
    first, second = builder.women_job_cells(), builder.main_work_cells()
    assert first[1]["numerator"][0] == (
        "rsz_employees_by_residence_region_women_group_age"
        "__be1__women_without_children__25_29__2025q1"
    )
    assert first[0]["denominator"][-1] == (
        "statbel_residents_by_region_women_group_age__be1__lone_mothers__45_49"
    )
    assert second[0]["numerator"] == [
        "eurostat_self_employed_main_work_by_region_group_age__be1__men__15_24"
    ]
    assert second[-1]["denominator"] == [
        "eurostat_residents_by_region_group_age__be3__lone_mothers__25_49"
    ]
    women = [cell["name"] for cell in second if cell["name"].startswith("be2__women__")]
    ages = ("15_24", "50_54", "55_59", "60_64", "65_plus")
    assert women == [f"be2__women__{age}" for age in ages]


def test_the_packaged_step_is_off(monkeypatch):
    # The package's rows follow the rule that splits mothers.
    monkeypatch.setattr(generator, "SPLIT_MOTHERS", True)
    precal, selection = READ("precal_references"), READ("reference_selection")
    # The package holds every row of the step, parked. So the closure is returned too.
    assert builder.main_work_rows(precal, selection) is False
    # Rows without their labels are still the step's rows, by their names.
    bare = deepcopy(precal)
    for row in bare["target_references"]:
        if row["metadata"].get("contract_target_id") in generator.SELF_LABELS:
            row["metadata"] |= {"contract_target_id": "x", "precal_use": "x"}
    assert builder.main_work_rows(bare, selection) is False
    assert builder.self_employment_state(bare, selection) == "off"
    assert builder.self_employment_state(precal, selection) == "off"
    made = builder.documents()
    assert set(made) == {
        "transport_graph.json",
        "concept_mapping.json",
        "axiom_input_closure.json",
    }
    for name, document in made.items():
        packaged = (builder.BE / name).read_text()
        assert json.dumps(document, indent=2, ensure_ascii=False) + "\n" == packaged
    assert builder.self_nodes("off") == []
    assert "be.self." not in json.dumps(made["transport_graph.json"])


def _state(documents):
    return builder.self_employment_state(
        documents["precal_references"], documents["reference_selection"]
    )


def _work(documents):
    rows = documents["precal_references"]["target_references"]
    return [row for row in rows if is_work_row(row)]


def _drop(documents, chosen):
    names = {row["name"] for row in chosen}
    references = documents["precal_references"]
    references["target_references"] = [
        row for row in references["target_references"] if row["name"] not in names
    ]


def _main_work(documents):
    return [row for row in _work(documents) if row["name"].startswith("eurostat_")]


@pytest.mark.parametrize(
    "change",
    [
        lambda d: _drop(d, _work(d)[:1]),
        lambda d: _drop(d, _work(d)[-1:]),
        lambda d: _drop(d, _main_work(d)),
        lambda d: _drop(d, [r for r in _work(d) if r not in _main_work(d)]),
        lambda d: park(d, _work(d)[:1]),
        lambda d: park(d, _work(d)[1:]),
        lambda d: park(d, _main_work(d)),
        lambda d: d["precal_references"]["target_references"].append(
            deepcopy(_work(d)[0])
        ),
        lambda d: _work(d)[7].update(name="another"),
    ],
    ids=[
        "305 of 306, a first job row short",
        "305 of 306, a main work row short",
        "only the first job draw",
        "only main work",
        "one parked",
        "one active",
        "main work parked",
        "one twice",
        "one renamed",
    ],
)
def test_a_part_of_the_rows_is_refused(served, change):
    assert len(_work(served)) == 306 and _state(served) == "who"
    change(served)
    with pytest.raises(ValueError, match="306 main-work rows switch together"):
        _state(served)
    with pytest.raises(ValueError, match="306 main-work rows switch together"):
        builder.documents()


def test_every_row_states_its_status(served):
    row = _work(served)[3]
    del row["metadata"]["activation_status"]
    with pytest.raises(ValueError, match="must state activation_status") as error:
        _state(served)
    assert row["name"] in str(error.value)


def test_the_income_state_is_refused(served):
    rows = income_rows()
    assert len(rows) == 14
    add_rows(served, rows)
    with pytest.raises(ValueError, match="the state 'income' isn't built"):
        builder.documents()
    # Without the draw of who is self-employed, too.
    work = _work(served)
    _drop(served, work)
    with pytest.raises(ValueError, match="the state 'income' isn't built"):
        _state(served)
    served["precal_references"]["target_references"] += work
    park(served, rows)
    assert _state(served) == "who"
    _drop(served, rows[:1])
    with pytest.raises(ValueError, match="14 self-employment income rows switch"):
        _state(served)


def test_the_draw_needs_the_job_step(monkeypatch, tmp_path):
    documents = add_work_rows(turn_jobs_on(monkeypatch, tmp_path))
    contracts = (builder.JOB_CONTRACT, builder.JOB_RESIDENTS_CONTRACT)
    rows = documents["precal_references"]["target_references"]
    jobs = [r for r in rows if r["metadata"]["contract_target_id"] in contracts]
    assert len(jobs) == 360
    _drop(documents, jobs)
    with pytest.raises(ValueError, match="self-employment step needs the job step"):
        builder.documents()


def test_the_draws_hold_five_more_nodes_before_calibration(graph):
    ids = [row["id"] for row in graph["nodes"]]
    start = ids.index("be.central") + 1
    assert ids[start : start + 9] == [*JOB_NODES, *SELF_NODES, "be.targets.prepare"]
    before = builder.calibration_ancestors(graph)
    assert before.issuperset([*JOB_NODES, *SELF_NODES])
    streams = {
        row["id"]: json.loads(row["params"]["assignment"])["stream"]
        for row in graph["nodes"]
        if row["kernel"] == "takeup.assign_ordered@1"
    }
    assert streams == {
        "be.jobs.choose_women": "be:jobs:women:v0",
        "be.jobs.choose": "be:jobs:v0",
        "be.self.choose": "be:self:v0",
    }
    assert graph["pending_outputs"][-1] == builder.MAIN_WORK_PENDING


# ---------------------------------------------------------------------------
# Who is in which group and class
# ---------------------------------------------------------------------------


def _woman(age=30, **said):
    return {"age": age, **said}


CHILD, YOUNG_ADULT = {"age": 5}, {"age": 18}
#: A household, and the group of its first person.
HOMES = [
    ([_woman(), CHILD], 1),
    ([_woman(), {"age": 17}], 1),
    ([_woman(25), CHILD], 1),
    ([_woman(49), CHILD, CHILD], 1),
    ([_woman()], 2),
    # Someone of 18 is an adult, so no child lives here.
    ([_woman(), YOUNG_ADULT], 2),
    ([_woman(), {"age": 30, "sex": "male"}], 2),
    ([_woman(), {"age": 30, "sex": "male"}, CHILD], 3),
    ([_woman(), CHILD, YOUNG_ADULT], 3),
    # Her own mother, or another woman: any second adult counts.
    ([_woman(), {"age": 70}, CHILD], 3),
    ([_woman(24), CHILD], 0),
    ([_woman(50), CHILD], 0),
    ([{"age": 30, "sex": "male"}, CHILD], 0),
    ([{"age": 30, "sex": "male"}], 0),
]


def test_each_woman_of_25_to_49_has_one_group(graph):
    made = tables([people for people, _ in HOMES])
    run_node(_node(graph, "be.jobs.family"), made, {})
    person, household = made["person"], made["household"]
    first = person.drop_duplicates("person_household_id")
    assert first[GROUP].tolist() == [group for _, group in HOMES]
    # A child or a grandmother is in no group.
    others = person.drop(first.index)
    assert (others[GROUP] == 0).all()
    sizes = [
        (
            sum(one["age"] >= 18 for one in people),
            sum(one["age"] < 18 for one in people),
        )
        for people, _ in HOMES
    ]
    found = household[["household_adults", "household_children"]].to_numpy().tolist()
    assert found == [list(size) for size in sizes]


#: Age, what someone said, whether they have a job, and their class for main work.
CLASSES = [
    (40, {"nonfarm": 500}, False, 1),
    (40, {"farm": 1}, False, 1),
    # One farm euro above zero decides, whatever the business lost.
    (40, {"farm": 1, "nonfarm": -5_000}, False, 1),
    (40, {"farm": -5_000, "nonfarm": 1}, False, 1),
    (40, {"nonfarm": 500, "pay": 20_000}, False, 1),
    (70, {"nonfarm": 500}, False, 1),
    (40, {"nonfarm": 500, "status": "retired", "hours": 0}, False, 1),
    (40, {"pay": 20_000}, False, 2),
    (40, {"pay": 20_000, "nonfarm": -500}, False, 2),
    (40, {"pay": 20_000, "status": "unemployed"}, False, 3),
    (40, {"pay": 20_000, "student": True}, False, 3),
    # A loss alone isn't work. These people's other answers decide.
    (40, {"nonfarm": -5_000, "hours": 20}, False, 4),
    (40, {"nonfarm": -5_000, "hours": 0, "status": "retired"}, False, 5),
    (40, {"farm": -1, "hours": 0, "status": "disabled"}, False, 5),
    (40, {"hours": 0}, False, 4),
    (40, {"hours": 25}, False, 4),
    (40, {"hours": 0, "status": "unemployed"}, False, 4),
    (40, {"hours": 0, "status": "other_inactive"}, False, 4),
    (40, {"hours": 0, "status": "retired"}, False, 5),
    (20, {"student": True}, False, 5),
    (70, {"hours": 20}, False, 5),
    # Only adults, and nobody with a Belgian job.
    (17, {"nonfarm": 500}, False, 5),
    (18, {"nonfarm": 500}, False, 1),
    (17, {"pay": 20_000}, False, 5),
    (18, {"pay": 20_000}, False, 2),
    (17, {"hours": 25}, False, 5),
    (18, {"hours": 25}, False, 4),
    (40, {"nonfarm": 500}, True, 5),
    (40, {"pay": 20_000}, True, 5),
]


def _pooled(graph, jobs, winners=None):
    """The people of the class table after be.self.pool, with these jobs."""
    made = tables([[{"age": age, **said}] for age, said, _, _ in CLASSES])
    who_works(graph, made, stop="be.jobs.family")
    winners = np.zeros(len(jobs), bool) if winners is None else winners
    made["person"] = made["person"].assign(**{JOB: jobs, WINNER: winners})
    run_node(_node(graph, "be.self.pool"), made, {})
    return made["person"]


def test_the_class_of_each_person(graph):
    jobs = np.array([job for _, _, job, _ in CLASSES])
    person = _pooled(graph, jobs)
    assert person[POOL].tolist() == [code for *_, code in CLASSES]
    assert set(person[POOL]) == {1, 2, 3, 4, 5}


@pytest.mark.filterwarnings("ignore:overflow encountered")
def test_a_winner_without_a_job_stops_the_build(graph):
    jobs = np.array([job for _, _, job, _ in CLASSES])
    winners = np.zeros(len(jobs), bool)
    winners[jobs] = True
    _pooled(graph, jobs, winners)
    winners[0] = True
    with pytest.raises(ValueError, match=f"non-finite person.{POOL}"):
        _pooled(graph, jobs, winners)


# ---------------------------------------------------------------------------
# The draws, on made-up households
# ---------------------------------------------------------------------------

AGES = {"15_24": (15, 24), "65_plus": (65, 120)}


def _members(person, name):
    """The people of one cell of the draw of main work, from its name alone."""
    region, group, age = name.split("__")
    first, last = AGES.get(age) or map(int, age.split("_"))
    sex = "male" if group == "men" else "female"
    chosen = (
        (person["region_nuts1"] == region.upper())
        & (person["sex"] == sex)
        & person["age"].between(first, last)
    )
    codes = {"lone_mothers": 1, "women_without_children": 2, "other_mothers": 3}
    return chosen & (person[GROUP] == codes[group]) if group in codes else chosen


@pytest.fixture(scope="module")
def drawn(graph):
    made = country()
    return made, who_works(graph, made)


def test_each_main_work_cell_gets_its_number(drawn):
    made, receipts = drawn
    person = made["person"]
    cells = receipts["be.self.choose"]["cells"]
    assert len(cells) == 78
    for cell in cells:
        members = _members(person, cell["cell"])
        # The cell holds everybody of its ages, barred or not.
        assert cell["people"] == members.sum()
        chosen = (person[MAIN] & members).sum()
        assert abs(chosen - 0.1 * members.sum()) <= 0.5
    assert person[MAIN].sum() == sum(cell["got"] for cell in cells) > 0


def test_nobody_has_both_kinds_of_work_and_no_child_is_chosen(drawn):
    person = drawn[0]["person"]
    assert not (person[JOB] & person[MAIN]).any()
    young = person["age"] == 17
    assert young.sum() == 120 and person.loc[young, JOB].any()
    assert not person.loc[person["age"] < 18, MAIN].any()
    assert person.loc[person["age"] == 18, MAIN].any()


def test_the_draw_fills_a_cell_in_the_order_of_its_classes(graph):
    made = country()
    who_works(graph, made, {"be.self.choose": 0.25})
    person = made["person"]
    used = set()
    for cell in builder.main_work_cells():
        members = person[_members(person, cell["name"])]
        codes, chosen = members[POOL], members[MAIN]
        last = codes[chosen].max()
        assert last < 5 and chosen[codes < last].all()
        used.add(last)
    assert len(used) > 1


def test_the_order_of_the_rows_changes_nothing(graph, drawn):
    made = country()
    rng = np.random.default_rng(4)
    for entity, table in made.items():
        order = rng.permutation(len(table))
        made[entity] = table.iloc[order].reset_index(drop=True)
    who_works(graph, made)
    columns = [GROUP, WINNER, JOB, POOL, MAIN]
    one, two = (
        found["person"].set_index("person_id").sort_index()[columns]
        for found in (drawn[0], made)
    )
    assert one.equals(two)


def test_doubling_every_us_dollar_changes_nobody(graph, drawn):
    made = country()
    amounts = [
        "employment_income",
        "nonfarm_self_employment_income",
        "farm_self_employment_income",
    ]
    made["person"][amounts] *= 2
    who_works(graph, made)
    for column in (WINNER, JOB, POOL, MAIN):
        assert (made["person"][column] == drawn[0]["person"][column]).all()


def test_a_cell_without_enough_people_stops_the_draw(graph):
    with pytest.raises(ValueError, match="runs out of people"):
        who_works(graph, country(), {"be2__men__50_54": 0.9})


def test_the_answers_of_the_country_reach_every_class(drawn):
    """So the tests above say something about each class."""
    assert len(ANSWERS) == 10
    assert set(drawn[0]["person"][POOL]) == {1, 2, 3, 4, 5}


# ---------------------------------------------------------------------------
# The check on a finished table
# ---------------------------------------------------------------------------


def test_the_check_finds_a_winner_without_a_job(drawn):
    person = drawn[0]["person"].copy()
    builder.check_first_draw_jobs(person)
    winner = person.index[person[WINNER].to_numpy()][0]
    person.loc[winner, JOB] = False
    with pytest.raises(ValueError, match="won the first job draw and has no Belgian"):
        builder.check_first_draw_jobs(person)
    with pytest.raises(ValueError, match="doesn't hold .'wins_first_job_draw'"):
        builder.check_first_draw_jobs(person.drop(columns=WINNER))
    with pytest.raises(ValueError, match="must be true or false"):
        builder.check_first_draw_jobs(person.assign(**{JOB: 1}))


def test_the_first_draw_adds_three_nodes_and_changes_one(graph, monkeypatch, tmp_path):
    turn_jobs_on(monkeypatch, tmp_path)
    before = {
        row["id"]: row for row in builder.documents()["transport_graph.json"]["nodes"]
    }
    after = {row["id"]: row for row in graph["nodes"]}
    assert [name for name in after if name not in before] == [
        *FIRST_DRAW,
        *SELF_NODES,
        "be.work.no_self_employment",
    ]
    assert {name for name in before if before[name] != after[name]} == {
        "be.jobs.choose",
        "be.work.flags",
        "be.encode.work",
    }

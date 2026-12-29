"""Belgium's job, pension and unemployment steps, all switched on.

The package keeps all three off. These tests switch them on in memory, on the facts that
``be_jobs_on``, ``be_pensions_on`` and ``be_unemployment_on`` make up. Every person and
weight here is made up too. Belgium doesn't pay a state pension and unemployment benefit
to one person, so the pension step must come first and bar its people from the pool.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.ledger_targets import compile_ledger_target_references
from microcosm.build.reference_profiles import reference_document_sha256
from microcosm.build.transport.compose import _support_roster
from microcosm.build.transport.target_kernels import (
    TARGET_SURFACE_TYPE,
    encode_target_surface,
    parse_reference_document,
)
from microcosm.frame.transport import derive_transport_seed
from microcosm.graph import compile_graph
from microcosm.graph.kernel import ArtifactValue, NumericScope
from test_support.microcosm_build import be_pensions_on as on
from test_support.microcosm_build.be_unemployment_on import (
    turn_unemployment_on,
    unemployment_facts,
)
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator
from tools import report_be_unemployment as report

JOBS = ["be.jobs.flags", "be.jobs.pool", "be.jobs.choose"]
PENSIONS = [
    "be.pensions.pool",
    "be.pensions.choose",
    "be.pensions.draw",
    "be.pensions.order",
    "be.pensions.receipt",
]
UNEMPLOYMENT = [
    "be.unemployment.pool",
    "be.unemployment.jobseekers",
    "be.unemployment.rest",
    "be.unemployment.others",
    "be.unemployment.receives",
]
STEPS = [*JOBS, *PENSIONS, *UNEMPLOYMENT]
POOL = UNEMPLOYMENT[0]
PENSION = "receives_legal_pension"
FLAG = "receives_unemployment_benefit"
WEIGHT = 7.0


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """All steps on, without and with pension amounts: documents read, and made."""
    result = {}
    for amounts in (False, True):
        with pytest.MonkeyPatch.context() as patch:
            path = tmp_path_factory.mktemp("on")
            changed = on.turn_pensions_on(patch, path, amounts, unemployment=True)
            result[amounts] = deepcopy(changed), builder.documents()
    return result


@pytest.fixture(scope="module")
def composed(made):
    return {amounts: on.compose(*made[amounts]) for amounts in made}


@pytest.fixture(scope="module")
def without_pensions(tmp_path_factory):
    """The graph of jobs and unemployment, whose pool knows no pension."""
    with pytest.MonkeyPatch.context() as patch:
        turn_unemployment_on(patch, tmp_path_factory.mktemp("two"))
        return builder.documents()["transport_graph.json"]


def _node(graph, name):
    (row,) = (row for row in graph["nodes"] if row["id"] == name)
    return row


def _reads(graph, name):
    return {column for _, column in builder.cells_read(_node(graph, name))}


@pytest.mark.parametrize("amounts", [False, True])
def test_jobs_then_pensions_then_unemployment_then_the_fit(made, composed, amounts):
    graph = made[amounts][1]["transport_graph.json"]
    ids = [row["id"] for row in graph["nodes"]]
    start = ids.index(JOBS[0])
    assert ids[start : start + 14] == [*STEPS, "be.targets.prepare"]
    # The compiler makes its own order from what each node reads.
    order = list(compile_graph(composed[amounts]).order)
    places = [
        order.index(name)
        for name in (JOBS[-1], PENSIONS[0], PENSIONS[-1], *UNEMPLOYMENT, "be.calibrate")
    ]
    assert places == sorted(places)
    before = builder.calibration_ancestors(graph)
    assert before.issuperset(STEPS)
    assert not any(name.startswith("be.pension_tax.") for name in before)
    # Calibration fits the national row on the final flag.
    assert FLAG in _reads(graph, "be.targets.problem")
    pensions, unemployment = graph["pending_outputs"][-2:]
    assert pensions.startswith("Legal pensions are a stand-in")
    assert unemployment.startswith("Unemployment benefit is a true-or-false column")


def test_the_pool_reads_the_pension_only_with_that_step(made, without_pensions):
    assert PENSION not in _reads(without_pensions, POOL)
    for amounts in (False, True):
        graph = made[amounts][1]["transport_graph.json"]
        assert _reads(graph, POOL) == _reads(without_pensions, POOL) | {PENSION}
        # The other four nodes are the same with and without pensions.
        for name in UNEMPLOYMENT[1:]:
            assert _node(graph, name) == _node(without_pensions, name)


def _pension_last(graph):
    """The node that writes the pension, moved behind the pool."""
    rows = graph["nodes"]
    row = _node(graph, PENSIONS[-1])
    rows.remove(row)
    rows.insert(rows.index(_node(graph, POOL)) + 1, row)


def _unemployment_first(graph):
    """The whole unemployment step before the pension step."""
    moved = [_node(graph, name) for name in UNEMPLOYMENT]
    rows = [row for row in graph["nodes"] if row not in moved]
    place = [row["id"] for row in rows].index(PENSIONS[0])
    graph["nodes"][:] = [*rows[:place], *moved, *rows[place:]]


def _a_pool_without_pensions(graph):
    rows = graph["nodes"]
    plain, *_ = builder.unemployment_nodes(True, pensions=False)
    rows[rows.index(_node(graph, POOL))] = plain


def _a_pool_that_bars_no_pensioners(graph):
    params = _node(graph, POOL)["params"]
    pension = f'["column","{PENSION}"]'
    params["declaration"] = params["declaration"].replace(
        f'["eq",{pension},false]', f'["eq",{pension},{pension}]'
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_pension_last, r"pool must run after \['be.pensions.receipt'\]"),
        (_unemployment_first, r"pool must run after \['be.pensions.receipt'\]"),
        (_a_pool_without_pensions, r"pool must .* differs in \['receives_legal_"),
        (_a_pool_that_bars_no_pensioners, "unemployment nodes must match"),
    ],
)
def test_a_pool_that_misses_the_pension_is_refused(
    monkeypatch, tmp_path, change, message
):
    on.turn_pensions_on(monkeypatch, tmp_path, unemployment=True)
    evidence = builder.evidence_nodes

    def faulty(graph, *args):
        nodes = evidence(graph, *args)
        change(graph)
        return nodes

    monkeypatch.setattr(builder, "evidence_nodes", faulty)
    with pytest.raises(ValueError, match=message):
        builder.documents()


@pytest.fixture(scope="module")
def surface(made):
    """The rows that the two steps read, compiled from both sets of made-up facts."""
    document = made[False][0]["precal_references"]
    uses = (generator.PENSION_RATE_USE, generator.UNEMPLOYMENT_USE)
    rows = [
        row
        for row in document["target_references"]
        if row["metadata"].get("precal_use") in uses
    ]
    assert len(rows) == 72 + 21
    document = {
        "country": "be",
        "schema_version": 2,
        "target_references": rows,
        "hierarchy": generator._hierarchy(rows, document["hierarchy"]["target_labels"]),
    }
    facts = [*on.pension_facts(), *unemployment_facts()]
    parsed = parse_reference_document(document, country="be")
    payload = encode_target_surface(
        compile_ledger_target_references(facts, parsed, country="be"),
        parsed,
        references_sha256=reference_document_sha256(document),
        facts={
            "facts_sha256": "0" * 64,
            "manifest_sha256": "1" * 64,
            "n_facts": len(facts),
        },
    )
    return ArtifactValue(
        payload, TARGET_SURFACE_TYPE, "0" * 64, "1" * 64, NumericScope()
    )


@pytest.fixture(scope="module")
def crowd():
    """In each region and sex: children, 300 of 18 to 59, and 200 in each older band."""
    rng = np.random.default_rng(5)
    bands = [(10, 11, 5), (18, 60, 300), (60, 65, 200)]
    bands += [(first, first + 5, 200) for first in (65, 70, 75, 80, 85)]
    table = pd.DataFrame(
        [
            {
                "region_nuts1": region,
                "sex": sex,
                "age": int(rng.integers(first, last)),
            }
            for region in ("BE1", "BE2", "BE3")
            for sex in ("female", "male")
            for first, last, count in bands
            for _ in range(count)
        ]
    )
    size = len(table)
    ids = np.arange(1, size + 1, dtype="int64")
    text = pd.StringDtype("python")
    grown = (table["age"] >= 18).to_numpy()
    job = grown & (table["age"] < 70).to_numpy() & (rng.random(size) < 0.4)
    old = (table["age"] >= 60).to_numpy()
    record = np.where(old & (rng.random(size) < 0.5), "retirement", "none")
    return table.astype({"age": "int64", "region_nuts1": text, "sex": text}).assign(
        person_id=ids,
        person_household_id=ids,
        take_up_seed=derive_transport_seed(ids, "be:takeup:v0"),
        has_belgian_job=job,
        labour_force_status=pd.array(
            np.where(job, "employed", "other_inactive"), dtype=text
        ),
        usual_weekly_hours=np.where(job, 38.0, 0.0),
        weeks_looking_for_work=np.zeros(size, dtype="int64"),
        enrolled_full_time=False,
        us_pension_record=pd.array(record, dtype=text),
        us_pension_rank=np.where(record == "none", 0.0, rng.uniform(0.01, 0.99, size)),
        community_code=pd.array(["dutch"] * size, dtype=text),
    )


def _run(composed, surface, person, *, pool=None):
    """Who has a pension, then who is paid unemployment benefit, by the real kernels."""
    weights = np.full(len(person), WEIGHT)
    for name in [*PENSIONS, *UNEMPLOYMENT]:
        node = pool if pool is not None and name == POOL else composed.node(name)
        person, _ = on.run_node(node, person, weights, surface)
    return person


@pytest.fixture(scope="module")
def paid(composed, surface, crowd):
    return _run(composed[False], surface, crowd)


@pytest.fixture(scope="module")
def paid_twice(without_pensions, composed, surface, crowd):
    """The same people with the pool of a graph that has no pension step."""
    node = composed[False].node(POOL)
    params = {**node.params, **_node(without_pensions, POOL)["params"]}
    return _run(composed[False], surface, crowd, pool=replace(node, params=params))


def _marks(person):
    weights = np.full(len(person), WEIGHT)
    return report.unemployment_report(person, weights, weights, internal=True)["marks"]


def test_nobody_with_a_pension_gets_unemployment_benefit(paid, paid_twice):
    both = paid[PENSION] & paid[FLAG]
    assert not both.any()
    young = paid["age"] < 65
    assert (paid[PENSION] & young).any() and paid[FLAG].any()
    # Pensioners leave the pool, and nobody else does.
    pool, plain = (table["unemployment_pool_group"] for table in (paid, paid_twice))
    assert (pool[paid[PENSION]] == 4).all()
    assert (pool[~paid[PENSION]] == plain[~paid[PENSION]]).all()
    # The bar did it: some of these pensioners would be chosen without it.
    assert (paid_twice[PENSION] == paid[PENSION]).all()
    assert (paid_twice[PENSION] & paid_twice[FLAG]).any()
    # As many people are paid, because the number comes from ONEM's rate.
    assert paid_twice[FLAG].sum() == paid[FLAG].sum()


def test_the_report_measures_its_pension_mark(paid, paid_twice):
    mark = _marks(paid)["pension_and_flag"]
    assert (mark["model"], mark["passed"]) == (0, True)
    mark = _marks(paid_twice)["pension_and_flag"]
    assert mark["model"] > 0 and mark["passed"] is False
    assert mark["then"] == "Stop: a code fault."
    # Without the pension step the column isn't there, and the mark says so.
    mark = _marks(paid.drop(columns=PENSION))["pension_and_flag"]
    assert (mark["model"], mark["passed"]) == ("not measured", None)


def test_every_draw_has_its_own_stream(made):
    streams = [
        json.loads(row["params"]["assignment"])["stream"]
        if row["kernel"] == "takeup.assign_ordered@1"
        else row["params"]["stream"]
        for row in made[True][1]["transport_graph.json"]["nodes"]
        if row["kernel"] in ("takeup.assign_ordered@1", "takeup.draw@1")
    ]
    assert len(streams) == len(set(streams)) == 5


@pytest.mark.parametrize("run", ["q4_classes", "no_ageing", "pension_credits_off"])
def test_the_runs_keep_all_three_steps(monkeypatch, tmp_path, run):
    changed = on.turn_pensions_on(monkeypatch, tmp_path, True, unemployment=True)
    documents = {**builder.documents(), **builder.run_documents(run)}
    graph = documents["transport_graph.json"]
    assert [row["id"] for row in graph["nodes"] if row["id"] in STEPS] == STEPS
    on.compose(changed, documents)


def test_the_support_roster_goes_on_to_the_us_pension_record(made):
    """A gate to expect: the walk from the flag now reaches the US pension record.

    It doesn't reach the US rank, which orders amounts and not who has a pension.
    """
    roster = _support_roster(on.spec_with(*made[False]))["columns"]
    (row,) = (row for row in roster if row["column"] == FLAG)
    pending = {
        item["column"]
        for item in row["sources"]
        if item["class"] in ("pending", "uncovered")
    }
    assert pending == {
        "employment_income",
        "farm_self_employment_income",
        "nonfarm_self_employment_income",
        "us_pension_record",
    }

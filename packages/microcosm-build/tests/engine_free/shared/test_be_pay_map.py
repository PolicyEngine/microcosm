"""Belgium's pay map, run on synthetic people.

Max decided on 2026-12-23 that test builds may set pay from RSZ's classes (d4552),
so the package runs the pay nodes. These tests also turn the step off in memory, to
hold the refusals that apply then. The class counts come from Belgium's Chronicle
facts, copied byte for byte into a fixture.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.ledger_targets import compile_ledger_target_references
from microcosm.build.reference_profiles import reference_document_sha256
from microcosm.build.transport.compose import (
    TransportGraphConfig,
    compose_transport_graph,
    load_transport_spec,
)
from microcosm.build.transport.money_kernels import MONEY_MINOR_UNITS
from microcosm.build.transport.quantile_kernels import TRANSPORT_QUANTILE_MAP_V2
from microcosm.build.transport.target_kernels import (
    TARGET_SURFACE_TYPE,
    encode_target_surface,
    parse_reference_document,
)
from microcosm.frame.weights import WeightKind, Weights
from microcosm.graph import Node, Owned, Slice
from microcosm.graph.canonical import canonical_json
from microcosm.graph.kernel import ArtifactValue, KernelContext, NumericScope
from test_support.microcosm_build.be_pay_off import PARKED_PAY, turn_pay_off
from test_support.paths import paths_for
from tools import build_be_transport_graph as builder
from tools import generate_be_target_references as generator

_BUILD = paths_for("microcosm-build").package
_FIXTURE = _BUILD / "tests/fixtures/be_rsz_t17_daily_wage_2025q1_q4.jsonl.gz"
_SCENARIOS = generator.PAY_SCENARIOS
_SIX = [0, 10_000, 30_000, 50_000, 80_000, 200_000]
_TEN = [10_000 * i for i in range(1, 11)]
_CLASSES = {
    "main": [129_423, 1_283_577, 1_164_596, 1_013_336, 335_930],
    "q4_classes": [125_714, 1_296_046, 1_176_108, 998_876, 314_112],
    "unknown_low": [148_315.6, 1_470_948.4, 1_164_596, 1_013_336, 335_930],
    "uneven_work_time": [741_466.2, 1_216_016.8, 926_114.6, 783_520.4, 259_744.0],
    "residents_low": [125_826.2, 1_247_905.2, 1_164_596, 1_013_336, 335_930],
    "residents_high": [129_423, 1_283_577, 1_164_596, 983_844.2, 326_153.2],
}


def _read(name):
    return json.loads((builder.BE / f"{name}.json").read_text())


def _scenarios():
    return json.loads(_SCENARIOS.read_text())


@pytest.fixture(scope="module")
def facts():
    with gzip.open(_FIXTURE, "rt", encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def _switch(count=5, *, exempt=False):
    """The two packaged documents with only this many pay rows left on.

    The others are parked and exempt. With ``exempt``, so are the active ones.
    """
    references, selection = _read("precal_references"), _read("reference_selection")
    rows = [
        row
        for row in references["target_references"]
        if row["metadata"].get("precal_use") == builder.PAY_USE
    ]
    assert {row["metadata"]["activation_status"] for row in rows} == {"active"}
    for row in rows[count:]:
        row["metadata"]["activation_status"] = PARKED_PAY
    selection["resources"]["precal_references"]["exempt"] += [
        {
            "name": row["name"],
            "activation_status": row["metadata"]["activation_status"],
            "reason": "test",
        }
        for row in (rows if exempt else rows[count:])
    ]
    return references, selection


def _pay_rows(run):
    references, selection = _switch()
    bands = _read("earnings_bands")
    if run != "main":
        references, bands = builder.apply_pay_run(
            run, references, selection, _scenarios()
        )
    rows = [
        row
        for row in references["target_references"]
        if row["metadata"].get("precal_use") == builder.PAY_USE
    ]
    return rows, bands


def _compile(rows, facts):
    labels = {
        generator.WAGE_CONTRACT: "RSZ/ONSS workers by daily-wage class (synthetic run)"
    }
    document = {
        "country": "be",
        "schema_version": 2,
        "target_references": rows,
        "hierarchy": generator._hierarchy(rows, labels),
    }
    parsed = parse_reference_document(document, country="be")
    registry = compile_ledger_target_references(facts, parsed, country="be")
    return document, parsed, registry


def _node(name):
    row = next(row for row in builder.pay_nodes(True) if row["id"] == name)
    return row, Node(
        row["id"],
        row["kernel"],
        inputs=tuple(
            Slice(item["entity"], tuple(item["columns"])) for item in row["inputs"]
        ),
        outputs=tuple(Owned(**item) for item in row["outputs"]),
    )


def _map(pay, weights, facts, run="main", params=None):
    """Map pay with one run's rows, on its bands unless ``params`` are given."""
    rows, bands = _pay_rows(run)
    document, parsed, registry = _compile(rows, facts)
    surface = ArtifactValue(
        encode_target_surface(
            registry,
            parsed,
            references_sha256=reference_document_sha256(document),
            facts={
                "facts_sha256": "0" * 64,
                "manifest_sha256": "1" * 64,
                "n_facts": len(facts),
            },
        ),
        TARGET_SURFACE_TYPE,
        "0" * 64,
        "1" * 64,
        NumericScope(),
    )
    people = pd.DataFrame(
        {
            "person_id": np.arange(len(pay), dtype="int64"),
            "employment_income": np.asarray(pay, dtype="float64"),
        }
    )
    _, declared = _node("be.earnings.map")
    result = TRANSPORT_QUANTILE_MAP_V2.run(
        KernelContext(
            node=declared,
            tables={"person": people},
            weights={
                "person": Weights(
                    np.asarray(weights, dtype="float64"), WeightKind.CALIBRATED
                )
            },
            strata=pd.Series(np.zeros(len(pay))),
            params=params
            or {
                "entity": "person",
                "column": "employment_income",
                "bands": canonical_json(bands["map_bands"]).decode(),
                "bands_sha256": "2" * 64,
                "interpolation": canonical_json(bands["tail"]).decode(),
            },
            rng=np.random.default_rng(0),
            artifacts={"surface": surface},
        )
    )
    return result.columns["person", "employment_income"].to_numpy(), result.receipt


def _provenance():
    sidecar = _FIXTURE.with_name(_FIXTURE.name + ".provenance.json")
    return json.loads(sidecar.read_text())


def test_the_rsz_fixture_matches_its_provenance_and_the_feed():
    provenance = _provenance()
    raw = _FIXTURE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == provenance["output_sha256"]
    # Each recorded hash covers the line and its newline.
    lines = gzip.decompress(raw).splitlines(keepends=True)
    assert len(lines) == 288
    assert [hashlib.sha256(line).hexdigest() for line in lines] == [
        entry["sha256"] for entry in provenance["lines"]
    ]
    assert [entry["artifact_line"] for entry in provenance["lines"]] == [
        number
        for first, last in provenance["artifact_lines"]
        for number in range(first, last + 1)
    ]
    # A feed repin fails here until the provenance names the new feed. Only the
    # next test shows that the copied lines are that feed's.
    source, feed = provenance["source"], _read("chronicle_feed")
    assert (
        source["chronicle_source_commit"],
        source["facts_sha256"],
        source["manifest_sha256"],
    ) == (feed["source_commit"], feed["facts_sha256"], feed["manifest_sha256"])


def test_the_rsz_fixture_is_the_artifacts_own_lines():
    path = os.environ.get("BE_CHRONICLE_ARTIFACT")
    if not path:
        pytest.skip("BE_CHRONICLE_ARTIFACT is unset; Belgian feed audit unavailable")
    provenance = _provenance()
    facts_path = Path(path) / provenance["source"]["path"]
    with facts_path.open("rb") as artifact:
        digest = hashlib.file_digest(artifact, "sha256").hexdigest()
        assert digest == provenance["source"]["facts_sha256"]
        artifact.seek(0)
        numbers = {entry["artifact_line"] for entry in provenance["lines"]}
        found = [
            line
            for number, line in enumerate(
                itertools.islice(artifact, max(numbers)), start=1
            )
            if number in numbers
        ]
    assert b"".join(found) == gzip.decompress(_FIXTURE.read_bytes())


def test_the_packaged_switch_is_on():
    references, selection = _read("precal_references"), _read("reference_selection")
    assert builder.pay_step_released(references, selection) is True
    graph = _read("transport_graph")
    builder.check_pay_nodes(graph, True, True)
    assert "earnings_bands" in json.dumps(graph)
    assert _read("earnings_bands")["status"] == "adopted_d4552"
    for compared in (False, True):
        with pytest.raises(ValueError, match="don't match the pay switch"):
            builder.check_pay_nodes(graph, False, compared)


def test_no_pay_reader_runs_while_the_switch_is_off(monkeypatch, tmp_path):
    off = turn_pay_off(monkeypatch, tmp_path)
    references, selection = off["precal_references"], off["reference_selection"]
    assert builder.pay_step_released(references, selection) is False
    graph = json.loads(json.dumps(builder.documents()["transport_graph.json"]))
    assert len(graph["nodes"]) == 45
    builder.check_pay_nodes(graph, False, False)
    assert "earnings_bands" not in json.dumps(graph)
    with pytest.raises(ValueError, match="don't match the pay switch"):
        builder.check_pay_nodes(graph, True, False)
    # A listed reader is refused too, even one that writes no pay.
    comparison = {"id": builder.PAY_COMPARISON, "kernel": "takeup.compare@1"}
    for added in (
        builder.pay_nodes(True),
        [builder.work_flags_node(2025)],
        [comparison],
    ):
        changed = {**graph, "nodes": [*graph["nodes"], *added]}
        for compared in (False, True):
            with pytest.raises(ValueError, match="don't match the pay switch"):
                builder.check_pay_nodes(changed, False, compared)


def test_only_the_comparison_may_be_missing_while_the_switch_is_on():
    """And only while no diagnostic row is active."""
    nodes = [{"id": name} for name in builder.MONEY_READERS]
    nodes[0]["outputs"] = [builder.owned(*builder.PAY, "float64")]
    assert nodes[-1]["id"] == builder.PAY_COMPARISON
    builder.check_pay_nodes({"nodes": nodes}, True, True)
    builder.check_pay_nodes({"nodes": nodes[:-1]}, True, False)
    with pytest.raises(ValueError, match="don't match the pay switch"):
        builder.check_pay_nodes({"nodes": nodes}, True, False)
    for index in range(len(nodes)):
        missing = nodes[:index] + nodes[index + 1 :]
        with pytest.raises(ValueError, match="don't match the pay switch"):
            builder.check_pay_nodes({"nodes": missing}, True, True)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_some_pay_rows_never_release_the_step(count):
    with pytest.raises(ValueError, match="five RSZ pay rows switch together"):
        builder.pay_step_released(*_switch(count))


@pytest.mark.parametrize("exempt", [False, True])
@pytest.mark.parametrize("status", ["", None])
def test_a_pay_row_without_a_status_never_releases_the_step(status, exempt):
    references, selection = _switch(exempt=exempt)
    row = next(
        row
        for row in references["target_references"]
        if row["metadata"].get("precal_use") == builder.PAY_USE
    )
    if status is None:
        del row["metadata"]["activation_status"]
    else:
        row["metadata"]["activation_status"] = status
    with pytest.raises(ValueError, match="must state activation_status") as error:
        builder.pay_step_released(references, selection)
    assert row["name"] in str(error.value)


def test_an_active_row_that_is_exempt_never_releases_the_step():
    with pytest.raises(ValueError, match="five RSZ pay rows switch together"):
        builder.pay_step_released(*_switch(exempt=True))


def test_the_switch_adds_only_the_pay_income_and_comparison_nodes(
    monkeypatch, tmp_path
):
    graph = _read("transport_graph")
    turn_pay_off(monkeypatch, tmp_path)
    off = json.loads(json.dumps(builder.documents()["transport_graph.json"]))
    kept = {row["id"]: row for row in off["nodes"]}
    assert [row["id"] for row in graph["nodes"] if row["id"] not in kept] == [
        "be.earnings.map",
        "be.earnings.cents",
        "be.work.flags",
        "be.work.rate_bands",
        "be.work.rates",
        "be.encode.work",
        "be.work.contribution_costs",
        "be.rules.worker_contributions",
        "be.rules.self_employed_contributions",
        "be.work.credit_income",
        "be.rules.low_income_credit",
        "be.work.credit_input",
        "be.rules.individual_income_tax",
        "be.work.before_corrections",
        "be.evidence.work_income_holdouts",
        "be.evidence.work_income_diagnostics",
    ]
    graph["nodes"] = [row for row in graph["nodes"] if row["id"] in kept]
    # The closure evidence changes, since it reads the income inputs too.
    (evidence,) = (
        row for row in graph["nodes"] if row["id"] == "be.evidence.input_closure"
    )
    before = kept[evidence["id"]]["inputs"]
    (person,) = before
    added = {"Person": set(), "Household": set()}
    for entry in _read("axiom_input_closure")["entries"]:
        if entry["entity"] != "Child":
            added[entry["entity"]].add(entry["input"])
    assert evidence["inputs"] == [
        {
            "entity": "person",
            "columns": sorted(added["Person"].union(person["columns"])),
        },
        {"entity": "household", "columns": sorted(added["Household"])},
    ]
    evidence["inputs"] = before
    # So does the line that says whether pay is on.
    pending = zip(graph["pending_outputs"], off["pending_outputs"], strict=True)
    ((made, waits),) = (pair for pair in pending if pair[0] != pair[1])
    assert "Pay is mapped to RSZ's 2025 pay classes" in made
    assert waits.startswith("Pay is off: its rows are parked.")
    graph["pending_outputs"] = off["pending_outputs"]
    assert graph == off


def test_the_band_edges_are_the_daily_edges_times_one_factor():
    bands = _read("earnings_bands")
    assert bands == generator.earnings_bands_document()
    daily = _read("quantile_surfaces")["wages"]["band_document"]["bands"]
    annual = bands["map_bands"]["bands"]
    assert [row["reference"] for row in annual] == [row["reference"] for row in daily]
    assert [row["upper"] for row in annual] == [22_410, 33_615, 44_820, 67_230, None]
    assert [row["lower"] for row in annual] == [0, 22_410, 33_615, 44_820, 67_230]


def test_the_scenario_file_is_the_generators(facts):
    scenarios = _scenarios()
    assert scenarios == generator.pay_scenarios_document(generator.Inventory(facts))
    # Max's decision covers the main run's classes only.
    assert scenarios["status"] == "pending_session_decision"
    rows = [row for rows in scenarios["class_rows"].values() for row in rows]
    assert len(rows) == 25
    for row in rows:
        assert row["metadata"]["activation_status"] != "active"
        assert row["metadata"]["method_card_status"] == "pending_session_decision"
        assert "No decision approves this row yet" in row["metadata"]["parking_reason"]


def test_a_pay_run_is_refused_while_the_switch_is_off(monkeypatch, tmp_path):
    off = turn_pay_off(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="refused while the pay switch is off"):
        builder.apply_pay_run(
            "unknown_low",
            off["precal_references"],
            off["reference_selection"],
            _scenarios(),
        )
    with pytest.raises(ValueError, match="Unknown pay run 'nope'"):
        builder.apply_pay_run("nope", *_switch(), _scenarios())


@pytest.mark.parametrize("first", list(_CLASSES)[1:])
def test_a_pay_run_refuses_another_runs_classes(first):
    references, selection = _switch()
    changed, _ = builder.apply_pay_run(first, references, selection, _scenarios())
    for run in _scenarios()["runs"]:
        with pytest.raises(ValueError, match="must start from the main run's pay rows"):
            builder.apply_pay_run(run, changed, selection, _scenarios())


@pytest.mark.parametrize("run", ["q4_classes", "tail_150"])
def test_a_pay_run_returns_copies(run):
    (references, selection), scenarios = _switch(), _scenarios()
    changed, bands = builder.apply_pay_run(run, references, selection, scenarios)
    bands["map_bands"]["bands"][0]["upper"] = 1.0
    bands["tail"]["estimator"]["anchor_references"].clear()
    for row in changed["target_references"]:
        row["metadata"].clear()
    assert scenarios == _scenarios()
    assert (references, selection) == _switch()


def test_the_known_pay_days_run_keeps_its_own_factor():
    """Kept by hand: 235.7 times EUR 100, 150, 200 and 300 a day."""
    assert _scenarios()["runs"]["known_pay_days"]["annual_factor"] == "235.7"
    _, bands = _pay_rows("known_pay_days")
    rows = bands["map_bands"]["bands"]
    assert [row["upper"] for row in rows] == [23_570, 35_355, 47_140, 70_710, None]
    assert [row["lower"] for row in rows] == [0, 23_570, 35_355, 47_140, 70_710]


@pytest.mark.parametrize(("run", "expected"), _CLASSES.items())
def test_class_counts_compile_from_the_facts(run, expected, facts):
    _, _, registry = _compile(_pay_rows(run)[0], facts)
    assert [round(spec.value, 1) for spec in registry.specs] == expected


@pytest.mark.parametrize("run", ["tail_150", "known_pay_days"])
def test_runs_without_their_own_rows_keep_the_main_classes(run, facts):
    _, _, registry = _compile(_pay_rows(run)[0], facts)
    assert [spec.value for spec in registry.specs] == _CLASSES["main"]


@pytest.mark.parametrize(
    ("run", "expected"),
    [
        (
            "main",
            [22994.18, 26422.14, 29850.10, 33278.06, 37021.81]
            + [40799.98, 44578.16, 52948.41, 61632.69, 78628.02],
        ),
        (
            "q4_classes",
            [23013.71, 26394.85, 29775.99, 33157.13, 36836.38]
            + [40562.33, 44288.27, 52341.95, 61116.04, 76898.08],
        ),
        (
            "tail_150",
            [22994.18, 26422.14, 29850.10, 33278.06, 37021.81]
            + [40799.98, 44578.16, 52948.41, 61632.69, 82731.55],
        ),
        (
            "uneven_work_time",
            [6781.63, 20344.88, 28139.89, 32274.99, 36410.09]
            + [41211.99, 46641.50, 53231.78, 66067.04, 83362.51],
        ),
    ],
)
def test_ten_people_take_the_expected_pay(run, expected, facts):
    mapped, _ = _map(_TEN, [1] * 10, facts, run)
    assert np.round(mapped, 2).tolist() == expected


@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([1] * 6, [0, 24708.16, 31564.08, 38910.90, 48606.26, 65974.83]),
        ([1, 3, 2, 2, 2, 1], [0, 26422.14, 35132.72, 42689.07, 57290.55, 78628.02]),
    ],
)
def test_six_people_take_the_expected_pay(weights, expected, facts):
    mapped, _ = _map(_SIX, weights, facts)
    assert np.round(mapped, 2).tolist() == expected
    assert mapped[0] == 0
    assert (np.diff(mapped) > 0).all()


def _share_misses(mapped, weights):
    edges = [row["lower"] for row in _read("earnings_bands")["map_bands"]["bands"]]
    counts = np.asarray(_CLASSES["main"], dtype=float)
    found = np.bincount(
        np.searchsorted(edges, mapped, side="right") - 1, weights, minlength=5
    )
    return found / found.sum() - counts / counts.sum()


def test_tied_pay_misses_a_class_by_less_than_its_own_share(facts):
    pay = np.arange(1, 1001, dtype=float)
    pay[300:400] = pay[300]
    mapped, _ = _map(pay, np.ones(1000), facts)
    misses = _share_misses(mapped, np.ones(1000))
    assert np.round(misses[1:3], 4).tolist() == [0.0401, -0.0406]
    assert abs(misses).max() < 0.1


def test_distinct_pay_reproduces_the_class_shares_and_the_mean(facts):
    count = 100_000
    mapped, _ = _map(np.arange(1, count + 1), np.ones(count), facts)
    assert abs(_share_misses(mapped, np.ones(count))).max() < 1.5e-5
    assert mapped.mean() == pytest.approx(43_730.97, abs=0.01)


def test_the_uneven_run_lowers_pay_beyond_its_assumption(facts):
    """A synthetic example with distinct pay and equal weights, not an estimate.

    In the intended mixture a quarter of each class earns exactly half as much a
    year as the rest, and each class keeps its shape.
    """
    count = 100_000
    pay, weights = np.arange(1, count + 1), np.ones(count)
    main, _ = _map(pay, weights, facts)
    run, _ = _map(pay, weights, facts, "uneven_work_time")
    full = main * 256.1 / 224.1
    intended = 0.75 * full.mean() + 0.25 * (full / 2).mean()
    assert main.mean() == pytest.approx(43_730.97, abs=0.01)
    assert run.mean() == pytest.approx(42_847.63, abs=0.01)
    assert intended == pytest.approx(43_728.53, abs=0.01)
    assert round(100 * (1 - run.mean() / main.mean()), 2) == 2.02
    assert round(100 * (1 - intended / main.mean()), 2) == 0.01
    # The two agree on who earns under EUR 100 a paid day, but not on their pay.
    low = 100 * 256.1
    mixture = np.concatenate([full, full / 2])
    share = np.concatenate([np.full(count, 0.75), np.full(count, 0.25)])
    lowest = mixture < low
    assert (run < low).mean() == pytest.approx(share[lowest].sum() / count, abs=2e-5)
    fall = (mixture * share)[lowest].sum() / count - run[run < low].sum() / count
    assert fall == pytest.approx(920.9, abs=1)


def test_mapped_pay_becomes_whole_cents(facts):
    mapped, _ = _map(_SIX, [1] * 6, facts)
    row, declared = _node("be.earnings.cents")
    result = MONEY_MINOR_UNITS.run(
        KernelContext(
            node=declared,
            tables={
                "person": pd.DataFrame(
                    {
                        "person_id": np.arange(len(mapped), dtype="int64"),
                        "employment_income": mapped,
                    }
                )
            },
            weights={},
            strata=pd.Series(np.zeros(len(mapped))),
            params=row["params"],
            rng=np.random.default_rng(0),
        )
    )
    cents = result.columns["person", "employment_income_cents"]
    assert cents.tolist() == [0, 2470816, 3156408, 3891090, 4860626, 6597483]


@pytest.mark.parametrize(
    ("run", "alpha"),
    [
        ("main", "3.429181"),
        ("q4_classes", "3.527581"),
        ("tail_150", "2.588372"),
        ("uneven_work_time", "3.429181"),
    ],
)
def test_the_shared_estimator_gives_the_exponent(run, alpha, facts):
    _, receipt = _map(_TEN, [1] * 10, facts, run)
    assert receipt["tail_estimator"]["alpha_decimal"] == alpha
    assert generator.PAY_MAIN_EXPONENT == 3.429181


def _documents_with_pay_on():
    """What the builder makes from the package, by stem."""
    return {
        name.removesuffix(".json"): value for name, value in builder.documents().items()
    }


def _compose(documents):
    """Compose the real spec with these documents, as a build would."""
    spec = load_transport_spec("be")
    for name, value in documents.items():
        spec["resources"][name] = value
        spec["resource_hashes"][name] = hashlib.sha256(
            canonical_json(value)
        ).hexdigest()
    nodes = documents["transport_graph"]["nodes"]
    read = {
        (item["entity"], column)
        for row in nodes
        for item in row.get("inputs", ())
        for column in item["columns"]
    }
    made = {
        (item["entity"], item["column"])
        for row in nodes
        for item in row.get("outputs", ())
        if not item.get("rewrite")
    }
    # Every donor column that isn't a number of euros or a seed.
    dtypes = {
        "age": "int64",
        "sex": "string",
        "education_enrollment": "string",
        "has_disability": "bool",
        "partner_person_id": "Int64",
        "parent_1_person_id": "Int64",
        "parent_2_person_id": "Int64",
        "source_household_id": "string",
        "family_benefit_unit_head_person_id": "int64",
    }
    bindings = spec["resources"]["axiom_rules_bindings"]["bindings"]
    return compose_transport_graph(
        spec,
        TransportGraphConfig(
            engine_refs={row["id"]: f"test:{row['id']}" for row in bindings},
            create_outputs=tuple(
                Owned(entity, column, dtypes.get(column, "float64"))
                for entity, column in sorted(read - made)
            ),
        ),
    )


def test_the_enabled_graph_maps_pay_on_the_annual_bands(facts):
    """The map as composed: its own selectors, its own edge, then the kernel."""
    graph = _compose(_documents_with_pay_on())
    mapped_by = graph.node("be.earnings.map")
    packaged = (builder.BE / "earnings_bands.json").read_bytes()
    assert mapped_by.params["bands_sha256"] == hashlib.sha256(packaged).hexdigest()
    bands = json.loads(mapped_by.params["bands"])["bands"]
    assert [row["upper"] for row in bands] == [22_410, 33_615, 44_820, 67_230, None]
    (surface,) = mapped_by.artifact_inputs
    assert (surface.name, surface.producer, surface.artifact, surface.type) == (
        "surface",
        "be.facts.precal",
        "surface",
        TARGET_SURFACE_TYPE,
    )
    producer = graph.node(surface.producer)
    active = {
        row["name"]
        for row in json.loads(producer.params["references"])["target_references"]
        if row["metadata"].get("activation_status") == "active"
    }
    assert {row["reference"] for row in bands} <= active
    mapped, _ = _map(_TEN, [1] * 10, facts, params=dict(mapped_by.params))
    assert np.round(mapped, 2).tolist() == [
        *(22994.18, 26422.14, 29850.10, 33278.06, 37021.81),
        *(40799.98, 44578.16, 52948.41, 61632.69, 78628.02),
    ]


def _cents_also_write_pay(nodes):
    nodes[1]["outputs"].append(copy.deepcopy(nodes[0]["outputs"][0]))


def _map_writes_nothing(nodes):
    nodes[0]["outputs"].clear()


@pytest.mark.parametrize("change", [_cents_also_write_pay, _map_writes_nothing])
def test_only_the_map_may_write_pay(monkeypatch, change):
    nodes = builder.pay_nodes(True)
    assert nodes[0]["outputs"][0]["rewrite"] is True
    change(nodes)
    monkeypatch.setattr(builder, "pay_nodes", lambda released, jobs=False: nodes)
    with pytest.raises(ValueError, match="Only be.earnings.map may write person.emp"):
        builder.documents()

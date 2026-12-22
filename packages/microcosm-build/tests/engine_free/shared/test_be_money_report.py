"""The donor money report on six invented people."""

from __future__ import annotations

import inspect
import json
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm import graph as graph_package
from microcosm.build.transport import cli, compose
from microcosm.frame import Frame, WeightKind, Weights
from microcosm.frame.adapters.axiom import BE_SCHEMA
from microcosm.graph import store as graph_store
from tools import report_be_money as report

_COLUMNS = {"person": ["employment_income", "rental_income"], "household": ["rent"]}


def _tables():
    household = pd.DataFrame(
        {
            "household_id": [1, 2, 3],
            "source_household_id": ["a", "a", "b"],
            "donor_support_stratum": ["us:asec", "us:puf_tax_detail", "us:asec"],
            "rent": [1000.0, 1000.0, 0.0],
        }
    )
    person = pd.DataFrame(
        {
            "person_id": [1, 2, 3, 4, 5, 6],
            "person_household_id": [1, 1, 2, 2, 3, 3],
            "age": [40, 10, 40, 10, 50, 20],
            "parent_1_person_id": pd.array([None, 1, None, 3, None, 5], dtype="Int64"),
            "parent_2_person_id": pd.array([None] * 6, dtype="Int64"),
            "enrolled_full_time": [False, True, False, True, False, True],
            "employment_income": [100.0, 0.0, 100.0, 0.0, 200.0, 10.0],
            "rental_income": [0.0, 0.0, -5.0, 30.0, 7.0, 0.0],
        }
    )
    return person, household, [2.0, 3.0, 1.0]


def test_the_report_splits_each_column_by_donor_half_and_holder():
    result = report.money_report(*_tables(), _COLUMNS)
    assert result["households_by_donor_stratum"] == {
        "us:asec": 3.0,
        "us:puf_tax_detail": 3.0,
    }
    assert result["source_households"] == 2
    assert result["source_households_in_every_stratum"] == 1
    rent = result["columns"]["person.rental_income"]
    assert rent["label"] == report.RENTAL_LABEL
    assert rent["all"] == {
        "total": 82.0,
        "positive": 97.0,
        "negative": -15.0,
        "weighted_count_nonzero": 7.0,
    }
    assert rent["held_by"]["under_18"]["us:puf_tax_detail"]["total"] == 90.0
    assert rent["held_by"]["under_18"]["us:asec"]["total"] == 0.0
    pay = result["columns"]["person.employment_income"]
    assert pay["label"] == report.PAY_LABEL
    # The 20-year-old student with a parent at home isn't under 18.
    assert pay["held_by"]["likely_dependents"]["us:asec"]["total"] == 10.0
    assert pay["held_by"]["under_18"]["us:asec"]["total"] == 0.0
    assert result["columns"]["household.rent"]["all"]["total"] == 5000.0
    assert "held_by" not in result["columns"]["household.rent"]


def test_the_report_refuses_a_missing_amount_or_an_unknown_household():
    person, household, weights = _tables()
    person.loc[0, "rental_income"] = float("nan")
    with pytest.raises(ValueError, match="person.rental_income holds a missing"):
        report.money_report(person, household, weights, _COLUMNS)
    person, household, weights = _tables()
    person.loc[0, "person_household_id"] = 9
    with pytest.raises(ValueError, match="belong to a household"):
        report.money_report(person, household, weights, _COLUMNS)


def _frame():
    person, household, weights = _tables()
    return Frame(
        {"person": person, "household": household},
        BE_SCHEMA,
        {"household": Weights(np.array(weights), WeightKind.CALIBRATED)},
    )


_DECLARED = {**_COLUMNS, "person": ["rental_income"]}


def test_the_report_reads_a_built_frame():
    # A Frame refuses tables whose id or membership columns have other names.
    assert BE_SCHEMA.membership_column("household") == "person_household_id"
    assert report.frame_report(_frame(), _DECLARED) == report.money_report(
        *_tables(), _COLUMNS
    )


@pytest.fixture
def stored(tmp_path):
    """A stored run beside two inputs: a facts file and a rules directory."""
    run = tmp_path / "run"
    (run / ".graph-store/objects").mkdir(parents=True)
    (run / "graph.json").write_text("stored graph")
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules/rule.yaml").write_text("rule")
    (tmp_path / "facts.jsonl").write_text("facts")
    (tmp_path / "elsewhere").mkdir()
    return tmp_path


def _main(root, output, out="run"):
    return report.main(
        [
            *("--out", str(root / out)),
            *("--source", f"facts={root / 'facts.jsonl'}"),
            *("--source", f"rules={root / 'rules'}"),
            *("--output", str(root / output)),
        ]
    )


def _files(root):
    return {
        str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
        for path in root.rglob("*")
    }


@pytest.fixture
def no_work(monkeypatch):
    def started(*args, **kwargs):
        pytest.fail("The report started work before it checked its output.")

    monkeypatch.setattr(compose, "load_transport_spec", started)
    monkeypatch.setattr(cli, "prepare_transport_build", started)
    monkeypatch.setattr(cli, "_run", started)


@pytest.mark.parametrize(
    ("output", "message"),
    [
        ("run/graph.json", "already exists"),
        ("facts.jsonl", "already exists"),
        ("rules", "already exists"),
        ("run", "already exists"),
        ("rules/report.json", "overlaps the input of source 'rules'"),
        ("rules/new/report.json", "overlaps the input of source 'rules'"),
        ("facts.jsonl/report.json", "overlaps the input of source 'facts'"),
        ("run/.graph-store/report.json", "inside a graph store"),
        ("run/.graph-store/objects/report.json", "inside a graph store"),
        ("run/.Graph-Store/tmp/report.json", "inside a graph store"),
        ("other/.graph-store/report.json", "inside a graph store"),
        ("run/manifest.json", "the name of a build output"),
        ("run/Manifest.JSON", "the name of a build output"),
        ("run/checkpoint-geography.json", "the name of a build output"),
        ("run/be.calibrate.result.json", "the name of a build output"),
        ("elsewhere/skeleton.h5", "the name of a build output"),
    ],
)
def test_an_unsafe_output_is_refused_before_any_work(stored, no_work, output, message):
    before = _files(stored)
    with pytest.raises(ValueError, match=f"--output .*{message}"):
        _main(stored, output)
    assert _files(stored) == before


def test_a_linked_output_is_refused_before_any_work(stored, no_work):
    links = {
        "run/to-graph.json": stored / "run/graph.json",
        "run/to-nothing.json": stored / "missing.json",
        "to-rules": stored / "rules",
        "to-store": stored / "run/.graph-store",
    }
    for name, target in links.items():
        (stored / name).symlink_to(target)
    before = _files(stored)
    for output, message in (
        ("run/to-graph.json", "is a link"),
        ("run/to-nothing.json", "is a link"),
        ("to-rules/report.json", "overlaps the input of source 'rules'"),
        ("to-store/report.json", "inside a graph store"),
    ):
        with pytest.raises(ValueError, match=f"--output .*{message}"):
            _main(stored, output)
    assert _files(stored) == before


def test_a_run_directory_is_refused_as_output_or_over_an_input(stored, no_work):
    before = _files(stored)
    with pytest.raises(ValueError, match="is a directory of the run"):
        _main(stored, "new", out="new/run")
    with pytest.raises(ValueError, match="--out overlaps the input of source 'rules'"):
        _main(stored, "elsewhere/report.json", out="rules/run")
    assert _files(stored) == before


def test_a_repeated_source_name_is_refused_before_any_work(stored, no_work, capsys):
    before = _files(stored)
    with pytest.raises(SystemExit) as error:
        report.main(
            [
                *("--out", str(stored / "run")),
                *("--source", f"facts={stored / 'facts.jsonl'}"),
                *("--source", f"facts={stored / 'rules'}"),
                *("--output", str(stored / "run/be-money.json")),
            ]
        )
    assert error.value.code == 2
    assert "--source names a source more than once." in capsys.readouterr().err
    assert _files(stored) == before


def test_every_file_a_build_writes_is_a_refused_name(tmp_path):
    # Read from the shared CLI, so a new build output fails here until it is listed.
    source = inspect.getsource(cli)
    calls = re.findall(
        r'_destination\(\s*(?:out|output),\s*(f?"[^"]+"|[A-Z_]+)', source
    )
    assert len(calls) == source.count("_destination(") - 1  # all but its definition
    names = set(calls) - {"_STORE", "EXPORT_FILENAME"} | {f'"{cli.EXPORT_FILENAME}"'}
    for call in names:
        name = call.lstrip("f").strip('"').replace("{node_id}", "be.create")
        with pytest.raises(ValueError, match="the name of a build output"):
            report.report_destination(tmp_path / name, tmp_path, {})
    nodes = compose.load_transport_spec("be")["resources"]["transport_graph"]["nodes"]
    assert all(row["id"].startswith("be.") for row in nodes)


@pytest.fixture
def fake_run(monkeypatch):
    """Stand in for the build. The returned list holds steps to take during it."""
    during = []

    def run(*args, **kwargs):
        for step in during:
            step()
        return SimpleNamespace(population=lambda version: _frame())

    spec = {
        "resources": {"money_normalization": {"columns": _DECLARED}},
        "resource_hashes": {"money_normalization.json": "toy"},
    }
    prepared = SimpleNamespace(
        graph=None, registry=SimpleNamespace(codecs={}), sources={}
    )
    compiled = SimpleNamespace(versions={report.NODE: "toy"})
    monkeypatch.setattr(compose, "load_transport_spec", lambda name: spec)
    monkeypatch.setattr(cli, "prepare_transport_build", lambda *a, **k: prepared)
    monkeypatch.setattr(cli, "through", lambda graph, node: graph)
    monkeypatch.setattr(graph_package, "compile_graph", lambda graph: compiled)
    monkeypatch.setattr(graph_store, "ContentStore", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_run", run)
    return during


@pytest.mark.parametrize("output", ["run/be-money.json", "elsewhere/new/report.json"])
def test_a_safe_output_adds_only_the_report(stored, fake_run, output):
    before = _files(stored)
    assert _main(stored, output) == 0
    after = _files(stored)
    written = json.loads(after.pop(output))
    assert written.pop("spec_resource_hashes") == {"money_normalization.json": "toy"}
    assert written == report.money_report(*_tables(), _COLUMNS)
    after.pop("elsewhere/new", None)
    assert after == before


def test_a_file_that_appears_during_the_run_is_kept(stored, fake_run):
    path = stored / "run/be-money.json"
    fake_run.append(lambda: path.write_text("someone else's"))
    with pytest.raises(ValueError, match="appeared during the run"):
        _main(stored, "run/be-money.json")
    assert path.read_text() == "someone else's"


def test_a_failed_write_leaves_no_partial_report(stored, fake_run, monkeypatch):
    def refuse(self, target):
        raise OSError("toy failure")

    before = _files(stored)
    monkeypatch.setattr("pathlib.Path.replace", refuse)
    with pytest.raises(OSError, match="toy failure"):
        _main(stored, "run/be-money.json")
    assert _files(stored) == before

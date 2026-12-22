"""The donor money report on six invented people."""

from __future__ import annotations

import inspect
import json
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
    # Worked out by hand: weights 2, 3 and 1 on households 1, 2 and 3.
    assert rent["by_donor_stratum"] == {
        "us:asec": {
            "total": 7.0,
            "positive": 7.0,
            "negative": 0.0,
            "weighted_count_nonzero": 1.0,
        },
        "us:puf_tax_detail": {
            "total": 75.0,
            "positive": 90.0,
            "negative": -15.0,
            "weighted_count_nonzero": 6.0,
        },
    }
    assert rent["held_by"]["under_18"]["us:puf_tax_detail"]["total"] == 90.0
    assert rent["held_by"]["under_18"]["us:asec"]["total"] == 0.0
    pay = result["columns"]["person.employment_income"]
    assert pay["label"] == report.PAY_LABEL
    # The 20-year-old student with a parent at home isn't under 18.
    assert pay["held_by"]["likely_dependents"]["us:asec"]["total"] == 10.0
    assert pay["held_by"]["under_18"]["us:asec"]["total"] == 0.0
    paid = result["columns"]["household.rent"]
    assert paid["all"]["total"] == 5000.0
    assert {half: row["total"] for half, row in paid["by_donor_stratum"].items()} == {
        "us:asec": 2000.0,
        "us:puf_tax_detail": 3000.0,
    }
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


def _main(root, out="run"):
    return report.main(
        [
            *("--out", str(root / out)),
            *("--source", f"facts={root / 'facts.jsonl'}"),
            *("--source", f"rules={root / 'rules'}"),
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
        pytest.fail("The report started work before it checked its paths.")

    monkeypatch.setattr(compose, "load_transport_spec", started)
    monkeypatch.setattr(cli, "prepare_transport_build", started)
    monkeypatch.setattr(cli, "_run", started)


@pytest.mark.parametrize("out", ["rules/run", "rules", "facts.jsonl/run", "."])
def test_a_run_over_an_input_is_refused_before_any_work(stored, no_work, out):
    before = _files(stored)
    with pytest.raises(ValueError, match="--out overlaps the input of source"):
        _main(stored, out)
    assert _files(stored) == before


def test_another_spelling_of_an_input_is_refused(stored, no_work):
    """As on a Mac, where ``RULES`` and ``rules`` are one directory."""
    if not (stored / "RULES").exists():
        pytest.skip("This file system tells RULES from rules.")
    with pytest.raises(ValueError, match="--out overlaps the input of source 'rules'"):
        _main(stored, "RULES/run")
    assert not (stored / "rules/run").exists()


def test_two_names_of_one_directory_overlap(stored, monkeypatch):
    """The same check where the file system does tell the spellings apart."""
    rules, other = stored / "rules", stored / "RULES-alias"
    other.mkdir()
    same = type(stored).samefile
    names = {rules: rules, other: rules}
    monkeypatch.setattr(
        type(stored),
        "samefile",
        lambda self, path: same(names.get(self, self), names.get(path, path)),
    )
    for run, source in ((other / "run", rules), (other, rules / "rule.yaml")):
        with pytest.raises(ValueError, match="--out overlaps the input"):
            report.check_apart(run, {"rules": source})
    report.check_apart(stored / "run", {"rules": rules})


@pytest.mark.parametrize("kind", ["file", "directory", "link", "dangling link"])
def test_an_earlier_report_is_refused_before_any_work(stored, no_work, capsys, kind):
    path = stored / "run" / report.REPORT
    if kind == "file":
        path.write_text("an earlier report")
    elif kind == "directory":
        path.mkdir()
    else:
        path.symlink_to(stored / ("facts.jsonl" if kind == "link" else "missing"))
    before = _files(stored)
    with pytest.raises(SystemExit) as error:
        _main(stored)
    assert error.value.code == 2
    assert "already exists. Move it first." in capsys.readouterr().err
    assert _files(stored) == before


def test_a_repeated_source_name_is_refused_before_any_work(stored, no_work, capsys):
    before = _files(stored)
    with pytest.raises(SystemExit) as error:
        report.main(
            [
                *("--out", str(stored / "run")),
                *("--source", f"facts={stored / 'facts.jsonl'}"),
                *("--source", f"facts={stored / 'rules'}"),
            ]
        )
    assert error.value.code == 2
    assert "--source names a source more than once." in capsys.readouterr().err
    assert _files(stored) == before


def test_no_build_file_has_the_report_name():
    # A build writes fixed names, and one be.<node> file for each node artifact.
    assert f'"{report.REPORT}"' not in inspect.getsource(cli)
    assert report.REPORT != cli.EXPORT_FILENAME
    assert not report.REPORT.startswith(("be.", "checkpoint-"))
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


def test_the_report_is_the_only_new_file(stored, fake_run):
    before = _files(stored)
    assert _main(stored) == 0
    after = _files(stored)
    written = json.loads(after.pop(f"run/{report.REPORT}"))
    assert written.pop("spec_resource_hashes") == {"money_normalization.json": "toy"}
    assert written == report.money_report(*_tables(), _COLUMNS)
    assert after == before


def test_a_file_that_appears_during_the_run_is_kept(stored, fake_run):
    path = stored / "run" / report.REPORT
    fake_run.append(lambda: path.write_text("someone else's"))
    with pytest.raises(FileExistsError):
        _main(stored)
    assert path.read_text() == "someone else's"


def test_a_link_that_appears_during_the_run_is_not_followed(stored, fake_run):
    path = stored / "run" / report.REPORT
    fake_run.append(lambda: path.symlink_to(stored / "missing"))
    with pytest.raises(FileExistsError):
        _main(stored)
    assert not (stored / "missing").exists()


def test_two_writers_keep_the_first_report(tmp_path):
    """Nothing is checked before the open, so there is no gap to race through."""
    path = tmp_path / report.REPORT
    report.write_report({"writer": 1}, path)
    with pytest.raises(FileExistsError):
        report.write_report({"writer": 2}, path)
    assert json.loads(path.read_text()) == {"writer": 1}


def test_a_report_that_cannot_be_rendered_leaves_no_file(tmp_path):
    path = tmp_path / report.REPORT
    with pytest.raises(TypeError):
        report.write_report({"amount": object()}, path)
    assert not path.exists()

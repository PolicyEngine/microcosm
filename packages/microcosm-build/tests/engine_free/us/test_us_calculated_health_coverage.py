"""The calculated coverage table: batching, alignment, refusals and its receipt."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.us_runtime import meps_medical_spending as stage
from test_support.microcosm_build.us_county_files import load_tool

AGGREGATE = "spm_unit_income_decile"


@pytest.fixture(scope="module")
def tool():
    return load_tool("build_us_calculated_health_coverage")


def _tables(households: int = 5, **tax_unit) -> dict[str, pd.DataFrame]:
    """Two people per household; the table's persons are out of household order."""

    ids = np.arange(1, households + 1)
    person = pd.DataFrame(
        {"person_id": [*(ids * 10), *(ids * 10 + 1)], "person_household_id": [*ids] * 2}
    )
    tables = {
        "household": pd.DataFrame({"household_id": ids, "household_weight": ids * 1e6})
    }
    for unit in ("tax_unit", "spm_unit", "family", "marital_unit"):
        person[f"person_{unit}_id"] = person.person_household_id
        tables[unit] = pd.DataFrame({f"{unit}_id": ids})
    tables["tax_unit"] = tables["tax_unit"].assign(**tax_unit)
    return tables | {"person": person}


class _Engine:
    """An engine whose values name the person, returned in reverse order."""

    computed: tuple[str, ...] = ()
    values: dict = {}
    seen: list = []

    def __init__(self, dataset, spm):
        assert spm == {"geography_kind": "county"}
        self.person = dataset["person"].iloc[::-1]
        type(self).seen.append(len(dataset["household"]))

    def get_holder(self, name):
        assert name == AGGREGATE, "only variables the engine defines are asked for"
        known = [2024] if name in self.computed else []
        return SimpleNamespace(get_known_periods=lambda: known)

    def calculate(self, name, year, map_to=None):
        assert year == 2024
        ids = self.person.person_id
        if name == "person_id":
            return ids.to_numpy()
        given = self.values.get(name, lambda ids: ids * 0)
        return np.asarray(given(ids), dtype=float)


@pytest.fixture
def engine():
    class Engine(_Engine):
        seen: list = []

    def factory():
        system = SimpleNamespace(variables={AGGREGATE: None})
        return Engine, lambda **tables: tables, system

    return Engine, factory


def _run(tool, tables, factory, **options):
    return tool.calculated_coverage(
        tables, 2024, engine_factory=factory, log=lambda _: None, **options
    )


def test_the_tool_writes_what_the_stage_reads(tool):
    """The tool copies the names, because it runs beside older engines."""

    assert tool.VARIABLES == stage.CALCULATED_COLUMNS
    assert tool.MARKETPLACE_COLUMN == stage.MARKETPLACE_COLUMN
    assert tool.TABLE_NAME == stage.CALCULATED_COVERAGE_FILE
    assert tool.RECEIPT_NAME == stage.CALCULATED_COVERAGE_RECEIPT


@pytest.mark.parametrize("batch_households", [1, 2, 5, 50])
def test_values_follow_the_person_through_batches(tool, engine, batch_households):
    engine_cls, factory = engine
    engine_cls.values = {
        "ssi": lambda ids: ids * 1.0,
        "medicaid_enrolled": lambda ids: ids % 10 == 1,
    }
    tables = _tables()
    table = _run(tool, tables, factory, batch_households=batch_households)
    assert table.person_id.tolist() == tables["person"].person_id.tolist()
    assert table.ssi.tolist() == table.person_id.tolist()
    assert table.medicaid_enrolled.tolist() == [False] * 5 + [True] * 5
    assert list(table.columns) == ["person_id", *tool.VARIABLES]
    assert sum(engine_cls.seen) == 5
    assert max(engine_cls.seen) <= batch_households


def test_a_stopped_run_takes_up_where_it_ended(tool, engine, tmp_path):
    pytest.importorskip("pyarrow")
    engine_cls, factory = engine
    engine_cls.values = {"ssi": lambda ids: ids * 1.0}
    tables, options = _tables(), {"batch_households": 2, "saved": tmp_path / "s"}
    whole = _run(tool, tables, factory, batch_households=2)

    def stop(ids):
        if (ids >= 30).any():
            raise KeyboardInterrupt
        return ids * 1.0

    engine_cls.seen.clear()
    engine_cls.values = {"ssi": stop}
    with pytest.raises(KeyboardInterrupt):
        _run(tool, tables, factory, **options)
    assert [path.name for path in (tmp_path / "s").iterdir()] == ["0000.parquet"]

    engine_cls.seen.clear()
    engine_cls.values = {"ssi": lambda ids: ids * 1.0}
    pd.testing.assert_frame_equal(_run(tool, tables, factory, **options), whole)
    assert engine_cls.seen == [2, 1]
    engine_cls.seen.clear()
    pd.testing.assert_frame_equal(_run(tool, tables, factory, **options), whole)
    assert engine_cls.seen == []


def test_a_half_written_batch_is_calculated_again(tool, engine, tmp_path, monkeypatch):
    engine_cls, factory = engine

    def fail(_rows, path, **_):
        path.write_bytes(b"half")
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(pd.DataFrame, "to_parquet", fail)
        with pytest.raises(OSError, match="disk full"):
            _run(tool, _tables(), factory, saved=tmp_path)
    pytest.importorskip("pyarrow")
    engine_cls.seen.clear()
    assert len(_run(tool, _tables(), factory, saved=tmp_path)) == 10
    assert engine_cls.seen == [5]


def test_saved_batches_of_other_persons_or_variables_are_refused(
    tool, engine, tmp_path
):
    pytest.importorskip("pyarrow")
    _engine_cls, factory = engine
    options = {"batch_households": 2, "saved": tmp_path}
    _run(tool, _tables(4), factory, **options)
    with pytest.raises(ValueError, match="holds other persons"):
        _run(tool, _tables(4), factory, batch_households=3, saved=tmp_path)
    others = _tables(4)
    others["person"]["person_id"] += 1_000  # As many people, and none the same.
    with pytest.raises(ValueError, match="holds other persons"):
        _run(tool, others, factory, **options)
    with pytest.raises(ValueError, match="holds other variables"):
        _run(tool, _tables(4, **{tool.FULL_PRICE_FLAG: False}), factory, **options)


def test_members_of_a_plan_who_are_charged_nothing_are_enrolled(tool, engine):
    """The engine's credit flag holds only the members charged a premium."""

    engine_cls, factory = engine
    engine_cls.values = {
        # Households 1 to 3 have a plan, charged for one member each.
        "person_receives_aca": lambda ids: ids.isin([10, 20, 30]),
        "is_aca_marketplace_enrollee": lambda ids: ids.isin([10, 11, 20, 30, 31, 41]),
        "is_aca_ptc_eligible_before_premium": lambda ids: ids.isin([10, 11, 20, 41]),
    }
    table = _run(tool, _tables(), factory, batch_households=2).set_index("person_id")
    # 21 is not enrolled, 31 fails the credit's conditions and 41's unit has no plan.
    assert table.index[table[tool.WITHOUT_PREMIUM]].tolist() == [11]
    assert table.index[table.person_receives_aca].tolist() == [10, 20, 30]

    # 11 in a tax unit of their own: a plan next door in the household is not theirs.
    apart = _tables()
    person = apart["person"]
    person.loc[person.person_id.eq(11), "person_tax_unit_id"] = 6
    apart["tax_unit"] = pd.DataFrame({"tax_unit_id": range(1, 7)})
    assert not _run(tool, apart, factory)[tool.WITHOUT_PREMIUM].any()


def test_full_price_plans_are_calculated_only_with_their_take_up_flag(tool, engine):
    engine_cls, factory = engine
    engine_cls.values = {
        "enrolls_in_aca_marketplace": lambda ids: ids >= 30,
        "is_aca_marketplace_enrollee": lambda ids: ids % 10 == 0,
    }
    without = _run(tool, _tables(), factory)
    assert tool.MARKETPLACE_COLUMN not in without
    flagged = _tables(**{tool.FULL_PRICE_FLAG: False})
    table = _run(tool, flagged, factory).set_index("person_id")
    enrolled = table.index[table[tool.MARKETPLACE_COLUMN]]
    assert enrolled.tolist() == [30, 40, 50]


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("ssi", np.nan, "missing or negative"),
        ("ssi", -1.0, "missing or negative"),
        ("medicare_enrolled", 0.5, "not true or false"),
    ],
)
def test_impossible_engine_values_are_refused(tool, engine, name, value, message):
    engine_cls, factory = engine
    engine_cls.values = {name: lambda ids: ids * 0 + value}
    with pytest.raises(ValueError, match=message):
        _run(tool, _tables(), factory)


def test_an_engine_that_loses_a_person_is_refused(tool):
    simulation = SimpleNamespace(calculate=lambda *_, **__: np.array([1, 2, 2]))
    for ids in ([1, 2, 3], [1, 2]):
        with pytest.raises(ValueError, match="not the batch's"):
            person = pd.DataFrame({"person_id": ids, "person_tax_unit_id": 1})
            tool.batch_values(simulation, person, 2024, full_price=False)


def test_a_batch_may_not_add_up_the_population(tool, engine):
    engine_cls, factory = engine
    engine_cls.computed = (AGGREGATE,)
    with pytest.raises(ValueError, match="hold for that batch only"):
        _run(tool, _tables(), factory, batch_households=2)
    assert len(_run(tool, _tables(), factory, batch_households=5)) == 10


@pytest.fixture
def command(tool, engine, tmp_path, monkeypatch):
    _engine_cls, factory = engine
    dataset = tmp_path / "x.h5"
    dataset.write_bytes(b"h5")
    measures = tool.measures
    monkeypatch.setattr(measures, "read_h5_tables", lambda _: (_tables(), 2024))
    monkeypatch.setattr(measures, "_package_version", lambda _: "2.145.3")
    monkeypatch.setitem(
        tool.calculated_coverage.__kwdefaults__, "engine_factory", factory
    )

    def run(version: str):
        arguments = ["--dataset", str(dataset), "--engine-version", version]
        monkeypatch.setattr("sys.argv", ["tool", *arguments, "--out", str(tmp_path)])
        tool.main()

    return run


def test_what_the_tool_writes_the_stage_reads(tool, engine, command, tmp_path):
    pytest.importorskip("pyarrow")
    engine[0].values = {"chip_enrolled": lambda ids: ids == 20}
    command("2.145.3")
    persons = pd.Series([51, 50, 41, 40, 31, 30, 21, 20, 11, 10])
    digest = tool.measures.sha256_file(tmp_path / "x.h5")
    table, receipt = stage.read_calculated_coverage(tmp_path, persons, digest)
    assert table.chip_enrolled.tolist() == [person == 20 for person in persons]
    assert receipt["policyengine_us"] == "2.145.3"
    # Household 2 weighs 2 million.
    assert receipt["millions_of_people"]["chip_enrolled"] == 2.0
    # The saved batches are gone once the whole table is there.
    assert {path.name for path in tmp_path.iterdir()} == {
        "x.h5",
        tool.TABLE_NAME,
        tool.RECEIPT_NAME,
    }


def test_saved_batches_belong_to_everything_their_values_depend_on(
    tool, tmp_path, monkeypatch
):
    measures = tool.measures
    versions = {"policyengine-us": "2.145.3", "policyengine-core": "3.36.1"}
    monkeypatch.setattr(measures, "_package_version", versions.get)
    names = [tool.run_folder("d" * 64, 5_000)]
    assert tool.run_folder("d" * 64, 5_000) == names[0]
    names += [tool.run_folder("e" * 64, 5_000), tool.run_folder("d" * 64, 1_000)]
    for package in versions:
        with monkeypatch.context() as patch:
            patch.setitem(versions, package, "9.9.9")
            names.append(tool.run_folder("d" * 64, 5_000))
    with monkeypatch.context() as patch:
        patch.setattr(measures, "US_RELEASE_SPM_SELECTION", {"geography_kind": "us"})
        names.append(tool.run_folder("d" * 64, 5_000))
    for module in (tool, measures):
        changed = tmp_path / f"{module.__name__}.py"
        changed.write_text("# changed")
        with monkeypatch.context() as patch:
            patch.setattr(module, "__file__", str(changed))
            names.append(tool.run_folder("d" * 64, 5_000))
    assert len(set(names)) == len(names) == 8


def test_one_run_at_a_time_uses_a_folder(tool, command, tmp_path):
    pytest.importorskip("pyarrow")
    with tool.only_run_in(tmp_path):
        with pytest.raises(ValueError, match="Another run is using"):
            command("2.145.3")
        assert [path.name for path in tmp_path.iterdir()] == ["x.h5"]
    command("2.145.3")
    assert (tmp_path / tool.RECEIPT_NAME).is_file()


def test_a_table_another_run_replaced_is_refused(tool, tmp_path, monkeypatch):
    """Two runs that share a folder never pass off one dataset's values as another's."""

    pytest.importorskip("pyarrow")
    mine, other = (
        pd.DataFrame({"person_id": [1, 2], **dict.fromkeys(tool.VARIABLES, value)})
        for value in (0.0, 1.0)
    )
    move = tool.os.replace

    def interrupted(source, target):
        move(source, target)
        if target.name == tool.TABLE_NAME:
            other.to_parquet(target, index=False)

    monkeypatch.setattr(tool.os, "replace", interrupted)
    receipt = {"dataset_sha256": "d" * 64, "period": 2024}
    tool.write_coverage(mine, receipt, tmp_path)
    with pytest.raises(ValueError, match="differs from its receipt"):
        stage.read_calculated_coverage(tmp_path, pd.Series([1, 2]), "d" * 64)
    monkeypatch.undo()
    tool.write_coverage(mine, receipt, tmp_path)
    table, _ = stage.read_calculated_coverage(tmp_path, pd.Series([1, 2]), "d" * 64)
    assert not table[list(tool.VARIABLES)].any(axis=None)


def test_the_tool_refuses_an_engine_the_build_was_not_calibrated_with(
    command, tmp_path, capsys
):
    with pytest.raises(SystemExit):
        command("2.239.23")
    assert "2.145.3 is installed, not 2.239.23" in capsys.readouterr().err
    assert [path.name for path in tmp_path.iterdir()] == ["x.h5"]

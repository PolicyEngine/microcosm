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
            tool.batch_values(simulation, np.array(ids), 2024, full_price=False)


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


def test_the_tool_refuses_an_engine_the_build_was_not_calibrated_with(
    command, tmp_path, capsys
):
    with pytest.raises(SystemExit):
        command("2.239.23")
    assert "2.145.3 is installed, not 2.239.23" in capsys.readouterr().err
    assert [path.name for path in tmp_path.iterdir()] == ["x.h5"]

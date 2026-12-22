"""The US release tool builds its frames without copying every table.

The dense calibration returns weights without a calibrated frame. Target
compilation, the target cache load, the base H5 loader, the ACA input step
and the Social Security and capital-gain-distribution repairs share each
unchanged column with their input instead of deep-copying every table, and
keep the weights, strata, mass log and metadata they kept before.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

from microcosm.build import worker_pool as worker_pool_module
from microcosm.calibrate import TargetSpec
from microcosm.calibrate.target_rows import target_rows_from_household_columns
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    MassChangeRecord,
    WeightKind,
)
from test_support.microcosm_build.us_batched_target_materialization import (
    _install_fake_engine,
    _load_builder_module,
    _materialize,
    _nested_frame,
)
from test_support.microcosm_build.us_pooled_target_compilation import (
    ENGINE_LOG,
    FAKE_OPTIONS,
    MEMORY_ONCE,
    POOLED_REFORMS,
    POOLED_TARGETS,
    fake_options,
    install_fake_engine_in_worker,
)

#: The environment variable the target compilation pool reads its worker count
#: from (``test_us_pooled_target_compilation.py`` uses the same name).
_POOL_WORKERS_VARIABLE = "MICROCOSM_TARGET_COMPILATION_WORKERS"
#: A free-memory reading far above any pool worker's planned peak.
_PLENTY_OF_FREE_MEMORY = 1024 * 2**30

# SHA-256 of each step's result frame (`_frame_content_sha256`) built from the
# fixtures below, recorded with the steps as they were on main at cdad674b5
# (merge of #1844), before they stopped copying every table.
_SOCIAL_SECURITY_REPAIR_SHA256 = (
    "10dc1f07da4527482d6909b5a53940109fa3543cc7d24d72158b95bd117d5cb6"
)
_CAPITAL_GAIN_DISTRIBUTION_REPAIR_SHA256 = (
    "0812581e9f65e68c424abcfa0664f762a39ef42a279094ee61c32efbc235763f"
)
# The ACA step's, recorded with the step as it was on main at 8796cfaa8 (merge
# of #2027), which declares the unsubsidized take-up and price-response output
# columns and still copies every table.
_ACA_SOURCE_OUTPUTS_SHA256 = (
    "0f0b4486201e8d31a2672169d7233c80cd56d18ff929781e0a8db85cf5725df9"
)
# The target cache load's, recorded with main at 4df774256 (merge of #1942),
# whose cache file holds target rows and builds the hit's frame from the
# staged frame with the Frame constructor.
_TARGET_CACHE_LOAD_SHA256 = (
    "5a68f2e762fc823eba0d9c2556562fccf33b5f0bca116ef10e6f2e8dd441b42f"
)
_LOADED_BASE_SHA256 = "dc578f8f54763f7182bd526e97341cb0f8140f4ba9d68f8df5b1ed31ff62c88e"

#: The columns of the shared ``_nested_frame`` that the hashes above were
#: recorded with. Other tests add columns to that frame for their own needs;
#: the steps hashed here are given only these, so such a column does not
#: change a hash.
_RECORDED_NESTED_COLUMNS = {
    "person": [
        "person_id",
        "person_household_id",
        "person_tax_unit_id",
        "person_spm_unit_id",
        "person_family_id",
        "person_marital_unit_id",
    ],
    "household": [
        "household_id",
        "state_fips",
        "congressional_district_geoid",
        "household_input",
    ],
    "tax_unit": ["tax_unit_id"],
    "spm_unit": ["spm_unit_id"],
    "family": ["family_id"],
    "marital_unit": ["marital_unit_id"],
}


@pytest.fixture(scope="module")
def builder():
    return _load_builder_module()


def _columns_in_other_memory(result: pd.DataFrame, source: pd.DataFrame) -> list[str]:
    """The NumPy-backed columns of ``source`` that ``result`` holds in other memory."""

    return [
        column
        for column in source.columns
        if isinstance(source[column].dtype, np.dtype)
        and not np.shares_memory(result[column].to_numpy(), source[column].to_numpy())
    ]


def _frame_content_sha256(frame: Frame) -> str:
    """SHA-256 of a frame's tables, weights, strata, mass log and metadata keys.

    Each table contributes its name, column names, dtypes, index and values,
    so the digest moves with any change to what a later step reads.
    """

    digest = hashlib.sha256()
    for name in frame.entities:
        table = frame.table(name)
        header = (name, list(table.columns), [str(dtype) for dtype in table.dtypes])
        digest.update(repr(header).encode())
        digest.update(
            pd.util.hash_pandas_object(table, index=True).to_numpy().tobytes()
        )
    for entity in frame.weighted_entities:
        weights = frame.weights_for(entity)
        digest.update(repr((entity, weights.kind.value)).encode())
        digest.update(np.ascontiguousarray(weights.values).tobytes())
    digest.update(
        pd.util.hash_pandas_object(frame.strata, index=True).to_numpy().tobytes()
    )
    digest.update(repr(frame.mass_log).encode())
    digest.update(repr(sorted(frame.metadata)).encode())
    return digest.hexdigest()


def _frame_with_receipts(
    *,
    person_columns: dict[str, list[float]] | None = None,
    tax_unit_columns: dict[str, list[object]] | None = None,
    every_nested_column: bool = False,
) -> Frame:
    """The nested US fixture with extra columns, a mass-log entry and metadata.

    It has the fixture columns the hashes were recorded with, or every column
    of the fixture with ``every_nested_column``, as target compilation needs.
    """

    nested = _nested_frame()
    tables = {
        entity: (
            nested.table(entity)
            if every_nested_column
            else nested.table(entity)[_RECORDED_NESTED_COLUMNS[entity]]
        ).copy()
        for entity in nested.entities
    }
    for column, values in (person_columns or {}).items():
        tables["person"][column] = values
    for column, values in (tax_unit_columns or {}).items():
        tables["tax_unit"][column] = values
    return Frame(
        tables,
        US_SCHEMA,
        {"household": nested.weights_for("household")},
        mass_log=(
            MassChangeRecord(
                entity="household",
                old_total=12.0,
                new_total=15.0,
                declared_factor=None,
                reason="fixture mass repair before the release steps",
            ),
        ),
        metadata={"fixture_receipt": {"step": "base_load"}},
    )


def _assert_other_tables_are_shared(result: Frame, source: Frame, changed: str) -> None:
    unchanged_entities = [entity for entity in source.entities if entity != changed]
    assert {
        entity: _columns_in_other_memory(result.table(entity), source.table(entity))
        for entity in unchanged_entities
    } == {entity: [] for entity in unchanged_entities}


# ---------------------------------------------------------------------------
# Dense calibration
# ---------------------------------------------------------------------------


def test_dense_calibration_asks_for_weights_without_a_calibrated_frame(
    builder,
) -> None:
    tree = ast.parse(inspect.getsource(builder._main))
    dense_branches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and isinstance(node.test, ast.Attribute)
        and isinstance(node.test.value, ast.Name)
        and node.test.value.id == "args"
        and node.test.attr == "dense_default_dataset"
    ]
    assert len(dense_branches) == 1
    calibrate_calls = [
        node
        for statement in dense_branches[0].body
        for node in ast.walk(statement)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "calibrate"
    ]
    assert len(calibrate_calls) == 1
    return_frame = {
        keyword.arg: keyword.value for keyword in calibrate_calls[0].keywords
    }.get("return_frame")
    assert isinstance(return_frame, ast.Constant) and return_frame.value is False


# ---------------------------------------------------------------------------
# Target compilation and the target cache load
# ---------------------------------------------------------------------------


def test_target_compilation_shares_the_base_tables(builder, monkeypatch) -> None:
    base_frame = _frame_with_receipts(every_nested_column=True)
    base_tables = {
        entity: base_frame.table(entity).copy() for entity in base_frame.entities
    }

    target_frame, target_rows, _registry, compilation, _ledger = _materialize(
        builder, monkeypatch, base_frame, None
    )

    assert compilation["dropped_target_names"] == []
    assert "income_tax" in target_rows.row_names
    _assert_target_frame_shares_the_base_tables(target_frame, base_frame, base_tables)


def test_pooled_target_compilation_shares_the_base_tables(
    builder, monkeypatch, tmp_path
) -> None:
    """The worker-pool branch builds its target frame as the serial loop does."""

    for name in (FAKE_OPTIONS, ENGINE_LOG, MEMORY_ONCE, _POOL_WORKERS_VARIABLE):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(FAKE_OPTIONS, "{}")
    # The pool reads this machine's free memory before each unit and worker
    # start, through psutil, which the engine-free tests do not install
    # (test_us_pooled_target_compilation.py replaces the reading the same
    # way). A reading far above any worker's peak holds nothing.
    monkeypatch.setattr(
        worker_pool_module, "_free_memory_bytes", lambda: _PLENTY_OF_FREE_MEMORY
    )
    _install_fake_engine(
        builder, monkeypatch, reform_specs=POOLED_REFORMS, **fake_options()
    )
    monkeypatch.setattr(builder, "REFORM_UNIT_BATCHES", 2)
    pooling = builder._TargetCompilationPooling(
        tmp_path / builder.US_TARGET_COMPILATION_BATCH_DIRECTORY,
        environment={_POOL_WORKERS_VARIABLE: "1"},
        worker_setup=install_fake_engine_in_worker,
    )
    base_frame = _frame_with_receipts(every_nested_column=True)
    base_tables = {
        entity: base_frame.table(entity).copy() for entity in base_frame.entities
    }

    target_frame, target_rows, _registry, compilation = (
        builder._materialize_target_frame_and_rows(
            base_frame,
            POOLED_TARGETS,
            maximum_microsim_batch_size=1,
            target_compilation_workers=pooling,
        )
    )

    # The units ran in the pool, not in the serial loop.
    assert compilation["target_compilation_workers"]["units"] is not None
    assert compilation["dropped_target_names"] == []
    assert "income_tax" in target_rows.row_names
    _assert_target_frame_shares_the_base_tables(target_frame, base_frame, base_tables)


def _assert_target_frame_shares_the_base_tables(
    target_frame: Frame,
    base_frame: Frame,
    base_tables: dict[str, pd.DataFrame],
) -> None:
    """The target frame holds the base frame's tables, sharing every column.

    ``base_tables`` are copies of the base frame's tables taken before target
    compilation ran.
    """

    assert target_frame.entities == base_frame.entities
    assert {
        entity: _columns_in_other_memory(
            target_frame.table(entity), base_frame.table(entity)
        )
        for entity in base_frame.entities
    } == {entity: [] for entity in base_frame.entities}
    for entity, base_table in base_tables.items():
        # The target values are rows, not columns, so each target table has
        # the base table's columns and values, and the base frame's own
        # tables are left as they were.
        pd.testing.assert_frame_equal(target_frame.table(entity), base_table)
        pd.testing.assert_frame_equal(base_frame.table(entity), base_table)
        assert target_frame._tables[entity] is not base_frame._tables[entity]
    # As before: the household weights and the strata, no mass log and no
    # metadata.
    assert target_frame.weighted_entities == ("household",)
    assert target_frame.weights_for("household") is base_frame.weights_for("household")
    pd.testing.assert_series_equal(target_frame.strata, base_frame.strata)
    assert target_frame.mass_log == ()
    assert dict(target_frame.metadata) == {}


def _target_cache_identity(builder) -> dict[str, object]:
    return builder._target_frame_checkpoint_identity(
        base_dataset_sha256="base-sha",
        policyengine_us_version="1.2.3",
        seed=0,
        target_period=builder.PERIOD,
        target_registry_version="registry-sha",
        weeks_unemployed_source_sha256="weeks-source-sha",
        congressional_district_vintage_crosswalk_sha256="crosswalk-sha",
        ssi_take_up_assignment_sha256="ssi-flags-sha",
        selection_identities_sha256=None,
        staged_frame_sha256="staged-frame-sha",
    )


# A hit refuses a target whose filter is a stored row, so this one has none.
_MOCK_TARGET = TargetSpec(
    name="mock.measure",
    entity="household",
    measure="mock_measure",
    value=1500.0,
    source="Mock source",
)


def _load_target_cache(builder, tmp_path: Path, staged_frame: Frame) -> Frame:
    """Write a target cache file for ``staged_frame`` and read it back (a hit)."""

    identity = _target_cache_identity(builder)
    path = tmp_path / "target_frame_checkpoint.h5"
    household_with_target_column = staged_frame.table("household").copy()
    household_with_target_column["mock_measure"] = np.asarray([1.5, 2.5, 0.0, 4.0, 3.0])
    builder._write_target_frame_checkpoint(
        path,
        rows=target_rows_from_household_columns(
            household_with_target_column, ("mock_measure",)
        ),
        household_weights=staged_frame.weights_for("household"),
        identity=identity,
        compilation={"declared_targets": 1},
        build_commit="fixture-commit",
    )
    loaded = builder._read_target_frame_checkpoint(
        path,
        base_frame=staged_frame,
        identity=identity,
        target_specs=(_MOCK_TARGET,),
    )
    assert loaded is not None
    return loaded[0]


def test_target_cache_load_shares_the_staged_tables(builder, tmp_path) -> None:
    staged_frame = _frame_with_receipts()
    staged_before = {
        entity: staged_frame.table(entity).copy(deep=True)
        for entity in staged_frame.entities
    }

    loaded_frame = _load_target_cache(builder, tmp_path, staged_frame)

    assert {
        entity: _columns_in_other_memory(
            loaded_frame.table(entity), staged_frame.table(entity)
        )
        for entity in staged_frame.entities
    } == {entity: [] for entity in staged_frame.entities}
    # Each frame holds its own DataFrame objects, so a pandas write to one
    # does not reach the other, and the staged frame is left as it was.
    for entity in staged_frame.entities:
        assert loaded_frame._tables[entity] is not staged_frame._tables[entity]
        pd.testing.assert_frame_equal(staged_frame.table(entity), staged_before[entity])
    # As before: the household weights and the strata, no mass log and no
    # metadata.
    assert loaded_frame.weighted_entities == ("household",)
    pd.testing.assert_series_equal(loaded_frame.strata, staged_frame.strata)
    assert loaded_frame.mass_log == ()
    assert dict(loaded_frame.metadata) == {}


def test_target_cache_load_gives_the_frame_main_gave(builder, tmp_path) -> None:
    loaded_frame = _load_target_cache(builder, tmp_path, _frame_with_receipts())

    assert _frame_content_sha256(loaded_frame) == _TARGET_CACHE_LOAD_SHA256


# ---------------------------------------------------------------------------
# The base H5 loader
# ---------------------------------------------------------------------------


def _write_base_h5(path: Path, h5_format: str) -> None:
    """A two-household US H5 in the layout ``USSingleYearDataset`` reads.

    ``h5_format`` is pandas' HDF format. US base H5s are written in
    ``"table"`` format with data columns, which pandas reads back as views
    into one record array per table; ``"fixed"`` gives one array per block.
    """

    tables = {
        "person": pd.DataFrame(
            {
                "person_id": np.asarray([1, 2, 3], dtype="int64"),
                "person_household_id": np.asarray([1, 1, 2], dtype="int64"),
                "person_tax_unit_id": np.asarray([10, 10, 20], dtype="int64"),
                "person_spm_unit_id": np.asarray([100, 100, 200], dtype="int64"),
                "person_family_id": np.asarray([1000, 1000, 2000], dtype="int64"),
                "person_marital_unit_id": np.asarray(
                    [10000, 10000, 20000], dtype="int64"
                ),
                "age": np.asarray([41.0, 39.0, 67.0]),
                "employment_income_before_lsr": np.asarray([50_000.0, 20_000.0, 0.0]),
            }
        ),
        "household": pd.DataFrame(
            {
                "household_id": np.asarray([1, 2], dtype="int64"),
                "household_weight": np.asarray([1_250.5, 830.25]),
                "state_fips": np.asarray([6, 36], dtype="int64"),
            }
        ),
        "tax_unit": pd.DataFrame({"tax_unit_id": np.asarray([10, 20], dtype="int64")}),
        "spm_unit": pd.DataFrame(
            {"spm_unit_id": np.asarray([100, 200], dtype="int64")}
        ),
        "family": pd.DataFrame({"family_id": np.asarray([1000, 2000], dtype="int64")}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": np.asarray([10000, 20000], dtype="int64")}
        ),
    }
    with pd.HDFStore(path, mode="w") as store:
        for name, table in tables.items():
            if h5_format == "table":
                store.put(name, table, format="table", data_columns=True)
            else:
                store.put(name, table, format="fixed")


def _install_recording_dataset_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> list[object]:
    """Stand in for ``policyengine_us.data.USSingleYearDataset``.

    Like the real class, it reads each table from the H5 into a new
    DataFrame that only the dataset object holds. Each dataset it makes is
    appended to the returned list.
    """

    datasets: list[object] = []

    class RecordingDataset:
        def __init__(self, file_path: str) -> None:
            with pd.HDFStore(file_path, mode="r") as store:
                self.person = store["person"]
                self.household = store["household"]
                self.tax_unit = store["tax_unit"]
                self.spm_unit = store["spm_unit"]
                self.family = store["family"]
                self.marital_unit = store["marital_unit"]
            datasets.append(self)

    package = ModuleType("policyengine_us")
    data_module = ModuleType("policyengine_us.data")
    data_module.USSingleYearDataset = RecordingDataset
    package.data = data_module
    monkeypatch.setitem(sys.modules, "policyengine_us", package)
    monkeypatch.setitem(sys.modules, "policyengine_us.data", data_module)
    return datasets


@pytest.mark.parametrize("h5_format", ["fixed", "table"])
def test_base_h5_loader_takes_the_tables_it_reads_without_copying(
    builder, monkeypatch, tmp_path, h5_format
) -> None:
    base_h5 = tmp_path / "base.h5"
    _write_base_h5(base_h5, h5_format)
    datasets = _install_recording_dataset_reader(monkeypatch)

    frame = builder._load_frame(base_h5)

    (dataset,) = datasets
    read_tables = {entity: getattr(dataset, entity) for entity in frame.entities}
    group_entities = [entity for entity in frame.entities if entity != "household"]
    assert {
        entity: _columns_in_other_memory(frame.table(entity), read_tables[entity])
        for entity in group_entities
    } == {entity: [] for entity in group_entities}
    household = frame.table("household")
    assert list(household.columns) == ["household_id", "state_fips"]
    assert np.shares_memory(
        household["household_id"].to_numpy(),
        read_tables["household"]["household_id"].to_numpy(),
    )
    np.testing.assert_array_equal(
        frame.weights_for("household").values, [1_250.5, 830.25]
    )
    assert frame.weights_for("household").kind is WeightKind.CALIBRATED


@pytest.mark.parametrize("h5_format", ["fixed", "table"])
def test_base_h5_loader_gives_the_frame_main_gave(
    builder, monkeypatch, tmp_path, h5_format
) -> None:
    base_h5 = tmp_path / "base.h5"
    _write_base_h5(base_h5, h5_format)
    _install_recording_dataset_reader(monkeypatch)

    frame = builder._load_frame(base_h5)

    assert _frame_content_sha256(frame) == _LOADED_BASE_SHA256


# ---------------------------------------------------------------------------
# The Social Security and capital-gain-distribution repairs
# ---------------------------------------------------------------------------


_SOCIAL_SECURITY_COLUMN_VALUES = {
    "social_security_retirement": [1.0, 0, 2, 0, 3, 0, 1, 0, 2, 0, 1],
    "social_security_disability": [0.0, 3, 0, 1, 0, 2, 0, 1, 0, 2, 0],
    "social_security_dependents": [2.0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0],
    "social_security_survivors": [0.0, 1, 2, 0, 0, 1, 0, 2, 0, 0, 1],
}
_SOCIAL_SECURITY_TARGETS = {
    "ssa_retirement_total": 10_000.0,
    "ssa_disability_total": 8_000.0,
    "ssa_dependents_total": 6_000.0,
    "ssa_survivors_total": 12_000.0,
}


def _social_security_repair(builder) -> tuple[Frame, Frame, pd.DataFrame]:
    frame = _frame_with_receipts(
        person_columns={
            "employment_income": [float(index) for index in range(11)],
            **_SOCIAL_SECURITY_COLUMN_VALUES,
        }
    )
    person_before = frame.table("person").copy(deep=True)
    specs = tuple(
        TargetSpec(
            name=f"ssa.{role}",
            entity="household",
            value=value,
            measure="unused",
            period=builder.PERIOD,
            source="SSA",
            metadata={"target_role": role},
        )
        for role, value in _SOCIAL_SECURITY_TARGETS.items()
    )
    repaired, repair = builder._with_social_security_component_value_repair(
        frame, specs
    )
    assert repair["applied"]
    return frame, repaired, person_before


def test_social_security_repair_shares_the_columns_it_leaves_alone(builder) -> None:
    frame, repaired, person_before = _social_security_repair(builder)

    _assert_other_tables_are_shared(repaired, frame, "person")
    assert _columns_in_other_memory(
        repaired.table("person"), frame.table("person")
    ) == list(_SOCIAL_SECURITY_COLUMN_VALUES)
    pd.testing.assert_frame_equal(frame.table("person"), person_before)
    # As before: the input's weights, strata and mass log, and no metadata.
    assert repaired.weights_for("household") is frame.weights_for("household")
    pd.testing.assert_series_equal(repaired.strata, frame.strata)
    assert repaired.mass_log == frame.mass_log
    assert dict(repaired.metadata) == {}


def test_social_security_repair_gives_the_frame_main_gave(builder) -> None:
    _frame, repaired, _person_before = _social_security_repair(builder)

    assert _frame_content_sha256(repaired) == _SOCIAL_SECURITY_REPAIR_SHA256


def _capital_gain_distribution_repair(builder) -> tuple[Frame, Frame, pd.DataFrame]:
    frame = _frame_with_receipts(
        person_columns={
            "employment_income": [float(index) for index in range(11)],
            "non_sch_d_capital_gains": [100.0, 0, 300, 0, 50, 0, 0, 20, 0, 0, 10],
        }
    )
    person_before = frame.table("person").copy(deep=True)
    spec = TargetSpec(
        name="irs_soi.ty2023.table_1_4.all.capital_gain_distributions_amount",
        entity="household",
        value=500.0,
        measure="unused",
        period=builder.PERIOD,
        source="IRS SOI",
        metadata={"source_measure_id": "payment_amount", "aged_to": "2024"},
    )
    repaired, repair = builder._with_non_sch_d_cgd_value_repair(frame, (spec,))
    assert repair["applied"]
    return frame, repaired, person_before


def test_capital_gain_distribution_repair_shares_the_columns_it_leaves_alone(
    builder,
) -> None:
    frame, repaired, person_before = _capital_gain_distribution_repair(builder)

    _assert_other_tables_are_shared(repaired, frame, "person")
    assert _columns_in_other_memory(
        repaired.table("person"), frame.table("person")
    ) == ["non_sch_d_capital_gains"]
    pd.testing.assert_frame_equal(frame.table("person"), person_before)
    assert repaired.weights_for("household") is frame.weights_for("household")
    pd.testing.assert_series_equal(repaired.strata, frame.strata)
    assert repaired.mass_log == frame.mass_log
    assert dict(repaired.metadata) == {}


def test_capital_gain_distribution_repair_gives_the_frame_main_gave(builder) -> None:
    _frame, repaired, _person_before = _capital_gain_distribution_repair(builder)

    assert _frame_content_sha256(repaired) == _CAPITAL_GAIN_DISTRIBUTION_REPAIR_SHA256


# ---------------------------------------------------------------------------
# The ACA input step
# ---------------------------------------------------------------------------


def _aca_source_outputs(builder, monkeypatch) -> tuple[Frame, Frame, pd.DataFrame]:
    """Run the ACA step with its source tables and source runtime stood in for.

    The stand-in runtime returns the tax units in reverse order, so the step's
    alignment on ``tax_unit_id`` is exercised, and returns every output column
    the step declares: the two the input frame has, and the unsubsidized
    take-up and price-response columns it adds.
    """

    tax_unit_ids = _nested_frame().table("tax_unit")["tax_unit_id"].to_numpy()
    frame = _frame_with_receipts(
        tax_unit_columns={
            "takes_up_aca_if_eligible": [False] * len(tax_unit_ids),
            "stable_tax_unit_draw": np.linspace(0.1, 0.8, len(tax_unit_ids)),
            "selected_marketplace_plan_benchmark_ratio": [1.0] * len(tax_unit_ids),
        }
    )
    tax_unit_before = frame.table("tax_unit").copy(deep=True)
    monkeypatch.setattr(
        builder,
        "_aca_source_target_tables",
        lambda target_specs: {
            builder.US_ACA_APTC_TARGET_TABLE: pd.DataFrame(
                {"state_fips": ["06"], "target": [3.0]}
            ),
            builder.US_ACA_UNSUBSIDIZED_TARGET_TABLE: pd.DataFrame(
                {"state_fips": ["06"], "target": [1.0]}
            ),
        },
    )

    def stand_in_tax_unit_table(
        frame,
        target_tables,
        *,
        simulation,
        maximum_microsim_batch_size,
        input_run_workers,
    ):
        return frame.table("tax_unit")

    monkeypatch.setattr(builder, "_aca_source_tax_unit_table", stand_in_tax_unit_table)
    monkeypatch.setattr(
        builder, "_aca_source_person_table", lambda frame: frame.table("person")
    )
    reversed_ids = tax_unit_ids[::-1]

    def stand_in_run_source_stage(
        stage, *, tables, operation_handlers, config, stop_after
    ):
        return pd.DataFrame(
            {
                "tax_unit_id": reversed_ids,
                "takes_up_aca_if_eligible": reversed_ids % 20 == 0,
                "selected_marketplace_plan_benchmark_ratio": (
                    1.0 + (reversed_ids % 7) / 10.0
                ),
                "takes_up_unsubsidized_aca_marketplace": reversed_ids % 3 == 0,
                "aca_take_up_draw": (reversed_ids % 11) / 11.0,
                "aca_take_up_reference_probability": (0.05 + (reversed_ids % 5) / 10.0),
                "aca_take_up_reference_net_premium_share": (
                    0.2 + (reversed_ids % 4) / 10.0
                ),
                "aca_take_up_reference_coshare": 0.1 + (reversed_ids % 3) / 10.0,
            }
        )

    monkeypatch.setattr(builder, "run_source_stage", stand_in_run_source_stage)

    refreshed = builder._with_aca_marketplace_source_outputs(frame, (), seed=42)
    return frame, refreshed, tax_unit_before


def test_aca_step_shares_the_columns_it_leaves_alone(builder, monkeypatch) -> None:
    frame, refreshed, tax_unit_before = _aca_source_outputs(builder, monkeypatch)

    _assert_other_tables_are_shared(refreshed, frame, "tax_unit")
    assert _columns_in_other_memory(
        refreshed.table("tax_unit"), frame.table("tax_unit")
    ) == ["takes_up_aca_if_eligible", "selected_marketplace_plan_benchmark_ratio"]
    pd.testing.assert_frame_equal(frame.table("tax_unit"), tax_unit_before)
    # As before: the input's weights and strata, no mass log and no metadata.
    assert refreshed.weights_for("household") is frame.weights_for("household")
    pd.testing.assert_series_equal(refreshed.strata, frame.strata)
    assert refreshed.mass_log == ()
    assert dict(refreshed.metadata) == {}


def test_aca_step_gives_the_frame_main_gave(builder, monkeypatch) -> None:
    _frame, refreshed, _tax_unit_before = _aca_source_outputs(builder, monkeypatch)

    assert _frame_content_sha256(refreshed) == _ACA_SOURCE_OUTPUTS_SHA256

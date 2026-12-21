"""Frame carrier foundations for the #612 swap.

Three acceptance facts, each load-bearing for the carrier migration:
construction and the UK residue validation; the new writer/loader pair
round-tripping payload and provenance; and payload **stability across
write -> load -> write generations** — the shadow writer is deleted, so
old-vs-new identity is no longer provable in CI and was settled instead by
the credentialed acceptance run recorded on #612 (loader->writer round trip
of the certified candidate, compared with tools/compare_uk_h5_payload.py).
The SPI replacement test is the CI-side kill-shot for the riskiest unknown:
whether the mid-pipeline tables (cloned households, rebuilt ids) satisfy
Frame's sorted-group-id and bidirectional-membership invariants.
"""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.national_frame import (
    UK_ENERGY_PRICE_BASIS,
    UK_ENERGY_PRICE_BASIS_ATTR,
    UK_NATIONAL_SCHEMA,
    UKNationalStage,
    _read_uk_national_tables,
    load_uk_national_frame,
    uk_household_mass_conservation_receipt,
    uk_household_weight_kind,
    uk_national_frame,
    uk_savings_income_projection,
    uk_time_period,
    validate_uk_national_frame,
    write_uk_national_frame,
)
from microcosm.build.uk_runtime.rowwise_dataset import (
    read_uk_single_year_weight_metadata,
)
from microcosm.build.uk_runtime.spi_support import (
    create_uk_spi_support_tables,
    replace_uk_spi_support_tables,
)
from microcosm.frame import (
    CONSERVE_MASS,
    Frame,
    MassChange,
    MassChangeRecord,
    WeightKind,
    Weights,
)
from microcosm.frame.adapters.policyengine_uk import (
    UK_DEFAULT_SAVINGS_INCOME_PROJECTION,
    UK_SAVINGS_INCOME_PROJECTION,
    UK_SAVINGS_INCOME_PROJECTION_ATTR,
)
from test_support.microcosm_build.frame_contents import (
    frame_constructor_calls,
    frame_contents_sha256,
    number_columns_not_in_one_piece,
)
from test_support.microcosm_frame.table_layouts import block_layout, shares_memory


def person_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_benunit_id": np.asarray([101, 201, 201, 301], dtype="int64"),
            "person_household_id": np.asarray([11, 12, 12, 13], dtype="int64"),
            "employment_income": [1000.0, 2000.0, 3000.0, 4000.0],
        }
    )


def benunit_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "benunit_id": np.asarray([101, 201, 301], dtype="int64"),
            "would_claim_uc": [True, False, False],
        }
    )


def household_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "household_id": np.asarray([11, 12, 13], dtype="int64"),
            "household_weight": [10.0, 20.0, 30.0],
            "region": ["LONDON", "WALES", "SCOTLAND"],
        }
    )


def _mass_log(total: float) -> tuple[MassChangeRecord, ...]:
    return (
        MassChangeRecord(
            entity="household",
            old_total=total,
            new_total=total,
            declared_factor=1.0,
            reason="Toy reviewed record.",
        ),
    )


def _frame(**overrides) -> Frame:
    arguments: dict = {
        "person": person_frame(),
        "benunit": benunit_frame(),
        "household": household_frame(),
        "time_period": "2023",
        "weight_kind": WeightKind.DESIGN,
        "mass_log": _mass_log(60.0),
    }
    arguments.update(overrides)
    return uk_national_frame(**arguments)


def test_construction_accessors_and_residue_validation() -> None:
    frame = _frame()

    assert tuple(frame.entities) == UK_NATIONAL_SCHEMA.entities
    assert uk_time_period(frame) == "2023"
    assert uk_household_weight_kind(frame) is WeightKind.DESIGN
    assert frame.mass_log == _mass_log(60.0)
    np.testing.assert_array_equal(
        frame.weights_for("household").values, np.array([10.0, 20.0, 30.0])
    )
    assert "household_weight" not in frame.table("household")
    validate_uk_national_frame(frame)


def _tables_of_every_kind_of_column() -> dict[str, pd.DataFrame]:
    """The toy tables with more columns. The household weight is the second of
    four float columns, which share one pandas block: without it, the other
    three are not evenly spaced, and ``DataFrame.drop`` would copy them."""

    person = person_frame().assign(
        age=np.asarray([40, 38, 9, 71], dtype="int64"),
        hours_worked=np.asarray([37.5, 20.0, 0.0, 0.0], dtype="float32"),
        is_student=[False, False, True, False],
        savings=pd.array([10, None, 30, 40], dtype="Int64"),
        has_pension=pd.array([True, None, False, True], dtype="boolean"),
        sex=pd.Categorical(["F", "M", "F", "M"]),
        occupation=pd.array(
            ["a", "b", None, "d"], dtype=pd.StringDtype("python", pd.NA)
        ),
    )
    benunit = benunit_frame().assign(rent=[100.0, 0.0, 250.0])
    household = pd.DataFrame(
        {
            "household_id": np.asarray([11, 12, 13], dtype="int64"),
            "main_residence_value": [1.5, 2.5, 3.5],
            "household_weight": [10.0, 20.0, 30.0],
            "savings_balance": [4.5, 5.5, 6.5],
            "council_tax": [900.0, 1100.0, 1300.0],
            "region": pd.array(
                ["LONDON", "WALES", "SCOTLAND"], dtype=pd.StringDtype("python", pd.NA)
            ),
        }
    )
    return {"person": person, "benunit": benunit, "household": household}


def _frame_built_by_the_constructor(frame: Frame, tables) -> Frame:
    """``frame`` as ``Frame(...)``, which copies every table, builds it from
    the tables it was given."""

    return Frame(
        {
            **tables,
            "household": tables["household"].drop(
                columns=["household_weight"], errors="ignore"
            ),
        },
        UK_NATIONAL_SCHEMA,
        {"household": frame.weights_for("household")},
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


@pytest.mark.parametrize("typed_weights", [False, True])
def test_the_frame_shares_every_column_it_is_given(monkeypatch, typed_weights) -> None:
    """No table is copied: each column the frame keeps lies in the memory the
    caller's table holds it in, the household table's too, whose weight column
    the frame drops from the middle of a block of floats. The frame holds what
    the constructor, which copies, builds."""

    tables = _tables_of_every_kind_of_column()
    weights = {"household_weights": [10.0, 20.0, 30.0]} if typed_weights else {}
    constructor_calls = frame_constructor_calls(monkeypatch)

    frame = _frame(**tables, **weights)

    assert constructor_calls == []
    for entity, table in tables.items():
        kept = frame.table(entity)
        assert shares_memory(kept, table) == list(kept.columns), entity
    assert "household_weight" in tables["household"]
    assert "household_weight" not in frame.table("household")
    assert frame_contents_sha256(frame) == frame_contents_sha256(
        _frame_built_by_the_constructor(frame, tables)
    )


def test_a_pandas_write_to_a_given_table_leaves_the_frame_unchanged() -> None:
    tables = _tables_of_every_kind_of_column()
    frame = _frame(**tables)
    contents = frame_contents_sha256(frame)

    tables["person"].loc[0, "employment_income"] = -1.0
    tables["person"]["age"] = 0
    tables["household"].loc[:, "savings_balance"] = 0.0
    del tables["benunit"]["rent"]

    assert frame_contents_sha256(frame) == contents


def test_the_mass_receipt_is_the_record_with_weights_appends() -> None:
    """One place builds the entry for household weights that pass through
    unchanged: the receipt is the record ``with_weights`` appends for the same
    weights, and a blank reason is refused as ``with_weights`` refuses it."""

    reason = "Toy stage: household weights pass through unchanged."
    frame = _frame(household_weights=[0.1, 0.2, 0.7])

    receipt = uk_household_mass_conservation_receipt(frame, reason)

    unchanged = frame.weights_for("household")
    appended = frame.with_weights(
        "household", unchanged, mass=MassChange(factor=1.0, reason=reason)
    ).mass_log[-1]
    assert receipt == appended
    assert receipt == MassChangeRecord(
        entity="household",
        old_total=unchanged.total,
        new_total=unchanged.total,
        declared_factor=1.0,
        reason=reason,
    )
    with pytest.raises(ValueError, match="non-empty justification"):
        uk_household_mass_conservation_receipt(frame, " ")


def test_national_stage_runs_frame_transform() -> None:
    frame = _frame()
    stage = UKNationalStage("identity", lambda candidate: candidate)

    assert stage.run(frame) is frame


def test_national_stage_requires_named_callable_frame_transform() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        UKNationalStage("", lambda candidate: candidate)
    with pytest.raises(TypeError, match="callable"):
        UKNationalStage("bad", "not-callable")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="must return a microcosm Frame"):
        UKNationalStage("bad-output", lambda candidate: object()).run(_frame())


def test_construction_requires_the_exported_weight_column() -> None:
    with pytest.raises(ValueError, match="household_weight"):
        _frame(household=household_frame().drop(columns=["household_weight"]))


def test_construction_enforces_frame_linkage_invariants() -> None:
    unsorted = household_frame().iloc[[2, 0, 1]].reset_index(drop=True)
    with pytest.raises(ValueError):
        _frame(household=unsorted)

    orphaned = pd.concat(
        [
            benunit_frame(),
            pd.DataFrame({"benunit_id": [901], "would_claim_uc": [False]}),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError):
        _frame(benunit=orphaned)


def test_validate_rejects_exported_weight_column_on_the_carrier() -> None:
    # Only reachable by direct Frame construction; the canonical constructor
    # consumes household_weight into the typed vector and strips the column.
    frame = Frame(
        tables={
            "person": person_frame(),
            "benunit": benunit_frame(),
            "household": household_frame(),
        },
        schema=UK_NATIONAL_SCHEMA,
        weights={
            "household": Weights(
                values=np.array([1.0, 2.0, 3.0]), kind=WeightKind.DESIGN
            )
        },
        metadata={"time_period": "2023"},
    )
    with pytest.raises(ValueError, match="must not persist exported weight"):
        validate_uk_national_frame(frame)


def test_validate_rejects_mass_log_total_disagreement() -> None:
    frame = _frame(
        mass_log=(
            MassChangeRecord(
                entity="household",
                old_total=60.0,
                new_total=999.0,
                declared_factor=None,
                reason="Disagreeing record.",
            ),
        )
    )
    with pytest.raises(ValueError, match="MassChangeRecord"):
        validate_uk_national_frame(frame)


def _set_stored_column(table_name: str, column: str, value: object):
    """A write of ``value`` into ``column`` of a table the frame stores."""

    def corrupt(stored: dict) -> None:
        # Through a name, which pandas does not mistake for a write into a
        # temporary copy.
        table = stored[table_name]
        table[column] = value

    return corrupt


@pytest.mark.parametrize(
    "corrupt",
    [
        _set_stored_column("person", "person_household_id", 999),
        lambda stored: stored["person"].loc.__setitem__((0, "person_id"), 2),
        lambda stored: stored["benunit"].loc.__setitem__((0, "benunit_id"), 201),
        lambda stored: stored["household"].sort_values(
            "household_id", ascending=False, inplace=True, ignore_index=True
        ),
        _set_stored_column("person", "region", "LONDON"),
        lambda stored: stored["person"].drop(
            columns=["person_benunit_id"], inplace=True
        ),
    ],
    ids=[
        "dangling_household_membership",
        "duplicate_person_id",
        "duplicate_benunit_id",
        "unsorted_household_ids",
        "cross_entity_column_collision",
        "missing_membership_column",
    ],
)
def test_validate_fails_closed_on_post_construction_corruption(corrupt) -> None:
    """A write into the tables a frame stores, which only a private attribute
    reaches, must be caught at the next seam, exactly as the retired
    shadow-carrier validator caught it — never validated through and
    shipped."""

    frame = _frame()
    corrupt(frame._tables)
    with pytest.raises((ValueError, KeyError)):
        validate_uk_national_frame(frame)


def test_validate_rejects_non_household_typed_weights() -> None:
    """The staging artifact exports household_weight alone; a frame carrying
    other typed weights would materialize reserved columns the UK loader
    itself rejects."""

    frame = Frame(
        tables={
            "person": person_frame(),
            "benunit": benunit_frame(),
            "household": household_frame(),
        },
        schema=UK_NATIONAL_SCHEMA,
        weights={
            "household": Weights(
                values=np.array([10.0, 20.0, 30.0]), kind=WeightKind.DESIGN
            ),
            "person": Weights(
                values=np.array([1.0, 1.0, 1.0, 1.0]), kind=WeightKind.DESIGN
            ),
        },
        metadata={"time_period": "2023"},
    )
    with pytest.raises(ValueError, match="household typed weights only"):
        validate_uk_national_frame(frame)


def test_weight_only_update_keeps_the_carrier_columnless() -> None:
    frame = _frame()

    updated = frame.with_weights(
        "household",
        Weights(values=np.array([20.0, 10.0, 30.0]), kind=WeightKind.DESIGN),
        mass=CONSERVE_MASS,
    )
    assert "household_weight" not in updated.table("household")
    validate_uk_national_frame(updated)


def test_write_load_round_trip_with_provenance(tmp_path: Path) -> None:
    pytest.importorskip("tables")
    pytest.importorskip("h5py")
    frame = _frame(weight_kind=WeightKind.IMPORTANCE)
    path = tmp_path / "staging.h5"

    written = write_uk_national_frame(frame, path)
    loaded, provenance = load_uk_national_frame(written)

    for entity in ("person", "benunit", "household"):
        pd.testing.assert_frame_equal(
            loaded.table(entity), frame.table(entity), check_dtype=True
        )
    assert uk_time_period(loaded) == "2023"
    assert uk_household_weight_kind(loaded) is WeightKind.IMPORTANCE
    assert loaded.mass_log == frame.mass_log
    assert provenance.source_h5 == written.resolve()
    assert provenance.fingerprint.size_bytes == written.stat().st_size

    stored_kind, stored_mass_log = read_uk_single_year_weight_metadata(written)
    assert stored_kind is WeightKind.IMPORTANCE
    assert stored_mass_log == frame.mass_log


def test_a_loaded_files_number_columns_each_lie_in_one_piece_of_memory(
    tmp_path: Path,
) -> None:
    """PyTables' table format gives number columns that are spread out, and the
    loader copies each table once, into the layout a deep copy has, so that a
    sum of products over a loaded column keeps its last digit."""

    pytest.importorskip("tables")
    pytest.importorskip("h5py")
    tables = _tables_of_every_kind_of_column()
    # HDF5 stores no Int64 column, and a table holding a nullable boolean with
    # a missing value is stored in fixed format, whose columns load in one piece.
    tables["person"] = tables["person"].drop(columns=["savings", "has_pension"])
    path = write_uk_national_frame(_frame(**tables), tmp_path / "staging.h5")

    loaded, _provenance = load_uk_national_frame(path)

    payload, _fingerprint, _path = _read_uk_national_tables(path)
    stored = {entity: payload[entity] for entity in loaded.entities}
    assert set(number_columns_not_in_one_piece(stored)) == set(loaded.entities)
    loaded_tables = {entity: loaded.table(entity) for entity in loaded.entities}
    assert number_columns_not_in_one_piece(loaded_tables) == {}
    copied = _frame_built_by_the_constructor(loaded, stored)
    for entity, table in loaded_tables.items():
        # The same blocks; copy_table may list them in another order.
        assert sorted(map(repr, block_layout(table))) == sorted(
            map(repr, block_layout(copied.table(entity)))
        ), entity
    assert frame_contents_sha256(loaded) == frame_contents_sha256(copied)


def test_frame_writer_payload_is_stable_across_generations(
    tmp_path: Path,
) -> None:
    """The payload survives a write -> load -> write round trip unchanged.

    Payload identity, deliberately not byte identity: HDF5 stamps write
    times, so two runs of the *same* writer already differ in bytes. The
    shadow-writer comparison arm retired with the shadow carrier; this pins
    the same keys/column-order/dtype/value/attr surface generation to
    generation, which is what downstream readers actually depend on.
    """

    pytest.importorskip("tables")
    h5py = pytest.importorskip("h5py")
    mass_log = _mass_log(60.0)
    frame = _frame(weight_kind=WeightKind.IMPORTANCE, mass_log=mass_log)
    old_path = write_uk_national_frame(frame, tmp_path / "old.h5")
    reloaded, _provenance = load_uk_national_frame(old_path)
    new_path = write_uk_national_frame(reloaded, tmp_path / "new.h5")

    with (
        pd.HDFStore(old_path, mode="r") as old_store,
        pd.HDFStore(new_path, mode="r") as new_store,
    ):
        assert list(old_store.keys()) == list(new_store.keys())
        for key in old_store.keys():
            old_table = old_store[key]
            new_table = new_store[key]
            if isinstance(old_table, pd.DataFrame):
                assert list(old_table.columns) == list(new_table.columns)
                pd.testing.assert_frame_equal(old_table, new_table, check_dtype=True)
            else:
                pd.testing.assert_series_equal(old_table, new_table)

    with (
        h5py.File(old_path, mode="r") as old_file,
        h5py.File(new_path, mode="r") as new_file,
    ):
        old_attrs = {name: old_file.attrs[name] for name in old_file.attrs}
        new_attrs = {name: new_file.attrs[name] for name in new_file.attrs}
        assert list(old_attrs) == list(new_attrs)
        assert old_attrs == new_attrs


def test_the_writer_declares_the_energy_price_period_where_energy_is_stored(
    tmp_path: Path,
) -> None:
    """policyengine-uk projects stored energy spending only from a declared
    period (PolicyEngine/policyengine-uk#2571), so every H5 that stores it
    declares the period, and one that stores none declares nothing."""

    pytest.importorskip("tables")
    h5py = pytest.importorskip("h5py")
    household = household_frame().assign(electricity_consumption=[1.0, 2.0, 3.0])
    with_energy = write_uk_national_frame(
        _frame(household=household), tmp_path / "energy.h5"
    )
    without_energy = write_uk_national_frame(_frame(), tmp_path / "plain.h5")

    with h5py.File(with_energy, mode="r") as file:
        stored = file.attrs[UK_ENERGY_PRICE_BASIS_ATTR]
    assert json.loads(stored) == {"period_type": "calendar_year", "period_value": 2024}
    # The engine's own writer sorts the keys, so the bytes match its own.
    assert stored == '{"period_type": "calendar_year", "period_value": 2024}'
    with h5py.File(without_energy, mode="r") as file:
        assert UK_ENERGY_PRICE_BASIS_ATTR not in file.attrs
    # A reload and rewrite declares it again.
    reloaded, _provenance = load_uk_national_frame(with_energy)
    again = write_uk_national_frame(reloaded, tmp_path / "again.h5")
    with h5py.File(again, mode="r") as file:
        assert file.attrs[UK_ENERGY_PRICE_BASIS_ATTR] == stored


def test_the_writer_declares_the_producers_savings_income_projection(
    tmp_path: Path,
) -> None:
    """policyengine-uk 2.165.2 grows savings income by the rule an H5 declares.

    Every H5 the producer writes declares the OBR rule its savings income was
    calibrated to (microcosm#1418). A file declaring none loads as GDP per
    head, the engine's default, and keeps that reading when written again, so
    a reference file never gains the producer's rule.
    """

    pytest.importorskip("tables")
    h5py = pytest.importorskip("h5py")
    path = write_uk_national_frame(_frame(), tmp_path / "frame.h5")
    with h5py.File(path, mode="r") as file:
        stored = file.attrs[UK_SAVINGS_INCOME_PROJECTION_ATTR]
    assert stored == UK_SAVINGS_INCOME_PROJECTION
    reloaded, _provenance = load_uk_national_frame(path)
    assert uk_savings_income_projection(reloaded) == UK_SAVINGS_INCOME_PROJECTION
    assert UK_SAVINGS_INCOME_PROJECTION_ATTR not in reloaded.metadata

    with h5py.File(path, mode="r+") as file:
        del file.attrs[UK_SAVINGS_INCOME_PROJECTION_ATTR]
    unmarked, _provenance = load_uk_national_frame(path)
    assert (
        uk_savings_income_projection(unmarked) == UK_DEFAULT_SAVINGS_INCOME_PROJECTION
    )
    again = write_uk_national_frame(unmarked, tmp_path / "again.h5")
    with h5py.File(again, mode="r") as file:
        stored = file.attrs[UK_SAVINGS_INCOME_PROJECTION_ATTR]
    assert stored == UK_DEFAULT_SAVINGS_INCOME_PROJECTION

    with h5py.File(again, mode="r+") as file:
        file.attrs[UK_SAVINGS_INCOME_PROJECTION_ATTR] = "household_interest_income"
    with pytest.raises(ValueError, match="savings income projection"):
        load_uk_national_frame(again)


def test_the_declared_energy_price_period_is_the_one_the_lcfs_gate_holds() -> None:
    """The stage-time gate holds every LCFS spend level to one calendar year
    (microcosm#1113); the declaration must name that year, not drift from it."""

    gates = json.loads(
        files("microcosm.build.uk").joinpath("checks.json").read_text("utf-8")
    )["checks"]
    (entry,) = [
        gate for gate in gates if gate["id"] == "uk_stage_lcfs_consumption_basis"
    ]
    parameters = entry["parameters"]
    assert {
        "period_type": parameters["period_type"],
        "period_value": parameters["period_value"],
    } == dict(UK_ENERGY_PRICE_BASIS)


def test_spi_replacement_output_constructs_a_frame() -> None:
    """The mid-pipeline kill-shot: stage 2's output must be frameable.

    The SPI replacement drops the dead synthetic channel, rebuilds cloned
    households/benunits with multiplied ids, and reallocates mass — exactly
    where unsorted group ids or one-directional membership would first
    appear.
    """

    household = pd.DataFrame(
        {
            "household_id": np.arange(1, 9, dtype="int64"),
            "household_weight": np.arange(10.0, 90.0, 10.0),
            "region": ["LONDON", "LONDON", "WALES", "WALES"] * 2,
            "clone_index": [0] * 4 + [1] * 4,
            "household_is_capital_gains_clone": [False, False, True, True] * 2,
        }
    )
    person = pd.DataFrame(
        {
            "person_id": np.arange(101, 109, dtype="int64"),
            "person_household_id": np.arange(1, 9, dtype="int64"),
            "person_benunit_id": np.arange(201, 209, dtype="int64"),
            "employment_income": np.arange(1_000.0, 9_000.0, 1_000.0),
        }
    )
    benunit = pd.DataFrame({"benunit_id": np.arange(201, 209, dtype="int64")})
    dead = create_uk_spi_support_tables(
        person=person,
        benunit=benunit,
        household=household,
        selected_household_ids=(1, 3, 5, 7),
        source_year=2023,
    )

    result = replace_uk_spi_support_tables(
        person=dead.person,
        benunit=dead.benunit,
        household=dead.household,
        seed=7,
        source_year=2023,
    )

    frame = uk_national_frame(
        person=result.person,
        benunit=result.benunit,
        household=result.household,
        time_period="2023",
        weight_kind=result.household_weight_kind,
        mass_log=result.mass_log,
    )
    validate_uk_national_frame(frame)
    assert uk_household_weight_kind(frame) is WeightKind.IMPORTANCE


# ---------------------------------------------------------------------------
# The national line's release export (microcosm#931)
# ---------------------------------------------------------------------------

#: Each entity's geographic clone index, as the clone-first spine names it.
_CLONE_INDEX_COLUMNS = {
    "person": "person_clone_index",
    "benunit": "benunit_clone_index",
    "household": "household_clone_index",
}


def test_the_national_drop_list_is_the_clone_indices_on_the_gate_lines() -> None:
    """The national line's release drops each entity's geographic clone index
    beside the reviewed export exclusions (microcosm#931). The list spells the
    clone-first spine's column names and the export takes the gate contexts'
    release lines; a line the gates do not know is refused, by the list and
    by the export."""
    from microcosm.build.uk_runtime import national_frame
    from microcosm.build.uk_runtime.geographic_clones import (
        ladder_clone_index_column,
    )

    entities = ("person", "benunit", "household")
    assert dict(national_frame.UK_NATIONAL_EXPORT_DROPPED_COLUMNS) == {
        entity: (ladder_clone_index_column(entity),) for entity in entities
    }
    assert _CLONE_INDEX_COLUMNS == {
        entity: ladder_clone_index_column(entity) for entity in entities
    }
    shared = national_frame.UK_RELEASE_EXPORT_DROPPED_COLUMNS
    # No reviewed exclusion is a clone index, so the national line adds them
    # and only them, after the shared drops.
    assert not set(_CLONE_INDEX_COLUMNS.values()) & {
        column for columns in shared.values() for column in columns
    }
    for line in (None, "local"):
        assert national_frame.uk_release_export_dropped_columns(line) is shared
    assert national_frame.uk_release_export_dropped_columns() is shared
    national = national_frame.uk_release_export_dropped_columns("national")
    assert dict(national) == {
        entity: (*shared.get(entity, ()), _CLONE_INDEX_COLUMNS[entity])
        for entity in entities
    }
    for line in ("dense", "regional", "National", ""):
        with pytest.raises(ValueError, match="line must be one of"):
            national_frame.uk_release_export_dropped_columns(line)
        with pytest.raises(ValueError, match="line must be one of"):
            national_frame.uk_release_export_frame(_frame(), line=line)


def test_the_national_export_leaves_the_clone_indices_and_keeps_the_areas() -> None:
    """A national release of a one-clone geography-first spine carries no
    geographic clone index on any entity and keeps every column the spine's
    clone and area stages write, value for value, the three area codes under
    the consumers' names (microcosm#931, microcosm#1114). Exported once, it
    passes the boundary again unchanged."""
    from microcosm.build.uk_runtime.atomic_area_conditioning import (
        UK_SPINE_AREA_COLUMNS,
    )
    from microcosm.build.uk_runtime.geographic_clones import (
        GEOGRAPHY_HOUSEHOLD_KEY_COLUMN,
        UK_GEOGRAPHIC_SOURCE_COLUMNS,
    )
    from microcosm.build.uk_runtime.geography_ladder import (
        UK_EXPORT_AREA_CODE_COLUMNS,
    )
    from microcosm.build.uk_runtime.national_frame import uk_release_export_frame
    from test_support.microcosm_build.uk_full_population_graph import spine_frame

    frame = spine_frame(1)
    for entity, column in _CLONE_INDEX_COLUMNS.items():
        assert set(frame.table(entity)[column]) == {0}
    exported = uk_release_export_frame(frame, line="national")
    for entity, column in _CLONE_INDEX_COLUMNS.items():
        assert column not in exported.table(entity).columns
    household = frame.table("household")
    released = exported.table("household")
    kept = (
        *UK_GEOGRAPHIC_SOURCE_COLUMNS,
        GEOGRAPHY_HOUSEHOLD_KEY_COLUMN,
        *UK_SPINE_AREA_COLUMNS,
        "local_authority",
        "brma",
        "in_rural_fuel_duty_relief_area",
    )
    for column in kept:
        export = UK_EXPORT_AREA_CODE_COLUMNS.get(column, column)
        assert released[export].tolist() == household[column].tolist(), column
    for ladder in UK_EXPORT_AREA_CODE_COLUMNS:
        assert ladder not in released.columns
    assert (
        exported.weights_for("household").values.tolist()
        == frame.weights_for("household").values.tolist()
    )
    assert exported.mass_log == frame.mass_log
    assert uk_release_export_frame(exported, line="national") is exported


@pytest.mark.parametrize("clones", [1, 3])
def test_an_export_without_the_national_line_keeps_the_clone_indices(clones) -> None:
    """Without a line, and on the local line, the boundary drops what it did
    before the national line had a list of its own (microcosm#931): the
    clone indices stay, as the dense line's lineage, and the two calls give
    one frame. The national line's export differs from it by the three
    clone indices alone."""
    from microcosm.build.uk_runtime.content_identity import (
        uk_frame_content_identity,
    )
    from microcosm.build.uk_runtime.national_frame import uk_release_export_frame
    from test_support.microcosm_build.uk_full_population_graph import spine_frame

    frame = spine_frame(clones)
    plain = uk_release_export_frame(frame)
    local = uk_release_export_frame(frame, line="local")
    national = uk_release_export_frame(frame, line="national")
    assert uk_frame_content_identity(plain) == uk_frame_content_identity(local)
    for entity, column in _CLONE_INDEX_COLUMNS.items():
        pd.testing.assert_frame_equal(plain.table(entity), local.table(entity))
        assert column in plain.table(entity).columns
        assert set(plain.table(entity)[column]) == set(range(clones))
        pd.testing.assert_frame_equal(
            plain.table(entity).drop(columns=[column]), national.table(entity)
        )


@pytest.mark.parametrize("line", [None, "local", "national"])
def test_a_released_frame_with_areas_passes_the_boundary_again(
    line, tmp_path: Path
) -> None:
    """The release cut's gates read the export of the candidate they load
    (microcosm#931): a national candidate now carries the three area codes
    under the consumers' names, so the boundary passes such a frame through
    unchanged on any line, written and read back as the H5 holds it. A
    household table that carries a ladder name beside its consumer name is
    refused, as the area-code rename refuses it."""
    pytest.importorskip("tables")
    from microcosm.build.uk_runtime.geography_ladder import (
        UK_EXPORT_AREA_CODE_COLUMNS,
    )
    from microcosm.build.uk_runtime.national_frame import uk_release_export_frame
    from test_support.microcosm_build.uk_full_population_graph import spine_frame

    released = uk_release_export_frame(spine_frame(1), line="national")
    assert uk_release_export_frame(released, line=line) is released
    candidate, _provenance = load_uk_national_frame(
        write_uk_national_frame(released, tmp_path / "release.h5")
    )
    assert uk_release_export_frame(candidate, line=line) is candidate
    ladder, export = next(iter(UK_EXPORT_AREA_CODE_COLUMNS.items()))
    household = candidate.table("household").copy()
    household[ladder] = household[export]
    both = uk_national_frame(
        person=candidate.table("person"),
        benunit=candidate.table("benunit"),
        household=household,
        time_period=uk_time_period(candidate),
        weight_kind=uk_household_weight_kind(candidate),
        household_weights=candidate.weights_for("household").values,
        mass_log=candidate.mass_log,
    )
    with pytest.raises(ValueError, match="already carries consumer area-code"):
        uk_release_export_frame(both, line=line)

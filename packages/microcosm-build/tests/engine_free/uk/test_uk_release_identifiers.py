"""A UK release's identifiers stay inside the range policyengine-uk stores (microcosm#1194).

The clone stages number copies by adding a power of ten per copy, so a built
frame's identifiers run far past the 32-bit integers the engine keeps its five
identifier variables in. Every draw in the build is keyed on those
identifiers, so the build keeps them; the release boundary renumbers and
keeps the build's beside the new ones.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from microcosm.build.uk_runtime.graph_national import UKNationalReadbackKernel
from microcosm.build.uk_runtime.graph_terminal import (
    describe_uk_export,
    materialize_uk_export,
    validate_uk_export,
)
from microcosm.build.uk_runtime.national_frame import (
    UK_BUILD_IDENTIFIER_COLUMNS,
    UK_ENGINE_IDENTIFIER_MAX,
    load_uk_national_frame,
    uk_build_identifier_frame,
    uk_build_identifier_tables,
    uk_build_identifiers,
    uk_identifier_range_failures,
    uk_national_frame,
    uk_release_export_frame,
    uk_release_identifier_tables,
    write_uk_national_frame,
)
from microcosm.build.uk_runtime.weight_year import uk_dataset_year_frame
from microcosm.frame import SharedColumnChangedError, WeightKind
from microcosm.frame.adapters.engine_identifiers import identifier_columns
from microcosm.frame.adapters.policyengine_uk import UK_ENGINE_IDENTIFIERS, UK_SCHEMA
from test_support.microcosm_build.fragmented_tables import (
    fragmentation_warning_messages,
    with_fragmented_table,
)
from test_support.microcosm_build.frame_contents import (
    unchanged_columns_in_other_memory,
)
from test_support.microcosm_build.uk_graph_terminal import _frame as _ladder_frame

# Two copies of a three-household survey, numbered the way the clone stages
# number them: the copy index times a power of ten past the largest identifier.
COPY = 10**13
HOUSEHOLD = np.asarray([1, 7, COPY + 1, COPY + 7], dtype=np.int64)
BENUNIT = np.asarray([11, 12, 71, COPY + 11, COPY + 12, COPY + 71], dtype=np.int64)
PERSON = np.asarray(
    [101, 102, 103, 701, COPY + 101, COPY + 102, COPY + 103, COPY + 701],
    dtype=np.int64,
)
PERSON_BENUNIT = BENUNIT[[0, 0, 1, 2, 3, 3, 4, 5]]
PERSON_HOUSEHOLD = HOUSEHOLD[[0, 0, 0, 1, 2, 2, 2, 3]]


def _tables() -> dict[str, pd.DataFrame]:
    return {
        "person": pd.DataFrame(
            {
                "person_id": PERSON,
                "person_benunit_id": PERSON_BENUNIT,
                "person_household_id": PERSON_HOUSEHOLD,
                "age": [40, 38, 9, 71, 40, 38, 9, 71],
            }
        ),
        "benunit": pd.DataFrame({"benunit_id": BENUNIT}),
        "household": pd.DataFrame({"household_id": HOUSEHOLD, "region": "LONDON"}),
    }


def _frame(*, kind: WeightKind = WeightKind.CALIBRATED):
    return uk_national_frame(
        **_tables(),
        time_period="2024",
        weight_kind=kind,
        household_weights=np.asarray([10.0, 20.0, 30.0, 40.0]),
    )


def test_release_identifiers_are_one_plus_the_rank_of_the_build_identifier() -> None:
    built = _tables()

    released = uk_release_identifier_tables(built)

    assert released["household"]["household_id"].tolist() == [1, 2, 3, 4]
    assert released["benunit"]["benunit_id"].tolist() == [1, 2, 3, 4, 5, 6]
    assert released["person"]["person_id"].tolist() == [1, 2, 3, 4, 5, 6, 7, 8]
    assert released["person"]["person_benunit_id"].tolist() == [1, 1, 2, 3, 4, 4, 5, 6]
    assert released["person"]["person_household_id"].tolist() == [
        1,
        1,
        1,
        2,
        3,
        3,
        3,
        4,
    ]
    # The build identifiers stay, right beside the ones they were.
    for entity, carrier in UK_BUILD_IDENTIFIER_COLUMNS.items():
        table = released[entity]
        assert table[carrier].tolist() == built[entity][f"{entity}_id"].tolist()
        assert table.columns.get_loc(carrier) == 1
        assert table[f"{entity}_id"].dtype == built[entity][f"{entity}_id"].dtype
    # Nothing else moves, and the inputs are not touched.
    assert released["person"]["age"].tolist() == built["person"]["age"].tolist()
    assert built["person"]["person_id"].tolist() == PERSON.tolist()
    assert not uk_identifier_range_failures(released)


def test_the_renumbered_tables_share_every_column_that_keeps_its_values() -> None:
    """Only the identifier columns are built anew. A table of more than 100
    pandas blocks is renumbered without pandas' fragmentation warning, which a
    copy that merged its blocks did not give either."""

    fragmented = with_fragmented_table(_frame(), "person")
    built = {entity: fragmented.table(entity) for entity in fragmented.entities}

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        released = uk_release_identifier_tables(built)

    assert fragmentation_warning_messages(recorded) == []
    for entity, table in built.items():
        assert unchanged_columns_in_other_memory(released[entity], table) == []
    assert "fragment_padding_0" in released["person"]
    assert built["person"]["person_id"].tolist() == PERSON.tolist()


def test_the_rank_does_not_depend_on_row_order() -> None:
    built = _tables()
    order = [3, 0, 2, 1, 7, 4, 6, 5]
    built["person"] = built["person"].iloc[order].reset_index(drop=True)

    released = uk_release_identifier_tables(built)

    # Each person keeps the number its build identifier ranks at.
    assert released["person"]["person_id"].tolist() == [n + 1 for n in order]
    assert released["person"]["person_build_id"].tolist() == PERSON[order].tolist()


def test_renumbering_is_applied_once_and_undone_exactly() -> None:
    built = _tables()
    released = uk_release_identifier_tables(built)

    again = uk_release_identifier_tables(released)
    for entity in built:
        assert again[entity] is released[entity]

    restored = uk_build_identifier_tables(released)
    for entity in built:
        pd.testing.assert_frame_equal(restored[entity], built[entity])
    # Tables that were never renumbered are their own build tables.
    for entity, table in uk_build_identifier_tables(built).items():
        assert table is built[entity]
    assert uk_build_identifiers(released["household"], "household").tolist() == (
        HOUSEHOLD.tolist()
    )
    assert uk_build_identifiers(built["household"], "household").tolist() == (
        HOUSEHOLD.tolist()
    )


def test_tables_that_cannot_be_renumbered_refuse() -> None:
    repeated = _tables()
    repeated["household"].loc[1, "household_id"] = 1
    with pytest.raises(ValueError, match="household identifiers are not unique"):
        uk_release_identifier_tables(repeated)

    orphan = _tables()
    orphan["person"].loc[0, "person_benunit_id"] = 999
    with pytest.raises(ValueError, match="benunit memberships name an identifier"):
        uk_release_identifier_tables(orphan)

    partial = uk_release_identifier_tables(_tables())
    partial["benunit"] = partial["benunit"].drop(columns=["benunit_build_id"])
    with pytest.raises(ValueError, match="on some entities only"):
        uk_release_identifier_tables(partial)


def test_range_failures_name_the_column_only() -> None:
    built = _tables()

    failures = uk_identifier_range_failures(built)

    above = "has a value above the 32-bit range policyengine-uk stores."
    assert failures == [
        f"Written 'person_id' {above}",
        f"Written 'benunit_id' {above}",
        f"Written 'household_id' {above}",
        f"Written 'person_benunit_id' {above}",
        f"Written 'person_household_id' {above}",
    ]
    # Never an identifier, and never a count of rows.
    assert not any(
        character.isdigit()
        for failure in failures
        for character in failure.replace("32-bit", "")
    )

    edge = uk_release_identifier_tables(_tables())
    edge["household"]["household_id"] = [0, 2, 2, UK_ENGINE_IDENTIFIER_MAX]
    assert uk_identifier_range_failures(edge) == [
        "Written 'household_id' has a value below 1.",
        "Written 'household_id' repeats a value.",
    ]
    edge["household"]["household_id"] = [1, 2, 3, UK_ENGINE_IDENTIFIER_MAX + 1]
    assert uk_identifier_range_failures(edge) == [f"Written 'household_id' {above}"]


def test_the_release_range_is_the_engine_adapters_declared_width() -> None:
    # The release rule keeps its own ranker and range for the released file,
    # and the engine adapter declares how policyengine-core stores the same
    # columns in each simulation (microcosm#931). Until the release rule moves
    # onto the shared rank step, the two widths are held equal here, and the
    # range check covers the columns the declaration covers.
    assert np.iinfo(UK_ENGINE_IDENTIFIERS.stored_dtype).max == UK_ENGINE_IDENTIFIER_MAX
    above = "has a value above the 32-bit range policyengine-uk stores."
    assert set(uk_identifier_range_failures(_tables())) == {
        f"Written {column!r} {above}" for column in identifier_columns(UK_SCHEMA)
    }


def test_the_release_frame_leaves_renumbered_and_loads_back_to_the_build(
    tmp_path,
) -> None:
    pytest.importorskip("tables")
    built = _frame()

    released = uk_release_export_frame(built)

    assert uk_release_export_frame(released) is released
    assert released.weights_for("household").values.tolist() == [10, 20, 30, 40]
    assert released.mass_log == built.mass_log
    path = write_uk_national_frame(released, tmp_path / "release.h5")
    with pd.HDFStore(path, mode="r") as store:
        stored = {
            entity: store[entity] for entity in ("person", "benunit", "household")
        }
    assert not uk_identifier_range_failures(stored)
    assert stored["household"]["household_build_id"].tolist() == HOUSEHOLD.tolist()

    loaded, _provenance = load_uk_national_frame(path)
    restored = uk_build_identifier_frame(loaded)
    for entity in ("person", "benunit", "household"):
        pd.testing.assert_frame_equal(restored.table(entity), built.table(entity))
    # A frame that was never renumbered is its own build frame.
    assert uk_build_identifier_frame(built) is built


def _readback(frame, path, *, solve_year: int = 2025) -> dict:
    import json

    context = SimpleNamespace(
        tables={entity: frame.table(entity) for entity in frame.entities},
        frame_column_order={},
        weights={"household": frame.weights_for("household")},
        strata=frame.strata,
        frame_mass_log=frame.mass_log,
        frame_metadata=dict(frame.metadata),
        params={"dataset_source": "exported_dataset", "solve_year": solve_year},
        sources={"exported_dataset": str(path)},
    )
    result = UKNationalReadbackKernel().run(context)
    return {
        "outcome": result.receipt["outcome"],
        **json.loads(result.artifacts["readback"]),
    }


def test_the_national_readback_passes_the_release_and_refuses_build_identifiers(
    tmp_path,
) -> None:
    pytest.importorskip("tables")
    built = _frame()
    release = uk_dataset_year_frame(uk_release_export_frame(built), solve_year=2025)
    good = write_uk_national_frame(release, tmp_path / "release.h5")

    report = _readback(built, good)
    assert report["passed"] is True and report["outcome"] == "pass"

    # The same population written on its build identifiers, as releases were.
    unrenumbered = write_uk_national_frame(
        uk_dataset_year_frame(built, solve_year=2025), tmp_path / "build-ids.h5"
    )
    report = _readback(built, unrenumbered)
    assert report["passed"] is False and report["outcome"] == "fail"
    assert (
        "Written 'household_id' has a value above the 32-bit range "
        "policyengine-uk stores."
    ) in report["failures"]
    assert not any(str(COPY) in failure for failure in report["failures"])


def test_the_national_readback_expects_the_national_lines_export(tmp_path) -> None:
    """The national writer and the graph's readback hold one export: the
    national line's, which leaves a one-clone spine's geographic clone indices
    behind (microcosm#931). A calibrated one-clone geography-first spine
    written that way reads back as its population; written as the dense
    line's export writes it, clone indices kept, it does not."""
    pytest.importorskip("tables")
    from test_support.microcosm_build.uk_full_population_graph import spine_frame

    spine = spine_frame(1)
    calibrated = uk_national_frame(
        **{
            entity: spine.table(entity) for entity in ("person", "benunit", "household")
        },
        time_period="2024",
        weight_kind=WeightKind.CALIBRATED,
        household_weights=spine.weights_for("household").values,
    )
    national = write_uk_national_frame(
        uk_dataset_year_frame(
            uk_release_export_frame(calibrated, line="national"), solve_year=2025
        ),
        tmp_path / "national.h5",
    )
    report = _readback(calibrated, national)
    assert report["passed"] is True and report["outcome"] == "pass"

    kept = write_uk_national_frame(
        uk_dataset_year_frame(uk_release_export_frame(calibrated), solve_year=2025),
        tmp_path / "clone-indices-kept.h5",
    )
    report = _readback(calibrated, kept)
    assert report["passed"] is False and report["outcome"] == "fail"
    assert report["failures"] == [
        "Written national H5 content identity differs from the calibrated population."
    ]


def test_the_national_readback_refuses_a_repeated_identifier(tmp_path) -> None:
    pytest.importorskip("tables")
    built = _frame()
    release = uk_dataset_year_frame(uk_release_export_frame(built), solve_year=2025)
    path = write_uk_national_frame(release, tmp_path / "release.h5")
    with pd.HDFStore(path) as store:
        benunit = store["benunit"]
        benunit.loc[1, "benunit_id"] = benunit.loc[0, "benunit_id"]
        store.put("benunit", benunit, format="table")

    # The frame itself cannot hold two rows under one identifier.
    with pytest.raises(ValueError):
        _readback(built, path)


def test_the_local_readback_refuses_out_of_range_and_repeated_identifiers(
    tmp_path,
) -> None:
    pytest.importorskip("tables")
    frame = _ladder_frame()
    descriptor = describe_uk_export(frame, bindings={}, solve_year=2025)
    path = tmp_path / "full.h5"
    materialize_uk_export(frame, descriptor, path)
    assert validate_uk_export(path, descriptor)["passed"] is True
    with pd.HDFStore(path, mode="r") as store:
        household = store["household"]
        person = store["person"]
    assert household["household_id"].tolist() == [1, 2]
    assert household["household_build_id"].tolist() == [1, 2]
    assert "household_build_id" in descriptor["tables"]["household"]["columns"]

    with pd.HDFStore(path) as store:
        person["person_id"] = [1, UK_ENGINE_IDENTIFIER_MAX + 1]
        store.put("person", person, format="table")
    report = validate_uk_export(path, descriptor)
    assert report["passed"] is False
    assert (
        "Written 'person_id' has a value above the 32-bit range policyengine-uk stores."
    ) in report["failures"]

    with pd.HDFStore(path) as store:
        person["person_id"] = [1, 1]
        store.put("person", person, format="table")
    report = validate_uk_export(path, descriptor)
    assert report["passed"] is False
    assert "Written 'person_id' repeats a value." in report["failures"]


def test_the_release_frame_refuses_a_changed_shared_column() -> None:
    """The release boundary builds the identifier columns anew, so the frame
    it returns no longer holds the changed one for a later check to find."""

    built = _frame()
    shared = built.replace_tables()
    np.add.at(built.table("person")["person_id"].to_numpy(), [0], 1)

    with pytest.raises(SharedColumnChangedError) as raised:
        uk_release_export_frame(shared)

    assert raised.value.changed_columns == (("person", "person_id"),)

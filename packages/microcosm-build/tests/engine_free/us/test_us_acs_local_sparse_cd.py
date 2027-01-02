"""The ACS local release's sparse target matrix and ``state_cd`` surface.

The central test is a differential: the fake-engine fixture is materialized
once the old way (every target a dense float32 household column, compiled by
the calibrate kernel from frame columns) and once through the sparse path
(chunked engine pass, district rows split from their state parents -> CSR
checkpoint -> callable rows). Both must give
the kernel the identical constraint matrix and the identical calibrated
weights. The dense construction lives only here.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from microcosm.build.cross_grain import PARENT_KEY
from microcosm.calibrate import TargetRegistry, TargetSpec
from microcosm.calibrate.matrix import build_constraint_matrix
from microcosm.calibrate.target import TargetSet
from microcosm.frame import (
    US_SCHEMA,
    Frame,
    SharedColumnChangedError,
    WeightKind,
    Weights,
)
from test_support.microcosm_build.us_acs_local_release_tool import (
    materialize_chunked_from_staging,
    no_formula_outputs_or_reviewed_nulls,
)
from test_support.microcosm_build.us_pool_stand_ins import (
    with_fractional_fake_values,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")
requires_pytables = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="requires pytables (the build environment)",
)


def _load_tool_module():
    path = _TEST_PATHS.repository / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location("build_us_acs_local_release", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_fixtures():
    spec = importlib.util.spec_from_file_location(
        "batched_materialization_fixtures",
        Path(__file__).with_name("test_us_batched_target_materialization.py"),
    )
    fixtures = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(fixtures)
    return fixtures


def _load_release_tool_tests():
    """The release-tool tests, for their record of a current materialization."""

    spec = importlib.util.spec_from_file_location(
        "acs_local_release_tool_tests",
        Path(__file__).with_name("test_us_acs_local_release_tool.py"),
    )
    tests = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(tests)
    return tests


def _district_hierarchy(name: str, district: str):
    """A production-shaped hierarchy: its target id is the spec name."""

    from microcosm.calibrate import (
        CalibrationHierarchy,
        HierarchyCategory,
        HierarchyGeography,
        HierarchyNode,
    )

    return CalibrationHierarchy(
        provider=HierarchyNode(id="irs_soi", label="IRS SOI"),
        category=HierarchyCategory(
            id="irs_soi.fixture", label="Fixture", provider_id="irs_soi"
        ),
        geography=HierarchyGeography(
            id=f"5001900US{district}",
            label=f"District {district}",
            level="congressional_district",
        ),
        dimensions=(),
        target=HierarchyNode(id=name, label=name),
    )


def _cd_soi(fixtures, name, variable, state, district, **metadata):
    return dataclasses.replace(
        fixtures._soi(
            name,
            variable,
            state_fips=state,
            congressional_district_geoid=district,
            **metadata,
        ),
        hierarchy=_district_hierarchy(name, district),
    )


#: The districts of the fixture households, with their states.
_FIXTURE_DISTRICTS = (
    ("06", "0601"),
    ("06", "0602"),
    ("36", "3601"),
    ("36", "3602"),
    ("24", "2401"),
)
#: The concepts of the district rows: an amount, a count, an AGI band, a
#: filing-status slice, an itemizer slice and the positive-EITC domain, so
#: every mask the SOI slice builds is exercised.
_DISTRICT_CONCEPTS = (
    ("agi", "adjusted_gross_income", {}),
    ("returns", "count", {}),
    (
        "agi_band_count",
        "count",
        {"agi_lower_bound": "-100", "agi_upper_bound": "900"},
    ),
    (
        "joint_wages",
        "employment_income",
        {"filing_status": "Married Filing Jointly/Surviving Spouse"},
    ),
    ("itemized", "itemized_taxable_income_deductions", {"itemized_only": "true"}),
    (
        "eitc_returns",
        "count",
        {"ledger_domain": ("individual_income_tax_returns_with_earned_income_credit")},
    ),
)
#: District rows of the surface: every concept in each fixture district,
#: and the AGI row of Texas district 4801, where no household lives.
_DISTRICT_ROWS = 5 * len(_DISTRICT_CONCEPTS) + 1
#: Their state parents: every concept in each fixture state, and Texas AGI.
_PARENTS = 3 * len(_DISTRICT_CONCEPTS) + 1


def _district_surface(fixtures, *, parented: bool) -> tuple:
    """The fixture's targets plus district SOI rows of several concepts.

    The fixture households sit in districts 0601 and 0602 (CA), 3601 and
    3602 (NY) and 2401 (MD). District 4801 (TX) has no household, so its row
    is an empty CSR row. With ``parented``, each district row names a state
    row of its concept (``cross_grain_parent``), which is a target too, as the
    compile nests every district row (microcosm#1760). Without, the district
    rows name no parent.
    """

    rows = []
    parents = {}
    for state, district in (*_FIXTURE_DISTRICTS, ("48", "4801")):
        concepts = _DISTRICT_CONCEPTS[:1] if state == "48" else _DISTRICT_CONCEPTS
        for suffix, variable, metadata in concepts:
            parent = f"state_{state}_{suffix}"
            parents.setdefault(
                parent, fixtures._soi(parent, variable, state_fips=state, **metadata)
            )
            rows.append(
                _cd_soi(
                    fixtures,
                    f"cd_{district}_{suffix}",
                    variable,
                    state,
                    district,
                    **metadata,
                    **({PARENT_KEY: parent} if parented else {}),
                )
            )
    return (*fixtures._TARGETS, *rows, *(parents.values() if parented else ()))


def _cd_surface_specs(fixtures) -> tuple:
    """The production shape: every district row under a declared state parent.

    The fixture's own ``cd_0601_wages`` names no parent and no state, so it
    is materialized directly.
    """

    return _district_surface(fixtures, parented=True)


def _identity(digests: dict, *, households: int) -> dict:
    return {
        "households": households,
        "target_registry_sha256": digests["target_registry_sha256"],
        "target_roles_sha256": digests["target_roles_sha256"],
        "target_matrix": {"sha256": digests["target_matrix_sha256"]},
    }


def _install_fake_materialization(module, fixtures, release, monkeypatch):
    """The fake engine, with nothing for the projection to hold back and no
    reviewed null to fill.

    Returns the fake engine's ledger of the engines it builds.
    """

    ledger = fixtures._install_fake_engine(
        release, monkeypatch, reform_specs=fixtures._REFORMS
    )
    no_formula_outputs_or_reviewed_nulls(module, monkeypatch)
    return ledger


def _materialize(module, fixtures, release, monkeypatch, tmp_path, specs, hh_chunk):
    _install_fake_materialization(module, fixtures, release, monkeypatch)
    # The chunks read their columns from the frame written as the staging H5
    # (tracker task 3.1 · 8).
    return materialize_chunked_from_staging(
        module,
        fixtures._nested_frame(),
        specs,
        tmp_path,
        hh_chunk=hh_chunk,
        batch=2,
        summary_path=tmp_path / "summary.json",
    )


def _dense_reference(fixtures, release, specs, monkeypatch):
    """The pre-sparse construction: one float32 household column per target.

    The columns are the ones target compilation computes, recorded as it
    computes them, not read from its target rows.
    """

    frame = fixtures._nested_frame()
    computed = fixtures._record_computed_columns(release, monkeypatch)
    target_frame, _, registry, _ = release._materialize_target_frame_and_rows(
        frame, tuple(specs), maximum_microsim_batch_size=2
    )
    households = computed.column_target_frame(target_frame).table("household")
    columns = {
        f"m{index:04d}": households[spec.measure].to_numpy(dtype=np.float32)
        for index, spec in enumerate(registry.specs)
    }
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["household"] = pd.concat(
        [
            tables["household"][["household_id"]].reset_index(drop=True),
            pd.DataFrame(columns),
        ],
        axis=1,
    )
    dense_frame = Frame(
        tables,
        US_SCHEMA,
        {"household": frame.weights_for("household")},
    )
    # Exactly what TargetSpec.to_target() compiled on the dense checkpoint,
    # reading each target's float32 column.
    targets = TargetSet(
        [
            dataclasses.replace(spec.to_target(), measure=f"m{index:04d}")
            for index, spec in enumerate(registry.specs)
        ]
    )
    return dense_frame, targets, list(registry.specs)


def _sparse_records(module, materialized, fraction=0.0):
    records = [
        {
            "entity": "household",
            "measure": spec.name,
            "period": 2024,
            **module.cd_surface.target_record(spec),
        }
        for spec in materialized.compiled_specs
    ]
    module.cd_surface.assign_target_roles(records, fraction=fraction)
    return records


def _assert_equals_the_dense_columns(
    materialized, fixtures, release, specs, monkeypatch
) -> None:
    """The materialized CSR rows are the dense float32 columns, zeros removed."""

    dense_frame, _dense_targets, dense_specs = _dense_reference(
        fixtures, release, specs, monkeypatch
    )
    assert [spec.name for spec in materialized.compiled_specs] == [
        spec.name for spec in dense_specs
    ]
    assert materialized.matrix.data.dtype == np.float32
    dense_matrix = np.column_stack(
        [
            dense_frame.table("household")[f"m{index:04d}"].to_numpy()
            for index in range(len(dense_specs))
        ]
    ).T
    np.testing.assert_array_equal(materialized.matrix.toarray(), dense_matrix)


def _assert_same_problem(dense_problem, sparse_problem) -> None:
    assert dense_problem.names == sparse_problem.names
    assert dense_problem.matrix.shape == sparse_problem.matrix.shape
    np.testing.assert_array_equal(
        dense_problem.target_vector, sparse_problem.target_vector
    )
    dense_matrix = sparse.csr_array(dense_problem.matrix)
    sparse_matrix = sparse.csr_array(sparse_problem.matrix)
    np.testing.assert_array_equal(dense_matrix.indptr, sparse_matrix.indptr)
    np.testing.assert_array_equal(dense_matrix.indices, sparse_matrix.indices)
    np.testing.assert_array_equal(dense_matrix.data, sparse_matrix.data)


@pytest.mark.parametrize("hh_chunk", [1, 2, 5])
def test_sparse_materialization_equals_the_dense_columns_row_for_row(
    monkeypatch, tmp_path, hh_chunk
) -> None:
    """Every target's CSR row is its dense float32 column, zeros removed."""

    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    fixtures = _load_fixtures()
    specs = _cd_surface_specs(fixtures)
    materialized = _materialize(
        module, fixtures, release, monkeypatch, tmp_path, specs, hh_chunk
    )
    _assert_equals_the_dense_columns(
        materialized, fixtures, release, specs, monkeypatch
    )
    # The district rows were split from their parents, and the first chunk
    # proved one row of each concept equal to its direct materialization.
    check = materialized.district_split_check
    assert check["district_rows"] == check["district_rows_split"] == _DISTRICT_ROWS
    assert check["parents"] == _PARENTS
    assert check["district_rows_materialized_directly"] == 1
    assert check["all_equal"] is True
    assert check["checked_district_rows"] == len(_DISTRICT_CONCEPTS)


@pytest.mark.parametrize("hh_chunk", [2, 5])
def test_each_chunk_runs_target_compilation_for_its_target_rows(
    monkeypatch, tmp_path, hh_chunk
) -> None:
    """``materialize_chunked`` runs target compilation once per household
    chunk, on that chunk's households, and takes the chunk's values from the
    target rows it returns."""

    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    fixtures = _load_fixtures()
    specs = _cd_surface_specs(fixtures)
    materialize = release._materialize_target_frame_and_rows
    chunk_household_ids = []

    def recording_materialize(frame, target_specs, **kwargs):
        chunk_household_ids.append(frame.table("household")["household_id"].tolist())
        return materialize(frame, target_specs, **kwargs)

    monkeypatch.setattr(
        release, "_materialize_target_frame_and_rows", recording_materialize
    )
    _materialize(module, fixtures, release, monkeypatch, tmp_path, specs, hh_chunk)

    household_ids = [1, 2, 3, 4, 5]
    assert chunk_household_ids == [
        household_ids[low : low + hh_chunk]
        for low in range(0, len(household_ids), hh_chunk)
    ]


@requires_pytables
def test_dense_and_sparse_paths_give_identical_problems_and_weights(
    monkeypatch, tmp_path
) -> None:
    """The differential test of the sparse rewrite, end to end.

    Dense: float32 household columns compiled by the kernel from frame
    columns (the pre-sparse checkpoint). Sparse: the CSR whose district rows
    are split from their state parents, written to and read back from the
    checkpoint, compiled by the kernel
    from callable rows. Same constraint values, same calibrated weights.
    """

    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    from microcosm.calibrate import calibrate

    fixtures = _load_fixtures()
    specs = _cd_surface_specs(fixtures)
    materialized = _materialize(
        module, fixtures, release, monkeypatch, tmp_path, specs, hh_chunk=2
    )
    records = _sparse_records(module, materialized)
    struct = module.extract_struct_tables(fixtures._nested_frame())
    checkpoint = tmp_path / "checkpoint"
    _path, _registry, digests = module.write_lean_checkpoint(
        struct, materialized.matrix, materialized.compiled_specs, records, checkpoint
    )
    identity = _identity(digests, households=5)
    lean_frame, design, registry, loaded_records, loaded_matrix = (
        module.load_checkpoint_surface(checkpoint, identity)
    )
    dense_frame, dense_targets, _ = _dense_reference(
        fixtures, release, specs, monkeypatch
    )
    np.testing.assert_array_equal(design, dense_frame.weights_for("household").values)

    sparse_targets = module.cd_surface.calibration_target_set(
        loaded_records, loaded_matrix, lean_frame.n("household"), specs=registry.specs
    )
    _assert_same_problem(
        build_constraint_matrix(dense_frame, dense_targets),
        build_constraint_matrix(lean_frame, sparse_targets),
    )

    settings = dict(max_weight_ratio=5.0, target_loss_cap=1.0, l2_lambda=0.0, seed=0)
    sparse_result, done = module.calibrate_surface(
        lean_frame,
        sparse_targets,
        epochs=40,
        epoch_batch=20,
        **settings,
    )
    assert done == 40
    warm = None
    for _batch in range(2):
        dense_result = calibrate(
            dense_frame,
            dense_targets,
            weight_entity="household",
            method="adam",
            epochs=20,
            learning_rate=0.02,
            mass="conserve",
            warm_start_weights=warm,
            **settings,
        )
        warm = dense_result.weights.copy()
    np.testing.assert_array_equal(sparse_result.weights, dense_result.weights)
    _assert_same_problem(dense_result.problem, sparse_result.problem)


def test_district_rows_under_a_parent_need_no_engine_column() -> None:
    """A district row that names a declared state parent is that parent's row
    on its district's households; a district row that names none is
    materialized as any other target."""

    module = _load_tool_module()
    fixtures = _load_fixtures()
    specs = _cd_surface_specs(fixtures)
    plan = module.cd_surface.plan_district_split(specs)
    split = {
        plan.declared[index].name: (plan.declared[parent].name, district)
        for index, parent, district in plan.children
    }
    engine = {spec.name for spec in plan.engine_specs}
    assert len(split) == _DISTRICT_ROWS
    assert split["cd_0602_itemized"] == ("state_06_itemized", 602)
    assert split["cd_4801_agi"] == ("state_48_agi", 4801)
    assert not set(split) & engine
    assert {"state_06_itemized", "state_48_agi", "cd_0601_wages"} <= engine
    assert len(engine) + len(split) == len(specs)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({PARENT_KEY: "state_06_unbound"}, "not a target of this run"),
        ({PARENT_KEY: "cd_0602_agi"}, "which is not a state row"),
        (
            {"congressional_district_geoid": "3601"},
            r"\(district 3601\) is not in the state of its parent state_06_agi",
        ),
    ],
    ids=[
        "parent-not-a-target",
        "parent-is-a-district-row",
        "district-outside-the-parents-state",
    ],
)
def test_a_district_row_the_split_cannot_serve_is_refused_before_the_engine(
    change, message
) -> None:
    module = _load_tool_module()
    fixtures = _load_fixtures()
    specs = [
        dataclasses.replace(spec, metadata={**spec.metadata, **change})
        if spec.name == "cd_0601_agi"
        else spec
        for spec in _cd_surface_specs(fixtures)
    ]
    with pytest.raises(ValueError, match=message):
        module.cd_surface.plan_district_split(specs)


def test_a_split_district_row_that_disagrees_with_its_direct_row_is_refused(
    monkeypatch, tmp_path
) -> None:
    """The first-chunk check compares the rows split from the parents."""

    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    fixtures = _load_fixtures()
    real_split = module.cd_surface.split_district_rows

    def corrupting_split(*args, **kwargs):
        rows = real_split(*args, **kwargs)
        rows.data = rows.data + np.float32(1.0)
        return rows

    monkeypatch.setattr(module.cd_surface, "split_district_rows", corrupting_split)
    with pytest.raises(RuntimeError, match="the split is not exact"):
        _materialize(
            module,
            fixtures,
            release,
            monkeypatch,
            tmp_path,
            _cd_surface_specs(fixtures),
            hh_chunk=5,
        )


@pytest.mark.parametrize("hh_chunk", [1, 2, 5])
def test_the_district_rows_of_each_parent_rebuild_it_bit_for_bit(
    monkeypatch, tmp_path, hh_chunk
) -> None:
    """Laid side by side, a parent's district rows are its stored row: each of
    its households in exactly one of them, with the parent's float32 value."""

    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    fixtures = _load_fixtures()
    materialized = _materialize(
        module,
        fixtures,
        release,
        monkeypatch,
        tmp_path,
        _cd_surface_specs(fixtures),
        hh_chunk,
    )
    row_of = {spec.name: row for row, spec in enumerate(materialized.compiled_specs)}
    blocks = defaultdict(list)
    for spec in materialized.compiled_specs:
        if PARENT_KEY in spec.metadata:
            blocks[spec.metadata[PARENT_KEY]].append(row_of[spec.name])
    assert len(blocks) == _PARENTS
    matrix = materialized.matrix.toarray()
    nonzero = 0
    for parent, rows in blocks.items():
        stacked = matrix[rows]
        assert ((stacked != 0).sum(axis=0) <= 1).all(), parent
        np.testing.assert_array_equal(
            stacked.sum(axis=0, dtype=np.float32), matrix[row_of[parent]]
        )
        nonzero += int(np.count_nonzero(matrix[row_of[parent]]))
    assert nonzero >= 4


@pytest.mark.parametrize("hh_chunk", [5, 2])
def test_households_outside_their_states_block_are_named(
    monkeypatch, tmp_path, hh_chunk
) -> None:
    """A household whose district is in no row of its state's block, in the
    first chunk or in a later one (in chunks of two, household 3 is in the
    second)."""

    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    fixtures = _load_fixtures()
    specs = [spec for spec in _cd_surface_specs(fixtures) if spec.name != "cd_0602_agi"]
    # Household 3 is the CA household in district 0602, whose row is missing.
    with pytest.raises(RuntimeError, match=r"household_id \[3\]\) carry state_06_agi"):
        _materialize(
            module, fixtures, release, monkeypatch, tmp_path, specs, hh_chunk=hh_chunk
        )


def test_district_rows_that_name_no_parent_are_materialized_directly(
    monkeypatch, tmp_path
) -> None:
    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    fixtures = _load_fixtures()
    specs = _district_surface(fixtures, parented=False)
    materialized = _materialize(
        module, fixtures, release, monkeypatch, tmp_path, specs, hh_chunk=2
    )
    _assert_equals_the_dense_columns(
        materialized, fixtures, release, specs, monkeypatch
    )
    assert materialized.district_split_check == {
        "district_rows": 0,
        "district_rows_materialized_directly": _DISTRICT_ROWS + 1,
        "district_rows_split": 0,
        "parents": 0,
    }


# ---------------------------------------------------------------------------
# Chunk independence: every chunk and batch size gives the one-chunk matrix
# ---------------------------------------------------------------------------

#: Copies of the nested fixture's five households in :func:`_copied_frame`.
_COPIES = 3
#: An id ``k`` of the fixture becomes ``_ID_STRIDE * k + copy``.
_ID_STRIDE = 4
_COPIED_HOUSEHOLDS = 5 * _COPIES
#: Copy 1 of the fixture's Maryland household 4 moves to New York district
#: 3601, which then has the most households of any district.
_MOVED_HOUSEHOLD_ID = _ID_STRIDE * 4 + 1
#: Declared rows that hold no value in the reference: no household lives in
#: Texas, and no Maryland tax unit of the fixture files jointly with wages.
_EMPTY_ROWS = {
    "cd_4801_agi",
    "state_48_agi",
    "cd_2401_joint_wages",
    "state_24_joint_wages",
}
#: A target whose engine variable the fake engine does not define, so it does
#: not compile and ``materialize_chunked`` drops its row (``sparse_rows``).
_UNCOMPILED_TARGET = "unmodelled_benefit_total"


def _copied_frame(fixtures) -> Frame:
    """Fifteen households: three copies of the nested fixture, ids interleaved.

    - Every id ``k`` of the fixture becomes ``4k + copy``. The fake engine
      computes each value from its record's own id, so the copies' values
      differ.
    - Group tables stay sorted by id, as ``Frame`` requires, so household rows
      cycle through the copies, and a chunk boundary can fall inside a state
      or a district.
    - The person rows are in a fixed shuffled order, so a household's people
      are not adjacent rows.
    - One copied Maryland household moves to New York district 3601. 3601 then
      has the most households, so chunk 0's direct check of one district row
      of each concept picks 3601 rows in a one-chunk run, but 0601 rows in a
      chunk 0 of at most ten households.
    """

    base = fixtures._nested_frame()
    tables = {}
    for entity in base.entities:
        copies = []
        for copy_number in range(_COPIES):
            table = base.table(entity).copy()
            id_columns = [
                column
                for column in table.columns
                if column == f"{entity}_id"
                or (entity == "person" and column.startswith("person_"))
            ]
            table[id_columns] = _ID_STRIDE * table[id_columns] + copy_number
            copies.append(table)
        combined = pd.concat(copies, ignore_index=True)
        if entity == "person":
            order = np.random.default_rng(0).permutation(len(combined))
            combined = combined.iloc[order]
        else:
            combined = combined.sort_values(f"{entity}_id")
        tables[entity] = combined.reset_index(drop=True)
    household = tables["household"]
    moved = household["household_id"] == _MOVED_HOUSEHOLD_ID
    assert int(moved.sum()) == 1
    household.loc[moved, "state_fips"] = 36
    household.loc[moved, "congressional_district_geoid"] = "3601"
    weights = household["household_id"].to_numpy(dtype=np.float64)
    assert len(weights) == _COPIED_HOUSEHOLDS
    return Frame(tables, US_SCHEMA, {"household": Weights(weights, WeightKind.DESIGN)})


def _materialize_layout(
    module,
    fixtures,
    release,
    monkeypatch,
    tmp_path,
    *,
    hh_chunk,
    batch,
):
    """``materialize_chunked`` on :func:`_copied_frame`, with its engine ledger."""

    ledger = _install_fake_materialization(module, fixtures, release, monkeypatch)
    specs = (
        *_cd_surface_specs(fixtures),
        fixtures._variable(_UNCOMPILED_TARGET, base_variable="unmodelled_benefit"),
    )
    materialized = materialize_chunked_from_staging(
        module,
        _copied_frame(fixtures),
        specs,
        tmp_path,
        hh_chunk=hh_chunk,
        batch=batch,
        summary_path=tmp_path / "summary.json",
    )
    return materialized, ledger


def _engine_runs(household_ids, chunk_sizes, batch) -> list[tuple]:
    """Each engine the fake engine should build, in order: its pass and its
    household ids.

    Each chunk runs the base pass, then the one JCT reform family, each over
    consecutive batches of at most ``batch`` of the chunk's households.
    """

    runs = []
    low = 0
    for chunk in chunk_sizes:
        chunk_ids = tuple(int(value) for value in household_ids[low : low + chunk])
        batches = [chunk_ids[start : start + batch] for start in range(0, chunk, batch)]
        runs += [("base", ids) for ids in batches]
        runs += [("reform", ids) for ids in batches]
        low += chunk
    return runs


def _ledger_runs(ledger) -> list[tuple]:
    """The engines the fake engine built: their pass and household ids."""

    return [
        ("base" if run["reform"] is None else "reform", run["households"])
        for run in ledger.constructions
    ]


def _compiled_names(materialized) -> list[str]:
    return [spec.name for spec in materialized.compiled_specs]


def _directly_checked_districts(materialized) -> set[str]:
    """Districts of the rows chunk 0 materialized directly, one per concept."""

    return {
        entry["target"].split("_")[1]
        for entry in materialized.district_split_check["checked"]
    }


#: (hh_chunk, batch, chunk sizes) over the fifteen households.
_CHUNK_LAYOUTS = {
    "one-chunk-several-batches": (15, 4, (15,)),
    "chunk-larger-than-the-frame": (24, 6, (15,)),
    "three-equal-chunks": (5, 5, (5, 5, 5)),
    "five-equal-chunks-one-household-batches": (3, 1, (3,) * 5),
    "uneven-last-chunk": (4, 3, (4, 4, 4, 3)),
    "last-chunk-of-one-household": (7, 2, (7, 7, 1)),
    "uneven-batches-in-uneven-chunks": (6, 4, (6, 6, 3)),
    "one-household-per-chunk": (1, 1, (1,) * 15),
}


@pytest.mark.parametrize(
    ("hh_chunk", "batch", "chunk_sizes"),
    list(_CHUNK_LAYOUTS.values()),
    ids=list(_CHUNK_LAYOUTS),
)
def test_every_chunk_and_batch_size_gives_the_one_chunk_target_matrix(
    monkeypatch, tmp_path, hh_chunk, batch, chunk_sizes
) -> None:
    """The matrix ``materialize_chunked`` returns does not depend on
    ``--hh-chunk`` or ``--batch``.

    The reference is one chunk in one engine batch. Each layout must give the
    same compiled target names in order and the same CSR matrix bit for bit:
    type, shape, and the dtype and bytes of ``data``, ``indices`` and
    ``indptr``, so also the same bytes from ``save_target_matrix``.

    The surface holds district SOI rows split from their state parents, one
    district row that names no parent and no state (materialized directly),
    and a target that does not compile. Chunk 0 also materializes one district
    row of each concept directly, and in a layout of several chunks it picks
    other rows than the reference does.

    This shows that the assembly does not depend on the chunk or batch size.
    The fake engine computes each value from its own record, so it cannot
    show whether policyengine-us formulas read other households;
    ``engine_workflow/us/test_us_acs_local_materialize_chunks.py`` runs the
    real engine on a small frame.
    """

    from test_support.microcosm_build.us_local_materialize_chunks import (
        assert_same_surface,
    )

    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    fixtures = _load_fixtures()
    with_fractional_fake_values(monkeypatch)
    reference, reference_ledger = _materialize_layout(
        module,
        fixtures,
        release,
        monkeypatch,
        tmp_path,
        hh_chunk=_COPIED_HOUSEHOLDS,
        batch=_COPIED_HOUSEHOLDS,
    )
    materialized, ledger = _materialize_layout(
        module, fixtures, release, monkeypatch, tmp_path, hh_chunk=hh_chunk, batch=batch
    )

    # The reference ran one chunk, each engine over every household; the
    # layout ran its chunks, each engine over one batch of a chunk.
    household_ids = _copied_frame(fixtures).table("household")["household_id"]
    assert [stat["households"] for stat in reference.chunk_stats] == [15]
    assert _ledger_runs(reference_ledger) == _engine_runs(
        household_ids, (15,), _COPIED_HOUSEHOLDS
    )
    assert [stat["households"] for stat in materialized.chunk_stats] == list(
        chunk_sizes
    )
    assert _ledger_runs(ledger) == _engine_runs(household_ids, chunk_sizes, batch)
    # Chunk 0's direct check covered other rows than the reference's when the
    # layout has several chunks (0601 against 3601).
    assert "3601" in _directly_checked_districts(reference)
    if len(chunk_sizes) > 1:
        assert _directly_checked_districts(materialized) == {"0601"}
    assert materialized.district_split_check["all_equal"] is True
    assert materialized.district_split_check["district_rows_split"] == _DISTRICT_ROWS

    # No part of the comparison is empty: every household holds a value, every
    # declared row but the two of _EMPTY_ROWS holds one, the uncompiled target
    # is dropped, and float32 rounding changed some values.
    assert np.all(np.diff(reference.matrix.tocsc().indptr) > 0)
    assert _UNCOMPILED_TARGET not in _compiled_names(reference)
    empty = {
        name
        for row, name in enumerate(_compiled_names(reference))
        if reference.matrix[[row]].nnz == 0
    }
    assert empty == _EMPTY_ROWS
    assert np.any(reference.matrix.data % 1 != 0)

    assert_same_surface(
        reference, materialized, label=f"hh_chunk={hh_chunk}, batch={batch}"
    )
    save = module.cd_surface.save_target_matrix
    assert save(tmp_path / "layout.npz", materialized.matrix) == save(
        tmp_path / "reference.npz", reference.matrix
    )


def test_the_chunk_comparison_reports_a_value_read_from_other_households(
    monkeypatch, tmp_path
) -> None:
    """A control: a column that adds how many households its engine holds
    differs between chunk sizes, and the comparison names the column, how
    many households differ, by how much, and the first of them."""

    from test_support.microcosm_build.us_local_materialize_chunks import (
        assert_same_surface,
    )

    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    fixtures = _load_fixtures()
    own_columns = release._base_simulation_household_columns

    def columns_reading_the_whole_batch(frame, target_specs, **options):
        assert options["soi_population"] == "filers"
        columns = own_columns(frame, target_specs, **options)
        columns["tanf"] = columns["tanf"] + frame.n("household")
        return columns

    monkeypatch.setattr(
        release, "_base_simulation_household_columns", columns_reading_the_whole_batch
    )

    def run(hh_chunk):
        materialized, _ = _materialize_layout(
            module,
            fixtures,
            release,
            monkeypatch,
            tmp_path,
            hh_chunk=hh_chunk,
            batch=hh_chunk,
        )
        return materialized

    reference, chunked = run(_COPIED_HOUSEHOLDS), run(5)

    with pytest.raises(
        AssertionError,
        match=(
            r"three chunks: the target matrix differs from the reference run\.\n"
            r"1 target\(s\) hold different values:\n  tanf: 15 household\(s\), "
            r"largest absolute difference 10\.0 \(household 0: "
        ),
    ):
        assert_same_surface(reference, chunked, label="three chunks")


def test_district_rows_without_baseline_populations_are_refused() -> None:
    module = _load_tool_module()
    targets = [
        {
            "name": "cd_0601",
            "family": "irs_soi",
            "congressional_district_geoid": "0601",
        },
        {"name": "state_06", "family": "irs_soi", "state_fips": "06"},
        {"name": "pop", "family": "census_population"},
    ]
    module._attach_pro_rata_populations(targets, {601: 10.0, 602: 30.0})
    module._require_pro_rata_populations(targets)
    assert targets[0]["cd_population"] == 10.0
    assert targets[0]["state_population"] == 40.0
    module._attach_pro_rata_populations(targets, {602: 30.0})
    with pytest.raises(SystemExit, match="1 district SOI target"):
        module._require_pro_rata_populations(targets)


def test_calibration_never_sees_a_held_out_target(monkeypatch, tmp_path) -> None:
    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    import microcosm.calibrate as calibrate_package

    fixtures = _load_fixtures()
    materialized = _materialize(
        module,
        fixtures,
        release,
        monkeypatch,
        tmp_path,
        _cd_surface_specs(fixtures),
        hh_chunk=5,
    )
    records = _sparse_records(module, materialized)
    for record in records:
        if record.get("geography_level") is None and record["family"] == "irs_soi":
            if record.get("congressional_district_geoid"):
                record["geography_level"] = "congressional_district"
                record["cross_grain_parent"] = "agi_amount"
    module.cd_surface.assign_target_roles(records, fraction=0.5)
    held = {record["name"] for record in records if record["role"] == "holdout"}
    assert held, "the fixture must hold something out at 0.5"
    seen: list[set[str]] = []
    real_calibrate = calibrate_package.calibrate

    def spy(frame, targets, **kwargs):
        seen.append({target.name for target in targets})
        return real_calibrate(frame, targets, **kwargs)

    monkeypatch.setattr(calibrate_package, "calibrate", spy)
    frame = fixtures._nested_frame()
    module.calibrate_surface(
        frame,
        module.cd_surface.calibration_target_set(records, materialized.matrix, 5),
        epochs=4,
        epoch_batch=2,
        max_weight_ratio=5.0,
        target_loss_cap=1.0,
        l2_lambda=0.0,
        seed=0,
    )
    assert len(seen) == 2
    trained = {record["name"] for record in records if record["role"] == "train"}
    for names in seen:
        assert names == trained
        assert not names & held


def test_population_rows_match_the_dense_household_size_indicator() -> None:
    module = _load_tool_module()
    households = pd.DataFrame(
        {
            "household_id": [1, 2, 3, 4],
            "state_fips": [6, 6, 36, 6],
            "congressional_district_geoid": [601, 602, 3601, 601],
        }
    )
    size = np.asarray([2.0, 0.0, 3.0, 1.0], dtype=np.float32)
    populations = {
        "state": {6: 100.0, 36: 50.0, 24: 10.0},
        "cd": {601: 60.0, 602: 40.0, 3601: 50.0},
    }
    records, matrix, dropped = module.cd_surface.population_rows(
        households, size, populations, ["state", "cd"]
    )
    assert dropped == ["pop_state_24"]
    assert [record["name"] for record in records] == [
        "pop_state_06",
        "pop_state_36",
        "pop_cd_0601",
        "pop_cd_0602",
        "pop_cd_3601",
    ]
    # pop_cd_0602's only household has no persons: the row stays, empty.
    expected = np.asarray(
        [
            [2, 0, 0, 1],
            [0, 0, 3, 0],
            [2, 0, 0, 1],
            [0, 0, 0, 0],
            [0, 0, 3, 0],
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(matrix.toarray(), expected)
    assert records[2]["state_fips"] == "06"
    assert records[2]["congressional_district_geoid"] == "0601"


@requires_pytables
def test_checkpoint_refuses_changed_bytes_and_dense_predecessors(tmp_path) -> None:
    module = _load_tool_module()
    frame = _load_fixtures()._nested_frame()
    struct = module.extract_struct_tables(frame)
    matrix = sparse.csr_array(np.eye(2, 5, dtype=np.float32))
    specs = [
        TargetSpec(
            name=f"t{i}", entity="household", measure=f"t{i}", value=1.0, source="x"
        )
        for i in range(2)
    ]
    records = [
        {"name": f"t{i}", "value": 1.0, "source": "x", "family": "f", "role": "train"}
        for i in range(2)
    ]
    checkpoint = tmp_path / "ckpt"
    _path, _registry, digests = module.write_lean_checkpoint(
        struct, matrix, specs, records, checkpoint
    )
    identity = _identity(digests, households=5)
    module.load_checkpoint_surface(checkpoint, identity)
    for key, file_name in (
        ("target_registry_sha256", "target_registry.json"),
        ("target_roles_sha256", "target_roles.json"),
    ):
        with pytest.raises(SystemExit, match=f"{file_name} changed"):
            module.load_checkpoint_surface(checkpoint, {**identity, key: "0" * 64})
    with pytest.raises(SystemExit, match="target_matrix.npz changed"):
        module.load_checkpoint_surface(
            checkpoint, {**identity, "target_matrix": {"sha256": "0" * 64}}
        )
    # The lean H5 the calibrator reads is bound too, once the identity has it.
    with_h5 = {**identity, "lean_h5_sha256": digests["lean_h5_sha256"]}
    module.load_checkpoint_surface(checkpoint, with_h5)
    with pytest.raises(SystemExit, match="target_frame_lean.h5 changed"):
        module.load_checkpoint_surface(
            checkpoint, {**with_h5, "lean_h5_sha256": "0" * 64}
        )
    with pytest.raises(ValueError, match="row-aligned"):
        module.write_lean_checkpoint(struct, matrix, specs, records[::-1], checkpoint)
    # Targets that older code saved (before microcosm#1760) carry the retired
    # nesting keys. This code would read no parent from them: refuse them.
    roles_path = checkpoint / module.TARGET_ROLES_FILENAME
    registry_path = checkpoint / "target_registry.json"
    saved_roles, saved_registry = roles_path.read_text(), registry_path.read_text()
    old_roles = json.loads(saved_roles)
    old_roles[1]["state_cd_parent_target_name"] = "t0"
    roles_path.write_text(json.dumps(old_roles))
    with pytest.raises(SystemExit, match="target_roles.json holds the metadata key"):
        module.load_checkpoint_surface(checkpoint)
    roles_path.write_text(saved_roles)
    TargetRegistry(
        [
            specs[0],
            dataclasses.replace(specs[1], metadata={"state_county_share": "0.5"}),
        ],
        country="us",
    ).to_json(registry_path)
    with pytest.raises(SystemExit, match="target_registry.json holds the metadata key"):
        module.load_checkpoint_surface(checkpoint)
    registry_path.write_text(saved_registry)
    module.load_checkpoint_surface(checkpoint, identity)
    (checkpoint / module.TARGET_MATRIX_FILENAME).unlink()
    with pytest.raises(SystemExit, match="predates the sparse target matrix"):
        module.load_checkpoint_surface(checkpoint, identity)


def test_irs_rows_that_older_code_read_from_other_columns_are_refused(tmp_path) -> None:
    """A saved IRS row names its model columns; today's code may read others."""

    cd_surface = _load_tool_module().cd_surface

    def check(concept, **columns):
        metadata = {
            "materializer": "irs_soi_slice",
            "source_variable": concept,
            **columns,
        }
        spec = TargetSpec(
            name=concept,
            entity="household",
            measure=concept,
            value=1.0,
            source="x",
            family="irs_soi",
            metadata=metadata,
        )
        path = tmp_path / "target_registry.json"
        TargetRegistry([spec], country="us").to_json(path)
        saved = TargetRegistry.from_json(path).specs
        cd_surface.refuse_targets_of_older_code(saved, where=path.name)

    check("count")
    check("employment_income", base_variable="irs_employment_income")
    both = "taxable_ira_distributions,taxable_sep_distributions"
    check("ira_distributions", base_variables=both)
    for concept, column in (
        ("ira_distributions", "taxable_ira_distributions"),
        ("employment_income", "employment_income"),
        ("a_concept_this_code_dropped", "x"),
    ):
        with pytest.raises(SystemExit, match=f"{concept} rows.*from {column}.*Re-run"):
            check(concept, base_variable=column)
    wrong = "taxable_ira_distributions,keogh_distributions"
    with pytest.raises(SystemExit, match=f"ira_distributions rows.*from {wrong}"):
        check("ira_distributions", base_variables=wrong)


def test_every_later_stage_refuses_a_run_whose_irs_columns_changed(
    tmp_path, monkeypatch
) -> None:
    """A folder calibrated by older code must not be finished or packaged."""

    module = _load_tool_module()
    staging, registry = tmp_path / "staging.h5", tmp_path / "target_registry.json"
    staging.write_bytes(b"staging")
    args = SimpleNamespace(
        checkpoint_dir=tmp_path,
        staging_h5=staging,
        staging_summary=None,
        out=tmp_path / "out",
        out_h5=tmp_path / "out.h5",
        out_summary=tmp_path / "out.json",
        gate_report=tmp_path / "gates.json",
    )

    def save(columns):
        metadata = {
            "materializer": "irs_soi_slice",
            "source_variable": "ira_distributions",
            "base_variables": columns,
        }
        spec = TargetSpec(
            name="ira",
            entity="household",
            measure="ira",
            value=1.0,
            source="x",
            metadata=metadata,
        )
        TargetRegistry([spec], country="us").to_json(registry)

    def record():
        identity = {
            "soi_mode": "state",
            "staging_sha256": module._sha256(staging),
            "engine_versions": {"policyengine_us": module._installed_engine_version()},
            "target_registry_sha256": module._sha256(registry),
        }
        (tmp_path / "run_identity.json").write_text(json.dumps(identity))
        return identity

    now = "taxable_ira_distributions,taxable_sep_distributions"
    save(now)
    identity = record()
    assert module._verify_run_identity(args) == identity
    # What the stages check before they verify the run.
    (tmp_path / "calibration_summary.json").write_text(
        json.dumps({"calibration_diagnostics": {"status": "available"}})
    )
    monkeypatch.setattr(module, "_repo_code_identity", lambda **_: {})
    monkeypatch.setattr(module, "_require_reviewed_donor_lineage", lambda _: None)

    def refused(message):
        for name in ("do_calibrate", "do_qa", "do_finalize", "do_package"):
            stage = getattr(module, name)
            with pytest.raises(SystemExit, match=message):
                getattr(stage, "__wrapped__", stage)(args)

    save("taxable_ira_distributions")
    record()
    refused("target_registry.json holds ira_distributions rows")
    # A registry put in its place later proves nothing, nor does none at all.
    save(now)
    refused("target_registry.json changed since materialize")
    registry.unlink()
    refused("target_registry.json changed since materialize")
    # Another staging file is the more exact reason.
    staging.write_bytes(b"another")
    refused("Staging H5 does not match")


def test_targets_and_receipts_of_older_code_are_refused() -> None:
    """A stage that resumes on files of older code must not read them in silence."""

    module = _load_tool_module()
    cd_surface = module.cd_surface
    record = {"name": "cd_0601_agi", "family": "irs_soi", "role": "train"}
    spec = TargetSpec(
        name="county_15009__agi",
        entity="household",
        measure="county_15009__agi",
        value=1.0,
        source="x",
        metadata={"county_fips": "15009", "cross_grain_parent": "agi"},
    )
    # Records and specs of this code pass.
    cd_surface.refuse_targets_of_older_code([record, spec], where="targets")
    for key in (
        "state_cd_parent_target_name",
        "state_cd_cd_file_value",
        "state_county_parent_target_name",
        "state_county_cell_members",
    ):
        old_spec = dataclasses.replace(spec, metadata={**spec.metadata, key: "x"})
        for target in ({**record, key: "x"}, old_spec):
            with pytest.raises(SystemExit, match=f"holds the metadata key '{key}'"):
                cd_surface.refuse_targets_of_older_code([record, target], where="t")
    # The district receipt of older code names its factors under other fields.
    new_receipt = {"soi_mode": "state_cd", "soi_surface": {"factor_by_measure": {}}}
    assert module.state_cd_reviewed_limitations(new_receipt)
    for field in cd_surface.RETIRED_SURFACE_RECEIPT_FIELDS:
        old_receipt = {"soi_mode": "state_cd", "soi_surface": {field: {}}}
        with pytest.raises(SystemExit, match="materialized by older code"):
            module.state_cd_reviewed_limitations(old_receipt)
    # Another mode has no district receipt to read.
    assert module.state_cd_reviewed_limitations({"soi_mode": "state"}) == []


def test_holdout_scoring_against_the_pro_rata_baseline() -> None:
    module = _load_tool_module()
    cd_surface = module.cd_surface
    records = [
        {"name": "state_agi", "value": 100.0, "family": "irs_soi", "role": "train"},
        *(
            {
                "name": f"cd_{d}",
                "value": value,
                "family": "irs_soi",
                "geography_level": "congressional_district",
                "state_fips": "06",
                "congressional_district_geoid": d,
                "source_measure_id": "adjusted_gross_income",
                "cross_grain_parent": "state_agi",
                "cd_population": population,
                "state_population": 100.0,
            }
            for d, value, population in (("0601", 70.0, 50.0), ("0602", 30.0, 50.0))
        ),
    ]
    cd_surface.assign_target_roles(records, fraction=0.5)
    for record in records[1:]:
        record["role"] = "holdout"
    # Household 0 is in 0601, household 1 in 0602; each carries AGI 1.
    matrix = sparse.csr_array(np.asarray([[1, 1], [1, 0], [0, 1]], dtype=np.float32))
    baseline = cd_surface.pro_rata_baseline(records, [1, 2])
    np.testing.assert_allclose(baseline, [50.0, 50.0])
    assert baseline.sum() == pytest.approx(records[0]["value"])
    scored = cd_surface.score_cd_holdout(
        records,
        matrix,
        design_weights=np.asarray([50.0, 50.0]),
        final_weights=np.asarray([70.0, 30.0]),
        cap=1.0,
    )
    assert scored["n_targets"] == 2
    assert scored["calibrated"]["mean_abs_rel_error"] == pytest.approx(0.0)
    assert scored["pro_rata_baseline"]["mean_abs_rel_error"] == pytest.approx(
        (20 / 70 + 20 / 30) / 2
    )
    assert scored["calibrated_beats_pro_rata_share"] == 1.0
    assert scored["by_family"]["adjusted_gross_income"]["n_targets"] == 2


def test_weight_origin_counts_copies_of_one_household_once() -> None:
    cd_surface = _load_tool_module().cd_surface
    weights = np.asarray([1.0, 1.0, 2.0, 4.0])
    spine = np.asarray(["asec_puf", "asec_puf", "acs_2024_1yr", "asec_puf"])
    # Rows 0 and 1 are the native and PUF-detail copies of donor household 7;
    # ACS source id 7 is a different household.
    source = np.asarray([7, 7, 7, 9])
    summary = cd_surface.weight_origin_summary(weights, spine=spine, source_id=source)
    assert summary["distinct_households"] == 3
    assert summary["effective_sample_size_distinct_households"] == pytest.approx(
        8.0**2 / (2.0**2 + 2.0**2 + 4.0**2)
    )
    assert summary["effective_sample_size_rows"] == pytest.approx(
        8.0**2 / (1 + 1 + 4 + 16)
    )
    assert summary["weight_share_by_spine"] == {
        "acs_2024_1yr": 0.25,
        "asec_puf": 0.75,
    }


def test_sampling_is_a_rung_and_package_refuses_anything_below_full(
    tmp_path,
) -> None:
    module = _load_tool_module()
    argv = [
        "--stage",
        "materialize",
        "--staging-h5",
        str(tmp_path / "staging.h5"),
        "--feed",
        str(tmp_path / "feed.jsonl"),
        "--checkpoint-dir",
        str(tmp_path / "ckpt"),
    ]
    assert module._parse_args(argv).sample_fraction == 1.0
    assert module._parse_args([*argv, "--sample-fraction", "0.1"]).sample_seed == 578
    with pytest.raises(SystemExit):
        module._parse_args([*argv, "--sample-fraction", "0.3"])
    with pytest.raises(SystemExit):
        module._parse_args([*argv, "--cd-holdout-fraction", "0.6"])
    module._require_full_rung({"sampling": {"sampled": False, "rung": "f100"}})
    with pytest.raises(SystemExit, match="f010 development rung"):
        module._require_full_rung({"sampling": {"sampled": True, "rung": "f010"}})
    with pytest.raises(SystemExit, match="no sampling block"):
        module._require_full_rung({})


def test_full_rung_returns_the_frame_unchanged() -> None:
    cd_surface = _load_tool_module().cd_surface
    frame = _load_fixtures()._nested_frame()
    same, receipt = cd_surface.sample_staging_frame(frame, fraction=1.0, seed=578)
    assert same is frame
    assert receipt["rung"] == "f100"
    assert receipt["sampled"] is False


def test_the_refresh_recipe_reproduces_the_recorded_cd_holdout() -> None:
    """Re-running a recorded recipe draws the recorded holdout, 0 included."""

    import shlex

    module = _load_tool_module()
    assert "--cd-holdout-fraction" not in module.release_refresh_recipe("state", 0.0)
    for fraction in (0.0, 0.1, 0.1234567):
        recipe = module.release_refresh_recipe("state_cd", fraction)
        assert f"--soi-mode state_cd --cd-holdout-fraction {fraction!r} " in recipe
        argv = [
            token.replace("<", "").replace(">", "") for token in shlex.split(recipe)[3:]
        ]
        args = module._parse_args(argv)
        assert module._cd_holdout_fraction(args) == fraction


def test_holdout_needs_the_state_cd_surface(tmp_path) -> None:
    module = _load_tool_module()
    args = SimpleNamespace(
        families="snap,medicaid,soi",
        geographies="state,cd",
        soi_mode="state",
        cd_holdout_fraction=0.1,
    )
    # The refusal comes before any check, so the step runs without the check
    # run it opens for its checks.
    with pytest.raises(SystemExit, match="needs --soi-mode state_cd"):
        module.do_materialize.__wrapped__(args)
    assert module._cd_holdout_fraction(
        SimpleNamespace(soi_mode="state_cd", cd_holdout_fraction=None)
    ) == pytest.approx(0.1)
    assert (
        module._cd_holdout_fraction(
            SimpleNamespace(soi_mode="state", cd_holdout_fraction=None)
        )
        == 0.0
    )


def test_district_exclusions_were_reviewed_against_the_packaged_crosswalk() -> None:
    """A change of the default crosswalk must revisit the exclusions.

    North Carolina's district rows came back with #1043's registry-built
    crosswalk; a regenerated crosswalk, or a default on another plan, needs
    the same review.
    """

    from microcosm.build.us_runtime import (
        default_congressional_district_vintage_crosswalk_path,
    )

    module = _load_tool_module()
    digest = module._sha256(default_congressional_district_vintage_crosswalk_path())
    assert digest == module.cd_surface.STATE_CD_REVIEWED_CROSSWALK_SHA256, (
        "The packaged CD crosswalk changed. Re-check which states' district "
        "rows it maps correctly, update STATE_CD_EXCLUDED_CD_STATES, and re-pin "
        "the reviewed digest."
    )
    assert module.cd_surface.STATE_CD_EXCLUDED_CD_STATES == {}


def _pinned_feed() -> Path:
    import os

    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS")
    if not feed or not Path(feed).exists():
        pytest.skip("MICROCOSM_US_CHRONICLE_FACTS is not set to the pinned feed")
    return Path(feed)


def test_pinned_feed_state_cd_surface_matches_its_contract() -> None:
    """On the pinned feed the ``state_cd`` surface has the documented shape.

    Counts are docs/us-acs-local-soi-target-surface.md's; every district
    block adds up to its Historic Table 2 state parent; each state concept has
    one vintage; every district of North Carolina is bound, and no district
    measure that the compile defers is (microcosm#1760, feed at 13294b93).
    Since 7 December 2026 the filer count binds at the state level too, so its
    district rows nest like the other measures'. Since the move of the SOI
    rows to tax year 2023 (microcosm#1760) the district file is on the 118th
    Congress's plan and has 49 bound measures (no EITC amount). Since
    microcosm#1731 it has 59: wages, taxable income, the child tax credit,
    real estate taxes and limited state and local taxes, returns and amounts,
    left the deferred register; and 60 since the returns with itemized
    deductions compile (microcosm#1731).
    """

    from microcosm.build.us_runtime import target_nesting
    from microcosm.build.us_runtime.fiscal_targets import (
        US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES,
    )

    feed = _pinned_feed()
    module = _load_tool_module()
    surface = module.state_admin_surface(
        feed, ["snap", "medicaid", "soi"], soi_mode="state_cd"
    )
    specs = list(surface.registry.specs)
    receipt = surface.soi_receipt
    soi = [spec for spec in specs if spec.family == "irs_soi"]
    # Since microcosm#1720 the CMS 2024 ACA rows supersede the 102 state SOI
    # premium tax credit rows here too (4,584 and 25,571 before). Since
    # microcosm#1731 the ten measures that left the deferred register add
    # 429 district rows each (20,987 and 25,469 before), and the district
    # file's AGI classes from $100,000 up 2,574 more: three classes, returns
    # and AGI, in 429 districts (25,277 and 29,759 before). The returns with
    # itemized deductions add 51 state rows and 429 district rows
    # (microcosm#1731; 4,482, 27,851 and 32,333 before).
    assert receipt["counts"] == {
        "historic_table_2_state": 4533,
        "cd_file_state": 0,
        "congressional_district": 28280,
        "congressional_district_by_parent_basis": {"historic_table_2": 28280},
        "total": 32813,
    }
    assert len(soi) == 32813
    # SNAP: the 51 state rows each of benefits, households and, since
    # microcosm#1850, persons; Medicaid: the 51 state enrollment rows.
    assert len(specs) == 32813 + 153 + 51
    reconciliation = module.cd_surface.state_parent_reconciliation(soi)
    # 44 states with district rows times 60 measures, less the three blocks
    # that the bridge's bound unbinds, and the 44 states' six blocks of the
    # AGI classes (three classes, returns and AGI; microcosm#1731).
    assert len(reconciliation) == 44 * 60 - 3 + 44 * 6
    assert all(block["ok"] for block in reconciliation)
    state_rows = [
        spec for spec in soi if spec.metadata.get("ledger_geography_level") == "state"
    ]
    keys = [
        (spec.metadata["state_fips"], module.cd_surface.soi_concept_identity(spec))
        for spec in state_rows
    ]
    assert len(keys) == len(set(keys)), "a state concept is bound twice"
    districts = [
        spec
        for spec in soi
        if spec.metadata.get("ledger_geography_level") == "congressional_district"
    ]
    # North Carolina's 14 districts are bound since #1043's crosswalk, in
    # the 60 measures and the six AGI-class rows.
    assert len(
        [spec for spec in districts if spec.metadata["state_fips"] == "37"]
    ) == 14 * (60 + 6)
    assert not [
        spec.name
        for spec in districts
        if spec.metadata["source_measure_id"]
        in US_FISCAL_TARGET_DEFERRED_DISTRICT_MEASURES
    ]
    by_name = {spec.name: spec for spec in soi}
    # A row of the top AGI class names the two state bands whose sum is its
    # control (microcosm#1731); every other district row names one parent.
    parents = {name for spec in districts for name in target_nesting.parents_of(spec)}
    assert all(
        "historic_table_2" in by_name[parent].metadata["ledger_layout_record_set_id"]
        for parent in parents
    )
    assert receipt["sigma"]["targets_with_sigma"] == 0
    # The bridge's bound is measured from each concept's median factor. It
    # unbinds these three district blocks, and only these: the two
    # publications disagree about the state.
    bridge = receipt["bridge"]
    assert bridge["bridge_id"] == "historic_table_2_state_vs_district_file"
    assert bridge["max_factor_shift"] == 0.25
    assert bridge["min_factor_shift"] == -0.2
    assert (bridge["shift_around"], bridge["out_of_bound"]) == ("median", "unbind")
    assert module.cd_surface.STATE_CD_FACTOR_BAND == 1.25
    banded = {
        ("05", "net_capital_gains_amount"),
        ("19", "net_capital_gains_amount"),
        ("36", "rental_royalty_income_amount"),
    }
    assert {(row["state_fips"], row["concept"]) for row in bridge["unbound"]} == banded
    # The QBI deduction pairs across the two files' ids.
    assert receipt["paired_measure_ids"] == {
        "qbi_amount": "qualified_business_income_deduction_amount",
        "qbi_claims": "qualified_business_income_deduction_returns",
    }
    # 44 states carry district rows (51 minus the 7 at-large on the 118th
    # plan), less the bridge's unbound blocks.
    rebase_n = {
        measure: entry["n"] for measure, entry in receipt["factor_by_measure"].items()
    }
    assert len(rebase_n) == 60
    unbound_states = Counter(concept for _state, concept in banded)
    assert {measure: 44 - n for measure, n in rebase_n.items() if n != 44} == dict(
        unbound_states
    )
    assert json.dumps(receipt)  # the receipt is manifest-serializable


def test_the_cd_holdout_hash_is_pinned() -> None:
    """Golden values: a changed hash formula would silently redraw the holdout.

    The US holdout port reuses the same function, so both lines move together.
    """

    from microcosm.build.holdout import hash_holdout_uniform

    salt = _load_tool_module().cd_surface.CD_HOLDOUT_SALT
    assert hash_holdout_uniform("06|eitc", salt=salt) == 0.7980954941465199
    assert (
        hash_holdout_uniform("36|adjusted_gross_income", salt=salt)
        == 0.037229772944579555
    )


def _stratified_frame(donor_sizes: tuple[int, ...]) -> Frame:
    """Two spines x five districts; one weight per stratum (so sums are exact)."""

    from microcosm.frame import WeightKind, Weights

    districts = ["0601", "0602", "3601", "3602", "2401"]
    rows = []
    for spine, sizes in (("acs_2024_1yr", (40,) * 5), ("asec_puf", donor_sizes)):
        for index, (district, size) in enumerate(zip(districts, sizes, strict=True)):
            rows += [
                (spine, district, 10.0 + index + (50 if spine == "asec_puf" else 0))
            ] * size
    n = len(rows)
    ids = np.arange(1, n + 1, dtype=np.int64)
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            **{f"person_{group}_id": ids for group in US_SCHEMA.group_entities},
        }
    )
    tables = {"person": person}
    for group in US_SCHEMA.group_entities:
        tables[group] = pd.DataFrame({f"{group}_id": ids})
    tables["household"] = pd.DataFrame(
        {
            "household_id": ids,
            "household_spine": [row[0] for row in rows],
            "congressional_district_geoid": [row[1] for row in rows],
        }
    )
    weights = np.asarray([row[2] for row in rows])
    return Frame(tables, US_SCHEMA, {"household": Weights(weights, WeightKind.DESIGN)})


def _stratum_mass(frame) -> pd.Series:
    table = frame.table("household").assign(
        weight=frame.weights_for("household").values
    )
    return table.groupby(
        ["household_spine", "congressional_district_geoid"]
    ).weight.sum()


def test_a_rung_keeps_every_drawn_stratum_at_full_mass() -> None:
    """Inverse-rate stratum weights: with one weight per stratum, exact."""

    cd_surface = _load_tool_module().cd_surface
    frame = _stratified_frame(donor_sizes=(8, 8, 8, 8, 8))
    sampled, receipt = cd_surface.sample_staging_frame(frame, fraction=0.25, seed=578)
    assert receipt["rung"] == "f025"
    assert receipt["zero_draw_strata"] == 0
    assert all(
        factor == pytest.approx(1.0, rel=1e-12)
        for factor in receipt["per_spine_normalization_factor"].values()
    )
    pd.testing.assert_series_equal(_stratum_mass(sampled), _stratum_mass(frame))


def test_zero_draw_strata_are_recorded_and_spread_over_their_spine() -> None:
    cd_surface = _load_tool_module().cd_surface
    # The first donor district (3 households) floors to zero draws at f025.
    frame = _stratified_frame(donor_sizes=(3, 8, 8, 8, 8))
    full = _stratum_mass(frame)
    sampled, receipt = cd_surface.sample_staging_frame(frame, fraction=0.25, seed=578)
    assert receipt["zero_draw_strata"] == 1
    lost = full[("asec_puf", "0601")]
    assert receipt["zero_draw_weight_share"] == pytest.approx(lost / full.sum())
    mass = _stratum_mass(sampled)
    assert ("asec_puf", "0601") not in mass.index
    donor_full = full.xs("asec_puf").sum()
    factor = donor_full / (donor_full - lost)
    for district in ("0602", "3601", "3602", "2401"):
        assert mass[("asec_puf", district)] == pytest.approx(
            full[("asec_puf", district)] * factor, rel=1e-12
        )
    assert mass.xs("asec_puf").sum() == pytest.approx(donor_full, rel=1e-12)
    # A spine none of whose strata draws cannot be represented at the rung.
    with pytest.raises(ValueError, match="drew no weight on spine 'asec_puf'"):
        cd_surface.sample_staging_frame(
            _stratified_frame(donor_sizes=(3, 3, 3, 3, 3)), fraction=0.25, seed=578
        )


@requires_pytables
def test_calibration_outputs_are_bound_to_the_materialization(tmp_path) -> None:
    """Resume, the complete shortcut, finalize and package refuse stale evidence."""

    module = _load_tool_module()
    identity = {
        "staging_sha256": "s",
        "target_roles_sha256": "r",
        "target_registry_sha256": "g",
        "target_matrix": {"sha256": "m"},
        "sampling": {"rung": "f100", "sampled": False},
    }
    stamp = module._run_identity_digest(identity)
    assert stamp == module._run_identity_digest(dict(reversed(identity.items())))
    changed = {**identity, "sampling": {"rung": "f010", "sampled": True}}
    assert module._run_identity_digest(changed) != stamp
    module._require_current_calibration(
        identity, {"run_identity_sha256": stamp}, stage="finalize"
    )
    for summary in ({}, {"run_identity_sha256": module._run_identity_digest(changed)}):
        with pytest.raises(SystemExit, match="does not belong to this checkpoint"):
            module._require_current_calibration(identity, summary, stage="package")
    # A pre-sparse identity (no roles digest) stays readable.
    module._require_current_calibration({"staging_sha256": "s"}, {}, stage="finalize")
    assert set(module.CALIBRATION_OUTPUT_FILENAMES) == {
        "weights_latest.npz",
        "calibration_summary.json",
        "calibration_diagnostics.json",
        "county_reliability.json",
        "county_reliability.csv",
        "consumer_export.json",
        "consumer_reviewed_null_fills.json",
        "spine_qa.json",
        "us_snap_caseload_composition_holdout.json",
        "us_snap_state_fit.json",
    }
    # The calibrated H5 and its evidence are bound too: to the materialization,
    # to the summary's weights, and QA to the H5's bytes. Not to a path.
    h5 = tmp_path / "out.h5"
    h5.write_bytes(b"artifact")
    h5_sha = module._sha256(h5)
    weights = np.array([1.0, 2.5, 3.0])
    weights_sha = module._weights_digest(weights)
    assert weights_sha == module._weights_digest(weights.astype(np.float64).copy())
    assert weights_sha != module._weights_digest(weights * (1 + 1e-12))
    export = {
        "run_identity_sha256": stamp,
        "out_h5": str(tmp_path / "elsewhere" / "out.h5"),
        "out_h5_sha256": h5_sha,
        "weights_sha256": weights_sha,
    }
    summary = {"run_identity_sha256": stamp, "weights_sha256": weights_sha}
    qa = {"run_identity_sha256": stamp, "artifact_sha256": h5_sha}
    module._require_current_artifact(
        identity,
        consumer_export=export,
        summary=summary,
        spine_qa=qa,
        out_h5=h5,
        out_h5_sha256=h5_sha,
        stage="package",
    )
    for bad_export, bad_summary, bad_qa, message in (
        ({**export, "run_identity_sha256": "old"}, summary, None, "consumer_export"),
        ({**export, "out_h5_sha256": "0" * 64}, summary, None, "is not the calibrated"),
        # An interrupted recalibration: new H5 and export, the old summary.
        (export, {**summary, "weights_sha256": "old"}, None, "different weights"),
        ({**export, "weights_sha256": None}, summary, None, "different weights"),
        (export, summary, {**qa, "run_identity_sha256": "old"}, "another material"),
        (export, summary, {**qa, "artifact_sha256": "0" * 64}, "certifies other"),
    ):
        with pytest.raises(SystemExit, match=message):
            module._require_current_artifact(
                identity,
                consumer_export=bad_export,
                summary=bad_summary,
                spine_qa=bad_qa,
                out_h5=h5,
                out_h5_sha256=h5_sha,
                stage="package",
            )


def test_resume_refuses_weights_without_the_run_identity_stamp(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    identity = {"staging_sha256": "s", "target_roles_sha256": "r"}
    monkeypatch.setattr(module, "_verify_run_identity", lambda args: identity)
    frame = _load_fixtures()._nested_frame()
    registry = SimpleNamespace(specs=())
    monkeypatch.setattr(
        module,
        "load_checkpoint_surface",
        lambda *a, **k: (
            frame,
            np.ones(5),
            registry,
            [],
            sparse.csr_array((0, 5), dtype=np.float32),
        ),
    )
    monkeypatch.setattr(module.cd_surface, "calibration_target_set", lambda *a, **k: [])
    args = SimpleNamespace(
        checkpoint_dir=checkpoint,
        staging_summary=tmp_path / "staging.summary.json",
        resume=True,
        epochs=10,
        epoch_batch=5,
        max_weight_ratio=5.0,
        target_loss_cap=1.0,
        l2_lambda=0.0,
        l2_basis="record",
        mass_parametrization="projection",
        seed=0,
        target_family_loss_multipliers={},
        # The parser always gives it; calibrate reads it when the checkpoint
        # has no receipt that names its families (microcosm#2055).
        families="snap,medicaid,soi",
    )
    # A current materialization, so the stack's pre-solve refusals pass
    # and the stamp checks below are what refuse.
    _load_release_tool_tests()._record_current_materialization(module, args, identity)
    settings = module._solver_settings(
        args, module.release_target_loss_weights(args, [])[1]
    )
    for saved in (
        {"weights": np.ones(5), "epochs_done": 5, "staging_sha256": "s"},
        {
            "weights": np.ones(5),
            "epochs_done": 5,
            "run_identity_sha256": module._run_identity_digest(
                {**identity, "target_roles_sha256": "other"}
            ),
        },
    ):
        np.savez(checkpoint / "weights_latest.npz", **saved)
        with pytest.raises(SystemExit, match="different materialization"):
            module.do_calibrate(args)
    # A matching stamp under other solver settings is refused too.
    np.savez(
        checkpoint / "weights_latest.npz",
        weights=np.ones(5),
        epochs_done=5,
        run_identity_sha256=module._run_identity_digest(identity),
        solver_settings=json.dumps({**settings, "l2_lambda": 0.1}, sort_keys=True),
    )
    with pytest.raises(SystemExit, match="different solver settings"):
        module.do_calibrate(args)
    # A matching stamp with every epoch done still needs a matching summary.
    np.savez(
        checkpoint / "weights_latest.npz",
        weights=np.ones(5),
        epochs_done=10,
        run_identity_sha256=module._run_identity_digest(identity),
        solver_settings=json.dumps(settings, sort_keys=True),
    )
    (checkpoint / "calibration_summary.json").write_text(
        json.dumps({"run_identity_sha256": "stale"})
    )
    with pytest.raises(SystemExit, match="belongs to another materialization"):
        module.do_calibrate(args)
    # ... including its solver settings.
    (checkpoint / "calibration_summary.json").write_text(
        json.dumps(
            {
                "run_identity_sha256": module._run_identity_digest(identity),
                "solver_settings": {**settings, "seed": 1},
            }
        )
    )
    with pytest.raises(SystemExit, match="solver settings or weights"):
        module.do_calibrate(args)
    # ... and its weights: a summary from before the weights digest would
    # otherwise send --resume round the shortcut forever.
    (checkpoint / "calibration_summary.json").write_text(
        json.dumps(
            {
                "run_identity_sha256": module._run_identity_digest(identity),
                "solver_settings": settings,
            }
        )
    )
    with pytest.raises(SystemExit, match="run without --resume"):
        module.do_calibrate(args)
    # A solve deletes every previous calibration output before it starts, so
    # one that stops part way leaves no evidence describing other weights.
    for name in module.CALIBRATION_OUTPUT_FILENAMES:
        (checkpoint / name).write_text("{}")

    def interrupted(*_args, **_kwargs):
        raise RuntimeError("solver interrupted")

    monkeypatch.setattr(module, "calibrate_surface", interrupted)
    with pytest.raises(RuntimeError, match="interrupted"):
        module.do_calibrate(SimpleNamespace(**{**vars(args), "resume": False}))
    # The recorded SSI/Medicaid, ACA (microcosm#1720) and SNAP (microcosm#1712
    # part B) assignments are materialize outputs, so they stay.
    assert sorted(path.name for path in checkpoint.iterdir()) == sorted(
        [
            "weights_latest.npz",
            module.ACS_SSI_MEDICAID_TAKE_UP_FILENAME,
            module.ACS_ACA_TAKE_UP_FILENAME,
            module.ACS_SNAP_TAKE_UP_FILENAME,
        ]
    )


def test_struct_extraction_refuses_a_frame_whose_shared_column_changed() -> None:
    """The extracted tables are copies, so a later check could not see the change."""

    module = _load_tool_module()
    source = _load_fixtures()._nested_frame()
    shared = source.replace_tables()
    np.add.at(source.table("household")["household_id"].to_numpy(), [0], 1)

    with pytest.raises(SharedColumnChangedError) as raised:
        module.extract_struct_tables(shared)

    assert raised.value.changed_columns == (("household", "household_id"),)

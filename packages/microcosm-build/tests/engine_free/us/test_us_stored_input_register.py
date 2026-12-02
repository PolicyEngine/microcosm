"""Tests split from packages/microcosm-build/tests/test_us_stored_input_register.py."""

# ruff: noqa: F403, F405
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import pytest  # noqa: E402

from microcosm.build.us_runtime.county_vintage import COUNTY_FIPS_2023_COLUMN
from microcosm.data import contract  # noqa: E402
from microcosm.data.contract import (  # noqa: E402
    US_FISCAL_STORED_INPUTS_STAGE,
    US_STORED_INPUTS_EVIDENCE_FILE,
    US_STORED_INPUTS_EVIDENCE_KEY,
    stored_input_evidence_manifest_block,
)
from microcosm.data.stored_inputs import (  # noqa: E402
    _US_ENTITIES,
    CertifiedEngine,
    register_sha256,
    undefined_stored_inputs,
)
from test_support.microcosm_build.us_stored_input_register import *


def test_the_register_spells_the_us_entities_in_schema_order():
    assert _US_ENTITIES == tuple(US_SCHEMA.entities)


def test_every_register_entry_is_a_named_producer_column():
    """The register is exactly the four support provenance columns, the
    base-spine tag and the location-clone index of every US entity, the
    pooled-source provenance columns, microunit's filing-status construction
    column, the PUF capital-gains tail provenance columns, the ACS-native acs_
    amounts and acs_pums's puma_geoid alias. policyengine-us 2.145.3 defines
    the tax-unit role, the parent ids and the federal student loan inputs as
    engine inputs, so they left it."""

    support = {
        column(entity)
        for entity in US_SCHEMA.entities
        for column in (
            support_source_id_column,
            support_channel_column,
            support_clone_index_column,
            spine_source_id_column,
            spine_column,
        )
    }
    tail = {
        puf_tail.PUF_CAPITAL_GAINS_TAIL_APPLIED_COLUMN,
        puf_tail.PUF_CAPITAL_GAINS_TAIL_DONOR_SOURCE_ID_COLUMN,
        puf_tail.PUF_CAPITAL_GAINS_TAIL_DONOR_SYNTHETIC_COLUMN,
        puf_tail.PUF_CAPITAL_GAINS_TAIL_DONOR_FILING_STATUS_COLUMN,
        puf_tail.PUF_CAPITAL_GAINS_TAIL_DONOR_AGI_BAND_COLUMN,
        puf_tail.PUF_CAPITAL_GAINS_TAIL_TRANSFER_WEIGHT_COLUMN,
    }
    construction = {TAX_UNIT_FILING_STATUS_COLUMN}
    location = {location_clone_index_column(entity) for entity in US_SCHEMA.entities}

    assert set(US_STORED_NON_VARIABLE_COLUMNS) == (
        support
        | location
        | set(_POOLED_SOURCE_PROVENANCE_COLUMNS)
        | construction
        | tail
        | _ACS_NATIVE_AMOUNTS
        | {"puma_geoid"}
        | {COUNTY_FIPS_2023_COLUMN}
    )
    assert not set(US_STORED_NON_VARIABLE_COLUMNS) & {
        _TAX_UNIT_ROLE_COLUMN,
        *US_ELIGIBILITY_INPUTS_PARENT_ID_COLUMNS,
        *US_SCF_EDUCATION_DEBT_OUTPUT_COLUMNS,
    }
    assert len(_ACS_NATIVE_AMOUNTS) == 6
    assert location == _LOCATION_CLONE_COLUMNS and len(location) == 6
    # 56 entries before policyengine-us 2.145.3 defined seven of them
    # (the role, the two parent ids, the four student loan inputs), then the
    # six location-clone indexes.
    assert len(US_STORED_NON_VARIABLE_COLUMNS) == 56 - 7 + 6


def test_every_register_reason_names_where_its_column_comes_from():
    expected_owner = {
        **{
            column(entity): "microcosm.build.us_runtime.support_provenance"
            for entity in US_SCHEMA.entities
            for column in (
                support_source_id_column,
                support_channel_column,
                support_clone_index_column,
                spine_source_id_column,
            )
        },
        **{
            spine_column(entity): "microcosm.build.us_runtime.base_pool.spine_column"
            for entity in US_SCHEMA.entities
        },
        **{
            column: "_POOLED_SOURCE_PROVENANCE_COLUMNS"
            for column in _POOLED_SOURCE_PROVENANCE_COLUMNS
        },
        **{column: "_ACS_NATIVE_INPUT_CONTRACTS" for column in _ACS_NATIVE_AMOUNTS},
        "puma_geoid": "microcosm.build.us_runtime.acs_pums",
        COUNTY_FIPS_2023_COLUMN: "microcosm.build.us_runtime.county_vintage",
        TAX_UNIT_FILING_STATUS_COLUMN: (
            "microcosm.frame.units.TAX_UNIT_FILING_STATUS_COLUMN"
        ),
        **{
            location_clone_index_column(entity): (
                "microcosm.build.us_runtime.support_provenance."
                "location_clone_index_column"
            )
            for entity in US_SCHEMA.entities
        },
    }
    for column, owner in expected_owner.items():
        assert owner in US_STORED_NON_VARIABLE_COLUMNS[column], column
    for column in _LOCATION_CLONE_COLUMNS:
        reason = US_STORED_NON_VARIABLE_COLUMNS[column]
        assert (
            "microcosm.build.us_runtime.block_location.clone_frame_for_location"
            in reason
        )
        assert "K > 1 location clones" in reason
        assert "source id and support clone index" in reason
        assert "distinct copy" in reason
        assert reason.endswith("Build lineage, not a model input.")
    for column in US_STORED_NON_VARIABLE_COLUMNS:
        if column.startswith("puf_capital_gains_tail_"):
            assert (
                "microcosm.build.us_runtime.puf_capital_gains_tail"
                in US_STORED_NON_VARIABLE_COLUMNS[column]
            )


def test_the_acs_native_reasons_name_what_the_build_does_with_them():
    """A combined ACS amount's reason lists exactly the engine inputs the ACS
    transfer predicts from it; a housing amount's reason names the inputs the
    build fills instead, and the build fills them that way."""

    by_source = {
        source: feature
        for feature, source in acs_transfer._RECIPIENT_COMBINED_SOURCES.items()
    }
    for column in _ACS_NATIVE_AMOUNTS:
        reason = US_STORED_NON_VARIABLE_COLUMNS[column]
        source_columns = _ACS_NATIVE_INPUT_CONTRACTS[column][1]
        assert f"ACS {source_columns[0]} " in reason
        assert f"times {source_columns[1]}" in reason
        if column in by_source:
            components = acs_transfer._DONOR_COMBINED_COMPONENTS[by_source[column]]
            (named,) = re.findall(r"several inputs \(([^)]*)\)", reason)
            assert sorted(named.replace(" and ", ", ").split(", ")) == sorted(
                components
            )
        else:
            assert _ACS_NATIVE_INPUT_CONTRACTS[column][0] == "household"
            assert "pre_subsidy_rent" in reason
            assert "real_estate_taxes" in reason
    assert set(by_source) < _ACS_NATIVE_AMOUNTS
    assert "pre_subsidy_rent" in acs_transfer._HOUSING_TRANSFER_TARGETS
    assert _ACS_NATIVE_INPUT_CONTRACTS["real_estate_taxes"][1][0] == "TAXAMT"


def test_puma_geoid_is_the_alias_acs_pums_writes_for_puma():
    source = Path(acs_pums.__file__).read_text()

    assert 'household["puma_geoid"] = household["ST"] + household["PUMA"]' in source
    assert 'household["puma"] = household["puma_geoid"].to_numpy()' in source


def test_the_modeled_stored_tables_add_only_the_household_weight(builder):
    stored = builder._export_stored_tables(_frame())

    assert stored["household"] == ("household_id", "household_weight")
    assert stored["person"][-1] == "age"
    assert set(stored) == set(US_SCHEMA.entities)
    assert all(
        stored[entity] == tuple(_frame().table(entity).columns)
        for entity in US_SCHEMA.entities
        if entity != "household"
    )


def test_the_frame_hdf_boundary_fallback_is_read_from_metadata(tmp_path):
    """``put_frame_table`` falls back to pandas' fixed format for a nullable
    Boolean with missing values; the check reads that layout's columns too."""

    pytest.importorskip("tables")
    from microcosm.frame.materialize import put_frame_table

    path = tmp_path / "populace_us_2024.h5"
    spm_unit = pd.DataFrame(
        {
            "spm_unit_id": [1, 2],
            "stale_flag": pd.array([True, None], dtype="boolean"),
        }
    )
    person = pd.DataFrame({"person_id": [1, 2]}, index=pd.Index([5, 6], name="x"))
    with pd.HDFStore(path, mode="w") as store:
        put_frame_table(
            store, "spm_unit", spm_unit, preferred_format="table", data_columns=True
        )
        put_frame_table(
            store, "person", person, preferred_format="table", data_columns=True
        )

    assert h5_stored_tables(path) == {
        "person": ("person_id",),
        "spm_unit": ("spm_unit_id", "stale_flag"),
    }


def test_the_modeled_stored_tables_skip_an_empty_table_like_the_writer(builder):
    tables = {
        "person": pd.DataFrame({"person_id": [1]}),
        "household": pd.DataFrame({"household_id": [1], "household_weight": [2.0]}),
        "family": pd.DataFrame({"family_id": pd.Series([], dtype="int64")}),
    }
    frame = SimpleNamespace(entities=tuple(tables), table=tables.__getitem__)

    assert builder._export_stored_tables(frame) == {
        "person": ("person_id",),
        "household": ("household_id", "household_weight"),
    }


def test_the_gate_refuses_would_claim_wic_by_name(builder, monkeypatch):
    engine = _engine(*_STRUCTURAL)
    monkeypatch.setattr(builder, "installed_us_engine", lambda: engine)

    failures, details = builder._stored_input_gate_failures(
        _frame(would_claim_wic=[True, False], person_source_id=[7, 8]),
        stage="export frame",
    )

    assert len(failures) == 1
    assert failures[0].startswith(
        "Stored model inputs failed (export frame): stored column "
        "'would_claim_wic' (person table)"
    )
    assert details["evaluated"] is True
    assert details["refused"] == ["would_claim_wic"]
    assert details["registered_non_variables"] == ["person_source_id"]
    assert details["engine"] == "policyengine-us 2.2.1"
    assert len(details["register_sha256"]) == 64


def test_the_gate_passes_the_live_name(builder, monkeypatch):
    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))

    failures, details = builder._stored_input_gate_failures(
        _frame(takes_up_wic_if_eligible=[True, False]), stage="export frame"
    )

    assert failures == []
    assert details["refused"] == []


def test_the_gate_grades_the_materialized_household_weight(builder, monkeypatch):
    """The gate grades what the writer stores, not only the frame's columns:
    an engine without ``household_weight`` refuses the column the writer adds."""

    engine = _engine(*(name for name in _STRUCTURAL if name != "household_weight"))
    monkeypatch.setattr(builder, "installed_us_engine", lambda: engine)

    failures, _ = builder._stored_input_gate_failures(_frame(), stage="export frame")

    assert [line.split("'")[1] for line in failures] == ["household_weight"]


def test_the_gate_fails_closed_without_an_engine(builder, monkeypatch):
    def missing():
        raise ImportError("No module named 'policyengine_us'")

    monkeypatch.setattr(builder, "installed_us_engine", missing)

    failures, details = builder._stored_input_gate_failures(
        _frame(), stage="export frame"
    )

    assert len(failures) == 1
    assert "cannot be imported" in failures[0]
    assert details["evaluated"] is False


# ---------------------------------------------------------------------------
# Location clones: the register binds the column clone_frame_for_location
# writes, and the gate passes a location-cloned export
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("clones", [2, 3])
def test_every_location_entry_is_the_column_clone_frame_for_location_writes(clones):
    """Bound to the live producer: cloning adds exactly one column to every
    entity table, the helper's name for that entity, and the register lists
    exactly those names. Each carries the copy's index k in 0..K-1, and its
    unit's clones are adjacent."""

    frame = _frame()
    cloned = clone_frame_for_location(frame, clones)

    written = set()
    for entity in US_SCHEMA.entities:
        added = set(cloned.table(entity).columns) - set(frame.table(entity).columns)
        assert added == {location_clone_index_column(entity)}
        assert added == {f"{entity}_location_clone_index"}
        (column,) = added
        assert column in US_STORED_NON_VARIABLE_COLUMNS
        np.testing.assert_array_equal(
            cloned.table(entity)[column].to_numpy(),
            np.tile(np.arange(clones), len(frame.table(entity))),
        )
        written |= added
    assert written == _LOCATION_CLONE_COLUMNS
    assert written == {
        column
        for column in US_STORED_NON_VARIABLE_COLUMNS
        if column.endswith("_location_clone_index")
    }


def test_a_k1_clone_writes_no_location_column():
    frame = _frame()

    assert clone_frame_for_location(frame, 1) is frame
    assert not any(
        column in _LOCATION_CLONE_COLUMNS
        for entity in US_SCHEMA.entities
        for column in frame.table(entity).columns
    )


@pytest.mark.parametrize("clones", [2, 3])
def test_the_gate_passes_a_location_cloned_export(builder, monkeypatch, clones):
    """The Route A pre-export gate on a location-cloned frame: no failure, the
    six location columns read as registered non-variables, and the modeled
    stored tables carry each entity's location column."""

    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))
    frame = _frame(takes_up_wic_if_eligible=[True, False])
    cloned = clone_frame_for_location(frame, clones)

    failures, details = builder._stored_input_gate_failures(
        cloned, stage="export frame"
    )

    assert failures == []
    assert details["evaluated"] is True
    assert details["refused"] == []
    assert details["registered_non_variables"] == sorted(_LOCATION_CLONE_COLUMNS)
    assert details["stored_columns"] == len(_STRUCTURAL) + 6
    stored = builder._export_stored_tables(cloned)
    assert stored == _cloned_stored_tables(
        builder._export_stored_tables(frame), clones
    )
    assert stored["household"] == (
        "household_id",
        "household_location_clone_index",
        "household_weight",
    )
    assert (
        stored_input_failures(stored, engine=_engine(*_STRUCTURAL)) == []
    ), "the rule itself, as the post-write check applies it, passes too"


def test_the_gate_passes_the_location_columns_with_support_provenance(
    builder, monkeypatch
):
    """A support-cloned, then location-cloned export stores all three copy
    keys (source id, support clone index, location clone index); each is a
    registered non-variable and none is refused."""

    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))
    cloned = clone_frame_for_location(_k1_gate_frames()["provenance"], 2)

    failures, details = builder._stored_input_gate_failures(
        cloned, stage="export frame"
    )

    assert failures == []
    assert details["registered_non_variables"] == sorted(
        {"person_source_id", "person_support_channel", "person_support_clone_index"}
        | _LOCATION_CLONE_COLUMNS
    )


@pytest.mark.parametrize("clones", [2, 3, 4])
def test_location_cloning_commutes_with_the_gate(builder, monkeypatch, clones):
    """Differential: on every K = 1 golden frame, the gate's reading of the
    K-cloned frame is the K = 1 reading with only the location columns added.
    The failure lines are identical (so a stale input is still refused, once
    and by name) and no location column is refused."""

    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))
    frames = _k1_gate_frames()
    k1 = _gate_readings(builder, frames)
    cloned = _gate_readings(
        builder,
        {name: clone_frame_for_location(frame, clones) for name, frame in frames.items()},
    )

    for name, reading in k1.items():
        after = cloned[name]
        assert after["failures"] == reading["failures"], name
        assert after["details"]["refused"] == reading["details"]["refused"], name
        assert after["details"]["registered_non_variables"] == sorted(
            set(reading["details"]["registered_non_variables"])
            | _LOCATION_CLONE_COLUMNS
        ), name
        assert after["details"]["stored_columns"] == (
            reading["details"]["stored_columns"] + 6
        ), name
        assert after["stored"] == {
            entity: list(columns)
            for entity, columns in _cloned_stored_tables(
                reading["stored"], clones
            ).items()
        }, name
    assert [line.split("'")[1] for line in cloned["stale"]["failures"]] == [
        "would_claim_wic"
    ]


def test_the_gate_reading_at_k1_matches_the_pre_change_golden(builder, monkeypatch):
    """At K = 1 the six location entries move one field of the gate's reading.
    The modeled stored tables, failure lines and other details hash to the
    value computed on the tree before the entries (see
    ``_K1_GATE_READINGS_SHA256``), and ``register_sha256`` is the current
    register's digest."""

    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))
    frames = {
        name: clone_frame_for_location(frame, 1)
        for name, frame in _k1_gate_frames().items()
    }

    assert _canonical_sha256(_gate_readings(builder, frames)) == (
        _K1_GATE_READINGS_SHA256
    )
    for frame in frames.values():
        _, details = builder._stored_input_gate_failures(frame, stage="export frame")
        assert details["register_sha256"] == register_sha256()


@pytest.mark.parametrize(
    "stray",
    [
        "location_clone_index",
        "location_clone_id",
        "person_location_clone_id",
        "person_location_clone_index_2",
        "benunit_location_clone_index",
    ],
)
def test_the_gate_refuses_a_location_column_the_register_does_not_name(
    builder, monkeypatch, stray
):
    """Fail closed: the register lists six exact names, not a pattern. A
    location-like column under any other name (the per-draw location table's
    own ``location_clone_index`` and ``location_clone_id``, a misspelling, a
    non-US entity) is refused by name on a location-cloned export."""

    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))
    cloned = clone_frame_for_location(_frame(**{stray: [0, 1]}), 2)

    failures, details = builder._stored_input_gate_failures(
        cloned, stage="export frame"
    )

    assert [line.split("'")[1] for line in failures] == [stray]
    assert details["refused"] == [stray]
    assert stray not in US_STORED_NON_VARIABLE_COLUMNS


def test_the_gate_refuses_a_renamed_location_column(builder, monkeypatch):
    """A location-cloned household table whose index column is stored under
    the location table's name is refused, and the five correctly named
    entity columns still pass."""

    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))
    cloned = clone_frame_for_location(_frame(), 2)
    tables = {entity: cloned.table(entity).copy() for entity in cloned.entities}
    tables["household"] = tables["household"].rename(
        columns={"household_location_clone_index": "location_clone_index"}
    )
    renamed = Frame(
        tables,
        US_SCHEMA,
        {"household": cloned.weights_for("household")},
        cloned.strata,
    )

    failures, details = builder._stored_input_gate_failures(
        renamed, stage="export frame"
    )

    assert details["refused"] == ["location_clone_index"]
    assert len(failures) == 1 and "(household table)" in failures[0]
    assert details["registered_non_variables"] == sorted(
        _LOCATION_CLONE_COLUMNS - {"household_location_clone_index"}
    )


def test_the_post_write_check_passes_a_location_cloned_file(
    builder, monkeypatch, tmp_path
):
    """The written H5 of a location-cloned export earns the gate's clean
    verdict (the file's stored tables modeled as the gate modeled them)."""

    cloned = clone_frame_for_location(_frame(), 2)
    written = builder._export_stored_tables(cloned)

    assert (
        _post_write_check(
            builder,
            monkeypatch,
            tmp_path,
            written,
            {"evaluated": True, "refused": []},
        )
        is None
    )


def test_the_post_write_check_passes_the_verdict_the_gate_reached(
    builder, monkeypatch, tmp_path
):
    """Equal refused sets pass: a stale column the gate refused (and evidence
    mode then owned) or a clean file the gate passed."""

    refused = {"evaluated": True, "refused": ["would_claim_wic"]}
    passed = {"evaluated": True, "refused": []}

    assert _post_write_check(builder, monkeypatch, tmp_path, _STALE, refused) is None
    assert _post_write_check(builder, monkeypatch, tmp_path, _CLEAN, passed) is None


@pytest.mark.parametrize(
    ("written", "gate_refused", "named"),
    [
        # The written file refuses a column the gate never refused.
        (_STALE, [], "would_claim_wic"),
        # The gate refused a column the written file does not store, so the
        # written file refuses less: the model no longer matches the writer.
        (_CLEAN, ["would_claim_wic"], "would_claim_wic"),
        # The two refuse different columns.
        (_STALE, ["medicare_part_b_premiums"], "medicare_part_b_premiums"),
    ],
)
def test_the_post_write_check_reports_a_verdict_the_gate_did_not_reach(
    builder, monkeypatch, tmp_path, written, gate_refused, named
):
    mismatch = _post_write_check(
        builder,
        monkeypatch,
        tmp_path,
        written,
        {"evaluated": True, "refused": gate_refused},
    )

    assert mismatch is not None
    assert mismatch.startswith("Stored-input gate premise failed")
    assert named in mismatch
    assert "_export_stored_tables no longer matches" in mismatch
    # A premise failure is not a gate verdict: evidence mode cannot convert it
    # (test_evidence_mode_conversion_is_pinned_structurally keys on this text).
    assert "Release gates failed" not in mismatch


def test_the_post_write_check_grades_the_file_when_the_gate_could_not(
    builder, monkeypatch, tmp_path
):
    """In evidence mode an owned "could not evaluate" line lets the write
    happen. The written file is graded anyway: it must refuse nothing, since
    no refusal of any column was reviewed."""

    unevaluated = {"evaluated": False, "error": "KeyError: 'household'"}

    assert (
        _post_write_check(builder, monkeypatch, tmp_path, _CLEAN, unevaluated) is None
    )
    mismatch = _post_write_check(builder, monkeypatch, tmp_path, _STALE, unevaluated)
    assert mismatch is not None
    assert mismatch.startswith("Stored-input gate premise failed")
    assert "['would_claim_wic']" in mismatch
    assert "never graded them" in mismatch
    assert "KeyError: 'household'" in mismatch
    assert "Release gates failed" not in mismatch


@pytest.mark.parametrize("evaluated", [True, False])
def test_the_post_write_check_reports_a_file_it_cannot_grade(
    builder, monkeypatch, tmp_path, evaluated
):
    """An H5 the check cannot list, or an engine it cannot import, is reported
    rather than passed, whatever the gate reached."""

    from microcosm.data.stored_inputs import StoredTableLayoutError

    def unreadable(path):
        raise StoredTableLayoutError("table 'person' stores ['values_block_0']")

    def missing():
        raise ImportError("No module named 'policyengine_us'")

    pre_export = {"evaluated": evaluated, "refused": [], "error": "no engine"}
    path = tmp_path / "populace_us_2024.h5"
    monkeypatch.setattr(builder, "installed_us_engine", lambda: _engine(*_STRUCTURAL))
    monkeypatch.setattr(builder, "h5_stored_tables", unreadable)
    layout = builder._written_stored_input_verdict_mismatch(path, pre_export)
    monkeypatch.setattr(builder, "installed_us_engine", missing)
    engine = builder._written_stored_input_verdict_mismatch(path, pre_export)

    for mismatch, reason in (
        (layout, "StoredTableLayoutError"),
        (engine, "ImportError"),
    ):
        assert mismatch is not None
        assert mismatch.startswith("Stored-input gate premise failed")
        assert "cannot be graded" in mismatch
        assert reason in mismatch


def test_main_runs_the_gate_in_the_batch_and_checks_the_written_h5(builder):
    """The wiring in ``_main``, by AST structure: the gate runs once, and its
    failures join ``terminal_gate_failures`` unconditionally (statements of
    ``_main``'s own body, under no ``if``, loop or ``try``), before the
    batched raise's ``if terminal_gate_failures:`` block. The H5 write comes
    after that block; the post-write check and its ``raise RuntimeError``
    (on a green build; a failed build records the failure with its release
    gate failures) come right after the write and before the build record,
    the only way into certification, where the post-export scorer opens
    (microcosm#1585 item 11, PR 4a). The behaviour of both aborts is
    pinned through
    ``_main`` itself by the ``stored_input_*`` modes of
    ``test_main_writes_diagnostics_before_post_calibration_gate_failure``."""

    source = Path(builder.__file__).read_text()
    tree = ast.parse(source)
    main = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    )
    body = main.body

    def position(predicate, description):
        matches = [index for index, node in enumerate(body) if predicate(node)]
        assert len(matches) == 1, f"{description}: {matches}"
        return matches[0]

    def calls(node, name):
        return any(
            isinstance(inner, ast.Call)
            and (
                (isinstance(inner.func, ast.Name) and inner.func.id == name)
                or (isinstance(inner.func, ast.Attribute) and inner.func.attr == name)
            )
            for inner in ast.walk(node)
        )

    def assigned_from(node, name):
        return isinstance(node, ast.Assign) and calls(node.value, name)

    def site_call(value, name):
        # A check may run inside its gate battery shadow site (microcosm#1585
        # item 11): `shadow_value` evaluates the lambda it is given at once
        # and returns its value, so the check still runs once, here.
        if isinstance(value, ast.Call) and ast.unparse(value.func) == "shadow_value":
            thunk = value.args[1]
            assert isinstance(thunk, ast.Lambda) and not thunk.args.args
            value = thunk.body
        assert isinstance(value, ast.Call) and ast.unparse(value.func) == name
        return value

    gate = position(
        lambda node: assigned_from(node, "_stored_input_gate_failures"),
        "stored-input gate assignment",
    )
    (target,) = body[gate].targets
    assert isinstance(target, ast.Tuple)
    failures_name = target.elts[0].id
    details_name = target.elts[1].id
    gate_call = site_call(body[gate].value, "_stored_input_gate_failures")
    assert {kw.arg: ast.unparse(kw.value) for kw in gate_call.keywords} == {
        "stage": "US_FISCAL_STORED_INPUTS_STAGE"
    }

    joined = position(
        lambda node: (
            isinstance(node, ast.Expr)
            and ast.unparse(node) == f"terminal_gate_failures.extend({failures_name})"
        ),
        "unconditional join of the gate's failures",
    )
    batched = position(
        lambda node: (
            isinstance(node, ast.If)
            and ast.unparse(node.test) == "terminal_gate_failures"
            # The refusal carries its failures and writes the "Release gates
            # failed: " message itself (microcosm#1135).
            and "_BuildFailedReleaseGatesError(terminal_gate_failures)"
            in (ast.get_source_segment(source, node) or "")
        ),
        "batched pre-export raise",
    )
    write = position(
        lambda node: (
            isinstance(node, ast.Expr)
            and ast.unparse(node)
            == "release_engine.write_dataset(export_frame, dataset_path, period=PERIOD)"
        ),
        "H5 write",
    )
    premise = position(
        lambda node: assigned_from(node, "_written_stored_input_verdict_mismatch"),
        "post-write check",
    )
    (premise_name,) = (target.id for target in body[premise].targets)
    check_call = site_call(
        body[premise].value, "_written_stored_input_verdict_mismatch"
    )
    assert [ast.unparse(arg) for arg in check_call.args] == [
        "dataset_path",
        details_name,
    ]
    abort = position(
        lambda node: (
            isinstance(node, ast.If)
            and ast.unparse(node.test) == f"{premise_name} is not None"
        ),
        "post-write abort",
    )
    # Green build or not, the written file's premise failure is recorded with
    # the release-gate failures, so the record is still written, marks the
    # H5 failed and the refusal names it (microcosm#1585 item 11, PR 4a; review
    # of #1672). It is listed apart as well, since no tier certifies it.
    assert not body[abort].orelse
    assert [ast.unparse(statement) for statement in body[abort].body] == [
        f"artifact_integrity_failures.append({premise_name})",
        f"terminal_gate_failures.append({premise_name})",
    ]
    scorer = position(
        lambda node: assigned_from(node, "_write_us_build_record"),
        "build record",
    )
    assert not any(calls(node, "_open_post_export_scorer") for node in body)
    certify = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_certify_us_build"
    )
    assert calls(certify, "_open_post_export_scorer")

    assert gate < joined < batched < write < premise < abort < scorer
    assert premise == write + 1 and abort == premise + 1
    assert sum(calls(node, "_stored_input_gate_failures") for node in body) == 1

    # microcosm#1034: the verdict is written as gate evidence by one
    # unconditional statement right after the stale-evidence clear (so the
    # file is this run's own) and before the batched raise (so a refused run
    # keeps it too), from exactly the gate's failures and details.
    clear = position(
        lambda node: (
            isinstance(node, ast.For)
            and ast.unparse(node.iter) == "US_RELEASE_GATE_EVIDENCE_FILES.values()"
        ),
        "stale gate-evidence clear",
    )
    evidence = position(
        lambda node: (
            isinstance(node, ast.Expr)
            and calls(node, "_record_stored_inputs_gate_evidence")
        ),
        "stored-input gate evidence",
    )
    evidence_call = body[evidence].value
    assert [ast.unparse(arg) for arg in evidence_call.args] == ["release_dir"]
    assert {kw.arg: ast.unparse(kw.value) for kw in evidence_call.keywords} == {
        "failures": failures_name,
        "details": details_name,
        "telemetry": "terminal_batch_telemetry",
    }
    assert gate < joined < clear < evidence < batched
    assert evidence == clear + 1
    assert sum(calls(node, "_record_stored_inputs_gate_evidence") for node in body) == 1


# ---------------------------------------------------------------------------
# The verdict as release evidence (microcosm#1034)
# ---------------------------------------------------------------------------


class _Telemetry:
    """A telemetry sink that records attached artifacts."""

    def __init__(self):
        self.attached: list[tuple[str, Path]] = []

    def attach_artifact(self, label, path):
        self.attached.append((label, Path(path)))


def test_the_tool_binds_the_contracts_evidence_file(builder):
    """Lockstep: the registry entry the tool binds and uploads is the key and
    file the publisher requires."""
    assert (
        builder.US_RELEASE_GATE_EVIDENCE_FILES[US_STORED_INPUTS_EVIDENCE_KEY]
        == US_STORED_INPUTS_EVIDENCE_FILE
    )


@pytest.mark.parametrize(
    ("failures", "details"),
    [
        ([], {"evaluated": True, "engine": "policyengine-us 2.2.1", "refused": []}),
        (
            ["Stored model inputs failed (export frame): stored column 'x_y' ..."],
            {"evaluated": True, "engine": "policyengine-us 2.2.1", "refused": ["x_y"]},
        ),
        (
            ["Stored model inputs failed (export frame): no engine"],
            {"evaluated": False},
        ),
    ],
    ids=["passed", "refused", "not-evaluated"],
)
def test_the_evidence_file_is_the_gates_verdict(builder, tmp_path, failures, details):
    """The file carries the gate's lines and details verbatim, passes exactly
    when there are no lines, is never waived, names its stage, is written
    deterministically, and is attached to the run's telemetry."""
    telemetry = _Telemetry()

    payload = builder._record_stored_inputs_gate_evidence(
        tmp_path, failures=failures, details=details, telemetry=telemetry
    )

    path = tmp_path / US_STORED_INPUTS_EVIDENCE_FILE
    assert payload == {
        "schema_version": 1,
        "enforced": True,
        "checked_at_stage": US_FISCAL_STORED_INPUTS_STAGE,
        "stored_inputs": {
            "passed": failures == [],
            "failures": failures,
            "details": details,
        },
    }
    assert path.read_text() == json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert telemetry.attached == [(US_STORED_INPUTS_EVIDENCE_KEY, path)]
    assert builder._stored_inputs_manifest_block(
        tmp_path, dataset_sha256="d" * 64
    ) == stored_input_evidence_manifest_block(payload, dataset_sha256="d" * 64)


def _hypothesis():
    pytest.importorskip("hypothesis")
    import hypothesis
    from hypothesis import strategies as st

    return hypothesis, st


#: Columns a writer might store: engine variables, register entries, stale
#: inputs no engine here defines, and names outside the naming convention.
_ENGINE_POOL = ("age", "person_id", "household_weight", "takes_up_wic_if_eligible")
_COLUMN_POOL = (
    *_ENGINE_POOL,
    "person_source_id",
    "source_year",
    "would_claim_wic",
    "medicare_part_b_premiums",
    "A_AGE",
    "_scratch",
)


def test_property_the_publisher_accepts_the_gates_evidence_exactly_when_it_should(
    builder, tmp_path_factory
):
    """For all stored tables and engines, the evidence the tool writes from
    its own gate is a verdict the publisher accepts at the evidence tier, is
    accepted at the certified tier if and only if the gate evaluated and
    refused nothing, names as refused exactly the rule's refusal
    (undefined_stored_inputs), and projects to the manifests' block for the
    pinned H5: producer and contract agree."""
    hypothesis, st = _hypothesis()
    tables = st.dictionaries(
        st.sampled_from(_US_ENTITIES),
        st.lists(st.sampled_from(_COLUMN_POOL), max_size=5, unique=True).map(tuple),
        max_size=3,
    )

    @hypothesis.settings(max_examples=150, deadline=None)
    @hypothesis.given(
        stored=tables,
        variables=st.sets(st.sampled_from(_ENGINE_POOL)),
        version=st.sampled_from(["2.2.1", "2.3.0", "1.764.6"]),
        listable=st.booleans(),
    )
    def check(stored, variables, version, listable):
        engine = CertifiedEngine(
            label=f"policyengine-us {version}", variables=frozenset(variables)
        )

        def export_tables(frame):
            if not listable:
                raise KeyError("person")
            return stored

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(builder, "installed_us_engine", lambda: engine)
            patch.setattr(builder, "_export_stored_tables", export_tables)
            failures, details = builder._stored_input_gate_failures(
                None, stage=US_FISCAL_STORED_INPUTS_STAGE
            )
        release_dir = tmp_path_factory.mktemp("evidence")
        payload = builder._record_stored_inputs_gate_evidence(
            release_dir, failures=failures, details=details, telemetry=_Telemetry()
        )
        written = json.loads((release_dir / US_STORED_INPUTS_EVIDENCE_FILE).read_text())
        assert written == payload

        certified = contract._stored_input_evidence_payload_failures(
            written, engine_label=engine.label, evidence_tier=False
        )
        evidence = contract._stored_input_evidence_payload_failures(
            written, engine_label=engine.label, evidence_tier=True
        )

        columns = {column for names in stored.values() for column in names}
        refused = list(
            undefined_stored_inputs(columns, engine_variables=engine.variables)
        )
        assert evidence == []
        assert (certified == []) == (listable and refused == [])
        if listable:
            assert written["stored_inputs"]["details"]["refused"] == refused
        block = builder._stored_inputs_manifest_block(
            release_dir, dataset_sha256="d" * 64
        )
        assert block == stored_input_evidence_manifest_block(
            written, dataset_sha256="d" * 64
        )

    check()


def test_property_evidence_names_another_engine_and_is_refused(
    builder, tmp_path_factory
):
    """For all gate verdicts, evidence graded against one engine is refused
    against a release whose built-with engine is another: the verdict counts
    only for the engine the release records."""
    hypothesis, st = _hypothesis()

    @hypothesis.settings(max_examples=60, deadline=None)
    @hypothesis.given(
        graded=st.sampled_from(["2.2.1", "2.3.0"]),
        built_with=st.sampled_from(["2.2.1", "2.3.0", "1.764.6"]),
    )
    def check(graded, built_with):
        engine = CertifiedEngine(
            label=f"policyengine-us {graded}", variables=frozenset(_ENGINE_POOL)
        )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(builder, "installed_us_engine", lambda: engine)
            patch.setattr(builder, "_export_stored_tables", lambda frame: {})
            failures, details = builder._stored_input_gate_failures(
                None, stage=US_FISCAL_STORED_INPUTS_STAGE
            )
        payload = builder._record_stored_inputs_gate_evidence(
            tmp_path_factory.mktemp("engine"),
            failures=failures,
            details=details,
            telemetry=_Telemetry(),
        )

        verdict = contract._stored_input_evidence_payload_failures(
            payload,
            engine_label=f"policyengine-us {built_with}",
            evidence_tier=False,
        )

        assert (verdict == []) == (graded == built_with)

    check()


@pytest.mark.parametrize("error", [ImportError(), ValueError("")])
def test_an_ungraded_gate_names_its_reason_even_without_a_message(
    builder, tmp_path, error
):
    """A gate that cannot evaluate records the exception's type with its
    message, so an empty message still leaves evidence the evidence-tier
    contract accepts (it requires a non-empty reason) rather than a release
    refused on its own evidence."""

    def fail(*args, **kwargs):
        raise error

    with pytest.MonkeyPatch.context() as patch:
        if isinstance(error, ImportError):
            patch.setattr(builder, "installed_us_engine", fail)
            patch.setattr(builder, "_export_stored_tables", lambda frame: {})
        else:
            patch.setattr(builder, "_export_stored_tables", fail)
        failures, details = builder._stored_input_gate_failures(
            None, stage=US_FISCAL_STORED_INPUTS_STAGE
        )
    payload = builder._record_stored_inputs_gate_evidence(
        tmp_path, failures=failures, details=details, telemetry=_Telemetry()
    )

    assert details == {"evaluated": False, "error": f"{type(error).__name__}: "}
    assert (
        contract._stored_input_evidence_payload_failures(
            payload, engine_label="policyengine-us 2.2.1", evidence_tier=True
        )
        == []
    )

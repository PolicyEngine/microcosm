"""Unit tests for the pure parts of tools/build_us_acs_local_release.py."""

from __future__ import annotations

import ast
import copy
import functools
import gc
import hashlib
import importlib.util
import inspect
import json
import os
import re
import shlex
import subprocess
import sys
import textwrap
import tracemalloc
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from microcosm.build.gates import GateResult
from microcosm.build.us_runtime import spm_measurement_gate, stored_builds
from microcosm.build.us_runtime.acs_local_dependent_income import (
    ACS_LOCAL_DEPENDENT_INCOME_METHOD,
)
from microcosm.build.us_runtime.acs_local_reviewed_fill_consumers import (
    load_reviewed_fill_consumer_register,
    reviewed_fill_register_failures,
    reviewed_fill_register_sha256,
)
from microcosm.build.us_runtime.org_wages import (
    US_ORG_OCCUPATION_AND_WORK_EXPERIENCE_OUTPUT_COLUMNS,
)
from microcosm.data import stored_inputs
from microcosm.data.build_folder_manifests import publication_commands
from test_support.microcosm_build.prepared_engine_views import EngineViewPreparations
from test_support.microcosm_build.stored_build_fixtures import (
    us_local_area_rows,
    write_us_local_area_build,
)
from test_support.microcosm_build.us_acs_local_release_tool import (
    load_staging_builder_module,
    load_tool_module,
    no_formula_outputs_or_reviewed_nulls,
    open_local_check_run,
    save_passing_local_check_results,
    staging_households_of,
    take_up_engine_runs,
    unused_take_up_engine_runs,
)
from test_support.microcosm_build.us_local_gate_thresholds import (
    with_declared_thresholds,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")

#: The sampling block a full-scale materialize records in run_identity.json.
_FULL_RUNG = {"sample_fraction": 1.0, "rung": "f100", "sampled": False}

# Tests that write real H5 bytes go through pandas' HDFStore, which needs
# pytables; the base wheel gate installs the shards without it.
requires_pytables = pytest.mark.skipif(
    importlib.util.find_spec("tables") is None,
    reason="requires pytables (the build environment)",
)


#: The stored-input contract's real entry points, kept before the autouse
#: fixture below replaces them, for the tests that pin the contract itself.
_REAL_REQUIRE_H5_STORED_INPUTS = stored_inputs.require_h5_stored_inputs
#: A policyengine-us stand-in for the package stage's stored-input contract.
#: The package-stage tests model a release built with policyengine-us 2.2.1,
#: the label their release fixtures record too: a fixed stand-in, not the
#: register's reviewed engine (``_REVIEWED_ENGINE`` below). The stored-input
#: register follows the locked engine, 2.145.3, which defines
#: tax_unit_role_input as an input (policyengine-us#9617), so the stand-in
#: defines it too.
_PACKAGE_ENGINE = stored_inputs.CertifiedEngine(
    label="policyengine-us 2.2.1",
    variables=frozenset(
        {
            "person_id",
            "person_household_id",
            "person_tax_unit_id",
            "person_spm_unit_id",
            "person_family_id",
            "person_marital_unit_id",
            "household_id",
            "tax_unit_id",
            "spm_unit_id",
            "family_id",
            "marital_unit_id",
            "household_weight",
            "weekly_hours_worked_before_lsr",
            "hours_worked_last_week",
            "takes_up_wic_if_eligible",
            "self_employment_income_before_lsr",
            "sstb_self_employment_income_before_lsr",
            "farm_operations_income",
            "partnership_self_employment_net_earnings",
            # microcosm#1387: the line-32 leaves the self-employment gate reads.
            "partnership_income",
            "s_corp_income",
            "passive_partnership_s_corp_income",
            # Defined by the locked engine (see above).
            "tax_unit_role_input",
            *US_ORG_OCCUPATION_AND_WORK_EXPERIENCE_OUTPUT_COLUMNS,
        }
    ),
)


#: The policyengine-us version the reviewed-fill register was reviewed against.
_REVIEWED_ENGINE = load_reviewed_fill_consumer_register()["reviewed_against"][
    "policyengine_us"
]


@pytest.fixture(autouse=True)
def _the_release_runs_the_reviewed_engine(monkeypatch):
    """The reviewed-fill gate compares the installed policyengine-us with the
    register's reviewed_against (microcosm#1071 review). The engine-free lane
    has none installed, so every loaded tool reports the reviewed version; the
    tests that pin the comparison set another on their module."""

    load = _load_tool_module

    def load_with_the_reviewed_engine():
        module = load()
        module._installed_engine_version = lambda: _REVIEWED_ENGINE
        return module

    monkeypatch.setitem(globals(), "_load_tool_module", load_with_the_reviewed_engine)


def _this_engine(module) -> dict[str, str]:
    """The ``engine_versions`` that staging and materialize record here."""

    return {"policyengine_us": module._installed_engine_version()}


@pytest.fixture(autouse=True)
def _stored_input_contract_passes(monkeypatch):
    """The package stage checks the calibrated H5 against the installed
    policyengine-us (microcosm#1026). The engine-free lane has none, and most
    package tests here hash placeholder bytes rather than an H5, so the
    contract passes by default. The tests that pin it restore the real reader
    against :data:`_PACKAGE_ENGINE`."""

    monkeypatch.setattr(stored_inputs, "installed_us_engine", lambda: _PACKAGE_ENGINE)
    monkeypatch.setattr(
        stored_inputs,
        "require_h5_stored_inputs",
        lambda path, *, engine, **options: {
            "register_sha256": stored_inputs.register_sha256(),
            "registered_non_variables": [],
        },
    )


#: The SPM measurement gate's real entry point, kept before the autouse
#: fixture below replaces it, for the tests that grade real bytes.
_REAL_CHECK_RELEASE_SPM_MEASUREMENT = spm_measurement_gate.check_release_spm_measurement
#: What the stand-in gate reports: a measurable release under an engine that
#: measures every unit, in the shape the publisher's contract requires.
_MEASURABLE_DETAILS = {
    "role_column_present": True,
    "role_null_values": 0,
    "role_non_boolean_values": 0,
    "engine_scopes_spm_universe": False,
    "universe_declared_in_release": False,
    "measured_scope": "all_units",
    "n_units": 8,
    "n_units_by_universe": {"INCLUDED": 8, "OUTSIDE": 0},
    "n_measured_units": 8,
    "n_measured_units_without_classified_adult": 0,
    "n_units_without_classified_adult": 0,
    "n_units_without_classified_adult_by_universe": {"INCLUDED": 0, "OUTSIDE": 0},
}


@pytest.fixture(autouse=True)
def _spm_measurement_gate_passes(monkeypatch):
    """The package stage grades the calibrated frame's SPM measurement
    (microcosm#1263). Most package tests here load a frame built for another
    gate, so the verdict passes by default. The tests that pin it restore
    :data:`_REAL_CHECK_RELEASE_SPM_MEASUREMENT` against real bytes."""

    monkeypatch.setattr(
        spm_measurement_gate,
        "check_release_spm_measurement",
        lambda frame, *, engine_scopes_universe: GateResult(
            name=spm_measurement_gate.SPM_MEASUREMENT_GATE_NAME,
            passed=True,
            details=dict(_MEASURABLE_DETAILS),
        ),
    )


@pytest.fixture(autouse=True)
def _release_contract_calls(monkeypatch) -> list[tuple[Path, Path | None]]:
    """The package stage ends with the build's own checks, which run the
    release contract on the packaged directory and record that they ran. Most
    package tests here package placeholder bytes the contract would refuse, so
    the contract passes by default and each call is recorded here."""

    from microcosm.data import contract

    calls: list[tuple[Path, Path | None]] = []

    def recording_contract(release_dir, *, artifact_root=None):
        calls.append((Path(release_dir), artifact_root))
        return []

    monkeypatch.setattr(contract, "validate_release_dir", recording_contract)
    return calls


def _writer_code(module) -> dict:
    """This checkout's code identity, as the calibrate stage records it."""

    return module._repo_code_identity(allow_dirty=True)


#: A code identity as the calibrate stage reads it when it starts.
_STARTED_CODE = {"sha": "a" * 9, "commit": "a" * 40, "dirty": False, "branch": "main"}


# The engine-contract test of this tool loads it through the same helpers.
_load_tool_module = load_tool_module
_load_staging_builder_module = load_staging_builder_module


def _passing_esi_premium_gates(artifact_sha: str) -> dict[str, dict]:
    """The finalize report's ESI premium entries (microcosm#454), green and
    bound to ``artifact_sha``: what the package stage requires before it
    reaches the checks the other package tests are about."""

    return {
        name: {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
            "enforced": True,
        }
        for name in ("esi_premiums_signal", "esi_premiums_anchor")
    }


def _stub_esi_premium_gates(
    module, monkeypatch, *, signal: tuple = (), anchor: tuple = ()
) -> None:
    """Fix the lane's ESI premium verdict; its own tests cover the grading."""

    monkeypatch.setattr(
        module,
        "acs_local_esi_premium_signal_gate",
        lambda frame: GateResult(
            name="esi_premiums_signal", passed=not signal, failures=signal
        ),
    )
    monkeypatch.setattr(
        module,
        "acs_local_esi_premium_anchor_gate",
        lambda frame, *, time_period: GateResult(
            name="esi_premiums_anchor", passed=not anchor, failures=anchor
        ),
    )


def _batched_materialization_fixtures():
    """The fixtures of ``test_us_batched_target_materialization.py``: a frame
    of five households and a stand-in for policyengine-us."""

    fixture_spec = importlib.util.spec_from_file_location(
        "batched_materialization_fixtures",
        Path(__file__).with_name("test_us_batched_target_materialization.py"),
    )
    fixtures = importlib.util.module_from_spec(fixture_spec)
    assert fixture_spec.loader is not None
    fixture_spec.loader.exec_module(fixtures)
    return fixtures


@pytest.mark.parametrize(
    ("hh_chunk", "first_batch"),
    ((2, "1/1"), (5, "1/3")),
    ids=("several-chunks", "one-chunk-of-several-batches"),
)
def test_household_chunks_refuse_population_aggregates(
    hh_chunk, first_batch, monkeypatch, tmp_path
) -> None:
    """A formula that adds up the whole population is refused when the
    households are divided, into chunks or into one chunk's engine batches."""

    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    fixtures = _batched_materialization_fixtures()
    aggregate = "medicaid_slcsp_state_denominator"
    ledger = fixtures._install_fake_engine(
        release,
        monkeypatch,
        reform_specs=(),
        aggregate_reads={"aggregate_probe": (aggregate,)},
    )
    no_formula_outputs_or_reviewed_nulls(module, monkeypatch)
    specs = (fixtures._variable("aggregate_total", base_variable="aggregate_probe"),)

    with (
        staging_households_of(module, fixtures._nested_frame(), tmp_path) as (
            staging,
            staging_h5,
        ),
        pytest.raises(
            ValueError,
            match=rf"household batch {first_batch} computed .*{aggregate}@2024",
        ),
    ):
        module.materialize_chunked(
            fixtures._nested_frame(),
            specs,
            staging=staging,
            staging_h5=staging_h5,
            hh_chunk=hh_chunk,
            batch=2,
            summary_path=tmp_path / "summary.json",
            batch_parent=tmp_path,
        )
    assert len(ledger.simulations) == 1
    assert ledger.simulations[0].dataset is None


def test_a_group_in_two_chunks_is_refused_once_the_fills_are_decided(
    monkeypatch, tmp_path
) -> None:
    """policyengine-us would compute a group that two chunks share twice, each
    time with some of its members. Writing the chunk files keeps that failure
    until the reviewed-null fills are decided, so that a refused fill comes
    first; then it stops the stage before any chunk runs, and the chunk files
    are removed (tracker task 3.1 · 8)."""

    module = _load_tool_module()
    import build_us_fiscal_refresh_release as release

    fixtures = _batched_materialization_fixtures()
    ledger = fixtures._install_fake_engine(release, monkeypatch, reform_specs=())
    no_formula_outputs_or_reviewed_nulls(module, monkeypatch)
    persons = list(fixtures._PERSONS)
    # Person 5, of household 3 (second chunk), joins household 2's marital
    # unit 20000 (first chunk).
    persons[4] = (5, 3, 30, 300, 3000, 20000)
    frame = fixtures._nested_frame(tuple(persons))
    decide_fills = module.decide_reviewed_fills
    decisions = []

    def recorded_decision(*arguments, **options):
        decision = decide_fills(*arguments, **options)
        decisions.append(decision)
        return decision

    monkeypatch.setattr(module, "decide_reviewed_fills", recorded_decision)
    chunk_directory = tmp_path / "chunks"
    chunk_directory.mkdir()

    with (
        staging_households_of(module, frame, tmp_path) as (staging, staging_h5),
        pytest.raises(
            ValueError, match=r"marital_unit units must be nested .*\[20000\]"
        ),
    ):
        module.materialize_chunked(
            frame,
            (fixtures._variable("household_total", base_variable="household_input"),),
            staging=staging,
            staging_h5=staging_h5,
            hh_chunk=2,
            batch=2,
            summary_path=tmp_path / "summary.json",
            batch_parent=chunk_directory,
        )
    assert len(decisions) == 1
    assert ledger.constructions == []
    assert list(chunk_directory.iterdir()) == []


def test_spine_composition_reports_per_spine_weight_and_size() -> None:
    module = _load_tool_module()
    households = pd.DataFrame(
        {
            "household_id": [1, 2, 3],
            "household_spine": ["asec_puf", "asec_puf", "acs_2024_1yr"],
        }
    )
    persons = pd.DataFrame({"person_household_id": [1, 2, 2, 3, 3, 3]})
    weights = np.asarray([10.0, 30.0, 60.0])

    composition = module.spine_composition(households, persons, weights)

    asec = composition["asec_puf"]
    assert asec["households"] == 2
    assert asec["household_weight"] == pytest.approx(40.0)
    assert asec["household_weight_share"] == pytest.approx(0.4)
    # person weight: 10*1 + 30*2 = 70 -> 70/40 persons per household.
    assert asec["person_weight"] == pytest.approx(70.0)
    assert asec["implied_persons_per_household"] == pytest.approx(1.75)
    acs = composition["acs_2024_1yr"]
    assert acs["implied_persons_per_household"] == pytest.approx(3.0)
    overall = composition["_all"]
    assert overall["households"] == 3
    assert overall["effective_sample_size"] == pytest.approx(
        (10 + 30 + 60) ** 2 / (10**2 + 30**2 + 60**2)
    )


#: The fixture states' FIPS codes, for the fake engine's spm_unit_state_fips.
_QA_STATE_FIPS = {"CA": 6, "TX": 48, "NY": 36}


def _snap_qa_frame(*, households, spm_unit_columns, person_spines=None):
    """A tiny calibrated frame for the QA SNAP snapshot.

    ``households`` maps household id -> (weight, state, member count); each
    household is one SPM unit (and one unit of every other group entity).
    ``spm_unit_columns`` adds the fake engine's per-unit inputs.
    """

    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

    unit_ids = np.asarray(list(households), dtype=np.int64)
    members = np.repeat(unit_ids, [size for _, _, size in households.values()])
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, len(members) + 1),
            spine_column("person"): (
                person_spines
                if person_spines is not None
                else ["acs_2024_1yr"] * len(members)
            ),
        }
    )
    tables = {"person": person}
    for entity in US_SCHEMA.entities:
        if entity != "person":
            person[f"person_{entity}_id"] = members
            tables[entity] = pd.DataFrame({f"{entity}_id": unit_ids})
    tables["household"]["_state"] = [state for _, state, _ in households.values()]
    tables["spm_unit"] = tables["spm_unit"].assign(**spm_unit_columns)
    weights = np.asarray(
        [weight for weight, _, _ in households.values()], dtype=np.float64
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(weights, WeightKind.CALIBRATED)},
    )


def _write_qa_receipts(module, args) -> None:
    """Write what qa binds the calibrated H5 to: the run identity materialize
    writes, added to one the test wrote, and calibrate's export and summary."""

    checkpoint = args.checkpoint_dir
    identity = {
        **module._load_json(checkpoint / "run_identity.json"),
        "staging_sha256": module._sha256(args.staging_h5),
        "target_roles_sha256": "roles",
        "engine_versions": _this_engine(module),
    }
    export = {
        "run_identity_sha256": module._run_identity_digest(identity),
        "out_h5_sha256": module._sha256(args.out_h5),
        "weights_sha256": "weights",
    }
    for name, receipt in (
        ("run_identity.json", identity),
        ("consumer_export.json", export),
        ("calibration_summary.json", {"weights_sha256": "weights"}),
    ):
        (checkpoint / name).write_text(json.dumps(receipt))


def _run_snap_qa(module, frame, tmp_path, monkeypatch, *, hh_chunk, engine_frames=None):
    """Write ``frame`` as the calibrated H5, with its receipts, and run do_qa
    on it under a fake engine; return (calls, payload).

    qa reads the file one household chunk at a time; the whole-frame load
    fails the test. ``engine_frames``, when given, receives each frame the
    engine was handed. The fake engine's ``ssi`` is the person column
    ``_ssi`` where the frame has one, else zero.
    """

    from microcosm.frame.adapters import policyengine_us as adapter_module

    calls: list[tuple[str, ...]] = []

    class _Engine:
        def materialize(self, sub_frame, variables, period):
            calls.append(tuple(variables))
            if engine_frames is not None:
                engine_frames.append(sub_frame)
            spm = sub_frame.table("spm_unit")
            # Each fixture household is one SPM unit with the same id.
            state = (
                sub_frame.table("household")
                .set_index("household_id")["_state"]
                .reindex(spm["spm_unit_id"].to_numpy())
            )

            def unit(column, default):
                if column in spm:
                    return spm[column].to_numpy()
                return np.full(len(spm), default)

            person = sub_frame.table("person")
            return {
                "ssi": (
                    person["_ssi"].to_numpy(dtype=np.float64)
                    if "_ssi" in person
                    else np.zeros(sub_frame.n("person"))
                ),
                "is_snap_eligible": spm["_eligible"].to_numpy(),
                "takes_up_snap_if_eligible": spm[
                    "takes_up_snap_if_eligible"
                ].to_numpy(),
                "snap": spm["_snap"].to_numpy(),
                "has_usda_elderly_disabled": spm["_elderly_or_disabled"].to_numpy(),
                "spm_unit_count_children": spm["_children"].to_numpy(),
                "snap_earned_income": spm["_earned"].to_numpy(),
                "state_code_str": sub_frame.table("household")["_state"].to_numpy(),
                # microcosm#1712: the composition report's variables.
                "meets_snap_gross_income_test": unit("_gross", True),
                "meets_snap_net_income_test": unit("_net", True),
                "meets_snap_asset_test": unit("_asset", True),
                "snap_assets": unit("_assets", 0.0),
                "receives_snap": unit("_receives", False),
                "snap_unit_size": unit("_size", 1.0),
                "spm_unit_state_fips": (
                    spm["_state_fips"].to_numpy()
                    if "_state_fips" in spm
                    else state.map(_QA_STATE_FIPS).to_numpy()
                ),
            }

    out_h5 = tmp_path / "calibrated.h5"
    _write_frame_h5(out_h5, frame)
    monkeypatch.setattr(adapter_module, "PolicyEngineUSEngine", _Engine)
    monkeypatch.setattr(
        module,
        "_load_staging_frame",
        lambda *_a, **_k: pytest.fail("qa loaded the whole calibrated frame"),
    )
    staging = tmp_path / "staging.h5"
    staging.write_bytes(b"staging")
    args = SimpleNamespace(
        staging_h5=staging, out_h5=out_h5, hh_chunk=hh_chunk, checkpoint_dir=tmp_path
    )
    _write_qa_receipts(module, args)
    module.do_qa(args)
    return calls, json.loads((tmp_path / "spine_qa.json").read_text())


def _no_run_identity(checkpoint: Path, out_h5: Path) -> str:
    (checkpoint / "run_identity.json").unlink()
    return "run --stage materialize first"


def _rematerialized(checkpoint: Path, out_h5: Path) -> str:
    # Materialize removes the calibrate stage's receipts, not the exported H5.
    path = checkpoint / "run_identity.json"
    identity = {**json.loads(path.read_text()), "target_roles_sha256": "new"}
    path.write_text(json.dumps(identity))
    (checkpoint / "consumer_export.json").unlink()
    (checkpoint / "calibration_summary.json").unlink()
    return "re-run --stage calibrate before --stage qa"


def _an_earlier_materialization_s_export(checkpoint: Path, out_h5: Path) -> str:
    path = checkpoint / "run_identity.json"
    identity = {**json.loads(path.read_text()), "target_roles_sha256": "new"}
    path.write_text(json.dumps(identity))
    return "was written for another materialization"


def _another_calibrated_file(checkpoint: Path, out_h5: Path) -> str:
    out_h5.write_bytes(b"earlier")
    return "is not the calibrated H5 this checkpoint's calibrate stage wrote"


@pytest.mark.parametrize(
    "spoil",
    [
        _no_run_identity,
        _rematerialized,
        _an_earlier_materialization_s_export,
        _another_calibrated_file,
    ],
)
def test_do_qa_opens_only_the_file_this_checkpoint_s_calibrate_stage_wrote(
    tmp_path, monkeypatch, spoil
) -> None:
    """The reports name the checkpoint's materialization, so qa refuses a
    calibrated H5 its receipts don't bind to it, as finalize and package do."""

    module = _load_tool_module()
    args = SimpleNamespace(
        staging_h5=tmp_path / "staging.h5",
        out_h5=tmp_path / "calibrated.h5",
        checkpoint_dir=tmp_path,
    )
    args.staging_h5.write_bytes(b"staging")
    args.out_h5.write_bytes(b"calibrated")
    _write_qa_receipts(module, args)
    monkeypatch.setattr(
        module,
        "_open_calibrated_households",
        lambda *_a, **_k: pytest.fail("qa opened the file"),
    )
    with pytest.raises(SystemExit, match=spoil(tmp_path, args.out_h5)):
        module.do_qa(args)


@requires_pytables
def test_do_qa_reads_only_the_bytes_it_checked_against_the_receipts(
    tmp_path, monkeypatch
) -> None:
    """A calibrated H5 replaced between qa's check and its read is refused
    before any engine pass."""

    module = _load_tool_module()
    require_current = module._require_current_artifact

    def checked_then_replaced(identity, **options) -> None:
        require_current(identity, **options)
        with options["out_h5"].open("ab") as file:
            file.write(b"replaced")

    monkeypatch.setattr(module, "_require_current_artifact", checked_then_replaced)
    engine_frames: list = []
    with pytest.raises(ValueError, match="is not the file the caller hashed"):
        _run_snap_qa(
            module,
            _composition_qa_frame(),
            tmp_path,
            monkeypatch,
            hh_chunk=6,
            engine_frames=engine_frames,
        )
    assert engine_frames == []
    assert not (tmp_path / "spine_qa.json").exists()


@requires_pytables
def test_do_qa_refuses_a_file_without_person_spine_before_any_engine_pass(
    tmp_path, monkeypatch
) -> None:
    """The whole load read the person spine tags before the first engine pass;
    a file without them is still refused then, not after a chunk ran."""

    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.frame import Frame

    module = _load_tool_module()
    tagged = _snap_qa_frame(
        households={1: (1.0, "CA", 1), 2: (2.0, "TX", 1)},
        spm_unit_columns={
            spine_column("spm_unit"): ["acs_2024_1yr"] * 2,
            "takes_up_snap_if_eligible": [True, False],
            "_eligible": [True, True],
            "_snap": [1.0, 0.0],
            "_elderly_or_disabled": [False, False],
            "_children": [0, 0],
            "_earned": [0.0, 0.0],
        },
    )
    frame = Frame(
        {
            **{entity: tagged.table(entity) for entity in tagged.entities},
            "person": tagged.table("person").drop(columns=[spine_column("person")]),
        },
        tagged.schema,
        {"household": tagged.weights_for("household")},
    )
    engine_frames: list = []
    with pytest.raises(KeyError, match=spine_column("person")):
        _run_snap_qa(
            module,
            frame,
            tmp_path,
            monkeypatch,
            hh_chunk=1,
            engine_frames=engine_frames,
        )
    assert engine_frames == []
    assert not (tmp_path / "spine_qa.json").exists()


@requires_pytables
def test_do_qa_hands_the_engine_the_whole_frames_household_chunks(
    tmp_path, monkeypatch
) -> None:
    """Each chunk qa reads from the file is the chunk it used to select from
    the whole loaded frame: the same rows, values, dtypes and row labels, also
    when a household's persons are not next to each other in the file."""

    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.frame import Frame

    module = _load_tool_module()
    grouped = _snap_qa_frame(
        households={
            unit: (float(unit), state, size)
            for unit, state, size in zip(
                range(1, 8),
                ["CA", "TX", "CA", "NY", "TX", "CA", "NY"],
                [2, 1, 3, 1, 2, 4, 1],
                strict=True,
            )
        },
        spm_unit_columns={
            spine_column("spm_unit"): ["asec_puf"] * 3 + ["acs_2024_1yr"] * 4,
            "takes_up_snap_if_eligible": [True, False, True, True, False, True, True],
            "_eligible": [True, True, False, True, True, False, True],
            "_snap": [10.0, 0.0, 0.0, 30.0, 0.0, 0.0, 5.0],
            "_elderly_or_disabled": [False, True, False, False, True, False, False],
            "_children": [1, 0, 2, 0, 0, 3, 0],
            "_earned": [0.0, 5.0, 0.0, 9.0, 0.0, 1.0, 0.0],
        },
        # Households 1-3 (6 persons) are donor rows, 4-7 (8 persons) ACS rows.
        person_spines=["asec_puf"] * 6 + ["acs_2024_1yr"] * 8,
    )
    shuffled_person = grouped.table("person").iloc[
        np.random.default_rng(3).permutation(grouped.n("person"))
    ]
    frame = Frame(
        {
            **{entity: grouped.table(entity) for entity in grouped.entities},
            "person": shuffled_person,
        },
        grouped.schema,
        {"household": grouped.weights_for("household")},
    )
    engine_frames: list = []
    _calls, payload = _run_snap_qa(
        module, frame, tmp_path, monkeypatch, hh_chunk=3, engine_frames=engine_frames
    )

    from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5

    whole = load_legacy_calibrated_us_h5(tmp_path / "calibrated.h5")
    household_ids = whole.table("household")["household_id"].to_numpy()
    position_by_id = pd.Series(np.arange(len(household_ids)), index=household_ids)
    person_positions = position_by_id.reindex(
        whole.table("person")["person_household_id"].to_numpy()
    ).to_numpy()
    assert len(engine_frames) == 3
    for chunk_index, sub_frame in enumerate(engine_frames):
        low, high = 3 * chunk_index, min(3 * chunk_index + 3, len(household_ids))
        expected = whole.select((person_positions >= low) & (person_positions < high))
        for entity in whole.entities:
            pd.testing.assert_frame_equal(
                sub_frame.table(entity), expected.table(entity), check_exact=True
            )
            pd.testing.assert_index_equal(
                sub_frame.table(entity).index, expected.table(entity).index, exact=True
            )
        assert (
            sub_frame.weights_for("household").values.tobytes()
            == expected.weights_for("household").values.tobytes()
        )
    assert set(payload["per_spine"]) == {"asec_puf", "acs_2024_1yr"}


@requires_pytables
def test_do_qa_reports_a_december_eligible_snap_snapshot(tmp_path, monkeypatch):
    """#1051 review: informational SNAP take-up by spine, state and type.

    Six one-person households (household = SPM unit), weights 1..6, probed in
    two chunks. Units 1, 2, 3, 5 and 6 are eligible (weight 17); 1, 3 and 6
    take up (10), and 1 and 3 receive a positive benefit (4). With one-person
    units the person-weighted rates equal the unit-weighted ones.
    """

    from microcosm.build.us_runtime.base_pool import spine_column

    module = _load_tool_module()
    spines = ["asec_puf"] * 2 + ["acs_2024_1yr"] * 4
    frame = _snap_qa_frame(
        households={
            unit: (float(unit), state, 1)
            for unit, state in zip(
                range(1, 7), ["CA", "CA", "TX", "TX", "CA", "TX"], strict=True
            )
        },
        spm_unit_columns={
            spine_column("spm_unit"): spines,
            "takes_up_snap_if_eligible": [True, False, True, True, False, True],
            "_eligible": [True, True, True, False, True, True],
            "_snap": [100.0, 0.0, 50.0, 0.0, 0.0, 0.0],
            "_elderly_or_disabled": [False, True, False, False, False, True],
            "_children": [0, 0, 2, 1, 0, 0],
            "_earned": [0.0, 10.0, 20.0, 0.0, 0.0, 0.0],
        },
        person_spines=spines,
    )
    calls, payload = _run_snap_qa(module, frame, tmp_path, monkeypatch, hh_chunk=4)

    # One engine pass per chunk reads SSI and the SNAP variables together,
    # the composition report's among them (microcosm#1712).
    assert len(calls) == 2
    assert set(calls[0]) == {
        "ssi",
        "state_code_str",
        *module._QA_SNAP_VARIABLES,
        *module._QA_SNAP_COMPOSITION_VARIABLES,
    }
    assert set(payload["per_spine"]) == {"asec_puf", "acs_2024_1yr"}
    assert "snap_take_up_among_eligible" not in payload
    table = payload["snap_december_eligible_snapshot"]
    assert table["graded"] is False
    assert table["label"] == "December-eligible snapshot (unit- and person-weighted)"
    assert table["not_fns_participation_rate"].startswith(
        "Not the FNS fiscal-year participation rate."
    )
    assert "December" in table["definition"]
    assert "not the FNS fiscal-year participation rate" in payload["note"]

    def rates(cell):
        return (
            cell["eligible_units"],
            cell["eligible_unit_weight"],
            pytest.approx(cell["unit_take_up_rate"]),
        )

    overall = table["all"]
    assert rates(overall) == (5, 17.0, pytest.approx(10 / 17))
    assert overall["unit_receiving_rate"] == pytest.approx(4 / 17)
    assert overall["eligible_persons"] == 5
    assert overall["eligible_person_weight"] == pytest.approx(17.0)
    assert overall["person_take_up_rate"] == pytest.approx(10 / 17)
    assert overall["person_receiving_rate"] == pytest.approx(4 / 17)
    assert {k: rates(v) for k, v in table["by_household_type"].items()} == {
        "elderly_or_disabled": (2, 8.0, pytest.approx(0.75)),
        "with_children": (1, 3.0, pytest.approx(1.0)),
        "childless_adults": (2, 6.0, pytest.approx(1 / 6)),
        "with_earnings": (2, 5.0, pytest.approx(0.6)),
    }
    assert rates(table["by_spine"]["asec_puf"]["all"]) == (2, 3.0, pytest.approx(1 / 3))
    acs = table["by_spine"]["acs_2024_1yr"]
    assert rates(acs["all"]) == (3, 14.0, pytest.approx(9 / 14))
    assert rates(acs["by_household_type"]["childless_adults"]) == (
        1,
        5.0,
        pytest.approx(0.0),
    )
    assert {k: rates(v) for k, v in table["by_state"].items()} == {
        "CA": (3, 8.0, pytest.approx(1 / 8)),
        "TX": (2, 9.0, pytest.approx(1.0)),
    }


@requires_pytables
def test_do_qa_snap_snapshot_weights_people_by_unit_size(tmp_path, monkeypatch) -> None:
    """#1051 review A1 (round 4): her example, through do_qa.

    One eligible one-person unit that does not take up and one eligible
    four-person unit that does, at equal weights: half the units take up, but
    four of the five eligible people do.
    """

    from microcosm.build.us_runtime.base_pool import spine_column

    module = _load_tool_module()
    frame = _snap_qa_frame(
        households={1: (10.0, "CA", 1), 2: (10.0, "CA", 4)},
        spm_unit_columns={
            spine_column("spm_unit"): ["acs_2024_1yr"] * 2,
            "takes_up_snap_if_eligible": [False, True],
            "_eligible": [True, True],
            "_snap": [0.0, 300.0],
            "_elderly_or_disabled": [False, False],
            "_children": [0, 2],
            "_earned": [0.0, 100.0],
        },
    )
    _calls, payload = _run_snap_qa(module, frame, tmp_path, monkeypatch, hh_chunk=1)
    overall = payload["snap_december_eligible_snapshot"]["all"]
    assert overall["eligible_units"] == 2
    assert overall["eligible_unit_weight"] == pytest.approx(20.0)
    assert overall["unit_take_up_rate"] == pytest.approx(0.5)
    assert overall["eligible_persons"] == 5
    assert overall["eligible_person_weight"] == pytest.approx(50.0)
    assert overall["person_take_up_weight"] == pytest.approx(40.0)
    assert overall["person_take_up_rate"] == pytest.approx(0.8)
    assert overall["unit_receiving_rate"] == pytest.approx(0.5)
    assert overall["person_receiving_rate"] == pytest.approx(0.8)


def _composition_qa_frame(*, state_fips=None):
    """Six SPM units, one per household, weights 1..6, three per spine.

    Units 1-3 are donor rows, 4-6 ACS rows; 1, 2, 4 and 5 are eligible and
    receive. Unit 2 fails the net income test, unit 4 the asset test only, so
    of the receiving weight (1 + 2 + 4 + 5 = 12), 2 is income-failing, 4
    asset-only and 6 within the federal limits. Unit 4 reports receipt. Each
    unit's SNAP unit size is its member count. ``state_fips`` gives the
    engine's ``spm_unit_state_fips`` instead of the households' states.
    """

    from microcosm.build.us_runtime.base_pool import spine_column

    sizes = [1, 2, 1, 3, 1, 1]
    unit_spines = ["asec_puf"] * 3 + ["acs_2024_1yr"] * 3
    columns = {
        spine_column("spm_unit"): unit_spines,
        "takes_up_snap_if_eligible": [True, True, False, True, True, True],
        "_eligible": [True, True, False, True, True, False],
        "_snap": [120.0, 240.0, 0.0, 360.0, 480.0, 0.0],
        "_elderly_or_disabled": [False] * 6,
        "_children": [0] * 6,
        "_earned": [0.0] * 6,
        "_net": [True, False, True, True, True, True],
        "_asset": [True, True, True, False, True, True],
        "_assets": [0.0, 0.0, 0.0, 9_000.0, 100.0, 0.0],
        "_receives": [False, False, False, True, False, False],
        "_size": [float(size) for size in sizes],
    }
    if state_fips is not None:
        columns["_state_fips"] = state_fips
    return _snap_qa_frame(
        households={
            unit: (float(unit), state, size)
            for unit, state, size in zip(
                range(1, 7), ["CA", "TX", "CA", "CA", "TX", "TX"], sizes, strict=True
            )
        },
        spm_unit_columns=columns,
        person_spines=[
            spine
            for spine, size in zip(unit_spines, sizes, strict=True)
            for _member in range(size)
        ],
    )


@requires_pytables
def test_do_qa_writes_the_snap_composition_for_every_row_and_each_spine(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1712 Part C: #1714's report at the release's weights, all rows
    and by spine, recorded in spine_qa.json by the sha256 of its bytes, and
    the state fit table beside the calibration's rows."""

    module = _load_tool_module()
    # The calibration's SNAP rows for the two states (qa's checkpoint is
    # tmp_path).
    (tmp_path / "calibration_diagnostics.json").write_text(
        json.dumps(
            {
                "targets": [
                    _snap_fit_row(state, measure, target=10.0, initial=8.0, final=9.0)
                    for state in ("06", "48")
                    for measure in ("households", "benefits")
                ]
            }
        )
    )
    _calls, payload = _run_snap_qa(
        module, _composition_qa_frame(), tmp_path, monkeypatch, hh_chunk=4
    )

    path = tmp_path / module.QA_SNAP_COMPOSITION_FILENAME
    report = json.loads(path.read_text())
    assert report["status"] == "available"
    assert report["enforced"] is False
    assert report["used_for_calibration"] is False
    assert report["issue"] == "microcosm#1712"
    artifact_sha = module._sha256(tmp_path / "calibrated.h5")
    assert payload["artifact_sha256"] == report["artifact_sha256"] == artifact_sha
    assert payload["snap_reports"][module.QA_SNAP_COMPOSITION_FILENAME] == (
        module._sha256(path)
    )
    national = report["national"]
    assert national["receiving"]["weighted_units"] == pytest.approx(12.0)
    composition = national["composition"]
    assert composition["income_failing"]["weighted_units"] == pytest.approx(2.0)
    assert composition["asset_only"]["weighted_units"] == pytest.approx(4.0)
    assert composition["within_federal_limits"]["weighted_units"] == pytest.approx(6.0)
    # Persons are SNAP unit sizes: 1*1 + 2*2 + 4*3 + 5*1.
    assert national["receiving"]["weighted_persons"] == pytest.approx(22.0)
    assert national["caseload_source"]["reported_receipt"][
        "weighted_units"
    ] == pytest.approx(4.0)
    assert {row["state_fips"] for row in report["states"]} == {"06", "48"}
    by_spine = report["by_spine"]
    assert set(by_spine) == {"asec_puf", "acs_2024_1yr"}
    assert by_spine["asec_puf"]["national"]["receiving"][
        "weighted_units"
    ] == pytest.approx(3.0)
    acs = by_spine["acs_2024_1yr"]["national"]
    assert acs["receiving"]["weighted_units"] == pytest.approx(9.0)
    assert acs["take_up"]["eligible_weighted_units"] == pytest.approx(9.0)
    assert acs["composition"]["asset_only"][
        "share_of_receiving_units"
    ] == pytest.approx(4 / 9)

    fit_path = tmp_path / module.QA_SNAP_STATE_FIT_FILENAME
    fit = json.loads(fit_path.read_text())
    assert payload["snap_reports"][module.QA_SNAP_STATE_FIT_FILENAME] == (
        module._sha256(fit_path)
    )
    assert fit["status"] == "available"
    assert fit["composition_status"] == "available"
    assert fit["artifact_sha256"] == artifact_sha
    california, texas = fit["states"]
    assert california["households"]["final_estimate"] == 9.0
    # California receives on units 1 (donor, weight 1, $120) and 4 (ACS,
    # weight 4, $360); Texas on units 2 (donor, weight 2, $240) and 5 (ACS,
    # weight 5, $480).
    assert california["composition"]["receiving_by_spine"] == {
        "acs_2024_1yr": {"weighted_units": 4.0, "annual_benefits": 1_440.0},
        "asec_puf": {"weighted_units": 1.0, "annual_benefits": 120.0},
    }
    assert texas["composition"]["receiving_annual_benefits"] == pytest.approx(
        2 * 240.0 + 5 * 480.0
    )


@requires_pytables
def test_do_qa_records_an_unavailable_composition_and_goes_on(
    tmp_path, monkeypatch
) -> None:
    """A unit whose state is no state makes the report unavailable, as in the
    national; QA still certifies the file and records both reports."""

    module = _load_tool_module()
    frame = _composition_qa_frame(state_fips=[6, 48, 6, 6, 48, 99])
    _calls, payload = _run_snap_qa(module, frame, tmp_path, monkeypatch, hh_chunk=6)

    report = json.loads((tmp_path / module.QA_SNAP_COMPOSITION_FILENAME).read_text())
    assert report["status"] == "unavailable"
    assert "state FIPS" in report["error"]
    fit = json.loads((tmp_path / module.QA_SNAP_STATE_FIT_FILENAME).read_text())
    assert fit["status"] == "unavailable"
    assert set(payload["snap_reports"]) == set(module.QA_SNAP_REPORT_FILENAMES)
    assert payload["plain_consumption"] is True


def _shared_household_qa_frame():
    """Household 1 (Texas, weight 1,000) holds a one-person SPM unit and a
    three-person one, both eligible; household 2 (California, weight 2,000)
    is one person who is not. The national pins the same case on the engine
    (``engine_workflow/us/test_us_snap_caseload_composition_holdout.py``)."""

    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

    person_households = [1, 1, 1, 1, 2]
    person_units = [100, 101, 101, 101, 200]
    person = pd.DataFrame(
        {
            "person_id": np.arange(1, 6),
            spine_column("person"): ["acs_2024_1yr"] * 5,
        }
    )
    tables = {"person": person}
    for entity in US_SCHEMA.entities:
        if entity == "person":
            continue
        ids = person_units if entity == "spm_unit" else person_households
        person[f"person_{entity}_id"] = ids
        tables[entity] = pd.DataFrame({f"{entity}_id": sorted(set(ids))})
    tables["household"]["_state"] = ["TX", "CA"]
    tables["spm_unit"] = tables["spm_unit"].assign(
        **{
            spine_column("spm_unit"): ["acs_2024_1yr"] * 3,
            "takes_up_snap_if_eligible": [True, True, True],
            "_eligible": [True, True, False],
            "_snap": [120.0, 360.0, 0.0],
            "_elderly_or_disabled": [True, False, False],
            "_children": [0, 2, 0],
            "_earned": [0.0, 12_000.0, 150_000.0],
            "_state_fips": [48, 48, 6],
            "_size": [1.0, 3.0, 1.0],
        }
    )
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.asarray([1_000.0, 2_000.0]), WeightKind.CALIBRATED)},
    )


@requires_pytables
def test_do_qa_gives_each_unit_of_a_shared_household_its_weight_and_state(
    tmp_path, monkeypatch
) -> None:
    """Both Texas units carry the household's weight and the engine's state for
    the unit, as the national report does (microcosm#647). Shared out by head
    count, the household's weight would give them 250 and 750."""

    module = _load_tool_module()
    _run_snap_qa(
        module, _shared_household_qa_frame(), tmp_path, monkeypatch, hh_chunk=1
    )

    report = json.loads((tmp_path / module.QA_SNAP_COMPOSITION_FILENAME).read_text())
    assert report["status"] == "available", report.get("error")
    states = {row["state_fips"]: row for row in report["states"]}
    assert list(states) == ["06", "48"]
    texas = states["48"]["take_up"]
    assert texas["eligible_records"] == 2
    assert texas["eligible_weighted_units"] == pytest.approx(2_000.0)
    assert texas["eligible_weighted_persons"] == pytest.approx(4_000.0)
    assert states["06"]["take_up"]["eligible_weighted_units"] == 0
    assert report["national"]["take_up"]["eligible_weighted_units"] == (
        pytest.approx(2_000.0)
    )


def _snap_fit_row(state_fips, measure, *, target, initial, final, family="usda_snap"):
    token = {
        "households": "state_average_monthly_households.x.yy.average_monthly_households",
        "benefits": "state_benefits.x.yy.total_benefits",
    }[measure]
    return {
        "target_name": f"usda_snap.fy2024.{token}",
        "registry": {"family": family},
        "hierarchy": {"geography_id": f"0400000US{state_fips}"},
        "target": target,
        "initial_estimate": initial,
        "final_estimate": final,
        "relative_error": (final - target) / target,
    }


def test_qa_snap_state_fit_reads_the_calibrated_state_rows() -> None:
    module = _load_tool_module()
    diagnostics = {
        "targets": [
            _snap_fit_row("06", "households", target=100.0, initial=80.0, final=99.0),
            _snap_fit_row(
                "06", "benefits", target=1_000.0, initial=900.0, final=1_010.0
            ),
            _snap_fit_row("48", "households", target=50.0, initial=60.0, final=50.0),
            _snap_fit_row(
                "48", "households", target=7.0, initial=7.0, final=7.0, family="other"
            ),
            # A fitted value that is not finite reaches no total.
            _snap_fit_row(
                "36", "households", target=20.0, initial=20.0, final=float("nan")
            ),
            {
                "target_name": "usda_snap.fy2024.national_households",
                "registry": {"family": "usda_snap"},
                "hierarchy": {"geography_id": "0100000US"},
                "target": 1.0,
            },
        ]
    }
    composition = {
        "status": "available",
        "states": [
            {
                "state_fips": "06",
                "take_up": {
                    "flagged_share_of_eligible_units": 1.0,
                    "receiving_share_of_eligible_units": 0.9,
                    "receiving_share_of_eligible_persons": 0.8,
                },
                "receiving": {
                    "weighted_units": 90.0,
                    "weighted_persons": 200.0,
                    "annual_benefits": 950.0,
                },
            }
        ],
        "states_at_or_above_saturation_threshold": {
            "flagged_share_of_eligible_units": ["06"],
            "receiving_share_of_eligible_units": [],
            "receiving_share_of_eligible_persons": [],
        },
        "by_spine": {
            spine: {
                "status": "available",
                "states": [
                    {
                        "state_fips": "06",
                        "receiving": {
                            "weighted_units": units,
                            "weighted_persons": 0.0,
                            "annual_benefits": benefits,
                        },
                    }
                ],
            }
            for spine, units, benefits in (
                ("acs_2024_1yr", 60.0, 700.0),
                ("asec_puf", 30.0, 250.0),
            )
        },
    }

    fit = module._qa_snap_state_fit(diagnostics, composition)

    assert fit["status"] == "available"
    assert fit["graded"] is False
    assert [row["state_fips"] for row in fit["states"]] == ["06", "36", "48"]
    california, new_york, texas = fit["states"]
    assert california["households"] == {
        "target": 100.0,
        "initial_estimate": 80.0,
        "final_estimate": 99.0,
        "relative_error": pytest.approx(-0.01),
    }
    assert california["benefits"]["final_estimate"] == 1_010.0
    assert california["persons"] is None
    assert california["composition"]["receiving_weighted_persons"] == 200.0
    assert california["composition"]["shares_at_or_above_saturation_threshold"] == [
        "flagged_share_of_eligible_units"
    ]
    assert california["composition"]["receiving_by_spine"] == {
        "acs_2024_1yr": {"weighted_units": 60.0, "annual_benefits": 700.0},
        "asec_puf": {"weighted_units": 30.0, "annual_benefits": 250.0},
    }
    assert new_york["households"]["target"] == 20.0
    assert new_york["households"]["final_estimate"] is None
    assert new_york["households"]["relative_error"] is None
    assert texas["benefits"] is None
    assert texas["composition"] is None
    assert fit["totals"]["households"] == {
        "states": 2,
        "target": 150.0,
        "final_estimate": 149.0,
        "relative_error": pytest.approx(-1 / 150),
    }
    assert "persons" not in fit["totals"]
    assert fit["rows_not_read"] == ["usda_snap.fy2024.national_households"]


def test_qa_snap_state_fit_without_diagnostics_is_unavailable() -> None:
    module = _load_tool_module()
    for diagnostics in ({}, {"targets": None}, None):
        fit = module._qa_snap_state_fit(diagnostics, {"status": "available"})
        assert fit["status"] == "unavailable"
        assert fit["graded"] is False


@requires_pytables
def test_do_qa_records_ssi_against_ssa_by_state_and_age_band(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1973: qa records SSI against the run's SSA state rows
    (``target_roles.json``), nationally, and by the take-up stage's age bands
    (``run_identity.json``), summed over chunks. California's households fall
    in both chunks; Texas has no SSA row here.

    Five people in four households (weights 10, 20, 5, 4): ages 70 and 10 in
    California with SSI 9,000 and 6,000; 40 in New York with 8,000; 30 in
    California with none; 17 in Texas with 5,000.
    """

    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.frame import Frame

    module = _load_tool_module()
    base = _snap_qa_frame(
        households={
            1: (10.0, "CA", 2),
            2: (20.0, "NY", 1),
            3: (5.0, "CA", 1),
            4: (4.0, "TX", 1),
        },
        spm_unit_columns={
            spine_column("spm_unit"): ["acs_2024_1yr"] * 4,
            "takes_up_snap_if_eligible": [False] * 4,
            "_eligible": [False] * 4,
            "_snap": [0.0] * 4,
            "_elderly_or_disabled": [False] * 4,
            "_children": [0] * 4,
            "_earned": [0.0] * 4,
        },
    )
    frame = Frame(
        {
            **{entity: base.table(entity) for entity in base.entities},
            "person": base.table("person").assign(
                age=[70, 10, 40, 30, 17],
                _ssi=[9_000.0, 6_000.0, 8_000.0, 0.0, 5_000.0],
            ),
        },
        base.schema,
        {"household": base.weights_for("household")},
    )

    def role(name, family, state, measure, value):
        return {
            "name": name,
            "family": family,
            "state_fips": state,
            "source_measure_id": measure,
            "value": value,
            "role": "train",
        }

    (tmp_path / module.TARGET_ROLES_FILENAME).write_text(
        json.dumps(
            [
                role("snap.ca", "usda_snap", "06", "total_benefits", 1.0e9),
                role("ssa.ca.r", "ssa", "06", "recipient_count", 25.0),
                role("ssa.ca.p", "ssa", "06", "payment_amount", 200_000.0),
                role("ssa.ny.r", "ssa", "36", "recipient_count", 16.0),
                role("ssa.ny.p", "ssa", "36", "payment_amount", 160_000.0),
            ]
        )
    )
    bands = [
        {"age_band": "under_18", "label": "Under 18", "national_target": 20.0},
        {"age_band": "18_64", "label": "Ages 18–64", "national_target": 25.0},
        {"age_band": "65_plus", "label": "Ages 65+", "national_target": 8.0},
    ]
    (tmp_path / "run_identity.json").write_text(
        json.dumps({"acs_local_ssi_medicaid_take_up": {"ssi": {"bands": bands}}})
    )

    calls, payload = _run_snap_qa(module, frame, tmp_path, monkeypatch, hh_chunk=2)

    # The engine call is unchanged: ages come from the file, not the engine.
    assert len(calls) == 2
    assert set(calls[0]) == {
        "ssi",
        "state_code_str",
        *module._QA_SNAP_VARIABLES,
        *module._QA_SNAP_COMPOSITION_VARIABLES,
    }
    record = payload["ssa_ssi_comparison"]
    assert record["graded"] is False
    assert record["issue"] == "microcosm#1973"
    assert record["definition"] == module.SSA_SSI_COMPARISON_DEFINITION
    assert record["ssa_state_rows"] == 4

    def cell(model, ssa):
        return {
            "model": pytest.approx(model),
            "ssa": None if ssa is None else pytest.approx(ssa),
            "ratio": None if ssa is None else pytest.approx(model / ssa),
        }

    assert record["by_state"] == {
        "CA": {"recipients": cell(20.0, 25.0), "payments": cell(150_000.0, 200_000.0)},
        "NY": {"recipients": cell(20.0, 16.0), "payments": cell(160_000.0, 160_000.0)},
        "TX": {"recipients": cell(4.0, None), "payments": cell(20_000.0, None)},
    }
    assert record["national"] == {
        "recipients": cell(44.0, 41.0),
        "payments": cell(330_000.0, 360_000.0),
    }
    assert record["by_age_band"] == {
        "under_18": {"label": "Under 18", **cell(14.0, 20.0)},
        "18_64": {"label": "Ages 18–64", **cell(20.0, 25.0)},
        "65_plus": {"label": "Ages 65+", **cell(10.0, 8.0)},
    }
    assert record["recipients_outside_age_bands"] == pytest.approx(0.0)
    # The per-spine record is the same SSI.
    acs = payload["per_spine"]["acs_2024_1yr"]
    assert acs["ssi_recipient_weight"] == pytest.approx(44.0)
    assert acs["ssi_dollars"] == pytest.approx(330_000.0)


def test_ssa_ssi_comparison_records_what_it_lacks_and_never_refuses() -> None:
    """No SSA rows (``--families`` without ``ssa``), rows qa cannot read, no
    take-up bands, or a file without ages: the record says so with ``None``
    and QA goes on (microcosm#1973)."""

    module = _load_tool_module()
    totals = {
        "by_state": {"CA": {"recipients": 3.0, "payments": 30.0}},
        "by_age_band": {"under_18": 1.0, "18_64": 1.0, "65_plus": 0.5},
    }
    unread = [
        {"family": "ssa", "state_fips": "06", "source_measure_id": "recipient_count", "value": "n/a"},
        {"family": "ssa", "state_fips": "99", "source_measure_id": "payment_amount", "value": 1.0},
        {"family": "ssa", "state_fips": "06", "source_measure_id": "other", "value": 1.0},
    ]  # fmt: skip
    for rows in ([], unread):
        record = module.ssa_ssi_comparison(totals, ssa_rows=rows, bands=[])
        assert record["ssa_state_rows"] == len(rows)
        assert record["by_state"]["CA"]["recipients"] == {
            "model": 3.0,
            "ssa": None,
            "ratio": None,
        }
        assert record["national"]["payments"] == {
            "model": 30.0,
            "ssa": None,
            "ratio": None,
        }
        assert record["by_age_band"]["65_plus"] == {
            "label": None,
            "model": 0.5,
            "ssa": None,
            "ratio": None,
        }
        assert record["recipients_outside_age_bands"] == pytest.approx(0.5)
    no_ages = module.ssa_ssi_comparison(
        {**totals, "age_missing": True},
        ssa_rows=[],
        bands=[{"age_band": "under_18", "national_target": None}],
    )
    assert no_ages["by_age_band"] is None
    assert no_ages["by_age_band_note"] == "The calibrated file has no person age."
    empty = module.ssa_ssi_comparison({}, ssa_rows=[], bands=[])
    assert empty["by_state"] == {}
    assert empty["national"]["recipients"] == {"model": 0, "ssa": None, "ratio": None}


def test_snap_december_snapshot_handles_no_eligible_units() -> None:
    module = _load_tool_module()
    empty = pd.DataFrame(columns=list(module._QA_SNAP_UNIT_COLUMNS))
    table = module.snap_december_eligible_snapshot(empty)
    assert table["all"]["eligible_units"] == 0
    assert table["all"]["eligible_persons"] == 0
    assert table["all"]["unit_take_up_rate"] is None
    assert table["all"]["person_take_up_rate"] is None
    assert table["by_spine"] == {}
    assert table["by_state"] == {}


def test_finalize_reviewed_limitations_carries_staging_and_dedupes() -> None:
    module = _load_tool_module()
    staging_summary = {
        "base": {
            "donor_release": {
                "release_id": "populace-us-2024-buildo-sparse-rmloss100-x",
            }
        },
        "reviewed_limitations": [
            {"id": "acs_group_quarters_housing_universe", "status": "reviewed"},
            {
                "id": "cd_population_marginal_vintage_2020",
                "status": "stale_staging_copy",
            },
        ],
    }
    diagnostics = {
        "effective_sample_size": 4853.9,
        "ess_fraction": 0.003,
        "households": 1_600_000,
    }
    spine_qa = {
        "per_spine": {
            "acs_2024_1yr": {"ssi_incidence": 0.0259},
            "asec_puf": {"ssi_incidence": 0.0185},
        }
    }

    limitations = module.finalize_reviewed_limitations(
        staging_summary, diagnostics, spine_qa
    )

    by_id = {item["id"]: item for item in limitations}
    # Staging entries carried; finalize's own entry wins the id collision.
    assert "acs_group_quarters_housing_universe" in by_id
    assert by_id["cd_population_marginal_vintage_2020"]["status"] == (
        "reviewed_vintage"
    )
    # Lineage entries present, none blocking.
    for required in (
        "ssi_aged_band_collapse_inherited",
        "miscellaneous_income_loss_side_donor_defect",
        "tips_return_count_carrier_deficit_inherited",
        "low_effective_sample_size_lambda_zero",
        "donor_sparse_selection_training_set",
        "mixed_sub_puma_column_coverage",
        "acs_immigration_status_method",
        "acs_work_disability_inputs",
        "acs_local_ssi_medicaid_take_up",
        "acs_dependent_income_set_to_answers",
        "acs_spm_unit_adult_nonrelatives",
        "acs_snap_receipt_anchor",
        "acs_household_vehicle_value_default",
    ):
        assert required in by_id, required
        assert by_id[required]["calibration_blocker"] is False
    dependent = by_id["acs_dependent_income_set_to_answers"]
    assert dependent["status"] == "reviewed_modeling_decision"
    assert dependent["affected_spines"] == ["acs_2024_1yr"]
    assert dependent["columns"] == list(module.ACS_LOCAL_DEPENDENT_INCOME_COLUMNS)
    assert "short_term_capital_gains" in dependent["columns"]
    assert "employment_income_before_lsr" not in dependent["columns"]
    assert "dependents' capital gains are zero" in dependent["reason"]
    assert "acs_local_dependent_income_signal" in dependent["treatment"]
    # microcosm#1023: adult nonrelatives' own SPM units are a reviewed method.
    spm_units = by_id["acs_spm_unit_adult_nonrelatives"]
    assert spm_units["status"] == "reviewed_modeling_decision"
    assert spm_units["affected_spines"] == ["acs_2024_1yr"]
    assert "acs_local_spm_unit_signal" in spm_units["treatment"]
    for fragment in (
        "microcosm#1023",
        "RELSHIPP 34",
        "under 15",
        "foster",
        "unmarried partner (22 or 24) whose age",
        "at least 15 years",
        "a partner's sibling or cousin",
        "34-and-36-with-partner-kin",
        "the roommate's child",
        # microcosm#2122 review, items 2 and 3.
        "foster children only under 22",
        "the movers aged 15 to 17",
    ):
        assert fragment in spm_units["reason"]
    # microcosm#1022: the native FS receipt anchor is a reviewed method; PAP
    # is recorded, not applied.
    anchor = by_id["acs_snap_receipt_anchor"]
    assert anchor["status"] == "reviewed_modeling_decision"
    assert anchor["affected_spines"] == ["acs_2024_1yr"]
    assert anchor["columns"] == ["receives_snap", "receives_tanf"]
    assert "acs_local_receipt_anchor_signal" in anchor["treatment"]
    assert "12.2%" in anchor["treatment"]
    for fragment in (
        "microcosm#1022",
        "household FS",
        "at least one SPM unit",
        "reference person's unit is set True",
        "not forced to report the family's receipt",
        "group quarters",
        "SPM_SNAPSUB",
        "PAP > 0 is not TANF receipt",
        "microcosm#591",
        # microcosm#1062 review C2: the roommate case, which the microcosm#1023
        # split now gives a unit of its own, and the 36s it keeps.
        "Known limitation",
        "buys and prepares food apart",
        "microcosm#1023",
        "microcosm#1061",
        "microcosm#1353",
        "roommate or housemate (RELSHIPP 34)",
        "a 36 the split keeps",
        "remaining error is unmeasured",
    ):
        assert fragment in anchor["reason"], fragment
    assert "acs_snap_receipt_anchor" in (by_id["acs_take_up_engine_defaults"]["reason"])
    # microcosm#1720: the inputs staging writes on ACS rows are a reviewed
    # method, recorded and not graded.
    staged = by_id["acs_local_staged_inputs"]
    assert staged["status"] == "reviewed_modeling_decision"
    assert staged["calibration_blocker"] is False
    assert set(module.ACS_LOCAL_STATUS_INPUTS_COLUMNS) <= set(staged["columns"])
    assert {"is_self_employed", "health_insurance_premiums"} <= set(staged["columns"])
    assert set(module.ACS_LOCAL_WEEKS_DEFERRALS_COLUMNS) <= set(staged["columns"])
    assert "would_file_taxes_voluntarily" in staged["columns"]
    assert "takes_up_housing_assistance_if_eligible" in staged["columns"]
    # The housing flag is an override of a draw, not a never-default column.
    assert ("spm_unit", "takes_up_housing_assistance_if_eligible") not in (
        module.NEVER_DEFAULT_FILLED
    )
    assert "acs_local_group_quarters_housing" in staged["treatment"]
    # A6: the coverage flags are overrides of draws, not never-default columns.
    assert set(module.ACS_LOCAL_COVERAGE_ANCHOR_COLUMNS) <= set(staged["columns"])
    for column in module.ACS_LOCAL_COVERAGE_ANCHOR_COLUMNS:
        assert ("person", column) not in module.NEVER_DEFAULT_FILLED
    for fragment in ("HINS1 == 1", "NOW_GRP", "HIMRKS"):
        assert fragment in staged["reason"], fragment
    assert "acs_local_coverage_anchors" in staged["treatment"]
    for fragment in (
        "microcosm#1720",
        "A_MARITL",
        "surviving_spouse_eligible does not check",
        "not as a head of household",
        "policyengine-us#10059",
        "MIL == 1",
        "POCCU2 52",
        "attribute_us_se_health_premiums",
        "not ACS COW 6 or 7",
        "microcosm#1689",
        "LKWEEKS",
        "RETCB_VAL",
        "weeks 0 without UC",
        "SIPP 2023",
        "microcosm#975",
    ):
        assert fragment in staged["reason"], fragment
    assert "NEVER_DEFAULT_FILLED" in staged["treatment"]
    # microcosm#1720: the tip, overtime and car-loan inputs the donor's own
    # functions write on ACS rows; each is a never-default column on its
    # own entity, and the Florida School Readiness double count, the
    # car-loan share's basis on each kind of row, the race split on ACS rows
    # and what cps_race's codes mean on each spine are stated.
    for entity, columns in (
        ("person", module.ACS_LOCAL_TIPS_COLUMNS),
        ("person", module.ACS_LOCAL_OVERTIME_COLUMNS),
        ("household", module.ACS_LOCAL_AUTO_LOANS_COLUMNS),
    ):
        assert set(columns) <= set(staged["columns"])
        for column in columns:
            assert (entity, column) in module.NEVER_DEFAULT_FILLED, column
    for fragment in (
        "impute_us_sipp_tips",
        "impute_us_org_wages",
        "derive_flsa_overtime_premium",
        "impute_us_scf_auto_loans",
        "qualified_auto_loan_interest_proxy",
        "PRDTRACE and PRDTHSP from RAC1P and HISP",
        "White, Black, Hispanic and Other",
        "no tax or benefit formula reads race",
        "3 every other race",
        "American Indian or Alaska Native alone",
        "Florida School Readiness",
        "counts tips twice",
        "known bias, understates",
        "own design weights",
        "donor rows keep the donor release's own share",
        "start in tax year 2025",
    ):
        assert fragment in staged["reason"], fragment
    for receipt in ("acs_local_tips", "acs_local_overtime", "acs_local_auto_loans"):
        assert receipt in staged["treatment"], receipt
    # microcosm#1021: native ACS disability is a reviewed method; weeks worked
    # is staged only, and is_veteran is documented, not exported.
    work_disability = by_id["acs_work_disability_inputs"]
    assert work_disability["status"] == "reviewed_modeling_decision"
    assert set(work_disability["columns"]) == {"is_disabled", "is_blind"}
    assert "acs_local_work_disability_signal" in work_disability["treatment"]
    for fragment in ("SSIP > 0 under age 65", "policyengine-us#9660", "MIL == 2"):
        assert fragment in work_disability["reason"]
    # microcosm#1022: the engine-free fills are a reviewed method, and
    # Medicare is no longer listed as an engine-default take-up flag.
    fills = by_id["acs_engine_free_default_fills"]
    assert fills["status"] == "reviewed_modeling_decision"
    assert fills["calibration_blocker"] is False
    assert set(fills["columns"]) == {
        "is_snap_abawd_discretionary_exempt",
        "receives_housing_assistance",
        "takes_up_medicare_if_eligible",
        "takes_up_head_start_if_eligible",
    }
    assert "acs_local_take_up_signal" in fills["treatment"]
    for fragment in (
        "Four inputs",
        "SERIALNO:SPORDER",
        "microcosm#975",
        "HINS3 == 1",
        "ACS VEH is not filled into household_vehicles_owned",
        "microcosm#1064 review",
        "TVEH_NUM",
        "sipp_head_start",
        "acs_household_vehicle_value_default",
        "cap-based proxy, not an observed exemption assignment",
        "upper-bound propensity",
    ):
        assert fragment in fills["reason"], fragment
    assert "Head Start take-up only at ages 3-5" in fills["treatment"]
    assert "no ACS owned vehicle count but the default" in fills["treatment"]
    assert "counts equal to VEH" not in fills["treatment"]
    assert "Blank and invalid HINS3 counts" in fills["treatment"]
    # microcosm#1022 and the #1064 review: both ACS vehicle columns keep their
    # default; VEH is availability, not the owned count.
    value = by_id["acs_household_vehicle_value_default"]
    assert value["status"] == "reviewed_modeling_decision"
    assert value["calibration_blocker"] is False
    assert value["affected_spines"] == ["acs_2024_1yr"]
    assert value["columns"] == ["household_vehicles_owned", "household_vehicles_value"]
    for fragment in (
        "microcosm#1022",
        "microcosm#1064 review",
        "Both ACS vehicle columns stay at the reviewed engine default",
        "long-term leased and employer-provided ones included",
        "TVEH_NUM",
        "ca_sf_caap_vehicle_eligible",
        "la_general_relief_motor_vehicle_value_eligible",
        "lives_in_vehicle",
        "leases two cars and owns none",
        "no vehicles-available input",
        "overstate eligibility",
        "the same direction as the zero value",
        "harmless for SNAP",
        "meets_tanf_non_cash_asset_test",
        "$22,500",
        "SNAP's own asset test reads no vehicle",
        "TANF is SNAP unearned income",
    ):
        assert fragment in value["reason"], fragment
    for fragment in (
        "Reviewed-null fill to 0 for both",
        "fails on an ACS owned count other than 0",
        "engine_free_fills.vehicles_available",
        "VEH as a predictor rather than the count",
    ):
        assert fragment in value["treatment"], fragment
    # microcosm#1022: the ACS SSI disability criteria are a reviewed method,
    # and SSI take-up is assigned against them.
    ssi = by_id["acs_local_ssi_disability_criteria"]
    assert ssi["status"] == "reviewed_modeling_decision"
    assert ssi["calibration_blocker"] is False
    assert ssi["columns"] == ["meets_ssi_disability_criteria"]
    assert "acs_local_ssi_disability_signal" in ssi["treatment"]
    for fragment in ("PEDIS*", "SERIALNO:SPORDER", "acs_local_ssi_medicaid_take_up"):
        assert fragment in ssi["reason"]
    defaults = by_id["acs_take_up_engine_defaults"]["reason"]
    # microcosm#1720: ACA take-up left the engine defaults.
    assert "(CHIP and the rest)" in defaults
    # A dataset that does not store Early Head Start's flag pays none of it.
    assert "without it pays no Early Head Start" in defaults
    assert "(acs_local_aca_take_up, microcosm#1720)" in defaults
    assert "ACA, Early Head Start" not in defaults
    assert by_id["acs_take_up_engine_defaults"]["treatment"] == (
        "Tracked via microcosm#1720."
    )
    # microcosm#1712 part B: the fiscal lane's state stage owns SNAP take-up
    # on ACS rows; the engine-free draw is its first value.
    assert "(acs_local_snap_take_up, microcosm#1712" in defaults
    assert "over the local runtime's first draw" in defaults
    snap = by_id["acs_local_snap_take_up"]
    assert snap["status"] == "reviewed_modeling_decision"
    assert snap["calibration_blocker"] is False
    assert snap["affected_spines"] == ["acs_2024_1yr"]
    assert snap["columns"] == ["takes_up_snap_if_eligible"]
    for fragment in (
        "snap_state_take_up stage",
        "microcosm#1712 part B",
        "first value only",
        "owns the final value on every ACS SPM unit",
        "snap_if_takes_up > 0",
        "minus the donor rows' pooled take-up",
        "floored at zero",
        "acs_snap_receipt_anchor",
        "always takes up",
        "fill_propensity record",
        "--donor-snap-take-up",
        "acs_2024_1yr:SERIALNO and the unit's lowest SPORDER",
        "several SPM units in a housing unit",
    ):
        assert fragment in snap["reason"], fragment
    for fragment in (
        "acs_local_snap_take_up_signal",
        "us_local_snap_take_up_materialize",
        "which stops the stage",
        "minus the donor part",
        "moved from the engine-free draw",
        "us_local_take_up gate grades",
        "reproduce its digest",
    ):
        assert fragment in snap["treatment"], fragment
    aca = by_id["acs_local_aca_take_up"]
    assert aca["status"] == "reviewed_modeling_decision"
    assert aca["calibration_blocker"] is False
    assert aca["columns"] == list(_ACA)
    for fragment in (
        "aca_marketplace_inputs",
        "floored at zero",
        # microcosm#1985: the whole stage on ACS rows, the unsubsidized
        # residual of the pinned counts and its own anchor (ruled 10 Dec
        # 2026), and the price-response inputs.
        "run whole on them",
        "QHP minus APTC",
        "pinned asset",
        "reported_has_unsubsidized_marketplace_health_coverage_at_interview",
        "acs_local_aca_unsubsidized_anchor_keep",
        "ruled 10 Dec 2026",
        "every unsubsidized buyer",
        "weighted take-up rate in its state and CMS FPL band",
        "static price-response inputs",
        # microcosm#1905: the donor's FPL-band fill draw and CMS binding;
        # since microcosm#1994 R2's solve fits the same rows with aca on.
        "microcosm#1905",
        "CMS 2024 OEP FPL band",
        "APTC recipient residual binds",
        "reads no IRS SOI premium tax credit table",
        "R2's solve fits the same CMS 2024 APTC recipient rows",
        "a run without it fits no state ACA row",
        "microcosm#1994",
        "reported_has_subsidized_marketplace_health_coverage_at_interview",
        "probability residual / anchored weight",
        "acs_local_aca_subsidized_anchor_keep",
        "microcosm.build.anchor_thinning",
        "in expectation only",
        "excess over each table is recorded",
        "clipped to 0.5-1.5",
        "no bronze count",
        "HIMRKS",
        "from ACS HINS1",
        "acs_local_staged_inputs",
    ):
        assert fragment in aca["reason"], fragment
    for fragment in (
        "report-only",
        "us_local_aca_take_up_materialize",
        "keep probability and thinned rows",
        "share of ACS takers",
        "people per taker unit",
        "microcosm#168",
        "FPL-band mix",
        "digest",
        "unsubsidized buyers",
        "reproduces its flag",
    ):
        assert fragment in aca["treatment"], fragment
    for stale in (
        "joint step",
        "closest to the residual average",
        "return count",
        "run on the donor only",
        "registered fills",
    ):
        assert stale not in aca["reason"], stale
    assert "EITC take-up is the take-up contract's seeded draw" in defaults
    assert "WIC take-up the national generator's draw" in defaults
    assert "Medicare take-up is native ACS HINS3" in defaults
    assert "Head Start take-up a keyed draw" in defaults
    assert "acs_local_ssi_medicaid_take_up" in defaults
    for stale in ("Medicaid, SSI", "SSI, Head Start"):
        assert stale not in defaults
    # microcosm#1022: ACS SSI and Medicaid take-up are a reviewed method.
    take_up = by_id["acs_local_ssi_medicaid_take_up"]
    assert take_up["status"] == "reviewed_modeling_decision"
    assert take_up["calibration_blocker"] is False
    assert take_up["columns"] == list(_SSI_MEDICAID)
    assert "acs_local_ssi_medicaid_take_up_signal" in take_up["treatment"]
    for fragment in (
        "HINS4 == 1",
        "SSIP",
        "after the donor rows' pooled recipients",
        "count minus contribution",
        "probability residual / anchored eligible weight",
        "SERIALNO:SPORDER",
        "under-18",
    ):
        assert fragment in take_up["reason"]
    # microcosm#1060 review: the share-scaled targets are gone.
    assert "share of the frame" not in take_up["reason"]
    assert "the donor contribution" in take_up["treatment"]
    # microcosm#1020: the ACS immigration inputs are a reviewed method, not
    # an engine-default gap.
    immigration = by_id["acs_immigration_status_method"]
    assert immigration["status"] == "reviewed_modeling_decision"
    assert set(immigration["columns"]) == {
        "immigration_status_str",
        "ssn_card_type",
        "years_since_us_entry",
    }
    assert "acs_local_immigration_signal" in immigration["treatment"]
    ssi = by_id["ssi_aged_band_collapse_inherited"]
    assert ssi["measured_spine_ssi"] == {
        "acs_2024_1yr": 0.0259,
        "asec_puf": 0.0185,
    }
    donor = by_id["donor_sparse_selection_training_set"]
    assert "populace-us-2024-buildo-sparse-rmloss100-x" in donor["reason"]
    # microcosm#1022: the reviewed default fills that remain carry their
    # means-tested consumer notes.
    register = by_id["acs_reviewed_default_fill_consumers"]
    assert register["status"] == "reviewed_modeling_decision"
    assert register["calibration_blocker"] is False
    assert register["register"] == "acs_local_reviewed_fill_consumers.yaml"
    assert register["register_sha256"] == reviewed_fill_register_sha256(
        load_reviewed_fill_consumer_register()
    )
    assert register["known_bias"]["household.household_vehicles_value"] == [
        "aca_ptc",
        "chip",
        "general_assistance",
        "head_start",
        "lifeline",
        "medicaid",
        "msp",
        "part_d_lis",
        "school_meals",
        "snap",
        "state_benefits",
        "tanf",
        "wic",
    ]
    register_entries = load_reviewed_fill_consumer_register()["entries"]
    for fragment in (
        f"{len(register_entries)} entries",
        f"policyengine-us {_REVIEWED_ENGINE}",
        "spm_unit.spm_unit_energy_subsidy (liheap)",
        "household.household_vehicles_owned (general_assistance, snap)",
    ):
        assert fragment in register["reason"], fragment
    assert "acs_local_reviewed_fill_consumers" in register["treatment"]
    assert (
        "acs_reviewed_default_fill_consumers"
        in by_id["acs_household_vehicle_value_default"]["treatment"]
    )
    assert "acs_reviewed_default_fill_consumers" in defaults
    # Every published donor predates microcosm#1186, so the inherited
    # Social Security erasure is disclosed by default.
    social_security = by_id["social_security_cps_reporters_erased_inherited"]
    assert social_security["status"] == "reviewed_inherited_defect"
    assert social_security["calibration_blocker"] is False
    assert social_security["donor_release"] == (
        "populace-us-2024-buildo-sparse-rmloss100-x"
    )
    assert "microcosm#1186" in social_security["fixed_by"]
    # Ids are unique after dedupe.
    assert len(by_id) == len(limitations)


def test_finalize_reviewed_limitations_discloses_withheld_partner_flag() -> None:
    module = _load_tool_module()
    summary = {
        "base": {"donor_release": {}},
        "orchestration": {
            "provenance": {
                "withheld_native_inputs": {
                    "is_unmarried_partner_of_household_head": (
                        "the base carries no such column"
                    )
                }
            }
        },
        "reviewed_limitations": [],
    }
    limitations = module.finalize_reviewed_limitations(summary, {}, {})
    by_id = {entry["id"]: entry for entry in limitations}
    entry = by_id["acs_unmarried_partner_flag_withheld"]
    assert entry["column"] == "is_unmarried_partner_of_household_head"
    assert entry["affected_spines"] == ["asec_puf", "acs_2024_1yr"]
    assert entry["withheld_native_inputs"] == {
        "is_unmarried_partner_of_household_head": "the base carries no such column"
    }
    assert "spm_unit_head_spouse_earned_cap" in entry["reason"]
    assert "engine default False" in entry["reason"]


def test_a_donor_verified_free_of_the_social_security_erasure_drops_the_disclosure(
    monkeypatch,
) -> None:
    """The disclosure is fail-safe: it leaves the register only for a donor
    added to DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE after checking, so far
    only the national built at 12693b9db."""

    module = _load_tool_module()
    assert module.DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE == frozenset(
        {_PUBLISHED_NATIONAL_12693B9DB}
    )
    staging_summary = {
        "base": {"donor_release": {"release_id": "populace-us-2024-after-1186"}},
        "reviewed_limitations": [],
    }
    diagnostics = {"effective_sample_size": 1.0, "ess_fraction": 0.5}

    def ids():
        return {
            item["id"]
            for item in module.finalize_reviewed_limitations(
                staging_summary, diagnostics, {}
            )
        }

    assert "social_security_cps_reporters_erased_inherited" in ids()
    monkeypatch.setattr(
        module,
        "DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE",
        frozenset({"populace-us-2024-after-1186"}),
    )
    assert "social_security_cps_reporters_erased_inherited" not in ids()


def test_a_build_folder_donor_is_named_by_its_build_in_the_limitations(
    monkeypatch,
) -> None:
    """microcosm#1570: staging records a donor in a build folder by release
    and build, with no release_id. The limitations name it by its build ID,
    the ID the Social Security register is keyed by, as they name a tag
    donor by its release_id."""

    module = _load_tool_module()
    build = "populace-us-2024-spm-receipts-20261201"
    staging_summary = {
        "base": {
            "donor_release": {
                "repo_id": "policyengine/populace-us",
                "release": "microcosm-us-2024-receipt-donor",
                "build": build,
            }
        },
        "reviewed_limitations": [],
    }
    diagnostics = {"effective_sample_size": 1.0, "ess_fraction": 0.5}

    def by_id():
        return {
            item["id"]: item
            for item in module.finalize_reviewed_limitations(
                staging_summary, diagnostics, {}
            )
        }

    limitations = by_id()
    social_security = limitations["social_security_cps_reporters_erased_inherited"]
    assert social_security["donor_release"] == build
    assert f"({build})" in limitations["donor_sparse_selection_training_set"]["reason"]
    monkeypatch.setattr(
        module, "DONORS_WITHOUT_SOCIAL_SECURITY_ERASURE", frozenset({build})
    )
    assert "social_security_cps_reporters_erased_inherited" not in by_id()


def test_a_national_donor_outside_the_build_o_lineage_needs_its_review(
    monkeypatch,
) -> None:
    """A US national build in a build folder is not of the Build O lineage
    the inherited limitations describe: staging from one is refused until a
    review lists the limitations that hold for it, and only those stay
    (microcosm#1661)."""

    module = _load_tool_module()
    build = "populace-us-2024-20261121T010000Z-d596fcb60"
    staging_summary = {
        "base": {
            "donor_release": {
                "repo_id": "policyengine/populace-us",
                "release": "microcosm-us-2024-national",
                "build": build,
            }
        },
        "reviewed_limitations": [],
    }
    diagnostics = {"effective_sample_size": 1.0, "ess_fraction": 0.5}
    with pytest.raises(SystemExit, match="REVIEWED_DONOR_LINEAGES"):
        module._require_reviewed_donor_lineage(staging_summary)

    monkeypatch.setattr(
        module,
        "REVIEWED_DONOR_LINEAGES",
        {build: {"miscellaneous_income_loss_side_donor_defect": "Its own reason."}},
    )
    module._require_reviewed_donor_lineage(staging_summary)
    by_id = {
        item["id"]: item
        for item in module.finalize_reviewed_limitations(
            staging_summary, diagnostics, {}
        )
    }
    assert set(by_id) & set(module.BUILD_O_LINEAGE_LIMITATIONS) == {
        "miscellaneous_income_loss_side_donor_defect"
    }
    misc = by_id["miscellaneous_income_loss_side_donor_defect"]
    assert misc["reason"] == "Its own reason."
    assert misc["column"] == "miscellaneous_income"


def test_a_build_o_lineage_donor_keeps_every_inherited_limitation() -> None:
    module = _load_tool_module()
    assert "populace-us-2024-spm-receipts-20261201" not in (
        module.REVIEWED_DONOR_LINEAGES
    )
    staging_summary = {
        "base": {
            "donor_release": {
                "repo_id": "policyengine/populace-us",
                "release": "microcosm-us-2024-receipt-donor",
                "build": "populace-us-2024-spm-receipts-20261201",
            }
        },
        "reviewed_limitations": [],
    }
    module._require_reviewed_donor_lineage(staging_summary)
    ids = {
        item["id"]
        for item in module.finalize_reviewed_limitations(
            staging_summary, {"effective_sample_size": 1.0, "ess_fraction": 0.5}, {}
        )
    }
    assert set(module.BUILD_O_LINEAGE_LIMITATIONS) <= ids


#: The national built at 12693b9db, published in the national release's build
#: folder: the County Files donor (microcosm#1661).
_PUBLISHED_NATIONAL_12693B9DB = "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z"


def test_the_published_national_keeps_only_what_its_review_found_to_hold() -> None:
    """Its review kept the miscellaneous-income loss side and the tip-return
    count, each with this donor's own figures, and dropped the aged SSI band,
    the sparse selection and the Social Security erasure (microcosm#1661)."""

    module = _load_tool_module()
    reviewed = module.REVIEWED_DONOR_LINEAGES[_PUBLISHED_NATIONAL_12693B9DB]
    assert set(reviewed) == {
        "miscellaneous_income_loss_side_donor_defect",
        "tips_return_count_carrier_deficit_inherited",
    }
    for entry in module.REVIEWED_DONOR_LINEAGES.values():
        assert set(entry) <= set(module.BUILD_O_LINEAGE_LIMITATIONS)
        assert all(isinstance(reason, str) and reason for reason in entry.values())
    staging_summary = {
        "base": {
            "donor_release": {
                "repo_id": "policyengine/populace-us",
                "release": "microcosm-us-2024-national",
                "build": _PUBLISHED_NATIONAL_12693B9DB,
            }
        },
        "reviewed_limitations": [],
    }
    module._require_reviewed_donor_lineage(staging_summary)
    by_id = {
        item["id"]: item
        for item in module.finalize_reviewed_limitations(
            staging_summary, {"effective_sample_size": 1.0, "ess_fraction": 0.5}, {}
        )
    }
    assert set(by_id) & set(module.BUILD_O_LINEAGE_LIMITATIONS) == set(reviewed)
    for limitation_id, reason in reviewed.items():
        assert by_id[limitation_id]["reason"] == reason
        assert "Build O" not in by_id[limitation_id]["reason"]


def test_the_acs_wic_assumption_is_disclosed_exactly_when_it_was_applied() -> None:
    """microcosm#1263: the limitation follows the consumer export's receipt."""

    module = _load_tool_module()
    staging_summary = {"base": {"donor_release": {}}, "reviewed_limitations": []}
    diagnostics = {"effective_sample_size": 1.0, "ess_fraction": 0.5}

    def limitation(consumer_export):
        return {
            item["id"]: item
            for item in module.finalize_reviewed_limitations(
                staging_summary, diagnostics, {}, consumer_export=consumer_export
            )
        }.get("acs_wic_takeup_assumed_interim")

    applied = {
        "live_stored_inputs": {
            "wic": {
                "renamed": True,
                "from": "would_claim_wic",
                "to": "takes_up_wic_if_eligible",
                "people_assumed_true": 12,
                "people_allowed_without_decision": 20,
                "flip_condition": "Drop it once microcosm#1156 lands.",
            }
        }
    }
    entry = limitation(applied)
    assert entry["status"] == "reviewed_interim_assumption"
    assert entry["column"] == "takes_up_wic_if_eligible"
    assert entry["people_assumed_true"] == 12
    # The text claims only what the rule did: the people without a decision.
    assert (
        "every person without one (12, all on the ACS spine, of 20" in entry["reason"]
    )
    # A receipt from before the count existed renders no count it lacks.
    older = json.loads(json.dumps(applied))
    del older["live_stored_inputs"]["wic"]["people_allowed_without_decision"]
    older_reason = limitation(older)["reason"]
    assert "None" not in older_reason
    assert "every person without one (12, all on the ACS spine) is set" in older_reason
    assert entry["treatment"] == "Drop it once microcosm#1156 lands."
    assert entry["calibration_blocker"] is False
    assert limitation(None) is None
    assert limitation({}) is None
    assert limitation({"live_stored_inputs": {"wic": {"renamed": False}}}) is None


def _spine_frame(spines, decisions):
    from microcosm.frame import Frame
    from test_support.microcosm_build.us_acs_spm_role import acs_frame

    frame = acs_frame([[(20, 40.0)] for _ in spines])
    person = frame.table("person").copy()
    person["person_spine"] = spines
    person["would_claim_wic"] = pd.Series(decisions, dtype=object)
    person["medicare_part_b_premiums"] = [
        0.0 if decision is not None else np.nan for decision in decisions
    ]
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = person
    return Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )


def test_only_acs_spine_people_may_lack_a_wic_decision() -> None:
    """The tool hands the rule the ACS spine, read from the spine tag."""

    module = _load_tool_module()
    frame = _spine_frame(
        ["asec_puf", "acs_2024_1yr", "acs_2024_1yr"], [False, None, None]
    )

    result = module._with_live_stored_inputs(frame)

    person = result.frame.table("person")
    assert person["takes_up_wic_if_eligible"].tolist() == [False, True, True]
    assert "would_claim_wic" not in person.columns
    assert "medicare_part_b_premiums" not in person.columns
    assert result.provenance["wic"]["people_assumed_true"] == 2
    # Neither retired name, nor the live one, is left for the package gate to
    # refuse.
    engine = stored_inputs.installed_us_engine()
    refused = stored_inputs.undefined_stored_inputs(
        person.columns, engine_variables=engine.variables
    )
    assert not {
        "would_claim_wic",
        "medicare_part_b_premiums",
        "takes_up_wic_if_eligible",
    } & set(refused)

    with pytest.raises(SystemExit, match="did not allow"):
        module._with_live_stored_inputs(
            _spine_frame(["asec_puf", "acs_2024_1yr"], [None, None])
        )


@pytest.mark.parametrize(
    "spine",
    [np.nan, None, b"acs_2024_1yr", "ACS_2024_1YR"],
    ids=["nan", "none", "bytes", "other-label"],
)
def test_an_unreadable_spine_tag_refuses_rather_than_fills(spine) -> None:
    """A person whose tag is not exactly the ACS spine may not lack one."""

    module = _load_tool_module()
    frame = _spine_frame(["acs_2024_1yr", spine], [None, None])

    with pytest.raises(SystemExit, match="did not allow"):
        module._with_live_stored_inputs(frame)


def test_a_person_table_without_the_spine_tag_is_refused() -> None:
    from microcosm.frame import Frame

    module = _load_tool_module()
    frame = _spine_frame(["acs_2024_1yr"], [None])
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["person"] = tables["person"].drop(columns="person_spine")
    untagged = Frame(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )

    with pytest.raises(SystemExit, match="person_spine"):
        module._with_live_stored_inputs(untagged)


@pytest.mark.parametrize(
    ("written_by", "allow_dirty", "match"),
    [
        (None, True, "records no code identity"),
        ({"sha": "abc1234"}, True, "records no code identity"),
        ({"commit": ""}, True, "records no code identity"),
        ({"commit": "0" * 40, "dirty": False}, True, "written by code 0000000"),
        ({"commit": "a" * 40, "dirty": True}, False, "dirty tree"),
        (
            {"commit": "a" * 40},
            False,
            r"does not say the tree was clean \(dirty=None\)",
        ),
        ({"commit": "a" * 40, "dirty": None}, False, "does not say the tree was clean"),
        ({"commit": "a" * 40, "dirty": 0}, False, r"does not say .*\(dirty=0\)"),
    ],
    ids=[
        "absent",
        "short-sha-only",
        "empty",
        "other-commit",
        "dirty-writer",
        "no-dirty-key",
        "dirty-null",
        "dirty-zero",
    ],
)
def test_package_gives_a_build_an_id_only_for_the_code_that_wrote_it(
    written_by, allow_dirty, match
) -> None:
    """The build's ID names the packaging code, so that code must have
    written the calibrated bytes (reviews of microcosm#1309 and #1311)."""

    module = _load_tool_module()
    code = {"sha": "aaaaaaaaa", "commit": "a" * 40, "dirty": False, "branch": "main"}
    export = {} if written_by is None else {"code": written_by}

    with pytest.raises(SystemExit, match=match) as refused:
        module._require_artifact_written_by(export, code, allow_dirty=allow_dirty)
    # Since microcosm#1571 the release is fixed and the build's ID names the
    # code, so no refusal speaks of naming a release.
    assert "release" not in str(refused.value)
    assert "build's ID" in str(refused.value)

    # The abbreviated sha may differ in length between checkouts; only the
    # full commit is compared.
    assert (
        module._require_artifact_written_by(
            {
                "code": {"sha": "aaaaaaa", "commit": "a" * 40, "dirty": False},
                "weights_solved_by": _STARTED_CODE,
            },
            code,
            allow_dirty=False,
        )
        is False
    )
    assert (
        module._require_artifact_written_by(
            {
                "code": {"commit": "a" * 40, "dirty": True},
                "weights_solved_by": _STARTED_CODE,
            },
            code,
            allow_dirty=True,
        )
        is True
    )
    # A record that does not say it was clean marks the build dirty.
    assert (
        module._require_artifact_written_by(
            {"code": {"commit": "a" * 40}, "weights_solved_by": _STARTED_CODE},
            code,
            allow_dirty=True,
        )
        is True
    )


def test_the_writer_binding_speaks_of_the_build_not_the_release() -> None:
    """Since microcosm#1571 a build's ID names the code and the release's ID
    does not; the binding's docstring and the runbook say so."""

    module = _load_tool_module()
    doc = inspect.getdoc(module._require_artifact_written_by)

    assert "build's ID names the packaging code" in doc
    assert "release" not in doc

    runbook = _TEST_PATHS.repository / "docs" / "us-modal-stage-runbook.md"
    text = runbook.read_text()
    start = text.index("For `us-acs-local-release`, run package at the commit")
    paragraph = " ".join(text[start : text.index("\n\n", start)].split())
    assert "The build's ID names the packaging code" in paragraph
    assert "name a release" not in paragraph


@functools.cache
def _tool_module_once():
    """One load of the tool, for tests that patch nothing on it."""

    return _load_tool_module()


@pytest.mark.parametrize(
    ("writer_commit", "packaging_commit"),
    [(1, 1), (True, 1), (["a" * 40], ["a" * 40])],
    ids=["equal-integers", "true-equals-one", "equal-lists"],
)
def test_a_commit_that_is_not_a_string_names_no_code(
    writer_commit, packaging_commit
) -> None:
    """Equal values bind a build to its writer only when they are commit
    strings: ``True == 1`` binds nothing."""

    module = _tool_module_once()
    code = {
        "sha": "aaaaaaa",
        "commit": packaging_commit,
        "dirty": False,
        "branch": "main",
    }
    export = {"code": {"commit": writer_commit, "dirty": False}}

    with pytest.raises(SystemExit, match="records no code identity"):
        module._require_artifact_written_by(export, code, allow_dirty=True)


_HEX = "0123456789abcdef"
#: What a writer record may hold for its tree's state; ``False`` is the only
#: one that says the tree was clean, and it is drawn more often.
_DIRTY_VALUES = st.sampled_from([False, False, False, True, None, 0, 1, "false", ""])


def _packaging_commits():
    """A packaging identity's commit: a full commit, or anything else."""

    return st.one_of(
        st.text(_HEX, min_size=40, max_size=40),
        st.text(_HEX, min_size=40, max_size=40),
        st.text(_HEX, max_size=40),
        st.text(max_size=8),
        st.none(),
        st.booleans(),
        st.integers(),
    )


def _records_naming(commit):
    """A ``consumer_export.json`` whose writer record names ``commit``."""

    record = st.fixed_dictionaries(
        {"commit": st.just(commit)},
        optional={"dirty": _DIRTY_VALUES, "sha": st.just("abc1234")},
    )
    return st.fixed_dictionaries({"code": record})


def _other_records(commit):
    """Any other ``consumer_export.json``, with near misses of ``commit``."""

    near = [commit, 1, True]
    if isinstance(commit, str):
        near += [commit.upper(), commit[:7], f"{commit} "]
    commits = st.one_of(
        st.sampled_from(near),
        st.text(_HEX, max_size=40),
        st.none(),
        st.integers(),
    )
    records = st.one_of(
        st.fixed_dictionaries({"commit": commits}, optional={"dirty": _DIRTY_VALUES}),
        st.fixed_dictionaries(
            {}, optional={"sha": st.just("abc1234"), "dirty": _DIRTY_VALUES}
        ),
        st.none(),
        st.text(max_size=5),
        st.lists(st.just(commit), max_size=2),
    )
    return st.one_of(st.just({}), st.fixed_dictionaries({"code": records}))


@settings(max_examples=200, deadline=None, database=None)
@given(data=st.data())
def test_the_writer_binding_returns_only_for_its_own_clean_or_allowed_writer(
    data,
) -> None:
    """For any writer record and any packaging identity, package goes on only
    when the two commits are equal, non-empty strings and the writer said it
    was clean or dirt is allowed; otherwise it refuses. It reads a writer as
    clean only for an explicit ``dirty: false``.
    """

    module = _tool_module_once()
    commit = data.draw(_packaging_commits())
    code = {
        "sha": "abc1234",
        "commit": commit,
        "dirty": data.draw(st.booleans()),
        "branch": "main",
    }
    # Half the records name the packaging commit, so the dirty rule is reached.
    records = _records_naming if data.draw(st.booleans()) else _other_records
    export = {**data.draw(records(commit)), "weights_solved_by": _STARTED_CODE}
    allow_dirty = data.draw(st.booleans())

    written_by = export.get("code")
    writer_commit = written_by.get("commit") if isinstance(written_by, dict) else None
    same_commit = (
        isinstance(writer_commit, str)
        and writer_commit != ""
        and writer_commit == commit
    )
    said_clean = same_commit and written_by.get("dirty") is False
    if same_commit and (said_clean or allow_dirty):
        writer_dirty = module._require_artifact_written_by(
            export, code, allow_dirty=allow_dirty
        )
        assert writer_dirty is (not said_clean)
    else:
        with pytest.raises(SystemExit):
            module._require_artifact_written_by(export, code, allow_dirty=allow_dirty)


def test_the_recorded_code_identity_carries_the_full_commit() -> None:
    module = _load_tool_module()
    code = module._repo_code_identity(allow_dirty=True)

    assert len(code["commit"]) == 40
    assert code["commit"].startswith(code["sha"])


def test_parse_args_enforces_stage_requirements(tmp_path: Path) -> None:
    module = _load_tool_module()
    base = [
        "--staging-h5",
        str(tmp_path / "staging.h5"),
        "--checkpoint-dir",
        str(tmp_path / "ckpt"),
    ]

    with pytest.raises(SystemExit):
        module._parse_args(["--stage", "materialize", *base])
    with pytest.raises(SystemExit):
        module._parse_args(["--stage", "calibrate", *base])
    with pytest.raises(SystemExit):
        module._parse_args(
            ["--stage", "package", *base, "--out-h5", str(tmp_path / "o.h5")]
        )

    args = module._parse_args(
        [
            "--stage",
            "all",
            *base,
            "--feed",
            str(tmp_path / "facts.jsonl"),
            "--out-h5",
            str(tmp_path / "out.h5"),
            "--out",
            str(tmp_path / "release"),
        ]
    )
    assert args.stages == ["materialize", "calibrate", "qa", "finalize", "package"]
    assert args.out_summary == tmp_path / "out.summary.json"
    assert args.gate_report == tmp_path / "ckpt" / "gate_summary.json"


def test_release_id_prefix_and_manifest_constants() -> None:
    """Build IDs keep their populace-us-2024-buildo-acs-local form; the
    dataset is the local-area release's file (microcosm#1570)."""
    from microcosm.data import contract

    module = _load_tool_module()
    assert module.RELEASE_ID_PREFIX == "populace-us-2024-buildo-acs-local"
    assert module.RELEASE_NAMESPACE == "buildo_acs_local"
    assert module.ARTIFACT_NAME == "microcosm_us_2024_acs_local"
    assert module.ARTIFACT_FILENAME == "microcosm_us_2024_acs_local.h5"
    assert (
        module.ARTIFACT_FILENAME
        == (contract.US_RELEASE_DATASET_FILES[contract.US_LOCAL_RELEASE_ID])
    )
    assert module.HF_REPO_ID == "policyengine/populace-us"


def test_documented_staging_recipe_matches_legacy_and_release_parsers(
    tmp_path: Path,
) -> None:
    release = _load_tool_module()
    staging_builder = _load_staging_builder_module()
    recipe = shlex.split(release.LEGACY_STAGING_REFRESH_RECIPE)

    assert recipe[:3] == [
        "uv",
        "run",
        "tools/build_us_acs_multispine_base.py",
    ]
    staging_args = staging_builder._legacy._parse_args(recipe[3:])
    staging_summary = staging_args.summary or staging_args.out_h5.with_suffix(
        ".summary.json"
    )
    release_args = release._parse_args(
        [
            "--stage",
            "materialize",
            "--staging-h5",
            str(staging_args.out_h5),
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
            "--feed",
            str(tmp_path / "facts.jsonl"),
        ]
    )

    assert release._staging_summary_path(release_args) == staging_summary


def test_do_finalize_requires_calibration_summary(tmp_path: Path) -> None:
    module = _load_tool_module()
    staging = tmp_path / "staging.h5"
    staging.touch()
    (tmp_path / "staging.summary.json").write_text(json.dumps({}))
    args = module._parse_args(
        [
            "--stage",
            "finalize",
            "--staging-h5",
            str(staging),
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
            "--out-h5",
            str(tmp_path / "out.h5"),
        ]
    )

    with pytest.raises(SystemExit, match="No calibration summary"):
        module.do_finalize(args)


def test_local_hours_gate_refuses_missing_source_audit() -> None:
    module = _load_tool_module()
    with pytest.raises(SystemExit, match="staging input-null audit"):
        module._require_local_hours(None, {})


class _SelfEmploymentFrame:
    """A staging stand-in: one ACS row per case plus an ignored ASEC row."""

    def __init__(self, person: pd.DataFrame) -> None:
        self._person = person

    def table(self, entity: str) -> pd.DataFrame:
        assert entity == "person"
        return self._person


def _self_employment_person(
    sstb_on_acs: float, partnership_on_acs_semp: float = 0.0
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "person_spine": ["acs_2024_1yr", "acs_2024_1yr", "asec_puf"],
            "SEMP": [0.0, 1_000.0, np.nan],
            "ADJINC": [1_000_000.0, 1_000_000.0, np.nan],
            "self_employment_income_before_lsr": [0.0, 1_000.0, 50_000.0],
            "sstb_self_employment_income_before_lsr": [sstb_on_acs, 0.0, 9_000.0],
            "farm_operations_income": [0.0, 0.0, 700.0],
            "partnership_self_employment_net_earnings": [0.0, 0.0, 300.0],
            # microcosm#1387: the ASEC row's partnership income is outside
            # the ACS selection, so it never affects the verdict.
            "partnership_income": [2_000.0, partnership_on_acs_semp, 4_000.0],
            "s_corp_income": [0.0, 3_000.0, 0.0],
            "passive_partnership_s_corp_income": [0.0, 0.0, 0.0],
            "person_tax_unit_id": [1, 2, 3],
            "tax_unit_role_input": ["HEAD", "HEAD", "HEAD"],
        }
    )


def test_release_refuses_staging_that_stacks_self_employment_on_semp() -> None:
    module = _load_tool_module()

    module._require_acs_self_employment_identity(
        _SelfEmploymentFrame(_self_employment_person(0.0))
    )
    with pytest.raises(SystemExit, match="counts that income twice"):
        module._require_acs_self_employment_identity(
            _SelfEmploymentFrame(_self_employment_person(2_500.0))
        )
    with pytest.raises(SystemExit, match="no person_spine"):
        module._require_acs_self_employment_identity(
            _SelfEmploymentFrame(
                _self_employment_person(0.0).drop(columns=["person_spine"])
            )
        )


def test_release_refuses_partnership_income_that_semp_already_holds() -> None:
    """An ACS row's SEMP includes its partnership income (microcosm#1387).

    A partnership draw on the ACS row that reports SEMP is refused; the same
    amount on the ASEC row, and S-corp income on the ACS row, pass.
    """

    module = _load_tool_module()

    with pytest.raises(SystemExit, match="ACS SEMP already includes"):
        module._require_acs_self_employment_identity(
            _SelfEmploymentFrame(
                _self_employment_person(0.0, partnership_on_acs_semp=2_500.0)
            )
        )


@pytest.mark.parametrize(
    ("partnership", "failure"),
    (
        (np.nan, "never modeled"),
        (np.inf, "an infinite partnership"),
        (-np.inf, "an infinite partnership"),
    ),
)
def test_release_names_a_rebuild_only_for_income_counted_twice(
    partnership: float, failure: str
) -> None:
    """A rebuild cures a double count, not a blank or infinite cell (#1387)."""

    module = _load_tool_module()
    person = _self_employment_person(0.0)
    # The ACS row that reports SEMP: a blank partnership cell is unmodeled and
    # an infinite one is not a dollar amount, so neither is counted twice.
    person.loc[1, "partnership_income"] = partnership

    with pytest.raises(SystemExit) as refused:
        module._require_acs_self_employment_identity(_SelfEmploymentFrame(person))

    assert failure in str(refused.value)
    assert "must be rebuilt" not in str(refused.value)
    with pytest.raises(SystemExit, match="must be rebuilt"):
        module._require_acs_self_employment_identity(
            _SelfEmploymentFrame(
                _self_employment_person(0.0, partnership_on_acs_semp=2_500.0)
            )
        )


def test_release_checks_self_employment_wherever_it_loads_staging() -> None:
    module = _load_tool_module()

    # Materialize loads the staging H5 only in _staging_rung, as the column
    # subset its steps read at every size (tracker task 3.1 · 7), and hands
    # the load straight to _checked_staging_rung, which runs both checks.
    materialize = ast.unparse(ast.parse(inspect.getsource(module.do_materialize)))
    assert "_staging_rung(args, staging_summary" in materialize
    assert "_load_staging" not in materialize
    (rung,) = ast.parse(textwrap.dedent(inspect.getsource(module._staging_rung))).body
    calls = [
        node
        for node in ast.walk(rung)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    # Every call in _staging_rung that loads is a staging load, and each one
    # is the frame _checked_staging_rung receives.
    loads = [node for node in calls if "load" in node.func.id.lower()]
    checked_frames = [
        node.args[0] for node in calls if node.func.id == "_checked_staging_rung"
    ]
    assert sorted(node.func.id for node in loads) == ["_load_staging_columns"]
    assert all(any(load is frame for frame in checked_frames) for load in loads)

    simple_statements = (ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign)
    for stage, step in (
        (module._checked_staging_rung, "materialize"),
        (module._write_calibrated_artifact, "calibrate"),
    ):
        # Each check is its own stage of us/checks.json (microcosm#2172),
        # run on the frame just loaded: the hours check, then the
        # self-employment one. The statements may sit in a nested block (the
        # calibrated write runs them inside the try that closes the staging
        # H5), so every block of the function is searched.
        (function,) = ast.parse(textwrap.dedent(inspect.getsource(stage))).body
        checked = 0
        for node in ast.walk(function):
            for field in ("body", "orelse", "finalbody"):
                block = getattr(node, field, None)
                if not isinstance(block, list):
                    continue
                for index, statement in enumerate(block):
                    text = ast.unparse(statement)
                    if isinstance(statement, simple_statements) and (
                        f"_local_check('local.hours_{step}'" in text
                    ):
                        assert "EvidenceContext(frame=frame" in text
                        assert (
                            "_local_check("
                            f"'local.self_employment_identity_{step}', "
                            "EvidenceContext(frame=frame))"
                        ) in ast.unparse(block[index + 1])
                        checked += 1
        assert checked == 1, stage.__name__


def test_local_hours_failure_propagates_to_release_boundary(monkeypatch) -> None:
    from microcosm.build.gates import GateResult

    module = _load_tool_module()
    seen = []

    def failed_gate(frame, *, source_null_audit):
        seen.append((frame, source_null_audit))
        return GateResult(
            name="acs_local_hours_signal",
            passed=False,
            failures=("acs_2024_1yr: unresolved hours",),
        )

    monkeypatch.setattr(module, "acs_local_hours_signal_gate", failed_gate)
    marker = object()
    audit = [{"entity": "person", "column": "weekly_hours_worked_before_lsr"}]
    with pytest.raises(SystemExit, match="acs_2024_1yr: unresolved hours"):
        module._require_local_hours(marker, {"reviewed_engine_input_nulls": audit})
    assert seen == [(marker, audit)]


def test_reviewed_null_fill_refuses_to_default_fill_take_up(tmp_path) -> None:
    """microcosm#1019: a missing take-up cell is refused even when registered,
    because the engine default ``True`` is universal take-up."""

    from microcosm.frame import Frame

    module = _load_tool_module()
    frame = _plausible_hours_frame()
    spm_unit = frame.table("spm_unit").assign(
        takes_up_snap_if_eligible=[True, False] * 3 + [np.nan] * 2
    )
    frame = Frame(
        {
            entity: spm_unit if entity == "spm_unit" else frame.table(entity)
            for entity in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    summary = tmp_path / "staging.summary.json"
    summary.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {
                        "entity": "spm_unit",
                        "column": "takes_up_snap_if_eligible",
                        "missing_rows": 2,
                    }
                ]
            }
        )
    )
    with pytest.raises(
        module.DeniedDefaultFillError,
        match=r"spm_unit\.takes_up_snap_if_eligible \(2 null rows\)",
    ):
        module.fill_reviewed_nulls(frame, summary)
    assert spm_unit["takes_up_snap_if_eligible"].isna().sum() == 2


_ENGINE_FREE_FILLS = (
    ("person", "is_snap_abawd_discretionary_exempt"),
    ("spm_unit", "receives_housing_assistance"),
    ("person", "takes_up_medicare_if_eligible"),
    ("person", "takes_up_head_start_if_eligible"),
)

#: A current materialize receipt, as run_identity.json records it: the
#: engine-free fills and the ACS VEH availability receipt (#1064 review).
_TAKE_UP_RECEIPT = {
    "seed": 0,
    "assigned_sha256": "a" * 64,
    "engine_free_fills": {
        "issue": "microcosm#1022",
        "columns": {column: {} for _, column in _ENGINE_FREE_FILLS},
        "vehicles_available": {"households": 4},
    },
}


def test_take_up_consumers_refuse_a_checkpoint_without_the_assignment() -> None:
    module = _load_tool_module()
    for identity in (
        {},
        {"acs_local_take_up": {**_TAKE_UP_RECEIPT, "seed": "0"}},
        {"acs_local_take_up": {"seed": 0, "engine_free_fills": {}}},
    ):
        with pytest.raises(SystemExit, match="Re-run --stage materialize"):
            module._recorded_take_up(identity)
    recorded = {**_TAKE_UP_RECEIPT, "seed": 3}
    assert module._recorded_take_up({"acs_local_take_up": recorded}) == recorded


@pytest.mark.parametrize(
    "fills", [None, {}, {"issue": "microcosm#1019"}], ids=["absent", "empty", "stale"]
)
def test_take_up_consumers_refuse_a_pre_1022_checkpoint(fills) -> None:
    """A checkpoint materialized before #1022 calibrated against ACS rows
    whose three engine-free inputs sat at the engine default."""

    module = _load_tool_module()
    receipt = {"seed": 0, "assigned_sha256": "a" * 64}
    if fills is not None:
        receipt["engine_free_fills"] = fills
    with pytest.raises(SystemExit, match=r"microcosm#1022.*Re-run --stage materialize"):
        module._recorded_take_up({"acs_local_take_up": receipt})


def test_take_up_consumers_refuse_a_checkpoint_before_the_head_start_fill() -> None:
    """A checkpoint whose engine-free fills omit Head Start take-up
    calibrated against its engine default, universal take-up."""

    module = _load_tool_module()
    fills = dict(_TAKE_UP_RECEIPT["engine_free_fills"])
    fills["columns"] = {
        column: {}
        for column in fills["columns"]
        if column != "takes_up_head_start_if_eligible"
    }
    receipt = {**_TAKE_UP_RECEIPT, "engine_free_fills": fills}
    with pytest.raises(SystemExit, match=r"without Head Start take-up"):
        module._recorded_take_up({"acs_local_take_up": receipt})


@pytest.mark.parametrize(
    "owned_fill, availability",
    [(True, False), (True, True), (False, False)],
    ids=["before_the_1064_review", "owned_fill", "no_availability_receipt"],
)
def test_take_up_consumers_refuse_a_checkpoint_that_wrote_veh_as_the_owned_count(
    owned_fill, availability
) -> None:
    """microcosm#1064 review: before it, materialize wrote ACS VEH (vehicles
    available) as household_vehicles_owned, recorded it as a fill and kept
    no availability receipt. Its engine pass and digest cover counts this
    build no longer writes, so calibrate and the export refuse it early."""

    module = _load_tool_module()
    fills = {
        "issue": "microcosm#1022",
        "columns": {column: {} for _, column in _ENGINE_FREE_FILLS},
    }
    if owned_fill:
        fills["columns"]["household_vehicles_owned"] = {"filled_rows": 4}
    if availability:
        fills["vehicles_available"] = {"households": 4}
    receipt = {**_TAKE_UP_RECEIPT, "engine_free_fills": fills}
    with pytest.raises(
        SystemExit,
        match=r"ACS VEH written as the owned vehicle count.*Re-run --stage materialize",
    ):
        module._recorded_take_up({"acs_local_take_up": receipt})


def test_engine_free_fills_are_never_default_filled() -> None:
    """microcosm#1022: each engine default ignores measured or donor evidence
    on ACS rows. Both vehicle columns keep their reviewed default: the ACS has
    no value item, and VEH counts vehicles available, not owned (#1064
    review)."""

    module = _load_tool_module()
    for key in _ENGINE_FREE_FILLS:
        assert key in module.NEVER_DEFAULT_FILLED
        assert "microcosm#1022" in module._NEVER_DEFAULT_FILLED_REASONS[key]
    for column in ("household_vehicles_owned", "household_vehicles_value"):
        assert ("household", column) not in module.NEVER_DEFAULT_FILLED


def test_reviewed_null_fill_allows_the_acs_owned_vehicle_count(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1064 review: the ACS owned vehicle count is a reviewed
    default fill again. The fill gets past the never-default refusal and on to
    the engine import, which this engine-free test blocks, instead of raising
    DeniedDefaultFillError."""

    from microcosm.frame import Frame

    module = _load_tool_module()
    frame = _plausible_hours_frame()
    n = len(frame.table("household"))
    household = frame.table("household").assign(
        household_vehicles_owned=np.where(
            np.arange(n) < n // 2, np.arange(n) % 3, np.nan
        )
    )
    frame = Frame(
        {
            name: household if name == "household" else frame.table(name)
            for name in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    summary = tmp_path / "staging.summary.json"
    summary.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {
                        "entity": "household",
                        "column": "household_vehicles_owned",
                        "missing_rows": n - n // 2,
                    }
                ]
            }
        )
    )
    monkeypatch.setitem(sys.modules, "policyengine_us", None)
    with pytest.raises(ImportError):
        module.fill_reviewed_nulls(frame, summary)


@pytest.mark.parametrize("entity,column", _ENGINE_FREE_FILLS)
def test_reviewed_null_fill_refuses_to_default_fill_engine_free_inputs(
    tmp_path, entity, column
) -> None:
    from microcosm.frame import Frame

    module = _load_tool_module()
    frame = _plausible_hours_frame()
    table = frame.table(entity).assign(**{column: [True, False] * 3 + [np.nan] * 2})
    frame = Frame(
        {
            name: table if name == entity else frame.table(name)
            for name in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    summary = tmp_path / "staging.summary.json"
    summary.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {"entity": entity, "column": column, "missing_rows": 2}
                ]
            }
        )
    )
    with pytest.raises(
        module.DeniedDefaultFillError, match=rf"{entity}\.{column} \(2 null rows\)"
    ):
        module.fill_reviewed_nulls(frame, summary)
    assert table[column].isna().sum() == 2


_IMMIGRATION_COLUMNS = (
    "immigration_status_str",
    "ssn_card_type",
    "years_since_us_entry",
)


def test_immigration_inputs_are_never_default_filled() -> None:
    """microcosm#1020: the engine defaults are a citizen with a valid SSN and
    5 years since entry, so none of the three may ever be the fill."""

    module = _load_tool_module()
    for column in _IMMIGRATION_COLUMNS:
        assert ("person", column) in module.NEVER_DEFAULT_FILLED


def test_reviewed_null_fill_refuses_to_default_fill_immigration(tmp_path) -> None:
    """A missing immigration cell is refused even when the staging register
    lists it: the default fill is how every ACS person became a citizen."""

    from microcosm.frame import Frame

    module = _load_tool_module()
    frame = _plausible_hours_frame()
    person = frame.table("person").assign(
        immigration_status_str=["CITIZEN"] * 5 + [None] * 3,
        ssn_card_type=["CITIZEN"] * 5 + [None] * 3,
        years_since_us_entry=[40.0] * 7 + [np.nan],
    )
    frame = Frame(
        {
            entity: person if entity == "person" else frame.table(entity)
            for entity in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    summary = tmp_path / "staging.summary.json"
    summary.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {"entity": "person", "column": column, "missing_rows": 3}
                    for column in _IMMIGRATION_COLUMNS
                ]
            }
        )
    )
    with pytest.raises(module.DeniedDefaultFillError) as exc:
        module.fill_reviewed_nulls(frame, summary)
    message = str(exc.value)
    assert "person.immigration_status_str (3 null rows)" in message
    assert "person.ssn_card_type (3 null rows)" in message
    assert "person.years_since_us_entry (1 null rows)" in message
    assert "microcosm#1020" in message
    assert "re-run staging" in message
    # Refused before anything was filled.
    assert person["ssn_card_type"].isna().sum() == 3
    assert person["years_since_us_entry"].isna().sum() == 1


def _residual_controls(**worker_overrides) -> dict:
    """A donor-residual controls block (microcosm#1052 review, microcosm#767).

    The humanitarian block carries one entry per packaged stock draw, each
    targeted at its donor residual.
    """

    from microcosm.build.us_runtime.immigration import us_immigration_controls

    def status(control: float, donor: float, assigned: float) -> dict:
        return {
            "control": control,
            "donor_delivered": donor,
            "residual": max(0.0, control - donor),
            "acs_assigned": assigned,
            "pooled_total": donor + assigned,
        }

    humanitarian = {}
    for draw in us_immigration_controls().humanitarian:
        entry = status(draw.target, 0.4 * draw.target, 0.6 * draw.target)
        entry["target"] = entry.pop("control")
        humanitarian[draw.label] = entry
    return {
        "method": "national_control_minus_donor_pooled_delivered_v3",
        "statuses": {
            "undocumented_workers": {
                **status(9.7e6, 3.0e6, 6.7e6),
                **worker_overrides,
            },
            "undocumented_students": status(4.08e5, 1.0e5, 3.08e5),
        },
        "humanitarian": humanitarian,
    }


def _staging_immigration_summary(**overrides) -> dict:
    """The two entries a current staging run records (microcosm#1020)."""

    summary = {
        "acs_local_immigration": {
            "issue": "microcosm#1020",
            "seed": 0,
            "assigned_sha256": "b" * 64,
            "controls": _residual_controls(),
        },
        "acs_local_immigration_gate": {
            "name": "acs_local_immigration_signal",
            "passed": True,
            "failures": [],
        },
    }
    summary.update(overrides)
    return summary


@pytest.mark.parametrize(
    "summary",
    [
        {},
        _staging_immigration_summary(acs_local_immigration_gate=None),
        _staging_immigration_summary(acs_local_immigration=None),
        _staging_immigration_summary(
            acs_local_immigration_gate={"passed": False, "failures": ["invented"]}
        ),
        _staging_immigration_summary(acs_local_immigration_gate={"passed": "true"}),
        _staging_immigration_summary(
            acs_local_immigration={"issue": "microcosm#1019", "assigned_sha256": "b"}
        ),
        _staging_immigration_summary(acs_local_immigration={"issue": "microcosm#1020"}),
        _staging_immigration_summary(
            acs_local_immigration={
                "issue": "microcosm#1020",
                "assigned_sha256": "b" * 64,
            }
        ),
        _staging_immigration_summary(
            acs_local_immigration={
                "issue": "microcosm#1020",
                "assigned_sha256": "b" * 64,
                "controls": _residual_controls(residual=9.7e6 * 2 / 3),
            }
        ),
        _staging_immigration_summary(
            acs_local_immigration={
                "issue": "microcosm#1020",
                "assigned_sha256": "b" * 64,
                "controls": {
                    **_residual_controls(),
                    "method": "national_control_minus_donor_pooled_delivered",
                },
            }
        ),
        _staging_immigration_summary(
            acs_local_immigration={
                "issue": "microcosm#1020",
                "assigned_sha256": "b" * 64,
                "controls": {
                    key: value
                    for key, value in _residual_controls().items()
                    if key != "humanitarian"
                },
            }
        ),
    ],
    ids=[
        "pre-1020-staging",
        "no-gate",
        "no-receipt",
        "gate-failed",
        "gate-truthy-not-true",
        "wrong-issue",
        "no-digest",
        "pre-1052-review-share-scaled",
        "targets-not-the-donor-residual",
        "pre-767-no-humanitarian-residuals",
        "no-humanitarian-block",
    ],
)
def test_immigration_consumers_refuse_a_staging_run_without_the_stage(summary):
    module = _load_tool_module()
    with pytest.raises(SystemExit, match="Re-run staging"):
        module._require_local_immigration(summary)


def test_immigration_consumers_accept_a_current_staging_run() -> None:
    module = _load_tool_module()
    summary = _staging_immigration_summary()
    assert (
        module._require_local_immigration(summary) == summary["acs_local_immigration"]
    )


def test_materialize_refuses_a_pre_1020_staging_before_hashing_it(
    tmp_path, monkeypatch
) -> None:
    """The refusal comes before the staging H5 is hashed or loaded."""

    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    (tmp_path / "staging.h5").write_bytes(b"staging")
    (tmp_path / "staging.summary.json").write_text(
        json.dumps({"reviewed_engine_input_nulls": [{"entity": "person"}]})
    )
    monkeypatch.setattr(
        module,
        "state_admin_surface",
        lambda *a, **k: module.AdminSurface([], [], {}),
    )
    # microcosm#1335, #1760: the stage reads the ladder for the compile and
    # checks geography labels before the staging summary.
    monkeypatch.setattr(module, "population_ladder_input", lambda *a, **k: None)
    monkeypatch.setattr(module, "require_one_label_per_geography", lambda *a, **k: None)
    touched = []
    monkeypatch.setattr(module, "_sha256", lambda path: touched.append(path))
    monkeypatch.setattr(
        module,
        "_load_staging_columns",
        lambda path, *_columns, **_options: touched.append(path),
    )
    with pytest.raises(SystemExit, match="Re-run staging"):
        module.do_materialize(args)
    assert touched == []
    assert not (args.checkpoint_dir / "run_identity.json").exists()


def test_calibrate_refuses_a_pre_1020_staging_before_solving(
    tmp_path, monkeypatch
) -> None:
    """A checkpoint materialized before #1020 is refused before hours of
    solving, not by the consumer export at the end of the stage."""

    module = _load_tool_module()
    args = module._parse_args(
        [
            "--stage",
            "calibrate",
            "--staging-h5",
            str(tmp_path / "staging.h5"),
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
            "--out-h5",
            str(tmp_path / "out.h5"),
        ]
    )
    (tmp_path / "staging.summary.json").write_text(json.dumps({}))
    monkeypatch.setattr(
        module,
        "_verify_run_identity",
        lambda a: {"acs_local_take_up": _TAKE_UP_RECEIPT},
    )
    monkeypatch.setattr(
        module,
        "load_lean_frame",
        lambda *a, **k: pytest.fail("calibrate loaded the checkpoint"),
    )
    with pytest.raises(SystemExit, match="Re-run staging"):
        module.do_calibrate(args)


def test_disability_inputs_are_never_default_filled() -> None:
    """microcosm#1021: the engine default False removes every disability
    exemption, so neither flag may ever be the reviewed-null fill."""

    module = _load_tool_module()
    for column in ("is_disabled", "is_blind"):
        assert ("person", column) in module.NEVER_DEFAULT_FILLED
    # weeks_worked is an input since policyengine-us#9660 and takes its
    # reviewed fill in its blank cells, so it is not never-default.
    assert ("person", "weeks_worked") not in module.NEVER_DEFAULT_FILLED


def test_reviewed_null_fill_refuses_to_default_fill_disability(tmp_path) -> None:
    from microcosm.frame import Frame

    module = _load_tool_module()
    frame = _plausible_hours_frame()
    person = frame.table("person").assign(
        is_disabled=[True, False] * 3 + [None, None],
        is_blind=[False] * 8,
    )
    frame = Frame(
        {
            entity: person if entity == "person" else frame.table(entity)
            for entity in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    summary = tmp_path / "staging.summary.json"
    summary.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {"entity": "person", "column": "is_disabled", "missing_rows": 2}
                ]
            }
        )
    )
    with pytest.raises(module.DeniedDefaultFillError) as exc:
        module.fill_reviewed_nulls(frame, summary)
    message = str(exc.value)
    assert "person.is_disabled (2 null rows)" in message
    assert "microcosm#1021" in message
    assert "is_blind" not in message
    assert person["is_disabled"].isna().sum() == 2


def _staging_work_disability_summary(**overrides) -> dict:
    """A current staging run's immigration and work/disability entries."""

    native = {"source": "acs_2024_1yr_native", "imputed_rows": 0}
    summary = _staging_immigration_summary(
        acs_local_work_disability={
            "issue": "microcosm#1021",
            "acs_persons": 4,
            "is_disabled": dict(native),
            "is_blind": dict(native),
        },
        acs_local_work_disability_gate={
            "name": "acs_local_work_disability_signal",
            "passed": True,
            "failures": [],
        },
    )
    summary.update(overrides)
    return summary


def _work_disability_receipt(**column_overrides) -> dict:
    receipt = _staging_work_disability_summary()["acs_local_work_disability"]
    for column, entry in column_overrides.items():
        receipt[column] = entry
    return receipt


_INCOME_TRANSFER_COLUMNS = (
    "child_support_received",
    "child_support_expense",
    "workers_compensation",
    "disability_benefits",
    "taxable_401k_distributions",
    "taxable_403b_distributions",
    "taxable_sep_distributions",
    "keogh_distributions",
    "tax_exempt_ira_distributions",
)


def _income_receipt(**overrides) -> dict:
    receipt = {
        "issue": "microcosm#1022",
        "method": "separate_local_qrf_pass_oip_aligned_retp_missing_cells_only",
        "donor_channel": "asec",
        "columns": {
            column: {"imputed_rows": 3, "unmodeled_rows": 0}
            for column in _INCOME_TRANSFER_COLUMNS
        },
    }
    receipt.update(overrides)
    return receipt


def _staging_income_summary(**overrides) -> dict:
    """A current staging run through the income transfer (microcosm#1022)."""

    summary = _staging_work_disability_summary(
        acs_local_income_transfer=_income_receipt(),
        acs_local_income_transfer_gate={
            "name": "acs_local_income_transfer_signal",
            "passed": True,
            "failures": [],
        },
    )
    summary.update(overrides)
    return summary


@pytest.mark.parametrize(
    "summary",
    [
        _staging_work_disability_summary(),
        _staging_income_summary(acs_local_income_transfer_gate=None),
        _staging_income_summary(acs_local_income_transfer=None),
        _staging_income_summary(
            acs_local_income_transfer_gate={"passed": False, "failures": ["x"]}
        ),
        _staging_income_summary(acs_local_income_transfer_gate={"passed": "true"}),
        _staging_income_summary(
            acs_local_income_transfer=_income_receipt(issue="microcosm#1021")
        ),
        _staging_income_summary(
            acs_local_income_transfer=_income_receipt(donor_channel="puf")
        ),
        # A staging run before the reviewed OIP and aligned-RETP predictors.
        _staging_income_summary(
            acs_local_income_transfer=_income_receipt(
                method="separate_local_qrf_pass_missing_cells_only"
            )
        ),
        _staging_income_summary(
            acs_local_income_transfer=_income_receipt(
                columns={
                    column: {"imputed_rows": 3, "unmodeled_rows": 0}
                    for column in _INCOME_TRANSFER_COLUMNS[1:]
                }
            )
        ),
        _staging_income_summary(
            acs_local_income_transfer=_income_receipt(
                columns={
                    column: {"imputed_rows": 3, "unmodeled_rows": 2}
                    for column in _INCOME_TRANSFER_COLUMNS
                }
            )
        ),
    ],
    ids=[
        "pre-1022-staging",
        "no-gate",
        "no-receipt",
        "failed-gate",
        "truthy-gate",
        "wrong-issue",
        "wrong-donor-channel",
        "stale-method",
        "missing-column",
        "unmodeled-rows",
    ],
)
def test_income_transfer_consumers_refuse_a_staging_run_without_the_pass(summary):
    module = _load_tool_module()
    with pytest.raises(SystemExit, match=r"microcosm#1022.*Re-run"):
        module._require_local_income_transfer(summary)


def _dependent_income_summary(**overrides) -> dict:
    return {
        "acs_local_dependent_income": {
            "method": ACS_LOCAL_DEPENDENT_INCOME_METHOD,
            "dependents_15_plus": 3,
            "untouched_before_sha256": "a" * 64,
            "untouched_after_sha256": "a" * 64,
        },
        "acs_local_dependent_income_gate": {
            "name": "acs_local_dependent_income_signal",
            "passed": True,
            "failures": [],
        },
        **overrides,
    }


def _staging_dependent_income_summary(**overrides) -> dict:
    """A current staging run through the ACS dependents' own answers."""

    return {**_staging_income_summary(), **_dependent_income_summary(), **overrides}


@pytest.mark.parametrize(
    "summary",
    [
        {},
        _dependent_income_summary(acs_local_dependent_income=None),
        _dependent_income_summary(acs_local_dependent_income={}),
        _dependent_income_summary(acs_local_dependent_income_gate=None),
        _dependent_income_summary(
            acs_local_dependent_income_gate={"passed": False, "failures": ["x"]}
        ),
        _dependent_income_summary(acs_local_dependent_income_gate={"passed": "true"}),
    ],
    ids=[
        "staging-before-the-step",
        "no-receipt",
        "empty-receipt",
        "no-gate",
        "failed-gate",
        "truthy-gate",
    ],
)
def test_consumers_refuse_a_staging_run_without_dependents_answers(summary) -> None:
    module = _load_tool_module()
    with pytest.raises(SystemExit, match="dependent income step.*Re-run"):
        module._require_local_dependent_income(summary)


@pytest.mark.parametrize("output", [None, {}, {"sha256": "b" * 64}])
def test_a_summary_covers_only_the_staging_file_it_records(output) -> None:
    module = _load_tool_module()
    module._require_summary_of_staging({"output": {"sha256": "a" * 64}}, "a" * 64)
    with pytest.raises(SystemExit, match="describes another file"):
        module._require_summary_of_staging({"output": output}, "a" * 64)


def _older_dependents_step(summary: dict) -> str:
    summary["acs_local_dependent_income"]["method"] = "own_answers_v1"
    return "no passing ACS dependent income step"


def _another_staging_file(summary: dict) -> str:
    summary["output"]["sha256"] = "b" * 64
    return "describes another file"


def _another_staging_engine(summary: dict) -> str:
    summary["engine_versions"] = {"policyengine_us": "0.0.1"}
    return "re-run staging on this engine"


@pytest.mark.parametrize("stage", ["finalize", "package"])
@pytest.mark.parametrize(
    "spoil", [_older_dependents_step, _another_staging_file, _another_staging_engine]
)
def test_the_last_stages_refuse_staging_without_dependents_answers(
    tmp_path, monkeypatch, stage, spoil
) -> None:
    """Both stages state that dependents hold their own answers, so a resumed
    run can't reach them on staging that doesn't show it, or that another
    policyengine-us made."""

    module = _load_tool_module()
    if stage == "finalize":
        args = _finalize_args(module, tmp_path)
        (args.checkpoint_dir / "run_identity.json").write_text(
            json.dumps(
                {
                    "staging_sha256": module._sha256(args.staging_h5),
                    "engine_versions": _this_engine(module),
                }
            )
        )
        monkeypatch.setattr(module, "_require_reviewed_donor_lineage", lambda s: None)
        run = module.do_finalize
    else:
        args = _package_evidence_args(
            module, tmp_path, monkeypatch, hours_report={"passed": True}
        )
        run = module.do_package
    path = module._staging_summary_path(args)
    summary = json.loads(path.read_text())
    reason = spoil(summary)
    path.write_text(json.dumps(summary))
    with pytest.raises(SystemExit, match=reason):
        run(args)


def _no_dependents_step(summary: dict) -> str:
    del summary["acs_local_dependent_income"]
    return "no passing ACS dependent income step"


@pytest.mark.parametrize("stage", ["calibrate", "export"])
@pytest.mark.parametrize(
    "spoil",
    [
        _no_dependents_step,
        _older_dependents_step,
        _another_staging_file,
        _another_staging_engine,
    ],
)
def test_calibrate_and_the_export_refuse_the_same_staging_before_reading_it(
    tmp_path, monkeypatch, stage, spoil
) -> None:
    """Each stage judges the summary it loaded, so one written after the run
    began can't stand in for the staging file's own."""

    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    identity = {"staging_sha256": "a" * 64, "acs_local_take_up": _TAKE_UP_RECEIPT}
    summary = _staging_spm_unit_summary(output={"sha256": "a" * 64})
    reason = spoil(summary)
    module._staging_summary_path(args).write_text(json.dumps(summary))
    monkeypatch.setattr(module, "_verify_run_identity", lambda a: identity)
    for name in ("load_lean_frame", "_open_staging_for_calibrated_write"):
        monkeypatch.setattr(
            module, name, lambda *a, **k: pytest.fail("the stage read its frame")
        )
    with pytest.raises(SystemExit, match=reason):
        if stage == "calibrate":
            module.do_calibrate(args)
        else:
            module._write_calibrated_artifact(
                args, np.ones(1), identity, {}, code=_STARTED_CODE
            )


@pytest.mark.parametrize("spoil", [_no_dependents_step, _older_dependents_step])
def test_materialize_refuses_staging_without_dependents_answers_before_hashing_it(
    tmp_path, monkeypatch, spoil
) -> None:
    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    (tmp_path / "staging.h5").write_bytes(b"staging")
    summary = _staging_spm_unit_summary(
        reviewed_engine_input_nulls=[{"entity": "person"}]
    )
    reason = spoil(summary)
    (tmp_path / "staging.summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(
        module,
        "state_admin_surface",
        lambda *a, **k: module.AdminSurface([], [], {}),
    )
    for name in ("population_ladder_input", "require_one_label_per_geography"):
        monkeypatch.setattr(module, name, lambda *a, **k: None)
    for name in ("_sha256", "_load_staging_frame"):
        monkeypatch.setattr(
            module, name, lambda *a, **k: pytest.fail("materialize read the staging H5")
        )
    with pytest.raises(SystemExit, match=reason):
        module.do_materialize(args)
    assert not (args.checkpoint_dir / "run_identity.json").exists()


@pytest.mark.parametrize("stage", ["finalize", "package"])
def test_the_last_stages_judge_the_summary_they_loaded(
    tmp_path, monkeypatch, stage
) -> None:
    """The summary changes between a stage's read and its identity check. The
    stage goes on to use the one it read, so that is the one refused."""

    module = _load_tool_module()
    if stage == "finalize":
        args = _finalize_args(module, tmp_path)
        (args.checkpoint_dir / "run_identity.json").write_text(
            json.dumps(
                {
                    "staging_sha256": module._sha256(args.staging_h5),
                    "engine_versions": _this_engine(module),
                }
            )
        )
        monkeypatch.setattr(module, "_require_reviewed_donor_lineage", lambda s: None)
        run = module.do_finalize
    else:
        args = _package_evidence_args(
            module, tmp_path, monkeypatch, hours_report={"passed": True}
        )
        run = module.do_package
    path = module._staging_summary_path(args)
    right = path.read_text()
    summary = json.loads(right)
    reason = _another_staging_file(summary)
    path.write_text(json.dumps(summary))
    verify = module._verify_run_identity

    def replaced_then_verified(a):
        path.write_text(right)
        return verify(a)

    monkeypatch.setattr(module, "_verify_run_identity", replaced_then_verified)
    with pytest.raises(SystemExit, match=reason):
        run(args)


def test_materialize_refuses_a_summary_of_another_staging_file(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    (tmp_path / "staging.h5").write_bytes(b"older staging")
    summary = _staging_spm_unit_summary(
        reviewed_engine_input_nulls=[{"entity": "person"}],
        engine_versions={"policyengine_us": module._installed_engine_version()},
        output={"sha256": "a" * 64},
    )
    (tmp_path / "staging.summary.json").write_text(json.dumps(summary))
    monkeypatch.setattr(
        module,
        "state_admin_surface",
        lambda *a, **k: module.AdminSurface([], [], {}),
    )
    for name in (
        "population_ladder_input",
        "require_one_label_per_geography",
        "acs_local_ssi_medicaid_take_up_targets",
        "acs_local_aca_take_up_targets",
        "acs_local_snap_take_up_targets",
    ):
        monkeypatch.setattr(module, name, lambda *a, **k: None)
    monkeypatch.setattr(
        module, "_staging_rung", lambda *a, **k: pytest.fail("the frame was loaded")
    )
    with pytest.raises(SystemExit, match="describes another file"):
        module.do_materialize(args)
    assert not (args.checkpoint_dir / "run_identity.json").exists()


def test_income_transfer_consumers_accept_a_current_staging_run() -> None:
    module = _load_tool_module()
    summary = _staging_income_summary()
    assert (
        module._require_local_income_transfer(summary)
        == summary["acs_local_income_transfer"]
    )


#: The pinned full SIPP 2023 file (ssi_disability_criteria's donor pin).
_SIPP_SHA256 = "5c30439e365fc26483318ef61d1d8f4bb2f0e9d6bb47c22c06756a7698733ee2"


def _ssi_disability_receipt(**overrides) -> dict:
    receipt = {
        "issue": "microcosm#1022",
        "column": "meets_ssi_disability_criteria",
        "method": "archived_sipp_qrf_on_acs_rows_missing_cells_only",
        "filled_rows": 9,
        "unfilled_acs_rows": 0,
        "sipp_donor": {"sha256": _SIPP_SHA256},
    }
    receipt.update(overrides)
    return receipt


def _staged_ssi_criteria(acs_true_rows: int = 0) -> dict:
    """A staging SSI receipt with ``acs_true_rows`` criteria-positive ACS persons.

    The package stage's SSI take-up release block reads this count. The
    package fixtures default to 0, a run the block lets through without any
    SSI take-up handling.
    """

    return _ssi_disability_receipt(
        outcome={"acs_true_rows": acs_true_rows, "filled_true_rows": acs_true_rows}
    )


def _staging_ssi_disability_summary(**overrides) -> dict:
    """A current staging run through the SSI disability criteria (microcosm#1022)."""

    summary = _staging_dependent_income_summary(
        acs_local_ssi_disability=_ssi_disability_receipt(),
        acs_local_ssi_disability_gate={
            "name": "acs_local_ssi_disability_signal",
            "passed": True,
            "failures": [],
        },
    )
    summary.update(overrides)
    return summary


@pytest.mark.parametrize(
    "summary",
    [
        _staging_income_summary(),
        _staging_ssi_disability_summary(acs_local_ssi_disability_gate=None),
        _staging_ssi_disability_summary(acs_local_ssi_disability=None),
        _staging_ssi_disability_summary(
            acs_local_ssi_disability_gate={"passed": False, "failures": ["x"]}
        ),
        _staging_ssi_disability_summary(
            acs_local_ssi_disability_gate={"passed": "true"}
        ),
        _staging_ssi_disability_summary(
            acs_local_ssi_disability=_ssi_disability_receipt(issue="microcosm#1021")
        ),
        _staging_ssi_disability_summary(
            acs_local_ssi_disability=_ssi_disability_receipt(column="is_disabled")
        ),
        _staging_ssi_disability_summary(
            acs_local_ssi_disability=_ssi_disability_receipt(method="transfer")
        ),
        _staging_ssi_disability_summary(
            acs_local_ssi_disability=_ssi_disability_receipt(filled_rows="9")
        ),
        _staging_ssi_disability_summary(
            acs_local_ssi_disability=_ssi_disability_receipt(unfilled_acs_rows=3)
        ),
        _staging_ssi_disability_summary(
            acs_local_ssi_disability=_ssi_disability_receipt(sipp_donor=None)
        ),
        _staging_ssi_disability_summary(
            acs_local_ssi_disability=_ssi_disability_receipt(
                sipp_donor={"sha256": "0" * 64}
            )
        ),
    ],
    ids=[
        "pre-1022-ssi-staging",
        "no-gate",
        "no-receipt",
        "failed-gate",
        "truthy-gate",
        "wrong-issue",
        "wrong-column",
        "wrong-method",
        "untyped-filled-rows",
        "unfilled-rows",
        "no-sipp-donor",
        "unpinned-sipp-donor",
    ],
)
def test_ssi_disability_consumers_refuse_a_staging_run_without_the_stage(summary):
    module = _load_tool_module()
    with pytest.raises(SystemExit, match=r"microcosm#1022.*Re-run staging"):
        module._require_local_ssi_disability(summary)


def test_ssi_disability_consumers_accept_a_current_staging_run() -> None:
    module = _load_tool_module()
    summary = _staging_ssi_disability_summary()
    assert (
        module._require_local_ssi_disability(summary)
        == summary["acs_local_ssi_disability"]
    )


def test_ssi_disability_criteria_are_never_default_filled() -> None:
    """microcosm#1022: the engine default False fails every ACS person under
    65 who is not blind, so it may never be the reviewed-null fill."""

    module = _load_tool_module()
    assert ("person", "meets_ssi_disability_criteria") in module.NEVER_DEFAULT_FILLED


def test_materialize_refuses_a_pre_ssi_disability_staging_before_hashing_it(
    tmp_path, monkeypatch
) -> None:
    """A staging run through the income steps but without the SSI disability
    stage is refused before the staging H5 is hashed or loaded."""

    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    (tmp_path / "staging.h5").write_bytes(b"staging")
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [{"entity": "person"}],
                **_staging_dependent_income_summary(),
            }
        )
    )
    monkeypatch.setattr(
        module,
        "state_admin_surface",
        lambda *a, **k: module.AdminSurface([], [], {}),
    )
    # microcosm#1335, #1760: the stage reads the ladder for the compile and
    # checks geography labels before the staging summary.
    monkeypatch.setattr(module, "population_ladder_input", lambda *a, **k: None)
    monkeypatch.setattr(module, "require_one_label_per_geography", lambda *a, **k: None)
    touched = []
    monkeypatch.setattr(module, "_sha256", lambda path: touched.append(path))
    monkeypatch.setattr(
        module,
        "_load_staging_columns",
        lambda path, *_columns, **_options: touched.append(path),
    )
    with pytest.raises(SystemExit, match=r"SSI disability-criteria stage"):
        module.do_materialize(args)
    assert touched == []
    assert not (args.checkpoint_dir / "run_identity.json").exists()


def _calibrate_argv(tmp_path) -> list[str]:
    return [
        "--stage",
        "calibrate",
        "--staging-h5",
        str(tmp_path / "staging.h5"),
        "--checkpoint-dir",
        str(tmp_path / "ckpt"),
        "--out-h5",
        str(tmp_path / "out.h5"),
    ]


def test_calibrate_refuses_a_pre_ssi_disability_staging_before_solving(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_dependent_income_summary())
    )
    monkeypatch.setattr(
        module,
        "_verify_run_identity",
        lambda a: {"acs_local_take_up": _TAKE_UP_RECEIPT},
    )
    monkeypatch.setattr(
        module,
        "load_lean_frame",
        lambda *a, **k: pytest.fail("calibrate loaded the checkpoint"),
    )
    with pytest.raises(SystemExit, match=r"SSI disability-criteria stage"):
        module.do_calibrate(args)


def test_consumer_export_refuses_a_pre_ssi_disability_staging_before_loading_it(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_dependent_income_summary())
    )
    monkeypatch.setattr(
        module,
        "_open_staging_for_calibrated_write",
        lambda *a, **k: pytest.fail("the export opened the staging H5"),
    )
    with pytest.raises(SystemExit, match=r"SSI disability-criteria stage"):
        module._write_calibrated_artifact(
            args,
            np.ones(1),
            {"acs_local_take_up": _TAKE_UP_RECEIPT},
            {},
            code=_STARTED_CODE,
        )


# ---------------------------------------------------------------------------
# microcosm#1022: the native ACS SNAP receipt anchor
# ---------------------------------------------------------------------------


def _receipt_anchor_receipt(**overrides) -> dict:
    receipt = {
        "issue": "microcosm#1022",
        "method": "acs_fs_household_receipt_at_least_one_spm_unit",
        "snap": {"fs_yes_households": 2, "units_anchored": 3},
        "tanf": {"pap_recipients": 1, "pap_units": 1},
    }
    receipt.update(overrides)
    return receipt


def _staging_receipt_anchor_summary(**overrides) -> dict:
    """A current staging run through the native FS receipt anchor."""

    summary = _staging_ssi_disability_summary(
        acs_local_receipt_anchors=_receipt_anchor_receipt(),
        acs_local_receipt_anchors_gate={
            "name": "acs_local_receipt_anchor_signal",
            "passed": True,
            "failures": [],
        },
    )
    summary.update(overrides)
    return summary


@pytest.mark.parametrize(
    "summary",
    [
        _staging_ssi_disability_summary(),
        _staging_receipt_anchor_summary(acs_local_receipt_anchors_gate=None),
        _staging_receipt_anchor_summary(acs_local_receipt_anchors=None),
        _staging_receipt_anchor_summary(
            acs_local_receipt_anchors_gate={"passed": False, "failures": ["x"]}
        ),
        _staging_receipt_anchor_summary(
            acs_local_receipt_anchors_gate={"passed": "true"}
        ),
        _staging_receipt_anchor_summary(
            acs_local_receipt_anchors=_receipt_anchor_receipt(issue="microcosm#1019")
        ),
        _staging_receipt_anchor_summary(
            acs_local_receipt_anchors=_receipt_anchor_receipt(
                method="reference_unit_only"
            )
        ),
        # microcosm#1062 review: staging anchored with the pre-review rule,
        # which marked every SPM unit of an FS == 1 housing unit.
        _staging_receipt_anchor_summary(
            acs_local_receipt_anchors=_receipt_anchor_receipt(
                method="acs_fs_household_receipt_on_every_spm_unit"
            )
        ),
        _staging_receipt_anchor_summary(
            acs_local_receipt_anchors=_receipt_anchor_receipt(snap=None)
        ),
        _staging_receipt_anchor_summary(
            acs_local_receipt_anchors=_receipt_anchor_receipt(
                snap={"fs_yes_households": 2, "units_anchored": "3"}
            )
        ),
    ],
    ids=[
        "pre-anchor-staging",
        "no-gate",
        "no-receipt",
        "failed-gate",
        "truthy-gate",
        "wrong-issue",
        "wrong-method",
        "pre-review-method",
        "no-counts",
        "untyped-count",
    ],
)
def test_receipt_anchor_consumers_refuse_a_staging_run_without_it(summary):
    module = _load_tool_module()
    with pytest.raises(SystemExit, match=r"microcosm#1022.*Re-run staging"):
        module._require_local_receipt_anchors(summary)


def test_receipt_anchor_consumers_accept_a_current_staging_run() -> None:
    module = _load_tool_module()
    summary = _staging_receipt_anchor_summary()
    assert (
        module._require_local_receipt_anchors(summary)
        == summary["acs_local_receipt_anchors"]
    )


@pytest.mark.parametrize(
    "summary",
    [
        {},
        {"engine_versions": None},
        {"engine_versions": {"policyengine_us": None}},
        {"engine_versions": {"policyengine_us": "0.0.1"}},
    ],
    ids=["no-record", "null-record", "not-installed", "another-engine"],
)
def test_materialize_refuses_a_staging_run_on_another_engine(summary) -> None:
    """Staging audits the nulls of its own engine's inputs, so R2 refuses
    another engine's staging before it loads the file, and a staging that
    records none."""

    module = _load_tool_module()
    with pytest.raises(SystemExit, match=r"re-run staging on this engine"):
        module._require_staging_engine(summary)


def test_materialize_accepts_a_staging_run_on_its_own_engine() -> None:
    module = _load_tool_module()
    installed = module._installed_engine_version()
    module._require_staging_engine(
        {"engine_versions": {"policyengine_us": installed, "policyengine_core": "x"}}
    )


@pytest.mark.parametrize("stage", ["calibrate", "qa", "finalize", "package"])
@pytest.mark.parametrize("engine", [None, "0.0.1"], ids=["no-record", "another-engine"])
def test_each_later_stage_refuses_a_checkpoint_of_another_engine(
    tmp_path, monkeypatch, stage, engine
) -> None:
    """The target matrix and the take-up are answers of the engine materialize
    ran on, so a stage resumed on another one stops before it reads them, and
    so does one whose run identity records no engine."""

    module = _load_tool_module()
    args = _package_evidence_args(module, tmp_path, monkeypatch, hours_report=None)
    identity_path = args.checkpoint_dir / "run_identity.json"
    identity = json.loads(identity_path.read_text())
    if engine is None:
        del identity["engine_versions"]
    else:
        identity["engine_versions"] = {"policyengine_us": engine}
    identity_path.write_text(json.dumps(identity))
    monkeypatch.setattr(module, "_require_reviewed_donor_lineage", lambda s: None)
    for name in (
        "load_checkpoint_surface",
        "_recorded_take_up",
        "_recorded_ssi_medicaid_take_up",
        "_recorded_aca_take_up",
        "_recorded_snap_take_up",
        "_open_calibrated_households",
        "_load_calibrated_columns",
    ):
        monkeypatch.setattr(
            module, name, lambda *a, **k: pytest.fail("the stage read the checkpoint")
        )
    # Staging and materialize record the same engine, so another one's
    # checkpoint starts again at staging.
    first = "--stage materialize" if engine is None else "staging"
    with pytest.raises(SystemExit, match=f"Re-run {first} on this engine") as refused:
        getattr(module, f"do_{stage}")(args)
    # The other way out: finish the checkpoint on the engine that made it.
    way_out = "run the stage where policyengine-us 0.0.1 is installed"
    assert (way_out in str(refused.value)) is (engine is not None)


def test_materialize_refuses_a_pre_anchor_staging_before_hashing_it(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1022: a staging run whose ACS SNAP reporters are the QRF
    transfer's is refused before the staging H5 is hashed or loaded."""

    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    (tmp_path / "staging.h5").write_bytes(b"staging")
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [{"entity": "person"}],
                **_staging_ssi_disability_summary(),
            }
        )
    )
    monkeypatch.setattr(
        module,
        "state_admin_surface",
        lambda *a, **k: module.AdminSurface([], [], {}),
    )
    # microcosm#1335, #1760: the stage reads the ladder for the compile and
    # checks geography labels before the staging summary.
    monkeypatch.setattr(module, "population_ladder_input", lambda *a, **k: None)
    monkeypatch.setattr(module, "require_one_label_per_geography", lambda *a, **k: None)
    touched = []
    monkeypatch.setattr(module, "_sha256", lambda path: touched.append(path))
    monkeypatch.setattr(
        module,
        "_load_staging_columns",
        lambda path, *_columns, **_options: touched.append(path),
    )
    with pytest.raises(SystemExit, match=r"SNAP receipt anchor \(microcosm#1022\)"):
        module.do_materialize(args)
    assert touched == []
    assert not (args.checkpoint_dir / "run_identity.json").exists()


def test_calibrate_refuses_a_pre_anchor_staging_before_solving(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_ssi_disability_summary())
    )
    monkeypatch.setattr(
        module,
        "_verify_run_identity",
        lambda a: {"acs_local_take_up": _TAKE_UP_RECEIPT},
    )
    monkeypatch.setattr(
        module,
        "load_lean_frame",
        lambda *a, **k: pytest.fail("calibrate loaded the checkpoint"),
    )
    with pytest.raises(SystemExit, match=r"SNAP receipt anchor \(microcosm#1022\)"):
        module.do_calibrate(args)


def test_consumer_export_refuses_a_pre_anchor_staging_before_loading_it(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_ssi_disability_summary())
    )
    monkeypatch.setattr(
        module,
        "_open_staging_for_calibrated_write",
        lambda *a, **k: pytest.fail("the export opened the staging H5"),
    )
    with pytest.raises(SystemExit, match=r"SNAP receipt anchor \(microcosm#1022\)"):
        module._write_calibrated_artifact(
            args,
            np.ones(1),
            {"acs_local_take_up": _TAKE_UP_RECEIPT},
            {},
            code=_STARTED_CODE,
        )


# ---------------------------------------------------------------------------
# microcosm#1023: ACS adult-nonrelative SPM units
# ---------------------------------------------------------------------------


def _spm_unit_receipt(**overrides) -> dict:
    receipt = {
        "issue": "microcosm#1023",
        "method": (
            "roommates_and_other_nonrelatives_own_spm_unit_except_partner_generation"
        ),
        "persons_moved": 3,
        "units_created": 3,
    }
    receipt.update(overrides)
    return receipt


def _staging_spm_unit_summary(**overrides) -> dict:
    """A current staging run with the SPM-unit split and shared pension transfer."""

    pensions = ["taxable_public_pension_income", "taxable_federal_pension_income"]
    summary = _staging_receipt_anchor_summary(
        acs_local_spm_units=_spm_unit_receipt(),
        acs_local_spm_units_gate={
            "name": "acs_local_spm_unit_signal",
            "passed": True,
            "failures": [],
        },
        # Every tool this module loads reports this engine.
        engine_versions={"policyengine_us": _REVIEWED_ENGINE},
        transfer_coverage={"registered_inputs": pensions},
        orchestration={
            "provenance": {
                "imputed_inputs": [
                    {
                        "entity": "person",
                        "column": column,
                        "unmodeled_recipient_rows": 0,
                    }
                    for column in pensions
                ]
            }
        },
    )
    summary.update(overrides)
    return summary


@pytest.mark.parametrize(
    "summary",
    [
        _staging_receipt_anchor_summary(),
        _staging_spm_unit_summary(acs_local_spm_units_gate=None),
        _staging_spm_unit_summary(acs_local_spm_units=None),
        _staging_spm_unit_summary(
            acs_local_spm_units_gate={"passed": False, "failures": ["x"]}
        ),
        _staging_spm_unit_summary(acs_local_spm_units_gate={"passed": "true"}),
        _staging_spm_unit_summary(
            acs_local_spm_units=_spm_unit_receipt(issue="microcosm#1022")
        ),
        _staging_spm_unit_summary(
            acs_local_spm_units=_spm_unit_receipt(method="household")
        ),
        # microcosm#1061 review: staging split with the pre-review rule, which
        # moved a partner's child coded 36 out of the partner's unit.
        _staging_spm_unit_summary(
            acs_local_spm_units=_spm_unit_receipt(
                method="adult_nonrelative_own_spm_unit"
            )
        ),
        # microcosm#1061 review (C2): staging split with the partner-kin rule,
        # which kept every 36 in a partner's household with the partner.
        _staging_spm_unit_summary(
            acs_local_spm_units=_spm_unit_receipt(
                method="roommates_and_unpartnered_other_nonrelatives_own_spm_unit"
            )
        ),
        _staging_spm_unit_summary(
            acs_local_spm_units=_spm_unit_receipt(persons_moved="3")
        ),
        _staging_spm_unit_summary(
            acs_local_spm_units=_spm_unit_receipt(units_created=2)
        ),
    ],
    ids=[
        "pre-1023-staging",
        "no-gate",
        "no-receipt",
        "failed-gate",
        "truthy-gate",
        "wrong-issue",
        "wrong-method",
        "pre-review-method",
        "partner-kin-method",
        "untyped-count",
        "unit-count-mismatch",
    ],
)
def test_spm_unit_consumers_refuse_a_staging_run_without_the_split(summary):
    module = _load_tool_module()
    with pytest.raises(SystemExit, match=r"microcosm#1023.*Re-run staging"):
        module._require_local_spm_units(summary)


def test_spm_unit_consumers_accept_a_current_staging_run() -> None:
    module = _load_tool_module()
    summary = _staging_spm_unit_summary()
    assert module._require_local_spm_units(summary) == summary["acs_local_spm_units"]


def test_materialize_refuses_a_pre_spm_unit_staging_before_hashing_it(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1023: a staging run whose ACS SPM units are whole
    households is refused before the staging H5 is hashed or loaded."""

    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    (tmp_path / "staging.h5").write_bytes(b"staging")
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [{"entity": "person"}],
                **_staging_receipt_anchor_summary(),
            }
        )
    )
    monkeypatch.setattr(
        module,
        "state_admin_surface",
        lambda *a, **k: module.AdminSurface([], [], {}),
    )
    # microcosm#1335, #1760: the stage reads the ladder for the compile and
    # checks geography labels before the staging summary.
    monkeypatch.setattr(module, "population_ladder_input", lambda *a, **k: None)
    monkeypatch.setattr(module, "require_one_label_per_geography", lambda *a, **k: None)
    touched = []
    monkeypatch.setattr(module, "_sha256", lambda path: touched.append(path))
    monkeypatch.setattr(
        module,
        "_load_staging_columns",
        lambda path, *_columns, **_options: touched.append(path),
    )
    with pytest.raises(SystemExit, match=r"ACS SPM-unit split \(microcosm#1023\)"):
        module.do_materialize(args)
    assert touched == []
    assert not (args.checkpoint_dir / "run_identity.json").exists()


def test_calibrate_refuses_a_pre_spm_unit_staging_before_solving(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_receipt_anchor_summary())
    )
    monkeypatch.setattr(
        module,
        "_verify_run_identity",
        lambda a: {"acs_local_take_up": _TAKE_UP_RECEIPT},
    )
    monkeypatch.setattr(
        module,
        "load_lean_frame",
        lambda *a, **k: pytest.fail("calibrate loaded the checkpoint"),
    )
    with pytest.raises(SystemExit, match=r"ACS SPM-unit split \(microcosm#1023\)"):
        module.do_calibrate(args)


def test_consumer_export_refuses_a_pre_spm_unit_staging_before_loading_it(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_receipt_anchor_summary())
    )
    monkeypatch.setattr(
        module,
        "_open_staging_for_calibrated_write",
        lambda *a, **k: pytest.fail("the export opened the staging H5"),
    )
    with pytest.raises(SystemExit, match=r"ACS SPM-unit split \(microcosm#1023\)"):
        module._write_calibrated_artifact(
            args,
            np.ones(1),
            {"acs_local_take_up": _TAKE_UP_RECEIPT},
            {},
            code=_STARTED_CODE,
        )


@pytest.mark.parametrize("missing", ["register", "receipt", "schema"])
def test_materialize_requires_federal_pension(tmp_path, monkeypatch, missing) -> None:
    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    summary = _staging_spm_unit_summary(
        engine_versions={"policyengine_us": module._installed_engine_version()}
    )
    public = "taxable_public_pension_income"
    federal = "taxable_federal_pension_income"
    module._require_local_pensions(summary, [public, federal])
    if missing == "register":
        summary["transfer_coverage"]["registered_inputs"].remove(federal)
    elif missing == "receipt":
        summary["orchestration"]["provenance"]["imputed_inputs"].pop()
    module._staging_summary_path(args).write_text(json.dumps(summary))
    monkeypatch.setattr(
        module, "state_admin_surface", lambda *a, **k: module.AdminSurface([], [], {})
    )
    for name in (
        "population_ladder_input",
        "require_one_label_per_geography",
        "acs_local_ssi_medicaid_take_up_targets",
        "acs_local_aca_take_up_targets",
        "acs_local_snap_take_up_targets",
        "_local_materialize_workers",
    ):
        monkeypatch.setattr(module, name, lambda *a, **k: None)
    hashed = []
    monkeypatch.setattr(module, "_sha256", lambda path: hashed.append(path))
    person = pd.DataFrame({public: [800.0], federal: [200.0]})
    if missing == "schema":
        person = person.drop(columns=federal)
    frame = SimpleNamespace(table=lambda entity: person)
    monkeypatch.setattr(module, "_staging_rung", lambda *a, **k: (frame, {}, {}))
    with pytest.raises(SystemExit, match=f"{federal}.*Rebuild staging"):
        module.do_materialize(args)
    # A missing receipt must stop the run before it hashes or loads anything.
    assert bool(hashed) == (missing == "schema")


def test_calibrated_writer_refuses_public_only_staging(tmp_path, monkeypatch) -> None:
    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    module._staging_summary_path(args).write_text(
        json.dumps(_staging_spm_unit_summary(output={"sha256": "s"}))
    )
    for name in (
        "_recorded_ssi_medicaid_take_up",
        "_recorded_aca_take_up",
        "_recorded_snap_take_up",
    ):
        # Each reader takes the step's --checks mode as a keyword.
        monkeypatch.setattr(module, name, lambda *arguments, **keywords: ({}, None))
    staging = SimpleNamespace(
        columns=lambda entity: ["taxable_public_pension_income"], close=lambda: None
    )
    monkeypatch.setattr(
        module, "_open_staging_for_calibrated_write", lambda *a, **k: staging
    )
    identity = {"acs_local_take_up": _TAKE_UP_RECEIPT, "staging_sha256": "s"}
    with pytest.raises(SystemExit, match="taxable_federal_pension_income.*Rebuild"):
        module._write_calibrated_artifact(
            args, np.ones(1), identity, {}, code=_STARTED_CODE
        )


# ---------------------------------------------------------------------------
# microcosm#1022: ACS SSI and Medicaid take-up
# ---------------------------------------------------------------------------

_SSI_MEDICAID = ("takes_up_ssi_if_eligible", "takes_up_medicaid_if_eligible")


def _ssi_medicaid_fixtures():
    """The synthetic frames and stub engine of the stage's own tests."""

    spec = importlib.util.spec_from_file_location(
        "acs_local_ssi_medicaid_take_up_fixtures",
        Path(__file__).with_name("test_us_acs_local_ssi_medicaid_take_up.py"),
    )
    fixtures = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(fixtures)
    return fixtures


def _ssi_medicaid_receipt(module, checkpoint_dir: Path, **overrides) -> dict:
    """A current materialize receipt whose recorded assignment file exists."""

    path = checkpoint_dir / module.ACS_SSI_MEDICAID_TAKE_UP_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"recorded assignment")
    receipt = {
        "issue": "microcosm#1022",
        "method": module.ACS_LOCAL_SSI_MEDICAID_TAKE_UP_METHOD,
        "seed": 0,
        "assigned_sha256": "b" * 64,
        "gate": {"passed": True, "failures": []},
        "assignment_file": {"name": path.name, "sha256": module._sha256(path)},
    }
    receipt.update(overrides)
    return receipt


def test_ssi_medicaid_take_up_is_never_default_filled() -> None:
    """microcosm#1022: the engine default True is universal take-up."""

    module = _load_tool_module()
    for column in _SSI_MEDICAID:
        reason = module._NEVER_DEFAULT_FILLED_REASONS[("person", column)]
        assert ("person", column) in module.NEVER_DEFAULT_FILLED
        assert "microcosm#1022" in reason
        assert "universal" in reason


@pytest.mark.parametrize("column", _SSI_MEDICAID)
def test_reviewed_null_fill_refuses_to_default_fill_ssi_medicaid_take_up(
    tmp_path, column
) -> None:
    from microcosm.frame import Frame

    module = _load_tool_module()
    frame = _plausible_hours_frame()
    person = frame.table("person").assign(**{column: [True, False] * 3 + [np.nan] * 2})
    frame = Frame(
        {
            name: person if name == "person" else frame.table(name)
            for name in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    summary = tmp_path / "staging.summary.json"
    summary.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {"entity": "person", "column": column, "missing_rows": 2}
                ]
            }
        )
    )
    with pytest.raises(
        module.DeniedDefaultFillError, match=rf"person\.{column} \(2 null rows\)"
    ):
        module.fill_reviewed_nulls(frame, summary)
    assert person[column].isna().sum() == 2


_ACA = (
    "takes_up_aca_if_eligible",
    "takes_up_unsubsidized_aca_marketplace",
    "selected_marketplace_plan_benchmark_ratio",
    "aca_take_up_draw",
    "aca_take_up_reference_probability",
    "aca_take_up_reference_net_premium_share",
    "aca_take_up_reference_coshare",
)


#: Their policyengine-us defaults: universal take-up, the benchmark plan and
#: no price response (a draw of -1.0).
_ACA_ENGINE_DEFAULTS = dict(
    zip(_ACA, (True, True, 1.0, -1.0, 1.0, 0.0, 0.0), strict=True)
)


def test_aca_inputs_are_never_default_filled() -> None:
    """microcosm#1720: True is universal take-up, 1.0 the benchmark plan,
    and from policyengine-us 2.180.7 (microcosm#1985) True is universal
    full-price take-up and a draw of -1.0 no price response."""

    module = _load_tool_module()
    assert module.ACS_LOCAL_ACA_TAKE_UP_COLUMNS == _ACA
    for column in _ACA:
        reason = module._NEVER_DEFAULT_FILLED_REASONS[("tax_unit", column)]
        assert ("tax_unit", column) in module.NEVER_DEFAULT_FILLED
        assert "microcosm#1720" in reason
        assert "ACA take-up stage first" in reason
    # The pre-passes read every one at its engine default until the stage
    # assigns it.
    assert module._PREPASS_PENDING_COLUMNS == tuple(
        ("tax_unit", column) for column in _ACA
    )


@pytest.mark.parametrize("column", _ACA)
def test_reviewed_null_fill_refuses_to_default_fill_aca_inputs(
    tmp_path, column
) -> None:
    from microcosm.frame import Frame

    module = _load_tool_module()
    frame = _plausible_hours_frame()
    tax_unit = frame.table("tax_unit")
    tax_unit = tax_unit.assign(
        **{column: [1.0] * (len(tax_unit) - 2) + [np.nan, np.nan]}
    )
    frame = Frame(
        {
            name: tax_unit if name == "tax_unit" else frame.table(name)
            for name in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    summary = tmp_path / "staging.summary.json"
    summary.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {"entity": "tax_unit", "column": column, "missing_rows": 2}
                ]
            }
        )
    )
    with pytest.raises(
        module.DeniedDefaultFillError, match=rf"tax_unit\.{column} \(2 null rows\)"
    ):
        module.fill_reviewed_nulls(frame, summary)
    assert tax_unit[column].isna().sum() == 2


def test_the_prepass_reads_pending_aca_cells_at_the_engine_default(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1720: the SSI and Medicaid pre-pass runs before the ACA
    stage, so its ACS view still carries null ACA cells, which the
    never-default rule would refuse. The pre-pass reads them at the engine
    defaults, what the reviewed fill gave them before the stage existed."""

    module = _load_tool_module()
    fixtures = _aca_fixtures()
    frame = fixtures._frame(n_donor=10, n_acs=20)
    view = frame.select(np.ones(frame.n("person"), dtype=bool))
    stored = view.table("tax_unit")[list(_ACA)].copy()
    acs = stored[_ACA[0]].isna().to_numpy()
    assert acs.any() and not acs.all()
    system = SimpleNamespace(
        variables={
            column: SimpleNamespace(default_value=value, value_type=type(value))
            for column, value in _ACA_ENGINE_DEFAULTS.items()
        }
    )
    seen = []

    def fill(view, summary_path, *, period, system):
        seen.append(view.table("tax_unit")[list(_ACA)].copy())
        return view, [], []

    monkeypatch.setattr(module, "_formula_owned_columns", lambda view: set())
    monkeypatch.setattr(module, "fill_reviewed_nulls", fill)

    module._prepass_view_contract(view, summary_path=tmp_path / "s.json", system=system)

    (filled,) = seen
    for column, value in _ACA_ENGINE_DEFAULTS.items():
        kind = type(value)
        if kind is bool:
            assert filled[column].dtype == bool, column
        assert (filled.loc[acs, column] == value).all(), column
        # Stored donor cells are untouched.
        assert (
            filled.loc[~acs, column].tolist()
            == stored.loc[~acs, column].astype(kind).tolist()
        ), column


def test_the_prepass_builds_no_engine_system_without_a_pending_cell(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1720: a view with no null pending cell (a donor view, or a
    frame from before the ACA stage) needs no engine default, so the contract
    builds no policyengine-us system and leaves it to the reviewed-null fill;
    the engine-free tier runs the SSI and Medicaid stage with no engine."""

    module = _load_tool_module()
    fixtures = _aca_fixtures()
    frame = fixtures._frame(n_donor=10, n_acs=20)
    view = frame.select(np.ones(frame.n("person"), dtype=bool))
    tax_unit = view.table("tax_unit")
    for column, value in _ACA_ENGINE_DEFAULTS.items():
        tax_unit[column] = np.full(len(tax_unit), value, dtype=type(value))
    view = view.replace_tables(tax_unit=tax_unit)
    assert not module._prepass_pending_nulls(view)
    seen = []

    def fill(view, summary_path, *, period, system):
        seen.append(system)
        return view, [], []

    # Any import of the engine now fails, as in the engine-free tier.
    monkeypatch.setitem(sys.modules, "policyengine_us", None)
    monkeypatch.setattr(module, "_formula_owned_columns", lambda view: set())
    monkeypatch.setattr(module, "fill_reviewed_nulls", fill)

    module._prepass_view_contract(view, summary_path=tmp_path / "s.json")

    assert seen == [None]


@pytest.mark.parametrize(
    "edit",
    [
        "absent",
        "wrong_issue",
        "wrong_method",
        "untyped_seed",
        "failed_gate",
        "no_file_record",
        "missing_file",
        "changed_file",
    ],
)
def test_ssi_medicaid_consumers_refuse_a_checkpoint_without_the_assignment(
    tmp_path, edit
) -> None:
    module = _load_tool_module()
    receipt = _ssi_medicaid_receipt(module, tmp_path)
    recorded = tmp_path / module.ACS_SSI_MEDICAID_TAKE_UP_FILENAME
    if edit == "wrong_issue":
        receipt["issue"] = "microcosm#1019"
    elif edit == "wrong_method":
        receipt["method"] = "engine_default"
    elif edit == "untyped_seed":
        receipt["seed"] = "0"
    elif edit == "failed_gate":
        receipt["gate"] = {"passed": False, "failures": ["invented band miss"]}
    elif edit == "no_file_record":
        del receipt["assignment_file"]
    elif edit == "missing_file":
        recorded.unlink()
    elif edit == "changed_file":
        recorded.write_bytes(b"another assignment")
    identity = {} if edit == "absent" else {"acs_local_ssi_medicaid_take_up": receipt}
    with pytest.raises(SystemExit, match=r"microcosm#1022.*Re-run --stage materialize"):
        module._recorded_ssi_medicaid_take_up(identity, tmp_path)


def test_ssi_medicaid_consumers_accept_a_current_checkpoint(tmp_path) -> None:
    module = _load_tool_module()
    receipt = _ssi_medicaid_receipt(module, tmp_path)
    recorded, path = module._recorded_ssi_medicaid_take_up(
        {"acs_local_ssi_medicaid_take_up": receipt}, tmp_path
    )
    assert recorded == receipt
    assert path == tmp_path / module.ACS_SSI_MEDICAID_TAKE_UP_FILENAME


def _aca_fixtures():
    """The ACA take-up stage's engine-free fixtures (#1720)."""

    spec = importlib.util.spec_from_file_location(
        "acs_local_aca_take_up_fixtures",
        Path(__file__).with_name("test_us_acs_local_aca_take_up.py"),
    )
    fixtures = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(fixtures)
    return fixtures


def _aca_receipt(module, checkpoint_dir: Path, **overrides) -> dict:
    """A current ACA materialize receipt whose recorded file exists (#1720)."""

    path = checkpoint_dir / module.ACS_ACA_TAKE_UP_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"recorded ACA assignment")
    receipt = {
        "issue": "microcosm#1720",
        "method": module.ACS_LOCAL_ACA_TAKE_UP_METHOD,
        "seed": 0,
        "assigned_sha256": "c" * 64,
        "gate": {"passed": True, "failures": [], "report_only": True},
        "assignment_file": {"name": path.name, "sha256": module._sha256(path)},
    }
    receipt.update(overrides)
    return receipt


@pytest.mark.parametrize(
    "edit",
    [
        "absent",
        "wrong_issue",
        "wrong_method",
        "untyped_seed",
        "no_file_record",
        "missing_file",
        "changed_file",
    ],
)
def test_aca_consumers_refuse_a_checkpoint_without_the_assignment(
    tmp_path, edit
) -> None:
    """microcosm#1720: calibrate and the export need the recorded ACS ACA
    assignment, the lane's convention for every drawn column."""

    module = _load_tool_module()
    receipt = _aca_receipt(module, tmp_path)
    recorded = tmp_path / module.ACS_ACA_TAKE_UP_FILENAME
    if edit == "wrong_issue":
        receipt["issue"] = "microcosm#1022"
    elif edit == "wrong_method":
        receipt["method"] = "engine_default"
    elif edit == "untyped_seed":
        receipt["seed"] = "0"
    elif edit == "no_file_record":
        del receipt["assignment_file"]
    elif edit == "missing_file":
        recorded.unlink()
    elif edit == "changed_file":
        recorded.write_bytes(b"another assignment")
    identity = {} if edit == "absent" else {"acs_local_aca_take_up": receipt}
    with pytest.raises(SystemExit, match=r"microcosm#1720.*Re-run --stage materialize"):
        module._recorded_aca_take_up(identity, tmp_path)


def test_aca_consumers_accept_a_checkpoint_whose_report_only_grade_failed(
    tmp_path,
) -> None:
    """The ACA grade is report-only: a failed verdict does not refuse."""

    module = _load_tool_module()
    receipt = _aca_receipt(
        module,
        tmp_path,
        gate={"passed": False, "failures": ["invented miss"], "report_only": True},
    )
    recorded, path = module._recorded_aca_take_up(
        {"acs_local_aca_take_up": receipt}, tmp_path
    )
    assert recorded == receipt
    assert path == tmp_path / module.ACS_ACA_TAKE_UP_FILENAME


def test_the_aca_stage_records_a_failed_grade_and_goes_on(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1720: materialize never stops on the ACA grade, whose entry
    in us/checks.json is diagnostic, not even in a full build."""

    from microcosm.build.gate_battery import GateStatus

    module = _load_tool_module()
    receipt = {
        "engine_prepass": {},
        "take_up": {"column": "takes_up_aca_if_eligible", "filled_rows": 3},
        "unsubsidized_take_up": {
            "column": "takes_up_unsubsidized_aca_marketplace",
            "filled_rows": 3,
            "weighted_buyer_share_of_eligible": 0.1,
            "anchor_share_of_buyers": None,
        },
        "plan_ratio": {
            "column": "selected_marketplace_plan_benchmark_ratio",
            "filled_rows": 3,
        },
        "price_response": {
            "derived_rows": 2,
            "static_rows": 1,
            "draws_not_reproducing_take_up": 0,
        },
    }
    receipt["take_up"]["weighted_take_up_share_of_eligible"] = 0.4
    receipt["take_up"]["anchor_share_of_takers"] = None
    monkeypatch.setattr(
        module,
        "with_acs_local_aca_take_up",
        lambda frame, **_k: (frame, copy.deepcopy(receipt)),
    )
    monkeypatch.setattr(
        module,
        "acs_local_aca_take_up_signal_gate",
        lambda frame, *, receipt, **_thresholds: GateResult(
            name="acs_local_aca_take_up_signal",
            passed=False,
            failures=("state 06: invented miss.",),
        ),
    )
    targets = {"target_tables": {}}
    engine = unused_take_up_engine_runs(module, tmp_path, hh_chunk=10)
    with open_local_check_run(module, tmp_path, release_candidate=True) as check_run:
        frame, recorded = module._with_local_aca_take_up(
            "frame", seed=1, targets=targets, engine=engine
        )
        outcome = check_run.outcome("us_local_aca_take_up_materialize")
    assert outcome.status is GateStatus.FAILED
    assert frame == "frame"
    assert recorded["gate"] == {
        "name": "acs_local_aca_take_up_signal",
        "passed": False,
        "failures": ["state 06: invented miss."],
        "report_only": True,
    }
    assert recorded["engine_prepass"]["hh_chunk"] == 10

    def broken(frame, *, receipt, **_thresholds):
        raise KeyError("tables")

    monkeypatch.setattr(module, "acs_local_aca_take_up_signal_gate", broken)
    # A check run runs each stage once, so the second call opens its own.
    with open_local_check_run(module, tmp_path, release_candidate=True):
        _frame, recorded = module._with_local_aca_take_up(
            "frame", seed=1, targets=targets, engine=engine
        )
    assert recorded["gate"]["passed"] is False
    assert recorded["gate"]["failures"][0].startswith(
        "Gate evaluation failed closed with KeyError"
    )

    def unreadable(frame, **_k):
        raise ValueError("no SERIALNO")

    monkeypatch.setattr(module, "with_acs_local_aca_take_up", unreadable)
    with pytest.raises(SystemExit, match="microcosm#1720.*no SERIALNO"):
        module._with_local_aca_take_up("frame", seed=1, targets=targets, engine=engine)


def test_the_recorded_aca_assignment_file_round_trips(tmp_path) -> None:
    """The export rebuilds the stage's ACS inputs from the checkpoint file
    and refuses a file that no longer matches the receipt's digest."""

    module = _load_tool_module()
    fixtures = _aca_fixtures()
    frame = fixtures._frame(n_donor=60, n_acs=240)
    assigned, receipt = fixtures._assign(frame)
    path = tmp_path / module.ACS_ACA_TAKE_UP_FILENAME
    receipt["assignment_file"] = {
        "name": path.name,
        "sha256": module._write_aca_take_up(assigned, path),
    }
    applied = module._with_recorded_aca_take_up(frame, receipt, path)
    for column in module.ACS_LOCAL_ACA_TAKE_UP_COLUMNS:
        assert (
            applied.table("tax_unit")[column].tolist()
            == assigned.table("tax_unit")[column].tolist()
        )
    with pytest.raises(SystemExit, match="microcosm#1720.*digest"):
        module._with_recorded_aca_take_up(
            frame, {**receipt, "assigned_sha256": "0" * 64}, path
        )
    # A file recorded before policyengine-us 2.180.7 holds two columns.
    older = tmp_path / "older.npz"
    with np.load(path, allow_pickle=False) as recorded:
        np.savez(
            older,
            **{
                column: recorded[column]
                for column in (
                    "tax_unit_id",
                    "takes_up_aca_if_eligible",
                    "selected_marketplace_plan_benchmark_ratio",
                )
            },
        )
    with pytest.raises(SystemExit, match="Re-run --stage materialize"):
        module._with_recorded_aca_take_up(frame, receipt, older)


# ---------------------------------------------------------------------------
# microcosm#1712 part B: the ACS rows' SNAP take-up
# ---------------------------------------------------------------------------


def _snap_fixtures():
    """The SNAP take-up stage's own test frames and targets."""

    spec = importlib.util.spec_from_file_location(
        "acs_local_snap_take_up_fixtures",
        Path(__file__).with_name("test_us_acs_local_snap_take_up.py"),
    )
    fixtures = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(fixtures)
    return fixtures


def _snap_receipt(module, checkpoint_dir: Path, **overrides) -> dict:
    """A current SNAP materialize receipt whose recorded file exists (#1712)."""

    path = checkpoint_dir / module.ACS_SNAP_TAKE_UP_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"recorded SNAP assignment")
    receipt = {
        "issue": "microcosm#1712",
        "method": module.ACS_LOCAL_SNAP_TAKE_UP_METHOD,
        "seed": 0,
        "assigned_sha256": "d" * 64,
        "gate": {"name": "acs_local_snap_take_up_signal", "passed": True},
        "assignment_file": {"name": path.name, "sha256": module._sha256(path)},
    }
    receipt.update(overrides)
    return receipt


def _snap_spec(name, state, value, *, level="state", groupby="state", role=None):
    return _aca_spec(
        name, role or "snap_households", state, value, level=level, groupby=groupby
    )


def _donor_snap_take_up(path: Path, record) -> Path:
    """A donor release's us_snap_state_take_up.json holding ``record``."""

    payload = {"states": [], "national": {}}
    if record is not None:
        payload["fill_propensity"] = record
    path.write_text(json.dumps(payload))
    return path


def test_donor_snap_take_up_is_an_optional_flag_that_materialize_requires(
    tmp_path,
) -> None:
    """The flag parses as a path and is absent by default; materialize
    refuses without it before reading anything."""

    module = _load_tool_module()
    assert module._parse_args(_materialize_argv(tmp_path)).donor_snap_take_up is None
    args = module._parse_args(
        _materialize_argv(tmp_path, "--donor-snap-take-up", "donor/snap.json")
    )
    assert args.donor_snap_take_up == Path("donor/snap.json")
    with pytest.raises(SystemExit, match="--donor-snap-take-up is required"):
        module.acs_local_snap_take_up_targets(
            "facts.jsonl",
            compiled=(SimpleNamespace(specs=[]), []),
            donor_snap_take_up=None,
        )


@pytest.mark.parametrize("donor", ["asset_only", "joint"])
def test_snap_take_up_targets_read_the_fns_households_and_the_donors_factors(
    tmp_path, monkeypatch, donor
) -> None:
    """The state FNS households come from the registry materialize already
    compiled, read as the fiscal lane's SNAP stage reads them; the factors
    come from the donor release's record, with its file's digest. A donor
    built before the joint income-by-asset table stored asset-only factors,
    and those read back as they were written."""

    module = _load_tool_module()
    monkeypatch.setattr(
        module,
        "_compiled_fiscal_registry",
        lambda feed: pytest.fail("the SNAP targets compiled the feed again"),
    )
    specs = [
        _snap_spec("usda_snap.ca", "6", 1_900_000.0),
        _snap_spec("usda_snap.ny", "36", 1_600_000.0),
        # A district file's state total, a district row and another role
        # stay out.
        _snap_spec(
            "usda_snap.cd.ca_total",
            "6",
            1_890_000.0,
            groupby="irs_soi.congressional_district",
        ),
        _snap_spec("usda_snap.cd.ca01", "6", 9_000.0, level="cd"),
        _snap_spec("usda_snap.persons.ca", "6", 5.0e6, role="snap_persons"),
    ]
    compiled = (SimpleNamespace(specs=specs), [])
    fixtures = _snap_fixtures()
    written = (
        fixtures._propensity()
        if donor == "asset_only"
        else fixtures._joint_propensity()
    )
    record = json.loads(json.dumps(written.record(), allow_nan=False))
    path = _donor_snap_take_up(tmp_path / "us_snap_state_take_up.json", record)

    targets = module.acs_local_snap_take_up_targets(
        "facts.jsonl", compiled=compiled, donor_snap_take_up=path
    )

    table = targets["state_targets"]
    assert table["state_fips"].tolist() == ["06", "36"]
    assert table["target"].tolist() == [1_900_000.0, 1_600_000.0]
    assert table["source_record_id"].tolist() == ["usda_snap.ca", "usda_snap.ny"]
    assert targets["fill_propensity"] == written
    assert targets["fill_propensity"].record() == record
    assert targets["fill_propensity_source"] == {
        "name": "us_snap_state_take_up.json",
        "sha256": module._sha256(path),
        "entry": "fill_propensity",
    }


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("no_state_rows", "no state snap_households rows"),
        ("duplicate_state", "duplicate state rows"),
        ("missing_file", "Cannot read the donor's SNAP take-up file"),
        ("not_json", "Cannot read the donor's SNAP take-up file"),
        ("no_record", "holds no fill_propensity record"),
        ("malformed_record", "fill_propensity record cannot be read"),
    ],
)
def test_snap_take_up_targets_refuse_what_the_stage_cannot_use(
    tmp_path, case, match
) -> None:
    module = _load_tool_module()
    specs = [_snap_spec("usda_snap.ca", "6", 1_900_000.0)]
    record = _snap_fixtures()._propensity().record()
    donor = tmp_path / "us_snap_state_take_up.json"
    if case == "no_state_rows":
        specs = [_snap_spec("usda_snap.cd.ca01", "6", 9_000.0, level="cd")]
    elif case == "duplicate_state":
        specs.append(_snap_spec("usda_snap.ca.again", "06", 1_800_000.0))
    if case == "not_json":
        donor.write_text("{")
    elif case == "no_record":
        _donor_snap_take_up(donor, None)
    elif case == "malformed_record":
        record["bands"] = record["bands"][:-1]
        _donor_snap_take_up(donor, record)
    elif case != "missing_file":
        _donor_snap_take_up(donor, record)
    with pytest.raises(SystemExit) as raised:
        module.acs_local_snap_take_up_targets(
            "facts.jsonl",
            compiled=(SimpleNamespace(specs=specs), []),
            donor_snap_take_up=donor,
        )
    message = str(raised.value)
    assert "microcosm#1712" in message
    assert match in message


@pytest.mark.parametrize(
    "edit",
    [
        "absent",
        "wrong_issue",
        "wrong_method",
        "untyped_seed",
        "failed_gate",
        "no_file_record",
        "missing_file",
        "changed_file",
    ],
)
def test_snap_consumers_refuse_a_checkpoint_without_the_assignment(
    tmp_path, edit
) -> None:
    """microcosm#1712 part B: calibrate and the export need the recorded
    ACS SNAP assignment and its passing gate; a checkpoint without them
    holds the engine-free stage's national-rate draw."""

    module = _load_tool_module()
    receipt = _snap_receipt(module, tmp_path)
    recorded = tmp_path / module.ACS_SNAP_TAKE_UP_FILENAME
    if edit == "wrong_issue":
        receipt["issue"] = "microcosm#1019"
    elif edit == "wrong_method":
        receipt["method"] = "engine_free_national_rate"
    elif edit == "untyped_seed":
        receipt["seed"] = "0"
    elif edit == "failed_gate":
        receipt["gate"] = {"passed": False, "failures": ["state 06: miss"]}
    elif edit == "no_file_record":
        del receipt["assignment_file"]
    elif edit == "missing_file":
        recorded.unlink()
    elif edit == "changed_file":
        recorded.write_bytes(b"another assignment")
    identity = {} if edit == "absent" else {"acs_local_snap_take_up": receipt}
    with pytest.raises(SystemExit, match=r"microcosm#1712.*Re-run --stage materialize"):
        module._recorded_snap_take_up(identity, tmp_path)


def test_snap_consumers_accept_a_current_checkpoint(tmp_path) -> None:
    module = _load_tool_module()
    receipt = _snap_receipt(module, tmp_path)
    recorded, path = module._recorded_snap_take_up(
        {"acs_local_snap_take_up": receipt}, tmp_path
    )
    assert recorded == receipt
    assert path == tmp_path / module.ACS_SNAP_TAKE_UP_FILENAME


@pytest.mark.parametrize("mode", ["report", "skip"])
@pytest.mark.parametrize("program", ["ssi_medicaid", "snap"])
def test_take_up_consumers_take_a_failed_or_skipped_verdict_under_report_or_skip(
    tmp_path, program, mode
) -> None:
    """Under ``--checks report`` or ``skip`` the steps after materialize take
    the take-up assignment it recorded with a failed or skipped verdict; the
    rest of the receipt is held as before, and a verdict that is not a
    boolean is refused."""

    from microcosm.build.check_run import SKIPPED_CHECK_LINE

    module = _load_tool_module()
    if program == "ssi_medicaid":
        receipt = _ssi_medicaid_receipt(module, tmp_path)
        key, read, issue = (
            "acs_local_ssi_medicaid_take_up",
            module._recorded_ssi_medicaid_take_up,
            r"microcosm#1022",
        )
    else:
        receipt = _snap_receipt(module, tmp_path)
        key, read, issue = (
            "acs_local_snap_take_up",
            module._recorded_snap_take_up,
            r"microcosm#1712",
        )
    failure = "invented band miss" if mode == "report" else SKIPPED_CHECK_LINE
    receipt["gate"] = {"passed": False, "failures": [failure]}
    identity = {key: receipt}
    with pytest.raises(SystemExit, match=issue):
        read(identity, tmp_path)
    with pytest.raises(SystemExit, match=issue):
        read(identity, tmp_path, mode="enforce")
    recorded, _ = read(identity, tmp_path, mode=mode)
    assert recorded == receipt
    receipt["gate"] = {"passed": "false", "failures": [failure]}
    with pytest.raises(SystemExit, match=issue):
        read(identity, tmp_path, mode=mode)
    receipt["gate"] = {"passed": False, "failures": [failure]}
    receipt["seed"] = "0"
    with pytest.raises(SystemExit, match=issue):
        read(identity, tmp_path, mode=mode)


def test_each_reader_of_a_recorded_take_up_verdict_gets_the_steps_mode() -> None:
    """Calibrate, the calibrated export and package read the take-up verdicts
    materialize recorded; each call passes the step's ``--checks`` mode."""

    module = _load_tool_module()
    readers = {
        "_recorded_ssi_medicaid_take_up",
        "_recorded_snap_take_up",
        "_recorded_ssi_take_up_handling",
        "_require_ssi_take_up_handling",
    }
    calls = [
        node
        for node in ast.walk(ast.parse(Path(module.__file__).read_text()))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in readers
    ]
    assert {call.func.id for call in calls} == readers
    for call in calls:
        keywords = {keyword.arg for keyword in call.keywords}
        assert "mode" in keywords, (call.func.id, call.lineno)


def _snap_stage_receipt(share: float = 0.8) -> dict:
    return {
        "engine_prepass": {},
        "national": {"assigned_households": 410.0, "residual_target": 400.0},
        "engine_free_draw": {
            "acs_units_changed": 12,
            "weighted_take_up_share_before": 0.8,
            "weighted_take_up_share_after": share,
        },
    }


def test_the_snap_stage_records_its_gate_and_stops_on_a_failure(
    tmp_path, monkeypatch, capsys
) -> None:
    """The gate is release-blocking: the check run stops materialize on a
    failure before the engine pass. The share of ACS units taking up is
    logged; finalize reports it without a band."""

    module = _load_tool_module()
    targets = {
        "state_targets": pd.DataFrame({"state_fips": ["06"], "target": [1.0]}),
        "fill_propensity": object(),
        "fill_propensity_source": {"name": "us_snap_state_take_up.json"},
    }
    calls = []

    def assign(frame, **kwargs):
        calls.append(kwargs)
        return frame, copy.deepcopy(_snap_stage_receipt(share=0.6))

    monkeypatch.setattr(module, "with_acs_local_snap_take_up", assign)
    monkeypatch.setattr(
        module,
        "acs_local_snap_take_up_signal_gate",
        lambda frame, *, receipt, **_thresholds: GateResult(
            name="acs_local_snap_take_up_signal", passed=True
        ),
    )
    engine = unused_take_up_engine_runs(module, tmp_path, hh_chunk=10)
    with open_local_check_run(module, tmp_path, release_candidate=True):
        frame, recorded = module._with_local_snap_take_up(
            "frame", seed=3, targets=targets, engine=engine
        )
    assert frame == "frame"
    (call,) = calls
    assert call["seed"] == 3
    assert call["state_targets"] is targets["state_targets"]
    assert call["fill_propensity"] is targets["fill_propensity"]
    assert call["fill_propensity_source"] == targets["fill_propensity_source"]
    # Not a joint table, so no income is read and none of the register is.
    assert call["reviewed_income_nulls"] == ()
    assert callable(call["benefit_month_share"])
    assert recorded["gate"] == {
        "name": "acs_local_snap_take_up_signal",
        "passed": True,
        "failures": [],
    }
    assert recorded["engine_prepass"]["hh_chunk"] == 10
    assert "engine_runs" not in recorded["engine_prepass"]
    out = capsys.readouterr().out
    assert "410 average-month households for a residual of 400" in out
    assert "went from 0.800 to 0.600" in out
    assert "WARNING" not in out

    monkeypatch.setattr(
        module,
        "acs_local_snap_take_up_signal_gate",
        lambda frame, *, receipt, **_thresholds: GateResult(
            name="acs_local_snap_take_up_signal",
            passed=False,
            failures=("state 06: invented miss.",),
        ),
    )
    # A sample build stops on it too: the entry is release-blocking.
    with (
        open_local_check_run(module, tmp_path),
        pytest.raises(SystemExit, match=r"\[us_local_snap_take_up_materialize\]"),
    ):
        module._with_local_snap_take_up("frame", seed=3, targets=targets, engine=engine)

    def unreadable(frame, **_k):
        raise ValueError("no SERIALNO")

    monkeypatch.setattr(module, "with_acs_local_snap_take_up", unreadable)
    with pytest.raises(SystemExit, match="microcosm#1712.*no SERIALNO"):
        module._with_local_snap_take_up("frame", seed=3, targets=targets, engine=engine)


def test_a_joint_snap_donor_passes_the_registers_zero_filled_income_nulls(
    tmp_path,
    monkeypatch,
) -> None:
    """With a joint donor, the stage reads the staging register's reviewed
    income nulls, probed in the frame's own column types, so a null it reads
    as zero is one the released file fills with zero."""

    module = _load_tool_module()
    person = pd.DataFrame(
        {
            "s_corp_income": pd.Series([1.0], dtype="Float64"),
            "is_household_head": pd.Series([pd.NA], dtype="Int64"),
        }
    )
    frame = SimpleNamespace(table={"person": person}.__getitem__)
    targets = {
        "state_targets": pd.DataFrame({"state_fips": ["06"], "target": [1.0]}),
        "fill_propensity": _snap_fixtures()._joint_propensity(),
        "fill_propensity_source": {"name": "us_snap_state_take_up.json"},
    }
    read = []
    monkeypatch.setattr(
        module,
        "_snap_fill_reviewed_income_nulls",
        lambda path, *, dtypes, summary: (
            read.append((path, dtypes, summary)) or ("s_corp_income",)
        ),
    )
    calls = []

    def assign(frame, **kwargs):
        calls.append(kwargs)
        return frame, copy.deepcopy(_snap_stage_receipt(share=0.6))

    monkeypatch.setattr(module, "with_acs_local_snap_take_up", assign)
    monkeypatch.setattr(
        module,
        "acs_local_snap_take_up_signal_gate",
        lambda frame, *, receipt, **_thresholds: GateResult(
            name="acs_local_snap_take_up_signal", passed=True
        ),
    )
    engine = unused_take_up_engine_runs(module, tmp_path, hh_chunk=10)
    engine.summary = {"checked": "by materialize"}
    with open_local_check_run(module, tmp_path):
        module._with_local_snap_take_up(frame, seed=3, targets=targets, engine=engine)
    assert read == [
        (
            tmp_path / "unread-staging.summary.json",
            person.dtypes.to_dict(),
            {"checked": "by materialize"},
        )
    ]
    assert str(read[0][1]["is_household_head"]) == "Int64"
    assert calls[0]["reviewed_income_nulls"] == ("s_corp_income",)


def test_the_snap_fill_lists_the_person_columns_the_register_fills_with_zero(
    tmp_path, monkeypatch
) -> None:
    """A column is listed only if the fill reads its null as a default and the
    engine pass fills it with that value: a registered person engine input the
    fill reads, not a never-default column, whose default, filled into a null
    of the column's own type and cast to the variable's, is zero (False for
    the head flag). The rest aren't: a nonzero, Boolean or enum default for
    an income column, a zero default for the head flag, a column the engine
    doesn't take as an input or doesn't know, a never-default column, another
    entity's column, a column the fill doesn't read (an ESI premium, which
    the engine pass refuses to default), and a column whose type refuses its
    default."""

    from enum import Enum

    from test_support.microcosm_build.us_acs_local_reviewed_nulls import (
        FakeEngine,
        write_summary,
    )

    module = _load_tool_module()
    monkeypatch.setattr(
        module,
        "NEVER_DEFAULT_FILLED",
        module.NEVER_DEFAULT_FILLED | {("person", "workers_compensation")},
    )
    register = {
        "s_corp_income": 9,
        "employment_income_before_lsr": 4,
        "is_household_head": 2,
        "rental_income": 1,
        "farm_rent_income": 1,
        "partnership_income": 1,
        "farm_operations_income": 1,
        "estate_income": 1,
        "taxable_interest_income": 2,
        "veterans_benefits": 3,
        "workers_compensation": 1,
        "employer_sponsored_insurance_premiums": 5,
        "previous_year_income_available": 9,
    }
    # Each other exclusion is tested on a column the fill does read, so the
    # fill-input filter alone can't pass it.
    fill_read = module.SNAP_FILL_NULL_AS_DEFAULT_COLUMNS
    assert set(register) - fill_read == {
        "employer_sponsored_insurance_premiums",
        "previous_year_income_available",
    }
    assert "child_support_received" in fill_read
    summary = write_summary(tmp_path / "summary.json", register)
    # A tax-unit column under a fill input's name: the fill reads persons only.
    stored = json.loads(summary.read_text())
    stored["reviewed_engine_input_nulls"].append(
        {"entity": "tax_unit", "column": "child_support_received", "missing_rows": 1}
    )
    summary.write_text(json.dumps(stored))

    class Engine(FakeEngine):
        def variables(self) -> list[str]:
            # taxable_interest_income is a formula output, not an input.
            return sorted(
                {*register, "child_support_received"} - {"taxable_interest_income"}
            )

    float_zero = SimpleNamespace(default_value=0.0, value_type=float)
    system = SimpleNamespace(
        variables={
            # An int default on a float variable is cast as the pass casts it.
            "s_corp_income": SimpleNamespace(default_value=0, value_type=float),
            "employment_income_before_lsr": float_zero,
            "is_household_head": SimpleNamespace(default_value=False, value_type=bool),
            # Cast to the variable's type, a False default fills a null as 0.0.
            "rental_income": SimpleNamespace(default_value=False, value_type=float),
            # Filled with False, not a number, so not read as zero income.
            "farm_rent_income": SimpleNamespace(default_value=False),
            "partnership_income": SimpleNamespace(default_value=40.0, value_type=float),
            # A zero default on a Boolean variable fills False, not zero income.
            "farm_operations_income": SimpleNamespace(default_value=0, value_type=bool),
            "estate_income": SimpleNamespace(
                default_value=Enum("Status", "NONE").NONE, value_type=Enum
            ),
            "taxable_interest_income": float_zero,
            # veterans_benefits is an engine input the system doesn't define.
            "workers_compensation": float_zero,
            "employer_sponsored_insurance_premiums": float_zero,
            "previous_year_income_available": SimpleNamespace(
                default_value=True, value_type=bool
            ),
            "child_support_received": float_zero,
        }
    )
    assert module._snap_fill_reviewed_income_nulls(
        summary, engine=Engine(), system=system
    ) == (
        "employment_income_before_lsr",
        "is_household_head",
        "rental_income",
        "s_corp_income",
    )

    # A summary the caller has already read is used instead of the file.
    assert module._snap_fill_reviewed_income_nulls(
        tmp_path / "no.summary.json", engine=Engine(), system=system, summary=stored
    ) == module._snap_fill_reviewed_income_nulls(
        summary, engine=Engine(), system=system
    )

    # The probe takes each column's own type. A nullable integer or float
    # column fills a False default as zero, as a float column does, but a
    # nullable Boolean column refuses a numeric default, so an income column
    # held that way isn't listed.
    held = {
        "employment_income_before_lsr": "Int64",
        "is_household_head": "Float64",
        "rental_income": "Int64",
        "s_corp_income": "boolean",
    }
    assert module._snap_fill_reviewed_income_nulls(
        summary, dtypes=held, engine=Engine(), system=system
    ) == ("employment_income_before_lsr", "is_household_head", "rental_income")

    # A head flag the engine defaulted to anything but False isn't listed.
    system.variables["is_household_head"] = float_zero
    assert "is_household_head" not in module._snap_fill_reviewed_income_nulls(
        summary, engine=Engine(), system=system
    )


@pytest.mark.parametrize(
    "dtype", ["Int64", "UInt8", "Float64", "boolean", "float64", "object"]
)
@pytest.mark.parametrize(
    "default", [False, np.False_, 0], ids=["False", "numpy_False", "zero"]
)
def test_the_engine_pass_fills_a_null_flag_with_its_default_in_any_column_type(
    dtype, default
) -> None:
    """A nullable integer or float column refuses a fill with False, so a
    Boolean default fills there as the number it equals; a zero default fills
    as it always has. A nullable Boolean column takes only a Boolean
    default, as before."""

    module = _load_tool_module()
    null = np.nan if dtype == "float64" else None if dtype == "object" else pd.NA
    values = pd.Series([1, 0, null], dtype=dtype)
    if dtype == "boolean" and not isinstance(default, bool | np.bool_):
        with pytest.raises(TypeError):
            module._filled_values(values, default, bool)
        return
    filled = module._filled_values(values, default, bool)
    assert filled.dtype == bool
    assert filled.tolist() == [True, False, False]


@pytest.mark.parametrize("dtype", ["Int64", "Float64", "float64"])
def test_the_engine_pass_fills_a_false_default_on_a_float_variable_as_zero(
    dtype,
) -> None:
    """Cast to the variable's type, a False default fills a null as 0.0, in a
    NumPy float column and in a nullable integer or float one, and any other
    default fills as itself."""

    module = _load_tool_module()
    null = np.nan if dtype == "float64" else pd.NA
    filled = module._filled_values(pd.Series([2, null], dtype=dtype), False, float)
    assert filled.dtype == np.float64
    assert filled.tolist() == [2.0, 0.0]
    if dtype != "Int64":
        # Only a Boolean default is numbered: any other fills as itself.
        other = module._filled_values(pd.Series([null], dtype=dtype), 2.5, float)
        assert other.tolist() == [2.5]


#: Households of the batch-fill fixture (one person each), and their batches.
_FILL_HOUSEHOLDS = 12
_FILL_BATCHES = (range(0, 4), range(4, 8), range(8, 12))
#: The engine inputs the batch-fill tests declare: (default, value type).
_FILL_INPUTS = {
    "age": (40, int),
    "rental_income": (0.0, float),
    "own_children_in_household": (0, int),
    "has_marketplace_health_coverage": (False, bool),
    "marital_status_input": ("SINGLE", str),
    "immigration_status_input": ("CITIZEN", str),
    "farm_rent_income": (0.0, float),
    "is_snap_abawd_discretionary_exempt": (False, bool),
    "employer_sponsored_insurance_premiums": (0.0, float),
    "tax_unit_childcare_expenses": (0.0, float),
    "household_vehicles_owned": (0, int),
}
#: The registered null counts; childcare's differs from the fixture's, which
#: the fill manifest records as a warning.
_FILL_REGISTER = {
    ("person", "age"): 0,
    ("person", "rental_income"): 5,
    ("person", "own_children_in_household"): 2,
    ("person", "has_marketplace_health_coverage"): 2,
    ("person", "marital_status_input"): 3,
    ("person", "immigration_status_input"): 1,
    ("tax_unit", "tax_unit_childcare_expenses"): 9,
    ("household", "household_vehicles_owned"): 2,
}


def _batch_fill_frame():
    """Twelve households whose registered nulls fall in some batches only."""

    from test_support.microcosm_build.us_acs_local_reviewed_nulls import (
        reviewed_null_frame,
    )

    def with_nulls(values, rows):
        values = np.asarray(values, dtype=np.float64).copy()
        values[list(rows)] = np.nan
        return values

    number = np.arange(_FILL_HOUSEHOLDS)
    spines = ["asec_puf"] * 3 + ["acs_2024_1yr"] * (_FILL_HOUSEHOLDS - 3)
    frame = reviewed_null_frame(
        role=[True] * _FILL_HOUSEHOLDS,
        rent=[1.0] * _FILL_HOUSEHOLDS,
        spines=spines,
    )
    person = frame.table("person")
    person["age"] = number + 20
    person["rental_income"] = with_nulls(number * 1.5, (1, 3, 5, 6, 11))
    # Nulls in the second batch only.
    person["own_children_in_household"] = with_nulls(number % 3, (4, 7))
    # Nulls in the first batch only, in a nullable Boolean column.
    person["has_marketplace_health_coverage"] = pd.array(
        [None if row in (0, 2) else bool(row % 2) for row in number], dtype="boolean"
    )
    # Nulls in the last two batches, in a text column the fill doesn't convert.
    person["marital_status_input"] = pd.array(
        [None if row in (4, 8, 9) else "MARRIED" for row in number],
        dtype=pd.StringDtype(storage="python", na_value=np.nan),
    )
    # A null in the first batch only, in a number column with a text default.
    person["immigration_status_input"] = with_nulls(number, (2,))
    person["farm_rent_income"] = number * 2.0
    person["is_snap_abawd_discretionary_exempt"] = np.zeros(_FILL_HOUSEHOLDS)
    person["employer_sponsored_insurance_premiums"] = number * 100.0
    tax_unit = frame.table("tax_unit")
    tax_unit["tax_unit_childcare_expenses"] = with_nulls(number * 10.0, range(4, 12))
    household = frame.table("household")
    household["household_vehicles_owned"] = with_nulls(number % 2, (3, 8))
    return frame.replace_tables(person=person, tax_unit=tax_unit, household=household)


def _write_fill_register(path: Path, register) -> Path:
    path.write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [
                    {"entity": entity, "column": column, "missing_rows": rows}
                    for (entity, column), rows in register.items()
                ]
            }
        )
    )
    return path


def _fill_engine(inputs=_FILL_INPUTS) -> dict:
    """The engine adapter and tax-benefit system the batch-fill tests pass."""

    from microcosm.build.us_runtime.spm_role_source import NATIVE_SPM_ROLE

    return {
        "engine": SimpleNamespace(
            variables=lambda: [*inputs, NATIVE_SPM_ROLE],
        ),
        "system": SimpleNamespace(
            variables={
                name: SimpleNamespace(default_value=default, value_type=value_type)
                for name, (default, value_type) in inputs.items()
            }
        ),
    }


def _household_batches(frame) -> list:
    household = frame.table("person")["person_household_id"].to_numpy()
    return [frame.select(np.isin(household - 1, batch)) for batch in _FILL_BATCHES]


def _fill_in_batches(module, batches, summary_path, manifest_path, inputs=_FILL_INPUTS):
    """Count each batch's nulls, decide the fills once, then fill each batch.

    Returns the decision and the filled batches."""

    rules = module.read_reviewed_null_rules(summary_path, **_fill_engine(inputs))
    counts = [
        module.count_reviewed_nulls(
            entity,
            batch.table(entity),
            module.reviewed_null_origin_tags(entity, batch.table(entity)),
            rules,
        )
        for batch in batches
        for entity in batch.entities
    ]
    decision = module.decide_reviewed_fills(
        counts, rules, manifest_path=manifest_path, quiet=True
    )
    filled_batches = []
    for batch in batches:
        tables = {entity: batch.table(entity) for entity in batch.entities}
        for entity, table in tables.items():
            module.apply_reviewed_fills(table, decision.fills_of(entity))
        filled_batches.append(batch.replace_tables(**tables))
    return decision, filled_batches


def test_nulls_counted_and_filled_in_batches_match_the_whole_frame_fill(
    tmp_path,
) -> None:
    """Counting each household batch, deciding once and filling each batch
    gives the whole-frame fill's values, column types and manifest bytes.

    A registered column whose nulls fall in some batches only ends with the
    variable's type in every batch."""

    module = _load_tool_module()
    whole = _batch_fill_frame()
    batches = _household_batches(whole)
    assert [
        int(batch.table("person")["own_children_in_household"].isna().sum())
        for batch in batches
    ] == [0, 2, 0]
    summary = _write_fill_register(tmp_path / "summary.json", _FILL_REGISTER)

    decision, filled_batches = _fill_in_batches(
        module, batches, summary, tmp_path / "batches.json"
    )
    filled, fills, drift = module.fill_reviewed_nulls(
        whole, summary, tmp_path / "whole.json", quiet=True, **_fill_engine()
    )

    assert decision.entries == fills
    assert [(entry["entity"], entry["column"]) for entry in fills] == [
        ("person", "has_marketplace_health_coverage"),
        ("person", "immigration_status_input"),
        ("person", "marital_status_input"),
        ("person", "own_children_in_household"),
        ("person", "rental_income"),
        ("household", "household_vehicles_owned"),
        ("tax_unit", "tax_unit_childcare_expenses"),
    ]
    assert decision.drift_warnings == drift
    assert [entry["column"] for entry in drift] == ["tax_unit_childcare_expenses"]
    assert (tmp_path / "batches.json").read_bytes() == (
        tmp_path / "whole.json"
    ).read_bytes()
    for batch, expected in zip(filled_batches, _household_batches(filled), strict=True):
        for entity in whole.entities:
            pd.testing.assert_frame_equal(
                batch.table(entity), expected.table(entity), check_exact=True
            )
        person = batch.table("person")
        assert person["own_children_in_household"].dtype == np.int64
        assert person["has_marketplace_health_coverage"].dtype == bool
        assert person["immigration_status_input"].dtype == object


def _with_infinite_child_count(frame):
    """In the first batch, which has no null in the column."""

    person = frame.table("person")
    person.loc[1, "own_children_in_household"] = np.inf
    return frame.replace_tables(person=person)


def _with_null_never_default_filled(frame):
    person = frame.table("person")
    person.loc[10, "is_snap_abawd_discretionary_exempt"] = np.nan
    return frame.replace_tables(person=person)


def _assert_both_refuse(module, frame, summary, tmp_path, error, match) -> None:
    """The batches and the whole frame are refused alike, with no manifest and
    no table changed."""

    batches = _household_batches(frame)
    before = _household_batches(frame)
    for name, fill in {
        "batches": lambda manifest: _fill_in_batches(
            module, batches, summary, manifest
        ),
        "whole": lambda manifest: module.fill_reviewed_nulls(
            frame, summary, manifest, quiet=True, **_fill_engine()
        ),
    }.items():
        with pytest.raises(error, match=match) as raised:
            fill(tmp_path / f"{name}.json")
        assert raised.type is error
        assert not (tmp_path / f"{name}.json").exists()
    for parts in (batches, _household_batches(frame)):
        for part, untouched in zip(parts, before, strict=True):
            for entity in frame.entities:
                pd.testing.assert_frame_equal(
                    part.table(entity), untouched.table(entity), check_exact=True
                )


def test_a_value_a_fill_cannot_convert_is_refused_from_a_batch_without_nulls(
    tmp_path,
) -> None:
    """An infinite value where an integer input is filled is refused before
    the manifest, also from a batch whose rows hold no null in the column."""

    module = _load_tool_module()
    frame = _with_infinite_child_count(_batch_fill_frame())
    summary = _write_fill_register(tmp_path / "summary.json", _FILL_REGISTER)
    _assert_both_refuse(
        module, frame, summary, tmp_path, pd.errors.IntCastingNaNError, "non-finite"
    )


def test_a_never_default_filled_null_is_refused_before_a_failing_conversion(
    tmp_path,
) -> None:
    module = _load_tool_module()
    frame = _with_null_never_default_filled(
        _with_infinite_child_count(_batch_fill_frame())
    )
    summary = _write_fill_register(tmp_path / "summary.json", _FILL_REGISTER)
    _assert_both_refuse(
        module,
        frame,
        summary,
        tmp_path,
        module.DeniedDefaultFillError,
        r"is_snap_abawd_discretionary_exempt \(1 null rows\)",
    )


#: Columns whose type the fill changes before converting them, with the
#: variable's default and type, and what filling the whole column raises.
_TYPE_CHANGING_FILLS = {
    "datetime-under-a-flag": ("datetime", False, bool, None),
    "datetime-under-an-integer": ("datetime", 0, int, TypeError),
    "text-categories-under-an-integer": ("category", 0, int, TypeError),
    "infinity-under-an-integer-defaulting-to-false": (
        "float",
        False,
        int,
        OverflowError,
    ),
}


@pytest.mark.parametrize("case", sorted(_TYPE_CHANGING_FILLS))
def test_a_batch_without_nulls_converts_as_the_whole_column_does(
    case, tmp_path
) -> None:
    """Filling the whole column, which holds a null, can change its type (to
    object) before the conversion to the variable's type, so the values it
    converts differ from the stored ones. Batches without a null, and a batch
    of nulls only, must end as the whole column does: the same values, or the
    same refusal."""

    module = _load_tool_module()
    stored, default, value_type, refusal = _TYPE_CHANGING_FILLS[case]
    frame = _batch_fill_frame()
    row = np.arange(_FILL_HOUSEHOLDS)
    if stored == "datetime":
        values = pd.Series(pd.to_datetime(row, unit="D"))
    elif stored == "category":
        values = pd.Series(["a"] * _FILL_HOUSEHOLDS, dtype="category")
    else:
        values = pd.Series(np.where(row == 1, np.inf, 1.0))
    # The second batch holds only nulls; the others none.
    values[4:8] = None
    frame = frame.with_columns("person", type_changing_input=values)
    inputs = {**_FILL_INPUTS, "type_changing_input": (default, value_type)}
    register = {**_FILL_REGISTER, ("person", "type_changing_input"): 4}
    summary = _write_fill_register(tmp_path / "summary.json", register)
    batches = _household_batches(frame)

    def outcome(fill):
        """The refusal (``None`` for none) and the result."""

        try:
            return None, fill()
        except Exception as error:
            return (type(error), str(error)), None

    in_batches, batches_result = outcome(
        lambda: _fill_in_batches(
            module, batches, summary, tmp_path / "batches.json", inputs
        )
    )
    whole, whole_result = outcome(
        lambda: module.fill_reviewed_nulls(
            frame, summary, tmp_path / "whole.json", quiet=True, **_fill_engine(inputs)
        )
    )

    assert (whole or (None,))[0] is refusal
    assert in_batches == whole
    if refusal is None:
        _decision, filled_batches = batches_result
        filled_whole, _fills, _drift = whole_result
        for batch, expected in zip(
            filled_batches, _household_batches(filled_whole), strict=True
        ):
            pd.testing.assert_frame_equal(
                batch.table("person"), expected.table("person"), check_exact=True
            )


def test_a_kept_fill_failure_holds_none_of_the_counted_rows(tmp_path) -> None:
    """Counting keeps a column's failing fill until the decision raises it,
    without the traceback of any exception in its chain, whose frames hold
    the rows counted. Filling a nullable Boolean null with an integer default
    raises an exception chained to another."""

    module = _load_tool_module()
    frame = _batch_fill_frame().with_columns(
        "person",
        own_children_in_household=pd.array(
            [None, *[True] * (_FILL_HOUSEHOLDS - 1)], dtype="boolean"
        ),
    )
    summary = _write_fill_register(tmp_path / "summary.json", _FILL_REGISTER)
    rules = module.read_reviewed_null_rules(summary, **_fill_engine())
    person = frame.table("person")
    counts = module.count_reviewed_nulls(
        "person", person, module.reviewed_null_origin_tags("person", person), rules
    )

    failure = counts[("person", "own_children_in_household")].fill_failure
    chain = []
    while failure is not None:
        chain.append(failure)
        failure = failure.__cause__ or failure.__context__
    assert len(chain) == 2
    assert [error.__traceback__ for error in chain] == [None, None]
    assert chain[0].__notes__ == [
        "Raised by the reviewed-null fill of person.own_children_in_household."
    ]


def test_an_infinite_value_in_a_column_without_nulls_is_kept(tmp_path) -> None:
    """A registered column with no null in any batch isn't filled, so a value
    its variable's type can't hold refuses nothing, as before."""

    module = _load_tool_module()
    whole = _batch_fill_frame().with_columns(
        "person",
        own_children_in_household=np.where(
            np.arange(_FILL_HOUSEHOLDS) == 1, np.inf, 1.0
        ),
    )
    batches = _household_batches(whole)
    summary = _write_fill_register(tmp_path / "summary.json", _FILL_REGISTER)
    _decision, filled_batches = _fill_in_batches(
        module, batches, summary, tmp_path / "batches.json"
    )
    filled, _fills, _drift = module.fill_reviewed_nulls(
        whole, summary, quiet=True, **_fill_engine()
    )
    for frame in (*filled_batches, filled):
        assert frame.table("person")["own_children_in_household"].dtype == np.float64
    assert np.isinf(filled.table("person")["own_children_in_household"]).sum() == 1


def test_the_null_fill_refuses_in_one_order_for_batches_and_the_whole_frame(
    tmp_path,
) -> None:
    """Every refusal applies at first; each step settles the one just raised.

    The order: a null never filled with a default, an unassigned ESI premium,
    a staging summary without a register, a register naming a declared source
    input, and the first failing conversion in fill order (``age`` is filled
    before ``own_children_in_household``). Only then is the manifest written,
    and an unregistered null refused."""

    from microcosm.build.source_runtime import SourceRuntimeError
    from microcosm.build.us_runtime.spm_role_source import NATIVE_SPM_ROLE

    module = _load_tool_module()
    frame = _with_null_never_default_filled(
        _with_infinite_child_count(_batch_fill_frame())
    )
    # Each refusal below reads the frame with this table's columns.
    person = frame.table("person")
    person.loc[[5, 9], "employer_sponsored_insurance_premiums"] = np.nan
    person.loc[6, "farm_rent_income"] = np.nan
    ages = person["age"]
    # Text that no batch can convert to an integer, in the first and the last
    # batch, beside one null age; the first in row order is raised.
    text = {2: "unknown", 10: "later"}
    person["age"] = pd.Series(
        [text.get(row, None if row == 9 else row) for row in ages.index],
        dtype=object,
    )
    absent = tmp_path / "absent.json"
    no_register = _write_fill_register(tmp_path / "no_register.json", {})
    declared = _write_fill_register(
        tmp_path / "declared.json", {**_FILL_REGISTER, ("person", NATIVE_SPM_ROLE): 1}
    )
    summary = _write_fill_register(tmp_path / "summary.json", _FILL_REGISTER)

    def refused(summary_path, error, match) -> None:
        _assert_both_refuse(
            module,
            frame.replace_tables(person=person),
            summary_path,
            tmp_path,
            error,
            match,
        )

    for summary_path in (absent, no_register, declared, summary):
        refused(summary_path, module.DeniedDefaultFillError, "discretionary_exempt")
    person["is_snap_abawd_discretionary_exempt"] = 0.0
    for summary_path in (absent, no_register, declared, summary):
        refused(
            summary_path,
            SourceRuntimeError,
            "'employer_sponsored_insurance_premiums': 2",
        )
    person["employer_sponsored_insurance_premiums"] = 100.0
    refused(absent, FileNotFoundError, "absent.json")
    refused(no_register, ValueError, "carries no reviewed_engine_input_nulls")
    refused(declared, module.DeclaredSourceInputNullError, NATIVE_SPM_ROLE)
    refused(summary, ValueError, "'unknown'")
    person["age"] = ages
    refused(summary, pd.errors.IntCastingNaNError, "non-finite")
    person["own_children_in_household"] = 1.0

    frame = frame.replace_tables(person=person)
    batches = _household_batches(frame)
    with pytest.raises(module.UnregisteredNullError, match="farm_rent_income"):
        _fill_in_batches(module, batches, summary, tmp_path / "batches.json")
    with pytest.raises(module.UnregisteredNullError, match="farm_rent_income"):
        module.fill_reviewed_nulls(
            frame, summary, tmp_path / "whole.json", quiet=True, **_fill_engine()
        )
    recorded = (tmp_path / "whole.json").read_bytes()
    assert (tmp_path / "batches.json").read_bytes() == recorded
    assert [
        (item["column"], item["missing_rows"], item["rows"])
        for item in json.loads(recorded)["unregistered_violations"]
    ] == [("farm_rent_income", 1, _FILL_HOUSEHOLDS)]


def test_the_recorded_snap_assignment_file_round_trips(tmp_path) -> None:
    """The export re-derives the engine-free draw and then applies the
    recorded file, which must reproduce the receipt's digest."""

    module = _load_tool_module()
    fixtures = _snap_fixtures()
    frame = fixtures._frame(n_donor=40, n_acs_households=200)
    assigned, receipt = fixtures._assign(frame)
    path = tmp_path / module.ACS_SNAP_TAKE_UP_FILENAME
    receipt["assignment_file"] = {
        "name": path.name,
        "sha256": module._write_snap_take_up(assigned, path),
    }
    assert receipt["assignment_file"]["sha256"] == module._sha256(path)
    applied = module._with_recorded_snap_take_up(frame, receipt, path)
    column = module.ACS_LOCAL_SNAP_TAKE_UP_COLUMN
    assert (
        applied.table("spm_unit")[column].tolist()
        == assigned.table("spm_unit")[column].tolist()
    )
    with pytest.raises(SystemExit, match="microcosm#1712.*digest"):
        module._with_recorded_snap_take_up(
            frame, {**receipt, "assigned_sha256": "0" * 64}, path
        )
    unflagged = tmp_path / "unflagged.npz"
    with np.load(path, allow_pickle=False) as recorded:
        np.savez(unflagged, spm_unit_id=recorded["spm_unit_id"])
    with pytest.raises(SystemExit, match="Re-run --stage materialize"):
        module._with_recorded_snap_take_up(frame, receipt, unflagged)


def test_materialize_reads_the_snap_counts_from_the_same_compile(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1712 part B: the SNAP counts and the donor's factors are
    read from the surface's compile before the staging H5 is hashed; a run
    without --donor-snap-take-up stops there."""

    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    (tmp_path / "staging.h5").write_bytes(b"staging")
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [{"entity": "person"}],
                **_staging_spm_unit_summary(),
                "engine_versions": {
                    "policyengine_us": module._installed_engine_version()
                },
            }
        )
    )
    compiled_registry = SimpleNamespace(specs=[])
    monkeypatch.setattr(
        module,
        "state_admin_surface",
        lambda *a, **k: module.AdminSurface(
            [], [], {}, compiled_registry=compiled_registry
        ),
    )
    monkeypatch.setattr(module, "population_ladder_input", lambda *a, **k: None)
    monkeypatch.setattr(module, "require_one_label_per_geography", lambda *a, **k: None)
    touched = []
    monkeypatch.setattr(module, "_sha256", lambda path: touched.append(path))
    monkeypatch.setattr(
        module,
        "_load_staging_columns",
        lambda path, *_columns, **_options: touched.append(path),
    )
    compiles = []
    monkeypatch.setattr(
        module,
        "_compiled_fiscal_registry",
        lambda *a, **k: compiles.append(a) or (SimpleNamespace(specs=[]), []),
    )
    monkeypatch.setattr(
        module,
        "acs_local_ssi_medicaid_take_up_targets",
        lambda feed, *, compiled: {"compiled": compiled},
    )
    monkeypatch.setattr(
        module,
        "acs_local_aca_take_up_targets",
        lambda feed, *, compiled: {"compiled": compiled},
    )
    with pytest.raises(SystemExit, match="--donor-snap-take-up is required"):
        module.do_materialize(args)
    assert touched == []

    read = []

    def snap_targets(feed, *, compiled, donor_snap_take_up):
        read.append((compiled, donor_snap_take_up))
        raise SystemExit("no SNAP counts")

    monkeypatch.setattr(module, "acs_local_snap_take_up_targets", snap_targets)
    args = module._parse_args(
        _materialize_argv(tmp_path, "--donor-snap-take-up", "donor/snap.json")
    )
    with pytest.raises(SystemExit, match="no SNAP counts"):
        module.do_materialize(args)
    assert read == [((compiled_registry, []), Path("donor/snap.json"))]
    assert touched == []
    assert compiles == []


def test_materialize_resolves_the_take_up_counts_before_hashing_the_staging_h5(
    tmp_path, monkeypatch
) -> None:
    """A feed without the SSA band or CMS state counts stops materialize
    before the staging H5 is hashed or loaded."""

    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    (tmp_path / "staging.h5").write_bytes(b"staging")
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [{"entity": "person"}],
                **_staging_spm_unit_summary(),
                "engine_versions": {
                    "policyengine_us": module._installed_engine_version()
                },
            }
        )
    )
    compiled_registry = SimpleNamespace(specs=[])
    monkeypatch.setattr(
        module,
        "state_admin_surface",
        lambda *a, **k: module.AdminSurface(
            [], [], {}, compiled_registry=compiled_registry
        ),
    )
    # microcosm#1335, #1760: the stage reads the ladder for the compile and
    # checks geography labels before the staging summary.
    monkeypatch.setattr(module, "population_ladder_input", lambda *a, **k: None)
    monkeypatch.setattr(module, "require_one_label_per_geography", lambda *a, **k: None)
    touched = []
    monkeypatch.setattr(module, "_sha256", lambda path: touched.append(path))
    monkeypatch.setattr(
        module,
        "_load_staging_columns",
        lambda path, *_columns, **_options: touched.append(path),
    )

    # microcosm#1720, #1760: the surface's compile serves the SSI/Medicaid and
    # ACA counts, so the stage compiles the feed no second time.
    compiles = []
    monkeypatch.setattr(
        module,
        "_compiled_fiscal_registry",
        lambda *a, **k: compiles.append(a) or (SimpleNamespace(specs=[]), []),
    )

    def unavailable(feed, *, compiled):
        assert compiled == (compiled_registry, [])
        raise SystemExit(f"no SSA band counts in {Path(feed).name}")

    monkeypatch.setattr(module, "acs_local_ssi_medicaid_take_up_targets", unavailable)
    with pytest.raises(SystemExit, match="no SSA band counts in facts.jsonl"):
        module.do_materialize(args)
    assert touched == []
    assert compiles == []


def test_materialize_reads_the_aca_counts_from_the_same_compile(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1720: a feed without the ACA tables stops materialize
    before the staging H5 is hashed, and the feed is compiled once: the
    admin surface's compile serves the counts (microcosm#1760)."""

    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    (tmp_path / "staging.h5").write_bytes(b"staging")
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [{"entity": "person"}],
                **_staging_spm_unit_summary(),
                "engine_versions": {
                    "policyengine_us": module._installed_engine_version()
                },
            }
        )
    )
    compiled_registry = SimpleNamespace(specs=[])
    monkeypatch.setattr(
        module,
        "state_admin_surface",
        lambda *a, **k: module.AdminSurface(
            [], [], {}, compiled_registry=compiled_registry
        ),
    )
    monkeypatch.setattr(module, "population_ladder_input", lambda *a, **k: None)
    monkeypatch.setattr(module, "require_one_label_per_geography", lambda *a, **k: None)
    touched = []
    monkeypatch.setattr(module, "_sha256", lambda path: touched.append(path))
    monkeypatch.setattr(
        module,
        "_load_staging_columns",
        lambda path, *_columns, **_options: touched.append(path),
    )
    compiles = []
    monkeypatch.setattr(
        module,
        "_compiled_fiscal_registry",
        lambda *a, **k: compiles.append(a) or (SimpleNamespace(specs=[]), []),
    )
    read = []
    monkeypatch.setattr(
        module,
        "acs_local_ssi_medicaid_take_up_targets",
        lambda feed, *, compiled: read.append(compiled) or {"compiled": compiled},
    )
    with pytest.raises(SystemExit, match="microcosm#1720.*cms_aca_aptc_recipients"):
        module.do_materialize(args)
    assert touched == []
    assert compiles == []
    assert read == [(compiled_registry, [])]


def test_calibrate_refuses_a_checkpoint_without_the_ssi_medicaid_assignment(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_spm_unit_summary(output={"sha256": "s"}))
    )
    monkeypatch.setattr(
        module,
        "_verify_run_identity",
        lambda a: {"staging_sha256": "s", "acs_local_take_up": _TAKE_UP_RECEIPT},
    )
    monkeypatch.setattr(
        module,
        "load_lean_frame",
        lambda *a, **k: pytest.fail("calibrate loaded the checkpoint"),
    )
    with pytest.raises(SystemExit, match=r"SSI/Medicaid take-up assignment"):
        module.do_calibrate(args)


def test_calibrate_refuses_a_checkpoint_without_the_aca_assignment(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1720: a checkpoint materialized before the ACA stage is
    refused before the solve, as the export would refuse it."""

    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_spm_unit_summary(output={"sha256": "s"}))
    )
    monkeypatch.setattr(
        module,
        "_verify_run_identity",
        lambda a: {
            "staging_sha256": "s",
            "acs_local_take_up": _TAKE_UP_RECEIPT,
            "acs_local_ssi_medicaid_take_up": _ssi_medicaid_receipt(
                module, args.checkpoint_dir
            ),
        },
    )
    monkeypatch.setattr(module, "_require_reviewed_donor_lineage", lambda s: None)
    monkeypatch.setattr(
        module,
        "load_lean_frame",
        lambda *a, **k: pytest.fail("calibrate loaded the checkpoint"),
    )
    with pytest.raises(SystemExit, match=r"no ACS local ACA take-up assignment"):
        module.do_calibrate(args)


def test_calibrate_refuses_a_checkpoint_without_the_snap_assignment(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1712 part B: a checkpoint materialized before the SNAP
    stage holds the engine-free draw on ACS rows; it is refused before the
    solve, as the export would refuse it."""

    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_spm_unit_summary(output={"sha256": "s"}))
    )
    monkeypatch.setattr(
        module,
        "_verify_run_identity",
        lambda a: {
            "staging_sha256": "s",
            "acs_local_take_up": _TAKE_UP_RECEIPT,
            "acs_local_ssi_medicaid_take_up": _ssi_medicaid_receipt(
                module, args.checkpoint_dir
            ),
            "acs_local_aca_take_up": _aca_receipt(module, args.checkpoint_dir),
        },
    )
    monkeypatch.setattr(module, "_require_reviewed_donor_lineage", lambda s: None)
    monkeypatch.setattr(
        module,
        "load_lean_frame",
        lambda *a, **k: pytest.fail("calibrate loaded the checkpoint"),
    )
    with pytest.raises(SystemExit, match=r"no passing ACS local SNAP take-up"):
        module.do_calibrate(args)


def test_consumer_export_refuses_a_checkpoint_without_the_ssi_medicaid_assignment(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(_calibrate_argv(tmp_path))
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_spm_unit_summary(output={"sha256": "s"}))
    )
    monkeypatch.setattr(
        module,
        "_open_staging_for_calibrated_write",
        lambda *a, **k: pytest.fail("the export opened the staging H5"),
    )
    with pytest.raises(SystemExit, match=r"SSI/Medicaid take-up assignment"):
        module._write_calibrated_artifact(
            args,
            np.ones(1),
            {"staging_sha256": "s", "acs_local_take_up": _TAKE_UP_RECEIPT},
            {},
            code=_STARTED_CODE,
        )


def test_recorded_ssi_medicaid_assignment_round_trips_through_the_checkpoint(
    tmp_path,
) -> None:
    """The export applies exactly the flags materialize recorded, and
    refuses a file or digest that does not reproduce them."""

    module = _load_tool_module()
    fixtures = _ssi_medicaid_fixtures()
    frame = fixtures._frame(n_donor=40, n_acs_households=600)
    result, receipt = fixtures._assign(frame)
    path = tmp_path / module.ACS_SSI_MEDICAID_TAKE_UP_FILENAME
    assert module._write_ssi_medicaid_take_up(result, path) == module._sha256(path)
    applied = module._with_recorded_ssi_medicaid_take_up(frame, receipt, path)
    for column in _SSI_MEDICAID:
        assert np.array_equal(
            applied.table("person")[column].to_numpy(dtype=bool),
            result.table("person")[column].to_numpy(dtype=bool),
        )
    with pytest.raises(SystemExit, match="does not reproduce its digest"):
        module._with_recorded_ssi_medicaid_take_up(
            frame, {**receipt, "assigned_sha256": "0" * 64}, path
        )
    path.write_bytes(b"not an assignment")
    with pytest.raises(SystemExit, match=r"cannot reproduce the ACS SSI/Medicaid"):
        module._with_recorded_ssi_medicaid_take_up(frame, receipt, path)


def _stub_ssi_medicaid_engine(module, monkeypatch, fixtures, calls, *, eligible=None):
    """Replace the formula-owned classification, the reviewed-null rules,
    which name nothing to fill, and the fiscal lane's two per-batch
    functions, which the step's runs call on each household batch (tracker
    tasks 3.1 · 5 and 3.1 · 7); each returns the fixture's stub column. The
    classification and the rules are read once, when the steps' first run
    writes the batch files; each run decides its fills."""

    import build_us_fiscal_refresh_release as release

    def classify(columns_by_entity):
        calls.append(("project",))
        return {"invented_formula_output"}

    def rules(summary_path, **options):
        calls.append(("rules", summary_path))
        return module.ReviewedNullRules(
            context=module._ReviewedNullContext({}, frozenset(), frozenset(), None),
            refusal=None,
        )

    decide = module.decide_reviewed_fills

    def decided(counts, rules, **options):
        calls.append(("fill",))
        return decide(counts, rules, **options)

    monkeypatch.setattr(module, "_formula_owned_column_names", classify)
    monkeypatch.setattr(module, "read_reviewed_null_rules", rules)
    monkeypatch.setattr(module, "decide_reviewed_fills", decided)

    def helper(column, name):
        def evaluate(batch_frame, *, batch, batches, refuse_population_aggregates):
            # The engine sees the projected view, never a formula output.
            person = batch_frame.table("person")
            assert "invented_formula_output" not in person
            calls.append(
                (
                    name,
                    batch_frame.n("household"),
                    batch,
                    batches,
                    refuse_population_aggregates,
                )
            )
            values = person[column].to_numpy()
            return person["person_id"].to_numpy(), (
                values if eligible is None or name != "eligible" else eligible(values)
            )

        return evaluate

    monkeypatch.setattr(
        release, "_december_ssi_batch", helper(fixtures.UNCAPPED, "uncapped")
    )
    monkeypatch.setattr(
        release, "_medicaid_eligibility_batch", helper(fixtures.ELIGIBLE, "eligible")
    )


def test_ssi_medicaid_stage_runs_both_engine_passes_in_household_chunks(
    tmp_path, monkeypatch
) -> None:
    """SSI candidates, then Medicaid eligibility, each over the projected and
    reviewed-null-filled view in --hh-chunk household batches: the donor
    households first (their pooled contribution sets the ACS residual
    targets), then the ACS households. The first run reads the formula-owned
    columns and the reviewed-null rules once, for the batch files of both
    (tracker task 3.1 · 7); each run decides its fills before its first
    batch. The tool's stage matches the runtime stage and records its gate,
    and leaving the context removes the batch files."""

    module = _load_tool_module()
    fixtures = _ssi_medicaid_fixtures()
    frame = fixtures._frame(n_donor=40, n_acs_households=600)
    frame = fixtures._with_person(
        frame, frame.table("person").assign(invented_formula_output=1.0)
    )
    ssi, medicaid = fixtures._targets(frame)
    calls: list = []
    _stub_ssi_medicaid_engine(module, monkeypatch, fixtures, calls)
    summary = tmp_path / "staging.summary.json"
    staging_directory = tmp_path / "staging"
    with (
        open_local_check_run(module, tmp_path, release_candidate=True),
        take_up_engine_runs(
            module, frame, staging_directory, summary_path=summary, hh_chunk=100
        ) as engine,
    ):
        result, receipt = module._with_local_ssi_medicaid_take_up(
            frame,
            seed=5,
            targets={
                "ssi_band_targets": ssi,
                "medicaid_state_targets": medicaid,
                "medicaid_substitutions": [],
            },
            engine=engine,
        )
    acs_batches = [(100, batch, 6, True) for batch in range(1, 7)]
    assert calls == [
        ("rules", summary),
        ("project",),
        ("fill",),
        # The donor and ACS views are each part of the population, so the
        # population-aggregate refusal is on even for a view in one chunk.
        ("uncapped", 40, 1, 1, True),
        ("fill",),
        ("eligible", 40, 1, 1, True),
        ("fill",),
        *(("uncapped", *batch) for batch in acs_batches),
        ("fill",),
        *(("eligible", *batch) for batch in acs_batches),
    ]
    assert sorted(entry.name for entry in staging_directory.iterdir()) == ["staging.h5"]
    assert receipt["gate"] == {
        "name": "acs_local_ssi_medicaid_take_up_signal",
        "passed": True,
        "failures": [],
    }
    assert receipt["engine_prepass"]["hh_chunk"] == 100
    # Only the view is projected; the caller's frame keeps its columns.
    assert "invented_formula_output" in result.table("person")
    _, direct = fixtures._assign(frame)
    assert receipt["assigned_sha256"] == direct["assigned_sha256"]
    for column in _SSI_MEDICAID:
        assert result.table("person")[column].notna().all()


#: Each take-up run's fixture frame, by the run's name in the release tool,
#: and how many of its first persons are donors, each in a household of their
#: own.
_TAKE_UP_RUN_FIXTURE_FRAMES = {
    "DECEMBER_SSI_RUN": (
        lambda: _ssi_medicaid_fixtures()._frame(n_donor=40, n_acs_households=60),
        40,
    ),
    "MEDICAID_ELIGIBILITY_RUN": (
        lambda: _ssi_medicaid_fixtures()._frame(n_donor=40, n_acs_households=60),
        40,
    ),
    "ACA_SOURCE_INPUT_RUN": (
        lambda: _aca_fixtures()._frame(n_donor=30, n_acs=60),
        30,
    ),
    "SNAP_ELIGIBILITY_RUN": (
        lambda: _snap_fixtures()._frame(n_donor=40, n_acs_households=60),
        40,
    ),
}


@pytest.mark.parametrize("run_name", sorted(_TAKE_UP_RUN_FIXTURE_FRAMES))
def test_each_take_up_engine_callable_keeps_only_its_prepared_view(
    run_name, tmp_path, monkeypatch
) -> None:
    """Each take-up run's engine callable builds its view, prepares it once
    (``_TakeUpFrameRuns._prepared``: the engine-pass contract's dropped
    columns and pending defaults, in a new frame) and starts the engine on
    its batch files with the prepared view alone held, so a column the
    preparation drops or replaces takes no memory while the engine runs
    (microcosm#2198, tracker tasks 3.1 · 5 and 3.1 · 7)."""

    module = _load_tool_module()
    run = getattr(module, run_name)
    build_frame, donors = _TAKE_UP_RUN_FIXTURE_FRAMES[run_name]
    frame = build_frame()
    donor_persons = np.arange(frame.n("person")) < donors
    donor_view = frame.select(donor_persons)
    preparations = EngineViewPreparations()
    prepared_views = []
    prepared = module._TakeUpFrameRuns._prepared

    def marked_then_prepared(frame_runs, run_of_view, view, staging_set, handed):
        assert run_of_view == run
        marked = preparations.prepare(view)
        del view
        result = prepared(frame_runs, run_of_view, marked, staging_set, handed)
        del marked
        prepared_views.append(result[0])
        return result

    class EngineStartedError(Exception):
        """Raised where the engine would start, ending the run."""

    def engine_start(view):
        raise EngineStartedError

    checked_engine_start = preparations.checked(engine_start)

    def run_here(frame_runs, run_of_view, *arguments, **keywords):
        assert run_of_view == run
        checked_engine_start(prepared_views.pop())

    import build_us_fiscal_refresh_release as release_tool

    from test_support.microcosm_build.us_pool_stand_ins import install_stand_ins

    # The stand-in engine's checks, which the ACA run's table set-up calls
    # before any batch runs.
    install_stand_ins(release_tool, monkeypatch)
    no_formula_outputs_or_reviewed_nulls(module, monkeypatch)
    monkeypatch.setattr(module._TakeUpFrameRuns, "_prepared", marked_then_prepared)
    monkeypatch.setattr(module._TakeUpFrameRuns, "_run_here", run_here)
    with (
        take_up_engine_runs(
            module,
            frame,
            tmp_path / "staging",
            summary_path=tmp_path / "staging.summary.json",
            hh_chunk=25,
        ) as engine,
        engine.with_frame(frame) as runs,
        pytest.raises(EngineStartedError),
    ):
        if run == module.ACA_SOURCE_INPUT_RUN:
            runs.aca_tax_units()(donor_persons, {}, {})
        else:
            runs.values(run)(donor_persons, {})

    assert preparations.households == [donor_view.n("household")]
    assert preparations.engine_runs == 1


def test_ssi_medicaid_stage_failure_stops_materialize(tmp_path, monkeypatch) -> None:
    """An eligibility pass that finds no one eligible cannot carry the CMS
    counts: the gate fails before the materialize engine pass."""

    module = _load_tool_module()
    fixtures = _ssi_medicaid_fixtures()
    frame = fixtures._frame(n_donor=40, n_acs_households=300)
    ssi, medicaid = fixtures._targets(frame)
    _stub_ssi_medicaid_engine(
        module,
        monkeypatch,
        fixtures,
        [],
        eligible=lambda values: np.zeros(len(values), dtype=bool),
    )
    with (
        open_local_check_run(module, tmp_path),
        take_up_engine_runs(
            module,
            frame,
            tmp_path / "staging",
            summary_path=tmp_path / "staging.summary.json",
            hh_chunk=100,
        ) as engine,
        pytest.raises(
            SystemExit, match=r"\[us_local_ssi_medicaid_take_up_materialize\]"
        ),
    ):
        module._with_local_ssi_medicaid_take_up(
            frame,
            seed=5,
            targets={
                "ssi_band_targets": ssi,
                "medicaid_state_targets": medicaid,
                "medicaid_substitutions": [],
            },
            engine=engine,
        )


@pytest.mark.parametrize(
    "summary",
    [
        _staging_immigration_summary(),
        _staging_work_disability_summary(acs_local_work_disability_gate=None),
        _staging_work_disability_summary(acs_local_work_disability=None),
        _staging_work_disability_summary(
            acs_local_work_disability_gate={"passed": False, "failures": ["x"]}
        ),
        _staging_work_disability_summary(
            acs_local_work_disability_gate={"passed": "true"}
        ),
        _staging_work_disability_summary(
            acs_local_work_disability={
                **_work_disability_receipt(),
                "issue": "microcosm#1020",
            }
        ),
        _staging_work_disability_summary(
            acs_local_work_disability=_work_disability_receipt(
                is_disabled={"source": "acs_transfer", "imputed_rows": 0}
            )
        ),
        _staging_work_disability_summary(
            acs_local_work_disability=_work_disability_receipt(
                is_blind={"source": "acs_2024_1yr_native", "imputed_rows": 12}
            )
        ),
        _staging_work_disability_summary(
            acs_local_work_disability=_work_disability_receipt(
                is_blind={"source": "acs_2024_1yr_native"}
            )
        ),
    ],
    ids=[
        "pre-1021-staging",
        "no-gate",
        "no-receipt",
        "gate-failed",
        "gate-truthy-not-true",
        "wrong-issue",
        "not-native",
        "imputed",
        "unrecorded-transfer",
    ],
)
def test_work_disability_consumers_refuse_a_staging_run_without_the_stage(summary):
    module = _load_tool_module()
    with pytest.raises(SystemExit, match=r"microcosm#1021.*Re-run staging"):
        module._require_local_work_disability(summary)


def test_work_disability_consumers_accept_a_current_staging_run() -> None:
    module = _load_tool_module()
    summary = _staging_work_disability_summary()
    assert (
        module._require_local_work_disability(summary)
        == summary["acs_local_work_disability"]
    )


def test_materialize_refuses_a_pre_1021_staging_before_hashing_it(
    tmp_path, monkeypatch
) -> None:
    """A staging run with the #1020 stage but not #1021 is refused before the
    staging H5 is hashed or loaded."""

    module = _load_tool_module()
    args = module._parse_args(_materialize_argv(tmp_path))
    (tmp_path / "staging.h5").write_bytes(b"staging")
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [{"entity": "person"}],
                **_staging_immigration_summary(),
            }
        )
    )
    monkeypatch.setattr(
        module,
        "state_admin_surface",
        lambda *a, **k: module.AdminSurface([], [], {}),
    )
    # microcosm#1335, #1760: the stage reads the ladder for the compile and
    # checks geography labels before the staging summary.
    monkeypatch.setattr(module, "population_ladder_input", lambda *a, **k: None)
    monkeypatch.setattr(module, "require_one_label_per_geography", lambda *a, **k: None)
    touched = []
    monkeypatch.setattr(module, "_sha256", lambda path: touched.append(path))
    monkeypatch.setattr(
        module,
        "_load_staging_columns",
        lambda path, *_columns, **_options: touched.append(path),
    )
    with pytest.raises(SystemExit, match=r"microcosm#1021.*Re-run staging"):
        module.do_materialize(args)
    assert touched == []
    assert not (args.checkpoint_dir / "run_identity.json").exists()


def test_calibrate_refuses_a_pre_1021_staging_before_solving(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(
        [
            "--stage",
            "calibrate",
            "--staging-h5",
            str(tmp_path / "staging.h5"),
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
            "--out-h5",
            str(tmp_path / "out.h5"),
        ]
    )
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_immigration_summary())
    )
    monkeypatch.setattr(
        module,
        "_verify_run_identity",
        lambda a: {"acs_local_take_up": _TAKE_UP_RECEIPT},
    )
    monkeypatch.setattr(
        module,
        "load_lean_frame",
        lambda *a, **k: pytest.fail("calibrate loaded the checkpoint"),
    )
    with pytest.raises(SystemExit, match=r"microcosm#1021.*Re-run staging"):
        module.do_calibrate(args)


def test_consumer_export_refuses_a_pre_1021_staging_before_loading_it(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = module._parse_args(
        [
            "--stage",
            "calibrate",
            "--staging-h5",
            str(tmp_path / "staging.h5"),
            "--checkpoint-dir",
            str(tmp_path / "ckpt"),
            "--out-h5",
            str(tmp_path / "out.h5"),
        ]
    )
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(_staging_immigration_summary())
    )
    monkeypatch.setattr(
        module,
        "_open_staging_for_calibrated_write",
        lambda *a, **k: pytest.fail("the export opened the staging H5"),
    )
    with pytest.raises(SystemExit, match=r"microcosm#1021.*Re-run staging"):
        module._write_calibrated_artifact(
            args,
            np.ones(1),
            {"acs_local_take_up": _TAKE_UP_RECEIPT},
            {},
            code=_STARTED_CODE,
        )


def _record_current_materialization(module, args, identity: dict) -> dict:
    """Record what a current materialize stage leaves for the later stages.

    The release tool refuses, before any solve, a checkpoint that predates a
    requirement of this stack: the take-up assignment ``run_identity.json``
    records (microcosm#1019) and the receipts the staging summary carries
    (microcosm#1020 on). A test that drives ``do_calibrate`` or a later stage
    on a stubbed checkpoint, to exercise some other refusal, records a current
    materialization through this one helper so it still reaches the refusal
    it tests; the sparse-CD and target-loss-weight tests load it from here.
    ``module`` and ``args`` locate what a materialization records outside its
    identity: the staging summary, and any checkpoint files.
    """

    identity["engine_versions"] = _this_engine(module)
    identity["acs_local_take_up"] = dict(_TAKE_UP_RECEIPT)
    summary = module._staging_summary_path(args)
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(
        json.dumps(
            _staging_spm_unit_summary(
                output={"sha256": identity.get("staging_sha256")},
                engine_versions=_this_engine(module),
            )
        )
    )
    identity["acs_local_ssi_medicaid_take_up"] = _ssi_medicaid_receipt(
        module, args.checkpoint_dir
    )
    identity["acs_local_aca_take_up"] = _aca_receipt(module, args.checkpoint_dir)
    identity["acs_local_snap_take_up"] = _snap_receipt(module, args.checkpoint_dir)
    return identity


def _package_evidence_args(module, tmp_path: Path, monkeypatch, *, hours_report):
    """Every package-stage input, with the finalize report's hours entry given.

    ``hours_report`` is what ``gate_summary.json`` records under
    ``acs_local_hours_signal`` (``None`` omits the key, as a report finalized
    before the gate existed would). The staging frame and the hours gate are
    stubbed: the test is about the binding, not the classification.
    """
    from microcosm.build.gates import GateResult

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    # The check results materialize, calibrate and finalize saved, which the
    # package step's check run carries (microcosm#2172).
    save_passing_local_check_results(ckpt)
    staging = tmp_path / "staging.h5"
    staging.write_bytes(b"staging")
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "reviewed_engine_input_nulls": [],
                "reviewed_limitations": [],
                # An uncapped staging run, so the package stage's cap check
                # (which runs first) lets these inputs reach the hours gates.
                "orchestration": {"max_households": None},
                # No criteria-positive ACS person: the SSI take-up release
                # block lets the run through.
                "acs_local_ssi_disability": _staged_ssi_criteria(),
                **_dependent_income_summary(),
                "output": {"sha256": module._sha256(staging)},
                "engine_versions": _this_engine(module),
            }
        )
    )
    out_h5 = tmp_path / "out.h5"
    out_h5.write_bytes(b"artifact")
    artifact_sha = module._sha256(out_h5)
    gates = {
        "us_puma_ladder_gate": {"passed": True, "failures": []},
        # The general hours gate, bound to these bytes: the package stage
        # requires it before it reaches the ACS local-hours re-check.
        "hours_worked_signal": {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
        },
        "acs_local_take_up_signal": {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
        },
        "acs_local_immigration_signal": {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
        },
        "acs_local_work_disability_signal": {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
        },
        "acs_local_income_transfer_signal": {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
        },
        "acs_local_ssi_disability_signal": {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
        },
        "acs_local_ssi_medicaid_take_up_signal": {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
        },
        "acs_local_receipt_anchor_signal": {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
        },
        "acs_local_spm_unit_signal": {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
        },
        "acs_local_reviewed_fill_consumers": {
            "passed": True,
            "failures": [],
            "detail": {},
            "artifact_sha256": artifact_sha,
        },
        **_passing_esi_premium_gates(artifact_sha),
    }
    if hours_report is not None:
        gates["acs_local_hours_signal"] = hours_report
    evidence = {
        "calibration_summary.json": {
            "households": 1,
            "calibration_diagnostics": {
                "status": "failed",
                "expected_schema_version": 8,
                "error_code": "validation_error",
                "message": "test fixture",
            },
        },
        "gate_summary.json": {"gates": gates, "reviewed_limitations": []},
        "run_identity.json": {
            "staging_sha256": module._sha256(staging),
            "population_cells_dropped": [],
            "sampling": _FULL_RUNG,
            "engine_versions": _this_engine(module),
        },
        "spine_qa.json": {
            "plain_consumption": True,
            "artifact_sha256": artifact_sha,
            "per_spine": {},
        },
        "consumer_export.json": {
            "staging_sha256": module._sha256(staging),
            "code": _writer_code(module),
            "weights_solved_by": _STARTED_CODE,
        },
        "held_back_columns.json": {"total": 0},
        "reviewed_null_fills.json": {"columns_filled": 0, "fills": []},
        "materialize_rss.json": {
            "soi_mode": "state",
            "materialize_peak_rss_gb": 1.0,
            "hh_chunk": 1,
        },
        "consumer_reviewed_null_fills.json": {"columns_filled": 0, "fills": []},
    }
    for name, payload in evidence.items():
        (ckpt / name).write_text(json.dumps(payload))
    (tmp_path / "out.summary.json").write_text(json.dumps({"simulation_ready": True}))
    monkeypatch.setattr(
        module, "_load_calibrated_columns", lambda *_a, **_k: _plausible_hours_frame()
    )
    monkeypatch.setattr(
        module,
        "acs_local_hours_signal_gate",
        lambda frame, *, source_null_audit: GateResult(
            name="acs_local_hours_signal",
            passed=True,
            failures=(),
            details={"per_spine": {"acs_2024_1yr": {"rows": 1}}},
        ),
    )
    return module._parse_args(
        [
            "--stage",
            "package",
            "--staging-h5",
            str(staging),
            "--checkpoint-dir",
            str(ckpt),
            "--out-h5",
            str(out_h5),
            "--out",
            str(tmp_path / "release"),
            "--allow-dirty",
        ]
    )


@pytest.mark.parametrize(
    "hours_report",
    [None, {"passed": False, "failures": ["invented"]}, {"passed": "true"}],
    ids=["finalized-before-the-gate", "finalize-failed", "truthy-not-true"],
)
def test_package_requires_a_passing_hours_gate_in_the_finalize_report(
    tmp_path: Path, monkeypatch, hours_report
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module, tmp_path, monkeypatch, hours_report=hours_report
    )
    with pytest.raises(SystemExit, match="Re-run --stage finalize"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()


_PASSING_HOURS_REPORT = {"passed": True, "failures": [], "detail": {}}


def _record_qa_snap_reports(module, ckpt: Path) -> dict[str, dict]:
    """Write both QA SNAP reports and record them in spine_qa.json, as qa does."""

    reports = {
        name: {"schema_version": 1, "status": "available", "report": name}
        for name in module.QA_SNAP_REPORT_FILENAMES
    }
    spine_qa = json.loads((ckpt / "spine_qa.json").read_text())
    spine_qa["snap_reports"] = {
        name: module._write_qa_report(ckpt / name, report)
        for name, report in reports.items()
    }
    (ckpt / "spine_qa.json").write_text(json.dumps(spine_qa))
    return reports


def test_package_ships_the_qa_snap_reports_spine_qa_records(
    tmp_path: Path, monkeypatch
) -> None:
    """microcosm#1712 Part C: both reports ship beside spine_qa.json and are
    declared as diagnostics, under the national's artifact key for the
    composition report."""

    module = _load_tool_module()
    args = _package_evidence_args(
        module, tmp_path, monkeypatch, hours_report=_PASSING_HOURS_REPORT
    )
    reports = _record_qa_snap_reports(module, args.checkpoint_dir)

    release_dir = Path(module.do_package(args)["release_dir"])

    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    for name, report in reports.items():
        assert json.loads((release_dir / name).read_text()) == report
        entry = manifest["artifacts"][Path(name).stem]
        assert entry["kind"] == "diagnostics"
        assert entry["path"] == name
        assert entry["sha256"] == module._sha256(release_dir / name)
    assert "us_snap_caseload_composition_holdout" in manifest["artifacts"]


def test_package_without_recorded_qa_snap_reports_ships_none(
    tmp_path: Path, monkeypatch
) -> None:
    """A QA run from before the reports records none: the release ships
    without them, and a stray report file in the checkpoint is not shipped."""

    module = _load_tool_module()
    args = _package_evidence_args(
        module, tmp_path, monkeypatch, hours_report=_PASSING_HOURS_REPORT
    )
    module._write_qa_report(
        args.checkpoint_dir / module.QA_SNAP_COMPOSITION_FILENAME, {"stray": True}
    )

    release_dir = Path(module.do_package(args)["release_dir"])

    for name in module.QA_SNAP_REPORT_FILENAMES:
        assert not (release_dir / name).exists()


def test_package_refuses_a_qa_snap_report_changed_since_qa(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module, tmp_path, monkeypatch, hours_report=_PASSING_HOURS_REPORT
    )
    _record_qa_snap_reports(module, args.checkpoint_dir)
    changed = args.checkpoint_dir / module.QA_SNAP_STATE_FIT_FILENAME
    changed.write_text(changed.read_text().replace("available", "edited"))

    with pytest.raises(SystemExit, match="changed since --stage qa wrote it"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    changed.unlink()
    with pytest.raises(SystemExit, match="is missing or changed"):
        module.do_package(args)


def _with_person_columns(frame, **columns):
    from microcosm.frame import Frame

    return Frame(
        {
            **{entity: frame.table(entity) for entity in frame.entities},
            "person": frame.table("person").assign(**columns),
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )


def test_package_refuses_a_checkpoint_calibrated_from_stacked_staging(
    tmp_path: Path, monkeypatch
) -> None:
    """A historical checkpoint cannot reach a release through qa and finalize.

    Its run identity authenticates the old staging hash and its finalize
    report is green, but the calibrated rows still carry a donor SSTB draw on
    top of SEMP (#1380). The package stage grades those bytes and ships
    nothing.
    """

    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    stacked = _with_person_columns(
        _plausible_hours_frame(),
        sstb_self_employment_income_before_lsr=[0.0, 0.0, 5_000.0, *[0.0] * 5],
    )
    loaded = []

    def load_frame(path, *_a, **_k):
        loaded.append(Path(path))
        return stacked

    monkeypatch.setattr(module, "_load_calibrated_columns", load_frame)
    with pytest.raises(
        SystemExit, match="ACS self-employment identity failed: 1 ACS person row"
    ):
        module.do_package(args)
    assert loaded == [Path(args.out_h5)]
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


def test_package_binds_the_self_employment_gate_to_the_packaged_bytes(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    result = module.do_package(args)
    release_dir = Path(result["release_dir"])
    expected_sha = module._sha256(args.out_h5)
    for name in ("build_manifest.json", "gate_summary.json"):
        gate = json.loads((release_dir / name).read_text())["gates"][
            "acs_self_employment_identity"
        ]
        assert gate["passed"] is True
        assert gate["failures"] == []
        assert gate["artifact_sha256"] == expected_sha
        assert gate["checked_at_stage"] == "package"
        assert gate["detail"]["acs_person_rows"] == 8
        assert gate["detail"]["semp_reported_rows"] == 6
        assert gate["detail"]["mismatched_rows"] == 0


def test_package_binds_the_hours_gate_to_the_packaged_bytes(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    result = module.do_package(args)
    release_dir = Path(result["release_dir"])
    expected_sha = module._sha256(args.out_h5)
    for name in ("build_manifest.json", "gate_summary.json"):
        gate = json.loads((release_dir / name).read_text())["gates"][
            "acs_local_hours_signal"
        ]
        assert gate["passed"] is True
        assert gate["artifact_sha256"] == expected_sha
        assert gate["checked_at_stage"] == "package"
        assert gate["detail"] == {"per_spine": {"acs_2024_1yr": {"rows": 1}}}
    # The cap check that runs before the hours gates records what it passed.
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    assert build_manifest["staging_orchestration"]["max_households"] is None


def test_a_reduced_size_runs_resource_plan_records_its_sample_fraction(
    tmp_path: Path,
) -> None:
    """Tracker task 2.6 · 1: a run at a reduced size (--sample-fraction below
    1) says so in its resource plan, which its telemetry's first event
    carries, so the per-stage cost model keeps its figures apart from
    full-size runs'."""
    module = _load_tool_module()
    budget = module.host_resources.resource_budget(
        {}, total_memory_bytes=32 * 2**30, usable_cores=6
    )

    def options(fraction: float) -> SimpleNamespace:
        # A run that materializes draws at its own --sample-fraction.
        return SimpleNamespace(
            memory_budget=None,
            max_cores=None,
            hh_chunk=20_000,
            sample_fraction=fraction,
            stages=["materialize", "calibrate"],
            staging_h5=tmp_path / "staging.h5",
            staging_summary=None,
        )

    reduced = module._local_resource_plan(options(0.04), budget)
    assert reduced.get("sample") == {"fraction": 0.04, "households": None}
    assert reduced["batch_size"] == {"option": "--hh-chunk", "value": 20_000}
    assert "sample" not in module._local_resource_plan(options(1.0), budget)
    # main() sends this plan.
    tree = ast.parse(textwrap.dedent(inspect.getsource(module.main)))
    (assignment,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and [ast.unparse(target) for target in node.targets] == ["plan"]
    ]
    assert ast.unparse(assignment.value) == (
        "_local_resource_plan(args, host_resources.report_resource_budget(args))"
    )


@pytest.mark.parametrize(
    ("stages", "option_fraction", "checkpoint_sampling", "recorded"),
    [
        # A later stage works on the households materialize drew, whatever
        # its own --sample-fraction says.
        (
            ["calibrate"],
            1.0,
            {"sampled": True, "sample_fraction": 0.05, "households": 7_000},
            {"fraction": 0.05, "households": 7_000},
        ),
        (
            ["qa", "finalize"],
            0.05,
            {"sampled": False, "sample_fraction": 1.0, "households": 140_000},
            None,
        ),
        # A checkpoint from before development rungs is full-size.
        (["package"], 0.05, "no sampling block", None),
        # A run that materializes draws at its own fraction.
        (
            ["materialize", "calibrate"],
            0.05,
            {"sampled": False, "sample_fraction": 1.0, "households": 140_000},
            {"fraction": 0.05, "households": None},
        ),
        # No checkpoint yet: the stage refuses later; the plan reads the option.
        (["calibrate"], 0.05, None, {"fraction": 0.05, "households": None}),
    ],
)
def test_a_later_stage_records_the_sample_its_checkpoint_was_drawn_at(
    tmp_path: Path, stages, option_fraction, checkpoint_sampling, recorded
) -> None:
    """Tracker task 2.6 · 1 (review round 1): calibrate, qa, finalize and
    package work on the frame an earlier materialize drew, so their plan
    records the fraction in the checkpoint's run identity."""
    module = _load_tool_module()
    budget = module.host_resources.resource_budget(
        {}, total_memory_bytes=32 * 2**30, usable_cores=6
    )
    checkpoint = tmp_path / "checkpoints"
    checkpoint.mkdir()
    if checkpoint_sampling is not None:
        identity = {"staging_sha256": "a" * 64, "households": 140_000}
        if isinstance(checkpoint_sampling, dict):
            identity["sampling"] = {
                "rung": "f005",
                "sample_seed": 0,
                **checkpoint_sampling,
            }
        (checkpoint / "run_identity.json").write_text(json.dumps(identity))
    args = SimpleNamespace(
        memory_budget=None,
        max_cores=None,
        hh_chunk=20_000,
        sample_fraction=option_fraction,
        stages=stages,
        checkpoint_dir=checkpoint,
        staging_h5=tmp_path / "staging.h5",
        staging_summary=None,
    )
    plan = module._local_resource_plan(args, budget)
    assert plan.get("sample") == recorded


@pytest.mark.parametrize(
    ("summary", "named_by_option", "recorded"),
    [
        (
            {"orchestration": {"max_households": 2_000}},
            False,
            {"option": "staging --max-households", "households": 2_000},
        ),
        (
            {"orchestration": {"max_households": 2_000}},
            True,
            {"option": "staging --max-households", "households": 2_000},
        ),
        ({"orchestration": {"max_households": None}}, False, None),
        # A summary that records no cap, a missing summary and one that is
        # not JSON say nothing here; package refuses the first two.
        ({"orchestration": {}}, False, None),
        (None, False, None),
        ("not JSON", False, None),
    ],
)
def test_a_run_on_a_household_capped_staging_file_records_the_cap(
    tmp_path: Path, summary, named_by_option, recorded
) -> None:
    """Review round 3: materialize, calibrate, qa and finalize run on a
    staging file built with --max-households (only package refuses it), so
    the plan records the staging summary's cap, and the per-stage cost model
    leaves the run out (tracker task 2.6 · 1)."""
    module = _load_tool_module()
    budget = module.host_resources.resource_budget(
        {}, total_memory_bytes=32 * 2**30, usable_cores=6
    )
    staging = tmp_path / "staging.h5"
    summary_path = (
        tmp_path / "elsewhere.summary.json"
        if named_by_option
        else staging.with_suffix(".summary.json")
    )
    if isinstance(summary, dict):
        summary_path.write_text(json.dumps(summary))
    elif isinstance(summary, str):
        summary_path.write_text(summary)
    args = SimpleNamespace(
        memory_budget=None,
        max_cores=None,
        hh_chunk=20_000,
        sample_fraction=1.0,
        stages=["materialize", "calibrate", "qa", "finalize"],
        checkpoint_dir=tmp_path / "checkpoints",
        staging_h5=staging,
        staging_summary=summary_path if named_by_option else None,
    )
    plan = module._local_resource_plan(args, budget)
    assert plan.get("household_limit") == recorded


def test_the_package_stage_runs_the_release_contract_and_records_that_it_did(
    tmp_path: Path, monkeypatch, _release_contract_calls
) -> None:
    """The release contract's data checks (the local-area check results and
    stored inputs among them) run when the build is packaged, so upload checks
    only the files, their digests and the manifests of a build that records
    them."""
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )

    result = module.do_package(args)

    release_dir = Path(result["release_dir"])
    assert _release_contract_calls == [(release_dir, Path(result["artifact_root"]))]
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    assert build_manifest["build_checks"] == {
        "schema_version": 1,
        "build": result["build"],
        "command": "tools/build_us_acs_local_release.py",
        "overrides": [],
    }
    ledger = (release_dir / "sha256sums.txt").read_text().splitlines()
    digest = module._sha256(release_dir / "build_manifest.json")
    assert f"{digest}  build_manifest.json" in ledger


def test_us_local_package_records_each_part_s_own_digest(
    tmp_path: Path, monkeypatch
) -> None:
    """Tracker task 2.1 · 6: the build manifest's ``code`` names the build's
    full commit and, for the ``local`` part, the policy digest the part's
    own file records, which the release contract compares with
    ``check_results.json``."""
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )

    result = module.do_package(args)

    release_dir = Path(result["release_dir"])
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    part_file = json.loads(
        (Path(args.checkpoint_dir) / "check_results.json").read_text()
    )
    (local_part,) = part_file["parts"]
    assert local_part["part"] == "local"
    code = build_manifest["code"]
    assert code["git_commit"] == module._repo_code_identity(True)["commit"]
    assert len(code["git_commit"]) == 40
    assert code["check_parts"] == {"local": local_part["run"]["policy_sha256"]}
    assert code["git_commit"].startswith(build_manifest["build_sha"])


def test_package_writes_every_invocation_s_resource_plan_into_both_manifests(
    tmp_path: Path, monkeypatch
) -> None:
    """Tracker task 1.8 · 4: the package stage writes the plans each
    invocation of the build kept in the checkpoint directory, so a release
    says on what machines, and under what budget and threads, its heavy
    stages ran."""
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    entries = [
        {
            "stages": ["materialize", "calibrate"],
            "started_at": "2026-12-03T10:00:00+00:00",
            "telemetry_run_id": "route-a.local.materialize",
            "plan": {"schema_version": 1, "cores": 4},
        },
        {
            "stages": ["qa", "finalize", "package"],
            "started_at": "2026-12-03T12:00:00+00:00",
            "telemetry_run_id": "route-a.local.package",
            "plan": {"schema_version": 1, "cores": 2},
        },
    ]
    expected = {"schema_version": 1, "invocations": entries}
    (args.checkpoint_dir / "resource_plans.json").write_text(json.dumps(expected))
    result = module.do_package(args)
    release_dir = Path(result["release_dir"])
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert build_manifest.get("resource_plan") == expected
    # In the build-folder layout the release manifest's build details,
    # the plan among them, sit at its top level.
    assert release_manifest.get("resource_plan") == expected


def test_package_refuses_when_the_packaged_bytes_fail_the_hours_gate(
    tmp_path: Path, monkeypatch
) -> None:
    """A passing finalize entry does not stand in for the package-time re-check.

    The re-check runs on the calibrated H5 being packaged; if it fails, nothing
    ships: no manifest, no package result, no artifact at the release root.
    """
    from microcosm.build.gates import GateResult

    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    loaded = []

    def load_frame(path, *_a, **_k):
        loaded.append(Path(path))
        return _plausible_hours_frame()

    monkeypatch.setattr(module, "_load_calibrated_columns", load_frame)
    monkeypatch.setattr(
        module,
        "acs_local_hours_signal_gate",
        lambda frame, *, source_null_audit: GateResult(
            name="acs_local_hours_signal",
            passed=False,
            failures=("acs_2024_1yr: invented unresolved hours",),
        ),
    )
    with pytest.raises(
        SystemExit, match=r"\[us_local_hours_package\] acs_2024_1yr: invented"
    ):
        module.do_package(args)
    assert loaded == [Path(args.out_h5)]
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


_UNSET = object()


def _package_args_before_evidence(
    module, tmp_path: Path, *, max_households=_UNSET, soi_mode="state"
):
    """The package stage's inputs up to (not including) the qa/consumer evidence.

    ``max_households`` is what the staging summary records under
    ``orchestration``; the sentinel omits the block entirely. ``soi_mode`` is
    what ``materialize_rss.json`` records; the sentinel omits the file.
    """
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    # The gate outcomes the earlier stages saved (microcosm#1585 item 11).
    save_passing_local_check_results(ckpt)
    if soi_mode is not _UNSET:
        (ckpt / "materialize_rss.json").write_text(json.dumps({"soi_mode": soi_mode}))
    staging = tmp_path / "staging.h5"
    staging.write_bytes(b"staging")
    summary: dict = {
        "acs_local_ssi_disability": _staged_ssi_criteria(),
        **_dependent_income_summary(),
        "output": {"sha256": module._sha256(staging)},
        "engine_versions": _this_engine(module),
    }
    if max_households is not _UNSET:
        summary["orchestration"] = {
            "max_households": max_households,
            "n_estimators": 32,
            "max_targets_per_fit": 8,
        }
    (tmp_path / "staging.summary.json").write_text(json.dumps(summary))
    out_h5 = tmp_path / "out.h5"
    out_h5.write_bytes(b"artifact")
    (ckpt / "calibration_summary.json").write_text(
        json.dumps(
            {
                "households": 1,
                "calibration_diagnostics": {
                    "status": "failed",
                    "expected_schema_version": 8,
                    "error_code": "validation_error",
                    "message": "test fixture",
                },
            }
        )
    )
    (ckpt / "gate_summary.json").write_text(json.dumps({"gates": {}}))
    (ckpt / "run_identity.json").write_text(
        json.dumps(
            {
                "staging_sha256": module._sha256(staging),
                "population_cells_dropped": [],
                "sampling": _FULL_RUNG,
                "engine_versions": _this_engine(module),
            }
        )
    )
    (tmp_path / "out.summary.json").write_text(json.dumps({"simulation_ready": True}))
    return module._parse_args(
        [
            "--stage",
            "package",
            "--staging-h5",
            str(staging),
            "--checkpoint-dir",
            str(ckpt),
            "--out-h5",
            str(out_h5),
            "--out",
            str(tmp_path / "release"),
            "--allow-dirty",
        ]
    )


@pytest.mark.parametrize(
    ("max_households", "message"),
    [
        (5000, r"capped at 5000 ACS household"),
        (0, r"capped at 0 ACS household"),
        (_UNSET, r"does not record orchestration\.max_households"),
    ],
    ids=["capped", "capped-at-zero", "cap-not-recorded"],
)
def test_package_refuses_a_capped_or_unattested_staging_run(
    tmp_path: Path, max_households, message
) -> None:
    """A capped smoke passes every finalize gate (the donor spine keeps every
    ladder cell populated), so the cap itself must refuse packaging, before
    any release directory exists."""

    module = _load_tool_module()
    args = _package_args_before_evidence(
        module, tmp_path, max_households=max_households
    )
    with pytest.raises(SystemExit, match=message):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not (args.out / "releases").exists(), "a refused smoke leaves no release"


def test_package_checks_the_cap_before_reading_the_evidence(tmp_path: Path) -> None:
    """An uncapped summary reaches the evidence checks; the cap check is first."""

    module = _load_tool_module()
    args = _package_args_before_evidence(module, tmp_path, max_households=None)
    with pytest.raises(SystemExit, match="spine_qa.json is missing"):
        module.do_package(args)


def test_do_package_requires_qa_and_consumer_evidence(tmp_path: Path) -> None:
    """Absent evidence must refuse packaging, never read as vacuously green."""

    module = _load_tool_module()
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    staging = tmp_path / "staging.h5"
    staging.write_bytes(b"staging")
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "orchestration": {"max_households": None},
                "acs_local_ssi_disability": _staged_ssi_criteria(),
                **_dependent_income_summary(),
                "output": {"sha256": module._sha256(staging)},
                "engine_versions": _this_engine(module),
            }
        )
    )
    out_h5 = tmp_path / "out.h5"
    out_h5.write_bytes(b"artifact")
    (ckpt / "calibration_summary.json").write_text(
        json.dumps(
            {
                "households": 1,
                "calibration_diagnostics": {
                    "status": "failed",
                    "expected_schema_version": 8,
                    "error_code": "validation_error",
                    "message": "test fixture",
                },
            }
        )
    )
    (ckpt / "gate_summary.json").write_text(json.dumps({"gates": {}}))
    (ckpt / "materialize_rss.json").write_text(json.dumps({"soi_mode": "state"}))
    (ckpt / "run_identity.json").write_text(
        json.dumps(
            {
                "staging_sha256": module._sha256(staging),
                "population_cells_dropped": [],
                "sampling": _FULL_RUNG,
                "engine_versions": _this_engine(module),
            }
        )
    )
    args = module._parse_args(
        [
            "--stage",
            "package",
            "--staging-h5",
            str(staging),
            "--checkpoint-dir",
            str(ckpt),
            "--out-h5",
            str(out_h5),
            "--out",
            str(tmp_path / "release"),
            "--allow-dirty",
        ]
    )
    (tmp_path / "out.summary.json").write_text(json.dumps({"simulation_ready": True}))

    with pytest.raises(SystemExit, match="spine_qa.json is missing"):
        module.do_package(args)

    (ckpt / "spine_qa.json").write_text(
        json.dumps(
            {
                "plain_consumption": True,
                "artifact_sha256": module._sha256(out_h5),
                "per_spine": {},
            }
        )
    )
    with pytest.raises(SystemExit, match="consumer_export.json is missing"):
        module.do_package(args)


# ---------------------------------------------------------------------------
# SOI target surface: state (Build O contract) by default; the others opt-in
# ---------------------------------------------------------------------------


def _materialize_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--stage",
        "materialize",
        "--staging-h5",
        str(tmp_path / "staging.h5"),
        "--checkpoint-dir",
        str(tmp_path / "ckpt"),
        "--feed",
        str(tmp_path / "facts.jsonl"),
        *extra,
    ]


def test_soi_mode_defaults_to_state_and_the_other_modes_are_explicit_opt_ins(
    tmp_path: Path,
) -> None:
    """Max's ruling of 2026-09-22: the ACS local default is Build O's
    state-geography SOI contract; the other modes are reachable only by asking
    for them. There is no ``totals`` mode (microcosm#1994): it kept no SOI
    row."""

    module = _load_tool_module()
    assert module.SOI_MODES == ("state", "full", "state_cd", "state_county")
    assert module.DEFAULT_SOI_MODE == module.SOI_MODE_STATE == "state"
    assert module._parse_args(_materialize_argv(tmp_path)).soi_mode == "state"
    for mode in ("full", "state_cd"):
        assert (
            module._parse_args(_materialize_argv(tmp_path, "--soi-mode", mode)).soi_mode
            == mode
        )
    signature = inspect.signature(module.state_admin_specs)
    assert signature.parameters["soi_mode"].default == "state"
    for refused in ("ful", "totals"):
        with pytest.raises(SystemExit):
            module._parse_args(_materialize_argv(tmp_path, "--soi-mode", refused))


_HT2_BROAD = "irs_soi.historic_table_2.state_broad_totals.v1"
_HT2_AGI = "irs_soi.historic_table_2.state_agi_counts_and_amounts.v1"
_CD_FILE = "irs_soi.congressional_district_2022.all_returns.v1"


def _spec(
    role: str | None,
    *,
    state: bool = True,
    geography: str | None = "state",
    record_set: str | None = _HT2_BROAD,
) -> SimpleNamespace:
    metadata: dict[str, str] = {}
    if state:
        metadata["state_fips"] = "06"
    if role is not None:
        metadata["target_role"] = role
    if geography is not None:
        metadata["ledger_geography_level"] = geography
    if record_set is not None:
        metadata["ledger_layout_record_set_spec_id"] = record_set
    return SimpleNamespace(metadata=metadata)


def test_state_soi_surface_is_build_o_contract_by_record_set_and_geography() -> None:
    """``state`` keeps state-geography specs outside the district file, of any
    role (AGI-band rows included), and refuses to guess on missing metadata."""

    module = _load_tool_module()
    state = module.soi_surface_predicate("state")

    for role in ("soi_fiscal_distribution", "aca_ptc_returns", "aca_spending", None):
        assert state(_spec(role)), role
        assert state(_spec(role, record_set=_HT2_AGI)), role
    # The TY2023 congressional-district file is excluded even at state geography
    # (its <st>_total rows restate the Historic Table 2 totals a year later).
    assert not state(_spec("soi_fiscal_distribution", record_set=_CD_FILE))
    assert not state(_spec("aca_ptc_returns", record_set=_CD_FILE))
    # District geography is excluded even from Historic Table 2.
    assert not state(
        _spec("soi_fiscal_distribution", geography="congressional_district")
    )
    # No state_fips: never on the state surface.
    assert not state(_spec("soi_fiscal_distribution", state=False))
    # Missing either key: the mode cannot tell which contract the spec is in.
    assert not state(_spec("soi_fiscal_distribution", geography=None))
    assert not state(_spec("soi_fiscal_distribution", record_set=None))
    assert not state(_spec("soi_fiscal_distribution", record_set=""))


def test_full_soi_surface_keeps_every_role_but_no_row_without_a_state() -> None:
    module = _load_tool_module()
    full = module.soi_surface_predicate("full")

    for role in ("soi_fiscal_distribution", "aca_ptc_returns", "aca_spending", None):
        assert full(_spec(role)), role
        # The mode does not reach past the state surface.
        assert not full(_spec(role, state=False)), role


@pytest.mark.parametrize("soi_mode", ["ful", "totals"])
def test_unknown_soi_mode_is_refused_before_the_feed_is_read(
    tmp_path: Path, soi_mode: str
) -> None:
    """A typo, or the ``totals`` mode the tool no longer has (microcosm#1994),
    must never fall through to a surface (the old predicate treated every
    value other than ``full`` as ``totals``)."""

    module = _load_tool_module()
    missing_feed = tmp_path / "never-read.jsonl"
    for call in (
        lambda: module.soi_surface_predicate(soi_mode),
        lambda: module.state_admin_specs(missing_feed, ["soi"], soi_mode=soi_mode),
        lambda: module.release_refresh_recipe(soi_mode),
    ):
        with pytest.raises(ValueError, match="soi_mode must be one of"):
            call()


@pytest.mark.parametrize("soi_mode", ["state", "full"])
def test_release_refresh_recipe_reproduces_its_soi_mode(
    tmp_path: Path, soi_mode: str
) -> None:
    """The recipe names the mode, so re-running it cannot drift with the
    parser default."""

    module = _load_tool_module()
    recipe = shlex.split(module.release_refresh_recipe(soi_mode))
    assert recipe[:3] == ["uv", "run", "tools/build_us_acs_local_release.py"]
    assert recipe[recipe.index("--soi-mode") + 1] == soi_mode
    args = module._parse_args(recipe[3:])
    assert args.soi_mode == soi_mode
    assert args.stages == ["materialize", "calibrate", "qa", "finalize", "package"]


@pytest.mark.parametrize(
    ("recorded", "message"),
    [
        (_UNSET, r"records soi_mode=None"),
        ("bands", r"records soi_mode='bands'"),
    ],
    ids=["not-recorded", "unknown"],
)
def test_package_refuses_a_checkpoint_without_a_known_soi_mode(
    tmp_path: Path, recorded, message
) -> None:
    module = _load_tool_module()
    args = _package_args_before_evidence(
        module, tmp_path, max_households=None, soi_mode=recorded
    )
    with pytest.raises(SystemExit, match=message):
        module.do_package(args)
    assert not (args.out / "releases").exists(), "a refusal leaves no release"


@pytest.mark.parametrize("recorded", ["state", "full"])
def test_package_records_the_materialized_soi_mode_not_the_parser_default(
    tmp_path: Path, monkeypatch, recorded: str
) -> None:
    """The package invocation passes no ``--soi-mode`` (so the parser says
    ``state``); the manifest and recipe must carry what materialize used."""

    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    assert args.soi_mode == "state"
    (args.checkpoint_dir / "materialize_rss.json").write_text(
        json.dumps({"soi_mode": recorded, "hh_chunk": 1})
    )

    result = module.do_package(args)

    release_dir = Path(result["release_dir"])
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert build_manifest["materialize"]["soi_mode"] == recorded
    for manifest in (build_manifest, release_manifest):
        recipe = shlex.split(manifest["refresh_recipe"]["release"])
        assert recipe[recipe.index("--soi-mode") + 1] == recorded


def test_pinned_feed_soi_surfaces_match_their_contracts() -> None:
    """On the real feed: the default ``state`` surface is Build O/P's
    3,972-spec admin contract plus the 408 state AGI-band rows of
    microcosm#940 and, since the feed re-pin to Chronicle 13294b93
    (microcosm#1760), the Historic Table 2 state rows of charitable
    contributions and the QBI deduction (4,584 specs), the filer count's 51
    state rows (7 December 2026) and, since the SOI rows moved to tax year
    2023, 102 state rows of the split top band of taxable interest (4,737
    specs), less the 102 state premium tax credit rows that the CMS 2024 rows
    supersede since microcosm#1720 (4,635 specs), and the 51 state rows of
    the returns with itemized deductions (microcosm#1731; 4,686 specs), built
    only from the Historic Table 2 state tables at state geography; no mode
    keeps a state SOI premium tax credit row; ``full`` contains ``state``, and
    every SOI spec it keeps has the role ``soi_fiscal_distribution``. With the
    ``aca`` family (microcosm#1994) every mode also keeps the 51 state CMS 2024
    APTC recipient rows, and the ``snap`` family keeps the 51 state rows of the
    FNS average monthly SNAP persons since microcosm#1850 (4,788 specs in
    ``state``).

    The pinned consumer-facts feed is a 164 MB public aggregate export that
    no CI lane carries, so this runs only when ``MICROCOSM_US_CHRONICLE_FACTS``
    points at it (the convention of the #969 state-surface arm). Two registry
    compiles; about 3 GB peak RSS.
    """

    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip(
            "set MICROCOSM_US_CHRONICLE_FACTS to the pinned consumer-facts feed"
        )

    module = _load_tool_module()
    families = ["snap", "medicaid", "soi", module.ACA_FAMILY]
    state_registry, _ = module.state_admin_specs(feed, families)
    full_registry, _ = module.state_admin_specs(feed, families, soi_mode="full")
    state_specs = state_registry.specs
    full_by_name = {spec.name: spec for spec in full_registry.specs}

    # Build P's ACS local contract: 102 SNAP + 51 Medicaid + 3,819 SOI admin
    # specs (4,459 with the 487 population marginals); Build O's 4,461 plus the
    # Vermont under-$1 taxable-interest pair the compiler now excludes. The
    # TY2023 state AGI bands (#940: 51 states x 4 bands x 2 measures, same
    # record-set spec) add 408 SOI specs, the re-pin 204 broad state rows
    # (charitable and QBI, amount and returns, 51 states), and the filer
    # count's state rows 51 more (7 December 2026). The band package of tax
    # year 2023 splits the top band of taxable interest at $1 million: 102
    # state rows more (8 December 2026). Since microcosm#1720 the CMS 2024
    # rows supersede the 102 state premium tax credit rows (returns and
    # amounts), as in the national build (d3800); the aca family keeps the 51
    # state CMS 2024 APTC recipient rows (microcosm#1994). Since
    # microcosm#1850 the snap family also keeps the 51 state rows of the FNS
    # average monthly SNAP persons: 153 SNAP rows. The returns with itemized
    # deductions add their 51 state rows (microcosm#1731).
    families_count = {}
    for spec in state_specs:
        families_count[spec.family] = families_count.get(spec.family, 0) + 1
    assert families_count == {
        "usda_snap": 153,
        "cms_medicaid": 51,
        "irs_soi": 4533,
        "cms_aca": 51,
    }
    for registry in (state_registry, full_registry):
        aca = [spec for spec in registry.specs if spec.family == "cms_aca"]
        assert len(aca) == 51
        assert {spec.metadata["target_role"] for spec in aca} == {"aca_ptc_recipients"}
    soi = [spec for spec in state_specs if spec.family == "irs_soi"]
    ptc_measures = {"premium_tax_credit_returns", "premium_tax_credit_amount"}
    for registry in (state_registry, full_registry):
        assert not [
            spec.name
            for spec in registry.specs
            if spec.family == "irs_soi"
            and spec.metadata.get("source_measure_id") in ptc_measures
        ]
    record_sets = {}
    for spec in soi:
        key = spec.metadata["ledger_layout_record_set_spec_id"]
        record_sets[key] = record_sets.get(key, 0) + 1
    assert record_sets == {
        "irs_soi.historic_table_2.state_broad_totals.v1": 2601,
        "irs_soi.historic_table_2.state_agi_counts_and_amounts.v1": 1422,
        "irs_soi.historic_table_2.state_eitc.v1": 510,
    }
    assert {spec.metadata["ledger_geography_level"] for spec in soi} == {"state"}
    assert {spec.name for spec in state_specs} <= set(full_by_name)
    # The compiler deferred the district file's SALT and premium-tax-credit
    # measures (they read the right IRS column since the re-pin, and would be
    # new district targets), and since microcosm#1720 the CMS 2024 rows
    # supersede the 51 states' Historic Table 2 premium-tax-credit rows,
    # returns and amounts. So every SOI spec that `full` keeps has the role
    # soi_fiscal_distribution, and its other specs are the SNAP, Medicaid and
    # CMS 2024 APTC recipient rows (microcosm#1994). `full` nests its district
    # rows in the Historic Table 2 state row, as `state_cd` does: 25,469 SOI
    # specs before ten district measures, SALT's among them, left the deferred
    # register (microcosm#1731), 29,759 after, 32,333 since the district
    # file's AGI classes from $100,000 up nest in the state bands (2,574
    # district rows, microcosm#1731), and 32,813 since the returns with
    # itemized deductions bind (51 state rows and 429 district rows,
    # microcosm#1731).
    full_soi = [spec for spec in full_registry.specs if spec.family == "irs_soi"]
    assert len(full_soi) == 32_813
    assert {spec.metadata.get("target_role") for spec in full_soi} == {
        "soi_fiscal_distribution"
    }
    assert len(full_registry.specs) - len(full_soi) == 153 + 51 + 51


def _aca_spec(name, role, state, value, *, level="state", groupby="state"):
    return SimpleNamespace(
        name=name,
        value=value,
        metadata={
            "ledger_geography_level": level,
            "ledger_layout_groupby_dimension": groupby,
            "state_fips": state,
            "target_role": role,
        },
    )


def test_aca_take_up_targets_read_the_state_tables_of_the_compiled_registry(
    monkeypatch,
) -> None:
    """microcosm#1720: the ACA tables come from the registry materialize
    already compiled for SSI and Medicaid, read as the fiscal lane reads
    them; district rows and other roles stay out, and so do the SOI premium
    tax credit rows, which the donor's stage no longer reads (#1905)."""

    module = _load_tool_module()
    monkeypatch.setattr(
        module,
        "_compiled_fiscal_registry",
        lambda feed: pytest.fail("the ACA targets compiled the feed again"),
    )
    specs = [
        _aca_spec("cms.aptc.ca", "aca_ptc_recipients", "6", 1_500_000.0),
        _aca_spec("cms.aptc.de", "aca_ptc_recipients", "10", 30_000.0),
        _aca_spec("cms.bronze.ca", "aca_bronze_aptc_consumers", "6", 400_000.0),
        _aca_spec("soi.returns.ca", "aca_ptc_returns", "6", 600_000.0),
        _aca_spec("soi.amount.ca", "aca_spending", "6", 4.0e9),
        # A district file's state total and a district row stay out.
        _aca_spec(
            "cms.cd.ca_total",
            "aca_ptc_recipients",
            "6",
            1_490_000.0,
            groupby="irs_soi.congressional_district",
        ),
        _aca_spec("cms.cd.ca01", "aca_ptc_recipients", "6", 9_000.0, level="cd"),
        _aca_spec("cms.enrollment.ca", "aca_enrollment", "6", 1_800_000.0),
    ]
    compiled = (SimpleNamespace(specs=specs), [])

    targets = module.acs_local_aca_take_up_targets("facts.jsonl", compiled=compiled)

    tables = targets["target_tables"]
    assert sorted(tables) == [
        "cms_aca_aptc_recipients_by_state",
        "cms_aca_bronze_aptc_consumers_by_state",
    ]
    aptc = tables["cms_aca_aptc_recipients_by_state"]
    assert aptc["state_fips"].tolist() == ["06", "10"]
    assert aptc["target"].tolist() == [1_500_000.0, 30_000.0]
    bronze = tables["cms_aca_bronze_aptc_consumers_by_state"]
    assert bronze["source_record_id"].tolist() == ["cms.bronze.ca"]

    # Without the APTC-recipient table the stage has no rate to draw at; the
    # SOI rows do not stand in for it.
    with pytest.raises(SystemExit, match="microcosm#1720"):
        module.acs_local_aca_take_up_targets(
            "facts.jsonl", compiled=(SimpleNamespace(specs=specs[3:5]), [])
        )


def test_pinned_feed_aca_take_up_targets_read_the_cms_recipients_only() -> None:
    """On the real feed: the ACA stage reads the CMS APTC recipient table, 51
    states, and no other: no SOI table since microcosm#1905, and no bronze
    table, so the stage stops after the ratio's clip as the fiscal lane does
    (microcosm#1720). Since microcosm#1720 the CMS 2024 rows supersede the
    102 state SOI premium tax credit rows that R2's solve fitted before, and
    since microcosm#1994 the ``aca`` family has R2's ``state`` surface fit
    the stage's table, row for row and value for value, and no other ACA row.

    Feed-gated like the surface contract test above: two registry compiles.
    """

    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip(
            "set MICROCOSM_US_CHRONICLE_FACTS to the pinned consumer-facts feed"
        )

    module = _load_tool_module()
    tables = module.acs_local_aca_take_up_targets(feed)["target_tables"]
    assert sorted(tables) == ["cms_aca_aptc_recipients_by_state"]
    aptc = tables["cms_aca_aptc_recipients_by_state"]
    assert len(aptc) == 51
    assert aptc["state_fips"].is_unique
    registry, _ = module.state_admin_specs(feed, [module.ACA_FAMILY])
    surface_aca = [
        spec
        for spec in registry.specs
        if spec.family == "cms_aca"
        or str(spec.metadata.get("target_role", "")).startswith("aca_")
    ]
    assert [spec.name for spec in surface_aca] == list(aptc["source_record_id"])
    assert [spec.value for spec in surface_aca] == list(aptc["target"])


def _staging_frame_with_hours(weekly: list[float], last_week: list[float]):
    """A minimal US-schema staging frame carrying the two pool hours columns."""

    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

    n = len(weekly)
    ids = np.arange(1, n + 1)
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_tax_unit_id": ids,
            "person_spm_unit_id": ids,
            "person_family_id": ids,
            "person_marital_unit_id": ids,
            "weekly_hours_worked_before_lsr": np.asarray(weekly, dtype=float),
            "hours_worked_last_week": np.asarray(last_week, dtype=float),
            "detailed_occupation_recode": np.where(np.asarray(weekly) > 0, 8, 53),
            "detailed_industry_recode": np.where(np.asarray(weekly) > 0, 13, 23),
            "major_industry_recode": np.where(np.asarray(weekly) > 0, 9, 15),
            "worked_last_year": np.asarray(weekly) > 0,
        }
    )
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": ids}),
        "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
        "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
        "family": pd.DataFrame({"family_id": ids}),
        "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {"household": Weights(np.ones(n, dtype=np.float64), WeightKind.DESIGN)},
    )


def _finalize_args(module, tmp_path: Path, *options: str):
    """Finalize's arguments, parsed by the tool, with ``options`` after the
    fixture's own."""

    staging = tmp_path / "staging.h5"
    staging.touch()
    (tmp_path / "staging.summary.json").write_text(
        json.dumps(
            {
                "reviewed_limitations": [],
                "reviewed_engine_input_nulls": [],
                # The current staging builder records its cap; an uncapped run
                # is what the package-stage tests built on this fixture need.
                "orchestration": {"max_households": None},
                # No criteria-positive ACS person, so the package stage's SSI
                # take-up release block lets these runs through.
                "acs_local_ssi_disability": _staged_ssi_criteria(),
                **_dependent_income_summary(),
                "output": {"sha256": module._sha256(staging)},
                "engine_versions": _this_engine(module),
            }
        )
    )
    # finalize hashes the calibrated H5 before loading it; tests that do not
    # load real bytes still need bytes to hash.
    (tmp_path / "out.h5").write_bytes(b"invented-finalize-artifact")
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir(exist_ok=True)
    # The check results materialize and calibrate saved, which finalize's
    # check run records with its own when it stops (microcosm#2172).
    save_passing_local_check_results(ckpt, ("materialize", "calibrate"))
    (ckpt / "calibration_summary.json").write_text(
        json.dumps(
            {
                "final_loss": 0.1,
                "initial_loss": 0.5,
                "mass_conserved_ratio": 1.0,
                "calibration_diagnostics": {
                    "status": "failed",
                    "expected_schema_version": 8,
                    "error_code": "validation_error",
                    "message": "test fixture",
                },
            }
        )
    )
    # Every checkpoint materialize writes records its SOI mode; package
    # refuses one that does not.
    (ckpt / "materialize_rss.json").write_text(json.dumps({"soi_mode": "state"}))
    # Both engine passes record their reviewed default fills, which the
    # reviewed-fill consumer gate grades (microcosm#1022); none applied here.
    for name in module.REVIEWED_FILL_MANIFESTS:
        (ckpt / name).write_text(json.dumps({"columns_filled": 0, "fills": []}))
    ladder = tmp_path / "ladder.npz"
    ladder.write_bytes(b"ladder-bytes")
    return module._parse_args(
        [
            "--stage",
            "finalize",
            "--staging-h5",
            str(staging),
            "--checkpoint-dir",
            str(ckpt),
            "--out-h5",
            str(tmp_path / "out.h5"),
            "--ladder",
            str(ladder),
            *options,
        ]
    )


def _stub_local_hours_gate(module, monkeypatch) -> None:
    """Make the ACS local-hours classification pass; its own tests cover it."""

    from microcosm.build.gates import GateResult

    monkeypatch.setattr(
        module,
        "acs_local_hours_signal_gate",
        lambda frame, *, source_null_audit: GateResult(
            name="acs_local_hours_signal", passed=True, failures=(), details={}
        ),
    )


def _stub_local_take_up_gate(module, monkeypatch, *, passed=True) -> None:
    """Make the ACS take-up classification pass (or fail); its tests cover it."""

    from microcosm.build.gates import GateResult

    monkeypatch.setattr(
        module,
        "acs_local_take_up_signal_gate",
        lambda frame, **_thresholds: GateResult(
            name="acs_local_take_up_signal",
            passed=passed,
            failures=() if passed else ("acs_2024_1yr: invented constant take-up",),
            details={},
        ),
    )


def _stub_local_immigration_gate(module, monkeypatch, *, passed=True) -> None:
    """Make the ACS immigration classification pass (or fail); its tests
    (test_us_acs_local_immigration.py) cover it."""

    from microcosm.build.gates import GateResult

    def gate(frame, *, time_period):
        # The release grades the cohort evidence at its own period.
        assert time_period == module.PERIOD
        return GateResult(
            name="acs_local_immigration_signal",
            passed=passed,
            failures=()
            if passed
            else ("acs_2024_1yr: ssn_card_type is constant 'CITIZEN'",),
            details={},
        )

    monkeypatch.setattr(module, "acs_local_immigration_signal_gate", gate)


def _stub_local_work_disability_gate(
    module, monkeypatch, *, passed=True, calls=None
) -> None:
    """Make the native ACS work/disability classification pass (or fail); its
    tests (test_us_acs_local_work_disability.py) cover it."""

    from microcosm.build.gates import GateResult

    def gate(frame, *, receipt, require_weeks_worked=True):
        if calls is not None:
            calls.append((receipt, require_weeks_worked))
        return GateResult(
            name="acs_local_work_disability_signal",
            passed=passed,
            failures=() if passed else ("acs_2024_1yr: is_disabled is constant False",),
            details={},
        )

    monkeypatch.setattr(module, "acs_local_work_disability_signal_gate", gate)


def _stub_local_income_gate(module, monkeypatch, *, passed=True) -> None:
    """Make the ACS local income transfer gate pass (or fail); its tests
    (test_us_acs_local_income.py) cover it."""

    from microcosm.build.gates import GateResult

    def gate(frame, *, receipt):
        return GateResult(
            name="acs_local_income_transfer_signal",
            passed=passed,
            failures=()
            if passed
            else ("acs_2024_1yr: child_support_received has 2 missing row(s).",),
            details={},
        )

    monkeypatch.setattr(module, "acs_local_income_transfer_signal_gate", gate)


def _stub_local_ssi_disability_gate(module, monkeypatch, *, passed=True) -> None:
    """Make the ACS local SSI disability gate pass (or fail); its tests
    (test_us_acs_local_ssi_disability.py) cover it."""

    from microcosm.build.gates import GateResult

    def gate(frame, *, receipt):
        return GateResult(
            name="acs_local_ssi_disability_signal",
            passed=passed,
            failures=()
            if passed
            else ("acs_2024_1yr: meets_ssi_disability_criteria has 2 missing row(s).",),
            details={},
        )

    monkeypatch.setattr(module, "acs_local_ssi_disability_signal_gate", gate)


def _stub_local_ssi_medicaid_take_up_gate(
    module, monkeypatch, *, passed=True, receipts=None
) -> None:
    """Make the ACS SSI/Medicaid take-up gate pass (or fail); its tests
    (test_us_acs_local_ssi_medicaid_take_up.py) cover it."""

    from microcosm.build.gates import GateResult

    def gate(frame, *, receipt, **_thresholds):
        if receipts is not None:
            receipts.append(receipt)
        return GateResult(
            name="acs_local_ssi_medicaid_take_up_signal",
            passed=passed,
            failures=()
            if passed
            else ("acs_2024_1yr: takes_up_ssi_if_eligible has 2 missing row(s).",),
            details={},
        )

    monkeypatch.setattr(module, "acs_local_ssi_medicaid_take_up_signal_gate", gate)


def _stub_local_receipt_anchor_gate(
    module, monkeypatch, *, passed=True, receipts=None
) -> None:
    """Make the ACS receipt-anchor gate pass (or fail); its tests
    (test_us_acs_local_receipt_anchors.py) cover it."""

    from microcosm.build.gates import GateResult

    def gate(frame, *, receipt):
        if receipts is not None:
            receipts.append(receipt)
        return GateResult(
            name="acs_local_receipt_anchor_signal",
            passed=passed,
            failures=()
            if passed
            else ("acs_2024_1yr: 2 SPM unit(s) report SNAP receipt",),
            details={},
        )

    monkeypatch.setattr(module, "acs_local_receipt_anchor_signal_gate", gate)


def _stub_local_spm_unit_gate(
    module, monkeypatch, *, passed=True, receipts=None
) -> None:
    """Make the ACS SPM-unit gate pass (or fail); its tests
    (test_us_acs_local_spm_units.py) cover it."""

    from microcosm.build.gates import GateResult

    def gate(frame, *, receipt):
        if receipts is not None:
            receipts.append(receipt)
        return GateResult(
            name="acs_local_spm_unit_signal",
            passed=passed,
            failures=()
            if passed
            else ("acs_2024_1yr: 3 adult roommate(s) share an SPM unit",),
            details={},
        )

    monkeypatch.setattr(module, "acs_local_spm_unit_signal_gate", gate)


def _patch_finalize_collaborators(
    module, monkeypatch, frame=None, *, identity=True, esi_premiums=True
):
    """Stub the ladder gate and composition; ``frame=None`` loads real bytes.

    ``esi_premiums=False`` leaves the real ESI premium gates in place.
    """

    import microcosm.build.us_runtime.puma_ladder as puma
    from microcosm.build.gates import GateResult

    monkeypatch.setattr(puma, "load_us_puma_ladder", lambda *a, **k: None)
    monkeypatch.setattr(
        puma,
        "us_puma_ladder_gate",
        lambda *a, **k: GateResult(
            name="us_puma_ladder", passed=True, failures=(), details={}
        ),
    )
    monkeypatch.setattr(module, "spine_composition", lambda *a, **k: {})
    _stub_local_hours_gate(module, monkeypatch)
    _stub_local_take_up_gate(module, monkeypatch)
    _stub_local_immigration_gate(module, monkeypatch)
    _stub_local_work_disability_gate(module, monkeypatch)
    _stub_local_income_gate(module, monkeypatch)
    _stub_local_ssi_disability_gate(module, monkeypatch)
    _stub_local_ssi_medicaid_take_up_gate(module, monkeypatch)
    _stub_local_receipt_anchor_gate(module, monkeypatch)
    _stub_local_spm_unit_gate(module, monkeypatch)
    if esi_premiums:
        _stub_esi_premium_gates(module, monkeypatch)
    if frame is not None:
        monkeypatch.setattr(module, "_load_calibrated_columns", lambda *a, **k: frame)
    if identity:
        monkeypatch.setattr(
            module,
            "_verify_run_identity",
            lambda a: {
                "ladder_sha256": module._sha256(a.ladder),
                "staging_sha256": module._sha256(a.staging_h5),
            },
        )


def _run_finalize(module, monkeypatch, args, frame=None, *, esi_premiums=True):
    _patch_finalize_collaborators(module, monkeypatch, frame, esi_premiums=esi_premiums)
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    report = (
        json.loads(args.gate_report.read_text()) if args.gate_report.exists() else None
    )
    return str(exc.value), report


def _write_frame_h5(path: Path, frame) -> None:
    """Write a staging frame as the tool's loader reads it (fixed format)."""

    from microcosm.frame import put_frame_table

    with pd.HDFStore(path, mode="w") as store:
        for entity in frame.entities:
            table = frame.table(entity).copy()
            if entity == "household":
                table["household_weight"] = frame.weights_for(entity).values
            put_frame_table(store, entity, table, preferred_format="fixed")


def _plausible_hours_frame():
    """The hours frame as ACS rows whose self-employment leaves split SEMP.

    The package stage grades the identity on the bytes it ships (#1380), so
    the frame the package tests load carries the spine tag, SEMP, ADJINC and
    the four self-employment leaves, all consistent.
    """

    from microcosm.frame import Frame

    frame = _staging_frame_with_hours(
        [40.0, 38.0, 20.0, 45.0, 0.0, 0.0, 0.0, 0.0],
        [40.0, 35.0, 22.0, 40.0, 0.0, 0.0, 0.0, 5.0],
    )
    semp = np.asarray([0.0, 0.0, 12_000.0, 0.0, 0.0, 0.0, np.nan, np.nan])
    adjinc = np.full(len(semp), 1_021_000.0)
    person = frame.table("person").assign(
        person_spine="acs_2024_1yr",
        SEMP=semp,
        ADJINC=adjinc,
        self_employment_income_before_lsr=np.nan_to_num(semp * adjinc / 1e6),
        sstb_self_employment_income_before_lsr=0.0,
        farm_operations_income=0.0,
        partnership_self_employment_net_earnings=0.0,
        # microcosm#1387: the line-32 leaves the gate also grades.
        partnership_income=0.0,
        s_corp_income=0.0,
        passive_partnership_s_corp_income=0.0,
        tax_unit_role_input="HEAD",
    )
    return Frame(
        {
            **{entity: frame.table(entity) for entity in frame.entities},
            "person": person,
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )


def test_do_finalize_hard_fails_on_constant_forty_hours(tmp_path, monkeypatch) -> None:
    # microcosm#765: an artifact whose usual weekly hours are the engine's
    # constant-40 default must block packaging via the finalize hard gate.
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    frame = _staging_frame_with_hours([40.0] * 8, [40.0] * 8)
    message, report = _run_finalize(module, monkeypatch, args, frame)
    assert "hours_worked_signal" in message
    assert report["gates"]["hours_worked_signal"]["passed"] is False


def test_do_finalize_hours_gate_passes_on_plausible_surface(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    weekly = [40.0, 38.0, 20.0, 45.0, 0.0, 0.0, 0.0, 0.0]
    last_week = [40.0, 35.0, 22.0, 40.0, 0.0, 0.0, 0.0, 5.0]
    frame = _staging_frame_with_hours(weekly, last_week)
    _message, report = _run_finalize(module, monkeypatch, args, frame)
    assert report["gates"]["hours_worked_signal"]["passed"] is True


def test_do_finalize_hard_fails_on_a_failed_take_up_gate(tmp_path, monkeypatch):
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    _stub_local_take_up_gate(module, monkeypatch, passed=False)
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    assert "acs_local_take_up_signal" in str(exc.value)
    report = json.loads(args.gate_report.read_text())
    gate = report["gates"]["acs_local_take_up_signal"]
    assert gate["passed"] is False
    assert gate["failures"] == ["acs_2024_1yr: invented constant take-up"]
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    summary = json.loads(args.out_summary.read_text())
    assert "acs_local_take_up_signal" in summary["simulation_readiness_blockers"]


def test_do_finalize_take_up_gate_fails_on_default_filled_acs_rows(
    tmp_path, monkeypatch
):
    """The 2026-09-23 release signature: every ACS unit takes SNAP/TANF up."""

    module = _load_tool_module()
    real_gate = module.acs_local_take_up_signal_gate
    args = _finalize_args(module, tmp_path)
    frame = _take_up_gate_frame(
        spm_columns={
            "takes_up_snap_if_eligible": [True, True, True, False] + [True] * 4,
            "takes_up_tanf_if_eligible": [True, False, False, False] + [True] * 4,
        }
    )
    _patch_finalize_collaborators(module, monkeypatch, frame)
    monkeypatch.setattr(module, "acs_local_take_up_signal_gate", real_gate)
    with pytest.raises(SystemExit, match="acs_local_take_up_signal"):
        module.do_finalize(args)
    gate = json.loads(args.gate_report.read_text())["gates"]["acs_local_take_up_signal"]
    assert gate["passed"] is False
    assert all(failure.startswith("acs_2024_1yr:") for failure in gate["failures"])
    assert any(
        "takes_up_snap_if_eligible is constant" in failure
        for failure in gate["failures"]
    )


def _take_up_gate_frame(*, spm_columns=(), person_columns=()):
    """Four donor then four ACS single-person units carrying every column the
    real take-up gate reads, including the #1022 engine-free fills."""

    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.frame import Frame

    frame = _plausible_hours_frame()
    spines = ["asec_puf"] * 4 + ["acs_2024_1yr"] * 4
    housing = [True, False, False, False, True, False, False, False]
    spm_unit = frame.table("spm_unit").assign(
        **{
            spine_column("spm_unit"): spines,
            "takes_up_snap_if_eligible": [True, True, True, False] * 2,
            "takes_up_tanf_if_eligible": [True, False, False, False] * 2,
            "receives_snap": [True] + [False] * 7,
            "takes_up_housing_assistance_if_eligible": housing,
            "receives_housing_assistance": housing,
            **dict(spm_columns),
        }
    )
    person = frame.table("person").assign(
        **{
            spine_column("person"): spines,
            "age": [30.0, 70.0, 40.0, 10.0, 30.0, 70.0, 40.0, 10.0],
            "HINS3": [np.nan] * 4 + [2, 1, 2, 2],
            "is_snap_abawd_discretionary_exempt": [True, False, False, False] * 2,
            "takes_up_medicare_if_eligible": [False, True, False, False] * 2,
            # Varies on the donor spine (ungraded there); no one is aged 3-5.
            "takes_up_head_start_if_eligible": [False, False, False, True]
            + [False] * 4,
            **dict(person_columns),
        }
    )
    # microcosm#1675: the ACS tax units' EITC draw, inside the contract's
    # band; microcosm#1154: WIC decisions on both spines, which staging draws.
    tax_unit = frame.table("tax_unit").assign(
        **{
            spine_column("tax_unit"): spines,
            "takes_up_eitc": [True, False, True, True, True, True, True, False],
        }
    )
    person = person.assign(takes_up_wic_if_eligible=[False, False, False, True] * 2)
    household = frame.table("household").assign(
        **{
            spine_column("household"): spines,
            "TYPEHUGQ": [np.nan] * 4 + [1.0] * 4,
            "VEH": [np.nan] * 4 + [1.0, 0.0, 2.0, 1.0],
            # The ACS owned count keeps its reviewed default (#1064 review).
            "household_vehicles_owned": [1, 2, 0, 1, 0, 0, 0, 0],
        }
    )
    replaced = {
        "spm_unit": spm_unit,
        "person": person,
        "household": household,
        "tax_unit": tax_unit,
    }
    return Frame(
        {
            entity: replaced.get(entity, frame.table(entity))
            for entity in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )


def test_do_finalize_take_up_gate_fails_on_engine_default_medicare(
    tmp_path, monkeypatch
):
    """microcosm#1022: every ACS person enrolled in Medicare (the engine
    default) blocks simulation readiness through the real gate."""

    module = _load_tool_module()
    real_gate = module.acs_local_take_up_signal_gate
    args = _finalize_args(module, tmp_path)
    frame = _take_up_gate_frame(
        person_columns={
            "takes_up_medicare_if_eligible": [False, True, False, False] + [True] * 4
        }
    )
    _patch_finalize_collaborators(module, monkeypatch, frame)
    monkeypatch.setattr(module, "acs_local_take_up_signal_gate", real_gate)
    with pytest.raises(SystemExit, match="acs_local_take_up_signal"):
        module.do_finalize(args)
    gate = json.loads(args.gate_report.read_text())["gates"]["acs_local_take_up_signal"]
    assert gate["passed"] is False
    assert any(
        "acs_2024_1yr: takes_up_medicare_if_eligible is constant" in failure
        for failure in gate["failures"]
    )
    assert any(
        "takes_up_medicare_if_eligible differs from ACS HINS3 == 1 on 3" in failure
        for failure in gate["failures"]
    )
    assert not any(failure.startswith("asec_puf") for failure in gate["failures"])


def test_do_finalize_hard_fails_on_a_failed_immigration_gate(tmp_path, monkeypatch):
    """microcosm#1020: a failed immigration gate blocks simulation readiness
    and is recorded bound to the evaluated bytes, like the take-up gate."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    _stub_local_immigration_gate(module, monkeypatch, passed=False)
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    assert "acs_local_immigration_signal" in str(exc.value)
    report = json.loads(args.gate_report.read_text())
    gate = report["gates"]["acs_local_immigration_signal"]
    assert gate["passed"] is False
    assert gate["failures"] == ["acs_2024_1yr: ssn_card_type is constant 'CITIZEN'"]
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_ready"] is False
    assert "acs_local_immigration_signal" in summary["simulation_readiness_blockers"]


def test_do_finalize_immigration_gate_fails_on_default_filled_acs_rows(
    tmp_path, monkeypatch
):
    """The 2026-09-23 release signature: every ACS person a CITIZEN with a
    citizen SSN card, every entry clock the engine default 5."""

    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.frame import Frame

    module = _load_tool_module()
    real_gate = module.acs_local_immigration_signal_gate
    args = _finalize_args(module, tmp_path)
    frame = _plausible_hours_frame()
    ssn = ["CITIZEN", "CITIZEN", "OTHER_NON_CITIZEN", "NONE"] + ["CITIZEN"] * 4
    status = [
        "CITIZEN",
        "CITIZEN",
        "LEGAL_PERMANENT_RESIDENT",
        "UNDOCUMENTED",
    ] + ["CITIZEN"] * 4
    person = frame.table("person").assign(
        **{
            spine_column("person"): ["asec_puf"] * 4 + ["acs_2024_1yr"] * 4,
            "ssn_card_type": ssn,
            "immigration_status_str": status,
            "years_since_us_entry": [5.0] * 8,
            # Measured ACS citizenship: one ACS non-citizen the default fill
            # coded a citizen.
            "CIT": [np.nan] * 4 + [1, 1, 4, 5],
        }
    )
    frame = Frame(
        {
            entity: person if entity == "person" else frame.table(entity)
            for entity in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    _patch_finalize_collaborators(module, monkeypatch, frame)
    monkeypatch.setattr(module, "acs_local_immigration_signal_gate", real_gate)
    with pytest.raises(SystemExit, match="acs_local_immigration_signal"):
        module.do_finalize(args)
    gate = json.loads(args.gate_report.read_text())["gates"][
        "acs_local_immigration_signal"
    ]
    assert gate["passed"] is False
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    failures = gate["failures"]
    for column in ("ssn_card_type", "immigration_status_str"):
        assert f"acs_2024_1yr: {column} is constant 'CITIZEN'" in " ".join(failures)
    for spine in ("asec_puf", "acs_2024_1yr"):
        assert (
            f"{spine}: years_since_us_entry is the engine default 5 on every row."
            in failures
        )
    assert (
        "acs_2024_1yr: 1 person(s) are labelled against their measured CIT "
        "citizenship." in failures
    )
    # The donor spine's labels vary, so only its entry clock is refused.
    assert not any(
        failure.startswith("asec_puf:") and "years_since_us_entry" not in failure
        for failure in failures
    )


def test_do_finalize_hard_fails_on_a_failed_income_transfer_gate(tmp_path, monkeypatch):
    """microcosm#1022: a failed income transfer gate blocks simulation
    readiness and is recorded bound to the evaluated bytes."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    _stub_local_income_gate(module, monkeypatch, passed=False)
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    assert "acs_local_income_transfer_signal" in str(exc.value)
    report = json.loads(args.gate_report.read_text())
    gate = report["gates"]["acs_local_income_transfer_signal"]
    assert gate["passed"] is False
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_ready"] is False
    assert (
        "acs_local_income_transfer_signal" in summary["simulation_readiness_blockers"]
    )


@requires_pytables
@pytest.mark.parametrize("income_state", ["missing", "failed", "truthy", "stale"])
def test_package_requires_a_current_income_transfer_gate(
    tmp_path, monkeypatch, income_state
):
    """microcosm#1022: a report finalized before the income transfer gate, or
    failing it, or bound to other bytes, cannot package."""

    module = _load_tool_module()
    args = _package_args_with_hours(
        module,
        tmp_path,
        monkeypatch,
        gate_state="passed",
        income_state=income_state,
    )
    with pytest.raises(SystemExit, match="acs_local_income_transfer_signal"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


def test_do_finalize_hard_fails_on_a_failed_ssi_disability_gate(tmp_path, monkeypatch):
    """microcosm#1022: a failed SSI disability gate blocks simulation
    readiness and is recorded bound to the evaluated bytes."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    _stub_local_ssi_disability_gate(module, monkeypatch, passed=False)
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    assert "acs_local_ssi_disability_signal" in str(exc.value)
    report = json.loads(args.gate_report.read_text())
    gate = report["gates"]["acs_local_ssi_disability_signal"]
    assert gate["passed"] is False
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_ready"] is False
    assert "acs_local_ssi_disability_signal" in summary["simulation_readiness_blockers"]


@requires_pytables
@pytest.mark.parametrize(
    "ssi_disability_state", ["missing", "failed", "truthy", "stale"]
)
def test_package_requires_a_current_ssi_disability_gate(
    tmp_path, monkeypatch, ssi_disability_state
):
    """microcosm#1022: a report finalized before the SSI disability gate, or
    failing it, or bound to other bytes, cannot package."""

    module = _load_tool_module()
    args = _package_args_with_hours(
        module,
        tmp_path,
        monkeypatch,
        gate_state="passed",
        ssi_disability_state=ssi_disability_state,
    )
    with pytest.raises(SystemExit, match="acs_local_ssi_disability_signal"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


def test_do_finalize_hard_fails_on_a_failed_ssi_medicaid_take_up_gate(
    tmp_path, monkeypatch
):
    """microcosm#1022: a failed SSI/Medicaid take-up gate, graded against the
    materialize receipt in the run identity, blocks simulation readiness and
    is recorded bound to the evaluated bytes."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    receipts: list = []
    _stub_local_ssi_medicaid_take_up_gate(
        module, monkeypatch, passed=False, receipts=receipts
    )
    recorded = {"issue": "microcosm#1022", "marker": "run identity"}
    monkeypatch.setattr(
        module,
        "_verify_run_identity",
        lambda a: {
            "ladder_sha256": module._sha256(a.ladder),
            "staging_sha256": module._sha256(a.staging_h5),
            "acs_local_ssi_medicaid_take_up": recorded,
        },
    )
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    assert "acs_local_ssi_medicaid_take_up_signal" in str(exc.value)
    assert receipts == [recorded]
    report = json.loads(args.gate_report.read_text())
    gate = report["gates"]["acs_local_ssi_medicaid_take_up_signal"]
    assert gate["passed"] is False
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_ready"] is False
    assert (
        "acs_local_ssi_medicaid_take_up_signal"
        in summary["simulation_readiness_blockers"]
    )


@requires_pytables
@pytest.mark.parametrize("ssi_medicaid_state", ["missing", "failed", "truthy", "stale"])
def test_package_requires_a_current_ssi_medicaid_take_up_gate(
    tmp_path, monkeypatch, ssi_medicaid_state
):
    """microcosm#1022: a report finalized before the SSI/Medicaid take-up
    gate, or failing it, or bound to other bytes, cannot package."""

    module = _load_tool_module()
    args = _package_args_with_hours(
        module,
        tmp_path,
        monkeypatch,
        gate_state="passed",
        ssi_medicaid_state=ssi_medicaid_state,
    )
    with pytest.raises(SystemExit, match="acs_local_ssi_medicaid_take_up_signal"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


def test_do_finalize_hard_fails_on_a_failed_receipt_anchor_gate(tmp_path, monkeypatch):
    """microcosm#1022: a failed receipt-anchor gate, graded against the
    staging receipt, blocks simulation readiness and is recorded bound to the
    evaluated bytes."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    summary_path = tmp_path / "staging.summary.json"
    staging_summary = json.loads(summary_path.read_text())
    staging_summary["acs_local_receipt_anchors"] = _receipt_anchor_receipt()
    summary_path.write_text(json.dumps(staging_summary))
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    receipts: list = []
    _stub_local_receipt_anchor_gate(
        module, monkeypatch, passed=False, receipts=receipts
    )
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    assert "acs_local_receipt_anchor_signal" in str(exc.value)
    assert receipts == [_receipt_anchor_receipt()]
    report = json.loads(args.gate_report.read_text())
    gate = report["gates"]["acs_local_receipt_anchor_signal"]
    assert gate["passed"] is False
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_ready"] is False
    assert "acs_local_receipt_anchor_signal" in summary["simulation_readiness_blockers"]


@requires_pytables
@pytest.mark.parametrize(
    "receipt_anchor_state", ["missing", "failed", "truthy", "stale"]
)
def test_package_requires_a_current_receipt_anchor_gate(
    tmp_path, monkeypatch, receipt_anchor_state
):
    """microcosm#1022: a report finalized before the receipt-anchor gate, or
    failing it, or bound to other bytes, cannot package."""

    module = _load_tool_module()
    args = _package_args_with_hours(
        module,
        tmp_path,
        monkeypatch,
        gate_state="passed",
        receipt_anchor_state=receipt_anchor_state,
    )
    with pytest.raises(SystemExit, match="acs_local_receipt_anchor_signal"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


def test_do_finalize_hard_fails_on_a_failed_spm_unit_gate(tmp_path, monkeypatch):
    """microcosm#1023: a failed SPM-unit gate, graded against the staging
    receipt, blocks simulation readiness and is recorded bound to the
    evaluated bytes."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    summary_path = tmp_path / "staging.summary.json"
    staging_summary = json.loads(summary_path.read_text())
    staging_summary["acs_local_spm_units"] = _spm_unit_receipt()
    summary_path.write_text(json.dumps(staging_summary))
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    receipts: list = []
    _stub_local_spm_unit_gate(module, monkeypatch, passed=False, receipts=receipts)
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    assert "acs_local_spm_unit_signal" in str(exc.value)
    assert receipts == [_spm_unit_receipt()]
    report = json.loads(args.gate_report.read_text())
    gate = report["gates"]["acs_local_spm_unit_signal"]
    assert gate["passed"] is False
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_ready"] is False
    assert "acs_local_spm_unit_signal" in summary["simulation_readiness_blockers"]


@requires_pytables
@pytest.mark.parametrize("spm_unit_state", ["missing", "failed", "truthy", "stale"])
def test_package_requires_a_current_spm_unit_gate(
    tmp_path, monkeypatch, spm_unit_state
):
    """microcosm#1023: a report finalized before the SPM-unit gate, or
    failing it, or bound to other bytes, cannot package."""

    module = _load_tool_module()
    args = _package_args_with_hours(
        module,
        tmp_path,
        monkeypatch,
        gate_state="passed",
        spm_unit_state=spm_unit_state,
    )
    with pytest.raises(SystemExit, match="acs_local_spm_unit_signal"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


def _block_evidence_args(module, tmp_path, monkeypatch, *, acs_true_rows: int):
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    path = tmp_path / "staging.summary.json"
    summary = json.loads(path.read_text())
    summary["acs_local_ssi_disability"] = _staged_ssi_criteria(acs_true_rows)
    path.write_text(json.dumps(summary))
    return args


def test_package_blocks_criteria_positive_acs_rows_without_ssi_take_up(
    tmp_path, monkeypatch
):
    """microcosm#1022 (review of #1058): the criteria stage makes ACS persons
    SSI-eligible, and universal take-up would pay every one of them."""

    module = _load_tool_module()
    args = _block_evidence_args(module, tmp_path, monkeypatch, acs_true_rows=12)
    with pytest.raises(SystemExit) as exc:
        module.do_package(args)
    message = str(exc.value)
    assert "12 ACS person(s) meet meets_ssi_disability_criteria" in message
    assert "no SSI take-up handling" in message
    assert "microcosm#1022" in message
    assert "PR #1060" in message
    assert not (args.out / "releases").exists(), "a blocked release leaves nothing"


def test_package_records_the_ssi_take_up_block_when_no_acs_row_is_positive(
    tmp_path, monkeypatch
):
    module = _load_tool_module()
    args = _block_evidence_args(module, tmp_path, monkeypatch, acs_true_rows=0)
    result = module.do_package(args)
    manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    assert manifest["ssi_take_up_release_block"] == {
        "criteria_positive_acs_rows": 0,
        "filled_true_rows": 0,
        "take_up_handling": None,
    }


def test_recorded_ssi_take_up_handling_lifts_the_block(tmp_path, monkeypatch):
    module = _load_tool_module()
    handling = {"stage": "invented_ssi_take_up"}
    monkeypatch.setattr(
        module,
        "_recorded_ssi_take_up_handling",
        # The reader takes the step's --checks mode as a keyword.
        lambda identity, ckpt, **keywords: handling,
    )
    block = module._require_ssi_take_up_handling(
        {"acs_local_ssi_disability": _staged_ssi_criteria(12)}, {}, tmp_path
    )
    assert block == {
        "criteria_positive_acs_rows": 12,
        "filled_true_rows": 12,
        "take_up_handling": handling,
    }


def _with_recorded_ssi_medicaid_take_up(module, args, **overrides) -> dict:
    """Record a current SSI/Medicaid take-up receipt in the run identity."""

    path = args.checkpoint_dir / "run_identity.json"
    identity = json.loads(path.read_text())
    receipt = _ssi_medicaid_receipt(module, args.checkpoint_dir, **overrides)
    identity["acs_local_ssi_medicaid_take_up"] = receipt
    path.write_text(json.dumps(identity))
    return receipt


def test_the_ssi_medicaid_take_up_receipt_lifts_the_ssi_take_up_block(
    tmp_path, monkeypatch
):
    """microcosm#1022: with ACS SSI take-up assigned, criteria-positive ACS
    persons may ship; the manifest names the handling that let them."""

    module = _load_tool_module()
    args = _block_evidence_args(module, tmp_path, monkeypatch, acs_true_rows=12)
    receipt = _with_recorded_ssi_medicaid_take_up(module, args)

    result = module.do_package(args)

    manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    assert manifest["ssi_take_up_release_block"] == {
        "criteria_positive_acs_rows": 12,
        "filled_true_rows": 12,
        "take_up_handling": {
            "stage": "acs_local_ssi_medicaid_take_up",
            "issue": "microcosm#1022",
            "method": module.ACS_LOCAL_SSI_MEDICAID_TAKE_UP_METHOD,
            "assigned_sha256": receipt["assigned_sha256"],
            "assignment_file": receipt["assignment_file"],
            "finalize_gate": "acs_local_ssi_medicaid_take_up_signal",
        },
    }


@pytest.mark.parametrize("edit", ["failed", "changed-file"])
def test_an_invalid_ssi_medicaid_take_up_receipt_does_not_lift_the_block(
    tmp_path, monkeypatch, edit
):
    module = _load_tool_module()
    args = _block_evidence_args(module, tmp_path, monkeypatch, acs_true_rows=12)
    if edit == "failed":
        _with_recorded_ssi_medicaid_take_up(
            module, args, gate={"passed": False, "failures": ["x"]}
        )
        message = "records no passing ACS local SSI/Medicaid take-up"
    else:
        _with_recorded_ssi_medicaid_take_up(module, args)
        (args.checkpoint_dir / module.ACS_SSI_MEDICAID_TAKE_UP_FILENAME).write_bytes(
            b"edited after materialize"
        )
        message = "missing or changed since materialize"
    with pytest.raises(SystemExit, match=message):
        module.do_package(args)
    assert not (args.out / "releases").exists(), "a blocked release leaves nothing"


@pytest.mark.parametrize("mode", ["report", "skip"])
def test_a_failed_ssi_medicaid_take_up_verdict_lifts_the_block_under_report_or_skip(
    tmp_path, monkeypatch, mode
):
    """The assignment materialize recorded is the handling, whatever its
    verdict, when the run's checks are relaxed; the verdict ships as
    recorded."""

    module = _load_tool_module()
    args = _block_evidence_args(module, tmp_path, monkeypatch, acs_true_rows=12)
    receipt = _with_recorded_ssi_medicaid_take_up(
        module, args, gate={"passed": False, "failures": ["x"]}
    )
    args.checks = mode

    result = module.do_package(args)

    manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    handling = manifest["ssi_take_up_release_block"]["take_up_handling"]
    assert handling["assigned_sha256"] == receipt["assigned_sha256"]


@pytest.mark.parametrize(
    "receipt",
    [
        None,
        _ssi_disability_receipt(),
        _ssi_disability_receipt(outcome=None),
        _ssi_disability_receipt(outcome={"acs_true_rows": "12"}),
        _ssi_disability_receipt(outcome={"acs_true_rows": True}),
        _ssi_disability_receipt(outcome={"acs_true_rows": -1}),
    ],
    ids=["no-receipt", "no-outcome", "null-outcome", "string", "bool", "negative"],
)
def test_ssi_take_up_block_refuses_a_summary_without_the_criteria_count(
    tmp_path, receipt
):
    module = _load_tool_module()
    with pytest.raises(SystemExit, match=r"outcome\.acs_true_rows"):
        module._require_ssi_take_up_handling(
            {"acs_local_ssi_disability": receipt}, {}, tmp_path
        )


def test_do_finalize_hard_fails_on_a_failed_work_disability_gate(tmp_path, monkeypatch):
    """microcosm#1021: a failed work/disability gate blocks simulation
    readiness and is recorded bound to the evaluated bytes."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    _stub_local_work_disability_gate(module, monkeypatch, passed=False)
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    assert "acs_local_work_disability_signal" in str(exc.value)
    report = json.loads(args.gate_report.read_text())
    gate = report["gates"]["acs_local_work_disability_signal"]
    assert gate["passed"] is False
    assert gate["failures"] == ["acs_2024_1yr: is_disabled is constant False"]
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_ready"] is False
    assert (
        "acs_local_work_disability_signal" in summary["simulation_readiness_blockers"]
    )
    assert (
        "acs_local_work_disability_signal"
        in (report["gates"]["input_coverage"]["note"])
    )


def test_do_finalize_grades_the_staging_receipt_without_weeks(tmp_path, monkeypatch):
    """Finalize hands the gate the staging receipt and skips weeks_worked,
    which the consumer export holds back until policyengine-us#9660."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    summary_path = tmp_path / "staging.summary.json"
    staging = json.loads(summary_path.read_text())
    receipt = _work_disability_receipt()
    summary_path.write_text(
        json.dumps({**staging, "acs_local_work_disability": receipt})
    )
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    calls: list = []
    _stub_local_work_disability_gate(module, monkeypatch, calls=calls)
    with pytest.raises(SystemExit):  # consumer_ready: no export in this fixture
        module.do_finalize(args)
    assert calls == [(receipt, False)]
    gate = json.loads(args.gate_report.read_text())["gates"][
        "acs_local_work_disability_signal"
    ]
    assert gate["passed"] is True


def test_do_finalize_work_disability_gate_fails_on_imputed_acs_flags(
    tmp_path, monkeypatch
):
    """The pre-#1021 signature on the packaged bytes: ACS flags that are not
    the native difficulty items (here the engine default False on every ACS
    row) and a staging summary with no native receipt."""

    from microcosm.build.us_runtime.base_pool import spine_column
    from microcosm.frame import Frame

    module = _load_tool_module()
    real_gate = module.acs_local_work_disability_signal_gate
    args = _finalize_args(module, tmp_path)
    frame = _plausible_hours_frame()
    blank = [np.nan] * 4
    person = frame.table("person").assign(
        **{
            spine_column("person"): ["asec_puf"] * 4 + ["acs_2024_1yr"] * 4,
            "is_disabled": [False, True, False, True] + [False] * 4,
            "is_blind": [False, False, True, False] + [False] * 4,
            "AGEP": blank + [40, 30, 50, 8],
            "SSIP": blank + [0.0, 0.0, 0.0, np.nan],
            "DEAR": blank + [2, 1, 2, 2],
            "DEYE": blank + [2, 2, 1, 2],
            "DREM": blank + [2, 2, 2, 2],
            "DPHY": blank + [2, 2, 2, 2],
            "DDRS": blank + [2, 2, 2, 2],
            "DOUT": blank + [2, 2, 2, np.nan],
        }
    )
    frame = Frame(
        {
            entity: person if entity == "person" else frame.table(entity)
            for entity in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    _patch_finalize_collaborators(module, monkeypatch, frame)
    monkeypatch.setattr(module, "acs_local_work_disability_signal_gate", real_gate)
    with pytest.raises(SystemExit, match="acs_local_work_disability_signal"):
        module.do_finalize(args)
    gate = json.loads(args.gate_report.read_text())["gates"][
        "acs_local_work_disability_signal"
    ]
    assert gate["passed"] is False
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    failures = gate["failures"]
    for column in ("is_disabled", "is_blind"):
        assert (
            f"acs_2024_1yr: {column} is constant False; a spine with no variation "
            "carries no disability signal."
        ) in failures
    assert (
        "acs_2024_1yr: 2 person(s) carry a is_disabled that differs from their "
        "native ACS items; the ACS value must be measured, not imputed."
    ) in failures
    assert any("No acs_local_work_disability staging receipt" in f for f in failures)
    # weeks_worked is not graded at finalize, and the donor flags vary.
    assert not any("weeks_worked" in failure for failure in failures)
    assert not any(failure.startswith("asec_puf:") for failure in failures)


@requires_pytables
def test_finalize_binds_the_hours_gate_to_the_calibrated_artifact_bytes(
    tmp_path, monkeypatch
) -> None:
    """The gate entry must carry the digest of the bytes it evaluated."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _write_frame_h5(args.out_h5, _plausible_hours_frame())
    hashed = []
    original_sha = module._sha256

    def recording_sha(path):
        result = original_sha(path)
        if Path(path) == args.out_h5:
            hashed.append(result)
        return result

    monkeypatch.setattr(module, "_sha256", recording_sha)
    loads = []
    real_load = module._load_calibrated_columns
    monkeypatch.setattr(
        module,
        "_load_calibrated_columns",
        lambda path, columns, *prefixes: (
            loads.append(len(hashed)),
            real_load(path, columns, *prefixes),
        )[1],
    )
    _message, report = _run_finalize(module, monkeypatch, args)
    gate = report["gates"]["hours_worked_signal"]
    assert gate["passed"] is True
    assert gate["artifact_sha256"] == original_sha(args.out_h5)
    # Hashed once before the frame was loaded, then re-checked after the gate.
    assert loads == [1]
    assert hashed == [gate["artifact_sha256"]] * 2


@requires_pytables
def test_finalize_refuses_artifact_changed_during_hours_validation(
    tmp_path, monkeypatch
) -> None:
    import microcosm.build.us_runtime.hours_worked as hours_worked

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _write_frame_h5(args.out_h5, _plausible_hours_frame())
    original_gate = hours_worked.us_hours_worked_signal_gate

    def changed_artifact(frame, **kwargs):
        result = original_gate(frame, **kwargs)
        args.out_h5.write_bytes(b"different-invented-artifact")
        return result

    monkeypatch.setattr(hours_worked, "us_hours_worked_signal_gate", changed_artifact)
    message, report = _run_finalize(module, monkeypatch, args)
    assert "changed during hours_worked_signal validation" in message
    assert report is None
    assert not args.out_summary.exists()


# ---------------------------------------------------------------------------
# Finalize's calibration and consumer-readiness decisions are entries (2.1 · 5)
# ---------------------------------------------------------------------------


def _with_qa_evidence(module, args) -> None:
    """QA and export evidence of the fixture's calibrated bytes, so finalize's
    consumer-readiness entry passes."""

    artifact_sha = module._sha256(args.out_h5)
    (args.checkpoint_dir / "spine_qa.json").write_text(
        json.dumps(
            {
                "plain_consumption": True,
                "artifact_sha256": artifact_sha,
                "per_spine": {},
            }
        )
    )
    (args.checkpoint_dir / "consumer_export.json").write_text(
        json.dumps(
            {
                "staging_sha256": artifact_sha,
                "code": _writer_code(module),
                "weights_solved_by": _STARTED_CODE,
            }
        )
    )


def _with_calibration_summary(args, **changes) -> None:
    path = args.checkpoint_dir / "calibration_summary.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))


def _local_outcomes(module, args, *, saved: bool = False) -> dict[str, dict]:
    """Each entry's outcome in the check results a stopped finalize wrote, or
    with ``saved``, in the stages a finalize that completed saved for package."""

    path = (
        module._local_step_check_results_path(args, "finalize")
        if saved
        else module._local_check_results_path(args)
    )
    document = json.loads(path.read_text())
    (part,) = document["parts"]
    return {
        outcome["entry"]: outcome
        for stage in part["stages"]
        for outcome in stage["outcomes"]
    }


#: Each case: the calibration summary's changes, whether QA evidence exists,
#: the gate report names finalize stops on, and a word of each failing entry's
#: line.
_FINALIZE_DECISION_CASES = {
    "loss_not_below_the_initial_loss": (
        {"final_loss": 0.6},
        True,
        ["calibration"],
        {"us_local_calibration": "initial loss"},
    ),
    "loss_not_below_the_cap": (
        {"final_loss": 0.4, "target_loss_cap": 0.3},
        True,
        ["calibration"],
        {"us_local_calibration": "cap"},
    ),
    "mass_not_conserved": (
        {"mass_conserved_ratio": 1.002},
        True,
        ["calibration"],
        {"us_local_calibration": "design weights' total"},
    ),
    "no_qa_evidence": (
        {},
        False,
        ["consumer_ready"],
        {"us_local_consumer_ready": "consumer_export.json"},
    ),
    "both": (
        {"final_loss": 0.6},
        False,
        ["calibration", "consumer_ready"],
        {
            "us_local_calibration": "initial loss",
            "us_local_consumer_ready": "spine_qa.json",
        },
    ),
}


@pytest.mark.parametrize("case", sorted(_FINALIZE_DECISION_CASES))
def test_finalize_decisions_are_entries(tmp_path, monkeypatch, case) -> None:
    """Finalize's calibration and consumer-readiness decisions are the entries
    ``us_local_calibration`` and ``us_local_consumer_ready`` (2.1 · 5). A
    build that fails one still stops at the end of finalize, after writing its
    summary and gate report, with the same last line, and its check results
    record the entry's failed, blocking outcome; the gate report records the
    same verdict."""

    changes, qa_evidence, stopped_on, lines = _FINALIZE_DECISION_CASES[case]
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _with_calibration_summary(args, **changes)
    if qa_evidence:
        _with_qa_evidence(module, args)
    message, report = _run_finalize(module, monkeypatch, args, _plausible_hours_frame())

    assert message.endswith(
        f"finalize: hard gate failure(s): {stopped_on} — see {args.gate_report}."
    )
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_readiness_blockers"] == stopped_on
    outcomes = _local_outcomes(module, args)
    for name, entry_id in (
        ("calibration", "us_local_calibration"),
        ("consumer_ready", "us_local_consumer_ready"),
    ):
        outcome = outcomes[entry_id]
        failed = entry_id in lines
        assert outcome["status"] == ("failed" if failed else "passed"), entry_id
        assert outcome["blocking"] is failed, entry_id
        assert report["gates"][name]["passed"] is not failed, entry_id
        if failed:
            assert any(lines[entry_id] in line for line in outcome["failures"]), (
                outcome["failures"]
            )
            assert f"[{entry_id}]" in message
        else:
            assert outcome["failures"] == []


@pytest.mark.parametrize("mode", ["report", "skip"])
@pytest.mark.parametrize("case", sorted(_FINALIZE_DECISION_CASES))
def test_finalize_decisions_stop_finalize_in_every_mode(
    tmp_path, monkeypatch, case, mode
) -> None:
    """Calibration and consumer readiness stop finalize under ``--checks
    report`` and ``skip`` too, as they did when finalize's own code decided
    them (2.1 · 4): making them entries changes no build's stop. A skipped
    run evaluates no entry, so finalize decides these two itself, and the
    gate report records its verdicts. Package refuses a summary that names
    either, in every mode."""

    changes, qa_evidence, stopped_on, lines = _FINALIZE_DECISION_CASES[case]
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path, "--checks", mode)
    _with_calibration_summary(args, **changes)
    if qa_evidence:
        _with_qa_evidence(module, args)
    message, report = _run_finalize(module, monkeypatch, args, _plausible_hours_frame())

    blockers = [*stopped_on, *(["checks_skipped"] if mode == "skip" else [])]
    assert message.endswith(
        f"finalize: hard gate failure(s): {blockers} — see {args.gate_report}."
    )
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_readiness_blockers"] == blockers
    for name, entry_id in (
        ("calibration", "us_local_calibration"),
        ("consumer_ready", "us_local_consumer_ready"),
    ):
        failed = entry_id in lines
        assert report["gates"][name]["passed"] is not failed, entry_id
        assert not module._blocker_a_relaxed_run_packages(name), name
        assert not module._blocker_a_relaxed_run_packages(entry_id), entry_id


def test_finalize_records_both_decisions_passed(tmp_path, monkeypatch) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _with_qa_evidence(module, args)
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    module.do_finalize(args)
    outcomes = _local_outcomes(module, args, saved=True)
    for entry_id in ("us_local_calibration", "us_local_consumer_ready"):
        assert outcomes[entry_id]["status"] == "passed", entry_id
    assert outcomes["us_local_calibration"]["details"]["mass_tolerance"] == 0.001


def test_the_calibration_check_defaults_to_the_entrys_mass_tolerance() -> None:
    """A direct call of the calibration check, with no entry to pass its
    parameters, uses the tolerance the entry declares."""
    from microcosm.build.country_spec import load_country_spec

    module = _load_tool_module()
    (entry,) = [
        entry
        for entry in load_country_spec("us").gates.gates
        if entry.id == "us_local_calibration"
    ]
    assert module.CALIBRATION_MASS_TOLERANCE == entry.parameters["mass_tolerance"]


# ---------------------------------------------------------------------------
# District ESS gate: report only
# ---------------------------------------------------------------------------

#: One district calibrated down to a fifth of its design ESS, one healthy.
_COLLAPSED_DISTRICT_ESS = (
    {"0601": 100.0, "0602": 80.0},
    {"0601": 20.0, "0602": 60.0},
)
_HEALTHY_DISTRICT_ESS = (
    {"0601": 100.0, "0602": 80.0},
    {"0601": 90.0, "0602": 60.0},
)


def _ess_origin(district_ess) -> dict:
    """A calibration summary's ``weight_origin`` carrying per-district ESS."""

    design, calibrated = district_ess
    return {
        "design": {"effective_sample_size_by_district": design},
        "calibrated": {"effective_sample_size_by_district": calibrated},
    }


def _with_district_ess(args, district_ess) -> None:
    """Record per-district ESS in the finalize fixture's calibration summary."""

    path = args.checkpoint_dir / "calibration_summary.json"
    summary = json.loads(path.read_text())
    summary["weight_origin"] = _ess_origin(district_ess)
    path.write_text(json.dumps(summary))


def _district_ess_limitation(report: dict) -> dict:
    [entry] = [
        item
        for item in report["reviewed_limitations"]
        if item["id"] == "district_effective_sample_size_gate"
    ]
    return entry


def test_finalize_records_a_collapsed_district_without_blocking_by_default(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _with_district_ess(args, _COLLAPSED_DISTRICT_ESS)
    # The fixture has no QA evidence, so finalize stops on consumer_ready
    # after writing its report.
    message, report = _run_finalize(module, monkeypatch, args, _plausible_hours_frame())
    assert module.DISTRICT_ESS_GATE not in message
    gate = report["gates"][module.DISTRICT_ESS_GATE]
    assert (gate["passed"], gate["report_only"], gate["criteria_met"]) == (
        True,
        True,
        False,
    )
    assert [row["district"] for row in gate["collapsed"]] == ["0601"]
    summary = json.loads(args.out_summary.read_text())
    assert module.DISTRICT_ESS_GATE not in summary["simulation_readiness_blockers"]
    entry = _district_ess_limitation(report)
    assert entry["n_collapsed"] == 1
    assert entry["calibration_blocker"] is False
    assert "report-only" in entry["reason"]
    assert summary["reviewed_limitations"] == report["reviewed_limitations"]


def test_the_comparison_reads_the_sizes_from_the_file_the_tool_writes(
    tmp_path, monkeypatch
) -> None:
    """The local-area reader of stored builds reads the district ESS entry's
    sizes from the check results file this tool writes, under the name the
    tool writes it: a build folder that holds the file gives the comparison
    the calibrated sizes by state and by district."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _with_calibration_summary(args, weight_origin=_ess_origin(_HEALTHY_DISTRICT_ESS))
    _run_finalize(module, monkeypatch, args, _plausible_hours_frame())
    written = module._local_check_results_path(args)
    folder = write_us_local_area_build(
        tmp_path / "builds",
        "candidate",
        us_local_area_rows(),
        local_check_results=False,
    )
    (folder / written.name).write_bytes(written.read_bytes())

    sizes, reason = stored_builds.read_area_effective_sample_size(
        stored_builds.load_build(folder, release=stored_builds.RELEASE)
    )

    assert reason is None
    assert sizes.by_level["congressional_district"] == _HEALTHY_DISTRICT_ESS[1]


def test_the_district_ess_entry_records_the_effective_sample_sizes(
    tmp_path, monkeypatch
) -> None:
    """The district ESS entry's details carry the effective sample sizes over
    all rows, by state and by district, at the design and the calibrated
    weights, which the comparison with the current build reads (2.1 · 5).
    gate_summary.json's entry stays as it was."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    origin = {
        weights: {
            "rows": 10,
            "effective_sample_size_rows": rows,
            "effective_sample_size_by_state": {"06": state},
            "effective_sample_size_by_district": dict(districts),
            "effective_sample_size_by_district_distribution": {"min": 1.0},
        }
        for weights, rows, state, districts in (
            ("design", 8.0, 7.0, _HEALTHY_DISTRICT_ESS[0]),
            ("calibrated", 6.0, 5.0, _HEALTHY_DISTRICT_ESS[1]),
        )
    }
    _with_calibration_summary(args, weight_origin=origin)
    _, report = _run_finalize(module, monkeypatch, args, _plausible_hours_frame())

    details = _local_outcomes(module, args)["us_local_district_ess_collapse"]["details"]
    assert details["effective_sample_size"] == {
        weights: {
            key: origin[weights][key]
            for key in (
                "effective_sample_size_rows",
                "effective_sample_size_by_state",
                "effective_sample_size_by_district",
            )
        }
        for weights in ("design", "calibrated")
    }
    assert "effective_sample_size" not in report["gates"][module.DISTRICT_ESS_GATE]


@requires_pytables
@pytest.mark.parametrize(
    ("district_ess", "criteria_met"),
    [(_COLLAPSED_DISTRICT_ESS, False), (_HEALTHY_DISTRICT_ESS, True)],
    ids=["collapse", "healthy"],
)
def test_the_district_ess_gate_ships_in_both_manifests(
    tmp_path, monkeypatch, district_ess, criteria_met
) -> None:
    """finalize -> package records the gate in gate_summary.json and the build
    manifest, its result in the release manifest's limitations, and the
    release contract accepts the gate either way."""

    from microcosm.data import contract

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _with_district_ess(args, district_ess)
    _write_frame_h5(args.out_h5, _plausible_hours_frame())
    artifact_sha = module._sha256(args.out_h5)
    evidence = {
        "run_identity.json": {
            "staging_sha256": module._sha256(args.staging_h5),
            "ladder_sha256": module._sha256(args.ladder),
            "population_cells_dropped": [],
            "sampling": _FULL_RUNG,
            "engine_versions": _this_engine(module),
        },
        "spine_qa.json": {
            "plain_consumption": True,
            "artifact_sha256": artifact_sha,
            "per_spine": {},
        },
        "consumer_export.json": {
            "staging_sha256": artifact_sha,
            "code": _writer_code(module),
            "weights_solved_by": _STARTED_CODE,
        },
        "consumer_reviewed_null_fills.json": {"columns_filled": 0, "fills": []},
    }
    for name, value in evidence.items():
        (args.checkpoint_dir / name).write_text(json.dumps(value))
    _patch_finalize_collaborators(module, monkeypatch, identity=False)
    module.do_finalize(args)

    args.out = tmp_path / "release"
    args.allow_dirty = True
    release_dir = Path(module.do_package(args)["release_dir"])
    gate_summary = json.loads((release_dir / "gate_summary.json").read_text())
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    shipped = gate_summary["gates"][module.DISTRICT_ESS_GATE]
    assert build_manifest["gates"][module.DISTRICT_ESS_GATE] == shipped
    assert (shipped["passed"], shipped["blocking"]) == (True, False)
    assert shipped["criteria_met"] is criteria_met
    entry = _district_ess_limitation(release_manifest)
    assert entry["criteria_met"] is criteria_met
    assert entry["calibration_blocker"] is False
    for manifest in (build_manifest, release_manifest):
        recipe = shlex.split(manifest["refresh_recipe"]["release"])
        assert "--district-ess-gate-blocking" not in recipe
    failures: list[str] = []
    contract._check_local_area_gates(gate_summary, failures)
    assert not [f for f in failures if module.DISTRICT_ESS_GATE in f], failures


@requires_pytables
def test_finalize_report_round_trips_into_package(tmp_path, monkeypatch) -> None:
    """A finalize-written report must satisfy the package stage's binding."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _write_frame_h5(args.out_h5, _plausible_hours_frame())
    artifact_sha = module._sha256(args.out_h5)
    evidence = {
        "run_identity.json": {
            "staging_sha256": module._sha256(args.staging_h5),
            "ladder_sha256": module._sha256(args.ladder),
            "population_cells_dropped": [],
            "sampling": _FULL_RUNG,
            "engine_versions": _this_engine(module),
        },
        "spine_qa.json": {
            "plain_consumption": True,
            "artifact_sha256": artifact_sha,
            "per_spine": {},
        },
        "consumer_export.json": {
            "staging_sha256": artifact_sha,
            "code": _writer_code(module),
            "weights_solved_by": _STARTED_CODE,
        },
        "consumer_reviewed_null_fills.json": {"columns_filled": 0, "fills": []},
    }
    for name, value in evidence.items():
        (args.checkpoint_dir / name).write_text(json.dumps(value))
    _patch_finalize_collaborators(module, monkeypatch, identity=False)
    module.do_finalize(args)
    report = json.loads(args.gate_report.read_text())
    assert report["gates"]["hours_worked_signal"]["artifact_sha256"] == artifact_sha
    assert json.loads(args.out_summary.read_text())["simulation_ready"] is True

    args.out = tmp_path / "release"
    args.allow_dirty = True
    result = module.do_package(args)
    shipped = json.loads(
        (Path(result["release_dir"]) / "gate_summary.json").read_text()
    )["gates"]["hours_worked_signal"]
    assert shipped["passed"] is True
    assert (
        shipped["artifact_sha256"]
        == result["root_artifact"]["sha256"]
        == module._sha256(Path(result["root_artifact"]["local_path"]))
        == artifact_sha
    )


def _refuse_failed_results_as_the_contract_does(monkeypatch) -> None:
    """The release contract's own refusal of a release whose
    ``gate_summary.json`` records a result that did not pass, in place of the
    passing stand-in."""

    from microcosm.data import contract

    def refusing_contract(release_dir, *, artifact_root=None):
        failures: list[str] = []
        gate_summary = json.loads((Path(release_dir) / "gate_summary.json").read_text())
        contract._check_local_area_gates(gate_summary, failures)
        if failures:
            raise contract.ReleaseContractError(Path(release_dir), failures)
        return []

    monkeypatch.setattr(contract, "validate_release_dir", refusing_contract)


_EARLIER_STEP_ENTRY = "us_local_snap_take_up_materialize"


@requires_pytables
@pytest.mark.parametrize("mode", ["enforce", "report"])
def test_finalize_names_a_check_an_earlier_step_recorded_as_failed(
    tmp_path, monkeypatch, mode
) -> None:
    """A check materialize recorded as failed under ``--checks report`` is one
    of finalize's blockers and a failed result in ``gate_summary.json``.

    ``report``: finalize writes a summary that is not simulation_ready and
    names the entry, and ends; package writes the release directory, which
    the release contract refuses, without the record of its checks or
    ``package_result.json``. ``enforce``: finalize stops on it.
    """

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path, "--checks", mode)
    save_passing_local_check_results(
        args.checkpoint_dir, ("materialize",), failing={_EARLIER_STEP_ENTRY}
    )
    _write_frame_h5(args.out_h5, _plausible_hours_frame())
    artifact_sha = module._sha256(args.out_h5)
    evidence = {
        "run_identity.json": {
            "staging_sha256": module._sha256(args.staging_h5),
            "ladder_sha256": module._sha256(args.ladder),
            "population_cells_dropped": [],
            "sampling": _FULL_RUNG,
            "engine_versions": _this_engine(module),
        },
        "spine_qa.json": {
            "plain_consumption": True,
            "artifact_sha256": artifact_sha,
            "per_spine": {},
        },
        "consumer_export.json": {
            "staging_sha256": artifact_sha,
            "code": _writer_code(module),
            "weights_solved_by": _STARTED_CODE,
        },
        "consumer_reviewed_null_fills.json": {"columns_filled": 0, "fills": []},
    }
    for name, value in evidence.items():
        (args.checkpoint_dir / name).write_text(json.dumps(value))
    _patch_finalize_collaborators(module, monkeypatch, identity=False)
    _refuse_failed_results_as_the_contract_does(monkeypatch)

    if mode == "enforce":
        with pytest.raises(SystemExit, match=_EARLIER_STEP_ENTRY):
            module.do_finalize(args)
    else:
        module.do_finalize(args)
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_ready"] is False
    assert summary["simulation_readiness_blockers"] == [_EARLIER_STEP_ENTRY]
    recorded = json.loads(args.gate_report.read_text())["gates"][_EARLIER_STEP_ENTRY]
    assert recorded["passed"] is False
    assert recorded["failures"]
    if mode == "enforce":
        # The check run stops on it, as it would at package, and writes the
        # part's results first.
        (part,) = json.loads(module._local_check_results_path(args).read_text())[
            "parts"
        ]
        assert (part["run"]["mode"], part["stopped_at"]) == (
            "enforce",
            "local.snap_take_up_materialize",
        )
        return

    args.out = tmp_path / "release"
    args.allow_dirty = True
    result = module.do_package(args)
    release_dir = Path(result["release_dir"])
    shipped = json.loads((release_dir / "gate_summary.json").read_text())["gates"]
    assert shipped[_EARLIER_STEP_ENTRY]["passed"] is False
    assert any(
        f"{_EARLIER_STEP_ENTRY!r} did not pass" in failure
        for failure in result["release_contract_failures"]
    )
    assert not (args.out / "package_result.json").exists()


@requires_pytables
def test_package_names_the_checks_of_a_step_whose_results_never_arrived(
    tmp_path, monkeypatch
) -> None:
    """Under ``--checks report`` a step whose saved check results are missing
    leaves its checks without evidence, which blocks a full build: package
    records each in ``gate_summary.json`` as a failed result, so the release
    contract refuses the release, and writes neither the record of its checks
    nor ``package_result.json``."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path, "--checks", "report")
    (
        args.checkpoint_dir / module.STEP_CHECK_RESULTS_DIRECTORY / "materialize.json"
    ).unlink()
    _write_frame_h5(args.out_h5, _plausible_hours_frame())
    artifact_sha = module._sha256(args.out_h5)
    evidence = {
        "run_identity.json": {
            "staging_sha256": module._sha256(args.staging_h5),
            "ladder_sha256": module._sha256(args.ladder),
            "population_cells_dropped": [],
            "sampling": _FULL_RUNG,
            "engine_versions": _this_engine(module),
        },
        "spine_qa.json": {
            "plain_consumption": True,
            "artifact_sha256": artifact_sha,
            "per_spine": {},
        },
        "consumer_export.json": {
            "staging_sha256": artifact_sha,
            "code": _writer_code(module),
            "weights_solved_by": _STARTED_CODE,
        },
        "consumer_reviewed_null_fills.json": {"columns_filled": 0, "fills": []},
    }
    for name, value in evidence.items():
        (args.checkpoint_dir / name).write_text(json.dumps(value))
    _patch_finalize_collaborators(module, monkeypatch, identity=False)
    _refuse_failed_results_as_the_contract_does(monkeypatch)
    module.do_finalize(args)

    args.out = tmp_path / "release"
    args.allow_dirty = True
    result = module.do_package(args)
    release_dir = Path(result["release_dir"])
    shipped = json.loads((release_dir / "gate_summary.json").read_text())["gates"]
    recorded = shipped[_EARLIER_STEP_ENTRY]
    assert recorded["passed"] is False
    assert any(
        "materialize step saved no check results" in line
        for line in recorded["failures"]
    )
    assert any(
        f"{_EARLIER_STEP_ENTRY!r} did not pass" in failure
        for failure in result["release_contract_failures"]
    )
    assert not (args.out / "package_result.json").exists()


@requires_pytables
@pytest.mark.parametrize("mode", ["enforce", "report", "skip"])
def test_each_checks_mode_through_finalize_and_package(
    tmp_path, monkeypatch, mode
) -> None:
    """``--checks`` on finalize and package, with the ESI premium anchor red.

    ``enforce``: finalize stops on it, as before the option, and package
    refuses the summary. ``report``: finalize records it in
    ``gate_summary.json``,
    writes a summary that is not simulation_ready and names it, and ends;
    package writes the release directory, which the release contract refuses,
    and ends without the record of its checks or ``package_result.json``.
    ``skip``: the same, with ``checks_skipped`` the summary's one blocker.
    """

    from microcosm.build.check_run import SKIPPED_CHECK_LINE
    from microcosm.data import build_checks

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path, "--checks", mode)
    _write_frame_h5(args.out_h5, _plausible_hours_frame())
    artifact_sha = module._sha256(args.out_h5)
    evidence = {
        "run_identity.json": {
            "staging_sha256": module._sha256(args.staging_h5),
            "ladder_sha256": module._sha256(args.ladder),
            "population_cells_dropped": [],
            "sampling": _FULL_RUNG,
            "engine_versions": _this_engine(module),
        },
        "spine_qa.json": {
            "plain_consumption": True,
            "artifact_sha256": artifact_sha,
            "per_spine": {},
        },
        "consumer_export.json": {
            "staging_sha256": artifact_sha,
            "code": _writer_code(module),
            "weights_solved_by": _STARTED_CODE,
        },
        "consumer_reviewed_null_fills.json": {"columns_filled": 0, "fills": []},
    }
    for name, value in evidence.items():
        (args.checkpoint_dir / name).write_text(json.dumps(value))
    _patch_finalize_collaborators(module, monkeypatch, identity=False)
    _stub_esi_premium_gates(module, monkeypatch, anchor=("invented: off the anchor",))
    _refuse_failed_results_as_the_contract_does(monkeypatch)

    if mode == "enforce":
        with pytest.raises(SystemExit, match=r"\[us_local_esi_premiums_anchor\]"):
            module.do_finalize(args)
    else:
        module.do_finalize(args)
    summary = json.loads(args.out_summary.read_text())
    anchor = json.loads(args.gate_report.read_text())["gates"]["esi_premiums_anchor"]
    assert summary["simulation_ready"] is False
    assert anchor["passed"] is False
    assert anchor["artifact_sha256"] == artifact_sha
    assert anchor["enforced"] is (mode == "enforce")
    if mode == "skip":
        assert summary["simulation_readiness_blockers"] == ["checks_skipped"]
        assert anchor["failures"] == [SKIPPED_CHECK_LINE]
    else:
        assert summary["simulation_readiness_blockers"] == ["esi_premiums_anchor"]
        assert anchor["failures"] == ["invented: off the anchor"]

    args.out = tmp_path / "release"
    args.allow_dirty = True
    if mode == "enforce":
        with pytest.raises(SystemExit, match="not simulation_ready"):
            module.do_package(args)
        assert not (args.out / "releases").exists()
        return
    result = module.do_package(args)
    release_dir = Path(result["release_dir"])
    shipped = json.loads((release_dir / "gate_summary.json").read_text())["gates"]
    assert shipped["esi_premiums_anchor"]["passed"] is False
    assert any(
        "'esi_premiums_anchor' did not pass" in failure
        for failure in result["release_contract_failures"]
    )
    assert build_checks.recorded_build_checks(release_dir) is None
    assert not (args.out / "package_result.json").exists()
    (part,) = json.loads(module._local_check_results_path(args).read_text())["parts"]
    assert (part["run"]["mode"], part["finished"], part["stopped_at"]) == (
        mode,
        True,
        None,
    )


def test_a_sparse_era_calibration_is_bound_through_finalize_and_package(
    tmp_path, monkeypatch
) -> None:
    """The run-identity, weights and QA bindings at their real call sites.

    A sparse-era checkpoint (its identity records the roles digest) round-trips
    when every piece of evidence names the same materialization, weights and
    bytes; an interrupted recalibration (the export's weights differ from the
    summary's) or QA of other bytes is refused before any gate report or
    release directory is written.
    """

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _write_frame_h5(args.out_h5, _plausible_hours_frame())
    artifact_sha = module._sha256(args.out_h5)
    ckpt = args.checkpoint_dir
    for name, content in (
        ("target_registry.json", "{}"),
        (module.TARGET_ROLES_FILENAME, "[]"),
        (module.TARGET_MATRIX_FILENAME, "matrix"),
    ):
        (ckpt / name).write_text(content)
    identity = {
        "staging_sha256": module._sha256(args.staging_h5),
        "ladder_sha256": module._sha256(args.ladder),
        "population_cells_dropped": [],
        "sampling": _FULL_RUNG,
        "engine_versions": _this_engine(module),
        "target_registry_sha256": module._sha256(ckpt / "target_registry.json"),
        "target_roles_sha256": module._sha256(ckpt / module.TARGET_ROLES_FILENAME),
        "target_matrix": {
            "sha256": module._sha256(ckpt / module.TARGET_MATRIX_FILENAME)
        },
    }
    stamp = module._run_identity_digest(identity)
    summary = {
        **json.loads((ckpt / "calibration_summary.json").read_text()),
        "run_identity_sha256": stamp,
        "weights_sha256": "w",
    }
    export = {
        "staging_sha256": artifact_sha,
        "run_identity_sha256": stamp,
        "out_h5_sha256": artifact_sha,
        "weights_sha256": "w",
        "code": _writer_code(module),
        "weights_solved_by": _STARTED_CODE,
    }
    qa = {
        "plain_consumption": True,
        "artifact_sha256": artifact_sha,
        "per_spine": {},
        "run_identity_sha256": stamp,
    }
    evidence = {
        "run_identity.json": identity,
        "calibration_summary.json": summary,
        "consumer_export.json": export,
        "spine_qa.json": qa,
        "consumer_reviewed_null_fills.json": {"columns_filled": 0, "fills": []},
    }
    for name, value in evidence.items():
        (ckpt / name).write_text(json.dumps(value))
    _patch_finalize_collaborators(module, monkeypatch, identity=False)

    # An interrupted recalibration: a new H5 and export, the old summary.
    (ckpt / "consumer_export.json").write_text(
        json.dumps({**export, "weights_sha256": "new"})
    )
    with pytest.raises(SystemExit, match="describe different weights"):
        module.do_finalize(args)
    assert not args.gate_report.exists()
    (ckpt / "consumer_export.json").write_text(json.dumps(export))

    module.do_finalize(args)
    assert json.loads(args.out_summary.read_text())["simulation_ready"] is True
    args.out = tmp_path / "release"
    args.allow_dirty = True

    # QA of the wrong materialization: package refuses before any release dir.
    (ckpt / "spine_qa.json").write_text(
        json.dumps({**qa, "run_identity_sha256": "old"})
    )
    with pytest.raises(SystemExit, match="another materialization"):
        module.do_package(args)
    assert not (args.out / "releases").exists()
    (ckpt / "spine_qa.json").write_text(json.dumps(qa))

    result = module.do_package(args)
    assert result["root_artifact"]["sha256"] == artifact_sha


def _package_args_with_hours(
    module,
    tmp_path,
    monkeypatch,
    *,
    gate_state,
    take_up_state="passed",
    immigration_state="passed",
    work_disability_state="passed",
    income_state="passed",
    ssi_disability_state="passed",
    ssi_medicaid_state="passed",
    receipt_anchor_state="passed",
    reviewed_fill_state="passed",
    spm_unit_state="passed",
):
    """Real tiny H5 bytes; gate edits model stale separately resumed finalize."""

    _stub_local_hours_gate(module, monkeypatch)
    args = _finalize_args(module, tmp_path)
    save_passing_local_check_results(args.checkpoint_dir, ("finalize",))
    args.out = tmp_path / "release"
    args.allow_dirty = True
    _write_frame_h5(args.out_h5, _plausible_hours_frame())
    artifact_sha = module._sha256(args.out_h5)
    gate = {"passed": True, "failures": [], "artifact_sha256": artifact_sha}
    if gate_state == "failed":
        gate.update(passed=False, failures=["invented hours failure"])
    elif gate_state == "truthy":
        gate["passed"] = "true"
    elif gate_state == "unbound":
        del gate["artifact_sha256"]
    elif gate_state == "stale":
        gate["artifact_sha256"] = "0" * 64
    local_gate = {
        "passed": True,
        "failures": [],
        "detail": {},
        "artifact_sha256": artifact_sha,
    }
    gates = (
        {}
        if gate_state == "missing"
        else {"hours_worked_signal": gate, "acs_local_hours_signal": local_gate}
    )
    take_up_gate = {"passed": True, "failures": [], "artifact_sha256": artifact_sha}
    if take_up_state == "failed":
        take_up_gate.update(passed=False, failures=["invented take-up failure"])
    elif take_up_state == "stale":
        take_up_gate["artifact_sha256"] = "0" * 64
    if gates and take_up_state != "missing":
        gates["acs_local_take_up_signal"] = take_up_gate
    immigration_gate = {
        "passed": True,
        "failures": [],
        "artifact_sha256": artifact_sha,
    }
    if immigration_state == "failed":
        immigration_gate.update(passed=False, failures=["invented CITIZEN spine"])
    elif immigration_state == "truthy":
        immigration_gate["passed"] = "true"
    elif immigration_state == "stale":
        immigration_gate["artifact_sha256"] = "0" * 64
    if gates and immigration_state != "missing":
        gates["acs_local_immigration_signal"] = immigration_gate
    work_disability_gate = {
        "passed": True,
        "failures": [],
        "artifact_sha256": artifact_sha,
    }
    if work_disability_state == "failed":
        work_disability_gate.update(passed=False, failures=["invented imputed flag"])
    elif work_disability_state == "truthy":
        work_disability_gate["passed"] = "true"
    elif work_disability_state == "stale":
        work_disability_gate["artifact_sha256"] = "0" * 64
    if gates and work_disability_state != "missing":
        gates["acs_local_work_disability_signal"] = work_disability_gate
    income_gate = {"passed": True, "failures": [], "artifact_sha256": artifact_sha}
    if income_state == "failed":
        income_gate.update(passed=False, failures=["invented missing income"])
    elif income_state == "truthy":
        income_gate["passed"] = "true"
    elif income_state == "stale":
        income_gate["artifact_sha256"] = "0" * 64
    if gates and income_state != "missing":
        gates["acs_local_income_transfer_signal"] = income_gate
    ssi_gate = {"passed": True, "failures": [], "artifact_sha256": artifact_sha}
    if ssi_disability_state == "failed":
        ssi_gate.update(passed=False, failures=["invented default-filled criteria"])
    elif ssi_disability_state == "truthy":
        ssi_gate["passed"] = "true"
    elif ssi_disability_state == "stale":
        ssi_gate["artifact_sha256"] = "0" * 64
    if gates and ssi_disability_state != "missing":
        gates["acs_local_ssi_disability_signal"] = ssi_gate
    ssi_medicaid_gate = {
        "passed": True,
        "failures": [],
        "artifact_sha256": artifact_sha,
    }
    if ssi_medicaid_state == "failed":
        ssi_medicaid_gate.update(passed=False, failures=["invented universal take-up"])
    elif ssi_medicaid_state == "truthy":
        ssi_medicaid_gate["passed"] = "true"
    elif ssi_medicaid_state == "stale":
        ssi_medicaid_gate["artifact_sha256"] = "0" * 64
    if gates and ssi_medicaid_state != "missing":
        gates["acs_local_ssi_medicaid_take_up_signal"] = ssi_medicaid_gate
    anchor_gate = {"passed": True, "failures": [], "artifact_sha256": artifact_sha}
    if receipt_anchor_state == "failed":
        anchor_gate.update(passed=False, failures=["invented SNAP reporter"])
    elif receipt_anchor_state == "truthy":
        anchor_gate["passed"] = "true"
    elif receipt_anchor_state == "stale":
        anchor_gate["artifact_sha256"] = "0" * 64
    if gates and receipt_anchor_state != "missing":
        gates["acs_local_receipt_anchor_signal"] = anchor_gate
    fill_gate = {"passed": True, "failures": [], "artifact_sha256": artifact_sha}
    if reviewed_fill_state == "failed":
        fill_gate.update(passed=False, failures=["invented unregistered fill"])
    elif reviewed_fill_state == "truthy":
        fill_gate["passed"] = "true"
    elif reviewed_fill_state == "stale":
        fill_gate["artifact_sha256"] = "0" * 64
    if gates and reviewed_fill_state != "missing":
        gates["acs_local_reviewed_fill_consumers"] = fill_gate
    spm_unit_gate = {"passed": True, "failures": [], "artifact_sha256": artifact_sha}
    if spm_unit_state == "failed":
        spm_unit_gate.update(passed=False, failures=["invented shared unit"])
    elif spm_unit_state == "truthy":
        spm_unit_gate["passed"] = "true"
    elif spm_unit_state == "stale":
        spm_unit_gate["artifact_sha256"] = "0" * 64
    if gates and spm_unit_state != "missing":
        gates["acs_local_spm_unit_signal"] = spm_unit_gate
    # microcosm#454: package checks the ESI premium verdict before these gates.
    gates = {**_passing_esi_premium_gates(artifact_sha), **gates}
    args.gate_report.write_text(json.dumps({"gates": gates}))
    args.out_summary.write_text(json.dumps({"simulation_ready": True}))
    evidence = {
        "run_identity.json": {
            "staging_sha256": module._sha256(args.staging_h5),
            "population_cells_dropped": [],
            "sampling": _FULL_RUNG,
            "engine_versions": _this_engine(module),
        },
        "spine_qa.json": {
            "plain_consumption": True,
            "artifact_sha256": artifact_sha,
            "per_spine": {},
        },
        "consumer_export.json": {
            "staging_sha256": artifact_sha,
            "code": _writer_code(module),
            "weights_solved_by": _STARTED_CODE,
        },
        "consumer_reviewed_null_fills.json": {"columns_filled": 0, "fills": []},
    }
    for name, value in evidence.items():
        (args.checkpoint_dir / name).write_text(json.dumps(value))
    return args


@requires_pytables
@pytest.mark.parametrize(
    "gate_state", ["missing", "failed", "truthy", "unbound", "stale"]
)
def test_package_requires_current_hours_gate_even_with_green_old_summary(
    tmp_path, monkeypatch, gate_state
):
    module = _load_tool_module()
    args = _package_args_with_hours(
        module, tmp_path, monkeypatch, gate_state=gate_state
    )
    with pytest.raises(SystemExit, match="hours_worked_signal"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()


@requires_pytables
def test_package_accepts_passing_hours_gate_bound_to_the_packaged_bytes(
    tmp_path, monkeypatch
):
    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    result = module.do_package(args)
    release_dir = Path(result["release_dir"])
    gate = json.loads((release_dir / "gate_summary.json").read_text())["gates"][
        "hours_worked_signal"
    ]
    copied_sha = module._sha256(Path(result["root_artifact"]["local_path"]))
    assert gate["passed"] is True
    assert gate["artifact_sha256"] == result["root_artifact"]["sha256"] == copied_sha
    take_up = json.loads((release_dir / "gate_summary.json").read_text())["gates"][
        "acs_local_take_up_signal"
    ]
    assert take_up["passed"] is True
    assert take_up["artifact_sha256"] == copied_sha
    immigration = json.loads((release_dir / "gate_summary.json").read_text())["gates"][
        "acs_local_immigration_signal"
    ]
    assert immigration["passed"] is True
    assert immigration["artifact_sha256"] == copied_sha
    work_disability = json.loads((release_dir / "gate_summary.json").read_text())[
        "gates"
    ]["acs_local_work_disability_signal"]
    assert work_disability["passed"] is True
    assert work_disability["artifact_sha256"] == copied_sha
    for name in ("build_manifest.json", "gate_summary.json"):
        work_gate = json.loads((release_dir / name).read_text())["gates"][
            "work_experience_inputs"
        ]
        assert work_gate == {
            "passed": True,
            "failures": [],
            "columns": list(US_ORG_OCCUPATION_AND_WORK_EXPERIENCE_OUTPUT_COLUMNS),
            "person_rows": 8,
            "artifact_sha256": copied_sha,
            "checked_at_stage": "package",
        }


@requires_pytables
@pytest.mark.parametrize(
    "work_disability_state", ["missing", "failed", "truthy", "stale"]
)
def test_package_requires_a_current_work_disability_gate(
    tmp_path, monkeypatch, work_disability_state
):
    """microcosm#1021: a report finalized before the work/disability gate, or
    failing it, or bound to other bytes, cannot package."""

    module = _load_tool_module()
    args = _package_args_with_hours(
        module,
        tmp_path,
        monkeypatch,
        gate_state="passed",
        work_disability_state=work_disability_state,
    )
    with pytest.raises(SystemExit, match="acs_local_work_disability_signal"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


@requires_pytables
@pytest.mark.parametrize("immigration_state", ["missing", "failed", "truthy", "stale"])
def test_package_requires_a_current_immigration_gate(
    tmp_path, monkeypatch, immigration_state
):
    """microcosm#1020: a report finalized before the immigration gate, or
    failing it, or bound to other bytes, cannot package."""

    module = _load_tool_module()
    args = _package_args_with_hours(
        module,
        tmp_path,
        monkeypatch,
        gate_state="passed",
        immigration_state=immigration_state,
    )
    with pytest.raises(SystemExit, match="acs_local_immigration_signal"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


@requires_pytables
@pytest.mark.parametrize("take_up_state", ["missing", "failed", "stale"])
def test_package_requires_a_current_take_up_gate(tmp_path, monkeypatch, take_up_state):
    """microcosm#1019: a report finalized before the take-up gate, or failing
    it, or bound to other bytes, cannot package."""

    module = _load_tool_module()
    args = _package_args_with_hours(
        module,
        tmp_path,
        monkeypatch,
        gate_state="passed",
        take_up_state=take_up_state,
    )
    with pytest.raises(SystemExit, match="acs_local_take_up_signal"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))


@requires_pytables
@pytest.mark.parametrize("defect", ["missing", "asec_null", "acs_null", "nonfinite"])
def test_package_refuses_historical_staging_with_incomplete_work_experience(
    tmp_path, monkeypatch, defect
):
    """A green historical staging/finalize summary cannot stand in for inputs."""
    from microcosm.frame import Frame

    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    frame = _plausible_hours_frame()
    person = frame.person.copy()
    spines = ["asec_puf"] * 4 + ["acs_2024_1yr"] * 4
    person["person_spine"] = spines
    if defect == "missing":
        person = person.drop(
            columns=[
                column
                for column in US_ORG_OCCUPATION_AND_WORK_EXPERIENCE_OUTPUT_COLUMNS
                if column != "detailed_occupation_recode"
            ]
        )
    else:
        person["major_industry_recode"] = person["major_industry_recode"].astype(float)
        row = 7 if defect == "acs_null" else 0
        person.loc[row, "major_industry_recode"] = (
            np.inf if defect == "nonfinite" else np.nan
        )
    incomplete = Frame(
        {
            **{entity: frame.table(entity) for entity in frame.entities},
            "person": person,
            "household": frame.table("household").assign(household_spine=spines),
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    _write_frame_h5(args.out_h5, incomplete)
    args.staging_h5.write_bytes(args.out_h5.read_bytes())
    identity_path = args.checkpoint_dir / "run_identity.json"
    identity = json.loads(identity_path.read_text())
    identity["staging_sha256"] = module._sha256(args.staging_h5)
    identity_path.write_text(json.dumps(identity))
    summary_path = module._staging_summary_path(args)
    summary = json.loads(summary_path.read_text())
    summary["output"] = {"sha256": identity["staging_sha256"]}
    summary_path.write_text(json.dumps(summary))
    _refresh_package_evidence_bindings(module, args)

    with pytest.raises(
        SystemExit,
        match=(
            r"(?s)\[us_local_work_experience_inputs\] .*\nRebuild staging with a "
            r"complete ASEC donor and the native ACS occupation/work-experience "
            r"mapping\.$"
        ),
    ):
        module.do_package(args)
    assert not (args.out / "releases").exists()
    assert not (args.out / "package_result.json").exists()
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


def _set_writer(args, **changes) -> None:
    path = args.checkpoint_dir / "consumer_export.json"
    export = json.loads(path.read_text())
    export["code"] = {**export["code"], **changes}
    path.write_text(json.dumps(export))


@requires_pytables
def test_package_refuses_another_writer_before_any_release_dir(tmp_path, monkeypatch):
    """The writer binding runs before the release directory exists."""

    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    _set_writer(args, commit="0" * 40)

    with pytest.raises(SystemExit, match="written by code 0000000"):
        module.do_package(args)
    assert not (args.out / "releases").exists()


@requires_pytables
def test_a_dirty_writer_marks_the_build_dirty(tmp_path, monkeypatch):
    """A clean packaging tree cannot hide a dirty writer (review of #1311)."""

    module = _load_tool_module()
    # A clean packaging tree, whatever this checkout's state, so only the
    # writer's flag can make the build dirty.
    clean = {**module._repo_code_identity(allow_dirty=True), "dirty": False}
    monkeypatch.setattr(module, "_repo_code_identity", lambda allow_dirty: dict(clean))
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    _set_writer(args, dirty=True)

    release_dir = Path(module.do_package(args)["release_dir"])

    build = json.loads((release_dir / "build_manifest.json").read_text())
    assert build["build_dirty"] is True


@requires_pytables
def test_package_records_the_stored_input_gate_bound_to_the_packaged_bytes(
    tmp_path, monkeypatch
):
    """microcosm#1026: the package stage grades the calibrated H5 it ships
    against the engine it records as built-with, and the gate summary and
    build manifest carry that verdict bound to the packaged bytes."""

    monkeypatch.setattr(
        stored_inputs, "require_h5_stored_inputs", _REAL_REQUIRE_H5_STORED_INPUTS
    )
    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    result = module.do_package(args)

    release_dir = Path(result["release_dir"])
    for name in ("gate_summary.json", "build_manifest.json"):
        gate = json.loads((release_dir / name).read_text())["gates"]["stored_inputs"]
        assert gate == {
            "passed": True,
            "failures": [],
            "engine": "policyengine-us 2.2.1",
            "register_sha256": stored_inputs.register_sha256(),
            # The ACS rows' base-spine tag, a reviewed register entry. The
            # tax-unit role the self-employment gate reads (microcosm#1387) is
            # an engine input (policyengine-us#9617), so it is not one.
            "registered_non_variables": ["person_spine"],
            "artifact_sha256": result["root_artifact"]["sha256"],
            "checked_at_stage": "package",
        }


def test_the_package_stage_output_meets_the_publisher_gate_requirement(
    tmp_path, monkeypatch
):
    """Producer and publisher agree (microcosm#1034): the gate the package
    stage writes, keyed and staged by the contract's own constants, passes
    the publisher's US local-area stored-input requirement against the
    release manifest and build manifest written alongside it, and the same
    output with the gate dropped is refused."""

    import importlib.metadata as metadata

    from microcosm.data import contract

    real_version = metadata.version
    # The built-with record reads installed metadata; the engine-free lane has
    # no policyengine-us, so pin it to the stand-in engine's version.
    monkeypatch.setattr(
        metadata,
        "version",
        lambda name: "2.2.1" if name == "policyengine-us" else real_version(name),
    )
    module = _load_tool_module()
    assert (
        module.US_STORED_INPUTS_EVIDENCE_KEY == contract.US_STORED_INPUTS_EVIDENCE_KEY
    )
    assert (
        module.US_LOCAL_AREA_STORED_INPUTS_STAGE
        == contract.US_LOCAL_AREA_STORED_INPUTS_STAGE
    )
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    release_dir = Path(module.do_package(args)["release_dir"])

    def load(name):
        return json.loads((release_dir / name).read_text())

    gate_summary = load("gate_summary.json")
    release_manifest = load("release_manifest.json")
    build_manifest = load("build_manifest.json")
    # In the build-folder layout the build's details are at the top level.
    assert release_manifest["built_with_model_package"] == {
        "name": "policyengine-us",
        "version": "2.2.1",
    }
    failures: list[str] = []
    contract._check_local_area_gates(gate_summary, failures)
    contract._check_us_local_area_stored_inputs_gate(
        gate_summary,
        release_manifest=release_manifest,
        build_manifest=build_manifest,
        failures=failures,
    )
    assert failures == []

    del gate_summary["gates"][contract.US_STORED_INPUTS_EVIDENCE_KEY]
    contract._check_us_local_area_stored_inputs_gate(
        gate_summary,
        release_manifest=release_manifest,
        build_manifest=build_manifest,
        failures=failures,
    )
    assert len(failures) == 1
    assert "must carry the 'stored_inputs' gate" in failures[0]


def _pin_built_with_versions(monkeypatch) -> None:
    """The built-with record reads installed metadata; the engine-free lane
    has neither engine package, so pin both."""

    import importlib.metadata as metadata

    real_version = metadata.version
    pinned = {"policyengine-us": "2.2.1", "policyengine-core": "3.33.3"}
    monkeypatch.setattr(
        metadata, "version", lambda name: pinned.get(name) or real_version(name)
    )


@requires_pytables
def test_the_package_stage_writes_a_build_of_the_local_area_release(
    tmp_path, monkeypatch
):
    """microcosm#1570: the package stage writes its build into a directory
    named after the US local-area release, in the build-folder layout. Both
    manifests name the release and the build, whose ID keeps its
    populace-us-2024-buildo-acs-local-<sha>-<timestamp> form; the dataset is
    microcosm_us_2024_acs_local.h5; no artifact pins a revision; and the
    checksum ledger matches the rewritten manifests."""

    from microcosm.data import contract

    _pin_built_with_versions(monkeypatch)
    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")

    result = module.do_package(args)

    release_dir = args.out / "releases" / "microcosm-us-2024-local"
    assert Path(result["release_dir"]) == release_dir
    build = result["build"]
    assert re.fullmatch(
        r"populace-us-2024-buildo-acs-local-[0-9a-f]+-\d{8}T\d{6}Z", build
    ), build
    assert (result["release_id"], result["release"]) == (
        "microcosm-us-2024-local",
        "microcosm-us-2024-local",
    )
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    for document in (release_manifest, build_manifest):
        assert (document["release"], document["build"]) == (
            "microcosm-us-2024-local",
            build,
        )
        assert "build_id" not in document
    assert release_manifest["artifacts"]["microcosm_us_2024_acs_local"] == {
        "kind": "microdata",
        "path": "microcosm_us_2024_acs_local.h5",
        "repo_id": "policyengine/populace-us",
        "sha256": result["root_artifact"]["sha256"],
        "role": "dataset",
    }
    assert not any(
        "revision" in entry for entry in release_manifest["artifacts"].values()
    )
    assert (release_manifest["dataset_role"], release_manifest["is_default"]) == (
        "non_default_local_area",
        False,
    )
    assert Path(result["root_artifact"]["local_path"]) == (
        args.out / "microcosm_us_2024_acs_local.h5"
    )

    failures: list[str] = []
    contract._check_local_area_release_manifest(
        release_manifest, contract.US_LOCAL_RELEASE_ID, failures
    )
    contract._check_build_folder_identity(
        build_manifest,
        contract.US_LOCAL_RELEASE_ID,
        filename="build_manifest.json",
        failures=failures,
    )
    # This run's diagnostics generation is recorded as failed, so the
    # directory carries no calibration_diagnostics.json.
    contract._check_local_area_checksum_ledger(
        release_dir,
        release_manifest,
        failures,
        required_files=tuple(
            name
            for name in contract.LOCAL_AREA_REQUIRED_RELEASE_FILES
            if name != "calibration_diagnostics.json"
        ),
    )
    assert failures == []


@requires_pytables
def test_the_package_stage_prints_the_emitter_publication_commands(
    tmp_path, monkeypatch
):
    """microcosm#1570: the package stage gives the commands that publish the
    build through the emitter into policyengine/populace-us and then make it
    the release's current build, in its result and in both manifests'
    refresh recipe, in place of tools/publish_release.sh."""

    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")

    result = module.do_package(args)

    release_dir = Path(result["release_dir"])
    commands = publication_commands(
        release_dir, repo_id="policyengine/populace-us", artifact_root=args.out
    )
    assert result["publish_command"] == commands["publish_command"]
    assert result["promote_command"] == commands["promote_command"]
    assert json.loads((args.out / "package_result.json").read_text()) == result
    recipe_commands = publication_commands(
        "<run>/release/releases/microcosm-us-2024-local",
        repo_id="policyengine/populace-us",
        artifact_root="<run>/release",
    )
    for name in ("release_manifest.json", "build_manifest.json"):
        manifest = json.loads((release_dir / name).read_text())
        assert manifest["refresh_recipe"]["publish"] == recipe_commands
    recorded = json.dumps(
        [
            result,
            *(
                json.loads((release_dir / name).read_text())
                for name in ("release_manifest.json", "build_manifest.json")
            ),
        ]
    )
    assert "publish_release" not in recorded
    assert "--no-latest" not in recorded


@requires_pytables
@requires_pytables
def test_the_package_stage_declares_every_file_it_writes_as_an_artifact(
    tmp_path, monkeypatch
):
    """The emitter publishes a build folder's manifests, checksum ledger and
    declared artifacts only, so every file the package stage writes into the
    release directory, the evidence JSON included, is a declared artifact; a
    ledger line for an undeclared file would name a file the published
    folder lacks (review of #1571)."""

    _pin_built_with_versions(monkeypatch)
    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")

    result = module.do_package(args)

    release_dir = Path(result["release_dir"])
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    declared = {entry["path"] for entry in release_manifest["artifacts"].values()}
    written = {path.name for path in release_dir.iterdir()}
    publisher_files = {"release_manifest.json", "build_manifest.json", "sha256sums.txt"}
    assert written - publisher_files <= declared
    assert {"held_back_columns.json", "run_identity.json"} <= declared
    ledger = {
        line.split()[1]
        for line in (release_dir / "sha256sums.txt").read_text().splitlines()
    }
    assert ledger - publisher_files <= declared


def test_a_run_that_will_package_refuses_an_earlier_release_directory_first(
    tmp_path: Path,
) -> None:
    """--stage all refuses an --out that already has the local-area release's
    directory while parsing its arguments, before hours of materialize,
    calibrate, qa and finalize (review of #1571)."""
    module = _load_tool_module()
    out = tmp_path / "release"
    (out / "releases" / "microcosm-us-2024-local").mkdir(parents=True)

    with pytest.raises(SystemExit):
        module._parse_args(
            [
                "--stage",
                "all",
                "--staging-h5",
                str(tmp_path / "staging.h5"),
                "--checkpoint-dir",
                str(tmp_path / "ckpt"),
                "--feed",
                str(tmp_path / "facts.jsonl"),
                "--out-h5",
                str(tmp_path / "out.h5"),
                "--out",
                str(out),
            ]
        )


def test_package_refuses_a_release_directory_from_an_earlier_package(
    tmp_path, monkeypatch
):
    """The directory is named after the release, not the build, so packaging
    again into the same --out would mix two builds' files: the package stage
    refuses before it reads the evidence and leaves the earlier directory as
    it was."""

    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    earlier = args.out / "releases" / "microcosm-us-2024-local"
    earlier.mkdir(parents=True)
    (earlier / "release_manifest.json").write_text("{}")

    with pytest.raises(SystemExit, match="already exists"):
        module.do_package(args)

    assert [path.name for path in earlier.iterdir()] == ["release_manifest.json"]
    assert (earlier / "release_manifest.json").read_text() == "{}"
    assert not (args.out / "package_result.json").exists()
    assert not (args.out / module.ARTIFACT_FILENAME).exists()


def _write_measurable_lane_h5(
    path: Path, *, group_quarters_child: bool, role=None
) -> None:
    """The plausible-hours frame with the columns the SPM gate reads.

    Eight one-person ACS housing units of adults; with
    ``group_quarters_child`` the last is instead a group-quarters record of a
    ten-year-old, whom no role can classify. ``role`` replaces the stored
    role column, which is otherwise Boolean ``True`` for everyone.
    """

    from microcosm.frame import Frame

    staging = _load_staging_builder_module()
    frame = _plausible_hours_frame()
    ages = [40.0, 38.0, 20.0, 45.0, 70.0, 67.0, 30.0, 50.0]
    kinds = [1.0] * 8
    if group_quarters_child:
        ages[-1], kinds[-1] = 10.0, 2.0
    person = frame.table("person").assign(
        age=ages,
        is_spm_independent_minor_role=[True] * 8 if role is None else role,
        person_support_clone_index=0,
    )
    household = frame.table("household").assign(
        household_spine="acs_2024_1yr", TYPEHUGQ=kinds
    )
    frame = Frame(
        {
            **{entity: frame.table(entity) for entity in frame.entities},
            "person": person,
            "household": household,
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    staging._write_dataset(
        frame, path, period=2024, artifact_kind="calibrated_local_area_artifact"
    )


@requires_pytables
def test_package_records_the_spm_measurement_gate_bound_to_the_packaged_bytes(
    tmp_path, monkeypatch
):
    """microcosm#1263: the package stage grades the calibrated H5 it ships
    against the engine it records as built-with, and both manifests carry the
    verdict bound to the packaged bytes."""

    monkeypatch.setattr(
        spm_measurement_gate,
        "check_release_spm_measurement",
        _REAL_CHECK_RELEASE_SPM_MEASUREMENT,
    )
    module = _load_tool_module()
    assert (
        module.US_SPM_MEASUREMENT_EVIDENCE_KEY
        == spm_measurement_gate.SPM_MEASUREMENT_GATE_NAME
    )
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    _write_measurable_lane_h5(args.out_h5, group_quarters_child=False)
    _refresh_package_evidence_bindings(module, args)

    result = module.do_package(args)

    release_dir = Path(result["release_dir"])
    recorded = [
        json.loads((release_dir / name).read_text())["gates"][
            "spm_measurement_composition"
        ]
        for name in ("gate_summary.json", "build_manifest.json")
    ]
    assert recorded[0] == recorded[1]
    gate = recorded[0]
    assert gate["passed"] is True
    assert gate["failures"] == []
    assert gate["engine"] == "policyengine-us 2.2.1"
    assert gate["checked_at_stage"] == "package"
    assert gate["artifact_sha256"] == result["root_artifact"]["sha256"]
    assert gate["details"]["measured_scope"] == "all_units"
    assert gate["details"]["n_measured_units"] == 8
    assert gate["details"]["n_measured_units_without_classified_adult"] == 0


@requires_pytables
def test_package_refuses_an_unmeasurable_release_before_any_release_dir(
    tmp_path, monkeypatch
):
    """The 2026-09-23 failure in this lane: one group-quarters child makes
    every SPM measurement on the release raise SPM_COMPOSITION_REQUIRED under
    an engine that measures every unit. The package stage refuses it, and no
    release directory is created."""

    monkeypatch.setattr(
        spm_measurement_gate,
        "check_release_spm_measurement",
        _REAL_CHECK_RELEASE_SPM_MEASUREMENT,
    )
    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    _write_measurable_lane_h5(args.out_h5, group_quarters_child=True)
    _refresh_package_evidence_bindings(module, args)

    with pytest.raises(SystemExit) as refusal:
        module.do_package(args)

    message = str(refusal.value)
    assert message.startswith(
        "Checks stopped the build at stage 'local.spm_measurement'"
    )
    assert (
        "[us_local_spm_measurement] Refusing to package: the SPM measurement gate "
        "failed"
    ) in message
    assert "1 of 8 SPM units" in message
    assert "0 inside the source SPM universe and 1 outside it" in message
    assert not (args.out / "releases").exists()
    assert not (args.out / "package_result.json").exists()


@requires_pytables
def test_package_refuses_a_complex_role_after_the_h5_round_trip(tmp_path, monkeypatch):
    """A complex role column survives the lane's H5 writer and reader. Its
    ``1j`` casts to True, yet its real part is 0, so the gate must refuse the
    column on the bytes the release would ship rather than read it one way."""

    monkeypatch.setattr(
        spm_measurement_gate,
        "check_release_spm_measurement",
        _REAL_CHECK_RELEASE_SPM_MEASUREMENT,
    )
    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    _write_measurable_lane_h5(
        args.out_h5,
        group_quarters_child=False,
        role=np.array([1 + 0j] * 7 + [1j], dtype=np.complex128),
    )
    _refresh_package_evidence_bindings(module, args)
    stored = module._load_staging_frame(args.out_h5).table("person")[
        "is_spm_independent_minor_role"
    ]
    assert pd.api.types.is_complex_dtype(stored.dtype)

    with pytest.raises(SystemExit) as refusal:
        module.do_package(args)

    message = str(refusal.value)
    assert message.startswith(
        "Checks stopped the build at stage 'local.spm_measurement'"
    )
    assert (
        "[us_local_spm_measurement] Refusing to package: the SPM measurement gate "
        "failed"
    ) in message
    assert "8 person row(s)" in message
    assert "complex" in message
    assert not (args.out / "releases").exists()


def test_package_refuses_an_spm_gate_without_an_importable_engine(
    tmp_path, monkeypatch
):
    """The gate grades against the built-with engine, so it needs one."""

    module = _load_tool_module()

    def missing():
        raise ImportError("No module named 'policyengine_us'")

    monkeypatch.setattr(stored_inputs, "installed_us_engine", missing)
    with pytest.raises(SystemExit, match="SPM measurement cannot be graded"):
        module._require_spm_measurement(object())


@pytest.mark.parametrize(
    ("defines_declaration", "registered", "refused"),
    [
        (False, False, False),
        (True, True, False),
        (True, False, True),
        (False, True, True),
    ],
)
def test_package_refuses_an_engine_whose_scoping_disagrees_with_the_register(
    monkeypatch, defines_declaration, registered, refused
):
    """The publisher trusts the reviewed register of universe-scoping engines.
    An engine that defines the declaration without being registered, or is
    registered without defining it, has not been reviewed: no verdict graded
    on either reading is recorded."""

    from microcosm.build.us_runtime.spm_universe_source import UNIVERSE_INPUT
    from microcosm.data import contract

    variables = set(_PACKAGE_ENGINE.variables)
    if defines_declaration:
        variables.add(UNIVERSE_INPUT)
    monkeypatch.setattr(
        stored_inputs,
        "installed_us_engine",
        lambda: stored_inputs.CertifiedEngine(
            label="policyengine-us 2.2.1", variables=frozenset(variables)
        ),
    )
    monkeypatch.setattr(
        contract,
        "US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS",
        frozenset({"2.2.1"}) if registered else frozenset(),
    )
    graded_as = []
    monkeypatch.setattr(
        spm_measurement_gate,
        "check_release_spm_measurement",
        lambda frame, *, engine_scopes_universe: (
            graded_as.append(engine_scopes_universe)
            or GateResult(
                name=spm_measurement_gate.SPM_MEASUREMENT_GATE_NAME,
                passed=True,
                details=dict(_MEASURABLE_DETAILS),
            )
        ),
    )
    module = _load_tool_module()

    if refused:
        with pytest.raises(SystemExit, match="reviewed register"):
            module._require_spm_measurement(object())
        assert graded_as == []
    else:
        module._require_spm_measurement(object())
        assert graded_as == [defines_declaration]


@requires_pytables
def test_the_spm_measurement_gate_meets_the_publisher_requirement(
    tmp_path, monkeypatch
):
    """Producer and publisher agree (microcosm#1263): the gate the package
    stage writes from real bytes passes the publisher's requirement against
    the manifests written alongside it, and the same output with the gate
    dropped, or recording a measured unit without an adult, is refused."""

    import importlib.metadata as metadata

    from microcosm.data import contract

    real_version = metadata.version
    monkeypatch.setattr(
        metadata,
        "version",
        lambda name: "2.2.1" if name == "policyengine-us" else real_version(name),
    )
    monkeypatch.setattr(
        spm_measurement_gate,
        "check_release_spm_measurement",
        _REAL_CHECK_RELEASE_SPM_MEASUREMENT,
    )
    module = _load_tool_module()
    assert (
        module.US_LOCAL_AREA_SPM_MEASUREMENT_STAGE
        == contract.US_LOCAL_AREA_SPM_MEASUREMENT_STAGE
    )
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    _write_measurable_lane_h5(args.out_h5, group_quarters_child=False)
    _refresh_package_evidence_bindings(module, args)
    release_dir = Path(module.do_package(args)["release_dir"])

    def load(name):
        return json.loads((release_dir / name).read_text())

    gate_summary = load("gate_summary.json")
    release_manifest = load("release_manifest.json")
    build_manifest = load("build_manifest.json")

    def failures_for(summary, build=build_manifest):
        failures: list[str] = []
        contract._check_us_local_area_spm_measurement_gate(
            summary,
            release_manifest=release_manifest,
            build_manifest=build,
            failures=failures,
        )
        return failures

    assert failures_for(gate_summary) == []

    key = contract.US_SPM_MEASUREMENT_EVIDENCE_KEY
    dropped = json.loads(json.dumps(gate_summary))
    del dropped["gates"][key]
    assert len(failures_for(dropped)) == 1
    assert (
        "must carry the 'spm_measurement_composition' gate"
        in (failures_for(dropped)[0])
    )

    crashing = json.loads(json.dumps(gate_summary))
    crashing["gates"][key]["details"].update(
        n_measured_units_without_classified_adult=1,
        n_units_without_classified_adult=1,
        n_units_without_classified_adult_by_universe={"INCLUDED": 1, "OUTSIDE": 0},
    )
    build = json.loads(json.dumps(build_manifest))
    build["gates"][key] = crashing["gates"][key]
    assert any(
        "SPM_COMPOSITION_REQUIRED" in line for line in failures_for(crashing, build)
    )


def _write_lane_h5(path: Path, **person_columns) -> None:
    """The plausible-hours frame, written by the lane's own writer: the shared
    nullable writer, which adds the ``_populace_staging_metadata`` series."""

    from microcosm.frame import Frame

    staging = _load_staging_builder_module()
    frame = _plausible_hours_frame()
    person = frame.table("person").assign(**person_columns)
    frame = Frame(
        {
            **{entity: frame.table(entity) for entity in frame.entities},
            "person": person,
        },
        frame.schema,
        {"household": frame.weights_for("household")},
    )
    staging._write_dataset(
        frame, path, period=2024, artifact_kind="calibrated_local_area_artifact"
    )


@requires_pytables
def test_the_contract_reads_the_lane_writer_output(tmp_path):
    """The lane writes through the shared nullable writer, whose H5 carries a
    ``_populace_staging_metadata`` series next to the entity tables. The
    contract reads that layout rather than refusing it."""

    path = tmp_path / "out.h5"
    _write_lane_h5(path, would_claim_wic=[True, False] * 4)

    tables = stored_inputs.h5_stored_tables(path)

    assert set(tables) == {
        "person",
        "household",
        "tax_unit",
        "spm_unit",
        "family",
        "marital_unit",
    }
    assert "would_claim_wic" in tables["person"]
    assert "household_weight" in tables["household"]
    import h5py

    with h5py.File(path, "r") as h5:
        assert "_populace_staging_metadata" in h5


@requires_pytables
def test_package_refuses_a_stale_stored_input_before_any_release_dir(
    tmp_path, monkeypatch
):
    """The #1026 regression in this lane: a calibrated H5 carrying the WIC
    draw under its retired name is refused by name, with both remedies, and
    no release directory is created."""

    monkeypatch.setattr(
        stored_inputs, "require_h5_stored_inputs", _REAL_REQUIRE_H5_STORED_INPUTS
    )
    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    _write_lane_h5(args.out_h5, would_claim_wic=[True, False] * 4)

    with pytest.raises(SystemExit) as refusal:
        module.do_package(args)

    message = str(refusal.value)
    assert message.startswith("Checks stopped the build at stage 'local.stored_inputs'")
    assert (
        "[us_local_stored_inputs] Refusing to package: stored-input contract "
        "refused the release: stored column 'would_claim_wic' (person table)"
    ) in message
    assert "policyengine-us 2.2.1" in message
    assert "Rename it to the live input" in message
    assert not (args.out / "releases").exists()
    assert not (args.out / "package_result.json").exists()

    _write_lane_h5(args.out_h5, takes_up_wic_if_eligible=[True, False] * 4)
    _refresh_package_evidence_bindings(module, args)
    result = module.do_package(args)
    assert Path(result["release_dir"]).is_dir()


def _refresh_package_evidence_bindings(module, args) -> None:
    """Rebind the package evidence to rewritten artifact bytes."""

    artifact_sha = module._sha256(args.out_h5)
    report = json.loads(args.gate_report.read_text())
    for gate in report["gates"].values():
        gate["artifact_sha256"] = artifact_sha
    args.gate_report.write_text(json.dumps(report))
    for name in ("spine_qa.json", "consumer_export.json"):
        path = args.checkpoint_dir / name
        evidence = json.loads(path.read_text())
        key = "artifact_sha256" if name == "spine_qa.json" else "staging_sha256"
        evidence[key] = artifact_sha
        path.write_text(json.dumps(evidence))


def test_package_refuses_without_an_importable_engine(tmp_path, monkeypatch):
    """No engine, no certification: the release would record a built-with
    engine the artifact was never checked against."""

    def missing():
        raise ImportError("No module named 'policyengine_us'")

    monkeypatch.setattr(stored_inputs, "installed_us_engine", missing)
    module = _load_tool_module()
    args = _package_args_before_evidence(module, tmp_path, max_households=None)

    with pytest.raises(SystemExit, match="policyengine-us cannot be imported"):
        module.do_package(args)
    assert not (args.out / "releases").exists()


@requires_pytables
@pytest.mark.parametrize("copy_state", ["new", "already_present", "no_copy"])
def test_package_rechecks_final_bytes_after_copy_or_reuse(
    tmp_path, monkeypatch, copy_state
):
    import shutil as real_shutil

    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    root_copy = args.out / module.ARTIFACT_FILENAME
    original_sha = module._sha256
    root_hashes = []
    if copy_state == "new":

        def changed_copy(source, destination):
            result = real_shutil.copy2(source, destination)
            Path(destination).write_bytes(b"changed-during-copy")
            return result

        class _ToolShutil:
            """Rebind only the tool's own ``shutil`` name, not the global module."""

            copy2 = staticmethod(changed_copy)

            def __getattr__(self, name):
                return getattr(real_shutil, name)

        monkeypatch.setattr(module, "shutil", _ToolShutil())
    elif copy_state == "already_present":
        root_copy.parent.mkdir(parents=True)
        root_copy.write_bytes(args.out_h5.read_bytes())

        def changed_after_reuse_check(path):
            result = original_sha(path)
            if Path(path) == root_copy:
                root_hashes.append(result)
                if len(root_hashes) == 1:
                    root_copy.write_bytes(b"changed-after-reuse-check")
            return result

        monkeypatch.setattr(module, "_sha256", changed_after_reuse_check)
    else:
        # The artifact root IS the calibrated H5, so nothing is copied and only
        # the final re-hash can notice a source that changed after the gates.
        root_copy.parent.mkdir(parents=True)
        args.out_h5.rename(root_copy)
        args.out_h5 = root_copy
        releases = args.out / "releases"
        changed = []

        def changed_while_writing_sums(path):
            if not changed and releases in Path(path).parents:
                changed.append(path)
                with root_copy.open("ab") as stream:
                    stream.write(b"changed-after-the-gates")
            return original_sha(path)

        monkeypatch.setattr(module, "_sha256", changed_while_writing_sums)
    with pytest.raises(SystemExit, match="packaged H5.*hours_worked_signal"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    if copy_state == "already_present":
        assert len(root_hashes) == 2, "the reuse check and the final re-hash"
    if copy_state == "no_copy":
        assert root_copy.exists(), "the calibrated H5 itself is never removed"
    else:
        assert not root_copy.exists(), "a refused copy is not left at the root"


# ---------------------------------------------------------------------------
# Reviewed-fill consumer register (microcosm#1022, part 6)
# ---------------------------------------------------------------------------

#: The 79 reviewed default fills of release
#: populace-us-2024-buildo-acs-local-767312d60-20260923T074941Z
#: (its consumer_reviewed_null_fills.json), by entity.
_RELEASE_767312D60_REVIEWED_FILLS = {
    "person": (
        "attends_eligible_educational_institution_for_american_opportunity_credit "
        "child_support_expense child_support_received cps_race "
        "detailed_occupation_recode disability_benefits educational_assistance "
        "employment_income_before_lsr fsla_overtime_premium "
        "has_american_opportunity_credit_1098_t_or_exception "
        "has_american_opportunity_credit_institution_ein has_never_worked "
        "health_insurance_premiums hourly_wage immigration_status_str "
        "is_computer_scientist "
        "is_enrolled_at_least_half_time_for_american_opportunity_credit "
        "is_executive_administrative_professional is_farmer_fisher is_hispanic "
        "is_military is_paid_hourly "
        "is_pursuing_credential_for_american_opportunity_credit is_self_employed "
        "is_separated is_snap_abawd_discretionary_exempt is_surviving_spouse "
        "is_union_member_or_covered keogh_distributions "
        "meets_ssi_disability_criteria other_health_insurance_premiums "
        "pre_subsidy_rent previous_year_income_available real_estate_taxes "
        "roth_401k_contributions_desired roth_ira_contributions_desired "
        "s_corp_income self_employment_income_before_lsr "
        "self_employment_income_last_year ssi_reported ssn_card_type "
        "takes_up_head_start_if_eligible takes_up_medicaid_if_eligible "
        "takes_up_medicare_if_eligible takes_up_ssi_if_eligible "
        "tax_exempt_ira_distributions taxable_401k_distributions "
        "taxable_403b_distributions taxable_sep_distributions tip_income "
        "traditional_401k_contributions_desired treasury_tipped_occupation_code "
        "weeks_unemployed workers_compensation"
    ).split(),
    "household": (
        "auto_loan_balance auto_loan_interest block_geoid cbsa_code "
        "household_vehicles_owned household_vehicles_value net_worth place_fips "
        "qualified_passenger_vehicle_loan_interest sldl sldu tenure_type "
        "tract_geoid"
    ).split(),
    "tax_unit": (
        "second_home_mortgage_balance second_home_mortgage_interest "
        "second_home_mortgage_origination_year "
        "selected_marketplace_plan_benchmark_ratio takes_up_aca_if_eligible "
        "takes_up_eitc would_file_taxes_voluntarily"
    ).split(),
    "spm_unit": (
        "receives_housing_assistance spm_unit_energy_subsidy spm_unit_tenure_type "
        "takes_up_snap_if_eligible takes_up_tanf_if_eligible"
    ).split(),
}


def _reviewed_fill(entity, column, fill_value="0", spine="acs_2024_1yr") -> dict:
    return {
        "entity": entity,
        "column": column,
        "filled_rows": 3,
        "rows": 8,
        "fill_value": fill_value,
        "fill_kind": "int",
        "register_missing_rows": 3,
        "missing_rows_by_spine": {spine: 3},
    }


#: Reviewed fills added since release 767312d60, each with its register entry.
#: strike_benefits: the OIP predictor extension (d5aa4e25c) makes every donor
#: carry it, and nothing transfers it, so every ACS person is filled
#: (microcosm#922).
_REVIEWED_FILLS_ADDED_SINCE_767312D60 = {
    ("person", "strike_benefits"),
    # microcosm#1675: columns the next national donor stores that ACS rows lack
    # (the four SCF student-debt inputs) or that 2.145.3 reads as an input
    # (weeks_worked, blank under 16).
    ("person", "federal_parent_plus_loan_balance"),
    ("person", "federal_student_loan_balance"),
    ("person", "federal_student_loan_graduate_share"),
    ("person", "is_income_based_repayment_new_borrower"),
    ("person", "weeks_worked"),
    # The tax-unit inputs policyengine-us 2.180.7 adds (microcosm#1985),
    # unsubsidized Marketplace take-up and the four price-response inputs,
    # are no reviewed fill: the ACS ACA stage assigns them at materialize
    # (NEVER_DEFAULT_FILLED).
}
#: Reviewed fills of release 767312d60 whose column the reviewed engine no longer
#: defines, so their entries left the register: policyengine-us 2.145.3 removed
#: second_home_mortgage_interest (PolicyEngine/policyengine-us#9605;
#: microcosm#1675).
_REVIEWED_FILLS_RETIRED_SINCE_767312D60 = {
    ("tax_unit", "second_home_mortgage_interest")
}


def test_the_register_covers_every_remaining_reviewed_fill() -> None:
    """Release 767312d60 default-filled 79 columns; the stack now fills 48 of
    them (NEVER_DEFAULT_FILLED), and every other one has a register entry,
    except one the reviewed engine no longer defines, as does each reviewed
    fill added since."""

    module = _load_tool_module()
    document = load_reviewed_fill_consumer_register()
    assert (
        reviewed_fill_register_failures(
            document, never_default_filled=module.NEVER_DEFAULT_FILLED
        )
        == []
    )
    released = {
        (entity, column)
        for entity, columns in _RELEASE_767312D60_REVIEWED_FILLS.items()
        for column in columns
    }
    assert len(released) == 79
    now_filled = released & set(module.NEVER_DEFAULT_FILLED)
    registered = {(entry["entity"], entry["column"]) for entry in document["entries"]}
    # 48 are filled natively, 1 is retired and 30 are registered. The ACS
    # vehicle count returned to a reviewed fill after the microcosm#1064 review
    # (VEH counts vehicles available, not owned): it left NEVER_DEFAULT_FILLED
    # and gained an entry together, so this still holds. microcosm#1720:
    # staging maps the ACS rows' marital, military and occupation status and
    # attributes their self-employed health premiums, and draws their weeks
    # unemployed and three retirement deferrals, and their tax units'
    # voluntary filing; materialize draws the tax units' ACA take-up and
    # plan ratio. Staging also runs the donor's tip, ORG wage and overtime,
    # and SCF car-loan functions on the ACS rows (eleven columns).
    assert len(now_filled) == 48
    assert _REVIEWED_FILLS_RETIRED_SINCE_767312D60 <= released - now_filled
    assert (
        registered
        == (released - now_filled - _REVIEWED_FILLS_RETIRED_SINCE_767312D60)
        | _REVIEWED_FILLS_ADDED_SINCE_767312D60
    )
    assert not released & _REVIEWED_FILLS_ADDED_SINCE_767312D60


def test_do_finalize_hard_fails_on_an_unregistered_reviewed_fill(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1022: a reviewed default fill with no register entry blocks
    simulation readiness, recorded bound to the evaluated bytes."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    (args.checkpoint_dir / "consumer_reviewed_null_fills.json").write_text(
        json.dumps(
            {"columns_filled": 1, "fills": [_reviewed_fill("person", "invented_input")]}
        )
    )
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    assert "acs_local_reviewed_fill_consumers" in str(exc.value)
    report = json.loads(args.gate_report.read_text())
    gate = report["gates"]["acs_local_reviewed_fill_consumers"]
    assert gate["passed"] is False
    assert gate["failures"][0].startswith(
        "person.invented_input: a reviewed default fill (0) the release applied "
        "has no entry"
    )
    assert gate["artifact_sha256"] == module._sha256(args.out_h5)
    summary = json.loads(args.out_summary.read_text())
    assert (
        "acs_local_reviewed_fill_consumers" in summary["simulation_readiness_blockers"]
    )


def test_do_finalize_hard_fails_on_a_manifest_without_its_fills(
    tmp_path, monkeypatch
) -> None:
    """A checkpoint whose engine pass wrote no fill ledger cannot show which
    defaults it applied, so it cannot pass as reviewed."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    (args.checkpoint_dir / "reviewed_null_fills.json").unlink()
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    with pytest.raises(SystemExit):
        module.do_finalize(args)
    gate = json.loads(args.gate_report.read_text())["gates"][
        "acs_local_reviewed_fill_consumers"
    ]
    assert gate["passed"] is False
    assert gate["failures"][0].startswith("reviewed_null_fills.json records no fills")


def test_do_finalize_grades_the_registered_fills_of_both_engine_passes(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    fills = [
        _reviewed_fill("person", "pre_subsidy_rent"),
        _reviewed_fill("household", "household_vehicles_value"),
    ]
    for name in module.REVIEWED_FILL_MANIFESTS:
        (args.checkpoint_dir / name).write_text(
            json.dumps({"columns_filled": 2, "fills": fills})
        )
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    # consumer_ready still fails: this checkpoint has no QA evidence.
    with pytest.raises(SystemExit):
        module.do_finalize(args)
    gate = json.loads(args.gate_report.read_text())["gates"][
        "acs_local_reviewed_fill_consumers"
    ]
    assert gate["passed"] is True, gate["failures"]
    detail = gate["detail"]
    assert detail["applied_fills"] == 2
    assert detail["register_sha256"] == reviewed_fill_register_sha256(
        load_reviewed_fill_consumer_register()
    )
    assert detail["fills"]["household.household_vehicles_value"]["filled_rows"] == {
        "reviewed_null_fills.json": 3,
        "consumer_reviewed_null_fills.json": 3,
    }
    assert detail["known_bias"]["household.household_vehicles_value"]["snap"] == (
        "mixed"
    )
    # Group-quarters residents who pay for shelter lose SNAP's shelter
    # deduction at 0 rent (microcosm#1071 review), but from policyengine-us
    # 2.180.7 SNAP counts county general relief and Illinois AABD, whose
    # shelter allowance reads the rent, so SNAP is mixed (microcosm#1985);
    # weeks unemployed, the earlier example here, left the register when
    # staging began to draw them (microcosm#1720).
    known = detail["known_bias"]["person.pre_subsidy_rent"]
    assert (known["snap"], known["medicaid"], known["aca_ptc"]) == (
        "mixed",
        "understates",
        "mixed",
    )
    entries = load_reviewed_fill_consumer_register()["entries"]
    assert len(detail["unused_entries"]) == len(entries) - 2
    summary = json.loads(args.out_summary.read_text())
    assert (
        "acs_local_reviewed_fill_consumers"
        not in summary["simulation_readiness_blockers"]
    )


@requires_pytables
@pytest.mark.parametrize(
    "reviewed_fill_state", ["missing", "failed", "truthy", "stale"]
)
def test_package_requires_a_current_reviewed_fill_consumer_gate(
    tmp_path, monkeypatch, reviewed_fill_state
):
    """microcosm#1022: a report finalized before the reviewed-fill consumer
    gate, or failing it, or bound to other bytes, cannot package."""

    module = _load_tool_module()
    args = _package_args_with_hours(
        module,
        tmp_path,
        monkeypatch,
        gate_state="passed",
        reviewed_fill_state=reviewed_fill_state,
    )
    with pytest.raises(SystemExit, match="acs_local_reviewed_fill_consumers"):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))


@pytest.mark.parametrize("engine_version", ["2.3.0", "unknown"])
def test_do_finalize_hard_fails_on_an_engine_other_than_the_reviewed_one(
    tmp_path, monkeypatch, engine_version
) -> None:
    """microcosm#1071 review: registered fills on another policyengine-us (or
    none) block simulation readiness, even when the engine tier is skipped."""

    module = _load_tool_module()
    # Set before the fixture, so staging and materialize ran on it too.
    monkeypatch.setattr(module, "_installed_engine_version", lambda: engine_version)
    args = _finalize_args(module, tmp_path)
    fills = [_reviewed_fill("household", "household_vehicles_value")]
    for name in module.REVIEWED_FILL_MANIFESTS:
        (args.checkpoint_dir / name).write_text(
            json.dumps({"columns_filled": 1, "fills": fills})
        )
    _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
    with pytest.raises(SystemExit):
        module.do_finalize(args)
    gate = json.loads(args.gate_report.read_text())["gates"][
        "acs_local_reviewed_fill_consumers"
    ]
    assert gate["passed"] is False
    assert gate["failures"] == [
        f"the release runs policyengine-us {engine_version} but the register was "
        f"reviewed against {_REVIEWED_ENGINE}: re-run the engine-tier consumer "
        "walk (test_us_acs_local_reviewed_fill_consumers.py) on the new engine, "
        "review every note whose program's rules changed, and update "
        "reviewed_against."
    ]
    assert gate["detail"]["installed_policyengine_us"] == engine_version
    assert gate["detail"]["engine_matches_review"] is False
    summary = json.loads(args.out_summary.read_text())
    assert (
        "acs_local_reviewed_fill_consumers" in summary["simulation_readiness_blockers"]
    )


@requires_pytables
def test_package_refuses_an_engine_other_than_the_reviewed_one(tmp_path, monkeypatch):
    """microcosm#1071 review: package re-grades against the engine it runs,
    so a finalize verdict from the reviewed engine cannot carry a later one."""

    module = _load_tool_module()
    # Set before the fixture, so staging and materialize ran on it too.
    monkeypatch.setattr(module, "_installed_engine_version", lambda: "2.3.0")
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    with pytest.raises(
        SystemExit, match="the release runs policyengine-us 2.3.0 but the register"
    ):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))


@requires_pytables
def test_package_regrades_the_packaged_fill_manifests(tmp_path, monkeypatch):
    """A passing finalize verdict covers the manifests it read; a packaged
    ledger that gained an unregistered fill since is refused."""

    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    (args.checkpoint_dir / "consumer_reviewed_null_fills.json").write_text(
        json.dumps(
            {"columns_filled": 1, "fills": [_reviewed_fill("person", "invented_input")]}
        )
    )
    with pytest.raises(
        SystemExit,
        match=r"\[us_local_reviewed_fill_consumers_package\] .*invented_input",
    ):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    assert not list((args.out / "releases").rglob("*.json"))


@requires_pytables
def test_package_ships_the_register_and_records_its_digest(tmp_path, monkeypatch):
    module = _load_tool_module()
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    # microcosm#1675/#1720: EITC and ACA take-up are drawn on ACS rows and
    # never default-filled; the owned vehicle count still ships at the
    # default with its reviewed known bias.
    fills = [_reviewed_fill("household", "household_vehicles_owned", "0")]
    (args.checkpoint_dir / "consumer_reviewed_null_fills.json").write_text(
        json.dumps({"columns_filled": 1, "fills": fills})
    )

    result = module.do_package(args)

    release_dir = Path(result["release_dir"])
    document = load_reviewed_fill_consumer_register()
    assert "reviewed_fill_consumer_register.json" in result["files"]
    shipped = json.loads(
        (release_dir / "reviewed_fill_consumer_register.json").read_text()
    )
    assert shipped == document
    record = json.loads((release_dir / "build_manifest.json").read_text())[
        "reviewed_fill_consumer_register"
    ]
    assert record["sha256"] == reviewed_fill_register_sha256(document)
    assert record["entries"] == len(document["entries"])
    assert record["reviewed_against"] == {"policyengine_us": _REVIEWED_ENGINE}
    # From policyengine-us 2.180.7 SNAP counts county general relief, so the
    # owned count reaches SNAP through general assistance too (microcosm#1985).
    assert record["known_bias"]["household.household_vehicles_owned"] == [
        "general_assistance",
        "snap",
    ]
    gate = json.loads((release_dir / "gate_summary.json").read_text())["gates"][
        "acs_local_reviewed_fill_consumers"
    ]
    assert gate["passed"] is True
    assert gate["checked_at_stage"] == "package"
    assert gate["artifact_sha256"] == result["root_artifact"]["sha256"]
    assert gate["detail"]["register_sha256"] == record["sha256"]
    assert gate["detail"]["known_bias"] == {
        "household.household_vehicles_owned": {
            "general_assistance": "overstates",
            "snap": "understates",
        }
    }


def _calibrate_stage_argv(tmp_path: Path, *extra: str) -> list[str]:
    return [
        "--stage",
        "calibrate",
        "--staging-h5",
        str(tmp_path / "staging.h5"),
        "--checkpoint-dir",
        str(tmp_path / "ckpt"),
        "--out-h5",
        str(tmp_path / "out.h5"),
        *extra,
    ]


def test_penalty_options_default_to_the_historical_solve(tmp_path: Path) -> None:
    """``--l2-basis`` and ``--mass-parametrization`` take the kernel's names.

    Their defaults are the kernel defaults, so a refresh that passes neither
    solves exactly as every earlier ACS local release did.
    """
    from microcosm.calibrate import (
        L2_BASES,
        L2_BASIS_RECORD,
        MASS_PARAMETRIZATION_PROJECTION,
        MASS_PARAMETRIZATIONS,
        calibrate,
    )

    module = _load_tool_module()
    # The tool spells the kernel's values so parsing never imports torch.
    assert module.L2_BASIS_CHOICES == tuple(sorted(L2_BASES))
    assert module.MASS_PARAMETRIZATION_CHOICES == tuple(sorted(MASS_PARAMETRIZATIONS))
    defaults = inspect.signature(calibrate).parameters
    for key, value in module.HISTORICAL_PENALTY.items():
        assert defaults[key].default == value, key
    args = module._parse_args(_calibrate_stage_argv(tmp_path))
    assert args.l2_basis == L2_BASIS_RECORD
    assert args.mass_parametrization == MASS_PARAMETRIZATION_PROJECTION
    assert args.l2_lambda == 0.0
    for basis in L2_BASES:
        parsed = module._parse_args(
            _calibrate_stage_argv(tmp_path, "--l2-basis", basis)
        )
        assert parsed.l2_basis == basis
    for parametrization in MASS_PARAMETRIZATIONS:
        parsed = module._parse_args(
            _calibrate_stage_argv(tmp_path, "--mass-parametrization", parametrization)
        )
        assert parsed.mass_parametrization == parametrization
    for flag in ("--l2-basis", "--mass-parametrization"):
        with pytest.raises(SystemExit):
            module._parse_args(_calibrate_stage_argv(tmp_path, flag, "bogus"))


def _tiny_calibration_surface(n: int = 30):
    """A real frame, design weights and target set small enough to solve."""

    from microcosm.calibrate import Target, TargetSet
    from microcosm.frame import EntitySchema, Frame, WeightKind, Weights

    rng = np.random.default_rng(0)
    income = rng.lognormal(10.0, 1.0, n)
    design = rng.lognormal(2.0, 0.8, n)
    frame = Frame(
        {
            "person": pd.DataFrame(
                {"person_id": range(n), "person_household_id": range(n)}
            ),
            "household": pd.DataFrame({"household_id": range(n), "income": income}),
        },
        EntitySchema(group_entities=("household",)),
        {"household": Weights(values=design, kind=WeightKind.DESIGN)},
    )
    targets = TargetSet(
        (
            Target(
                name="income",
                entity="household",
                value=float((income * design).sum() * 1.2),
                measure="income",
            ),
        )
    )
    return frame, design, targets


def _recording_calibrate(monkeypatch) -> list[dict]:
    """Wrap the kernel's calibrate to record each call's keyword arguments."""

    import microcosm.calibrate as calibrate_package

    calls: list[dict] = []
    real = calibrate_package.calibrate

    def recording(*args, **kwargs):
        calls.append(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(calibrate_package, "calibrate", recording)
    return calls


def test_calibrate_surface_threads_the_penalty_settings(monkeypatch) -> None:
    module = _load_tool_module()
    calls = _recording_calibrate(monkeypatch)
    frame, _design, targets = _tiny_calibration_surface()
    result, done = module.calibrate_surface(
        frame,
        targets,
        epochs=4,
        epoch_batch=2,
        max_weight_ratio=5.0,
        target_loss_cap=1.0,
        l2_lambda=0.01,
        seed=0,
        l2_basis="chi_square",
        mass_parametrization="softmax",
    )
    assert done == 4 and len(calls) == 2
    for kwargs in calls:
        assert kwargs["l2_basis"] == "chi_square"
        assert kwargs["mass_parametrization"] == "softmax"
        assert kwargs["l2_lambda"] == 0.01
    assert result.options["mass_parametrization"] == "softmax"
    # Callers that pass neither get the historical solve.
    calls.clear()
    module.calibrate_surface(
        frame,
        targets,
        epochs=2,
        epoch_batch=2,
        max_weight_ratio=5.0,
        target_loss_cap=1.0,
        l2_lambda=0.0,
        seed=0,
    )
    assert calls[0]["l2_basis"] == "record"
    assert calls[0]["mass_parametrization"] == "projection"


def test_do_calibrate_stamps_and_records_the_penalty_settings(
    tmp_path: Path, monkeypatch
) -> None:
    """The penalty settings reach the solve, its stamp, the checkpoint and summary."""

    from scipy import sparse

    import microcosm.calibrate as calibrate_package
    from microcosm.calibrate import TargetSpec

    module = _load_tool_module()
    calls = _recording_calibrate(monkeypatch)
    frame, design, targets = _tiny_calibration_surface()
    identity = {
        "staging_sha256": "s",
        "target_roles_sha256": "r",
        "acs_local_take_up": _TAKE_UP_RECEIPT,
    }
    monkeypatch.setattr(module, "_verify_run_identity", lambda args: identity)
    income = TargetSpec(
        name="income",
        entity="household",
        measure="income",
        value=next(iter(targets)).value,
        source="fixture",
        family="irs_soi",
        metadata={
            "measure_mode": "sum",
            "source_measure_id": "adjusted_gross_income_amount",
            "ledger_measure_unit": "usd",
            "ledger_geography_level": "state",
            "state_fips": "06",
        },
    )
    monkeypatch.setattr(
        module,
        "load_checkpoint_surface",
        lambda *a, **k: (
            frame,
            design,
            SimpleNamespace(specs=(income,)),
            [{"name": "income", "role": "train"}],
            sparse.csr_array((1, len(design)), dtype=np.float32),
        ),
    )
    monkeypatch.setattr(
        module.cd_surface, "calibration_target_set", lambda *a, **k: targets
    )
    monkeypatch.setattr(
        module,
        "calibration_evidence",
        lambda **kwargs: {"cd_holdout": {"n_targets": 0}, "n_holdout_targets": 0},
    )
    monkeypatch.setattr(module, "_write_calibrated_artifact", lambda *a, **k: None)
    monkeypatch.setattr(
        calibrate_package,
        "write_calibration_diagnostics",
        lambda *a, **k: SimpleNamespace(
            status="available", schema_version=8, sha256="diagnostics"
        ),
    )
    args = module._parse_args(
        _calibrate_stage_argv(
            tmp_path,
            "--epochs",
            "4",
            "--epoch-batch",
            "2",
            "--l2-lambda",
            "0.01",
            "--l2-basis",
            "chi_square",
            "--mass-parametrization",
            "softmax",
        )
    )
    args.checkpoint_dir.mkdir()
    module._staging_summary_path(args).write_text(
        json.dumps(_staging_spm_unit_summary(output={"sha256": "s"}))
    )
    identity["acs_local_ssi_medicaid_take_up"] = _ssi_medicaid_receipt(
        module, args.checkpoint_dir
    )
    identity["acs_local_aca_take_up"] = _aca_receipt(module, args.checkpoint_dir)
    identity["acs_local_snap_take_up"] = _snap_receipt(module, args.checkpoint_dir)
    # A checkpoint materialized before #1019 is refused before any solve.
    monkeypatch.setattr(
        module, "_verify_run_identity", lambda args: {"staging_sha256": "s"}
    )
    with pytest.raises(SystemExit, match="no ACS local take-up assignment"):
        module.do_calibrate(args)
    assert calls == []
    monkeypatch.setattr(module, "_verify_run_identity", lambda args: identity)
    module.do_calibrate(args)

    assert len(calls) == 2
    for kwargs in calls:
        assert kwargs["l2_basis"] == "chi_square"
        assert kwargs["mass_parametrization"] == "softmax"
    summary = json.loads((args.checkpoint_dir / "calibration_summary.json").read_text())
    assert summary["l2_basis"] == "chi_square"
    assert summary["mass_parametrization"] == "softmax"
    assert summary["chi_square_distance"] >= 0.0
    in_loop = summary["softmax_in_loop_max_cap_ratio"]
    # The float32 slack test_l2_basis.py allows on small solves. It holds for
    # this tiny surface only: the release surface reached 1 + 9.0e-6.
    assert 0.0 < in_loop <= 1.0 + 1e-5
    assert summary["solver_settings"]["l2_basis"] == "chi_square"
    assert summary["solver_settings"]["mass_parametrization"] == "softmax"
    saved = np.load(args.checkpoint_dir / "weights_latest.npz")
    stamp = json.loads(str(saved["solver_settings"]))
    assert stamp["l2_basis"] == "chi_square"
    assert stamp["mass_parametrization"] == "softmax"

    # Extending the run under another basis is refused before any solve.
    calls.clear()
    args.epochs = 6
    args.resume = True
    args.l2_basis = "record"
    with pytest.raises(SystemExit, match="different solver settings"):
        module.do_calibrate(args)
    assert calls == []


def _calibrate_through_the_write(module, tmp_path: Path, monkeypatch, reads: list):
    """Drive ``do_calibrate`` through a tiny real solve into the real write.

    The write's heavy collaborators (the staging read, take-up, the planning
    of the streamed tables with its projection, reviewed-null fill and live
    inputs, the lean checkpoint and the H5 writer) are stubbed. The git reader
    answers from ``reads`` in order and raises an exception it finds there.
    Returns the args and the ordered events: each ``git`` read, the
    ``solve``, ``prepare`` when the last collaborator before the H5 has run,
    and the ``write`` of the H5.
    """

    from scipy import sparse

    import microcosm.build.us_runtime.h5_io as h5_io
    import microcosm.calibrate as calibrate_package
    from microcosm.calibrate import TargetSpec
    from microcosm.frame import WeightKind, Weights

    events: list[str] = []
    answers = iter(reads)

    def git_reader(allow_dirty):
        # Calibrate records a dirty tree; it never refuses one itself.
        assert allow_dirty is True
        events.append("git")
        answer = next(answers)
        if isinstance(answer, BaseException):
            raise answer
        return dict(answer)

    monkeypatch.setattr(module, "_repo_code_identity", git_reader)
    frame, design, targets = _tiny_calibration_surface()
    identity = {
        "staging_sha256": "s",
        "target_roles_sha256": "r",
        "acs_local_take_up": _TAKE_UP_RECEIPT,
    }
    monkeypatch.setattr(module, "_verify_run_identity", lambda args: identity)
    income = TargetSpec(
        name="income",
        entity="household",
        measure="income",
        value=next(iter(targets)).value,
        source="fixture",
        family="irs_soi",
        metadata={
            "measure_mode": "sum",
            "source_measure_id": "adjusted_gross_income_amount",
            "ledger_measure_unit": "usd",
            "ledger_geography_level": "state",
            "state_fips": "06",
        },
    )
    monkeypatch.setattr(
        module,
        "load_checkpoint_surface",
        lambda *a, **k: (
            frame,
            design,
            SimpleNamespace(specs=(income,)),
            [{"name": "income", "role": "train"}],
            sparse.csr_array((1, len(design)), dtype=np.float32),
        ),
    )
    monkeypatch.setattr(
        module.cd_surface, "calibration_target_set", lambda *a, **k: targets
    )
    monkeypatch.setattr(
        module,
        "calibration_evidence",
        lambda **kwargs: {"cd_holdout": {"n_targets": 0}, "n_holdout_targets": 0},
    )
    monkeypatch.setattr(
        calibrate_package,
        "write_calibration_diagnostics",
        lambda *a, **k: SimpleNamespace(
            status="available", schema_version=8, sha256="diagnostics"
        ),
    )
    solve = module.calibrate_surface

    def recording_solve(*a, **k):
        events.append("solve")
        return solve(*a, **k)

    monkeypatch.setattr(module, "calibrate_surface", recording_solve)

    class StagingRead:
        def columns(self, entity):
            assert entity == "person"
            return ["taxable_public_pension_income", "taxable_federal_pension_income"]

        def require_unchanged(self):
            pass

        def close(self):
            pass

    def open_staging(path, **kwargs):
        # The write compares the staging H5 with the digest the run identity
        # records, on the solve's path and the completed resume's alike.
        assert kwargs == {"expected_sha256": identity["staging_sha256"]}
        return StagingRead()

    monkeypatch.setattr(module, "_open_staging_for_calibrated_write", open_staging)
    monkeypatch.setattr(
        module, "_staging_frame_for_calibrated_write", lambda staging: frame
    )
    monkeypatch.setattr(module, "_require_local_hours", lambda *a: None)
    monkeypatch.setattr(
        module,
        "_require_acs_self_employment_identity",
        lambda f: GateResult(name="acs_self_employment_identity", passed=True),
    )
    monkeypatch.setattr(
        module,
        "_with_local_take_up",
        lambda f, seed: (f, {"assigned_sha256": _TAKE_UP_RECEIPT["assigned_sha256"]}),
    )
    monkeypatch.setattr(module, "_with_recorded_ssi_medicaid_take_up", lambda f, *a: f)
    monkeypatch.setattr(module, "_with_recorded_aca_take_up", lambda f, *a: f)
    monkeypatch.setattr(module, "_with_recorded_snap_take_up", lambda f, *a: f)

    def streamed_tables(args, staging, staged_frame, *, weights, **kwargs):
        # The retired-input step is the last collaborator before the H5.
        events.append("prepare")
        return (
            {},
            {},
            [],
            {},
            staged_frame,
            Weights(weights, WeightKind.CALIBRATED),
            1,
        )

    monkeypatch.setattr(module, "_streamed_calibrated_tables", streamed_tables)

    class LeanCheckpoint:
        def __init__(self, path, mode):
            assert Path(path).name == "target_frame_lean.h5"

        def __enter__(self):
            return {"household": frame.table("household")}

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(pd, "HDFStore", LeanCheckpoint)

    def write_streamed(tables, path, **kwargs):
        events.append("write")
        path.write_bytes(b"calibrated")

    monkeypatch.setattr(h5_io, "write_streamed_nullable_us_h5", write_streamed)

    args = module._parse_args(
        _calibrate_stage_argv(tmp_path, "--epochs", "2", "--epoch-batch", "2")
    )
    args.checkpoint_dir.mkdir()
    module._staging_summary_path(args).write_text(
        json.dumps(_staging_spm_unit_summary(output={"sha256": "s"}))
    )
    identity["acs_local_ssi_medicaid_take_up"] = _ssi_medicaid_receipt(
        module, args.checkpoint_dir
    )
    identity["acs_local_aca_take_up"] = _aca_receipt(module, args.checkpoint_dir)
    identity["acs_local_snap_take_up"] = _snap_receipt(module, args.checkpoint_dir)
    return args, events


def test_calibrate_records_the_code_it_read_when_it_started(
    tmp_path: Path, monkeypatch
) -> None:
    """consumer_export.json names the code read before the solve, and the
    checkout is read again just before the H5 (review of microcosm#1311)."""

    module = _load_tool_module()
    # Only the branch moved, which names no code: the write goes on, and the
    # record keeps what the stage read when it started.
    renamed = {**_STARTED_CODE, "branch": "renamed"}
    resumed = {**_STARTED_CODE, "sha": "c" * 9, "commit": "c" * 40}
    args, events = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [_STARTED_CODE, renamed, resumed, resumed]
    )

    module.do_calibrate(args)

    export_path = args.checkpoint_dir / "consumer_export.json"
    export = json.loads(export_path.read_text())
    assert export["code"] == _STARTED_CODE
    assert export["out_h5_sha256"] == module._sha256(args.out_h5)
    # The second read comes after everything that prepares the artifact.
    assert events == ["git", "solve", "prepare", "git", "write"]

    # A resumed run with nothing left to solve only writes the artifact
    # again, and records the code that writes it this time.
    events.clear()
    args.resume = True
    module.do_calibrate(args)

    assert json.loads(export_path.read_text())["code"] == resumed
    assert events == ["git", "prepare", "git", "write"]


def _calibrate_records_families(module, tmp_path: Path, monkeypatch, receipt):
    """Run ``do_calibrate`` with the default ``--families`` on a checkpoint
    whose ``materialize_rss.json`` lists ``receipt`` (no file for ``None``);
    return the families its two records name."""

    import microcosm.calibrate as calibrate_package

    tmp_path.mkdir(parents=True, exist_ok=True)
    args, _ = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [_STARTED_CODE, _STARTED_CODE]
    )
    assert args.families == module.DEFAULT_FAMILIES
    if receipt is not None:
        (args.checkpoint_dir / "materialize_rss.json").write_text(
            json.dumps({"soi_mode": "state", "families": receipt})
        )
    builds = []

    def record_diagnostics(*a, **k):
        builds.append(k["build"])
        return SimpleNamespace(status="available", schema_version=8, sha256="d")

    monkeypatch.setattr(
        calibrate_package, "write_calibration_diagnostics", record_diagnostics
    )

    module.do_calibrate(args)

    summary = json.loads((args.checkpoint_dir / "calibration_summary.json").read_text())
    (build,) = builds
    return summary["families"], build["families"]


def test_calibrate_records_the_families_the_checkpoint_was_materialized_with(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A checkpoint materialized with ``snap,medicaid,soi`` and calibrated
    with the default ``--families`` records ``snap,medicaid,soi`` in the
    summary and the diagnostics, and the stage says that its flag differs
    (microcosm#2055)."""

    module = _load_tool_module()

    recorded = _calibrate_records_families(
        module, tmp_path, monkeypatch, ["snap", "medicaid", "soi"]
    )

    assert recorded == ("snap,medicaid,soi", "snap,medicaid,soi")
    out = capsys.readouterr().out
    assert "materialized with --families snap,medicaid,soi;" in out
    assert f"not this run's --families {module.DEFAULT_FAMILIES}" in out


def test_calibrate_records_its_own_families_without_a_receipt_that_names_them(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A receipt that lists the flag's families gives the same bytes and no
    message; a checkpoint with no receipt records this run's flag."""

    module = _load_tool_module()
    default = module.DEFAULT_FAMILIES

    same = _calibrate_records_families(
        module, tmp_path / "same", monkeypatch, default.split(",")
    )
    absent = _calibrate_records_families(module, tmp_path / "absent", monkeypatch, None)

    assert same == absent == (default, default)
    assert "materialized with --families" not in capsys.readouterr().out


@pytest.mark.parametrize("now", ["regraded", "refused"])
def test_a_completed_resume_ships_only_evidence_this_code_computes(
    tmp_path: Path, monkeypatch, now
) -> None:
    """A resumed run with nothing left to solve recomputes the summary's
    evidence from the checkpoint and the saved weights. Evidence an older build
    wrote (county grades that counted group quarters as support), or a
    checkpoint the current code refuses (one without TYPEHUGQ), stops the
    stage before it writes anything, as a fresh solve would (review of
    #1630)."""

    module = _load_tool_module()
    args, events = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [_STARTED_CODE] * 5
    )
    older = {
        "cd_holdout": {"n_targets": 0},
        "n_holdout_targets": 0,
        "county_reliability": {"counties": {"01001": {"grade": "A"}}},
    }
    monkeypatch.setattr(module, "calibration_evidence", lambda **kwargs: older)
    module.do_calibrate(args)
    outputs = [
        args.out_h5,
        args.checkpoint_dir / "calibration_summary.json",
        args.checkpoint_dir / "consumer_export.json",
        args.checkpoint_dir / "weights_latest.npz",
    ]
    written = [path.read_bytes() for path in outputs]

    events.clear()
    args.resume = True
    if now == "regraded":
        current = {
            **older,
            "county_reliability": {"counties": {"01001": {"grade": "C"}}},
        }
        monkeypatch.setattr(module, "calibration_evidence", lambda **kwargs: current)
        refusal = r"\['county_reliability'\] evidence .* another build wrote it"
    else:

        def refuse(**kwargs):
            raise SystemExit("the checkpoint has no TYPEHUGQ; materialize again")

        monkeypatch.setattr(module, "calibration_evidence", refuse)
        refusal = "materialize again"
    with pytest.raises(SystemExit, match=refusal):
        module.do_calibrate(args)
    assert events == ["git"]
    assert [path.read_bytes() for path in outputs] == written

    # The evidence this code computes, unchanged, still takes the shortcut.
    events.clear()
    monkeypatch.setattr(module, "calibration_evidence", lambda **kwargs: older)
    module.do_calibrate(args)
    assert events == ["git", "prepare", "git", "write"]


@pytest.mark.parametrize(
    ("started", "at_write", "refusal"),
    [
        (
            _STARTED_CODE,
            {**_STARTED_CODE, "sha": "b" * 9, "commit": "b" * 40},
            r"started at a{40} \(dirty=False\) and is now at b{40} \(dirty=False\)",
        ),
        (
            _STARTED_CODE,
            {**_STARTED_CODE, "dirty": True},
            r"started at a{40} \(dirty=False\) and is now at a{40} \(dirty=True\)",
        ),
        (
            {**_STARTED_CODE, "dirty": True},
            _STARTED_CODE,
            r"started at a{40} \(dirty=True\) and is now at a{40} \(dirty=False\)",
        ),
        (
            _STARTED_CODE,
            subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"]),
            None,
        ),
    ],
    ids=["moved", "dirtied", "cleaned", "git-fails"],
)
def test_calibrate_writes_nothing_from_a_checkout_that_changed(
    tmp_path: Path, monkeypatch, started, at_write, refusal
) -> None:
    """A checkout whose commit or dirty state changes during the solve, or a
    git that fails at the write, stops the stage before any byte of the H5 or
    of consumer_export.json exists (review of #1311)."""

    module = _load_tool_module()
    args, events = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [started, at_write]
    )

    if refusal is None:
        with pytest.raises(SystemExit, match="Calibrate records .*git checkout"):
            module.do_calibrate(args)
    else:
        with pytest.raises(SystemExit, match=refusal):
            module.do_calibrate(args)
    assert events == ["git", "solve", "prepare", "git"]
    assert not args.out_h5.exists()
    assert not (args.checkpoint_dir / "consumer_export.json").exists()


def test_calibrate_reads_the_code_before_it_solves(tmp_path: Path, monkeypatch) -> None:
    """A git that fails at the start fails the stage before hours of solving."""

    module = _load_tool_module()
    args, events = _calibrate_through_the_write(
        module,
        tmp_path,
        monkeypatch,
        [subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"])],
    )

    with pytest.raises(SystemExit, match="Calibrate records .*git checkout"):
        module.do_calibrate(args)
    assert events == ["git"]
    assert not (args.checkpoint_dir / "weights_latest.npz").exists()


def test_a_stamp_from_before_the_penalty_settings_reads_as_the_historical_solve(
    tmp_path: Path,
) -> None:
    module = _load_tool_module()
    defaults = module._parse_args(_calibrate_stage_argv(tmp_path))
    softmax = module._parse_args(
        _calibrate_stage_argv(tmp_path, "--mass-parametrization", "softmax")
    )
    target_loss = module.release_target_loss_weights(defaults, [])[1]
    legacy = {
        key: value
        for key, value in module._solver_settings(defaults, target_loss).items()
        if key not in ("l2_basis", "mass_parametrization")
    }
    assert module._stamped_settings(legacy) == module._solver_settings(
        defaults, target_loss
    )
    assert module._stamped_settings(legacy) != module._solver_settings(
        softmax, target_loss
    )
    assert module._stamped_settings(None) is None
    # A recorded value always wins over the fill.
    recorded = {**legacy, "mass_parametrization": "softmax"}
    assert module._stamped_settings(recorded) == module._solver_settings(
        softmax, target_loss
    )
    # The loss weights are not filled: a stamp from before them never matches.
    unweighted = {k: v for k, v in legacy.items() if k != "target_loss"}
    assert module._stamped_settings(unweighted) != module._solver_settings(
        defaults, target_loss
    )


def test_package_manifest_records_the_penalty_settings(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    summary_path = args.checkpoint_dir / "calibration_summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update(
        l2_lambda=0.003,
        l2_basis="chi_square",
        mass_parametrization="softmax",
        chi_square_distance=0.21,
    )
    summary_path.write_text(json.dumps(summary))

    result = module.do_package(args)

    manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    assert manifest["calibration"]["l2_lambda"] == 0.003
    assert manifest["calibration"]["l2_basis"] == "chi_square"
    assert manifest["calibration"]["mass_parametrization"] == "softmax"
    assert manifest["calibration"]["chi_square_distance"] == 0.21
    recipe = shlex.split(manifest["refresh_recipe"]["release"])
    assert recipe[recipe.index("--l2-lambda") + 1] == "0.003"
    assert recipe[recipe.index("--l2-basis") + 1] == "chi_square"
    assert recipe[recipe.index("--mass-parametrization") + 1] == "softmax"


def test_package_manifest_records_the_loss_weights(tmp_path: Path, monkeypatch) -> None:
    """The package stage carries the loss-weight stamp and its multipliers."""
    from microcosm.build.us_runtime.target_loss_weights import (
        US_ACS_LOCAL_TARGET_LOSS_WEIGHTING,
    )

    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    summary_path = args.checkpoint_dir / "calibration_summary.json"
    summary = json.loads(summary_path.read_text())
    target_loss = {
        "weighting": US_ACS_LOCAL_TARGET_LOSS_WEIGHTING,
        "row_mapping": "us_acs_local.v1",
        "family_multipliers": {"usda_snap": 4.0},
        "n_targets": 3,
        "weights_sha256": "0" * 64,
    }
    summary["target_loss"] = target_loss
    summary_path.write_text(json.dumps(summary))

    result = module.do_package(args)

    manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    assert manifest["calibration"]["target_loss"] == target_loss
    recipe = shlex.split(manifest["refresh_recipe"]["release"])
    assert recipe[recipe.index("--target-family-loss-multiplier") + 1] == (
        "usda_snap=4.0"
    )


def test_refresh_recipe_rebuilds_the_recorded_solve(tmp_path: Path) -> None:
    """The recipe names every penalty setting, so a default change cannot move it."""

    module = _load_tool_module()
    plain = shlex.split(module.release_refresh_recipe("state"))
    assert plain[plain.index("--l2-lambda") + 1] == "0.0"
    assert plain[plain.index("--l2-basis") + 1] == "record"
    assert plain[plain.index("--mass-parametrization") + 1] == "projection"
    # A legacy summary records none of them: the historical solve.
    legacy = {"l2_lambda": None, "l2_basis": None, "mass_parametrization": None}
    assert shlex.split(module.release_refresh_recipe("state", penalty=legacy)) == plain
    assert (
        shlex.split(
            module.release_refresh_recipe("state", penalty=module.HISTORICAL_PENALTY)
        )
        == plain
    )
    # Every flag is spelled out (asserted above), so the parse below does not
    # lean on the parser's defaults: the historical recipe is the historical
    # solve whatever those defaults become.
    historical = module._parse_args(plain[3:])
    assert historical.l2_lambda == 0.0
    assert historical.l2_basis == "record"
    assert historical.mass_parametrization == "projection"
    penalized = shlex.split(
        module.release_refresh_recipe(
            "state",
            penalty={
                "l2_lambda": 0.03,
                "l2_basis": "chi_square",
                "mass_parametrization": "projection",
            },
        )
    )
    assert penalized[penalized.index("--l2-lambda") + 1] == "0.03"
    assert penalized[penalized.index("--l2-basis") + 1] == "chi_square"
    assert penalized[penalized.index("--mass-parametrization") + 1] == "projection"
    # The recipe's arguments are ones the tool itself accepts.
    args = module._parse_args(penalized[3:])
    assert args.l2_lambda == 0.03
    assert args.l2_basis == "chi_square"
    assert args.mass_parametrization == "projection"


def test_package_manifest_reads_a_legacy_summary_as_the_historical_solve(
    tmp_path: Path, monkeypatch
) -> None:
    """A summary from before the settings existed was solved the only way there was."""

    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    result = module.do_package(args)
    manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    assert manifest["calibration"]["l2_basis"] == "record"
    assert manifest["calibration"]["mass_parametrization"] == "projection"
    assert manifest["calibration"]["chi_square_distance"] is None
    assert manifest["calibration"]["softmax_in_loop_max_cap_ratio"] is None


@pytest.mark.parametrize("exhausted_epochs", [713, 0])
def test_package_refuses_a_softmax_summary_from_before_the_exact_cap_step(
    tmp_path: Path, monkeypatch, exhausted_epochs: int
) -> None:
    """A softmax solve by the old cap step reaches no manifest (review R4).

    Before microcosm#1096 a softmax solve recorded how many epochs ran out of
    cap rounds, and nothing under the key the manifest carries now. Packaging
    it would write null for that key: the value of a solve with no softmax
    cap step. A count of 0 is a softmax solve by the old step all the same.
    The refusal leaves no release directory either, empty or not: packaging
    the checkpoint once it is calibrated again would find it and stop.
    """

    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    summary_path = args.checkpoint_dir / "calibration_summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update(
        mass_parametrization="softmax",
        softmax_cap_rounds_exhausted_epochs=exhausted_epochs,
    )
    summary_path.write_text(json.dumps(summary))

    with pytest.raises(
        SystemExit,
        match=(
            rf"softmax_cap_rounds_exhausted_epochs={exhausted_epochs} and no "
            r"softmax_in_loop_max_cap_ratio: this checkpoint's softmax solve "
            r"predates the exact cap step .*Calibrate the checkpoint again "
            r"before --stage package"
        ),
    ):
        module.do_package(args)
    assert not (args.out / "package_result.json").exists()
    release_dir = args.out.joinpath(*module.RELEASE_DIR_PARTS)
    assert not release_dir.exists(), "a refusal leaves no release directory"


@pytest.mark.parametrize(
    ("recorded", "carried"),
    [
        ({"softmax_cap_rounds_exhausted_epochs": None}, None),
        (
            {
                "mass_parametrization": "softmax",
                "softmax_in_loop_max_cap_ratio": 1.0000087,
            },
            1.0000087,
        ),
        (
            {"mass_parametrization": "softmax", "softmax_in_loop_max_cap_ratio": None},
            None,
        ),
        (
            {
                "mass_parametrization": "softmax",
                "softmax_cap_rounds_exhausted_epochs": 713,
                "softmax_in_loop_max_cap_ratio": 1.0000087,
            },
            1.0000087,
        ),
    ],
    ids=[
        "projection-before-the-cap-step",
        "softmax-with-the-cap-step",
        "softmax-without-a-cap",
        "both-keys",
    ],
)
def test_package_carries_the_cap_receipt_of_a_summary_it_can_read(
    tmp_path: Path, monkeypatch, recorded, carried
) -> None:
    """The summaries the refusal above leaves alone package as before.

    A projection solve from before the exact cap step recorded the old key as
    null. A softmax solve since records the new key: the largest in-loop
    weight over its cap, or null without a cap. No tool writes both keys, but
    a summary that holds the new one has its receipt, whatever else it holds.
    The summary that records neither key is the legacy one in the test before
    the refusal.
    """

    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    summary_path = args.checkpoint_dir / "calibration_summary.json"
    summary = json.loads(summary_path.read_text())
    summary.update(recorded)
    summary_path.write_text(json.dumps(summary))

    result = module.do_package(args)

    manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    assert manifest["calibration"][module.SOFTMAX_CAP_RECEIPT] == carried
    assert module.PRE_EXACT_CAP_SOFTMAX_RECEIPT not in manifest["calibration"]


def test_concentration_limitation_is_true_to_the_penalty_solved() -> None:
    module = _load_tool_module()
    base = {
        "effective_sample_size": 13631.3,
        "ess_fraction": 0.0086,
        "households": 1_588_854,
        "max_weight_ratio": 5.0,
    }
    historical = module._ess_concentration_limitation({**base, "l2_lambda": 0.0})
    assert historical["id"] == "low_effective_sample_size_lambda_zero"
    assert historical["status"] == "reviewed_concentration"
    assert module._ess_concentration_limitation(base) == historical

    assert (
        module._ess_concentration_limitation(
            {**base, "l2_lambda": 0.0, "mass_parametrization": "projection"}
        )
        == historical
    )
    # An unpenalized softmax solve is a new optimizer, not the certified default.
    unpenalized_softmax = module._ess_concentration_limitation(
        {**base, "l2_lambda": 0.0, "mass_parametrization": "softmax"}
    )
    assert unpenalized_softmax["id"] == "effective_sample_size_under_nondefault_solve"
    assert unpenalized_softmax["status"] == "recorded_concentration"
    assert "certified default" not in unpenalized_softmax["reason"]

    penalized = module._ess_concentration_limitation(
        {
            **base,
            "l2_lambda": 0.003,
            "l2_basis": "chi_square",
            "mass_parametrization": "softmax",
            "chi_square_distance": 0.21,
        }
    )
    assert penalized["id"] == "effective_sample_size_under_nondefault_solve"
    # A summary from before l2_basis was recorded used the record basis.
    legacy_penalized = module._ess_concentration_limitation({**base, "l2_lambda": 0.1})
    assert "l2_basis='record'" in legacy_penalized["reason"]
    assert penalized["status"] == "recorded_concentration"
    assert "l2_lambda=0.003" in penalized["reason"]
    assert "'chi_square'" in penalized["reason"]
    assert "'softmax'" in penalized["reason"]
    assert "l2_lambda=0 " not in penalized["reason"]


def test_a_null_esi_premium_input_is_refused_before_any_default_fill(tmp_path) -> None:
    """microcosm#454: an ACS-spine null in the ESI premium input is never a zero.

    The ``meps_esi_premiums`` stage runs on the ASEC donor rows only. A pooled
    frame therefore carries the input as NaN on its ACS rows, and the
    reviewed-null register would default-fill it to zero for half the
    population while input coverage reads green. The refusal comes first: it
    needs neither the engine nor the register file.
    """

    from microcosm.build.source_runtime import SourceRuntimeError
    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

    module = _load_tool_module()
    ids = np.arange(1, 5)
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_tax_unit_id": ids,
            "person_spm_unit_id": ids,
            "person_family_id": ids,
            "person_marital_unit_id": ids,
            # Two ASEC donor rows, two ACS rows the stage never saw.
            "employer_sponsored_insurance_premiums": [9_000.0, 0.0, np.nan, np.nan],
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": ids}),
            "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
        },
        US_SCHEMA,
        {"household": Weights(values=np.ones(4), kind=WeightKind.DESIGN)},
    )
    absent_register = tmp_path / "no_such_summary.json"
    with pytest.raises(SourceRuntimeError, match="never filled") as error:
        module.fill_reviewed_nulls(frame, absent_register)
    assert "ACS local release" in str(error.value)
    assert "'employer_sponsored_insurance_premiums': 2" in str(error.value)


# ---------------------------------------------------------------------------
# --location-rule block_v1 staging (microcosm#696): finalize re-runs the
# block-location gate against the sha-verified block ladder the staging run
# recorded; a legacy staging run's finalize report is unchanged.
# ---------------------------------------------------------------------------


def _block_located_hours_frame(tmp_path: Path, *, tamper: bool = False):
    from microcosm.build.us_runtime.block_location import (
        load_us_location_ladder,
        with_household_us_block_location,
    )
    from microcosm.frame import US_SCHEMA, Frame
    from test_support.microcosm_build.us_block_location import (
        synthetic_blocks,
        write_location_ladder,
    )

    ladder_path = write_location_ladder(
        tmp_path / "blocks.npz", synthetic_blocks(3, states=(1, 2, 36))
    )
    ladder = load_us_location_ladder(ladder_path)
    frame = _plausible_hours_frame()
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    tables["household"]["state_fips"] = [1, 1, 2, 2, 36, 36, 1, 2]
    frame = Frame(tables, US_SCHEMA, {"household": frame.weights_for("household")})
    located, _ = with_household_us_block_location(frame, ladder, seed=0)
    if tamper:
        tables = {entity: located.table(entity).copy() for entity in located.entities}
        tables["household"].loc[0, "county_fips"] = "99999"
        located = Frame(
            tables, US_SCHEMA, {"household": located.weights_for("household")}
        )
    return ladder_path, located


def _mark_staging_block_v1(
    module, args, ladder_path: Path, *, targets_ladder: bool = False
) -> None:
    path = module._staging_summary_path(args)
    summary = json.loads(path.read_text())
    sha = module._sha256(ladder_path)
    summary["orchestration"].update(
        {"location_rule": "block_v1", "location_seed": 0, "location_clones": 1}
    )
    summary["household_location"] = {
        "rule": "us_block_location.population_draw.v1",
        "block_ladder": {"sha256": sha, "layer_vintages": {}},
        "block_ladder_path": str(ladder_path),
    }
    if targets_ladder:
        # Under block_v1 the targets' --ladder must be the PUMA ladder staging
        # recorded (require_block_v1_targets_ladder).
        summary.setdefault("geography_ladder", {})["sha256"] = module._sha256(
            args.ladder
        )
    path.write_text(json.dumps(summary))


def test_finalize_runs_the_block_location_gate_for_a_block_v1_staging_run(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    ladder_path, frame = _block_located_hours_frame(tmp_path)
    _mark_staging_block_v1(module, args, ladder_path, targets_ladder=True)
    message, report = _run_finalize(module, monkeypatch, args, frame)
    gate = report["gates"]["us_block_location_gate"]
    assert gate["passed"] is True, gate["failures"]
    assert "us_block_location_gate" not in message
    assert report["gates"]["us_puma_ladder_gate"]["passed"] is True


def test_finalize_hard_fails_a_block_v1_artifact_whose_geography_left_its_block(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    ladder_path, frame = _block_located_hours_frame(tmp_path, tamper=True)
    _mark_staging_block_v1(module, args, ladder_path, targets_ladder=True)
    message, report = _run_finalize(module, monkeypatch, args, frame)
    gate = report["gates"]["us_block_location_gate"]
    assert gate["passed"] is False
    assert any("county_fips" in failure for failure in gate["failures"])
    assert "us_block_location_gate" in message


def test_finalize_refuses_a_block_v1_run_whose_block_ladder_bytes_moved(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    ladder_path, frame = _block_located_hours_frame(tmp_path)
    _mark_staging_block_v1(module, args, ladder_path, targets_ladder=True)
    ladder_path.write_bytes(b"different ladder bytes")
    message, report = _run_finalize(module, monkeypatch, args, frame)
    assert "the block_v1 staging run located households with" in message
    assert report is None


def test_finalize_report_of_a_legacy_staging_run_has_no_block_gate(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _message, report = _run_finalize(
        module, monkeypatch, args, _plausible_hours_frame()
    )
    assert "us_block_location_gate" not in report["gates"]


def _write_calibrated(
    module,
    monkeypatch,
    tmp_path: Path,
    frame,
    *,
    block_ladder: Path | None,
    code: dict | None = None,
):
    """Run ``_write_calibrated_artifact`` on ``frame`` with its heavy steps stubbed.

    ``block_ladder`` marks the staging summary as a ``block_v1`` run located
    with that ladder; ``None`` leaves it a legacy run. ``code`` is the code
    identity calibrate read when it started (default: this checkout's, so the
    writer's unchanged-code check runs for real and passes).
    """

    args = _finalize_args(module, tmp_path)
    args.out_h5.unlink()
    if block_ladder is not None:
        _mark_staging_block_v1(module, args, block_ladder)
        path = module._staging_summary_path(args)
        summary = json.loads(path.read_text())
        summary["geography_ladder"] = {
            "sha256": "c" * 64,
            "layer_vintages": {"puma": "2020_puma"},
        }
        path.write_text(json.dumps(summary))
    with pd.HDFStore(args.checkpoint_dir / "target_frame_lean.h5", mode="w") as store:
        store.put("household", frame.table("household")[["household_id"]])
    # The calibrated write reads the staging H5 in parts, so the frame is
    # written as the staging file.
    from microcosm.build.us_runtime.h5_io import (
        LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
        write_nullable_us_h5,
    )

    write_nullable_us_h5(
        frame,
        args.staging_h5,
        period=module.PERIOD,
        artifact_kind=LEGACY_NULLABLE_STAGING_ARTIFACT_KIND,
    )
    monkeypatch.setattr(module, "_require_local_hours", lambda *a, **k: None)
    monkeypatch.setattr(
        module, "_formula_owned_column_names", lambda columns_by_entity: set()
    )
    monkeypatch.setattr(
        module,
        "_reviewed_null_context",
        lambda *a, **k: module._ReviewedNullContext({}, frozenset(), set(), None),
    )
    # The local-input checks, take-up replays and stored-input contract main
    # gained since September pass through: these tests read the root
    # attributes the location rule writes, and the tests above cover those.
    for name in (
        "_require_local_immigration",
        "_require_local_work_disability",
        "_require_local_income_transfer",
        "_require_local_dependent_income",
        "_require_local_ssi_disability",
        "_require_local_receipt_anchors",
        "_require_local_spm_units",
        # This block location fixture has no pension columns.
        "_require_local_pensions",
    ):
        monkeypatch.setattr(module, name, lambda *a, **k: None)
    monkeypatch.setattr(
        module,
        "_require_acs_self_employment_identity",
        lambda *a, **k: GateResult(name="acs_self_employment_identity", passed=True),
    )
    monkeypatch.setattr(
        module, "_recorded_take_up", lambda identity: {"seed": 0, "assigned_sha256": ""}
    )
    monkeypatch.setattr(
        module,
        "_with_local_take_up",
        lambda frame, *, seed: (frame, {"assigned_sha256": ""}),
    )
    monkeypatch.setattr(
        module,
        "_recorded_ssi_medicaid_take_up",
        lambda *a, **k: ({"assigned_sha256": "", "assignment_file": ""}, None),
    )
    monkeypatch.setattr(
        module,
        "_recorded_aca_take_up",
        lambda *a, **k: ({"assigned_sha256": "", "assignment_file": ""}, None),
    )
    monkeypatch.setattr(
        module,
        "_recorded_snap_take_up",
        lambda *a, **k: ({"assigned_sha256": "", "assignment_file": ""}, None),
    )
    monkeypatch.setattr(
        module, "_resample_like_materialize", lambda frame, identity: frame
    )
    monkeypatch.setattr(
        module, "_with_recorded_ssi_medicaid_take_up", lambda frame, *a: frame
    )
    monkeypatch.setattr(module, "_with_recorded_aca_take_up", lambda frame, *a: frame)
    monkeypatch.setattr(module, "_with_recorded_snap_take_up", lambda frame, *a: frame)
    monkeypatch.setattr(
        module,
        "_with_live_stored_inputs",
        lambda frame: SimpleNamespace(frame=frame, provenance={}),
    )
    if code is None:
        code = module._repo_code_identity(allow_dirty=True)
    # The run identity materialize records for this staging H5.
    identity = {"staging_sha256": module._sha256(args.staging_h5)}
    path = module._staging_summary_path(args)
    summary = {
        **json.loads(path.read_text()),
        "output": {"sha256": identity["staging_sha256"]},
    }
    path.write_text(json.dumps(summary))
    with open_local_check_run(module, tmp_path):
        module._write_calibrated_artifact(
            args, frame.weights_for("household").values.copy(), identity, {}, code=code
        )
    export = json.loads((args.checkpoint_dir / "consumer_export.json").read_text())
    assert export["code"] == code
    with pd.HDFStore(args.out_h5, mode="r") as store:
        attributes = store.get_node("/")._v_attrs
        return {
            name: str(attributes[name])
            for name in attributes._v_attrnames
            if name.startswith("populace_")
        }


@requires_pytables
def test_calibrated_artifact_of_a_block_v1_staging_run_records_its_location_rule(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    ladder_path, frame = _block_located_hours_frame(tmp_path)
    attributes = _write_calibrated(
        module, monkeypatch, tmp_path, frame, block_ladder=ladder_path
    )
    assert attributes["populace_location_rule"] == "block_v1"
    assert attributes["populace_location_seed"] == "0"
    assert attributes["populace_location_clones"] == "1"
    assert attributes["populace_block_ladder_sha256"] == module._sha256(ladder_path)
    assert attributes["populace_puma_ladder_artifact_sha256"] == "c" * 64
    assert json.loads(attributes["populace_puma_ladder_vintages"]) == {
        "puma": "2020_puma"
    }


@requires_pytables
def test_block_v1_calibrated_writer_refuses_a_checkout_that_moved(
    tmp_path, monkeypatch
) -> None:
    """#1311's writer binding holds on the block_v1 writer too: a checkout
    that left the commit calibrate started at writes no H5."""

    module = _load_tool_module()
    ladder_path, frame = _block_located_hours_frame(tmp_path)
    moved = {**module._repo_code_identity(allow_dirty=True), "commit": "f" * 40}
    monkeypatch.setattr(module, "_repo_code_identity", lambda allow_dirty: moved)
    with pytest.raises(SystemExit, match="The checkout changed while calibrate ran"):
        _write_calibrated(
            module,
            monkeypatch,
            tmp_path,
            frame,
            block_ladder=ladder_path,
            code=_STARTED_CODE,
        )
    assert not (tmp_path / "out.h5").exists()


@requires_pytables
def test_calibrated_artifact_of_a_legacy_staging_run_has_no_location_attributes(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    _ladder_path, frame = _block_located_hours_frame(tmp_path)
    attributes = _write_calibrated(
        module, monkeypatch, tmp_path, frame, block_ladder=None
    )
    assert not any(name.startswith("populace_location") for name in attributes)
    assert "populace_block_ladder_sha256" not in attributes


def test_block_v1_location_attributes_refuse_a_summary_without_the_puma_ladder_sha(
    tmp_path,
) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    ladder_path, _ = _block_located_hours_frame(tmp_path)
    _mark_staging_block_v1(module, args, ladder_path)
    summary = json.loads(module._staging_summary_path(args).read_text())
    with pytest.raises(SystemExit, match="no PUMA-ladder sha256"):
        module.calibrated_location_root_attributes(summary)


def test_package_of_a_block_v1_staging_run_records_its_location_rule(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    ladder_path, _ = _block_located_hours_frame(tmp_path)
    _mark_staging_block_v1(module, args, ladder_path)
    # On block_v1 staging finalize also evaluated the block location, and every
    # step states that location rule.
    save_passing_local_check_results(args.checkpoint_dir, block_v1=True)
    result = module.do_package(args)
    build_manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    orchestration = build_manifest["staging_orchestration"]
    assert orchestration["location_rule"] == "block_v1"
    assert orchestration["location_seed"] == 0
    assert orchestration["location_clones"] == 1
    location = orchestration["household_location"]
    assert location["rule"] == "us_block_location.population_draw.v1"
    assert location["block_ladder"]["sha256"] == module._sha256(ladder_path)
    staging_recipe = build_manifest["refresh_recipe"]["staging"]
    assert staging_recipe.startswith(module.LEGACY_STAGING_REFRESH_RECIPE)
    assert "--location-rule block_v1 --location-seed 0" in staging_recipe


def test_package_of_a_legacy_staging_run_records_no_location_rule(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    result = module.do_package(args)
    build_manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    assert list(build_manifest["staging_orchestration"]) == list(
        module._STAGING_ORCHESTRATION_KEYS
    )
    assert (
        build_manifest["refresh_recipe"]["staging"]
        == module.LEGACY_STAGING_REFRESH_RECIPE
    )


def test_package_copies_withheld_native_inputs_into_us_source_coverage(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    summary_path = module._staging_summary_path(args)
    summary = json.loads(summary_path.read_text())
    summary.setdefault("orchestration", {})["provenance"] = {
        "withheld_native_inputs": {
            "is_unmarried_partner_of_household_head": (
                "the base carries no such column"
            )
        }
    }
    summary_path.write_text(json.dumps(summary))
    result = module.do_package(args)
    coverage = json.loads(
        (Path(result["release_dir"]) / "us_source_coverage.json").read_text()
    )
    assert coverage["withheld_native_inputs"] == {
        "is_unmarried_partner_of_household_head": "the base carries no such column"
    }


@requires_pytables
def test_block_location_gate_passes_on_the_written_calibrated_bytes(
    tmp_path, monkeypatch
) -> None:
    """Finalize gates the H5 it reloads; empty place/SLD/CBSA codes must survive."""

    from microcosm.build.us_runtime.block_location import (
        load_us_location_ladder,
        us_block_location_gate,
    )

    module = _load_tool_module()
    load_columns = module._load_calibrated_columns
    ladder_path, frame = _block_located_hours_frame(tmp_path)
    household = frame.table("household")
    assert (household["place_fips"] == "").any() or (household["sldl"] == "").any()
    _write_calibrated(module, monkeypatch, tmp_path, frame, block_ladder=ladder_path)
    # Through finalize's own column list, which must carry every column the
    # block-location check reads.
    written = load_columns(
        tmp_path / "out.h5",
        module._finalize_columns(),
        module._finalize_column_prefixes(),
    ).table("household")
    gate = us_block_location_gate(written, load_us_location_ladder(ladder_path))
    assert gate.passed, gate.failures


def test_finalize_refuses_a_block_v1_run_whose_targets_ladder_is_not_the_staged_one(
    tmp_path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    ladder_path, frame = _block_located_hours_frame(tmp_path)
    _mark_staging_block_v1(module, args, ladder_path, targets_ladder=True)
    path = module._staging_summary_path(args)
    summary = json.loads(path.read_text())
    summary["geography_ladder"]["sha256"] = "d" * 64
    path.write_text(json.dumps(summary))
    with pytest.raises(SystemExit, match="is not the PUMA ladder the block_v1"):
        module.require_block_v1_targets_ladder(summary, module._sha256(args.ladder))
    with pytest.raises(SystemExit, match="is not the PUMA ladder the block_v1"):
        module.calibrated_location_root_attributes(
            summary, targets_ladder_sha256=module._sha256(args.ladder)
        )
    # A legacy staging run is never refused on this account.
    legacy = json.loads(json.dumps(summary))
    legacy.pop("household_location")
    for key in ("location_rule", "location_seed", "location_clones"):
        legacy["orchestration"].pop(key, None)
    module.require_block_v1_targets_ladder(legacy, "e" * 64)


# --- microcosm#454: the lane's own verdict on the ESI employer premium --------


@pytest.fixture(scope="module")
def esi_lane_frame():
    """A staged lane frame: the real ESI transfer, pooling and anchor."""

    from test_support.microcosm_build.us_acs_local_esi_premiums import (
        build_lane,
        dense_donor,
        raw_acs,
    )

    return build_lane(dense_donor(), raw_acs()).frame


def _with_acs_premium_scaled(frame, factor: float):
    """The lane frame with every ACS row's premium multiplied by ``factor``."""

    from microcosm.frame import Frame

    person = frame.table("person").copy()
    acs = person["person_spine"].eq("acs_2024_1yr")
    person.loc[acs, "employer_sponsored_insurance_premiums"] *= factor
    return Frame(
        {
            entity: person if entity == "person" else frame.table(entity)
            for entity in frame.entities
        },
        frame.schema,
        {"household": frame.weights_for("household")},
        frame.strata,
    )


def _patch_esi_finalize(module, monkeypatch, args, frame) -> None:
    """Finalize's collaborators with the real ESI premium gates, ``frame``
    served only as the calibrated artifact: loading any other path fails."""

    _patch_finalize_collaborators(module, monkeypatch, esi_premiums=False)

    def calibrated_artifact_only(path, *_args, **_kwargs):
        assert Path(path) == Path(args.out_h5), (
            f"finalize loaded {path}, not the calibrated artifact {args.out_h5}"
        )
        return frame

    monkeypatch.setattr(module, "_load_calibrated_columns", calibrated_artifact_only)


def _run_esi_finalize(module, monkeypatch, args, frame):
    _patch_esi_finalize(module, monkeypatch, args, frame)
    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)
    return str(exc.value), json.loads(args.gate_report.read_text())


def test_finalize_grades_the_esi_premium_on_the_calibrated_artifact(
    tmp_path, monkeypatch, esi_lane_frame
) -> None:
    """Both gates run on the artifact and their verdict replaces the
    hard-coded input-coverage pass."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    artifact_sha = module._sha256(args.out_h5)

    message, report = _run_esi_finalize(module, monkeypatch, args, esi_lane_frame)

    gates = report["gates"]
    for name in module.ESI_PREMIUM_GATE_NAMES:
        assert gates[name]["passed"] is True, gates[name]["failures"]
        assert gates[name]["failures"] == []
        assert gates[name]["artifact_sha256"] == artifact_sha
        assert gates[name]["enforced"] is True
        assert name not in message
    signal, anchor = (gates[name]["detail"] for name in module.ESI_PREMIUM_GATE_NAMES)
    assert signal["source_rows"] == 640 and signal["transferred_rows"] == 280
    assert anchor["time_period"] == module.PERIOD
    assert anchor["source_household_mass_share"] == pytest.approx(0.5, rel=1e-12)
    assert anchor["transferred_to_source_per_household_mass_ratio"] == pytest.approx(
        1.0, rel=1e-9
    )
    assert abs(anchor["relative_error"]) < 1e-9
    assert gates["input_coverage"]["passed"] is True
    assert gates["input_coverage"]["binds"] == "donor_certified_release"
    assert gates["input_coverage"]["graded_on_artifact"] == list(
        module.ESI_PREMIUM_GATE_NAMES
    )
    # The report is strict JSON even where a detail is not finite.
    json.loads(args.gate_report.read_text(), parse_constant=pytest.fail)


@pytest.mark.parametrize("factor", [0.0, 1.4])
def test_finalize_hard_fails_on_a_red_esi_premium_gate(
    tmp_path, monkeypatch, esi_lane_frame, factor
) -> None:
    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    frame = _with_acs_premium_scaled(esi_lane_frame, factor)

    message, report = _run_esi_finalize(module, monkeypatch, args, frame)

    red = "esi_premiums_signal" if factor == 0.0 else "esi_premiums_anchor"
    assert red in message
    assert report["gates"][red]["passed"] is False
    assert report["gates"][red]["failures"]
    assert report["gates"][red]["enforced"] is True
    # The input-coverage entry no longer reads green on its own authority.
    assert report["gates"]["input_coverage"]["passed"] is False


def test_finalize_under_checks_report_records_a_red_esi_premium_verdict(
    tmp_path, monkeypatch, esi_lane_frame
) -> None:
    """Under ``--checks report`` the check run records the red ESI premium
    anchor and every other failed entry, and does not stop finalize; a check
    this code decides (``consumer_ready``, red on this fixture's evidence)
    still stops it, after the summary and ``gate_summary.json`` are written."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path, "--checks", "report")
    frame = _with_acs_premium_scaled(esi_lane_frame, 1.4)
    _patch_esi_finalize(module, monkeypatch, args, frame)

    with pytest.raises(SystemExit) as exc:
        module.do_finalize(args)

    # Not a stop of the check run: finalize's own refusal of consumer_ready.
    assert exc.value.__cause__ is None
    assert str(exc.value).startswith("finalize: hard gate failure(s): ")
    summary = json.loads(args.out_summary.read_text())
    assert summary["simulation_ready"] is False
    assert summary["simulation_readiness_blockers"] == [
        "hours_worked_signal",
        "consumer_ready",
        "esi_premiums_anchor",
    ]
    report = json.loads(args.gate_report.read_text())
    anchor = report["gates"]["esi_premiums_anchor"]
    assert anchor["passed"] is False
    assert anchor["enforced"] is False
    assert any(
        "per unit of household mass" in failure for failure in anchor["failures"]
    )
    assert report["gates"]["input_coverage"]["passed"] is False


_SUMMARIES_BEFORE = (
    Path(__file__).parents[2]
    / "fixtures"
    / "us_local_gate_summaries_before_stage_by_stage.json"
)


@pytest.mark.parametrize("step", ["finalize", "package"])
def test_the_gate_summary_keeps_its_keys_and_values(
    tmp_path, monkeypatch, step
) -> None:
    """Running the checks stage by stage (microcosm#2172) changes nothing in
    ``gate_summary.json``: finalize's, on a failed take-up check, and
    package's, on checks that all pass, equal the ones the tool wrote for the
    same inputs when its old runner decided them, key order included.
    ``generated_at`` differs on every run. The recorded ``gates`` stay as the
    old runner wrote them, but for one hash: a change to the register of
    stored columns that aren't variables updates ``register_sha256``. The
    limitations are text the tool states, so a change to that text updates
    them in the record. This includes the district ESS sentence about the
    removed blocking flag."""

    module = _load_tool_module()
    if step == "finalize":
        args = _finalize_args(module, tmp_path)
        _patch_finalize_collaborators(module, monkeypatch, _plausible_hours_frame())
        _stub_local_take_up_gate(module, monkeypatch, passed=False)
        with pytest.raises(SystemExit):
            module.do_finalize(args)
        summary = json.loads(args.gate_report.read_text())
    else:
        args = _package_evidence_args(
            module, tmp_path, monkeypatch, hours_report=_PASSING_HOURS_REPORT
        )
        release = Path(module.do_package(args)["release_dir"])
        summary = json.loads((release / "gate_summary.json").read_text())
    summary.pop("generated_at", None)
    before = json.loads(_SUMMARIES_BEFORE.read_text())["summaries"][step]
    assert json.dumps(summary) == json.dumps(before)


@pytest.mark.parametrize("factor", [1.0, 0.0, 1.4])
def test_the_esi_entries_grade_the_premium_as_finalize_does(
    esi_lane_frame, factor
) -> None:
    """The us_local ESI entries bind the lane's own gates, which grade by row
    kind, so an entry's verdict (microcosm#1585 item 11) is finalize's on a
    lane frame: green on the fixture and red on the same lines when the ACS
    premium is zeroed or scaled. The shared ESI checks, at their default,
    refuse the lane frame, so binding them would be a verdict difference on
    every local build."""

    from microcosm.build.check_registry import check_bindings
    from microcosm.build.gate_battery import EvidenceContext
    from microcosm.build.us_runtime.battery_bindings import us_part_manifest
    from microcosm.build.us_runtime.esi_premiums import (
        us_esi_premiums_anchor_gate,
        us_esi_premiums_signal_gate,
    )

    module = _load_tool_module()
    frame = _with_acs_premium_scaled(esi_lane_frame, factor)
    entries = {entry.id: entry for entry in us_part_manifest("local").gates}
    registry = check_bindings(
        "us", checks={entry.gate for entry in entries.values()}, tool=vars(module)
    )
    today = {
        "us_local_esi_premiums_signal": module.acs_local_esi_premium_signal_gate(frame),
        "us_local_esi_premiums_anchor": module.acs_local_esi_premium_anchor_gate(
            frame, time_period=module.PERIOD
        ),
    }
    context = EvidenceContext(frame=frame, artifacts={"time_period": module.PERIOD})
    for entry_id, legacy in today.items():
        entry = entries[entry_id]
        verdict = registry[entry.gate].evaluate(context, entry.parameters)
        assert verdict.passed is legacy.passed, (entry_id, verdict.failures)
        assert tuple(verdict.failures) == tuple(legacy.failures), entry_id
    if factor != 1.0:
        red = "signal" if factor == 0.0 else "anchor"
        assert today[f"us_local_esi_premiums_{red}"].passed is False
    else:
        assert all(gate.passed for gate in today.values())
        assert not us_esi_premiums_signal_gate(frame).passed
        assert not us_esi_premiums_anchor_gate(frame, time_period=module.PERIOD).passed


@pytest.mark.parametrize("factor", [1.0, 0.0, 1.4])
def test_finalize_reports_each_esi_verdict_as_its_check_run_graded_it(
    tmp_path, monkeypatch, esi_lane_frame, factor
) -> None:
    """Finalize runs each ESI premium entry's stage through its check run
    (microcosm#2172), and its gate report records the run's verdict line for
    line. A red verdict stops finalize with the run's message, after the
    report is written."""

    from microcosm.build.gate_battery import GateStatus

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)
    _patch_esi_finalize(
        module, monkeypatch, args, _with_acs_premium_scaled(esi_lane_frame, factor)
    )

    with open_local_check_run(module, tmp_path) as check_run:
        with pytest.raises(SystemExit) as exc:
            module.do_finalize.__wrapped__(args)
        outcomes = {
            name: check_run.outcome("us_local_" + name)
            for name in module.ESI_PREMIUM_GATE_NAMES
        }

    message = str(exc.value)
    gates = json.loads(args.gate_report.read_text())["gates"]
    for name, outcome in outcomes.items():
        assert gates[name]["passed"] is (outcome.status is GateStatus.PASSED)
        assert gates[name]["failures"] == list(outcome.result.failures)
        assert gates[name]["enforced"] is True
    if factor == 1.0:
        # Finalize fails on the fixture's other evidence, not on the premium.
        assert "esi_premiums" not in message
        assert all(gates[name]["passed"] for name in module.ESI_PREMIUM_GATE_NAMES)
    else:
        red = "esi_premiums_signal" if factor == 0.0 else "esi_premiums_anchor"
        assert message.startswith("Checks stopped the build at stage 'local.")
        assert f"[us_local_{red}]" in message
        assert gates[red]["passed"] is False
        assert gates["input_coverage"]["passed"] is False


def test_finalize_on_an_artifact_without_the_premium_is_red_on_both_gates(
    tmp_path, monkeypatch
) -> None:
    """A staging H5 from a donor that predates the stage carries no column."""

    module = _load_tool_module()
    args = _finalize_args(module, tmp_path)

    message, report = _run_esi_finalize(
        module, monkeypatch, args, _plausible_hours_frame()
    )

    for name in module.ESI_PREMIUM_GATE_NAMES:
        assert name in message
        assert report["gates"][name]["failures"] == [
            "person column missing: employer_sponsored_insurance_premiums."
        ]


def _rewrite_package_gates(args, edit) -> None:
    report = json.loads(args.gate_report.read_text())
    edit(report["gates"])
    args.gate_report.write_text(json.dumps(report))


def _sibling_refusal(name: str) -> str:
    """The text every other bound finalize gate refuses with."""

    return f"Packaging requires a present, passing {name} gate bound to the packaged H5"


def _bound_verdict_refusal(name: str) -> str:
    """The text package refuses a finalize result with that is missing or
    bound to other bytes, under ``--checks report`` or ``skip``, where a failed
    result packages."""

    return f"Packaging requires a present {name} verdict bound to the packaged H5"


_ESI_VERDICT_STATES = {
    "missing": "esi_premiums_signal",
    "truthy": "esi_premiums_anchor",
    "unbound": "esi_premiums_anchor",
    "stale": "esi_premiums_signal",
}


@pytest.mark.parametrize(
    ("state", "mode", "match"),
    [
        # Enforcing, package holds both results as it holds every other
        # finalize result.
        *(
            (state, "enforce", _sibling_refusal(name))
            for state, name in _ESI_VERDICT_STATES.items()
        ),
        ("failed", "enforce", _sibling_refusal("esi_premiums_anchor")),
        # Under report or skip a failed verdict packages, but never a missing
        # or unbound one.
        *(
            (state, mode, _bound_verdict_refusal(name))
            for mode in ("report", "skip")
            for state, name in _ESI_VERDICT_STATES.items()
        ),
    ],
)
def test_package_requires_the_esi_premium_verdict_bound_to_the_packaged_bytes(
    tmp_path: Path, monkeypatch, state, mode, match
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    args.checks = mode

    def edit(gates) -> None:
        if state == "missing":
            # A report finalized before the gates existed.
            del gates["esi_premiums_signal"], gates["esi_premiums_anchor"]
        elif state == "truthy":
            gates["esi_premiums_anchor"]["passed"] = "true"
        elif state == "unbound":
            del gates["esi_premiums_anchor"]["artifact_sha256"]
        elif state == "stale":
            gates["esi_premiums_signal"]["artifact_sha256"] = "0" * 64
        else:
            gates["esi_premiums_anchor"].update(
                passed=False, failures=["invented: off the anchor"]
            )

    _rewrite_package_gates(args, edit)

    with pytest.raises(SystemExit, match=match):
        module.do_package(args)

    # Refused before any release directory exists.
    assert not (args.out / "releases").exists()
    assert not (args.out / "package_result.json").exists()


@pytest.mark.parametrize(
    ("mode", "blocker"),
    [("report", "esi_premiums_signal"), ("skip", "checks_skipped")],
)
def test_package_ships_a_red_esi_premium_verdict_only_under_report_or_skip(
    tmp_path: Path, monkeypatch, mode, blocker
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    # What finalize writes under the mode: a summary that is not
    # simulation_ready, naming the failed check or the skip, and the red
    # verdict, which no longer stops the build.
    args.out_summary.write_text(
        json.dumps(
            {"simulation_ready": False, "simulation_readiness_blockers": [blocker]}
        )
    )
    _rewrite_package_gates(
        args,
        lambda gates: gates["esi_premiums_signal"].update(
            passed=False,
            failures=["person column missing: employer_sponsored_insurance_premiums."],
            enforced=False,
        ),
    )
    with pytest.raises(SystemExit, match="not simulation_ready"):
        module.do_package(args)
    assert not (args.out / "releases").exists()

    args.checks = mode
    result = module.do_package(args)

    shipped = json.loads(
        (Path(result["release_dir"]) / "gate_summary.json").read_text()
    )["gates"]
    assert shipped["esi_premiums_signal"]["passed"] is False
    assert shipped["esi_premiums_signal"]["enforced"] is False
    assert shipped["esi_premiums_signal"]["failures"] == [
        "person column missing: employer_sponsored_insurance_premiums."
    ]
    assert shipped["esi_premiums_anchor"]["passed"] is True


#: The finalize results package requires bound to the bytes it packages,
#: by their names in ``gate_summary.json``.
_PACKAGE_BOUND_FINALIZE_RESULTS = (
    "hours_worked_signal",
    "acs_local_take_up_signal",
    "acs_local_immigration_signal",
    "acs_local_work_disability_signal",
    "acs_local_income_transfer_signal",
    "acs_local_ssi_disability_signal",
    "acs_local_ssi_medicaid_take_up_signal",
    "acs_local_receipt_anchor_signal",
    "acs_local_reviewed_fill_consumers",
    "acs_local_spm_unit_signal",
    "esi_premiums_signal",
    "esi_premiums_anchor",
)


@pytest.mark.parametrize("name", _PACKAGE_BOUND_FINALIZE_RESULTS)
def test_package_under_checks_report_takes_a_failed_finalize_verdict_only_if_bound(
    tmp_path: Path, monkeypatch, name
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    _rewrite_package_gates(
        args, lambda gates: gates[name].update(passed=False, failures=["invented"])
    )
    with pytest.raises(
        SystemExit, match=f"Packaging requires a present, passing {name} gate"
    ):
        module.do_package(args)

    args.checks = "report"
    _rewrite_package_gates(
        args, lambda gates: gates[name].update(artifact_sha256="0" * 64)
    )
    with pytest.raises(SystemExit, match=_bound_verdict_refusal(name)):
        module.do_package(args)
    assert not (args.out / "releases").exists()

    h5_sha = module._sha256(args.out_h5)
    _rewrite_package_gates(
        args, lambda gates: gates[name].update(artifact_sha256=h5_sha)
    )
    result = module.do_package(args)
    shipped = json.loads(
        (Path(result["release_dir"]) / "gate_summary.json").read_text()
    )["gates"][name]
    if name == "acs_local_reviewed_fill_consumers":
        # Package grades the fills it packages again and ships its own verdict.
        assert shipped["checked_at_stage"] == "package"
    else:
        assert (shipped["passed"], shipped["failures"]) == (False, ["invented"])


@pytest.mark.parametrize(
    "blockers",
    [
        ["consumer_ready"],
        ["calibration"],
        ["district_ess_collapse"],
        ["esi_premiums_anchor", "consumer_ready"],
        [],
        None,
    ],
)
def test_package_under_checks_report_refuses_a_summary_a_code_check_blocks(
    tmp_path: Path, monkeypatch, blockers
) -> None:
    """Under ``--checks report`` package takes a summary that is not
    simulation_ready only when each blocker is a check of us/checks.json or
    the skip: a blocker this code decides, or none named, is refused."""

    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    summary: dict[str, object] = {"simulation_ready": False}
    if blockers is not None:
        summary["simulation_readiness_blockers"] = blockers
    args.out_summary.write_text(json.dumps(summary))
    args.checks = "report"
    with pytest.raises(SystemExit, match="not simulation_ready"):
        module.do_package(args)
    assert not (args.out / "releases").exists()


def test_the_esi_premium_waiver_option_is_gone_and_checks_enforce_by_default(
    tmp_path: Path,
) -> None:
    module = _load_tool_module()

    args = _finalize_args(module, tmp_path)
    assert args.checks == "enforce"
    assert not hasattr(args, "allow_esi_premium_gaps")
    with pytest.raises(SystemExit) as refused:
        _finalize_args(module, tmp_path, "--allow-esi-premium-gaps")
    assert refused.value.code == 2
    assert "--allow-esi-premium-gaps" not in module.LEGACY_STAGING_REFRESH_RECIPE


def test_the_staged_lane_frame_passes_the_null_refusal(esi_lane_frame) -> None:
    """Every row of the staged lane frame carries the premium, so the ESI
    premium refusal of ``fill_reviewed_nulls`` passes it. This calls the
    refusal alone, through ``refuse_unassigned_us_esi_premiums``, which counts
    the frame's nulls and passes them to ``refuse_us_esi_premium_nulls``, as
    the fill does; ``fill_reviewed_nulls`` itself needs the engine, and the
    engine-contract test of this tool runs it on a lane frame."""

    from microcosm.build.us_runtime.esi_premiums import (
        refuse_unassigned_us_esi_premiums,
    )

    person = esi_lane_frame.table("person")
    assert set(person["person_spine"]) == {"asec_puf", "acs_2024_1yr"}
    assert person["employer_sponsored_insurance_premiums"].notna().all()
    refuse_unassigned_us_esi_premiums(
        esi_lane_frame, consumer="ACS local release (fill_reviewed_nulls)"
    )


# --- finalize and package read only the columns their checks read ---

#: Columns some check reads only when the file stores them; the comparison
#: below runs with and without them.
_CONDITIONALLY_READ_COLUMNS = {
    "person": (
        "weeks_worked",
        "AGEP",
        "ssi_reported",
        "person_support_clone_index",
        "person_spine_source_id",
        "person_support_channel",
        "person_source_id",
    ),
    "household": ("tract_geoid", "VEH", "household_support_channel"),
    "spm_unit": ("spm_unit_spm_universe_status",),
}


def _every_checked_column_frame(*, conditional: bool, asec_record_type: bool = False):
    """A calibrated frame storing every column a finalize or package check
    reads, columns no check reads, and (``conditional``) the columns some
    checks read only when stored. ``asec_record_type`` also stores an ASEC
    record-type field, whose presence the SPM check refuses."""

    from microcosm.frame import US_SCHEMA, Frame, WeightKind, Weights

    generator = np.random.default_rng(29)
    household_ids = np.arange(1, 7, dtype=np.int64)
    household_spines = ["asec_puf"] * 3 + ["acs_2024_1yr"] * 3
    person_households = np.repeat(household_ids, 2)
    persons = len(person_households)
    person_spines = [household_spines[household - 1] for household in person_households]
    acs = np.asarray([spine == "acs_2024_1yr" for spine in person_spines])
    # The first donor entered in 2007 (PEINUSYR 20) at age 15. Using the
    # mapped age instead of A_AGE puts that donor outside the DACA cohort.
    ages = np.array([33, 35, 8, 16, 35, 70] * 2)
    citizenship = np.array([5, 1, 1, 1, 1, 1] * 2)
    birthplace = np.where(citizenship == 5, 200, 6)

    def strings(values):
        return pd.array(values, dtype=pd.StringDtype("python", na_value=np.nan))

    def flags(probability=0.5):
        return generator.random(persons) < probability

    def amounts(scale=1_000.0):
        return np.round(generator.uniform(0, scale, persons), 2)

    person = {
        "person_id": np.arange(1, persons + 1, dtype=np.int64),
        "person_household_id": person_households,
        "person_tax_unit_id": person_households * 10,
        "person_spm_unit_id": person_households * 100,
        "person_family_id": person_households * 1000,
        "person_marital_unit_id": np.arange(1, persons + 1, dtype=np.int64),
        "person_spine": strings(person_spines),
        "weekly_hours_worked_before_lsr": generator.choice([0.0, 20.0, 40.0], persons),
        "hours_worked_last_week": generator.choice([0.0, 18.0, 41.0], persons),
        "weeks_worked": generator.choice([0.0, 26.0, 52.0], persons),
        "age": ages,
        "AGEP": np.where(
            acs, generator.choice([8.0, 16.0, 35.0, 70.0], persons), np.nan
        ),
        "is_snap_abawd_discretionary_exempt": flags(0.1),
        "takes_up_medicare_if_eligible": flags(0.9),
        "takes_up_head_start_if_eligible": flags(0.4),
        "takes_up_wic_if_eligible": np.arange(persons) % 3 == 0,
        "HINS3": np.where(acs, generator.choice([1.0, 2.0], persons), np.nan),
        "ssn_card_type": strings(
            ["NON_CITIZEN_VALID_EAD"] + ["CITIZEN"] * 5 + ["NONE"] + ["CITIZEN"] * 5
        ),
        "immigration_status_str": strings(
            ["DACA"] + ["CITIZEN"] * 5 + ["UNDOCUMENTED"] + ["CITIZEN"] * 5
        ),
        "years_since_us_entry": np.where(citizenship == 5, 17.0, ages),
        "PRCITSHP": np.where(acs, np.nan, citizenship),
        "PENATVTY": np.where(acs, np.nan, birthplace),
        "PEINUSYR": np.where(acs, np.nan, np.where(citizenship == 5, 20, 0)),
        "A_AGE": np.where(acs, np.nan, [32, *ages[1:]]),
        "CIT": np.where(acs, citizenship, np.nan),
        "POBP": np.where(acs, birthplace, np.nan),
        "YOEP": np.where(acs & (citizenship == 5), 2007.0, np.nan),
        "is_disabled": flags(0.2),
        "is_blind": flags(0.05),
        **{
            item: np.where(acs, generator.choice([1.0, 2.0], persons), np.nan)
            for item in ("DDRS", "DEAR", "DEYE", "DOUT", "DPHY", "DREM")
        },
        "SSIP": np.where(acs, generator.choice([0.0, 500.0], persons), np.nan),
        **{
            column: amounts()
            for column in (
                "child_support_received",
                "child_support_expense",
                "workers_compensation",
                "disability_benefits",
                "taxable_401k_distributions",
                "taxable_403b_distributions",
                "taxable_sep_distributions",
                "keogh_distributions",
                "tax_exempt_ira_distributions",
            )
        },
        "meets_ssi_disability_criteria": flags(0.3),
        "ssi_reported": flags(0.1),
        "takes_up_ssi_if_eligible": flags(0.6),
        "takes_up_medicaid_if_eligible": flags(0.7),
        "HINS4": np.where(acs, generator.choice([1.0, 2.0], persons), np.nan),
        "RELSHIPP": np.where(
            acs, generator.choice([20.0, 21.0, 25.0], persons), np.nan
        ),
        "PAP": np.where(acs, generator.choice([0.0, 100.0], persons), np.nan),
        "detailed_occupation_recode": generator.integers(1, 50, persons),
        "detailed_industry_recode": generator.integers(1, 50, persons),
        "major_industry_recode": generator.integers(1, 15, persons),
        "worked_last_year": flags(0.6),
        "SEMP": np.where(acs, 0.0, np.nan),
        "ADJINC": np.where(acs, 1_021_000.0, np.nan),
        "self_employment_income_before_lsr": np.zeros(persons),
        "farm_operations_income": np.zeros(persons),
        "partnership_self_employment_net_earnings": np.zeros(persons),
        "sstb_self_employment_income_before_lsr": np.zeros(persons),
        "partnership_income": np.zeros(persons),
        "s_corp_income": np.zeros(persons),
        "passive_partnership_s_corp_income": np.zeros(persons),
        "tax_unit_role_input": strings(["HEAD", "SPOUSE"] * (persons // 2)),
        "is_spm_independent_minor_role": np.zeros(persons, dtype=bool),
        "SPM_ID": np.where(acs, np.nan, person_households * 7.0),
        "person_support_clone_index": np.zeros(persons, dtype=np.int64),
        "person_spine_source_id": np.arange(500, 500 + persons, dtype=np.int64),
        "person_support_channel": strings(person_spines),
        "person_source_id": np.arange(900, 900 + persons, dtype=np.int64),
        # Read by no finalize or package check.
        "employment_income": amounts(50_000.0),
        "unread_text": strings(["unread"] * persons),
        "unread_flag": flags(),
    }
    household = {
        "household_id": household_ids,
        "household_spine": strings(household_spines),
        "state_fips": np.array([6, 36, 48, 6, 36, 48], dtype=np.int64),
        "puma": strings(
            ["0603701", "3603801", "4804601", "0603702", "3603802", "4804602"]
        ),
        "congressional_district_geoid": strings(
            ["0601", "3610", "4807", "0602", "3611", "4808"]
        ),
        "county_fips": strings(["06037", "36061", "48201", "06037", "36047", "48113"]),
        "county_fips_2023": strings(
            ["06037", "36061", "48201", "06037", "36047", "48113"]
        ),
        "tract_geoid": strings(
            [
                "06037101110",
                # In Kings County, not county_fips_2023's New York County: the
                # PUMA ladder check reports the disagreement.
                "36047000100",
                "48201100000",
                "06037101120",
                "36047000200",
                "48113000100",
            ]
        ),
        "household_vehicles_owned": np.array([1.0, 2.0, 0.0, 1.0, 3.0, 2.0]),
        "VEH": np.array([np.nan, np.nan, np.nan, 1.0, 3.0, 2.0]),
        # Housing units only: a group-quarters household of two persons stops
        # the SPM check before most of its reads.
        "TYPEHUGQ": np.array([np.nan, np.nan, np.nan, 1.0, 1.0, 1.0]),
        "FS": np.array([np.nan, np.nan, np.nan, 1.0, 2.0, 2.0]),
        # The other origin's tag: the SPM check reads it only when
        # household_spine is not stored, and would then classify differently.
        "household_support_channel": strings(
            ["acs" if spine == "asec_puf" else "asec_puf" for spine in household_spines]
        ),
        "net_worth": np.round(generator.uniform(0, 1e5, 6), 2),
    }
    spm_unit = {
        "spm_unit_id": household_ids * 100,
        "spm_unit_spine": strings(household_spines),
        "takes_up_snap_if_eligible": np.array([True, False, True, True, False, True]),
        "takes_up_tanf_if_eligible": np.array([False, True, False, True, False, False]),
        "receives_snap": np.array([True, False, False, True, False, False]),
        "receives_tanf": np.array([False, False, False, True, False, False]),
        "receives_housing_assistance": np.array(
            [False, True, False, False, True, False]
        ),
        "takes_up_housing_assistance_if_eligible": np.array(
            [True, True, False, True, True, False]
        ),
        "spm_unit_spm_universe_status": strings(["IN_UNIVERSE"] * 6),
        "spm_unit_energy_subsidy": np.zeros(6),
    }
    tables = {
        "person": pd.DataFrame(person),
        "household": pd.DataFrame(household),
        "tax_unit": pd.DataFrame(
            {
                "tax_unit_id": household_ids * 10,
                "tax_unit_spine": strings(household_spines),
                "filing_status_input": strings(["JOINT"] * 6),
                "takes_up_eitc": np.array([True, False, True, False, True, False]),
            }
        ),
        "spm_unit": pd.DataFrame(spm_unit),
        "family": pd.DataFrame({"family_id": household_ids * 1000}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": np.arange(1, persons + 1, dtype=np.int64)}
        ),
    }
    if not conditional:
        for entity, columns in _CONDITIONALLY_READ_COLUMNS.items():
            tables[entity] = tables[entity].drop(columns=list(columns))
    if asec_record_type:
        tables["household"]["H_TYPE"] = 1.0
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                np.array([120.0, 80.0, 45.5, 300.25, 12.0, 61.0]),
                WeightKind.CALIBRATED,
            )
        },
    )


def _check_outcome(check, frame) -> str:
    """A check's result, or the exception it raised, as comparable text."""

    from dataclasses import asdict, is_dataclass

    try:
        result = check(frame)
    except (Exception, SystemExit) as error:  # noqa: BLE001 - compared, not handled
        return f"raised {type(error).__name__}: {error}"
    if is_dataclass(result):
        result = asdict(result)
    return json.dumps(result, default=repr)


def _finalize_checks(module):
    from microcosm.build.us_runtime.hours_worked import (
        US_HOURS_WORKED_POOL_OUTPUT_COLUMNS,
        us_hours_worked_signal_gate,
    )
    from microcosm.build.us_runtime.puma_ladder import us_puma_ladder_gate

    def household_weights(frame):
        return np.asarray(frame.weights_for("household").values, dtype=np.float64)

    return {
        "local hours": lambda frame: module._local_hours_gate(
            frame, {"reviewed_engine_input_nulls": []}
        ),
        "PUMA ladder": lambda frame: us_puma_ladder_gate(
            frame.table("household"), household_weights(frame)
        ),
        "spine composition": lambda frame: module.spine_composition(
            frame.table("household"), frame.table("person"), household_weights(frame)
        ),
        "hours worked": lambda frame: us_hours_worked_signal_gate(
            frame, required_columns=US_HOURS_WORKED_POOL_OUTPUT_COLUMNS
        ),
        "take-up": lambda frame: with_declared_thresholds(
            module.acs_local_take_up_signal_gate, "us_local_take_up"
        )(frame),
        "immigration": lambda frame: module.acs_local_immigration_signal_gate(
            frame, time_period=module.PERIOD
        ),
        "work disability": lambda frame: module.acs_local_work_disability_signal_gate(
            frame, receipt=None, require_weeks_worked=False
        ),
        "income transfer": lambda frame: module.acs_local_income_transfer_signal_gate(
            frame, receipt=None
        ),
        "SSI disability": lambda frame: module.acs_local_ssi_disability_signal_gate(
            frame, receipt=None
        ),
        "SSI and Medicaid take-up": (
            lambda frame: with_declared_thresholds(
                module.acs_local_ssi_medicaid_take_up_signal_gate,
                "us_local_ssi_medicaid_take_up_finalize",
            )(frame, receipt=None)
        ),
        "receipt anchors": lambda frame: module.acs_local_receipt_anchor_signal_gate(
            frame, receipt=None
        ),
    }


def _package_checks(module):
    # The real SPM check: an autouse fixture in this module replaces the
    # module attribute with one that always passes.
    check_release_spm_measurement = _REAL_CHECK_RELEASE_SPM_MEASUREMENT

    return {
        "work experience": lambda frame: (
            module.require_us_occupation_and_work_experience_inputs(
                frame.table("person"), label="calibrated H5"
            )
        ),
        "SPM measurement, universe not an engine input": lambda frame: (
            check_release_spm_measurement(frame, engine_scopes_universe=False)
        ),
        "SPM measurement, universe an engine input": lambda frame: (
            check_release_spm_measurement(frame, engine_scopes_universe=True)
        ),
        "local hours": lambda frame: module._local_hours_gate(
            frame, {"reviewed_engine_input_nulls": []}
        ),
        "self-employment identity": lambda frame: (
            module._require_acs_self_employment_identity(frame)
        ),
    }


_FIXTURE_VARIANTS = {
    "stored": {"conditional": True},
    "not-stored": {"conditional": False},
    "asec-record-type": {"conditional": True, "asec_record_type": True},
}


def _step_columns_and_checks(module, step: str):
    if step == "finalize":
        return module._finalize_columns(), _finalize_checks(module)
    return module._package_columns(), _package_checks(module)


@requires_pytables
@pytest.mark.parametrize("variant", list(_FIXTURE_VARIANTS))
@pytest.mark.parametrize("step", ["finalize", "package"])
def test_finalize_and_package_checks_give_the_whole_loads_results(
    tmp_path, step, variant
) -> None:
    """Each check finalize or package runs gives, on the columns the step
    loads, exactly what it gives on the whole frame: the same result or the
    same refusal. A check that reads a stored column the step leaves out
    raises instead of reading it as absent, so a short column list fails here.
    """

    from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5

    module = _load_tool_module()
    path = tmp_path / "calibrated.h5"
    _write_frame_h5(path, _every_checked_column_frame(**_FIXTURE_VARIANTS[variant]))
    whole = load_legacy_calibrated_us_h5(path)
    columns, checks = _step_columns_and_checks(module, step)
    loaded = module._load_calibrated_columns(path, columns)
    # The step loads a strict subset of the stored person columns.
    assert set(loaded.table("person").columns) < set(whole.table("person").columns)
    assert "employment_income" not in set(loaded.table("person").columns)
    for name, check in checks.items():
        actual = _check_outcome(check, loaded)
        assert actual == _check_outcome(check, whole), name
        if name == "immigration":
            # Two identical evidence failures would also compare equal.
            details = json.loads(actual)["details"]["file"]["details"]
            cohort = details["evidence_derived_status_compatibility"]
            assert cohort["daca_rows"] == 1
            assert cohort["invalid_rows"] == 0
            assert details["humanitarian_draw_achieved"]


#: Listed columns whose absence no check's result on the comparison fixture
#: shows, per step and fixture variant, and why. Every other listed column the
#: fixture stores must change some check's result when the step does not
#: load it.
_CHANNEL_FALLBACK = (
    "the SPM check reads it only when household_spine is not stored, and the "
    "fixture stores household_spine"
)
_AFTER_RECORD_TYPE_REFUSAL = (
    "the SPM check refuses the stored ASEC record-type field before it reads this"
)
#: The ESI employer-premium gates list these, and this fixture stores no
#: premium columns, so no gate reads them here; the dedicated test
#: (``test_the_esi_premium_gates_give_the_whole_loads_verdicts``) covers them.
_ESI_GATES_ONLY = dict.fromkeys(
    (
        "person_tax_unit_id",
        "person_support_channel",
        "person_source_id",
        "person_support_clone_index",
    ),
    "the ESI employer-premium gates read it, and the fixture stores no premium",
)
_COLUMNS_THE_FIXTURE_DOES_NOT_EXERCISE = {
    ("finalize", "stored"): _ESI_GATES_ONLY,
    ("finalize", "asec-record-type"): _ESI_GATES_ONLY,
    ("package", "stored"): {"household_support_channel": _CHANNEL_FALLBACK},
    ("package", "asec-record-type"): {
        "household_support_channel": _CHANNEL_FALLBACK,
        "SPM_ID": _AFTER_RECORD_TYPE_REFUSAL,
        "spm_unit_spm_universe_status": _AFTER_RECORD_TYPE_REFUSAL,
    },
}


@requires_pytables
def test_the_esi_premium_gates_give_the_whole_loads_verdicts(
    tmp_path, esi_lane_frame
) -> None:
    """Finalize loads only the listed columns, and the two ESI employer-premium
    gates (microcosm#454) give on them exactly the verdict they give on the
    whole file: their raw ASEC fields, wages, premium and source ids are all
    listed. A missing one raises or changes the verdict."""

    from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5

    module = _load_tool_module()
    path = tmp_path / "calibrated.h5"
    _write_frame_h5(path, esi_lane_frame)
    whole = load_legacy_calibrated_us_h5(path)
    columns = module._finalize_columns()
    loaded = module._load_calibrated_columns(
        path, columns, module._finalize_column_prefixes()
    )
    # The listed columns are a strict subset of the stored person columns.
    assert set(loaded.table("person").columns) < set(whole.table("person").columns)

    def verdicts(frame):
        return [
            module.acs_local_esi_premium_gate_payload(gate)
            for gate in (
                module.acs_local_esi_premium_signal_gate(frame),
                module.acs_local_esi_premium_anchor_gate(
                    frame, time_period=module.PERIOD
                ),
            )
        ]

    assert verdicts(loaded) == verdicts(whole)


@requires_pytables
@pytest.mark.parametrize("variant", ["stored", "asec-record-type"])
@pytest.mark.parametrize("step", ["finalize", "package"])
def test_the_comparison_fixture_exercises_every_listed_column(
    tmp_path, step, variant
) -> None:
    """Leaving any listed column out of the step's load changes some check's
    result (or raises), so the comparison above would catch a short list for
    every column the fixture stores, including columns read only through
    ``table.columns``, which the unloaded-column guard does not see."""

    from microcosm.build.us_runtime.h5_io import load_legacy_calibrated_us_h5

    module = _load_tool_module()
    path = tmp_path / "calibrated.h5"
    _write_frame_h5(path, _every_checked_column_frame(**_FIXTURE_VARIANTS[variant]))
    whole = load_legacy_calibrated_us_h5(path)
    columns, checks = _step_columns_and_checks(module, step)
    expected = {name: _check_outcome(check, whole) for name, check in checks.items()}
    unexercised = []
    for entity, listed in columns.items():
        for column in listed:
            if column not in whole.table(entity).columns:
                continue
            shorter = {
                **columns,
                entity: tuple(name for name in listed if name != column),
            }
            loaded = module._load_calibrated_columns(path, shorter)
            if all(
                _check_outcome(check, loaded) == expected[name]
                for name, check in checks.items()
            ):
                unexercised.append(column)
    assert set(unexercised) == set(
        _COLUMNS_THE_FIXTURE_DOES_NOT_EXERCISE[step, variant]
    )


@requires_pytables
def test_finalize_loads_every_stored_congressional_district_plan(tmp_path) -> None:
    """The block-location check reads one column per congressional district
    plan the ladder carries; finalize loads every stored plan column."""

    module = _load_tool_module()
    frame = _every_checked_column_frame(conditional=True)
    path = tmp_path / "calibrated.h5"
    tables = {entity: frame.table(entity) for entity in frame.entities}
    tables["household"] = tables["household"].assign(
        congressional_district_geoid__cd118="0601"
    )
    from microcosm.frame import US_SCHEMA, Frame

    _write_frame_h5(
        path,
        Frame(tables, US_SCHEMA, {"household": frame.weights_for("household")}),
    )
    loaded = module._load_calibrated_columns(
        path, module._finalize_columns(), module._finalize_column_prefixes()
    )
    assert "congressional_district_geoid__cd118" in loaded.table("household")


# ---------------------------------------------------------------------------
# Each stage's memory footprint and CPU time (microcosm.build.stage_resource_use)
# ---------------------------------------------------------------------------

#: The checkpoint file each stage's resource use is kept in until ``package``
#: writes it to the manifests; stages may run in separate invocations.
_STAGE_RESOURCE_USE_FILE = "stage_resource_use.json"
_LOCAL_STAGE_FIGURES = (
    "tree_peak_footprint_bytes",
    "main_process_peak_footprint_bytes",
    "largest_child_peak_footprint_bytes",
    "main_and_largest_child_peak_footprint_bytes",
    "tree_cpu_user_seconds",
    "tree_cpu_system_seconds",
    "footprint_readings",
    "wall_seconds",
)


def _local_stage_entry(stage_id: str, run_id: str = "earlier-run") -> dict:
    return {
        "run_id": run_id,
        "stage_id": stage_id,
        "status": "completed",
        **{name: 1 for name in _LOCAL_STAGE_FIGURES},
    }


def _run_local_main_with_stubbed_stages(
    module, monkeypatch, checkpoint, stages, *, materialize=None
):
    """Run ``main`` for ``stages`` with each stage's work replaced by nothing,
    or materialize's by ``materialize`` when given."""

    # hh_chunk, sample_fraction and the staging file (whose summary records
    # any household cap), which the parser always gives, size the run's
    # resource plan (tracker tasks 1.8 · 4 and 2.6 · 1).
    args = SimpleNamespace(
        stages=list(stages),
        checkpoint_dir=checkpoint,
        hh_chunk=40_000,
        sample_fraction=1.0,
        staging_h5=checkpoint.parent / "staging.h5",
        staging_summary=None,
    )
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)
    for name in (
        "do_materialize",
        "do_calibrate",
        "do_qa",
        "do_finalize",
        "do_package",
    ):
        # The package stage is also handed the resource plans its manifests
        # record.
        monkeypatch.setattr(module, name, lambda stage_args, **options: None)
    if materialize is not None:
        monkeypatch.setattr(module, "do_materialize", materialize)
    return module.main([])


def test_each_stage_s_resource_use_reaches_its_end_event_and_the_checkpoint(
    tmp_path: Path, monkeypatch, fake_telemetry_emitters
) -> None:
    module = _load_tool_module()
    checkpoint = tmp_path / "ckpt"

    assert (
        _run_local_main_with_stubbed_stages(
            module, monkeypatch, checkpoint, ["materialize", "calibrate"]
        )
        == 0
    )

    [emitter] = fake_telemetry_emitters
    ended = {
        event["stage_id"]: event["details"]
        for event in emitter.events
        if event["event_type"] == "stage" and event["status"] == "completed"
    }
    assert set(ended) == {"materialize", "calibrate"}
    for details in ended.values():
        assert set(_LOCAL_STAGE_FIGURES) <= set(details)
    entries = json.loads((checkpoint / _STAGE_RESOURCE_USE_FILE).read_text())
    assert [(entry["stage_id"], entry["status"]) for entry in entries] == [
        ("materialize", "completed"),
        ("calibrate", "completed"),
    ]
    assert {entry["run_id"] for entry in entries} == {emitter.run.run_id}


def test_a_stage_run_again_replaces_its_entry_and_those_of_later_stages(
    tmp_path: Path, monkeypatch, fake_telemetry_emitters
) -> None:
    """The checkpoint describes the stages that made its current files: a stage
    run again replaces them, and the files of every stage after it."""
    module = _load_tool_module()
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / _STAGE_RESOURCE_USE_FILE).write_text(
        json.dumps(
            [
                _local_stage_entry("materialize"),
                _local_stage_entry("calibrate"),
                _local_stage_entry("qa"),
            ]
        )
    )

    _run_local_main_with_stubbed_stages(module, monkeypatch, checkpoint, ["calibrate"])

    [emitter] = fake_telemetry_emitters
    entries = json.loads((checkpoint / _STAGE_RESOURCE_USE_FILE).read_text())
    assert [(entry["stage_id"], entry["run_id"]) for entry in entries] == [
        ("materialize", "earlier-run"),
        ("calibrate", emitter.run.run_id),
    ]


def test_materialize_s_pools_report_to_telemetry_as_progress_of_the_stage(
    tmp_path: Path, monkeypatch, fake_telemetry_emitters
) -> None:
    """Tracker task 3.1 · 2: ``main`` hands materialize a function that sends
    a local-area pool's record as progress of the ``materialize`` stage,
    under ``pool_records`` by the pool's stage name, as every US pool reports
    and as the per-stage cost model's reader reads it, while the stage stays
    open and still ends once with its figures."""
    from microcosm.build.stage_cost_readings import POOL_RECORDS_DETAIL

    module = _load_tool_module()
    checkpoint = tmp_path / "ckpt"
    plan = {"stage": "materialize_chunks", "mode": "pooled", "workers": 3}
    pool = {"units_completed": 4, "peak_worker_memory_bytes": 7 * 2**30}

    def materialize(stage_args, *, report_pool) -> None:
        report_pool("materialize_chunks", {"plan": plan})
        report_pool("materialize_chunks", {"plan": plan, "pool": pool})

    assert (
        _run_local_main_with_stubbed_stages(
            module, monkeypatch, checkpoint, ["materialize"], materialize=materialize
        )
        == 0
    )

    [emitter] = fake_telemetry_emitters
    reports = [
        event
        for event in emitter.events
        if event["event_type"] == "stage" and "pool_records" in event["details"]
    ]
    assert POOL_RECORDS_DETAIL == "pool_records"
    assert [(event["stage_id"], event["status"]) for event in reports] == [
        ("materialize", "progress"),
        ("materialize", "progress"),
    ]
    assert [event["details"]["pool_records"] for event in reports] == [
        {"materialize_chunks": {"plan": plan}},
        {"materialize_chunks": {"plan": plan, "pool": pool}},
    ]
    [ended] = [
        event
        for event in emitter.events
        if event["event_type"] == "stage"
        and event["stage_id"] == "materialize"
        and event["status"] == "completed"
    ]
    assert set(_LOCAL_STAGE_FIGURES) <= set(ended["details"])


def test_a_pool_report_telemetry_cannot_take_is_a_warning(capsys) -> None:
    """A pool's record is run metadata: when telemetry raises, the stage
    goes on with a warning that names the pool."""
    module = _load_tool_module()

    class RefusingTelemetry:
        def transition_stage(self, *arguments, **options) -> None:
            raise RuntimeError("the emitter has stopped")

    module._report_local_pool(
        RefusingTelemetry(), "medicaid_eligibility", {"plan": {"mode": "pooled"}}
    )

    error = capsys.readouterr().err
    assert "medicaid_eligibility" in error
    assert "the emitter has stopped" in error


def test_package_records_each_stage_s_resource_use_in_both_manifests(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    entries = [_local_stage_entry(stage) for stage in ("materialize", "calibrate")]
    (args.checkpoint_dir / _STAGE_RESOURCE_USE_FILE).write_text(json.dumps(entries))

    result = module.do_package(args)

    release_dir = Path(result["release_dir"])
    expected = {
        "memory_measure": "footprint",
        "reading_interval_seconds": 0.5,
        "stages": entries,
    }
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert build_manifest.get("stage_resource_use") == expected
    # The build-folder layout moves the build object's fields to the release
    # manifest's top level (microcosm#1570), as it moves the others.
    assert release_manifest.get("stage_resource_use") == expected


def test_package_without_recorded_stages_records_an_empty_list(
    tmp_path: Path, monkeypatch
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )

    result = module.do_package(args)

    build_manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    assert build_manifest.get("stage_resource_use", {}).get("stages") == []


def test_a_malformed_checkpoint_entry_file_stops_no_stage(
    tmp_path: Path, monkeypatch, fake_telemetry_emitters, capsys
) -> None:
    """The entries are run metadata: a file that can't be read warns, and the
    stage runs and records its entry afresh."""
    module = _load_tool_module()
    checkpoint = tmp_path / "ckpt"
    checkpoint.mkdir()
    (checkpoint / _STAGE_RESOURCE_USE_FILE).write_text("{not json")

    assert (
        _run_local_main_with_stubbed_stages(
            module, monkeypatch, checkpoint, ["materialize"]
        )
        == 0
    )

    entries = json.loads((checkpoint / _STAGE_RESOURCE_USE_FILE).read_text())
    assert [entry["stage_id"] for entry in entries] == ["materialize"]
    assert _STAGE_RESOURCE_USE_FILE in capsys.readouterr().err


def test_package_with_a_malformed_entry_file_records_no_stages(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    module = _load_tool_module()
    args = _package_evidence_args(
        module,
        tmp_path,
        monkeypatch,
        hours_report={"passed": True, "failures": [], "detail": {}},
    )
    (args.checkpoint_dir / _STAGE_RESOURCE_USE_FILE).write_text("[1, 2")

    result = module.do_package(args)

    build_manifest = json.loads(
        (Path(result["release_dir"]) / "build_manifest.json").read_text()
    )
    assert build_manifest["stage_resource_use"]["stages"] == []
    assert _STAGE_RESOURCE_USE_FILE in capsys.readouterr().err


# ---------------------------------------------------------------------------
# What materialize writes (tracker task 3.1 · 4)
# ---------------------------------------------------------------------------

#: Each configuration of the stage the outputs are recorded for: its sample
#: fraction, its MICROCOSM_LOCAL_MATERIALIZE_WORKERS setting, whether it is a
#: county run, and its --hh-chunk, which splits each take-up view of the
#: sample into two batches and its households into several chunks: a pool of
#: one batch or chunk would run in the materialize process. The pooled runs
#: keep to these few batches and chunks: a worker is replaced after two.
_MATERIALIZE_CONFIGURATIONS = {
    "f001": (0.01, "serial", False, 1),
    "f004": (0.04, "serial", False, 5),
    "f010": (0.10, "serial", False, 15),
    "f025": (0.25, "serial", False, 40),
    "f100": (1.0, "serial", False, 150),
    "f001-1-worker": (0.01, "1", False, 1),
    "f001-2-workers": (0.01, "2", False, 1),
    "f001-3-workers": (0.01, "3", False, 1),
    "f100-1-worker": (1.0, "1", False, 150),
    "f100-2-workers": (1.0, "2", False, 150),
    "f100-3-workers": (1.0, "3", False, 150),
    # The county AGI pass splits the sample's 100 households into chunks of
    # 40 (each one batch): the first holds donor households only.
    "county-f025": (0.25, "serial", True, 40),
}
_COUNTY_CONFIGURATION = "county-f025"

#: The files of the checkpoint directory compared, by how they are read.
_MATERIALIZE_ARRAY_FILES = (
    "acs_local_ssi_medicaid_take_up.npz",
    "acs_local_aca_take_up.npz",
    "acs_local_snap_take_up.npz",
    "target_matrix.npz",
)
_MATERIALIZE_JSON_FILES = (
    "held_back_columns.json",
    "reviewed_null_fills.json",
    "target_registry.json",
    "target_roles.json",
)
_COUNTY_ARRAY_FILES = ("county_validation_measures.npz",)
_COUNTY_JSON_FILES = (
    "county_support.json",
    "county_surface.json",
    "county_validation.json",
)
#: The take-up receipts' entries that describe the run rather than its result.
_TAKE_UP_RUN_METADATA = ("engine_runs", "stage_wall_s", "peak_rss_gb")


@pytest.fixture(scope="module")
def materialize_staging(tmp_path_factory) -> Path:
    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    return stand_ins.write_staging(
        tmp_path_factory.mktemp("materialize_staging"), stand_ins.staging_frame()
    )


def _sha256_of_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _arrays_sha256(path: Path) -> str:
    """SHA-256 of each array's name, dtype, shape and bytes, in name order."""

    digest = hashlib.sha256()
    with np.load(path, allow_pickle=False) as arrays:
        for name in sorted(arrays.files):
            values = arrays[name]
            digest.update(f"{name}|{values.dtype.str}|{values.shape}".encode())
            digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def _lean_tables_sha256(path: Path) -> str:
    """SHA-256 of the lean checkpoint's decoded tables: each table's columns,
    dtypes, row labels and values. The file's bytes hold write times."""

    digest = hashlib.sha256()
    with pd.HDFStore(path, mode="r") as store:
        for key in sorted(store.keys()):
            table = store[key]
            frame = table.to_frame() if isinstance(table, pd.Series) else table
            digest.update(
                json.dumps(
                    [key, [str(column) for column in frame.columns]]
                    + [str(dtype) for dtype in frame.dtypes]
                ).encode()
            )
            digest.update(
                pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
            )
    return digest.hexdigest()


def _materialize_output_digests(checkpoint_dir: Path, *, county: bool) -> dict:
    digests = {}
    array_files = _MATERIALIZE_ARRAY_FILES + (_COUNTY_ARRAY_FILES if county else ())
    json_files = _MATERIALIZE_JSON_FILES + (_COUNTY_JSON_FILES if county else ())
    for name in array_files:
        digests[name] = _arrays_sha256(checkpoint_dir / name)
    for name in json_files:
        digests[name] = _sha256_of_json(json.loads((checkpoint_dir / name).read_text()))
    digests["target_frame_lean.h5"] = _lean_tables_sha256(
        checkpoint_dir / "target_frame_lean.h5"
    )
    identity = json.loads((checkpoint_dir / "run_identity.json").read_text())
    for key in (
        "acs_local_ssi_medicaid_take_up",
        "acs_local_aca_take_up",
        "acs_local_snap_take_up",
    ):
        receipt = copy.deepcopy(identity[key])
        for entry in _TAKE_UP_RUN_METADATA:
            receipt["engine_prepass"].pop(entry, None)
        digests[key] = _sha256_of_json(receipt)
    return digests


@functools.lru_cache(maxsize=1)
def _county_surface_tests():
    """The county surface tests, for their county fact and state row builders."""

    path = (
        _TEST_PATHS.tests / "engine_free" / "us" / "test_us_acs_local_county_surface.py"
    )
    spec = importlib.util.spec_from_file_location("county_surface_rows", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


#: Each county's ACS household count in the county configuration.
_COUNTY_ACS_HOUSEHOLDS = {
    "06001": 4_973,
    "06003": 1_728,
    "36001": 3_385,
    "36003": 2_353,
}


def _county_acs_values(households: int) -> dict:
    """One county's ACS table values, computed from its household count.

    The county tests' own helper draws them with NumPy's ``multinomial``, which
    returns other counts on Linux than on macOS, so a digest of them would
    hold on one of the two only.
    """

    in_each_bracket, left_over = divmod(households, 16)
    return {
        "households": households,
        "earning_households": households * 3 // 4,
        "earnings": households * 60_000,
        "income": households * 80_000,
        "brackets": [in_each_bracket + (index < left_over) for index in range(16)],
        "median": 70_000 + households,
        "population": households * 5 // 2,
    }


def _county_admin_surface(module, monkeypatch):
    """The compile's surface for a county run: each state's SOI return count
    and AGI, the county tier on them, and the ladder's populations."""

    from microcosm.build.us_runtime import county_facts as county_facts_module
    from microcosm.calibrate import TargetRegistry
    from test_support.microcosm_build import us_county_tier as tier
    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    rows_module = _county_surface_tests()
    counties = sorted(stand_ins.COUNTY_POPULATIONS)
    codes = [f"{county:05d}" for county in counties]
    parents = [
        rows_module._state_spec(measure, value, state=state)
        for state in ("06", "36")
        for measure, value in (("return_count", 400.0), ("adjusted_gross_income", 4e7))
    ]
    county_rows = (
        *(
            rows_module._fact(code, measure, value)
            for measure in ("return_count", "adjusted_gross_income")
            for code, value in zip(codes, (3.0, 1.0, 3.0, 1.0), strict=True)
        ),
        *rows_module._production()._acs_rows(
            codes,
            values={
                code: _county_acs_values(_COUNTY_ACS_HOUSEHOLDS[code]) for code in codes
            },
        ),
    )
    pin = rows_module.load_us_chronicle_county_facts_pin()

    def county_facts(path, **_kwargs):
        return SimpleNamespace(
            rows=county_rows,
            receipt=lambda: {
                "path": "county_facts.jsonl",
                "facts_sha256": pin.facts_sha256,
                "row_count": len(county_rows),
            },
        )

    monkeypatch.setattr(county_facts_module, "load_us_county_facts", county_facts)
    monkeypatch.setattr(
        module.county_surface,
        "county_puma_overlaps",
        lambda _path, _column="county_fips": stand_ins.COUNTY_OVERLAPS,
    )
    populations = {
        "state": {6: 4_000.0, 36: 4_000.0},
        "county": dict(stand_ins.COUNTY_POPULATIONS),
    }
    population_specs = module.population_target_specs(
        ["pop_state_06", "pop_state_36", *(f"pop_county_{code}" for code in codes)],
        [
            4_000.0,
            4_000.0,
            *(stand_ins.COUNTY_POPULATIONS[county] for county in counties),
        ],
    )

    def admin_surface(_feed, _families, *, county_facts=None, **_kwargs):
        soi, acs = tier.tier(parents, county_facts.rows)
        specs = [*parents, *soi.specs, *acs.specs]
        return module.AdminSurface(
            TargetRegistry(specs, country="us"),
            [],
            {},
            compiled_registry=TargetRegistry(specs, country="us"),
            county_facts=county_facts,
            county_receipts={"soi": soi.receipt, "households": acs.receipt},
            population_specs=population_specs,
            populations=populations,
        )

    return admin_surface, pin


def _state_admin_surface(module):
    """The compile's surface for a state and district run: two invented state
    rows and the ladder's populations."""

    from microcosm.calibrate import TargetRegistry, TargetSpec

    specs = [
        TargetSpec(
            name=name,
            entity="household",
            measure=name,
            value=value,
            period=2024,
            source="invented state targets",
            family="usda_snap",
            metadata={"state_fips": state, "ledger_geography_level": "state"},
        )
        for name, state, value in (
            ("persons_06", "06", 2_000.0),
            ("medicare_36", "36", 300.0),
        )
    ]
    population_specs = module.population_target_specs(
        ["pop_state_06", "pop_state_36", "pop_cd_0601", "pop_cd_3601"],
        [4_000.0] * 4,
    )
    surface = module.AdminSurface(
        TargetRegistry(list(specs), country="us"),
        [],
        {},
        compiled_registry=TargetRegistry(list(specs), country="us"),
        population_specs=population_specs,
        populations={
            "state": {6: 4_000.0, 36: 4_000.0},
            "cd": {601: 4_000.0, 3601: 4_000.0},
        },
    )
    return lambda *_args, **_kwargs: surface


def _run_materialize_for_outputs(
    monkeypatch,
    staging: Path,
    checkpoint_dir: Path,
    configuration: str | None,
    *,
    settings: tuple[float, str, bool, int] | None = None,
    prepare=None,
) -> dict:
    """Run ``do_materialize`` on the staging fixture with the stand-in engines.

    Returns the digests of what it wrote and, in a county run, of the
    household AGI the county AGI pass handed to minimum support.
    ``settings`` replaces the configuration's fraction, workers setting,
    county setting and ``--hh-chunk``; ``prepare`` is called with the loaded
    tool just before ``do_materialize`` runs.
    """

    from microcosm.build import stage_cost_model
    from microcosm.build import worker_pool as worker_pool_module
    from microcosm.build.pool_planner import LOCAL_AREA_STAGES
    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    fraction, workers, county, hh_chunk = (
        _MATERIALIZE_CONFIGURATIONS[configuration] if settings is None else settings
    )
    # Not _load_tool_module: a pool worker loads the tool afresh and compares the
    # engine it finds installed with the one this process does.
    module = load_tool_module()
    # Loading the tool puts tools/ on the import path.
    import build_us_fiscal_refresh_release as fiscal

    directory = staging.parent
    argv = [
        "--stage",
        "materialize",
        "--staging-h5",
        str(staging),
        "--feed",
        str(directory / "facts.jsonl"),
        "--ladder",
        str(directory / "ladder.npz"),
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--sample-fraction",
        str(fraction),
        "--hh-chunk",
        str(hh_chunk),
        "--batch",
        str(hh_chunk),
    ]
    if county:
        admin_surface, pin = _county_admin_surface(module, monkeypatch)
        argv += [
            "--feed-sha256",
            hashlib.sha256((directory / "facts.jsonl").read_bytes()).hexdigest(),
            "--county-facts",
            str(directory / "county_facts.jsonl"),
            "--county-facts-sha256",
            pin.facts_sha256,
            "--families",
            "soi",
            "--soi-mode",
            "state_county",
            "--geographies",
            "state,county",
            "--county-min-support",
            "2",
        ]
    else:
        admin_surface = _state_admin_surface(module)
        argv += ["--geographies", "state,cd"]
    args = module._parse_args(argv)
    monkeypatch.setattr(module, "state_admin_surface", admin_surface)
    monkeypatch.setattr(module, "population_ladder_input", lambda *_a, **_k: None)
    monkeypatch.setattr(module, "require_one_label_per_geography", lambda *_a: None)
    # The staging summary's receipts of earlier staging steps are not what
    # this test records.
    for check in (
        "_require_local_immigration",
        "_require_local_work_disability",
        "_require_local_income_transfer",
        "_require_local_dependent_income",
        "_require_local_ssi_disability",
        "_require_local_receipt_anchors",
        "_require_local_spm_units",
        # This fixture's staging has no pension columns.
        "_require_local_pensions",
        "_require_staging_engine",
    ):
        monkeypatch.setattr(module, check, lambda *_a, **_k: None)
    monkeypatch.setattr(
        module,
        "_compiled_fiscal_registry",
        lambda *_a, **_k: (SimpleNamespace(specs=[]), []),
    )
    monkeypatch.setattr(
        module,
        "acs_local_ssi_medicaid_take_up_targets",
        lambda *_a, **_k: copy.deepcopy(stand_ins.SSI_MEDICAID_TARGETS),
    )
    monkeypatch.setattr(
        module,
        "acs_local_aca_take_up_targets",
        lambda *_a, **_k: copy.deepcopy(stand_ins.ACA_TARGET_TABLES),
    )
    monkeypatch.setattr(
        module,
        "acs_local_snap_take_up_targets",
        lambda *_a, **_k: copy.deepcopy(stand_ins.SNAP_TARGETS),
    )
    stand_ins.install_policyengine_us(monkeypatch)
    stand_ins.install_stand_ins(fiscal, monkeypatch)
    monkeypatch.setattr(module, "_soi_agi_batch", stand_ins.soi_agi_batch)
    household_agi = []
    county_agi_pass = module._household_agi

    def recorded_household_agi(*arguments, **options):
        agi = county_agi_pass(*arguments, **options)
        household_agi.append(np.array(agi, copy=True))
        return agi

    monkeypatch.setattr(module, "_household_agi", recorded_household_agi)
    # Pools read this machine's free memory before each batch and worker
    # start; psutil, which reads it, is not installed in the engine-free job.
    monkeypatch.setattr(worker_pool_module, "_free_memory_bytes", lambda: 2**40)
    # With no room for one worker the planner runs a pool's work in this
    # process (tracker task 3.1 · 2), so the pools are planned for a machine
    # of 64 GiB and 8 cores with no build recorded in its cost model, whatever
    # this machine and the packaged model hold.
    monkeypatch.setattr(
        module,
        "_LocalPoolPlanning",
        functools.partial(
            module._LocalPoolPlanning,
            model=stage_cost_model.read_stage_cost_model_document(
                {
                    "kind": stage_cost_model.MODEL_KIND,
                    "schema_version": stage_cost_model.SCHEMA_VERSION,
                    "runs_kept": stage_cost_model.RUNS_KEPT,
                    "entries": [],
                }
            ),
            total_memory_bytes=64 * 2**30,
            usable_cores=8,
        ),
    )
    chunks_stage = LOCAL_AREA_STAGES[module.MATERIALIZE_CHUNKS_STAGE]
    monkeypatch.setenv(chunks_stage.workers_setting, workers)
    stand_ins.reset_changes()
    if prepare is not None:
        prepare(module)
    module.do_materialize(args, worker_setup=stand_ins.install_stand_ins_in_worker)
    digests = _materialize_output_digests(checkpoint_dir, county=county)
    if county:
        (agi,) = household_agi
        digests["household_agi"] = hashlib.sha256(
            np.ascontiguousarray(agi, dtype=np.float64).tobytes()
        ).hexdigest()
    return digests


#: The digests of each serial configuration's outputs, recorded on main at
#: e97a918a7 with this test's stand-ins, before the take-up steps'
#: callables took a mask and columns. A pooled configuration writes what
#: the serial one of its fraction and --hh-chunk writes.
_MATERIALIZE_OUTPUT_DIGESTS: dict[str, dict[str, str]] = {
    "f001": {
        "acs_local_aca_take_up": (
            "404c3b682fdc5f76fb3959dcad70127510ba480f313eb141ba81315fc823d794"
        ),
        "acs_local_aca_take_up.npz": (
            "d4a0343f91f91cd369c817f02aa3c335e1c5c99e9e398ea7b8c955d22f81c761"
        ),
        "acs_local_snap_take_up": (
            "e92803a87157d694ef76b2a353c418fc93d2fab4e019f795ade6287b84b5a6cf"
        ),
        "acs_local_snap_take_up.npz": (
            "b7f9d743b927a2119ad0fc33c5b36f858b6c4197816c97b47c1c0d76791e8db4"
        ),
        "acs_local_ssi_medicaid_take_up": (
            "516d16035652e9174b7ac7670ae0087e10930bb9a4aeafb75287bcdfcc0f863c"
        ),
        "acs_local_ssi_medicaid_take_up.npz": (
            "9ff4f958f7379d68ebcbf17c451b261bcad3b1ce196d3d3995f04f76ce4a95cf"
        ),
        "held_back_columns.json": (
            "9ca5bf57cf61e854ef493b3414d1e7c716988e4fc714837da2203b85ab48e480"
        ),
        "reviewed_null_fills.json": (
            "9e3878dc338f9e519c77c25e7f930eef4fee145385517cb38a2e8a74b995dbc0"
        ),
        "target_frame_lean.h5": (
            "bef33c2678dda2814631cc27bdae5bd7aad319aa33c258bf73d9be965c687972"
        ),
        "target_matrix.npz": (
            "37a61b2847bec46bf545b3f6176e2c24bc3dd1ce809a501b5b6c4f3c52eb47a9"
        ),
        "target_registry.json": (
            "b014a6b19f950d9e12f7dfea7bb878c3a46f1006dfcd60cf4ff28bd2babcb8e9"
        ),
        "target_roles.json": (
            "b48ccef44d78dbb91a01ec01fa637c1e5aa79dd328560cea74536a24cf3a2669"
        ),
    },
    "f004": {
        "acs_local_aca_take_up": (
            "9f129a866b5aa65463f49b1c180e4523300b0fca094770fdaa59c87c7bf2536d"
        ),
        "acs_local_aca_take_up.npz": (
            "eb9aaaa659cdf0a84b6036ef18c232557c269b1524b770aad36c31348c58bcaf"
        ),
        "acs_local_snap_take_up": (
            "ed70c3f2fa8d9f1781ec1ade5a64f06e10bde28af66b2b34911a36c61e937039"
        ),
        "acs_local_snap_take_up.npz": (
            "3a3bef80141420f7c752c609e6ebe6ebbb2ef278b30854f99f27eebcca990de6"
        ),
        "acs_local_ssi_medicaid_take_up": (
            "bd28de5af4182a38a885670ba0ec93954efceac31c16de0d5f14faff72bc7c25"
        ),
        "acs_local_ssi_medicaid_take_up.npz": (
            "99408e5ad55a5821a44427c86f6b24c936e7555afe388acb3ee039b14519d399"
        ),
        "held_back_columns.json": (
            "9ca5bf57cf61e854ef493b3414d1e7c716988e4fc714837da2203b85ab48e480"
        ),
        "reviewed_null_fills.json": (
            "1680493afc77ca4e7f2f5195ac8730bd00d9405ec4f444000accc8bddf5ff03c"
        ),
        "target_frame_lean.h5": (
            "fc889eb3dff1d97c3b911aabcb6891274e50a95e3df028a958e46768d4b34701"
        ),
        "target_matrix.npz": (
            "55e6700a5c94335ed6d27f5e28dca1c2ae386019cc501e18c22d26b83d89da43"
        ),
        "target_registry.json": (
            "b014a6b19f950d9e12f7dfea7bb878c3a46f1006dfcd60cf4ff28bd2babcb8e9"
        ),
        "target_roles.json": (
            "b48ccef44d78dbb91a01ec01fa637c1e5aa79dd328560cea74536a24cf3a2669"
        ),
    },
    "f010": {
        "acs_local_aca_take_up": (
            "1839cad6fd12ad66c77e1b435f22b35ebc19f226a0ff24a8b94351d864e0e26e"
        ),
        "acs_local_aca_take_up.npz": (
            "92471f51147d193aebfdc39a792552461460961289106b398b8aecad0af062fc"
        ),
        "acs_local_snap_take_up": (
            "6cd3cd629306d7ee76c0e05870064588a442a47dfb63f38988beb6e5791aa82a"
        ),
        "acs_local_snap_take_up.npz": (
            "596cd3a208db3940eba2ff608c7e1676c9117db3b0fe2454d6df40d66f51a6f2"
        ),
        "acs_local_ssi_medicaid_take_up": (
            "2dc42d6c9fce4fb74fb06a8ad9ce26b50fc1705f024f166eb53cb8a66c174a5b"
        ),
        "acs_local_ssi_medicaid_take_up.npz": (
            "e68d7c9d4863f7145e0119ed7be839909a591d5925e08090dc9c0f727cf8f1af"
        ),
        "held_back_columns.json": (
            "9ca5bf57cf61e854ef493b3414d1e7c716988e4fc714837da2203b85ab48e480"
        ),
        "reviewed_null_fills.json": (
            "2bb61025b2ebc91a7284eb375aa3f6dfcf33de12cd23883b7428ef8c509c56b8"
        ),
        "target_frame_lean.h5": (
            "1c6cef22aa8055e23d4b582c1ad39f21d20ab395638177c10754ce895a8c1513"
        ),
        "target_matrix.npz": (
            "383b1f468f66e9b694e9db2800fba574fbb2f5a661608c7900c32bdfee1b8063"
        ),
        "target_registry.json": (
            "b014a6b19f950d9e12f7dfea7bb878c3a46f1006dfcd60cf4ff28bd2babcb8e9"
        ),
        "target_roles.json": (
            "b48ccef44d78dbb91a01ec01fa637c1e5aa79dd328560cea74536a24cf3a2669"
        ),
    },
    "f025": {
        "acs_local_aca_take_up": (
            "2b73a267633efd644289bcbe6b3f9d21ca069314b872476c62a526d66e0c42c6"
        ),
        "acs_local_aca_take_up.npz": (
            "eef0ad69a13871879fc4c5146c4a24778682284ef991989ff77a848a90e67de5"
        ),
        "acs_local_snap_take_up": (
            "ca5fb19bca7dfcf75c7b8e202f2194d244510e41fd6094b73368816fff217188"
        ),
        "acs_local_snap_take_up.npz": (
            "af68d5b2a618d5dc8c9a65bf15b1eea6d464fa15b47ef60957938c710a0e25b1"
        ),
        "acs_local_ssi_medicaid_take_up": (
            "4bc4f9cffe4d7be7545e9615ec2875486d222bbafc032ea82074d864c356e7c8"
        ),
        "acs_local_ssi_medicaid_take_up.npz": (
            "d3a45adb88eda7af2ed090c1a3f775c7936eb0ec5cc7722e6c376ec174b40c3b"
        ),
        "held_back_columns.json": (
            "9ca5bf57cf61e854ef493b3414d1e7c716988e4fc714837da2203b85ab48e480"
        ),
        "reviewed_null_fills.json": (
            "4aa1205411b8f1e04576884bcb812619923f797c62d9483b45b03c8fd6f31251"
        ),
        "target_frame_lean.h5": (
            "262e9d0c0b04cd34c8631cbf3cd4b6c152083ebaed3a439b6810006ad07db5b7"
        ),
        "target_matrix.npz": (
            "3758eb0675d59263a4f4352e663f8a9421158e21c5060c949fac5eb81dda04a2"
        ),
        "target_registry.json": (
            "b014a6b19f950d9e12f7dfea7bb878c3a46f1006dfcd60cf4ff28bd2babcb8e9"
        ),
        "target_roles.json": (
            "b48ccef44d78dbb91a01ec01fa637c1e5aa79dd328560cea74536a24cf3a2669"
        ),
    },
    "f100": {
        "acs_local_aca_take_up": (
            "a14b0adcefb1d17c7a0c7aa840a7a92f1f73606e558aee9b5dfc1314d9622109"
        ),
        "acs_local_aca_take_up.npz": (
            "3412a852942d07c678374632659eefb1b95f19b0872f1a99071b78496b22e830"
        ),
        "acs_local_snap_take_up": (
            "6f8635668c45910f126c776bd900583a9d0b48828f39049a2352951a18187748"
        ),
        "acs_local_snap_take_up.npz": (
            "7ad83b2e937865be2fe0565f3a42f251bebef5b821703622d51e867099ba3008"
        ),
        "acs_local_ssi_medicaid_take_up": (
            "518ec24f889d7ce8a21dd3f2f1fdc4f802ad7d6ca05990d7ee0457ad04003b0d"
        ),
        "acs_local_ssi_medicaid_take_up.npz": (
            "ef236b0f9e7bf940c1f400425b960306c1d8d0fc91408c7b420cbe63eb6359c7"
        ),
        "held_back_columns.json": (
            "9ca5bf57cf61e854ef493b3414d1e7c716988e4fc714837da2203b85ab48e480"
        ),
        "reviewed_null_fills.json": (
            "556f00a11e4f35921045b1eaf79cdb3a1b5557c9a32bc20f9a5b910478c87b82"
        ),
        "target_frame_lean.h5": (
            "1a30904922bee74060d8beb8338d26367274678f6bed4b2628727ca75da544e4"
        ),
        "target_matrix.npz": (
            "db3d84bde3d9a41fb4b367b390be3705022146f4b8506a567cb5d392fc0899f0"
        ),
        "target_registry.json": (
            "b014a6b19f950d9e12f7dfea7bb878c3a46f1006dfcd60cf4ff28bd2babcb8e9"
        ),
        "target_roles.json": (
            "b48ccef44d78dbb91a01ec01fa637c1e5aa79dd328560cea74536a24cf3a2669"
        ),
    },
    "county-f025": {
        "acs_local_aca_take_up": (
            "2b73a267633efd644289bcbe6b3f9d21ca069314b872476c62a526d66e0c42c6"
        ),
        "acs_local_aca_take_up.npz": (
            "eef0ad69a13871879fc4c5146c4a24778682284ef991989ff77a848a90e67de5"
        ),
        "acs_local_snap_take_up": (
            "ca5fb19bca7dfcf75c7b8e202f2194d244510e41fd6094b73368816fff217188"
        ),
        "acs_local_snap_take_up.npz": (
            "af68d5b2a618d5dc8c9a65bf15b1eea6d464fa15b47ef60957938c710a0e25b1"
        ),
        "acs_local_ssi_medicaid_take_up": (
            "4bc4f9cffe4d7be7545e9615ec2875486d222bbafc032ea82074d864c356e7c8"
        ),
        "acs_local_ssi_medicaid_take_up.npz": (
            "d3a45adb88eda7af2ed090c1a3f775c7936eb0ec5cc7722e6c376ec174b40c3b"
        ),
        "county_support.json": (
            "be801b276257c4b1352eb8dcf075eba1777dddcbb321ab2a61d2d5601bba2441"
        ),
        "county_surface.json": (
            "f35c4afc8e9a2a9f3ab498bfc506b1d6c0e77307506df1a720f757f5c0c6592b"
        ),
        "county_validation.json": (
            "a0aa89ac435a39eb5bee8c2e715666c19a7d04b941f07b1651808956368bd6a4"
        ),
        "county_validation_measures.npz": (
            "7bb7ee98b69b424776e5ba7a5c221b09a93bdb603b89658df4b823e8ca1ea879"
        ),
        "held_back_columns.json": (
            "9ca5bf57cf61e854ef493b3414d1e7c716988e4fc714837da2203b85ab48e480"
        ),
        "household_agi": (
            "6beccf855cdd78c176825c30747d97af229bf2df7d628bf7f23816dc9b938bd7"
        ),
        "reviewed_null_fills.json": (
            "4aa1205411b8f1e04576884bcb812619923f797c62d9483b45b03c8fd6f31251"
        ),
        "target_frame_lean.h5": (
            "895d55c18c6df87a3c7d63069df504daba48e6ff845b93c4d01c7e31a3a069bb"
        ),
        "target_matrix.npz": (
            "a707af90c5abc21ce9b17d658b58110b8c8ba1e9d9dbcacd03a1d79bc0761ad9"
        ),
        "target_registry.json": (
            "5d34dbd120e2b06d6eb35058e9f6775548537980e2bfc69d9115e4ee4a6bf4cc"
        ),
        "target_roles.json": (
            "f80f3f866f532f87520c67a45b59f0392d7c5b8ea55c4fe09c44eadc420f0ea3"
        ),
    },
}


def _serial_configuration(configuration: str) -> str:
    """The serial configuration of ``configuration``'s fraction, county
    setting and --hh-chunk, whose recorded digests it must reproduce."""

    fraction, _workers, county, hh_chunk = _MATERIALIZE_CONFIGURATIONS[configuration]
    (serial,) = (
        name
        for name, (other_fraction, workers, other_county, other_hh_chunk) in (
            _MATERIALIZE_CONFIGURATIONS.items()
        )
        if workers == "serial"
        and (other_fraction, other_county, other_hh_chunk)
        == (fraction, county, hh_chunk)
    )
    return serial


def _assert_handed_today_s_batches(calls: dict, configuration: str) -> None:
    """Each stand-in the configuration runs ran on several batches, in the
    process it runs in, and was handed the registered flag with today's
    dtype.

    The take-up steps' runs (the ACA step's too since tracker task 3.1 · 5)
    and the chunks run in pool workers in a pooled configuration; the county
    AGI pass always runs in this process. The flag is ``object``, the
    loader's dtype, in a batch without an ACS household, where the reviewed
    fill fills no null, and ``bool`` in one with ACS households and in every
    matrix chunk, whose engine runs are handed the configuration's
    ``--batch``. The county configuration's
    AGI pass has a batch of donor households only.
    """

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    _fraction, workers, county, hh_chunk = _MATERIALIZE_CONFIGURATIONS[configuration]
    pooled_runs = (
        set()
        if workers == "serial"
        else {
            stand_ins.STAND_IN_RUNS["_december_ssi_batch"],
            stand_ins.STAND_IN_RUNS["_medicaid_eligibility_batch"],
            stand_ins.STAND_IN_RUNS["_snap_eligibility_batch"],
            stand_ins.STAND_IN_RUNS["_aca_source_input_batch"],
            stand_ins.CHUNK_ENGINE_RUN,
        }
    )
    flag = f"person.{stand_ins.REGISTERED_FLAG}"
    batches_of_run: dict[str, list[dict]] = {}
    for pid, events in calls.items():
        for event in events:
            run = event["run"]
            batches_of_run.setdefault(run, []).append(event)
            assert (pid != os.getpid()) == (run in pooled_runs), event
            expected = (
                "bool"
                if run == stand_ins.CHUNK_ENGINE_RUN or event["acs_households"]
                else "object"
            )
            assert event["dtypes"][flag] == expected, event
            if run == stand_ins.CHUNK_ENGINE_RUN:
                # The runs pass --batch, which equals --hh-chunk.
                assert event["maximum_microsim_batch_size"] == hh_chunk, event
    expected_runs = set(stand_ins.MATERIALIZE_RUNS)
    if not county:
        expected_runs.discard(stand_ins.COUNTY_AGI_RUN)
    assert set(batches_of_run) == expected_runs
    for run, events in batches_of_run.items():
        assert len(events) > 1, run
    if county:
        assert any(
            not event["acs_households"]
            for event in batches_of_run[stand_ins.COUNTY_AGI_RUN]
        )


@requires_pytables
@pytest.mark.parametrize("configuration", sorted(_MATERIALIZE_CONFIGURATIONS))
def test_materialize_outputs_unchanged(
    configuration, materialize_staging, monkeypatch, tmp_path
) -> None:
    """``do_materialize`` writes the outputs recorded for each configuration:
    the take-up assignments and receipts, the county support and surface
    files, the lean checkpoint's tables, the target matrix and the files
    that describe it, and the household AGI the county pass hands to
    minimum support.

    The stand-ins' values come from a digest of everything each is handed,
    so a batch or chunk prepared otherwise than today changes a digest.
    """

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    log_directory = tmp_path / "calls"
    log_directory.mkdir()
    monkeypatch.setenv(stand_ins.CALL_LOG, str(log_directory))
    digests = _run_materialize_for_outputs(
        monkeypatch, materialize_staging, tmp_path / "checkpoint", configuration
    )
    _assert_handed_today_s_batches(stand_ins.call_log(log_directory), configuration)
    assert digests == _MATERIALIZE_OUTPUT_DIGESTS[_serial_configuration(configuration)]


@requires_pytables
@pytest.mark.parametrize(
    "run",
    [
        "december_ssi_amounts",
        "medicaid_eligibility",
        "aca_source_inputs",
        "snap_eligibility",
        "county_soi_agi",
        "materialize_chunk",
    ],
)
def test_materialize_outputs_change_with_what_a_stand_in_is_handed(
    run, materialize_staging, monkeypatch, tmp_path
) -> None:
    """One cell changed, one filled cell left null, or one column's dtype
    changed, in one batch that a stand-in is handed, changes the county
    configuration's outputs, each time to other digests."""

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    assert run in stand_ins.MATERIALIZE_RUNS
    recorded = _MATERIALIZE_OUTPUT_DIGESTS[_COUNTY_CONFIGURATION]
    changed = {}
    for kind in ("cell", "null", "dtype"):
        monkeypatch.setenv(stand_ins.CHANGE, f"{run}:{kind}")
        digests = _run_materialize_for_outputs(
            monkeypatch, materialize_staging, tmp_path / kind, _COUNTY_CONFIGURATION
        )
        assert digests != recorded, kind
        changed[kind] = json.dumps(digests, sort_keys=True)
    assert len(set(changed.values())) == len(changed)


@requires_pytables
@pytest.mark.parametrize("configuration", ["f001", _COUNTY_CONFIGURATION])
def test_materialize_fills_nulls_from_the_summary_it_checked(
    configuration, monkeypatch, tmp_path
) -> None:
    """The take-up runs, the county AGI pass and the target matrix fill the
    nulls the staging summary registered when materialize checked it.

    Once checked, the summary is replaced by one that registers no null. Read
    again from its path, it would refuse the first null.
    """

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    staging = stand_ins.write_staging(tmp_path / "staging", stand_ins.staging_frame())
    summary_path = staging.with_suffix(".summary.json")

    def prepare(module) -> None:
        staging_rung = module._staging_rung

        def replaced_then_loaded(*arguments, **options):
            summary = json.loads(summary_path.read_text())
            summary_path.write_text(
                json.dumps({**summary, "reviewed_engine_input_nulls": []})
            )
            return staging_rung(*arguments, **options)

        monkeypatch.setattr(module, "_staging_rung", replaced_then_loaded)

    digests = _run_materialize_for_outputs(
        monkeypatch, staging, tmp_path / "checkpoint", configuration, prepare=prepare
    )
    assert json.loads(summary_path.read_text())["reviewed_engine_input_nulls"] == []
    assert digests == _MATERIALIZE_OUTPUT_DIGESTS[configuration]


@requires_pytables
@pytest.mark.parametrize(
    ("runs", "worker"),
    [
        ("_TakeUpEngineRuns", "_StagingBatchWorker"),
        ("prepare_materialize_chunks", "_LocalMaterializeWorker"),
    ],
)
def test_materialize_refuses_an_engine_replaced_and_put_back_while_it_ran(
    runs, worker, materialize_staging, monkeypatch, tmp_path
) -> None:
    """Another policyengine-us is installed when the take-up runs, or the
    chunks, are prepared, and the first one is put back once their first worker
    is made. The stage finds the same version when it starts and ends, so only
    a worker told the version of the start can refuse. The staging check is
    given that version too."""

    installed = ["2.0.0"]
    staging_checked = []

    def prepare(module) -> None:
        prepare_runs = getattr(module, runs)

        def replaced_then_prepared(*arguments, **options):
            installed[0] = "2.0.1"
            return prepare_runs(*arguments, **options)

        class _PutBackOnceMade(getattr(module, worker)):
            def __init__(self, *arguments) -> None:
                try:
                    super().__init__(*arguments)
                finally:
                    installed[0] = "2.0.0"

        monkeypatch.setattr(module, runs, replaced_then_prepared)
        monkeypatch.setattr(module, worker, _PutBackOnceMade)
        monkeypatch.setattr(module, "_installed_engine_version", lambda: installed[0])
        monkeypatch.setattr(
            module,
            "_require_staging_engine",
            lambda _summary, *, installed: staging_checked.append(installed),
        )

    checkpoint = tmp_path / "checkpoint"
    with pytest.raises(RuntimeError, match="changed from 2.0.0 to 2.0.1 while"):
        _run_materialize_for_outputs(
            monkeypatch, materialize_staging, checkpoint, "f001", prepare=prepare
        )
    assert installed == staging_checked == ["2.0.0"]
    assert not (checkpoint / "run_identity.json").exists()


@requires_pytables
def test_materialize_hands_its_pool_workers_the_engine_it_started_on(
    materialize_staging, monkeypatch, tmp_path
) -> None:
    """This process finds one version whenever it looks, and the pool's workers
    find the one installed here, so the first take-up pool stops the stage."""

    def prepare(module) -> None:
        monkeypatch.setattr(module, "_installed_engine_version", lambda: "0.0.1")

    checkpoint = tmp_path / "checkpoint"
    with pytest.raises(
        RuntimeError, match="A worker failed while starting: .*changed from 0.0.1 to"
    ):
        _run_materialize_for_outputs(
            monkeypatch,
            materialize_staging,
            checkpoint,
            "f001-2-workers",
            prepare=prepare,
        )
    assert not (checkpoint / "run_identity.json").exists()


class _StoppedAfterTakeUpError(Exception):
    """Raised after the SNAP take-up step to end a materialize run there."""


def _traced_take_up_peak(
    monkeypatch, staging: Path, checkpoint_dir: Path, *, households_per_stratum: int
) -> int:
    """The traced peak, in bytes, of a serial full-size materialize run from
    the start of its SSI and Medicaid take-up step to the end of its SNAP
    step, in batches of up to 100 households.

    Tracing starts once the step has been called, so what the run held before
    is not counted; the run stops after the SNAP step. The stand-ins' CMS
    counts, set for 100 households in each stratum, grow with
    ``households_per_stratum``, so the ACS rows still take Medicaid up.
    """

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    peak: list[int] = []
    targets = copy.deepcopy(stand_ins.SSI_MEDICAID_TARGETS)
    targets["medicaid_state_targets"]["target"] *= households_per_stratum / 100

    def prepare(module) -> None:
        monkeypatch.setattr(
            module,
            "acs_local_ssi_medicaid_take_up_targets",
            lambda *_a, **_k: copy.deepcopy(targets),
        )
        ssi_medicaid_step = module._with_local_ssi_medicaid_take_up
        snap_step = module._with_local_snap_take_up

        def traced_ssi_medicaid_step(frame, **options):
            gc.collect()
            tracemalloc.start()
            return ssi_medicaid_step(frame, **options)

        def stopping_snap_step(frame, **options):
            snap_step(frame, **options)
            peak.append(tracemalloc.get_traced_memory()[1])
            raise _StoppedAfterTakeUpError

        monkeypatch.setattr(
            module, "_with_local_ssi_medicaid_take_up", traced_ssi_medicaid_step
        )
        monkeypatch.setattr(module, "_with_local_snap_take_up", stopping_snap_step)

    try:
        with pytest.raises(_StoppedAfterTakeUpError):
            _run_materialize_for_outputs(
                monkeypatch,
                staging,
                checkpoint_dir,
                None,
                settings=(1.0, "serial", False, 100),
                prepare=prepare,
            )
    finally:
        tracemalloc.stop()
    (traced,) = peak
    return traced


@requires_pytables
def test_take_up_steps_hold_no_full_width_copy_of_the_staging_rows(
    monkeypatch, tmp_path
) -> None:
    """The take-up steps' runs read their batches from files, not from a
    whole-width frame (tracker task 3.1 · 7).

    The staging fixture stores its persons in household order, as the staging
    build does, and is written twice: as it is, and with 300 more person
    number columns that no step reads. Each is materialized serially at full
    size in batches of up to 100 households (ten batches of donor households
    and ten of ACS households), traced from the start of the SSI and Medicaid
    step to the end of the SNAP step. The wide file's traced peak exceeds the
    plain file's by less than a quarter of the bytes the added columns hold:
    a run holds about one batch of every column at a time. Before this task
    the runs took their batches from a whole-width frame, and the difference
    was about two thirds of those bytes. ``tracemalloc`` counts what Python
    and NumPy allocate, not the HDF5 library's own buffers.
    """

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    added_columns = 300
    households_per_stratum = 500
    peaks = {}
    for name, extra in (("plain", 0), ("wide", added_columns)):
        frame = stand_ins.staging_frame(
            households_per_stratum=households_per_stratum,
            persons_in_household_order=True,
            extra_person_number_columns=extra,
        )
        persons = frame.n("person")
        staging = stand_ins.write_staging(tmp_path / f"{name}_staging", frame)
        del frame
        peaks[name] = _traced_take_up_peak(
            monkeypatch,
            staging,
            tmp_path / f"{name}_checkpoint",
            households_per_stratum=households_per_stratum,
        )
    added_bytes = persons * added_columns * 8
    assert peaks["wide"] - peaks["plain"] < 0.25 * added_bytes, (peaks, added_bytes)


@requires_pytables
def test_take_up_batch_files_refuse_a_staging_file_replaced_after_it_was_hashed(
    monkeypatch, tmp_path
) -> None:
    """The take-up steps' first engine run reads the staging H5 to write its
    batch files only if it still has the digest materialize hashed for the
    run identity (tracker task 3.1 · 7).

    The file is replaced once the column load returns. A full-size serial
    run then stops in the SSI and Medicaid step's first run, which reports
    the refusal as the step's failure, before any batch file is written: no
    batch directory is left in the checkpoint directory and no run identity
    is written.
    """

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    staging = stand_ins.write_staging(
        tmp_path / "staging", stand_ins.staging_frame(households_per_stratum=20)
    )
    replacement = stand_ins.write_staging(
        tmp_path / "replacement", stand_ins.staging_frame(households_per_stratum=21)
    )
    checkpoint = tmp_path / "checkpoint"
    engine_runs_started: list[str] = []

    def prepare(module) -> None:
        load_columns = module._load_staging_columns

        def load_then_replace(path, columns, **options):
            loaded = load_columns(path, columns, **options)
            staging.write_bytes(replacement.read_bytes())
            return loaded

        ssi_medicaid_step = module._with_local_ssi_medicaid_take_up

        def recorded_ssi_medicaid_step(frame, **options):
            engine_runs_started.append("ssi_medicaid")
            return ssi_medicaid_step(frame, **options)

        monkeypatch.setattr(module, "_load_staging_columns", load_then_replace)
        monkeypatch.setattr(
            module, "_with_local_ssi_medicaid_take_up", recorded_ssi_medicaid_step
        )

    with pytest.raises(
        SystemExit,
        match=r"SSI/Medicaid take-up stage failed .* is not the file the caller hashed",
    ):
        _run_materialize_for_outputs(
            monkeypatch,
            staging,
            checkpoint,
            None,
            settings=(1.0, "serial", False, 100),
            prepare=prepare,
        )
    assert engine_runs_started == ["ssi_medicaid"]
    assert not (checkpoint / "run_identity.json").exists()
    assert not list(checkpoint.glob("take_up_batches*"))


#: Each take-up step's function, as the local tool imports it, and its
#: engine callables' keywords with the run each computes.
_TAKE_UP_STEP_CALLABLES = {
    "with_acs_local_ssi_medicaid_take_up": {
        "uncapped_ssi": ("december_ssi_amounts", "person"),
        "medicaid_eligibility": ("medicaid_eligibility", "person"),
    },
    "with_acs_local_aca_take_up": {
        "aca_tax_units": ("aca_source_inputs", "tax_unit"),
    },
    "with_acs_local_snap_take_up": {
        "benefit_month_share": ("snap_eligibility", "spm_unit"),
    },
}


def _with_whole_load_columns(whole, frame):
    """``frame``'s rows, row labels, weights, strata, mass log and metadata
    with every column the whole staging load holds, in its column order:
    ``frame``'s own cells where it has the column, the whole load's
    otherwise."""

    from microcosm.frame import Frame

    tables = {}
    for entity in frame.entities:
        table = frame.table(entity)
        id_column = frame.schema.entity_id_column(entity)
        whole_table = whole.table(entity)
        positions = pd.Index(whole_table[id_column]).get_indexer(table[id_column])
        assert (positions >= 0).all(), entity
        rows = whole_table.iloc[positions].copy()
        rows.index = table.index
        assert set(table.columns) <= set(rows.columns), entity
        for column in table.columns:
            rows[column] = table[column]
        tables[entity] = rows
    return Frame.adopt(
        tables,
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
        frame.strata,
        mass_log=frame.mass_log,
        metadata=frame.metadata,
    )


def _assert_same_batch(actual, expected, label: str) -> None:
    assert actual.entities == expected.entities, label
    for entity in expected.entities:
        actual_table = actual.table(entity)
        expected_table = expected.table(entity)
        assert list(actual_table.columns) == list(expected_table.columns), (
            label,
            entity,
        )
        assert actual_table.dtypes.astype(str).tolist() == (
            expected_table.dtypes.astype(str).tolist()
        ), (label, entity)
        pd.testing.assert_frame_equal(
            actual_table,
            expected_table,
            check_exact=True,
            check_index_type=True,
            obj=f"{label} {entity}",
        )
    assert actual.weighted_entities == expected.weighted_entities, label
    for entity in expected.weighted_entities:
        actual_weights = actual.weights_for(entity)
        expected_weights = expected.weights_for(entity)
        assert actual_weights.kind == expected_weights.kind, label
        assert np.asarray(actual_weights.values).tobytes() == (
            np.asarray(expected_weights.values).tobytes()
        ), label
    pd.testing.assert_series_equal(actual.strata, expected.strata, check_exact=True)
    assert actual.mass_log == expected.mass_log, label
    assert dict(actual.metadata) == dict(expected.metadata), label


@requires_pytables
@pytest.mark.parametrize("configuration", ["f025", "f100"])
def test_take_up_runs_get_the_batches_the_whole_frame_gives(
    configuration, materialize_staging, monkeypatch, tmp_path
) -> None:
    """Each take-up run's per-batch function gets, batch by batch, the
    frames it got when the steps held every staging column (tracker task
    3.1 · 7).

    Every call of a step's engine callable is recorded with the frame the
    step was given, the person mask and the columns handed, and every batch
    the run's per-batch function is handed. The expected batches are made
    the way the runs made them before: the step's frame with every column of
    the whole staging load, the view of the masked persons' households with
    the handed columns set (``take_up_engine_view``), the engine-pass
    contract on it (``_prepass_view_contract``) and its household batches of
    up to ``--hh-chunk`` households (``household_batch_plan``,
    ``select_households_by_position``). Each batch's tables (columns, column
    order, dtypes, index and values), weights, strata, mass log and metadata
    must be those. (The runs are serial, so every batch is handed in this
    process.)
    """

    import pickle

    from microcosm.build.us_runtime.household_batches import (
        household_batch_plan,
        select_households_by_position,
    )
    from microcosm.build.us_runtime.take_up_engine_view import take_up_engine_view

    _fraction, workers, _county, hh_chunk = _MATERIALIZE_CONFIGURATIONS[configuration]
    assert workers == "serial"
    take_up_runs = {
        run
        for callables in _TAKE_UP_STEP_CALLABLES.values()
        for run, _entity in callables.values()
    }
    events: list[tuple] = []

    def prepare(module) -> None:
        import build_us_fiscal_refresh_release as fiscal

        for step_name, callables in _TAKE_UP_STEP_CALLABLES.items():
            step = getattr(module, step_name)

            def recording_step(frame, *, _step=step, _callables=callables, **options):
                for keyword, (run, entity) in _callables.items():
                    engine_callable = options[keyword]

                    def recorded_call(
                        mask,
                        columns,
                        *rest,
                        _frame=frame,
                        _run=run,
                        _entity=entity,
                        _engine_callable=engine_callable,
                    ):
                        events.append(
                            (
                                "call",
                                _run,
                                _entity,
                                _frame,
                                np.array(mask, copy=True),
                                {
                                    column: values.copy(deep=True)
                                    for column, values in columns.items()
                                },
                            )
                        )
                        return _engine_callable(mask, columns, *rest)

                    options[keyword] = recorded_call
                return _step(frame, **options)

            monkeypatch.setattr(module, step_name, recording_step)
        batch_function_of = fiscal._input_run_batch_function

        def recording_batch_function(run):
            batch_function = batch_function_of(run)
            if run not in take_up_runs:
                return batch_function

            def recorded_batch(batch_frame, **options):
                events.append(("batch", run, pickle.loads(pickle.dumps(batch_frame))))
                return batch_function(batch_frame, **options)

            return recorded_batch

        monkeypatch.setattr(
            fiscal, "_input_run_batch_function", recording_batch_function
        )

    _run_materialize_for_outputs(
        monkeypatch,
        materialize_staging,
        tmp_path / "checkpoint",
        configuration,
        prepare=prepare,
    )
    module = _load_tool_module()
    whole = module._load_staging_frame(materialize_staging)
    summary_path = materialize_staging.with_suffix(".summary.json")
    calls = [event for event in events if event[0] == "call"]
    # The donor households' runs, then the ACS households', in each step.
    assert [event[1] for event in calls] == [
        "december_ssi_amounts",
        "medicaid_eligibility",
        "december_ssi_amounts",
        "medicaid_eligibility",
        "aca_source_inputs",
        "aca_source_inputs",
        "snap_eligibility",
        "snap_eligibility",
    ]
    compared = 0
    for position, event in enumerate(events):
        if event[0] != "call":
            continue
        _kind, run, entity, frame, mask, columns = event
        handed = []
        for later in events[position + 1 :]:
            if later[0] == "call":
                break
            assert later[1] == run, (run, later[1])
            handed.append(later[2])
        view = take_up_engine_view(
            _with_whole_load_columns(whole, frame), mask, columns, entity=entity
        )
        view = module._prepass_view_contract(view, summary_path=summary_path)
        plan = household_batch_plan(
            view, hh_chunk, refuse_population_aggregates=True, work=run
        )
        assert len(handed) == len(plan.batches) > 1, run
        for batch, (actual, household_positions) in enumerate(
            zip(handed, plan.batches, strict=True), start=1
        ):
            _assert_same_batch(
                actual,
                select_households_by_position(view, household_positions),
                f"{run} call {position} batch {batch}",
            )
            compared += 1
    assert compared >= 16


def _one_household_at_a_time(batch_function):
    """``batch_function`` called on each household of its batch alone, its
    results put together in household order: each value then depends on its own
    household's rows only, as policyengine-us's do, where a stand-in's values
    come from everything in the batch."""

    from microcosm.build.us_runtime.household_batches import (
        select_households_by_position,
    )

    def by_household(batch_frame, **options):
        parts = [
            batch_function(
                select_households_by_position(batch_frame, np.array([position])),
                **options,
            )
            for position in range(batch_frame.n("household"))
        ]
        if isinstance(parts[0], pd.DataFrame):
            return pd.concat(parts, ignore_index=True)
        ids, values = zip(*parts, strict=True)
        return np.concatenate(ids), np.concatenate(values)

    return by_household


@requires_pytables
def test_the_default_household_batch_is_the_measured_one(
    materialize_staging, monkeypatch, tmp_path
) -> None:
    """A run that names no ``--hh-chunk`` takes 20,000 households a batch, the
    size every documented release command sets and the one the December 2026
    builds in the cost model ran at (tracker task 4.1 · 2).

    The size changes no take-up result: on the staging fixture, two batch
    sizes write the same take-up assignments, byte for byte, from a different
    number of batches.
    """

    module = _load_tool_module()
    args = module._parse_args(
        [
            "--stage",
            "materialize",
            "--staging-h5",
            str(materialize_staging),
            "--feed",
            str(materialize_staging.parent / "facts.jsonl"),
            "--ladder",
            str(materialize_staging.parent / "ladder.npz"),
            "--checkpoint-dir",
            str(tmp_path / "unused"),
        ]
    )
    assert args.hh_chunk == 20_000
    assert module.county_surface.DEFAULT_MATERIALIZE_HH_CHUNK == 20_000

    batch_function_names = {
        "_december_ssi_batch",
        "_medicaid_eligibility_batch",
        "_aca_source_input_batch",
        "_snap_eligibility_batch",
    }
    take_up_outputs = {}
    batches_run = {}
    for hh_chunk in (40, 15):
        calls: list[str] = []

        def prepare(_module, calls=calls) -> None:
            import build_us_fiscal_refresh_release as fiscal

            for name in batch_function_names:
                by_household = _one_household_at_a_time(getattr(fiscal, name))

                def counted(
                    batch_frame, *, _name=name, _by_household=by_household, **options
                ):
                    calls.append(_name)
                    return _by_household(batch_frame, **options)

                monkeypatch.setattr(fiscal, name, counted)

        digests = _run_materialize_for_outputs(
            monkeypatch,
            materialize_staging,
            tmp_path / f"batches_of_{hh_chunk}",
            None,
            settings=(0.25, "serial", False, hh_chunk),
            prepare=prepare,
        )
        take_up_outputs[hh_chunk] = {
            name: digest
            for name, digest in digests.items()
            if name.endswith("_take_up.npz")
        }
        batches_run[hh_chunk] = {name: calls.count(name) for name in calls}
    assert len(take_up_outputs[40]) == 3
    assert take_up_outputs[15] == take_up_outputs[40]
    assert batches_run[40].keys() == batches_run[15].keys() == batch_function_names
    for name in batch_function_names:
        assert batches_run[15][name] > batches_run[40][name] > 2, name


# ---------------------------------------------------------------------------
# The target matrix's chunks from the staging file (tracker task 3.1 · 8)
# ---------------------------------------------------------------------------

#: Each run of :func:`test_sampled_materialize_never_loads_the_whole_staging_frame`:
#: its sample fraction, workers setting, county setting and --hh-chunk, each
#: --hh-chunk below the fixture's 400 households. The county configuration
#: runs at full size, so the county AGI pass reads every household's rows,
#: chunk by chunk.
_WHOLE_LOAD_CONFIGURATIONS = {
    "f001": _MATERIALIZE_CONFIGURATIONS["f001"],
    "f010": _MATERIALIZE_CONFIGURATIONS["f010"],
    "f025": _MATERIALIZE_CONFIGURATIONS["f025"],
    "f100": _MATERIALIZE_CONFIGURATIONS["f100"],
    "county-f100": (1.0, "serial", True, _MATERIALIZE_CONFIGURATIONS["county-f025"][3]),
}


@requires_pytables
@pytest.mark.parametrize("configuration", sorted(_WHOLE_LOAD_CONFIGURATIONS))
def test_sampled_materialize_never_loads_the_whole_staging_frame(
    configuration, materialize_staging, monkeypatch, tmp_path
) -> None:
    """No step of materialize holds every staging column of every household
    (tracker tasks 3.1 · 7 and 3.1 · 8), at full size either.

    Neither the stage's whole load nor the loaders' whole-load fallback runs
    (``_load_staging_frame``, ``h5_io.load_legacy_calibrated_us_h5``): the
    column loader and the household reader load the whole file only when it
    has a table they cannot read in parts, and this fixture has none. And no
    read of some households' rows of every column
    (``LegacyCalibratedUSH5Households.select``) covers every household: the
    take-up batches, the county AGI pass's chunks and the target matrix's
    chunks each read some of them. The frame the target matrix's chunks are
    made from, the last the stage holds of every household, lacks stored
    person and tax-unit columns, so the column load didn't load them all.
    """

    import microcosm.build.us_runtime.h5_io as h5_io

    fraction, workers, county, hh_chunk = _WHOLE_LOAD_CONFIGURATIONS[configuration]
    loader = h5_io.load_legacy_calibrated_us_h5
    stored = loader(materialize_staging)
    assert hh_chunk < stored.n("household")
    stored_columns = {
        entity: set(stored.table(entity).columns) for entity in stored.entities
    }
    del stored
    unloaded_columns: dict[str, set[str]] = {}
    whole_loads: list[str] = []
    selections: list[tuple[int, int]] = []
    monkeypatch.setattr(
        h5_io,
        "load_legacy_calibrated_us_h5",
        lambda path, **options: (
            whole_loads.append(str(path)),
            loader(path, **options),
        )[1],
    )
    select = h5_io.LegacyCalibratedUSH5Households.select

    def recorded_select(reader, household_positions):
        selections.append((len(household_positions), reader.n_households))
        return select(reader, household_positions)

    monkeypatch.setattr(h5_io.LegacyCalibratedUSH5Households, "select", recorded_select)

    def prepare(module) -> None:
        from test_support.microcosm_build import us_pool_stand_ins as stand_ins

        stage_load = module._load_staging_frame
        monkeypatch.setattr(
            module,
            "_load_staging_frame",
            lambda path, **options: (
                whole_loads.append(str(path)),
                stage_load(path, **options),
            )[1],
        )
        # A full-size county run refuses a ladder without every county of the
        # country; the fixture's ladder has four.
        monkeypatch.setattr(
            module.county_surface,
            "REQUIRED_COUNTY_COUNT",
            len(stand_ins.COUNTY_POPULATIONS),
        )
        prepare_chunks = module.prepare_materialize_chunks

        def recorded_prepare(frame, *arguments, **options):
            for entity, columns in stored_columns.items():
                unloaded_columns[entity] = columns - set(frame.table(entity).columns)
            return prepare_chunks(frame, *arguments, **options)

        monkeypatch.setattr(module, "prepare_materialize_chunks", recorded_prepare)

    _run_materialize_for_outputs(
        monkeypatch,
        materialize_staging,
        tmp_path / "checkpoint",
        None,
        settings=(fraction, workers, county, hh_chunk),
        prepare=prepare,
    )
    assert whole_loads == []
    assert selections
    assert all(selected < households for selected, households in selections), selections
    assert unloaded_columns["person"]
    assert unloaded_columns["tax_unit"]


@requires_pytables
def test_the_staging_reader_is_dropped_before_the_chunks_pool_is_planned(
    materialize_staging, monkeypatch, tmp_path
) -> None:
    """The chunks' pool is planned from this process's memory footprint, so
    the open staging H5, which keeps text columns of every household, has to
    be closed and out of memory by then (tracker task 3.1 · 8)."""

    opened: list[weakref.ref] = []
    readers_when_planned: list[list[object]] = []

    def prepare(module) -> None:
        open_staging = module._open_staging_households
        plan_chunks = module._plan_materialize_chunks

        def recorded_open(*arguments, **options):
            reader = open_staging(*arguments, **options)
            opened.append(weakref.ref(reader))
            return reader

        def recorded_plan(*arguments, **options):
            readers_when_planned.append(
                [reader() for reader in opened if reader() is not None]
            )
            return plan_chunks(*arguments, **options)

        monkeypatch.setattr(module, "_open_staging_households", recorded_open)
        monkeypatch.setattr(module, "_plan_materialize_chunks", recorded_plan)

    _run_materialize_for_outputs(
        monkeypatch,
        materialize_staging,
        tmp_path / "checkpoint",
        "f001",
        prepare=prepare,
    )
    assert opened
    assert readers_when_planned == [[]]


@requires_pytables
def test_the_columns_materialize_loads_give_the_whole_files_county_measures(
    tmp_path,
) -> None:
    """The county validation counts a person income column the frame lacks as
    not stored, without an error, so materialize has to load each one the
    staging H5 stores (tracker task 3.1 · 8)."""

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    module = _load_tool_module()
    county_surface = module.county_surface
    frame = stand_ins.staging_frame()
    person = frame.table("person")
    # A different whole amount per column, none of them zero, so that leaving
    # any one out changes a measure.
    amounts = {
        column: (person["person_id"].to_numpy() % 5 + 1.0) * 2.0**position
        for position, column in enumerate(county_surface.VALIDATION_PERSON_COLUMNS)
    }
    staging = stand_ins.write_staging(
        tmp_path / "staging", frame.replace_tables(person=person.assign(**amounts))
    )
    loaded = module._load_staging_columns(
        staging,
        module._materialize_columns(),
        column_prefixes=module._MATERIALIZE_COLUMN_PREFIXES,
        expected_sha256=hashlib.sha256(staging.read_bytes()).hexdigest(),
    )

    measures, report = county_surface.household_validation_measures(loaded)
    whole_measures, whole_report = county_surface.household_validation_measures(
        module._load_staging_frame(staging)
    )
    assert report == whole_report
    assert measures.keys() == whole_measures.keys()
    for name, values in whole_measures.items():
        np.testing.assert_array_equal(measures[name], values, err_msg=name)


#: A registered person input of integer type that the chunk test adds to the
#: staging fixture.
_REGISTERED_COUNT = "stand_in_registered_count"


def _staging_with_a_failing_chunk_fill(directory: Path, monkeypatch) -> Path:
    """The materialize staging fixture with :data:`_REGISTERED_COUNT`: null on
    the ACS persons only, a whole number on each donor person but one, and
    infinite on that one, registered for a fill, whose engine variable is an
    integer with a default of 0."""

    from microcosm.build.us_runtime.acs_pums import ACS_2024_1YR_SPINE
    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    frame = stand_ins.staging_frame()
    person = frame.table("person")
    acs = person["person_spine"].astype(str).eq(ACS_2024_1YR_SPINE).to_numpy()
    counts = np.where(acs, np.nan, (person["person_id"].to_numpy() % 5) * 1.0)
    counts[int(np.flatnonzero(~acs)[0])] = np.inf
    staging = stand_ins.write_staging(
        directory,
        frame.replace_tables(person=person.assign(**{_REGISTERED_COUNT: counts})),
    )
    summary_path = staging.with_suffix(".summary.json")
    summary = json.loads(summary_path.read_text())
    summary["reviewed_engine_input_nulls"].append(
        {
            "entity": "person",
            "column": _REGISTERED_COUNT,
            "missing_rows": int(acs.sum()),
        }
    )
    summary_path.write_text(json.dumps(summary))
    monkeypatch.setitem(
        stand_ins.StandInSystem.variables,
        _REGISTERED_COUNT,
        SimpleNamespace(default_value=0, value_type=int),
    )
    return staging


def _recording_chunk_directories(module, monkeypatch) -> list[Path]:
    """The matrix chunks' directories the run makes, recorded as it makes
    them."""

    made: list[Path] = []
    new_directory = module.new_household_batch_directory

    def recorded(parent, *, prefix, **options):
        directory = new_directory(parent, prefix=prefix, **options)
        if prefix == module.MATERIALIZE_CHUNK_DIRECTORY_PREFIX:
            made.append(Path(directory[0]))
        return directory

    monkeypatch.setattr(module, "new_household_batch_directory", recorded)
    return made


def _runs_by_population(calls: dict) -> set[tuple[str, bool]]:
    """Each stand-in's run, with whether it ran on ACS households."""

    return {
        (event["run"], bool(event["acs_households"]))
        for events in calls.values()
        for event in events
    }


@requires_pytables
def test_a_chunk_fill_that_fails_stops_materialize_before_any_chunk_runs(
    monkeypatch, tmp_path
) -> None:
    """A registered column whose fill fails on the matrix chunks stops the
    stage once the chunk files are written and counted: before any chunk
    runs and before the fill manifest is written, and the chunk files are
    removed (tracker task 3.1 · 8).

    The registered integer input is null on the ACS persons only and
    infinite on one donor person. Neither take-up set decides a fill that
    fails: the donor households' batches hold no null of it, and the ACS
    households' no infinity, so all eight take-up runs run. The chunks hold
    every household, so their decision fills the column, and the infinity
    cannot become an integer, as when the whole frame was filled. The county
    AGI pass, which decides its fills chunk by chunk and would refuse first,
    does not run in this configuration.
    """

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    staging = _staging_with_a_failing_chunk_fill(tmp_path / "staging", monkeypatch)
    log_directory = tmp_path / "calls"
    log_directory.mkdir()
    monkeypatch.setenv(stand_ins.CALL_LOG, str(log_directory))
    recorded: dict[str, list[Path]] = {}

    def prepare(module) -> None:
        recorded["chunk directories"] = _recording_chunk_directories(
            module, monkeypatch
        )

    checkpoint = tmp_path / "checkpoint"
    with pytest.raises(ValueError, match="non-finite") as refused:
        _run_materialize_for_outputs(
            monkeypatch, staging, checkpoint, "f100", prepare=prepare
        )
    assert any(_REGISTERED_COUNT in note for note in refused.value.__notes__)
    take_up_runs = {
        stand_ins.STAND_IN_RUNS[name]
        for name in (
            "_december_ssi_batch",
            "_medicaid_eligibility_batch",
            "_aca_source_input_batch",
            "_snap_eligibility_batch",
        )
    }
    assert _runs_by_population(stand_ins.call_log(log_directory)) == {
        (run, acs) for run in take_up_runs for acs in (False, True)
    }
    assert not (checkpoint / "reviewed_null_fills.json").exists()
    made = recorded["chunk directories"]
    assert made
    assert not any(directory.exists() for directory in made)


@requires_pytables
def test_a_staging_file_that_changes_while_the_chunks_are_written_is_refused(
    monkeypatch, tmp_path
) -> None:
    """The target matrix's chunks are read from the staging file, and a file
    that changes while they are written is refused before any chunk runs,
    with the chunk files removed (tracker task 3.1 · 8), as the calibrated
    export refuses one that changes while it writes
    (``test_a_staging_file_that_changes_during_the_write_is_refused``).

    Bytes are appended to the staging file once the first chunk has read its
    rows; the reader reads the other chunks as before, and the check that the
    file is unchanged, before the reader closes, refuses it.
    """

    from test_support.microcosm_build import us_pool_stand_ins as stand_ins

    staging = stand_ins.write_staging(tmp_path / "staging", stand_ins.staging_frame())
    log_directory = tmp_path / "calls"
    log_directory.mkdir()
    monkeypatch.setenv(stand_ins.CALL_LOG, str(log_directory))
    recorded: dict[str, list] = {"chunk reads": []}

    def prepare(module) -> None:
        recorded["chunk directories"] = _recording_chunk_directories(
            module, monkeypatch
        )
        prepare_chunks = module.prepare_materialize_chunks
        with_stored_columns = module._with_stored_columns
        chunks_started: list[bool] = []

        def recorded_prepare(*arguments, **options):
            chunks_started.append(True)
            return prepare_chunks(*arguments, **options)

        def then_change(*arguments, **options):
            selected = with_stored_columns(*arguments, **options)
            if chunks_started:
                recorded["chunk reads"].append(selected.n("household"))
                if len(recorded["chunk reads"]) == 1:
                    with open(staging, "ab") as handle:
                        handle.write(b"appended")
            return selected

        monkeypatch.setattr(module, "prepare_materialize_chunks", recorded_prepare)
        monkeypatch.setattr(module, "_with_stored_columns", then_change)

    with pytest.raises(ValueError, match="changed while being read"):
        _run_materialize_for_outputs(
            monkeypatch, staging, tmp_path / "checkpoint", "f100", prepare=prepare
        )
    assert len(recorded["chunk reads"]) > 1
    assert recorded["chunk directories"]
    assert not any(directory.exists() for directory in recorded["chunk directories"])
    runs = {run for run, _acs in _runs_by_population(stand_ins.call_log(log_directory))}
    assert stand_ins.CHUNK_ENGINE_RUN not in runs


def test_all_reads_code_before_materialize(
    tmp_path, monkeypatch, fake_telemetry_emitters
):
    module = _load_tool_module()
    moved = {**_STARTED_CODE, "commit": "b" * 40, "sha": "b" * 9}
    args, events = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [_STARTED_CODE, moved]
    )
    args.stages = ["materialize", "calibrate", "qa", "finalize", "package"]
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)
    monkeypatch.setattr(
        module, "do_materialize", lambda *a, **kw: events.append("materialize")
    )
    with pytest.raises(SystemExit, match="started at a{40} .*now at b{40}"):
        module.main([])
    assert events == ["git", "materialize", "solve", "prepare", "git"]
    assert not args.out_h5.exists()


def test_completed_resume_preserves_solver_identity(tmp_path, monkeypatch):
    module = _load_tool_module()
    writer = {**_STARTED_CODE, "commit": "b" * 40, "sha": "b" * 9}
    args, events = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [_STARTED_CODE] * 2 + [writer] * 3
    )
    module.do_calibrate(args)
    checkpoint = args.checkpoint_dir
    with np.load(checkpoint / "weights_latest.npz") as saved:
        assert json.loads(str(saved["weights_solved_by"])) == _STARTED_CODE
    path = checkpoint / "calibration_summary.json"
    summary = json.loads(path.read_text())
    assert summary["weights_solved_by"] == _STARTED_CODE
    args.resume = True
    module.do_calibrate(args)
    export = json.loads((checkpoint / "consumer_export.json").read_text())
    assert export["weights_solved_by"] == _STARTED_CODE
    assert export["code"] == writer
    assert events.count("solve") == 1

    summary["weights_solved_by"] = writer
    path.write_text(json.dumps(summary))
    with pytest.raises(SystemExit, match="solver identity"):
        module.do_calibrate(args)
    assert events.count("write") == 2


def test_calibrate_explains_missing_git(tmp_path, monkeypatch):
    module = _load_tool_module()
    args, events = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [FileNotFoundError("git")]
    )
    with pytest.raises(SystemExit, match="Calibrate records .*git checkout"):
        module.do_calibrate(args)
    assert events == ["git"]


@pytest.mark.parametrize("legacy", [False, True])
def test_resume_requires_a_known_solver_and_same_code_to_continue(
    tmp_path, monkeypatch, legacy
):
    module = _load_tool_module()
    moved = {**_STARTED_CODE, "commit": "b" * 40, "sha": "b" * 9}
    args, events = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [_STARTED_CODE] * 2 + [moved]
    )
    module.do_calibrate(args)
    args.resume = True
    if legacy:
        path = args.checkpoint_dir / "weights_latest.npz"
        with np.load(path) as saved:
            old = {k: saved[k] for k in saved if k != "weights_solved_by"}
        np.savez(path, **old)
    else:
        args.epochs += 2
    # Only a missing record needs a fresh solve. A moved solve can continue.
    match = (
        "Missing or invalid solver identity.*Recalibrate without --resume"
        if legacy
        else r"started at a{40} \(dirty=False\).*now at b{40} \(dirty=False\).*"
        "To continue with --resume, go back to the commit it started at, with "
        "the local changes of then if it started dirty and without any if it "
        r"started clean\.$"
    )
    with pytest.raises(SystemExit, match=match):
        module.do_calibrate(args)
    assert events.count("solve") == 1


@pytest.mark.parametrize("dirty", [True, None, 0, "false"])
def test_solver_record_requires_explicit_clean(dirty):
    module = _load_tool_module()
    export = {"code": _STARTED_CODE}
    check = module._require_artifact_written_by
    with pytest.raises(SystemExit, match="weights_solved_by.*calibrate"):
        check(export, _STARTED_CODE, allow_dirty=True)
    export["weights_solved_by"] = {"commit": "b" * 40, "dirty": dirty}
    with pytest.raises(SystemExit, match="weights_solved_by.*--allow-dirty"):
        check(export, _STARTED_CODE, allow_dirty=False)
    assert check(export, _STARTED_CODE, allow_dirty=True) is True
    export["weights_solved_by"]["dirty"] = False
    assert check(export, _STARTED_CODE, allow_dirty=False) is False


@pytest.mark.parametrize(
    "output", ["checkpoint_dir", "out_h5", "out_summary", "gate_report", "out"]
)
def test_output_paths_checked_before_materialize(tmp_path, monkeypatch, output):
    module = _load_tool_module()
    args, events = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [_STARTED_CODE]
    )
    root = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / ".gitignore").write_text("ignored/\n*.ignored\n")
    monkeypatch.setattr(module, "_REPO_ROOT", root)
    args.stages = ["materialize", "calibrate", "qa", "finalize", "package"]
    args.out = tmp_path / "release"
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)
    monkeypatch.setattr(module, "do_materialize", lambda *a, **kw: pytest.fail("late"))
    module._check_output_paths(args, _STARTED_CODE)
    ignored = "ignored" if output in ("checkpoint_dir", "out") else "file.ignored"
    setattr(args, output, root / ignored)
    module._check_output_paths(args, _STARTED_CODE)
    setattr(args, output, root / "untracked")
    args.allow_dirty = True
    module._check_output_paths(args, {**_STARTED_CODE, "dirty": True})
    with pytest.raises(SystemExit, match="outside the checkout"):
        module.main([])
    assert events == ["git"]
    assert not (root / "untracked").exists()


@pytest.mark.parametrize("stage", ["materialize", "qa", "finalize", "package"])
@pytest.mark.parametrize(
    "state,refused",
    [
        ("clean", "could dirty the checkout"),
        ("git without a branch name", "could dirty the checkout"),
        ("through a link", "could dirty the checkout"),
        ("git without an answer on the path", "Git can't say"),
        ("ignored", None),
        ("outside", None),
        ("dirty from the start", None),
        ("a copy inside another repository", None),
        ("git refuses the checkout", None),
        ("git missing", None),
    ],
)
def test_output_path_check_of_a_run_without_calibrate(
    tmp_path, monkeypatch, stage, state, refused
):
    module = _load_tool_module()
    root = tmp_path / "checkout"
    root.mkdir()
    repository = tmp_path if state == "a copy inside another repository" else root
    (repository / ".gitignore").write_text("ignored/\n")
    name = ["-c", "user.name=t", "-c", "user.email=t@example.org"]
    for command in (
        ["init", "-q"],
        ["add", ".gitignore"],
        [*name, "-c", "commit.gpgsign=false", "commit", "-q", "-m", "start"],
    ):
        subprocess.run(["git", "-C", str(repository), *command], check=True)
    monkeypatch.setattr(module, "_REPO_ROOT", root)
    folder = root / ("ignored" if state == "ignored" else "new") / "checkpoint"
    if state == "outside":
        folder = tmp_path / "checkpoint"
    elif state == "through a link":
        (tmp_path / "link").symlink_to(root, target_is_directory=True)
        folder = tmp_path / "link/checkpoint"
    elif state == "git without an answer on the path":
        folder = root / ":(nonsense)checkpoint"
    elif state == "dirty from the start":
        (root / "edit").write_text("")
    elif state == "git refuses the checkout":
        (root / ".git/HEAD").write_text("")
    elif state == "git without a branch name":
        config = ["git", "-C", str(root), "config", "color.branch", "bad"]
        subprocess.run(config, check=True)
        with pytest.raises(subprocess.CalledProcessError):
            module._repo_code_identity(allow_dirty=True)
    elif state == "git missing":
        monkeypatch.setenv("PATH", str(tmp_path))
    args = SimpleNamespace(checkpoint_dir=folder, stages=[stage])
    if refused:
        with pytest.raises(SystemExit, match=refused):
            module._check_output_paths(args, None)
    else:
        module._check_output_paths(args, None)


@pytest.mark.parametrize("stage", ["materialize", "qa", "finalize", "package"])
def test_a_run_without_calibrate_checks_its_paths_first(tmp_path, monkeypatch, stage):
    module = _load_tool_module()
    args, events = _calibrate_through_the_write(module, tmp_path, monkeypatch, [])
    root = tmp_path / "checkout"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    monkeypatch.setattr(module, "_REPO_ROOT", root)
    args.stages, args.checkpoint_dir = [stage], root / "new"
    monkeypatch.setattr(module, "_parse_args", lambda argv: args)
    for name in ("do_materialize", "do_qa", "do_finalize", "do_package"):
        monkeypatch.setattr(module, name, lambda *a, **kw: pytest.fail("late"))
    with pytest.raises(SystemExit, match="could dirty the checkout"):
        module.main([])
    assert events == [] and not (root / "new").exists()


@requires_pytables
def test_package_records_dirty_solver_after_clean_export(tmp_path, monkeypatch):
    module = _load_tool_module()
    clean = {**_writer_code(module), "dirty": False}
    monkeypatch.setattr(module, "_repo_code_identity", lambda allow_dirty: dict(clean))
    args = _package_args_with_hours(module, tmp_path, monkeypatch, gate_state="passed")
    path = args.checkpoint_dir / "consumer_export.json"
    export = json.loads(path.read_text())
    solver = {**_STARTED_CODE, "dirty": True}
    export["weights_solved_by"] = solver
    path.write_text(json.dumps(export))

    args.allow_dirty = False
    with pytest.raises(SystemExit, match="weights_solved_by.*--allow-dirty"):
        module.do_package(args)
    args.allow_dirty = True
    release = Path(module.do_package(args)["release_dir"])
    build = json.loads((release / "build_manifest.json").read_text())
    assert build["weights_solved_by"] == solver
    assert build["code"]["git_commit"] == clean["commit"]
    assert build["build_dirty"] is True


@pytest.mark.parametrize("dirty", [False, True])
def test_unfinished_resume_same_identity(tmp_path, monkeypatch, dirty):
    module = _load_tool_module()
    code = {**_STARTED_CODE, "dirty": dirty}
    args, events = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [code] * 4
    )
    module.do_calibrate(args)
    args.resume = True
    args.epochs += 2
    module.do_calibrate(args)
    assert events.count("solve") == 2
    with np.load(args.checkpoint_dir / "weights_latest.npz") as saved:
        assert int(saved["epochs_done"]) == args.epochs
        assert json.loads(str(saved["weights_solved_by"])) == code


def test_unfinished_resume_dirty_state_only(tmp_path, monkeypatch):
    module = _load_tool_module()
    dirty = {**_STARTED_CODE, "dirty": True}
    args, events = _calibrate_through_the_write(
        module, tmp_path, monkeypatch, [dirty, dirty, _STARTED_CODE]
    )
    module.do_calibrate(args)
    args.resume = True
    args.epochs += 2
    with pytest.raises(
        SystemExit, match=r"dirty=True.*dirty=False.*continue with --resume"
    ):
        module.do_calibrate(args)
    assert events.count("solve") == 1

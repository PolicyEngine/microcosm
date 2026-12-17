import dataclasses
import functools
import hashlib
import importlib.util
import inspect
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import time
import weakref
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import h5py
import hypothesis
import numpy as np
import pandas as pd
import pytest
from hypothesis import strategies as st

from microcosm.build.gates import single_record_concentration, tail_concentration_gate
from microcosm.build.staging_v2 import disabled_staging_delivery
from microcosm.build.us_runtime import h5_io as builder_h5_io
from microcosm.build.us_runtime.input_mass import UsLine32Carriers
from microcosm.calibrate import (
    CalibrationHierarchy,
    HierarchyCategory,
    HierarchyGeography,
    HierarchyNode,
    StoredTargetRows,
    TargetRegistry,
    TargetSpec,
    build_constraint_matrix,
    build_constraint_matrix_from_rows,
    calibrate,
)
from microcosm.calibrate.target_rows import target_rows_from_household_columns
from microcosm.data.stored_inputs import register_sha256
from microcosm.frame import (
    EntitySchema,
    Frame,
    WeightKind,
    Weights,
)
from test_support.microcosm_build.published_target_surfaces import (
    published_national_build_ids,
    published_national_target_surfaces,
)
from test_support.microcosm_build.us_batched_target_materialization import (
    ACA_INPUTS,
    _household_with_target_rows,
)
from test_support.microcosm_build.us_national_gate_battery import (
    armed_national_gate_battery,
)
from test_support.microcosm_diagnostics.json_schema import (
    load_strict_json,
    published_json_schema_errors,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


@pytest.fixture(autouse=True)
def _serial_post_export_scoring(monkeypatch):
    """Certification here runs with the post-export scorer stood in for, or
    with its body stubbed, so none of these tests sizes a worker pool from
    the machine it runs on: certification refuses a machine with no room for
    one worker unless MICROCOSM_POST_EXPORT_WORKERS names a count or serial,
    and the stand-in scorer is the serial one (pooled scoring is the default,
    tracker task 1.4 · 7)."""
    monkeypatch.setenv("MICROCOSM_POST_EXPORT_WORKERS", "serial")


def _load_builder_module():
    root = _TEST_PATHS.repository
    path = root / "tools" / "build_us_fiscal_refresh_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_fiscal_refresh_release", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _builder_function(builder, name: str):
    """One top-level function of the builder, parsed from the tool's file."""
    import ast

    tree = ast.parse(Path(builder.__file__).read_text())
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _calls_named(function, name: str) -> list:
    import ast

    return [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    ]


def _finished_release_manifest(
    release_dir: Path,
    *,
    build: str = "populace-us-2024-test-build",
    evidence: bool = False,
) -> Path:
    """Both manifests as a finished certification leaves them: rewritten into
    the build-folder layout, each naming its release and its build."""
    release_dir.mkdir(parents=True, exist_ok=True)
    named = {"release": release_dir.name, "build": build}
    manifest: dict[str, object] = dict(named)
    if evidence:
        manifest["tier"] = "evidence"
        manifest["known_failures"] = [
            {"failure": "Input coverage failed: x", "owner": "PolicyEngine/microcosm#1"}
        ]
    (release_dir / "build_manifest.json").write_text(json.dumps(named))
    path = release_dir / "release_manifest.json"
    path.write_text(json.dumps(manifest))
    return path


def _manifest_call(builder):
    """The one ``_build_manifests`` call, which certification makes.

    The build (``_main``) writes no manifest: it records what certification
    needs in ``_us_build_record(...)``, and ``_certify_us_build`` reads the
    record back and writes both manifests (microcosm#1585 item 11, PR 4a).
    """
    assert not _calls_named(_builder_function(builder, "_main"), "_build_manifests")
    [call] = _calls_named(
        _builder_function(builder, "_certify_us_build"), "_build_manifests"
    )
    return call


def _recorded(builder, keyword: str) -> str:
    """What ``_main`` hands the build record under ``keyword``, unparsed."""
    import ast

    [call] = _calls_named(_builder_function(builder, "_main"), "_us_build_record")
    return {kw.arg: ast.unparse(kw.value) for kw in call.keywords}[keyword]


def _recorded_gate(builder, name: str) -> str:
    """The ``_main`` local the build record carries as gate ``name``."""
    import ast

    [call] = _calls_named(_builder_function(builder, "_main"), "_us_build_record")
    gates = next(kw.value for kw in call.keywords if kw.arg == "gates")
    return {
        ast.literal_eval(key): ast.unparse(value)
        for key, value in zip(gates.keys, gates.values, strict=True)
    }[name]


def _installed_variable_metadata_index(builder):
    try:
        return builder.PolicyEngineUSVariableMetadataIndex()
    except ImportError:
        pytest.skip("requires the policyengine-us [us] extra")


def _load_acs_local_release_module():
    root = _TEST_PATHS.repository
    tools_path = str(root / "tools")
    if tools_path not in sys.path:
        sys.path.insert(0, tools_path)
    path = root / "tools" / "build_us_acs_local_release.py"
    spec = importlib.util.spec_from_file_location("build_us_acs_local_release", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _load_scorer_module():
    root = _TEST_PATHS.repository
    tools_path = str(root / "tools")
    if tools_path not in sys.path:
        sys.path.insert(0, tools_path)
    path = root / "tools" / "score_us_fiscal_targets.py"
    spec = importlib.util.spec_from_file_location("score_us_fiscal_targets", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_release_and_fiscal_scorer_signatures_have_no_membership_switches() -> None:
    builder = _load_builder_module()
    scorer = _load_scorer_module()

    assert set(inspect.signature(builder._main).parameters) == {"argv"}
    assert set(inspect.signature(scorer.score_frame).parameters) == {
        "h5",
        "ledger_facts",
        "age_targets",
        "allow_unaged_dollar_targets",
        "maximum_microsim_batch_size",
        "allow_legacy_formula_owned_inputs",
        "allow_legacy_cd_provenance",
        "congressional_district_vintage_crosswalk",
        "target_materialization_cache_dir",
        "legacy_pe_flat_h5",
        "soi_population",
    }


def test_telemetry_attempt_id_is_available_before_release_inputs_are_loaded() -> None:
    builder = _load_builder_module()
    timestamp = datetime(2026, 10, 5, 12, 30, tzinfo=UTC)

    assert (
        builder._telemetry_run_id(
            SimpleNamespace(staging_run_id="staged-attempt", release_id="release"),
            timestamp=timestamp,
        )
        == "staged-attempt"
    )
    assert (
        builder._telemetry_run_id(
            SimpleNamespace(staging_run_id=None, release_id="release"),
            timestamp=timestamp,
        )
        == "release"
    )
    generated = builder._telemetry_run_id(
        SimpleNamespace(staging_run_id=None, release_id=None),
        timestamp=timestamp,
    )
    assert generated.startswith("populace-us-build-20261005T123000Z-")
    assert len(generated.rsplit("-", 1)[-1]) == 8


def test_us_emitter_starts_before_dirty_worktree_refusal(monkeypatch) -> None:
    builder = _load_builder_module()
    calls = []

    class FakeEmitter:
        available = True

        def transition_stage(self, stage_id, **details):
            calls.append(("stage", stage_id, details))

        def fail(self, error, **details):
            calls.append(("failed", type(error).__name__, details))

    monkeypatch.setattr(
        builder,
        "_parse_args",
        lambda argv: SimpleNamespace(
            staging_run_id="observed-run",
            release_id="release-id",
            dry_run_gates_report=None,
            maximum_microsim_batch_size=None,
            # The parser's default: not a sample build.
            sample=None,
        ),
    )
    monkeypatch.setattr(builder._ReleaseDryRun, "start", lambda args, argv: None)
    monkeypatch.setattr(builder, "_git_dirty", lambda: True)

    def start_emitter(**run):
        calls.append(("started", run))
        return FakeEmitter()

    monkeypatch.setattr(builder, "start_local_telemetry_emitter_service", start_emitter)

    with pytest.raises(SystemExit, match="dirty git worktree"):
        builder.main([])

    assert calls[0][0] == "started"
    assert calls[0][1]["run_id"] == "observed-run"
    assert calls[1][0:2] == ("stage", "preflight")
    assert calls[2][0:2] == ("failed", "SystemExit")


@pytest.mark.parametrize(
    "removed_option",
    (
        "--include-congressional-district-targets",
        "--diagnostic-skip-tax-expenditure-targets",
        "--zero-support-exclusions",
    ),
)
def test_release_parser_rejects_removed_membership_options(
    removed_option: str,
) -> None:
    builder = _load_builder_module()

    with pytest.raises(SystemExit):
        builder._parse_args(
            [
                "--ledger-facts",
                "facts.jsonl",
                "--out",
                "release",
                removed_option,
            ]
        )


def test__given_matching_warm_start_npz__then_builder_loads_household_weights(
    tmp_path,
) -> None:
    builder = _load_builder_module()
    path = tmp_path / "populace_us_2024_calibration.npz"
    initial = np.asarray([10.0, 20.0, 30.0])
    weights = np.asarray([12.0, 18.0, 35.0])
    np.savez_compressed(
        path,
        household_weight=weights,
        initial_household_weight=initial,
    )

    loaded, payload = builder._load_warm_start_calibration_npz(
        path,
        expected_initial_weights=initial.copy(),
    )

    np.testing.assert_allclose(loaded, weights)
    assert payload["enabled"] is True
    assert payload["n_households"] == 3
    assert payload["sha256"] == builder._sha256(path)


def test_final_household_weight_evidence_round_trips_exact_vector(tmp_path) -> None:
    builder = _load_builder_module()
    import hashlib as _hashlib

    import pandas as _pd

    weights = Weights(
        np.asarray([0.0, 12.0, 35.0]),
        WeightKind.CALIBRATED,
    )
    ids = np.asarray([101, 202, 303], dtype="int64")
    frame = SimpleNamespace(
        n=lambda entity: 3 if entity == "household" else None,
        weights_for=lambda entity: weights if entity == "household" else None,
        table=lambda entity: _pd.DataFrame({"household_id": ids}),
    )
    identity = {"base_dataset_sha256": "probe-base", "seed": 0}

    metadata = builder._write_final_household_weight_evidence(
        tmp_path, frame, identity=identity
    )

    values_path = tmp_path / builder.FINAL_HOUSEHOLD_WEIGHTS_FILENAME
    ids_path = tmp_path / builder.FINAL_HOUSEHOLD_WEIGHT_IDS_FILENAME
    metadata_path = tmp_path / builder.FINAL_HOUSEHOLD_WEIGHTS_METADATA_FILENAME
    np.testing.assert_array_equal(
        np.load(values_path, allow_pickle=False),
        np.asarray([0.0, 12.0, 35.0]),
    )
    np.testing.assert_array_equal(np.load(ids_path, allow_pickle=False), ids)
    assert json.loads(metadata_path.read_text()) == metadata
    assert metadata == {
        "artifact_kind": "populace_final_household_weight_evidence",
        "schema_version": 1,
        "measurement_phase": "release_final",
        "entity": "household",
        "weight_kind": "calibrated",
        "identity": {"base_dataset_sha256": "probe-base", "seed": 0},
        "values": {
            "file": "final_household_weights.npy",
            "dtype": "float64",
            "shape": [3],
            "sha256": builder._sha256(values_path),
        },
        "household_ids": {
            "file": "final_household_weight_ids.npy",
            "dtype": "int64",
            "shape": [3],
            "sha256": builder._sha256(ids_path),
            "ordering_sha256": _hashlib.sha256(ids.tobytes()).hexdigest(),
        },
        "summary": {
            "n_households": 3,
            "household_weight_sum": 47.0,
            "minimum": 0.0,
            "maximum": 35.0,
            "nonzero_count": 2,
            "zero_count": 1,
        },
    }
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))


def test_certified_release_dir_refusal_precedes_all_side_effects() -> None:
    """microcosm#568 round 4: refusal placement is part of the contract —
    one refusal call must precede the base download (the --release-id
    path), and one must precede every output-directory mkdir (the
    auto-generated-id path)."""
    import ast

    builder = _load_builder_module()
    tree = ast.parse(Path(builder.__file__).read_text())
    main_fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_main"
    )
    refusals = [
        n
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", "") == "_refuse_reusing_a_certified_build"
    ]
    downloads = [
        n
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_download_base_h5"
    ]
    mkdirs = [
        n
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "mkdir"
    ]
    assert len(refusals) == 3
    assert downloads and min(r.lineno for r in refusals) < min(
        d.lineno for d in downloads
    ), "the known-id refusal must precede the base download"
    assert mkdirs and sorted(r.lineno for r in refusals)[1] < min(
        m.lineno for m in mkdirs
    ), "the unconditional refusal must precede every output mkdir"
    # And again right before the H5 write: a failed build's --out may be
    # built into again, and its build certified as evidence meanwhile
    # (review of #1681).
    writes = [
        n
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "write_dataset"
    ]
    assert len(writes) == 1
    last = sorted(r.lineno for r in refusals)[2]
    assert last < writes[0].lineno
    assert not any(
        isinstance(n, ast.Call) and last < n.lineno < writes[0].lineno
        for n in ast.walk(main_fn)
        if getattr(getattr(n, "func", None), "attr", "") in {"mkdir", "write_text"}
    )


def test_certified_release_dir_reuse_is_refused(tmp_path) -> None:
    """microcosm#568 round 3: a run pointed at a directory already carrying
    a finished certification's manifests must refuse before writing anything
    — a failed retry would otherwise mix its weight evidence with the prior
    certified release."""
    builder = _load_builder_module()
    release_dir = tmp_path / "releases" / "some-id"
    release_dir.mkdir(parents=True)
    builder._refuse_certified_release_dir_reuse(release_dir)  # absent: fine
    # A manifest a crash left part-written certifies nothing, so it blocks
    # neither a rerun of the certification nor a build (review of #1681).
    for part_written in ("{}", '{"release": "some-id", "bu', '{"schema_version": 1}'):
        (release_dir / "release_manifest.json").write_text(part_written)
        builder._refuse_certified_release_dir_reuse(release_dir)
    _finished_release_manifest(release_dir)
    # The rewrite names the build in the release manifest first: a crash
    # before the build manifest names it too leaves the certification
    # unfinished, as does a build manifest naming another build.
    for build_manifest in ('{"build": {"id": "x"}}', '{"release": "some-id", "bu'):
        (release_dir / "build_manifest.json").write_text(build_manifest)
        builder._refuse_certified_release_dir_reuse(release_dir)
    (release_dir / "build_manifest.json").unlink()
    builder._refuse_certified_release_dir_reuse(release_dir)
    (release_dir / "build_manifest.json").write_text(
        json.dumps({"release": "some-id", "build": "populace-us-2024-other"})
    )
    builder._refuse_certified_release_dir_reuse(release_dir)
    _finished_release_manifest(release_dir)
    with pytest.raises(RuntimeError, match="already carries a certified"):
        builder._refuse_certified_release_dir_reuse(release_dir)


def test_certification_places_the_build_s_own_files_in_its_tier_s_release(
    tmp_path: Path, monkeypatch
) -> None:
    """A build has no tier, so its files are in its own directory.
    Certification copies each one its record pins into the release directory
    of the tier it chose, checking each copy, after removing every file an
    earlier attempt left there, so a check this run skips cannot publish an
    earlier verdict. The artifacts and the #568 weight evidence stay where
    they are, and the record is not touched (microcosm#1585 item 11)."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    record_text = path.read_text()
    build_dir = path.parent / builder.US_BUILD_FILES_DIRECTORY
    (build_dir / builder.FINAL_HOUSEHOLD_WEIGHTS_FILENAME).write_bytes(b"w")
    record = builder._read_us_build_record(path)
    release_dir = builder._certification_release_dir(
        record.release_root, evidence_release=True
    )
    release_dir.mkdir(parents=True)
    for stale in (
        "reform_validation.json",
        "demographics.json",
        "esi_premiums.json",
        "calibration_diagnostics.json",
        "release_certification.json",
        builder.FINAL_HOUSEHOLD_WEIGHT_IDS_FILENAME,
    ):
        (release_dir / stale).write_text('{"an earlier attempt": true}')

    builder._place_build_for_certification(record, release_dir)

    assert sorted(file.name for file in release_dir.iterdir()) == sorted(
        [
            "calibration_diagnostics.json",
            "us_ssi_take_up.json",
            "input_coverage.json",
            "stored_inputs.json",
        ]
    )
    for role, pinned in payload["files"].items():
        name = Path(pinned["path"]).name
        if role in {"dataset", "calibration_weights"}:
            assert not (release_dir / name).exists()
        else:
            assert builder._sha256(release_dir / name) == pinned["sha256"], role
    assert (build_dir / builder.FINAL_HOUSEHOLD_WEIGHTS_FILENAME).exists()
    assert path.read_text() == record_text

    # A copy that differs from the record is refused.
    real_sha256 = builder._sha256

    def corrupted(file):
        file = Path(file)
        if file.parent == release_dir and file.name == "stored_inputs.json":
            return "0" * 64
        return real_sha256(file)

    monkeypatch.setattr(builder, "_sha256", corrupted)
    with pytest.raises(
        RuntimeError, match=r"its stored_inputs file copied to .* hashes to 0{64}"
    ):
        builder._place_build_for_certification(record, release_dir)


def test_the_standing_evidence_owners_are_a_packaged_register() -> None:
    """The standing owners are the packaged US runtime data file
    evidence_failure_owners.json, not the tool's source, so a sign-off is a
    change to that file alone, which a later certifying commit may make
    (microcosm#1585 item 11). Its path in the repository is the one the
    certification rule allows. It is no country resource, so a sign-off
    moves no US spec digest or field count."""
    from importlib.resources import files

    from microcosm.build.country_spec import load_country_spec

    builder = _load_builder_module()
    assert builder.US_EVIDENCE_FAILURE_OWNERS == (
        ("SOI Table 1.4 national dollar fit failed:", "PolicyEngine/microcosm#487"),
        (
            "QRF tail concentration failed:",
            "PolicyEngine/microcosm#481, PolicyEngine/microcosm#487",
        ),
    )
    repository = Path(builder.__file__).resolve().parents[1]
    packaged = files("microcosm.build.us_runtime.data").joinpath(
        builder.US_EVIDENCE_FAILURE_OWNERS_RESOURCE
    )
    assert (
        repository / builder.US_EVIDENCE_FAILURE_OWNERS_REGISTER
    ).read_bytes() == packaged.read_bytes()
    assert builder._certification_may_change(
        builder.US_EVIDENCE_FAILURE_OWNERS_REGISTER
    )
    assert not any(
        resource.endswith(builder.US_EVIDENCE_FAILURE_OWNERS_RESOURCE)
        for resource in load_country_spec("us").resources
    )
    payload = json.loads(packaged.read_text())
    assert all(entry["reason"].strip() for entry in payload["owners"])
    # Read once, with the digest of the bytes it was read from, which an
    # evidence certification records (review of #1681).
    assert builder.US_EVIDENCE_FAILURE_OWNERS_SHA256 == (
        hashlib.sha256(packaged.read_bytes()).hexdigest()
    )

    def register(**changes) -> str:
        return json.dumps({**payload, **changes})

    for broken, message in (
        (register(kind="another"), "schema 1 'us_evidence_failure_owners'"),
        (register(owners={}), "an 'owners' list"),
        (
            register(owners=[{"pattern": "x", "owner": "PolicyEngine/microcosm#1"}]),
            "the reason it is owned",
        ),
        (
            register(
                owners=[
                    {"pattern": "Input coverage failed:", "owner": "Max", "reason": "r"}
                ]
            ),
            "must carry an issue reference",
        ),
        # A register-only commit can certify, so a standing pattern must name
        # one gate's failure lines (review of #1681).
        *(
            (
                register(
                    owners=[
                        {
                            "pattern": pattern,
                            "owner": "PolicyEngine/microcosm#1",
                            "reason": "r",
                        }
                    ]
                ),
                "must be a gate's failure prefix",
            )
            for pattern in ("x", "failed:", "coverage failed:", "Input coverage")
        ),
        (
            register(
                owners=[
                    {"pattern": " ", "owner": "PolicyEngine/microcosm#1", "reason": "r"}
                ]
            ),
            "empty pattern",
        ),
    ):
        with pytest.raises(ValueError, match=re.escape(message)):
            builder._read_standing_evidence_failure_owners(broken)


@pytest.mark.parametrize(
    ("changed", "allowed"),
    [
        ("docs/us-release-build-rule.md", True),
        ("docs/evidence/us-export-subsample-design/route-a-p005/report.json", True),
        ("changelog.d/1585-us-certify-chooses-tier.changed.md", True),
        ("packages/microcosm-build/tests/engine_free/us/test_route_a_driver.py", True),
        ("packages/microcosm-data/tests/engine_free/shared/test_contract.py", True),
        ("test_support/microcosm_build/route_a_driver.py", True),
        ("conftest.py", True),
        ("LICENSE", True),
        ("README.md", True),
        ("tools/route_a/README.md", True),
        ("experiments/us-release-dry-run-margin-evidence.md", True),
        (
            "packages/microcosm-build/src/microcosm/build/us_runtime/data/evidence_failure_owners.json",
            True,
        ),
        ("tools/build_us_fiscal_refresh_release.py", False),
        ("tools/certify_build.py", False),
        ("tools/ci_test_plan.py", False),
        ("packages/microcosm-build/src/microcosm/build/us/gates.json", False),
        ("packages/microcosm-build/src/microcosm/build/us/country_package.json", False),
        (
            "packages/microcosm-build/src/microcosm/build/us_runtime/US_PUMA_LADDER.md",
            False,
        ),
        ("packages/microcosm-build/pyproject.toml", False),
        ("uv.lock", False),
        ("experiments/us-acs-local-l2-basis-20260928/prepare.py", False),
        (".github/workflows/test.yml", False),
    ],
)
def test_a_later_certifying_commit_may_change_only_what_certification_never_runs(
    changed: str, allowed: bool
) -> None:
    """Tests, docs, changelog fragments and the standing owners register, the
    US sign-off, as a UK cut is certified at its sign-off's head
    (microcosm#1585 item 11). Markdown inside a package's source may be read
    at run time, so it counts as code."""
    builder = _load_builder_module()
    assert builder._certification_may_change(changed) is allowed


def test_certification_may_run_at_a_commit_that_changes_only_what_it_never_runs(
    tmp_path: Path, monkeypatch
) -> None:
    """Certification runs at the build's commit, or at a descendant whose
    every change since is one the rule allows, and records what changed; it
    refuses a descendant that changes code, naming the paths, a commit that
    does not descend from the build's, and one it cannot see (microcosm#1585
    item 11). Real commits, in a repository of its own."""
    builder = _load_builder_module()
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def commit(files: dict[str, str], message: str) -> str:
        for name, text in files.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(text)
        git("add", "--all")
        git("commit", "-qm", message)
        return git("rev-parse", "HEAD")

    git("init", "-q")
    register = builder.US_EVIDENCE_FAILURE_OWNERS_REGISTER
    built = commit(
        {"tools/tool.py": "a = 1\n", register: "{}\n", "docs/rule.md": "a\n"},
        "build",
    )
    record = SimpleNamespace(commit=built, build="populace-us-2024-test-build")
    # The checks run in the tool's own checkout, not the current directory.
    monkeypatch.setattr(builder, "_repository_root", lambda: repo)
    monkeypatch.chdir(tmp_path)

    assert builder._certifying_commit(record) == (built, [])
    signed = commit(
        {
            register: '{"owners": []}\n',
            "docs/rule.md": "b\n",
            "packages/microcosm-build/tests/engine_free/us/test_x.py": "\n",
            "changelog.d/1.changed.md": "x\n",
        },
        "sign-off",
    )
    assert builder._certifying_commit(record) == (
        signed,
        sorted(
            [
                "changelog.d/1.changed.md",
                "docs/rule.md",
                "packages/microcosm-build/tests/engine_free/us/test_x.py",
                register,
            ]
        ),
    )
    code = commit({"tools/tool.py": "a = 2\n", "uv.lock": "x\n"}, "code")
    with pytest.raises(SystemExit) as refused:
        builder._certifying_commit(record)
    assert f"Build populace-us-2024-test-build was built at {built}. {code}" in str(
        refused.value
    )
    assert "tools/tool.py, uv.lock." in str(refused.value)

    # A commit beside the sign-off, not after it, does not descend from it.
    git("checkout", "-q", "-b", "other", built)
    commit({"docs/elsewhere.md": "x\n"}, "elsewhere")
    with pytest.raises(SystemExit, match="which does not descend from it"):
        builder._certifying_commit(
            SimpleNamespace(commit=signed, build="populace-us-2024-test-build")
        )
    with pytest.raises(SystemExit, match="which this checkout does not have"):
        builder._certifying_commit(
            SimpleNamespace(commit="e" * 40, build="populace-us-2024-test-build")
        )


def test_a_build_prints_the_commands_that_certify_it_at_either_tier(
    capsys, tmp_path: Path
) -> None:
    """A build has no tier, so it prints the command for each; a failed build
    can be certified only at the evidence tier (microcosm#1585 item 11)."""
    builder = _load_builder_module()
    builder._print_built_result(
        build="populace-us-2024-fixture-build",
        release_root=tmp_path,
        build_dir=tmp_path / "build",
        artifact_root=tmp_path / "artifacts",
        build_record=tmp_path / builder.US_BUILD_RECORD_FILENAME,
        release_gate_failures=["Input coverage failed: x"],
    )
    printed = json.loads(capsys.readouterr().out)
    certify = [
        "uv",
        "run",
        "--no-sync",
        "python",
        "tools/certify_build.py",
        str(tmp_path),
    ]
    assert printed["certify_command"] == shlex.join(certify)
    assert printed["evidence_certify_command"] == shlex.join(
        [*certify, "--evidence-release"]
    )
    assert printed["certifiable_as_certified"] is False
    assert printed["release_gate_failures"] == ["Input coverage failed: x"]
    assert printed["build_dir"] == str(tmp_path / "build")
    assert "release" not in printed and "release_dir" not in printed


def test_certification_is_the_shared_certification_command() -> None:
    """One command certifies a US or a UK build, tools/certify_build.py
    (tracker task 7b · 6): US certification runs under its name, and nothing
    in the builder names the command it replaces."""
    builder = _load_builder_module()

    assert builder._certify_parser().prog == "certify_build.py"
    assert "certify_us_national_build" not in Path(builder.__file__).read_text()


def test_a_build_that_failed_its_release_gates_exits_3(monkeypatch, capsys) -> None:
    """Run as a command, a build that failed release gates once its record was
    written exits 3, so a driver can keep it for an evidence certification;
    any other refusal exits as Python exits (microcosm#1585 item 11)."""
    builder = _load_builder_module()
    assert builder.US_BUILD_FAILED_RELEASE_GATES_EXIT == 3
    assert issubclass(builder._BuildFailedReleaseGatesError, RuntimeError)

    def failed(argv=None):
        raise builder._BuildFailedReleaseGatesError(["ctc failed"])

    monkeypatch.setattr(builder, "main", failed)
    with pytest.raises(SystemExit) as exited:
        builder._run_as_script()
    assert exited.value.code == 3
    assert "Release gates failed: ctc failed" in capsys.readouterr().err

    def refused(argv=None):
        raise RuntimeError("Release gates failed: before the record")

    monkeypatch.setattr(builder, "main", refused)
    with pytest.raises(RuntimeError, match="before the record"):
        builder._run_as_script()
    source = Path(builder.__file__).read_text()
    assert source.rstrip().endswith('if __name__ == "__main__":\n    _run_as_script()')


def test_dense_ssi_fences_cover_the_enforced_bands_and_cite_the_adjudication() -> None:
    """microcosm#566/#567: the dense-arm fence table must cover exactly the
    normally-enforced bands, and every fence must carry the recompute
    adjudication, its re-adjudication trigger, and the arms that keep hard
    enforcement, each named by its builder flag — a fence without its
    documented reason is forbidden."""
    from microcosm.build.us_runtime.ssi_take_up import (
        US_SSI_TAKE_UP_ENFORCED_BAND_KEYS,
    )

    builder = _load_builder_module()
    fences = builder.US_DENSE_SSI_TAKE_UP_ENFORCEMENT_FENCES
    assert set(fences) == set(US_SSI_TAKE_UP_ENFORCED_BAND_KEYS)
    for band, text in fences.items():
        assert "microcosm#566/#567" in text, band
        assert "microcosm#508" in text, band
        assert "Re-adjudicates" in text, band
        assert "--dense-default-dataset arm" in text, band
        assert "The L0+refit and --exact-k arms pass no fences" in text, band
        # The text names arms by builder flag, not by the retired
        # "dense diagnostic" and "sparse certified default" labels.
        assert "diagnostic arm" not in text, band
        assert "sparse certified" not in text, band
        # The adjudication must claim only what the artifacts support:
        # recomputes failed to land the pair in band — NOT a proven
        # periodic map (sol round-1 blocker 3). The refusal scans the
        # WHOLE production sources, not just the constant, so a stray
        # comment cannot reintroduce the overclaim (sol round 2).
        assert "oscillat" not in text.lower(), band
    import microcosm.build.us_runtime.ssi_take_up as ssi_module

    for source_path in (Path(builder.__file__), Path(ssi_module.__file__)):
        assert "oscillat" not in source_path.read_text().lower(), source_path


def test_ssi_delivery_fences_are_passed_on_the_dense_arm_only() -> None:
    """The L0+refit and --exact-k arms must keep hard enforcement: structurally,
    main()'s single _enforce_ssi_take_up_delivery call may pass the fence
    table only under args.dense_default_dataset, with None otherwise (the
    #443 AST-guard pattern)."""
    import ast

    builder = _load_builder_module()
    tree = ast.parse(Path(builder.__file__).read_text())
    main_fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_main"
    )
    calls = [
        n
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Call)
        and getattr(n.func, "id", "") == "_enforce_ssi_take_up_delivery"
    ]
    assert len(calls) == 1, "exactly one delivery-enforcement call site"
    fence_kwargs = [kw for kw in calls[0].keywords if kw.arg == "enforcement_fences"]
    assert len(fence_kwargs) == 1, "the call site must pass enforcement_fences"
    value = fence_kwargs[0].value
    assert isinstance(value, ast.IfExp), "fences must be arm-conditional"
    assert isinstance(value.test, ast.Attribute)
    assert getattr(value.test.value, "id", "") == "args"
    assert value.test.attr == "dense_default_dataset"
    assert getattr(value.body, "id", "") == "US_DENSE_SSI_TAKE_UP_ENFORCEMENT_FENCES"
    assert isinstance(value.orelse, ast.Constant) and value.orelse.value is None


def test_delivery_gate_result_reaches_the_manifest_gates_block() -> None:
    """A release built with fences must be distinguishable from one whose
    bands passed enforcement: the delivery gate result (effective enforced
    set + fenced rows with adjudication text) must ride the manifest gates
    block: main() records it for certification, which threads it into
    _build_manifests."""
    import ast

    builder = _load_builder_module()
    tree = ast.parse(Path(builder.__file__).read_text())
    assert _recorded_gate(builder, "ssi_take_up_delivery_gate_result") == (
        "ssi_take_up_delivery_gate_result"
    )
    assert any(
        kw.arg == "ssi_take_up_delivery_gate_result"
        for kw in _manifest_call(builder).keywords
    ), "the _build_manifests call must thread the delivery gate result"
    build_fn = next(
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_build_manifests"
    )
    carrier_dicts = [
        node
        for node in ast.walk(build_fn)
        if isinstance(node, ast.Dict)
        and any(
            isinstance(key, ast.Constant) and key.value == "ssi_take_up_delivery"
            for key in node.keys
        )
    ]
    assert len(carrier_dicts) >= 2, (
        "BOTH manifest writers (build_manifest.json gates block AND "
        "release_manifest.json build section) must record the "
        "ssi_take_up_delivery receipt — release_manifest.json alone has "
        f"to distinguish fenced from enforced delivery; found "
        f"{len(carrier_dicts)} carrier dict(s)"
    )


def test_final_household_weight_evidence_writes_only_on_gate_failure_path() -> None:
    """microcosm#568 review blocker 2: the evidence pair must be written on
    the batched gate-failure path ONLY — green runs carry weights in the
    certified H5. Enforced structurally (the #443 AST-guard pattern): the
    sole main() call site must sit inside the ``if terminal_gate_failures:``
    branch, before its raise."""
    import ast

    builder = _load_builder_module()
    source = Path(builder.__file__).read_text()
    tree = ast.parse(source)
    calls: list[tuple[ast.Call, list[ast.AST]]] = []

    class Visitor(ast.NodeVisitor):
        def __init__(self):
            self.stack: list[ast.AST] = []

        def generic_visit(self, node):
            self.stack.append(node)
            super().generic_visit(node)
            self.stack.pop()

        def visit_Call(self, node):
            name = getattr(node.func, "id", getattr(node.func, "attr", ""))
            if name == "_write_final_household_weight_evidence":
                calls.append((node, list(self.stack)))
            self.generic_visit(node)

    Visitor().visit(tree)
    main_calls = [
        (node, stack)
        for node, stack in calls
        if any(
            isinstance(anc, ast.FunctionDef) and anc.name == "_main" for anc in stack
        )
    ]
    assert len(main_calls) == 1
    call_node, stack = main_calls[0]
    guarding_ifs = [
        anc
        for anc in stack
        if isinstance(anc, ast.If)
        and isinstance(anc.test, ast.Name)
        and anc.test.id == "terminal_gate_failures"
    ]
    assert guarding_ifs, (
        "final-household-weight evidence must be written inside the "
        "terminal_gate_failures branch only"
    )
    guard = guarding_ifs[-1]
    # The call must sit in the IF BODY (an else-branch call would run on
    # green runs) and strictly before the branch's raise.
    body_nodes = [n for stmt in guard.body for n in ast.walk(stmt)]
    assert call_node in body_nodes, (
        "evidence call must be in the terminal_gate_failures if-body, "
        "not its else branch"
    )
    # The refusal is formed in the branch and raised once the record is
    # written (microcosm#1585 item 11, PR 4a).
    refusals = [
        n
        for n in body_nodes
        if isinstance(n, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "build_refusal"
            for target in n.targets
        )
    ]
    assert refusals and call_node.lineno < min(r.lineno for r in refusals), (
        "evidence must be persisted before the batched refusal"
    )
    # The green continuation must clean up a prior failed attempt's
    # evidence (release-dir reuse, microcosm#568 round 2) before the
    # certified dataset write.
    main_fn = next(
        anc for anc in stack if isinstance(anc, ast.FunctionDef) and anc.name == "_main"
    )

    def _is_bound_cleanup_for(node):
        if not isinstance(node, ast.For) or node.lineno <= guard.end_lineno:
            return False
        # The iterable must BE a tuple (no slicing/subscript tricks) whose
        # elements name all three evidence filename constants.
        if not isinstance(node.iter, ast.Tuple):
            return False
        iter_names = {
            name.id for name in ast.walk(node.iter) if isinstance(name, ast.Name)
        }
        if not iter_names >= {
            "FINAL_HOUSEHOLD_WEIGHTS_FILENAME",
            "FINAL_HOUSEHOLD_WEIGHT_IDS_FILENAME",
            "FINAL_HOUSEHOLD_WEIGHTS_METADATA_FILENAME",
        }:
            return False
        # The unlink must be called ON THE LOOP TARGET, not a decoy.
        target = node.target.id if isinstance(node.target, ast.Name) else None
        return target is not None and any(
            isinstance(c, ast.Call)
            and getattr(c.func, "attr", "") == "unlink"
            and isinstance(getattr(c.func, "value", None), ast.Name)
            and c.func.value.id == target
            for stmt in node.body
            for c in ast.walk(stmt)
        )

    cleanup_unlinks = [n for n in ast.walk(main_fn) if _is_bound_cleanup_for(n)]
    dataset_writes = [
        n
        for n in ast.walk(main_fn)
        if isinstance(n, ast.Call)
        and getattr(n.func, "attr", "") == "write_dataset"
        and n.lineno > guard.end_lineno
    ]
    assert cleanup_unlinks and dataset_writes, (
        "green path must unlink ALL THREE stale evidence files (bound by "
        "constant name) and write the dataset"
    )
    assert min(n.lineno for n in cleanup_unlinks) < min(
        n.lineno for n in dataset_writes
    ), "stale-evidence cleanup must precede the certified dataset write"


def test__given_mismatched_warm_start_initial_weights__then_builder_rejects_npz(
    tmp_path,
) -> None:
    builder = _load_builder_module()
    path = tmp_path / "populace_us_2024_calibration.npz"
    np.savez_compressed(
        path,
        household_weight=np.asarray([12.0, 18.0, 35.0]),
        initial_household_weight=np.asarray([10.0, 20.0, 30.0]),
    )

    with pytest.raises(ValueError, match="different initial household weights"):
        builder._load_warm_start_calibration_npz(
            path,
            expected_initial_weights=np.asarray([10.0, 20.0, 31.0]),
        )


def _checkpoint_rows(frame: Frame, names: tuple[str, ...] = ()) -> StoredTargetRows:
    """The target rows a cache file stores for ``frame``'s household ``names``."""

    return target_rows_from_household_columns(frame.table("household"), names)


def _mock_target_frame(small_frame: Frame) -> Frame:
    """``small_frame`` with the household columns target compilation adds."""

    tables = {
        entity: small_frame.table(entity).copy() for entity in small_frame.entities
    }
    tables["household"]["mock_measure"] = np.asarray([1.5, 2.5])
    tables["household"]["mock_filter"] = np.asarray([1, 0], dtype=np.int64)
    return Frame(
        tables,
        small_frame.schema,
        {"household": small_frame.weights_for("household")},
        small_frame.strata,
    )


def test__given_target_frame_checkpoint__then_builder_round_trips_rows(
    monkeypatch,
    tmp_path,
    small_frame,
) -> None:
    """The cache file stores the target rows and the household weights;
    a hit returns the rows unchanged with the staged frame, and compiles the
    registry from the staged columns and the stored rows."""

    builder = _load_builder_module()
    monkeypatch.setattr(builder, "US_SCHEMA", small_frame.schema)
    rows = _checkpoint_rows(
        _mock_target_frame(small_frame), ("mock_measure", "mock_filter")
    )
    # No filter: a hit refuses a target whose filter is a stored row.
    target = TargetSpec(
        name="mock.measure",
        entity="household",
        measure="mock_measure",
        value=1500.0,
        source="Mock source",
    )
    unmaterialized = TargetSpec(
        name="mock.unmaterialized",
        entity="household",
        measure="mock_unmaterialized",
        value=1.0,
        source="Mock source",
    )
    identity = builder._target_frame_checkpoint_identity(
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
    # 12 = the identity carries the staged-frame digest (microcosm#956); 13 =
    # the batched base pass. Schema 3 stores the target rows and the household
    # weights instead of the target frame's tables (decision 1.1 · 3).
    assert identity["schema_version"] == 3
    assert (
        identity["materializer_version"]
        == builder.TARGET_FRAME_CHECKPOINT_MATERIALIZER_VERSION
    )
    assert identity["staged_frame_sha256"] == "staged-frame-sha"
    # The SSI prior-weight basis is identity-bearing (microcosm#543 instance
    # 2): unflagged runs carry the key as None.
    assert identity["ssi_take_up_prior_weight_basis_sha256"] is None
    assert identity["weeks_unemployed_source_sha256"] == "weeks-source-sha"
    path = tmp_path / "target_frame_checkpoint.h5"

    payload = builder._write_target_frame_checkpoint(
        path,
        rows=rows,
        household_weights=small_frame.weights_for("household"),
        identity=identity,
        compilation={"declared_targets": 2},
        build_commit="fixture-commit",
    )
    loaded = builder._read_target_frame_checkpoint(
        path,
        base_frame=small_frame,
        identity=identity,
        target_specs=(target, unmaterialized),
    )

    assert payload["status"] == "miss_written"
    assert payload["schema_version"] == 3
    with h5py.File(path, "r") as h5:
        assert set(h5) == {"rows", "weights"}
        assert int(h5.attrs["schema_version"]) == 3
    assert loaded is not None
    loaded_frame, loaded_rows, loaded_registry, loaded_compilation = loaded
    assert loaded_rows.row_names == rows.row_names
    np.testing.assert_array_equal(loaded_rows.record_ids, rows.record_ids)
    for attribute in ("data", "indices", "indptr"):
        assert getattr(loaded_rows.matrix, attribute).tobytes() == (
            getattr(rows.matrix, attribute).tobytes()
        )
    for entity in small_frame.entities:
        pd.testing.assert_frame_equal(
            loaded_frame.table(entity), small_frame.table(entity), check_exact=True
        )
    assert np.array_equal(
        loaded_frame.weights_for("household").values,
        small_frame.weights_for("household").values,
    )
    assert loaded_frame.weights_for("household").kind is WeightKind.DESIGN
    pd.testing.assert_series_equal(loaded_frame.strata, small_frame.strata)
    assert [spec.name for spec in loaded_registry.specs] == ["mock.measure"]
    assert loaded_compilation["compiled_candidate_targets"] == 1
    assert loaded_compilation["dropped_target_names"] == ["mock.unmaterialized"]
    assert loaded_compilation["target_frame_checkpoint"]["status"] == "hit"
    assert loaded_compilation["target_frame_checkpoint"]["schema_version"] == 3
    assert (
        loaded_compilation["target_frame_checkpoint"]["stored_compilation"][
            "declared_targets"
        ]
        == 2
    )


@pytest.mark.parametrize(
    "stored_schema_version", [1, 2, 4], ids=["schema 1", "schema 2", "schema 4"]
)
def test_target_frame_checkpoint_in_another_schema_is_a_miss(
    monkeypatch,
    tmp_path,
    small_frame,
    stored_schema_version,
) -> None:
    """A cache file in another layout is read as a miss, never as a refusal,
    so the build recomputes the targets and replaces it."""

    builder = _load_builder_module()
    monkeypatch.setattr(builder, "US_SCHEMA", small_frame.schema)
    assert builder.TARGET_FRAME_CHECKPOINT_SCHEMA_VERSION == 3
    path = tmp_path / "other-schema.h5"
    builder._write_target_frame_checkpoint(
        path,
        rows=_checkpoint_rows(small_frame),
        household_weights=small_frame.weights_for("household"),
        identity={},
        compilation={},
        build_commit="fixture-commit",
    )
    with h5py.File(path, mode="r+") as h5:
        h5.attrs["schema_version"] = stored_schema_version

    assert (
        builder._read_target_frame_checkpoint(
            path, base_frame=small_frame, identity={}, target_specs=()
        )
        is None
    )
    assert builder._stored_target_frame_checkpoint_schema_version(path) == (
        stored_schema_version
    )


def test__given_stale_materializer_version_checkpoint__then_builder_rejects_it(
    monkeypatch,
    tmp_path,
    small_frame,
) -> None:
    """A checkpoint stored under a superseded materializer version must not load.

    Version 12 adds the staged-frame digest to the identity (microcosm#956)
    and 13 the batched base pass. The version constant participates in the
    identity comparison; this pins rejection of the immediately preceding
    version and the one before it, derived from the current constant so every
    bump moves the test with it.
    """
    builder = _load_builder_module()
    monkeypatch.setattr(builder, "US_SCHEMA", small_frame.schema)
    rows = _checkpoint_rows(
        _mock_target_frame(small_frame), ("mock_measure", "mock_filter")
    )
    target = TargetSpec(
        name="mock.measure",
        entity="household",
        measure="mock_measure",
        filter="mock_filter",
        value=1500.0,
        source="Mock source",
    )
    identity = builder._target_frame_checkpoint_identity(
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
    current = builder.TARGET_FRAME_CHECKPOINT_MATERIALIZER_VERSION
    assert current >= 14  # Version 13 includes non-filers in SOI rows (#1644).
    assert identity["materializer_version"] == current
    assert identity["soi_population"] == "files_return_for_aca_ptc"
    # The two preceding versions must both miss against the current version.
    stale_identity = {**dict(identity), "materializer_version": current - 1}
    older_identity = {**dict(identity), "materializer_version": current - 2}
    path = tmp_path / "target_frame_checkpoint.h5"
    builder._write_target_frame_checkpoint(
        path,
        rows=rows,
        household_weights=small_frame.weights_for("household"),
        identity=stale_identity,
        compilation={"declared_targets": 1},
        build_commit="fixture-commit",
    )

    loaded = builder._read_target_frame_checkpoint(
        path,
        base_frame=small_frame,
        identity=identity,
        target_specs=(target,),
    )

    assert loaded is None

    builder._write_target_frame_checkpoint(
        path,
        rows=rows,
        household_weights=small_frame.weights_for("household"),
        identity=older_identity,
        compilation={"declared_targets": 1},
        build_commit="fixture-commit",
    )
    assert (
        builder._read_target_frame_checkpoint(
            path,
            base_frame=small_frame,
            identity=identity,
            target_specs=(target,),
        )
        is None
    )

    # Instance 2 of the same class (microcosm#543): a checkpoint written by a
    # run without --ssi-take-up-prior-weight-basis must not serve a run that
    # passes it (O attempt 3 warm-hit attempt 2's checkpoint and solved on
    # the other basis's SSI rows).
    basis_identity = builder._target_frame_checkpoint_identity(
        base_dataset_sha256="base-sha",
        policyengine_us_version="1.2.3",
        seed=0,
        target_period=builder.PERIOD,
        target_registry_version="registry-sha",
        weeks_unemployed_source_sha256="weeks-source-sha",
        congressional_district_vintage_crosswalk_sha256="crosswalk-sha",
        # Held equal to the writing run's digest so this case still isolates
        # the basis-artifact key (microcosm#543 instance 2). The broader
        # frozen-assignment digest is covered separately below.
        ssi_take_up_assignment_sha256="ssi-flags-sha",
        selection_identities_sha256=None,
        staged_frame_sha256="staged-frame-sha",
        ssi_take_up_prior_weight_basis_sha256="basis-artifact-sha",
    )
    basis_path = tmp_path / "target_frame_checkpoint_basis.h5"
    builder._write_target_frame_checkpoint(
        basis_path,
        rows=rows,
        household_weights=small_frame.weights_for("household"),
        identity=identity,
        compilation={"declared_targets": 1},
        build_commit="fixture-commit",
    )

    loaded_with_basis = builder._read_target_frame_checkpoint(
        basis_path,
        base_frame=small_frame,
        identity=basis_identity,
        target_specs=(target,),
    )

    assert loaded_with_basis is None


def test_ssi_candidate_amount_uses_december_person_values() -> None:
    builder = _load_builder_module()

    class FakeSimulation:
        def calculate(self, variable, *, period, map_to):
            assert variable == "uncapped_ssi"
            assert period == "2024-12"
            assert map_to == "person"
            return np.asarray([0.0, 125.0, -2.0])

    values = builder._ssi_person_uncapped_amount(
        SimpleNamespace(),
        simulation=FakeSimulation(),
    )

    np.testing.assert_array_equal(values, np.asarray([0.0, 125.0, -2.0]))


def _band_spec(value, lower, upper, name, *, role=None, extra=None):
    """A minimal registry target spec carrying first-class age bounds."""
    metadata = {
        "target_role": role,
        "age_lower_bound": lower,
        "age_upper_bound": upper,
        **(extra or {}),
    }
    return SimpleNamespace(value=value, metadata=metadata, name=name)


def test_ssi_band_targets_from_registry_read_the_ledger_band_specs() -> None:
    builder = _load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    # The real feed's under-18 fact carries an explicit "age >= 0"
    # constraint, so its lower bound compiles as "0", not "-inf"; ages are
    # nonnegative, so both mean the same stratum (PR #477 review finding 1).
    specs = (
        _band_spec(1_001_922.0, "0", "18", "under-18", role=role),
        _band_spec(3_905_779.0, "18", "65", "18-64", role=role),
        _band_spec(2_382_142.0, "65", "inf", "65-plus", role=role),
        SimpleNamespace(value=9.0, metadata={"target_role": "other"}, name="unrelated"),
    )
    assert builder._ssi_take_up_band_targets_from_registry(specs) == {
        "under_18": pytest.approx(1_001_922.0),
        "18_64": pytest.approx(3_905_779.0),
        "65_plus": pytest.approx(2_382_142.0),
    }


def test_ssi_band_targets_accept_unbounded_lower_edge_spelling() -> None:
    builder = _load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    specs = (
        _band_spec(1_001_922.0, "-inf", "18", "under-18", role=role),
        _band_spec(3_905_779.0, "18", "65", "18-64", role=role),
        _band_spec(2_382_142.0, "65", "inf", "65-plus", role=role),
    )
    assert builder._ssi_take_up_band_targets_from_registry(specs)[
        "under_18"
    ] == pytest.approx(1_001_922.0)


def test_ssi_band_targets_fail_closed_when_a_band_is_missing() -> None:
    builder = _load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    specs = (
        _band_spec(1_001_922.0, "-inf", "18", "under-18", role=role),
        _band_spec(2_382_142.0, "65", "inf", "65-plus", role=role),
    )
    with pytest.raises(RuntimeError, match=r"missing band\(s\) \['18_64'\]"):
        builder._ssi_take_up_band_targets_from_registry(specs)


def test_ssi_band_targets_reject_unrecognized_bounds() -> None:
    builder = _load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    specs = (_band_spec(1_001_922.0, "-inf", "19", "off-by-one", role=role),)
    with pytest.raises(RuntimeError, match="unrecognized age bounds"):
        builder._ssi_take_up_band_targets_from_registry(specs)


def test_ssi_band_targets_reject_duplicate_bands() -> None:
    builder = _load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    specs = (
        _band_spec(1_001_922.0, "-inf", "18", "under-18", role=role),
        _band_spec(999_999.0, "-inf", "18", "under-18-again", role=role),
    )
    with pytest.raises(RuntimeError, match="duplicate registry targets"):
        builder._ssi_take_up_band_targets_from_registry(specs)


def test_ssi_band_targets_reject_nonpositive_values() -> None:
    builder = _load_builder_module()
    role = builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE
    specs = (_band_spec(0.0, "-inf", "18", "under-18", role=role),)
    with pytest.raises(RuntimeError, match="finite and positive"):
        builder._ssi_take_up_band_targets_from_registry(specs)


def test__given_stale_target_frame_checkpoint__then_builder_ignores_it(
    tmp_path,
    small_frame,
) -> None:
    builder = _load_builder_module()
    fresh_identity = builder._target_frame_checkpoint_identity(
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
    stale_identity = {
        **fresh_identity,
        "weeks_unemployed_source_sha256": "old-weeks-source-sha",
    }
    path = tmp_path / "target_frame_checkpoint.h5"
    builder._write_target_frame_checkpoint(
        path,
        rows=_checkpoint_rows(small_frame),
        household_weights=small_frame.weights_for("household"),
        identity=stale_identity,
        compilation={},
        build_commit="fixture-commit",
    )

    loaded = builder._read_target_frame_checkpoint(
        path,
        base_frame=small_frame,
        identity=fresh_identity,
        target_specs=(),
    )

    assert loaded is None


def test__given_matching_target_frame_checkpoint__then_builder_skips_materialization(
    monkeypatch,
    tmp_path,
    small_frame,
) -> None:
    builder = _load_builder_module()
    target = TargetSpec(
        name="mock.measure",
        entity="household",
        measure="household_id",
        value=1.0,
        source="Mock source",
    )
    registry = TargetRegistry((target,), country="us")
    identity = builder._target_frame_checkpoint_identity(
        base_dataset_sha256="base-sha",
        policyengine_us_version="1.2.3",
        seed=0,
        target_period=builder.PERIOD,
        target_registry_version=registry.version,
        weeks_unemployed_source_sha256="weeks-source-sha",
        congressional_district_vintage_crosswalk_sha256=None,
        ssi_take_up_assignment_sha256="ssi-flags-sha",
        selection_identities_sha256=None,
        staged_frame_sha256="staged-frame-sha",
    )

    def fail_materialize(*args, **kwargs):
        raise AssertionError("materialization should not run on checkpoint hit")

    monkeypatch.setattr(builder, "_materialize_target_frame_and_rows", fail_materialize)
    stored_rows = _checkpoint_rows(small_frame, ("household_id",))
    monkeypatch.setattr(
        builder,
        "_read_target_frame_checkpoint",
        lambda path, **kwargs: (
            small_frame,
            stored_rows,
            registry,
            {"target_frame_checkpoint": {"status": "hit"}},
        ),
    )

    loaded_frame, loaded_rows, loaded_registry, compilation = (
        builder._load_or_materialize_target_frame(
            small_frame,
            (target,),
            target_frame_checkpoint_path=tmp_path / "target_frame_checkpoint.h5",
            target_frame_checkpoint_identity=identity,
            target_frame_checkpoint_build_commit="reading-commit",
        )
    )

    assert loaded_frame is small_frame
    assert loaded_registry is registry
    assert compilation["target_frame_checkpoint"]["status"] == "hit"
    # A hit returns the rows the cache file stores.
    assert loaded_rows is stored_rows


def _restaged_frame(
    frame: Frame,
    *,
    person: pd.DataFrame | None = None,
    weights: Weights | None = None,
    strata: pd.Series | None = None,
) -> Frame:
    tables = {entity: frame.table(entity).copy() for entity in frame.entities}
    if person is not None:
        tables["person"] = person
    return Frame(
        tables,
        frame.schema,
        {"household": frame.weights_for("household") if weights is None else weights},
        frame.strata if strata is None else strata,
    )


def test_staged_frame_digest_moves_with_any_one_staged_input(small_frame) -> None:
    """microcosm#956: one changed staged column, dtype, name, weight or
    stratum changes the digest; an equal frame rebuilt from copies does not."""

    builder = _load_builder_module()
    digest = builder._staged_frame_sha256
    baseline = digest(small_frame)
    person = small_frame.table("person")

    assert len(baseline) == 64
    assert digest(_restaged_frame(small_frame, person=person.copy())) == baseline

    one_value = person.copy()
    one_value.loc[3, "income"] = 51.0
    narrower = person.copy()
    narrower["income"] = narrower["income"].astype(np.float32)
    renamed = person.rename(columns={"income": "income_renamed"})
    reordered = person[["person_id", "income", "person_household_id"]]
    one_stratum = small_frame.strata.copy()
    one_stratum.iloc[3] = "puf"
    variants = {
        "one staged value": _restaged_frame(small_frame, person=one_value),
        "same values, narrower dtype": _restaged_frame(small_frame, person=narrower),
        "renamed column": _restaged_frame(small_frame, person=renamed),
        "reordered columns": _restaged_frame(small_frame, person=reordered),
        "one weight": _restaged_frame(
            small_frame,
            weights=Weights(np.asarray([1000.0, 2001.0]), WeightKind.DESIGN),
        ),
        "weight kind": _restaged_frame(
            small_frame,
            weights=Weights(np.asarray([1000.0, 2000.0]), WeightKind.IMPORTANCE),
        ),
        "one stratum": _restaged_frame(small_frame, strata=one_stratum),
    }
    digests = {name: digest(frame) for name, frame in variants.items()}
    assert all(value != baseline for value in digests.values()), digests
    assert len(set(digests.values())) == len(digests)


def test_staged_frame_digest_covers_every_entity_table() -> None:
    """microcosm#956: every US entity table feeds the digest, not only person.

    The materializer reads group-entity inputs too (household ``state_fips``,
    for one), so one changed value or one added column in any table must move
    the digest, as must a weight vector on a group entity. The loop runs over
    the real ``US_SCHEMA``, so a new entity is covered as soon as it exists.
    """

    builder = _load_builder_module()
    base = _multi_reform_frame(builder)
    assert tuple(base.entities) == tuple(builder.US_SCHEMA.entities)
    assert len(base.entities) == 6
    tables = {entity: base.table(entity).copy() for entity in base.entities}
    for entity, table in tables.items():
        # Column names are globally unique across tables (the flattening rule).
        table[f"{entity}_staged_input"] = np.arange(len(table), dtype="int64")
    household_weights = {"household": base.weights_for("household")}

    def digest(
        changed: dict[str, pd.DataFrame] | None = None,
        weights: dict[str, Weights] | None = None,
    ) -> str:
        return builder._staged_frame_sha256(
            Frame(
                tables if changed is None else changed,
                builder.US_SCHEMA,
                household_weights if weights is None else weights,
            )
        )

    def copied() -> dict[str, pd.DataFrame]:
        return {entity: table.copy() for entity, table in tables.items()}

    baseline = digest()
    assert digest(copied()) == baseline
    variants: dict[str, str] = {}
    for entity in builder.US_SCHEMA.entities:
        one_value = copied()
        one_value[entity].loc[0, f"{entity}_staged_input"] = 7
        variants[f"{entity}: one value"] = digest(one_value)
        added = copied()
        added[entity][f"{entity}_added_input"] = 0
        variants[f"{entity}: added column"] = digest(added)
    recoded = copied()
    recoded["household"].loc[1, "state_fips"] = 34
    variants["household: state_fips recode"] = digest(recoded)
    variants["tax_unit: weights added"] = digest(
        weights={
            **household_weights,
            "tax_unit": Weights(np.ones(3), WeightKind.DESIGN),
        }
    )
    assert baseline not in variants.values(), variants
    assert len(set(variants.values())) == len(variants)


#: The staged-frame digest of ``_golden_staged_frame`` under
#: ``us_fiscal_refresh_staged_frame_v1``. A pass-B checkpoint hit needs a new
#: process to reproduce pass A's digest for an equal frame, so the value is
#: pinned, not only compared within one process. If this assertion moves, the
#: byte framing (or a dtype name it hashes) changed: rename
#: ``STAGED_FRAME_DIGEST_CODEC`` and repin, never repin alone.
GOLDEN_STAGED_FRAME_SHA256 = (
    "26eb1cb211ad6f5c4fce85bca76a52986ba1bd390ca9db5c006ea5a477504305"
)


def _golden_staged_frame() -> Frame:
    """A fixed frame that reaches every encoding branch of the digest."""

    person = pd.DataFrame(
        {
            "person_id": np.arange(4, dtype="int64"),
            "person_household_id": np.asarray([1, 1, 2, 2], dtype="int64"),
            "income": np.asarray([100.5, 0.0, -250.25, np.nan]),
            "is_flag": np.asarray([True, False, True, False]),
            "masked_flag": pd.arrays.BooleanArray(
                np.asarray([True, True, False, True]),
                np.asarray([False, True, False, True]),
            ),
            "label": pd.Series(["a", "", None, "é"], dtype=object),
            "mixed": pd.Series([1, "1", 1.5, None], dtype=object),
        }
    )
    household = pd.DataFrame(
        {
            "household_id": np.asarray([1, 2], dtype="int64"),
            "state_fips": np.asarray([6, 36], dtype="int32"),
        }
    )
    return Frame(
        {"person": person, "household": household},
        EntitySchema(group_entities=("household",)),
        {
            "household": Weights(np.asarray([1000.0, 2000.0]), WeightKind.DESIGN),
            "person": Weights(np.asarray([1.0, 2.0, 3.0, 4.0]), WeightKind.IMPORTANCE),
        },
        pd.Series(["asec", "asec", "puf", "puf"], index=person.index),
    )


def test_staged_frame_digest_is_pinned_across_processes() -> None:
    """microcosm#956: the digest of a fixed frame is a known constant."""

    builder = _load_builder_module()
    assert builder.STAGED_FRAME_DIGEST_CODEC == "us_fiscal_refresh_staged_frame_v1"
    assert (
        builder._staged_frame_sha256(_golden_staged_frame())
        == GOLDEN_STAGED_FRAME_SHA256
    )


def _staged_digest_with_person_column(builder, frame: Frame, column) -> str:
    """Digest ``frame`` with ``column`` appended to its person table."""

    person = frame.table("person").copy()
    person["staged"] = column
    return builder._staged_frame_sha256(_restaged_frame(frame, person=person))


def test_staged_frame_digest_names_the_dtype_of_same_width_values(
    small_frame,
) -> None:
    """Equal bytes under another dtype still move the digest.

    Each pair below has identical value bytes and byte length, so only the
    digest's dtype field tells the columns apart; a staging cast between them
    must not reuse a checkpoint materialized from the other dtype.
    """

    builder = _load_builder_module()
    flags = [True, False, True, False]
    pairs = {
        "bool vs uint8 flags": (
            np.asarray(flags, dtype=np.bool_),
            np.asarray(flags, dtype=np.uint8),
        ),
        "int64 vs float64 zeros": (
            np.zeros(4, dtype=np.int64),
            np.zeros(4, dtype=np.float64),
        ),
        "int64 vs uint64 zeros": (
            np.zeros(4, dtype=np.int64),
            np.zeros(4, dtype=np.uint64),
        ),
    }
    for name, (left, right) in pairs.items():
        assert left.tobytes() == right.tobytes(), name
        assert _staged_digest_with_person_column(
            builder, small_frame, left
        ) != _staged_digest_with_person_column(builder, small_frame, right), name


def test_staged_frame_digest_frames_variable_width_and_masked_values(
    small_frame,
) -> None:
    """Missing is not "", string boundaries cannot shift, mixed objects carry
    their types, and bits hidden under a nullable mask cannot move the digest."""

    builder = _load_builder_module()

    def staged(column: pd.Series) -> str:
        return _staged_digest_with_person_column(builder, small_frame, column)

    assert staged(pd.Series(["ab", "c", "", None], dtype=object)) != staged(
        pd.Series(["a", "bc", "", None], dtype=object)
    )
    assert staged(pd.Series(["a", "b", "", None], dtype=object)) != staged(
        pd.Series(["a", "b", None, ""], dtype=object)
    )
    # A mixed column takes the typed encoding and an all-string column the
    # utf8 one, so the two never collide.
    assert staged(pd.Series([1, "1", "x", "y"], dtype=object)) != staged(
        pd.Series(["1", "1", "x", "y"], dtype=object)
    )
    # Within the typed encoding every value carries its type, so swapping an
    # integer with its spelling still moves the digest.
    assert staged(pd.Series([1, "1", "x", "y"], dtype=object)) != staged(
        pd.Series(["1", 1, "x", "y"], dtype=object)
    )
    mask = np.asarray([False, True, False, True])
    hidden_true = pd.Series(
        pd.arrays.BooleanArray(np.asarray([True, True, False, True]), mask)
    )
    hidden_false = pd.Series(
        pd.arrays.BooleanArray(np.asarray([True, False, False, False]), mask)
    )
    assert staged(hidden_true) == staged(hidden_false)
    assert staged(hidden_false) != staged(
        pd.Series([True, False, False, False], dtype="boolean")
    )


def test_target_frame_checkpoint_hit_records_source_commit_not_identity(
    monkeypatch,
    tmp_path,
    small_frame,
) -> None:
    """microcosm#956: the build commit is provenance, never identity.

    A checkpoint written at one commit serves a later commit that stages the
    same frame, and the hit names the commit that wrote it. A frame that
    differs in one staged column misses, whatever the commit.
    """

    builder = _load_builder_module()
    monkeypatch.setattr(builder, "US_SCHEMA", small_frame.schema)
    target = TargetSpec(
        name="mock.measure",
        entity="household",
        measure="household_id",
        value=1.0,
        source="Mock source",
    )
    materialized: list[str] = []

    def fake_materialize(base_frame, target_specs, **kwargs):
        materialized.append(builder._staged_frame_sha256(base_frame))
        return (
            base_frame,
            _checkpoint_rows(base_frame),
            TargetRegistry(target_specs, country="us"),
            {"declared_targets": len(target_specs)},
        )

    monkeypatch.setattr(builder, "_materialize_target_frame_and_rows", fake_materialize)

    def identity_for(frame: Frame) -> dict[str, object]:
        return builder._target_frame_checkpoint_identity(
            base_dataset_sha256="base-sha",
            policyengine_us_version="1.2.3",
            seed=0,
            target_period=builder.PERIOD,
            target_registry_version="registry-sha",
            weeks_unemployed_source_sha256="weeks-source-sha",
            congressional_district_vintage_crosswalk_sha256=None,
            ssi_take_up_assignment_sha256="ssi-flags-sha",
            selection_identities_sha256=None,
            staged_frame_sha256=builder._staged_frame_sha256(frame),
        )

    def load(frame: Frame, commit: str) -> dict[str, object]:
        _, _, _, compilation = builder._load_or_materialize_target_frame(
            frame,
            (target,),
            target_frame_checkpoint_path=path,
            target_frame_checkpoint_identity=identity_for(frame),
            target_frame_checkpoint_build_commit=commit,
        )
        return compilation["target_frame_checkpoint"]

    # The identity takes no commit, so no commit can move it.
    parameters = inspect.signature(builder._target_frame_checkpoint_identity)
    assert not [name for name in parameters.parameters if "commit" in name]
    identity = identity_for(small_frame)
    assert not [key for key in identity if "commit" in key]
    path = tmp_path / "target_frame_checkpoint.h5"
    writer_commit = "a" * 40
    reader_commit = "b" * 40

    written = load(small_frame, writer_commit)
    assert written["status"] == "miss_written"
    assert written["source_build_commit"] == writer_commit
    assert written["staged_frame_sha256"] == identity["staged_frame_sha256"]
    with h5py.File(path, "r") as h5:
        assert str(h5.attrs["build_commit"]) == writer_commit
        assert json.loads(str(h5.attrs["identity_json"])) == identity

    rebuilt = _restaged_frame(small_frame)
    hit = load(rebuilt, reader_commit)
    assert hit["status"] == "hit"
    assert hit["source_build_commit"] == writer_commit
    assert hit["identity_sha256"] == written["identity_sha256"]
    assert hit["staged_frame_sha256"] == written["staged_frame_sha256"]
    assert len(materialized) == 1

    person = small_frame.table("person").copy()
    person.loc[0, "income"] = 101.0
    restaged = _restaged_frame(small_frame, person=person)
    missed = load(restaged, writer_commit)
    assert missed["status"] == "miss_written"
    assert missed["identity_sha256"] != written["identity_sha256"]
    assert len(materialized) == 2
    assert materialized[-1] == missed["staged_frame_sha256"]

    with pytest.raises(ValueError, match="build_commit is required"):
        builder._load_or_materialize_target_frame(
            small_frame,
            (target,),
            target_frame_checkpoint_path=path,
            target_frame_checkpoint_identity=identity,
        )


def test_reform_vector_cache_tightens_with_staged_frame_via_materializer_identity(
    small_frame,
) -> None:
    """microcosm#956 leaves the reform-vector keys alone: they still bind the
    materializer identity digest, which now moves with the staged frame, and
    they still exclude the raw build commit (#217/#557)."""

    builder = _load_builder_module()
    keys = builder.REFORM_VECTOR_CACHE_CONTEXT_KEYS
    assert "target_frame_materializer_identity_sha256" in keys
    assert "staged_frame_sha256" not in keys
    assert "build_commit" not in keys
    person = small_frame.table("person").copy()
    person.loc[0, "income"] = 101.0
    restaged = _restaged_frame(small_frame, person=person)
    reform_spec = SimpleNamespace(
        measure="jct_mock_tax_expenditure",
        neutralized_variable="mock_credit",
    )

    def cache_digest(frame: Frame, commit: str) -> tuple[str, str]:
        materializer_identity = builder._target_frame_checkpoint_digest(
            builder._target_frame_checkpoint_identity(
                base_dataset_sha256="base-sha",
                policyengine_us_version="1.2.3",
                seed=0,
                target_period=builder.PERIOD,
                target_registry_version="registry-sha",
                weeks_unemployed_source_sha256="weeks-source-sha",
                congressional_district_vintage_crosswalk_sha256=None,
                ssi_take_up_assignment_sha256="ssi-flags-sha",
                selection_identities_sha256=None,
                staged_frame_sha256=builder._staged_frame_sha256(frame),
            )
        )
        cache_identity = builder._target_materialization_cache_identity(
            context={
                "base_dataset_sha256": "base-sha",
                "build_commit": commit,
                "target_frame_materializer_identity_sha256": materializer_identity,
            },
            reform_spec=reform_spec,
            n_households=2,
        )
        assert (
            cache_identity["context"]["target_frame_materializer_identity_sha256"]
            == materializer_identity
        )
        assert "build_commit" not in cache_identity["context"]
        return (
            materializer_identity,
            builder._target_materialization_cache_digest(cache_identity),
        )

    baseline = cache_digest(small_frame, "a" * 40)
    assert cache_digest(small_frame, "b" * 40) == baseline
    changed = cache_digest(restaged, "a" * 40)
    assert changed[0] != baseline[0]
    assert changed[1] != baseline[1]


def test_runtime_versions_use_local_workspace_package_version(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    package = tmp_path / "packages" / "microcosm-data"
    package.mkdir(parents=True)
    (package / "pyproject.toml").write_text(
        '[project]\nname = "microcosm-data"\nversion = "0.1.0"\n'
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        builder.importlib.metadata,
        "version",
        lambda name: (_ for _ in ()).throw(
            builder.importlib.metadata.PackageNotFoundError(name)
        ),
    )

    versions = builder._runtime_versions()

    assert versions["microcosm-data"] == "0.1.0"


def test_reviewed_exclusions_do_not_report_active_cd_sources() -> None:
    builder = _load_builder_module()
    acs_cd_alias, soi_cd_alias = builder.CONGRESSIONAL_DISTRICT_SOURCE_ALIASES
    assert acs_cd_alias == "census-acs-s0101-congressional-district-age-2024"

    reviewed = builder._reviewed_exclusions(
        builder.DIRECT_ACTIVE_ALIASES + (acs_cd_alias, soi_cd_alias)
    )

    assert acs_cd_alias not in reviewed
    assert soi_cd_alias not in reviewed
    assert "census-acs-s0101-national-age-2024" in reviewed
    assert "census-acs-s0101-state-age-2024" in reviewed


def test_cd_vintage_support_provenance_requires_matching_h5_attrs(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    h5_path = tmp_path / "support.h5"
    h5_path.write_text("")

    metadata = {"sha256": "crosswalk-sha"}
    monkeypatch.setattr(
        builder,
        "_read_cd_vintage_support_provenance",
        lambda path: {},
    )

    with pytest.raises(ValueError, match="crosswalk provenance mismatch"):
        builder._assert_cd_vintage_support_matches(h5_path, metadata)


def test_cd_vintage_support_provenance_reads_fixed_household_frame(
    monkeypatch,
    tmp_path,
) -> None:
    pytest.importorskip("tables")
    builder = _load_builder_module()
    h5_path = tmp_path / "support.h5"
    metadata = {"sha256": "crosswalk-sha"}

    with pd.HDFStore(h5_path, mode="w") as store:
        store.put(
            "household",
            pd.DataFrame({"congressional_district_geoid": [0, 101, 101, 202]}),
            format="fixed",
        )
        assert store.get_storer("household").is_table is False
        attrs = store.get_node("/")._v_attrs
        attrs[builder.CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR] = (
            "crosswalk-sha"
        )
        attrs[builder.CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR] = (
            builder.CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
        )

    original_hdf_store = builder.pd.HDFStore
    opened_paths: list[Path] = []

    def tracked_hdf_store(path, *args, **kwargs):
        opened_paths.append(Path(path))
        return original_hdf_store(path, *args, **kwargs)

    monkeypatch.setattr(builder.pd, "HDFStore", tracked_hdf_store)
    provenance = builder._read_cd_vintage_support_provenance(h5_path)

    assert opened_paths == [h5_path]
    assert provenance == {
        builder.CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR: ("crosswalk-sha"),
        builder.CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR: (
            builder.CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
        ),
        "household_congressional_district_geoid": {
            "exists": True,
            "table": "household",
            "column": "congressional_district_geoid",
            "rows": 4,
            "positive_unique_count": 2,
        },
    }
    builder._assert_cd_vintage_support_matches(h5_path, metadata)
    assert opened_paths == [h5_path, h5_path]


def test_cd_vintage_support_provenance_rejects_missing_cd_lookup(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    h5_path = tmp_path / "support.h5"
    h5_path.write_text("")
    metadata = {"sha256": "crosswalk-sha"}
    monkeypatch.setattr(
        builder,
        "_read_cd_vintage_support_provenance",
        lambda path: {
            builder.CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR: (
                "crosswalk-sha"
            ),
            builder.CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR: (
                builder.CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
            ),
            "household_congressional_district_geoid": {"exists": False},
        },
    )

    with pytest.raises(ValueError, match="missing household congressional"):
        builder._assert_cd_vintage_support_matches(h5_path, metadata)


def test_cd_vintage_support_provenance_counts_only_positive_numeric_lookup() -> None:
    builder = _load_builder_module()

    assert (
        builder._positive_numeric_unique_count(
            np.asarray(["", "0", "0000", "not-a-geoid"])
        )
        == 0
    )
    assert (
        builder._positive_numeric_unique_count(np.asarray(["0101", "0101", "0200"]))
        == 2
    )


def test_cd_vintage_support_provenance_names_us_extra_when_pytables_missing(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    h5_path = tmp_path / "support.h5"
    h5_path.write_text("")

    def missing_hdf_store(*args, **kwargs):
        raise ImportError("Missing optional dependency 'tables'.")

    monkeypatch.setattr(builder.pd, "HDFStore", missing_hdf_store)

    with pytest.raises(RuntimeError) as excinfo:
        builder._read_cd_vintage_support_provenance(h5_path)

    message = str(excinfo.value)
    assert "--extra us" in message
    assert "before calibration or donor imputation" in message


def _passing_critical_diagnostics(builder) -> tuple[SimpleNamespace, ...]:
    def diagnostic(name, target, final_estimate):
        return SimpleNamespace(
            name=f"{name}@{builder.PERIOD}",
            target=target,
            initial_estimate=target,
            final_estimate=final_estimate,
            relative_error=(final_estimate - target) / target,
        )

    return (
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount",
            2_105_345_646_000.0,
            2_067_762_165_736.424,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_returns",
            113_562_590.0,
            105_437_267.69738781,
        ),
        diagnostic(
            "ssa_supplement.cy2024.oasdi_ssi_payments."
            "social_security_benefits.payment_amount",
            1_471_195_000_000.0,
            1_541_540_768_722.367,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.ctc_amount",
            82_863_353_000.0,
            88_000_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.ctc_claims",
            38_068_980.0,
            40_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.actc_amount",
            33_857_960_000.0,
            35_300_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.actc_claims",
            17_691_400.0,
            17_100_000.0,
        ),
        diagnostic(
            "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
            "earned_income_credit.total_earned_income_credit_amount",
            69_041_649_000.0,
            70_000_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
            "earned_income_credit.total_earned_income_credit_returns",
            23_837_149.0,
            23_800_000.0,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount",
            53_910_190_000.0,
            58_000_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns",
            7_841_370.0,
            8_200_000.0,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.taxable_social_security_amount",
            455_904_900_000.0,
            490_000_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.taxable_social_security_returns",
            24_475_100.0,
            26_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.itemized_deductions_amount",
            1_000_000_000_000.0,
            1_020_000_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "total_itemized_deductions_amount",
            1_000_000_000_000.0,
            1_020_000_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.limited_state_local_taxes_amount",
            120_000_000_000.0,
            121_000_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "limited_state_local_taxes_amount",
            120_000_000_000.0,
            121_000_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2022.historic_table_2.us.all.medical_dental_expense_amount",
            80_000_000_000.0,
            79_000_000_000.0,
        ),
        # microcosm#511: the Table 2.1 mortgage rows are registered critical
        # (certified O-1 shipped the amount row at +29.5% with no gate).
        diagnostic(
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "home_mortgage_interest_amount",
            186_310_104_604.0,
            199_110_000_000.0,
        ),
        diagnostic(
            "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
            "home_mortgage_interest_returns",
            11_644_348.0,
            11_929_445.0,
        ),
        # The SOI Table 1.4 national dollar blanket (microcosm#462) needs at
        # least one Table 1.4 amount row on the surface, within tolerance.
        diagnostic(
            "irs_soi.ty2023.table_1_4.all.wages_salaries_amount",
            10_773_360_188_645.0,
            10_774_383_029_502.0,
        ),
    )


def _critical_surface(builder, *rows) -> tuple[SimpleNamespace, ...]:
    replacement_names = {row.name for row in rows}
    return tuple(
        diagnostic
        for diagnostic in _passing_critical_diagnostics(builder)
        if diagnostic.name not in replacement_names
    ) + tuple(rows)


def _critical_contract_failures(
    builder,
    diagnostics,
    *,
    specs: tuple[TargetSpec, ...] = (),
    incumbent: dict[str, dict[str, float]] | None = None,
) -> tuple[list[str], list[str]]:
    from microcosm.data.contract import _check_us_critical_target_fit

    incumbent = incumbent or {}
    registry = TargetRegistry(specs, country="us")
    specs_by_name = {builder._target_row_name(spec): spec for spec in registry.specs}
    result = SimpleNamespace(
        skipped=(),
        diagnostics=tuple(diagnostics),
        problem=SimpleNamespace(
            names=tuple(specs_by_name),
            targets=tuple(spec.to_target() for spec in registry.specs),
        ),
        initial_loss=10.0,
        final_loss=5.0,
    )
    builder_failures = builder._release_gate_failures(
        result,
        {"dropped_target_names": []},
        target_registry=registry,
        incumbent_diagnostics=incumbent,
    )
    publisher_rows = []
    for diagnostic in diagnostics:
        spec = specs_by_name.get(diagnostic.name)
        publisher_rows.append(
            {
                "name": diagnostic.name,
                "target": diagnostic.target,
                "final_estimate": diagnostic.final_estimate,
                "relative_error": diagnostic.relative_error,
                "metadata": dict(spec.metadata) if spec is not None else {},
                "registry": {
                    "family": spec.family if spec is not None else "",
                },
            }
        )
    publisher_failures: list[str] = []
    _check_us_critical_target_fit(
        {
            "targets": publisher_rows,
            "build": {
                "incumbent_diagnostics": {
                    "critical_targets": incumbent,
                }
            },
        },
        publisher_failures,
    )
    return builder_failures, publisher_failures


def _assert_table_requirement_matches_shared(builder_requirement, shared) -> None:
    assert builder_requirement.max_abs_relative_error == (shared.max_abs_relative_error)
    assert builder_requirement.accepted_names == shared.names
    assert builder_requirement.accepted_name_prefixes == ()
    assert builder_requirement.accepted_name_substrings == shared.name_substrings
    assert builder_requirement.accepted_name_suffixes == shared.name_suffixes
    assert builder_requirement.rejected_names == shared.excluded_names


def test_soi_component_amounts_use_source_specific_signs() -> None:
    builder = _load_builder_module()

    assert np.array_equal(
        builder._signed_component(np.array([-5.0, 0.0, 7.0]), "capital_gains_gross"),
        np.array([0.0, 0.0, 7.0]),
    )
    assert np.array_equal(
        builder._signed_component(np.array([-5.0, 0.0, 7.0]), "capital_gains_losses"),
        np.array([0.0, 0.0, 7.0]),
    )
    assert np.array_equal(
        builder._signed_component(np.array([-5.0, 0.0, 7.0]), "business_net_losses"),
        np.array([5.0, -0.0, -0.0]),
    )
    # The Table 1.4 "net income" leg is a positive part like every other
    # income leg; the signed Historic Table 2 column has its own concept
    # (microcosm#1228).
    assert np.array_equal(
        builder._signed_component(
            np.array([-5.0, 0.0, 7.0]), "rent_and_royalty_net_income"
        ),
        np.array([0.0, 0.0, 7.0]),
    )
    for concept in (
        "business_net_income_less_loss",
        "partnership_and_s_corp_net_income_less_loss",
        "rent_and_royalty_net_income_less_loss",
    ):
        assert np.array_equal(
            builder._signed_component(np.array([-5.0, 0.0, 7.0]), concept),
            np.array([-5.0, 0.0, 7.0]),
        )
    assert np.array_equal(
        builder._signed_component(np.array([-5.0, 7.0]), "adjusted_gross_income"),
        np.array([-5.0, 7.0]),
    )
    # microcosm#1258: Table 1.4's entity legs, net income as the positive part
    # and net loss as the negative-part magnitude of each entity's own leaf.
    for income, loss in (
        ("partnership_income", "partnership_losses"),
        ("s_corp_income", "s_corp_losses"),
    ):
        assert np.array_equal(
            builder._signed_component(np.array([-5.0, 0.0, 7.0]), income),
            np.array([0.0, 0.0, 7.0]),
        )
        assert np.array_equal(
            builder._signed_component(np.array([-5.0, 0.0, 7.0]), loss),
            np.array([5.0, -0.0, -0.0]),
        )


def test_table_1_4_entity_legs_partition_each_signed_leaf() -> None:
    """Invariant (microcosm#1258): each entity's legs partition its leaf.

    For every tax-unit vector of a signed entity leaf, the net-income leg less
    the net-loss leg is the leaf itself, both legs are nonnegative, no unit
    sits in both, and the two return-count indicators partition the units
    with a nonzero amount. Hypothesis is a workspace dependency; the wheels
    job installs no test extras, so it skips there.
    """

    pytest.importorskip("hypothesis")
    from hypothesis import given, settings
    from hypothesis import strategies as st

    builder = _load_builder_module()

    @settings(max_examples=300, deadline=None)
    @given(
        st.lists(
            st.one_of(
                st.just(0.0),
                st.floats(-1e10, 1e10, allow_nan=False, allow_infinity=False),
            ),
            min_size=1,
            max_size=60,
        )
    )
    def check(values: list[float]) -> None:
        leaf = np.asarray(values, dtype=np.float64)
        for income, loss in (
            ("partnership_income", "partnership_losses"),
            ("s_corp_income", "s_corp_losses"),
        ):
            income_leg = builder._signed_component(leaf, income)
            loss_leg = builder._signed_component(leaf, loss)
            assert (income_leg >= 0.0).all() and (loss_leg >= 0.0).all()
            assert not ((income_leg > 0.0) & (loss_leg > 0.0)).any()
            np.testing.assert_array_equal(income_leg - loss_leg, leaf)
            income_returns = builder._soi_component_row(leaf, income, indicator=True)
            loss_returns = builder._soi_component_row(leaf, loss, indicator=True)
            np.testing.assert_array_equal(
                income_returns + loss_returns, (leaf != 0.0).astype(np.float64)
            )

    check()


def test_net_income_less_loss_concepts_are_the_registered_signed_set() -> None:
    """The materializer keeps the sign for exactly the registered concepts,
    and each of them reads one model column from the SOI variable map."""
    builder = _load_builder_module()

    assert builder.SOI_NET_INCOME_LESS_LOSS_VARIABLES == {
        "business_net_income_less_loss",
        "partnership_and_s_corp_net_income_less_loss",
        "rent_and_royalty_net_income_less_loss",
    }
    assert {
        concept: builder.SOI_VARIABLE_MAP[concept]
        for concept in builder.SOI_NET_INCOME_LESS_LOSS_VARIABLES
    } == {
        # Schedule 1 line 3 is every Schedule C, SSTB or not.
        "business_net_income_less_loss": "total_self_employment_income",
        "partnership_and_s_corp_net_income_less_loss": (
            "tax_unit_partnership_s_corp_income"
        ),
        # Schedule E line 26 leaves out Form 4835 farm rental (line 40).
        "rent_and_royalty_net_income_less_loss": "rental_income",
    }
    values = np.array([-3.0, 0.0, 2.0])
    signed = {
        concept
        for concept in builder.SOI_VARIABLE_MAP
        if (builder._signed_component(values, concept) < 0).any()
    }
    assert signed == {
        "adjusted_gross_income",
        *builder.SOI_NET_INCOME_LESS_LOSS_VARIABLES,
    }


def test_export_target_audit_is_opt_in(monkeypatch) -> None:
    builder = _load_builder_module()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
        ],
    )
    args = builder._parse_args()
    assert not args.audit_export_targets

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--audit-export-targets",
        ],
    )
    args = builder._parse_args()
    assert args.audit_export_targets


def test_sipp_tip_donor_override_parses(monkeypatch) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--sipp-tip-donor",
            "pu2023_slim.csv",
        ],
    )

    args = builder._parse_args()

    assert args.sipp_tip_donor == Path("pu2023_slim.csv")


def test_weeks_unemployed_source_override_parses(monkeypatch) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--asec-2023-weeks-unemployed-source",
            "asecpub23csv.zip",
        ],
    )

    args = builder._parse_args()

    assert args.asec_2023_weeks_unemployed_source == Path("asecpub23csv.zip")


def _exact_k_builder_argv(k: str, *, seed: int | None = 17) -> list[str]:
    argv = [
        "--pool-manifest",
        "pool.manifest.json",
        "--pool-manifest-sha256",
        "a" * 64,
        "--pool-release-id",
        "fixture-publication",
        "--exact-k",
        k,
        "--exact-k-pi-hi",
        "0.95",
        "--ledger-facts",
        "facts",
        "--ledger-facts-sha256",
        "b" * 64,
        "--ledger-manifest-sha256",
        "c" * 64,
        "--incumbent-diagnostics",
        "incumbent.json",
        "--incumbent-diagnostics-sha256",
        "d" * 64,
        "--frozen-target-names-sha256",
        "e" * 64,
        "--frozen-target-values-sha256",
        "f" * 64,
        "--out",
        "out",
        "--release-id",
        "populace-us-2024-k20000-fixture",
        "--no-staging",
    ]
    if seed is not None:
        argv.extend(("--seed", str(seed)))
    return argv


def test_builder_exact_k_parser_enforces_charter_and_explicit_seed(capsys) -> None:
    builder = _load_builder_module()

    with pytest.raises(SystemExit):
        builder._parse_args(_exact_k_builder_argv("57241"))
    assert "ExactKCharterError" in capsys.readouterr().err

    with pytest.raises(SystemExit):
        builder._parse_args(_exact_k_builder_argv("20000", seed=None))
    assert "ExactKExplicitSeedError" in capsys.readouterr().err

    parsed = builder._parse_args(_exact_k_builder_argv("N"))
    assert parsed.exact_k == "N"
    assert parsed.seed == 17
    assert parsed.no_staging is True


def test_builder_exact_k_parser_takes_the_recorded_target_name_and_value_hashes(
    capsys,
) -> None:
    builder = _load_builder_module()

    try:
        parsed = builder._parse_args(_exact_k_builder_argv("20000"))
    except SystemExit:
        pytest.fail(
            "the parser refused the recorded target name and value hashes: "
            f"{capsys.readouterr().err}"
        )

    assert parsed.frozen_target_names_sha256 == "e" * 64
    assert parsed.frozen_target_values_sha256 == "f" * 64


@pytest.mark.parametrize(
    ("flag", "replacement"),
    (
        ("--frozen-target-names-sha256", None),
        ("--frozen-target-values-sha256", None),
        ("--frozen-target-names-sha256", "E" * 64),
        ("--frozen-target-values-sha256", "f" * 63),
    ),
)
def test_builder_exact_k_parser_refuses_a_missing_or_malformed_target_hash(
    capsys, flag: str, replacement: str | None
) -> None:
    builder = _load_builder_module()
    argv = _exact_k_builder_argv("20000")
    flag_position = argv.index(flag)
    if replacement is None:
        del argv[flag_position : flag_position + 2]
    else:
        argv[flag_position + 1] = replacement

    with pytest.raises(SystemExit):
        builder._parse_args(argv)

    assert (
        f"{flag} must be exactly 64 lowercase hexadecimal characters"
        in capsys.readouterr().err
    )


def test_scf_education_debt_stage_is_opt_in_and_follows_auto_loans() -> None:
    """microcosm#1073: the 2025 SCF stage runs only when asked, after auto loans.

    The pinned engine does not define the four federal student loan inputs
    yet, so a default release must not fetch the 2025 SCF or carry them.
    """

    builder = _load_builder_module()
    base_argv = ["--ledger-facts", "facts.jsonl", "--out", "release"]
    parsed = builder._parse_args(base_argv)
    assert parsed.scf_education_debt is False
    assert parsed.scf_2025_summary_extract is None
    assert parsed.scf_2025_full_extract is None

    parsed = builder._parse_args(
        [
            *base_argv,
            "--scf-education-debt",
            "--scf-2025-summary-extract",
            "rscfp2025.dta",
            "--scf-2025-full-extract",
            "p25i6.dta",
        ]
    )
    assert parsed.scf_education_debt is True
    assert parsed.scf_2025_summary_extract == Path("rscfp2025.dta")
    assert parsed.scf_2025_full_extract == Path("p25i6.dta")

    source = inspect.getsource(builder._main)
    gate = source.index("if args.scf_education_debt:")
    assert source.index("with_us_scf_auto_loan_inputs(") < gate
    assert gate < source.index("_with_scf_education_debt_stage(")
    assert source.index("join_acs_release_predictors(") < gate


def test_scf_education_debt_stage_runs_its_gate_and_writes_its_fit(
    tmp_path, monkeypatch
) -> None:
    builder = _load_builder_module()
    calls: list[str] = []
    frame = object()

    monkeypatch.setattr(
        builder,
        "load_scf_2025_education_debt_donor",
        lambda summary, full: calls.append(f"load:{summary}:{full}") or "donor",
    )

    def fake_with_inputs(base_frame, *, seed, time_period, scf_education_debt_donor):
        assert base_frame is frame
        assert scf_education_debt_donor == "donor"
        calls.append(f"impute:{seed}:{time_period}")
        return base_frame

    monkeypatch.setattr(builder, "with_us_scf_education_debt_inputs", fake_with_inputs)
    monkeypatch.setattr(
        builder,
        "us_scf_education_debt_signal_gate",
        lambda base_frame, **_thresholds: builder.GateResult(
            name="scf_education_debt_signal", passed=True
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_scf_education_debt_fit_table",
        lambda base_frame: {"households": {"share_with_federal_education_debt": 0.2}},
    )
    args = SimpleNamespace(
        seed=7,
        scf_2025_summary_extract=Path("rscfp2025.dta"),
        scf_2025_full_extract=Path("p25i6.dta"),
    )
    fit_path = tmp_path / "release" / "us_scf_education_debt_fit.json"
    with armed_national_gate_battery(
        builder, tmp_path / "out", at_phase="assembled", scf_education_debt=True
    ):
        staged = builder._with_scf_education_debt_stage(
            frame, args=args, telemetry=None, fit_path=fit_path
        )
    assert staged is frame
    assert calls == [
        f"load:{Path('rscfp2025.dta')}:{Path('p25i6.dta')}",
        f"impute:7:{builder.PERIOD}",
    ]
    payload = json.loads(fit_path.read_text(encoding="utf-8"))
    assert payload["weights"] == "pre_calibration_household_weights"
    assert payload["fit"]["households"]["share_with_federal_education_debt"] == 0.2

    monkeypatch.setattr(
        builder,
        "us_scf_education_debt_signal_gate",
        lambda base_frame, **_thresholds: builder.GateResult(
            name="scf_education_debt_signal",
            passed=False,
            failures=("constant column",),
        ),
    )
    # The gate battery stops the build at the stage's entry.
    with (
        armed_national_gate_battery(
            builder, tmp_path / "out", at_phase="assembled", scf_education_debt=True
        ),
        pytest.raises(
            RuntimeError,
            match=re.escape("[us_national_scf_education_debt] constant column"),
        ),
    ):
        builder._with_scf_education_debt_stage(
            frame, args=args, telemetry=None, fit_path=None
        )


def test_scf_education_debt_fit_is_written_at_calibrated_weights_before_scoring(
    tmp_path, monkeypatch
) -> None:
    """microcosm#1074: a --scf-education-debt build tabulates the stage's fit
    on the frame it exports, at the weights it ships, before any scoring."""
    import ast

    builder = _load_builder_module()
    frame = object()
    seen: list[object] = []
    fit = {"households": {"share_with_federal_education_debt": 0.3}}
    monkeypatch.setattr(
        builder,
        "us_scf_education_debt_fit_table",
        lambda base_frame: seen.append(base_frame) or fit,
    )
    name = builder.US_SCF_EDUCATION_DEBT_CALIBRATED_FIT_FILENAME
    path = tmp_path / "release" / name
    builder._write_us_scf_education_debt_fit(
        path, frame, weights="calibrated_household_weights"
    )
    assert seen == [frame]
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "schema_version": 1,
        "weights": "calibrated_household_weights",
        "fit": fit,
    }
    assert name != builder.US_SCF_EDUCATION_DEBT_FIT_FILENAME

    # The write is a statement of _main's own body, under the flag alone,
    # after the export frame takes the calibrated weights and before the
    # post-export scoring plan. The syntax tree tells a call from a comment.
    tree = ast.parse(Path(builder.__file__).read_text(encoding="utf-8"))
    main = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    )

    def calls(node: ast.AST, function: str) -> list[ast.Call]:
        return [
            call
            for call in ast.walk(node)
            if isinstance(call, ast.Call) and getattr(call.func, "id", "") == function
        ]

    def position(predicate) -> int:
        (index,) = [i for i, stmt in enumerate(main.body) if predicate(stmt)]
        return index

    write = position(lambda stmt: calls(stmt, "_write_us_scf_education_debt_fit"))
    statement = main.body[write]
    assert isinstance(statement, ast.If)
    assert ast.unparse(statement.test) == "args.scf_education_debt"
    (call,) = calls(statement, "_write_us_scf_education_debt_fit")
    assert [ast.unparse(arg) for arg in call.args] == [
        "release_dir / US_SCF_EDUCATION_DEBT_CALIBRATED_FIT_FILENAME",
        "export_frame",
    ]
    assert {kw.arg: ast.unparse(kw.value) for kw in call.keywords} == {
        "weights": "'calibrated_household_weights'"
    }
    export = position(
        lambda stmt: (
            calls(stmt, "_with_calibrated_weights")
            and calls(stmt, "_with_l0_refit_weights")
        )
    )
    scoring = position(lambda stmt: calls(stmt, "_record_post_export_scoring_plan"))
    # test_us_post_export_scoring executes the export and cleanup statements
    # on their own, without args, so the write follows the ladder cleanup.
    cleanup = position(
        lambda stmt: (
            isinstance(stmt, ast.If)
            and ast.unparse(stmt.test)
            == "isinstance(ladder_outcome, ExactKLadderCalibration)"
        )
    )
    assert export < cleanup < write < scoring


def test_builder_gate_failed_base_pool_override_is_explicit(capsys) -> None:
    builder = _load_builder_module()

    base_argv = [
        "--base-h5",
        "pool.h5",
        "--ledger-facts",
        "facts.jsonl",
        "--out",
        "release",
        "--no-staging",
    ]
    parsed = builder._parse_args(base_argv)
    assert parsed.allow_gate_failed_base_pool is False

    parsed = builder._parse_args([*base_argv, "--allow-gate-failed-base-pool"])
    assert parsed.allow_gate_failed_base_pool is True

    with pytest.raises(SystemExit):
        builder._parse_args(
            [*_exact_k_builder_argv("20000"), "--allow-gate-failed-base-pool"]
        )
    assert "requires --base-h5" in capsys.readouterr().err


def test_builder_exact_k_stages_unless_opted_out() -> None:
    """Version 2 runs write no pointer file, so --exact-k needs no --no-staging."""
    builder = _load_builder_module()
    argv = _exact_k_builder_argv("20000")
    assert builder._parse_args(argv).no_staging is True
    argv.remove("--no-staging")

    try:
        parsed = builder._parse_args(argv)
    except SystemExit:
        pytest.fail("--exact-k still requires --no-staging")

    assert parsed.no_staging is False


def test_builder_pool_release_identity_is_manifest_authenticated() -> None:
    builder = _load_builder_module()

    assert (
        builder._assert_pool_release_identity(
            "fixture-publication",
            {"publication_run_id": "fixture-publication"},
        )
        == "fixture-publication"
    )
    with pytest.raises(
        ValueError,
        match="PoolReleaseIdentityMismatchError: configured pool release id",
    ):
        builder._assert_pool_release_identity(
            "invented-release",
            {"publication_run_id": "fixture-publication"},
        )
    assert "_assert_pool_release_id_value" in builder._main.__code__.co_names


def test_builder_rejects_replaced_authenticated_pool_h5_at_first_consumer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from microcosm.build.us_runtime.h5_io import (
        AuthenticatedPoolH5MismatchError,
    )

    builder = _load_builder_module()
    pool_h5 = tmp_path / "pool.h5"
    authenticated_bytes = b"a" * 32
    replacement_bytes = b"b" * 32
    pool_h5.write_bytes(authenticated_bytes)
    out = tmp_path / "out"
    argv = _exact_k_builder_argv("20000")
    argv[argv.index("out")] = str(out)

    monkeypatch.setattr(builder, "_git_dirty", lambda: False)
    monkeypatch.setattr(
        builder,
        "_refuse_certified_release_dir_reuse",
        lambda path: None,
    )
    monkeypatch.setattr(
        builder,
        "_load_verified_incumbent_diagnostics_payload",
        lambda path, *, expected_sha256: ({}, expected_sha256),
    )

    def fake_load_pool(path, *, expected_manifest_sha256):
        authenticated = builder.AuthenticatedPoolH5(
            path=pool_h5.resolve(),
            sha256=hashlib.sha256(authenticated_bytes).hexdigest(),
            size_bytes=len(authenticated_bytes),
            publication_run_id="fixture-publication",
            manifest_sha256=expected_manifest_sha256,
        )
        pool_h5.write_bytes(replacement_bytes)
        return (
            SimpleNamespace(),
            {"publication_run_id": "fixture-publication"},
            authenticated,
        )

    monkeypatch.setattr(
        builder,
        "load_simulation_ready_us_multispine_pool",
        fake_load_pool,
    )
    monkeypatch.setattr(
        builder,
        "_assert_pool_release_id_value",
        lambda *args: pytest.fail("pool identity ran after an H5 divergence"),
    )

    with pytest.raises(
        AuthenticatedPoolH5MismatchError,
        match="builder base dataset identity",
    ):
        builder.main(argv)

    assert not out.exists()


@pytest.mark.parametrize(
    (
        "allow_gate_failed",
        "status",
        "simulation_ready",
        "passed",
        "rejected",
    ),
    (
        (False, "simulation_ready", True, True, False),
        (True, "gate_failed", False, False, False),
        (True, "simulation_ready", True, True, True),
    ),
)
def test_builder_base_h5_pool_loader_receives_explicit_terminal_gate_policy(
    monkeypatch,
    tmp_path,
    allow_gate_failed,
    status,
    simulation_ready,
    passed,
    rejected,
) -> None:
    builder = _load_builder_module()
    pool_h5 = tmp_path / "pool.h5"
    pool_h5.write_bytes(b"authenticated pool")
    manifest_path = pool_h5.with_suffix(".manifest.json")
    gate_failures = [] if passed else ["fixture battery failure"]
    manifest = {
        "status": status,
        "simulation_ready": simulation_ready,
        "agreement_gate": {
            "passed": passed,
            "gates": {
                "us_by_origin_battery": {
                    "passed": passed,
                    "failures": gate_failures,
                }
            },
        },
        "agreement_diagnostics": {"sha256": "2" * 64},
    }
    authenticated = builder.AuthenticatedPoolH5(
        path=pool_h5.resolve(),
        sha256=hashlib.sha256(pool_h5.read_bytes()).hexdigest(),
        size_bytes=pool_h5.stat().st_size,
        publication_run_id="fixture-publication",
        manifest_sha256="a" * 64,
        manifest_payload_sha256=builder_h5_io._canonical_json_sha256(manifest),
    )
    frame = SimpleNamespace()
    monkeypatch.setattr(
        builder,
        "identify_us_multispine_pool_manifest",
        lambda path: manifest_path,
    )

    def selected(path, *, allow_terminal_gate_failure):
        assert path == manifest_path
        assert allow_terminal_gate_failure is allow_gate_failed
        return frame, manifest, authenticated

    monkeypatch.setattr(
        builder,
        "load_authenticated_us_multispine_pool_for_release",
        selected,
    )

    if rejected:
        with pytest.raises(ValueError, match="override is valid only"):
            builder._load_base_pool_if_identified(
                pool_h5,
                allow_gate_failed_base_pool=allow_gate_failed,
            )
        return

    loaded_frame, receipt, loaded_identity = builder._load_base_pool_if_identified(
        pool_h5,
        allow_gate_failed_base_pool=allow_gate_failed,
    )

    assert loaded_frame is frame
    assert loaded_identity is authenticated
    assert receipt["status"] == status
    assert receipt["allow_gate_failed_base_pool"] is allow_gate_failed
    assert receipt["agreement_gate_reference"]["failure_count"] == len(gate_failures)


def test_builder_refuses_actual_red_base_h5_pool_sidecar_without_opt_in(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    pool_h5 = tmp_path / "pool.h5"
    pool_h5.write_bytes(b"pool identity comes from its sibling manifest")
    manifest_path = pool_h5.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(
            {
                "artifact_kind": "populace_us_multispine_pool_manifest",
                "status": "gate_failed",
                "simulation_ready": False,
            }
        )
    )
    out = tmp_path / "out"
    monkeypatch.setattr(builder, "_git_dirty", lambda: False)
    monkeypatch.setattr(
        builder, "_refuse_certified_release_dir_reuse", lambda path: None
    )
    monkeypatch.setattr(
        builder,
        "_load_frame",
        lambda path: pytest.fail("red pool reached the generic H5 loader"),
    )

    with pytest.raises(ValueError, match="not simulation-ready"):
        builder.main(
            [
                "--base-h5",
                str(pool_h5),
                "--ledger-facts",
                str(tmp_path / "facts.jsonl"),
                "--out",
                str(out),
                "--release-id",
                "populace-us-2024-red-pool-fixture",
                "--no-staging",
            ]
        )

    assert not out.exists()


def test_builder_refuses_bare_stamped_pool_h5_before_generic_load(
    monkeypatch, tmp_path
) -> None:
    pytest.importorskip("tables", exc_type=ModuleNotFoundError)
    builder = _load_builder_module()
    base_h5 = tmp_path / "pool.h5"
    with pd.HDFStore(base_h5, mode="w") as store:
        store.put(
            "_populace_staging_metadata",
            pd.Series(
                [
                    json.dumps(
                        {
                            "artifact_kind": "populace_us_multispine_input_pool",
                            "household_weight_kind": "importance",
                            "publication_run_id": "fixture-publication",
                        }
                    )
                ]
            ),
            format="table",
        )
    out = tmp_path / "out"
    monkeypatch.setattr(builder, "_git_dirty", lambda: False)
    monkeypatch.setattr(
        builder, "_refuse_certified_release_dir_reuse", lambda path: None
    )
    monkeypatch.setattr(
        builder,
        "_load_frame",
        lambda path: pytest.fail("bare pool reached the generic H5 loader"),
    )

    with pytest.raises(ValueError, match="pool.manifest.json is not readable"):
        builder.main(
            [
                "--base-h5",
                str(base_h5),
                "--ledger-facts",
                str(tmp_path / "facts.jsonl"),
                "--out",
                str(out),
                "--release-id",
                "populace-us-2024-bare-pool-fixture",
                "--no-staging",
            ]
        )

    assert not out.exists()


def test_authenticated_pool_h5_consumers_use_one_returned_identity() -> None:
    import ast
    import inspect

    builder = _load_builder_module()
    source = Path(builder.__file__).read_text()
    tree = ast.parse(source)
    forbidden_base_hashes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_sha256"
        and node.args
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == "base_h5"
    ]
    assert forbidden_base_hashes == []
    assert "shutil.copy2(base_h5" not in source
    assert 'pool_h5.get("sha256")' not in source

    main_source = inspect.getsource(builder._main)
    diagnostics_source = inspect.getsource(
        builder._write_release_calibration_diagnostics
    )
    receipt_source = inspect.getsource(builder._exact_k_ladder_manifest_payload)
    main_tree = ast.parse(main_source)
    base_pool_assignments = [
        node
        for node in ast.walk(main_tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_load_base_pool_if_identified"
    ]
    assert len(base_pool_assignments) == 1
    assert [
        element.id
        for element in base_pool_assignments[0].targets[0].elts
        if isinstance(element, ast.Name)
    ] == ["pool_frame", "base_pool_receipt", "authenticated_pool_h5"]
    assert _recorded(builder, "base_pool") == "base_pool_receipt"
    base_pool_keyword = next(
        keyword
        for keyword in _manifest_call(builder).keywords
        if keyword.arg == "base_pool"
    )
    assert isinstance(base_pool_keyword.value, ast.Name)
    assert base_pool_keyword.value.id == "base_pool_receipt"
    assert 'base_pool_receipt = inputs["base_pool"]' in inspect.getsource(
        builder._certify_us_build
    )
    assert (
        "authenticated_pool_h5.verified_digest(\n"
        '            consumer="builder base dataset identity"'
    ) in main_source
    assert (
        "if pool_frame is None:\n        base_frame = _load_frame("
        "base_h5, expected_sha256=base_dataset_sha256)"
    ) in main_source
    assert "base_dataset_sha256=base_dataset_sha256" in main_source
    assert '"base_dataset_sha256": base_dataset_sha256' in diagnostics_source
    assert '"manifest_sha256": authenticated_pool_h5.manifest_sha256' in receipt_source
    assert '"pool_h5_sha256": authenticated_pool_h5.sha256' in receipt_source
    assert '"pool_h5_size_bytes": authenticated_pool_h5.size_bytes' in receipt_source
    assert 'pool_receipt["worker_execution_authentication"] = dict(' in receipt_source


def test_builder_reconciles_exact_k_count_before_any_release_write() -> None:
    import inspect

    builder = _load_builder_module()
    source = inspect.getsource(builder._main)
    count_gate = source.index("assert_exact_k_realized_count(ladder_outcome")

    # The build's last write is its record; the manifests are written only
    # from it, by certification (microcosm#1585 item 11, PR 4a).
    for later_write in (
        "_write_release_calibration_diagnostics(",
        "release_engine.write_dataset(",
        "_write_npz(",
        "_write_us_build_record(",
    ):
        assert count_gate < source.index(later_write)
    _manifest_call(builder)


@pytest.mark.parametrize(
    ("release", "promotion"),
    [
        (
            "microcosm-us-2024-national",
            "Promoting makes this build the current build of "
            "microcosm-us-2024-national, the US default dataset.",
        ),
        (
            "microcosm-us-2024-evidence",
            "Promoting makes this build the current build of "
            "microcosm-us-2024-evidence, which is never the US default; the "
            "release's current build takes the place of the latest-evidence.json "
            "pointer file.",
        ),
    ],
)
def test_cli_result_names_the_build_and_its_publication_commands(
    capsys,
    tmp_path: Path,
    release: str,
    promotion: str,
) -> None:
    """The result a run prints: the release, the build, where they are, and
    the commands that publish the build and then make it current
    (microcosm#1570). Nothing in it is the tagged publisher's command."""
    from microcosm.data.build_folder_manifests import publication_commands

    builder = _load_builder_module()
    release_dir = tmp_path / "releases" / release
    artifact_root = tmp_path / "artifacts"
    commands = publication_commands(
        release_dir, repo_id=builder.REPO_ID, artifact_root=artifact_root
    )

    returned = builder._print_build_result(
        build="populace-us-2024-fixture-build",
        release_dir=release_dir,
        artifact_root=artifact_root,
        publication=commands,
    )

    assert returned is None
    assert json.loads(capsys.readouterr().out) == {
        "release": release,
        "build": "populace-us-2024-fixture-build",
        "release_dir": str(release_dir),
        "artifact_root": str(artifact_root),
        "publish_command": commands["publish_command"],
        "promote_command": commands["promote_command"],
        "promotion": promotion,
    }
    assert builder.main.__annotations__["return"] in {None, "None"}


def _national_battery_gate(entry_id: str) -> str:
    """The gate the national gate battery's binding calls for ``entry_id``."""

    from microcosm.build.us_runtime.battery_bindings import us_gate_specs
    from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest

    (entry,) = [
        entry
        for entry in us_scoped_gate_manifest("us_national").gates
        if entry.id == entry_id
    ]
    (spec,) = [
        spec
        for spec in us_gate_specs("us_national")
        if spec.check == entry.parameters["check"]
    ]
    return spec.gate


def test_frozen_support_selection_is_followed_by_weeks_unemployed_regate() -> None:
    builder = _load_builder_module()
    source = Path(builder.__file__).read_text(encoding="utf-8")

    # The tail checks and the regate are gate battery sites (microcosm#1585
    # item 11): each evaluates its entry, whose binding calls the gate.
    assert _national_battery_gate("us_national_capital_gains_tail_presence") == (
        "tool:assert_puf_capital_gains_tail_survives_selection"
    )
    assert _national_battery_gate("us_national_capital_gains_tail_retention") == (
        "tool:assert_puf_capital_gains_tail_survives_selection"
    )
    assert _national_battery_gate("us_national_weeks_unemployed_post_selection") == (
        "tool:us_weeks_unemployed_signal_gate"
    )
    base_load = source.index(
        "base_frame = _load_frame(base_h5, expected_sha256=base_dataset_sha256)"
    )
    tail_presence = (
        re.compile(
            r"capital_gains_tail_presence = _national_tail_survival\(\s*"
            r'"us_national_capital_gains_tail_presence"'
        )
        .search(source, base_load)
        .start()
    )
    selection = source.index("base_frame, selection_report = select_frozen_support(")
    tail_retention = (
        re.compile(
            r'_national_tail_survival\(\s*"us_national_capital_gains_tail_retention"'
        )
        .search(source, selection)
        .start()
    )
    regate = (
        re.compile(
            r'_national_frame_gate\(\s*"us_national_weeks_unemployed_post_selection"'
        )
        .search(source, selection)
        .start()
    )
    mass_repair = source.index(
        "base_frame, base_population_repair = _with_base_population_mass_repair("
    )

    assert base_load < tail_presence < selection < tail_retention < regate < mass_repair


def test_sipp_person_file_read_covers_every_donor_table_column() -> None:
    builder = _load_builder_module()

    columns = builder._SIPP_2023_DONOR_SOURCE_COLUMNS

    assert len(columns) == len(set(columns))
    for donor_columns in (
        builder.SIPP_FINANCIAL_ASSET_SOURCE_COLUMNS,
        builder.SIPP_SSI_DISABILITY_SOURCE_COLUMNS,
        builder.SIPP_HEAD_START_SOURCE_COLUMNS,
        builder.SIPP_VEHICLE_SOURCE_COLUMNS,
        builder.SIPP_VOLUNTARY_FILING_SOURCE_COLUMNS,
        builder.SIPP_SNAP_FILL_PROPENSITY_SOURCE_COLUMNS,
    ):
        assert set(donor_columns) <= set(columns)


def test_sipp_vehicle_donor_override_parses(monkeypatch) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--sipp-vehicle-donor",
            "pu2023.csv",
        ],
    )

    args = builder._parse_args()

    assert args.sipp_vehicle_donor == Path("pu2023.csv")


def test_acs_release_archive_options_parse_as_one_pinned_pair() -> None:
    builder = _load_builder_module()
    args = builder._parse_args(
        [
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--acs-person-zip",
            "csv_pus.zip",
            "--acs-person-sha256",
            "a" * 64,
            "--acs-household-zip",
            "csv_hus.zip",
            "--acs-household-sha256",
            "b" * 64,
        ]
    )

    assert args.acs_person_zip == Path("csv_pus.zip")
    assert args.acs_person_sha256 == "a" * 64
    assert args.acs_household_zip == Path("csv_hus.zip")
    assert args.acs_household_sha256 == "b" * 64


@pytest.mark.parametrize(
    "extra",
    [
        ["--acs-person-zip", "csv_pus.zip"],
        [
            "--acs-person-zip",
            "csv_pus.zip",
            "--acs-person-sha256",
            "A" * 64,
            "--acs-household-zip",
            "csv_hus.zip",
            "--acs-household-sha256",
            "b" * 64,
        ],
    ],
)
def test_acs_release_archive_options_fail_closed(extra: list[str]) -> None:
    builder = _load_builder_module()
    with pytest.raises(SystemExit):
        builder._parse_args(
            [
                "--ledger-facts",
                "facts.jsonl",
                "--out",
                "release",
                *extra,
            ]
        )


def test_acs_predictor_join_precedes_all_six_archived_model_stages() -> None:
    import ast
    import inspect

    builder = _load_builder_module()
    source = inspect.getsource(builder._main)
    join_position = source.index("join_acs_release_predictors(")

    for stage in (
        "with_us_scf_wealth_inputs(",
        "with_us_ssi_disability_criteria(",
        "with_us_scf_auto_loan_inputs(",
        "with_us_sipp_vehicle_inputs(",
        "with_us_sipp_tip_inputs(",
        "with_us_org_wages_inputs(",
    ):
        assert join_position < source.index(stage)

    assert _recorded(builder, "acs_predictor_join") == "acs_predictor_join_receipt"
    receipt_keyword = next(
        keyword
        for keyword in _manifest_call(builder).keywords
        if keyword.arg == "acs_predictor_join"
    )
    assert isinstance(receipt_keyword.value, ast.Name)
    assert receipt_keyword.value.id == "acs_predictor_join_receipt"
    assert (
        'acs_predictor_join_receipt = inputs["acs_predictor_join"]'
        in inspect.getsource(builder._certify_us_build)
    )


def test_fiscal_target_exclusion_receipt_replays_the_compile_into_source_coverage() -> (
    None
):
    """The receipt sees the compile's facts, period and crosswalk, and ships.

    No _main test reaches the us_source_coverage.json write, so pin the wiring
    (microcosm#956): the receipt call must replay exactly the arguments the
    registry compile saw, and its result must land in the coverage payload
    before that payload is written.
    """

    import ast
    import inspect

    builder = _load_builder_module()
    tree = ast.parse(inspect.getsource(builder._main))
    # The build compiles and records the receipt; certification writes the
    # coverage payload from the record (microcosm#1585 item 11, PR 4a).
    certify_tree = ast.parse(inspect.getsource(builder._certify_us_build))
    calls = {
        name: [
            node
            for node in ast.walk(certify_tree if name.startswith("write_") else tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == name
        ]
        for name in (
            "compile_us_fiscal_target_registry",
            "us_fiscal_target_exclusion_receipt",
            "write_us_source_coverage_diagnostics",
        )
    }
    assert [len(found) for found in calls.values()] == [1, 1, 1]
    assert _recorded(builder, "fiscal_target_exclusion_receipt") == (
        "fiscal_target_exclusion_receipt"
    )
    assert (
        'fiscal_target_exclusion_receipt = source_coverage["fiscal_target_exclusion_receipt"]'
        in inspect.getsource(builder._certify_us_build)
    )
    compile_call = calls["compile_us_fiscal_target_registry"][0]
    receipt_call = calls["us_fiscal_target_exclusion_receipt"][0]
    assert ast.dump(receipt_call.args[0]) == ast.dump(compile_call.args[0])
    compile_keywords = {
        keyword.arg: ast.dump(keyword.value) for keyword in compile_call.keywords
    }
    # The receipt replays the compile's period, crosswalk and attainment
    # opt-in (microcosm#297), each passed the same expression.
    for keyword in receipt_call.keywords:
        assert keyword.arg in {
            "target_period",
            "congressional_district_vintage_crosswalk",
            "attainment_targets",
        }
        assert ast.dump(keyword.value) == compile_keywords[keyword.arg]
    assert {keyword.arg for keyword in receipt_call.keywords} == {
        "target_period",
        "congressional_district_vintage_crosswalk",
        "attainment_targets",
    }

    coverage_writes = [
        node
        for node in ast.walk(certify_tree)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Subscript)
        and isinstance(node.targets[0].value, ast.Name)
        and node.targets[0].value.id == "coverage"
        and isinstance(node.value, ast.Name)
        and node.value.id == "fiscal_target_exclusion_receipt"
    ]
    assert len(coverage_writes) == 1
    assert (
        coverage_writes[0].lineno
        < calls["write_us_source_coverage_diagnostics"][0].lineno
    )


def test_scf_full_extract_override_parses(monkeypatch) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--scf-full-extract",
            "p22i6.dta",
        ],
    )

    args = builder._parse_args()

    assert args.scf_full_extract == Path("p22i6.dta")


def test_org_wages_donor_override_parses(monkeypatch) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--org-wages-donor",
            "census_cps_org_2024_wages.csv.gz",
        ],
    )

    args = builder._parse_args()

    assert args.org_wages_donor == Path("census_cps_org_2024_wages.csv.gz")


def test_cd_targets_default_to_the_packaged_vintage_crosswalk(monkeypatch) -> None:
    builder = _load_builder_module()

    # Every target compilation with no explicit crosswalk falls back to the
    # packaged Census-built default.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
        ],
    )
    args = builder._parse_args()
    default_path = args.congressional_district_vintage_crosswalk
    assert default_path is not None
    assert (
        default_path == builder.default_congressional_district_vintage_crosswalk_path()
    )
    assert default_path.exists()

    # An explicit path still overrides the default.
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--congressional-district-vintage-crosswalk",
            "crosswalk.csv",
        ],
    )

    args = builder._parse_args()

    assert args.congressional_district_vintage_crosswalk == Path("crosswalk.csv")


def test_maximum_microsim_batch_size_defaults_and_overrides(monkeypatch) -> None:
    builder = _load_builder_module()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
        ],
    )
    args = builder._parse_args()
    assert (
        args.maximum_microsim_batch_size == builder.DEFAULT_MAXIMUM_MICROSIM_BATCH_SIZE
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--maximum-microsim-batch-size",
            "0",
        ],
    )
    args = builder._parse_args()
    assert args.maximum_microsim_batch_size == 0


def test_staging_repo_can_default_from_environment(monkeypatch) -> None:
    builder = _load_builder_module()
    monkeypatch.setenv("POPULACE_STAGING_REPO_ID", "policyengine/populace-us-canary")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
        ],
    )

    args = builder._parse_args()

    assert args.staging_repo_id == "policyengine/populace-us-canary"
    # Version 2 runs are always under runs/, so no prefix is read.
    assert not hasattr(args, "staging_prefix")


def test_empty_staging_environment_does_not_disable_staging(monkeypatch) -> None:
    builder = _load_builder_module()
    monkeypatch.setenv("POPULACE_STAGING_REPO_ID", "")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
        ],
    )

    args = builder._parse_args()

    assert args.staging_repo_id == builder.STAGING_REPO_ID


def test_env_default_treats_blank_as_unset_and_trims(monkeypatch) -> None:
    builder = _load_builder_module()

    monkeypatch.delenv("POPULACE_TEST_ENV_DEFAULT", raising=False)
    assert builder._env_default("POPULACE_TEST_ENV_DEFAULT", "fallback") == "fallback"

    monkeypatch.setenv("POPULACE_TEST_ENV_DEFAULT", "")
    assert builder._env_default("POPULACE_TEST_ENV_DEFAULT", "fallback") == "fallback"

    monkeypatch.setenv("POPULACE_TEST_ENV_DEFAULT", "   ")
    assert builder._env_default("POPULACE_TEST_ENV_DEFAULT", "fallback") == "fallback"

    monkeypatch.setenv("POPULACE_TEST_ENV_DEFAULT", " org/repo ")
    assert builder._env_default("POPULACE_TEST_ENV_DEFAULT", "fallback") == "org/repo"


def test_soi_indicator_rows_flag_component_items() -> None:
    """A return counts when its component is positive; a net-income-(less-loss)
    return counts when its signed total is nonzero (microcosm#1228)."""
    builder = _load_builder_module()

    assert np.array_equal(
        builder._soi_component_row(
            np.array([-5.0, 0.0, 7.0]),
            "capital_gains_gross",
            indicator=True,
        ),
        np.array([0.0, 0.0, 1.0]),
    )
    assert np.array_equal(
        builder._soi_component_row(
            np.array([-5.0, 0.0, 7.0]),
            "capital_gains_losses",
            indicator=True,
        ),
        np.array([0.0, 0.0, 1.0]),
    )
    assert np.array_equal(
        builder._soi_component_row(
            np.array([-5.0, 0.0, 7.0]),
            "business_net_losses",
            indicator=True,
        ),
        np.array([1.0, 0.0, 0.0]),
    )
    # A "net income (less loss)" count is every return with an entry on the
    # line, net income or net loss (microcosm#1228).
    for concept in (
        "business_net_income_less_loss",
        "partnership_and_s_corp_net_income_less_loss",
        "rent_and_royalty_net_income_less_loss",
    ):
        assert np.array_equal(
            builder._soi_component_row(
                np.array([-5.0, 0.0, 7.0]), concept, indicator=True
            ),
            np.array([1.0, 0.0, 1.0]),
        )
        assert np.array_equal(
            builder._soi_component_row(
                np.array([-5.0, 0.0, 7.0]), concept, indicator=False
            ),
            np.array([-5.0, 0.0, 7.0]),
        )


# Each signed column's (net income, net loss) legs: Table 1.4's split of the
# line Historic Table 2 publishes as one "net income (less loss)" column.
_NET_INCOME_LESS_LOSS_LEGS = {
    "business_net_income_less_loss": ("business_net_profits", "business_net_losses"),
    "partnership_and_s_corp_net_income_less_loss": (
        "partnership_and_s_corp_income",
        "partnership_and_s_corp_losses",
    ),
    "rent_and_royalty_net_income_less_loss": (
        "rent_and_royalty_net_income",
        "rent_and_royalty_net_losses",
    ),
}


@functools.cache
def _cached_builder_module():
    return _load_builder_module()


@hypothesis.settings(max_examples=300, deadline=None)
@hypothesis.given(
    concept=st.sampled_from(sorted(_NET_INCOME_LESS_LOSS_LEGS)),
    rows=st.lists(
        st.tuples(
            st.one_of(
                st.just(0.0),
                st.floats(
                    min_value=-1e9,
                    max_value=1e9,
                    allow_nan=False,
                    allow_infinity=False,
                ),
            ),
            st.integers(min_value=0, max_value=100_000),
        ),
        max_size=60,
    ),
)
def test_net_income_less_loss_rows_are_the_sum_of_their_table_1_4_legs(
    concept: str, rows: list[tuple[float, int]]
) -> None:
    """For every signed tax-unit vector and nonnegative weights, read as one
    signed column (microcosm#1228):

    - count conservation: the weighted less-loss count equals the net-income
      leg's count plus the net-loss leg's count;
    - amount conservation: the weighted less-loss amount equals the net-income
      leg's amount minus the net-loss leg's amount;
    - bounds: the less-loss count is at least the net-income count, and the
      less-loss amount at most the net-income amount;
    - sign symmetry: negating every value leaves the count unchanged and
      negates the amount.

    For business the conservation laws are the published identities
    N00900 = Table 1.4 col 31 + col 33 and A00900 = col 32 - col 34. Table
    1.4's rental legs report Schedule E lines 26 + 39 + 40 and its TY2021+
    partnership and S-corp legs are per entity type, so for those the property
    checks the model's own decomposition of one column.
    """
    builder = _cached_builder_module()
    values = np.array([value for value, _ in rows], dtype=np.float64)
    weights = np.array([weight for _, weight in rows], dtype=np.float64)
    income_leg, loss_leg = _NET_INCOME_LESS_LOSS_LEGS[concept]

    def total(source_name: str, vector: np.ndarray, *, indicator: bool) -> float:
        row = builder._soi_component_row(vector, source_name, indicator=indicator)
        return math.fsum(row * weights)

    count = total(concept, values, indicator=True)
    income_count = total(income_leg, values, indicator=True)
    loss_count = total(loss_leg, values, indicator=True)
    # Integer weights times 0/1 flags sum exactly in float64.
    assert count == income_count + loss_count
    assert count >= income_count

    amount = total(concept, values, indicator=False)
    income_amount = total(income_leg, values, indicator=False)
    loss_amount = total(loss_leg, values, indicator=False)
    assert loss_amount >= 0.0
    assert math.isclose(
        amount, income_amount - loss_amount, rel_tol=1e-12, abs_tol=1e-3
    )
    assert amount <= income_amount + 1e-3

    assert total(concept, -values, indicator=True) == count
    assert math.isclose(
        total(concept, -values, indicator=False),
        -amount,
        rel_tol=1e-12,
        abs_tol=1e-3,
    )


def test_soi_eitc_child_count_filter_uses_ledger_filter_first() -> None:
    builder = _load_builder_module()

    assert (
        builder._soi_eitc_child_count_filter(
            {
                "ledger_filter_eitc_child_count": "2",
                "source_measure_id": "eitc_no_children_amount",
            }
        )
        == "2"
    )
    assert (
        builder._soi_eitc_child_count_filter(
            {"source_measure_id": "eitc_no_children_amount"}
        )
        == "0"
    )
    assert (
        builder._soi_eitc_child_count_filter(
            {"source_measure_id": "eitc_one_child_claims"}
        )
        == "1"
    )
    assert (
        builder._soi_eitc_child_count_filter(
            {"source_measure_id": "eitc_two_children_amount"}
        )
        == "2"
    )
    assert (
        builder._soi_eitc_child_count_filter(
            {"source_measure_id": "eitc_three_or_more_children_claims"}
        )
        == "3plus"
    )
    assert (
        builder._soi_eitc_child_count_filter(
            {
                "ledger_layout_record_set_id": (
                    "irs_soi.ty2022.table_2_5.eitc_by_agi_children."
                    "no_qualifying_children"
                ),
                "source_measure_id": "eitc_total",
            }
        )
        == "0"
    )
    assert (
        builder._soi_eitc_child_count_filter(
            {
                "ledger_layout_record_set_id": (
                    "irs_soi.ty2022.table_2_5.eitc_by_agi_children."
                    "three_or_more_qualifying_children"
                ),
                "source_measure_id": "eitc_total",
            }
        )
        == "3plus"
    )
    assert (
        builder._soi_eitc_child_count_filter({"source_measure_id": "eitc_total"})
        is None
    )


def test_unsupported_soi_ledger_filters_require_materializer_support() -> None:
    builder = _load_builder_module()

    assert (
        builder._unsupported_soi_ledger_filters(
            {
                "ledger_filter_income_range": "25k_to_30k",
                "ledger_filter_filing_status": "all",
                "ledger_filter_eitc_child_count": "1",
            }
        )
        == ()
    )
    assert (
        builder._unsupported_soi_ledger_filters(
            {
                "ledger_filter_new_dimension": "all",
            }
        )
        == ()
    )
    assert builder._unsupported_soi_ledger_filters(
        {
            "ledger_filter_new_dimension": "specific_slice",
        }
    ) == ("ledger_filter_new_dimension",)


def test_unsupported_ledger_filter_metadata_all_value_is_noop() -> None:
    builder = _load_builder_module()
    specs = (
        SimpleNamespace(
            name="all_child_count",
            metadata={"ledger_filter_qualifying_children": "all"},
        ),
        SimpleNamespace(
            name="specific_child_count",
            metadata={"ledger_filter_qualifying_children": "one"},
        ),
    )

    assert builder._unsupported_ledger_filter_metadata(specs) == {
        "specific_child_count": ("ledger_filter_qualifying_children",)
    }


def test_identity_ledger_filter_qualifiers_are_inert_not_unsupported() -> None:
    """Series-identity qualifiers pass the guard; unknown domain filters fail.

    Build M's sparse run stopped here: the #405 NIPA and LIHEAP targets carry
    fact metadata identifying WHICH published series the registry selected
    (a NIPA table line code, the LIHEAP state-programs count) — applied at
    fact-selection, restricting nothing in the microdata. The guard now
    recognizes the reviewed identity-qualifier class as inert while any
    unknown ledger_filter_* key stays fatal, so a genuine domain filter can
    never be silently ignored.
    """

    builder = _load_builder_module()
    specs = (
        SimpleNamespace(
            name="bea_nipa.cy2024.total_wages_salaries.a034rc.wages_salaries_amount",
            metadata={"ledger_filter_bea_nipa.series_code": "a034rc"},
        ),
        SimpleNamespace(
            name="hhs_acf_liheap.fy2024.national_profile.state_programs.households_served",
            metadata={
                "ledger_filter_administering_entity": "state_programs",
                "ledger_filter_program": "liheap",
            },
        ),
        SimpleNamespace(
            name="unknown_domain_filter",
            metadata={"ledger_filter_novel_dimension": "specific_slice"},
        ),
    )

    assert builder._unsupported_ledger_filter_metadata(specs) == {
        "unknown_domain_filter": ("ledger_filter_novel_dimension",)
    }


_RESTATED_AGI_LOWER = (
    "ledger_filter_us:statutes/26/62#adjusted_gross_income_lower_bound"
)
_RESTATED_AGI_UPPER = (
    "ledger_filter_us:statutes/26/62#adjusted_gross_income_upper_bound"
)
_RESTATED_AGI_EXACT = "ledger_filter_us:statutes/26/62#adjusted_gross_income"
_RESTATED_EITC_CHILDREN_LOWER = (
    "ledger_filter_us.tax.earned_income_credit_qualifying_children_lower_bound"
)
_RESTATED_EITC_CHILDREN_UPPER = (
    "ledger_filter_us.tax.earned_income_credit_qualifying_children_upper_bound"
)
_RESTATED_EITC_CHILDREN_EXACT = (
    "ledger_filter_us.tax.earned_income_credit_qualifying_children"
)


def _soi_band_metadata(**overrides: str | None) -> dict[str, str]:
    """A compiled SOI AGI-band spec's metadata, in the shape the compiler emits.

    Mirrors ``_soi_target_reference`` output for an IRS SOI Historic Table 2
    state AGI cell: the half-open band the materializer slices on
    (``agi_lower_bound``/``agi_upper_bound``) plus the supported Ledger filter
    keys. An override of ``None`` drops the key.
    """

    metadata = {
        "source_measure_id": "taxable_interest_amount",
        "source_variable": "taxable_interest",
        "variable": "taxable_interest",
        "materializer": "irs_soi_slice",
        "measure_mode": "sum",
        "agi_lower_bound": "100000.0",
        "agi_upper_bound": "200000.0",
        "filing_status": "All",
        "state_fips": "02",
        "ledger_filter_filing_status": "all",
        "ledger_filter_income_range": "100k_to_200k",
    }
    for key, value in overrides.items():
        if value is None:
            metadata.pop(key, None)
        else:
            metadata[key] = value
    return metadata


def _spec(name: str, metadata: dict[str, str]) -> SimpleNamespace:
    return SimpleNamespace(name=name, metadata=metadata)


def test_restated_agi_bounds_pass_the_guard_only_where_they_agree() -> None:
    """A labelled AGI bound equal to the compiled one is ignorable, so accepted.

    The labelled Chronicle vocabulary restates a fact's universe constraint as
    ``ledger_filter_us:statutes/26/62#adjusted_gross_income_{lower,upper}_bound``
    beside the compiled ``agi_lower_bound``/``agi_upper_bound`` the materializer
    actually slices on. Where the two name the same edge, dropping the
    restatement changes no population, so the guard lets it through — one side
    at a time, and with the open ends spelled the compiler's way (``-inf`` and
    ``inf``).
    """

    builder = _load_builder_module()
    both = _spec(
        "irs_soi.ty2022.historic_table_2.state_agi.ak.100k_to_200k.taxable_interest_amount",
        _soi_band_metadata(
            **{_RESTATED_AGI_LOWER: "100000", _RESTATED_AGI_UPPER: "200000"}
        ),
    )
    lower_only = _spec(
        "lower_only", _soi_band_metadata(**{_RESTATED_AGI_LOWER: "100000.0"})
    )
    upper_only = _spec(
        "upper_only", _soi_band_metadata(**{_RESTATED_AGI_UPPER: "200000"})
    )
    open_ends = _spec(
        "open_ends",
        _soi_band_metadata(
            agi_lower_bound="-inf",
            agi_upper_bound="inf",
            **{_RESTATED_AGI_LOWER: "-inf", _RESTATED_AGI_UPPER: "inf"},
        ),
    )

    assert (
        builder._unsupported_ledger_filter_metadata(
            (both, lower_only, upper_only, open_ends)
        )
        == {}
    )
    builder._assert_supported_ledger_filter_metadata(
        (both, lower_only, upper_only, open_ends)
    )


def test_disagreeing_restated_agi_bounds_are_refused_by_value() -> None:
    """Negative control for the acceptance above: only equality is accepted.

    Each spec here carries a labelled bound the materializer would ignore
    while slicing a different population — a lower edge below the compiled
    one, an upper edge above it, a bound on a spec that compiles no band at
    all, and an exact-value restatement for which the materializer has no
    filter. All four keep the pre-existing refusal, now naming the values that
    disagree. The unknown key is the control that the ordinary path is
    untouched: it still refuses under its bare name.
    """

    builder = _load_builder_module()
    specs = (
        _spec(
            "disagreeing_lower", _soi_band_metadata(**{_RESTATED_AGI_LOWER: "50000"})
        ),
        _spec(
            "disagreeing_upper", _soi_band_metadata(**{_RESTATED_AGI_UPPER: "250000"})
        ),
        _spec(
            "no_compiled_lower",
            _soi_band_metadata(agi_lower_bound=None, **{_RESTATED_AGI_LOWER: "100000"}),
        ),
        _spec("exact_agi", _soi_band_metadata(**{_RESTATED_AGI_EXACT: "100000"})),
        _spec(
            "unknown_key",
            _soi_band_metadata(ledger_filter_novel_dimension="specific_slice"),
        ),
    )

    assert builder._unsupported_ledger_filter_metadata(specs) == {
        "disagreeing_lower": (
            f"{_RESTATED_AGI_LOWER}=50000 disagrees with agi_lower_bound=100000.0",
        ),
        "disagreeing_upper": (
            f"{_RESTATED_AGI_UPPER}=250000 disagrees with agi_upper_bound=200000.0",
        ),
        "no_compiled_lower": (
            f"{_RESTATED_AGI_LOWER}=100000 restates a bound the spec does not "
            "compile: no agi_lower_bound",
        ),
        "exact_agi": (
            f"{_RESTATED_AGI_EXACT}=100000 restates an exact AGI, but the "
            "materializer slices a half-open AGI band and applies no "
            "exact-value AGI filter",
        ),
        "unknown_key": ("ledger_filter_novel_dimension",),
    }
    with pytest.raises(RuntimeError) as excinfo:
        builder._assert_supported_ledger_filter_metadata(specs)
    message = str(excinfo.value)
    assert "Unsupported Ledger target filter metadata would be ignored" in message
    assert "disagrees with agi_lower_bound=100000.0" in message
    assert "ledger_filter_novel_dimension" in message


def test_restated_eitc_child_bounds_pass_the_guard_only_where_they_agree() -> None:
    """A restated qualifying-child bound is judged against the applied filter.

    ``_soi_eitc_child_count_filter`` is what the materializer applies, and
    ``_eitc_child_count_mask`` resolves it to ``== 0``, ``== 1``, ``== 2`` or
    ``>= 3``. A lower bound of three therefore agrees with ``3plus`` and only
    with it, and a suffix-free key restates an exact count. Upper bounds are
    not compared at all; see
    :func:`test_restated_eitc_child_upper_bounds_are_refused_outright`.
    """

    builder = _load_builder_module()
    three_plus = _spec(
        "irs_soi.ty2023.table_2_5.eitc_by_agi_children.three_or_more_qualifying_children",
        _soi_band_metadata(
            ledger_filter_eitc_child_count="3plus",
            **{_RESTATED_EITC_CHILDREN_LOWER: "3"},
        ),
    )
    exactly_two = _spec(
        "exactly_two",
        _soi_band_metadata(
            ledger_filter_eitc_child_count="2",
            **{_RESTATED_EITC_CHILDREN_EXACT: "2"},
        ),
    )

    assert builder._unsupported_ledger_filter_metadata((three_plus, exactly_two)) == {}
    assert builder._unsupported_soi_ledger_filters(three_plus.metadata) == ()
    assert builder._unsupported_soi_ledger_filters(exactly_two.metadata) == ()


def test_restated_eitc_child_upper_bounds_are_refused_outright() -> None:
    """A qualifying-child upper bound is refused whatever it would agree with.

    Max's ruling (2026-09-22): until the Ledger confirms whether a count upper
    bound means ``<`` or ``<=``, none is compared. ``< 1`` would agree with a
    compiled ``0`` and ``<= 0`` would too, so both specs below are ones an
    agreement rule could accept under one reading — and each is refused, with
    the operator named as the reason, as is an upper bound on a spec with no
    child-count filter. The refusal is per key: an exact restatement on the
    same spec is still accepted, and a restated AGI upper bound is untouched.
    The fatal guard raises, and the SOI skip keeps the key listed, so the
    refusal cannot turn into a silent drop. ``_upper_bound_inclusive`` names
    no restated concept and stays refused by its bare key.
    """

    builder = _load_builder_module()
    reason = (
        "restates a qualifying-child upper bound, refused outright: the "
        "Ledger's operator for it (< or <=) is unconfirmed, and the two "
        "readings select different returns"
    )
    inclusive_upper = f"{_RESTATED_EITC_CHILDREN_UPPER}_inclusive"
    exclusive_reading = _soi_band_metadata(
        ledger_filter_eitc_child_count="0",
        **{
            _RESTATED_EITC_CHILDREN_UPPER: "1",
            _RESTATED_EITC_CHILDREN_EXACT: "0",
            _RESTATED_AGI_UPPER: "200000",
        },
    )
    specs = (
        _spec("exclusive_reading", exclusive_reading),
        _spec(
            "inclusive_reading",
            _soi_band_metadata(
                ledger_filter_eitc_child_count="0",
                **{_RESTATED_EITC_CHILDREN_UPPER: "0"},
            ),
        ),
        _spec(
            "no_child_filter",
            _soi_band_metadata(**{_RESTATED_EITC_CHILDREN_UPPER: "1"}),
        ),
        _spec(
            "inclusive_key",
            _soi_band_metadata(
                ledger_filter_eitc_child_count="0", **{inclusive_upper: "0"}
            ),
        ),
    )

    assert builder.RESTATED_EITC_CHILD_COUNT_REFUSED_SIDES == frozenset({"upper"})
    assert builder._unsupported_ledger_filter_metadata(specs) == {
        "exclusive_reading": (f"{_RESTATED_EITC_CHILDREN_UPPER}=1 {reason}",),
        "inclusive_reading": (f"{_RESTATED_EITC_CHILDREN_UPPER}=0 {reason}",),
        "no_child_filter": (f"{_RESTATED_EITC_CHILDREN_UPPER}=1 {reason}",),
        "inclusive_key": (inclusive_upper,),
    }
    assert builder._unsupported_soi_ledger_filters(exclusive_reading) == (
        _RESTATED_EITC_CHILDREN_UPPER,
    )
    with pytest.raises(RuntimeError, match=r"operator for it \(< or <=\)"):
        builder._assert_supported_ledger_filter_metadata(specs[:1])


def test_restated_eitc_child_comparison_never_guesses_an_upper_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dropping ``upper`` from the refused sides must not reopen a guess.

    The comparison reads only lower and exact restatements. If a later edit
    empties :data:`RESTATED_EITC_CHILD_COUNT_REFUSED_SIDES` without choosing
    an operator, an upper bound must fail loudly rather than fall through to
    an exact-count comparison that happens to accept it (``== 0`` against a
    compiled ``0``).
    """

    from microcosm.build.us_runtime import ledger_filter_rules

    builder = _load_builder_module()
    # The comparison reads the refused sides where the rules live
    # (us_runtime.ledger_filter_rules, microcosm#1728), so the edit goes there.
    monkeypatch.setattr(
        ledger_filter_rules, "RESTATED_EITC_CHILD_COUNT_REFUSED_SIDES", frozenset()
    )
    metadata = _soi_band_metadata(
        ledger_filter_eitc_child_count="0",
        **{_RESTATED_EITC_CHILDREN_UPPER: "0"},
    )

    with pytest.raises(ValueError, match="reads only lower and exact"):
        builder._unsupported_ledger_filter_metadata(
            (_spec("unguarded_upper", metadata),)
        )


def test_disagreeing_restated_eitc_child_bounds_are_refused_by_value() -> None:
    """Negative control: a child bound that selects other returns stays fatal.

    ``>= 3`` against a compiled ``== 2`` selects different returns; a bound on
    a spec carrying no child-count filter at all has nothing to agree with;
    and a value that is not a count in the probed range cannot be compared, so
    it is refused rather than guessed at.
    """

    builder = _load_builder_module()
    specs = (
        _spec(
            "wrong_group",
            _soi_band_metadata(
                ledger_filter_eitc_child_count="2",
                **{_RESTATED_EITC_CHILDREN_LOWER: "3"},
            ),
        ),
        _spec(
            "no_child_filter",
            _soi_band_metadata(**{_RESTATED_EITC_CHILDREN_LOWER: "3"}),
        ),
        _spec(
            "not_a_count",
            _soi_band_metadata(
                ledger_filter_eitc_child_count="3plus",
                **{_RESTATED_EITC_CHILDREN_LOWER: "three"},
            ),
        ),
    )

    assert builder._unsupported_ledger_filter_metadata(specs) == {
        "wrong_group": (
            f"{_RESTATED_EITC_CHILDREN_LOWER}=3 selects different returns than "
            "the compiled child-count filter '2'",
        ),
        "no_child_filter": (
            f"{_RESTATED_EITC_CHILDREN_LOWER}=3 restates a qualifying-child "
            "bound on a spec that carries no child-count filter for the "
            "materializer to apply",
        ),
        "not_a_count": (
            f"{_RESTATED_EITC_CHILDREN_LOWER}=three is not a qualifying-child "
            f"count in 0..{builder.RESTATED_EITC_CHILD_COUNT_PROBE_MAX}",
        ),
    }


def test_legacy_agi_usd_dimensions_stay_refused_by_bare_key() -> None:
    """``agi_lower_usd``/``agi_upper_usd`` are not restated concepts (2026-09-22).

    Max ruled against adding them to ``RESTATED_LEDGER_FILTER_CONCEPTS``: no
    compiled target carries them today, and the guard already refuses an
    unknown ``ledger_filter_*`` key loudly. This pins that second half — even
    where the legacy key equals the compiled edge, it is refused by its bare
    name and the fatal guard raises, so a future compile that picks those
    facts up stops rather than being accepted or silently dropped.
    """

    builder = _load_builder_module()
    metadata = _soi_band_metadata(
        ledger_filter_agi_lower_usd="100000", ledger_filter_agi_upper_usd="200000"
    )

    assert builder._unsupported_ledger_filter_metadata(
        (_spec("legacy_agi_usd", metadata),)
    ) == {
        "legacy_agi_usd": (
            "ledger_filter_agi_lower_usd",
            "ledger_filter_agi_upper_usd",
        )
    }
    assert builder._unsupported_soi_ledger_filters(metadata) == (
        "ledger_filter_agi_lower_usd",
        "ledger_filter_agi_upper_usd",
    )
    with pytest.raises(RuntimeError, match="ledger_filter_agi_lower_usd"):
        builder._assert_supported_ledger_filter_metadata(
            (_spec("legacy_agi_usd", metadata),)
        )


def test_restated_filters_clear_the_soi_skip_only_where_they_agree() -> None:
    """The second checker must not turn an accepted restatement into a silent drop.

    ``_unsupported_soi_ledger_filters`` is consulted inside
    ``_base_simulation_household_columns``'s SOI loop, where a non-empty result
    skips the spec with no error at all — so accepting a restatement at the
    fatal guard while leaving it listed here would only move the spec from a
    refusal to a silent disappearance. A disagreeing restatement stays listed,
    and the fatal guard at the top of target compilation
    (``_materialize_target_frame_and_rows``) refuses it before the loop
    runs, so the silent skip is unreachable for one. Unknown SOI filters keep
    their existing behaviour.
    """

    builder = _load_builder_module()
    agreeing = _soi_band_metadata(**{_RESTATED_AGI_LOWER: "100000"})
    disagreeing = _soi_band_metadata(**{_RESTATED_AGI_LOWER: "50000"})

    assert builder._unsupported_soi_ledger_filters(agreeing) == ()
    assert builder._unsupported_soi_ledger_filters(disagreeing) == (
        _RESTATED_AGI_LOWER,
    )
    with pytest.raises(RuntimeError, match="disagrees with agi_lower_bound"):
        builder._assert_supported_ledger_filter_metadata(
            (_spec("disagreeing", disagreeing),)
        )
    assert builder._unsupported_soi_ledger_filters(
        {"ledger_filter_new_dimension": "specific_slice"}
    ) == ("ledger_filter_new_dimension",)


_RESTATED_AGE_LOWER = "ledger_filter_age_lower_bound"
_RESTATED_AGE_UPPER = "ledger_filter_age_upper_bound"
_RESTATED_AGE_EXACT = "ledger_filter_age"
_AGE_STAMP_SOURCE = "age_bound_stamp_source"


def _population_age_metadata(**overrides: str | None) -> dict[str, str]:
    """A compiled Census population-by-age spec's metadata, as compiled.

    Mirrors ``_population_age_reference_from_fact`` for a state 5-to-9 cell —
    the half-open band the materializer slices on
    (``age_lower_bound``/``age_upper_bound``) and the compile's attestation
    that the fact has no dimension that could shadow its age rows — plus the
    restatement ``ledger_targets._constraint_bound_filters`` stamps from that
    fact's ``age >= 5`` and ``age < 10`` rows. An override of ``None`` drops
    the key.
    """

    metadata = {
        "materializer": "population_age",
        "measure_mode": "indicator_sum",
        "source_measure_id": "population",
        "target_role": "population_age",
        "geography_scope": "state",
        "state_fips": "06",
        "age_group": "5_to_9",
        "age_lower_bound": "5",
        "age_upper_bound": "10",
        _AGE_STAMP_SOURCE: "constraint_rows",
        _RESTATED_AGE_LOWER: "5",
        _RESTATED_AGE_UPPER: "10",
    }
    for key, value in overrides.items():
        if value is None:
            metadata.pop(key, None)
        else:
            metadata[key] = value
    return metadata


def _ssa_age_band_metadata(**overrides: str | None) -> dict[str, str]:
    """A compiled SSA SSI recipients-by-age spec's metadata, as compiled.

    Mirrors ``_ssa_ssi_reference_from_fact`` for the ``under_18`` row
    (``age >= 0``, ``age < 18``): an age-banded ``policyengine_variable``
    indicator count, plus the stamped restatement.
    """

    metadata = {
        "materializer": "policyengine_variable",
        "measure_mode": "indicator_sum",
        "base_variable": "ssi",
        "target_role": "ssa_ssi_age_band_recipients",
        "source_measure_id": "recipient_count",
        "age_lower_bound": "0",
        "age_upper_bound": "18",
        _AGE_STAMP_SOURCE: "constraint_rows",
        _RESTATED_AGE_LOWER: "0",
        _RESTATED_AGE_UPPER: "18",
    }
    for key, value in overrides.items():
        if value is None:
            metadata.pop(key, None)
        else:
            metadata[key] = value
    return metadata


def test_restated_age_bounds_pass_the_guard_only_where_they_agree(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A restated age bound equal to the compiled one is ignorable, so accepted.

    The Ledger stamp restates a fact's ``age >= a`` / ``age < b`` rows as
    ``ledger_filter_age_{lower,upper}_bound`` beside the compiled
    ``age_lower_bound``/``age_upper_bound`` that both age paths in
    ``_base_simulation_household_columns`` slice on as ``a <= age < b``. Where the two
    name the same edge, dropping the restatement changes no population. Both
    materializers are covered, one side at a time, an open top (``85+``: no
    upper row, compiled ``inf``), and float spellings of the same edge. The
    SOI checker must not list them either, so no listing turns an accepted
    restatement into a silent drop.
    """

    builder = _load_builder_module()
    specs = (
        _spec(
            "census_pep.v2024.cy2024.state_resident_population.06.5_to_9.population",
            _population_age_metadata(),
        ),
        _spec("lower_only", _population_age_metadata(**{_RESTATED_AGE_UPPER: None})),
        _spec("upper_only", _population_age_metadata(**{_RESTATED_AGE_LOWER: None})),
        _spec(
            "open_top",
            _population_age_metadata(
                age_group="85_plus",
                age_lower_bound="85",
                age_upper_bound="inf",
                **{_RESTATED_AGE_LOWER: "85", _RESTATED_AGE_UPPER: None},
            ),
        ),
        _spec(
            "float_spelling",
            _population_age_metadata(
                **{_RESTATED_AGE_LOWER: "5.0", _RESTATED_AGE_UPPER: "10.0"}
            ),
        ),
        _spec(
            "ssa_ssi_monthly.month2024_12.ssi_federal_payment_recipients."
            "by_age.under_18.recipient_count",
            _ssa_age_band_metadata(),
        ),
    )

    assert builder._unsupported_ledger_filter_metadata(specs) == {}
    builder._assert_supported_ledger_filter_metadata(specs)
    for spec in specs:
        assert builder._unsupported_soi_ledger_filters(spec.metadata) == ()

    # Non-vacuity: with the concept unnamed, the same specs get the bare-key
    # refusal every one of them got before this rule. The rules live in
    # us_runtime.ledger_filter_rules, which every load of the tool shares, so
    # the entry is removed for this test only (microcosm#1728).
    monkeypatch.delitem(builder.RESTATED_LEDGER_FILTER_CONCEPTS, "age")
    refused = builder._unsupported_ledger_filter_metadata(specs)
    assert set(refused) == {spec.name for spec in specs}
    assert refused[specs[0].name] == (_RESTATED_AGE_LOWER, _RESTATED_AGE_UPPER)


def test_disagreeing_restated_age_bounds_are_refused_by_value() -> None:
    """Negative control for the acceptance above: only an applied, equal edge.

    Each spec carries an age restatement the materializer would ignore while
    slicing a different population, or no population at all: an edge a year
    off on either side, a finite upper edge over a compiled open top, a bound
    with no compiled counterpart, an exact-age restatement (the materializer
    has no exact-age filter), a bound on a fact whose dimensions include age
    (so the bound came from the operator-less dimension stamp), a bound on
    specs whose materializer applies no age band, and agreeing bounds whose
    operator the compile does not attest: no attestation at all, or one naming
    a dimension that could have written the key with no operator. Every
    refusal names the restated value and, where one exists, the compiled one
    or the attestation. The unknown key is the control that the ordinary path
    is untouched.
    """

    builder = _load_builder_module()
    specs = (
        _spec(
            "disagreeing_lower",
            _population_age_metadata(**{_RESTATED_AGE_LOWER: "4"}),
        ),
        _spec(
            "disagreeing_upper",
            _population_age_metadata(**{_RESTATED_AGE_UPPER: "9"}),
        ),
        _spec(
            "ssa_disagreeing_upper",
            _ssa_age_band_metadata(**{_RESTATED_AGE_UPPER: "65"}),
        ),
        _spec(
            "finite_over_open_top",
            _population_age_metadata(
                age_lower_bound="85",
                age_upper_bound="inf",
                **{_RESTATED_AGE_LOWER: "85", _RESTATED_AGE_UPPER: "100"},
            ),
        ),
        _spec(
            "no_compiled_upper",
            _population_age_metadata(age_upper_bound=None),
        ),
        _spec(
            "exact_age",
            _population_age_metadata(
                **{
                    _RESTATED_AGE_EXACT: "7",
                    _RESTATED_AGE_LOWER: None,
                    _RESTATED_AGE_UPPER: None,
                }
            ),
        ),
        _spec(
            "age_dimension",
            _population_age_metadata(
                **{_RESTATED_AGE_EXACT: "all", _RESTATED_AGE_UPPER: None}
            ),
        ),
        _spec(
            "soi_materializer",
            _soi_band_metadata(
                age_lower_bound="5",
                age_upper_bound="10",
                **{_RESTATED_AGE_LOWER: "5"},
            ),
        ),
        _spec(
            "no_materializer",
            _population_age_metadata(materializer=None, **{_RESTATED_AGE_UPPER: None}),
        ),
        _spec(
            "unattested",
            _population_age_metadata(
                **{_AGE_STAMP_SOURCE: None, _RESTATED_AGE_LOWER: None}
            ),
        ),
        _spec(
            "dimension_shadowed",
            _ssa_age_band_metadata(
                **{
                    _AGE_STAMP_SOURCE: "dimensions:age_upper_bound",
                    _RESTATED_AGE_LOWER: None,
                }
            ),
        ),
        _spec(
            "unknown_key",
            _population_age_metadata(ledger_filter_novel_dimension="specific_slice"),
        ),
    )

    assert builder._unsupported_ledger_filter_metadata(specs) == {
        "disagreeing_lower": (
            f"{_RESTATED_AGE_LOWER}=4 disagrees with age_lower_bound=5",
        ),
        "disagreeing_upper": (
            f"{_RESTATED_AGE_UPPER}=9 disagrees with age_upper_bound=10",
        ),
        "ssa_disagreeing_upper": (
            f"{_RESTATED_AGE_UPPER}=65 disagrees with age_upper_bound=18",
        ),
        "finite_over_open_top": (
            f"{_RESTATED_AGE_UPPER}=100 disagrees with age_upper_bound=inf",
        ),
        "no_compiled_upper": (
            f"{_RESTATED_AGE_UPPER}=10 restates a bound the spec does not "
            "compile: no age_upper_bound",
        ),
        "exact_age": (
            f"{_RESTATED_AGE_EXACT}=7 restates an exact age, but the "
            "materializer slices a half-open age band and applies no "
            "exact-age filter",
        ),
        "age_dimension": (
            f"{_RESTATED_AGE_LOWER}=5 restates an age bound on a fact whose "
            f"dimensions include age ({_RESTATED_AGE_EXACT}=all), so the bound "
            "came from the dimension stamp, which carries no operator",
        ),
        "soi_materializer": (
            f"{_RESTATED_AGE_LOWER}=5 restates an age bound on a spec whose "
            "materializer ('irs_soi_slice') applies no age band",
        ),
        "no_materializer": (
            f"{_RESTATED_AGE_LOWER}=5 restates an age bound on a spec whose "
            "materializer (None) applies no age band",
        ),
        "unattested": (
            f"{_RESTATED_AGE_UPPER}=10 restates an age bound whose operator is "
            f"ambiguous: {_AGE_STAMP_SOURCE}=None does not attest it was stamped "
            "from a constraint row (>= or <), and a dimension of that name "
            "carries no operator",
        ),
        "dimension_shadowed": (
            f"{_RESTATED_AGE_UPPER}=18 restates an age bound whose operator is "
            f"ambiguous: {_AGE_STAMP_SOURCE}=dimensions:age_upper_bound does not "
            "attest it was stamped from a constraint row (>= or <), and a "
            "dimension of that name carries no operator",
        ),
        "unknown_key": ("ledger_filter_novel_dimension",),
    }
    with pytest.raises(RuntimeError) as excinfo:
        builder._assert_supported_ledger_filter_metadata(specs)
    message = str(excinfo.value)
    assert "Unsupported Ledger target filter metadata would be ignored" in message
    assert f"{_RESTATED_AGE_UPPER}=9 disagrees with age_upper_bound=10" in message
    assert "ledger_filter_novel_dimension" in message
    # The SOI loop's checker lists the same refusal, so the fatal guard (which
    # runs first) is what stops it rather than a silent skip.
    assert builder._unsupported_soi_ledger_filters(
        _soi_band_metadata(
            age_lower_bound="5", age_upper_bound="10", **{_RESTATED_AGE_LOWER: "5"}
        )
    ) == (_RESTATED_AGE_LOWER,)


def test_operator_changed_age_bounds_stay_refused_by_bare_key() -> None:
    """A ``>`` or ``<=`` age row is refused even when its value matches.

    ``us_runtime.fiscal_targets._age_bounds`` drops the operator when it
    compiles the band, so an ``age <= 9`` row compiles to
    ``age_upper_bound=9`` and the materializer's ``age < 9`` leaves out the
    nine-year-olds the published cell counts; ``age > 4`` compiles to
    ``age_lower_bound=4`` and lets the four-year-olds in. The stamp keeps the
    operator in the key (``_upper_bound_inclusive`` /
    ``_lower_bound_exclusive``), which is not a restated concept, so those
    keys keep the bare-key refusal whatever their value — the rule must not
    swallow them by value agreement.
    """

    builder = _load_builder_module()
    inclusive_upper = f"{_RESTATED_AGE_UPPER}_inclusive"
    exclusive_lower = f"{_RESTATED_AGE_LOWER}_exclusive"
    assert builder._restated_ledger_filter_concept(inclusive_upper) == (
        "age_upper_bound_inclusive",
        None,
    )
    specs = (
        _spec(
            "inclusive_upper",
            _population_age_metadata(
                age_upper_bound="9",
                **{_RESTATED_AGE_UPPER: None, inclusive_upper: "9"},
            ),
        ),
        _spec(
            "exclusive_lower",
            _population_age_metadata(
                age_lower_bound="4",
                **{_RESTATED_AGE_LOWER: None, exclusive_lower: "4"},
            ),
        ),
    )

    assert builder._unsupported_ledger_filter_metadata(specs) == {
        "inclusive_upper": (inclusive_upper,),
        "exclusive_lower": (exclusive_lower,),
    }


def _census_age_fact(
    groupby_value_id: str,
    constraints: list[tuple[str, int]],
    *,
    dimensions: dict[str, str] | None = None,
) -> dict[str, object]:
    """A minimal Census PEP national population-by-age consumer fact."""

    source_record_id = (
        f"census_pep.cy2024.national_resident_population_age.{groupby_value_id}"
        ".population"
    )
    fact_key = source_record_id.replace(".", "_")
    dimensions = dict(dimensions or {})
    return {
        "label": source_record_id,
        "aggregate_fact_key": f"ledger.aggregate_fact.v2:{fact_key}",
        "semantic_fact_key": f"ledger.semantic_fact.v2:{fact_key}",
        "legacy_fact_key": f"ledger.fact.v1:{fact_key}",
        "lineage": {"source_record_id": source_record_id},
        "value": 1_000.0,
        "period": {"type": "calendar_year", "value": 2024},
        "entity": {"name": "person"},
        "aggregation": {"method": "sum"},
        "geography": {"level": "country", "id": "0100000US", "name": "United States"},
        "dimensions": dimensions,
        "dimension_labels": {key: f"Label {key}" for key in dimensions},
        "dimension_value_labels": {
            key: {str(value): f"Value {value}"} for key, value in dimensions.items()
        },
        "universe_constraints": {
            "constraints": [
                {
                    "variable": "age",
                    "operator": operator,
                    "value": value,
                    "role": "filter",
                    "unit": "years",
                }
                for operator, value in constraints
            ]
        },
        "layout": {
            "record_set_id": "census_pep.cy2024.national_resident_population_age",
            "groupby_value_id": groupby_value_id,
            "measure_id": "population",
        },
        "observed_measure": {
            "source_name": "census_pep",
            "source_measure_id": "population",
            "unit": "persons",
        },
        "source": {"source_name": "census_pep", "source_table": "PEP"},
    }


def test_restated_age_bounds_are_judged_on_the_real_compile() -> None:
    """The rule meets the keys the production compile actually stamps.

    Facts run through ``_dynamic_us_fiscal_target_references`` and
    ``compile_ledger_target_references`` — the path
    ``compile_us_fiscal_target_registry`` takes — so the compiled bounds and
    the restated keys are the real compiler's, not hand-written metadata.
    The ``>=``/``<`` band and the open-topped ``>=`` band are accepted, and
    the test first checks they really carry the restated keys; the ``<=`` and
    ``>`` rows compile to the same numeric edges but keep the operator in the
    stamped key and stay refused; a fact with ``age`` as a dimension gets no
    bound stamp at all, only the exact restatement, which is refused.

    The last two facts are the dimension stamp's operator-less keys, which
    agree with the compiled edge by value and carry no other refusable key:
    an ``age_upper_bound`` dimension whose value the stamp writes over the
    ``<`` row's (``setdefault``), and an ``age`` dimension valued ``None``
    beside an ``age_upper_bound`` dimension over an ``age <= 29`` row, where
    no ``ledger_filter_age`` or ``_inclusive`` key is stamped at all and the
    materializer's ``age < 29`` would drop the 29-year-olds. Only the
    compile's attestation refuses them.
    """

    from microcosm.build.ledger_targets import compile_ledger_target_references
    from microcosm.build.us_runtime.fiscal_targets import (
        _dynamic_us_fiscal_target_references,
    )

    builder = _load_builder_module()
    facts = [
        _census_age_fact("0_to_4", [(">=", 0), ("<", 5)]),
        _census_age_fact("85_plus", [(">=", 85)]),
        _census_age_fact("5_to_9", [(">=", 5), ("<=", 9)]),
        _census_age_fact("10_to_14", [(">", 9), ("<", 15)]),
        _census_age_fact(
            "15_to_19", [(">=", 15), ("<", 20)], dimensions={"age": "15_to_19"}
        ),
        _census_age_fact(
            "20_to_24", [(">=", 20), ("<", 25)], dimensions={"age_upper_bound": 25}
        ),
        _census_age_fact(
            "25_to_29",
            [(">=", 25), ("<=", 29)],
            dimensions={"age": None, "age_upper_bound": 29},
        ),
    ]
    registry = compile_ledger_target_references(
        facts,
        _dynamic_us_fiscal_target_references(facts, target_period=2024),
        country="us",
    )
    specs = {spec.name.split(".")[-2]: spec for spec in registry.specs}
    assert set(specs) == {
        "0_to_4",
        "85_plus",
        "5_to_9",
        "10_to_14",
        "15_to_19",
        "20_to_24",
        "25_to_29",
    }

    def age_keys(name: str) -> dict[str, str]:
        return {
            key: value
            for key, value in specs[name].metadata.items()
            if key.startswith(("age_", "ledger_filter_age")) and key != "age_group"
        }

    assert age_keys("0_to_4") == {
        "age_lower_bound": "0",
        "age_upper_bound": "5",
        _AGE_STAMP_SOURCE: "constraint_rows",
        _RESTATED_AGE_LOWER: "0",
        _RESTATED_AGE_UPPER: "5",
    }
    assert age_keys("85_plus") == {
        "age_lower_bound": "85",
        "age_upper_bound": "inf",
        _AGE_STAMP_SOURCE: "constraint_rows",
        _RESTATED_AGE_LOWER: "85",
    }
    assert age_keys("5_to_9")["age_upper_bound"] == "9"
    assert age_keys("10_to_14")["age_lower_bound"] == "9"
    assert age_keys("15_to_19")[_AGE_STAMP_SOURCE] == "dimensions:age"
    # The shadowed keys agree with the compiled edges by value, so value
    # agreement alone would accept them.
    assert age_keys("20_to_24") == {
        "age_lower_bound": "20",
        "age_upper_bound": "25",
        _AGE_STAMP_SOURCE: "dimensions:age_upper_bound",
        _RESTATED_AGE_LOWER: "20",
        _RESTATED_AGE_UPPER: "25",
    }
    assert age_keys("25_to_29") == {
        "age_lower_bound": "25",
        "age_upper_bound": "29",
        _AGE_STAMP_SOURCE: "dimensions:age,age_upper_bound",
        _RESTATED_AGE_UPPER: "29",
    }

    def ambiguous(key: str, value: str, source: str) -> str:
        return (
            f"{key}={value} restates an age bound whose operator is ambiguous: "
            f"{_AGE_STAMP_SOURCE}={source} does not attest it was stamped from "
            "a constraint row (>= or <), and a dimension of that name carries "
            "no operator"
        )

    refused = builder._unsupported_ledger_filter_metadata(registry.specs)
    assert {name.split(".")[-2]: entries for name, entries in refused.items()} == {
        "5_to_9": (f"{_RESTATED_AGE_UPPER}_inclusive",),
        "10_to_14": (f"{_RESTATED_AGE_LOWER}_exclusive",),
        "15_to_19": (
            f"{_RESTATED_AGE_EXACT}=15_to_19 restates an exact age, but the "
            "materializer slices a half-open age band and applies no "
            "exact-age filter",
        ),
        "20_to_24": (
            ambiguous(_RESTATED_AGE_LOWER, "20", "dimensions:age_upper_bound"),
            ambiguous(_RESTATED_AGE_UPPER, "25", "dimensions:age_upper_bound"),
        ),
        "25_to_29": (
            ambiguous(_RESTATED_AGE_UPPER, "29", "dimensions:age,age_upper_bound"),
        ),
    }


def test_pinned_chronicle_feed_whole_registry_compiles_no_unsupported_filters() -> None:
    """The whole compiled registry clears the guard, when this machine has the feed.

    Before the age-band rule, ``compile_us_fiscal_target_registry(...,
    age_targets=True)`` over the pinned feed left 939 of 32,866 targets
    refused, every one a ``census_population``/``population_age`` or
    ``ssa``/``ssa_ssi_age_band_recipients`` target carrying
    ``ledger_filter_age_{lower,upper}_bound``
    (``experiments/us-labelled-filter-support/REPORT.md`` section 7). This is
    the whole-registry sibling of
    :func:`test_pinned_chronicle_feed_state_surface_compiles_no_unsupported_filters`
    and runs only when ``MICROCOSM_US_CHRONICLE_FACTS`` points at the feed.
    The non-vacuity arm requires restated age keys to be present.
    """

    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip(
            "set MICROCOSM_US_CHRONICLE_FACTS to the pinned consumer-facts feed"
        )

    from microcosm.build.ledger_artifact import load_ledger_consumer_artifact
    from microcosm.build.us_runtime import (
        default_congressional_district_vintage_crosswalk_path,
        load_congressional_district_vintage_crosswalk,
    )
    from microcosm.build.us_runtime.fiscal_targets import (
        compile_us_fiscal_target_registry,
    )

    builder = _load_builder_module()
    registry = compile_us_fiscal_target_registry(
        load_ledger_consumer_artifact(feed).facts,
        target_period=builder.PERIOD,
        congressional_district_vintage_crosswalk=(
            load_congressional_district_vintage_crosswalk(
                default_congressional_district_vintage_crosswalk_path()
            )
        ),
        age_targets=True,
    )
    specs = tuple(registry.specs)
    restated_age = [
        spec
        for spec in specs
        if _RESTATED_AGE_LOWER in spec.metadata or _RESTATED_AGE_UPPER in spec.metadata
    ]

    assert restated_age
    assert {spec.metadata.get("materializer") for spec in restated_age} <= (
        builder.RESTATED_AGE_BAND_MATERIALIZERS
    )
    assert {spec.metadata.get(_AGE_STAMP_SOURCE) for spec in restated_age} == {
        "constraint_rows"
    }
    assert builder._unsupported_ledger_filter_metadata(specs) == {}
    assert not [
        spec
        for spec in specs
        if spec.family == "irs_soi"
        and builder._unsupported_soi_ledger_filters(spec.metadata)
    ]


def test_restated_concept_rules_all_have_a_comparison() -> None:
    """Every named restated concept must route to an implemented comparison.

    Adding a concept to ``RESTATED_LEDGER_FILTER_CONCEPTS`` without a rule
    would raise at compile time on the first spec carrying it; this pins the
    four rules that exist instead.
    """

    builder = _load_builder_module()

    assert set(builder.RESTATED_LEDGER_FILTER_CONCEPTS.values()) == {
        "agi_band",
        "eitc_child_count",
        "age_band",
        "student_loan_balance_band",
    }
    # The FSA debt-size band (microcosm#1074) reads the person's federal balance.
    assert builder._restated_ledger_filter_concept(
        "ledger_filter_federal_student_loan_balance_lower_bound"
    ) == ("federal_student_loan_balance", "lower")
    assert builder._restated_ledger_filter_concept(_RESTATED_AGE_UPPER) == (
        "age",
        "upper",
    )
    # The age rule reads the compile's attestation under the compile's names.
    assert builder.AGE_BOUND_STAMP_SOURCE_KEY == _AGE_STAMP_SOURCE
    assert builder.AGE_BOUND_STAMP_FROM_CONSTRAINT_ROWS == "constraint_rows"
    assert builder._restated_ledger_filter_concept(_RESTATED_AGE_EXACT) == (
        "age",
        None,
    )
    assert builder._restated_ledger_filter_concept(_RESTATED_AGI_LOWER) == (
        "us:statutes/26/62#adjusted_gross_income",
        "lower",
    )
    assert builder._restated_ledger_filter_concept(_RESTATED_EITC_CHILDREN_EXACT) == (
        "us.tax.earned_income_credit_qualifying_children",
        None,
    )
    assert builder._restated_ledger_filter_concept("not_a_filter_key") == ("", None)


_COMPILED_LEDGER_FILTER_FIXTURE = (
    _TEST_PATHS.tests / "fixtures" / "us_compiled_ledger_filter_specs.json"
)


def _compiled_ledger_filter_fixture() -> dict:
    return json.loads(_COMPILED_LEDGER_FILTER_FIXTURE.read_text())


def test_pinned_chronicle_feed_compiles_no_unsupported_ledger_filters() -> None:
    """The pre-merge compile of the feed #955 pins carries no ignored filter key.

    The fixture is compiled target metadata from
    ``compile_us_fiscal_target_registry`` over that feed — the sampled rows in
    full, and a key census covering every one of its compiled targets. Both
    guards must clear: no target refused, no ``irs_soi`` target dropped from
    SOI materialization by the silent skip. The census arm generalises the
    sample: any ``ledger_filter_*`` key the feed carries that is neither
    supported nor a reviewed identity qualifier must be noop-valued on every
    target that carries it, which is what makes "zero unsupported" a statement
    about the whole registry and not only about the fifty rows kept here.

    The census was captured at ``369dedf1f``, before this branch merged
    ``origin/main`` and so before
    :func:`microcosm.build.ledger_targets._constraint_bound_filters` existed;
    a compile at the current head stamps restated keys this census does not
    list. That is deliberate — the rows keep pinning the compile the
    supported/identity classification was reviewed against, and
    :func:`test_pinned_chronicle_feed_state_surface_compiles_no_unsupported_filters`
    is the arm that meets the restated keys on the live feed. The rows also
    predate microcosm#1206, so the Part B premium row still names
    ``gross_medicare_part_b_premium``; the live mapping binds
    ``gross_medicare_part_b_premium_if_enrolled``.
    """

    builder = _load_builder_module()
    payload = _compiled_ledger_filter_fixture()
    specs = tuple(_spec(row["name"], dict(row["metadata"])) for row in payload["specs"])
    assert specs

    assert builder._unsupported_ledger_filter_metadata(specs) == {}
    builder._assert_supported_ledger_filter_metadata(specs)
    for spec in specs:
        if spec.metadata.get("family") == "irs_soi":
            assert builder._unsupported_soi_ledger_filters(spec.metadata) == ()

    classified = (
        builder.SUPPORTED_LEDGER_FILTER_METADATA_KEYS
        | builder.IDENTITY_LEDGER_FILTER_METADATA_KEYS
    )
    for key, census in payload["ledger_filter_key_census"].items():
        if key in classified:
            continue
        for value in census["values"]:
            assert builder._is_noop_ledger_filter_value(value), (key, value)


def test_restated_bounds_track_each_compiled_band_in_the_fixture() -> None:
    """Replay the rule over real compiled bands, agreeing and perturbed.

    In the pre-merge compile the fixture pins, the feed states its AGI band
    only as compiled metadata, so this injects the restatement a labelled
    vocabulary would add onto real rows: each banded target's own lower edge
    is accepted, and the same target with that edge moved is refused. Guards
    the rule against a fixture that happens to contain no band — if the sample
    ever loses its SOI rows, the assertion on ``banded`` fails rather than the
    test passing vacuously.
    """

    builder = _load_builder_module()
    payload = _compiled_ledger_filter_fixture()
    banded = [
        row
        for row in payload["specs"]
        if row["metadata"].get("agi_lower_bound") is not None
    ]
    assert len(banded) >= 4

    agreeing = []
    perturbed = []
    for row in banded:
        metadata = dict(row["metadata"])
        compiled = metadata["agi_lower_bound"]
        agreeing.append(_spec(row["name"], {**metadata, _RESTATED_AGI_LOWER: compiled}))
        moved = "0" if compiled == "-inf" else str(builder._as_bound(compiled) + 1.0)
        perturbed.append(_spec(row["name"], {**metadata, _RESTATED_AGI_LOWER: moved}))

    assert builder._unsupported_ledger_filter_metadata(tuple(agreeing)) == {}
    refused = builder._unsupported_ledger_filter_metadata(tuple(perturbed))
    assert len(refused) == len({spec.name for spec in perturbed})
    assert all(
        entry.startswith(_RESTATED_AGI_LOWER)
        and "disagrees with agi_lower_bound" in entry
        for entries in refused.values()
        for entry in entries
    )


def test_pinned_chronicle_feed_state_surface_compiles_no_unsupported_filters() -> None:
    """The same assertion against the real feed, when this machine has it.

    The pinned consumer-facts feed is a 164 MB restricted-free public
    aggregate export that no CI lane carries, so this runs only when
    ``MICROCOSM_US_CHRONICLE_FACTS`` points at it.
    ``experiments/us-labelled-filter-support/census_compiled_ledger_filters.py``
    surveys the same compile.

    This is the arm that meets real restated keys. Since the branch merged
    ``origin/main``,
    :func:`microcosm.build.ledger_targets._constraint_bound_filters` stamps the
    feed's AGI and qualifying-child universe constraints as
    ``ledger_filter_us:statutes/26/62#adjusted_gross_income_{lower,upper}_bound``
    and
    ``ledger_filter_us.tax.earned_income_credit_qualifying_children_lower_bound``,
    and 1,988 of the 31,066 state-surface specs carry one. Reverting either
    call site of :func:`_restated_ledger_filter_refusal` fails this assertion
    on exactly those 1,988.
    """

    feed = os.environ.get("MICROCOSM_US_CHRONICLE_FACTS", "")
    if not feed or not Path(feed).exists():
        pytest.skip(
            "set MICROCOSM_US_CHRONICLE_FACTS to the pinned consumer-facts feed"
        )

    builder = _load_builder_module()
    acs_release = _load_acs_local_release_module()
    registry, _substitutions = acs_release.state_admin_specs(
        feed, ["snap", "medicaid", "soi"], soi_mode="full"
    )
    specs = tuple(registry.specs)

    assert specs
    assert builder._unsupported_ledger_filter_metadata(specs) == {}
    assert not [
        spec
        for spec in specs
        if spec.family == "irs_soi"
        and builder._unsupported_soi_ledger_filters(spec.metadata)
    ]


def test_eitc_child_count_mask_supports_soi_child_groups() -> None:
    builder = _load_builder_module()
    counts = np.asarray([0, 1, 2, 3, 4], dtype=np.float64)

    assert np.array_equal(
        builder._eitc_child_count_mask(counts, "0"),
        np.asarray([True, False, False, False, False]),
    )
    assert np.array_equal(
        builder._eitc_child_count_mask(counts, "1"),
        np.asarray([False, True, False, False, False]),
    )
    assert np.array_equal(
        builder._eitc_child_count_mask(counts, "2"),
        np.asarray([False, False, True, False, False]),
    )
    assert np.array_equal(
        builder._eitc_child_count_mask(counts, "3plus"),
        np.asarray([False, False, False, True, True]),
    )
    assert np.array_equal(
        builder._eitc_child_count_mask(counts, "3+"),
        np.asarray([False, False, False, True, True]),
    )


def test_combined_household_values_unions_positive_person_support(small_frame) -> None:
    builder = _load_builder_module()

    variable_values = {
        "medicaid_enrolled": np.asarray([1.0, 1.0, 0.0, 0.0]),
        "chip_enrolled": np.asarray([1.0, 0.0, 1.0, 0.0]),
    }

    class FakeSimulation:
        def calculate(self, variable, *, period, map_to=None):
            assert period == builder.PERIOD
            assert map_to is None
            return variable_values[variable]

    person_entity = SimpleNamespace(key="person")
    system = SimpleNamespace(
        variables={
            variable: SimpleNamespace(entity=person_entity)
            for variable in variable_values
        }
    )

    values = builder._combined_household_values(
        frame=small_frame,
        simulation=FakeSimulation(),
        system=system,
        variables=("medicaid_enrolled", "chip_enrolled"),
        tax_unit_positions=np.asarray([], dtype=np.int64),
        positive_indicator=True,
    )
    assert np.array_equal(values, np.asarray([2.0, 1.0]))

    summed_values = builder._combined_household_values(
        frame=small_frame,
        simulation=FakeSimulation(),
        system=system,
        variables=("medicaid_enrolled", "chip_enrolled"),
        tax_unit_positions=np.asarray([], dtype=np.int64),
        positive_indicator=False,
    )
    assert np.array_equal(summed_values, np.asarray([3.0, 1.0]))


def test_combined_household_values_can_count_tax_unit_variable_on_people(
    small_frame,
) -> None:
    builder = _load_builder_module()

    mapped_values = {
        "assigned_aca_ptc": np.asarray([5_000.0, 5_000.0, 3_000.0, 0.0]),
        "is_aca_ptc_eligible": np.asarray([1.0, 0.0, 1.0, 1.0]),
    }

    class FakeSimulation:
        def calculate(self, variable, *, period, map_to=None):
            assert period == builder.PERIOD
            assert map_to == "person"
            return mapped_values[variable]

    system = SimpleNamespace(
        variables={
            "assigned_aca_ptc": SimpleNamespace(entity=SimpleNamespace(key="tax_unit")),
            "is_aca_ptc_eligible": SimpleNamespace(
                entity=SimpleNamespace(key="person")
            ),
        }
    )

    values = builder._combined_household_values(
        frame=small_frame,
        simulation=FakeSimulation(),
        system=system,
        variables=("assigned_aca_ptc",),
        tax_unit_positions=np.asarray([], dtype=np.int64),
        positive_indicator=True,
        map_to="person",
        filter_variable="is_aca_ptc_eligible",
    )

    assert np.array_equal(values, np.asarray([1.0, 1.0]))


def test_combined_household_values_threshold_count_keeps_domain_filter(
    small_frame,
) -> None:
    builder = _load_builder_module()

    mapped_values = {
        "selected_marketplace_plan_benchmark_ratio": np.asarray([0.8, 1.2, 0.7]),
        "assigned_aca_ptc": np.asarray([500.0, 500.0, 0.0]),
    }

    class FakeSimulation:
        def calculate(self, variable, *, period, map_to=None):
            assert period == builder.PERIOD
            assert map_to is None
            return mapped_values[variable]

    system = SimpleNamespace(
        variables={
            "selected_marketplace_plan_benchmark_ratio": SimpleNamespace(
                entity=SimpleNamespace(key="tax_unit")
            ),
            "assigned_aca_ptc": SimpleNamespace(entity=SimpleNamespace(key="tax_unit")),
        }
    )

    values = builder._combined_household_values(
        frame=small_frame,
        simulation=FakeSimulation(),
        system=system,
        variables=("selected_marketplace_plan_benchmark_ratio",),
        tax_unit_positions=np.asarray([0, 0, 1], dtype=np.int64),
        filter_variable="assigned_aca_ptc",
        less_than=1.0,
    )

    assert np.array_equal(values, np.asarray([1.0, 0.0]))


def test_release_gate_failures_are_not_unconditional() -> None:
    builder = _load_builder_module()
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder),
        initial_loss=10.0,
        final_loss=5.0,
    )

    assert builder._release_gate_failures(result, {"dropped_target_names": []}) == []

    assert builder._release_gate_failures(
        result,
        {"dropped_target_names": ["missing"]},
    ) == ["1 fiscal targets were not materialized."]

    skipped = SimpleNamespace(target=SimpleNamespace(name="skipped"), reason="bad")
    with_skipped = SimpleNamespace(
        skipped=(skipped,),
        diagnostics=_passing_critical_diagnostics(builder),
        initial_loss=10.0,
        final_loss=5.0,
    )
    assert builder._release_gate_failures(
        with_skipped,
        {"dropped_target_names": []},
    ) == ["1 fiscal targets were skipped by calibration."]

    worse = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder),
        initial_loss=5.0,
        final_loss=10.0,
    )
    assert builder._release_gate_failures(worse, {"dropped_target_names": []}) == [
        "Calibration final loss is worse than the initial loss (10.0 > 5.0)."
    ]


def test_release_gate_failures_include_target_profile_coverage() -> None:
    builder = _load_builder_module()
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder),
        initial_loss=10.0,
        final_loss=5.0,
    )
    target_profile_gate = builder.GateResult(
        name="target_profile_coverage",
        passed=False,
        failures=("medicaid_chip_enrollment: missing",),
    )

    assert builder._release_gate_failures(
        result,
        {"dropped_target_names": []},
        target_profile_gate,
    ) == [
        "Target profile coverage failed: medicaid_chip_enrollment: missing",
    ]


def test_release_gate_failures_include_health_input_signal() -> None:
    builder = _load_builder_module()
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder),
        initial_loss=10.0,
        final_loss=5.0,
    )
    health_input_gate = builder.GateResult(
        name="health_input_signal",
        passed=False,
        failures=("takes_up_aca_if_eligible: constant",),
    )

    assert builder._release_gate_failures(
        result,
        {"dropped_target_names": []},
        health_input_gate=health_input_gate,
    ) == [
        "Health input signal failed: takes_up_aca_if_eligible: constant",
    ]


def test_release_gate_failures_include_reported_coverage_vintage_signal() -> None:
    builder = _load_builder_module()
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder),
        initial_loss=10.0,
        final_loss=5.0,
    )
    reported_coverage_vintage_gate = builder.GateResult(
        name="reported_coverage_vintage_signal",
        passed=False,
        failures=(
            "has_medicaid_health_coverage_at_interview: source_year 2022 has 0 "
            "reporters over 54464 person rows — the vintage source lacks the "
            "at-interview recode (microcosm #720).",
        ),
    )

    assert builder._release_gate_failures(
        result,
        {"dropped_target_names": []},
        reported_coverage_vintage_gate=reported_coverage_vintage_gate,
    ) == [
        "Reported-coverage vintage signal failed: "
        "has_medicaid_health_coverage_at_interview: source_year 2022 has 0 "
        "reporters over 54464 person rows — the vintage source lacks the "
        "at-interview recode (microcosm #720).",
    ]


def test_reported_coverage_vintage_gate_receipt_is_written(tmp_path) -> None:
    builder = _load_builder_module()
    gate = builder.GateResult(
        name="reported_coverage_vintage_signal",
        passed=False,
        failures=(
            "has_medicaid_health_coverage_at_interview: vintage asec/2022 has 0 "
            "reporters over 54464 person rows (consistent with a source input "
            "lacking the at-interview recode, microcosm #720).",
        ),
        details={"min_vintage_rows": 5000, "vintages": {"asec/2022": {"rows": 54464}}},
    )
    release_dir = tmp_path / "releases" / "rid"

    path = builder._write_reported_coverage_vintage_gate_receipt(release_dir, gate)

    assert path == release_dir / builder.US_REPORTED_COVERAGE_VINTAGE_GATE_RECEIPT
    payload = json.loads(path.read_text())
    assert payload["gate"] == "reported_coverage_vintage_signal"
    assert payload["passed"] is False
    assert payload["failures"] == list(gate.failures)
    assert payload["details"]["vintages"]["asec/2022"]["rows"] == 54464
    # A receipt-only directory is not a certified release (#568): reruns under
    # the same id stay allowed.
    builder._refuse_certified_release_dir_reuse(release_dir)


def test_base_population_scale_gate_rejects_underweighted_base(small_frame) -> None:
    builder = _load_builder_module()

    gate = builder._base_population_scale_gate(small_frame)

    assert not gate.passed
    assert gate.name == "base_population_scale"
    assert gate.details["population"] == 6000.0
    assert "mass='conserve'" in gate.failures[0]


def test_base_population_scale_gate_accepts_national_scale_base(small_frame) -> None:
    builder = _load_builder_module()
    benchmark = builder.US_BASE_PERSON_POPULATION_BENCHMARK
    frame = small_frame.with_weights(
        "household",
        builder.Weights(
            values=np.asarray([benchmark / 4.0, benchmark / 4.0]),
            kind=WeightKind.DESIGN,
        ),
        mass=builder.MassChange(
            factor=benchmark / 6000.0,
            reason="test fixture national-scale base",
        ),
    )

    gate = builder._base_population_scale_gate(frame)

    assert gate.passed
    assert gate.details["population"] == benchmark
    assert gate.details["relative_error"] == 0.0


def test_base_population_mass_repair_rescales_to_census_benchmark(
    small_frame,
) -> None:
    builder = _load_builder_module()
    benchmark = builder.US_BASE_PERSON_POPULATION_BENCHMARK

    repaired, repair = builder._with_base_population_mass_repair(small_frame)

    assert repair["applied"]
    assert repair["method"] == "rescale_household_weights_to_census_person_population"
    assert repair["initial_population"] == 6000.0
    assert np.isclose(repair["factor"], benchmark / 6000.0)
    assert np.isclose(repair["repaired_population"], benchmark)
    assert np.isclose(float(repaired.resolve_weights("person").values.sum()), benchmark)
    assert repaired.mass_log[-1].entity == "household"
    assert (
        repaired.mass_log[-1].reason == builder.US_BASE_PERSON_POPULATION_REPAIR_REASON
    )

    gate = builder._base_population_scale_gate(repaired, mass_repair=repair)
    assert gate.passed
    assert gate.details["mass_repair"]["initial_population"] == 6000.0
    assert np.isclose(gate.details["mass_repair"]["factor"], benchmark / 6000.0)


def test_social_security_component_value_repair_uses_registry_targets(
    small_frame,
) -> None:
    builder = _load_builder_module()
    person = small_frame.table("person").copy()
    person["social_security_retirement"] = [1.0, 0.0, 2.0, 0.0]
    person["social_security_disability"] = [0.0, 3.0, 0.0, 1.0]
    person["social_security_dependents"] = [2.0, 0.0, 0.0, 1.0]
    person["social_security_survivors"] = [0.0, 1.0, 2.0, 0.0]
    frame = Frame(
        {
            "person": person,
            "household": small_frame.table("household").copy(),
        },
        small_frame.schema,
        {"household": small_frame.weights_for("household")},
    )
    targets = {
        "ssa_retirement_total": 10_000.0,
        "ssa_disability_total": 8_000.0,
        "ssa_dependents_total": 6_000.0,
        "ssa_survivors_total": 12_000.0,
    }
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
        for role, value in targets.items()
    )

    repaired, repair = builder._with_social_security_component_value_repair(
        frame,
        specs,
    )

    assert repair["applied"]
    weights = pd.Series(repaired.resolve_weights("person").values)
    for role, column in builder.US_SOCIAL_SECURITY_COMPONENT_TARGET_ROLES.items():
        total = float((repaired.table("person")[column] * weights).sum())
        assert np.isclose(total, targets[role])
        assert np.isclose(
            repair["components"][column]["repaired_estimate"],
            targets[role],
        )


def test_non_sch_d_cgd_value_repair_pins_the_aged_soi_fact(small_frame) -> None:
    builder = _load_builder_module()
    person = small_frame.table("person").copy()
    person["non_sch_d_capital_gains"] = [100.0, 0.0, 300.0, 0.0]
    frame = Frame(
        {
            "person": person,
            "household": small_frame.table("household").copy(),
        },
        small_frame.schema,
        {"household": small_frame.weights_for("household")},
    )
    # The REAL compiled spec name is the unsuffixed ledger source_record_id
    # (verified against a live v9.2 compile; PR #486 review finding 1).
    spec = TargetSpec(
        name="irs_soi.ty2023.table_1_4.all.capital_gain_distributions_amount",
        entity="household",
        value=500.0,
        measure="unused",
        period=builder.PERIOD,
        source="IRS SOI",
        metadata={"source_measure_id": "payment_amount", "aged_to": "2024"},
    )
    returns_decoy = TargetSpec(
        name="irs_soi.ty2023.table_1_4.all.capital_gain_distributions_returns",
        entity="household",
        value=3_209_131.0,
        measure="unused",
        period=builder.PERIOD,
        source="IRS SOI",
        metadata={"source_measure_id": "return_count"},
    )
    state_decoy = TargetSpec(
        name="irs_soi.ty2023.table_1_4.all.capital_gain_distributions_amount",
        entity="household",
        value=9.0,
        measure="unused",
        period=builder.PERIOD,
        source="IRS SOI",
        metadata={"source_measure_id": "payment_amount", "state_fips": "06"},
    )

    repaired, repair = builder._with_non_sch_d_cgd_value_repair(
        frame, (returns_decoy, spec, state_decoy)
    )

    assert repair["applied"]
    weights = pd.Series(repaired.resolve_weights("person").values)
    total = float((repaired.table("person")["non_sch_d_capital_gains"] * weights).sum())
    assert np.isclose(total, 500.0)
    assert np.isclose(repair["repaired_estimate"], 500.0)
    assert np.isclose(repair["factor"], repair["target"] / repair["initial_estimate"])
    assert repair["target_aged_to"] == "2024"
    assert "mean-reverting" in repair["reason"]

    with pytest.raises(RuntimeError, match="exactly one aged Table 1.4"):
        builder._with_non_sch_d_cgd_value_repair(frame, ())
    person_missing = small_frame.table("person").copy()
    frame_missing = Frame(
        {
            "person": person_missing,
            "household": small_frame.table("household").copy(),
        },
        small_frame.schema,
        {"household": small_frame.weights_for("household")},
    )
    with pytest.raises(RuntimeError, match="requires person column"):
        builder._with_non_sch_d_cgd_value_repair(frame_missing, (spec,))


def test_load_qrf_tail_concentration_exclusions(tmp_path) -> None:
    builder = _load_builder_module()
    assert builder._load_qrf_tail_concentration_exclusions(None) == {}
    good = tmp_path / "tail.json"
    good.write_text('{"estate_income": "tracked defect microcosm#481"}')
    assert builder._load_qrf_tail_concentration_exclusions(good) == {
        "estate_income": "tracked defect microcosm#481"
    }
    bad = tmp_path / "bad.json"
    bad.write_text('{"estate_income": "  "}')
    with pytest.raises(ValueError, match="non-empty reason"):
        builder._load_qrf_tail_concentration_exclusions(bad)
    notdict = tmp_path / "list.json"
    notdict.write_text("[1]")
    with pytest.raises(ValueError, match="JSON object"):
        builder._load_qrf_tail_concentration_exclusions(notdict)


def test_release_gate_failures_reject_positive_zero_support_targets() -> None:
    builder = _load_builder_module()
    result = SimpleNamespace(
        skipped=(),
        diagnostics=(
            SimpleNamespace(
                name=f"nation/irs/zero@{builder.PERIOD}",
                target=1_000.0,
                initial_estimate=0.0,
                final_estimate=0.0,
            ),
            SimpleNamespace(
                name=f"nation/irs/nonzero@{builder.PERIOD}",
                target=1_000.0,
                initial_estimate=10.0,
                final_estimate=20.0,
            ),
            *_passing_critical_diagnostics(builder),
        ),
        initial_loss=10.0,
        final_loss=5.0,
    )

    assert builder._release_gate_failures(result, {"dropped_target_names": []}) == [
        "1 positive fiscal targets have zero materialized support "
        f"(examples: nation/irs/zero@{builder.PERIOD})."
    ]


def test_release_gate_failures_reject_certified_o1_mortgage_overshoot() -> None:
    # microcosm#511 regression: certified O-1 shipped the Table 2.1 mortgage
    # amount row at +29.5% and no gate objected because mortgage was not in
    # the critical register. The exact shipped diagnostics must now fail the
    # release gate, and the expected post-remap fit (+6.9%) must pass.
    builder = _load_builder_module()
    row_name = (
        "irs_soi.ty2023.table_2_1.itemized_all_returns.all."
        "home_mortgage_interest_amount"
    )
    shipped_o1 = SimpleNamespace(
        name=f"{row_name}@{builder.PERIOD}",
        target=186_310_104_604.0,
        initial_estimate=344_449_138_996.0,
        final_estimate=241_268_995_041.0,
        relative_error=(241_268_995_041.0 - 186_310_104_604.0) / 186_310_104_604.0,
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_critical_surface(builder, shipped_o1),
        initial_loss=10.0,
        final_loss=5.0,
    )

    failures = builder._release_gate_failures(result, {"dropped_target_names": []})

    # Pin the overshoot arithmetic, not just the row identity: the missing-row
    # formatter also names the row and label, so a fixture slip that drops the
    # replacement instead of appending it must not satisfy this assertion.
    assert any(
        row_name in failure
        and "home mortgage interest deduction amount" in failure
        and "relative_error=0.294986" in failure
        and "exceeding 0.2" in failure
        for failure in failures
    ), failures

    passing = SimpleNamespace(
        skipped=(),
        diagnostics=_critical_surface(builder),
        initial_loss=10.0,
        final_loss=5.0,
    )
    assert builder._release_gate_failures(passing, {"dropped_target_names": []}) == []


def test_release_gate_failures_keep_cd_targets_diagnostic_by_default() -> None:
    builder = _load_builder_module()
    cd_spec = TargetSpec(
        name="irs_soi.ty2023.congressional_district_2022.all_returns."
        "ak_00.tax_exempt_interest_amount",
        entity="household",
        measure="tax_exempt_interest",
        value=1_000.0,
        source="fixture",
        family="irs_soi",
        metadata={
            "ledger_geography_level": "congressional_district",
            "congressional_district_geoid": "0200",
        },
    )
    cd_target = cd_spec.to_target()
    cd_row_name = f"{cd_spec.name}@{builder.PERIOD}"
    result = SimpleNamespace(
        skipped=(SimpleNamespace(target=cd_target, reason="missing column"),),
        diagnostics=(
            SimpleNamespace(
                name=cd_row_name,
                target=1_000.0,
                initial_estimate=0.0,
                final_estimate=0.0,
            ),
            *_passing_critical_diagnostics(builder),
        ),
        problem=SimpleNamespace(
            names=(cd_row_name,),
            targets=(cd_target,),
        ),
        initial_loss=10.0,
        final_loss=5.0,
    )
    compilation = {
        "dropped_target_names": [cd_spec.name],
        "gate_congressional_district_targets": False,
        "diagnostic_only_dropped_target_names": [cd_spec.name],
    }

    assert builder._release_gate_failures(result, compilation) == []

    gated_compilation = {
        **compilation,
        "gate_congressional_district_targets": True,
    }

    assert builder._release_gate_failures(result, gated_compilation) == [
        "1 fiscal targets were not materialized.",
        "1 fiscal targets were skipped by calibration.",
        "1 positive fiscal targets have zero materialized support "
        f"(examples: {cd_row_name}).",
    ]


def test_builder_contains_publisher_cd_exclusions_from_real_registry() -> None:
    from collections import UserDict
    from dataclasses import replace

    from microcosm.build.ledger_targets import (
        LedgerTargetReference,
        compile_ledger_target_references,
    )
    from microcosm.data.contract import (
        _check_us_critical_target_fit,
        _is_congressional_district_layout_target,
    )
    from microcosm.data.us_critical_targets import is_congressional_district_target

    builder = _load_builder_module()
    source_record_id = (
        "irs_soi.ty2023.table_1_4.congressional_district_2022.al_01."
        "medical_expense_amount"
    )
    fact = {
        "aggregate_fact_key": "ledger.aggregate_fact.v2:cd-fixture",
        "legacy_fact_key": "ledger.fact.v1:cd-fixture",
        "lineage": {
            "source_record_id": source_record_id,
            "source_cell_keys": ["ledger.source_cell.v1:cd-fixture"],
            "source_row_keys": [],
        },
        "value": 100.0,
        "period": {"type": "tax_year", "value": 2023},
        "geography": {
            "level": "congressional_district",
            "id": "5001700US0101",
            "name": "Alabama District 1",
            "vintage": "2022",
        },
        "entity": {"name": "tax_unit", "role": "filing_unit"},
        "observed_measure": {
            "source_name": "irs_soi",
            "source_table": "Publication 1304 Table 1.4",
            "source_measure_id": "medical_expense_amount",
            "source_concept": "irs_soi.medical_expense_amount",
            "unit": "usd",
        },
        "concept_alignment": {
            "source_concept": "irs_soi.medical_expense_amount",
            "canonical_concept": "irs_soi.medical_expense_amount",
            "relation": "exact",
            "authority": "policyengine-ledger",
            "legal_vintage": "tax_year_2023",
        },
        "aggregation": {"method": "sum"},
        "source": {
            "source_name": "irs_soi",
            "source_table": "Publication 1304 Table 1.4",
            "source_file": "fixture.xlsx",
            "url": "https://www.irs.gov/",
            "vintage": "tax_year_2023",
        },
        "dimensions": {},
        "universe_constraints": {"domain": "all_individual_income_tax_returns"},
        "layout": {
            "record_set_id": "irs_soi.ty2023.table_1_4.cd_fixture",
            "groupby_dimension": "irs_soi.congressional_district",
            "groupby_value_id": "al_01",
            "measure_id": "medical_expense_amount",
        },
    }
    reference = LedgerTargetReference(
        name=(
            "irs_soi.ty2023.table_1_4.congressional_district_2022.al_01."
            "medical_expense_amount"
        ),
        ledger_source_record_id=source_record_id,
        entity="household",
        measure="medical_expense",
        period=builder.PERIOD,
        family="irs_soi",
        metadata={
            "target_role": "medical_expense_deduction_total",
            "geography_scope": "congressional_district",
            "congressional_district_geoid": "0101",
        },
    )
    compiled = compile_ledger_target_references([fact], [reference], country="us")
    (compiled_spec,) = compiled.specs

    evidence = {
        "layout": (
            "ledger_layout_groupby_dimension",
            "irs_soi.congressional_district",
        ),
        "source": (
            "ledger_source_record_id",
            "fixture.congressional_district_01",
        ),
        "level": ("ledger_geography_level", "congressional_district"),
        "scope": ("geography_scope", "congressional_district"),
        "geoid": ("congressional_district_geoid", "0101"),
        "name": (None, None),
    }
    metadata_evidence_keys = {key for key, _ in evidence.values() if key is not None}
    assert {key: compiled_spec.metadata[key] for key in metadata_evidence_keys} == {
        "ledger_layout_groupby_dimension": "irs_soi.congressional_district",
        "ledger_source_record_id": source_record_id,
        "ledger_geography_level": "congressional_district",
        "geography_scope": "congressional_district",
        "congressional_district_geoid": "0101",
    }

    cd_specs = []
    for label, (metadata_key, metadata_value) in evidence.items():
        metadata = {
            key: value
            for key, value in compiled_spec.metadata.items()
            if key not in metadata_evidence_keys
        }
        if metadata_key is not None:
            metadata[metadata_key] = metadata_value
        name = f"other.table_1_4.all.cd_{label}_amount"
        if label == "name":
            name = "other.table_1_4.congressional_district_name.bad_amount"
        cd_specs.append(replace(compiled_spec, name=name, metadata=metadata))

    control = replace(
        compiled_spec,
        name="other.table_1_4.all.non_cd_control_amount",
        metadata={
            key: value
            for key, value in compiled_spec.metadata.items()
            if key not in metadata_evidence_keys
        },
    )
    registry = TargetRegistry((*cd_specs, control), country="us")
    publisher_rows = [
        {"name": builder._target_row_name(spec), "metadata": spec.metadata}
        for spec in registry.specs
    ]
    builder_excluded = {
        builder._target_row_name(spec)
        for spec in registry.specs
        if builder._target_is_congressional_district(spec)
    }
    publisher_excluded = {
        str(row["name"])
        for row in publisher_rows
        if _is_congressional_district_layout_target(row)
    }
    expected_excluded = {builder._target_row_name(spec) for spec in cd_specs}

    assert builder_excluded == publisher_excluded == expected_excluded
    assert len(builder_excluded) == len(publisher_excluded) == 6
    assert not builder._target_is_congressional_district(control)
    assert not _is_congressional_district_layout_target(publisher_rows[-1])
    assert not is_congressional_district_target(123, None)
    assert is_congressional_district_target(
        "ordinary",
        UserDict({"geography_scope": "congressional_district"}),
    )

    diagnostics = tuple(
        SimpleNamespace(
            name=builder._target_row_name(spec),
            target=100.0,
            initial_estimate=100.0,
            final_estimate=100.0 if spec is control else 200.0,
            relative_error=0.0 if spec is control else 1.0,
        )
        for spec in registry.specs
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder) + diagnostics,
        problem=SimpleNamespace(
            names=tuple(builder._target_row_name(spec) for spec in registry.specs),
            targets=tuple(spec.to_target() for spec in registry.specs),
        ),
        initial_loss=10.0,
        final_loss=5.0,
    )
    assert (
        builder._release_gate_failures(
            result,
            {"dropped_target_names": []},
            target_registry=registry,
        )
        == []
    )

    diagnostics_by_name = {
        diagnostic.name: diagnostic
        for diagnostic in (*_passing_critical_diagnostics(builder), *diagnostics)
    }
    specs_by_name = {builder._target_row_name(spec): spec for spec in registry.specs}
    publisher_diagnostics = {
        "targets": [
            {
                "name": diagnostic.name,
                "target": diagnostic.target,
                "final_estimate": diagnostic.final_estimate,
                "relative_error": diagnostic.relative_error,
                "metadata": dict(
                    getattr(specs_by_name.get(diagnostic.name), "metadata", {})
                ),
                "registry": {
                    "family": getattr(
                        specs_by_name.get(diagnostic.name),
                        "family",
                        "",
                    )
                },
            }
            for diagnostic in diagnostics_by_name.values()
        ]
    }
    publisher_failures: list[str] = []
    _check_us_critical_target_fit(publisher_diagnostics, publisher_failures)
    assert publisher_failures == []


def test_release_gate_failures_reject_bad_critical_target_fit() -> None:
    builder = _load_builder_module()
    result = SimpleNamespace(
        skipped=(),
        diagnostics=(
            SimpleNamespace(
                name=(
                    "irs_soi.ty2022.historic_table_2.us.all."
                    f"income_tax_liability_amount@{builder.PERIOD}"
                ),
                target=2_105_345_646_000.0,
                initial_estimate=2_000_000_000_000.0,
                final_estimate=735_173_331_468.564,
                relative_error=0.0,
            ),
            *_passing_critical_diagnostics(builder)[1:],
        ),
        initial_loss=10.0,
        final_loss=5.0,
    )

    failures = builder._release_gate_failures(
        result,
        {"dropped_target_names": []},
    )

    assert len(failures) == 2
    assert "stale relative_error" in failures[0]
    assert (
        "federal income tax after nonrefundable credits (Form 1040 line 22)"
        in failures[1]
    )
    assert "relative_error=-0.650806" in failures[1]


def test_release_gate_failures_reject_missing_critical_targets() -> None:
    builder = _load_builder_module()
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder)[1:],
        initial_loss=10.0,
        final_loss=5.0,
    )

    failures = builder._release_gate_failures(
        result,
        {"dropped_target_names": []},
    )

    # The requirement names the Historic Table 2 US row of tax year 2022 and
    # of tax year 2023 (a release carries one, microcosm#1760), so the gate
    # names the requirement.
    assert failures == [
        "Critical fiscal target requirement 'federal_income_tax_amount' "
        "(federal income tax after nonrefundable credits (Form 1040 line 22)) "
        "is missing from calibration diagnostics."
    ]


def test_builder_critical_register_covers_publish_contract() -> None:
    from microcosm.data.contract import _US_CRITICAL_TARGET_FIT_REQUIREMENTS

    builder = _load_builder_module()
    publish_by_id = {
        requirement.requirement_id: requirement
        for requirement in _US_CRITICAL_TARGET_FIT_REQUIREMENTS
    }
    builder_by_id = {
        requirement.requirement_id: requirement
        for requirement in builder.US_CRITICAL_TARGET_FIT_REQUIREMENTS
    }
    table_builder = builder.US_SOI_TABLE_1_4_NATIONAL_DOLLAR_FIT_REQUIREMENT
    interim_builder = {
        requirement.requirement_id: requirement
        for requirement in builder.US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS
    }
    table_ids = {table_builder.requirement_id, *interim_builder}

    assert set(builder_by_id) >= set(publish_by_id) - table_ids
    for requirement_id, publish in publish_by_id.items():
        if requirement_id == table_builder.requirement_id:
            _assert_table_requirement_matches_shared(table_builder, publish)
            continue
        if requirement_id in interim_builder:
            _assert_table_requirement_matches_shared(
                interim_builder[requirement_id], publish
            )
            continue
        built = builder_by_id[requirement_id]
        assert built.max_abs_relative_error <= publish.max_abs_relative_error
        assert set(built.names) >= set(publish.names)
        assert set(built.families) >= set(publish.families)
        assert set(built.target_roles) >= set(publish.target_roles)
        assert set(built.name_substrings) >= set(publish.name_substrings)
        assert set(built.name_suffixes) >= set(publish.name_suffixes)
        if not publish.allow_incumbent_improvement:
            assert not built.allow_incumbent_improvement


def test_builder_anti_drift_guard_rejects_any_prefix_narrowing() -> None:
    from dataclasses import replace

    from microcosm.data.contract import _US_CRITICAL_TARGET_FIT_REQUIREMENTS

    builder = _load_builder_module()
    table_builder = builder.US_SOI_TABLE_1_4_NATIONAL_DOLLAR_FIT_REQUIREMENT
    shared = next(
        requirement
        for requirement in _US_CRITICAL_TARGET_FIT_REQUIREMENTS
        if requirement.requirement_id == table_builder.requirement_id
    )
    narrowed = replace(
        table_builder,
        accepted_name_prefixes=("any-prefix-narrows-a-conjunctive-selector.",),
    )

    with pytest.raises(AssertionError):
        _assert_table_requirement_matches_shared(narrowed, shared)


def test_builder_behaviorally_contains_publisher_critical_rejections() -> None:
    builder = _load_builder_module()

    def row(
        name: str,
        *,
        target: float,
        final_estimate: float,
        relative_error: float | None,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            name=name,
            target=target,
            initial_estimate=target,
            final_estimate=final_estimate,
            relative_error=relative_error,
        )

    exact = row(
        "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount@2024",
        target=100.0,
        final_estimate=200.0,
        relative_error=1.0,
    )
    alias_spec = TargetSpec(
        name="adversarial_income_tax_alias",
        entity="household",
        measure="income_tax",
        value=100.0,
        period=builder.PERIOD,
        source="fixture",
        family="irs_soi",
        metadata={"target_role": "federal_income_tax_total"},
    )
    semantic_alias = row(
        builder._target_row_name(alias_spec),
        target=100.0,
        final_estimate=200.0,
        relative_error=1.0,
    )
    table_pattern = row(
        "other.table_1_4.all.bad_amount@2024",
        target=100.0,
        final_estimate=200.0,
        relative_error=1.0,
    )
    missing_error = row(
        "irs_soi.ty2023.table_1_4.all.adversarial_amount@2024",
        target=100.0,
        final_estimate=100.0,
        relative_error=None,
    )
    nonfinite_target = row(
        "other.table_1_4.all.nonfinite_target_amount@2024",
        target=float("nan"),
        final_estimate=100.0,
        relative_error=float("nan"),
    )
    nonfinite_final = row(
        "other.table_1_4.all.nonfinite_final_amount@2024",
        target=100.0,
        final_estimate=float("inf"),
        relative_error=float("inf"),
    )
    nonfinite_recorded = row(
        "other.table_1_4.all.nonfinite_recorded_amount@2024",
        target=100.0,
        final_estimate=100.0,
        relative_error=float("nan"),
    )
    incumbent_escape = row(
        "irs_soi.ty2022.historic_table_2.us.all.itemized_deductions_amount@2024",
        target=100.0,
        final_estimate=125.0,
        relative_error=0.25,
    )
    incumbent = {
        incumbent_escape.name: {
            "target": 100.0,
            "final_estimate": 300.0,
        }
    }
    # Round-2 boundary: np.isclose's additive rtol+atol formula accepts this
    # 1.05e-9 stale delta at |computed|=0.1; math.isclose (the publish
    # contract's predicate) rejects it. Both gates must reject.
    narrowly_stale = row(
        "other.table_1_4.all.round2_stale_amount@2024",
        target=100.0,
        final_estimate=110.0,
        relative_error=0.10000000105000001,
    )
    # allow_incumbent_improvement=True requirement pushed just past the 0.25
    # improvement hard stop: improving on the incumbent must not save it.
    beyond_hard_stop_final = 125.0000001
    beyond_hard_stop = row(
        "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount@2024",
        target=100.0,
        final_estimate=beyond_hard_stop_final,
        relative_error=(beyond_hard_stop_final - 100.0) / 100.0,
    )
    beyond_hard_stop_incumbent = {
        beyond_hard_stop.name: {
            "target": 100.0,
            "final_estimate": 300.0,
        }
    }
    cases = (
        ("exact name", exact, (), None),
        ("family and role alias", semantic_alias, (alias_spec,), None),
        ("Table 1.4 substring and suffix", table_pattern, (), None),
        ("missing recorded relative error", missing_error, (), None),
        ("non-finite target", nonfinite_target, (), None),
        ("non-finite final estimate", nonfinite_final, (), None),
        ("non-finite recorded error", nonfinite_recorded, (), None),
        ("incumbent improvement disallowed by law", incumbent_escape, (), incumbent),
        ("narrowly stale recorded error", narrowly_stale, (), None),
        (
            "improvement past the 0.25 hard stop",
            beyond_hard_stop,
            (),
            beyond_hard_stop_incumbent,
        ),
    )

    baseline_builder, baseline_publisher = _critical_contract_failures(
        builder,
        _passing_critical_diagnostics(builder),
    )
    assert baseline_publisher == baseline_builder == []

    for label, adversarial, specs, incumbent_rows in cases:
        builder_failures, publisher_failures = _critical_contract_failures(
            builder,
            _critical_surface(builder, adversarial),
            specs=specs,
            incumbent=incumbent_rows,
        )
        assert any(adversarial.name in failure for failure in publisher_failures), label
        assert any(adversarial.name in failure for failure in builder_failures), label

    # Pass-side boundaries, asserted on BOTH consumers so drift in either
    # direction trips the battery:
    # a 0.9e-9 stale delta is inside math.isclose tolerance;
    within_tolerance = row(
        "other.table_1_4.all.round2_within_tolerance_amount@2024",
        target=100.0,
        final_estimate=110.0,
        relative_error=0.1000000009,
    )
    # an allow-enabled row exactly AT the 0.25 hard stop, improving on a 2.0
    # incumbent, legitimately passes via incumbent improvement on both sides.
    at_hard_stop = row(
        "irs_soi.ty2022.historic_table_2.us.all.income_tax_liability_amount@2024",
        target=100.0,
        final_estimate=125.0,
        relative_error=0.25,
    )
    at_hard_stop_incumbent = {
        at_hard_stop.name: {"target": 100.0, "final_estimate": 300.0}
    }
    for label, passing, incumbent_rows in (
        ("narrowly stale within shared tolerance", within_tolerance, None),
        (
            "improvement exactly at the 0.25 hard stop",
            at_hard_stop,
            at_hard_stop_incumbent,
        ),
    ):
        builder_failures, publisher_failures = _critical_contract_failures(
            builder,
            _critical_surface(builder, passing),
            incumbent=incumbent_rows,
        )
        assert not any(passing.name in failure for failure in publisher_failures), label
        assert not any(passing.name in failure for failure in builder_failures), label


def test_builder_critical_gate_matches_publish_role_aliases() -> None:
    builder = _load_builder_module()
    alias_spec = TargetSpec(
        name="irs_soi.ty2023.table_1_2.all_returns.all."
        "total_itemized_deductions_amount",
        entity="household",
        measure="itemized_deductions",
        value=100.0,
        period=builder.PERIOD,
        source="fixture",
        family="irs_soi",
        metadata={"target_role": "itemized_deduction_total"},
    )
    alias_diagnostic = SimpleNamespace(
        name=f"{alias_spec.name}@{alias_spec.period}",
        target=100.0,
        initial_estimate=100.0,
        final_estimate=150.0,
        relative_error=0.5,
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder) + (alias_diagnostic,),
        problem=SimpleNamespace(
            names=(alias_diagnostic.name,),
            targets=(alias_spec.to_target(),),
        ),
        initial_loss=10.0,
        final_loss=5.0,
    )
    registry = TargetRegistry((alias_spec,), country="us")

    failures = builder._release_gate_failures(
        result,
        {"dropped_target_names": []},
        target_registry=registry,
    )

    assert len(failures) == 1
    assert "total_itemized_deductions_amount@2024" in failures[0]
    assert "relative_error=0.5" in failures[0]
    assert "exceeding 0.15" in failures[0]


def test_builder_critical_gate_rejects_medical_incumbent_escape() -> None:
    builder = _load_builder_module()
    medical_name = (
        "irs_soi.ty2022.historic_table_2.us.all."
        f"medical_dental_expense_amount@{builder.PERIOD}"
    )
    # Past the row's own absolute cap (medical sits at the adjudicated 0.25
    # bound, 2026-07-22): even improving on the incumbent never passes it.
    diagnostics = tuple(
        SimpleNamespace(
            **{
                **vars(diagnostic),
                "final_estimate": 104_000_000_000.0,
                "relative_error": 0.3,
            }
        )
        if diagnostic.name == medical_name
        else diagnostic
        for diagnostic in _passing_critical_diagnostics(builder)
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=diagnostics,
        initial_loss=10.0,
        final_loss=5.0,
    )

    failures = builder._release_gate_failures(
        result,
        {"dropped_target_names": []},
        incumbent_diagnostics={
            medical_name: {
                "target": 80_000_000_000.0,
                "final_estimate": 240_000_000_000.0,
            }
        },
    )

    assert len(failures) == 1
    assert "medical_dental_expense_amount@2024" in failures[0]
    assert "relative_error=0.3" in failures[0]


def test_fiscal_target_loss_weights_ignore_roles_and_geography() -> None:
    builder = _load_builder_module()
    registry = TargetRegistry(
        (
            TargetSpec(
                name="national_critical_role",
                entity="household",
                measure="national_critical_role",
                value=100.0,
                source="fixture",
                metadata={"target_role": "federal_income_tax_total"},
            ),
            TargetSpec(
                name="state_role_row",
                entity="household",
                measure="state_role_row",
                value=100.0,
                source="fixture",
                metadata={"state_fips": "06", "target_role": "tanf_total"},
            ),
            TargetSpec(
                name="ordinary_distribution_row",
                entity="household",
                measure="ordinary_distribution_row",
                value=100.0,
                source="fixture",
            ),
        ),
        country="us",
    )

    weights = builder._fiscal_target_loss_weights(registry)

    assert weights.shape == (3,)
    assert weights.mean() == 1.0
    assert np.array_equal(weights, np.ones(3))


def test_fiscal_target_loss_weights_hold_concept_budget_when_geography_expands() -> (
    None
):
    builder = _load_builder_module()

    def spec(name: str, value: float, **metadata: str) -> TargetSpec:
        return TargetSpec(
            name=name,
            entity="household",
            measure=metadata.get("variable", "amount"),
            value=value,
            source="fixture",
            metadata={
                "source_measure_id": "amount",
                "source_period": "2024",
                "target_role": "fixture_distribution",
                "measure_mode": "sum",
                **metadata,
            },
        )

    national_income_tax = spec(
        "income_tax_national",
        100.0,
        variable="income_tax",
        ledger_geography_level="country",
        ledger_geography_id="0100000US",
    )
    ctc_national = spec(
        "ctc_national",
        400.0,
        variable="ctc",
        ledger_geography_level="country",
        ledger_geography_id="0100000US",
    )
    ctc_cd_1 = spec(
        "ctc_cd_1",
        100.0,
        variable="ctc",
        ledger_geography_level="congressional_district",
        ledger_geography_id="5001700US0101",
        ledger_geography_name="Alabama Congressional District 1",
        congressional_district_geoid="0101",
        state_fips="01",
    )
    ctc_cd_2 = spec(
        "ctc_cd_2",
        100.0,
        variable="ctc",
        ledger_geography_level="congressional_district",
        ledger_geography_id="5001700US0102",
        ledger_geography_name="Alabama Congressional District 2",
        congressional_district_geoid="0102",
        state_fips="01",
    )

    base_weights = builder._fiscal_target_loss_weights(
        TargetRegistry((national_income_tax, ctc_national), country="us")
    )
    one_child_weights = builder._fiscal_target_loss_weights(
        TargetRegistry(
            (national_income_tax, ctc_national, ctc_cd_1),
            country="us",
        )
    )
    two_child_weights = builder._fiscal_target_loss_weights(
        TargetRegistry(
            (national_income_tax, ctc_national, ctc_cd_1, ctc_cd_2),
            country="us",
        )
    )

    assert np.isclose(base_weights[1] / base_weights.sum(), 2 / 3)
    assert np.isclose(
        one_child_weights[2:].sum() / one_child_weights.sum(),
        two_child_weights[2:].sum() / two_child_weights.sum(),
    )
    assert two_child_weights[1] > two_child_weights[2:].sum()
    assert two_child_weights[2] == two_child_weights[3]


def test_fiscal_target_loss_weights_budget_unparented_cd_rows_by_concept() -> None:
    builder = _load_builder_module()

    def cd_spec(name: str, geoid: str) -> TargetSpec:
        return TargetSpec(
            name=name,
            entity="household",
            measure="tax_filer_individual_count",
            value=100.0,
            source="fixture",
            metadata={
                "source_measure_id": "tax_filer_individual_count",
                "source_period": "2023",
                "target_role": "soi_fiscal_distribution",
                "variable": "tax_filer_individual_count",
                "source_variable": "tax_filer_individual_count",
                "measure_mode": "sum",
                "ledger_geography_level": "congressional_district",
                "ledger_geography_id": f"5001700US{geoid}",
                "ledger_geography_name": f"Congressional District {geoid}",
                "congressional_district_geoid": geoid,
                "state_fips": geoid[:2],
            },
        )

    comparison = TargetSpec(
        name="comparison_amount",
        entity="household",
        measure="adjusted_gross_income",
        value=100.0,
        source="fixture",
        metadata={
            "source_measure_id": "adjusted_gross_income",
            "source_period": "2023",
            "target_role": "soi_fiscal_distribution",
            "variable": "adjusted_gross_income",
            "source_variable": "adjusted_gross_income",
            "measure_mode": "sum",
        },
    )
    one_cd_registry = TargetRegistry(
        (comparison, cd_spec("cd_1", "0101")), country="us"
    )
    many_cd_registry = TargetRegistry(
        (
            comparison,
            cd_spec("cd_1", "0101"),
            cd_spec("cd_2", "0102"),
            cd_spec("cd_3", "0103"),
            cd_spec("cd_4", "0104"),
        ),
        country="us",
    )

    one_cd_weights = builder._fiscal_target_loss_weights(one_cd_registry)
    many_cd_weights = builder._fiscal_target_loss_weights(many_cd_registry)

    assert np.isclose(one_cd_weights[1:].sum() / one_cd_weights.sum(), 0.5)
    assert np.isclose(many_cd_weights[1:].sum() / many_cd_weights.sum(), 0.5)
    assert np.allclose(many_cd_weights[1:], many_cd_weights[1])


def test_fiscal_target_loss_weights_scale_by_sqrt_value_within_basis() -> None:
    builder = _load_builder_module()
    registry = TargetRegistry(
        (
            TargetSpec(
                name="amount_small",
                entity="household",
                measure="amount_small",
                value=100.0,
                source="fixture",
                metadata={"source_measure_id": "payment_amount"},
            ),
            TargetSpec(
                name="amount_large",
                entity="household",
                measure="amount_large",
                value=300.0,
                source="fixture",
                metadata={"source_measure_id": "payment_amount"},
            ),
            TargetSpec(
                name="returns_small",
                entity="household",
                measure="returns_small",
                value=10.0,
                source="fixture",
                metadata={
                    "source_measure_id": "income_tax_liability_returns",
                    "measure_mode": "indicator_sum",
                },
            ),
            TargetSpec(
                name="returns_large",
                entity="household",
                measure="returns_large",
                value=30.0,
                source="fixture",
                metadata={
                    "source_measure_id": "ctc_claims",
                    "measure_mode": "indicator_sum",
                },
            ),
        ),
        country="us",
    )

    weights = builder._fiscal_target_loss_weights(registry)

    assert weights.mean() == 1.0
    assert np.isclose(weights[1] / weights[0], np.sqrt(3.0))
    assert np.isclose(weights[3] / weights[2], np.sqrt(3.0))
    assert weights[0] == weights[2]
    assert weights[1] == weights[3]


def test_fiscal_target_loss_weights_apply_family_multipliers() -> None:
    builder = _load_builder_module()
    registry = TargetRegistry(
        (
            TargetSpec(
                name="snap_state_row",
                entity="household",
                measure="snap_state_row",
                value=100.0,
                source="fixture",
                family="usda_snap",
                metadata={"source_measure_id": "payment_amount"},
            ),
            TargetSpec(
                name="ordinary_amount_row",
                entity="household",
                measure="ordinary_amount_row",
                value=100.0,
                source="fixture",
                family="other_family",
                metadata={"source_measure_id": "payment_amount"},
            ),
        ),
        country="us",
    )

    base_weights = builder._fiscal_target_loss_weights(registry)
    boosted_weights = builder._fiscal_target_loss_weights(registry, {"usda_snap": 8.0})

    assert np.isclose(boosted_weights.mean(), 1.0)
    assert np.isclose(
        boosted_weights[0] / boosted_weights[1],
        8.0 * base_weights[0] / base_weights[1],
    )

    with pytest.raises(ValueError, match="matches no compiled target"):
        builder._fiscal_target_loss_weights(registry, {"missing_family": 2.0})


def test_fiscal_target_loss_weights_split_evenly_between_amount_and_count() -> None:
    builder = _load_builder_module()
    registry = TargetRegistry(
        (
            TargetSpec(
                name="amount_small",
                entity="household",
                measure="amount_small",
                value=100.0,
                source="fixture",
                metadata={"source_measure_id": "payment_amount"},
            ),
            TargetSpec(
                name="amount_large",
                entity="household",
                measure="amount_large",
                value=300.0,
                source="fixture",
                metadata={"source_measure_id": "payment_amount"},
            ),
            TargetSpec(
                name="returns",
                entity="household",
                measure="returns",
                value=10.0,
                source="fixture",
                metadata={
                    "source_measure_id": "ctc_claims",
                    "measure_mode": "indicator_sum",
                },
            ),
        ),
        country="us",
    )

    weights = builder._fiscal_target_loss_weights(registry)
    bases = np.asarray(
        [builder._fiscal_target_value_basis(spec) for spec in registry.specs],
        dtype=object,
    )

    assert weights.mean() == 1.0
    assert weights[bases == "amount"].sum() == weights[bases == "count"].sum()
    assert np.isclose(weights[1] / weights[0], np.sqrt(3.0))


def test_fiscal_target_loss_weights_floor_zero_subunit_and_abs_values() -> None:
    builder = _load_builder_module()
    registry = TargetRegistry(
        (
            TargetSpec(
                name="zero",
                entity="household",
                measure="zero",
                value=0.0,
                source="fixture",
                metadata={"source_measure_id": "payment_amount"},
            ),
            TargetSpec(
                name="subunit",
                entity="household",
                measure="subunit",
                value=0.25,
                source="fixture",
                metadata={"source_measure_id": "payment_amount"},
            ),
            TargetSpec(
                name="negative",
                entity="household",
                measure="negative",
                value=-9.0,
                source="fixture",
                signed=True,
                metadata={"source_measure_id": "payment_amount"},
            ),
        ),
        country="us",
    )

    weights = builder._fiscal_target_loss_weights(registry)

    assert weights.mean() == 1.0
    assert weights[0] == weights[1]
    assert np.isclose(weights[2] / weights[0], 3.0)


def test_fiscal_target_value_basis_uses_only_amount_and_count() -> None:
    builder = _load_builder_module()
    amount = TargetSpec(
        name="amount",
        entity="household",
        measure="amount",
        value=100.0,
        source="fixture",
        metadata={"source_measure_id": "payment_amount"},
    )
    return_count = TargetSpec(
        name="return_count",
        entity="household",
        measure="return_count",
        value=100.0,
        source="fixture",
        metadata={
            "source_measure_id": "ctc_claims",
            "measure_mode": "indicator_sum",
        },
    )
    person_count = TargetSpec(
        name="person_count",
        entity="household",
        measure="person_count",
        value=100.0,
        source="fixture",
        metadata={
            "measure_mode": "indicator_sum",
            "source_measure_id": "aptc_recipients",
            "target_role": "aca_ptc_recipients",
            "indicator_map_to": "person",
        },
    )
    bronze_count = TargetSpec(
        name="bronze_count",
        entity="household",
        measure="bronze_count",
        value=100.0,
        source="fixture",
        metadata={
            "measure_mode": "less_than_indicator_sum",
            "source_measure_id": "bronze_aptc_consumers",
            "target_role": "aca_bronze_aptc_consumers",
        },
    )

    assert builder._fiscal_target_value_basis(amount) == "amount"
    assert builder._fiscal_target_value_basis(return_count) == "count"
    assert builder._fiscal_target_value_basis(person_count) == "count"
    assert builder._fiscal_target_value_basis(bronze_count) == "count"


def test_release_calibration_diagnostics_include_gate_failures(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    captured: dict[str, object] = {}

    def fake_write_calibration_diagnostics(
        result, path, *, target_registry, build, target_surface
    ):
        captured["result"] = result
        captured["path"] = path
        captured["target_registry"] = target_registry
        captured["build"] = build
        captured["target_surface"] = target_surface
        return SimpleNamespace(
            status="available",
            path=path,
            schema_version=8,
            sha256="d" * 64,
        )

    monkeypatch.setattr(
        builder, "write_calibration_diagnostics", fake_write_calibration_diagnostics
    )
    result = SimpleNamespace()
    registry = TargetRegistry((), country="us")
    profile_gate = SimpleNamespace(passed=True, failures=(), details={"n": 1})
    health_gate = SimpleNamespace(passed=True, failures=(), details={"n": 2})
    base_population_gate = SimpleNamespace(
        passed=True,
        failures=(),
        details={"population": 334_200_000.0},
    )

    builder._write_release_calibration_diagnostics(
        result=result,
        target_surface={"sha256": "b" * 64, "n_targets": 1},
        release_dir=tmp_path,
        registry=registry,
        base_dataset_sha256="base-sha",
        compilation={"dropped_target_names": []},
        target_profile_gate=profile_gate,
        health_input_gate=health_gate,
        base_population_gate=base_population_gate,
        support_value_repairs={"social_security_components": {"applied": True}},
        audit_export_targets=False,
        gate_failures=["ctc failed"],
        timing={
            "target_compilation_seconds": 1.25,
            "calibration_seconds": 2.5,
        },
    )

    assert captured["path"] == tmp_path / "calibration_diagnostics.json"
    assert captured["target_surface"] == {"sha256": "b" * 64, "n_targets": 1}
    build = captured["build"]
    assert build["base_dataset_sha256"] == "base-sha"
    assert build["target_loss_weighting"].endswith("_cap_100pct")
    assert build["target_loss_cap"] == 1.0
    assert build["release_gates"] == {
        "passed": False,
        "failures": ["ctc failed"],
    }
    assert build["health_input_signal"] == {
        "passed": True,
        "failures": [],
        "details": {"n": 2},
    }
    assert build["base_population_scale"] == {
        "passed": True,
        "failures": [],
        "details": {"population": 334_200_000.0},
    }
    assert build["support_value_repairs"] == {
        "social_security_components": {"applied": True}
    }
    assert build["timing"] == {
        "target_compilation_seconds": 1.25,
        "calibration_seconds": 2.5,
    }


def _write_release_diagnostics_with_nan_final_loss(small_frame, tmp_path) -> Path:
    """Write release diagnostics for a one-target US registry with a NaN loss."""

    builder = _load_builder_module()
    base_h5 = tmp_path / "base.h5"
    base_h5.write_bytes(b"h5")
    registry = TargetRegistry(
        (
            TargetSpec(
                name="income",
                entity="person",
                measure="income",
                value=500_000.0,
                source="fixture",
                metadata={
                    "ledger_selector_source_name": "irs_soi",
                    "ledger_measure_concept": "irs_soi.income",
                    "ledger_measure_unit": "usd",
                    "ledger_geography_level": "state",
                    "ledger_geography_id": "0400000US06",
                },
                hierarchy=CalibrationHierarchy(
                    provider=HierarchyNode(
                        "irs_soi",
                        "IRS Statistics of Income",
                    ),
                    category=HierarchyCategory(
                        "irs_soi.income",
                        "Income",
                        "irs_soi",
                    ),
                    geography=HierarchyGeography(
                        "0400000US06",
                        "California",
                        "state",
                    ),
                    dimensions=(),
                    target=HierarchyNode("income", "Income"),
                ),
            ),
        ),
        country="us",
    )
    result = replace(
        calibrate(
            small_frame,
            registry.to_target_set(),
            epochs=1,
            seed=0,
        ),
        closing_loss=float("nan"),
    )
    passing_gate = builder.GateResult(
        name="passing",
        passed=True,
        details={"checked": True},
    )

    builder._write_release_calibration_diagnostics(
        result=result,
        target_surface=builder.target_surface_payload(result),
        release_dir=tmp_path,
        registry=registry,
        base_dataset_sha256=builder._sha256(base_h5),
        compilation={"dropped_target_names": []},
        target_profile_gate=passing_gate,
        health_input_gate=passing_gate,
        base_population_gate=passing_gate,
        support_value_repairs={},
        audit_export_targets=False,
        gate_failures=["Calibration final loss is non-finite."],
        # main() applies the committed 012733e scrub before invoking this real
        # writer; keep that call boundary explicit rather than moving the fix.
        default_dataset={"method": "dense_no_l0", "final_loss": None},
    )
    return tmp_path / "calibration_diagnostics.json"


def test_release_calibration_diagnostics_writes_nan_final_loss_as_null(
    small_frame,
    tmp_path,
) -> None:
    written = _write_release_diagnostics_with_nan_final_loss(small_frame, tmp_path)

    diagnostics = json.loads(written.read_text())
    # Published as schema 9: the labels sit in catalogs, the row refers to them.
    assert diagnostics["schema_version"] == 9
    assert diagnostics["targets"][0]["source"] == "fixture"
    assert diagnostics["targets"][0]["hierarchy"] == {
        "category_id": "irs_soi.income",
        "geography_id": "0400000US06",
        "dimensions": [],
        "target": {"id": "income", "label": "Income"},
    }
    assert diagnostics["hierarchy_catalogs"] == {
        "providers": [{"id": "irs_soi", "label": "IRS Statistics of Income"}],
        "categories": [
            {"id": "irs_soi.income", "label": "Income", "provider_id": "irs_soi"}
        ],
        "geographies": [{"id": "0400000US06", "label": "California", "level": "state"}],
        "dimensions": [],
    }
    assert diagnostics["final_loss"] is None
    assert diagnostics["build"]["default_dataset"]["final_loss"] is None


def test_release_calibration_diagnostics_match_the_published_json_schema(
    small_frame,
    tmp_path,
) -> None:
    written = _write_release_diagnostics_with_nan_final_loss(small_frame, tmp_path)

    assert published_json_schema_errors(load_strict_json(written.read_bytes())) == []


#: What the stubbed stored-input gate refuses in the ``stored_input_refused``
#: harness mode, in the gate's own line format.
STORED_INPUT_REFUSAL_FIXTURE = (
    "Stored model inputs failed (export frame): stored column "
    "'would_claim_wic' (person table) looks like a model input but is not a "
    "variable in policyengine-us 2.2.1, so the engine ignores it."
)
#: What the stubbed stored-input gate reports it checked: the verdict shape
#: ``_stored_input_gate_failures`` returns, against the harness runtime's
#: policyengine-us (2.2.1), so the green run's manifests meet the publisher's
#: stored-input requirement (microcosm#1034).
STORED_INPUT_GATE_DETAILS = {
    "evaluated": True,
    "engine": "policyengine-us 2.2.1",
    "stored_columns": 12,
    "registered_non_variables": ["person_source_id"],
    "refused": [],
    "register_sha256": register_sha256(),
}
#: What the stubbed post-write check reports in ``stored_input_premise``.
STORED_INPUT_PREMISE_FIXTURE = (
    "Stored-input gate premise failed: the written H5 stores model-named "
    "columns that policyengine-us 2.2.1 does not define ['would_claim_wic'], "
    "but the pre-export gate graded the export frame's modeled stored tables "
    "as refusing []."
)


def _assert_stored_input_abort(builder, *, captured, release_dir, mode) -> None:
    """How ``_main`` acts on each stored-input verdict (microcosm#1026).

    A refusal is a batched pre-export gate failure: in an otherwise green run
    it is the raise's only line and the gate ran once on the export frame.
    The build still writes its H5 and its record, which certification refuses
    at the certified tier (microcosm#1585 item 11, PR 4a). A premise failure
    is recorded too, once the H5 is written, as a failure of the written
    artifact that no tier certifies (review of #1672). Neither mints a
    manifest. Either way the gate battery blocks at the terminal phase on the
    verdict's entry, and its message comes first.
    """

    with pytest.raises(RuntimeError) as abort:
        builder.main()

    block, separator, batched = str(abort.value).partition("\nRelease gates failed: ")
    assert separator, str(abort.value)
    assert block.startswith("Gate battery blocked at phase 'terminal' (report: ")
    assert captured["stored_input_gate_stages"] == ["export frame"]
    assert not (release_dir / "release_manifest.json").exists()
    assert not (release_dir / "build_manifest.json").exists()
    assert "scorer_opened_on" not in captured
    # microcosm#1034: either way the run leaves the gate's own verdict, as
    # the tool writes every gate's evidence before the batched raise.
    evidence = json.loads((release_dir / "stored_inputs.json").read_text())
    if mode == "stored_input_refused":
        assert block.endswith(
            f"\n  - [us_national_stored_inputs] {STORED_INPUT_REFUSAL_FIXTURE}"
        )
        assert batched == STORED_INPUT_REFUSAL_FIXTURE
        assert captured["stored_input_post_write_check"] == (
            captured["written_dataset"],
            captured["written_dataset"],
        )
        record = json.loads(
            (release_dir.parent / builder.US_BUILD_RECORD_FILENAME).read_text()
        )
        assert record["terminal_gate_failures"] == [STORED_INPUT_REFUSAL_FIXTURE]
        assert evidence["stored_inputs"] == {
            "passed": False,
            "failures": [STORED_INPUT_REFUSAL_FIXTURE],
            "details": {**STORED_INPUT_GATE_DETAILS, "refused": ["would_claim_wic"]},
        }
    else:
        # A green build's written file failing its premise is recorded too, so
        # its H5 never stands without a record marking it failed (review of
        # #1672); no tier certifies it, so it exits as a refusal.
        assert block.endswith(
            f"\n  - [us_national_stored_inputs_written] {STORED_INPUT_PREMISE_FIXTURE}"
        )
        assert batched == STORED_INPUT_PREMISE_FIXTURE
        assert type(abort.value) is RuntimeError
        record = json.loads(
            (release_dir.parent / builder.US_BUILD_RECORD_FILENAME).read_text()
        )
        assert record["terminal_gate_failures"] == [STORED_INPUT_PREMISE_FIXTURE]
        assert record["artifact_integrity_failures"] == [STORED_INPUT_PREMISE_FIXTURE]
        h5 = release_dir.parent / record["files"]["dataset"]["path"]
        assert builder._failed_build_holding(h5) is not None
        assert not list(release_dir.glob("final_household_weight*"))
        with pytest.raises(SystemExit, match="which no tier certifies"):
            builder.certify_main([str(release_dir.parent), "--evidence-release"])
        assert captured["stored_input_post_write_check"] == (
            captured["written_dataset"],
            captured["written_dataset"],
        )
        assert evidence["stored_inputs"] == {
            "passed": True,
            "failures": [],
            "details": STORED_INPUT_GATE_DETAILS,
        }


#: The evidence run's one release-gate failure, which the standing register
#: owns (microcosm#487).
EVIDENCE_OWNED_FAILURE = (
    "SOI Table 1.4 national dollar fit failed: target 'fixture' has "
    "relative_error=-0.302, exceeding 0.25."
)


def _assert_release_certification(
    release_dir: Path,
    *,
    build_manifest: dict,
    release_manifest: dict,
    build_record: dict,
    release: str,
    build: str,
    overrides: list[str],
) -> dict:
    """Check the record certification wrote beside the manifests (tracker
    task 7b · 6), and return it.

    Neither manifest carries a certification block. The record names the
    release, the build, the certifying commit (the harness's), the build's
    commit, the SHA-256 of the build record file (as a UK record does, not
    the record's own ``record_sha256``), the dataset the manifests pin, the
    comparison with the stub build of the national release, and the
    overrides certification was given, ``overrides``, as the build
    manifest's build_checks record lists them; each check report it names is
    listed under the same key with the same digest; the release manifest
    lists the record; and the release contract's check of the record passes
    on the release directory.
    """
    from microcosm.data.contract import _check_release_certification

    for manifest in (build_manifest, release_manifest):
        assert "certification" not in manifest
    path = release_dir / "release_certification.json"
    assert path.is_file(), "certification wrote no release_certification.json"
    certification = json.loads(path.read_text())
    assert certification["kind"] == "microcosm_release_certification"
    assert certification["schema_version"] == 1
    assert (certification["country"], certification["release"]) == ("us", release)
    assert certification["build"] == build
    assert certification["certified"] is True
    assert certification["code"] == {
        "repository": "PolicyEngine/microcosm",
        "git_commit": "a" * 40,
        "git_dirty": False,
    }
    assert certification["build_commit"] == build_record["code"]["git_commit"]
    assert certification["changed_since_build"] == []
    # The build record file sits in the build's --out, above releases/.
    record_file = release_dir.parent.parent / "build_record.json"
    assert json.loads(record_file.read_text()) == build_record
    assert certification["build_record"] == {
        "sha256": hashlib.sha256(record_file.read_bytes()).hexdigest()
    }
    dataset_key = release_manifest["default_datasets"]["national"]
    dataset = release_manifest["artifacts"][dataset_key]
    assert certification["dataset"] == {
        "filename": dataset["path"],
        "sha256": dataset["sha256"],
        "size_bytes": (release_dir.parent.parent / "artifacts" / dataset["path"])
        .stat()
        .st_size,
    }
    # Every certification here scores the build against the stub build of
    # the national release (microcosm#1889): the record names that build and
    # the scorecard the release manifest lists.
    scorecard = release_manifest["artifacts"]["us_certification_comparison"]
    assert certification["comparison"] == {
        "reference": STUB_CERTIFICATION_COMPARISON["comparison_build"],
        "report": {"filename": scorecard["path"], "sha256": scorecard["sha256"]},
    }
    # Its US part keeps the comparison's summary, which both manifests'
    # certification block recorded before the shared record.
    summary = certification["us"].get("comparison_summary")
    assert summary == STUB_CERTIFICATION_COMPARISON["summary"]
    assert certification["overrides"] == overrides
    assert build_manifest["build_checks"]["overrides"] == overrides
    assert "us_source_coverage" in certification["checks"]
    for key, check in certification["checks"].items():
        listed = release_manifest["artifacts"][key]
        assert (check["filename"], check["sha256"]) == (
            listed["path"],
            listed["sha256"],
        ), key
    listed_validation = release_manifest["artifacts"].get("reform_validation")
    assert certification["reform_validation"] == (
        {
            "filename": listed_validation["path"],
            "sha256": listed_validation["sha256"],
        }
        if listed_validation is not None
        else None
    )
    listed_record = release_manifest["artifacts"]["release_certification"]
    assert listed_record["path"] == "release_certification.json"
    assert listed_record["kind"] == "diagnostics"
    assert listed_record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    failures: list[str] = []
    _check_release_certification(
        certification,
        release_id=release,
        release_dir=release_dir,
        build_manifest=build_manifest,
        release_manifest=release_manifest,
        calibration_diagnostics_sha256=None,
        evidence_release=release == "microcosm-us-2024-evidence",
        failures=failures,
    )
    assert failures == []
    return certification


def test_the_record_names_check_reports_of_the_contract_s_us_set() -> None:
    """The release contract requires a US record to name every check report
    of the US check set that the release manifest lists, so certification
    names its check reports from that same set, which includes the build's
    check evidence (``US_RELEASE_GATE_EVIDENCE_FILES``)."""
    from microcosm.data import release_certification

    builder = _load_builder_module()

    assert "RELEASE_CERTIFICATION_US_CHECK_FILES" in release_certification.__all__
    assert builder.US_CERTIFICATION_CHECK_FILES == (
        release_certification.RELEASE_CERTIFICATION_US_CHECK_FILES
    )
    assert (
        builder.US_RELEASE_GATE_EVIDENCE_FILES.items()
        <= builder.US_CERTIFICATION_CHECK_FILES.items()
    )


def _certify_a_failed_build_as_evidence(
    builder, *, captured, out: Path, release_id: str, failure: str
) -> None:
    """A failed build, certified as evidence (microcosm#1585 item 11).

    The build has no tier: it records its one release-gate failure, writes
    its H5, its record and its #568 weight evidence, and exits with its
    refusal. Certification refuses it at the certified tier before scoring
    anything, then certifies it at the evidence tier: the evidence release's
    directory, the build ID with its '-evidence-' segment, and the failure
    with its standing owner in known_failures, which the evidence contract
    accepts. The weight evidence stays with the build.
    """
    from microcosm.data.contract import (
        EVIDENCE_RELEASE_ID_SEGMENT,
        EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION,
        _check_build_manifest,
        _check_evidence_release_manifest,
        _check_local_artifact_hashes,
        _check_release_manifest,
        _check_us_stored_input_evidence,
    )

    with pytest.raises(builder._BuildFailedReleaseGatesError, match=re.escape(failure)):
        builder.main()
    build_dir = out / builder.US_BUILD_FILES_DIRECTORY
    record = json.loads((out / builder.US_BUILD_RECORD_FILENAME).read_text())
    assert record["terminal_gate_failures"] == [failure]
    assert captured["written_dataset"] == out / "artifacts" / builder.DATASET_FILENAME
    assert (build_dir / builder.FINAL_HOUSEHOLD_WEIGHTS_FILENAME).is_file()
    assert not (out / "releases").exists()

    with pytest.raises(SystemExit, match="cannot be certified at the certified tier"):
        builder.certify_main([str(out)])
    assert "scorer_opened_on" not in captured
    assert not (out / "releases").exists()
    builder.certify_main(
        [str(out), "--evidence-release", "--allow-incomplete-reform-validation"]
    )

    release_dir = out / "releases" / builder.US_EVIDENCE_RELEASE_ID
    evidence_build = builder._evidence_build_id(release_id)
    assert EVIDENCE_RELEASE_ID_SEGMENT in evidence_build
    assert captured["scorer_opened_on"] == captured["written_dataset"]
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    for manifest in (build_manifest, release_manifest):
        assert manifest["release"] == builder.US_EVIDENCE_RELEASE_ID
        assert manifest["build"] == evidence_build
    certification = _assert_release_certification(
        release_dir,
        build_manifest=build_manifest,
        release_manifest=release_manifest,
        build_record=record,
        release=builder.US_EVIDENCE_RELEASE_ID,
        build=evidence_build,
        overrides=["--allow-incomplete-reform-validation"],
    )
    assert certification["tier"] == "evidence"
    owners = certification["us"]["evidence_failure_owners"]
    assert owners["per_run_file_sha256"] is None
    assert owners["standing_register"] == {
        "path": builder.US_EVIDENCE_FAILURE_OWNERS_REGISTER,
        "sha256": builder.US_EVIDENCE_FAILURE_OWNERS_SHA256,
    }
    assert release_manifest["tier"] == "evidence"
    assert release_manifest["schema_version"] == (
        EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION
    )
    assert release_manifest["known_failures"] == [
        {"failure": failure, "owner": "PolicyEngine/microcosm#487"}
    ]
    holdout = json.loads(
        (release_dir / "us_ssi_social_security_holdout.json").read_text()
    )
    assert holdout["release_id"] == evidence_build
    assert not list(release_dir.glob("final_household_weight*"))
    assert (build_dir / builder.FINAL_HOUSEHOLD_WEIGHTS_FILENAME).is_file()
    assert not (out / "releases" / builder.US_NATIONAL_RELEASE_ID).exists()
    failures: list[str] = []
    _check_build_manifest(build_manifest, builder.US_EVIDENCE_RELEASE_ID, failures)
    _check_release_manifest(
        release_manifest,
        builder.US_EVIDENCE_RELEASE_ID,
        failures,
        expected_schema_version=EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION,
    )
    _check_evidence_release_manifest(release_manifest, failures)
    _check_local_artifact_hashes(release_dir, release_manifest, failures)
    _check_us_stored_input_evidence(
        release_dir,
        build_manifest=build_manifest,
        release_manifest=release_manifest,
        failures=failures,
        evidence_tier=True,
    )
    assert failures == []
    # A build is certified once, at either tier.
    with pytest.raises(RuntimeError, match="already carries a certified release"):
        builder.certify_main([str(out), "--evidence-release"])


def _run_dry_run_release(
    builder,
    monkeypatch,
    *,
    captured: dict[str, object],
    out: Path,
    report_path: Path,
    mode: str,
    full_commit: str,
) -> None:
    """Drive a ``--dry-run-gates-report`` run through main() (the harness's
    ``dry_run*`` modes) and check where it stops and what it hands on."""

    recorded: dict[str, object] = {}

    def recording_checks(args, **kwargs):
        # The checks themselves are tested on real frames in
        # test_us_release_gate_dry_run.py; this harness's frame is a fake.
        recorded.update(kwargs, args=args)
        return [
            builder.CheckResult(
                name="fixture_check",
                status="AT_RISK",
                summary="fixture",
                at_risks=("fixture risk [dry-run-check-sentinel]",),
            )
        ]

    def refuse_materialization(*args, **kwargs):
        raise AssertionError("a dry run must stop before target materialization")

    if mode != "dry_run_bad_register":
        monkeypatch.setattr(builder, "_release_dry_run_checks", recording_checks)
    monkeypatch.setattr(
        builder, "_load_or_materialize_target_frame", refuse_materialization
    )
    # A dry run records a dirty worktree rather than refusing it.
    monkeypatch.setattr(builder, "_git_dirty", lambda: True)

    # A dry run leaves main() through SystemExit with the report's exit code;
    # a build still returns None.
    with pytest.raises(SystemExit) as dry_run_exit:
        builder.main()
    exit_code = dry_run_exit.value.code

    payload = json.loads(report_path.read_text())
    assert payload["kind"] == "us_release_dry_run"
    assert builder._ACTIVE_DRY_RUN is None
    # Nothing past the stop point ran, and nothing but the report was written.
    assert "materialize_frame" not in captured
    assert "l0_args" not in captured
    assert "checkpoint_write" not in captured
    assert not out.exists()
    # A dry run creates nothing under --out, so no input run is asked to run
    # in the pool, which would write its batch files there; each runs in this
    # process (tracker task 2.3 · 2).
    first_run_requests = {
        key: captured[key]
        for key in (
            "aca_input_run_request",
            "medicaid_input_run_request",
            "snap_input_run_request",
            "other_health_insurance_run_batches",
        )
        if key in captured
    }
    if mode != "dry_run_refusal":
        assert len(first_run_requests) == 4
        assert captured["ssi_input_run_requests"] == [None]
    assert set(first_run_requests.values()) <= {None}
    assert set(captured.get("ssi_input_run_requests", [])) <= {None}
    inputs = payload["inputs"]
    assert inputs["git_dirty"] is True
    # The fixture's feed check finds no difference (microcosm#454).
    assert inputs["esi_anchor_feed"] == {
        "enforced": True,
        "matches": True,
        "mismatches": [],
    }
    assert inputs["waivers"]["allow_unpinned_feed"] is False
    # The stop point's time is taken before any grading.
    if mode == "dry_run_refusal":
        assert inputs["seconds_to_stop_point"] is None
    else:
        assert inputs["seconds_to_stop_point"] <= inputs["seconds_elapsed"]
        assert inputs["grading_seconds"] >= 0
    argv = inputs["release_argv"]
    assert argv[argv.index("--dry-run-gates-report") + 1] == str(report_path)
    if mode == "dry_run_refusal":
        assert exit_code == 1
        assert payload["status"] == "FAIL"
        (check,) = payload["checks"]
        assert check["name"] == "pre_solve_refusal"
        assert "[dry-run-refusal-sentinel]" in check["failures"][0]
        assert recorded == {}
        return
    if mode == "dry_run_bad_register":
        # Review finding 1: a bad register is the register's certain failure,
        # graded alongside every other check, not a pre-solve refusal.
        assert exit_code == 1
        names = [check["name"] for check in payload["checks"]]
        assert "pre_solve_refusal" not in names
        assert "dry_run_evaluation_error" not in names
        assert len(names) == 11
        (tail,) = [c for c in payload["checks"] if c["name"] == "qrf_tail_register"]
        assert tail["status"] == "FAIL"
        assert "no_such_register.json" in tail["failures"][0]
        assert "terminal gates" in tail["failures"][0]
        register = inputs["registers"]["qrf_tail_concentration"]
        assert register["path"].endswith("no_such_register.json")
        assert register["error"].startswith("FileNotFoundError")
        return
    assert exit_code == 2
    assert payload["status"] == "AT_RISK"
    assert [check["name"] for check in payload["checks"]] == ["fixture_check"]
    # The stop point hands on the very frame it digested.
    assert recorded["base_frame"] is captured["staged_digest_frames"][-1]
    assert inputs["staged_frame_sha256"] == "staged-frame-sentinel"
    assert inputs["base_h5"]["sha256"] == "base-sha"
    assert inputs["build_commit"] == full_commit
    assert inputs["target_frame_checkpoint"] == {"enabled": False}
    assert inputs["calibration_path"] in {"full_pool", "l0_selection"}
    assert inputs["registers"]["qrf_tail_concentration"]["entries"] == 0
    assert set(recorded["pre_solve_gates"]) == {
        "target_profile_gate",
        "base_population_gate",
        "health_input_gate",
        "immigration_gate",
        "hours_worked_gate",
        "snap_take_up_gate",
        "eligibility_inputs_gate",
        "pregnancy_gate",
        "reported_coverage_vintage_gate",
        "snap_discretionary_exemption_gate",
    }
    degenerate = recorded["degenerate_input_gate"]
    if mode == "dry_run_degraded":
        # Batched, not raised: the run reached the stop point with the
        # failing gate in hand.
        assert degenerate.passed is False
        assert degenerate.failures == (
            "keogh_distributions flattened [degenerate-sentinel]",
        )
    else:
        assert degenerate.passed is True


#: The scorecard the harness's certification copies into the release folder.
STUB_CERTIFICATION_SCORECARD = b'{"stub": "scorecard"}\n'
#: What the harness's certification records as its comparison with a build
#: of the national release, in place of downloading one and scoring both
#: (microcosm#1889; tested in test_us_certification_scores_against_national_release).
STUB_CERTIFICATION_COMPARISON = {
    "comparison_build": {"build": "stub national build", "selection": "current"},
    "scorecard": {
        "path": "us_certification_comparison.json",
        "sha256": hashlib.sha256(STUB_CERTIFICATION_SCORECARD).hexdigest(),
    },
    "summary": {"decision": "owner_decides_flip"},
}


def _stub_certification_comparison(builder, monkeypatch) -> list[str]:
    """Certify with no Hub and no scoring tool: stand-ins check and score the
    comparison, and the list they return records the order they ran in."""

    ran: list[str] = []

    def prepare(record, certification):
        ran.append("prepared")
        return "prepared comparison"

    def score(record, comparison, *, certification, post_export_pooling, telemetry):
        assert comparison == "prepared comparison"
        ran.append("scored")
        # Scoring copies its scorecard into the release folder, which the
        # release manifest lists and the certification record names.
        (certification.release_dir / "us_certification_comparison.json").write_bytes(
            STUB_CERTIFICATION_SCORECARD
        )
        return dict(STUB_CERTIFICATION_COMPARISON)

    monkeypatch.setattr(builder, "_prepare_certification_comparison", prepare)
    monkeypatch.setattr(builder, "_score_against_comparison_build", score)
    return ran


def _assert_a_refused_certification_keeps_its_manifests(
    builder, monkeypatch, *, captured, out: Path, release_dir: Path
) -> None:
    """Certification's final checks refuse the build it scored: here its
    release contract does. Both manifests stay, without the record that the
    build's checks ran, so upload runs those checks again for it and takes
    the overrides: a fix to a file or to the contract, or an override, then
    publishes the build without certifying or scoring it again (review of
    #1882). A second certification is refused, as for any certified build.
    """
    from microcosm.data import contract

    def refusing_contract(directory, *, artifact_root=None):
        raise contract.ReleaseContractError(
            Path(directory), ["a critical target missed its tolerance"]
        )

    monkeypatch.setattr(contract, "validate_release_dir", refusing_contract)

    with pytest.raises(SystemExit) as refused:
        builder.certify_main([str(out), "--allow-incomplete-reform-validation"])

    message = str(refused.value)
    assert "a critical target missed its tolerance" in message
    assert "microcosm-publish-release-build" in message
    assert "--allow-missing-staging" in message
    assert "--allow-incomplete-reform-validation" in message
    # The build was scored before its final checks ran.
    assert captured["scorer_opened_on"] == captured["written_dataset"]
    assert (release_dir / "release_manifest.json").is_file()
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    assert "build_checks" not in build_manifest
    # The certification record, written before the final checks, stays: it
    # lists the overrides the checks before scoring were given, which the
    # build manifest no longer records. Upload's own overrides are not added.
    certification = json.loads((release_dir / "release_certification.json").read_text())
    assert certification["certified"] is True
    assert certification["overrides"] == ["--allow-incomplete-reform-validation"]
    # The refusal joins the build's certification failures, so its files are
    # no reference for a later build.
    failures_path = out / builder.US_CERTIFICATION_FAILURES_FILENAME
    assert failures_path.is_file()
    last_attempt = json.loads(failures_path.read_text())["attempts"][-1]
    assert last_attempt["step"] == "build_checks"
    assert last_attempt["failures"] == ["a critical target missed its tolerance"]
    assert builder._failed_build_holding(captured["written_dataset"]) is not None
    # A second certification is refused, and says how the build goes on.
    with pytest.raises(RuntimeError) as again:
        builder.certify_main([str(out), "--allow-incomplete-reform-validation"])
    assert "microcosm-publish-release-build" in str(again.value)

    # Checks that stop before they finish are recorded the same way, once
    # both manifests are removed by hand to certify the build again.
    for name in ("release_manifest.json", "build_manifest.json"):
        (release_dir / name).unlink()

    def stopping_contract(directory, *, artifact_root=None):
        raise RuntimeError("the disk filled while the checks ran")

    monkeypatch.setattr(contract, "validate_release_dir", stopping_contract)
    with pytest.raises(RuntimeError, match="the disk filled"):
        builder.certify_main([str(out), "--allow-incomplete-reform-validation"])
    assert (release_dir / "release_manifest.json").is_file()
    last_attempt = json.loads(failures_path.read_text())["attempts"][-1]
    assert last_attempt["step"] == "build_checks"
    assert "the disk filled" in " ".join(last_attempt["failures"])

    # A SIGTERM while they run is recorded too, and the command still exits
    # 143, as for a SIGTERM anywhere else.
    from microcosm.build.termination import BuildTerminatedError

    for name in ("release_manifest.json", "build_manifest.json"):
        (release_dir / name).unlink()

    def terminated_contract(directory, *, artifact_root=None):
        raise BuildTerminatedError()

    monkeypatch.setattr(contract, "validate_release_dir", terminated_contract)
    with pytest.raises(SystemExit) as terminated:
        builder.certify_main([str(out), "--allow-incomplete-reform-validation"])
    assert terminated.value.code == BuildTerminatedError.exit_code
    last_attempt = json.loads(failures_path.read_text())["attempts"][-1]
    assert last_attempt["step"] == "build_checks"
    assert "BuildTerminatedError" in " ".join(last_attempt["failures"])

    # Kept manifests without that attempt would read as a finished
    # certification, so when the attempt cannot be written the release
    # manifest goes: the certification is unfinished, certifies nothing, and
    # may run again (review round 5 of #1882).
    for name in ("release_manifest.json", "build_manifest.json"):
        (release_dir / name).unlink()

    def unwritable_register(*args, **kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(contract, "validate_release_dir", refusing_contract)
    monkeypatch.setattr(builder, "_record_certification_failures", unwritable_register)
    with pytest.raises(contract.ReleaseContractError):
        builder.certify_main([str(out), "--allow-incomplete-reform-validation"])
    assert not (release_dir / "release_manifest.json").exists()
    assert builder._finished_release_manifest(release_dir) is None

    # A filesystem remounted read-only refuses that removal too. The refusal
    # still surfaces, rather than the removal's error, and the warning says
    # to remove the release manifest by hand (review round 6 of #1882).
    unlink = Path.unlink

    def read_only_unlink(self, *args, **kwargs):
        if self.name == "release_manifest.json" and self.exists():
            raise OSError(30, "Read-only file system", str(self))
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", read_only_unlink)
    with pytest.raises(contract.ReleaseContractError):
        builder.certify_main([str(out), "--allow-incomplete-reform-validation"])
    assert (release_dir / "release_manifest.json").is_file()


def _run_green_register_release(
    builder,
    monkeypatch,
    *,
    captured,
    out: Path,
    release_id: str,
    tail_register: Path,
    export_mass_reference: Path,
    skipped_smoke: bool,
    stored_input_mode: str | None = None,
    evidence_failure: str | None = None,
    checks_refused: bool = False,
) -> None:
    """Drive the harness's green register run through main() and check that
    both manifests bind the run's gate evidence (route A remediation PR-3).

    ``stored_input_mode`` injects one stored-input failure (microcosm#1026)
    into that otherwise green run; see :func:`_assert_stored_input_abort`.
    ``evidence_failure`` is the run's one release-gate failure, which an
    evidence-tier certification ships; see
    :func:`_certify_a_failed_build_as_evidence`. ``checks_refused`` has
    certification's final checks refuse the scored build; see
    :func:`_assert_a_refused_certification_keeps_its_manifests`.
    """
    from microcosm.data.contract import (
        _check_build_manifest,
        _check_local_artifact_hashes,
        _check_release_manifest,
        _check_us_stored_input_evidence,
        stored_input_evidence_manifest_block,
    )

    release_dir = out / "releases" / builder.US_NATIONAL_RELEASE_ID
    # The build's own directory: a build has no tier, so certification places
    # its files in the national release's directory (microcosm#1585 item 11).
    build_dir = out / builder.US_BUILD_FILES_DIRECTORY
    # The harness stubs every hash to a constant. The run's own outputs, the
    # register and the export-mass reference hash for real, so the manifests
    # can be checked against the bytes on disk.
    stub_sha256 = builder._sha256

    def sha256(path):
        path = Path(path)
        if path in {tail_register, export_mass_reference} or out in path.parents:
            return hashlib.sha256(path.read_bytes()).hexdigest()
        return stub_sha256(path)

    monkeypatch.setattr(builder, "_sha256", sha256)
    monkeypatch.setattr(builder, "_git_output", lambda *args: "a" * 40)
    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.26.11",
            "policyengine-us": "2.2.1",
            "torch": "2.12.0",
        },
    )
    reference_frame = object()

    def fake_load_us_frame(path):
        captured["export_reference_loaded"] = Path(path)
        return reference_frame

    monkeypatch.setattr(builder, "load_us_frame", fake_load_us_frame)

    class WrittenH5Scorer:
        """The household-batched post-export scorer (#956) without an engine:
        it binds the sha256 of the file it opens, as the real one does, and
        hands each consumer a seam naming that file."""

        def __init__(self, dataset_path, **kwargs):
            self.dataset_path = Path(dataset_path)
            self.dataset_sha256 = builder._sha256(self.dataset_path)
            captured["scorer_opened_on"] = self.dataset_path

        def open_consumer(self, name, baseline_plan, planned_reform_passes=None):
            captured.setdefault("planned_reform_passes", {})[name] = (
                planned_reform_passes
            )
            record = {"dataset_sha256": self.dataset_sha256, "consumer": name}
            simulate = self.dataset_path
            if name == "ssi_social_security_holdout":
                captured["holdout_scored"] = self.dataset_path
                record.update(
                    baseline_passes=1,
                    reform_passes=0,
                    reform_systems=0,
                    n_batches=1,
                    max_batch_households=2,
                )

                def calculate(variable, period):
                    assert period == builder.PERIOD
                    values = {
                        "age": [40, 75],
                        "ssi": [100, 100],
                        "social_security": [0, 100],
                    }
                    return builder._PostExportValues(
                        np.array(values[variable]), np.array([2.0, 3.0])
                    )

                def simulate(reform):
                    return SimpleNamespace(calculate=calculate)

            if name == "medicare_irmaa_holdout":
                captured["irmaa_holdout_scored"] = self.dataset_path
                record.update(
                    baseline_passes=1,
                    reform_passes=0,
                    reform_systems=0,
                    n_batches=1,
                    max_batch_households=2,
                )

                def calculate(variable, period):
                    assert period == builder.PERIOD
                    # One enrollee in IRMAA tier 1 (2024: $69.90 and $12.90 a
                    # month) and one eligible non-enrollee.
                    values = {
                        "medicare_enrolled": [True, False],
                        "gross_medicare_part_b_premium_if_enrolled": [
                            12 * (174.70 + 69.90),
                            0.0,
                        ],
                        "base_part_b_premium": [12 * 174.70, 12 * 174.70],
                        "income_adjusted_part_d_premium_surcharge": [
                            12 * 12.90,
                            0.0,
                        ],
                    }
                    return builder._PostExportValues(
                        np.array(values[variable]), np.array([2.0, 3.0])
                    )

                def simulate(reform):
                    return SimpleNamespace(calculate=calculate)

            if name == "snap_caseload_composition_holdout":
                captured["snap_holdout_scored"] = self.dataset_path
                record.update(
                    baseline_passes=1,
                    reform_passes=0,
                    reform_systems=0,
                    n_batches=1,
                    max_batch_households=2,
                )

                def calculate(variable, period):
                    assert period == builder.PERIOD
                    # Two eligible, receiving units: a one-person California
                    # unit over the resource limit and a three-person Texas
                    # unit within every federal limit.
                    values = {
                        "snap": [1_200.0, 2_400.0],
                        "is_snap_eligible": [True, True],
                        "meets_snap_gross_income_test": [True, True],
                        "meets_snap_net_income_test": [True, True],
                        "meets_snap_asset_test": [False, True],
                        "snap_assets": [9_000.0, 0.0],
                        "takes_up_snap_if_eligible": [True, True],
                        "receives_snap": [False, True],
                        "snap_unit_size": [1, 3],
                        "spm_unit_state_fips": [6.0, 48.0],
                    }
                    return builder._PostExportValues(
                        np.array(values[variable]), np.array([2.0, 3.0])
                    )

                def simulate(reform):
                    return SimpleNamespace(calculate=calculate)

            return SimpleNamespace(
                name=name,
                simulate=simulate,
                record=lambda: record,
                baseline_from_merged_pass=False,
            )

        def finish_consumer(self, scoring):
            captured.setdefault("finished_consumers", []).append(scoring.name)
            return scoring.record()

        def manifest_record(self):
            return {
                "dataset_sha256": self.dataset_sha256,
                "consumers": list(captured.get("finished_consumers", [])),
            }

        def close(self):
            captured["scorer_closed"] = True

    monkeypatch.setattr(builder, "_HouseholdBatchedPostExportScorer", WrittenH5Scorer)
    read_population_structure = builder.population_structure_holdout_from_h5

    def population_structure_from_h5(dataset_path, **kwargs):
        # Records whether the scorer had already freed its batch frames.
        captured["population_structure_read"] = (
            Path(dataset_path),
            captured.get("scorer_closed", False),
        )
        return read_population_structure(dataset_path, **kwargs)

    monkeypatch.setattr(
        builder, "population_structure_holdout_from_h5", population_structure_from_h5
    )

    def fake_smoke(*, simulate, period):
        # The pre-export plan dry-runs the smoke on a recording seam first;
        # the last call is the gate scoring the written release.
        captured["smoke_scored"] = simulate
        return builder.GateResult(
            name="reform_coverage_smoke",
            passed=True,
            details={"probes": ["ssi_asset_limit"]},
        )

    monkeypatch.setattr(builder, "us_reform_coverage_smoke_gate", fake_smoke)
    monkeypatch.setattr(
        builder,
        "us_take_up_participation_diagnostics",
        lambda frame: {"programs": []},
    )
    monkeypatch.setattr(
        builder, "_fiscal_target_source_provenance", lambda target_specs: []
    )
    # A superseded attempt under the same --release-id left a verdict for
    # every gate behind. Each gate this run evaluates rewrites its file; the
    # smoke, when skipped, must leave no verdict at all rather than the old one.
    build_dir.mkdir(parents=True, exist_ok=True)
    for filename in builder.US_RELEASE_GATE_EVIDENCE_FILES.values():
        (build_dir / filename).write_text('{"stale": true}')

    if stored_input_mode is not None:
        _assert_stored_input_abort(
            builder, captured=captured, release_dir=build_dir, mode=stored_input_mode
        )
        return

    # The build leaves the release contract to its certification, which runs
    # its tier's contract once the manifests are written and records that it
    # did; each call is recorded here.
    validated: list[tuple[Path, Path | None]] = []
    evidence_validated: list[Path] = []

    def record_certified_contract(directory, *, artifact_root=None):
        validated.append((Path(directory), artifact_root))
        return []

    from microcosm.data import contract

    monkeypatch.setattr(contract, "validate_release_dir", record_certified_contract)
    monkeypatch.setattr(
        contract,
        "validate_evidence_release_dir",
        lambda directory: evidence_validated.append(Path(directory)),
    )
    compared = _stub_certification_comparison(builder, monkeypatch)

    if evidence_failure is not None:
        _certify_a_failed_build_as_evidence(
            builder,
            captured=captured,
            out=out,
            release_id=release_id,
            failure=evidence_failure,
        )
        assert validated == []
        evidence_dir = out / "releases" / builder.US_EVIDENCE_RELEASE_ID
        assert evidence_validated == [evidence_dir]
        assert json.loads((evidence_dir / "build_manifest.json").read_text())[
            "build_checks"
        ] == {
            "schema_version": 1,
            "build": builder._evidence_build_id(release_id),
            "command": "tools/certify_build.py",
            "overrides": ["--allow-incomplete-reform-validation"],
        }
        return

    builder.main()

    # The build stops at its record (microcosm#1585 item 11, PR 4a): its
    # gate evidence is written, but nothing is publishable until
    # certification runs the post-export checks and writes the manifests.
    assert (out / builder.US_BUILD_RECORD_FILENAME).is_file()
    # The scoring plan's dry run reaches the smoke on a recording seam, but
    # the build never opens the scorer on the written H5.
    assert "scorer_opened_on" not in captured
    assert "holdout_scored" not in captured
    assert not (out / "releases").exists()
    assert not list(build_dir.glob("*manifest*"))
    assert (build_dir / "stored_inputs.json").is_file()
    # The harness build skipped its reform validation, which certification
    # refuses before it scores anything unless told to go on.
    with pytest.raises(SystemExit, match="--allow-incomplete-reform-validation"):
        builder.certify_main([str(out)])
    assert "scorer_opened_on" not in captured
    if checks_refused:
        _assert_a_refused_certification_keeps_its_manifests(
            builder, monkeypatch, captured=captured, out=out, release_dir=release_dir
        )
        return
    builder.certify_main([str(out), "--allow-incomplete-reform-validation"])

    assert validated == [(release_dir, out / "artifacts")]
    assert evidence_validated == []
    assert json.loads((release_dir / "build_manifest.json").read_text())[
        "build_checks"
    ] == {
        "schema_version": 1,
        "build": release_id,
        "command": "tools/certify_build.py",
        "overrides": ["--allow-incomplete-reform-validation"],
    }
    assert compared == ["prepared", "scored"]
    assert captured["terminal_gate_events"] == [
        "input_coverage",
        "input_mass_parity",
        "qrf_tail_concentration",
    ]
    # Every stale verdict was cleared before any gate ran, including the ones
    # this run goes on to rewrite: a gate that crashed or was skipped must
    # leave no verdict rather than the superseded one. The stored-input
    # verdict is the one already on disk, and it is this run's own: its gate
    # ran before the clear and its file is written right after
    # (microcosm#1034).
    assert captured["gate_evidence_on_disk_at_first_gate"] == ["stored_inputs.json"]
    assert captured["stale_gate_evidence_at_first_gate"] == []
    assert captured["qrf_tail_register_seen"] == {
        "estate_income": "donor tail concentrated before calibration"
    }
    # microcosm#1026: the written H5, once it exists, is checked against the
    # stored-input gate's verdict.
    assert captured["stored_input_post_write_check"] == (
        captured["written_dataset"],
        captured["written_dataset"],
    )
    if skipped_smoke:
        # The report-only holdout runs even when the smoke is skipped.
        assert "smoke_scored" not in captured
        assert not (release_dir / "reform_coverage_smoke.json").exists()
    else:
        assert captured["smoke_scored"] == captured["written_dataset"]
        # _main hands the smoke its plan's reform pass count (#1556). This
        # test's smoke gate asks no reformed simulation for a key, so the dry
        # run counted none; a consumer opened without a count gets None.
        assert captured["planned_reform_passes"]["reform_coverage_smoke"] == 0
    # The holdouts score no reform, so _main gives them no count.
    assert captured["planned_reform_passes"]["ssi_social_security_holdout"] is None
    assert (
        captured["planned_reform_passes"]["snap_caseload_composition_holdout"] is None
    )
    assert captured["scorer_opened_on"] == captured["written_dataset"]
    assert captured["holdout_scored"] == captured["written_dataset"]
    assert captured["scorer_closed"] is True
    holdout = json.loads(
        (release_dir / "us_ssi_social_security_holdout.json").read_text()
    )
    assert holdout["status"] == "available"
    assert holdout["release_id"] == release_id
    assert holdout["enforced"] is False
    assert holdout["used_for_calibration"] is False
    assert holdout["benchmark"]["table"] == 9
    assert holdout["benchmark"]["year"] == 2024
    working_age, older = holdout["age_bands"]
    assert working_age["weighted_ssi_recipients"] == 2
    assert working_age["share"] == 0
    assert older["weighted_ssi_recipients"] == 3
    assert older["share"] == 1
    assert captured["irmaa_holdout_scored"] == captured["written_dataset"]
    irmaa = json.loads((release_dir / "us_medicare_irmaa_holdout.json").read_text())
    assert irmaa["status"] == "available"
    assert irmaa["release_id"] == release_id
    assert irmaa["enforced"] is False
    assert irmaa["used_for_calibration"] is False
    assert irmaa["benchmark"]["year"] == 2024
    part_b, part_d = irmaa["parts"]
    assert part_b["weighted_payers"] == 2
    assert part_b["weighted_aggregate_premiums"] == pytest.approx(2 * 12 * 69.90)
    assert part_d["weighted_payers"] == 2
    assert part_d["weighted_aggregate_premiums"] == pytest.approx(2 * 12 * 12.90)
    assert captured["snap_holdout_scored"] == captured["written_dataset"]
    snap_holdout_path = release_dir / "us_snap_caseload_composition_holdout.json"
    snap_holdout = json.loads(snap_holdout_path.read_text())
    assert snap_holdout["status"] == "available"
    assert snap_holdout["release_id"] == release_id
    assert snap_holdout["enforced"] is False
    assert snap_holdout["used_for_calibration"] is False
    assert snap_holdout["benchmark"]["citation"] == "91 FR 72454"
    snap_national = snap_holdout["national"]
    assert snap_national["take_up"]["receiving_share_of_eligible_units"] == 1
    snap_composition = snap_national["composition"]
    assert snap_composition["income_failing"]["weighted_units"] == 0
    assert snap_composition["asset_only"]["share_of_receiving_units"] == (
        pytest.approx(0.4)
    )
    assert snap_composition["within_federal_limits"][
        "share_of_receiving_units"
    ] == pytest.approx(0.6)
    assert [row["state_fips"] for row in snap_holdout["states"]] == ["06", "48"]
    # The population-structure holdout reads the written H5 only after the
    # scorer closes. The harness H5 holds placeholder bytes, so the step
    # records the report as unavailable and the release still publishes it.
    assert captured["population_structure_read"] == (
        captured["written_dataset"],
        True,
    )
    population_path = release_dir / "us_population_structure_holdout.json"
    population = json.loads(population_path.read_text())
    assert population["status"] == "unavailable"
    assert population["release_id"] == release_id
    assert population["enforced"] is False
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    # A certified run is a build of the national release, in the build-folder
    # layout: both manifests name the release and the build (microcosm#1570).
    for manifest in (build_manifest, release_manifest):
        assert manifest["release"] == builder.US_NATIONAL_RELEASE_ID
        assert manifest["build"] == release_id
    # The manifests' provenance is the build's, from its record, not the
    # certifying process's (microcosm#1585 item 11, PR 4a).
    build_record = json.loads((out / builder.US_BUILD_RECORD_FILENAME).read_text())
    # The staging run the publisher checks is certification's. This build did
    # not stage, so neither did its certification; the build's block rides
    # inside.
    assert build_manifest["staging"] == {
        **disabled_staging_delivery("the build did not stage (--no-staging)"),
        "build": disabled_staging_delivery("--no-staging"),
    }
    # The certification that chose the tier, its commit and what changed
    # since the build's (microcosm#1585 item 11) is the record beside the
    # manifests, which neither manifest repeats (tracker task 7b · 6).
    certification = _assert_release_certification(
        release_dir,
        build_manifest=build_manifest,
        release_manifest=release_manifest,
        build_record=build_record,
        release=builder.US_NATIONAL_RELEASE_ID,
        build=release_id,
        overrides=["--allow-incomplete-reform-validation"],
    )
    assert certification["tier"] == "certified"
    assert certification["us"]["evidence_failure_owners"] is None
    # The scorecard scoring wrote, copied into the release folder and listed
    # with its digest (microcosm#1889).
    assert (release_dir / "us_certification_comparison.json").read_bytes() == (
        STUB_CERTIFICATION_SCORECARD
    )
    assert release_manifest["artifacts"]["us_certification_comparison"]["sha256"] == (
        hashlib.sha256(STUB_CERTIFICATION_SCORECARD).hexdigest()
    )
    assert ("reform_coverage_smoke" in certification["checks"]) is not skipped_smoke
    assert release_manifest["built_at"] == build_record["built_at"]
    assert build_manifest["created_at"] == build_record["built_at"]
    assert build_manifest["runtime"] == build_record["runtime"]
    assert build_manifest["code"]["git_commit"] == build_record["code"]["git_commit"]
    assert (
        release_manifest["built_with_model_package"]["version"]
        == build_record["runtime"]["policyengine-us"]
    )
    # Every file the release manifest binds is one certification wrote, or
    # one of the build's that its record pins by digest.
    pinned = {
        Path(pinned["path"]).name: pinned["sha256"]
        for pinned in build_record["files"].values()
    }
    for key, artifact in release_manifest["artifacts"].items():
        if artifact["path"] in builder.US_CERTIFICATION_OUTPUT_FILES:
            continue
        assert pinned.get(artifact["path"]) == artifact["sha256"], key
    assert build_manifest["dataset"]["filename"] == "microcosm_us_2024.h5"
    assert release_manifest["default_datasets"] == {"national": "microcosm_us_2024"}
    if not skipped_smoke:
        # The smoke verdict names the bytes it scored, and they are the bytes
        # the manifest pins.
        smoke_scoring = json.loads(
            (release_dir / "reform_coverage_smoke.json").read_text()
        )["post_export_scoring"]
        assert smoke_scoring == {
            "dataset_sha256": hashlib.sha256(b"release h5").hexdigest(),
            "consumer": "reform_coverage_smoke",
        }
        assert build_manifest["dataset"]["sha256"] == smoke_scoring["dataset_sha256"]
    # Both manifests carry how the post-export gates were scored (route A
    # remediation PR-3's rule): the scorer's block, taken after every consumer
    # finished and naming the bytes the manifest pins. The observational
    # holdout is scored independently of whether the smoke was skipped.
    for block in (build_manifest, release_manifest):
        assert block["post_export_scoring"] == {
            "dataset_sha256": build_manifest["dataset"]["sha256"],
            "consumers": (
                [
                    "ssi_social_security_holdout",
                    "medicare_irmaa_holdout",
                    "snap_caseload_composition_holdout",
                ]
                if skipped_smoke
                else [
                    "reform_coverage_smoke",
                    "ssi_social_security_holdout",
                    "medicare_irmaa_holdout",
                    "snap_caseload_composition_holdout",
                ]
            ),
        }

    artifacts = release_manifest["artifacts"]
    bound = dict(builder.US_RELEASE_GATE_EVIDENCE_FILES)
    if skipped_smoke:
        bound.pop("reform_coverage_smoke")
        assert "reform_coverage_smoke" not in artifacts
    for key, filename in bound.items():
        assert json.loads((release_dir / filename).read_text()) != {"stale": True}
        assert artifacts[key] == {
            "kind": "diagnostics",
            "path": filename,
            "repo_id": builder.REPO_ID,
            "sha256": hashlib.sha256((release_dir / filename).read_bytes()).hexdigest(),
            "role": key,
        }
    assert artifacts["us_population_structure_holdout"] == {
        "kind": "diagnostics",
        "path": population_path.name,
        "repo_id": builder.REPO_ID,
        "sha256": hashlib.sha256(population_path.read_bytes()).hexdigest(),
        "role": "us_population_structure_holdout",
    }
    assert artifacts["us_snap_caseload_composition_holdout"] == {
        "kind": "diagnostics",
        "path": snap_holdout_path.name,
        "repo_id": builder.REPO_ID,
        "sha256": hashlib.sha256(snap_holdout_path.read_bytes()).hexdigest(),
        "role": "us_snap_caseload_composition_holdout",
    }
    if not skipped_smoke:
        smoke = json.loads((release_dir / "reform_coverage_smoke.json").read_text())
        assert smoke["reform_coverage_smoke"]["passed"] is True
    tail = json.loads((release_dir / "qrf_tail_concentration.json").read_text())
    assert tail["tail_concentration"]["passed"] is True
    assert set(tail["tail_concentration"]["details"]["reviewed_exclusions"]) == {
        "estate_income"
    }

    register_sha256 = hashlib.sha256(tail_register.read_bytes()).hexdigest()
    # The manifests bind the register the gate recorded, byte for byte.
    assert tail["surface"]["reviewed_exclusions_sha256"] == register_sha256
    expected_register = {
        "path": str(tail_register),
        "sha256": register_sha256,
        "entries": {"estate_income": "donor tail concentrated before calibration"},
        "mismatch": {"stale": [], "unused": []},
        "enforced": True,
    }
    expected_reference = {
        "path": str(export_mass_reference),
        "sha256": hashlib.sha256(b"reference h5").hexdigest(),
        "reference_name": export_mass_reference.name,
        "evaluated": True,
    }
    # Whether the coverage file carries the PR-1 receipt depends on merge
    # order; the reference must describe whichever bytes were written. Once
    # PR-1's receipt compiler is in the tool, the receipt must be present:
    # a writer/reader key drift would otherwise read as "no receipt".
    coverage_path = release_dir / "us_source_coverage.json"
    written_receipt = json.loads(coverage_path.read_text()).get(
        builder.US_FISCAL_TARGET_EXCLUSION_RECEIPT_KEY
    )
    if hasattr(builder, "us_fiscal_target_exclusion_receipt"):
        assert written_receipt is not None
    expected_receipt = {
        "artifact": "us_source_coverage",
        "path": "us_source_coverage.json",
        "sha256": hashlib.sha256(coverage_path.read_bytes()).hexdigest(),
        "key": builder.US_FISCAL_TARGET_EXCLUSION_RECEIPT_KEY,
        "present": written_receipt is not None,
        "receipt_sha256": (
            hashlib.sha256(
                json.dumps(
                    written_receipt, sort_keys=True, separators=(",", ":")
                ).encode()
            ).hexdigest()
            if written_receipt is not None
            else None
        ),
    }
    expected_gate_evidence = {
        "esi_premiums": "bound",
        "input_coverage": "bound",
        "input_mass_parity": "bound",
        "qrf_tail_concentration": "bound",
        "reform_coverage_smoke": "skipped" if skipped_smoke else "bound",
        "stored_inputs": "bound",
    }
    stored_inputs_evidence = json.loads(
        (release_dir / "stored_inputs.json").read_text()
    )
    assert stored_inputs_evidence == {
        "schema_version": 1,
        "enforced": True,
        "checked_at_stage": "export frame",
        "stored_inputs": {
            "passed": True,
            "failures": [],
            "details": STORED_INPUT_GATE_DETAILS,
        },
    }
    # microcosm#454: the ESI premium signal gate graded the base before the
    # solve and the export after it; the anchor gate graded the export at the
    # release period and its verdict is the bound esi_premiums evidence, with
    # both signal verdicts recorded beside it.
    assert captured["esi_premiums_signal_gate_calls"] == 2
    assert captured["esi_premiums_anchor_periods"] == [builder.PERIOD]
    signal_evidence = {"evaluated": True, "passed": True, "failures": []}
    assert json.loads((release_dir / "esi_premiums.json").read_text()) == {
        "schema_version": 3,
        "enforced": True,
        "esi_premiums": {
            "passed": True,
            "failures": [],
            "details": {"checked": True},
        },
        "anchor_feed": {"enforced": True, "matches": True, "mismatches": []},
        "signal": {"base_frame": signal_evidence, "export_frame": signal_evidence},
    }
    for block in (build_manifest, release_manifest):
        assert block["gate_evidence"] == expected_gate_evidence
        assert block["qrf_tail_register"] == expected_register
        assert block["export_input_mass_reference"] == expected_reference
        runtime = block["calibration_runtime"]
        assert set(runtime) == {"torch", "torch_num_threads", "omp_num_threads"}
        assert runtime["torch_num_threads"] >= 1
        assert runtime["omp_num_threads"] == os.environ["OMP_NUM_THREADS"]
        # One reading, recorded in the diagnostics and both manifests.
        assert runtime == captured["diagnostics"]["calibration_runtime"]
        assert block["fiscal_target_exclusion_receipt"] == expected_receipt
        # microcosm#1034: the stored-input verdict, bound to the pinned H5.
        assert block["stored_inputs"] == stored_input_evidence_manifest_block(
            stored_inputs_evidence, dataset_sha256=build_manifest["dataset"]["sha256"]
        )
    # The manifests pin the reference the export-mass gate compared against.
    assert captured["export_reference_loaded"] == export_mass_reference
    parity_kwargs = captured["export_input_mass_kwargs"]
    assert parity_kwargs["reference_frame"] is reference_frame
    assert parity_kwargs["reference_name"] == export_mass_reference.name

    # The publisher contract accepts both manifests, verifies every gate
    # evidence hash against the local bytes, and uploads the files.
    failures: list[str] = []
    _check_build_manifest(build_manifest, builder.US_NATIONAL_RELEASE_ID, failures)
    _check_release_manifest(release_manifest, builder.US_NATIONAL_RELEASE_ID, failures)
    _check_local_artifact_hashes(release_dir, release_manifest, failures)
    # Producer and publisher agree: what the tool wrote meets the stored-input
    # evidence requirement (microcosm#1034).
    _check_us_stored_input_evidence(
        release_dir,
        build_manifest=build_manifest,
        release_manifest=release_manifest,
        failures=failures,
        evidence_tier=False,
    )
    assert failures == []
    assert set(bound.values()) <= set(
        _declared_artifacts_in_build_directory(release_dir)
    )
    assert not list(release_dir.glob("final_household_weight*"))


@pytest.mark.parametrize(
    "terminal_mode",
    [
        "merge",
        "integrity",
        "retirement",
        "crash",
        "telemetry",
        "puf_tail",
        "spm_missing_pool",
        "qrf_tail_register",
        "qrf_tail_register_clean",
        "target_frame_checkpoint",
        "qrf_tail_register_green",
        "qrf_tail_register_green_skipped_smoke",
        "evidence_certification",
        "certification_checks_refused",
        "stored_input_refused",
        "stored_input_premise",
        "dry_run",
        "dry_run_degraded",
        "dry_run_refusal",
        "dry_run_bad_register",
    ],
)
def test_main_writes_diagnostics_before_post_calibration_gate_failure(
    monkeypatch, tmp_path, terminal_mode
) -> None:
    """The microcosm#547 corridor contract, end to end through main().

    ``merge``: SSI delivery + export other-health + the ctc sentinel all
    fail in one run — the batch carries every group in corridor order and
    the diagnostics artifact is written first.
    ``integrity``: the persisted-flag FINAL-INTEGRITY gate reports a
    Bernoulli-law violation; that failure reaches the written diagnostics
    and the single terminal batch while the delivery gate passes and every
    later terminal group still runs.
    ``retirement``: an incomplete consume-only retirement surface reports its
    missing leaves through the same written diagnostics and terminal batch,
    while later terminal groups still run.
    ``crash``: the degraded-mode guards themselves are exercised — the
    health-input evaluation raises, the incumbent path is missing, and
    ``_release_gate_failures`` raises; each records a line instead of
    masking the SSI failure, and the incumbent path is nulled for the
    writer so the caught I/O failure is not replayed at the re-hash.
    ``telemetry``: live telemetry raises while attaching the already-written
    calibration diagnostics; the exception becomes a batch line and every
    later terminal gate group still evaluates before the terminal raise.
    ``puf_tail``: exact-k selection loses the original PUF capital-gains tail;
    the failure is batched while diagnostics and final-weight evidence remain,
    every later terminal group runs, and release artifacts stay suppressed.
    ``spm_missing_pool``: a prepared pool without the source role fails at
    the real SPM signal gate before calibration or terminal coverage checks.
    ``qrf_tail_register``: the per-run tail register carries a stale and an
    absent entry under earlier failures; the mismatch rides the batch as its
    own line (it used to collapse into one "evaluation error" line that nulled
    the gate) while the tail JSON, the gate's own failures, and the
    final-weight evidence all survive.
    ``qrf_tail_register_clean``: the same register mismatch is the run's ONLY
    terminal failure — every other group passes. This is the route A
    premortem path: the old register raise escaped the batch here, before the
    tail JSON and the #568 final-weight sidecar were written. The run must
    now reach the batched raise with both on disk.
    ``target_frame_checkpoint``: the ``merge`` run with the target-frame
    checkpoint enabled, as release runs have it by default (microcosm#956).
    main() must hand the checkpoint writer this build's full commit, and the
    writer's payload, source commit included, must reach the written
    diagnostics. Every other mode passes ``--no-target-frame-checkpoint`` and
    must record the checkpoint as disabled.
    ``qrf_tail_register_green``: the register names exactly the concentrated
    column, so every terminal gate passes and the run goes on to write the
    H5 and both manifests (route A remediation PR-3). The manifests must
    bind the four gate-evidence files as release artifacts and record the
    register the gate evaluated, the export-mass reference, the solve's
    thread geometry, and where the fiscal-target exclusion receipt lives.
    ``qrf_tail_register_green_skipped_smoke``: the same green run with the
    reform-coverage smoke skipped, over a release directory a superseded
    attempt left a smoke verdict in. That stale verdict must not be bound as
    this run's.
    ``evidence_certification``: the green run with one release-gate failure
    the standing register owns. A build has no tier (microcosm#1585 item 11):
    it records the failure, writes its H5 and record and exits with its
    refusal; certification refuses it at the certified tier and certifies it
    at the evidence tier, into the evidence release.
    ``stored_input_refused``: the green run, except that the stored-input gate
    (microcosm#1026) refuses ``would_claim_wic``. Its line must be the batched
    pre-export raise's only failure, and no H5 may be written.
    ``stored_input_premise``: the green run, except that the written H5 does
    not earn the gate's verdict. The run must abort with the premise failure
    after the write and before any post-export scorer opens the file.
    ``dry_run``: the ``merge`` run with ``--dry-run-gates-report`` from a dirty
    worktree. main() must stop at the staged frame's digest: no target
    materialization, no solve, nothing under ``--out``, no telemetry. It must
    hand the dry-run checks the very frame it digested and return the
    report's exit code.
    ``dry_run_degraded``: the dry run with a failing degenerate-input gate,
    which on a green build raises before the solve. In a dry run it batches,
    so the stop point still grades every register with that failure on record.
    ``dry_run_refusal``: the degenerate-input evaluation itself crashes before
    the stop point. main() must turn the refusal into the report's certain
    failure (exit 1), not a traceback.
    ``dry_run_bad_register``: the dry run with a QRF tail register path that
    does not exist, through the real stop-point grading (nothing stubbed). The
    report must keep every graded check and name the register as a certain
    qrf_tail_register failure, never as a pre-solve refusal.
    """
    builder = _load_builder_module()
    prepared_pool = terminal_mode in {"puf_tail", "spm_missing_pool"}
    # The two stored-input modes (microcosm#1026) are green register runs in
    # every other respect, so their only failure is the one they inject.
    stored_input_modes = {"stored_input_refused", "stored_input_premise"}
    green_run = terminal_mode in {
        "qrf_tail_register_green",
        "qrf_tail_register_green_skipped_smoke",
        "evidence_certification",
        "certification_checks_refused",
        *stored_input_modes,
    }
    qrf_tail_register_modes = {
        "qrf_tail_register",
        "qrf_tail_register_clean",
        "qrf_tail_register_green",
        "qrf_tail_register_green_skipped_smoke",
        "evidence_certification",
        "certification_checks_refused",
        *stored_input_modes,
    }
    clean_run = terminal_mode == "qrf_tail_register_clean" or green_run
    dry_run_modes = {
        "dry_run",
        "dry_run_degraded",
        "dry_run_refusal",
        "dry_run_bad_register",
    }
    dry_run_report = tmp_path / "dry-run" / "gates.json"
    checkpoint_run = terminal_mode == "target_frame_checkpoint"
    # Outside ``out``, so the no-H5-under-out sweep below still pins that a
    # failed run leaves no release artifact.
    target_frame_checkpoint_path = (
        tmp_path / "checkpoints" / "target_frame_checkpoint.h5"
    )
    # What ``git rev-parse HEAD`` returns here; distinct from the short-commit
    # sentinel so the checkpoint can only have received the full commit.
    harness_full_commit = "c0de" * 10
    release_id = (
        "populace-us-2024-k2-gate-failure-test"
        if terminal_mode == "puf_tail"
        else "populace-us-2024-k4-gate-failure-test"
        if terminal_mode == "spm_missing_pool"
        else "populace-us-2024-gate-failure-test"
    )
    base_h5 = tmp_path / "base.h5"
    pool_manifest = tmp_path / "pool.manifest.json"
    weeks_source = tmp_path / "asecpub23csv.zip"
    acs_person_zip = tmp_path / "csv_pus.zip"
    acs_household_zip = tmp_path / "csv_hus.zip"
    facts = tmp_path / "facts.jsonl"
    out = tmp_path / "out"
    base_h5.write_bytes(b"h5")
    pool_manifest.write_text("fixture", encoding="utf-8")
    facts.write_text("{}\n")
    target_spec = TargetSpec(
        name="amount",
        entity="household",
        measure="income",
        value=100.0,
        source="fixture",
        metadata={"source_measure_id": "payment_amount"},
    )
    registry = TargetRegistry((target_spec,), country="us")
    result = SimpleNamespace(
        skipped=(),
        diagnostics=(),
        # A calibration result always carries its compiled problem; the
        # pre-export post-export-scoring plan reads its targets (#956).
        problem=SimpleNamespace(targets=()),
        initial_loss=2.0,
        final_loss=1.0,
        fraction_within_10pct=1.0,
        l0_lambda=0.2,
        n_nonzero=2,
        frame=SimpleNamespace(n=lambda entity: 2),
        weights=np.asarray([12.0, 35.0]),
        initial_weights=np.asarray([1.0, 1.0]),
        weight_entity="household",
        selection=SimpleNamespace(n_nonzero=2, final_loss=1.5),
    )
    captured: dict[str, object] = {
        "health_stage_events": [],
        "source_stage_events": [],
        "terminal_gate_events": [],
        "spm_stage_calls": [],
    }
    retirement_missing_failure = (
        "person columns missing: ['taxable_403b_distributions', 'keogh_distributions']."
    )

    class FakeFrame:
        # Household-only, shaped like the real ``Frame`` contract: ``schema``
        # is always present, and ``table`` raises ``ValueError`` for an entity
        # the schema does not declare (``Frame.table``). That is what lets the
        # pre-calibration SPM composition advisory degrade to a notice here
        # instead of aborting the run before the gate under test.
        schema = EntitySchema(group_entities=("household",))

        def n(self, entity):
            assert entity == "household"
            return 2 if terminal_mode == "puf_tail" else 4

        def table(self, entity):
            if terminal_mode == "spm_missing_pool" and entity == "person":
                return pd.DataFrame(
                    {"person_id": [1, 2, 3, 4], "age": [30, 40, 16, 17]}
                )
            if entity != "household":
                raise ValueError(
                    f"Unknown entity {entity!r}; schema declares "
                    f"{list(self.schema.entities)}."
                )
            size = self.n("household")
            return pd.DataFrame({"household_id": np.arange(1, size + 1, dtype="int64")})

        def weights_for(self, entity):
            assert entity == "household"
            return Weights(
                np.ones(self.n("household"), dtype=np.float64),
                WeightKind.IMPORTANCE,
            )

    class FakeExportFrame:
        # Household-only, shaped like the real ``Frame`` contract for the same
        # reason ``FakeFrame`` above is: ``schema`` is always present and
        # ``table`` raises ``ValueError`` for an entity the schema does not
        # carry. That is what lets the batched SPM composition gate contribute
        # one "cannot be classified" failure line to this run's report — the
        # degraded-mode behaviour this test's cofailure contract expects — with
        # no attribute the real frame lacks.
        schema = EntitySchema(group_entities=("household",))

        def n(self, entity):
            assert entity == "household"
            return 2

        def weights_for(self, entity):
            assert entity == "household"
            return Weights(
                np.asarray([12.0, 35.0]),
                WeightKind.CALIBRATED,
            )

        def table(self, entity):
            if entity != "household":
                raise ValueError(
                    f"Unknown entity {entity!r}; schema declares "
                    f"{list(self.schema.entities)}."
                )
            return pd.DataFrame({"household_id": np.asarray([10, 20], dtype="int64")})

    if prepared_pool:
        loss_basis = builder._fiscal_target_loss_basis(registry, np.ones(1))
        incumbent = tmp_path / "incumbent.json"
        incumbent.write_text(
            json.dumps(
                {
                    # The earlier release's full hash differs from this
                    # build's: only target names and values are compared.
                    "target_surface": {
                        "sha256": "0" * 64,
                        "names_sha256": "e" * 64,
                        "values_sha256": "f" * 64,
                        "n_targets": 0,
                    },
                    "build": {"target_loss_basis": loss_basis},
                    "targets": [],
                }
            ),
            encoding="utf-8",
        )
        incumbent_sha256 = (
            __import__("hashlib").sha256(incumbent.read_bytes()).hexdigest()
        )
        argv = [
            "build_us_fiscal_refresh_release.py",
            "--pool-manifest",
            str(pool_manifest),
            "--pool-manifest-sha256",
            "a" * 64,
            "--pool-release-id",
            "fixture-publication",
            "--exact-k",
            "N",
            "--exact-k-pi-hi",
            "0.95",
            "--seed",
            "17",
            "--ledger-facts",
            str(facts),
            "--ledger-facts-sha256",
            "b" * 64,
            "--ledger-manifest-sha256",
            "c" * 64,
            "--incumbent-diagnostics",
            str(incumbent),
            "--incumbent-diagnostics-sha256",
            incumbent_sha256,
            "--frozen-target-names-sha256",
            "e" * 64,
            "--frozen-target-values-sha256",
            "f" * 64,
            "--out",
            str(out),
            "--release-id",
            release_id,
            "--no-target-frame-checkpoint",
            "--no-staging",
        ]
    else:
        argv = [
            "build_us_fiscal_refresh_release.py",
            "--base-h5",
            str(base_h5),
            "--ledger-facts",
            str(facts),
            "--out",
            str(out),
            "--release-id",
            release_id,
            "--asec-2023-weeks-unemployed-source",
            str(weeks_source),
            *(
                ["--target-frame-checkpoint", str(target_frame_checkpoint_path)]
                if checkpoint_run
                else ["--no-target-frame-checkpoint"]
            ),
        ]
    if terminal_mode != "telemetry" and not prepared_pool:
        argv.append("--no-staging")
    if terminal_mode == "merge":
        argv.append("--audit-export-targets")
    argv += [
        "--acs-person-zip",
        str(acs_person_zip),
        "--acs-person-sha256",
        "d" * 64,
        "--acs-household-zip",
        str(acs_household_zip),
        "--acs-household-sha256",
        "f" * 64,
    ]
    if terminal_mode == "crash":
        # Nonexistent incumbent: the degraded-mode guard must record the
        # load failure, null the path for the writer (no re-hash replay of
        # the caught I/O error), and still reach the diagnostics artifact.
        argv += [
            "--incumbent-diagnostics",
            str(tmp_path / "missing-incumbent.json"),
        ]
    if terminal_mode in qrf_tail_register_modes:
        tail_register = tmp_path / "qrf_tail_exclusions.json"
        tail_register.write_text(
            json.dumps(
                {"estate_income": "donor tail concentrated before calibration"}
                if green_run
                else {
                    "estate_income": "measured concentrated on another lineage",
                    "bond_assets": "measured concentrated on another lineage",
                }
            )
        )
        argv += ["--qrf-tail-concentration-exclusions", str(tail_register)]
    if green_run:
        export_mass_reference = tmp_path / "reference_populace_us_2024.h5"
        export_mass_reference.write_bytes(b"reference h5")
        argv += [
            "--export-input-mass-reference-h5",
            str(export_mass_reference),
            "--skip-reform-validation",
            "--skip-demographics",
        ]
        if terminal_mode == "qrf_tail_register_green_skipped_smoke":
            argv.append("--skip-reform-coverage-smoke")
    if terminal_mode in dry_run_modes:
        argv += ["--dry-run-gates-report", str(dry_run_report)]
    if terminal_mode == "dry_run_bad_register":
        argv += [
            "--qrf-tail-concentration-exclusions",
            str(tmp_path / "no_such_register.json"),
        ]
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(builder, "_git_dirty", lambda: False)
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])

    def fake_sha256(path):
        if prepared_pool and Path(path) == pool_manifest:
            return "a" * 64
        if Path(path) == weeks_source:
            return "weeks-source-sha"
        return "base-sha"

    monkeypatch.setattr(
        builder,
        "_sha256",
        fake_sha256,
    )
    monkeypatch.setattr(
        builder,
        "_git_output",
        lambda *args: (
            harness_full_commit if args == ("rev-parse", "HEAD") else "commit"
        ),
    )
    monkeypatch.setattr(
        builder,
        "_assert_cd_vintage_support_matches",
        lambda h5_path, crosswalk_metadata, **kwargs: None,
    )
    # The stub base is not an HDF5 file, and it records no location rule.
    monkeypatch.setattr(builder, "_read_base_location_attributes", lambda h5_path: {})
    if terminal_mode == "telemetry":

        class LiveTelemetry:
            run_id = "live-telemetry-test"
            repo_id = "policyengine/populace-us-staging"
            uploads_succeeded = 3
            staging_bundle = SimpleNamespace(
                delivery_summary={
                    "contract_version": 2,
                    "enabled": True,
                    "mode": "local_and_remote",
                    "run_id": "live-telemetry-test",
                    "configured_repository": "policyengine/populace-us-staging",
                    "upload_attempts": 3,
                    "upload_successes": 3,
                    "read_back": "not_requested",
                    "last_error_code": None,
                    "opt_out_reason": None,
                }
            )
            staging_opt_out_reason = None

            def stage(self, stage, **details):
                captured.setdefault("telemetry_events", []).append(("stage", stage))
                if stage == "weeks_unemployed_input":
                    captured["weeks_unemployed_telemetry"] = dict(details)

            def attach_artifact(self, name, path, **details):
                captured.setdefault("telemetry_events", []).append(
                    ("attach_artifact", name)
                )
                if name == "calibration_diagnostics" and not captured.get(
                    "telemetry_crashed"
                ):
                    captured["telemetry_crashed"] = True
                    raise RuntimeError(
                        "calibration diagnostics attach exploded "
                        "[telemetry-crash-sentinel]"
                    )

            def calibration_progress(self, event):
                captured.setdefault("telemetry_events", []).append(
                    ("calibration_progress", event.get("kind"))
                )

            def complete(self):
                captured.setdefault("telemetry_events", []).append(
                    ("complete", "complete")
                )

        live_telemetry = LiveTelemetry()
        monkeypatch.setattr(
            builder,
            "_build_progress",
            lambda *args, **kwargs: live_telemetry,
        )
    if terminal_mode == "merge":
        # An export audit that errors on a failed build joins its failures.
        def failing_export_audit(path, result, target_specs, **kwargs):
            captured["export_audit_kwargs"] = kwargs
            raise AssertionError("export audit sentinel")

        monkeypatch.setattr(
            builder, "_assert_export_matches_calibration", failing_export_audit
        )
    if terminal_mode in {"merge", "crash", "target_frame_checkpoint"}:
        # A build whose release gates fail still writes its H5 (microcosm#1585
        # item 11, PR 4a). These modes keep the real engine's gates and fake
        # only its writer.
        def fake_failed_write_dataset(self, frame, path, *, period):
            captured["written_dataset"] = Path(path)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(b"release h5")

        monkeypatch.setattr(
            builder.PolicyEngineUSEngine, "write_dataset", fake_failed_write_dataset
        )
    if terminal_mode in {
        "integrity",
        "retirement",
        "telemetry",
        "puf_tail",
        "spm_missing_pool",
        "qrf_tail_register",
        "qrf_tail_register_clean",
        "qrf_tail_register_green",
        "qrf_tail_register_green_skipped_smoke",
        "evidence_certification",
        "certification_checks_refused",
        *stored_input_modes,
    }:

        def fake_write_dataset(frame, path, *, period):
            captured["written_dataset"] = Path(path)
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(b"release h5")

        monkeypatch.setattr(
            builder,
            "PolicyEngineUSEngine",
            lambda: SimpleNamespace(write_dataset=fake_write_dataset),
        )

        def fake_input_coverage_gate(frame, engine):
            captured["terminal_gate_events"].append("input_coverage")
            # Route A PR-3: by the first terminal gate, no verdict from a
            # superseded attempt may remain, whether or not this run's gate
            # would rewrite it.
            captured["gate_evidence_on_disk_at_first_gate"] = sorted(
                filename
                for filename in builder.US_RELEASE_GATE_EVIDENCE_FILES.values()
                if (out / builder.US_BUILD_FILES_DIRECTORY / filename).exists()
            )
            captured["stale_gate_evidence_at_first_gate"] = sorted(
                filename
                for filename in captured["gate_evidence_on_disk_at_first_gate"]
                if (out / builder.US_BUILD_FILES_DIRECTORY / filename).read_text()
                == '{"stale": true}'
            )
            return builder.GateResult(
                name="us_release_input_coverage",
                passed=True,
                details={"checked": True},
            )

        def fake_export_input_mass_gate(export_frame, base_frame, **kwargs):
            captured["terminal_gate_events"].append("input_mass_parity")
            captured["export_input_mass_kwargs"] = kwargs
            return builder.GateResult(
                name="input_mass_parity",
                passed=True,
                details={"checked": True},
            )

        def fake_qrf_tail_concentration_gate(
            export_frame,
            *,
            reviewed_exclusions,
        ):
            captured["terminal_gate_events"].append("qrf_tail_concentration")
            if green_run:
                # The register's one column is genuinely concentrated (a
                # repeated donor-ceiling value in 100 of 600 carriers), so
                # the reviewed exclusion is used and the register matches.
                captured["qrf_tail_register_seen"] = dict(reviewed_exclusions)
                concentrated = np.zeros(12_000)
                concentrated[:100] = 594_484.0
                concentrated[100:600] = 2_979.0
                return (
                    builder.tail_concentration_gate(
                        {"estate_income": concentrated},
                        {"estate_income": np.ones(12_000)},
                        reviewed_exclusions=reviewed_exclusions,
                    ),
                    {"checked_sparse_columns": ["estate_income"]},
                )
            if terminal_mode in qrf_tail_register_modes:
                # The real gate on a dispersed column: estate_income is
                # checked and below threshold (stale), bond_assets never
                # reaches the gate (absent), so the register mismatches.
                captured["qrf_tail_register_seen"] = dict(reviewed_exclusions)
                dispersed = np.zeros(12_000)
                dispersed[:600] = 1_000.0
                return (
                    builder.tail_concentration_gate(
                        {"estate_income": dispersed},
                        {"estate_income": np.ones(12_000)},
                        reviewed_exclusions=reviewed_exclusions,
                    ),
                    {
                        "checked_sparse_columns": ["estate_income"],
                        "absent_columns": ["bond_assets"],
                    },
                )
            return (
                builder.GateResult(
                    name="tail_concentration",
                    passed=True,
                    details={"reviewed_exclusions": []},
                ),
                {"checked": True},
            )

        monkeypatch.setattr(
            builder,
            "us_release_input_coverage_gate",
            fake_input_coverage_gate,
        )
        monkeypatch.setattr(
            builder,
            "_export_input_mass_gate",
            fake_export_input_mass_gate,
        )
        monkeypatch.setattr(
            builder,
            "_qrf_tail_concentration_gate",
            fake_qrf_tail_concentration_gate,
        )
    if clean_run:
        # The household-only fake export frame cannot be classified, which
        # the batched SPM composition gate records as a failure line. The
        # clean run needs an empty batch before the tail gate, so the
        # composition passes here.
        monkeypatch.setattr(
            builder,
            "_spm_composition_gate_failures",
            lambda frame, *, stage: ([], {"evaluated": True, "fixture": stage}),
        )

    # The stored-input gate (microcosm#1026) and its post-write check read the
    # installed policyengine-us, absent in the fast lane, and the fake writer
    # writes placeholder bytes, not an H5. So both are stubbed. They pass
    # except in the two stored-input modes, which pin how _main acts on each
    # verdict; test_us_stored_input_register.py pins the gate and the check.
    def fake_stored_input_gate(frame, *, stage):
        captured.setdefault("stored_input_gate_stages", []).append(stage)
        if terminal_mode == "stored_input_refused":
            return (
                [STORED_INPUT_REFUSAL_FIXTURE],
                {**STORED_INPUT_GATE_DETAILS, "refused": ["would_claim_wic"]},
            )
        return ([], dict(STORED_INPUT_GATE_DETAILS))

    monkeypatch.setattr(builder, "_stored_input_gate_failures", fake_stored_input_gate)

    def fake_written_stored_input_check(path, pre_export):
        captured["stored_input_post_write_check"] = (
            Path(path),
            captured.get("written_dataset"),
        )
        # A failed build's written file can fail its premise too
        # (microcosm#1585 item 11, PR 4a): the merge run's failure joins its
        # release gate failures.
        if terminal_mode in {"stored_input_premise", "merge"}:
            return STORED_INPUT_PREMISE_FIXTURE
        return None

    monkeypatch.setattr(
        builder,
        "_written_stored_input_verdict_mismatch",
        fake_written_stored_input_check,
    )
    # The consistency/contract preflights hit the installed policyengine-us
    # (absent in CI); this test pins diagnostics ordering, not engine metadata.
    monkeypatch.setattr(
        builder, "assert_validation_leaf_registry_current", lambda: None
    )
    monkeypatch.setattr(
        builder, "assert_release_input_coverage_manifest_current", lambda: None
    )
    monkeypatch.setattr(builder, "assert_take_up_contract_current", lambda: None)
    monkeypatch.setattr(builder, "assert_take_up_treatments_consistent", lambda: None)
    monkeypatch.setattr(
        builder,
        "assert_puf_capital_gains_tail_survives_selection",
        lambda base_frame, selected_frame, *, require_present=False: {
            "passed": True,
            "status": "fixture",
        },
    )
    monkeypatch.setattr(
        builder,
        "load_ledger_consumer_artifact",
        lambda path, **kwargs: SimpleNamespace(
            facts=({"fact": 1},),
            facts_sha256="facts-sha",
            manifest_sha256=None,
            fact_schema_versions=(),
            provenance=lambda: {
                "path_name": "facts.jsonl",
                "fact_row_count": 1,
                "facts_sha256": "facts-sha",
                "schema_version": None,
                "manifest_sha256": None,
            },
        ),
    )
    # The invented feed is not the committed pin; this test is about the
    # corridor contract, not the pin, which has its own tests. Nor does it
    # carry the ESI anchor's B4923C facts (checked in test_us_esi_premiums).
    monkeypatch.setattr(
        builder, "_check_committed_us_ledger_feed_pin", lambda *a, **k: None
    )
    monkeypatch.setattr(
        builder, "us_esi_premiums_anchor_feed_mismatches", lambda facts: []
    )
    monkeypatch.setattr(
        builder,
        "compile_us_fiscal_target_registry",
        lambda facts, **kwargs: registry,
    )
    monkeypatch.setattr(
        builder,
        "target_profile_coverage_gate",
        lambda specs, requirements: builder.GateResult(
            name="target_profile_coverage",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder, "assert_target_parity_manifest_current", lambda **kwargs: None
    )
    monkeypatch.setattr(
        builder,
        "us_release_target_parity_gate",
        lambda registry, **kwargs: builder.GateResult(
            name="us_release_target_parity",
            passed=True,
            details={"checked": True},
        ),
    )

    def fake_load_frame(path, *, expected_sha256=None):
        captured["source_stage_events"].append("load_frame")
        return FakeFrame()

    monkeypatch.setattr(builder, "_load_frame", fake_load_frame)
    if prepared_pool:

        def fake_load_pool(path, *, expected_manifest_sha256):
            assert path == pool_manifest
            assert expected_manifest_sha256 == "a" * 64
            return (
                FakeFrame(),
                {
                    "publication_run_id": "fixture-publication",
                    "agreement_gate": {"passed": True, "gates": {}},
                    "pool_h5": {
                        "path": str(base_h5),
                        "sha256": "1" * 64,
                        "size_bytes": base_h5.stat().st_size,
                    },
                    "agreement_diagnostics": {"sha256": "2" * 64},
                },
                builder.AuthenticatedPoolH5(
                    path=base_h5.resolve(),
                    sha256=__import__("hashlib")
                    .sha256(base_h5.read_bytes())
                    .hexdigest(),
                    size_bytes=base_h5.stat().st_size,
                    publication_run_id="fixture-publication",
                    manifest_sha256="a" * 64,
                ),
            )

        monkeypatch.setattr(
            builder,
            "load_simulation_ready_us_multispine_pool",
            fake_load_pool,
        )
        monkeypatch.setattr(
            builder,
            "_person_population",
            lambda frame: builder.US_BASE_PERSON_POPULATION_BENCHMARK,
        )

    def fake_load_weeks_unemployed_source(path, **kwargs):
        captured["source_stage_events"].append("load_weeks_source")
        captured["weeks_unemployed_source_path"] = Path(path)
        captured["weeks_unemployed_source_load_kwargs"] = kwargs
        return pd.DataFrame({"LKWEEKS": [0, 12]})

    def fake_with_weeks_unemployed(
        frame,
        *,
        seed,
        time_period,
        asec_2023_source,
    ):
        captured["source_stage_events"].append("weeks_stage")
        captured["weeks_unemployed_stage_seed"] = seed
        captured["weeks_unemployed_stage_period"] = time_period
        captured["weeks_unemployed_stage_source"] = asec_2023_source
        return frame

    def fake_weeks_unemployed_signal_gate(frame, **_thresholds):
        captured["source_stage_events"].append("weeks_gate")
        captured["weeks_unemployed_gate_called"] = True
        return builder.GateResult(
            name="weeks_unemployed_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "load_asec_2023_weeks_unemployed_source",
        fake_load_weeks_unemployed_source,
    )
    monkeypatch.setattr(
        builder,
        "with_us_weeks_unemployed",
        fake_with_weeks_unemployed,
    )
    monkeypatch.setattr(
        builder,
        "us_weeks_unemployed_signal_gate",
        fake_weeks_unemployed_signal_gate,
    )

    def fake_ssi_reporter_source_ids(frame):
        captured["source_stage_events"].append("ssi_reporters")
        return frozenset({"asec-reporter"})

    monkeypatch.setattr(
        builder,
        "us_ssi_take_up_reporter_source_ids",
        fake_ssi_reporter_source_ids,
    )
    repair_payload = {
        "method": "rescale_household_weights_to_census_person_population",
        "applied": True,
        "factor": 2.0,
    }

    def fake_base_population_mass_repair(frame):
        captured["source_stage_events"].append("population_repair")
        return frame, repair_payload

    monkeypatch.setattr(
        builder,
        "_with_base_population_mass_repair",
        fake_base_population_mass_repair,
    )
    ss_repair_payload = {
        "method": "rescale_social_security_component_leaves_to_ssa_targets",
        "applied": True,
    }
    monkeypatch.setattr(
        builder,
        "_with_social_security_component_value_repair",
        lambda frame, specs: (frame, ss_repair_payload),
    )
    cgd_repair_payload = {
        "method": "rescale_non_sch_d_capital_gains_to_soi_table_1_4_fact",
        "applied": True,
    }
    monkeypatch.setattr(
        builder,
        "_with_non_sch_d_cgd_value_repair",
        lambda frame, specs: (frame, cgd_repair_payload),
    )
    monkeypatch.setattr(
        builder,
        "_base_population_scale_gate",
        lambda frame, *, mass_repair=None: builder.GateResult(
            name="base_population_scale",
            passed=True,
            details={"checked": True, "mass_repair": mass_repair},
        ),
    )
    monkeypatch.setattr(
        builder,
        "with_us_qbi_input_reconciliation",
        lambda frame: frame,
    )
    monkeypatch.setattr(
        builder,
        "us_qbi_inputs_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="qbi_inputs_signal",
            passed=True,
            details={"checked": True},
        ),
    )

    def fake_farm_business_income_signal_gate(frame, **_thresholds):
        captured["farm_business_income_gate_called"] = True
        return builder.GateResult(
            name="farm_business_income_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "us_farm_business_income_signal_gate",
        fake_farm_business_income_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "us_domestic_production_ald_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="domestic_production_ald_signal",
            passed=True,
            details={"checked": True},
        ),
    )

    def fake_child_support_signal_gate(frame):
        captured["child_support_gate_called"] = True
        return builder.GateResult(
            name="child_support_inputs_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "us_child_support_signal_gate",
        fake_child_support_signal_gate,
    )

    def fake_disability_benefits_signal_gate(frame):
        captured["disability_benefits_gate_called"] = True
        return builder.GateResult(
            name="disability_benefits_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "us_disability_benefits_signal_gate",
        fake_disability_benefits_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "us_workers_compensation_signal_gate",
        lambda frame: builder.GateResult(
            name="workers_compensation_signal",
            passed=True,
            details={"checked": True},
        ),
    )

    def fake_educator_expense_signal_gate(frame, **_thresholds):
        captured["educator_expense_gate_called"] = True
        return builder.GateResult(
            name="educator_expense_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "us_educator_expense_signal_gate",
        fake_educator_expense_signal_gate,
    )

    def fake_form_4952_election_signal_gate(frame, **_thresholds):
        captured["form_4952_election_gate_called"] = True
        return builder.GateResult(
            name="form_4952_election_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "us_form_4952_election_signal_gate",
        fake_form_4952_election_signal_gate,
    )

    def fake_salt_refund_income_signal_gate(frame, **_thresholds):
        captured["salt_refund_income_gate_called"] = True
        return builder.GateResult(
            name="salt_refund_income_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "us_salt_refund_income_signal_gate",
        fake_salt_refund_income_signal_gate,
    )

    def fake_capital_gain_details_signal_gate(frame, **_thresholds):
        captured["capital_gain_details_gate_called"] = True
        return builder.GateResult(
            name="capital_gain_details_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "us_capital_gain_details_signal_gate",
        fake_capital_gain_details_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "with_us_childcare_inputs",
        lambda frame, *, seed, time_period, allow_existing_without_source: frame,
    )
    monkeypatch.setattr(
        builder,
        "us_childcare_signal_gate",
        lambda frame: builder.GateResult(
            name="childcare_inputs_signal",
            passed=True,
            details={"checked": True},
        ),
    )

    monkeypatch.setattr(
        builder,
        "with_us_energy_subsidy_input",
        lambda frame, *, seed, time_period, allow_existing_without_source: frame,
    )

    def fake_energy_subsidy_signal_gate(frame):
        captured["energy_subsidy_gate_called"] = True
        return builder.GateResult(
            name="energy_subsidy_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "us_energy_subsidy_signal_gate",
        fake_energy_subsidy_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "us_alimony_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="alimony_inputs_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_casualty_loss_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="casualty_loss_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_misc_itemized_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="misc_itemized_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "with_us_retirement_contribution_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "us_retirement_contributions_signal_gate",
        lambda frame: builder.GateResult(
            name="retirement_contributions_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "with_us_immigration_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "us_immigration_composition_gate",
        lambda frame: builder.GateResult(
            name="immigration_composition",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "with_us_take_up_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_hours_worked_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_snap_take_up_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_eligibility_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_relationship_inputs",
        lambda frame, *, seed, time_period: frame,
    )

    def fake_with_spm_independence_role(frame, *, seed, time_period):
        # The release wrapper deliberately resolves the pinned local cache;
        # source-path overrides belong to the base builder's CLI.
        captured["spm_stage_calls"].append({"seed": seed, "time_period": time_period})
        return frame

    monkeypatch.setattr(
        builder, "with_us_spm_independence_role", fake_with_spm_independence_role
    )
    monkeypatch.setattr(
        builder,
        "with_us_medicare_take_up_input",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_retirement_distribution_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_education_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_pregnancy_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_wic_claim_input",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "with_us_snap_discretionary_exemption_inputs",
        lambda frame, *, seed, time_period: frame,
    )
    monkeypatch.setattr(
        builder,
        "us_take_up_signal_gate",
        lambda frame: builder.GateResult(
            name="take_up_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_take_up_participation_diagnostics",
        lambda frame: {
            "schema_version": 1,
            "classification": "release_diagnostics",
            "programs": [],
            "gate": {"passed": True},
        },
    )
    monkeypatch.setattr(
        builder,
        "us_hours_worked_signal_gate",
        lambda frame: builder.GateResult(
            name="hours_worked_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_snap_take_up_signal_gate",
        lambda frame: builder.GateResult(
            name="snap_take_up_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_eligibility_inputs_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="eligibility_inputs_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_relationship_inputs_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="relationship_inputs_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    if terminal_mode == "spm_missing_pool":
        real_spm_gate = builder.us_spm_independence_role_signal_gate

        def recording_spm_gate(frame, **thresholds):
            gate = real_spm_gate(frame, **thresholds)
            captured["spm_signal_gate"] = gate
            return gate

        monkeypatch.setattr(
            builder, "us_spm_independence_role_signal_gate", recording_spm_gate
        )
    else:
        monkeypatch.setattr(
            builder,
            "us_spm_independence_role_signal_gate",
            lambda frame, **_thresholds: builder.GateResult(
                name="spm_independence_role_signal",
                passed=True,
                details={"checked": True},
            ),
        )
    monkeypatch.setattr(
        builder,
        "us_medicare_take_up_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="medicare_take_up_input_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_prior_year_income_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="prior_year_income_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_housing_inputs_signal_gate",
        lambda frame: builder.GateResult(
            name="housing_inputs_signal",
            passed=True,
            details={"checked": True},
        ),
    )

    def fake_retirement_distributions_signal_gate(frame, **_thresholds):
        missing = terminal_mode == "retirement"
        return builder.GateResult(
            name="retirement_distributions_signal",
            passed=not missing,
            failures=((retirement_missing_failure,) if missing else ()),
            details=(
                {
                    "missing": [
                        "taxable_403b_distributions",
                        "keogh_distributions",
                    ]
                }
                if missing
                else {"checked": True}
            ),
        )

    monkeypatch.setattr(
        builder,
        "us_retirement_distributions_signal_gate",
        fake_retirement_distributions_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "us_education_inputs_signal_gate",
        lambda frame: builder.GateResult(
            name="education_inputs_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_pregnancy_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="pregnancy_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_reported_coverage_vintage_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="reported_coverage_vintage_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_wic_claim_signal_gate",
        lambda frame: builder.GateResult(
            name="wic_claim_input_signal",
            passed=True,
            details={"checked": True},
        ),
    )
    monkeypatch.setattr(
        builder,
        "us_snap_discretionary_exemption_signal_gate",
        lambda frame, **_thresholds: builder.GateResult(
            name="snap_discretionary_exemption_signal",
            passed=True,
            details={"checked": True},
        ),
    )

    def fake_join_acs_release_predictors(frame, **kwargs):
        captured["source_stage_events"].append("acs_predictor_join")
        captured["acs_predictor_join_kwargs"] = kwargs
        return SimpleNamespace(
            frame=frame,
            receipt={"enabled": True, "join": {"acs_source_people": 3}},
        )

    monkeypatch.setattr(
        builder,
        "join_acs_release_predictors",
        fake_join_acs_release_predictors,
    )
    monkeypatch.setattr(
        builder,
        "fetch_scf_2022_summary_extract",
        lambda *args, **kwargs: Path("rscfp2022.dta"),
    )

    scf_summary_checked_sha256 = "5c" * 32

    def fake_require_pinned_scf_2022_summary_extract(path, *, require_current):
        captured["scf_summary_extract_checked"] = path
        captured["scf_summary_require_current"] = require_current
        return scf_summary_checked_sha256

    def fake_load_scf_financial_asset_donor(path, *, expected_member_sha256=None):
        # The guard has already checked this path, and its digest comes along.
        assert captured["scf_summary_extract_checked"] == path
        captured["scf_wealth_expected_sha256"] = expected_member_sha256
        return pd.DataFrame()

    monkeypatch.setattr(
        builder,
        "require_pinned_scf_2022_summary_extract",
        fake_require_pinned_scf_2022_summary_extract,
    )
    monkeypatch.setattr(
        builder,
        "load_scf_2022_financial_asset_donor",
        fake_load_scf_financial_asset_donor,
    )

    class FakeSippDecemberPersonRows:
        pass

    def fake_read_sipp_december_person_rows(
        path,
        *,
        columns,
        expected_sha256=None,
        expected_size_bytes=None,
    ):
        captured.setdefault("sipp_person_file_reads", []).append(
            {
                "path": path,
                "columns": tuple(columns),
                "sha256": expected_sha256,
                "size_bytes": expected_size_bytes,
            }
        )
        person_rows = FakeSippDecemberPersonRows()
        captured["sipp_person_rows_reference"] = weakref.ref(person_rows)
        return person_rows

    def fake_sipp_donor_builder(donor_name):
        def build_donor(person_rows, **options):
            captured.setdefault("sipp_donor_builds", []).append(
                (
                    donor_name,
                    person_rows is captured["sipp_person_rows_reference"](),
                    options,
                )
            )
            return pd.DataFrame()

        return build_donor

    monkeypatch.setattr(
        builder,
        "fetch_sipp_2023_financial_asset_donor",
        lambda *args, **kwargs: Path("pu2023.csv"),
    )
    monkeypatch.setattr(
        builder,
        "read_sipp_december_person_rows",
        fake_read_sipp_december_person_rows,
    )

    def fake_snap_fill_asset_propensity(person_rows):
        captured["snap_fill_propensity_measured_from_shared_rows"] = (
            person_rows is captured["sipp_person_rows_reference"]()
        )
        return None

    monkeypatch.setattr(
        builder, "_snap_fill_asset_propensity", fake_snap_fill_asset_propensity
    )
    for builder_name, donor_name in (
        ("build_sipp_2023_financial_asset_donor", "financial_assets"),
        ("build_sipp_2023_ssi_disability_donor", "ssi_disability"),
        ("build_sipp_2023_head_start_donor", "head_start"),
        ("build_sipp_2023_vehicle_donor", "vehicles"),
        ("build_sipp_2023_voluntary_filing_donor", "voluntary_filing"),
    ):
        monkeypatch.setattr(
            builder,
            builder_name,
            fake_sipp_donor_builder(donor_name),
        )

    def fake_with_scf_wealth_inputs(
        frame, *, seed, time_period, scf_donor, sipp_donor=None
    ):
        captured["source_stage_events"].append("scf_wealth")
        captured["sipp_scf_wealth_blend_called"] = sipp_donor is not None
        return frame

    monkeypatch.setattr(
        builder,
        "with_us_scf_wealth_inputs",
        fake_with_scf_wealth_inputs,
    )

    def fake_scf_wealth_signal_gate(frame, *, require_sipp_blend=False, **_thresholds):
        captured["sipp_scf_wealth_blend_gate_required"] = require_sipp_blend
        return builder.GateResult(
            name="scf_wealth_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "us_scf_wealth_signal_gate",
        fake_scf_wealth_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "fetch_scf_2022_full_extract",
        lambda *args, **kwargs: Path("p22i6.dta"),
    )

    def fake_load_scf_auto_loan_donor(
        summary_path,
        full_path,
        *,
        expected_summary_member_sha256=None,
        expected_full_member_sha256=None,
    ):
        assert captured["scf_summary_extract_checked"] == summary_path
        captured["scf_auto_summary_path"] = summary_path
        captured["scf_auto_full_path"] = full_path
        captured["scf_auto_expected_summary_sha256"] = expected_summary_member_sha256
        captured["scf_auto_expected_full_sha256"] = expected_full_member_sha256
        return pd.DataFrame()

    def fake_with_scf_auto_loan_inputs(
        frame, *, seed, time_period, scf_auto_loan_donor
    ):
        captured["scf_auto_stage_called"] = True
        return frame

    monkeypatch.setattr(
        builder,
        "load_scf_2022_auto_loan_donor",
        fake_load_scf_auto_loan_donor,
    )
    monkeypatch.setattr(
        builder,
        "with_us_scf_auto_loan_inputs",
        fake_with_scf_auto_loan_inputs,
    )
    monkeypatch.setattr(
        builder,
        "us_scf_auto_loans_signal_gate",
        lambda frame: builder.GateResult(
            name="scf_auto_loans_signal",
            passed=True,
            details={"checked": True},
        ),
    )

    def fake_with_sipp_vehicle_inputs(frame, *, seed, time_period, sipp_donor):
        captured["sipp_vehicle_stage_called"] = True
        captured["sipp_vehicle_seed"] = seed
        return frame

    def fake_sipp_vehicles_signal_gate(frame, **_thresholds):
        captured["sipp_vehicle_gate_called"] = True
        return builder.GateResult(
            name="sipp_vehicles_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "with_us_sipp_vehicle_inputs",
        fake_with_sipp_vehicle_inputs,
    )
    monkeypatch.setattr(
        builder,
        "us_sipp_vehicles_signal_gate",
        fake_sipp_vehicles_signal_gate,
    )

    def fake_with_ssi_disability_criteria(frame, *, seed, time_period, sipp_donor):
        captured["ssi_disability_stage_called"] = True
        captured["ssi_disability_seed"] = seed
        return frame

    def fake_ssi_disability_signal_gate(frame, **_thresholds):
        captured["ssi_disability_gate_called"] = True
        return builder.GateResult(
            name="ssi_disability_criteria_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "with_us_ssi_disability_criteria",
        fake_with_ssi_disability_criteria,
    )
    monkeypatch.setattr(
        builder,
        "us_ssi_disability_criteria_signal_gate",
        fake_ssi_disability_signal_gate,
    )

    def fake_with_sipp_head_start_input(
        frame,
        *,
        seed,
        time_period,
        sipp_donor,
    ):
        captured["sipp_head_start_stage_called"] = True
        captured["sipp_head_start_seed"] = seed
        captured["sipp_head_start_period"] = time_period
        captured["sipp_head_start_donor"] = sipp_donor
        return frame

    def fake_sipp_head_start_signal_gate(frame):
        captured["sipp_head_start_gate_called"] = True
        return builder.GateResult(
            name="sipp_head_start_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "with_us_sipp_head_start_input",
        fake_with_sipp_head_start_input,
    )
    monkeypatch.setattr(
        builder,
        "us_sipp_head_start_signal_gate",
        fake_sipp_head_start_signal_gate,
    )

    def fake_ssi_uncapped_amount(
        frame,
        *,
        simulation=None,
        maximum_microsim_batch_size=None,
        refuse_population_aggregates=None,
        input_run_workers=None,
    ):
        captured.setdefault("ssi_uncapped_refusals", []).append(
            refuse_population_aggregates
        )
        captured.setdefault("ssi_input_run_requests", []).append(input_run_workers)
        captured["ssi_uncapped_stage_called"] = True
        captured["ssi_uncapped_batch_size"] = maximum_microsim_batch_size
        values = np.zeros(4, dtype=np.float64)
        captured.setdefault("ssi_uncapped_calls", []).append((frame, values))
        return values

    fake_band_targets = {
        "under_18": 1_001_922.0,
        "18_64": 3_905_779.0,
        "65_plus": 2_382_142.0,
    }

    def fake_band_targets_from_registry(specs):
        captured["ssi_band_targets_specs"] = specs
        return dict(fake_band_targets)

    fake_stage_priors = {"under_18": 0.3, "18_64": 0.4, "65_plus": 0.5}
    # Current schema-4 shape (microcosm#507/#508): main() reconstructs the prior
    # weight basis from these stage diagnostics with the REAL module helper
    # and threads it into the final release-weight measurement.
    fake_stage_diagnostics = {
        "checked": True,
        "schema_version": 4,
        "measurement_phase": "assignment_stage",
        "prior_weight_basis": {
            "kind": "current_frame",
            "source_sha256": None,
            "source_schema_version": None,
        },
        "age_bands": [
            {
                "age_band": key,
                "assignment_prior": prior,
                "prior_basis_candidate_capacity": 1_000.0,
                "prior_basis_reporter_candidate_floor": 100.0,
            }
            for key, prior in fake_stage_priors.items()
        ],
    }

    def fake_with_ssi_take_up(
        frame,
        *,
        uncapped_ssi,
        seed,
        targets,
        reporter_source_ids,
        prior_basis=None,
    ):
        captured["ssi_take_up_stage_called"] = True
        captured["ssi_take_up_seed"] = seed
        captured["ssi_take_up_uncapped"] = np.asarray(uncapped_ssi)
        captured["ssi_take_up_targets"] = dict(targets)
        captured["ssi_reporter_source_ids"] = reporter_source_ids
        captured["ssi_take_up_prior_basis"] = prior_basis
        return frame, dict(fake_stage_diagnostics)

    def fake_ssi_take_up_gate(diagnostics, *, targets):
        captured["ssi_take_up_gate_called"] = True
        gate_calls = captured.setdefault("ssi_take_up_gate_calls", [])
        gate_calls.append({"diagnostics": diagnostics, "targets": dict(targets)})
        captured.setdefault("ssi_event_order", []).append("integrity_gate")
        final_integrity_failure = terminal_mode == "integrity" and len(gate_calls) == 2
        return builder.GateResult(
            name="ssi_take_up",
            passed=not final_integrity_failure,
            failures=(
                ("Bernoulli-law violation [final-integrity-sentinel]",)
                if final_integrity_failure
                else ()
            ),
            details=diagnostics,
        )

    monkeypatch.setattr(
        builder,
        "_ssi_take_up_band_targets_from_registry",
        fake_band_targets_from_registry,
    )
    monkeypatch.setattr(
        builder,
        "_ssi_person_uncapped_amount",
        fake_ssi_uncapped_amount,
    )

    # The post-calibration passes reuse the pre-calibration pass records. The
    # stand-ins keep the frame and values each record was made from, and the
    # reuse runs its recompute on the frame it was given, as a real reuse
    # does for changed households, so the assertions below can check which
    # frame, values and pass function main() wired to each variable.
    def fake_household_pass_record(frame, values, *, variable, reuse_refused=None):
        captured.setdefault("household_pass_records", []).append(
            (variable, frame, values, reuse_refused)
        )
        return SimpleNamespace(variable=variable)

    def fake_reuse_household_pass(
        record,
        frame,
        *,
        recompute,
        maximum_microsim_batch_size,
        description,
        telemetry=None,
        telemetry_stage="take_up_final_diagnostics",
        reuse_refused=None,
    ):
        captured.setdefault("household_pass_reuses", []).append(
            (
                record.variable,
                frame,
                maximum_microsim_batch_size,
                telemetry_stage,
                reuse_refused,
            )
        )
        values = recompute(frame)
        # A real reuse also hands the pass a selection of some households.
        recompute(rerun_selection)
        captured.setdefault("household_pass_values", {})[record.variable] = values
        return SimpleNamespace(values=values)

    rerun_selection = SimpleNamespace(name="selection of rerun households")

    def fake_medicaid_person_eligibility(
        frame,
        *,
        simulation=None,
        maximum_microsim_batch_size=None,
        refuse_population_aggregates=None,
        input_run_workers=None,
    ):
        values = np.zeros(4, dtype=bool)
        captured.setdefault("medicaid_rerun_input_run_requests", []).append(
            input_run_workers
        )
        captured.setdefault("medicaid_eligibility_calls", []).append(
            (frame, maximum_microsim_batch_size, refuse_population_aggregates)
        )
        return values

    monkeypatch.setattr(
        builder, "_medicaid_person_eligibility", fake_medicaid_person_eligibility
    )

    # A reason per frame, so the assertions can check which frame's claiming
    # links each Medicaid record and reuse was judged on.
    def fake_medicaid_claim_crossing(frame):
        return f"claim-crossing:{id(frame)}"

    monkeypatch.setattr(
        builder, "_medicaid_claim_crossing", fake_medicaid_claim_crossing
    )

    monkeypatch.setattr(builder, "_household_pass_record", fake_household_pass_record)
    monkeypatch.setattr(builder, "_reuse_household_pass", fake_reuse_household_pass)
    monkeypatch.setattr(builder, "with_us_ssi_take_up", fake_with_ssi_take_up)
    monkeypatch.setattr(builder, "us_ssi_take_up_gate", fake_ssi_take_up_gate)
    # The digest reads the persisted flag column, which the stub above never
    # writes; the sentinel keeps the checkpoint/cache-identity threading
    # observable without a real assignment (microcosm#507/#508).
    monkeypatch.setattr(
        builder,
        "_ssi_take_up_assignment_digest",
        lambda frame, *, assignment_priors, prior_basis: "ssi-digest-sentinel",
    )

    def fake_with_voluntary_filing_input(frame, *, seed, time_period, sipp_donor):
        captured["voluntary_filing_stage_called"] = True
        captured["voluntary_filing_seed"] = seed
        return frame

    def fake_voluntary_filing_signal_gate(frame, **_thresholds):
        captured["voluntary_filing_gate_called"] = True
        return builder.GateResult(
            name="voluntary_filing_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "with_us_voluntary_filing_input",
        fake_with_voluntary_filing_input,
    )
    monkeypatch.setattr(
        builder,
        "us_voluntary_filing_signal_gate",
        fake_voluntary_filing_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "fetch_sipp_2023_tip_donor",
        lambda *args, **kwargs: Path("pu2023_slim.csv"),
    )

    def fake_load_sipp_tip_donor(path, *, expected_sha256=None):
        captured["sipp_tip_donor_path"] = path
        captured["sipp_tip_donor_sha256"] = expected_sha256
        return pd.DataFrame()

    def fake_with_sipp_tip_inputs(frame, *, seed, time_period, sipp_donor):
        captured["sipp_tip_stage_called"] = True
        captured["sipp_person_rows_alive_at_tip_stage"] = (
            captured["sipp_person_rows_reference"]() is not None
        )
        return frame

    def fake_sipp_tips_signal_gate(frame):
        captured["sipp_tip_gate_called"] = True
        return builder.GateResult(
            name="sipp_tips_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "load_sipp_2023_tip_donor",
        fake_load_sipp_tip_donor,
    )
    monkeypatch.setattr(
        builder,
        "with_us_sipp_tip_inputs",
        fake_with_sipp_tip_inputs,
    )
    monkeypatch.setattr(
        builder,
        "us_sipp_tips_signal_gate",
        fake_sipp_tips_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "fetch_org_2024_donor",
        lambda *args, **kwargs: Path("census_cps_org_2024_wages.csv.gz"),
    )

    def fake_load_org_donor(path, *, expected_content_sha256=None):
        captured["org_donor_path"] = path
        captured["org_donor_sha256"] = expected_content_sha256
        return pd.DataFrame()

    def fake_with_org_inputs(frame, *, seed, time_period, org_donor):
        captured["org_stage_called"] = True
        return frame

    monkeypatch.setattr(builder, "load_org_2024_donor", fake_load_org_donor)
    monkeypatch.setattr(builder, "with_us_org_wages_inputs", fake_with_org_inputs)
    monkeypatch.setattr(
        builder,
        "us_org_wages_signal_gate",
        lambda frame: builder.GateResult(
            name="org_wages_signal", passed=True, details={"checked": True}
        ),
    )
    monkeypatch.setattr(
        builder,
        "_ecps_parity_gate",
        lambda frame: builder.GateResult(
            name="parity",
            passed=True,
            details={"checked": True},
        ),
    )

    def fake_with_aca_outputs(
        frame,
        specs,
        *,
        seed,
        maximum_microsim_batch_size=None,
        input_run_workers=None,
        diagnostics_out=None,
    ):
        captured["health_stage_events"].append("aca")
        captured["aca_input_run_request"] = input_run_workers
        return frame

    monkeypatch.setattr(
        builder,
        "_with_aca_marketplace_source_outputs",
        fake_with_aca_outputs,
    )

    def fake_health_input_signal_gate(frame):
        calls = captured.setdefault("health_input_gate_calls", 0) + 1
        captured["health_input_gate_calls"] = calls
        # Like other-health, this gate has a staging callsite (base frame)
        # before the corridor callsite (export frame). The staging call must
        # succeed — a crash there is green-path and rightly raises; only the
        # corridor call exercises the #547 degraded-mode guard.
        if terminal_mode == "crash" and calls > 1:
            raise RuntimeError("health-input exploded [crash-sentinel]")
        return builder.GateResult(
            name="health_input_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "_health_input_signal_gate",
        fake_health_input_signal_gate,
    )

    def fake_with_medicaid_outputs(
        frame,
        specs,
        *,
        seed,
        substitutions=(),
        maximum_microsim_batch_size=None,
        input_run_workers=None,
        eligibility_recorder=None,
    ):
        captured["health_stage_events"].append("medicaid")
        captured["medicaid_first_pass_frame"] = frame
        captured["medicaid_input_run_request"] = input_run_workers
        if eligibility_recorder is not None:
            eligibility = np.zeros(4, dtype=bool)
            captured["medicaid_first_pass_eligibility"] = eligibility
            eligibility_recorder(frame, eligibility)
        return frame, {}

    def fake_medicaid_gate(diagnostics, *, tolerance):
        captured["health_stage_events"].append("medicaid_gate")
        return builder.GateResult(
            name="medicaid_take_up",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "_with_medicaid_take_up_outputs",
        fake_with_medicaid_outputs,
    )
    monkeypatch.setattr(
        builder,
        "us_medicaid_take_up_gate",
        fake_medicaid_gate,
    )

    def fake_with_other_health_insurance_inputs(
        frame,
        *,
        seed,
        time_period,
        maximum_microsim_batch_size,
        run_batches=None,
    ):
        captured["health_stage_events"].append("other_health")
        captured["other_health_insurance_stage_called"] = True
        captured["other_health_insurance_run_batches"] = run_batches
        captured["other_health_insurance_seed"] = seed
        captured["other_health_insurance_period"] = time_period
        captured["other_health_insurance_batch_size"] = maximum_microsim_batch_size
        return frame

    def fake_other_health_insurance_signal_gate(frame):
        captured["health_stage_events"].append("other_health_gate")
        captured["other_health_insurance_gate_called"] = True
        calls = captured.setdefault("other_health_gate_calls", 0) + 1
        captured["other_health_gate_calls"] = calls
        if calls == 1 or clean_run:
            # Staging call on the base frame passes: the pre-solve gate
            # fails fast by design (nothing to preserve yet). The clean run
            # passes the export-frame call too.
            return builder.GateResult(
                name="other_health_insurance_premiums_signal",
                passed=True,
                details={"checked": True},
            )
        # Export-frame call fails deliberately: the microcosm#547 cofailure
        # regression proves a failing post-solve signal gate batches
        # alongside the SSI delivery failure instead of masking it with an
        # in-place raise (the sparse-selection signal-flattening scenario).
        return builder.GateResult(
            name="other_health_insurance_premiums_signal",
            passed=False,
            failures=("premiums signal flattened [cofailure-sentinel]",),
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "with_us_other_health_insurance_inputs",
        fake_with_other_health_insurance_inputs,
    )
    monkeypatch.setattr(
        builder,
        "us_other_health_insurance_signal_gate",
        fake_other_health_insurance_signal_gate,
    )

    def fake_esi_premiums_signal_gate(frame):
        # Called on the base before the solve and on the export after it.
        captured["esi_premiums_signal_gate_calls"] = (
            captured.get("esi_premiums_signal_gate_calls", 0) + 1
        )
        return builder.GateResult(
            name="esi_premiums_signal",
            passed=True,
            details={"checked": True},
        )

    def fake_esi_premiums_anchor_gate(frame, *, time_period):
        captured.setdefault("esi_premiums_anchor_periods", []).append(time_period)
        return builder.GateResult(
            name="esi_premiums_anchor",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder, "us_esi_premiums_signal_gate", fake_esi_premiums_signal_gate
    )
    monkeypatch.setattr(
        builder, "us_esi_premiums_anchor_gate", fake_esi_premiums_anchor_gate
    )

    def fake_with_snap_state_take_up_outputs(
        frame,
        specs,
        *,
        seed,
        maximum_microsim_batch_size=None,
        input_run_workers=None,
        fill_propensity=None,
    ):
        captured["snap_input_run_request"] = input_run_workers
        return frame, {}

    monkeypatch.setattr(
        builder,
        "_with_snap_state_take_up_outputs",
        fake_with_snap_state_take_up_outputs,
    )
    monkeypatch.setattr(
        builder,
        "us_snap_state_take_up_gate",
        lambda diagnostics, *, tolerance: builder.GateResult(
            name="snap_state_take_up",
            passed=True,
            details={"checked": True},
        ),
    )

    def fake_materialize_target_frame_and_rows(frame, specs, **kwargs):
        captured["materialize_frame"] = frame
        captured["materialize_kwargs"] = kwargs
        return frame, _checkpoint_rows(frame), registry, {"dropped_target_names": []}

    def fake_staged_frame_sha256(frame):
        # The digest itself is tested on real frames; this harness's frame is a
        # household-only fake. Record which frame main() digests, so the run
        # can prove it is the very frame handed to the materializer.
        captured.setdefault("staged_digest_frames", []).append(frame)
        return "staged-frame-sentinel"

    real_write_target_frame_checkpoint = builder._write_target_frame_checkpoint

    def recording_write_target_frame_checkpoint(
        path, *, rows, household_weights, identity, compilation, build_commit
    ):
        captured["checkpoint_write"] = {
            "path": path,
            "rows": rows,
            "household_weights": household_weights,
            "identity": dict(identity),
            "build_commit": build_commit,
        }
        return real_write_target_frame_checkpoint(
            path,
            rows=rows,
            household_weights=household_weights,
            identity=identity,
            compilation=compilation,
            build_commit=build_commit,
        )

    def fake_degenerate_input_signal_gate(frame, engine):
        # In retirement mode this gate ALSO fails: the production masking
        # route (PR #557 round 2 finding 1) was the generic degenerate raise
        # superseding the specific missing-leaf diagnosis. The degraded-mode
        # append must carry BOTH lines to the single terminal batch while the
        # run continues through the solve (the #547/#548 evidence contract).
        if terminal_mode == "dry_run_refusal":
            raise RuntimeError("fixture evaluation crash [dry-run-refusal-sentinel]")
        if terminal_mode in {"retirement", "dry_run_degraded"}:
            return builder.GateResult(
                name="degenerate_input_signal",
                passed=False,
                failures=("keogh_distributions flattened [degenerate-sentinel]",),
                details={"checked": True},
            )
        return builder.GateResult(
            name="degenerate_input_signal",
            passed=True,
            details={"checked": True},
        )

    monkeypatch.setattr(
        builder,
        "_degenerate_input_signal_gate",
        fake_degenerate_input_signal_gate,
    )
    monkeypatch.setattr(
        builder,
        "_materialize_target_frame_and_rows",
        fake_materialize_target_frame_and_rows,
    )
    monkeypatch.setattr(builder, "_staged_frame_sha256", fake_staged_frame_sha256)
    monkeypatch.setattr(
        builder,
        "_write_target_frame_checkpoint",
        recording_write_target_frame_checkpoint,
    )

    def fake_calibrate_l0_refit(*args, **kwargs):
        captured["l0_args"] = args
        captured["l0_kwargs"] = kwargs
        captured["target_loss_weights"] = kwargs["target_loss_weights"]
        captured["target_loss_cap"] = kwargs["target_loss_cap"]
        return result

    real_write_release_diagnostics = builder._write_release_calibration_diagnostics

    def recording_write_release_diagnostics(**kwargs):
        captured["diagnostics"] = kwargs
        return real_write_release_diagnostics(**kwargs)

    def fake_write_calibration_diagnostics(
        result, path, *, target_registry, build, target_surface
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "build": {
                        "release_gates": dict(build["release_gates"]),
                        # The real writer copies ``build`` whole; this block
                        # carries the checkpoint provenance (microcosm#956).
                        "target_compilation": build["target_compilation"],
                        # Route A PR-3: the solve's thread geometry must
                        # survive a gate-failed run, which mints no manifest.
                        **(
                            {"calibration_runtime": build["calibration_runtime"]}
                            if "calibration_runtime" in build
                            else {}
                        ),
                    }
                },
                allow_nan=False,
            )
        )
        return SimpleNamespace(
            status="available",
            path=path,
            schema_version=8,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )

    monkeypatch.setattr(builder, "calibrate_l0_refit", fake_calibrate_l0_refit)
    monkeypatch.setattr(
        builder,
        "target_surface_payload",
        lambda result: {
            # A full hash unlike both the incumbent's and the recorded names
            # and values hashes, so only the names and values can match.
            "sha256": "d" * 64,
            "names_sha256": "e" * 64,
            "values_sha256": "f" * 64,
            "n_targets": 0 if prepared_pool else 1,
        },
    )
    if terminal_mode == "puf_tail":
        # The real receipt type, so ``_main``'s exact-k branch that drops the
        # calibration frames before the export (microcosm#956) runs here.
        ladder_outcome = builder.ExactKLadderCalibration(
            result=result,
            support=np.asarray([0, 1], dtype=np.int64),
            selected_inclusion_probabilities=np.ones(2),
            selection_receipt={
                "k": 2,
                "pi_hi": 0.95,
                "seed": 17,
                "certainty_count": 2,
                "boundary_pool_size": 0,
                "design": "full-pool",
            },
            refit_baseline_diagnostics={"method": "fixture-full-pool"},
        )
        monkeypatch.setattr(
            builder,
            "calibrate_exact_k_ladder",
            lambda *args, **kwargs: ladder_outcome,
        )
        monkeypatch.setattr(
            builder,
            "_exact_k_puf_tail_support_gate",
            lambda frame, support: builder.GateResult(
                name="exact_k_puf_capital_gains_tail",
                passed=False,
                failures=("fixture PUF own-tail donor missing",),
                details={"status": "failed"},
            ),
        )

    def fake_l0_refit_weights(frame, refit_result):
        captured["export_frame_from_l0_refit"] = True
        return FakeExportFrame()

    def fake_final_ssi_diagnostics(
        frame,
        *,
        uncapped_ssi,
        seed,
        targets,
        assignment_priors,
        prior_basis,
        reporter_source_ids,
    ):
        captured["final_ssi_diagnostics_called"] = True
        captured["final_ssi_frame"] = frame
        captured["ssi_final_uncapped"] = uncapped_ssi
        captured["final_ssi_diagnostics_targets"] = dict(targets)
        captured["final_ssi_diagnostics_assignment_priors"] = dict(assignment_priors)
        captured["final_ssi_diagnostics_prior_basis"] = prior_basis
        captured["final_ssi_diagnostics_reporter_source_ids"] = reporter_source_ids
        return {"checked": True}

    def fake_final_medicaid_diagnostics(
        frame,
        specs,
        *,
        seed,
        substitutions,
        maximum_microsim_batch_size=None,
        eligibility=None,
    ):
        captured["final_medicaid_diagnostics_called"] = True
        captured["final_medicaid_frame"] = frame
        captured["final_medicaid_eligibility"] = eligibility
        return {}

    monkeypatch.setattr(builder, "_with_l0_refit_weights", fake_l0_refit_weights)
    if terminal_mode == "puf_tail":
        monkeypatch.setattr(
            builder,
            "_with_calibrated_weights",
            lambda frame, weights: FakeExportFrame(),
        )
    monkeypatch.setattr(
        builder,
        "us_ssi_take_up_diagnostics",
        fake_final_ssi_diagnostics,
    )

    def fake_ssi_delivery_gate(diagnostics, *, targets, enforcement_fences=None):
        captured["ssi_delivery_gate_called"] = True
        captured["ssi_delivery_gate_targets"] = dict(targets)
        # The sparse e2e paths must never see dense fences (microcosm#566/#567).
        captured["ssi_delivery_gate_enforcement_fences"] = enforcement_fences
        # The integrity and retirement cases pass delivery to isolate their
        # own early failure. Other modes retain the microcosm#547 delivery
        # cofailure and its written retry basis.
        captured.setdefault("ssi_event_order", []).append("delivery_gate")
        passes = terminal_mode in {
            "integrity",
            "retirement",
            "puf_tail",
            "qrf_tail_register_clean",
            "qrf_tail_register_green",
            "qrf_tail_register_green_skipped_smoke",
            "evidence_certification",
            "certification_checks_refused",
            *stored_input_modes,
        }
        return builder.GateResult(
            name="ssi_take_up_delivery",
            passed=passes,
            failures=(
                ()
                if passes
                else ("18_64 delivered over envelope [cofailure-sentinel]",)
            ),
            details=diagnostics,
        )

    monkeypatch.setattr(
        builder,
        "us_ssi_take_up_delivery_gate",
        fake_ssi_delivery_gate,
    )

    real_ssi_write = builder.write_us_ssi_take_up_diagnostics

    def recording_ssi_write(diagnostics, path):
        captured.setdefault("ssi_event_order", []).append(f"write:{Path(path).name}")
        return real_ssi_write(diagnostics, path)

    monkeypatch.setattr(
        builder,
        "write_us_ssi_take_up_diagnostics",
        recording_ssi_write,
    )
    monkeypatch.setattr(
        builder,
        "_medicaid_diagnostics_for_existing_output",
        fake_final_medicaid_diagnostics,
    )

    def fake_release_gate_failures(*args, **kwargs):
        if terminal_mode == "evidence_certification":
            return [EVIDENCE_OWNED_FAILURE]
        if clean_run:
            return []
        if terminal_mode == "crash":
            raise RuntimeError("release-gate evaluation exploded [crash-sentinel]")
        if terminal_mode == "retirement":
            # The degraded pre-solve contract (PR #557 round 3): the failing
            # degenerate gate is NOT raised early — the gate object itself
            # must arrive here, failures intact, and ride the single
            # terminal batch. Emitting from the argument (the real
            # function's contract) proves the un-raised object reached us.
            degenerate_gate = kwargs["degenerate_input_gate"]
            assert degenerate_gate is not None
            assert not degenerate_gate.passed
            return [
                *(
                    f"Degenerate input signal failed: {failure}"
                    for failure in degenerate_gate.failures
                ),
                "ctc failed",
            ]
        return ["ctc failed"]

    monkeypatch.setattr(
        builder,
        "_release_gate_failures",
        fake_release_gate_failures,
    )
    monkeypatch.setattr(
        builder,
        "_write_release_calibration_diagnostics",
        recording_write_release_diagnostics,
    )
    monkeypatch.setattr(
        builder,
        "write_calibration_diagnostics",
        fake_write_calibration_diagnostics,
    )
    # The pre-export post-export-scoring plan (microcosm#956) dry-runs the real
    # smoke and reform-validation consumers without an engine; only the reform
    # objects they build need policyengine-core, which the engine-free lane
    # does not install.
    import microcosm.build.us_runtime.reform_coverage_smoke as smoke_module
    import microcosm.build.us_runtime.reform_validation as reform_validation_module

    monkeypatch.setattr(smoke_module, "_build_reform", lambda probe: probe.id)
    monkeypatch.setattr(
        reform_validation_module.ReformValidationSpec,
        "build_reform",
        lambda spec: spec.id,
    )
    monkeypatch.setattr(
        reform_validation_module,
        "_build_parameter_reform",
        lambda changes: tuple(sorted(changes)),
    )

    if terminal_mode in dry_run_modes:
        _run_dry_run_release(
            builder,
            monkeypatch,
            captured=captured,
            out=out,
            report_path=dry_run_report,
            mode=terminal_mode,
            full_commit=harness_full_commit,
        )
        return

    if green_run:
        _run_green_register_release(
            builder,
            monkeypatch,
            captured=captured,
            out=out,
            release_id=release_id,
            tail_register=tail_register,
            export_mass_reference=export_mass_reference,
            skipped_smoke=terminal_mode == "qrf_tail_register_green_skipped_smoke",
            stored_input_mode=(
                terminal_mode if terminal_mode in stored_input_modes else None
            ),
            evidence_failure=(
                EVIDENCE_OWNED_FAILURE
                if terminal_mode == "evidence_certification"
                else None
            ),
            checks_refused=terminal_mode == "certification_checks_refused",
        )
        return

    try:
        builder.main()
    except RuntimeError as exc:
        captured["refusal_type"] = type(exc).__name__
        # microcosm#547 cofailure contract: the batched report leads with the
        # early terminal failures (SSI delivery + its retry-basis note, then
        # the corridor lines in evaluation order); degraded-mode
        # coverage/parity evaluation errors on the fake frame may append
        # further lines after them.
        message = str(exc)
        if terminal_mode == "spm_missing_pool":
            # The gate battery stops the build at the stage's entry
            # (microcosm#1585 item 11), with its message.
            assert message.startswith(
                "Gate battery blocked at phase 'assembled' (report: "
            )
            assert message.endswith(
                "\n  - [us_national_spm_independence_role] person columns "
                "missing: ['is_spm_independent_minor_role']."
            )
            assert not captured["spm_signal_gate"].passed
            assert captured["spm_signal_gate"].details == {
                "missing": ["is_spm_independent_minor_role"]
            }
            assert captured["spm_stage_calls"] == []
            assert captured["terminal_gate_events"] == []
            assert not captured.get("sipp_scf_wealth_blend_called", False)
            return
        assert captured["spm_stage_calls"] == (
            [] if prepared_pool else [{"seed": 0, "time_period": builder.PERIOD}]
        )
        # The gate battery's block leads the refusal (microcosm#1585 item 11):
        # the phase it stopped at, each blocking entry's lines and its
        # report. The batched lines follow it, as before.
        block, separator, batched = message.partition("\nRelease gates failed: ")
        assert block.startswith("Gate battery blocked at phase "), message
        assert separator, message
        message = "Release gates failed: " + batched
        if terminal_mode == "puf_tail":
            assert "\n  - [us_national_exact_k_puf_capital_gains_tail] " in block
            assert message.startswith(
                "Release gates failed: Exact-k PUF capital-gains tail failed: "
                "fixture PUF own-tail donor missing"
            )
            assert "SSI take-up delivery failed:" not in message
        elif terminal_mode == "retirement":
            assert message.startswith(
                "Release gates failed: Retirement-distribution signal failed: "
                f"{retirement_missing_failure}"
            )
            # The co-failing degenerate gate must batch AFTER the specific
            # retirement diagnosis, never supersede it with an early raise
            # (PR #557 round 2 finding 1).
            assert (
                "Degenerate input signal failed: keogh_distributions "
                "flattened [degenerate-sentinel]" in message
            )
            assert "SSI take-up delivery failed:" not in message
        elif terminal_mode == "integrity":
            assert message.startswith(
                "Release gates failed: SSI take-up final measurement failed: "
                "Bernoulli-law violation [final-integrity-sentinel]"
            )
            assert "SSI take-up delivery failed:" not in message
        elif clean_run:
            # The register mismatch is the run's only terminal failure, yet
            # it reaches the batched raise (the old register raise escaped
            # before it): the gate's own stale line, then the register line.
            assert message == (
                "Release gates failed: QRF tail concentration failed: Stale "
                "reviewed exclusions — the column is below the concentration "
                "threshold now, remove the exclusion: ['estate_income'].; "
                + builder._qrf_tail_register_failures(
                    {"stale": ["estate_income"], "unused": ["bond_assets"]}
                )[0]
            )
        else:
            assert message.startswith(
                "Release gates failed: SSI take-up delivery failed: "
                "18_64 delivered over envelope [cofailure-sentinel]"
            )
        if not clean_run:
            assert (
                "Other health insurance signal failed on the export frame: "
                "premiums signal flattened [cofailure-sentinel]" in message
            )
        if clean_run:
            pass
        elif terminal_mode != "crash":
            assert "ctc failed" in message
            if terminal_mode == "telemetry":
                assert (
                    "Terminal-batch telemetry "
                    "attach_artifact('calibration_diagnostics') crashed" in message
                )
                assert "telemetry-crash-sentinel" in message
        else:
            assert "health-input exploded [crash-sentinel]" in message
            assert "release-gate evaluation exploded [crash-sentinel]" in message
            assert "ctc failed" not in message
        if terminal_mode in qrf_tail_register_modes:
            # Both the gate's own stale line and the distinct register line
            # ride the batch; the register never collapses into an
            # "evaluation error" that nulls the gate.
            assert "QRF tail concentration failed: Stale reviewed exclusions" in message
            assert (
                f"{builder.US_QRF_TAIL_REGISTER_MISMATCH_PREFIX} the per-run "
                "exclusion register must exactly match" in message
            )
            assert "['estate_income']" in message
            assert "['bond_assets']" in message
            assert "evaluation error" not in message
            assert "QRF tail-concentration evaluation failed" not in message
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("Expected post-calibration gate failure.")

    # A failed build's files are in its own directory (microcosm#1585 item 11).
    release_dir = out / builder.US_BUILD_FILES_DIRECTORY
    written_diagnostics = json.loads(
        (release_dir / "calibration_diagnostics.json").read_text()
    )
    # Route A PR-3: a gate-failed run writes no manifest, so its diagnostics
    # are where the solve's thread geometry survives.
    assert not (release_dir / "build_manifest.json").exists()
    failed_runtime = written_diagnostics["build"]["calibration_runtime"]
    assert set(failed_runtime) == {"torch", "torch_num_threads", "omp_num_threads"}
    assert failed_runtime["torch_num_threads"] >= 1
    assert failed_runtime["omp_num_threads"] == os.environ["OMP_NUM_THREADS"]
    if terminal_mode == "puf_tail":
        assert (
            "Exact-k PUF capital-gains tail failed: "
            "fixture PUF own-tail donor missing"
            in written_diagnostics["build"]["release_gates"]["failures"]
        )
    elif terminal_mode == "retirement":
        assert (
            "Retirement-distribution signal failed: "
            f"{retirement_missing_failure}"
            in written_diagnostics["build"]["release_gates"]["failures"]
        )
    elif terminal_mode == "integrity":
        assert (
            "SSI take-up final measurement failed: "
            "Bernoulli-law violation [final-integrity-sentinel]"
            in written_diagnostics["build"]["release_gates"]["failures"]
        )
    # The SSI retry-basis artifact is written even though the run fails
    # terminally — it IS the remedy input for the next attempt.
    assert (release_dir / "us_ssi_take_up.json").exists()
    final_weights_path = release_dir / "final_household_weights.npy"
    final_ids_path = release_dir / "final_household_weight_ids.npy"
    final_weights_metadata = json.loads(
        (release_dir / "final_household_weights.json").read_text()
    )
    np.testing.assert_array_equal(
        np.load(final_weights_path, allow_pickle=False),
        np.asarray([12.0, 35.0]),
    )
    np.testing.assert_array_equal(
        np.load(final_ids_path, allow_pickle=False),
        np.asarray([10, 20], dtype="int64"),
    )
    # Identity binds the evidence to this run's target-frame context; the
    # ids block reattaches every weight to its household. Their inner
    # values are run-derived, so assert them structurally and compare the
    # stable remainder exactly.
    evidence_identity = final_weights_metadata.pop("identity")
    cache_context = captured["materialize_kwargs"][
        "target_materialization_cache_context"
    ]
    expected_evidence_identity = builder._target_frame_checkpoint_identity(
        base_dataset_sha256=cache_context["base_dataset_sha256"],
        policyengine_us_version=cache_context["policyengine_us_version"],
        seed=cache_context["seed"],
        target_period=cache_context["target_period"],
        target_registry_version=cache_context["target_registry_version"],
        weeks_unemployed_source_sha256=cache_context["weeks_unemployed_source_sha256"],
        congressional_district_vintage_crosswalk_sha256=cache_context[
            "congressional_district_vintage_crosswalk_sha256"
        ],
        ssi_take_up_assignment_sha256=cache_context["ssi_take_up_assignment_sha256"],
        selection_identities_sha256=cache_context["selection_identities_sha256"],
        staged_frame_sha256="staged-frame-sentinel",
    )
    assert evidence_identity == dict(expected_evidence_identity)
    ids_block = final_weights_metadata.pop("household_ids")
    assert ids_block["file"] == "final_household_weight_ids.npy"
    assert ids_block["shape"] == [2]
    assert (
        ids_block["ordering_sha256"]
        == __import__("hashlib")
        .sha256(np.asarray([10, 20], dtype="int64").tobytes())
        .hexdigest()
    )
    assert final_weights_metadata == {
        "artifact_kind": "populace_final_household_weight_evidence",
        "schema_version": 1,
        "measurement_phase": "release_final",
        "entity": "household",
        "weight_kind": "calibrated",
        "values": {
            "file": "final_household_weights.npy",
            "dtype": "float64",
            "shape": [2],
            # This end-to-end fixture stubs every non-weeks file hash; the
            # direct helper test above validates the real hash path.
            "sha256": "base-sha",
        },
        "summary": {
            "n_households": 2,
            "household_weight_sum": 47.0,
            "minimum": 12.0,
            "maximum": 35.0,
            "nonzero_count": 2,
            "zero_count": 0,
        },
    }
    # A failed build writes its H5 for evaluation, and its record, which
    # carries the failures; certification refuses it while they stand, so it
    # never becomes a release (microcosm#1585 item 11, PR 4a).
    assert captured["written_dataset"] == out / "artifacts" / builder.DATASET_FILENAME
    failed_record = json.loads((out / builder.US_BUILD_RECORD_FILENAME).read_text())
    assert failed_record["terminal_gate_failures"]
    assert message == "Release gates failed: " + "; ".join(
        failed_record["terminal_gate_failures"]
    )
    if terminal_mode == "merge":
        # What the written file and the export audit fail after the H5 write
        # joins the record's failures and the refusal, instead of replacing
        # the refusal and leaving the H5 without a record. The record lists
        # them apart, since no tier certifies them, and the build exits as a
        # refusal, not with the exit that keeps it for certification.
        integrity = [
            STORED_INPUT_PREMISE_FIXTURE,
            "Export audit failed: AssertionError: export audit sentinel",
        ]
        assert failed_record["terminal_gate_failures"][-2:] == integrity
        assert failed_record["artifact_integrity_failures"] == integrity
        # The build compiles its targets, and its export audit the export's,
        # in the shared worker pool, with batch files under the build's --out
        # (tracker task 2.3 · 1).
        for request in (
            captured["materialize_kwargs"]["target_compilation_workers"],
            captured["export_audit_kwargs"]["target_compilation_workers"],
        ):
            assert request.batch_parent == (
                out / builder.US_TARGET_COMPILATION_BATCH_DIRECTORY
            )
        assert captured["refusal_type"] == "RuntimeError"
    else:
        assert failed_record["artifact_integrity_failures"] == []
        assert captured["refusal_type"] == "_BuildFailedReleaseGatesError"
    assert not list(release_dir.glob("*manifest*"))
    # What the written file failed (the merge run's premise and export audit)
    # no tier certifies; the other failures only the evidence tier can ship.
    with pytest.raises(
        SystemExit,
        match=(
            "which no tier certifies"
            if failed_record["artifact_integrity_failures"]
            else "cannot be certified at the certified tier"
        ),
    ):
        builder.certify_main([str(out)])
    if terminal_mode in qrf_tail_register_modes:
        assert captured["qrf_tail_register_seen"] == {
            "estate_income": "measured concentrated on another lineage",
            "bond_assets": "measured concentrated on another lineage",
        }
        tail_payload = json.loads(
            (release_dir / "qrf_tail_concentration.json").read_text()
        )
        assert tail_payload["surface"]["register_mismatch"] == {
            "stale": ["estate_income"],
            "unused": ["bond_assets"],
        }
        tail_details = tail_payload["tail_concentration"]["details"]
        assert tail_details["top_share"]["estate_income"] == pytest.approx(1 / 6)
        assert tail_details["dormant_exclusions"] == ["bond_assets"]
    if terminal_mode == "telemetry":
        assert captured["telemetry_crashed"] is True
        assert captured["weeks_unemployed_telemetry"] == {
            "message": (
                "Restored measured ASEC LKWEEKS before frozen-support "
                "selection and target materialization."
            ),
            "source_path": str(weeks_source.resolve()),
            "source_sha256": builder.ASEC_2023_WEEKS_UNEMPLOYED_SOURCE_SHA256,
            "source_rows": 2,
        }
    if terminal_mode in {
        "integrity",
        "retirement",
        "telemetry",
        "puf_tail",
        "qrf_tail_register",
        "qrf_tail_register_clean",
    }:
        assert captured["terminal_gate_events"] == [
            "input_coverage",
            "input_mass_parity",
            "qrf_tail_concentration",
        ]
    if terminal_mode != "crash":
        if terminal_mode == "puf_tail":
            expected_gate_failures = [
                "Exact-k PUF capital-gains tail failed: "
                "fixture PUF own-tail donor missing",
                "Other health insurance signal failed on the export frame: "
                "premiums signal flattened [cofailure-sentinel]",
                "Exact-k frozen-register fit failed: Exact-k frozen-register "
                "comparison has no complete candidate target rows.",
                "ctc failed",
            ]
        elif terminal_mode == "retirement":
            expected_gate_failures = [
                f"Retirement-distribution signal failed: {retirement_missing_failure}",
                "Other health insurance signal failed on the export frame: "
                "premiums signal flattened [cofailure-sentinel]",
                # The co-failing pre-solve degenerate gate is never raised
                # early and never duplicated: its line arrives once, through
                # _release_gate_failures (PR #557 round 3).
                "Degenerate input signal failed: keogh_distributions "
                "flattened [degenerate-sentinel]",
                "ctc failed",
            ]
        elif terminal_mode == "integrity":
            expected_gate_failures = [
                "SSI take-up final measurement failed: "
                "Bernoulli-law violation [final-integrity-sentinel]",
                "Medicaid final diagnostics not evaluated: SSI decision "
                "integrity failed upstream (Bernoulli-law violation) and "
                "Medicaid eligibility consumes the frozen SSI decisions; "
                "quarantined instead of mis-measured (microcosm#547).",
                "Other health insurance signal failed on the export frame: "
                "premiums signal flattened [cofailure-sentinel]",
                "ctc failed",
            ]
        elif clean_run:
            # Nothing failed before the terminal tail gate.
            expected_gate_failures = []
        else:
            # The retry line carries the written artifact's sha256 — the
            # required --ssi-take-up-prior-weight-basis-sha256 pin, handed out
            # by the failure itself (sol round 2, new minor).
            written_sha = hashlib.sha256(
                (release_dir / "us_ssi_take_up.json").read_bytes()
            ).hexdigest()
            expected_gate_failures = [
                "SSI take-up delivery failed: 18_64 delivered over envelope "
                "[cofailure-sentinel]",
                "SSI take-up delivered-weight prior basis written to "
                f"{release_dir / 'us_ssi_take_up.json'} (sha256 {written_sha}) "
                "for the --ssi-take-up-prior-weight-basis retry.",
                "Other health insurance signal failed on the export frame: "
                "premiums signal flattened [cofailure-sentinel]",
                "ctc failed",
            ]
        assert captured["diagnostics"]["gate_failures"] == expected_gate_failures
        if terminal_mode == "puf_tail":
            assert captured["diagnostics"]["exact_k_ladder"]["invariant_battery"][
                "puf_capital_gains_tail"
            ] == {
                "passed": False,
                "failures": ["fixture PUF own-tail donor missing"],
                "details": {"status": "failed"},
            }
            # The run accepted the recorded target names and values and
            # records them as the exact-k fingerprint.
            frozen_register = captured["diagnostics"]["exact_k_ladder"][
                "frozen_target_register"
            ]
            assert frozen_register["target_names_sha256"] == "e" * 64
            assert frozen_register["target_values_sha256"] == "f" * 64
            return
    else:
        # Corridor order: SSI delivery + basis note, health-input crash
        # guard, other-health gate failure, incumbent guard, release-gate
        # crash guard. Exact error suffixes vary (OS error text), so pin
        # order-exact prefixes.
        expected_prefixes = [
            "SSI take-up delivery failed: 18_64 delivered over envelope",
            "SSI take-up delivered-weight prior basis written to",
            "Health-input signal evaluation crashed in degraded mode",
            "Other health insurance signal failed on the export frame:",
            "Incumbent diagnostics could not be loaded/validated in degraded mode",
            "Release gate evaluation crashed in degraded mode",
        ]
        actual = captured["diagnostics"]["gate_failures"]
        assert len(actual) == len(expected_prefixes), actual
        for line, prefix in zip(actual, expected_prefixes, strict=True):
            assert line.startswith(prefix), (line, prefix)
        # The caught incumbent I/O failure must not be replayed at the
        # writer's re-hash: the path is nulled for the writer.
        assert captured["diagnostics"]["incumbent_diagnostics_path"] is None
    assert (
        captured["diagnostics"]["base_population_gate"].details["mass_repair"]
        == repair_payload
    )
    # The SIPP/SCF blend audit rides on the SCF-wealth gate's summary; the
    # writer records the gate the stage returned (microcosm#1216).
    scf_wealth_signal = captured["diagnostics"]["scf_wealth_signal"]
    assert scf_wealth_signal["details"] == {"checked": True}
    assert scf_wealth_signal["scope"] == "blend_stage_frame"
    assert scf_wealth_signal["blend_household_ids"]["count"] > 0
    assert captured["diagnostics"]["support_value_repairs"] == {
        "social_security_components": ss_repair_payload,
        "non_sch_d_capital_gains": cgd_repair_payload,
    }
    # The diagnostics carry a complete post-export scoring plan, never an
    # error record, so no plan line joins the terminal batch (#956).
    post_export_scoring = captured["diagnostics"]["post_export_scoring"]
    assert "error" not in post_export_scoring
    assert list(post_export_scoring["consumers"]) == [
        "reform_coverage_smoke",
        "reform_validation",
        "demographics",
        "ssi_social_security_holdout",
        "medicare_irmaa_holdout",
        "snap_caseload_composition_holdout",
    ]
    assert captured["diagnostics"]["default_dataset"] == {
        "method": "l0_refit",
        "sparse": True,
        "n_candidate_households": 4,
        "n_selected_households": 2,
        "n_exported_households": 2,
        "l0_lambda_share": 0.8,
        "l0_lambda": 0.2,
        "selection_epochs": 1500,
        "refit_epochs": 1500,
        "selection_l2_lambda": 0.0,
        "refit_l2_lambda": 0.0,
        "selection_final_loss": 1.5,
        "refit_initial_loss": 2.0,
        "refit_final_loss": 1.0,
        "final_loss": 1.0,
    }
    assert captured["l0_kwargs"]["l0_lambda"] == 0.2
    assert captured["l0_kwargs"]["l2_lambda"] == 0.0
    assert captured["l0_kwargs"]["refit_l2_lambda"] is None
    assert captured["l0_kwargs"]["epochs"] == 1500
    assert captured["l0_kwargs"]["refit_epochs"] == 1500
    assert captured["l0_kwargs"]["warm_start_weights"] is None
    assert captured["target_loss_cap"] == 1.0
    assert np.array_equal(captured["target_loss_weights"], np.asarray([1.0]))
    assert (
        captured["materialize_kwargs"]["target_materialization_cache_dir"]
        == out / "artifacts" / "target_materialization_cache"
    )
    assert not captured["materialize_kwargs"]["gate_congressional_district_targets"]
    assert captured["sipp_tip_donor_path"] == Path("pu2023_slim.csv")
    assert captured["weeks_unemployed_source_path"] == weeks_source
    assert captured["weeks_unemployed_stage_seed"] == 0
    assert captured["weeks_unemployed_stage_period"] == builder.PERIOD
    assert isinstance(captured["weeks_unemployed_stage_source"], pd.DataFrame)
    assert captured["weeks_unemployed_gate_called"] is True
    assert captured["acs_predictor_join_kwargs"] == {
        "person_zip": acs_person_zip,
        "person_sha256": "d" * 64,
        "household_zip": acs_household_zip,
        "household_sha256": "f" * 64,
    }
    assert captured["source_stage_events"].index("acs_predictor_join") < captured[
        "source_stage_events"
    ].index("scf_wealth")
    assert captured["source_stage_events"].index("weeks_stage") < captured[
        "source_stage_events"
    ].index("ssi_reporters")
    assert captured["source_stage_events"].index("weeks_gate") < captured[
        "source_stage_events"
    ].index("population_repair")
    assert (
        captured["materialize_kwargs"]["target_materialization_cache_context"][
            "weeks_unemployed_source_sha256"
        ]
        == builder.ASEC_2023_WEEKS_UNEMPLOYED_SOURCE_SHA256
    )
    assert captured["sipp_tip_donor_sha256"] == builder.SIPP_2023_TIP_DONOR_SHA256
    assert captured["sipp_tip_stage_called"] is True
    assert captured["sipp_tip_gate_called"] is True
    assert captured["sipp_person_file_reads"] == [
        {
            "path": Path("pu2023.csv"),
            "columns": builder._SIPP_2023_DONOR_SOURCE_COLUMNS,
            "sha256": builder.SIPP_2023_FINANCIAL_ASSET_DONOR_SHA256,
            "size_bytes": builder.SIPP_2023_FINANCIAL_ASSET_DONOR_SIZE_BYTES,
        }
    ]
    assert captured["sipp_donor_builds"] == [
        ("financial_assets", True, {}),
        ("ssi_disability", True, {"time_period": builder.PERIOD}),
        ("head_start", True, {}),
        ("vehicles", True, {}),
        ("voluntary_filing", True, {}),
    ]
    assert captured["sipp_person_rows_alive_at_tip_stage"] is False
    # The SNAP fill propensity is measured from the one shared SIPP read
    # (microcosm#1712 part 2).
    assert captured["snap_fill_propensity_measured_from_shared_rows"] is True
    assert captured["sipp_scf_wealth_blend_called"] is True
    assert captured["sipp_scf_wealth_blend_gate_required"] is True
    assert captured["sipp_vehicle_stage_called"] is True
    assert captured["sipp_vehicle_seed"] == 42
    assert captured["sipp_vehicle_gate_called"] is True
    assert captured["ssi_disability_stage_called"] is True
    assert captured["ssi_disability_seed"] == 42
    assert captured["ssi_disability_gate_called"] is True
    assert captured["sipp_head_start_stage_called"] is True
    assert captured["sipp_head_start_seed"] == 0
    assert captured["sipp_head_start_period"] == builder.PERIOD
    assert isinstance(captured["sipp_head_start_donor"], pd.DataFrame)
    assert captured["sipp_head_start_gate_called"] is True
    assert captured["ssi_uncapped_stage_called"] is True
    assert (
        captured["ssi_uncapped_batch_size"]
        == builder.DEFAULT_MAXIMUM_MICROSIM_BATCH_SIZE
    )
    assert captured["ssi_take_up_stage_called"] is True
    assert captured["ssi_take_up_seed"] == 0
    assert captured["ssi_take_up_uncapped"].shape == (4,)
    assert captured["ssi_take_up_targets"] == fake_band_targets
    assert captured["ssi_reporter_source_ids"] == frozenset({"asec-reporter"})
    assert captured["ssi_take_up_gate_called"] is True
    # The gate binds twice: the fresh stage diagnostics at assignment time,
    # then the persisted-flag measurement on the export frame (PR #477
    # review finding 3) — both against the registry band targets.
    gate_calls = captured["ssi_take_up_gate_calls"]
    assert [call["diagnostics"] for call in gate_calls] == [
        fake_stage_diagnostics,
        {"checked": True},
    ]
    assert all(call["targets"] == fake_band_targets for call in gate_calls)
    # One-shot regime (microcosm#469): the frozen flags are measured on the
    # release weights, never reassigned or reconciled, and the final
    # measurement republishes the stage's assignment priors verbatim.
    assert captured["export_frame_from_l0_refit"] is True
    assert captured["final_ssi_diagnostics_called"] is True
    assert captured["final_ssi_diagnostics_targets"] == fake_band_targets
    assert captured["final_ssi_diagnostics_assignment_priors"] == fake_stage_priors
    assert captured["final_ssi_diagnostics_reporter_source_ids"] == frozenset(
        {"asec-reporter"}
    )
    # No CLI basis: the stage draws on current-frame capacities, and the final
    # measurement republishes the basis reconstructed from the stage's own
    # diagnostics (microcosm#507/#508) — then the delivery gate binds it.
    assert captured["ssi_take_up_prior_basis"] is None
    final_basis = captured["final_ssi_diagnostics_prior_basis"]
    assert final_basis.kind == "current_frame"
    assert final_basis.band("65_plus").candidate_capacity == pytest.approx(1_000.0)
    assert captured["ssi_delivery_gate_called"] is True
    # This e2e harness runs the sparse arm: the dense-only enforcement
    # fences must never reach the gate here (microcosm#566/#567).
    assert captured["ssi_delivery_gate_enforcement_fences"] is None
    assert captured["ssi_delivery_gate_targets"] == fake_band_targets
    # The frozen-assignment digest invalidates the materialization cache on
    # any retry whose flags differ (microcosm#507/#508 split-brain fix).
    cache_context = captured["materialize_kwargs"][
        "target_materialization_cache_context"
    ]
    assert cache_context["ssi_take_up_assignment_sha256"] == "ssi-digest-sentinel"
    assert cache_context["selection_identities_sha256"] is None
    expected_materializer_identity = builder._target_frame_checkpoint_identity(
        base_dataset_sha256=cache_context["base_dataset_sha256"],
        policyengine_us_version=cache_context["policyengine_us_version"],
        seed=cache_context["seed"],
        target_period=cache_context["target_period"],
        target_registry_version=cache_context["target_registry_version"],
        weeks_unemployed_source_sha256=cache_context["weeks_unemployed_source_sha256"],
        congressional_district_vintage_crosswalk_sha256=cache_context[
            "congressional_district_vintage_crosswalk_sha256"
        ],
        ssi_take_up_assignment_sha256=cache_context["ssi_take_up_assignment_sha256"],
        selection_identities_sha256=cache_context["selection_identities_sha256"],
        staged_frame_sha256="staged-frame-sentinel",
    )
    assert cache_context[
        "target_frame_materializer_identity_sha256"
    ] == builder._target_frame_checkpoint_digest(expected_materializer_identity)
    # microcosm#956: one staged digest per run, taken on the exact frame
    # object the materializer received.
    assert len(captured["staged_digest_frames"]) == 1
    assert captured["staged_digest_frames"][0] is captured["materialize_frame"]
    assert cache_context["build_commit"] == harness_full_commit
    checkpoint_payload = written_diagnostics["build"]["target_compilation"][
        "target_frame_checkpoint"
    ]
    if checkpoint_run:
        # microcosm#956: main() hands the writer this build's full commit and
        # the materialized frame's household weights, and the writer's
        # payload reaches the written diagnostics unchanged.
        checkpoint_write = captured["checkpoint_write"]
        assert checkpoint_write["path"] == target_frame_checkpoint_path
        staged_weights = captured["materialize_frame"].weights_for("household")
        assert checkpoint_write["household_weights"].kind is staged_weights.kind
        np.testing.assert_array_equal(
            checkpoint_write["household_weights"].values, staged_weights.values
        )
        assert isinstance(checkpoint_write["rows"], StoredTargetRows)
        assert checkpoint_write["identity"] == dict(expected_materializer_identity)
        assert checkpoint_write["build_commit"] == harness_full_commit
        assert checkpoint_payload == {
            "enabled": True,
            "status": "miss_written",
            "path": str(target_frame_checkpoint_path),
            "identity_sha256": builder._target_frame_checkpoint_digest(
                expected_materializer_identity
            ),
            "schema_version": builder.TARGET_FRAME_CHECKPOINT_SCHEMA_VERSION,
            "staged_frame_sha256": "staged-frame-sentinel",
            "source_build_commit": harness_full_commit,
            "replaced_file_schema_version": None,
        }
        with h5py.File(target_frame_checkpoint_path, "r") as h5:
            assert str(h5.attrs["build_commit"]) == harness_full_commit
            assert json.loads(str(h5.attrs["identity_json"])) == dict(
                expected_materializer_identity
            )
    else:
        assert "checkpoint_write" not in captured
        assert checkpoint_payload == {"enabled": False, "status": "disabled"}
    # Evidence-first ordering (sol round 2, findings 3/10, reconciled with
    # the #548 batched terminal gates): the final measurement hits disk
    # BEFORE the final integrity gate runs. Delivery still evaluates after
    # an integrity failure; on a delivery miss, the enforce helper rewrites
    # the same artifact and its failure line carries the sha pin.
    expected_ssi_event_order = [
        "integrity_gate",  # stage diagnostics, at assignment time
        "write:us_ssi_take_up.json",  # final measurement, written first
        "integrity_gate",  # persisted-flag recheck on the export frame
        "delivery_gate",  # enforced-band delivery, after the artifact exists
    ]
    if terminal_mode not in {"integrity", "retirement", "qrf_tail_register_clean"}:
        # A delivery miss rewrites the final measurement as the retry basis.
        expected_ssi_event_order.append("write:us_ssi_take_up.json")
    assert captured["ssi_event_order"] == expected_ssi_event_order
    if terminal_mode == "integrity":
        assert "final_medicaid_diagnostics_called" not in captured
    else:
        assert captured["final_medicaid_diagnostics_called"] is True
    # Both pre-calibration passes leave a record of the frame they ran on and
    # the values they returned; the post-calibration values come from reusing
    # them on the export frame with the matching pass function; a quarantined
    # Medicaid evaluation reuses nothing.
    batch_size = builder.DEFAULT_MAXIMUM_MICROSIM_BATCH_SIZE
    (first_ssi_frame, first_ssi_values), *later_ssi_calls = captured[
        "ssi_uncapped_calls"
    ]
    (ssi_record, medicaid_record) = captured["household_pass_records"]
    assert ssi_record[0] == "uncapped_ssi"
    assert ssi_record[1] is first_ssi_frame
    assert ssi_record[2] is first_ssi_values
    assert ssi_record[3] is None
    assert medicaid_record[0] == "is_medicaid_eligible"
    assert medicaid_record[1] is captured["medicaid_first_pass_frame"]
    assert medicaid_record[2] is captured["medicaid_first_pass_eligibility"]
    assert medicaid_record[3] == (
        f"claim-crossing:{id(captured['medicaid_first_pass_frame'])}"
    )
    export_frame = captured["final_ssi_frame"]
    reuses = captured["household_pass_reuses"]
    assert reuses[0][0] == "uncapped_ssi"
    assert reuses[0][1] is export_frame
    assert reuses[0][2:] == (batch_size, "take_up_final_diagnostics", None)
    # The SSI recompute is the SSI pass, run on the export frame.
    assert len(later_ssi_calls) == 2
    assert later_ssi_calls[0][0] is export_frame
    assert later_ssi_calls[1][0] is rerun_selection
    # The whole export frame keeps the pass's own refusal rule; a selection
    # of households holds part of the population and refuses aggregates.
    assert captured["ssi_uncapped_refusals"] == [None, None, True]
    # The first December SSI run gets the release build's request to run in
    # the pool, with its batch files under --out; the rerun on the whole
    # export frame gets the same request with its record named for the
    # rerun, kept in the same records; a selection of households runs in
    # this process (tracker task 2.3 · 2).
    (first_request, export_request, selection_request) = captured[
        "ssi_input_run_requests"
    ]
    assert isinstance(first_request, builder._InputRunPooling)
    assert first_request.batch_parent == out / "input_run_batches"
    assert first_request.record_suffix == ""
    assert isinstance(export_request, builder._InputRunPooling)
    assert export_request.record_suffix == "_after_calibration"
    assert export_request.records is first_request.records
    assert export_request.batch_parent == first_request.batch_parent
    assert selection_request is None
    # The other first runs get the same request; the other-health-insurance
    # premiums get it through the batch runner they are handed.
    assert captured["aca_input_run_request"] is first_request
    assert captured["medicaid_input_run_request"] is first_request
    assert captured["snap_input_run_request"] is first_request
    premium_runner = captured["other_health_insurance_run_batches"]
    assert premium_runner.func is builder._run_input_batches
    assert premium_runner.keywords == {
        "run": builder.OTHER_HEALTH_INSURANCE_PREMIUM_RUN,
        "input_run_workers": first_request,
    }
    # The diagnostics carry every run's record.
    assert captured["diagnostics"]["input_run_workers"] is first_request.records
    assert (
        captured["ssi_final_uncapped"]
        is captured["household_pass_values"]["uncapped_ssi"]
    )
    if terminal_mode == "integrity":
        assert len(reuses) == 1
        assert "medicaid_eligibility_calls" not in captured
    else:
        assert captured["final_medicaid_frame"] is export_frame
        assert reuses[1][0] == "is_medicaid_eligible"
        assert reuses[1][1] is export_frame
        assert reuses[1][2:] == (
            batch_size,
            "medicaid_final_diagnostics",
            f"claim-crossing:{id(export_frame)}",
        )
        # The Medicaid recompute is the Medicaid pass, run on the export frame.
        (export_call, selection_call) = captured["medicaid_eligibility_calls"]
        assert export_call[0] is export_frame
        assert export_call[1:] == (batch_size, None)
        assert selection_call[0] is rerun_selection
        assert selection_call[1:] == (batch_size, True)
        # As for SSI, only the rerun on the whole export frame is pooled.
        (medicaid_export_request, medicaid_selection_request) = captured[
            "medicaid_rerun_input_run_requests"
        ]
        assert isinstance(medicaid_export_request, builder._InputRunPooling)
        assert medicaid_export_request.record_suffix == "_after_calibration"
        assert medicaid_export_request.records is first_request.records
        assert medicaid_selection_request is None
        assert (
            captured["final_medicaid_eligibility"]
            is captured["household_pass_values"]["is_medicaid_eligible"]
        )
    assert captured["voluntary_filing_stage_called"] is True
    assert captured["voluntary_filing_seed"] == 0
    assert captured["voluntary_filing_gate_called"] is True
    assert captured["org_donor_path"] == Path("census_cps_org_2024_wages.csv.gz")
    assert captured["org_donor_sha256"] == builder.ORG_2024_DONOR_CONTENT_SHA256
    assert captured["org_stage_called"] is True
    assert captured["scf_summary_extract_checked"] == Path("rscfp2022.dta")
    # The fetched file must be the reissue the fetch verified.
    assert captured["scf_summary_require_current"] is True
    assert captured["scf_wealth_expected_sha256"] == "5c" * 32
    assert captured["scf_auto_summary_path"] == Path("rscfp2022.dta")
    assert captured["scf_auto_full_path"] == Path("p22i6.dta")
    assert captured["scf_auto_expected_summary_sha256"] == "5c" * 32
    assert captured["scf_auto_expected_full_sha256"] == (
        "61e2fceb1594e4009eb996d6e25d38a5d8e4874930fc2bfce3c87ffa6946ad0a"
    )
    assert captured["scf_auto_stage_called"] is True
    assert captured["child_support_gate_called"] is True
    assert captured["disability_benefits_gate_called"] is True
    assert captured["educator_expense_gate_called"] is True
    assert captured["form_4952_election_gate_called"] is True
    assert captured["salt_refund_income_gate_called"] is True
    assert captured["capital_gain_details_gate_called"] is True
    assert captured["energy_subsidy_gate_called"] is True
    assert captured["farm_business_income_gate_called"] is True
    assert captured["other_health_insurance_stage_called"] is True
    assert captured["other_health_insurance_gate_called"] is True
    assert captured["other_health_insurance_seed"] == 0
    assert captured["other_health_insurance_period"] == builder.PERIOD
    assert (
        captured["other_health_insurance_batch_size"]
        == builder.DEFAULT_MAXIMUM_MICROSIM_BATCH_SIZE
    )
    assert captured["health_stage_events"] == [
        "aca",
        "medicaid",
        "medicaid_gate",
        "other_health",
        "other_health_gate",
        # The export-frame signal re-check (one-shot regime, microcosm#469).
        "other_health_gate",
    ]


def test_release_gate_failures_reject_bad_national_credit_and_ss_fits() -> None:
    builder = _load_builder_module()
    cases = (
        (
            "irs_soi.ty2022.historic_table_2.us.all.ctc_amount",
            "Child Tax Credit amount",
            82_863_353_000.0,
            99_282_300_000.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.ctc_claims",
            "Child Tax Credit claims",
            38_068_980.0,
            43_994_700.0,
        ),
        (
            "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
            "earned_income_credit.total_earned_income_credit_amount",
            "Earned Income Tax Credit amount",
            69_041_649_000.0,
            83_000_000_000.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_amount",
            "Premium Tax Credit amount",
            53_910_190_000.0,
            84_823_800_000.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.premium_tax_credit_returns",
            "Premium Tax Credit returns",
            7_841_370.0,
            11_637_100.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.taxable_social_security_amount",
            "taxable Social Security amount",
            455_904_900_000.0,
            540_351_000_000.0,
        ),
        (
            "irs_soi.ty2022.historic_table_2.us.all.taxable_social_security_returns",
            "taxable Social Security returns",
            24_475_100.0,
            31_887_700.0,
        ),
    )

    for target_name, label, target, final_estimate in cases:
        diagnostics = list(_passing_critical_diagnostics(builder))
        name = f"{target_name}@{builder.PERIOD}"
        index = next(
            i for i, diagnostic in enumerate(diagnostics) if diagnostic.name == name
        )
        diagnostics[index] = SimpleNamespace(
            name=name,
            target=target,
            initial_estimate=target,
            final_estimate=final_estimate,
            relative_error=(final_estimate - target) / target,
        )
        result = SimpleNamespace(
            skipped=(),
            diagnostics=tuple(diagnostics),
            initial_loss=10.0,
            final_loss=5.0,
        )

        failures = builder._release_gate_failures(
            result,
            {"dropped_target_names": []},
        )

        assert len(failures) == 1
        assert label in failures[0]
        assert "exceeding 0.15" in failures[0]


def test_critical_gate_allows_eitc_amount_within_credit_tolerance() -> None:
    builder = _load_builder_module()
    name = (
        "irs_soi.ty2024.filing_season_week47.eitc_all_returns."
        f"earned_income_credit.total_earned_income_credit_amount@{builder.PERIOD}"
    )
    target = 69_041_649_000.0
    diagnostics = list(_passing_critical_diagnostics(builder))
    index = next(
        i for i, diagnostic in enumerate(diagnostics) if diagnostic.name == name
    )
    diagnostics[index] = SimpleNamespace(
        name=name,
        target=target,
        initial_estimate=target,
        final_estimate=58_954_970_066.74941,
        relative_error=(58_954_970_066.74941 - target) / target,
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=tuple(diagnostics),
        initial_loss=10.0,
        final_loss=5.0,
    )

    assert builder._release_gate_failures(result, {"dropped_target_names": []}) == []


def test_critical_gate_allows_bounded_improvement_over_incumbent() -> None:
    builder = _load_builder_module()
    name = f"irs_soi.ty2022.historic_table_2.us.all.ctc_amount@{builder.PERIOD}"
    target = 82_863_353_000.0
    diagnostics = list(_passing_critical_diagnostics(builder))
    index = next(
        i for i, diagnostic in enumerate(diagnostics) if diagnostic.name == name
    )
    diagnostics[index] = SimpleNamespace(
        name=name,
        target=target,
        initial_estimate=99_315_000_000.0,
        final_estimate=99_282_300_000.0,
        relative_error=(99_282_300_000.0 - target) / target,
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=tuple(diagnostics),
        initial_loss=10.0,
        final_loss=5.0,
    )
    incumbent = {
        name: {
            "target": target,
            "final_estimate": 134_904_000_000.0,
        }
    }

    assert (
        builder._release_gate_failures(
            result,
            {"dropped_target_names": []},
            incumbent_diagnostics=incumbent,
        )
        == []
    )


def _target_set_block(
    *, full_sha256: str, names_sha256: str, values_sha256: str
) -> dict[str, object]:
    """A diagnostics file's ``target_surface`` block with its three hashes."""

    return {
        "sha256": full_sha256,
        "names_sha256": names_sha256,
        "values_sha256": values_sha256,
        "n_targets": 3,
    }


def test_incumbent_comparison_accepts_equal_target_names_and_values_under_a_new_full_hash(
    tmp_path,
) -> None:
    """The full hash may change while target names and values stay equal
    (decision 1.1 · 1 as amended on 2026-11-17)."""
    builder = _load_builder_module()
    current_surface = _target_set_block(
        full_sha256="a" * 64, names_sha256="c" * 64, values_sha256="d" * 64
    )
    incumbent_surface = _target_set_block(
        full_sha256="b" * 64, names_sha256="c" * 64, values_sha256="d" * 64
    )

    try:
        builder._assert_incumbent_target_surface_matches(
            current_surface,
            {"target_surface": incumbent_surface, "targets": []},
            path=tmp_path / "calibration_diagnostics.json",
        )
    except RuntimeError as refusal:
        pytest.fail(f"refused equal target names and values: {refusal}")


@pytest.mark.parametrize("differing_hash", ("names_sha256", "values_sha256"))
def test_incumbent_comparison_refuses_different_target_names_or_values(
    tmp_path, differing_hash: str
) -> None:
    builder = _load_builder_module()
    current_surface = _target_set_block(
        full_sha256="a" * 64, names_sha256="c" * 64, values_sha256="d" * 64
    )
    incumbent_surface = {**current_surface, differing_hash: "e" * 64}

    with pytest.raises(RuntimeError) as refusal:
        builder._assert_incumbent_target_surface_matches(
            current_surface,
            {"target_surface": incumbent_surface, "targets": []},
            path=tmp_path / "calibration_diagnostics.json",
        )

    message = str(refusal.value)
    assert f"{differing_hash} differs" in message
    assert f"current {current_surface[differing_hash]}" in message
    assert f"incumbent {'e' * 64}" in message
    assert "Score the incumbent on the current targets" in message


@pytest.mark.parametrize(
    ("hash_field", "stored_value"),
    (
        ("names_sha256", None),
        ("values_sha256", None),
        ("values_sha256", "D" * 64),
    ),
)
def test_incumbent_comparison_refuses_diagnostics_without_name_and_value_hashes(
    tmp_path, hash_field: str, stored_value: str | None
) -> None:
    builder = _load_builder_module()
    incumbent_path = tmp_path / "calibration_diagnostics.json"
    current_surface = _target_set_block(
        full_sha256="a" * 64, names_sha256="c" * 64, values_sha256="d" * 64
    )
    incumbent_surface = dict(current_surface)
    if stored_value is None:
        del incumbent_surface[hash_field]
    else:
        incumbent_surface[hash_field] = stored_value

    with pytest.raises(ValueError) as refusal:
        builder._assert_incumbent_target_surface_matches(
            current_surface,
            {"target_surface": incumbent_surface, "targets": []},
            path=incumbent_path,
        )

    message = str(refusal.value)
    assert str(incumbent_path) in message
    assert f"target_surface.{hash_field}" in message


@pytest.mark.parametrize("build", published_national_build_ids())
def test_published_national_diagnostics_compare_by_target_names_and_values(
    tmp_path, build: str
) -> None:
    """Every published national diagnostics file can still be an earlier
    release: a build with its target names and values passes whatever its
    full hash, and a build with other target values is refused."""
    builder = _load_builder_module()
    published_surface = published_national_target_surfaces()[build]
    incumbent_payload = {"target_surface": dict(published_surface), "targets": []}
    incumbent_path = tmp_path / "calibration_diagnostics.json"
    current_surface = {**published_surface, "sha256": "0" * 64}

    try:
        builder._assert_incumbent_target_surface_matches(
            current_surface, incumbent_payload, path=incumbent_path
        )
    except (RuntimeError, ValueError) as refusal:
        pytest.fail(f"refused published build {build}: {refusal}")

    with pytest.raises(RuntimeError, match="values_sha256 differs"):
        builder._assert_incumbent_target_surface_matches(
            {**published_surface, "values_sha256": "0" * 64},
            incumbent_payload,
            path=incumbent_path,
        )


def test_exact_k_check_accepts_the_recorded_names_and_values_under_a_new_full_hash() -> (
    None
):
    builder = _load_builder_module()
    current_surface = _target_set_block(
        full_sha256="a" * 64, names_sha256="c" * 64, values_sha256="d" * 64
    )

    builder._assert_exact_k_target_names_and_values_match(
        current_surface,
        recorded_names_sha256="c" * 64,
        recorded_values_sha256="d" * 64,
    )


@pytest.mark.parametrize("differing_hash", ("names_sha256", "values_sha256"))
def test_exact_k_check_refuses_target_names_or_values_other_than_the_recorded(
    differing_hash: str,
) -> None:
    builder = _load_builder_module()
    current_surface = _target_set_block(
        full_sha256="a" * 64, names_sha256="c" * 64, values_sha256="d" * 64
    )
    recorded = {"names_sha256": "c" * 64, "values_sha256": "d" * 64}
    recorded[differing_hash] = "e" * 64

    with pytest.raises(ValueError) as refusal:
        builder._assert_exact_k_target_names_and_values_match(
            current_surface,
            recorded_names_sha256=recorded["names_sha256"],
            recorded_values_sha256=recorded["values_sha256"],
        )

    message = str(refusal.value)
    assert f"{differing_hash} differs" in message
    assert f"current {current_surface[differing_hash]}" in message
    assert f"recorded {'e' * 64}" in message
    # The refusal names the flags that hold the recorded fingerprint.
    assert "--frozen-target-names-sha256" in message
    assert "--frozen-target-values-sha256" in message


def test_exact_k_gate_requires_strict_weighted_loss_improvement() -> None:
    builder = _load_builder_module()
    specs = (
        TargetSpec(
            name="fixture/one",
            entity="household",
            value=100.0,
            measure="one",
            period=builder.PERIOD,
            source="fixture",
            family="fixture_a",
        ),
        TargetSpec(
            name="fixture/two",
            entity="household",
            value=200.0,
            measure="two",
            period=builder.PERIOD,
            source="fixture",
            family="fixture_b",
        ),
    )
    registry = TargetRegistry(specs, country="us")
    names = tuple(builder._target_row_name(spec) for spec in specs)
    loss_weights = np.asarray([1.0, 3.0])

    def result(estimates: tuple[float, float]):
        targets = np.asarray([100.0, 200.0])
        final = np.asarray(estimates)
        return SimpleNamespace(
            diagnostics=tuple(
                SimpleNamespace(name=name, target=target, final_estimate=estimate)
                for name, target, estimate in zip(names, targets, final, strict=True)
            ),
            final_loss=builder.relative_error_loss(
                final,
                targets,
                target_loss_weights=loss_weights,
                target_loss_cap=builder.US_FISCAL_TARGET_LOSS_CAP,
            ),
        )

    incumbent = {
        names[0]: {"target": 100.0, "final_estimate": 120.0},
        names[1]: {"target": 200.0, "final_estimate": 240.0},
    }
    loss_basis = builder._fiscal_target_loss_basis(registry, loss_weights)
    passing = builder._exact_k_frozen_register_fit_gate(
        result((110.0, 220.0)),
        incumbent,
        target_registry=registry,
        target_loss_weights=loss_weights,
        configured_loss_basis=loss_basis,
        incumbent_loss_basis=loss_basis,
    )
    tied = builder._exact_k_frozen_register_fit_gate(
        result((120.0, 240.0)),
        incumbent,
        target_registry=registry,
        target_loss_weights=loss_weights,
        configured_loss_basis=loss_basis,
        incumbent_loss_basis=loss_basis,
    )

    assert passing.passed
    assert passing.details["candidate_loss"] < passing.details["incumbent_loss"]
    assert passing.details["strict_improvement_required"] is True
    assert not tied.passed
    assert "did not beat the incumbent" in tied.failures[0]


def test_exact_k_gate_rejects_incumbent_weight_swap_that_flips_verdict() -> None:
    """The r1 [1, 10] versus [10, 1] loss-basis flip must fail closed."""
    builder = _load_builder_module()
    specs = (
        TargetSpec(
            name="fixture/one",
            entity="household",
            value=100.0,
            measure="one",
            period=builder.PERIOD,
            source="fixture",
            family="fixture_a",
        ),
        TargetSpec(
            name="fixture/two",
            entity="household",
            value=100.0,
            measure="two",
            period=builder.PERIOD,
            source="fixture",
            family="fixture_b",
        ),
    )
    registry = TargetRegistry(specs, country="us")
    names = tuple(builder._target_row_name(spec) for spec in specs)
    configured_weights = np.asarray([1.0, 10.0])
    incumbent_weights = np.asarray([10.0, 1.0])
    targets = np.asarray([100.0, 100.0])
    candidate_estimates = np.asarray([120.0, 100.0])
    candidate = SimpleNamespace(
        diagnostics=tuple(
            SimpleNamespace(name=name, target=target, final_estimate=estimate)
            for name, target, estimate in zip(
                names,
                targets,
                candidate_estimates,
                strict=True,
            )
        ),
        final_loss=builder.relative_error_loss(
            candidate_estimates,
            targets,
            target_loss_weights=configured_weights,
            target_loss_cap=builder.US_FISCAL_TARGET_LOSS_CAP,
        ),
    )
    incumbent = {
        name: {"target": target, "final_estimate": 110.0}
        for name, target in zip(names, targets, strict=True)
    }

    gate = builder._exact_k_frozen_register_fit_gate(
        candidate,
        incumbent,
        target_registry=registry,
        target_loss_weights=configured_weights,
        configured_loss_basis=builder._fiscal_target_loss_basis(
            registry,
            configured_weights,
        ),
        incumbent_loss_basis=builder._fiscal_target_loss_basis(
            registry,
            incumbent_weights,
        ),
    )

    assert candidate.final_loss == pytest.approx(0.01818181818181818)
    assert not gate.passed
    assert gate.details["candidate_loss"] is None
    assert gate.details["incumbent_loss"] is None
    assert gate.failures[0].startswith("IncumbentLossBasisMismatchError:")


def test_exact_k_gate_rejects_different_recorded_loss_basis_metadata() -> None:
    """A surface-identical incumbent cannot substitute weighting metadata."""
    builder = _load_builder_module()
    spec = TargetSpec(
        name="fixture/one",
        entity="household",
        value=100.0,
        measure="one",
        period=builder.PERIOD,
        source="fixture",
        family="fixture_a",
    )
    registry = TargetRegistry((spec,), country="us")
    name = builder._target_row_name(spec)
    candidate = SimpleNamespace(
        diagnostics=(SimpleNamespace(name=name, target=100.0, final_estimate=100.0),),
        final_loss=0.0,
    )
    configured_basis = builder._fiscal_target_loss_basis(
        registry,
        np.ones(1),
    )
    incumbent_basis = {
        **configured_basis,
        "target_loss_weighting": "different_weighting_version",
        "target_loss_family_multipliers": {"fixture_a": 999.0},
        "target_loss_cap": 0.01,
    }

    gate = builder._exact_k_frozen_register_fit_gate(
        candidate,
        {name: {"target": 100.0, "final_estimate": 200.0}},
        target_registry=registry,
        target_loss_weights=np.ones(1),
        configured_loss_basis=configured_basis,
        incumbent_loss_basis=incumbent_basis,
    )

    assert not gate.passed
    assert gate.failures[0].startswith("IncumbentLossBasisMismatchError:")


def test_verified_incumbent_bytes_survive_post_verification_replacement(
    tmp_path: Path,
) -> None:
    """The r1 strong-to-weak replacement cannot change the scored incumbent."""
    builder = _load_builder_module()
    spec = TargetSpec(
        name="fixture/one",
        entity="household",
        value=100.0,
        measure="one",
        period=builder.PERIOD,
        source="fixture",
        family="fixture",
    )
    registry = TargetRegistry((spec,), country="us")
    name = builder._target_row_name(spec)
    loss_weights = np.ones(1)
    loss_basis = builder._fiscal_target_loss_basis(registry, loss_weights)
    incumbent_path = tmp_path / "incumbent.json"
    strong_payload = {
        "target_surface": {"sha256": "a" * 64},
        "build": {"target_loss_basis": loss_basis},
        "targets": [
            {"name": name, "target": 100.0, "final_estimate": 105.0},
        ],
    }
    incumbent_path.write_text(json.dumps(strong_payload), encoding="utf-8")
    expected_sha256 = (
        __import__("hashlib").sha256(incumbent_path.read_bytes()).hexdigest()
    )

    pinned_payload, observed_sha256 = (
        builder._load_verified_incumbent_diagnostics_payload(
            incumbent_path,
            expected_sha256=expected_sha256,
        )
    )
    weak_payload = {
        **strong_payload,
        "targets": [
            {"name": name, "target": 100.0, "final_estimate": 200.0},
        ],
    }
    incumbent_path.write_text(json.dumps(weak_payload), encoding="utf-8")
    candidate = SimpleNamespace(
        diagnostics=(SimpleNamespace(name=name, target=100.0, final_estimate=110.0),),
        final_loss=0.1,
    )

    gate = builder._exact_k_frozen_register_fit_gate(
        candidate,
        builder._diagnostics_by_target_name(pinned_payload, path=incumbent_path),
        target_registry=registry,
        target_loss_weights=loss_weights,
        configured_loss_basis=loss_basis,
        incumbent_loss_basis=pinned_payload["build"]["target_loss_basis"],
    )

    assert observed_sha256 == expected_sha256
    assert not gate.passed
    assert gate.details["incumbent_loss"] == pytest.approx(0.05)
    assert "did not beat the incumbent" in gate.failures[0]


def test_exact_k_frozen_register_gate_fails_closed_on_row_mismatch() -> None:
    builder = _load_builder_module()
    spec = TargetSpec(
        name="fixture/one",
        entity="household",
        value=100.0,
        measure="one",
        period=builder.PERIOD,
        source="fixture",
        family="fixture",
    )
    registry = TargetRegistry((spec,), country="us")
    name = builder._target_row_name(spec)
    result = SimpleNamespace(
        diagnostics=(SimpleNamespace(name=name, target=100.0, final_estimate=100.0),),
        final_loss=0.0,
    )

    gate = builder._exact_k_frozen_register_fit_gate(
        result,
        {},
        target_registry=registry,
        target_loss_weights=np.ones(1),
        configured_loss_basis=builder._fiscal_target_loss_basis(
            registry,
            np.ones(1),
        ),
        incumbent_loss_basis=builder._fiscal_target_loss_basis(
            registry,
            np.ones(1),
        ),
    )

    assert not gate.passed
    assert "do not equal" in gate.failures[0]


def test_legacy_cd_provenance_requires_crosswalk_metadata() -> None:
    scorer = _load_scorer_module()

    with pytest.raises(
        ValueError,
        match="requires --congressional-district-vintage-crosswalk",
    ):
        scorer._assert_legacy_cd_provenance_options(
            allow_legacy_cd_provenance=True,
            congressional_district_vintage_crosswalk_metadata=None,
        )

    scorer._assert_legacy_cd_provenance_options(
        allow_legacy_cd_provenance=True,
        congressional_district_vintage_crosswalk_metadata={"sha256": "x"},
    )


def test_scorer_accepts_legacy_pe_flat_h5_flag(
    monkeypatch,
) -> None:
    scorer = _load_scorer_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_us_fiscal_targets.py",
            "--h5",
            "enhanced_cps_2024.h5",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "score",
            "--legacy-pe-flat-h5",
        ],
    )

    args = scorer._parse_args()

    assert args.legacy_pe_flat_h5


def test_legacy_pe_flat_h5_loads_entity_frame(
    tmp_path,
) -> None:
    scorer = _load_scorer_module()
    h5_path = tmp_path / "legacy_us_data.h5"

    def write_column(name: str, values: object) -> None:
        with h5py.File(h5_path, "a") as h5:
            group = h5.create_group(name)
            group.create_dataset(str(scorer.release.PERIOD), data=np.asarray(values))

    write_column("person_id", [1, 2, 3, 4])
    write_column("person_household_id", [10, 10, 20, 20])
    write_column("person_tax_unit_id", [100, 100, 200, 300])
    write_column("person_spm_unit_id", [1000, 1000, 1000, 1000])
    write_column("person_family_id", [2000, 2000, 2001, 2002])
    write_column("person_marital_unit_id", [3000, 3001, 3002, 3003])
    write_column("household_id", [10, 20])
    write_column("household_weight", [100.0, 200.0])
    write_column("state_fips", [6, 36])
    write_column("tax_unit_id", [100, 200, 300])
    write_column("spm_unit_id", [1000])
    write_column("family_id", [2000, 2001, 2002])
    write_column("marital_unit_id", [3000, 3001, 3002, 3003])
    write_column("age", [40, 38, 10, 7])
    write_column("income_tax", [1_000.0, 2_000.0, 3_000.0])
    write_column("unknown_household_signal", [1, 0])
    write_column("bad_matrix", [[1, 2], [3, 4]])

    frame, metadata = scorer._load_legacy_pe_flat_frame(
        h5_path,
        variable_entity_by_name={
            "age": "person",
            "income_tax": "tax_unit",
            "state_fips": "household",
        },
    )

    assert frame.n("person") == 4
    assert frame.n("household") == 2
    assert frame.n("tax_unit") == 3
    assert frame.table("person")["age"].tolist() == [40, 38, 10, 7]
    assert frame.table("tax_unit")["income_tax"].tolist() == [
        1_000.0,
        2_000.0,
        3_000.0,
    ]
    assert frame.table("household")["unknown_household_signal"].tolist() == [1, 0]
    assert frame.weights_for("household").values.tolist() == [100.0, 200.0]
    assert metadata["layout"] == "legacy_pe_flat_h5"
    assert metadata["inferred_unknown_columns_by_entity"] == {
        "household": ["unknown_household_signal"]
    }
    assert any(
        skipped["column"] == "bad_matrix" and "not one-dimensional" in skipped["reason"]
        for skipped in metadata["skipped_columns"]
    )


@pytest.mark.parametrize(
    "draws, reason",
    [([[0.1, 0.2]], "not one-dimensional"), ([0.1, 0.2], "expects 1 rows, found 2")],
)
def test_legacy_pe_flat_h5_reports_an_unreadable_aca_input(
    tmp_path, draws, reason
) -> None:
    """A failed read must be distinguishable from an absent price response."""
    scorer = _load_scorer_module()
    h5_path = tmp_path / "legacy.h5"
    one = ("household", "tax_unit", "spm_unit", "family", "marital_unit")
    columns = {
        "person_id": [1, 2],
        **{f"person_{entity}_id": [1, 1] for entity in one},
        **{f"{entity}_id": [1] for entity in one},
        "household_weight": [100.0],
    }
    with h5py.File(h5_path, "w") as h5:
        for name, values in columns.items():
            h5[f"{name}/{scorer.release.PERIOD}"] = np.asarray(values)
    entities = {"aca_take_up_draw": "tax_unit"}
    _, layout = scorer._load_legacy_pe_flat_frame(
        h5_path, variable_entity_by_name=entities
    )
    assert layout["absent_aca_price_response_inputs"] == sorted(
        scorer.ACA_PRICE_RESPONSE_INPUTS
    )
    with h5py.File(h5_path, "a") as h5:
        h5[f"aca_take_up_draw/{scorer.release.PERIOD}"] = np.asarray(draws)
    _, layout = scorer._load_legacy_pe_flat_frame(
        h5_path, variable_entity_by_name=entities
    )
    assert layout["unreadable_aca_price_response_inputs"] == ["aca_take_up_draw"]
    assert "aca_take_up_draw" not in layout["absent_aca_price_response_inputs"]
    [skipped] = layout["skipped_columns"]
    assert skipped["column"] == "aca_take_up_draw"
    assert reason in skipped["reason"]


def test_legacy_pe_flat_h5_drops_zero_weight_households(
    tmp_path,
) -> None:
    scorer = _load_scorer_module()
    h5_path = tmp_path / "legacy_us_data_zero_weights.h5"

    def write_column(name: str, values: object) -> None:
        with h5py.File(h5_path, "a") as h5:
            group = h5.create_group(name)
            group.create_dataset(str(scorer.release.PERIOD), data=np.asarray(values))

    write_column("person_id", [1, 2, 3, 4])
    write_column("person_household_id", [10, 10, 20, 20])
    write_column("person_tax_unit_id", [100, 100, 200, 200])
    write_column("person_spm_unit_id", [1000, 1000, 2000, 2000])
    write_column("person_family_id", [3000, 3000, 4000, 4000])
    write_column("person_marital_unit_id", [5000, 5001, 6000, 6001])
    write_column("household_id", [10, 20])
    write_column("household_weight", [100.0, 0.0])
    write_column("tax_unit_id", [100, 200])
    write_column("spm_unit_id", [1000, 2000])
    write_column("family_id", [3000, 4000])
    write_column("marital_unit_id", [5000, 5001, 6000, 6001])
    write_column("age", [40, 38, 10, 7])

    frame, metadata = scorer._load_legacy_pe_flat_frame(
        h5_path,
        variable_entity_by_name={"age": "person"},
    )

    assert frame.n("household") == 1
    assert frame.n("person") == 2
    assert frame.table("household")["household_id"].tolist() == [10]
    assert frame.table("person")["person_id"].tolist() == [1, 2]
    assert frame.weights_for("household").values.tolist() == [100.0]
    assert metadata["dropped_zero_weight_households"] == 1
    assert metadata["dropped_zero_weight_persons"] == 2


def test_critical_gate_rejects_improved_miss_past_hard_stop() -> None:
    builder = _load_builder_module()
    name = f"irs_soi.ty2022.historic_table_2.us.all.ctc_amount@{builder.PERIOD}"
    target = 82_863_353_000.0
    diagnostics = list(_passing_critical_diagnostics(builder))
    index = next(
        i for i, diagnostic in enumerate(diagnostics) if diagnostic.name == name
    )
    diagnostics[index] = SimpleNamespace(
        name=name,
        target=target,
        initial_estimate=99_315_000_000.0,
        final_estimate=105_000_000_000.0,
        relative_error=(105_000_000_000.0 - target) / target,
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=tuple(diagnostics),
        initial_loss=10.0,
        final_loss=5.0,
    )
    incumbent = {
        name: {
            "target": target,
            "final_estimate": 134_904_000_000.0,
        }
    }

    failures = builder._release_gate_failures(
        result,
        {"dropped_target_names": []},
        incumbent_diagnostics=incumbent,
    )

    assert len(failures) == 1
    assert "Child Tax Credit amount" in failures[0]
    assert "exceeding 0.15" in failures[0]
    assert "incumbent_relative_error=" in failures[0]
    assert "improvement_hard_stop=0.25" in failures[0]


def test_critical_gate_rejects_miss_when_incumbent_is_better() -> None:
    builder = _load_builder_module()
    name = f"irs_soi.ty2022.historic_table_2.us.all.ctc_amount@{builder.PERIOD}"
    target = 82_863_353_000.0
    diagnostics = list(_passing_critical_diagnostics(builder))
    index = next(
        i for i, diagnostic in enumerate(diagnostics) if diagnostic.name == name
    )
    diagnostics[index] = SimpleNamespace(
        name=name,
        target=target,
        initial_estimate=99_315_000_000.0,
        final_estimate=99_282_300_000.0,
        relative_error=(99_282_300_000.0 - target) / target,
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=tuple(diagnostics),
        initial_loss=10.0,
        final_loss=5.0,
    )
    incumbent = {
        name: {
            "target": target,
            "final_estimate": 90_000_000_000.0,
        }
    }

    failures = builder._release_gate_failures(
        result,
        {"dropped_target_names": []},
        incumbent_diagnostics=incumbent,
    )

    assert len(failures) == 1
    assert "Child Tax Credit amount" in failures[0]
    assert "incumbent_relative_error=" in failures[0]


def test_health_input_signal_gate_rejects_degenerate_aca_inputs() -> None:
    builder = _load_builder_module()

    class FakeFrame:
        def table(self, name):
            assert name == "tax_unit"
            return pd.DataFrame(
                {
                    "takes_up_aca_if_eligible": [True, True, True],
                    "selected_marketplace_plan_benchmark_ratio": [1.0, 1.0, 1.0],
                }
            )

    gate = builder._health_input_signal_gate(FakeFrame())

    assert not gate.passed
    assert gate.name == "health_input_signal"
    assert len(gate.failures) == 2
    assert any("takes_up_aca_if_eligible" in failure for failure in gate.failures)
    assert any(
        "selected_marketplace_plan_benchmark_ratio" in failure
        for failure in gate.failures
    )


def test_health_input_signal_gate_accepts_varied_aca_inputs() -> None:
    builder = _load_builder_module()

    class FakeFrame:
        def table(self, name):
            assert name == "tax_unit"
            return pd.DataFrame(
                {
                    "takes_up_aca_if_eligible": [True, False, True],
                    "selected_marketplace_plan_benchmark_ratio": [1.0, 0.8, 1.2],
                }
            )

    gate = builder._health_input_signal_gate(FakeFrame())

    assert gate.passed
    assert gate.details["unique_counts"] == {
        "selected_marketplace_plan_benchmark_ratio": 3,
        "takes_up_aca_if_eligible": 2,
    }
    ratio_diagnostics = gate.details["selected_marketplace_plan_benchmark_ratio"]
    assert ratio_diagnostics["support"] == {"lower": 0.5, "upper": 1.5}
    assert ratio_diagnostics["all_tax_units"] == {
        "count": 3,
        "min": 0.8,
        "max": 1.2,
        "mean": 1.0,
        "neutral_count": 1,
        "below_benchmark_count": 1,
        "above_benchmark_count": 1,
        "below_support_count": 0,
        "above_support_count": 0,
    }
    marketplace_takers = ratio_diagnostics["marketplace_takers"]
    assert marketplace_takers["count"] == 2
    assert abs(marketplace_takers["mean"] - 1.1) < 1e-12
    assert marketplace_takers["below_benchmark_count"] == 0
    assert marketplace_takers["above_benchmark_count"] == 1


def test_aca_source_runtime_refreshes_degenerate_release_inputs(monkeypatch) -> None:
    builder = _load_builder_module()
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3], dtype="int64"),
            "person_household_id": np.asarray([1, 1, 2], dtype="int64"),
            "person_tax_unit_id": np.asarray([10, 10, 20], dtype="int64"),
            "person_spm_unit_id": np.asarray([100, 100, 200], dtype="int64"),
            "person_family_id": np.asarray([1000, 1000, 2000], dtype="int64"),
            "person_marital_unit_id": np.asarray([10000, 10000, 20000], dtype="int64"),
            "has_marketplace_health_coverage_at_interview": [False, False, True],
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2], dtype="int64"),
                    "state_fips": np.asarray([1, 1]),
                }
            ),
            "tax_unit": pd.DataFrame(
                {
                    "tax_unit_id": np.asarray([10, 20], dtype="int64"),
                    "stable_tax_unit_draw": [0.1, 0.2],
                    "takes_up_aca_if_eligible": [False, False],
                    "selected_marketplace_plan_benchmark_ratio": [1.0, 1.0],
                }
            ),
            "spm_unit": pd.DataFrame({"spm_unit_id": [100, 200]}),
            "family": pd.DataFrame({"family_id": [1000, 2000]}),
            "marital_unit": pd.DataFrame({"marital_unit_id": [10000, 20000]}),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([1.0, 1.0]),
                kind=WeightKind.DESIGN,
            )
        },
    )
    specs = (
        TargetSpec(
            name="cms_aca.oep2024.state_marketplace.al.aptc_recipients",
            entity="household",
            measure="takes_up_aca_if_eligible",
            value=3.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_ptc_recipients",
                "state_fips": "01",
                "ledger_geography_level": "state",
            },
        ),
    )
    values = {
        "is_aca_ptc_eligible": np.asarray([1.0, 1.0]),
        "is_aca_ptc_eligible:person": np.asarray([1.0, 1.0, 1.0]),
        "is_aca_marketplace_enrollee": np.asarray([1.0, 0.0]),
        "is_aca_marketplace_enrollee:person": np.asarray([1.0, 1.0, 0.0]),
        "health_insurance_premiums_without_medicare_part_b": np.asarray(
            [400.0, 1200.0]
        ),
        "assigned_aca_ptc": np.asarray([0.0, 0.0]),
        "aca_ptc_before_filing_gate": np.asarray([100.0, 0.0]),
        "aca_magi_fraction": np.asarray([1.25, 2.0]),
        "aca_magi": np.asarray([25_000.0, 30_000.0]),
        "aca_fpg": np.asarray([20_000.0, 15_000.0]),
        "slcsp": np.asarray([1000.0, 1000.0]),
        "aca_ptc_slcsp": np.asarray([1000.0, 1000.0]),
    }

    def fake_calculate_array(simulation, variable, *, map_to=None):
        assert simulation is fake_simulation
        assert map_to in {"tax_unit", "person"}
        if map_to == "person":
            return values[f"{variable}:person"]
        return values[variable]

    fake_simulation = object()
    monkeypatch.setattr(builder, "_calculate_array", fake_calculate_array)

    refreshed = builder._with_aca_marketplace_source_outputs(
        frame,
        specs,
        seed=42,
        simulation=fake_simulation,
    )

    tax_unit = refreshed.table("tax_unit")
    assigned = tax_unit.set_index("tax_unit_id")["takes_up_aca_if_eligible"]
    assert bool(assigned.loc[10]) is True
    assert bool(assigned.loc[20]) is False
    assert tax_unit["takes_up_aca_if_eligible"].nunique() == 2
    assert tax_unit["selected_marketplace_plan_benchmark_ratio"].nunique() == 2
    person_counts = person.assign(
        assigned=person["person_tax_unit_id"].map(assigned).fillna(False)
    )
    assert float(person_counts["assigned"].sum()) == 2.0
    assert builder._health_input_signal_gate(refreshed).passed
    assert frame.table("tax_unit")["takes_up_aca_if_eligible"].nunique() == 1
    assert (
        frame.table("tax_unit")["selected_marketplace_plan_benchmark_ratio"].nunique()
        == 1
    )


def test_aca_source_person_table_derives_subsidized_anchor_from_now_mrks() -> None:
    builder = _load_builder_module()
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_household_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_tax_unit_id": np.asarray([10, 20, 30, 40], dtype="int64"),
            "person_spm_unit_id": np.asarray([100, 200, 300, 400], dtype="int64"),
            "person_family_id": np.asarray([1000, 2000, 3000, 4000], dtype="int64"),
            "person_marital_unit_id": np.asarray(
                [10000, 20000, 30000, 40000], dtype="int64"
            ),
            # 1: subsidized Marketplace (NOW_MRK=1, NOW_MRKS=1) -> True
            # 2: unsubsidized Marketplace (NOW_MRK=1, NOW_MRKS=2) -> False
            # 3: no Marketplace (NOW_MRK=2, NOW_MRKS=2) -> False
            # 4: missing NOW_MRKS (e.g. non-ASEC arm) -> False
            "has_marketplace_health_coverage_at_interview": [
                True,
                True,
                False,
                False,
            ],
            "NOW_MRKS": [1.0, 2.0, 2.0, np.nan],
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2, 3, 4], dtype="int64"),
                    "state_fips": np.asarray([1, 1, 1, 1]),
                }
            ),
            "tax_unit": pd.DataFrame({"tax_unit_id": [10, 20, 30, 40]}),
            "spm_unit": pd.DataFrame({"spm_unit_id": [100, 200, 300, 400]}),
            "family": pd.DataFrame({"family_id": [1000, 2000, 3000, 4000]}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": [10000, 20000, 30000, 40000]}
            ),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([1.0, 1.0, 1.0, 1.0]),
                kind=WeightKind.DESIGN,
            )
        },
    )

    aca_person = builder._aca_source_person_table(frame)
    anchor = aca_person[builder.US_ACA_REPORTED_SUBSIDIZED_ANCHOR].tolist()
    assert anchor == [True, False, False, False]

    # Pre-existing explicit anchor column takes precedence over NOW_MRKS.
    person_with_explicit = person.assign(
        **{
            builder.US_ACA_REPORTED_SUBSIDIZED_ANCHOR: [
                False,
                True,
                False,
                False,
            ]
        }
    )
    explicit_frame = Frame(
        {**{e: frame.table(e) for e in frame.entities}, "person": person_with_explicit},
        builder.US_SCHEMA,
        {"household": frame.weights_for("household")},
    )
    assert builder._aca_source_person_table(explicit_frame)[
        builder.US_ACA_REPORTED_SUBSIDIZED_ANCHOR
    ].tolist() == [False, True, False, False]


def test_aca_source_runtime_preserves_now_mrks_subsidized_anchor(
    monkeypatch,
) -> None:
    builder = _load_builder_module()
    # Four eligible/ineligible single-person tax units in AL (weight 1 each),
    # target = 2 APTC recipients:
    # - unit 10: unsubsidized Marketplace (NOW_MRK=1, NOW_MRKS=2), high draw 0.90 -> NOT anchored, False
    # - unit 20: no Marketplace (NOW_MRK=2, NOW_MRKS=2), low draw 0.05 -> filled by draw, True
    # - unit 30: subsidized Marketplace (NOW_MRK=1, NOW_MRKS=1), high draw 0.95 -> anchored, True!
    # - unit 40: subsidized Marketplace (NOW_MRK=1, NOW_MRKS=1), ineligible (aca_ptc_before_filing_gate=0) -> stays False!
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_household_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_tax_unit_id": np.asarray([10, 20, 30, 40], dtype="int64"),
            "person_spm_unit_id": np.asarray([100, 200, 300, 400], dtype="int64"),
            "person_family_id": np.asarray([1000, 2000, 3000, 4000], dtype="int64"),
            "person_marital_unit_id": np.asarray(
                [10000, 20000, 30000, 40000], dtype="int64"
            ),
            "has_marketplace_health_coverage_at_interview": [
                True,
                False,
                True,
                True,
            ],
            "NOW_MRKS": np.asarray([2, 2, 1, 1], dtype="int64"),
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2, 3, 4], dtype="int64"),
                    "state_fips": np.asarray([1, 1, 1, 1]),
                }
            ),
            "tax_unit": pd.DataFrame(
                {
                    "tax_unit_id": np.asarray([10, 20, 30, 40], dtype="int64"),
                    "stable_tax_unit_draw": [0.90, 0.05, 0.95, 0.01],
                    "takes_up_aca_if_eligible": [False, False, False, False],
                    "selected_marketplace_plan_benchmark_ratio": [1.0, 1.0, 1.0, 1.0],
                }
            ),
            "spm_unit": pd.DataFrame({"spm_unit_id": [100, 200, 300, 400]}),
            "family": pd.DataFrame({"family_id": [1000, 2000, 3000, 4000]}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": [10000, 20000, 30000, 40000]}
            ),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([1.0, 1.0, 1.0, 1.0]),
                kind=WeightKind.DESIGN,
            )
        },
    )
    specs = (
        TargetSpec(
            name="cms_aca.oep2024.state_marketplace.al.aptc_recipients",
            entity="household",
            measure="takes_up_aca_if_eligible",
            value=2.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_ptc_recipients",
                "state_fips": "01",
                "ledger_geography_level": "state",
            },
        ),
    )
    values = {
        "is_aca_ptc_eligible": np.asarray([1.0, 1.0, 1.0, 0.0]),
        "is_aca_ptc_eligible:person": np.asarray([1.0, 1.0, 1.0, 0.0]),
        "is_aca_marketplace_enrollee": np.asarray([1.0, 1.0, 1.0, 0.0]),
        "is_aca_marketplace_enrollee:person": np.asarray([1.0, 1.0, 1.0, 0.0]),
        "health_insurance_premiums_without_medicare_part_b": np.asarray(
            [400.0, 500.0, 600.0, 700.0]
        ),
        "aca_ptc_before_filing_gate": np.asarray([100.0, 150.0, 200.0, 0.0]),
        "aca_magi_fraction": np.asarray([1.5, 1.5, 1.5, 1.5]),
        "aca_magi": np.asarray([22_500.0, 22_500.0, 22_500.0, 22_500.0]),
        "aca_fpg": np.asarray([15_000.0, 15_000.0, 15_000.0, 15_000.0]),
        "slcsp": np.asarray([1000.0, 1000.0, 1000.0, 1000.0]),
        "aca_ptc_slcsp": np.asarray([1000.0, 1000.0, 1000.0, 1000.0]),
    }

    def fake_calculate_array(simulation, variable, *, map_to=None):
        assert map_to in {"tax_unit", "person"}
        if map_to == "person":
            return values[f"{variable}:person"]
        return values[variable]

    monkeypatch.setattr(builder, "_calculate_array", fake_calculate_array)

    refreshed = builder._with_aca_marketplace_source_outputs(
        frame,
        specs,
        seed=42,
        simulation=object(),
    )
    assigned = refreshed.table("tax_unit").set_index("tax_unit_id")[
        "takes_up_aca_if_eligible"
    ]
    assert bool(assigned.loc[10]) is False
    assert bool(assigned.loc[20]) is True
    assert bool(assigned.loc[30]) is True
    assert bool(assigned.loc[40]) is False

    # Also verify stale IRS SOI PTC specs (returns + amount targets) do NOT
    # override CMS 2024 OEP APTC recipient calibration or alter the NOW_MRKS
    # anchor / propensity-adjusted fill order (decision d3800, #168/#232).
    joint_specs = (
        *specs,
        TargetSpec(
            name="irs_soi.ty2022.historic_table_2.al.all.premium_tax_credit_returns",
            entity="household",
            measure="assigned_aca_ptc",
            value=1.0,
            source="IRS SOI",
            family="irs_soi",
            metadata={
                "target_role": "aca_ptc_returns",
                "state_fips": "01",
                "ledger_geography_level": "state",
            },
        ),
        TargetSpec(
            name="irs_soi.ty2022.historic_table_2.al.all.premium_tax_credit_amount",
            entity="household",
            measure="assigned_aca_ptc",
            value=100.0,
            source="IRS SOI",
            family="irs_soi",
            metadata={
                "target_role": "aca_spending",
                "state_fips": "01",
                "ledger_geography_level": "state",
            },
        ),
    )
    joint_values = {
        **values,
        "aca_ptc_before_filing_gate": np.asarray([100.0, 500.0, 200.0, 0.0]),
    }

    def fake_joint_calculate_array(simulation, variable, *, map_to=None):
        assert map_to in {"tax_unit", "person"}
        if map_to == "person":
            return joint_values[f"{variable}:person"]
        return joint_values[variable]

    monkeypatch.setattr(builder, "_calculate_array", fake_joint_calculate_array)
    joint_refreshed = builder._with_aca_marketplace_source_outputs(
        frame,
        joint_specs,
        seed=42,
        simulation=object(),
    )
    joint_assigned = joint_refreshed.table("tax_unit").set_index("tax_unit_id")[
        "takes_up_aca_if_eligible"
    ]
    assert bool(joint_assigned.loc[10]) is False
    assert bool(joint_assigned.loc[20]) is True
    assert bool(joint_assigned.loc[30]) is True
    assert bool(joint_assigned.loc[40]) is False


def test_aca_source_runtime_applies_cms_fpl_propensity_and_diagnostics(
    monkeypatch,
) -> None:
    """CMS 2024 OEP FPL-band propensity concentrates fill in 100-150% FPL over
    >400% FPL, stays identical across microsim batch sizes, and populates
    us_aca_take_up diagnostics (microcosm#168/#232, decision d3800)."""
    builder = _load_builder_module()
    # Two eligible unanchored single-person units in AL (FIPS 01):
    # - unit 10: 125% FPL (100_150 band; AL CMS OEP share ~61%), draw = 0.50
    # - unit 20: 450% FPL (400_plus band; AL CMS OEP share ~1.5%), draw = 0.15
    # With equal eligible mass (0.5 each), propensities are ~1.22 vs ~0.03,
    # so aca_fill_draw = u / propensity is ~0.41 for unit 10 vs ~5.0 for unit 20:
    # unit 10 wins the single CMS APTC recipient slot despite higher raw draw.
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2], dtype="int64"),
            "person_household_id": np.asarray([1, 2], dtype="int64"),
            "person_tax_unit_id": np.asarray([10, 20], dtype="int64"),
            "person_spm_unit_id": np.asarray([100, 200], dtype="int64"),
            "person_family_id": np.asarray([1000, 2000], dtype="int64"),
            "person_marital_unit_id": np.asarray([10000, 20000], dtype="int64"),
            "has_marketplace_health_coverage_at_interview": [False, False],
            "NOW_MRKS": np.asarray([2, 2], dtype="int64"),
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2], dtype="int64"),
                    "state_fips": np.asarray([1, 1]),
                }
            ),
            "tax_unit": pd.DataFrame(
                {
                    "tax_unit_id": np.asarray([10, 20], dtype="int64"),
                    "stable_tax_unit_draw": [0.50, 0.15],
                    "takes_up_aca_if_eligible": [False, False],
                    "selected_marketplace_plan_benchmark_ratio": [1.0, 1.0],
                }
            ),
            "spm_unit": pd.DataFrame({"spm_unit_id": [100, 200]}),
            "family": pd.DataFrame({"family_id": [1000, 2000]}),
            "marital_unit": pd.DataFrame({"marital_unit_id": [10000, 20000]}),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([1.0, 1.0]),
                kind=WeightKind.DESIGN,
            )
        },
    )
    specs = (
        TargetSpec(
            name="cms_aca.oep2024.state_marketplace.al.aptc_recipients",
            entity="household",
            measure="takes_up_aca_if_eligible",
            value=1.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_ptc_recipients",
                "state_fips": "01",
                "ledger_geography_level": "state",
            },
        ),
    )
    tax_values = {
        10: {
            "is_aca_ptc_eligible": 1.0,
            "is_aca_marketplace_enrollee": 1.0,
            "aca_ptc_before_filing_gate": 6000.0,
            "aca_magi_fraction": 1.25,
            "aca_magi": 18_750.0,
            "aca_fpg": 15_000.0,
            "health_insurance_premiums_without_medicare_part_b": 100.0,
            "slcsp": 6000.0,
            "aca_ptc_slcsp": 6000.0,
        },
        20: {
            "is_aca_ptc_eligible": 1.0,
            "is_aca_marketplace_enrollee": 1.0,
            "aca_ptc_before_filing_gate": 1500.0,
            "aca_magi_fraction": 4.50,
            "aca_magi": 67_500.0,
            "aca_fpg": 15_000.0,
            "health_insurance_premiums_without_medicare_part_b": 4000.0,
            "slcsp": 6000.0,
            "aca_ptc_slcsp": 6000.0,
        },
    }

    class FakeMicrosimulation:
        def __init__(self, *, dataset):
            self.dataset = dataset

        def _invalidate_all_caches(self):
            pass

        def get_holder(self, variable):
            return SimpleNamespace(get_known_periods=lambda: [])

    def fake_calculate_array(simulation, variable, *, map_to=None):
        if map_to == "person":
            n = len(simulation.dataset.table("person"))
            return np.ones(n, dtype=np.float64)
        return np.asarray(
            [
                tax_values[int(tax_unit_id)][variable]
                for tax_unit_id in simulation.dataset.table("tax_unit")["tax_unit_id"]
            ],
            dtype=np.float64,
        )

    monkeypatch.setattr(builder, "_assert_no_formula_owned_columns", lambda _f: None)
    monkeypatch.setattr(builder, "_dataset_from_frame", lambda f, **kw: f)
    monkeypatch.setattr(builder, "_calculate_array", fake_calculate_array)

    diagnostics: dict[str, object] = {}
    single_pass = builder._with_aca_marketplace_source_outputs(
        frame,
        specs,
        seed=42,
        simulation=FakeMicrosimulation(dataset=frame),
        diagnostics_out=diagnostics,
    )
    batched_diagnostics: dict[str, object] = {}
    monkeypatch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(Microsimulation=FakeMicrosimulation),
    )
    batched = builder._with_aca_marketplace_source_outputs(
        frame,
        specs,
        seed=42,
        simulation=None,
        maximum_microsim_batch_size=1,
        diagnostics_out=batched_diagnostics,
    )

    single_assigned = single_pass.table("tax_unit").set_index("tax_unit_id")[
        "takes_up_aca_if_eligible"
    ]
    batched_assigned = batched.table("tax_unit").set_index("tax_unit_id")[
        "takes_up_aca_if_eligible"
    ]
    assert single_assigned.to_dict() == {10: True, 20: False}
    assert batched_assigned.to_dict() == single_assigned.to_dict()
    assert diagnostics == batched_diagnostics
    assert "fpl_propensity" in diagnostics
    assert diagnostics["national"]["taker_people"] == 1.0
    assert diagnostics["national"]["assigned_aca_ptc_total"] == 6000.0
    assert diagnostics["national"]["fpl_bands"]["100_150"]["taker_people"] == 1.0
    assert diagnostics["national"]["fpl_bands"]["400_500"]["taker_people"] == 0.0


def test_aca_source_tax_unit_table_batches_policyengine_inputs(monkeypatch) -> None:
    builder = _load_builder_module()
    person = pd.DataFrame(
        {
            "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
            "person_household_id": np.asarray([1, 1, 2, 3], dtype="int64"),
            "person_tax_unit_id": np.asarray([10, 10, 20, 30], dtype="int64"),
            "person_spm_unit_id": np.asarray([100, 100, 200, 300], dtype="int64"),
            "person_family_id": np.asarray([1000, 1000, 2000, 3000], dtype="int64"),
            "person_marital_unit_id": np.asarray(
                [10000, 10000, 20000, 30000], dtype="int64"
            ),
        }
    )
    frame = Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2, 3], dtype="int64"),
                    "state_fips": np.asarray([1, 1, 2]),
                }
            ),
            "tax_unit": pd.DataFrame(
                {
                    "tax_unit_id": np.asarray([10, 20, 30], dtype="int64"),
                    "stable_tax_unit_draw": [0.1, 0.2, 0.3],
                }
            ),
            "spm_unit": pd.DataFrame({"spm_unit_id": [100, 200, 300]}),
            "family": pd.DataFrame({"family_id": [1000, 2000, 3000]}),
            "marital_unit": pd.DataFrame({"marital_unit_id": [10000, 20000, 30000]}),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([10.0, 20.0, 30.0]),
                kind=WeightKind.DESIGN,
            )
        },
    )
    target_tables = {
        builder.US_ACA_APTC_TARGET_TABLE: pd.DataFrame(
            {
                "state_fips": ["01"],
                "target": [3.0],
            }
        )
    }
    tax_values = {
        10: {
            "is_aca_ptc_eligible": 1.0,
            "is_aca_marketplace_enrollee": 1.0,
            "aca_ptc_before_filing_gate": 100.0,
            "aca_magi_fraction": 1.25,
            "aca_magi": 25_000.0,
            "aca_fpg": 20_000.0,
            "health_insurance_premiums_without_medicare_part_b": 400.0,
            "slcsp": 1000.0,
            "aca_ptc_slcsp": 1000.0,
        },
        20: {
            "is_aca_ptc_eligible": 0.0,
            "is_aca_marketplace_enrollee": 1.0,
            "aca_ptc_before_filing_gate": 200.0,
            "aca_magi_fraction": 2.25,
            "aca_magi": 33_750.0,
            "aca_fpg": 15_000.0,
            "health_insurance_premiums_without_medicare_part_b": 500.0,
            "slcsp": 1100.0,
            "aca_ptc_slcsp": 1100.0,
        },
        30: {
            "is_aca_ptc_eligible": 1.0,
            "is_aca_marketplace_enrollee": 0.0,
            "aca_ptc_before_filing_gate": 300.0,
            "aca_magi_fraction": 3.25,
            "aca_magi": 48_750.0,
            "aca_fpg": 15_000.0,
            "health_insurance_premiums_without_medicare_part_b": 600.0,
            "slcsp": 1200.0,
            "aca_ptc_slcsp": 1200.0,
        },
    }
    person_eligible = {1: 1.0, 2: 1.0, 3: 1.0, 4: 0.0}
    seen_tax_unit_batches: list[tuple[int, ...]] = []
    formula_owned_assertions: list[int] = []
    dataset_assert_flags: list[bool | None] = []

    class FakeMicrosimulation:
        def __init__(self, *, dataset):
            self.dataset = dataset
            seen_tax_unit_batches.append(
                tuple(dataset.table("tax_unit")["tax_unit_id"].astype(int))
            )

        def _invalidate_all_caches(self):
            pass

        def get_holder(self, variable):
            # The batches are checked for population aggregates; this
            # stand-in computes none.
            return SimpleNamespace(get_known_periods=lambda: [])

    def fake_calculate_array(simulation, variable, *, map_to=None):
        if map_to == "person":
            return np.asarray(
                [
                    person_eligible[int(person_id)]
                    for person_id in simulation.dataset.table("person")["person_id"]
                ],
                dtype=np.float64,
            )
        assert map_to == "tax_unit"
        return np.asarray(
            [
                tax_values[int(tax_unit_id)][variable]
                for tax_unit_id in simulation.dataset.table("tax_unit")["tax_unit_id"]
            ],
            dtype=np.float64,
        )

    def fake_assert_no_formula_owned_columns(frame_arg):
        formula_owned_assertions.append(frame_arg.n("household"))

    def fake_dataset_from_frame(frame_arg, **kwargs):
        dataset_assert_flags.append(kwargs.get("assert_no_formula_owned_columns"))
        return frame_arg

    monkeypatch.setattr(
        builder,
        "_assert_no_formula_owned_columns",
        fake_assert_no_formula_owned_columns,
    )
    monkeypatch.setattr(builder, "_dataset_from_frame", fake_dataset_from_frame)
    monkeypatch.setattr(builder, "_calculate_array", fake_calculate_array)

    tax_unit = builder._aca_source_tax_unit_table_batched(
        frame,
        target_tables,
        microsimulation_cls=FakeMicrosimulation,
        maximum_microsim_batch_size=1,
    ).set_index("tax_unit_id")

    assert seen_tax_unit_batches == [(10,), (20,), (30,)]
    assert formula_owned_assertions == [3]
    assert dataset_assert_flags == [False, False, False]
    assert tax_unit.loc[10, "tax_unit_weight"] == 20.0
    assert tax_unit.loc[20, "tax_unit_weight"] == 20.0
    assert tax_unit.loc[30, "tax_unit_weight"] == 0.0
    assert bool(tax_unit.loc[10, "is_aca_ptc_eligible"]) is True
    assert bool(tax_unit.loc[20, "is_aca_ptc_eligible"]) is True
    assert bool(tax_unit.loc[30, "is_aca_ptc_eligible"]) is False
    assert tax_unit.loc[10, "assigned_aca_ptc"] == 100.0
    assert (
        tax_unit.loc[20, "health_insurance_premiums_without_medicare_part_b"] == 500.0
    )
    assert tax_unit.loc[30, "slcsp"] == 1200.0
    assert tax_unit.loc[10, "aca_take_up_rate"] == 0.075
    assert tax_unit.loc[30, "aca_take_up_rate"] == 0.0


def test_aca_source_runtime_rejects_enrollment_only_fallback() -> None:
    builder = _load_builder_module()
    specs = (
        TargetSpec(
            name="cms_aca.oep2024.state_marketplace.al.marketplace_enrollment",
            entity="household",
            measure="has_marketplace_health_coverage_at_interview",
            value=2.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={"target_role": "aca_enrollment", "state_fips": "01"},
        ),
    )

    try:
        builder._with_aca_marketplace_source_outputs(
            object(),
            specs,
            seed=42,
            simulation=object(),
        )
    except RuntimeError as exc:
        assert "requires an APTC-recipient target" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("Expected enrollment-only ACA source refresh to fail.")


def test_aca_source_runtime_uses_bronze_targets_when_available(
    monkeypatch,
) -> None:
    builder = _load_builder_module()
    captured: dict[str, object] = {}
    tax_unit = pd.DataFrame(
        {
            "tax_unit_id": [10, 20],
            "takes_up_aca_if_eligible": [False, False],
            "selected_marketplace_plan_benchmark_ratio": [1.0, 1.0],
        }
    )

    class FakeFrame:
        entities = ("tax_unit",)
        schema = object()
        weighted_entities = ()
        strata = None

        def table(self, entity):
            assert entity == "tax_unit"
            return tax_unit

    def fake_run_source_stage(
        stage,
        *,
        tables,
        operation_handlers,
        config,
        stop_after,
    ):
        captured["stage"] = stage.stage
        captured["tables"] = tables
        captured["stop_after"] = stop_after
        return pd.DataFrame(
            {
                "tax_unit_id": [10, 20],
                "takes_up_aca_if_eligible": [True, False],
                "takes_up_unsubsidized_aca_marketplace": [False, False],
                "aca_take_up_draw": np.asarray([0.2, 0.8], dtype="float32"),
                "aca_take_up_reference_probability": np.asarray(
                    [0.5, 0.5], dtype="float32"
                ),
                "aca_take_up_reference_net_premium_share": np.asarray(
                    [0.04, 0.08], dtype="float32"
                ),
                "aca_take_up_reference_coshare": np.asarray(
                    [0.2, 0.5], dtype="float32"
                ),
                "selected_marketplace_plan_benchmark_ratio": [0.8, 1.0],
            }
        )

    monkeypatch.setattr(builder, "_aca_source_person_table", lambda frame: object())
    monkeypatch.setattr(
        builder,
        "_aca_source_tax_unit_table",
        lambda frame, target_tables, **options: pd.DataFrame(
            {"tax_unit_id": [10, 20], "state_fips": ["06", "06"]}
        ),
    )
    monkeypatch.setattr(builder, "run_source_stage", fake_run_source_stage)
    monkeypatch.setattr(
        builder,
        "_frame_with_replaced_tables",
        lambda frame, changed_tables, *, weights, strata, mass_log=(): SimpleNamespace(
            tables=changed_tables
        ),
    )

    specs = (
        TargetSpec(
            name="cms_aca.oep2024.state_marketplace.ca.aptc_recipients",
            entity="household",
            measure="takes_up_aca_if_eligible",
            value=1.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_ptc_recipients",
                "state_fips": "06",
                "ledger_geography_level": "state",
            },
        ),
        TargetSpec(
            name="cms_aca.oep2024.state_metal.ca.bronze_aptc_consumers",
            entity="household",
            measure="selected_marketplace_plan_benchmark_ratio",
            value=1.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_bronze_aptc_consumers",
                "state_fips": "06",
                "ledger_geography_level": "state",
            },
        ),
    )

    builder._with_aca_marketplace_source_outputs(
        FakeFrame(),
        specs,
        seed=42,
        simulation=object(),
    )

    assert captured["stage"] == builder.US_ACA_MARKETPLACE_STAGE
    assert captured["stop_after"] is None
    target_tables = captured["tables"]
    assert set(target_tables) >= {
        builder.US_ACA_APTC_TARGET_TABLE,
        "cms_aca_bronze_aptc_consumers_by_state",
    }
    bronze_table = target_tables["cms_aca_bronze_aptc_consumers_by_state"]
    assert bronze_table.to_dict("records") == [
        {
            "state_fips": "06",
            "target": 1.0,
            "source_record_id": (
                "cms_aca.oep2024.state_metal.ca.bronze_aptc_consumers"
            ),
        }
    ]


def test_aca_source_target_tables_ignore_congressional_district_targets() -> None:
    builder = _load_builder_module()

    specs = (
        TargetSpec(
            name="cms_aca.oep2024.state_marketplace.ca.aptc_recipients",
            entity="household",
            measure="assigned_aca_ptc",
            value=100.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_ptc_recipients",
                "state_fips": "06",
                "ledger_geography_level": "state",
            },
        ),
        TargetSpec(
            name="cms_aca.oep2024.state_marketplace.us.aptc_recipients",
            entity="household",
            measure="assigned_aca_ptc",
            value=19_743_689.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_ptc_recipients",
                "ledger_geography_level": "country",
            },
        ),
        TargetSpec(
            name="cms_aca.oep2024.state_marketplace.ca.annualized_aptc_outlays",
            entity="household",
            measure="assigned_aca_ptc",
            value=9_000_000_000.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_spending",
                "state_fips": "06",
                "ledger_geography_level": "state",
            },
        ),
        TargetSpec(
            name="cms_aca.oep2024.congressional_district.ca_01.aptc_recipients",
            entity="household",
            measure="assigned_aca_ptc",
            value=75.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_ptc_recipients",
                "state_fips": "06",
                "ledger_geography_level": "congressional_district",
                "congressional_district_geoid": "0601",
            },
        ),
        TargetSpec(
            name="irs_soi.ty2023.congressional_district_2022.all_returns."
            "ca_total.aptc_recipients",
            entity="household",
            measure="assigned_aca_ptc",
            value=125.0,
            source="SOI",
            family="irs_soi",
            metadata={
                "target_role": "aca_ptc_recipients",
                "state_fips": "06",
                "ledger_geography_level": "state",
                "ledger_layout_groupby_dimension": ("irs_soi.congressional_district"),
                "ledger_layout_groupby_value_id": "ca_total",
            },
        ),
    )

    tables = builder._aca_source_target_tables(specs)

    assert set(tables) == {builder.US_ACA_APTC_TARGET_TABLE}
    aptc_table = tables[builder.US_ACA_APTC_TARGET_TABLE]
    assert aptc_table.to_dict("records") == [
        {
            "state_fips": "06",
            "target": 100.0,
            "source_record_id": "cms_aca.oep2024.state_marketplace.ca.aptc_recipients",
        }
    ]


def test_aca_source_target_tables_refuse_duplicate_state_targets() -> None:
    builder = _load_builder_module()

    specs = (
        TargetSpec(
            name="cms_aca.oep2023.state_marketplace.ca.aptc_recipients",
            entity="household",
            measure="takes_up_aca_if_eligible",
            value=90.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_ptc_recipients",
                "state_fips": "06",
                "ledger_geography_level": "state",
            },
        ),
        TargetSpec(
            name="cms_aca.oep2024.state_marketplace.ca.aptc_recipients",
            entity="household",
            measure="takes_up_aca_if_eligible",
            value=100.0,
            source="CMS Marketplace OEP",
            family="cms_aca",
            metadata={
                "target_role": "aca_ptc_recipients",
                "state_fips": "06",
                "ledger_geography_level": "state",
            },
        ),
    )

    with pytest.raises(RuntimeError, match="received duplicate state target"):
        builder._aca_source_target_tables(specs)


def test_jct_materialization_collapses_reform_tax_units_and_clears_caches(
    monkeypatch,
    tmp_path,
) -> None:
    builder = _load_builder_module()
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.asarray([1, 2, 3], dtype="int64"),
                    "person_household_id": np.asarray([1, 1, 2], dtype="int64"),
                    "person_tax_unit_id": np.asarray([10, 20, 30], dtype="int64"),
                    "person_spm_unit_id": np.asarray([100, 100, 200], dtype="int64"),
                    "person_family_id": np.asarray([1000, 1000, 2000], dtype="int64"),
                    "person_marital_unit_id": np.asarray(
                        [10000, 20000, 30000], dtype="int64"
                    ),
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2], dtype="int64"),
                    "state_fips": np.asarray([6, 36], dtype="int64"),
                }
            ),
            "tax_unit": pd.DataFrame(
                {"tax_unit_id": np.asarray([10, 20, 30], dtype="int64")}
            ),
            "spm_unit": pd.DataFrame(
                {"spm_unit_id": np.asarray([100, 200], dtype="int64")}
            ),
            "family": pd.DataFrame(
                {"family_id": np.asarray([1000, 2000], dtype="int64")}
            ),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": np.asarray([10000, 20000, 30000], dtype="int64")}
            ),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([1.0, 1.0]), kind=WeightKind.DESIGN
            )
        },
    )
    target = TargetSpec(
        name=f"jct.mock_tax_expenditure@{builder.PERIOD}",
        entity="household",
        measure="jct_mock_tax_expenditure",
        value=-45.0,
        source="Mock JCT",
        family="jct",
        signed=True,
    )
    reform_spec = SimpleNamespace(
        neutralized_variable="mock_credit", measure="jct_mock_tax_expenditure"
    )
    datasets = []
    simulations = []
    reform_systems = []
    formula_owned_assertions: list[int] = []
    behavioral_response_checks: list[tuple[object, object, int]] = []
    shared_baseline_system = SimpleNamespace(name="shared baseline system")

    class FakeVariable:
        entity = SimpleNamespace(key="tax_unit")

    class FakeSystem:
        variables = {
            "state_income_tax": FakeVariable(),
            "mock_credit": FakeVariable(),
        }

        def __init__(self, reform=None):
            self.reform = reform
            reform_systems.append(self)

    class FakeMicrosimulation:
        default_tax_benefit_system = FakeSystem
        default_tax_benefit_system_instance = shared_baseline_system

        def __init__(self, *, dataset, reform=None, tax_benefit_system=None):
            self.dataset = dataset
            self.reform = reform
            self.tax_benefit_system = tax_benefit_system
            self.cache_invalidations = 0
            simulations.append(self)

        def calculate(self, variable, *, period, **kwargs):
            assert period == builder.PERIOD
            tax_unit_ids = (
                self.dataset["frame"].table("tax_unit")["tax_unit_id"].to_numpy()
            )
            # A reform engine computes under the reform its system was built
            # with, as policyengine-us does when given that system alone.
            if getattr(self.tax_benefit_system, "reform", None) is not None:
                assert variable == "income_tax"
                assert kwargs == {}
                reform_income_tax_by_id = {10: 90.0, 20: 25.0, 30: 40.0}
                return np.asarray(
                    [reform_income_tax_by_id[id_] for id_ in tax_unit_ids]
                )
            arrays_by_id = {
                "income_tax": {10: 100.0, 20: 30.0, 30: 70.0},
                "taxable_income": {10: 1000.0, 20: 2000.0, 30: 3000.0},
                "adjusted_gross_income": {10: 1100.0, 20: 2100.0, 30: 3100.0},
                "filing_status": {10: "SINGLE", 20: "SINGLE", 30: "SINGLE"},
                "state_income_tax": {10: 5.0, 20: 6.0, 30: 7.0},
            }
            assert kwargs == {}
            return np.asarray([arrays_by_id[variable][id_] for id_ in tax_unit_ids])

        def get_holder(self, variable):
            # The batched base pass reads each population-aggregate holder;
            # this engine never computes one.
            return SimpleNamespace(get_known_periods=lambda: [])

        def _invalidate_all_caches(self):
            self.cache_invalidations += 1

    def fake_dataset_from_frame(
        frame_arg,
        *,
        zero_variables=(),
        system=None,
        assert_no_formula_owned_columns=True,
        period_only=False,
    ):
        # The base simulation and the reform read PERIOD alone.
        assert period_only
        datasets.append(
            (
                frame_arg,
                tuple(zero_variables),
                system,
                assert_no_formula_owned_columns,
            )
        )
        return {"frame": frame_arg, "zero_variables": tuple(zero_variables)}

    def fake_make_zero_variable_reform(system, variable_name):
        assert isinstance(system, FakeSystem)
        assert variable_name == "mock_credit"
        return object()

    def fake_assert_no_formula_owned_columns(frame_arg):
        formula_owned_assertions.append(frame_arg.n("household"))

    def fake_moved_behavioral_response_parameters(
        reform_system, baseline_system, period
    ):
        behavioral_response_checks.append((reform_system, baseline_system, period))
        return []

    monkeypatch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(
            CountryTaxBenefitSystem=FakeSystem,
            Microsimulation=FakeMicrosimulation,
        ),
    )
    monkeypatch.setattr(
        builder,
        "_assert_no_formula_owned_columns",
        fake_assert_no_formula_owned_columns,
    )
    monkeypatch.setattr(builder, "_dataset_from_frame", fake_dataset_from_frame)
    monkeypatch.setattr(
        builder, "_make_zero_variable_reform", fake_make_zero_variable_reform
    )
    monkeypatch.setattr(
        builder,
        "_moved_behavioral_response_parameters",
        fake_moved_behavioral_response_parameters,
    )
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", (reform_spec,))
    monkeypatch.setattr(builder, "SOI_VARIABLE_MAP", {})

    cache_context = {
        "base_dataset_sha256": "test-base-sha",
        "build_commit": "test-commit",
        "policyengine_us_version": "test-policyengine-us",
        "seed": 0,
        "target_period": builder.PERIOD,
        "target_registry_version": "test-target-registry",
        # Required declaration (PR #557): the reform-vector projection
        # fail-closes without it — see the dedicated rejection test.
        "target_frame_materializer_identity_sha256": "test-materializer-digest",
    }
    with pytest.raises(ValueError, match="target_frame_materializer_identity_sha256"):
        builder._reform_vector_cache_context(
            {
                k: v
                for k, v in cache_context.items()
                if k != "target_frame_materializer_identity_sha256"
            }
        )
    target_frame, target_rows, registry, dropped = (
        builder._materialize_target_frame_and_rows(
            frame,
            (target,),
            maximum_microsim_batch_size=1,
            target_materialization_cache_dir=tmp_path,
            target_materialization_cache_context=cache_context,
        )
    )

    household = _household_with_target_rows(target_frame, target_rows)
    assert np.array_equal(household["income_tax"], np.asarray([130.0, 70.0]))
    assert np.array_equal(
        household["jct_mock_tax_expenditure"], np.asarray([-15.0, -30.0])
    )
    assert len(registry) == 1
    assert dropped["dropped_target_names"] == []
    assert dropped["target_materialization_cache"]["hits"] == 0
    assert dropped["target_materialization_cache"]["misses"] == 1
    assert dropped["target_materialization_cache"]["writes"] == 1
    assert len(list(tmp_path.glob("*.json"))) == 1
    assert len(list(tmp_path.glob("*.npy"))) == 1
    # The base simulation runs over the same one-household batches as the
    # reform family, so both build one dataset per household.
    assert [dataset[1] for dataset in datasets] == [
        (),
        (),
        ("mock_credit",),
        ("mock_credit",),
    ]
    assert [dataset[0].n("household") for dataset in datasets] == [1, 1, 1, 1]
    assert [dataset[3] for dataset in datasets] == [False, False, False, False]
    assert formula_owned_assertions == [2, 2]
    assert len(simulations) == 4
    # microcosm#456: one reform system per target family (the metadata system
    # plus one family system), shared by every batch simulation of the family
    # — not one engine build per batch.
    assert len(reform_systems) == 2
    assert [system.reform is not None for system in reform_systems] == [False, True]
    assert [simulation.tax_benefit_system for simulation in simulations] == [
        None,
        None,
        reform_systems[1],
        reform_systems[1],
    ]
    # Each reform batch engine gets the family system alone, not ``reform=``
    # as well, which would make policyengine-us clone that system per batch.
    assert [simulation.reform for simulation in simulations] == [None] * 4
    assert behavioral_response_checks == [
        (reform_systems[1], shared_baseline_system, builder.PERIOD)
    ]
    # Each simulation was released (dataset reference severed), not merely
    # cache-invalidated.
    assert [simulation.dataset for simulation in simulations] == [None] * 4
    assert [simulation.cache_invalidations for simulation in simulations] == [0] * 4
    assert dropped["target_materialization_batching"]["batches"] == 2
    assert (
        dropped["target_materialization_batching"]["jct_reform_families_simulated"] == 1
    )

    target_frame_again, target_rows_again, registry_again, dropped_again = (
        builder._materialize_target_frame_and_rows(
            frame,
            (target,),
            maximum_microsim_batch_size=1,
            target_materialization_cache_dir=tmp_path,
            target_materialization_cache_context=cache_context,
        )
    )

    household_again = _household_with_target_rows(target_frame_again, target_rows_again)
    assert np.array_equal(
        household_again["jct_mock_tax_expenditure"], np.asarray([-15.0, -30.0])
    )
    assert len(registry_again) == 1
    assert dropped_again["dropped_target_names"] == []
    assert dropped_again["target_materialization_cache"]["hits"] == 1
    assert dropped_again["target_materialization_cache"]["misses"] == 0
    assert dropped_again["target_materialization_cache"]["writes"] == 0
    assert [dataset[1] for dataset in datasets] == [
        (),
        (),
        ("mock_credit",),
        ("mock_credit",),
        (),
        (),
    ]
    assert [dataset[0].n("household") for dataset in datasets] == [1] * 6
    assert [dataset[3] for dataset in datasets] == [False] * 6
    assert formula_owned_assertions == [2, 2, 2]
    assert len(simulations) == 6
    # The cache hit skips reform materialization entirely, so the second run
    # adds only its metadata system — no new family system is built.
    assert len(reform_systems) == 3
    assert [system.reform is not None for system in reform_systems] == [
        False,
        True,
        False,
    ]
    assert len(behavioral_response_checks) == 1
    assert [simulation.dataset for simulation in simulations] == [None] * 6
    assert [simulation.cache_invalidations for simulation in simulations] == [0] * 6
    assert (
        dropped_again["target_materialization_batching"][
            "jct_reform_families_simulated"
        ]
        == 0
    )


def test_target_materialization_cache_rejects_value_hash_mismatch(tmp_path) -> None:
    builder = _load_builder_module()
    identity = {
        "schema_version": builder.TARGET_MATERIALIZATION_CACHE_SCHEMA_VERSION,
        "kind": "jct_reform_income_tax_by_household",
        "reform_measure": "mock_credit",
    }
    _, values_path = builder._write_reform_income_tax_cache(
        tmp_path,
        identity,
        np.asarray([1.0, 2.0]),
    )
    with values_path.open("wb") as stream:
        np.save(stream, np.asarray([3.0, 4.0]), allow_pickle=False)

    with pytest.raises(RuntimeError, match="values hash mismatch"):
        builder._read_reform_income_tax_cache(
            tmp_path,
            identity,
            n_households=2,
        )


def test_target_materialization_cache_rejects_pre_557_identities(tmp_path) -> None:
    """Schema-2 and pre-preservation materializer vectors cannot serve."""

    builder = _load_builder_module()
    assert builder.TARGET_MATERIALIZATION_CACHE_SCHEMA_VERSION == 3
    reform_spec = SimpleNamespace(
        measure="jct_mock_tax_expenditure",
        neutralized_variable="mock_credit",
    )
    current_context = {
        "target_frame_materializer_identity_sha256": "version-10-preserved-surface",
    }
    current_identity = builder._target_materialization_cache_identity(
        context=current_context,
        reform_spec=reform_spec,
        n_households=2,
    )

    for stale_schema in (2, 1):
        stale_identity = {
            **current_identity,
            "schema_version": stale_schema,
        }
        builder._write_reform_income_tax_cache(
            tmp_path,
            stale_identity,
            np.asarray([1.0, 2.0]),
        )
        assert (
            builder._read_reform_income_tax_cache(
                tmp_path,
                current_identity,
                n_households=2,
            )
            is None
        )

    pre_557_identity = builder._target_materialization_cache_identity(
        context={
            "target_frame_materializer_identity_sha256": (
                "version-9-release-refitted-surface"
            ),
        },
        reform_spec=reform_spec,
        n_households=2,
    )
    builder._write_reform_income_tax_cache(
        tmp_path,
        pre_557_identity,
        np.asarray([3.0, 4.0]),
    )
    assert (
        builder._read_reform_income_tax_cache(
            tmp_path,
            current_identity,
            n_households=2,
        )
        is None
    )


def test_soi_filtered_targets_keep_mortgage_and_broad_interest_distinct(
    monkeypatch,
) -> None:
    from microcosm.build.us_runtime import split_us_puf_e19200_by_agi_band

    builder = _load_builder_module()
    _installed_variable_metadata_index(builder)
    e19200_total = np.asarray([100.0, 200.0, 300.0, 400.0])
    source_year_agi = np.asarray([-5_000.0, 20_000.0, 100_000.0, 10_000_000.0])
    mortgage_interest, non_mortgage_interest = split_us_puf_e19200_by_agi_band(
        e19200_total, source_year_agi
    )
    assert np.all(non_mortgage_interest > 0)
    broader_interest = mortgage_interest + non_mortgage_interest
    np.testing.assert_array_equal(broader_interest, e19200_total)

    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
                    "person_household_id": np.asarray([1, 1, 2, 2], dtype="int64"),
                    "person_tax_unit_id": np.asarray([10, 20, 30, 40], dtype="int64"),
                    "person_spm_unit_id": np.asarray(
                        [100, 100, 200, 200], dtype="int64"
                    ),
                    "person_family_id": np.asarray(
                        [1000, 1000, 2000, 2000], dtype="int64"
                    ),
                    "person_marital_unit_id": np.asarray(
                        [10000, 20000, 30000, 40000], dtype="int64"
                    ),
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2], dtype="int64"),
                    "state_fips": np.asarray([6, 6], dtype="int64"),
                    "congressional_district_geoid": np.asarray(
                        [601, 602], dtype="int64"
                    ),
                }
            ),
            "tax_unit": pd.DataFrame(
                {
                    "tax_unit_id": np.asarray([10, 20, 30, 40], dtype="int64"),
                    "would_file_taxes_voluntarily": False,
                    **ACA_INPUTS,
                }
            ),
            "spm_unit": pd.DataFrame({"spm_unit_id": np.asarray([100, 200])}),
            "family": pd.DataFrame({"family_id": np.asarray([1000, 2000])}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": np.asarray([10000, 20000, 30000, 40000])}
            ),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([1.0, 1.0]), kind=WeightKind.DESIGN
            )
        },
    )

    def eitc_spec(name, measure, child_filter, *, count=False, variable="eitc"):
        metadata = {
            "variable": variable,
            "agi_lower_bound": "-inf",
            "agi_upper_bound": "inf",
            "filing_status": "All",
            "source_measure_id": "eitc_returns" if count else "eitc_total",
            "ledger_filter_eitc_child_count": child_filter,
            "measure_mode": "indicator_sum" if count else "sum",
        }
        return TargetSpec(
            name=name,
            entity="household",
            measure=measure,
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata=metadata,
        )

    targets = (
        eitc_spec("no_child_amount", "no_child_amount", "0"),
        eitc_spec("two_child_amount", "two_child_amount", "2"),
        eitc_spec("three_plus_amount", "three_plus_amount", "3plus"),
        eitc_spec("two_child_returns", "two_child_returns", "2", count=True),
        eitc_spec(
            "three_plus_return_count",
            "three_plus_return_count",
            "three_or_more_qualifying_children",
            count=True,
        ),
        TargetSpec(
            name="eitc_return_agi",
            entity="household",
            measure="eitc_return_agi",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "adjusted_gross_income",
                "source_variable": "adjusted_gross_income",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "adjusted_gross_income",
                "ledger_domain": (
                    "individual_income_tax_returns_with_earned_income_credit"
                ),
            },
        ),
        TargetSpec(
            name="eitc_return_count",
            entity="household",
            measure="eitc_return_count",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "count",
                "source_variable": "count",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "return_count",
                "ledger_domain": (
                    "individual_income_tax_returns_with_earned_income_credit"
                ),
                "measure_mode": "indicator_sum",
            },
        ),
        TargetSpec(
            name="form_w2_social_security_tips",
            entity="household",
            measure="form_w2_social_security_tips",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "tip_income",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "return_count",
                "measure_mode": "indicator_sum",
            },
        ),
        TargetSpec(
            name="cd_0601_agi",
            entity="household",
            measure="cd_0601_agi",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "adjusted_gross_income",
                "source_variable": "adjusted_gross_income",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "adjusted_gross_income",
                "congressional_district_geoid": "0601",
            },
        ),
        TargetSpec(
            name="cd_0601_tax_filer_individual_count",
            entity="household",
            measure="cd_0601_tax_filer_individual_count",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "tax_filer_individual_count",
                "source_variable": "tax_filer_individual_count",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "tax_filer_individual_count",
                "congressional_district_geoid": "0601",
            },
        ),
        TargetSpec(
            name="medical_dental_expense_amount",
            entity="household",
            measure="medical_dental_expense_amount",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "medical_expense_deduction",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "medical_dental_expense_amount",
                "itemized_only": "true",
            },
        ),
        TargetSpec(
            name="medical_dental_expense_returns",
            entity="household",
            measure="medical_dental_expense_returns",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "medical_expense_deduction",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "medical_dental_expense_returns",
                "measure_mode": "indicator_sum",
                "itemized_only": "true",
            },
        ),
        TargetSpec(
            name="real_estate_taxes_amount",
            entity="household",
            measure="real_estate_taxes_amount",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "real_estate_taxes",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "real_estate_taxes_amount",
                "itemized_only": "true",
            },
        ),
        TargetSpec(
            name="real_estate_taxes_claims",
            entity="household",
            measure="real_estate_taxes_claims",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "real_estate_taxes",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "real_estate_taxes_claims",
                "measure_mode": "indicator_sum",
                "itemized_only": "true",
            },
        ),
        TargetSpec(
            name="limited_state_local_taxes_amount",
            entity="household",
            measure="limited_state_local_taxes_amount",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "salt_deduction",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "limited_state_local_taxes_amount",
                "itemized_only": "true",
            },
        ),
        TargetSpec(
            name="limited_state_local_taxes_returns",
            entity="household",
            measure="limited_state_local_taxes_returns",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "salt_deduction",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "limited_state_local_taxes_returns",
                "measure_mode": "indicator_sum",
                "itemized_only": "true",
            },
        ),
        TargetSpec(
            name="itemized_deductions_amount",
            entity="household",
            measure="itemized_deductions_amount",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "itemized_taxable_income_deductions",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "itemized_deductions_amount",
                "itemized_only": "true",
            },
        ),
        # The returns with itemized deductions (microcosm#1731), a state row
        # and a district row: the tax units that itemize with positive
        # itemized deductions.
        TargetSpec(
            name="itemized_deductions_returns_06",
            entity="household",
            measure="itemized_deductions_returns_06",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "itemized_taxable_income_deductions",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "itemized_deductions_returns",
                "measure_mode": "indicator_sum",
                "itemized_only": "true",
                "state_fips": "06",
            },
        ),
        TargetSpec(
            name="cd_0601_itemized_deductions_returns",
            entity="household",
            measure="cd_0601_itemized_deductions_returns",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "itemized_taxable_income_deductions",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "itemized_deductions_returns",
                "measure_mode": "indicator_sum",
                "itemized_only": "true",
                "state_fips": "06",
                "congressional_district_geoid": "0601",
            },
        ),
        TargetSpec(
            name="total_itemized_deductions_amount",
            entity="household",
            measure="total_itemized_deductions_amount",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "itemized_taxable_income_deductions",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "total_itemized_deductions_amount",
                "itemized_only": "true",
            },
        ),
        TargetSpec(
            name="charitable_amount",
            entity="household",
            measure="charitable_amount",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "charitable_deduction",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "charitable_amount",
                "itemized_only": "true",
            },
        ),
        TargetSpec(
            name="interest_paid_deduction_amount",
            entity="household",
            measure="interest_paid_deduction_amount",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "interest_deduction",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "interest_paid_deduction_amount",
                "itemized_only": "true",
            },
        ),
        TargetSpec(
            name="home_mortgage_interest_amount",
            entity="household",
            measure="home_mortgage_interest_amount",
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata={
                "variable": "deductible_mortgage_interest",
                "agi_lower_bound": "-inf",
                "agi_upper_bound": "inf",
                "filing_status": "All",
                "source_measure_id": "home_mortgage_interest_amount",
                "itemized_only": "true",
            },
        ),
    )

    class FakeVariable:
        entity = SimpleNamespace(key="tax_unit")

    class FakeSystem:
        variables = {
            name: FakeVariable()
            for name in (
                "income_tax",
                "taxable_income",
                "adjusted_gross_income",
                "filing_status",
                "files_return_for_aca_ptc",
                "state_income_tax",
                "eitc",
                "eitc_child_count",
                "itemized_taxable_income_deductions",
                "charitable_deduction",
                "deductible_mortgage_interest",
                "interest_deduction",
                "medical_expense_deduction",
                "real_estate_taxes",
                "salt_deduction",
                "tip_income",
                "tax_unit_size",
                "tax_unit_itemizes",
            )
        }

        def __init__(self, reform=None):
            self.reform = reform

    class FakeMicrosimulation:
        default_tax_benefit_system = FakeSystem

        def __init__(self, *, dataset, reform=None, tax_benefit_system=None):
            self.dataset = dataset
            self.reform = reform
            self.tax_benefit_system = tax_benefit_system

        def calculate(self, variable, *, period, **kwargs):
            assert period == builder.PERIOD
            assert kwargs == {}
            arrays = {
                "income_tax": np.asarray([0.0, 0.0, 0.0, 0.0]),
                "taxable_income": np.asarray([0.0, 0.0, 0.0, 0.0]),
                "adjusted_gross_income": np.asarray(
                    [10_000.0, 20_000.0, 30_000.0, 40_000.0]
                ),
                "files_return_for_aca_ptc": np.ones(4, dtype=bool),
                "filing_status": np.asarray(["SINGLE", "SINGLE", "SINGLE", "SINGLE"]),
                "state_income_tax": np.asarray([0.0, 0.0, 0.0, 0.0]),
                "eitc": np.asarray([100.0, 200.0, 300.0, 0.0]),
                "eitc_child_count": np.asarray([0.0, 2.0, 3.0, 3.0]),
                "itemized_taxable_income_deductions": np.asarray(
                    [1_000.0, 2_000.0, 3_000.0, 4_000.0]
                ),
                "charitable_deduction": np.asarray([10.0, 20.0, 30.0, 40.0]),
                "deductible_mortgage_interest": mortgage_interest,
                "interest_deduction": broader_interest,
                "medical_expense_deduction": np.asarray([100.0, 200.0, 300.0, 400.0]),
                "real_estate_taxes": np.asarray([5_000.0, 6_000.0, 7_000.0, 8_000.0]),
                "salt_deduction": np.asarray([500.0, 600.0, 700.0, 800.0]),
                "tip_income": np.asarray([0.0, 50.0, 0.0, 0.0]),
                "tax_unit_size": np.asarray([1.0, 2.0, 3.0, 4.0]),
                "tax_unit_itemizes": np.asarray([False, True, False, False]),
            }
            return arrays[variable]

        def _invalidate_all_caches(self):
            return None

    monkeypatch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(
            CountryTaxBenefitSystem=FakeSystem,
            Microsimulation=FakeMicrosimulation,
        ),
    )
    monkeypatch.setattr(builder, "_dataset_from_frame", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        builder,
        "SOI_VARIABLE_MAP",
        {
            "adjusted_gross_income": "adjusted_gross_income",
            "eitc": "eitc",
            "itemized_taxable_income_deductions": (
                "itemized_taxable_income_deductions"
            ),
            "charitable_deduction": "charitable_deduction",
            "deductible_mortgage_interest": "deductible_mortgage_interest",
            "interest_deduction": "interest_deduction",
            "medical_expense_deduction": "medical_expense_deduction",
            "real_estate_taxes": "real_estate_taxes",
            "salt_deduction": "salt_deduction",
            "tip_income": "tip_income",
            "tax_filer_individual_count": "tax_unit_size",
        },
    )
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", ())

    target_frame, target_rows, registry, compilation = (
        builder._materialize_target_frame_and_rows(frame, targets)
    )

    household = _household_with_target_rows(target_frame, target_rows)
    assert np.array_equal(household["no_child_amount"], np.asarray([100.0, 0.0]))
    assert np.array_equal(household["two_child_amount"], np.asarray([200.0, 0.0]))
    assert np.array_equal(household["three_plus_amount"], np.asarray([0.0, 300.0]))
    assert np.array_equal(household["two_child_returns"], np.asarray([1.0, 0.0]))
    assert np.array_equal(household["three_plus_return_count"], np.asarray([0.0, 1.0]))
    assert np.array_equal(
        household["eitc_return_agi"], np.asarray([30_000.0, 30_000.0])
    )
    assert np.array_equal(household["eitc_return_count"], np.asarray([2.0, 1.0]))
    assert np.array_equal(
        household["form_w2_social_security_tips"], np.asarray([1.0, 0.0])
    )
    assert np.array_equal(household["cd_0601_agi"], np.asarray([30_000.0, 0.0]))
    assert np.array_equal(
        household["cd_0601_tax_filer_individual_count"], np.asarray([3.0, 0.0])
    )
    assert np.array_equal(
        household["medical_dental_expense_amount"], np.asarray([200.0, 0.0])
    )
    assert np.array_equal(
        household["medical_dental_expense_returns"], np.asarray([1.0, 0.0])
    )
    assert np.array_equal(
        household["real_estate_taxes_amount"], np.asarray([6_000.0, 0.0])
    )
    assert np.array_equal(household["real_estate_taxes_claims"], np.asarray([1.0, 0.0]))
    assert np.array_equal(
        household["limited_state_local_taxes_amount"], np.asarray([600.0, 0.0])
    )
    assert np.array_equal(
        household["limited_state_local_taxes_returns"], np.asarray([1.0, 0.0])
    )
    assert np.array_equal(
        household["itemized_deductions_amount"], np.asarray([2_000.0, 0.0])
    )
    assert np.array_equal(
        household["total_itemized_deductions_amount"], np.asarray([2_000.0, 0.0])
    )
    # Only the second tax unit of the first household itemizes.
    assert np.array_equal(
        household["itemized_deductions_returns_06"], np.asarray([1.0, 0.0])
    )
    assert np.array_equal(
        household["cd_0601_itemized_deductions_returns"], np.asarray([1.0, 0.0])
    )
    assert np.array_equal(household["charitable_amount"], np.asarray([20.0, 0.0]))
    assert np.array_equal(
        household["interest_paid_deduction_amount"],
        np.asarray([broader_interest[1], 0.0]),
    )
    assert np.array_equal(
        household["home_mortgage_interest_amount"],
        np.asarray([mortgage_interest[1], 0.0]),
    )
    np.testing.assert_allclose(
        household["interest_paid_deduction_amount"]
        - household["home_mortgage_interest_amount"],
        np.asarray([non_mortgage_interest[1], 0.0]),
    )
    assert not np.array_equal(
        household["home_mortgage_interest_amount"],
        household["interest_paid_deduction_amount"],
    )
    assert len(registry) == 23
    assert compilation["dropped_target_names"] == []


def test_soi_ctc_targets_materialize_nonrefundable_credit(
    monkeypatch,
) -> None:
    builder = _load_builder_module()
    _installed_variable_metadata_index(builder)
    assert builder.SOI_VARIABLE_MAP["ctc"] == "ctc"
    assert builder.SOI_VARIABLE_MAP["refundable_ctc"] == "refundable_ctc"
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.asarray([1, 2, 3], dtype="int64"),
                    "person_household_id": np.asarray([1, 1, 2], dtype="int64"),
                    "person_tax_unit_id": np.asarray([10, 20, 30], dtype="int64"),
                    "person_spm_unit_id": np.asarray([100, 100, 200], dtype="int64"),
                    "person_family_id": np.asarray([1000, 1000, 2000], dtype="int64"),
                    "person_marital_unit_id": np.asarray(
                        [10000, 20000, 30000], dtype="int64"
                    ),
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2], dtype="int64"),
                    "state_fips": np.asarray([6, 6], dtype="int64"),
                }
            ),
            "tax_unit": pd.DataFrame(
                {
                    "tax_unit_id": np.asarray([10, 20, 30], dtype="int64"),
                    "would_file_taxes_voluntarily": False,
                    **ACA_INPUTS,
                }
            ),
            "spm_unit": pd.DataFrame({"spm_unit_id": np.asarray([100, 200])}),
            "family": pd.DataFrame({"family_id": np.asarray([1000, 2000])}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": np.asarray([10000, 20000, 30000])}
            ),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([1.0, 1.0]), kind=WeightKind.DESIGN
            )
        },
    )

    def soi_spec(name, measure, source_name, source_measure_id, *, count=False):
        metadata = {
            "variable": source_name,
            "agi_lower_bound": "-inf",
            "agi_upper_bound": "inf",
            "filing_status": "All",
            "source_measure_id": source_measure_id,
            "measure_mode": "indicator_sum" if count else "sum",
        }
        return TargetSpec(
            name=name,
            entity="household",
            measure=measure,
            value=1.0,
            source="fixture",
            family="irs_soi",
            metadata=metadata,
        )

    targets = (
        soi_spec("ctc_amount", "ctc_amount", "ctc", "ctc_amount"),
        soi_spec("ctc_claims", "ctc_claims", "ctc", "ctc_claims", count=True),
        soi_spec(
            "actc_amount",
            "actc_amount",
            "refundable_ctc",
            "actc_amount",
        ),
        soi_spec(
            "actc_claims",
            "actc_claims",
            "refundable_ctc",
            "actc_claims",
            count=True,
        ),
    )

    class FakeVariable:
        entity = SimpleNamespace(key="tax_unit")

    class FakeSystem:
        variables = {
            name: FakeVariable()
            for name in (
                "income_tax",
                "taxable_income",
                "adjusted_gross_income",
                "filing_status",
                "files_return_for_aca_ptc",
                "state_income_tax",
                "ctc",
                "ctc_limiting_tax_liability",
                "refundable_ctc",
            )
        }

        def __init__(self, reform=None):
            self.reform = reform

    class FakeMicrosimulation:
        default_tax_benefit_system = FakeSystem

        def __init__(self, *, dataset, reform=None, tax_benefit_system=None):
            self.dataset = dataset
            self.reform = reform
            self.tax_benefit_system = tax_benefit_system

        def calculate(self, variable, *, period, **kwargs):
            assert period == builder.PERIOD
            assert kwargs == {}
            arrays = {
                "income_tax": np.asarray([0.0, 0.0, 0.0]),
                "taxable_income": np.asarray([0.0, 0.0, 0.0]),
                "adjusted_gross_income": np.asarray([10_000.0, 20_000.0, 30_000.0]),
                "files_return_for_aca_ptc": np.ones(3, dtype=bool),
                "filing_status": np.asarray(["SINGLE", "SINGLE", "SINGLE"]),
                "state_income_tax": np.asarray([0.0, 0.0, 0.0]),
                "ctc": np.asarray([1_000.0, 2_000.0, 3_000.0]),
                "ctc_limiting_tax_liability": np.asarray([80.0, 0.0, 20.0]),
                "refundable_ctc": np.asarray([10.0, 30.0, 0.0]),
            }
            return arrays[variable]

        def _invalidate_all_caches(self):
            return None

    monkeypatch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(
            CountryTaxBenefitSystem=FakeSystem,
            Microsimulation=FakeMicrosimulation,
        ),
    )
    monkeypatch.setattr(builder, "_dataset_from_frame", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        builder,
        "SOI_VARIABLE_MAP",
        {
            "ctc": "ctc",
            "refundable_ctc": "refundable_ctc",
        },
    )
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", ())

    target_frame, target_rows, registry, compilation = (
        builder._materialize_target_frame_and_rows(frame, targets)
    )

    household = _household_with_target_rows(target_frame, target_rows)
    assert np.array_equal(household["ctc_amount"], np.asarray([80.0, 20.0]))
    assert np.array_equal(household["ctc_claims"], np.asarray([1.0, 1.0]))
    assert np.array_equal(household["actc_amount"], np.asarray([40.0, 0.0]))
    assert np.array_equal(household["actc_claims"], np.asarray([2.0, 0.0]))
    assert len(registry) == 4
    assert compilation["dropped_target_names"] == []


def test_soi_income_tax_after_credits_targets_materialize_line_22(
    monkeypatch,
) -> None:
    """A06500 and N06500 use Form 1040 line 22 for the selected population.

    Each tax unit contributes ``income_tax_before_credits`` less
    ``income_tax_non_refundable_credits``, floored at zero and rounded to whole
    dollars. Nonfiler 10's $3,000.40 counts as $3,000 only when scoring all
    units. Filer 20 shares the household with unit 10, but its credits
    exceed its tax, so it adds no tax and no return. Filer 30 alone gives
    $270,000 and 3 weighted returns. Including unit 10 adds $6,000 and 2
    returns for a total of $276,000 and 5 returns. The engine's ``income_tax``,
    which also subtracts refundable credits and adds net investment income
    tax, would give $281,400 and 3 returns in either population.
    """

    from microcosm.build.us_runtime import compile_us_fiscal_target_registry
    from test_support.microcosm_build.us_fiscal_targets import (
        _soi_income_tax_fact,
        packaged_reference_facts,
    )

    builder = _load_builder_module()
    _installed_variable_metadata_index(builder)
    amount_fact = _soi_income_tax_fact(2023, value=2_100_000_000_000)
    returns_fact = json.loads(json.dumps(amount_fact))
    for key in ("aggregate_fact_key", "semantic_fact_key", "legacy_fact_key"):
        returns_fact[key] = f"{returns_fact[key]}-returns"
    returns_fact["label"] = "Returns with income tax after credits"
    returns_fact["lineage"]["source_record_id"] = returns_fact["lineage"][
        "source_record_id"
    ].replace("_amount", "_returns")
    returns_fact["value"] = 113_000_000
    returns_fact["layout"]["measure_id"] = "income_tax_liability_returns"
    returns_fact["observed_measure"].update(
        source_measure_id="income_tax_liability_returns",
        source_concept="irs_soi.income_tax_liability_returns",
        unit="count",
    )
    compiled = {
        spec.metadata["ledger_source_record_id"]: spec
        for spec in compile_us_fiscal_target_registry(
            [*packaged_reference_facts(), amount_fact, returns_fact],
            allow_unaged_dollar_targets=True,
        ).specs
    }
    amount = compiled["irs_soi.ty2023.table_3_3.us.all.income_tax_liability_amount"]
    returns = compiled["irs_soi.ty2023.table_3_3.us.all.income_tax_liability_returns"]
    assert returns.metadata["measure_mode"] == "indicator_sum"
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.asarray([1, 2, 3], dtype="int64"),
                    "person_household_id": np.asarray([1, 1, 2], dtype="int64"),
                    "person_tax_unit_id": np.asarray([10, 20, 30], dtype="int64"),
                    "person_spm_unit_id": np.asarray([100, 100, 200], dtype="int64"),
                    "person_family_id": np.asarray([1000, 1000, 2000], dtype="int64"),
                    "person_marital_unit_id": np.asarray(
                        [10000, 20000, 30000], dtype="int64"
                    ),
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2], dtype="int64"),
                    "state_fips": np.asarray([6, 6], dtype="int64"),
                }
            ),
            "tax_unit": pd.DataFrame(
                {
                    "tax_unit_id": np.asarray([10, 20, 30], dtype="int64"),
                    "would_file_taxes_voluntarily": False,
                    **ACA_INPUTS,
                }
            ),
            "spm_unit": pd.DataFrame({"spm_unit_id": np.asarray([100, 200])}),
            "family": pd.DataFrame({"family_id": np.asarray([1000, 2000])}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": np.asarray([10000, 20000, 30000])}
            ),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([2.0, 3.0]), kind=WeightKind.DESIGN
            )
        },
    )
    tax_unit_arrays = {
        "income_tax_before_credits": np.asarray([5_000.4, 1_000.0, 90_000.0]),
        "income_tax_non_refundable_credits": np.asarray([2_000.0, 1_500.0, 0.0]),
        # Unit 10's refundable credits exceed its line 22 tax, and unit 30
        # owes 3,800 of net investment income tax.
        "income_tax": np.asarray([-1_200.0, -3_000.0, 93_800.0]),
    }

    class FakeVariable:
        entity = SimpleNamespace(key="tax_unit")

    class FakeSystem:
        variables = {
            name: FakeVariable()
            for name in (
                "income_tax",
                "taxable_income",
                "adjusted_gross_income",
                "filing_status",
                "files_return_for_aca_ptc",
                "state_income_tax",
                "income_tax_before_credits",
                "income_tax_non_refundable_credits",
            )
        }

        def __init__(self, reform=None):
            self.reform = reform

    class FakeMicrosimulation:
        default_tax_benefit_system = FakeSystem

        def __init__(self, *, dataset, reform=None, tax_benefit_system=None):
            self.dataset = dataset
            self.reform = reform
            self.tax_benefit_system = tax_benefit_system

        def calculate(self, variable, *, period, **kwargs):
            assert period == builder.PERIOD
            assert kwargs == {}
            arrays = {
                **tax_unit_arrays,
                "taxable_income": np.asarray([0.0, 0.0, 0.0]),
                "adjusted_gross_income": np.asarray([60_000.0, 30_000.0, 400_000.0]),
                "files_return_for_aca_ptc": np.asarray([False, True, True]),
                "filing_status": np.asarray(["SINGLE", "SINGLE", "SINGLE"]),
                "state_income_tax": np.asarray([0.0, 0.0, 0.0]),
            }
            return arrays[variable]

        def _invalidate_all_caches(self):
            return None

    monkeypatch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(
            CountryTaxBenefitSystem=FakeSystem,
            Microsimulation=FakeMicrosimulation,
        ),
    )
    monkeypatch.setattr(builder, "_dataset_from_frame", lambda *args, **kwargs: {})
    monkeypatch.setattr(builder, "SOI_VARIABLE_MAP", {})
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", ())

    household_weights = np.asarray([2.0, 3.0])
    for population, first_amount, first_count in (
        ("filers", 0, 0),
        ("all-tax-units", 3_000, 1),
    ):
        target_frame, target_rows, registry, compilation = (
            builder._materialize_target_frame_and_rows(
                frame, (amount, returns), soi_population=population
            )
        )
        assert len(registry) == 2
        assert compilation["dropped_target_names"] == []
        household = _household_with_target_rows(target_frame, target_rows)
        assert np.array_equal(household[amount.measure], [first_amount, 90_000])
        assert np.array_equal(household[returns.measure], [first_count, 1])
        assert np.dot(household_weights, household[amount.measure]) == (
            2 * first_amount + 3 * 90_000
        )
        assert np.dot(household_weights, household[returns.measure]) == (
            2 * first_count + 3
        )


@pytest.mark.parametrize("restatement", ["none", "agreeing", "disagreeing"])
def test_population_age_targets_materialize_person_age_counts(
    monkeypatch,
    restatement,
) -> None:
    """Age-banded targets materialize as ``lower <= age < upper`` person counts.

    ``restatement`` adds the ``ledger_filter_age_{lower,upper}_bound`` keys
    ``ledger_targets._constraint_bound_filters`` stamps from a fact's
    ``age >=`` / ``age <`` rows. Agreeing restatements must change nothing —
    same columns, same values, no target dropped — on both age paths: the
    ``population_age`` materializer and the age-banded
    ``policyengine_variable`` branch the SSA SSI by-age counts use. A
    restated upper edge one year off must stop the build at the guard, naming
    both values, before anything is materialized.
    """

    builder = _load_builder_module()
    _installed_variable_metadata_index(builder)
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.asarray([1, 2, 3, 4], dtype="int64"),
                    "person_household_id": np.asarray([1, 1, 2, 2], dtype="int64"),
                    "person_tax_unit_id": np.asarray([10, 20, 30, 30], dtype="int64"),
                    "person_spm_unit_id": np.asarray(
                        [100, 100, 200, 200], dtype="int64"
                    ),
                    "person_family_id": np.asarray(
                        [1000, 1000, 2000, 2000], dtype="int64"
                    ),
                    "person_marital_unit_id": np.asarray(
                        [10000, 20000, 30000, 30000], dtype="int64"
                    ),
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2], dtype="int64"),
                    "state_fips": np.asarray([6, 12], dtype="int64"),
                    "congressional_district_geoid": np.asarray(
                        ["0601", "1201"], dtype=object
                    ),
                }
            ),
            "tax_unit": pd.DataFrame(
                {"tax_unit_id": np.asarray([10, 20, 30], dtype="int64")}
            ),
            "spm_unit": pd.DataFrame({"spm_unit_id": np.asarray([100, 200])}),
            "family": pd.DataFrame({"family_id": np.asarray([1000, 2000])}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": np.asarray([10000, 20000, 30000])}
            ),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([1.0, 1.0]), kind=WeightKind.DESIGN
            )
        },
    )

    def population_age_spec(
        name,
        lower,
        upper,
        *,
        state_fips=None,
        congressional_district_geoid=None,
    ):
        metadata = {
            "materializer": "population_age",
            "measure_mode": "indicator_sum",
            "target_role": "population_age",
            "geography_scope": (
                "congressional_district"
                if congressional_district_geoid
                else "state"
                if state_fips
                else "national"
            ),
            "age_lower_bound": str(lower),
            "age_upper_bound": str(upper),
            _AGE_STAMP_SOURCE: "constraint_rows",
            **restated_bounds(lower, upper),
        }
        if state_fips:
            metadata["state_fips"] = state_fips
        if congressional_district_geoid:
            metadata["congressional_district_geoid"] = congressional_district_geoid
        return TargetSpec(
            name=name,
            entity="household",
            measure=name,
            value=1.0,
            source="fixture",
            family="census_population",
            metadata=metadata,
        )

    def restated_bounds(lower, upper):
        if restatement == "none":
            return {}
        restated_upper = upper + 1 if restatement == "disagreeing" else upper
        restated = {"ledger_filter_age_lower_bound": str(lower)}
        if upper != "inf":
            restated["ledger_filter_age_upper_bound"] = str(restated_upper)
        return restated

    def ssa_age_band_spec(name, lower, upper):
        # The shape _ssa_ssi_reference_from_fact compiles for an SSA SSI
        # by-age row (microcosm#470): an age-banded person indicator count.
        return TargetSpec(
            name=name,
            entity="household",
            measure=name,
            value=1.0,
            source="fixture",
            family="ssa",
            metadata={
                "materializer": "policyengine_variable",
                "measure_mode": "indicator_sum",
                "base_variable": "ssi",
                "target_role": builder.SSA_SSI_AGE_BAND_RECIPIENTS_TARGET_ROLE,
                "age_lower_bound": str(lower),
                "age_upper_bound": str(upper),
                _AGE_STAMP_SOURCE: "constraint_rows",
                **restated_bounds(lower, upper),
            },
        )

    targets = (
        population_age_spec("national_age_0_to_4", 0, 5),
        population_age_spec("ca_age_0_to_4", 0, 5, state_fips="06"),
        population_age_spec("ca_age_5_to_9", 5, 10, state_fips="06"),
        population_age_spec(
            "ca_01_age_0_to_4",
            0,
            5,
            state_fips="06",
            congressional_district_geoid="0601",
        ),
        ssa_age_band_spec("ssi_under_18", 0, 18),
        ssa_age_band_spec("ssi_age_8_to_64", 8, 65),
    )

    class FakeVariable:
        def __init__(self, entity):
            self.entity = SimpleNamespace(key=entity)

    class FakeSystem:
        variables = {
            "income_tax": FakeVariable("tax_unit"),
            "taxable_income": FakeVariable("tax_unit"),
            "adjusted_gross_income": FakeVariable("tax_unit"),
            "filing_status": FakeVariable("tax_unit"),
            "state_income_tax": FakeVariable("tax_unit"),
            "age": FakeVariable("person"),
            "ssi": FakeVariable("person"),
        }

        def __init__(self, reform=None):
            self.reform = reform

    class FakeMicrosimulation:
        default_tax_benefit_system = FakeSystem

        def __init__(self, *, dataset, reform=None, tax_benefit_system=None):
            self.dataset = dataset
            self.reform = reform
            self.tax_benefit_system = tax_benefit_system

        def calculate(self, variable, *, period, **kwargs):
            assert period == builder.PERIOD
            assert kwargs == {}
            arrays = {
                "income_tax": np.asarray([0.0, 0.0, 0.0]),
                "taxable_income": np.asarray([0.0, 0.0, 0.0]),
                "adjusted_gross_income": np.asarray([0.0, 0.0, 0.0]),
                "filing_status": np.asarray(["SINGLE", "SINGLE", "SINGLE"]),
                "state_income_tax": np.asarray([0.0, 0.0, 0.0]),
                "age": np.asarray([2.0, 7.0, 4.0, 11.0]),
                "ssi": np.asarray([0.0, 300.0, 0.0, 50.0]),
            }
            return arrays[variable]

        def _invalidate_all_caches(self):
            return None

    monkeypatch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(
            CountryTaxBenefitSystem=FakeSystem,
            Microsimulation=FakeMicrosimulation,
        ),
    )
    monkeypatch.setattr(builder, "_dataset_from_frame", lambda *args, **kwargs: {})
    monkeypatch.setattr(builder, "SOI_VARIABLE_MAP", {})
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", ())

    if restatement == "disagreeing":
        with pytest.raises(RuntimeError) as excinfo:
            builder._materialize_target_frame_and_rows(frame, targets)
        message = str(excinfo.value)
        assert (
            "ca_age_5_to_9: ledger_filter_age_upper_bound=11 disagrees with "
            "age_upper_bound=10"
        ) in message
        assert (
            "ssi_under_18: ledger_filter_age_upper_bound=19 disagrees with "
            "age_upper_bound=18"
        ) in message
        return

    target_frame, target_rows, registry, compilation = (
        builder._materialize_target_frame_and_rows(frame, targets)
    )

    household = _household_with_target_rows(target_frame, target_rows)
    assert np.array_equal(household["national_age_0_to_4"], np.asarray([1.0, 1.0]))
    assert np.array_equal(household["ca_age_0_to_4"], np.asarray([1.0, 0.0]))
    assert np.array_equal(household["ca_age_5_to_9"], np.asarray([1.0, 0.0]))
    assert np.array_equal(household["ca_01_age_0_to_4"], np.asarray([1.0, 0.0]))
    # SSI recipients are the age-7 person in household 1 and the age-11 person
    # in household 2; the 8-to-64 band keeps only the latter.
    assert np.array_equal(household["ssi_under_18"], np.asarray([1.0, 1.0]))
    assert np.array_equal(household["ssi_age_8_to_64"], np.asarray([0.0, 1.0]))
    assert len(registry) == 6
    assert compilation["dropped_target_names"] == []


def test_unknown_ledger_filter_metadata_fails_closed() -> None:
    builder = _load_builder_module()
    target = TargetSpec(
        name="unknown_filter_target",
        entity="household",
        measure="income_tax",
        value=1.0,
        source="fixture",
        family="irs_soi",
        metadata={"ledger_filter_unmodeled_axis": "example"},
    )

    try:
        builder._assert_supported_ledger_filter_metadata((target,))
    except RuntimeError as exc:
        assert "ledger_filter_unmodeled_axis" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("Expected unknown Ledger filter metadata to fail closed.")


def _finish_with_recorded_contract(
    builder,
    monkeypatch,
    release_dir: Path,
    *,
    build: str,
    artifact_root: Path,
    evidence_release: bool = False,
) -> tuple[dict[str, str], list[tuple[str, Path, Path | None]]]:
    """Run the builder's last step, recording any release contract it runs.

    It runs none: the publication command's preflight runs the contract, so
    each test checks the rewritten manifests itself.
    """
    validated: list[tuple[str, Path, Path | None]] = []

    def certified(directory, *, artifact_root=None):
        validated.append(("certified", Path(directory), artifact_root))
        return []

    def evidence(directory):
        validated.append(("evidence", Path(directory), None))

    from microcosm.data import contract

    monkeypatch.setattr(contract, "validate_release_dir", certified)
    monkeypatch.setattr(contract, "validate_evidence_release_dir", evidence)
    commands = builder._finish_build_folder_release(
        release_dir,
        build=build,
        artifact_root=artifact_root,
        evidence_release=evidence_release,
    )
    return commands, validated


#: A build run's resource plan as its record carries it (tracker task 1.8 · 4).
BUILD_RESOURCE_PLAN = {
    "schema_version": 1,
    "cores": 6,
    "batch_size": {"option": "--maximum-microsim-batch-size", "value": 2},
}


#: The two runs' resource plans certification hands the manifests.
RELEASE_RESOURCE_PLANS = {
    "build": BUILD_RESOURCE_PLAN,
    "certification": {
        "schema_version": 1,
        "cores": 4,
        "post_export_workers": {"mode": "serial"},
    },
}


def test_build_manifests_emits_policyengine_certifiable_release_manifest(
    monkeypatch, tmp_path
) -> None:
    """The manifests a certified run writes, after its last step rewrites
    them into the build-folder layout of the national release: both name the
    release and the build, the build's details sit at the release
    manifest's top level, each artifact has its role and no revision, and the
    dataset carries the national release's file name (microcosm#1570)."""
    from microcosm.data.build_folder_manifests import publication_commands
    from microcosm.data.contract import (
        US_NATIONAL_RELEASE_ID,
        US_RELEASE_DATASET_FILES,
        _check_build_manifest,
        _check_release_manifest,
    )

    builder = _load_builder_module()
    release_id = "populace-us-2024-abcdef1-20260615"
    release_dir = tmp_path / "releases" / US_NATIONAL_RELEASE_ID
    release_dir.mkdir(parents=True)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / builder.DATASET_FILENAME).write_bytes(b"h5")
    (artifact_root / builder.CALIBRATION_FILENAME).write_bytes(b"npz")
    (release_dir / "calibration_diagnostics.json").write_text("{}")
    (release_dir / "us_source_coverage.json").write_text("{}")
    ssi_diagnostics_path = release_dir / "us_ssi_take_up.json"
    ssi_diagnostics_path.write_text('{"variable":"takes_up_ssi_if_eligible"}')

    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.26.11",
            "policyengine-us": "1.729.0",
        },
    )
    monkeypatch.setattr(
        builder,
        "_git_output",
        lambda *args: "a" * 40 if args == ("rev-parse", "HEAD") else "",
    )
    monkeypatch.setattr(
        builder,
        "target_surface_payload",
        lambda result: {"sha256": "b" * 64, "n_targets": 1},
    )

    result = SimpleNamespace(
        skipped=(),
        diagnostics=(
            SimpleNamespace(
                name=f"nation/cbo/individual_income_tax@{builder.PERIOD}",
                target=1.0,
                initial_estimate=1.0,
                final_estimate=1.0,
            ),
        ),
        initial_loss=2.0,
        final_loss=1.0,
        fraction_within_10pct=1.0,
    )

    class FakeRegistry:
        version = "registry-sha"
        specs = ()

        def __len__(self):
            return 1

    registry = FakeRegistry()

    builder._build_manifests(
        release_id=release_id,
        release_dir=release_dir,
        artifact_root=artifact_root,
        result=result,
        target_surface={"sha256": "b" * 64, "n_targets": 1},
        registry=registry,
        dropped={"dropped_target_names": []},
        target_profile_gate=builder.GateResult(
            name="target_profile_coverage",
            passed=True,
            details={"requirements_checked": 1},
        ),
        base_population_gate=builder.GateResult(
            name="base_population_scale",
            passed=True,
            details={
                "population": 334_200_000.0,
                "benchmark": 334_200_000.0,
                "relative_error": 0.0,
                "mass_repair": {
                    "method": "rescale_household_weights_to_census_person_population",
                    "applied": True,
                    "factor": 5.87,
                },
            },
        ),
        health_input_gate=builder.GateResult(
            name="health_input_signal",
            passed=True,
            details={
                "unique_counts": {
                    "takes_up_aca_if_eligible": 2,
                    "selected_marketplace_plan_benchmark_ratio": 3,
                }
            },
        ),
        timing={
            "target_compilation_seconds": 3.0,
            "calibration_seconds": 4.0,
            "total_build_seconds": 7.0,
        },
        default_dataset={
            "method": "l0_refit",
            "sparse": True,
            "n_candidate_households": 337_704,
            "n_selected_households": 57_240,
            "n_exported_households": 57_240,
            "l0_lambda_share": 0.8,
        },
        acs_predictor_join={
            "enabled": True,
            "crosswalk": {"sha256": "c" * 64},
            "join": {"acs_source_people": 856_626},
        },
        resource_plan=RELEASE_RESOURCE_PLANS,
    )
    commands, validated = _finish_with_recorded_contract(
        builder,
        monkeypatch,
        release_dir,
        build=release_id,
        artifact_root=artifact_root,
    )

    assert validated == []
    assert commands == publication_commands(
        release_dir, repo_id=builder.REPO_ID, artifact_root=artifact_root
    )
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    for document in (manifest, build_manifest):
        assert document["release"] == US_NATIONAL_RELEASE_ID
        assert document["build"] == release_id
        assert "build_id" not in document
    expected_acs_join = {
        "enabled": True,
        "crosswalk": {"sha256": "c" * 64},
        "join": {"acs_source_people": 856_626},
    }
    assert build_manifest["acs_predictor_join"] == expected_acs_join
    assert manifest["acs_predictor_join"] == expected_acs_join
    assert build_manifest["gates"]["target_profile_coverage"]["passed"]
    assert (
        build_manifest["gates"]["target_profile_coverage"]["details"][
            "requirements_checked"
        ]
        == 1
    )
    assert build_manifest["gates"]["health_input_signal"]["passed"]
    assert build_manifest["gates"]["health_input_signal"]["details"][
        "unique_counts"
    ] == {
        "takes_up_aca_if_eligible": 2,
        "selected_marketplace_plan_benchmark_ratio": 3,
    }
    assert build_manifest["gates"]["base_population_scale"]["passed"]
    assert (
        build_manifest["gates"]["base_population_scale"]["details"]["relative_error"]
        == 0.0
    )
    assert (
        build_manifest["gates"]["base_population_scale"]["details"]["mass_repair"][
            "method"
        ]
        == "rescale_household_weights_to_census_person_population"
    )
    assert manifest["data_package"] == {"name": "microcosm-data", "version": "0.1.0"}
    assert manifest["default_datasets"] == {"national": "microcosm_us_2024"}
    assert (
        manifest["artifacts"]["microcosm_us_2024"]["path"]
        == (US_RELEASE_DATASET_FILES[US_NATIONAL_RELEASE_ID])
    )
    assert manifest["artifacts"]["microcosm_us_2024"]["role"] == "dataset"
    assert manifest["artifacts"]["microcosm_us_2024_calibration"] == {
        "kind": "calibration",
        "path": "microcosm_us_2024_calibration.npz",
        "repo_id": builder.REPO_ID,
        "sha256": hashlib.sha256(b"npz").hexdigest(),
        "role": "calibration_weights",
    }
    assert manifest["built_with_model_package"] == {
        "name": "policyengine-us",
        "version": "1.729.0",
    }
    assert build_manifest["timing"] == {
        "target_compilation_seconds": 3.0,
        "calibration_seconds": 4.0,
        "total_build_seconds": 7.0,
    }
    assert build_manifest["dataset"]["default"] == {
        "method": "l0_refit",
        "sparse": True,
        "n_candidate_households": 337_704,
        "n_selected_households": 57_240,
        "n_exported_households": 57_240,
        "l0_lambda_share": 0.8,
    }
    assert "area_artifacts" not in build_manifest
    assert manifest["timing"] == {
        "target_compilation_seconds": 3.0,
        "calibration_seconds": 4.0,
        "total_build_seconds": 7.0,
    }
    assert manifest["default_dataset"] == build_manifest["dataset"]["default"]
    # Both runs' resource plans are run metadata beside the timing (tracker
    # task 1.8 · 4); the release manifest's build details, the plan among
    # them, move to its top level in the build-folder layout.
    assert build_manifest.get("resource_plan") == RELEASE_RESOURCE_PLANS
    assert manifest.get("resource_plan") == RELEASE_RESOURCE_PLANS
    assert manifest["base_population_scale"]["details"]["mass_repair"]["factor"] == 5.87
    assert manifest["compatible_core_packages"] == [
        {"name": "policyengine-core", "specifier": "==3.26.11"}
    ]
    assert manifest["compatible_model_packages"] == [
        {"name": "policyengine-us", "specifier": "==1.729.0"}
    ]
    assert not any(
        key.startswith(("states/", "districts/")) for key in manifest["artifacts"]
    )
    assert manifest["artifacts"]["us_ssi_take_up"] == {
        "kind": "diagnostics",
        "path": "us_ssi_take_up.json",
        "repo_id": builder.REPO_ID,
        "sha256": builder._sha256(ssi_diagnostics_path),
        "role": "us_ssi_take_up",
    }
    for artifact in manifest["artifacts"].values():
        assert artifact["repo_id"] == builder.REPO_ID
        assert "revision" not in artifact
        assert artifact["kind"]
        assert artifact["sha256"]
        assert artifact["role"]
    # The release contract's own checks of both manifests accept them.
    failures: list[str] = []
    _check_build_manifest(build_manifest, US_NATIONAL_RELEASE_ID, failures)
    _check_release_manifest(manifest, US_NATIONAL_RELEASE_ID, failures)
    assert failures == []


def _minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root):
    result = SimpleNamespace(
        skipped=(),
        diagnostics=(
            SimpleNamespace(
                name=f"nation/cbo/individual_income_tax@{builder.PERIOD}",
                target=1.0,
                initial_estimate=1.0,
                final_estimate=1.0,
            ),
        ),
        initial_loss=2.0,
        final_loss=1.0,
        fraction_within_10pct=1.0,
    )

    class FakeRegistry:
        version = "registry-sha"
        specs = ()

        def __len__(self):
            return 1

    return dict(
        release_id=release_id,
        release_dir=release_dir,
        artifact_root=artifact_root,
        result=result,
        target_surface={"sha256": "b" * 64, "n_targets": 1},
        registry=FakeRegistry(),
        dropped={"dropped_target_names": []},
        target_profile_gate=builder.GateResult(
            name="target_profile_coverage",
            passed=True,
            details={"requirements_checked": 1},
        ),
        default_dataset={"method": "dense_no_l0", "sparse": False},
    )


def test_build_manifests_records_diagnostics_failure_without_a_file(
    monkeypatch,
    tmp_path,
) -> None:
    builder = _load_builder_module()
    release_id = "populace-us-2024-diagnostics-failure"
    release_dir = tmp_path / "release" / release_id
    release_dir.mkdir(parents=True)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / builder.DATASET_FILENAME).write_bytes(b"h5")
    (artifact_root / builder.CALIBRATION_FILENAME).write_bytes(b"npz")
    (release_dir / "us_source_coverage.json").write_text("{}")
    (release_dir / "us_ssi_take_up.json").write_text("{}")
    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.32.5",
            "policyengine-us": "2.2.1",
        },
    )
    monkeypatch.setattr(builder, "_git_output", lambda *args: "a" * 40)
    monkeypatch.setattr(
        builder,
        "target_surface_payload",
        lambda result: (_ for _ in ()).throw(
            AssertionError("manifest generation must reuse the supplied target surface")
        ),
    )
    failure = SimpleNamespace(
        status="failed",
        expected_schema_version=8,
        error_code="validation_error",
        message="Target hierarchy is incomplete.",
    )

    builder._build_manifests(
        diagnostics_outcome=failure,
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
    )

    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert manifest["calibration_diagnostics"] == {
        "status": "failed",
        "expected_schema_version": 8,
        "error_code": "validation_error",
        "message": "Target hierarchy is incomplete.",
    }
    assert "calibration_diagnostics" not in manifest["artifacts"]
    assert not (release_dir / "calibration_diagnostics.json").exists()


def _gate_failed_exact_k_inputs(builder):
    class FakeFrame:
        @staticmethod
        def n(entity):
            assert entity == "household"
            return 20_000

    outcome = SimpleNamespace(
        result=SimpleNamespace(frame=FakeFrame()),
        selection_receipt={
            "k": 20_000,
            "pi_hi": 0.95,
            "seed": 17,
            "certainty_count": 3,
            "boundary_pool_size": 100,
            "design": "sampford",
        },
        refit_baseline_diagnostics={"method": "fixture"},
    )
    args = SimpleNamespace(
        exact_k=20_000,
        seed=17,
        pool_release_id="fixture-publication",
        allow_gate_failed_base_pool=True,
    )
    failures = ["asec incidence differs", "puf_tax_detail incidence differs"]
    pool_manifest = {
        "status": "gate_failed",
        "simulation_ready": False,
        "agreement_diagnostics": {"sha256": "2" * 64},
        "agreement_gate": {
            "passed": False,
            "gates": {
                "us_by_origin_battery": {
                    "passed": False,
                    "failures": failures,
                    "details": {"fixture": True},
                }
            },
        },
    }
    authenticated_pool_h5 = builder.AuthenticatedPoolH5(
        path=Path("pool.h5"),
        sha256="1" * 64,
        size_bytes=123,
        publication_run_id="fixture-publication",
        manifest_sha256="a" * 64,
    )
    return {
        "args": args,
        "outcome": outcome,
        "pool_manifest": pool_manifest,
        "authenticated_pool_h5": authenticated_pool_h5,
        "ledger_artifact": {"facts_sha256": "3" * 64},
        "target_surface": {
            "sha256": "4" * 64,
            "names_sha256": "6" * 64,
            "values_sha256": "7" * 64,
        },
        "target_loss_basis": {"method": "fixture"},
        "incumbent_diagnostics_sha256": "5" * 64,
        "incumbent_fit_gate": builder.GateResult("incumbent_fit", True),
        "puf_tail_gate": builder.GateResult("puf_tail", True),
    }


def test_exact_k_receipt_stays_strict_even_when_base_h5_opt_in_is_present() -> None:
    builder = _load_builder_module()

    with pytest.raises(RuntimeError, match="lost its passing agreement gate"):
        builder._exact_k_ladder_manifest_payload(**_gate_failed_exact_k_inputs(builder))


def test_exact_k_receipt_carries_current_worker_authentication() -> None:
    builder = _load_builder_module()
    inputs = _gate_failed_exact_k_inputs(builder)
    worker_authentication = {
        "manifest_schema_version": 10,
        "execution_config_schema_version": 6,
        "worker_execution_schema_version": 1,
        "semantic_identity_sha256": "6" * 64,
        "audit_aliases": {
            "sys_executable": "/audit/python",
            "sys_prefix": "/audit",
            "argv_template_0": "/audit/python",
        },
    }
    inputs["pool_manifest"]["agreement_gate"] = {"passed": True}
    inputs["pool_manifest"]["worker_execution_authentication"] = worker_authentication
    inputs["authenticated_pool_h5"] = builder.AuthenticatedPoolH5(
        path=Path("pool.h5"),
        sha256="1" * 64,
        size_bytes=123,
        publication_run_id="fixture-publication",
        manifest_sha256="a" * 64,
        worker_execution_authentication=worker_authentication,
    )

    receipt = builder._exact_k_ladder_manifest_payload(**inputs)

    assert receipt["pool"]["worker_execution_authentication"] == (worker_authentication)


@pytest.mark.parametrize("missing_hash", ("names_sha256", "values_sha256"))
def test_exact_k_record_refuses_a_target_set_without_name_and_value_hashes(
    missing_hash: str,
) -> None:
    """The exact-k record never writes a missing fingerprint hash as null."""
    builder = _load_builder_module()
    inputs = _gate_failed_exact_k_inputs(builder)
    inputs["pool_manifest"] = {
        **inputs["pool_manifest"],
        "agreement_gate": {"passed": True},
    }
    target_surface = dict(inputs["target_surface"])
    del target_surface[missing_hash]
    inputs["target_surface"] = target_surface

    with pytest.raises(
        ValueError,
        match=rf"target_surface\.{missing_hash} must be 64 lowercase hexadecimal",
    ):
        builder._exact_k_ladder_manifest_payload(**inputs)


def _gate_failed_base_pool_receipt() -> dict[str, object]:
    failures = [
        {"gate": "us_by_origin_battery", "message": "asec incidence differs"},
        {
            "gate": "us_by_origin_battery",
            "message": "puf_tax_detail incidence differs",
        },
    ]
    verdict = {
        "passed": False,
        "gates": {
            "us_by_origin_battery": {
                "passed": False,
                "failures": [entry["message"] for entry in failures],
                "details": {"fixture": True},
            }
        },
    }
    return {
        "artifact_kind": "populace_us_multispine_input_pool",
        "status": "gate_failed",
        "simulation_ready": False,
        "manifest_sha256": "a" * 64,
        "publication_run_id": "fixture-publication",
        "pool_h5_sha256": "1" * 64,
        "pool_h5_size_bytes": 123,
        "allow_gate_failed_base_pool": True,
        "agreement_gate_reference": {
            "battery_status": "red",
            "passed": False,
            "gates_json_sha256": "2" * 64,
            "failure_count": len(failures),
            "failures": failures,
            "verdict": verdict,
        },
    }


def test_gate_failed_base_pool_verdict_is_carried_into_release_manifest(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    receipt = _gate_failed_base_pool_receipt()
    release_id = "populace-us-2024-gate-failed-fixture"
    release_dir = tmp_path / "release" / release_id
    release_dir.mkdir(parents=True)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / builder.DATASET_FILENAME).write_bytes(b"h5")
    (artifact_root / builder.CALIBRATION_FILENAME).write_bytes(b"npz")
    (release_dir / "calibration_diagnostics.json").write_text("{}")
    (release_dir / "us_source_coverage.json").write_text("{}")
    (release_dir / "us_ssi_take_up.json").write_text("{}")
    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.26.11",
            "policyengine-us": "1.752.2",
        },
    )
    monkeypatch.setattr(builder, "_git_output", lambda *args: "a" * 40)
    monkeypatch.setattr(
        builder,
        "target_surface_payload",
        lambda result: {"sha256": "b" * 64, "n_targets": 1},
    )

    builder._build_manifests(
        base_pool=receipt,
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
    )

    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert build_manifest["base_pool"] == receipt
    assert release_manifest["build"]["base_pool"] == receipt


def test_build_manifests_uses_loadable_paths_and_round_trips_exact_count_receipt(
    monkeypatch, tmp_path
) -> None:
    """An exact-k build is a build of the national release: it declares the
    national release's dataset file and keys, and its exact-count receipt
    rides into the release manifest's top level (microcosm#1570)."""
    from microcosm.data.contract import (
        US_EVIDENCE_RELEASE_ID,
        US_NATIONAL_RELEASE_ID,
        US_RELEASE_DATASET_FILES,
    )

    builder = _load_builder_module()
    release_id = "populace-us-2024-k57240-fixture"
    dataset_key = builder.DATASET_KEY
    calibration_key = builder.CALIBRATION_KEY
    dataset_filename = builder.DATASET_FILENAME
    calibration_filename = builder.CALIBRATION_FILENAME
    assert (dataset_key, dataset_filename) == (
        "microcosm_us_2024",
        "microcosm_us_2024.h5",
    )
    assert (calibration_key, calibration_filename) == (
        "microcosm_us_2024_calibration",
        "microcosm_us_2024_calibration.npz",
    )
    # The national and evidence releases' new builds declare this one file.
    assert dataset_filename == US_RELEASE_DATASET_FILES[US_NATIONAL_RELEASE_ID]
    assert dataset_filename == US_RELEASE_DATASET_FILES[US_EVIDENCE_RELEASE_ID]
    release_dir = tmp_path / "releases" / US_NATIONAL_RELEASE_ID
    release_dir.mkdir(parents=True)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / dataset_filename).write_bytes(b"h5")
    (artifact_root / calibration_filename).write_bytes(b"npz")
    (release_dir / "calibration_diagnostics.json").write_text("{}")
    (release_dir / "us_source_coverage.json").write_text("{}")
    (release_dir / "us_ssi_take_up.json").write_text("{}")
    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.26.11",
            "policyengine-us": "1.752.2",
        },
    )
    monkeypatch.setattr(builder, "_git_output", lambda *args: "a" * 40)
    monkeypatch.setattr(
        builder,
        "target_surface_payload",
        lambda result: {"sha256": "b" * 64, "n_targets": 1},
    )
    selection_receipt = {
        "k": 57_240,
        "pi_hi": 0.95,
        "seed": 17,
        "certainty_count": 3,
        "boundary_pool_size": 100,
        "design": "sampford",
    }
    ladder = {
        "k": 57_240,
        "seed": 17,
        "selection_receipt": selection_receipt,
        "refit_baseline_diagnostics": {
            "method": "normalized_horvitz_thompson_w_over_q"
        },
        "pool": {
            "release_id": "fixture-pool",
            "release_id_source": "pool_manifest.publication_run_id",
            "manifest_sha256": "c" * 64,
            "pool_h5_sha256": "d" * 64,
        },
        "agreement_gate_reference": {
            "passed": True,
            "diagnostics_sha256": "e" * 64,
        },
        "frozen_target_register": {
            "target_names_sha256": "b" * 64,
            "target_values_sha256": "a" * 64,
            "incumbent_diagnostics_sha256": "f" * 64,
            "incumbent_fit": {
                "passed": True,
                "failures": [],
                "details": {
                    "candidate_loss": 0.1,
                    "incumbent_loss": 0.2,
                },
            },
        },
        "invariant_battery": {
            "puf_capital_gains_tail": {
                "passed": True,
                "failures": [],
                "details": {"status": "retained"},
            }
        },
    }

    builder._build_manifests(
        dataset_key=dataset_key,
        dataset_filename=dataset_filename,
        calibration_key=calibration_key,
        calibration_filename=calibration_filename,
        exact_k_ladder=ladder,
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
    )
    _, validated = _finish_with_recorded_contract(
        builder,
        monkeypatch,
        release_dir,
        build=release_id,
        artifact_root=artifact_root,
    )

    assert validated == []
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert release_manifest["release"] == US_NATIONAL_RELEASE_ID
    assert release_manifest["build"] == release_id
    assert build_manifest["exact_k_ladder"] == ladder
    assert (
        build_manifest["gates"]["exact_k_frozen_register_fit"]
        == (ladder["frozen_target_register"]["incumbent_fit"])
    )
    assert (
        build_manifest["gates"]["exact_k_puf_capital_gains_tail"]
        == (ladder["invariant_battery"]["puf_capital_gains_tail"])
    )
    assert release_manifest["exact_k_ladder"] == ladder
    assert release_manifest["exact_k_ladder"]["selection_receipt"] == (
        selection_receipt
    )
    assert build_manifest["dataset"]["filename"] == dataset_filename
    assert build_manifest["calibration"]["filename"] == calibration_filename
    assert release_manifest["default_datasets"] == {"national": dataset_key}
    assert release_manifest["artifacts"][dataset_key]["path"] == dataset_filename
    assert (
        release_manifest["artifacts"][calibration_key]["path"] == calibration_filename
    )


def test_an_evidence_run_finishes_its_build_in_the_evidence_release(
    monkeypatch, tmp_path
) -> None:
    """An evidence-tier build is a build of the evidence release: its last
    step rewrites the manifests for that release, checks them against the
    evidence contract, and gives the build-folder publication commands, so
    no latest-evidence.json pointer file is involved (microcosm#1570)."""
    from microcosm.data.build_folder_manifests import publication_commands
    from microcosm.data.contract import (
        EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION,
        US_EVIDENCE_RELEASE_ID,
    )

    builder = _load_builder_module()
    build = "populace-us-2024-evidence-abcdef1-20260615"
    release_dir = tmp_path / "releases" / US_EVIDENCE_RELEASE_ID
    release_dir.mkdir(parents=True)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / builder.DATASET_FILENAME).write_bytes(b"h5")
    (artifact_root / builder.CALIBRATION_FILENAME).write_bytes(b"npz")
    (release_dir / "calibration_diagnostics.json").write_text("{}")
    (release_dir / "us_source_coverage.json").write_text("{}")
    (release_dir / "us_ssi_take_up.json").write_text("{}")
    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.26.11",
            "policyengine-us": "1.752.2",
        },
    )
    monkeypatch.setattr(builder, "_git_output", lambda *args: "a" * 40)
    known_failures = [
        {
            "failure": "QRF tail concentration failed: fixture column.",
            "owner": "PolicyEngine/microcosm#481",
        }
    ]

    builder._build_manifests(
        evidence_known_failures=known_failures,
        **_minimal_manifest_kwargs(builder, build, release_dir, artifact_root),
    )
    commands, validated = _finish_with_recorded_contract(
        builder,
        monkeypatch,
        release_dir,
        build=build,
        artifact_root=artifact_root,
        evidence_release=True,
    )

    assert validated == []
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    for document in (release_manifest, build_manifest):
        assert document["release"] == US_EVIDENCE_RELEASE_ID
        assert document["build"] == build
    assert release_manifest["schema_version"] == (
        EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION
    )
    assert release_manifest["tier"] == "evidence"
    assert release_manifest["known_failures"] == known_failures
    assert release_manifest["artifacts"]["microcosm_us_2024"]["path"] == (
        "microcosm_us_2024.h5"
    )
    assert commands == publication_commands(
        release_dir, repo_id=builder.REPO_ID, artifact_root=artifact_root
    )
    for command in commands.values():
        assert "microcosm-publish-release-build" in command
        assert "latest-evidence" not in command
        assert "--evidence" not in command


def _gate_evidence_release_dir(
    builder, monkeypatch, tmp_path, *, coverage, release: str | None = None
):
    """A release dir with the contract files a manifest build hashes.

    It is named after the build (the tagged layout), or after ``release``
    when given, as a US build's directory is since microcosm#1570.
    """
    release_id = "populace-us-2024-abcdef1-20260923"
    if release is None:
        release_dir = tmp_path / "release" / release_id
    else:
        release_dir = tmp_path / "releases" / release
    release_dir.mkdir(parents=True)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / builder.DATASET_FILENAME).write_bytes(b"h5")
    (artifact_root / builder.CALIBRATION_FILENAME).write_bytes(b"npz")
    (release_dir / "calibration_diagnostics.json").write_text("{}")
    (release_dir / "us_source_coverage.json").write_text(json.dumps(coverage))
    (release_dir / "us_ssi_take_up.json").write_text("{}")
    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.26.11",
            "policyengine-us": "2.2.1",
        },
    )
    monkeypatch.setattr(builder, "_git_output", lambda *args: "a" * 40)
    return release_id, release_dir, artifact_root


@pytest.mark.parametrize(
    "scoring_available", (True, False), ids=("available", "unavailable")
)
def test_build_manifests_selects_ssi_social_security_holdout_for_publication(
    monkeypatch, tmp_path, scoring_available
) -> None:
    from microcosm.build.us_runtime.ssi_social_security_holdout import (
        ssi_social_security_holdout_payload,
    )
    from microcosm.data.contract import (
        _check_local_artifact_hashes,
        _check_release_manifest,
    )

    builder = _load_builder_module()
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}
    )

    def score_holdout(name, consumer, **kwargs):
        assert name == "ssi_social_security_holdout"
        if not scoring_available:
            raise RuntimeError("holdout scoring is unavailable")
        return ssi_social_security_holdout_payload(
            np.array([40, 70]),
            np.array([100.0, 100.0]),
            np.array([0.0, 200.0]),
            np.array([1.0, 2.0]),
            period=builder.PERIOD,
        )

    monkeypatch.setattr(builder, "_score_post_export_consumer", score_holdout)
    builder._write_ssi_social_security_holdout(
        release_dir=release_dir,
        dataset_path=artifact_root / builder.DATASET_FILENAME,
        release_id=release_id,
    )
    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root)
    )

    filename = "us_ssi_social_security_holdout.json"
    holdout_path = release_dir / filename
    holdout = json.loads(holdout_path.read_text())
    assert holdout["status"] == ("available" if scoring_available else "unavailable")
    assert holdout["release_id"] == release_id
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert manifest["artifacts"]["us_ssi_social_security_holdout"] == {
        "kind": "diagnostics",
        "path": filename,
        "repo_id": builder.REPO_ID,
        "revision": release_id,
        "sha256": hashlib.sha256(holdout_path.read_bytes()).hexdigest(),
    }
    assert filename in _declared_artifacts_in_build_directory(release_dir)
    failures: list[str] = []
    _check_release_manifest(manifest, release_id, failures)
    _check_local_artifact_hashes(release_dir, manifest, failures)
    assert failures == []


def test_build_manifests_and_staging_wire_us_aca_take_up_artifact(
    monkeypatch, tmp_path
) -> None:
    from microcosm.data.contract import (
        _check_local_artifact_hashes,
        _check_release_manifest,
    )

    builder = _load_builder_module()
    assert "us_aca_take_up" in builder.US_STAGING_RESULT_FILES
    assert "us_aca_take_up.json" in builder.US_CERTIFICATION_OUTPUT_FILES

    # When us_aca_take_up.json is absent (e.g. legacy build record without
    # take_up.aca), _build_manifests succeeds and omits the artifact cleanly.
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path / "without_aca", coverage={}
    )
    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root)
    )
    manifest_without = json.loads((release_dir / "release_manifest.json").read_text())
    assert "us_aca_take_up" not in manifest_without["artifacts"]

    # When us_aca_take_up.json is written during certification, _build_manifests
    # pins its SHA-256 and contract/publication helpers recognize it.
    release_id2, release_dir2, artifact_root2 = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path / "with_aca", coverage={}
    )
    aca_path = release_dir2 / "us_aca_take_up.json"
    aca_path.write_text(
        '{"schema_version": 1, "variable": "takes_up_aca_if_eligible"}\n'
    )
    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id2, release_dir2, artifact_root2)
    )
    manifest_with = json.loads((release_dir2 / "release_manifest.json").read_text())
    assert manifest_with["artifacts"]["us_aca_take_up"] == {
        "kind": "diagnostics",
        "path": "us_aca_take_up.json",
        "repo_id": builder.REPO_ID,
        "revision": release_id2,
        "sha256": hashlib.sha256(aca_path.read_bytes()).hexdigest(),
    }
    assert "us_aca_take_up.json" in _declared_artifacts_in_build_directory(release_dir2)
    failures: list[str] = []
    _check_release_manifest(manifest_with, release_id2, failures)
    _check_local_artifact_hashes(release_dir2, manifest_with, failures)
    assert failures == []


@pytest.mark.parametrize(
    "scoring_available", (True, False), ids=("available", "unavailable")
)
def test_build_manifests_selects_medicare_irmaa_holdout_for_publication(
    monkeypatch, tmp_path, scoring_available
) -> None:
    from microcosm.build.us_runtime.medicare_irmaa_holdout import (
        medicare_irmaa_holdout_payload,
    )
    from microcosm.data.contract import (
        _check_local_artifact_hashes,
        _check_release_manifest,
    )

    builder = _load_builder_module()
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}
    )

    def score_holdout(name, consumer, **kwargs):
        assert name == "medicare_irmaa_holdout"
        if not scoring_available:
            raise RuntimeError("holdout scoring is unavailable")
        return medicare_irmaa_holdout_payload(
            np.array([True, False]),
            np.array([3_000.0, 0.0]),
            np.array([2_000.0, 2_000.0]),
            np.array([200.0, 0.0]),
            np.array([1.0, 2.0]),
            period=builder.PERIOD,
        )

    monkeypatch.setattr(builder, "_score_post_export_consumer", score_holdout)
    builder._write_medicare_irmaa_holdout(
        release_dir=release_dir,
        dataset_path=artifact_root / builder.DATASET_FILENAME,
        release_id=release_id,
    )
    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root)
    )

    filename = "us_medicare_irmaa_holdout.json"
    holdout_path = release_dir / filename
    holdout = json.loads(holdout_path.read_text())
    assert holdout["status"] == ("available" if scoring_available else "unavailable")
    assert holdout["release_id"] == release_id
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert manifest["artifacts"]["us_medicare_irmaa_holdout"] == {
        "kind": "diagnostics",
        "path": filename,
        "repo_id": builder.REPO_ID,
        "revision": release_id,
        "sha256": hashlib.sha256(holdout_path.read_bytes()).hexdigest(),
    }
    assert filename in _declared_artifacts_in_build_directory(release_dir)
    failures: list[str] = []
    _check_release_manifest(manifest, release_id, failures)
    _check_local_artifact_hashes(release_dir, manifest, failures)
    assert failures == []


@pytest.mark.parametrize(
    "scoring_available", (True, False), ids=("available", "unavailable")
)
def test_build_manifests_selects_snap_caseload_composition_holdout_for_publication(
    monkeypatch, tmp_path, scoring_available
) -> None:
    from microcosm.build.us_runtime.snap_caseload_composition_holdout import (
        SNAP_CASELOAD_COMPOSITION_HOLDOUT_VARIABLES,
        snap_caseload_composition_holdout_payload,
    )
    from microcosm.data.contract import (
        _check_local_artifact_hashes,
        _check_release_manifest,
    )

    builder = _load_builder_module()
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}
    )

    def score_holdout(name, consumer, **kwargs):
        assert name == "snap_caseload_composition_holdout"
        if not scoring_available:
            raise RuntimeError("holdout scoring is unavailable")
        values = (
            [1_200.0, 0.0],
            [True, True],
            [False, True],
            [True, True],
            [True, True],
            [0.0, 0.0],
            [True, False],
            [False, False],
            [2, 1],
            [6, 6],
        )
        units = pd.DataFrame(
            dict(zip(SNAP_CASELOAD_COMPOSITION_HOLDOUT_VARIABLES, values, strict=True))
        )
        units["weight"] = [1.0, 2.0]
        return snap_caseload_composition_holdout_payload(units, period=builder.PERIOD)

    monkeypatch.setattr(builder, "_score_post_export_consumer", score_holdout)
    builder._write_snap_caseload_composition_holdout(
        release_dir=release_dir,
        dataset_path=artifact_root / builder.DATASET_FILENAME,
        release_id=release_id,
    )
    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root)
    )

    filename = "us_snap_caseload_composition_holdout.json"
    holdout_path = release_dir / filename
    holdout = json.loads(holdout_path.read_text())
    assert holdout["status"] == ("available" if scoring_available else "unavailable")
    assert holdout["release_id"] == release_id
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert manifest["artifacts"]["us_snap_caseload_composition_holdout"] == {
        "kind": "diagnostics",
        "path": filename,
        "repo_id": builder.REPO_ID,
        "revision": release_id,
        "sha256": hashlib.sha256(holdout_path.read_bytes()).hexdigest(),
    }
    assert filename in _declared_artifacts_in_build_directory(release_dir)
    failures: list[str] = []
    _check_release_manifest(manifest, release_id, failures)
    _check_local_artifact_hashes(release_dir, manifest, failures)
    assert failures == []


def _write_scf_education_debt_fits(builder, monkeypatch, release_dir, filenames):
    monkeypatch.setattr(
        builder,
        "us_scf_education_debt_fit_table",
        lambda frame: {"households": {"share_with_federal_education_debt": 0.2}},
    )
    for filename in filenames:
        builder._write_us_scf_education_debt_fit(
            release_dir / filename, object(), weights="calibrated_household_weights"
        )


def _declared_artifacts_in_build_directory(release_dir: Path) -> set[str]:
    """The files a build's release manifest declares that are in the build's
    own directory, from which build-folder publication reads them."""
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    return {
        entry["path"]
        for entry in manifest["artifacts"].values()
        if (release_dir / entry["path"]).is_file()
    }


def _declared_artifacts_outside_build_directory(release_dir: Path) -> set[str]:
    """The files a build's release manifest declares that are not in the
    build's own directory, which build-folder publication reads from the
    artifact root."""
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    return {
        entry["path"]
        for entry in manifest["artifacts"].values()
        if not (release_dir / entry["path"]).is_file()
    }


SCF_EDUCATION_DEBT_FIT_ARTIFACT_PATHS = {
    "us_scf_education_debt_fit": "us_scf_education_debt_fit.json",
    "us_scf_education_debt_calibrated_fit": "us_scf_education_debt_calibrated_fit.json",
}


@pytest.mark.parametrize("flag", (True, False), ids=("flag", "no_flag"))
def test_build_manifests_lists_scf_education_debt_fits_only_with_the_flag(
    monkeypatch, tmp_path, flag
) -> None:
    """microcosm#1074: a --scf-education-debt build's two fit tables are
    diagnostics artifacts of its release, so the publisher publishes them into
    the build's folder, releases/<release>/<build>/. A build without the flag
    lists neither, even beside stray copies in its release directory."""
    from microcosm.data.contract import (
        _check_local_artifact_hashes,
        _check_release_manifest,
    )

    builder = _load_builder_module()
    assert builder.US_SCF_EDUCATION_DEBT_FIT_ARTIFACTS == (
        SCF_EDUCATION_DEBT_FIT_ARTIFACT_PATHS
    )
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}
    )
    filenames = set(SCF_EDUCATION_DEBT_FIT_ARTIFACT_PATHS.values())
    _write_scf_education_debt_fits(builder, monkeypatch, release_dir, filenames)
    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
        scf_education_debt=flag,
    )

    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    listed = {
        key: entry
        for key, entry in manifest["artifacts"].items()
        if entry["path"] in filenames
    }
    published = set(_declared_artifacts_in_build_directory(release_dir))
    assert not filenames & set(_declared_artifacts_outside_build_directory(release_dir))
    if not flag:
        assert listed == {}
        assert not filenames & published
        return
    assert listed == {
        key: {
            "kind": "diagnostics",
            "path": filename,
            "repo_id": builder.REPO_ID,
            "revision": release_id,
            "sha256": hashlib.sha256((release_dir / filename).read_bytes()).hexdigest(),
        }
        for key, filename in SCF_EDUCATION_DEBT_FIT_ARTIFACT_PATHS.items()
    }
    assert filenames <= published
    failures: list[str] = []
    _check_release_manifest(manifest, release_id, failures)
    _check_local_artifact_hashes(release_dir, manifest, failures)
    assert failures == []


def test_build_folder_publisher_publishes_scf_education_debt_fits(
    monkeypatch, tmp_path
) -> None:
    """microcosm#1074: a --scf-education-debt build of the national release
    keeps both fit tables through its last step, which rewrites the release
    directory into the build-folder layout: each is still a diagnostics
    artifact, with its key as its role and no revision. The publisher's
    preflight then reads both from the release directory, and the request it
    hands the emitter carries each with that role and its checksum, so both
    land in the build's folder, releases/<release>/<build>/."""
    from microcosm.build import release_publication
    from microcosm.data import release as release_module
    from microcosm.data.contract import (
        US_NATIONAL_RELEASE_ID,
        _check_local_artifact_hashes,
        _check_release_manifest,
    )

    builder = _load_builder_module()
    build, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}, release=US_NATIONAL_RELEASE_ID
    )
    monkeypatch.setattr(
        builder,
        "us_scf_education_debt_fit_table",
        lambda frame: {"households": {"share_with_federal_education_debt": 0.2}},
    )
    # The two tables differ, as _main's do, so a swap shows in the checksums.
    for filename, weights in (
        (
            builder.US_SCF_EDUCATION_DEBT_FIT_FILENAME,
            "pre_calibration_household_weights",
        ),
        (
            builder.US_SCF_EDUCATION_DEBT_CALIBRATED_FIT_FILENAME,
            "calibrated_household_weights",
        ),
    ):
        builder._write_us_scf_education_debt_fit(
            release_dir / filename, object(), weights=weights
        )
    sha256 = {
        filename: hashlib.sha256((release_dir / filename).read_bytes()).hexdigest()
        for filename in SCF_EDUCATION_DEBT_FIT_ARTIFACT_PATHS.values()
    }
    assert len(set(sha256.values())) == 2
    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, build, release_dir, artifact_root),
        scf_education_debt=True,
    )
    _, validated = _finish_with_recorded_contract(
        builder, monkeypatch, release_dir, build=build, artifact_root=artifact_root
    )
    assert validated == []

    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert (manifest["release"], manifest["build"]) == (US_NATIONAL_RELEASE_ID, build)
    assert {
        key: manifest["artifacts"].get(key)
        for key in SCF_EDUCATION_DEBT_FIT_ARTIFACT_PATHS
    } == {
        key: {
            "kind": "diagnostics",
            "path": filename,
            "repo_id": builder.REPO_ID,
            "sha256": sha256[filename],
            "role": key,
        }
        for key, filename in SCF_EDUCATION_DEBT_FIT_ARTIFACT_PATHS.items()
    }
    failures: list[str] = []
    _check_release_manifest(manifest, US_NATIONAL_RELEASE_ID, failures)
    _check_local_artifact_hashes(release_dir, manifest, failures)
    assert failures == []

    # The preflight's release contract also reads evidence a full run writes
    # and this fixture lacks, so it is recorded here; the checks above are
    # the contract's checks of the manifest and its hashes.
    contracts: list[tuple[Path, Path | None]] = []

    def certified(directory, *, artifact_root=None, **kwargs):
        contracts.append((Path(directory), artifact_root))
        return []

    monkeypatch.setattr(release_module, "validate_release_dir", certified)
    prepared = release_module.prepare_build_folder_release(
        release_dir, artifact_root=artifact_root, repository=builder.REPO_ID
    )
    assert contracts == [(release_dir, artifact_root)]
    request = release_publication.publication_request(prepared, make_current=False)
    assert (request.release, request.build) == (US_NATIONAL_RELEASE_ID, build)
    published = {
        item.name: (item.role, item.local_path, item.sha256) for item in request.files
    }
    assert {
        filename: published.get(filename)
        for filename in SCF_EDUCATION_DEBT_FIT_ARTIFACT_PATHS.values()
    } == {
        filename: (key, release_dir / filename, sha256[filename])
        for key, filename in SCF_EDUCATION_DEBT_FIT_ARTIFACT_PATHS.items()
    }


def test_build_manifests_refuses_a_scf_education_debt_build_missing_a_fit(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}
    )
    _write_scf_education_debt_fits(
        builder, monkeypatch, release_dir, [builder.US_SCF_EDUCATION_DEBT_FIT_FILENAME]
    )
    with pytest.raises(RuntimeError, match="us_scf_education_debt_calibrated_fit"):
        builder._build_manifests(
            **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
            scf_education_debt=True,
        )
    assert not (release_dir / "build_manifest.json").exists()
    assert not (release_dir / "release_manifest.json").exists()


def test_main_writes_scf_education_debt_fits_where_its_manifest_lists_them() -> None:
    """_main writes the pre-calibration fit into the release directory (the
    calibrated one is pinned above) and lists both only under the flag."""
    import ast
    import inspect

    builder = _load_builder_module()
    tree = ast.parse(inspect.getsource(builder._main))

    def keywords(function: str) -> dict[str, str]:
        (call,) = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == function
        ]
        return {kw.arg: ast.unparse(kw.value) for kw in call.keywords}

    assert keywords("_with_scf_education_debt_stage")["fit_path"] == (
        "release_dir / US_SCF_EDUCATION_DEBT_FIT_FILENAME if dry_run is None else None"
    )
    # Certification reads the flag from the build record's settings.
    assert "scf_education_debt" in builder.US_BUILD_RECORD_SETTINGS
    assert ast.unparse(
        next(
            kw.value
            for kw in _manifest_call(builder).keywords
            if kw.arg == "scf_education_debt"
        )
    ) == ("args.scf_education_debt")


@pytest.mark.parametrize("flag", (True, False), ids=("flag", "no_flag"))
def test_build_manifests_lists_the_attainment_receipt_only_with_the_flag(
    monkeypatch, tmp_path, flag
) -> None:
    """Review of #1356: a --cps-educational-attainment build's stage receipt
    is a diagnostics artifact its manifests bind by hash, as the SCF stage's
    fit tables are. A build without the flag lists none, even beside a stray
    copy."""
    from microcosm.data.contract import (
        _check_local_artifact_hashes,
        _check_release_manifest,
    )

    builder = _load_builder_module()
    assert builder.US_CPS_EDUCATIONAL_ATTAINMENT_ARTIFACTS == {
        "us_cps_educational_attainment": "us_cps_educational_attainment.json"
    }
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}
    )
    receipt = release_dir / builder.US_CPS_EDUCATIONAL_ATTAINMENT_RECEIPT_FILENAME
    receipt.write_text('{"schema_version": 1}\n')
    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
        cps_educational_attainment=flag,
    )

    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    listed = {
        key: entry
        for key, entry in manifest["artifacts"].items()
        if entry["path"] == receipt.name
    }
    if not flag:
        assert listed == {}
        return
    assert listed == {
        "us_cps_educational_attainment": {
            "kind": "diagnostics",
            "path": receipt.name,
            "repo_id": builder.REPO_ID,
            "revision": release_id,
            "sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
        }
    }
    failures: list[str] = []
    _check_release_manifest(manifest, release_id, failures)
    _check_local_artifact_hashes(release_dir, manifest, failures)
    assert failures == []


def test_build_manifests_refuses_an_attainment_build_missing_its_receipt(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}
    )
    with pytest.raises(RuntimeError, match="us_cps_educational_attainment.json"):
        builder._build_manifests(
            **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
            cps_educational_attainment=True,
        )
    assert not (release_dir / "build_manifest.json").exists()
    assert not (release_dir / "release_manifest.json").exists()


def test_the_build_records_the_attainment_setting_and_pins_its_receipt(
    tmp_path,
) -> None:
    """Certification reads the flag from the record's settings, and the record
    pins the receipt _main writes into the build's directory."""
    import ast
    import inspect

    builder = _load_builder_module()
    assert "cps_educational_attainment" in builder.US_BUILD_RECORD_SETTINGS
    tree = ast.parse(inspect.getsource(builder._main))
    (stage,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", "")
        == "_cps_educational_attainment_stage_if_requested"
    ]
    assert {kw.arg: ast.unparse(kw.value) for kw in stage.keywords}["receipt_path"] == (
        "release_dir / US_CPS_EDUCATIONAL_ATTAINMENT_RECEIPT_FILENAME "
        "if dry_run is None else None"
    )
    assert ast.unparse(
        next(
            kw.value
            for kw in _manifest_call(builder).keywords
            if kw.arg == "cps_educational_attainment"
        )
    ) == ("args.cps_educational_attainment")
    release_dir = tmp_path / "build"
    reads = {
        flag: builder._us_build_files_certification_reads(
            release_dir, scf_education_debt=False, cps_educational_attainment=flag
        )
        for flag in (True, False)
    }
    assert reads[True]["us_cps_educational_attainment"] == (
        release_dir / "us_cps_educational_attainment.json"
    )
    assert "us_cps_educational_attainment" not in reads[False]
    assert set(reads[True]) - set(reads[False]) == {"us_cps_educational_attainment"}


@pytest.mark.parametrize("readable", (True, False), ids=("available", "unavailable"))
def test_build_manifests_selects_population_structure_holdout_for_publication(
    monkeypatch, tmp_path, readable
) -> None:
    """The population-structure holdout reads the written H5 without an
    engine; an unreadable file reports unavailable and never refuses."""
    from microcosm.build.us_runtime.population_structure_holdout import (
        SOCIAL_SECURITY_COMPONENTS,
    )
    from microcosm.data.contract import (
        _check_local_artifact_hashes,
        _check_release_manifest,
    )

    builder = _load_builder_module()
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}
    )
    dataset_path = tmp_path / "written" / builder.DATASET_FILENAME
    dataset_path.parent.mkdir()
    if readable:
        person = pd.DataFrame(
            {
                "person_household_id": [1, 1, 2],
                "person_marital_unit_id": [10, 10, 20],
                "age": [70.0, 68.0, 80.0],
                "is_female": [False, True, True],
                "A_MARITL": [1, 1, 4],
                **{name: [0.0, 0.0, 0.0] for name in SOCIAL_SECURITY_COMPONENTS},
            }
        )
        person["social_security_retirement"] = [20_000.0, 0.0, 0.0]
        person["social_security_survivors"] = [0.0, 0.0, 15_000.0]
        with pd.HDFStore(dataset_path, "w") as store:
            store["person"] = person
            store["household"] = pd.DataFrame(
                {"household_id": [1, 2], "household_weight": [2.0, 3.0]}
            )
    else:
        dataset_path.write_bytes(b"not an h5")
    builder._write_population_structure_holdout(
        release_dir=release_dir, dataset_path=dataset_path, release_id=release_id
    )
    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root)
    )

    filename = "us_population_structure_holdout.json"
    holdout_path = release_dir / filename
    holdout = json.loads(holdout_path.read_text())
    assert holdout["status"] == ("available" if readable else "unavailable")
    assert holdout["release_id"] == release_id
    assert holdout["enforced"] is False
    assert holdout["used_for_calibration"] is False
    if readable:
        assert holdout["living_alone_65_plus"]["share"] == pytest.approx(3 / 7)
        structure = holdout["social_security_component_structure"]
        assert structure["records_with_multiple_components"] == 0
    manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert manifest["artifacts"]["us_population_structure_holdout"] == {
        "kind": "diagnostics",
        "path": filename,
        "repo_id": builder.REPO_ID,
        "revision": release_id,
        "sha256": hashlib.sha256(holdout_path.read_bytes()).hexdigest(),
    }
    assert filename in _declared_artifacts_in_build_directory(release_dir)
    failures: list[str] = []
    _check_release_manifest(manifest, release_id, failures)
    _check_local_artifact_hashes(release_dir, manifest, failures)
    assert failures == []


def test_population_structure_holdout_records_an_unwritable_measurement(
    monkeypatch, tmp_path
) -> None:
    """A measurement strict JSON cannot hold becomes an unavailable report,
    never a release refusal."""
    builder = _load_builder_module()

    def overflowing(dataset_path, **kwargs):
        return {"status": "available", "weighted_people_65_plus": float("inf")}

    monkeypatch.setattr(builder, "population_structure_holdout_from_h5", overflowing)
    builder._write_population_structure_holdout(
        release_dir=tmp_path, dataset_path=tmp_path / "release.h5", release_id="r1"
    )
    payload = json.loads(
        (tmp_path / "us_population_structure_holdout.json").read_text()
    )
    assert payload["status"] == "unavailable"
    assert payload["release_id"] == "r1"
    assert payload["error"].startswith("ValueError: Out of range float values")


def test_build_manifests_binds_gate_evidence_and_the_qrf_tail_register(
    monkeypatch, tmp_path
) -> None:
    """Route A remediation PR-3: a certified waiver must ship with the
    release. The gate verdicts become release artifacts, and both manifests
    record the register the tail gate evaluated, the export-mass reference,
    the solve's thread geometry, the exclusion receipt and the stored-input
    verdict (microcosm#1034) for the H5 they pin."""
    from microcosm.data.contract import (
        _check_build_manifest,
        _check_local_artifact_hashes,
        _check_release_manifest,
        _check_us_stored_input_evidence,
        stored_input_evidence_manifest_block,
    )

    builder = _load_builder_module()
    receipt = {
        "reviewed_exclusion": ["irs_soi.ty2023.fixture_row"],
        "vintage_bypass_allowlist": ["irs_soi.ty2020.fixture_row"],
    }
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder,
        monkeypatch,
        tmp_path,
        coverage={builder.US_FISCAL_TARGET_EXCLUSION_RECEIPT_KEY: receipt},
    )
    register = _qrf_tail_register(
        tmp_path, {"non_sch_d_capital_gains": "donor-ceiling tail, tracked #481"}
    )
    failures: list[str] = []
    assert (
        _record_qrf_tail(
            builder,
            release_dir,
            _qrf_export_frame(builder, _qrf_build_m_values()),
            register=register,
            allow=False,
            failures=failures,
        )[0]
        == []
    )
    assert failures == []
    for filename in (
        "esi_premiums.json",
        "input_coverage.json",
        "input_mass_parity.json",
    ):
        (release_dir / filename).write_text('{"schema_version": 1, "enforced": true}')
    (release_dir / "reform_coverage_smoke.json").write_text(
        '{"schema_version": 1, "enforced": true}'
    )
    stored_inputs_payload = builder._record_stored_inputs_gate_evidence(
        release_dir,
        failures=[],
        details=STORED_INPUT_GATE_DETAILS,
        telemetry=builder._TerminalBatchProgress(None, []),
    )
    reference = {
        "path": "/runtime/forensics/populace_us_2024.h5",
        "sha256": "c" * 64,
        "reference_name": "populace_us_2024.h5",
    }
    runtime = builder._calibration_runtime()
    # The register the gate evaluated, then an operator edit during the hours
    # before the manifest write: the manifests must still bind the evaluated
    # bytes and entries, never the file as it stands at manifest time.
    evaluated_register_sha256 = hashlib.sha256(register.read_bytes()).hexdigest()
    register.write_text(json.dumps({"estate_income": "edited after the gate ran"}))

    builder._build_manifests(
        export_input_mass_reference=reference,
        calibration_runtime=runtime,
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
    )

    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    for key, filename in builder.US_RELEASE_GATE_EVIDENCE_FILES.items():
        assert release_manifest["artifacts"][key] == {
            "kind": "diagnostics",
            "path": filename,
            "repo_id": builder.REPO_ID,
            "revision": release_id,
            "sha256": hashlib.sha256((release_dir / filename).read_bytes()).hexdigest(),
        }
    coverage_bytes = (release_dir / "us_source_coverage.json").read_bytes()
    tail_surface = json.loads(
        (release_dir / "qrf_tail_concentration.json").read_text()
    )["surface"]
    assert tail_surface["reviewed_exclusions_sha256"] == evaluated_register_sha256
    assert (
        evaluated_register_sha256 != hashlib.sha256(register.read_bytes()).hexdigest()
    )
    expected = {
        "gate_evidence": dict.fromkeys(builder.US_RELEASE_GATE_EVIDENCE_FILES, "bound"),
        "qrf_tail_register": {
            "path": str(register),
            "sha256": evaluated_register_sha256,
            "entries": {"non_sch_d_capital_gains": "donor-ceiling tail, tracked #481"},
            "mismatch": {"stale": [], "unused": []},
            "enforced": True,
        },
        "export_input_mass_reference": reference,
        "calibration_runtime": runtime,
        "fiscal_target_exclusion_receipt": {
            "artifact": "us_source_coverage",
            "path": "us_source_coverage.json",
            "sha256": hashlib.sha256(coverage_bytes).hexdigest(),
            "key": builder.US_FISCAL_TARGET_EXCLUSION_RECEIPT_KEY,
            "present": True,
            "receipt_sha256": hashlib.sha256(
                json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        },
        "stored_inputs": stored_input_evidence_manifest_block(
            stored_inputs_payload,
            dataset_sha256=hashlib.sha256(b"h5").hexdigest(),
        ),
    }
    for key, block in expected.items():
        assert build_manifest[key] == block
        assert release_manifest["build"][key] == block

    # The publisher contract accepts the manifests and uploads the evidence.
    contract_failures: list[str] = []
    _check_build_manifest(build_manifest, release_id, contract_failures)
    _check_release_manifest(release_manifest, release_id, contract_failures)
    _check_local_artifact_hashes(release_dir, release_manifest, contract_failures)
    _check_us_stored_input_evidence(
        release_dir,
        build_manifest=build_manifest,
        release_manifest=release_manifest,
        failures=contract_failures,
        evidence_tier=False,
    )
    assert contract_failures == []
    assert set(builder.US_RELEASE_GATE_EVIDENCE_FILES.values()) <= set(
        _declared_artifacts_in_build_directory(release_dir)
    )
    # ...and its local hash check covers each file: an edited verdict fails.
    for key, filename in builder.US_RELEASE_GATE_EVIDENCE_FILES.items():
        original = (release_dir / filename).read_bytes()
        (release_dir / filename).write_bytes(original + b"\n")
        contract_failures = []
        _check_local_artifact_hashes(release_dir, release_manifest, contract_failures)
        assert len(contract_failures) == 1
        assert f"artifact {key!r} declares sha256" in contract_failures[0]
        (release_dir / filename).write_bytes(original)


def test_build_manifests_records_a_blanket_waiver_without_register_and_absent_receipt(
    monkeypatch, tmp_path
) -> None:
    """A --allow-qrf-tail-concentration run on concentrated values, with no
    register: the block still says so (null path and sha256, no entries) and
    records that the tail gate was not enforced, and a coverage file without
    the PR-1 receipt is referenced as absent rather than silently omitted."""
    builder = _load_builder_module()
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}
    )
    failures: list[str] = []
    _record_qrf_tail(
        builder,
        release_dir,
        _qrf_export_frame(builder, _qrf_build_m_values()),
        register=None,
        allow=True,
        failures=failures,
    )
    assert failures == []

    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root)
    )

    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    build = release_manifest["build"]
    assert build["qrf_tail_register"] == {
        "path": None,
        "sha256": None,
        "entries": {},
        "mismatch": {"stale": [], "unused": []},
        "enforced": False,
    }
    assert build["fiscal_target_exclusion_receipt"]["present"] is False
    assert build["fiscal_target_exclusion_receipt"]["receipt_sha256"] is None
    # A verdict that was not written is named, never silently missing.
    assert build["gate_evidence"] == {
        "esi_premiums": "not_evaluated",
        "input_coverage": "not_evaluated",
        "input_mass_parity": "not_evaluated",
        "qrf_tail_concentration": "bound",
        "reform_coverage_smoke": "not_evaluated",
        "stored_inputs": "not_evaluated",
    }
    # No stored-input verdict was written, so the manifests carry no block,
    # and the publisher would refuse the release for it (microcosm#1034).
    assert "stored_inputs" not in build
    # Only the verdict this run wrote is an artifact; direct callers that
    # pass no reference or runtime get no such block.
    evidence_keys = set(builder.US_RELEASE_GATE_EVIDENCE_FILES)
    assert evidence_keys & set(release_manifest["artifacts"]) == {
        "qrf_tail_concentration"
    }
    assert "export_input_mass_reference" not in build
    assert "calibration_runtime" not in build


def test_build_manifests_without_gate_evidence_binds_none() -> None:
    builder = _load_builder_module()
    assert builder._qrf_tail_register_manifest_block(Path("/nonexistent")) is None
    assert (
        builder._stored_inputs_manifest_block(
            Path("/nonexistent"), dataset_sha256="d" * 64
        )
        is None
    )
    assert builder._gate_evidence_artifacts(Path("/nonexistent"), revision="r") == {}


def test_gate_evidence_status_names_skipped_and_unevaluated_gates() -> None:
    """A skipped smoke and a gate that crashed under earlier failures both
    leave no verdict; the status block tells them apart. A gate cannot be
    both skipped and bound, and only the registered gates can be skipped."""
    builder = _load_builder_module()
    bound = {"input_coverage": {}, "input_mass_parity": {}}

    assert builder._gate_evidence_status(
        bound, skipped_gates=("reform_coverage_smoke",)
    ) == {
        "esi_premiums": "not_evaluated",
        "input_coverage": "bound",
        "input_mass_parity": "bound",
        "qrf_tail_concentration": "not_evaluated",
        "reform_coverage_smoke": "skipped",
        "stored_inputs": "not_evaluated",
    }
    with pytest.raises(ValueError, match=r"skipped have a verdict.*input_coverage"):
        builder._gate_evidence_status(bound, skipped_gates=("input_coverage",))
    with pytest.raises(ValueError, match=r"Unknown skipped release gates"):
        builder._gate_evidence_status(bound, skipped_gates=("reform_validation",))


def test_release_calibration_diagnostics_record_calibration_runtime(
    monkeypatch, tmp_path
) -> None:
    """Route A PR-3: the diagnostics file is written before the batched
    pre-export raise, so it is where a gate-failed run keeps the solve's
    thread geometry. Direct callers that pass none get no block."""
    builder = _load_builder_module()
    builds: list[dict] = []
    monkeypatch.setattr(
        builder,
        "write_calibration_diagnostics",
        lambda result, path, *, target_registry, build, target_surface: builds.append(
            build
        ),
    )
    gate = SimpleNamespace(passed=True, failures=(), details={})
    kwargs = dict(
        result=SimpleNamespace(),
        target_surface={"sha256": "b" * 64, "n_targets": 1},
        release_dir=tmp_path,
        registry=TargetRegistry((), country="us"),
        base_dataset_sha256="base-sha",
        compilation={"dropped_target_names": []},
        target_profile_gate=gate,
        health_input_gate=None,
        base_population_gate=None,
        support_value_repairs={},
        audit_export_targets=False,
        gate_failures=["QRF tail concentration failed: fixture"],
    )
    runtime = {"torch": "2.12.0", "torch_num_threads": 16, "omp_num_threads": "16"}

    builder._write_release_calibration_diagnostics(
        calibration_runtime=runtime, **kwargs
    )
    builder._write_release_calibration_diagnostics(**kwargs)

    assert builds[0]["calibration_runtime"] == runtime
    assert builds[0]["release_gates"]["passed"] is False
    assert "calibration_runtime" not in builds[1]


def _asset_blend_gate_record(builder):
    audit = {
        "schema_version": 1,
        "seed": np.int64(0),
        "time_period": 2024,
        "scf_probability": 0.5,
        "household_count": np.int64(3),
        "scf_household_count": 2,
        "sipp_household_count": 1,
        "scf_household_share": np.float64(2 / 3),
        "scf_selected_bank_median": float("nan"),
        "sipp_selected_bank_median": np.float64(1_200.0),
    }
    gate = builder.GateResult(
        name="scf_wealth_signal",
        passed=True,
        details={
            "financial_asset_blend": audit,
            "bank_account_assets_nonzero_share": np.float64(0.42),
            "net_worth_nonzero_share_band": (0.7, 0.99),
            "missing": None,
            "is_blended": np.bool_(True),
        },
    )
    return builder._scf_wealth_gate_record(gate, [3, 1, 2])


def test_asset_blend_gate_record_is_strict_json_and_pins_the_id_set() -> None:
    """microcosm#1216: the blend audit lives in DataFrame.attrs and the H5
    writer drops it. The record keeps it, scoped to the blend-stage frame,
    with the household id set the seeded draw depends on, and survives the
    strict diagnostics schema."""
    from pydantic import JsonValue, TypeAdapter

    builder = _load_builder_module()
    record = _asset_blend_gate_record(builder)

    TypeAdapter(dict[str, JsonValue]).validate_python(record, strict=True)
    json.dumps(record, allow_nan=False)
    assert record["passed"] is True
    assert record["failures"] == []
    assert record["scope"] == "blend_stage_frame"
    ids = np.array([1, 2, 3], dtype="<i8")
    assert record["blend_household_ids"] == {
        "count": 3,
        "sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
        "encoding": "sorted unique household_id, little-endian int64",
    }
    blend = record["details"]["financial_asset_blend"]
    assert blend["seed"] == 0 and type(blend["seed"]) is int
    assert blend["scf_household_count"] + blend["sipp_household_count"] == 3
    assert blend["scf_selected_bank_median"] is None
    assert blend["sipp_selected_bank_median"] == 1_200.0
    assert type(blend["scf_household_share"]) is float
    assert record["details"]["is_blended"] is True
    assert record["details"]["net_worth_nonzero_share_band"] == [0.7, 0.99]
    # Order and repeats do not change the pinned id set.
    shuffled = builder._scf_wealth_gate_record(
        builder.GateResult(name="scf_wealth_signal", passed=True, details={}),
        np.array([2, 1, 3, 1]),
    )
    assert shuffled["blend_household_ids"] == record["blend_household_ids"]

    def blend_ids(household_ids):
        return builder._scf_wealth_gate_record(
            builder.GateResult(name="scf_wealth_signal", passed=True, details={}),
            household_ids,
        )["blend_household_ids"]

    # Fractional ids keep their values: distinct sets never share a digest.
    fractional = blend_ids([1.2, 1.1])
    assert fractional == {
        "count": 2,
        "sha256": hashlib.sha256(
            np.array([1.1, 1.2], dtype="<f8").tobytes()
        ).hexdigest(),
        "encoding": "sorted unique household_id, little-endian float64",
    }
    subset = blend_ids([1.2])
    assert subset["count"] == 1
    assert subset["sha256"] != fractional["sha256"]
    # Integral floats record as int64, down to the int64 floor.
    assert blend_ids([3.0, 1.0, 2.0]) == record["blend_household_ids"]
    assert blend_ids([float(-(2**63))]) == blend_ids([-(2**63)])
    assert blend_ids([-(2**63)])["encoding"].endswith("int64")
    assert blend_ids(np.array([5, 3], dtype=np.uint64)) == blend_ids([3, 5])
    assert blend_ids([]) == {
        "count": 0,
        "sha256": hashlib.sha256(b"").hexdigest(),
        "encoding": "sorted unique household_id, little-endian int64",
    }
    # No encoding holds these without collisions, so they are refused.
    with pytest.raises(TypeError):
        blend_ids([True, False])
    with pytest.raises(TypeError):
        blend_ids([1 + 1j])
    with pytest.raises(ValueError):
        blend_ids(np.array([2**63 + 5], dtype=np.uint64))


def test_release_calibration_diagnostics_record_the_asset_blend_audit(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    builds: list[dict] = []
    monkeypatch.setattr(
        builder,
        "write_calibration_diagnostics",
        lambda result, path, *, target_registry, build, target_surface: builds.append(
            build
        ),
    )
    gate = SimpleNamespace(passed=True, failures=(), details={})
    kwargs = dict(
        result=SimpleNamespace(),
        target_surface={"sha256": "b" * 64, "n_targets": 1},
        release_dir=tmp_path,
        registry=TargetRegistry((), country="us"),
        base_dataset_sha256="base-sha",
        compilation={"dropped_target_names": []},
        target_profile_gate=gate,
        health_input_gate=None,
        base_population_gate=None,
        support_value_repairs={},
        audit_export_targets=False,
        gate_failures=[],
    )
    record = _asset_blend_gate_record(builder)

    builder._write_release_calibration_diagnostics(scf_wealth_signal=record, **kwargs)
    builder._write_release_calibration_diagnostics(**kwargs)

    assert builds[0]["scf_wealth_signal"] == record
    assert builds[1]["scf_wealth_signal"] is None


def test_build_manifest_gates_carry_the_asset_blend_audit(
    monkeypatch, tmp_path
) -> None:
    """The manifest is written for every release, so the audit cannot be lost
    the way a failed diagnostics write would lose it."""
    from microcosm.data.contract import _check_build_manifest

    builder = _load_builder_module()
    release_id, release_dir, artifact_root = _gate_evidence_release_dir(
        builder, monkeypatch, tmp_path, coverage={}
    )
    record = _asset_blend_gate_record(builder)
    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
        scf_wealth_signal=record,
    )
    manifest = json.loads((release_dir / "build_manifest.json").read_text())
    assert manifest["gates"]["scf_wealth_signal"] == record
    failures: list[str] = []
    _check_build_manifest(manifest, release_id, failures)
    assert failures == []


def test_gate_evidence_files_are_the_files_their_gates_write() -> None:
    """Structural pin: every bound file name is the literal a gate writes,
    and _main() clears them all before the first gate writes, so a rename
    or a reordering cannot silently drop a verdict or bind a stale one."""
    import ast

    builder = _load_builder_module()
    source = Path(builder.__file__).read_text()
    for filename in builder.US_RELEASE_GATE_EVIDENCE_FILES.values():
        assert f'release_dir / "{filename}"' in source, filename
    tree = ast.parse(source)
    main_fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    )
    [clear_loop] = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.For)
        and ast.unparse(node.iter) == "US_RELEASE_GATE_EVIDENCE_FILES.values()"
    ]
    # Unconditional: a statement of _main itself (not under an if/try), whose
    # whole body is one unlink of every file, so no edit can narrow it to
    # some gates or some runs without failing here.
    assert clear_loop in main_fn.body
    assert [ast.unparse(statement) for statement in clear_loop.body] == [
        f"(release_dir / {ast.unparse(clear_loop.target)}).unlink(missing_ok=True)"
    ]
    assert not clear_loop.orelse
    first_gate = min(
        node.lineno
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id
        in {
            "us_release_input_coverage_gate",
            "_record_export_input_mass_gate",
            "_record_qrf_tail_concentration_gate",
            "us_reform_coverage_smoke_gate",
            "_record_stored_inputs_gate_evidence",
        }
    )
    assert clear_loop.lineno < first_gate
    [runtime_call] = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_calibration_runtime"
    ]
    solves = [
        node.lineno
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id
        in {"calibrate", "calibrate_l0_refit", "calibrate_exact_k_ladder"}
    ]
    assert len(solves) == 3
    assert runtime_call.lineno < min(solves)
    manifest_call = _manifest_call(builder)
    keywords = {
        keyword.arg: ast.unparse(keyword.value) for keyword in manifest_call.keywords
    }
    assert keywords["export_input_mass_reference"] == "export_input_mass_reference"
    assert keywords["calibration_runtime"] == "calibration_runtime"
    assert _recorded(builder, "export_input_mass_reference") == (
        "export_input_mass_reference"
    )
    assert _recorded(builder, "calibration_runtime") == "calibration_runtime"
    assert keywords["skipped_gates"] == (
        "('reform_coverage_smoke',) if args.skip_reform_coverage_smoke else ()"
    )
    [diagnostics_call] = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_write_release_calibration_diagnostics"
    ]
    assert {
        keyword.arg: ast.unparse(keyword.value) for keyword in diagnostics_call.keywords
    }["calibration_runtime"] == "calibration_runtime"


def test_fiscal_target_exclusion_receipt_writer_uses_the_manifest_key() -> None:
    """The manifests look the PR-1 receipt up under
    US_FISCAL_TARGET_EXCLUSION_RECEIPT_KEY. A writer keyed by its own string
    literal would drift silently on a rename: every manifest would then say
    present=false. So the coverage write must use the constant, and once the
    receipt compiler is in the tool, exactly one such write must exist."""
    import ast

    builder = _load_builder_module()
    # Certification writes the coverage payload (microcosm#1585 item 11, PR 4a).
    certify_fn = _builder_function(builder, "_certify_us_build")
    coverage_keys = [
        target.slice
        for node in ast.walk(certify_fn)
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Subscript)
        and isinstance(target.value, ast.Name)
        and target.value.id == "coverage"
    ]
    assert coverage_keys, "the source-coverage writes moved; re-anchor this pin"
    assert not [
        key
        for key in coverage_keys
        if isinstance(key, ast.Constant)
        and key.value == builder.US_FISCAL_TARGET_EXCLUSION_RECEIPT_KEY
    ], "write the receipt under US_FISCAL_TARGET_EXCLUSION_RECEIPT_KEY"
    receipt_writes = [
        key
        for key in coverage_keys
        if isinstance(key, ast.Name)
        and key.id == "US_FISCAL_TARGET_EXCLUSION_RECEIPT_KEY"
    ]
    if hasattr(builder, "us_fiscal_target_exclusion_receipt"):
        assert len(receipt_writes) == 1


def test_calibration_runtime_records_the_solve_thread_geometry(monkeypatch) -> None:
    import torch

    builder = _load_builder_module()
    monkeypatch.setenv("OMP_NUM_THREADS", "7")

    runtime = builder._calibration_runtime()

    assert runtime == {
        "torch": str(torch.__version__),
        "torch_num_threads": torch.get_num_threads(),
        "omp_num_threads": "7",
    }
    json.dumps(runtime, allow_nan=False)


def test_pool_owned_fiscal_transforms_are_guarded_for_prepared_pool_input() -> None:
    """The pool is post-agreement input, so its owned producers run only legacy."""
    import ast

    from microcosm.build.us_runtime.multispine_pool import POOL_OPERATOR_CONTRACTS

    builder = _load_builder_module()
    tree = ast.parse(Path(builder.__file__).read_text())
    main_fn = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    )

    def call_name(call: ast.Call) -> str | None:
        return getattr(call.func, "id", None) or getattr(call.func, "attr", None)

    all_calls = {
        name
        for call in ast.walk(main_fn)
        if isinstance(call, ast.Call)
        if (name := call_name(call)) is not None
    }
    pool_owned_call_sites = {
        (name, call.lineno)
        for call in ast.walk(main_fn)
        if isinstance(call, ast.Call)
        if (name := call_name(call)) in POOL_OPERATOR_CONTRACTS
    }
    guarded_calls: set[str] = set()
    guarded_call_sites: set[tuple[str, int]] = set()
    for node in ast.walk(main_fn):
        if (
            not isinstance(node, ast.If)
            or ast.unparse(node.test) != "pool_frame is None"
        ):
            continue
        guarded_calls.update(
            name
            for statement in node.body
            for call in ast.walk(statement)
            if isinstance(call, ast.Call)
            if (name := call_name(call)) is not None
        )
        guarded_call_sites.update(
            (name, call.lineno)
            for statement in node.body
            for call in ast.walk(statement)
            if isinstance(call, ast.Call)
            if (name := call_name(call)) in POOL_OPERATOR_CONTRACTS
        )

    pool_owned_fiscal_calls = set(POOL_OPERATOR_CONTRACTS) & all_calls
    assert pool_owned_fiscal_calls
    assert pool_owned_fiscal_calls <= guarded_calls
    assert pool_owned_call_sites == guarded_call_sites
    assert {
        "with_us_weeks_unemployed",
        "with_us_qbi_input_reconciliation",
        "with_us_childcare_inputs",
        "with_us_energy_subsidy_input",
        "with_us_retirement_contribution_inputs",
        "with_us_immigration_inputs",
        "with_us_take_up_inputs",
        "with_us_hours_worked_inputs",
        "with_us_relationship_inputs",
        "with_us_spm_independence_role",
        "with_us_medicare_take_up_input",
        "with_us_retirement_distribution_inputs",
        "with_us_eligibility_inputs",
        "with_us_education_inputs",
        "with_us_pregnancy_inputs",
        "with_us_wic_claim_input",
    } <= guarded_calls
    assert "_with_snap_state_take_up_outputs" in all_calls
    assert "_with_snap_state_take_up_outputs" not in guarded_calls


def test_exact_k_selection_batches_original_puf_tail_failure(monkeypatch) -> None:
    builder = _load_builder_module()
    marker = object()
    monkeypatch.setattr(
        builder,
        "_exact_k_original_support_frame",
        lambda frame, support: marker,
    )

    def fail_tail(frame, selected, *, require_present):
        assert frame is marker
        assert selected is marker
        assert require_present is True
        raise ValueError("fixture tail donor missing")

    monkeypatch.setattr(
        builder,
        "assert_puf_capital_gains_tail_survives_selection",
        fail_tail,
    )

    gate = builder._exact_k_puf_tail_support_gate(marker, np.asarray([0]))

    assert not gate.passed
    assert gate.failures == ("fixture tail donor missing",)
    assert gate.details["status"] == "failed"


def test_build_manifests_records_selection_source_provenance(
    monkeypatch, tmp_path
) -> None:
    # A frozen-support build records its selection provenance in both manifests
    # so the informed-L0 step is reproducible from main (microcosm#328).
    builder = _load_builder_module()
    release_id = "populace-us-2024-sel-20260706"
    release_dir = tmp_path / "release" / release_id
    release_dir.mkdir(parents=True)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / builder.DATASET_FILENAME).write_bytes(b"h5")
    (artifact_root / builder.CALIBRATION_FILENAME).write_bytes(b"npz")
    (release_dir / "calibration_diagnostics.json").write_text("{}")
    (release_dir / "us_source_coverage.json").write_text("{}")
    (release_dir / "us_ssi_take_up.json").write_text("{}")
    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.26.11",
            "policyengine-us": "1.752.2",
        },
    )
    monkeypatch.setattr(
        builder,
        "_git_output",
        lambda *args: "a" * 40 if args == ("rev-parse", "HEAD") else "",
    )
    monkeypatch.setattr(
        builder,
        "target_surface_payload",
        lambda result: {"sha256": "b" * 64, "n_targets": 1},
    )

    selection_source = {
        "mode": "frozen_support",
        "join_key": [
            "source_year",
            "source_household_id",
            "household_support_channel",
            "household_support_clone_index",
        ],
        "source": {
            "kind": "h5",
            "path": "certified.h5",
            "sha256": "c" * 64,
        },
        "n_source": 57_240,
        "n_base_candidates": 337_704,
        "n_selected": 57_240,
        "n_unmapped": 0,
        "n_ambiguous": 0,
    }

    builder._build_manifests(
        selection_source=selection_source,
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
    )

    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert build_manifest["calibration"]["selection_source"] == selection_source
    assert release_manifest["build"]["selection_source"] == selection_source
    assert build_manifest["calibration"]["selection_source"]["n_selected"] == 57_240
    assert build_manifest["calibration"]["selection_source"]["n_unmapped"] == 0


def test_build_manifests_selection_source_absent_by_default(
    monkeypatch, tmp_path
) -> None:
    # A build with no selection source records the disabled sentinel, not None.
    builder = _load_builder_module()
    release_id = "populace-us-2024-nosel-20260706"
    release_dir = tmp_path / "release" / release_id
    release_dir.mkdir(parents=True)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / builder.DATASET_FILENAME).write_bytes(b"h5")
    (artifact_root / builder.CALIBRATION_FILENAME).write_bytes(b"npz")
    (release_dir / "calibration_diagnostics.json").write_text("{}")
    (release_dir / "us_source_coverage.json").write_text("{}")
    (release_dir / "us_ssi_take_up.json").write_text("{}")
    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.26.11",
            "policyengine-us": "1.752.2",
        },
    )
    monkeypatch.setattr(
        builder,
        "_git_output",
        lambda *args: "a" * 40 if args == ("rev-parse", "HEAD") else "",
    )
    monkeypatch.setattr(
        builder,
        "target_surface_payload",
        lambda result: {"sha256": "b" * 64, "n_targets": 1},
    )

    builder._build_manifests(
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
    )

    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert build_manifest["calibration"]["selection_source"] == {"enabled": False}
    assert release_manifest["build"]["selection_source"] == {"enabled": False}


def test_build_manifests_uses_incumbent_aware_calibration_gate(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    release_id = "populace-us-2024-abcdef1-20260615"
    release_dir = tmp_path / "release" / release_id
    release_dir.mkdir(parents=True)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / builder.DATASET_FILENAME).write_bytes(b"h5")
    (artifact_root / builder.CALIBRATION_FILENAME).write_bytes(b"npz")
    (release_dir / "calibration_diagnostics.json").write_text("{}")
    (release_dir / "us_source_coverage.json").write_text("{}")
    (release_dir / "us_ssi_take_up.json").write_text("{}")

    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.26.11",
            "policyengine-us": "1.729.0",
        },
    )
    monkeypatch.setattr(
        builder,
        "_git_output",
        lambda *args: "a" * 40 if args == ("rev-parse", "HEAD") else "",
    )
    monkeypatch.setattr(
        builder,
        "target_surface_payload",
        lambda result: {"sha256": "b" * 64, "n_targets": 1},
    )

    name = f"irs_soi.ty2022.historic_table_2.us.all.ctc_amount@{builder.PERIOD}"
    target = 82_863_353_000.0
    diagnostics = list(_passing_critical_diagnostics(builder))
    index = next(
        i for i, diagnostic in enumerate(diagnostics) if diagnostic.name == name
    )
    diagnostics[index] = SimpleNamespace(
        name=name,
        target=target,
        initial_estimate=99_315_000_000.0,
        final_estimate=99_282_300_000.0,
        relative_error=(99_282_300_000.0 - target) / target,
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=tuple(diagnostics),
        initial_loss=2.0,
        final_loss=1.0,
        fraction_within_10pct=1.0,
    )

    class FakeRegistry:
        version = "registry-sha"
        specs = ()

        def __len__(self):
            return 1

    builder._build_manifests(
        release_id=release_id,
        release_dir=release_dir,
        artifact_root=artifact_root,
        result=result,
        target_surface={"sha256": "b" * 64, "n_targets": 1},
        registry=FakeRegistry(),
        dropped={"dropped_target_names": []},
        target_profile_gate=builder.GateResult(
            name="target_profile_coverage",
            passed=True,
            details={"requirements_checked": 1},
        ),
        incumbent_diagnostics={
            name: {
                "target": target,
                "final_estimate": 134_904_000_000.0,
            }
        },
    )

    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    assert build_manifest["gates"]["calibration"] == {
        "passed": True,
        "failures": [],
        "initial_loss": 2.0,
        "final_loss": 1.0,
        "fraction_within_10pct": 1.0,
    }


def test_export_frame_rejects_formula_owned_columns(monkeypatch, small_frame) -> None:
    builder = _load_builder_module()

    class FakeVariableMetadataIndex:
        def _engine_computed_columns(self, tables, *, period):
            assert period == builder.PERIOD
            assert "income" in tables["person"]
            return {"income"}

    monkeypatch.setattr(
        builder,
        "PolicyEngineUSVariableMetadataIndex",
        FakeVariableMetadataIndex,
    )

    with pytest.raises(ValueError, match="Formula-owned.*income"):
        builder._with_calibrated_weights(
            small_frame,
            np.array([1000.0, 2000.0]),
        )


def test_export_frame_rejects_generated_formula_owned_columns(
    monkeypatch,
    small_frame,
) -> None:
    builder = _load_builder_module()
    index = _installed_variable_metadata_index(builder)

    generated = ("AK", "ar_agi", "mi_surtax")
    for column in generated:
        small_frame.table("person")[column] = 0.0
    monkeypatch.setattr(builder, "_FORMULA_OWNED_GATE_ADAPTER", index)

    with pytest.raises(
        ValueError,
        match=r"Formula-owned.*AK.*ar_agi.*mi_surtax",
    ):
        builder._with_calibrated_weights(
            small_frame,
            np.array([1000.0, 2000.0]),
        )


def test_dataset_from_frame_rejects_formula_owned_columns_by_default(
    monkeypatch,
    small_frame,
) -> None:
    builder = _load_builder_module()

    def fake_assert_no_formula_owned_columns(frame):
        assert frame is small_frame
        raise ValueError("formula-owned guard fired")

    monkeypatch.setattr(
        builder,
        "_assert_no_formula_owned_columns",
        fake_assert_no_formula_owned_columns,
    )

    with pytest.raises(ValueError, match="formula-owned guard fired"):
        builder._dataset_from_frame(small_frame)


def test_export_frame_accepts_leaf_only_columns(monkeypatch, small_frame) -> None:
    builder = _load_builder_module()

    class FakeVariableMetadataIndex:
        def _engine_computed_columns(self, tables, *, period):
            assert period == builder.PERIOD
            assert "income" in tables["person"]
            return set()

    monkeypatch.setattr(
        builder,
        "PolicyEngineUSVariableMetadataIndex",
        FakeVariableMetadataIndex,
    )

    exported = builder._with_calibrated_weights(
        small_frame,
        np.array([1000.0, 2000.0]),
    )

    assert "income" in exported.table("person")
    assert exported.weights_for("household").kind == WeightKind.CALIBRATED


def test_l0_refit_export_subsets_clean_base_frame(monkeypatch, small_frame) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(builder, "_assert_no_formula_owned_columns", lambda frame: None)
    result = SimpleNamespace(
        selected_entity_ids=np.asarray([2], dtype="int64"),
        weight_entity="household",
        weights=np.asarray([3333.0]),
    )

    exported = builder._with_l0_refit_weights(small_frame, result)

    assert exported.table("household")["household_id"].to_list() == [2]
    assert exported.table("person")["person_id"].to_list() == [2, 3]
    np.testing.assert_allclose(
        exported.weights_for("household").values,
        np.asarray([3333.0]),
    )
    assert exported.weights_for("household").kind == WeightKind.CALIBRATED


def _one_household_export(builder, exported_values: list[float]):
    """A one-household target frame of weight 1 and its exported target.

    The target ``nation/cbo/individual_income_tax`` reads the stored target
    row ``individual_income_tax``, whose value is ``exported_values[0]`` when
    target compilation runs, so the export audit computes that value.
    """

    household = pd.DataFrame({"household_id": np.asarray([1], dtype=np.int64)})
    target_frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.asarray([1], dtype=np.int64),
                    "person_household_id": np.asarray([1], dtype=np.int64),
                }
            ),
            "household": household,
        },
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.asarray([1.0]), WeightKind.CALIBRATED)},
    )
    registry = TargetRegistry(
        (
            TargetSpec(
                name="nation/cbo/individual_income_tax",
                entity="household",
                measure="individual_income_tax",
                value=2_000_000_000_000.0,
                period=builder.PERIOD,
                source="fixture",
            ),
        ),
        country="us",
    )

    def materialize(frame, target_specs, **kwargs):
        rows = target_rows_from_household_columns(
            household.assign(
                individual_income_tax=np.asarray(exported_values[:1], dtype=float)
            ),
            ("individual_income_tax",),
        )
        return target_frame, rows, registry, {"dropped_target_names": []}

    return materialize


def test_post_export_sanity_checks_full_target_surface(monkeypatch, tmp_path) -> None:
    builder = _load_builder_module()
    exported_values = [2_000_000_000_000.0]
    monkeypatch.setattr(builder, "_load_frame", lambda path: f"loaded:{path}")
    monkeypatch.setattr(
        builder,
        "_materialize_target_frame_and_rows",
        _one_household_export(builder, exported_values),
    )

    result = SimpleNamespace(
        diagnostics=(
            SimpleNamespace(
                name=f"nation/cbo/individual_income_tax@{builder.PERIOD}",
                final_estimate=2_000_000_000_000.0,
            ),
        )
    )

    builder._assert_export_matches_calibration(tmp_path / "candidate.h5", result, ())

    exported_values[0] = 2_000_900_000_000.0
    builder._assert_export_matches_calibration(tmp_path / "candidate.h5", result, ())

    exported_values[0] = 1_990_000_000_000.0
    try:
        builder._assert_export_matches_calibration(
            tmp_path / "candidate.h5", result, ()
        )
    except RuntimeError as exc:
        assert "Post-export sanity failed" in str(exc)
        assert "nation/cbo/individual_income_tax@2024 exported value" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("Expected post-export sanity failure.")


def test_post_export_sanity_rejects_dropped_export_targets(
    monkeypatch, tmp_path
) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(builder, "_load_frame", lambda path: object())
    monkeypatch.setattr(
        builder,
        "_materialize_target_frame_and_rows",
        lambda frame, target_specs, **kwargs: (
            object(),
            object(),
            object(),
            {"dropped_target_names": ["missing"]},
        ),
    )

    try:
        builder._assert_export_matches_calibration(
            tmp_path / "candidate.h5", SimpleNamespace(diagnostics=()), ()
        )
    except RuntimeError as exc:
        assert "1 fiscal targets were not materialized after export" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("Expected dropped-target post-export sanity failure.")


def test_non_qualified_dividend_parity_exclusion_is_reviewed_and_scoped() -> None:
    """microcosm#2088: the Table 1.4 ordinary and qualified dividend rows pin
    non-qualified dividends near $201B, above the band around the reference's
    $101B. The entry names the table, its ruling and when to re-decide it, and
    the qualified column, which a target pins on its own, stays gated."""
    builder = _load_builder_module()
    register = builder.US_EXPORT_INPUT_MASS_REVIEWED_EXCLUSIONS
    reason = register["non_qualified_dividend_income"]
    assert "Table 1.4" in reason and "microcosm#2088" in reason
    assert "re-adjudicate" in reason
    assert "qualified_dividend_income" not in register


def test_table_1_4_partnership_loss_row_has_its_interim_bound() -> None:
    """The partnership net loss row is held to its interim bound (ruling of 15
    December 2026, microcosm#2088), and every other Table 1.4 dollar row to the
    blanket's 0.25. Fixed examples from the 5% sample of the build at d005d5cfe
    (-44.9%, and S corporation losses at -19.3%) and from the current
    release's level (-65.8%)."""
    builder = _load_builder_module()
    (interim,) = builder.US_SOI_TABLE_1_4_INTERIM_FIT_REQUIREMENTS
    (loss_row,) = interim.accepted_names
    other_row = "irs_soi.ty2023.table_1_4.all.s_corporation_net_loss_amount@2024"
    compilation = {
        "dropped_target_names": [],
        "gate_congressional_district_targets": False,
        "diagnostic_only_dropped_target_names": [],
    }

    def table_failures(loss_error: float, other_error: float) -> list[str]:
        result = SimpleNamespace(
            initial_loss=2.0,
            final_loss=1.0,
            diagnostics=[
                SimpleNamespace(
                    name=name,
                    target=100.0,
                    initial_estimate=50.0,
                    final_estimate=100.0 * (1.0 + error),
                    relative_error=error,
                )
                for name, error in ((loss_row, loss_error), (other_row, other_error))
            ],
            problem=None,
            skipped=(),
        )
        return builder._release_gate_target_fit_failures(result, compilation)[
            "soi_table_1_4_national_dollar_fit"
        ]

    assert table_failures(-0.449, -0.193) == []
    (failure,) = table_failures(-0.658, -0.193)
    assert loss_row in failure and f"({interim.requirement_id})" in failure
    (failure,) = table_failures(-0.449, -0.30)
    assert other_row in failure and "(soi_table_1_4_national_dollar_rows)" in failure


def test_short_term_parity_exclusion_is_reviewed_and_scoped() -> None:
    """microcosm#567 dense-P3: short_term_capital_gains is an UNTARGETED
    signed dimension measured against the incumbent's incidental $118B —
    the #432/#433 rental_income class, called in advance by the preflight.
    The entry must exist with the adjudication and its lift condition, and
    the combined-CG surface (which IS pinned) must not be excluded."""
    builder = _load_builder_module()
    register = builder.US_EXPORT_INPUT_MASS_REVIEWED_EXCLUSIONS
    assert "short_term_capital_gains" in register
    reason = register["short_term_capital_gains"]
    assert "#432" in reason or "rental_income class" in reason
    assert "RE-ADJUDICATES" in reason and "Table 1.4A" in reason
    assert "long_term_capital_gains_before_response" not in register
    assert "capital_gains" not in register
    assert "long_term_capital_gains" not in register


def test_reviewed_exclusions_are_exact_for_fiscal_refresh() -> None:
    builder = _load_builder_module()

    exclusions = builder._reviewed_exclusions(builder.DIRECT_ACTIVE_ALIASES)

    assert tuple(exclusions) == builder.REVIEWED_EXCLUDED_ALIASES


def test_fiscal_refresh_uses_target_period_medicaid_source() -> None:
    builder = _load_builder_module()

    assert (
        "cms-medicaid-chip-monthly-enrollment-december-2024"
        in builder.DIRECT_ACTIVE_ALIASES
    )
    assert (
        "cms-medicaid-chip-monthly-enrollment-dataset"
        in builder.REVIEWED_EXCLUDED_ALIASES
    )


def test_fiscal_refresh_keeps_unregistered_aca_state_metal_alias_inactive() -> None:
    builder = _load_builder_module()

    assert "cms-aca-oep-state-level" in builder.DIRECT_ACTIVE_ALIASES
    assert "cms-aca-oep-state-metal" not in builder.DIRECT_ACTIVE_ALIASES


def test_reviewed_exclusions_fail_when_hard_target_surface_changes(
    monkeypatch,
) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        builder,
        "hard_target_package_aliases",
        lambda: (*builder.DIRECT_ACTIVE_ALIASES, "new-hard-target"),
    )

    try:
        builder._reviewed_exclusions(builder.DIRECT_ACTIVE_ALIASES)
    except RuntimeError as exc:
        assert "Reviewed hard-target exclusion list is stale" in str(exc)
        assert "new-hard-target" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("Expected stale reviewed-exclusion failure.")


def test_fiscal_target_source_provenance_covers_active_families() -> None:
    builder = _load_builder_module()
    specs = (
        TargetSpec(
            name="income_tax",
            entity="household",
            measure="income_tax",
            value=1,
            source="CBO source",
            family="cbo",
        ),
        TargetSpec(
            name="salt",
            entity="household",
            measure="salt",
            value=1,
            source="JCT source",
            family="jct",
            metadata={"reference_url": "https://example.org/jct"},
        ),
        TargetSpec(
            name="agi",
            entity="household",
            measure="agi",
            value=1,
            source="SOI source",
            family="irs_soi",
        ),
        TargetSpec(
            name="state_income_tax",
            entity="household",
            measure="state_income_tax",
            value=1,
            source="Census source",
            family="state_income_tax",
            metadata={"reference_url": "https://example.org/stc"},
        ),
    )

    provenance = builder._fiscal_target_source_provenance(specs)

    assert set(provenance) == {"cbo", "irs_soi", "jct", "state_income_tax"}
    assert provenance["cbo"]["target_count"] == 1
    assert provenance["jct"]["target_count"] == 1
    assert provenance["irs_soi"]["sources"]
    assert provenance["state_income_tax"]["reference_urls"]


def test_us_release_id_guard() -> None:
    builder = _load_builder_module()

    builder._assert_us_release_id("populace-us-2024-base-commit-20260615T000000Z")

    try:
        builder._assert_us_release_id("populace-uk-2024-base-commit-20260615T000000Z")
    except ValueError as exc:
        assert "must start with 'populace-us-'" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("Expected non-US release id to fail.")

    # --release-id names the build; a release's name is refused for it, with
    # the reason (microcosm#1570).
    for release in (builder.US_NATIONAL_RELEASE_ID, builder.US_EVIDENCE_RELEASE_ID):
        with pytest.raises(ValueError, match="is a release, not a build"):
            builder._assert_us_release_id(release)


def test_a_run_without_base_h5_reads_the_national_release_s_current_build(
    monkeypatch, tmp_path
) -> None:
    """Without --base-h5 a run starts from the US national release's current
    build in releases.json, SHA-verified by the loader (microcosm#1570)."""
    import microcosm.data

    builder = _load_builder_module()
    requested: list[tuple] = []

    def fake_download(country, year=None, **options):
        requested.append((country, year, options))
        return tmp_path / "microcosm_us_2024.h5"

    monkeypatch.setattr(microcosm.data, "download", fake_download)

    path = builder._download_base_h5()

    assert requested == [("us", 2024, {})]
    assert path == tmp_path / "microcosm_us_2024.h5"


class _TestEmitter:
    available = True
    #: No emitter process: a staging writer built with this one hands nothing over.
    client = None

    def __init__(self) -> None:
        self.events = []

    def transition_stage(self, stage, **details):
        self.events.append(("stage", stage, details))

    def transition_calibration_progress(self, event):
        self.events.append(("calibration", event))

    def fail(self, error):
        self.events.append(("failed", error))

    def complete(self):
        self.events.append(("completed",))


def test_staging_bundle_defaults_on_and_no_staging_disables_files(
    tmp_path, monkeypatch
):
    module = _load_builder_module()

    # The parser defaults staging uploads ON (overridable by env).
    monkeypatch.delenv("POPULACE_STAGING_REPO_ID", raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
        ],
    )
    args = module._parse_args()
    assert module.STAGING_REPO_ID == "policyengine/populace-us-staging"
    assert args.staging_repo_id == module.STAGING_REPO_ID
    assert not args.no_staging

    def namespace(no_staging: bool) -> SimpleNamespace:
        # repo_id None keeps the constructed telemetry offline in tests.
        return SimpleNamespace(
            no_staging=no_staging,
            staging_dir=tmp_path / "stage",
            staging_repo_id=None,
            staging_run_id=None,
            epochs=module.DEFAULT_US_FISCAL_CALIBRATION_EPOCHS,
            dense_default_dataset=False,
        )

    progress = module._build_progress(
        namespace(no_staging=False),
        release_root=tmp_path,
        release_id="rel-1",
        emitter=_TestEmitter(),
    )
    assert progress.run_id == "rel-1"
    assert progress.staging_bundle is not None
    assert progress.repo_id is None

    # --no-staging disables files without disabling hosted progress.
    progress = module._build_progress(
        namespace(no_staging=True),
        release_root=tmp_path,
        release_id="rel-1",
        emitter=_TestEmitter(),
    )
    assert progress.staging_bundle is None
    assert progress.staging_opt_out_reason == "--no-staging"


def test_build_progress_hands_staging_files_to_the_build_emitter(
    tmp_path, monkeypatch
) -> None:
    from microcosm.build import staging_storage
    from microcosm.build.telemetry_emitter import TelemetryRun
    from test_support.microcosm_build.telemetry import FakeTelemetryEmitter

    module = _load_builder_module()
    monkeypatch.setattr(
        staging_storage.HuggingFaceDatasetStorage,
        "_api",
        lambda storage: pytest.fail("the build contacted the Hub itself"),
    )
    emitter = FakeTelemetryEmitter(TelemetryRun("rel-1", "US", "us_fiscal_refresh"))
    args = SimpleNamespace(
        no_staging=False,
        staging_dir=tmp_path / "stage",
        staging_repo_id="policyengine/populace-us-staging",
        staging_run_id=None,
        epochs=module.DEFAULT_US_FISCAL_CALIBRATION_EPOCHS,
        dense_default_dataset=False,
    )

    progress = module._build_progress(
        args, release_root=tmp_path, release_id="rel-1", emitter=emitter
    )
    progress.stage("target_compilation")
    progress.fail(RuntimeError("build exploded"))

    client = emitter.client
    assert progress.staging_bundle.emitter_client is client
    assert {request.repository for request in client.run_file_requests} == {
        "policyengine/populace-us-staging"
    }
    # The failed state reaches the emitter before the build's telemetry
    # outcome shuts the emitter down.
    last_hand_over = max(
        index for index, call in enumerate(client.calls) if call == "stage_run_files"
    )
    assert last_hand_over < client.calls.index("close")
    remote = client.hub_json(
        "policyengine/populace-us-staging", "runs/rel-1/progress.json"
    )
    assert remote["status"] == "failed"
    assert [
        event["status"] for event in emitter.events if event["event_type"] == "run"
    ] == ["failed"]


def _solver_epoch_events(phase: str, epochs: int) -> list[dict[str, object]]:
    """One solve's per-epoch reports, as the calibrator emits them."""

    return [
        {
            "phase": phase,
            "kind": "calibration_epoch",
            "epoch": epoch,
            "epochs": epochs,
            "loss": 100.0 / epoch,
        }
        for epoch in range(1, epochs + 1)
    ]


def _forwarded_calibration_events(emitter: _TestEmitter) -> list[dict[str, object]]:
    return [recorded[1] for recorded in emitter.events if recorded[0] == "calibration"]


def test_us_build_progress_forwards_each_solve_first_final_and_every_tenth_epoch(
    tmp_path,
) -> None:
    """The US forwards the UK's epochs: each solve's first and last, every tenth.

    The solver reports every epoch (microcosm#1292). An L0 selection and its
    refit are two solves whose epoch counters each restart at 1, so each
    keeps its own first and final epoch, and both the hosted emitter and the
    staging bundle receive the same thinned rows.
    """

    module = _load_builder_module()
    emitter = _TestEmitter()
    try:
        progress = module._build_progress(
            SimpleNamespace(
                no_staging=False,
                staging_dir=tmp_path / "stage",
                staging_repo_id=None,
                staging_run_id=None,
            ),
            release_root=tmp_path,
            release_id="rel-1",
            emitter=emitter,
            epoch_every=module.CALIBRATION_EPOCH_EVERY,
        )
    except AttributeError as missing:
        pytest.fail(f"opening a staging run reads a removed option: {missing}")
    run_dir = tmp_path / "stage" / "runs" / "rel-1"
    solver_reports = [
        *_solver_epoch_events("l0_selection", 25),
        {"kind": "budget_probe", "budget_iteration": 1},
        *_solver_epoch_events("post_l0_refit", 25),
    ]

    for report in solver_reports:
        progress.calibration_progress(report)

    expected_rows = [
        (phase, epoch, 100.0 / epoch)
        for phase in ("l0_selection", "post_l0_refit")
        for epoch in (1, 10, 20, 25)
    ]
    forwarded = _forwarded_calibration_events(emitter)
    assert [
        (event.get("phase"), event.get("epoch"), event.get("loss"))
        for event in forwarded
    ] == expected_rows
    staged_rows = json.loads((run_dir / "calibration_progress.json").read_text())[
        "events"
    ]
    assert [(row["epoch"], row["epochs"], row["loss"]) for row in staged_rows] == [
        (epoch, 25, loss) for _phase, epoch, loss in expected_rows
    ]
    latest = json.loads((run_dir / "progress.json").read_text())["details"]
    assert (latest["epoch"], latest["epochs"], latest["loss"]) == (25, 25, 4.0)


@pytest.mark.parametrize("epochs", [10, 5])
@pytest.mark.parametrize(
    "solve_phases",
    [("l0_selection", "post_l0_refit"), ("l0_selection", "exact_k_refit")],
    ids=["l0_refit", "exact_k_below_the_pool"],
)
def test_us_short_run_forwards_each_solve_first_epoch_so_the_epoch_falls_at_the_refit(
    tmp_path, solve_phases, epochs
) -> None:
    """A run no longer than the stride still shows both of its solves.

    With ``--epochs`` of 10 or fewer, no epoch but the last is a multiple of
    the stride, so without each solve's first epoch an L0 run, or an exact-k
    run whose k is below the pool, forwarded ``(epochs, epochs)`` twice. The
    calibration-diagnostics build monitor starts a new solver pass only when
    the epoch falls or the epoch total changes, so it merged the selection and
    its refit into one pass with no start time it could back-date
    (microcosm#1292).
    """

    module = _load_builder_module()
    emitter = _TestEmitter()
    run_dir = tmp_path / "stage"
    args = SimpleNamespace(
        no_staging=False,
        staging_dir=run_dir,
        staging_repo_id=None,
        staging_run_id=None,
        epochs=epochs,
        dense_default_dataset=False,
    )
    progress = module._build_progress(
        args,
        release_root=tmp_path,
        release_id="rel-1",
        emitter=emitter,
    )

    for phase in solve_phases:
        for report in _solver_epoch_events(phase, epochs):
            progress.calibration_progress(report)

    assert [
        (event["phase"], event["epoch"])
        for event in _forwarded_calibration_events(emitter)
    ] == [(phase, epoch) for phase in solve_phases for epoch in (1, epochs)]
    staged_epochs = [
        row["epoch"]
        for row in json.loads(
            (run_dir / "runs" / "rel-1" / "calibration_progress.json").read_text()
        )["events"]
    ]
    assert staged_epochs == [1, epochs, 1, epochs]
    refit_first_row = 2
    assert staged_epochs[refit_first_row] < staged_epochs[refit_first_row - 1]


@pytest.mark.parametrize(
    ("epochs", "dense_default_dataset", "expected_stride", "expected_rows"),
    [
        # The default L0 selection and refit: 2 x 1,500 epochs.
        (1_500, False, 10, 302),
        # 2 x 15,000 epochs would be 3,000 rows at the base stride.
        (15_000, False, 13, 2_310),
        # A single dense solve of the same total length.
        (30_000, True, 13, 2_309),
    ],
)
def test_us_build_progress_stride_keeps_long_runs_under_the_row_cap(
    tmp_path, epochs, dense_default_dataset, expected_stride, expected_rows
) -> None:
    """The stride grows with the run's solves, as the UK's does.

    No run forwards more than the UK's 2,400 epochs on the stride plus each
    solve's first and last epoch, whatever ``--epochs`` says (microcosm#1292).
    """

    module = _load_builder_module()
    emitter = _TestEmitter()
    args = SimpleNamespace(
        no_staging=True,
        staging_dir=None,
        staging_repo_id=None,
        staging_run_id=None,
        epochs=epochs,
        dense_default_dataset=dense_default_dataset,
    )
    progress = module._build_progress(
        args,
        release_root=tmp_path,
        release_id="rel-1",
        emitter=emitter,
    )
    phases = ("dense",) if dense_default_dataset else ("l0_selection", "post_l0_refit")

    for phase in phases:
        for report in _solver_epoch_events(phase, epochs):
            progress.calibration_progress(report)

    forwarded = _forwarded_calibration_events(emitter)
    assert len(forwarded) == expected_rows
    assert len(forwarded) <= 2_400 + 2 * len(phases)
    for phase in phases:
        assert [event["epoch"] for event in forwarded if event["phase"] == phase] == [
            epoch
            for epoch in range(1, epochs + 1)
            if epoch == 1 or epoch % expected_stride == 0 or epoch == epochs
        ]


def test_blank_staging_repo_id_is_refused_at_parse_time(monkeypatch, capsys) -> None:
    module = _load_builder_module()
    argv = [
        "--ledger-facts",
        "facts.jsonl",
        "--out",
        "release",
        "--staging-repo-id",
        "",
    ]

    with pytest.raises(SystemExit) as excinfo:
        module._parse_args(argv)

    assert excinfo.value.code == 2
    assert "--no-staging" in capsys.readouterr().err


def test_blank_staging_repo_id_is_accepted_with_a_local_staging_dir(
    tmp_path,
) -> None:
    module = _load_builder_module()
    argv = [
        "--ledger-facts",
        "facts.jsonl",
        "--out",
        "release",
        "--staging-repo-id",
        "",
        "--staging-dir",
        str(tmp_path / "stage"),
    ]

    args = module._parse_args(argv)

    assert args.staging_repo_id == ""
    assert args.staging_dir == tmp_path / "stage"


def test_a_crashed_build_marks_its_staging_run_failed(monkeypatch) -> None:
    module = _load_builder_module()
    recorded: list[BaseException] = []

    class Telemetry:
        def fail(self, error):
            recorded.append(error)

    monkeypatch.setattr(module, "_ACTIVE_PROGRESS", Telemetry())
    monkeypatch.setattr(
        module,
        "_main",
        lambda argv=None: (_ for _ in ()).throw(RuntimeError("build exploded")),
    )

    with pytest.raises(RuntimeError, match="build exploded"):
        module.main()

    assert [str(error) for error in recorded] == ["build exploded"]


class _SigtermReachedTheTestError(Exception):
    """The test's own SIGTERM handler ran: the build installed none."""


def test_a_sigterm_closes_the_staging_run_as_failed_and_exits_143(monkeypatch) -> None:
    """SIGTERM reaches the build's failure path instead of killing it outright.

    The test installs its own handler first, so a build that handles no SIGTERM
    fails this test instead of ending the test process.
    """
    module = _load_builder_module()
    recorded: list[BaseException] = []

    class Telemetry:
        def fail(self, error):
            recorded.append(error)

    def terminated_build(argv=None):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
        pytest.fail("SIGTERM did not interrupt the build")

    def test_handler(signum, frame):
        raise _SigtermReachedTheTestError()

    monkeypatch.setattr(module, "_ACTIVE_PROGRESS", Telemetry())
    monkeypatch.setattr(module, "_main", terminated_build)
    previous_handler = signal.signal(signal.SIGTERM, test_handler)
    try:
        with pytest.raises(BaseException) as raised:
            module.main()
        handler_after_build = signal.getsignal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)

    assert isinstance(raised.value, SystemExit)
    assert raised.value.code == 143
    assert [type(error).__name__ for error in recorded] == ["BuildTerminatedError"]
    # The build puts back the handler it found.
    assert handler_after_build is test_handler


def _remote_build_progress(module, tmp_path, client=None):
    """A build's progress with remote staging, on one in-memory emitter."""
    from microcosm.build.telemetry_emitter import TelemetryRun
    from test_support.microcosm_build.telemetry import FakeTelemetryEmitter

    emitter = FakeTelemetryEmitter(
        TelemetryRun("rel-1", "US", "us_fiscal_refresh"), client=client
    )
    args = SimpleNamespace(
        no_staging=False,
        staging_dir=tmp_path / "stage",
        staging_repo_id="policyengine/populace-us-staging",
        staging_run_id=None,
        epochs=module.DEFAULT_US_FISCAL_CALIBRATION_EPOCHS,
        dense_default_dataset=False,
    )
    progress = module._build_progress(
        args, release_root=tmp_path, release_id="rel-1", emitter=emitter
    )
    return progress, emitter


def _final_commit_events(emitter) -> list[tuple[str, dict]]:
    """The final-commit check's reports: progress events outside any stage."""
    events = [
        event
        for event in emitter.events
        if event["details"].get("check") == "staging_final_commit"
    ]
    assert all(
        (event["event_type"], event["stage_id"]) == ("progress", None)
        for event in events
    )
    return [(event["status"], event["details"]) for event in events]


def _run_events(emitter) -> list[dict]:
    return [event for event in emitter.events if event["event_type"] == "run"]


def test_a_completed_build_confirms_its_final_staging_commit(tmp_path) -> None:
    """The read-back runs before the emitter closes, and the collector hears it."""
    module = _load_builder_module()
    progress, emitter = _remote_build_progress(module, tmp_path)

    progress.complete()

    client = emitter.client
    assert client.read_back_waits == [120.0]
    assert client.calls.index("read_back_run_files") < client.calls.index("close")
    events = _final_commit_events(emitter)
    assert [status for status, _ in events] == ["completed"]
    assert events[-1][1]["confirmed"] is True
    assert events[-1][1]["method"] == "read_back"
    assert [
        event["status"] for event in emitter.events if event["event_type"] == "run"
    ] == ["completed"]


def test_an_unconfirmed_final_commit_still_completes_the_build(
    tmp_path, capsys
) -> None:
    from test_support.microcosm_build.emitter import FakeEmitterClient

    module = _load_builder_module()
    client = FakeEmitterClient()
    client.read_back_answer = {
        "status": "pending",
        "files": 0,
        "mismatched_paths": [],
        "error_code": None,
    }
    progress, emitter = _remote_build_progress(module, tmp_path, client=client)

    progress.complete()

    events = _final_commit_events(emitter)
    assert [status for status, _ in events] == ["failed"]
    assert events[-1][1]["confirmed"] is False
    assert events[-1][1]["reason"] == "pending"
    assert [
        event["status"] for event in emitter.events if event["event_type"] == "run"
    ] == ["completed"]
    assert "not confirmed" in capsys.readouterr().err


def test_a_failed_build_confirms_its_final_staging_commit(tmp_path) -> None:
    module = _load_builder_module()
    progress, emitter = _remote_build_progress(module, tmp_path)

    progress.fail(RuntimeError("build exploded"))

    assert emitter.client.read_back_waits == [120.0]
    assert [status for status, _ in _final_commit_events(emitter)] == ["completed"]
    assert [
        event["status"] for event in emitter.events if event["event_type"] == "run"
    ] == ["failed"]


def test_a_terminated_build_checks_its_final_commit_by_receipt_only(
    tmp_path,
) -> None:
    """The Modal runner sends SIGKILL 60 seconds after SIGTERM, so the check
    skips the Hub comparison (a request of up to 60 seconds) and reads the
    receipt."""
    from microcosm.build.termination import BuildTerminatedError

    module = _load_builder_module()
    progress, emitter = _remote_build_progress(module, tmp_path)

    progress.fail(BuildTerminatedError())

    assert "read_back_run_files" not in emitter.client.calls
    events = _final_commit_events(emitter)
    assert [status for status, _ in events] == ["completed"]
    assert events[-1][1]["method"] == "receipt"
    run_events = [event for event in emitter.events if event["event_type"] == "run"]
    assert [event["status"] for event in run_events] == ["failed"]
    assert run_events[0]["details"]["error_code"] == "TERMINATED"


def test_a_failed_build_keeps_the_stage_it_failed_in(tmp_path) -> None:
    """The check's report must not end the build's stage or take its place."""
    module = _load_builder_module()
    progress, emitter = _remote_build_progress(module, tmp_path)
    progress.stage("export_dataset", message="Exporting the dataset.")

    progress.fail(RuntimeError("export failed"))

    (failure,) = _run_events(emitter)
    assert failure["details"]["failed_during"] == "export_dataset"
    assert [
        event["status"]
        for event in emitter.events
        if event["stage_id"] == "export_dataset"
    ] == ["started", "failed"]


def test_an_interrupt_during_the_check_keeps_the_builds_own_failure(
    tmp_path, capsys
) -> None:
    from test_support.microcosm_build.emitter import FakeEmitterClient

    class InterruptedReadBack(FakeEmitterClient):
        def read_back_run_files(self, repository, run_id, *, wait_seconds=30.0):
            raise KeyboardInterrupt

    module = _load_builder_module()
    progress, emitter = _remote_build_progress(
        module, tmp_path, client=InterruptedReadBack()
    )

    try:
        progress.fail(RuntimeError("export failed"))
    except KeyboardInterrupt:
        pytest.fail("the interrupt escaped the build's close-out")

    (failure,) = _run_events(emitter)
    assert failure["status"] == "failed"
    assert failure["message"] == "export failed"
    events = _final_commit_events(emitter)
    assert [details["reason"] for _, details in events] == ["interrupted"]
    assert "not confirmed" in capsys.readouterr().err


def test_an_operator_interrupt_checks_the_final_commit_by_receipt_only(
    tmp_path,
) -> None:
    module = _load_builder_module()
    progress, emitter = _remote_build_progress(module, tmp_path)

    progress.fail(KeyboardInterrupt())

    assert "read_back_run_files" not in emitter.client.calls
    assert [details["method"] for _, details in _final_commit_events(emitter)] == [
        "receipt"
    ]


def test_a_sigterm_during_certification_exits_143(monkeypatch) -> None:
    """Certification opens a staging run too, so it handles SIGTERM as a build does.

    The test installs its own handler first, so a command that handles no
    SIGTERM fails this test instead of ending the test process.
    """
    module = _load_builder_module()

    def terminated_parser():
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
        pytest.fail("SIGTERM did not interrupt certification")

    def test_handler(signum, frame):
        raise _SigtermReachedTheTestError()

    monkeypatch.setattr(module, "_certify_parser", terminated_parser)
    previous_handler = signal.signal(signal.SIGTERM, test_handler)
    try:
        with pytest.raises(BaseException) as raised:
            module.certify_main(["build"])
        handler_after_certification = signal.getsignal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)

    assert isinstance(raised.value, SystemExit)
    assert raised.value.code == 143
    assert handler_after_certification is test_handler


def test_a_failure_caused_by_a_sigterm_is_recorded_as_a_termination(
    tmp_path,
) -> None:
    """An error raised while a SIGTERM unwinds is still the build's termination."""
    from microcosm.build.termination import BuildTerminatedError

    module = _load_builder_module()
    progress, emitter = _remote_build_progress(module, tmp_path)
    error = RuntimeError("cleanup failed")
    error.__cause__ = BuildTerminatedError()

    progress.fail(error)

    (failure,) = _run_events(emitter)
    assert failure["details"].get("error_code") == "TERMINATED"
    assert "read_back_run_files" not in emitter.client.calls


def test_an_interrupt_during_the_success_check_still_completes_the_build(
    tmp_path,
) -> None:
    from test_support.microcosm_build.emitter import FakeEmitterClient

    class InterruptedReadBack(FakeEmitterClient):
        def read_back_run_files(self, repository, run_id, *, wait_seconds=30.0):
            raise KeyboardInterrupt

    module = _load_builder_module()
    progress, emitter = _remote_build_progress(
        module, tmp_path, client=InterruptedReadBack()
    )

    try:
        progress.complete()
    except KeyboardInterrupt:
        pytest.fail("the interrupt escaped the build's close-out")

    assert [event["status"] for event in _run_events(emitter)] == ["completed"]
    assert [details["reason"] for _, details in _final_commit_events(emitter)] == [
        "interrupted"
    ]


def test_the_release_parser_has_no_staging_upload_interval() -> None:
    builder = _load_builder_module()

    with pytest.raises(SystemExit):
        builder._parse_args(
            [
                "--ledger-facts",
                "facts.jsonl",
                "--out",
                "release",
                "--staging-upload-interval-seconds",
                "30",
            ]
        )
    assert (
        "force_upload" not in inspect.signature(builder._BuildProgress.stage).parameters
    )


def test_crash_reporting_never_replaces_the_real_traceback(monkeypatch, capsys) -> None:
    module = _load_builder_module()

    class ExplodingTelemetry:
        def fail(self, error):
            raise RuntimeError("telemetry itself is broken")

    monkeypatch.setattr(module, "_ACTIVE_PROGRESS", ExplodingTelemetry())
    monkeypatch.setattr(
        module,
        "_main",
        lambda argv=None: (_ for _ in ()).throw(ValueError("the real failure")),
    )

    with pytest.raises(ValueError, match="the real failure"):
        module.main()

    assert "could not record the staging run as failed" in capsys.readouterr().err


def test_build_progress_replaces_any_previous_active_run(tmp_path) -> None:
    module = _load_builder_module()
    args = SimpleNamespace(
        no_staging=False,
        staging_dir=tmp_path / "stage",
        staging_repo_id=None,
        staging_run_id=None,
        epochs=module.DEFAULT_US_FISCAL_CALIBRATION_EPOCHS,
        dense_default_dataset=False,
    )
    first = module._build_progress(
        args,
        release_root=tmp_path,
        release_id="rel-1",
        emitter=_TestEmitter(),
    )
    assert module._ACTIVE_PROGRESS is first
    assert first.staging_bundle is not None

    args.no_staging = True
    second = module._build_progress(
        args,
        release_root=tmp_path,
        release_id="rel-2",
        emitter=_TestEmitter(),
    )
    assert module._ACTIVE_PROGRESS is second
    assert second.staging_bundle is None


def test_staging_manifest_block_distinguishes_opt_out_from_delivery() -> None:
    module = _load_builder_module()

    assert module._staging_manifest_block(None) == disabled_staging_delivery(
        "--no-staging"
    )
    assert module._staging_manifest_block(
        SimpleNamespace(staging_bundle=None, staging_opt_out_reason="dry run")
    ) == disabled_staging_delivery("dry run")

    delivery = {
        "contract_version": 2,
        "enabled": True,
        "mode": "local_and_remote",
        "run_id": "rel-1",
        "configured_repository": "policyengine/populace-us-staging",
        "upload_attempts": 7,
        "upload_successes": 0,
        "read_back": "not_requested",
        "last_error_code": "UPLOAD_FAILED",
        "opt_out_reason": None,
    }
    # A run that meant to stage records what reached its repository, so the
    # publisher can tell it from an opt-out.
    assert (
        module._staging_manifest_block(
            SimpleNamespace(
                staging_bundle=SimpleNamespace(delivery_summary=delivery),
                staging_opt_out_reason=None,
            )
        )
        == delivery
    )


def test_staging_bundle_refuses_a_destinationless_namespace(tmp_path) -> None:
    module = _load_builder_module()
    args = SimpleNamespace(
        no_staging=False,
        staging_dir=None,
        staging_repo_id="",
        staging_run_id=None,
        epochs=module.DEFAULT_US_FISCAL_CALIBRATION_EPOCHS,
        dense_default_dataset=False,
    )

    with pytest.raises(ValueError, match="no destination"):
        module._build_progress(
            args,
            release_root=tmp_path,
            release_id="rel-1",
            emitter=_TestEmitter(),
        )


# ---------------------------------------------------------------------------
# #299 / #217: per-reform materialization checkpoint resume + cache-key safety.
#
# These prove that a run killed mid target_compilation resumes from the durable
# per-reform cache (only the un-computed reforms recompute), and that the
# reform-vector cache key invalidates when the reform vector or the frame
# identity changes (so a stale checkpoint can never poison a build), while a
# build-commit-only change reuses the cache (the #217 acceptance criterion).
# ---------------------------------------------------------------------------


class _ReformKillError(RuntimeError):
    """Sentinel raised to simulate a process kill mid target_compilation."""


def _multi_reform_frame(builder):
    """A 2-household frame with 3 tax units, matching the JCT-loop test shape."""
    return Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": np.asarray([1, 2, 3], dtype="int64"),
                    "person_household_id": np.asarray([1, 1, 2], dtype="int64"),
                    "person_tax_unit_id": np.asarray([10, 20, 30], dtype="int64"),
                    "person_spm_unit_id": np.asarray([100, 100, 200], dtype="int64"),
                    "person_family_id": np.asarray([1000, 1000, 2000], dtype="int64"),
                    "person_marital_unit_id": np.asarray(
                        [10000, 20000, 30000], dtype="int64"
                    ),
                }
            ),
            "household": pd.DataFrame(
                {
                    "household_id": np.asarray([1, 2], dtype="int64"),
                    "state_fips": np.asarray([6, 36], dtype="int64"),
                }
            ),
            "tax_unit": pd.DataFrame(
                {"tax_unit_id": np.asarray([10, 20, 30], dtype="int64")}
            ),
            "spm_unit": pd.DataFrame(
                {"spm_unit_id": np.asarray([100, 200], dtype="int64")}
            ),
            "family": pd.DataFrame({"family_id": np.asarray([1000, 2000])}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": np.asarray([10000, 20000, 30000])}
            ),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.asarray([1.0, 1.0]), kind=WeightKind.DESIGN
            )
        },
    )


def _install_multi_reform_fakes(
    builder,
    monkeypatch,
    *,
    reforms,
    reform_income_tax_by_id,
    reform_sim_calls,
    raise_on_call=None,
):
    """Wire fake PE-US so ``_materialize_target_frame_and_rows`` runs over the tiny frame.

    ``reforms`` is a tuple of ``(measure, neutralized_variable)`` pairs.
    ``reform_income_tax_by_id`` maps ``neutralized_variable -> {tax_unit_id: tax}``.
    Every real reform simulation appends its ``neutralized_variable`` to
    ``reform_sim_calls``; if the resulting call count equals ``raise_on_call`` the
    fake raises ``_ReformKillError`` before returning (simulating a kill while that
    reform is being materialized, so it is never cached).
    """
    reform_specs = tuple(
        SimpleNamespace(measure=measure, neutralized_variable=variable)
        for measure, variable in reforms
    )
    base_income_tax_by_id = {10: 100.0, 20: 30.0, 30: 70.0}

    class FakeVariable:
        entity = SimpleNamespace(key="tax_unit")

    class FakeSystem:
        variables = {
            "state_income_tax": FakeVariable(),
            **{variable: FakeVariable() for _, variable in reforms},
        }

        def __init__(self, reform=None):
            self.reform = reform

    class FakeMicrosimulation:
        default_tax_benefit_system = FakeSystem
        default_tax_benefit_system_instance = SimpleNamespace(
            name="shared baseline system"
        )

        def __init__(self, *, dataset, reform=None, tax_benefit_system=None):
            self.dataset = dataset
            self.reform = reform
            self.tax_benefit_system = tax_benefit_system
            self.cache_invalidations = 0

        def calculate(self, variable, *, period, **kwargs):
            assert period == builder.PERIOD
            tax_unit_ids = (
                self.dataset["frame"].table("tax_unit")["tax_unit_id"].to_numpy()
            )
            # A reform engine computes under the reform its system was built
            # with, as policyengine-us does when given that system alone.
            policy_reform = getattr(self.tax_benefit_system, "reform", None)
            if policy_reform is not None:
                assert variable == "income_tax"
                lookup = reform_income_tax_by_id[policy_reform]
                return np.asarray([lookup[id_] for id_ in tax_unit_ids])
            arrays_by_id = {
                "income_tax": base_income_tax_by_id,
                "taxable_income": {10: 1000.0, 20: 2000.0, 30: 3000.0},
                "adjusted_gross_income": {10: 1100.0, 20: 2100.0, 30: 3100.0},
                "filing_status": {10: "SINGLE", 20: "SINGLE", 30: "SINGLE"},
                "state_income_tax": {10: 5.0, 20: 6.0, 30: 7.0},
            }
            return np.asarray([arrays_by_id[variable][id_] for id_ in tax_unit_ids])

        def get_holder(self, variable):
            # The batched base pass reads each population-aggregate holder;
            # this engine never computes one.
            return SimpleNamespace(get_known_periods=lambda: [])

        def _invalidate_all_caches(self):
            self.cache_invalidations += 1

    def fake_dataset_from_frame(
        frame_arg,
        *,
        zero_variables=(),
        system=None,
        assert_no_formula_owned_columns=True,
        period_only=False,
    ):
        return {"frame": frame_arg, "zero_variables": tuple(zero_variables)}

    def fake_make_zero_variable_reform(system, variable_name):
        # The loop passes the neutralized variable straight through; the fake sim
        # keys its reform result off this value.
        return variable_name

    monkeypatch.setitem(
        sys.modules,
        "policyengine_us",
        SimpleNamespace(
            CountryTaxBenefitSystem=FakeSystem,
            Microsimulation=FakeMicrosimulation,
        ),
    )
    monkeypatch.setattr(
        builder,
        "_assert_no_formula_owned_columns",
        lambda frame_arg: None,
    )
    monkeypatch.setattr(builder, "_dataset_from_frame", fake_dataset_from_frame)
    monkeypatch.setattr(
        builder, "_make_zero_variable_reform", fake_make_zero_variable_reform
    )
    # No fake reform moves a behavioral-response parameter.
    monkeypatch.setattr(
        builder,
        "_moved_behavioral_response_parameters",
        lambda reform_system, baseline_system, period: [],
    )
    monkeypatch.setattr(builder, "US_JCT_TAX_EXPENDITURE_REFORMS", reform_specs)
    monkeypatch.setattr(builder, "SOI_VARIABLE_MAP", {})

    real_reform_household_income_tax = builder._reform_household_income_tax

    def counting_reform_household_income_tax(*, reform_spec, **kwargs):
        reform_sim_calls.append(reform_spec.neutralized_variable)
        if raise_on_call is not None and len(reform_sim_calls) == raise_on_call:
            raise _ReformKillError(
                f"killed while materializing {reform_spec.measure!r}"
            )
        return real_reform_household_income_tax(reform_spec=reform_spec, **kwargs)

    monkeypatch.setattr(
        builder,
        "_reform_household_income_tax",
        counting_reform_household_income_tax,
    )

    targets = tuple(
        TargetSpec(
            name=f"jct.{measure}@{builder.PERIOD}",
            entity="household",
            measure=measure,
            value=-45.0,
            source="Mock JCT",
            family="jct",
            signed=True,
        )
        for measure, _ in reforms
    )
    return reform_specs, targets


def _base_cache_context(builder):
    return {
        "base_dataset_sha256": "base-sha-A",
        "weeks_unemployed_source_sha256": "weeks-source-sha-A",
        "build_commit": "commit-A",
        "policyengine_us_version": "pe-us-A",
        "seed": 0,
        "target_period": builder.PERIOD,
        "target_registry_version": "registry-A",
        "congressional_district_vintage_crosswalk_sha256": None,
        "target_frame_materializer_identity_sha256": "materializer-sha-A",
    }


def test__given_kill_after_two_reforms__then_restart_only_recomputes_the_third(
    monkeypatch,
    tmp_path,
) -> None:
    builder = _load_builder_module()
    reforms = (
        ("jct_reform_a", "credit_a"),
        ("jct_reform_b", "credit_b"),
        ("jct_reform_c", "credit_c"),
    )
    reform_income_tax_by_id = {
        "credit_a": {10: 90.0, 20: 25.0, 30: 40.0},
        "credit_b": {10: 80.0, 20: 20.0, 30: 35.0},
        "credit_c": {10: 70.0, 20: 15.0, 30: 30.0},
    }
    context = _base_cache_context(builder)
    frame = _multi_reform_frame(builder)

    # First pass: die while materializing the 3rd reform. Reforms 1 and 2 complete
    # and are written to the durable cache; reform 3 never is.
    first_calls: list[str] = []
    _, targets = _install_multi_reform_fakes(
        builder,
        monkeypatch,
        reforms=reforms,
        reform_income_tax_by_id=reform_income_tax_by_id,
        reform_sim_calls=first_calls,
        raise_on_call=3,
    )
    with pytest.raises(_ReformKillError):
        builder._materialize_target_frame_and_rows(
            frame,
            targets,
            maximum_microsim_batch_size=1,
            target_materialization_cache_dir=tmp_path,
            target_materialization_cache_context=context,
        )
    # Exactly three reform sims were attempted (1, 2 succeeded; 3 raised).
    assert first_calls == ["credit_a", "credit_b", "credit_c"]
    # Two durable cache entries exist on disk (reforms 1 and 2 only).
    assert len(list(tmp_path.glob("*.npy"))) == 2
    assert len(list(tmp_path.glob("*.json"))) == 2

    # Restart: same inputs, no kill. Reforms 1 and 2 must load from cache; only
    # reform 3 recomputes.
    second_calls: list[str] = []
    _install_multi_reform_fakes(
        builder,
        monkeypatch,
        reforms=reforms,
        reform_income_tax_by_id=reform_income_tax_by_id,
        reform_sim_calls=second_calls,
        raise_on_call=None,
    )
    target_frame, target_rows, registry, compilation = (
        builder._materialize_target_frame_and_rows(
            frame,
            targets,
            maximum_microsim_batch_size=1,
            target_materialization_cache_dir=tmp_path,
            target_materialization_cache_context=context,
        )
    )

    # ONLY the third reform recomputed on restart.
    assert second_calls == ["credit_c"]
    stats = compilation["target_materialization_cache"]
    assert stats["hits"] == 2
    assert stats["misses"] == 1
    assert stats["writes"] == 1

    # Results are correct for all three reforms (reform_income_tax - base).
    household = _household_with_target_rows(target_frame, target_rows)
    # base income_tax by household: hh1 = 100+30 = 130, hh2 = 70.
    np.testing.assert_allclose(
        household["jct_reform_a"], [90.0 + 25.0 - 130.0, 40.0 - 70.0]
    )
    np.testing.assert_allclose(
        household["jct_reform_b"], [80.0 + 20.0 - 130.0, 35.0 - 70.0]
    )
    np.testing.assert_allclose(
        household["jct_reform_c"], [70.0 + 15.0 - 130.0, 30.0 - 70.0]
    )
    assert len(registry) == 3


def test__given_changed_reform_vector__then_stale_checkpoint_is_not_reused(
    monkeypatch,
    tmp_path,
) -> None:
    builder = _load_builder_module()
    context = _base_cache_context(builder)
    frame = _multi_reform_frame(builder)

    # Materialize reform "credit_a" and cache it.
    calls_one: list[str] = []
    _, targets_one = _install_multi_reform_fakes(
        builder,
        monkeypatch,
        reforms=(("jct_reform_a", "credit_a"),),
        reform_income_tax_by_id={"credit_a": {10: 90.0, 20: 25.0, 30: 40.0}},
        reform_sim_calls=calls_one,
        raise_on_call=None,
    )
    builder._materialize_target_frame_and_rows(
        frame,
        targets_one,
        maximum_microsim_batch_size=1,
        target_materialization_cache_dir=tmp_path,
        target_materialization_cache_context=context,
    )
    assert calls_one == ["credit_a"]

    # Now the SAME measure name but a DIFFERENT neutralized variable (the reform
    # vector changed). The old entry must NOT be reused: a different vector means a
    # different per-household estimate. If the key ignored the vector this would
    # silently reuse the stale credit_a values and poison the build.
    calls_two: list[str] = []
    _, targets_two = _install_multi_reform_fakes(
        builder,
        monkeypatch,
        reforms=(("jct_reform_a", "credit_a_v2"),),
        reform_income_tax_by_id={"credit_a_v2": {10: 10.0, 20: 5.0, 30: 1.0}},
        reform_sim_calls=calls_two,
        raise_on_call=None,
    )
    target_frame, target_rows, _, compilation = (
        builder._materialize_target_frame_and_rows(
            frame,
            targets_two,
            maximum_microsim_batch_size=1,
            target_materialization_cache_dir=tmp_path,
            target_materialization_cache_context=context,
        )
    )
    # It recomputed rather than reusing the stale entry.
    assert calls_two == ["credit_a_v2"]
    assert compilation["target_materialization_cache"]["misses"] == 1
    assert compilation["target_materialization_cache"]["hits"] == 0
    household = _household_with_target_rows(target_frame, target_rows)
    # Uses the NEW vector: hh1 = 10+5-130 = -115, hh2 = 1-70 = -69.
    np.testing.assert_allclose(household["jct_reform_a"], [-115.0, -69.0])


@pytest.mark.parametrize(
    ("identity_key", "new_value"),
    [
        ("base_dataset_sha256", "base-sha-B"),
        ("weeks_unemployed_source_sha256", "weeks-source-sha-B"),
        ("target_frame_materializer_identity_sha256", "materializer-sha-B"),
    ],
)
def test__given_changed_frame_identity__then_stale_checkpoint_is_not_reused(
    monkeypatch,
    tmp_path,
    identity_key,
    new_value,
) -> None:
    builder = _load_builder_module()
    frame = _multi_reform_frame(builder)
    reforms = (("jct_reform_a", "credit_a"),)
    reform_income_tax_by_id = {"credit_a": {10: 90.0, 20: 25.0, 30: 40.0}}

    # Cache under a base H5 identity "base-sha-A".
    context_a = _base_cache_context(builder)
    calls_a: list[str] = []
    _, targets = _install_multi_reform_fakes(
        builder,
        monkeypatch,
        reforms=reforms,
        reform_income_tax_by_id=reform_income_tax_by_id,
        reform_sim_calls=calls_a,
        raise_on_call=None,
    )
    builder._materialize_target_frame_and_rows(
        frame,
        targets,
        maximum_microsim_batch_size=1,
        target_materialization_cache_dir=tmp_path,
        target_materialization_cache_context=context_a,
    )
    assert calls_a == ["credit_a"]

    # A different base H5, measured LKWEEKS source, or complete target-frame
    # materializer identity must not share vectors at the same record count.
    context_b = _base_cache_context(builder)
    context_b[identity_key] = new_value
    calls_b: list[str] = []
    _install_multi_reform_fakes(
        builder,
        monkeypatch,
        reforms=reforms,
        reform_income_tax_by_id=reform_income_tax_by_id,
        reform_sim_calls=calls_b,
        raise_on_call=None,
    )
    _, _, _, compilation = builder._materialize_target_frame_and_rows(
        frame,
        targets,
        maximum_microsim_batch_size=1,
        target_materialization_cache_dir=tmp_path,
        target_materialization_cache_context=context_b,
    )
    assert calls_b == ["credit_a"]
    assert compilation["target_materialization_cache"]["misses"] == 1
    assert compilation["target_materialization_cache"]["hits"] == 0


def test__given_only_build_commit_changed__then_reform_cache_is_reused(
    monkeypatch,
    tmp_path,
) -> None:
    # #217 acceptance criterion 1: a rerun that changes only the build commit
    # must reuse the cached reform vectors rather than recompute them.
    builder = _load_builder_module()
    frame = _multi_reform_frame(builder)
    reforms = (("jct_reform_a", "credit_a"),)
    reform_income_tax_by_id = {"credit_a": {10: 90.0, 20: 25.0, 30: 40.0}}

    context_a = _base_cache_context(builder)
    calls_a: list[str] = []
    _, targets = _install_multi_reform_fakes(
        builder,
        monkeypatch,
        reforms=reforms,
        reform_income_tax_by_id=reform_income_tax_by_id,
        reform_sim_calls=calls_a,
        raise_on_call=None,
    )
    builder._materialize_target_frame_and_rows(
        frame,
        targets,
        maximum_microsim_batch_size=1,
        target_materialization_cache_dir=tmp_path,
        target_materialization_cache_context=context_a,
    )
    assert calls_a == ["credit_a"]

    # Only build_commit changes. The full materializer identity remains equal,
    # so the reform must load from cache.
    context_b = _base_cache_context(builder)
    context_b["build_commit"] = "commit-B"
    calls_b: list[str] = []
    _install_multi_reform_fakes(
        builder,
        monkeypatch,
        reforms=reforms,
        reform_income_tax_by_id=reform_income_tax_by_id,
        reform_sim_calls=calls_b,
        raise_on_call=None,
    )
    _, _, _, compilation = builder._materialize_target_frame_and_rows(
        frame,
        targets,
        maximum_microsim_batch_size=1,
        target_materialization_cache_dir=tmp_path,
        target_materialization_cache_context=context_b,
    )
    # No reform sim ran on the second pass — it was a pure cache hit.
    assert calls_b == []
    assert compilation["target_materialization_cache"]["hits"] == 1
    assert compilation["target_materialization_cache"]["misses"] == 0
    assert compilation["target_materialization_cache"]["writes"] == 0


def _sentinel_frame(label: str):
    """A stand-in frame whose only role is object identity.

    The export-gate tests patch ``us_input_mass_totals`` to key off ``id(frame)``
    and the line 32 carriers reader to check which frames it gets, and never
    touch the schema, so a bare tagged object suffices — building a real
    US-schema Frame (which needs the engine + every entity table) is
    unnecessary to exercise the #327 reference-selection logic.
    """
    return SimpleNamespace(label=label)


def _expect_line_32_carriers_from(monkeypatch, builder, candidate, reference):
    """Patch the line 32 carriers reader to check the frames the gate passes.

    The gate reads carriers from the frames whose totals it compares, so the
    reference it passes follows the same #327 selection as the totals. These
    tests total no line 32 column, so the carriers don't change the verdict.
    """

    def carriers(candidate_frame, reference_frame):
        assert candidate_frame is candidate
        assert reference_frame is reference
        return UsLine32Carriers(
            candidate_partnership_income=False, reference_s_corp_income=False
        )

    monkeypatch.setattr(builder, "us_line_32_carriers", carriers)


def test_export_input_mass_gate_defaults_to_base_reference(monkeypatch) -> None:
    """#327: with no reference_frame, the export gate compares vs the raw base.

    This is the historical behaviour, preserved: a PUF-imputed column that
    calibration scales far above its raw-base mass (capital gains here) fails
    the ±50% band against the raw base.
    """
    builder = _load_builder_module()

    export = _sentinel_frame("export")
    base = _sentinel_frame("base")

    totals = {
        id(export): {"long_term_capital_gains": 7.02e11, "employment_income": 1.1e13},
        id(base): {"long_term_capital_gains": 2.12e11, "employment_income": 1.1e13},
    }
    monkeypatch.setattr(builder, "_engine_input_variables", lambda: ())
    monkeypatch.setattr(
        builder,
        "us_input_mass_totals",
        lambda frame, columns=None: totals[id(frame)],
    )
    _expect_line_32_carriers_from(monkeypatch, builder, export, base)

    gate = builder._export_input_mass_gate(
        export,
        base,
        relative_tolerance=0.5,
        minimum_reference_total=1e9,
    )
    assert not gate.passed
    assert any("long_term_capital_gains" in f for f in gate.failures)
    # employment_income (unchanged) does not fail.
    assert not any("employment_income" in f for f in gate.failures)


def test_export_input_mass_gate_passes_against_certified_reference(monkeypatch) -> None:
    """#327: with the live-default reference, calibration gains are in-band.

    The export mass (capital gains scaled up toward SOI/CBO) is far above the
    raw base but ~equal to the certified live-default reference — so against the
    reference the gate passes, vindicating the 11/14 mis-referenced columns.
    """
    builder = _load_builder_module()

    export = _sentinel_frame("export")
    base = _sentinel_frame("base")
    reference = _sentinel_frame("reference")

    totals = {
        # export >> raw base (the +230% the raw-base gate flagged), but export
        # is within ±50% of the certified reference (per #327: -18.8%).
        id(export): {"long_term_capital_gains": 7.02e11},
        id(base): {"long_term_capital_gains": 2.12e11},
        id(reference): {"long_term_capital_gains": 8.64e11},
    }
    monkeypatch.setattr(builder, "_engine_input_variables", lambda: ())
    monkeypatch.setattr(
        builder,
        "us_input_mass_totals",
        lambda frame, columns=None: totals[id(frame)],
    )
    _expect_line_32_carriers_from(monkeypatch, builder, export, reference)

    gate = builder._export_input_mass_gate(
        export,
        base,
        relative_tolerance=0.5,
        minimum_reference_total=1e9,
        reference_frame=reference,
        reference_name="populace_us_2024.h5",
    )
    assert gate.passed, gate.failures


def test_export_input_mass_gate_still_fails_genuine_drift_vs_reference(
    monkeypatch,
) -> None:
    """#327: the loss/zeroing arm stays strict against the reference.

    A genuine #278 zeroing (a sparse selection dropping an untargeted input the
    reference carries) still fails even when the reference — not the raw base —
    is the yardstick.
    """
    builder = _load_builder_module()

    export = _sentinel_frame("export")
    base = _sentinel_frame("base")
    reference = _sentinel_frame("reference")

    totals = {
        # traditional_ira_contributions zeroed in the export (the #278 signature);
        # health_savings_account halved (drift beyond ±50% vs the reference).
        id(export): {
            "traditional_ira_contributions": 0.0,
            "health_savings_account_ald": 5.0e9,
        },
        id(base): {
            "traditional_ira_contributions": 3.0e10,
            "health_savings_account_ald": 1.4e10,
        },
        id(reference): {
            "traditional_ira_contributions": 3.1e10,
            "health_savings_account_ald": 1.38e10,
        },
    }
    monkeypatch.setattr(builder, "_engine_input_variables", lambda: ())
    monkeypatch.setattr(
        builder,
        "us_input_mass_totals",
        lambda frame, columns=None: totals[id(frame)],
    )
    _expect_line_32_carriers_from(monkeypatch, builder, export, reference)

    gate = builder._export_input_mass_gate(
        export,
        base,
        relative_tolerance=0.5,
        minimum_reference_total=1e9,
        reference_frame=reference,
        reference_name="populace_us_2024.h5",
    )
    assert not gate.passed
    assert any("traditional_ira_contributions" in f for f in gate.failures)
    assert any("health_savings_account_ald" in f for f in gate.failures)


def test_main_runs_cross_register_and_take_up_contract_preflights() -> None:
    """main() must call the cheap consistency preflights before source stages.

    microcosm#377 (register consistency) and microcosm#381 (take-up contract
    engine-drift) both abort a build in seconds when a register is stale. A
    regression that drops the preflight call would only surface after hours of
    source staging, so pin the wiring at the code-object level (these globals
    are looked up by name inside ``main``).
    """
    builder = _load_builder_module()
    code = builder._main.__code__
    called = set(code.co_names)
    for preflight in (
        "assert_release_input_coverage_manifest_current",
        "assert_take_up_contract_current",
        "assert_take_up_treatments_consistent",
    ):
        assert preflight in called, f"main() no longer calls {preflight}"
    # The register-consistency preflight is a gate battery site (microcosm#1585
    # item 11): main evaluates its entry, whose binding calls the gate.
    assert "us_national_register_consistency" in code.co_consts
    assert _national_battery_gate("us_national_register_consistency") == (
        "tool:us_register_consistency_gate"
    )


def _spm_state_frame(states: list[str], *, split_unit: bool = False):
    import numpy as np
    import pandas as pd

    from microcosm.frame import Frame, WeightKind, Weights
    from microcosm.frame.units import US_SCHEMA

    person_rows = []
    for index in range(len(states)):
        for member in range(2):
            person_rows.append(
                {
                    "person_id": index * 10 + member,
                    "person_household_id": index,
                    # A split unit wires its second member to another
                    # household (and so another state) to hit the guard.
                    "person_spm_unit_id": (
                        (index + 1) % len(states)
                        if split_unit and index == 0 and member == 1
                        else index
                    ),
                    "person_tax_unit_id": index,
                    "person_family_id": index,
                    "person_marital_unit_id": index * 10 + member,
                    "age": 40,
                }
            )
    person = pd.DataFrame(person_rows)
    ids = np.arange(len(states), dtype="int64")
    tables = {
        "person": person,
        "household": pd.DataFrame({"household_id": ids, "state_fips": states}),
        "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
        "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
        "family": pd.DataFrame({"family_id": ids}),
        "marital_unit": pd.DataFrame(
            {"marital_unit_id": person["person_marital_unit_id"].to_numpy()}
        ),
    }
    return Frame(
        tables,
        US_SCHEMA,
        {
            "household": Weights(
                values=np.ones(len(states), dtype=np.float64),
                kind=WeightKind.DESIGN,
            )
        },
    )


def test_spm_unit_state_fips_routes_through_persons() -> None:
    """SPM-unit state codes come via the person linkage, not broadcast().

    Build M's sparse run died calling ``frame.broadcast(..., to="spm_unit")``
    — the Frame API only broadcasts to persons, and the SNAP state take-up
    path (a coverage-campaign restoration) had never run at full scale. The
    helper now routes household state through persons and collapses per SPM
    unit, failing closed if a unit ever spans two states.
    """

    builder = _load_builder_module()
    frame = _spm_state_frame(["06", "36"])
    aligned = builder._spm_unit_state_fips(frame)
    assert list(aligned) == ["06", "36"]

    with pytest.raises(ValueError, match="span multiple state"):
        builder._spm_unit_state_fips(_spm_state_frame(["06", "36"], split_unit=True))


def test_release_h5_write_sits_between_batched_raise_and_smoke() -> None:
    """microcosm#443: #437 dropped release_engine.write_dataset(...) while
    inserting the batched pre-export raise, so the smoke gate scored a stale
    artifact from a prior run (and the manifest would have sha-pinned it).
    Pin main()'s ordering contract at the AST level until the green-path
    main() harness exists: exactly one export H5 write, strictly after the
    single batched pre-export raise and before the reform-coverage smoke
    reads dataset_path."""
    import ast
    import inspect

    builder = _load_builder_module()
    source = inspect.getsource(builder._main)
    tree = ast.parse(source)

    # The smoke runs in certification, from the build record, which pins
    # the written H5 by digest (microcosm#1585 item 11, PR 4a): the build
    # writes the H5, then the record, and certification scores that file.
    certify_smokes = _calls_named(
        _builder_function(builder, "_certify_us_build"), "us_reform_coverage_smoke_gate"
    )
    assert len(certify_smokes) == 1, certify_smokes
    assert '"dataset": artifact_root / dataset_filename' in inspect.getsource(
        builder._us_build_record
    )
    # A certified-tier build records its batched refusal and raises it only
    # once its record is written; certification refuses the record
    # (microcosm#1585 item 11, PR 4a). The build never raises it before the
    # write, so the H5 always exists for evaluation.
    batched_raises: list[int] = []
    writes: list[int] = []
    smokes: list[int] = []
    final_raises = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Raise) and ast.unparse(node) == "raise build_refusal"
    ]
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == "build_refusal"
            and "terminal_gate_failures" in (ast.get_source_segment(source, node) or "")
        ):
            batched_raises.append(node.lineno)
        elif isinstance(node, ast.Call):
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", None)
            )
            if name == "write_dataset":
                writes.append(node.lineno)
            elif name == "_write_us_build_record":
                smokes.append(node.lineno)

    # The batched refusal is made before the H5 write and restated once the
    # written file's checks have run, so it names what they fail too
    # (microcosm#1585 item 11, PR 4a).
    assert len(batched_raises) == 2, batched_raises
    refusal, restated = sorted(batched_raises)
    assert len(writes) == 1, (
        "main() must write the export H5 exactly once; the smoke gate and "
        f"release manifest read that file (microcosm#443). Found: {writes}"
    )
    assert len(smokes) == 1, smokes
    assert len(final_raises) == 1, final_raises
    assert refusal < writes[0] < restated < smokes[0] < final_raises[0], (
        "Ordering contract violated: batched pre-export refusal "
        f"(line {refusal}) < H5 write ({writes[0]}) < restated refusal "
        f"({restated}) < build record ({smokes[0]}) < its raise "
        f"({final_raises[0]}) must hold so a gate-failed build leaves its H5 "
        "and record and the smoke scores the just-written file."
    )


def test_selection_mass_protection_specs_measure_locked_source_mass(
    small_frame,
) -> None:
    """microcosm#445: the protection target's value is the base pool's own
    locked-source mass at base weights, measured at build time — and it rides
    the standard policyengine_variable materializer contract so both the
    fresh-materialize and checkpoint-reload paths compile it."""
    builder = _load_builder_module()

    (spec,) = builder._selection_mass_protection_specs(small_frame, ("income",))

    assert spec.name == "selection_mass_protection.income"
    assert spec.measure == "selection_mass_protection.income"
    assert spec.entity == "household"
    assert spec.value == 100.0 * 1000 + 250.0 * 2000 + 50.0 * 2000
    assert spec.metadata["materializer"] == "policyengine_variable"
    assert spec.metadata["measure_mode"] == "sum"
    assert spec.metadata["base_variable"] == "income"
    assert spec.metadata["target_role"] == "selection_mass_protection"
    assert spec.metadata["protected_entity"] == "person"
    assert spec.metadata["base_pool_carriers"] == "3"
    assert spec.metadata["issue"] == "PolicyEngine/microcosm#445"
    assert not spec.signed


def test_selection_mass_protection_specs_fail_closed(small_frame) -> None:
    builder = _load_builder_module()

    with pytest.raises(RuntimeError, match="absent from every entity table"):
        builder._selection_mass_protection_specs(small_frame, ("keogh_missing",))

    zeroed = small_frame.table("person").copy()
    zeroed["income"] = 0.0
    frame = Frame(
        {"person": zeroed, "household": small_frame.table("household").copy()},
        small_frame.schema,
        {"household": small_frame.weights_for("household")},
        small_frame.strata,
    )
    with pytest.raises(RuntimeError, match="no nonzero carriers"):
        builder._selection_mass_protection_specs(frame, ("income",))


def test_checkpoint_identity_protection_key_and_stale_checkpoint_miss(
    monkeypatch, tmp_path, small_frame
) -> None:
    """microcosm#445: unprotected runs keep their legacy identity (digest
    bit-identical — the dense arm's warm checkpoints must stay valid), and a
    protected run MISSES a column-less legacy checkpoint instead of loading
    it (a load would silently drop the protection spec, because
    _compile_materialized_target_registry keeps only specs whose measures
    are a staged household column or a stored target row)."""
    builder = _load_builder_module()
    monkeypatch.setattr(builder, "US_SCHEMA", small_frame.schema)

    common = dict(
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
    legacy = builder._target_frame_checkpoint_identity(**common)
    default_kwarg = builder._target_frame_checkpoint_identity(
        **common, selection_mass_protections=()
    )
    protected = builder._target_frame_checkpoint_identity(
        **common, selection_mass_protections=("keogh_distributions",)
    )

    assert "selection_mass_protections" not in legacy
    assert builder._target_frame_checkpoint_digest(
        default_kwarg
    ) == builder._target_frame_checkpoint_digest(legacy)
    assert protected["selection_mass_protections"] == ["keogh_distributions"]

    # microcosm#507/#508: a retry whose frozen SSI assignment differs (the
    # --ssi-take-up-prior-weight-basis path) must MISS the previous
    # attempt's checkpoint — otherwise the solve runs on stale SSI rows
    # while the export ships fresh ones (split-brain certification).
    retried = builder._target_frame_checkpoint_identity(
        **{**common, "ssi_take_up_assignment_sha256": "ssi-flags-sha-retry"}
    )
    assert legacy["ssi_take_up_assignment_sha256"] == "ssi-flags-sha"
    assert builder._target_frame_checkpoint_digest(
        retried
    ) != builder._target_frame_checkpoint_digest(legacy)
    assert builder._target_frame_checkpoint_digest(
        protected
    ) != builder._target_frame_checkpoint_digest(legacy)

    path = tmp_path / "target_frame_checkpoint.h5"
    builder._write_target_frame_checkpoint(
        path,
        rows=_checkpoint_rows(small_frame),
        household_weights=small_frame.weights_for("household"),
        identity=legacy,
        compilation={"declared_targets": 0},
        build_commit="fixture-commit",
    )
    assert (
        builder._read_target_frame_checkpoint(
            path, base_frame=small_frame, identity=protected, target_specs=()
        )
        is None
    )


def test_checkpoint_identity_tracks_selection_and_rejects_prefix_shape(
    monkeypatch, tmp_path, small_frame
) -> None:
    """A frozen-support change invalidates the checkpoint identity.

    The assignment digest hashes positional flags, priors, and provenance,
    but two same-length supports can share those flag bytes. The selected
    source identities therefore remain an independent checkpoint input, and
    even the full-pool ``None`` value must reject a pre-fix identity that
    omitted the key entirely.
    """

    builder = _load_builder_module()
    monkeypatch.setattr(builder, "US_SCHEMA", small_frame.schema)
    common = {
        "base_dataset_sha256": "base-sha",
        "policyengine_us_version": "1.2.3",
        "seed": 0,
        "target_period": builder.PERIOD,
        "target_registry_version": "registry-sha",
        "weeks_unemployed_source_sha256": "weeks-source-sha",
        "congressional_district_vintage_crosswalk_sha256": None,
        "ssi_take_up_assignment_sha256": "ssi-flags-sha",
        "staged_frame_sha256": "staged-frame-sha",
    }
    full_pool = builder._target_frame_checkpoint_identity(
        **common, selection_identities_sha256=None
    )
    selected = builder._target_frame_checkpoint_identity(
        **common, selection_identities_sha256="cd" * 32
    )
    selected_other = builder._target_frame_checkpoint_identity(
        **common, selection_identities_sha256="ef" * 32
    )
    digest = builder._target_frame_checkpoint_digest
    assert digest(full_pool) != digest(selected)
    assert digest(selected) != digest(selected_other)

    prefix_shape = {
        key: value
        for key, value in full_pool.items()
        if key != "selection_identities_sha256"
    }
    path = tmp_path / "target_frame_checkpoint.h5"
    builder._write_target_frame_checkpoint(
        path,
        rows=_checkpoint_rows(small_frame),
        household_weights=small_frame.weights_for("household"),
        identity=prefix_shape,
        compilation={},
        build_commit="fixture-commit",
    )
    assert (
        builder._read_target_frame_checkpoint(
            path,
            base_frame=small_frame,
            identity=full_pool,
            target_specs=(),
        )
        is None
    )


def _table_1_4_diagnostic(builder, name: str, target: float, final: float):
    return SimpleNamespace(
        name=f"{name}@{builder.PERIOD}",
        target=target,
        initial_estimate=target,
        final_estimate=final,
        relative_error=(final - target) / target,
    )


def test_release_gate_failures_block_table_1_4_dollar_breaches() -> None:
    builder = _load_builder_module()
    breached = (
        # The live Build M defect pair (microcosm#462): +634.8% on the
        # capital-gain-distributions dollar row, -25.6% on net capital gains.
        _table_1_4_diagnostic(
            builder,
            "irs_soi.ty2023.table_1_4.all.capital_gain_distributions_amount",
            10_155_465_319.0,
            74_617_447_202.0,
        ),
        _table_1_4_diagnostic(
            builder,
            "irs_soi.ty2023.table_1_4.all.net_capital_gains_amount",
            1_270_864_366_489.0,
            945_431_772_792.0,
        ),
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder) + breached,
        initial_loss=10.0,
        final_loss=5.0,
    )

    failures = builder._release_gate_failures(result, {"dropped_target_names": []})

    assert len(failures) == 2
    assert all(
        failure.startswith("SOI Table 1.4 national dollar fit failed: ")
        for failure in failures
    )
    joined = "\n".join(failures)
    assert "capital_gain_distributions_amount@2024" in joined
    assert "net_capital_gains_amount@2024" in joined
    assert "6.3475" in joined


def test_release_gate_failures_block_table_1_4_row_outside_irs_prefix() -> None:
    builder = _load_builder_module()
    adversarial = _table_1_4_diagnostic(
        builder,
        "other.table_1_4.all.bad_amount",
        100.0,
        200.0,
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder) + (adversarial,),
        initial_loss=10.0,
        final_loss=5.0,
    )

    failures = builder._release_gate_failures(result, {"dropped_target_names": []})

    assert failures == [
        "SOI Table 1.4 national dollar fit failed: "
        "other.table_1_4.all.bad_amount@2024: relative_error=1 exceeds 0.25 "
        "for SOI Pub 1304 Table 1.4 national dollar rows "
        "(soi_table_1_4_national_dollar_rows); target=100.0, "
        "final_estimate=200.0."
    ]


def test_release_gate_failures_require_recorded_table_1_4_relative_error() -> None:
    builder = _load_builder_module()
    adversarial = SimpleNamespace(
        name=(f"irs_soi.ty2023.table_1_4.all.adversarial_amount@{builder.PERIOD}"),
        target=100.0,
        initial_estimate=100.0,
        final_estimate=100.0,
        relative_error=None,
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder) + (adversarial,),
        initial_loss=10.0,
        final_loss=5.0,
    )

    failures = builder._release_gate_failures(result, {"dropped_target_names": []})

    assert failures == [
        "SOI Table 1.4 national dollar fit failed: "
        "irs_soi.ty2023.table_1_4.all.adversarial_amount@2024: "
        "missing recorded relative_error; the publish contract requires a "
        "numeric value."
    ]


def test_release_gate_failures_ignore_table_1_4_returns_rows() -> None:
    builder = _load_builder_module()
    # A wildly-missed returns (count) row is outside the dollar blanket: the
    # live Build M estate_trust_net_loss_returns row landed at +495.9% and is
    # a distinct defect class, not this gate's scope.
    returns_row = _table_1_4_diagnostic(
        builder,
        "irs_soi.ty2023.table_1_4.all.estate_trust_net_loss_returns",
        36_592.0,
        218_052.0,
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=_passing_critical_diagnostics(builder) + (returns_row,),
        initial_loss=10.0,
        final_loss=5.0,
    )

    assert builder._release_gate_failures(result, {"dropped_target_names": []}) == []


def test_release_gate_failures_require_a_table_1_4_dollar_surface() -> None:
    builder = _load_builder_module()
    without_table_1_4 = tuple(
        diagnostic
        for diagnostic in _passing_critical_diagnostics(builder)
        if ".table_1_4." not in diagnostic.name
    )
    result = SimpleNamespace(
        skipped=(),
        diagnostics=without_table_1_4,
        initial_loss=10.0,
        final_loss=5.0,
    )

    failures = builder._release_gate_failures(result, {"dropped_target_names": []})

    assert any("soi_table_1_4_national_dollar_rows" in failure for failure in failures)


def test_qrf_imputed_source_outputs_come_from_the_stage_manifest() -> None:
    builder = _load_builder_module()

    outputs = builder._qrf_imputed_source_outputs()

    assert "non_sch_d_capital_gains" in outputs
    assert "taxable_interest_income" in outputs
    assert len(outputs) >= 60
    # The capital_gain_distributions stage is a share split, not a QRF fit.
    assert "schedule_d_capital_gain_distributions" not in outputs


def _qrf_export_frame(builder, non_sch_d_values: np.ndarray) -> Frame:
    n = int(non_sch_d_values.size)
    ids = np.arange(1, n + 1, dtype="int64")
    taxable_interest = np.zeros(n)
    taxable_interest[: n // 2] = 1_000.0
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_tax_unit_id": ids,
            "person_spm_unit_id": ids,
            "person_family_id": ids,
            "person_marital_unit_id": ids,
            "non_sch_d_capital_gains": non_sch_d_values,
            "taxable_interest_income": taxable_interest,
        }
    )
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame({"household_id": ids}),
            "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
        },
        builder.US_SCHEMA,
        {
            "household": builder.Weights(
                values=np.ones(n),
                kind=WeightKind.DESIGN,
            )
        },
    )


def test_qrf_tail_concentration_gate_flags_the_build_m_point_mass() -> None:
    builder = _load_builder_module()
    # 500 carriers of 12,000 person records (4.2% — sparse); the top 100 carry
    # the repeated $594,484 donor ceiling, ~98% of the weighted mass.
    values = np.zeros(12_000)
    values[:100] = 594_484.0
    values[100:500] = 2_979.0

    gate, surface = builder._qrf_tail_concentration_gate(
        _qrf_export_frame(builder, values)
    )

    assert not gate.passed
    assert any("non_sch_d_capital_gains" in line for line in gate.failures)
    assert surface["checked_sparse_columns"] == ["non_sch_d_capital_gains"]
    assert "taxable_interest_income" in surface["dense_columns"]
    assert "short_term_capital_gains" in surface["absent_columns"]


def test_qrf_tail_concentration_gate_passes_dispersed_sparse_mass() -> None:
    builder = _load_builder_module()
    values = np.zeros(12_000)
    values[:500] = 2_979.0

    gate, _ = builder._qrf_tail_concentration_gate(_qrf_export_frame(builder, values))

    assert gate.passed


# --- Single-record concentration: reported beside the gate, never graded ---

#: The gate's details keys before the single-record diagnostic. The
#: diagnostic lives in the surface, so the details keep exactly these.
_TAIL_GATE_DETAIL_KEYS = {
    "columns_checked",
    "top_k",
    "max_top_share",
    "min_nonzero_records",
    "top_share",
    "carrier_counts",
    "thin_columns",
    "reviewed_exclusions",
    "stale_exclusions",
    "dormant_exclusions",
}


def _qrf_person_frame(
    builder,
    columns: dict[str, np.ndarray],
    household_weights: np.ndarray,
    *,
    household_columns: dict[str, np.ndarray] | None = None,
    tax_unit_weights: np.ndarray | None = None,
) -> Frame:
    n = int(household_weights.size)
    ids = np.arange(1, n + 1, dtype="int64")
    person = pd.DataFrame(
        {
            "person_id": ids,
            "person_household_id": ids,
            "person_tax_unit_id": ids,
            "person_spm_unit_id": ids,
            "person_family_id": ids,
            "person_marital_unit_id": ids,
            **columns,
        }
    )
    weights = {
        "household": builder.Weights(
            values=np.asarray(household_weights, dtype=np.float64),
            kind=WeightKind.DESIGN,
        )
    }
    if tax_unit_weights is not None:
        weights["tax_unit"] = builder.Weights(
            values=np.asarray(tax_unit_weights, dtype=np.float64),
            kind=WeightKind.DESIGN,
        )
    return Frame(
        {
            "person": person,
            "household": pd.DataFrame(
                {"household_id": ids, **(household_columns or {})}
            ),
            "tax_unit": pd.DataFrame({"tax_unit_id": ids}),
            "spm_unit": pd.DataFrame({"spm_unit_id": ids}),
            "family": pd.DataFrame({"family_id": ids}),
            "marital_unit": pd.DataFrame({"marital_unit_id": ids}),
        },
        builder.US_SCHEMA,
        weights,
    )


def _single_record_fixture(builder) -> tuple[Frame, np.ndarray]:
    """One record carries 57% of a checked column whose gate passes.

    ``non_sch_d_capital_gains``: 500 carriers of 12,000 records. Record 0 has
    weight 2 and value $1M, so mass $2M of $3,486,521 (57.4%); the top 100
    carry 65.8%, under the 0.75 threshold. ``taxable_interest_income`` is
    dense, ``casualty_loss`` thin (10 carriers), ``estate_income`` all zero,
    ``business_is_sstb`` boolean, and ``short_term_capital_gains`` absent.
    """
    n = 12_000
    weights = np.ones(n)
    weights[0] = 2.0
    non_sch_d = np.zeros(n)
    non_sch_d[:500] = 2_979.0
    non_sch_d[0] = 1_000_000.0
    interest = np.zeros(n)
    interest[: n // 2] = 1_000.0
    interest[1] = 50_000.0
    casualty = np.zeros(n)
    casualty[100:110] = 500.0
    frame = _qrf_person_frame(
        builder,
        {
            "non_sch_d_capital_gains": non_sch_d,
            "taxable_interest_income": interest,
            "casualty_loss": casualty,
            "estate_income": np.zeros(n),
            "business_is_sstb": np.zeros(n, dtype=bool),
        },
        weights,
    )
    return frame, weights


def test_qrf_tail_surface_reports_the_largest_single_record() -> None:
    builder = _load_builder_module()
    frame, weights = _single_record_fixture(builder)

    gate, surface = builder._qrf_tail_concentration_gate(frame)

    # The measurement leaves the gate as it was: it passes and carries only
    # its own detail keys.
    assert gate.passed
    assert set(gate.details) == _TAIL_GATE_DETAIL_KEYS
    sparse = ["casualty_loss", "estate_income", "non_sch_d_capital_gains"]
    direct = tail_concentration_gate(
        {column: frame.table("person")[column].to_numpy() for column in sparse},
        {column: weights for column in sparse},
        top_k=builder.US_QRF_TAIL_CONCENTRATION_TOP_K,
        max_top_share=builder.US_QRF_TAIL_CONCENTRATION_MAX_TOP_SHARE,
        min_nonzero_records=builder.US_QRF_TAIL_CONCENTRATION_MIN_NONZERO_RECORDS,
    )
    assert gate.details == direct.details
    assert surface["checked_sparse_columns"] == sparse

    block = surface["single_record_concentration"]
    assert block["top_k"] == 100
    assert block["unmeasured"] == {}
    # The surface measures every numeric output, dense and thin ones included.
    assert (
        set(block["columns"])
        == set(surface["nonzero_shares"])
        == {
            *sparse,
            "taxable_interest_income",
        }
    )
    columns = block["columns"]
    assert columns["non_sch_d_capital_gains"] == {
        "carriers": 500,
        "top_1_share": pytest.approx(2_000_000.0 / 3_486_521.0),
        "top_1_weight": 2.0,
        "top_k_share": gate.details["top_share"]["non_sch_d_capital_gains"],
    }
    assert gate.details["top_share"]["non_sch_d_capital_gains"] == pytest.approx(
        2_294_921.0 / 3_486_521.0
    )
    assert columns["taxable_interest_income"] == {
        "carriers": 6_000,
        # Record 0 (weight 2) carries $2,000 here: 5,998 x $1,000 + $2,000
        # + $50,000, and the top 100 are $50,000 + $2,000 + 98 x $1,000.
        "top_1_share": pytest.approx(50_000.0 / 6_050_000.0),
        "top_1_weight": 1.0,
        "top_k_share": pytest.approx(150_000.0 / 6_050_000.0),
    }
    assert columns["casualty_loss"] == {
        "carriers": 10,
        "top_1_share": pytest.approx(0.1),
        "top_1_weight": 1.0,
        "top_k_share": 1.0,
    }
    # The surface reports a zero-mass column and never divides by its mass.
    assert columns["estate_income"] == {
        "carriers": 0,
        "top_1_share": None,
        "top_1_weight": None,
        "top_k_share": None,
    }


def test_qrf_tail_evidence_file_carries_the_single_record_block(tmp_path) -> None:
    builder = _load_builder_module()
    frame, _ = _single_record_fixture(builder)
    _, surface = builder._qrf_tail_concentration_gate(frame)
    failures: list[str] = []

    _record_qrf_tail(
        builder, tmp_path, frame, register=None, allow=False, failures=failures
    )

    assert failures == []

    def refuse(constant: str) -> None:
        raise AssertionError(f"non-finite {constant} in the evidence file")

    payload = json.loads(
        (tmp_path / "qrf_tail_concentration.json").read_text(),
        parse_constant=refuse,
    )
    assert payload["surface"]["single_record_concentration"] == json.loads(
        json.dumps(surface["single_record_concentration"])
    )
    assert set(payload["tail_concentration"]["details"]) == _TAIL_GATE_DETAIL_KEYS


def test_a_dense_output_with_unresolvable_weights_is_unmeasured_not_fatal() -> None:
    """Weighted on two group entities, person weights do not resolve. The gate
    never resolves weights for a dense output, so neither may its measurement
    fail the run; a sparse person output still raises, as it always did."""
    builder = _load_builder_module()
    n = 12_000
    interest = np.zeros(n)
    interest[: n // 2] = 1_000.0
    auto_loans = np.zeros(n)
    auto_loans[:500] = 4_000.0
    frame = _qrf_person_frame(
        builder,
        {"taxable_interest_income": interest},
        np.ones(n),
        household_columns={"auto_loan_balance": auto_loans},
        tax_unit_weights=np.ones(n),
    )

    gate, surface = builder._qrf_tail_concentration_gate(frame)

    assert gate.passed
    assert surface["dense_columns"] == ["taxable_interest_income"]
    assert surface["checked_sparse_columns"] == ["auto_loan_balance"]
    block = surface["single_record_concentration"]
    assert set(block["columns"]) == {"auto_loan_balance"}
    assert block["columns"]["auto_loan_balance"]["top_1_share"] == pytest.approx(
        1 / 500
    )
    assert set(block["unmeasured"]) == {"taxable_interest_income"}
    assert block["unmeasured"]["taxable_interest_income"].startswith(
        "ValueError: Cannot resolve person-level weights"
    )

    sparse_person = np.zeros(n)
    sparse_person[:500] = 2_979.0
    broken = _qrf_person_frame(
        builder,
        {"taxable_interest_income": interest, "casualty_loss": sparse_person},
        np.ones(n),
        tax_unit_weights=np.ones(n),
    )
    with pytest.raises(ValueError, match="Cannot resolve person-level weights"):
        builder._qrf_tail_concentration_gate(broken)


class _WeightResolutionSpy:
    """An export frame that records each entity whose weights it resolves.

    For ``entity`` it raises ``error``, or returns ``values`` as the weights,
    in place of the frame's own; every other attribute is the frame's.
    """

    def __init__(
        self,
        frame: Frame,
        entity: str | None = None,
        *,
        error: Exception | None = None,
        values: np.ndarray | None = None,
    ) -> None:
        self._frame = frame
        self._entity = entity
        self._error = error
        self._values = values
        self.resolved: list[str] = []

    def __getattr__(self, name: str):
        return getattr(self._frame, name)

    def resolve_weights(self, entity: str):
        self.resolved.append(entity)
        if entity == self._entity and self._error is not None:
            raise self._error
        if entity == self._entity and self._values is not None:
            return SimpleNamespace(values=self._values)
        return self._frame.resolve_weights(entity)


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (
            {"error": RuntimeError("weight store offline")},
            "RuntimeError: weight store offline",
        ),
        (
            {"values": np.array([object()] * 12_000, dtype=object)},
            "TypeError: ",
        ),
        (
            {"values": np.ones(11_999)},
            "ValueError: values and weights must align, got 12000 values vs "
            "11999 weights.",
        ),
    ],
    ids=["resolution-raises", "weights-not-numbers", "weights-misaligned"],
)
def test_any_error_measuring_a_dense_output_lands_under_unmeasured(
    failure, reason
) -> None:
    """Review N1: the gate never weighs a dense output, so no error from
    measuring one may fail the run, whatever its type or its source."""
    builder = _load_builder_module()
    n = 12_000
    interest = np.zeros(n)
    interest[: n // 2] = 1_000.0
    auto_loans = np.zeros(n)
    auto_loans[:500] = 4_000.0
    frame = _WeightResolutionSpy(
        _qrf_person_frame(
            builder,
            {"taxable_interest_income": interest},
            np.ones(n),
            household_columns={"auto_loan_balance": auto_loans},
        ),
        "person",
        **failure,
    )

    gate, surface = builder._qrf_tail_concentration_gate(frame)

    assert gate.passed
    assert surface["dense_columns"] == ["taxable_interest_income"]
    assert surface["checked_sparse_columns"] == ["auto_loan_balance"]
    block = surface["single_record_concentration"]
    assert set(block["columns"]) == {"auto_loan_balance"}
    assert set(block["unmeasured"]) == {"taxable_interest_income"}
    assert block["unmeasured"]["taxable_interest_income"].startswith(reason)
    # The sparse output's measurement reuses the weights the gate loop
    # resolved, so the frame resolves the household's weights once; the dense
    # output's measurement then asks for the person's.
    assert frame.resolved == ["household", "person"]


class _StrRaisesError(Exception):
    def __str__(self) -> str:
        raise RuntimeError("str failed")


class _FormatRaisesError(Exception):
    def __format__(self, spec: str) -> str:
        raise LookupError("format failed")


class _NameRaisesMeta(type):
    @property
    def __name__(cls) -> str:
        raise OSError("name failed")


class _NameRaisesError(Exception, metaclass=_NameRaisesMeta):
    pass


def test_a_dense_output_whose_error_cannot_print_itself_is_unmeasured() -> None:
    """Review G-1: resolving a dense output's weights raises an error whose
    ``__str__`` raises. Formatting the reason must not raise in its turn: the
    gate passes, and the output goes under ``unmeasured`` with the type's
    name."""
    builder = _load_builder_module()
    n = 12_000
    interest = np.zeros(n)
    interest[: n // 2] = 1_000.0
    auto_loans = np.zeros(n)
    auto_loans[:500] = 4_000.0
    frame = _WeightResolutionSpy(
        _qrf_person_frame(
            builder,
            {"taxable_interest_income": interest},
            np.ones(n),
            household_columns={"auto_loan_balance": auto_loans},
        ),
        "person",
        error=_StrRaisesError(),
    )

    gate, surface = builder._qrf_tail_concentration_gate(frame)

    assert gate.passed
    block = surface["single_record_concentration"]
    assert set(block["columns"]) == {"auto_loan_balance"}
    assert block["unmeasured"] == {
        "taxable_interest_income": "_StrRaisesError: unprintable error"
    }


@pytest.mark.parametrize(
    ("error_type", "reason"),
    [
        (ValueError, "ValueError: weights do not align"),
        (_StrRaisesError, "_StrRaisesError: unprintable error"),
        (_FormatRaisesError, "_FormatRaisesError: unprintable error"),
        (_NameRaisesError, "unprintable error"),
    ],
    ids=["prints", "str-raises", "format-raises", "type-name-raises"],
)
def test_a_single_record_unmeasured_reason_never_raises(error_type, reason) -> None:
    """Review G-1: the reason is the error's type and text; an error whose
    text cannot format keeps its type's name, and one whose type cannot name
    itself keeps the fixed text.

    The test takes the error's class and builds the instance inside the call:
    pytest prints a failing test's arguments with ``reprlib``, which reads
    ``type(argument).__name__`` and so cannot print a ``_NameRaisesError``.
    """
    builder = _load_builder_module()

    assert builder._unmeasured_reason(error_type("weights do not align")) == reason


def test_a_single_record_unmeasured_reason_is_total() -> None:
    """For every error the strategies build, the reason is the text the error
    can still give, and no ``Exception`` leaves the helper. Each of
    ``__str__``, ``__format__`` and the type's ``__name__`` either works or
    raises a drawn ``Exception``, and ``__str__`` may return a number. The
    reason is the type's name and the text, then the type's name with
    ``unprintable error``, then ``unprintable error`` alone."""
    builder = _load_builder_module()
    raised = st.sampled_from(
        [
            ArithmeticError,
            AttributeError,
            KeyError,
            MemoryError,
            OSError,
            RecursionError,
            RuntimeError,
            StopIteration,
            TypeError,
            ValueError,
        ]
    )
    works_or_raises = st.one_of(st.none(), raised)

    @hypothesis.settings(max_examples=200, deadline=None, database=None)
    @hypothesis.given(
        text=st.text(max_size=20),
        str_raises=works_or_raises,
        str_returns_a_number=st.booleans(),
        format_raises=works_or_raises,
        name_raises=works_or_raises,
    )
    def check(
        text, str_raises, str_returns_a_number, format_raises, name_raises
    ) -> None:
        def broken_str(self):
            if str_raises is not None:
                raise str_raises("str failed")
            return 7

        def broken_format(self, spec):
            raise format_raises("format failed")

        def broken_name(cls):
            raise name_raises("name failed")

        methods: dict[str, object] = {}
        if str_raises is not None or str_returns_a_number:
            methods["__str__"] = broken_str
        if format_raises is not None:
            methods["__format__"] = broken_format
        meta_methods: dict[str, object] = {}
        if name_raises is not None:
            meta_methods["__name__"] = property(broken_name)
        meta = type("DrawnMeta", (type,), meta_methods)
        error_type = meta("DrawnError", (Exception,), methods)

        reason = builder._unmeasured_reason(error_type(text))

        if name_raises is not None:
            assert reason == "unprintable error"
        elif methods:
            assert reason == "DrawnError: unprintable error"
        else:
            assert reason == f"DrawnError: {text}"

    check()


class _TableSpy:
    """An export frame that records each table it hands out.

    Once ``offline`` is set, asking for a table raises; every other attribute
    is the frame's.
    """

    def __init__(self, frame: Frame) -> None:
        self._frame = frame
        self.offline = False
        self.tables_read: list[str] = []

    def __getattr__(self, name: str):
        return getattr(self._frame, name)

    def table(self, entity: str):
        self.tables_read.append(entity)
        if self.offline:
            raise RuntimeError("frame offline")
        return self._frame.table(entity)


def test_a_dense_output_the_frame_cannot_give_again_is_unmeasured_not_fatal() -> None:
    """Review G-2: the gate loop stores no dense output's values, so the
    measurement reads a dense column from the frame again, after the gate. A
    frame that fails then leaves the gate's verdict alone: the dense output
    goes under ``unmeasured`` and the sparse one keeps its measurement."""
    builder = _load_builder_module()
    n = 12_000
    interest = np.zeros(n)
    interest[: n // 2] = 1_000.0
    auto_loans = np.zeros(n)
    auto_loans[:500] = 4_000.0
    frame = _TableSpy(
        _qrf_person_frame(
            builder,
            {"taxable_interest_income": interest},
            np.ones(n),
            household_columns={"auto_loan_balance": auto_loans},
        )
    )
    shared_gate = builder.tail_concentration_gate

    def gate_then_offline(*args, **kwargs):
        result = shared_gate(*args, **kwargs)
        frame.offline = True
        return result

    builder.tail_concentration_gate = gate_then_offline

    gate, surface = builder._qrf_tail_concentration_gate(frame)

    assert gate.passed
    assert surface["dense_columns"] == ["taxable_interest_income"]
    # The loop reads each output's table once; the measurement asks for the
    # dense output's table again.
    assert frame.tables_read == ["household", "person", "person"]
    block = surface["single_record_concentration"]
    assert set(block["columns"]) == {"auto_loan_balance"}
    assert block["unmeasured"] == {
        "taxable_interest_income": "RuntimeError: frame offline"
    }


def test_a_dense_output_stored_as_text_is_measured_as_the_gate_loop_read_it() -> None:
    """Review G-2: the measurement converts a dense column as the gate loop
    does, so an entry that is no number counts as zero in both. The column
    holds text and one missing entry: 6,000 entries read ``"0"``, and of the
    other 6,000 one is not a number and one is missing. The loop counts 5,998
    nonzero records, and the measurement finds the same 5,998 carriers."""
    builder = _load_builder_module()
    n = 12_000
    interest = np.array(["0"] * n, dtype=object)
    interest[: n // 2] = "1000"
    interest[1] = "50000"
    interest[2] = "not a number"
    interest[3] = None
    frame = _TableSpy(
        _qrf_person_frame(builder, {"taxable_interest_income": interest}, np.ones(n))
    )

    gate, surface = builder._qrf_tail_concentration_gate(frame)

    assert gate.passed
    assert surface["dense_columns"] == ["taxable_interest_income"]
    assert surface["nonzero_records"] == {"taxable_interest_income": 5_998}
    assert frame.tables_read == ["person", "person"]
    block = surface["single_record_concentration"]
    assert block["unmeasured"] == {}
    # 5,997 records of $1,000 and one of $50,000, at weight 1.
    assert block["columns"] == {
        "taxable_interest_income": {
            "carriers": 5_998,
            "top_1_share": pytest.approx(50_000.0 / 6_047_000.0),
            "top_1_weight": 1.0,
            "top_k_share": pytest.approx(149_000.0 / 6_047_000.0),
        }
    }


def test_a_dense_output_is_measured_at_float64_as_the_gate_loop_read_it() -> None:
    """Review G-2: the measurement rereads a dense column as float64, the
    type the gate loop read it at. The block equals the shared measurement on
    the column's float64 values, with no tolerance. 0.1 is not a float32
    number, so a float32 reread would move both shares."""
    builder = _load_builder_module()
    n = 12_000
    interest = np.zeros(n)
    interest[: n // 2] = 0.1
    interest[1] = 50_000.0
    frame = _qrf_person_frame(
        builder, {"taxable_interest_income": interest}, np.ones(n)
    )

    gate, surface = builder._qrf_tail_concentration_gate(frame)

    assert gate.passed
    assert surface["dense_columns"] == ["taxable_interest_income"]
    block = surface["single_record_concentration"]
    assert block["unmeasured"] == {}
    assert block["columns"] == {
        "taxable_interest_income": single_record_concentration(
            interest, np.ones(n), top_k=builder.US_QRF_TAIL_CONCENTRATION_TOP_K
        )
    }


def test_a_misaligned_sparse_output_fails_with_the_gates_own_message() -> None:
    """Review N2: misaligned weights on a sparse output raise the gate's error,
    which names the column, because no measurement runs before the gate."""
    builder = _load_builder_module()
    n = 12_000
    casualty = np.zeros(n)
    casualty[:500] = 2_979.0
    frame = _WeightResolutionSpy(
        _qrf_person_frame(builder, {"casualty_loss": casualty}, np.ones(n)),
        "person",
        values=np.ones(n - 1),
    )

    with pytest.raises(ValueError) as raised:
        builder._qrf_tail_concentration_gate(frame)

    assert str(raised.value) == (
        "casualty_loss: values and weights must align, got 12000 values vs "
        "11999 weights."
    )


def test_no_measurement_runs_before_the_gate_raises() -> None:
    """A sparse household output's weights do not align with its values, and
    a dense person output waits for its measurement. The gate raises its own
    message, and the frame has resolved the household's weights only: the
    measurement, which would resolve the person's, has not run."""
    builder = _load_builder_module()
    n = 12_000
    interest = np.zeros(n)
    interest[: n // 2] = 1_000.0
    auto_loans = np.zeros(n)
    auto_loans[:500] = 4_000.0
    frame = _WeightResolutionSpy(
        _qrf_person_frame(
            builder,
            {"taxable_interest_income": interest},
            np.ones(n),
            household_columns={"auto_loan_balance": auto_loans},
        ),
        "household",
        values=np.ones(n - 1),
    )

    with pytest.raises(ValueError) as raised:
        builder._qrf_tail_concentration_gate(frame)

    assert str(raised.value) == (
        "auto_loan_balance: values and weights must align, got 12000 values vs "
        "11999 weights."
    )
    assert frame.resolved == ["household"]


def test_a_dense_output_before_a_sparse_one_leaves_the_gate_to_raise() -> None:
    """Review N4: a dense output sorts before a sparse output of the same
    entity, and that entity's weights do not resolve. The sparse output's
    error still fails the run, and the frame resolves the entity's weights
    once, for the sparse output: the dense output's measurement waits until
    after the gate, so it never runs."""
    builder = _load_builder_module()
    n = 12_000
    dense = np.zeros(n)
    dense[: n // 2] = 500.0
    sparse = np.zeros(n)
    sparse[:500] = 2_979.0
    frame = _WeightResolutionSpy(
        _qrf_person_frame(
            builder,
            {"casualty_loss": dense, "taxable_interest_income": sparse},
            np.ones(n),
            tax_unit_weights=np.ones(n),
        )
    )

    with pytest.raises(ValueError, match="Cannot resolve person-level weights"):
        builder._qrf_tail_concentration_gate(frame)

    assert frame.resolved == ["person"]


def test_qrf_tail_single_record_measurement_never_moves_the_gate() -> None:
    """For any column geometry the strategies reach: the gate's details equal
    the shared gate run on the sparse columns alone; the surface measures
    every numeric output exactly once, with the shared measurement at the
    frame's weights; and a checked column's top-k share is the gate's own,
    capped at 1."""
    builder = _load_builder_module()
    n = 12_000
    max_share = builder.US_QRF_SPARSE_NONZERO_SHARE_MAX
    columns = ("non_sch_d_capital_gains", "casualty_loss", "estate_income")

    @hypothesis.settings(max_examples=40, deadline=None, database=None)
    @hypothesis.given(
        carriers=st.tuples(*(st.integers(0, 1_200) for _ in columns)),
        sigma=st.floats(min_value=0.1, max_value=4.0),
        seed=st.integers(0, 2**32 - 1),
    )
    def check(carriers, sigma, seed) -> None:
        rng = np.random.default_rng(seed)
        weights = rng.uniform(0.5, 900.0, size=n)
        values: dict[str, np.ndarray] = {}
        for column, count in zip(columns, carriers, strict=True):
            array = np.zeros(n)
            chosen = rng.choice(n, size=count, replace=False)
            array[chosen] = rng.lognormal(8.0, sigma, size=count) * rng.choice(
                [-1.0, 1.0], size=count
            )
            values[column] = array
        frame = _qrf_person_frame(builder, values, weights)

        gate, surface = builder._qrf_tail_concentration_gate(frame)

        sparse = {
            column: array
            for column, array in values.items()
            if (array != 0.0).mean() <= max_share
        }
        direct = tail_concentration_gate(
            sparse,
            {column: weights for column in sparse},
            top_k=builder.US_QRF_TAIL_CONCENTRATION_TOP_K,
            max_top_share=builder.US_QRF_TAIL_CONCENTRATION_MAX_TOP_SHARE,
            min_nonzero_records=(builder.US_QRF_TAIL_CONCENTRATION_MIN_NONZERO_RECORDS),
        )
        assert gate.passed == direct.passed
        assert gate.failures == direct.failures
        assert gate.details == direct.details
        block = surface["single_record_concentration"]
        assert block["unmeasured"] == {}
        assert set(block["columns"]) == set(columns)
        for column, array in values.items():
            measured = block["columns"][column]
            assert measured == single_record_concentration(array, weights)
            if column in gate.details["top_share"]:
                assert measured["top_k_share"] == min(
                    gate.details["top_share"][column], 1.0
                )
            if measured["carriers"]:
                assert 0.0 < measured["top_1_share"] <= measured["top_k_share"] <= 1.0

    check()


def test_allow_qrf_tail_concentration_flag_parses(monkeypatch) -> None:
    builder = _load_builder_module()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
        ],
    )
    assert not builder._parse_args().allow_qrf_tail_concentration

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            "release",
            "--allow-qrf-tail-concentration",
        ],
    )
    assert builder._parse_args().allow_qrf_tail_concentration


# --- QRF tail register mismatch is a batched, evidence-preserving failure ---


def _qrf_dispersed_values() -> np.ndarray:
    # 500 equal carriers of 12,000 person records: top-100 share is 20%.
    values = np.zeros(12_000)
    values[:500] = 2_979.0
    return values


def _qrf_build_m_values() -> np.ndarray:
    # The Build M point mass: the top 100 carriers hold ~98% of the mass.
    values = np.zeros(12_000)
    values[:100] = 594_484.0
    values[100:500] = 2_979.0
    return values


def _qrf_tail_register(tmp_path, entries: dict[str, str]) -> Path:
    path = tmp_path / "qrf_tail_exclusions.json"
    path.write_text(json.dumps(entries))
    return path


class _RecordingTelemetry:
    def __init__(self) -> None:
        self.events: list[tuple[str, str, dict]] = []

    def stage(self, stage, **details):
        self.events.append(("stage", stage, dict(details)))

    def attach_artifact(self, name, path, **details):
        self.events.append(("attach_artifact", name, {"path": Path(path)}))


def _record_qrf_tail(builder, tmp_path, frame, *, register, allow, failures):
    """The terminal tail check, under the run's gate battery: ``allow`` is
    the run's --allow-qrf-tail-concentration, which waives the entry."""
    recorder = _RecordingTelemetry()
    with armed_national_gate_battery(
        builder, tmp_path / "out", allow_qrf_tail_concentration=allow
    ):
        register_failures = builder._record_qrf_tail_concentration_gate(
            frame,
            base_frame=frame,
            exclusions_path=register,
            allow_concentration=allow,
            terminal_gate_failures=failures,
            release_dir=tmp_path,
            telemetry=builder._TerminalBatchProgress(recorder, failures),
        )
    return register_failures, recorder


def test_qrf_tail_gate_decides_at_base_weights_and_reports_final_weights(
    tmp_path,
) -> None:
    # Ruled 17 Nov 2026: calibration concentrating weight on few carriers is
    # reported, not failed. The base frame is dispersed (top-100 share 20%);
    # the export puts 1,000x weight on the first 100 carriers.
    builder = _load_builder_module()
    base = _qrf_export_frame(builder, _qrf_dispersed_values())
    weights = np.ones(base.n("household"))
    weights[:100] = 1_000.0
    export = base.with_weights(
        "household",
        builder.Weights(weights, builder.WeightKind.CALIBRATED),
        mass=builder.MassChange(
            factor=weights.sum() / base.weights_for("household").total,
            reason="test calibration",
        ),
    )
    failures: list[str] = []
    recorder = _RecordingTelemetry()

    with armed_national_gate_battery(builder, tmp_path / "out"):
        register_failures = builder._record_qrf_tail_concentration_gate(
            export,
            base_frame=base,
            exclusions_path=None,
            allow_concentration=False,
            terminal_gate_failures=failures,
            release_dir=tmp_path,
            telemetry=builder._TerminalBatchProgress(recorder, failures),
        )

    assert register_failures == []
    assert failures == []
    payload = json.loads((tmp_path / "qrf_tail_concentration.json").read_text())
    assert payload["schema_version"] == 2
    assert payload["weight_basis"] == "base"
    assert payload["tail_concentration"]["passed"] is True
    assert payload["tail_concentration"]["details"]["top_share"][
        "non_sch_d_capital_gains"
    ] == pytest.approx(0.2)
    report = payload["final_weight_report"]
    assert report["weight_basis"] == "calibrated"
    assert report["decides_verdict"] is False
    assert report["above_threshold"] == ["non_sch_d_capital_gains"]
    assert report["top_share"]["non_sch_d_capital_gains"] > 0.99


def test_qrf_tail_final_weight_report_never_fails_the_run() -> None:
    builder = _load_builder_module()

    report = builder._qrf_tail_final_weight_report(object(), ["estate_income"])

    assert report["weight_basis"] == "calibrated"
    assert report["unmeasured"].startswith("AttributeError")


def test_qrf_tail_register_mismatch_splits_stale_and_unused_entries() -> None:
    builder = _load_builder_module()
    register = {
        "non_sch_d_capital_gains": "checked, now dispersed",
        "taxable_interest_income": "dense in this export",
        "short_term_capital_gains": "absent from this export",
        "not_a_qrf_output": "never a checked column",
    }
    gate, _ = builder._qrf_tail_concentration_gate(
        _qrf_export_frame(builder, _qrf_dispersed_values()),
        reviewed_exclusions=register,
    )

    mismatch = builder._qrf_tail_register_mismatch(register, gate)

    assert mismatch == {
        "stale": ["non_sch_d_capital_gains"],
        "unused": [
            "not_a_qrf_output",
            "short_term_capital_gains",
            "taxable_interest_income",
        ],
    }
    [line] = builder._qrf_tail_register_failures(mismatch)
    assert line.startswith(builder.US_QRF_TAIL_REGISTER_MISMATCH_PREFIX)
    assert "['non_sch_d_capital_gains']" in line
    assert "'taxable_interest_income'" in line
    # A register that matches the concentrated surface exactly is clean.
    concentrated, _ = builder._qrf_tail_concentration_gate(
        _qrf_export_frame(builder, _qrf_build_m_values()),
        reviewed_exclusions={"non_sch_d_capital_gains": "tracked #481"},
    )
    matched = builder._qrf_tail_register_mismatch(
        {"non_sch_d_capital_gains": "tracked #481"}, concentrated
    )
    assert matched == {"stale": [], "unused": []}
    assert builder._qrf_tail_register_failures(matched) == []


def test_qrf_tail_register_mismatch_on_a_clean_run_is_batched_not_raised(
    tmp_path,
) -> None:
    """The route A premortem blocker: a register mismatch that is the run's
    FIRST terminal failure used to raise before the batched path, losing the
    tail evidence and the #568 weight sidecar. It must now be one more batched
    failure with qrf_tail_concentration.json on disk."""
    builder = _load_builder_module()
    register = _qrf_tail_register(
        tmp_path,
        {
            "non_sch_d_capital_gains": "checked, now dispersed",
            "taxable_interest_income": "dense in this export",
        },
    )
    failures: list[str] = []

    register_failures, recorder = _record_qrf_tail(
        builder,
        tmp_path,
        _qrf_export_frame(builder, _qrf_dispersed_values()),
        register=register,
        allow=False,
        failures=failures,
    )

    assert len(register_failures) == 1
    assert register_failures[0].startswith(builder.US_QRF_TAIL_REGISTER_MISMATCH_PREFIX)
    # The gate's own stale failure and the register line both ride the batch.
    assert failures == [
        "QRF tail concentration failed: Stale reviewed exclusions — the "
        "column is below the concentration threshold now, remove the "
        "exclusion: ['non_sch_d_capital_gains'].",
        *register_failures,
    ]
    payload = json.loads((tmp_path / "qrf_tail_concentration.json").read_text())
    assert payload["enforced"] is True
    details = payload["tail_concentration"]["details"]
    assert details["top_share"]["non_sch_d_capital_gains"] == pytest.approx(0.2)
    assert details["carrier_counts"] == {"non_sch_d_capital_gains": 500}
    assert payload["surface"]["register_mismatch"] == {
        "stale": ["non_sch_d_capital_gains"],
        "unused": ["taxable_interest_income"],
    }
    assert payload["surface"]["reviewed_exclusions_file"] == str(register)
    assert payload["surface"]["reviewed_exclusions_sha256"] == (
        hashlib.sha256(register.read_bytes()).hexdigest()
    )
    assert [event[:2] for event in recorder.events] == [
        ("attach_artifact", "qrf_tail_concentration"),
        ("stage", "export_dataset"),
    ]
    stage_details = recorder.events[1][2]
    assert stage_details["status"] == "failed"
    assert stage_details["failures"][-1] == register_failures[0]


def test_qrf_tail_register_mismatch_under_earlier_failures_keeps_evidence(
    tmp_path,
) -> None:
    """The degraded path: with earlier failures the old raise became an
    ``evaluation error`` line and nulled the gate, so the JSON and the gate's
    own failures were dropped. Now both are recorded."""
    builder = _load_builder_module()
    register = _qrf_tail_register(
        tmp_path, {"short_term_capital_gains": "absent from this export"}
    )
    failures = ["Input mass parity failed: long_term_capital_gains +230.7%"]

    _record_qrf_tail(
        builder,
        tmp_path,
        _qrf_export_frame(builder, _qrf_build_m_values()),
        register=register,
        allow=False,
        failures=failures,
    )

    assert failures[0].startswith("Input mass parity failed:")
    assert failures[1].startswith(
        "QRF tail concentration failed: non_sch_d_capital_gains: top 100"
    )
    assert failures[2].startswith(builder.US_QRF_TAIL_REGISTER_MISMATCH_PREFIX)
    assert "['short_term_capital_gains']" in failures[2]
    assert len(failures) == 3
    assert not any("evaluation" in line for line in failures)
    payload = json.loads((tmp_path / "qrf_tail_concentration.json").read_text())
    assert payload["tail_concentration"]["details"]["top_share"][
        "non_sch_d_capital_gains"
    ] == pytest.approx(0.98, abs=0.01)
    assert payload["surface"]["register_mismatch"]["unused"] == [
        "short_term_capital_gains"
    ]


def test_qrf_tail_register_mismatch_refuses_whatever_the_allow_flag_says(
    tmp_path,
) -> None:
    builder = _load_builder_module()
    register = _qrf_tail_register(
        tmp_path, {"short_term_capital_gains": "absent from this export"}
    )
    failures: list[str] = []

    register_failures, recorder = _record_qrf_tail(
        builder,
        tmp_path,
        _qrf_export_frame(builder, _qrf_build_m_values()),
        register=register,
        allow=True,
        failures=failures,
    )

    # --allow-qrf-tail-concentration waives the concentrated column, never
    # the register mismatch (the replaced raise ignored the flag too).
    assert failures == register_failures
    assert len(failures) == 1
    payload = json.loads((tmp_path / "qrf_tail_concentration.json").read_text())
    assert payload["enforced"] is False
    assert payload["tail_concentration"]["passed"] is False
    assert recorder.events[-1][2]["failures"] == register_failures


def test_qrf_tail_matching_register_records_a_clean_pass(tmp_path) -> None:
    builder = _load_builder_module()
    register = _qrf_tail_register(tmp_path, {"non_sch_d_capital_gains": "#481"})
    failures: list[str] = []

    register_failures, recorder = _record_qrf_tail(
        builder,
        tmp_path,
        _qrf_export_frame(builder, _qrf_build_m_values()),
        register=register,
        allow=False,
        failures=failures,
    )

    assert register_failures == []
    assert failures == []
    payload = json.loads((tmp_path / "qrf_tail_concentration.json").read_text())
    assert payload["tail_concentration"]["passed"] is True
    assert payload["surface"]["register_mismatch"] == {"stale": [], "unused": []}
    assert [event[:2] for event in recorder.events] == [
        ("attach_artifact", "qrf_tail_concentration")
    ]


def test_qrf_tail_evaluation_crash_keeps_the_degraded_contract(tmp_path) -> None:
    builder = _load_builder_module()
    bad_register = _qrf_tail_register(tmp_path, {"non_sch_d_capital_gains": " "})
    frame = _qrf_export_frame(builder, _qrf_dispersed_values())

    # A clean run still propagates a genuine evaluation crash.
    with pytest.raises(ValueError, match="non-empty"):
        _record_qrf_tail(
            builder, tmp_path, frame, register=bad_register, allow=False, failures=[]
        )

    failures = ["ctc failed"]
    assert (
        _record_qrf_tail(
            builder,
            tmp_path,
            frame,
            register=bad_register,
            allow=False,
            failures=failures,
        )[0]
        == []
    )
    assert failures[1].startswith(
        "QRF tail concentration failed: evaluation error under earlier gate "
        "failures: ValueError:"
    )
    assert not (tmp_path / "qrf_tail_concentration.json").exists()
    # The pre-refactor contract: an evaluation crash under earlier failures
    # keeps the standing-owned prefix, so --evidence-release ownership of it
    # is unchanged (only a register mismatch is refused outright).
    builder._evidence_known_failures(failures[1:], builder.US_EVIDENCE_FAILURE_OWNERS)


def test_evidence_release_refuses_a_qrf_tail_register_mismatch_even_when_owned(
    tmp_path,
) -> None:
    builder = _load_builder_module()
    lines = builder._qrf_tail_register_failures(
        {"stale": ["estate_income"], "unused": ["bond_assets"]}
    )

    # Never standing-owned: the prefix is not "QRF tail concentration failed:".
    assert "QRF tail concentration failed:" not in lines[0]
    with pytest.raises(RuntimeError, match="match no\\s+owner"):
        builder._evidence_known_failures(lines, builder.US_EVIDENCE_FAILURE_OWNERS)
    # Even a per-run adjudication that owns the line cannot carry it into an
    # evidence export: a register mismatch is fixed in the register.
    owners = tmp_path / "owners.json"
    owners.write_text(
        json.dumps(
            {
                builder.US_QRF_TAIL_REGISTER_MISMATCH_PREFIX: (
                    "PolicyEngine/microcosm#900"
                )
            }
        )
    )
    patterns = builder._load_evidence_failure_owner_patterns(owners)
    assert builder._evidence_known_failures(lines, patterns)
    refusal = builder._qrf_tail_register_evidence_refusal(lines)
    assert isinstance(refusal, RuntimeError)
    assert "cannot be owned" in str(refusal)
    assert lines[0] in str(refusal)
    assert builder._qrf_tail_register_evidence_refusal([]) is None


def test_qrf_tail_register_refusal_is_wired_into_the_evidence_certification() -> None:
    """Structural pin (the #506/#568 AST pattern). A build has no tier
    (microcosm#1585 item 11): _main() records the tail register's mismatch with
    its other failures, writes the #568 weight sidecar and forms its refusal,
    with no raise between the tail helper and the sidecar. An evidence-tier
    certification resolves the register refusal from the recorded failures,
    beside the owner check, before it places or scores anything."""
    import ast

    builder = _load_builder_module()
    source = Path(builder.__file__).read_text()
    main_fn = _builder_function(builder, "_main")
    [record] = _calls_named(main_fn, "_record_qrf_tail_concentration_gate")
    [sidecar] = _calls_named(main_fn, "_write_final_household_weight_evidence")
    assert not _calls_named(main_fn, "_qrf_tail_register_evidence_refusal")
    assert record.lineno < sidecar.lineno
    early_raises = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Raise) and record.lineno < node.lineno < sidecar.lineno
    ]
    assert not early_raises, [ast.unparse(node) for node in early_raises]
    refusals = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "build_refusal"
        and any(
            refusal_text in (ast.get_source_segment(source, node) or "")
            # The refusal writes its own "Release gates failed: " message
            # from its failures (microcosm#1135).
            for refusal_text in (
                "Release gates failed: ",
                "_BuildFailedReleaseGatesError(",
            )
        )
    ]
    # Both assignments: the batched pre-export one and the final one.
    assert len(refusals) == 2
    assert sidecar.lineno < min(node.lineno for node in refusals)

    gate = _builder_function(builder, "_refuse_an_unowned_evidence_certification")
    [owner_check] = _calls_named(gate, "_evidence_known_failures")
    [register_refusal] = _calls_named(gate, "_qrf_tail_register_evidence_refusal")
    assert ast.unparse(register_refusal.args[0]) == "failures"
    # certify_main runs this body under its SIGTERM handler.
    certify = _builder_function(builder, "_certify_main_with_close_out")
    [checked] = _calls_named(certify, "_refuse_an_unowned_evidence_certification")
    [placed] = _calls_named(certify, "_place_build_for_certification")
    [scored] = _calls_named(certify, "_certify_us_build")
    assert checked.lineno < placed.lineno < scored.lineno


# --- SSI take-up delivered-weight prior basis + delivery gate (#507/#508) ---

_SSI_BAND_TARGETS = {
    "under_18": 1_001_922.0,
    "18_64": 3_905_779.0,
    "65_plus": 2_382_142.0,
}


def _ssi_prior_final_artifact_payload() -> dict:
    """A prior attempt's final us_ssi_take_up.json, schema 2 (Build N shape).

    Contract strings are frozen LITERALS on purpose: this fixture documents
    what Build N's certified artifact actually carries, so drift in the
    module constants cannot silently redefine what the loader accepts
    (microcosm#507 sol review finding 10).
    """

    bands = [
        ("under_18", 1_001_922.0, 177_582.0, 60_000.0),
        ("18_64", 3_905_779.0, 6_000_000.0, 2_500_000.0),
        ("65_plus", 2_382_142.0, 3_995_000.0, 900_000.0),
    ]
    return {
        "schema_version": 2,
        "classification": "release_diagnostics",
        "variable": "takes_up_ssi_if_eligible",
        "candidate_definition": "uncapped_ssi > 0 at 2024-12",
        "target_table": "ssa_ssi_federal_payment_recipients_by_age",
        "target_source": (
            "https://www.ssa.gov/policy/docs/statcomps/ssi_monthly/2024-12/table01.html"
        ),
        "target_period": "2024-12",
        "target_measure": "Total with—Federal payment",
        "age_bands": [
            {
                "age_band": key,
                "target": target,
                "candidate_capacity": capacity,
                "reporter_candidate_floor": floor,
            }
            for key, target, capacity, floor in bands
        ],
    }


def test_ssi_prior_weight_basis_loads_a_prior_final_artifact(tmp_path) -> None:
    import hashlib

    builder = _load_builder_module()
    path = tmp_path / "us_ssi_take_up.json"
    path.write_text(json.dumps(_ssi_prior_final_artifact_payload()))
    sha = hashlib.sha256(path.read_bytes()).hexdigest()

    basis = builder._load_ssi_take_up_prior_weight_basis(
        path, targets=_SSI_BAND_TARGETS, expected_sha256=sha
    )

    assert basis.kind == "release_artifact"
    assert basis.source_schema_version == 2
    assert basis.source_sha256 == sha
    aged = basis.band("65_plus")
    assert aged.candidate_capacity == pytest.approx(3_995_000.0)
    assert aged.reporter_candidate_floor == pytest.approx(900_000.0)
    assert (
        builder._load_ssi_take_up_prior_weight_basis(
            None, targets=_SSI_BAND_TARGETS, expected_sha256=None
        )
        is None
    )


def test_ssi_prior_weight_basis_fails_fast_on_bad_artifacts(tmp_path) -> None:
    import hashlib

    builder = _load_builder_module()
    valid = tmp_path / "us_ssi_take_up.json"
    valid.write_text(json.dumps(_ssi_prior_final_artifact_payload()))
    valid_sha = hashlib.sha256(valid.read_bytes()).hexdigest()

    # The sha256 pin is the trust receipt (microcosm#507 sol review
    # finding 1): no pin, wrong pin, and a pin without a path all fail fast.
    with pytest.raises(RuntimeError, match="companion"):
        builder._load_ssi_take_up_prior_weight_basis(
            valid, targets=_SSI_BAND_TARGETS, expected_sha256=None
        )
    with pytest.raises(RuntimeError, match="not the pinned"):
        builder._load_ssi_take_up_prior_weight_basis(
            valid, targets=_SSI_BAND_TARGETS, expected_sha256="ab" * 32
        )
    with pytest.raises(RuntimeError, match="requires"):
        builder._load_ssi_take_up_prior_weight_basis(
            None, targets=_SSI_BAND_TARGETS, expected_sha256=valid_sha
        )

    with pytest.raises(RuntimeError, match="does not exist"):
        builder._load_ssi_take_up_prior_weight_basis(
            tmp_path / "missing.json",
            targets=_SSI_BAND_TARGETS,
            expected_sha256=valid_sha,
        )

    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not json")
    with pytest.raises(RuntimeError, match="not valid JSON"):
        builder._load_ssi_take_up_prior_weight_basis(
            invalid,
            targets=_SSI_BAND_TARGETS,
            expected_sha256=hashlib.sha256(invalid.read_bytes()).hexdigest(),
        )

    # A basis measured against a different SSA band target contract must be
    # refused — one coherent target system (microcosm#508).
    drifted_payload = _ssi_prior_final_artifact_payload()
    drifted_payload["age_bands"][2]["target"] = 2_000_000.0
    drifted = tmp_path / "drifted.json"
    drifted.write_text(json.dumps(drifted_payload))
    with pytest.raises(RuntimeError, match="target contract"):
        builder._load_ssi_take_up_prior_weight_basis(
            drifted,
            targets=_SSI_BAND_TARGETS,
            expected_sha256=hashlib.sha256(drifted.read_bytes()).hexdigest(),
        )


def test_ssi_prior_weight_basis_flag_defaults_to_none(monkeypatch, tmp_path) -> None:
    builder = _load_builder_module()
    base_argv = [
        "build_us_fiscal_refresh_release.py",
        "--ledger-facts",
        "facts.jsonl",
        "--out",
        "release",
    ]
    monkeypatch.setattr(sys, "argv", base_argv)
    assert builder._parse_args().ssi_take_up_prior_weight_basis is None

    basis_path = tmp_path / "us_ssi_take_up.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            *base_argv,
            "--ssi-take-up-prior-weight-basis",
            str(basis_path),
            "--ssi-take-up-prior-weight-basis-sha256",
            "ab" * 32,
        ],
    )
    args = builder._parse_args()
    assert args.ssi_take_up_prior_weight_basis == basis_path
    assert args.ssi_take_up_prior_weight_basis_sha256 == "ab" * 32


def _ssi_delivery_diagnostics(selected: dict[str, float]) -> dict:
    return {
        "schema_version": 4,
        "measurement_phase": "release_final",
        "age_bands": [
            {
                "age_band": key,
                "target": _SSI_BAND_TARGETS[key],
                "selected_recipient_weight": selected[key],
            }
            for key in _SSI_BAND_TARGETS
        ],
    }


def test_enforce_ssi_delivery_returns_batch_failures_and_writes_the_basis(
    tmp_path,
) -> None:
    """A delivery miss returns batchable failures instead of raising.

    microcosm#547: the old in-place raise destroyed the failed run's
    calibration diagnostics and skipped every other terminal gate group.
    The failures now join the #437 batch; the basis artifact write — the
    retry remedy — is unchanged.
    """
    builder = _load_builder_module()
    # Build N's measured delivery: 65+ landed 0.98M against 2.38M — the
    # microcosm#507 collapse — while under-18 stays fenced (#453/#509).
    diagnostics = _ssi_delivery_diagnostics(
        {"under_18": 120_000.0, "18_64": 4_100_000.0, "65_plus": 984_000.0}
    )
    release_dir = tmp_path / "release"
    release_dir.mkdir()

    with armed_national_gate_battery(builder, tmp_path / "out"):
        failures, gate_result = builder._enforce_ssi_take_up_delivery(
            diagnostics,
            targets=_SSI_BAND_TARGETS,
            release_dir=release_dir,
            telemetry=None,
        )

    assert failures
    # The returned gate result is the manifest receipt for this run.
    assert not gate_result.passed
    assert all(failure.startswith("SSI take-up deliver") for failure in failures)
    assert any("--ssi-take-up-prior-weight-basis" in failure for failure in failures)
    written_path = release_dir / "us_ssi_take_up.json"
    written = json.loads(written_path.read_text())
    assert written == diagnostics
    # The failure itself hands the operator BOTH halves of the retry remedy:
    # the artifact path and its sha256 pin (a failed attempt never reaches
    # the release manifest that would otherwise carry the hash).
    import hashlib

    written_sha = hashlib.sha256(written_path.read_bytes()).hexdigest()
    assert any(written_sha in failure for failure in failures)


def test_enforce_ssi_delivery_passes_in_tolerance_and_writes_nothing(
    tmp_path,
) -> None:
    builder = _load_builder_module()
    diagnostics = _ssi_delivery_diagnostics(
        {
            "under_18": 120_000.0,  # fenced: an 88% miss must not fail
            "18_64": 3_900_000.0,
            "65_plus": 2_350_000.0,
        }
    )
    release_dir = tmp_path / "release"
    release_dir.mkdir()

    with armed_national_gate_battery(builder, tmp_path / "out"):
        failures, gate_result = builder._enforce_ssi_take_up_delivery(
            diagnostics,
            targets=_SSI_BAND_TARGETS,
            release_dir=release_dir,
            telemetry=None,
        )

    assert failures == []
    assert gate_result.passed
    # No fences on this sparse-shaped call: full enforcement documented.
    assert gate_result.details["adjudication_fenced_band_keys"] == []
    assert not (release_dir / "us_ssi_take_up.json").exists()


def test_enforce_ssi_delivery_survives_unwritable_retry_artifact(
    tmp_path,
) -> None:
    """A nonfinite delivery fails the gate AND breaks the retry writer.

    The strict-JSON basis writer (allow_nan=False) raises on the very
    diagnostics that fail the gate; the reporting crash must not mask the
    gate failure or destroy the diagnostics artifact downstream
    (microcosm#547, confirm round 2 finding 1). The failure line tells the
    retry it must recompute delivery itself.
    """
    builder = _load_builder_module()
    diagnostics = _ssi_delivery_diagnostics(
        {"under_18": 120_000.0, "18_64": float("nan"), "65_plus": 984_000.0}
    )
    release_dir = tmp_path / "release"
    release_dir.mkdir()

    with armed_national_gate_battery(builder, tmp_path / "out"):
        failures, gate_result = builder._enforce_ssi_take_up_delivery(
            diagnostics,
            targets=_SSI_BAND_TARGETS,
            release_dir=release_dir,
            telemetry=None,
        )

    assert failures
    assert not gate_result.passed
    assert failures[0].startswith("SSI take-up delivery failed:")
    assert any("could NOT be written" in failure for failure in failures)
    # json.dumps runs before write_text, so no partial artifact exists.
    assert not (release_dir / "us_ssi_take_up.json").exists()


def test_final_medicaid_quarantines_on_ssi_law_violation() -> None:
    """A Bernoulli-law violation must quarantine, never evaluate (#547).

    pe-us Medicaid eligibility consumes the frozen SSI decisions
    (takes_up_ssi_if_eligible -> ssi -> is_ssi_recipient_for_medicaid ->
    medicaid_category), so evaluating on corrupted decisions would
    mis-measure rather than fail.
    """
    builder = _load_builder_module()

    def must_not_evaluate() -> dict:
        raise AssertionError("Medicaid must not be evaluated under quarantine")

    diagnostics, failures = builder._final_medicaid_diagnostics_or_quarantine(
        ssi_law_degraded=True,
        degraded=True,
        evaluate=must_not_evaluate,
    )

    assert diagnostics == {}
    assert len(failures) == 1
    assert "quarantined" in failures[0]
    assert "Bernoulli-law violation" in failures[0]


def test_final_medicaid_guard_records_crash_only_in_degraded_mode() -> None:
    builder = _load_builder_module()

    def boom() -> dict:
        raise RuntimeError("medicaid recompute exploded")

    diagnostics, failures = builder._final_medicaid_diagnostics_or_quarantine(
        ssi_law_degraded=False,
        degraded=True,
        evaluate=boom,
    )
    assert diagnostics == {}
    assert len(failures) == 1
    assert "medicaid recompute exploded" in failures[0]

    with pytest.raises(RuntimeError, match="medicaid recompute exploded"):
        builder._final_medicaid_diagnostics_or_quarantine(
            ssi_law_degraded=False,
            degraded=False,
            evaluate=boom,
        )


def test_final_medicaid_green_path_evaluates_normally() -> None:
    builder = _load_builder_module()

    diagnostics, failures = builder._final_medicaid_diagnostics_or_quarantine(
        ssi_law_degraded=False,
        degraded=False,
        evaluate=lambda: {"enrolled": 1},
    )

    assert diagnostics == {"enrolled": 1}
    assert failures == []


def test_reform_vector_cache_context_tracks_support_and_materializer() -> None:
    """The reform-vector whitelist carries support and materializer digests.

    Whether a JCT reform income-tax estimate can move with
    takes_up_ssi_if_eligible is an engine-graph question the build must not
    answer by assumption, while two selected supports can share positional
    SSI flag bytes. The assignment, selection, and complete target-frame
    materializer digests therefore invalidate reform vectors independently."""

    builder = _load_builder_module()
    base = {
        "base_dataset_sha256": "b",
        "weeks_unemployed_source_sha256": "w",
        "policyengine_us_version": "1",
        "target_period": 2024,
        "congressional_district_vintage_crosswalk_sha256": None,
        "build_commit": "irrelevant-to-reform-vectors",
        "ssi_take_up_assignment_sha256": "digest-a",
        "selection_identities_sha256": None,
        "target_frame_materializer_identity_sha256": "materializer-a",
    }
    changed_assignment = {**base, "ssi_take_up_assignment_sha256": "digest-b"}
    selected = {**base, "selection_identities_sha256": "cd" * 32}
    selected_other = {**base, "selection_identities_sha256": "ef" * 32}
    changed_materializer = {
        **base,
        "target_frame_materializer_identity_sha256": "materializer-b",
    }
    projected = builder._reform_vector_cache_context(base)
    assert builder._reform_vector_cache_context(
        base
    ) != builder._reform_vector_cache_context(changed_assignment)
    assert projected != builder._reform_vector_cache_context(selected)
    assert builder._reform_vector_cache_context(
        selected
    ) != builder._reform_vector_cache_context(selected_other)
    assert projected != builder._reform_vector_cache_context(changed_materializer)
    assert "selection_identities_sha256" in builder.REFORM_VECTOR_CACHE_CONTEXT_KEYS
    assert projected["selection_identities_sha256"] is None
    assert (
        "target_frame_materializer_identity_sha256"
        in builder.REFORM_VECTOR_CACHE_CONTEXT_KEYS
    )
    assert projected["target_frame_materializer_identity_sha256"] == "materializer-a"
    assert "build_commit" not in projected


def test_ssi_assignment_digest_tracks_flags_priors_and_basis(small_frame) -> None:
    """Any change to the frozen assignment must invalidate checkpoint/cache."""

    from microcosm.build.us_runtime.ssi_take_up import (
        SSITakeUpBandPriorBasis,
        SSITakeUpPriorBasis,
    )

    builder = _load_builder_module()

    def _frame_with_flags(flags):
        tables = {
            entity: small_frame.table(entity).copy() for entity in small_frame.entities
        }
        tables["person"]["takes_up_ssi_if_eligible"] = np.asarray(flags, dtype=bool)
        return Frame(
            tables,
            small_frame.schema,
            {
                entity: small_frame.weights_for(entity)
                for entity in small_frame.weighted_entities
            },
        )

    priors = {"under_18": 0.1, "18_64": 0.2, "65_plus": 0.3}
    basis = SSITakeUpPriorBasis(
        kind="current_frame",
        bands=tuple(
            SSITakeUpBandPriorBasis(
                key=key, candidate_capacity=100.0, reporter_candidate_floor=10.0
            )
            for key in priors
        ),
    )
    baseline = builder._ssi_take_up_assignment_digest(
        _frame_with_flags([True, False, True, False]),
        assignment_priors=priors,
        prior_basis=basis,
    )
    assert baseline == builder._ssi_take_up_assignment_digest(
        _frame_with_flags([True, False, True, False]),
        assignment_priors=priors,
        prior_basis=basis,
    )
    assert baseline != builder._ssi_take_up_assignment_digest(
        _frame_with_flags([True, True, True, False]),
        assignment_priors=priors,
        prior_basis=basis,
    )
    assert baseline != builder._ssi_take_up_assignment_digest(
        _frame_with_flags([True, False, True, False]),
        assignment_priors={**priors, "65_plus": 0.9},
        prior_basis=basis,
    )
    assert baseline != builder._ssi_take_up_assignment_digest(
        _frame_with_flags([True, False, True, False]),
        assignment_priors=priors,
        prior_basis=SSITakeUpPriorBasis(
            kind="release_artifact",
            bands=basis.bands,
            source_sha256="cd" * 32,
            source_schema_version=2,
        ),
    )


def test_calibration_diagnostics_schema_lockstep() -> None:
    """The writer (microcosm-calibrate) and the publish contract (microcosm-data)
    pin the same diagnostics schema version. They cannot share a constant —
    microcosm-data must not import microcosm-calibrate — so drift fails here,
    in the one suite that imports both (the #494 cross-package break class:
    calibrate moved to schema 5 while the contract still rejected != 4)."""
    from microcosm.calibrate.diagnostics import (
        CALIBRATION_DIAGNOSTICS_SCHEMA_VERSION as WRITER_SCHEMA_VERSION,
    )
    from microcosm.data.contract import (
        CALIBRATION_DIAGNOSTICS_SCHEMA_VERSION as CONTRACT_SCHEMA_VERSION,
    )

    assert WRITER_SCHEMA_VERSION == CONTRACT_SCHEMA_VERSION


# ---------------------------------------------------------------------------
# Evidence-tier builder mode (microcosm#506)
# ---------------------------------------------------------------------------


def test_a_build_id_carries_no_tier_and_certification_mints_the_evidence_id() -> None:
    """A build has no tier (microcosm#1585 item 11): its ID never carries the
    '-evidence-' segment, which an evidence-tier certification adds after the
    US prefix, the shape evidence builds always had (microcosm#506). Each
    tier places the build in its own release (microcosm#1570)."""
    builder = _load_builder_module()
    from microcosm.data.contract import EVIDENCE_RELEASE_ID_SEGMENT

    builder._assert_us_release_id("populace-us-2024-abc1234-20260812T000000Z")
    with pytest.raises(ValueError, match="evidence-tier certification publishes"):
        builder._assert_us_release_id(
            "populace-us-2024-evidence-abc1234-20260812T000000Z"
        )
    assert (
        builder._evidence_build_id("populace-us-2024-abc1234-20260812T000000Z")
        == "populace-us-2024-evidence-abc1234-20260812T000000Z"
    )
    assert (
        builder._evidence_build_id("populace-us-buildq-1")
        == "populace-us-evidence-buildq-1"
    )
    assert EVIDENCE_RELEASE_ID_SEGMENT in builder._evidence_build_id(
        "populace-us-2024-x"
    )
    with pytest.raises(ValueError, match="not a US build ID"):
        builder._evidence_build_id("populace-uk-2024-x")
    root = Path("/out")
    assert builder._certification_release_dir(root, evidence_release=False) == (
        root / "releases" / builder.US_NATIONAL_RELEASE_ID
    )
    assert builder._certification_release_dir(root, evidence_release=True) == (
        root / "releases" / builder.US_EVIDENCE_RELEASE_ID
    )
    assert builder.US_CERTIFICATION_RELEASES == (
        builder.US_NATIONAL_RELEASE_ID,
        builder.US_EVIDENCE_RELEASE_ID,
    )


def test_the_default_build_id_carries_no_tier() -> None:
    builder = _load_builder_module()
    from datetime import UTC, datetime

    stamp = datetime(2026, 8, 12, 1, 2, 3, tzinfo=UTC)
    build = builder._default_release_id(
        SimpleNamespace(exact_k=None),
        digest="abcdef0",
        commit="123456789abc",
        build_timestamp=stamp,
    )
    exact_k = builder._default_release_id(
        SimpleNamespace(exact_k=57_240),
        digest="abcdef0",
        commit="123456789abc",
        build_timestamp=stamp,
    )
    assert build == "populace-us-2024-abcdef0-123456789abc-20260812T010203Z"
    assert exact_k == "populace-us-2024-k57240-abcdef0-123456789abc-20260812T010203Z"
    builder._assert_us_release_id(build)
    builder._assert_exact_k_release_id(exact_k, 57_240)
    # An evidence certification publishes the build under the ID evidence
    # builds always had (microcosm#1585 item 11).
    assert (
        builder._evidence_build_id(build)
        == "populace-us-2024-evidence-abcdef0-123456789abc-20260812T010203Z"
    )


def test_evidence_known_failures_map_the_adjudicated_owner_register() -> None:
    builder = _load_builder_module()
    failures = [
        (
            "SOI Table 1.4 national dollar fit failed: target "
            "'irs_soi.ty2023.table_1_4.all.capital_gain_distributions_amount"
            "@2024' has relative_error=-0.302, exceeding 0.25."
        ),
        (
            "QRF tail concentration failed: 7 sparse QRF-imputed columns "
            "past the top-k share bound."
        ),
    ]

    entries = builder._evidence_known_failures(
        failures, builder.US_EVIDENCE_FAILURE_OWNERS
    )

    assert [entry["failure"] for entry in entries] == failures
    assert entries[0]["owner"] == "PolicyEngine/microcosm#487"
    assert "PolicyEngine/microcosm#481" in entries[1]["owner"]


def test_evidence_known_failures_refuse_unowned_failures() -> None:
    builder = _load_builder_module()
    with pytest.raises(RuntimeError, match="match no\\s+owner") as excinfo:
        builder._evidence_known_failures(
            ["Some novel gate failed: it broke."],
            builder.US_EVIDENCE_FAILURE_OWNERS,
        )
    # The refusal names the unowned failure verbatim so the operator can
    # adjudicate exactly what the run recorded.
    assert "Some novel gate failed: it broke." in str(excinfo.value)


def test_evidence_failure_owner_file_takes_precedence(tmp_path) -> None:
    builder = _load_builder_module()
    owners_path = tmp_path / "owners.json"
    owners_path.write_text(
        json.dumps(
            {
                "QRF tail concentration failed:": "PolicyEngine/microcosm#900",
                "Input coverage failed:": "PolicyEngine/microcosm#368",
            }
        )
    )

    patterns = builder._load_evidence_failure_owner_patterns(owners_path)
    entries = builder._evidence_known_failures(
        [
            "QRF tail concentration failed: whatever.",
            "Input coverage failed: tip_income missing.",
        ],
        patterns,
    )

    assert entries[0]["owner"] == "PolicyEngine/microcosm#900"
    assert entries[1]["owner"] == "PolicyEngine/microcosm#368"


def test_evidence_failure_owner_file_requires_issue_refs(tmp_path) -> None:
    builder = _load_builder_module()
    owners_path = tmp_path / "owners.json"
    owners_path.write_text(json.dumps({"Input coverage failed:": "Max"}))
    with pytest.raises(ValueError, match="issue reference"):
        builder._load_evidence_failure_owner_patterns(owners_path)

    owners_path.write_text(json.dumps({" ": "PolicyEngine/microcosm#1"}))
    with pytest.raises(ValueError, match="empty pattern"):
        builder._load_evidence_failure_owner_patterns(owners_path)


def test_evidence_manifest_fields_are_structurally_uncertifiable() -> None:
    """The flag can never mint a certified-shape manifest: the fields carry
    the evidence schema marker, which the certified contract rejects, and an
    empty failure record is refused outright."""
    builder = _load_builder_module()
    from microcosm.data.contract import (
        EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION,
        RELEASE_MANIFEST_SCHEMA_VERSION,
    )

    entries = [
        {"failure": "SOI Table 1.4 national dollar fit failed: x.", "owner": "#487"}
    ]
    fields = builder._evidence_release_manifest_fields(entries)

    assert fields["schema_version"] == EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION
    assert fields["schema_version"] != RELEASE_MANIFEST_SCHEMA_VERSION
    assert fields["tier"] == "evidence"
    assert fields["known_failures"] == entries

    with pytest.raises(ValueError, match="all-green artifact"):
        builder._evidence_release_manifest_fields([])


def test_evidence_release_flags_parse_only_for_a_dry_run(
    monkeypatch, tmp_path, capsys
) -> None:
    """A build has no tier (microcosm#1585 item 11): the tier flags preview an
    evidence certification in a dry run, and a build refuses them, pointing
    at certification."""
    builder = _load_builder_module()
    owners_path = tmp_path / "owners.json"
    owners_path.write_text("{}")
    base = [
        "build_us_fiscal_refresh_release.py",
        "--ledger-facts",
        "facts.jsonl",
        "--out",
        "release",
    ]
    monkeypatch.setattr(sys, "argv", base)
    args = builder._parse_args()
    assert args.evidence_release is False
    assert args.evidence_failure_owners is None

    tier = ["--evidence-release", "--evidence-failure-owners", str(owners_path)]
    report = ["--dry-run-gates-report", str(tmp_path / "gates.json")]
    monkeypatch.setattr(sys, "argv", [*base, *report, *tier])
    args = builder._parse_args()
    assert args.evidence_release is True
    assert args.evidence_failure_owners == owners_path

    monkeypatch.setattr(sys, "argv", [*base, *tier])
    with pytest.raises(SystemExit, match="2"):
        builder._parse_args()
    error = capsys.readouterr().err
    assert "previews an evidence-tier certification in a dry run" in error
    assert "tools/certify_build.py <out> --evidence-release" in error


def test_evidence_owner_file_without_evidence_release_is_refused(
    monkeypatch, capsys, tmp_path
) -> None:
    builder = _load_builder_module()
    owners_path = tmp_path / "owners.json"
    owners_path.write_text("{}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            str(tmp_path),
            "--evidence-failure-owners",
            str(owners_path),
        ],
    )

    with pytest.raises(SystemExit, match="2"):
        builder._parse_args()
    assert "requires --evidence-release" in capsys.readouterr().err


def test_evidence_release_is_incompatible_with_exact_k(
    monkeypatch, capsys, tmp_path
) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "build_us_fiscal_refresh_release.py",
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            str(tmp_path),
            "--dry-run-gates-report",
            str(tmp_path / "gates.json"),
            "--evidence-release",
            "--exact-k",
            "20000",
        ],
    )

    with pytest.raises(SystemExit, match="2"):
        builder._parse_args()
    assert "incompatible with --exact-k" in capsys.readouterr().err


def test_evidence_mode_conversion_is_pinned_structurally() -> None:
    """microcosm#506 control-flow guard (the #443/#568 AST pattern), with the
    tier moved from the build to certification (microcosm#1585 item 11).

    A build has no tier: no branch of _main() (the build body under the #563
    telemetry wrapper) tests --evidence-release, and no owner is resolved
    there. In certification, every 'Release gates failed' raise must be
    conditioned on the certified tier (the conversion sites), the all-green
    evidence refusal must sit before the manifest write, and _build_manifests
    must receive the owned failure record."""
    import ast

    builder = _load_builder_module()
    source = Path(builder.__file__).read_text()
    main_fn = _builder_function(builder, "_main")

    def _parents(function: ast.AST) -> dict[ast.AST, ast.AST]:
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(function):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent
        return parents

    def _ancestor_if_tests(node: ast.AST, parents) -> list[str]:
        tests = []
        cursor = node
        while cursor in parents:
            cursor = parents[cursor]
            if isinstance(cursor, ast.If):
                tests.append(ast.unparse(cursor.test))
        return tests

    tier_branches = [
        ast.unparse(node.test)
        for node in ast.walk(main_fn)
        if isinstance(node, ast.If) and "evidence_release" in ast.unparse(node.test)
    ]
    assert tier_branches == [], tier_branches
    assert not _calls_named(main_fn, "_evidence_known_failures")
    # The record carries no tier and no owner patterns.
    [record_call] = _calls_named(main_fn, "_us_build_record")
    assert "evidence_failure_owner_patterns" not in {
        keyword.arg for keyword in record_call.keywords
    }
    assert "evidence_release" not in builder.US_BUILD_RECORD_SETTINGS
    assert _recorded(builder, "terminal_gate_failures") == "terminal_gate_failures"

    # Certification: the terminal set continues there, from the build record,
    # and each of its release-gate raises is a conversion site.
    certify_fn = _builder_function(builder, "_certify_us_build")
    parents = _parents(certify_fn)
    certified_guard_tests = {"not args.evidence_release"}
    certify_raises = [
        node
        for node in ast.walk(certify_fn)
        if isinstance(node, ast.Raise)
        and "Release gates failed: " in (ast.get_source_segment(source, node) or "")
    ]
    assert certify_raises, "certification lost its release-gate raises"
    for raise_node in certify_raises:
        assert any(
            test in certified_guard_tests
            for test in _ancestor_if_tests(raise_node, parents)
        ), (
            f"certification raise at line {raise_node.lineno} must sit under one "
            f"of {sorted(certified_guard_tests)}"
        )
    # The tier is certification's own choice, never a setting of the build.
    [args_assignment] = [
        node
        for node in ast.walk(certify_fn)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "args"
    ]
    assert ast.unparse(args_assignment.value) == (
        "record.certify_args(evidence_release=certification.evidence_release)"
    )

    refusals = [
        node
        for node in ast.walk(certify_fn)
        if isinstance(node, ast.Raise)
        and "Evidence release refused: every terminal gate passed"
        in (ast.get_source_segment(source, node) or "")
    ]
    assert len(refusals) == 1, "the all-green evidence refusal must exist once"
    # Exact guard chain, innermost first: reachable precisely when the tier
    # is evidence and no terminal failure was recorded — an extra wrapper (the
    # unreachability mutation) or a polarity flip breaks the equality.
    assert _ancestor_if_tests(refusals[0], parents) == [
        "not terminal_gate_failures",
        "args.evidence_release",
    ]

    manifest_calls = _calls_named(certify_fn, "_build_manifests")
    assert len(manifest_calls) == 1
    assert refusals[0].lineno < manifest_calls[0].lineno, (
        "the all-green refusal must precede the manifest write"
    )
    keywords = {keyword.arg: keyword.value for keyword in manifest_calls[0].keywords}
    # The kwarg must forward the resolved record, not a constant (the
    # evidence_known_failures=None mutation).
    assert isinstance(keywords["evidence_known_failures"], ast.Name)
    assert keywords["evidence_known_failures"].id == "evidence_known_failures"
    # Certification writes its record beside the manifests, before them, and
    # neither manifest repeats it (tracker task 7b · 6).
    assert "certification" not in keywords
    record_writes = [
        node
        for node in ast.walk(certify_fn)
        if isinstance(node, ast.Call)
        and ast.unparse(node.func) == "certification.write_release_certification"
    ]
    assert len(record_writes) == 1
    assert record_writes[0].lineno < manifest_calls[0].lineno
    owned_assignments = [
        node
        for node in ast.walk(certify_fn)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "evidence_known_failures"
            for target in node.targets
        )
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_evidence_known_failures"
    ]
    assert len(owned_assignments) == 1, (
        "the owned record must be assigned from _evidence_known_failures"
    )
    assert "args.evidence_release" in _ancestor_if_tests(owned_assignments[0], parents)

    # Every owner-resolution site in certification: the take-up recording,
    # the coverage-gate recording, and the final assignment before the
    # manifest write; and certify_main's check of the recorded failures before
    # anything is scored. The smoke is a diagnostic and records no failure
    # (microcosm#2088). A dropped site weakens the unowned-failure refusal.
    assert len(_calls_named(certify_fn, "_evidence_known_failures")) == 3
    early = _builder_function(builder, "_refuse_an_unowned_evidence_certification")
    assert len(_calls_named(early, "_evidence_known_failures")) == 1


# ---------------------------------------------------------------------------
# The committed US Chronicle feed pin holds the release build's feed
# ---------------------------------------------------------------------------


def _feed_pin(*, bare: bool):
    from microcosm.build.us_runtime.chronicle_feed import USChronicleFeed

    fields = {f.name for f in dataclasses.fields(USChronicleFeed)}
    values = {
        "facts_sha256": "a" * 64,
        "manifest_sha256": None if bare else "b" * 64,
    }
    committed = load_us_chronicle_feed_for_test()
    for name in fields:
        if name not in values:
            values[name] = getattr(committed, name)
    if bare:
        values["artifact_schema_version"] = None
    return USChronicleFeed(**values)


def load_us_chronicle_feed_for_test():
    from microcosm.build.us_runtime.chronicle_feed import load_us_chronicle_feed

    return load_us_chronicle_feed()


def test_committed_feed_pin_accepts_the_pinned_feed_and_refuses_another() -> None:
    builder = _load_builder_module()
    bare = _feed_pin(bare=True)
    builder._check_committed_us_ledger_feed_pin(
        "a" * 64, manifest_sha256=None, allow_unpinned_feed=False, pin=bare
    )
    # A bare pin says nothing about a manifest, so an artifact feed with the
    # pinned facts passes too.
    builder._check_committed_us_ledger_feed_pin(
        "a" * 64, manifest_sha256="c" * 64, allow_unpinned_feed=False, pin=bare
    )
    with pytest.raises(SystemExit, match=r"facts: loaded " + "f" * 64) as excinfo:
        builder._check_committed_us_ledger_feed_pin(
            "f" * 64, manifest_sha256=None, allow_unpinned_feed=False, pin=bare
        )
    assert "committed " + "a" * 64 in str(excinfo.value)
    assert "--allow-unpinned-feed" in str(excinfo.value)


def test_committed_feed_pin_holds_the_manifest_when_the_pin_is_an_artifact() -> None:
    builder = _load_builder_module()
    artifact = _feed_pin(bare=False)
    builder._check_committed_us_ledger_feed_pin(
        "a" * 64, manifest_sha256="b" * 64, allow_unpinned_feed=False, pin=artifact
    )
    with pytest.raises(SystemExit, match="manifest: loaded None"):
        builder._check_committed_us_ledger_feed_pin(
            "a" * 64, manifest_sha256=None, allow_unpinned_feed=False, pin=artifact
        )


def test_committed_feed_pin_is_waived_only_by_the_flag() -> None:
    builder = _load_builder_module()
    bare = _feed_pin(bare=True)
    builder._check_committed_us_ledger_feed_pin(
        "f" * 64, manifest_sha256=None, allow_unpinned_feed=True, pin=bare
    )
    assert builder._parse_args(_minimal_pin_argv()).allow_unpinned_feed is False
    assert (
        builder._parse_args(
            [*_minimal_pin_argv(), "--allow-unpinned-feed"]
        ).allow_unpinned_feed
        is True
    )


@pytest.mark.parametrize(
    ("facts_sha256", "rows", "message"),
    [
        ("a" * 64, ("chronicle.consumer_fact.v6",), "['chronicle.consumer_fact.v6']"),
        ("a" * 64, ("chronicle.consumer_fact.v3",), "consumer_fact_schema_versions"),
        ("a" * 64, (), "consumer_fact_schema_versions"),
        ("f" * 64, ("chronicle.consumer_fact.v6",), "['chronicle.consumer_fact.v6']"),
    ],
    ids=["undeclared", "not_in_the_pin", "unstamped", "undeclared_unpinned_feed"],
)
def test_feed_row_contract_check_refuses_rows_the_pin_or_epoch_lacks(
    facts_sha256, rows, message
) -> None:
    """The release build holds the rows' row contracts, not only the pin's list.

    On the committed feed (its facts digest) the rows must carry exactly the
    pin's list, which a re-pin types by hand; a feed admitted by
    ``--allow-unpinned-feed`` is held only to the declared row contracts.
    """
    builder = _load_builder_module()
    check = getattr(builder, "_check_us_ledger_feed_row_contracts", None)
    assert callable(check)
    bare = _feed_pin(bare=True)
    # The pin is on v5 since the re-pin to Chronicle 13294b93 (microcosm#1760).
    assert bare.consumer_fact_schema_versions == ("chronicle.consumer_fact.v5",)
    check(("chronicle.consumer_fact.v5",), facts_sha256="a" * 64, pin=bare)
    check(("chronicle.consumer_fact.v3",), facts_sha256="f" * 64, pin=bare)

    with pytest.raises(ValueError) as refusal:
        check(rows, facts_sha256=facts_sha256, pin=bare)

    assert message in str(refusal.value)


def test_main_checks_the_feed_row_contracts_before_compiling_targets() -> None:
    builder = _load_builder_module()
    source = inspect.getsource(builder._main)
    call = (
        "_check_us_ledger_feed_row_contracts(\n"
        "        ledger_artifact.fact_schema_versions,"
    )
    assert call in source
    assert source.count("_check_us_ledger_feed_row_contracts(") == 1
    pinned = source.index("_check_committed_us_ledger_feed_pin(")
    checked = source.index(call)
    compiled = source.index("target_registry = compile_us_fiscal_target_registry(")
    assert pinned < checked < compiled


def _minimal_pin_argv() -> list[str]:
    return [
        "--base-h5",
        "base.h5",
        "--ledger-facts",
        "facts.jsonl",
        "--release-id",
        "populace-us-2024-pin-test",
        "--out",
        "out",
    ]


def test_main_checks_the_committed_feed_pin_before_compiling_targets() -> None:
    """The pin check sits between loading the feed and compiling on it."""
    builder = _load_builder_module()
    source = inspect.getsource(builder._main)
    loaded = source.index("ledger_artifact = load_ledger_consumer_artifact(")
    checked = source.index("_check_committed_us_ledger_feed_pin(")
    compiled = source.index("target_registry = compile_us_fiscal_target_registry(")
    assert loaded < checked < compiled
    assert source.count("_check_committed_us_ledger_feed_pin(") == 1


def test_main_holds_the_esi_anchor_to_the_feed_before_compiling_targets() -> None:
    """microcosm#454: the anchor-versus-feed check runs on the pinned feed."""
    builder = _load_builder_module()
    source = inspect.getsource(builder._main)
    checked = source.index("_check_committed_us_ledger_feed_pin(")
    anchored = source.index(
        "_check_us_esi_anchor_against_feed(\n        ledger_artifact.facts"
    )
    compiled = source.index("target_registry = compile_us_fiscal_target_registry(")
    assert checked < anchored < compiled
    assert source.count("_check_us_esi_anchor_against_feed(") == 1
    # The same list reaches the evidence file.
    assert "_esi_anchor_feed_evidence(\n" in source


def _b4923c_facts(values: dict[int, int]) -> list[dict]:
    return [
        {
            "layout": {
                "record_set_id": f"bea_nipa.cy{year}.private_group_health_insurance"
            },
            "value": value,
        }
        for year, value in values.items()
    ]


def test_the_esi_anchor_feed_check_passes_on_the_banked_series(tmp_path) -> None:
    builder = _load_builder_module()
    facts = _b4923c_facts(
        {2023: 923_195_000_000, 2024: 977_034_000_000, 2025: 1_027_929_000_000}
    )
    with armed_national_gate_battery(builder, tmp_path / "out"):
        assert builder._check_us_esi_anchor_against_feed(facts) == []


def test_the_esi_anchor_feed_check_refuses_a_feed_that_disagrees(tmp_path) -> None:
    """A revised or missing B4923C fact stops a release build: the gate
    battery blocks on the entry, with the flags that waive it."""
    builder = _load_builder_module()
    # BEA's pre-revision 2024 value, and no 2025 fact.
    facts = _b4923c_facts({2023: 923_195_000_000, 2024: 1_002_920_000_000})
    with (
        armed_national_gate_battery(builder, tmp_path / "out"),
        pytest.raises(
            RuntimeError, match=re.escape("[us_national_esi_anchor_feed]")
        ) as stopped,
    ):
        builder._check_us_esi_anchor_against_feed(facts)
    assert "--allow-unpinned-feed or --allow-esi-premium-gaps" in str(stopped.value)


@pytest.mark.parametrize(
    ("allow_unpinned_feed", "allow_esi_premium_gaps"),
    [(True, False), (False, True), (True, True)],
)
def test_a_waived_esi_anchor_feed_mismatch_stays_on_the_record(
    tmp_path, allow_unpinned_feed, allow_esi_premium_gaps
) -> None:
    """A diagnostic flag lets the build go on; the difference is recorded."""
    builder = _load_builder_module()
    facts = _b4923c_facts({2023: 923_195_000_000, 2024: 1_002_920_000_000})
    with armed_national_gate_battery(
        builder,
        tmp_path / "out",
        allow_unpinned_feed=allow_unpinned_feed,
        allow_esi_premium_gaps=allow_esi_premium_gaps,
    ):
        mismatches = builder._check_us_esi_anchor_against_feed(facts)
    assert len(mismatches) == 2
    evidence = builder._esi_anchor_feed_evidence(mismatches, enforced=False)
    assert evidence == {
        "enforced": False,
        "matches": False,
        "mismatches": mismatches,
    }
    assert any("1002920000000" in item for item in evidence["mismatches"])
    assert any("cy2025" in item for item in evidence["mismatches"])


# SPM measurement composition refusal
# ---------------------------------------------------------------------------


def _spm_frame(people: list[dict]) -> Frame:
    """A US frame from ``{spm, age, **role columns}`` specs, one household."""
    from microcosm.frame.units import US_SCHEMA

    role_columns = (
        "is_spm_independent_minor_role",
        "is_household_head",
        "is_household_spouse",
    )
    rows = []
    for index, person in enumerate(people, start=1):
        row = {
            "person_id": index,
            "person_household_id": 1,
            "person_tax_unit_id": 1,
            "person_spm_unit_id": int(person["spm"]),
            "person_family_id": 1,
            "person_marital_unit_id": index,
            "age": float(person["age"]),
        }
        for column in role_columns:
            if any(column in candidate for candidate in people):
                row[column] = bool(person.get(column, False))
        rows.append(row)
    person_table = pd.DataFrame(rows)
    return Frame(
        {
            "person": person_table,
            "household": pd.DataFrame({"household_id": [1]}),
            "tax_unit": pd.DataFrame({"tax_unit_id": [1]}),
            "spm_unit": pd.DataFrame(
                {"spm_unit_id": sorted({int(p["spm"]) for p in people})}
            ),
            "family": pd.DataFrame({"family_id": [1]}),
            "marital_unit": pd.DataFrame(
                {"marital_unit_id": person_table["person_marital_unit_id"].tolist()}
            ),
        },
        US_SCHEMA,
        {"household": Weights(np.array([100.0]), WeightKind.CALIBRATED)},
    )


def test__spm_composition_gate__minor_only_unit__fails_by_name() -> None:
    """The release must name the unit and the remedy, not re-raise the engine's
    anonymous population-wide ``SPM_COMPOSITION_REQUIRED``."""
    builder = _load_builder_module()
    frame = _spm_frame([{"spm": 1, "age": 40}, {"spm": 2, "age": 16}])

    failures, details = builder._spm_composition_gate_failures(frame, stage="unit test")

    assert len(failures) == 1
    # The batched raise prefixes "Release gates failed: " to the joined lines.
    assert failures[0].startswith("SPM measurement composition failed (unit test): ")
    assert "SPM_COMPOSITION_REQUIRED" in failures[0]
    # The single-sourced remedy travels with the refusal.
    assert "Remedy:" in failures[0]
    assert "spm_unit_id(s): 2" in failures[0]
    assert details["evaluated"] is True
    assert details["n_units_without_classified_adult"] == 1


def test__spm_composition_gate__every_unit_classified__contributes_no_failure() -> None:
    builder = _load_builder_module()
    frame = _spm_frame([{"spm": 1, "age": 40}, {"spm": 2, "age": 18}])

    failures, details = builder._spm_composition_gate_failures(frame, stage="unit test")

    assert failures == []
    assert details["evaluated"] is True
    assert details["n_units"] == 2
    assert details["n_units_without_classified_adult"] == 0


def test__spm_composition_gate__source_role_rescues_the_minor() -> None:
    builder = _load_builder_module()
    frame = _spm_frame(
        [
            {"spm": 1, "age": 40, "is_spm_independent_minor_role": False},
            {"spm": 2, "age": 16, "is_spm_independent_minor_role": True},
        ]
    )

    failures, details = builder._spm_composition_gate_failures(frame, stage="unit test")

    assert failures == []
    assert details["role_source"] == "source_column"
    assert details["n_units_without_classified_adult"] == 0


def test__spm_composition_gate__unclassifiable_frame__is_a_named_gate_failure() -> None:
    """A frame the rule cannot read must not kill the build with a bare
    ``ValueError`` out of the check.

    policyengine-us registers ``age`` as an input-only variable with
    ``default_value = 40``, so an export carrying no ``age`` column is not a
    population the engine would refuse — but it is a population this gate
    cannot vouch for either. It becomes one more line in the tool's batched
    ``Release gates failed:`` report, naming the reason, rather than a
    traceback from inside ``check_spm_composition``.
    """
    builder = _load_builder_module()
    frame = _spm_frame([{"spm": 1, "age": 40}])
    person = frame.table("person").drop(columns=["age"])
    stripped = Frame(
        {
            entity: (person if entity == "person" else frame.table(entity))
            for entity in frame.entities
        },
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )

    failures, details = builder._spm_composition_gate_failures(
        stripped, stage="unit test"
    )

    assert len(failures) == 1
    assert failures[0].startswith("SPM measurement composition failed (unit test): ")
    assert "cannot be classified" in failures[0]
    assert "no 'age' column" in failures[0]
    assert details == {
        "evaluated": False,
        "error": details["error"],
    }
    assert "no 'age' column" in details["error"]


def test__spm_composition_report__unclassifiable_frame__raises_for_the_advisory(
    monkeypatch,
) -> None:
    """The pre-calibration advisory catches this; the graded point re-raises it.

    A frame with no ``age`` column cannot be classified at all. The report
    function must surface that as a ValueError naming the column, so the
    advisory's ``except (KeyError, ValueError)`` can degrade to a notice while
    the export-frame assertion still refuses.
    """
    builder = _load_builder_module()
    frame = _spm_frame([{"spm": 1, "age": 40}])
    person = frame.table("person").drop(columns=["age"])
    stripped = Frame(
        {
            entity: (person if entity == "person" else frame.table(entity))
            for entity in frame.entities
        },
        frame.schema,
        {entity: frame.weights_for(entity) for entity in frame.weighted_entities},
    )

    with pytest.raises(ValueError, match="no 'age' column"):
        builder._spm_composition_report(stripped)


def test__spm_composition_report__frame_without_spm_units__raises_for_the_advisory() -> (
    None
):
    """A real frame whose schema declares no ``spm_unit`` raises ``ValueError``.

    ``Frame.table`` refuses an undeclared entity with ``ValueError``, so a
    household-only pool degrades the pre-calibration advisory to a notice
    through the same ``except (KeyError, ValueError)`` — no broader catch, and
    no attribute the real frame lacks, is needed for that.
    """
    builder = _load_builder_module()
    frame = Frame(
        {
            "person": pd.DataFrame(
                {
                    "person_id": [1, 2],
                    "person_household_id": [1, 1],
                    "age": [40.0, 16.0],
                }
            ),
            "household": pd.DataFrame({"household_id": [1]}),
        },
        EntitySchema(group_entities=("household",)),
        {"household": Weights(np.array([100.0]), WeightKind.CALIBRATED)},
    )

    with pytest.raises(ValueError, match="Unknown entity 'spm_unit'"):
        builder._spm_composition_report(frame)


def _names_entry(call, entry_id: str) -> bool:
    """Whether ``call``'s first argument is the gate battery entry ``entry_id``."""

    import ast

    return bool(call.args) and (
        isinstance(call.args[0], ast.Constant) and call.args[0].value == entry_id
    )


def test_spm_composition_gate_rides_the_batched_pre_export_raise() -> None:
    """Pin the WIRING, not just the helper.

    Every other test here calls ``_spm_composition_gate_failures`` directly, so
    deleting its site from ``_main()`` would leave them all green while the
    release stopped refusing anything. The site evaluates the gate battery's
    ``us_national_spm_composition`` entry, whose binding calls the gate
    (microcosm#1585 item 11). This is the same AST ordering idiom
    ``test_release_h5_write_sits_between_batched_raise_and_smoke`` uses, and it
    pins the three properties the placement exists for: the gate is evaluated
    exactly once, its verdict joins the single batched pre-export failure list,
    and that refusal is recorded before both the export H5 write and the
    calibration NPZ write. A refused build writes its H5 for evaluation and
    raises once its record is written, so it is never certified
    (microcosm#1585 item 11, PR 4a).
    """
    import ast
    import inspect

    builder = _load_builder_module()
    source = inspect.getsource(builder._main)
    tree = ast.parse(source)

    gate_calls: list[int] = []
    extends: list[int] = []
    batched_raises: list[int] = []
    writes: list[int] = []
    npz_writes: list[int] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == "build_refusal"
            and "terminal_gate_failures" in (ast.get_source_segment(source, node) or "")
        ):
            batched_raises.append(node.lineno)
        elif isinstance(node, ast.Call):
            func = node.func
            name = (
                func.attr
                if isinstance(func, ast.Attribute)
                else getattr(func, "id", None)
            )
            if name == "_national_batched_gate" and _names_entry(
                node, "us_national_spm_composition"
            ):
                gate_calls.append(node.lineno)
            elif name == "write_dataset":
                writes.append(node.lineno)
            elif name == "_write_npz":
                npz_writes.append(node.lineno)
            elif name == "extend" and "spm_composition_failures" in (
                ast.get_source_segment(source, node) or ""
            ):
                extends.append(node.lineno)

    assert len(gate_calls) == 1, (
        "main() must classify the export frame's SPM measurement composition "
        f"exactly once; found {gate_calls}"
    )
    assert len(extends) == 1, (
        "the gate's verdict must join terminal_gate_failures, or a failing "
        f"export is exported anyway; found {extends}"
    )
    # The refusal is restated after the written file's checks, before the
    # build record (microcosm#1585 item 11, PR 4a); the first is the
    # batched pre-export refusal.
    assert len(batched_raises) == 2, batched_raises
    refusal = min(batched_raises)
    assert len(writes) == 1, writes
    assert len(npz_writes) == 1, npz_writes
    assert gate_calls[0] < extends[0] < refusal < writes[0] < npz_writes[0], (
        "Ordering contract violated: the SPM composition gate "
        f"({gate_calls[0]}) must be evaluated and extended into the batch "
        f"({extends[0]}) before the batched pre-export refusal "
        f"({refusal}), which must precede the export H5 write "
        f"({writes[0]}) and the calibration NPZ write ({npz_writes[0]})."
    )


def test_spm_composition_gate_is_not_guarded_by_skip_reform_validation() -> None:
    """The check needs no engine and no reform-validation machinery.

    ``--skip-reform-validation``'s help is "Do not emit reform_validation.json
    for this release" — nothing in it suggests it also disables a data-integrity
    gate. Walking the ``if not args.skip_reform_validation:`` bodies proves the
    gate call is not inside one, rather than trusting indentation.
    """
    import ast
    import inspect

    builder = _load_builder_module()
    source = inspect.getsource(builder._main)
    tree = ast.parse(source)

    def guarded_lines(source: str) -> set[int]:
        lines: set[int] = set()
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.If):
                continue
            if "args.skip_reform_validation" not in (
                ast.get_source_segment(source, node.test) or ""
            ):
                continue
            for branch in (*node.body, *node.orelse):
                for inner in ast.walk(branch):
                    if hasattr(inner, "lineno"):
                        lines.add(inner.lineno)
        return lines

    # Reform validation runs in certification (microcosm#1585 item 11, PR
    # 4a), where the guard lives; the gate runs in the build.
    certify_source = inspect.getsource(builder._certify_us_build)
    assert guarded_lines(certify_source), (
        "expected at least one --skip-reform-validation guard"
    )
    certify = _builder_function(builder, "_certify_us_build")
    assert not _calls_named(certify, "_spm_composition_gate_failures")
    assert not [
        node
        for node in ast.walk(certify)
        if isinstance(node, ast.Call)
        and _names_entry(node, "us_national_spm_composition")
    ]
    skipped_lines = guarded_lines(source)
    gate_calls = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "_national_batched_gate"
        and _names_entry(node, "us_national_spm_composition")
    ]
    assert gate_calls and not skipped_lines.intersection(gate_calls), (
        "--skip-reform-validation must not disable the SPM composition gate; "
        f"gate call at {gate_calls} sits inside one of its branches"
    )


# ---------------------------------------------------------------------------
# eCPS parity: the pinned reference's retired layer names are graded under the
# live engine names (route A, 2026-09-23: the first fresh-base release on
# policyengine-us 2.2.1 refused "would_claim_wic: reference populates 100.0%
# of records, candidate is all-zero" although takes_up_wic_if_eligible was
# populated).
# ---------------------------------------------------------------------------


def test_ecps_reference_layers_project_the_wic_rename() -> None:
    builder = _load_builder_module()

    projected, applied = builder._project_ecps_reference_layers(
        {"would_claim_wic": 1.0, "employment_income": 0.5}
    )

    assert projected == {"takes_up_wic_if_eligible": 1.0, "employment_income": 0.5}
    assert applied == {"would_claim_wic": "takes_up_wic_if_eligible"}


def test_ecps_reference_projection_refuses_to_merge_two_layers() -> None:
    builder = _load_builder_module()

    with pytest.raises(ValueError, match="would merge two layers"):
        builder._project_ecps_reference_layers(
            {"would_claim_wic": 1.0, "takes_up_wic_if_eligible": 0.4}
        )


def _parity_reference(builder, shares):
    from microcosm.build.us_runtime.parity_reference import (
        EcpsParityReference,
        EcpsParitySource,
    )

    return EcpsParityReference(
        source=EcpsParitySource(
            repo_id="synthetic/ecps-parity-fixture",
            repo_type="model",
            filename="enhanced_cps_2024.h5",
            revision="synthetic",
            sha256="0" * 64,
            vintage="synthetic",
            period="2024",
        ),
        nonzero_shares=shares,
    )


def test_ecps_parity_gate_grades_the_renamed_wic_layer_live(monkeypatch) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        builder, "_engine_input_variables", lambda: ("takes_up_wic_if_eligible",)
    )
    monkeypatch.setattr(
        builder,
        "us_nonzero_shares",
        lambda frame, *, columns: {"takes_up_wic_if_eligible": 0.42},
    )

    gate = builder._ecps_parity_gate(
        object(),
        reference=_parity_reference(builder, {"would_claim_wic": 1.0}),
        known_gaps=(),
    )

    assert gate.passed, gate.failures
    assert gate.details["reference_layer_renames"] == {
        "would_claim_wic": "takes_up_wic_if_eligible"
    }


def test_ecps_parity_gate_still_fails_an_empty_renamed_layer(monkeypatch) -> None:
    builder = _load_builder_module()
    monkeypatch.setattr(
        builder, "_engine_input_variables", lambda: ("takes_up_wic_if_eligible",)
    )
    monkeypatch.setattr(
        builder,
        "us_nonzero_shares",
        lambda frame, *, columns: {"takes_up_wic_if_eligible": 0.0},
    )

    gate = builder._ecps_parity_gate(
        object(),
        reference=_parity_reference(builder, {"would_claim_wic": 1.0}),
        known_gaps=(),
    )

    assert not gate.passed
    assert gate.failures[0].startswith("takes_up_wic_if_eligible:")


# Known-gap exemptions resolve through the same rename register (gate peer P2
# on #994): a register entry spelled with the reference's retired name must
# exempt, go stale on, and go dormant on the live layer exactly as the
# live-name entry does.

_WIC_SPELLINGS = ("would_claim_wic", "takes_up_wic_if_eligible")


#: Reference vintages the exemption projection must not depend on: the pinned
#: historical spelling, a re-pinned reference already on the live name (no
#: layer rename applies), and one that does not populate WIC at all.
_WIC_REFERENCES = (
    {"would_claim_wic": 1.0},
    {"takes_up_wic_if_eligible": 1.0},
    {"employment_income": 0.5},
)


def _wic_parity_gate(monkeypatch, *, candidate_share, gap_names, reference=None):
    builder = _load_builder_module()
    reference_shares = {"would_claim_wic": 1.0} if reference is None else reference
    # The candidate populates every non-WIC reference layer, so only the WIC
    # layer and its exemption decide the verdict.
    candidate_shares = {
        name: share
        for name, share in reference_shares.items()
        if name not in _WIC_SPELLINGS
    }
    candidate_shares["takes_up_wic_if_eligible"] = candidate_share
    monkeypatch.setattr(
        builder, "_engine_input_variables", lambda: tuple(candidate_shares)
    )
    monkeypatch.setattr(
        builder, "us_nonzero_shares", lambda frame, *, columns: candidate_shares
    )
    return builder._ecps_parity_gate(
        object(),
        reference=_parity_reference(builder, reference_shares),
        known_gaps=tuple(
            builder.ParityKnownGap(
                variable=name,
                reason=f"reason filed as {name}",
                issue="PolicyEngine/microcosm#994",
            )
            for name in gap_names
        ),
    )


@pytest.mark.parametrize("spelling", _WIC_SPELLINGS)
def test_ecps_parity_gate_exempts_an_empty_wic_layer_under_either_spelling(
    monkeypatch, spelling
) -> None:
    gate = _wic_parity_gate(monkeypatch, candidate_share=0.0, gap_names=(spelling,))

    assert gate.passed, gate.failures
    assert gate.details["gaps"] == 0
    assert gate.details["exempted"] == ["takes_up_wic_if_eligible"]
    assert gate.details["stale_exemptions"] == []
    assert gate.details["dormant_exemptions"] == []
    entry = {
        "reason": f"reason filed as {spelling}",
        "issue": "PolicyEngine/microcosm#994",
    }
    if spelling == "would_claim_wic":
        entry["register_name"] = "would_claim_wic"
        assert gate.details["known_gap_renames"] == {
            "would_claim_wic": "takes_up_wic_if_eligible"
        }
    else:
        assert gate.details["known_gap_renames"] == {}
    assert gate.details["known_gaps"] == {"takes_up_wic_if_eligible": entry}


@pytest.mark.parametrize("spelling", _WIC_SPELLINGS)
def test_ecps_parity_gate_flags_a_stale_wic_exemption_under_either_spelling(
    monkeypatch, spelling
) -> None:
    gate = _wic_parity_gate(monkeypatch, candidate_share=0.42, gap_names=(spelling,))

    assert not gate.passed
    assert len(gate.failures) == 1
    assert gate.failures[0].startswith("Stale known-gap exemptions")
    assert "takes_up_wic_if_eligible" in gate.failures[0]
    assert gate.details["stale_exemptions"] == ["takes_up_wic_if_eligible"]
    assert gate.details["dormant_exemptions"] == []


@pytest.mark.parametrize("reference", _WIC_REFERENCES)
@pytest.mark.parametrize("candidate_share", (0.0, 0.42))
def test_ecps_parity_gate_grades_a_historical_exemption_like_the_live_one(
    monkeypatch, candidate_share, reference
) -> None:
    # The exemption resolves through the rename register on its own, not only
    # when the reference itself carried the retired name.
    historical, live = (
        _wic_parity_gate(
            monkeypatch,
            candidate_share=candidate_share,
            gap_names=(spelling,),
            reference=reference,
        )
        for spelling in _WIC_SPELLINGS
    )

    provenance_keys = {"known_gaps", "known_gap_renames"}
    assert historical.passed == live.passed
    assert historical.failures == live.failures
    assert {
        key: value
        for key, value in historical.details.items()
        if key not in provenance_keys
    } == {
        key: value for key, value in live.details.items() if key not in provenance_keys
    }


@pytest.mark.parametrize("spelling", _WIC_SPELLINGS)
def test_ecps_parity_gate_reports_a_wic_exemption_dormant_under_either_spelling(
    monkeypatch, spelling
) -> None:
    # A reference that does not populate WIC: the exemption is dormant on the
    # live layer, never on the retired name.
    gate = _wic_parity_gate(
        monkeypatch,
        candidate_share=0.0,
        gap_names=(spelling,),
        reference={"employment_income": 0.5},
    )

    assert gate.passed, gate.failures
    assert gate.details["exempted"] == ["takes_up_wic_if_eligible"]
    assert gate.details["dormant_exemptions"] == ["takes_up_wic_if_eligible"]
    assert gate.details["stale_exemptions"] == []


@pytest.mark.parametrize("spelling", _WIC_SPELLINGS)
def test_ecps_parity_gate_projects_the_exemption_against_a_live_name_reference(
    monkeypatch, spelling
) -> None:
    # A re-pinned reference already on the live name applies no layer rename;
    # the historical exemption must still exempt the empty live layer.
    reference = {"takes_up_wic_if_eligible": 1.0}
    empty = _wic_parity_gate(
        monkeypatch, candidate_share=0.0, gap_names=(spelling,), reference=reference
    )
    populated = _wic_parity_gate(
        monkeypatch, candidate_share=0.42, gap_names=(spelling,), reference=reference
    )

    assert empty.details["reference_layer_renames"] == {}
    assert empty.passed, empty.failures
    assert empty.details["exempted"] == ["takes_up_wic_if_eligible"]
    assert not populated.passed
    assert populated.details["stale_exemptions"] == ["takes_up_wic_if_eligible"]


@pytest.mark.parametrize("gap_names", (_WIC_SPELLINGS, _WIC_SPELLINGS[::-1]))
def test_ecps_parity_gate_refuses_one_layer_exempted_under_both_spellings(
    monkeypatch, gap_names
) -> None:
    with pytest.raises(ValueError, match="would merge two exemptions"):
        _wic_parity_gate(monkeypatch, candidate_share=0.0, gap_names=gap_names)


def test_ecps_known_gap_projection_refuses_identical_entries_too() -> None:
    # Mirrors the reference-layer collision rule: two register entries for one
    # live layer are refused even when they agree, so the register names the
    # gap once.
    builder = _load_builder_module()
    gaps = tuple(
        builder.ParityKnownGap(
            variable=name, reason="same reason", issue="PolicyEngine/microcosm#994"
        )
        for name in _WIC_SPELLINGS
    )

    with pytest.raises(ValueError, match="would merge two exemptions"):
        builder._project_ecps_known_gaps(gaps)


def test_checked_in_known_gap_register_projects_without_collision() -> None:
    builder = _load_builder_module()
    register = builder.load_ecps_parity_known_gaps()

    projected, applied = builder._project_ecps_known_gaps(register)

    assert len(projected) == len(register)
    assert all(
        builder.REFERENCE_ECPS_LAYER_RENAMES[historical] == live
        for historical, live in applied.items()
    )


def test_shipped_registers_pass_the_register_consistency_preflight() -> None:
    # The exact preflight main() runs (microcosm#377). The parity known-gap
    # register now reaches it by name (it used to arrive as ParityKnownGap
    # objects and never intersect a column), so pin that the shipped
    # registers are consistent with it in play.
    builder = _load_builder_module()

    gate = builder.us_register_consistency_gate(
        degenerate_reviewed_exclusions=builder.US_DEGENERATE_INPUT_REVIEWED_EXCLUSIONS,
        documented_absent_inputs=builder.US_DOCUMENTED_ABSENT_INPUTS,
        nonconstant_required_columns=builder.US_HEALTH_INPUT_NONCONSTANT_COLUMNS,
    )

    assert gate.passed, gate.failures


# ---------------------------------------------------------------------------
# --target-surface: calibrate the national release to national + state targets
# (Max, 2026-09-23, route A d122). The parity and profile-coverage gates keep
# running on the full compiled surface; only the calibrated specs narrow.
# ---------------------------------------------------------------------------


def _surface_spec(name: str, **metadata) -> TargetSpec:
    return TargetSpec(
        name=name,
        entity="household",
        value=1.0,
        measure=f"{name}_measure",
        source="synthetic",
        metadata=metadata,
    )


def test_target_surface_defaults_to_full_and_accepts_national_state() -> None:
    builder = _load_builder_module()
    base = ["--ledger-facts", "facts.jsonl", "--out", "release"]

    assert builder._parse_args(base).target_surface == "full"
    assert (
        builder._parse_args(
            [*base, "--target-surface", "national_state"]
        ).target_surface
        == "national_state"
    )
    with pytest.raises(SystemExit):
        builder._parse_args([*base, "--target-surface", "state"])


def test_national_state_surface_drops_every_cd_classified_target() -> None:
    builder = _load_builder_module()
    specs = (
        _surface_spec("us_income_tax", ledger_geography_level="us"),
        _surface_spec("ca_agi", ledger_geography_level="state", state_fips="06"),
        _surface_spec(
            "cd_0601_agi",
            ledger_geography_level="congressional_district",
            congressional_district_geoid="0601",
        ),
        # A state-geography row sourced from the SOI CD file is CD-classified.
        _surface_spec(
            "ca_total_from_cd_file",
            ledger_geography_level="state",
            ledger_source_record_id="irs_soi.ty2023.congressional_district_2022.ca_total",
        ),
    )

    kept, receipt = builder._select_target_surface(specs, "national_state")

    assert [spec.name for spec in kept] == ["us_income_tax", "ca_agi"]
    assert receipt == {
        "mode": "national_state",
        "compiled_targets": 4,
        "calibrated_targets": 2,
        "dropped_congressional_district_targets": 2,
    }


def test_national_state_surface_refuses_a_drop_that_no_exclusion_names(
    monkeypatch,
) -> None:
    """The receipt counts each dropped row under the exclusion that names it.
    A selection that drops a row that the exclusion does not name, as a clause
    added to the mode later could, is refused instead of being counted as a
    district row."""

    from types import SimpleNamespace

    from microcosm.calibrate import target_sets

    builder = _load_builder_module()
    specs = (
        _surface_spec("us_income_tax", ledger_geography_level="us"),
        _surface_spec("ca_agi", ledger_geography_level="state", state_fips="06"),
        _surface_spec(
            "cd_0601_agi",
            ledger_geography_level="congressional_district",
            congressional_district_geoid="0601",
        ),
    )
    real = target_sets.select_target_set

    def drops_the_state_row_too(*args, **kwargs):
        selection = real(*args, **kwargs)
        return SimpleNamespace(
            specs=tuple(spec for spec in selection.specs if spec.name != "ca_agi")
        )

    monkeypatch.setattr(target_sets, "select_target_set", drops_the_state_row_too)
    with pytest.raises(ValueError, match="dropped 1 target.s. that its exclusion"):
        builder._select_target_surface(specs, "national_state")


def test_full_surface_keeps_every_target() -> None:
    builder = _load_builder_module()
    specs = (
        _surface_spec("us_income_tax"),
        _surface_spec("cd_0601_agi", congressional_district_geoid="0601"),
    )

    kept, receipt = builder._select_target_surface(specs, "full")

    assert kept == specs
    assert receipt["dropped_congressional_district_targets"] == 0


def test_target_surface_refuses_an_unknown_mode_or_an_empty_surface() -> None:
    builder = _load_builder_module()
    cd_only = (_surface_spec("cd_0601_agi", congressional_district_geoid="0601"),)

    with pytest.raises(ValueError, match="Unknown target surface"):
        builder._select_target_surface(cd_only, "state")
    with pytest.raises(ValueError, match="keeps no targets"):
        builder._select_target_surface(cd_only, "national_state")


def _surface_source_coverage(builder, target_surface_selection):
    # The composition _main writes to us_source_coverage.json.
    active, surface_exclusions = builder._source_coverage_aliases(
        target_surface_selection
    )
    return builder.us_source_coverage_diagnostics(
        active_target_aliases=active,
        reviewed_exclusions={
            **builder._reviewed_exclusions(active),
            **surface_exclusions,
        },
    )


def test_full_surface_source_coverage_counts_cd_sources_active() -> None:
    builder = _load_builder_module()

    active, surface_exclusions = builder._source_coverage_aliases(None)
    coverage = _surface_source_coverage(builder, None)

    assert surface_exclusions == {}
    for alias in builder.CONGRESSIONAL_DISTRICT_SOURCE_ALIASES:
        assert alias in active
        assert alias in coverage["active_target_aliases"]
        assert alias not in coverage["reviewed_exclusions"]
    assert coverage["gate"]["passed"] is True


def test_national_state_surface_source_coverage_excludes_dropped_cd_sources() -> None:
    from microcosm.data.contract import _check_source_coverage_diagnostics

    builder = _load_builder_module()
    specs = (
        _surface_spec("us_income_tax", ledger_geography_level="us"),
        _surface_spec(
            "cd_0601_agi",
            ledger_geography_level="congressional_district",
            congressional_district_geoid="0601",
        ),
    )
    _, receipt = builder._select_target_surface(specs, "national_state")

    coverage = _surface_source_coverage(builder, receipt)

    assert coverage["gate"] == {
        "name": "us_source_coverage",
        "passed": True,
        "failures": [],
    }
    for alias in builder.CONGRESSIONAL_DISTRICT_SOURCE_ALIASES:
        assert alias not in coverage["active_target_aliases"]
        reason = coverage["reviewed_exclusions"][alias]
        assert "--target-surface national_state dropped all 1 " in reason
        # Where the manifests record the selection in the build-folder layout
        # (microcosm#1570): the release manifest's top level, and the build
        # manifest's calibration block.
        assert "build.target_surface_selection" not in reason
        assert "release_manifest.json target_surface_selection" in reason
        assert "build_manifest.json calibration.target_surface_selection" in reason
    population = coverage["hard_target_families"]["population_age_sex"]
    assert (
        "census-acs-s0101-congressional-district-age-2024"
        not in population["covered_package_aliases"]
    )
    # Every other alias keeps its fiscal-refresh standing.
    full = _surface_source_coverage(builder, None)
    assert set(full["active_target_aliases"]) - set(
        coverage["active_target_aliases"]
    ) == set(builder.CONGRESSIONAL_DISTRICT_SOURCE_ALIASES)
    # The publisher's contract check accepts the artifact.
    failures: list[str] = []
    _check_source_coverage_diagnostics(
        {**coverage, "fiscal_target_sources": {}}, failures
    )
    assert failures == []


def test_main_derives_source_coverage_aliases_from_the_target_surface() -> None:
    builder = _load_builder_module()
    main_source = inspect.getsource(builder._main)
    certify_source = inspect.getsource(builder._certify_us_build)

    assert _recorded(builder, "target_surface_selection") == "target_surface_selection"
    assert "_source_coverage_aliases(\n        target_surface_selection\n    )" in (
        certify_source
    )
    for alias in builder.CONGRESSIONAL_DISTRICT_SOURCE_ALIASES:
        assert f'"{alias}",' not in main_source
        assert f'"{alias}",' not in certify_source


@pytest.mark.parametrize(
    ("exit_code", "expected_status"),
    [(None, "completed"), (0, "completed"), (1, "failed"), (2, "failed")],
)
def test_main_reports_actual_dry_run_outcome(
    monkeypatch, exit_code, expected_status
) -> None:
    from microcosm.build.telemetry_emitter import TelemetryRun
    from test_support.microcosm_build.telemetry import FakeTelemetryEmitter

    builder = _load_builder_module()
    emitter = FakeTelemetryEmitter(TelemetryRun("dry-run", "US", "us_fiscal_refresh"))
    emitter.transition_stage("validation")
    monkeypatch.setattr(builder, "_ACTIVE_EMITTER", emitter)
    monkeypatch.setattr(builder, "_ACTIVE_PROGRESS", None)
    monkeypatch.setattr(builder, "_main", lambda argv: exit_code)

    if exit_code is None:
        builder.main([])
    else:
        with pytest.raises(SystemExit) as result:
            builder.main([])
        assert result.value.code == exit_code

    run_events = [event for event in emitter.events if event["event_type"] == "run"]
    assert len(run_events) == 1
    assert run_events[0]["status"] == expected_status
    assert emitter.events[1]["status"] == expected_status
    assert not emitter.available
    if expected_status == "failed":
        assert str(exit_code) in run_events[0]["message"]
        assert run_events[0]["details"]["failure_class"] == "build_failure"


def test_a_dry_run_reports_a_waived_esi_anchor_feed_mismatch(tmp_path) -> None:
    """microcosm#454: a dry run stops before esi_premiums.json, so the report
    carries a B4923C difference that --allow-unpinned-feed let through."""

    builder = _load_builder_module()
    args = SimpleNamespace(
        evidence_release=False,
        allow_qrf_tail_concentration=False,
        allow_input_mass_drift=False,
        allow_ecps_parity_gaps=False,
        allow_input_coverage_gaps=False,
        allow_esi_premium_gaps=False,
        allow_unpinned_feed=True,
    )
    dry_run = builder._ReleaseDryRun(
        args=args,
        argv=("--allow-unpinned-feed",),
        report_path=Path("report.json"),
        margins=SimpleNamespace(to_dict=lambda: {}),
        git_dirty=False,
        started=0.0,
    )
    assert dry_run.inputs()["esi_anchor_feed"] == {
        "enforced": False,
        "matches": True,
        "mismatches": [],
    }
    facts = _b4923c_facts({2023: 923_195_000_000, 2024: 1_002_920_000_000})
    with armed_national_gate_battery(
        builder, tmp_path / "out", allow_unpinned_feed=True
    ):
        dry_run.esi_anchor_feed_mismatches = builder._check_us_esi_anchor_against_feed(
            facts
        )
    inputs = dry_run.inputs()
    assert inputs["waivers"]["allow_unpinned_feed"] is True
    assert inputs["esi_anchor_feed"]["enforced"] is False
    assert inputs["esi_anchor_feed"]["matches"] is False
    assert len(inputs["esi_anchor_feed"]["mismatches"]) == 2


def test_esi_premium_signal_evidence_keeps_a_waived_failure_on_the_record() -> None:
    """microcosm#454: --allow-esi-premium-gaps records, it does not erase.

    The evidence file carries the base and export signal verdicts, so a build
    that waived an assignment failure still says which check was red. A gate
    that never ran (it crashed under earlier failures) is recorded as such.
    """

    builder = _load_builder_module()
    failed = builder.GateResult(
        name="esi_premiums_signal",
        passed=False,
        failures=("ESI premiums: 100 employer premium(s) outside employed ...",),
    )
    assert builder._esi_premiums_signal_evidence(failed) == {
        "evaluated": True,
        "passed": False,
        "failures": ["ESI premiums: 100 employer premium(s) outside employed ..."],
    }
    assert builder._esi_premiums_signal_evidence(None) == {"evaluated": False}


def test_a_build_that_must_send_telemetry_stops_before_any_input_without_an_emitter(
    monkeypatch, tmp_path
) -> None:
    """MICROCOSM_TELEMETRY_REQUIRED=1 and no emitter: the build's first call raises.

    The build starts its emitter right after reading its arguments, so with
    the real adapter (not the shared fixture's in-memory one) it stops before
    its first check, download or write.
    """

    from microcosm.build import telemetry_emitter
    from test_support.microcosm_build.telemetry import ADAPTER_START

    builder = _load_builder_module()
    monkeypatch.setattr(
        telemetry_emitter.LocalTelemetryEmitter, "start", classmethod(ADAPTER_START)
    )
    monkeypatch.setenv("MICROCOSM_TELEMETRY_REQUIRED", "1")
    monkeypatch.setenv(
        "MICROCOSM_EMITTER_COMMAND", str(tmp_path / "missing" / "microcosm-emitter")
    )
    output = tmp_path / "out"
    monkeypatch.setattr(
        builder,
        "_parse_args",
        lambda argv: SimpleNamespace(
            staging_run_id="observed-run",
            release_id="release-id",
            dry_run_gates_report=None,
            out=output,
            maximum_microsim_batch_size=None,
            # The parser's default: not a sample build.
            sample=None,
        ),
    )

    def went_on(*args, **kwargs):
        pytest.fail("the build went on without the emitter it must use")

    # The build's next steps after starting its emitter.
    monkeypatch.setattr(builder._ReleaseDryRun, "start", went_on)
    monkeypatch.setattr(builder, "_git_dirty", went_on)

    with pytest.raises(telemetry_emitter.TelemetryRequiredError) as raised:
        builder.main([])

    assert raised.value.reason == "command_not_found"
    assert builder._ACTIVE_EMITTER is None
    assert not output.exists()


# ---------------------------------------------------------------------------
# Build, then certify (microcosm#1585 item 11, PR 4a): the build ends with its
# record; certification runs from it.
# ---------------------------------------------------------------------------


def _build_record_fixture(
    builder,
    tmp_path: Path,
    *,
    terminal_gate_failures=(),
    staging=None,
    staging_settings=None,
    stage_resource_use=None,
    sample=None,
) -> tuple[Path, dict]:
    """A minimal finished build: the files certification reads, and its record.

    Its gate evidence is two of the build's files; the build wrote no ESI
    premium evidence, and the smoke's is certification's to write.
    ``stage_resource_use``, when given, is what the build run recorded of its
    stages' memory and CPU use.
    """

    release_root = tmp_path / "build"
    # The build's own directory (microcosm#1585 item 11): a build has no tier,
    # so it writes no release directory.
    release_dir = release_root / builder.US_BUILD_FILES_DIRECTORY
    artifact_root = release_root / "artifacts"
    release_dir.mkdir(parents=True)
    artifact_root.mkdir()
    (artifact_root / builder.DATASET_FILENAME).write_bytes(b"h5")
    (artifact_root / builder.CALIBRATION_FILENAME).write_bytes(b"npz")
    (release_dir / "calibration_diagnostics.json").write_text("{}")
    (release_dir / "us_ssi_take_up.json").write_text('{"bands": []}')
    (release_dir / "input_coverage.json").write_text('{"passed": true}')
    (release_dir / "stored_inputs.json").write_text('{"passed": true}')
    gate = builder.GateResult(
        name="target_profile",
        passed=False,
        failures=("one target missing",),
        details={"counts": [1, 2], "share": 0.5},
    )
    result = SimpleNamespace(
        initial_loss=2.0,
        final_loss=float("nan"),
        fraction_within_10pct=0.75,
        diagnostics=[
            SimpleNamespace(final_estimate=10.0, target=12.0),
            SimpleNamespace(final_estimate=float("inf"), target=None),
        ],
        problem=SimpleNamespace(
            targets=[SimpleNamespace(name="jct_a"), SimpleNamespace(name="jct_b")]
        ),
    )
    # The engine-bound consumers (the smoke, reform validation and
    # demographics) skipped, so the scoring plan builds without an engine and
    # records its batching.
    args = SimpleNamespace(
        **{name: name.startswith("skip_") for name in builder.US_BUILD_RECORD_SETTINGS},
    )
    args.maximum_microsim_batch_size = 2
    plan = builder._record_post_export_scoring_plan(
        args, n_households=5, result=result, release_id="populace-us-2024-test-build"
    )
    payload = builder._us_build_record(
        release_id="populace-us-2024-test-build",
        release_root=release_root,
        release_dir=release_dir,
        artifact_root=artifact_root,
        dataset_key=builder.DATASET_KEY,
        dataset_filename=builder.DATASET_FILENAME,
        calibration_key=builder.CALIBRATION_KEY,
        calibration_filename=builder.CALIBRATION_FILENAME,
        commit="c" * 40,
        built_at="2026-11-17T12:00:00+00:00",
        # This environment's, so certify_main's tests certify in it.
        runtime=builder._runtime_versions(),
        args=args,
        terminal_gate_failures=terminal_gate_failures,
        n_households=5,
        result=result,
        post_export_scoring_plan=plan,
        release_gate_failures=["one target missing"],
        registry=builder._RecordedTargetRegistry(version="v1", n_specs=3),
        target_surface={"sha256": "s", "n_targets": 3},
        dropped={"dropped_target_names": []},
        gates={
            name: (gate if name == "target_profile_gate" else None)
            for name in builder.US_BUILD_RECORD_GATES
        },
        warm_start_calibration=None,
        selection_source=None,
        target_surface_selection=None,
        ledger_artifact={"facts_sha256": "f"},
        default_dataset=None,
        medicaid_enrollment_substitutions=(),
        exact_k_ladder=None,
        base_pool=None,
        acs_predictor_join=None,
        export_input_mass_reference=None,
        calibration_runtime=None,
        diagnostics_outcome=builder.DiagnosticsWriteSuccess(
            status="available",
            path=release_dir / "calibration_diagnostics.json",
            schema_version=builder.CALIBRATION_DIAGNOSTICS_SCHEMA_VERSION,
            sha256=builder._sha256(release_dir / "calibration_diagnostics.json"),
        ),
        scf_wealth_signal=None,
        fiscal_target_sources=[],
        congressional_district_vintage_crosswalk=None,
        fiscal_target_exclusion_receipt={"rules": []},
        fsa_target_receipt=None,
        take_up_participation={"programs": []},
        medicaid_take_up_diagnostics={"states": []},
        snap_state_take_up_diagnostics={"states": []},
        timing={"calibration_seconds": 1.0, "build_seconds": 3.0},
        resource_plan=BUILD_RESOURCE_PLAN,
        staging=staging or disabled_staging_delivery("--no-staging"),
        staging_settings=staging_settings
        or {
            "no_staging": True,
            "repo_id": None,
        },
        **(
            {"stage_resource_use": stage_resource_use}
            if stage_resource_use is not None
            else {}
        ),
        **({"sample": sample} if sample is not None else {}),
    )
    path = builder._write_us_build_record(release_root, payload)
    return path, payload


class _CertifyTelemetry:
    """Certification's progress handle, as certify_main drives it."""

    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []

    def stage(self, stage, **details) -> None:
        self.events.append(("stage", stage))

    def attach_artifact(self, name, path, **details) -> None:
        self.events.append(("attach_artifact", name))

    def complete(self) -> None:
        self.events.append(("complete", None))

    def fail(self, error) -> None:
        self.events.append(("fail", error))

    def completed_stage_resource_use(self) -> list[dict]:
        return []


def _stub_certify_telemetry(builder, monkeypatch) -> dict[str, object]:
    """Start no emitter, and hand certification a recording progress handle."""

    seen: dict[str, object] = {"telemetry": _CertifyTelemetry()}

    def start_emitter(**run):
        seen["emitter_run"] = run
        return SimpleNamespace(client=None, available=False)

    def certify_progress(args, *, record, build, run_id, emitter):
        seen["progress_run_id"] = run_id
        seen["progress_build"] = build
        return seen["telemetry"]

    monkeypatch.setattr(builder, "start_local_telemetry_emitter_service", start_emitter)
    monkeypatch.setattr(builder, "_certify_progress", certify_progress)
    return seen


def test_the_build_record_carries_what_certification_reads(tmp_path: Path) -> None:
    import math

    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)

    assert path == tmp_path / "build" / builder.US_BUILD_RECORD_FILENAME
    # Strict JSON: a non-finite loss is recorded by name, never as NaN.
    text = path.read_text()
    assert "NaN" not in text and "Infinity" not in text
    assert (
        payload["files"]["dataset"]["path"] == "artifacts/" + builder.DATASET_FILENAME
    )
    record = builder._read_us_build_record(path)
    result = record.calibration_result()
    assert result.initial_loss == 2.0
    assert math.isnan(result.final_loss)
    # The in-sample consumers read the same estimates and targets the build's
    # calibration result gave, non-finite values dropped.
    assert builder._in_sample_estimates(result) == {"jct_a": 10.0}
    assert builder._in_sample_targets(result) == {"jct_a": 12.0}
    gates = record.gates()
    assert gates["target_profile_gate"] == builder.GateResult(
        name="target_profile",
        passed=False,
        failures=("one target missing",),
        details={"counts": [1, 2], "share": 0.5},
    )
    assert gates["health_input_gate"] is None
    assert len(record.registry_summary()) == 3
    assert (
        record.diagnostics_outcome(record.build_dir).sha256
        == payload["manifest"]["diagnostics_outcome"]["sha256"]
    )
    # A build has no tier (microcosm#1585 item 11): the record names no
    # release, no evidence_release setting and no owner patterns, and its
    # own directory is build_dir.
    assert payload["schema_version"] == 6
    # Schema 4 added the build run's resource plan (tracker task 1.8 · 4),
    # which certification puts in the manifests beside its own; schema 5
    # added the feed's path and its target-period options (microcosm#1889);
    # schema 6 added the cps_educational_attainment setting (microcosm#297).
    assert payload.get("resource_plan") == BUILD_RESOURCE_PLAN
    assert getattr(record, "resource_plan", None) == BUILD_RESOURCE_PLAN
    assert payload["settings"]["cps_educational_attainment"] is False
    assert "release" not in payload
    assert "evidence_failure_owner_patterns" not in payload
    assert "evidence_release" not in payload["settings"]
    assert payload["layout"]["build_dir"] == builder.US_BUILD_FILES_DIRECTORY
    assert "release_dir" not in payload["layout"]
    assert record.build_dir == path.parent.resolve() / "build"
    assert record.terminal_gate_failures == ()
    assert record.certify_args(evidence_release=False).maximum_microsim_batch_size == 2
    assert record.certify_args(evidence_release=True).evidence_release is True
    # The manifests' provenance rides the record: the time the build
    # finished and the packages that built it.
    assert record.built_at == "2026-11-17T12:00:00+00:00"
    assert record.runtime == builder._runtime_versions()
    # It pins every file of the build that certification reads, under its
    # artifact key in the manifests, and no file certification writes.
    assert set(payload["files"]) == {
        "dataset",
        "calibration_weights",
        "calibration_diagnostics",
        "us_ssi_take_up",
        "input_coverage",
        "stored_inputs",
    }


def test_a_moved_build_certifies_in_place(tmp_path: Path) -> None:
    """Paths are relative to the record, so a copied build directory reads."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(builder, tmp_path)
    moved = tmp_path / "elsewhere"
    path.parent.rename(moved)

    record = builder._read_us_build_record(moved / builder.US_BUILD_RECORD_FILENAME)

    assert record.release_root == moved.resolve()
    assert record.artifact_root == moved.resolve() / "artifacts"


@pytest.mark.parametrize(
    "role",
    [
        "dataset",
        "calibration_weights",
        "calibration_diagnostics",
        "us_ssi_take_up",
        "input_coverage",
        "stored_inputs",
    ],
)
def test_certification_refuses_a_build_whose_files_changed(
    tmp_path: Path, role: str
) -> None:
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    (path.parent / payload["files"][role]["path"]).write_bytes(b"changed")

    with pytest.raises(RuntimeError, match=f"its {role} file .* hashes to"):
        builder._read_us_build_record(path)


def test_certification_refuses_build_evidence_that_appeared_later(
    tmp_path: Path,
) -> None:
    """Gate evidence the build did not write would ride the manifests with no
    digest the build recorded; the smoke's evidence is certification's own."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(builder, tmp_path)
    release_dir = path.parent / builder.US_BUILD_FILES_DIRECTORY
    (release_dir / "reform_coverage_smoke.json").write_text('{"stale": true}')
    builder._read_us_build_record(path)

    (release_dir / "esi_premiums.json").write_text('{"passed": true}')
    with pytest.raises(RuntimeError, match=r"\(esi_premiums\) is not a file"):
        builder._read_us_build_record(path)


def test_certification_refuses_a_record_it_cannot_read(tmp_path: Path) -> None:
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    path.write_text(json.dumps({**payload, "schema_version": 99}))
    with pytest.raises(RuntimeError, match="schema 99"):
        builder._read_us_build_record(path)
    path.write_text(json.dumps({**payload, "kind": "another"}))
    with pytest.raises(RuntimeError, match="not a US national build record"):
        builder._read_us_build_record(path)


def test_certification_refuses_a_record_without_a_resource_plan(
    tmp_path: Path,
) -> None:
    """Schema 3 records carry no resource plan: certification refuses them
    and names the code that built them (tracker task 1.8 · 4)."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    older = {
        key: value
        for key, value in payload.items()
        if key not in ("resource_plan", "record_sha256")
    }
    older["schema_version"] = 3
    older["record_sha256"] = builder._us_build_record_digest(older)
    path.write_text(json.dumps(older))
    with pytest.raises(RuntimeError, match=r"schema 3.*built with \(c{40}\)"):
        builder._read_us_build_record(path)


def test_certification_refuses_a_changed_scoring_plan(tmp_path: Path) -> None:
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    record = builder._read_us_build_record(path)
    args = record.certify_args(evidence_release=False)
    args.maximum_microsim_batch_size = 3  # another batching than the build's

    with pytest.raises(RuntimeError, match="differs from the one the build recorded"):
        record.post_export_scoring_plan(args, result=record.calibration_result())


def test_the_build_run_sends_and_records_its_resource_plan() -> None:
    """Tracker task 1.8 · 4: the build run makes one plan from the budget it
    reports, sends it in its telemetry run's first event and records it for
    certification."""
    import ast
    import inspect
    import textwrap

    builder = _load_builder_module()
    tree = ast.parse(textwrap.dedent(inspect.getsource(builder._main)))

    def keyword(function_name: str, name: str) -> list[str]:
        return [
            ast.unparse(item.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == function_name
            for item in node.keywords
            if item.arg == name
        ]

    assert keyword("start_local_telemetry_emitter_service", "resource_plan") == [
        "build_resource_plan"
    ]
    assert keyword("_us_build_record", "resource_plan") == ["build_resource_plan"]
    (assignment,) = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and [ast.unparse(target) for target in node.targets] == ["build_resource_plan"]
    ]
    assert ast.unparse(assignment.value) == (
        "_release_resource_plan(host_resources.report_resource_budget(args), "
        "options=args, "
        "maximum_microsim_batch_size=args.maximum_microsim_batch_size, "
        "sample=args.sample)"
    )


def test_a_sample_builds_resource_plan_records_its_sample() -> None:
    """Tracker task 2.6 · 1: a sample build (--sample-receipt) records the
    fraction and the households of its sample in its resource plan, so its
    telemetry's stage costs are kept apart from full builds'."""
    builder = _load_builder_module()
    budget = builder.host_resources.resource_budget(
        {}, total_memory_bytes=32 * 2**30, usable_cores=6
    )
    receipt = {
        "receipt": {"path": "/sample/sample_receipt.json", "sha256": "a" * 64},
        "sampled_h5_sha256": "b" * 64,
        "full_base_sha256": "c" * 64,
        "fraction": 0.05,
        "seed": 0,
        "households": 17_646,
        "source_households": 8_268,
    }
    plan = builder._release_resource_plan(
        budget, options=None, maximum_microsim_batch_size=500, sample=receipt
    )
    assert plan.get("sample") == {"fraction": 0.05, "households": 17_646}
    full = builder._release_resource_plan(
        budget, options=None, maximum_microsim_batch_size=2_000, sample=None
    )
    assert "sample" not in full


def test_a_sample_receipt_of_the_whole_base_records_no_sample() -> None:
    """The sampler accepts a fraction of 1 (review round 1 of tracker task
    2.6 · 1). Its receipt is the whole base, recorded as no sample, as the
    local-area release records a full-size --sample-fraction; the build
    goes on as it did before plans recorded samples."""
    builder = _load_builder_module()
    budget = builder.host_resources.resource_budget(
        {}, total_memory_bytes=32 * 2**30, usable_cores=6
    )
    receipt = {
        "receipt": {"path": "/sample/sample_receipt.json", "sha256": "a" * 64},
        "sampled_h5_sha256": "b" * 64,
        "full_base_sha256": "c" * 64,
        "fraction": 1.0,
        "seed": 0,
        "households": 352_918,
        "source_households": 165_360,
    }
    try:
        plan = builder._release_resource_plan(
            budget, options=None, maximum_microsim_batch_size=2_000, sample=receipt
        )
    except ValueError as error:
        pytest.fail(f"a receipt at fraction 1 stopped the build's plan: {error}")
    assert "sample" not in plan


def test_a_release_resource_plan_names_the_microsimulation_batch_size(
    monkeypatch,
) -> None:
    builder = _load_builder_module()
    budget = builder.host_resources.resource_budget(
        {}, total_memory_bytes=32 * 2**30, usable_cores=6
    )
    plan = builder._release_resource_plan(
        budget, options=None, maximum_microsim_batch_size=2_000
    )
    assert plan.get("batch_size") == {
        "option": "--maximum-microsim-batch-size",
        "value": 2_000,
    }
    assert plan["cores"] == 6
    assert "post_export_workers" not in plan


def test_certify_main_refuses_another_commit_and_a_certified_build(
    tmp_path: Path, monkeypatch
) -> None:
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    seen_telemetry = _stub_certify_telemetry(builder, monkeypatch)
    certified: list[tuple[object, object, object]] = []
    monkeypatch.setattr(
        builder,
        "_certify_us_build",
        lambda record, *, certification, telemetry, **options: certified.append(
            (record, certification, telemetry)
        ),
    )

    # A commit this checkout does not have cannot be checked against the
    # build's; a descendant is checked against real commits below
    # (test_certification_may_run_at_a_commit_that_changes_only_what_it_never_runs).
    monkeypatch.setattr(builder, "_git_output", lambda *args: "d" * 40)
    monkeypatch.setattr(builder, "_git_commit_exists", lambda commit: False)
    with pytest.raises(
        SystemExit, match=f"built at {'c' * 40}, which this checkout does not have"
    ):
        builder.certify_main([str(path.parent)])

    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    seen: list[Path] = []

    def dirty(*, excluding):
        seen.append(excluding)
        return [" M tools/x.py", "?? stray.txt"]

    monkeypatch.setattr(builder, "_git_dirty_paths", dirty)
    with pytest.raises(SystemExit, match=r"dirty git worktree:  M tools/x.py; \?\?"):
        builder.certify_main([str(path.parent)])
    # The build's own directory is left out of the check.
    assert seen == [path.parent.resolve()]

    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    # A build is certified once, at either tier (microcosm#1585 item 11).
    for release in builder.US_CERTIFICATION_RELEASES:
        certified_dir = path.parent / "releases" / release
        _finished_release_manifest(certified_dir)
        with pytest.raises(RuntimeError, match="already carries a certified release"):
            builder.certify_main([str(path.parent)])
        (certified_dir / "release_manifest.json").unlink()
    assert certified == []

    # An earlier certification's outputs are cleared before a rerun, and the
    # build's own files are copied into the national release's directory,
    # each as its record pins it; the artifacts stay in artifacts/.
    release_dir = path.parent / "releases" / builder.US_NATIONAL_RELEASE_ID
    (release_dir / "reform_coverage_smoke.json").write_text('{"stale": true}')
    # A manifest a crashed attempt left part-written is cleared too.
    (release_dir / "release_manifest.json").write_text('{"schema_version"')
    builder.certify_main([str(path.parent)])
    assert len(certified) == 1
    assert not (release_dir / "reform_coverage_smoke.json").exists()
    assert not (release_dir / "release_manifest.json").exists()
    for role in (
        "calibration_diagnostics",
        "us_ssi_take_up",
        "input_coverage",
        "stored_inputs",
    ):
        copied = release_dir / Path(payload["files"][role]["path"]).name
        assert builder._sha256(copied) == payload["files"][role]["sha256"], role
    assert not (release_dir / builder.DATASET_FILENAME).exists()
    record, certification, telemetry = certified[0]
    assert certification.evidence_release is False
    assert certification.release_dir == release_dir.resolve()
    assert certification.build == record.build == "populace-us-2024-test-build"
    assert certification.owner_patterns == ()
    assert certification.commit == "c" * 40
    assert certification.changed_since_build == ()
    # Certification runs in a telemetry run of its own, named after the
    # build's, and hands its progress handle to the post-export stages.
    assert {
        name: value
        for name, value in seen_telemetry["emitter_run"].items()
        if name != "resource_plan"
    } == {
        "run_id": "populace-us-2024-test-build-certify",
        "country_code": "US",
        "pipeline": "us_fiscal_refresh",
        "candidate_id": "populace-us-2024-test-build",
        "release_id": "populace-us-2024-test-build",
        "run_kind": "certification",
        # Certification records each stage's memory and CPU time.
        "record_stage_resources": True,
    }
    assert seen_telemetry["progress_run_id"] == "populace-us-2024-test-build-certify"
    assert seen_telemetry["progress_build"] == "populace-us-2024-test-build"
    assert telemetry is seen_telemetry["telemetry"]


def test_certification_records_its_resource_plan_beside_the_build_s(
    tmp_path: Path, monkeypatch
) -> None:
    """Tracker task 1.8 · 4: certification sends its own resource plan in its
    telemetry run's first event, and hands the manifests both runs' plans:
    the build's, from its record, and its own, with the post-export workers
    it chose."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(builder, tmp_path)
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    monkeypatch.setenv("MICROCOSM_POST_EXPORT_WORKERS", "serial")
    seen_telemetry = _stub_certify_telemetry(builder, monkeypatch)
    handed: list[dict] = []
    monkeypatch.setattr(
        builder,
        "_certify_us_build",
        lambda record, **options: handed.append(options),
    )
    builder.certify_main([str(path.parent)])
    (options,) = handed
    plans = options.get("resource_plan")
    assert isinstance(plans, dict)
    assert set(plans) == {"build", "certification"}
    assert plans["build"] == BUILD_RESOURCE_PLAN
    certification_plan = plans["certification"]
    assert seen_telemetry["emitter_run"].get("resource_plan") == certification_plan
    # The batch size the build recorded, which certification scores with.
    assert certification_plan["batch_size"] == {
        "option": "--maximum-microsim-batch-size",
        "value": 2,
    }
    assert certification_plan["machine"]["total_memory_bytes"] > 0
    assert certification_plan["memory_budget"]["source"] == "default"
    # The workers' figures alone; the machine and budget are recorded once.
    workers = certification_plan["post_export_workers"]
    assert (workers["mode"], workers["chosen_by"]) == (
        "serial",
        "MICROCOSM_POST_EXPORT_WORKERS=serial",
    )
    assert "total_memory_bytes" not in workers
    assert "budget_bytes" not in workers


def test_certification_chooses_the_tier_of_a_failed_build(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """A build has no tier (microcosm#1585 item 11). The certified tier
    refuses a build that recorded release-gate failures; the evidence tier
    certifies it, into the evidence release under its evidence ID, once every
    failure has an owner. The #568 weight evidence stays with the build: the
    H5 carries the weights."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(
        builder, tmp_path, terminal_gate_failures=["Input coverage failed: x"]
    )
    build_dir = path.parent / builder.US_BUILD_FILES_DIRECTORY
    (build_dir / builder.FINAL_HOUSEHOLD_WEIGHTS_FILENAME).write_bytes(b"w")
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    seen = _stub_certify_telemetry(builder, monkeypatch)
    certified: list[object] = []
    monkeypatch.setattr(
        builder,
        "_certify_us_build",
        lambda record, *, certification, telemetry, **options: certified.append(
            certification
        ),
    )

    with pytest.raises(
        SystemExit, match="1 release gate.*Input coverage failed: x"
    ) as refused:
        builder.certify_main([str(path.parent)])
    assert "--evidence-release certifies it at the evidence tier" in str(refused.value)
    # The standing register owns no input-coverage failure: refused before
    # any scoring, naming the failure.
    with pytest.raises(SystemExit, match=r"match no\s+owner") as refused:
        builder.certify_main([str(path.parent), "--evidence-release"])
    assert "Input coverage failed: x" in str(refused.value)
    owners = tmp_path / "owners.json"
    owners.write_text(
        json.dumps({"Input coverage failed:": "PolicyEngine/microcosm#368"})
    )
    with pytest.raises(SystemExit):
        builder.certify_main(
            [str(path.parent), "--evidence-failure-owners", str(owners)]
        )
    assert "--evidence-failure-owners requires --evidence-release" in (
        capsys.readouterr().err
    )
    assert certified == []
    assert not (path.parent / "releases").exists()

    builder.certify_main(
        [
            str(path.parent),
            "--evidence-release",
            "--evidence-failure-owners",
            str(owners),
        ]
    )
    [certification] = certified
    evidence_dir = path.parent.resolve() / "releases" / builder.US_EVIDENCE_RELEASE_ID
    assert certification.evidence_release is True
    assert certification.release_dir == evidence_dir
    assert certification.build == "populace-us-2024-evidence-test-build"
    assert certification.owner_patterns == (
        ("Input coverage failed:", "PolicyEngine/microcosm#368"),
        *builder.US_EVIDENCE_FAILURE_OWNERS,
    )
    assert certification.owners_file == owners
    # Its digest is the bytes ownership was decided on, read before scoring;
    # an edit afterwards does not change what is recorded (review of #1681).
    decided = hashlib.sha256(owners.read_bytes()).hexdigest()
    assert certification.owners_file_sha256 == decided
    owners.write_text(
        json.dumps({"Input coverage failed:": "PolicyEngine/microcosm#2"})
    )
    # The record names them (tracker task 7b · 6); no manifest block does.
    assert not hasattr(certification, "manifest_block")
    assert certification.evidence_failure_owners() == {
        "standing_register": {
            "path": builder.US_EVIDENCE_FAILURE_OWNERS_REGISTER,
            "sha256": builder.US_EVIDENCE_FAILURE_OWNERS_SHA256,
        },
        "per_run_file_sha256": decided,
    }
    # Telemetry names the build as certification publishes it.
    assert seen["emitter_run"]["candidate_id"] == "populace-us-2024-test-build"
    assert seen["emitter_run"]["release_id"] == "populace-us-2024-evidence-test-build"
    assert seen["progress_build"] == "populace-us-2024-evidence-test-build"
    assert (evidence_dir / "input_coverage.json").is_file()
    assert not list(evidence_dir.glob("final_household_weight*"))
    assert (build_dir / builder.FINAL_HOUSEHOLD_WEIGHTS_FILENAME).exists()
    assert not (path.parent / "releases" / builder.US_NATIONAL_RELEASE_ID).exists()


def test_an_evidence_certification_refuses_what_no_owner_can_ship(
    tmp_path: Path, monkeypatch
) -> None:
    """A QRF tail register mismatch is corrected in the register, never owned,
    and an --exact-k build is a build of the national release, never evidence
    (microcosm#506; microcosm#1585 item 11). Both are refused before any
    scoring."""
    builder = _load_builder_module()
    mismatch = builder._qrf_tail_register_failures(
        {"stale": ["estate_income"], "unused": []}
    )
    path, payload = _build_record_fixture(
        builder, tmp_path, terminal_gate_failures=mismatch
    )
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    _stub_certify_telemetry(builder, monkeypatch)
    certified: list[object] = []
    monkeypatch.setattr(
        builder,
        "_certify_us_build",
        lambda record, *, certification, telemetry, **options: certified.append(
            certification
        ),
    )
    owners = tmp_path / "owners.json"
    owners.write_text(
        json.dumps(
            {builder.US_QRF_TAIL_REGISTER_MISMATCH_PREFIX: "PolicyEngine/microcosm#900"}
        )
    )
    with pytest.raises(SystemExit, match="mismatch cannot be owned") as refused:
        builder.certify_main(
            [
                str(path.parent),
                "--evidence-release",
                "--evidence-failure-owners",
                str(owners),
            ]
        )
    assert mismatch[0] in str(refused.value)
    # Unowned, it gets the same refusal, not a call for an owner.
    with pytest.raises(SystemExit, match="mismatch cannot be owned"):
        builder.certify_main([str(path.parent), "--evidence-release"])

    payload["terminal_gate_failures"] = ["SOI Table 1.4 national dollar fit failed: x."]
    payload["manifest"]["exact_k_ladder"] = {"k": 4}
    builder._write_us_build_record(path.parent, payload)
    with pytest.raises(SystemExit, match="is an --exact-k build"):
        builder.certify_main([str(path.parent), "--evidence-release"])
    assert certified == []
    assert not (path.parent / "releases").exists()

    # The same failure, standing-owned, certifies a national build as evidence.
    payload["manifest"]["exact_k_ladder"] = None
    builder._write_us_build_record(path.parent, payload)
    builder.certify_main([str(path.parent), "--evidence-release"])
    assert [certification.build for certification in certified] == [
        "populace-us-2024-evidence-test-build"
    ]


def test_no_tier_certifies_a_written_h5_that_failed_its_own_checks(
    tmp_path: Path, monkeypatch
) -> None:
    """The evidence tier relaxes gate verdicts, never the written artifact's
    own checks (microcosm#506): a build whose written H5 failed its stored
    input premise or the export audit is refused at either tier, whatever an
    owner pattern says, before anything is scored (review of #1672)."""
    builder = _load_builder_module()
    audit = "Export audit failed: AssertionError: target 'x' differs"
    path, payload = _build_record_fixture(
        builder, tmp_path, terminal_gate_failures=[audit]
    )
    payload["artifact_integrity_failures"] = [audit]
    builder._write_us_build_record(path.parent, payload)
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    _stub_certify_telemetry(builder, monkeypatch)
    certified: list[object] = []
    monkeypatch.setattr(
        builder,
        "_certify_us_build",
        lambda record, *, certification, telemetry, **options: certified.append(
            certification
        ),
    )
    owners = tmp_path / "owners.json"
    owners.write_text(json.dumps({"Export audit failed:": "PolicyEngine/microcosm#1"}))
    for argv in (
        [str(path.parent)],
        [
            str(path.parent),
            "--evidence-release",
            "--evidence-failure-owners",
            str(owners),
        ],
    ):
        with pytest.raises(SystemExit, match="which no tier certifies") as refused:
            builder.certify_main(argv)
        assert audit in str(refused.value)
    assert certified == []
    assert not (path.parent / "releases").exists()
    record = builder._read_us_build_record(path)
    assert record.artifact_integrity_failures == (audit,)


def test_certify_main_refuses_a_build_that_wrote_failed_weight_evidence(
    tmp_path: Path, monkeypatch
) -> None:
    """Only a build whose release gates failed writes the #568 weight
    evidence, so certification refuses its directory whatever its record says
    (microcosm#1585 item 11, PR 4a)."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(builder, tmp_path)
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    _stub_certify_telemetry(builder, monkeypatch)
    certified: list[object] = []
    monkeypatch.setattr(
        builder,
        "_certify_us_build",
        lambda record, *, certification, telemetry, **options: certified.append(record),
    )
    build_dir = path.parent / builder.US_BUILD_FILES_DIRECTORY
    (build_dir / builder.FINAL_HOUSEHOLD_WEIGHTS_FILENAME).write_bytes(b"w")

    with pytest.raises(SystemExit, match="weight evidence a build writes when its"):
        builder.certify_main([str(path.parent)])
    assert certified == []


def test_certification_refuses_an_edited_record(tmp_path: Path) -> None:
    """The record carries a digest of itself, so clearing a failed build's
    failures by hand is refused; a record rewritten through the writer is the
    deliberate path, until certification signs (PR 4b)."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(
        builder, tmp_path, terminal_gate_failures=["Input coverage failed: x"]
    )
    written = json.loads(path.read_text())
    assert written["record_sha256"] == builder._us_build_record_digest(written)

    edited = {**written, "terminal_gate_failures": []}
    path.write_text(json.dumps(edited))
    with pytest.raises(RuntimeError, match="does not hash to the record_sha256"):
        builder._read_us_build_record(path)

    builder._write_us_build_record(path.parent, payload)
    assert builder._read_us_build_record(path).terminal_gate_failures == (
        "Input coverage failed: x",
    )


def test_certify_main_marks_its_staging_run_failed(tmp_path: Path, monkeypatch) -> None:
    builder = _load_builder_module()
    path, _ = _build_record_fixture(builder, tmp_path)
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    seen = _stub_certify_telemetry(builder, monkeypatch)
    error = RuntimeError("Release gates failed: the smoke failed")

    def failing_certification(record, *, certification, telemetry, **options):
        raise error

    monkeypatch.setattr(builder, "_certify_us_build", failing_certification)
    with pytest.raises(RuntimeError, match="the smoke failed"):
        builder.certify_main([str(path.parent)])
    assert seen["telemetry"].events == [("fail", error)]

    # A staging run that cannot open fails the emitter's run instead.
    failed: list[BaseException] = []
    emitter = SimpleNamespace(client=object(), available=True, fail=failed.append)
    monkeypatch.setattr(
        builder, "start_local_telemetry_emitter_service", lambda **run: emitter
    )
    unopened = OSError("staging directory is read-only")

    def unopenable(args, *, record, build, run_id, emitter):
        raise unopened

    monkeypatch.setattr(builder, "_certify_progress", unopenable)
    with pytest.raises(OSError, match="read-only"):
        builder.certify_main([str(path.parent)])
    assert failed == [unopened]


def test_certification_stages_where_its_build_staged(
    tmp_path: Path, monkeypatch
) -> None:
    """Certification's own staging run carries the post-export verdicts and
    the manifests; it follows the build's choice and destination, and
    --no-staging opts it out, saying when the build staged."""
    builder = _load_builder_module()
    emitter = SimpleNamespace(client=None, available=False)

    # A build that did not stage (--no-staging) is certified without
    # staging, with --no-staging or without it.
    path, _ = _build_record_fixture(builder, tmp_path)
    record = builder._read_us_build_record(path)
    for argv in ([str(path.parent)], [str(path.parent), "--no-staging"]):
        args = builder._certify_parser().parse_args(argv)
        progress = builder._certify_progress(
            args, record=record, build=record.build, run_id="b-certify", emitter=emitter
        )
        assert progress.staging_bundle is None
        assert (
            progress.staging_opt_out_reason == "the build did not stage (--no-staging)"
        )
    assert builder._staging_manifest_block(progress) == disabled_staging_delivery(
        "the build did not stage (--no-staging)"
    )

    staged = tmp_path / "staged"
    staged.mkdir()
    # A record written before the upload interval was removed still carries
    # it; certification ignores it.
    path, _ = _build_record_fixture(
        builder,
        staged,
        staging={
            "enabled": True,
            "run_id": "build-run",
            "repo_id": "policyengine/populace-us-staging",
            "uploads_succeeded": 4,
        },
        staging_settings={
            "no_staging": False,
            "repo_id": "policyengine/populace-us-staging",
            "prefix": "builds",
            "upload_interval_seconds": 12.0,
        },
    )
    record = builder._read_us_build_record(path)
    # --no-staging opts certification out where its build staged too, as a
    # build may opt out; the reason says the build staged.
    opted_out = builder._certify_progress(
        builder._certify_parser().parse_args([str(path.parent), "--no-staging"]),
        record=record,
        build=record.build,
        run_id="b-certify",
        emitter=emitter,
    )
    assert opted_out.staging_bundle is None
    assert builder._staging_manifest_block(opted_out) == disabled_staging_delivery(
        "--no-staging at certification; the build staged (run build-run)"
    )
    # A build that staged is certified into the same repository, in a
    # version 2 run of the certification's own; a record's old prefix setting
    # changes nothing.
    built: dict[str, object] = {}

    def build_progress(staging_args, **kwargs):
        built.update(vars(staging_args), **kwargs)
        return "progress"

    monkeypatch.setattr(builder, "_build_progress", build_progress)
    assert (
        builder._certify_progress(
            builder._certify_parser().parse_args([str(path.parent)]),
            record=record,
            build=record.build,
            run_id="b-certify",
            emitter=emitter,
        )
        == "progress"
    )
    assert built == {
        "no_staging": False,
        "staging_run_id": "b-certify",
        "staging_dir": None,
        "staging_repo_id": "policyengine/populace-us-staging",
        "release_root": record.release_root,
        "release_id": record.build,
        "run_id": "b-certify",
        "emitter": emitter,
        "epoch_every": builder.CALIBRATION_EPOCH_EVERY,
        "candidate_id": record.build,
        "operation_id": "us_fiscal_refresh_certification",
        "run_kind": "certification",
    }


def test_a_build_refuses_an_out_awaiting_certification(tmp_path: Path) -> None:
    """A rerun into the --out of a build awaiting certification would
    overwrite it; a failed build's --out may still be built into again, until
    a certification at either tier makes its build a certified one. A schema
    2 record's evidence-tier build awaited its certification too."""
    builder = _load_builder_module()
    root = tmp_path / "build"
    builder._refuse_overwriting_a_build_awaiting_certification(root)
    builder._refuse_reusing_a_certified_build(root)

    path, payload = _build_record_fixture(builder, tmp_path)
    with pytest.raises(RuntimeError, match="awaiting certification"):
        builder._refuse_overwriting_a_build_awaiting_certification(root)

    payload["terminal_gate_failures"] = ["Input coverage failed: x"]
    builder._write_us_build_record(root, payload)
    builder._refuse_overwriting_a_build_awaiting_certification(root)
    # Certified as evidence, it is a certified build, which no build replaces;
    # a part-written certification certifies nothing (review of #1681).
    evidence_dir = root / "releases" / builder.US_EVIDENCE_RELEASE_ID
    evidence_dir.mkdir(parents=True)
    (evidence_dir / "release_manifest.json").write_text("{}")
    builder._refuse_reusing_a_certified_build(root)
    _finished_release_manifest(evidence_dir, evidence=True)
    with pytest.raises(RuntimeError, match="already carries a certified release"):
        builder._refuse_reusing_a_certified_build(root)
    (evidence_dir / "release_manifest.json").unlink()

    # Schema 2 chose the tier at build: an evidence-tier build's owned
    # failures awaited its certification, by the code that built it.
    older = {
        key: value
        for key, value in json.loads(path.read_text()).items()
        if key != "record_sha256"
    }
    older["schema_version"] = 2
    older["settings"] = {**older["settings"], "evidence_release": True}
    path.write_text(json.dumps(older))
    with pytest.raises(RuntimeError, match="awaiting certification .* schema 2"):
        builder._refuse_overwriting_a_build_awaiting_certification(root)

    # A record that does not read cannot be certified: its --out may be built
    # into again, and its files are no reference (review of #1672).
    path.write_text("not json")
    builder._refuse_overwriting_a_build_awaiting_certification(root)
    assert builder._failed_build_holding(root / "artifacts") == (
        f"the build whose record {path.resolve()} does not read"
    )


def test_certification_never_reopens_the_builds_staging_run(tmp_path: Path) -> None:
    """A staging run's files start afresh when it opens, so a
    --staging-run-id naming the build or its staging run is refused, before
    certification touches the build (review of #1672)."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(
        builder,
        tmp_path,
        staging={
            "enabled": True,
            "run_id": "build-run",
            "repo_id": "policyengine/populace-us-staging",
            "uploads_succeeded": 4,
        },
        staging_settings={
            "no_staging": False,
            "repo_id": "policyengine/populace-us-staging",
            "prefix": "builds",
            "upload_interval_seconds": 12.0,
        },
    )
    earlier = (
        path.parent
        / "releases"
        / builder.US_NATIONAL_RELEASE_ID
        / "reform_validation.json"
    )
    earlier.parent.mkdir(parents=True)
    earlier.write_text('{"an earlier attempt": true}')

    for run_id in ("build-run", "populace-us-2024-test-build"):
        with pytest.raises(
            SystemExit, match=f"--staging-run-id {run_id} names build"
        ) as refusal:
            builder.certify_main([str(path.parent), "--staging-run-id", run_id])
        assert str(refusal.value).endswith("leave it out for build-run-certify.")
    # Refused before a rerun removes an earlier attempt's outputs.
    assert earlier.read_text() == '{"an earlier attempt": true}'


class _ScoringStartedError(Exception):
    """Raised where certification would open its scorer on the written H5."""


def _certify_until_scoring(builder, monkeypatch) -> list[Path]:
    """Let certify_main run at the build's commit, from a clean worktree, with
    a recording progress handle, and stop it where it would start scoring.
    Returns the H5 each attempt would have scored. The comparison with a
    build of the national release, whose inputs certification checks before
    it scores, is a stand-in (:func:`_stub_certification_comparison`)."""
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    _stub_certify_telemetry(builder, monkeypatch)
    _stub_certification_comparison(builder, monkeypatch)
    opened: list[Path] = []

    def open_scorer(plan, dataset_path, **_options):
        opened.append(Path(dataset_path))
        raise _ScoringStartedError(dataset_path)

    monkeypatch.setattr(builder, "_open_post_export_scorer", open_scorer)
    return opened


@pytest.mark.parametrize(
    ("settings", "refusal"),
    [
        ({"skip_reform_validation": True}, "--skip-reform-validation"),
        (
            {"skip_reform_validation": False, "skip_out_of_sample_reforms": True},
            "out_of_sample_simulated=false",
        ),
    ],
    ids=["reform-validation-skipped", "out-of-sample-reforms-skipped"],
)
def test_certification_refuses_an_incomplete_reform_validation_before_scoring(
    tmp_path: Path, monkeypatch, settings, refusal
) -> None:
    """A build that skipped its reform validation, or its out-of-sample
    reforms, would publish blank reform rows on the dashboard; certification
    refuses it before it scores anything, unless told to go on."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    payload["settings"] = {**payload["settings"], **settings}
    builder._write_us_build_record(path.parent, payload)
    opened = _certify_until_scoring(builder, monkeypatch)

    with pytest.raises(SystemExit) as refused:
        builder.certify_main([str(path.parent)])

    assert refusal in str(refused.value)
    assert "--allow-incomplete-reform-validation" in str(refused.value)
    assert opened == []


def test_certification_goes_on_with_an_incomplete_reform_validation_when_told_to(
    tmp_path: Path, monkeypatch
) -> None:
    builder = _load_builder_module()
    path, _ = _build_record_fixture(builder, tmp_path)
    opened = _certify_until_scoring(builder, monkeypatch)

    with pytest.raises(_ScoringStartedError):
        builder.certify_main([str(path.parent), "--allow-incomplete-reform-validation"])

    assert [dataset.name for dataset in opened] == [builder.DATASET_FILENAME]


def test_certification_refuses_a_build_whose_progress_uploads_never_arrived(
    tmp_path: Path, monkeypatch
) -> None:
    """A build that staged but whose uploads never arrived was never on the
    staging dashboard; certification refuses it before it places the build,
    unless told to go on, and records that it was told."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(
        builder,
        tmp_path,
        staging={
            "enabled": True,
            "run_id": "build-run",
            "repo_id": "policyengine/populace-us-staging",
            "uploads_succeeded": 0,
        },
        staging_settings={
            "no_staging": False,
            "repo_id": "policyengine/populace-us-staging",
            "prefix": "builds",
            "upload_interval_seconds": 12.0,
        },
    )
    opened = _certify_until_scoring(builder, monkeypatch)
    certify = [str(path.parent), "--allow-incomplete-reform-validation"]

    with pytest.raises(SystemExit) as refused:
        builder.certify_main(certify)

    assert "staging" in str(refused.value)
    assert "--allow-missing-staging" in str(refused.value)
    assert not (path.parent / "releases").exists()
    assert opened == []

    with pytest.raises(_ScoringStartedError):
        builder.certify_main([*certify, "--allow-missing-staging"])
    assert len(opened) == 1


def test_the_build_record_digests_what_certification_reads_back(
    tmp_path: Path,
) -> None:
    """JSON writes every key as a string, so the build digests its record as
    certification reads it back: a mapping keyed by integers, or by integers
    and strings, still matches its digest (review of #1672)."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    payload["manifest"]["dropped"] = {2: "two", 10: "ten"}
    payload["timing"] = {**payload["timing"], 3: 1.0}

    builder._write_us_build_record(path.parent, payload)

    record = builder._read_us_build_record(path)
    assert record.manifest_inputs["dropped"] == {"2": "two", "10": "ten"}
    assert record.timing["3"] == 1.0


def test_a_rerun_into_an_out_awaiting_certification_stops_before_any_work(
    tmp_path: Path, monkeypatch
) -> None:
    """main refuses an --out holding a build awaiting certification with its
    first refusals, before the base download, any output directory or the
    gate battery's report, and leaves the build as it was (review of #1672)."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(builder, tmp_path)
    out = path.parent

    def files() -> dict[Path, bytes]:
        return {
            file.relative_to(out): file.read_bytes()
            for file in out.rglob("*")
            if file.is_file()
        }

    before = files()
    monkeypatch.setattr(builder, "_git_dirty", lambda: False)
    monkeypatch.setattr(
        builder,
        "_download_base_h5",
        lambda: pytest.fail("the rerun reached the base download"),
    )

    with pytest.raises(
        RuntimeError, match="holds a finished build awaiting certification"
    ):
        builder.main(
            [
                "--ledger-facts",
                str(tmp_path / "facts.jsonl"),
                "--out",
                str(out),
                "--release-id",
                "populace-us-2024-rerun",
                "--no-staging",
            ]
        )
    assert files() == before


def test_a_failed_build_holds_every_file_under_its_out(tmp_path: Path) -> None:
    """A path belongs to the build whose record is nearest above it. That
    build failed if its record carries failures, or its own directory holds
    the #568 weight evidence, until an evidence-tier certification makes it
    an evidence release (review of #1672; microcosm#1585 item 11)."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    record_path = path.resolve()
    h5 = path.parent / payload["files"]["dataset"]["path"]
    build_dir = path.parent / payload["layout"]["build_dir"]
    evidence_dir = path.parent / "releases" / builder.US_EVIDENCE_RELEASE_ID

    assert builder._failed_build_holding(h5) is None
    assert builder._failed_build_holding(tmp_path / "elsewhere.h5") is None

    payload["terminal_gate_failures"] = ["Input coverage failed: x"]
    builder._write_us_build_record(path.parent, payload)
    failed = (
        f"build populace-us-2024-test-build ({record_path}), which failed 1 "
        "release gate(s) when it was built"
    )
    # Its --out itself is held too (review of #1681).
    for held in (
        h5,
        build_dir,
        path.parent,
        path.parent / "checkpoints" / "frame.h5",
        evidence_dir,
    ):
        assert builder._failed_build_holding(held) == failed

    # A part-written evidence certification exempts nothing (review of #1681).
    evidence_dir.mkdir(parents=True)
    for part_written in ("{}", '{"release": "microcosm-us-2024-evidence"'):
        (evidence_dir / "release_manifest.json").write_text(part_written)
        assert builder._failed_build_holding(h5) == failed
    _finished_release_manifest(evidence_dir)
    assert builder._failed_build_holding(h5) == failed
    # Certified as evidence, its failures ship as owned known failures.
    _finished_release_manifest(evidence_dir, evidence=True)
    assert builder._failed_build_holding(h5) is None
    assert builder._failed_build_holding(evidence_dir) is None
    (evidence_dir / "release_manifest.json").unlink()

    payload["terminal_gate_failures"] = []
    builder._write_us_build_record(path.parent, payload)
    (build_dir / builder.FINAL_HOUSEHOLD_WEIGHTS_FILENAME).write_bytes(b"w")
    assert builder._failed_build_holding(h5) == (
        f"build populace-us-2024-test-build ({record_path}), whose directory "
        "holds the weight evidence a build writes when its release gates fail "
        f"({builder.FINAL_HOUSEHOLD_WEIGHTS_FILENAME}; microcosm#568)"
    )


@pytest.mark.parametrize("evidence", [False, True], ids=["certified", "evidence"])
def test_a_build_its_certification_checks_refused_is_no_reference(
    tmp_path: Path, evidence: bool
) -> None:
    """A certification whose final checks refuse the build, or stop before
    they finish, keeps both manifests without the record that the checks ran
    and adds that attempt to the build's certification failures (review of
    #1882). The build's files are then no reference at either tier until a
    certification records its checks. A build certified before certification
    recorded its checks has neither and counts as certified, as before."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(
        builder,
        tmp_path,
        terminal_gate_failures=["Input coverage failed: x"] if evidence else (),
    )
    h5 = path.parent / payload["files"]["dataset"]["path"]
    release_dir = (
        path.parent
        / "releases"
        / (
            builder.US_EVIDENCE_RELEASE_ID
            if evidence
            else builder.US_NATIONAL_RELEASE_ID
        )
    )
    _finished_release_manifest(release_dir, evidence=evidence)
    assert builder._failed_build_holding(h5) is None

    (path.parent / builder.US_CERTIFICATION_FAILURES_FILENAME).write_text(
        json.dumps(
            {
                "kind": builder.US_CERTIFICATION_FAILURES_KIND,
                "schema_version": 1,
                "build": payload["build"],
                "attempts": [
                    {
                        "build": payload["build"],
                        "record_sha256": json.loads(path.read_text())["record_sha256"],
                        "tier": "evidence" if evidence else "certified",
                        "step": "build_checks",
                        "failures": ["a critical target missed its tolerance"],
                    }
                ],
            }
        )
    )

    held = builder._failed_build_holding(h5)
    assert held is not None
    assert payload["build"] in held

    # A certification that records its checks certifies the build.
    manifest_path = release_dir / "build_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["build_checks"] = {
        "schema_version": 1,
        "build": manifest["build"],
        "command": "tools/certify_build.py",
        "overrides": [],
    }
    manifest_path.write_text(json.dumps(manifest))
    assert builder._failed_build_holding(h5) is None


@pytest.mark.parametrize(
    ("flag", "role"),
    [
        ("--export-input-mass-reference-h5", "dataset"),
        ("--incumbent-diagnostics", "calibration_diagnostics"),
    ],
)
def test_a_failed_build_is_no_input_mass_reference(
    tmp_path: Path, capsys, flag: str, role: str
) -> None:
    """An input-mass reference is the certified yardstick a gate judges the
    build against, and so are the incumbent diagnostics a critical target may
    improve on, so a failed build's file is refused there and a green build's
    is read as before (review of #1672)."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    file = path.parent / payload["files"][role]["path"]
    argv = [
        "--ledger-facts",
        str(tmp_path / "facts.jsonl"),
        "--out",
        str(tmp_path / "next"),
        "--no-staging",
        flag,
        str(file),
    ]

    assert getattr(builder._parse_args(argv), flag[2:].replace("-", "_")) == file

    payload["terminal_gate_failures"] = ["Input coverage failed: x"]
    builder._write_us_build_record(path.parent, payload)
    with pytest.raises(SystemExit):
        builder._parse_args(argv)
    assert (
        f"{flag} {file} belongs to build populace-us-2024-test-build"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize(
    ("flag", "role"),
    [
        ("--base-h5", "dataset"),
        ("--selection-source-h5", "dataset"),
        ("--warm-start-calibration-npz", "calibration_weights"),
    ],
)
def test_a_failed_build_may_start_a_later_build(
    tmp_path: Path, flag: str, role: str
) -> None:
    """A failed build's H5 and calibration weights may start a later build, as
    its base, selection source or warm start, which cuts a rerun's time while
    its data is fixed: that build's own gates judge its result."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(
        builder, tmp_path, terminal_gate_failures=["Input coverage failed: x"]
    )
    file = path.parent / payload["files"][role]["path"]
    assert builder._failed_build_holding(file) is not None
    argv = [
        "--ledger-facts",
        str(tmp_path / "facts.jsonl"),
        "--out",
        str(tmp_path / "next"),
        "--no-staging",
        flag,
        str(file),
        # As the base, beside the export reference the export gate then
        # judges against (test_a_failed_build_is_a_base_only_beside_a_reference).
        "--export-input-mass-reference-h5",
        str(tmp_path / "certified" / "populace_us_2024.h5"),
    ]

    assert getattr(builder._parse_args(argv), flag[2:].replace("-", "_")) == file


def test_a_failed_build_is_a_base_only_beside_a_reference(
    tmp_path: Path, capsys
) -> None:
    """Without --export-input-mass-reference-h5, the export input-mass gate
    judges the export against the base frame, so a failed build's H5 is
    refused there as --base-h5, and starts the build beside a reference
    (review of #1681)."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(
        builder, tmp_path, terminal_gate_failures=["Input coverage failed: x"]
    )
    h5 = path.parent / payload["files"]["dataset"]["path"]
    argv = [
        "--ledger-facts",
        str(tmp_path / "facts.jsonl"),
        "--out",
        str(tmp_path / "next"),
        "--no-staging",
        "--base-h5",
        str(h5),
    ]

    with pytest.raises(SystemExit):
        builder._parse_args(argv)
    error = capsys.readouterr().err
    assert f"--base-h5 {h5} belongs to build populace-us-2024-test-build" in error
    assert "pass the reference too" in error
    reference = tmp_path / "certified" / "populace_us_2024.h5"
    args = builder._parse_args(
        [*argv, "--export-input-mass-reference-h5", str(reference)]
    )
    assert (args.base_h5, args.export_input_mass_reference_h5) == (h5, reference)
    # A green build's H5 is a base with or without one.
    payload["terminal_gate_failures"] = []
    builder._write_us_build_record(path.parent, payload)
    assert builder._parse_args(argv).base_h5 == h5


def test_a_build_that_failed_certification_is_no_reference(tmp_path: Path) -> None:
    """A build that passed its own release gates and then failed
    certification's (source coverage, a stale count-calibrated take-up
    column) is held as a failed build, at either tier, until a
    certification ships it (review of #1681)."""
    from types import SimpleNamespace

    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    record = builder._read_us_build_record(path)
    h5 = path.parent / payload["files"]["dataset"]["path"]
    register = path.parent / builder.US_CERTIFICATION_FAILURES_FILENAME
    certified_tier = SimpleNamespace(evidence_release=False, commit="c" * 40)
    assert builder._failed_build_holding(h5) is None

    written = builder._record_certification_failures(
        record, certified_tier, ["Reform coverage smoke failed: ssi: $0"]
    )
    assert written == register
    held = builder._failed_build_holding(h5)
    assert held == (
        f"build populace-us-2024-test-build ({path.resolve()}), which failed 1 "
        f"gate(s) of its certification ({register.resolve()})"
    )
    for under_out in (path.parent, path.parent / "build"):
        assert builder._failed_build_holding(under_out) == held
    # Each certification adds its attempt; the record is left as it was.
    record_bytes = path.read_bytes()
    builder._record_certification_failures(
        record,
        SimpleNamespace(evidence_release=True, commit="d" * 40),
        ["Source coverage failed: a", "Source coverage failed: b"],
    )
    attempts = json.loads(register.read_text())["attempts"]
    assert [(a["tier"], a["commit"], len(a["failures"])) for a in attempts] == [
        ("certified", "c" * 40, 1),
        ("evidence", "d" * 40, 2),
    ]
    assert path.read_bytes() == record_bytes
    assert "which failed 3 gate(s) of its certification" in (
        builder._failed_build_holding(h5)
    )
    # A part-written certification ships nothing.
    national = path.parent / "releases" / builder.US_NATIONAL_RELEASE_ID
    national.mkdir(parents=True)
    (national / "release_manifest.json").write_text("{}")
    assert builder._failed_build_holding(h5) is not None
    # A certification that finished, at either tier, ships the build.
    _finished_release_manifest(national)
    assert builder._failed_build_holding(h5) is None
    for name in ("release_manifest.json", "build_manifest.json"):
        (national / name).unlink()
    evidence = path.parent / "releases" / builder.US_EVIDENCE_RELEASE_ID
    _finished_release_manifest(evidence, evidence=True)
    assert builder._failed_build_holding(h5) is None
    (evidence / "release_manifest.json").unlink()
    # A register that does not read holds the build too.
    register.write_text("{")
    assert "which failed 1 gate(s) of its certification" in (
        builder._failed_build_holding(h5)
    )


def test_a_later_build_in_the_same_out_inherits_no_certification_failures(
    tmp_path: Path,
) -> None:
    """Each attempt names the build and its record's digest. A later build
    into the same --out writes a new record, so the earlier build's attempts
    no longer hold it, and its own first attempt drops them; an attempt that
    names no record still counts (review of #1676)."""
    from types import SimpleNamespace

    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    record = builder._read_us_build_record(path)
    h5 = path.parent / payload["files"]["dataset"]["path"]
    register = path.parent / builder.US_CERTIFICATION_FAILURES_FILENAME
    certified_tier = SimpleNamespace(evidence_release=False, commit="c" * 40)
    builder._record_certification_failures(
        record, certified_tier, ["Reform coverage smoke failed: ssi: $0"]
    )
    [attempt] = json.loads(register.read_text())["attempts"]
    assert attempt["build"] == "populace-us-2024-test-build"
    assert attempt["record_sha256"] == record.payload["record_sha256"]
    assert builder._failed_build_holding(h5) is not None

    # A later build into the same --out: a new record, so a new digest.
    payload["built_at"] = "2026-11-20T00:00:00+00:00"
    builder._write_us_build_record(path.parent, payload)
    later = builder._read_us_build_record(path)
    assert later.payload["record_sha256"] != attempt["record_sha256"]
    assert builder._failed_build_holding(h5) is None
    builder._record_certification_failures(
        later, certified_tier, ["Source coverage failed: a"]
    )
    attempts = json.loads(register.read_text())["attempts"]
    assert [entry["record_sha256"] for entry in attempts] == [
        later.payload["record_sha256"]
    ]
    assert "which failed 1 gate(s) of its certification" in (
        builder._failed_build_holding(h5)
    )
    # An attempt that names no record counts against any build, and the
    # next attempt keeps it, as the readers count it (review of #1676).
    register.write_text(
        json.dumps({"attempts": [{"failures": ["Source coverage failed: b"]}]})
    )
    assert builder._failed_build_holding(h5) is not None
    builder._record_certification_failures(
        later, certified_tier, ["Source coverage failed: c"]
    )
    kept = json.loads(register.read_text())["attempts"]
    assert [entry.get("record_sha256") for entry in kept] == [
        None,
        later.payload["record_sha256"],
    ]


def test_a_build_that_stopped_before_its_record_is_no_reference(
    tmp_path: Path,
) -> None:
    """The build marks its --out just before its H5 and clears the mark once
    its record is written, so an H5 no record pins is no reference; once the
    record is written, it decides (review of #1681)."""
    builder = _load_builder_module()
    out = tmp_path / "out"
    h5 = out / "artifacts" / "microcosm_us_2024.h5"
    h5.parent.mkdir(parents=True)
    h5.write_bytes(b"h5")
    marker = builder._mark_build_incomplete(out, build="populace-us-2024-x")
    assert marker == out / builder.US_BUILD_INCOMPLETE_FILENAME
    payload = json.loads(marker.read_text())
    assert (payload["kind"], payload["build"]) == (
        builder.US_BUILD_INCOMPLETE_KIND,
        "populace-us-2024-x",
    )
    held = (
        f"the build in {out.resolve()}, which stopped before writing its record "
        f"({marker.resolve()})"
    )
    for path in (h5, h5.parent, out):
        assert builder._failed_build_holding(path) == held

    path, _ = _build_record_fixture(builder, tmp_path / "recorded")
    builder._mark_build_incomplete(path.parent, build="populace-us-2024-test-build")
    assert builder._failed_build_holding(path.parent / "artifacts") is None


def test_the_build_marks_its_out_incomplete_until_its_record_is_written() -> None:
    """The mark goes down as the build creates its --out, before any file it
    writes there (its diagnostics included), and comes off after the record
    write, so no raise in between leaves files that read as a finished
    build's. A dry run, which writes no --out, writes none (review of #1681
    and of #1676)."""
    import ast

    builder = _load_builder_module()
    source = Path(builder.__file__).read_text()
    main_fn = _builder_function(builder, "_main")
    [marked] = _calls_named(main_fn, "_mark_build_incomplete")
    [record_write] = _calls_named(main_fn, "_write_us_build_record")
    writes = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "write_dataset"
    ]
    assert len(writes) == 1
    cleared = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "unlink"
        and "US_BUILD_INCOMPLETE_FILENAME" in ast.unparse(node.func.value)
    ]
    assert len(cleared) == 1
    assert marked.lineno < writes[0].lineno < record_write.lineno < cleared[0].lineno
    # It sits in the block that creates the build's directories, right after
    # them, and that block runs for a build only.
    [creates] = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "dry_run is None"
        and "release_dir.mkdir" in ast.get_source_segment(source, node)
    ]
    statements = [ast.unparse(statement) for statement in creates.body]
    made = statements.index("release_dir.mkdir(parents=True, exist_ok=True)")
    assert statements[made + 1] == (
        "_mark_build_incomplete(release_root, build=release_id)"
    )
    # Before the first diagnostics file the build writes.
    first_writes = [
        call.lineno
        for name in (
            "write_us_ssi_take_up_diagnostics",
            "_write_release_calibration_diagnostics",
        )
        for call in _calls_named(main_fn, name)
    ]
    assert first_writes and marked.lineno < min(first_writes)


def test_certification_records_each_gate_failure_before_its_tier_decides() -> None:
    """Every failure certification finds is added to the build's register
    before the certified tier refuses it or the evidence tier checks its
    owner, and the certified tier refuses a failed source-coverage gate
    before either manifest is written (review of #1681); the smoke is a
    diagnostic and refuses nothing (microcosm#2088). Read by structure, not line numbers, so a refusal moved out of
    its tier's branch fails here (review of #1676)."""
    import ast

    builder = _load_builder_module()
    source = Path(builder.__file__).read_text()
    certify_fn = _builder_function(builder, "_certify_us_build")

    def refuses(node: ast.AST) -> bool:
        return isinstance(node, ast.Raise) and "Release gates failed: " in (
            ast.get_source_segment(source, node) or ""
        )

    branches = [
        (block, index, statement)
        for node in ast.walk(certify_fn)
        for field in ("body", "orelse")
        if isinstance(block := getattr(node, field, None), list)
        for index, statement in enumerate(block)
        if isinstance(statement, ast.If)
        and ast.unparse(statement.test) == "not args.evidence_release"
        and any(refuses(child) for child in statement.body)
    ]
    # Source coverage and a stale count-calibrated take-up column. The smoke
    # is a diagnostic and refuses nothing (microcosm#2088).
    assert len(branches) == 2
    assert len([node for node in ast.walk(certify_fn) if refuses(node)]) == 2
    for block, index, branch in branches:
        # The certified tier refuses at once: the refusal is the whole branch.
        assert len(branch.body) == 1 and refuses(branch.body[0])
        # The register is written by the statement just before the tier decides.
        recorded = block[index - 1]
        assert isinstance(recorded, ast.Expr) and isinstance(recorded.value, ast.Call)
        assert getattr(recorded.value.func, "id", None) == (
            "_record_certification_failures"
        )
        # The evidence tier's owner check follows in the same block.
        assert any(
            _calls_named(statement, "_evidence_known_failures")
            for statement in block[index + 1 :]
        )
    coverage = next(
        branch
        for _block, _index, branch in branches
        if "coverage_gate_failures" in ast.get_source_segment(source, branch)
    )
    [manifests] = _calls_named(certify_fn, "_build_manifests")
    assert coverage.lineno < manifests.lineno


def test_a_standing_owner_pattern_owns_a_line_only_from_its_start(
    monkeypatch,
) -> None:
    """A standing pattern names one gate's failure prefix and owns a failure
    line only when the line starts with it, so a pattern that ends a longer
    prefix owns nothing; a per-run pattern still matches anywhere in the line
    (review of #1681)."""
    builder = _load_builder_module()
    owner = "PolicyEngine/microcosm#1"
    line = "Health input signal failed: medicaid_enrolled carries no signal"
    standing = (("input signal failed:", owner),)
    monkeypatch.setattr(builder, "US_EVIDENCE_FAILURE_OWNERS", standing)
    assert builder._evidence_owner(line, standing) is None
    per_run = (("signal failed: medicaid", owner),)
    assert builder._evidence_owner(line, (*per_run, *standing)) == owner
    full_prefix = (("Health input signal failed:", owner),)
    monkeypatch.setattr(builder, "US_EVIDENCE_FAILURE_OWNERS", full_prefix)
    assert builder._evidence_owner(line, full_prefix) == owner
    assert builder._evidence_owner(f"Export audit failed: {line}", full_prefix) is None
    # The packaged register's two patterns still own their gates' lines.
    monkeypatch.undo()
    for pattern, expected in builder.US_EVIDENCE_FAILURE_OWNERS:
        assert (
            builder._evidence_owner(f"{pattern} x", builder.US_EVIDENCE_FAILURE_OWNERS)
            == expected
        )


def test_a_record_of_an_earlier_schema_names_the_code_that_built_it(
    tmp_path: Path,
) -> None:
    """A record an earlier commit wrote carries no digest of itself. It is
    refused as a record of another schema, not as an edited one, and so is a
    rerun into its --out, both naming the code that can certify it; a failed
    one may still be built over."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(builder, tmp_path)
    current = builder.US_BUILD_RECORD_SCHEMA_VERSION
    older = {
        key: value
        for key, value in json.loads(path.read_text()).items()
        if key != "record_sha256"
    }
    older["schema_version"] = current - 1
    path.write_text(json.dumps(older))
    advice = f"Certify the build with the code it was built with ({'c' * 40})"

    with pytest.raises(RuntimeError) as refused:
        builder._read_us_build_record(path)
    assert (
        f"has build record schema {current - 1}; this tool reads schema {current}. "
        f"{advice}, or build it again into a new --out."
    ) in str(refused.value)
    assert "record_sha256" not in str(refused.value)

    with pytest.raises(RuntimeError) as refused:
        builder._refuse_overwriting_a_build_awaiting_certification(path.parent)
    assert (
        f"awaiting certification ({builder.US_BUILD_RECORD_FILENAME}) with build "
        f"record schema {current - 1}, which this tool does not read. {advice}, "
        "or choose a new --out for this build."
    ) in str(refused.value)

    older["terminal_gate_failures"] = ["Input coverage failed: x"]
    path.write_text(json.dumps(older))
    builder._refuse_overwriting_a_build_awaiting_certification(path.parent)
    assert builder._certify_with_its_own_code({}) == (
        "Certify the build with the code it was built with"
    )


def test_certify_main_refuses_packages_other_than_the_builds(
    tmp_path: Path, monkeypatch
) -> None:
    """The manifests name the packages that built the H5, so its checks must
    run on them: a moved build certifies only where they are installed."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    _stub_certify_telemetry(builder, monkeypatch)
    certified: list[object] = []
    monkeypatch.setattr(
        builder,
        "_certify_us_build",
        lambda record, *, certification, telemetry, **options: certified.append(record),
    )
    built_with = payload["runtime"]["policyengine-us"]
    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {**payload["runtime"], "policyengine-us": "9.9.9"},
    )

    with pytest.raises(
        SystemExit,
        match=(
            rf"built with policyengine-us {re.escape(built_with)}; certify it "
            r"with those packages, not policyengine-us 9\.9\.9"
        ),
    ):
        builder.certify_main([str(path.parent)])
    assert certified == []


def test_the_dirty_check_leaves_out_a_build_inside_the_work_tree(
    tmp_path: Path, monkeypatch
) -> None:
    """An unignored in-repo --out leaves the build's files untracked; only
    the code certification runs is checked, not the build it reads."""
    builder = _load_builder_module()
    repo = tmp_path / "repo"
    repo.mkdir()
    # No user or system git configuration (an untracked-files setting, say)
    # reaches the check.
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
            cwd=repo,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    (repo / "tracked.txt").write_text("a\n")
    git("add", "tracked.txt")
    git("commit", "-qm", "init")
    build = repo / "build [1]"
    (build / "releases").mkdir(parents=True)
    (build / builder.US_BUILD_RECORD_FILENAME).write_text("{}")
    (repo / "sub").mkdir()
    # The checks run in the tool's own checkout, whatever the current
    # directory (review of #1681): here, the repository's subdirectory.
    monkeypatch.setattr(builder, "_repository_root", lambda: repo / "sub")
    monkeypatch.chdir(tmp_path)

    assert builder._git_dirty_paths(excluding=build) == []
    # A build directory outside the work tree leaves nothing out.
    assert builder._git_dirty_paths(excluding=tmp_path / "elsewhere") == [
        '?? "build [1]/"'
    ]
    # Nor does one that is the work tree itself.
    assert builder._git_dirty_paths(excluding=repo) == ['?? "build [1]/"']

    (repo / "tracked.txt").write_text("b\n")
    (repo / "stray.txt").write_text("u\n")
    assert builder._git_dirty_paths(excluding=build) == [
        " M tracked.txt",
        "?? stray.txt",
    ]


def test_git_checks_and_packages_are_the_tools_own_checkout(
    tmp_path: Path, monkeypatch
) -> None:
    """A build and its certification check the commit and the work tree of
    the code that runs, not of the current directory, and the workspace
    packages must load from that checkout: they all report one version
    wherever they are installed from (review of #1681)."""
    builder = _load_builder_module()
    root = Path(builder.__file__).resolve().parents[1]
    assert builder._repository_root() == root
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    subprocess.run(["git", "init", "-q"], cwd=elsewhere, check=True)
    monkeypatch.chdir(elsewhere)
    assert (
        Path(builder._git_output("rev-parse", "--show-toplevel")).resolve()
        == root.resolve()
    )
    assert builder._packages_outside_the_checkout() == []

    monkeypatch.setattr(builder, "_repository_root", lambda: elsewhere)
    outside = builder._packages_outside_the_checkout()
    assert [entry.split(" ")[0] for entry in outside] == list(
        builder._WORKSPACE_PACKAGES
    )
    with pytest.raises(SystemExit, match="packages from outside this tool's checkout"):
        builder._refuse_packages_from_another_checkout("certify a build")


def test_certification_and_the_build_refuse_another_checkouts_packages(
    tmp_path: Path, monkeypatch
) -> None:
    """Both refuse before any work when a workspace package loads from
    another tree (review of #1681)."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(builder, tmp_path)
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    monkeypatch.setattr(
        builder,
        "_packages_outside_the_checkout",
        lambda: ["microcosm.build (/elsewhere/microcosm/build/__init__.py)"],
    )
    _stub_certify_telemetry(builder, monkeypatch)
    certified: list[object] = []
    monkeypatch.setattr(
        builder,
        "_certify_us_build",
        lambda record, *, certification, telemetry, **options: certified.append(
            certification
        ),
    )
    with pytest.raises(SystemExit, match="Refusing to certify a build with packages"):
        builder.certify_main([str(path.parent)])
    assert certified == []
    assert not (path.parent / "releases").exists()

    calls: list[tuple[str, str]] = []

    class FakeEmitter:
        available = True

        def transition_stage(self, stage_id, **details):
            calls.append(("stage", stage_id))

        def fail(self, error, **details):
            calls.append(("failed", type(error).__name__))

    monkeypatch.setattr(
        builder, "start_local_telemetry_emitter_service", lambda **run: FakeEmitter()
    )
    monkeypatch.setattr(builder, "_git_dirty", lambda: False)
    monkeypatch.setattr(
        builder,
        "_download_base_h5",
        lambda: pytest.fail("the build reached the base download"),
    )
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="Refusing to build a release with packages"):
        builder.main(
            [
                "--ledger-facts",
                str(tmp_path / "facts.jsonl"),
                "--out",
                str(out),
                "--no-staging",
            ]
        )
    assert calls == [("stage", "preflight"), ("failed", "SystemExit")]
    assert not out.exists()


# ---------------------------------------------------------------------------
# Each stage's memory footprint and CPU time (microcosm.build.stage_resource_use)
# ---------------------------------------------------------------------------

_BUILD_STAGE_ENTRY = {
    "run_id": "us-fiscal-refresh-build-1",
    "stage_id": "preflight",
    "status": "completed",
    "tree_peak_footprint_bytes": 2_000,
    "main_process_peak_footprint_bytes": 1_500,
    "largest_child_peak_footprint_bytes": 500,
    "tree_cpu_user_seconds": 3.0,
    "tree_cpu_system_seconds": 0.5,
    "footprint_readings": 4,
    "wall_seconds": 2.25,
}
_CERTIFICATION_STAGE_ENTRY = {
    **_BUILD_STAGE_ENTRY,
    "run_id": "us-fiscal-refresh-build-1-certify",
    "stage_id": "reform_coverage_smoke",
}


def test_both_runs_of_the_release_tool_record_each_stage_s_resource_use() -> None:
    import ast

    builder = _load_builder_module()
    calls = [
        *_calls_named(
            _builder_function(builder, "_main"), "start_local_telemetry_emitter_service"
        ),
        *_calls_named(
            _builder_function(builder, "_certify_main_with_close_out"),
            "start_local_telemetry_emitter_service",
        ),
    ]

    assert len(calls) == 2
    for call in calls:
        keywords = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
        assert keywords.get("record_stage_resources") == "True"


def test_the_build_hands_its_completed_stages_to_its_record() -> None:
    import ast

    builder = _load_builder_module()
    [call] = _calls_named(_builder_function(builder, "_main"), "_us_build_record")
    keywords = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}

    assert (
        keywords.get("stage_resource_use")
        == "_ACTIVE_EMITTER.completed_stage_resource_use()"
    )


def test_the_build_record_carries_the_build_run_s_stage_resource_use(
    tmp_path: Path,
) -> None:
    builder = _load_builder_module()
    path, payload = _build_record_fixture(
        builder, tmp_path, stage_resource_use=[_BUILD_STAGE_ENTRY]
    )

    assert payload.get("stage_resource_use") == [_BUILD_STAGE_ENTRY]
    record = builder._read_us_build_record(path)
    assert record.stage_resource_use == [_BUILD_STAGE_ENTRY]


def test_a_record_written_before_stage_resource_use_was_recorded_has_none(
    tmp_path: Path,
) -> None:
    builder = _load_builder_module()
    path, _ = _build_record_fixture(builder, tmp_path)
    payload = json.loads(path.read_text())
    payload.pop("stage_resource_use", None)
    builder._write_us_build_record(path.parent, payload)

    record = builder._read_us_build_record(path)

    assert record.stage_resource_use == []


def test_certification_lists_the_build_s_stages_then_its_own(tmp_path: Path) -> None:
    import ast

    builder = _load_builder_module()
    path, _ = _build_record_fixture(
        builder, tmp_path, stage_resource_use=[_BUILD_STAGE_ENTRY]
    )
    record = builder._read_us_build_record(path)
    telemetry = SimpleNamespace(
        completed_stage_resource_use=lambda: [_CERTIFICATION_STAGE_ENTRY]
    )

    block = builder._certified_stage_resource_use(record, telemetry)

    assert block == {
        "memory_measure": "footprint",
        "reading_interval_seconds": 0.5,
        "stages": [_BUILD_STAGE_ENTRY, _CERTIFICATION_STAGE_ENTRY],
    }
    assert builder._certified_stage_resource_use(record, None)["stages"] == [
        _BUILD_STAGE_ENTRY
    ]
    keywords = {
        kw.arg: ast.unparse(kw.value) for kw in _manifest_call(builder).keywords
    }
    assert (
        keywords.get("stage_resource_use")
        == "_certified_stage_resource_use(record, telemetry)"
    )


def test_both_manifests_record_each_stage_s_resource_use(monkeypatch, tmp_path) -> None:
    builder = _load_builder_module()
    release_id = "populace-us-2024-stage-resource-use"
    release_dir = tmp_path / "release" / release_id
    release_dir.mkdir(parents=True)
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir()
    (artifact_root / builder.DATASET_FILENAME).write_bytes(b"h5")
    (artifact_root / builder.CALIBRATION_FILENAME).write_bytes(b"npz")
    (release_dir / "us_source_coverage.json").write_text("{}")
    (release_dir / "us_ssi_take_up.json").write_text("{}")
    monkeypatch.setattr(
        builder,
        "_runtime_versions",
        lambda: {
            "python": "3.14.0",
            "microcosm-data": "0.1.0",
            "policyengine-core": "3.32.5",
            "policyengine-us": "2.2.1",
        },
    )
    monkeypatch.setattr(builder, "_git_output", lambda *args: "a" * 40)
    block = {
        "memory_measure": "footprint",
        "reading_interval_seconds": 0.5,
        "stages": [_BUILD_STAGE_ENTRY, _CERTIFICATION_STAGE_ENTRY],
    }

    builder._build_manifests(
        diagnostics_outcome=SimpleNamespace(
            status="failed",
            expected_schema_version=8,
            error_code="validation_error",
            message="Target hierarchy is incomplete.",
        ),
        stage_resource_use=block,
        **_minimal_manifest_kwargs(builder, release_id, release_dir, artifact_root),
    )

    build_manifest = json.loads((release_dir / "build_manifest.json").read_text())
    release_manifest = json.loads((release_dir / "release_manifest.json").read_text())
    assert build_manifest.get("stage_resource_use") == block
    assert release_manifest["build"].get("stage_resource_use") == block


def test_build_progress_hands_over_its_emitter_s_completed_stages() -> None:
    from microcosm.build.stage_resource_use import StageResourceRecorder
    from microcosm.build.telemetry_emitter import TelemetryRun
    from test_support.microcosm_build.telemetry import FakeTelemetryEmitter

    builder = _load_builder_module()
    emitter = FakeTelemetryEmitter(
        TelemetryRun("rel-1", "US", "us_fiscal_refresh"),
        stage_resources=StageResourceRecorder(run_id="rel-1"),
    )
    progress = builder._BuildProgress(
        run_id="rel-1", emitter=emitter, staging_bundle=None
    )

    progress.stage("target_registry")
    progress.stage("load_base_frame")

    assert [entry["stage_id"] for entry in progress.completed_stage_resource_use()] == [
        "target_registry"
    ]


# ---------------------------------------------------------------------------
# Sample builds (--sample-receipt): the release run on a sample of a base H5
# that tools/sample_us_base_households.py wrote, for the 5% national run. The
# build record names the sample and no tier certifies it.
# ---------------------------------------------------------------------------

_SAMPLED_BASE_BYTES = b"sampled base"
_SAMPLED_HOUSEHOLDS = 9_000

#: The checks a sample build records as information (tracker task 1.9 · 2):
#: the 24 whose verdict depends on the number of households and the 10 whose
#: dependence the code does not settle, less the two exact-k checks (a sample
#: build cannot run --exact-k) and the reform-coverage smoke (certification's,
#: which refuses a sample build).
_SAMPLE_SIZE_DEPENDENT_CHECKS = (
    "us_national_farm_business_income",
    "us_national_domestic_production_ald",
    "us_national_child_support",
    "us_national_form_4952_election",
    "us_national_capital_gain_details",
    "us_national_casualty_loss",
    "us_national_retirement_distributions",
    "us_national_reported_coverage_vintage",
    "us_national_ssi_take_up",
    "us_national_medicaid_take_up",
    "us_national_snap_state_take_up",
    "us_national_degenerate_input",
    "us_national_ecps_parity",
    "us_national_ssi_take_up_final",
    "us_national_ssi_take_up_delivery",
    "medicaid_final_diagnostics_not_evaluated",
    "us_national_reported_coverage_vintage_export",
    "us_national_release_gates.zero_support_targets",
    "us_national_release_gates.critical_target_fit",
    "us_national_release_gates.soi_table_1_4_national_dollar_fit",
    "us_national_release_input_coverage",
    "us_national_export_input_mass",
    "us_national_qrf_tail_concentration",
    "us_national_qrf_tail_concentration.register_mismatch",
)
_SAMPLE_UNSETTLED_CHECKS = (
    "us_national_qbi_inputs",
    "us_national_disability_benefits",
    "us_national_workers_compensation",
    "us_national_educator_expense",
    "us_national_energy_subsidy",
    "us_national_misc_itemized",
    "us_national_spm_independence_role",
    "us_national_prior_year_income",
    "us_national_scf_wealth",
    "us_national_esi_premiums_anchor",
)


def _sample_receipt_fixture(tmp_path: Path) -> tuple[Path, Path]:
    """A sampled base H5 (its bytes only) and the base sampler's receipt."""

    sampled_h5 = tmp_path / "base-sample" / "base_populace_us_2024_puf_support.h5"
    sampled_h5.parent.mkdir(parents=True)
    sampled_h5.write_bytes(_SAMPLED_BASE_BYTES)
    receipt = sampled_h5.parent / "sample_receipt.json"
    receipt.write_text(
        json.dumps(
            {
                "kind": "us_base_source_household_sample",
                "schema_version": 1,
                "source": {"path": "/bases/full.h5", "sha256": "b" * 64},
                "design": {"unit": "source_household", "fraction": 0.05, "seed": 0},
                "selection": {
                    "households": _SAMPLED_HOUSEHOLDS,
                    "source_households": _SAMPLED_HOUSEHOLDS // 2,
                },
                "output": {
                    "path": str(sampled_h5),
                    "sha256": hashlib.sha256(_SAMPLED_BASE_BYTES).hexdigest(),
                },
            }
        )
    )
    return sampled_h5, receipt


def _sample_build_argv(
    sampled_h5: Path, receipt: Path, out: Path, *extra: str
) -> list[str]:
    return [
        "--base-h5",
        str(sampled_h5),
        "--sample-receipt",
        str(receipt),
        "--ledger-facts",
        "facts.jsonl",
        "--out",
        str(out),
        "--no-staging",
        *extra,
    ]


def test_a_sample_build_reads_the_base_samplers_receipt_for_its_own_h5(
    tmp_path: Path,
) -> None:
    builder = _load_builder_module()
    sampler_path = _TEST_PATHS.repository / "tools" / "sample_us_base_households.py"
    spec = importlib.util.spec_from_file_location(
        "sample_us_base_households", sampler_path
    )
    sampler = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(sampler)
    assert builder.US_SAMPLE_RECEIPT_KIND == sampler.RECEIPT_KIND
    assert builder.US_SAMPLE_RECEIPT_SCHEMA_VERSION == sampler.RECEIPT_SCHEMA_VERSION
    sampled_h5, receipt = _sample_receipt_fixture(tmp_path)

    sample = builder._read_sample_receipt(receipt, base_h5=sampled_h5)

    assert sample == {
        "receipt": {
            "path": str(receipt.resolve()),
            "sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
        },
        "sampled_h5_sha256": hashlib.sha256(_SAMPLED_BASE_BYTES).hexdigest(),
        "full_base_sha256": "b" * 64,
        "fraction": 0.05,
        "seed": 0,
        "households": _SAMPLED_HOUSEHOLDS,
        "source_households": _SAMPLED_HOUSEHOLDS // 2,
    }
    # The receipt of another H5: the release would run on households the
    # receipt does not describe.
    other_h5 = tmp_path / "other.h5"
    other_h5.write_bytes(b"another base")
    with pytest.raises(ValueError, match="not the H5 the receipt"):
        builder._read_sample_receipt(receipt, base_h5=other_h5)
    original = json.loads(receipt.read_text())
    for changed in (
        {"kind": "us_export_household_sample"},
        {"schema_version": 2},
        {"kind": None},
    ):
        receipt.write_text(
            json.dumps(
                {
                    key: value
                    for key, value in {**original, **changed}.items()
                    if value is not None
                }
            )
        )
        with pytest.raises(ValueError, match="base sample receipt"):
            builder._read_sample_receipt(receipt, base_h5=sampled_h5)
    receipt.write_text("not json")
    with pytest.raises(ValueError, match="does not read"):
        builder._read_sample_receipt(receipt, base_h5=sampled_h5)


def test_a_sample_build_is_configured_for_its_sample_before_it_starts(
    tmp_path: Path, capsys
) -> None:
    builder = _load_builder_module()
    sampled_h5, receipt = _sample_receipt_fixture(tmp_path)
    out = tmp_path / "out"

    args = builder._parse_args(_sample_build_argv(sampled_h5, receipt, out))

    assert args.sample == builder._read_sample_receipt(receipt, base_h5=sampled_h5)
    assert args.target_surface == "national_state"
    assert args.maximum_microsim_batch_size == _SAMPLED_HOUSEHOLDS // 3
    explicit = builder._parse_args(
        _sample_build_argv(
            sampled_h5, receipt, out, "--maximum-microsim-batch-size", "2500"
        )
    )
    assert explicit.maximum_microsim_batch_size == 2500
    # route_a.sh's sample mode dry-runs the release's own arguments, which
    # carry --sample-receipt, before it builds.
    report = str(tmp_path / "report.json")
    dry_run_argv = _sample_build_argv(
        sampled_h5, receipt, out, "--dry-run-gates-report", report
    )
    assert _parse_refusal(builder, dry_run_argv, capsys) == ""
    dry_run = builder._parse_args(dry_run_argv)
    assert dry_run.sample == args.sample
    assert dry_run.dry_run_gates_report == Path(report)
    assert dry_run.target_surface == "national_state"
    refusals = (
        (("--maximum-microsim-batch-size", "3001"), "at most a third"),
        (("--maximum-microsim-batch-size", "0"), "at most a third"),
        (("--target-surface", "full"), "national_state"),
        (("--release-id", "populace-us-2024-candidate"), "'-sample-'"),
        (
            ("--dry-run-gates-report", report, "--evidence-release"),
            "no tier certifies a sample build",
        ),
    )
    for extra, message in refusals:
        with pytest.raises(SystemExit):
            builder._parse_args(_sample_build_argv(sampled_h5, receipt, out, *extra))
        assert message in capsys.readouterr().err, extra
    # The staging contract records only full runs (staging_v2 _SAMPLE_SCHEMA).
    staged = [
        argument
        for argument in _sample_build_argv(sampled_h5, receipt, out)
        if argument != "--no-staging"
    ]
    with pytest.raises(SystemExit):
        builder._parse_args([*staged, "--staging-dir", str(tmp_path / "staging")])
    assert "--no-staging" in capsys.readouterr().err
    # Without --base-h5 the build would download the published base.
    unsampled = _sample_build_argv(sampled_h5, receipt, out)[2:]
    with pytest.raises(SystemExit):
        builder._parse_args(unsampled)
    assert "requires --base-h5" in capsys.readouterr().err
    # A build without the flag keeps its defaults, and its ID claims no sample.
    full_h5 = tmp_path / "full" / "base_populace_us_2024_puf_support.h5"
    full_h5.parent.mkdir()
    full_h5.write_bytes(b"full base")
    plain_argv = [
        "--base-h5",
        str(full_h5),
        "--ledger-facts",
        "facts.jsonl",
        "--out",
        str(out),
        "--no-staging",
    ]
    plain = builder._parse_args(plain_argv)
    assert plain.sample is None
    assert plain.target_surface == "full"
    assert plain.maximum_microsim_batch_size == (
        builder.DEFAULT_MAXIMUM_MICROSIM_BATCH_SIZE
    )
    with pytest.raises(SystemExit):
        builder._parse_args([*plain_argv, "--release-id", "populace-us-2024-sample-x"])
    assert "'-sample-'" in capsys.readouterr().err


def test_a_sample_builds_ids_say_it_is_a_sample() -> None:
    builder = _load_builder_module()
    started = datetime(2026, 12, 3, 12, 0, 0, tzinfo=UTC)
    sample_args = SimpleNamespace(
        exact_k=None,
        sample_receipt=Path("sample_receipt.json"),
        staging_run_id=None,
        release_id=None,
    )
    plain_args = SimpleNamespace(
        exact_k=None, sample_receipt=None, staging_run_id=None, release_id=None
    )

    assert (
        builder._default_release_id(
            sample_args, digest="abc1234", commit="c0ffee", build_timestamp=started
        )
        == "populace-us-2024-sample-abc1234-c0ffee-20261203T120000Z"
    )
    assert (
        builder._default_release_id(
            plain_args, digest="abc1234", commit="c0ffee", build_timestamp=started
        )
        == "populace-us-2024-abc1234-c0ffee-20261203T120000Z"
    )
    assert re.fullmatch(
        r"populace-us-sample-build-20261203T120000Z-[0-9a-f]{8}",
        builder._telemetry_run_id(sample_args, timestamp=started),
    )
    assert re.fullmatch(
        r"populace-us-build-20261203T120000Z-[0-9a-f]{8}",
        builder._telemetry_run_id(plain_args, timestamp=started),
    )
    builder._assert_sample_release_id("populace-us-2024-sample-abc", sample=True)
    builder._assert_sample_release_id("populace-us-2024-abc", sample=False)
    with pytest.raises(ValueError, match="'-sample-'"):
        builder._assert_sample_release_id("populace-us-2024-abc", sample=True)
    with pytest.raises(ValueError, match="'-sample-'"):
        builder._assert_sample_release_id("populace-us-2024-sample-abc", sample=False)


def test_a_sample_runs_every_batched_step_in_at_least_three_batches() -> None:
    builder = _load_builder_module()

    assert builder._sample_batch_size(None, sampled_households=17_600) == 5_000
    assert builder._sample_batch_size(None, sampled_households=3_500) == 1_166
    assert builder._sample_batch_size(1_000, sampled_households=3_500) == 1_000
    assert builder._sample_batch_size(1_166, sampled_households=3_500) == 1_166
    for requested in (1_167, 0):
        with pytest.raises(ValueError, match="at most a third"):
            builder._sample_batch_size(requested, sampled_households=3_500)
    with pytest.raises(ValueError, match="fewer than 3 households"):
        builder._sample_batch_size(None, sampled_households=2)


def test_a_sample_run_keeps_the_state_targets_thirty_source_households_support() -> (
    None
):
    builder = _load_builder_module()
    # Forty source households in two copies each.
    source_ids = np.repeat(np.arange(1, 41), 2)
    copy_index = np.tile([0, 1], 40)
    household = pd.DataFrame(
        {
            "household_id": np.arange(80, dtype=np.int64),
            "household_source_id": source_ids,
            # Held on one copy of each of 30 source households: 30, not 60.
            "snap": np.where((source_ids <= 30) & (copy_index == 0), 100.0, 0.0),
            "eitc": np.where(source_ids <= 35, 50.0, 0.0),
            "in_ca": np.ones(80, dtype=bool),
            "in_ny": source_ids <= 29,
            "in_tx": source_ids <= 10,
        }
    )

    def target(name, measure, level, filter_column=None):
        return TargetSpec(
            name=name,
            entity="household",
            value=1.0,
            measure=measure,
            filter=filter_column,
            period=2024,
            source="test",
            metadata={"ledger_geography_level": level},
        )

    specs = (
        target("eitc_us_tx", "eitc", "country", "in_tx"),
        target("snap_ca", "snap", "state", "in_ca"),
        target("snap_ny", "snap", "state", "in_ny"),
        target("eitc_tx", "eitc", "state", "in_tx"),
    )

    rows = _stored_rows(
        household["household_id"].to_numpy(),
        {"snap": household["snap"].to_numpy(), "eitc": household["eitc"].to_numpy()},
    )

    kept, record = builder._sample_supported_targets(specs, household, target_rows=rows)

    assert [spec.name for spec in kept] == ["eitc_us_tx", "snap_ca"]
    assert record["minimum_source_households"] == 30
    assert record["state_targets"] == 3
    assert record["kept_state_targets"] == 1
    assert record["dropped_state_targets"] == [
        {"target": "eitc_tx@2024", "source_households": 10},
        {"target": "snap_ny@2024", "source_households": 29},
    ]
    with pytest.raises(ValueError, match="household_source_id"):
        builder._sample_supported_targets(
            specs, household.drop(columns="household_source_id"), target_rows=rows
        )


def _sample_support_household() -> pd.DataFrame:
    """Forty source households in two copies each, with household IDs."""

    source_ids = np.repeat(np.arange(1, 41), 2)
    copy_index = np.tile([0, 1], 40)
    return pd.DataFrame(
        {
            "household_id": np.arange(80, dtype=np.int64) * 3 + 5,
            "household_source_id": source_ids,
            "snap": np.where((source_ids <= 30) & (copy_index == 0), 100.0, 0.0),
            "eitc": np.where(source_ids <= 35, 50.0, 0.0),
            "unstored": np.where(source_ids <= 31, 1.0, 0.0),
        }
    )


def _state_target(name: str, measure: str) -> TargetSpec:
    return TargetSpec(
        name=name,
        entity="household",
        value=1.0,
        measure=measure,
        period=2024,
        source="test",
        metadata={"ledger_geography_level": "state"},
    )


def _stored_rows(household_ids: np.ndarray, columns: dict) -> StoredTargetRows:
    """Target rows holding ``columns`` for the households ``household_ids``."""

    return target_rows_from_household_columns(
        pd.DataFrame({"household_id": household_ids, **columns}), tuple(columns)
    )


def test_a_sample_run_counts_each_state_targets_support_from_its_stored_row() -> None:
    builder = _load_builder_module()
    household = _sample_support_household()
    source_ids = household["household_source_id"].to_numpy()
    # The stored rows, not the household table's columns, say which households
    # hold each measure: snap on 30 source households in the table but 29 in
    # its row, eitc on 35 in the table but 29 in its row, where a NaN and an
    # infinite value do not count.
    eitc_row = np.where(source_ids <= 31, 50.0, 0.0)
    eitc_row[source_ids == 30] = np.nan
    eitc_row[source_ids == 31] = np.inf
    rows = _stored_rows(
        household["household_id"].to_numpy(),
        {
            "helper_column": np.ones(80),
            "snap": np.where(source_ids <= 29, 100.0, 0.0),
            "eitc": eitc_row,
        },
    )
    specs = (
        _state_target("snap_ca", "snap"),
        _state_target("eitc_tx", "eitc"),
        # A measure no row stores is read from the household table.
        _state_target("unstored_ny", "unstored"),
    )

    kept, record = builder._sample_supported_targets(specs, household, target_rows=rows)

    assert [spec.name for spec in kept] == ["unstored_ny"]
    assert record["dropped_state_targets"] == [
        {"target": "eitc_tx@2024", "source_households": 29},
        {"target": "snap_ca@2024", "source_households": 29},
    ]


def test_a_sample_run_reads_rows_only_in_the_household_tables_order() -> None:
    builder = _load_builder_module()
    household = _sample_support_household()
    rows = _stored_rows(
        household["household_id"].to_numpy()[::-1],
        {"snap": household["snap"].to_numpy()[::-1]},
    )

    with pytest.raises(ValueError, match="household order"):
        builder._sample_supported_targets(
            (_state_target("snap_ca", "snap"),), household, target_rows=rows
        )


def _two_measure_frame() -> Frame:
    rng = np.random.default_rng(3)
    n_households = 50
    household = pd.DataFrame(
        {
            "household_id": np.arange(n_households, dtype=np.int64) * 2 + 1,
            "snap": np.where(rng.random(n_households) < 0.4, 120.0, 0.0),
            "eitc": np.where(rng.random(n_households) < 0.3, -0.0, 75.0),
            "not_a_measure": np.ones(n_households),
        }
    )
    household.loc[3, "eitc"] = np.nan
    person = pd.DataFrame(
        {
            "person_id": np.arange(n_households, dtype=np.int64),
            "person_household_id": household["household_id"].to_numpy(),
        }
    )
    return Frame(
        {"person": person, "household": household},
        EntitySchema(group_entities=("household",)),
        {
            "household": Weights(
                values=rng.uniform(1.0, 5.0, n_households), kind=WeightKind.DESIGN
            )
        },
    )


def test_stored_target_rows_compile_like_the_frame_columns() -> None:
    frame = _two_measure_frame()
    registry = TargetRegistry(
        (
            _state_target("snap_ca", "snap"),
            _state_target("eitc_tx", "eitc"),
            _state_target("snap_ny", "snap"),
        ),
        country="us",
    )

    rows = _checkpoint_rows(frame, ("snap", "eitc"))

    # The rows target compilation stores are the rows the kernel reads.
    assert isinstance(rows, StoredTargetRows)
    assert rows.weight_entity == "household"
    assert rows.row_names == ("snap", "eitc")
    np.testing.assert_array_equal(
        rows.record_ids, frame.table("household")["household_id"]
    )
    targets = registry.to_target_set()
    from_rows = build_constraint_matrix_from_rows(frame, targets, rows)
    from_columns = build_constraint_matrix(frame, targets)
    assert from_rows.names == from_columns.names
    assert [skip.target.name for skip in from_rows.skipped] == ["eitc_tx"]
    assert from_rows.matrix.data.tobytes() == from_columns.matrix.data.tobytes()
    np.testing.assert_array_equal(from_rows.matrix.indices, from_columns.matrix.indices)
    np.testing.assert_array_equal(from_rows.matrix.indptr, from_columns.matrix.indptr)


def test_each_release_solve_reads_the_stored_target_rows() -> None:
    import ast

    builder = _load_builder_module()
    main_fn = next(
        node
        for node in ast.parse(Path(builder.__file__).read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "_main"
    )
    solves = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id
        in {"calibrate", "calibrate_l0_refit", "calibrate_exact_k_ladder"}
    ]
    [rows_loaded] = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_load_or_materialize_target_frame"
    ]
    [sample_narrowing] = [
        node
        for node in ast.walk(main_fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_sample_supported_targets"
    ]
    # Target compilation returns StoredTargetRows, the type the solves take,
    # so each solve gets the rows themselves: no wrapper is built, and a solve
    # call whose result _main keeps past the constraint-matrix drop names no
    # function that reads the matrix (test_us_release_frees_after_last_use).
    assert not hasattr(builder, "_stored_target_rows")
    assert len(solves) == 3
    for solve in solves:
        keywords = {
            keyword.arg: ast.unparse(keyword.value) for keyword in solve.keywords
        }
        assert keywords.get("target_rows") == "target_rows", solve.func.id
    assert [ast.unparse(target) for target in rows_loaded.targets] == [
        "(target_frame, target_rows, registry, compilation)"
    ]
    assert (
        rows_loaded.lineno
        < sample_narrowing.lineno
        < min(solve.lineno for solve in solves)
    )
    sample_keywords = {
        keyword.arg: ast.unparse(keyword.value) for keyword in sample_narrowing.keywords
    }
    assert sample_keywords.get("target_rows") == "target_rows"


def test_a_sample_run_records_its_household_count_checks_instead_of_failing() -> None:
    builder = _load_builder_module()
    farm = builder.GateResult(
        name="farm_business_income_signal",
        passed=False,
        failures=("no negative farm rent record",),
        details={},
    )
    casualty = builder.GateResult(
        name="casualty_loss_signal", passed=True, failures=(), details={}
    )
    pregnancy = builder.GateResult(
        name="pregnancy_signal", passed=False, failures=("share 0.1",), details={}
    )
    zero_support = ["2 positive fiscal targets have zero materialized support."]

    checks = builder._SampleInformationalChecks(enabled=True)

    # The gate battery decides whether a check fails the build (the run's
    # --sample-receipt waives the entries recorded here); the record keeps
    # each informational check's verdict, and nothing of the others.
    checks.note("us_national_farm_business_income", farm)
    checks.note("us_national_casualty_loss", casualty)
    checks.note("us_national_pregnancy", pregnancy)
    assert (
        checks.enforced("us_national_release_gates.zero_support_targets", zero_support)
        == []
    )
    assert checks.enforced("us_national_pregnancy", ["share 0.1"]) == ["share 0.1"]
    assert checks.is_informational("us_national_degenerate_input") is True
    assert checks.is_informational("us_national_pregnancy") is False
    record = checks.record()
    farm_reason = builder.US_SAMPLE_INFORMATIONAL_CHECKS[
        "us_national_farm_business_income"
    ].reason
    assert record["checks"]["us_national_farm_business_income"] == {
        "passed": False,
        "failures": ["no negative farm rent record"],
        "reason": farm_reason,
    }
    assert record["checks"]["us_national_casualty_loss"]["passed"] is True
    assert "us_national_pregnancy" not in record["checks"]
    assert record["failed"] == [
        "us_national_farm_business_income",
        "us_national_release_gates.zero_support_targets",
    ]
    assert "us_national_qbi_inputs" in record["not_run"]
    assert "us_national_farm_business_income" not in record["not_run"]
    with pytest.raises(RuntimeError, match="recorded twice"):
        checks.note("us_national_farm_business_income", farm)
    # Without the flag nothing is recorded, and every check fails the build
    # as before.
    plain = builder._SampleInformationalChecks(enabled=False)
    plain.note("us_national_farm_business_income", farm)
    assert (
        plain.enforced("us_national_release_gates.zero_support_targets", zero_support)
        == zero_support
    )
    assert plain.is_informational("us_national_degenerate_input") is False
    assert plain.record() is None


def test_a_sample_run_records_the_checks_the_survey_found_size_dependent() -> None:
    from microcosm.build.us_runtime.gate_scopes import us_scoped_gate_manifest

    builder = _load_builder_module()
    declared = {entry.id for entry in us_scoped_gate_manifest("us_national").gates}
    checks = builder.US_SAMPLE_INFORMATIONAL_CHECKS

    assert sorted(checks) == sorted(
        (*_SAMPLE_SIZE_DEPENDENT_CHECKS, *_SAMPLE_UNSETTLED_CHECKS)
    )
    assert sorted(
        key for key, check in checks.items() if check.classification == "size_dependent"
    ) == sorted(_SAMPLE_SIZE_DEPENDENT_CHECKS)
    assert sorted(
        key for key, check in checks.items() if check.classification == "unclear"
    ) == sorted(_SAMPLE_UNSETTLED_CHECKS)
    for key, check in checks.items():
        assert check.reason.strip(), key
        if check.entry is not None:
            assert check.entry in declared, key
            assert key == check.entry or key.startswith(f"{check.entry}."), key
    # Every one is routed through the sample record where the build runs it:
    # an entry's own check where a gate battery site evaluates the entry with
    # the build's record, which notes its verdict; a part of the release
    # checks where the build records each part's lines; and a part of another
    # entry's check, or a check no entry carries, where the build records
    # its lines.
    import ast

    source = (
        _TEST_PATHS.repository / "tools" / "build_us_fiscal_refresh_release.py"
    ).read_text()
    noted = set()
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id.startswith("_national_")
            and node.args
            and any(
                keyword.arg == "sample_checks"
                and ast.unparse(keyword.value) == "sample_checks"
                for keyword in node.keywords
            )
        ):
            first = node.args[0]
            for literal in first.elts if isinstance(first, ast.Tuple) else (first,):
                if isinstance(literal, ast.Constant):
                    noted.add(literal.value)
    partly = f"{builder._SAMPLE_PARTLY_INFORMATIONAL_ENTRY}."
    assert re.search(
        r'sample_checks\.enforced\(\s*f"\{_SAMPLE_PARTLY_INFORMATIONAL_ENTRY\}\.\{part\}"',
        source,
    )
    target_fit_parts = inspect.getsource(builder._release_gate_target_fit_failures)
    for key in checks:
        if key.startswith(partly):
            assert f'"{key.removeprefix(partly)}":' in target_fit_parts, key
            continue
        assert key in noted or re.search(
            r"sample_checks\.(?:enforced|note_failures)\(\s*" + re.escape(f'"{key}"'),
            source,
        ), key


def test_the_release_gates_target_fit_part_is_what_the_release_gates_report() -> None:
    builder = _load_builder_module()
    result = SimpleNamespace(
        initial_loss=2.0,
        final_loss=1.0,
        diagnostics=[
            SimpleNamespace(
                name="snap_ak@2024",
                target=5.0,
                initial_estimate=0.0,
                final_estimate=0.0,
                relative_error=-1.0,
            )
        ],
        problem=None,
        skipped=(),
    )
    compilation = {
        "dropped_target_names": [],
        "gate_congressional_district_targets": False,
        "diagnostic_only_dropped_target_names": [],
    }

    parts = builder._release_gate_target_fit_failures(result, compilation)

    assert list(parts) == [
        "zero_support_targets",
        "critical_target_fit",
        "soi_table_1_4_national_dollar_fit",
    ]
    assert parts["zero_support_targets"] == [
        "1 positive fiscal targets have zero materialized support "
        "(examples: snap_ak@2024)."
    ]
    reported = builder._release_gate_failures(result, compilation)
    in_order = [line for lines in parts.values() for line in lines]
    start = reported.index(in_order[0])
    assert reported[start : start + len(in_order)] == in_order


def test_the_sample_receipt_waives_each_entry_a_sample_records_but_the_release_checks(
    tmp_path: Path,
) -> None:
    """The release checks are partly information on a sample build: the
    entry records its target-fit parts and its other lines fail a sample
    build, so the receipt does not waive it."""
    builder = _load_builder_module()
    entries = {
        check.entry
        for check in builder.US_SAMPLE_INFORMATIONAL_CHECKS.values()
        if check.entry is not None
    } - {"us_national_release_gates"}

    waivers = builder._national_gate_waivers(
        SimpleNamespace(sample_receipt=tmp_path / "sample_receipt.json")
    )

    assert entries and set(waivers) == entries
    assert all(flags == ["--sample-receipt"] for flags in waivers.values())
    assert builder._national_gate_waivers(SimpleNamespace(sample_receipt=None)) == {}


def test_a_sample_builds_record_names_its_sample_and_no_tier_certifies_it(
    tmp_path: Path, monkeypatch
) -> None:
    builder = _load_builder_module()
    sample = {
        "receipt": {"path": "/samples/sample_receipt.json", "sha256": "e" * 64},
        "households": _SAMPLED_HOUSEHOLDS,
    }
    path, payload = _build_record_fixture(builder, tmp_path, sample=sample)
    assert payload.get("sample") == sample
    assert builder._read_us_build_record(path).sample == sample
    monkeypatch.setattr(builder, "_git_dirty_paths", lambda **_: [])
    monkeypatch.setattr(builder, "_git_output", lambda *args: "c" * 40)
    _stub_certify_telemetry(builder, monkeypatch)
    certified: list[object] = []
    monkeypatch.setattr(
        builder,
        "_certify_us_build",
        lambda record, **options: certified.append(record),
    )

    for tier in ([], ["--evidence-release"]):
        with pytest.raises(SystemExit, match="sample build"):
            builder.certify_main([str(path.parent), *tier])

    assert certified == []
    assert not (path.parent / "releases").exists()
    # A build without the flag records no sample at all.
    _, plain = _build_record_fixture(builder, tmp_path / "plain")
    assert "sample" not in plain


def test_a_sample_builds_files_start_no_later_build_and_judge_none(
    tmp_path: Path, capsys
) -> None:
    builder = _load_builder_module()
    path, _ = _build_record_fixture(
        builder, tmp_path, sample={"households": _SAMPLED_HOUSEHOLDS}
    )
    sample_h5 = path.parent / "artifacts" / builder.DATASET_FILENAME
    diagnostics = (
        path.parent / builder.US_BUILD_FILES_DIRECTORY / "calibration_diagnostics.json"
    )
    assert "sample build" in (builder._sample_build_holding(sample_h5) or "")
    base = [
        "--ledger-facts",
        "facts.jsonl",
        "--out",
        str(tmp_path / "next"),
        "--no-staging",
    ]
    refusals = (
        # Even beside an export input-mass reference: its households are a sample.
        [
            "--base-h5",
            str(sample_h5),
            "--export-input-mass-reference-h5",
            str(tmp_path / "reference.h5"),
        ],
        ["--export-input-mass-reference-h5", str(sample_h5)],
        ["--incumbent-diagnostics", str(diagnostics)],
    )
    for extra in refusals:
        with pytest.raises(SystemExit):
            builder._parse_args([*base, *extra])
        assert "sample build" in capsys.readouterr().err, extra
    plain_path, _ = _build_record_fixture(builder, tmp_path / "plain")
    assert (
        builder._sample_build_holding(
            plain_path.parent / "artifacts" / builder.DATASET_FILENAME
        )
        is None
    )


def test_a_sample_builds_out_awaits_no_certification(tmp_path: Path) -> None:
    """No tier certifies a sample build, so its --out awaits no certification
    and a rerun may build into it; a plain build's --out is still refused."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(
        builder, tmp_path / "sample", sample={"households": _SAMPLED_HOUSEHOLDS}
    )
    try:
        builder._refuse_overwriting_a_build_awaiting_certification(path.parent)
    except RuntimeError as error:
        refusal = str(error)
    else:
        refusal = None

    assert refusal is None
    plain_path, _ = _build_record_fixture(builder, tmp_path / "plain")
    with pytest.raises(RuntimeError, match="awaiting certification"):
        builder._refuse_overwriting_a_build_awaiting_certification(plain_path.parent)


def test_a_sample_build_prints_no_command_to_certify_it(capsys, tmp_path: Path) -> None:
    builder = _load_builder_module()

    builder._print_built_result(
        build="populace-us-2024-sample-fixture-build",
        release_root=tmp_path,
        build_dir=tmp_path / "build",
        artifact_root=tmp_path / "artifacts",
        build_record=tmp_path / builder.US_BUILD_RECORD_FILENAME,
        sample=True,
    )

    printed = json.loads(capsys.readouterr().out)
    assert printed.get("sample") is True
    assert printed["certifiable_as_certified"] is False
    assert "certify_command" not in printed
    assert "evidence_certify_command" not in printed
    assert "sample build" in printed["next"]


def test_a_sample_builds_files_start_no_later_build_from_its_support(
    tmp_path: Path, capsys
) -> None:
    """A later build given a sample build's H5 as its frozen support, its
    selection manifest or its weights as a warm start would calibrate a
    sample of households under an ID that claims no sample, which
    certification would accept."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(
        builder, tmp_path, sample={"households": _SAMPLED_HOUSEHOLDS}
    )
    base = [
        "--ledger-facts",
        "facts.jsonl",
        "--out",
        str(tmp_path / "next"),
        "--no-staging",
    ]
    for flag, held in (
        ("--selection-source-h5", path.parent / "artifacts" / "sample.h5"),
        ("--selection-source-manifest", path.parent / "build_manifest.json"),
        ("--warm-start-calibration-npz", path.parent / "artifacts" / "weights.npz"),
    ):
        try:
            builder._parse_args([*base, flag, str(held)])
        except SystemExit:
            refusal = capsys.readouterr().err
        else:
            refusal = ""
        assert f"{flag} {held} belongs to sample build" in refusal, flag


def _parse_refusal(builder, argv: list[str], capsys) -> str:
    """The parser's error output for ``argv``, or "" when it parses."""

    try:
        builder._parse_args(argv)
    except SystemExit:
        return capsys.readouterr().err
    return ""


def test_a_base_sample_runs_only_as_a_sample_build(tmp_path: Path, capsys) -> None:
    """The base sampler's H5, with its receipt beside it, given to a build
    without --sample-receipt would run as a full build under an ID that claims
    no sample, which certification would accept."""
    builder = _load_builder_module()
    sampled_h5, receipt = _sample_receipt_fixture(tmp_path)

    refusal = _parse_refusal(
        builder,
        [
            "--base-h5",
            str(sampled_h5),
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            str(tmp_path / "out"),
            "--no-staging",
        ],
        capsys,
    )

    assert "--sample-receipt" in refusal
    assert str(receipt) in refusal


def test_a_sample_builds_ssi_take_up_diagnostics_seed_no_later_build(
    tmp_path: Path, capsys
) -> None:
    """--ssi-take-up-prior-weight-basis sets a build's SSI take-up thresholds
    from an earlier build's weighted candidate counts; a sample build's are a
    sample's."""
    builder = _load_builder_module()
    path, _ = _build_record_fixture(
        builder, tmp_path, sample={"households": _SAMPLED_HOUSEHOLDS}
    )
    held = path.parent / builder.US_BUILD_FILES_DIRECTORY / "us_ssi_take_up.json"

    refusal = _parse_refusal(
        builder,
        [
            "--ledger-facts",
            "facts.jsonl",
            "--out",
            str(tmp_path / "next"),
            "--no-staging",
            "--ssi-take-up-prior-weight-basis",
            str(held),
            "--ssi-take-up-prior-weight-basis-sha256",
            "a" * 64,
        ],
        capsys,
    )

    assert f"--ssi-take-up-prior-weight-basis {held} belongs to sample build" in (
        refusal
    )


def test_an_unfinished_sample_build_over_a_failed_build_is_a_sample_build(
    tmp_path: Path,
) -> None:
    """A sample build may write into a failed build's --out, whose record
    stays until the sample build writes its own: until then its
    build_incomplete.json names it."""
    builder = _load_builder_module()
    path, payload = _build_record_fixture(builder, tmp_path)
    payload["terminal_gate_failures"] = ["Input coverage failed: x"]
    builder._write_us_build_record(path.parent, payload)
    builder._mark_build_incomplete(
        path.parent, build="populace-us-2024-sample-abc1234-c0ffee-20261203T120000Z"
    )

    held = builder._sample_build_holding(
        path.parent / "artifacts" / builder.DATASET_FILENAME
    )

    assert "sample build populace-us-2024-sample-abc1234" in (held or "")


def test_a_sample_builds_export_audit_reads_the_targets_it_calibrated() -> None:
    """--audit-export-targets checks every target the build calibrated, so a
    sample build's audit leaves out the state targets it dropped."""
    builder = _load_builder_module()

    def target(name: str, level: str) -> TargetSpec:
        return TargetSpec(
            name=name,
            entity="household",
            value=1.0,
            measure="snap",
            period=2024,
            source="test",
            metadata={"ledger_geography_level": level},
        )

    specs = (
        target("snap_us", "country"),
        target("snap_ca", "state"),
        target("snap_ny", "state"),
    )
    state_targets = {
        "dropped_state_targets": [{"target": "snap_ny@2024", "source_households": 3}]
    }

    audited = builder._sample_audited_target_specs(specs, state_targets)

    assert [spec.name for spec in audited] == ["snap_us", "snap_ca"]
    assert builder._sample_audited_target_specs(specs, None) == specs


def test_a_sample_run_records_the_qrf_tail_verdict_whatever_the_option(
    tmp_path: Path,
) -> None:
    """--allow-qrf-tail-concentration keeps the tail check's failure off the
    build's failures; the sample record still names its verdict."""
    builder = _load_builder_module()
    frame = _qrf_export_frame(builder, _qrf_build_m_values())

    for allow in (False, True):
        checks = builder._SampleInformationalChecks(enabled=True)
        failures: list[str] = []
        with armed_national_gate_battery(
            builder,
            tmp_path / "out",
            sample={"households": 3000},
            sample_receipt=tmp_path / "sample_receipt.json",
            allow_qrf_tail_concentration=allow,
        ):
            builder._record_qrf_tail_concentration_gate(
                frame,
                base_frame=frame,
                exclusions_path=None,
                allow_concentration=allow,
                terminal_gate_failures=failures,
                release_dir=tmp_path,
                telemetry=builder._TerminalBatchProgress(
                    _RecordingTelemetry(), failures
                ),
                sample_checks=checks,
            )
        recorded = checks.record()["checks"]["us_national_qrf_tail_concentration"]

        assert failures == [], allow
        assert recorded["passed"] is False, allow
        assert recorded["failures"], allow


def test_a_sample_build_has_no_incumbent_to_compare_against(
    tmp_path: Path, capsys
) -> None:
    """--incumbent-diagnostics is compared after the solve with the calibrated
    target set, which a sample build narrows to the state targets its sample
    holds, so no incumbent matches it: refused before the build starts."""
    builder = _load_builder_module()
    sampled_h5, receipt = _sample_receipt_fixture(tmp_path)
    incumbent = tmp_path / "incumbent" / "calibration_diagnostics.json"
    incumbent.parent.mkdir()
    incumbent.write_text("{}")

    refusal = _parse_refusal(
        builder,
        _sample_build_argv(
            sampled_h5,
            receipt,
            tmp_path / "out",
            "--incumbent-diagnostics",
            str(incumbent),
        ),
        capsys,
    )

    assert "--sample-receipt" in refusal
    assert "--incumbent-diagnostics" in refusal

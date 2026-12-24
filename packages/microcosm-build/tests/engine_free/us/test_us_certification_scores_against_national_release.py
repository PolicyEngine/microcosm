"""US certification scores the build against a build of the national release.

The build record carries what the comparison compiles from; certification
takes the feed and the build to compare with as options, checks the
comparison's inputs before the post-export checks and scores it after every
check and before the manifests, on its own pool settings, and both manifests
record it (microcosm#1889).
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from microcosm.build.us_runtime import (
    US_ESI_EMPLOYER_PREMIUM_COLUMN,
    US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS,
)
from microcosm.build.worker_pool import WorkerPoolSettings
from test_support.microcosm_build.us_certification_comparison import (
    CERTIFIED_BUILD,
    CERTIFIED_BYTES,
    CURRENT_BUILD,
    CURRENT_BYTES,
    DATASET_FILENAME,
    EARLIER_BUILD,
    REPO_ID,
    SCORECARD_SUMMARY,
    scorecard,
    sha256_of,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _load_builder_module():
    path = _TEST_PATHS.repository / "tools" / "build_us_fiscal_refresh_release.py"
    spec = importlib.util.spec_from_file_location(
        "build_us_fiscal_refresh_release", path
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def builder():
    return _load_builder_module()


def _function(builder, name: str) -> ast.FunctionDef:
    tree = ast.parse(Path(builder.__file__).read_text())
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )


def _calls(function: ast.AST, name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    ]


def test_the_build_record_carries_what_the_comparison_compiles_from(builder) -> None:
    """Schema 5 added the two target options among the settings and the feed's
    path; schema 6 kept them and added the cps_educational_attainment setting;
    schema 7 kept them and added the infant-support gate's verdict."""

    assert builder.US_BUILD_RECORD_SCHEMA_VERSION == 7
    assert {"age_targets", "allow_unaged_dollar_targets", "scf_education_debt"} <= set(
        builder.US_BUILD_RECORD_SETTINGS
    )
    [call] = _calls(_function(builder, "_main"), "_us_build_record")
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
    assert keywords.get("ledger_facts_path") == (
        "str(Path(args.ledger_facts).expanduser().resolve())"
    )


def test_certification_takes_the_feed_and_the_build_to_compare_with(
    builder, tmp_path: Path
) -> None:
    parser = builder._certify_parser()
    defaults = parser.parse_args([str(tmp_path)])
    assert (
        getattr(defaults, "ledger_facts", "missing"),
        getattr(defaults, "reference_build", "missing"),
    ) == (None, None)
    named = parser.parse_known_args(
        [
            str(tmp_path),
            "--ledger-facts",
            str(tmp_path / "facts.jsonl"),
            "--reference-build",
            EARLIER_BUILD,
        ]
    )[0]
    assert (
        getattr(named, "ledger_facts", None),
        getattr(named, "reference_build", None),
    ) == (tmp_path / "facts.jsonl", EARLIER_BUILD)
    [chosen] = _calls(
        _function(builder, "_certify_main_with_close_out"), "_Certification"
    )
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in chosen.keywords}
    assert keywords.get("ledger_facts") == "args.ledger_facts"
    assert keywords.get("reference_build") == "args.reference_build"


def test_the_comparison_is_checked_first_and_scored_after_every_check(
    builder,
) -> None:
    """Its inputs and the build it compares with are checked before the H5 is
    scored; it is scored after the post-export checks, coverage, take-up and
    the evidence tier's ownership, and before the manifests, so a failure
    leaves no manifest and is not recorded as a gate failure of the build."""

    source = inspect.getsource(builder._certify_us_build)
    prepare = "comparison = _prepare_certification_comparison(record, certification)"
    score = "certification.comparison = _score_against_comparison_build("
    assert prepare in source
    assert score in source
    assert source.index(prepare) < source.index("_open_post_export_scorer(")
    for check in (
        "_close_post_export_scorer(",
        "write_us_source_coverage_diagnostics(",
        "write_us_snap_state_take_up_diagnostics(",
        "evidence_known_failures = _evidence_known_failures(",
    ):
        assert source.index(check) < source.index(score), check
    assert source.index(score) < source.index("_build_manifests(")
    # The certification record names the comparison, so it is written after
    # scoring (tracker task 7b · 6).
    assert source.index(score) < source.index(
        "certification.write_release_certification("
    )
    for name in (
        "_prepare_certification_comparison",
        "_score_against_comparison_build",
    ):
        assert not _calls(_function(builder, name), "_record_certification_failures")
    for node in ast.walk(_function(builder, "_certify_us_build")):
        if isinstance(node, ast.Try):
            assert not _calls(node, "_score_against_comparison_build")


def _record(tmp_path: Path, *, facts: bytes, crosswalk: bytes, **settings):
    """What certification's comparison reads of a build record."""

    release_root = tmp_path / "out"
    artifact_root = release_root / "artifacts"
    artifact_root.mkdir(parents=True)
    build_dir = release_root / "build"
    build_dir.mkdir()
    (artifact_root / DATASET_FILENAME).write_bytes(CERTIFIED_BYTES)
    feed = tmp_path / "consumer_facts_us.jsonl"
    feed.write_bytes(facts)
    crosswalk_file = tmp_path / "crosswalk.csv"
    crosswalk_file.write_bytes(crosswalk)
    options = {
        "age_targets": True,
        "allow_unaged_dollar_targets": False,
        "scf_education_debt": False,
        "maximum_microsim_batch_size": 2000,
    }
    options.update(settings)
    return SimpleNamespace(
        build=CERTIFIED_BUILD,
        commit="c" * 40,
        release_root=release_root,
        artifact_root=artifact_root,
        build_dir=build_dir,
        dataset_filename=DATASET_FILENAME,
        settings=options,
        ledger_facts_path=str(feed),
        payload={
            "files": {"dataset": {"sha256": sha256_of(CERTIFIED_BYTES)}},
            "record_sha256": "9" * 64,
        },
        manifest_inputs={"ledger_artifact": {"facts_sha256": sha256_of(facts)}},
        source_coverage={
            "congressional_district_vintage_crosswalk": {
                "path": str(crosswalk_file),
                "sha256": sha256_of(crosswalk),
            }
        },
    )


def _certification(builder, tmp_path: Path, **options):
    release_dir = tmp_path / "out" / "releases" / builder.US_NATIONAL_RELEASE_ID
    release_dir.mkdir(parents=True, exist_ok=True)
    return builder._Certification(
        evidence_release=False,
        owner_patterns=(),
        owners_file=None,
        owners_file_sha256=None,
        release_dir=release_dir,
        build=CERTIFIED_BUILD,
        commit="d" * 40,
        changed_since_build=(),
        **options,
    )


def _comparison_build(builder, **changes):
    fields = {
        "release": builder.US_NATIONAL_RELEASE_ID,
        "build": CURRENT_BUILD,
        "repo_id": REPO_ID,
        "path_in_repo": f"x/{DATASET_FILENAME}",
        "filename": DATASET_FILENAME,
        "sha256": sha256_of(CURRENT_BYTES),
        "size_bytes": len(CURRENT_BYTES),
        "built_with_model_package": {"name": "policyengine-us", "version": "2.145.3"},
        "built_with_core_package": {"name": "policyengine-core", "version": "3.24.1"},
        "resolved_at": "2026-12-04T12:00:00Z",
        "selection": "current",
    }
    fields.update(changes)
    return builder.USComparisonBuild(**fields)


def test_preparing_checks_the_feed_and_crosswalk_and_downloads_the_build(
    builder, tmp_path: Path, monkeypatch
) -> None:
    record = _record(
        tmp_path, facts=b"facts", crosswalk=b"crosswalk", scf_education_debt=True
    )
    resolved: list[dict] = []
    downloaded = tmp_path / "downloaded.h5"

    def resolve(**options):
        resolved.append(options)
        return downloaded, _comparison_build(
            builder, selection="pinned", build=EARLIER_BUILD
        )

    monkeypatch.setattr(builder, "resolve_us_comparison_build", resolve)
    # The downloaded H5 predates the crosswalk provenance attributes.
    read_provenance: list[Path] = []

    def provenance(h5_path):
        read_provenance.append(Path(h5_path))
        return {}

    monkeypatch.setattr(builder, "_read_cd_vintage_support_provenance", provenance)
    monkeypatch.setattr(builder, "_missing_esi_premium_columns", lambda h5_path: ())
    certification = _certification(builder, tmp_path, reference_build=EARLIER_BUILD)

    prepared = builder._prepare_certification_comparison(record, certification)

    assert resolved == [
        {
            "candidate_build": CERTIFIED_BUILD,
            "candidate_sha256": sha256_of(CERTIFIED_BYTES),
            "build": EARLIER_BUILD,
        }
    ]
    assert read_provenance == [downloaded]
    assert prepared.dataset == downloaded
    assert prepared.ledger_facts == Path(record.ledger_facts_path)
    assert prepared.crosswalk == tmp_path / "crosswalk.csv"
    # The build's target-period options; the scoring tool takes no option for
    # the student loan targets, so --scf-education-debt has none here.
    assert (
        prepared.age_targets,
        prepared.allow_unaged_dollar_targets,
        prepared.maximum_microsim_batch_size,
    ) == (True, False, 2000)
    assert prepared.leave_out_employer_premium_target is False

    # --ledger-facts replaces the recorded path, held to the same digest.
    moved = tmp_path / "moved.jsonl"
    moved.write_bytes(b"facts")
    record.ledger_facts_path = str(tmp_path / "gone.jsonl")
    with pytest.raises(RuntimeError, match="has no facts file"):
        builder._prepare_certification_comparison(record, certification)
    named = _certification(builder, tmp_path, ledger_facts=moved)
    assert builder._prepare_certification_comparison(record, named).ledger_facts == (
        moved
    )
    moved.write_bytes(b"other facts")
    with pytest.raises(RuntimeError, match="not the .* the build was calibrated with"):
        builder._prepare_certification_comparison(record, named)
    record.ledger_facts_path = None
    with pytest.raises(RuntimeError, match="recorded no feed path; pass the feed"):
        builder._prepare_certification_comparison(record, certification)


def _crosswalk_provenance(builder, crosswalk_sha256: str) -> dict:
    """What a national build's H5 says of the crosswalk it was built with."""

    return {
        builder.CONGRESSIONAL_DISTRICT_VINTAGE_CROSSWALK_SHA256_ATTR: crosswalk_sha256,
        builder.CONGRESSIONAL_DISTRICT_VINTAGE_TARGET_ATTR: (
            builder.CURRENT_CONGRESSIONAL_DISTRICT_VINTAGE
        ),
        "household_congressional_district_geoid": {
            "exists": True,
            "positive_unique_count": 3,
        },
    }


def test_a_comparison_build_with_another_crosswalk_is_refused_before_scoring(
    builder, tmp_path: Path, monkeypatch
) -> None:
    """The scoring tool refuses an H5 whose crosswalk provenance differs from
    the registry's crosswalk; preparation reads the same attributes, so the
    refusal comes before the post-export checks rather than after them."""

    record = _record(tmp_path, facts=b"facts", crosswalk=b"crosswalk")
    downloaded = tmp_path / "downloaded.h5"
    monkeypatch.setattr(
        builder,
        "resolve_us_comparison_build",
        lambda **_options: (downloaded, _comparison_build(builder)),
    )
    monkeypatch.setattr(builder, "_missing_esi_premium_columns", lambda h5_path: ())
    certification = _certification(builder, tmp_path)
    monkeypatch.setattr(
        builder,
        "_read_cd_vintage_support_provenance",
        lambda h5_path: _crosswalk_provenance(builder, sha256_of(b"crosswalk")),
    )
    assert builder._prepare_certification_comparison(record, certification).dataset == (
        downloaded
    )

    monkeypatch.setattr(
        builder,
        "_read_cd_vintage_support_provenance",
        lambda h5_path: _crosswalk_provenance(builder, sha256_of(b"another crosswalk")),
    )
    with pytest.raises(ValueError, match="crosswalk provenance mismatch"):
        builder._prepare_certification_comparison(record, certification)


def _h5(path: Path, *, without: tuple[str, ...] = ()) -> Path:
    """A US H5's person and household tables: the columns that BEA's employer
    premium target reads, less ``without`` (microcosm#2345)."""

    person = [
        "person_id",
        US_ESI_EMPLOYER_PREMIUM_COLUMN,
        *(c for c in US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS if c != "state_fips"),
    ]
    with pd.HDFStore(path, mode="w") as store:
        store.put(
            "person", pd.DataFrame({c: [1.0] for c in person if c not in without})
        )
        store.put("household", pd.DataFrame({"household_id": [1.0], "state_fips": 6.0}))
    return path


_STAGE_COLUMNS = (
    US_ESI_EMPLOYER_PREMIUM_COLUMN,
    *(c for c in US_ESI_PREMIUMS_REQUIRED_SOURCE_COLUMNS if c != "state_fips"),
)


@pytest.mark.parametrize(
    ("without", "left_out"),
    [
        # The current national build holds the stage's columns.
        ((), False),
        # It is from before the stage, as populace-us-2024-spm-20260915 is.
        (_STAGE_COLUMNS, True),
        # One missing column is enough: the target can't be measured.
        (("NOW_OWNGRP",), True),
    ],
)
def test_a_comparison_build_without_the_premium_columns_leaves_the_target_out(
    builder, tmp_path: Path, monkeypatch, without, left_out
) -> None:
    """microcosm#2345: preparation decides it from both files' column names,
    before anything is scored, and the scoring command carries the decision."""

    record = _record(tmp_path, facts=b"facts", crosswalk=b"crosswalk")
    _h5(record.artifact_root / DATASET_FILENAME)
    downloaded = _h5(tmp_path / "downloaded.h5", without=without)
    monkeypatch.setattr(
        builder,
        "resolve_us_comparison_build",
        lambda **_options: (downloaded, _comparison_build(builder)),
    )
    monkeypatch.setattr(
        builder, "_read_cd_vintage_support_provenance", lambda h5_path: {}
    )

    prepared = builder._prepare_certification_comparison(
        record, _certification(builder, tmp_path)
    )

    assert prepared.leave_out_employer_premium_target is left_out
    command = builder._head_to_head_command(
        record, prepared, out_prefix=tmp_path / "scorecard"
    )
    assert command.count("--leave-out-employer-premium-target") == int(left_out)


def test_a_new_build_without_the_premium_columns_is_refused_before_scoring(
    builder, tmp_path: Path, monkeypatch
) -> None:
    """Only the build compared with may be from before the stage."""

    record = _record(tmp_path, facts=b"facts", crosswalk=b"crosswalk")
    _h5(record.artifact_root / DATASET_FILENAME, without=_STAGE_COLUMNS)

    def resolve(**_options):
        pytest.fail("the comparison build was downloaded for a refused build")

    monkeypatch.setattr(builder, "resolve_us_comparison_build", resolve)
    with pytest.raises(
        RuntimeError, match=f"its H5 lacks {US_ESI_EMPLOYER_PREMIUM_COLUMN}, NOW_OWNGRP"
    ):
        builder._prepare_certification_comparison(
            record, _certification(builder, tmp_path)
        )
    # So is one that holds them, and calibrated without the target.
    _h5(record.artifact_root / DATASET_FILENAME)
    (record.build_dir / "esi_premiums.json").write_text(
        json.dumps(
            {"calibration_target": {"left_out": ["bea_total"], "reason": "no factor"}}
        )
    )
    with pytest.raises(RuntimeError, match="employer premium total .*: no factor"):
        builder._prepare_certification_comparison(
            record, _certification(builder, tmp_path)
        )


def test_a_file_whose_layout_hides_its_columns_is_read_through_pandas(
    builder, tmp_path: Path
) -> None:
    path = _h5(tmp_path / "hidden.h5", without=("NOW_OWNGRP",))
    with pd.HDFStore(path, mode="a") as store:
        store.put("another_object", pd.Series([1.0]))
    with pytest.raises(builder.StoredTableLayoutError):
        builder.h5_stored_tables(path)
    assert builder._missing_esi_premium_columns(path) == ("NOW_OWNGRP",)
    # A flat file has no person or household table.
    flat = tmp_path / "flat.h5"
    with pd.HDFStore(flat, mode="w") as store:
        store.put("employment_income", pd.Series([1.0]))
    assert builder._missing_esi_premium_columns(flat) == (
        *_STAGE_COLUMNS,
        "state_fips",
    )


def test_certification_records_the_target_that_neither_build_was_scored_on(
    builder, tmp_path: Path, monkeypatch
) -> None:
    record = _record(tmp_path, facts=b"facts", crosswalk=b"crosswalk")
    certification = _certification(builder, tmp_path)
    comparison = _prepared(builder, tmp_path, record)
    comparison.leave_out_employer_premium_target = True
    left_out = [{"name": "bea_total", "period": 2024, "reason": "no column"}]
    commands, child = _child_scoring(
        builder,
        monkeypatch,
        _matching_scorecard(
            leave_out_employer_premium_target=True, left_out_targets=left_out
        ),
    )

    def score():
        return builder._score_against_comparison_build(
            record,
            comparison,
            certification=certification,
            post_export_pooling=None,
            telemetry=None,
        )

    assert score()["summary"]["left_out_targets"] == left_out
    assert "--leave-out-employer-premium-target" in commands[0]
    # A scorecard that scored the target is not the one certification asked for.
    comparison.leave_out_employer_premium_target = False
    child["scorecard"] = _matching_scorecard(leave_out_employer_premium_target=True)
    with pytest.raises(RuntimeError, match="scored other inputs than certification"):
        score()


def test_the_comparison_runs_on_certifications_pool_settings(builder) -> None:
    pooling = SimpleNamespace(
        settings=WorkerPoolSettings(
            workers=5, memory_cap_bytes=8 * 2**30, max_units_per_worker=40
        )
    )
    assert builder._comparison_worker_options(pooling) == {
        "workers": 5,
        "worker_max_slices": 40,
        "worker_memory_cap_bytes": 8 * 2**30,
    }


def _child_scoring(builder, monkeypatch, scorecard_payload: dict):
    """``subprocess.run`` as certification runs the scoring tool's command:
    the child writes ``child["scorecard"]`` under ``--out-prefix`` and exits
    with ``child["returncode"]``. Returns the commands run and ``child``,
    which a test may change between runs."""

    commands: list[list[str]] = []
    child = {"scorecard": scorecard_payload, "returncode": 0}

    def run(command, **options):
        commands.append(list(command))
        out_prefix = Path(command[command.index("--out-prefix") + 1])
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        out_prefix.with_suffix(".json").write_text(json.dumps(child["scorecard"]))
        out_prefix.with_suffix(".md").write_text("# scorecard\n")
        return SimpleNamespace(returncode=child["returncode"])

    monkeypatch.setattr(builder.subprocess, "run", run)
    return commands, child


def _scoring_command(builder, tmp_path: Path, record) -> list[str]:
    """The scoring tool's command for the fixture's comparison, in one process."""

    return [
        builder.sys.executable,
        str(
            Path(builder.__file__).resolve().parent / "score_us_release_head_to_head.py"
        ),
        "--incumbent",
        str(tmp_path / "downloaded.h5"),
        "--candidate",
        str(record.artifact_root / DATASET_FILENAME),
        "--ledger-facts",
        record.ledger_facts_path,
        "--congressional-district-vintage-crosswalk",
        str(tmp_path / "crosswalk.csv"),
        "--age-targets",
        "--no-allow-unaged-dollar-targets",
        "--maximum-microsim-batch-size",
        "2000",
        "--out-prefix",
        str(
            record.release_root
            / "certification_comparison"
            / "us_certification_comparison"
        ),
    ]


def _prepared(builder, tmp_path: Path, record):
    return builder._PreparedComparison(
        build=_comparison_build(builder),
        dataset=tmp_path / "downloaded.h5",
        ledger_facts=Path(record.ledger_facts_path),
        crosswalk=tmp_path / "crosswalk.csv",
        age_targets=True,
        allow_unaged_dollar_targets=False,
        maximum_microsim_batch_size=2000,
    )


_POOLING = SimpleNamespace(
    settings=WorkerPoolSettings(
        workers=3, memory_cap_bytes=6 * 2**30, max_units_per_worker=10
    )
)


def _matching_scorecard(**changes) -> dict:
    """A scorecard of exactly what the fixture certification checked."""

    return scorecard(
        candidate=sha256_of(CERTIFIED_BYTES),
        incumbent=sha256_of(CURRENT_BYTES),
        ledger_facts=sha256_of(b"facts"),
        crosswalk=sha256_of(b"crosswalk"),
        **changes,
    )


#: The build's export drift table, as its input_mass_parity.json keeps it
#: (microcosm#2088): ratios and classes only.
_DRIFT_TABLE = [
    {"column": "employment_income", "class": "in_band", "drift": 0.01},
    {"column": "rental_income", "class": "out_of_band", "drift": 1.26},
]


def _export_evidence(builder, record) -> dict:
    """Write the build's export input-mass evidence; return what certification
    records of it."""
    label = f"{builder.US_NATIONAL_RELEASE_ID}@{CURRENT_BUILD}"
    (record.build_dir / "input_mass_parity.json").write_text(
        json.dumps(
            {
                "export_vs_base_frame": {
                    "passed": False,
                    "failures": ["rental_income: drift 1.26"],
                    "details": {"reference_label": label, "drift_table": _DRIFT_TABLE},
                }
            }
        )
    )
    return {
        "evaluated": True,
        "no_threshold_applied": True,
        "reference": label,
        "reference_is_comparison_build": True,
        "drift_table": _DRIFT_TABLE,
    }


def test_the_scorecard_is_kept_reused_and_named_in_the_certification_record(
    builder, tmp_path: Path, monkeypatch
) -> None:
    record = _record(tmp_path, facts=b"facts", crosswalk=b"crosswalk")
    input_mass = _export_evidence(builder, record)
    certification = _certification(builder, tmp_path)
    comparison = _prepared(builder, tmp_path, record)
    commands, child = _child_scoring(builder, monkeypatch, _matching_scorecard())
    pooling = _POOLING
    stages: list[str] = []
    telemetry = SimpleNamespace(stage=lambda name, **details: stages.append(name))

    def score():
        return builder._score_against_comparison_build(
            record,
            comparison,
            certification=certification,
            post_export_pooling=pooling,
            telemetry=telemetry,
        )

    block = score()

    assert stages == ["comparison"]
    # The scoring tool's own command, in a process of its own, so its 20 GiB
    # check reads that process's peak, not certification's, on
    # certification's pool settings.
    assert commands == [
        _scoring_command(builder, tmp_path, record)
        + [
            "--workers",
            "3",
            "--worker-max-slices",
            "10",
            "--worker-memory-cap-bytes",
            str(6 * 2**30),
            # The post-export batch directory, which certification clears of
            # a killed attempt's files before it places the build.
            "--slice-batch-parent",
            str(record.release_root / "post_export_batches"),
        ]
    ]
    kept = (
        record.release_root
        / "certification_comparison"
        / "us_certification_comparison.json"
    )
    copied = certification.release_dir / "us_certification_comparison.json"
    assert copied.read_bytes() == kept.read_bytes()
    assert block == {
        "comparison_build": _comparison_build(builder).record(),
        "scorecard": {
            "path": "us_certification_comparison.json",
            "sha256": hashlib.sha256(copied.read_bytes()).hexdigest(),
        },
        # The build's export drift against the comparison build rides beside
        # the scorecard's summary, with no threshold (microcosm#2088).
        "summary": {**SCORECARD_SUMMARY, "input_mass": input_mass},
    }
    # The certification record names the build compared with and the
    # scorecard in the release folder (tracker task 7b · 6).
    certification.comparison = block
    recorded = certification.release_certification(
        SimpleNamespace(commit=record.commit, file_sha256="9" * 64),
        dataset_path=record.artifact_root / DATASET_FILENAME,
        dataset_sha256=sha256_of(CERTIFIED_BYTES),
    )
    assert recorded["comparison"] == {
        "reference": _comparison_build(builder).record(),
        "report": {
            "filename": "us_certification_comparison.json",
            "sha256": hashlib.sha256(copied.read_bytes()).hexdigest(),
        },
    }
    # Its US part keeps the losses and counts of the scorecard, and the
    # build's export drift table.
    assert recorded["us"].get("comparison_summary") == block["summary"]
    # The release directory's copy is cleared on a rerun; the kept one is not.
    assert "us_certification_comparison.json" in builder.US_CERTIFICATION_OUTPUT_FILES

    # A rerun at the same commit reuses the kept scorecard.
    copied.unlink()
    assert score() == block
    assert len(commands) == 1
    # At another commit it is scored again.
    certification.commit = "e" * 40
    child["scorecard"] = _matching_scorecard(microcosm_commit="e" * 40)
    score()
    assert len(commands) == 2


def test_a_scorecard_of_other_inputs_stops_certification(
    builder, tmp_path: Path, monkeypatch
) -> None:
    """The scorecard must name what certification checked, or the kept file
    could never be reused and the manifests would bind another comparison."""

    record = _record(tmp_path, facts=b"facts", crosswalk=b"crosswalk")
    certification = _certification(builder, tmp_path)
    commands, _ = _child_scoring(builder, monkeypatch, scorecard())

    with pytest.raises(RuntimeError, match="scored other inputs than certification"):
        builder._score_against_comparison_build(
            record,
            _prepared(builder, tmp_path, record),
            certification=certification,
            post_export_pooling=_POOLING,
            telemetry=None,
        )
    assert len(commands) == 1
    assert not (certification.release_dir / "us_certification_comparison.json").exists()


def test_serial_certification_scores_in_a_child_process_of_its_own(
    builder, tmp_path: Path, monkeypatch
) -> None:
    """With MICROCOSM_POST_EXPORT_WORKERS=serial every post-export pass ran in
    the certifying process, whose lifetime peak the scoring tool's 20 GiB
    check reads; the scoring tool's own command, in a new process, reads
    only its own."""

    record = _record(tmp_path, facts=b"facts", crosswalk=b"crosswalk")
    certification = _certification(builder, tmp_path)
    comparison = _prepared(builder, tmp_path, record)
    commands, child = _child_scoring(builder, monkeypatch, _matching_scorecard())

    def score():
        return builder._score_against_comparison_build(
            record,
            comparison,
            certification=certification,
            post_export_pooling=None,
            telemetry=None,
        )

    block = score()

    kept = record.release_root / "certification_comparison"
    assert commands == [_scoring_command(builder, tmp_path, record)]
    copied = certification.release_dir / "us_certification_comparison.json"
    assert (
        copied.read_bytes() == (kept / "us_certification_comparison.json").read_bytes()
    )
    # A build that kept no export drift table is recorded as not evaluated:
    # the table never stops certification.
    summary = dict(block["summary"])
    assert summary.pop("input_mass")["evaluated"] is False
    assert summary == SCORECARD_SUMMARY

    # A child that scored other inputs, or failed, stops certification.
    copied.unlink()
    (kept / "us_certification_comparison.json").unlink()
    child["scorecard"] = scorecard()
    with pytest.raises(RuntimeError, match="scored other inputs than certification"):
        score()
    child.update(scorecard=_matching_scorecard(), returncode=1)
    with pytest.raises(RuntimeError, match="exited with code 1"):
        score()
    assert not copied.exists()


def test_the_release_manifest_declares_the_scorecard(builder) -> None:
    """The release manifest lists it among its artifacts; the build manifest,
    which has no artifact list, names it in its certification block."""

    source = inspect.getsource(builder._build_manifests)
    assert '"us_certification_comparison": _artifact_entry(' in source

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

import pytest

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
    """Schema 4: the two target options among the settings, and the feed's path."""

    assert builder.US_BUILD_RECORD_SCHEMA_VERSION == 4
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
    certification = _certification(builder, tmp_path, reference_build=EARLIER_BUILD)

    prepared = builder._prepare_certification_comparison(record, certification)

    assert resolved == [
        {
            "candidate_build": CERTIFIED_BUILD,
            "candidate_sha256": sha256_of(CERTIFIED_BYTES),
            "build": EARLIER_BUILD,
        }
    ]
    assert prepared.dataset == downloaded
    assert prepared.ledger_facts == Path(record.ledger_facts_path)
    assert prepared.crosswalk == tmp_path / "crosswalk.csv"
    # The build's target-period options; the scoring tool takes no option
    # that adds or removes targets, so --scf-education-debt has none here.
    assert prepared.settings == {
        "age_targets": True,
        "allow_unaged_dollar_targets": False,
        "maximum_microsim_batch_size": 2000,
    }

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


def test_the_comparison_runs_on_certifications_pool_settings(builder) -> None:
    assert builder._comparison_worker_options(None) == {"workers": 1}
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


class _FakeScorer:
    """``tools/score_us_release_head_to_head.py`` as certification calls it."""

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.calls: list[dict] = []

    def score_head_to_head(self, **options) -> dict:
        self.calls.append(options)
        return self.payload

    def write_scorecard(self, payload, out_prefix: Path):
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        json_path = out_prefix.with_suffix(".json")
        json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        markdown_path = out_prefix.with_suffix(".md")
        markdown_path.write_text("# scorecard\n")
        return json_path, markdown_path


def _prepared(builder, tmp_path: Path, record):
    return builder._PreparedComparison(
        build=_comparison_build(builder),
        dataset=tmp_path / "downloaded.h5",
        ledger_facts=Path(record.ledger_facts_path),
        crosswalk=tmp_path / "crosswalk.csv",
        settings={
            "age_targets": True,
            "allow_unaged_dollar_targets": False,
            "maximum_microsim_batch_size": 2000,
        },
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


def test_the_scorecard_is_kept_reused_and_recorded_in_both_manifests(
    builder, tmp_path: Path, monkeypatch
) -> None:
    record = _record(tmp_path, facts=b"facts", crosswalk=b"crosswalk")
    certification = _certification(builder, tmp_path)
    comparison = _prepared(builder, tmp_path, record)
    scorer = _FakeScorer(_matching_scorecard())
    monkeypatch.setattr(builder, "_head_to_head_scorer", lambda: scorer)
    pooling = SimpleNamespace(
        settings=WorkerPoolSettings(
            workers=3, memory_cap_bytes=6 * 2**30, max_units_per_worker=10
        )
    )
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
    assert scorer.calls == [
        {
            "incumbent": tmp_path / "downloaded.h5",
            "candidate": record.artifact_root / DATASET_FILENAME,
            "ledger_facts": Path(record.ledger_facts_path),
            "age_targets": True,
            "allow_unaged_dollar_targets": False,
            "congressional_district_vintage_crosswalk": tmp_path / "crosswalk.csv",
            "maximum_microsim_batch_size": 2000,
            "workers": 3,
            "worker_max_slices": 10,
            "worker_memory_cap_bytes": 6 * 2**30,
        }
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
        "summary": SCORECARD_SUMMARY,
    }
    # The certification block both manifests carry records it.
    certification.comparison = block
    assert certification.manifest_block(record)["comparison"] == block
    # The release directory's copy is cleared on a rerun; the kept one is not.
    assert "us_certification_comparison.json" in builder.US_CERTIFICATION_OUTPUT_FILES

    # A rerun at the same commit reuses the kept scorecard.
    copied.unlink()
    assert score() == block
    assert len(scorer.calls) == 1
    # At another commit it is scored again.
    certification.commit = "e" * 40
    scorer.payload = _matching_scorecard(microcosm_commit="e" * 40)
    score()
    assert len(scorer.calls) == 2


def test_a_scorecard_of_other_inputs_stops_certification(
    builder, tmp_path: Path, monkeypatch
) -> None:
    """The scorecard must name what certification checked, or the kept file
    could never be reused and the manifests would bind another comparison."""

    record = _record(tmp_path, facts=b"facts", crosswalk=b"crosswalk")
    certification = _certification(builder, tmp_path)
    scorer = _FakeScorer(scorecard())
    monkeypatch.setattr(builder, "_head_to_head_scorer", lambda: scorer)

    with pytest.raises(RuntimeError, match="scored other inputs than certification"):
        builder._score_against_comparison_build(
            record,
            _prepared(builder, tmp_path, record),
            certification=certification,
            post_export_pooling=None,
            telemetry=None,
        )
    assert scorer.calls[0]["workers"] == 1
    assert not (certification.release_dir / "us_certification_comparison.json").exists()


def test_both_manifests_declare_the_scorecard(builder) -> None:
    source = inspect.getsource(builder._build_manifests)
    assert '"us_certification_comparison": _artifact_entry(' in source

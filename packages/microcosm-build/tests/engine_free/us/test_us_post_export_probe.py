"""The post-export probe end to end on a fake engine (``tools/probe_us_post_export.py``).

The sampler writes a stratified subsample of a nested synthetic export; the
probe runs every stage on it through the release tool's own functions, with
the post-export scoring tests' fake engine returning float32, uprated weights
as policyengine-core does. Invariants:

- every stage completes, the scorer cuts at least three batches, and each
  stage's artifact is written under the release tool's file name;
- every smoke probe decomposes: the per-household effects, summed with the
  engine's own row weights, reproduce the gate's effect, and the mapping
  recovers the uprating factor (1 for 2024, the population ratio for 2026);
- a census probe (no receipt) of the source export scores exactly what the
  gate scores on one whole-frame engine (differential), and all its smoke
  verdicts are authoritative;
- against that census as the reference release, the subsample's baseline
  plans and reform passes equal the reference's, its effects carry z-scores,
  and a stored column the engine does not define fails the stored-input gate
  authoritatively;
- the target surface resolves from the reference release manifest;
- the report names the commit the probe was loaded from, not the worktree's
  HEAD when the report is written.
"""

# ruff: noqa: F403, F405
from __future__ import annotations

import hashlib
import inspect
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from test_support.microcosm_build.us_post_export_probe import *


@pytest.fixture
def chain(sampler, tmp_path):
    """A 48-household export and its p = 0.5 subsample."""
    frame = synthetic_export_frame(48, seed=5, rare_households=(3, 30))
    path, receipt = sample_synthetic(
        sampler,
        tmp_path,
        frame,
        fraction=0.5,
        seed=1,
        probes=fixture_engine_probes(),
    )
    return frame, path, receipt, tmp_path / "export" / "populace_us_2024.h5"


def test_probe_runs_every_stage_on_a_subsample(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    frame, path, receipt, source = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    report, log = run_fixture_probe(
        probe_tool, builder, path, tmp_path / "probe", receipt=receipt
    )
    errors = {
        name: record.get("traceback")
        for name, record in report["stages"].items()
        if record["status"] != "completed"
    }
    assert not errors, errors
    assert report["stages"]["design"]["n_batches"] >= probe_tool.MINIMUM_BATCHES
    assert report["stages"]["design"]["verified_against_receipt"]
    assert report["stages"]["open_scorer"]["n_batches"] >= probe_tool.MINIMUM_BATCHES
    assert report["source_export"] == str(source.resolve())
    for filename in (
        "probe_report.json",
        "passes.jsonl",
        "reform_coverage_smoke.json",
        "reform_validation.json",
        "demographics.json",
        "us_source_coverage.json",
        "us_take_up_participation.json",
        "us_take_up_participation.source.json",
        "qrf_tail_concentration.json",
    ):
        assert (tmp_path / "probe" / filename).exists(), filename
    passes = [
        json.loads(line)
        for line in (tmp_path / "probe" / "passes.jsonl").read_text().splitlines()
    ]
    # As in certification, every engine stage's baseline plan is registered,
    # with the two held-out reports' (which the probe does not report): one
    # merged pass, run when the smoke opens, serves them all, so demographics
    # runs no pass of its own.
    assert report["stages"]["open_scorer"]["registered_consumers"] == [
        "reform_coverage_smoke",
        "reform_validation",
        "demographics",
        "ssi_social_security_holdout",
        "medicare_irmaa_holdout",
        "snap_caseload_composition_holdout",
    ]
    assert {row["stage"] for row in passes} == {
        "reform_coverage_smoke",
        "reform_validation",
    }
    assert [(row["stage"], row["label"]) for row in passes if not row["reform"]] == [
        ("reform_coverage_smoke", "merged baseline plan")
    ]
    assert all(row["batches"] >= probe_tool.MINIMUM_BATCHES for row in passes)

    smoke = {
        row["probe"]: row for row in report["stages"]["reform_coverage_smoke"]["probes"]
    }
    assert set(smoke) == {"rare_keogh", "common_wages", "snap_take_up_2026"}
    for row in smoke.values():
        assert row["decomposition"] == "decomposed", row
        assert row["standard_error"] is not None and math.isfinite(
            row["standard_error"]
        )
        assert row["drawn_effect_households"] > 0
    assert smoke["common_wages"]["engine_weight_scale"] == pytest.approx(1.0, rel=1e-6)
    assert smoke["snap_take_up_2026"]["engine_weight_scale"] == pytest.approx(
        FAKE_UPRATING[2026], rel=1e-6
    )
    assert smoke["snap_take_up_2026"]["measure_entity"] == "spm_unit"
    # The fake engine's SNAP effect is the same for every household (one SPM
    # unit each), so the effect has no variance at all: exactly 0, on no
    # effective household, and no authority. Dividing the engine-weighted
    # effect by the design weight would leave float32 rounding of the
    # uprated weights behind as a spurious variance spread over every
    # household (the review's finding on the first version).
    snap = smoke["snap_take_up_2026"]
    assert snap["standard_error"] == 0.0
    assert snap["effective_variance_households"] == 0.0
    assert snap["authority"] == "informational"
    assert smoke["rare_keogh"]["take_all"] is True
    assert smoke["common_wages"]["take_all"] is False

    checks = verdicts_by_check(report)
    stored = checks[
        (
            "stored_inputs",
            "stored-input gate (#1031): stored columns the installed engine "
            "does not define",
        )
    ]
    assert (stored["verdict"], stored["authority"]) == ("pass", "authoritative")
    premise = checks[("stored_inputs", "written-H5 stored-input premise (#1031)")]
    assert (premise["verdict"], premise["authority"]) == ("not_run", "informational")
    qrf = checks[("qrf_tail_concentration", "QRF tail gate and register (subsample)")]
    assert qrf["authority"] == "informational"
    assert (
        checks[
            ("qrf_tail_concentration", "QRF tail gate and register (source export)")
        ]["authority"]
        == "authoritative"
    )
    assert report["stages"]["reform_validation"]["in_sample_rows"].startswith(
        "simulated on the subsample"
    )
    assert [step["step"] for step in report["not_reproduced"]][0].startswith(
        "written-H5 stored-input premise"
    )
    assert report["target_surface"]["source"].startswith("default")
    assert report["summary"]["stage_status"]["reform_coverage_smoke"] == "completed"


def test_a_census_probe_matches_one_whole_frame_engine(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """Differential: scored without a receipt (a census of the source export),
    the probe's batched smoke equals the gate on one whole-frame engine, and
    every smoke verdict is authoritative."""
    frame, _, _, source = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        source,
        tmp_path / "census",
        census=True,
        stages=("reform_coverage_smoke",),
    )
    assert report["stages"]["reform_coverage_smoke"]["status"] == "completed"
    engine_cls = float32_engine(_EngineLog())
    whole = builder.us_reform_coverage_smoke_gate(
        simulate=lambda reform: engine_cls(dataset=frame, reform=reform),
        probes=fixture_engine_probes(),
        period=builder.PERIOD,
    )
    for row in report["stages"]["reform_coverage_smoke"]["probes"]:
        expected = whole.details["results"][row["probe"]]
        assert row["effect"] == pytest.approx(expected["effect"], rel=1e-12)
        assert row["standard_error"] == 0.0
        assert row["authority"] == "authoritative"


def test_a_reference_release_checks_plans_and_compares_effects(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """With the census run as the reference release: the subsample's plans
    and reform passes equal the reference's, every probe gets a z-score
    against the full-scale effect, and the release manifest's target surface
    is used. A column the engine does not define fails the stored-input gate
    authoritatively."""
    frame, path, receipt, source = chain
    monkeypatch.setattr(
        builder,
        "installed_us_engine",
        lambda: fixture_engine(frame, missing=("keogh_distributions",)),
    )
    diagnostics = {"targets": []}
    census, _ = run_fixture_probe(
        probe_tool,
        builder,
        source,
        tmp_path / "census",
        census=True,
        calibration_diagnostics=diagnostics,
        stages=("reform_coverage_smoke", "reform_validation", "demographics"),
    )
    reference_dir = tmp_path / "release"
    reference_dir.mkdir()
    (reference_dir / "reform_coverage_smoke.json").write_text(
        (tmp_path / "census" / "reform_coverage_smoke.json").read_text()
    )
    (reference_dir / "build_manifest.json").write_text(
        json.dumps({"post_export_scoring": census["post_export_scoring"]})
    )
    (reference_dir / "release_manifest.json").write_text(
        json.dumps(
            {
                "build": {
                    "target_surface_selection": {
                        "mode": "national_state",
                        "dropped_congressional_district_targets": 27_148,
                    }
                }
            }
        )
    )
    (reference_dir / "calibration_diagnostics.json").write_text(json.dumps(diagnostics))
    paths = probe_tool.reference_paths(reference_dir)
    surface = probe_tool.resolve_target_surface(
        None, None, json.loads(paths["release_manifest"].read_text())
    )
    assert surface["mode"] == "national_state"
    assert surface["dropped_congressional_district_targets"] == 27_148
    assert paths["validation"] is None and paths["qrf_tail"] is None
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        reference_smoke=json.loads(paths["smoke"].read_text()),
        reference_build_manifest=json.loads(paths["build_manifest"].read_text()),
        calibration_diagnostics=json.loads(
            paths["calibration_diagnostics"].read_text()
        ),
        target_surface=surface["mode"],
        target_surface_source=surface["source"],
        dropped_congressional_district_targets=surface[
            "dropped_congressional_district_targets"
        ],
    )
    checks = verdicts_by_check(report)
    plans = checks[
        (
            "post_export_scoring",
            "baseline plans and reform passes match the reference release's "
            "build manifest",
        )
    ]
    assert (plans["verdict"], plans["authority"]) == ("pass", "authoritative"), plans
    assert report["reference_plan_comparison"]["consumers"] == [
        "demographics",
        "reform_coverage_smoke",
        "reform_validation",
    ]
    for row in report["stages"]["reform_coverage_smoke"]["probes"]:
        reference = row["reference"]
        assert reference["same_definition"] is True
        if row["standard_error"]:
            assert reference["z"] is not None and math.isfinite(reference["z"])
        else:
            # The fake SNAP effect is the same for every household, so the
            # ratio estimator reproduces the census total exactly (each
            # stratum's weight total is conserved) and there is no variance
            # to scale a difference by.
            assert row["probe"] == "snap_take_up_2026"
            assert reference["z"] is None
            assert abs(reference["relative_difference"]) < 1e-6
    stored = checks[
        (
            "stored_inputs",
            "stored-input gate (#1031): stored columns the installed engine "
            "does not define",
        )
    ]
    assert (stored["verdict"], stored["authority"]) == ("fail", "authoritative")
    assert "keogh_distributions" in stored["reason"]
    assert stored in report["summary"]["authoritative_failures"]
    assert report["target_surface"]["mode"] == "national_state"
    coverage = json.loads((tmp_path / "probe" / "us_source_coverage.json").read_text())
    assert coverage["gate"]["passed"]


def test_probe_report_rss_falls_back_without_psutil(probe_tool, monkeypatch) -> None:
    """psutil comes only with policyengine-core; without it the stage clock
    reports the process's lifetime peak instead of failing."""
    import builtins

    real_import = builtins.__import__

    def refuse_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError("no psutil")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse_psutil)
    sampler = probe_tool.RssSampler()
    assert sampler.source.startswith("ru_maxrss")
    assert sampler.peak() >= sampler.reset() > 0


def test_an_engine_failure_is_an_authoritative_error_and_later_stages_run(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """A stage that raises is a finding, not the end of the probe: the
    failure does not depend on the sample, so it is authoritative, and the
    stages after it still run."""
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        fail_on="snap",
        stages=("reform_coverage_smoke", "demographics", "source_coverage"),
    )
    assert report["stages"]["reform_coverage_smoke"]["status"] == "error"
    assert (
        "fixture engine refuses snap"
        in report["stages"]["reform_coverage_smoke"]["error"]
    )
    assert report["stages"]["demographics"]["status"] == "completed"
    assert report["stages"]["source_coverage"]["status"] == "completed"
    errors = [
        row
        for row in report["summary"]["authoritative_failures"]
        if row["stage"] == "reform_coverage_smoke"
    ]
    assert len(errors) == 1 and errors[0]["verdict"] == "error"


def test_a_receipt_that_does_not_match_the_subsample_fails_visibly(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """A receipt whose strata disagree with the subsample is an authoritative
    failure, and no smoke probe reports a standard error from that design."""
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    tampered = json.loads(json.dumps(receipt))
    label = sorted(tampered["strata"])[0]
    tampered["strata"][label]["drawn_noncertainty_households"] += 1
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=tampered,
        stages=("reform_coverage_smoke",),
    )
    checks = verdicts_by_check(report)
    design = checks[
        (
            "design",
            "the sample design rebuilt from the subsample verifies against its receipt",
        )
    ]
    assert (design["verdict"], design["authority"]) == ("fail", "authoritative")
    assert label in design["reason"]
    for row in report["stages"]["reform_coverage_smoke"]["probes"]:
        assert row["standard_error"] is None
        assert row["authority"] == "informational"


def test_a_source_export_with_other_bytes_settles_nothing(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    frame, path, receipt, source = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    other = tmp_path / "other.h5"
    write_table_h5(synthetic_export_frame(10, seed=99), other)
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        source_export=other,
        stages=("take_up_participation",),
    )
    check = verdicts_by_check(report)[
        ("design", "the source export is the receipt's source")
    ]
    assert (check["verdict"], check["authority"]) == ("fail", "authoritative")
    assert "source" not in report["stages"]["take_up_participation"]


def test_a_subsample_without_its_receipt_is_refused(
    probe_tool, builder, fake_reforms, chain, tmp_path
) -> None:
    """Scored without a receipt, a subsample would pass for the full export
    and every scale-dependent verdict would be labelled authoritative."""
    _, path, _, _ = chain
    with pytest.raises(ValueError, match="No sample receipt"):
        run_fixture_probe(probe_tool, builder, path, tmp_path / "probe")


def test_a_full_fraction_subsample_is_a_census(
    sampler, probe_tool, builder, fake_reforms, tmp_path, monkeypatch
) -> None:
    """Every stratum taken whole (fraction 1) is a census by design: its
    smoke verdicts are authoritative without a variance."""
    frame = synthetic_export_frame(30, seed=8)
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    path, receipt = sample_synthetic(
        sampler, tmp_path, frame, fraction=1.0, seed=0, probes=fixture_engine_probes()
    )
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        stages=("reform_coverage_smoke",),
    )
    assert report["stages"]["design"]["census"] is True
    rows = report["stages"]["reform_coverage_smoke"]["probes"]
    assert rows and all(row["authority"] == "authoritative" for row in rows)


def test_an_unreceipted_stratum_is_reported_not_fatal(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """A household whose rebuilt stratum label the receipt does not know
    fails the design check visibly; the probe still runs its stages."""
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    tampered = json.loads(json.dumps(receipt))
    label = sorted(tampered["strata"])[0]
    tampered["strata"][label + "|renamed"] = tampered["strata"].pop(label)
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=tampered,
        stages=("reform_coverage_smoke", "demographics"),
    )
    assert report["stages"]["load"]["status"] == "completed"
    assert report["stages"]["design"]["status"] == "completed"
    assert report["stages"]["demographics"]["status"] == "completed"
    design = verdicts_by_check(report)[
        (
            "design",
            "the sample design rebuilt from the subsample verifies against its receipt",
        )
    ]
    assert design["verdict"] == "fail"
    assert "unreceipted strata" in design["reason"]
    assert design in report["summary"]["probe_failures"]
    assert design not in report["summary"]["authoritative_failures"]
    for row in report["stages"]["reform_coverage_smoke"]["probes"]:
        assert row["standard_error"] is None


def test_an_analysis_error_keeps_every_gate_verdict(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """A failure in the probe's own decomposition is not a release failure:
    every probe keeps the gate's pass/fail, without a standard error."""
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))

    def broken(*args, **kwargs):
        raise RuntimeError("decomposition exploded")

    monkeypatch.setattr(probe_tool, "household_effects", broken)
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        stages=("reform_coverage_smoke",),
    )
    assert report["stages"]["reform_coverage_smoke"]["status"] == "completed"
    rows = report["stages"]["reform_coverage_smoke"]["probes"]
    assert len(rows) == len(fixture_engine_probes())
    for row in rows:
        assert "decomposition exploded" in row["decomposition"]
        assert row["standard_error"] is None
        assert row["authority"] == "informational"
    smoke_checks = [
        v for v in report["verdicts"] if v["stage"] == "reform_coverage_smoke"
    ]
    assert len(smoke_checks) == len(rows)
    assert not report["summary"]["authoritative_failures"]


def test_an_older_reference_manifest_is_compared_not_fatal(probe_tool) -> None:
    record = {
        "baseline_plan": {"keys": [["income_tax", 2024, None]], "period_order": [2024]},
        "baseline_passes": 1,
        "reform_passes": 3,
        "reform_systems": 3,
    }
    problems = probe_tool.compare_post_export_plans(
        {"reform_coverage_smoke": record, "demographics": record},
        {
            "post_export_scoring": {
                "consumers": {
                    "reform_coverage_smoke": {
                        "baseline_plan": record["baseline_plan"],
                        "reform_passes": 3,
                    }
                }
            }
        },
    )
    assert problems == [
        "reform_coverage_smoke: the reference recorded no reform_systems",
        "demographics: the reference release recorded no plan",
    ]


def test_the_target_surface_resolves_from_a_build_folder_release_manifest(
    probe_tool,
) -> None:
    """A reference release's manifest in the build-folder layout names its
    release and build as strings and records the build's details, the target
    surface selection among them, at its top level (microcosm#1570); a
    tagged manifest records them in its build object."""
    selection = {
        "mode": "national_state",
        "dropped_congressional_district_targets": 27_148,
    }
    identity = {
        "release": "microcosm-us-2024-national",
        "build": "populace-us-2024-fixture",
    }
    for manifest, field in (
        ({**identity, "target_surface_selection": selection}, ""),
        ({"build": {"target_surface_selection": selection}}, "build."),
    ):
        surface = probe_tool.resolve_target_surface(None, None, manifest)
        assert surface == {
            "mode": "national_state",
            "dropped_congressional_district_targets": 27_148,
            "source": (
                f"reference release_manifest.json {field}target_surface_selection"
            ),
        }

    assert probe_tool.resolve_target_surface(None, None, identity)["mode"] == "full"


def test_the_target_surface_resolves_from_an_uncertified_builds_record(
    probe_tool, tmp_path
) -> None:
    """A build not yet certified has no manifest; the probe reads its
    selection from the build_record.json in its --out directory: one level
    above the build's own directory, build/, and two above a release
    directory certification placed it in (microcosm#1585 item 11). A flag
    still wins."""
    selection = {
        "mode": "national_state",
        "dropped_congressional_district_targets": 27_148,
    }
    release_dir = tmp_path / "out" / "releases" / "microcosm-us-2024-national"
    release_dir.mkdir(parents=True)
    build_dir = tmp_path / "out" / "build"
    build_dir.mkdir()
    assert probe_tool.reference_build_record(release_dir) is None
    assert probe_tool.reference_build_record(build_dir) is None
    record_path = tmp_path / "out" / "build_record.json"
    record_path.write_text(
        json.dumps({"manifest": {"target_surface_selection": selection}})
    )
    assert probe_tool.reference_build_record(release_dir) == record_path.resolve()
    assert probe_tool.reference_build_record(build_dir) == record_path.resolve()
    record = json.loads(record_path.read_text())

    assert probe_tool.resolve_target_surface(None, None, None, record) == {
        "mode": "national_state",
        "dropped_congressional_district_targets": 27_148,
        "source": "reference build_record.json manifest.target_surface_selection",
    }
    full = {"manifest": {"target_surface_selection": None}}
    assert probe_tool.resolve_target_surface(None, None, None, full)["mode"] == "full"
    assert (
        probe_tool.resolve_target_surface("full", None, None, record)["source"]
        == "--target-surface"
    )


def test_a_failed_build_is_no_reference(
    probe_tool, builder, tmp_path, capsys, monkeypatch
) -> None:
    """A failed build keeps its H5 to be evaluated, which the probe may score
    as --export, but its directories are refused as the reference (review of
    #1672), until an evidence-tier certification makes it an evidence
    release (microcosm#1585 item 11)."""
    out = tmp_path / "out"
    build_dir = out / builder.US_BUILD_FILES_DIRECTORY
    build_dir.mkdir(parents=True)
    (out / "build_record.json").write_text(
        json.dumps(
            {
                "kind": builder.US_BUILD_RECORD_KIND,
                "build": "populace-us-2024-failed",
                "layout": {"build_dir": builder.US_BUILD_FILES_DIRECTORY},
                "settings": {},
                "terminal_gate_failures": ["Input coverage failed: x"],
            }
        )
    )
    evidence_dir = out / "releases" / builder.US_EVIDENCE_RELEASE_ID
    diagnostics = build_dir / "calibration_diagnostics.json"
    diagnostics.write_text("{}")

    def argv(flag: str, reference: Path) -> list[str]:
        return [
            "--export",
            str(tmp_path / "sample.h5"),
            "--out",
            str(tmp_path / "probe"),
            flag,
            str(reference),
        ]

    # Its directories, the --out itself, and any file under it given as an
    # explicit reference (review of #1681).
    for flag, reference in (
        ("--reference-release-dir", build_dir),
        ("--reference-release-dir", evidence_dir),
        ("--reference-release-dir", out),
        ("--reference-smoke", build_dir / "reform_coverage_smoke.json"),
        ("--reference-validation", build_dir / "reform_validation.json"),
        ("--reference-build-manifest", build_dir / "build_manifest.json"),
    ):
        with pytest.raises(SystemExit):
            probe_tool.main(argv(flag, reference))
        assert (
            f"{flag} {reference} belongs to build populace-us-2024-failed"
            in capsys.readouterr().err
        )
    assert not (tmp_path / "probe").exists()

    # Its own calibration diagnostics are the scored build's fit, not a
    # reference, so they go with its export: the probe passes its reference
    # check and goes on to resolve the reference files.
    class ReferenceCheckPassedError(Exception):
        pass

    def stop(*args, **kwargs):
        raise ReferenceCheckPassedError

    monkeypatch.setattr(probe_tool, "reference_paths", stop)
    with pytest.raises(ReferenceCheckPassedError):
        probe_tool.main(argv("--calibration-diagnostics", diagnostics))
    # A part-written evidence certification exempts nothing; a finished one
    # makes it an evidence release, which is a reference again.
    evidence_dir.mkdir(parents=True)
    (evidence_dir / "release_manifest.json").write_text("{}")
    assert builder._failed_build_holding(evidence_dir) is not None
    (evidence_dir / "release_manifest.json").write_text(
        json.dumps(
            {
                "release": builder.US_EVIDENCE_RELEASE_ID,
                "build": "populace-us-2024-evidence-failed",
                "tier": "evidence",
                "known_failures": [
                    {
                        "failure": "Input coverage failed: x",
                        "owner": "PolicyEngine/microcosm#1",
                    }
                ],
            }
        )
    )
    # The rewrite names the build in the build manifest last.
    assert builder._failed_build_holding(evidence_dir) is not None
    (evidence_dir / "build_manifest.json").write_text(
        json.dumps(
            {
                "release": builder.US_EVIDENCE_RELEASE_ID,
                "build": "populace-us-2024-evidence-failed",
            }
        )
    )
    assert builder._failed_build_holding(evidence_dir) is None


def test_a_sample_build_is_no_reference(
    probe_tool, builder, tmp_path, capsys, monkeypatch
) -> None:
    """A sample build (--sample-receipt) ran on a sample of its base's
    households, so neither its directories nor its files are the reference
    (tracker task 1.9 · 2)."""
    out = tmp_path / "out"
    build_dir = out / builder.US_BUILD_FILES_DIRECTORY
    build_dir.mkdir(parents=True)
    (out / "build_record.json").write_text(
        json.dumps(
            {
                "kind": builder.US_BUILD_RECORD_KIND,
                "build": "populace-us-2024-sample-fixture",
                "layout": {"build_dir": builder.US_BUILD_FILES_DIRECTORY},
                "settings": {},
                "terminal_gate_failures": [],
                "sample": {"households": 9_000},
            }
        )
    )

    class ReferenceCheckPassedError(Exception):
        pass

    def stop(*args, **kwargs):
        raise ReferenceCheckPassedError

    monkeypatch.setattr(probe_tool, "reference_paths", stop)

    def refusal(flag: str, reference: Path) -> str | None:
        try:
            probe_tool.main(
                [
                    "--export",
                    str(tmp_path / "sample.h5"),
                    "--out",
                    str(tmp_path / "probe"),
                    flag,
                    str(reference),
                ]
            )
        except SystemExit:
            return capsys.readouterr().err
        except ReferenceCheckPassedError:
            return None
        return None

    for flag, reference in (
        ("--reference-release-dir", build_dir),
        ("--reference-release-dir", out),
        ("--reference-smoke", build_dir / "reform_coverage_smoke.json"),
        ("--reference-validation", build_dir / "reform_validation.json"),
        ("--reference-build-manifest", build_dir / "build_manifest.json"),
    ):
        assert (
            f"{flag} {reference} belongs to sample build "
            "populace-us-2024-sample-fixture" in (refusal(flag, reference) or "")
        ), flag
    assert not (tmp_path / "probe").exists()


def test_census_with_a_receipt_is_refused(
    probe_tool, builder, fake_reforms, chain, tmp_path
) -> None:
    _, path, receipt, _ = chain
    with pytest.raises(ValueError, match="contradicts the sample receipt"):
        run_fixture_probe(
            probe_tool, builder, path, tmp_path / "probe", receipt=receipt, census=True
        )


def test_a_release_loader_failure_is_the_releases_failure(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """The release's own loader failing on the export is a failure the
    release would hit too; the receipt and design checks are the probe's."""
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))

    def unreadable(path, *, expected_sha256=None):
        raise OSError("the loader cannot read this export")

    report = probe_tool.probe_export(
        path,
        tmp_path / "probe",
        sample_receipt=receipt,
        probes=fixture_engine_probes(),
        builder=builder,
        load_frame=unreadable,
        stages=("stored_inputs",),
    )
    assert report["stages"]["identify"]["status"] == "completed"
    assert report["stages"]["load"]["status"] == "error"
    assert "design" not in report["stages"]
    (error,) = report["summary"]["authoritative_failures"]
    assert error["stage"] == "load" and error["release_consequence"] == "raises"
    assert not report["summary"]["probe_failures"]


def test_a_reference_row_missing_fields_costs_only_its_comparison(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    reference = {
        "reform_coverage_smoke": {
            "details": {"results": {probe.id: {} for probe in fixture_engine_probes()}}
        }
    }
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        reference_smoke=reference,
        stages=("reform_coverage_smoke",),
    )
    rows = report["stages"]["reform_coverage_smoke"]["probes"]
    assert len(rows) == len(fixture_engine_probes())
    for row in rows:
        assert "error" in row["reference"]
        assert row["decomposition"] == "decomposed"


@pytest.mark.parametrize("fault", ["row_map", "reform_count", "missing_result"])
def test_a_fault_after_the_gate_keeps_one_verdict_per_probe(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch, fault
) -> None:
    """Whatever breaks in the probe's own analysis after the smoke gate has
    run, each probe gets exactly one verdict and none is a release failure:
    a failing row map or a reform count that does not match the probes
    costs every probe its standard error; a probe the gate recorded no
    result for is one probe-integrity error."""
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    probes = fixture_engine_probes()
    if fault == "row_map":

        def broken(*args, **kwargs):
            raise RuntimeError("row map exploded")

        monkeypatch.setattr(probe_tool, "HouseholdRowMap", broken)
    elif fault == "reform_count":
        original = probe_tool.SimulateRecorder.__call__

        def drop_last_reform(self, reform):
            simulation = original(self, reform)
            if reform is not None and len(self.reforms) == len(probes):
                self.reforms.pop()
            return simulation

        monkeypatch.setattr(probe_tool.SimulateRecorder, "__call__", drop_last_reform)
    else:
        real_gate = builder.us_reform_coverage_smoke_gate

        def gate_without_last(**kwargs):
            result = real_gate(**kwargs)
            result.details["results"].pop(probes[-1].id, None)
            return result

        monkeypatch.setattr(builder, "us_reform_coverage_smoke_gate", gate_without_last)
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        probes=probes,
        stages=("reform_coverage_smoke",),
    )
    assert report["stages"]["reform_coverage_smoke"]["status"] == "completed"
    verdicts = [v for v in report["verdicts"] if v["stage"] == "reform_coverage_smoke"]
    assert sorted(v["check"] for v in verdicts) == sorted(
        f"probe {probe.id}" for probe in probes
    )
    assert not report["summary"]["authoritative_failures"]
    rows = report["stages"]["reform_coverage_smoke"]["probes"]
    if fault == "missing_result":
        assert len(rows) == len(probes) - 1
        (missing,) = [v for v in verdicts if v["verdict"] == "error"]
        assert missing["check"] == f"probe {probes[-1].id}"
        assert missing in report["summary"]["probe_failures"]
    else:
        assert len(rows) == len(probes)
        for row in rows:
            assert row["standard_error"] is None
            assert row["decomposition"].startswith("analysis not run")
            assert row["authority"] == "informational"


def test_a_receipt_without_probe_records_costs_only_take_all(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    older = json.loads(json.dumps(receipt))
    del older["probes"]
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=older,
        stages=("reform_coverage_smoke",),
    )
    rows = report["stages"]["reform_coverage_smoke"]["probes"]
    assert len(rows) == len(fixture_engine_probes())
    assert all(row["take_all"] is False for row in rows)
    assert all(row["decomposition"] == "decomposed" for row in rows)


def test_cancelling_non_carrier_effects_deny_take_all_exactness(
    sampler, probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """A take-all probe none of whose drawn households carries an effect is
    exact only if no other household carries one either. Here two certainty
    households outside its carriers carry effects that cancel in sum: a
    summed test would call the probe exact (authoritative, rule 3); counting
    the households sends it to the variance rules, which find nothing to
    estimate from (informational)."""
    frame, _, _, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    # Size certainty keeps the households that dominate the wage probe's
    # mass: certainty households that do not carry the rare input.
    path, receipt = sample_synthetic(
        sampler,
        tmp_path / "sized",
        frame,
        fraction=0.5,
        seed=1,
        probes=fixture_engine_probes(),
        size_certainty_multiplier=1.0,
    )
    probe, _ = fixture_export_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "base",
        receipt=receipt,
        stages=("stored_inputs",),
    )
    probe.run()
    design = probe.design
    rare = next(p for p in fixture_engine_probes() if p.id == "rare_keogh")
    carriers = probe.carriers_by_probe["rare_keogh"]
    certain_others = [
        h for h in design.household_ids[design.certainty] if h not in set(carriers)
    ]
    assert len(certain_others) >= 2, (
        "the fixture needs two non-carrier certainty households"
    )
    others = certain_others[:2]
    ids = np.asarray([*carriers, *others], dtype=np.int64)
    unweighted = pd.Series([0.0] * len(carriers) + [5.0, -5.0], index=ids)
    weight_of = pd.Series(design.adjusted_weights, index=design.household_ids)
    weighted = unweighted * weight_of.reindex(ids).to_numpy()
    weighted.iloc[-1] = -weighted.iloc[-2]  # the two cancel exactly in sum
    effects = probe_tool.HouseholdEffects(
        weighted,
        unweighted=unweighted,
        entity="tax_unit",
        weight_scale=1.0,
        magnitude=1.0,
    )
    monkeypatch.setattr(
        probe_tool,
        "household_effects",
        lambda *a, **k: (effects, "tax_unit", "decomposed"),
    )
    probe.design_problems = []
    analysis = probe._smoke_analysis(
        rare,
        {"period": 2024, "effect": 0.0},
        {("income_tax", 2024, None): None},
        {("income_tax", 2024, None): None},
        None,
        carriers,
    )
    assert analysis["drawn_effect_households"] == 0  # rule 3's first condition holds
    assert analysis["noncarrier_effect"] == 0.0  # a summed test would pass
    assert analysis["noncarrier_effect_households"] == 2
    kwargs = dict(
        signed_magnitude=0.0,
        floor=1.0,
        standard_error=analysis["standard_error"],
        take_all=True,
        drawn_effect_households=analysis["drawn_effect_households"],
        effective_households=analysis["effective_variance_households"],
        census=False,
    )
    authority, _ = probe_tool.classify_probe(
        **kwargs, noncarrier_effect_households=analysis["noncarrier_effect_households"]
    )
    assert authority == "informational"
    # The summed rule's verdict, for contrast: exact, hence authoritative.
    authority, _ = probe_tool.classify_probe(**kwargs, noncarrier_effect_households=0)
    assert authority == "authoritative"


def test_a_malformed_reference_smoke_file_costs_only_the_comparison(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        reference_smoke={
            "reform_coverage_smoke": {"details": {"results": ["not", "a", "map"]}}
        },
        stages=("reform_coverage_smoke",),
    )
    smoke = report["stages"]["reform_coverage_smoke"]
    assert smoke["status"] == "completed"
    assert "malformed" in smoke["reference_error"]
    assert len(smoke["probes"]) == len(fixture_engine_probes())
    assert all("reference" not in row for row in smoke["probes"])


def test_the_report_names_the_commit_the_probe_loaded_from(
    probe_tool, builder, chain, tmp_path, monkeypatch
) -> None:
    """The Route A probe launched 2026-10-02 named a commit made ten minutes
    after it started: it read HEAD when it wrote its report header. The
    report now keeps the state read when the probe loaded, the sha256 of the
    probe and of the sibling tools it runs, and the state at each write,
    flagging a move (modules imported in between would then come from either
    state). The report is written here before ``run``, as no stage runs."""
    _, path, receipt, _ = chain
    with monkeypatch.context() as unmoved:
        pin_git_state_at_load(unmoved, probe_tool)
        probe, _ = fixture_export_probe(
            probe_tool, builder, path, tmp_path / "probe", receipt=receipt
        )
    # Outside a git checkout there is no state to compare.
    unmoved = False if probe_tool._TOOL_SOURCE["commit"] is not None else None
    assert probe.report["tool_source"]["moved_since_load"] is unmoved

    move_head_after_load(monkeypatch)
    probe._write_report()
    written = tmp_path / "probe" / probe_tool.REPORT_FILENAME
    source = json.loads(written.read_text())["tool_source"]
    assert {key: source[key] for key in LOAD_STATE_FIELDS} == probe_tool._TOOL_SOURCE
    assert source["commit"] != LATER_HEAD
    assert source["commit_at_write"] == LATER_HEAD
    # Outside a git checkout there is no load state to compare with.
    expected = True if source["commit"] is not None else None
    assert source["moved_since_load"] is expected

    def sha256(path) -> str:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    assert source["sha256"] == sha256(probe_tool.__file__)
    # The fixtures load both siblings themselves, so the probe hashes their
    # files when it writes.
    assert source["tools"] == {
        "tools/build_us_fiscal_refresh_release.py": {
            "sha256": sha256(builder.__file__),
            "file": builder.__file__,
            "hashed": "at write",
        },
        "tools/sample_us_export_households.py": {
            "sha256": sha256(probe.sampler.__file__),
            "file": probe.sampler.__file__,
            "hashed": "at write",
        },
    }


def _tail_result(single_record=None, *, passed=True, share=0.4, unmeasured=None):
    surface = {"checked_sparse_columns": ["partnership_income"]}
    if single_record is not None:
        surface["single_record_concentration"] = {
            "top_k": 100,
            "columns": single_record,
            "unmeasured": unmeasured or {},
        }
    return {
        "passed": passed,
        "surface": surface,
        "details": {"top_share": {"partnership_income": share}},
    }


def _tail_reference(single_record=None, **options):
    result = _tail_result(single_record, **options)
    return {
        "surface": result["surface"],
        "tail_concentration": {
            "passed": result["passed"],
            "details": result["details"],
        },
    }


# Line 32 in #1259's seed-0 rerun of the #1251 chain, at initial weights: one
# measurement, rounded.
_LINE_32 = {
    "carriers": 16_001,
    "top_1_share": 0.217,
    "top_1_weight": 644.7,
    "top_k_share": 0.451,
}
_ZERO_MASS = {
    "carriers": 0,
    "top_1_share": None,
    "top_1_weight": None,
    "top_k_share": None,
}


def test_the_probe_compares_single_record_measurements(probe_tool) -> None:
    measured = {"partnership_income": _LINE_32, "estate_income": _ZERO_MASS}

    same = probe_tool.compare_qrf_tail(
        _tail_result(measured), _tail_reference(measured)
    )

    assert same == {
        "differences": [],
        "columns_compared": 1,
        "single_record_columns_compared": 2,
    }

    moved = probe_tool.compare_qrf_tail(
        _tail_result(
            {**measured, "partnership_income": {**_LINE_32, "top_1_weight": 1.08}}
        ),
        _tail_reference(measured),
    )

    assert moved["differences"] == ["partnership_income: top_1_weight 1.08 vs 644.7"]

    lost = probe_tool.compare_qrf_tail(
        _tail_result({**measured, "estate_income": {**_ZERO_MASS, "top_1_share": 0.5}}),
        _tail_reference(measured),
    )

    assert lost["differences"] == ["estate_income: top_1_share 0.5 vs None"]

    # The other direction, a probe column with the release's carriers and no
    # share: what the measurement reports when a column's mass sums past the
    # float range.
    no_share = {
        **_LINE_32,
        "top_1_share": None,
        "top_1_weight": None,
        "top_k_share": None,
    }
    unshared = probe_tool.compare_qrf_tail(
        _tail_result({**measured, "partnership_income": no_share}),
        _tail_reference(measured),
    )

    assert unshared["differences"] == [
        "partnership_income: top_1_share None vs 0.217",
        "partnership_income: top_1_weight None vs 644.7",
        "partnership_income: top_k_share None vs 0.451",
    ]

    narrower = probe_tool.compare_qrf_tail(
        _tail_result({"partnership_income": _LINE_32}), _tail_reference(measured)
    )

    assert narrower["differences"] == [
        "single-record columns differ: only probe [], only release ['estate_income']"
    ]
    assert narrower["single_record_columns_compared"] == 1

    wider = probe_tool.compare_qrf_tail(
        _tail_result(measured), _tail_reference({"partnership_income": _LINE_32})
    )

    assert wider["differences"] == [
        "single-record columns differ: only probe ['estate_income'], only release []"
    ]
    assert wider["single_record_columns_compared"] == 1

    for field, value in (("carriers", 16_002), ("top_k_share", 0.452)):
        one_field = probe_tool.compare_qrf_tail(
            _tail_result(
                {**measured, "partnership_income": {**_LINE_32, field: value}}
            ),
            _tail_reference(measured),
        )

        assert one_field["differences"] == [
            f"partnership_income: {field} {value!r} vs {_LINE_32[field]!r}"
        ]


def test_the_probe_compares_unmeasured_reasons(probe_tool) -> None:
    """Review N8: an output unmeasured in both runs for different reasons is a
    difference, and so is an output unmeasured in one run only."""
    measured = {"partnership_income": _LINE_32}
    unmeasured = {
        "taxable_interest_income": "ValueError: Cannot resolve person-level weights"
    }

    same = probe_tool.compare_qrf_tail(
        _tail_result(measured, unmeasured=unmeasured),
        _tail_reference(measured, unmeasured=unmeasured),
    )

    assert same["differences"] == []

    another_reason = probe_tool.compare_qrf_tail(
        _tail_result(
            measured,
            unmeasured={
                "taxable_interest_income": "RuntimeError: weight store offline"
            },
        ),
        _tail_reference(measured, unmeasured=unmeasured),
    )

    assert another_reason["differences"] == [
        "taxable_interest_income: unmeasured as 'RuntimeError: weight store "
        "offline' vs 'ValueError: Cannot resolve person-level weights'"
    ]

    only_release = probe_tool.compare_qrf_tail(
        _tail_result(measured), _tail_reference(measured, unmeasured=unmeasured)
    )

    assert only_release["differences"] == [
        "unmeasured columns differ: only probe [], only release "
        "['taxable_interest_income']"
    ]

    only_probe = probe_tool.compare_qrf_tail(
        _tail_result(measured, unmeasured=unmeasured), _tail_reference(measured)
    )

    assert only_probe["differences"] == [
        "unmeasured columns differ: only probe ['taxable_interest_income'], "
        "only release []"
    ]


def test_a_release_without_single_record_measurements_compares_none(
    probe_tool,
) -> None:
    """A release built before its tail surface carried the block (Route A)."""
    comparison = probe_tool.compare_qrf_tail(
        _tail_result({"partnership_income": _LINE_32}), _tail_reference()
    )

    assert comparison == {
        "differences": [],
        "columns_compared": 1,
        "single_record_columns_compared": 0,
    }


def test_a_probe_surface_without_the_block_compares_none(probe_tool) -> None:
    """The comparison skips the block when either side lacks it. A probe run's
    side is the surface its builder's ``_qrf_tail_concentration_gate``
    returns, and the release tool's always carries the block, so this pins
    the skip on a hand-built result."""
    comparison = probe_tool.compare_qrf_tail(
        _tail_result(), _tail_reference({"partnership_income": _LINE_32})
    )

    assert comparison == {
        "differences": [],
        "columns_compared": 1,
        "single_record_columns_compared": 0,
    }


def test_the_timed_scorer_passes_every_scoring_argument_on(
    probe_tool, builder, tmp_path, monkeypatch
) -> None:
    """The probe times each pass, and the release scorer gets what it was sent,
    including a reform pass's outer counter (microcosm#1556)."""
    from microcosm_emitter_interface.telemetry import OuterProgress

    received: list[dict[str, object]] = []

    def score(self, keys, *, label, reform_system=None, outer=None):
        received.append({"label": label, "outer": outer})
        return {}

    monkeypatch.setattr(builder._HouseholdBatchedPostExportScorer, "_score", score)
    passes = tmp_path / "passes.jsonl"
    timed = probe_tool._timed_scorer_class(builder, passes, probe_tool.StageClock(None))
    parameters = inspect.signature(timed._score).parameters
    assert "outer" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )
    monkeypatch.setattr(timed, "n_batches", 3, raising=False)
    scorer = object.__new__(timed)
    counter = OuterProgress(2, 5, "reform_pass")
    scorer._score(
        ("fixture key",), label="fixture reform", reform_system=object(), outer=counter
    )
    assert received == [{"label": "fixture reform", "outer": counter}]
    row = json.loads(passes.read_text())
    assert (row["label"], row["reform"], row["batches"]) == ("fixture reform", True, 3)


def test_a_pooled_probe_writes_the_serial_probes_files_and_times_its_workers(
    probe_tool, builder, chain, tmp_path, monkeypatch
) -> None:
    """Scored in the shared worker pool, the probe writes the serial probe's
    stage files byte for byte and reaches the same verdicts; ``passes.jsonl``
    then holds each pass a worker ran, with its time and memory, each stage
    records the workers' CPU time, and the report holds the pool's record."""
    import os

    import microcosm.build.us_runtime.reform_coverage_smoke as smoke_module
    import microcosm.build.us_runtime.reform_validation as reform_validation_module
    from microcosm.build.worker_pool import WorkerPoolSettings
    from test_support.microcosm_build.us_post_export_pool import (
        Float32FakeMicrosimulation,
        build_fake_parameter_reform,
        build_fake_reform,
        identity_dataset,
    )

    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    monkeypatch.setattr(smoke_module, "_build_reform", build_fake_reform)
    monkeypatch.setattr(
        reform_validation_module.ReformValidationSpec, "build_reform", build_fake_reform
    )
    monkeypatch.setattr(
        reform_validation_module, "_build_parameter_reform", build_fake_parameter_reform
    )
    engine = {
        "microsimulation_cls": Float32FakeMicrosimulation,
        "dataset_from_frame": identity_dataset,
    }
    stages = ("reform_coverage_smoke", "reform_validation", "demographics")
    serial, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "serial",
        receipt=receipt,
        stages=stages,
        scorer_options=engine,
    )
    pooled, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "pooled",
        receipt=receipt,
        stages=stages,
        scorer_options={},
        post_export_pooling=builder._PostExportPooling(
            WorkerPoolSettings(workers=2),
            chosen_by="test",
            reform_builder=build_fake_reform,
            **engine,
        ),
    )
    for report in (serial, pooled):
        errors = {
            name: record.get("traceback")
            for name, record in report["stages"].items()
            if record["status"] != "completed"
        }
        assert not errors, errors
    for filename in (
        "reform_coverage_smoke.json",
        "reform_validation.json",
        "demographics.json",
    ):
        assert (tmp_path / "pooled" / filename).read_bytes() == (
            tmp_path / "serial" / filename
        ).read_bytes(), filename
    assert (
        pooled["stages"]["reform_coverage_smoke"]["probes"]
        == serial["stages"]["reform_coverage_smoke"]["probes"]
    )
    assert [row["verdict"] for row in pooled["verdicts"]] == [
        row["verdict"] for row in serial["verdicts"]
    ]
    serial_block = dict(serial["post_export_scoring"])
    pooled_block = dict(pooled["post_export_scoring"])
    assert serial_block.pop("execution") == {"mode": "serial"}
    execution = pooled_block.pop("execution")
    assert pooled_block == serial_block
    assert execution["mode"] == "pooled"
    assert execution["report"]["failed_attempts"] == []
    assert execution["report"]["peak_worker_memory_bytes"] is None or (
        execution["report"]["peak_worker_memory_bytes"] > 0
    )

    def passes(directory):
        return [
            json.loads(line)
            for line in (directory / "passes.jsonl").read_text().splitlines()
        ]

    serial_passes, pooled_passes = (
        passes(tmp_path / "serial"),
        passes(tmp_path / "pooled"),
    )
    assert {(row["stage"], row["label"]) for row in pooled_passes} == {
        (row["stage"], row["label"]) for row in serial_passes
    }
    # The baseline passes ran in this process, as in the serial probe; the
    # workers ran the reform passes.
    assert all(row["process"] == "certifying process" for row in serial_passes)
    assert all(row["failed"] is False for row in [*serial_passes, *pooled_passes])
    in_workers = [row for row in pooled_passes if row["process"] == "pool worker"]
    here = [row for row in pooled_passes if row["process"] == "certifying process"]
    assert len(in_workers) + len(here) == len(pooled_passes)
    assert here and not any(row["reform"] for row in here)
    assert in_workers and all(row["reform"] for row in in_workers)
    assert [(row["stage"], row["label"]) for row in here] == [
        (row["stage"], row["label"]) for row in serial_passes if not row["reform"]
    ]
    assert os.getpid() not in {row["worker_pid"] for row in in_workers}
    assert all(
        row["cpu_seconds"] >= 0 and row["worker_peak_rss_gib"] > 0 for row in in_workers
    )
    smoke_timing = pooled["stages"]["reform_coverage_smoke"]["timing"]
    assert smoke_timing["worker_passes"] == sum(
        row["stage"] == "reform_coverage_smoke" for row in in_workers
    )
    assert smoke_timing["worker_cpu_seconds"] > 0
    assert serial["stages"]["reform_coverage_smoke"]["timing"]["worker_passes"] == 0
    assert pooled["stages"]["open_scorer"]["mode"] == "pooled"


def test_the_row_map_reads_no_batch_until_it_maps_an_entity(probe_tool) -> None:
    """The scorer's batches are files read one at a time; the row map holds
    the sequence, not every batch at once, so the smoke stage's peak is the
    one-batch-at-a-time peak certification has."""
    from collections.abc import Sequence

    class UnreadBatches(Sequence):
        def __len__(self) -> int:
            return 3

        def __getitem__(self, position):
            raise AssertionError(f"batch {position} was read")

    probe_tool.HouseholdRowMap(UnreadBatches(), sampler=None)


def test_a_stage_whose_dry_run_fails_fails_alone(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """The probe records every stage's plan before it opens the scorer; a
    stage whose dry run raises is left out of it and fails with that error,
    and the other stages still score."""
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))

    def broken_consumer(self):
        def consumer(simulate):
            raise ValueError("fixture dry run refused")

        return consumer

    monkeypatch.setattr(probe_tool.ExportProbe, "_smoke_consumer", broken_consumer)
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        stages=("reform_coverage_smoke", "demographics"),
    )
    assert report["stages"]["open_scorer"]["registered_consumers"] == [
        "demographics",
        "ssi_social_security_holdout",
        "medicare_irmaa_holdout",
        "snap_caseload_composition_holdout",
    ]
    smoke = report["stages"]["reform_coverage_smoke"]
    assert smoke["status"] == "error"
    assert smoke["error"] == "ValueError: fixture dry run refused"
    assert report["stages"]["demographics"]["status"] == "completed"


def test_a_stage_the_stopped_pool_could_not_serve_is_the_probes_failure(
    probe_tool, builder
) -> None:
    """Once a unit has failed on every attempt, later stages that need the
    pool are not scored. That is not a release failure of theirs: the stage
    records it as the probe's own, and only the stage that met the failed
    unit records the release's."""
    from types import SimpleNamespace

    probe = SimpleNamespace(
        builder=builder,
        clock=probe_tool.StageClock(None),
        report={"stages": {}},
        verdicts=[],
        _write_report=lambda: None,
    )

    def stopped():
        raise builder.PostExportPoolStoppedError(
            "Pooled post-export scoring stopped earlier; nothing more is served."
        )

    record = probe_tool.ExportProbe._stage(probe, "demographics", stopped, "raises")
    assert record["status"] == "error"
    (verdict,) = probe.verdicts
    assert verdict["release_consequence"] == "probe integrity"
    assert "could not run this step" in verdict["reason"]


def test_the_row_map_counts_each_entitys_rows_once(probe_tool) -> None:
    from collections.abc import Sequence
    from types import SimpleNamespace

    class CountedBatches(Sequence):
        reads = 0

        def __len__(self) -> int:
            return 3

        def __getitem__(self, position):
            if not 0 <= position < 3:
                raise IndexError(position)
            CountedBatches.reads += 1
            return SimpleNamespace(n=lambda entity: 2)

    row_map = probe_tool.HouseholdRowMap(CountedBatches(), sampler=None)
    assert [row_map.n_rows("person") for _ in range(4)] == [6, 6, 6, 6]
    assert CountedBatches.reads == 3


def test_the_report_records_the_probe_s_resource_plan(
    probe_tool, builder, chain, tmp_path
) -> None:
    """Tracker task 1.8 · 4: the report holds the plan the probe ran under,
    the post-export workers among it."""
    _, path, receipt, _ = chain
    plan = {"schema_version": 1, "post_export_workers": {"mode": "serial"}}
    probe, _ = fixture_export_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        resource_plan=plan,
    )
    assert probe.report.get("resource_plan") == plan
    probe._write_report()
    written = json.loads((tmp_path / "probe" / probe_tool.REPORT_FILENAME).read_text())
    assert written.get("resource_plan") == plan


def test_engine_options_and_pool_settings_are_not_given_together(
    probe_tool, builder, chain, tmp_path
) -> None:
    """With pooling the workers' engine is the pool settings'; an engine
    given to the probe as well would be dropped without a word."""
    from microcosm.build.worker_pool import WorkerPoolSettings

    _, path, receipt, _ = chain
    pooling = builder._PostExportPooling(
        WorkerPoolSettings(workers=1), chosen_by="test"
    )
    with pytest.raises(ValueError, match="scorer_options"):
        fixture_export_probe(
            probe_tool,
            builder,
            path,
            tmp_path / "probe",
            receipt=receipt,
            scorer_options={"microsimulation_cls": object},
            post_export_pooling=pooling,
        )
    probe, _ = fixture_export_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        post_export_pooling=pooling,
    )
    assert probe.scorer_options == {}


def test_the_probe_registers_the_held_out_reports_certification_registers(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """The probe takes the held-out reports from the release tool's
    ``_post_export_holdout_consumers``, the list certification registers, so
    its merged pass follows certification's when a report is added or
    removed, and the probe names no held-out module itself."""
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))
    monkeypatch.setattr(
        builder,
        "_post_export_holdout_consumers",
        lambda: {"medicare_irmaa_holdout": builder._medicare_irmaa_holdout_consumer},
    )
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        stages=("demographics",),
    )
    record = report["stages"]["open_scorer"]
    assert record["registered_consumers"] == ["demographics", "medicare_irmaa_holdout"]
    assert record["unregistered_consumers"] == {}


def test_a_held_out_report_whose_dry_run_fails_is_recorded(
    probe_tool, builder, fake_reforms, chain, tmp_path, monkeypatch
) -> None:
    """The held-out reports have no stage of their own in the probe; one whose
    dry run fails leaves the probe's merged pass unlike certification's, which
    the open_scorer stage records and a fidelity verdict names."""
    frame, path, receipt, _ = chain
    monkeypatch.setattr(builder, "installed_us_engine", lambda: fixture_engine(frame))

    def broken(simulate):
        raise ValueError("fixture held-out dry run refused")

    monkeypatch.setattr(builder, "_ssi_social_security_holdout_consumer", broken)
    report, _ = run_fixture_probe(
        probe_tool,
        builder,
        path,
        tmp_path / "probe",
        receipt=receipt,
        stages=("demographics",),
    )
    record = report["stages"]["open_scorer"]
    assert record["registered_consumers"] == [
        "demographics",
        "medicare_irmaa_holdout",
        "snap_caseload_composition_holdout",
    ]
    assert record["unregistered_consumers"] == {
        "ssi_social_security_holdout": "ValueError: fixture held-out dry run refused"
    }
    (verdict,) = [
        row
        for row in report["verdicts"]
        if row["stage"] == "open_scorer"
        and "ssi_social_security_holdout" in row["check"]
    ]
    assert verdict["verdict"] == "error"
    assert verdict["release_consequence"] == "fidelity of this probe to the release"
    assert report["stages"]["demographics"]["status"] == "completed"

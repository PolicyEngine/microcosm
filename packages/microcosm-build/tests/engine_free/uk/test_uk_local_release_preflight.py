"""The release-candidate pre-flight fails closed on every missing key or flag."""

from __future__ import annotations

import importlib.util
import json
from datetime import date, timedelta
from pathlib import Path

import pytest

from microcosm.build.uk_runtime import country_adapter
from test_support.microcosm_build.uk_full_build_cli import (
    patch_support_register,
    synthetic_geography_binding,
)
from test_support.microcosm_build.uk_local_candidate import (
    BUILD_CHECK_PARTS,
    good_candidate_manifest,
    part_file_document,
    write_build_part_files,
)
from test_support.paths import paths_for

#: The committed register reader, kept before the autouse fixture replaces it.
_REAL_REGISTER = country_adapter.uk_atomic_support_register

_TEST_PATHS = paths_for("microcosm-build")


REPO_ROOT = _TEST_PATHS.repository


def _load():
    spec = importlib.util.spec_from_file_location(
        "preflight_uk_local_release_candidate",
        REPO_ROOT / "tools" / "preflight_uk_local_release_candidate.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _good_candidate(tmp_path: Path) -> Path:
    candidate = tmp_path / "candidate"
    (candidate / "logbook-spool").mkdir(parents=True)
    (candidate / "logbook-spool" / "row.json").write_text("{}")
    h5 = candidate / "microcosm_uk_2024_25_local.h5"
    h5.write_bytes(b"h5")
    import hashlib

    manifest = good_candidate_manifest(
        dataset_path=str(h5), dataset_sha256=hashlib.sha256(b"h5").hexdigest()
    )
    manifest["outputs"].update(
        write_build_part_files(candidate, stem="microcosm_uk_2024_25_local")
    )
    (candidate / "rowwise_candidate_manifest.json").write_text(json.dumps(manifest))
    (candidate / "microcosm_uk_2024_25_local.local_gates.json").write_text(
        json.dumps(_gate_report())
    )
    return candidate


@pytest.fixture(autouse=True)
def _registered_supports(monkeypatch) -> None:
    """The synthetic candidates bind synthetic support pins; register them."""
    patch_support_register(monkeypatch)


def _gate_report(area_support_details: dict | None = None) -> dict:
    """A complete schema-5 local report as the battery writes it.

    ``area_support_details`` joins the area-support gate's details before the
    outcome digest is computed, so a planted figure stays under a valid digest.
    """

    from microcosm.build.gate_battery import _canonical_sha256
    from microcosm.data import contract as dc

    gates = {}
    for entry_id in sorted(dc._UK_DENSE_GATE_ENTRY_IDS):
        blocking = entry_id in dc._UK_DENSE_RELEASE_BLOCKING_IDS
        details: dict = {"floors": {"minimum_effective_sample_size": 50.0}}
        if entry_id == "uk_local_area_support":
            details.update(area_support_details or {})
        gates[entry_id] = {
            "gate": entry_id.removeprefix("uk_local_"),
            "phase": "local.end",
            "criticality": "release_blocking" if blocking else "diagnostic",
            "status": "passed" if blocking else "failed",
            "failures": [] if blocking else ["a diagnostic miss"],
            "details": details,
            "reason": None,
        }
    attestation = {
        "schema_version": dc._UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION,
        "producer": dc._UK_GATE_BATTERY_PRODUCER,
        "country": "uk",
        "release_id": "uk-local-candidate-f100-s42-20260903T160005Z-e39715fc",
        "release_candidate": True,
        "spec_fingerprint": dc._UK_DENSE_GATE_DIGESTS["spec_fingerprint"],
        "gates_manifest_sha256": dc._UK_DENSE_GATE_DIGESTS["gates_manifest_sha256"],
        "policy_sha256": dc._UK_DENSE_GATE_DIGESTS["policy_sha256"],
        "phases": ["local.end"],
        "phases_evaluated": ["local.end"],
        "blocked_at_phase": None,
        "release_evidence": {},
        "evidence_sha256": {},
        "gate_outcomes_sha256": _canonical_sha256(gates),
    }
    report = {
        "schema_version": dc._UK_GATE_BATTERY_SCHEMA_VERSION,
        "country": "uk",
        "release_id": attestation["release_id"],
        "release_candidate": True,
        "spec_fingerprint": attestation["spec_fingerprint"],
        "gates_manifest_sha256": attestation["gates_manifest_sha256"],
        "phases": ["local.end"],
        "phases_evaluated": ["local.end"],
        "blocked_at_phase": None,
        "shippable": True,
        "gates": gates,
        "policy_sha256": attestation["policy_sha256"],
        "release_evidence": {},
        "evidence_sha256": {},
        "attestation": attestation,
        "posture": "local_candidate",
        "aggregate_admin_measurement": None,
    }
    return report


def test_good_candidate_dir_passes(tmp_path: Path) -> None:
    module = _load()
    assert (
        module.check_candidate_dir(_good_candidate(tmp_path), today=date(2026, 9, 4))
        == []
    )


def test_a_candidate_with_an_unsigned_report_passes(
    tmp_path: Path, monkeypatch
) -> None:
    """The local report carries no signature, and nothing asks for a key."""

    monkeypatch.delenv("MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY", raising=False)
    module = _load()
    candidate = _good_candidate(tmp_path)
    path = candidate / "microcosm_uk_2024_25_local.local_gates.json"
    report = json.loads(path.read_text())
    for field in ("signature_algorithm", "signing_key_sha256", "signature"):
        report["attestation"].pop(field, None)
    report["attestation"]["schema_version"] = 7
    path.write_text(json.dumps(report))

    assert module.check_candidate_dir(candidate, today=date(2026, 9, 4)) == []


def _in_force_today(candidate: Path) -> None:
    """Centre the synthetic measure exclusion's window on today: ``main``
    checks the run on the real clock."""

    path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(path.read_text())
    today = date.today()
    manifest["measure_exclusions"]["obr.housing_benefit"].update(
        approved_on=(today - timedelta(days=1)).isoformat(),
        expires_on=(today + timedelta(days=30)).isoformat(),
    )
    path.write_text(json.dumps(manifest))


def test_the_candidate_preflight_warns_on_no_support_figure(
    tmp_path: Path, capsys
) -> None:
    """María's ruling of 2026-10-26: a release ships per-area support figures
    (microcosm#1301), so the candidate pre-flight no longer walks for them."""

    module = _load()
    candidate = _good_candidate(tmp_path)
    _in_force_today(candidate)
    manifest_path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["support"] = {"min_nonzero_households": 37}
    manifest_path.write_text(json.dumps(manifest))
    assert not hasattr(module, "candidate_disclosure_warnings")
    assert module.main(["--candidate-dir", str(candidate)]) == 0
    err = capsys.readouterr().err
    assert "WARN" not in err and "FAIL" not in err


def test_a_named_incumbent_manifest_must_exist(tmp_path: Path, capsys) -> None:
    module = _load()
    candidate = _good_candidate(tmp_path)
    _in_force_today(candidate)
    missing = tmp_path / "no-such-manifest.json"
    argv = ["--candidate-dir", str(candidate), "--incumbent-manifest", str(missing)]
    assert module.main(argv) == 1
    assert f"FAIL incumbent manifest missing: {missing}" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        module.main(["--env", "--incumbent-manifest", str(missing)])


def test_release_dir_contract_warnings_print_without_failing(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    """The contract's warnings never fail the pre-flight; its failures
    still do."""
    from microcosm.data import contract

    module = _load()
    monkeypatch.setattr(
        contract,
        "validate_release_dir",
        lambda _path: ["synthetic.json carries a synthetic finding"],
    )
    assert module.main(["--release-dir", str(tmp_path)]) == 0
    err = capsys.readouterr().err
    assert "WARN synthetic.json carries a synthetic finding" in err
    assert "preflight: OK, 1 warning(s)" in err

    def refuse(_path):
        raise contract.ReleaseContractError(tmp_path, ["synthetic failure"])

    monkeypatch.setattr(contract, "validate_release_dir", refuse)
    assert module.main(["--release-dir", str(tmp_path)]) == 1
    assert "FAIL synthetic failure" in capsys.readouterr().err


@pytest.mark.parametrize("role", ["national", None])
def test_preflight_refuses_a_national_role_manifest(tmp_path: Path, role) -> None:
    """This pre-flight is the dense line's; any other role is refused by name."""

    module = _load()
    candidate = _good_candidate(tmp_path)
    manifest_path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if role is None:
        del manifest["release_role"]
    else:
        manifest["release_role"] = role
    manifest_path.write_text(json.dumps(manifest))
    failures = module.check_candidate_dir(candidate, today=date(2026, 9, 4))
    assert len(failures) == 1
    assert f"manifest.release_role is {role!r}" in failures[0]


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (
            lambda m, r: m["parameters"].__setitem__("release_candidate", False),
            "release_candidate",
        ),
        (lambda m, r: m.__setitem__("releasable", False), "releasable"),
        (
            lambda m, r: m["solve"]["measure_resolution"].__setitem__("blocks", 15),
            "blocks",
        ),
        (
            lambda m, r: m["parameters"]["doctrine"].pop("frs_vintages"),
            "doctrine.frs_vintages = None",
        ),
        (
            lambda m, r: m["parameters"]["doctrine"].__setitem__(
                "frs_vintages", ["2024_25"]
            ),
            "doctrine.frs_vintages = ['2024_25']",
        ),
        (
            lambda m, r: m["parameters"]["doctrine"].__setitem__(
                "max_weight_ratio", 100.0
            ),
            "max_weight_ratio",
        ),
        (
            lambda m, r: m["parameters"].__setitem__(
                "refit_l2", {"lambda": 0.03, "anchor": "initial", "basis": "chi_square"}
            ),
            "refit L2 penalty",
        ),
        (
            lambda m, r: m["census_household_uprating"]["tenure_cells"].__setitem__(
                "applied", False
            ),
            "A17",
        ),
        (lambda m, r: m.__setitem__("measure_exclusions", {}), "measure_exclusions"),
        (
            lambda m, r: m["measure_exclusions"]["obr.housing_benefit"].__setitem__(
                "expires_on", "2026-09-01"
            ),
            "expired",
        ),
        (lambda m, r: r.__setitem__("release_candidate", False), "dev posture"),
        (lambda m, r: r.__setitem__("shippable", False), "shippable"),
        (
            lambda m, r: r["gates"]["uk_local_area_support"].__setitem__(
                "status", "failed"
            ),
            "release-blocking gate",
        ),
        (
            lambda m, r: r["attestation"].__setitem__("gate_outcomes_sha256", "0" * 64),
            "gate_outcomes_sha256",
        ),
    ],
)
def test_each_missing_flag_is_named(tmp_path: Path, mutate, needle: str) -> None:
    module = _load()
    candidate = _good_candidate(tmp_path)
    manifest = json.loads((candidate / "rowwise_candidate_manifest.json").read_text())
    report = json.loads(
        (candidate / "microcosm_uk_2024_25_local.local_gates.json").read_text()
    )
    mutate(manifest, report)
    (candidate / "rowwise_candidate_manifest.json").write_text(json.dumps(manifest))
    (candidate / "microcosm_uk_2024_25_local.local_gates.json").write_text(
        json.dumps(report)
    )
    failures = module.check_candidate_dir(candidate, today=date(2026, 9, 4))
    assert any(needle in failure for failure in failures), failures


_SKIPPED = {"report_only": True, "skipped": True, "reason": "Not requested."}


def _rewrite_manifest(candidate: Path, mutate) -> None:
    path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(path.read_text())
    mutate(manifest)
    path.write_text(json.dumps(manifest))


def test_a_holdout_that_was_not_requested_passes(tmp_path: Path) -> None:
    """The rotated holdout is an opt-in diagnostic (microcosm#1301)."""
    module = _load()
    candidate = _good_candidate(tmp_path)

    def skip(manifest):
        manifest["parameters"]["skip_holdout"] = True
        manifest["fit"]["rotated_holdout"] = dict(_SKIPPED)

    _rewrite_manifest(candidate, skip)
    assert module.check_candidate_dir(candidate, today=date(2026, 9, 4)) == []


@pytest.mark.parametrize(
    "holdout",
    [
        {"n_folds": 4, "mean_holdout_loss": 0.2},
        {"n_folds": 5},
        {"n_folds": 5, "mean_holdout_loss": float("nan")},
        {"n_folds": 5, "mean_holdout_loss": True},
    ],
    ids=["four-folds", "no-mean", "nan-mean", "bool-mean"],
)
def test_a_measured_holdout_needs_five_folds_and_a_finite_mean(
    tmp_path: Path, holdout: dict
) -> None:
    module = _load()
    candidate = _good_candidate(tmp_path)
    _rewrite_manifest(
        candidate, lambda m: m["fit"].__setitem__("rotated_holdout", holdout)
    )
    failures = module.check_candidate_dir(candidate, today=date(2026, 9, 4))
    assert any("5 folds and a finite mean" in failure for failure in failures)


@pytest.mark.parametrize(
    ("skip_holdout", "holdout", "needle"),
    [
        (False, _SKIPPED, "requested (--rotated-holdout) but the run recorded it"),
        (True, {"n_folds": 5, "mean_holdout_loss": 0.2}, "not requested but"),
        (None, _SKIPPED, "must record whether the holdout was requested"),
        (True, None, "neither measured nor skipped"),
    ],
)
def test_the_holdout_record_must_match_the_request(
    tmp_path: Path, skip_holdout, holdout, needle: str
) -> None:
    module = _load()
    candidate = _good_candidate(tmp_path)

    def mutate(manifest):
        manifest["parameters"]["skip_holdout"] = skip_holdout
        if holdout is None:
            del manifest["fit"]["rotated_holdout"]
        else:
            manifest["fit"]["rotated_holdout"] = dict(holdout)

    _rewrite_manifest(candidate, mutate)
    failures = module.check_candidate_dir(candidate, today=date(2026, 9, 4))
    assert any(needle in failure for failure in failures), failures


def _per_clone(
    exact: bool = True,
    blocks: int = 5,
    *,
    mode: str = "block_weights_scaled_to_pool",
    represented_blocks: int | None = None,
) -> dict:
    return {
        "blocks": blocks,
        "engine_population_representation": {
            "mode": mode,
            "blocks": blocks if represented_blocks is None else represented_blocks,
            "exact": exact,
        },
    }


@pytest.mark.parametrize(
    ("resolution", "passes"),
    [
        (_per_clone(), True),
        (_per_clone(exact=False), False),
        # One block per clone, so the count must be the run's K.
        (_per_clone(blocks=6), False),
        ({"blocks": 15}, False),
        # A representation of another kind, or of another block count, is not
        # this resolution's, however exact it says it is.
        (_per_clone(mode="single_block"), False),
        (_per_clone(represented_blocks=6), False),
    ],
)
def test_one_engine_block_per_clone_passes_only_when_recorded_exact(
    tmp_path: Path, resolution: dict, passes: bool
) -> None:
    module = _load()
    candidate = _good_candidate(tmp_path)
    manifest_path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["solve"]["measure_resolution"] = resolution
    manifest_path.write_text(json.dumps(manifest))
    failures = module.check_candidate_dir(candidate, today=date(2026, 9, 4))
    assert (failures == []) is passes, failures
    if not passes:
        assert any("without an exact pool representation" in f for f in failures)


def _sized(manifest: dict) -> None:
    """Make the fixture a sized run at the size doctrine."""

    manifest["parameters"].update(
        {
            "dataset_households": 150_000,
            "selection_pi_hi": 0.5,
            "baseline_pi_floor": 0.5,
            "refit_l2": {
                "lambda": 0.0215748772773509,
                "anchor": "uniform",
                "basis": "chi_square",
            },
        }
    )
    manifest["solve"]["dataset_size"] = {
        "requested_households": 150_000,
        "realized_households": 150_000,
        "selection_search_bracket": {"lower": 1e-10, "upper": 10.0},
    }
    manifest.setdefault("release_posture", {})["size_doctrine"] = True


def _sized_at_the_old_doctrine(manifest: dict) -> None:
    manifest["parameters"]["dataset_households"] = 100_000
    manifest["solve"]["dataset_size"].update(
        requested_households=100_000, realized_households=100_000
    )


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        (lambda m: None, None),
        (
            lambda m: m["parameters"].__setitem__("dataset_households", 60_000),
            "parameters.dataset_households",
        ),
        (
            lambda m: m["parameters"].__setitem__("selection_pi_hi", 0.95),
            "parameters.selection_pi_hi",
        ),
        (lambda m: m["parameters"].__setitem__("refit_l2", None), "refit_l2"),
        (
            lambda m: m["solve"]["dataset_size"].__setitem__(
                "realized_households", 149_998
            ),
            "realized",
        ),
        # microcosm#1301: a run consistently sized at the old doctrine fails.
        (_sized_at_the_old_doctrine, "parameters.dataset_households"),
        # The size search must have run in the doctrine's L0 bracket.
        (
            lambda m: m["solve"]["dataset_size"].pop("selection_search_bracket"),
            "selection_search_bracket",
        ),
        (
            lambda m: m["solve"]["dataset_size"].__setitem__(
                "selection_search_bracket", {"lower": 1e-7, "upper": 10.0}
            ),
            "selection_search_bracket",
        ),
        (
            lambda m: m["release_posture"].__setitem__("size_doctrine", False),
            "size_doctrine",
        ),
        (lambda m: m["solve"].pop("dataset_size"), "dataset_size is missing"),
        (
            lambda m: m["parameters"].__setitem__("resume_size_checkpoint", "ck"),
            "resumed from a size checkpoint",
        ),
        (
            lambda m: m["parameters"].__setitem__("selection_l2", {"lambda": 0.5}),
            "selection L2 penalty",
        ),
    ],
)
def test_a_sized_run_passes_only_at_the_size_doctrine(
    tmp_path: Path, mutate, needle
) -> None:
    module = _load()
    candidate = _good_candidate(tmp_path)
    manifest_path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    _sized(manifest)
    mutate(manifest)
    manifest_path.write_text(json.dumps(manifest))
    failures = module.check_candidate_dir(candidate, today=date(2026, 9, 4))
    if needle is None:
        assert failures == []
    else:
        assert any(needle in failure for failure in failures), failures


def test_the_check_file_s_size_doctrine_matches_the_ruled_one() -> None:
    """The check file restates the size doctrine rather than reading it from
    the doctrine module; the restatement and the module must agree
    (microcosm#1301)."""
    from microcosm.build.uk_runtime.dataset_size import uk_size_search_bracket
    from microcosm.build.uk_runtime.local_doctrine import uk_local_size_doctrine

    size = _load().ruled_parameters("uk_local_size_doctrine")
    doctrine = uk_local_size_doctrine()
    for key in ("dataset_households", "selection_pi_hi", "baseline_pi_floor"):
        assert size[key] == doctrine[key], key
    assert size["refit_l2"] == {
        "lambda": doctrine["refit_l2_lambda"],
        "anchor": doctrine["refit_l2_anchor"],
        "basis": doctrine["refit_l2_basis"],
    }
    lower, upper = uk_size_search_bracket()
    assert size["selection_search_bracket"] == {"lower": lower, "upper": upper}


def test_the_preflight_writes_the_local_release_part(tmp_path: Path) -> None:
    """The candidate's data checks run as the ``local_release`` part, whose
    finished results file the pre-flight writes beside the manifest, passed
    or stopped, and each failure is named by its entry."""

    from microcosm.diagnostics.check_results import CheckResultsV1

    module = _load()
    candidate = _good_candidate(tmp_path)
    assert module.check_candidate_dir(candidate, today=date(2026, 9, 4)) == []
    results = CheckResultsV1.model_validate(
        json.loads((candidate / "local_release.check_results.json").read_text())
    )
    (part,) = results.parts
    assert (part.part, part.finished, part.stopped_at) == ("local_release", True, None)
    assert (part.run.release_candidate, part.run.mode) == (True, "enforce")
    assert [stage.stage for stage in part.stages] == ["local_release.final"]

    manifest_path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["solve"]["measure_resolution"]["blocks"] = 3
    manifest_path.write_text(json.dumps(manifest))
    failures = module.check_candidate_dir(candidate, today=date(2026, 9, 4))
    assert failures == [
        "[uk_local_measure_resolution] engine resolved in 3 blocks without an "
        "exact pool representation; release posture is one block, or one block "
        "per clone recorded exact."
    ]
    results = CheckResultsV1.model_validate(
        json.loads((candidate / "local_release.check_results.json").read_text())
    )
    assert results.parts[0].stopped_at == "local_release.final"


def _relist(candidate: Path, part: str, document: dict | None) -> None:
    """Rewrite ``part``'s file as ``document`` and its listing to match, or,
    with ``document`` None, drop the listing."""

    import hashlib

    manifest_path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    key = f"{part}_check_results"
    if document is None:
        del manifest["outputs"][key]
    else:
        content = json.dumps(document).encode("utf-8")
        Path(manifest["outputs"][key]["path"]).write_bytes(content)
        manifest["outputs"][key]["sha256"] = hashlib.sha256(content).hexdigest()
        manifest["outputs"][key]["bytes"] = len(content)
    manifest_path.write_text(json.dumps(manifest))


def _overwrite_without_relisting(candidate: Path, part: str) -> None:
    manifest = json.loads((candidate / "rowwise_candidate_manifest.json").read_text())
    Path(manifest["outputs"][f"{part}_check_results"]["path"]).write_text("{}")


def _misrecord_size(candidate: Path, part: str) -> None:
    manifest_path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["outputs"][f"{part}_check_results"]["bytes"] += 1
    manifest_path.write_text(json.dumps(manifest))


#: One case for each way a build part file fails the pre-flight: what is done
#: to the candidate, and the failure it names.
_PART_FILE_FAILURES = {
    "not_listed": (
        lambda candidate: _relist(candidate, "local", None),
        "outputs.local_check_results is missing: the local part file is not listed.",
    ),
    "changed_since_listed": (
        lambda candidate: _overwrite_without_relisting(candidate, "calibration"),
        "calibration part file digest does not match "
        "outputs.calibration_check_results.sha256.",
    ),
    "size_misrecorded": (
        lambda candidate: _misrecord_size(candidate, "national"),
        "national part file size does not match outputs.national_check_results.bytes.",
    ),
    "stopped": (
        lambda candidate: _relist(
            candidate,
            "national",
            part_file_document("national", stopped_at="national.preflight"),
        ),
        "national part stopped at stage 'national.preflight'.",
    ),
    "not_a_release_candidate": (
        lambda candidate: _relist(
            candidate, "local", part_file_document("local", release_candidate=False)
        ),
        "local part did not run as a release candidate.",
    ),
    "skipped": (
        lambda candidate: _relist(
            candidate,
            "local_diagnostic",
            part_file_document("local_diagnostic", mode="skip"),
        ),
        "local_diagnostic part's checks were skipped.",
    ),
}


@pytest.mark.parametrize(
    ("change", "message"),
    list(_PART_FILE_FAILURES.values()),
    ids=list(_PART_FILE_FAILURES),
)
def test_preflight_reads_the_part_files(tmp_path: Path, change, message) -> None:
    """The build's four part files, listed in the manifest with their
    digests, each finished as a release candidate with every stage passed."""

    module = _load()
    candidate = _good_candidate(tmp_path)
    manifest = json.loads((candidate / "rowwise_candidate_manifest.json").read_text())
    assert {f"{part}_check_results" for part in BUILD_CHECK_PARTS} <= set(
        manifest["outputs"]
    )
    change(candidate)
    failures = module.check_candidate_dir(candidate, today=date(2026, 9, 4))
    assert message in failures, failures


def test_an_unsized_run_carries_no_refit_penalty(tmp_path: Path) -> None:
    module = _load()
    candidate = _good_candidate(tmp_path)
    manifest_path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["parameters"]["refit_l2"] = {"lambda": 0.01}
    manifest_path.write_text(json.dumps(manifest))
    failures = module.check_candidate_dir(candidate, today=date(2026, 9, 4))
    assert any("without a size request" in failure for failure in failures)


def _assignment(manifest: dict) -> dict:
    return manifest["geography"]["assignment"]


#: The household base geography check's entry in the candidate's part
#: (2.1 · 1's check ``uk_household_base_geography`` at the doctrine's K = 5,
#: 2.1 · 2), and the lead of its refusal.
_GEOGRAPHY_ENTRY = "[uk_local_household_base_geography] "
_LOCAL_GEOGRAPHY_LEAD = (
    "a local-area release builds only on a spine of K = 5 geographic clones "
    "whose geography binding is a release's (microcosm#931); "
)


def _binding_fails(failure: str) -> str:
    """The pre-flight's line for a binding that fails one field."""
    return (
        f"{_GEOGRAPHY_ENTRY}{_LOCAL_GEOGRAPHY_LEAD}the spine sidecar's binding "
        f"fails: {failure}."
    )


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (
            lambda m: _assignment(m).__setitem__("assignment", "legacy"),
            _binding_fails("assignment is not 'atomic'"),
        ),
        (
            lambda m: _assignment(m).__setitem__("identity", "household_id"),
            _binding_fails("identity is not 'geography_household_key'"),
        ),
        (
            lambda m: _assignment(m).__setitem__("definition_sha256", "F" * 64),
            _binding_fails("definition_sha256 is not a SHA-256 hex digest"),
        ),
        (
            lambda m: _assignment(m)["support_pins"][
                "uk_ni_data_zone_2021"
            ].__setitem__("sha256", "9" * 64),
            _binding_fails(
                "support_pins.uk_ni_data_zone_2021 is not the registered "
                "conditioned support"
            ),
        ),
        (
            lambda m: _assignment(m)["support_pins"][
                "uk_ew_output_area_2021"
            ].__setitem__("size_bytes", 1),
            _binding_fails(
                "support_pins.uk_ew_output_area_2021 is not the registered "
                "conditioned support"
            ),
        ),
        (
            lambda m: _assignment(m)["support_pins"].__setitem__(
                "uk_other_area_2021", {"sha256": "9" * 64, "size_bytes": 1}
            ),
            _binding_fails("support_pins names a system the register does not"),
        ),
        (
            lambda m: _assignment(m).__setitem__("geographic_clone_count", 7),
            _binding_fails("geographic_clone_count is not K = 5"),
        ),
        (
            lambda m: m.pop("geography"),
            _GEOGRAPHY_ENTRY
            + _LOCAL_GEOGRAPHY_LEAD
            + "the spine sidecar records no geography binding (a spine that "
            "runs no area draw writes none), and its geographic_clone_count is "
            "not K = 5.",
        ),
    ],
)
def test_preflight_requires_a_release_geography_binding(
    tmp_path: Path, mutate, needle: str
) -> None:
    """A release candidate's areas are its spine's (microcosm#931): the
    manifest's geography binding must be the identity-keyed atomic law, under
    a definition its digest names, on the conditioned supports the register
    lists, at the doctrine's 5 clones. The pre-flight refuses the legacy law,
    another identity or digest, a pin that is not the register's or a system
    it does not list, another K and a manifest with no binding, naming the
    field and never its value, as the failed entry
    ``uk_local_household_base_geography`` (2.1 · 2)."""
    candidate = _good_candidate(tmp_path)
    path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(path.read_text())
    mutate(manifest)
    path.write_text(json.dumps(manifest))
    failures = _load().check_candidate_dir(candidate, today=date(2026, 9, 4))
    assert needle in failures, failures
    assert not any("legacy" in line or "9" * 64 in line for line in failures)


def test_preflight_holds_the_binding_and_the_run_to_one_clone_count(
    tmp_path: Path,
) -> None:
    """geography.assignment.geographic_clone_count == parameters.n_clones == 5
    (microcosm#931): a run at another K fails on both, and a binding whose K
    is not the run's fails on the binding."""
    candidate = _good_candidate(tmp_path)
    path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(path.read_text())
    assert _assignment(manifest)["geographic_clone_count"] == 5
    manifest["parameters"]["n_clones"] = 7
    _assignment(manifest)["geographic_clone_count"] = 7
    path.write_text(json.dumps(manifest))
    failures = _load().check_candidate_dir(candidate, today=date(2026, 9, 4))
    assert _binding_fails("geographic_clone_count is not K = 5") in failures
    assert any("n_clones=7" in line for line in failures), failures


def test_preflight_refuses_the_base_support_register(
    tmp_path: Path, monkeypatch
) -> None:
    """Against sources.yaml itself (microcosm#931): pins equal to the base
    supports' are refused, since a release's areas are drawn on the
    conditioned ones, and pins equal to the conditioned supports' pass."""
    monkeypatch.setattr(country_adapter, "uk_atomic_support_register", _REAL_REGISTER)
    module = _load()

    def failures_with(label: str, pins: dict) -> list[str]:
        candidate = _good_candidate(tmp_path / label)
        path = candidate / "rowwise_candidate_manifest.json"
        manifest = json.loads(path.read_text())
        _assignment(manifest)["support_pins"] = pins
        path.write_text(json.dumps(manifest))
        return module.check_candidate_dir(candidate, today=date(2026, 9, 4))

    base = failures_with("base", _REAL_REGISTER())
    # One entry's message names every failure (2.1 · 2).
    (refused,) = [line for line in base if "support_pins" in line]
    assert refused.startswith(_GEOGRAPHY_ENTRY + _LOCAL_GEOGRAPHY_LEAD), base
    assert refused.count("support_pins.") == 3, base
    assert failures_with("conditioned", _REAL_REGISTER(conditioned=True)) == []


def test_preflight_reads_the_committed_support_register(
    tmp_path: Path, monkeypatch
) -> None:
    """Against sources.yaml itself the synthetic pins are not the register's."""
    monkeypatch.setattr(country_adapter, "uk_atomic_support_register", _REAL_REGISTER)
    candidate = _good_candidate(tmp_path)
    failures = _load().check_candidate_dir(candidate, today=date(2026, 9, 4))
    (refused,) = [line for line in failures if "support_pins" in line]
    assert refused.count("support_pins.") == 3, failures
    register = _REAL_REGISTER(conditioned=True)
    assert set(register) == set(synthetic_geography_binding()["support_pins"])
    assert all(
        len(row["sha256"]) == 64 and row["size_bytes"] > 0 for row in register.values()
    )


def test_env_check_names_the_mismatched_pins(tmp_path: Path) -> None:
    module = _load()
    pins = tmp_path / "pins.txt"
    spine = tmp_path / "spine.h5"
    spine.write_bytes(b"s")
    ladder = tmp_path / "ladder.npz"
    ladder.write_bytes(b"l")
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "consumer_facts.jsonl").write_text("{}\n")
    (ledger / "manifest.json").write_text("{}")
    import hashlib

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    pins.write_text(
        f"spine={sha(spine)} ladder={sha(ladder)} facts={sha(ledger / 'consumer_facts.jsonl')} manifest={sha(ledger / 'manifest.json')}\n"
    )
    assert (
        module.check_env(
            pins_path=pins, spine_h5=spine, ladder_npz=ladder, ledger_dir=ledger
        )
        == []
    )
    pins.write_text("spine=deadbeef ladder=x facts=y manifest=z\n")
    failures = module.check_env(
        pins_path=pins, spine_h5=spine, ladder_npz=ladder, ledger_dir=ledger
    )
    assert any("digest mismatch" in f for f in failures)


def test_env_check_needs_no_signing_key(tmp_path: Path, monkeypatch) -> None:
    """The local report is tied to the build by SHA-256, so no key is read."""

    monkeypatch.delenv("MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY", raising=False)
    module = _load()
    spine = tmp_path / "spine.h5"
    spine.write_bytes(b"s")
    ladder = tmp_path / "ladder.npz"
    ladder.write_bytes(b"l")
    ledger = tmp_path / "ledger"
    ledger.mkdir()
    (ledger / "consumer_facts.jsonl").write_text("{}\n")
    (ledger / "manifest.json").write_text("{}")
    import hashlib

    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    pins = tmp_path / "pins.txt"
    pins.write_text(
        f"spine={sha(spine)} ladder={sha(ladder)} "
        f"facts={sha(ledger / 'consumer_facts.jsonl')} "
        f"manifest={sha(ledger / 'manifest.json')}\n"
    )
    assert (
        module.check_env(
            pins_path=pins,
            spine_h5=spine,
            ladder_npz=ladder,
            ledger_dir=ledger,
        )
        == []
    )


def test_preflight_does_not_infer_tenure_success_from_ladder_uprating(tmp_path):
    candidate = _good_candidate(tmp_path)
    path = candidate / "rowwise_candidate_manifest.json"
    manifest = json.loads(path.read_text())
    tenure = manifest["census_household_uprating"]["tenure_cells"]
    tenure["holds"][0].update(
        {
            "applied": False,
            "eligible": False,
            "skipped": True,
            "from_period": None,
            "to_period": None,
            "reason": "missing_ladder_oa_vintage",
        }
    )
    tenure.update(
        {"applied": False, "cells": 0, "eligible_cells": 0, "skipped_cells": 1}
    )
    path.write_text(json.dumps(manifest))
    failures = _load().check_candidate_dir(candidate, today=date(2026, 9, 7))
    assert any(
        "A17" in failure and "skipped attempted" in failure for failure in failures
    )
    assert not any("A15" in failure for failure in failures)


def test_graph_built_manifest_passes_the_candidate_preflight(
    tmp_path: Path, monkeypatch
) -> None:
    """The graph driver's projected manifest is the schema the pre-flight reads.

    The build writes its own local battery report under the posture's
    ``*.local_gates.json`` name, bound to its Logbook attempt; nothing is
    written by hand.
    """

    pytest.importorskip("tables")
    from microcosm.build.logbook import load_spool_rows
    from test_support.microcosm_build.uk_full_build_cli import (
        STEM,
        graph_dense_bundle,
    )

    out = graph_dense_bundle(tmp_path, monkeypatch, "--release-candidate")
    module = _load()
    build_id = load_spool_rows(out / "logbook-spool")[0].build_id
    report = json.loads((out / f"{STEM}.local_gates.json").read_text())
    assert report["release_id"] == build_id and report["shippable"] is True
    manifest = json.loads((out / "rowwise_candidate_manifest.json").read_text())
    assert manifest["release_role"] == "dense"
    assert manifest["parameters"]["release_candidate"] is True
    assert module.check_candidate_dir(out, today=date(2026, 9, 4)) == []
    # The same projection is refused for what the pre-flight refuses: a size
    # run, or a run whose manifest lost its uprating receipt.
    manifest["census_household_uprating"]["applied"] = False
    (out / "rowwise_candidate_manifest.json").write_text(json.dumps(manifest))
    failures = module.check_candidate_dir(out, today=date(2026, 9, 4))
    assert any("A15" in line for line in failures)

from __future__ import annotations

import hashlib
import importlib
import json
import sys
from pathlib import Path

import pytest

from test_support.microcosm_build.published_target_surfaces import (
    published_national_build_ids,
    published_national_target_surfaces,
)
from test_support.paths import paths_for

_TEST_PATHS = paths_for("microcosm-build")


def _launcher_module():
    tools = _TEST_PATHS.repository / "tools"
    if str(tools) not in sys.path:
        sys.path.insert(0, str(tools))
    return importlib.import_module("build_us_exact_k_ladder_release")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _config_payload(
    *,
    pool_manifest_sha256: str = "a" * 64,
    requested_k: str | int = "N",
    release_id: str = "populace-us-2024-k8-fixture",
) -> dict[str, object]:
    return {
        "schema_version": 2,
        "pool": {
            "release_id": "fixture-publication",
            "manifest_sha256": pool_manifest_sha256,
        },
        "ladder": {"k": requested_k, "seed": 17, "pi_hi": 0.95},
        "targets": {
            "ledger_facts": "ledger",
            "ledger_facts_sha256": "b" * 64,
            "ledger_manifest_sha256": "c" * 64,
            "incumbent_diagnostics": "incumbent.json",
            "incumbent_diagnostics_sha256": "d" * 64,
            "target_names_sha256": "e" * 64,
            "target_values_sha256": "f" * 64,
        },
        "calibration": {
            "epochs": 3,
            "learning_rate": 0.02,
            "max_weight_ratio": 20.0,
            "l0_refit_lambda_share": 0.8,
            "l2_lambda": 0.0,
            "refit_l2_lambda": 0.0,
        },
        "release": {
            "id": release_id,
            "repo_id": "policyengine/populace-us",
        },
    }


def _write_config(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _incumbent_diagnostics_json(
    *, names_sha256: str = "e" * 64, values_sha256: str = "f" * 64
) -> str:
    """An earlier release's diagnostics whose full target-set hash matches no
    recorded value: the launcher compares only target names and values."""

    return json.dumps(
        {
            "target_surface": {
                "sha256": "0" * 64,
                "names_sha256": names_sha256,
                "values_sha256": values_sha256,
            }
        }
    )


def _pool_manifest_with_eight_households(_, **_kwargs) -> dict[str, object]:
    return {
        "publication_run_id": "fixture-publication",
        "agreement_gate": {"passed": True},
        "provenance_counts": {"household": {"rows": 8}},
    }


def test_config_requires_explicit_seed_and_ratified_k(tmp_path: Path) -> None:
    launcher = _launcher_module()
    missing_seed = _config_payload()
    del missing_seed["ladder"]["seed"]
    path = _write_config(tmp_path, missing_seed)

    with pytest.raises(ValueError, match=r"missing=\['seed'\]"):
        launcher._read_config(path)

    bad_k = _config_payload(requested_k=57_241)
    path = _write_config(tmp_path, bad_k)
    with pytest.raises(ValueError, match="exactly 'N', 57240, or 20000"):
        launcher._read_config(path)

    unpinned_retry = _config_payload()
    unpinned_retry["targets"]["ssi_take_up_prior_weight_basis"] = "ssi.json"
    path = _write_config(tmp_path, unpinned_retry)
    with pytest.raises(ValueError, match="and its SHA-256 pin"):
        launcher._read_config(path)


def test_config_schema_version_1_is_refused(tmp_path: Path) -> None:
    """Version 1 recorded the full target-set hash; version 2 records the
    target name and value hashes instead."""
    launcher = _launcher_module()
    payload = _config_payload()
    payload["schema_version"] = 1

    with pytest.raises(ValueError, match="schema_version must be 2, got 1") as refusal:
        launcher._read_config(_write_config(tmp_path, payload))

    # The refusal says how to update the config.
    message = str(refusal.value)
    assert "targets.target_names_sha256" in message
    assert "targets.target_values_sha256" in message
    assert "remove targets.target_surface_sha256" in message
    # The two hashes come from the current build's diagnostics file, not from
    # an incumbent diagnostics file the launcher no longer reads.
    assert "current build's calibration_diagnostics.json" in message
    assert "incumbent" not in message


#: The two keys of an incumbent diagnostics file a config named before the
#: comparison with the current build moved to promotion.
_INCUMBENT_KEYS = {
    "incumbent_diagnostics": "incumbent.json",
    "incumbent_diagnostics_sha256": "d" * 64,
}


@pytest.mark.parametrize("incumbent_key", sorted(_INCUMBENT_KEYS))
def test_a_config_naming_incumbent_diagnostics_is_refused(
    tmp_path: Path, incumbent_key: str
) -> None:
    """A config that still names an incumbent diagnostics file is refused with
    a message naming the key, before the check of the targets' keys."""
    launcher = _launcher_module()
    payload = _config_payload()
    targets = {
        key: value
        for key, value in payload["targets"].items()
        if key not in _INCUMBENT_KEYS
    }
    targets[incumbent_key] = _INCUMBENT_KEYS[incumbent_key]
    payload["targets"] = targets

    with pytest.raises(ValueError) as refusal:
        launcher._read_config(_write_config(tmp_path, payload))

    message = str(refusal.value)
    assert f"targets.{incumbent_key}" in message
    assert "no longer reads an incumbent diagnostics file" in message
    assert "comparison with the current build is made at promotion" in message
    assert "delete" in message
    assert "keys do not match schema" not in message


@pytest.mark.parametrize(
    "recorded_hash", ("target_names_sha256", "target_values_sha256")
)
def test_config_requires_both_recorded_target_hashes(
    tmp_path: Path, recorded_hash: str
) -> None:
    launcher = _launcher_module()
    payload = _config_payload()
    del payload["targets"][recorded_hash]

    with pytest.raises(ValueError, match=rf"missing=\['{recorded_hash}'\]"):
        launcher._read_config(_write_config(tmp_path, payload))


def test_config_rejects_k_larger_than_manifest_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _launcher_module()
    manifest = tmp_path / "pool.manifest.json"
    manifest.write_text("fixture", encoding="utf-8")
    config = launcher._read_config(
        _write_config(
            tmp_path,
            _config_payload(
                pool_manifest_sha256=_sha256(manifest),
                requested_k=57_240,
                release_id="populace-us-2024-k57240-fixture",
            ),
        )
    )
    monkeypatch.setattr(
        launcher,
        "load_simulation_ready_us_multispine_pool_manifest",
        lambda _, **_kwargs: {
            "publication_run_id": "fixture-publication",
            "agreement_gate": {"passed": True},
            "provenance_counts": {"household": {"rows": 50_000}},
        },
    )

    with pytest.raises(ValueError, match="k=57240 exceeds the pool size 50000"):
        launcher._validate_pins_and_resolve_k(
            config=config,
            pool_manifest_path=manifest,
        )


def test_pool_manifest_sha_pin_is_checked_on_loaded_bytes(tmp_path: Path) -> None:
    launcher = _launcher_module()
    manifest = tmp_path / "pool.manifest.json"
    manifest.write_text("fixture", encoding="utf-8")
    config = launcher._read_config(
        _write_config(tmp_path, _config_payload(pool_manifest_sha256="a" * 64))
    )
    with pytest.raises(ValueError, match="Pool manifest SHA-256 mismatch"):
        launcher._validate_pins_and_resolve_k(
            config=config,
            pool_manifest_path=manifest,
        )


def test_n_resolves_to_realized_pool_size_with_valid_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _launcher_module()
    manifest = tmp_path / "pool.manifest.json"
    manifest.write_text("fixture", encoding="utf-8")
    (tmp_path / "ledger").mkdir()
    incumbent = tmp_path / "incumbent.json"
    incumbent.write_text(
        _incumbent_diagnostics_json(),
        encoding="utf-8",
    )
    payload = _config_payload(pool_manifest_sha256=_sha256(manifest))
    payload["targets"]["incumbent_diagnostics_sha256"] = _sha256(incumbent)
    config = launcher._read_config(_write_config(tmp_path, payload))
    validated_manifest = {
        "publication_run_id": "fixture-publication",
        "agreement_gate": {"passed": True},
        "provenance_counts": {"household": {"rows": 8}},
    }

    def fake_load_manifest(_, *, expected_manifest_sha256):
        assert expected_manifest_sha256 == config.pool_manifest_sha256
        return validated_manifest

    monkeypatch.setattr(
        launcher,
        "load_simulation_ready_us_multispine_pool_manifest",
        fake_load_manifest,
    )

    k, observed_manifest = launcher._validate_pins_and_resolve_k(
        config=config,
        pool_manifest_path=manifest,
    )

    assert k == 8
    assert observed_manifest is validated_manifest


@pytest.mark.parametrize(
    ("bad_pin", "message"),
    (
        ("incumbent_sha", "Incumbent diagnostics SHA-256 mismatch"),
        ("target_names", r"names_sha256 differs: recorded 1{64}, incumbent e{64}"),
        ("target_values", r"values_sha256 differs: recorded 1{64}, incumbent f{64}"),
        (
            "incumbent_without_values",
            r"target_surface\.values_sha256 must be 64 lowercase hexadecimal",
        ),
        (
            "incumbent_with_uppercase_names",
            r"target_surface\.names_sha256 must be 64 lowercase hexadecimal",
        ),
        (
            "incumbent_with_short_values",
            r"target_surface\.values_sha256 must be 64 lowercase hexadecimal",
        ),
        ("ssi_prior_basis", "prior-weight basis SHA-256 mismatch"),
    ),
)
def test_incumbent_and_target_surface_pins_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bad_pin: str,
    message: str,
) -> None:
    launcher = _launcher_module()
    manifest = tmp_path / "pool.manifest.json"
    manifest.write_text("fixture", encoding="utf-8")
    (tmp_path / "ledger").mkdir()
    incumbent = tmp_path / "incumbent.json"
    incumbent.write_text(
        _incumbent_diagnostics_json(),
        encoding="utf-8",
    )
    payload = _config_payload(pool_manifest_sha256=_sha256(manifest))
    payload["targets"]["incumbent_diagnostics_sha256"] = _sha256(incumbent)
    prior_basis = tmp_path / "ssi.json"
    prior_basis.write_text("{}", encoding="utf-8")
    if bad_pin == "incumbent_sha":
        payload["targets"]["incumbent_diagnostics_sha256"] = "d" * 64
    elif bad_pin == "target_names":
        payload["targets"]["target_names_sha256"] = "1" * 64
    elif bad_pin == "target_values":
        payload["targets"]["target_values_sha256"] = "1" * 64
    elif bad_pin.startswith("incumbent_with"):
        incumbent_surfaces = {
            "incumbent_without_values": {"names_sha256": "e" * 64},
            "incumbent_with_uppercase_names": {
                "names_sha256": "E" * 64,
                "values_sha256": "f" * 64,
            },
            "incumbent_with_short_values": {
                "names_sha256": "e" * 64,
                "values_sha256": "f" * 63,
            },
        }
        incumbent.write_text(
            json.dumps({"target_surface": incumbent_surfaces[bad_pin]}),
            encoding="utf-8",
        )
        payload["targets"]["incumbent_diagnostics_sha256"] = _sha256(incumbent)
    else:
        payload["targets"]["ssi_take_up_prior_weight_basis"] = "ssi.json"
        payload["targets"]["ssi_take_up_prior_weight_basis_sha256"] = "1" * 64
    config = launcher._read_config(_write_config(tmp_path, payload))
    monkeypatch.setattr(
        launcher,
        "load_simulation_ready_us_multispine_pool_manifest",
        lambda _, **_kwargs: {
            "publication_run_id": "fixture-publication",
            "agreement_gate": {"passed": True},
            "provenance_counts": {"household": {"rows": 8}},
        },
    )

    with pytest.raises(ValueError, match=message) as refusal:
        launcher._validate_pins_and_resolve_k(
            config=config,
            pool_manifest_path=manifest,
        )
    if bad_pin.startswith(("target_", "incumbent_with")):
        # A refusal of the earlier release's target hashes names its file.
        assert str(incumbent) in str(refusal.value)


def test_launcher_arguments_are_accepted_by_the_house_builder_parser(
    tmp_path: Path,
) -> None:
    launcher = _launcher_module()
    payload = _config_payload(
        requested_k=20_000,
        release_id="populace-us-2024-k20000-fixture",
    )
    payload["targets"]["ssi_take_up_prior_weight_basis"] = "ssi.json"
    payload["targets"]["ssi_take_up_prior_weight_basis_sha256"] = "1" * 64
    config = launcher._read_config(_write_config(tmp_path, payload))

    argv = launcher._builder_argv(
        config=config,
        pool_manifest=tmp_path / "pool.manifest.json",
        out=tmp_path / "out",
        k=20_000,
    )
    parsed = launcher.fiscal_release._parse_args(argv)

    assert parsed.exact_k == 20_000
    assert parsed.seed == 17
    assert parsed.frozen_target_names_sha256 == "e" * 64
    assert parsed.frozen_target_values_sha256 == "f" * 64
    assert parsed.pool_release_id == "fixture-publication"
    assert parsed.release_id == "populace-us-2024-k20000-fixture"
    # An exact-count build stages like any other build (microcosm#933).
    assert parsed.no_staging is False
    assert parsed.ssi_take_up_prior_weight_basis == tmp_path / "ssi.json"
    assert parsed.ssi_take_up_prior_weight_basis_sha256 == "1" * 64
    # Neither tool reads an incumbent diagnostics file.
    assert not hasattr(parsed, "incumbent_diagnostics")
    assert not hasattr(parsed, "incumbent_diagnostics_sha256")


def test_launcher_delegates_to_house_builder_and_never_publishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launcher = _launcher_module()
    manifest = tmp_path / "pool.manifest.json"
    manifest.write_text("fixture", encoding="utf-8")
    config_path = _write_config(
        tmp_path,
        _config_payload(pool_manifest_sha256=_sha256(manifest)),
    )
    monkeypatch.setattr(
        launcher,
        "_validate_pins_and_resolve_k",
        lambda **_: (8, {}),
    )
    captured: list[str] = []

    def fake_builder(argv):
        captured.extend(argv)
        return None

    result = launcher.launch(
        pool_manifest=manifest,
        config_path=config_path,
        out=tmp_path / "out",
        release_builder=fake_builder,
    )

    from microcosm.data.build_folder_manifests import publication_commands

    assert captured[captured.index("--exact-k") + 1] == "N"
    assert captured[captured.index("--seed") + 1] == "17"
    assert captured[captured.index("--frozen-target-names-sha256") + 1] == "e" * 64
    assert captured[captured.index("--frozen-target-values-sha256") + 1] == "f" * 64
    # The build is compared with the current build at promotion, so the
    # launcher passes no incumbent diagnostics file.
    assert "--incumbent-diagnostics" not in captured
    assert "--incumbent-diagnostics-sha256" not in captured
    assert "--no-staging" not in captured
    assert captured[captured.index("--pool-manifest-sha256") + 1] == _sha256(manifest)
    assert captured[captured.index("--release-id") + 1] == "populace-us-2024-k8-fixture"
    # An exact-k run is a build of the national release (microcosm#1570): the
    # build keeps its ID and the release directory is named after the release.
    release_dir = tmp_path / "out" / "releases" / "microcosm-us-2024-national"
    artifact_root = tmp_path / "out" / "artifacts"
    assert result["release"] == "microcosm-us-2024-national"
    assert result["build"] == "populace-us-2024-k8-fixture"
    # A build has no tier: its own files are in build/, and certification
    # places it in the national release, since an exact-k build is never
    # evidence (microcosm#1585 item 11).
    assert result["build_dir"] == str(tmp_path / "out" / "build")
    assert result["release_dir"] == str(release_dir)
    assert result["artifact_root"] == str(artifact_root)
    # The build is not certified: the receipt carries the command that
    # certifies it (microcosm#1585 item 11, PR 4a).
    assert result["certified"] is False
    assert result["certify_command"].endswith(
        f"tools/certify_build.py {tmp_path / 'out'}"
    )
    # The launcher neither publishes the build nor makes it current: it prints
    # the commands that do, and says what promoting does.
    assert result["automatic_publish"] is False
    assert result["makes_current"] is False
    commands = publication_commands(
        release_dir, repo_id="policyengine/populace-us", artifact_root=artifact_root
    )
    assert result["publish_command"] == commands["publish_command"]
    assert result["promote_command"] == commands["promote_command"]
    assert "US default" in result["promotion"]
    assert "microcosm-us-2024-national" in result["promotion"]
    for command in (result["publish_command"], result["promote_command"]):
        assert "publish_release.sh" not in command
        assert "--tag-only" not in command
    assert "publish_argv" not in result
    assert json.loads((tmp_path / "out" / "package_result.json").read_text()) == (
        result
    )


def test_pool_release_id_must_match_authenticated_manifest_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher = _launcher_module()
    manifest = tmp_path / "pool.manifest.json"
    manifest.write_text("fixture", encoding="utf-8")
    (tmp_path / "ledger").mkdir()
    incumbent = tmp_path / "incumbent.json"
    incumbent.write_text(
        _incumbent_diagnostics_json(),
        encoding="utf-8",
    )
    payload = _config_payload(pool_manifest_sha256=_sha256(manifest))
    payload["pool"]["release_id"] = "invented-pool-release"
    payload["targets"]["incumbent_diagnostics_sha256"] = _sha256(incumbent)
    config = launcher._read_config(_write_config(tmp_path, payload))
    monkeypatch.setattr(
        launcher,
        "load_simulation_ready_us_multispine_pool_manifest",
        lambda _, **_kwargs: {
            "publication_run_id": "fixture-publication",
            "agreement_gate": {"passed": True},
            "provenance_counts": {"household": {"rows": 8}},
        },
    )

    with pytest.raises(
        ValueError,
        match="PoolReleaseIdentityMismatchError: configured pool release id",
    ):
        launcher._validate_pins_and_resolve_k(
            config=config,
            pool_manifest_path=manifest,
        )


def test_an_exact_count_build_stages_under_its_build_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A version 2 staging run writes no pointer file, so an exact-count build
    stages in a run of its own, named for its build, and publishes nothing."""
    from microcosm.build.staging_v2 import validate_staging_bundle
    from microcosm.build.telemetry_emitter import TelemetryRun
    from test_support.microcosm_build.telemetry import FakeTelemetryEmitter

    launcher = _launcher_module()
    payload = _config_payload(
        requested_k=20_000,
        release_id="populace-us-2024-k20000-fixture",
    )
    config = launcher._read_config(_write_config(tmp_path, payload))
    monkeypatch.setenv("POPULACE_STAGING_REPO_ID", "fixture/staging")
    argv = launcher._builder_argv(
        config=config,
        pool_manifest=tmp_path / "pool.manifest.json",
        out=tmp_path / "out",
        k=20_000,
    )
    parsed = launcher.fiscal_release._parse_args(argv)
    emitter = FakeTelemetryEmitter(
        TelemetryRun(config.release_id, "US", "us_fiscal_refresh")
    )

    progress = launcher.fiscal_release._build_progress(
        parsed,
        release_root=tmp_path / "out",
        release_id=config.release_id,
        emitter=emitter,
    )
    progress.complete()

    assert parsed.no_staging is False
    assert progress.run_id == config.release_id
    documents = validate_staging_bundle(tmp_path / "out" / "staging", config.release_id)
    assert documents["run_manifest"]["candidate_id"] == config.release_id
    assert {request.repository for request in emitter.client.run_file_requests} == {
        "fixture/staging"
    }
    assert emitter.client.release_requests == []


def test_the_launcher_passes_an_explicit_staging_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exact-count builds stage by default; --no-staging still opts one out."""
    launcher = _launcher_module()
    manifest = tmp_path / "pool.manifest.json"
    manifest.write_text("fixture", encoding="utf-8")
    config_path = _write_config(
        tmp_path,
        _config_payload(pool_manifest_sha256=_sha256(manifest)),
    )
    monkeypatch.setattr(launcher, "_validate_pins_and_resolve_k", lambda **_: (8, {}))
    argv = [
        "--pool-manifest",
        str(manifest),
        "--config",
        str(config_path),
        "--out",
        str(tmp_path / "out"),
    ]
    assert getattr(launcher._parse_args(argv), "no_staging", None) is False
    parsed = launcher._parse_args([*argv, "--no-staging"])
    assert getattr(parsed, "no_staging", None) is True
    captured: list[str] = []

    try:
        launcher.launch(
            pool_manifest=manifest,
            config_path=config_path,
            out=tmp_path / "out",
            release_builder=captured.extend,
            no_staging=True,
        )
    except TypeError:
        pytest.fail("the launcher cannot pass --no-staging to the build")

    assert captured.count("--no-staging") == 1


@pytest.mark.parametrize("build", published_national_build_ids())
def test_published_national_diagnostics_pass_the_launchers_target_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, build: str
) -> None:
    """A config recording a published build's target names and values accepts
    that build's diagnostics file as the earlier release."""
    launcher = _launcher_module()
    published_surface = published_national_target_surfaces()[build]
    manifest = tmp_path / "pool.manifest.json"
    manifest.write_text("fixture", encoding="utf-8")
    (tmp_path / "ledger").mkdir()
    incumbent = tmp_path / "incumbent.json"
    incumbent.write_text(
        json.dumps({"target_surface": dict(published_surface)}), encoding="utf-8"
    )
    payload = _config_payload(pool_manifest_sha256=_sha256(manifest))
    payload["targets"]["incumbent_diagnostics_sha256"] = _sha256(incumbent)
    payload["targets"]["target_names_sha256"] = published_surface["names_sha256"]
    payload["targets"]["target_values_sha256"] = published_surface["values_sha256"]
    config = launcher._read_config(_write_config(tmp_path, payload))
    monkeypatch.setattr(
        launcher,
        "load_simulation_ready_us_multispine_pool_manifest",
        _pool_manifest_with_eight_households,
    )

    resolved_k, _ = launcher._validate_pins_and_resolve_k(
        config=config,
        pool_manifest_path=manifest,
    )

    assert resolved_k == 8

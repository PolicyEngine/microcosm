"""Synthetic publication callers and real constructors; no build or service."""

# ruff: noqa: F811
# Imported pytest fixtures are requested by argument name.

import hashlib
import json

import pytest

from microcosm.build import release_publication
from microcosm.build.spec_release_assembly import spec_release_manifests
from microcosm.data import contract
from microcosm.data.build_checks import _record_build_checks
from microcosm.data.release import prepare_build_folder_release
from microcosm.data.transport_evidence import (
    EVIDENCE_FIELD,
    MEASUREMENT_ONLY_DONOR_FILLS,
    PROVENANCE_FIELD,
    PUBLICATION_PROFILE_CHOICES,
    PUBLICATION_PROFILE_FORMAT,
    PUBLICATION_PROFILE_NAME,
)
from microcosm.frame.transport import (
    DONOR_PROFILE_CHOICES,
    DONOR_PROFILE_FORMAT,
    DonorProfile,
)
from microcosm.graph import (
    Graph,
    Node,
    Owned,
    SourceRef,
    StructuralDelta,
    graph_to_json,
)
from test_support.microcosm_build.emitter import FakeEmitterClient
from test_support.microcosm_data.release import (
    BE_FIXTURE_REPO_ID,
    _as_be_build_folder_release,
    artifact_root,  # noqa: F401
    release_dir,  # noqa: F401
)
from test_support.microcosm_data.transport_evidence import (
    add_evidence,
    profile_receipt,
    read_manifests,
    write_evidence,
    write_manifests,
)


def test_profile_summary_uses_the_real_canonical_profile_digest():
    summary = profile_receipt()
    profile = DonorProfile(
        name=summary["profile"],
        version=summary["version"],
        donor_sha256=summary["donor_sha256"],
        choices=summary["choices"],
    )
    assert summary["document_sha256"] == profile.sha256
    assert summary["format"] == json.loads(profile.canonical_text)["format"]


def test_publication_policy_matches_supported_reader_choices_without_prohibited_fills():
    assert PUBLICATION_PROFILE_FORMAT == DONOR_PROFILE_FORMAT
    for version, allowed in PUBLICATION_PROFILE_CHOICES.items():
        reader_choices = DONOR_PROFILE_CHOICES[(PUBLICATION_PROFILE_NAME, version)]
        assert dict(allowed) == {
            field: tuple(
                value
                for value in values
                if (field, value) not in MEASUREMENT_ONLY_DONOR_FILLS
            )
            for field, values in reader_choices.items()
        }


def test_real_manifest_constructor_to_preflight_with_draft_receipt(
    release_dir, monkeypatch
):  # noqa: F811
    """Receipt injection is explicit: the current assembler is not its producer."""
    directory = _as_be_build_folder_release(release_dir)
    original, built = read_manifests(directory)
    artifacts = original["artifacts"]
    diagnostics = json.loads((directory / "calibration_diagnostics.json").read_text())
    build_manifest, manifest = spec_release_manifests(
        country="be",
        release=directory.name,
        build=original["build"],
        repository=BE_FIXTURE_REPO_ID,
        code=built["code"],
        runtime={"python": "3.14.0", "microcosm-data": "0.1.0"},
        period=2025,
        dataset_filename=built["dataset"]["filename"],
        dataset_sha256=built["dataset"]["sha256"],
        calibration_filename=built["calibration"]["filename"],
        calibration_sha256=built["calibration"]["sha256"],
        weight_entity="household",
        diagnostics_sha256=artifacts["calibration_diagnostics"]["sha256"],
        target_surface=diagnostics["target_surface"],
        target_registry=diagnostics["target_registry"],
        added_files={
            key: (entry["path"], entry["sha256"])
            for key, entry in artifacts.items()
            if entry["role"]
            not in {"dataset", "calibration_weights", "calibration_diagnostics"}
        },
        gate_outcomes={"fixture.gate": "pass"},
        tier="certified",
        chronicle={"commit": "a" * 40},
        spec_resource_hashes={},
        run={"key": "synthetic-run", "finished_at": "2026-01-01T00:00:00Z"},
        created_at="2026-01-01T00:00:00Z",
        check_parts={"build": "b" * 64, "national_release": "c" * 64},
    )
    assert EVIDENCE_FIELD not in manifest  # Producer integration remains #2039.
    add_evidence(manifest, build_manifest)
    selected = profile_receipt()
    profile = DonorProfile(
        name=selected["profile"],
        version=selected["version"],
        donor_sha256=selected["donor_sha256"],
        choices=selected["choices"],
    )
    graph = Graph(
        country="be",
        sources=(SourceRef("fixture", "synthetic@1"),),
        nodes=(
            Node(
                id=selected["node_id"],
                kernel="transport.create@2",
                sources=("fixture",),
                outputs=(Owned("person", "age", "float64"),),
                structural=StructuralDelta.CREATE,
                params={"donor_profile": profile.canonical_text},
            ),
        ),
    )
    serialized = graph_to_json(graph).encode("utf-8")
    node = json.loads(serialized)["nodes"][0]
    receipt = manifest[EVIDENCE_FIELD]["profiles"][0]
    assert node["id"] == receipt["node_id"]
    document = node["params"]["donor_profile"].encode("utf-8")
    assert hashlib.sha256(document).hexdigest() == receipt["document_sha256"]
    graph_digest = hashlib.sha256(serialized).hexdigest()
    manifest[EVIDENCE_FIELD]["graph_sha256"] = graph_digest
    build_manifest[PROVENANCE_FIELD]["graph_sha256"] = graph_digest
    write_manifests(directory, manifest, build_manifest)
    monkeypatch.setattr(
        contract, "TRANSPORT_DONOR_EVIDENCE_RELEASES", frozenset({directory.name})
    )
    prepared = prepare_build_folder_release(directory)
    assert prepared.build == original["build"]
    assert "graph.json" not in {item.name for item in prepared.files}


@pytest.mark.parametrize("missing", [True, False])
def test_preflight_and_upload_refuse_before_handover_on_every_retry(
    release_dir, monkeypatch, capsys, missing
):  # noqa: F811
    directory = _as_be_build_folder_release(release_dir)
    monkeypatch.setattr(
        contract, "TRANSPORT_DONOR_EVIDENCE_RELEASES", frozenset({directory.name})
    )
    # No network, process launch, compatibility simulation or real emitter.
    monkeypatch.setattr(release_publication, "_repository_files", lambda _repo: [])
    monkeypatch.setattr(
        release_publication,
        "_simulate_upload",
        lambda _prepared: pytest.fail("invalid evidence reached simulation"),
    )
    if not missing:
        write_evidence(directory, fill="draw_from_paying_renters")
    _record_build_checks(directory, command="synthetic-fixture", overrides=[])
    client = FakeEmitterClient()
    for _ in range(2):
        assert release_publication.main([str(directory), "--preflight-only"]) == 1
        assert EVIDENCE_FIELD in capsys.readouterr().err
        with pytest.raises(ValueError, match=EVIDENCE_FIELD):
            release_publication.publish_release_build(directory, client=client)
        assert client.release_requests == []

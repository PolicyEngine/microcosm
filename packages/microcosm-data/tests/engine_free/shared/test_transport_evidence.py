"""Publication-only donor evidence, with synthetic bytes and manual receipts."""

# ruff: noqa: F811
# Imported pytest fixtures are requested by argument name.

from copy import deepcopy

import pytest

from microcosm.data import contract, release
from microcosm.data.build_checks import _record_build_checks
from microcosm.data.build_folder_manifests import rewrite_release_dir
from microcosm.data.transport_evidence import (
    EVIDENCE_FIELD,
    PROVENANCE_FIELD,
    validate_transport_donor_evidence,
)
from test_support.microcosm_data.build_folders import BE_RELEASE_IDS
from test_support.microcosm_data.release import (
    _as_be_build_folder_release,
    _as_uk_national_build_folder_release,
    _as_us_national_build_folder_release,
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

from .test_release import _microcosm_named_artifacts


@pytest.fixture
def documents():
    dataset = {"path": "synthetic.h5", "sha256": "b" * 64, "role": "dataset"}
    manifest = {
        "release": "synthetic-transport",
        "build": "synthetic-build",
        "artifacts": {"population": dataset},
    }
    build_manifest = {
        "release": manifest["release"],
        "build": manifest["build"],
        "dataset": {"filename": dataset["path"], "sha256": dataset["sha256"]},
    }
    add_evidence(manifest, build_manifest)
    return manifest, build_manifest


def check(documents):
    validate_transport_donor_evidence(
        *documents,
        release="synthetic-transport",
        build="synthetic-build",
        required=True,
    )


@pytest.mark.parametrize("version", [1, 2, 3])
def test_complete_bound_receipt(documents, version):
    selected = [profile_receipt(version=version)]
    documents[0][EVIDENCE_FIELD]["profiles"] = selected
    documents[1][PROVENANCE_FIELD]["profiles"] = deepcopy(selected)
    check(documents)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("schema_version", True, "unsupported schema_version"),
        ("schema_version", 2, "unsupported schema_version"),
        ("check_version", 2, "unsupported check_version"),
        ("check_version", "1", "unsupported check_version"),
        ("result", "fail", "did not pass"),
        ("release", "another-release", "exact release/build"),
        ("build", "another-build", "exact release/build"),
        ("graph_sha256", "A" * 64, "lowercase SHA-256"),
        ("graph_sha256", "a" * 63, "lowercase SHA-256"),
        ("profiles", [], "selected profile receipts"),
        ("profiles", None, "selected profile receipts"),
        ("dataset", {"path": "other.h5", "sha256": "b" * 64}, "exact exported dataset"),
        (
            "dataset",
            {"path": "synthetic.h5", "sha256": "c" * 64},
            "exact exported dataset",
        ),
    ],
)
def test_malformed_or_mismatched_receipt(documents, field, value, reason):
    documents[0][EVIDENCE_FIELD][field] = value
    with pytest.raises(ValueError, match=reason):
        check(documents)


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "check_version",
        "result",
        "release",
        "build",
        "dataset",
        "graph_sha256",
        "profiles",
    ],
)
def test_every_evidence_field_is_required(documents, field):
    del documents[0][EVIDENCE_FIELD][field]
    with pytest.raises(ValueError, match="exactly"):
        check(documents)


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("document_sha256", "c" * 64, "does not bind"),
        ("donor_sha256", "bad", "lowercase SHA-256"),
        ("version", True, "positive integer"),
        ("version", 99, "unsupported profile"),
        ("format", "unknown-format", "unsupported profile"),
        ("profile", "unknown-profile", "unsupported profile"),
        ("node_id", "", "nonempty string"),
        ("choices", {}, "nonempty object"),
        ("choices", {"zero_rent_in_rented_tenure": False}, "nonempty string"),
    ],
)
def test_selected_profile_schema(documents, field, value, reason):
    documents[0][EVIDENCE_FIELD]["profiles"][0][field] = value
    with pytest.raises(ValueError, match=reason):
        check(documents)


def test_profile_choices_must_hash_to_selected_document(documents):
    documents[0][EVIDENCE_FIELD]["profiles"][0]["choices"]["blank_full_time_study"] = (
        "refuse"
    )
    with pytest.raises(ValueError, match="does not bind its profile choices"):
        check(documents)


@pytest.mark.parametrize("change", ["missing", "unknown", "invalid"])
def test_profile_choice_inventory_is_closed(documents, change):
    choices = documents[0][EVIDENCE_FIELD]["profiles"][0]["choices"]
    if change == "missing":
        del choices["zero_rent_in_rented_tenure"]
    elif change == "unknown":
        choices["another_fill"] = "keep_zero"
    else:
        choices["zero_rent_in_rented_tenure"] = "unknown_choice"
    with pytest.raises(ValueError, match="missing or unsupported profile choices"):
        check(documents)


def test_prohibited_profile_refuses_even_with_matching_digest_and_pass(documents):
    add_evidence(*documents, fill="draw_from_paying_renters")
    with pytest.raises(ValueError, match="prohibited measurement-only"):
        check(documents)


@pytest.mark.parametrize("where", [EVIDENCE_FIELD, PROVENANCE_FIELD])
def test_duplicate_selected_nodes_refuse(documents, where):
    record = documents[0][where] if where == EVIDENCE_FIELD else documents[1][where]
    record["profiles"].append(deepcopy(record["profiles"][0]))
    with pytest.raises(ValueError, match="repeats a selected node"):
        check(documents)


@pytest.mark.parametrize(
    "change", ["graph", "selection", "missing", "receipt", "dataset"]
)
def test_build_provenance_cannot_contradict_evidence(documents, change):
    manifest, built = documents
    if change == "graph":
        built[PROVENANCE_FIELD]["graph_sha256"] = "c" * 64
    elif change == "selection":
        built[PROVENANCE_FIELD]["profiles"][0]["node_id"] = "another.create"
    elif change == "missing":
        del built[PROVENANCE_FIELD]
    elif change == "receipt":
        built[EVIDENCE_FIELD] = {**manifest[EVIDENCE_FIELD], "result": "fail"}
    else:
        built["dataset"]["sha256"] = "c" * 64
    with pytest.raises(ValueError, match="transport_donor"):
        check(documents)


@pytest.mark.parametrize(
    "release_type", ["compatibility_recertification", "source_enrichment"]
)
def test_no_inherited_pass_without_verified_parent_protocol(documents, release_type):
    documents[0]["release_type"] = release_type
    with pytest.raises(ValueError, match="verified parent evidence"):
        check(documents)


@pytest.mark.parametrize("release_id", BE_RELEASE_IDS)
def test_legacy_graphless_be_preflight_stays_valid(release_dir, release_id):  # noqa: F811
    directory = _as_be_build_folder_release(release_dir, release=release_id)
    assert EVIDENCE_FIELD not in read_manifests(directory)[0]
    assert release.prepare_build_folder_release(directory).release == release_id


@pytest.mark.parametrize("country", ["us", "uk"])
def test_graphless_us_uk_preflight_stays_valid(
    release_dir, artifact_root, country, monkeypatch
):  # noqa: F811
    # These publisher fixtures are retargeted byte stubs, as in test_release;
    # their country/data checks have separate coverage. Keep the new gate real.
    monkeypatch.setattr(release, "validate_release_dir", lambda _path, **_kw: [])
    if country == "us":
        directory = _as_us_national_build_folder_release(release_dir)
        root = _microcosm_named_artifacts(artifact_root)
    else:
        directory = _as_uk_national_build_folder_release(release_dir)
        root = artifact_root
    assert release.prepare_build_folder_release(directory, artifact_root=root)


def test_manual_graph_bearing_be_preflight(release_dir):  # noqa: F811
    directory = _as_be_build_folder_release(release_dir)
    write_evidence(directory)
    prepared = release.prepare_build_folder_release(directory)
    assert not {"graph.json", "donor_profile.json"} & {f.name for f in prepared.files}


@pytest.mark.parametrize("checked", [False, True])
def test_contract_identity_requires_evidence_despite_folder_claims(
    release_dir, monkeypatch, checked
):  # noqa: F811
    directory = _as_be_build_folder_release(release_dir)
    monkeypatch.setattr(
        contract, "TRANSPORT_DONOR_EVIDENCE_RELEASES", frozenset({directory.name})
    )
    manifest, built = read_manifests(directory)
    built.update({"uses_transport": False, "profiles": []})
    write_manifests(directory, manifest, built)
    if checked:
        _record_build_checks(directory, command="synthetic-fixture", overrides=[])
        assert release.publication_refusal(directory) is None
    with pytest.raises(ValueError, match="transport_donor_evidence"):
        release.prepare_build_folder_release(directory)


def test_legacy_present_evidence_cannot_be_ignored_on_retry(release_dir):  # noqa: F811
    directory = _as_be_build_folder_release(release_dir)
    write_evidence(directory, fill="draw_from_paying_renters")
    _record_build_checks(
        directory, command=release.BUILD_FOLDER_PUBLICATION_COMMAND, overrides=[]
    )
    for _ in range(2):
        with pytest.raises(ValueError, match="prohibited"):
            release.prepare_build_folder_release(directory)
    write_evidence(directory)
    assert release.prepare_build_folder_release(directory)


def test_stripping_release_receipt_leaves_provenance_refusal(release_dir):  # noqa: F811
    directory = _as_be_build_folder_release(release_dir)
    write_evidence(directory)
    manifest, built = read_manifests(directory)
    del manifest[EVIDENCE_FIELD]
    write_manifests(directory, manifest, built)
    with pytest.raises(ValueError, match="receipt") as error:
        release.prepare_build_folder_release(directory)
    assert "required for this publication" not in str(error.value)


def test_changed_export_is_refused_before_evidence(release_dir):  # noqa: F811
    directory = _as_be_build_folder_release(release_dir)
    # Both checks would fail. Reversing their order would report the fill.
    write_evidence(directory, fill="draw_from_paying_renters")
    manifest, _ = read_manifests(directory)
    (directory / manifest[EVIDENCE_FIELD]["dataset"]["path"]).write_bytes(
        b"changed synthetic bytes"
    )
    with pytest.raises(ValueError, match="sha256"):
        release.prepare_build_folder_release(directory)


def test_layout_rewrite_cannot_rebind_copied_evidence(release_dir):  # noqa: F811
    directory = _as_be_build_folder_release(release_dir)
    write_evidence(directory)
    manifest, built = read_manifests(directory)
    # Give the layout writer its supported tagged input, retaining the receipt.
    old_build = manifest.pop("build")
    del manifest["release"]
    manifest["build"] = {"build_id": old_build}
    del built["release"]
    built["build_id"] = built.pop("build")
    write_manifests(directory, manifest, built)
    rewrite_release_dir(directory, build="synthetic-recertified-build")
    with pytest.raises(ValueError, match="exact release/build"):
        release.prepare_build_folder_release(directory)

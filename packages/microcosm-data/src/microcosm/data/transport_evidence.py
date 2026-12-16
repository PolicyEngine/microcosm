"""Draft publication consumer for transport donor-profile evidence (#2043).

This checks a producer's claims and their binding to the exported bytes, not
execution. The producer must verify the graph and complete CREATE receipts
before writing these summaries. No graph, input file or engine is read here.
See docs/release-donor-evidence-draft.md before activating a release identity.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from types import MappingProxyType

from microcosm.data.contract import DATASET_FILE_ROLE

EVIDENCE_FIELD = "transport_donor_evidence"
PROVENANCE_FIELD = "transport_donor_provenance"
EVIDENCE_SCHEMA_VERSION = 1
DONOR_CHECK_VERSION = 1

# PolicyEngine/microcosm#2043 identifies the measurement-only choice from
# #2039. Compare the producer and consumer sets in Build before activation.
# The data wheel cannot import microcosm-build.
MEASUREMENT_ONLY_DONOR_FILLS = frozenset(
    {("zero_rent_in_rented_tenure", "draw_from_paying_renters")}
)

# Versioned publication policy, deliberately narrower than the Frame reader's
# decoding options. This wheel does not depend on Frame; a cross-package CI
# test holds this policy to the reader's supported documents minus prohibited
# fills. New reader formats/versions do not silently expand publication policy.
PUBLICATION_PROFILE_FORMAT = "microcosm.donor-profile/1"
PUBLICATION_PROFILE_NAME = "populace-us-cps-asec"
_BASE_CHOICES = MappingProxyType(
    {
        "assisted_renter_tenure": ("rented_public_authority", "rented_private"),
        "blank_full_time_study": ("refuse", "read_false"),
        "housing_cost_contradicting_tenure": ("tenure_wins", "refuse"),
    }
)
PUBLICATION_PROFILE_CHOICES = MappingProxyType(
    {
        1: _BASE_CHOICES,
        2: MappingProxyType(
            {
                **_BASE_CHOICES,
                "school_enrollment_college": (
                    "tertiary",
                    "post_secondary_non_tertiary",
                ),
                "school_enrollment_high_school": ("upper_secondary", "lower_secondary"),
                "school_enrollment_under_16": (
                    "assumed_universal_schooling",
                    "not_enrolled",
                ),
            }
        ),
        3: MappingProxyType(
            {**_BASE_CHOICES, "zero_rent_in_rented_tenure": ("keep_zero",)}
        ),
    }
)

_SHA256 = re.compile(r"[0-9a-f]{64}")
_PROFILE_DOCUMENT_FIELDS = frozenset(
    {"format", "profile", "version", "donor_sha256", "choices"}
)


def _refuse(message: str) -> None:
    raise ValueError(f"{EVIDENCE_FIELD}: {message}")


def _object(value: object, fields: set[str] | frozenset[str], label: str) -> Mapping:
    if not isinstance(value, Mapping) or set(value) != fields:
        _refuse(f"{label} must be an object with exactly {sorted(fields)}")
    return value


def _text(value: object, label: str) -> None:
    if not isinstance(value, str) or not value.strip():
        _refuse(f"{label} must be a nonempty string")


def _digest(value: object, label: str) -> None:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        _refuse(f"{label} must be a lowercase SHA-256 digest")


def _profiles(value: object, label: str) -> dict[str, Mapping]:
    # Absence is not evidence that the graph selected no profiles. Supporting
    # such graphs needs an explicit producer proof, outside this draft v1.
    if not isinstance(value, list) or not value:
        _refuse(f"{label} must contain selected profile receipts")
    profiles = {}
    for entry in value:
        profile = _object(
            entry,
            _PROFILE_DOCUMENT_FIELDS | {"node_id", "document_sha256"},
            label,
        )
        for field in ("node_id", "format", "profile"):
            _text(profile[field], f"{label}.{field}")
        if type(profile["version"]) is not int or profile["version"] < 1:
            _refuse(f"{label}.version must be a positive integer")
        if (
            profile["format"] != PUBLICATION_PROFILE_FORMAT
            or profile["profile"] != PUBLICATION_PROFILE_NAME
            or profile["version"] not in PUBLICATION_PROFILE_CHOICES
        ):
            _refuse(f"{label} uses an unsupported profile format/name/version")
        for field in ("document_sha256", "donor_sha256"):
            _digest(profile[field], f"{label}.{field}")
        choices = profile["choices"]
        if not isinstance(choices, Mapping) or not choices:
            _refuse(f"{label}.choices must be a nonempty object")
        for field, choice in choices.items():
            _text(field, f"{label}.choices key")
            _text(choice, f"{label}.choices.{field}")
        for field, choice in MEASUREMENT_ONLY_DONOR_FILLS:
            if choices.get(field) == choice:
                _refuse(f"{label} selects prohibited measurement-only donor fills")
        allowed = PUBLICATION_PROFILE_CHOICES[profile["version"]]
        if set(choices) != set(allowed) or any(
            choice not in allowed[field] for field, choice in choices.items()
        ):
            _refuse(f"{label} has missing or unsupported profile choices")
        # This is DonorProfile.canonical_text's existing spelling. Semantic
        # profile parsing belongs to the producer; the data wheel has no Frame
        # dependency. CI compares this hash with the real profile constructor.
        document = {field: profile[field] for field in _PROFILE_DOCUMENT_FIELDS}
        encoded = json.dumps(
            document,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        if hashlib.sha256(encoded).hexdigest() != profile["document_sha256"]:
            _refuse(f"{label}.document_sha256 does not bind its profile choices")
        node_id = profile["node_id"]
        if node_id in profiles:
            _refuse(f"{label} repeats a selected node")
        profiles[node_id] = profile
    return profiles


def validate_transport_donor_evidence(
    manifest: Mapping,
    build_manifest: Mapping,
    *,
    release: str,
    build: str,
    required: bool,
) -> None:
    """Validate draft v1 evidence after publication verifies artifact hashes.

    ``required`` comes only from the repository-owned release contract. A
    present receipt or provenance is validated even on a legacy release.
    The manifest's single dataset must also match the build manifest. This
    direct-build protocol supports neither multi-dataset transformations nor
    inherited verdicts; those need verified parent provenance first.
    """
    if (
        not required
        and EVIDENCE_FIELD not in manifest
        and PROVENANCE_FIELD not in build_manifest
        and EVIDENCE_FIELD not in build_manifest
    ):
        return
    evidence = _object(
        manifest.get(EVIDENCE_FIELD),
        {
            "schema_version",
            "check_version",
            "result",
            "release",
            "build",
            "dataset",
            "graph_sha256",
            "profiles",
        },
        "receipt (required for this publication)" if required else "receipt",
    )
    for key, expected in (
        ("schema_version", EVIDENCE_SCHEMA_VERSION),
        ("check_version", DONOR_CHECK_VERSION),
    ):
        if type(evidence[key]) is not int or evidence[key] != expected:
            _refuse(f"unsupported {key}")
    if evidence["result"] != "pass":
        _refuse("the donor check did not pass")
    for document, label in (
        (manifest, "release manifest"),
        (build_manifest, "build manifest"),
        (evidence, "receipt"),
    ):
        if document.get("release") != release or document.get("build") != build:
            _refuse(f"{label} does not bind the exact release/build")
    if manifest.get("release_type", "calibration") != "calibration":
        _refuse("a derivative requires verified parent evidence; v1 is direct-only")

    dataset = _object(evidence["dataset"], {"path", "sha256"}, "dataset")
    _text(dataset["path"], "dataset.path")
    _digest(dataset["sha256"], "dataset.sha256")
    artifacts = manifest.get("artifacts")
    datasets = (
        [
            entry
            for entry in artifacts.values()
            if isinstance(entry, Mapping) and entry.get("role") == DATASET_FILE_ROLE
        ]
        if isinstance(artifacts, Mapping)
        else []
    )
    if len(datasets) != 1 or any(
        datasets[0].get(key) != dataset[key] for key in ("path", "sha256")
    ):
        _refuse("dataset does not bind the manifest's exact exported dataset")
    built_dataset = build_manifest.get("dataset")
    if not isinstance(built_dataset, Mapping) or (
        built_dataset.get("filename") != dataset["path"]
        or built_dataset.get("sha256") != dataset["sha256"]
    ):
        _refuse("dataset contradicts the build manifest")

    _digest(evidence["graph_sha256"], "graph_sha256")
    selected = _profiles(evidence["profiles"], "profiles")
    provenance = _object(
        build_manifest.get(PROVENANCE_FIELD),
        {"graph_sha256", "profiles"},
        PROVENANCE_FIELD,
    )
    _digest(provenance["graph_sha256"], f"{PROVENANCE_FIELD}.graph_sha256")
    recorded = _profiles(provenance["profiles"], f"{PROVENANCE_FIELD}.profiles")
    if evidence["graph_sha256"] != provenance["graph_sha256"] or selected != recorded:
        _refuse("graph or selected profiles contradict the build provenance")
    if EVIDENCE_FIELD in build_manifest and build_manifest[EVIDENCE_FIELD] != evidence:
        _refuse("receipt contradicts the build manifest's receipt")

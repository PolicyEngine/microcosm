"""Manually authored synthetic donor receipts; no graph or data build runs."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from microcosm.data.transport_evidence import EVIDENCE_FIELD, PROVENANCE_FIELD


def profile_receipt(*, fill: str = "keep_zero", version: int = 3) -> dict:
    document = {
        "format": "microcosm.donor-profile/1",
        "profile": "populace-us-cps-asec",
        "version": version,
        "donor_sha256": "d" * 64,
        "choices": {
            "assisted_renter_tenure": "rented_private",
            "blank_full_time_study": "read_false",
            "housing_cost_contradicting_tenure": "tenure_wins",
            "zero_rent_in_rented_tenure": fill,
        },
    }
    if version in (1, 2):
        del document["choices"]["zero_rent_in_rented_tenure"]
    if version == 2:
        document["choices"].update(
            {
                "school_enrollment_college": "tertiary",
                "school_enrollment_high_school": "upper_secondary",
                "school_enrollment_under_16": "assumed_universal_schooling",
            }
        )
    digest = hashlib.sha256(
        json.dumps(
            document,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    return {"node_id": "fixture.create", "document_sha256": digest, **document}


def add_evidence(manifest: dict, build_manifest: dict, *, fill="keep_zero") -> None:
    dataset = next(
        entry for entry in manifest["artifacts"].values() if entry["role"] == "dataset"
    )
    provenance = {"graph_sha256": "a" * 64, "profiles": [profile_receipt(fill=fill)]}
    manifest[EVIDENCE_FIELD] = {
        "schema_version": 1,
        "check_version": 1,
        "result": "pass",
        "release": manifest["release"],
        "build": manifest["build"],
        "dataset": {key: dataset[key] for key in ("path", "sha256")},
        **deepcopy(provenance),
    }
    build_manifest[PROVENANCE_FIELD] = provenance


def read_manifests(directory: Path) -> tuple[dict, dict]:
    return tuple(
        json.loads((directory / name).read_text())
        for name in ("release_manifest.json", "build_manifest.json")
    )


def write_manifests(directory: Path, manifest: dict, build_manifest: dict) -> None:
    for name, document in (
        ("release_manifest.json", manifest),
        ("build_manifest.json", build_manifest),
    ):
        (directory / name).write_text(json.dumps(document))


def write_evidence(directory: Path, *, fill="keep_zero") -> None:
    manifest, build_manifest = read_manifests(directory)
    add_evidence(manifest, build_manifest, fill=fill)
    write_manifests(directory, manifest, build_manifest)

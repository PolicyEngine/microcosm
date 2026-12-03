"""The target-set blocks of the published US national diagnostics files.

``tests/fixtures/us_published_national_target_surfaces.json`` holds the
``target_surface`` block of every national ``calibration_diagnostics.json``
published to the Hugging Face dataset ``policyengine/populace-us``; its
``.provenance.json`` sidecar names each source file and its SHA-256, and the
fixture's own SHA-256. The release tool and the exact-k launcher read these
blocks from an earlier release's diagnostics file, so their tests use them to
show that published files still compare by target names and values.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping

from test_support.paths import paths_for

PUBLISHED_TARGET_SURFACES_FIXTURE = (
    paths_for("microcosm-build").tests
    / "fixtures"
    / "us_published_national_target_surfaces.json"
)
PUBLISHED_TARGET_SURFACES_PROVENANCE = PUBLISHED_TARGET_SURFACES_FIXTURE.with_name(
    PUBLISHED_TARGET_SURFACES_FIXTURE.name + ".provenance.json"
)


def published_national_build_ids() -> list[str]:
    """The published national build IDs the provenance names, sorted.

    Reads only the provenance file, so tests can be parametrized by build
    while the fixture's checks run inside each test rather than while tests
    are collected.
    """

    provenance = json.loads(
        PUBLISHED_TARGET_SURFACES_PROVENANCE.read_text(encoding="utf-8")
    )
    return sorted(provenance["files"])


def published_national_target_surfaces() -> dict[str, Mapping[str, object]]:
    """Each published national build's ``target_surface`` block, by build ID.

    Refuses a fixture whose bytes differ from the SHA-256 its provenance
    records, or whose builds are not the files the provenance names.
    """

    fixture_bytes = PUBLISHED_TARGET_SURFACES_FIXTURE.read_bytes()
    provenance = json.loads(
        PUBLISHED_TARGET_SURFACES_PROVENANCE.read_text(encoding="utf-8")
    )
    fixture_sha256 = hashlib.sha256(fixture_bytes).hexdigest()
    if fixture_sha256 != provenance["fixture_sha256"]:
        raise ValueError(
            f"{PUBLISHED_TARGET_SURFACES_FIXTURE.name} has SHA-256 "
            f"{fixture_sha256}; its provenance records "
            f"{provenance['fixture_sha256']}."
        )
    builds = json.loads(fixture_bytes)["builds"]
    if set(builds) != set(provenance["files"]):
        raise ValueError(
            f"{PUBLISHED_TARGET_SURFACES_FIXTURE.name} holds builds "
            f"{sorted(builds)}; its provenance names {sorted(provenance['files'])}."
        )
    return {build: entry["target_surface"] for build, entry in builds.items()}

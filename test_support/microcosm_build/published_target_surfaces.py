"""The target-set blocks of the published US national diagnostics files.

``tests/fixtures/us_published_national_target_surfaces.json`` holds the
``target_surface`` block of every national ``calibration_diagnostics.json``
published to the Hugging Face dataset ``policyengine/populace-us``; its
``.provenance.json`` sidecar names each source file and its SHA-256. The
release tool and the exact-k launcher read these blocks from an earlier
release's diagnostics file, so their tests use them to show that published
files still compare by target names and values.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

from test_support.paths import paths_for

PUBLISHED_TARGET_SURFACES_FIXTURE = (
    paths_for("microcosm-build").tests
    / "fixtures"
    / "us_published_national_target_surfaces.json"
)


def published_national_target_surfaces() -> dict[str, Mapping[str, object]]:
    """Each published national build's ``target_surface`` block, by build ID."""

    payload = json.loads(PUBLISHED_TARGET_SURFACES_FIXTURE.read_text(encoding="utf-8"))
    return {
        build: entry["target_surface"] for build, entry in payload["builds"].items()
    }

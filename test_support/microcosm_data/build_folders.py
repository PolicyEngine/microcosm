"""Release fixtures in the build-folder layout (hand-over step H2c).

A release that publishes each build into its own folder,
``releases/<release>/<build>/``, names the release and the build as two
strings in both manifests. Its release manifest records ``built_at`` and the
built-with packages at the top level, and each artifact's ``role`` without a
``revision``. These helpers rewrite a fixture written in the older tagged
shape, so each test keeps its own fixture builder.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from microcosm.data.registry import REGISTRY, DatasetSpec

#: A calibration attempt ID, the build every UK fixture names by default.
UK_NATIONAL_BUILD = "uk-frs-calibration-attempt-20260920T120000Z-deadbeef"
UK_DENSE_BUILD = "uk-local-candidate-f100-s42-20260920T120000Z-deadbeef"
UK_LOCAL_BUILD = "uk-local-candidate-k55000-20260920T120000Z-deadbeef"
#: BE's releases in the build-folder layout, one per population year, as
#: tracker task 5b · 1 agreed them; ``microcosm.data.contract.BE_RELEASES``
#: holds the same two names.
BE_RELEASE_IDS = ("microcosm-be-2025-national", "microcosm-be-2026-national")
#: A BE build every BE fixture names by default, in the form of BE's
#: builds: the builder, the year, the Chronicle commit and the build time.
BE_BUILD = "microcosm-be-2025-chronicle-0000000-20261201T000000Z"

#: The fields that named the build before the build-folder layout.
_RETIRED_BUILD_FIELDS = ("build_id", "attempt_id", "cut_tag")


def uk_local_release_spec(release: str) -> DatasetSpec:
    """A registry entry that names the UK local-area release ``release``.

    The pull request that authorizes a ``k``'s first publication adds such an
    entry, and ``publishes_to_build_folder`` admits the release from then on.
    """
    line = release.removeprefix("microcosm-uk-2024-25-")
    return DatasetSpec(
        country="uk",
        year=2025,
        variant=line,
        hf_repo="policyengine/populace-uk-private",
        filename=f"microcosm_uk_2024_25_{line.replace('-', '_')}.h5",
        engine_module="policyengine_uk.data",
        engine_class="UKSingleYearDataset",
        engine_package="policyengine-uk",
        release=release,
        staged_bundle_repo="policyengine/populace-uk-private",
    )


def register_uk_local_release(monkeypatch: Any, release: str) -> DatasetSpec:
    """Name ``release`` in the registry for one test, and return its entry."""
    spec = uk_local_release_spec(release)
    monkeypatch.setitem(REGISTRY, spec.key, spec)
    return spec


def artifact_role(key: str, kind: object) -> str:
    """The file role a build-folder manifest records for one artifact."""
    if kind == "microdata":
        return "dataset"
    if kind == "calibration":
        return "calibration_weights"
    return key


def build_folder_build_manifest(
    manifest: Mapping[str, Any], *, release: str, build: str
) -> dict[str, Any]:
    """The build manifest with ``release`` and ``build`` as its identity."""
    rewritten = {
        key: value
        for key, value in manifest.items()
        if key not in _RETIRED_BUILD_FIELDS
    }
    return {"release": release, "build": build, **rewritten}


def build_folder_release_manifest(
    manifest: Mapping[str, Any], *, release: str, build: str
) -> dict[str, Any]:
    """The release manifest in the build-folder layout.

    The old ``build`` object's ``built_at`` and built-with packages move to
    the top level; ``built_at`` gets a fixed time when the fixture has none.
    """
    rewritten = dict(manifest)
    old_build = rewritten.pop("build", None)
    details = dict(old_build) if isinstance(old_build, Mapping) else {}
    for field in _RETIRED_BUILD_FIELDS:
        details.pop(field, None)
    details.setdefault("built_at", "2026-09-20T12:00:00+00:00")
    artifacts = rewritten.get("artifacts")
    if isinstance(artifacts, Mapping):
        rewritten["artifacts"] = {
            key: {
                **{name: value for name, value in entry.items() if name != "revision"},
                "role": artifact_role(key, entry.get("kind")),
            }
            if isinstance(entry, Mapping)
            else entry
            for key, entry in artifacts.items()
        }
    return {"release": release, "build": build, **details, **rewritten}


def to_build_folder_layout(release_dir: Path, *, build: str) -> Path:
    """Rewrite a release directory's two manifests in the build-folder layout.

    The directory's name is the release. A checksum ledger is not refreshed.
    """
    release = release_dir.name
    for name, rewrite in (
        ("build_manifest.json", build_folder_build_manifest),
        ("release_manifest.json", build_folder_release_manifest),
    ):
        path = release_dir / name
        if path.is_file():
            manifest = json.loads(path.read_text())
            path.write_text(json.dumps(rewrite(manifest, release=release, build=build)))
    return release_dir

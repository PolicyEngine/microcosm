"""Reading ``releases.json``: which build of each release is current.

A dataset repository whose releases publish each build into its own folder,
``releases/<release>/<build>/``, has one ``releases.json`` at its root. The
emitter's release writer is its only writer. It records each release's role
(``national`` or ``local_area``), its current build or ``null``, and every
published build with its ``published_at`` and whether it is withdrawn::

    {
      "schema_version": 1,
      "default": "microcosm-uk-2024-25-national",
      "releases": {
        "microcosm-uk-2024-25-national": {
          "role": "national",
          "current": "uk-frs-calibration-attempt-20261019T083323Z-6cba5d71",
          "builds": {
            "uk-frs-calibration-attempt-20261019T083323Z-6cba5d71": {
              "published_at": "2026-10-19T09:00:00+00:00",
              "withdrawn": false
            }
          }
        }
      }
    }

The writer's rules live in ``microcosm_emitter_interface.releases``. This
package also supports Python versions that the interface does not, so it
repeats the rules a reader needs instead of importing them; a build-shard
test runs both on the same records. A reader accepts exactly the records the
writer accepts.

:func:`read_releases_record` reads a repository's record through a download
function its caller passes, so this module needs no Hugging Face import: the
caller decides the credential and how the local cache is used.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

__all__ = [
    "MAX_RECORD_BYTES",
    "RELEASES_RECORD_PATH",
    "BuildEntry",
    "ReleaseEntry",
    "ReleasesRecord",
    "ReleasesRecordReadError",
    "build_folder",
    "build_refusal",
    "current_build",
    "parse_releases_record",
    "read_releases_record",
]

RELEASES_RECORD_PATH: Final = "releases.json"
_SCHEMA_VERSION: Final = 1
#: The largest record the writer writes, and so the largest a reader reads.
MAX_RECORD_BYTES: Final = 4 * 1024 * 1024
_SAFE_IDENTIFIER: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ROLE_IDENTIFIER: Final = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_RECORD_KEYS: Final = frozenset({"schema_version", "default", "releases"})
_RELEASE_KEYS: Final = frozenset({"role", "current", "builds"})
_BUILD_KEYS: Final = frozenset({"published_at", "withdrawn"})


@dataclass(frozen=True)
class BuildEntry:
    """One published build: when it was published and whether it is withdrawn."""

    published_at: str
    withdrawn: bool


@dataclass(frozen=True)
class ReleaseEntry:
    """One release: its role, its current build or ``None``, and its builds."""

    role: str
    current: str | None
    builds: Mapping[str, BuildEntry]


@dataclass(frozen=True)
class ReleasesRecord:
    """A ``releases.json`` the release writer would accept."""

    default: str | None
    releases: Mapping[str, ReleaseEntry]

    def current_build(self, release: str) -> str | None:
        """The current build of ``release``, or ``None`` when the record does
        not list the release or lists it with no current build."""

        entry = self.releases.get(release)
        return None if entry is None else entry.current


class ReleasesRecordReadError(ValueError):
    """``releases.json`` could not be read from the Hub, as opposed to read
    and found invalid."""


def build_folder(release: str, build: str) -> str:
    """A build's folder in the repository, ``releases/<release>/<build>``."""
    return f"releases/{release}/{build}"


def _safe(value: object) -> bool:
    return isinstance(value, str) and _SAFE_IDENTIFIER.fullmatch(value) is not None


def parse_releases_record(content: bytes) -> ReleasesRecord:
    """Parse ``releases.json``; raise ``ValueError`` naming the first broken rule.

    The rules are the writer's: at most ``MAX_RECORD_BYTES``; exactly the
    documented keys at every level; the integer ``schema_version`` 1; release
    and build names the emitter accepts for a folder; role names; a non-empty
    ``published_at`` and a boolean ``withdrawn`` on every build; a ``default``
    that is ``null`` or a listed release; and a ``current`` that is ``null``
    or a listed build that is not withdrawn.
    """
    if len(content) > MAX_RECORD_BYTES:
        raise ValueError(f"it is larger than {MAX_RECORD_BYTES} bytes")
    try:
        document = json.loads(content)
    except (ValueError, RecursionError):
        raise ValueError("it is not a readable JSON document") from None
    if not isinstance(document, dict) or set(document) != _RECORD_KEYS:
        raise ValueError(f"it must have exactly the keys {sorted(_RECORD_KEYS)}")
    version = document["schema_version"]
    # True and 1.0 equal 1 in Python; only the integer is the version.
    if type(version) is not int or version != _SCHEMA_VERSION:
        raise ValueError(f"its schema_version must be {_SCHEMA_VERSION}")
    releases_document = document["releases"]
    if not isinstance(releases_document, dict):
        raise ValueError("its releases must be an object")
    releases: dict[str, ReleaseEntry] = {}
    for release, entry in releases_document.items():
        if not _safe(release):
            raise ValueError("a release name is not a safe identifier")
        if not isinstance(entry, dict) or set(entry) != _RELEASE_KEYS:
            raise ValueError(f"release {release} must have {sorted(_RELEASE_KEYS)}")
        role = entry["role"]
        if not isinstance(role, str) or _ROLE_IDENTIFIER.fullmatch(role) is None:
            raise ValueError(f"release {release} has an invalid role")
        current = entry["current"]
        if current is not None and not isinstance(current, str):
            raise ValueError(f"release {release} current must be a build or null")
        if not isinstance(entry["builds"], dict):
            raise ValueError(f"release {release} builds must be an object")
        builds: dict[str, BuildEntry] = {}
        for build, build_entry in entry["builds"].items():
            if not _safe(build):
                raise ValueError("a build name is not a safe identifier")
            if (
                not isinstance(build_entry, dict)
                or set(build_entry) != _BUILD_KEYS
                or not isinstance(build_entry["published_at"], str)
                or not build_entry["published_at"]
                or not isinstance(build_entry["withdrawn"], bool)
            ):
                raise ValueError(f"build {build} of {release} is malformed")
            builds[build] = BuildEntry(
                build_entry["published_at"], build_entry["withdrawn"]
            )
        if current is not None and current not in builds:
            raise ValueError(f"current build {current} of {release} is not listed")
        if current is not None and builds[current].withdrawn:
            raise ValueError(f"current build {current} of {release} is withdrawn")
        releases[release] = ReleaseEntry(role, current, builds)
    default = document["default"]
    if default is not None and not isinstance(default, str):
        raise ValueError("its default must be a release name or null")
    if default is not None and default not in releases:
        raise ValueError(f"its default {default} is not listed")
    return ReleasesRecord(default=default, releases=releases)


def _read_errors() -> tuple[type[BaseException], ...]:
    """The failures a download raises: the Hub's, offline mode's and httpx's.

    huggingface_hub's HTTP and offline errors are ``OSError``; httpx's
    transport errors, such as a refused connection, are not.
    """
    try:
        import httpx
    except ImportError:  # pragma: no cover - huggingface_hub 1.x requires it
        return (OSError, ValueError)
    return (OSError, ValueError, httpx.HTTPError)


def read_releases_record(
    repository: str, *, hub_download: Callable[..., str]
) -> ReleasesRecord | None:
    """The ``releases.json`` at the head of ``repository``'s ``main``.

    Args:
        repository: The Hugging Face dataset repository.
        hub_download: ``hf_hub_download``, or a function that takes its
            keywords and returns the downloaded file's path. It decides
            whether a cached copy can be read.

    Returns:
        The record, or ``None`` when the Hub answers that the repository has
        none.

    Raises:
        ReleasesRecordReadError: The Hub could not be asked, or refused.
        ValueError: The file is not a valid record.
    """
    from microcosm.data.release import _is_absent_entry_error

    try:
        path = hub_download(
            repo_id=repository, filename=RELEASES_RECORD_PATH, repo_type="dataset"
        )
    except _read_errors() as error:
        if _is_absent_entry_error(error):
            return None
        raise ReleasesRecordReadError(
            f"could not read {RELEASES_RECORD_PATH} from {repository} "
            f"({type(error).__name__}: {error})"
        ) from error
    return parse_releases_record(Path(path).read_bytes())


def current_build(
    repository: str, release: str, *, hub_download: Callable[..., str]
) -> str | None:
    """The current build of ``release`` as ``repository``'s ``releases.json``
    names it (:func:`read_releases_record`), or ``None`` when it names none
    or cannot be read: for a caller to which both mean "not known to be
    current"."""

    try:
        record = read_releases_record(repository, hub_download=hub_download)
    except ValueError:
        return None
    return None if record is None else record.current_build(release)


def build_refusal(record: ReleasesRecord, *, release: str, build: str) -> str | None:
    """Why a reader may not take ``build`` of ``release`` from ``record``, or None.

    The record must list the build, and the build must not be withdrawn. A
    withdrawn build stays in its folder and loads only when ``build=`` pins
    it; a check that another build names it as its source refuses it
    (:func:`microcosm.data.build_folder_manifests.require_offered_build`).
    """
    entry = record.releases.get(release)
    if entry is None:
        return f"{RELEASES_RECORD_PATH} does not list release {release!r}"
    listed = entry.builds.get(build)
    if listed is None:
        return (
            f"{RELEASES_RECORD_PATH} does not list build {build!r} of release "
            f"{release!r}"
        )
    if listed.withdrawn:
        return f"build {build!r} of release {release!r} has been withdrawn"
    return None

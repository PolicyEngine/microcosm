"""Build, sign and assemble a Microcosm UK national cut in one resumable command.

A cut used to be five commands run by hand on one machine (spine, national
calibration, certify, assemble, publish; ``docs/uk-national-release-assembly-runbook-806.md``),
with inputs gathered from wherever they happened to be. This command runs
them in order from a clean checkout, with every input fetched and checked
against the pins the build itself enforces, so anyone with the credentials
can cut at the policyengine-uk version their checkout locks::

    uv run --no-sync python tools/run_uk_cut.py status  --label sat24
    uv run --no-sync python tools/run_uk_cut.py fetch
    uv run --no-sync python tools/run_uk_cut.py preflight --label sat24
    uv run --no-sync python tools/run_uk_cut.py all --label sat24
    uv run --no-sync python tools/run_uk_cut.py all --label sat24 --publish
    uv run --no-sync python tools/run_uk_cut.py dense-spine --label k4-pooled

``dense-spine`` builds only the dense line's spine (microcosm#931): a
release candidate at the local doctrine's geographic clones and FRS years
(microcosm#1765), on the same pinned inputs, with the spine's per-node
memory profile beside it, in
``<cut>/dense-spine/``. It needs no reference, emitter or publication
access, and it fetches every input but the Chronicle artifact. Once the
spine is done it links the files a dense build binds, and the profile, into
``<cut>/dense-spine-handoff/`` and prints the command that uploads them to
the build-inputs repository; like publication, that upload is a separate,
deliberate call.

``all`` is resumable: each step first checks whether its outputs already
exist and verify (the done-check), and skips if so. A step that fails leaves
its outputs for inspection; nothing here deletes a spine, a calibration run
or a release directory. Re-run ``all`` after fixing the cause; a failed
national run is moved aside only with ``--retry-national``.

The cut checks and certifies its candidate against the current build of the
national line, as the Hub's ``releases.json`` names it (microcosm#1095). The
``reference`` step resolves it once per cut, into ``<cut>/reference/`` with
its record; every later step reads that record, so a promotion while the cut
runs does not change what it is compared with. ``--re-resolve-reference``
sets the cut's reference aside and resolves the current build again; the
score and the certification then run again against it.

Outward-facing steps are opt-in. ``--publish`` publishes the assembled
build into its own folder through the emitter
(``microcosm.build.release_publication``, the
``microcosm-publish-release-build`` command), which lists it in the
repository's ``releases.json`` without making it the release's current
build. Promotion is a separate, deliberate call; this command prints it and
never runs it.

Credentials come from the environment: ``HF_TOKEN`` (write access to
``policyengine/populace-uk-private`` and ``policyengine/populace-uk-staging``,
read access to the input repositories) and
``MICROCOSM_UK_TERMINAL_GATE_SIGNING_KEY``, which must be registered in
``microcosm.data.gate_signing_keys``. The build's uploads go through the
separately installed ``microcosm-emitter``, which preflight starts to check
write access. See ``docs/uk-cut-anyone.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Protocol

from microcosm.build.uk_runtime.cut_reference import (
    UK_CUT_REFERENCE_EVIDENCE_NAME,
    UK_CUT_REFERENCE_INPUT_MASS_NAME,
    UK_CUT_REFERENCE_RECORD_NAME,
    UK_CUT_REFERENCE_SURFACE_NAME,
    UKCutReference,
    check_uk_cut_reference,
    fetch_uk_cut_reference,
    keep_uk_cut_reference_evidence,
    read_uk_cut_reference,
    uk_cut_reference_evidence_done,
    uk_cut_reference_withdrawal,
    verify_uk_cut_reference_file,
    write_uk_cut_reference_evidence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UK_DIR = REPO_ROOT / "packages/microcosm-build/src/microcosm/build/uk"
CUT_INPUTS = REPO_ROOT / "tools/uk_cut_inputs.json"
DEFAULT_WORK_DIR = Path("~/microcosm-uk-work").expanduser()
RELEASE_ID = "microcosm-uk-2024-25-national"
CANDIDATE_NAME = "microcosm_uk_2024_25"
SPINE_NAME = "uk_frs_spine_2024_25.h5"
PUBLISH_REPO = "policyengine/populace-uk-private"
TELEMETRY_REPO = "policyengine/populace-uk-staging"
#: The publisher: it publishes each build into its own folder through the
#: emitter and records it in releases.json.
PUBLISHER_MODULE = "microcosm.build.release_publication"
#: Where the inputs the Hub holds nowhere else live, and where a dense spine
#: built elsewhere is handed over (``dense-spine``'s printed upload).
BUILD_INPUTS_REPO = "policyengine/microcosm-uk-build-inputs"
#: The inputs a spine reads: every declared source but the Chronicle
#: artifact, which only the national and dense calibrations read. A cut
#: fetches only the FRS years its recipe pools (:func:`recipe_input_keys`).
SPINE_INPUT_KEYS = frozenset(
    {
        "frs_2022_23",
        "frs_2023_24",
        "frs_2024_25",
        "spi_2022_23",
        "was_round_8",
        "etb_1977_2024",
        "nts_2002_2024",
        "lcfs_2024_25",
        "aps_2024_25",
        "hmrc_personal_incomes_ods",
        "atomic_area_supports",
    }
)
#: A dense spine's free-disk floor. The f100 spine's checkpoint store took
#: about 15 GB at one clone, and the store grows with the clones (microcosm#931).
DENSE_SPINE_MIN_FREE_GB = 400.0
#: A dense spine's physical-memory floor. The 15-clone spine's measured peak
#: was 68.4 GiB, in ``hmrc_spi_income_spine``, so a 64 GiB host stops there;
#: the floor leaves room for the system (microcosm#931).
DENSE_SPINE_MIN_MEMORY_GIB = 72.0


#: The steps that sign gate reports (spine, national, certify) or verify them
#: (assembly and publication). Every other step and check runs without the key.
KEY_STEPS = frozenset(
    {
        "spine",
        "dense-spine",
        "national",
        "certify",
        "assemble",
        "publish-preflight",
        "publish",
    }
)


class CutError(RuntimeError):
    """A refusal the operator must act on; the message says how."""


def step_environment(
    step: str, *, environ: Mapping[str, str] | None = None
) -> dict[str, str]:
    """The environment for one step: the signing key only where it is used."""

    from microcosm.data.gate_signing_keys import UK_GATE_SIGNING_KEY_ENV

    env = dict(os.environ if environ is None else environ)
    if step not in KEY_STEPS:
        env.pop(UK_GATE_SIGNING_KEY_ENV, None)
    return env


# --------------------------------------------------------------------------- #
# Pins and input sources                                                        #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PinnedFile:
    """One input file and the digest the build checks it against."""

    name: str
    sha256: str
    size_bytes: int | None = None


@dataclass(frozen=True)
class InputSource:
    """Where one group of input files comes from (``tools/uk_cut_inputs.json``)."""

    key: str
    kind: str
    directory: str
    files: tuple[PinnedFile, ...]
    repo_id: str | None = None
    repo_type: str | None = None
    revision: str | None = None
    filename: str | None = None
    path_in_repo: str | None = None
    archive_sha256: str | None = None
    url: str | None = None
    upload_note: str | None = None
    #: The FRS vintage an FRS source holds; None for every other source.
    frs_vintage: str | None = None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _walk_artifacts(node: object):
    if isinstance(node, Mapping):
        if "sha256" in node and (node.get("filename") or node.get("locator")):
            yield node
        for value in node.values():
            yield from _walk_artifacts(value)
    elif isinstance(node, list):
        for value in node:
            yield from _walk_artifacts(value)


def committed_source_pins(uk_dir: Path = UK_DIR) -> dict[str, dict[str, Any]]:
    """Every file pin in ``source_stages.json``, by file name.

    Tabs are named by ``filename`` or ``locator``; the HMRC workbook by its
    URL, whose last segment is its file name. A raw FRS tab is named by its
    vintage and file name, ``<vintage>/<file>``, since every pinned FRS
    vintage has an ``adult.tab`` or ``adult_v2.tab`` of its own
    (microcosm#1765). A name pinned twice must carry the same digest.
    """

    stages = json.loads((uk_dir / "source_stages.json").read_text())
    pins: dict[str, dict[str, Any]] = {}
    for artifact in _walk_artifacts(stages):
        raw = str(artifact.get("filename") or artifact.get("locator"))
        name = raw.rsplit("/", 1)[-1]
        if artifact.get("role") == "frs_table":
            name = f"{artifact['vintage']}/{name}"
        pin = {
            "sha256": str(artifact["sha256"]),
            "size_bytes": artifact.get("size_bytes"),
            "url": raw if raw.startswith("https://") else None,
        }
        previous = pins.get(name)
        if previous is not None and previous["sha256"] != pin["sha256"]:
            raise CutError(f"source_stages.json pins {name} to two digests.")
        pins[name] = previous or pin
    return pins


#: The spine's flag for each system's conditioned atomic-area support, in the
#: systems' order (microcosm#931). The spine requires all three whenever
#: atomic_area_assign runs, which the packaged roster always schedules, and
#: holds each file to the sha256 and size sources.yaml registers for it
#: before any stage runs.
CONDITIONED_SUPPORT_FLAGS: Mapping[str, str] = {
    "uk_ew_output_area_2021": "--atomic-support-ew",
    "uk_scotland_output_area_2022": "--atomic-support-scotland",
    "uk_ni_data_zone_2021": "--atomic-support-ni",
}
#: The inputs directory the conditioned supports are installed in.
CONDITIONED_SUPPORTS_DIRECTORY = "atomic_area_supports"


def conditioned_support_file(system: str) -> str:
    """The file a system's conditioned support is fetched as: its source id,
    as ``tools/build_uk_conditioned_area_supports.py`` writes it."""

    from microcosm.build.uk_runtime.atomic_area_support import CONDITIONED_SOURCES

    return f"{CONDITIONED_SOURCES[system]}.npz"


def conditioned_support_pins() -> dict[str, dict[str, Any]]:
    """Each conditioned atomic-area support's pin, by the file it is fetched
    as: the sha256 and size sources.yaml's conditioned register holds, the
    register the spine holds each ``--atomic-support-*`` file to."""

    from microcosm.build.uk_runtime.country_adapter import (
        uk_atomic_support_register,
    )

    register = uk_atomic_support_register(conditioned=True)
    return {
        conditioned_support_file(system): {
            "sha256": str(register[system]["sha256"]),
            "size_bytes": int(register[system]["size_bytes"]),
        }
        for system in CONDITIONED_SUPPORT_FLAGS
    }


def conditioned_supports_fingerprint() -> str:
    """The folder the conditioned supports are hosted under: the sha256 of
    their pins as canonical JSON, so a re-pin of the register moves the path
    and the files an older checkout reads stay where it looks."""

    pins = conditioned_support_pins()
    canonical = json.dumps(pins, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


#: The ``*_pin`` selectors a source may carry, each naming the committed pin
#: a field is read from. Any other ``*_pin`` is refused, never ignored.
PIN_SELECTORS: Mapping[str, frozenset[str]] = {
    "archive_sha256_pin": frozenset({"frs_release"}),
    "path_in_repo_pin": frozenset({"chronicle_feed", "conditioned_atomic_supports"}),
    "members_pin": frozenset({"conditioned_atomic_supports"}),
}


def _check_pin_selectors(raw: Mapping[str, Any]) -> None:
    for name, value in raw.items():
        if not name.endswith("_pin"):
            continue
        if name == "url_pin":
            known = value in {f"source_stages:{member}" for member in raw["members"]}
        else:
            known = value in PIN_SELECTORS.get(name, frozenset())
        if not known:
            raise CutError(f"{raw['key']}: unknown pin selector {name}={value!r}.")


def _stage_pin_name(raw: Mapping[str, Any], member: str) -> str:
    """The name ``committed_source_pins`` gives a source's member: an FRS
    source's tabs are named under the source's vintage."""

    vintage = raw.get("vintage")
    return f"{vintage}/{member}" if vintage else member


def _frs_release_entry(
    frs_release: Mapping[str, Any], raw: Mapping[str, Any]
) -> Mapping[str, Any]:
    """The ``frs_release.json`` entry of the vintage a source names."""

    vintage = raw.get("vintage")
    entries = [
        entry for entry in frs_release["releases"] if entry["vintage"] == vintage
    ]
    if len(entries) != 1:
        raise CutError(
            f"{raw['key']}: uk/frs_release.json pins no vintage {vintage!r}."
        )
    return entries[0]


def load_input_sources(
    manifest_path: Path = CUT_INPUTS, uk_dir: Path = UK_DIR
) -> list[InputSource]:
    """Resolve each declared source to files and the digests the build checks."""

    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1:
        raise CutError(f"{manifest_path}: version must be 1.")
    stage_pins = committed_source_pins(uk_dir)
    feed = json.loads((uk_dir / "chronicle_feed.json").read_text())
    frs_release = json.loads((uk_dir / "frs_release.json").read_text())
    extra = manifest.get("file_pins", {})
    conditioned: dict[str, dict[str, Any]] | None = None
    sources: list[InputSource] = []
    for raw in manifest["sources"]:
        _check_pin_selectors(raw)
        key = raw["key"]
        revision = raw.get("revision")
        archive_sha256 = raw.get("archive_sha256")
        path_in_repo = raw.get("path_in_repo")
        if raw.get("path_in_repo_pin") == "chronicle_feed":
            # The hosted artifact sits under its Chronicle commit, so the
            # path follows every re-pin of chronicle_feed.json.
            path_in_repo = f"{path_in_repo}/{feed['source_commit']}"
        elif raw.get("path_in_repo_pin") == "conditioned_atomic_supports":
            # The hosted supports sit under their pins' fingerprint, so the
            # path follows every re-pin of the conditioned register.
            path_in_repo = f"{path_in_repo}/{conditioned_supports_fingerprint()}"
        url = None
        files: list[PinnedFile] = []
        for member in raw["members"]:
            if raw.get("members_pin") == "conditioned_atomic_supports":
                if conditioned is None:
                    conditioned = conditioned_support_pins()
                if member not in conditioned:
                    raise CutError(
                        f"{key}: {member} is not a conditioned atomic-area support "
                        "sources.yaml registers."
                    )
                pin = conditioned[member]
                files.append(PinnedFile(member, pin["sha256"], pin["size_bytes"]))
            elif key == "chronicle_uk":
                digest = {
                    "manifest.json": feed["manifest_sha256"],
                    "consumer_facts.jsonl": feed["facts_sha256"],
                }[member]
                files.append(PinnedFile(member, digest))
            elif member in extra:
                files.append(PinnedFile(member, extra[member]["sha256"]))
            elif _stage_pin_name(raw, member) in stage_pins:
                pin = stage_pins[_stage_pin_name(raw, member)]
                files.append(PinnedFile(member, pin["sha256"], pin["size_bytes"]))
                url = url or pin["url"]
            else:
                raise CutError(
                    f"{key}: no committed pin for {member}; every input must be "
                    "pinned in source_stages.json, chronicle_feed.json or gates.json."
                )
        if raw.get("archive_sha256_pin") == "frs_release":
            acquisition = _frs_release_entry(frs_release, raw)["acquisition"]
            archive_sha256 = acquisition["zip_sha256"]
            if acquisition["huggingface_revision"] != revision:
                raise CutError(f"{key} revision disagrees with uk/frs_release.json.")
            if acquisition["zip_filename"] != raw.get("filename"):
                raise CutError(f"{key} zip name disagrees with uk/frs_release.json.")
        if raw["kind"] == "url" and not url:
            raise CutError(f"{key}: the pin carries no https URL.")
        sources.append(
            InputSource(
                key=key,
                kind=raw["kind"],
                directory=raw["directory"],
                files=tuple(files),
                repo_id=raw.get("repo_id"),
                repo_type=raw.get("repo_type"),
                revision=revision,
                filename=raw.get("filename"),
                path_in_repo=path_in_repo,
                archive_sha256=archive_sha256,
                url=url if raw["kind"] == "url" else None,
                upload_note=raw.get("upload_note"),
                frs_vintage=raw.get("vintage"),
            )
        )
    return sources


def recipe_input_keys(
    sources: Iterable[InputSource], frs_years: Sequence[str]
) -> set[str]:
    """The inputs a release line's cut reads: every declared source but the
    FRS years its recipe does not pool (microcosm#1765). So the national cut
    fetches the anchor year's zip alone, and an older year's zip cannot stop
    it."""

    years = set(frs_years)
    return {
        source.key
        for source in sources
        if source.frs_vintage is None or source.frs_vintage in years
    }


# --------------------------------------------------------------------------- #
# Fetching                                                                      #
# --------------------------------------------------------------------------- #


class Downloader(Protocol):
    def hf_file(
        self,
        *,
        repo_id: str,
        repo_type: str,
        filename: str,
        revision: str | None,
        local_dir: Path | None = None,
    ) -> Path: ...

    def url(self, url: str, dest: Path) -> Path: ...


class HubDownloader:
    """Download through the Hugging Face cache (resumable, deduplicated)."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir

    def hf_file(
        self,
        *,
        repo_id: str,
        repo_type: str,
        filename: str,
        revision: str | None,
        local_dir: Path | None = None,
    ) -> Path:
        """Through the cache, or straight into ``local_dir`` for a file that
        will be moved into place (no second copy of a multi-gigabyte input)."""

        from huggingface_hub import hf_hub_download

        location = (
            {"local_dir": str(local_dir)}
            if local_dir is not None
            else {"cache_dir": str(self.cache_dir)}
        )
        return Path(
            hf_hub_download(
                repo_id, filename, repo_type=repo_type, revision=revision, **location
            )
        )

    def url(self, url: str, dest: Path) -> Path:
        import urllib.request

        tmp = dest.with_name(dest.name + ".partial")
        with (
            urllib.request.urlopen(url, timeout=120) as response,
            tmp.open("wb") as handle,
        ):
            shutil.copyfileobj(response, handle)
        tmp.replace(dest)
        return dest


class VerifiedFiles:
    """Remembers files already hashed, keyed by inode, size, mtime and ctime.

    A file is re-hashed when any of these changes, or always with
    ``reverify``. ``ctime`` moves on every write and on every ``utime`` call
    and cannot be set back from user space, so replacing a file's bytes and
    restoring its mtime still invalidates the entry: a cache entry never
    vouches for bytes it did not hash.
    """

    def __init__(self, path: Path, *, reverify: bool = False) -> None:
        self.path = path
        self.reverify = reverify
        try:
            self.entries: dict[str, dict[str, Any]] = json.loads(path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            self.entries = {}

    @staticmethod
    def _identity(stat: os.stat_result) -> dict[str, int]:
        return {
            "inode": stat.st_ino,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns,
        }

    def matches(self, file: Path, pin: PinnedFile) -> bool:
        if not file.is_file():
            return False
        stat = file.stat()
        if pin.size_bytes is not None and stat.st_size != pin.size_bytes:
            return False
        key = str(file.resolve())
        identity = self._identity(stat)
        cached = self.entries.get(key)
        if (
            not self.reverify
            and cached is not None
            and all(cached.get(field) == value for field, value in identity.items())
        ):
            return cached.get("sha256") == pin.sha256
        digest = _sha256_file(file)
        self.entries[key] = {**identity, "sha256": digest}
        return digest == pin.sha256

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.entries, indent=2, sort_keys=True))
        tmp.replace(self.path)


def _place(source: Path, dest: Path, pin: PinnedFile, *, move: bool = False) -> None:
    """Verify, then install at ``dest`` by an atomic rename.

    ``move`` installs ``source`` itself (a download staged beside ``dest``);
    otherwise a copy is verified, so a shared cache entry is never moved.
    A file that misses its pin is deleted, never installed.
    """

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".partial")
    if move:
        try:
            os.replace(source, tmp)
        except OSError:  # another filesystem: fall back to a copy
            shutil.copyfile(source, tmp)
            source.unlink(missing_ok=True)
    else:
        shutil.copyfile(source, tmp)
    digest = _sha256_file(tmp)
    if digest != pin.sha256:
        tmp.unlink()
        raise CutError(
            f"{source} hashes to {digest}, not the pinned {pin.sha256} for "
            f"{pin.name}; it was not installed."
        )
    tmp.replace(dest)


def _extract_member(archive: Path, pin: PinnedFile, dest: Path) -> None:
    with zipfile.ZipFile(archive) as bundle:
        matches = [
            info
            for info in bundle.infolist()
            if Path(info.filename).name == pin.name
            and not info.filename.startswith("__MACOSX")
            and not info.is_dir()
        ]
        if len(matches) != 1:
            raise CutError(
                f"{archive.name} holds {len(matches)} members named {pin.name}; "
                "expected exactly one."
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".partial")
        digest = hashlib.sha256()
        with bundle.open(matches[0]) as member, tmp.open("wb") as handle:
            for chunk in iter(lambda: member.read(1 << 22), b""):
                digest.update(chunk)
                handle.write(chunk)
    if digest.hexdigest() != pin.sha256:
        tmp.unlink()
        raise CutError(
            f"{archive.name}:{pin.name} hashes to {digest.hexdigest()}, not the "
            f"pinned {pin.sha256}; it was not installed."
        )
    tmp.replace(dest)


@dataclass
class FetchResult:
    key: str
    status: str  # present | fetched | missing | refused
    detail: str = ""
    files: dict[str, str] = field(default_factory=dict)


def fetch_inputs(
    sources: Sequence[InputSource],
    inputs_dir: Path,
    *,
    downloader: Downloader,
    reverify: bool = False,
    only: set[str] | None = None,
) -> list[FetchResult]:
    """Install every pinned input under ``inputs_dir`` and verify it.

    Idempotent: a file already present with its pinned digest is left alone.
    Nothing unverified is ever left at an input's final path.
    """

    verified = VerifiedFiles(inputs_dir / ".verified.json", reverify=reverify)
    results: list[FetchResult] = []
    try:
        for source in sources:
            if only and source.key not in only:
                continue
            target = inputs_dir / source.directory
            paths = {pin.name: target / pin.name for pin in source.files}
            if all(verified.matches(paths[pin.name], pin) for pin in source.files):
                results.append(
                    FetchResult(
                        source.key,
                        "present",
                        files={n: str(p) for n, p in paths.items()},
                    )
                )
                continue
            try:
                _fetch_source(source, paths, downloader=downloader, verified=verified)
            except CutError as error:
                results.append(FetchResult(source.key, "refused", str(error)))
                continue
            except Exception as error:  # the Hub's 404/401, a dropped connection
                status = "missing" if _looks_missing(error) else "refused"
                detail = f"{type(error).__name__}: {error}"
                if status == "missing" and source.upload_note:
                    detail += f" | needs upload: {source.upload_note}"
                results.append(FetchResult(source.key, status, detail))
                continue
            results.append(
                FetchResult(
                    source.key, "fetched", files={n: str(p) for n, p in paths.items()}
                )
            )
    finally:
        verified.save()
    return results


def _looks_missing(error: Exception) -> bool:
    name = type(error).__name__
    return name in {"EntryNotFoundError", "RemoteEntryNotFoundError"} or (
        "404" in str(error)
    )


def _fetch_source(
    source: InputSource,
    paths: Mapping[str, Path],
    *,
    downloader: Downloader,
    verified: VerifiedFiles,
) -> None:
    pending = [
        pin for pin in source.files if not verified.matches(paths[pin.name], pin)
    ]
    if source.kind in {"hf_zip_members", "hf_files"} and source.repo_id is None:
        # Its files are pinned, but where they are hosted is not named yet:
        # files placed by hand are verified and kept above, never fetched.
        raise CutError(
            f"{source.key}: no repository is named for these files yet"
            + (f"; {source.upload_note}" if source.upload_note else ".")
        )
    if source.kind == "hf_zip_members":
        archive = downloader.hf_file(
            repo_id=source.repo_id,
            repo_type=source.repo_type,
            filename=source.filename,
            revision=source.revision,
        )
        if source.archive_sha256 is not None:
            digest = _sha256_file(archive)
            if digest != source.archive_sha256:
                raise CutError(
                    f"{source.filename} hashes to {digest}, not the pinned "
                    f"{source.archive_sha256}."
                )
        for pin in pending:
            _extract_member(archive, pin, paths[pin.name])
    elif source.kind == "hf_files":
        for pin in pending:
            name = (
                f"{source.path_in_repo}/{pin.name}" if source.path_in_repo else pin.name
            )
            local = downloader.hf_file(
                repo_id=source.repo_id,
                repo_type=source.repo_type,
                filename=name,
                revision=source.revision,
                local_dir=paths[pin.name].parent / ".download",
            )
            _place(local, paths[pin.name], pin, move=True)
    elif source.kind == "url":
        for pin in pending:
            with tempfile.TemporaryDirectory() as scratch:
                local = downloader.url(source.url, Path(scratch) / pin.name)
                _place(local, paths[pin.name], pin, move=True)
    else:
        raise CutError(f"{source.key}: unknown source kind {source.kind!r}.")
    for pin in pending:
        if not verified.matches(paths[pin.name], pin):
            raise CutError(f"{paths[pin.name]} did not verify after install.")


# --------------------------------------------------------------------------- #
# The cut's layout                                                              #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CutPaths:
    """Every path a cut reads or writes, derived from the work dir, label and commit."""

    work_dir: Path
    label: str
    commit: str

    @property
    def inputs(self) -> Path:
        return self.work_dir / "inputs"

    @property
    def cut(self) -> Path:
        return self.work_dir / "cuts" / f"{self.label}-{self.commit[:9]}"

    @property
    def spine_dir(self) -> Path:
        return self.cut / "spine"

    @property
    def spine_h5(self) -> Path:
        return self.spine_dir / SPINE_NAME

    @property
    def dense_spine_dir(self) -> Path:
        """The dense line's spine (``dense-spine``), apart from the national
        cut's one-clone spine, so neither step ever reads the other's."""
        return self.cut / "dense-spine"

    @property
    def dense_spine_h5(self) -> Path:
        return self.dense_spine_dir / SPINE_NAME

    @property
    def dense_spine_profile(self) -> Path:
        """The dense spine's per-node memory profile. A node's record keeps
        the message of a failure it raised, so it lies outside the spine's
        folder and outside every git work tree (the work dir)."""
        return self.cut / "dense-spine-profile"

    @property
    def dense_spine_handoff(self) -> Path:
        return self.cut / "dense-spine-handoff"

    @property
    def run_dir(self) -> Path:
        return self.cut / "national"

    @property
    def reference_dir(self) -> Path:
        return self.cut / "reference"

    @property
    def reference_record(self) -> Path:
        return self.reference_dir / UK_CUT_REFERENCE_RECORD_NAME

    def reference_h5(self, reference: UKCutReference) -> Path:
        return self.reference_dir / reference.filename

    @property
    def reference_input_mass(self) -> Path:
        return self.reference_dir / UK_CUT_REFERENCE_INPUT_MASS_NAME

    @property
    def reference_surface(self) -> Path:
        return self.reference_dir / UK_CUT_REFERENCE_SURFACE_NAME

    @property
    def score_receipt(self) -> Path:
        return self.run_dir / "score_vs_reference.json"

    @property
    def candidate_h5(self) -> Path:
        return self.run_dir / f"{CANDIDATE_NAME}.h5"

    @property
    def release_parent(self) -> Path:
        return self.cut / "release"

    @property
    def release_dir(self) -> Path:
        return self.release_parent / "releases" / RELEASE_ID

    @property
    def logs(self) -> Path:
        return self.cut / "logs"

    @property
    def diagnostics(self) -> Path:
        return self.cut / "diagnostics"

    @property
    def state(self) -> Path:
        return self.cut / "state.json"

    @property
    def receipt(self) -> Path:
        return self.cut / "cut_receipt.json"

    def input_file(self, directory: str, name: str) -> Path:
        return self.inputs / directory / name


def spine_argv(
    paths: CutPaths,
    *,
    python: str,
    staging_local_only: bool,
    spine_h5: Path | None = None,
    n_clones: int = 1,
    stage_profile_dir: Path | None = None,
    frs_years: Sequence[str] | None = None,
) -> list[str]:
    """The spine command, every input taken from the verified inputs dir.

    The national cut's spine takes the defaults: one geographic clone and the
    anchor FRS year alone, at ``paths.spine_h5``. ``dense_spine_argv`` asks
    for the dense line's. ``frs_years`` beyond the anchor add ``--frs-years``
    and each older year's tab directory (microcosm#1765).
    """

    from microcosm.build.uk_runtime.frs_release import uk_frs_anchor_vintage

    def tab(directory: str, name: str) -> str:
        return str(paths.input_file(directory, name))

    anchor = uk_frs_anchor_vintage()
    years = [anchor] if frs_years is None else list(frs_years)
    argv = [
        python,
        str(REPO_ROOT / "tools/build_uk_frs_spine.py"),
        "--frs-raw-dir", str(paths.inputs / f"frs_{anchor}"),
        "--spi-tab", tab("spi_2022_23", "put2223uk.tab"),
        "--hmrc-ods", tab("hmrc", "Collated_Tables_3_1_to_3_11_2324.ods"),
        "--was-tab", tab("was_round_8", "was_round_8_hhold_eul_may_2025_230525.tab"),
        "--was-person-tab",
        tab("was_round_8", "was_round_8_person_eul_may_2025_230525.tab"),
        "--nts-household-tab", tab("nts_2002_2024", "household_eul_2002-2024.tab"),
        "--nts-individual-tab", tab("nts_2002_2024", "individual_eul_2002-2024.tab"),
        "--nts-trip-tab", tab("nts_2002_2024", "trip_eul_2002-2024.tab"),
        "--nts-stage-tab", tab("nts_2002_2024", "stage_eul_2002-2024.tab"),
        "--nts-ticket-tab", tab("nts_2002_2024", "ticket_eul_2002-2024.tab"),
        "--nts-vehicle-tab", tab("nts_2002_2024", "vehicle_eul_2002-2024.tab"),
        "--lcfs-hh-tab", tab("lcfs_2024_25", "dvhh_uk_anon_v3_2024.tab"),
        "--lcfs-person-tab", tab("lcfs_2024_25", "dvper_uk_anon_2024.tab"),
        "--etb-tab", tab("etb_1977_2024", "householdv2_1977-2024.tab"),
        "--aps-tab", tab("aps_2024_25", "apsp_a24m25_eul_pwta22.tab"),
        "--release-candidate",
        "--spine-h5", str(paths.spine_h5 if spine_h5 is None else spine_h5),
    ]  # fmt: skip
    # The conditioned atomic-area supports the area stages draw on
    # (microcosm#931), held by the spine to sources.yaml's register.
    for system, flag in CONDITIONED_SUPPORT_FLAGS.items():
        argv += [
            flag,
            tab(CONDITIONED_SUPPORTS_DIRECTORY, conditioned_support_file(system)),
        ]
    if n_clones != 1:
        argv += ["--n-clones", str(n_clones)]
    if years != [anchor]:
        argv += ["--frs-years", *years]
        for vintage in years:
            if vintage != anchor:
                argv.append(
                    f"--frs-raw-dir={vintage}={paths.inputs / f'frs_{vintage}'}"
                )
    if stage_profile_dir is not None:
        argv += ["--stage-profile-dir", str(stage_profile_dir)]
    if staging_local_only:
        argv.append("--staging-local-only")
    return argv


def dense_spine_argv(paths: CutPaths, *, python: str) -> list[str]:
    """The dense line's spine (microcosm#931): a release candidate at the
    local doctrine's geographic clones and FRS years (microcosm#1765), the
    local recipe, with the per-node memory profile the plan's guard reads.
    Its telemetry stays local."""

    from microcosm.build.uk_runtime.local_doctrine import (
        UK_LOCAL_CLONE_COUNT,
        UK_LOCAL_FRS_YEARS,
    )

    return spine_argv(
        paths,
        python=python,
        staging_local_only=True,
        spine_h5=paths.dense_spine_h5,
        n_clones=UK_LOCAL_CLONE_COUNT,
        stage_profile_dir=paths.dense_spine_profile,
        frs_years=UK_LOCAL_FRS_YEARS,
    )


def national_argv(
    paths: CutPaths,
    *,
    python: str,
    spine_sha256: str,
    sources: Mapping[str, InputSource],
    reference: UKCutReference,
    dry_run: bool,
    logbook_prev_row_digest: str | None = None,
) -> list[str]:
    chronicle = {pin.name: pin.sha256 for pin in sources["chronicle_uk"].files}
    argv = [
        python,
        str(REPO_ROOT / "tools/build_uk_full.py"),
        "--release-role", "national",
        "--input-h5", str(paths.spine_h5),
        "--input-sha256", spine_sha256,
        "--ledger-facts", str(paths.inputs / "chronicle_uk"),
        "--ledger-facts-sha256", chronicle["consumer_facts.jsonl"],
        "--ledger-manifest-sha256", chronicle["manifest.json"],
        "--reference-h5", str(paths.reference_h5(reference)),
        "--reference-record", str(paths.reference_record),
        "--out", str(paths.run_dir),
    ]  # fmt: skip
    if logbook_prev_row_digest:
        argv += ["--logbook-prev-row-digest", logbook_prev_row_digest]
    if dry_run:
        argv.append("--dry-run")
    return argv


def score_argv(
    paths: CutPaths, *, python: str, candidate_sha256: str, reference: UKCutReference
) -> list[str]:
    return [
        python,
        str(REPO_ROOT / "tools/score_uk_national_candidate.py"),
        "--candidate-h5", str(paths.candidate_h5),
        "--candidate-sha256", candidate_sha256,
        "--reference-h5", str(paths.reference_h5(reference)),
        "--reference-record", str(paths.reference_record),
        "--registry-json", str(paths.run_dir / "national_target_registry.json"),
        "--band-edge-registry-json",
        str(paths.run_dir / "national_contract_registry.json"),
        "--output-json", str(paths.score_receipt),
    ]  # fmt: skip


def certify_argv(
    paths: CutPaths,
    *,
    python: str,
    candidate_sha256: str,
    spine_sha256: str,
    sources: Mapping,
    logbook_prev_row_digest: str | None = None,
) -> list[str]:
    chronicle = {pin.name: pin.sha256 for pin in sources["chronicle_uk"].files}
    argv = [
        python,
        str(REPO_ROOT / "tools/certify_uk_release_cut.py"),
        "--candidate-h5", str(paths.candidate_h5),
        "--candidate-sha256", candidate_sha256,
        "--candidate-name", CANDIDATE_NAME,
        "--spine-h5", str(paths.spine_h5),
        "--spine-sha256", spine_sha256,
        "--diagnostics-json", str(paths.run_dir / "calibration_diagnostics.json"),
        "--build-record-json", str(paths.run_dir / "build_record.json"),
        "--seam-gate-report",
        str(paths.run_dir / f"{CANDIDATE_NAME}.terminal_gates.json"),
        "--ledger-facts", str(paths.inputs / "chronicle_uk"),
        "--ledger-facts-sha256", chronicle["consumer_facts.jsonl"],
        "--ledger-manifest-sha256", chronicle["manifest.json"],
        "--input-mass-reference", str(paths.reference_input_mass),
        "--reference-surface", str(paths.reference_surface),
        "--score-receipt", str(paths.score_receipt),
        "--reference-record", str(paths.reference_record),
        "--release-id", RELEASE_ID,
    ]  # fmt: skip
    # The conditioned supports the spine read, from which the certifier
    # recomputes the spine's area definition (microcosm#931).
    from microcosm.build.uk_runtime.spine_build import SPINE_SUPPORT_FLAGS

    for system, flag in SPINE_SUPPORT_FLAGS.items():
        argv += [
            flag,
            str(
                paths.input_file(
                    CONDITIONED_SUPPORTS_DIRECTORY, conditioned_support_file(system)
                )
            ),
        ]
    if logbook_prev_row_digest:
        argv += ["--logbook-prev-row-digest", logbook_prev_row_digest]
    return argv


def assemble_argv(paths: CutPaths, *, python: str) -> list[str]:
    return [
        python,
        str(REPO_ROOT / "tools/assemble_uk_release_dir.py"),
        "--candidate-h5", str(paths.candidate_h5),
        "--spine-h5", str(paths.spine_h5),
        "--certification-json",
        str(paths.run_dir / f"{CANDIDATE_NAME}.release_certification.json"),
        "--build-record-json", str(paths.run_dir / "build_record.json"),
        "--diagnostics-json", str(paths.run_dir / "calibration_diagnostics.json"),
        "--seam-gate-report",
        str(paths.run_dir / f"{CANDIDATE_NAME}.terminal_gates.json"),
        "--release-cut-gate-json",
        str(paths.run_dir / f"{CANDIDATE_NAME}.release_cut_gates.json"),
        "--score-receipt", str(paths.score_receipt),
        "--out-dir", "releases",
    ]  # fmt: skip


def publish_argv(paths: CutPaths, *, python: str, preflight_only: bool) -> list[str]:
    """Publish the build into its folder; never make it the current build.

    The assembler leaves the dataset and its calibration beside the
    candidate, outside the release directory, so that is the artifact root.
    """

    argv = [
        python, "-m", PUBLISHER_MODULE, str(paths.release_dir),
        "--repo-id", PUBLISH_REPO,
        "--artifact-root", str(paths.candidate_h5.parent),
    ]  # fmt: skip
    if preflight_only:
        argv.append("--preflight-only")
    return argv


def promote_command(paths: CutPaths) -> str:
    """Make the published build the release's current build (printed only)."""

    return shlex.join(
        [
            "uv", "run", "--no-sync", "python", "-m", PUBLISHER_MODULE,
            str(paths.release_dir), "--repo-id", PUBLISH_REPO, "--promote",
        ]
    )  # fmt: skip


# --------------------------------------------------------------------------- #
# Done-checks                                                                   #
# --------------------------------------------------------------------------- #


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def spine_sha256(paths: CutPaths, h5: Path | None = None) -> str | None:
    h5 = paths.spine_h5 if h5 is None else h5
    sidecar = h5.with_name(h5.name + ".sha256")
    try:
        return sidecar.read_text().split()[0]
    except (FileNotFoundError, IndexError):
        return None


def spine_done(paths: CutPaths, h5: Path | None = None) -> tuple[bool, str]:
    """A complete spine: H5, sidecars, matching digest, shippable gate report.

    ``h5`` names another spine of the cut (the dense spine's); by default the
    national cut's.
    """

    h5 = paths.spine_h5 if h5 is None else h5
    if not h5.exists():
        return False, "no spine yet"
    recorded = spine_sha256(paths, h5)
    for suffix in (".build.json", ".spine_gates.json"):
        if not h5.with_suffix(suffix).exists():
            return False, f"spine sidecar {h5.with_suffix(suffix).name} is missing"
    if recorded is None:
        return False, "spine .sha256 sidecar is missing"
    if _sha256_file(h5) != recorded:
        return False, "spine H5 does not match its .sha256 sidecar"
    gates = _read_json(h5.with_suffix(".spine_gates.json")) or {}
    if gates.get("shippable") is not True:
        return False, "spine gate report is not shippable"
    return True, f"spine {recorded}"


def national_done(paths: CutPaths) -> tuple[bool, str]:
    record = _read_json(paths.run_dir / "build_record.json")
    if record is None:
        return False, "no build_record.json"
    for name in (
        f"{CANDIDATE_NAME}.h5",
        "calibration_diagnostics.json",
        f"{CANDIDATE_NAME}.terminal_gates.json",
        "national_target_registry.json",
        "national_contract_registry.json",
    ):
        if not (paths.run_dir / name).exists():
            return False, f"{name} is missing"
    expected = (record.get("artifacts") or {}).get("staging_h5", {}).get("sha256")
    if not expected or _sha256_file(paths.candidate_h5) != expected:
        return False, "candidate H5 does not match build_record.json"
    return True, f"candidate {expected}"


def candidate_sha256(paths: CutPaths) -> str:
    record = _read_json(paths.run_dir / "build_record.json") or {}
    return str(record["artifacts"]["staging_h5"]["sha256"])


def reference_done(paths: CutPaths) -> tuple[bool, str]:
    """The cut's reference: a record, and the file it names."""

    if not paths.reference_record.exists():
        return False, "no reference yet"
    try:
        reference = read_uk_cut_reference(paths.reference_record)
        verify_uk_cut_reference_file(reference, paths.reference_h5(reference))
    except ValueError as error:
        return False, str(error)
    evidence, detail = uk_cut_reference_evidence_done(reference, paths.reference_dir)
    if not evidence:
        return False, detail
    return True, f"compared with {reference.label}"


def cut_reference(paths: CutPaths) -> UKCutReference:
    """The reference the cut recorded; a step that needs it refuses without it."""

    done, detail = reference_done(paths)
    if not done:
        raise CutError(f"the cut has no usable reference: {detail}.")
    return read_uk_cut_reference(paths.reference_record)


def _names_the_reference(record: object, reference: UKCutReference) -> bool:
    return isinstance(record, Mapping) and (
        record.get("release"),
        record.get("build"),
        record.get("sha256"),
    ) == (reference.release, reference.build, reference.sha256)


def score_done(paths: CutPaths) -> tuple[bool, str]:
    """The fields the certifier reads: the candidate and the reference scored."""

    receipt = _read_json(paths.score_receipt)
    if receipt is None:
        return False, "no score receipt"
    scored = ((receipt.get("artifacts") or {}).get("candidate") or {}).get("sha256")
    if scored != candidate_sha256(paths):
        return False, "score receipt names another candidate"
    if (receipt.get("evaluation") or {}).get("schema_version") != 2:
        return False, "score receipt is not a head-to-head with the reference"
    reference = cut_reference(paths)
    if not _names_the_reference(receipt.get("reference"), reference):
        return False, "score receipt compared with another reference"
    return True, f"compared with {reference.label}"


def certify_done(paths: CutPaths) -> tuple[bool, str]:
    cert = _read_json(paths.run_dir / f"{CANDIDATE_NAME}.release_certification.json")
    if cert is None:
        return False, "no release certification"
    if cert.get("shippable") is not True:
        return False, "certification is not shippable"
    if (cert.get("candidate") or {}).get("sha256") != candidate_sha256(paths):
        return False, "certification names another candidate"
    if not _names_the_reference(cert.get("reference"), cut_reference(paths)):
        return False, "certification names another reference"
    return True, "certified shippable"


def assemble_done(paths: CutPaths) -> tuple[bool, str]:
    manifest = paths.release_dir / "release_manifest.json"
    summary = _read_json(paths.cut / "assemble_summary.json")
    if not manifest.exists():
        return False, "no release directory"
    if summary is None or not summary.get("build"):
        return False, "release directory exists but its assembly summary is missing"
    return True, f"assembled {summary['build']}"


# --------------------------------------------------------------------------- #
# Preflight                                                                     #
# --------------------------------------------------------------------------- #


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    blocking: bool = True


def _git(*argv: str, cwd: Path = REPO_ROOT) -> str:
    return subprocess.check_output(["git", *argv], cwd=cwd, text=True).strip()


def git_checks(*, allow_off_main: str | None) -> list[Check]:
    checks = []
    dirty = _git("status", "--porcelain", "--untracked-files=no")
    checks.append(Check("clean checkout", not dirty, dirty or "clean"))
    head = _git("rev-parse", "HEAD")
    subprocess.run(
        ["git", "fetch", "--quiet", "origin", "main"], cwd=REPO_ROOT, check=False
    )
    on_main = (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", head, "origin/main"],
            cwd=REPO_ROOT,
            check=False,
        ).returncode
        == 0
    )
    if on_main:
        checks.append(Check("commit on origin/main", True, head))
    else:
        pushed = bool(_git("branch", "-r", "--contains", head))
        checks.append(
            Check(
                "commit on origin/main",
                bool(allow_off_main) and pushed,
                (
                    f"{head} is not on origin/main"
                    + (
                        f"; allowed ({allow_off_main})"
                        if allow_off_main and pushed
                        else "; build from main, or pass --allow-off-main "
                        "'<who agreed and why>' for a pushed commit"
                    )
                ),
            )
        )
    return checks


def environment_checks() -> list[Check]:
    checks = []
    import microcosm.build as build_package

    location = Path(build_package.__file__).resolve()
    checks.append(
        Check(
            "env built from this checkout",
            REPO_ROOT in location.parents,
            f"microcosm.build from {location}",
        )
    )
    try:
        from microcosm.build.uk_runtime.hmrc_uprating import (
            assert_installed_engine_is_pinned,
        )

        version = assert_installed_engine_is_pinned()
        checks.append(Check("policyengine-uk pinned", True, str(version)))
    except Exception as error:
        checks.append(Check("policyengine-uk pinned", False, str(error)))
    return checks


def cut_signed_reports(paths: CutPaths) -> list[Path]:
    """The signed reports of the steps this cut has finished, in step order.

    A step's report counts only once the step's done-check passes, so an
    unfinished attempt about to be moved aside (``--retry-spine``,
    ``--retry-national``) never binds the key. These are the reports the
    assembler collects.
    """

    reports: list[Path] = []
    if not spine_done(paths)[0]:
        return reports
    reports.append(paths.spine_h5.with_suffix(".spine_gates.json"))
    if not national_done(paths)[0]:
        return reports
    reports.append(paths.run_dir / f"{CANDIDATE_NAME}.terminal_gates.json")
    if certify_done(paths)[0]:
        reports += [
            paths.run_dir / f"{CANDIDATE_NAME}.release_cut_gates.json",
            paths.run_dir / f"{CANDIDATE_NAME}.release_certification.json",
        ]
    return reports


def signed_report_fingerprints(reports: Sequence[Path]) -> dict[str, str]:
    """Each signed report's ``attestation.signing_key_sha256``, by file name.

    An unsigned report (no attestation, or a null fingerprint) is left out.
    """

    found: dict[str, str] = {}
    for report in reports:
        payload = _read_json(report)
        if payload is None:
            raise CutError(f"{report} is not a readable JSON report.")
        fingerprint = (payload.get("attestation") or {}).get("signing_key_sha256")
        if fingerprint:
            found[report.name] = str(fingerprint)
    return found


def reports_signing_key(reports: Sequence[Path]) -> str | None:
    """The fingerprint of the one key that signed these reports, if any."""

    fingerprints = signed_report_fingerprints(reports)
    signers = set(fingerprints.values())
    if len(signers) > 1:
        raise CutError(
            "this cut's reports were signed by more than one key "
            f"({fingerprints}); certification verifies every part with one "
            "key, so start a fresh cut with a new --label."
        )
    return signers.pop() if signers else None


def cut_signing_key(paths: CutPaths) -> str | None:
    """The fingerprint of the one key that signed this cut so far, if any."""

    return reports_signing_key(cut_signed_reports(paths))


def signing_key_check(
    *, paths: CutPaths | None = None, environ: Mapping[str, str] | None = None
) -> Check:
    """The key in the environment is registered and is this cut's signer.

    HMAC verification needs the secret that signed, and certification
    verifies the spine and seam reports with the one key in the environment,
    so a cut resumes only under the key its reports carry. Once certified,
    the remaining steps only verify, so a signer retired since then still
    finishes the cut.
    """

    from microcosm.data.gate_signing_keys import (
        UK_GATE_SIGNING_KEY_ENV,
        GateSigningKeyError,
        decode_gate_signing_key,
        gate_signing_key_fingerprint,
        registered_gate_signing_key,
        require_registered_gate_signing_key,
    )

    environ = os.environ if environ is None else environ
    try:
        reports = cut_signed_reports(paths) if paths is not None else []
        signer = reports_signing_key(reports)
    except CutError as error:
        return Check("signing key registered", False, str(error))
    certified = any(r.name.endswith(".release_certification.json") for r in reports)
    try:
        key = decode_gate_signing_key(
            environ.get(UK_GATE_SIGNING_KEY_ENV), env=UK_GATE_SIGNING_KEY_ENV
        )
        require_registered_gate_signing_key(
            "uk", key, purpose="verify" if certified else "sign"
        )
    except GateSigningKeyError as error:
        return Check("signing key registered", False, str(error))
    fingerprint = gate_signing_key_fingerprint(key)
    if signer is not None and signer != fingerprint:
        entry = registered_gate_signing_key("uk", signer)
        holder = f"{entry.label}, held by {entry.custodian}" if entry else "a key"
        return Check(
            "signing key registered",
            False,
            f"this cut was signed by {holder} ({signer}), not the key in "
            f"{UK_GATE_SIGNING_KEY_ENV} ({fingerprint}); resume it with that "
            "key, or start a fresh cut with a new --label.",
        )
    detail = fingerprint + ("; this cut's signer" if signer else "")
    return Check("signing key registered", True, detail)


def _preflight_emitter():
    """A short-lived emitter with only its Hugging Face module, without the key.

    The emitter inherits this process's environment, and preflight signs
    nothing, so the key leaves the environment while the emitter starts.
    """

    from microcosm.build.telemetry_emitter import start_bundle_emitter
    from microcosm.data.gate_signing_keys import UK_GATE_SIGNING_KEY_ENV

    key = os.environ.pop(UK_GATE_SIGNING_KEY_ENV, None)
    try:
        return start_bundle_emitter()
    finally:
        if key is not None:
            os.environ[UK_GATE_SIGNING_KEY_ENV] = key


def _error_detail(error: Exception) -> str:
    message = " ".join(str(error).split())
    return (
        f"{type(error).__name__}: {message[:300]}" if message else type(error).__name__
    )


def hub_checks() -> list[Check]:
    """Write access as the build reaches the Hub: through the installed emitter.

    The spine and the national build hand their uploads to the separately
    installed ``microcosm-emitter`` (microcosm#1460), and the national build
    asks it to check write access only once it starts. The same check here
    refuses a missing or outdated emitter, or a token that cannot write,
    before anything is built. Starting the emitter also resumes any hand-over
    a build on this machine left queued, as every build's emitter does.
    """

    checks = []
    if not os.environ.get("HF_TOKEN"):
        return [
            Check("HF_TOKEN", False, "export HF_TOKEN (write to the release repos)")
        ]
    from microcosm.build.staging_dataset import hub_offline, write_access_problem

    if hub_offline():
        return [
            Check(
                "Hugging Face online",
                False,
                "unset HF_HUB_OFFLINE and TRANSFORMERS_OFFLINE: the emitter "
                "could not upload",
            )
        ]
    try:
        emitter = _preflight_emitter()
        try:
            for repo in (PUBLISH_REPO, TELEMETRY_REPO):
                # An unread write scope passes with a warning, as in the build.
                problem = write_access_problem(emitter, repo, action="the cut's upload")
                checks.append(
                    Check(
                        f"write {repo}",
                        problem is None,
                        problem or "the emitter's write-access check passed",
                    )
                )
        finally:
            emitter.close()
    except Exception as error:
        checks.append(Check("Hugging Face reachable", False, _error_detail(error)))
    return checks


def register_expiry_check(today: date, *, warn_days: int = 7) -> Check:
    earliest: tuple[str, str] | None = None
    for path in sorted(UK_DIR.glob("*.json")):
        text = path.read_text()
        if "expires_on" not in text:
            continue
        for match in _expiries(json.loads(text)):
            if earliest is None or match < earliest[0]:
                earliest = (match, path.name)
    if earliest is None:
        return Check("register expiries", True, "none")
    days = (date.fromisoformat(earliest[0]) - today).days
    detail = f"earliest {earliest[0]} in {earliest[1]} ({days} days)"
    if days < 0:
        return Check("register expiries", False, detail + ": expired")
    # An entry expiring soon still builds today; say so without blocking.
    return Check("register expiries", days >= warn_days, detail, blocking=False)


def _expiries(node: object):
    if isinstance(node, Mapping):
        value = node.get("expires_on")
        if isinstance(value, str) and len(value) == 10:
            yield value
        for child in node.values():
            yield from _expiries(child)
    elif isinstance(node, list):
        for child in node:
            yield from _expiries(child)


def host_checks(
    work_dir: Path,
    *,
    min_free_gb: float,
    reservation_tool: Path | None = None,
    reservation_caller: str | None = None,
) -> list[Check]:
    """Disk, power and load, and a host reservation only where one is configured.

    A reservation tool belongs to one machine, so the check runs only when the
    operator names the tool and the caller; a named tool that is missing fails
    rather than being skipped.
    """

    if (reservation_tool is None) != (reservation_caller is None):
        raise CutError("a host reservation needs both its tool and its caller.")
    checks = []
    probe = next(
        (path for path in (work_dir, *work_dir.parents) if path.exists()), Path.home()
    )
    usage = shutil.disk_usage(probe)
    free_gb = usage.free / 1e9
    checks.append(
        Check(
            "free disk",
            free_gb >= min_free_gb,
            f"{free_gb:.1f} GB free; floor {min_free_gb:.0f} GB",
        )
    )
    if platform.system() == "Darwin":
        power = subprocess.run(
            ["pmset", "-g", "batt"], capture_output=True, text=True, check=False
        ).stdout
        on_ac = "AC Power" in power.splitlines()[0] if power else True
        checks.append(
            Check(
                "on AC power",
                on_ac,
                "AC" if on_ac else "on battery: a closed lid stops long runs",
                blocking=False,
            )
        )
    load5 = os.getloadavg()[1]
    checks.append(
        Check(
            "load",
            True,
            f"load5 {load5:.1f} on {os.cpu_count()} CPUs",
            blocking=False,
        )
    )
    if reservation_tool is not None:
        if not reservation_tool.is_file():
            checks.append(
                Check("host reservation", False, f"{reservation_tool} not found")
            )
            return checks
        allowed = subprocess.run(
            [sys.executable, str(reservation_tool), "allowed", reservation_caller],
            capture_output=True,
            text=True,
            check=False,
        )
        checks.append(
            Check(
                "host reservation",
                allowed.returncode == 0,
                (allowed.stdout or allowed.stderr).strip()[:200] or "allowed",
            )
        )
    return checks


#: Where a Linux container's memory limit is read: cgroup v2's file, then
#: cgroup v1's.
_CGROUP_MEMORY_LIMITS = (
    Path("/sys/fs/cgroup/memory.max"),
    Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
)
#: A cgroup v1 limit at or above this many bytes is its "no limit", a value
#: near 2**63.
_CGROUP_NO_LIMIT_BYTES = 2**60


def container_memory_limit_gib(
    paths: Sequence[Path] = _CGROUP_MEMORY_LIMITS,
) -> float | None:
    """A Linux container's memory limit in GiB, or None where none is set or
    none can be read: the first of ``paths`` that reads, where cgroup v2's
    ``max`` and cgroup v1's near-2**63 value both mean no limit
    (microcosm#931)."""

    for path in paths:
        try:
            text = path.read_text(encoding="ascii").strip()
        except OSError:
            continue
        if text == "max":
            return None
        try:
            limit = int(text)
        except ValueError:
            continue
        if limit <= 0 or limit >= _CGROUP_NO_LIMIT_BYTES:
            return None
        return limit / 2**30
    return None


def physical_memory_gib() -> float | None:
    """The memory this host gives a build, in GiB: its physical memory, or a
    container's limit where that is lower (microcosm#931); None where the
    system does not give its physical memory."""

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):  # no sysconf, or no such name
        return None
    if page_size <= 0 or pages <= 0:  # sysconf's -1: the value is indeterminate
        return None
    host = page_size * pages / 2**30
    limit = container_memory_limit_gib()
    return host if limit is None else min(host, limit)


def _memory_floor_gib(value: str) -> float:
    """``--min-memory-gib``: a finite number of GiB, zero or less for none."""

    floor = float(value)
    if not math.isfinite(floor):
        raise argparse.ArgumentTypeError(
            "--min-memory-gib must be a finite number of GiB (0 for none)"
        )
    return floor


def memory_check(min_memory_gib: float, *, physical_gib: float | None = None) -> Check:
    """This host's physical memory against a floor; the host is read only when
    ``physical_gib`` is not given.

    A memory that cannot be read blocks, unless the floor is zero or less,
    which is no floor.
    """

    if not math.isfinite(min_memory_gib):
        return Check(
            "physical memory",
            False,
            "the floor is not a finite number of GiB "
            "(--min-memory-gib 0 builds without one)",
        )
    physical = physical_memory_gib() if physical_gib is None else physical_gib
    if physical is None:
        if min_memory_gib <= 0:
            return Check("physical memory", True, "could not be read; no floor")
        return Check(
            "physical memory",
            False,
            f"could not be read; floor {min_memory_gib:g} GiB "
            "(--min-memory-gib 0 builds without one)",
        )
    detail = f"{physical:.1f} GiB; floor {min_memory_gib:g} GiB"
    if physical < min_memory_gib:
        return Check(
            "physical memory",
            False,
            detail + ": too little for the dense spine's peak; "
            "--min-memory-gib lowers the floor",
        )
    return Check("physical memory", True, detail)


def contract_pin_check(python: str) -> Check:
    tests = [
        "packages/microcosm-build/tests/engine_free/shared/test_gate_battery_contract_pins.py",
        "packages/microcosm-data/tests/engine_free/shared/test_contract.py",
    ]
    run = subprocess.run(
        [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-x", *tests],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=step_environment("contract-pin-check"),
        check=False,
    )
    return Check(
        "contract pins agree with the gate spec",
        run.returncode == 0,
        _pytest_detail(run),
    )


def surfaces_check(python: str, chronicle_dir: Path) -> Check:
    """The feed-gated surface tests that skip in CI (runbook: stale receipts)."""

    env = {
        **step_environment("surface-check"),
        "CHRONICLE_UK_FACTS": str(chronicle_dir),
    }
    run = subprocess.run(
        [
            python, "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "packages/microcosm-build/tests/engine_free/uk/test_uk_target_references.py",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )  # fmt: skip
    return Check(
        "target surfaces current against the pinned feed",
        run.returncode == 0,
        _pytest_detail(run),
    )


def _pytest_detail(run: subprocess.CompletedProcess) -> str:
    """The repo's addopts already pass -q, so the summary line may be absent:
    report the exit code and any failing test ids instead."""

    failed = [
        line.split()[1]
        for line in (run.stdout or "").splitlines()
        if line.startswith(("FAILED ", "ERROR "))
    ]
    if run.returncode == 0:
        return "passed"
    return f"exit {run.returncode}" + (f": {', '.join(failed[:5])}" if failed else "")


# --------------------------------------------------------------------------- #
# Running steps                                                                 #
# --------------------------------------------------------------------------- #


@dataclass
class Runner:
    paths: CutPaths
    sources: Mapping[str, InputSource]
    python: str = sys.executable
    execute: Callable[[list[str], Path, Path, dict[str, str]], int] | None = None
    log: Callable[[str], None] = print

    def __post_init__(self) -> None:
        if self.execute is None:
            self.execute = _execute

    def state(self) -> dict[str, Any]:
        return _read_json(self.paths.state) or {
            "label": self.paths.label,
            "commit": self.paths.commit,
            "steps": {},
        }

    def record(self, step: str, **fields: Any) -> None:
        state = self.state()
        state["steps"].setdefault(step, {}).update(fields)
        self.paths.cut.mkdir(parents=True, exist_ok=True)
        tmp = self.paths.state.with_name("state.json.tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
        tmp.replace(self.paths.state)

    def run(self, step: str, argv: list[str], *, cwd: Path = REPO_ROOT) -> None:
        self.paths.logs.mkdir(parents=True, exist_ok=True)
        log_path = self.paths.logs / f"{step}.log"
        started = time.monotonic()
        self.record(step, status="running", started_at=_now(), argv=argv)
        self.log(f"[{step}] {shlex.join(argv)}")
        code = self.execute(argv, cwd, log_path, step_environment(step))
        seconds = round(time.monotonic() - started, 1)
        if code != 0:
            self.record(step, status="failed", exit_code=code, seconds=seconds)
            raise CutError(f"{step} exited {code}; see {log_path}")
        self.record(step, status="done", finished_at=_now(), seconds=seconds)


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _execute(argv: list[str], cwd: Path, log_path: Path, env: dict[str, str]) -> int:
    """Run one step, teeing its output to the console and its log."""

    with log_path.open("a") as log:
        log.write(f"\n# {_now()} $ {shlex.join(argv)}\n")
        log.flush()
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return process.wait()


def _superseded(path: Path) -> Path:
    """Where a failed attempt's evidence goes when a step is retried."""

    return path.with_name(
        f"{path.name}.superseded-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
    )


def _set_aside(runner: Runner, step: str, *paths: Path) -> None:
    """Keep a failed attempt's outputs, signed failure reports included."""

    for path in paths:
        if path.exists():
            aside = _superseded(path)
            path.rename(aside)
            runner.log(
                f"[{step}] kept the earlier attempt's {path.name} as {aside.name}"
            )


def run_spine(runner: Runner, *, staging_local_only: bool, retry: bool = False) -> None:
    paths = runner.paths
    done, detail = spine_done(paths)
    if done:
        runner.log(f"[spine] done: {detail}")
        return
    if paths.spine_dir.exists() and any(paths.spine_dir.iterdir()):
        # A gate-blocked spine writes its signed .spine_gates.json before any
        # H5, and the builder deletes its sidecars on start: never rerun over
        # an attempt, move the whole attempt aside instead.
        if not retry:
            raise CutError(
                f"{paths.spine_dir} holds an unfinished spine attempt ({detail}); "
                "pass --retry-spine to move it aside and build a fresh one."
            )
        aside = paths.spine_dir.with_name(
            f"spine.failed-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
        )
        paths.spine_dir.rename(aside)
        runner.log(f"[spine] moved the unfinished attempt to {aside}")
    paths.spine_dir.mkdir(parents=True, exist_ok=True)
    runner.run(
        "spine",
        spine_argv(paths, python=runner.python, staging_local_only=staging_local_only),
    )
    done, detail = spine_done(paths)
    if not done:
        raise CutError(f"the spine finished but is not usable: {detail}")


_SPINE_STEM = SPINE_NAME.removesuffix(".h5")
#: What a dense build binds from a spine it did not build: the H5
#: (``--input-h5``), its digest (``--input-sha256``), its build sidecar and
#: its gate report.
DENSE_SPINE_BOUND_FILES = (
    SPINE_NAME,
    f"{SPINE_NAME}.sha256",
    f"{_SPINE_STEM}.build.json",
    f"{_SPINE_STEM}.spine_gates.json",
)
#: Handed over beside them when the spine wrote it: the HMRC replay report.
DENSE_SPINE_EXTRA_FILES = (f"{_SPINE_STEM}.hmrc_replay.json",)


def run_dense_spine(runner: Runner, *, retry: bool = False) -> None:
    """Build the dense line's spine once; resumable like every step.

    An unfinished attempt is kept. With ``--retry-spine`` it moves aside
    with its memory profile, so a profile never mixes two attempts.
    """

    paths = runner.paths
    done, detail = spine_done(paths, paths.dense_spine_h5)
    if done:
        runner.log(f"[dense-spine] done: {detail}")
        return
    started = [
        path
        for path in (paths.dense_spine_dir, paths.dense_spine_profile)
        if path.exists() and any(path.iterdir())
    ]
    if started:
        if not retry:
            raise CutError(
                f"{paths.dense_spine_dir} holds an unfinished spine attempt "
                f"({detail}); pass --retry-spine to move it aside and build a "
                "fresh one."
            )
        stamp = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
        for path in (paths.dense_spine_dir, paths.dense_spine_profile):
            if path.exists():
                aside = path.with_name(f"{path.name}.failed-{stamp}")
                path.rename(aside)
                runner.log(f"[dense-spine] moved the unfinished attempt to {aside}")
    paths.dense_spine_dir.mkdir(parents=True, exist_ok=True)
    paths.dense_spine_profile.mkdir(mode=0o700, parents=True, exist_ok=True)
    runner.run("dense-spine", dense_spine_argv(paths, python=runner.python))
    done, detail = spine_done(paths, paths.dense_spine_h5)
    if not done:
        raise CutError(f"the dense spine finished but is not usable: {detail}")


def dense_spine_handoff(paths: CutPaths) -> list[Path]:
    """Link a done dense spine's files and its memory profile into
    ``<cut>/dense-spine-handoff/``, the folder the printed upload sends.

    Nothing leaves the machine here. Hard links take no space; a filesystem
    without them gets copies. Returns the handed-over files.
    """

    from microcosm.build.stage_profile import STAGE_PROFILE_FILENAME

    done, detail = spine_done(paths, paths.dense_spine_h5)
    if not done:
        raise CutError(f"no dense spine to hand over: {detail}")
    required = [paths.dense_spine_dir / name for name in DENSE_SPINE_BOUND_FILES]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise CutError(f"the dense spine lacks {', '.join(missing)}.")
    optional = [
        *(paths.dense_spine_dir / name for name in DENSE_SPINE_EXTRA_FILES),
        paths.dense_spine_profile / STAGE_PROFILE_FILENAME,
    ]
    handoff = paths.dense_spine_handoff
    handoff.mkdir(parents=True, exist_ok=True)
    files = [*required, *(path for path in optional if path.is_file())]
    for source in files:
        target = handoff / source.name
        if target.exists():
            if target.samefile(source):
                continue
            # An earlier attempt's link or copy; the spine itself is untouched.
            target.unlink()
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    return [handoff / source.name for source in files]


def dense_spine_upload_command(paths: CutPaths) -> str:
    """The deliberate upload of the hand-off folder to the build-inputs
    repository, under ``spines/<label>-<commit9>/``."""

    name = f"{paths.label}-{paths.commit[:9]}"
    return shlex.join(
        [
            "uv", "run", "--no-sync", "hf", "upload", BUILD_INPUTS_REPO,
            str(paths.dense_spine_handoff), f"spines/{name}",
            "--repo-type", "dataset",
            "--commit-message", f"UK dense spine {name} (microcosm#931)",
        ]
    )  # fmt: skip


def run_reference(
    runner: Runner,
    *,
    re_resolve: bool = False,
    build: str | None = None,
    hub_download=None,
    write_evidence=write_uk_cut_reference_evidence,
) -> UKCutReference:
    """Resolve the current national build once per cut, and keep its record.

    Beside the dataset and its record go the evidence the gates read from it
    (its input-mass totals and carriers, and its surface: the columns it
    exports and the inputs it carries). A reference whose evidence is
    missing gets it written again; nothing re-resolves. ``build`` pins a
    listed build instead of the current one (``--reference-build``, for a
    line with no current build); it is checked and recorded as pinned.
    """

    paths = runner.paths
    if build is not None and not re_resolve and paths.reference_record.exists():
        recorded = read_uk_cut_reference(paths.reference_record)
        if recorded.build != build:
            raise CutError(
                f"the cut compares with {recorded.label}; pass "
                "--re-resolve-reference with --reference-build to move it to "
                f"{build}."
            )
    if re_resolve and (paths.run_dir / "build_record.json").exists():
        # After the cut's own promotion the line's current build is this
        # candidate, and a comparison with itself passes every gate (the review
        # of microcosm#1574). Checked before the recorded reference moves.
        current = check_uk_cut_reference(
            RELEASE_ID, build=build, hub_download=hub_download
        )
        record = _read_json(paths.run_dir / "build_record.json") or {}
        if current.get("sha256") == candidate_sha256(paths) or current.get(
            "build"
        ) == record.get("build_id"):
            raise CutError(
                f"the national line's current build {current.get('build')} is this "
                "cut's own candidate; a cut cannot compare with itself, so keep the "
                "recorded reference (drop --re-resolve-reference)."
            )
    if re_resolve and paths.reference_dir.exists():
        aside = paths.reference_dir.with_name(
            f"reference.superseded-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
        )
        paths.reference_dir.rename(aside)
        runner.log(f"[reference] kept the earlier reference as {aside.name}")
    done, detail = reference_done(paths)
    if done:
        runner.log(f"[reference] done: {detail}")
        return read_uk_cut_reference(paths.reference_record)
    if paths.reference_record.exists():
        reference = read_uk_cut_reference(paths.reference_record)
        try:
            verify_uk_cut_reference_file(reference, paths.reference_h5(reference))
        except ValueError:
            pass
        else:
            try:
                # The change since the baseline continues from the reference's
                # own evidence, which a cut resolved before the record began
                # never kept; without it the chain would restart without a
                # trace (round 2 of the review of microcosm#1574).
                if not (paths.reference_dir / UK_CUT_REFERENCE_EVIDENCE_NAME).is_file():
                    keep_uk_cut_reference_evidence(
                        reference, paths.reference_dir, hub_download=hub_download
                    )
                    runner.log(
                        f"[reference] kept the evidence of {reference.label} again"
                    )
                write_evidence(
                    reference, paths.reference_h5(reference), paths.reference_dir
                )
            except ValueError as error:
                raise CutError(
                    f"the cut's reference evidence cannot be written: {error}"
                ) from error
            runner.log(f"[reference] wrote the evidence for {reference.label}")
            return reference
    if paths.reference_dir.exists():
        raise CutError(
            f"{paths.reference_dir} holds an unusable reference ({detail}); pass "
            "--re-resolve-reference to set it aside and resolve the current "
            "build again."
        )
    runner.record("reference", status="running", started_at=_now())
    try:
        reference = fetch_uk_cut_reference(
            RELEASE_ID, paths.reference_dir, build=build, hub_download=hub_download
        )
        write_evidence(reference, paths.reference_h5(reference), paths.reference_dir)
    except ValueError as error:
        runner.record("reference", status="failed", error=str(error)[:600])
        raise CutError(f"the cut has no reference to compare with: {error}") from error
    runner.record(
        "reference",
        status="done",
        finished_at=_now(),
        reference=reference.label,
        sha256=reference.sha256,
    )
    runner.log(f"[reference] compared with {reference.label} ({reference.sha256})")
    return reference


def run_national(
    runner: Runner, *, retry: bool, logbook_prev_row_digest: str | None
) -> None:
    paths = runner.paths
    done, detail = national_done(paths)
    if done:
        runner.log(f"[national] done: {detail}")
        return
    spine = spine_sha256(paths)
    if spine is None:
        raise CutError("the national step needs a finished spine.")
    if paths.run_dir.exists():
        if not retry:
            raise CutError(
                f"{paths.run_dir} holds an unfinished national run ({detail}); "
                "pass --retry-national to move it aside and start a fresh one."
            )
        aside = paths.run_dir.with_name(
            f"national.failed-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
        )
        paths.run_dir.rename(aside)
        runner.log(f"[national] moved the unfinished run to {aside}")
    common = dict(
        python=runner.python,
        spine_sha256=spine,
        sources=runner.sources,
        reference=cut_reference(paths),
        logbook_prev_row_digest=logbook_prev_row_digest,
    )
    dry_run = runner.state()["steps"].get("national-dry-run", {})
    if dry_run.get("status") != "done":
        runner.run("national-dry-run", national_argv(paths, dry_run=True, **common))
    runner.run("national", national_argv(paths, dry_run=False, **common))
    done, detail = national_done(paths)
    if not done:
        raise CutError(f"the national run finished but is not usable: {detail}")


def run_score(runner: Runner) -> None:
    paths = runner.paths
    done, detail = score_done(paths)
    if done:
        runner.log(f"[score] done: {detail}")
        return
    runner.log(f"[score] re-scoring the candidate ({detail})")
    _set_aside(runner, "score", paths.score_receipt)
    runner.run(
        "score",
        score_argv(
            paths,
            python=runner.python,
            candidate_sha256=candidate_sha256(paths),
            reference=cut_reference(paths),
        ),
    )
    done, detail = score_done(paths)
    if not done:
        raise CutError(f"the comparison with the reference is not usable: {detail}")


def national_logbook_row(paths: CutPaths) -> str:
    """The digest of the national build's own Logbook row.

    The build spools exactly one row under ``logbook-spool/``, named by its
    digest; the certification's row chains on it, as the hand-run launchers
    chain it, so the two never share a predecessor.
    """

    rows = sorted((paths.run_dir / "logbook-spool").glob("*.json"))
    if len(rows) != 1:
        raise CutError(
            f"{paths.run_dir / 'logbook-spool'} holds {len(rows)} Logbook rows; "
            "certification chains on the national build's single row."
        )
    return rows[0].stem


def _refuse_a_withdrawn_reference(paths: CutPaths) -> None:
    """Refuse to certify or publish against a build withdrawn since the fetch.

    Withdrawal is checked at fetch; a build withdrawn since must neither
    certify nor publish (the review of microcosm#1574). Read-only: the cut
    keeps its record.
    """

    withdrawn = uk_cut_reference_withdrawal(cut_reference(paths))
    if withdrawn:
        raise CutError(
            f"{withdrawn}; the cut keeps its recorded reference, so pass "
            "--re-resolve-reference to compare with the line's current build, "
            "which certifies the cut again."
        )


def run_certify(runner: Runner) -> None:
    paths = runner.paths
    # Before the early return: a cut certified against a build withdrawn
    # since must not go on to publish (round 2 of the review).
    _refuse_a_withdrawn_reference(paths)
    done, detail = certify_done(paths)
    if done:
        runner.log(f"[certify] done: {detail}")
        return
    _set_aside(
        runner,
        "certify",
        paths.run_dir / f"{CANDIDATE_NAME}.release_cut_gates.json",
        paths.run_dir / f"{CANDIDATE_NAME}.release_certification.json",
    )
    runner.run(
        "certify",
        certify_argv(
            paths,
            python=runner.python,
            candidate_sha256=candidate_sha256(paths),
            spine_sha256=spine_sha256(paths),
            sources=runner.sources,
            logbook_prev_row_digest=national_logbook_row(paths),
        ),
    )
    done, detail = certify_done(paths)
    if not done:
        raise CutError(f"the release cut is not certified: {detail}")


def stage1_done(paths: CutPaths, previous_h5: Path) -> tuple[bool, str]:
    """The comparison exists and measured exactly these two files."""

    report = _read_json(paths.diagnostics / "stage1_comparison.json")
    if report is None:
        return False, "no stage-1 comparison"
    measured = report.get("artifacts") or {}
    expected = {
        "candidate": candidate_sha256(paths),
        "previous": _sha256_file(previous_h5),
    }
    for label, sha256 in expected.items():
        if (measured.get(label) or {}).get("sha256") != sha256:
            return False, f"the comparison measured another {label} file"
    return True, "stage-1 comparison current"


def run_stage1(runner: Runner, previous_h5: Path | None) -> None:
    paths = runner.paths
    output = paths.diagnostics / "stage1_comparison.json"
    if previous_h5 is None and reference_done(paths)[0]:
        # The interim stage-1 comparison (microcosm#1276) is with the cut's
        # own reference unless the operator names another file.
        previous_h5 = paths.reference_h5(cut_reference(paths))
    if previous_h5 is not None:
        done, detail = stage1_done(paths, previous_h5)
        if done:
            runner.log(f"[stage1] done: {detail}")
            return
        _set_aside(runner, "stage1", output)
    if previous_h5 is None:
        runner.record("stage1", status="skipped", reason="no --previous-h5")
        runner.log(
            "[stage1] skipped: the cut has no reference; pass --previous-h5 for "
            "the interim stage-1 comparison (diagnostic; microcosm#1276)"
        )
        return
    paths.diagnostics.mkdir(parents=True, exist_ok=True)
    runner.run(
        "stage1",
        [
            runner.python,
            str(REPO_ROOT / "tools/measure_uk_weighted_integrity_baselines.py"),
            "--h5", f"candidate={paths.candidate_h5}",
            "--h5", f"previous={previous_h5}",
            "--output", str(output),
        ],
    )  # fmt: skip


def run_assemble(runner: Runner) -> dict[str, Any]:
    paths = runner.paths
    done, detail = assemble_done(paths)
    if done:
        runner.log(f"[assemble] done: {detail}")
        return _read_json(paths.cut / "assemble_summary.json") or {}
    if paths.release_dir.exists():
        raise CutError(
            f"{paths.release_dir} exists without an assembly summary; inspect it. "
            "Assembly refuses an existing release directory."
        )
    paths.release_parent.mkdir(parents=True, exist_ok=True)
    runner.run(
        "assemble", assemble_argv(paths, python=runner.python), cwd=paths.release_parent
    )
    summary = _last_json_object((paths.logs / "assemble.log").read_text())
    build = summary.get("build")
    if not isinstance(build, str) or not build:
        raise CutError("assembly printed no build; see logs/assemble.log")
    (paths.cut / "assemble_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    return summary


def _last_json_object(text: str) -> dict[str, Any]:
    """The last top-level JSON object a tool printed (its summary)."""

    decoder = json.JSONDecoder()
    found: dict[str, Any] = {}
    index = 0
    while (start := text.find("{", index)) != -1:
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            index = start + 1
            continue
        if isinstance(value, dict):
            found = value
        index = end
    return found


def build_published(
    build: str, *, hub_download: Callable[..., str] | None = None
) -> bool:
    """Whether the repository's ``releases.json`` lists ``build`` of the release.

    A withdrawn build stays listed, and publishing it again changes nothing.
    """

    from microcosm.data.releases_record import (
        RELEASES_RECORD_PATH,
        parse_releases_record,
    )

    if hub_download is None:
        from huggingface_hub import hf_hub_download as hub_download
    path = hub_download(
        repo_id=PUBLISH_REPO, filename=RELEASES_RECORD_PATH, repo_type="dataset"
    )
    release = parse_releases_record(Path(path).read_bytes()).releases.get(RELEASE_ID)
    return release is not None and build in release.builds


def run_publish(runner: Runner, build: str, *, publish: bool) -> None:
    paths = runner.paths
    # Again here, for a publish step run on its own (round 2 of the review).
    _refuse_a_withdrawn_reference(paths)
    runner.run(
        "publish-preflight",
        publish_argv(paths, python=runner.python, preflight_only=True),
        cwd=paths.release_parent,
    )
    if not publish:
        runner.log(
            f"[publish] not published: pass --publish to publish {build} "
            "without making it the release's current build"
        )
        return
    if build_published(build):
        runner.log(f"[publish] done: releases.json lists {build}")
        return
    runner.run(
        "publish",
        publish_argv(paths, python=runner.python, preflight_only=False),
        cwd=paths.release_parent,
    )


def _build_time_evaluation(paths: CutPaths) -> dict[str, Any] | None:
    """The national build's own comparison, and whether the cut superseded it.

    After ``--re-resolve-reference`` the national step is not rerun, so the
    build's manifest still names the earlier reference while the score
    receipt and the certification name the cut's (the review of
    microcosm#1574).
    """

    manifest = _read_json(paths.run_dir / "rowwise_candidate_manifest.json") or {}
    evaluation = manifest.get("evaluation")
    if not isinstance(evaluation, Mapping) or "reference" not in evaluation:
        return None
    built_against = str(evaluation["reference"])
    current = (
        read_uk_cut_reference(paths.reference_record).label
        if paths.reference_record.exists()
        else None
    )
    return {
        "reference": built_against,
        "superseded": current is not None and built_against != current,
    }


def write_receipt(runner: Runner, extra: Mapping[str, Any]) -> None:
    paths = runner.paths
    receipt = {
        "schema_version": 1,
        "kind": "microcosm.uk_cut_receipt",
        "release_id": RELEASE_ID,
        "label": paths.label,
        "code": {"repository": "PolicyEngine/microcosm", "commit": paths.commit},
        "engine": _engine_version(),
        # The key that signed the cut's reports, whoever resumed it.
        "signing_key_sha256": cut_signing_key(paths),
        "inputs": {
            source.key: {
                "repo_id": source.repo_id,
                "revision": source.revision,
                "archive": source.filename,
                "url": source.url,
                "files": {pin.name: pin.sha256 for pin in source.files},
            }
            for source in runner.sources.values()
        },
        "reference": (
            read_uk_cut_reference(paths.reference_record).to_record()
            if paths.reference_record.exists()
            else None
        ),
        "build_time_evaluation": _build_time_evaluation(paths),
        "spine_sha256": spine_sha256(paths),
        "candidate_sha256": candidate_sha256(paths)
        if (paths.run_dir / "build_record.json").exists()
        else None,
        "steps": runner.state()["steps"],
        **extra,
    }
    paths.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True))


def _engine_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("policyengine-uk")
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Command line                                                                  #
# --------------------------------------------------------------------------- #


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_uk_cut.py", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "command",
        choices=("status", "fetch", "preflight", "all", "inputs", "dense-spine"),
        help=(
            "status: where each step stands; fetch: install and verify every "
            "input; preflight: every check, nothing built; all: fetch, "
            "preflight, then each step not already done; inputs: print the "
            "resolved input pins; dense-spine: fetch the spine's inputs, "
            "check, then build only the dense line's spine (microcosm#931)"
        ),
    )
    parser.add_argument("--label", help="names the cut's directory, e.g. sat24")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--min-free-gb",
        type=float,
        help=(
            f"the free-disk floor (default 60, or {DENSE_SPINE_MIN_FREE_GB:.0f} "
            "for dense-spine)"
        ),
    )
    parser.add_argument(
        "--min-memory-gib",
        type=_memory_floor_gib,
        default=DENSE_SPINE_MIN_MEMORY_GIB,
        help=(
            "the physical-memory floor in GiB, which only dense-spine checks "
            f"(default {DENSE_SPINE_MIN_MEMORY_GIB:g}; 0 for none)"
        ),
    )
    parser.add_argument(
        "--reservation-tool",
        type=Path,
        help=(
            "a host reservation tool to ask before building (run as "
            "`<tool> allowed <caller>`; exit 0 means allowed); off by default"
        ),
    )
    parser.add_argument(
        "--reservation-caller",
        help="the caller name the reservation tool is asked about",
    )
    parser.add_argument(
        "--allow-off-main",
        metavar="REASON",
        help="build a pushed commit that is not on origin/main (say who agreed)",
    )
    parser.add_argument("--only", action="append", help="fetch only these sources")
    parser.add_argument("--reverify", action="store_true", help="re-hash every input")
    parser.add_argument("--skip-surface-check", action="store_true")
    parser.add_argument(
        "--retry-spine",
        action="store_true",
        help="move an unfinished spine attempt aside and build a fresh one",
    )
    parser.add_argument("--retry-national", action="store_true")
    parser.add_argument(
        "--previous-h5",
        type=Path,
        help="for the stage-1 comparison; by default the cut's reference",
    )
    parser.add_argument(
        "--re-resolve-reference",
        action="store_true",
        help=(
            "set the cut's reference aside and compare with the national "
            "line's current build again"
        ),
    )
    parser.add_argument(
        "--reference-build",
        help=(
            "pin a listed national build as the reference instead of the "
            "current one, for a line with no current build; checked like the "
            "current build and recorded as pinned"
        ),
    )
    parser.add_argument(
        "--logbook-prev-row-digest",
        help=(
            "the national build's Logbook predecessor (default: a new chain); "
            "the certification always chains on the build's own row"
        ),
    )
    parser.add_argument(
        "--spine-telemetry",
        action="store_true",
        help="send the spine's telemetry to the staging repo (default: local only)",
    )
    parser.add_argument(
        "--publish",
        action="store_true",
        help=(
            "publish the build through the emitter without making it the "
            "release's current build; outward-facing"
        ),
    )
    args = parser.parse_args(argv)
    if (args.reservation_tool is None) != (args.reservation_caller is None):
        parser.error("--reservation-tool and --reservation-caller go together.")
    if args.min_free_gb is None:
        args.min_free_gb = (
            DENSE_SPINE_MIN_FREE_GB if args.command == "dense-spine" else 60.0
        )
    # Steps run from different working directories (assembly and publication
    # from the release directory), so every path must be absolute.
    args.work_dir = args.work_dir.expanduser().resolve()
    if args.reservation_tool is not None:
        args.reservation_tool = args.reservation_tool.expanduser().resolve()
    if args.previous_h5 is not None:
        args.previous_h5 = args.previous_h5.expanduser().resolve()
    return args


def _cut_paths(args: argparse.Namespace) -> CutPaths:
    if not args.label:
        raise CutError("--label is required for this command.")
    return CutPaths(args.work_dir, args.label, _git("rev-parse", "HEAD"))


def _print_checks(checks: Sequence[Check]) -> bool:
    ok = True
    for check in checks:
        mark = "ok  " if check.ok else ("FAIL" if check.blocking else "warn")
        print(f"  {mark} {check.name}: {check.detail}")
        ok = ok and (check.ok or not check.blocking)
    return ok


def _print_fetch(results: Sequence[FetchResult]) -> bool:
    ok = True
    for result in results:
        good = result.status in {"present", "fetched"}
        ok = ok and good
        print(
            f"  {'ok  ' if good else 'FAIL'} {result.key}: {result.status} {result.detail}"
        )
    return ok


def preflight(args: argparse.Namespace, paths: CutPaths) -> list[Check]:
    checks = git_checks(allow_off_main=args.allow_off_main)
    checks += environment_checks()
    checks.append(signing_key_check(paths=paths))
    checks += hub_checks()
    checks.append(register_expiry_check(date.today()))
    checks += host_checks(
        paths.work_dir,
        min_free_gb=args.min_free_gb,
        reservation_tool=args.reservation_tool,
        reservation_caller=args.reservation_caller,
    )
    checks.append(contract_pin_check(sys.executable))
    if not args.skip_surface_check:
        chronicle = paths.inputs / "chronicle_uk"
        if (chronicle / "consumer_facts.jsonl").exists():
            checks.append(surfaces_check(sys.executable, chronicle))
        else:
            checks.append(
                Check("target surfaces", False, "fetch the Chronicle artifact first")
            )
    return checks


def dense_spine_preflight(args: argparse.Namespace, paths: CutPaths) -> list[Check]:
    """What a dense spine needs: a clean, pushed checkout, the environment
    built from it, a key registered to sign (a release-candidate spine is
    shippable only once signed), unexpired registers, the host, and physical
    memory at or above a floor (``DENSE_SPINE_MIN_MEMORY_GIB``, above the
    spine's measured peak, unless ``--min-memory-gib`` sets another). It
    reads no reference and starts no emitter: its telemetry stays local and
    it publishes nothing."""

    checks = git_checks(allow_off_main=args.allow_off_main)
    checks += environment_checks()
    checks.append(signing_key_check())
    checks.append(register_expiry_check(date.today()))
    checks += host_checks(
        paths.work_dir,
        min_free_gb=args.min_free_gb,
        reservation_tool=args.reservation_tool,
        reservation_caller=args.reservation_caller,
    )
    checks.append(memory_check(args.min_memory_gib))
    return checks


def dense_spine_command(
    args: argparse.Namespace,
    paths: CutPaths,
    sources: Mapping[str, InputSource],
    *,
    runner: Runner | None = None,
) -> int:
    """Preflight, build the dense spine, hand it over, print its upload."""

    print("preflight:")
    if not _print_checks(dense_spine_preflight(args, paths)):
        print("Preflight failed; nothing was built.")
        return 1
    runner = runner or Runner(paths=paths, sources=sources)
    run_dense_spine(runner, retry=args.retry_spine)
    files = dense_spine_handoff(paths)
    digest = spine_sha256(paths, paths.dense_spine_h5)
    print(f"\ndense spine {digest} done; handed over in {paths.dense_spine_handoff}:")
    for file in files:
        print(f"  {file.name}")
    print(
        "Next (a separate, deliberate call): upload it to the build-inputs "
        f"repository:\n  {dense_spine_upload_command(paths)}"
    )
    return 0


def status(paths: CutPaths, *, check_current=None, check_withdrawal=None) -> None:
    print(f"cut {paths.cut}")
    for name, check in (
        ("reference", reference_done),
        ("spine", spine_done),
        ("national", national_done),
        ("score", score_done),
        ("certify", certify_done),
        ("assemble", assemble_done),
    ):
        try:
            done, detail = check(paths)
        except Exception as error:  # an earlier step is missing
            done, detail = False, f"not reached ({type(error).__name__})"
        print(f"  {'done' if done else 'todo'} {name}: {detail}")
    if paths.reference_record.exists():
        print(f"  {_current_build_note(paths, check_current, check_withdrawal)}")


def _current_build_note(
    paths: CutPaths, check_current=None, check_withdrawal=None
) -> str:
    """Whether the national line's current build has moved since the fetch."""

    recorded = read_uk_cut_reference(paths.reference_record)
    try:
        current = (check_current or check_uk_cut_reference)(RELEASE_ID)
        withdrawn = (check_withdrawal or uk_cut_reference_withdrawal)(recorded)
    except Exception as error:  # the Hub's answer is only a note here
        return f"note: could not read the current build ({type(error).__name__})"
    if withdrawn:
        return f"note: {withdrawn} (--re-resolve-reference to move it)"
    if recorded.selection == "pinned":
        return (
            f"note: the reference is pinned to {recorded.build}; the current "
            f"national build is {current.get('build')}"
        )
    if current.get("build") == recorded.build:
        return "note: the reference is still the current national build"
    return (
        f"note: the current national build is now {current.get('build')}; this "
        f"cut compares with {recorded.build} (--re-resolve-reference to move it)"
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse(argv)
    try:
        sources = {source.key: source for source in load_input_sources()}
        if args.command == "inputs":
            print(
                json.dumps(
                    {
                        key: {
                            "kind": s.kind,
                            "repo_id": s.repo_id,
                            "revision": s.revision,
                            "path_in_repo": s.path_in_repo,
                            "files": {p.name: p.sha256 for p in s.files},
                        }
                        for key, s in sources.items()
                    },
                    indent=2,
                )
            )
            return 0
        work = args.work_dir
        if args.command == "dense-spine":
            # A host under the memory floor stops before it fetches the spine's
            # inputs; the preflight holds the floor again (microcosm#931).
            print("host memory:")
            if not _print_checks([memory_check(args.min_memory_gib)]):
                print("Preflight failed; nothing was fetched or built.")
                return 1
        if args.command in {"fetch", "all", "dense-spine"}:
            from microcosm.build.uk_runtime.local_doctrine import (
                UK_LOCAL_FRS_YEARS,
                UK_NATIONAL_FRS_YEARS,
            )

            print("inputs:")
            only = set(args.only) if args.only else None
            if args.command == "dense-spine":
                only = (
                    recipe_input_keys(sources.values(), UK_LOCAL_FRS_YEARS)
                    & SPINE_INPUT_KEYS
                    if only is None
                    else only & SPINE_INPUT_KEYS
                )
                if not only:
                    raise CutError("--only names none of the spine's inputs.")
            elif only is None:
                # The national cut reads its recipe's FRS years alone
                # (microcosm#1765); --only still fetches any named input.
                only = recipe_input_keys(sources.values(), UK_NATIONAL_FRS_YEARS)
            results = fetch_inputs(
                list(sources.values()),
                work / "inputs",
                downloader=HubDownloader(work / "cache" / "hf"),
                reverify=args.reverify,
                only=only,
            )
            if not _print_fetch(results):
                print("Some inputs are not available; see docs/uk-cut-anyone.md.")
                return 1
            if args.command == "fetch":
                return 0
        paths = _cut_paths(args)
        if args.command == "status":
            status(paths)
            return 0
        if args.command == "dense-spine":
            return dense_spine_command(args, paths, sources)
        print("preflight:")
        if not _print_checks(preflight(args, paths)):
            print("Preflight failed; nothing was built.")
            return 1
        if args.command == "preflight":
            return 0
        runner = Runner(paths=paths, sources=sources)
        run_reference(
            runner, re_resolve=args.re_resolve_reference, build=args.reference_build
        )
        run_spine(
            runner, staging_local_only=not args.spine_telemetry, retry=args.retry_spine
        )
        run_national(
            runner,
            retry=args.retry_national,
            logbook_prev_row_digest=args.logbook_prev_row_digest,
        )
        run_score(runner)
        run_certify(runner)
        run_stage1(runner, args.previous_h5)
        summary = run_assemble(runner)
        build = summary["build"]
        run_publish(runner, build, publish=args.publish)
        write_receipt(runner, {"build": build, "published": args.publish})
        print(f"\nbuild {build} assembled; receipt {paths.receipt}")
        print(
            "Next, each a separate, deliberate call once it is published:\n"
            f"  promote: {promote_command(paths)}\n"
            "  certify in policyengine.py: tools/certify_uk_cut_in_policyengine_py.py "
            f"--national-build {build} ..."
        )
        return 0
    except CutError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

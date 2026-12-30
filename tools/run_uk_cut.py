"""Build and certify a Microcosm UK national cut in one resumable command.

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
    uv run --no-sync python tools/run_uk_cut.py all --label sat24 --checks promotion=skip
    uv run --no-sync python tools/run_uk_cut.py dense-spine --label k5-pooled
    uv run --no-sync python tools/run_uk_cut.py local --label k5 --review-date 2026-12-28

``local`` runs the UK local-area build from its inputs to its upload in one
run folder: the local-area release's current build as its reference, the
output-area ladder, the dense spine, the local-area preflight, build 1, the
candidate preflight, the assembly, then ``verify``, ``stage`` and ``upload``.
When build 1 fails checks that a sign-off can exclude, it prints the sign-off
drafter's command and exits 6; run again from a checkout of the merged
sign-off's head, it continues build 1's run folder with build 2, which reuses
build 1's solve, and the drafter's check of build 2. It exits 0 when the
build is uploaded and current, 5 when uploaded but not current, 3 when the
verification report doesn't allow the upload, and 1 when a start check
fails, build 1 wrote no report, or it failed a check no sign-off can
exclude. ``--retry-local-build`` moves a stopped build aside and runs it
again, chained on the stopped attempt's Logbook row
(``docs/uk-dense-release-assembly-runbook-762.md``).

``dense-spine`` builds only the dense line's spine (microcosm#931): a
release candidate at the local doctrine's geographic clones and FRS years
(microcosm#1765), on the same pinned inputs, in ``<cut>/dense-spine/``. The
spine's build record holds each step's memory and CPU figures
(``stage_resource_use``), and its checkpoint folder keeps them as each step
ends. Its staged run files stay on this machine (``--staging-local-only``); it
sends its telemetry to the collector when ``microcosm-emitter`` is installed,
and builds without it otherwise, unless ``MICROCOSM_TELEMETRY_REQUIRED=1``. It
needs no reference or publication access, and it fetches every input but the
Chronicle artifact. Once the spine is done it links the
files a dense build binds, and the step figures, into
``<cut>/dense-spine-handoff/`` and prints the command that uploads them to
the build-inputs repository; that upload is a separate, deliberate call.

After the comparison with the reference, the ``reform-validation`` step
scores HMRC's ready-reckoner changes on the candidate
(``tools/validate_uk_reforms.py``) into ``reform_validation.json``, as a US
build scores its reforms; the certification refuses a candidate whose file
is missing or incomplete, and the assembled release carries it.

``all`` is resumable: each step first checks whether its outputs already
exist and verify (the done-check), and skips if so. A step that fails leaves
its outputs for inspection; nothing here deletes a spine, a calibration run
or a release directory. Re-run ``all`` after fixing the cause; a failed
national run is moved aside only with ``--retry-national``.

The ``certify`` step runs ``tools/certify_build.py`` on the build folder: it
certifies the build, writing ``release_certification.json``, then assembles
the release folder, ``<cut>/releases/<release>/``, in one step.

The cut checks and certifies its candidate against the current build of the
national line, as the Hub's ``releases.json`` names it (microcosm#1095). The
``reference`` step resolves it once per cut, into ``<cut>/reference/`` with
its record; every later step reads that record, so a promotion while the cut
runs does not change what it is compared with. ``--re-resolve-reference``
sets the cut's reference aside and resolves the current build again; the
score and the certification then run again against it.

After certification ``all`` ends in three steps, as Route A does.
``verify`` runs ``microcosm-verify-release-build`` on the release folder with
the run's part files of check results, which writes the build's
``check_results.json`` and ``verification_report.json`` into the folder; a
report that fails (exit 1) is an outcome of the run, not a failed step.
``stage`` stages the verified folder as one bundle under the release's
staged-bundle repository's ``staged/<build>-v<verified_at>/``
(``microcosm-stage-release-build``); ``--no-staging`` skips it. ``upload``
runs only when the report's build group passed and the report names a
release candidate: ``microcosm-publish-release-build`` publishes the build
into its own folder, which lists it in the repository's ``releases.json``,
and makes it the release's current build when its verification report
allows it. ``--checks`` sets the checks' modes: UK builds always enforce
their build checks, and ``--checks promotion=skip`` uploads the build
without making it current. The receipt records the report's verdict, the
staged run ID, and whether the build was uploaded and made current.
``--require-collector-record``, which ``tools/modal_uk_cut.py`` passes, stops
the run (exit 2) when the upload made the build current and the collector
hasn't accepted the upload's ``releases-record`` submission, naming the
command that sends it again from a build machine: a container's event queue
file goes with the container, so nothing would retry it. ``--publish`` is
refused.

The one credential comes from the environment: ``HF_TOKEN`` (write access
to ``policyengine/populace-uk-private`` and ``policyengine/populace-uk-staging``,
read access to the input repositories). Nothing is signed: the
certification records each check report's SHA-256 and the release manifest
records the certification's. The build's uploads go through the separately
installed ``microcosm-emitter``, which preflight starts to check that the
token writes both repositories. See ``docs/national-build-runbook.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Protocol

from microcosm.build import host_resources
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
from microcosm.build.uk_runtime.national_build_folder import (
    UK_RELEASE_CUT_CERTIFICATION_PIPELINE,
    national_artifacts_directory,
    national_build_files_directory,
    national_build_record_path,
)
from microcosm.build.uk_runtime.reform_validation import (
    UK_REFORM_VALIDATION_FILENAME,
    uk_reform_validation_failures,
)
from microcosm.build.uk_runtime.release_identity import UK_DENSE_RELEASE_ID
from microcosm.build.uk_runtime.spine_memory_floor import (
    UK_MULTI_CLONE_SPINE_MEMORY_OPTION,
    UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB,
    uk_spine_memory_floor_check,
)
from microcosm.data.release_certification import RELEASE_CERTIFICATION_FILENAME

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
#: The command that verifies the release folder: it writes the build's check
#: results and verification report into it.
VERIFIER_MODULE = "microcosm.build.build_verification"
#: The command that stages the verified release folder as one bundle.
STAGER_MODULE = "microcosm.build.build_folder_staging"
#: The command that sends a current build's releases-record to the collector
#: again, from a build machine, by promoting the build that is current.
PROMOTE_COMMAND = "microcosm-promote-release-build"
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
        "spi_2023_24",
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
#: A dense spine's memory floor: the spine build's own
#: (``spine_memory_floor.UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB``), which this
#: command holds the host to before it fetches the spine's inputs
#: (microcosm#931, microcosm#1815).
DENSE_SPINE_MIN_MEMORY_GIB = UK_MULTI_CLONE_SPINE_MIN_MEMORY_GIB
#: The UK local-area release ``local`` builds, verifies, stages and uploads.
LOCAL_RELEASE_ID = UK_DENSE_RELEASE_ID
#: The local-area build's dataset file name without ``.h5``, in its build
#: folder: the dense posture's ``dataset_filename`` (``rowwise_posture``).
LOCAL_CANDIDATE_NAME = "microcosm_uk_2024_25_local"
#: The local-area build's report of its calibrated checks, at the top of its
#: build folder (``full_build_cli.FULL_GATE_REPORT_FILENAME``): its
#: ``enforcement`` block names the release checks that failed.
LOCAL_GATE_REPORT_NAME = "uk.full.gates.calibrated.gate_report.json"
#: ``local``'s exit code when build 1 failed only checks a sign-off can
#: exclude: a person reviews the failures and commits the sign-off, then
#: runs ``local`` again for build 2.
SIGNOFF_EXIT_CODE = 6
#: ``local``'s exit code when the build is verified and staged but its
#: verification report doesn't allow the upload.
NOT_UPLOADED_EXIT_CODE = 3
#: ``local``'s exit code when the build is uploaded but not made current.
NOT_CURRENT_EXIT_CODE = 5


class CutError(RuntimeError):
    """A refusal the operator must act on; the message says how."""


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
                    "pinned in source_stages.json, chronicle_feed.json or checks.json."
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
    def dense_spine_handoff(self) -> Path:
        return self.cut / "dense-spine-handoff"

    @property
    def build_record(self) -> Path:
        """The national step's build record, at the top of its build folder.

        The build folder is ``self.cut``, the national step's ``--out``, laid
        out as the US builder's (``national_build_folder``)."""
        return national_build_record_path(self.cut)

    @property
    def artifacts(self) -> Path:
        """The candidate dataset, and the weights the assembler writes beside
        it: publication's artifact root."""
        return national_artifacts_directory(self.cut)

    @property
    def build_files(self) -> Path:
        """Every other file the national step writes, and certification's
        outputs."""
        return national_build_files_directory(self.cut)

    @property
    def reference_dir(self) -> Path:
        return self.cut / "reference"

    @property
    def local_reference_dir(self) -> Path:
        """The UK local-area release's current build, which ``local``
        resolves once per run folder: its input-mass and surface evidence."""
        return self.cut / "local-reference"

    @property
    def ladder(self) -> Path:
        """The output-area ladder the local-area build binds, built in the run
        folder by this checkout's ``tools/build_uk_oa_ladder_artifact.py``."""
        return self.cut / "oa-ladder" / "uk_oa_ladder_2021.npz"

    @property
    def ladder_cache(self) -> Path:
        """The geography downloads the ladder is built from, shared by every
        run folder in the work dir."""
        return self.work_dir / "cache" / "uk-geography"

    def local_build(self, number: int) -> Path:
        """Local-area build ``number``'s build folder (its ``--out``): build 1,
        then build 2 after a sign-off."""
        return self.cut / f"local-build-{number}"

    @property
    def local_graph_store(self) -> Path:
        """The graph store both local-area builds share, so build 2 reuses
        build 1's solve."""
        return self.cut / "local-graph-store"

    @property
    def local_pins(self) -> Path:
        """The four digests the local-area preflight checks the inputs
        against."""
        return self.cut / "local-pins.txt"

    @property
    def local_signoff(self) -> Path:
        """Where the sign-off drafter writes its draft from build 1."""
        return self.cut / "local-signoff"

    @property
    def local_signoff_draft(self) -> Path:
        return self.local_signoff / "signoff_draft.json"

    @property
    def local_signoff_verify(self) -> Path:
        """Where the drafter's check of build 2 writes its result."""
        return self.cut / "local-signoff-verify"

    @property
    def local_assembly_summary(self) -> Path:
        """The local-area assembler's summary, as it printed it."""
        return self.cut / "local-assembly.json"

    @property
    def local_release_dir(self) -> Path:
        """The assembled local-area release folder."""
        return self.cut / "releases" / LOCAL_RELEASE_ID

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
        return self.build_files / "score_vs_reference.json"

    @property
    def reform_validation(self) -> Path:
        """The candidate's reform validation, in ``build/``: certification
        reads it, and the assembled release carries a copy."""
        return self.build_files / UK_REFORM_VALIDATION_FILENAME

    @property
    def candidate_h5(self) -> Path:
        return self.artifacts / f"{CANDIDATE_NAME}.h5"

    @property
    def release_cut_gates(self) -> Path:
        """Certification's check report, in ``build/``."""
        return self.build_files / f"{CANDIDATE_NAME}.release_cut_gates.json"

    @property
    def calibration_check_results(self) -> Path:
        """The national build's ``calibration`` part of the check results, in
        ``build/``."""
        return self.build_files / f"{CANDIDATE_NAME}.calibration.check_results.json"

    @property
    def national_feed_check_results(self) -> Path:
        """The national build's ``national_feed`` part of the check results,
        in ``build/``."""
        return self.build_files / f"{CANDIDATE_NAME}.national_feed.check_results.json"

    @property
    def national_check_results(self) -> Path:
        """Certification's ``national`` part of the check results, in
        ``build/``."""
        return self.build_files / f"{CANDIDATE_NAME}.national.check_results.json"

    @property
    def national_release_check_results(self) -> Path:
        """Certification's own checks, the ``national_release`` part of the
        check results, in ``build/``."""
        return (
            self.build_files / f"{CANDIDATE_NAME}.national_release.check_results.json"
        )

    @property
    def certification(self) -> Path:
        """Certification's record, in ``build/``, where the build record's
        ``certification.expected_artifact`` names it."""
        return self.build_files / f"{CANDIDATE_NAME}.release_certification.json"

    @property
    def release_dir(self) -> Path:
        """The assembled release folder."""
        return self.cut / "releases" / RELEASE_ID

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
        "--spi-tab", tab("spi_2023_24", "put2324uk.tab"),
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
    if staging_local_only:
        argv.append("--staging-local-only")
    return argv


def dense_spine_argv(
    paths: CutPaths, *, python: str, min_memory_gib: float | None = None
) -> list[str]:
    """The dense line's spine (microcosm#931): a release candidate at the
    local doctrine's geographic clones and FRS years (microcosm#1765), the
    local recipe. ``--staging-local-only`` keeps its staged run files on this
    machine; its telemetry still goes to the collector when the emitter is
    installed. ``min_memory_gib`` is the memory floor this command was given,
    which the spine build holds too (microcosm#1815); without it the spine
    build holds its own default."""

    from microcosm.build.uk_runtime.local_doctrine import (
        UK_LOCAL_CLONE_COUNT,
        UK_LOCAL_FRS_YEARS,
    )

    argv = spine_argv(
        paths,
        python=python,
        staging_local_only=True,
        spine_h5=paths.dense_spine_h5,
        n_clones=UK_LOCAL_CLONE_COUNT,
        frs_years=UK_LOCAL_FRS_YEARS,
    )
    if min_memory_gib is not None:
        argv += [UK_MULTI_CLONE_SPINE_MEMORY_OPTION, f"{min_memory_gib:g}"]
    return argv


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
        "--out", str(paths.cut),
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
        "--registry-json", str(paths.build_files / "national_target_registry.json"),
        "--band-edge-registry-json",
        str(paths.build_files / "national_contract_registry.json"),
        "--output-json", str(paths.score_receipt),
    ]  # fmt: skip


def reform_validation_argv(
    paths: CutPaths, *, python: str, candidate_sha256: str
) -> list[str]:
    return [
        python,
        str(REPO_ROOT / "tools/validate_uk_reforms.py"),
        "--candidate-h5", str(paths.candidate_h5),
        "--candidate-sha256", candidate_sha256,
        "--release-id", RELEASE_ID,
        "--output-json", str(paths.reform_validation),
    ]  # fmt: skip


def certify_argv(paths: CutPaths, *, python: str) -> list[str]:
    """Certify the build and assemble its release folder, into
    ``<cut>/releases/<release>/``: ``tools/certify_build.py`` takes every
    input from the build folder and the work dir's inputs."""

    return [python, str(REPO_ROOT / "tools/certify_build.py"), str(paths.cut)]


def part_results_files(paths: CutPaths) -> list[Path]:
    """The run's part files of check results that exist, in the order the
    steps wrote them: the national build's ``calibration`` and
    ``national_feed``, certification's ``national`` and ``national_release``,
    then the spine's, from the spine's own run.

    Verification requires each part the build manifest lists and refuses the
    folder (exit 2) when one is missing, so a file that isn't there is left
    out here rather than named.
    """

    candidates = [
        paths.calibration_check_results,
        paths.national_feed_check_results,
        paths.national_check_results,
        paths.national_release_check_results,
        spine_check_results(paths.spine_h5),
    ]
    return [candidate for candidate in candidates if candidate.is_file()]


def verify_argv(paths: CutPaths, *, python: str, checks: Sequence[str]) -> list[str]:
    """Verify the release folder: write its check results and verification
    report into it. The assembler leaves the dataset and its calibration in
    the build folder's ``artifacts/``, outside the release directory, so that
    is the artifact root."""

    argv = [
        python, "-m", VERIFIER_MODULE, str(paths.release_dir),
        "--artifact-root", str(paths.artifacts),
    ]  # fmt: skip
    for part in part_results_files(paths):
        argv += ["--part-results", str(part)]
    if checks:
        argv += ["--checks", *checks]
    return argv


def stage_argv(paths: CutPaths, *, python: str) -> list[str]:
    """Stage the verified release folder as one bundle, under the default
    run ID ``<build>-v<verified_at>``."""

    return [
        python, "-m", STAGER_MODULE, str(paths.release_dir),
        "--artifact-root", str(paths.artifacts),
    ]  # fmt: skip


def upload_argv(
    paths: CutPaths, *, python: str, require_collector_record: bool
) -> list[str]:
    """Upload the build into its folder. The publisher makes it the release's
    current build when its verification report allows it; the driver names
    no ``--make-current``."""

    argv = [
        python, "-m", PUBLISHER_MODULE, str(paths.release_dir),
        "--repo-id", PUBLISH_REPO,
        "--artifact-root", str(paths.artifacts),
    ]  # fmt: skip
    if require_collector_record:
        argv.append("--require-collector-record")
    return argv


def resend_record_command(build: str) -> str:
    """The command that sends a current build's releases-record to the
    collector again, run from a build machine."""

    return shlex.join([PROMOTE_COMMAND, PUBLISH_REPO, RELEASE_ID, build])


def next_steps_text(paths: CutPaths, build: str) -> str:
    """The call that follows an uploaded build, made separately (printed only).

    Certification into policyengine.py is policyengine.py's own
    ``scripts/bundle.py certify-build``, run from a policyengine.py checkout
    (``docs/national-build-runbook.md``, step 3).
    """

    return (
        "Next, a separate, deliberate call:\n"
        "  certify in policyengine.py (from a policyengine.py checkout): "
        "python scripts/bundle.py certify-build --country uk "
        f"--national-build {build} --local-area-build <local-area build>"
    )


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


def spine_check_results(h5: Path) -> Path:
    """The household base's own part file of check results, which the spine
    build writes beside its H5 and binds in its build sidecar."""

    return h5.with_suffix(".spine.check_results.json")


def spine_done(paths: CutPaths, h5: Path | None = None) -> tuple[bool, str]:
    """A complete spine: H5, sidecars, matching digest, and its own checks
    finished without a stop, as its ``spine`` part file records them.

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
    results = spine_check_results(h5)
    if not results.exists():
        return False, f"spine check results {results.name} are missing"
    parts = (_read_json(results) or {}).get("parts") or []
    part = next(
        (row for row in parts if isinstance(row, dict) and row.get("part") == "spine"),
        {},
    )
    if part.get("stopped_at") is not None:
        return False, f"spine checks stopped at {part['stopped_at']}"
    if part.get("finished") is not True:
        return False, "spine checks did not finish"
    return True, f"spine {recorded}"


def national_done(paths: CutPaths) -> tuple[bool, str]:
    record = _read_json(paths.build_record)
    if record is None:
        return False, "no build_record.json"
    for path in (
        paths.candidate_h5,
        paths.build_files / "calibration_diagnostics.json",
        paths.calibration_check_results,
        paths.build_files / "national_target_registry.json",
        paths.build_files / "national_contract_registry.json",
    ):
        if not path.exists():
            return False, f"{path.relative_to(paths.cut)} is missing"
    expected = (record.get("artifacts") or {}).get("staging_h5", {}).get("sha256")
    if not expected or _sha256_file(paths.candidate_h5) != expected:
        return False, "candidate H5 does not match build_record.json"
    return True, f"candidate {expected}"


def candidate_sha256(paths: CutPaths) -> str:
    record = _read_json(paths.build_record) or {}
    return str(record["artifacts"]["staging_h5"]["sha256"])


def reference_folder(paths: CutPaths, release: str = RELEASE_ID) -> Path:
    """Where the run keeps ``release``'s reference: the national release's
    for ``all``, the local-area release's for ``local``."""

    if release == RELEASE_ID:
        return paths.reference_dir
    if release == LOCAL_RELEASE_ID:
        return paths.local_reference_dir
    raise CutError(f"no reference folder for release {release!r}.")


def reference_done(paths: CutPaths, release: str = RELEASE_ID) -> tuple[bool, str]:
    """The run's reference of ``release``: a record, and the file it names."""

    folder = reference_folder(paths, release)
    record = folder / UK_CUT_REFERENCE_RECORD_NAME
    if not record.exists():
        return False, "no reference yet"
    try:
        reference = read_uk_cut_reference(record)
        verify_uk_cut_reference_file(reference, folder / reference.filename)
    except ValueError as error:
        return False, str(error)
    evidence, detail = uk_cut_reference_evidence_done(reference, folder)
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


def reform_validation_done(paths: CutPaths) -> tuple[bool, str]:
    """Every configured reform scored on this candidate: the check the
    certifier makes, so a file that passes here certifies."""

    payload = _read_json(paths.reform_validation)
    if payload is None:
        return False, "no reform validation"
    failures = uk_reform_validation_failures(
        payload, dataset_sha256=candidate_sha256(paths), release_id=RELEASE_ID
    )
    if failures:
        return False, failures[0]
    return True, f"{len(payload['reforms'])} reforms scored on the candidate"


def certify_done(paths: CutPaths) -> tuple[bool, str]:
    """The assembled release folder, whose certification record certifies
    this candidate against the reference the build folder records."""

    manifest = paths.release_dir / "release_manifest.json"
    summary = _read_json(paths.cut / "assemble_summary.json")
    if not manifest.exists():
        return False, "no release directory"
    if summary is None or not summary.get("build"):
        return False, "release directory exists but its assembly summary is missing"
    record = _read_json(paths.release_dir / RELEASE_CERTIFICATION_FILENAME)
    if record is None or record.get("certified") is not True:
        return False, "the release directory holds no certified record"
    if (record.get("dataset") or {}).get("sha256") != candidate_sha256(paths):
        return False, "certification names another candidate"
    comparison = record.get("comparison") or {}
    if not _names_the_reference(comparison.get("reference"), cut_reference(paths)):
        return False, "certification names another reference"
    # A reform validation redone since names other bytes than the ones the
    # certification checked.
    checked = (record.get("reform_validation") or {}).get("sha256")
    if not paths.reform_validation.is_file() or checked != _sha256_file(
        paths.reform_validation
    ):
        return False, "certification names another reform validation"
    return True, f"certified and assembled {summary['build']}"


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


def hub_checks(release: str = RELEASE_ID) -> list[Check]:
    """Write access as the build reaches the Hub: through the installed emitter.

    The builder's own ``HF_TOKEN`` stages, uploads and promotes the build, so
    the run stops here, before anything is built, when it cannot write the
    release's release repository or its staging repository. Both are always
    checked: UK builds always enforce their build checks, so every finished
    build may be uploaded, and the build stages its own run files whatever
    ``--no-staging`` says. The check is the one both drivers run,
    ``release_write_access_checks``, which takes the repositories from the
    dataset registry and asks one emitter; it refuses a missing or outdated
    emitter, a token that cannot write, and a write scope the Hub doesn't
    describe. Starting the emitter also resumes any hand-over a build on this
    machine left queued, as every build's emitter does.
    """

    from microcosm.build.release_publication import release_write_access_checks

    return [
        Check(check.name, check.ok, check.detail)
        for check in release_write_access_checks((release,), staging=True, upload=True)
    ]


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
            f"load5 {load5:.1f} on {host_resources.machine_cpu_count()} CPUs",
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


def usable_memory() -> tuple[int, str] | None:
    """The most memory this process may use, in bytes, and the figure's
    source: the build's one reading of it
    (``microcosm.build.host_resources.memory_ceiling``): physical memory, the
    lowest limit on the process's own control group and those above it where
    that is lower (microcosm#931, microcosm#1815), or a Modal stage
    container's request. None where the machine does not give its memory."""

    try:
        return host_resources.memory_ceiling()
    except host_resources.HostResourcesError:
        return None


def _memory_floor_gib(value: str) -> float:
    """``--min-memory-gib``: a finite number of GiB, zero or less for none."""

    floor = float(value)
    if not math.isfinite(floor):
        raise argparse.ArgumentTypeError(
            "--min-memory-gib must be a finite number of GiB (0 for none)"
        )
    return floor


#: No reading given: :func:`memory_check` reads the memory itself.
_READ_MEMORY = object()


def memory_check(min_memory_gib: float, *, reading: object = _READ_MEMORY) -> Check:
    """The memory this process may use against a floor; it is read
    (:func:`usable_memory`) only when ``reading`` is not given.

    The spine build's own check (``spine_memory_floor``), whose sentence
    names the figure's source: the machine's physical memory, a control
    group's limit or a Modal container's request. A memory that cannot be
    read blocks, unless the floor is zero or less, which is no floor.
    """

    verdict = uk_spine_memory_floor_check(
        min_memory_gib,
        reading=usable_memory() if reading is _READ_MEMORY else reading,
    )
    return Check("memory", verdict.passed, verdict.detail)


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
        env=dict(os.environ),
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
        **os.environ,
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

    def run(
        self,
        step: str,
        argv: list[str],
        *,
        cwd: Path = REPO_ROOT,
        accepted_codes: Collection[int] = (0,),
    ) -> int:
        """Run one step and return its exit code.

        An exit code in ``accepted_codes`` records the step done with it;
        any other records it failed and raises :class:`CutError`.
        """

        self.paths.logs.mkdir(parents=True, exist_ok=True)
        log_path = self.paths.logs / f"{step}.log"
        started = time.monotonic()
        self.record(step, status="running", started_at=_now(), argv=argv)
        self.log(f"[{step}] {shlex.join(argv)}")
        code = self.execute(argv, cwd, log_path, dict(os.environ))
        seconds = round(time.monotonic() - started, 1)
        if code not in accepted_codes:
            self.record(step, status="failed", exit_code=code, seconds=seconds)
            raise CutError(f"{step} exited {code}; see {log_path}")
        self.record(
            step, status="done", exit_code=code, finished_at=_now(), seconds=seconds
        )
        return code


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
    """Keep a failed attempt's outputs, failure reports included."""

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
        # A gate-blocked spine writes its .spine_gates.json before any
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
#: (``--input-h5``), its digest (``--input-sha256``), its build sidecar, its
#: gate report, and the part file of its own checks, which the sidecar binds
#: and stage ``calibration.household_base`` reads beside it.
DENSE_SPINE_BOUND_FILES = (
    SPINE_NAME,
    f"{SPINE_NAME}.sha256",
    f"{_SPINE_STEM}.build.json",
    f"{_SPINE_STEM}.spine_gates.json",
    f"{_SPINE_STEM}.spine.check_results.json",
)
#: Handed over beside them when the spine wrote it: the HMRC replay report.
DENSE_SPINE_EXTRA_FILES = (f"{_SPINE_STEM}.hmrc_replay.json",)
#: The name the spine build's figures file, each step's memory and CPU
#: figures, is handed over under.
DENSE_SPINE_FIGURES_NAME = f"{_SPINE_STEM}.stage_resource_use.json"


def run_dense_spine(
    runner: Runner, *, retry: bool = False, min_memory_gib: float | None = None
) -> None:
    """Build the dense line's spine once; resumable like every step.

    An unfinished attempt is kept. With ``--retry-spine`` it moves aside,
    with its checkpoint folder and the step figures there.
    """

    paths = runner.paths
    done, detail = spine_done(paths, paths.dense_spine_h5)
    if done:
        runner.log(f"[dense-spine] done: {detail}")
        return
    if paths.dense_spine_dir.exists() and any(paths.dense_spine_dir.iterdir()):
        if not retry:
            raise CutError(
                f"{paths.dense_spine_dir} holds an unfinished spine attempt "
                f"({detail}); pass --retry-spine to move it aside and build a "
                "fresh one."
            )
        stamp = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
        aside = paths.dense_spine_dir.with_name(
            f"{paths.dense_spine_dir.name}.failed-{stamp}"
        )
        paths.dense_spine_dir.rename(aside)
        runner.log(f"[dense-spine] moved the unfinished attempt to {aside}")
    paths.dense_spine_dir.mkdir(parents=True, exist_ok=True)
    runner.run(
        "dense-spine",
        dense_spine_argv(paths, python=runner.python, min_memory_gib=min_memory_gib),
    )
    done, detail = spine_done(paths, paths.dense_spine_h5)
    if not done:
        raise CutError(f"the dense spine finished but is not usable: {detail}")


def _dense_spine_figures(paths: CutPaths) -> Path | None:
    """The dense spine's figures file, each step's memory and CPU figures:
    the newest in its checkpoint folder, by build ID, or None."""

    from microcosm.build.uk_runtime.rowwise_staging import (
        STAGE_RESOURCE_USE_DIRECTORY,
    )
    from microcosm.build.uk_runtime.spine_build import spine_checkpoint_directory

    figures = (
        spine_checkpoint_directory(paths.dense_spine_h5, None)
        / STAGE_RESOURCE_USE_DIRECTORY
    )
    if not figures.is_dir():
        return None
    files = sorted(path for path in figures.glob("*.json") if path.is_file())
    return files[-1] if files else None


def dense_spine_handoff(paths: CutPaths) -> list[Path]:
    """Link a done dense spine's files and its step figures into
    ``<cut>/dense-spine-handoff/``, the folder the printed upload sends.

    Nothing leaves the machine here. Hard links take no space; a filesystem
    without them gets copies. Returns the handed-over files.
    """

    done, detail = spine_done(paths, paths.dense_spine_h5)
    if not done:
        raise CutError(f"no dense spine to hand over: {detail}")
    required = [paths.dense_spine_dir / name for name in DENSE_SPINE_BOUND_FILES]
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        raise CutError(f"the dense spine lacks {', '.join(missing)}.")
    optional = [paths.dense_spine_dir / name for name in DENSE_SPINE_EXTRA_FILES]
    handoff = paths.dense_spine_handoff
    handoff.mkdir(parents=True, exist_ok=True)
    handed = {
        source: source.name for source in [*required, *optional] if source.is_file()
    }
    figures = _dense_spine_figures(paths)
    if figures is not None:
        handed[figures] = DENSE_SPINE_FIGURES_NAME
    for source, name in handed.items():
        target = handoff / name
        if target.exists():
            if target.samefile(source):
                continue
            # An earlier attempt's link or copy; the spine itself is untouched.
            target.unlink()
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    return [handoff / name for name in handed.values()]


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
    release: str = RELEASE_ID,
) -> UKCutReference:
    """Resolve ``release``'s current build once per run folder, and keep its record.

    Beside the dataset and its record go the evidence the gates read from it
    (its input-mass totals and carriers, and its surface: the columns it
    exports and the inputs it carries). A reference whose evidence is
    missing gets it written again; nothing re-resolves. ``build`` pins any
    listed build instead of the current one (``--reference-build``), whether
    or not the release has a current build; it is checked and recorded as
    pinned. ``release`` is the national release for ``all`` (step
    ``reference``) and the local-area release for ``local`` (step
    ``local-reference``), which never re-resolves.
    """

    paths = runner.paths
    folder = reference_folder(paths, release)
    record_path = folder / UK_CUT_REFERENCE_RECORD_NAME
    step = "reference" if release == RELEASE_ID else "local-reference"
    if re_resolve and release != RELEASE_ID:
        raise CutError(f"the {release} reference is never resolved again.")
    if build is not None and not re_resolve and record_path.exists():
        recorded = read_uk_cut_reference(record_path)
        if recorded.build != build:
            raise CutError(
                f"the cut compares with {recorded.label}; pass "
                "--re-resolve-reference with --reference-build to move it to "
                f"{build}."
            )
    if re_resolve and paths.build_record.exists():
        # After the cut's own promotion the line's current build is this
        # candidate, and a comparison with itself passes every gate (the review
        # of microcosm#1574). Checked before the recorded reference moves.
        current = check_uk_cut_reference(
            RELEASE_ID, build=build, hub_download=hub_download
        )
        record = _read_json(paths.build_record) or {}
        if current.get("sha256") == candidate_sha256(paths) or current.get(
            "build"
        ) == record.get("build_id"):
            raise CutError(
                f"the national line's current build {current.get('build')} is this "
                "cut's own candidate; a cut cannot compare with itself, so keep the "
                "recorded reference (drop --re-resolve-reference)."
            )
    if re_resolve and folder.exists():
        aside = folder.with_name(
            f"{folder.name}.superseded-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}"
        )
        folder.rename(aside)
        runner.log(f"[{step}] kept the earlier reference as {aside.name}")
    done, detail = reference_done(paths, release)
    if done:
        runner.log(f"[{step}] done: {detail}")
        return read_uk_cut_reference(record_path)
    if record_path.exists():
        reference = read_uk_cut_reference(record_path)
        try:
            verify_uk_cut_reference_file(reference, folder / reference.filename)
        except ValueError:
            pass
        else:
            try:
                # The change since the baseline continues from the reference's
                # own evidence, which a cut resolved before the record began
                # never kept; without it the chain would restart without a
                # trace (round 2 of the review of microcosm#1574).
                if not (folder / UK_CUT_REFERENCE_EVIDENCE_NAME).is_file():
                    keep_uk_cut_reference_evidence(
                        reference, folder, hub_download=hub_download
                    )
                    runner.log(f"[{step}] kept the evidence of {reference.label} again")
                write_evidence(reference, folder / reference.filename, folder)
            except ValueError as error:
                raise CutError(
                    f"the cut's reference evidence cannot be written: {error}"
                ) from error
            runner.log(f"[{step}] wrote the evidence for {reference.label}")
            return reference
    if folder.exists():
        if release != RELEASE_ID:
            raise CutError(
                f"{folder} holds an unusable reference ({detail}); move it "
                "aside to resolve the current build again."
            )
        raise CutError(
            f"{folder} holds an unusable reference ({detail}); pass "
            "--re-resolve-reference to set it aside and resolve the current "
            "build again."
        )
    runner.record(step, status="running", started_at=_now())
    try:
        reference = fetch_uk_cut_reference(
            release, folder, build=build, hub_download=hub_download
        )
        write_evidence(reference, folder / reference.filename, folder)
    except ValueError as error:
        runner.record(step, status="failed", error=str(error)[:600])
        raise CutError(f"the cut has no reference to compare with: {error}") from error
    runner.record(
        step,
        status="done",
        finished_at=_now(),
        reference=reference.label,
        sha256=reference.sha256,
    )
    runner.log(f"[{step}] compared with {reference.label} ({reference.sha256})")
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
    # The national step's outputs. Its build folder also holds the spine, the
    # reference and the runner's own records, which stay where they are.
    unfinished = [
        path
        for path in (paths.artifacts, paths.build_files, paths.build_record)
        if path.exists()
    ]
    if unfinished:
        names = ", ".join(path.name for path in unfinished)
        if not retry:
            raise CutError(
                f"{paths.cut} holds an unfinished national run in {names} "
                f"({detail}); pass --retry-national to move it aside and start "
                "a fresh one."
            )
        aside = paths.cut / f"national.failed-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
        aside.mkdir()
        for path in unfinished:
            path.rename(aside / path.name)
        runner.log(f"[national] moved the unfinished run ({names}) to {aside}")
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


def _logbook_row_pipeline(row: Path) -> object:
    payload = _read_json(row)
    return payload.get("pipeline") if isinstance(payload, Mapping) else None


def run_reform_validation(runner: Runner) -> None:
    paths = runner.paths
    done, detail = reform_validation_done(paths)
    if done:
        runner.log(f"[reform-validation] done: {detail}")
        return
    runner.log(f"[reform-validation] scoring the reforms ({detail})")
    _set_aside(runner, "reform-validation", paths.reform_validation)
    runner.run(
        "reform-validation",
        reform_validation_argv(
            paths, python=runner.python, candidate_sha256=candidate_sha256(paths)
        ),
    )
    done, detail = reform_validation_done(paths)
    if not done:
        raise CutError(f"the reform validation is not complete: {detail}")


def national_logbook_row(paths: CutPaths) -> str:
    """The digest of the national build's own Logbook row.

    The build spools exactly one row under ``logbook-spool/``, named by its
    digest; the certification's row chains on it, as the hand-run launchers
    chain it, so the two never share a predecessor. Each certification
    attempt spools its own row there too, under
    ``UK_RELEASE_CUT_CERTIFICATION_PIPELINE``; those are not the build's.
    """

    spool = paths.build_files / "logbook-spool"
    rows = [
        row
        for row in sorted(spool.glob("*.json"))
        if _logbook_row_pipeline(row) != UK_RELEASE_CUT_CERTIFICATION_PIPELINE
    ]
    if len(rows) != 1:
        raise CutError(
            f"{spool} holds {len(rows)} Logbook rows of the build; "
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


def run_certify(runner: Runner) -> dict[str, Any]:
    """Certify the build and assemble its release folder; return the
    assembly's summary."""

    paths = runner.paths
    # Before the early return: a cut certified against a build withdrawn
    # since must not go on to publish (round 2 of the review).
    _refuse_a_withdrawn_reference(paths)
    done, detail = certify_done(paths)
    if done:
        runner.log(f"[certify] done: {detail}")
        return _read_json(paths.cut / "assemble_summary.json") or {}
    if paths.release_dir.exists():
        raise CutError(
            f"{paths.release_dir} exists, but {detail}; inspect it. Certification "
            "assembles the release directory and refuses an existing one, so "
            "move it aside, with assemble_summary.json and the calibration "
            "weights beside the dataset, to certify the build again."
        )
    # Certification chains its Logbook row on the build's own row; refused
    # here before the step starts.
    national_logbook_row(paths)
    _set_aside(
        runner,
        "certify",
        paths.release_cut_gates,
        paths.national_release_check_results,
        paths.national_check_results,
        paths.certification,
    )
    runner.run("certify", certify_argv(paths, python=runner.python))
    # tools/certify_build.py prints the assembly's summary last.
    summary = _last_json_object((paths.logs / "certify.log").read_text())
    build = summary.get("build")
    if not isinstance(build, str) or not build:
        raise CutError("certification printed no assembled build; see logs/certify.log")
    (paths.cut / "assemble_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True)
    )
    done, detail = certify_done(paths)
    if not done:
        raise CutError(f"the release cut is not certified: {detail}")
    return summary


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


def upload_state(
    build: str, *, hub_download: Callable[..., str] | None = None
) -> tuple[bool, bool]:
    """Whether the repository's ``releases.json`` lists ``build`` of the
    release, and whether it names it as the release's current build.

    A withdrawn build stays listed, and uploading it again changes nothing.
    """

    from microcosm.data.releases_record import (
        RELEASES_RECORD_PATH,
        parse_releases_record,
    )

    if hub_download is None:
        from huggingface_hub import hf_hub_download as hub_download
    try:
        path = hub_download(
            repo_id=PUBLISH_REPO, filename=RELEASES_RECORD_PATH, repo_type="dataset"
        )
        record = parse_releases_record(Path(path).read_bytes())
    except Exception as error:  # the Hub's 404/401, a dropped connection
        raise CutError(
            f"cannot read {PUBLISH_REPO}'s {RELEASES_RECORD_PATH}: {error}"
        ) from error
    release = record.releases.get(RELEASE_ID)
    if release is None:
        return False, False
    return build in release.builds, release.current == build


def verification_report(paths: CutPaths) -> dict[str, Any] | None:
    """The verification report the release folder's manifest lists, when the
    file is in the folder with the SHA-256 the manifest gives it."""

    from microcosm.build.build_verification import VERIFICATION_REPORT_FILE

    manifest = _read_json(paths.release_dir / "release_manifest.json") or {}
    artifacts = manifest.get("artifacts")
    entries = [
        entry
        for entry in (artifacts.values() if isinstance(artifacts, Mapping) else ())
        if isinstance(entry, Mapping) and entry.get("role") == "verification_report"
    ]
    if len(entries) != 1:
        return None
    try:
        data = (paths.release_dir / VERIFICATION_REPORT_FILE).read_bytes()
    except FileNotFoundError:
        return None
    if hashlib.sha256(data).hexdigest() != entries[0].get("sha256"):
        return None
    try:
        report = json.loads(data)
    except json.JSONDecodeError:
        return None
    return report if isinstance(report, dict) else None


def verify_done(paths: CutPaths, build: str | None = None) -> tuple[bool, str]:
    """The release folder lists a verification report of ``build`` (of any
    build when it is None)."""

    report = verification_report(paths)
    if report is None:
        return False, f"{paths.release_dir} lists no verification report"
    if build is not None and report.get("build") != build:
        return False, (
            f"{paths.release_dir} lists the verification report of "
            f"{report.get('build')}, not {build}"
        )
    return True, (
        f"{paths.release_dir} lists the verification report of "
        f"{report.get('build')} (verdict {report.get('verdict')})"
    )


def staged_run_id(paths: CutPaths) -> str:
    """The staged run ID of the verified release folder:
    ``<build>-v<verified_at>``."""

    from microcosm.build import build_folder_staging

    try:
        return build_folder_staging.default_staged_run_id(
            paths.release_dir, artifact_root=paths.artifacts
        )
    except (ValueError, FileNotFoundError) as error:
        raise CutError(str(error)) from error


def stage_done(paths: CutPaths) -> tuple[bool, str]:
    """The staged-bundle repository's ``staged/<run ID>/`` holds this
    folder's verification report, so a resumed run skips the step. A build
    verified again has a new ``verified_at``, so a new run ID."""

    from microcosm.build import build_folder_staging

    run_id = staged_run_id(paths)
    try:
        state = build_folder_staging.staged_report_state(
            paths.release_dir, run_id=run_id
        )
    except ValueError as error:
        raise CutError(str(error)) from error
    except Exception as error:  # the Hub's 404/401, a dropped connection
        raise CutError(f"cannot read staged/{run_id}/: {error}") from error
    if state == "same_report":
        return True, f"staged/{run_id}/ holds this verification report"
    return False, f"staged/{run_id}/: {state}"


def run_verify(runner: Runner, build: str, *, checks: Sequence[str]) -> dict[str, Any]:
    """Verify the release folder and return its verification report.

    Verification exits 1 when its report fails, having written both files:
    that is the run's outcome, so the step is done. The step records what it
    gave verification, and a resumed run keeps the folder's report only
    while it is the report that verification wrote, for the checks modes
    and part files the run gives now; otherwise it verifies the folder
    again, unless the build is already uploaded. A verification that wrote
    no new report stops the run, so an earlier report is never taken for
    this run's (review of tracker task 3.1 · 6).
    """

    from microcosm.build import build_verification

    paths = runner.paths
    parts = part_results_files(paths)

    def record_now() -> dict[str, Any]:
        return build_verification.verification_record(
            paths.release_dir, part_results=parts, checks=checks
        )

    done, detail = verify_done(paths, build)
    if done:
        recorded = runner.state()["steps"].get("verify", {}).get("verification")
        change = build_verification.verification_record_change(recorded, record_now())
        if change is not None:
            _refuse_to_verify_an_uploaded_build_again(build, change)
            runner.log(f"[verify] verifying {build} again: {change}")
            done = False
    if done:
        runner.log(f"[verify] done: {detail}")
    else:
        report_before = record_now()["report_sha256"]
        code = runner.run(
            "verify",
            verify_argv(paths, python=runner.python, checks=checks),
            cwd=paths.cut,
            accepted_codes=(0, 1),
        )
        written = record_now()
        if written["report_sha256"] in (None, report_before):
            runner.record("verify", status="failed")
            raise CutError(
                f"verify exited {code}, but wrote no new verification report "
                f"into {paths.release_dir}; see {paths.logs / 'verify.log'}"
            )
        done, detail = verify_done(paths, build)
        if not done:
            raise CutError(f"verify finished, but {detail}; see {paths.logs}")
        runner.record("verify", verification=written)
    report = verification_report(paths)
    assert report is not None
    return report


def _refuse_to_verify_an_uploaded_build_again(build: str, change: str) -> None:
    """An uploaded build carries the report it was uploaded with, so a
    resumed run whose verification inputs changed since stops instead of
    writing another (exit 2). Uploaded means ``releases.json`` lists the
    build, whatever the upload step recorded: an upload can list it and then
    fail its own check after the hand-over (the rule tracker task 3.1 · 7
    keeps for the local-area build)."""

    listed, _current = upload_state(build)
    if listed:
        raise CutError(
            f"build {build} is already uploaded, with the verification report "
            "its upload carries, so a resumed run does not verify it again; "
            f"what verification is given changed since: {change}"
        )


def run_stage_bundle(runner: Runner) -> str:
    """Stage the verified release folder; return its staged run ID."""

    paths = runner.paths
    run_id = staged_run_id(paths)
    done, detail = stage_done(paths)
    if done:
        runner.log(f"[stage] done: {detail}")
        return run_id
    runner.run("stage", stage_argv(paths, python=runner.python), cwd=paths.cut)
    return run_id


def run_upload(
    runner: Runner, build: str, *, require_collector_record: bool
) -> dict[str, Any]:
    """Upload the build; return whether it is uploaded and made current.

    With ``require_collector_record`` the upload exits 3 when it made the
    build current and the collector hasn't accepted its releases-record
    submission: the build stays uploaded and current, the step is done, and
    the outcome says ``collector_record_accepted: False``, as it does again
    for a resumed run whose upload step ended so.

    The step is done only when ``releases.json`` lists the build and the
    upload step finished with an accepted code. A build listed after an
    upload that stopped (a Modal run's time limit, while it waited for the
    collector) or failed (its check after the hand-over) goes to the upload
    command again, which checks it again and, with
    ``require_collector_record``, the collector's record of it.
    """

    paths = runner.paths
    uploaded, current = upload_state(build)
    recorded = runner.state()["steps"].get("upload", {})
    if uploaded and recorded.get("status") == "done":
        runner.log(
            f"[upload] done: releases.json lists {build}"
            + (" as the release's current build" if current else "")
        )
        code = recorded.get("exit_code")
    else:
        code = runner.run(
            "upload",
            upload_argv(
                paths,
                python=runner.python,
                require_collector_record=require_collector_record,
            ),
            cwd=paths.cut,
            accepted_codes=(0, 3) if require_collector_record else (0,),
        )
        uploaded, current = upload_state(build)
        if not uploaded:
            runner.record("upload", status="failed")
            raise CutError(
                f"upload exited {code}, but releases.json does not list {build}; "
                f"see {paths.logs / 'upload.log'}"
            )
    outcome: dict[str, Any] = {"uploaded": uploaded, "made_current": current}
    if require_collector_record and code == 3:
        outcome["collector_record_accepted"] = False
    return outcome


def run_release_steps(
    runner: Runner,
    build: str,
    *,
    checks: Sequence[str],
    staging: bool,
    require_collector_record: bool,
) -> dict[str, Any]:
    """Verify, stage and upload the certified build; return the outcome the
    receipt records.

    The report decides what runs: ``stage`` always, unless ``staging`` is
    off; ``upload`` only when the report's build group passed and it names a
    release candidate.
    """

    paths = runner.paths
    # Again here, for a run whose certification was already done (round 2 of
    # the review of microcosm#1574).
    _refuse_a_withdrawn_reference(paths)
    report = run_verify(runner, build, checks=checks)
    if staging:
        run_id: str | None = run_stage_bundle(runner)
    else:
        run_id = None
        runner.log("[stage] skipped: --no-staging")
    groups = report.get("groups") if isinstance(report.get("groups"), Mapping) else {}
    build_group = (
        groups.get("build") if isinstance(groups.get("build"), Mapping) else {}
    )
    build_verdict = build_group.get("verdict")
    if build_verdict == "passed" and report.get("release_candidate") is True:
        upload = run_upload(
            runner, build, require_collector_record=require_collector_record
        )
    else:
        reason = (
            f"its build group is {build_verdict}"
            if build_verdict != "passed"
            else "it names no release candidate"
        )
        runner.log(
            f"[upload] not uploaded: {build}'s verification report says {reason}"
        )
        upload = {"uploaded": False, "made_current": False}
    return {"verdict": report.get("verdict"), "staged_run_id": run_id, **upload}


def outcome_text(paths: CutPaths, build: str, outcome: Mapping[str, Any]) -> str:
    """One sentence on where the run left the build."""

    staged = (
        f"staged as {outcome['staged_run_id']}"
        if outcome["staged_run_id"]
        else "not staged (--no-staging)"
    )
    if outcome["made_current"]:
        return f"build {build} verified, {staged}, uploaded and made current"
    if outcome["uploaded"]:
        return (
            f"build {build} verified ({outcome['verdict']}), {staged} and "
            f"uploaded, not made current: see {paths.logs / 'upload.log'}"
        )
    return (
        f"build {build} verified ({outcome['verdict']}) and {staged}; not "
        "uploaded, since its verification report's build group failed or it "
        "names no release candidate"
    )


def unaccepted_record_text(build: str) -> str:
    """Why a run whose upload exited 3 stops, and the command that ends it."""

    return (
        f"the upload made {build} the current build of {RELEASE_ID}, but the "
        "collector hasn't accepted the upload's releases-record submission, "
        "and this container's event queue file won't retry it. From a build "
        "machine, while releases.json still names the build as current, run: "
        f"{resend_record_command(build)}"
    )


def _build_time_evaluation(paths: CutPaths) -> dict[str, Any] | None:
    """The national build's own comparison, and whether the cut superseded it.

    After ``--re-resolve-reference`` the national step is not rerun, so the
    build's manifest still names the earlier reference while the score
    receipt and the certification name the cut's (the review of
    microcosm#1574).
    """

    manifest = _read_json(paths.build_files / "rowwise_candidate_manifest.json") or {}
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
        # Schema 2 dropped schema 1's ``signing_key_sha256``.
        "schema_version": 2,
        "kind": "microcosm.uk_cut_receipt",
        "release_id": RELEASE_ID,
        "label": paths.label,
        "code": {"repository": "PolicyEngine/microcosm", "commit": paths.commit},
        "engine": _engine_version(),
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
        if paths.build_record.exists()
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
# Verify, stage and upload an assembled release folder                         #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class ReleaseFolder:
    """An assembled release folder, and what verifying and uploading it reads.

    ``artifact_root`` holds the dataset the folder lists, outside the folder;
    ``part_results`` are the run's part files of check results, in the order
    its steps wrote them.
    """

    release: str
    folder: Path
    artifact_root: Path
    part_results: tuple[Path, ...]


def release_verify_argv(
    target: ReleaseFolder, *, python: str, checks: Sequence[str]
) -> list[str]:
    """Verify the release folder: write its check results and verification
    report into it (``microcosm-verify-release-build``). A part file that
    isn't there is left out: verification refuses the folder (exit 2) when a
    part its build manifest lists is missing."""

    argv = [
        python, "-m", "microcosm.build.build_verification", str(target.folder),
        "--artifact-root", str(target.artifact_root),
    ]  # fmt: skip
    for part in target.part_results:
        if part.is_file():
            argv += ["--part-results", str(part)]
    if checks:
        argv += ["--checks", *checks]
    return argv


def release_stage_argv(target: ReleaseFolder, *, python: str) -> list[str]:
    """Stage the verified release folder as one bundle
    (``microcosm-stage-release-build``), under the default run ID
    ``<build>-v<verified_at>``."""

    return [
        python, "-m", "microcosm.build.build_folder_staging", str(target.folder),
        "--artifact-root", str(target.artifact_root),
    ]  # fmt: skip


def release_upload_argv(
    target: ReleaseFolder, *, python: str, require_collector_record: bool = False
) -> list[str]:
    """Upload the build into its own folder
    (``microcosm-publish-release-build``). The command makes it the release's
    current build when its verification report allows it; no
    ``--make-current`` is passed."""

    argv = [
        python, "-m", PUBLISHER_MODULE, str(target.folder),
        "--repo-id", PUBLISH_REPO,
        "--artifact-root", str(target.artifact_root),
    ]  # fmt: skip
    if require_collector_record:
        argv.append("--require-collector-record")
    return argv


def release_resend_record_command(release: str, build: str) -> str:
    """The command that sends a current build's releases-record to the
    collector again, run from a build machine."""

    return shlex.join(["microcosm-promote-release-build", PUBLISH_REPO, release, build])


def release_unaccepted_record_text(release: str, build: str) -> str:
    """Why a run whose upload exited 3 stops, and the command that ends it."""

    return (
        f"the upload made {build} the current build of {release}, but the "
        "collector hasn't accepted the upload's releases-record submission, "
        "and this container's event queue file won't retry it. From a build "
        "machine, while releases.json still names the build as current, run: "
        f"{release_resend_record_command(release, build)}"
    )


def release_upload_state(
    build: str, *, release: str, hub_download: Callable[..., str] | None = None
) -> tuple[bool, bool]:
    """Whether the repository's ``releases.json`` lists ``build`` of
    ``release``, and whether it names it as the release's current build.

    A withdrawn build stays listed, and uploading it again changes nothing.
    """

    from microcosm.data.releases_record import (
        RELEASES_RECORD_PATH,
        parse_releases_record,
    )

    if hub_download is None:
        from huggingface_hub import hf_hub_download as hub_download
    try:
        path = hub_download(
            repo_id=PUBLISH_REPO, filename=RELEASES_RECORD_PATH, repo_type="dataset"
        )
        record = parse_releases_record(Path(path).read_bytes())
    except Exception as error:  # the Hub's 404/401, a dropped connection
        raise CutError(
            f"cannot read {PUBLISH_REPO}'s {RELEASES_RECORD_PATH}: {error}"
        ) from error
    listed = record.releases.get(release)
    if listed is None:
        return False, False
    return build in listed.builds, listed.current == build


def release_verification_report(target: ReleaseFolder) -> dict[str, Any] | None:
    """The verification report the release folder's manifest lists, when the
    file is in the folder with the SHA-256 the manifest gives it."""

    from microcosm.build.build_verification import VERIFICATION_REPORT_FILE

    manifest = _read_json(target.folder / "release_manifest.json") or {}
    artifacts = manifest.get("artifacts")
    entries = [
        entry
        for entry in (artifacts.values() if isinstance(artifacts, Mapping) else ())
        if isinstance(entry, Mapping) and entry.get("role") == "verification_report"
    ]
    if len(entries) != 1:
        return None
    try:
        data = (target.folder / VERIFICATION_REPORT_FILE).read_bytes()
    except FileNotFoundError:
        return None
    if hashlib.sha256(data).hexdigest() != entries[0].get("sha256"):
        return None
    try:
        report = json.loads(data)
    except json.JSONDecodeError:
        return None
    return report if isinstance(report, dict) else None


def release_check_mode_changes(
    report: Mapping[str, Any], checks: Sequence[str]
) -> list[str]:
    """How the modes ``checks`` names (``--checks``' values) differ from the
    modes the report's check groups ran in; empty when they match. A
    ``checks`` that names no build mode leaves it to the build's parts, so
    any recorded build mode matches it."""

    from microcosm.build.build_verification import parse_check_group_modes

    modes = parse_check_group_modes(list(checks))
    groups = report.get("groups")
    groups = groups if isinstance(groups, Mapping) else {}
    changes = []
    for group, mode in (("build", modes.build), ("promotion", modes.promotion)):
        recorded = groups.get(group)
        recorded_mode = recorded.get("mode") if isinstance(recorded, Mapping) else None
        if mode is not None and recorded_mode != mode:
            changes.append(f"its {group} checks ran in {recorded_mode}, not {mode}")
    return changes


def release_verify_done(
    target: ReleaseFolder, build: str, *, checks: Sequence[str] = ()
) -> tuple[bool, str]:
    """The release folder lists a verification report of ``build`` whose
    check groups ran in the modes ``checks`` names."""

    report = release_verification_report(target)
    if report is None:
        return False, f"{target.folder} lists no verification report"
    if report.get("build") != build:
        return False, (
            f"{target.folder} lists the verification report of "
            f"{report.get('build')}, not {build}"
        )
    changes = release_check_mode_changes(report, checks)
    if changes:
        return False, (
            f"{target.folder} lists the verification report of {build}, but "
            + " and ".join(changes)
        )
    return True, (
        f"{target.folder} lists the verification report of {build} "
        f"(verdict {report.get('verdict')})"
    )


def release_staged_run_id(target: ReleaseFolder) -> str:
    """The staged run ID of the verified release folder:
    ``<build>-v<verified_at>``."""

    from microcosm.build import build_folder_staging

    try:
        return build_folder_staging.default_staged_run_id(
            target.folder, artifact_root=target.artifact_root
        )
    except (ValueError, FileNotFoundError) as error:
        raise CutError(str(error)) from error


def release_stage_done(target: ReleaseFolder) -> tuple[bool, str]:
    """The staged-bundle repository's ``staged/<run ID>/`` holds this
    folder's verification report. A build verified again has a new
    ``verified_at``, so a new run ID."""

    from microcosm.build import build_folder_staging

    run_id = release_staged_run_id(target)
    try:
        state = build_folder_staging.staged_report_state(target.folder, run_id=run_id)
    except ValueError as error:
        raise CutError(str(error)) from error
    if state == "same_report":
        return True, f"staged/{run_id}/ holds this verification report"
    return False, f"staged/{run_id}/: {state}"


def run_release_verify(
    runner: Runner,
    target: ReleaseFolder,
    build: str,
    *,
    checks: Sequence[str],
    hub_download: Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Verify the release folder and return its verification report.

    Verification exits 1 when its report fails, having written both files:
    that is the run's outcome, so the step is done. A rerun reuses the
    folder's report only when its check groups ran in the modes ``checks``
    names: a rerun with other modes (``--checks promotion=skip`` after a
    run that enforced them) verifies again, so the upload carries the
    report of the modes asked for. Once ``releases.json`` lists the build,
    it is uploaded with the folder's report and never changes, whether or
    not the upload step finished (its check after the hand-over can fail),
    and verifying again would leave the folder holding a report the
    uploaded build doesn't have: the run is refused.
    """

    done, detail = release_verify_done(target, build, checks=checks)
    if done:
        runner.log(f"[verify] done: {detail}")
    else:
        report = release_verification_report(target)
        if report is not None and report.get("build") == build:
            uploaded, _ = release_upload_state(
                build, release=target.release, hub_download=hub_download
            )
        else:
            uploaded = False
        if uploaded:
            raise CutError(
                f"{build} is already uploaded (releases.json lists it) with the "
                f"verification report its folder lists: {detail}. Verifying it "
                "again would leave "
                "the folder holding a report the uploaded build doesn't have; "
                "rerun with the modes that report records."
            )
        runner.run(
            "verify",
            release_verify_argv(target, python=runner.python, checks=checks),
            cwd=runner.paths.cut,
            accepted_codes=(0, 1),
        )
        done, detail = release_verify_done(target, build, checks=checks)
        if not done:
            raise CutError(f"verify finished, but {detail}; see {runner.paths.logs}")
    report = release_verification_report(target)
    assert report is not None
    return report


def run_release_stage(runner: Runner, target: ReleaseFolder) -> str:
    """Stage the verified release folder; return its staged run ID."""

    run_id = release_staged_run_id(target)
    done, detail = release_stage_done(target)
    if done:
        runner.log(f"[stage] done: {detail}")
    else:
        runner.run(
            "stage",
            release_stage_argv(target, python=runner.python),
            cwd=runner.paths.cut,
        )
    runner.record("stage", staged_run_id=run_id)
    return run_id


def run_release_upload(
    runner: Runner,
    target: ReleaseFolder,
    build: str,
    *,
    hub_download: Callable[..., str] | None = None,
    require_collector_record: bool = False,
) -> dict[str, Any]:
    """Upload the build; return whether it is uploaded and made current.

    With ``require_collector_record`` the upload exits 3 when it made the
    build current and the collector hasn't accepted its releases-record
    submission: the build stays uploaded and current, the step is done, and
    the outcome says ``collector_record_accepted: False``, as it does again
    for a resumed run whose upload step ended so.

    The step is done only when ``releases.json`` lists the build and the
    upload step finished with an accepted code, as 3.1 · 6's national
    upload is. A build listed after an upload that stopped (a Modal run's
    time limit, while it waited for the collector) or failed (its check
    after the hand-over) goes to the upload command again, which checks it
    again and, with ``require_collector_record``, the collector's record of
    it.
    """

    uploaded, current = release_upload_state(
        build, release=target.release, hub_download=hub_download
    )
    recorded = runner.state()["steps"].get("upload", {})
    if uploaded and recorded.get("status") == "done":
        runner.log(
            f"[upload] done: releases.json lists {build}"
            + (" as the release's current build" if current else "")
        )
        code = recorded.get("exit_code")
    else:
        code = runner.run(
            "upload",
            release_upload_argv(
                target,
                python=runner.python,
                require_collector_record=require_collector_record,
            ),
            cwd=runner.paths.cut,
            accepted_codes=(0, 3) if require_collector_record else (0,),
        )
        uploaded, current = release_upload_state(
            build, release=target.release, hub_download=hub_download
        )
        if not uploaded:
            raise CutError(
                f"upload finished, but releases.json does not list {build}; "
                f"see {runner.paths.logs / 'upload.log'}"
            )
    outcome: dict[str, Any] = {"uploaded": uploaded, "made_current": current}
    if require_collector_record and code == 3:
        outcome["collector_record_accepted"] = False
    return outcome


def upload_allowed(report: Mapping[str, Any]) -> tuple[bool, str]:
    """Whether a verification report allows the upload: its build group
    passed and it names a release candidate; else why not."""

    groups = report.get("groups") if isinstance(report.get("groups"), Mapping) else {}
    build_group = (
        groups.get("build") if isinstance(groups.get("build"), Mapping) else {}
    )
    verdict = build_group.get("verdict")
    if verdict != "passed":
        return False, f"its build group is {verdict}"
    if report.get("release_candidate") is not True:
        return False, "it names no release candidate"
    return True, "its build group passed"


# --------------------------------------------------------------------------- #
# The UK local-area build (``local``)                                           #
# --------------------------------------------------------------------------- #


def local_cut_paths(
    work_dir: Path,
    label: str,
    head: str,
    *,
    is_ancestor: Callable[[str, str], bool],
    retry: bool = False,
) -> CutPaths:
    """The run folder ``local`` works in at checkout ``head``.

    A rerun after a sign-off runs at the sign-off's head, a later commit
    than build 1's, whose folder name it doesn't have. So the folder is the
    one of this label whose ``state.json`` records ``local-build-1`` at a
    commit ``head`` descends from, and records that build 1 stopped for a
    sign-off (``local-signoff``); once that run's build 2 has started, only
    at the commit build 2 runs at. With none, the folder of ``head``: a
    later commit than a finished build 2's starts its own folder, as for
    ``all``. Two such folders are refused: which build 1 the rerun
    continues is the operator's choice.

    A build 2 that started at another commit and didn't finish is refused,
    naming its folder and commit, since a new folder here would start a new
    reference, ladder, spine and build 1; with ``retry``
    (``--retry-local-build``) the run is continued, and build 2 retried, at
    ``head``.
    """

    pattern = re.compile(rf"{re.escape(label)}-[0-9a-f]{{9}}")
    cuts = work_dir / "cuts"
    found: list[tuple[Path, str]] = []
    # Runs whose build 2 started at another commit and didn't finish.
    stopped_elsewhere: list[tuple[Path, str, str]] = []
    for folder in sorted(cuts.iterdir()) if cuts.is_dir() else ():
        if not folder.is_dir() or not pattern.fullmatch(folder.name):
            continue
        steps = (_read_json(folder / "state.json") or {}).get("steps")
        steps = steps if isinstance(steps, Mapping) else {}
        build_1 = steps.get("local-build-1")
        commit = build_1.get("commit") if isinstance(build_1, Mapping) else None
        build_2 = steps.get("local-build-2")
        build_2 = build_2 if isinstance(build_2, Mapping) else {}
        build_2_commit = build_2.get("checkout_commit")
        if not (
            isinstance(commit, str)
            and commit[:9] == folder.name[-9:]
            and isinstance(steps.get("local-signoff"), Mapping)
            and is_ancestor(commit, head)
        ):
            continue
        if build_2_commit in (None, head):
            found.append((folder, commit))
        elif build_2.get("status") != "done":
            if retry:
                found.append((folder, commit))
            else:
                stopped_elsewhere.append((folder, commit, str(build_2_commit)))
    if len(found) + len(stopped_elsewhere) > 1:
        names = ", ".join(
            str(folder)
            for folder in sorted(
                [folder for folder, _ in found]
                + [folder for folder, _, _ in stopped_elsewhere]
            )
        )
        raise CutError(
            f"build 1 of label {label!r} ran in more than one run folder that "
            f"this checkout descends from ({names}); move aside the ones this "
            "run should not continue."
        )
    if found:
        return CutPaths(work_dir, label, found[0][1])
    if stopped_elsewhere:
        folder, _, build_2_commit = stopped_elsewhere[0]
        raise CutError(
            f"build 2 of the run in {folder} started at {build_2_commit[:9]} "
            "and didn't finish. Rerun from that commit, or pass "
            "--retry-local-build to retry build 2 at this checkout; to give "
            f"the run up instead, use another --label, or move {folder} aside."
        )
    return CutPaths(work_dir, label, head)


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    """Whether commit ``descendant`` descends from ``ancestor`` (or is it)."""

    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, descendant],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
        ).returncode
        == 0
    )


def _signoff_drafter() -> ModuleType:
    """``tools/draft_uk_dense_signoff.py``, loaded once by its path."""

    name = "draft_uk_dense_signoff"
    loaded = sys.modules.get(f"tools.{name}") or sys.modules.get(name)
    if loaded is not None:
        return loaded
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "tools" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before it runs: its dataclasses look their module up.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def local_preflight(args: argparse.Namespace, paths: CutPaths) -> list[Check]:
    """What ``local`` needs before it builds: the national ``all``'s checks,
    and the memory floor the dense spine holds."""

    checks = git_checks(allow_off_main=args.allow_off_main)
    checks += environment_checks()
    # The local-area release uploads to the same release and staging
    # repositories as the national release.
    checks += hub_checks()
    checks.append(register_expiry_check(date.today()))
    checks += host_checks(
        paths.work_dir,
        min_free_gb=args.min_free_gb,
        reservation_tool=args.reservation_tool,
        reservation_caller=args.reservation_caller,
    )
    checks.append(memory_check(args.min_memory_gib))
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


def _sha256_or_none(path: Path) -> str | None:
    return _sha256_file(path) if path.is_file() else None


def ladder_done(paths: CutPaths) -> tuple[bool, str]:
    """The ladder, and its summary naming its SHA-256."""

    if not paths.ladder.is_file():
        return False, "no ladder yet"
    summary = _read_json(paths.ladder.with_suffix(".summary.json")) or {}
    recorded = summary.get("output_sha256")
    if not recorded or _sha256_file(paths.ladder) != recorded:
        return False, "the ladder does not match its summary"
    return True, f"ladder {recorded}"


def run_ladder(runner: Runner) -> None:
    paths = runner.paths
    done, detail = ladder_done(paths)
    if done:
        runner.log(f"[ladder] done: {detail}")
        return
    paths.ladder.parent.mkdir(parents=True, exist_ok=True)
    runner.run(
        "ladder",
        [
            runner.python,
            str(REPO_ROOT / "tools/build_uk_oa_ladder_artifact.py"),
            "--out", str(paths.ladder),
            "--cache-dir", str(paths.ladder_cache),
        ],
    )  # fmt: skip
    done, detail = ladder_done(paths)
    if not done:
        raise CutError(f"the ladder finished but is not usable: {detail}")


def local_pins(paths: CutPaths, sources: Mapping[str, InputSource]) -> str:
    """The pins file's text: the dense spine's and the ladder's digests, as
    their own sidecars record them, and the Chronicle artifact's, as
    ``tools/uk_cut_inputs.json`` pins them."""

    chronicle = {pin.name: pin.sha256 for pin in sources["chronicle_uk"].files}
    summary = _read_json(paths.ladder.with_suffix(".summary.json")) or {}
    pins = {
        "spine": spine_sha256(paths, paths.dense_spine_h5),
        "ladder": summary.get("output_sha256"),
        "facts": chronicle["consumer_facts.jsonl"],
        "manifest": chronicle["manifest.json"],
    }
    return "".join(f"{name}={value}\n" for name, value in pins.items())


def run_local_env_preflight(runner: Runner) -> None:
    """The local-area preflight's ``--env`` check of the pinned inputs and
    the doctrine constants, once per pins file."""

    paths = runner.paths
    text = local_pins(paths, runner.sources)
    pins_sha256 = hashlib.sha256(text.encode()).hexdigest()
    recorded = runner.state()["steps"].get("local-env-preflight", {})
    if recorded.get("status") == "done" and recorded.get("pins_sha256") == pins_sha256:
        runner.log("[local-env-preflight] done: the inputs match their pins")
        return
    paths.local_pins.write_text(text)
    runner.run(
        "local-env-preflight",
        [
            runner.python,
            str(REPO_ROOT / "tools/preflight_uk_local_release_candidate.py"),
            "--env",
            "--pins", str(paths.local_pins),
            "--spine-h5", str(paths.dense_spine_h5),
            "--ladder", str(paths.ladder),
            "--ledger-facts", str(paths.inputs / "chronicle_uk"),
        ],
    )  # fmt: skip
    runner.record("local-env-preflight", pins_sha256=pins_sha256)


def local_build_argv(
    paths: CutPaths,
    *,
    python: str,
    sources: Mapping[str, InputSource],
    out: Path,
    review_date: str,
    graph_store: Path,
    logbook_prev_row_digest: str | None,
    gate_review_date: str | None = None,
) -> list[str]:
    """A local-area build of the release candidate, every input from the run
    folder. Build 2 (``gate_review_date``) repeats build 1's arguments and
    reuses its solve."""

    from microcosm.build.uk_runtime.rowwise_posture import UK_DENSE_SEED
    from microcosm.build.uk_runtime.spine_build import SPINE_SUPPORT_FLAGS

    chronicle = {pin.name: pin.sha256 for pin in sources["chronicle_uk"].files}
    ladder = (_read_json(paths.ladder.with_suffix(".summary.json")) or {}).get(
        "output_sha256"
    )
    spine = spine_sha256(paths, paths.dense_spine_h5)
    if not spine or not ladder:
        raise CutError("a local-area build needs the dense spine and the ladder.")
    argv = [
        python,
        str(REPO_ROOT / "tools/build_uk_full.py"),
        "--release-role", "dense",
        "--release-candidate",
        "--input-h5", str(paths.dense_spine_h5),
        "--input-sha256", spine,
        "--ladder", str(paths.ladder),
        "--ladder-sha256", str(ladder),
        "--ledger-facts", str(paths.inputs / "chronicle_uk"),
        "--ledger-facts-sha256", chronicle["consumer_facts.jsonl"],
        "--ledger-manifest-sha256", chronicle["manifest.json"],
        "--seed", str(UK_DENSE_SEED),
        "--input-mass-reference",
        str(paths.local_reference_dir / UK_CUT_REFERENCE_INPUT_MASS_NAME),
        "--reference-surface",
        str(paths.local_reference_dir / UK_CUT_REFERENCE_SURFACE_NAME),
        "--review-date", review_date,
        "--graph-store", str(graph_store),
    ]  # fmt: skip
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
    if gate_review_date is not None:
        argv += ["--gate-review-date", gate_review_date, "--require-solve-reuse"]
    argv += ["--out", str(out)]
    return argv


def logbook_rows(folder: Path) -> list[str]:
    """The Logbook rows a build wrote into its build folder: their digests,
    which are their file names."""

    spool = folder / "logbook-spool"
    if not spool.is_dir():
        return []
    return sorted(path.stem for path in spool.glob("*.json"))


def failing_release_checks(folder: Path) -> list[str] | None:
    """The release checks a build failed, as its report of its calibrated
    checks names them (``enforcement``); None without the report."""

    report = _read_json(folder / LOCAL_GATE_REPORT_NAME)
    if report is None:
        return None
    enforcement = report.get("enforcement")
    enforcement = enforcement if isinstance(enforcement, Mapping) else {}
    return sorted(
        {
            str(name)
            for key in ("enforced_blocking", "unenforced_release_failures")
            for name in enforcement.get(key) or ()
        }
    )


def local_build_done(paths: CutPaths, number: int) -> tuple[bool, str]:
    """Build ``number`` is done: one Logbook row and the report of its
    calibrated checks; a build that failed none of them also has its manifest,
    whose dataset digest matches the file. Build 2 must fail none."""

    folder = paths.local_build(number)
    rows = logbook_rows(folder)
    if len(rows) != 1:
        return False, f"{folder.name} holds {len(rows)} Logbook rows"
    failing = failing_release_checks(folder)
    if failing is None:
        return False, f"{folder.name} has no {LOCAL_GATE_REPORT_NAME}"
    if failing:
        if number == 2:
            return False, f"{folder.name} failed {', '.join(failing)}"
        return True, f"{folder.name} failed {', '.join(failing)}"
    manifest = _read_json(folder / "rowwise_candidate_manifest.json") or {}
    dataset = (manifest.get("outputs") or {}).get("dataset") or {}
    path = folder / Path(str(dataset.get("path") or "")).name
    if not dataset.get("sha256") or _sha256_or_none(path) != dataset["sha256"]:
        return False, f"{folder.name}'s dataset does not match its manifest"
    return True, f"{folder.name} passed its release checks"


def _move_aside(runner: Runner, step: str, folder: Path) -> None:
    """Rename a stopped attempt's folder to ``<name>.failed-<UTC time>``, with
    a counter when an attempt stopped in the same second was moved already."""

    stamp = f"{folder.name}.failed-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    aside = folder.with_name(stamp)
    counter = 2
    while aside.exists():
        aside = folder.with_name(f"{stamp}-{counter}")
        counter += 1
    folder.rename(aside)
    runner.log(f"[{step}] moved the stopped attempt to {aside}")


def run_local_build(
    runner: Runner,
    number: int,
    *,
    retry: bool,
    review_date: str | None = None,
    logbook_prev_row_digest: str | None = None,
    gate_review_date: str | None = None,
    head: str | None = None,
) -> tuple[bool, str]:
    """Run local-area build ``number`` unless it is done; return its done-check.

    Build 1 records its review date, graph store and Logbook predecessor
    when it starts, so a retry repeats them and build 2 reuses its solve. A
    folder holding a stopped attempt is moved aside only with ``retry``.

    Each attempt chains on the run's last Logbook row: the stopped
    attempt's row, if it wrote one; else the predecessor the last attempt
    of this build was given; else, for build 2, build 1's row. A rerun is
    the same command, so a ``logbook_prev_row_digest`` that any attempt of
    the run was started with changes nothing: an attempt started with it
    may have chained a row on it. A value no attempt was given is the
    operator's choice of the tail (after moving a folder with two rows aside
    by hand), and is used, and joins the values a rerun repeats.

    Build 1 exits 1 when its checks block it, which is an outcome of the
    run; build 2 must pass.
    """

    paths = runner.paths
    step = f"local-build-{number}"
    folder = paths.local_build(number)
    steps = runner.state()["steps"]
    recorded_1 = steps.get("local-build-1", {})
    recorded = steps.get(step, {})
    # Every value the run's attempts were started with: a rerun repeats one.
    given = sorted(
        {
            value
            for record in (recorded_1, steps.get("local-build-2", {}))
            for value in record.get("logbook_prev_row_digests_given", ())
        }
    )
    deliberate = (
        logbook_prev_row_digest is not None and logbook_prev_row_digest not in given
    )
    chosen = logbook_prev_row_digest if deliberate else None
    if deliberate:
        given = sorted({*given, logbook_prev_row_digest})
    if number == 1:
        recorded_date = recorded_1.get("review_date")
        if review_date and recorded_date and review_date != recorded_date:
            raise CutError(
                f"build 1 ran with --review-date {recorded_date}; a retry must "
                "repeat it, so drop --review-date or pass that date."
            )
        review_date = review_date or recorded_date or date.today().isoformat()
        predecessor = chosen or recorded.get("logbook_prev_row_digest")
    else:
        review_date = recorded_1.get("review_date")
        rows_1 = logbook_rows(paths.local_build(1))
        if not review_date or len(rows_1) != 1:
            raise CutError("build 2 needs build 1's review date and Logbook row.")
        predecessor = chosen or recorded.get("logbook_prev_row_digest") or rows_1[0]
    done, detail = local_build_done(paths, number)
    if done:
        runner.log(f"[{step}] done: {detail}")
        return done, detail
    if folder.exists() and any(folder.iterdir()):
        rows = logbook_rows(folder)
        if not retry:
            raise CutError(
                f"{folder} holds a stopped attempt ({detail}); pass "
                "--retry-local-build to move it aside and run it again."
            )
        if len(rows) > 1:
            raise CutError(
                f"{folder} holds {len(rows)} Logbook rows ({', '.join(rows)}): "
                "which one ends the chain is the operator's call, so pass it as "
                "--logbook-prev-row-digest after moving the folder aside."
            )
        if rows:
            predecessor = rows[0]
        _move_aside(runner, step, folder)
    graph_store = Path(recorded_1.get("graph_store") or paths.local_graph_store)
    runner.record(
        step,
        commit=paths.commit,
        checkout_commit=head or paths.commit,
        review_date=review_date,
        graph_store=str(graph_store),
        logbook_prev_row_digest=predecessor,
        logbook_prev_row_digests_given=given,
        gate_review_date=gate_review_date,
    )
    runner.run(
        step,
        local_build_argv(
            paths,
            python=runner.python,
            sources=runner.sources,
            out=folder,
            review_date=review_date,
            graph_store=graph_store,
            logbook_prev_row_digest=predecessor,
            gate_review_date=gate_review_date,
        ),
        accepted_codes=(0, 1) if number == 1 else (0,),
    )
    done, detail = local_build_done(paths, number)
    if not done:
        runner.record(step, status="stopped", detail=detail)
    return done, detail


def signoff_command(paths: CutPaths) -> str:
    """The sign-off drafter's command for build 1, which a person runs."""

    return (
        "uv run --no-sync python tools/draft_uk_dense_signoff.py "
        f"--run-dir {shlex.quote(str(paths.local_build(1)))} "
        "--approved-by <reviewer> --approved-on <YYYY-MM-DD> "
        "--gate-clock <build 2's check date, YYYY-MM-DD> "
        f"--out {shlex.quote(str(paths.local_signoff))}"
    )


def signoff_problems(paths: CutPaths) -> list[str]:
    """Why the checkout doesn't yet hold a sign-off of build 1's failures,
    from the drafter's receipt (empty: build 2 may run)."""

    receipt = _read_json(paths.local_signoff_draft)
    if receipt is None:
        return [f"no draft receipt at {paths.local_signoff_draft}"]
    if receipt.get("signable") is not True:
        return ["the draft receipt says build 1's failures are not signable"]
    drafted_from = receipt.get("build_1")
    drafted_from = drafted_from if isinstance(drafted_from, Mapping) else {}
    report_sha256 = (drafted_from.get("sha256") or {}).get("full_gate_report")
    if report_sha256 != _sha256_or_none(paths.local_build(1) / LOCAL_GATE_REPORT_NAME):
        return ["the draft receipt was drafted from another build 1"]
    return _signoff_drafter().draft_receipt_problems(receipt, repo_root=REPO_ROOT)


def hand_signed_problems(runner: Runner, hand_signed: Sequence[str]) -> list[str]:
    """Why the checkout doesn't yet hold the hand-signed entries for build
    1's hand-signed failures (empty: build 2 may run).

    The drafter's receipt drafts none of them, so its check finds nothing
    to wait for. The input-mass register's SHA-256 is recorded the first
    time the run stops for the sign-off; until the checkout's register
    differs from it, the sign-off PR hasn't signed the entries, and build 2
    would fail the same check.
    """

    drafter = _signoff_drafter()
    if drafter.INPUT_MASS_GATE not in hand_signed:
        return []
    register = Path(drafter.INPUT_MASS_REGISTER)
    digest = _sha256_or_none(register)
    recorded = runner.state()["steps"].get("local-signoff", {})
    if "input_mass_register_sha256" not in recorded:
        runner.record("local-signoff", input_mass_register_sha256=digest)
        recorded = {"input_mass_register_sha256": digest}
    if digest == recorded["input_mass_register_sha256"]:
        return [
            f"{register} is unchanged since build 1 stopped: the sign-off PR "
            f"signs {drafter.INPUT_MASS_GATE}'s entries in it by hand"
        ]
    return []


def run_local_signoff_verify(runner: Runner) -> None:
    """The drafter's check that build 2 stood on the sign-off."""

    paths = runner.paths
    result = paths.local_signoff_verify / "signoff_verify.json"

    def verified() -> bool:
        record = _read_json(result) or {}
        build_2 = (
            record.get("build_2") if isinstance(record.get("build_2"), Mapping) else {}
        )
        return (
            record.get("ok") is True
            and Path(str(build_2.get("run_dir"))).resolve()
            == paths.local_build(2).resolve()
        )

    if verified():
        runner.log("[local-signoff-verify] done: build 2 stood on the sign-off")
        return
    runner.run(
        "local-signoff-verify",
        [
            runner.python,
            str(REPO_ROOT / "tools/draft_uk_dense_signoff.py"),
            "--verify", str(paths.local_build(2)),
            "--build-1", str(paths.local_build(1)),
            "--draft-receipt", str(paths.local_signoff_draft),
            "--out", str(paths.local_signoff_verify),
        ],
    )  # fmt: skip
    if not verified():
        raise CutError(f"the sign-off check finished, but {result} is not ok")


def run_local_candidate_preflight(runner: Runner, final: Path) -> None:
    """The local-area preflight's check of the finished build, which writes
    its ``local_release`` part of the check results."""

    results = final / "local_release.check_results.json"
    recorded = runner.state()["steps"].get("local-candidate-preflight", {})
    if (
        recorded.get("status") == "done"
        and recorded.get("candidate") == str(final)
        and recorded.get("results_sha256") == _sha256_or_none(results)
    ):
        runner.log(f"[local-candidate-preflight] done: {results.name}")
        return
    runner.run(
        "local-candidate-preflight",
        [
            runner.python,
            str(REPO_ROOT / "tools/preflight_uk_local_release_candidate.py"),
            "--candidate-dir", str(final),
        ],
    )  # fmt: skip
    if not results.is_file():
        raise CutError(f"the candidate preflight wrote no {results.name}")
    runner.record(
        "local-candidate-preflight",
        candidate=str(final),
        results_sha256=_sha256_file(results),
    )


def run_local_assembly(runner: Runner, final: Path) -> dict[str, Any]:
    """Assemble the local-area release folder from the final build; return
    the assembler's summary."""

    paths = runner.paths
    summary = _read_json(paths.local_assembly_summary)
    if (
        summary is not None
        and Path(str(summary.get("release_dir"))) == paths.local_release_dir
        and Path(str((summary.get("dataset") or {}).get("path"))).parent == final
        and (paths.local_release_dir / "release_manifest.json").is_file()
    ):
        runner.log(f"[local-assembly] done: {summary.get('build')}")
        return summary
    if paths.local_release_dir.exists():
        raise CutError(
            f"{paths.local_release_dir} holds an assembled folder this run did "
            "not record; move it aside to assemble the release again."
        )
    runner.run(
        "local-assembly",
        [
            runner.python,
            str(REPO_ROOT / "tools/assemble_uk_dense_release_dir.py"),
            "--candidate-dir", str(final),
            "--spine-h5", str(paths.dense_spine_h5),
            "--out-dir", str(paths.local_release_dir.parent),
        ],
    )  # fmt: skip
    summary = _last_json_object((paths.logs / "local-assembly.log").read_text())
    if (
        not summary.get("build")
        or not (paths.local_release_dir / "release_manifest.json").is_file()
    ):
        raise CutError(
            "the assembly finished, but printed no summary of "
            f"{paths.local_release_dir}; see {paths.logs / 'local-assembly.log'}"
        )
    paths.local_assembly_summary.write_text(json.dumps(summary, indent=2))
    return summary


def local_release_folder(paths: CutPaths, final: Path) -> ReleaseFolder:
    """The assembled local-area release folder; the final build's folder is
    its artifact root and holds its part files, then the spine's."""

    return ReleaseFolder(
        release=LOCAL_RELEASE_ID,
        folder=paths.local_release_dir,
        artifact_root=final,
        part_results=(
            *(
                final / f"{LOCAL_CANDIDATE_NAME}.{part}.check_results.json"
                for part in ("calibration", "national", "local", "local_diagnostic")
            ),
            final / "local_release.check_results.json",
            spine_check_results(paths.dense_spine_h5),
        ),
    )


#: Steps only ``all`` records: a run folder holding one is a national run's.
NATIONAL_RUN_STEPS = ("spine", "national")


def local_command(
    args: argparse.Namespace,
    paths: CutPaths,
    sources: Mapping[str, InputSource],
    *,
    runner: Runner | None = None,
    hub_download: Callable[..., str] | None = None,
    write_evidence: Callable[..., Any] = write_uk_cut_reference_evidence,
    head: str | None = None,
) -> int:
    """The UK local-area build from its inputs to upload; each step is
    skipped when done.

    Exit 0: uploaded and current; 5: uploaded, not current; 3: verified and
    staged, not uploaded because its verification report doesn't allow it;
    6: stopped for the sign-off of build 1's failures; 1: a failed preflight,
    a build 1 without its report, or a failure no sign-off can exclude.
    """

    recorded_steps = (_read_json(paths.state) or {}).get("steps") or {}
    national = [step for step in NATIONAL_RUN_STEPS if step in recorded_steps]
    if national:
        raise CutError(
            f"{paths.cut} holds a national run's steps ({', '.join(national)}), "
            "and local records its verify, stage and upload steps under the "
            "same names: use another --label."
        )
    if head is not None and head != paths.commit:
        print(
            f"continuing {paths.cut}: its build 1 ran at {paths.commit[:9]} and "
            "stopped for a sign-off. To start a new build at this commit "
            "instead, use another --label, or move that folder aside."
        )
    print("preflight:")
    if not _print_checks(local_preflight(args, paths)):
        print("Preflight failed; nothing was built.")
        return 1
    runner = runner or Runner(paths=paths, sources=sources)
    reference = run_reference(
        runner,
        release=LOCAL_RELEASE_ID,
        hub_download=hub_download,
        write_evidence=write_evidence,
    )
    run_ladder(runner)
    run_dense_spine(runner, retry=args.retry_spine, min_memory_gib=args.min_memory_gib)
    run_local_env_preflight(runner)
    done, detail = run_local_build(
        runner,
        1,
        retry=args.retry_local_build,
        review_date=args.review_date,
        logbook_prev_row_digest=args.logbook_prev_row_digest,
        head=head,
    )
    if not done:
        print(f"build 1 stopped: {detail}; see {paths.logs / 'local-build-1.log'}")
        return 1
    failing = failing_release_checks(paths.local_build(1)) or []
    final = paths.local_build(1)
    if failing:
        drafter = _signoff_drafter()
        # The drafter drafts the registers' entries; the sign-off PR signs
        # the hand-signed checks' entries by hand.
        clearable = drafter.SIGNABLE_GATES | set(drafter.HAND_SIGNED_GATES)
        unsignable = [name for name in failing if name not in clearable]
        if unsignable:
            print(
                f"build 1 failed {', '.join(unsignable)}, which no sign-off can "
                "exclude: the solve has to change, and a new run builds again."
            )
            return 1
        hand_signed = [name for name in failing if name in drafter.HAND_SIGNED_GATES]
        runner.record("local-signoff", failing=failing)
        # Build 2 already stood on the sign-off; its own check is recorded.
        build_2_done, _ = local_build_done(paths, 2)
        problems = [] if build_2_done else signoff_problems(paths)
        if not build_2_done:
            problems += hand_signed_problems(runner, hand_signed)
        if problems:
            print(
                f"build 1 failed {', '.join(failing)}, which a sign-off can "
                "exclude. Review the failures, draft the sign-off and merge its "
                "PR with a merge commit; then run local again from a checkout of "
                "the sign-off's head:\n"
                f"  {signoff_command(paths)}"
            )
            for name in hand_signed:
                print(
                    f"  {name}: {drafter.HAND_SIGNED_GATES[name]}, in the "
                    "sign-off PR (the drafter drafts none of them)"
                )
            print(
                "To give this run up instead, use another --label for the next "
                f"build, or move {paths.cut} aside."
            )
            for problem in problems:
                print(f"  not yet: {problem}")
            return SIGNOFF_EXIT_CODE
        receipt = _read_json(paths.local_signoff_draft) or {}
        gate_review_date = args.gate_review_date or str(
            (receipt.get("window") or {}).get("gate_clock")
        )
        done, detail = run_local_build(
            runner,
            2,
            retry=args.retry_local_build,
            logbook_prev_row_digest=args.logbook_prev_row_digest,
            gate_review_date=gate_review_date,
            head=head,
        )
        if not done:
            raise CutError(f"build 2 finished, but {detail}")
        run_local_signoff_verify(runner)
        final = paths.local_build(2)
    run_local_candidate_preflight(runner, final)
    summary = run_local_assembly(runner, final)
    build = str(summary["build"])
    withdrawn = uk_cut_reference_withdrawal(reference, hub_download=hub_download)
    if withdrawn:
        raise CutError(
            f"{withdrawn}; the build's input-mass and surface checks read it, "
            "so the build is not verified or uploaded."
        )
    target = local_release_folder(paths, final)
    report = run_release_verify(
        runner, target, build, checks=args.checks, hub_download=hub_download
    )
    if args.no_staging:
        runner.log("[stage] skipped: --no-staging")
        staged = "not staged (--no-staging)"
    else:
        staged = f"staged as {run_release_stage(runner, target)}"
    allowed, reason = upload_allowed(report)
    if not allowed:
        print(
            f"\nbuild {build} verified ({report.get('verdict')}) and {staged}; "
            f"not uploaded: its verification report says {reason}"
        )
        return NOT_UPLOADED_EXIT_CODE
    outcome = run_release_upload(
        runner,
        target,
        build,
        hub_download=hub_download,
        require_collector_record=args.require_collector_record,
    )
    if outcome.get("collector_record_accepted") is False:
        print(f"\nbuild {build} verified, {staged}, uploaded and made current")
        raise CutError(release_unaccepted_record_text(target.release, build))
    if not outcome["made_current"]:
        print(
            f"\nbuild {build} verified ({report.get('verdict')}), {staged} and "
            f"uploaded, not made current: see {paths.logs / 'upload.log'}"
        )
        return NOT_CURRENT_EXIT_CODE
    print(f"\nbuild {build} verified, {staged}, uploaded and made current")
    return 0


# --------------------------------------------------------------------------- #
# Command line                                                                  #
# --------------------------------------------------------------------------- #


def _parse(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_uk_cut.py", description=__doc__.split("\n\n")[0]
    )
    parser.add_argument(
        "command",
        choices=(
            "status",
            "fetch",
            "preflight",
            "all",
            "inputs",
            "dense-spine",
            "local",
        ),
        help=(
            "status: where each step stands; fetch: install and verify every "
            "input; preflight: every check, nothing built; all: fetch, "
            "preflight, then each step not already done; inputs: print the "
            "resolved input pins; dense-spine: fetch the spine's inputs, "
            "check, then build only the dense line's spine (microcosm#931); "
            "local: the UK local-area build from its inputs to upload, "
            "stopping once for a sign-off when build 1 needs one"
        ),
    )
    parser.add_argument("--label", help="names the cut's directory, e.g. sat24")
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument(
        "--min-free-gb",
        type=float,
        help=(
            f"the free-disk floor (default 60, or {DENSE_SPINE_MIN_FREE_GB:.0f} "
            "for dense-spine and local)"
        ),
    )
    parser.add_argument(
        "--min-memory-gib",
        type=_memory_floor_gib,
        default=DENSE_SPINE_MIN_MEMORY_GIB,
        help=(
            "the memory floor in GiB, which only dense-spine and local check "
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
            "pin any listed national build as the reference instead of the "
            "current one, whether or not the release has a current build; "
            "checked like the current build, refused if withdrawn, and "
            "recorded as pinned"
        ),
    )
    parser.add_argument(
        "--logbook-prev-row-digest",
        help=(
            "the national build's Logbook predecessor (default: a new chain); "
            "the certification always chains on the build's own row. With "
            "local, build 1's predecessor when another dense attempt was "
            "recorded since (default: a new chain); every later attempt chains "
            "on the run's last row, so a rerun that repeats a value any attempt "
            "of the run was given changes nothing, and a new value names the "
            "last row after a folder with two rows was moved aside by hand"
        ),
    )
    parser.add_argument(
        "--review-date",
        type=_iso_date,
        help=(
            "local: build 1's --review-date (default: today, recorded so a "
            "retry and build 2 repeat it)"
        ),
    )
    parser.add_argument(
        "--gate-review-date",
        type=_iso_date,
        help=(
            "local: build 2's --gate-review-date, the date its checks compare "
            "the registers' approval windows with (default: the one the "
            "sign-off's draft receipt planned)"
        ),
    )
    parser.add_argument(
        "--retry-local-build",
        action="store_true",
        help=(
            "local: move a stopped build 1 or build 2 attempt aside and run it again"
        ),
    )
    parser.add_argument(
        "--spine-telemetry",
        action="store_true",
        help=(
            "upload the spine's staged run files to the staging repository "
            "(default: keep them on this machine)"
        ),
    )
    parser.add_argument(
        "--checks",
        nargs="+",
        action="extend",
        default=[],
        metavar="MODE",
        help=(
            "the checks' modes, as microcosm-verify-release-build takes them: "
            "the build mode is enforce, which UK builds always run; the "
            "promotion mode is enforce (the default), report or skip, e.g. "
            "promotion=skip to upload the build without making it current"
        ),
    )
    parser.add_argument(
        "--no-staging",
        action="store_true",
        help="skip the stage step; the build still uploads when its report allows",
    )
    parser.add_argument(
        "--require-collector-record",
        action="store_true",
        help=(
            "stop (exit 2) when the upload made the build current and the "
            "collector hasn't accepted its releases-record submission; for a "
            "run on Modal, whose event queue file goes with the container"
        ),
    )
    # Refused by name: every run that finishes its build uploads it now.
    parser.add_argument("--publish", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.publish:
        parser.error(
            "--publish is refused: every run that finishes its build verifies, "
            "stages and uploads it, and the upload makes it current when its "
            "verification report allows it; leave the option out, or pass "
            "--checks promotion=skip to upload without making it current."
        )
    if args.checks:
        from microcosm.build.build_verification import parse_check_group_modes

        try:
            modes = parse_check_group_modes(args.checks)
        except ValueError as error:
            parser.error(str(error))
        if modes.build not in (None, "enforce"):
            parser.error(
                f"--checks {' '.join(args.checks)}: UK builds always enforce "
                "their build checks, so the build mode is enforce; only the "
                "promotion mode can be report or skip."
            )
    if (args.reservation_tool is None) != (args.reservation_caller is None):
        parser.error("--reservation-tool and --reservation-caller go together.")
    if args.command == "local":
        refused = [
            option
            for option, given in (
                ("--re-resolve-reference", args.re_resolve_reference),
                ("--reference-build", args.reference_build is not None),
                ("--retry-national", args.retry_national),
                ("--previous-h5", args.previous_h5 is not None),
                ("--spine-telemetry", args.spine_telemetry),
            )
            if given
        ]
        if refused:
            parser.error(
                f"local refuses {', '.join(refused)}: it compares with the "
                "local-area release's current build, resolved once per run "
                "folder, and always verifies, stages and uploads its build."
            )
    else:
        local_only = [
            option
            for option, given in (
                ("--review-date", args.review_date is not None),
                ("--gate-review-date", args.gate_review_date is not None),
                ("--retry-local-build", args.retry_local_build),
            )
            if given
        ]
        if local_only:
            parser.error(f"{', '.join(local_only)} go with local only.")
    if args.min_free_gb is None:
        args.min_free_gb = (
            DENSE_SPINE_MIN_FREE_GB
            if args.command in {"dense-spine", "local"}
            else 60.0
        )
    # Steps run from different working directories (publication from the
    # build folder), so every path must be absolute.
    args.work_dir = args.work_dir.expanduser().resolve()
    if args.reservation_tool is not None:
        args.reservation_tool = args.reservation_tool.expanduser().resolve()
    if args.previous_h5 is not None:
        args.previous_h5 = args.previous_h5.expanduser().resolve()
    return args


def _iso_date(value: str) -> str:
    """A date option: ``YYYY-MM-DD``."""

    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{value!r} is not YYYY-MM-DD") from error


def _cut_paths(args: argparse.Namespace) -> CutPaths:
    if not args.label:
        raise CutError("--label is required for this command.")
    paths = CutPaths(args.work_dir, args.label, _git("rev-parse", "HEAD"))
    recorded_steps = (_read_json(paths.state) or {}).get("steps") or {}
    if args.command == "all" and "local-build-1" in recorded_steps:
        raise CutError(
            f"{paths.cut} holds a local-area run (local), which records its "
            "verify, stage and upload steps under the same names as the "
            "national build: use another --label."
        )
    return paths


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
    built from it, unexpired registers, the host, and physical memory at or
    above a floor (``DENSE_SPINE_MIN_MEMORY_GIB``, above the spine's
    measured peak, unless ``--min-memory-gib`` sets another). It
    reads no reference and publishes nothing. It doesn't look for the
    emitter: the spine build starts it, and refuses to run without it only
    where ``MICROCOSM_TELEMETRY_REQUIRED=1``."""

    checks = git_checks(allow_off_main=args.allow_off_main)
    checks += environment_checks()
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
    run_dense_spine(runner, retry=args.retry_spine, min_memory_gib=args.min_memory_gib)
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
        ("reform-validation", reform_validation_done),
        ("certify", certify_done),
        ("verify", verify_done),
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
        if args.command in {"dense-spine", "local"}:
            # A host under the memory floor stops before it fetches the spine's
            # inputs; the preflight holds the floor again (microcosm#931).
            print("host memory:")
            if not _print_checks([memory_check(args.min_memory_gib)]):
                print("Preflight failed; nothing was fetched or built.")
                return 1
        if args.command in {"fetch", "all", "dense-spine", "local"}:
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
            elif args.command == "local" and only is None:
                # The local-area build reads its recipe's FRS years and the
                # Chronicle artifact.
                only = recipe_input_keys(sources.values(), UK_LOCAL_FRS_YEARS)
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
                print(
                    "Some inputs are not available; see docs/national-build-runbook.md."
                )
                return 1
            if args.command == "fetch":
                return 0
        if args.command == "local":
            if not args.label:
                raise CutError("--label is required for this command.")
            head = _git("rev-parse", "HEAD")
            paths = local_cut_paths(
                args.work_dir,
                args.label,
                head,
                is_ancestor=_is_ancestor,
                retry=args.retry_local_build,
            )
            return local_command(args, paths, sources, head=head)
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
        run_reform_validation(runner)
        summary = run_certify(runner)
        run_stage1(runner, args.previous_h5)
        build = summary["build"]
        outcome = run_release_steps(
            runner,
            build,
            checks=args.checks,
            staging=not args.no_staging,
            require_collector_record=args.require_collector_record,
        )
        write_receipt(runner, {"build": build, **outcome})
        print(f"\n{outcome_text(paths, build, outcome)}; receipt {paths.receipt}")
        if outcome.get("collector_record_accepted") is False:
            raise CutError(unaccepted_record_text(build))
        if outcome["uploaded"]:
            print(next_steps_text(paths, build))
        return 0
    except CutError as error:
        print(f"REFUSED: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

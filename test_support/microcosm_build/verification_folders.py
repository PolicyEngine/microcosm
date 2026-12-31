"""Build folders for the build verification command's tests (3.1 · 1).

A candidate folder of each verified release (the four of the US and the UK,
and Belgium's two), named after its release, with the files the command
reads: both manifests (the build
manifest's ``code`` names the build's commit and the parts its checks ran
in, ``code.check_parts``), the calibration diagnostics the promotion part's
comparison reads, a dataset file, the checksum ledger and, for a national
release, the certification record. Each part the build manifest names gets a
part file of its own, as the build tools write them. A fake Hub serves the
release's current build, so the promotion part's comparison reads a real
pair of stored builds, as ``stored_build_fixtures`` writes them.

A Microcosm checkout with a bare ``origin`` stands in for the verifying
checkout: the build's commit is on ``origin/main`` unless a test says
otherwise.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from microcosm.data.build_folder_manifests import refresh_checksum_ledger
from microcosm.data.registry import spec_for_release
from microcosm.data.releases_record import build_folder
from test_support.microcosm_build.stored_build_fixtures import (
    be_national_diagnostics,
    uk_local_area_rows,
    uk_national_rows,
    us_effective_sample_sizes,
    us_local_area_rows,
    us_national_rows,
    write_be_national_build,
    write_uk_local_area_build,
    write_uk_national_build,
    write_us_local_area_build,
    write_us_national_build,
)
from test_support.microcosm_data.hub_errors import hub_unreachable, missing_on_hub

#: The four US and UK releases the command verifies, by the case names the
#: tests use.
RELEASES: Mapping[str, str] = {
    "us_national": "microcosm-us-2024-national",
    "us_local": "microcosm-us-2024-local",
    "uk_national": "microcosm-uk-2024-25-national",
    "uk_local": "microcosm-uk-2024-25-dense",
}
#: Belgium's two releases, one per population year, which the dataset
#: registry has no entry for.
BE_RELEASES: Mapping[str, str] = {
    "be_2025": "microcosm-be-2025-national",
    "be_2026": "microcosm-be-2026-national",
}

#: The parts each release's build manifest names in ``code.check_parts``
#: (2.1 · 6's contract list).
CHECK_PARTS: Mapping[str, tuple[str, ...]] = {
    "microcosm-us-2024-national": ("national", "national_release"),
    "microcosm-us-2024-local": ("local",),
    "microcosm-uk-2024-25-national": (
        "calibration",
        "national_feed",
        "national",
        "national_release",
    ),
    "microcosm-uk-2024-25-dense": (
        "calibration",
        "national",
        "local",
        "local_diagnostic",
        "local_release",
    ),
    **{release: ("build", "national_release") for release in BE_RELEASES.values()},
}

#: Each release's writer of a stored build, and the rows it stores (the whole
#: diagnostics document, for BE).
_STORED: Mapping[str, tuple[Callable[..., Path], Callable[..., list]]] = {
    "microcosm-us-2024-national": (write_us_national_build, us_national_rows),
    "microcosm-us-2024-local": (write_us_local_area_build, us_local_area_rows),
    "microcosm-uk-2024-25-national": (write_uk_national_build, uk_national_rows),
    "microcosm-uk-2024-25-dense": (write_uk_local_area_build, uk_local_area_rows),
    **{
        release: (
            partial(write_be_national_build, release=release),
            be_national_diagnostics,
        )
        for release in BE_RELEASES.values()
    },
}

#: The relative error of the current build's rows, and of a candidate's that
#: passes the comparison (lower) or fails it (more than 2% higher).
CURRENT_ERROR = 0.04
PASSING_ERROR = 0.02
FAILING_ERROR = 0.08

CANDIDATE_BUILD = "candidate-20261224T000000Z"
CURRENT_BUILD = "current-20261201T000000Z"
CHECKS_FILE_PATH = "packages/microcosm-build/src/microcosm/build/{country}/checks.json"
_LOCAL_RELEASES = frozenset({"microcosm-us-2024-local", "microcosm-uk-2024-25-dense"})
_NATIONAL_RELEASES = frozenset(
    {"microcosm-us-2024-national", "microcosm-uk-2024-25-national"}
)
_MODEL_PACKAGES = {
    "us": ("policyengine-us", "2.145.3"),
    "uk": ("policyengine-uk", "2.60.0"),
}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run_git(checkout: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", str(checkout), *arguments],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


@dataclass
class VerifyingCheckout:
    """A git checkout with a bare ``origin``, standing in for Microcosm's.

    ``on_main`` is a commit pushed to ``origin/main``; ``off_main`` is a
    commit on a branch that was never pushed.
    """

    path: Path
    origin: Path
    on_main: str
    off_main: str
    head: str


def verifying_checkout(root: Path) -> VerifyingCheckout:
    """A checkout whose ``origin`` is a bare repository on disk."""

    origin = root / "origin.git"
    checkout = root / "checkout"
    subprocess.run(
        ["git", "init", "--quiet", "--bare", "--initial-branch=main", str(origin)],
        check=True,
    )
    subprocess.run(
        ["git", "clone", "--quiet", str(origin), str(checkout)],
        check=True,
        capture_output=True,
    )
    for key, value in (
        ("user.name", "Verification test"),
        ("user.email", "verification@example.invalid"),
        ("commit.gpgsign", "false"),
    ):
        run_git(checkout, "config", key, value)
    run_git(checkout, "checkout", "--quiet", "-b", "main")
    (checkout / "file.txt").write_text("built\n")
    run_git(checkout, "add", "file.txt")
    run_git(checkout, "commit", "--quiet", "-m", "the build's commit")
    on_main = run_git(checkout, "rev-parse", "HEAD")
    run_git(checkout, "push", "--quiet", "origin", "main")
    run_git(checkout, "checkout", "--quiet", "-b", "unpushed")
    (checkout / "file.txt").write_text("never pushed\n")
    run_git(checkout, "commit", "--quiet", "-am", "a commit never pushed")
    off_main = run_git(checkout, "rev-parse", "HEAD")
    run_git(checkout, "checkout", "--quiet", "main")
    return VerifyingCheckout(
        path=checkout,
        origin=origin,
        on_main=on_main,
        off_main=off_main,
        head=run_git(checkout, "rev-parse", "HEAD"),
    )


def _country(release: str) -> str:
    if release in BE_RELEASES.values():
        return "be"
    return spec_for_release(release).country


def release_repository(release: str) -> str:
    """The Hugging Face repository ``release`` is published in: the registry's
    for a US or UK release, the release contract's for a BE one."""

    if release in BE_RELEASES.values():
        from microcosm.build.country_spec import load_country_spec

        return load_country_spec("be").release_contract.artifact_repo
    return spec_for_release(release).hf_repo


def _part_conditions(country: str, part: str) -> dict[str, bool]:
    """Every condition the part's entries apply under, each false."""

    from microcosm.build.country_spec import load_gates_manifest

    gates = load_gates_manifest(country)
    return {
        entry.applies_when.condition: False
        for entry in gates.gates
        if entry.phase.split(".")[0] == part and entry.applies_when is not None
    }


def part_document(
    release: str,
    part: str,
    *,
    mode: str = "enforce",
    release_candidate: bool = True,
    reduced_build: Mapping[str, Any] | None = None,
    blocking: bool = False,
    waived: bool = False,
    policy_sha256: str | None = None,
    conditions: Mapping[str, bool] | None = None,
    country: str | None = None,
) -> dict[str, Any]:
    """One part's ``CheckResultsV1`` file, as a build tool writes it.

    It holds one stage, ``<part>.fixture``, with two entries: one that
    passes, and one that fails and blocks when ``blocking`` is set, or fails
    and is waived when ``waived`` is set. A skipped part holds no stage. ``run.conditions`` holds every
    condition the check file's entries of the part apply under, each false,
    unless ``conditions`` gives them.
    """

    country = country or _country(release)
    prefix = f"{country}_{part}"
    failed = blocking or waived
    outcomes = [
        _outcome(f"{prefix}_fixture_passes", "passed", blocking=False, waived=False),
        _outcome(
            f"{prefix}_fixture_may_fail",
            "failed" if failed else "passed",
            blocking=blocking,
            waived=waived,
        ),
    ]
    return {
        "schema_version": 1,
        "kind": "microcosm_check_results",
        "country": country,
        "parts": [
            {
                "part": part,
                "checks_file": {
                    "path": CHECKS_FILE_PATH.format(country=country),
                    "sha256": "c" * 64,
                    "version": 1,
                },
                "run": {
                    "release_candidate": release_candidate,
                    "reduced_build": None
                    if reduced_build is None
                    else dict(reduced_build),
                    "synthetic_smoke": False,
                    "mode": mode,
                    "conditions": dict(
                        _part_conditions(country, part)
                        if conditions is None
                        else conditions
                    ),
                    "waivers": (
                        {f"{prefix}_fixture_may_fail": ["--waive-fixture"]}
                        if waived
                        else {}
                    ),
                    "policy_sha256": policy_sha256 or _sha256(part.encode()),
                },
                "finished": True,
                "stopped_at": f"{part}.fixture"
                if blocking and mode == "enforce"
                else None,
                "stages": []
                if mode == "skip"
                else [
                    {
                        "stage": f"{part}.fixture",
                        "status": "failed" if blocking else "passed",
                        "decided_at": None,
                        "outcomes": outcomes,
                    }
                ],
            }
        ],
    }


def _outcome(
    entry: str, status: str, *, blocking: bool, waived: bool
) -> dict[str, Any]:
    return {
        "entry": entry,
        "check": entry.replace("_fixture", "_check", 1),
        "criticality": "release_blocking",
        "status": status,
        "blocking": blocking,
        "waived": waived,
        "reduced_build_record": None,
        "reason": None,
        "failures": [] if status == "passed" else [f"{entry} failed"],
        "details": {},
        "evidence_sha256": None,
    }


def _loader_manifest_fields(release: str, build: str, dataset: bytes) -> dict[str, Any]:
    """The release manifest's fields the loader reads to select a build. BE's
    names no PolicyEngine package."""

    if release in BE_RELEASES.values():
        key = f"microcosm_be_{release.split('-')[2]}"
        return {
            "schema_version": 1,
            "release": release,
            "build": build,
            "dataset_role": "national_default",
            "default_datasets": {"national": key},
            "dataset": {
                key: {
                    "kind": "microdata",
                    "role": "dataset",
                    "path": f"{key}.h5",
                    "sha256": _sha256(dataset),
                    "repo_id": release_repository(release),
                }
            },
        }
    spec = spec_for_release(release)
    name, version = _MODEL_PACKAGES[spec.country]
    local = release in _LOCAL_RELEASES
    filename = spec.dataset_filenames[-1]
    key = Path(filename).stem
    return {
        "schema_version": 1,
        "release": release,
        "build": build,
        "dataset_role": "non_default_local_area" if local else "national_default",
        "default_datasets": {} if local else {"national": key},
        "built_with_model_package": {"name": name, "version": version},
        "built_with_core_package": {"name": "policyengine-core", "version": "3.36.1"},
        "dataset": {
            key: {
                "kind": "microdata",
                "role": "dataset",
                "path": filename,
                "sha256": _sha256(dataset),
                "repo_id": spec.hf_repo,
            }
        },
    }


def _ledger(folder: Path) -> None:
    names = sorted(
        path.name
        for path in folder.iterdir()
        if path.is_file() and path.name != "sha256sums.txt"
    )
    (folder / "sha256sums.txt").write_text(
        "".join(f"{_sha256((folder / name).read_bytes())}  {name}\n" for name in names)
    )


def _as_release_folder(
    stored: Path,
    destination: Path,
    *,
    release: str,
    build: str,
    commit: str,
    check_parts: Mapping[str, str],
    selection: str | None,
    dataset: bytes,
) -> Path:
    """The stored build's folder, named after its release, with the files a
    published build folder holds."""

    repository = release_repository(release)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(stored), destination)
    fields = _loader_manifest_fields(release, build, dataset)
    dataset_artifacts = fields.pop("dataset")
    for artifact in dataset_artifacts.values():
        (destination / artifact["path"]).write_bytes(dataset)

    manifest_path = destination / "release_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    artifacts = {**dataset_artifacts}
    for key, entry in (manifest.get("artifacts") or {}).items():
        artifacts[key] = {**entry, "role": key, "repo_id": repository}
    if selection is not None:
        record = {
            "schema_version": 1,
            "kind": "microcosm_release_certification",
            "release": release,
            "build": build,
            "comparison": {
                "reference": {
                    "release": release,
                    "build": CURRENT_BUILD,
                    "selection": selection,
                },
                "report": {"filename": "comparison.json", "sha256": "d" * 64},
            },
        }
        record_bytes = json.dumps(record, indent=2).encode()
        (destination / "release_certification.json").write_bytes(record_bytes)
        artifacts["release_certification"] = {
            "kind": "diagnostics",
            "path": "release_certification.json",
            "sha256": _sha256(record_bytes),
            "role": "release_certification",
            "repo_id": repository,
        }
    manifest_path.write_text(
        json.dumps({**manifest, **fields, "artifacts": artifacts}, indent=2) + "\n"
    )

    build_manifest_path = destination / "build_manifest.json"
    build_manifest = json.loads(build_manifest_path.read_text())
    build_manifest["code"] = {
        "repository": "PolicyEngine/microcosm",
        "git_commit": commit,
        "git_dirty": False,
        "check_parts": dict(check_parts),
    }
    build_manifest_path.write_text(json.dumps(build_manifest, indent=2) + "\n")
    _ledger(destination)
    return destination


@dataclass
class BuildFolder:
    """One candidate folder, its part files and the Hub its current build is on."""

    release: str
    release_dir: Path
    artifact_root: Path
    part_files: dict[str, Path]
    hub: FakeHub
    checkout: VerifyingCheckout
    commit: str
    extra_part_files: dict[str, Path] = field(default_factory=dict)

    @property
    def country(self) -> str:
        return _country(self.release)

    def part(self, name: str) -> dict[str, Any]:
        """The part object of ``name``'s file."""

        files = {**self.part_files, **self.extra_part_files}
        return json.loads(files[name].read_text())["parts"][0]

    def write_part(self, name: str, document: Mapping[str, Any]) -> Path:
        """Replace (or add) ``name``'s part file, and record its digest in the
        build manifest's ``code.check_parts`` when it is one of the build's."""

        target = self.release_dir.parent / "parts" / f"{name}.check_results.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(document, indent=2) + "\n")
        if name in CHECK_PARTS[self.release]:
            self.part_files[name] = target
            build_manifest_path = self.release_dir / "build_manifest.json"
            build_manifest = json.loads(build_manifest_path.read_text())
            build_manifest["code"]["check_parts"][name] = document["parts"][0]["run"][
                "policy_sha256"
            ]
            build_manifest_path.write_text(json.dumps(build_manifest, indent=2) + "\n")
            _ledger(self.release_dir)
        else:
            self.extra_part_files[name] = target
        return target

    def arguments(self) -> list[str]:
        """The command line that verifies the folder."""

        files = [*self.part_files.values(), *self.extra_part_files.values()]
        return [
            str(self.release_dir),
            "--artifact-root",
            str(self.artifact_root),
            *(argument for path in files for argument in ("--part-results", str(path))),
        ]


class FakeHub:
    """A release repository holding ``releases.json`` and build folders.

    ``download`` has ``hf_hub_download``'s keywords and answers as
    huggingface_hub 1.18 does:

    - A file it doesn't hold raises the Hub's 404; ``fail`` names files whose
      download raises ``error`` instead.
    - ``cached`` holds the copies an earlier read left in the machine's
      default Hugging Face cache. When the Hub can't answer (no network, a
      401 or 403, a server error, offline mode), a download that reads that
      cache (no ``cache_dir``) returns the cached copy without raising.
    - ``unanswered_once`` names files whose first request the Hub doesn't
      answer. ``hf_hub_download`` asks once more when it has no cached copy
      to fall back on, so the second request is answered.
    - With ``force_download``, it neither falls back on a cached copy nor
      asks again, and raises ``ValueError("Force download failed due to the
      above error.")`` from the Hub's error.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.files: dict[tuple[str, str], Path] = {}
        self.downloads: list[str] = []
        self.fail: dict[str, BaseException] = {}
        self.cached: dict[str, Path] = {}
        self.unanswered_once: set[str] = set()
        #: Each request's file and the ``cache_dir`` it read into, in order.
        self.cache_dirs: list[tuple[str, str | None]] = []

    def add(self, repo_id: str, filename: str, path: Path) -> None:
        self.files[(repo_id, filename)] = path

    def remove(self, repo_id: str, filename: str) -> None:
        del self.files[(repo_id, filename)]

    def download(
        self,
        *,
        repo_id: str,
        filename: str,
        repo_type: str = "dataset",
        force_download: bool = False,
        cache_dir: str | Path | None = None,
        **_: Any,
    ) -> str:
        assert repo_type == "dataset"
        self.downloads.append(filename)
        self.cache_dirs.append(
            (filename, None if cache_dir is None else str(cache_dir))
        )
        cached_copy = self.cached.get(filename) if cache_dir is None else None
        unanswered: BaseException | None = None
        if filename in self.fail:
            unanswered = self.fail[filename]
        elif filename in self.unanswered_once:
            self.unanswered_once.discard(filename)
            if force_download or cached_copy is not None:
                unanswered = hub_unreachable(repo_id, filename)
        if unanswered is not None:
            if force_download:
                raise ValueError(
                    "Force download failed due to the above error."
                ) from unanswered
            if cached_copy is not None:
                return str(cached_copy)
            raise unanswered
        path = self.files.get((repo_id, filename))
        if path is None:
            raise missing_on_hub(repo_id, filename)
        return str(path)


def releases_record(release: str, current: str | None) -> dict[str, Any]:
    builds = (
        {}
        if current is None
        else {
            current: {"published_at": "2026-12-01T00:00:00+00:00", "withdrawn": False}
        }
    )
    role = "local_area" if release in _LOCAL_RELEASES else "national"
    return {
        "schema_version": 1,
        "default": None,
        "releases": {release: {"role": role, "current": current, "builds": builds}},
    }


def write_build_folder(
    tmp_path: Path,
    case: str,
    *,
    error: float = PASSING_ERROR,
    current: bool = True,
    selection: str = "current",
    on_main: bool = True,
    parts: Mapping[str, Mapping[str, Any]] | None = None,
    extra_parts: Sequence[str] = (),
    checkout: VerifyingCheckout | None = None,
) -> BuildFolder:
    """A candidate folder of the case's release and everything it is verified with.

    Args:
        tmp_path: Where everything is written.
        case: One of the keys of :data:`RELEASES` or :data:`BE_RELEASES`.
        error: The candidate rows' relative error: below the current build's
            :data:`CURRENT_ERROR` passes the comparison.
        current: Whether the Hub's ``releases.json`` names a current build.
        selection: The certification record's comparison selection
            (national releases only).
        on_main: Whether the build's commit is on ``origin/main``.
        parts: ``part_document`` options by part name.
        extra_parts: Parts from another run (the US ``base`` or ``pool``, the
            UK ``spine``) to write part files for.
        checkout: A checkout to share between folders.
    """

    release = {**RELEASES, **BE_RELEASES}[case]
    repository = release_repository(release)
    checkout = checkout or verifying_checkout(tmp_path / "git")
    commit = checkout.on_main if on_main else checkout.off_main
    write, rows = _STORED[release]
    options = {"local_check_results": False} if case == "us_local" else {}

    documents = {
        part: part_document(release, part, **dict((parts or {}).get(part, {})))
        for part in CHECK_PARTS[release]
    }
    part_dir = tmp_path / "candidate" / "parts"
    part_dir.mkdir(parents=True)
    part_files = {}
    for part, document in documents.items():
        part_files[part] = part_dir / f"{part}.check_results.json"
        part_files[part].write_text(json.dumps(document, indent=2) + "\n")
    extra_files = {}
    for part in extra_parts:
        extra_files[part] = part_dir / f"{part}.check_results.json"
        extra_files[part].write_text(
            json.dumps(part_document(release, part), indent=2) + "\n"
        )

    stored = write(tmp_path / "stored", CANDIDATE_BUILD, rows(error), **options)
    release_dir = _as_release_folder(
        stored,
        tmp_path / "candidate" / release,
        release=release,
        build=CANDIDATE_BUILD,
        commit=commit,
        check_parts={
            part: document["parts"][0]["run"]["policy_sha256"]
            for part, document in documents.items()
        },
        selection=selection if release in _NATIONAL_RELEASES else None,
        dataset=b"the candidate's dataset",
    )
    artifact_root = tmp_path / "artifacts"
    artifact_root.mkdir(exist_ok=True)

    hub = FakeHub(tmp_path / "hub")
    record = tmp_path / "hub" / "releases.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps(releases_record(release, CURRENT_BUILD if current else None))
    )
    hub.add(repository, "releases.json", record)
    if current:
        current_options = (
            {"effective_sample_size": us_effective_sample_sizes()}
            if case == "us_local"
            else {}
        )
        current_stored = write(
            tmp_path / "hub-stored",
            CURRENT_BUILD,
            rows(CURRENT_ERROR),
            **current_options,
        )
        current_dir = _as_release_folder(
            current_stored,
            tmp_path / "hub" / "releases" / release / CURRENT_BUILD,
            release=release,
            build=CURRENT_BUILD,
            commit=checkout.on_main,
            check_parts={},
            selection=None,
            dataset=b"the current build's dataset",
        )
        folder = build_folder(release, CURRENT_BUILD)
        for path in current_dir.iterdir():
            hub.add(repository, f"{folder}/{path.name}", path)
    return BuildFolder(
        release=release,
        release_dir=release_dir,
        artifact_root=artifact_root,
        part_files=part_files,
        hub=hub,
        checkout=checkout,
        commit=commit,
        extra_part_files=extra_files,
    )


def verify_build_folder(
    folder: Path, *, verified_at: str, artifact_root: Path | None = None
) -> None:
    """Verify a build folder another fixture wrote, with the command's own code.

    The folder is any fixture's build of a verified release, whose H5
    may be in ``artifact_root``. Its build manifest gets the ``code`` block
    the command reads (a commit, unless it names one, and the release's
    parts), and a part file is written for each part. The promotion part is
    skipped, so no current build and no history of ``main`` is read; the
    report therefore fails, and is listed in the folder as any other. Run
    again with another ``verified_at`` to verify the build again.
    """

    from microcosm.build.build_verification import verify_release_build

    release = json.loads((folder / "release_manifest.json").read_text())["release"]
    documents = {part: part_document(release, part) for part in CHECK_PARTS[release]}
    build_manifest_path = folder / "build_manifest.json"
    build_manifest = json.loads(build_manifest_path.read_text())
    code = {"git_commit": "a" * 40, **(build_manifest.get("code") or {})}
    code["check_parts"] = {
        part: document["parts"][0]["run"]["policy_sha256"]
        for part, document in documents.items()
    }
    build_manifest_path.write_text(
        json.dumps({**build_manifest, "code": code}, indent=2) + "\n"
    )
    refresh_checksum_ledger(folder, {build_manifest_path.name})
    with tempfile.TemporaryDirectory(prefix="part-results-") as scratch:
        part_files = []
        for part, document in documents.items():
            part_files.append(Path(scratch) / f"{part}.check_results.json")
            part_files[-1].write_text(json.dumps(document, indent=2) + "\n")
        verify_release_build(
            folder,
            artifact_root=artifact_root,
            part_results=part_files,
            checks=["promotion=skip"],
            checkout=Path(__file__).resolve().parents[2],
            now=datetime.fromisoformat(verified_at),
        )

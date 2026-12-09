"""The current build a UK cut is checked against (microcosm#1095).

A cut compares its candidate with the current build of its own release line,
as the Hub's ``releases.json`` names it when the cut fetches its inputs: the
national line with the national, the dense line with the dense. Comparing
the dense file with the national would mix the lines' differences (clones,
local targets, area columns) into checks meant to catch change between cuts.

The reference is resolved once per cut. The fetch writes its record, and
every later step reads that record and re-checks the file's SHA-256 against
it; none re-resolves, so a promotion while a cut runs cannot split its
reference. Each check that uses the reference names it in its own output.

The fetch reads a build's record by its fields: a national build's
``verification_report.json`` must show every check group verified in
``enforce`` mode, for this release and this file's SHA-256 (a build
certified before the report existed carries ``release_certification.json``,
which must be shippable, certify this release and name this file's
SHA-256), and a dense build's ``gate_summary.json`` must report every gate
passed. Signature fields, which builds published before
the certification dropped them still carry, are not read. The publication
that made the build current ran the release contract over the whole
directory. ``releases.json`` itself never names a withdrawn build as
current.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from microcosm.build.uk_runtime.release_identity import (
    UK_DENSE_RELEASE_ID,
    UK_NATIONAL_RELEASE_ID,
)
from microcosm.data.release_certification import RELEASE_CERTIFICATION_KIND
from microcosm.data.verification_report import (
    VERIFICATION_REPORT_KIND,
    verified_for_release,
)

__all__ = [
    "UK_CUT_REFERENCE_KIND",
    "UK_CUT_REFERENCE_RELEASES",
    "UK_CUT_REFERENCE_SCHEMA_VERSION",
    "UKCutReference",
    "UK_CUT_REFERENCE_INPUT_MASS_NAME",
    "UK_CUT_REFERENCE_RECORD_NAME",
    "UK_CUT_REFERENCE_EVIDENCE_NAME",
    "UK_CUT_REFERENCE_SURFACE_NAME",
    "UK_NATIONAL_SINCE_BASELINE_ORIGIN",
    "check_uk_cut_reference",
    "fetch_uk_cut_reference",
    "keep_uk_cut_reference_evidence",
    "read_uk_cut_reference",
    "resolve_uk_cut_reference",
    "uk_cut_reference_chain",
    "uk_cut_reference_evidence_done",
    "uk_cut_reference_withdrawal",
    "uk_input_mass_reference_payload",
    "verify_uk_cut_reference_file",
    "write_uk_cut_reference",
    "write_uk_cut_reference_evidence",
]

UK_CUT_REFERENCE_KIND = "uk_cut_reference"
UK_CUT_REFERENCE_SCHEMA_VERSION = 1
#: The record's file name beside the reference's dataset in a cut.
UK_CUT_REFERENCE_RECORD_NAME = "reference.json"
#: The reference's input-mass totals and carriers, written beside it: the
#: input-mass gate's reference (licensed-data aggregates, never committed).
UK_CUT_REFERENCE_INPUT_MASS_NAME = "input_mass_reference.json"
#: The reference's column surface (names and flags): the export-surface and
#: input-coverage gates' reference (:mod:`.reference_surface`).
UK_CUT_REFERENCE_SURFACE_NAME = "reference_surface.json"
#: The reference's own certification evidence, kept beside it: a national
#: build's certification carries its change since the baseline, which the
#: cut continues (the review of microcosm#1574).
UK_CUT_REFERENCE_EVIDENCE_NAME = "reference_evidence.json"
#: Where the national line's record of change since the baseline starts: its
#: current build when the record began, whose certification predates it. A
#: chain that starts at any other build has restarted, which the
#: certification records as ``restarted_from`` (round 2 of the review of
#: microcosm#1574). A new FRS year moves it, as it moves the release ids.
UK_NATIONAL_SINCE_BASELINE_ORIGIN = (
    f"{UK_NATIONAL_RELEASE_ID}@uk-frs-calibration-attempt-20261107T020434Z-eeb6093e"
)

#: Each line's registry variant and the build evidence its fetch reads, by
#: the key the build's release manifest lists it under.
UK_CUT_REFERENCE_RELEASES: Mapping[str, tuple[str, str]] = {
    UK_NATIONAL_RELEASE_ID: ("compact", "verification_report"),
    UK_DENSE_RELEASE_ID: ("dense", "gate_summary"),
}
#: The key a build published before its line's evidence key existed lists
#: that evidence under instead: a national build certified before the
#: verification report (tracker task 7b · 10).
_OLDER_EVIDENCE_KEYS: Mapping[str, tuple[str, ...]] = {
    "verification_report": ("release_certification",),
}
_NATIONAL_RECORD_KEYS = frozenset({"verification_report", "release_certification"})
_REGISTRY_YEAR = 2025

_HubDownload = Callable[..., str]

_RECORD_KEYS = frozenset(
    {
        "kind",
        "schema_version",
        "release",
        "build",
        "repo_id",
        "path_in_repo",
        "filename",
        "sha256",
        "size_bytes",
        "built_with_model_package",
        "built_with_core_package",
        "evidence",
        "resolved_at",
        "selection",
    }
)
#: How the cut chose its reference: its release's current build, or any
#: listed build the operator pinned (``--reference-build``, added in the
#: review of microcosm#1574), whether or not the release has a current build.
UK_CUT_REFERENCE_SELECTIONS = frozenset({"current", "pinned"})


@dataclass(frozen=True)
class UKCutReference:
    """One build of a UK release line, resolved for a cut to compare with."""

    release: str
    build: str
    repo_id: str
    path_in_repo: str
    filename: str
    sha256: str
    size_bytes: int
    built_with_model_package: Mapping[str, str]
    built_with_core_package: Mapping[str, str]
    evidence: Mapping[str, str]
    resolved_at: str
    selection: str = "current"

    @property
    def label(self) -> str:
        """``<release>@<build>``, the name every check that uses it records."""

        return f"{self.release}@{self.build}"

    def to_record(self) -> dict[str, Any]:
        return {
            "kind": UK_CUT_REFERENCE_KIND,
            "schema_version": UK_CUT_REFERENCE_SCHEMA_VERSION,
            "release": self.release,
            "build": self.build,
            "repo_id": self.repo_id,
            "path_in_repo": self.path_in_repo,
            "filename": self.filename,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "built_with_model_package": dict(self.built_with_model_package),
            "built_with_core_package": dict(self.built_with_core_package),
            "evidence": dict(self.evidence),
            "resolved_at": self.resolved_at,
            "selection": self.selection,
        }

    @classmethod
    def from_record(cls, payload: object) -> UKCutReference:
        if not isinstance(payload, Mapping) or set(payload) != _RECORD_KEYS:
            raise ValueError(
                "A UK cut reference record must have exactly the keys "
                f"{sorted(_RECORD_KEYS)}."
            )
        if payload["kind"] != UK_CUT_REFERENCE_KIND:
            raise ValueError(
                f"A UK cut reference record has kind {UK_CUT_REFERENCE_KIND!r}, "
                f"not {payload['kind']!r}."
            )
        if payload["schema_version"] != UK_CUT_REFERENCE_SCHEMA_VERSION:
            raise ValueError(
                "A UK cut reference record has schema_version "
                f"{UK_CUT_REFERENCE_SCHEMA_VERSION}, not "
                f"{payload['schema_version']!r}."
            )
        if payload["release"] not in UK_CUT_REFERENCE_RELEASES:
            raise ValueError(
                f"A UK cut reference names release {payload['release']!r}; a "
                f"cut compares with one of {sorted(UK_CUT_REFERENCE_RELEASES)}."
            )
        for key in ("build", "repo_id", "path_in_repo", "filename", "resolved_at"):
            if not isinstance(payload[key], str) or not payload[key]:
                raise ValueError(f"A UK cut reference record has no {key}.")
        sha256 = payload["sha256"]
        if not _is_sha256(sha256):
            raise ValueError("A UK cut reference record has no valid sha256.")
        size = payload["size_bytes"]
        if type(size) is not int or size <= 0:
            raise ValueError("A UK cut reference record has no positive size_bytes.")
        for key in ("built_with_model_package", "built_with_core_package"):
            package = payload[key]
            if (
                not isinstance(package, Mapping)
                or set(package) != {"name", "version"}
                or not all(
                    isinstance(value, str) and value for value in package.values()
                )
            ):
                raise ValueError(
                    f"A UK cut reference record's {key} must name a package and "
                    "its version."
                )
        evidence = payload["evidence"]
        if (
            not isinstance(evidence, Mapping)
            or set(evidence) != {"key", "filename", "sha256"}
            or not _is_sha256(evidence["sha256"])
        ):
            raise ValueError(
                "A UK cut reference record's evidence must name the build file "
                "its fetch read, with its sha256."
            )
        if payload["selection"] not in UK_CUT_REFERENCE_SELECTIONS:
            raise ValueError(
                "A UK cut reference record's selection is one of "
                f"{sorted(UK_CUT_REFERENCE_SELECTIONS)}, not {payload['selection']!r}."
            )
        return cls(
            release=payload["release"],
            build=payload["build"],
            repo_id=payload["repo_id"],
            path_in_repo=payload["path_in_repo"],
            filename=payload["filename"],
            sha256=sha256,
            size_bytes=size,
            built_with_model_package=dict(payload["built_with_model_package"]),
            built_with_core_package=dict(payload["built_with_core_package"]),
            evidence=dict(evidence),
            resolved_at=payload["resolved_at"],
            selection=payload["selection"],
        )


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _line(release: str) -> tuple[str, str]:
    try:
        return UK_CUT_REFERENCE_RELEASES[release]
    except KeyError:
        raise ValueError(
            f"A UK cut compares with the current build of {release!r} only if "
            f"it is one of {sorted(UK_CUT_REFERENCE_RELEASES)}."
        ) from None


def _check_national_certification(
    payload: object,
    *,
    release: str,
    build: str,
    dataset_sha256: str,
    filename: str = "release_certification.json",
) -> None:
    """A UK build is compared only with a national build verified, or
    certified, for its dataset.

    The build carries the verification report (tracker task 7b · 10) or, if
    it was certified before that report existed, the shared certification
    record (tracker task 7b · 6) or a UK certification. ``filename`` names
    the file in messages.
    """

    where = f"{filename} of {release}@{build}"
    if not isinstance(payload, Mapping):
        raise ValueError(f"The {where} is not a JSON object.")
    if payload.get("kind") == VERIFICATION_REPORT_KIND:
        if payload.get("country") != "uk":
            raise ValueError(
                f"The {where} verifies a build of another country "
                f"({payload.get('country')!r})."
            )
        if payload.get("release") != release:
            raise ValueError(f"The {where} verifies another release.")
        if not verified_for_release(payload):
            raise ValueError(
                f"The current build {release}@{build} is not verified for "
                "release; a UK build is compared only with a build whose every "
                "check group passed in enforce mode."
            )
        dataset = payload.get("dataset")
        if not isinstance(dataset, Mapping) or dataset.get("sha256") != dataset_sha256:
            raise ValueError(
                f"The {where} verifies another file than the build's dataset."
            )
        return
    if payload.get("kind") == RELEASE_CERTIFICATION_KIND:
        if payload.get("country") != "uk":
            raise ValueError(
                f"The {where} certifies a build of another country "
                f"({payload.get('country')!r})."
            )
        if payload.get("release") != release:
            raise ValueError(f"The {where} certifies another release.")
        if payload.get("certified") is not True:
            raise ValueError(
                f"The current build {release}@{build} is not certified shippable; "
                "a UK build is compared only with a certified build."
            )
        dataset = payload.get("dataset")
        if not isinstance(dataset, Mapping) or dataset.get("sha256") != dataset_sha256:
            raise ValueError(
                f"The {where} certifies another file than the build's dataset."
            )
        return
    _check_old_format_national_certification(
        payload,
        where=where,
        release=release,
        build=build,
        dataset_sha256=dataset_sha256,
    )


def _check_old_format_national_certification(
    payload: Mapping, *, where: str, release: str, build: str, dataset_sha256: str
) -> None:
    """A UK certification made before the shared record, read as before it.

    Remove this once no national build certified before tracker task 7b · 6
    remains (Anthony decides when).
    """

    if payload.get("kind") != "uk_release_certification":
        raise ValueError(f"The {where} is not a UK release certification.")
    if payload.get("release_id") != release:
        raise ValueError(f"The {where} certifies another release.")
    if payload.get("shippable") is not True:
        raise ValueError(
            f"The current build {release}@{build} is not certified shippable; a "
            "cut compares only with a certified build."
        )
    candidate = payload.get("candidate")
    if not isinstance(candidate, Mapping) or candidate.get("sha256") != dataset_sha256:
        raise ValueError(
            f"The {where} certifies another file than the build's dataset."
        )


def _check_dense_gate_summary(payload: object, *, release: str, build: str) -> None:
    where = f"gate_summary.json of {release}@{build}"
    if not isinstance(payload, Mapping):
        raise ValueError(f"The {where} is not a JSON object.")
    gates = payload.get("gates")
    if not isinstance(gates, Mapping) or not gates:
        raise ValueError(f"The {where} reports no gates.")
    failing = sorted(
        name
        for name, gate in gates.items()
        if not isinstance(gate, Mapping)
        or gate.get("passed") is not True
        or gate.get("status") != "passed"
    )
    if failing:
        raise ValueError(
            f"The current build {release}@{build} did not pass "
            f"{', '.join(failing)}; a cut compares only with a certified build."
        )


def _checked_evidence(
    certified: Any,
    *,
    release: str,
    evidence_key: str,
    hub_download: _HubDownload | None,
) -> dict[str, str]:
    from microcosm.data.loader import download_first_build_file

    evidence_key, path = download_first_build_file(
        certified,
        (evidence_key, *_OLDER_EVIDENCE_KEYS.get(evidence_key, ())),
        hub_download=hub_download,
    )
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Could not read {path.name} of {release}@{certified.build}: {exc}."
        ) from exc
    if evidence_key in _NATIONAL_RECORD_KEYS:
        _check_national_certification(
            payload,
            release=release,
            build=certified.build,
            dataset_sha256=certified.artifact_sha256,
            filename=path.name,
        )
    else:
        _check_dense_gate_summary(payload, release=release, build=certified.build)
    return {"key": evidence_key, "filename": path.name, "sha256": _sha256(path)}


def uk_cut_reference_withdrawal(
    reference: UKCutReference, *, hub_download: _HubDownload | None = None
) -> str | None:
    """Why the cut's recorded reference no longer stands, read-only, or None.

    A build is usually withdrawn because something is wrong with it, so a cut
    that resolved it earlier must not certify against it afterwards (the
    review of microcosm#1574). Reads the release record only and never moves
    the cut to another build: that stays the operator's
    ``--re-resolve-reference``.
    """

    reason = _withdrawal_reason(
        reference.repo_id, reference.release, reference.build, hub_download
    )
    if reason is not None and reason.endswith("has been withdrawn"):
        return f"{reason} since the cut resolved it"
    return reason


def _withdrawal_reason(
    repo_id: str, release: str, build: str, hub_download: _HubDownload | None
) -> str | None:
    from microcosm.data.releases_record import (
        RELEASES_RECORD_PATH,
        parse_releases_record,
    )

    if hub_download is None:
        from huggingface_hub import hf_hub_download as hub_download
    path = hub_download(
        repo_id=repo_id, filename=RELEASES_RECORD_PATH, repo_type="dataset"
    )
    record = parse_releases_record(Path(path).read_bytes())
    entry = record.releases.get(release)
    if entry is None:
        return f"{RELEASES_RECORD_PATH} no longer lists {release}"
    listed = entry.builds.get(build)
    if listed is None:
        return f"{RELEASES_RECORD_PATH} does not list {release}@{build}"
    if listed.withdrawn:
        return f"{release}@{build} has been withdrawn"
    return None


def check_uk_cut_reference(
    release: str,
    *,
    build: str | None = None,
    hub_download: _HubDownload | None = None,
) -> dict[str, str]:
    """Which build a cut of ``release`` would compare with now, read-only.

    Reads the release record, the build's manifest and its certification
    evidence, with every check the fetch makes, but downloads no dataset.
    ``build`` pins a listed build, as :func:`resolve_uk_cut_reference` does.
    """

    import warnings

    from microcosm.data.loader import resolve_certified

    variant, evidence_key = _line(release)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        certified = resolve_certified(
            "uk",
            _REGISTRY_YEAR,
            variant=variant,
            build=build,
            hub_download=hub_download,
        )
    _require_build_folder(certified, release=release)
    evidence = _checked_evidence(
        certified, release=release, evidence_key=evidence_key, hub_download=hub_download
    )
    if build is not None:
        withdrawn = _withdrawal_reason(
            certified.artifact_repo_id, release, certified.build, hub_download
        )
        if withdrawn:
            raise ValueError(f"{withdrawn}; a cut never compares with a build that is.")
    return {
        "release": release,
        "build": certified.build,
        "selection": "current" if build is None else "pinned",
        "path_in_repo": certified.artifact_path,
        "sha256": certified.artifact_sha256,
        "built_with_model_package": (
            f"{certified.model.name} {certified.model.built_version}"
        ),
        "evidence": evidence["filename"],
    }


def _require_build_folder(certified: Any, *, release: str) -> None:
    if certified.release_id != release or certified.build is None:
        raise ValueError(
            f"{release} is not recorded in the Hub's releases.json, so it has no "
            "current build for a cut to compare with."
        )


def resolve_uk_cut_reference(
    release: str,
    *,
    build: str | None = None,
    hub_download: _HubDownload | None = None,
    now: Callable[[], datetime] | None = None,
) -> tuple[Path, UKCutReference]:
    """Download and check the current build of ``release`` for a cut.

    Returns the verified dataset's local path and the record a cut keeps.
    Refuses a release the Hub does not record in ``releases.json`` and a
    build whose certification evidence does not pass. ``build`` pins any
    listed build instead of the current one, whether or not the release has
    a current build (added in the review of microcosm#1574); a pinned build
    is checked like the current one, refused if withdrawn, and recorded as
    pinned.
    """

    import warnings

    from microcosm.data.loader import download_certified

    variant, evidence_key = _line(release)
    with warnings.catch_warnings():
        # The loader warns on a withdrawn pin; a cut refuses one below.
        warnings.simplefilter("ignore", UserWarning)
        path, certified = download_certified(
            "uk",
            _REGISTRY_YEAR,
            variant=variant,
            build=build,
            hub_download=hub_download,
        )
    _require_build_folder(certified, release=release)
    evidence = _checked_evidence(
        certified, release=release, evidence_key=evidence_key, hub_download=hub_download
    )
    resolved_at = (now or (lambda: datetime.now(UTC)))().strftime("%Y-%m-%dT%H:%M:%SZ")
    reference = UKCutReference(
        release=release,
        build=certified.build,
        repo_id=certified.artifact_repo_id,
        path_in_repo=certified.artifact_path,
        filename=Path(certified.artifact_path).name,
        sha256=certified.artifact_sha256,
        size_bytes=path.stat().st_size,
        built_with_model_package={
            "name": certified.model.name,
            "version": certified.model.built_version,
        },
        built_with_core_package={
            "name": certified.core.name,
            "version": certified.core.built_version,
        },
        evidence=evidence,
        resolved_at=resolved_at,
        selection="current" if build is None else "pinned",
    )
    if build is not None:
        withdrawn = _withdrawal_reason(
            reference.repo_id, release, reference.build, hub_download
        )
        if withdrawn:
            raise ValueError(f"{withdrawn}; a cut never compares with a build that is.")
    return path, reference


def write_uk_cut_reference(path: str | Path, reference: UKCutReference) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(reference.to_record(), indent=2, sort_keys=True))
    return destination


def read_uk_cut_reference(path: str | Path) -> UKCutReference:
    source = Path(path)
    try:
        payload = json.loads(source.read_text())
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Could not read the cut's reference record {source}: {exc}."
        ) from exc
    return UKCutReference.from_record(payload)


def verify_uk_cut_reference_file(reference: UKCutReference, path: str | Path) -> Path:
    """Refuse ``path`` unless it is the file ``reference`` records."""

    source = Path(path)
    if not source.is_file():
        raise ValueError(
            f"The cut's reference {reference.label} is not at {source}; fetch it again."
        )
    size = source.stat().st_size
    if size != reference.size_bytes:
        raise ValueError(
            f"{source} is {size} bytes, but the cut's reference {reference.label} "
            f"is {reference.size_bytes}."
        )
    observed = _sha256(source)
    if observed != reference.sha256:
        raise ValueError(
            f"{source} has sha256 {observed}, but the cut's reference "
            f"{reference.label} has {reference.sha256}."
        )
    return source


def fetch_uk_cut_reference(
    release: str,
    output_dir: str | Path,
    *,
    build: str | None = None,
    hub_download: _HubDownload | None = None,
    now: Callable[[], datetime] | None = None,
) -> UKCutReference:
    """Resolve the current build of ``release`` into ``output_dir``, once.

    Copies the verified dataset there and writes its record beside it
    (:data:`UK_CUT_REFERENCE_RECORD_NAME`). Refuses a directory that already
    holds a record, so a run keeps the reference it started with.
    """

    directory = Path(output_dir)
    record_path = directory / UK_CUT_REFERENCE_RECORD_NAME
    if record_path.exists():
        raise ValueError(
            f"{directory} already holds a reference ({record_path}); a run keeps "
            "the reference it started with. Use a new directory to resolve again."
        )
    source, reference = resolve_uk_cut_reference(
        release, build=build, hub_download=hub_download, now=now
    )
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / reference.filename
    partial = destination.with_name(destination.name + ".partial")
    shutil.copyfile(source, partial)
    try:
        verify_uk_cut_reference_file(reference, partial)
    except ValueError:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(destination)
    keep_uk_cut_reference_evidence(reference, directory, hub_download=hub_download)
    write_uk_cut_reference(record_path, reference)
    return reference


def keep_uk_cut_reference_evidence(
    reference: UKCutReference,
    directory: str | Path,
    *,
    hub_download: _HubDownload | None = None,
) -> Path:
    """Copy the build's certification evidence beside it, checked.

    The fetch keeps it, having read and checked it already; a resumed cut
    whose copy is missing keeps it again before it writes the evidence the
    gates read, since the chain since the baseline continues from it. The
    copy is checked against the record's sha256 before it is kept.
    """

    from pathlib import PurePosixPath

    directory = Path(directory)
    if hub_download is None:
        from huggingface_hub import hf_hub_download as hub_download
    folder = PurePosixPath(reference.path_in_repo).parent
    source = Path(
        hub_download(
            repo_id=reference.repo_id,
            filename=str(folder / reference.evidence["filename"]),
            repo_type="dataset",
        )
    )
    if _sha256(source) != reference.evidence["sha256"]:
        raise ValueError(
            f"{reference.evidence['filename']} of {reference.label} no longer has "
            "the sha256 the fetch checked."
        )
    destination = directory / UK_CUT_REFERENCE_EVIDENCE_NAME
    shutil.copyfile(source, destination)
    return destination


def uk_input_mass_reference_payload(
    h5_path: str | Path,
    *,
    label: str,
    filename: str,
    revision: str,
    sha256: str,
    vintage: str = "2024_25",
) -> dict[str, object]:
    """The schema-2 input-mass reference a cut writes from its reference build.

    Totals and carriers come from the build's export frame at its own solved
    weights (:func:`~.weight_year.uk_recorded_solve_year_frame`), so a build
    an earlier policyengine-uk wrote compares on the weights it was solved
    with, as the candidate does.
    """

    # Here, not in weighted_integrity: the target kernels reach that module,
    # and the dataset readers below are no part of any target's value.
    from microcosm.build.uk_runtime.national_frame import uk_published_release_frame
    from microcosm.build.uk_runtime.rowwise_dataset import load_uk_rowwise_dataset
    from microcosm.build.uk_runtime.weight_year import uk_recorded_solve_year_frame
    from microcosm.build.uk_runtime.weighted_integrity import (
        UK_INPUT_MASS_REFERENCE_KIND,
        UK_INPUT_MASS_REFERENCE_SCHEMA_VERSION,
        uk_input_mass_carriers,
        uk_input_mass_totals,
    )

    # The row-wise reader opens both lines' files: the dense line's carries one
    # ``clone_index`` name on every table, which the compact national loader
    # refuses, and a national file carries none.
    frame, _provenance = load_uk_rowwise_dataset(h5_path)
    export = uk_published_release_frame(uk_recorded_solve_year_frame(frame))
    return {
        "schema_version": UK_INPUT_MASS_REFERENCE_SCHEMA_VERSION,
        "kind": UK_INPUT_MASS_REFERENCE_KIND,
        "label": label,
        "identity": {
            "filename": filename,
            "revision": revision,
            "sha256": sha256,
            "vintage": vintage,
        },
        "totals": uk_input_mass_totals(export),
        "carriers": uk_input_mass_carriers(export),
    }


def uk_cut_reference_chain(
    reference: UKCutReference,
    directory: str | Path,
    *,
    totals: Mapping[str, float],
    carriers: Mapping[str, int],
    carried_inputs: frozenset[str] | set[str],
) -> dict[str, Any]:
    """The reference's change since the baseline, for the cut to continue.

    Every check compares a cut with the build before it, so drift can add up
    across cuts (the review of microcosm#1574). A national build's
    certification records its change since a fixed baseline (the shared
    record in its UK part, ``uk.since_baseline``): each column's
    input-mass total as a ratio of the baseline's, the columns that have left
    that chain with why and their last ratio, the inputs the baseline
    carried, and which of them it no longer carries. The cut continues that
    chain, multiplying the ratios its own input-mass gate measures, with no
    baseline dataset loaded. A reference whose certification carries no chain
    (one certified before it, or a dense build, whose published evidence
    carries none of these gates) starts one: the reference is the baseline,
    its ratios one, for the columns at least three source households carry.

    The chain continues from the reference's evidence kept beside it
    (:func:`keep_uk_cut_reference_evidence`), so a missing copy is refused:
    read as a reference with no chain, it would restart the chain without a
    trace (round 2 of the review).
    """

    from microcosm.build.uk_runtime.receipt_counts import UK_DISCLOSURE_FLOOR

    evidence = Path(directory) / UK_CUT_REFERENCE_EVIDENCE_NAME
    if not evidence.is_file():
        raise ValueError(
            f"{evidence} is missing: the change since the baseline continues from "
            f"{reference.label}'s own evidence, so keep it again before writing "
            "the cut's evidence (the reference step of tools/run_uk_cut.py does)."
        )
    chain = _recorded_since_baseline(json.loads(evidence.read_text()))
    if isinstance(chain, Mapping):
        return {
            "baseline": str(chain["baseline"]),
            "input_mass_ratios": {
                str(name): float(value)
                for name, value in chain["input_mass_ratios"].items()
            },
            "input_mass_left": {
                str(name): {
                    "reason": str(entry["reason"]),
                    "last_ratio": float(entry["last_ratio"]),
                    "last_build": str(entry["last_build"]),
                }
                for name, entry in chain["input_mass_left"].items()
            },
            "baseline_inputs": sorted(str(name) for name in chain["baseline_inputs"]),
        }
    return {
        "baseline": reference.label,
        "input_mass_ratios": {
            str(name): 1.0
            for name, total in totals.items()
            if float(total) != 0.0 and int(carriers.get(name, 0)) >= UK_DISCLOSURE_FLOOR
        },
        "input_mass_left": {},
        "baseline_inputs": sorted(str(name) for name in carried_inputs),
    }


def _recorded_since_baseline(certification: object) -> object:
    """The change since the baseline a reference's record records: in the
    UK part (``uk.since_baseline``) of the verification report (tracker task
    7b · 10) or of the shared record (tracker task 7b · 6), or at the top of
    a certification made before that record."""

    if not isinstance(certification, Mapping):
        return None
    if certification.get("kind") in (
        VERIFICATION_REPORT_KIND,
        RELEASE_CERTIFICATION_KIND,
    ):
        uk_part = certification.get("uk")
        return uk_part.get("since_baseline") if isinstance(uk_part, Mapping) else None
    return certification.get("since_baseline")


def write_uk_cut_reference_evidence(
    reference: UKCutReference, h5_path: str | Path, output_dir: str | Path
) -> dict[str, Path]:
    """Write the evidence the gates read from the reference, beside it.

    The input-mass totals and carriers of the build's export frame at its own
    solved weights (:func:`uk_input_mass_reference_payload`),
    which hold licensed-data aggregates and stay with the cut as the
    reference's dataset does, and the build's column surface, names and
    flags only (:func:`~.reference_surface.uk_reference_surface_payload`).
    """

    from microcosm.build.uk_runtime.reference_surface import (
        uk_reference_surface_payload,
    )

    source = verify_uk_cut_reference_file(reference, h5_path)
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = uk_input_mass_reference_payload(
        source,
        label=reference.label,
        filename=reference.filename,
        revision=reference.build,
        sha256=reference.sha256,
    )
    surface = uk_reference_surface_payload(
        source, label=reference.label, sha256=reference.sha256
    )
    chain = uk_cut_reference_chain(
        reference,
        directory,
        totals=payload["totals"],
        carriers=payload["carriers"],
        carried_inputs={*surface["populated_inputs"], *surface["thin_inputs"]},
    )
    payload["since_baseline"] = {
        "baseline": chain["baseline"],
        "ratios": chain["input_mass_ratios"],
        "left": chain["input_mass_left"],
    }
    surface["baseline"] = {
        "label": chain["baseline"],
        "inputs": chain["baseline_inputs"],
    }
    written: dict[str, Path] = {}
    for key, name, content in (
        ("input_mass_reference", UK_CUT_REFERENCE_INPUT_MASS_NAME, payload),
        ("reference_surface", UK_CUT_REFERENCE_SURFACE_NAME, surface),
    ):
        destination = directory / name
        partial = destination.with_name(destination.name + ".partial")
        partial.write_text(json.dumps(content, sort_keys=True, allow_nan=False))
        partial.replace(destination)
        written[key] = destination
    return written


def uk_cut_reference_evidence_done(
    reference: UKCutReference, output_dir: str | Path
) -> tuple[bool, str]:
    """Whether the reference's evidence is beside it and names this build."""

    for name in (UK_CUT_REFERENCE_INPUT_MASS_NAME, UK_CUT_REFERENCE_SURFACE_NAME):
        try:
            payload = json.loads((Path(output_dir) / name).read_text())
        except (OSError, ValueError):
            return False, f"no {name} beside the reference"
        if not isinstance(payload, Mapping):
            return False, f"{name} is not a JSON object"
        identity = payload.get("identity")
        sha256 = (
            identity.get("sha256")
            if isinstance(identity, Mapping)
            else payload.get("sha256")
        )
        if payload.get("label") != reference.label or sha256 != reference.sha256:
            return False, f"{name} names another build"
        block = (
            "since_baseline" if name == UK_CUT_REFERENCE_INPUT_MASS_NAME else "baseline"
        )
        if not isinstance(payload.get(block), Mapping):
            return False, f"{name} records no change since the baseline"
        # Evidence written before the record listed the columns that leave
        # the chain is written again (round 2 of the review).
        if block == "since_baseline" and not isinstance(
            payload[block].get("left"), Mapping
        ):
            return False, f"{name} lists no columns that left the chain"
    return True, f"evidence for {reference.label}"

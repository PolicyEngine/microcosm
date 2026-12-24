"""The build a US certification compares a new build with, and the current
build the export input-mass check compares the export with.

Certification scores the build it certifies and one build of the US national
release on one target registry, compiled from the new build's feed with its
target-period options, with ``tools/score_us_release_head_to_head.py``. Every
compiled target is scored, including any the build's ``--target-surface``
left out of calibration, but not FSA's student loan targets, which only a
``--scf-education-debt`` build compiles, or the ACS S1501 attainment cells,
which only a ``--cps-educational-attainment`` build compiles. The scoring tool
takes one option that removes a target: when the comparison build is from
before the ``meps_esi_premiums`` stage, neither build is scored on BEA's
employer premium total, and the scorecard records it (microcosm#2345). A UK
cut compares its candidate with its release's current build the same way
(:mod:`microcosm.build.uk_runtime.cut_reference`). The comparison build is
the national release's current build when certification starts, as the Hub's
``releases.json`` names it, or a listed build the operator names with
``--reference-build``; a named build is refused if withdrawn, and recorded as
pinned. Both tiers compare with the national release. Offline mode
(``HF_HUB_OFFLINE``) is refused, as the UK reference resolver refuses it: a
cached ``releases.json`` can name a build that is no longer current.

The comparison applies no threshold: it records each build's loss on that
registry for whoever decides whether to make the new build current. Any
failure to download, check or score stops certification before the
manifests are written.

The scorecard is kept beside the build record, outside the release
directory a rerun clears. A rerun reuses it only when it records an SOI
population of ``filers`` and names the same two builds, feed, crosswalk,
target-period options and commit.

The release's export input-mass check compares the export with the same
build (microcosm#2088, the UK design of microcosm#1095): route A resolves it
once per run with ``tools/resolve_us_reference.py``, on the same checks,
less the refusal of the build being certified, which a build does not have
yet.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, get_args

from microcosm.data.contract import US_NATIONAL_RELEASE_ID

__all__ = [
    "US_CERTIFICATION_COMPARISON_DIRECTORY",
    "US_CERTIFICATION_COMPARISON_FILE",
    "US_CERTIFICATION_COMPARISON_STEM",
    "US_COMPARISON_RELEASE_ID",
    "USComparisonBuild",
    "check_us_current_build",
    "checked_crosswalk",
    "checked_feed_facts",
    "comparison_summary",
    "input_mass_comparison",
    "resolve_us_comparison_build",
    "resolve_us_current_build",
    "reusable_scorecard",
    "scorecard_identity",
]

_HubDownload = Callable[..., str]

#: The release every US certification compares with, at either tier.
US_COMPARISON_RELEASE_ID = US_NATIONAL_RELEASE_ID
#: The scorecard's name without its suffix: the scoring tool writes
#: ``<stem>.json`` and ``<stem>.md``.
US_CERTIFICATION_COMPARISON_STEM = "us_certification_comparison"
#: The scorecard certification copies into the release directory; the release
#: manifest declares it, and the certification record's ``comparison`` names it.
US_CERTIFICATION_COMPARISON_FILE = f"{US_CERTIFICATION_COMPARISON_STEM}.json"
#: Where, under the build's ``--out``, the scorecard is kept between runs.
US_CERTIFICATION_COMPARISON_DIRECTORY = "certification_comparison"
#: The registry year of the US national release.
_REGISTRY_YEAR = 2024
#: How certification chose the comparison build: the release's current
#: build, or a listed build named with ``--reference-build``.
ComparisonSelection = Literal["current", "pinned"]
_SELECTIONS = frozenset(get_args(ComparisonSelection))


@dataclass(frozen=True)
class USComparisonBuild:
    """One build of the US national release, downloaded to compare with."""

    release: str
    build: str
    repo_id: str
    path_in_repo: str
    filename: str
    sha256: str
    size_bytes: int
    built_with_model_package: Mapping[str, str]
    built_with_core_package: Mapping[str, str]
    resolved_at: str
    selection: ComparisonSelection = "current"

    def __post_init__(self) -> None:
        if self.selection not in _SELECTIONS:
            raise ValueError(
                f"A comparison build's selection is one of {sorted(_SELECTIONS)}, "
                f"not {self.selection!r}."
            )

    def record(self) -> dict[str, Any]:
        """The build as the certification record's ``comparison.reference``
        records it."""

        return {
            "release": self.release,
            "build": self.build,
            "selection": self.selection,
            "repo_id": self.repo_id,
            "path_in_repo": self.path_in_repo,
            "filename": self.filename,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "built_with_model_package": dict(self.built_with_model_package),
            "built_with_core_package": dict(self.built_with_core_package),
            "resolved_at": self.resolved_at,
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _withdrawal_reason(
    repo_id: str, release: str, build: str, hub_download: _HubDownload | None
) -> str | None:
    """Why ``releases.json`` no longer lists ``release@build`` as usable, or None."""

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


@dataclass(frozen=True)
class _Caller:
    """How a refusal names the step that reads a build of the national line."""

    compares: str
    unset_to: str
    name: str
    pin_option: str


_CERTIFICATION = _Caller(
    compares="Certification compares the build with",
    unset_to="certify",
    name="certification",
    pin_option="--reference-build",
)
_EXPORT_INPUT_MASS = _Caller(
    compares="The export input-mass check compares the export with",
    unset_to="resolve its reference",
    name="the export input-mass check",
    pin_option="--build",
)


def _national_build(
    *,
    build: str | None,
    hub_download: _HubDownload | None,
    caller: _Caller,
    fetch: bool,
) -> tuple[Path | None, Any]:
    """The national release's current build, or ``build``, as the Hub records it.

    With ``fetch`` the dataset is downloaded and SHA-256-verified against the
    release record; without it only the record and the build's manifest are
    read. Refuses offline mode before anything is read, a release the Hub
    does not record, and a named build that is withdrawn.
    """

    from microcosm.build.staging_dataset import hub_offline
    from microcosm.data.loader import download_certified, resolve_certified

    if hub_offline():
        raise RuntimeError(
            f"{caller.compares} a build of "
            f"{US_COMPARISON_RELEASE_ID}, which only the Hub's releases.json can "
            f"name, and HF_HUB_OFFLINE is set; unset it to {caller.unset_to}."
        )

    with warnings.catch_warnings():
        # The loader only warns on a withdrawn pin; it is refused below.
        warnings.simplefilter("ignore", UserWarning)
        try:
            if fetch:
                path, certified = download_certified(
                    "us", _REGISTRY_YEAR, build=build, hub_download=hub_download
                )
            else:
                path = None
                certified = resolve_certified(
                    "us", _REGISTRY_YEAR, build=build, hub_download=hub_download
                )
        except ValueError as error:
            advice = (
                ""
                if build is not None
                else (f" Name a listed build to compare with by {caller.pin_option}.")
            )
            raise RuntimeError(
                f"{caller.compares} a build of "
                f"{US_COMPARISON_RELEASE_ID}, and none could be read: {error}"
                f"{advice}"
            ) from error
    if certified.release_id != US_COMPARISON_RELEASE_ID or certified.build is None:
        raise RuntimeError(
            f"{US_COMPARISON_RELEASE_ID} is not recorded in the Hub's "
            f"releases.json, so it has no build for {caller.name} to compare with."
        )
    if build is not None:
        withdrawn = _withdrawal_reason(
            certified.artifact_repo_id,
            certified.release_id,
            certified.build,
            hub_download,
        )
        if withdrawn:
            raise RuntimeError(
                f"{withdrawn}; {caller.name} never compares with a build that is."
            )
    return path, certified


def _comparison_build(
    path: Path,
    certified: Any,
    *,
    build: str | None,
    now: Callable[[], datetime] | None,
) -> USComparisonBuild:
    resolved_at = (now or (lambda: datetime.now(UTC)))().strftime("%Y-%m-%dT%H:%M:%SZ")
    return USComparisonBuild(
        release=certified.release_id,
        build=certified.build,
        repo_id=certified.artifact_repo_id,
        path_in_repo=certified.artifact_path,
        filename=Path(certified.artifact_path).name,
        sha256=certified.artifact_sha256,
        size_bytes=Path(path).stat().st_size,
        built_with_model_package={
            "name": certified.model.name,
            "version": certified.model.built_version,
        },
        built_with_core_package={
            "name": certified.core.name,
            "version": certified.core.built_version,
        },
        resolved_at=resolved_at,
        selection="current" if build is None else "pinned",
    )


def resolve_us_comparison_build(
    *,
    candidate_build: str,
    candidate_sha256: str,
    build: str | None = None,
    hub_download: _HubDownload | None = None,
    now: Callable[[], datetime] | None = None,
) -> tuple[Path, USComparisonBuild]:
    """Download and check the build a certification compares with.

    The national release's current build, or with ``build`` that listed
    build, SHA-256-verified against the release record. Refuses a release the
    Hub does not record, a named build that is withdrawn, and the build being
    certified itself (the same build ID or the same H5 bytes): a build
    compared with itself shows no change. Refuses offline mode before
    anything is read.
    """

    path, certified = _national_build(
        build=build, hub_download=hub_download, caller=_CERTIFICATION, fetch=True
    )
    if (
        certified.build == candidate_build
        or certified.artifact_sha256 == candidate_sha256
    ):
        raise RuntimeError(
            f"{certified.release_id}@{certified.build} is the build being "
            f"certified ({candidate_build}, H5 SHA-256 {candidate_sha256}); "
            "certification compares it with another build. Name one with "
            "--reference-build."
        )
    assert path is not None
    return path, _comparison_build(path, certified, build=build, now=now)


def resolve_us_current_build(
    *,
    build: str | None = None,
    hub_download: _HubDownload | None = None,
    now: Callable[[], datetime] | None = None,
) -> tuple[Path, USComparisonBuild]:
    """Download and check the build the export input-mass check compares with.

    The national release's current build, or with ``build`` that listed
    build, recorded as pinned, SHA-256-verified against the release record,
    on the checks certification makes (microcosm#2088). Refuses offline mode
    before anything is read: a cached ``releases.json`` can name a build that
    is no longer current.
    """

    path, certified = _national_build(
        build=build, hub_download=hub_download, caller=_EXPORT_INPUT_MASS, fetch=True
    )
    assert path is not None
    return path, _comparison_build(path, certified, build=build, now=now)


def check_us_current_build(
    *,
    build: str | None = None,
    hub_download: _HubDownload | None = None,
) -> dict[str, Any]:
    """Name the build :func:`resolve_us_current_build` would download, without it."""

    _, certified = _national_build(
        build=build, hub_download=hub_download, caller=_EXPORT_INPUT_MASS, fetch=False
    )
    return {
        "release": certified.release_id,
        "build": certified.build,
        "selection": "current" if build is None else "pinned",
        "repo_id": certified.artifact_repo_id,
        "path_in_repo": certified.artifact_path,
        "sha256": certified.artifact_sha256,
    }


def checked_feed_facts(ledger_facts: Path, *, facts_sha256: str) -> Path:
    """The feed's facts file, held to the SHA-256 the build was calibrated with.

    ``ledger_facts`` is the feed as the build takes it: a consumer artifact
    directory (its ``consumer_facts.jsonl``) or a bare facts file.
    """

    path = Path(ledger_facts).expanduser().resolve()
    facts = path / "consumer_facts.jsonl" if path.is_dir() else path
    if not facts.is_file():
        raise RuntimeError(
            f"The feed {path} has no facts file to compile the comparison's "
            "targets from; pass the build's feed with --ledger-facts."
        )
    actual = _sha256(facts)
    if actual != facts_sha256:
        raise RuntimeError(
            f"The feed {facts} hashes to {actual}, not the {facts_sha256} the "
            "build was calibrated with; pass the build's feed with --ledger-facts."
        )
    return facts


def checked_crosswalk(recorded: Mapping[str, Any] | None, *, default: Path) -> Path:
    """The congressional-district crosswalk the build compiled its targets with.

    The path the build recorded, or the packaged ``default`` when that path is
    gone (a build folder moved to another machine), whichever has the
    SHA-256 the build recorded.
    """

    if not recorded:
        raise RuntimeError(
            "The build recorded no congressional-district crosswalk, so the "
            "comparison cannot compile the targets it was calibrated to."
        )
    expected = str(recorded["sha256"])
    for candidate in (Path(str(recorded["path"])), Path(default)):
        if candidate.is_file() and _sha256(candidate) == expected:
            return candidate
    raise RuntimeError(
        f"Neither {recorded['path']} nor the packaged crosswalk {default} has the "
        f"SHA-256 {expected} the build compiled its targets with."
    )


def scorecard_identity(payload: Mapping[str, Any]) -> dict[str, Any]:
    """What a scorecard scored: the two H5s, the registry's inputs, the tax units
    its IRS SOI rows count, and the code."""

    registry = payload["yardstick"]["fiscal_registry"]
    artifacts = payload["artifacts"]
    return {
        "candidate_sha256": artifacts["candidate"]["identity"]["sha256"],
        "incumbent_sha256": artifacts["incumbent"]["identity"]["sha256"],
        "ledger_facts_sha256": registry["ledger_facts"]["sha256"],
        "crosswalk_sha256": registry["congressional_district_vintage_crosswalk"][
            "sha256"
        ],
        "age_targets": registry["age_targets"],
        "allow_unaged_dollar_targets": registry["allow_unaged_dollar_targets"],
        "leave_out_employer_premium_target": registry[
            "leave_out_employer_premium_target"
        ],
        "soi_population": payload["yardstick"]["soi_population"],
        "microcosm_commit": registry["environment"]["microcosm_commit"],
    }


def reusable_scorecard(
    path: Path, *, expected: Mapping[str, Any]
) -> dict[str, Any] | None:
    """An earlier run's scorecard at ``path`` if it scored ``expected``, or None.

    A file that cannot be read, or that scored anything else, is not reused:
    the comparison is scored again and the file replaced.
    """

    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        identity = scorecard_identity(payload)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if identity != dict(expected):
        return None
    if not isinstance(payload.get("comparison"), Mapping):
        return None
    return payload


#: The build's own evidence file of its input-mass checks, and the key of the
#: export check in it (a name kept from when the export was compared with
#: its base frame; it holds the comparison with the current build since
#: microcosm#2088).
US_INPUT_MASS_PARITY_FILE = "input_mass_parity.json"
US_EXPORT_INPUT_MASS_CHECK_KEY = "export_vs_base_frame"


def input_mass_comparison(
    evidence: Mapping[str, Any] | None, *, comparison: USComparisonBuild
) -> dict[str, Any]:
    """The build's export input-mass drift, as certification records it.

    The build's export check compared the export with the national line's
    current build when the build started (microcosm#2088), and kept its drift
    table: each engine input column's class and drift, as ratios, with no
    totals. Certification records that table beside the comparison, with the
    build it was measured against and whether that is the build
    certification compares with: it is, unless the line's current build
    changed between the build and its certification. It applies no
    threshold, and a build that kept no table is recorded as not evaluated,
    so this never stops certification.
    """

    check = None if evidence is None else evidence.get(US_EXPORT_INPUT_MASS_CHECK_KEY)
    details = check.get("details") if isinstance(check, Mapping) else None
    table = details.get("drift_table") if isinstance(details, Mapping) else None
    if not isinstance(table, list):
        return {
            "evaluated": False,
            "no_threshold_applied": True,
            "reason": (
                f"the build's {US_INPUT_MASS_PARITY_FILE} holds no export drift "
                "table (a build from before microcosm#2088, or one whose export "
                "check was not evaluated)"
            ),
        }
    reference = details.get("reference_label")
    rows = []
    for row in table:
        drift = row.get("drift")
        finite = isinstance(drift, (int, float)) and math.isfinite(drift)
        rows.append(
            {
                "column": str(row["column"]),
                "class": str(row["class"]),
                "drift": float(drift) if finite else None,
            }
        )
    return {
        "evaluated": True,
        "no_threshold_applied": True,
        "reference": reference,
        "reference_is_comparison_build": (
            reference == f"{comparison.release}@{comparison.build}"
        ),
        "drift_table": rows,
    }


def comparison_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The scorecard's verdict-free comparison, as certification summarizes
    it: each build's weighted loss on the registry, how many targets each
    fits more closely, and the targets left out of the registry for both,
    with the reason. The incumbent is the comparison build, the candidate the
    build being certified."""

    comparison = payload["comparison"]
    errors = comparison["per_target_absolute_relative_error"]
    return {
        "decision": comparison["decision"],
        "no_threshold_applied": comparison["no_threshold_applied"],
        "fiscal_weighted_loss": dict(comparison["fiscal_weighted_loss"]),
        "target_count": len(errors["targets"]),
        "left_out_targets": [
            dict(target)
            for target in payload["yardstick"]["fiscal_registry"]["left_out_targets"]
        ],
        "candidate_lower_count": errors["candidate_lower_count"],
        "equal_count": errors["equal_count"],
        "incumbent_lower_count": errors["incumbent_lower_count"],
    }

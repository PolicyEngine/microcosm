"""The build a US certification compares a new build with.

Certification scores the build it certifies and one build of the US national
release on one target registry, compiled from the new build's feed with its
target-period options, with ``tools/score_us_release_head_to_head.py``. Every
compiled target is scored, including any the build's ``--target-surface``
left out of calibration, but not FSA's student loan targets, which only a
``--scf-education-debt`` build compiles, or the ACS S1501 attainment cells,
which only a ``--cps-educational-attainment`` build compiles: the scoring
tool takes no option that adds or removes targets. A UK cut compares its candidate with its
release's current build the same way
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
"""

from __future__ import annotations

import hashlib
import json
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
    "checked_crosswalk",
    "checked_feed_facts",
    "comparison_summary",
    "resolve_us_comparison_build",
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

    from microcosm.build.staging_dataset import hub_offline
    from microcosm.data.loader import download_certified

    if hub_offline():
        raise RuntimeError(
            f"Certification compares the build with a build of "
            f"{US_COMPARISON_RELEASE_ID}, which only the Hub's releases.json can "
            "name, and HF_HUB_OFFLINE is set; unset it to certify."
        )

    with warnings.catch_warnings():
        # The loader only warns on a withdrawn pin; it is refused below.
        warnings.simplefilter("ignore", UserWarning)
        try:
            path, certified = download_certified(
                "us", _REGISTRY_YEAR, build=build, hub_download=hub_download
            )
        except ValueError as error:
            advice = (
                ""
                if build is not None
                else " Name a listed build to compare with by --reference-build."
            )
            raise RuntimeError(
                f"Certification compares the build with a build of "
                f"{US_COMPARISON_RELEASE_ID}, and none could be read: {error}"
                f"{advice}"
            ) from error
    if certified.release_id != US_COMPARISON_RELEASE_ID or certified.build is None:
        raise RuntimeError(
            f"{US_COMPARISON_RELEASE_ID} is not recorded in the Hub's "
            "releases.json, so it has no build for certification to compare with."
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
                f"{withdrawn}; certification never compares with a build that is."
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
    resolved_at = (now or (lambda: datetime.now(UTC)))().strftime("%Y-%m-%dT%H:%M:%SZ")
    return path, USComparisonBuild(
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


def comparison_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    """The scorecard's verdict-free comparison, as certification summarizes
    it: each build's weighted loss on the registry and how many
    targets each fits more closely. The incumbent is the comparison build,
    the candidate the build being certified."""

    comparison = payload["comparison"]
    errors = comparison["per_target_absolute_relative_error"]
    return {
        "decision": comparison["decision"],
        "no_threshold_applied": comparison["no_threshold_applied"],
        "fiscal_weighted_loss": dict(comparison["fiscal_weighted_loss"]),
        "target_count": len(errors["targets"]),
        "candidate_lower_count": errors["candidate_lower_count"],
        "equal_count": errors["equal_count"],
        "incumbent_lower_count": errors["incumbent_lower_count"],
    }

"""Stand-ins for US certification's comparison with the national release.

``NationalRelease`` serves the US national release's builds as the loader's
``download_certified`` and ``hf_hub_download`` would; ``scorecard`` is the
part of ``tools/score_us_release_head_to_head.py``'s output certification
reads (microcosm#1889).
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from microcosm.data.contract import US_NATIONAL_RELEASE_ID

REPO_ID = "policyengine/populace-us"
CURRENT_BUILD = "populace-us-2024-3b3de63-12693b9db03d-20261127T193416Z"
EARLIER_BUILD = "populace-us-2024-0ba5e85-0a1b2c3d4e5f-20261101T120000Z"
CERTIFIED_BUILD = "populace-us-2024-853075a-abcdef012345-20261204T090000Z"
CURRENT_BYTES = b"current national build"
EARLIER_BYTES = b"earlier national build"
CERTIFIED_BYTES = b"the build being certified"
DATASET_FILENAME = "microcosm_us_2024.h5"


def sha256_of(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def fixed_now() -> datetime:
    return datetime(2026, 12, 4, 12, 0, tzinfo=UTC)


class NationalRelease:
    """The national release's builds as the loader and the Hub serve them.

    ``download_certified`` answers as :func:`microcosm.data.loader.download_certified`
    does for the US national release: the current build, or a listed one
    named by ``build``; like the loader, it serves a withdrawn named build.
    ``resolve_certified`` names the same build without writing its dataset,
    as :func:`microcosm.data.loader.resolve_certified` does. ``hub`` answers
    the release record's download as ``hf_hub_download`` does. Each records
    what it was asked for.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.downloads: list[tuple[str, int, str | None]] = []
        self.resolutions: list[tuple[str, int, str | None]] = []
        self.hub_reads: list[str] = []
        self.current: str | None = CURRENT_BUILD
        self.builds: dict[str, dict[str, Any]] = {
            EARLIER_BUILD: {"content": EARLIER_BYTES, "withdrawn": False},
            CURRENT_BUILD: {"content": CURRENT_BYTES, "withdrawn": False},
        }

    def withdraw(self, build: str) -> None:
        self.builds[build]["withdrawn"] = True
        if self.current == build:
            self.current = None

    def download_certified(self, country, year, *, build=None, hub_download=None):
        self.downloads.append((country, year, build))
        chosen = self._chosen(build)
        path = self.root / "hub" / chosen / DATASET_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.builds[chosen]["content"])
        return path, self._certified(chosen)

    def resolve_certified(self, country, year, *, build=None, hub_download=None):
        self.resolutions.append((country, year, build))
        return self._certified(self._chosen(build))

    def _chosen(self, build: str | None) -> str:
        chosen = build or self.current
        if chosen is None:
            raise ValueError(
                f"Release {US_NATIONAL_RELEASE_ID!r} has no current build; "
                "pass build= to load one of its listed builds."
            )
        if chosen not in self.builds:
            raise ValueError(f"Build {chosen!r} is not listed in releases.json.")
        return chosen

    def _certified(self, chosen: str) -> SimpleNamespace:
        content = self.builds[chosen]["content"]
        return SimpleNamespace(
            release_id=US_NATIONAL_RELEASE_ID,
            artifact_repo_id=REPO_ID,
            artifact_path=f"releases/{US_NATIONAL_RELEASE_ID}/{chosen}/{DATASET_FILENAME}",
            artifact_revision=None,
            artifact_sha256=sha256_of(content),
            model=SimpleNamespace(name="policyengine-us", built_version="2.145.3"),
            core=SimpleNamespace(name="policyengine-core", built_version="3.24.1"),
            build=chosen,
        )

    def hub(self, *, repo_id, filename, repo_type, revision=None) -> str:
        assert (repo_id, filename, repo_type) == (REPO_ID, "releases.json", "dataset")
        self.hub_reads.append(filename)
        record = {
            "schema_version": 1,
            "default": US_NATIONAL_RELEASE_ID,
            "releases": {
                US_NATIONAL_RELEASE_ID: {
                    "role": "national",
                    "current": self.current,
                    "builds": {
                        build: {
                            "published_at": "2026-11-28T10:00:00+00:00",
                            "withdrawn": entry["withdrawn"],
                        }
                        for build, entry in self.builds.items()
                    },
                }
            },
        }
        path = self.root / "hub" / "releases.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record))
        return str(path)


def scorecard(**changes: Any) -> dict[str, Any]:
    """The part of a scorecard certification reads: what it scored, and the
    comparison. ``changes`` replace any of the identity values below."""

    identity: dict[str, Any] = {
        "candidate": "c" * 64,
        "incumbent": "a" * 64,
        "ledger_facts": "1" * 64,
        "crosswalk": "2" * 64,
        "age_targets": True,
        "allow_unaged_dollar_targets": False,
        "soi_population": "filers",
        "microcosm_commit": "d" * 40,
    }
    identity.update(changes)
    return {
        "schema_version": 3,
        "yardstick": {
            "soi_population": identity["soi_population"],
            "fiscal_registry": {
                "ledger_facts": {"sha256": identity["ledger_facts"]},
                "congressional_district_vintage_crosswalk": {
                    "sha256": identity["crosswalk"]
                },
                "age_targets": identity["age_targets"],
                "allow_unaged_dollar_targets": identity["allow_unaged_dollar_targets"],
                "environment": {"microcosm_commit": identity["microcosm_commit"]},
            },
        },
        "artifacts": {
            "incumbent": {"identity": {"sha256": identity["incumbent"]}},
            "candidate": {"identity": {"sha256": identity["candidate"]}},
        },
        "comparison": {
            "decision": "owner_decides_flip",
            "no_threshold_applied": True,
            "fiscal_weighted_loss": {
                "incumbent": 0.25,
                "candidate": 0.2,
                "candidate_minus_incumbent": -0.05,
            },
            "per_target_absolute_relative_error": {
                "target_count": 4,
                "candidate_lower_count": 2,
                "equal_count": 1,
                "incumbent_lower_count": 1,
                "zero_weight": {
                    "target_count": 1,
                    "candidate_lower_count": 0,
                    "equal_count": 0,
                    "incumbent_lower_count": 1,
                },
                "targets": [
                    {"target_loss_weight": 1.0},
                    {"target_loss_weight": 1.0},
                    {"target_loss_weight": 1.0},
                    {"target_loss_weight": 1.0},
                    {"target_loss_weight": 0.0},
                ],
            },
            "terminal_battery": {},
        },
    }


#: What :func:`scorecard` scored, as certification's reuse check names it.
SCORECARD_IDENTITY = {
    "candidate_sha256": "c" * 64,
    "incumbent_sha256": "a" * 64,
    "ledger_facts_sha256": "1" * 64,
    "crosswalk_sha256": "2" * 64,
    "age_targets": True,
    "allow_unaged_dollar_targets": False,
    "soi_population": "filers",
    "microcosm_commit": "d" * 40,
}

#: :func:`scorecard`'s comparison as certification summarizes it.
SCORECARD_SUMMARY = {
    "decision": "owner_decides_flip",
    "no_threshold_applied": True,
    "fiscal_weighted_loss": {
        "incumbent": 0.25,
        "candidate": 0.2,
        "candidate_minus_incumbent": -0.05,
    },
    "target_count": 4,
    "candidate_lower_count": 2,
    "equal_count": 1,
    "incumbent_lower_count": 1,
    "zero_weight": {
        "target_count": 1,
        "candidate_lower_count": 0,
        "equal_count": 0,
        "incumbent_lower_count": 1,
    },
}

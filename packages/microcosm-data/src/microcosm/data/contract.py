"""The release artifact contract: what a published release MUST contain.

The releases already on the Hub disagree with each other — one carries no
``build_manifest.json`` at all, and two different ``release_manifest.json``
schemas coexist (an unversioned early shape next to ``schema_version: 1``).
A consumer iterating ``releases/`` therefore cannot trust the listing, and
every consumer ends up re-implementing its own defensive filter. The charter
makes "stage manifests are load-bearing" a binding process rule; the release
directory is the most public manifest of all, so its contract lives here,
with the producer — not in every consumer.

:func:`validate_release_dir` is the single gate: it checks a local release
directory against the contract and raises :class:`ReleaseContractError`
naming **every** failure at once (a publisher should see the full repair
list, not play whack-a-mole one failure per run). Publishing code calls it
before any byte reaches the Hub.

Two publication tiers share this module (microcosm#506). The **certified**
tier is :func:`validate_release_dir`, unchanged. The **evidence** tier is
:func:`validate_evidence_release_dir`, a sibling — not a relaxation — for
the best-available artifact when terminal gates failed: the same required
files, the same shape and provenance checks, plus a mandatory non-empty
``known_failures`` block carrying every recorded gate failure verbatim with
an owner issue. The tiers are structurally mutually exclusive: an evidence
manifest declares :data:`EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION`, which
the certified contract rejects, and a certified manifest carries no
``known_failures``, which the evidence contract requires. (Distinct from
the UK terminal-gate *evidence receipts* checked below: those attest how a
certified verdict was reached; the evidence *tier* publishes an artifact
whose verdicts failed.)
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import TypeVar

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version
from pydantic import ValidationError

from microcosm.data.denied_pools import denied_pool_publication_for
from microcosm.data.registry import REGISTRY
from microcosm.data.release_certification import (
    RELEASE_CERTIFICATION_FILENAME,
    RELEASE_CERTIFICATION_KIND,
    RELEASE_CERTIFICATION_US_CHECK_FILES,
    release_certification_shape_failures,
)
from microcosm.data.stored_inputs import is_model_named
from microcosm.data.us_critical_targets import (
    US_CRITICAL_TARGET_FIT_REQUIREMENTS as _US_CRITICAL_TARGET_FIT_REQUIREMENTS,
)
from microcosm.data.us_critical_targets import (
    US_CRITICAL_TARGET_IMPROVEMENT_MAX_ABS_RELATIVE_ERROR as _US_CRITICAL_TARGET_IMPROVEMENT_MAX_ABS_RELATIVE_ERROR,
)
from microcosm.data.us_critical_targets import (
    is_congressional_district_target,
)
from microcosm.diagnostics import (
    CALIBRATION_DIAGNOSTICS_SCHEMA_VERSION,
    HIERARCHY_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS,
    SUPPORTED_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS,
    UK_DIAGNOSTICS_SCHEMA_VERSION,
    UK_MODEL_FIGURE_FIELDS,
    UK_OPTIONAL_TARGET_GEOGRAPHY_LEVELS,
    UK_TARGET_GEOGRAPHY_LEVELS,
    UK_WITHHELD_PUBLISHED_ITERATE_FIELDS,
    UK_WITHHELD_PUBLISHED_OPTIONS,
    CheckResultsV1,
    PartResultV1,
    VerificationReportV1,
    least_strict_check_group_mode,
    parse_calibration_diagnostics,
)
from microcosm.diagnostics.check_constants import (
    CHECK_FAIL_CLOSED_DETAIL_KEY_SET,
    CHECK_OUTCOME_STATUS_SET,
)

__all__ = [
    "BE_RELEASES",
    "BE_REQUIRED_RELEASE_FILES",
    "BUILD_MANIFEST_FILE_ROLE",
    "CALIBRATION_DIAGNOSTICS_FILE_ROLE",
    "CALIBRATION_WEIGHTS_FILE_ROLE",
    "CHECKSUMS_FILE",
    "CHECKSUMS_FILE_ROLE",
    "COMPATIBILITY_CLAIM_DECLARER_MAX_CHARS",
    "DATASET_FILE_ROLE",
    "EVIDENCE_RELEASE_ID_SEGMENT",
    "EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION",
    "LOCAL_AREA_REQUIRED_RELEASE_FILES",
    "NATIONAL_DEFAULT_DATASET_ROLE",
    "NON_DEFAULT_LOCAL_AREA_DATASET_ROLE",
    "ORRERY_INPUT_ARTIFACT_KIND",
    "PUBLISHER_CLAIM_BASIS",
    "RELEASE_MANIFEST_FILE_ROLE",
    "RELEASE_MANIFEST_SCHEMA_VERSION",
    "RELEASE_ROLES",
    "REQUIRED_RELEASE_FILES",
    "RETIRED_BUILD_FIELDS",
    "TRANSPORT_DONOR_EVIDENCE_RELEASES",
    "US_ANNUAL_BASE_DATASET_FILES",
    "US_ANNUAL_BASE_RELEASES",
    "US_ANNUAL_RELEASE_ID",
    "US_EVIDENCE_RELEASE_ID",
    "US_FISCAL_STORED_INPUTS_STAGE",
    "US_LOCAL_AREA_SPM_MEASUREMENT_STAGE",
    "US_LOCAL_AREA_STORED_INPUTS_STAGE",
    "US_LOCAL_ANNUAL_BASE_DATASET_FILES",
    "US_LOCAL_ANNUAL_RELEASE_ID",
    "US_LOCAL_RELEASE_ID",
    "US_NATIONAL_RELEASE_ID",
    "US_RECEIPT_DONOR_RELEASE_ID",
    "US_RELEASES",
    "US_RELEASE_DATASET_FILES",
    "US_SOURCE_COVERAGE_DIAGNOSTICS_FILE",
    "US_SPM_MEASUREMENT_EVIDENCE_KEY",
    "US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS",
    "US_STORED_INPUTS_EVIDENCE_FILE",
    "US_STORED_INPUTS_EVIDENCE_KEY",
    "US_STORED_INPUTS_EVIDENCE_SCHEMA_VERSION",
    "ReleaseContractError",
    "compatibility_claim_declarer_error",
    "is_be_release",
    "is_us_release",
    "orrery_input_role",
    "publishes_to_build_folder",
    "release_artifact_role",
    "release_dataset_role",
    "required_release_files",
    "stored_input_evidence_manifest_block",
    "unregistered_uk_local_release",
    "us_engine_scopes_spm_universe",
    "us_local_annual_projected_keys",
    "validate_evidence_release_dir",
    "validate_release_dir",
]

#: The release-manifest schema this library reads and writes. Bump it with the
#: schema, and keep :func:`validate_release_dir` rejecting drift loudly — the
#: unversioned 1abddeb-era manifest is exactly the silence this guards against.
RELEASE_MANIFEST_SCHEMA_VERSION = 1
#: ``compatible_*_packages`` entries default to the exact version the build
#: measured. An entry the publisher widened deliberately declares this basis
#: and the person or process accountable for it.
PUBLISHER_CLAIM_BASIS = "publisher_claim"
#: Ceiling on the text naming who declared a publisher claim. Long enough for a
#: role and an issue reference, short enough that the field stays a name rather
#: than a place to park prose.
COMPATIBILITY_CLAIM_DECLARER_MAX_CHARS = 200


def compatibility_claim_declarer_error(declared_by: object) -> str | None:
    """Return why ``declared_by`` cannot name a claim's declarer, or ``None``.

    One rule, two layers. The producer raises on it while certifying
    (``microcosm.data.source_enrichment.check_compatibility_claim_declarer``)
    and this contract reports it as a release failure, so a bundle cannot reach
    publication carrying a declarer certification would have refused.
    """
    if not isinstance(declared_by, str) or not declared_by.strip():
        return "is required"
    if declared_by != declared_by.strip():
        return "must not carry leading or trailing whitespace"
    if len(declared_by) > COMPATIBILITY_CLAIM_DECLARER_MAX_CHARS:
        return f"must be at most {COMPATIBILITY_CLAIM_DECLARER_MAX_CHARS} characters"
    if not declared_by.isprintable():
        return "must be printable text, with no control characters"
    return None


#: The release-manifest schema marker for EVIDENCE-tier releases
#: (microcosm#506). Deliberately a distinct value, not a superset flag on the
#: certified schema: the certified contract rejects any manifest carrying it,
#: so an evidence artifact can never be mistaken for (or promoted as) a
#: certified one, no matter which gates happened to fail.
EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION = "1-evidence"

#: Evidence release ids must carry this segment (e.g.
#: ``populace-us-2024-evidence-<sha>-<date>``) so the tier is visible in the
#: artifact name itself — in Hub tags, download paths, and logs.
EVIDENCE_RELEASE_ID_SEGMENT = "-evidence-"

#: Files a release directory must contain to count as published. A release
#: missing any of these is invisible to :func:`validate_release_dir`-respecting
#: publishers, by design.
REQUIRED_RELEASE_FILES = (
    "build_manifest.json",
    "release_manifest.json",
    "calibration_diagnostics.json",
)

# Dataset-role classes (microcosm#398). The national default keeps the full
# historical contract; a non-default local-area artifact gets its own
# contract and never takes the national default's place.
NATIONAL_DEFAULT_DATASET_ROLE = "national_default"
NON_DEFAULT_LOCAL_AREA_DATASET_ROLE = "non_default_local_area"

# --- The build-folder layout (hand-over step H2c) --------------------------
# A release that publishes each build into its own folder,
# ``releases/<release>/<build>/``, through the emitter's ``publish_release``
# call. The repository's ``releases.json`` is the only record of each
# release's builds and which one is current. Both manifests name the release
# and the build as two strings; the release manifest records the build's
# ``built_at`` and built-with packages at the top level and each file's
# ``role``, and pins no revision, since nothing is tagged.

#: Each release's role in ``releases.json``, from its manifest's
#: ``dataset_role``. A release keeps the role it was first published with.
RELEASE_ROLES: Mapping[str, str] = MappingProxyType(
    {
        NATIONAL_DEFAULT_DATASET_ROLE: "national",
        NON_DEFAULT_LOCAL_AREA_DATASET_ROLE: "local_area",
    }
)
#: The roles of a build folder's own files. The emitter interface names the
#: same strings (``microcosm_emitter_interface.publication`` and ``.bundles``);
#: this package supports Python versions the interface does not, so it
#: repeats them, and a build-shard test holds the two equal.
RELEASE_MANIFEST_FILE_ROLE = "release_manifest"
BUILD_MANIFEST_FILE_ROLE = "build_manifest"
CHECKSUMS_FILE_ROLE = "checksums"
DATASET_FILE_ROLE = "dataset"
CALIBRATION_DIAGNOSTICS_FILE_ROLE = "calibration_diagnostics"
CALIBRATION_WEIGHTS_FILE_ROLE = "calibration_weights"
#: The kind of a release artifact that is one of its build's Orrery inputs:
#: the graph schema, the execution overlay and each upstream file they link.
#: Its role comes from its bare file name (:func:`orrery_input_role`), the
#: role a staged bundle gives the same file, so the emitter submits the
#: build's inputs to the collector as one ``orrery-inputs`` submission and
#: several upstream files share ``orrery_upstream``. The roles repeat
#: ``microcosm_emitter_interface.submissions``'s, as
#: ``microcosm.build.staging_dataset.output_role`` gives them.
ORRERY_INPUT_ARTIFACT_KIND = "orrery_input"
_ORRERY_INPUT_FILE_ROLES = {
    "graph.schema.json": "orrery_schema",
    "graph.execution.json": "execution_overlay",
}
_ORRERY_UPSTREAM_FILE_RE = re.compile(r"^upstream-[0-9a-f]{64}\.json$")
_ORRERY_UPSTREAM_FILE_ROLE = "orrery_upstream"
#: A build folder's checksum ledger, published when the release directory
#: carries one (the local-area contracts require it).
CHECKSUMS_FILE = "sha256sums.txt"
#: The fields that named the build before the build-folder layout. The build
#: is the calibration attempt ID, so ``attempt_id`` is ``build``; there is no
#: tag, so no ``cut_tag``; and ``build_id`` held the release's name.
RETIRED_BUILD_FIELDS = ("build_id", "attempt_id", "cut_tag")
#: The emitter interface's identifier rule for a release or build name.
_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ROLE_IDENTIFIER_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


#: The US repository's releases in the build-folder layout (microcosm#1570),
#: each with its role in ``releases.json``: the national release, the
#: repository's default, holds every national build however it was made
#: (calibrated, SPM source enrichments, exact-k builds, and the one
#: compatibility recertification published before Microcosm stopped making
#: them); the local-area release holds the ACS builds; and
#: receipt-qualified donors, evidence-tier builds, annual projections of a
#: national build and annual projections of a local-area build (the County
#: Files, microcosm#922) have releases of their own, which are never the
#: default. Builds keep their ``populace-us-2024-…`` IDs; an annual build's
#: ID is its base build's ID followed by ``-annual-<YYYYMMDDTHHMMSSZ>-<hex8>``.
US_NATIONAL_RELEASE_ID = "microcosm-us-2024-national"
US_LOCAL_RELEASE_ID = "microcosm-us-2024-local"
US_RECEIPT_DONOR_RELEASE_ID = "microcosm-us-2024-receipt-donor"
US_EVIDENCE_RELEASE_ID = "microcosm-us-2024-evidence"
US_ANNUAL_RELEASE_ID = "microcosm-us-2024-annual"
#: Annual projections of a local-area build (microcosm#922). It is a line of
#: its own beside ``microcosm-us-2024-local``, not a kind of
#: ``microcosm-us-2024-annual``: its base, its file names, its role
#: (``local_area``) and its contract differ.
US_LOCAL_ANNUAL_RELEASE_ID = "microcosm-us-2024-local-annual"
US_RELEASES: Mapping[str, str] = MappingProxyType(
    {
        US_NATIONAL_RELEASE_ID: "national",
        US_LOCAL_RELEASE_ID: "local_area",
        US_RECEIPT_DONOR_RELEASE_ID: "national",
        US_EVIDENCE_RELEASE_ID: "national",
        US_ANNUAL_RELEASE_ID: "national",
        US_LOCAL_ANNUAL_RELEASE_ID: "local_area",
    }
)
#: Each annual release and the release whose builds it projects.
US_ANNUAL_BASE_RELEASES: Mapping[str, str] = MappingProxyType(
    {
        US_ANNUAL_RELEASE_ID: US_NATIONAL_RELEASE_ID,
        US_LOCAL_ANNUAL_RELEASE_ID: US_LOCAL_RELEASE_ID,
    }
)
#: The dataset file a new build of each US release declares. Builds moved by
#: the switch keep the ``populace_us_2024…`` names their tags had.
US_RELEASE_DATASET_FILES: Mapping[str, str] = MappingProxyType(
    {
        US_NATIONAL_RELEASE_ID: "microcosm_us_2024.h5",
        US_LOCAL_RELEASE_ID: "microcosm_us_2024_acs_local.h5",
        US_RECEIPT_DONOR_RELEASE_ID: "microcosm_us_2024_receipt_qualified.h5",
        US_EVIDENCE_RELEASE_ID: "microcosm_us_2024.h5",
        US_ANNUAL_RELEASE_ID: "microcosm_us_2024.h5",
        US_LOCAL_ANNUAL_RELEASE_ID: "microcosm_us_2024_acs_local.h5",
    }
)
#: The file names an annual build's base-year H5 may have. It is its base
#: national build's dataset, byte for byte and under that build's file name:
#: the national release's dataset file for a new build, or the name kept by a
#: build the switch moved. Each projected year's H5 is
#: ``microcosm_us_<year>.h5``.
US_ANNUAL_BASE_DATASET_FILES = ("microcosm_us_2024.h5", "populace_us_2024.h5")
#: The file names a local-annual build's base-year H5 may have: its base
#: local-area build's dataset, byte for byte and under that build's file
#: name. Each projected year's H5 is ``microcosm_us_<year>_acs_local.h5``.
US_LOCAL_ANNUAL_BASE_DATASET_FILES = (
    "microcosm_us_2024_acs_local.h5",
    "populace_us_2024_acs_local.h5",
)
#: The prefix of every US build ID, and of every US release in the tagged
#: layout, where the release was the build.
_US_BUILD_ID_PREFIX = "populace-us-"


def is_us_release(release_id: str) -> bool:
    """Whether ``release_id`` is a US release: one of :data:`US_RELEASES`, or
    a US build's own release in the tagged layout (``populace-us-…``).

    The release names are matched exactly: spec-engine build IDs such as
    ``microcosm-us-2024-stacked-…`` share their prefix.
    """
    return release_id in US_RELEASES or release_id.startswith(_US_BUILD_ID_PREFIX)


#: BE's releases in the build-folder layout (tracker 5b · 1): one national
#: release for each population year, in BE's private repository. As with the
#: UK national and dense releases, the contract names them exactly and ties
#: them to no role in ``releases.json``: a build's ``dataset_role`` gives it
#: (:data:`RELEASE_ROLES`). A build keeps the ID BE's builder gives it
#: (``microcosm-be-<year>-chronicle-<commit>-<time>``); the two builds
#: published before the move keep theirs as build names.
BE_RELEASES: frozenset[str] = frozenset(
    {"microcosm-be-2025-national", "microcosm-be-2026-national"}
)
#: Draft publication-only policy (#2043), independent of folder claims.
#: Registration owners enable exact identities only after producer binding and
#: legacy-route migration are reviewed. BE's existing IDs also serve graphless
#: builds; do not silently enable them. This does not register any release.
#: See docs/release-donor-evidence-draft.md.
TRANSPORT_DONOR_EVIDENCE_RELEASES: frozenset[str] = frozenset()
#: The files BE's release contract adds to the base set
#: (``microcosm/build/be/release_contract.json`` in the build shard, which
#: this shard cannot import), each by the artifact key a BE build declares it
#: under. In a build folder the key is the file's role, and the emitter hands
#: the demographics and the reform validation to the collector by role.
_BE_ADDED_RELEASE_ARTIFACTS = {
    "source_coverage": "source_coverage.json",
    "demographics": "demographics.json",
    "reform_validation": "reform_validation.json",
}
_BE_ADDED_RELEASE_FILES = tuple(_BE_ADDED_RELEASE_ARTIFACTS.values())
#: The files a build of a BE release in the national-default role carries:
#: the base set and :data:`_BE_ADDED_RELEASE_FILES`. A build-shard test holds
#: this list equal to the release contract's. As with a UK release's files,
#: the name of the release decides them; a build in the local-area role is
#: held to the local-area list instead, as a UK one is.
BE_REQUIRED_RELEASE_FILES = (*REQUIRED_RELEASE_FILES, *_BE_ADDED_RELEASE_FILES)


def is_be_release(release_id: str) -> bool:
    """Whether ``release_id`` is one of :data:`BE_RELEASES`, matched exactly.

    BE's builds published before the move were their own releases in a
    ``releases/<build>/`` folder each, so their IDs share the
    ``microcosm-be-`` prefix and are not BE releases.
    """
    return release_id in BE_RELEASES


def publishes_to_build_folder(release_id: str) -> bool:
    """Whether builds of ``release_id`` publish into their own build folders.

    This is the one place that says which releases use the build-folder
    layout: the UK national and dense releases, each UK local-area release
    that the dataset registry names, the US releases (:data:`US_RELEASES`)
    and BE's releases (:data:`BE_RELEASES`). A US build's own release in the
    tagged layout (``populace-us-…``) keeps tags, for the builds that have
    only their tag.

    A UK local-area release is ``microcosm-uk-2024-25-local-k<N>``, and it
    publishes once a UK entry of :data:`microcosm.data.registry.REGISTRY`
    names it as its ``release``. The registry is read on each call.
    """
    return (
        release_id in {_UK_NATIONAL_RELEASE_ID, _UK_DENSE_RELEASE_ID}
        or (
            _is_uk_local_release_name(release_id)
            and _uk_registry_entry_names(release_id)
        )
        or release_id in US_RELEASES
        or is_be_release(release_id)
    )


def unregistered_uk_local_release(release_id: str) -> bool:
    """Whether ``release_id`` is a UK local-area name that no registry entry names.

    No layout of such a release validates and
    ``microcosm-publish-release-build`` refuses it: the pull request that
    authorizes a ``k``'s first publication adds its registry entry, and its
    builds then publish into build folders.
    """
    return _is_uk_local_release_name(release_id) and not _uk_registry_entry_names(
        release_id
    )


def _is_uk_local_release_name(release_id: str) -> bool:
    return _UK_LOCAL_LINE_RELEASE_ID_RE.fullmatch(release_id) is not None


def _uk_registry_entry_names(release_id: str) -> bool:
    return any(
        spec.country == "uk" and spec.release == release_id
        for spec in REGISTRY.values()
    )


def _refuse_unregistered_uk_local_release(release_dir: Path, release_id: str) -> None:
    """Refuse a UK local-area release that the registry does not name.

    Its name decides its layout only once an entry names it, so until then
    neither the build-folder layout nor the tagged one is its contract.
    """
    if unregistered_uk_local_release(release_id):
        raise ReleaseContractError(
            release_dir,
            [
                f"{release_id!r} is a UK local-area release that the dataset "
                "registry (microcosm.data.registry.REGISTRY) does not name, so "
                "no layout of it validates; the pull request that authorizes a "
                "k's first publication adds its registry entry."
            ],
        )


def release_artifact_role(key: str, kind: object, path: object = None) -> str:
    """The role a build folder's manifest records for one artifact.

    The microdata is ``dataset``, the calibration weights are
    ``calibration_weights`` and an Orrery input takes the role of its file,
    the bare file name ``path`` (:func:`orrery_input_role`); every other
    artifact's role is its key, so the calibration diagnostics keep
    ``calibration_diagnostics``. An Orrery input whose file is none of the
    three takes its key, and the contract refuses it.
    """
    if kind == "microdata":
        return DATASET_FILE_ROLE
    if kind == "calibration":
        return CALIBRATION_WEIGHTS_FILE_ROLE
    if kind == ORRERY_INPUT_ARTIFACT_KIND:
        return orrery_input_role(path) or key
    return key


def orrery_input_role(name: object) -> str | None:
    """The role of the Orrery input in the file ``name``, or ``None``.

    ``name`` is a bare file name: ``graph.schema.json`` gives
    ``orrery_schema``, ``graph.execution.json`` ``execution_overlay`` and
    ``upstream-<sha256>.json`` ``orrery_upstream``; any other name is no
    Orrery input.
    """
    if not isinstance(name, str):
        return None
    if name in _ORRERY_INPUT_FILE_ROLES:
        return _ORRERY_INPUT_FILE_ROLES[name]
    if _ORRERY_UPSTREAM_FILE_RE.fullmatch(name):
        return _ORRERY_UPSTREAM_FILE_ROLE
    return None


#: Files a non-default local-area release directory must carry. The source
#: coverage entry matches :data:`US_SOURCE_COVERAGE_DIAGNOSTICS_FILE`.
LOCAL_AREA_REQUIRED_RELEASE_FILES = (
    "build_manifest.json",
    "release_manifest.json",
    "calibration_diagnostics.json",
    "gate_summary.json",
    "us_source_coverage.json",
    "sha256sums.txt",
)

#: Provenance-chain keys the local-area source coverage must carry (the
#: local product's analog of the national fiscal_target_sources map).
LOCAL_AREA_SOURCE_COVERAGE_KEYS = (
    "acs_sources",
    "geography_ladder",
    "transfer_coverage",
    "donor_release",
)

#: The stored-input verdict (microcosm#1026) as release evidence
#: (microcosm#1034). Each US seam that checks a release's stored columns against
#: the policyengine-us it records as built-with binds the verdict under this
#: key: the ACS local-area package stage as a ``gate_summary.json`` gate, the
#: fiscal-refresh tool as a gate-evidence file plus a manifest block. The
#: publisher requires it of every US calibration release, so a release packaged
#: by a tool without the check, or with its record deleted, cannot validate.
US_STORED_INPUTS_EVIDENCE_KEY = "stored_inputs"
#: The fiscal-refresh gate-evidence file: a ``release_manifest.json`` artifact
#: under :data:`US_STORED_INPUTS_EVIDENCE_KEY`, whose status the manifests'
#: ``gate_evidence`` block records as ``bound``.
US_STORED_INPUTS_EVIDENCE_FILE = "stored_inputs.json"
US_STORED_INPUTS_EVIDENCE_SCHEMA_VERSION = 1
#: Where each seam checks: the fiscal-refresh tool grades the export frame
#: before the H5 is written (and the written H5 after), the ACS local-area tool
#: grades the calibrated H5 when it packages the release.
US_FISCAL_STORED_INPUTS_STAGE = "export frame"
US_LOCAL_AREA_STORED_INPUTS_STAGE = "package"

#: The SPM measurement composition verdict (microcosm#1263) as release
#: evidence. The ACS local-area package stage grades the calibrated H5 it ships
#: against the policyengine-us it records as built-with
#: (``microcosm.build.us_runtime.spm_measurement_gate``, whose gate name a
#: test pins equal to this key) and records the verdict as a
#: ``gate_summary.json`` gate. The publisher requires it of every US
#: local-area release: one SPM unit the engine measures with no classified
#: adult makes every SPM measurement on the release raise
#: ``SPM_COMPOSITION_REQUIRED``.
US_SPM_MEASUREMENT_EVIDENCE_KEY = "spm_measurement_composition"
US_LOCAL_AREA_SPM_MEASUREMENT_STAGE = "package"
#: The policyengine-us versions reviewed as scoping SPM measurement by
#: ``spm_unit_spm_universe_status``: only the units a dataset declares
#: ``INCLUDED`` reach the calculator (policyengine-us#9462, unreleased). It is
#: empty because no released policyengine-us does. The publisher reads JSON
#: only, so this register is how it knows which built-with engines may record
#: an SPM measurement gate graded on ``INCLUDED`` units alone; under any other
#: engine such a record would excuse units the engine measures. Add a version
#: only after reading that release's scoped threshold formulas. The package
#: stage refuses an engine whose variables disagree with this register, and an
#: engine-scenario test holds the register to the locked engine.
US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS: frozenset[str] = frozenset()

_SUPPORTED_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS = (
    SUPPORTED_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS
)
#: Schema 8 (labels on every row; releases published before schema 9) and
#: schema 9 (labels in ``hierarchy_catalogs``; what the writer publishes).
#: Both carry the calibration hierarchy and are validated by the shared
#: models, so every check of a current document accepts either.
_HIERARCHY_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS = (
    HIERARCHY_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS
)
_HIERARCHY_SCHEMA_VERSIONS_TEXT = " or ".join(
    str(version)
    for version in sorted(_HIERARCHY_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS)
)


def _is_hierarchy_diagnostics_version(value: object) -> bool:
    """Whether a declared diagnostics version is schema 8 or 9 (exact integers)."""

    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value in _HIERARCHY_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS
    )


US_SOURCE_COVERAGE_DIAGNOSTICS_FILE = "us_source_coverage.json"
SOURCE_COVERAGE_DIAGNOSTICS_SCHEMA_VERSION = 1
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_UK_EXACT_K_RELEASE_ID_RE = re.compile(
    r"^populace-uk-(?P<year>[1-9][0-9]*)-(?P<tier>.+)-k(?P<record_count>[1-9][0-9]*)$"
)
_UK_JUNE_RELEASE_ID = "populace-uk-2023-dd68c73-4aa4b14-20260619T023711Z"
_UK_LEGACY_RELEASE_IDS = frozenset({_UK_JUNE_RELEASE_ID})
_UK_RELEASE_TIERS = frozenset({"frs", "cps-transfer"})
_UK_TERMINAL_GATE_REPORT_FILE = "terminal_gates.json"
_UK_TERMINAL_EVIDENCE_GATE_NAMES = {
    "hmrc_spi_income": ("weights_audit",),
    "release_parity": ("export_surface", "target_surface", "target_fit"),
    "input_mass_parity": ("input_mass_parity",),
}
_UK_TERMINAL_EVIDENCE_STAGES = frozenset(
    {"release_dataset", *_UK_TERMINAL_EVIDENCE_GATE_NAMES}
)
_UK_WEIGHT_SUMMARY_FIELDS = (
    "n_records",
    "positive_weight_records",
    "zero_weight_records",
    "total_weight",
    "effective_sample_size",
    "ess_fraction",
    "median_positive_weight",
    "max_weight",
    "max_to_median_positive_weight",
    "top_1pct_weight_share",
)
_UK_MIN_ESS_FRACTION = 0.01
_UK_MAX_TO_MEDIAN_WEIGHT_RATIO = 1_151.2542195939373
_UK_MAX_TARGET_ABS_RELATIVE_ERROR = 0.25
# Spec-armed weighted-integrity thresholds (uk/checks.json parameters; the
# input-mass pair from microcosm#630): passing reports must carry exactly the
# committed values, so an edited report cannot loosen a fence the spec
# armed. Held in lockstep with the committed spec by the build-shard sync
# tests. The QRF tail-concentration gate and its pins were removed in
# microcosm#1276.
_UK_INPUT_MASS_RELATIVE_TOLERANCE = 5.9984285545209834
_UK_INPUT_MASS_MINIMUM_REFERENCE_TOTAL = 0.0
# The share of its reference total a column may lose (microcosm#1095).
_UK_INPUT_MASS_MAXIMUM_RELATIVE_DROP = 0.9
# The reference kind the spec names (microcosm#1095): the current build of the
# cut's own line. The report records which build that was; the data shard
# cannot import the build shard, so keep this in lockstep with uk/checks.json.
_UK_INPUT_MASS_ACTIVE_REFERENCE = "current_build"
_UK_INPUT_MASS_REFERENCE_IDENTITY_FIELDS = frozenset(
    {"filename", "revision", "sha256", "vintage"}
)
_UK_CUT_REFERENCE_RELEASES = frozenset(
    {"microcosm-uk-2024-25-national", "microcosm-uk-2024-25-dense"}
)
_UK_TERMINAL_GATE_DETAIL_FIELDS = {
    "uk_release_input_coverage": frozenset(
        {
            "required_columns",
            "present_columns",
            "missing",
            "degenerate_required",
            "reviewed_exclusions",
            "stale_exclusions",
            "dormant_exclusions",
        }
    ),
    "degenerate_release_surface": frozenset(
        {
            "columns_checked",
            "findings",
            "all_null_columns",
            "all_zero_columns",
            "constant_columns",
            "reviewed_exclusions",
            "stale_exclusions",
            "dormant_exclusions",
            "expired_exclusions",
            "premature_exclusions",
            "exclusions_evaluated_on",
        }
    ),
    "zero_weight_strata": frozenset(
        {
            "household_rows",
            "zero_weight_rows",
            "declared_strata",
            "unmatched_zero_weight_rows",
            "unmatched_household_examples",
            "ambiguous_zero_weight_rows",
            "ambiguous_household_examples",
        }
    ),
    "weight_ess": frozenset({*_UK_WEIGHT_SUMMARY_FIELDS, "minimum_ess_fraction"}),
    "weight_ratio": frozenset(
        {*_UK_WEIGHT_SUMMARY_FIELDS, "maximum_max_to_median_ratio"}
    ),
    "weights_audit": frozenset(
        {
            "fits_checked",
            "resolved_weight_kinds",
            "unweighted_fits",
            "allowed_unweighted",
            "unused_allowed_unweighted",
        }
    ),
    "export_surface": frozenset(
        {
            "candidate_columns",
            "reference_columns",
            "missing_reference_columns",
            "unexpected_candidate_columns",
            "forbidden_candidate_columns",
        }
    ),
    "target_surface": frozenset(
        {
            "candidate_targets",
            "reference_targets",
            "extra_candidate_targets",
            "missing_reference_targets",
        }
    ),
    "target_fit": frozenset(
        {
            "targets_checked",
            "max_abs_relative_error",
            "failing_targets",
            "reviewed_exclusions",
            "stale_exclusions",
            "dormant_exclusions",
            "expired_exclusions",
            "premature_exclusions",
            "exclusions_evaluated_on",
        }
    ),
    "aggregate_vs_admin": frozenset({"anchors_checked"}),
    "input_mass_parity": frozenset(
        {
            "candidate_name",
            "reference_name",
            "relative_tolerance",
            "minimum_reference_total",
            "maximum_relative_drop",
            "excess_drops",
            "columns_checked",
            "columns_below_reference_floor",
            "candidate_only_columns",
            "worst_drifts",
            "reviewed_exclusions",
            "unused_reviewed_exclusions",
            "stale_exclusions",
            "dormant_exclusions",
            "expired_exclusions",
            "premature_exclusions",
            "exclusions_evaluated_on",
            "reference",
            "reference_scope_note",
            "reference_identity",
        }
    ),
    "support": frozenset({"columns_checked"}),
}

# ---------------------------------------------------------------------------
# Schema-5 gate-battery verification. Every constant here mirrors the shared
# executor (microcosm.build.gate_battery) or the committed UK spec by name;
# the data shard deliberately does not import the build shard, and the
# build-shard sync tests hold each mirror in lockstep. The outcome statuses and
# the fail-closed detail keys are not mirrored: both shards read them from
# microcosm.diagnostics.check_constants.
# ---------------------------------------------------------------------------
_UK_GATE_BATTERY_SCHEMA_VERSION = 5
# Attestation 7 carries no HMAC-SHA256 signature fields (6 did): a report is
# bound to its release by the SHA-256 digests the release manifest and, on
# the national line, the certification record.
_UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION = 7
_UK_GATE_BATTERY_PRODUCER = "microcosm.build.gate_battery"
# The stages of uk/checks.json, part.step, in declared order: the stages a
# certification record declares.
_UK_CHECK_FILE_STAGES = (
    "spine.assembled",
    "spine.transferred",
    "calibration.household_base",
    "calibration.end",
    "national_feed.pin",
    "national.preflight",
    "national.end",
    "national_release.final",
    "local.end",
    "local_diagnostic.end",
    "local_release.final",
    "national_promotion.provenance",
    "national_promotion.current_build",
    "local_promotion.provenance",
    "local_promotion.current_build",
)
# The stages one full report of a build holds (``full_gates.uk_full_gate_manifest``):
# the check file's, without ``calibration.household_base``, which a build
# runs before its graph, ``national_feed.pin``, which only the national
# build runs, after its graph, the certifier's ``national_release.final``,
# ``local_release.final``, which the candidate pre-flight decides, and the
# four promotion stages, which run when a build is verified.
_UK_GATE_BATTERY_PHASES = (
    "spine.assembled",
    "spine.transferred",
    "calibration.end",
    "national.preflight",
    "national.end",
    "local.end",
    "local_diagnostic.end",
)
_UK_GATE_BATTERY_SHIPPABLE_STATUSES = frozenset({"passed", "not_applicable"})
# The run policy a report and its attestation carry beside their schema 5 / 7
# fields when the run used it: ``conditions`` when its manifest uses any, and
# ``waivers`` when one is in force (GateBatteryRun._run_policy_record). A
# report of a run with neither has exactly the schema's fields.
_UK_GATE_BATTERY_RUN_POLICY_FIELDS = frozenset({"conditions", "waivers"})
# Vintage pins over the committed uk/checks.json: the manifest digest covers
# phase order and notes, the policy digest the reviewed thresholds, and the
# fingerprint derives from the manifest digest. Editing the spec moves the
# pins here in the same reviewed change.
#
# These three pin the check file as an exact-record-count release's one
# terminal_gates.json declares it: every stage of _UK_GATE_BATTERY_PHASES and
# their entries, without calibration.household_base, national_feed.pin,
# national_release.final and local_release.final, which run outside the full
# build.
_UK_GATE_BATTERY_POLICY_SHA256 = (
    "59068e21c833fbc2d2ea90723275b1f8a8ed468cf89413a325169121af00c732"
)
_UK_GATE_BATTERY_GATES_MANIFEST_SHA256 = (
    "08a95efaff3d4c732de905bbed9f8e36daee776341112aa6c8ef6db0d53af2de"
)
_UK_GATE_BATTERY_SPEC_FINGERPRINT = (
    "bf0ab9077884245273aead6b06a75a68e133cedc7441483fcd4a5a878275702b"
)
# These three pin the whole check file, every stage of _UK_CHECK_FILE_STAGES,
# which a certification record's spec names (_check_uk_certification_spec).
_UK_CHECK_FILE_POLICY_SHA256 = (
    "aef4c8951d370aae4d255dbbde9a1cbabcffffc92cd6b9a0b647d92f7c6267aa"
)
_UK_CHECK_FILE_GATES_MANIFEST_SHA256 = (
    "ed494e0fd85efbcc634051bbc900b9e1210a5c941bc9baa1d46f74d6fff773d8"
)
_UK_CHECK_FILE_SPEC_FINGERPRINT = (
    "b3eaa7fc61aaa58abd1962d23b91c9321a3253cf6bf45ed51d79d07bfe97ad08"
)
#: Spec entry id -> the legacy gate name whose observable detail checks
#: apply unchanged (the battery re-keys the report by entry id; the gate
#: implementations and their detail schemas are the same code).
_UK_GATE_BATTERY_ENTRY_LEGACY_NAMES = {
    "uk_release_input_coverage": "uk_release_input_coverage",
    "uk_degenerate_release_surface": "degenerate_release_surface",
    "uk_zero_weight_strata": "zero_weight_strata",
    "uk_weight_ess": "weight_ess",
    "uk_weight_ratio": "weight_ratio",
    "uk_weights_audit": "weights_audit",
    "uk_nonnegative_columns": "nonnegative_columns",
    "uk_uc_capital_coherence": "column_implication",
    "uk_support": "support",
    "uk_aggregate_admin": "aggregate_vs_admin",
    "uk_calibration_aggregate_admin": "aggregate_vs_admin",
    "uk_export_surface": "export_surface",
    "uk_take_up_signal": "take_up_signal",
    "uk_brma_enum_domain": "enum_domain",
    "uk_local_authority_enum_domain": "enum_domain",
    "uk_ons_household_type_enum_domain": "enum_domain",
    "uk_capital_gains_asset_type_enum_domain": "enum_domain",
    "uk_council_tax_band_domain": "enum_domain",
    "uk_uc_deduction_combination_enum_domain": "enum_domain",
    "uk_student_loan_plan_enum_domain": "enum_domain",
    "uk_soc2020_major_group_enum_domain": "enum_domain",
    "uk_soc2020_sub_major_group_enum_domain": "enum_domain",
    "uk_council_tax_band_domain_terminal": "enum_domain",
    "uk_target_surface": "target_surface",
    "uk_target_fit": "target_fit",
    "uk_input_mass_parity": "input_mass_parity",
}
#: Spec entry id -> (check, stage), mirrored per entry so a report cannot
#: relabel an entry's identity.
_UK_GATE_BATTERY_ENTRY_GATES = {
    "uk_release_input_coverage_manifest_current": (
        "uk_release_input_coverage_manifest_current",
        "national.preflight",
    ),
    "uk_release_family_build_stages": ("uk_source_coverage", "national.preflight"),
    "uk_ledger_compile_parity_incumbent_2025": (
        "uk_ledger_compile_parity",
        "national.preflight",
    ),
    "uk_stage_was_wealth_support": ("uk_stage_support_clip", "spine.transferred"),
    "uk_stage_was_lisa_support": ("uk_stage_support_clip", "spine.transferred"),
    "uk_stage_was_lisa_anchor": ("uk_stage_was_lisa_anchor", "spine.transferred"),
    "uk_stage_property_components": (
        "uk_stage_property_components",
        "spine.transferred",
    ),
    "uk_stage_was_wealth_coherence": ("uk_stage_wealth_coherence", "spine.transferred"),
    "uk_stage_nts_bus_travel_support": ("uk_stage_support_clip", "spine.transferred"),
    "uk_stage_nts_bus_travel_facts": ("uk_stage_bus_travel_facts", "spine.transferred"),
    "uk_stage_uc_deduction_attributes": (
        "uk_stage_latent_attribute_realization",
        "spine.transferred",
    ),
    "uk_stage_lcfs_consumption_support": ("uk_stage_support_clip", "spine.transferred"),
    "uk_stage_lcfs_consumption_energy_rake": (
        "uk_stage_energy_rake",
        "spine.transferred",
    ),
    "uk_stage_lcfs_consumption_bus_pricing": (
        "uk_stage_bus_pricing",
        "spine.transferred",
    ),
    "uk_stage_lcfs_consumption_road_fuel_incidence": (
        "uk_stage_road_fuel_incidence",
        "spine.transferred",
    ),
    "uk_stage_lcfs_consumption_road_fuel_level": (
        "uk_stage_road_fuel_level",
        "spine.transferred",
    ),
    "uk_stage_lcfs_consumption_recomposed_totals": (
        "uk_stage_recomposed_totals",
        "spine.transferred",
    ),
    "uk_stage_lcfs_consumption_excise_quantities": (
        "uk_stage_excise_quantities",
        "spine.transferred",
    ),
    "uk_stage_lcfs_consumption_gambling_participation": (
        "uk_stage_gambling_participation",
        "spine.transferred",
    ),
    "uk_stage_lcfs_consumption_basis": (
        "uk_stage_consumption_basis",
        "spine.transferred",
    ),
    "uk_stage_lcfs_consumption_decile_fit": (
        "uk_stage_decile_fit",
        "spine.transferred",
    ),
    "uk_stage_etb_vat_support": ("uk_stage_support_clip", "spine.transferred"),
    "uk_stage_etb_services_support": ("uk_stage_support_clip", "spine.transferred"),
    "uk_stage_etb_services_support_pricing": (
        "uk_stage_bus_support_pricing",
        "spine.transferred",
    ),
    "uk_stage_frs_hmrc_spine_leaves_signal": (
        "uk_stage_source_signal",
        "spine.transferred",
    ),
    "uk_stage_frs_annual_income_spells": (
        "uk_stage_frs_annual_income_spells",
        "spine.transferred",
    ),
    "uk_stage_spi_support_channel_mass": (
        "uk_stage_spi_support_channel",
        "spine.transferred",
    ),
    "uk_stage_hmrc_spi_income_spine_identity": (
        "uk_stage_spi_income_spine",
        "spine.transferred",
    ),
    "uk_stage_hmrc_spi_income_spine_hourly_pay": (
        "uk_stage_spi_hourly_pay",
        "spine.transferred",
    ),
    "uk_stage_spi_benefit_coherence": (
        "uk_stage_spi_benefit_coherence",
        "spine.transferred",
    ),
    "uk_stage_uc_take_up": ("uk_stage_uc_take_up", "spine.transferred"),
    "uk_stage_pension_credit_take_up": (
        "uk_stage_pension_credit_take_up",
        "spine.transferred",
    ),
    "uk_stage_child_benefit_take_up": (
        "uk_stage_child_benefit_take_up",
        "spine.transferred",
    ),
    "uk_stage_cgt_incidence_clone_mass": (
        "uk_stage_cgt_incidence_mass",
        "spine.transferred",
    ),
    "uk_stage_high_value_home_support_mass": (
        "uk_stage_high_value_home_support",
        "spine.transferred",
    ),
    "uk_stage_cgt_support_split_mass": (
        "uk_stage_cgt_support_split",
        "spine.transferred",
    ),
    "uk_stage_cgt_residential_split_mass": (
        "uk_stage_cgt_residential_split",
        "spine.transferred",
    ),
    "uk_stage_spi_income_band_donors_support": (
        "uk_stage_spi_income_band_donor_support",
        "spine.transferred",
    ),
    "uk_stage_hmrc_cgt_gains_spine_summary": (
        "uk_stage_cgt_imputation_summary",
        "spine.transferred",
    ),
    "uk_stage_hmrc_cgt_asset_type_spine_summary": (
        "uk_stage_cgt_asset_type_summary",
        "spine.transferred",
    ),
    "uk_stage_cgt_incidence_anchor_composition": (
        "uk_stage_cgt_incidence_anchor",
        "spine.transferred",
    ),
    "uk_stage_salary_sacrifice_realization": (
        "uk_stage_realization_target",
        "spine.transferred",
    ),
    "uk_stage_student_loans_realization": (
        "uk_stage_student_loan_plans",
        "spine.transferred",
    ),
    "uk_stage_area_home_values_ranking": (
        "uk_stage_area_home_values",
        "spine.transferred",
    ),
    "uk_stage_property_purchases_fit": (
        "uk_stage_property_purchases",
        "spine.transferred",
    ),
    "uk_stage_uc_legacy_closure_take_up_contract": (
        "uk_stage_legacy_closure_take_up",
        "spine.transferred",
    ),
    "uk_stage_frs_person_draws_apprentices": (
        "uk_stage_apprentice_draw",
        "spine.transferred",
    ),
    "uk_stage_isa_subscriptions_invariants": (
        "uk_stage_isa_subscriptions_invariants",
        "spine.transferred",
    ),
    "uk_stage_isa_subscriptions": ("uk_stage_isa_subscriptions", "spine.transferred"),
    "uk_stage_company_cars_invariants": ("uk_stage_company_cars", "spine.transferred"),
    "uk_stage_spi_employment_shell_fit": (
        "uk_stage_occupation_redraw",
        "spine.transferred",
    ),
    "uk_stage_aps_occupation_fit": ("uk_stage_sub_major_draw", "spine.transferred"),
    # The spine geography gates (microcosm#931).
    "uk_atomic_area_mapping_integrity": (
        "uk_stage_atomic_mapping_integrity",
        "spine.assembled",
    ),
    "uk_spi_copy_area_mapping_integrity": (
        "uk_stage_atomic_mapping_integrity",
        "spine.transferred",
    ),
    "uk_high_value_copy_area_mapping_integrity": (
        "uk_stage_atomic_mapping_integrity",
        "spine.transferred",
    ),
    "uk_copy_area_agreement": ("uk_stage_copy_area_agreement", "spine.transferred"),
    "uk_council_tax_reduction_within_bill": (
        "uk_stage_council_tax_reduction_within_bill",
        "spine.transferred",
    ),
    "uk_stage_frs_take_up_signal": ("uk_stage_take_up_signal", "spine.assembled"),
    "uk_stage_frs_person_draws_take_up_signal": (
        "uk_stage_take_up_signal",
        "spine.assembled",
    ),
    "uk_stage_property_purchases_take_up_signal": (
        "uk_stage_take_up_signal",
        "spine.transferred",
    ),
    "uk_stage_childcare_copy_take_up_signal": (
        "uk_stage_take_up_signal",
        "spine.transferred",
    ),
    "uk_stage_age_tail_targets": ("uk_stage_age_tail_targets", "spine.assembled"),
    "uk_stage_frs_relationships_composition": (
        "uk_stage_household_composition",
        "spine.assembled",
    ),
    "uk_ledger_compile_parity_local_incumbent_2025": (
        "uk_ledger_compile_parity",
        "national.preflight",
    ),
    "uk_target_surface_local_default_2025": ("uk_target_surface", "national.preflight"),
    "uk_release_input_coverage": ("uk_release_input_coverage", "national.end"),
    "uk_degenerate_release_surface": ("uk_degenerate_release_surface", "national.end"),
    "uk_zero_weight_strata": ("uk_zero_weight_strata", "calibration.end"),
    "uk_weight_ess": ("uk_weight_ess", "calibration.end"),
    "uk_weight_ratio": ("uk_weight_ratio", "calibration.end"),
    "uk_weights_audit": ("uk_weights_audit", "national.end"),
    "uk_nonnegative_columns": ("uk_nonnegative_columns", "national.end"),
    "uk_uc_capital_coherence": ("uk_column_implication", "national.end"),
    "uk_support": ("uk_support", "national.end"),
    "uk_aggregate_admin": ("uk_aggregate_admin", "national.end"),
    "uk_calibration_aggregate_admin": ("uk_aggregate_admin", "calibration.end"),
    "uk_export_surface": ("uk_export_surface", "national.end"),
    "uk_take_up_signal": ("uk_take_up_signal", "national.end"),
    "uk_brma_enum_domain": ("uk_enum_domain", "spine.transferred"),
    "uk_local_authority_enum_domain": ("uk_enum_domain", "spine.transferred"),
    "uk_geography_ladder": ("uk_spine_agreement", "spine.transferred"),
    "uk_ons_household_type_enum_domain": ("uk_enum_domain", "spine.assembled"),
    "uk_capital_gains_asset_type_enum_domain": ("uk_enum_domain", "spine.transferred"),
    "uk_council_tax_band_domain": ("uk_enum_domain", "spine.transferred"),
    "uk_uc_deduction_combination_enum_domain": ("uk_enum_domain", "national.end"),
    "uk_student_loan_plan_enum_domain": ("uk_enum_domain", "national.end"),
    "uk_soc2020_major_group_enum_domain": ("uk_enum_domain", "national.end"),
    "uk_soc2020_sub_major_group_enum_domain": ("uk_enum_domain", "national.end"),
    "uk_council_tax_band_domain_terminal": ("uk_enum_domain", "national.end"),
    "uk_calibration_reference_coverage": (
        "uk_calibration_reference_coverage",
        "calibration.end",
    ),
    "uk_target_surface": ("uk_target_surface", "national.end"),
    "uk_target_fit": ("uk_target_fit", "calibration.end"),
    "uk_universal_credit_coverage": ("uk_named_target_fit", "calibration.end"),
    "uk_cgt_projection_entrants": (
        "uk_cgt_projection_entrants",
        "calibration.end",
    ),
    "uk_input_mass_parity": ("uk_input_mass_parity", "national.end"),
    "uk_local_geography_ladder_post_calibration": (
        "uk_spine_agreement",
        "local.end",
    ),
    "uk_local_area_support": ("uk_area_support", "local.end"),
    "uk_local_target_fit": ("uk_target_fit", "local.end"),
    "uk_local_per_family_fit": ("uk_per_family_fit", "local.end"),
    "uk_local_weight_ratio": ("uk_weight_ratio", "local.end"),
    "uk_local_weight_ess": ("uk_weight_ess", "local.end"),
    "uk_high_value_homes_benchmarks": (
        "uk_high_value_home_benchmarks",
        "local_diagnostic.end",
    ),
    "uk_high_value_homes_support": (
        "uk_high_value_home_support",
        "local_diagnostic.end",
    ),
}
_UK_GATE_BATTERY_ENTRY_IDS = frozenset(_UK_GATE_BATTERY_ENTRY_GATES)
#: Spec entry id -> (check, stage) for the entries of the stages one full
#: report leaves out: the household base's (``calibration.household_base``),
#: the national build's feed pin (``national_feed.pin``), the certifier's own
#: (``national_release.final``), the candidate pre-flight's
#: (``local_release.final``) and the promotion parts'
#: (``national_promotion.provenance``, ``national_promotion.current_build``,
#: ``local_promotion.provenance``, ``local_promotion.current_build``).
_UK_CHECK_FILE_ENTRY_GATES = {
    "uk_household_base_spine_checks_passed": (
        "uk_household_base_spine_checks",
        "calibration.household_base",
    ),
    "uk_household_base_roster": (
        "uk_household_base_roster",
        "calibration.household_base",
    ),
    "uk_household_base_national_shape": (
        "uk_household_base_national_shape",
        "calibration.household_base",
    ),
    "uk_household_base_isa_income_contract": (
        "uk_household_base_isa_income_contract",
        "calibration.household_base",
    ),
    "uk_national_area_basis_exclusion_signed": (
        "uk_national_area_basis_exclusion_signed",
        "calibration.household_base",
    ),
    "uk_local_household_base_release_candidate": (
        "uk_household_base_release_candidate",
        "calibration.household_base",
    ),
    "uk_national_ledger_feed_pin": ("uk_ledger_feed_pin", "national_feed.pin"),
    "uk_national_household_base_geography": (
        "uk_household_base_geography",
        "national_release.final",
    ),
    "uk_national_household_base_package": (
        "uk_household_base_package",
        "national_release.final",
    ),
    "uk_national_reform_validation_complete": (
        "uk_reform_validation_complete",
        "national_release.final",
    ),
    "uk_national_no_clone_index": ("uk_no_clone_index", "national_release.final"),
    "uk_national_score_receipt": ("uk_score_receipt", "national_release.final"),
    "uk_local_doctrine": ("uk_local_doctrine", "local_release.final"),
    "uk_local_size_doctrine": ("uk_local_size_doctrine", "local_release.final"),
    "uk_local_measure_resolution": (
        "uk_local_measure_resolution",
        "local_release.final",
    ),
    "uk_local_holdout_record": ("uk_local_holdout_record", "local_release.final"),
    "uk_local_census_uprating": ("uk_local_census_uprating", "local_release.final"),
    "uk_local_measure_exclusions_in_force": (
        "uk_local_measure_exclusions_in_force",
        "local_release.final",
    ),
    "uk_local_household_base_geography": (
        "uk_household_base_geography",
        "local_release.final",
    ),
    "uk_national_build_commit_on_main": (
        "uk_build_commit_on_main",
        "national_promotion.provenance",
    ),
    "uk_national_reference_is_current_build": (
        "uk_reference_is_current_build",
        "national_promotion.provenance",
    ),
    "uk_national_current_build_comparison": (
        "uk_current_build_comparison",
        "national_promotion.current_build",
    ),
    "uk_local_build_commit_on_main": (
        "uk_build_commit_on_main",
        "local_promotion.provenance",
    ),
    "uk_local_current_build_comparison": (
        "uk_current_build_comparison",
        "local_promotion.current_build",
    ),
}
#: Every entry id of ``uk/checks.json``: what a certification record counts
#: and what its parts and exclusions must cover.
_UK_CHECK_FILE_ENTRY_IDS = _UK_GATE_BATTERY_ENTRY_IDS | frozenset(
    _UK_CHECK_FILE_ENTRY_GATES
)
_UK_GATE_BATTERY_DIAGNOSTIC_IDS = frozenset(
    {
        "uk_high_value_homes_benchmarks",
        "uk_high_value_homes_support",
        "uk_stage_lcfs_consumption_decile_fit",
        "uk_stage_property_purchases_take_up_signal",
    }
)
#: The entries whose bindings contribute an evidence digest; their keys are
#: the only ones a schema-5 ``evidence_sha256`` may carry, and each appears
#: exactly when its entry evaluated.
_UK_GATE_BATTERY_EVIDENCE_IDS = frozenset(
    {
        "uk_release_family_build_stages",
        "uk_ledger_compile_parity_incumbent_2025",
        "uk_ledger_compile_parity_local_incumbent_2025",
        "uk_target_surface_local_default_2025",
        "uk_degenerate_release_surface",
        "uk_input_mass_parity",
        "uk_stage_was_wealth_support",
        "uk_stage_was_lisa_support",
        "uk_stage_was_lisa_anchor",
        "uk_stage_property_components",
        "uk_stage_was_wealth_coherence",
        "uk_stage_nts_bus_travel_support",
        "uk_stage_nts_bus_travel_facts",
        "uk_stage_uc_deduction_attributes",
        "uk_stage_lcfs_consumption_support",
        "uk_stage_lcfs_consumption_energy_rake",
        "uk_stage_lcfs_consumption_bus_pricing",
        "uk_stage_lcfs_consumption_road_fuel_incidence",
        "uk_stage_lcfs_consumption_road_fuel_level",
        "uk_stage_lcfs_consumption_recomposed_totals",
        "uk_stage_lcfs_consumption_excise_quantities",
        "uk_stage_lcfs_consumption_gambling_participation",
        "uk_stage_lcfs_consumption_basis",
        "uk_stage_lcfs_consumption_decile_fit",
        "uk_stage_etb_vat_support",
        "uk_stage_etb_services_support",
        "uk_stage_etb_services_support_pricing",
        "uk_stage_frs_hmrc_spine_leaves_signal",
        "uk_stage_frs_annual_income_spells",
        "uk_stage_spi_support_channel_mass",
        "uk_stage_hmrc_spi_income_spine_identity",
        "uk_stage_hmrc_spi_income_spine_hourly_pay",
        "uk_stage_spi_benefit_coherence",
        "uk_stage_uc_take_up",
        "uk_stage_pension_credit_take_up",
        "uk_stage_child_benefit_take_up",
        "uk_stage_cgt_incidence_clone_mass",
        "uk_stage_high_value_home_support_mass",
        "uk_stage_cgt_support_split_mass",
        "uk_stage_cgt_residential_split_mass",
        "uk_stage_spi_income_band_donors_support",
        "uk_stage_hmrc_cgt_gains_spine_summary",
        "uk_stage_hmrc_cgt_asset_type_spine_summary",
        "uk_stage_cgt_incidence_anchor_composition",
        "uk_stage_salary_sacrifice_realization",
        "uk_stage_student_loans_realization",
        "uk_stage_area_home_values_ranking",
        "uk_stage_property_purchases_fit",
        "uk_stage_uc_legacy_closure_take_up_contract",
        "uk_stage_frs_person_draws_apprentices",
        "uk_stage_isa_subscriptions_invariants",
        "uk_stage_isa_subscriptions",
        "uk_stage_company_cars_invariants",
        "uk_stage_spi_employment_shell_fit",
        "uk_stage_aps_occupation_fit",
        "uk_atomic_area_mapping_integrity",
        "uk_spi_copy_area_mapping_integrity",
        "uk_high_value_copy_area_mapping_integrity",
        "uk_copy_area_agreement",
        "uk_council_tax_reduction_within_bill",
        "uk_stage_frs_take_up_signal",
        "uk_stage_frs_person_draws_take_up_signal",
        "uk_stage_property_purchases_take_up_signal",
        "uk_stage_childcare_copy_take_up_signal",
        "uk_stage_age_tail_targets",
        "uk_stage_frs_relationships_composition",
        "uk_cgt_projection_entrants",
    }
)
# The input-mass binding's evidence payload digests the reference build's
# own totals (microcosm#1095), so it differs from cut to cut and is not pinned:
# the entry's details name the build, and its evidence line binds that build's
# totals.
# The degenerate binding's evidence payload digests the resolved exclusion
# records; for a release that must be the committed register, so its digest
# is a vintage pin that moves with every reviewed register edit (the same
# tripwire as the policy digest).
_UK_GATE_BATTERY_DEGENERATE_EVIDENCE_SHA256 = (
    "d0bd6ef71b9c74582d9c022d4bcb81ffbe51e7d6ed6ad9868cda0e771167ca31"
)


# --- UK release certification (microcosm#757 item B5) ----------------------
# The multi-part certification the release-cut producer composes: the spine
# build's battery report, the calibration seam's battery report, and the
# release-cut battery report union to the full declared gate-entry set with
# no gap and no overlap. The data shard cannot
# import the build shard, so the part scopes, phases, and scoped-manifest
# digests are hand-mirrored here and held in lockstep by the build-shard
# sync tests (test_gate_battery_contract_pins). The phase and digest checks
# that _check_uk_gate_battery_report applies to one unfiltered report apply
# here per-certification (the 5413502559 audit's nine refusal points).
_UK_RELEASE_CERTIFICATION_FILE = "release_certification.json"
_UK_RELEASE_CUT_GATE_REPORT_FILE = "release_cut_gates.json"
# The certified national line's constant release id (ruling 2026-08-27):
# ordering and run identity live in the Logbook and versioning, so the id
# stays fixed across cuts. Mirrored from
# microcosm.build.uk_runtime.release_identity.UK_NATIONAL_RELEASE_ID (the
# data shard cannot import the build shard); lockstep-tested.
_UK_NATIONAL_RELEASE_ID = "microcosm-uk-2024-25-national"
_UK_LOCAL_LINE_RELEASE_ID_RE = re.compile(
    r"^microcosm-uk-2024-25-local-k(?P<n>[1-9][0-9]*)$"
)


# The dense joint national + local release (microcosm#762 A18, ruling
# 2026-09-03): the same constant-id approach, published as a non-default
# local-area release, each build into its own folder. Mirrored from
# microcosm.build.uk_runtime.release_identity.UK_DENSE_RELEASE_ID; lockstep-
# tested in test_gate_battery_contract_pins.py.
_UK_DENSE_RELEASE_ID = "microcosm-uk-2024-25-dense"
#: The dense line's published microdata filename; mirrors
#: ``tools/assemble_uk_dense_release_dir.py::_DATASET_FILENAME`` (lockstep test
#: in the build shard's contract-pin suite).
_UK_DENSE_DATASET_FILENAME = "microcosm_uk_2024_25_dense.h5"
_UK_DENSE_GATE_REPORT_FILE = "uk_local_gates.json"
_UK_DENSE_SCORE_RECEIPT_FILE = "score_vs_incumbent.json"
_UK_DENSE_SOURCE_COVERAGE_FILE = "uk_source_coverage.json"
_UK_DENSE_NAMESPACE = "uk_dense"
_UK_DENSE_REQUIRED_RELEASE_FILES = (
    "build_manifest.json",
    "release_manifest.json",
    "calibration_diagnostics.json",
    "gate_summary.json",
    _UK_DENSE_SOURCE_COVERAGE_FILE,
    _UK_DENSE_GATE_REPORT_FILE,
    "rowwise_candidate_manifest.json",
    "source_calibration_diagnostics.json",
    "sha256sums.txt",
)
# The incumbent comparison is an opt-in diagnostic (microcosm#1301): a dense
# release ships these three files all together or not at all, and its
# manifest says which (the ``no_incumbent_comparison`` or
# ``incumbent_surface_diagnostic`` limitation). Literals, because the surface
# file's own constant is defined with its assessment further down.
_UK_DENSE_INCUMBENT_FILES = (
    _UK_DENSE_SCORE_RECEIPT_FILE,
    "incumbent_surface_evaluation.json",
    "incumbent_manifest.json",
)
# The local battery's entries (the ``local`` part of uk/checks.json) and
# its part digests, mirrored and lockstep-tested against the live part
# manifest.
_UK_DENSE_GATE_ENTRY_IDS = frozenset(
    {
        "uk_local_area_support",
        "uk_local_geography_ladder_post_calibration",
        "uk_local_per_family_fit",
        "uk_local_target_fit",
        "uk_local_weight_ess",
        "uk_local_weight_ratio",
    }
)
_UK_DENSE_RELEASE_BLOCKING_IDS = _UK_DENSE_GATE_ENTRY_IDS
_UK_DENSE_GATE_PHASES = ("local.end",)
_UK_DENSE_GATE_DIGESTS = {
    "gates_manifest_sha256": "5b0241cec247a8924a6e379c6d864605858c1a928b16900a2eee902042471b3a",
    "policy_sha256": "207209d5b3c7caae2a7cdc618272568773d209c846725e7e866435e3d1c9357c",
    "spec_fingerprint": "ce54815c18e9c9d2f26e42ce5371bc2d6821ddb0900ff12d9853de67bef7a3eb",
}
_UK_DENSE_SOURCE_COVERAGE_KEYS = (
    "spine",
    "ledger_artifact",
    "geography_ladder",
    "incumbent",
    "doctrine",
    "measure_exclusions",
    "signed_deferrals",
    "holdout",
    "uprating",
    "size",
)
# The gates whose reviewed exclusions a dense release names, one
# ``reviewed_exclusion:<gate>:<name>`` limitation each, with the names recorded
# in the coverage's ``signed_deferrals.reviewed_exclusions`` (microcosm#1301).
# The assembler (tools/assemble_uk_dense_release_dir.py) imports this tuple,
# and so does the build's candidate manifest projection
# (uk_runtime/graph_terminal.py), which records the names each gate stood on
# under ``reviewed_exclusions_stood_on`` for the contract to hold them to.
_UK_DENSE_SIGNED_EXCLUSION_GATES = (
    "uk_target_fit",
    "uk_local_target_fit",
    "uk_input_mass_parity",
)
# The canonical release-dir filenames of the evidence the certification
# records (tools/assemble_uk_release_dir.py copies each byte-for-byte).
# Validation binds every local file to its recorded digest, and the release
# manifest must list each with its own: a certification whose evidence was
# removed or rewritten must refuse, not validate around the gap.
_UK_CERTIFICATION_PART_EVIDENCE_FILES: Mapping[str, str] = {
    "spine": "spine_gates.json",
    "calibration_seam": "terminal_gates.json",
    "release_cut": "release_cut_gates.json",
}
#: The head-to-head receipt against the cut's reference, the current
#: national build (microcosm#1095); certification schema 1 named
#: ``score_vs_enhanced_frs.json``, a strict score against the enhanced FRS.
#: Only new builds are validated (the assemblers call this contract), at the
#: spec they are assembled under, so schema 1 has no path here.
_UK_CERTIFICATION_SCORE_RECEIPT_FILE = "score_vs_reference.json"
#: HMRC's ready-reckoner changes scored on the candidate
#: (``microcosm.build.uk_runtime.reform_validation``), which certification
#: schema 4 checked and records by digest.
_UK_CERTIFICATION_REFORM_VALIDATION_FILE = "reform_validation.json"
_UK_CERTIFICATION_REFORM_VALIDATION_FIELDS = frozenset(
    {"filename", "sha256", "reform_ids"}
)
#: Schema 4 adds ``reform_validation``; schema 3 dropped schema 2's
#: HMAC-SHA256 ``attestation`` block. Only new builds are validated, so
#: earlier schemas have no path here.
_UK_RELEASE_CERTIFICATION_SCHEMA_VERSION = 4
_UK_CERTIFICATION_REFERENCE_FIELDS = frozenset(
    {"release", "build", "filename", "sha256", "built_with_model_package", "selection"}
)
#: How a cut chose its reference: the national line's current build, or a
#: listed build pinned for a line with none (microcosm#1095).
_UK_CERTIFICATION_REFERENCE_SELECTIONS = frozenset({"current", "pinned"})
_UK_RELEASE_CERTIFICATION_KIND = "uk_release_certification"
_UK_CERTIFICATION_SINCE_BASELINE_FIELDS = frozenset(
    {
        "baseline",
        "restarted_from",
        "input_mass_ratios",
        "input_mass_left",
        "baseline_inputs",
        "inputs_dropped",
    }
)
#: Mirrors of microcosm-build's ``UK_NATIONAL_SINCE_BASELINE_ORIGIN`` (where
#: the national record of change since the baseline starts; a chain that
#: starts elsewhere has restarted) and ``UK_SINCE_BASELINE_LEFT_REASONS``
#: (why a column leaves that record), from round 2 of the review of
#: microcosm#1574.
_UK_NATIONAL_SINCE_BASELINE_ORIGIN = (
    f"{_UK_NATIONAL_RELEASE_ID}@uk-frs-calibration-attempt-20261107T020434Z-eeb6093e"
)
_UK_SINCE_BASELINE_LEFT_REASONS = ("absent", "zero_reference_total", "thin")


def _check_uk_certification_since_baseline(
    since: object, *, file: str, failures: list[str], field: str = "since_baseline"
) -> None:
    """The certification's record of change since a fixed national baseline.

    ``field`` names it in the messages: ``since_baseline`` in a UK
    certification, ``uk.since_baseline`` in the shared record.
    """

    if not isinstance(since, Mapping) or set(since) != (
        _UK_CERTIFICATION_SINCE_BASELINE_FIELDS
    ):
        failures.append(
            f"{file} {field} must record exactly "
            f"{sorted(_UK_CERTIFICATION_SINCE_BASELINE_FIELDS)}."
        )
        return
    baseline = since.get("baseline")
    ratios = since.get("input_mass_ratios")
    left = since.get("input_mass_left")
    inputs = since.get("baseline_inputs")
    dropped = since.get("inputs_dropped")
    names_ok = all(
        isinstance(names, list)
        and all(isinstance(name, str) and name for name in names)
        for names in (inputs, dropped)
    )

    def national_build(label: object) -> bool:
        return (
            isinstance(label, str)
            and label.startswith(f"{_UK_NATIONAL_RELEASE_ID}@")
            and label != f"{_UK_NATIONAL_RELEASE_ID}@"
        )

    def ratio(value: object) -> bool:
        return (
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(float(value))
            and float(value) >= 0.0
        )

    if (
        not national_build(baseline)
        or not isinstance(ratios, Mapping)
        or not all(ratio(value) for value in ratios.values())
        or not isinstance(left, Mapping)
        or not all(
            isinstance(entry, Mapping)
            and set(entry) == {"reason", "last_ratio", "last_build"}
            and entry["reason"] in _UK_SINCE_BASELINE_LEFT_REASONS
            and ratio(entry["last_ratio"])
            and national_build(entry["last_build"])
            and column not in ratios
            for column, entry in left.items()
        )
        or not names_ok
        or not set(dropped) <= set(inputs)
    ):
        failures.append(
            f"{file} {field} must name a national baseline build, a "
            "finite non-negative ratio per column, each column that left the "
            "chain with its reason, last ratio and last national build, and "
            "the baseline's inputs with those this build no longer carries."
        )
        return
    # A chain that starts anywhere but the line's origin has restarted, and
    # says so (round 2 of the review of microcosm#1574).
    expected = (
        None
        if baseline == _UK_NATIONAL_SINCE_BASELINE_ORIGIN
        else _UK_NATIONAL_SINCE_BASELINE_ORIGIN
    )
    if since.get("restarted_from") != expected:
        failures.append(
            f"{file} {field} must record restarted_from {expected!r}: "
            f"the national chain starts at {_UK_NATIONAL_SINCE_BASELINE_ORIGIN}, "
            "and one that starts at another build has restarted."
        )


_UK_CERTIFICATION_EXCLUDED_GATE_IDS = frozenset(
    {
        "uk_local_geography_ladder_post_calibration",
        "uk_local_area_support",
        "uk_local_target_fit",
        "uk_local_per_family_fit",
        "uk_local_weight_ratio",
        "uk_local_weight_ess",
        "uk_high_value_homes_benchmarks",
        "uk_high_value_homes_support",
        # The candidate pre-flight's checks (local_release).
        "uk_local_doctrine",
        "uk_local_size_doctrine",
        "uk_local_measure_resolution",
        "uk_local_holdout_record",
        "uk_local_census_uprating",
        "uk_local_measure_exclusions_in_force",
        "uk_local_household_base_geography",
        # The certifier's own checks, decided in their own part file
        # (national_release).
        "uk_national_household_base_geography",
        "uk_national_household_base_package",
        "uk_national_reform_validation_complete",
        "uk_national_no_clone_index",
        "uk_national_score_receipt",
        # The national build's feed pin, decided in its own part file
        # (national_feed), which --allow-unpinned-feed waives.
        "uk_national_ledger_feed_pin",
        # The promotion parts' checks, which run when a build is verified,
        # after its certification.
        "uk_national_build_commit_on_main",
        "uk_national_reference_is_current_build",
        "uk_national_current_build_comparison",
        "uk_local_build_commit_on_main",
        "uk_local_current_build_comparison",
    }
)
_UK_CERTIFICATION_PART_PHASES: Mapping[str, tuple[str, ...]] = {
    "spine": ("spine.assembled", "spine.transferred"),
    "calibration_seam": ("calibration.household_base", "calibration.end"),
    "release_cut": ("national.preflight", "national.end"),
}
_UK_CERTIFICATION_PART_SCOPES: Mapping[str, frozenset[str]] = {
    "spine": frozenset(
        {
            "uk_atomic_area_mapping_integrity",
            "uk_brma_enum_domain",
            "uk_capital_gains_asset_type_enum_domain",
            "uk_copy_area_agreement",
            "uk_council_tax_band_domain",
            "uk_council_tax_reduction_within_bill",
            "uk_geography_ladder",
            "uk_high_value_copy_area_mapping_integrity",
            "uk_local_authority_enum_domain",
            "uk_ons_household_type_enum_domain",
            "uk_spi_copy_area_mapping_integrity",
            "uk_stage_age_tail_targets",
            "uk_stage_cgt_support_split_mass",
            "uk_stage_cgt_residential_split_mass",
            "uk_stage_cgt_incidence_anchor_composition",
            "uk_stage_child_benefit_take_up",
            "uk_stage_spi_income_band_donors_support",
            "uk_stage_cgt_incidence_clone_mass",
            "uk_stage_etb_services_support",
            "uk_stage_etb_services_support_pricing",
            "uk_stage_etb_vat_support",
            "uk_stage_frs_hmrc_spine_leaves_signal",
            "uk_stage_frs_annual_income_spells",
            "uk_stage_frs_person_draws_apprentices",
            "uk_stage_frs_take_up_signal",
            "uk_stage_frs_person_draws_take_up_signal",
            "uk_stage_property_purchases_take_up_signal",
            "uk_stage_childcare_copy_take_up_signal",
            "uk_stage_frs_relationships_composition",
            "uk_stage_high_value_home_support_mass",
            "uk_stage_hmrc_cgt_asset_type_spine_summary",
            "uk_stage_hmrc_cgt_gains_spine_summary",
            "uk_stage_hmrc_spi_income_spine_hourly_pay",
            "uk_stage_hmrc_spi_income_spine_identity",
            "uk_stage_isa_subscriptions",
            "uk_stage_isa_subscriptions_invariants",
            "uk_stage_company_cars_invariants",
            "uk_stage_spi_employment_shell_fit",
            "uk_stage_aps_occupation_fit",
            "uk_stage_lcfs_consumption_basis",
            "uk_stage_lcfs_consumption_decile_fit",
            "uk_stage_lcfs_consumption_bus_pricing",
            "uk_stage_lcfs_consumption_energy_rake",
            "uk_stage_lcfs_consumption_excise_quantities",
            "uk_stage_lcfs_consumption_gambling_participation",
            "uk_stage_lcfs_consumption_recomposed_totals",
            "uk_stage_lcfs_consumption_road_fuel_incidence",
            "uk_stage_lcfs_consumption_road_fuel_level",
            "uk_stage_lcfs_consumption_support",
            "uk_stage_nts_bus_travel_facts",
            "uk_stage_nts_bus_travel_support",
            "uk_stage_pension_credit_take_up",
            "uk_stage_property_components",
            "uk_stage_property_purchases_fit",
            "uk_stage_area_home_values_ranking",
            "uk_stage_salary_sacrifice_realization",
            "uk_stage_spi_benefit_coherence",
            "uk_stage_spi_support_channel_mass",
            "uk_stage_student_loans_realization",
            "uk_stage_uc_deduction_attributes",
            "uk_stage_uc_legacy_closure_take_up_contract",
            "uk_stage_uc_take_up",
            "uk_stage_was_lisa_anchor",
            "uk_stage_was_lisa_support",
            "uk_stage_was_wealth_coherence",
            "uk_stage_was_wealth_support",
        }
    ),
    "calibration_seam": frozenset(
        {
            "uk_household_base_spine_checks_passed",
            "uk_household_base_roster",
            "uk_household_base_national_shape",
            "uk_household_base_isa_income_contract",
            "uk_national_area_basis_exclusion_signed",
            "uk_local_household_base_release_candidate",
            "uk_calibration_aggregate_admin",
            "uk_calibration_reference_coverage",
            "uk_cgt_projection_entrants",
            "uk_target_fit",
            "uk_universal_credit_coverage",
            "uk_weight_ess",
            "uk_weight_ratio",
            "uk_zero_weight_strata",
        }
    ),
    "release_cut": frozenset(
        {
            "uk_aggregate_admin",
            "uk_degenerate_release_surface",
            "uk_export_surface",
            "uk_input_mass_parity",
            "uk_ledger_compile_parity_incumbent_2025",
            "uk_ledger_compile_parity_local_incumbent_2025",
            "uk_target_surface_local_default_2025",
            "uk_nonnegative_columns",
            "uk_uc_capital_coherence",
            "uk_uc_deduction_combination_enum_domain",
            "uk_release_family_build_stages",
            "uk_release_input_coverage",
            "uk_release_input_coverage_manifest_current",
            "uk_student_loan_plan_enum_domain",
            "uk_soc2020_major_group_enum_domain",
            "uk_soc2020_sub_major_group_enum_domain",
            "uk_council_tax_band_domain_terminal",
            "uk_support",
            "uk_take_up_signal",
            "uk_target_surface",
            "uk_weights_audit",
        }
    ),
}
_UK_CERTIFICATION_PART_DIGESTS: Mapping[str, Mapping[str, str]] = {
    "spine": {
        "gates_manifest_sha256": (
            "f9438543decb380bd93ac21b15c475d5cee54281ef2330941201a5ca003c649f"
        ),
        "policy_sha256": (
            "2243ade119cbc7e20684b1a87499a8f10bc38ab33d2b6f88155322f3559bef36"
        ),
    },
    "calibration_seam": {
        "gates_manifest_sha256": (
            "f0020105c2bc60aeb17bc22e1f114a68569007be392827e53349c97a35a103ed"
        ),
        "policy_sha256": (
            "2f964d856bccab5fad366b36967d43562a5697588123ff9133bbf1017421b181"
        ),
    },
    "release_cut": {
        "gates_manifest_sha256": (
            "adf3f498006c2dc47f22365a4e68d9073ab7c917b228339573bdeb75e064c9a0"
        ),
        "policy_sha256": (
            "d89e5c0e5b1bf2b923bf88265c1a126510ef38e9e365fca87d82e7558e6194f8"
        ),
    },
}
_UK_CERTIFICATION_REQUIRED_FIELDS = frozenset(
    {
        "schema_version",
        "kind",
        "country",
        "release_id",
        "candidate",
        # The spine whose stage receipts the release cut measured, bound by
        # the certifier to the parent the calibration recorded.
        "parent_spine",
        # The current national build the cut was compared with.
        "reference",
        # The change since a fixed baseline, chained across cuts.
        "since_baseline",
        "parts",
        "spec",
        "doctrine",
        "diagnostics_sha256",
        "score_receipt",
        # The reform validation the certification checked (schema 4).
        "reform_validation",
        "exclusions_evaluated_on",
        "shippable",
    }
)


def required_release_files(release_id: str) -> tuple[str, ...]:
    """Files required for a release id's country-specific contract."""
    if is_us_release(release_id):
        return (*REQUIRED_RELEASE_FILES, US_SOURCE_COVERAGE_DIAGNOSTICS_FILE)
    if _is_uk_exact_k_release_id(release_id):
        return (*REQUIRED_RELEASE_FILES, _UK_TERMINAL_GATE_REPORT_FILE)
    if release_id == _UK_NATIONAL_RELEASE_ID:
        # The certified national line ships its composed verdict: the
        # shippability claim lives only in the certification, so a national
        # release without one is refused at the required-files layer, not
        # just when part artifacts happen to be present.
        return (*REQUIRED_RELEASE_FILES, _UK_RELEASE_CERTIFICATION_FILE)
    if is_be_release(release_id):
        return BE_REQUIRED_RELEASE_FILES
    return REQUIRED_RELEASE_FILES


class ReleaseContractError(ValueError):
    """A release directory violates the release contract.

    Attributes:
        failures: Every contract violation found, each a self-contained
            human-readable sentence naming the file and field at fault.
    """

    def __init__(self, release_dir: Path, failures: list[str]) -> None:
        self.failures = list(failures)
        bullet_list = "\n".join(f"  - {failure}" for failure in self.failures)
        super().__init__(
            f"Release directory {release_dir} violates the release contract "
            f"({len(self.failures)} failure(s)):\n{bullet_list}"
        )


def _load_json(path: Path, failures: list[str]) -> Mapping | None:
    try:
        loaded = json.loads(
            path.read_text(),
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        failures.append(f"{path.name} is not valid JSON: {exc}.")
        return None
    if not isinstance(loaded, Mapping):
        failures.append(
            f"{path.name} must be a JSON object, got {type(loaded).__name__}."
        )
        return None
    return loaded


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    """Hash JSON exactly as the UK gate aggregator's attestation does."""

    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"non-standard JSON constant {token}")


def _check_sha256_field(
    *,
    filename: str,
    owner: str,
    value: object,
    failures: list[str],
) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        failures.append(f"{filename} {owner} must be a 64-character lowercase sha256.")


def _check_target_surface_ref(
    surface: object,
    *,
    filename: str,
    owner: str,
    failures: list[str],
) -> None:
    if not isinstance(surface, Mapping):
        failures.append(f"{filename} is missing {owner} target_surface object.")
        return
    _check_sha256_field(
        filename=filename,
        owner=f"{owner}.target_surface.sha256",
        value=surface.get("sha256"),
        failures=failures,
    )
    n_targets = surface.get("n_targets")
    if not isinstance(n_targets, int) or n_targets <= 0:
        failures.append(f"{filename} {owner}.target_surface.n_targets must be > 0.")


def _check_target_registry_ref(
    registry: object,
    *,
    filename: str,
    owner: str,
    failures: list[str],
) -> None:
    if not isinstance(registry, Mapping):
        failures.append(f"{filename} is missing {owner} target_registry object.")
        return
    if not registry.get("version"):
        failures.append(f"{filename} {owner}.target_registry.version is required.")
    n_specs = registry.get("n_specs")
    if not isinstance(n_specs, int) or n_specs <= 0:
        failures.append(f"{filename} {owner}.target_registry.n_specs must be > 0.")


def _check_base_pool_not_denied(manifest: Mapping, failures: list[str]) -> None:
    """A release assembled from a denied pool may not be published, however it
    reached the release directory (microcosm#856)."""

    base_pool = manifest.get("base_pool")
    if not isinstance(base_pool, Mapping):
        return
    match = denied_pool_publication_for(
        publication_run_id=base_pool.get("publication_run_id"),
        manifest_sha256=base_pool.get("manifest_sha256"),
        pool_h5_sha256=base_pool.get("pool_h5_sha256"),
        content_identity_sha256=base_pool.get("content_identity_sha256"),
    )
    if match is not None:
        run_id, denied, how = match
        failures.append(
            f"build_manifest.json base_pool is denied publication {run_id!r} "
            f"(matched by {how}; release_id {denied.release_id!r}) and cannot be "
            f"published. Reason: {denied.reason}. Reference: {denied.reference}."
        )


def _check_build_folder_identity(
    manifest: Mapping, release_id: str, *, filename: str, failures: list[str]
) -> None:
    """A build-folder manifest names its release and its build, and only so.

    The release is the release directory's name, and the build is a name the
    emitter accepts for a folder. The fields that named the build before the
    layout (:data:`RETIRED_BUILD_FIELDS`) must be gone.
    """
    release = manifest.get("release")
    if release != release_id:
        failures.append(
            f"{filename} 'release' is {release!r} but the release directory is "
            f"named {release_id!r}."
        )
    build = manifest.get("build")
    if not isinstance(build, str) or _SAFE_IDENTIFIER_RE.fullmatch(build) is None:
        failures.append(
            f"{filename} 'build' must be the build's name, matching "
            f"{_SAFE_IDENTIFIER_RE.pattern}; got {build!r}."
        )
    for field in RETIRED_BUILD_FIELDS:
        if field in manifest:
            failures.append(
                f"{filename} carries {field!r}; a build-folder manifest names "
                "its build only as 'build', and the build has no tag."
            )


def _check_build_folder_builds_agree(
    build_manifest: Mapping | None,
    release_manifest: Mapping | None,
    failures: list[str],
) -> None:
    """Both manifests of a build folder name the same build."""
    if build_manifest is None or release_manifest is None:
        return
    builds = (build_manifest.get("build"), release_manifest.get("build"))
    if all(isinstance(build, str) for build in builds) and builds[0] != builds[1]:
        failures.append(
            "build_manifest.json and release_manifest.json name different "
            f"builds ({builds[0]!r} and {builds[1]!r})."
        )


def _is_bare_file_name(path: str) -> bool:
    return bool(path) and path not in {".", ".."} and not set(path) & {"/", "\\"}


def _check_build_folder_release_details(
    manifest: Mapping,
    release_id: str,
    failures: list[str],
    *,
    compatible_packages: bool = True,
) -> None:
    """``built_at`` and the built-with packages, at the manifest's top level.

    With ``compatible_packages`` the compatibility lists must also include
    the built-with versions, as the national contract has always required.
    The local-area contract never checked them, and still does not. A build
    of a BE release, in either role, runs on no PolicyEngine package and
    records its engines in its build manifest instead (:func:`_check_be_engines`),
    so its PolicyEngine records are checked only when it carries them.
    """
    built_at = manifest.get("built_at")
    if not isinstance(built_at, str) or not built_at:
        failures.append(
            "release_manifest.json 'built_at' must be the time the build was made."
        )
    built_with_core_package = manifest.get("built_with_core_package")
    built_with_model_package = manifest.get("built_with_model_package")
    model_package = _expected_model_package(release_id)
    policyengine_records_optional = is_be_release(release_id)

    def record_is_checked(field: str) -> bool:
        return not policyengine_records_optional or field in manifest

    if record_is_checked("built_with_core_package"):
        _check_release_manifest_package(
            built_with_core_package,
            field="built_with_core_package",
            expected_name="policyengine-core",
            failures=failures,
        )
    if record_is_checked("built_with_model_package"):
        _check_release_manifest_package(
            built_with_model_package,
            field="built_with_model_package",
            expected_name=model_package,
            failures=failures,
        )
    if not compatible_packages:
        return
    if record_is_checked("compatible_core_packages"):
        _check_compatible_package_entries(
            manifest.get("compatible_core_packages"),
            field="compatible_core_packages",
            expected_name="policyengine-core",
            built_with_package=built_with_core_package,
            built_with_field="built_with_core_package",
            failures=failures,
        )
    _check_compatible_package_entries(
        manifest.get("compatible_model_packages"),
        field="compatible_model_packages",
        expected_name=model_package,
        built_with_package=built_with_model_package,
        built_with_field="built_with_model_package",
        failures=failures,
    )


def _check_build_folder_artifacts(artifacts: Mapping, failures: list[str]) -> None:
    """Each file of a build folder: its role, a bare name and no revision."""
    for key, entry in artifacts.items():
        if not isinstance(entry, Mapping):
            failures.append(
                f"release_manifest.json artifact {key!r} must be an object."
            )
            continue
        for field in ("kind", "path", "repo_id", "sha256", "role"):
            if not entry.get(field):
                failures.append(
                    f"release_manifest.json artifact {key!r} is missing {field!r}."
                )
        if "revision" in entry:
            failures.append(
                f"release_manifest.json artifact {key!r} pins revision "
                f"{entry['revision']!r}; a build folder's files are found through "
                "releases.json, and the build has no tag."
            )
        path = entry.get("path")
        if isinstance(path, str) and path and not _is_bare_file_name(path):
            failures.append(
                f"release_manifest.json artifact {key!r} path {path!r} must be a "
                "bare file name in the build's folder."
            )
        if (
            entry.get("kind") == ORRERY_INPUT_ARTIFACT_KIND
            and orrery_input_role(path) is None
        ):
            failures.append(
                f"release_manifest.json artifact {key!r} is an Orrery input, but "
                f"its file {path!r} is not graph.schema.json, graph.execution.json "
                "or an upstream-<sha256>.json file."
            )
        role = entry.get("role")
        expected_role = release_artifact_role(str(key), entry.get("kind"), path)
        if role and role != expected_role:
            failures.append(
                f"release_manifest.json artifact {key!r} role is {role!r}, not "
                f"{expected_role!r}."
            )
        if isinstance(role, str) and _ROLE_IDENTIFIER_RE.fullmatch(role) is None:
            failures.append(
                f"release_manifest.json artifact {key!r} role {role!r} must match "
                f"{_ROLE_IDENTIFIER_RE.pattern}."
            )
        _check_sha256_field(
            filename="release_manifest.json",
            owner=f"artifact {key!r}.sha256",
            value=entry.get("sha256"),
            failures=failures,
        )


def _check_build_manifest(
    manifest: Mapping, release_id: str, failures: list[str]
) -> None:
    _check_base_pool_not_denied(manifest, failures)
    if publishes_to_build_folder(release_id):
        _check_build_folder_identity(
            manifest, release_id, filename="build_manifest.json", failures=failures
        )
    else:
        build_id = manifest.get("build_id")
        if not build_id:
            failures.append("build_manifest.json is missing 'build_id'.")
        elif build_id != release_id:
            failures.append(
                f"build_manifest.json 'build_id' is {build_id!r} but the release "
                f"directory is named {release_id!r}; the directory name IS the "
                f"build id."
            )
    code = manifest.get("code")
    if not isinstance(code, Mapping):
        failures.append(
            "build_manifest.json is missing the 'code' object (repository, "
            "git_commit, git_dirty)."
        )
    else:
        if not code.get("repository"):
            failures.append("build_manifest.json 'code.repository' is required.")
        git_commit = code.get("git_commit")
        if not isinstance(git_commit, str) or not _GIT_COMMIT_RE.fullmatch(git_commit):
            failures.append(
                "build_manifest.json 'code.git_commit' must be a full "
                "40-character lowercase git commit."
            )
        if code.get("git_dirty") is not False:
            failures.append(
                "build_manifest.json 'code.git_dirty' must be false for a "
                "publishable release."
            )
        build_sha = manifest.get("build_sha")
        if isinstance(build_sha, str) and isinstance(git_commit, str):
            if not git_commit.startswith(build_sha):
                failures.append(
                    "build_manifest.json 'build_sha' must be a prefix of "
                    "'code.git_commit'."
                )
    runtime = manifest.get("runtime")
    if not isinstance(runtime, Mapping):
        failures.append(
            "build_manifest.json is missing the 'runtime' object "
            "(Python and package versions used for target materialization)."
        )
    else:
        # A BE build runs on the Axiom rules engine and EUROMOD, not on
        # PolicyEngine packages, so it records its engines instead
        # (_check_be_engines); a policyengine-core version it does record is
        # checked as any other build's is.
        required_packages = ["python"]
        if not is_be_release(release_id) or "policyengine-core" in runtime:
            required_packages.append("policyengine-core")
        model_package = _expected_model_package(release_id)
        if model_package is not None:
            required_packages.append(model_package)
        for package in required_packages:
            value = runtime.get(package)
            if not value or value in {"not-installed", "unknown"}:
                failures.append(
                    f"build_manifest.json 'runtime.{package}' must be a resolved "
                    "version, not missing or unknown."
                )
    if is_be_release(release_id):
        _check_be_engines(manifest, failures)
    dataset = manifest.get("dataset")
    if not isinstance(dataset, Mapping):
        failures.append("build_manifest.json is missing the 'dataset' object.")
    else:
        if not dataset.get("filename"):
            failures.append("build_manifest.json 'dataset' is missing 'filename'.")
        _check_sha256_field(
            filename="build_manifest.json",
            owner="'dataset.sha256'",
            value=dataset.get("sha256"),
            failures=failures,
        )
    calibration = manifest.get("calibration")
    if not isinstance(calibration, Mapping):
        failures.append("build_manifest.json is missing the 'calibration' object.")
    else:
        if not calibration.get("filename"):
            failures.append("build_manifest.json 'calibration.filename' is required.")
        _check_sha256_field(
            filename="build_manifest.json",
            owner="'calibration.sha256'",
            value=calibration.get("sha256"),
            failures=failures,
        )
        _check_target_surface_ref(
            calibration.get("target_surface"),
            filename="build_manifest.json",
            owner="'calibration'",
            failures=failures,
        )
        _check_target_registry_ref(
            calibration.get("target_registry"),
            filename="build_manifest.json",
            owner="'calibration'",
            failures=failures,
        )
    gates = manifest.get("gates")
    if not isinstance(gates, Mapping):
        failures.append(
            "build_manifest.json is missing the 'gates' object (the "
            "acceptance-gate verdicts are the point of the manifest)."
        )
    if _is_uk_exact_k_release_id(release_id):
        _check_uk_terminal_build_manifest(manifest, failures)
    _check_uk_exact_k_manifest_fields(
        manifest,
        release_id,
        filename="build_manifest.json",
        count_fields=("n_records",),
        failures=failures,
    )


def _check_uk_terminal_build_manifest(
    manifest: Mapping,
    failures: list[str],
) -> None:
    """Require exact-k UK builds to bind gate evidence and the report bytes."""

    evidence = manifest.get("terminal_gate_evidence")
    if not isinstance(evidence, Mapping):
        failures.append(
            "build_manifest.json canonical UK releases require a "
            "'terminal_gate_evidence' object."
        )
    else:
        # Two evidence vocabularies, never mixed: the legacy aggregator keys
        # by evidence stage (release_dataset always present); the gate
        # battery keys by evidence-bearing spec entry id. The report checker
        # for the matching schema holds the manifest and the report equal.
        stages = set(map(str, evidence))
        if stages and stages <= _UK_GATE_BATTERY_EVIDENCE_IDS:
            pass  # battery vocabulary; membership is entry-conditional
        else:
            missing = sorted({"release_dataset"} - stages)
            unexpected = sorted(
                str(stage)
                for stage in stages
                - _UK_TERMINAL_EVIDENCE_STAGES
                - _UK_GATE_BATTERY_EVIDENCE_IDS
            )
            mixed = sorted(stages & _UK_GATE_BATTERY_EVIDENCE_IDS)
            if missing:
                failures.append(
                    "build_manifest.json terminal_gate_evidence is missing "
                    f"always-applicable stage(s): {missing}."
                )
            if unexpected:
                failures.append(
                    "build_manifest.json terminal_gate_evidence has unknown "
                    f"stage(s): {unexpected}."
                )
            if mixed:
                legacy_seen = sorted(stages & _UK_TERMINAL_EVIDENCE_STAGES)
                failures.append(
                    "build_manifest.json terminal_gate_evidence mixes the "
                    f"legacy stage vocabulary {legacy_seen} with battery "
                    f"entry ids {mixed}; one build produces one report under "
                    "one schema, so a manifest never straddles the two."
                )
        for stage, digest in evidence.items():
            _check_sha256_field(
                filename="build_manifest.json",
                owner=f"terminal_gate_evidence[{stage!r}]",
                value=digest,
                failures=failures,
            )

    gates = manifest.get("gates")
    terminal = gates.get("uk_terminal") if isinstance(gates, Mapping) else None
    if not isinstance(terminal, Mapping):
        failures.append(
            "build_manifest.json canonical UK gates must include an "
            "'uk_terminal' report pointer."
        )
        return
    if terminal.get("passed") is not True:
        failures.append("build_manifest.json gates.uk_terminal.passed must be true.")
    if terminal.get("path") != _UK_TERMINAL_GATE_REPORT_FILE:
        failures.append(
            "build_manifest.json gates.uk_terminal.path must be "
            f"{_UK_TERMINAL_GATE_REPORT_FILE!r}."
        )
    _check_sha256_field(
        filename="build_manifest.json",
        owner="gates.uk_terminal.sha256",
        value=terminal.get("sha256"),
        failures=failures,
    )


def _check_release_manifest(
    manifest: Mapping,
    release_id: str,
    failures: list[str],
    *,
    expected_schema_version: object = RELEASE_MANIFEST_SCHEMA_VERSION,
    annual_revision: str | None = None,
) -> None:
    schema_version = manifest.get("schema_version")
    if schema_version is None:
        failures.append(
            "release_manifest.json has no 'schema_version'; unversioned "
            "manifests (the 1abddeb-era shape) are not publishable."
        )
    elif schema_version != expected_schema_version:
        failures.append(
            f"release_manifest.json 'schema_version' is {schema_version!r}; "
            f"this library publishes version "
            f"{expected_schema_version!r}."
        )
    build_folder = publishes_to_build_folder(release_id)
    build = manifest.get("build")
    if build_folder:
        _check_build_folder_identity(
            manifest, release_id, filename="release_manifest.json", failures=failures
        )
        _check_build_folder_release_details(manifest, release_id, failures)
    elif not isinstance(build, Mapping) or not build.get("build_id"):
        failures.append("release_manifest.json is missing 'build.build_id'.")
    elif build["build_id"] != release_id:
        failures.append(
            f"release_manifest.json 'build.build_id' is "
            f"{build['build_id']!r} but the release directory is named "
            f"{release_id!r}."
        )
    _check_uk_release_identity(manifest, release_id, failures)
    if not build_folder and isinstance(build, Mapping):
        built_with_core_package = build.get("built_with_core_package")
        built_with_model_package = build.get("built_with_model_package")
        _check_release_manifest_package(
            built_with_core_package,
            field="build.built_with_core_package",
            expected_name="policyengine-core",
            failures=failures,
        )
        _check_release_manifest_package(
            built_with_model_package,
            field="build.built_with_model_package",
            expected_name=_expected_model_package(release_id),
            failures=failures,
        )
        _check_compatible_package_entries(
            manifest.get("compatible_core_packages"),
            field="compatible_core_packages",
            expected_name="policyengine-core",
            built_with_package=built_with_core_package,
            failures=failures,
        )
        _check_compatible_package_entries(
            manifest.get("compatible_model_packages"),
            field="compatible_model_packages",
            expected_name=_expected_model_package(release_id),
            built_with_package=built_with_model_package,
            failures=failures,
        )
    data_package = manifest.get("data_package")
    _check_release_manifest_package(
        data_package,
        field="data_package",
        # Legacy releases were recorded under the pre-rename package name.
        expected_name=("microcosm-data", "populace-data"),
        failures=failures,
    )
    default_datasets = manifest.get("default_datasets")
    if not isinstance(default_datasets, Mapping):
        failures.append(
            "release_manifest.json is missing the 'default_datasets' object."
        )
    elif not default_datasets.get("national"):
        failures.append(
            "release_manifest.json 'default_datasets.national' is required."
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping) or not artifacts:
        failures.append(
            "release_manifest.json must declare a non-empty 'artifacts' mapping."
        )
    elif build_folder:
        _check_calibration_diagnostics_declaration(manifest, artifacts, failures)
        _check_build_folder_artifacts(artifacts, failures)
        _check_default_dataset_artifact(default_datasets, artifacts, failures)
        if is_us_release(release_id):
            _check_us_release_artifacts(manifest, artifacts, failures)
            _check_us_release_dataset_file(
                artifacts, release_id, failures, manifest=manifest
            )
        if is_be_release(release_id):
            _check_be_release_artifacts(manifest, failures)
    else:
        _check_calibration_diagnostics_declaration(manifest, artifacts, failures)
        for key, entry in artifacts.items():
            if not isinstance(entry, Mapping):
                failures.append(
                    f"release_manifest.json artifact {key!r} must be an object."
                )
                continue
            for field in ("kind", "path", "repo_id", "revision", "sha256"):
                if not entry.get(field):
                    failures.append(
                        f"release_manifest.json artifact {key!r} is missing {field!r}."
                    )
            revision = entry.get("revision")
            revision_matches_release = revision == release_id or (
                annual_revision is not None and revision == annual_revision
            )
            # A present-but-non-string revision must fail here rather than
            # slide past the isinstance guard: publish collects only string
            # revisions, so a numeric revision would otherwise vanish into an
            # empty pin set and publish under a dangling tag.
            if revision and (
                not isinstance(revision, str) or not revision_matches_release
            ):
                failures.append(
                    f"release_manifest.json artifact {key!r} revision is "
                    f"{revision!r}, expected the release id {release_id!r}."
                )
            if isinstance(entry, Mapping):
                _check_sha256_field(
                    filename="release_manifest.json",
                    owner=f"artifact {key!r}.sha256",
                    value=entry.get("sha256"),
                    failures=failures,
                )
        # One release pins one revision: individually grammar-valid revisions
        # from two different cuts must refuse here, not later at publish.
        distinct_revisions = sorted(
            {
                entry.get("revision")
                for entry in artifacts.values()
                if isinstance(entry, Mapping)
                and isinstance(entry.get("revision"), str)
                and entry.get("revision")
            }
        )
        if len(distinct_revisions) > 1:
            failures.append(
                "release_manifest.json artifacts pin more than one revision "
                f"({distinct_revisions}); every artifact must pin the same "
                "release revision."
            )
        if is_us_release(release_id):
            _check_us_release_artifacts(manifest, artifacts, failures)
        if _is_uk_exact_k_release_id(release_id):
            terminal_artifact = _artifact_by_path(
                manifest, _UK_TERMINAL_GATE_REPORT_FILE
            )
            if terminal_artifact is None:
                failures.append(
                    "release_manifest.json artifacts must include "
                    f"{_UK_TERMINAL_GATE_REPORT_FILE!r} for canonical UK "
                    "releases."
                )
            elif terminal_artifact.get("kind") != "diagnostics":
                failures.append(
                    "release_manifest.json terminal gate report artifact "
                    "must have kind 'diagnostics'."
                )
        _check_default_dataset_artifact(default_datasets, artifacts, failures)


def _check_us_release_artifacts(
    manifest: Mapping, artifacts: Mapping, failures: list[str]
) -> None:
    """A US release ships one national microdata file and its source coverage."""
    _check_us_release_has_no_split_microdata_artifacts(artifacts, failures=failures)
    if _artifact_by_path(manifest, US_SOURCE_COVERAGE_DIAGNOSTICS_FILE) is None:
        failures.append(
            "release_manifest.json artifacts must include "
            f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE!r} for US releases."
        )


def _check_be_engines(manifest: Mapping, failures: list[str]) -> None:
    """A BE build's manifest records each engine the build ran on.

    BE's builds run on the Axiom rules engine and EUROMOD, not on PolicyEngine
    packages, so where a UK or US build records its PolicyEngine package
    versions, a BE build records ``engines``, as BE's builds published before
    the move do: each engine by name, with the version of each package
    installed for it (``packages``), the model it ran (``model``), or both;
    each one it records is well formed. A version is any non-empty string,
    so a package recorded as not installed in a stage (as BE's 2025 build
    records ``torch``) passes.
    """
    engines = manifest.get("engines")
    if not isinstance(engines, Mapping) or not engines:
        failures.append(
            "build_manifest.json 'engines' must be a non-empty object naming each "
            "engine a BE build ran on."
        )
        return
    for name, engine in engines.items():
        record: Mapping = engine if isinstance(engine, Mapping) else {}
        packages = record.get("packages")
        model = record.get("model")
        packages_well_formed = (
            isinstance(packages, Mapping)
            and bool(packages)
            and all(
                isinstance(package, str)
                and package
                and isinstance(version, str)
                and version
                for package, version in packages.items()
            )
        )
        model_well_formed = isinstance(model, str) and bool(model)
        records_either = "packages" in record or "model" in record
        if (
            not records_either
            or ("packages" in record and not packages_well_formed)
            or ("model" in record and not model_well_formed)
        ):
            failures.append(
                f"build_manifest.json 'engines.{name}' must record its "
                "'packages' (each package's name and version), its 'model', or "
                "both, each well formed."
            )


def _check_be_release_artifacts(manifest: Mapping, failures: list[str]) -> None:
    """A BE build declares each file its release contract adds to the base set,
    under the key :data:`_BE_ADDED_RELEASE_ARTIFACTS` gives it.

    The publisher hands the emitter only the two manifests and the declared
    artifacts, so a file the contract requires that is present but not
    declared would not be published; and an artifact's key is its role in a
    build folder, by which the emitter hands the demographics and the reform
    validation to the collector. The calibration diagnostics are checked
    the same way already (:func:`_check_calibration_diagnostics_declaration`).
    """
    artifacts = manifest.get("artifacts")
    declared = artifacts if isinstance(artifacts, Mapping) else {}
    for key, filename in _BE_ADDED_RELEASE_ARTIFACTS.items():
        if _artifact_by_path(manifest, filename) is None:
            failures.append(
                f"release_manifest.json artifacts must include {filename!r} for "
                "BE releases."
            )
            continue
        entry = declared.get(key)
        if isinstance(entry, Mapping) and entry.get("path") == filename:
            continue
        other_keys = sorted(
            str(other)
            for other, other_entry in declared.items()
            if isinstance(other_entry, Mapping) and other_entry.get("path") == filename
        )
        failures.append(
            f"release_manifest.json declares {filename!r} under the key "
            f"{', '.join(repr(other) for other in other_keys)}; a BE build "
            f"declares it under {key!r}, the role its build folder gives it."
        )


def _check_us_release_dataset_file(
    artifacts: Mapping,
    release_id: str,
    failures: list[str],
    *,
    manifest: Mapping | None = None,
) -> None:
    """A new build of a US release declares that release's dataset file.

    So a receipt-qualified donor or an evidence-tier build can never be
    published into the national release, and new builds use the
    ``microcosm_`` names. An annual build (``manifest`` is its release
    manifest) declares its own files instead
    (:func:`_check_us_annual_dataset_files`), and so does a local-annual
    build (:func:`_check_us_local_annual_dataset_files`).
    """
    if release_id == US_ANNUAL_RELEASE_ID:
        _check_us_annual_dataset_files(manifest or {}, artifacts, failures)
        return
    if release_id == US_LOCAL_ANNUAL_RELEASE_ID:
        _check_us_local_annual_dataset_files(manifest or {}, artifacts, failures)
        return
    expected = US_RELEASE_DATASET_FILES.get(release_id)
    if expected is None:
        return
    declared = sorted(
        str(entry.get("path"))
        for entry in artifacts.values()
        if isinstance(entry, Mapping) and entry.get("kind") == "microdata"
    )
    if declared != [expected]:
        failures.append(
            f"release_manifest.json for release {release_id!r} must declare one "
            f"microdata artifact, {expected!r}; it declares {declared}."
        )


def _check_us_annual_dataset_files(
    manifest: Mapping, artifacts: Mapping, failures: list[str]
) -> None:
    """An annual build's H5 files: its base year's, and one per projected year.

    The projected years are the artifacts ``metadata.dataset_years`` maps a
    year to, other than ``default_datasets.national``, which is the base
    year's. Each projected year's artifact is ``microcosm_us_<year>``, in
    ``microcosm_us_<year>.h5``. The one other microdata artifact is the base
    national build's dataset, under one of :data:`US_ANNUAL_BASE_DATASET_FILES`.
    """
    metadata = manifest.get("metadata")
    families = metadata.get("dataset_years") if isinstance(metadata, Mapping) else None
    defaults = manifest.get("default_datasets")
    base_key = defaults.get("national") if isinstance(defaults, Mapping) else None
    projected: dict[object, object] = {}
    for years in families.values() if isinstance(families, Mapping) else ():
        if isinstance(years, Mapping):
            projected.update(
                {key: year for year, key in years.items() if key != base_key}
            )
    for key, year in projected.items():
        expected = f"microcosm_us_{year}"
        entry = artifacts.get(key) if isinstance(key, str) else None
        path = entry.get("path") if isinstance(entry, Mapping) else None
        if key != expected or path != f"{expected}.h5":
            failures.append(
                f"release_manifest.json for release {US_ANNUAL_RELEASE_ID!r} must "
                f"declare its {year} H5 as artifact {expected!r} in "
                f"{expected + '.h5'!r}; it declares artifact {key!r} in {path!r}."
            )
    base_files = sorted(
        str(entry.get("path"))
        for key, entry in artifacts.items()
        if isinstance(entry, Mapping)
        and entry.get("kind") == "microdata"
        and key not in projected
    )
    if len(base_files) != 1 or base_files[0] not in US_ANNUAL_BASE_DATASET_FILES:
        failures.append(
            f"release_manifest.json for release {US_ANNUAL_RELEASE_ID!r} must "
            "declare one microdata artifact besides its projected years, the "
            "base national build's dataset under that build's file name ("
            + " or ".join(repr(name) for name in US_ANNUAL_BASE_DATASET_FILES)
            + f"); it declares {base_files}."
        )


def us_local_annual_projected_keys(manifest: object) -> dict[str, object]:
    """A local-annual build's projected years, artifact key to year.

    ``metadata.dataset_years`` maps each family, named by its base dataset's
    key, to its years; every year whose key is not the family's own is a
    projected year. Anything unreadable gives no projected year, which the
    dataset-file check then refuses.
    """
    metadata = manifest.get("metadata") if isinstance(manifest, Mapping) else None
    families = metadata.get("dataset_years") if isinstance(metadata, Mapping) else None
    projected: dict[str, object] = {}
    for family, years in families.items() if isinstance(families, Mapping) else ():
        if isinstance(years, Mapping):
            projected.update(
                {
                    key: year
                    for year, key in years.items()
                    if isinstance(key, str) and key != family
                }
            )
    return projected


def _check_us_local_annual_dataset_files(
    manifest: Mapping, artifacts: Mapping, failures: list[str]
) -> None:
    """A local-annual build's H5 files: its base year's, and one per projected year.

    The projected years are the years ``metadata.dataset_years`` maps to a
    key other than its family's (:func:`us_local_annual_projected_keys`);
    there must be at least one. Each is artifact
    ``microcosm_us_<year>_acs_local`` in ``microcosm_us_<year>_acs_local.h5``.
    The one other microdata artifact is the base local-area build's dataset,
    under one of :data:`US_LOCAL_ANNUAL_BASE_DATASET_FILES`.
    """
    projected = us_local_annual_projected_keys(manifest)
    if not projected:
        failures.append(
            f"release_manifest.json for release {US_LOCAL_ANNUAL_RELEASE_ID!r} "
            "must declare at least one projected year in metadata.dataset_years."
        )
    for key, year in projected.items():
        expected = f"microcosm_us_{year}_acs_local"
        entry = artifacts.get(key)
        path = entry.get("path") if isinstance(entry, Mapping) else None
        kind = entry.get("kind") if isinstance(entry, Mapping) else None
        if key != expected or path != f"{expected}.h5" or kind != "microdata":
            failures.append(
                f"release_manifest.json for release "
                f"{US_LOCAL_ANNUAL_RELEASE_ID!r} must declare its {year} H5 as "
                f"microdata artifact {expected!r} in {expected + '.h5'!r}; it "
                f"declares artifact {key!r} in {path!r} of kind {kind!r}."
            )
    base_files = sorted(
        str(entry.get("path"))
        for key, entry in artifacts.items()
        if isinstance(entry, Mapping)
        and entry.get("kind") == "microdata"
        and key not in projected
    )
    if len(base_files) != 1 or base_files[0] not in US_LOCAL_ANNUAL_BASE_DATASET_FILES:
        failures.append(
            f"release_manifest.json for release {US_LOCAL_ANNUAL_RELEASE_ID!r} "
            "must declare one microdata artifact besides its projected years, "
            "the base local-area build's dataset under that build's file name ("
            + " or ".join(repr(name) for name in US_LOCAL_ANNUAL_BASE_DATASET_FILES)
            + f"); it declares {base_files}."
        )


def _us_local_area_gated_microdata(
    release_manifest: Mapping | None, release_id: str | None
) -> list[Mapping]:
    """The microdata artifacts a US local-area gate certifies.

    The package stage grades one H5. In a local-annual build that is the
    base build's dataset, which the build carries unchanged with its gates;
    the projected years' H5s are certified by the annual acceptance report
    instead. Every other local-area release has one microdata artifact.
    """
    artifacts = (
        release_manifest.get("artifacts")
        if isinstance(release_manifest, Mapping)
        else None
    )
    if not isinstance(artifacts, Mapping):
        return []
    projected = (
        us_local_annual_projected_keys(release_manifest)
        if release_id == US_LOCAL_ANNUAL_RELEASE_ID
        else {}
    )
    return [
        entry
        for key, entry in artifacts.items()
        if isinstance(entry, Mapping)
        and entry.get("kind") == "microdata"
        and key not in projected
    ]


def _check_default_dataset_artifact(
    default_datasets: object, artifacts: Mapping, failures: list[str]
) -> None:
    """``default_datasets.national`` names a microdata artifact."""
    if not isinstance(default_datasets, Mapping):
        return
    national = default_datasets.get("national")
    if isinstance(national, str) and national not in artifacts:
        failures.append(
            "release_manifest.json 'default_datasets.national' "
            f"points to {national!r}, which is not an artifact key."
        )
    elif isinstance(national, str):
        default_artifact = artifacts.get(national)
        if (
            isinstance(default_artifact, Mapping)
            and default_artifact.get("kind") != "microdata"
        ):
            failures.append(
                "release_manifest.json 'default_datasets.national' "
                f"points to artifact {national!r}, whose kind is "
                f"{default_artifact.get('kind')!r}, not 'microdata'."
            )


def _calibration_diagnostics_required(manifest: object) -> bool:
    """Return whether this release must contain the diagnostics document."""

    if not isinstance(manifest, Mapping):
        return True
    declaration = manifest.get("calibration_diagnostics")
    return not (
        isinstance(declaration, Mapping) and declaration.get("status") == "failed"
    )


def _check_calibration_diagnostics_declaration(
    manifest: Mapping,
    artifacts: Mapping,
    failures: list[str],
) -> None:
    """Validate the release-level available/failed diagnostics declaration."""

    declaration = manifest.get("calibration_diagnostics")
    artifact = artifacts.get("calibration_diagnostics")
    if declaration is None:
        if not isinstance(artifact, Mapping):
            failures.append(
                "release_manifest.json artifacts must include "
                "'calibration_diagnostics'."
            )
        elif artifact.get("path") != "calibration_diagnostics.json":
            failures.append(
                "release_manifest.json artifact 'calibration_diagnostics' "
                "must point to calibration_diagnostics.json."
            )
        return
    if not isinstance(declaration, Mapping):
        failures.append(
            "release_manifest.json 'calibration_diagnostics' must be an object."
        )
        return
    status = declaration.get("status")
    if status == "available":
        if not _is_hierarchy_diagnostics_version(declaration.get("schema_version")):
            failures.append(
                "release_manifest.json available calibration diagnostics must "
                f"declare schema_version {_HIERARCHY_SCHEMA_VERSIONS_TEXT}."
            )
        _check_sha256_field(
            filename="release_manifest.json",
            owner="calibration_diagnostics.sha256",
            value=declaration.get("sha256"),
            failures=failures,
        )
        if not isinstance(artifact, Mapping):
            failures.append(
                "release_manifest.json available calibration diagnostics require "
                "the 'calibration_diagnostics' artifact entry."
            )
        else:
            if artifact.get("path") != "calibration_diagnostics.json":
                failures.append(
                    "release_manifest.json artifact 'calibration_diagnostics' "
                    "must point to calibration_diagnostics.json."
                )
            if artifact.get("sha256") != declaration.get("sha256"):
                failures.append(
                    "release_manifest.json calibration diagnostics status and "
                    "artifact sha256 values must match."
                )
        return
    if status == "failed":
        if not _is_hierarchy_diagnostics_version(
            declaration.get("expected_schema_version")
        ):
            failures.append(
                "release_manifest.json failed calibration diagnostics must "
                "declare the current expected_schema_version "
                f"({_HIERARCHY_SCHEMA_VERSIONS_TEXT})."
            )
        for field in ("error_code", "message"):
            if not isinstance(declaration.get(field), str) or not declaration[field]:
                failures.append(
                    "release_manifest.json failed calibration diagnostics require "
                    f"a non-empty {field!r}."
                )
        if artifact is not None:
            failures.append(
                "release_manifest.json must not declare a calibration diagnostics "
                "artifact when generation failed."
            )
        return
    failures.append(
        "release_manifest.json calibration diagnostics status must be "
        "'available' or 'failed'."
    )


def _check_uk_release_identity(
    manifest: Mapping,
    release_id: str,
    failures: list[str],
) -> None:
    """Enforce canonical UK identity while narrowly grandfathering old ids."""

    if not release_id.startswith("populace-uk-"):
        return

    match = _UK_EXACT_K_RELEASE_ID_RE.fullmatch(release_id)
    if match is None:
        if release_id not in _UK_LEGACY_RELEASE_IDS:
            failures.append(
                "release_manifest.json UK release id is neither canonical "
                "'populace-uk-<year>-<tier>-k<N>' nor the grandfathered June "
                f"hash/timestamp id: {release_id!r}."
            )
            return
        # This one known artifact predates the tier contract and does not need
        # a re-cut. Its recorded construction is FRS-derived, so an added tier
        # may only make that lineage explicit; it cannot relabel the artifact.
        legacy_tier = manifest.get("tier")
        if legacy_tier not in (None, "frs"):
            failures.append(
                "release_manifest.json grandfathered UK 'tier', when present, "
                f"must be 'frs' for the known FRS lineage, got {legacy_tier!r}."
            )
        return

    release_id_tier = match.group("tier")
    if release_id_tier not in _UK_RELEASE_TIERS:
        failures.append(
            "release_manifest.json exact-k UK release id has unratified tier "
            f"{release_id_tier!r}; expected one of {sorted(_UK_RELEASE_TIERS)}."
        )

    manifest_tier = manifest.get("tier")
    if manifest_tier is None:
        failures.append(
            "release_manifest.json exact-k UK releases require top-level 'tier'."
        )
    elif not isinstance(manifest_tier, str) or manifest_tier not in _UK_RELEASE_TIERS:
        failures.append(
            "release_manifest.json exact-k UK 'tier' must be one of "
            f"{sorted(_UK_RELEASE_TIERS)}, got {manifest_tier!r}."
        )
    if isinstance(manifest_tier, str) and manifest_tier != release_id_tier:
        failures.append(
            f"release_manifest.json top-level 'tier' is {manifest_tier!r} but "
            f"the release id names tier {release_id_tier!r}."
        )
    _check_uk_exact_k_manifest_fields(
        manifest,
        release_id,
        filename="release_manifest.json",
        count_fields=("record_count", "n_records"),
        failures=failures,
    )


def _is_uk_exact_k_release_id(release_id: str) -> bool:
    return _UK_EXACT_K_RELEASE_ID_RE.fullmatch(release_id) is not None


def _check_uk_exact_k_manifest_fields(
    manifest: Mapping,
    release_id: str,
    *,
    filename: str,
    count_fields: tuple[str, ...],
    failures: list[str],
) -> None:
    """Bind canonical UK manifest identity fields to the exact-k id."""

    match = _UK_EXACT_K_RELEASE_ID_RE.fullmatch(release_id)
    if match is None:
        return
    expected_year = int(match.group("year"))
    expected_records = int(match.group("record_count"))
    if manifest.get("country") != "uk":
        failures.append(
            f"{filename} canonical UK 'country' must be 'uk', got "
            f"{manifest.get('country')!r}."
        )
    year = manifest.get("year")
    if isinstance(year, bool) or not isinstance(year, int) or year != expected_year:
        failures.append(
            f"{filename} canonical UK 'year' must equal release-id year "
            f"{expected_year}, got {year!r}."
        )
    for field in count_fields:
        value = manifest.get(field)
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value != expected_records
        ):
            failures.append(
                f"{filename} canonical UK {field!r} must equal release-id "
                f"record count {expected_records}, got {value!r}."
            )


def _check_uk_exact_k_diagnostics_identity(
    diagnostics: Mapping,
    release_id: str,
    failures: list[str],
) -> None:
    """Reconcile the exact-k id with every shipped-record diagnostic."""

    match = _UK_EXACT_K_RELEASE_ID_RE.fullmatch(release_id)
    if match is None:
        return
    expected = int(match.group("record_count"))
    observations: list[tuple[str, object]] = [
        ("top-level n_records", diagnostics.get("n_records")),
    ]
    uk = diagnostics.get("uk_diagnostics")
    if isinstance(uk, Mapping):
        weights = uk.get("weights")
        if isinstance(weights, Mapping):
            observations.append(
                ("uk_diagnostics.weights.n_records", weights.get("n_records"))
            )
    target_surface = diagnostics.get("target_surface")
    if isinstance(target_surface, Mapping) and "n_records" in target_surface:
        observations.append(("target_surface.n_records", target_surface["n_records"]))
    for field, value in observations:
        if isinstance(value, bool) or not isinstance(value, int) or value != expected:
            failures.append(
                "calibration_diagnostics.json canonical UK "
                f"{field} must equal release-id record count {expected}, got "
                f"{value!r}."
            )


def _check_us_release_has_no_split_microdata_artifacts(
    artifacts: Mapping, *, failures: list[str]
) -> None:
    split_keys = {
        key
        for key in artifacts
        if isinstance(key, str)
        and (key.startswith("states/") or key.startswith("districts/"))
    }
    if not split_keys:
        return
    failures.append(
        "release_manifest.json US releases must publish a single national "
        "microdata artifact; split state/district microdata artifacts are no "
        f"longer part of the release contract: {_sample_values(sorted(split_keys))}"
    )


def _sample_values(values: list[object], limit: int = 10) -> list[object]:
    sample = list(values[:limit])
    if len(values) > limit:
        sample.append(f"... +{len(values) - limit} more")
    return sample


def _check_release_manifest_package(
    package: object,
    *,
    field: str,
    expected_name: str | tuple[str, ...] | None,
    failures: list[str],
) -> None:
    if not isinstance(package, Mapping):
        failures.append(f"release_manifest.json is missing the '{field}' object.")
        return
    name = package.get("name")
    expected_names = (
        (expected_name,) if isinstance(expected_name, str) else expected_name
    )
    if expected_names is not None and name not in expected_names:
        rendered = " or ".join(repr(n) for n in expected_names)
        failures.append(f"release_manifest.json '{field}.name' must be {rendered}.")
    elif not name:
        failures.append(f"release_manifest.json '{field}.name' is required.")
    version = package.get("version")
    if not version:
        failures.append(f"release_manifest.json '{field}.version' is required.")
    elif version in {"not-installed", "unknown"}:
        failures.append(
            f"release_manifest.json '{field}.version' must be resolved, "
            f"not {version!r}."
        )


def _check_compatible_package_entries(
    entries: object,
    *,
    field: str,
    expected_name: str | None,
    built_with_package: object,
    failures: list[str],
    built_with_field: str | None = None,
) -> None:
    if expected_name is None:
        return
    if not isinstance(entries, list) or not entries:
        failures.append(
            f"release_manifest.json must declare a non-empty '{field}' list."
        )
        return

    matching_specifiers: list[str] = []
    for index, entry in enumerate(entries):
        owner = f"release_manifest.json {field}[{index}]"
        if not isinstance(entry, Mapping):
            failures.append(f"{owner} must be an object.")
            continue
        name = entry.get("name")
        specifier = entry.get("specifier")
        if not isinstance(name, str) or not name:
            failures.append(f"{owner}.name is required.")
        if not isinstance(specifier, str) or not specifier.strip():
            failures.append(f"{owner}.specifier is required.")
            continue
        try:
            SpecifierSet(specifier)
        except InvalidSpecifier:
            failures.append(
                f"{owner}.specifier {specifier!r} is not a valid PEP 440 specifier."
            )
            continue
        # An entry wider than the tested build is a publisher's own claim, so
        # it says so and says who made it. Silence means the entry records what
        # the build measured.
        basis = entry.get("basis")
        if basis is not None:
            if basis != PUBLISHER_CLAIM_BASIS:
                failures.append(
                    f"{owner}.basis {basis!r} is not a recognised compatibility "
                    f"basis; the only declared basis is {PUBLISHER_CLAIM_BASIS!r}."
                )
            reason = compatibility_claim_declarer_error(entry.get("declared_by"))
            if reason is not None:
                failures.append(
                    f"{owner}.declared_by {reason} for a "
                    f"{PUBLISHER_CLAIM_BASIS!r} entry."
                )
        elif entry.get("declared_by") is not None:
            failures.append(
                f"{owner}.declared_by needs the matching "
                f"'basis': {PUBLISHER_CLAIM_BASIS!r}."
            )
        if name == expected_name:
            matching_specifiers.append(specifier)

    if not matching_specifiers:
        failures.append(
            f"release_manifest.json '{field}' must include {expected_name!r}."
        )
        return

    built_version = (
        built_with_package.get("version")
        if isinstance(built_with_package, Mapping)
        and built_with_package.get("name") == expected_name
        else None
    )
    if not isinstance(built_version, str) or not built_version:
        return
    try:
        version = Version(built_version)
    except InvalidVersion:
        built_field = built_with_field or (
            "build.built_with_core_package"
            if field == "compatible_core_packages"
            else "build.built_with_model_package"
        )
        failures.append(
            "release_manifest.json "
            f"{built_field}.version {built_version!r} is not a valid PEP 440 "
            "version."
        )
        return
    if not any(version in SpecifierSet(specifier) for specifier in matching_specifiers):
        failures.append(
            f"release_manifest.json '{field}' must include the built "
            f"{expected_name} version {built_version!r}."
        )


def _expected_model_package(release_id: str) -> str | None:
    if is_us_release(release_id):
        return "policyengine-us"
    if release_id.startswith("microcosm-uk-"):
        # The national, dense and local-area releases.
        return "policyengine-uk"
    if release_id.startswith("populace-uk-"):
        return "policyengine-uk"
    return None


def _check_local_artifact_hashes(
    release_dir: Path,
    release_manifest: Mapping | None,
    failures: list[str],
) -> None:
    if release_manifest is None:
        return
    artifacts = release_manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        return
    for key, entry in artifacts.items():
        if not isinstance(entry, Mapping):
            continue
        path = entry.get("path")
        expected_sha = entry.get("sha256")
        if not isinstance(path, str) or not isinstance(expected_sha, str):
            continue
        local = release_dir / path
        if not local.is_file():
            continue
        observed_sha = _sha256(local)
        if observed_sha != expected_sha:
            failures.append(
                f"release_manifest.json artifact {key!r} declares sha256 "
                f"{expected_sha} for local file {path!r}, but observed "
                f"{observed_sha}."
            )


def _artifact_by_path(release_manifest: Mapping, path: str) -> Mapping | None:
    artifacts = release_manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        return None
    for artifact in artifacts.values():
        if isinstance(artifact, Mapping) and artifact.get("path") == path:
            return artifact
    return None


def _check_uk_terminal_gate_links(
    *,
    build_manifest: Mapping | None,
    release_manifest: Mapping | None,
    report_sha256: str,
    failures: list[str],
) -> None:
    """Cross-link both manifests to the exact terminal-report bytes."""

    build_terminal: object = None
    if build_manifest is not None:
        gates = build_manifest.get("gates")
        if isinstance(gates, Mapping):
            build_terminal = gates.get("uk_terminal")
    build_sha: object = None
    if isinstance(build_terminal, Mapping):
        build_sha = build_terminal.get("sha256")
        if build_sha != report_sha256:
            failures.append(
                "build_manifest.json gates.uk_terminal.sha256 must match the "
                f"local {_UK_TERMINAL_GATE_REPORT_FILE} bytes."
            )

    release_artifact: Mapping | None = None
    if release_manifest is not None:
        release_artifact = _artifact_by_path(
            release_manifest, _UK_TERMINAL_GATE_REPORT_FILE
        )
    if release_artifact is not None:
        release_sha = release_artifact.get("sha256")
        if release_sha != report_sha256:
            failures.append(
                "release_manifest.json terminal gate report artifact sha256 "
                f"must match the local {_UK_TERMINAL_GATE_REPORT_FILE} bytes."
            )
        if (
            isinstance(build_sha, str)
            and isinstance(release_sha, str)
            and (build_sha != release_sha)
        ):
            failures.append(
                "build_manifest.json and release_manifest.json terminal gate "
                "report sha256 values must match."
            )


def _uk_input_mass_reference_named(identity: object, label: object) -> bool:
    """Whether an input-mass report names the UK build it compared with."""

    if not isinstance(identity, Mapping) or set(identity) != set(
        _UK_INPUT_MASS_REFERENCE_IDENTITY_FIELDS
    ):
        return False
    if not isinstance(label, str) or label.count("@") != 1:
        return False
    release, build = label.split("@", 1)
    sha256 = identity.get("sha256")
    return (
        release in _UK_CUT_REFERENCE_RELEASES
        and bool(build)
        and identity.get("revision") == build
        and isinstance(sha256, str)
        and _SHA256_RE.fullmatch(sha256) is not None
        and all(
            isinstance(identity.get(field), str) and identity.get(field)
            for field in ("filename", "vintage")
        )
    )


def _uk_terminal_observable_matches(observed: object, expected: object) -> bool:
    """Compare JSON observables without letting booleans masquerade as counts."""

    if isinstance(observed, bool) or isinstance(expected, bool):
        return type(observed) is type(expected) and observed == expected
    if isinstance(observed, int | float) and isinstance(expected, int | float):
        return (
            math.isfinite(float(observed))
            and math.isfinite(float(expected))
            and (
                math.isclose(
                    float(observed),
                    float(expected),
                    rel_tol=1e-12,
                    abs_tol=1e-12,
                )
            )
        )
    return observed == expected


def _uk_terminal_gate_details(
    gates: Mapping,
    name: str,
) -> Mapping | None:
    gate = gates.get(name)
    if not isinstance(gate, Mapping):
        return None
    details = gate.get("details")
    return details if isinstance(details, Mapping) else None


def _check_uk_terminal_gate_observables(
    gates: Mapping,
    *,
    calibration_diagnostics: Mapping | None,
    failures: list[str],
) -> None:
    """Bind passing gate detail schemas to the accepted release diagnostics."""

    for name, required_fields in _UK_TERMINAL_GATE_DETAIL_FIELDS.items():
        if name not in gates:
            continue
        details = _uk_terminal_gate_details(gates, name)
        if details is None:
            continue
        missing = sorted(required_fields - set(details))
        if missing:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} gate {name!r}.details is not "
                f"the honest aggregator detail schema; missing {missing}."
            )

    coverage = _uk_terminal_gate_details(gates, "uk_release_input_coverage")
    if coverage is not None:
        required = coverage.get("required_columns")
        present = coverage.get("present_columns")
        if (
            isinstance(required, bool)
            or not isinstance(required, int)
            or required <= 0
            or isinstance(present, bool)
            or not isinstance(present, int)
            or present < required
        ):
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} input-coverage details must "
                "record positive required_columns covered by present_columns."
            )
        for field in ("missing", "degenerate_required", "stale_exclusions"):
            if coverage.get(field) != []:
                failures.append(
                    f"{_UK_TERMINAL_GATE_REPORT_FILE} passing input coverage "
                    f"requires details.{field} to be an empty list."
                )

    degenerate = _uk_terminal_gate_details(gates, "degenerate_release_surface")
    if degenerate is not None:
        checked = degenerate.get("columns_checked")
        if isinstance(checked, bool) or not isinstance(checked, int) or checked <= 0:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} degenerate-surface details "
                "must record a positive columns_checked count."
            )
        for field, empty in (
            ("findings", {}),
            ("all_null_columns", []),
            ("all_zero_columns", []),
            ("constant_columns", []),
            ("stale_exclusions", []),
            # Schema-2 exclusions (#610): an out-of-force approval must
            # never ride a published report. Presence is enforced by the
            # required detail schema above, so the checks read strictly.
            ("expired_exclusions", []),
            ("premature_exclusions", []),
        ):
            if degenerate.get(field) != empty:
                failures.append(
                    f"{_UK_TERMINAL_GATE_REPORT_FILE} passing degenerate-surface "
                    f"gate requires details.{field} to be {empty!r}."
                )

    # One report evaluates every exclusion register on one date (the
    # aggregator threads a single clock). A hand-composed collection mixing
    # evaluation dates is not the aggregator's output.
    evaluation_dates = {
        name: details["exclusions_evaluated_on"]
        for name in (
            "degenerate_release_surface",
            "input_mass_parity",
        )
        if (details := _uk_terminal_gate_details(gates, name)) is not None
        and "exclusions_evaluated_on" in details
    }
    if len(set(evaluation_dates.values())) > 1:
        failures.append(
            f"{_UK_TERMINAL_GATE_REPORT_FILE} exclusion-consuming gates must "
            "share one details.exclusions_evaluated_on date; got "
            f"{dict(sorted(evaluation_dates.items()))}."
        )

    diagnostic_weights: Mapping | None = None
    if calibration_diagnostics is not None:
        uk = calibration_diagnostics.get("uk_diagnostics")
        if isinstance(uk, Mapping) and isinstance(uk.get("weights"), Mapping):
            diagnostic_weights = uk["weights"]

    for name in ("weight_ess", "weight_ratio"):
        details = _uk_terminal_gate_details(gates, name)
        if details is None or diagnostic_weights is None:
            continue
        for field in _UK_WEIGHT_SUMMARY_FIELDS:
            if field not in details or field not in diagnostic_weights:
                continue
            if not _uk_terminal_observable_matches(
                details[field], diagnostic_weights[field]
            ):
                failures.append(
                    f"{_UK_TERMINAL_GATE_REPORT_FILE} gate {name!r}.details.{field} "
                    "must match calibration_diagnostics.json "
                    f"uk_diagnostics.weights.{field}."
                )

    ess = _uk_terminal_gate_details(gates, "weight_ess")
    if ess is not None and not _uk_terminal_observable_matches(
        ess.get("minimum_ess_fraction"), _UK_MIN_ESS_FRACTION
    ):
        failures.append(
            f"{_UK_TERMINAL_GATE_REPORT_FILE} weight_ess.details."
            f"minimum_ess_fraction must equal {_UK_MIN_ESS_FRACTION}."
        )
    ratio = _uk_terminal_gate_details(gates, "weight_ratio")
    if ratio is not None and not _uk_terminal_observable_matches(
        ratio.get("maximum_max_to_median_ratio"),
        _UK_MAX_TO_MEDIAN_WEIGHT_RATIO,
    ):
        failures.append(
            f"{_UK_TERMINAL_GATE_REPORT_FILE} weight_ratio.details."
            "maximum_max_to_median_ratio must equal the certified June bound "
            f"{_UK_MAX_TO_MEDIAN_WEIGHT_RATIO}."
        )

    zero = _uk_terminal_gate_details(gates, "zero_weight_strata")
    if zero is not None and diagnostic_weights is not None:
        for terminal_field, diagnostic_field in (
            ("household_rows", "n_records"),
            ("zero_weight_rows", "zero_weight_records"),
        ):
            if not _uk_terminal_observable_matches(
                zero.get(terminal_field), diagnostic_weights.get(diagnostic_field)
            ):
                failures.append(
                    f"{_UK_TERMINAL_GATE_REPORT_FILE} zero_weight_strata.details."
                    f"{terminal_field} must match calibration_diagnostics.json "
                    f"uk_diagnostics.weights.{diagnostic_field}."
                )
        for field in ("unmatched_zero_weight_rows", "ambiguous_zero_weight_rows"):
            if zero.get(field) != 0:
                failures.append(
                    f"{_UK_TERMINAL_GATE_REPORT_FILE} passing zero-weight gate "
                    f"requires details.{field} to be zero."
                )
        declared = zero.get("declared_strata")
        if not isinstance(declared, list) or not declared:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} zero_weight_strata.details."
                "declared_strata must be a non-empty list."
            )
        elif all(isinstance(row, Mapping) for row in declared):
            declared_zero = sum(
                row.get("zero_weight_rows", 0)
                for row in declared
                if isinstance(row.get("zero_weight_rows"), int)
                and not isinstance(row.get("zero_weight_rows"), bool)
            )
            if declared_zero != zero.get("zero_weight_rows"):
                failures.append(
                    f"{_UK_TERMINAL_GATE_REPORT_FILE} declared zero-weight "
                    "strata must reconcile to details.zero_weight_rows."
                )

    weights_audit = _uk_terminal_gate_details(gates, "weights_audit")
    if weights_audit is not None:
        fits = weights_audit.get("fits_checked")
        kinds = weights_audit.get("resolved_weight_kinds")
        if (
            isinstance(fits, bool)
            or not isinstance(fits, int)
            or fits <= 0
            or not isinstance(kinds, Mapping)
            or len(kinds) != fits
        ):
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} passing weights_audit details "
                "must enumerate at least one resolved production fit."
            )
        if weights_audit.get("unweighted_fits") != []:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} passing weights_audit details "
                "must not contain unweighted fits."
            )

    input_mass = _uk_terminal_gate_details(gates, "input_mass_parity")
    if input_mass is not None:
        if input_mass.get("reference") != _UK_INPUT_MASS_ACTIVE_REFERENCE:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} input_mass_parity.details."
                f"reference must equal {_UK_INPUT_MASS_ACTIVE_REFERENCE!r}."
            )
        scope_note = input_mass.get("reference_scope_note")
        if not isinstance(scope_note, str) or not scope_note.strip():
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} input_mass_parity.details."
                "reference_scope_note must be a non-empty string."
            )
        if not _uk_input_mass_reference_named(
            input_mass.get("reference_identity"), input_mass.get("reference_label")
        ):
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} input_mass_parity.details must "
                "name the reference build it compared with: reference_label "
                "<release>@<build> of a UK line, and reference_identity with that "
                "build's file name and sha256."
            )
        if not _uk_terminal_observable_matches(
            input_mass.get("relative_tolerance"),
            _UK_INPUT_MASS_RELATIVE_TOLERANCE,
        ):
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} input_mass_parity.details."
                "relative_tolerance must equal the committed spec value "
                f"{_UK_INPUT_MASS_RELATIVE_TOLERANCE}."
            )
        if not _uk_terminal_observable_matches(
            input_mass.get("minimum_reference_total"),
            _UK_INPUT_MASS_MINIMUM_REFERENCE_TOTAL,
        ):
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} input_mass_parity.details."
                "minimum_reference_total must equal the committed spec value "
                f"{_UK_INPUT_MASS_MINIMUM_REFERENCE_TOTAL}."
            )
        if not _uk_terminal_observable_matches(
            input_mass.get("maximum_relative_drop"),
            _UK_INPUT_MASS_MAXIMUM_RELATIVE_DROP,
        ):
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} input_mass_parity.details."
                "maximum_relative_drop must equal the committed spec value "
                f"{_UK_INPUT_MASS_MAXIMUM_RELATIVE_DROP}."
            )
        if input_mass.get("excess_drops") != []:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} passing input-mass parity "
                "requires details.excess_drops to be an empty list."
            )
        if input_mass.get("stale_exclusions") != []:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} passing input-mass parity "
                "requires details.stale_exclusions to be an empty list."
            )
        if input_mass.get("expired_exclusions") != []:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} passing input-mass parity "
                "requires details.expired_exclusions to be an empty list."
            )
        if input_mass.get("premature_exclusions") != []:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} passing input-mass parity "
                "requires details.premature_exclusions to be an empty list."
            )

    export = _uk_terminal_gate_details(gates, "export_surface")
    if export is not None:
        for field in ("candidate_columns", "reference_columns"):
            value = export.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                failures.append(
                    f"{_UK_TERMINAL_GATE_REPORT_FILE} export_surface.details."
                    f"{field} must be a positive integer."
                )
        for field in (
            "missing_reference_columns",
            "unexpected_candidate_columns",
            "forbidden_candidate_columns",
        ):
            if export.get(field) != []:
                failures.append(
                    f"{_UK_TERMINAL_GATE_REPORT_FILE} passing export surface "
                    f"requires details.{field} to be an empty list."
                )

    target_count = None
    if calibration_diagnostics is not None and isinstance(
        calibration_diagnostics.get("targets"), list
    ):
        target_count = len(calibration_diagnostics["targets"])
    target_surface = _uk_terminal_gate_details(gates, "target_surface")
    if target_surface is not None:
        if target_surface.get("candidate_targets") != target_count:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} target_surface.details."
                "candidate_targets must match len(calibration diagnostics targets)."
            )
        reference_targets = target_surface.get("reference_targets")
        if (
            isinstance(reference_targets, bool)
            or not isinstance(reference_targets, int)
            or reference_targets <= 0
        ):
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} target_surface.details."
                "reference_targets must be a positive integer."
            )
        if target_surface.get("missing_reference_targets") != []:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} passing target surface requires "
                "details.missing_reference_targets to be an empty list."
            )

    target_fit = _uk_terminal_gate_details(gates, "target_fit")
    if target_fit is not None:
        if target_fit.get("targets_checked") != target_count:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} target_fit.details."
                "targets_checked must match len(calibration diagnostics targets)."
            )
        if not _uk_terminal_observable_matches(
            target_fit.get("max_abs_relative_error"),
            _UK_MAX_TARGET_ABS_RELATIVE_ERROR,
        ):
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} target_fit.details."
                "max_abs_relative_error must equal "
                f"{_UK_MAX_TARGET_ABS_RELATIVE_ERROR}."
            )
        if target_fit.get("failing_targets") != {}:
            failures.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} passing target fit requires "
                "details.failing_targets to be an empty object."
            )


def _check_uk_gate_battery_run_policy(
    report: Mapping, *, gates: Mapping, file: str, failures: list[str]
) -> frozenset[str]:
    """Check the run policy a schema-5 report may carry; the entries it waives.

    A run records its ``conditions`` when its manifest uses any and its
    ``waivers`` when one is in force, in the report body and again in its
    attestation. ``conditions`` maps non-empty condition names to booleans;
    ``waivers`` maps entry ids among the report's ``gates`` to non-empty
    lists of the non-empty flags or reasons that waive them. When either is
    present, the attestation's value must equal the body's.

    Returns:
        The entry ids whose waiver is well formed: only a failure on one of
        them may ship (:func:`_uk_gate_battery_entry_ships`).
    """

    if "conditions" in report:
        conditions = report.get("conditions")
        if not isinstance(conditions, Mapping) or not all(
            isinstance(name, str) and name.strip() and isinstance(value, bool)
            for name, value in conditions.items()
        ):
            failures.append(
                f"{file} conditions must map non-empty condition names to booleans."
            )
    waived: set[str] = set()
    if "waivers" in report:
        waivers = report.get("waivers")
        if not isinstance(waivers, Mapping):
            failures.append(f"{file} waivers must be an object keyed by entry id.")
            waivers = {}
        for entry_id, flags in waivers.items():
            owner = f"{file} waivers[{entry_id!r}]"
            if entry_id not in gates:
                failures.append(f"{owner} names an entry the report's gates lack.")
            elif (
                not isinstance(flags, list)
                or not flags
                or not all(isinstance(flag, str) and flag.strip() for flag in flags)
            ):
                failures.append(
                    f"{owner} must be a non-empty list of non-empty flags or reasons."
                )
            else:
                waived.add(str(entry_id))
    attestation = report.get("attestation")
    if isinstance(attestation, Mapping):
        for field in sorted(_UK_GATE_BATTERY_RUN_POLICY_FIELDS):
            if (field in report or field in attestation) and attestation.get(
                field
            ) != report.get(field):
                failures.append(
                    f"{file} attestation.{field} must equal the report body's {field}."
                )
    return frozenset(waived)


def _uk_gate_battery_fail_closed_keys(outcome: Mapping) -> list[str]:
    """The fail-closed detail keys an outcome's details carry, sorted.

    These are ``CHECK_FAIL_CLOSED_DETAIL_KEYS``: the detail keys only the
    battery's fail-closed paths write on a failed outcome (the evaluator
    raised, returned no GateResult or one under another name, or the gate's
    evidence could not be attested). A waived failure ships only when its
    details carry none of them: a failure its gate measured, not a gate that
    could not.
    """

    details = outcome.get("details")
    if not isinstance(details, Mapping):
        return []
    return sorted(CHECK_FAIL_CLOSED_DETAIL_KEY_SET.intersection(details))


def _uk_gate_battery_entry_ships(outcome: Mapping, *, waived: bool) -> bool:
    """Whether a release-blocking entry's outcome lets its report ship.

    ``passed`` and ``not_applicable`` ship. So does a ``failed`` entry the
    run waives, when its gate measured the failure: its details carry none
    of the keys the battery writes when it fails a gate closed. This is the
    producer's rule (``gate_battery._measured_failure``), so the recomputed
    verdict agrees with the report's own ``shippable``.
    """

    status = outcome.get("status")
    if status in _UK_GATE_BATTERY_SHIPPABLE_STATUSES:
        return True
    return (
        waived
        and status == "failed"
        and isinstance(outcome.get("details"), Mapping)
        and not _uk_gate_battery_fail_closed_keys(outcome)
    )


def _uk_gate_battery_waiver_note(outcome: Mapping, *, waived: bool) -> str:
    """For a waived failure that cannot ship, the sentence saying why."""

    closed = _uk_gate_battery_fail_closed_keys(outcome) if waived else []
    if not closed:
        return ""
    return (
        f" The run waives it, but the battery failed it closed ({closed}), "
        "and a waiver excuses only a failure its gate measured."
    )


def _check_uk_gate_battery_report(
    report: Mapping,
    *,
    release_id: str,
    calibration_diagnostics_sha256: str | None,
    build_manifest: Mapping | None,
    calibration_diagnostics: Mapping | None,
    failures: list[str],
) -> None:
    """Independently verify an exact-k schema-5 gate-battery report.

    The battery producer is not imported into microcosm-data. This verifier
    pins the producer and the reviewed spec identities (policy digest,
    manifest digest, fingerprint, entry membership), recomputes shippability
    from the recorded outcomes instead of trusting the ``shippable`` flag,
    re-applies the legacy observable detail checks through a projection onto
    the shared gate implementations' names, and recomputes the attestation's
    outcome digest. The report carries no signature: the release manifest
    records its SHA-256, and for a national release the certification does
    too.

    Beside the schema's fields, the report and its attestation may carry the
    run's ``conditions`` and ``waivers``
    (:func:`_check_uk_gate_battery_run_policy`). A failure its gate measured
    on an entry the run waives ships, as the producer rules; a waived failure
    the battery failed closed does not.
    """

    file = _UK_TERMINAL_GATE_REPORT_FILE
    required_report_fields = {
        "schema_version",
        "country",
        "release_id",
        "release_candidate",
        "synthetic_smoke",
        "spec_fingerprint",
        "gates_manifest_sha256",
        "phases",
        "phases_evaluated",
        "blocked_at_phase",
        "shippable",
        "gates",
        "policy_sha256",
        "release_evidence",
        "evidence_sha256",
        "attestation",
    }
    if set(report) - _UK_GATE_BATTERY_RUN_POLICY_FIELDS != required_report_fields:
        failures.append(
            f"{file} (schema {_UK_GATE_BATTERY_SCHEMA_VERSION}) must contain exactly "
            f"{sorted(required_report_fields)}, and may carry "
            f"{sorted(_UK_GATE_BATTERY_RUN_POLICY_FIELDS)}; got "
            f"{sorted(map(str, report))}."
        )
    schema_version = report.get("schema_version")
    if (
        type(schema_version) is not int
        or schema_version != _UK_GATE_BATTERY_SCHEMA_VERSION
    ):
        failures.append(
            f"{file} schema_version must be the integer "
            f"{_UK_GATE_BATTERY_SCHEMA_VERSION}."
        )
    if report.get("country") != "uk":
        failures.append(f"{file} country must be 'uk'.")
    if report.get("release_id") != release_id:
        failures.append(
            f"{file} release_id must match the release being validated; "
            f"expected {release_id!r}, got {report.get('release_id')!r}."
        )
    if report.get("release_candidate") is not True:
        failures.append(
            f"{file} release_candidate must be true: a report produced off "
            "the candidate posture excused absent evidence and cannot be "
            "promoted into a release."
        )
    if report.get("synthetic_smoke") is not False:
        failures.append(
            f"{file} synthetic_smoke must be false: a synthetic smoke build "
            "ran on a fixture, not the population, and is never a release."
        )
    if report.get("blocked_at_phase") is not None:
        failures.append(f"{file} blocked_at_phase must be null for a release.")
    if list(report.get("phases") or ()) != list(_UK_GATE_BATTERY_PHASES):
        failures.append(f"{file} phases must be {list(_UK_GATE_BATTERY_PHASES)}.")
    if list(report.get("phases_evaluated") or ()) != list(_UK_GATE_BATTERY_PHASES):
        failures.append(f"{file} phases_evaluated must cover every declared phase.")
    if report.get("shippable") is not True:
        failures.append(f"{file} shippable must be true.")

    if report.get("policy_sha256") != _UK_GATE_BATTERY_POLICY_SHA256:
        failures.append(
            f"{file} policy_sha256 does not match the certified UK gate "
            "policy for this spec vintage."
        )
    if report.get("gates_manifest_sha256") != _UK_GATE_BATTERY_GATES_MANIFEST_SHA256:
        failures.append(
            f"{file} gates_manifest_sha256 does not match the committed "
            "uk/checks.json for this spec vintage."
        )
    if report.get("spec_fingerprint") != _UK_GATE_BATTERY_SPEC_FINGERPRINT:
        failures.append(
            f"{file} spec_fingerprint does not match the committed UK spec "
            "for this vintage."
        )

    gates = report.get("gates")
    valid_gates: dict[str, Mapping] = {}
    if not isinstance(gates, Mapping):
        failures.append(f"{file} gates must be an object keyed by entry id.")
        gates = {}
    waived = _check_uk_gate_battery_run_policy(
        report, gates=gates, file=file, failures=failures
    )
    if set(map(str, gates)) != set(_UK_GATE_BATTERY_ENTRY_IDS):
        failures.append(
            f"{file} gates must contain exactly the declared UK entry ids; "
            f"expected {sorted(_UK_GATE_BATTERY_ENTRY_IDS)}, got "
            f"{sorted(map(str, gates))}."
        )
    required_entry_fields = {
        "gate",
        "phase",
        "criticality",
        "status",
        "failures",
        "details",
        "reason",
    }
    for entry_id, outcome in gates.items():
        owner = f"{file} gates[{entry_id!r}]"
        if not isinstance(outcome, Mapping):
            failures.append(f"{owner} must be an object.")
            continue
        if set(outcome) != required_entry_fields:
            failures.append(
                f"{owner} must contain exactly {sorted(required_entry_fields)}."
            )
            continue
        status = outcome.get("status")
        if status not in CHECK_OUTCOME_STATUS_SET:
            failures.append(f"{owner}.status {status!r} is outside the taxonomy.")
            continue
        if status == "unreached":
            failures.append(
                f"{owner} is unreached, which contradicts a complete, "
                "unblocked evaluation."
            )
        if status == "not_applicable":
            failures.append(
                f"{owner} claims not_applicable, but no entry in this spec "
                "vintage declares an excuse, and a release's report runs with "
                "every run condition true."
            )
        pinned = _UK_GATE_BATTERY_ENTRY_GATES.get(str(entry_id))
        if pinned is not None:
            pinned_gate, pinned_phase = pinned
            if outcome.get("gate") != pinned_gate:
                failures.append(
                    f"{owner}.gate must be {pinned_gate!r} per the committed "
                    f"spec, got {outcome.get('gate')!r}."
                )
            if outcome.get("phase") != pinned_phase:
                failures.append(
                    f"{owner}.phase must be {pinned_phase!r} per the committed "
                    f"spec, got {outcome.get('phase')!r}."
                )
        # Criticality is pinned per entry against the committed spec, so a
        # relabel in either direction is a failure and cannot dodge the
        # shippability recompute below.  `unreached`, `not_applicable` and
        # any status outside the taxonomy are already refused above for every
        # entry, diagnostic ones included; what the diagnostic label buys is
        # only that `failed`/`evidence_absent` do not block, which is the
        # declared posture for the four local fit gates until microcosm#762
        # arms them.
        expected_criticality = (
            "diagnostic"
            if entry_id in _UK_GATE_BATTERY_DIAGNOSTIC_IDS
            else "release_blocking"
        )
        criticality = outcome.get("criticality")
        if criticality != expected_criticality:
            failures.append(
                f"{owner}.criticality must be {expected_criticality!r} per the "
                f"committed spec, got {criticality!r}."
            )
        elif criticality == "release_blocking" and not _uk_gate_battery_entry_ships(
            outcome, waived=str(entry_id) in waived
        ):
            # Shippability is recomputed here, per entry, instead of
            # trusting the report's own shippable flag.
            failures.append(
                f"{owner} is release-blocking with status {status!r}; the "
                "release cannot ship it."
                + _uk_gate_battery_waiver_note(outcome, waived=str(entry_id) in waived)
            )
        details = outcome.get("details")
        failures_list = outcome.get("failures")
        if not isinstance(details, Mapping):
            failures.append(f"{owner}.details must be an object.")
        if not isinstance(failures_list, list):
            failures.append(f"{owner}.failures must be a list.")
            continue
        if not isinstance(details, Mapping):
            continue

        # Mirror the producer-side GateResult/GateOutcome envelope here: the
        # data shard cannot import those build-side classes, but a
        # release report must still preserve their projected invariants.
        reason = outcome.get("reason")
        if status == "passed":
            if failures_list != []:
                failures.append(f"{owner} passed entries cannot carry failure text.")
            if reason is not None:
                failures.append(f"{owner} passed entries cannot carry a reason.")
        elif status == "failed":
            if not failures_list or any(
                not isinstance(item, str) or not item.strip() for item in failures_list
            ):
                failures.append(
                    f"{owner} failed entries must carry non-empty failure text."
                )
            if reason is not None:
                failures.append(f"{owner} failed entries cannot carry a reason.")
        elif status in {"not_applicable", "evidence_absent"}:
            if failures_list != []:
                failures.append(f"{owner} {status} entries cannot carry failure text.")
            if dict(details) != {}:
                failures.append(f"{owner} {status} entries cannot carry details.")
            if not isinstance(reason, str) or not reason.strip():
                failures.append(
                    f"{owner} {status} entries must carry a non-empty string reason."
                )
        valid_gates[str(entry_id)] = outcome

    preflight_coverage = valid_gates.get("uk_release_input_coverage_manifest_current")
    if preflight_coverage is not None:
        if preflight_coverage.get("status") != "passed":
            failures.append(f"{file} the manifest-currency preflight must have passed.")
        elif dict(preflight_coverage.get("details", {})) != {
            "check": "manifest_current"
        }:
            failures.append(
                f"{file} the manifest-currency preflight details must be "
                "exactly {'check': 'manifest_current'}."
            )
    roster = valid_gates.get("uk_release_family_build_stages")
    if roster is not None and set(roster.get("details", {})) != {"stage_names"}:
        failures.append(
            f"{file} the build-stage roster details must carry exactly 'stage_names'."
        )

    # The observable detail schemas are the same gate implementations the
    # legacy report carried, re-keyed by entry id; project the evaluated
    # entries back onto the legacy names and reuse the checks verbatim.
    projected = {
        _UK_GATE_BATTERY_ENTRY_LEGACY_NAMES[entry_id]: {
            "passed": outcome.get("status") == "passed",
            "failures": list(outcome.get("failures", ())),
            "details": dict(outcome.get("details", {})),
        }
        for entry_id, outcome in valid_gates.items()
        if entry_id in _UK_GATE_BATTERY_ENTRY_LEGACY_NAMES
        and outcome.get("status") in ("passed", "failed")
    }
    _check_uk_terminal_gate_observables(
        projected,
        calibration_diagnostics=calibration_diagnostics,
        failures=failures,
    )

    release_evidence = report.get("release_evidence")
    if not isinstance(release_evidence, Mapping) or set(release_evidence) != {
        "calibration_diagnostics_sha256"
    }:
        failures.append(
            f"{file} release_evidence must carry exactly "
            "'calibration_diagnostics_sha256'."
        )
    else:
        _check_sha256_field(
            filename=file,
            owner="release_evidence.calibration_diagnostics_sha256",
            value=release_evidence.get("calibration_diagnostics_sha256"),
            failures=failures,
        )
        if (
            calibration_diagnostics_sha256 is not None
            and release_evidence.get("calibration_diagnostics_sha256")
            != calibration_diagnostics_sha256
        ):
            failures.append(
                f"{file} release_evidence.calibration_diagnostics_sha256 "
                "must match the local calibration_diagnostics.json bytes."
            )

    evidence = report.get("evidence_sha256")
    if not isinstance(evidence, Mapping):
        failures.append(f"{file} evidence_sha256 must be an object.")
        evidence = {}
    unexpected_evidence = sorted(
        str(key) for key in set(evidence) - _UK_GATE_BATTERY_EVIDENCE_IDS
    )
    if unexpected_evidence:
        failures.append(
            f"{file} evidence_sha256 has keys outside the evidence-bearing "
            f"entries: {unexpected_evidence}."
        )
    for entry_id in sorted(_UK_GATE_BATTERY_EVIDENCE_IDS):
        evaluated = valid_gates.get(entry_id, {}).get("status") in (
            "passed",
            "failed",
        )
        if evaluated and entry_id not in evidence:
            failures.append(
                f"{file} evidence_sha256 is missing the evaluated "
                f"evidence-bearing entry {entry_id!r}."
            )
        if not evaluated and entry_id in evidence:
            failures.append(
                f"{file} evidence_sha256 carries {entry_id!r} although the "
                "entry did not evaluate."
            )
    for entry_id, digest in evidence.items():
        _check_sha256_field(
            filename=file,
            owner=f"evidence_sha256[{entry_id!r}]",
            value=digest,
            failures=failures,
        )
    if (
        "uk_degenerate_release_surface" in evidence
        and evidence.get("uk_degenerate_release_surface")
        != _UK_GATE_BATTERY_DEGENERATE_EVIDENCE_SHA256
    ):
        failures.append(
            f"{file} uk_degenerate_release_surface evidence digest must bind "
            "the committed exclusion register; an overridden register is "
            "never releasable."
        )
    if build_manifest is not None:
        build_evidence = build_manifest.get("terminal_gate_evidence")
        if isinstance(build_evidence, Mapping) and dict(build_evidence) != dict(
            evidence
        ):
            failures.append(
                f"{file} evidence_sha256 must exactly match "
                "build_manifest.json terminal_gate_evidence."
            )

    attestation = report.get("attestation")
    if not isinstance(attestation, Mapping):
        failures.append(f"{file} attestation must be an object.")
        return
    required_attestation_fields = {
        "schema_version",
        "producer",
        "country",
        "release_id",
        "release_candidate",
        "synthetic_smoke",
        "spec_fingerprint",
        "gates_manifest_sha256",
        "policy_sha256",
        "phases",
        "phases_evaluated",
        "blocked_at_phase",
        "release_evidence",
        "evidence_sha256",
        "gate_outcomes_sha256",
    }
    if (
        set(attestation) - _UK_GATE_BATTERY_RUN_POLICY_FIELDS
        != required_attestation_fields
    ):
        failures.append(
            f"{file} attestation must contain exactly "
            f"{sorted(required_attestation_fields)}, and may carry "
            f"{sorted(_UK_GATE_BATTERY_RUN_POLICY_FIELDS)}; got "
            f"{sorted(map(str, attestation))}."
        )
    attestation_schema = attestation.get("schema_version")
    if (
        type(attestation_schema) is not int
        or attestation_schema != _UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION
    ):
        failures.append(
            f"{file} attestation.schema_version must be the integer "
            f"{_UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION}."
        )
    if attestation.get("producer") != _UK_GATE_BATTERY_PRODUCER:
        failures.append(
            f"{file} attestation.producer must name the shared gate-battery executor."
        )
    for field in (
        "country",
        "release_id",
        "release_candidate",
        "synthetic_smoke",
        "spec_fingerprint",
        "gates_manifest_sha256",
        "policy_sha256",
        "phases",
        "phases_evaluated",
        "blocked_at_phase",
        "release_evidence",
        "evidence_sha256",
    ):
        if attestation.get(field) != report.get(field):
            failures.append(
                f"{file} attestation.{field} must equal the report body's {field}."
            )
    expected_gate_outcomes_sha = _canonical_sha256(
        {str(entry_id): outcome for entry_id, outcome in gates.items()}
    )
    if attestation.get("gate_outcomes_sha256") != expected_gate_outcomes_sha:
        failures.append(
            f"{file} attestation.gate_outcomes_sha256 does not match gates."
        )


def _check_uk_certification_reference(
    reference: object, *, field: str, file: str, failures: list[str]
) -> None:
    """The national build a UK build was compared with: ``reference`` in a UK
    certification, ``comparison.reference`` in the shared record."""

    if (
        not isinstance(reference, Mapping)
        or set(reference) != _UK_CERTIFICATION_REFERENCE_FIELDS
    ):
        failures.append(
            f"{file} {field} must name the build the cut was compared with: "
            f"exactly {sorted(_UK_CERTIFICATION_REFERENCE_FIELDS)}."
        )
        return
    package = reference.get("built_with_model_package")
    if (
        reference.get("release") != _UK_NATIONAL_RELEASE_ID
        or not isinstance(reference.get("build"), str)
        or not reference.get("build")
        or not isinstance(reference.get("filename"), str)
        or not reference.get("filename")
        or not isinstance(reference.get("sha256"), str)
        or not _SHA256_RE.fullmatch(reference.get("sha256"))
        or not isinstance(package, Mapping)
        or set(package) != {"name", "version"}
        or package.get("name") != "policyengine-uk"
        or not isinstance(package.get("version"), str)
        or reference.get("selection") not in _UK_CERTIFICATION_REFERENCE_SELECTIONS
    ):
        failures.append(
            f"{file} {field} must be a build of {_UK_NATIONAL_RELEASE_ID} "
            "with its file name, sha256 digest, built-with policyengine-uk "
            "version and selection (current or pinned)."
        )


def _check_uk_certification_parent_spine(
    parent_spine: object, *, field: str, file: str, failures: list[str]
) -> None:
    parent_sha = (
        parent_spine.get("sha256") if isinstance(parent_spine, Mapping) else None
    )
    if not isinstance(parent_sha, str) or not _SHA256_RE.match(parent_sha):
        failures.append(
            f"{file} {field}.sha256 must be the sha256 hex digest of the "
            "spine the calibration recorded as its parent."
        )


def _uk_certification_parts_passed(
    parts: object, *, field: str, file: str, failures: list[str]
) -> bool | None:
    """Check the three parts' summaries; whether every part fully passed.

    Returns ``None`` when ``parts`` does not name exactly the three parts, and
    the remaining content checks then do not run.
    """

    if not isinstance(parts, Mapping) or set(parts) != set(
        _UK_CERTIFICATION_PART_SCOPES
    ):
        failures.append(
            f"{file} {field} must be exactly "
            f"{sorted(_UK_CERTIFICATION_PART_SCOPES)}, got "
            f"{sorted(parts) if isinstance(parts, Mapping) else parts!r}."
        )
        return None
    all_passed = True
    for part_name, expected_scope in _UK_CERTIFICATION_PART_SCOPES.items():
        part = parts[part_name]
        if not isinstance(part, Mapping):
            failures.append(f"{file} {field}.{part_name} must be an object.")
            all_passed = False
            continue
        if sorted(part.get("entry_ids", ())) != sorted(expected_scope):
            failures.append(
                f"{file} {field}.{part_name}.entry_ids must equal the declared "
                f"{part_name} scope."
            )
            all_passed = False
        expected_phases = list(_UK_CERTIFICATION_PART_PHASES[part_name])
        if list(part.get("phases", ())) != expected_phases:
            failures.append(
                f"{file} {field}.{part_name}.phases must be {expected_phases}, "
                f"got {part.get('phases')!r}."
            )
        for digest, expected_digest in _UK_CERTIFICATION_PART_DIGESTS[
            part_name
        ].items():
            if part.get(digest) != expected_digest:
                failures.append(
                    f"{file} {field}.{part_name}.{digest} does not match the "
                    "committed spec's scoped manifest digest."
                )
        statuses = part.get("statuses")
        expected_statuses = {"passed": len(expected_scope)}
        if statuses != expected_statuses:
            failures.append(
                f"{file} {field}.{part_name}.statuses must be "
                f"{expected_statuses}, got {statuses!r}: shippability is "
                "recomputed from the parts, and only a fully-passed part "
                "certifies."
            )
            all_passed = False
        part_sha = part.get("sha256")
        if not isinstance(part_sha, str) or not _SHA256_RE.fullmatch(part_sha):
            failures.append(
                f"{file} {field}.{part_name}.sha256 must be a sha256 hex digest."
            )
    return all_passed


def _check_uk_certification_mirrored_scopes(*, file: str, failures: list[str]) -> None:
    # The union and overlap are properties of the mirrored scopes; assert
    # them against the full entry-id mirror so the three constants cannot
    # drift apart silently.
    union: dict[str, int] = {}
    for scope in _UK_CERTIFICATION_PART_SCOPES.values():
        for gate_id in scope:
            union[gate_id] = union.get(gate_id, 0) + 1
    if set(union) | set(_UK_CERTIFICATION_EXCLUDED_GATE_IDS) != (
        _UK_CHECK_FILE_ENTRY_IDS
    ):
        failures.append(
            f"{file} mirrored part scopes plus certification exclusions do not "
            "cover the declared gate-entry set."
        )
    overlap = sorted(gate_id for gate_id, count in union.items() if count > 1)
    if overlap:
        failures.append(
            f"{file} mirrored part scopes name entries in more than one part: "
            f"{overlap}."
        )


def _check_uk_certification_spec(
    spec: object, *, field: str, file: str, failures: list[str]
) -> None:
    if not isinstance(spec, Mapping):
        failures.append(f"{file} {field} must be an object.")
        return
    for digest, expected in (
        ("gates_manifest_sha256", _UK_CHECK_FILE_GATES_MANIFEST_SHA256),
        ("policy_sha256", _UK_CHECK_FILE_POLICY_SHA256),
        ("spec_fingerprint", _UK_CHECK_FILE_SPEC_FINGERPRINT),
    ):
        if spec.get(digest) != expected:
            failures.append(
                f"{file} {field}.{digest} does not match the committed "
                "full-manifest pin."
            )
    if spec.get("declared_entry_count") != len(_UK_CHECK_FILE_ENTRY_IDS):
        failures.append(
            f"{file} {field}.declared_entry_count must be "
            f"{len(_UK_CHECK_FILE_ENTRY_IDS)}."
        )
    if list(spec.get("declared_phases", ())) != list(_UK_CHECK_FILE_STAGES):
        failures.append(
            f"{file} {field}.declared_phases must be {list(_UK_CHECK_FILE_STAGES)}."
        )
    if list(spec.get("certification_excluded_gate_ids", ())) != sorted(
        _UK_CERTIFICATION_EXCLUDED_GATE_IDS
    ):
        failures.append(
            f"{file} {field}.certification_excluded_gate_ids must be "
            f"{sorted(_UK_CERTIFICATION_EXCLUDED_GATE_IDS)}."
        )


def _check_uk_certification_diagnostics(
    recorded_sha256: object,
    calibration_diagnostics_sha256: str | None,
    *,
    field: str,
    file: str,
    failures: list[str],
) -> None:
    if (
        calibration_diagnostics_sha256 is not None
        and recorded_sha256 != calibration_diagnostics_sha256
    ):
        failures.append(
            f"{file} {field} does not match the release's "
            "calibration_diagnostics.json bytes."
        )


def _check_uk_certification_verdict(
    claimed: bool, all_passed: bool, *, flag: str, file: str, failures: list[str]
) -> None:
    """Shippability is recomputed from the parts, never read off the flag."""

    if not claimed or not all_passed:
        failures.append(
            f"{file} does not certify a shippable candidate: {flag} must "
            "be true and every part fully passed."
        )


def _check_uk_release_certification(
    certification: Mapping,
    *,
    release_id: str,
    calibration_diagnostics_sha256: str | None,
    failures: list[str],
) -> None:
    """Validate the multi-part release certification (microcosm#757 B5).

    The certification is the only artifact that may carry a UK shippability
    verdict: its parts must union to the full declared gate-entry set with
    no gap and no overlap, each part pinned to the committed spec's scoped
    digests, and every release-blocking entry passed. Shippability is
    recomputed from the parts, never read off the flag. The certification
    carries no signature: the release manifest records its SHA-256
    (:func:`_check_uk_certification_manifest_binding`).

    The shared record's UK part gets the same content checks
    (:func:`_check_uk_part_of_release_certification`).
    """

    file = _UK_RELEASE_CERTIFICATION_FILE
    schema = certification.get("schema_version")
    schema_failure = (
        f"{file} schema_version must be the integer "
        f"{_UK_RELEASE_CERTIFICATION_SCHEMA_VERSION}, got {schema!r}."
    )
    actual_fields = set(certification)
    if actual_fields != _UK_CERTIFICATION_REQUIRED_FIELDS:
        missing = sorted(_UK_CERTIFICATION_REQUIRED_FIELDS - actual_fields)
        unexpected = sorted(actual_fields - _UK_CERTIFICATION_REQUIRED_FIELDS)
        failures.append(
            f"{file} must carry exactly the certification fields; "
            f"missing {missing}, unexpected {unexpected}."
        )
        # A certification of an older schema (schema 2 carried an
        # attestation block) also names the schema it needs.
        if "schema_version" in certification and (
            schema != _UK_RELEASE_CERTIFICATION_SCHEMA_VERSION
        ):
            failures.append(schema_failure)
        return
    if type(schema) is not int or schema != _UK_RELEASE_CERTIFICATION_SCHEMA_VERSION:
        failures.append(schema_failure)
        return
    if certification.get("kind") != _UK_RELEASE_CERTIFICATION_KIND:
        failures.append(
            f"{file} kind must be {_UK_RELEASE_CERTIFICATION_KIND!r}, got "
            f"{certification.get('kind')!r}."
        )
    if certification.get("country") != "uk":
        failures.append(f"{file} country must be 'uk'.")
    if certification.get("release_id") != release_id:
        failures.append(
            f"{file} release_id {certification.get('release_id')!r} does not "
            f"match the release under validation ({release_id!r})."
        )
    _check_uk_certification_reference(
        certification.get("reference"),
        field="reference",
        file=file,
        failures=failures,
    )
    _check_uk_certification_since_baseline(
        certification.get("since_baseline"), file=file, failures=failures
    )
    reform_validation = certification.get("reform_validation")
    reform_ids = (
        reform_validation.get("reform_ids")
        if isinstance(reform_validation, Mapping)
        else None
    )
    if (
        not isinstance(reform_validation, Mapping)
        or set(reform_validation) != _UK_CERTIFICATION_REFORM_VALIDATION_FIELDS
        or reform_validation.get("filename") != _UK_CERTIFICATION_REFORM_VALIDATION_FILE
        or not isinstance(reform_ids, list)
        or not reform_ids
        or not all(isinstance(reform_id, str) and reform_id for reform_id in reform_ids)
        or len(set(reform_ids)) != len(reform_ids)
    ):
        failures.append(
            f"{file} reform_validation must name "
            f"{_UK_CERTIFICATION_REFORM_VALIDATION_FILE!r}, its sha256 digest "
            "and the ids of the reforms it scored, and nothing else."
        )
    _check_uk_certification_parent_spine(
        certification.get("parent_spine"),
        field="parent_spine",
        file=file,
        failures=failures,
    )
    all_passed = _uk_certification_parts_passed(
        certification.get("parts"), field="parts", file=file, failures=failures
    )
    if all_passed is None:
        return
    _check_uk_certification_mirrored_scopes(file=file, failures=failures)
    _check_uk_certification_spec(
        certification.get("spec"), field="spec", file=file, failures=failures
    )
    _check_uk_certification_diagnostics(
        certification.get("diagnostics_sha256"),
        calibration_diagnostics_sha256,
        field="diagnostics_sha256",
        file=file,
        failures=failures,
    )
    _check_uk_certification_verdict(
        certification.get("shippable") is True,
        all_passed,
        flag="shippable",
        file=file,
        failures=failures,
    )


def _check_certification_file_bindings(
    bindings: list[tuple[str, str, object]],
    release_dir: Path,
    failures: list[str],
) -> None:
    """Hold each file a certification records to the digest it records.

    Each binding is the field that records the file, the file's name, and
    the recorded SHA-256. A file that is missing, or whose bytes differ, is
    refused here rather than validating on the digest fields alone.
    """

    for owner, filename, recorded_sha in bindings:
        path = release_dir / filename
        if not path.is_file():
            failures.append(
                f"{_UK_RELEASE_CERTIFICATION_FILE} records {owner} but the "
                f"release directory is missing {filename!r}."
            )
            continue
        if not isinstance(recorded_sha, str) or not _SHA256_RE.fullmatch(recorded_sha):
            # Refuse, never skip: the parts block is shape-checked elsewhere
            # but the score receipt's and reform validation's digests are
            # not, and a malformed digest must not leave its evidence file
            # unbound.
            failures.append(
                f"{_UK_RELEASE_CERTIFICATION_FILE} {owner}.sha256 is not a "
                f"sha256 digest; {filename!r} cannot be bound."
            )
            continue
        if _sha256(path) != recorded_sha:
            failures.append(
                f"{filename} does not match the certification's {owner}.sha256."
            )


def _check_uk_certification_evidence_binding(
    certification: Mapping,
    release_dir: Path,
    failures: list[str],
) -> None:
    """Bind every recorded evidence digest to the local file's actual bytes.

    The certification records the part-report, score-receipt and
    reform-validation digests; a release directory whose copies were
    removed or rewritten must refuse here, not validate on the digest
    fields alone.
    """

    parts = certification.get("parts")
    parts = parts if isinstance(parts, Mapping) else {}
    bindings: list[tuple[str, str, object]] = []
    for part, filename in _UK_CERTIFICATION_PART_EVIDENCE_FILES.items():
        part_payload = parts.get(part)
        recorded_sha = (
            part_payload.get("sha256") if isinstance(part_payload, Mapping) else None
        )
        bindings.append((f"parts.{part}", filename, recorded_sha))
    score_receipt = certification.get("score_receipt")
    bindings.append(
        (
            "score_receipt",
            _UK_CERTIFICATION_SCORE_RECEIPT_FILE,
            score_receipt.get("sha256") if isinstance(score_receipt, Mapping) else None,
        )
    )
    reform_validation = certification.get("reform_validation")
    bindings.append(
        (
            "reform_validation",
            _UK_CERTIFICATION_REFORM_VALIDATION_FILE,
            reform_validation.get("sha256")
            if isinstance(reform_validation, Mapping)
            else None,
        )
    )
    _check_certification_file_bindings(bindings, release_dir, failures)


def _check_certification_listing(
    release_manifest: Mapping,
    listed_files: list[tuple[str, str | None]],
    failures: list[str],
) -> None:
    """The release manifest lists each file with its SHA-256.

    Each entry is a file name and the digest the certification records for
    it, or ``None`` for a file whose digest the certification does not
    record (the certification itself). The local-artifact hash check then
    holds every listed file to its listed digest.
    """

    for filename, recorded_sha in listed_files:
        listed = _artifact_by_path(release_manifest, filename)
        if listed is None or not (
            isinstance(listed.get("sha256"), str)
            and _SHA256_RE.fullmatch(listed["sha256"])
        ):
            failures.append(
                f"release_manifest.json must list {filename!r} with its sha256 "
                "digest; the certification is bound to the release by those "
                "digests."
            )
        elif recorded_sha is not None and listed["sha256"] != recorded_sha:
            failures.append(
                f"release_manifest.json lists {filename!r} with a sha256 digest "
                f"other than the one {_UK_RELEASE_CERTIFICATION_FILE} records."
            )


def _national_dataset_artifact(
    release_manifest: Mapping,
) -> tuple[object, Mapping | None]:
    """The release manifest's national dataset key and its artifact entry,
    or ``None`` for an entry the manifest does not have."""

    artifacts = release_manifest.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, Mapping) else {}
    defaults = release_manifest.get("default_datasets")
    dataset_key = defaults.get("national") if isinstance(defaults, Mapping) else None
    dataset = artifacts.get(dataset_key) if isinstance(dataset_key, str) else None
    return dataset_key, dataset if isinstance(dataset, Mapping) else None


def _check_certification_dataset(
    certified_sha: object,
    release_manifest: Mapping,
    *,
    field: str,
    failures: list[str],
) -> None:
    """The certified dataset is the release manifest's national dataset."""

    dataset_key, dataset = _national_dataset_artifact(release_manifest)
    if dataset is None or certified_sha != dataset.get("sha256"):
        failures.append(
            f"{_UK_RELEASE_CERTIFICATION_FILE} {field} must equal the release "
            f"manifest's national dataset ({dataset_key!r}) sha256: the "
            "certification certifies the file the release ships."
        )


def _check_uk_certification_manifest_binding(
    certification: Mapping,
    release_manifest: Mapping | None,
    failures: list[str],
) -> None:
    """Tie the certification and its evidence to the release manifest.

    Nothing is signed, so the SHA-256 digests are the whole binding: the
    manifest must list the certification and each file it certifies (the
    local-artifact hash check then holds every listed file to its digest),
    and the certified dataset must be the manifest's national dataset.
    """

    file = _UK_RELEASE_CERTIFICATION_FILE
    if release_manifest is None:
        failures.append(
            f"{file} cannot be bound to the release: release_manifest.json "
            "did not load."
        )
        return
    _check_certification_listing(
        release_manifest,
        [
            (filename, None)
            for filename in (
                _UK_RELEASE_CERTIFICATION_FILE,
                *_UK_CERTIFICATION_PART_EVIDENCE_FILES.values(),
                _UK_CERTIFICATION_SCORE_RECEIPT_FILE,
                _UK_CERTIFICATION_REFORM_VALIDATION_FILE,
            )
        ],
        failures,
    )
    candidate = certification.get("candidate")
    _check_certification_dataset(
        candidate.get("sha256") if isinstance(candidate, Mapping) else None,
        release_manifest,
        field="candidate.sha256",
        failures=failures,
    )


# --- Certifications made before the shared record (tracker task 7b · 6) ---
# Upload accepts the formats main had just before the shared record, with the
# checks main had then, until Anthony says no build certified before that
# change remains. Remove these two functions and their calls then.


def _check_old_format_uk_release_certification(
    certification: Mapping,
    *,
    release_id: str,
    release_dir: Path,
    release_manifest: Mapping | None,
    calibration_diagnostics_sha256: str | None,
    failures: list[str],
) -> None:
    """A UK certification of kind ``uk_release_certification``, checked as
    before the shared record. A file of any other kind but the shared one
    takes these checks too, which refuse it."""

    _check_uk_release_certification(
        certification,
        release_id=release_id,
        calibration_diagnostics_sha256=calibration_diagnostics_sha256,
        failures=failures,
    )
    _check_uk_certification_evidence_binding(certification, release_dir, failures)
    _check_uk_certification_manifest_binding(certification, release_manifest, failures)


def _check_old_format_us_certification(
    build_manifest: Mapping | None,
    release_manifest: Mapping | None,
    *,
    release_id: str,
    failures: list[str],
) -> None:
    """A US build with no shared record: certified before it existed, it
    carries a ``certification`` block in both manifests instead."""

    carriers = [
        name
        for name, manifest in (
            ("build_manifest.json", build_manifest),
            ("release_manifest.json", release_manifest),
        )
        if isinstance(manifest, Mapping)
        and isinstance(manifest.get("certification"), Mapping)
    ]
    if len(carriers) == 2:
        return
    failures.append(
        f"{RELEASE_CERTIFICATION_FILENAME} is missing: certification writes it "
        f"for every build of {release_id} (tools/certify_build.py). A build "
        "certified before that record existed carries a 'certification' "
        "block in both manifests instead, and "
        + (
            f"only {carriers[0]} carries one."
            if carriers
            else "neither manifest carries one."
        )
    )


# --- The shared certification record (tracker task 7b · 6) -----------------


def _artifact_key_by_path(release_manifest: Mapping, path: str) -> str | None:
    artifacts = release_manifest.get("artifacts")
    if not isinstance(artifacts, Mapping):
        return None
    for key, artifact in artifacts.items():
        if isinstance(artifact, Mapping) and artifact.get("path") == path:
            return key
    return None


#: The reform validation a US record names in its own ``reform_validation``
#: field, never in ``checks``.
_US_REFORM_VALIDATION_FILE = "reform_validation.json"
#: The scorecard of US certification's comparison with a build of the
#: national release (microcosm#1889), which a US record names in its
#: ``comparison.report``: ``US_CERTIFICATION_COMPARISON_FILE`` in
#: ``microcosm.build.us_runtime.certification_comparison``.
_US_COMPARISON_SCORECARD_FILE = "us_certification_comparison.json"


def _check_us_part_of_release_certification(
    record: Mapping,
    release_manifest: Mapping,
    failures: list[str],
    *,
    check_reports: bool = True,
) -> None:
    """A US record keys each check report by its release-manifest artifact
    key, and names each check report of the US check set
    (:data:`microcosm.data.release_certification.RELEASE_CERTIFICATION_US_CHECK_FILES`)
    the reform validation and the comparison's scorecard that the release
    manifest lists. The listing check in :func:`_check_release_certification`
    holds each named file to the manifest's SHA-256. The shape check holds
    the evidence failure owners to the tier, and the comparison's summary to
    the comparison. Without ``check_reports`` (a release that ships
    ``check_results.json``) the check reports are not named or keyed."""

    file = RELEASE_CERTIFICATION_FILENAME
    artifacts = release_manifest.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, Mapping) else {}
    checks = record["checks"] if check_reports else {}
    for key in RELEASE_CERTIFICATION_US_CHECK_FILES if check_reports else ():
        listed = artifacts.get(key)
        if not isinstance(listed, Mapping):
            continue
        entry = checks.get(key)
        if entry is None:
            failures.append(
                f"{file} checks must name {key!r}, the check report "
                f"release_manifest.json lists as {listed.get('path')!r}: a US "
                "record names every check report of the US check set that the "
                "release ships."
            )
        elif entry["filename"] != listed.get("path"):
            failures.append(
                f"{file} checks.{key} must name {listed.get('path')!r}, the file "
                f"release_manifest.json lists under {key!r}; got "
                f"{entry['filename']!r}."
            )
    if _artifact_by_path(release_manifest, _US_REFORM_VALIDATION_FILE) is not None:
        named = record["reform_validation"]
        named_file = None if named is None else named["filename"]
        if named_file != _US_REFORM_VALIDATION_FILE:
            failures.append(
                f"{file} reform_validation must name "
                f"{_US_REFORM_VALIDATION_FILE!r}, which release_manifest.json "
                f"lists; got {named_file!r}."
            )
    if _artifact_by_path(release_manifest, _US_COMPARISON_SCORECARD_FILE) is not None:
        comparison = record["comparison"]
        named_file = None if comparison is None else comparison["report"]["filename"]
        if named_file != _US_COMPARISON_SCORECARD_FILE:
            failures.append(
                f"{file} comparison.report must name "
                f"{_US_COMPARISON_SCORECARD_FILE!r}, which release_manifest.json "
                f"lists; got {named_file!r}."
            )
    for name, entry in checks.items():
        listed_under = _artifact_key_by_path(release_manifest, entry["filename"])
        if listed_under is not None and listed_under != name:
            failures.append(
                f"{RELEASE_CERTIFICATION_FILENAME} checks.{name} names "
                f"{entry['filename']!r}, which release_manifest.json lists "
                f"under {listed_under!r}; a US check is keyed by its artifact "
                "key."
            )


def _check_uk_part_of_release_certification(
    record: Mapping,
    *,
    calibration_diagnostics_sha256: str | None,
    failures: list[str],
    check_reports: bool = True,
) -> None:
    """The content checks a UK certification gets, on the shared record.

    The record's checks are the three parts' reports, each the file its
    part summary records, its comparison names the reference build and the
    score receipt, and its ``reform_validation`` names
    ``reform_validation.json``: a UK build scores HMRC's ready-reckoner
    changes before it is certified (tracker task 7b · 4). The shared check in
    :func:`_check_release_certification` binds that file to its digest and
    to the release manifest's listing.

    Without ``check_reports`` (a release that ships ``check_results.json``
    and ``verification_report.json``) the record's check reports, the
    mirrored scopes and the ``certified`` verdict are left to those files;
    the part digests and spec pins are compared with the contract's fixed
    values as before, because they refuse a folder uploaded by code whose UK
    check file changed after certification, and the diagnostics digest with
    the shipped ``calibration_diagnostics.json``, because the record must
    describe the files the folder ships.
    """

    file = RELEASE_CERTIFICATION_FILENAME
    uk_part = record["uk"]
    reform_validation = record["reform_validation"]
    named_reform_validation = (
        None if reform_validation is None else reform_validation["filename"]
    )
    if named_reform_validation != _UK_CERTIFICATION_REFORM_VALIDATION_FILE:
        failures.append(
            f"{file} reform_validation must name "
            f"{_UK_CERTIFICATION_REFORM_VALIDATION_FILE!r}, the reform "
            "validation a UK build is certified with; got "
            f"{named_reform_validation!r}."
        )
    comparison = record["comparison"]
    if comparison is None:
        failures.append(
            f"{file} comparison must name the national build this build was "
            "compared with and its score receipt; a UK record carries both."
        )
    else:
        _check_uk_certification_reference(
            comparison["reference"],
            field="comparison.reference",
            file=file,
            failures=failures,
        )
        report_name = comparison["report"]["filename"]
        if report_name != _UK_CERTIFICATION_SCORE_RECEIPT_FILE:
            failures.append(
                f"{file} comparison.report must name "
                f"{_UK_CERTIFICATION_SCORE_RECEIPT_FILE!r}, the score receipt, "
                f"got {report_name!r}."
            )
    _check_uk_certification_since_baseline(
        uk_part["since_baseline"],
        file=file,
        failures=failures,
        field="uk.since_baseline",
    )
    _check_uk_certification_parent_spine(
        uk_part["parent_spine"], field="uk.parent_spine", file=file, failures=failures
    )
    all_passed = _uk_certification_parts_passed(
        uk_part["parts"], field="uk.parts", file=file, failures=failures
    )
    if not check_reports:
        if all_passed is not None:
            _check_uk_certification_spec(
                uk_part["spec"], field="uk.spec", file=file, failures=failures
            )
            _check_uk_certification_diagnostics(
                uk_part["diagnostics_sha256"],
                calibration_diagnostics_sha256,
                field="uk.diagnostics_sha256",
                file=file,
                failures=failures,
            )
        return
    checks = record["checks"]
    if set(checks) != set(_UK_CERTIFICATION_PART_EVIDENCE_FILES):
        failures.append(
            f"{file} checks must be exactly "
            f"{sorted(_UK_CERTIFICATION_PART_EVIDENCE_FILES)} for a UK build, "
            f"its three certification parts; got {sorted(checks)}."
        )
    for part, filename in _UK_CERTIFICATION_PART_EVIDENCE_FILES.items():
        entry = checks.get(part)
        if entry is None:
            continue
        if entry["filename"] != filename:
            failures.append(
                f"{file} checks.{part} must name {filename!r}, got "
                f"{entry['filename']!r}."
            )
        summary = uk_part["parts"].get(part)
        part_sha = summary.get("sha256") if isinstance(summary, Mapping) else None
        if part_sha is not None and entry["sha256"] != part_sha:
            failures.append(
                f"{file} checks.{part}.sha256 must equal uk.parts.{part}.sha256: "
                "the check report is the part's report."
            )
    if all_passed is None:
        return
    _check_uk_certification_mirrored_scopes(file=file, failures=failures)
    _check_uk_certification_spec(
        uk_part["spec"], field="uk.spec", file=file, failures=failures
    )
    _check_uk_certification_diagnostics(
        uk_part["diagnostics_sha256"],
        calibration_diagnostics_sha256,
        field="uk.diagnostics_sha256",
        file=file,
        failures=failures,
    )
    _check_uk_certification_verdict(
        record["certified"] is True,
        all_passed,
        flag="certified",
        file=file,
        failures=failures,
    )


def _check_certified_dataset_filename(
    certified_filename: str, release_manifest: Mapping, failures: list[str]
) -> None:
    """The record names the release manifest's national dataset by its file
    name. A manifest without a national dataset fails the SHA-256 check.

    The record's other dataset and build record fields get only the shape
    check: no release manifest records the dataset's size, and no release
    ships the build record (a US build keeps it in its output folder, a UK
    build at the top of its build folder), so neither has a counterpart
    here.
    """

    dataset_key, dataset = _national_dataset_artifact(release_manifest)
    if dataset is not None and certified_filename != dataset.get("path"):
        failures.append(
            f"{RELEASE_CERTIFICATION_FILENAME} dataset.filename must name "
            f"{dataset.get('path')!r}, the release manifest's national dataset "
            f"({dataset_key!r}); got {certified_filename!r}."
        )


def _check_build_checks_list_the_record_s_overrides(
    record: Mapping, build_manifest: Mapping | None, failures: list[str]
) -> None:
    """The build checks' record lists every override the certification
    record lists.

    Certification gives the build checks the overrides it records, and
    upload, which runs those checks for a US certification whose own run of
    them refused the build, records them beside its own
    (``microcosm.data.release.complete_build_checks_at_upload``), so the
    build manifest's ``build_checks.overrides`` lists every override the
    build was given. The build checks run this contract before they write
    their record, so a build manifest without one, or with another build's,
    is not compared; ``microcosm.data.build_checks.recorded_build_checks``
    refuses a malformed one.
    """

    if not isinstance(build_manifest, Mapping):
        return
    build_checks = build_manifest.get("build_checks")
    if (
        not isinstance(build_checks, Mapping)
        or build_checks.get("build") != build_manifest.get("build")
        or not isinstance(build_checks.get("overrides"), list)
    ):
        return
    missing = [
        override
        for override in record["overrides"]
        if override not in build_checks["overrides"]
    ]
    if missing:
        failures.append(
            "build_manifest.json build_checks.overrides lacks "
            f"{', '.join(missing)}, which {RELEASE_CERTIFICATION_FILENAME} "
            "lists: the build checks are given every override certification "
            "was given, so their record lists all of the build's overrides."
        )


# ---------------------------------------------------------------------------
# check_results.json and verification_report.json (tracker task 2.1 · 6).
# The check results file name, each release's build-manifest parts, the
# promotion parts and the check-file path copy the build package's check
# files, check runner and writers, which the data package does not import;
# the build package's tests (test_gate_battery_contract_pins.py,
# TestCheckResultsMirrors) hold each of those copies equal to its source.
# ---------------------------------------------------------------------------
_CHECK_RESULTS_FILE = "check_results.json"
_VERIFICATION_REPORT_FILE = "verification_report.json"
#: The artifact key, and so the role, each new file is listed under.
_NEW_CHECK_FILE_KEYS = MappingProxyType(
    {
        _CHECK_RESULTS_FILE: "check_results",
        _VERIFICATION_REPORT_FILE: "verification_report",
    }
)
#: A source enrichment's ``release_type``, as
#: ``microcosm.data.source_enrichment.SOURCE_ENRICHMENT_RELEASE_TYPE`` names it
#: (that module imports this one).
_SOURCE_ENRICHMENT_RELEASE_TYPE = "source_enrichment"
#: The parts whose policy digest each release's build manifest records in
#: ``code.check_parts``: the parts the release's own build, certification and
#: assembler run, in their check file's order. Keyed by the release and the
#: release manifest's ``release_type``; a key whose ``release_type`` is
#: ``None`` holds for every ``release_type`` the release has no key of its own
#: for (:func:`_build_manifest_check_parts`). A source enrichment of either
#: kind runs one part, ``source_enrichment``. A Belgian build runs ``build``
#: in its graph and ``national_release`` in its assembly. A part of ``check_results.json``
#: in neither this list nor :data:`_PROMOTION_CHECK_PARTS` ran in another run
#: (the US ``base``, ``pool`` and ``release_check_preflight``, the UK
#: ``spine``), and its digest is compared with nothing.
_BUILD_MANIFEST_CHECK_PARTS: Mapping[tuple[str, str | None], tuple[str, ...]] = (
    MappingProxyType(
        {
            (US_NATIONAL_RELEASE_ID, None): ("national", "national_release"),
            (US_NATIONAL_RELEASE_ID, _SOURCE_ENRICHMENT_RELEASE_TYPE): (
                "source_enrichment",
            ),
            (US_RECEIPT_DONOR_RELEASE_ID, _SOURCE_ENRICHMENT_RELEASE_TYPE): (
                "source_enrichment",
            ),
            (US_LOCAL_RELEASE_ID, None): ("local",),
            (_UK_NATIONAL_RELEASE_ID, None): (
                "calibration",
                "national_feed",
                "national",
                "national_release",
            ),
            (_UK_DENSE_RELEASE_ID, None): (
                "calibration",
                "national",
                "local",
                "local_diagnostic",
                "local_release",
            ),
            **{
                (release, None): ("build", "national_release")
                for release in sorted(BE_RELEASES)
            },
        }
    )
)


def _build_manifest_check_parts(
    release_id: str, release_type: str | None = None
) -> tuple[str, ...] | None:
    """The parts ``code.check_parts`` names for a build of ``release_id``
    whose release manifest declares ``release_type``: the pair's own key in
    :data:`_BUILD_MANIFEST_CHECK_PARTS`, else the release's key for every
    ``release_type``; ``None`` when the contract names none."""

    parts = _BUILD_MANIFEST_CHECK_PARTS.get((release_id, release_type))
    if parts is None:
        parts = _BUILD_MANIFEST_CHECK_PARTS.get((release_id, None))
    return parts


#: The parts that decide whether a build may be promoted: they run when it is
#: promoted, so the report's build group leaves them out.
_PROMOTION_CHECK_PARTS = frozenset({"national_promotion", "local_promotion"})
#: Each country's check file, as ``check_run.checks_file_record`` names it.
_CHECKS_FILE_PATH = "packages/microcosm-build/src/microcosm/build/{country}/checks.json"


def _ships_check_results_and_report(
    release_manifest: Mapping | None, failures: list[str]
) -> bool:
    """Whether the release manifest lists both ``check_results.json`` and
    ``verification_report.json``, which then replace the older check reports
    (:func:`_check_check_results_and_report`).

    The two ship together: one listed without the other is a failure, and the
    folder is then checked as one that lists neither.
    """

    if not isinstance(release_manifest, Mapping):
        return False
    listed = [
        name
        for name in (_CHECK_RESULTS_FILE, _VERIFICATION_REPORT_FILE)
        if _artifact_by_path(release_manifest, name) is not None
    ]
    if len(listed) == 1:
        (present,) = listed
        missing = (
            _VERIFICATION_REPORT_FILE
            if present == _CHECK_RESULTS_FILE
            else _CHECK_RESULTS_FILE
        )
        failures.append(
            f"release_manifest.json lists {present!r} without {missing!r}: a "
            "build's check results and its verification report ship together."
        )
    return len(listed) == 2


#: microcosm-data supports Python 3.11, which has no type-parameter syntax.
_NewCheckFile = TypeVar("_NewCheckFile", CheckResultsV1, VerificationReportV1)


def _load_new_check_file(  # noqa: UP047
    release_dir: Path,
    release_manifest: Mapping,
    name: str,
    model: type[_NewCheckFile],
    description: str,
    failures: list[str],
) -> tuple[_NewCheckFile, bytes] | None:
    """One of the two new files, listed under its key with kind
    ``diagnostics``, parsed with its model, and its bytes; None, with the
    failure recorded, when it cannot be."""

    key = _NEW_CHECK_FILE_KEYS[name]
    listed_under = _artifact_key_by_path(release_manifest, name)
    if listed_under != key:
        failures.append(
            f"release_manifest.json must list {name!r} under {key!r}, its role; "
            f"it lists it under {listed_under!r}."
        )
    entry = _artifact_by_path(release_manifest, name)
    if isinstance(entry, Mapping) and entry.get("kind") != "diagnostics":
        failures.append(
            f"release_manifest.json artifact {listed_under!r} ({name!r}) kind must "
            f"be 'diagnostics', got {entry.get('kind')!r}."
        )
    path = release_dir / name
    if not path.is_file():
        failures.append(
            f"{name} is listed in release_manifest.json but is not in the release "
            "directory."
        )
        return None
    content = path.read_bytes()
    loaded = _load_json(path, failures)
    if loaded is None:
        return None
    try:
        document = model.model_validate(loaded)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(str(part) for part in problem['loc']) or '(top)'}: "
            f"{problem['msg']}"
            for problem in error.errors()[:5]
        )
        failures.append(f"{name} is not {description}: {problems}.")
        return None
    return document, content


def _builds_the_manifests_name(
    release_id: str, build_manifest: Mapping | None, release_manifest: Mapping | None
) -> list[str]:
    """The build each manifest names, in the build-folder layout; in the
    tagged layout a release is named after its build."""

    if not publishes_to_build_folder(release_id):
        return [release_id]
    return sorted(
        {
            manifest["build"]
            for manifest in (build_manifest, release_manifest)
            if isinstance(manifest, Mapping) and isinstance(manifest.get("build"), str)
        }
    )


def _check_check_results_and_report(
    release_dir: Path,
    *,
    release_id: str,
    build_manifest: Mapping | None,
    release_manifest: Mapping,
    failures: list[str],
    commit_checked: bool = False,
    release_type: str | None = None,
) -> None:
    """Check ``check_results.json`` and ``verification_report.json`` against
    the build they ship with.

    ``release_type`` is the release manifest's, which selects the release's
    parts in :data:`_BUILD_MANIFEST_CHECK_PARTS`
    (:func:`_build_manifest_check_parts`); a source enrichment passes it.

    ``commit_checked`` says the caller has already required the build
    manifest's full ``code.git_commit`` (the national contract's
    :func:`_check_build_manifest`), so a missing one is not reported twice.

    Both parse with their models (``CheckResultsV1``, ``VerificationReportV1``)
    and are listed under their roles with kind ``diagnostics``. The report
    names this release, the build both manifests name and the release's
    country, as the check results do; its ``build_commit`` is the build
    manifest's ``code.git_commit``. Every part ran under the country's check
    file. ``code.check_parts`` names exactly the release's parts in
    :data:`_BUILD_MANIFEST_CHECK_PARTS`, each with the ``run.policy_sha256``
    its part records in ``check_results.json``: the digest its writer copied
    from the part's own file, so a part that ran at an earlier commit, or in
    another run, is accepted as it was recorded. The report covers
    ``check_results.json`` by its path and SHA-256, and each data file it
    lists is a file the release manifest lists, with the same SHA-256; it
    lists every microdata file and, when the release ships it,
    ``calibration_diagnostics.json``. The build group passed, in the least
    strict mode of the parts other than the promotion parts, and agrees with
    those parts' results: each finished, and the group names exactly their
    blocking entries (:func:`_check_report_agrees_with_check_results`).

    The report's ``release_candidate`` and ``reduced_parts`` are compared
    with nothing: release candidacy is required by the files that require it
    today (the certification record's tier and shape, and the UK local-area
    gate report). A build of an annual release
    (:data:`US_ANNUAL_BASE_RELEASES`) carries its base build's two files,
    which are checked against the base build instead
    (:func:`_check_annual_build_s_base_report`).
    """

    if release_id in US_ANNUAL_BASE_RELEASES:
        _check_annual_build_s_base_report(
            release_dir,
            release_id=release_id,
            release_manifest=release_manifest,
            failures=failures,
        )
        return
    expected_parts = _build_manifest_check_parts(release_id, release_type)
    if expected_parts is None:
        failures.append(
            f"{_CHECK_RESULTS_FILE} and {_VERIFICATION_REPORT_FILE} ship only in a "
            "release whose build manifest records its check parts; the contract "
            f"names no check parts for {release_id!r}."
        )
        return
    loaded_results = _load_new_check_file(
        release_dir,
        release_manifest,
        _CHECK_RESULTS_FILE,
        CheckResultsV1,
        "a check results file",
        failures,
    )
    loaded_report = _load_new_check_file(
        release_dir,
        release_manifest,
        _VERIFICATION_REPORT_FILE,
        VerificationReportV1,
        "a verification report",
        failures,
    )
    if is_us_release(release_id):
        release_country = "us"
    elif is_be_release(release_id):
        release_country = "be"
    else:
        release_country = "uk"
    report_file = _VERIFICATION_REPORT_FILE
    if loaded_report is not None:
        report, _ = loaded_report
        if report.release != release_id:
            failures.append(
                f"{report_file} release {report.release!r} is not the release "
                f"under validation ({release_id!r})."
            )
        for named_build in _builds_the_manifests_name(
            release_id, build_manifest, release_manifest
        ):
            if report.build != named_build:
                failures.append(
                    f"{report_file} build {report.build!r} is not the build the "
                    f"manifests name ({named_build!r})."
                )
        if report.country != release_country:
            failures.append(
                f"{report_file} country {report.country!r} is not the release's "
                f"country ({release_country!r})."
            )
        code = (
            build_manifest.get("code") if isinstance(build_manifest, Mapping) else None
        )
        git_commit = code.get("git_commit") if isinstance(code, Mapping) else None
        if not isinstance(git_commit, str) or not _GIT_COMMIT_RE.fullmatch(git_commit):
            if not commit_checked:
                failures.append(
                    "build_manifest.json code.git_commit must be the build's "
                    f"40-character commit, which {report_file} build_commit "
                    f"names; got {git_commit!r}."
                )
        elif report.build_commit != git_commit:
            failures.append(
                f"{report_file} build_commit {report.build_commit!r} is not "
                f"build_manifest.json code.git_commit ({git_commit!r})."
            )
        _check_build_group_passed(report, failures)
        _check_report_data_files(report, release_manifest, failures)
    if loaded_results is None:
        return
    check_results, results_bytes = loaded_results
    results_file = _CHECK_RESULTS_FILE
    if check_results.country != release_country:
        failures.append(
            f"{results_file} country {check_results.country!r} is not the "
            f"release's country ({release_country!r})."
        )
    checks_file_path = _CHECKS_FILE_PATH.format(country=release_country)
    for part in check_results.parts:
        if part.checks_file.path != checks_file_path:
            failures.append(
                f"{results_file} part {part.part!r} checks_file.path "
                f"{part.checks_file.path!r} is not the {release_country} check "
                f"file ({checks_file_path!r})."
            )
    _check_build_manifest_check_parts(
        release_id, expected_parts, build_manifest, check_results.parts, failures
    )
    if loaded_report is None:
        return
    report, _ = loaded_report
    _check_report_covers_its_check_results(report, results_bytes, failures)
    _check_report_agrees_with_check_results(report, check_results, failures)
    build_modes = [
        part.run.mode
        for part in check_results.parts
        if part.part not in _PROMOTION_CHECK_PARTS
    ]
    if not build_modes:
        failures.append(
            f"{report_file} groups.build.mode cannot be checked: {results_file} "
            "holds only promotion parts."
        )
        return
    expected_mode = least_strict_check_group_mode(build_modes)
    if report.groups.build.mode != expected_mode:
        failures.append(
            f"{report_file} groups.build.mode is {report.groups.build.mode!r}, "
            f"but the least strict mode of the parts {results_file} holds, "
            f"promotion parts aside, is {expected_mode!r}."
        )


def _check_build_group_passed(
    report: VerificationReportV1, failures: list[str]
) -> None:
    """The report records that the build's own checks passed."""

    if report.groups.build.verdict != "passed":
        failures.append(
            f"{_VERIFICATION_REPORT_FILE} groups.build.verdict is "
            f"{report.groups.build.verdict!r}: a build ships only when its own "
            "checks passed."
        )


def _check_report_covers_its_check_results(
    report: VerificationReportV1, results_bytes: bytes, failures: list[str]
) -> None:
    """The report names ``check_results.json``, the file beside it, by its
    path and the SHA-256 of its bytes."""

    if report.check_results.path != _CHECK_RESULTS_FILE:
        failures.append(
            f"{_VERIFICATION_REPORT_FILE} check_results.path must be "
            f"{_CHECK_RESULTS_FILE!r}, the file beside it; got "
            f"{report.check_results.path!r}."
        )
    if report.check_results.sha256 != hashlib.sha256(results_bytes).hexdigest():
        failures.append(
            f"{_VERIFICATION_REPORT_FILE} check_results.sha256 is not the SHA-256 "
            f"of {_CHECK_RESULTS_FILE}: the report covers another file's results."
        )


def _check_report_agrees_with_check_results(
    report: VerificationReportV1, check_results: CheckResultsV1, failures: list[str]
) -> None:
    """The report's build group is what the check results record outside
    the promotion parts: every part finished, and the entries it names as
    blocking are those whose outcome blocks, the rule the verification
    command computes the group by. A build group that passed then holds no
    blocking entry, so a report can't pass a build its results stopped."""

    build_parts = [
        part for part in check_results.parts if part.part not in _PROMOTION_CHECK_PARTS
    ]
    for part in build_parts:
        if not part.finished:
            failures.append(
                f"{_CHECK_RESULTS_FILE} part {part.part!r} is not finished: a "
                "build ships only the results of parts that ran to their end."
            )
    recorded_blocking = sorted(
        outcome.entry
        for part in build_parts
        for stage in part.stages
        for outcome in stage.outcomes
        if outcome.blocking
    )
    reported_blocking = sorted(report.groups.build.blocking)
    if reported_blocking != recorded_blocking:
        failures.append(
            f"{_VERIFICATION_REPORT_FILE} groups.build.blocking "
            f"{reported_blocking!r} is not the entries {_CHECK_RESULTS_FILE} "
            f"records as blocking outside the promotion parts "
            f"({recorded_blocking!r})."
        )


def _check_annual_build_s_base_report(
    release_dir: Path,
    *,
    release_id: str,
    release_manifest: Mapping,
    failures: list[str],
) -> None:
    """An annual build's copy of its base build's two files.

    The annual assembler copies the base build's files unchanged, so the
    report names the base release (:data:`US_ANNUAL_BASE_RELEASES`) and the
    base build that ``metadata.annual_projection_base`` names, and covers
    the copied ``check_results.json``. The annual build may be assembled
    from a base folder that was never uploaded, so the report must also
    record that the base's build group passed. The rest of the report, which
    describes the base build, is not checked against the annual build.
    """

    loaded_results = _load_new_check_file(
        release_dir,
        release_manifest,
        _CHECK_RESULTS_FILE,
        CheckResultsV1,
        "a check results file",
        failures,
    )
    loaded_report = _load_new_check_file(
        release_dir,
        release_manifest,
        _VERIFICATION_REPORT_FILE,
        VerificationReportV1,
        "a verification report",
        failures,
    )
    if loaded_report is None:
        return
    report, _ = loaded_report
    base_release = US_ANNUAL_BASE_RELEASES[release_id]
    if report.release != base_release:
        failures.append(
            f"{_VERIFICATION_REPORT_FILE} release {report.release!r} is not "
            f"{base_release!r}, the release whose build a build of "
            f"{release_id!r} carries."
        )
    metadata = release_manifest.get("metadata")
    base = (
        metadata.get("annual_projection_base")
        if isinstance(metadata, Mapping)
        else None
    )
    base_build = base.get("build") if isinstance(base, Mapping) else None
    if report.build != base_build:
        failures.append(
            f"{_VERIFICATION_REPORT_FILE} build {report.build!r} is not the base "
            "build release_manifest.json metadata.annual_projection_base names "
            f"({base_build!r})."
        )
    _check_build_group_passed(report, failures)
    if loaded_results is not None:
        check_results, results_bytes = loaded_results
        _check_report_covers_its_check_results(report, results_bytes, failures)
        _check_report_agrees_with_check_results(report, check_results, failures)


def _check_build_manifest_check_parts(
    release_id: str,
    expected: tuple[str, ...],
    build_manifest: Mapping | None,
    parts: Sequence[PartResultV1],
    failures: list[str],
) -> None:
    """``code.check_parts`` names exactly the release's parts (``expected``),
    each with the policy digest its part records in ``check_results.json``."""

    code = build_manifest.get("code") if isinstance(build_manifest, Mapping) else None
    recorded = code.get("check_parts") if isinstance(code, Mapping) else None
    if not isinstance(recorded, Mapping) or set(recorded) != set(expected):
        named = sorted(recorded) if isinstance(recorded, Mapping) else recorded
        failures.append(
            "build_manifest.json code.check_parts must name exactly the parts "
            f"{list(expected)} of {release_id!r}, each with its part's policy "
            f"digest; got {named!r}."
        )
        if not isinstance(recorded, Mapping):
            return
    by_name = {part.part: part for part in parts}
    for name in expected:
        if name not in recorded:
            continue
        part = by_name.get(name)
        if part is None:
            failures.append(
                f"{_CHECK_RESULTS_FILE} has no {name!r} part, which "
                "build_manifest.json code.check_parts names."
            )
        elif recorded[name] != part.run.policy_sha256:
            failures.append(
                f"build_manifest.json code.check_parts.{name} is not the "
                f"run.policy_sha256 {_CHECK_RESULTS_FILE} records for part "
                f"{name!r}: the part's results come from another check policy "
                "than the build recorded."
            )


def _check_source_enrichment_check_results(
    release_dir: Path, release_id: str, release_manifest: Mapping
) -> None:
    """A source enrichment that ships ``check_results.json`` and
    ``verification_report.json``, as the enrichment tools' verification
    writes them, is checked against them as every other build is
    (:func:`_check_check_results_and_report`): its one part is
    ``source_enrichment`` and its build group passed. An enrichment that
    ships neither, published before its tools verified it, is unchanged.

    Raises:
        ReleaseContractError: Naming every disagreement found.
    """

    failures: list[str] = []
    if _ships_check_results_and_report(release_manifest, failures):
        build_manifest_path = release_dir / "build_manifest.json"
        build_manifest = (
            _load_json(build_manifest_path, failures)
            if build_manifest_path.is_file()
            else None
        )
        _check_check_results_and_report(
            release_dir,
            release_id=release_id,
            build_manifest=build_manifest,
            release_manifest=release_manifest,
            failures=failures,
            release_type=_SOURCE_ENRICHMENT_RELEASE_TYPE,
        )
    if failures:
        raise ReleaseContractError(release_dir, failures)


def _check_report_data_files(
    report: VerificationReportV1, release_manifest: Mapping, failures: list[str]
) -> None:
    """Each data file the report covers is one the release manifest lists,
    with the same SHA-256, and the report covers every microdata file and,
    when listed, ``calibration_diagnostics.json``."""

    file = _VERIFICATION_REPORT_FILE
    covered = set()
    for entry in report.data_files:
        covered.add(entry.path)
        listed = _artifact_by_path(release_manifest, entry.path)
        if listed is None:
            failures.append(
                f"{file} data_files entry {entry.path!r} is not a file "
                "release_manifest.json lists."
            )
        elif listed.get("sha256") != entry.sha256:
            failures.append(
                f"{file} data_files entry {entry.path!r} sha256 is not the one "
                "release_manifest.json lists: the verdict covers other bytes."
            )
    artifacts = release_manifest.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, Mapping) else {}
    required = [
        entry.get("path")
        for entry in artifacts.values()
        if isinstance(entry, Mapping) and entry.get("kind") == "microdata"
    ]
    if _artifact_by_path(release_manifest, "calibration_diagnostics.json") is not None:
        required.append("calibration_diagnostics.json")
    for path in required:
        if isinstance(path, str) and path not in covered:
            failures.append(
                f"{file} data_files must name {path!r}, which release_manifest.json "
                "lists: the verdict covers every data file the release ships."
            )


def _check_release_certification(
    record: Mapping,
    *,
    release_id: str,
    release_dir: Path,
    build_manifest: Mapping | None,
    release_manifest: Mapping | None,
    calibration_diagnostics_sha256: str | None,
    evidence_release: bool,
    failures: list[str],
    new_check_files: bool = False,
) -> None:
    """Check the shared record against the release it ships in.

    The record must be well formed
    (:func:`microcosm.data.release_certification.release_certification_shape_failures`),
    name this release's country, the release and the build both manifests
    name, and the tier of the release (``evidence`` exactly in the evidence
    release). It must certify the release manifest's national dataset, and
    the manifest must list the record and every file the record names, each
    with the digest the record records; each such file must be in the
    release directory with those bytes. The build manifest's record of the
    build checks, once written, must list every override the record lists
    (:func:`_check_build_checks_list_the_record_s_overrides`). Then the
    country's part gets its own checks: a US record names every check report
    of the US check set and the reform validation that the manifest lists.

    With ``new_check_files`` (the release ships ``check_results.json`` and
    ``verification_report.json``, :func:`_check_check_results_and_report`)
    the checks those files replace are left out: the check reports the record
    names, and the UK check reports' content and verdict. The tier, the
    dataset's digest and file name, the UK part digests, spec pins and
    diagnostics digest, the reform validation, the comparison and the
    overrides are checked as without them: the record still supplies the
    tier, the overrides and the comparison, so it must describe the files
    the folder ships.
    """

    file = RELEASE_CERTIFICATION_FILENAME
    shape_failures = release_certification_shape_failures(record)
    if shape_failures:
        failures.extend(shape_failures)
        return
    release_country = "us" if is_us_release(release_id) else "uk"
    if record["country"] != release_country:
        failures.append(
            f"{file} country {record['country']!r} is not the release's country "
            f"({release_country!r})."
        )
    if record["release"] != release_id:
        failures.append(
            f"{file} release {record['release']!r} is not the release under "
            f"validation ({release_id!r})."
        )
    for named_build in _builds_the_manifests_name(
        release_id, build_manifest, release_manifest
    ):
        if record["build"] != named_build:
            failures.append(
                f"{file} build {record['build']!r} is not the build the "
                f"manifests name ({named_build!r})."
            )
    release_tier = "evidence" if evidence_release else "certified"
    if record["tier"] != release_tier:
        failures.append(
            f"{file} tier {record['tier']!r} is not the tier of {release_id!r} "
            f"({release_tier!r})."
        )

    named_files: list[tuple[str, str, object]] = (
        []
        if new_check_files
        else [
            (f"checks.{name}", entry["filename"], entry["sha256"])
            for name, entry in record["checks"].items()
        ]
    )
    reform_validation = record["reform_validation"]
    if reform_validation is not None:
        named_files.append(
            (
                "reform_validation",
                reform_validation["filename"],
                reform_validation["sha256"],
            )
        )
    if record["comparison"] is not None:
        report = record["comparison"]["report"]
        named_files.append(("comparison.report", report["filename"], report["sha256"]))
    _check_certification_file_bindings(named_files, release_dir, failures)
    if release_manifest is None:
        failures.append(
            f"{file} cannot be bound to the release: release_manifest.json "
            "did not load."
        )
    else:
        _check_certification_listing(
            release_manifest,
            [
                (file, None),
                *((filename, sha) for _, filename, sha in named_files),
            ],
            failures,
        )
        # With the new files too: the record still supplies the tier, the
        # overrides and the comparison, so it must describe the shipped H5
        # (Vahid's review of PolicyEngine/microcosm#2394).
        _check_certification_dataset(
            record["dataset"]["sha256"],
            release_manifest,
            field="dataset.sha256",
            failures=failures,
        )
        _check_certified_dataset_filename(
            record["dataset"]["filename"], release_manifest, failures
        )
    _check_build_checks_list_the_record_s_overrides(record, build_manifest, failures)
    if record["country"] != release_country:
        return
    if release_country == "us":
        if release_manifest is not None:
            _check_us_part_of_release_certification(
                record,
                release_manifest,
                failures,
                check_reports=not new_check_files,
            )
    else:
        _check_uk_part_of_release_certification(
            record,
            calibration_diagnostics_sha256=calibration_diagnostics_sha256,
            failures=failures,
            check_reports=not new_check_files,
        )


def _check_calibration_diagnostics(
    diagnostics: Mapping,
    failures: list[str],
    *,
    grandfathered_uk_june: bool = False,
) -> None:
    """Validate shared diagnostics, with one byte-lineage-scoped exemption.

    The release ``populace-uk-2023-dd68c73-4aa4b14-20260619T023711Z``
    predates diagnostics schema 5. Its real schema-2 rows use the legacy
    ``aggregation`` selector instead of modern ``measure``/``filter`` selector
    objects. Only that exact release id may use this path; every other release
    remains on the modern contract.
    """

    schema_version = diagnostics.get("schema_version")
    if not grandfathered_uk_june and _is_hierarchy_diagnostics_version(schema_version):
        try:
            parse_calibration_diagnostics(diagnostics)
        except ValidationError as error:
            failures.append(
                "calibration_diagnostics.json does not satisfy the shared "
                f"schema: {error}"
            )
        return
    if schema_version is None:
        failures.append("calibration_diagnostics.json is missing 'schema_version'.")
    elif grandfathered_uk_june and schema_version != 2:
        failures.append(
            "calibration_diagnostics.json grandfathered June UK release "
            f"requires legacy schema version 2, got {schema_version!r}."
        )
    elif not grandfathered_uk_june and (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version not in _SUPPORTED_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS
    ):
        failures.append(
            f"calibration_diagnostics.json 'schema_version' is {schema_version!r}; "
            "supported versions are "
            f"{sorted(_SUPPORTED_CALIBRATION_DIAGNOSTICS_SCHEMA_VERSIONS)} and "
            f"this library publishes version {CALIBRATION_DIAGNOSTICS_SCHEMA_VERSION}."
        )

    expected_sections = {
        "target_surface": Mapping,
        "target_registry": Mapping,
        "targets": list,
        "loss_trajectory": list,
        "skipped": list,
        "options": Mapping,
    }
    for section, expected_type in expected_sections.items():
        value = diagnostics.get(section)
        if not isinstance(value, expected_type):
            failures.append(
                f"calibration_diagnostics.json is missing a {section!r} "
                f"{expected_type.__name__}."
            )

    _check_target_surface_ref(
        diagnostics.get("target_surface"),
        filename="calibration_diagnostics.json",
        owner="top-level",
        failures=failures,
    )
    _check_target_registry_ref(
        diagnostics.get("target_registry"),
        filename="calibration_diagnostics.json",
        owner="top-level",
        failures=failures,
    )

    targets = diagnostics.get("targets")
    dimension_definitions = diagnostics.get("dimensions")
    if schema_version == 7 and not isinstance(dimension_definitions, Mapping):
        failures.append(
            "calibration_diagnostics.json schema 7 requires a top-level "
            "'dimensions' object."
        )
        dimension_definitions = {}
    if schema_version == 7 and isinstance(dimension_definitions, Mapping):
        _check_diagnostics_dimension_definitions(dimension_definitions, failures)
    if isinstance(targets, list):
        surface = diagnostics.get("target_surface")
        if isinstance(surface, Mapping) and surface.get("n_targets") != len(targets):
            failures.append(
                "calibration_diagnostics.json target_surface.n_targets must "
                "equal len(targets)."
            )
        for index, target in enumerate(targets):
            if not isinstance(target, Mapping):
                failures.append(
                    f"calibration_diagnostics.json target row {index} must be an object."
                )
                continue
            required_fields = (
                "name",
                "target_name",
                "period",
                "entity",
                "target",
                "compiled_target",
                "initial_estimate",
                "final_estimate",
                "relative_error",
                *(("aggregation",) if grandfathered_uk_june else ("measure", "filter")),
            )
            for field in required_fields:
                if field not in target:
                    failures.append(
                        "calibration_diagnostics.json target row "
                        f"{index} is missing {field!r}."
                    )
            if not target.get("source"):
                failures.append(
                    "calibration_diagnostics.json target row "
                    f"{index} is missing non-empty 'source'."
                )
            if schema_version == 7:
                _check_structured_diagnostics_target(
                    target,
                    index=index,
                    dimension_definitions=(
                        dimension_definitions
                        if isinstance(dimension_definitions, Mapping)
                        else {}
                    ),
                    failures=failures,
                )
            if not grandfathered_uk_june:
                if not isinstance(target.get("measure"), Mapping):
                    failures.append(
                        "calibration_diagnostics.json target row "
                        f"{index} is missing 'measure' selector object."
                    )
                target_filter = target.get("filter")
                if target_filter is not None and not isinstance(target_filter, Mapping):
                    failures.append(
                        "calibration_diagnostics.json target row "
                        f"{index} has non-null 'filter' that is not a selector object."
                    )
            if not isinstance(target.get("metadata"), Mapping):
                failures.append(
                    "calibration_diagnostics.json target row "
                    f"{index} is missing 'metadata' object."
                )


def _check_diagnostics_dimension_definitions(
    dimensions: Mapping,
    failures: list[str],
) -> None:
    """Validate the schema-7 dimension dictionary."""

    for dimension_id, definition in dimensions.items():
        owner = f"calibration_diagnostics.json dimension {dimension_id!r}"
        if not isinstance(dimension_id, str) or not dimension_id:
            failures.append(
                "calibration_diagnostics.json dimension ids must be non-empty strings."
            )
            continue
        if not isinstance(definition, Mapping):
            failures.append(f"{owner} must be an object.")
            continue
        if (
            not isinstance(definition.get("label"), str)
            or not str(definition.get("label")).strip()
        ):
            failures.append(f"{owner} requires a non-empty string 'label'.")
        role = definition.get("role")
        if role not in {None, "geography"}:
            failures.append(f"{owner} has unsupported role {role!r}.")
        if role == "geography" and (
            not isinstance(definition.get("level"), str)
            or not str(definition.get("level")).strip()
        ):
            failures.append(
                f"{owner} with role 'geography' requires a non-empty string 'level'."
            )
        value_labels = definition.get("values")
        if value_labels is not None and not isinstance(value_labels, Mapping):
            failures.append(f"{owner} 'values' must be an object when provided.")
        elif isinstance(value_labels, Mapping):
            for raw_value, label in value_labels.items():
                if (
                    not isinstance(raw_value, str)
                    or not raw_value
                    or not isinstance(label, str)
                    or not label.strip()
                ):
                    failures.append(
                        f"{owner} value labels must map non-empty strings to "
                        "non-empty strings."
                    )
                    break
        order = definition.get("order")
        if order is not None and (
            not isinstance(order, list)
            or any(not isinstance(value, str) or not value for value in order)
            or len(set(order)) != len(order)
        ):
            failures.append(
                f"{owner} 'order' must be a list of unique non-empty strings."
            )


def _check_structured_diagnostics_target(
    target: Mapping,
    *,
    index: int,
    dimension_definitions: Mapping,
    failures: list[str],
) -> None:
    """Validate complete structured identity on one schema-7 target row."""

    owner = f"calibration_diagnostics.json target row {index}"
    if not isinstance(target.get("label"), str) or not str(target.get("label")).strip():
        failures.append(f"{owner} schema 7 requires a non-empty string 'label'.")
    for field in ("source", "variable"):
        value = target.get(field)
        if (
            not isinstance(value, Mapping)
            or not isinstance(value.get("id"), str)
            or not str(value.get("id")).strip()
        ):
            failures.append(
                f"{owner} schema 7 requires {field!r} to be an object with a "
                "non-empty string 'id'."
            )
        if (
            isinstance(value, Mapping)
            and "label" in value
            and (
                not isinstance(value.get("label"), str)
                or not str(value.get("label")).strip()
            )
        ):
            failures.append(
                f"{owner} schema 7 {field} 'label' must be a non-empty string "
                "when provided."
            )
    values = target.get("dimensions")
    if not isinstance(values, Mapping):
        failures.append(f"{owner} schema 7 requires a 'dimensions' object.")
        return
    geography_count = 0
    for dimension_id, raw_value in values.items():
        if dimension_id not in dimension_definitions:
            failures.append(f"{owner} references undefined dimension {dimension_id!r}.")
            continue
        if not isinstance(raw_value, str) or not raw_value.strip():
            failures.append(
                f"{owner} dimension {dimension_id!r} must have a non-empty "
                "string value."
            )
            continue
        definition = dimension_definitions.get(dimension_id)
        if not isinstance(definition, Mapping):
            continue
        if definition.get("role") == "geography":
            geography_count += 1
            labels = definition.get("values")
            if isinstance(labels, Mapping) and raw_value not in labels:
                failures.append(
                    f"{owner} geography value {raw_value!r} has no label in "
                    f"dimension {dimension_id!r}."
                )
    if geography_count > 1:
        failures.append(f"{owner} may populate at most one geography-role dimension.")


def _uk_non_negative_int(
    value: object,
    *,
    field: str,
    failures: list[str],
) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        failures.append(
            f"calibration_diagnostics.json {field} must be a non-negative integer, "
            f"got {value!r}."
        )
        return None
    return value


def _uk_finite_number(
    value: object,
    *,
    field: str,
    failures: list[str],
    minimum: float | None = None,
    maximum: float | None = None,
) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        failures.append(
            f"calibration_diagnostics.json {field} must be a finite number, "
            f"got {value!r}."
        )
        return None
    number = float(value)
    if not math.isfinite(number):
        failures.append(
            f"calibration_diagnostics.json {field} must be finite, got {value!r}."
        )
        return None
    if minimum is not None and number < minimum:
        failures.append(
            f"calibration_diagnostics.json {field} must be at least {minimum}, "
            f"got {number}."
        )
    if maximum is not None and number > maximum:
        failures.append(
            f"calibration_diagnostics.json {field} must be at most {maximum}, "
            f"got {number}."
        )
    return number


def _check_legacy_uk_calibration_diagnostics(
    diagnostics: Mapping,
    failures: list[str],
) -> None:
    """Validate the UK extension retained in historical schemas 6 and 7."""

    uk = diagnostics.get("uk_diagnostics")
    if not isinstance(uk, Mapping):
        failures.append(
            "calibration_diagnostics.json canonical UK releases require a "
            "'uk_diagnostics' object."
        )
        return
    if uk.get("schema_version") != UK_DIAGNOSTICS_SCHEMA_VERSION:
        failures.append(
            "calibration_diagnostics.json 'uk_diagnostics.schema_version' is "
            f"{uk.get('schema_version')!r}; expected "
            f"{UK_DIAGNOSTICS_SCHEMA_VERSION}."
        )

    weights = uk.get("weights")
    if not isinstance(weights, Mapping):
        failures.append(
            "calibration_diagnostics.json 'uk_diagnostics.weights' must be an object."
        )
        weights = {}
    n_records = _uk_non_negative_int(
        weights.get("n_records"),
        field="uk_diagnostics.weights.n_records",
        failures=failures,
    )
    if n_records == 0:
        failures.append(
            "calibration_diagnostics.json UK release diagnostics require at "
            "least one weight record."
        )
    positive_records = _uk_non_negative_int(
        weights.get("positive_weight_records"),
        field="uk_diagnostics.weights.positive_weight_records",
        failures=failures,
    )
    zero_records = _uk_non_negative_int(
        weights.get("zero_weight_records"),
        field="uk_diagnostics.weights.zero_weight_records",
        failures=failures,
    )
    _uk_finite_number(
        weights.get("total_weight"),
        field="uk_diagnostics.weights.total_weight",
        failures=failures,
        minimum=0.0,
    )
    max_weight = _uk_finite_number(
        weights.get("max_weight"),
        field="uk_diagnostics.weights.max_weight",
        failures=failures,
        minimum=0.0,
    )
    ess = _uk_finite_number(
        weights.get("effective_sample_size"),
        field="uk_diagnostics.weights.effective_sample_size",
        failures=failures,
        minimum=0.0,
        maximum=float(n_records) if n_records is not None else None,
    )
    ess_fraction = _uk_finite_number(
        weights.get("ess_fraction"),
        field="uk_diagnostics.weights.ess_fraction",
        failures=failures,
        minimum=0.0,
        maximum=1.0,
    )
    top_share = _uk_finite_number(
        weights.get("top_1pct_weight_share"),
        field="uk_diagnostics.weights.top_1pct_weight_share",
        failures=failures,
        minimum=0.0,
        maximum=1.0,
    )
    if (
        n_records is not None
        and n_records > 0
        and ess is not None
        and ess_fraction is not None
        and not math.isclose(
            ess_fraction,
            ess / n_records,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ):
        failures.append(
            "calibration_diagnostics.json UK ess_fraction must equal "
            "effective_sample_size/n_records."
        )
    shared_n_records = diagnostics.get("n_records")
    if not isinstance(shared_n_records, int) or isinstance(shared_n_records, bool):
        failures.append(
            "calibration_diagnostics.json canonical UK releases require numeric "
            "top-level n_records."
        )
    elif n_records is not None and shared_n_records != n_records:
        failures.append(
            "calibration_diagnostics.json UK weights.n_records must match "
            "top-level n_records."
        )
    target_surface = diagnostics.get("target_surface")
    if (
        isinstance(target_surface, Mapping)
        and "n_records" in target_surface
        and n_records is not None
        and target_surface.get("n_records") != n_records
    ):
        failures.append(
            "calibration_diagnostics.json UK weights.n_records must match "
            "target_surface.n_records."
        )
    for field, observed in (
        ("effective_sample_size", ess),
        ("top_1pct_weight_share", top_share),
    ):
        shared = diagnostics.get(field)
        if isinstance(shared, bool) or not isinstance(shared, int | float):
            failures.append(
                "calibration_diagnostics.json canonical UK releases require "
                f"numeric top-level {field}."
            )
        elif observed is not None and not math.isclose(
            float(shared),
            observed,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            failures.append(
                f"calibration_diagnostics.json UK weights.{field} must match "
                f"top-level {field}."
            )
    ratio_fields = ("median_positive_weight", "max_to_median_positive_weight")
    for field in ratio_fields:
        if field not in weights:
            failures.append(
                "calibration_diagnostics.json UK weight diagnostics require "
                f"uk_diagnostics.weights.{field}."
            )
    median = weights.get("median_positive_weight")
    ratio = weights.get("max_to_median_positive_weight")
    if positive_records == 0:
        if median is not None or ratio is not None:
            failures.append(
                "calibration_diagnostics.json UK all-zero weights require null "
                "median_positive_weight and max_to_median_positive_weight."
            )
    elif positive_records is not None:
        valid_median = _uk_finite_number(
            median,
            field="uk_diagnostics.weights.median_positive_weight",
            failures=failures,
            minimum=0.0,
        )
        valid_ratio = _uk_finite_number(
            ratio,
            field="uk_diagnostics.weights.max_to_median_positive_weight",
            failures=failures,
            minimum=1.0,
        )
        if valid_median is not None and valid_median <= 0.0:
            failures.append(
                "calibration_diagnostics.json UK positive weights require a "
                "strictly positive median_positive_weight."
            )
        if (
            valid_median is not None
            and valid_median > 0.0
            and max_weight is not None
            and valid_ratio is not None
            and not math.isclose(
                valid_ratio,
                max_weight / valid_median,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        ):
            failures.append(
                "calibration_diagnostics.json UK "
                "max_to_median_positive_weight must equal "
                "max_weight/median_positive_weight."
            )
    if (
        n_records is not None
        and positive_records is not None
        and zero_records is not None
        and positive_records + zero_records != n_records
    ):
        failures.append(
            "calibration_diagnostics.json UK positive- and zero-weight record "
            "counts must sum to weights.n_records."
        )

    strata = uk.get("zero_weight_rows_by_stratum")
    if not isinstance(strata, list) or not strata:
        failures.append(
            "calibration_diagnostics.json "
            "'uk_diagnostics.zero_weight_rows_by_stratum' must be a non-empty list."
        )
        strata = []
    stratum_rows = 0
    stratum_positive = 0
    stratum_zero = 0
    for index, row in enumerate(strata):
        if not isinstance(row, Mapping):
            failures.append(
                "calibration_diagnostics.json UK zero-weight stratum row "
                f"{index} must be an object."
            )
            continue
        if not isinstance(row.get("stratum"), Mapping) or not row["stratum"]:
            failures.append(
                "calibration_diagnostics.json UK zero-weight stratum row "
                f"{index} needs a non-empty 'stratum' object."
            )
        rows = _uk_non_negative_int(
            row.get("rows"),
            field=f"uk_diagnostics.zero_weight_rows_by_stratum[{index}].rows",
            failures=failures,
        )
        positive = _uk_non_negative_int(
            row.get("positive_weight_rows"),
            field=(
                "uk_diagnostics.zero_weight_rows_by_stratum"
                f"[{index}].positive_weight_rows"
            ),
            failures=failures,
        )
        zero = _uk_non_negative_int(
            row.get("zero_weight_rows"),
            field=(
                f"uk_diagnostics.zero_weight_rows_by_stratum[{index}].zero_weight_rows"
            ),
            failures=failures,
        )
        _uk_finite_number(
            row.get("weight_sum"),
            field=(f"uk_diagnostics.zero_weight_rows_by_stratum[{index}].weight_sum"),
            failures=failures,
            minimum=0.0,
        )
        if rows is None or positive is None or zero is None:
            continue
        if positive + zero != rows:
            failures.append(
                "calibration_diagnostics.json UK zero-weight stratum row "
                f"{index} counts do not reconcile."
            )
        stratum_rows += rows
        stratum_positive += positive
        stratum_zero += zero
    if n_records is not None and strata and stratum_rows != n_records:
        failures.append(
            "calibration_diagnostics.json UK stratum rows do not reconcile to "
            "weights.n_records."
        )
    if positive_records is not None and strata and stratum_positive != positive_records:
        failures.append(
            "calibration_diagnostics.json UK positive stratum rows do not "
            "reconcile to weights.positive_weight_records."
        )
    if zero_records is not None and strata and stratum_zero != zero_records:
        failures.append(
            "calibration_diagnostics.json UK zero-weight stratum rows do not "
            "reconcile to weights.zero_weight_records."
        )

    rates = uk.get("target_pass_rates_by_geography_level")
    if not isinstance(rates, list):
        failures.append(
            "calibration_diagnostics.json "
            "'uk_diagnostics.target_pass_rates_by_geography_level' must be a list."
        )
        rates = []
    seen_levels: set[str] = set()
    total_targets = total_scored = total_skipped = 0
    for index, row in enumerate(rates):
        if not isinstance(row, Mapping):
            failures.append(
                "calibration_diagnostics.json UK geography pass-rate row "
                f"{index} must be an object."
            )
            continue
        level = row.get("geography_level")
        if not isinstance(level, str) or level not in UK_TARGET_GEOGRAPHY_LEVELS:
            failures.append(
                "calibration_diagnostics.json UK geography pass-rate row "
                f"{index} has unknown level {level!r}."
            )
        elif level in seen_levels:
            failures.append(
                "calibration_diagnostics.json UK geography pass-rate level "
                f"{level!r} appears more than once."
            )
        else:
            seen_levels.add(level)
        counts = [
            _uk_non_negative_int(
                row.get(field),
                field=(
                    "uk_diagnostics.target_pass_rates_by_geography_level"
                    f"[{index}].{field}"
                ),
                failures=failures,
            )
            for field in ("n_targets", "n_scored", "n_skipped", "n_within_10pct")
        ]
        if any(value is None for value in counts):
            continue
        n_targets, n_scored, n_skipped, n_within = counts
        assert n_targets is not None
        assert n_scored is not None
        assert n_skipped is not None
        assert n_within is not None
        if n_scored + n_skipped != n_targets or n_within > n_scored:
            failures.append(
                "calibration_diagnostics.json UK geography pass-rate row "
                f"{index} counts do not reconcile."
            )
        pass_rate = row.get("pass_rate")
        if n_targets == 0:
            if pass_rate is not None:
                failures.append(
                    "calibration_diagnostics.json UK empty geography pass-rate "
                    f"row {index} must use null pass_rate."
                )
        else:
            observed_rate = _uk_finite_number(
                pass_rate,
                field=(
                    "uk_diagnostics.target_pass_rates_by_geography_level"
                    f"[{index}].pass_rate"
                ),
                failures=failures,
                minimum=0.0,
                maximum=1.0,
            )
            expected_rate = n_within / n_targets
            if observed_rate is not None and not math.isclose(
                observed_rate,
                expected_rate,
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                failures.append(
                    "calibration_diagnostics.json UK geography pass-rate row "
                    f"{index} pass_rate does not match n_within_10pct/n_targets."
                )
        total_targets += n_targets
        total_scored += n_scored
        total_skipped += n_skipped
    missing_levels = sorted(
        set(UK_TARGET_GEOGRAPHY_LEVELS)
        - seen_levels
        - UK_OPTIONAL_TARGET_GEOGRAPHY_LEVELS
    )
    if missing_levels:
        failures.append(
            "calibration_diagnostics.json UK geography pass rates are missing "
            f"level(s): {missing_levels}."
        )
    registry = diagnostics.get("target_registry")
    if isinstance(registry, Mapping):
        if registry.get("country") != "uk":
            failures.append(
                "calibration_diagnostics.json canonical UK releases require "
                "target_registry.country == 'uk'."
            )
        if isinstance(registry.get("n_specs"), int) and (
            total_targets != registry["n_specs"]
        ):
            failures.append(
                "calibration_diagnostics.json UK geography target counts do not "
                "reconcile to target_registry.n_specs."
            )
    targets = diagnostics.get("targets")
    if isinstance(targets, list) and total_scored != len(targets):
        failures.append(
            "calibration_diagnostics.json UK geography scored counts do not "
            "reconcile to len(targets)."
        )
    skipped = diagnostics.get("skipped")
    if isinstance(skipped, list) and total_skipped != len(skipped):
        failures.append(
            "calibration_diagnostics.json UK geography skipped counts do not "
            "reconcile to len(skipped)."
        )


def _check_us_critical_target_fit(diagnostics: Mapping, failures: list[str]) -> None:
    """Refuse critical targets outside their tolerance in the register.

    A target outside its tolerance passes only when the build's diagnostics
    record an earlier release's row for it (``build.incumbent_diagnostics``),
    its requirement allows an improvement, it improved on that row and it stays
    within ``US_CRITICAL_TARGET_IMPROVEMENT_MAX_ABS_RELATIVE_ERROR``. Only a
    build made before 2.1 · 5 records such rows: the national tool reads no
    earlier release's diagnostics since then, so a build without them gets no
    allowance.
    """
    targets = diagnostics.get("targets")
    if not isinstance(targets, list):
        return
    incumbent_targets = _incumbent_critical_targets(diagnostics)
    for requirement in _US_CRITICAL_TARGET_FIT_REQUIREMENTS:
        matches = [
            target
            for target in targets
            if isinstance(target, Mapping)
            and not _is_congressional_district_layout_target(target)
            and requirement.matches(
                name=str(target.get("name") or ""),
                family=_target_registry_family(target),
                target_role=(
                    str(target["metadata"].get("target_role") or "")
                    if isinstance(target.get("metadata"), Mapping)
                    else ""
                ),
            )
        ]
        if not matches:
            if requirement.required:
                failures.append(
                    "calibration_diagnostics.json is missing required US critical "
                    f"target {requirement.requirement_id!r} "
                    f"({requirement.label})."
                )
            continue
        for target in matches:
            relative_error = target.get("relative_error")
            computed_relative_error = _target_relative_error(target, failures)
            if computed_relative_error is None:
                continue
            if not isinstance(relative_error, int | float):
                failures.append(
                    "calibration_diagnostics.json critical target "
                    f"{target.get('name')!r} has non-numeric relative_error "
                    f"{relative_error!r}."
                )
            elif not math.isclose(
                float(relative_error),
                computed_relative_error,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ):
                failures.append(
                    "calibration_diagnostics.json critical target "
                    f"{target.get('name')!r} has stale relative_error "
                    f"{relative_error!r}; computed "
                    f"{computed_relative_error:.6g} from target and "
                    "final_estimate."
                )
            max_abs = float(requirement.max_abs_relative_error)
            if abs(computed_relative_error) > max_abs:
                incumbent_relative_error = _incumbent_relative_error_for_target(
                    target,
                    incumbent_targets.get(str(target.get("name"))),
                    failures,
                )
                improved_over_incumbent = incumbent_relative_error is not None and abs(
                    computed_relative_error
                ) < abs(incumbent_relative_error)
                if (
                    requirement.allow_incumbent_improvement
                    and improved_over_incumbent
                    and abs(computed_relative_error)
                    <= _US_CRITICAL_TARGET_IMPROVEMENT_MAX_ABS_RELATIVE_ERROR
                ):
                    continue
                failures.append(
                    "calibration_diagnostics.json critical target "
                    f"{target.get('name')!r} ({requirement.label}) has "
                    f"relative_error={computed_relative_error:.6g}, exceeding "
                    f"{max_abs:.6g}; target={target.get('target')!r}, "
                    f"final_estimate={target.get('final_estimate')!r}"
                    + (
                        "."
                        if incumbent_relative_error is None
                        else (
                            "; incumbent_relative_error="
                            f"{incumbent_relative_error:.6g}; "
                            "improvement_hard_stop="
                            f"{_US_CRITICAL_TARGET_IMPROVEMENT_MAX_ABS_RELATIVE_ERROR:.6g}."
                        )
                    )
                )


def _incumbent_critical_targets(diagnostics: Mapping) -> Mapping:
    build = diagnostics.get("build")
    if not isinstance(build, Mapping):
        return {}
    incumbent = build.get("incumbent_diagnostics")
    if not isinstance(incumbent, Mapping):
        return {}
    targets = incumbent.get("critical_targets")
    if not isinstance(targets, Mapping):
        return {}
    return targets


def _incumbent_relative_error_for_target(
    target: Mapping,
    incumbent: object,
    failures: list[str],
) -> float | None:
    if not isinstance(incumbent, Mapping):
        return None
    current_target = target.get("target")
    incumbent_target = incumbent.get("target")
    incumbent_final = incumbent.get("final_estimate")
    if not isinstance(current_target, int | float) or not isinstance(
        incumbent_target, int | float
    ):
        return None
    if not isinstance(incumbent_final, int | float):
        return None
    current_target = float(current_target)
    incumbent_target = float(incumbent_target)
    incumbent_final = float(incumbent_final)
    if not (
        math.isfinite(current_target)
        and math.isfinite(incumbent_target)
        and math.isfinite(incumbent_final)
    ):
        return None
    if not math.isclose(
        incumbent_target,
        current_target,
        rel_tol=1e-9,
        abs_tol=1e-6,
    ):
        failures.append(
            "calibration_diagnostics.json critical target "
            f"{target.get('name')!r} has incumbent target "
            f"{incumbent_target!r}, which does not match current target "
            f"{current_target!r}."
        )
        return None
    if current_target == 0.0:
        return incumbent_final - current_target
    return (incumbent_final - current_target) / current_target


def _target_relative_error(target: Mapping, failures: list[str]) -> float | None:
    target_value = target.get("target")
    final_estimate = target.get("final_estimate")
    if not isinstance(target_value, int | float) or not isinstance(
        final_estimate, int | float
    ):
        failures.append(
            "calibration_diagnostics.json critical target "
            f"{target.get('name')!r} has non-numeric target/final_estimate: "
            f"target={target_value!r}, final_estimate={final_estimate!r}."
        )
        return None
    target_value = float(target_value)
    final_estimate = float(final_estimate)
    if not math.isfinite(target_value) or not math.isfinite(final_estimate):
        failures.append(
            "calibration_diagnostics.json critical target "
            f"{target.get('name')!r} has non-finite target/final_estimate: "
            f"target={target_value!r}, final_estimate={final_estimate!r}."
        )
        return None
    if target_value == 0.0:
        return final_estimate - target_value
    return (final_estimate - target_value) / target_value


def _target_registry_family(target: Mapping) -> str:
    registry = target.get("registry")
    if isinstance(registry, Mapping):
        family = registry.get("family")
        if family is not None:
            return str(family)
    return ""


def _is_congressional_district_layout_target(target: Mapping) -> bool:
    return is_congressional_district_target(
        target.get("name"),
        target.get("metadata"),
    )


def _check_source_coverage_diagnostics(
    diagnostics: Mapping,
    failures: list[str],
    *,
    require_gate_passed: bool = True,
) -> None:
    schema_version = diagnostics.get("schema_version")
    if schema_version is None:
        failures.append(
            f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} is missing 'schema_version'."
        )
    elif schema_version != SOURCE_COVERAGE_DIAGNOSTICS_SCHEMA_VERSION:
        failures.append(
            f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} 'schema_version' is "
            f"{schema_version!r}; this library publishes version "
            f"{SOURCE_COVERAGE_DIAGNOSTICS_SCHEMA_VERSION}."
        )
    if diagnostics.get("classification") != "release_gate":
        failures.append(
            f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} must declare "
            "'classification'='release_gate'."
        )

    source_contract = diagnostics.get("source_contract")
    if not isinstance(source_contract, Mapping):
        failures.append(
            f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} is missing the "
            "'source_contract' object."
        )
    else:
        if source_contract.get("name") != "us_source_coverage":
            failures.append(
                f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} source_contract.name must "
                "be 'us_source_coverage'."
            )
        ledger_commit = source_contract.get("ledger_commit")
        if not isinstance(ledger_commit, str) or len(ledger_commit) != 40:
            failures.append(
                f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} source_contract.ledger_commit "
                "must be a 40-character commit hash."
            )

    gate = diagnostics.get("gate")
    if not isinstance(gate, Mapping):
        failures.append(
            f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} is missing the 'gate' object."
        )
    else:
        if gate.get("name") != "us_source_coverage":
            failures.append(
                f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} gate.name must be "
                "'us_source_coverage'."
            )
        if require_gate_passed and gate.get("passed") is not True:
            failures.append(
                f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} gate.passed must be true."
            )
        gate_failures = gate.get("failures")
        if not isinstance(gate_failures, list):
            failures.append(
                f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} gate.failures must be a list."
            )
        elif gate_failures and require_gate_passed:
            failures.append(
                f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} gate.failures must be empty."
            )

    expected_sections = {
        "coverage_summary": Mapping,
        "hard_target_families": Mapping,
        "validation_only_families": Mapping,
        "source_gap_families": Mapping,
        "fiscal_target_sources": Mapping,
        "missing_hard_targets": list,
        "reviewed_exclusions": Mapping,
        "validation_only_activated": list,
    }
    for section, expected_type in expected_sections.items():
        value = diagnostics.get(section)
        if not isinstance(value, expected_type):
            failures.append(
                f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} is missing a "
                f"{section!r} {expected_type.__name__}."
            )

    reviewed = diagnostics.get("reviewed_exclusions")
    if isinstance(reviewed, Mapping):
        bad_reviewed = sorted(
            str(alias)
            for alias, reason in reviewed.items()
            if not isinstance(reason, str) or not reason.strip()
        )
        if bad_reviewed:
            failures.append(
                f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} reviewed_exclusions "
                f"need non-empty string reasons for {bad_reviewed}."
            )

    fiscal_sources = diagnostics.get("fiscal_target_sources")
    if isinstance(fiscal_sources, Mapping):
        for family, source in fiscal_sources.items():
            if not isinstance(source, Mapping):
                failures.append(
                    f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} "
                    f"fiscal_target_sources[{family!r}] must be an object."
                )
                continue
            target_count = source.get("target_count")
            if not isinstance(target_count, int) or target_count <= 0:
                failures.append(
                    f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} "
                    f"fiscal_target_sources[{family!r}].target_count must be > 0."
                )
            sources = source.get("sources")
            if (
                not isinstance(sources, list)
                or not sources
                or any(not isinstance(item, str) or not item for item in sources)
            ):
                failures.append(
                    f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} "
                    f"fiscal_target_sources[{family!r}].sources must be a "
                    "non-empty list of strings."
                )
            reference_urls = source.get("reference_urls")
            if not isinstance(reference_urls, list) or any(
                not isinstance(item, str) or not item for item in reference_urls
            ):
                failures.append(
                    f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} "
                    f"fiscal_target_sources[{family!r}].reference_urls must "
                    "be a list of strings."
                )


def _check_local_area_donor_reference(donor: Mapping, failures: list[str]) -> None:
    """The source coverage's donor reference says where the donor build is.

    A donor published into a build folder is named by ``repo_id``,
    ``release`` and ``build``; a donor that keeps only its tag by ``repo_id``,
    ``release_id`` and ``revision`` (microcosm#1570). Either form is read by
    :func:`microcosm.data.build_folder_manifests.referenced_build`, which
    refuses a reference that is incomplete or mixes the two.
    """
    # build_folder_manifests imports this module.
    from microcosm.data.build_folder_manifests import referenced_build

    try:
        referenced_build(donor)
    except ValueError as error:
        failures.append(
            f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} donor_release must name the "
            f"donor build (stage with --donor-release-manifest): {error}."
        )


def _validate_local_area_release_dir(
    release_dir: Path, release_id: str, *, data_checks: bool = True
) -> None:
    """The non-default local-area release contract (microcosm#398).

    The artifact is calibrated to a local surface (population marginals +
    state administrative families) by design, so the national critical-target
    checks do not apply. What must hold instead: the declared gates all
    passed, the per-target diagnostics are complete and consistent, the
    source coverage carries the local provenance chain and names its donor
    build in either reference form, a reviewed-limitations register exists,
    and the manifest claims no default slot. In the tagged layout every
    artifact is pinned to the immutable release id; a release that publishes
    into build folders (such as the US local-area release,
    ``microcosm-us-2024-local``, whose new builds declare
    ``microcosm_us_2024_acs_local.h5``) names its release and build and pins
    no revision. A US release must also record the package stage's
    stored-input check (its ``stored_inputs`` entry in ``gate_summary.json``),
    bound to its built-with engine and its microdata bytes (microcosm#1034).
    Without ``data_checks`` the check results in ``gate_summary.json`` (that
    each passed, and the US stored-input and SPM measurement checks) are left
    to the build, which ran them when it finished. A build whose release
    manifest lists ``check_results.json`` and ``verification_report.json``
    needs no ``gate_summary.json``: the report's build verdict replaces the
    three checks of its results (:func:`_check_check_results_and_report`,
    tracker task 2.1 · 6).
    """

    failures: list[str] = []
    release_manifest: Mapping | None = None
    manifest_path = release_dir / "release_manifest.json"
    if manifest_path.is_file():
        release_manifest = _load_json(manifest_path, failures)
    if release_manifest is not None:
        _check_local_area_release_manifest(release_manifest, release_id, failures)
    # check_results.json and verification_report.json, listed together,
    # replace gate_summary.json (tracker task 2.1 · 6).
    new_check_files = _ships_check_results_and_report(release_manifest, failures)
    required_files = tuple(
        filename
        for filename in LOCAL_AREA_REQUIRED_RELEASE_FILES
        if not (new_check_files and filename == "gate_summary.json")
        and (
            filename != "calibration_diagnostics.json"
            or _calibration_diagnostics_required(release_manifest)
        )
    )

    for filename in required_files:
        if not (release_dir / filename).is_file():
            failures.append(f"required file {filename!r} is missing.")

    build_manifest: Mapping | None = None
    build_manifest_path = release_dir / "build_manifest.json"
    if build_manifest_path.is_file():
        build_manifest = _load_json(build_manifest_path, failures)
        if build_manifest is not None and is_be_release(release_id):
            # A BE build in the local-area role records its engines as one in
            # the national-default role does (_check_build_manifest), since
            # it need not record PolicyEngine packages in either.
            _check_be_engines(build_manifest, failures)
        if build_manifest is not None and publishes_to_build_folder(release_id):
            _check_build_folder_identity(
                build_manifest,
                release_id,
                filename="build_manifest.json",
                failures=failures,
            )
            _check_build_folder_builds_agree(build_manifest, release_manifest, failures)
        elif build_manifest is not None:
            build_id = build_manifest.get("build_id")
            if build_id != release_id:
                failures.append(
                    f"build_manifest.json 'build_id' is {build_id!r} but the "
                    f"release directory is named {release_id!r}."
                )

    gate_path = release_dir / "gate_summary.json"
    if gate_path.is_file():
        gate_summary = _load_json(gate_path, failures)
        # With the new files the report's build verdict covers these checks.
        if gate_summary is not None and data_checks and not new_check_files:
            _check_local_area_gates(gate_summary, failures)
            # The shared gate check above reads only the gates a summary
            # lists; the US lane must list these two (microcosm#1034, #1263).
            # UK local-k and dense releases have neither seam.
            if is_us_release(release_id):
                _check_us_local_area_stored_inputs_gate(
                    gate_summary,
                    release_manifest=release_manifest,
                    build_manifest=build_manifest,
                    failures=failures,
                    release_id=release_id,
                )
                _check_us_local_area_spm_measurement_gate(
                    gate_summary,
                    release_manifest=release_manifest,
                    build_manifest=build_manifest,
                    failures=failures,
                    release_id=release_id,
                )

    diagnostics_path = release_dir / "calibration_diagnostics.json"
    if diagnostics_path.is_file():
        if not _calibration_diagnostics_required(release_manifest):
            failures.append(
                "calibration_diagnostics.json exists even though the release "
                "manifest records failed generation."
            )
        diagnostics = _load_json(diagnostics_path, failures)
        if diagnostics is not None:
            if "schema_version" in diagnostics:
                _check_calibration_diagnostics(
                    diagnostics,
                    failures,
                )
            else:
                _check_local_area_calibration_diagnostics(diagnostics, failures)
            if _is_uk_exact_k_release_id(
                release_id
            ) and not _is_hierarchy_diagnostics_version(
                diagnostics.get("schema_version")
            ):
                _check_legacy_uk_calibration_diagnostics(diagnostics, failures)
            if _is_uk_exact_k_release_id(release_id):
                _check_uk_exact_k_diagnostics_identity(
                    diagnostics, release_id, failures
                )

    coverage_path = release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE
    if coverage_path.is_file():
        coverage = _load_json(coverage_path, failures)
        if coverage is not None:
            for key in LOCAL_AREA_SOURCE_COVERAGE_KEYS:
                if coverage.get(key) is None:
                    failures.append(
                        f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} is missing "
                        f"the local-area provenance key {key!r} (or it is "
                        "null)."
                    )
            donor = coverage.get("donor_release")
            if isinstance(donor, Mapping):
                _check_local_area_donor_reference(donor, failures)

    if new_check_files and release_manifest is not None:
        _check_check_results_and_report(
            release_dir,
            release_id=release_id,
            build_manifest=build_manifest,
            release_manifest=release_manifest,
            failures=failures,
        )
    _check_local_area_checksum_ledger(
        release_dir,
        release_manifest,
        failures,
        required_files=required_files,
    )
    _check_local_artifact_hashes(release_dir, release_manifest, failures)

    if failures:
        raise ReleaseContractError(release_dir, failures)


def _validate_uk_dense_release_dir(release_dir: Path, release_id: str) -> list[str]:
    """The dense joint UK line's contract (microcosm#762 A18).

    The non-default local-area role with UK evidence in place of the US
    coverage file: the local gate-battery report (release posture attested,
    every release-blocking entry passed, the scoped spec digests pinned),
    and a source-coverage receipt
    naming the spine, the Ledger artifact, the geography ladder, the doctrine,
    the reviewed exclusions and signed deferrals, the holdout, the incumbent
    comparison, the size record and the vintage uprating. The candidate's
    own evidence (its manifest and original diagnostics) always joins the
    released bytes, and the coverage's holdout and size records restate it.
    The rotated holdout and the incumbent comparison are
    opt-in diagnostics (microcosm#1301): the coverage says whether each ran,
    the incumbent files ship all together or not at all, and the manifest's
    reviewed limitations must say what the release does not claim.
    Its builds publish into their own folders, so the manifests name the
    build (the calibration attempt) and its artifacts pin no revision.
    Per-area support figures ship (María's ruling of 2026-10-26 dropped their
    withholding, microcosm#1301), so the line returns no warnings.
    A build whose release manifest lists ``check_results.json`` and
    ``verification_report.json`` needs no ``gate_summary.json``, and its
    check results are not read: the report's build verdict replaces them
    (:func:`_check_check_results_and_report`, tracker task 2.1 · 6).
    ``uk_local_gates.json`` stays required either way.
    """

    failures: list[str] = []
    release_manifest: Mapping | None = None
    manifest_path = release_dir / "release_manifest.json"
    if manifest_path.is_file():
        release_manifest = _load_json(manifest_path, failures)
    # check_results.json and verification_report.json, listed together,
    # replace gate_summary.json; uk_local_gates.json stays required until
    # 3.1 · 21 (tracker task 2.1 · 6).
    new_check_files = _ships_check_results_and_report(release_manifest, failures)
    required_files = tuple(
        filename
        for filename in _UK_DENSE_REQUIRED_RELEASE_FILES
        if not (new_check_files and filename == "gate_summary.json")
    )
    for filename in required_files:
        if not (release_dir / filename).is_file():
            failures.append(f"required file {filename!r} is missing.")
    incumbent_attached = _uk_dense_incumbent_attached(
        release_dir, release_manifest or {}, failures
    )
    if release_manifest is not None:
        _check_local_area_release_manifest(release_manifest, release_id, failures)
        namespace = release_manifest.get("namespace")
        if namespace != _UK_DENSE_NAMESPACE:
            failures.append(
                "release_manifest.json namespace must be "
                f"{_UK_DENSE_NAMESPACE!r}, got {namespace!r}."
            )
    build_manifest_path = release_dir / "build_manifest.json"
    # The build is the calibration attempt the report is bound to.
    attempt_id: str | None = None
    build_manifest: Mapping | None = None
    if build_manifest_path.is_file():
        build_manifest = _load_json(build_manifest_path, failures)
        if build_manifest is not None:
            code = build_manifest.get("code")
            if not isinstance(code, Mapping) or code.get("git_dirty") is not False:
                failures.append(
                    "build_manifest.json code.git_dirty must be false for release."
                )
            _check_build_folder_identity(
                build_manifest,
                release_id,
                filename="build_manifest.json",
                failures=failures,
            )
            _check_build_folder_builds_agree(build_manifest, release_manifest, failures)
            build = build_manifest.get("build")
            if isinstance(build, str) and build:
                attempt_id = build
    gate_path = release_dir / "gate_summary.json"
    if gate_path.is_file():
        gate_summary = _load_json(gate_path, failures)
        # With the new files the report's build verdict covers these checks.
        if gate_summary is not None and not new_check_files:
            _check_local_area_gates(gate_summary, failures)
    if new_check_files and release_manifest is not None:
        _check_check_results_and_report(
            release_dir,
            release_id=release_id,
            build_manifest=build_manifest,
            release_manifest=release_manifest,
            failures=failures,
        )
    diagnostics_path = release_dir / "calibration_diagnostics.json"
    if diagnostics_path.is_file():
        diagnostics = _load_json(diagnostics_path, failures)
        if diagnostics is not None:
            if _is_hierarchy_diagnostics_version(diagnostics.get("schema_version")):
                _check_calibration_diagnostics(diagnostics, failures)
            _check_local_area_calibration_diagnostics(diagnostics, failures)
    report: Mapping | None = None
    report_path = release_dir / _UK_DENSE_GATE_REPORT_FILE
    if report_path.is_file():
        report = _load_json(report_path, failures)
        if report is not None:
            _check_uk_dense_gate_report(
                report, failures=failures, attempt_id=attempt_id
            )
            if (
                _artifact_by_path(release_manifest or {}, _UK_DENSE_GATE_REPORT_FILE)
                is None
            ):
                failures.append(
                    "release_manifest.json must declare the gate report "
                    f"{_UK_DENSE_GATE_REPORT_FILE!r} as an artifact."
                )
    coverage: Mapping | None = None
    coverage_path = release_dir / _UK_DENSE_SOURCE_COVERAGE_FILE
    if coverage_path.is_file():
        coverage = _load_json(coverage_path, failures)
        if coverage is not None:
            _check_uk_dense_source_coverage(
                coverage, failures, incumbent_attached=incumbent_attached
            )
            _check_uk_measure_exclusions(coverage.get("measure_exclusions"), failures)
    # The core joins run whether or not the incumbent comparison is attached.
    candidate_identity = _check_uk_dense_surface_files(
        release_dir, release_manifest or {}, failures
    )
    incumbent: dict | None = None
    if incumbent_attached:
        incumbent = _check_uk_dense_incumbent_files(
            release_dir,
            release_manifest or {},
            failures,
            candidate_identity=candidate_identity,
            coverage=coverage,
        )
    if release_manifest is not None:
        _check_uk_dense_reviewed_limitations(
            release_manifest,
            coverage,
            failures,
            incumbent_attached=incumbent_attached,
            incumbent=incumbent,
            report=report,
        )
    _check_local_area_checksum_ledger(
        release_dir,
        release_manifest,
        failures,
        required_files=required_files
        + (_UK_DENSE_INCUMBENT_FILES if incumbent_attached else ()),
    )
    _check_local_artifact_hashes(release_dir, release_manifest, failures)
    if failures:
        raise ReleaseContractError(release_dir, failures)
    return []


def _check_uk_dense_gate_report(
    report: Mapping, *, failures: list[str], attempt_id: str | None = None
) -> None:
    """Verify the local gate-battery report the dense line ships.

    Same producer as the exact-k terminal report, holding the check
    file's ``local`` part: its six entries, its one stage ``local.end``, its
    digests, release posture attested, every release-blocking entry passed
    (or failed as its gate measured, on an entry the run waives), and
    ``gate_outcomes_sha256`` recomputed. The run's ``conditions`` and
    ``waivers``, when the report carries them, are checked as for the exact-k
    report (:func:`_check_uk_gate_battery_run_policy`). The report carries no
    signature: the release manifest and the candidate manifest record its
    SHA-256.
    """

    file = _UK_DENSE_GATE_REPORT_FILE
    core_fields = {
        "schema_version",
        "country",
        "release_id",
        "release_candidate",
        "spec_fingerprint",
        "gates_manifest_sha256",
        "phases",
        "phases_evaluated",
        "blocked_at_phase",
        "shippable",
        "gates",
        "policy_sha256",
        "release_evidence",
        "evidence_sha256",
        "attestation",
    }
    missing = sorted(core_fields - set(map(str, report)))
    if missing:
        failures.append(f"{file} is missing report field(s) {missing}.")
        return
    if attempt_id is not None and report.get("release_id") != attempt_id:
        # Bind the report to the run this directory was assembled from: a
        # stale shippable report dropped into a hand-assembled directory must
        # not pass.
        failures.append(
            f"{file} release_id {report.get('release_id')!r} is not the build's "
            f"attempt id {attempt_id!r}; the report does not belong to this run."
        )
    if report.get("schema_version") != _UK_GATE_BATTERY_SCHEMA_VERSION:
        failures.append(
            f"{file} schema_version must be {_UK_GATE_BATTERY_SCHEMA_VERSION}."
        )
    if report.get("country") != "uk":
        failures.append(f"{file} country must be 'uk'.")
    if report.get("release_candidate") is not True:
        failures.append(
            f"{file} release_candidate must be true: the battery ran in the "
            "dev posture."
        )
    if report.get("shippable") is not True:
        failures.append(f"{file} shippable must be true.")
    if report.get("blocked_at_phase") is not None:
        failures.append(f"{file} blocked_at_phase must be null.")
    if list(report.get("phases") or ()) != list(_UK_DENSE_GATE_PHASES):
        failures.append(f"{file} phases must be {list(_UK_DENSE_GATE_PHASES)}.")
    if list(report.get("phases_evaluated") or ()) != list(_UK_DENSE_GATE_PHASES):
        failures.append(
            f"{file} phases_evaluated must be {list(_UK_DENSE_GATE_PHASES)}."
        )
    for field, expected in _UK_DENSE_GATE_DIGESTS.items():
        if report.get(field) != expected:
            failures.append(
                f"{file} {field} does not match the reviewed local gate spec."
            )
    gates = report.get("gates")
    if not isinstance(gates, Mapping):
        failures.append(f"{file} gates must be an object.")
        return
    waived = _check_uk_gate_battery_run_policy(
        report, gates=gates, file=file, failures=failures
    )
    if set(map(str, gates)) != set(_UK_DENSE_GATE_ENTRY_IDS):
        failures.append(
            f"{file} gates must contain exactly the local battery entries "
            f"{sorted(_UK_DENSE_GATE_ENTRY_IDS)}, got {sorted(map(str, gates))}."
        )
    for entry_id, entry in gates.items():
        if not isinstance(entry, Mapping):
            failures.append(f"{file} gate {entry_id!r} must be an object.")
            continue
        status = entry.get("status")
        if status not in CHECK_OUTCOME_STATUS_SET:
            failures.append(f"{file} gate {entry_id!r} has unknown status {status!r}.")
        expected_criticality = (
            "release_blocking"
            if entry_id in _UK_DENSE_RELEASE_BLOCKING_IDS
            else "diagnostic"
        )
        if entry.get("criticality") != expected_criticality:
            failures.append(
                f"{file} gate {entry_id!r} criticality must be "
                f"{expected_criticality!r}."
            )
        if entry_id in _UK_DENSE_RELEASE_BLOCKING_IDS and not (
            _uk_gate_battery_entry_ships(entry, waived=str(entry_id) in waived)
        ):
            failures.append(
                f"{file} release-blocking gate {entry_id!r} did not pass ({status!r})."
                + _uk_gate_battery_waiver_note(entry, waived=str(entry_id) in waived)
            )
    attestation = report.get("attestation")
    if not isinstance(attestation, Mapping):
        failures.append(f"{file} attestation must be an object.")
        return
    if attestation.get("schema_version") != _UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION:
        failures.append(
            f"{file} attestation.schema_version must be "
            f"{_UK_GATE_BATTERY_ATTESTATION_SCHEMA_VERSION}."
        )
    if attestation.get("producer") != _UK_GATE_BATTERY_PRODUCER:
        failures.append(
            f"{file} attestation.producer must name the gate-battery executor."
        )
    for field in (
        "release_id",
        "release_candidate",
        "spec_fingerprint",
        "gates_manifest_sha256",
        "policy_sha256",
    ):
        if attestation.get(field) != report.get(field):
            failures.append(f"{file} attestation.{field} disagrees with the report.")
    if attestation.get("gate_outcomes_sha256") != _canonical_sha256(gates):
        failures.append(
            f"{file} attestation.gate_outcomes_sha256 does not match gates."
        )


def _uk_dense_incumbent_attached(
    release_dir: Path, release_manifest: Mapping, failures: list[str]
) -> bool:
    """Whether the opt-in incumbent comparison ships, all files or none.

    Any incumbent file present in the directory or declared by the manifest
    attaches the comparison; an attached comparison then requires all three
    files, so a partial set or a declared-but-removed file refuses.
    """
    present = [
        name for name in _UK_DENSE_INCUMBENT_FILES if (release_dir / name).is_file()
    ]
    declared = [
        name
        for name in _UK_DENSE_INCUMBENT_FILES
        if _artifact_by_path(release_manifest, name) is not None
    ]
    attached = bool(present or declared)
    if attached and len(present) != len(_UK_DENSE_INCUMBENT_FILES):
        missing = [name for name in _UK_DENSE_INCUMBENT_FILES if name not in present]
        failures.append(
            "the incumbent comparison files ship all together or not at all; "
            f"missing {missing}."
        )
    return attached


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _check_uk_dense_source_coverage(
    coverage: Mapping, failures: list[str], *, incumbent_attached: bool
) -> None:
    file = _UK_DENSE_SOURCE_COVERAGE_FILE
    for key in _UK_DENSE_SOURCE_COVERAGE_KEYS:
        value = coverage.get(key)
        if not isinstance(value, Mapping) or not value:
            failures.append(f"{file} is missing the coverage object {key!r}.")
    for key, sha_field in (
        ("spine", "sha256"),
        ("geography_ladder", "sha256"),
        ("ledger_artifact", "facts_sha256"),
        ("ledger_artifact", "manifest_sha256"),
    ):
        block = coverage.get(key)
        if isinstance(block, Mapping):
            digest = block.get(sha_field)
            if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
                failures.append(f"{file} {key}.{sha_field} must be a sha256 digest.")
    # The names of the reviewed exclusions each fit gate stood on
    # (microcosm#1301), which the manifest's limitations must restate.
    deferrals = coverage.get("signed_deferrals")
    if isinstance(deferrals, Mapping):
        named = deferrals.get("reviewed_exclusions")
        if not (
            isinstance(named, Mapping)
            and set(map(str, named)) == set(_UK_DENSE_SIGNED_EXCLUSION_GATES)
            and all(
                isinstance(names, list)
                and all(isinstance(name, str) and name for name in names)
                and len(set(names)) == len(names)
                for names in named.values()
            )
        ):
            failures.append(
                f"{file} signed_deferrals.reviewed_exclusions must map each of "
                f"{list(_UK_DENSE_SIGNED_EXCLUSION_GATES)} to the distinct names "
                "of the reviewed exclusions its gate stood on."
            )
    # The opt-in diagnostics (microcosm#1301) carry a discriminator each, so
    # the coverage says what ran rather than leaving it to absence.
    incumbent = coverage.get("incumbent")
    if isinstance(incumbent, Mapping):
        compared = incumbent.get("compared")
        if compared not in (True, False):
            failures.append(f"{file} incumbent.compared must be true or false.")
        elif compared is not incumbent_attached:
            failures.append(
                f"{file} incumbent.compared is {compared} but the incumbent "
                f"comparison files are {'' if incumbent_attached else 'not '}"
                "attached."
            )
        elif compared and not incumbent.get("snapshot"):
            failures.append(f"{file} incumbent must name the private-repo snapshot.")
    holdout = coverage.get("holdout")
    if isinstance(holdout, Mapping):
        claim = holdout.get("claim")
        if claim == "none":
            if holdout.get("run") is not False:
                failures.append(
                    f"{file} holdout claims nothing, so holdout.run must be false."
                )
        elif claim == "report_only":
            if holdout.get("run") is not True:
                failures.append(
                    f"{file} holdout is reported, so holdout.run must be true."
                )
            if not _finite_number(holdout.get("mean_holdout_loss")):
                failures.append(
                    f"{file} holdout.mean_holdout_loss must be a finite number."
                )
        else:
            failures.append(
                f"{file} holdout.claim must be 'none' or 'report_only', got {claim!r}."
            )
    size = coverage.get("size")
    if isinstance(size, Mapping):
        sized = size.get("sized")
        if sized not in (True, False):
            failures.append(f"{file} size.sized must be true or false.")
        elif sized:
            for key in ("dataset_households", "clone_count"):
                value = size.get(key)
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    failures.append(
                        f"{file} size.{key} must be a positive integer for a "
                        "sized release."
                    )


def _check_local_area_checksum_ledger(
    release_dir: Path,
    release_manifest: Mapping | None,
    failures: list[str],
    *,
    required_files: tuple[str, ...] = LOCAL_AREA_REQUIRED_RELEASE_FILES,
) -> None:
    """Validate sha256sums.txt as a real ledger, not a presence token.

    Every required bundle file (and the manifest-declared artifacts,
    including the root H5 by name) must appear with a valid digest; entries
    naming files present in the directory must hash-match; unsafe or
    duplicate names are rejected.
    """

    ledger_path = release_dir / "sha256sums.txt"
    if not ledger_path.is_file():
        return
    entries: dict[str, str] = {}
    for line_number, line in enumerate(ledger_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or not _SHA256_RE.fullmatch(parts[0]):
            failures.append(
                f"sha256sums.txt line {line_number} is not '<sha256>  <filename>'."
            )
            continue
        digest, name = parts[0], parts[1].strip()
        if "/" in name or name.startswith(".."):
            failures.append(
                f"sha256sums.txt line {line_number} names an unsafe path {name!r}."
            )
            continue
        if name in entries:
            failures.append(f"sha256sums.txt lists {name!r} more than once.")
            continue
        entries[name] = digest

    for filename in required_files:
        if filename == "sha256sums.txt":
            continue
        if filename not in entries:
            failures.append(
                f"sha256sums.txt does not cover required file {filename!r}."
            )
    if isinstance(release_manifest, Mapping):
        artifacts = release_manifest.get("artifacts")
        if isinstance(artifacts, Mapping):
            for key, entry in artifacts.items():
                if not isinstance(entry, Mapping):
                    continue
                path = entry.get("path")
                declared = entry.get("sha256")
                if not isinstance(path, str) or not isinstance(declared, str):
                    continue
                if path not in entries:
                    failures.append(
                        f"sha256sums.txt does not cover manifest artifact "
                        f"{key!r} ({path!r})."
                    )
                elif entries[path] != declared:
                    failures.append(
                        f"sha256sums.txt digest for {path!r} disagrees with "
                        "release_manifest.json."
                    )
    for name, digest in entries.items():
        local = release_dir / name
        if local.is_file() and _sha256(local) != digest:
            failures.append(
                f"sha256sums.txt digest for {name!r} does not match the file's bytes."
            )


_AREA_SUPPORT_BLOCK_KEYS = frozenset({"gate", "floors", "below_floor"})


def _check_area_support_block(
    block: object, limitations: object, failures: list[str]
) -> None:
    """The areas below a local release's support floor: codes only (microcosm#1278).

    Each listed area must carry its reviewed ``area_support_exclusion``
    limitation, because the support gate blocks release otherwise.
    """
    if not isinstance(block, Mapping):
        failures.append("release_manifest.json 'area_support' must be an object.")
        return
    extra = sorted(set(block) - _AREA_SUPPORT_BLOCK_KEYS)
    if extra:
        failures.append(
            "release_manifest.json 'area_support' holds area codes and the floors "
            f"only; it carries {extra}."
        )
    below = block.get("below_floor")
    if not isinstance(below, Mapping) or not all(
        isinstance(level, str)
        and isinstance(codes, list)
        and all(isinstance(code, str) and code for code in codes)
        for level, codes in below.items()
    ):
        failures.append(
            "release_manifest.json 'area_support.below_floor' must map each "
            "geography level to a list of area codes."
        )
        return
    excused = {
        str(item.get("id"))
        for item in (limitations if isinstance(limitations, list) else [])
        if isinstance(item, Mapping)
    }
    unexcused = sorted(
        f"{level}/{code}"
        for level, codes in below.items()
        for code in codes
        if f"area_support_exclusion:{level}/{code}" not in excused
    )
    if unexcused:
        failures.append(
            "release_manifest.json lists areas below the support floor without "
            f"a reviewed area_support_exclusion limitation: {unexcused}."
        )


# Per-area support figures (microcosm#1301): an area's rows, Kish ESS and
# distinct source households, under each name the support table, the support
# gate, the diagnostics and the size evaluation have used for them, and the
# plain synonyms a converted table would carry. A release ships them since
# María's ruling of 2026-10-26; the sign-off drafter still walks the entries
# it drafts for them, since those go into a public pull request. Weights and
# per-cell estimates are not support figures. Names match whatever their case.
_UK_AREA_SUPPORT_FIGURE_KEYS = frozenset(
    {
        "rows",
        "n_rows",
        "num_rows",
        "row_count",
        "ess",
        "kish_ess",
        "effective_sample_size",
        "sample_size",
        "sources",
        "distinct_sources",
        "source_households",
        "distinct_source_households",
        "assigned_households",
        "nonzero_households",
        "nonzero_source_households",
    }
)
_UK_SUPPORT_FIGURE_STEMS = "(?:" + "|".join(sorted(_UK_AREA_SUPPORT_FIGURE_KEYS)) + ")"
# A map of a figure by area or level is the figure too ("rows_by_area",
# "ess_by_local_authority").
_UK_SUPPORT_BY_SUFFIX = r"(?:_(?:by|per)_[a-z0-9_]+)?"
_UK_SUPPORT_FIGURE_NAME_RE = re.compile(
    rf"^{_UK_SUPPORT_FIGURE_STEMS}{_UK_SUPPORT_BY_SUFFIX}$"
)
# An area key: a GSS code below the region, bare or under its level
# ("local_authority/E06000053"). Region, nation and UK codes (E12, E92, N92,
# S92, W92, K0x) name no area: a region's support is a GOR-level aggregate.
_UK_AREA_KEY_RE = re.compile(r"^(?:[a-z_]+/)?(?!E12|[ENSW]92|K0\d)[EKLMNSW]\d{8}$")
_UK_REGION_KEY_RE = re.compile(r"^(?:[a-z_]+/)?(?:E12|[ENSW]92|K0\d)\d{6}$")
# The fields that make a mapping one area's record, or, holding a list or a
# pandas {row: value} column, a table's area column, whatever their case,
# unless they hold only region, nation or UK codes. Any other field makes it
# one when it holds an area code ("lad_code", "geography", "code"): build
# manifests and warnings use those names for other things too.
_UK_AREA_ID_KEYS = ("area_code", "geography_id")
# A minimum, maximum, median or other order statistic of a support figure
# over areas ("min_nonzero_households", "rows_min", "smallest_ess",
# "median_effective_sample_size") is one area's figure. The names are whole
# support-figure stems, so a parameter merely ending in "ess" ("max_excess")
# is not one. Only the declared floors, under a "floors" key, may use them.
_UK_SUPPORT_EXTREME_KEY_RE = re.compile(
    r"^(?:(?:min|minimum|max|maximum|median|smallest|lowest|largest|highest)_"
    rf"{_UK_SUPPORT_FIGURE_STEMS}"
    rf"|{_UK_SUPPORT_FIGURE_STEMS}_(?:min|minimum|max|maximum|median))"
    rf"{_UK_SUPPORT_BY_SUFFIX}$"
)
# The same statistic keyed above or below a figure's name ({"ess": {"min":
# ..., "p10": ...}}, {"min": {"rows": ...}}).
_UK_SUPPORT_STATISTIC_KEY_RE = re.compile(
    r"^(?:min|minimum|max|maximum|median|smallest|lowest|largest|highest"
    r"|p\d{1,2}|q\d)$"
)
# A pandas row index: DataFrame.to_dict() writes a column as {"0": value, ...}.
_UK_ROW_INDEX_RE = re.compile(r"^\d+$")
# A number written as text, as a document converted from a CSV carries it,
# thousands separators included ("1,234").
_UK_NUMERIC_TEXT_RE = re.compile(
    r"^\s*[+-]?(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?\s*$",
    re.IGNORECASE,
)
# A shortfall worded with the area's measured value ("rows 7 < 50"); the gate
# names only the floor it misses ("rows < 50").
_UK_SUPPORT_FIGURE_TEXT_RE = re.compile(
    r"\b(?:rows|ESS|distinct sources)\s+\d[\d,.]*(?:e[+-]?\d+)?\s*<", re.IGNORECASE
)
_UK_DISCLOSURE_PATHS_SHOWN = 5


def _uk_names_an_area(value: object) -> bool:
    """Whether ``value`` is an area code, or a column holding one: a list, or
    a pandas ``{row: value}`` column."""

    if isinstance(value, str):
        return _UK_AREA_KEY_RE.fullmatch(value) is not None
    if isinstance(value, Mapping):
        if not value or not all(_UK_ROW_INDEX_RE.fullmatch(str(k)) for k in value):
            return False
        value = list(value.values())
    return isinstance(value, list) and any(
        isinstance(item, str) and _UK_AREA_KEY_RE.fullmatch(item) is not None
        for item in value
    )


def _uk_split_table_records(value: Mapping) -> list[dict] | None:
    """The rows of a pandas ``orient="split"`` table as records, else None.

    ``DataFrame.to_dict(orient="split")`` writes ``{"index": [...], "columns":
    [...], "data": [[...], ...]}``; each row becomes ``{column: cell}``, with
    its index label under ``index``, so it reads as any other record.
    """

    columns, data = value.get("columns"), value.get("data")
    if not (
        isinstance(columns, list)
        and all(isinstance(column, str) for column in columns)
        and isinstance(data, list)
        and all(isinstance(row, list) and len(row) == len(columns) for row in data)
    ):
        return None
    index = value.get("index")
    labels = index if isinstance(index, list) and len(index) == len(data) else []
    return [
        {
            **({"index": labels[position]} if labels else {}),
            **dict(zip(columns, row, strict=True)),
        }
        for position, row in enumerate(data)
    ]


def _uk_names_only_regions(value: object) -> bool:
    """Whether ``value`` is a region, nation or UK code, or a column of only those."""

    if isinstance(value, str):
        return _UK_REGION_KEY_RE.fullmatch(value) is not None
    if isinstance(value, Mapping):
        value = list(value.values())
    return (
        isinstance(value, list)
        and bool(value)
        and all(
            isinstance(item, str) and _UK_REGION_KEY_RE.fullmatch(item) is not None
            for item in value
        )
    )


def _uk_dense_disclosure_findings(name: str, payload: object) -> list[str]:
    """Per-area support figures in one JSON document (microcosm#1301).

    The sign-off drafter walks the entries it drafts with it, since they go
    into a public pull request; a release no longer withholds these figures
    (María's ruling of 2026-10-26).

    An area's rows, Kish ESS or distinct sources (a number, or a number
    written as text with or without thousands separators, under its name in
    any case) is found wherever it sits:

    - under its name in an area's record (a mapping with an ``area_code`` or
      a ``geography_id``, or any other field holding an area code, such as
      ``lad_code``, ``geography`` or ``code``), or under its name anywhere
      beneath an area key;
    - under its name in a table with an area column, as parallel lists, as
      pandas ``{row: value}`` columns or as a pandas ``split`` table;
    - under an area key beneath its name or a map of it (``{"ess":
      {"E06999999": 41.2}}``, ``{"rows_by_area": ...}``), through any level
      keys and lists between them;
    - as a minimum, maximum, median or other order statistic of a figure
      (``min_rows``, ``rows_min``, ``{"ess": {"p10": ...}}``, ``{"min":
      {"rows": ...}}``), however nested, outside the declared floors;
    - in a string that states an area's measured support ("rows 7 < 50").

    Region, nation and UK codes name no area. The walk reads key names and
    the shortfall wording only: a figure under another name, in other prose,
    or in a file that is not JSON is not found.

    The findings name where the figures are, never their values.
    """

    found: dict[str, list[str]] = {"figure": [], "extreme": [], "text": []}

    def number(value: object) -> bool:
        if isinstance(value, str):
            return _UK_NUMERIC_TEXT_RE.fullmatch(value) is not None
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def walk(
        value: object,
        path: str,
        label: str,
        *,
        area: bool,
        figure: bool,
        extreme: bool,
        statistic: bool,
        floors: bool,
    ) -> None:
        # ``label`` is the key the value sits under, or its column's name for
        # a list item or a pandas row. ``area`` holds inside an area's record
        # or table and beneath an area key; ``figure``, ``extreme``,
        # ``statistic`` and ``floors`` hold beneath a key naming a support
        # figure, an extreme of one, an order statistic, or the declared
        # floors.
        flags = {
            "figure": figure,
            "extreme": extreme,
            "statistic": statistic,
            "floors": floors,
        }
        if isinstance(value, Mapping):
            area = area or any(
                _uk_names_an_area(child)
                or (
                    str(key).lower() in _UK_AREA_ID_KEYS
                    and not _uk_names_only_regions(child)
                )
                for key, child in value.items()
            )
            records = _uk_split_table_records(value)
            if records is not None:
                # A split table's cells are walked as its rows' records, so
                # each cell sits under its column's name.
                prefix = f"{path}.data" if path else "data"
                for position, record in enumerate(records):
                    walk(record, f"{prefix}[{position}]", label, area=area, **flags)
                value = {key: child for key, child in value.items() if key != "data"}
            for raw_key, child in value.items():
                key = str(raw_key)
                name = key.lower()
                walk(
                    child,
                    f"{path}.{key}" if path else key,
                    label if _UK_ROW_INDEX_RE.fullmatch(key) else key,
                    area=area or _UK_AREA_KEY_RE.fullmatch(key) is not None,
                    figure=figure
                    or _UK_SUPPORT_FIGURE_NAME_RE.fullmatch(name) is not None,
                    extreme=extreme
                    or _UK_SUPPORT_EXTREME_KEY_RE.fullmatch(name) is not None,
                    statistic=statistic
                    or _UK_SUPPORT_STATISTIC_KEY_RE.fullmatch(name) is not None,
                    floors=floors or name == "floors",
                )
            return
        if isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, f"{path}[{index}]", label, area=area, **flags)
            return
        kind = None
        if number(value):
            if (area and _UK_SUPPORT_FIGURE_NAME_RE.fullmatch(label.lower())) or (
                figure and _UK_AREA_KEY_RE.fullmatch(label)
            ):
                kind = "figure"
            elif not floors and (extreme or (figure and statistic)):
                kind = "extreme"
        elif isinstance(value, str) and _UK_SUPPORT_FIGURE_TEXT_RE.search(value):
            kind = "text"
        if kind is not None:
            found[kind].append(path or "<document>")

    walk(
        payload,
        "",
        "",
        area=False,
        figure=False,
        extreme=False,
        statistic=False,
        floors=False,
    )
    wording = {
        "figure": "per-area support figure(s) (rows, ESS or distinct sources)",
        "extreme": (
            "minimum(s), maximum(s) or median(s) of an area support figure "
            "outside the floors"
        ),
        "text": "string(s) stating an area's measured support",
    }
    return [
        f"{name} carries {len(paths)} {wording[kind]} (microcosm#1301); first at "
        f"{paths[:_UK_DISCLOSURE_PATHS_SHOWN]}."
        for kind, paths in found.items()
        if paths
    ]


def _check_local_area_release_manifest(
    manifest: Mapping,
    release_id: str,
    failures: list[str],
) -> None:
    schema_version = manifest.get("schema_version")
    if schema_version != RELEASE_MANIFEST_SCHEMA_VERSION:
        failures.append(
            f"release_manifest.json 'schema_version' is {schema_version!r}; "
            f"this library publishes version {RELEASE_MANIFEST_SCHEMA_VERSION}."
        )
    build_folder = publishes_to_build_folder(release_id)
    build = manifest.get("build")
    if build_folder:
        _check_build_folder_identity(
            manifest, release_id, filename="release_manifest.json", failures=failures
        )
        _check_build_folder_release_details(
            manifest, release_id, failures, compatible_packages=False
        )
    elif not isinstance(build, Mapping) or not build.get("build_id"):
        failures.append("release_manifest.json is missing 'build.build_id'.")
    elif build["build_id"] != release_id:
        failures.append(
            f"release_manifest.json 'build.build_id' is "
            f"{build['build_id']!r} but the release directory is named "
            f"{release_id!r}."
        )
    _check_uk_release_identity(manifest, release_id, failures)
    _check_release_manifest_package(
        manifest.get("data_package"),
        field="data_package",
        # Legacy releases were recorded under the pre-rename package name.
        expected_name=("microcosm-data", "populace-data"),
        failures=failures,
    )
    default_datasets = manifest.get("default_datasets")
    if default_datasets != {}:
        failures.append(
            "release_manifest.json 'default_datasets' must be an empty "
            "object for a non-default local-area release; it claims no "
            f"default slot (got {default_datasets!r})."
        )
    if manifest.get("is_default") is not False:
        failures.append(
            "release_manifest.json 'is_default' must be false for a "
            "non-default local-area release."
        )
    namespace = manifest.get("namespace")
    if not isinstance(namespace, str) or not namespace:
        failures.append(
            "release_manifest.json must declare a non-empty 'namespace' for "
            "a non-default local-area release."
        )
    limitations = manifest.get("reviewed_limitations")
    if not isinstance(limitations, list):
        failures.append(
            "release_manifest.json must carry a 'reviewed_limitations' list "
            "(explicitly empty if none) for a non-default local-area release."
        )
    if manifest.get("area_support") is not None:
        _check_area_support_block(manifest["area_support"], limitations, failures)
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping) or not artifacts:
        failures.append(
            "release_manifest.json must declare a non-empty 'artifacts' map."
        )
        return
    if manifest.get("calibration_diagnostics") is not None:
        _check_calibration_diagnostics_declaration(manifest, artifacts, failures)
    microdata = [
        name
        for name, entry in artifacts.items()
        if isinstance(entry, Mapping) and entry.get("kind") == "microdata"
    ]
    # A local-annual build declares its base H5 and one H5 per projected
    # year; its dataset-file check below counts them.
    if len(microdata) != 1 and release_id != US_LOCAL_ANNUAL_RELEASE_ID:
        failures.append(
            "release_manifest.json must declare exactly one microdata "
            f"artifact; found {sorted(microdata)!r}."
        )
    if build_folder:
        _check_build_folder_artifacts(artifacts, failures)
        # A new build of the US local-area release declares its dataset file.
        _check_us_release_dataset_file(
            artifacts, release_id, failures, manifest=manifest
        )
        return
    for name, entry in artifacts.items():
        if not isinstance(entry, Mapping):
            failures.append(
                f"release_manifest.json artifact {name!r} must be an object."
            )
            continue
        for field in ("kind", "path", "repo_id", "revision", "sha256"):
            if not entry.get(field):
                failures.append(
                    f"release_manifest.json artifact {name!r} is missing {field!r}."
                )
        revision = entry.get("revision")
        pinned = revision == release_id
        if revision is not None and not pinned:
            failures.append(
                f"release_manifest.json artifact {name!r} revision "
                f"{revision!r} is not pinned to the release id "
                f"{release_id!r}; non-default artifacts are discoverable by "
                "their immutable tag only."
            )
        sha = entry.get("sha256")
        if isinstance(sha, str) and not _SHA256_RE.fullmatch(sha):
            failures.append(
                f"release_manifest.json artifact {name!r} sha256 {sha!r} is "
                "not a 64-hex digest."
            )


def _check_local_area_gates(gate_summary: Mapping, failures: list[str]) -> None:
    gates = gate_summary.get("gates")
    if not isinstance(gates, Mapping) or not gates:
        failures.append("gate_summary.json must carry a non-empty 'gates' object.")
        return
    for name, gate in gates.items():
        if not isinstance(gate, Mapping) or "passed" not in gate:
            failures.append(
                f"gate_summary.json gate {name!r} must be an object with a "
                "'passed' flag."
            )
            continue
        if gate["passed"] is not True:
            failures.append(
                f"gate_summary.json gate {name!r} did not pass; a "
                "non-default local-area release still publishes only green "
                "gates."
            )


def _refuse_misplaced_annual_years(release_dir: Path, manifest: object) -> None:
    """Refuse a build-folder build whose release does not match its annual years.

    In the build-folder layout only builds of the annual releases
    (:data:`US_ANNUAL_BASE_RELEASES`: :data:`US_ANNUAL_RELEASE_ID` and
    :data:`US_LOCAL_ANNUAL_RELEASE_ID`) declare ``metadata.dataset_years``,
    and each of them must
    (:func:`microcosm.data.annual_projections.annual_release_refusal`). It
    runs before a release's contract chooses its validator, so a source
    enrichment or an evidence-tier build is held to it too. A tagged release
    keeps its optional annual family.
    """
    if not isinstance(manifest, Mapping):
        return
    from microcosm.data.annual_projections import annual_release_refusal

    refusal = annual_release_refusal(release_dir.name, manifest)
    if refusal is not None:
        raise ReleaseContractError(
            release_dir, [f"annual projection extension: {refusal}"]
        )


def _refuse_a_receipt_donor_that_is_not_an_enrichment(
    release_dir: Path, manifest: object
) -> None:
    """Refuse a build of :data:`US_RECEIPT_DONOR_RELEASE_ID` that is not a
    source enrichment.

    The release's role is ``national`` and its rule for the dataset is only a
    file name, so without this a calibrated national build named after the
    donor's file would pass as a donor. The
    source-enrichment contract then checks that the enrichment is a receipt
    enrichment.
    """
    if release_dir.name != US_RECEIPT_DONOR_RELEASE_ID:
        return
    from microcosm.data.source_enrichment import SOURCE_ENRICHMENT_RELEASE_TYPE

    release_type = (
        manifest.get("release_type") if isinstance(manifest, Mapping) else None
    )
    if release_type != SOURCE_ENRICHMENT_RELEASE_TYPE:
        raise ReleaseContractError(
            release_dir,
            [
                f"{US_RECEIPT_DONOR_RELEASE_ID!r} takes only receipt source "
                f"enrichments (release_type {SOURCE_ENRICHMENT_RELEASE_TYPE!r}); "
                f"this build declares release_type {release_type!r}"
            ],
        )


def _release_build_details(release_manifest: object) -> Mapping | None:
    """The fields that describe how a release's build was made.

    In the tagged layout they are the release manifest's ``build`` object; in
    the build-folder layout ``build`` is the build's ID and they are at the
    manifest's top level.
    """
    if not isinstance(release_manifest, Mapping):
        return None
    build = release_manifest.get("build")
    if isinstance(build, Mapping):
        return build
    if isinstance(build, str):
        return release_manifest
    return None


def _built_with_us_engine_label(
    release_manifest: Mapping | None, failures: list[str]
) -> str | None:
    """``"policyengine-us <version>"`` for the manifest's built-with model.

    That is the label :func:`microcosm.data.stored_inputs.installed_us_engine`
    gives the engine a seam graded against, and every seam records its
    built-with model from the same installed distribution. ``None``, with a
    failure line, when the manifest does not record a policyengine-us version.
    """

    build = _release_build_details(release_manifest)
    model = (
        build.get("built_with_model_package") if isinstance(build, Mapping) else None
    )
    version = model.get("version") if isinstance(model, Mapping) else None
    if (
        not isinstance(model, Mapping)
        or model.get("name") != "policyengine-us"
        or not isinstance(version, str)
        or not version
        or version in {"unknown", "not-installed"}
    ):
        failures.append(
            "release_manifest.json must record build.built_with_model_package "
            "as policyengine-us with a resolved version: the stored-input "
            "verdict is certified against that engine (microcosm#1026)."
        )
        return None
    return f"policyengine-us {version}"


def _is_sorted_model_named_list(value: object) -> bool:
    """A list of distinct model-named column names in sorted order."""

    return (
        isinstance(value, list)
        and all(isinstance(column, str) and is_model_named(column) for column in value)
        and value == sorted(set(value))
    )


def _check_stored_input_verdict(
    verdict: Mapping,
    *,
    owner: str,
    engine_label: str | None,
    failures: list[str],
) -> None:
    """The fields every seam's stored-input verdict records, checked engine-free.

    The engine a verdict names must be the built-with engine (``engine_label``;
    ``None`` when the manifest does not record one, already a failure). The
    register digest must be a sha256, and the registered non-variable columns
    the release stores must be a sorted list of distinct model-named names,
    the form :func:`microcosm.data.stored_inputs.require_h5_stored_inputs`
    writes. Nothing here imports an engine or reads the H5.
    """

    engine = verdict.get("engine")
    if engine_label is not None and engine != engine_label:
        failures.append(
            f"{owner} graded the release against {engine!r}, not its built-with "
            f"engine {engine_label!r}: the verdict certifies nothing about the "
            "engine the release records (microcosm#1026)."
        )
    register = verdict.get("register_sha256")
    if not isinstance(register, str) or not _SHA256_RE.fullmatch(register):
        failures.append(
            f"{owner} 'register_sha256' must be a 64-character lowercase sha256."
        )
    if not _is_sorted_model_named_list(verdict.get("registered_non_variables")):
        failures.append(
            f"{owner} 'registered_non_variables' must be a sorted list of "
            "distinct model-named column names."
        )


def _check_us_local_area_stored_inputs_gate(
    gate_summary: Mapping,
    *,
    release_manifest: Mapping | None,
    build_manifest: Mapping | None,
    failures: list[str],
    release_id: str | None = None,
) -> None:
    """Require the ACS package stage's stored-input gate, bound to the release.

    microcosm#1034: :func:`_check_local_area_gates` reads only the gates a
    summary lists, so a US local-area release packaged by a tool without the
    stored-input check (microcosm#1026), or with the gate deleted, validated
    anyway. The gate must be present and green (``passed`` is checked there),
    record no failures, say it was checked when the release was packaged, name
    the built-with engine, and certify the bytes the manifest pins as its one
    microdata artifact; ``build_manifest.json`` must carry the same entry.
    Engine-free: the check reads JSON only.

    In a local-annual build (``release_id`` is
    :data:`US_LOCAL_ANNUAL_RELEASE_ID`) the gate is the base build's, carried
    unchanged, and it certifies the base H5, the build's one microdata
    artifact that is not a projected year (:func:`_us_local_area_gated_microdata`).

    No published release is exempt. The four US local-area releases on the Hub
    predate the gate. Nothing re-validates a published release automatically,
    so only a fresh publish of a local directory runs this; re-publishing one
    of them means re-packaging it, which runs the check. A local-annual build
    carries its base build's gate, so its base must be a build packaged with
    the check. One of them
    (``populace-us-2024-buildo-acs-local-767312d60-20260923T074941Z``) stores
    two columns the check refuses.
    """

    key = US_STORED_INPUTS_EVIDENCE_KEY
    gates = gate_summary.get("gates")
    gate = gates.get(key) if isinstance(gates, Mapping) else None
    if not isinstance(gate, Mapping):
        failures.append(
            f"gate_summary.json must carry the {key!r} gate for a US "
            "non-default local-area release (microcosm#1026, #1034): package "
            "it with tools/build_us_acs_local_release.py --stage package, which "
            "checks the calibrated H5's stored columns against the "
            "policyengine-us the release records as built-with."
        )
        return
    owner = f"gate_summary.json gate {key!r}"
    if gate.get("failures") != []:
        failures.append(f"{owner} must record an empty 'failures' list.")
    stage = gate.get("checked_at_stage")
    if stage != US_LOCAL_AREA_STORED_INPUTS_STAGE:
        failures.append(
            f"{owner} must be checked_at_stage "
            f"{US_LOCAL_AREA_STORED_INPUTS_STAGE!r} (the bytes the release "
            f"ships), got {stage!r}."
        )
    _check_stored_input_verdict(
        gate,
        owner=owner,
        engine_label=_built_with_us_engine_label(release_manifest, failures),
        failures=failures,
    )
    microdata = _us_local_area_gated_microdata(release_manifest, release_id)
    # More or fewer than one microdata artifact is already a manifest failure.
    if len(microdata) == 1 and gate.get("artifact_sha256") != microdata[0].get(
        "sha256"
    ):
        failures.append(
            f"{owner} certifies artifact_sha256 {gate.get('artifact_sha256')!r}, "
            "not the release's microdata artifact "
            f"({microdata[0].get('sha256')!r})."
        )
    if isinstance(build_manifest, Mapping):
        build_gates = build_manifest.get("gates")
        recorded = build_gates.get(key) if isinstance(build_gates, Mapping) else None
        if recorded != gate:
            failures.append(
                f"build_manifest.json gates.{key} must equal the "
                f"gate_summary.json {key!r} gate; the package stage writes "
                "both from one entry."
            )


def us_engine_scopes_spm_universe(engine_label: object) -> bool:
    """Is ``"policyengine-us <version>"`` a reviewed universe-scoping engine?

    True only for a label naming a version in
    :data:`US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS`. Anything else, including a
    label this function cannot read, is an engine that measures every unit.
    """

    prefix = "policyengine-us "
    return (
        isinstance(engine_label, str)
        and engine_label.startswith(prefix)
        and engine_label[len(prefix) :] in US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS
    )


def _check_us_local_area_spm_measurement_gate(
    gate_summary: Mapping,
    *,
    release_manifest: Mapping | None,
    build_manifest: Mapping | None,
    failures: list[str],
    release_id: str | None = None,
) -> None:
    """Require the ACS package stage's SPM measurement gate, bound to the release.

    microcosm#1263: the ACS local-area release of 2026-09-23 had 5,274 SPM
    units with no classified adult, so every US state and district simulation
    on it raised ``SPM_COMPOSITION_REQUIRED``. Nothing in the contract counted
    them. The package stage now grades the calibrated H5 against its
    built-with engine; this requires that verdict. The gate must be present
    and green, record no failures, have been checked when the release was
    packaged, name the built-with engine and certify the release's one
    microdata artifact. Its details must show a complete stored SPM
    independence role, counts that agree with one another, the measured scope
    the reviewed register assigns the built-with engine
    (:data:`US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS`), and no measured unit and
    no unit inside the source SPM universe without a classified adult.
    ``build_manifest.json`` must carry the same entry. Engine-free: the check
    reads JSON only.

    No published US local-area release carries this gate; re-publishing one
    means re-packaging it, which runs the check.
    """

    key = US_SPM_MEASUREMENT_EVIDENCE_KEY
    gates = gate_summary.get("gates")
    gate = gates.get(key) if isinstance(gates, Mapping) else None
    if not isinstance(gate, Mapping):
        failures.append(
            f"gate_summary.json must carry the {key!r} gate for a US "
            "non-default local-area release (microcosm#1263): package it with "
            "tools/build_us_acs_local_release.py --stage package, which grades "
            "the calibrated H5's SPM measurement composition against the "
            "policyengine-us the release records as built-with."
        )
        return
    owner = f"gate_summary.json gate {key!r}"
    if gate.get("failures") != []:
        failures.append(f"{owner} must record an empty 'failures' list.")
    stage = gate.get("checked_at_stage")
    if stage != US_LOCAL_AREA_SPM_MEASUREMENT_STAGE:
        failures.append(
            f"{owner} must be checked_at_stage "
            f"{US_LOCAL_AREA_SPM_MEASUREMENT_STAGE!r} (the bytes the release "
            f"ships), got {stage!r}."
        )
    # The stored-input check already reports a manifest without a built-with
    # engine; repeating that line here would only duplicate it.
    engine_label = _built_with_us_engine_label(release_manifest, [])
    if engine_label is not None and gate.get("engine") != engine_label:
        failures.append(
            f"{owner} graded against {gate.get('engine')!r}, not the "
            f"built-with engine {engine_label!r}."
        )
    details = gate.get("details")
    if not isinstance(details, Mapping):
        failures.append(f"{owner} must carry a 'details' object.")
    else:
        _check_spm_measurement_details(
            details, owner=owner, engine=gate.get("engine"), failures=failures
        )
    microdata = _us_local_area_gated_microdata(release_manifest, release_id)
    # More or fewer than one microdata artifact is already a manifest failure.
    if len(microdata) == 1 and gate.get("artifact_sha256") != microdata[0].get(
        "sha256"
    ):
        failures.append(
            f"{owner} certifies artifact_sha256 {gate.get('artifact_sha256')!r}, "
            "not the release's microdata artifact "
            f"({microdata[0].get('sha256')!r})."
        )
    if isinstance(build_manifest, Mapping):
        build_gates = build_manifest.get("gates")
        recorded = build_gates.get(key) if isinstance(build_gates, Mapping) else None
        if recorded != gate:
            failures.append(
                f"build_manifest.json gates.{key} must equal the "
                f"gate_summary.json {key!r} gate; the package stage writes "
                "both from one entry."
            )


def _check_spm_measurement_details(
    details: Mapping, *, owner: str, engine: object, failures: list[str]
) -> None:
    """The SPM measurement gate's details describe a measurable release.

    The record is self-reported, so every count is held to the others and the
    measured scope is held to the reviewed register of scoping engines
    (:data:`US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS`), not to the record's own
    say-so: an ``included_units`` record under an engine that measures every
    unit would excuse the units outside the universe.
    """

    owner = f"{owner} details"
    if details.get("role_column_present") is not True:
        failures.append(
            f"{owner} must record a stored is_spm_independent_minor_role column."
        )
    for name in ("role_null_values", "role_non_boolean_values"):
        if details.get(name) != 0 or type(details.get(name)) is not int:
            failures.append(f"{owner} {name!r} must be 0, got {details.get(name)!r}.")

    def split(name: str) -> tuple[int, int] | None:
        value = details.get(name)
        if not isinstance(value, Mapping) or set(value) != {"INCLUDED", "OUTSIDE"}:
            return None
        pair = (value["INCLUDED"], value["OUTSIDE"])
        return pair if all(type(v) is int and v >= 0 for v in pair) else None

    counts = {
        name: details.get(name)
        for name in (
            "n_units",
            "n_measured_units",
            "n_measured_units_without_classified_adult",
            "n_units_without_classified_adult",
        )
    }
    units = split("n_units_by_universe")
    unclassified = split("n_units_without_classified_adult_by_universe")
    if (
        not all(type(value) is int and value >= 0 for value in counts.values())
        or units is None
        or unclassified is None
    ):
        failures.append(
            f"{owner} must record non-negative integer counts {sorted(counts)} "
            "and INCLUDED/OUTSIDE splits n_units_by_universe and "
            "n_units_without_classified_adult_by_universe."
        )
        return
    if counts["n_units"] < 1 or sum(units) != counts["n_units"]:
        failures.append(
            f"{owner} n_units_by_universe {units} must sum to its "
            f"{counts['n_units']} units, and there must be at least one."
        )
    if sum(unclassified) != counts["n_units_without_classified_adult"] or any(
        part > whole for part, whole in zip(unclassified, units, strict=True)
    ):
        failures.append(
            f"{owner} n_units_without_classified_adult_by_universe {unclassified} "
            "must sum to n_units_without_classified_adult "
            f"({counts['n_units_without_classified_adult']}) and fit inside "
            f"n_units_by_universe {units}."
        )

    scopes = details.get("engine_scopes_spm_universe")
    reviewed = us_engine_scopes_spm_universe(engine)
    if type(scopes) is not bool or scopes != reviewed:
        failures.append(
            f"{owner} engine_scopes_spm_universe is {scopes!r}, but {engine!r} "
            f"{'is' if reviewed else 'is not'} a reviewed universe-scoping engine "
            "(US_SPM_UNIVERSE_SCOPING_MODEL_VERSIONS); the measured scope "
            "follows the engine, not the record."
        )
        return
    expected_scope = "included_units" if reviewed else "all_units"
    expected_measured = units[0] if reviewed else counts["n_units"]
    expected_unclassified = (
        unclassified[0] if reviewed else counts["n_units_without_classified_adult"]
    )
    if details.get("measured_scope") != expected_scope:
        failures.append(
            f"{owner} measured_scope must be {expected_scope!r} under {engine!r}, "
            f"got {details.get('measured_scope')!r}."
        )
    if counts["n_measured_units"] != expected_measured:
        failures.append(
            f"{owner} must measure {expected_measured} units ({expected_scope}), "
            f"got {counts['n_measured_units']}."
        )
    if counts["n_measured_units_without_classified_adult"] != expected_unclassified:
        failures.append(
            f"{owner} n_measured_units_without_classified_adult "
            f"({counts['n_measured_units_without_classified_adult']}) must equal "
            f"the unclassified units in its measured scope ({expected_unclassified})."
        )
    if reviewed and details.get("universe_declared_in_release") is not True:
        failures.append(
            f"{owner} must record universe_declared_in_release: true; a scoping "
            "engine cannot measure a release that declares no universe."
        )
    if expected_unclassified != 0:
        failures.append(
            f"{owner} records {expected_unclassified} measured SPM unit(s) with "
            "no classified adult; every SPM measurement on the release would "
            "raise SPM_COMPOSITION_REQUIRED."
        )
    if unclassified[0] != 0:
        failures.append(
            f"{owner} records {unclassified[0]} unit(s) inside the source SPM "
            "universe without a classified adult; that is a housing-unit data "
            "defect under any engine."
        )


def stored_input_evidence_manifest_block(
    payload: Mapping, *, dataset_sha256: str
) -> dict[str, object]:
    """The manifests' ``stored_inputs`` block for a fiscal-refresh release.

    ``payload`` is the gate-evidence file
    (:data:`US_STORED_INPUTS_EVIDENCE_FILE`) the fiscal-refresh tool writes
    when its stored-input gate has run. The block names the file, the stage,
    the verdict and the details the gate recorded, and binds them to
    ``dataset_sha256``, the H5 the manifests pin. The tool writes the
    manifests only after the post-write check found that the written H5 earns
    the verdict the gate reached, so the block is the verdict on those bytes.
    The tool builds both manifests' blocks with this function and the
    publisher recomputes it from the shipped file, so the three agree or the
    release is refused.

    Raises:
        KeyError, TypeError, ValueError: ``payload`` is not a stored-input
            evidence payload; the publisher reports the file's shape first.
    """

    gate = payload[US_STORED_INPUTS_EVIDENCE_KEY]
    # The details first, so none of them can stand in for the four fields the
    # block itself asserts.
    return {
        **dict(gate["details"]),
        "evidence": US_STORED_INPUTS_EVIDENCE_FILE,
        "checked_at_stage": payload["checked_at_stage"],
        "passed": gate["passed"],
        "dataset_sha256": dataset_sha256,
    }


def _stored_input_evidence_payload_failures(
    payload: Mapping,
    *,
    engine_label: str | None,
    evidence_tier: bool,
) -> list[str]:
    """Why a fiscal-refresh stored-input evidence file is not a valid verdict.

    Read by the certified and evidence contracts alike. The file must be the
    schema the tool writes, enforced, from the export-frame stage, and its
    verdict must be internally consistent: ``passed`` exactly when it records
    no failure line; when the gate evaluated, one line per refused column in
    column order, each quoting its column, the refused and registered columns
    sorted, distinct, model-named and disjoint, and the stored-column count at
    least their total; when it could not evaluate, one line and the reason.
    The verdict names the built-with engine (:func:`_check_stored_input_verdict`).
    A certified release must have evaluated and refused nothing; an evidence
    release may carry refusals, which :func:`_check_us_stored_input_evidence`
    binds to ``known_failures``.
    """

    owner = f"{US_STORED_INPUTS_EVIDENCE_FILE} stored_inputs"
    failures: list[str] = []
    schema_version = payload.get("schema_version")
    if (
        type(schema_version) is not int
        or schema_version != US_STORED_INPUTS_EVIDENCE_SCHEMA_VERSION
    ):
        failures.append(
            f"{US_STORED_INPUTS_EVIDENCE_FILE} schema_version must be "
            f"{US_STORED_INPUTS_EVIDENCE_SCHEMA_VERSION}, got {schema_version!r}."
        )
    if payload.get("enforced") is not True:
        failures.append(
            f"{US_STORED_INPUTS_EVIDENCE_FILE} must record enforced: true; the "
            "stored-input gate has no waiver."
        )
    stage = payload.get("checked_at_stage")
    if stage != US_FISCAL_STORED_INPUTS_STAGE:
        failures.append(
            f"{US_STORED_INPUTS_EVIDENCE_FILE} must be checked_at_stage "
            f"{US_FISCAL_STORED_INPUTS_STAGE!r}, got {stage!r}."
        )
    gate = payload.get(US_STORED_INPUTS_EVIDENCE_KEY)
    details = gate.get("details") if isinstance(gate, Mapping) else None
    lines = gate.get("failures") if isinstance(gate, Mapping) else None
    if (
        not isinstance(gate, Mapping)
        or not isinstance(details, Mapping)
        or not isinstance(lines, list)
        or not all(isinstance(line, str) and line for line in lines)
        or not isinstance(gate.get("passed"), bool)
    ):
        failures.append(
            f"{owner} must be an object with a boolean 'passed', a 'failures' "
            "list of non-empty strings and a 'details' object."
        )
        return failures
    if gate["passed"] != (lines == []):
        failures.append(
            f"{owner} 'passed' must be true exactly when it records no failure line."
        )
    evaluated = details.get("evaluated")
    if evaluated is True:
        _check_stored_input_verdict(
            details,
            owner=f"{owner}.details",
            engine_label=engine_label,
            failures=failures,
        )
        refused = details.get("refused")
        registered = details.get("registered_non_variables")
        if not _is_sorted_model_named_list(refused):
            failures.append(
                f"{owner}.details 'refused' must be a sorted list of distinct "
                "model-named column names."
            )
        elif _is_sorted_model_named_list(registered):
            if set(refused) & set(registered):
                failures.append(
                    f"{owner}.details lists "
                    f"{sorted(set(refused) & set(registered))} as both refused "
                    "and registered; a registered column is never refused."
                )
            stored = details.get("stored_columns")
            if type(stored) is not int or stored < len(refused) + len(registered):
                failures.append(
                    f"{owner}.details 'stored_columns' must be an integer at "
                    "least the number of refused and registered columns, got "
                    f"{stored!r}."
                )
            if len(lines) != len(refused) or any(
                f"stored column '{column}'" not in line
                for column, line in zip(refused, lines, strict=True)
            ):
                failures.append(
                    f"{owner} must record one failure line per refused column, "
                    "in column order, each quoting its column."
                )
        if not evidence_tier and (refused != [] or lines != []):
            failures.append(
                f"{owner} refused {refused!r}: a certified release stores no "
                "model-named column its built-with engine lacks "
                "(microcosm#1026). Rename each to the live input, stop storing "
                "it, or add a reviewed register entry, and rebuild."
            )
    elif evaluated is False:
        error = details.get("error")
        if len(lines) != 1 or not isinstance(error, str) or not error:
            failures.append(
                f"{owner} could not evaluate, so it must record exactly one "
                "failure line and a non-empty 'error'."
            )
        if not evidence_tier:
            failures.append(
                f"{owner} never evaluated ({error!r}); a certified release's "
                "stored columns must have been checked against its built-with "
                "engine."
            )
    else:
        failures.append(f"{owner}.details 'evaluated' must be a boolean.")
    return failures


def _check_us_stored_input_evidence(
    release_dir: Path,
    *,
    build_manifest: Mapping | None,
    release_manifest: Mapping | None,
    failures: list[str],
    evidence_tier: bool,
) -> None:
    """Require a US national release to bind its stored-input verdict.

    microcosm#1034: the fiscal-refresh tool's stored-input gate
    (microcosm#1026) once recorded its verdict only in run telemetry, so a
    release built by a tool without the gate, or on a branch without it,
    validated the same as one built with it. Every US national calibration
    release (both tiers) must now carry:

    - the gate-evidence file :data:`US_STORED_INPUTS_EVIDENCE_FILE`, bound as
      the ``release_manifest.json`` artifact :data:`US_STORED_INPUTS_EVIDENCE_KEY`
      (kind ``diagnostics``) and present in the release directory with those
      bytes, its status ``bound`` in both manifests' ``gate_evidence`` block
      (which must agree);
    - a valid verdict in it (:func:`_stored_input_evidence_payload_failures`)
      against the built-with engine, which must also be the policyengine-us
      ``build_manifest.json`` records as its runtime;
    - the same ``stored_inputs`` block in ``build_manifest.json`` and
      ``release_manifest.json``'s ``build`` section, equal to
      :func:`stored_input_evidence_manifest_block` of the file for the H5
      ``build_manifest.json`` pins;
    - at the evidence tier, every failure line the file records carried
      verbatim in ``known_failures``.

    Engine-free: JSON and one file hash. No published release is exempt: none
    of the US national calibration releases on the Hub carries gate evidence
    (it was first bound on 2026-09-24). Nothing re-validates a published
    release automatically. The paths that run the contract on one again, a
    publish retry of its directory or an annual-projection cut on it as a
    base, are re-certifications, and every published US national base already
    fails the unchanged calibration-diagnostics schema rule (Build P records
    schema 5), so re-certifying one means rebuilding it with a tool that runs
    the gate.
    """

    key = US_STORED_INPUTS_EVIDENCE_KEY
    filename = US_STORED_INPUTS_EVIDENCE_FILE
    missing_hint = (
        "rebuild with tools/build_us_fiscal_refresh_release.py, whose "
        "stored-input gate writes and binds it (microcosm#1026, #1034)."
    )
    build = _release_build_details(release_manifest)
    statuses: list[object] = []
    for source, holder in (
        ("build_manifest.json", build_manifest),
        ("release_manifest.json build", build),
    ):
        if not isinstance(holder, Mapping):
            continue  # the manifest's own shape failure is already recorded
        gate_evidence = holder.get("gate_evidence")
        statuses.append(gate_evidence)
        status = gate_evidence.get(key) if isinstance(gate_evidence, Mapping) else None
        if status != "bound":
            failures.append(
                f"{source} gate_evidence must record {key!r} as 'bound', got "
                f"{status!r}; {missing_hint}"
            )
    if len(statuses) == 2 and statuses[0] != statuses[1]:
        failures.append(
            "build_manifest.json and release_manifest.json build record "
            "different gate_evidence blocks; the tool writes both from one."
        )

    artifacts = (
        release_manifest.get("artifacts")
        if isinstance(release_manifest, Mapping)
        else None
    )
    artifact = artifacts.get(key) if isinstance(artifacts, Mapping) else None
    if (
        not isinstance(artifact, Mapping)
        or artifact.get("path") != filename
        or artifact.get("kind") != "diagnostics"
    ):
        failures.append(
            f"release_manifest.json must declare the {key!r} artifact as the "
            f"diagnostics file {filename!r}; {missing_hint}"
        )
        return
    path = release_dir / filename
    if not path.is_file():
        failures.append(
            f"{filename} is missing from the release directory; the manifest "
            "binds it as the stored-input verdict."
        )
        return
    if _sha256(path) != artifact.get("sha256"):
        return  # _check_local_artifact_hashes names the mismatch
    payload_failures: list[str] = []
    payload = _load_json(path, payload_failures)
    failures.extend(payload_failures)
    if payload is None:
        return
    engine_label = _built_with_us_engine_label(release_manifest, failures)
    runtime = (
        build_manifest.get("runtime") if isinstance(build_manifest, Mapping) else None
    )
    runtime_version = (
        runtime.get("policyengine-us") if isinstance(runtime, Mapping) else None
    )
    if engine_label is not None and engine_label != (
        f"policyengine-us {runtime_version}"
    ):
        failures.append(
            "build_manifest.json runtime policyengine-us "
            f"{runtime_version!r} is not the built-with engine "
            f"{engine_label!r} the stored-input verdict is certified against."
        )
    shape_failures = _stored_input_evidence_payload_failures(
        payload, engine_label=engine_label, evidence_tier=evidence_tier
    )
    failures.extend(shape_failures)
    if shape_failures:
        return
    dataset = (
        build_manifest.get("dataset") if isinstance(build_manifest, Mapping) else None
    )
    dataset_sha256 = dataset.get("sha256") if isinstance(dataset, Mapping) else None
    if isinstance(dataset_sha256, str):
        expected = stored_input_evidence_manifest_block(
            payload, dataset_sha256=dataset_sha256
        )
        for source, holder in (
            ("build_manifest.json", build_manifest),
            ("release_manifest.json build", build),
        ):
            if isinstance(holder, Mapping) and holder.get(key) != expected:
                failures.append(
                    f"{source} {key!r} block must equal the verdict in {filename} "
                    "bound to the H5 build_manifest.json pins "
                    f"(dataset_sha256 {dataset_sha256})."
                )
    if evidence_tier and isinstance(release_manifest, Mapping):
        known_failures = release_manifest.get("known_failures")
        if isinstance(known_failures, list):
            _recorded_failure_subset_binding(
                payload[key]["failures"],
                recorded_texts=[
                    entry.get("failure")
                    for entry in known_failures
                    if isinstance(entry, Mapping)
                    and isinstance(entry.get("failure"), str)
                ],
                source=f"{filename} stored_inputs.failures",
                failures=failures,
                verbatim=True,
            )


def _check_uk_withheld_totals(
    diagnostics: Mapping, withheld: set[str], failures: list[str]
) -> None:
    """While a row is withheld, no total over every row and no rollup names it.

    microcosm#1262 (the third review of #1305): the loss trajectory is empty,
    the options keep their published settings only, with the iterate
    receipt's losses null, and neither the past-cap census nor the weakest
    families or areas name a withheld row. The fourth review: the restated
    totals are recomputed from the published rows
    (:func:`_check_uk_restated_totals`).
    """

    file = "calibration_diagnostics.json"
    if diagnostics.get("loss_trajectory"):
        failures.append(f"{file} withholds rows but keeps a loss trajectory.")
    options = diagnostics.get("options")
    for key, value in options.items() if isinstance(options, Mapping) else ():
        if key == "iterate_selection_receipt" and isinstance(value, Mapping):
            kept = sorted(
                field
                for field, item in value.items()
                if field not in UK_WITHHELD_PUBLISHED_ITERATE_FIELDS
                and item is not None
            )
            if kept:
                failures.append(
                    f"{file} withholds rows but options.iterate_selection_receipt "
                    f"keeps {kept}."
                )
        elif key not in UK_WITHHELD_PUBLISHED_OPTIONS and value is not None:
            failures.append(f"{file} withholds rows but options.{key} is not null.")
    named: set[str] = set()
    census = diagnostics.get("past_cap_census")
    if isinstance(census, Mapping):
        named |= {
            str(row.get("name"))
            for row in census.get("pushed_out_rows") or ()
            if isinstance(row, Mapping)
        }
    uk = diagnostics.get("uk_diagnostics")
    if isinstance(uk, Mapping):
        named |= {
            str(row.get("worst_target"))
            for row in uk.get("weakest_families") or ()
            if isinstance(row, Mapping)
        }
        areas = uk.get("weakest_areas_by_fit")
        if isinstance(areas, Mapping):
            for block in ("bottom_by_fit", "countries"):
                named |= {
                    str(row.get("worst_target"))
                    for row in areas.get(block) or ()
                    if isinstance(row, Mapping)
                }
    if named & withheld:
        failures.append(
            f"{file} names {len(named & withheld)} withheld row(s) in its past-cap "
            "census or its rollups."
        )
    _check_uk_restated_totals(diagnostics, withheld, failures)


#: A row inside 10% of its target, as the UK pass rates count it.
_UK_WITHIN_RELATIVE_ERROR = 0.10
_UK_RESTATED_REL_TOLERANCE = 1e-9
_UK_RESTATED_ABS_TOLERANCE = 1e-12


def _check_uk_restated_totals(
    diagnostics: Mapping, withheld: set[str], failures: list[str]
) -> None:
    """Recompute a withholding payload's totals from its published rows.

    microcosm#1262, the fourth review of #1305: a total over every row put
    back passes every shape check, and less the published rows' share gives
    a withheld row back. The final loss is the published rows' summed
    contributions; the initial loss is their loss-weight shares times their
    capped scaled errors at the input estimates, on the basis's cap; the
    fraction within 10%, the past-cap census and the pass counts by
    geography level count the published rows only. A published row without
    the fields to recompute them is refused, since the totals could not be
    checked. The family and area rollups are held to naming no withheld row
    only.
    """

    file = "calibration_diagnostics.json"
    rows = [row for row in diagnostics.get("targets") or () if isinstance(row, Mapping)]
    published = [row for row in rows if str(row.get("name")) not in withheld]
    if not published:
        failures.append(f"{file} withholds every row, so no total can be restated.")
        return
    basis = diagnostics.get("target_loss_basis")
    cap = basis.get("cap") if isinstance(basis, Mapping) else None
    fields = (
        "final_loss_contribution",
        "target_loss_weight_share",
        "target_loss_scale",
        "target",
        "initial_estimate",
        "relative_error",
    )
    if not _finite_number(cap) or any(
        not _finite_number(row.get(field)) for row in published for field in fields
    ):
        failures.append(
            f"{file} withholds rows, but its loss basis or a published row lacks "
            "the fields its restated totals are recomputed from."
        )
        return
    if any(float(row["target_loss_scale"]) <= 0 for row in published):
        failures.append(
            f"{file} withholds rows, but a published loss scale is not positive."
        )
        return
    within = sum(
        abs(float(row["relative_error"])) <= _UK_WITHIN_RELATIVE_ERROR
        for row in published
    )
    restated = {
        "final_loss": math.fsum(
            float(row["final_loss_contribution"]) for row in published
        ),
        "initial_loss": math.fsum(
            float(row["target_loss_weight_share"])
            * min(
                abs(float(row["initial_estimate"]) - float(row["target"]))
                / float(row["target_loss_scale"]),
                float(cap),
            )
            for row in published
        ),
        "fraction_within_10pct": within / len(published),
    }
    for field, expected in restated.items():
        value = diagnostics.get(field)
        if not _finite_number(value) or not math.isclose(
            float(value),
            expected,
            rel_tol=_UK_RESTATED_REL_TOLERANCE,
            abs_tol=_UK_RESTATED_ABS_TOLERANCE,
        ):
            failures.append(
                f"{file} withholds rows, but its {field} is not restated over the "
                "published rows."
            )
    census = diagnostics.get("past_cap_census")
    if census is not None and _uk_census_over(published, census) != {
        key: census.get(key) if isinstance(census, Mapping) else None
        for key in _UK_CENSUS_COUNTS
    }:
        failures.append(
            f"{file} withholds rows, but its past_cap_census does not count the "
            "published rows only."
        )
    uk = diagnostics.get("uk_diagnostics")
    levels = (
        uk.get("target_pass_rates_by_geography_level")
        if isinstance(uk, Mapping)
        else None
    )
    if isinstance(levels, list):
        counted = [level for level in levels if isinstance(level, Mapping)]
        if sum(
            int(level.get("n_within_10pct") or 0) for level in counted
        ) != within or sum(int(level.get("n_scored") or 0) for level in counted) != len(
            rows
        ):
            failures.append(
                f"{file} withholds rows, but its pass rates by geography level do "
                "not count the published rows' passes over every scored row."
            )


_UK_CENSUS_COUNTS = (
    "n_targets",
    "initial_past_cap",
    "final_past_cap",
    "escaped",
    "frozen",
    "pushed_out",
)


def _uk_census_over(rows: list[Mapping], census: object) -> dict[str, object] | None:
    """The past-cap census's counts over ``rows``, on the census's own cap."""

    cap = census.get("cap") if isinstance(census, Mapping) else None
    if not _finite_number(cap):
        return None
    counts = dict.fromkeys(_UK_CENSUS_COUNTS, 0)
    counts["n_targets"] = len(rows)
    for row in rows:
        values = [
            row.get(field) for field in ("target", "initial_estimate", "final_estimate")
        ]
        if not all(_finite_number(value) for value in values):
            continue
        target, initial, final = (float(value) for value in values)
        scale = max(abs(target), 1.0)
        initial_past = abs(initial - target) / scale > float(cap)
        final_past = abs(final - target) / scale > float(cap)
        counts["initial_past_cap"] += initial_past
        counts["final_past_cap"] += final_past
        counts["escaped"] += initial_past and not final_past
        counts["frozen"] += initial_past and final_past
        counts["pushed_out"] += final_past and not initial_past
    return counts


def _check_uk_candidate_restated_losses(
    candidate: Mapping, diagnostics: Mapping, failures: list[str]
) -> None:
    """The candidate manifest restates the diagnostics' totals (microcosm#1262).

    While the diagnostics withhold rows, the manifest's solve block counts them
    and copies the published rows' losses and past-cap counts, so it cannot
    carry a total over every row beside them (the fourth review of #1305).
    """

    uk = diagnostics.get("uk_diagnostics")
    block = uk.get("model_figures_withheld") if isinstance(uk, Mapping) else None
    if not isinstance(block, Mapping):
        return
    file = "rowwise_candidate_manifest.json"
    solve = candidate.get("solve")
    if not isinstance(solve, Mapping):
        failures.append(f"{file} has no solve block beside withheld diagnostics.")
        return
    counted = solve.get("model_figures_withheld")
    if not isinstance(counted, Mapping) or counted.get("targets") != block.get(
        "targets"
    ):
        failures.append(
            f"{file} solve does not count the rows its diagnostics withhold."
        )
    for field in ("initial_loss", "final_loss"):
        if solve.get(field) != diagnostics.get(field):
            failures.append(
                f"{file} solve.{field} is not the diagnostics' restated {field}."
            )
    census = diagnostics.get("past_cap_census")
    past_cap = solve.get("past_cap")
    if isinstance(census, Mapping) and isinstance(past_cap, Mapping):
        pairs = {
            "n_targets": "n_targets",
            "past_at_init": "initial_past_cap",
            "past_at_final": "final_past_cap",
            "escaped": "escaped",
            "frozen": "frozen",
            "pushed_out": "pushed_out",
        }
        if any(past_cap.get(own) != census.get(key) for own, key in pairs.items()):
            failures.append(
                f"{file} solve.past_cap is not the diagnostics' restated census."
            )


def _check_local_area_calibration_diagnostics(
    diagnostics: Mapping, failures: list[str]
) -> None:
    if _is_hierarchy_diagnostics_version(diagnostics.get("schema_version")):
        target_surface = diagnostics.get("target_surface")
        n_targets = (
            target_surface.get("n_targets")
            if isinstance(target_surface, Mapping)
            else None
        )
        households = diagnostics.get("n_records")
        n_targets_label = "target_surface.n_targets"
        households_label = "n_records"
    else:
        n_targets = diagnostics.get("n_targets")
        households = diagnostics.get("households")
        n_targets_label = "n_targets"
        households_label = "households"
    targets = diagnostics.get("targets")
    if not isinstance(n_targets, int) or n_targets <= 0:
        failures.append(
            "calibration_diagnostics.json must carry a positive integer "
            f"{n_targets_label!r}."
        )
    if not isinstance(targets, list) or not targets:
        failures.append(
            "calibration_diagnostics.json must carry a non-empty 'targets' list."
        )
        return
    if isinstance(n_targets, int) and len(targets) != n_targets:
        failures.append(
            f"calibration_diagnostics.json 'targets' has {len(targets)} "
            f"rows but 'n_targets' is {n_targets}."
        )
    required_fields = (
        "target",
        "compiled_target",
        "initial_estimate",
        "final_estimate",
    )
    seen_names: set[str] = set()
    withheld_rows = 0
    withheld_names: set[str] = set()
    for index, row in enumerate(targets):
        if not isinstance(row, Mapping):
            failures.append(
                f"calibration_diagnostics.json target row {index} must be an object."
            )
            continue
        name = row.get("name")
        if not isinstance(name, str) or not name:
            failures.append(
                f"calibration_diagnostics.json target row {index} is missing "
                "a non-empty 'name'."
            )
        elif name in seen_names:
            failures.append(
                f"calibration_diagnostics.json target name {name!r} appears "
                "more than once."
            )
        else:
            seen_names.add(name)
        # A UK row resting on one or two source households keeps its place
        # without its model figures (microcosm#1262): its estimates are null,
        # and the payload's withheld block counts it.
        metadata = row.get("metadata")
        withheld = isinstance(metadata, Mapping) and bool(
            metadata.get("model_figures_withheld")
        )
        if withheld:
            withheld_rows += 1
            withheld_names.add(str(name))
            figures = {field: row.get(field) for field in UK_MODEL_FIGURE_FIELDS}
            if any(value is not None for value in figures.values()):
                failures.append(
                    f"calibration_diagnostics.json target row {index} withholds "
                    "its model figures but carries one."
                )
            if set(metadata) & {*UK_MODEL_FIGURE_FIELDS, "estimate"}:
                failures.append(
                    f"calibration_diagnostics.json target row {index} withholds "
                    "its model figures but its metadata carries one."
                )
        for field in required_fields:
            value = row.get(field)
            if field not in row:
                failures.append(
                    f"calibration_diagnostics.json target row {index} is "
                    f"missing {field!r}."
                )
            elif withheld and field in ("initial_estimate", "final_estimate"):
                continue
            elif not isinstance(value, (int, float)) or not math.isfinite(value):
                failures.append(
                    f"calibration_diagnostics.json target row {index} field "
                    f"{field!r} must be a finite number."
                )
    uk = diagnostics.get("uk_diagnostics")
    block = uk.get("model_figures_withheld") if isinstance(uk, Mapping) else None
    declared = block.get("targets") if isinstance(block, Mapping) else 0
    if declared != withheld_rows:
        failures.append(
            "calibration_diagnostics.json uk_diagnostics.model_figures_withheld "
            f"counts {declared!r} withheld rows, but {withheld_rows} rows withhold "
            "their model figures."
        )
    if withheld_rows:
        _check_uk_withheld_totals(diagnostics, withheld_names, failures)
    if not isinstance(households, int) or households <= 0:
        failures.append(
            "calibration_diagnostics.json must carry a positive integer "
            f"{households_label!r}."
        )
    for field in ("final_loss", "fraction_within_10pct"):
        value = diagnostics.get(field)
        if field not in diagnostics:
            failures.append(f"calibration_diagnostics.json is missing {field!r}.")
        elif not isinstance(value, (int, float)) or not math.isfinite(value):
            failures.append(
                f"calibration_diagnostics.json {field!r} must be a finite number."
            )


def release_dataset_role(release_dir: Path | str) -> str:
    """The release's declared dataset role (default: national default).

    Read from ``release_manifest.json``'s ``dataset_role``. An absent field
    or unreadable manifest is the national default — the pre-role-class
    shape — so every historical release keeps its meaning.
    """

    manifest_path = Path(release_dir) / "release_manifest.json"
    if not manifest_path.is_file():
        return NATIONAL_DEFAULT_DATASET_ROLE
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        return NATIONAL_DEFAULT_DATASET_ROLE
    if not isinstance(manifest, Mapping):
        return NATIONAL_DEFAULT_DATASET_ROLE
    role = manifest.get("dataset_role", NATIONAL_DEFAULT_DATASET_ROLE)
    return role if isinstance(role, str) and role else NATIONAL_DEFAULT_DATASET_ROLE


def validate_release_dir(
    release_dir: Path | str,
    *,
    parent_h5: Path | str | None = None,
    artifact_root: Path | str | None = None,
    compatibility_wheels: tuple[Path | str, ...] = (),
    data_checks: bool = True,
) -> list[str]:
    """Check a local release directory against its dataset-role contract.

    The directory name is the build id (``populace-us-2024-<sha>-<date>``)
    and both manifests must agree with the directory about which build this
    is. A release that publishes each build into its own folder
    (:func:`publishes_to_build_folder`) is named by the directory instead,
    and both manifests name it and the build in the build-folder layout.
    Which checks apply is keyed off ``release_manifest.json``'s
    ``dataset_role`` (microcosm#398):

    - ``national_default`` (or absent — every pre-role release): the full
      national contract, unchanged — :data:`REQUIRED_RELEASE_FILES`, the
      US critical-target set, national source-coverage enumeration — and,
      for a US release, the bound stored-input verdict
      (:func:`_check_us_stored_input_evidence`, microcosm#1034).
    - ``non_default_local_area``: the local-area contract — gates object
      with every gate passed, per-target diagnostics shape, provenance-chain
      source coverage, a reviewed-limitations register, an empty
      ``default_datasets`` map, and artifacts pinned to the release id; a US
      release must also carry the package stage's stored-input gate
      (:func:`_check_us_local_area_stored_inputs_gate`) and its SPM
      measurement gate (:func:`_check_us_local_area_spm_measurement_gate`),
      unless it ships ``check_results.json`` and ``verification_report.json``,
      whose build verdict replaces them. The
      national critical-target set deliberately does not apply: the artifact
      is calibrated to a local surface by design.

    ``release_type=source_enrichment`` selects the separately reviewed BuildP
    inheritance contract before role dispatch: exact schema-5 calibration bytes,
    complete H5 preservation, pinned source role evidence, and replayed native
    loader checks. It requires ``parent_h5``, ``artifact_root``, and the tested
    ``compatibility_wheels``. Pending local candidates have a separate validator
    and cannot pass this publication gate. Ordinary calibration stays on schema 6.
    ``release_type=compatibility_recertification`` is refused
    (:data:`~microcosm.data.compatibility_recertification.NO_LONGER_PUBLISHED`):
    Microcosm no longer publishes US compatibility recertifications.

    A build of the US national release ships the shared certification record,
    ``release_certification.json`` (tracker task 7b · 6), or, if it was
    certified before that record existed, a ``certification`` block in both
    manifests. A UK national build's record of either kind gets the UK
    content checks. An annual build carries its base build's record, which
    the national release's contract checked.

    A build whose release manifest lists both ``check_results.json`` and
    ``verification_report.json`` is checked against them
    (:func:`_check_check_results_and_report`, tracker task 2.1 · 6), and its
    certification record without what the new files replace: the UK national
    build then needs none of its three check reports, and a local-area build
    no ``gate_summary.json``. A US national build still needs
    ``us_source_coverage.json``, whose stored verdict is no longer read but
    from which :func:`_check_us_fiscal_source_consistency` recomputes, and,
    with data checks, ``stored_inputs.json``, which
    :func:`_check_us_stored_input_evidence` still reads, verdict included, as
    the task's design keeps it.

    ``data_checks`` false leaves the checks of what the data shows to the
    build, which ran them when it finished and recorded that it did
    (:mod:`microcosm.data.build_checks`): the US critical-target set, the US
    source-coverage diagnostics, the US stored-input check
    (:func:`_check_us_stored_input_evidence`, which also holds the two
    manifests' ``gate_evidence`` and ``stored_inputs`` blocks equal and the
    build manifest's policyengine-us runtime to the built-with engine), and
    a local-area release's check results in ``gate_summary.json``. The
    upload checks run either way: the required files, both manifests and
    the agreement the rest of the contract checks, and each file's SHA-256
    value. A source enrichment and a UK dense release run their own
    contracts in full either way.

    TODO(#578 H5 household-count reconciliation): when the first modern UK
    exact-k release is actually cut, bind these manifest/diagnostic counts to
    the household row count read from its shipped H5. There is deliberately no
    stub H5 check before that release artifact exists.

    Args:
        release_dir: The local ``releases/<build_id>`` directory about to be
            published.

    Returns:
        The contract's warnings, each a sentence naming the file, for the
        caller to print; they never refuse a release. No line returns any
        since María's ruling of 2026-10-26 dropped the dense line's
        disclosure walk (microcosm#1301).

    Raises:
        ReleaseContractError: Naming every violation found — missing files,
            unparseable or unversioned manifests, schema drift, and build-id
            mismatches between the manifests and the directory name.
    """
    release_dir = Path(release_dir)
    release_id = release_dir.name
    failures: list[str] = []

    if not release_dir.is_dir():
        raise ReleaseContractError(release_dir, [f"{release_dir} is not a directory."])
    _refuse_unregistered_uk_local_release(release_dir, release_id)

    # Role dispatch is strict about a PRESENT dataset_role: only an absent
    # field gets the legacy national semantics; an explicit null, boolean,
    # number, empty string, or unknown value is a contract error rather
    # than a silent fallback.
    role: str = NATIONAL_DEFAULT_DATASET_ROLE
    manifest_probe_path = release_dir / "release_manifest.json"
    manifest_probe: object = None
    annual_extension = None
    if manifest_probe_path.is_file():
        try:
            manifest_probe = json.loads(manifest_probe_path.read_text())
        except (OSError, ValueError):
            manifest_probe = None
        _refuse_misplaced_annual_years(release_dir, manifest_probe)
        _refuse_a_receipt_donor_that_is_not_an_enrichment(release_dir, manifest_probe)
        if isinstance(manifest_probe, Mapping) and "release_type" in manifest_probe:
            from microcosm.data.source_enrichment import (
                SOURCE_ENRICHMENT_RELEASE_TYPE,
                validate_source_enrichment_candidate,
            )

            if manifest_probe["release_type"] == SOURCE_ENRICHMENT_RELEASE_TYPE:
                validate_source_enrichment_candidate(
                    release_dir,
                    parent_h5=parent_h5,
                    artifact_root=artifact_root,
                    require_compatibility=True,
                    compatibility_wheels=compatibility_wheels,
                )
                _check_source_enrichment_check_results(
                    release_dir, release_id, manifest_probe
                )
                return []
            from microcosm.data.compatibility_recertification import (
                NO_LONGER_PUBLISHED,
                RECERTIFICATION_RELEASE_TYPE,
            )

            if manifest_probe["release_type"] == RECERTIFICATION_RELEASE_TYPE:
                raise ReleaseContractError(release_dir, [NO_LONGER_PUBLISHED])
            if manifest_probe["release_type"] != "calibration":
                raise ReleaseContractError(
                    release_dir,
                    [
                        "release_manifest.json declares unknown release_type "
                        f"{manifest_probe['release_type']!r}."
                    ],
                )
        if isinstance(manifest_probe, Mapping):
            from microcosm.data.annual_projections import (
                validate_annual_projection_extension,
            )

            try:
                annual_extension = validate_annual_projection_extension(
                    release_dir, manifest_probe, artifact_root=artifact_root
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise ReleaseContractError(
                    release_dir, [f"annual projection extension: {exc}"]
                ) from exc
        if isinstance(manifest_probe, Mapping) and "dataset_role" in manifest_probe:
            declared_role = manifest_probe["dataset_role"]
            if declared_role not in (
                NATIONAL_DEFAULT_DATASET_ROLE,
                NON_DEFAULT_LOCAL_AREA_DATASET_ROLE,
            ):
                raise ReleaseContractError(
                    release_dir,
                    [
                        "release_manifest.json declares unknown dataset_role "
                        f"{declared_role!r}; known roles are "
                        f"{NATIONAL_DEFAULT_DATASET_ROLE!r} and "
                        f"{NON_DEFAULT_LOCAL_AREA_DATASET_ROLE!r}."
                    ],
                )
            role = declared_role
    if role == NON_DEFAULT_LOCAL_AREA_DATASET_ROLE:
        if release_id == _UK_DENSE_RELEASE_ID:
            return _validate_uk_dense_release_dir(release_dir, release_id)
        _validate_local_area_release_dir(
            release_dir, release_id, data_checks=data_checks
        )
        return []

    build_manifest: Mapping | None = None
    release_manifest: Mapping | None = None
    calibration_diagnostics: Mapping | None = None
    calibration_diagnostics_sha256: str | None = None
    source_coverage_diagnostics: Mapping | None = None

    for filename in required_release_files(release_id):
        if (
            filename == "calibration_diagnostics.json"
            and not _calibration_diagnostics_required(manifest_probe)
        ):
            continue
        if not (release_dir / filename).is_file():
            failures.append(f"required file {filename!r} is missing.")

    build_manifest_path = release_dir / "build_manifest.json"
    if build_manifest_path.is_file():
        manifest = _load_json(build_manifest_path, failures)
        if manifest is not None:
            build_manifest = manifest
            _check_build_manifest(manifest, release_id, failures)

    release_manifest_path = release_dir / "release_manifest.json"
    if release_manifest_path.is_file():
        manifest = _load_json(release_manifest_path, failures)
        if manifest is not None:
            release_manifest = manifest
            _check_release_manifest(
                manifest,
                release_id,
                failures,
                annual_revision=annual_extension.revision if annual_extension else None,
            )

    # check_results.json and verification_report.json, listed together,
    # replace the older check reports (tracker task 2.1 · 6).
    new_check_files = _ships_check_results_and_report(release_manifest, failures)

    calibration_diagnostics_path = release_dir / "calibration_diagnostics.json"
    if calibration_diagnostics_path.is_file():
        if not _calibration_diagnostics_required(release_manifest):
            failures.append(
                "calibration_diagnostics.json exists even though the release "
                "manifest records failed generation."
            )
        calibration_diagnostics_sha256 = _sha256(calibration_diagnostics_path)
        diagnostics = _load_json(calibration_diagnostics_path, failures)
        if diagnostics is not None:
            calibration_diagnostics = diagnostics
            _check_calibration_diagnostics(
                diagnostics,
                failures,
                grandfathered_uk_june=release_id == _UK_JUNE_RELEASE_ID,
            )
            if (
                _is_uk_exact_k_release_id(release_id)
                or release_id == _UK_NATIONAL_RELEASE_ID
            ) and not _is_hierarchy_diagnostics_version(
                diagnostics.get("schema_version")
            ):
                _check_legacy_uk_calibration_diagnostics(diagnostics, failures)
            if _is_uk_exact_k_release_id(release_id):
                _check_uk_exact_k_diagnostics_identity(
                    diagnostics, release_id, failures
                )
            if data_checks and is_us_release(release_id):
                _check_us_critical_target_fit(diagnostics, failures)

    terminal_gate_path = release_dir / _UK_TERMINAL_GATE_REPORT_FILE
    if _is_uk_exact_k_release_id(release_id) and terminal_gate_path.is_file():
        terminal_gate_sha256 = _sha256(terminal_gate_path)
        _check_uk_terminal_gate_links(
            build_manifest=build_manifest,
            release_manifest=release_manifest,
            report_sha256=terminal_gate_sha256,
            failures=failures,
        )
        terminal_gate_report = _load_json(terminal_gate_path, failures)
        if terminal_gate_report is not None:
            # Only the shared gate battery's current schema is a UK terminal report;
            # the legacy aggregator's schema 3 has no path (nothing published
            # carries it).
            report_schema = terminal_gate_report.get("schema_version")
            if type(report_schema) is not int:
                # A float 4.0 or string "4" must not route as a vintage.
                report_schema = None
            if report_schema == _UK_GATE_BATTERY_SCHEMA_VERSION:
                _check_uk_gate_battery_report(
                    terminal_gate_report,
                    release_id=release_id,
                    calibration_diagnostics_sha256=calibration_diagnostics_sha256,
                    build_manifest=build_manifest,
                    calibration_diagnostics=calibration_diagnostics,
                    failures=failures,
                )
            else:
                failures.append(
                    f"{_UK_TERMINAL_GATE_REPORT_FILE} schema_version must be "
                    f"{_UK_GATE_BATTERY_SCHEMA_VERSION} (gate battery), "
                    f"got {report_schema!r}."
                )

    certification_path = release_dir / _UK_RELEASE_CERTIFICATION_FILE
    # A release that ships any national-line part must ship the composed
    # verdict: the shippability claim lives only in the certification, so a
    # directory carrying a release-cut report, or a calibration-seam-scoped
    # terminal report, without release_certification.json is refused rather
    # than validating clean by omission. (The id-keyed required-files rule
    # lands with the national publication integration, once the canonical
    # national release-id form exists.)
    national_line_parts = []
    if (release_dir / _UK_RELEASE_CUT_GATE_REPORT_FILE).is_file():
        national_line_parts.append(_UK_RELEASE_CUT_GATE_REPORT_FILE)
    seam_terminal_path = release_dir / _UK_TERMINAL_GATE_REPORT_FILE
    if seam_terminal_path.is_file():
        try:
            probe = json.loads(seam_terminal_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            probe = None
        if isinstance(probe, Mapping) and probe.get("posture") == "calibration_seam":
            national_line_parts.append(
                f"{_UK_TERMINAL_GATE_REPORT_FILE} (posture calibration_seam)"
            )
    if national_line_parts and not certification_path.is_file():
        failures.append(
            f"{_UK_RELEASE_CERTIFICATION_FILE} is missing while national-line "
            f"gate artifacts are present ({', '.join(national_line_parts)}); "
            "a candidate's shippability verdict comes only from the "
            "certification, so its omission cannot validate clean."
        )
    if certification_path.is_file():
        certification = _load_json(certification_path, failures)
        if certification is None:
            pass  # _load_json recorded why.
        elif certification.get("kind") != RELEASE_CERTIFICATION_KIND:
            _check_old_format_uk_release_certification(
                certification,
                release_id=release_id,
                release_dir=release_dir,
                release_manifest=release_manifest,
                calibration_diagnostics_sha256=calibration_diagnostics_sha256,
                failures=failures,
            )
        elif release_id not in US_ANNUAL_BASE_RELEASES:
            # An annual build carries its base build's record byte for byte;
            # it certifies the base build, and the national release's
            # contract checked it when the base was uploaded.
            _check_release_certification(
                certification,
                release_id=release_id,
                release_dir=release_dir,
                build_manifest=build_manifest,
                release_manifest=release_manifest,
                calibration_diagnostics_sha256=calibration_diagnostics_sha256,
                evidence_release=False,
                failures=failures,
                new_check_files=new_check_files,
            )
    elif release_id == US_NATIONAL_RELEASE_ID:
        _check_old_format_us_certification(
            build_manifest, release_manifest, release_id=release_id, failures=failures
        )

    if new_check_files:
        _check_check_results_and_report(
            release_dir,
            release_id=release_id,
            build_manifest=build_manifest,
            release_manifest=release_manifest,
            failures=failures,
            commit_checked=True,
        )

    if publishes_to_build_folder(release_id):
        _check_build_folder_builds_agree(build_manifest, release_manifest, failures)
    _check_cross_manifest_consistency(
        build_manifest,
        release_manifest,
        calibration_diagnostics,
        failures,
    )
    _check_local_artifact_hashes(release_dir, release_manifest, failures)
    if data_checks and is_us_release(release_id):
        _check_us_stored_input_evidence(
            release_dir,
            build_manifest=build_manifest,
            release_manifest=release_manifest,
            failures=failures,
            evidence_tier=False,
        )

    source_coverage_path = release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE
    if data_checks and is_us_release(release_id) and source_coverage_path.is_file():
        diagnostics = _load_json(source_coverage_path, failures)
        if diagnostics is not None:
            source_coverage_diagnostics = diagnostics
            # The report's build verdict covers the stored verdict.
            _check_source_coverage_diagnostics(
                diagnostics, failures, require_gate_passed=not new_check_files
            )

    _check_us_fiscal_source_consistency(
        calibration_diagnostics, source_coverage_diagnostics, failures
    )

    if failures:
        raise ReleaseContractError(release_dir, failures)
    return []


#: Owner refs in ``known_failures`` must point at a tracked issue — a
#: ``#NNN`` shorthand (optionally repo-qualified) or a GitHub issue/PR URL.
#: A name or a prose excuse is not an owner: the evidence tier ships a
#: failure only when somewhere is accountable for fixing it.
_ISSUE_REF_RE = re.compile(r"#\d+|github\.com/\S+/(?:issues|pull)/\d+")


#: First quoted token in a contract-recomputed critical-fit failure — the
#: fallback binding token when the failure names no diagnostics target.
_QUOTED_TOKEN_RE = re.compile(r"'([^']+)'")


def _token_appears_delimited(token: str, text: str) -> bool:
    """True if ``token`` appears in ``text`` as a whole name, not merely as a
    substring of a longer one (``ctc_amount@2024`` must not be satisfied by
    an entry about ``actc_amount@2024``)."""
    return (
        re.search(
            rf"(?<![A-Za-z0-9_.]){re.escape(token)}(?![A-Za-z0-9_])",
            text,
        )
        is not None
    )


def _recorded_failure_subset_binding(
    recorded: object,
    *,
    recorded_texts: list[str],
    source: str,
    failures: list[str],
    verbatim: bool,
) -> None:
    """Require every recorded failure string to ride into ``known_failures``.

    ``verbatim`` demands exact-string membership; otherwise substring
    containment suffices (the builder records some families with a
    gate-family prefix around the raw string). Fail-closed on shape: a
    record that is not a list of strings is itself a violation — absence
    must never silently disable the binding.
    """
    if not isinstance(recorded, list) or any(
        not isinstance(failure, str) for failure in recorded
    ):
        failures.append(
            f"{source} must be a list of strings for an evidence release; "
            "the known_failures binding cannot be verified otherwise."
        )
        return
    combined = "\n".join(recorded_texts)
    if verbatim:
        missing = [failure for failure in recorded if failure not in recorded_texts]
        requirement = "verbatim"
    else:
        missing = [failure for failure in recorded if failure not in combined]
        requirement = "within an entry"
    if missing:
        failures.append(
            f"release_manifest.json known_failures must carry every {source} "
            f"entry {requirement}; missing {_sample_values(missing)}."
        )


def _check_evidence_known_failures_binding(
    *,
    release_manifest: Mapping | None,
    build_manifest: Mapping | None,
    calibration_diagnostics: Mapping | None,
    source_coverage_diagnostics: Mapping | None,
    recomputed_critical_failures: list[str],
    failures: list[str],
) -> None:
    """Bind ``known_failures`` to what the artifact itself records.

    The evidence tier's honesty cannot rest on trusting the manifest author:
    everything a local validator can recompute or read back must be
    acknowledged, and every locally checkable record is REQUIRED to be
    present and well-shaped (fail-closed — deleting a record must never
    disable its binding). A hand-edited manifest that softens or drops a
    recorded failure fails here:

    - ``build_manifest.json`` ``gates.calibration.failures`` — verbatim
      membership in ``known_failures``;
    - ``calibration_diagnostics.json`` ``build.release_gates.failures``
      (the run's merged terminal record) — verbatim membership;
    - ``us_source_coverage.json`` ``gate.failures`` — containment (the
      builder records these with a gate-family prefix);
    - every critical-target breach recomputed from the diagnostics (the
      same check the certified contract enforces as a hard refusal) —
      acknowledged by delimited name in the record.

    The converse direction is deliberately open: ``known_failures`` may
    carry entries beyond what is locally recomputable, so the tier can
    over-disclose but never under-disclose. The binding guarantees each
    recorded failure is NAMED with an owner — prose sentiment around it is
    for the human review the #490 register pattern already requires.
    """
    if release_manifest is None:
        return
    known_failures = release_manifest.get("known_failures")
    if not isinstance(known_failures, list):
        return  # the shape failure is already recorded
    recorded_texts = [
        entry.get("failure")
        for entry in known_failures
        if isinstance(entry, Mapping) and isinstance(entry.get("failure"), str)
    ]
    combined = "\n".join(recorded_texts)
    if build_manifest is not None:
        gates = build_manifest.get("gates")
        calibration = gates.get("calibration") if isinstance(gates, Mapping) else None
        _recorded_failure_subset_binding(
            calibration.get("failures") if isinstance(calibration, Mapping) else None,
            recorded_texts=recorded_texts,
            source="build_manifest.json gates.calibration.failures",
            failures=failures,
            verbatim=True,
        )
    if calibration_diagnostics is not None:
        build = calibration_diagnostics.get("build")
        release_gates = (
            build.get("release_gates") if isinstance(build, Mapping) else None
        )
        _recorded_failure_subset_binding(
            (
                release_gates.get("failures")
                if isinstance(release_gates, Mapping)
                else None
            ),
            recorded_texts=recorded_texts,
            source="calibration_diagnostics.json build.release_gates.failures",
            failures=failures,
            verbatim=True,
        )
    if source_coverage_diagnostics is not None:
        gate = source_coverage_diagnostics.get("gate")
        _recorded_failure_subset_binding(
            gate.get("failures") if isinstance(gate, Mapping) else None,
            recorded_texts=recorded_texts,
            source=f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} gate.failures",
            failures=failures,
            verbatim=False,
        )
    diagnostic_target_names = _diagnostic_target_names(calibration_diagnostics)
    for recomputed in recomputed_critical_failures:
        tokens = [
            name
            for name in diagnostic_target_names
            if _token_appears_delimited(name, recomputed)
        ]
        if not tokens:
            match = _QUOTED_TOKEN_RE.search(recomputed)
            tokens = [match.group(1)] if match else []
        unacknowledged = [
            token for token in tokens if not _token_appears_delimited(token, combined)
        ]
        if not tokens or unacknowledged:
            failures.append(
                "release_manifest.json known_failures must acknowledge the "
                "critical-target breach naming "
                f"{unacknowledged or [recomputed]}; the evidence tier "
                "records failures, it never hides them."
            )


def _diagnostic_target_names(calibration_diagnostics: Mapping | None) -> list[str]:
    if calibration_diagnostics is None:
        return []
    targets = calibration_diagnostics.get("targets")
    if not isinstance(targets, list):
        return []
    return [
        str(target["name"])
        for target in targets
        if isinstance(target, Mapping) and target.get("name")
    ]


def _check_evidence_release_manifest(manifest: Mapping, failures: list[str]) -> None:
    """Evidence-only manifest requirements: the tier marker and the honest
    non-empty ``known_failures`` record."""
    if manifest.get("tier") != "evidence":
        failures.append(
            "release_manifest.json 'tier' must be 'evidence' for an "
            "evidence-tier release."
        )
    known_failures = manifest.get("known_failures")
    if not isinstance(known_failures, list) or not known_failures:
        failures.append(
            "release_manifest.json must declare a non-empty 'known_failures' "
            "list; the evidence tier exists to carry recorded gate failures "
            "honestly, never to hide them (an all-green artifact belongs on "
            "the certified path)."
        )
        return
    for index, entry in enumerate(known_failures):
        owner_prefix = f"release_manifest.json known_failures[{index}]"
        if not isinstance(entry, Mapping):
            failures.append(
                f"{owner_prefix} must be an object with 'failure' and 'owner'."
            )
            continue
        failure_text = entry.get("failure")
        if not isinstance(failure_text, str) or not failure_text.strip():
            failures.append(
                f"{owner_prefix}.failure must be the recorded gate-failure "
                "string, verbatim and non-empty."
            )
        owner = entry.get("owner")
        if not isinstance(owner, str) or not _ISSUE_REF_RE.search(owner):
            failures.append(
                f"{owner_prefix}.owner must carry an issue reference "
                "(e.g. 'PolicyEngine/microcosm#487' or an issue URL)."
            )


def validate_evidence_release_dir(
    release_dir: Path | str, *, data_checks: bool = True
) -> None:
    """Check a local EVIDENCE-tier release directory against its contract.

    The sibling of :func:`validate_release_dir` for the best-available
    artifact when terminal gates failed (microcosm#506): the same required
    files and the same shape, provenance, and cross-manifest checks, with the
    gate *verdict* requirements replaced by a recording requirement — the
    release manifest must carry a non-empty ``known_failures`` block naming
    every recorded gate failure verbatim, each with an owner issue.

    This is a different output contract, not a bypass of the certified one:

    - the release manifest must declare
      :data:`EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION` and ``tier:
      "evidence"``, which the certified contract structurally rejects;
    - the build ID must carry the :data:`EVIDENCE_RELEASE_ID_SEGMENT`, so
      the tier is visible in every build folder's path and in every tag;
    - critical-target fit and gate-passed requirements are not enforced —
      their failures are exactly what ``known_failures`` records — but
      everything that makes the artifact *auditable* (required files, build
      provenance with a clean git commit, artifact hashes, cross-manifest
      agreement) is enforced unchanged.

    ``data_checks`` false leaves to the build, which ran them when it
    finished (:mod:`microcosm.data.build_checks`), the critical-target fit
    recomputed for the ``known_failures`` binding, the stored-input check
    (with the manifests' agreement on the blocks it reads) and the
    source-coverage diagnostics. ``known_failures`` must still carry
    every failure the build manifest and the calibration diagnostics record.

    Scope (microcosm#506, "dense first"): the tier exists for the US
    national artifact. Non-default local-area releases and UK exact-k
    releases are refused outright — each has its own certification lane
    (microcosm#398, microcosm#611) and no evidence-tier semantics have been
    adjudicated for them.

    Two layouts (microcosm#1570). A build that keeps only its tag is checked
    in a directory named after its build ID. After the US switch an evidence
    build is published into its own folder of the evidence release,
    :data:`US_EVIDENCE_RELEASE_ID`, so its directory is named after that
    release, both manifests name the release and the build in the
    build-folder layout, and the segment and the US scope apply to the build
    ID the manifests carry as ``build``. An evidence build in any other
    release (the national release is the repository's default) is refused.
    The evidence release's current build in ``releases.json`` takes the
    place of the tagged layout's ``latest-evidence.json`` pointer file.

    A build of the evidence release ships the shared certification record at
    the evidence tier (tracker task 7b · 6), or, if it was certified before
    that record existed, a ``certification`` block in both manifests.

    Args:
        release_dir: The local ``releases/microcosm-us-2024-evidence``
            directory about to be published at the evidence tier, or the
            ``releases/<build_id>`` directory of a build that keeps its tag.

    Raises:
        ReleaseContractError: Naming every violation found.
    """
    release_dir = Path(release_dir)
    release_id = release_dir.name
    failures: list[str] = []

    if not release_dir.is_dir():
        raise ReleaseContractError(release_dir, [f"{release_dir} is not a directory."])
    _refuse_unregistered_uk_local_release(release_dir, release_id)

    build_folder = publishes_to_build_folder(release_id)

    if _is_uk_exact_k_release_id(release_id):
        raise ReleaseContractError(
            release_dir,
            [
                "UK exact-k releases have no evidence-tier contract; the "
                "gate-battery lane (microcosm#611) owns their verdicts and "
                "microcosm#506 scoped the evidence tier to the US national "
                "artifact."
            ],
        )

    manifest_probe_path = release_dir / "release_manifest.json"
    manifest_probe: object = None
    if manifest_probe_path.is_file():
        try:
            manifest_probe = json.loads(manifest_probe_path.read_text())
        except (OSError, ValueError):
            manifest_probe = None
        _refuse_misplaced_annual_years(release_dir, manifest_probe)
        if (
            isinstance(manifest_probe, Mapping)
            and manifest_probe.get("release_type", "calibration") != "calibration"
        ):
            raise ReleaseContractError(
                release_dir,
                ["evidence tier does not accept source-enrichment releases"],
            )
        if isinstance(manifest_probe, Mapping) and "dataset_role" in manifest_probe:
            declared_role = manifest_probe["dataset_role"]
            if declared_role != NATIONAL_DEFAULT_DATASET_ROLE:
                raise ReleaseContractError(
                    release_dir,
                    [
                        "the evidence tier supports only "
                        f"{NATIONAL_DEFAULT_DATASET_ROLE!r} releases "
                        f"(microcosm#506); dataset_role {declared_role!r} "
                        "has its own contract and no evidence-tier "
                        "semantics."
                    ],
                )

    # The tier and the scope are the build's. A tagged directory is named
    # after its build; a build-folder directory is named after its release,
    # and the build ID is the release manifest's 'build' (empty when it names
    # none, which the identity check below records as well).
    if build_folder:
        named_build = (
            manifest_probe.get("build") if isinstance(manifest_probe, Mapping) else None
        )
        build_id = named_build if isinstance(named_build, str) else ""
        if release_id != US_EVIDENCE_RELEASE_ID:
            failures.append(
                "an evidence-tier build is published into the evidence release "
                f"{US_EVIDENCE_RELEASE_ID!r}, never into release {release_id!r} "
                "(microcosm#1570)."
            )
    else:
        build_id = release_id
    us_build = is_us_release(build_id)
    # The US checks run when the build or its release is a US one, so a
    # build-folder directory whose build ID is out of scope still gets the
    # full list of what else is wrong.
    us_checks = us_build or is_us_release(release_id)

    if EVIDENCE_RELEASE_ID_SEGMENT not in build_id:
        failures.append(
            "evidence build IDs must carry the "
            f"{EVIDENCE_RELEASE_ID_SEGMENT!r} segment; {build_id!r} does not "
            "name its tier."
        )

    if not us_build:
        # Without the US prefix every country-specific requirement above the
        # generic three files silently deactivates — an out-of-scope id must
        # not buy a weaker contract.
        failures.append(
            "the evidence tier is scoped to US national builds "
            f"(microcosm#506); build {build_id!r} is out of scope."
        )

    build_manifest: Mapping | None = None
    release_manifest: Mapping | None = None
    calibration_diagnostics: Mapping | None = None
    source_coverage_diagnostics: Mapping | None = None

    for filename in required_release_files(release_id):
        if (
            filename == "calibration_diagnostics.json"
            and not _calibration_diagnostics_required(manifest_probe)
        ):
            continue
        if not (release_dir / filename).is_file():
            failures.append(f"required file {filename!r} is missing.")

    build_manifest_path = release_dir / "build_manifest.json"
    if build_manifest_path.is_file():
        manifest = _load_json(build_manifest_path, failures)
        if manifest is not None:
            build_manifest = manifest
            _check_build_manifest(manifest, release_id, failures)

    release_manifest_path = release_dir / "release_manifest.json"
    if release_manifest_path.is_file():
        manifest = _load_json(release_manifest_path, failures)
        if manifest is not None:
            release_manifest = manifest
            _check_release_manifest(
                manifest,
                release_id,
                failures,
                expected_schema_version=EVIDENCE_RELEASE_MANIFEST_SCHEMA_VERSION,
            )
            _check_evidence_release_manifest(manifest, failures)

    certification_path = release_dir / RELEASE_CERTIFICATION_FILENAME
    if certification_path.is_file():
        certification = _load_json(certification_path, failures)
        if certification is None:
            pass  # _load_json recorded why.
        elif certification.get("kind") != RELEASE_CERTIFICATION_KIND:
            failures.append(
                f"{RELEASE_CERTIFICATION_FILENAME} kind must be "
                f"{RELEASE_CERTIFICATION_KIND!r} in an evidence-tier release, "
                f"got {certification.get('kind')!r}."
            )
        else:
            _check_release_certification(
                certification,
                release_id=release_id,
                release_dir=release_dir,
                build_manifest=build_manifest,
                release_manifest=release_manifest,
                calibration_diagnostics_sha256=None,
                evidence_release=True,
                failures=failures,
            )
    elif build_folder and release_id == US_EVIDENCE_RELEASE_ID:
        _check_old_format_us_certification(
            build_manifest, release_manifest, release_id=release_id, failures=failures
        )

    recomputed_critical_failures: list[str] = []
    calibration_diagnostics_path = release_dir / "calibration_diagnostics.json"
    if calibration_diagnostics_path.is_file():
        if not _calibration_diagnostics_required(release_manifest):
            failures.append(
                "calibration_diagnostics.json exists even though the release "
                "manifest records failed generation."
            )
        diagnostics = _load_json(calibration_diagnostics_path, failures)
        if diagnostics is not None:
            calibration_diagnostics = diagnostics
            _check_calibration_diagnostics(
                diagnostics,
                failures,
            )
            # Critical-fit breaches are permitted at the evidence tier — but
            # never silently. Recompute the certified verdicts into a scratch
            # list and require each breach to be acknowledged in
            # known_failures (binding check below).
            if data_checks and us_checks:
                _check_us_critical_target_fit(diagnostics, recomputed_critical_failures)

    if build_folder:
        _check_build_folder_builds_agree(build_manifest, release_manifest, failures)
    _check_cross_manifest_consistency(
        build_manifest,
        release_manifest,
        calibration_diagnostics,
        failures,
    )
    _check_local_artifact_hashes(release_dir, release_manifest, failures)
    if data_checks and us_checks:
        _check_us_stored_input_evidence(
            release_dir,
            build_manifest=build_manifest,
            release_manifest=release_manifest,
            failures=failures,
            evidence_tier=True,
        )

    source_coverage_path = release_dir / US_SOURCE_COVERAGE_DIAGNOSTICS_FILE
    if data_checks and us_checks and source_coverage_path.is_file():
        diagnostics = _load_json(source_coverage_path, failures)
        if diagnostics is not None:
            source_coverage_diagnostics = diagnostics
            _check_source_coverage_diagnostics(
                diagnostics,
                failures,
                require_gate_passed=False,
            )

    _check_evidence_known_failures_binding(
        release_manifest=release_manifest,
        build_manifest=build_manifest,
        calibration_diagnostics=calibration_diagnostics,
        source_coverage_diagnostics=source_coverage_diagnostics,
        recomputed_critical_failures=recomputed_critical_failures,
        failures=failures,
    )

    _check_us_fiscal_source_consistency(
        calibration_diagnostics, source_coverage_diagnostics, failures
    )

    if failures:
        raise ReleaseContractError(release_dir, failures)


def _check_us_fiscal_source_consistency(
    calibration_diagnostics: Mapping | None,
    source_coverage_diagnostics: Mapping | None,
    failures: list[str],
) -> None:
    if calibration_diagnostics is None or source_coverage_diagnostics is None:
        return
    targets = calibration_diagnostics.get("targets")
    fiscal_sources = source_coverage_diagnostics.get("fiscal_target_sources")
    if not isinstance(targets, list) or not isinstance(fiscal_sources, Mapping):
        return
    calibrated_family_counts: dict[str, int] = {}
    for family in (
        registry.get("family")
        for target in targets
        if isinstance(target, Mapping)
        for registry in (target.get("registry"),)
        if isinstance(registry, Mapping) and registry.get("family")
    ):
        calibrated_family_counts[str(family)] = (
            calibrated_family_counts.get(str(family), 0) + 1
        )
    calibrated_families = set(calibrated_family_counts)
    missing = sorted(
        str(family) for family in calibrated_families - fiscal_sources.keys()
    )
    if missing:
        failures.append(
            f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} fiscal_target_sources must "
            f"cover every calibrated target family; missing {missing}."
        )
    unexpected = sorted(
        str(family) for family in fiscal_sources.keys() - calibrated_families
    )
    if unexpected:
        failures.append(
            f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} fiscal_target_sources must "
            f"only describe calibrated target families; unexpected {unexpected}."
        )
    for family, expected_count in sorted(calibrated_family_counts.items()):
        source = fiscal_sources.get(family)
        if not isinstance(source, Mapping):
            continue
        target_count = source.get("target_count")
        if target_count != expected_count:
            failures.append(
                f"{US_SOURCE_COVERAGE_DIAGNOSTICS_FILE} "
                f"fiscal_target_sources[{family!r}].target_count is "
                f"{target_count!r} but calibration_diagnostics.json has "
                f"{expected_count} calibrated target(s) for that family."
            )


def _check_cross_manifest_consistency(
    build_manifest: Mapping | None,
    release_manifest: Mapping | None,
    calibration_diagnostics: Mapping | None,
    failures: list[str],
) -> None:
    """Fields duplicated across files must agree exactly."""
    if build_manifest is not None and calibration_diagnostics is not None:
        calibration = build_manifest.get("calibration")
        build_surface = (
            calibration.get("target_surface")
            if isinstance(calibration, Mapping)
            else None
        )
        diagnostics_surface = calibration_diagnostics.get("target_surface")
        if isinstance(build_surface, Mapping) and isinstance(
            diagnostics_surface, Mapping
        ):
            for field in ("sha256", "n_targets"):
                if build_surface.get(field) != diagnostics_surface.get(field):
                    failures.append(
                        "build_manifest.json calibration.target_surface."
                        f"{field} must match calibration_diagnostics.json "
                        f"target_surface.{field}."
                    )
        build_registry = (
            calibration.get("target_registry")
            if isinstance(calibration, Mapping)
            else None
        )
        diagnostics_registry = calibration_diagnostics.get("target_registry")
        if isinstance(build_registry, Mapping) and isinstance(
            diagnostics_registry, Mapping
        ):
            for field in ("version", "n_specs"):
                if build_registry.get(field) != diagnostics_registry.get(field):
                    failures.append(
                        "build_manifest.json calibration.target_registry."
                        f"{field} must match calibration_diagnostics.json "
                        f"target_registry.{field}."
                    )

    if build_manifest is not None and release_manifest is not None:
        dataset = build_manifest.get("dataset")
        if isinstance(dataset, Mapping):
            _check_root_artifact_matches_build_manifest(
                release_manifest,
                path=dataset.get("filename"),
                sha256=dataset.get("sha256"),
                description="dataset",
                failures=failures,
            )
            _check_default_dataset_matches_build_manifest(
                release_manifest,
                path=dataset.get("filename"),
                sha256=dataset.get("sha256"),
                failures=failures,
            )
        calibration = build_manifest.get("calibration")
        if isinstance(calibration, Mapping):
            _check_root_artifact_matches_build_manifest(
                release_manifest,
                path=calibration.get("filename"),
                sha256=calibration.get("sha256"),
                description="calibration",
                failures=failures,
            )

    if release_manifest is not None and calibration_diagnostics is not None:
        artifacts = release_manifest.get("artifacts")
        if isinstance(artifacts, Mapping):
            diagnostics_artifact = artifacts.get("calibration_diagnostics")
            if isinstance(
                diagnostics_artifact, Mapping
            ) and not diagnostics_artifact.get("sha256"):
                failures.append(
                    "release_manifest.json artifact 'calibration_diagnostics' "
                    "must record the diagnostics sha256."
                )


def _check_default_dataset_matches_build_manifest(
    release_manifest: Mapping,
    *,
    path: object,
    sha256: object,
    failures: list[str],
) -> None:
    default_datasets = release_manifest.get("default_datasets")
    artifacts = release_manifest.get("artifacts")
    if not isinstance(default_datasets, Mapping) or not isinstance(artifacts, Mapping):
        return
    default_key = default_datasets.get("national")
    if not isinstance(default_key, str):
        return
    default_artifact = artifacts.get(default_key)
    if not isinstance(default_artifact, Mapping):
        return
    if default_artifact.get("path") != path:
        failures.append(
            "release_manifest.json 'default_datasets.national' must point to "
            "the dataset root artifact declared by build_manifest.json."
        )
    if default_artifact.get("sha256") != sha256:
        failures.append(
            "release_manifest.json default dataset artifact must have sha256 "
            "matching build_manifest.json."
        )


def _check_root_artifact_matches_build_manifest(
    release_manifest: Mapping,
    *,
    path: object,
    sha256: object,
    description: str,
    failures: list[str],
) -> None:
    if not isinstance(path, str) or not path:
        return
    artifact = _artifact_by_path(release_manifest, path)
    if artifact is None:
        failures.append(
            f"release_manifest.json artifacts must include the {description} "
            f"root artifact {path!r} declared by build_manifest.json."
        )
        return
    if artifact.get("sha256") != sha256:
        failures.append(
            f"release_manifest.json artifact for {description} root artifact "
            f"{path!r} must have sha256 matching build_manifest.json."
        )


def _check_uk_measure_exclusions(
    exclusions: object, failures: list[str], *, today: date | None = None
) -> None:
    """Validate time-limited measure approvals using the current validation date.

    The optional clock is for tests. Production assembly and upload
    validation call this without a date and never trust a saved assembly date.
    This does not govern separate support or binding adjudication registers.
    """
    today = date.today() if today is None else today
    if not isinstance(exclusions, Mapping) or not exclusions:
        failures.append("measure_exclusions must carry time-limited approval records.")
        return
    for name, record in exclusions.items():
        label = f"measure exclusion {name!r}"
        if not isinstance(record, Mapping):
            failures.append(f"{label} must be an approval record.")
            continue
        for field in ("reason", "tracking", "approved_by", "adjudication"):
            if not isinstance(record.get(field), str) or not record[field].strip():
                failures.append(f"{label} requires {field} provenance.")
        dates = {}
        for field in ("approved_on", "expires_on"):
            value = record.get(field)
            try:
                if (
                    not isinstance(value, str)
                    or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None
                ):
                    raise ValueError
                dates[field] = date.fromisoformat(value)
            except ValueError:
                failures.append(f"{label} requires valid ISO {field}, got {value!r}.")
        if len(dates) == 2:
            if dates["approved_on"] > dates["expires_on"]:
                failures.append(f"{label} approved_on is after expires_on.")
            if today < dates["approved_on"]:
                failures.append(f"{label} approved_on is in the future.")
            if today > dates["expires_on"]:
                failures.append(f"{label} expired {record['expires_on']}.")


# Mirrors the existing local target-fit/per-family limits, lockstep-tested.
_UK_DENSE_SURFACE_LIMITS = {
    "max_abs_relative_error": 0.25,
    "within": 0.1,
    "min_family_share": 0.5,
    "hard_within": 0.25,
    "min_hard_family_share": 0.5,
    "min_family_size": 5,
}
_UK_DENSE_SURFACE_INVENTORIES = {
    "national": {
        "rows": 637,
        "sha256": "2ac67154d96a45900ba96f1fdf934d144560557d4afe692f2c71151792e0dffb",
    },
    "local": {
        "rows": 23545,
        "sha256": "0663375b80dbed14d1a6d2d6015bcdd5cc45c5e8af4dbe62dd2f393b2811578a",
    },
}
_UK_DENSE_SURFACE_FILE = "incumbent_surface_evaluation.json"


def _uk_incumbent_row_identity(row: Mapping, grain: str) -> dict:
    fields = (
        ("incumbent_name", "incumbent_target", "family")
        if grain == "national"
        else (
            "incumbent_name",
            "incumbent_target",
            "area_type",
            "geography_id",
            "incumbent_metric",
        )
    )
    return {field: row.get(field) for field in fields}


def _uk_incumbent_surface_inventory_failures(payload: Mapping) -> list[str]:
    """The structural checks on an incumbent-surface evaluation's rows.

    Each grain must be a complete nonempty row list matching the pinned
    incumbent target inventory, with nonempty unique row names. These are the
    evaluation's identity, so they refuse whether or not the measured limits
    are enforced (microcosm#1301).
    """
    failures = []
    for grain in ("national", "local"):
        rows = payload.get(f"{grain}_rows")
        if (
            not isinstance(rows, list)
            or not rows
            or any(not isinstance(r, Mapping) for r in rows)
        ):
            failures.append(f"{grain} rows must be a complete nonempty row list.")
            continue
        identities = sorted(
            (_uk_incumbent_row_identity(r, grain) for r in rows),
            key=lambda r: str(r["incumbent_name"]),
        )
        inventory = {"rows": len(rows), "sha256": _canonical_sha256(identities)}
        if inventory != _UK_DENSE_SURFACE_INVENTORIES.get(grain):
            failures.append(
                f"{grain} rows do not match the pinned incumbent target inventory."
            )
        names = [r.get("incumbent_name") for r in rows]
        if any(not isinstance(n, str) or not n for n in names) or len(
            set(names)
        ) != len(names):
            failures.append(f"{grain} row names must be nonempty and unique.")
    return failures


def uk_incumbent_surface_assessment(payload: Mapping) -> dict:
    """Recompute unchanged absolute quality limits over the full incumbent surface.

    National comparisons use incumbent target values, not invented realized
    incumbent estimates. Local comparisons additionally require the incumbent's
    measured estimates. Deferred and unmeasurable rows never disappear. The
    row inventory is checked separately
    (:func:`_uk_incumbent_surface_inventory_failures`); a grain that is not a
    row list is left out here.
    """
    failures = []
    grains = {}
    limits = _UK_DENSE_SURFACE_LIMITS
    for grain in ("national", "local"):
        rows = payload.get(f"{grain}_rows")
        if (
            not isinstance(rows, list)
            or not rows
            or any(not isinstance(r, Mapping) for r in rows)
        ):
            continue
        measured = 0
        errors = []
        families = {}
        for row in rows:
            name = row.get("incumbent_name")
            family = (
                row.get("family")
                if grain == "national"
                else row.get("incumbent_metric")
            )
            if not isinstance(family, str) or not family:
                failures.append(f"{grain}/{name}: family is missing.")
                continue
            bucket = families.setdefault(
                family, {"rows": 0, "measured": 0, "within_10": 0, "within_25": 0}
            )
            bucket["rows"] += 1
            if not isinstance(row.get("status"), str) or not row["status"]:
                failures.append(f"{grain}/{name}: measurement status is missing.")
            values = ("incumbent_target", "candidate_estimate") + (
                ("incumbent_estimate",) if grain == "local" else ()
            )
            invalid = [
                k
                for k in values
                if isinstance(row.get(k), bool)
                or not isinstance(row.get(k), int | float)
                or not math.isfinite(row[k])
            ]
            if invalid:
                failures.append(
                    f"{grain}/{name}: missing/non-finite required measurement {invalid}; status={row.get('status')!r}, reason={row.get('skip_reason') or row.get('status_detail')!r}."
                )
                continue
            target = row["incumbent_target"]
            error = (
                abs(row["candidate_estimate"] - target) / abs(target)
                if target
                else abs(row["candidate_estimate"])
            )
            errors.append(error)
            measured += 1
            bucket["measured"] += 1
            bucket["within_10"] += error <= limits["within"]
            bucket["within_25"] += error <= limits["hard_within"]
            if error > limits["max_abs_relative_error"]:
                failures.append(
                    f"{grain}/{name}: absolute relative error {error:.8g} > {limits['max_abs_relative_error']}."
                )
        for family, bucket in sorted(families.items()):
            # Full family denominator: missing measurements cannot improve fit.
            for field, threshold in (("within_25", "min_hard_family_share"),):
                if (
                    bucket["rows"] >= limits["min_family_size"]
                    and bucket[field] / bucket["rows"] < limits[threshold]
                ):
                    failures.append(
                        f"{grain}/{family}: {field} share {bucket[field] / bucket['rows']:.8g} < {limits[threshold]}."
                    )
        grains[grain] = {
            "rows": len(rows),
            "measured": measured,
            "maximum_abs_relative_error": max(errors) if errors else None,
            "families": dict(sorted(families.items())),
        }
    return {
        "limits": dict(limits),
        "comparison_basis": {
            "national": "candidate_vs_pinned_incumbent_targets",
            "local": "candidate_and_incumbent_estimates_vs_pinned_incumbent_targets",
        },
        "grains": grains,
        "passed": not failures,
        "failures": failures,
    }


def _check_uk_incumbent_surface_evaluation(
    payload: Mapping,
    failures: list[str],
    *,
    expected_identity: Mapping,
    enforce_limits: bool,
) -> dict:
    """Check one incumbent-surface evaluation; return its limit record.

    The schema, the input identities, the pinned row inventory and the
    recomputed summary always refuse. The measured quality limits and the
    single-block measurement are the comparison's verdict: they refuse only
    when ``enforce_limits``; otherwise they are recorded in the returned
    ``{"passed", "limit_failures"}`` (microcosm#1301: the comparison is an
    opt-in diagnostic).
    """
    label = _UK_DENSE_SURFACE_FILE
    if (
        payload.get("schema_version") != 2
        or payload.get("kind") != "uk_incumbent_surface_evaluation"
    ):
        failures.append(
            f"{label} requires schema 2 with authenticated input identities."
        )
    identity = payload.get("identity")
    if not isinstance(identity, Mapping):
        failures.append(f"{label} requires identity.")
    else:
        for key, expected in expected_identity.items():
            actual = identity.get(key)
            if key.endswith("sha256") and (
                not isinstance(actual, str)
                or re.fullmatch(r"[0-9a-f]{64}", actual) is None
            ):
                failures.append(f"{label} identity.{key} must be a SHA256 digest.")
            if expected is None or actual != expected:
                failures.append(
                    f"{label} identity.{key} does not match its source artifact."
                )
    failures.extend(
        f"{label}: {failure}"
        for failure in _uk_incumbent_surface_inventory_failures(payload)
    )
    limit_failures = []
    resolution = payload.get("measure_resolution")
    if (
        not isinstance(resolution, Mapping)
        or type(resolution.get("blocks")) is not int
        or resolution.get("blocks") != 1
    ):
        limit_failures.append(f"{label} requires single-block engine measurement.")
    assessment = uk_incumbent_surface_assessment(payload)
    if payload.get("summary") != assessment:
        failures.append(f"{label} summary does not match its measured rows.")
    limit_failures.extend(f"{label}: {failure}" for failure in assessment["failures"])
    if enforce_limits:
        failures.extend(limit_failures)
    return {"passed": not limit_failures, "limit_failures": limit_failures}


def _load_dense_evidence(
    release_dir: Path,
    release_manifest: Mapping,
    names: tuple[str, ...],
    failures: list[str],
) -> tuple[dict, dict] | None:
    """Load declared evidence files and their byte hashes, or None if any fails."""
    loaded = {}
    hashes = {}
    for name in names:
        path = release_dir / name
        if not path.is_file():
            continue
        loaded[name] = _load_json(path, failures)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if _artifact_by_path(release_manifest, name) is None:
            failures.append(
                f"release_manifest.json must declare {name!r} as an artifact."
            )
    if len(loaded) != len(names) or any(v is None for v in loaded.values()):
        return None
    return loaded, hashes


def _check_uk_dense_surface_files(
    release_dir: Path, release_manifest: Mapping, failures: list[str]
) -> dict | None:
    """Join the candidate's own evidence to the released bytes.

    These joins hold for every dense release, with or without the incumbent
    comparison (microcosm#1301). Returns the candidate identity an attached
    comparison must be bound to, or None when the evidence is incomplete
    (the failure is recorded).
    """
    evidence = _load_dense_evidence(
        release_dir,
        release_manifest,
        ("rowwise_candidate_manifest.json", "source_calibration_diagnostics.json"),
        failures,
    )
    if evidence is None:
        return None
    loaded, hashes = evidence
    candidate = loaded["rowwise_candidate_manifest.json"]
    try:
        chronicle = candidate["identity"]["targets"]["chronicle"]
    except (KeyError, TypeError):
        failures.append(
            "rowwise_candidate_manifest.json is missing identity.targets.chronicle."
        )
        return None
    try:
        dataset = _artifact_by_path(release_manifest, _UK_DENSE_DATASET_FILENAME)
        identity = {
            "candidate_dataset_sha256": dataset["sha256"],
            "candidate_manifest_sha256": hashes["rowwise_candidate_manifest.json"],
            "candidate_diagnostics_sha256": hashes[
                "source_calibration_diagnostics.json"
            ],
            "ledger_facts_sha256": chronicle["facts_sha256"],
            "ledger_manifest_sha256": chronicle["manifest_sha256"],
        }
        for key, identity_key in (
            ("dataset", "candidate_dataset_sha256"),
            ("calibration_diagnostics", "candidate_diagnostics_sha256"),
        ):
            if candidate["outputs"][key]["sha256"] != identity[identity_key]:
                failures.append(
                    f"rowwise_candidate_manifest.json {key} hash does not match released evidence."
                )
        build = _load_json(release_dir / "build_manifest.json", failures)
        report = _load_json(release_dir / _UK_DENSE_GATE_REPORT_FILE, failures)
        if (
            candidate["outputs"]["local_gate_report"]["sha256"]
            != hashlib.sha256(
                (release_dir / _UK_DENSE_GATE_REPORT_FILE).read_bytes()
            ).hexdigest()
        ):
            failures.append(
                "rowwise_candidate_manifest.json gate report does not match released attempt."
            )
        if build and candidate["identity"]["code"].get("git_dirty") is not False:
            failures.append(
                "rowwise_candidate_manifest.json identity.code.git_dirty must be false."
            )
        if build and build.get("code", {}).get("git_commit") != candidate["identity"][
            "code"
        ].get("git_commit"):
            failures.append(
                "build_manifest.json code does not match the evaluated candidate manifest."
            )
        _check_uk_measure_exclusions(candidate.get("measure_exclusions"), failures)
        _check_uk_candidate_restated_losses(
            candidate, loaded["source_calibration_diagnostics.json"], failures
        )
        coverage = _load_json(release_dir / _UK_DENSE_SOURCE_COVERAGE_FILE, failures)
        if coverage:
            if coverage.get("measure_exclusions") != candidate.get(
                "measure_exclusions"
            ):
                failures.append(
                    "uk_source_coverage.json measure_exclusions do not match the original candidate approvals."
                )
            for key in ("facts_sha256", "manifest_sha256"):
                if coverage.get("ledger_artifact", {}).get(key) != chronicle[key]:
                    failures.append(
                        f"uk_source_coverage.json Ledger {key} does not match the evaluated source."
                    )
            _check_uk_dense_claims_against_candidate(
                candidate, coverage, release_manifest, failures
            )
            _check_uk_dense_exclusions_against_candidate(candidate, coverage, failures)
        shipped_diagnostics = _load_json(
            release_dir / "calibration_diagnostics.json", failures
        )
        original_diagnostics = loaded["source_calibration_diagnostics.json"]
        if shipped_diagnostics:
            if _is_hierarchy_diagnostics_version(
                original_diagnostics.get("schema_version")
            ):
                shipped_sha256 = _sha256(release_dir / "calibration_diagnostics.json")
                if shipped_sha256 != identity["candidate_diagnostics_sha256"]:
                    failures.append(
                        "calibration_diagnostics.json bytes do not match the "
                        "evaluated canonical diagnostics."
                    )
                if shipped_diagnostics != original_diagnostics:
                    failures.append(
                        "calibration_diagnostics.json changed original evaluated "
                        "diagnostic values."
                    )
            else:
                if (
                    shipped_diagnostics.get("source_diagnostics_sha256")
                    != identity["candidate_diagnostics_sha256"]
                ):
                    failures.append(
                        "calibration_diagnostics.json source hash does not match "
                        "the evaluated source."
                    )
                if any(
                    shipped_diagnostics.get(key) != value
                    for key, value in original_diagnostics.items()
                ):
                    failures.append(
                        "calibration_diagnostics.json changed original evaluated "
                        "diagnostic values."
                    )
        if build and report and report.get("release_id") != build.get("build"):
            failures.append("the gate report is not bound to the released attempt.")
    except (KeyError, TypeError) as error:
        failures.append(f"candidate source identities are incomplete: {error}.")
        return None
    return identity


def _as_mapping(value: object) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _check_uk_dense_claims_against_candidate(
    candidate: Mapping,
    coverage: Mapping,
    release_manifest: Mapping,
    failures: list[str],
) -> None:
    """The holdout and size claims restate the evaluated candidate (microcosm#1301).

    The coverage and the manifest are packaging no gate evaluated, so they
    are joined to the candidate as its measure exclusions and Ledger pins
    are: an edit
    cannot switch the release between ``no_out_of_sample_claim`` and
    ``rotated_holdout``, report a holdout loss the candidate did not measure,
    or change the size record, and the ``engine_measurement`` and
    ``size_doctrine`` limitations restate the candidate's own record.
    """

    file = _UK_DENSE_SOURCE_COVERAGE_FILE
    parameters = _as_mapping(candidate.get("parameters"))
    measured = _as_mapping(_as_mapping(candidate.get("fit")).get("rotated_holdout"))
    solve = _as_mapping(candidate.get("solve"))
    holdout = coverage.get("holdout")
    if isinstance(holdout, Mapping):
        skipped = (
            parameters.get("skip_holdout") is True and measured.get("skipped") is True
        )
        claim = holdout.get("claim")
        if claim == "none" and not skipped:
            failures.append(
                f"{file} holdout claims nothing, but the evaluated candidate did "
                "not skip the rotated holdout."
            )
        elif claim == "report_only" and skipped:
            failures.append(
                f"{file} holdout is reported, but the evaluated candidate skipped "
                "the rotated holdout."
            )
        elif claim == "report_only":
            for key in ("mean_holdout_loss", "n_folds"):
                if holdout.get(key) != measured.get(key):
                    failures.append(
                        f"{file} holdout.{key} does not match the evaluated "
                        "candidate's rotated holdout."
                    )
    requested = parameters.get("dataset_households")
    dataset_size = _as_mapping(solve.get("dataset_size"))
    # The size record as the assembler restates it from the candidate.
    expected_size = {
        "clone_count": parameters.get("n_clones"),
        "dataset_households": requested,
        "realized_households": dataset_size.get("realized_households"),
        "selection_initial_lambda": parameters.get("selection_initial_lambda"),
        "selection_l0_lambda": dataset_size.get("selection_l0_lambda"),
        "search_bracket": dataset_size.get("selection_search_bracket"),
    }
    if requested is not None and expected_size["realized_households"] != requested:
        failures.append(
            "rowwise_candidate_manifest.json solve.dataset_size did not realize "
            "the dataset size the candidate requested."
        )
    size = coverage.get("size")
    if isinstance(size, Mapping):
        sized = size.get("sized")
        if sized in (True, False) and sized is not (requested is not None):
            failures.append(
                f"{file} size.sized is {sized}, but the evaluated candidate "
                f"requested {'a' if requested is not None else 'no'} dataset size."
            )
        mismatched = sorted(
            key for key, value in expected_size.items() if size.get(key) != value
        )
        if mismatched:
            failures.append(
                f"{file} size {mismatched} do not match the evaluated candidate."
            )
    limitations = release_manifest.get("reviewed_limitations")
    by_id = {
        str(item.get("id")): item
        for item in (limitations if isinstance(limitations, list) else [])
        if isinstance(item, Mapping)
    }
    engine = by_id.get("engine_measurement")
    if engine is not None:
        resolution = _as_mapping(solve.get("measure_resolution"))
        representation = _as_mapping(resolution.get("engine_population_representation"))
        expected_engine = {
            "blocks": resolution.get("blocks"),
            "representation_mode": representation.get("mode"),
            "representation_exact": representation.get("exact"),
            "representation_exact_scope": representation.get("exact_scope"),
        }
        mismatched = sorted(
            key for key, value in expected_engine.items() if engine.get(key) != value
        )
        if mismatched:
            failures.append(
                f"release_manifest.json limitation 'engine_measurement' "
                f"{mismatched} do not match the evaluated candidate's measure "
                "resolution."
            )
    doctrine = by_id.get("size_doctrine")
    if doctrine is not None:
        mismatched = sorted(
            key for key, value in expected_size.items() if doctrine.get(key) != value
        )
        if mismatched:
            failures.append(
                f"release_manifest.json limitation 'size_doctrine' {mismatched} "
                "do not match the evaluated candidate."
            )


def _check_uk_dense_exclusions_against_candidate(
    candidate: Mapping, coverage: Mapping, failures: list[str]
) -> None:
    """The coverage's exclusion names restate the evaluated candidate (microcosm#1301).

    The full gate report the reviewed-exclusion names come from does not
    ship, so the build records the names each gate stood on in the candidate
    manifest (``reviewed_exclusions_stood_on``), which the release
    hash-joins. The coverage's names are held to that record gate by gate,
    and the manifest's limitations to the coverage's names
    (:func:`_check_uk_dense_signed_exclusions`), so a hand edit cannot drop
    or add a national ``uk_target_fit`` or ``uk_input_mass_parity`` name.
    """

    recorded = candidate.get("reviewed_exclusions_stood_on")
    if not (
        isinstance(recorded, Mapping)
        and set(map(str, recorded)) == set(_UK_DENSE_SIGNED_EXCLUSION_GATES)
        and all(
            isinstance(names, list) and all(isinstance(name, str) for name in names)
            for names in recorded.values()
        )
    ):
        failures.append(
            "rowwise_candidate_manifest.json must record, under "
            "'reviewed_exclusions_stood_on', the names of the reviewed "
            f"exclusions each of {list(_UK_DENSE_SIGNED_EXCLUSION_GATES)} stood "
            "on; a candidate built without the record is rebuilt."
        )
        return
    named = _as_mapping(
        _as_mapping(coverage.get("signed_deferrals")).get("reviewed_exclusions")
    )
    for gate_id in _UK_DENSE_SIGNED_EXCLUSION_GATES:
        names = named.get(gate_id)
        if not isinstance(names, list):
            continue  # _check_uk_dense_source_coverage records the malformed block
        listed = set(map(str, names))
        stood_on = set(recorded[gate_id])
        if listed != stood_on:
            failures.append(
                f"{_UK_DENSE_SOURCE_COVERAGE_FILE} signed_deferrals."
                f"reviewed_exclusions.{gate_id} does not match the reviewed "
                "exclusions the evaluated candidate recorded its gates stood "
                f"on; missing {sorted(stood_on - listed)[:5]}, unexpected "
                f"{sorted(listed - stood_on)[:5]}."
            )


def _check_uk_dense_incumbent_files(
    release_dir: Path,
    release_manifest: Mapping,
    failures: list[str],
    *,
    candidate_identity: Mapping[str, str] | None,
    coverage: Mapping | None,
) -> dict | None:
    """Join an attached incumbent comparison to the candidate and its sources.

    Its identities refuse; its measured limits are recorded, not enforced
    (microcosm#1301). Returns the evaluation's limit record, or None when the
    comparison is incomplete (the failure is recorded).
    """
    evidence = _load_dense_evidence(
        release_dir, release_manifest, _UK_DENSE_INCUMBENT_FILES, failures
    )
    if evidence is None or candidate_identity is None:
        return None
    loaded, hashes = evidence
    incumbent = loaded["incumbent_manifest.json"]
    try:
        expected = {
            **candidate_identity,
            "incumbent_manifest_sha256": hashes["incumbent_manifest.json"],
            "incumbent_metrics_sha256": incumbent["outputs"]["metrics"]["sha256"],
            "incumbent_weights_sha256": incumbent["outputs"]["weights"]["sha256"],
        }
        covered = coverage.get("incumbent") if isinstance(coverage, Mapping) else None
        if isinstance(covered, Mapping) and covered.get("snapshot") != incumbent.get(
            "inputs"
        ):
            failures.append(
                "uk_source_coverage.json incumbent snapshot does not match the evaluated source."
            )
        score = loaded[_UK_DENSE_SCORE_RECEIPT_FILE]
        for key, identity_key in (
            ("candidate_diagnostics", "candidate_diagnostics_sha256"),
            ("incumbent_household_metrics", "incumbent_metrics_sha256"),
            ("incumbent_wide_weights", "incumbent_weights_sha256"),
        ):
            artifacts = score.get("artifacts")
            entry = artifacts.get(key) if isinstance(artifacts, Mapping) else None
            if (
                not isinstance(entry, Mapping)
                or entry.get("sha256") != expected[identity_key]
            ):
                failures.append(
                    f"score_vs_incumbent.json {key} does not match the evaluated source."
                )
    except (KeyError, TypeError) as error:
        failures.append(
            f"incumbent comparison source identities are incomplete: {error}."
        )
        return None
    return _check_uk_incumbent_surface_evaluation(
        loaded[_UK_DENSE_SURFACE_FILE],
        failures,
        expected_identity=expected,
        enforce_limits=False,
    )


def _check_uk_dense_reviewed_limitations(
    release_manifest: Mapping,
    coverage: Mapping | None,
    failures: list[str],
    *,
    incumbent_attached: bool,
    incumbent: Mapping | None,
    report: Mapping | None = None,
) -> None:
    """The manifest says what a dense release does not claim (microcosm#1301).

    Every release records how the engine measured it; the holdout, the
    incumbent comparison and the size record each name the limitation that
    matches what the coverage says ran. A comparison that was attached carries
    its recomputed verdict, so a failed assessment cannot ship as a pass.
    Every reviewed exclusion the fit gates and the area-support gate stood on
    is named (see :func:`_check_uk_dense_signed_exclusions`).
    """
    limitations = release_manifest.get("reviewed_limitations")
    if not isinstance(limitations, list):
        return
    by_id = {
        str(item.get("id")): item for item in limitations if isinstance(item, Mapping)
    }
    file = "release_manifest.json"

    def expect(present: str, absent: str | None) -> Mapping | None:
        if present not in by_id:
            failures.append(f"{file} reviewed_limitations must carry {present!r}.")
        if absent is not None and absent in by_id:
            failures.append(
                f"{file} reviewed_limitations carries {absent!r}, which "
                "contradicts the release's source coverage."
            )
        return by_id.get(present)

    expect("engine_measurement", None)
    holdout = coverage.get("holdout") if isinstance(coverage, Mapping) else None
    if isinstance(holdout, Mapping):
        claim = holdout.get("claim")
        if claim == "none":
            expect("no_out_of_sample_claim", "rotated_holdout")
        elif claim == "report_only":
            entry = expect("rotated_holdout", "no_out_of_sample_claim")
            if entry is not None and entry.get("claim") != "report_only":
                failures.append(
                    f"{file} limitation 'rotated_holdout' must say claim 'report_only'."
                )
    if not incumbent_attached:
        expect("no_incumbent_comparison", "incumbent_surface_diagnostic")
    else:
        entry = expect("incumbent_surface_diagnostic", "no_incumbent_comparison")
        if entry is not None and incumbent is not None:
            recorded = (entry.get("passed"), entry.get("failure_count"))
            measured = (incumbent["passed"], len(incumbent["limit_failures"]))
            if recorded != measured:
                failures.append(
                    f"{file} limitation 'incumbent_surface_diagnostic' records "
                    f"passed/failure_count {recorded}, but the shipped evaluation "
                    f"recomputes {measured}."
                )
    size = coverage.get("size") if isinstance(coverage, Mapping) else None
    if isinstance(size, Mapping) and size.get("sized") in (True, False):
        if size["sized"]:
            expect("size_doctrine", None)
        elif "size_doctrine" in by_id:
            failures.append(
                f"{file} reviewed_limitations carries 'size_doctrine' for an "
                "unsized release."
            )
    _check_uk_dense_signed_exclusions(
        release_manifest, coverage, report, set(by_id), failures
    )


def _uk_dense_signed_gate_exclusions(
    report: Mapping | None, gate_id: str
) -> set[str] | None:
    """The reviewed exclusions a gate of the local report stood on.

    ``None`` when the report does not carry the gate; the report's own check
    records that failure.
    """

    gates = report.get("gates") if isinstance(report, Mapping) else None
    entry = gates.get(gate_id) if isinstance(gates, Mapping) else None
    if not isinstance(entry, Mapping):
        return None
    details = _as_mapping(entry.get("details"))
    excluded = details.get("reviewed_exclusions")
    dormant = details.get("dormant_exclusions")
    names = set(map(str, excluded)) if isinstance(excluded, Mapping) else set()
    return names - set(map(str, dormant if isinstance(dormant, list) else ()))


def _check_uk_dense_signed_exclusions(
    release_manifest: Mapping,
    coverage: Mapping | None,
    report: Mapping | None,
    limitation_ids: set[str],
    failures: list[str],
) -> None:
    """The manifest names every reviewed exclusion the gates stood on (microcosm#1301).

    Local cells and areas are signed at the gate only, so the manifest's
    limitations are where a consumer learns of them. The limitations are held
    to the names the coverage records, and those to the candidate manifest's
    record of what each gate stood on, since the full gate report the names
    come from does not ship (:func:`_check_uk_dense_exclusions_against_candidate`).
    The local target-fit names and the areas below the support floor are also
    checked against the signed local report the release ships.
    """

    file = "release_manifest.json"
    deferrals = _as_mapping(_as_mapping(coverage).get("signed_deferrals"))
    named = deferrals.get("reviewed_exclusions")
    if isinstance(named, Mapping):
        recorded = named.get("uk_local_target_fit")
        signed = _uk_dense_signed_gate_exclusions(report, "uk_local_target_fit")
        if (
            signed is not None
            and isinstance(recorded, list)
            and set(map(str, recorded)) != signed
        ):
            failures.append(
                f"{_UK_DENSE_SOURCE_COVERAGE_FILE} signed_deferrals."
                "reviewed_exclusions.uk_local_target_fit does not match the "
                f"reviewed exclusions the {_UK_DENSE_GATE_REPORT_FILE} "
                "stood on."
            )
        expected = {
            f"reviewed_exclusion:{gate_id}:{name}"
            for gate_id in _UK_DENSE_SIGNED_EXCLUSION_GATES
            for name in (
                named.get(gate_id) if isinstance(named.get(gate_id), list) else ()
            )
        }
        present = {
            key for key in limitation_ids if key.startswith("reviewed_exclusion:")
        }
        missing = sorted(expected - present)
        if missing:
            failures.append(
                f"{file} reviewed_limitations must name each reviewed exclusion "
                f"the gates stood on; {len(missing)} missing, first "
                f"{missing[:5]}."
            )
        unexpected = sorted(present - expected)
        if unexpected:
            failures.append(
                f"{file} reviewed_limitations names {len(unexpected)} reviewed "
                "exclusion(s) the gates did not stand on, first "
                f"{unexpected[:5]}."
            )
    block = release_manifest.get("area_support")
    if block is None:
        failures.append(
            f"{file} must carry the 'area_support' block for a dense release: "
            "the areas below the support floor that the gate excused."
        )
        return
    below = _as_mapping(block).get("below_floor")
    if not isinstance(below, Mapping) or not all(
        isinstance(codes, list) for codes in below.values()
    ):
        return  # _check_area_support_block records the malformed block
    listed = {f"{level}/{code}" for level, codes in below.items() for code in codes}
    stood_on = _uk_dense_signed_gate_exclusions(report, "uk_local_area_support")
    if stood_on is not None and listed != stood_on:
        failures.append(
            f"{file} 'area_support.below_floor' must list exactly the areas "
            f"whose reviewed exclusions the {_UK_DENSE_GATE_REPORT_FILE} "
            f"stood on; missing {sorted(stood_on - listed)[:5]}, unexpected "
            f"{sorted(listed - stood_on)[:5]}."
        )
    prefix = "area_support_exclusion:"
    stray = sorted(
        key.removeprefix(prefix)
        for key in limitation_ids
        if key.startswith(prefix) and key.removeprefix(prefix) not in listed
    )
    if stray:
        failures.append(
            f"{file} reviewed_limitations names area_support_exclusion(s) for "
            f"areas not listed below the floor: {stray[:5]}."
        )

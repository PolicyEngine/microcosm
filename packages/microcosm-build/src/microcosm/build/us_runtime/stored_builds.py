"""Read two stored builds of a US release for the stored-results comparison.

Each US build stores, for every calibration target, the target value and the
build's own final estimate (``calibration_diagnostics.json`` in the build's
folder, ``releases/<release>/<build>/`` on the Hub). The readers here read two
such folders of one release, check each against its release manifest, and
return what :func:`microcosm.build.stored_target_comparison.compare_stored_builds`
takes for that pair, a
:class:`~microcosm.build.stored_target_comparison.StoredComparisonInputs`:

- :func:`us_local_area_comparison_inputs`: the local-area release
  (``microcosm-us-2024-local``). ``tools/compare_us_local_area_builds.py``
  calls it and writes the scorecard for people.
- :func:`us_national_comparison_inputs`: the national release
  (``microcosm-us-2024-national``).

Both read no dataset file and import no engine. How they read a build:

- **Files.** A folder's ``calibration_diagnostics.json``,
  ``build_manifest.json`` and ``release_manifest.json``, and
  ``run_identity.json`` and the check results (``check_results.json``,
  the name the local-area tool writes) when they are there; the reader
  takes the file's ``local`` part. The diagnostics'
  SHA-256 must be the one the release manifest records, the manifest must
  name the release read, and the two folders must hold two builds.
- **Rows.** Each stored row becomes a target spec again (name, family,
  entity, period, filter, value, metadata), so the release's own rules can
  read it. The level is the US level rule of ``us/spec/target_sets.yaml``
  (``ledger_geography_level``, then ``geography_level``). The area is the
  state FIPS, the four-digit district code or the county FIPS; the parent
  area is the state.
- **One yardstick.** The compared rows are weighed by the release's own rule,
  computed from those rows alone, so both builds carry the same weights; the
  reader checks that the reference's copies of the rows give the same
  weights. No family or target multiplier is applied, so two builds are
  weighed alike whichever options each ran with. The local-area release's
  rule is ``us_acs_local_target_loss_weights`` (row mapping
  ``us_acs_local.v1``, or ``us_acs_local_county.v2`` when county or ACS
  household rows are compared) and its cap 10, the local release's
  county-mode cap; the national release's rule is :func:`target_loss_weights`
  with its defaults (row mapping ``us_fiscal_ledger_metadata.v1``) and its
  cap 1.0, the national tool's. Each other cap a build calibrated with is
  reported as a sensitivity cap. A local-area build whose county rows had
  their own cap (``--county-target-loss-cap-scope county_rows``) is read
  under the caps it declared, not under the solver's one-cap equivalent of
  them.
- **Own weights.** As a check on the reading, the local-area reader
  recomputes each build's weights over its own whole surface under the
  mapping it recorded, and compares their digest with the one the build
  recorded, if it recorded one.
- **Blocking subset.** Each row is marked with the clause of the candidate's
  declared mode that keeps it (``compiled:<clause>``): for the local area the
  candidate's recorded ``--soi-mode`` (or the mode named), for the national
  release the ``--target-surface`` mode it recorded, with the
  ``congressional_district`` predicate bound as the national tool binds it. A
  row no clause accepts is outside the subset. Local-area builds made before
  the compile made the population rows (microcosm#1760) stored each area's
  total population (the ladder's ``pop_state_``, ``pop_cd_`` and
  ``pop_county_`` rows) without the ``target_role`` the population clauses
  now test; each such row is tested as ``target_role: population_total``.
- **Identity.** Each build's diagnostics SHA-256 (checked against its release
  manifest), engine, code and options, and for the local area its feed and
  county-facts digests where recorded, target registry and ladder.
- **Reports.** For the local area, effective sample size by state and
  district from the outcome of entry ``us_local_district_ess_collapse`` in
  the build's local part file, and held-out county rows from a checkpoint
  ``calibration_summary.json`` that records the build's diagnostics SHA-256.
  A build whose folder holds no local part file, or whose outcome records no
  sizes, has none, and the reader says why under ``limits``.

A pair the reader cannot read raises :class:`ComparisonInputError`, a
``ValueError``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from microcosm.build.check_run import CHECK_RESULTS_FILENAME
from microcosm.build.stored_target_comparison import (
    LEFT_OUT_IDENTITY_DIFFERS,
    LEFT_OUT_TARGET_VALUE_DIFFERS,
    AreaEffectiveSampleSize,
    HeldOutResults,
    HeldOutTarget,
    StoredBuild,
    StoredComparisonInputs,
    StoredTarget,
    signed_relative_error,
)
from microcosm.build.us_runtime.target_loss_weights import (
    ACS_LOCAL_POPULATION_PREFIXES,
)
from microcosm.build.us_runtime.target_nesting import (
    POPULATION_FAMILY,
    POPULATION_TOTAL_ROLE,
)
from microcosm.build.us_runtime.target_sets import (
    CONGRESSIONAL_DISTRICT_PREDICATE,
    LOCAL_PRODUCT,
    NATIONAL_PRODUCT,
)

__all__ = [
    "DEFAULT_LOSS_CAP",
    "CHECK_RESULTS_FILENAME",
    "NATIONAL_RELEASE",
    "RELEASE",
    "US_NATIONAL_LOSS_CAP",
    "BlockingMembership",
    "ComparisonInputError",
    "LoadedBuild",
    "NationalYardstick",
    "SpecYardstick",
    "TargetSpec",
    "Yardstick",
    "adapter_limits",
    "area_effective_sample_size",
    "build_identity",
    "county_held_out",
    "declared_reading",
    "identity_comparison",
    "is_congressional_district_row",
    "is_unmarked_ladder_total",
    "load_build",
    "load_build_pair",
    "national_build_identity",
    "national_limits",
    "national_target_surface_mode",
    "own_weights_check",
    "read_area_effective_sample_size",
    "release_loss_weights",
    "release_record_check",
    "release_row_mapping",
    "state_labels",
    "stored_targets",
    "target_area",
    "target_group",
    "target_spec",
    "us_local_area_comparison_inputs",
    "us_national_comparison_inputs",
]

#: The local-area release.
RELEASE = "microcosm-us-2024-local"
NATIONAL_RELEASE = "microcosm-us-2024-national"
DIAGNOSTICS_FILENAME = "calibration_diagnostics.json"
BUILD_MANIFEST_FILENAME = "build_manifest.json"
RELEASE_MANIFEST_FILENAME = "release_manifest.json"
RUN_IDENTITY_FILENAME = "run_identity.json"
LOCAL_PART = "local"
#: The entry whose outcome's details carry the effective sample sizes by
#: area, at the design and the calibrated weights, and its stage.
DISTRICT_ESS_ENTRY = "us_local_district_ess_collapse"
DISTRICT_ESS_STAGE = "local.district_ess_collapse"
EFFECTIVE_SAMPLE_SIZE_DETAIL = "effective_sample_size"
#: The local-area yardstick's loss cap: the local release's county-mode cap
#: (``tools/build_us_acs_local_release.py`` ``COUNTY_TARGET_LOSS_CAP``), which
#: is also the cap of both UK scorers (``UK_SCORE_LOSS_CAP``,
#: ``UK_LOCAL_TARGET_LOSS_CAP``). Read from the constant's source in the tests,
#: not imported: the release tool loads the engine.
DEFAULT_LOSS_CAP = 10.0
#: The national yardstick's loss cap: the national tool's
#: ``US_FISCAL_TARGET_LOSS_CAP`` (``tools/build_us_fiscal_refresh_release.py``,
#: recorded as the diagnostics' ``target_loss_cap``). Read from the constant's
#: source in the tests, not imported: the tool lies outside the packages and
#: loads the engine.
US_NATIONAL_LOSS_CAP = 1.0
STATE = "state"
CONGRESSIONAL_DISTRICT = "congressional_district"
COUNTY = "county"
ACS_HOUSEHOLDS_FAMILY = "acs_households"
#: The group of a ladder population row, which names no Ledger measure.
POPULATION_GROUP = "total_population"
#: The basis of the effective sample size by area that both builds' local
#: part files store.
ESS_BASIS = (
    "Kish effective sample size of the calibrated household-row weights in each area"
)
_ESS_LEVELS = (
    ("effective_sample_size_by_state", STATE, 2),
    ("effective_sample_size_by_district", CONGRESSIONAL_DISTRICT, 4),
)
#: A compiled (Ledger) target carries this metadata key; a population total a
#: build made from the ladder does not.
_LEDGER_ROW_KEY = "ledger_fact_key"
#: The metadata key the declared population clauses test for
#: ``POPULATION_TOTAL_ROLE``, an area's total population.
_TARGET_ROLE_KEY = "target_role"
#: The names of the population totals a build made from the ladder: the state
#: and district prefixes the target-loss weights read, and the county totals'
#: (``pop_county_SSCCC``, as ``tools/us_acs_local_county_surface.py`` names them).
_LADDER_POPULATION_PREFIXES = (
    *(prefix for prefix, _ in ACS_LOCAL_POPULATION_PREFIXES.values()),
    "pop_county_",
)
#: The national tool's target surface mode that keeps every compiled target;
#: a build of this mode records no ``target_surface_selection``.
NATIONAL_FULL_MODE = "full"


class ComparisonInputError(ValueError):
    """The two builds' files cannot be compared as given."""


# ---------------------------------------------------------------------------
# Reading a build
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TargetSpec:
    """The fields of a compiled target spec that the US rules read.

    Rebuilt from one stored diagnostics row: the level rule, the weight rule
    and the declared target sets read nothing else. ``name`` is the target
    name without the period.
    """

    name: str
    family: str | None
    entity: str | None
    period: Any
    filter: str | None
    value: float
    metadata: Mapping[str, Any]


@dataclass(frozen=True)
class LoadedBuild:
    """One build's files, read and checked against its release manifest.

    ``local_check_results`` is the build's check results file
    (:data:`CHECK_RESULTS_FILENAME`), checked as a ``CheckResultsV1``
    document and holding only its ``local`` part (no part when the file has
    none), or empty when the folder holds no such file.
    """

    build: str
    diagnostics: Mapping[str, Any]
    diagnostics_sha256: str
    build_manifest: Mapping[str, Any]
    release_manifest: Mapping[str, Any]
    run_identity: Mapping[str, Any]
    local_check_results: Mapping[str, Any]
    specs: tuple[TargetSpec, ...]

    @property
    def rows(self) -> Sequence[Mapping[str, Any]]:
        return self.diagnostics["targets"]

    @property
    def options(self) -> Mapping[str, Any]:
        """The build's recorded ``--soi-mode``, ``--geographies`` and
        ``--families``, from its diagnostics, else its manifest."""

        recorded = self.diagnostics.get("build") or {}
        calibration = self.build_manifest.get("calibration") or {}
        return {
            key: recorded.get(key, calibration.get(key))
            for key in ("soi_mode", "geographies", "families")
        }

    @property
    def target_loss(self) -> Mapping[str, Any]:
        return (self.build_manifest.get("calibration") or {}).get("target_loss") or {}

    @property
    def declared_caps(self) -> Mapping[str, Any]:
        """The caps a build declared by level, or nothing if it declared none.

        A build run with ``--county-target-loss-cap-scope county_rows``
        declares them (``tools/build_us_acs_local_release.py``
        ``target_loss_caps_receipt``). Its other cap fields then hold the
        solver's one-cap equivalent, a weighted mean of the declared caps.
        """

        return (self.diagnostics.get("build") or {}).get("target_loss_caps") or {}

    @property
    def loss_caps_by_level(self) -> dict[str, float]:
        """The cap of each level that does not take :attr:`loss_cap`.

        A level declared at the same cap as the other rows is left out: the
        build calibrated under one cap.
        """

        by_level = self.declared_caps.get("by_level") or {}
        return {
            str(level): float(cap)
            for level, cap in sorted(by_level.items())
            if float(cap) != self.loss_cap
        }

    @property
    def net_income_scale(self) -> Mapping[str, Any]:
        """What a build run with ``--net-income-scale-rows`` recorded, or nothing.

        ``rows`` names the state totals it measured against estimated gains
        plus losses, ``n_rows`` counts them and ``cap`` is their own loss cap
        (``None`` when they kept the cap of their level).
        """

        return self.target_loss.get("net_income_scale") or {}

    @property
    def net_income_cap(self) -> float | None:
        """The cap of the :attr:`net_income_scale` rows, where it isn't
        :attr:`loss_cap`."""

        cap = self.net_income_scale.get("cap")
        return None if cap is None or float(cap) == self.loss_cap else float(cap)

    @property
    def loss_cap(self) -> float | None:
        """The cap of every row, but for the levels of :attr:`loss_caps_by_level`
        and the rows of :attr:`net_income_cap`."""

        if self.declared_caps:
            return float(self.declared_caps["default"])
        recorded = (self.diagnostics.get("target_loss_basis") or {}).get("cap")
        if recorded is None:
            recorded = (self.diagnostics.get("build") or {}).get("target_loss_cap")
        return None if recorded is None else float(recorded)

    @property
    def engine(self) -> str | None:
        """The policyengine-us version the build manifest records (the
        local-area tool spells the key ``policyengine_us``, the national tool
        ``policyengine-us``)."""

        runtime = self.build_manifest.get("runtime") or {}
        return runtime.get("policyengine_us", runtime.get("policyengine-us"))


def _read_json(path: Path) -> tuple[Any, str]:
    data = path.read_bytes()
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _freeze(value: Any) -> Any:
    """A JSON value made hashable, equal exactly where the JSON values are."""

    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    return value


def target_spec(row: Mapping[str, Any]) -> TargetSpec:
    """The target spec of one stored diagnostics row."""

    name = row.get("target_name") or str(row["name"]).rsplit("@", 1)[0]
    registry = row.get("registry") or {}
    family = registry.get("family", row.get("family"))
    metadata = {
        str(key): _freeze(value) for key, value in (row.get("metadata") or {}).items()
    }
    return TargetSpec(
        name=str(name),
        family=None if family is None else str(family),
        entity=row.get("entity"),
        period=row.get("period"),
        filter=row.get("filter"),
        value=float(row["target"]),
        metadata=MappingProxyType(metadata),
    )


def _read_local_check_results(path: Path, build: str) -> Mapping[str, Any]:
    """A build's check results file, checked as a ``CheckResultsV1`` document
    of US parts, with only its ``local`` part kept: the file the local-area
    tool writes holds that part alone, and a file that holds every part of a
    build holds it beside the others.

    Raises:
        ComparisonInputError: If the file is not such a document.
    """

    from microcosm.diagnostics.check_results import CheckResultsV1

    try:
        document, _ = _read_json(path)
        results = CheckResultsV1.model_validate(document)
    except ValueError as error:
        raise ComparisonInputError(
            f"{path} of {build} is not a check results document: {error}"
        ) from None
    if results.country != "us":
        raise ComparisonInputError(
            f"{path} of {build} holds check results of country "
            f"{results.country!r}, not the US."
        )
    return {
        **document,
        "parts": [part for part in document["parts"] if part.get("part") == LOCAL_PART],
    }


def load_build(
    folder: Path, *, release: str, read_local_check_results: bool = True
) -> LoadedBuild:
    """Read one build folder and check it is the build its manifests name.

    The folder's check results file is read only with
    ``read_local_check_results`` (the US local-area release's part); without
    it ``local_check_results`` is empty.

    Raises:
        ComparisonInputError: If a required file is missing, the release or
            build ids disagree, the diagnostics digest is not the one the
            release manifest records, or the check results file is not a
            US check results document.
    """

    folder = Path(folder)
    for filename in (
        DIAGNOSTICS_FILENAME,
        BUILD_MANIFEST_FILENAME,
        RELEASE_MANIFEST_FILENAME,
    ):
        if not (folder / filename).is_file():
            raise ComparisonInputError(f"{folder} has no {filename}.")
    diagnostics, diagnostics_sha256 = _read_json(folder / DIAGNOSTICS_FILENAME)
    build_manifest, _ = _read_json(folder / BUILD_MANIFEST_FILENAME)
    release_manifest, _ = _read_json(folder / RELEASE_MANIFEST_FILENAME)
    run_identity = {}
    if (folder / RUN_IDENTITY_FILENAME).is_file():
        run_identity, _ = _read_json(folder / RUN_IDENTITY_FILENAME)

    build = release_manifest.get("build")
    if not build:
        raise ComparisonInputError(
            f"{folder / RELEASE_MANIFEST_FILENAME} names no build."
        )
    if release_manifest.get("release") != release:
        raise ComparisonInputError(
            f"{build} belongs to release {release_manifest.get('release')!r}, "
            f"not {release!r}."
        )
    if build_manifest.get("build") not in (None, build):
        raise ComparisonInputError(
            f"{folder}: the build manifest names {build_manifest.get('build')!r} "
            f"and the release manifest {build!r}."
        )
    recorded = [
        ((release_manifest.get("calibration_diagnostics") or {}).get("sha256")),
        (
            (release_manifest.get("artifacts") or {}).get("calibration_diagnostics")
            or {}
        ).get("sha256"),
    ]
    recorded = [value for value in recorded if value]
    if not recorded:
        raise ComparisonInputError(
            f"The release manifest of {build} records no calibration diagnostics digest."
        )
    if any(value != diagnostics_sha256 for value in recorded):
        raise ComparisonInputError(
            f"{folder / DIAGNOSTICS_FILENAME} has SHA-256 {diagnostics_sha256}, "
            f"but the release manifest of {build} records {sorted(set(recorded))}."
        )
    rows = diagnostics.get("targets")
    if not isinstance(rows, list) or not rows:
        raise ComparisonInputError(f"The diagnostics of {build} store no target rows.")
    local_check_results: Mapping[str, Any] = {}
    if read_local_check_results and (folder / CHECK_RESULTS_FILENAME).is_file():
        local_check_results = _read_local_check_results(
            folder / CHECK_RESULTS_FILENAME, str(build)
        )
    return LoadedBuild(
        build=str(build),
        diagnostics=diagnostics,
        diagnostics_sha256=diagnostics_sha256,
        build_manifest=build_manifest,
        release_manifest=release_manifest,
        run_identity=run_identity,
        local_check_results=local_check_results,
        specs=tuple(target_spec(row) for row in rows),
    )


def load_build_pair(
    candidate_folder: Path,
    reference_folder: Path,
    *,
    release: str,
    read_local_check_results: bool = True,
) -> tuple[LoadedBuild, LoadedBuild]:
    """Both builds, read and checked by :func:`load_build`.

    Raises:
        ComparisonInputError: If :func:`load_build` refuses a folder, or both
            folders hold one build.
    """

    candidate = load_build(
        candidate_folder,
        release=release,
        read_local_check_results=read_local_check_results,
    )
    reference = load_build(
        reference_folder,
        release=release,
        read_local_check_results=read_local_check_results,
    )
    if candidate.build == reference.build:
        raise ComparisonInputError(
            f"The candidate and the reference are both {candidate.build}."
        )
    return candidate, reference


# ---------------------------------------------------------------------------
# Level, area and the declared target set
# ---------------------------------------------------------------------------


def _code(value: Any, width: int) -> str | None:
    if value is None or value == "":
        return None
    return str(value).zfill(width)


def target_area(spec: TargetSpec, level: str) -> tuple[str | None, str | None]:
    """``(area, parent area)`` of a US target: its place and its state."""

    metadata = spec.metadata
    state = _code(metadata.get("state_fips"), 2)
    if level == COUNTY:
        county = _code(metadata.get("county_fips"), 5)
        return county, state or (county[:2] if county else None)
    if level == CONGRESSIONAL_DISTRICT:
        if spec.name.startswith("pop_cd_"):
            district = spec.name.removeprefix("pop_cd_")
        else:
            district = _code(metadata.get("congressional_district_geoid"), 4)
        return district, state or (district[:2] if district else None)
    if level == STATE:
        if state is None and spec.name.startswith("pop_state_"):
            state = spec.name.removeprefix("pop_state_")
        return state, state
    return None, None


def is_unmarked_ladder_total(spec: TargetSpec) -> bool:
    """Whether ``spec`` is a population total stored without its role.

    Builds made before the compile made the population rows (microcosm#1760)
    stored each area's total population from the ladder (``pop_state_SS``,
    ``pop_cd_SSDD`` and ``pop_county_SSCCC``) with no Ledger metadata and no
    ``target_role``, and their mode kept these rows by a built entry. The
    clauses that keep population totals now test ``target_role:
    population_total``.
    """

    return (
        spec.family == POPULATION_FAMILY
        and _TARGET_ROLE_KEY not in spec.metadata
        and _LEDGER_ROW_KEY not in spec.metadata
        and spec.name.startswith(_LADDER_POPULATION_PREFIXES)
    )


def declared_reading(spec: TargetSpec) -> TargetSpec:
    """``spec`` as the declared clauses test it.

    A population total stored without its role
    (:func:`is_unmarked_ladder_total`) is tested as ``target_role:
    population_total``, the role that names an area's total population;
    every other spec is tested as stored.
    """

    if not is_unmarked_ladder_total(spec):
        return spec
    return replace(
        spec,
        metadata=MappingProxyType(
            {**spec.metadata, _TARGET_ROLE_KEY: POPULATION_TOTAL_ROLE}
        ),
    )


def is_congressional_district_row(spec: TargetSpec) -> bool:
    """The national ``congressional_district`` predicate on a stored row.

    The national tool binds the predicate to
    ``microcosm.data.us_critical_targets.is_congressional_district_target``
    on each spec's row name (``name@period``) and metadata
    (``_target_is_congressional_district``); this binds it the same way.
    """

    from microcosm.data.us_critical_targets import is_congressional_district_target

    return is_congressional_district_target(f"{spec.name}@{spec.period}", spec.metadata)


class BlockingMembership:
    """Which clause of one declared mode keeps a stored row.

    A row a compiled clause accepts (as :func:`declared_reading` gives it) is
    ``compiled:<clause id>``; no clause accepting it, the row is outside the
    blocking subset. ``predicates`` are the named country predicates that
    the mode's excluding clauses name (``exclude``); a clause that excludes
    by a predicate not given is refused.
    """

    def __init__(
        self,
        declaration: Any,
        *,
        predicates: Mapping[str, Callable[[Any], bool]] | None = None,
    ) -> None:
        from microcosm.calibrate.target_sets import clause_predicate

        predicates = dict(predicates or {})
        if declaration.built:
            raise ComparisonInputError(
                f"{declaration.product}/{declaration.mode} declares built rows "
                f"{[entry.built_id for entry in declaration.built]}; this tool "
                "tests stored rows against compiled clauses only."
            )
        for clause in declaration.compiled:
            missing = [name for name in clause.exclude if name not in predicates]
            if missing:
                raise ComparisonInputError(
                    f"{declaration.product}/{declaration.mode} clause "
                    f"{clause.clause_id!r} excludes by {missing}; stored "
                    "rows cannot be tested by those predicates here."
                )
        self.declaration = declaration
        self.predicates = predicates
        self._accepts = [
            (
                clause.clause_id,
                clause_predicate(declaration, clause.clause_id, predicates=predicates),
            )
            for clause in declaration.compiled
        ]

    def clause_of(self, spec: TargetSpec) -> str | None:
        tested = declared_reading(spec)
        for clause_id, accepts in self._accepts:
            if accepts(tested):
                return f"compiled:{clause_id}"
        return None

    def describe(self) -> dict[str, Any]:
        declaration = self.declaration
        description = {
            "country": declaration.country,
            "product": declaration.product,
            "mode": declaration.mode,
            "source": "us/spec/target_sets.yaml",
            "description": declaration.description,
            "compiled_clauses": list(declaration.clause_ids),
            "membership_rule": (
                "compiled:<clause> when a compiled clause accepts the row, else "
                "outside; a ladder population total stored without target_role "
                "(by a build made before microcosm#1760) is "
                f"tested as target_role {POPULATION_TOTAL_ROLE}"
            ),
        }
        if self.predicates:
            description["predicates"] = {
                name: f"{function.__module__}.{function.__qualname__}"
                for name, function in sorted(self.predicates.items())
            }
        return description

    def rows_by_clause(
        self, rows_by_side: Mapping[str, Sequence[StoredTarget]]
    ) -> dict[str, Any]:
        """Each build's rows by clause, and the declared clauses neither uses.

        A clause that a build's options turned off (for example the ``age``
        clause without ``--families age``) has no rows.
        """

        declared = [f"compiled:{clause}" for clause in self.declaration.clause_ids]
        used: set[str] = set()
        counts = {}
        for side, rows in rows_by_side.items():
            counter = Counter(row.blocking_clause or "outside" for row in rows)
            counts[side] = dict(sorted(counter.items()))
            used.update(counter)
        return {
            **counts,
            "declared_without_rows": [entry for entry in declared if entry not in used],
        }


# ---------------------------------------------------------------------------
# The release's weight rule
# ---------------------------------------------------------------------------


def _needs_county_mapping(specs: Iterable[TargetSpec], level_of: Any) -> bool:
    return any(
        level_of(spec) == COUNTY or spec.family == ACS_HOUSEHOLDS_FAMILY
        for spec in specs
    )


def release_row_mapping(specs: Sequence[TargetSpec], level_of: Any) -> Any:
    """The local release's row mapping for these rows, as its builds choose it."""

    from microcosm.build.us_runtime import target_loss_weights as weighting

    if _needs_county_mapping(specs, level_of):
        return weighting.us_acs_local_county_loss_row_mapping(specs)
    return weighting.US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING


def release_loss_weights(
    specs: Sequence[TargetSpec],
    level_of: Any,
    *,
    rule: str | None = None,
    family_multipliers: Mapping[str, float] | None = None,
) -> tuple[np.ndarray, str]:
    """The local release's weights for ``specs`` and the mapping's id."""

    from microcosm.build.us_runtime import target_loss_weights as weighting

    mapping = release_row_mapping(specs, level_of)
    weights = weighting.target_loss_weights(
        specs,
        family_multipliers or None,
        row_mapping=mapping,
        rule=weighting.acs_local_target_weight_rule(
            rule or weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULE
        ),
    )
    return np.asarray(weights, dtype=np.float64), mapping.mapping_id


def recorded_weight_rule(target_loss: Mapping[str, Any]) -> str | None:
    """The weight rule a build asked for by name, or ``None`` for the default.

    A build run with another declared rule (``--target-weight-rule``) records
    the rule's name as its ``weighting`` and the rule itself as ``rule``; a
    default build records neither.
    """

    if target_loss.get("rule") is None:
        return None
    return str(target_loss.get("weighting"))


def own_weights_check(build: LoadedBuild, level_of: Any) -> dict[str, Any]:
    """Recompute a build's weights over its whole surface and compare digests.

    ``reproduced`` is ``None`` for a build that recorded no digest: there is
    nothing to compare with.
    """

    from microcosm.build.us_runtime import target_loss_weights as weighting

    target_loss = build.target_loss
    recorded_digest = target_loss.get("weights_sha256")
    recorded_rule = recorded_weight_rule(target_loss)
    rule = recorded_rule or weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULE
    rule_entries = {"rule": rule, "rule_recorded": recorded_rule is not None}
    names = [str(row["name"]) for row in build.rows]
    try:
        weights, mapping_id = release_loss_weights(
            build.specs,
            level_of,
            rule=rule,
            family_multipliers=target_loss.get("family_multipliers") or None,
        )
    except ValueError as error:
        return {
            "reproduced": None if recorded_digest is None else False,
            **rule_entries,
            "error": str(error),
        }
    if build.net_income_scale:
        # The release raised the weights of these rows by the square root of
        # the rise in their scale before it took the digest.
        rule_entries["net_income_scale_rows"] = build.net_income_scale.get("rows")
        recorded = (build.diagnostics.get("build") or {}).get("net_income_scale") or {}
        listed = [
            (index, recorded["rows"][spec.name])
            for index, spec in enumerate(build.specs)
            if spec.name in recorded.get("rows", ())
        ]
        weights = np.array(weights, dtype=np.float64)
        weights[[index for index, _row in listed]] *= np.sqrt(
            np.asarray([row["scale"] for _index, row in listed], dtype=np.float64)
            / np.asarray(
                [row["default_scale"] for _index, row in listed], dtype=np.float64
            )
        )
    digest = weighting.target_loss_weights_sha256(names, weights)
    stored = np.asarray(
        [row.get("target_loss_weight", math.nan) for row in build.rows],
        dtype=np.float64,
    )
    return {
        **rule_entries,
        "recorded_row_mapping": target_loss.get("row_mapping"),
        "row_mapping": mapping_id,
        "recorded_weights_sha256": recorded_digest,
        "weights_sha256": digest,
        "reproduced": None if recorded_digest is None else digest == recorded_digest,
        # With caps by level, or a cap for the net income rows alone, the rows
        # store the weights of the solver's one-cap equivalent, which are not
        # the release rule's.
        "max_abs_difference_from_stored_row_weights": (
            float(np.max(np.abs(weights - stored)))
            if np.isfinite(stored).all()
            and not build.loss_caps_by_level
            and build.net_income_cap is None
            else None
        ),
    }


class SpecYardstick:
    """A release's weight rule over the compared rows, from each build's copy.

    ``weigh`` weighs the candidate's specs of the compared rows and the
    reference's, records whether the two give the same weights, and returns
    the candidate's; ``describe`` then names the rule for the scorecard. A
    release's yardstick says how it weighs specs (:meth:`_weights`, the
    weights and the row mapping's id) and names its rule
    (:meth:`_rule_description`).
    """

    def __init__(
        self,
        candidate: Mapping[tuple[str, Any], TargetSpec],
        reference: Mapping[tuple[str, Any], TargetSpec],
    ) -> None:
        self._candidate = candidate
        self._reference = reference
        self._description: dict[str, Any] | None = None

    def _weights(self, specs: Sequence[TargetSpec]) -> tuple[np.ndarray, str | None]:
        raise NotImplementedError

    def _rule_description(self, mapping_id: str | None) -> dict[str, Any]:
        raise NotImplementedError

    def weigh(self, rows: Sequence[StoredTarget]) -> np.ndarray:
        from microcosm.build.us_runtime import target_loss_weights as weighting

        candidate = [self._candidate[row.key] for row in rows]
        reference = [self._reference[row.key] for row in rows]
        weights, mapping_id = self._weights(candidate)
        reference_weights, reference_mapping_id = self._weights(reference)
        difference = float(np.max(np.abs(weights - reference_weights)))
        names = [f"{spec.name}@{spec.period}" for spec in candidate]
        self._description = {
            **self._rule_description(mapping_id),
            "rows": len(rows),
            "weights_sha256": weighting.target_loss_weights_sha256(names, weights),
            "reference_rows_row_mapping": reference_mapping_id,
            "same_weights_from_reference_rows": bool(
                difference <= 1e-12 and reference_mapping_id == mapping_id
            ),
            "max_abs_difference_from_reference_rows": difference,
        }
        return weights

    def describe(self) -> dict[str, Any]:
        if self._description is None:
            raise RuntimeError("The yardstick has weighed no rows yet.")
        return self._description


class Yardstick(SpecYardstick):
    """The local-area release's rule over the compared rows, from each
    build's copy."""

    def __init__(
        self,
        candidate: Mapping[tuple[str, Any], TargetSpec],
        reference: Mapping[tuple[str, Any], TargetSpec],
        level_of: Any,
    ) -> None:
        super().__init__(candidate, reference)
        self._level_of = level_of

    def _weights(self, specs: Sequence[TargetSpec]) -> tuple[np.ndarray, str]:
        return release_loss_weights(specs, self._level_of)

    def _rule_description(self, mapping_id: str | None) -> dict[str, Any]:
        from microcosm.build.us_runtime import target_loss_weights as weighting

        return {
            "name": "the US local-area release's own target-loss weights",
            "function": (
                "tools/us_acs_local_county_surface.target_loss_weights"
                if mapping_id
                != weighting.US_ACS_LOCAL_TARGET_LOSS_ROW_MAPPING.mapping_id
                else "microcosm.build.us_runtime.target_loss_weights."
                "us_acs_local_target_loss_weights"
            ),
            "rule": weighting.US_ACS_LOCAL_TARGET_WEIGHT_RULE,
            "weighting": weighting.US_FISCAL_TARGET_LOSS_WEIGHTING,
            "row_mapping": mapping_id,
            "family_multipliers": {},
        }


class NationalYardstick(SpecYardstick):
    """The national release's rule over the compared rows, from each build's
    copy: :func:`~microcosm.build.us_runtime.target_loss_weights.target_loss_weights`
    with its defaults, the national mapping and rule, and no multipliers."""

    def _weights(self, specs: Sequence[TargetSpec]) -> tuple[np.ndarray, str]:
        from microcosm.build.us_runtime import target_loss_weights as weighting

        weights = weighting.target_loss_weights(specs)
        return (
            np.asarray(weights, dtype=np.float64),
            weighting.US_FISCAL_TARGET_LOSS_ROW_MAPPING.mapping_id,
        )

    def _rule_description(self, mapping_id: str | None) -> dict[str, Any]:
        from microcosm.build.us_runtime import target_loss_weights as weighting

        return {
            "name": "the US national release's own target-loss weights",
            "function": "microcosm.build.us_runtime.target_loss_weights."
            "target_loss_weights",
            "rule": weighting.US_FISCAL_TARGET_WEIGHT_RULE.name,
            "weighting": weighting.US_FISCAL_TARGET_LOSS_WEIGHTING,
            "row_mapping": mapping_id,
            "family_multipliers": {},
        }


# ---------------------------------------------------------------------------
# Rows, reports and identity
# ---------------------------------------------------------------------------


def target_group(spec: TargetSpec) -> str | None:
    """The row's Ledger measure, for a breakdown within its family.

    The ladder's population rows (``pop_state_SS``, ``pop_cd_SSDD``,
    ``pop_county_SSCCC``) carry no Ledger measure: each is its area's total
    population.
    """

    measure = spec.metadata.get("source_measure_id")
    if measure:
        return str(measure)
    if spec.family == POPULATION_FAMILY:
        return POPULATION_GROUP
    return None


def stored_targets(
    build: LoadedBuild,
    level_of: Any,
    membership: BlockingMembership,
    *,
    row_mapping: Any | None = None,
) -> tuple[list[StoredTarget], dict[tuple[str, Any], TargetSpec], int]:
    """The build's rows for the core, its specs by key, and how many stored
    relative errors disagree with the ones recomputed from target and estimate.

    Each row's basis is the one ``row_mapping`` gives it; by default the local
    release's mapping for the build's rows (:func:`release_row_mapping`).
    """

    mapping = row_mapping
    if mapping is None:
        try:
            mapping = release_row_mapping(build.specs, level_of)
        except ValueError:
            mapping = None
    targets: list[StoredTarget] = []
    specs: dict[tuple[str, Any], TargetSpec] = {}
    mismatches = 0
    for row, spec in zip(build.rows, build.specs, strict=True):
        level = level_of(spec)
        area, parent = target_area(spec, level)
        estimate = float(row["final_estimate"])
        recorded = row.get("relative_error")
        if recorded is not None and not math.isclose(
            float(recorded),
            signed_relative_error(spec.value, estimate),
            rel_tol=1e-9,
            abs_tol=1e-12,
        ):
            mismatches += 1
        basis = None
        if mapping is not None:
            try:
                basis = mapping.value_basis(spec)
            except ValueError:
                basis = None
        target = StoredTarget(
            name=spec.name,
            period=spec.period,
            family=spec.family,
            level=level,
            area=area,
            parent_area=parent,
            target=spec.value,
            estimate=estimate,
            basis=basis,
            blocking_clause=membership.clause_of(spec),
            group=target_group(spec),
        )
        targets.append(target)
        specs[target.key] = spec
    return targets, specs, mismatches


def _district_ess_outcome(build: LoadedBuild) -> Mapping[str, Any] | None:
    for part in build.local_check_results.get("parts") or ():
        for stage in part.get("stages") or ():
            if stage.get("stage") != DISTRICT_ESS_STAGE:
                continue
            for outcome in stage.get("outcomes") or ():
                if outcome.get("entry") == DISTRICT_ESS_ENTRY:
                    return outcome
    return None


def read_area_effective_sample_size(
    build: LoadedBuild,
) -> tuple[AreaEffectiveSampleSize | None, str | None]:
    """The build's effective sample size by area, or why it has none.

    The sizes are the calibrated side of the ``effective_sample_size`` detail
    of entry ``us_local_district_ess_collapse``'s outcome (stage
    ``local.district_ess_collapse``) in the ``local`` part of the build's
    check results file: state
    FIPS and four-digit district codes to the Kish effective sample size of
    the calibrated household-row weights in each. Returns ``(sizes, None)``,
    or ``(None, reason)`` when the folder holds no check results file, the
    file holds no ``local`` part or no such outcome, or the outcome's details
    record no sizes.
    """

    if not build.local_check_results:
        return None, f"its folder holds no {CHECK_RESULTS_FILENAME}"
    if not build.local_check_results.get("parts"):
        return None, f"its {CHECK_RESULTS_FILENAME} holds no {LOCAL_PART!r} part"
    outcome = _district_ess_outcome(build)
    if outcome is None:
        return None, (
            f"its {CHECK_RESULTS_FILENAME} holds no outcome of entry "
            f"{DISTRICT_ESS_ENTRY} in stage {DISTRICT_ESS_STAGE}"
        )
    detail = (outcome.get("details") or {}).get(EFFECTIVE_SAMPLE_SIZE_DETAIL)
    if not isinstance(detail, Mapping):
        return None, (
            f"the {outcome.get('status')} outcome of entry {DISTRICT_ESS_ENTRY} "
            f"in its {CHECK_RESULTS_FILENAME} has no "
            f"{EFFECTIVE_SAMPLE_SIZE_DETAIL} in its details"
        )
    calibrated = detail.get("calibrated") or {}
    by_level = {}
    for key, level, width in _ESS_LEVELS:
        values = calibrated.get(key) if isinstance(calibrated, Mapping) else None
        if isinstance(values, Mapping) and values:
            by_level[level] = {
                str(code).zfill(width): float(value) for code, value in values.items()
            }
    if not by_level:
        return None, (
            f"the {EFFECTIVE_SAMPLE_SIZE_DETAIL} of entry {DISTRICT_ESS_ENTRY} in "
            f"its {CHECK_RESULTS_FILENAME} records no calibrated effective "
            "sample size by state or by district"
        )
    return (
        AreaEffectiveSampleSize(
            basis=ESS_BASIS,
            by_level=by_level,
            source=(
                f"{CHECK_RESULTS_FILENAME} entry {DISTRICT_ESS_ENTRY} "
                f"details.{EFFECTIVE_SAMPLE_SIZE_DETAIL}.calibrated"
            ),
        ),
        None,
    )


def area_effective_sample_size(build: LoadedBuild) -> AreaEffectiveSampleSize | None:
    """The build's effective sample size by area, or ``None``
    (:func:`read_area_effective_sample_size`)."""

    return read_area_effective_sample_size(build)[0]


def _calibrated_effective_sample_size_rows(build: LoadedBuild) -> Any:
    outcome = _district_ess_outcome(build) or {}
    detail = (outcome.get("details") or {}).get(EFFECTIVE_SAMPLE_SIZE_DETAIL)
    calibrated = detail.get("calibrated") if isinstance(detail, Mapping) else None
    if not isinstance(calibrated, Mapping):
        return None
    return calibrated.get("effective_sample_size_rows")


def _family_of_name(name: str | None, families: Mapping[str, str | None]) -> str | None:
    if not name:
        return None
    if name in families:
        return families[name]
    if name.startswith("irs_soi."):
        return "irs_soi"
    if name.startswith("acs_households_"):
        return ACS_HOUSEHOLDS_FAMILY
    if name.startswith("pop_"):
        return POPULATION_FAMILY
    return None


def _number(value: Any) -> float | None:
    return None if value is None else float(value)


def county_held_out(summary_path: Path, build: LoadedBuild) -> HeldOutResults:
    """The held-out county rows of a checkpoint ``calibration_summary.json``.

    Raises:
        ComparisonInputError: If the summary does not record the build's
            diagnostics digest, so it is not this build's checkpoint.
    """

    summary, summary_sha256 = _read_json(Path(summary_path))
    recorded = (summary.get("calibration_diagnostics") or {}).get("sha256")
    if recorded != build.diagnostics_sha256:
        raise ComparisonInputError(
            f"{Path(summary_path).name} records calibration diagnostics "
            f"{recorded!r}, not {build.build}'s {build.diagnostics_sha256}: it is "
            "not this build's checkpoint summary."
        )
    holdout = summary.get("county_holdout") or {}
    families = {spec.name: spec.family for spec in build.specs}
    targets = []
    for row in holdout.get("targets") or []:
        county = _code(row.get("county_fips"), 5)
        name = str(row["name"])
        parent_name = name.split("__", 1)[1] if "__" in name else None
        targets.append(
            HeldOutTarget(
                name=name,
                level=COUNTY,
                area=county,
                parent_area=county[:2] if county else None,
                family=_family_of_name(parent_name, families),
                target=float(row["target"]),
                calibrated=float(row["calibrated"]),
                baseline=_number(row.get("pro_rata")),
                design=_number(row.get("design")),
            )
        )
    return HeldOutResults(
        targets=tuple(targets),
        baseline=holdout.get("baseline"),
        source=(
            f"{Path(summary_path).name} county_holdout (file SHA-256 "
            f"{summary_sha256[:12]}; it records this build's diagnostics SHA-256)"
        ),
    )


def release_record_check(
    path: Path, *, release: str, candidate: str, reference: str
) -> dict[str, Any]:
    """Both builds offered by the release record; whether the reference is current.

    Raises:
        ComparisonInputError: If the record does not list a build or lists it
            as withdrawn.
    """

    from microcosm.data.releases_record import build_refusal, parse_releases_record

    data = Path(path).read_bytes()
    try:
        record = parse_releases_record(data)
    except ValueError as error:
        raise ComparisonInputError(
            f"{Path(path).name} is not a releases record the writer accepts: {error}."
        ) from None
    refusals = {
        side: build_refusal(record, release=release, build=build)
        for side, build in (("candidate", candidate), ("reference", reference))
    }
    refused = {side: reason for side, reason in refusals.items() if reason}
    if refused:
        raise ComparisonInputError(
            "; ".join(
                f"the {side}: {reason}" for side, reason in sorted(refused.items())
            )
        )
    entry = record.releases[release]
    return {
        "source": Path(path).name,
        "sha256": hashlib.sha256(data).hexdigest(),
        "release_role": entry.role,
        "current_build": entry.current,
        "reference_is_current": entry.current == reference,
        "candidate_is_current": entry.current == candidate,
        "listed_builds": len(entry.builds),
        "withdrawn_builds": sum(
            1 for listed in entry.builds.values() if listed.withdrawn
        ),
    }


#: The release manifest's artifact key of the dataset file starts with one of
#: these (``populace_us_2024_acs_local`` before the rename, then
#: ``microcosm_us_2024_acs_local``).
_DATASET_ARTIFACT_PREFIXES = ("populace_", "microcosm_")


def _dataset_sha256(release_manifest: Mapping[str, Any]) -> str | None:
    for key, value in sorted((release_manifest.get("artifacts") or {}).items()):
        if key.startswith(_DATASET_ARTIFACT_PREFIXES) and isinstance(value, Mapping):
            return value.get("sha256")
    return None


def build_identity(
    build: LoadedBuild, *, own_weights: Mapping[str, Any], mismatches: int
) -> dict[str, Any]:
    """The JSON-safe record of what a local-area build is, for the scorecard."""

    manifest = build.build_manifest
    run_identity = build.run_identity or manifest.get("run_identity") or {}
    county_facts = run_identity.get("county_facts") or {}
    surface = build.diagnostics.get("target_surface") or {}
    runtime = manifest.get("runtime") or {}
    feed = run_identity.get("feed")
    options = build.options
    return {
        "release": build.release_manifest.get("release"),
        "build": build.build,
        "commit": manifest.get("build_sha"),
        "built_at": build.release_manifest.get("built_at"),
        "policyengine_us": runtime.get("policyengine_us"),
        "policyengine_core": runtime.get("policyengine_core"),
        "calibration_diagnostics_sha256": build.diagnostics_sha256,
        "calibration_diagnostics_schema_version": build.diagnostics.get(
            "schema_version"
        ),
        "dataset_sha256": _dataset_sha256(build.release_manifest),
        "feed": Path(str(feed)).name if feed else None,
        "feed_sha256": run_identity.get("feed_sha256"),
        "county_facts_sha256": county_facts.get("facts_sha256"),
        "county_facts_source_commit": (county_facts.get("pin") or {}).get(
            "source_commit"
        ),
        "target_registry_sha256": run_identity.get("target_registry_sha256"),
        "ladder_sha256": run_identity.get("ladder_sha256"),
        "target_surface_sha256": surface.get("sha256"),
        "target_values_sha256": surface.get("values_sha256"),
        "soi_mode": options.get("soi_mode"),
        "geographies": options.get("geographies"),
        "families": options.get("families"),
        "households": surface.get("n_records"),
        "targets": len(build.specs),
        "own_loss_cap": build.loss_cap,
        "own_loss_caps_by_level": (
            None if build.loss_cap is None else build.loss_caps_by_level
        ),
        "own_row_mapping": build.target_loss.get("row_mapping"),
        "own_weights_sha256": build.target_loss.get("weights_sha256"),
        "own_final_loss": build.diagnostics.get("final_loss"),
        "own_fraction_within_10pct": build.diagnostics.get("fraction_within_10pct"),
        "calibrated_effective_sample_size_rows": (
            _calibrated_effective_sample_size_rows(build)
        ),
        "own_weights_reproduced": own_weights.get("reproduced"),
        "stored_relative_error_mismatches": mismatches,
        "own_weights_check": dict(own_weights),
    }


_IDENTITY_FIELDS = (
    "release",
    "policyengine_us",
    "policyengine_core",
    "feed_sha256",
    "county_facts_sha256",
    "target_registry_sha256",
    "ladder_sha256",
    "soi_mode",
    "geographies",
    "families",
    "own_loss_cap",
    "own_loss_caps_by_level",
    "own_row_mapping",
)


def identity_comparison(
    candidate: Mapping[str, Any],
    reference: Mapping[str, Any],
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    """Which identity fields the builds share, and whether shared targets match."""

    fields = {}
    for name in _IDENTITY_FIELDS:
        left, right = candidate.get(name), reference.get(name)
        fields[name] = {
            "candidate": left,
            "reference": right,
            "same": None if left is None or right is None else left == right,
        }
    left_out = payload["surface"]["left_out"]
    shared = payload["surface"]["shared_names"]
    # A row set aside because the builds disagree on its identity is counted
    # by its values too: the core records whether they match.
    set_aside = [
        row for row in left_out["rows"] if row["reason"] == LEFT_OUT_IDENTITY_DIFFERS
    ]
    differing = left_out["by_reason"].get(LEFT_OUT_TARGET_VALUE_DIFFERS, 0) + sum(
        not row["target_values_match"] for row in set_aside
    )
    return {
        "fields": fields,
        "shared_target_names": shared,
        "shared_targets_with_equal_values": shared - differing,
        "shared_targets_with_different_values": differing,
        "shared_targets_set_aside_for_identity": len(set_aside),
        "target_values_match": differing == 0,
    }


def _cap_text(build: LoadedBuild) -> str:
    """A build's own loss caps for a sentence; a build may record none."""

    cap = "not recorded" if build.loss_cap is None else f"{build.loss_cap:g}"
    others = [
        f"{level_cap:g} for {level} rows"
        for level, level_cap in build.loss_caps_by_level.items()
    ]
    if build.net_income_cap is not None:
        others.append(f"{build.net_income_cap:g} for {_net_income_text(build)}")
    return f"{cap} ({', '.join(others)})" if others else cap


def _declared_caps(build: LoadedBuild) -> tuple[Any, ...]:
    """A build's own loss caps and the rows each one holds for."""

    cap = build.net_income_cap
    rows = None if cap is None else _net_income_text(build)
    return (build.loss_cap, build.loss_caps_by_level, cap, rows)


def _net_income_names(build: LoadedBuild) -> frozenset[str] | None:
    """The names of a build's listed net income rows, where it recorded them."""

    recorded = (build.diagnostics.get("build") or {}).get("net_income_scale") or {}
    return frozenset(recorded.get("rows") or ()) or None


def _other_net_income_rows(candidate: LoadedBuild, reference: LoadedBuild) -> bool:
    """Whether two builds list as many rows of one kind, but not the same ones.

    Only builds whose manifests both declare the option can: without it, a
    build lists no rows, whatever its diagnostics name.
    """

    if not (candidate.net_income_scale and reference.net_income_scale):
        return False
    names = _net_income_names(candidate), _net_income_names(reference)
    return (
        None not in names
        and names[0] != names[1]
        and _net_income_text(candidate) == _net_income_text(reference)
    )


def _net_income_text(build: LoadedBuild) -> str:
    """The state totals measured against gains plus losses, for a sentence."""

    scale = build.net_income_scale
    if not scale:
        return "no rows"
    kinds = {"rental": "state rental", "net_income": "state net income"}
    kind = kinds.get(str(scale.get("rows")), str(scale.get("rows")))
    return f"{scale.get('n_rows')} {kind} rows"


def _engine_and_level_limits(
    candidate: LoadedBuild,
    reference: LoadedBuild,
    candidate_rows: Sequence[StoredTarget],
    reference_rows: Sequence[StoredTarget],
) -> list[str]:
    limits = []
    if candidate.engine != reference.engine:
        limits.append(
            f"The builds ran different engines (policyengine-us {reference.engine} "
            f"for the reference, {candidate.engine} for the candidate)."
        )
    return limits + _level_limits(candidate_rows, reference_rows)


def _level_limits(
    candidate_rows: Sequence[StoredTarget], reference_rows: Sequence[StoredTarget]
) -> list[str]:
    limits = []
    candidate_levels = Counter(row.level for row in candidate_rows)
    reference_levels = Counter(row.level for row in reference_rows)
    for level in sorted(set(candidate_levels) - set(reference_levels)):
        limits.append(
            f"The reference has no rows at level {level}: the candidate's "
            f"{candidate_levels[level]:,} rows there are not compared."
        )
    for level in sorted(set(reference_levels) - set(candidate_levels)):
        limits.append(
            f"The candidate has no rows at level {level}: the reference's "
            f"{reference_levels[level]:,} rows there are not compared."
        )
    return limits


def adapter_limits(
    candidate: LoadedBuild,
    reference: LoadedBuild,
    candidate_rows: Sequence[StoredTarget],
    reference_rows: Sequence[StoredTarget],
    record: Mapping[str, Any] | None,
) -> list[str]:
    """What this pair of local-area builds keeps the comparison from showing."""

    limits = []
    if candidate.engine != reference.engine:
        limits.append(
            f"The builds ran different engines (policyengine-us {reference.engine} "
            f"for the reference, {candidate.engine} for the candidate)."
        )
    for side, build in (("reference", reference), ("candidate", candidate)):
        if not (build.run_identity or {}).get("feed_sha256"):
            limits.append(
                f"The {side} build records no feed digest, so the feed its targets "
                "came from cannot be named; shared targets are matched on their "
                "values row by row instead."
            )
    limits += _level_limits(candidate_rows, reference_rows)
    district_families = {
        row.family
        for row in (*candidate_rows, *reference_rows)
        if row.level == CONGRESSIONAL_DISTRICT
    }
    if district_families == {POPULATION_FAMILY}:
        limits.append(
            "Neither build has district rows other than the population totals, so "
            "the district comparison is of population totals only."
        )
    differences = []
    other_rows = _other_net_income_rows(candidate, reference)
    if _declared_caps(candidate) != _declared_caps(reference):
        differences.append(
            f"loss caps (reference {_cap_text(reference)}, candidate "
            f"{_cap_text(candidate)})"
        )
    measured = [_net_income_text(build) for build in (reference, candidate)]
    if other_rows:
        capped = "" if candidate.net_income_cap is None else " and caps"
        differences.append(
            f"loss scales{capped} (both list {measured[0]}, but not the same ones)"
        )
    elif measured[0] != measured[1]:
        differences.append(
            f"loss scales (gains plus losses instead of the target for {measured[0]} "
            f"in the reference, for {measured[1]} in the candidate)"
        )
    mappings = [
        build.target_loss.get("row_mapping") or "not recorded"
        for build in (reference, candidate)
    ]
    if mappings[0] != mappings[1]:
        differences.append(
            f"row mappings (reference {mappings[0]}, candidate {mappings[1]})"
        )
    if differences:
        limits.append(
            f"The builds calibrated under different {' and '.join(differences)}, so "
            "their own recorded losses are not comparable; the yardstick scores "
            "both under one cap and one weighting."
        )
    if record is not None and not record["reference_is_current"]:
        limits.append(
            f"The reference is not the release's current build "
            f"({record['current_build']})."
        )
    return limits


def state_labels(build: LoadedBuild, level_of: Any) -> dict[str, str]:
    """``"<state FIPS> <state name>"`` by state FIPS, from the build's state
    rows that name their state (``ledger_geography_name``), for the
    scorecard's breakdown by parent area."""

    labels: dict[str, str] = {}
    for spec in build.specs:
        name = spec.metadata.get("ledger_geography_name")
        if level_of(spec) == STATE and isinstance(name, str):
            area, _ = target_area(spec, STATE)
            if area:
                labels.setdefault(area, f"{area} {name}")
    return labels


def _sensitivity_caps(
    builds: Iterable[LoadedBuild], loss_cap: float, *, by_level: bool = True
) -> tuple[float, ...]:
    """Each other cap the builds calibrated with, sorted."""

    return tuple(
        sorted(
            {
                cap
                for build in builds
                for cap in (
                    build.loss_cap,
                    *(build.loss_caps_by_level.values() if by_level else ()),
                    *((build.net_income_cap,) if by_level else ()),
                )
                if cap is not None and cap != loss_cap
            }
        )
    )


# ---------------------------------------------------------------------------
# The readers
# ---------------------------------------------------------------------------


def us_local_area_comparison_inputs(
    candidate_folder: Path,
    reference_folder: Path,
    *,
    release: str = RELEASE,
    candidate_summary: Path | None = None,
    reference_summary: Path | None = None,
    releases_json: Path | None = None,
    blocking_mode: str | None = None,
    loss_cap: float = DEFAULT_LOSS_CAP,
    sensitivity_caps: Sequence[float] | None = None,
    extra_limits: Sequence[str] = (),
    candidate_local_part: Mapping[str, Any] | None = None,
) -> StoredComparisonInputs:
    """:func:`compare_stored_builds`' arguments for two local-area builds.

    ``candidate_folder`` and ``reference_folder`` are two build folders of
    ``release`` (the module docstring says what is read). The other arguments
    are the comparison tool's options: a checkpoint ``calibration_summary.json``
    of either build for its held-out county rows; the Hub's
    ``releases.json``, in which both builds must be listed and not withdrawn;
    the local mode whose declared target set is the blocking subset (by
    default the candidate's recorded ``--soi-mode``); the yardstick's cap;
    the other caps to report (by default each build's own caps other than
    ``loss_cap``); and statements to add under ``limits``.

    ``run_metadata`` records the release, the blocking mode and where it came
    from, each build's rows by clause, the population totals stored without a
    role, the release record's check, each build's own-weights check and the
    state labels (``parent_area_labels``) for a breakdown by state.

    ``candidate_local_part`` is the candidate's ``local`` part (a
    ``PartResultV1`` object as JSON), read for the candidate's effective
    sample sizes in place of its folder's check results file: the build
    verification command (3.1 · 1) compares a build whose folder holds none
    yet. The reference's sizes are still read from its folder.

    Raises:
        ComparisonInputError: If a folder cannot be read as a build of
            ``release``, both are one build, a summary is not its build's,
            the release record refuses a build, the blocking mode is not
            declared, or ``candidate_local_part`` is not a ``local`` part.
    """

    from microcosm.build.us_runtime.target_sets import us_target_set_declarations

    candidate, reference = load_build_pair(
        candidate_folder, reference_folder, release=release
    )
    if candidate_local_part is not None:
        if candidate_local_part.get("part") != LOCAL_PART:
            raise ComparisonInputError(
                f"The candidate part given for {candidate.build} is "
                f"{candidate_local_part.get('part')!r}, not {LOCAL_PART!r}."
            )
        candidate = replace(
            candidate, local_check_results={"parts": [dict(candidate_local_part)]}
        )
    record = (
        release_record_check(
            releases_json,
            release=release,
            candidate=candidate.build,
            reference=reference.build,
        )
        if releases_json is not None
        else None
    )
    declarations = us_target_set_declarations()
    mode = blocking_mode or candidate.options.get("soi_mode")
    if not mode:
        raise ComparisonInputError(
            f"{candidate.build} records no --soi-mode; name the blocking mode."
        )
    mode_from = (
        "named on the command line"
        if blocking_mode
        else "the candidate's recorded --soi-mode"
    )
    try:
        declaration = declarations.declaration(LOCAL_PRODUCT, mode)
    except KeyError as error:
        # A mode main no longer declares (``totals``), or a mistyped
        # --blocking-mode.
        raise ComparisonInputError(
            f"The blocking mode {mode!r} ({mode_from}) is not declared: "
            f"{error.args[0]} Name a declared mode with --blocking-mode."
        ) from None
    membership = BlockingMembership(declaration)
    level_of = declarations.level_rule.read
    candidate_rows, candidate_specs, candidate_mismatches = stored_targets(
        candidate, level_of, membership
    )
    reference_rows, reference_specs, reference_mismatches = stored_targets(
        reference, level_of, membership
    )
    own_weights = {
        "candidate": own_weights_check(candidate, level_of),
        "reference": own_weights_check(reference, level_of),
    }
    held_out = {
        side: county_held_out(path, build) if path is not None else None
        for side, path, build in (
            ("candidate", candidate_summary, candidate),
            ("reference", reference_summary, reference),
        )
    }
    sizes = {}
    limits = adapter_limits(
        candidate, reference, candidate_rows, reference_rows, record
    )
    for side, build in (("reference", reference), ("candidate", candidate)):
        sizes[side], missing = read_area_effective_sample_size(build)
        if missing is not None:
            limits.append(
                f"The {side} build records no effective sample size by area: {missing}."
            )

    yardstick = Yardstick(candidate_specs, reference_specs, level_of)
    if sensitivity_caps is None:
        sensitivity_caps = _sensitivity_caps((reference, candidate), loss_cap)
    return StoredComparisonInputs(
        candidate=StoredBuild(
            build=candidate.build,
            targets=tuple(candidate_rows),
            identity=build_identity(
                candidate,
                own_weights=own_weights["candidate"],
                mismatches=candidate_mismatches,
            ),
            held_out=held_out["candidate"],
            effective_sample_size=sizes["candidate"],
        ),
        reference=StoredBuild(
            build=reference.build,
            targets=tuple(reference_rows),
            identity=build_identity(
                reference,
                own_weights=own_weights["reference"],
                mismatches=reference_mismatches,
            ),
            held_out=held_out["reference"],
            effective_sample_size=sizes["reference"],
        ),
        weigh=yardstick.weigh,
        weighting=yardstick.describe,
        loss_cap=loss_cap,
        blocking_subset=membership.describe(),
        sensitivity_caps=tuple(sensitivity_caps),
        limits=(*limits, *extra_limits),
        run_metadata={
            "release": release,
            "blocking_mode": mode,
            "blocking_mode_from": mode_from,
            "blocking_clause_rows": membership.rows_by_clause(
                {"candidate": candidate_rows, "reference": reference_rows}
            ),
            "population_totals_without_role": {
                side: sum(is_unmarked_ladder_total(spec) for spec in build.specs)
                for side, build in (("candidate", candidate), ("reference", reference))
            },
            "release_record": record,
            "own_weights": own_weights,
            "parent_area_labels": state_labels(candidate, level_of),
        },
    )


def national_target_surface_mode(build: LoadedBuild) -> str:
    """The ``--target-surface`` mode a national build recorded.

    The national tool records ``calibration.target_surface_selection`` in the
    build manifest only when the mode narrows the surface, so a build that
    records none calibrated to every compiled target (mode ``full``).
    """

    calibration = build.build_manifest.get("calibration") or {}
    selection = calibration.get("target_surface_selection") or {}
    return str(selection.get("mode") or NATIONAL_FULL_MODE)


def _family_multipliers(build: LoadedBuild) -> dict[str, float] | None:
    recorded = (build.diagnostics.get("build") or {}).get(
        "target_loss_family_multipliers"
    )
    return dict(recorded) if recorded else None


def national_build_identity(build: LoadedBuild, *, mismatches: int) -> dict[str, Any]:
    """The JSON-safe record of what a national build is, for the scorecard.

    ``target_loss_family_multipliers`` is what the build recorded calibrating
    with; the yardstick applies none.
    """

    manifest = build.build_manifest
    runtime = manifest.get("runtime") or {}
    surface = build.diagnostics.get("target_surface") or {}
    return {
        "release": build.release_manifest.get("release"),
        "build": build.build,
        "commit": manifest.get("build_sha"),
        "built_at": build.release_manifest.get("built_at"),
        "policyengine_us": build.engine,
        "policyengine_core": runtime.get(
            "policyengine_core", runtime.get("policyengine-core")
        ),
        "calibration_diagnostics_sha256": build.diagnostics_sha256,
        "calibration_diagnostics_schema_version": build.diagnostics.get(
            "schema_version"
        ),
        "dataset_sha256": _dataset_sha256(build.release_manifest),
        "target_surface_mode": national_target_surface_mode(build),
        "target_surface_sha256": surface.get("sha256"),
        "target_values_sha256": surface.get("values_sha256"),
        "households": surface.get("n_records"),
        "targets": len(build.specs),
        "own_loss_cap": build.loss_cap,
        "target_loss_family_multipliers": _family_multipliers(build),
        "own_final_loss": build.diagnostics.get("final_loss"),
        "own_fraction_within_10pct": build.diagnostics.get("fraction_within_10pct"),
        "stored_relative_error_mismatches": mismatches,
    }


def national_limits(
    candidate: LoadedBuild,
    reference: LoadedBuild,
    candidate_rows: Sequence[StoredTarget],
    reference_rows: Sequence[StoredTarget],
) -> list[str]:
    """What this pair of national builds keeps the comparison from showing."""

    limits = _engine_and_level_limits(
        candidate, reference, candidate_rows, reference_rows
    )
    modes = [national_target_surface_mode(build) for build in (reference, candidate)]
    if modes[0] != modes[1]:
        limits.append(
            f"The builds calibrated to different target surfaces (reference "
            f"{modes[0]}, candidate {modes[1]}); the blocking subset is the "
            "candidate's."
        )
    differences = []
    if candidate.loss_cap != reference.loss_cap:
        differences.append(
            f"loss caps (reference {_cap_text(reference)}, candidate "
            f"{_cap_text(candidate)})"
        )
    multipliers = [_family_multipliers(build) for build in (reference, candidate)]
    if multipliers[0] != multipliers[1]:
        differences.append(
            f"family multipliers (reference {multipliers[0] or 'none'}, candidate "
            f"{multipliers[1] or 'none'})"
        )
    if differences:
        limits.append(
            f"The builds calibrated under different {' and '.join(differences)}, so "
            "their own recorded losses are not comparable; the yardstick scores "
            "both under one cap and one weighting, with no multipliers."
        )
    return limits


def us_national_comparison_inputs(
    candidate_folder: Path,
    reference_folder: Path,
    *,
    loss_cap: float = US_NATIONAL_LOSS_CAP,
) -> StoredComparisonInputs:
    """:func:`compare_stored_builds`' arguments for two national builds.

    Reads both folders of ``microcosm-us-2024-national``. The weights are
    the national rule's with no multipliers (:class:`NationalYardstick`), the
    cap is ``loss_cap`` (by default the national tool's), and the blocking
    subset is the ``national`` product's mode that the candidate recorded
    (:func:`national_target_surface_mode`), its ``congressional_district``
    predicate bound by :func:`is_congressional_district_row`. ``run_metadata``
    records the release, the mode, each build's rows by clause and the state
    labels.

    Raises:
        ComparisonInputError: If a folder cannot be read as a national build,
            both are one build, or the recorded mode is not declared.
    """

    from microcosm.build.us_runtime import target_loss_weights as weighting
    from microcosm.build.us_runtime.target_sets import us_target_set_declarations

    candidate, reference = load_build_pair(
        candidate_folder,
        reference_folder,
        release=NATIONAL_RELEASE,
        read_local_check_results=False,
    )
    declarations = us_target_set_declarations()
    mode = national_target_surface_mode(candidate)
    try:
        declaration = declarations.declaration(NATIONAL_PRODUCT, mode)
    except KeyError as error:
        raise ComparisonInputError(
            f"The candidate's target surface mode {mode!r} is not declared: "
            f"{error.args[0]}"
        ) from None
    membership = BlockingMembership(
        declaration,
        predicates={CONGRESSIONAL_DISTRICT_PREDICATE: is_congressional_district_row},
    )
    level_of = declarations.level_rule.read
    candidate_rows, candidate_specs, candidate_mismatches = stored_targets(
        candidate,
        level_of,
        membership,
        row_mapping=weighting.US_FISCAL_TARGET_LOSS_ROW_MAPPING,
    )
    reference_rows, reference_specs, reference_mismatches = stored_targets(
        reference,
        level_of,
        membership,
        row_mapping=weighting.US_FISCAL_TARGET_LOSS_ROW_MAPPING,
    )
    yardstick = NationalYardstick(candidate_specs, reference_specs)
    return StoredComparisonInputs(
        candidate=StoredBuild(
            build=candidate.build,
            targets=tuple(candidate_rows),
            identity=national_build_identity(
                candidate, mismatches=candidate_mismatches
            ),
        ),
        reference=StoredBuild(
            build=reference.build,
            targets=tuple(reference_rows),
            identity=national_build_identity(
                reference, mismatches=reference_mismatches
            ),
        ),
        weigh=yardstick.weigh,
        weighting=yardstick.describe,
        loss_cap=loss_cap,
        blocking_subset=membership.describe(),
        sensitivity_caps=_sensitivity_caps(
            (reference, candidate), loss_cap, by_level=False
        ),
        limits=tuple(
            national_limits(candidate, reference, candidate_rows, reference_rows)
        ),
        run_metadata={
            "release": NATIONAL_RELEASE,
            "target_surface_mode": mode,
            "target_surface_mode_from": "the candidate's recorded --target-surface",
            "blocking_clause_rows": membership.rows_by_clause(
                {"candidate": candidate_rows, "reference": reference_rows}
            ),
            "parent_area_labels": state_labels(candidate, level_of),
        },
    )

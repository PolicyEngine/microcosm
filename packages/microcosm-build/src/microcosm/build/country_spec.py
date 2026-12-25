"""The declarative country spec: one loader for a spec-only country package.

A country package (``microcosm/build/<country>/``) is pure data — JSON or YAML
specs validated by shared schema classes, executed only through shared
runtimes. This module is the seam for the package as a whole: it loads the
single typed inventory in ``country_package.json``, refuses undeclared or
malformed resources, content-hashes each resource, and retains the generation-0
projections needed to compile a source manifest into a
:class:`~microcosm.build.plan.StagePlan` with the same no-fallback posture as
the US plan (an implementation per declared stage or nothing).

Belgium is the first full consumer (microcosm#261, epic microcosm#259): the
``be/`` package declares its donor-transport source stage (the pinned
populace-us support pool), clone-and-assign commune geography spine
(vintage-aware NIS codes), Ledger target references (never values), gate
selection with criticality tiers, and the release contract — zero Python in
the country folder.

Typed resources, by canonical filename:

- ``source_stages.json`` — :class:`~microcosm.build.source_manifest.SourceManifest`
- ``support_spine.json`` — :class:`~microcosm.build.source_manifest.SupportSpineManifest`
- ``geography_spine.json`` — :class:`GeographySpineManifest` (this module)
- ``target_references.json`` — Ledger references, validated as
  :class:`~microcosm.build.ledger_targets.LedgerTargetReference` rows
- ``checks.json`` — :class:`GatesManifest` (this module)
- ``release_contract.json`` — :class:`ReleaseContractManifest` (this module)

Generation-0 bare filenames are resolved to explicit ``legacy_json`` rows and
must still hold JSON mappings. Generation-1 typed rows may point at the closed
JSON/YAML spec-engine domains; their interpretation belongs to the compiler.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from functools import cache
from importlib import resources as importlib_resources
from importlib.resources.abc import Traversable
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

from microcosm.build.ledger_targets import (
    LedgerTargetReference,
    hierarchy_seed_from_catalog,
    period_type_hint,
    period_values_semantically_equal,
)
from microcosm.build.plan import DonorSpec, Stage, StagePlan
from microcosm.build.source_manifest import (
    SourceManifest,
    SupportSpineManifest,
)
from microcosm.build.trace import compute_composition_fingerprint, sha256_file
from microcosm.diagnostics.check_constants import (
    CHECK_CRITICALITY_SET,
    SIZE_DEPENDENCE_CLASSIFICATION_SET,
)
from microcosm.frame import Frame

__all__ = [
    "ALLOWED_GEOGRAPHY_SPINE_METHODS",
    "ALLOWED_COUNTRY_RESOURCE_KINDS",
    "CountrySpec",
    "CountryResourceRow",
    "GateCondition",
    "GateSelectionSpec",
    "GatesManifest",
    "GeographySpineManifest",
    "GeographySpineSpec",
    "ReleaseContractManifest",
    "ResolvedCountrySpec",
    "SizeDependence",
    "country_resource",
    "country_stage_plan",
    "country_engine_abi_lock_check_environment",
    "load_country_take_up_contract_projection",
    "load_country_target_sets",
    "load_country_spec",
    "load_gates_manifest",
    "typed_resource_content_sha256",
]

#: Resource kinds admitted by the binding ``resource_manifest.schema.json``.
#: ``legacy_json`` is the explicit generation-0 compatibility kind: it keeps
#: today's filename-dispatched readers working while typed bundle resources
#: flow to the spec-engine compiler.
ALLOWED_COUNTRY_RESOURCE_KINDS = frozenset(
    {
        "bundle",
        "sources",
        "spine",
        "geography",
        "imputation",
        "take_up",
        "battery",
        "calibration",
        "selection",
        "publication",
        "vintages",
        "catalogs",
        "target_sets",
        "schema",
        "legacy_json",
    }
)

_LEGACY_RESOURCE_SCHEMA_ID = "legacy_json"
#: The domain tag of a typed resource's content hash
#: (:func:`typed_resource_content_sha256`).
_CONTENT_HASH_DOMAIN = "microcosm-country-spec/normative-content/1"
_GENERATED_LOCK_FILENAMES = frozenset(
    {"bundle.lock.json", "engine_abi.lock.json", "plan.lock.json"}
)


#: The complete key vocabulary of one ``checks.json`` entry. Entries are
#: validated closed-world: an unknown key is refused rather than ignored,
#: because a silently dropped key (a typo'd ``parameters``, a speculative
#: extension) would run the gate on defaults while the declared intent
#: vanished from ``policy_sha256`` — an unattested threshold.
_GATE_ENTRY_KEYS = frozenset(
    {
        "id",
        "check",
        "stage",
        "criticality",
        "parameters",
        "not_applicable",
        "applies_when",
        "evidence_absent_blocks",
        "waivable",
        "population_fact_check",
        "size_dependent",
        "notes",
    }
)

#: The complete header of a ``checks.json``, all required. Closed for the same
#: reason: a leftover ``phases`` or ``gates`` would be ignored.
_CHECK_FILE_KEYS = frozenset({"version", "country", "policy", "stages", "checks"})

#: The keys of an entry's ``applies_when`` object, all required.
_GATE_CONDITION_KEYS = frozenset({"condition", "otherwise"})

#: The keys of an entry's ``size_dependent`` object, both required.
_SIZE_DEPENDENCE_KEYS = frozenset({"classification", "reason"})

#: A run condition's name: lowercase snake case, as a build tool's option
#: reads (``exact_k``, ``frozen_support``).
_GATE_CONDITION_NAME = re.compile(r"[a-z][a-z0-9_]*")

#: A stage's name: ``<part>.<step>``, each a lowercase snake_case word. The
#: part names the build (or the part of a build) that evaluates the stage, and
#: the step the point in that build. The stages and their order are country
#: data (the ``stages`` header of ``checks.json``), never a global constant.
_STAGE_NAME = re.compile(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*")


#: A stage's group: ``build`` (the default), which the build tools run, or
#: ``promotion``, which is evaluated when a build is promoted, against the
#: release's current build at that time. A part's stages share one group.
STAGE_GROUPS = ("build", "promotion")

#: The keys a stage object may have: its name, and optionally its group.
_STAGE_KEYS = frozenset({"name", "group"})


def _require_stage_name(value: object, *, context: str) -> str:
    if not isinstance(value, str) or _STAGE_NAME.fullmatch(value) is None:
        raise ValueError(
            f"{context}: stage name {value!r} must be part.step, each a "
            "lowercase snake_case word (for example 'national.end')."
        )
    return value


#: Geography-spine construction methods shared runtimes implement. One today:
#: uniform clone-and-assign over the declared geography level (the UK OA
#: pattern, generalized).
ALLOWED_GEOGRAPHY_SPINE_METHODS = frozenset({"clone_assign_uniform"})

#: Geography vintage-mismatch policies. Only ``"error"`` is allowed: a
#: commune-grain target bound to one NIS vintage joined against a spine of
#: another must fail compilation, never silently partial-join (the
#: microcosm#205 lesson).
ALLOWED_VINTAGE_POLICIES = frozenset({"error"})

#: Lookahead rather than \b so embedded tokens ("populace_be_v2_staging")
#: are caught, not just trailing ones; "sha-v2x" and "nuts1" stay benign.
_ORDINAL_VERSION_PATTERN = re.compile(r"[-_]v\d+(?=[-_.]|$)")

#: Observed-value keys are refused at every nesting depth: a value smuggled
#: under ledger_selector or metadata is as much a Ledger bypass as one at
#: the top level.
_FORBIDDEN_VALUE_KEYS = frozenset({"value", "values", "observed", "observed_value"})


def _carried_value_keys(node: Any) -> set[str]:
    carried: set[str] = set()
    if isinstance(node, Mapping):
        carried.update(_FORBIDDEN_VALUE_KEYS.intersection(node))
        for child in node.values():
            carried.update(_carried_value_keys(child))
    elif isinstance(node, (list, tuple)):
        for child in node:
            carried.update(_carried_value_keys(child))
    return carried


def _require_non_empty_string(value: Any, *, field_name: str, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: {field_name} must be a non-empty string.")
    return value


def _require_mapping(value: Any, *, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{context}: expected a JSON object.")
    return value


def _freeze_gate_parameter(value: Any, *, path: str) -> Any:
    """Return a recursively immutable copy of one gate parameter value."""

    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path} keys must be strings, got {key!r}.")
            frozen[key] = _freeze_gate_parameter(child, path=f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_gate_parameter(child, path=f"{path}[{index}]")
            for index, child in enumerate(value)
        )
    if isinstance(value, (set, frozenset)):
        return frozenset(
            _freeze_gate_parameter(child, path=f"{path}[]") for child in value
        )
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(
        f"{path} must contain only mappings, sequences, sets, and JSON scalar "
        f"values; got {type(value).__name__}."
    )


def _require_header(
    raw: Mapping[str, Any], *, resource: str, country: str | None
) -> tuple[str, int, str]:
    """Validate the shared manifest header (country, version, policy)."""
    declared_country = _require_non_empty_string(
        raw.get("country"), field_name="country", context=resource
    )
    if country is not None and declared_country != country:
        raise ValueError(
            f"{resource}: declares country {declared_country!r} but lives in "
            f"the {country!r} package."
        )
    version = raw.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError(f"{resource}: version must be an integer >= 1.")
    policy = _require_non_empty_string(
        raw.get("policy"), field_name="policy", context=resource
    )
    return declared_country, version, policy


# ---------------------------------------------------------------------------
# Geography spine
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeographySpineSpec:
    """Clone-and-assign geography spine, declared as data.

    The spine is the standing local-area architecture: one national dataset
    carrying its finest geography as spine columns, never per-area files.
    Every assignment declares the code system *and its vintage* — municipal
    code sets change across years (Belgian NIS mergers, US congressional
    redistricting), and a vintage mismatch between spine and targets is a
    compile error, not a silent partial join.

    Attributes:
        stage: Stage name the spine construction runs as.
        method: One of :data:`ALLOWED_GEOGRAPHY_SPINE_METHODS`.
        geography_level: The finest assigned grain (e.g. ``"commune"``).
        code_system: Code registry the spine columns use (e.g. ``"be_nis"``).
        code_column: Spine column carrying the assigned code.
        vintage: Code-set vintage the assignment uses (e.g. ``"2025"``).
        vintage_policy: Mismatch policy; only ``"error"`` is allowed.
        clones_per_record: Pool multiplier for the clone pool (>= 1).
        collision_avoidance: Whether clones of one source record are kept
            out of the same assigned area.
        constrain_to_column: Source column that constrains assignment (e.g.
            the SILC NUTS1 region — clones only receive communes inside
            their observed region). Empty means unconstrained.
        assignment_source: Survey/citation for the assignment distribution
            (e.g. Statbel population by commune).
        notes: Free-text caveats.
    """

    stage: str
    method: str
    geography_level: str
    code_system: str
    code_column: str
    vintage: str
    vintage_policy: str
    clones_per_record: int
    collision_avoidance: bool
    constrain_to_column: str
    assignment_source: DonorSpec
    notes: str = ""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> GeographySpineSpec:
        context = "geography_spine"
        raw = _require_mapping(raw, context=context)
        method = _require_non_empty_string(
            raw.get("method"), field_name="method", context=context
        )
        if method not in ALLOWED_GEOGRAPHY_SPINE_METHODS:
            raise ValueError(
                f"{context}: unknown method {method!r}; allowed: "
                f"{sorted(ALLOWED_GEOGRAPHY_SPINE_METHODS)}."
            )
        vintage_policy = _require_non_empty_string(
            raw.get("vintage_policy"), field_name="vintage_policy", context=context
        )
        if vintage_policy not in ALLOWED_VINTAGE_POLICIES:
            raise ValueError(
                f"{context}: vintage_policy must be one of "
                f"{sorted(ALLOWED_VINTAGE_POLICIES)}; a silent partial join on "
                f"mismatched geography vintages is the failure this field "
                f"exists to forbid."
            )
        clones = raw.get("clones_per_record")
        if not isinstance(clones, int) or isinstance(clones, bool) or clones < 1:
            raise ValueError(f"{context}: clones_per_record must be an integer >= 1.")
        collision = raw.get("collision_avoidance")
        if not isinstance(collision, bool):
            raise ValueError(f"{context}: collision_avoidance must be a boolean.")
        source_raw = _require_mapping(
            raw.get("assignment_source"), context=f"{context}.assignment_source"
        )
        assignment_source = DonorSpec(
            survey=_require_non_empty_string(
                source_raw.get("survey"), field_name="survey", context=context
            ),
            source=_require_non_empty_string(
                source_raw.get("source"), field_name="source", context=context
            ),
            notes=str(source_raw.get("notes", "")),
        )
        return cls(
            stage=_require_non_empty_string(
                raw.get("stage"), field_name="stage", context=context
            ),
            method=method,
            geography_level=_require_non_empty_string(
                raw.get("geography_level"),
                field_name="geography_level",
                context=context,
            ),
            code_system=_require_non_empty_string(
                raw.get("code_system"), field_name="code_system", context=context
            ),
            code_column=_require_non_empty_string(
                raw.get("code_column"), field_name="code_column", context=context
            ),
            vintage=_require_non_empty_string(
                raw.get("vintage"), field_name="vintage", context=context
            ),
            vintage_policy=vintage_policy,
            clones_per_record=clones,
            collision_avoidance=collision,
            constrain_to_column=str(raw.get("constrain_to_column", "")),
            assignment_source=assignment_source,
            notes=str(raw.get("notes", "")),
        )


@dataclass(frozen=True)
class GeographySpineManifest:
    """Country geography-spine manifest (``geography_spine.json``)."""

    country: str
    version: int
    policy: str
    geography_spine: GeographySpineSpec

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, Any], *, country: str | None = None
    ) -> GeographySpineManifest:
        raw = _require_mapping(raw, context="geography_spine.json")
        declared, version, policy = _require_header(
            raw, resource="geography_spine.json", country=country
        )
        return cls(
            country=declared,
            version=version,
            policy=policy,
            geography_spine=GeographySpineSpec.from_mapping(
                _require_mapping(
                    raw.get("geography_spine"),
                    context="geography_spine.json: geography_spine",
                )
            ),
        )


# ---------------------------------------------------------------------------
# Gate selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateCondition:
    """The run condition an entry applies under (``applies_when``).

    A build states each condition its manifest uses when it arms the battery
    (``GateBatteryRun(conditions=...)``): an entry whose condition is false on
    that run resolves ``not_applicable`` with the ``otherwise`` reason and
    never evaluates, and on a run where it is true the entry is evaluated as
    any other. It is for a gate whose stage or input a build may leave out
    (an optional arm, an optional reference), where "not run" must not read
    as missing evidence.

    Attributes:
        condition: The condition's name, lowercase snake case.
        otherwise: The reviewed reason the entry does not apply on a run
            where the condition is false.
    """

    condition: str
    otherwise: str

    def __post_init__(self) -> None:
        if not isinstance(self.condition, str) or not _GATE_CONDITION_NAME.fullmatch(
            self.condition
        ):
            raise ValueError(
                "GateCondition condition must be a lowercase snake_case name, "
                f"got {self.condition!r}."
            )
        if not isinstance(self.otherwise, str) or not self.otherwise.strip():
            raise ValueError("GateCondition otherwise must be a non-empty string.")

    def to_payload(self) -> dict[str, str]:
        """The object ``checks.json`` declares, as the manifest digests carry it."""

        return {"condition": self.condition, "otherwise": self.otherwise}


@dataclass(frozen=True)
class SizeDependence:
    """Why an entry's result depends on the number of households (``size_dependent``).

    A run on fewer households than a full build states its reduction
    (:class:`~microcosm.build.gate_battery.ReducedBuild`). On such a run, a
    failure the entry's check measured is recorded ``failed`` with this
    class and reason, and does not stop the build; every other entry's
    failure, a failure the check could not measure, and absent evidence stop
    it as on a full build. Every measured failure of the entry is let
    through, so a check whose size dependence covers only some of its
    failures is declared as separate entries.

    Attributes:
        classification: ``size_dependent`` when the check's result can
            change with fewer households, ``unclear`` when it may, because
            the build does not record the full-size value that decides it.
        reason: The reviewed reason, naming what the result depends on.
    """

    classification: str
    reason: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.classification, str)
            or self.classification not in SIZE_DEPENDENCE_CLASSIFICATION_SET
        ):
            raise ValueError(
                "SizeDependence classification must be one of "
                f"{sorted(SIZE_DEPENDENCE_CLASSIFICATION_SET)}, got "
                f"{self.classification!r}."
            )
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("SizeDependence reason must be a non-empty string.")

    def to_payload(self) -> dict[str, str]:
        """The object ``checks.json`` declares, as the manifest digests carry it."""

        return {"classification": self.classification, "reason": self.reason}


@dataclass(frozen=True)
class GateSelectionSpec:
    """One ``checks.json`` entry: a check, its stage and its criticality tier.

    The Python names keep the older vocabulary: ``gate`` holds the entry's
    ``check`` and ``phase`` its ``stage``.

    Attributes:
        id: Unique id of this selection (one gate function may be selected
            more than once with different parameters, e.g. an admin gate per
            target family).
        gate: The entry's ``check``: the check's name, unique across
            countries. The registry
            (:func:`microcosm.build.check_registry.check_bindings`) binds
            each name once, and a name the country does not bind is refused
            there, or resolves ``evidence_absent`` in the runner.
        phase: The entry's ``stage``, ``<part>.<step>``, one of the
            country's declared stages. Entries batch within a stage and the
            build fails closed at the stage boundary, so an entry sits where
            its evidence appears without giving up the single batched report.
        criticality: ``"release_blocking"`` or ``"diagnostic"``.
        parameters: Declarative parameters the gate runner interprets
            (tolerances, surfaces, exemption lists). Pure data. Thresholds
            live here — per country by construction, covered by the
            battery's policy hash — never in runner code.
        not_applicable: Reviewed reason this gate deliberately does not run
            for this country yet (e.g. no take-up assignment surface), or
            ``None``. A declared entry turns a silent gap into a receipt:
            it appears in every report as ``not_applicable`` and never
            evaluates. Mutually exclusive with ``parameters`` — an excused
            gate with tuned thresholds is a contradiction.
        applies_when: The run condition the entry applies under
            (:class:`GateCondition`), or ``None`` when it applies on every
            run. On a run where the condition is false the entry resolves
            ``not_applicable`` with the condition's ``otherwise`` reason;
            where it is true, the entry runs with its parameters and its
            ``evidence_absent_blocks`` as usual. Mutually exclusive with
            ``not_applicable``: an entry that never runs cannot run on some
            runs.
        evidence_absent_blocks: When true, an ``evidence_absent`` outcome on
            this entry blocks the build in every posture, not only under the
            release-candidate posture. For entries whose declared intent is
            that absence is never excusable (e.g. "an absent audit is not a
            passing audit") — the outcome stays honestly ``evidence_absent``
            in the report; only the enforcement changes. Meaningless on an
            excused entry, so mutually exclusive with ``not_applicable``.
        waivable: When true, a build may waive the entry
            (``GateBatteryRun(waivers=...)``): its failure is recorded and does
            not block, unless the gate could not measure (an evaluation
            error or unattestable evidence). A waiver excuses neither absent
            evidence nor an unwaivable entry. Mutually exclusive with
            ``not_applicable``, since an entry that never evaluates never
            fails.
        notes: Free-text rationale.
        population_fact_check: When true, the gate checks the frame against
            published population statistics (a NEED shape, a DESNZ level, a
            published connection share); a synthetic smoke build records its
            failure but does not block on it, because a synthetic fixture is
            not the population the facts describe. Every other posture blocks.
        size_dependent: Why the gate's result depends on the number of
            households (:class:`SizeDependence`), or ``None``. A reduced
            build records a failure the gate measured, with this class and
            reason, and does not block on it; every other run blocks as
            usual. Mutually exclusive with ``not_applicable``, since an entry
            that never evaluates never fails.
    """

    id: str
    gate: str
    phase: str
    criticality: str
    parameters: Mapping[str, Any] = field(default_factory=dict)
    not_applicable: str | None = None
    evidence_absent_blocks: bool = False
    population_fact_check: bool = False
    notes: str = ""
    applies_when: GateCondition | None = None
    waivable: bool = False
    size_dependent: SizeDependence | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Mapping):
            raise TypeError(
                "GateSelectionSpec parameters must be a mapping, got "
                f"{type(self.parameters).__name__}."
            )
        if not isinstance(self.evidence_absent_blocks, bool):
            raise TypeError(
                "GateSelectionSpec evidence_absent_blocks must be a bool, got "
                f"{type(self.evidence_absent_blocks).__name__}."
            )
        if self.applies_when is not None and not isinstance(
            self.applies_when, GateCondition
        ):
            raise TypeError(
                "GateSelectionSpec applies_when must be a GateCondition or None, "
                f"got {type(self.applies_when).__name__}."
            )
        if not isinstance(self.waivable, bool):
            raise TypeError(
                "GateSelectionSpec waivable must be a bool, got "
                f"{type(self.waivable).__name__}."
            )
        if self.size_dependent is not None and not isinstance(
            self.size_dependent, SizeDependence
        ):
            raise TypeError(
                "GateSelectionSpec size_dependent must be a SizeDependence or "
                f"None, got {type(self.size_dependent).__name__}."
            )
        if self.not_applicable is not None and (
            self.applies_when is not None
            or self.waivable
            or self.size_dependent is not None
        ):
            raise ValueError(
                f"gate {self.id!r}: not_applicable excludes applies_when, "
                "waivable and size_dependent — an entry that never evaluates "
                "neither runs on some runs nor fails."
            )
        if not isinstance(self.population_fact_check, bool):
            raise TypeError(
                "GateSelectionSpec population_fact_check must be a bool, got "
                f"{type(self.population_fact_check).__name__}."
            )
        object.__setattr__(
            self,
            "parameters",
            _freeze_gate_parameter(
                self.parameters, path=f"gate {self.id!r}.parameters"
            ),
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> GateSelectionSpec:
        raw = _require_mapping(raw, context="checks.json entry")
        unknown = sorted(set(raw) - _GATE_ENTRY_KEYS)
        if unknown:
            label = raw.get("id")
            entry_context = (
                f"checks.json entry {label!r}"
                if isinstance(label, str) and label
                else "checks.json entry"
            )
            raise ValueError(
                f"{entry_context} has unknown keys "
                f"{unknown}; allowed: {sorted(_GATE_ENTRY_KEYS)}. A silently "
                "dropped key would ship outside the policy hash."
            )
        gate_id = _require_non_empty_string(
            raw.get("id"), field_name="id", context="checks.json entry"
        )
        gate = _require_non_empty_string(
            raw.get("check"), field_name="check", context=f"gate {gate_id!r}"
        )
        phase = _require_non_empty_string(
            raw.get("stage"), field_name="stage", context=f"gate {gate_id!r}"
        )
        _require_stage_name(phase, context=f"gate {gate_id!r}")
        criticality = _require_non_empty_string(
            raw.get("criticality"),
            field_name="criticality",
            context=f"gate {gate_id!r}",
        )
        if criticality not in CHECK_CRITICALITY_SET:
            raise ValueError(
                f"gate {gate_id!r}: criticality must be one of "
                f"{sorted(CHECK_CRITICALITY_SET)}, got {criticality!r}."
            )
        parameters = raw.get("parameters", {})
        if not isinstance(parameters, Mapping):
            raise ValueError(f"gate {gate_id!r}: parameters must be a JSON object.")
        not_applicable = raw.get("not_applicable")
        if not_applicable is not None:
            not_applicable = _require_non_empty_string(
                not_applicable,
                field_name="not_applicable",
                context=f"gate {gate_id!r}",
            )
            if parameters:
                raise ValueError(
                    f"gate {gate_id!r}: not_applicable and parameters are "
                    "mutually exclusive — an excused gate with tuned "
                    "thresholds is a contradiction."
                )
        evidence_absent_blocks = raw.get("evidence_absent_blocks", False)
        if not isinstance(evidence_absent_blocks, bool):
            raise ValueError(
                f"gate {gate_id!r}: evidence_absent_blocks must be a JSON "
                f"boolean, got {evidence_absent_blocks!r}."
            )
        if evidence_absent_blocks and not_applicable is not None:
            raise ValueError(
                f"gate {gate_id!r}: evidence_absent_blocks and not_applicable "
                "are mutually exclusive — an excused entry never evaluates, "
                "so demanding its absence block is a contradiction."
            )
        population_fact_check = raw.get("population_fact_check", False)
        if not isinstance(population_fact_check, bool):
            raise ValueError(
                f"gate {gate_id!r}: population_fact_check must be a JSON "
                f"boolean, got {population_fact_check!r}."
            )
        applies_when = _gate_condition_from_mapping(
            raw.get("applies_when"), gate_id=gate_id
        )
        if applies_when is not None and not_applicable is not None:
            raise ValueError(
                f"gate {gate_id!r}: applies_when and not_applicable are mutually "
                "exclusive — an entry that never runs cannot run on some runs."
            )
        waivable = raw.get("waivable", False)
        if not isinstance(waivable, bool):
            raise ValueError(
                f"gate {gate_id!r}: waivable must be a JSON boolean, got {waivable!r}."
            )
        if waivable and not_applicable is not None:
            raise ValueError(
                f"gate {gate_id!r}: waivable and not_applicable are mutually "
                "exclusive — an entry that never evaluates never fails, so "
                "there is nothing to waive."
            )
        # Present means declared: a null is refused with any other non-object,
        # so the key is either attested in the digests or absent.
        size_dependent = (
            _size_dependence_from_mapping(raw["size_dependent"], gate_id=gate_id)
            if "size_dependent" in raw
            else None
        )
        if size_dependent is not None and not_applicable is not None:
            raise ValueError(
                f"gate {gate_id!r}: size_dependent and not_applicable are "
                "mutually exclusive — an entry that never evaluates never "
                "fails, so no failure of it depends on the build's size."
            )
        return cls(
            id=gate_id,
            gate=gate,
            phase=phase,
            criticality=criticality,
            parameters=dict(parameters),
            not_applicable=not_applicable,
            evidence_absent_blocks=evidence_absent_blocks,
            population_fact_check=population_fact_check,
            notes=str(raw.get("notes", "")),
            applies_when=applies_when,
            waivable=waivable,
            size_dependent=size_dependent,
        )


def _gate_condition_from_mapping(raw: Any, *, gate_id: str) -> GateCondition | None:
    """An entry's ``applies_when`` object, validated closed-world."""

    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"gate {gate_id!r}: applies_when must be a JSON object with "
            f"{sorted(_GATE_CONDITION_KEYS)}, got {raw!r}."
        )
    keys = set(raw)
    if keys != _GATE_CONDITION_KEYS:
        raise ValueError(
            f"gate {gate_id!r}: applies_when must have exactly the keys "
            f"{sorted(_GATE_CONDITION_KEYS)}; missing "
            f"{sorted(_GATE_CONDITION_KEYS - keys)}, unknown "
            f"{sorted(keys - _GATE_CONDITION_KEYS)}."
        )
    condition = raw["condition"]
    if not isinstance(condition, str) or not _GATE_CONDITION_NAME.fullmatch(condition):
        raise ValueError(
            f"gate {gate_id!r}: applies_when.condition must be a lowercase "
            f"snake_case name, got {condition!r}."
        )
    otherwise = _require_non_empty_string(
        raw["otherwise"],
        field_name="applies_when.otherwise",
        context=f"gate {gate_id!r}",
    )
    return GateCondition(condition=condition, otherwise=otherwise)


def _size_dependence_from_mapping(raw: Any, *, gate_id: str) -> SizeDependence:
    """An entry's declared ``size_dependent`` object, validated closed-world."""

    if not isinstance(raw, Mapping):
        raise ValueError(
            f"gate {gate_id!r}: size_dependent must be a JSON object with "
            f"{sorted(_SIZE_DEPENDENCE_KEYS)}, got {raw!r}."
        )
    keys = set(raw)
    if keys != _SIZE_DEPENDENCE_KEYS:
        raise ValueError(
            f"gate {gate_id!r}: size_dependent must have exactly the keys "
            f"{sorted(_SIZE_DEPENDENCE_KEYS)}; missing "
            f"{sorted(_SIZE_DEPENDENCE_KEYS - keys)}, unknown "
            f"{sorted(keys - _SIZE_DEPENDENCE_KEYS)}."
        )
    classification = raw["classification"]
    if (
        not isinstance(classification, str)
        or classification not in SIZE_DEPENDENCE_CLASSIFICATION_SET
    ):
        raise ValueError(
            f"gate {gate_id!r}: size_dependent.classification must be one of "
            f"{sorted(SIZE_DEPENDENCE_CLASSIFICATION_SET)}, got {classification!r}."
        )
    reason = _require_non_empty_string(
        raw["reason"],
        field_name="size_dependent.reason",
        context=f"gate {gate_id!r}",
    )
    return SizeDependence(classification=classification, reason=reason)


@dataclass(frozen=True)
class GatesManifest:
    """A country's check file (``checks.json``).

    The Python names keep the older vocabulary: ``phases`` holds the file's
    ``stages`` (their names, in declared order) and ``gates`` its
    ``checks``.

    Attributes:
        phases: The country's stage names, first to last, each
            ``<part>.<step>``. Declared per country because build boundaries
            differ; the ``unreached`` outcome in a gate battery report is only
            computable because the report knows this declared order.
        promotion_phases: The stages that declare ``"group": "promotion"``:
            stages evaluated when a build is promoted, against the release's
            current build then, which no build tool runs. A stage without a
            ``group`` is in the ``build`` group, and a part's stages share
            one group.

    Raises:
        ValueError: On a malformed or repeated stage, a group other than
            ``build`` or ``promotion``, a part with stages in both groups,
            duplicate entry ids, no
            release-blocking entry — a country whose every entry is
            diagnostic has no release contract — or an entry naming a stage
            the file does not declare.
    """

    country: str
    version: int
    policy: str
    phases: tuple[str, ...]
    gates: tuple[GateSelectionSpec, ...]
    #: The stages whose ``group`` is ``promotion``, in declared order; every
    #: other stage is in the ``build`` group.
    promotion_phases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        undeclared = [name for name in self.promotion_phases if name not in self.phases]
        if undeclared:
            raise ValueError(
                f"promotion stage(s) {undeclared} are not in the declared stages "
                f"{list(self.phases)}."
            )
        if list(self.promotion_phases) != [
            name for name in self.phases if name in self.promotion_phases
        ]:
            raise ValueError(
                "promotion_phases must list the promotion stages once each, in "
                "declared order."
            )

    def group_of(self, stage: str) -> str:
        """The group of ``stage``: ``promotion`` or ``build``.

        Raises:
            ValueError: ``stage`` is not declared.
        """

        if stage not in self.phases:
            raise ValueError(f"stage {stage!r} is not declared: {list(self.phases)}.")
        return "promotion" if stage in self.promotion_phases else "build"

    @property
    def parts(self) -> tuple[str, ...]:
        """The parts the declared stages name, in the order they first
        appear."""

        return tuple(dict.fromkeys(stage.split(".", 1)[0] for stage in self.phases))

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, Any], *, country: str | None = None
    ) -> GatesManifest:
        raw = _require_mapping(raw, context="checks.json")
        declared, version, policy = _require_header(
            raw, resource="checks.json", country=country
        )
        unknown = sorted(set(raw) - _CHECK_FILE_KEYS)
        if unknown:
            raise ValueError(
                f"checks.json: unknown keys {unknown}; allowed: "
                f"{sorted(_CHECK_FILE_KEYS)}."
            )
        stages_field = raw.get("stages")
        if not isinstance(stages_field, list) or not stages_field:
            raise ValueError(
                "checks.json: stages must be a non-empty list declaring the "
                "country's stages in order."
            )
        phases = []
        groups: dict[str, str] = {}
        for stage in stages_field:
            if (
                not isinstance(stage, Mapping)
                or "name" not in stage
                or not set(stage) <= _STAGE_KEYS
            ):
                raise ValueError(
                    "checks.json: each stages entry must be an object with "
                    f"a name and, optionally, a group, got {stage!r}."
                )
            name = _require_stage_name(stage["name"], context="checks.json")
            group = stage.get("group", "build")
            if group not in STAGE_GROUPS:
                raise ValueError(
                    f"checks.json: stage {name!r}: group must be 'build' or "
                    f"'promotion', got {group!r}."
                )
            phases.append(name)
            groups[name] = group
        phases = tuple(phases)
        if len(set(phases)) != len(phases):
            duplicated = sorted({name for name in phases if phases.count(name) > 1})
            raise ValueError(f"checks.json: duplicate stage(s) {duplicated}.")
        groups_of_part: dict[str, set[str]] = {}
        for name in phases:
            groups_of_part.setdefault(name.split(".", 1)[0], set()).add(groups[name])
        mixed = sorted(part for part, held in groups_of_part.items() if len(held) > 1)
        if mixed:
            raise ValueError(
                f"checks.json: part {mixed[0]!r} has stages in both groups; a "
                "promotion stage belongs to a part of its own, since a part's "
                "run closes every stage it holds."
            )
        entries = raw.get("checks")
        if not isinstance(entries, list) or not entries:
            raise ValueError("checks.json: checks must be a non-empty list.")
        gates = tuple(GateSelectionSpec.from_mapping(entry) for entry in entries)
        ids = [gate.id for gate in gates]
        if len(set(ids)) != len(ids):
            duplicated = sorted({name for name in ids if ids.count(name) > 1})
            raise ValueError(f"checks.json: duplicate check id(s) {duplicated}.")
        undeclared = sorted({gate.phase for gate in gates if gate.phase not in phases})
        if undeclared:
            raise ValueError(
                f"checks.json: check stage(s) {undeclared} are not in the "
                f"declared stages {list(phases)}."
            )
        if not any(gate.criticality == "release_blocking" for gate in gates):
            raise ValueError(
                "checks.json: at least one check must be release_blocking; a "
                "country with only diagnostic checks has no release contract."
            )
        return cls(
            country=declared,
            version=version,
            policy=policy,
            phases=phases,
            gates=gates,
            promotion_phases=tuple(
                name for name in phases if groups[name] == "promotion"
            ),
        )


# ---------------------------------------------------------------------------
# Release contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReleaseContractManifest:
    """Country release contract (``release_contract.json``).

    Declares where releases publish and what a release must contain — the
    data the publish path validates against. Naming follows the
    data_build_id convention (builder + build sha + date); ordinal version
    tokens (``-v1``, ``_v2``) anywhere in templates or filenames are
    refused.

    Attributes:
        country: Country code.
        version: Manifest schema version.
        policy: The package's standing policy line.
        builder: data_build_id builder prefix (e.g. ``"populace-be"``).
        artifact_repo: Hugging Face dataset repo holding release artifacts.
        artifact_repo_private: Whether that repo is private. A restricted
            licence requires it.
        staging_repo: Staging telemetry repo (dashboard monitor).
        dataset_filename_template: Engine-native dataset filename with a
            ``{year}`` placeholder, ending in ``.h5``.
        required_release_files: Artifacts every release must ship (the
            contract-validation list).
        public_artifacts: Release files safe for public diagnostics.
        private_artifacts: Files that never leave the private repo.
        licence_name: The microdata licence the boundary answers to.
        licence_restricted: Whether the microdata licence is restricted.
        notes: Free-text caveats.
    """

    country: str
    version: int
    policy: str
    builder: str
    artifact_repo: str
    artifact_repo_private: bool
    staging_repo: str
    dataset_filename_template: str
    required_release_files: tuple[str, ...]
    public_artifacts: tuple[str, ...]
    private_artifacts: tuple[str, ...]
    licence_name: str
    licence_restricted: bool
    notes: str = ""

    @classmethod
    def from_mapping(
        cls, raw: Mapping[str, Any], *, country: str | None = None
    ) -> ReleaseContractManifest:
        context = "release_contract.json"
        raw = _require_mapping(raw, context=context)
        declared, version, policy = _require_header(
            raw, resource=context, country=country
        )
        builder = _require_non_empty_string(
            raw.get("builder"), field_name="builder", context=context
        )
        hf = _require_mapping(raw.get("hf"), context=f"{context}: hf")
        artifact_repo = _require_non_empty_string(
            hf.get("artifact_repo"), field_name="hf.artifact_repo", context=context
        )
        staging_repo = _require_non_empty_string(
            hf.get("staging_repo"), field_name="hf.staging_repo", context=context
        )
        private = hf.get("private")
        if not isinstance(private, bool):
            raise ValueError(f"{context}: hf.private must be a boolean.")
        licence = _require_mapping(raw.get("licence"), context=f"{context}: licence")
        licence_name = _require_non_empty_string(
            licence.get("name"), field_name="licence.name", context=context
        )
        restricted = licence.get("restricted")
        if not isinstance(restricted, bool):
            raise ValueError(f"{context}: licence.restricted must be a boolean.")
        if restricted and not private:
            raise ValueError(
                f"{context}: a restricted microdata licence "
                f"({licence_name!r}) requires a private artifact repo; "
                "hf.private is false."
            )
        template = _require_non_empty_string(
            raw.get("dataset_filename_template"),
            field_name="dataset_filename_template",
            context=context,
        )
        if "{year}" not in template or not template.endswith(".h5"):
            raise ValueError(
                f"{context}: dataset_filename_template must contain "
                "'{year}' and end with '.h5'."
            )
        required = raw.get("required_release_files")
        if not isinstance(required, list) or not required:
            raise ValueError(
                f"{context}: required_release_files must be a non-empty list."
            )
        boundary = _require_mapping(raw.get("boundary"), context=f"{context}: boundary")
        public = tuple(str(name) for name in boundary.get("public", ()))
        private_artifacts = tuple(str(name) for name in boundary.get("private", ()))
        if restricted and not private_artifacts:
            raise ValueError(
                f"{context}: a restricted licence must name its private "
                "artifacts (the files that never leave the private repo)."
            )
        for value in (builder, artifact_repo, staging_repo, template, *required):
            if _ORDINAL_VERSION_PATTERN.search(str(value)):
                raise ValueError(
                    f"{context}: ordinal version token in {value!r}; releases "
                    "are identified by data_build_id (builder + sha + date) "
                    "and HF revisions, never ordinals."
                )
        return cls(
            country=declared,
            version=version,
            policy=policy,
            builder=builder,
            artifact_repo=artifact_repo,
            artifact_repo_private=private,
            staging_repo=staging_repo,
            dataset_filename_template=template,
            required_release_files=tuple(str(name) for name in required),
            public_artifacts=public,
            private_artifacts=private_artifacts,
            licence_name=licence_name,
            licence_restricted=restricted,
            notes=str(raw.get("notes", "")),
        )


# ---------------------------------------------------------------------------
# Target references resource
# ---------------------------------------------------------------------------


def _validate_target_references(
    raw: Mapping[str, Any], *, country: str
) -> tuple[LedgerTargetReference, ...]:
    """Validate a ``target_references.json`` resource.

    Targets arrive by reference only: each row must parse as a
    :class:`LedgerTargetReference` (fact key / source record id / selector),
    and no row may carry an observed value — values live in Ledger.
    """
    context = "target_references.json"
    declared = _require_non_empty_string(
        raw.get("country"), field_name="country", context=context
    )
    if declared != country:
        raise ValueError(
            f"{context}: declares country {declared!r} but lives in the "
            f"{country!r} package."
        )
    schema_version = raw.get("schema_version")
    if schema_version is not None and schema_version != 2:
        raise ValueError(
            f"{context}: schema_version must be 2 when declared, got "
            f"{schema_version!r}."
        )
    rows = raw.get("target_references")
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{context}: target_references must be a non-empty list.")
    references = []
    for row in rows:
        row = _require_mapping(row, context=f"{context} reference")
        carried = sorted(_carried_value_keys(row))
        if carried:
            raise ValueError(
                f"{context}: reference {row.get('name')!r} carries observed "
                f"value key(s) {carried}; targets are references — values "
                "live in Ledger, never in microcosm."
            )
        try:
            constructor_row = dict(row)
            if schema_version == 2:
                hierarchy_catalog = _require_mapping(
                    raw.get("hierarchy"), context=f"{context} hierarchy"
                )
                metadata = constructor_row.get("metadata")
                contract_target_id = (
                    metadata.get("contract_target_id")
                    if isinstance(metadata, Mapping)
                    else None
                )
                category_id = constructor_row.pop("category_id", None)
                if category_id is None:
                    target_categories = _require_mapping(
                        hierarchy_catalog.get("target_categories"),
                        context=f"{context} hierarchy.target_categories",
                    )
                    category_id = target_categories.get(contract_target_id)
                category_id = _require_non_empty_string(
                    category_id,
                    field_name="category_id",
                    context=f"{context} reference {row.get('name')!r}",
                )
                constructor_row["hierarchy"] = hierarchy_seed_from_catalog(
                    hierarchy_catalog,
                    category_id,
                    target_id=(
                        str(contract_target_id)
                        if contract_target_id is not None
                        else None
                    ),
                )
            references.append(LedgerTargetReference(**constructor_row))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{context}: reference {row.get('name')!r} is invalid: {error}"
            ) from error
    if schema_version == 2:
        _validate_target_reference_hierarchy(
            raw.get("hierarchy"),
            references=references,
            context=context,
        )
    return tuple(references)


def _validate_target_reference_hierarchy(
    raw_hierarchy: object,
    *,
    references: list[LedgerTargetReference],
    context: str,
) -> None:
    """Validate normalized catalogs against every denormalized reference seed."""

    hierarchy = _require_mapping(raw_hierarchy, context=f"{context} hierarchy")
    providers = _require_mapping(
        hierarchy.get("providers"), context=f"{context} hierarchy.providers"
    )
    categories = _require_mapping(
        hierarchy.get("categories"), context=f"{context} hierarchy.categories"
    )
    if not providers or not categories:
        raise ValueError(f"{context}: hierarchy catalogs must be non-empty.")
    for reference in references:
        seed = reference.hierarchy
        if seed is None:
            raise ValueError(
                f"{context}: reference {reference.name!r} has no hierarchy seed."
            )
        provider = _require_mapping(
            providers.get(seed.provider.id),
            context=f"{context} provider {seed.provider.id!r}",
        )
        category = _require_mapping(
            categories.get(seed.category.id),
            context=f"{context} category {seed.category.id!r}",
        )
        if provider.get("label") != seed.provider.label:
            raise ValueError(
                f"{context}: reference {reference.name!r} provider label does "
                "not match the normalized catalog."
            )
        if (
            category.get("label") != seed.category.label
            or category.get("provider_id") != seed.provider.id
        ):
            raise ValueError(
                f"{context}: reference {reference.name!r} category does not "
                "match the normalized catalog."
            )


def _typed_geography_vintage_aliases(
    resolved_spec: object | None,
    *,
    country: str,
) -> Mapping[str, frozenset[str]]:
    """Resolve each typed geography layer to its closed authority aliases.

    The geography domain owns the layer-to-vintage-reference binding, and the
    resolved vintage registry owns that reference's content-pinned value.  A
    consumer selector may use only the full typed id, its country-shortened id,
    or that resolved authority value; no year-shaped alias is inferred.
    """

    if resolved_spec is None:
        return MappingProxyType({})
    try:
        geography_domain = resolved_spec.domain("geography")  # type: ignore[attr-defined]
    except KeyError:
        return MappingProxyType({})
    geography = _require_mapping(
        geography_domain.to_wire(), context="typed geography domain"
    )
    assignment = _require_mapping(
        geography.get("assignment"), context="typed geography assignment"
    )
    layer_vintages = _require_mapping(
        assignment.get("layer_vintages", {}),
        context="typed geography assignment.layer_vintages",
    )
    authorities = _require_mapping(
        getattr(resolved_spec, "vintage_authorities", {}),
        context="resolved vintage authorities",
    )
    records = _require_mapping(
        authorities.get("records", {}),
        context="resolved vintage authorities.records",
    )
    aliases_by_layer: dict[str, frozenset[str]] = {}
    for raw_layer, raw_reference in layer_vintages.items():
        layer = _require_non_empty_string(
            raw_layer,
            field_name="geography layer",
            context="typed geography assignment.layer_vintages",
        )
        reference = _require_non_empty_string(
            raw_reference,
            field_name=f"{layer} vintage reference",
            context="typed geography assignment.layer_vintages",
        )
        if not reference.startswith("vintage:"):
            raise ValueError(
                f"typed geography layer {layer!r} must bind a vintage: reference, "
                f"got {reference!r}."
            )
        record_id = reference.removeprefix("vintage:")
        record = records.get(record_id.casefold())
        if not isinstance(record, Mapping):
            raise ValueError(
                f"typed geography layer {layer!r} has dangling vintage "
                f"reference {reference!r}."
            )
        if record.get("kind") != "geography_vintage_ref":
            raise ValueError(
                f"typed geography layer {layer!r} reference {reference!r} "
                "does not resolve to a geography_vintage_ref."
            )
        authority_value = record.get("value")
        if not isinstance(authority_value, (str, int)) or isinstance(
            authority_value, bool
        ):
            raise ValueError(
                f"typed geography layer {layer!r} reference {reference!r} has "
                "no string/integer authority value."
            )
        aliases = {record_id, str(authority_value)}
        country_prefix = f"{country}_"
        if record_id.startswith(country_prefix):
            aliases.add(record_id.removeprefix(country_prefix))
        aliases_by_layer[layer] = frozenset(aliases)
    return MappingProxyType(aliases_by_layer)


def _validate_target_profile(
    raw: Mapping[str, Any],
    references: tuple[LedgerTargetReference, ...],
    *,
    country: str,
    geography_spine: GeographySpineManifest | None,
    resolved_spec: object | None,
) -> Mapping[str, Any]:
    """Validate the versioned consumer-side calibration selection contract.

    Schema 1 remains the historical hierarchy-only profile. Schema 2 adds the
    declaration fields needed to make a future target surface auditable
    without carrying target values: named criticality/tolerance tiers, named
    basis periods, an exact-period posture, and explicit geography vintages on
    every subnational selector. This validates schema policy only; it does not
    apply tier tolerances or ``target_role`` to runtime calibration or gates.
    """

    profile = raw.get("target_profile", {})
    if not isinstance(profile, Mapping):
        raise ValueError("target_references.json: target_profile must be an object.")
    schema_version = profile.get("schema_version", 1)
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ValueError(
            "target_references.json: target_profile.schema_version must be an "
            f"integer 1 or 2, got {schema_version!r}."
        )
    if schema_version == 1:
        return _freeze_gate_parameter(profile, path="target_profile")
    if schema_version != 2:
        raise ValueError(
            "target_references.json: target_profile.schema_version must be 1 "
            f"or 2, got {schema_version!r}."
        )

    allowed_profile_keys = {
        "schema_version",
        "required_families",
        "criticality_tiers",
        "basis_periods",
        "hierarchy_reconciliations",
    }
    unknown_profile_keys = sorted(set(profile) - allowed_profile_keys)
    if unknown_profile_keys:
        raise ValueError(
            "target_references.json: target_profile has unknown key(s) "
            f"{unknown_profile_keys}."
        )

    raw_families = profile.get("required_families")
    if not isinstance(raw_families, list) or not raw_families:
        raise ValueError(
            "target_references.json: target_profile.required_families must be "
            "a non-empty list."
        )
    required_families = tuple(
        _require_non_empty_string(
            family,
            field_name="required_families entry",
            context="target_references.json",
        )
        for family in raw_families
    )
    if len(set(required_families)) != len(required_families):
        raise ValueError(
            "target_references.json: target_profile.required_families must be unique."
        )

    tiers = profile.get("criticality_tiers")
    if not isinstance(tiers, Mapping) or not tiers:
        raise ValueError(
            "target_references.json: target_profile.criticality_tiers must be "
            "a non-empty object."
        )
    normalized_tiers: dict[str, tuple[str, float | None]] = {}
    for raw_tier_id, raw_tier in tiers.items():
        tier_id = _require_non_empty_string(
            raw_tier_id,
            field_name="criticality tier id",
            context="target_references.json",
        )
        if not isinstance(raw_tier, Mapping):
            raise ValueError(
                f"target_references.json: criticality tier {tier_id!r} must be "
                "an object."
            )
        unknown_tier_keys = sorted(
            set(raw_tier) - {"criticality", "relative_tolerance", "description"}
        )
        if unknown_tier_keys:
            raise ValueError(
                f"target_references.json: criticality tier {tier_id!r} has "
                f"unknown key(s) {unknown_tier_keys}."
            )
        criticality = _require_non_empty_string(
            raw_tier.get("criticality"),
            field_name="criticality",
            context=f"criticality tier {tier_id!r}",
        )
        if criticality not in CHECK_CRITICALITY_SET:
            raise ValueError(
                f"target_references.json: criticality tier {tier_id!r} uses "
                f"unknown criticality {criticality!r}."
            )
        raw_tolerance = raw_tier.get("relative_tolerance")
        if raw_tolerance is None:
            tolerance = None
        elif (
            isinstance(raw_tolerance, bool)
            or not isinstance(raw_tolerance, (int, float))
            or not math.isfinite(float(raw_tolerance))
            or not 0.0 < float(raw_tolerance) <= 1.0
        ):
            raise ValueError(
                f"target_references.json: criticality tier {tier_id!r} "
                "relative_tolerance must be null or a finite number in (0, 1]."
            )
        else:
            tolerance = float(raw_tolerance)
        normalized_tiers[tier_id] = (criticality, tolerance)

    basis_periods = profile.get("basis_periods")
    if not isinstance(basis_periods, Mapping) or not basis_periods:
        raise ValueError(
            "target_references.json: target_profile.basis_periods must be a "
            "non-empty object."
        )
    normalized_periods: dict[str, tuple[object, str]] = {}
    for raw_basis_id, raw_basis in basis_periods.items():
        basis_id = _require_non_empty_string(
            raw_basis_id,
            field_name="basis period id",
            context="target_references.json",
        )
        if not isinstance(raw_basis, Mapping):
            raise ValueError(
                f"target_references.json: basis period {basis_id!r} must be an object."
            )
        unknown_basis_keys = sorted(
            set(raw_basis)
            - {
                "period",
                "basis",
                "fact_period_type",
                "mismatch_policy",
                "survey_year",
                "income_reference_offset_years",
                "description",
            }
        )
        if unknown_basis_keys:
            raise ValueError(
                f"target_references.json: basis period {basis_id!r} has unknown "
                f"key(s) {unknown_basis_keys}."
            )
        period = raw_basis.get("period")
        if (
            period is None
            or isinstance(period, bool)
            or not isinstance(period, (int, str))
        ):
            raise ValueError(
                f"target_references.json: basis period {basis_id!r} must declare "
                "period as an integer or non-empty string."
            )
        if isinstance(period, str) and not period.strip():
            raise ValueError(
                f"target_references.json: basis period {basis_id!r} must declare "
                "period as an integer or non-empty string."
            )
        _require_non_empty_string(
            raw_basis.get("basis"),
            field_name="basis",
            context=f"basis period {basis_id!r}",
        )
        fact_period_type = _require_non_empty_string(
            raw_basis.get("fact_period_type"),
            field_name="fact_period_type",
            context=f"basis period {basis_id!r}",
        )
        if raw_basis.get("mismatch_policy") != "requires_source_projection":
            raise ValueError(
                f"target_references.json: basis period {basis_id!r} must set "
                "mismatch_policy='requires_source_projection'."
            )
        survey_year = raw_basis.get("survey_year")
        income_offset = raw_basis.get("income_reference_offset_years")
        if survey_year is not None or income_offset is not None:
            if (
                isinstance(survey_year, bool)
                or not isinstance(survey_year, int)
                or isinstance(income_offset, bool)
                or not isinstance(income_offset, int)
            ):
                raise ValueError(
                    f"target_references.json: basis period {basis_id!r} must "
                    "declare integer survey_year and "
                    "income_reference_offset_years together."
                )
            try:
                numeric_period = int(period)
            except ValueError as error:
                raise ValueError(
                    f"target_references.json: basis period {basis_id!r} with "
                    "an income-reference offset must use a numeric period."
                ) from error
            if numeric_period != survey_year + income_offset:
                raise ValueError(
                    f"target_references.json: basis period {basis_id!r} period "
                    f"{period!r} does not equal survey_year {survey_year!r} plus "
                    f"income_reference_offset_years {income_offset!r}."
                )
        normalized_periods[basis_id] = (period, fact_period_type)

    geography_vintage_aliases = _typed_geography_vintage_aliases(
        resolved_spec,
        country=country,
    )

    names = [reference.name for reference in references]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(
            f"target_references.json: duplicate reference name(s) {duplicates}."
        )

    for reference in references:
        context = f"target reference {reference.name!r}"
        role = reference.metadata.get("target_role")
        if role not in {"calibration", "validation"}:
            raise ValueError(
                f"target_references.json: {context} metadata.target_role must be "
                "'calibration' or 'validation'."
            )
        tier_id = reference.metadata.get("criticality_tier", "")
        if tier_id not in normalized_tiers:
            raise ValueError(
                f"target_references.json: {context} names unknown "
                f"criticality_tier {tier_id!r}."
            )
        tier_criticality, tier_tolerance = normalized_tiers[tier_id]
        if reference.metadata.get("criticality") != tier_criticality:
            raise ValueError(
                f"target_references.json: {context} criticality does not match "
                f"tier {tier_id!r}."
            )
        if role == "calibration" and tier_tolerance is None:
            raise ValueError(
                f"target_references.json: calibration {context} uses tier "
                f"{tier_id!r} without a relative tolerance."
            )
        if role == "validation" and (
            tier_criticality != "diagnostic" or tier_tolerance is not None
        ):
            raise ValueError(
                f"target_references.json: validation {context} must use a "
                "diagnostic tier with no calibration tolerance."
            )

        basis_id = reference.metadata.get("basis_period", "")
        if basis_id not in normalized_periods:
            raise ValueError(
                f"target_references.json: {context} names unknown basis_period "
                f"{basis_id!r}."
            )
        basis_period, fact_period_type = normalized_periods[basis_id]
        if not period_values_semantically_equal(
            reference.period, basis_period, declared_type=fact_period_type
        ):
            raise ValueError(
                f"target_references.json: {context} period {reference.period!r} "
                f"does not match basis period {basis_id!r}."
            )
        basis_type_hint = period_type_hint(basis_period)
        if basis_type_hint and basis_type_hint != fact_period_type:
            raise ValueError(
                f"target_references.json: basis period {basis_id!r} value "
                f"{basis_period!r} implies period type {basis_type_hint!r}, not "
                f"declared fact_period_type {fact_period_type!r}."
            )
        reference_type_hint = period_type_hint(reference.period)
        if reference_type_hint and reference_type_hint != fact_period_type:
            raise ValueError(
                f"target_references.json: {context} period {reference.period!r} "
                f"implies period type {reference_type_hint!r}, not basis "
                f"fact_period_type {fact_period_type!r}."
            )
        selector_period_type = str(reference.ledger_selector.get("period_type", ""))
        if selector_period_type != fact_period_type:
            raise ValueError(
                f"target_references.json: {context} selector period_type "
                f"{selector_period_type!r} does not match basis period "
                f"{basis_id!r} fact_period_type {fact_period_type!r}."
            )
        if reference.period_match_policy != "exact":
            raise ValueError(
                f"target_references.json: {context} must set "
                "period_match_policy='exact'; stale observations require an "
                "explicit Chronicle source_projection."
            )
        if reference.assertion_policy != "allow_source_projection":
            raise ValueError(
                f"target_references.json: {context} must set "
                "assertion_policy='allow_source_projection' so an explicitly "
                "projected fact can satisfy the declared basis period."
            )

        geography_level = str(reference.ledger_selector.get("geography_level", ""))
        if geography_level and geography_level not in {"country", "national"}:
            selector_vintage = str(
                reference.ledger_selector.get("geography_vintage", "")
            )
            metadata_vintage = reference.metadata.get("geography_vintage", "")
            if not selector_vintage or selector_vintage != metadata_vintage:
                raise ValueError(
                    f"target_references.json: subnational {context} must bind the "
                    "same non-empty geography_vintage in its selector and metadata."
                )
            accepted_typed_aliases = geography_vintage_aliases.get(geography_level)
            if accepted_typed_aliases is None:
                raise ValueError(
                    f"target_references.json: subnational {context} uses geography "
                    f"layer {geography_level!r}, but the authoritative typed "
                    "geography layer-vintage registry does not declare it."
                )
            if selector_vintage not in accepted_typed_aliases:
                raise ValueError(
                    f"target_references.json: {context} geography vintage "
                    f"{selector_vintage!r} is not an exact typed authority alias "
                    f"for layer {geography_level!r}; expected one of "
                    f"{sorted(accepted_typed_aliases)!r}."
                )
            if geography_spine is not None and (
                geography_level == geography_spine.geography_spine.geography_level
            ):
                spine = geography_spine.geography_spine
                legacy_nis_vintage = reference.metadata.get("nis_vintage")
                if legacy_nis_vintage is not None and legacy_nis_vintage not in {
                    spine.vintage,
                    *accepted_typed_aliases,
                }:
                    raise ValueError(
                        f"target_references.json: {context} legacy "
                        f"nis_vintage {legacy_nis_vintage!r} does not identify "
                        f"the declared spine vintage {spine.vintage!r}."
                    )

    calibrated_families = {
        reference.family
        for reference in references
        if reference.metadata.get("target_role") == "calibration"
    }
    missing_families = sorted(set(required_families) - calibrated_families)
    if missing_families:
        raise ValueError(
            "target_references.json: target_profile.required_families has no "
            f"calibration reference for {missing_families}."
        )
    return _freeze_gate_parameter(profile, path="target_profile")


def _validate_local_target_references(
    raw: Mapping[str, Any],
    *,
    country: str,
    crosswalk: Mapping[str, Any] | None,
) -> tuple[LedgerTargetReference, ...]:
    """Validate a ``local_target_references.json`` resource."""

    context = "local_target_references.json"
    if crosswalk is None:
        raise ValueError(
            f"{context}: local target references require local_area_crosswalk.json."
        )
    rosters = _local_area_rosters(crosswalk, context=context)
    references = _validate_target_references(raw, country=country)
    names = [reference.name for reference in references]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"{context}: duplicate reference name(s) {duplicates}.")
    for reference in references:
        if "@" not in reference.name:
            raise ValueError(
                f"{context}: reference {reference.name!r} must use "
                "target_id@geography_id naming."
            )
        contract_target_id, geography_id = reference.name.rsplit("@", 1)
        if not contract_target_id or not geography_id:
            raise ValueError(
                f"{context}: reference {reference.name!r} must use "
                "target_id@geography_id naming."
            )
        selector = reference.ledger_selector
        selector_level = selector.get("geography_level")
        selector_id = selector.get("geography_id")
        if not selector_level or not selector_id:
            raise ValueError(
                f"{context}: reference {reference.name!r} must pin "
                "ledger_selector.geography_level and geography_id."
            )
        # An aliased cell selects under the roster code and the publisher's
        # alias code(s); the roster code leads the list and names the row, and
        # the aliases are declared on the row's metadata (microcosm#929).
        declared_aliases = {
            code.strip()
            for code in str(reference.metadata.get("geography_id_aliases") or "").split(
                ","
            )
            if code.strip()
        }
        if isinstance(selector_id, list):
            codes = [str(code) for code in selector_id]
            if (
                not codes
                or codes[0] != geography_id
                or set(codes[1:]) != declared_aliases
                or not declared_aliases
            ):
                raise ValueError(
                    f"{context}: reference {reference.name!r} selector "
                    f"geography_id {selector_id!r} must lead with the roster "
                    "code and list exactly the declared geography_id_aliases."
                )
        elif str(selector_id) != geography_id:
            raise ValueError(
                f"{context}: reference {reference.name!r} geography id does not "
                f"match selector geography_id {selector_id!r}."
            )
        roster = rosters.get(str(selector_level))
        if roster is None:
            raise ValueError(
                f"{context}: reference {reference.name!r} uses unknown "
                f"geography level {selector_level!r}."
            )
        if geography_id not in roster["area_ids"]:
            raise ValueError(
                f"{context}: reference {reference.name!r} geography id "
                f"{geography_id!r} is outside the {selector_level!r} roster "
                f"for expected vintage {roster['expected_vintage']!r}."
            )
        if reference.metadata.get("contract_target_id") not in {"", contract_target_id}:
            raise ValueError(
                f"{context}: reference {reference.name!r} metadata "
                "contract_target_id must match the name prefix."
            )
    return references


def _local_area_rosters(
    crosswalk: Mapping[str, Any],
    *,
    context: str,
) -> dict[str, dict[str, Any]]:
    levels = crosswalk.get("levels")
    if not isinstance(levels, Mapping):
        raise ValueError(f"{context}: local_area_crosswalk.json must expose levels.")
    rosters: dict[str, dict[str, Any]] = {}
    for level, payload in levels.items():
        if not isinstance(payload, Mapping):
            raise ValueError(
                f"{context}: local_area_crosswalk level {level!r} must be an object."
            )
        area_ids = payload.get("area_ids")
        if not isinstance(area_ids, list) or not area_ids:
            raise ValueError(
                f"{context}: local_area_crosswalk level {level!r} must expose "
                "a non-empty area_ids list."
            )
        rosters[str(level)] = {
            "area_ids": frozenset(str(area_id) for area_id in area_ids),
            "expected_vintage": payload.get("expected_vintage", ""),
        }
    return rosters


# ---------------------------------------------------------------------------
# The country spec
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CountryResourceRow:
    """One row in the authoritative typed country-resource manifest.

    ``path`` is a normalized POSIX path relative to the country directory;
    ``kind`` selects the compiler domain; and ``schema_id`` names the closed
    schema used for that domain.  The generation-0 compatibility reader turns
    each historical bare filename into an explicit ``legacy_json`` row with
    schema id ``legacy_json``.  That inference is deliberately visible on the
    resolved object instead of surviving as a second, implicit inventory.
    """

    path: str
    kind: str
    schema_id: str

    def __post_init__(self) -> None:
        path = _require_non_empty_string(
            self.path, field_name="path", context="country_package.json resource"
        )
        normalized = PurePosixPath(path)
        if (
            normalized.is_absolute()
            or path == "."
            or path != normalized.as_posix()
            or any(part in {"", ".", ".."} for part in normalized.parts)
        ):
            raise ValueError(
                "country_package.json resource: path must be a normalized "
                f"local POSIX path, got {path!r}."
            )
        if not re.fullmatch(r"[a-z0-9_./-]+", path):
            raise ValueError(
                "country_package.json resource: path contains characters "
                f"outside [a-z0-9_./-]: {path!r}."
            )
        if path == "country_package.json":
            raise ValueError(
                "country_package.json resource: the manifest cannot declare "
                "itself as a resource."
            )
        if normalized.name in _GENERATED_LOCK_FILENAMES:
            raise ValueError(
                "country_package.json resource: generated locks cannot be "
                "authored manifest resources."
            )
        kind = _require_non_empty_string(
            self.kind, field_name="kind", context="country_package.json resource"
        )
        if kind not in ALLOWED_COUNTRY_RESOURCE_KINDS:
            raise ValueError(
                "country_package.json resource: unknown kind "
                f"{kind!r}; expected one of "
                f"{sorted(ALLOWED_COUNTRY_RESOURCE_KINDS)}."
            )
        _require_non_empty_string(
            self.schema_id,
            field_name="schema_id",
            context="country_package.json resource",
        )

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> CountryResourceRow:
        """Validate and freeze one typed ``{path, kind, schema_id}`` row."""

        raw = _require_mapping(raw, context="country_package.json resource")
        unknown = sorted(set(raw) - {"path", "kind", "schema_id"})
        if unknown:
            raise ValueError(
                "country_package.json resource: unknown field(s) "
                f"{unknown}; typed rows are closed-world."
            )
        return cls(
            path=raw.get("path"),
            kind=raw.get("kind"),
            schema_id=raw.get("schema_id"),
        )

    @classmethod
    def from_legacy_path(cls, path: Any) -> CountryResourceRow:
        """Make the explicit generation-0 row for one bare filename."""

        return cls(
            path=_require_non_empty_string(
                path,
                field_name="resource path",
                context="country_package.json",
            ),
            kind="legacy_json",
            schema_id=_LEGACY_RESOURCE_SCHEMA_ID,
        )


@dataclass(frozen=True)
class ResolvedCountrySpec:
    """A loaded, validated, content-hashed country package.

    Attributes:
        country: Country code (directory name and every resource's
            ``country`` field).
        policy: The package's standing policy line.
        resource_rows: Declared typed resources, in manifest order.
        resources: Compatibility projection of resource paths, in manifest
            order.
        sources: The source-stage manifest, when declared.
        support_spine: The support-spine manifest, when declared.
        geography_spine: The geography-spine manifest, when declared.
        target_references: Ledger target references, when declared.
        target_profile: The validated value-free target declaration carried by
            ``target_references.json``. Tier tolerances and target roles remain
            metadata until a separate runtime integration consumes them.
        gates: The gate selection, when declared.
        release_contract: The release contract, when declared.
        take_up_contract: The constants-era take-up compatibility view. For a
            generation-1 bundle this is compiled from typed YAML plus the
            generated engine ABI lock; packaged JSON is equality-attested
            migration evidence only.
        resource_hashes: Resource filename -> sha256 of its bytes (includes
            ``country_package.json`` itself).
        content_hashes: Typed resource path -> sha256 of its normative
            projection, for a generation-1 bundle. The spec engine separates
            each typed resource's normative content from its documentation
            (the fields its schema marks ``x-spec-surface: documentation``),
            and ``spec_sha256`` covers the normative content alone. This is
            that content for one resource. A cache key can use it in place of
            the byte hash (:meth:`fingerprint_excluding`), so that an edit to
            a description or a layout does not change the key; release
            manifests keep the byte hash. A ``legacy_json`` resource has no
            content hash: it has no schema to say what is documentation.
        resolved_spec: The canonical spec-engine object for a generation-1
            bundle, when compiled. It remains ``None`` for generation-0
            compatibility packages.
    """

    country: str
    policy: str
    resource_rows: tuple[CountryResourceRow, ...]
    sources: SourceManifest | None
    support_spine: SupportSpineManifest | None
    geography_spine: GeographySpineManifest | None
    target_references: tuple[LedgerTargetReference, ...]
    target_profile: Mapping[str, Any]
    local_target_references: tuple[LedgerTargetReference, ...]
    gates: GatesManifest | None
    release_contract: ReleaseContractManifest | None
    take_up_contract: Mapping[str, Any] | None
    resource_hashes: Mapping[str, str]
    resolved_spec: object | None = None
    content_hashes: Mapping[str, str] = field(
        default_factory=lambda: MappingProxyType({})
    )

    @property
    def resources(self) -> tuple[str, ...]:
        """Historical filename projection, derived from the typed rows."""

        return tuple(row.path for row in self.resource_rows)

    @property
    def fingerprint(self) -> str:
        """Composition fingerprint over every resource hash.

        Two checkouts with byte-identical specs share a fingerprint; any
        edited resource changes it. Release manifests record it so a build
        names exactly the spec content that produced it.
        """
        return compute_composition_fingerprint(self.resource_hashes.values())

    def fingerprint_excluding(
        self, excluded: Collection[str], *, by_content: Collection[str] = ()
    ) -> str:
        """Composition fingerprint over every resource hash but ``excluded``.

        A node whose computation reads none of the excluded resources keys on
        this rather than :attr:`fingerprint`, so an edit to one of them leaves
        the node a cache hit (microcosm#1301: the UK solve and its gate-only
        registers). The excluded names are bound too, under their own domain
        tag, so the value is never the fingerprint of a package that merely
        lacks those resources, and another exclusion set is another value.
        Release manifests keep recording :attr:`fingerprint`.

        A resource in ``by_content`` enters by its content hash
        (:attr:`content_hashes`), not by its byte hash. An edit to its
        documentation, or a new layout of the file, then leaves the value as
        it was, and an edit to its content changes it. Those names are bound
        under a second domain tag, so the value is never one that hashes the
        same resources by their bytes.

        Raises:
            TypeError: If ``excluded`` or ``by_content`` is a single string.
            ValueError: If a name is not a declared resource, or is
                ``country_package.json``, which declares the roster itself;
                if a ``by_content`` name has no content hash, or is also
                excluded.
        """
        if isinstance(excluded, str) or isinstance(by_content, str):
            raise TypeError("fingerprint_excluding takes a collection of names.")
        names = frozenset(excluded)
        content_names = frozenset(by_content)
        if "country_package.json" in names:
            raise ValueError(
                "country_package.json declares the resource roster and cannot "
                "be excluded from a fingerprint."
            )
        undeclared = sorted(names - set(self.resource_hashes))
        if undeclared:
            raise ValueError(
                f"{self.country}: cannot exclude undeclared resource(s) "
                f"{undeclared} from the fingerprint."
            )
        if content_names & names:
            raise ValueError(
                f"{self.country}: resource(s) {sorted(content_names & names)} "
                "cannot be both excluded and hashed by content."
            )
        without_content = sorted(content_names - set(self.content_hashes))
        if without_content:
            raise ValueError(
                f"{self.country}: resource(s) {without_content} have no content hash."
            )
        tags = [
            hashlib.sha256(
                b"microcosm-country-spec/excluding/1\n"
                + "\n".join(sorted(names)).encode("utf-8")
            ).hexdigest()
        ]
        if content_names:
            tags.append(
                hashlib.sha256(
                    b"microcosm-country-spec/by-content/1\n"
                    + "\n".join(sorted(content_names)).encode("utf-8")
                ).hexdigest()
            )
        return compute_composition_fingerprint(
            (
                *(
                    self.content_hashes[name] if name in content_names else digest
                    for name, digest in self.resource_hashes.items()
                    if name not in names
                ),
                *tags,
            )
        )


# Compatibility is an exact alias, not a parallel representation. Existing
# annotations and imports continue to work while every loader caller receives
# the single resolved country object.
CountrySpec = ResolvedCountrySpec


#: Resources a package may no longer declare, and the name each has now. The
#: full loader reads a missing check file as a country with no checks, so a
#: package naming the old file is refused instead.
_RENAMED_RESOURCES = {"gates.json": "checks.json"}


def _resolve_country_resource_rows(
    resources_field: Any,
) -> tuple[CountryResourceRow, ...]:
    """Resolve legacy filenames or typed rows into the one manifest shape."""

    if not isinstance(resources_field, list):
        raise ValueError("country_package.json: resources must be a list.")
    if not resources_field:
        raise ValueError("country_package.json: resources must not be empty.")

    rows: list[CountryResourceRow] = []
    for index, raw in enumerate(resources_field):
        try:
            row = (
                CountryResourceRow.from_mapping(raw)
                if isinstance(raw, Mapping)
                else CountryResourceRow.from_legacy_path(raw)
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"country_package.json: resources[{index}] is invalid: {error}"
            ) from error
        rows.append(row)

    paths = [row.path for row in rows]
    duplicates = sorted({path for path in paths if paths.count(path) > 1})
    if duplicates:
        raise ValueError(
            f"country_package.json: duplicate resource path(s) {duplicates}."
        )
    for path in paths:
        if path in _RENAMED_RESOURCES:
            raise ValueError(
                f"country_package.json: resource {path} was renamed "
                f"{_RENAMED_RESOURCES[path]}."
            )
    return tuple(rows)


def _country_resource_path(root: Path, path: str) -> Path:
    """Resolve a validated manifest path below ``root``."""

    return root.joinpath(*PurePosixPath(path).parts)


def _typed_compatibility_projection(
    resolved_spec: object,
    *,
    kind: str,
    field: str,
) -> Mapping[str, Any] | None:
    """Return one migration projection from the authoritative typed domain.

    Compatibility JSON may coexist with a generation-1 bundle while legacy
    consumers migrate.  The value exposed to those consumers must nevertheless
    come from the typed domain; the JSON copy is only generated evidence that
    is asserted below, never a second authority.
    """

    try:
        domain = resolved_spec.domain(kind)  # type: ignore[attr-defined]
    except KeyError:
        return None
    wire = domain.to_wire()
    if not isinstance(wire, Mapping):  # pragma: no cover - typed model invariant
        raise ValueError(f"{kind}: normalized typed domain is not an object.")
    if kind == "sources" and field == "stage_manifest":
        metadata = wire.get("stage_manifest")
        stages = wire.get("stages")
        if not isinstance(metadata, Mapping) or not isinstance(stages, list):
            return None
        projection = {**metadata, "stages": stages}
    elif kind == "spine" and field == "support_source_pool":
        metadata = wire.get("support_source_pool_metadata")
        support_source_pool = wire.get("support_source_pool")
        if not isinstance(metadata, Mapping) or not isinstance(
            support_source_pool, Mapping
        ):
            return None
        projection = {**metadata, "support_spine": support_source_pool}
    else:
        projection = wire.get(field)
    if projection is None:
        return None
    if not isinstance(projection, Mapping):  # pragma: no cover - schema invariant
        raise ValueError(f"{kind}/{field}: compatibility projection is not an object.")
    return projection


def _select_compatibility_payload(
    *,
    resolved_spec: object | None,
    kind: str,
    field: str,
    legacy_name: str,
    legacy_payload: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    """Select the typed projection and attest any packaged legacy copy."""

    if resolved_spec is None:
        return legacy_payload
    projection = _typed_compatibility_projection(
        resolved_spec,
        kind=kind,
        field=field,
    )
    if projection is None:
        return legacy_payload
    if legacy_payload is not None and projection != legacy_payload:
        raise ValueError(
            f"{legacy_name}: packaged compatibility JSON differs from the "
            f"authoritative {kind}/{field} bundle projection."
        )
    return projection


def _attest_be_typed_geography_compatibility(
    *,
    resolved_spec: object,
    legacy_manifest: GeographySpineManifest,
) -> None:
    """Fail closed when typed and generation-0 geography facts drift.

    The F0 Belgian bundle is deliberately minimal.  Its typed geography domain
    can represent the assignment kernel, geography level, derived code column,
    layer-vintage binding, and exact-vintage refusal posture, so those shared
    facts are equality-attested here.  The generation-0 ``method``, clone count,
    collision guard, and detailed assignment-source citation have no field in
    the approved geography schema.  They remain read-only compatibility facts
    in ``geography_spine.json`` until a later schema migration; this check must
    not pretend they were compiled from YAML.
    """

    try:
        domain = resolved_spec.domain("geography")  # type: ignore[attr-defined]
    except KeyError:
        return
    geography = _require_mapping(domain.to_wire(), context="geography")
    assignment = _require_mapping(
        geography.get("assignment"), context="geography.assignment"
    )
    kernels = _require_mapping(
        assignment.get("kernels"), context="geography.assignment.kernels"
    )
    layer_vintages = _require_mapping(
        assignment.get("layer_vintages", {}),
        context="geography.assignment.layer_vintages",
    )
    spine = legacy_manifest.geography_spine

    mismatches: list[str] = []

    def require_equal(field: str, typed: object, legacy: object) -> None:
        if typed != legacy:
            mismatches.append(f"{field}: typed={typed!r}, legacy={legacy!r}")

    require_equal("phase", geography.get("phase"), "legacy")
    require_equal(
        "assignment/kernels/assign <-> geography_spine/stage",
        kernels.get("assign"),
        f"kernel:{spine.stage}",
    )
    require_equal(
        "assignment/anchor <-> geography_spine/geography_level",
        assignment.get("anchor"),
        spine.geography_level,
    )

    derive = assignment.get("derive")
    typed_derives_code = isinstance(derive, list) and spine.code_column in derive
    require_equal(
        "assignment/derive <-> geography_spine/code_column membership",
        typed_derives_code,
        True,
    )

    code_system = spine.code_system
    country_prefix = f"{legacy_manifest.country}_"
    qualified_code_system = (
        code_system
        if code_system.startswith(country_prefix)
        else f"{legacy_manifest.country}_{code_system}"
    )
    expected_vintage_ref = f"vintage:{qualified_code_system}_{spine.vintage}"
    require_equal(
        "assignment/layer_vintages <-> geography_spine/code_system+vintage",
        layer_vintages.get(spine.geography_level),
        expected_vintage_ref,
    )

    assertions = assignment.get("assertions")
    validation = assignment.get("validation")
    typed_exact = (
        isinstance(assertions, list) and "geography_vintage_exact" in assertions
    )
    typed_refuses = isinstance(validation, list) and "vintage_refusal" in validation
    legacy_refuses = spine.vintage_policy == "error"
    require_equal(
        "assignment/assertions/geography_vintage_exact "
        "<-> geography_spine/vintage_policy",
        typed_exact,
        legacy_refuses,
    )
    require_equal(
        "assignment/validation/vintage_refusal <-> geography_spine/vintage_policy",
        typed_refuses,
        legacy_refuses,
    )

    draw = assignment.get("draw")
    typed_draws_anchor = isinstance(draw, Mapping) and spine.geography_level in draw
    require_equal(
        "assignment/draw anchor <-> geography_spine/geography_level",
        typed_draws_anchor,
        True,
    )
    draw_row = draw.get(spine.geography_level) if isinstance(draw, Mapping) else None
    draw_contract = draw_row if isinstance(draw_row, Mapping) else {}
    if spine.constrain_to_column == "region_nuts1":
        require_equal(
            "assignment/draw/universe <-> geography_spine/constrain_to_column",
            draw_contract.get("universe"),
            f"{spine.geography_level}_within_nuts1",
        )
        typed_preserves_constraint = (
            isinstance(assertions, list) and "source_nuts1_preserved" in assertions
        )
        require_equal(
            "assignment/assertions/source_nuts1_preserved "
            "<-> geography_spine/constrain_to_column",
            typed_preserves_constraint,
            True,
        )
    elif spine.constrain_to_column == "":
        # Donor support has no observed Belgian region to preserve.
        require_equal(
            "assignment/draw/universe <-> geography_spine/constrain_to_column",
            draw_contract.get("universe"),
            f"{spine.geography_level}_nationally",
        )
        require_equal(
            "assignment/assertions/source_nuts1_preserved "
            "<-> geography_spine/constrain_to_column",
            isinstance(assertions, list) and "source_nuts1_preserved" in assertions,
            False,
        )
    else:
        mismatches.append(
            "geography_spine/constrain_to_column: typed BE compatibility "
            f"has no projection for legacy={spine.constrain_to_column!r}"
        )

    if mismatches:
        details = "\n".join(f"- {mismatch}" for mismatch in mismatches)
        raise ValueError(
            "geography_spine.json: typed geography compatibility drift; "
            "generation-1 shared facts must match generation-0 evidence:\n"
            f"{details}"
        )


def _compile_typed_take_up_compatibility_projection(
    take_up: Mapping[str, Any],
    sources: Mapping[str, Any],
    *,
    root: Path,
) -> Mapping[str, Any]:
    """Compile normalized typed domains to the constants-era contract view."""

    from microcosm.build.spec_engine import (
        assert_engine_abi_lock_current,
        load_schema_registry,
        project_legacy_take_up_contract,
        validate_take_up_semantics,
    )

    validate_take_up_semantics(take_up, sources_document=sources)
    engine_abi_lock = assert_engine_abi_lock_current(
        root,
        {"take_up": take_up, "sources": sources},
        schema_registry=load_schema_registry(),
    )
    if engine_abi_lock is None:  # pragma: no cover - take_up is present above
        raise ValueError("typed take-up unexpectedly produced no engine ABI lock")
    return project_legacy_take_up_contract(
        take_up,
        engine_abi_lock=engine_abi_lock,
        sources_document=sources,
    )


def _typed_take_up_compatibility_projection(
    resolved_spec: object,
    *,
    root: Path,
) -> Mapping[str, Any] | None:
    """Compile the resolved take-up domain to its constants-era contract view."""

    try:
        take_up_domain = resolved_spec.domain("take_up")  # type: ignore[attr-defined]
    except KeyError:
        return None
    take_up = take_up_domain.to_wire()
    if not isinstance(take_up, Mapping):  # pragma: no cover - typed invariant
        raise ValueError("take_up: normalized typed domain is not an object.")

    try:
        sources_domain = resolved_spec.domain("sources")  # type: ignore[attr-defined]
    except KeyError:
        sources: Mapping[str, Any] = {}
    else:
        sources_value = sources_domain.to_wire()
        if not isinstance(sources_value, Mapping):  # pragma: no cover
            raise ValueError("sources: normalized typed domain is not an object.")
        sources = sources_value
    return _compile_typed_take_up_compatibility_projection(
        take_up,
        sources,
        root=root,
    )


def _select_take_up_compatibility_payload(
    *,
    resolved_spec: object | None,
    root: Path,
    legacy_payload: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    """Prefer the typed projection and attest the frozen migration evidence."""

    if resolved_spec is None:
        return legacy_payload
    projection = _typed_take_up_compatibility_projection(
        resolved_spec,
        root=root,
    )
    if projection is None:
        return legacy_payload
    if legacy_payload is not None and projection != legacy_payload:
        raise ValueError(
            "take_up_contract.json: packaged compatibility JSON differs from "
            "the authoritative take_up bundle projection."
        )
    return projection


def country_engine_abi_lock_check_environment(country: str) -> dict[str, str]:
    """Hand this process's check of a country's lock file to a child process.

    The result holds the record of the check of the packaged
    ``engine_abi.lock.json`` (the package directory that
    :func:`load_country_take_up_contract_projection` reads) that this process
    passed, or is empty when no attested check passed here; see
    :func:`microcosm.build.spec_engine.engine_abi.engine_abi_lock_check_environment`.
    """

    from microcosm.build.spec_engine.engine_abi import (
        engine_abi_lock_check_environment,
    )

    root = Path(str(importlib_resources.files("microcosm.build").joinpath(country)))
    return engine_abi_lock_check_environment(root)


def load_country_take_up_contract_projection(
    country: str | Path,
) -> Mapping[str, Any] | None:
    """Load only the manifest-declared typed take-up compatibility surface.

    Some legacy US modules construct static registries during package import.
    Sending those imports through the complete bundle resolver would create a
    bootstrap cycle (and make an unrelated domain edit break module import).
    This narrow CountrySpec seam uses the same strict parser, schema defaults,
    normalizer, semantic validator, and ABI-lock projector as the full loader,
    but reads only ``sources`` and ``take_up``. It imports no country runtime
    and no Python authority constants.

    Generation-0 packages retain their legacy JSON reader. In generation 1,
    packaged JSON is compared as frozen migration evidence and never selected
    as the returned authority.
    """

    if isinstance(country, Path):
        root = country
    else:
        root = Path(str(importlib_resources.files("microcosm.build").joinpath(country)))
    package_path = root / "country_package.json"
    package = _require_mapping(
        json.loads(package_path.read_text(encoding="utf-8")),
        context="country_package.json",
    )
    resource_rows = _resolve_country_resource_rows(package.get("resources", []))
    typed_manifest = package.get("schema_version") == 1 and all(
        isinstance(row, Mapping) for row in package.get("resources", ())
    )
    legacy_rows = [
        row
        for row in resource_rows
        if row.kind == "legacy_json" and row.path == "take_up_contract.json"
    ]
    if len(legacy_rows) > 1:  # pragma: no cover - duplicate paths rejected above
        raise ValueError("country_package.json: duplicate take-up evidence rows.")
    legacy_payload = (
        _require_mapping(
            json.loads(
                _country_resource_path(root, legacy_rows[0].path).read_text(
                    encoding="utf-8"
                )
            ),
            context="take_up_contract.json",
        )
        if legacy_rows
        else None
    )
    if not typed_manifest:
        return legacy_payload

    take_up_rows = [row for row in resource_rows if row.kind == "take_up"]
    if not take_up_rows:
        return legacy_payload
    if len(take_up_rows) != 1:
        raise ValueError(
            "country_package.json: generation-1 package must declare exactly "
            "one take_up resource."
        )
    sources_rows = [row for row in resource_rows if row.kind == "sources"]
    if len(sources_rows) > 1:
        raise ValueError(
            "country_package.json: generation-1 package declares multiple "
            "sources resources."
        )

    from microcosm.build.spec_engine import load_schema_registry, load_yaml12_file
    from microcosm.build.spec_engine.canonical import normalize_and_project
    from microcosm.build.spec_engine.model import thaw_json

    registry = load_schema_registry()

    def load_normalized(row: CountryResourceRow) -> Mapping[str, Any]:
        value = load_yaml12_file(_country_resource_path(root, row.path))
        registry.validate(value, row.schema_id)
        defaulted = registry.validate_and_inject_defaults(value, row.schema_id)
        normalized, _ = normalize_and_project(
            defaulted,
            schema_id=row.schema_id,
            registry=registry,
        )
        thawed = thaw_json(normalized)
        if not isinstance(thawed, Mapping):  # pragma: no cover - schema invariant
            raise ValueError(f"{row.path}: normalized resource is not an object.")
        return thawed

    take_up = load_normalized(take_up_rows[0])
    sources = load_normalized(sources_rows[0]) if sources_rows else {}
    projection = _compile_typed_take_up_compatibility_projection(
        take_up,
        sources,
        root=root,
    )
    if legacy_payload is not None and projection != legacy_payload:
        raise ValueError(
            "take_up_contract.json: packaged compatibility JSON differs from "
            "the authoritative take_up bundle projection."
        )
    return projection


def _normalized_typed_resource(
    resource_path: Path, schema_id: str
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """One typed resource as the bundle loader reads it, without the bundle.

    The same strict YAML 1.2 parser, schema check, default injection and
    normalizer as :func:`microcosm.build.spec_engine.load_bundle`. Returns
    the normalized object and its projection onto each surface.
    """

    from microcosm.build.spec_engine import load_schema_registry, load_yaml12_file
    from microcosm.build.spec_engine.canonical import normalize_and_project
    from microcosm.build.spec_engine.model import thaw_json

    registry = load_schema_registry()
    value = load_yaml12_file(resource_path)
    registry.validate(value, schema_id)
    defaulted = registry.validate_and_inject_defaults(value, schema_id)
    normalized, projections = normalize_and_project(
        defaulted, schema_id=schema_id, registry=registry
    )
    thawed, surfaces = thaw_json(normalized), thaw_json(projections)
    if not isinstance(thawed, Mapping) or not isinstance(surfaces, Mapping):
        raise ValueError(f"{resource_path.name}: normalized resource is not an object.")
    return thawed, surfaces


def _normative_content_sha256(normative: object) -> str:
    from microcosm.build.spec_engine.canonical import sha256_json

    return sha256_json({"domain": _CONTENT_HASH_DOMAIN, "normative": normative})


def typed_resource_content_sha256(resource_path: str | Path, schema_id: str) -> str:
    """The content hash of one typed resource file: its normative projection.

    This is the value :attr:`ResolvedCountrySpec.content_hashes` holds for a
    typed resource of a loaded package. A change to a field that the schema
    marks as documentation, a new layout of the file, or another order of the
    fields of an object leaves it as it was.
    """

    _normalized, surfaces = _normalized_typed_resource(Path(resource_path), schema_id)
    return _normative_content_sha256(surfaces.get("normative", {}))


def _typed_content_hashes(resolved_spec: Any) -> dict[str, str]:
    """Each typed resource's content hash, from the resolved bundle."""

    from microcosm.build.spec_engine.model import ResourceKind, Surface, thaw_json

    return {
        resource.descriptor.path.as_posix(): _normative_content_sha256(
            thaw_json(resource.surface(Surface.NORMATIVE))
        )
        for resource in resolved_spec.resources
        if resource.descriptor.kind
        not in {ResourceKind.SCHEMA, ResourceKind.LEGACY_JSON}
    }


def _checked_target_sets(document: Mapping[str, Any], *, country: str) -> None:
    """Refuse declared target sets that the shared reader cannot use."""

    from microcosm.calibrate.target_sets import load_target_set_declarations

    declarations = load_target_set_declarations(document)
    if declarations.country != country:
        raise ValueError(
            f"target_sets declares country {declarations.country!r} but lives "
            f"in the {country!r} package."
        )


def _validate_declared_target_sets(resolved_spec: Any, *, country: str) -> None:
    """Check a bundle's ``target_sets`` domain, when it declares one.

    The schema states the form. The shared reader
    (``microcosm.calibrate.target_sets``) adds what a schema cannot: unique
    ids and a declared default mode. A package whose declared target sets
    cannot be read does not load.
    """

    try:
        domain = resolved_spec.domain("target_sets")
    except KeyError:
        return
    document = domain.to_wire()
    if not isinstance(document, Mapping):  # pragma: no cover - schema invariant
        raise ValueError("target_sets: normalized typed domain is not an object.")
    _checked_target_sets(document, country=country)


def load_country_target_sets(country: str | Path) -> Mapping[str, Any] | None:
    """Load only the manifest-declared ``target_sets`` resource of a package.

    The declared target sets say which compiled targets each product of a
    country calibrates to (``microcosm.calibrate.target_sets``). Country
    modules read them when they are imported, so this narrow seam reads the
    one typed resource and not the whole bundle, as
    :func:`load_country_take_up_contract_projection` does for take-up. It
    uses the same strict parser, schema check, defaults and normalizer as the
    bundle loader, so it returns the object the loaded bundle holds.

    Returns ``None`` for a package that declares no ``target_sets`` resource.
    """

    if isinstance(country, Path):
        root = country
    else:
        root = Path(str(importlib_resources.files("microcosm.build").joinpath(country)))
    package = _require_mapping(
        json.loads((root / "country_package.json").read_text(encoding="utf-8")),
        context="country_package.json",
    )
    rows = [
        row
        for row in _resolve_country_resource_rows(package.get("resources", []))
        if row.kind == "target_sets"
    ]
    if not rows:
        return None
    if len(rows) != 1:
        raise ValueError(
            "country_package.json: a package declares at most one target_sets resource."
        )
    document, _surfaces = _normalized_typed_resource(
        _country_resource_path(root, rows[0].path), rows[0].schema_id
    )
    declared_country = _require_non_empty_string(
        package.get("country"), field_name="country", context="country_package.json"
    )
    _checked_target_sets(document, country=declared_country)
    return document


def country_resource(country: str, name: str) -> Traversable:
    """The packaged resource ``name`` of ``country``'s spec package.

    ``microcosm/build/<country>/<name>``, read through
    :mod:`importlib.resources` so it resolves the same from a wheel as from
    the source tree. It reads no ``country_package.json``: the closed resource
    inventory is :func:`load_country_spec`'s to enforce. Bindings read the
    registers their declared ``*_resource`` parameters name through here.

    Raises:
        ValueError: If ``country`` is not a lowercase ASCII country code.
    """

    if not (country.isascii() and country.isalpha() and country.islower()):
        raise ValueError(
            f"country must be a lowercase ASCII country code, got {country!r}."
        )
    return importlib_resources.files(f"microcosm.build.{country}").joinpath(name)


def load_gates_manifest(country: str | Path) -> GatesManifest:
    """Load and validate only the country's ``checks.json``.

    The narrow seam for a build tool that needs its gate policy and nothing
    else, as the US tools will (microcosm#1585 item 11). Like
    :func:`load_country_take_up_contract_projection`, it reads
    ``country_package.json`` only to find the declared row, then parses that
    one file with the validator :func:`load_country_spec` uses
    (:meth:`GatesManifest.from_mapping`). It runs no bundle load, file-closure
    check or validation of any other resource, so an edit elsewhere in the
    package cannot break a tool's gates, and it returns the manifest
    ``load_country_spec(country).gates`` returns.

    Args:
        country: A country code (resolved inside ``microcosm.build``) or a
            path to a country package directory.

    Raises:
        FileNotFoundError: If the package or its declared ``checks.json`` is
            missing.
        ValueError: If the package declares no ``legacy_json`` ``checks.json``
            row, the file resolves outside the package or is not a file
            holding a JSON mapping, or the manifest is malformed.
    """

    if isinstance(country, Path):
        root = country
    else:
        root = Path(str(importlib_resources.files("microcosm.build").joinpath(country)))
    package_path = root / "country_package.json"
    if not package_path.exists():
        raise FileNotFoundError(f"No country package at {package_path}.")
    package = _require_mapping(
        json.loads(package_path.read_text(encoding="utf-8")),
        context="country_package.json",
    )
    declared_country = _require_non_empty_string(
        package.get("country"), field_name="country", context="country_package.json"
    )
    if declared_country != root.name:
        raise ValueError(
            f"country_package.json declares country {declared_country!r} but "
            f"lives in directory {root.name!r}."
        )
    rows = [
        row
        for row in _resolve_country_resource_rows(package.get("resources", []))
        if row.path == "checks.json"
    ]
    if not rows or rows[0].kind != "legacy_json":
        raise ValueError(
            f"{root.name}: country_package.json declares no legacy_json "
            "checks.json resource."
        )
    # The same checks, in the same order, as the full loader's resource loop.
    resource_path = _country_resource_path(root, "checks.json")
    if not resource_path.exists():
        raise FileNotFoundError(
            f"{root.name}: declared resource 'checks.json' is missing."
        )
    if not resource_path.resolve().is_relative_to(root.resolve()):
        raise ValueError(
            f"{root.name}: declared resource 'checks.json' resolves outside the "
            "country package."
        )
    if not resource_path.is_file():
        raise ValueError(f"{root.name}: declared resource 'checks.json' is not a file.")
    payload = _require_mapping(
        json.loads(resource_path.read_text(encoding="utf-8")), context="checks.json"
    )
    return GatesManifest.from_mapping(payload, country=declared_country)


def load_country_spec(country: str | Path) -> ResolvedCountrySpec:
    """Load and validate the ``country`` package.

    Args:
        country: A country code (resolved inside ``microcosm.build``) or a
            path to a country package directory.

    Returns:
        The validated :class:`ResolvedCountrySpec` (also exported through the
        exact compatibility alias :class:`CountrySpec`). A country code is
        loaded once per process and the same immutable object is returned to
        every caller; a path is re-read on every call.

    Raises:
        FileNotFoundError: If the package or a declared resource is missing.
        ValueError: On any malformed resource (the message names the file
            and field), an undeclared file (everything in the folder must be
            declared), or a country mismatch.
    """
    if isinstance(country, Path):
        return _load_country_spec(country)
    return _load_packaged_country_spec(country)


@cache
def _load_packaged_country_spec(country: str) -> ResolvedCountrySpec:
    # Packaged resources cannot change while the process runs, and a full load
    # re-validates every bundle schema and tens of megabytes of target
    # references (seconds for the UK), so callers share one validated load.
    return _load_country_spec(
        Path(str(importlib_resources.files("microcosm.build").joinpath(country)))
    )


def _load_country_spec(root: Path) -> ResolvedCountrySpec:
    package_path = root / "country_package.json"
    if not package_path.exists():
        raise FileNotFoundError(f"No country package at {package_path}.")
    package = _require_mapping(
        json.loads(package_path.read_text(encoding="utf-8")),
        context="country_package.json",
    )
    declared_country = _require_non_empty_string(
        package.get("country"), field_name="country", context="country_package.json"
    )
    if declared_country != root.name:
        raise ValueError(
            f"country_package.json declares country {declared_country!r} but "
            f"lives in directory {root.name!r}."
        )
    resource_rows = _resolve_country_resource_rows(package.get("resources", []))
    typed_manifest = package.get("schema_version") == 1 and all(
        isinstance(row, Mapping) for row in package.get("resources", ())
    )
    raw_policy = package.get("policy")
    if typed_manifest:
        # ``policy`` belonged to the generation-0 manifest. The binding typed
        # resource-manifest schema intentionally omits it; bundle.yaml carries
        # generation-1 settings instead. Typed manifests may retain declared
        # legacy_json evidence rows without reverting the manifest grammar.
        policy = ""
    else:
        policy = _require_non_empty_string(
            raw_policy, field_name="policy", context="country_package.json"
        )

    declared_paths = {row.path for row in resource_rows}
    on_disk = {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    }
    undeclared = sorted(
        on_disk - declared_paths - {"country_package.json"} - _GENERATED_LOCK_FILENAMES
    )
    if undeclared:
        raise ValueError(
            f"{root.name}: file(s) {undeclared} are not declared in "
            "country_package.json resources; a country package declares "
            "everything it ships."
        )

    hashes: dict[str, str] = {"country_package.json": sha256_file(package_path)}
    content_hashes: dict[str, str] = {}
    payloads: dict[str, Mapping[str, Any]] = {}
    for row in resource_rows:
        name = row.path
        resource_path = _country_resource_path(root, name)
        if not resource_path.exists():
            raise FileNotFoundError(
                f"{root.name}: declared resource {name!r} is missing."
            )
        if not resource_path.resolve().is_relative_to(root.resolve()):
            raise ValueError(
                f"{root.name}: declared resource {name!r} resolves outside "
                "the country package."
            )
        if not resource_path.is_file():
            raise ValueError(f"{root.name}: declared resource {name!r} is not a file.")
        hashes[name] = sha256_file(resource_path)
        if row.kind == "legacy_json":
            if resource_path.suffix not in {".json", ".jsonld"}:
                raise ValueError(
                    f"{root.name}: legacy_json resource {name!r} must be JSON."
                )
            payloads[name] = _require_mapping(
                json.loads(resource_path.read_text(encoding="utf-8")), context=name
            )

    resolved_spec: object | None = None
    if typed_manifest:
        # Import lazily so generation-0 CountrySpec consumers do not pay the
        # schema/compiler import cost.  This is the single seam: a typed
        # package returns compatibility projections derived from the exact
        # same resolved compiler object, never a parallel spec system.
        from microcosm.build.spec_engine import load_bundle

        resolved_spec = load_bundle(root)
        content_hashes = _typed_content_hashes(resolved_spec)
        _validate_declared_target_sets(resolved_spec, country=declared_country)

    source_payload = _select_compatibility_payload(
        resolved_spec=resolved_spec,
        kind="sources",
        field="stage_manifest",
        legacy_name="source_stages.json",
        legacy_payload=payloads.get("source_stages.json"),
    )
    sources = (
        SourceManifest.from_mapping(source_payload)
        if source_payload is not None
        else None
    )
    if sources is not None and sources.country != declared_country:
        raise ValueError(
            f"source_stages.json: declares country {sources.country!r} but "
            f"lives in the {declared_country!r} package."
        )
    support_payload = _select_compatibility_payload(
        resolved_spec=resolved_spec,
        kind="spine",
        field="support_source_pool",
        legacy_name="support_spine.json",
        legacy_payload=payloads.get("support_spine.json"),
    )
    support_spine = (
        SupportSpineManifest.from_mapping(support_payload)
        if support_payload is not None
        else None
    )
    if support_spine is not None and support_spine.country != declared_country:
        raise ValueError(
            f"support_spine.json: declares country {support_spine.country!r} "
            f"but lives in the {declared_country!r} package."
        )
    geography_spine = (
        GeographySpineManifest.from_mapping(
            payloads["geography_spine.json"], country=declared_country
        )
        if "geography_spine.json" in payloads
        else None
    )
    if (
        declared_country == "be"
        and resolved_spec is not None
        and geography_spine is not None
    ):
        _attest_be_typed_geography_compatibility(
            resolved_spec=resolved_spec,
            legacy_manifest=geography_spine,
        )
    target_references = (
        _validate_target_references(
            payloads["target_references.json"], country=declared_country
        )
        if "target_references.json" in payloads
        else ()
    )
    target_profile = (
        _validate_target_profile(
            payloads["target_references.json"],
            target_references,
            country=declared_country,
            geography_spine=geography_spine,
            resolved_spec=resolved_spec,
        )
        if "target_references.json" in payloads
        else MappingProxyType({})
    )
    local_target_references = (
        _validate_local_target_references(
            payloads["local_target_references.json"],
            country=declared_country,
            crosswalk=payloads.get("local_area_crosswalk.json"),
        )
        if "local_target_references.json" in payloads
        else ()
    )
    gates = (
        GatesManifest.from_mapping(payloads["checks.json"], country=declared_country)
        if "checks.json" in payloads
        else None
    )
    release_contract = (
        ReleaseContractManifest.from_mapping(
            payloads["release_contract.json"], country=declared_country
        )
        if "release_contract.json" in payloads
        else None
    )
    take_up_contract = _select_take_up_compatibility_payload(
        resolved_spec=resolved_spec,
        root=root,
        legacy_payload=payloads.get("take_up_contract.json"),
    )

    return ResolvedCountrySpec(
        country=declared_country,
        policy=policy,
        resource_rows=resource_rows,
        sources=sources,
        support_spine=support_spine,
        geography_spine=geography_spine,
        target_references=target_references,
        target_profile=target_profile,
        local_target_references=local_target_references,
        gates=gates,
        release_contract=release_contract,
        take_up_contract=take_up_contract,
        # Read-only: a cached spec is shared by every caller in the process.
        resource_hashes=MappingProxyType(hashes),
        resolved_spec=resolved_spec,
        content_hashes=MappingProxyType(content_hashes),
    )


def country_stage_plan(
    spec: CountrySpec,
    implementations: Mapping[str, Callable[[Frame], Frame]],
    stage_names: tuple[str, ...] | None = None,
) -> StagePlan:
    """Assemble the country's :class:`StagePlan` from its source manifest.

    The US plan's no-fallback posture, generalized: every declared stage
    (source stages in manifest order, then the geography-spine stage when
    declared) needs exactly one implementation by default; callers may
    select a validated non-empty subset for country pipelines that share one
    manifest while running separate entry points.

    Args:
        spec: A loaded country spec with a source manifest.
        implementations: One ``transform(frame) -> Frame`` per declared
            selected stage.
        stage_names: Optional declared-stage names to run. Selection is
            validated against the manifest, and execution order remains the
            manifest order regardless of this tuple's order. Implementations
            for declared-but-unselected stages are deliberately tolerated —
            pipelines sharing one implementations map may each select their
            own subset — so an extra entry for an unselected stage is a
            silent no-op, not an error; only implementations for stages the
            manifest never declares are refused.

    Returns:
        The validated plan, each stage carrying its manifest citation as
        the donor record.

    Raises:
        ValueError: If the spec declares no source stages, a requested
            selection is empty or unknown, an implementation is missing for a
            selected stage, or an implementation is supplied for an
            undeclared stage.
    """
    if spec.sources is None:
        raise ValueError(
            f"Country {spec.country!r} declares no source_stages.json; there "
            "is no stage plan to assemble."
        )
    declared: list[tuple[str, DonorSpec | None, tuple[str, ...], tuple[str, ...]]] = [
        (
            stage.stage,
            DonorSpec(survey=stage.survey, source=stage.source, notes=stage.notes),
            stage.outputs,
            stage.rewrites,
        )
        for stage in spec.sources.stages
    ]
    if spec.geography_spine is not None:
        spine = spec.geography_spine.geography_spine
        declared.append(
            (
                spine.stage,
                DonorSpec(
                    survey=spine.assignment_source.survey,
                    source=spine.assignment_source.source,
                    notes=spine.assignment_source.notes,
                ),
                (spine.code_column,),
                (),
            )
        )
    declared_names = [name for name, _, _, _ in declared]
    selected_names: tuple[str, ...]
    if stage_names is None:
        selected_names = tuple(declared_names)
    else:
        if not stage_names:
            raise ValueError("country_stage_plan stage_names must not be empty.")
        duplicates = sorted(
            {name for name in stage_names if stage_names.count(name) > 1}
        )
        if duplicates:
            raise ValueError(
                f"country_stage_plan stage_names contains duplicate stage(s) "
                f"{duplicates}."
            )
        unknown_selection = sorted(set(stage_names) - set(declared_names))
        if unknown_selection:
            raise ValueError(
                f"Unknown stage selection {unknown_selection}; declared stages "
                f"are {declared_names}."
            )
        requested = set(stage_names)
        selected_names = tuple(name for name in declared_names if name in requested)
    missing = [name for name in selected_names if name not in implementations]
    if missing:
        raise ValueError(
            f"country_stage_plan needs an implementation for every selected "
            f"stage; missing {missing}. There are no stubs or fallbacks by "
            "design."
        )
    unknown = sorted(set(implementations) - set(declared_names))
    if unknown:
        raise ValueError(
            f"Unknown stage implementation(s) {unknown}; declared stages are "
            f"{declared_names}."
        )
    selected = [
        (name, donor, outputs, rewrites)
        for name, donor, outputs, rewrites in declared
        if name in set(selected_names)
    ]
    return StagePlan(
        Stage(
            name=name,
            transform=implementations[name],
            produces=outputs,
            rewrites=rewrites,
            donor=donor,
        )
        for name, donor, outputs, rewrites in selected
    )
